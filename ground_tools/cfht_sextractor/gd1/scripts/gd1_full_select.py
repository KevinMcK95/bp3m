"""GD-1 full-area initial selection (10-26): CFHT PMs + multi-band photometry (Legacy Surveys DR10 g r z, CFHT g r, SDSS u).

Inputs: full/strips/strip_*.parquet (build_full.py), full/gd1_track_full.json (gd1_full_track.py), full/pm_scale.csv
(validate_full.py; held-out Gaia pull sd per baseline class and r bin, applied to the CFHT PM covariances).
 * Magnitude axis rr = CFHT r_0 (2015+ filter if measured, else pre-2015), else LS r_0.  SFD98 + SF11 coefficients for CFHT.
 * Point-like: CFHT SPREAD_MODEL - 2 err < 0.003 (prototype rule); LS type PSF where no CFHT spread.
 * Photometry: chi2 of the colours against the GD-1 locus at rr - DM(phi1): LS (g-r, r-z) as one correlated pair (shared r),
   CFHT g-r (same filter generation), SDSS u-g (err < 0.2); intrinsic widths 0.04 / 0.05 / 0.05 / 0.10 mag added in
   quadrature.  Locus = MIST 12.6 Gyr [Fe/H] = -2.0 colours (LS g-r divided by 0.927, the measured CFHT->LS slope) + an
   offset delta_k(rr) per colour: quadratic in rr through 0.75-mag binned medians of the on-stream PM-selected stars
   (pass 1, any phot), flat beyond the binned range, two iterations.  Pass: chi2 < chi2_0.95(nu), nu = number of colours.
   Each colour comes from different images (no measurement enters twice; LS g-r and r-z share r through the 2x2 covariance).
 * PM arms (|dmu| < max(2, 2 sigma_mu) about the Gaia track, sigma_mu < 2.5 mas/yr, Gaia parallax - 3 sigma < 0.2 if any):
     b  Gaia PM            (Gaia 5p/6p, RUWE < 1.4)
     c  CFHT PM            (all sources with a CFHT PM; error-scaled)
     d  best single PM     (Gaia if its sigma < scaled CFHT sigma, else CFHT; never combined -- Gaia stars calibrate the maps)
     p  photometry only
   plus arm a = Gaia-only (Gaia PM, Gaia (BP-RP)_0 0.3..1.1, G_0 < 20.5, parallax) from gaia_tiles/, same footprint.
 * Footprint: 0.05-deg (phi1, phi2) cells holding >= 3 sources with a CFHT PM.  On-stream |dphi2| < 0.25 deg; off-stream
   0.75 < |dphi2| < 3.0, excluding the spur box (-36 < phi1 < -24, 0.4 < dphi2 < 2.0).  Excess = N_on - N_off A_on/A_off;
   S/N = excess / sqrt(N_on + (A_on/A_off)^2 N_off), per 5-deg phi1 bin and in total.
Outputs full/select/: counts.csv, candidates.parquet, locus.json, figures."""
import sys, glob, json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import chi2 as chi2d
sys.path.insert(0, str(Path(__file__).parent)); from gd1_common import to_gd1, ebv_sfd, RCOEF, load_iso
import os
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; O = G / 'full'
OFF_HI = float(os.environ.get('GD1_OFF_HI', 3.0))     # robustness: GD1_OFF_HI=1.5 -> near off-stream band, output select_off1.5/
S_ = O / ('select' if OFF_HI == 3.0 else f'select_off{OFF_HI:g}'); S_.mkdir(exist_ok=True)
TR = json.load(open(O / 'gd1_track_full.json')); P = {k: np.array(TR[k]) for k in ('phi2_poly', 'mu1_poly', 'mu2_poly', 'dm_poly')}
SC = pd.read_csv(O / 'pm_scale.csv')
ON, OFF, SIGMAX, CELL = 0.25, (0.75, OFF_HI), 2.5, 0.05
W = dict(ls_gr=0.04, ls_rz=0.05, cf_gr=0.05, sd_ug=0.10)
P1RANGE = TR['phi1_range']
COLS = ['phi1', 'phi2', 'ra', 'dec', 'r_new', 'r_new_err', 'r_old', 'r_old_err', 'g_new', 'g_new_err', 'g_old', 'g_old_err', 'spread', 'spreaderr',
        'pmra', 'pmdec', 'pm_cxx', 'pm_cyy', 'pm_cxy', 'span', 'n_det_ri', 'chi2', 'dof', 'ebv_sfd', 'ls_g0', 'ls_r0', 'ls_z0', 'ls_g_err', 'ls_r_err', 'ls_z_err',
        'ls_type', 'ls_maskbits', 'sd_u0', 'sd_g0', 'sd_u_err', 'sd_g_err', 'gaia_id', 'gaia_ra', 'gaia_dec', 'gaia_pmra', 'gaia_pmdec', 'gaia_pmra_error',
        'gaia_pmdec_error', 'gaia_pmra_pmdec_corr', 'gaia_parallax', 'gaia_parallax_error', 'gaia_ruwe', 'gaia_astrometric_params_solved', 'gaia_phot_g_mean_mag', 'mid', 'strip']

# ---------- isochrone in monotonic magnitude runs (MS up to the turnoff, SGB, RGB) for vectorised interpolation
iso = load_iso()[0]
IC = dict(ls_gr=((iso.CFHT_g - iso.CFHT_r) / 0.927).values, ls_rz=(iso.CFHT_r - iso.CFHT_z).values, cf_gr=(iso.CFHT_g - iso.CFHT_r).values,
          sd_ug=(iso.CFHT_u - iso.CFHT_g).values)
IM = iso.CFHT_r.values; sgn = np.sign(np.diff(IM)); cut = np.where(sgn[1:] != sgn[:-1])[0] + 1
RUNS = [(a, b + 1) for a, b in zip(np.r_[0, cut], np.r_[cut, len(IM) - 1])]
RUNS = [(a, b) for a, b in RUNS if b - a >= 2]

def file_cols(f):
    import pyarrow.parquet as pq; have = set(pq.ParquetFile(f).schema.names); return [c for c in COLS if c in have]

def prep(f):
    d = pd.read_parquet(f, columns=file_cols(f))
    for c in COLS:
        if c not in d: d[c] = np.nan
    e = d.ebv_sfd.values
    r_cf = np.where(np.isfinite(d.r_new), d.r_new, d.r_old); re_cf = np.where(np.isfinite(d.r_new), d.r_new_err, d.r_old_err)
    d['rr'] = np.where(np.isfinite(r_cf), r_cf - RCOEF['r'] * e, d.ls_r0)
    d['pt'] = np.where(np.isfinite(d.spread), d.spread - 2 * d.spreaderr < 0.003, d.ls_type.astype(str) == 'PSF')
    d['d2'] = d.phi2 - np.polyval(P['phi2_poly'], d.phi1); d['dm'] = np.polyval(P['dm_poly'], d.phi1)
    # colours + errors
    d['ls_gr'] = d.ls_g0 - d.ls_r0; d['ls_rz'] = d.ls_r0 - d.ls_z0
    gnew = np.isfinite(d.g_new) & np.isfinite(d.r_new); gold = np.isfinite(d.g_old) & np.isfinite(d.r_old)
    d['cf_gr'] = np.where(gnew, d.g_new - d.r_new, np.where(gold, d.g_old - d.r_old, np.nan)) - (RCOEF['g'] - RCOEF['r']) * e
    d['cf_gr_err'] = np.where(gnew, np.hypot(d.g_new_err, d.r_new_err), np.where(gold, np.hypot(d.g_old_err, d.r_old_err), np.nan))
    d['sd_ug'] = np.where(d.sd_u_err < 0.2, d.sd_u0 - d.sd_g0, np.nan); d['sd_ug_err'] = np.hypot(d.sd_u_err, d.sd_g_err)
    # PMs in the GD-1 frame: CFHT (error-scaled) and Gaia
    C = np.stack([np.stack([d.pm_cxx, d.pm_cxy], -1), np.stack([d.pm_cxy, d.pm_cyy], -1)], -2)
    _, _, d['cmu1'], d['cmu2'], Cc = to_gd1(d.ra.values, d.dec.values, d.pmra.values, d.pmdec.values, C)
    sc = np.ones(len(d))
    for r in SC.itertuples():
        m = (d.span >= r.span_lo) & (d.span < r.span_hi) & (np.clip(d.rr, 15, 22.99) >= r.r_lo) & (np.clip(d.rr, 15, 22.99) < r.r_lo + 1); sc[m.values] = r.scale
    d['csig'] = sc * np.sqrt((Cc[:, 0, 0] + Cc[:, 1, 1]) / 2)
    ge, gd_, gc = d.gaia_pmra_error, d.gaia_pmdec_error, d.gaia_pmra_pmdec_corr
    Cg = np.stack([np.stack([ge ** 2, gc * ge * gd_], -1), np.stack([gc * ge * gd_, gd_ ** 2], -1)], -2)
    _, _, d['gmu1'], d['gmu2'], Cgg = to_gd1(d.gaia_ra.values, d.gaia_dec.values, d.gaia_pmra.values, d.gaia_pmdec.values, Cg)
    d['gsig'] = np.sqrt((Cgg[:, 0, 0] + Cgg[:, 1, 1]) / 2)
    gok = (d.gaia_id > 0) & (d.gaia_astrometric_params_solved >= 31) & (d.gaia_ruwe < 1.4) & np.isfinite(d.gmu1)
    d['plx_ok'] = ~((d.gaia_id > 0) & (d.gaia_parallax - 3 * d.gaia_parallax_error > 0.2))
    t1, t2 = np.polyval(P['mu1_poly'], d.phi1), np.polyval(P['mu2_poly'], d.phi1)
    def pmsel(m1, m2, s):
        return (np.hypot(m1 - t1, m2 - t2) < np.maximum(2.0, 2 * s)) & (s < SIGMAX)
    d['pm_b'] = gok & pmsel(d.gmu1, d.gmu2, d.gsig) & d.plx_ok
    d['pm_c'] = np.isfinite(d.cmu1) & pmsel(d.cmu1, d.cmu2, d.csig) & d.plx_ok
    useg = gok & (d.gsig < np.where(np.isfinite(d.csig), d.csig, np.inf))
    d['pm_src'] = np.where(useg, 'gaia', np.where(np.isfinite(d.cmu1), 'cfht', ''))
    d['pm_d'] = np.where(useg, d.pm_b, d.pm_c) & (d.pm_src != '')
    d['cell1'] = np.floor(d.phi1 / CELL).astype(int); d['cell2'] = np.floor(d.phi2 / CELL).astype(int)
    return d

def locus_at(d, delta):
    """per colour: locus value at each star's rr for the isochrone run giving the smallest |colour - locus| on that colour
    pair (LS g-r first, else CFHT g-r); returns dict colour -> array."""
    m = (d.rr - d.dm).values; best = np.full(len(d), np.inf); out = {k: np.full(len(d), np.nan) for k in IC}
    ref = np.where(np.isfinite(d.ls_gr), d.ls_gr, d.cf_gr)
    for a, b in RUNS:
        mm = IM[a:b]; o = np.argsort(mm); mm = mm[o]
        inside = (m >= mm[0]) & (m <= mm[-1])
        vals = {k: np.where(inside, np.interp(m, mm, IC[k][a:b][o]), np.nan) for k in IC}
        refv = np.where(np.isfinite(d.ls_gr), vals['ls_gr'] + delta['ls_gr'](d.rr.values), vals['cf_gr'] + delta['cf_gr'](d.rr.values))
        dist = np.abs(ref - refv); dist = np.where(np.isfinite(dist), dist, np.where(inside, 1e3, np.inf))
        upd = dist < best; best = np.where(upd, dist, best)
        for k in IC: out[k] = np.where(upd, vals[k] + delta[k](d.rr.values), out[k])
    return out

def phot_chi2(d, delta):
    L = locus_at(d, delta); chi = np.zeros(len(d)); nu = np.zeros(len(d), int)
    # LS pair (g-r, r-z) with shared-r covariance
    eg, er, ez = d.ls_g_err.values, d.ls_r_err.values, d.ls_z_err.values
    x1, x2 = d.ls_gr.values - L['ls_gr'], d.ls_rz.values - L['ls_rz']
    h1 = np.isfinite(x1) & (np.hypot(eg, er) < 0.3); h2 = np.isfinite(x2) & (np.hypot(er, ez) < 0.3)
    a = eg ** 2 + er ** 2 + W['ls_gr'] ** 2; c = ez ** 2 + er ** 2 + W['ls_rz'] ** 2; bxy = -er ** 2
    both = h1 & h2; det = a * c - bxy ** 2
    chi += np.where(both, (c * x1 ** 2 - 2 * bxy * x1 * x2 + a * x2 ** 2) / det, 0); nu += 2 * both
    chi += np.where(h1 & ~h2, x1 ** 2 / a, 0) + np.where(h2 & ~h1, x2 ** 2 / c, 0); nu += (h1 & ~h2) + (h2 & ~h1)
    for k, ek in (('cf_gr', 'cf_gr_err'), ('sd_ug', 'sd_ug_err')):
        x = d[k].values - L[k]; e = d[ek].values; h = np.isfinite(x) & (e < 0.3)
        chi += np.where(h, x ** 2 / (e ** 2 + W[k] ** 2), 0); nu += h
    ok = (nu > 0) & (chi < chi2d.ppf(0.95, np.maximum(nu, 1)))
    return chi, nu, ok, L

strips = sorted(glob.glob(str(O / 'strips/strip_*.parquet')))
# ---------- pass 1: footprint cells + PM-selected stars (for the locus)
cells = []; K = []
for f in strips:
    d = prep(f); d = d[(d.phi1 >= P1RANGE[0]) & (d.phi1 <= P1RANGE[1])]
    c = d[np.isfinite(d.cmu1)].groupby(['cell1', 'cell2']).size(); cells.append(c)
    K.append(d[d.pt & (d.rr < 24.5) & (np.abs(d.d2) < OFF[1]) & (d.pm_b | d.pm_c | d.pm_d)])
cells = pd.concat(cells).groupby(level=[0, 1]).sum(); FP = set(cells[cells >= 3].index)
K = pd.concat(K, ignore_index=True); K['fp'] = [(a, b) in FP for a, b in zip(K.cell1, K.cell2)]
print(f'footprint cells {len(FP)} ({len(FP) * CELL ** 2:.1f} deg2); PM-selected point sources within |dphi2| < {OFF[1]}: {len(K)}', flush=True)
# ---------- locus offsets delta_k(rr): start from the track's LS g-r shift, iterate on on-stream PM-selected stars
flat = lambda v: (lambda r: np.full(np.shape(r), v, float))
delta = {k: flat(0.0) for k in IC}; delta['ls_gr'] = flat(TR['delta_ls_gr']); delta['cf_gr'] = flat(TR['delta_ls_gr'] * 0.927)
LOC = {}
for it in range(3):
    chi, nu, ok, L = phot_chi2(K, delta) if it else (None, None, np.ones(len(K), bool), locus_at(K, delta))
    on = K.fp & (np.abs(K.d2) < ON) & K.pm_d & ok & (K.rr >= 16)
    new = {}
    for k in IC:
        res = (K[k].values - (L[k] - delta[k](K.rr.values)))[on]; rr = K.rr.values[on]; good = np.isfinite(res) & (np.abs(res - np.nanmedian(res)) < 0.4)
        rb = np.arange(16, 24.6, 0.75); T = []
        for lo in rb[:-1]:
            m = good & (rr >= lo) & (rr < lo + 0.75)
            if m.sum() >= 5: T.append((lo + 0.375, np.median(res[m]), 1.2533 * 1.4826 * np.median(np.abs(res[m] - np.median(res[m]))) / np.sqrt(m.sum()) + 0.005, int(m.sum())))
        T = np.array(T)
        if len(T) >= 4:
            cf = np.polyfit(T[:, 0], T[:, 1], 2, w=1 / T[:, 2]); lo_, hi_ = T[:, 0].min(), T[:, 0].max()
            new[k] = (lambda cf, lo_, hi_: (lambda r: np.polyval(cf, np.clip(r, lo_, hi_))))(cf, lo_, hi_); LOC[k] = dict(poly=cf.tolist(), range=[lo_, hi_], bins=T.tolist())
        elif len(T):
            v = float(np.average(T[:, 1], weights=T[:, 3])); new[k] = flat(v); LOC[k] = dict(const=v, bins=T.tolist())
        else:
            new[k] = delta[k]; LOC[k] = dict(const=None, bins=[])
    delta = new
    print(f'locus pass {it}: on-stream PM+phot stars {on.sum()}; ' + ', '.join(f'{k} n_bins {len(LOC[k]["bins"])}' for k in IC), flush=True)
json.dump(LOC, open(S_ / 'locus.json', 'w'), indent=1)
# ---------- pass 2: phot chi2 for every point source, counts and candidates
def region(d):
    fp = np.array([(a, b) in FP for a, b in zip(d.cell1, d.cell2)])
    spur = d.phi1.between(-36, -24) & d.d2.between(0.4, 2.0)
    return fp & (np.abs(d.d2) < ON), fp & (np.abs(d.d2) > OFF[0]) & (np.abs(d.d2) < OFF[1]) & ~spur
cand = []; agg = []
for f in strips:
    d = prep(f); d = d[(d.phi1 >= P1RANGE[0]) & (d.phi1 <= P1RANGE[1]) & d.pt & d.rr.between(16, 24.5)].reset_index(drop=True)
    if not len(d): continue
    d['chi2_phot'], d['nu_phot'], d['phot_ok'], _ = phot_chi2(d, delta)
    on, off = region(d); d['on'], d['off'] = on, off
    d['b5'] = (np.floor(d.phi1 / 5) * 5).astype(int); d['faint'] = d.rr >= 21
    for arm, m in (('p', d.phot_ok), ('b', d.phot_ok & d.pm_b), ('c', d.phot_ok & d.pm_c), ('d', d.phot_ok & d.pm_d)):
        agg.append(d[m & (on | off)].groupby(['b5', 'faint', 'on']).size().rename('n').reset_index().assign(arm=arm))
    # PM-selected candidates, plus faint photometric candidates with any usable CFHT PM (for the VPD)
    vpd = (d.rr >= 21) & np.isfinite(d.cmu1) & (d.csig < SIGMAX)
    cand.append(d[d.phot_ok & (d.pm_b | d.pm_c | d.pm_d | vpd) & (np.abs(d.d2) < OFF[1])])
cand = pd.concat(cand, ignore_index=True); cand.to_parquet(S_ / 'candidates.parquet', index=False)
agg = pd.concat(agg).groupby(['arm', 'b5', 'faint', 'on']).n.sum().reset_index()
# areas per 5-deg bin
fpc = pd.DataFrame(list(FP), columns=['cell1', 'cell2']); fpc['p1'] = (fpc.cell1 + 0.5) * CELL; fpc['p2'] = (fpc.cell2 + 0.5) * CELL
fpc['d2'] = fpc.p2 - np.polyval(P['phi2_poly'], fpc.p1); fpc['b5'] = (np.floor(fpc.p1 / 5) * 5).astype(int)
fpc['on'] = np.abs(fpc.d2) < ON; fpc['off'] = (np.abs(fpc.d2) > OFF[0]) & (np.abs(fpc.d2) < OFF[1]) & ~(fpc.p1.between(-36, -24) & fpc.d2.between(0.4, 2.0))
A = fpc.groupby('b5').agg(A_on=('on', 'sum'), A_off=('off', 'sum')) * CELL ** 2
# ---------- arm a: Gaia only (gaia_tiles), same footprint
g = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(G / 'gaia_tiles/tile_*.parquet')))], ignore_index=True).drop_duplicates('source_id')
g = g[(g.astrometric_params_solved >= 31) & (g.ruwe < 1.4)].reset_index(drop=True)
Cg = np.stack([np.stack([g.pmra_error ** 2, g.pmra_pmdec_corr * g.pmra_error * g.pmdec_error], -1), np.stack([g.pmra_pmdec_corr * g.pmra_error * g.pmdec_error, g.pmdec_error ** 2], -1)], -2)
g['phi1'], g['phi2'], g['mu1'], g['mu2'], Cgg = to_gd1(g.ra.values, g.dec.values, g.pmra.values, g.pmdec.values, Cg); g['gsig'] = np.sqrt((Cgg[:, 0, 0] + Cgg[:, 1, 1]) / 2)
g = g[(g.phi1 >= P1RANGE[0]) & (g.phi1 <= P1RANGE[1])].reset_index(drop=True)
e = ebv_sfd(g.ra.values, g.dec.values); g['G0'] = g.phot_g_mean_mag - RCOEF['G'] * e; g['BR0'] = g.bp_rp - RCOEF['BPRP'] * e
g['d2'] = g.phi2 - np.polyval(P['phi2_poly'], g.phi1); g['cell1'] = np.floor(g.phi1 / CELL).astype(int); g['cell2'] = np.floor(g.phi2 / CELL).astype(int)
t1, t2 = np.polyval(P['mu1_poly'], g.phi1), np.polyval(P['mu2_poly'], g.phi1)
ga = (g.G0 < 20.5) & g.BR0.between(0.3, 1.1) & (g.parallax - 3 * g.parallax_error < 0.2) & (np.hypot(g.mu1 - t1, g.mu2 - t2) < np.maximum(2, 2 * g.gsig)) & (g.gsig < SIGMAX)
on, off = region(g); g['b5'] = (np.floor(g.phi1 / 5) * 5).astype(int)
agg = pd.concat([agg, g[ga & (on | off)].assign(on=on[ga & (on | off)], faint=False).groupby(['b5', 'faint', 'on']).size().rename('n').reset_index().assign(arm='a')])
g[ga & (np.abs(g.d2) < OFF[1])].to_parquet(S_ / 'gaia_only_candidates.parquet', index=False)
# ---------- counts table
rows = []
for (arm, b5), s in agg.groupby(['arm', 'b5']):
    if b5 not in A.index: continue
    a_on, a_off = A.loc[b5, 'A_on'], A.loc[b5, 'A_off']
    for lab, sel in (('all', slice(None)), ('rr<21', ~s.faint), ('rr>=21', s.faint)):
        q = s[sel] if lab != 'all' else s
        n_on, n_off = q[q.on].n.sum(), q[~q.on].n.sum(); k = a_on / a_off if a_off > 0 else np.nan
        exc = n_on - k * n_off; sn = exc / np.sqrt(n_on + k ** 2 * n_off) if n_on + n_off > 0 and np.isfinite(k) else np.nan
        rows.append(dict(arm=arm, phi1_bin=b5, mag=lab, A_on=a_on, A_off=a_off, N_on=n_on, N_off=n_off, bkg_on=k * n_off, excess=exc, SN=sn))
Cn = pd.DataFrame(rows); Cn.to_csv(S_ / 'counts.csv', index=False)
tot = Cn.groupby(['arm', 'mag']).agg(N_on=('N_on', 'sum'), bkg=('bkg_on', 'sum')).reset_index()
tot['excess'] = tot.N_on - tot.bkg; tot['SN'] = tot.excess / np.sqrt(tot.N_on + tot.bkg)    # approx (off area >> on area)
print(tot.round(1).to_string(index=False)); tot.to_csv(S_ / 'counts_total.csv', index=False)
print(Cn[(Cn.mag == 'all')].pivot(index='phi1_bin', columns='arm', values='excess').round(1).to_string())
print('candidates written', len(cand))
