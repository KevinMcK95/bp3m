"""GD-1 full-area selection with the 10-23 prototype rules (gd1_summary_fig.py), for comparison with gd1_full_select.py (10-26).

Rules carried over unchanged from the prototype:
 * PM: Price-Whelan & Bonaca (2018) first-pass box on solar-reflex-corrected stream-frame PMs, -9 < mu_phi1 < -4.5,
   -1.7 < mu_phi2 < 1 mas/yr (astropy Galactocentric v_sun); CFHT sigma_mu (held-out error scale applied) < 2.5 mas/yr.
   No parallax cut (the prototype had none).
 * CMD: CFHT (g-r)_0 vs r_0, MIST 12.6 Gyr [Fe/H] = -2.0 / -2.5.  Half-width at each r_0 = max(0.06, 3 x median sigma(g-r)
   of all point sources in 0.25-mag r_0 bins); the same function of r_0 for every star (no per-star sigma), so the drawn band
   is the mask.  Below the turnoff + 0.1 mag the band is centred on the empirical locus = [Fe/H] = -2.0 MS + offset(M_r):
   binned medians (0.75 mag, >= 3 stars) of the PM-box + CMD stars, quadratic, flat beyond the bins, two iterations.  Above it:
   the isochrone mask (both [Fe/H]) shifted by cshift (here the full-track value, fitted with DM(phi1)).
Generalisations needed for 68 deg of stream (flagged in LAB_NOTEBOOK):
 * the reflex correction and the isochrone use each star's DM(phi1) from full/gd1_track_full.json (prototype: one DM);
   the locus offset is a function of M_r = r_0 - DM(phi1);
 * locus stars are restricted to on-stream |dphi2| < 0.25 (prototype: the whole 15-deg field, where the stream dominated);
 * footprint, on/off regions, spur-box exclusion and the counting statistics are those of gd1_full_select.py, so the arms
   compare like for like.
Arms: c = CFHT PM, b = Gaia PM (5p/6p, RUWE < 1.4), d = best single PM (never combined); all with the CFHT CMD mask.
A second photometric variant 'ls' applies the same CMD rule to LS DR10 (g-r)_0 (isochrone colour / 0.927; LS errors).
Outputs full/select_pw/: counts.csv, counts_total.csv, candidates.parquet, locus.json, fig_pw_cmd.png, fig_pw_sky.png."""
import sys, glob, json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
import astropy.units as u
from astropy.coordinates import SkyCoord, Galactocentric, Galactic, CartesianRepresentation
sys.path.insert(0, str(Path(__file__).parent)); from gd1_common import to_gd1, RCOEF, load_iso, iso_mask
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; O = G / 'full'; S_ = O / 'select_pw'; S_.mkdir(exist_ok=True)
TR = json.load(open(O / 'gd1_track_full.json')); P = {k: np.array(TR[k]) for k in ('phi2_poly', 'mu1_poly', 'mu2_poly', 'dm_poly')}
CSHIFT = TR['delta_ls_gr'] * 0.927   # colour shift fitted jointly with DM(phi1) by gd1_full_track.py (the prototype's 0.20 went with its DM 14.7)
SC = pd.read_csv(O / 'pm_scale.csv'); P1RANGE = TR['phi1_range']
ON, OFF, SIGMAX, CELL, NSIG, W0 = 0.25, (0.75, 3.0), 2.5, 0.05, 3.0, 0.06
BOX = dict(mu1=(-9.0, -4.5), mu2=(-1.7, 1.0)); K = 4.740470463
COLS = ['phi1', 'phi2', 'ra', 'dec', 'r_new', 'r_new_err', 'r_old', 'r_old_err', 'g_new', 'g_new_err', 'g_old', 'g_old_err', 'spread', 'spreaderr',
        'pmra', 'pmdec', 'pm_cxx', 'pm_cyy', 'pm_cxy', 'span', 'ebv_sfd', 'ls_g0', 'ls_r0', 'ls_g_err', 'ls_r_err', 'ls_type', 'gaia_id', 'gaia_ra', 'gaia_dec',
        'gaia_pmra', 'gaia_pmdec', 'gaia_pmra_error', 'gaia_pmdec_error', 'gaia_pmra_pmdec_corr', 'gaia_ruwe', 'gaia_astrometric_params_solved', 'mid']
gc_ = Galactocentric(); vs = gc_.galcen_v_sun; v = (vs.d_xyz if hasattr(vs, 'd_xyz') else vs.xyz).to_value(u.km / u.s)
VG = SkyCoord(CartesianRepresentation(v[0], v[1], v[2], unit=u.km / u.s), frame=Galactic).icrs.cartesian.xyz.to_value(u.km / u.s)

def reflex(ra, dec, d_kpc):
    """solar reflex PM (mas/yr, ICRS east/north) at distance d_kpc (as gd1_summary_fig.reflex_pm, per-star distance)"""
    a, d = np.radians(ra), np.radians(dec)
    ee = np.array([-np.sin(a), np.cos(a), np.zeros_like(a)]); en = np.array([-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)])
    return -(VG @ ee) / (K * d_kpc), -(VG @ en) / (K * d_kpc)

isos = load_iso(); d0 = isos[0]; C0 = (d0.CFHT_g - d0.CFHT_r).values; M0 = d0.CFHT_r.values; KTO = int(np.argmin(C0)); O0 = np.argsort(M0[:KTO + 1])
iso_ms = lambda Mr: np.interp(Mr, M0[:KTO + 1][O0], C0[:KTO + 1][O0], left=np.nan, right=np.nan)      # MS colour at absolute M_r
MR_LO = float(np.nanmin(M0[:KTO + 1])) + 0.1
LSF = 1 / 0.927                                                                                       # CFHT -> LS g-r slope (prototype xmatch)

def file_cols(f):
    import pyarrow.parquet as pq; have = set(pq.ParquetFile(f).schema.names); return [c for c in COLS if c in have]

def prep(f):
    d = pd.read_parquet(f, columns=file_cols(f))
    for c in COLS:
        if c not in d: d[c] = np.nan
    d = d[(d.phi1 >= P1RANGE[0]) & (d.phi1 <= P1RANGE[1])].reset_index(drop=True); e = d.ebv_sfd.values
    r_cf = np.where(np.isfinite(d.r_new), d.r_new, d.r_old)
    d['rr'] = np.where(np.isfinite(r_cf), r_cf - RCOEF['r'] * e, d.ls_r0)
    d['pt'] = np.where(np.isfinite(d.spread), d.spread - 2 * d.spreaderr < 0.003, d.ls_type.astype(str) == 'PSF')
    d['d2'] = d.phi2 - np.polyval(P['phi2_poly'], d.phi1); d['dm'] = np.polyval(P['dm_poly'], d.phi1); d['Mr'] = d.rr - d.dm
    gnew = np.isfinite(d.g_new) & np.isfinite(d.r_new); gold = np.isfinite(d.g_old) & np.isfinite(d.r_old)
    d['cf_gr'] = np.where(gnew, d.g_new - d.r_new, np.where(gold, d.g_old - d.r_old, np.nan)) - (RCOEF['g'] - RCOEF['r']) * e
    d['cf_gr_err'] = np.where(gnew, np.hypot(d.g_new_err, d.r_new_err), np.where(gold, np.hypot(d.g_old_err, d.r_old_err), np.nan))
    d['ls_gr'] = d.ls_g0 - d.ls_r0; d['ls_gr_err'] = np.hypot(d.ls_g_err, d.ls_r_err)
    dk = 10 ** (d.dm.values / 5 + 1) / 1e3
    rx, ry = reflex(d.ra.values, d.dec.values, dk)
    C = np.stack([np.stack([d.pm_cxx, d.pm_cxy], -1), np.stack([d.pm_cxy, d.pm_cyy], -1)], -2)
    _, _, d['cmu1'], d['cmu2'], Cc = to_gd1(d.ra.values, d.dec.values, d.pmra.values - rx, d.pmdec.values - ry, C)
    sc = np.ones(len(d))
    for r in SC.itertuples():
        m = (d.span >= r.span_lo) & (d.span < r.span_hi) & (np.clip(d.rr, 15, 22.99) >= r.r_lo) & (np.clip(d.rr, 15, 22.99) < r.r_lo + 1); sc[m.values] = r.scale
    d['csig'] = sc * np.sqrt((Cc[:, 0, 0] + Cc[:, 1, 1]) / 2)
    ge, gd_, gcr = d.gaia_pmra_error, d.gaia_pmdec_error, d.gaia_pmra_pmdec_corr
    Cg = np.stack([np.stack([ge ** 2, gcr * ge * gd_], -1), np.stack([gcr * ge * gd_, gd_ ** 2], -1)], -2)
    _, _, d['gmu1'], d['gmu2'], Cgg = to_gd1(d.gaia_ra.values, d.gaia_dec.values, d.gaia_pmra.values - rx, d.gaia_pmdec.values - ry, Cg)
    d['gsig'] = np.sqrt((Cgg[:, 0, 0] + Cgg[:, 1, 1]) / 2)
    gok = (d.gaia_id > 0) & (d.gaia_astrometric_params_solved >= 31) & (d.gaia_ruwe < 1.4) & np.isfinite(d.gmu1)
    box = lambda m1, m2: (m1 > BOX['mu1'][0]) & (m1 < BOX['mu1'][1]) & (m2 > BOX['mu2'][0]) & (m2 < BOX['mu2'][1])
    d['pm_b'] = gok & box(d.gmu1, d.gmu2) & (d.gsig < SIGMAX)
    d['pm_c'] = np.isfinite(d.cmu1) & box(d.cmu1, d.cmu2) & (d.csig < SIGMAX)
    useg = gok & (d.gsig < np.where(np.isfinite(d.csig), d.csig, np.inf))
    d['pm_d'] = np.where(useg, d.pm_b, d.pm_c) & (useg | np.isfinite(d.cmu1))
    d['cell1'] = np.floor(d.phi1 / CELL).astype(int); d['cell2'] = np.floor(d.phi2 / CELL).astype(int)
    return d

strips = sorted(glob.glob(str(O / 'strips/strip_*.parquet')))
# ---------- pass 1: footprint, median colour errors per 0.25-mag r_0 bin (all point sources), PM-box stars for the locus
RB = np.arange(16, 24.6, 0.25); RC = 0.5 * (RB[:-1] + RB[1:])
cells = []; Kp = []; errs = {k: [[] for _ in RC] for k in ('cf', 'ls')}
for f in strips:
    d = prep(f); cells.append(d[np.isfinite(d.cmu1)].groupby(['cell1', 'cell2']).size())
    p = d[d.pt & d.rr.between(16, 24.5)]; ib = np.clip(np.digitize(p.rr, RB) - 1, 0, len(RC) - 1)
    for k, col in (('cf', 'cf_gr_err'), ('ls', 'ls_gr_err')):
        v = p[col].values; ok = np.isfinite(v)
        for j in np.unique(ib[ok]): errs[k][j].append(v[ok & (ib == j)])
    Kp.append(d[d.pt & d.rr.between(16, 24.5) & (np.abs(d.d2) < ON) & (d.pm_b | d.pm_c | d.pm_d)])
cells = pd.concat(cells).groupby(level=[0, 1]).sum(); FP = set(cells[cells >= 3].index)
Kp = pd.concat(Kp, ignore_index=True); Kp = Kp[[(a, b) in FP for a, b in zip(Kp.cell1, Kp.cell2)]].reset_index(drop=True)
MED = {}; HALFW = {}
for k in ('cf', 'ls'):
    med = np.array([np.median(np.concatenate(x)) if len(x) else np.nan for x in errs[k]]); ok = np.isfinite(med); MED[k] = med
    HALFW[k] = (lambda rc, me: (lambda r: np.maximum(W0, NSIG * np.interp(r, rc, me))))(RC[ok], med[ok])
print(f'footprint cells {len(FP)} ({len(FP) * CELL ** 2:.1f} deg2); on-stream PM-box point sources {len(Kp)}', flush=True)
print('median sigma(g-r) per r_0 bin (CFHT | LS):', ' '.join(f'{r:.2f}:{a:.3f}|{b:.3f}' for r, a, b in zip(RC[::4], MED['cf'][::4], MED['ls'][::4])), flush=True)
VAR = dict(cf=('cf_gr', 1.0, 'cf_gr_err'), ls=('ls_gr', LSF, 'ls_gr_err'))

def cmd_mask(d, k, off):
    col, fac, _ = VAR[k]; c = d[col].values; hw = HALFW[k](d.rr.values); Mr = d.Mr.values; out = np.zeros(len(d), bool)
    ms = Mr >= MR_LO; out[ms] = np.abs(c[ms] - fac * (iso_ms(Mr[ms]) + off(Mr[ms]))) < hw[ms]
    up = ~ms & np.isfinite(c)
    if up.any():   # above the turnoff: prototype isochrone mask (both [Fe/H]), cshift, same half-width rule (colour scaled for LS)
        isos_k = [x.assign(CFHT_g=x.CFHT_r + fac * (x.CFHT_g - x.CFHT_r)) for x in isos]
        out[up] = iso_mask(c[up], Mr[up], isos_k, 0.0, color_err=hw[up] / NSIG, cshift=fac * CSHIFT, nsig=NSIG)
    return out & np.isfinite(c)

def fit_offset(sel, k):
    col, fac, _ = VAR[k]; dd = sel[col].values / fac - iso_ms(sel.Mr.values); ok = np.isfinite(dd); rows = []
    rb = np.arange(np.floor(MR_LO * 4) / 4, 24.6 - 14.2, 0.75)
    for lo, hi in zip(rb[:-1], rb[1:]):
        m = ok & (sel.Mr.values >= lo) & (sel.Mr.values < hi)
        if m.sum() >= 3: rows.append((0.5 * (lo + hi), np.median(dd[m]), 1.2533 * 1.4826 * np.median(np.abs(dd[m] - np.median(dd[m]))) / np.sqrt(m.sum()) + 0.005, int(m.sum())))
    T = np.array(rows); cf = np.polyfit(T[:, 0], T[:, 1], 2, w=1 / T[:, 2]) if len(T) >= 4 else np.array([0, 0, np.median(T[:, 1])])
    return (lambda r: np.polyval(cf, np.clip(r, T[:, 0].min(), T[:, 0].max()))), T, cf

# ---------- locus: start from the isochrone (zero offset) inside the isochrone band, iterate twice (prototype)
OFFS = {}; LOC = {}
for k in ('cf', 'ls'):
    pm = Kp.pm_d if k == 'cf' else (Kp.pm_d | Kp.pm_b)
    hw = HALFW[k](Kp.rr.values); col, fac, _ = VAR[k]
    isos_k = [x.assign(CFHT_g=x.CFHT_r + fac * (x.CFHT_g - x.CFHT_r)) for x in isos]
    c0 = np.isfinite(Kp[col]) & iso_mask(np.nan_to_num(Kp[col].values, nan=9), Kp.Mr.values, isos_k, 0.0, color_err=hw / NSIG, cshift=fac * CSHIFT, nsig=NSIG)
    sel = Kp[pm & c0 & (Kp.Mr >= MR_LO)]
    for it in range(2):
        off, T, cf = fit_offset(sel, k); m = cmd_mask(Kp, k, off); sel = Kp[pm & m & (Kp.Mr >= MR_LO)]
    OFFS[k] = off; LOC[k] = dict(poly=cf.tolist(), bins=T.tolist(), n_locus_stars=int(len(sel)), MR_LO=MR_LO, cshift=CSHIFT,
                                 halfwidth=dict(r0=RC.tolist(), med_sigma=MED[k].tolist()))
    print(f'locus {k}: {len(sel)} stars; offset vs [Fe/H]=-2.0 MS (M_r, offset, err, n): ' + '; '.join(f'{t[0]:.2f} {t[1]:+.3f}+-{t[2]:.3f} [{int(t[3])}]' for t in T), flush=True)
json.dump(LOC, open(S_ / 'locus.json', 'w'), indent=1)

# ---------- pass 2: counts per arm (PM box x CMD variant), candidates
def region(d):
    fp = np.array([(a, b) in FP for a, b in zip(d.cell1, d.cell2)])
    spur = d.phi1.between(-36, -24) & d.d2.between(0.4, 2.0)
    return fp & (np.abs(d.d2) < ON), fp & (np.abs(d.d2) > OFF[0]) & (np.abs(d.d2) < OFF[1]) & ~spur
cand = []; agg = []; ncov = np.zeros(3)
for f in strips:
    d = prep(f); d = d[d.pt & d.rr.between(16, 24.5)].reset_index(drop=True)
    if not len(d): continue
    d['cmd_cf'] = cmd_mask(d, 'cf', OFFS['cf']); d['cmd_ls'] = cmd_mask(d, 'ls', OFFS['ls'])
    d['cmd_any'] = np.where(np.isfinite(d.cf_gr), d.cmd_cf, d.cmd_ls)      # CFHT colour where measured, else LS (one colour per star)
    on, off = region(d); d['on'], d['off'] = on, off; d['b5'] = (np.floor(d.phi1 / 5) * 5).astype(int); d['faint'] = d.rr >= 21
    w = d.on & np.isfinite(d.cmu1); ncov += [w.sum(), (w & np.isfinite(d.cf_gr)).sum(), (w & np.isfinite(d.ls_gr)).sum()]
    for cmd in ('cf', 'ls', 'any'):
        for arm in 'bcd':
            m = d[f'cmd_{cmd}'] & d[f'pm_{arm}']
            agg.append(d[m & (on | off)].groupby(['b5', 'faint', 'on']).size().rename('n').reset_index().assign(arm=f'{arm}_{cmd}'))
    cand.append(d[(d.cmd_cf | d.cmd_ls) & (d.pm_b | d.pm_c | d.pm_d) & (np.abs(d.d2) < OFF[1])])
print(f'on-stream point sources with a CFHT PM: {int(ncov[0])}; with CFHT g-r {ncov[1] / ncov[0]:.3f}, with LS g-r {ncov[2] / ncov[0]:.3f}', flush=True)
cand = pd.concat(cand, ignore_index=True); cand.to_parquet(S_ / 'candidates.parquet', index=False)
agg = pd.concat(agg).groupby(['arm', 'b5', 'faint', 'on']).n.sum().reset_index()
fpc = pd.DataFrame(list(FP), columns=['cell1', 'cell2']); fpc['p1'] = (fpc.cell1 + 0.5) * CELL; fpc['p2'] = (fpc.cell2 + 0.5) * CELL
fpc['d2'] = fpc.p2 - np.polyval(P['phi2_poly'], fpc.p1); fpc['b5'] = (np.floor(fpc.p1 / 5) * 5).astype(int)
fpc['on'] = np.abs(fpc.d2) < ON; fpc['off'] = (np.abs(fpc.d2) > OFF[0]) & (np.abs(fpc.d2) < OFF[1]) & ~(fpc.p1.between(-36, -24) & fpc.d2.between(0.4, 2.0))
A = fpc.groupby('b5').agg(A_on=('on', 'sum'), A_off=('off', 'sum')) * CELL ** 2
rows = []
for (arm, b5), s in agg.groupby(['arm', 'b5']):
    if b5 not in A.index: continue
    a_on, a_off = A.loc[b5, 'A_on'], A.loc[b5, 'A_off']
    for lab, sel in (('all', slice(None)), ('rr<21', ~s.faint), ('rr>=21', s.faint)):
        q = s[sel] if lab != 'all' else s
        n_on, n_off = q[q.on].n.sum(), q[~q.on].n.sum(); k = a_on / a_off if a_off > 0 else np.nan
        exc = n_on - k * n_off; sn = exc / np.sqrt(n_on + k ** 2 * n_off) if n_on + n_off > 0 and np.isfinite(k) else np.nan
        rows.append(dict(arm=arm, phi1_bin=b5, mag=lab, A_on=a_on, A_off=a_off, N_on=n_on, N_off=n_off, bkg_on=k * n_off, var_bkg=k ** 2 * n_off, excess=exc, SN=sn))
Cn = pd.DataFrame(rows); Cn.to_csv(S_ / 'counts.csv', index=False)
tot = Cn.groupby(['arm', 'mag']).agg(N_on=('N_on', 'sum'), bkg=('bkg_on', 'sum'), var_bkg=('var_bkg', 'sum')).reset_index()
tot['excess'] = tot.N_on - tot.bkg; tot['SN'] = tot.excess / np.sqrt(tot.N_on + tot.var_bkg); tot['purity'] = tot.excess / tot.N_on
pd.set_option('display.width', 200); print(tot.round(2).to_string(index=False)); tot.to_csv(S_ / 'counts_total.csv', index=False)

# ---------- figures: CMD with the band (CFHT and LS), sky of arm d_any
on = cand[cand.on & cand.pm_d]; off_ = cand[cand.off & cand.pm_d]; kA = A.A_on.sum() / A.A_off.sum()
fig, ax = plt.subplots(1, 2, figsize=(13, 6.5))
for a, k, xl in ((ax[0], 'cf', '(g-r)$_0$ CFHT'), (ax[1], 'ls', '(g-r)$_0$ LS DR10')):
    col, fac, _ = VAR[k]; Mr = np.linspace(MR_LO, 24.5 - 14.3, 200); rr = Mr + 14.3; loc = fac * (iso_ms(Mr) + OFFS[k](Mr)); hw = HALFW[k](rr)
    a.scatter(off_[col], off_.Mr, s=2, c='0.6', alpha=min(1, 3 * kA), label=f'off-stream PM box (area ratio {kA:.2f})')
    s = on[on[f'cmd_{k}']]; a.scatter(on[col], on.Mr, s=3, c='0.3', label='on-stream PM box')
    a.scatter(s[col], s.Mr, s=7, c='r', label=f'on-stream PM box + CMD ({len(s)})')
    a.plot(loc - hw, Mr, 'k--', lw=1); a.plot(loc + hw, Mr, 'k--', lw=1, label='band: locus +- max(0.06, 3 x median sigma) at DM 14.3')
    for x in isos: a.plot(fac * (x.CFHT_g - x.CFHT_r) + fac * CSHIFT, x.CFHT_r, 'b-', lw=0.6)
    a.set_xlim(-0.3, 1.3); a.set_ylim(10.4, 1.5); a.set_xlabel(xl); a.set_ylabel('M$_r$ = r$_0$ - DM($\\varphi_1$)'); a.legend(fontsize=7, loc='lower left')
fig.suptitle('Prototype (10-23) rules over the full area: PWB18 reflex-corrected PM box (best single PM), isochrone + empirical offset, median-sigma band', fontsize=10)
fig.tight_layout(); fig.savefig(S_ / 'fig_pw_cmd.png', dpi=130); plt.close(fig)
fig, ax = plt.subplots(2, 1, figsize=(15, 7), sharex=True, layout='constrained')
x = cand[cand.pm_d & cand.cmd_any]
for a, s, lab in ((ax[0], x[x.rr < 21], 'r$_0$ < 21'), (ax[1], x[x.rr >= 21], 'r$_0$ >= 21')):
    sc_ = a.scatter(s.phi1, s.phi2, c=s.rr, s=2, cmap='viridis_r', vmin=16, vmax=24.5); a.set_title(f'PWB18 box + CMD band (arm d_any), {lab}: {len(s)} stars', fontsize=9)
    xx = np.linspace(*P1RANGE, 200); a.plot(xx, np.polyval(P['phi2_poly'], xx) + ON, 'c-', lw=0.5); a.plot(xx, np.polyval(P['phi2_poly'], xx) - ON, 'c-', lw=0.5)
    a.set_ylabel('$\\varphi_2$'); a.set_ylim(-3.5, 3.5)
ax[1].set_xlabel('$\\varphi_1$ (deg)'); fig.colorbar(sc_, ax=list(ax), pad=0.01, label='r$_0$')
fig.savefig(S_ / 'fig_pw_sky.png', dpi=130, bbox_inches='tight'); plt.close(fig)
print('done; candidates', len(cand))
