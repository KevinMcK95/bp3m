"""GD-1 full area: empirical CMD loci in every photometric band we have, built with the 10-23 prototype process
(gd1_summary_fig.py), applied colour by colour.

Process, per colour k (and per photometric system s where a survey has two):
  locus_k,s(M_r) = MIST 12.6 Gyr [Fe/H] = -2.0 main-sequence colour in that system's filters + an empirical offset
  offset_k,s(M_r).  The offset is a quadratic through 0.75-mag binned medians (>= 3 stars) of the training members, flat
  beyond the binned range.  Half-width at r_0 = max(0.06, 3 x sqrt(median sigma_k(r_0)^2 + s_int,k^2)):
    - median sigma_k is over ALL point sources in 0.25-mag r_0 bins, so the drawn band is the mask (no per-star sigma);
    - s_int,k is the intrinsic member scatter measured from the training members at r_0 < 20.5 (robust sd^2 minus median
      sigma^2, floored at 0).  This extends the prototype, whose g-r band had no intrinsic term; it is needed for u-g and
      W1-W2.
  Above the turnoff + 0.1 mag the prototype isochrone mask is used (both [Fe/H]; nearest branch within +-0.15 mag), shifted
  by the offset at the turnoff.
Training members: on-stream |dphi2| < 0.25 in the footprint, point-like, PWB18 box on reflex-corrected PMs (best single PM;
CFHT sigma error-scaled, < 2.5 mas/yr), M_r = r_0 - DM(phi1).
  - start: LS g-r inside +-0.15 of the DECam isochrone;
  - then two iterations with membership = passes every available colour.
Colours (adjacent bands within each survey; each survey is a separate set of images, so no detection enters two colours of
different surveys):
  LS DR10    g-r, r-z, r-i, i-z (DECam only), z-W1, W1-W2.  DECam isochrone; WISE Vega->AB +2.699 / +3.339.  Optical offsets
             fitted separately for BASS/MzLS (release < 10000) and DECam (>= 10000).  W1/W2 dereddened here with R = 0.184 /
             0.113 x LS ebv (not fetched with mw_transmission).
  SDSS DR17  u-g, g-r, r-i, i-z (clean = 1).  SDSS isochrone.
  CFHT       g-r, r-i (same filter generation for both bands; i_new / i_old isochrone).
  Gaia DR3   BP-RP (G0 < 21; |C*| < 3 sigma_C*, Riello+21), errors from gaia_tiles_phot/ (fetch_gaia_photerr.py).
A colour is used for a star when both magnitudes exist and sigma_k < 0.3.  Photometric selections:
  all  = passes every available colour (>= 1);
  tol1 = at most one failure among >= 3 available;
  lsgr = LS g-r alone (comparison).
PM arms:
  box = PWB18 box (prototype, no parallax cut);
  trk = circle of radius max(2, 2 sigma) about the Gaia track + parallax cut (gd1_full_select.py).
Leave-one-out test per colour: among PM-box stars that pass every OTHER available colour and have colour k, the fraction of
the background-subtracted on-stream excess that passes k (efficiency) and the fraction of the scaled off-stream background
it removes (rejection).
Footprint / on / off / spur exclusion / S/N exactly as gd1_full_select.py.  Outputs full/select_allbands/."""
import sys, glob, json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
import astropy.units as u
from astropy.coordinates import SkyCoord, Galactocentric, Galactic, CartesianRepresentation
sys.path.insert(0, str(Path(__file__).parent)); from gd1_common import to_gd1, RCOEF, iso_mask
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; O = G / 'full'; S_ = O / 'select_allbands'; S_.mkdir(exist_ok=True)
TR = json.load(open(O / 'gd1_track_full.json')); P = {k: np.array(TR[k]) for k in ('phi2_poly', 'mu1_poly', 'mu2_poly', 'dm_poly')}
SC = pd.read_csv(O / 'pm_scale.csv'); P1RANGE = TR['phi1_range']
ON, OFF, SIGMAX, CELL, NSIG, W0 = 0.25, (0.75, 3.0), 2.5, 0.05, 3.0, 0.06
BOX = dict(mu1=(-9.0, -4.5), mu2=(-1.7, 1.0)); KV = 4.740470463; DM_PLOT = 14.35
VEGA_AB = dict(WISE_W1=2.699, WISE_W2=3.339); R_W = dict(w1=0.184, w2=0.113)

# ---------- isochrones: every system at log age 10.10, [Fe/H] -2.0 and -2.5, phase <= 2, joined on EEP
def read_iso(system, fe, age_log=10.10):
    f = glob.glob(str(G / f'isochrones/MIST_v1.2_vvcrit0.4_{system}/MIST_v1.2_feh_{fe}_*.iso.cmd'))
    if not f: raise FileNotFoundError(f'MIST {system} {fe} missing')
    names = None; rows = []
    for line in open(f[0]):
        if line.startswith('# EEP'): names = line[1:].split()
        elif line.startswith('#') or not line.strip(): continue
        else: rows.append(line.split())
    d = pd.DataFrame(np.array(rows, float), columns=names); a = d.log10_isochrone_age_yr.values
    return d[np.isclose(a, a[np.argmin(np.abs(a - age_log))]) & (d.phase <= 2)].set_index('EEP')
ISOS = []
for fe in ('m2.00', 'm2.50'):
    parts = [read_iso(s, fe) for s in ('CFHTugriz', 'DECam', 'SDSSugriz', 'UBVRIplus', 'WISE')]
    keep = [['CFHT_u', 'CFHT_g', 'CFHT_r', 'CFHT_i_new', 'CFHT_i_old', 'CFHT_z', 'phase'], ['DECam_g', 'DECam_r', 'DECam_i', 'DECam_z'],
            ['SDSS_u', 'SDSS_g', 'SDSS_r', 'SDSS_i', 'SDSS_z'], ['Gaia_G_EDR3', 'Gaia_BP_EDR3', 'Gaia_RP_EDR3'], ['WISE_W1', 'WISE_W2']]
    j = parts[0][keep[0]]
    for p, k in zip(parts[1:], keep[1:]): j = j.join(p[k], how='inner')
    for b, v in VEGA_AB.items(): j[b] = j[b] + v
    ISOS.append(j.sort_index().reset_index())
# colour definitions: name -> (star colour fn, star error fn, isochrone colour columns, availability fn, system-split fn or None)
ls_sys = lambda d: np.where(d.ls_release >= 10000, 'S', 'N')
def mag_ok(*cols):
    return lambda d: np.all([np.isfinite(d[c].values) for c in cols], axis=0)
COL = {
    'ls_gr': ('ls_g0', 'ls_r0', ('DECam_g', 'DECam_r'), ls_sys),
    'ls_rz': ('ls_r0', 'ls_z0', ('DECam_r', 'DECam_z'), ls_sys),
    'ls_ri': ('ls_r0', 'ls_i0', ('DECam_r', 'DECam_i'), ls_sys),
    'ls_iz': ('ls_i0', 'ls_z0', ('DECam_i', 'DECam_z'), ls_sys),
    'ls_zw1': ('ls_z0', 'ls_w1d', ('DECam_z', 'WISE_W1'), ls_sys),
    'ls_w12': ('ls_w1d', 'ls_w2d', ('WISE_W1', 'WISE_W2'), None),
    'sd_ug': ('sd_u0', 'sd_g0', ('SDSS_u', 'SDSS_g'), None),
    'sd_gr': ('sd_g0', 'sd_r0', ('SDSS_g', 'SDSS_r'), None),
    'sd_ri': ('sd_r0', 'sd_i0', ('SDSS_r', 'SDSS_i'), None),
    'sd_iz': ('sd_i0', 'sd_z0', ('SDSS_i', 'SDSS_z'), None),
    'cf_gr': ('cf_g0', 'cf_r0g', ('CFHT_g', 'CFHT_r'), None),
    'cf_ri': ('cf_r0i', 'cf_i0', ('CFHT_r', 'CFHT_i'), lambda d: np.where(d.cf_i_gen == 1, 'new', 'old')),
    'ga_bprp': ('ga_bp0', 'ga_rp0', ('Gaia_BP_EDR3', 'Gaia_RP_EDR3'), None),
}
KS = list(COL)
def iso_cols(k, sysv):
    a, b = COL[k][2]
    if k == 'cf_ri': b = 'CFHT_i_new' if sysv == 'new' else 'CFHT_i_old'
    return a, b
def iso_colour(k, sysv, i=0):
    a, b = iso_cols(k, sysv); return (ISOS[i][a] - ISOS[i][b]).values
MREF = ISOS[0].CFHT_r.values; C0 = (ISOS[0].CFHT_g - ISOS[0].CFHT_r).values; KTO = int(np.argmin(C0));   # bluest point = turnoff
MS = slice(0, KTO + 1); OMS = np.argsort(MREF[MS]); MR_LO = float(np.nanmin(MREF[MS])) + 0.1
def iso_ms(k, sysv, Mr):
    c = iso_colour(k, sysv)[MS]; return np.interp(Mr, MREF[MS][OMS], c[OMS], left=np.nan, right=np.nan)

# ---------- Gaia photometric errors
GP = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(G / 'gaia_tiles_phot/tile_*.parquet')))], ignore_index=True).drop_duplicates('source_id')
nt = len(pd.read_csv(G / 'gaia_tiles_phot/tiles.csv')); nf = len(glob.glob(str(G / 'gaia_tiles_phot/tile_*.parquet')))
if nf != nt: raise RuntimeError(f'gaia_tiles_phot incomplete: {nf}/{nt} tiles')
GP = GP.set_index('source_id')

gc_ = Galactocentric(); vs = gc_.galcen_v_sun; v = (vs.d_xyz if hasattr(vs, 'd_xyz') else vs.xyz).to_value(u.km / u.s)
VG = SkyCoord(CartesianRepresentation(v[0], v[1], v[2], unit=u.km / u.s), frame=Galactic).icrs.cartesian.xyz.to_value(u.km / u.s)
def reflex(ra, dec, d_kpc):
    a, d = np.radians(ra), np.radians(dec)
    ee = np.array([-np.sin(a), np.cos(a), np.zeros_like(a)]); en = np.array([-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)])
    return -(VG @ ee) / (KV * d_kpc), -(VG @ en) / (KV * d_kpc)

COLS = ['phi1', 'phi2', 'ra', 'dec', 'r_new', 'r_new_err', 'r_old', 'r_old_err', 'g_new', 'g_new_err', 'g_old', 'g_old_err', 'i_new', 'i_new_err',
        'i_old', 'i_old_err', 'spread', 'spreaderr', 'pmra', 'pmdec', 'pm_cxx', 'pm_cyy', 'pm_cxy', 'span', 'ebv_sfd', 'ls_g0', 'ls_r0', 'ls_i0', 'ls_z0',
        'ls_w10', 'ls_w20', 'ls_g_err', 'ls_r_err', 'ls_i_err', 'ls_z_err', 'ls_w1_err', 'ls_w2_err', 'ls_type', 'ls_release', 'ls_ebv', 'sd_u0', 'sd_g0',
        'sd_r0', 'sd_i0', 'sd_z0', 'sd_u_err', 'sd_g_err', 'sd_r_err', 'sd_i_err', 'sd_z_err', 'sd_clean', 'gaia_id', 'gaia_ra', 'gaia_dec', 'gaia_pmra',
        'gaia_pmdec', 'gaia_pmra_error', 'gaia_pmdec_error', 'gaia_pmra_pmdec_corr', 'gaia_parallax', 'gaia_parallax_error', 'gaia_ruwe',
        'gaia_astrometric_params_solved', 'gaia_phot_g_mean_mag', 'gaia_phot_bp_mean_mag', 'gaia_phot_rp_mean_mag', 'gaia_bp_rp']
def file_cols(f):
    import pyarrow.parquet as pq; have = set(pq.ParquetFile(f).schema.names); return [c for c in COLS if c in have]

def cstar_ok(c, bprp, g):
    x = bprp; f = np.where(x < 0.5, 1.154360 + 0.033772 * x + 0.032277 * x ** 2, 1.162004 + 0.011464 * x + 0.049255 * x ** 2 - 0.005879 * x ** 3)
    return np.abs(c - f) < 3 * (0.0059898 + 8.817481e-12 * g ** 7.618399)

def prep(f):
    d = pd.read_parquet(f, columns=file_cols(f))
    for c in COLS:
        if c not in d: d[c] = np.nan
    d = d[(d.phi1 >= P1RANGE[0]) & (d.phi1 <= P1RANGE[1])].reset_index(drop=True); e = d.ebv_sfd.values
    r_cf = np.where(np.isfinite(d.r_new), d.r_new, d.r_old)
    d['rr'] = np.where(np.isfinite(r_cf), r_cf - RCOEF['r'] * e, d.ls_r0)
    d['pt'] = np.where(np.isfinite(d.spread), d.spread - 2 * d.spreaderr < 0.003, d.ls_type.astype(str) == 'PSF')
    d = d[d.pt & d.rr.between(16, 24.5)].reset_index(drop=True); e = d.ebv_sfd.values
    d['d2'] = d.phi2 - np.polyval(P['phi2_poly'], d.phi1); d['dm'] = np.polyval(P['dm_poly'], d.phi1); d['Mr'] = d.rr - d.dm
    # magnitudes per colour (dereddened) and errors
    d['ls_w1d'] = d.ls_w10 - R_W['w1'] * d.ls_ebv; d['ls_w2d'] = d.ls_w20 - R_W['w2'] * d.ls_ebv
    sd_ok = d.sd_clean == 1
    for b in 'ugriz': d[f'sd_{b}0'] = np.where(sd_ok, d[f'sd_{b}0'], np.nan)
    gnew = np.isfinite(d.g_new) & np.isfinite(d.r_new); gold = np.isfinite(d.g_old) & np.isfinite(d.r_old)
    d['cf_g0'] = np.where(gnew, d.g_new, np.where(gold, d.g_old, np.nan)) - RCOEF['g'] * e
    d['cf_r0g'] = np.where(gnew, d.r_new, np.where(gold, d.r_old, np.nan)) - RCOEF['r'] * e
    ge_ = np.where(gnew, np.hypot(d.g_new_err, d.r_new_err), np.where(gold, np.hypot(d.g_old_err, d.r_old_err), np.nan))
    inew = np.isfinite(d.i_new) & np.isfinite(d.r_new); iold = ~inew & np.isfinite(d.i_old) & np.isfinite(d.r_old)
    d['cf_i_gen'] = np.where(inew, 1, np.where(iold, 0, -1))
    d['cf_r0i'] = np.where(inew, d.r_new, np.where(iold, d.r_old, np.nan)) - RCOEF['r'] * e
    d['cf_i0'] = np.where(inew, d.i_new, np.where(iold, d.i_old, np.nan)) - RCOEF['i'] * e
    ie_ = np.where(inew, np.hypot(d.i_new_err, d.r_new_err), np.where(iold, np.hypot(d.i_old_err, d.r_old_err), np.nan))
    gid = d.gaia_id.fillna(-1).astype(np.int64).values; hasg = gid > 0
    fb = np.full(len(d), np.nan); fr = np.full(len(d), np.nan); cx = np.full(len(d), np.nan)
    if hasg.any():
        J = GP.reindex(gid[hasg]); fb[hasg] = J.phot_bp_mean_flux_over_error.values; fr[hasg] = J.phot_rp_mean_flux_over_error.values; cx[hasg] = J.phot_bp_rp_excess_factor.values
    G0 = d.gaia_phot_g_mean_mag - RCOEF['G'] * e
    gaok = hasg & (G0 < 21) & cstar_ok(cx, d.gaia_bp_rp.values, d.gaia_phot_g_mean_mag.values)
    d['ga_bp0'] = np.where(gaok, d.gaia_bp_rp - RCOEF['BPRP'] * e, np.nan); d['ga_rp0'] = np.where(gaok, 0.0, np.nan)    # colour carried in bp0
    err = dict(ls_gr=np.hypot(d.ls_g_err, d.ls_r_err), ls_rz=np.hypot(d.ls_r_err, d.ls_z_err), ls_ri=np.hypot(d.ls_r_err, d.ls_i_err),
               ls_iz=np.hypot(d.ls_i_err, d.ls_z_err), ls_zw1=np.hypot(d.ls_z_err, d.ls_w1_err), ls_w12=np.hypot(d.ls_w1_err, d.ls_w2_err),
               sd_ug=np.hypot(d.sd_u_err, d.sd_g_err), sd_gr=np.hypot(d.sd_g_err, d.sd_r_err), sd_ri=np.hypot(d.sd_r_err, d.sd_i_err),
               sd_iz=np.hypot(d.sd_i_err, d.sd_z_err), cf_gr=ge_, cf_ri=ie_, ga_bprp=1.0857 * np.sqrt(1 / fb ** 2 + 1 / fr ** 2))
    for k in KS:
        a, b = COL[k][0], COL[k][1]; c = (d[a] - d[b]).values; s = np.asarray(err[k], float)
        ok = np.isfinite(c) & np.isfinite(s) & (s < 0.3)
        d[k] = np.where(ok, c, np.nan); d[f'{k}_e'] = np.where(ok, s, np.nan)
        d[f'{k}_s'] = COL[k][3](d) if COL[k][3] is not None else 'all'
    # PMs: reflex-corrected (box) and observed (track circle)
    dk = 10 ** (d.dm.values / 5 + 1) / 1e3; rx, ry = reflex(d.ra.values, d.dec.values, dk)
    C = np.stack([np.stack([d.pm_cxx, d.pm_cxy], -1), np.stack([d.pm_cxy, d.pm_cyy], -1)], -2)
    _, _, d['cmu1'], d['cmu2'], Cc = to_gd1(d.ra.values, d.dec.values, d.pmra.values - rx, d.pmdec.values - ry, C)
    _, _, o1, o2 = to_gd1(d.ra.values, d.dec.values, d.pmra.values, d.pmdec.values)
    sc = np.ones(len(d))
    for r in SC.itertuples():
        m = (d.span >= r.span_lo) & (d.span < r.span_hi) & (np.clip(d.rr, 15, 22.99) >= r.r_lo) & (np.clip(d.rr, 15, 22.99) < r.r_lo + 1); sc[m.values] = r.scale
    d['csig'] = sc * np.sqrt((Cc[:, 0, 0] + Cc[:, 1, 1]) / 2)
    ge, gd_, gcr = d.gaia_pmra_error, d.gaia_pmdec_error, d.gaia_pmra_pmdec_corr
    Cg = np.stack([np.stack([ge ** 2, gcr * ge * gd_], -1), np.stack([gcr * ge * gd_, gd_ ** 2], -1)], -2)
    _, _, d['gmu1'], d['gmu2'], Cgg = to_gd1(d.gaia_ra.values, d.gaia_dec.values, d.gaia_pmra.values - rx, d.gaia_pmdec.values - ry, Cg)
    _, _, g1, g2 = to_gd1(d.gaia_ra.values, d.gaia_dec.values, d.gaia_pmra.values, d.gaia_pmdec.values)
    d['gsig'] = np.sqrt((Cgg[:, 0, 0] + Cgg[:, 1, 1]) / 2)
    gok = (d.gaia_id > 0) & (d.gaia_astrometric_params_solved >= 31) & (d.gaia_ruwe < 1.4) & np.isfinite(d.gmu1)
    useg = gok & (d.gsig < np.where(np.isfinite(d.csig), d.csig, np.inf)); hasc = np.isfinite(d.cmu1)
    box = lambda m1, m2, s: (m1 > BOX['mu1'][0]) & (m1 < BOX['mu1'][1]) & (m2 > BOX['mu2'][0]) & (m2 < BOX['mu2'][1]) & (s < SIGMAX)
    d['pm_box'] = np.where(useg, box(d.gmu1, d.gmu2, d.gsig), hasc & box(d.cmu1, d.cmu2, d.csig))
    t1, t2 = np.polyval(P['mu1_poly'], d.phi1), np.polyval(P['mu2_poly'], d.phi1)
    circ = lambda m1, m2, s: (np.hypot(m1 - t1, m2 - t2) < np.maximum(2.0, 2 * s)) & (s < SIGMAX)
    plx_ok = ~((d.gaia_id > 0) & (d.gaia_parallax - 3 * d.gaia_parallax_error > 0.2))
    d['pm_trk'] = np.where(useg, circ(g1, g2, d.gsig), hasc & circ(o1, o2, d.csig)) & plx_ok
    d['cell1'] = np.floor(d.phi1 / CELL).astype(int); d['cell2'] = np.floor(d.phi2 / CELL).astype(int)
    return d

# ---------- pass 1: footprint, median colour errors (log histograms per 0.25-mag r_0 bin), training candidates
RB = np.arange(16, 24.6, 0.25); RC = 0.5 * (RB[:-1] + RB[1:]); EB = np.logspace(-4, np.log10(0.3), 901)
H = {k: np.zeros((len(RC), len(EB) - 1)) for k in KS}
strips = sorted(glob.glob(str(O / 'strips/strip_*.parquet'))); cells = []; TRN = []
for i, f in enumerate(strips):
    d = prep(f); cells.append(d[np.isfinite(d.cmu1)].groupby(['cell1', 'cell2']).size())
    for k in KS:
        m = np.isfinite(d[f'{k}_e']); H[k] += np.histogram2d(d.rr[m], d[f'{k}_e'][m], bins=[RB, EB])[0]
    TRN.append(d[(np.abs(d.d2) < ON) & (d.pm_box | d.pm_trk)])
    print(f'pass 1 [{i + 1}/{len(strips)}] {Path(f).name}: {len(d)} point sources', flush=True)
cells = pd.concat(cells).groupby(level=[0, 1]).sum(); FP = set(cells[cells >= 3].index)
TRN = pd.concat(TRN, ignore_index=True); TRN = TRN[[(a, b) in FP for a, b in zip(TRN.cell1, TRN.cell2)]].reset_index(drop=True)
EC = np.sqrt(EB[:-1] * EB[1:]); MED = {}
for k in KS:
    cs = np.cumsum(H[k], 1); n = cs[:, -1]; j = np.argmax(cs >= 0.5 * n[:, None], 1); MED[k] = np.where(n >= 20, EC[j], np.nan)
medsig = lambda k, r: np.interp(r, RC[np.isfinite(MED[k])], MED[k][np.isfinite(MED[k])]) if np.isfinite(MED[k]).sum() >= 2 else np.full(np.shape(r), np.nan)
print(f'footprint {len(FP) * CELL ** 2:.1f} deg2; training candidates (on-stream, PM box or track) {len(TRN)}; PM box {int(TRN.pm_box.sum())}', flush=True)

# ---------- loci
SINT = {k: 0.0 for k in KS}
def halfw(k, r): return np.maximum(W0, NSIG * np.sqrt(medsig(k, r) ** 2 + SINT[k] ** 2))
def fit_offset(sel, k, sysv):
    dd = sel[k].values - iso_ms(k, sysv, sel.Mr.values); ok = np.isfinite(dd); rows = []
    rb = np.arange(np.floor(MR_LO * 4) / 4, 10.6, 0.75)
    for lo, hi in zip(rb[:-1], rb[1:]):
        m = ok & (sel.Mr.values >= lo) & (sel.Mr.values < hi)
        if m.sum() >= 3: rows.append((0.5 * (lo + hi), np.median(dd[m]), 1.2533 * 1.4826 * np.median(np.abs(dd[m] - np.median(dd[m]))) / np.sqrt(m.sum()) + 0.005, int(m.sum())))
    if not rows: return None
    T = np.array(rows); cf = np.polyfit(T[:, 0], T[:, 1], 2, w=1 / T[:, 2]) if len(T) >= 4 else np.array([0, 0, np.average(T[:, 1], weights=T[:, 3])])
    return dict(poly=cf.tolist(), lo=float(T[:, 0].min()), hi=float(T[:, 0].max()), bins=T.tolist())
OFFS = {}
def off_at(k, sysv, Mr):
    o = OFFS.get((k, sysv))
    return np.full(np.shape(Mr), np.nan) if o is None else np.polyval(o['poly'], np.clip(Mr, o['lo'], o['hi']))
def colour_pass(d, k):
    """True / False where colour k is available, NaN-equivalent (-1) where not: returns (has, ok)"""
    c = d[k].values; has = np.isfinite(c); ok = np.zeros(len(d), bool); hw = halfw(k, d.rr.values); Mr = d.Mr.values; sysa = np.asarray(d[f'{k}_s'])
    for sv in np.unique(sysa[has]):
        m = has & (sysa == sv); ms = m & (Mr >= MR_LO); up = m & (Mr < MR_LO)
        ok[ms] = np.abs(c[ms] - iso_ms(k, sv, Mr[ms]) - off_at(k, sv, Mr[ms])) < hw[ms]
        if up.any():
            a, b = iso_cols(k, sv); sh = float(off_at(k, sv, np.array([MR_LO]))[0])
            if np.isfinite(sh):
                isos_k = [pd.DataFrame(dict(c0=(x[a] - x[b]).values, c1=0.0, M=x.CFHT_r.values)) for x in ISOS]
                ok[up] = iso_mask(c[up], Mr[up], isos_k, 0.0, cname=('c0', 'c1'), mname='M', color_err=hw[up] / NSIG, cshift=sh, nsig=NSIG)
        has &= ~(m & ~np.isfinite(off_at(k, sv, np.clip(Mr, MR_LO, None))))     # no locus for this system -> colour unused
    return has, ok & has
def phot_flags(d):
    HAS = np.zeros((len(d), len(KS)), bool); OK = np.zeros_like(HAS)
    for j, k in enumerate(KS): HAS[:, j], OK[:, j] = colour_pass(d, k)
    nfail = (HAS & ~OK).sum(1); nav = HAS.sum(1)
    return HAS, OK, (nav >= 1) & (nfail == 0), (nav >= 3) & (nfail <= 1)

B0 = TRN[TRN.pm_box & (TRN.Mr >= MR_LO)]
for sv in ('N', 'S'):   # start: LS g-r within +-0.15 of the DECam isochrone
    m = (B0.ls_gr_s == sv) & (np.abs(B0.ls_gr - iso_ms('ls_gr', sv, B0.Mr.values)) < 0.15)
    o = fit_offset(B0[m], 'ls_gr', sv)
    if o: OFFS[('ls_gr', sv)] = o
_, okg = colour_pass(TRN, 'ls_gr'); sel = TRN[TRN.pm_box & okg & (TRN.Mr >= MR_LO)]
for it in range(3):
    for k in KS:
        for sv in np.unique(np.asarray(sel[f'{k}_s'])[np.isfinite(sel[k].values)]):
            s = sel[np.asarray(sel[f'{k}_s']) == sv]; o = fit_offset(s, k, sv)
            if o: OFFS[(k, sv)] = o
            else: OFFS.pop((k, sv), None)
        # intrinsic scatter from bright training members (r_0 < 20.5)
        s = sel[np.isfinite(sel[k]) & (sel.rr < 20.5)]
        if len(s) >= 10:
            res = s[k].values - np.array([iso_ms(k, sv, np.array([M]))[0] + off_at(k, sv, np.array([M]))[0] for sv, M in zip(np.asarray(s[f'{k}_s']), s.Mr.values)])
            res = res[np.isfinite(res)]; rsd = 1.4826 * np.median(np.abs(res - np.median(res))); SINT[k] = float(np.sqrt(max(0.0, rsd ** 2 - np.median(s[f'{k}_e']) ** 2)))
    HAS, OK, pall, ptol = phot_flags(TRN); sel = TRN[TRN.pm_box & pall & (TRN.Mr >= MR_LO)]
    print(f'locus iteration {it}: training members {len(sel)}; ' + ', '.join(f'{k} n={int(np.isfinite(sel[k]).sum())} s_int={SINT[k]:.3f}' for k in KS), flush=True)
LOC = {f'{k}|{sv}': dict(o, s_int=SINT[k]) for (k, sv), o in OFFS.items()}; LOC['_median_sigma'] = {k: MED[k].tolist() for k in KS}; LOC['_r0_bins'] = RC.tolist()
json.dump(LOC, open(S_ / 'locus.json', 'w'), indent=1)
TRN['p_all'], TRN['p_tol1'] = pall, ptol
for j, k in enumerate(KS): TRN[f'h_{k}'], TRN[f'o_{k}'] = HAS[:, j], OK[:, j]

# ---------- pass 2: counts (PM arm x photometric selection) and leave-one-out per colour
def region(d):
    fp = np.array([(a, b) in FP for a, b in zip(d.cell1, d.cell2)])
    spur = d.phi1.between(-36, -24) & d.d2.between(0.4, 2.0)
    return fp & (np.abs(d.d2) < ON), fp & (np.abs(d.d2) > OFF[0]) & (np.abs(d.d2) < OFF[1]) & ~spur
agg = []; loo = []; cand = []; fig_off = []
for i, f in enumerate(strips):
    d = prep(f); d = d[d.pm_box | d.pm_trk].reset_index(drop=True)
    if not len(d): continue
    HAS, OK, pall, ptol = phot_flags(d); d['p_all'], d['p_tol1'] = pall, ptol; d['p_lsgr'] = OK[:, KS.index('ls_gr')]
    for j, k in enumerate(KS): d[f'h_{k}'], d[f'o_{k}'] = HAS[:, j], OK[:, j]
    on, off = region(d); d['on'], d['off'] = on, off; d['b5'] = (np.floor(d.phi1 / 5) * 5).astype(int); d['faint'] = d.rr >= 21
    for pm in ('box', 'trk'):
        for ph in ('all', 'tol1', 'lsgr'):
            m = d[f'pm_{pm}'] & d[f'p_{ph}'] & (on | off)
            agg.append(d[m].groupby(['b5', 'faint', 'on']).size().rename('n').reset_index().assign(arm=f'{pm}_{ph}'))
    nfail = (HAS & ~OK).sum(1)
    for j, k in enumerate(KS):   # pass every OTHER available colour: nfail - (fails k) == 0
        base = d.pm_box & HAS[:, j] & ((nfail - (HAS[:, j] & ~OK[:, j])) == 0) & (on | off)
        loo.append(d[base].assign(pk=OK[base.values, j]).groupby(['b5', 'on', 'pk']).size().rename('n').reset_index().assign(colour=k))
    cand.append(d[(d.p_all | d.p_tol1) & (np.abs(d.d2) < OFF[1])])
    print(f'pass 2 [{i + 1}/{len(strips)}] {Path(f).name}', flush=True)
cand = pd.concat(cand, ignore_index=True); cand.to_parquet(S_ / 'candidates.parquet', index=False)
fpc = pd.DataFrame(list(FP), columns=['cell1', 'cell2']); fpc['p1'] = (fpc.cell1 + 0.5) * CELL; fpc['p2'] = (fpc.cell2 + 0.5) * CELL
fpc['d2'] = fpc.p2 - np.polyval(P['phi2_poly'], fpc.p1); fpc['b5'] = (np.floor(fpc.p1 / 5) * 5).astype(int)
fpc['on'] = np.abs(fpc.d2) < ON; fpc['off'] = (np.abs(fpc.d2) > OFF[0]) & (np.abs(fpc.d2) < OFF[1]) & ~(fpc.p1.between(-36, -24) & fpc.d2.between(0.4, 2.0))
A = fpc.groupby('b5').agg(A_on=('on', 'sum'), A_off=('off', 'sum')) * CELL ** 2; KA = (A.A_on / A.A_off).replace(np.inf, np.nan)
agg = pd.concat(agg).groupby(['arm', 'b5', 'faint', 'on']).n.sum().reset_index(); rows = []
for (arm, b5), s in agg.groupby(['arm', 'b5']):
    if b5 not in A.index or not np.isfinite(KA.get(b5, np.nan)): continue
    k = KA[b5]
    for lab, q in (('all', s), ('rr<21', s[~s.faint]), ('rr>=21', s[s.faint])):
        n_on, n_off = q[q.on].n.sum(), q[~q.on].n.sum()
        rows.append(dict(arm=arm, phi1_bin=b5, mag=lab, A_on=A.loc[b5, 'A_on'], A_off=A.loc[b5, 'A_off'], N_on=n_on, N_off=n_off, bkg_on=k * n_off, var_bkg=k ** 2 * n_off))
Cn = pd.DataFrame(rows); Cn['excess'] = Cn.N_on - Cn.bkg_on; Cn.to_csv(S_ / 'counts.csv', index=False)
tot = Cn.groupby(['arm', 'mag']).agg(N_on=('N_on', 'sum'), bkg=('bkg_on', 'sum'), var_bkg=('var_bkg', 'sum')).reset_index()
tot['excess'] = tot.N_on - tot.bkg; tot['SN'] = tot.excess / np.sqrt(tot.N_on + tot.var_bkg); tot['purity'] = tot.excess / tot.N_on
pd.set_option('display.width', 220); print(tot.round(2).to_string(index=False), flush=True); tot.to_csv(S_ / 'counts_total.csv', index=False)
L = pd.concat(loo).groupby(['colour', 'b5', 'on', 'pk']).n.sum().reset_index(); lr = []
for k in KS:
    s = L[(L.colour == k) & L.b5.isin(KA.dropna().index)]
    kk = s.b5.map(KA); on_all = s[s.on].n.sum(); on_p = s[s.on & s.pk].n.sum()
    bk_all = (s[~s.on].n * kk[~s.on]).sum(); bk_p = (s[~s.on & s.pk].n * kk[~s.on & s.pk]).sum()
    ex_all, ex_p = on_all - bk_all, on_p - bk_p
    lr.append(dict(colour=k, N_on=on_all, excess=ex_all, excess_pass=ex_p, efficiency=ex_p / ex_all if ex_all > 0 else np.nan,
                   bkg=bk_all, bkg_pass=bk_p, rejection=1 - bk_p / bk_all if bk_all > 0 else np.nan, s_int=SINT[k]))
LR = pd.DataFrame(lr); LR.to_csv(S_ / 'leave_one_out.csv', index=False); print(LR.round(3).to_string(index=False), flush=True)

# ---------- figures
mem = TRN[TRN.pm_box & TRN.p_all]; nonm = TRN[TRN.pm_box & ~TRN.p_all]
offc = cand[cand.off & cand.pm_box & cand.p_all]
nc = 4; nr = int(np.ceil(len(KS) / nc)); fig, ax = plt.subplots(nr, nc, figsize=(4.2 * nc, 4.6 * nr)); ax = ax.ravel()
Mg = np.linspace(MR_LO, 10.4, 200)
for a, k in zip(ax, KS):
    h = np.isfinite(nonm[k]); a.scatter(nonm[k][h], nonm.Mr[h], s=3, c='0.55', label='PM box, fails >= 1 colour')
    h = np.isfinite(offc[k]); a.scatter(offc[k][h], offc.Mr[h], s=3, c='tab:blue', alpha=0.5, label='off-stream PM box + all (unscaled)')
    h = np.isfinite(mem[k]); a.scatter(mem[k][h], mem.Mr[h], s=5, c='r', label=f'on-stream PM box + all colours ({h.sum()})')
    for sv, ls in (('N', '-'), ('S', '--'), ('all', '-'), ('new', '-'), ('old', '--')):
        if (k, sv) not in OFFS: continue
        loc = iso_ms(k, sv, Mg) + off_at(k, sv, Mg); hw = halfw(k, Mg + DM_PLOT)
        a.plot(loc - hw, Mg, 'k', ls=ls, lw=0.8); a.plot(loc + hw, Mg, 'k', ls=ls, lw=0.8, label=f'band {sv}')
    lo, hi = np.nanpercentile(mem[k], [1, 99]) if np.isfinite(mem[k]).sum() > 5 else (-0.5, 1.5)
    a.set_xlim(lo - 0.4, hi + 0.4); a.set_ylim(10.6, 1.5); a.set_title(f'{k}  s_int={SINT[k]:.3f}', fontsize=9); a.set_ylabel('M$_r$')
ax[0].legend(fontsize=6, loc='lower left')
for a in ax[len(KS):]: a.axis('off')
fig.suptitle('GD-1 empirical CMD loci, every band: isochrone + empirical offset, band = max(0.06, 3 sqrt(median sigma^2 + s_int^2)) at DM 14.35 (solid N / dashed S or old)', fontsize=10)
fig.tight_layout(); fig.savefig(S_ / 'fig_allbands_cmd.png', dpi=120); plt.close(fig)
fig, ax = plt.subplots(1, 1, figsize=(10, 4.5)); x = np.arange(len(LR))
ax.bar(x - 0.2, LR.efficiency, 0.4, label='member efficiency (on-stream excess kept)'); ax.bar(x + 0.2, LR.rejection, 0.4, label='background rejected (scaled off-stream)')
ax.set_xticks(x); ax.set_xticklabels([f'{c}\n{int(n)}' for c, n in zip(LR.colour, LR.N_on)], fontsize=8); ax.set_ylim(0, 1.05); ax.axhline(0.95, c='k', lw=0.5, ls=':')
ax.legend(fontsize=8); ax.set_title('leave-one-out per colour (PM box; stars passing every other available colour); label = on-stream N with the colour', fontsize=9)
fig.tight_layout(); fig.savefig(S_ / 'fig_allbands_loo.png', dpi=130); plt.close(fig)
fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
for arm, c in (('box_all', 'C3'), ('box_tol1', 'C1'), ('box_lsgr', 'C7'), ('trk_all', 'C0'), ('trk_tol1', 'C2')):
    for mag, ls in (('all', '-'), ('rr>=21', ':')):
        s = Cn[(Cn.arm == arm) & (Cn.mag == mag)].sort_values('phi1_bin')
        ax[0].plot(s.phi1_bin + 2.5, s.excess, ls, marker='o', ms=3, c=c, label=f'{arm} {mag}')
        ax[1].plot(s.phi1_bin + 2.5, s.excess / np.sqrt(s.N_on + s.var_bkg), ls, marker='o', ms=3, c=c)
ax[0].set_ylabel('on-stream excess'); ax[0].legend(fontsize=7, ncol=5); ax[1].set_ylabel('S/N'); ax[1].set_xlabel('$\\varphi_1$ (deg)')
fig.tight_layout(); fig.savefig(S_ / 'fig_allbands_counts.png', dpi=130); plt.close(fig)
print('done; candidates', len(cand))
