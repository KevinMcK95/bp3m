"""[11-10 COPY of gd1_full_splithalf.py for the joint-solve strips (GD1_BUILD=joint_r3 / joint_C1); only the SDIR map and the unit
PM scale for joint builds differ.]
GD-1 full area: split-half held-out validation of the all-band empirical CMD loci (gd1_full_cmd_allbands.py, §6af),
with the colour set and PM region chosen 10-27.

Colours (user 10-27): every §6af colour except LS W1-W2 and SDSS i-z; LS z-W1 only at r_0 < 21.  Loci, half-widths,
system splits and the iteration are the §6af process unchanged.
PM regions (best single PM: Gaia when it is the smaller error, else CFHT error-scaled; sigma < 2.5 mas/yr):
  tbox  = PWB18 box half-widths (2.25, 1.35 mas/yr) centred on the PM track at the star's phi1 + parallax cut.  The box
          follows the track; the reflex shift is common to star and track, so this is the same box in either frame.
  tboxe = tbox with half-widths max(PWB18, 2 x median sigma_mu(r_0)) (median over all point sources with sigma < 2.5 in
          0.25-mag r_0 bins: the CMD band rule applied to the PMs).
  box   = the fixed PWB18 box on reflex-corrected PMs (prototype; reference only).
Locus training members: on-stream, footprint, tbox (the §6af run trained on the fixed PWB18 box).
Split: half A = 5-deg phi1 bins with floor(phi1/5) even, half B = odd.  Three locus sets: trained on all, on A, on B.
  held-out score     = A stars selected with the B loci and B stars with the A loci;
  in-sample (half)   = each half with its own loci;    in-sample (full) = everything with the all-star loci.
Photometric efficiency eps = E(PM & phot) / E(PM), E = background-subtracted on-stream excess; E(PM & pass) and
E(PM & fail) are disjoint, so var(eps) = (E_f^2 var E_p + E_p^2 var E_f) / E^4 with var E = N_on + k^2 N_off.
Optimism = E(pass in-sample) - E(pass held-out) = E(pass in only) - E(pass held only): disjoint sets, Poisson variances add.
Background normalisation (10-27): the on-stream area has more multi-epoch CFHT coverage than the off-stream area of the
footprint (on/off ratio of sources with sigma_mu < 2.5 is 0.16-0.21 vs 0.04-0.07 for sources without a PM, against a
geometric 0.11-0.13), so area scaling underestimates the on-stream background.  k(b5, r_0 bin) = N_on / N_off of a control
sample (footprint point sources, sigma_mu < 2.5, |dmu| > 5 mas/yr from the track in either component); its Poisson variance
k^2 (1/c_on + 1/c_off) is propagated, including its correlation between pass / fail sets.  Bins with < 10 control stars on
or off are dropped (counted in the log).  The area-scaled scores are kept for comparison (scores.csv column norm).
Locus consistency: A vs B binned offset medians (0.75-mag M_r bins with >= 3 stars in both) -> chi^2, dof, p per
colour/system.
Inputs: the full/strips build used by §6af (1439 frames).  Outputs full/select_splithalf/.
GD1_CONFIG=final (user 10-27, after §6ag): colours without CFHT g-r, CFHT r-i and LS z-W1; production arm = tboxe + tol1u
(<= 1 colour may fail; a star with only 1-2 colours must pass them all: tol1 required >= 3 colours and lost faint LS-only stars); outputs full/select_final/.  pm_rows.parquet then also holds every footprint row with |dphi2| < 3
(columns on / off / sky) for the feature maps, and control_cells.csv the control-sample counts per 0.05-deg cell and r_0 bin
over the same band; scoring uses the on / off rows only, exactly as before."""
import sys, glob, json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
import astropy.units as u
from astropy.coordinates import SkyCoord, Galactocentric, Galactic, CartesianRepresentation
sys.path.insert(0, str(Path(__file__).parent)); from gd1_common import to_gd1, RCOEF, iso_mask
import os; SMOKE = os.environ.get('GD1_SMOKE')   # smoke test: 'lo:hi' strip slice, outputs in select_splithalf_smoke/
FINAL = os.environ.get('GD1_CONFIG') == 'final'
BUILD = os.environ.get('GD1_BUILD', 'v1')        # v2 (10-27): build_full_v2 strips + pm_scale_v2 per PM-source class (FINAL only)
assert BUILD == 'v1' or FINAL, 'GD1_BUILD=v2 is defined for GD1_CONFIG=final only'
SDIR, BSFX = {'v2': ('strips_v2', '_v2'), 'v2g': ('strips_v2g', '_v2g'), 'v2p': ('strips_v2p', '_v2p'), 'v3': ('strips_v3', '_v3'), 'v3ps1': ('strips_v3ps1', '_v3ps1'), 'v4': ('strips_v4', '_v4'), 'v4ps1': ('strips_v4ps1', '_v4ps1'), 'joint_r3': ('strips_joint_r3', '_joint_r3'), 'joint_C1': ('strips_joint_C1', '_joint_C1')}.get(BUILD, ('strips', ''))   # 11-02 v4: 5D Gaia propagation in every calibration
PS1_PHOT = os.environ.get('GD1_PS1_PHOT', '0') in ('1', '2')   # 11-02 arm: + PS1 DR2 mean PSF colours (outputs *_ps1p)
PS1_JOINT = os.environ.get('GD1_PS1_PHOT', '0') == '2'   # 11-02 arm p2 (outputs *_ps1p2): PS1 half-widths from the star's own colour error
#   (p1 used the median error of all point sources at r_0, which for blue GD-1 MSTO stars is 1.4-2.1x too small in i-z / z-y:
#   diag_ps1_colours_1102) and the four PS1 colours as ONE chi^2 test with the shared-band covariance (g-r, r-i, i-z, z-y share
#   r, i, z: p1 cut them as four independent colours).  Other colours unchanged.
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; O = G / 'full'; S_ = O / (('select_final' if FINAL else 'select_splithalf') + BSFX + (('_ps1p2' if PS1_JOINT else '_ps1p') if PS1_PHOT else '') + ('_smoke' if SMOKE else '')); S_.mkdir(exist_ok=True)
TR = json.load(open(O / 'gd1_track_full.json')); P = {k: np.array(TR[k]) for k in ('phi2_poly', 'mu1_poly', 'mu2_poly', 'dm_poly')}
# 11-10 joint copy (user 11-10: B1r3 = selection arm, C1 = comparison): the joint solve's PM errors are calibrated per detection
# (as v3 / v4), so the PM scale is unit; the v3ps1 pm_scale table supplies only the (src, scale) STRUCTURE, every scale is set to 1 below.
SC = pd.read_csv(O / f'pm_scale{"_v3ps1" if BUILD.startswith("joint") else BSFX}.csv'); P1RANGE = TR['phi1_range']
if BUILD.startswith(('v3', 'v4', 'joint')) and os.environ.get('GD1_PM_SCALE', 'unit') == 'unit':   # 11-02 (user): v3 errors are calibrated per detection, no PM-level scale
    SC['scale'] = 1.0
ON, OFF, SIGMAX, CELL, NSIG, W0, NSIG_PM = 0.25, (0.75, 3.0), 2.5, 0.05, 3.0, 0.06, 2.0
BOX = dict(mu1=(-9.0, -4.5), mu2=(-1.7, 1.0)); HW_PM = (2.25, 1.35); KV = 4.740470463; DM_PLOT = 14.35; ZW1_RMAX = 21.0
VEGA_AB = dict(WISE_W1=2.699, WISE_W2=3.339); R_W = dict(w1=0.184, w2=0.113)
MBE = np.array([16, 18, 19, 20, 20.5, 21, 21.5, 22, 23, 24.5]); CTRL_DMU = 5.0; CTRL_MIN = 10
VARS = ('all', 'A', 'B'); PMS = ('tbox', 'tboxe', 'box'); PHS = ('all', 'tol1', 'tol1u', 'lsgr')   # tol1u (10-27): <= 1 failure when >= 3 colours, else every available colour passes

# ---------- isochrones (as §6af)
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
    parts = [read_iso(s, fe) for s in ('CFHTugriz', 'DECam', 'SDSSugriz', 'UBVRIplus', 'WISE') + (('PanSTARRS',) if PS1_PHOT else ())]
    keep = [['CFHT_u', 'CFHT_g', 'CFHT_r', 'CFHT_i_new', 'CFHT_i_old', 'CFHT_z', 'phase'], ['DECam_g', 'DECam_r', 'DECam_i', 'DECam_z'],
            ['SDSS_u', 'SDSS_g', 'SDSS_r', 'SDSS_i', 'SDSS_z'], ['Gaia_G_EDR3', 'Gaia_BP_EDR3', 'Gaia_RP_EDR3'], ['WISE_W1', 'WISE_W2']]
    if PS1_PHOT: keep.append(['PS_g', 'PS_r', 'PS_i', 'PS_z', 'PS_y'])           # MIST PanSTARRS (AB)
    j = parts[0][keep[0]]
    for p, k in zip(parts[1:], keep[1:]): j = j.join(p[k], how='inner')
    for b, v in VEGA_AB.items(): j[b] = j[b] + v
    ISOS.append(j.sort_index().reset_index())
ls_sys = lambda d: np.where(d.ls_release >= 10000, 'S', 'N')
COL = {   # 10-27 set: §6af minus ls_w12 and sd_iz
    'ls_gr': ('ls_g0', 'ls_r0', ('DECam_g', 'DECam_r'), ls_sys),
    'ls_rz': ('ls_r0', 'ls_z0', ('DECam_r', 'DECam_z'), ls_sys),
    'ls_ri': ('ls_r0', 'ls_i0', ('DECam_r', 'DECam_i'), ls_sys),
    'ls_iz': ('ls_i0', 'ls_z0', ('DECam_i', 'DECam_z'), ls_sys),
    'ls_zw1': ('ls_z0', 'ls_w1d', ('DECam_z', 'WISE_W1'), ls_sys),
    'sd_ug': ('sd_u0', 'sd_g0', ('SDSS_u', 'SDSS_g'), None),
    'sd_gr': ('sd_g0', 'sd_r0', ('SDSS_g', 'SDSS_r'), None),
    'sd_ri': ('sd_r0', 'sd_i0', ('SDSS_r', 'SDSS_i'), None),
    'cf_gr': ('cf_g0', 'cf_r0g', ('CFHT_g', 'CFHT_r'), None),
    'cf_ri': ('cf_r0i', 'cf_i0', ('CFHT_r', 'CFHT_i'), lambda d: np.where(d.cf_i_gen == 1, 'new', 'old')),
    'ga_bprp': ('ga_bp0', 'ga_rp0', ('Gaia_BP_EDR3', 'Gaia_RP_EDR3'), None),
}
if FINAL:   # user 10-27 after §6ag: drop the under-trained CFHT colours and z-W1 (held-out net loss)
    for k in ('ls_zw1', 'cf_gr', 'cf_ri'): COL.pop(k)
if PS1_PHOT:   # 11-02: PS1 DR2 mean PSF colours, dereddened with SFD x Schlafly & Finkbeiner 2011 (R_V 3.1) PS1 coefficients
    COL.update({'ps_gr': ('ps_g0', 'ps_r0', ('PS_g', 'PS_r'), None), 'ps_ri': ('ps_r0', 'ps_i0', ('PS_r', 'PS_i'), None),
                'ps_iz': ('ps_i0', 'ps_z0', ('PS_i', 'PS_z'), None), 'ps_zy': ('ps_z0', 'ps_y0', ('PS_z', 'PS_y'), None)})
R_PS = dict(g=3.172, r=2.271, i=1.682, z=1.322, y=1.087)
KS = list(COL)
SKY = 3.0   # FINAL: |dphi2| band kept for the feature maps
def iso_cols(k, sysv):
    a, b = COL[k][2]
    if k == 'cf_ri': b = 'CFHT_i_new' if sysv == 'new' else 'CFHT_i_old'
    return a, b
def iso_colour(k, sysv, i=0):
    a, b = iso_cols(k, sysv); return (ISOS[i][a] - ISOS[i][b]).values
MREF = ISOS[0].CFHT_r.values; C0 = (ISOS[0].CFHT_g - ISOS[0].CFHT_r).values; KTO = int(np.argmin(C0))
MS = slice(0, KTO + 1); OMS = np.argsort(MREF[MS]); MR_LO = float(np.nanmin(MREF[MS])) + 0.1
def iso_ms(k, sysv, Mr):
    c = iso_colour(k, sysv)[MS]; return np.interp(Mr, MREF[MS][OMS], c[OMS], left=np.nan, right=np.nan)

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
        'ls_w10', 'ls_g_err', 'ls_r_err', 'ls_i_err', 'ls_z_err', 'ls_w1_err', 'ls_type', 'ls_release', 'ls_ebv', 'sd_u0', 'sd_g0',
        'sd_r0', 'sd_i0', 'sd_u_err', 'sd_g_err', 'sd_r_err', 'sd_i_err', 'sd_clean', 'gaia_id', 'gaia_ra', 'gaia_dec', 'gaia_pmra',
        'gaia_pmdec', 'gaia_pmra_error', 'gaia_pmdec_error', 'gaia_pmra_pmdec_corr', 'gaia_parallax', 'gaia_parallax_error', 'gaia_ruwe',
        'gaia_astrometric_params_solved', 'gaia_phot_g_mean_mag', 'gaia_bp_rp', 'n_det_sdss', 'span_cfht']   # last two: v2 builds only
if PS1_PHOT: COLS += [f'ps_{b}{x}' for b in 'grizy' for x in ('', '_err')] + ['ps_psf_kron_r', 'ps_nDetections']   # v3 builds (11-02)
def file_cols(f):
    import pyarrow.parquet as pq; have = set(pq.ParquetFile(f).schema.names); return [c for c in COLS if c in have]
def cstar_ok(c, bprp, g):
    x = bprp; f = np.where(x < 0.5, 1.154360 + 0.033772 * x + 0.032277 * x ** 2, 1.162004 + 0.011464 * x + 0.049255 * x ** 2 - 0.005879 * x ** 3)
    return np.abs(c - f) < 3 * (0.0059898 + 8.817481e-12 * g ** 7.618399)

def prep(f):
    """§6af prep with the 10-27 colour set; adds the best-single PM relative to the track (dmu1, dmu2, sig) and the PM arms
    box / tbox (tboxe needs the median sigma_mu from pass 1: pm_arms())."""
    d = pd.read_parquet(f, columns=file_cols(f))
    for c in COLS:
        if c not in d: d[c] = np.nan
    d = d[(d.phi1 >= P1RANGE[0]) & (d.phi1 <= P1RANGE[1])].reset_index(drop=True); e = d.ebv_sfd.values
    r_cf = np.where(np.isfinite(d.r_new), d.r_new, d.r_old)
    d['rr'] = np.where(np.isfinite(r_cf), r_cf - RCOEF['r'] * e, d.ls_r0)
    d['pt'] = np.where(np.isfinite(d.spread), d.spread - 2 * d.spreaderr < 0.003, d.ls_type.astype(str) == 'PSF')
    d = d[d.pt & d.rr.between(16, 24.5)].reset_index(drop=True); e = d.ebv_sfd.values
    d['d2'] = d.phi2 - np.polyval(P['phi2_poly'], d.phi1); d['dm'] = np.polyval(P['dm_poly'], d.phi1); d['Mr'] = d.rr - d.dm
    d['ls_w1d'] = np.where(d.rr < ZW1_RMAX, d.ls_w10 - R_W['w1'] * d.ls_ebv, np.nan)     # z-W1 only at r_0 < 21 (10-27)
    sd_ok = d.sd_clean == 1
    for b in 'ugri': d[f'sd_{b}0'] = np.where(sd_ok, d[f'sd_{b}0'], np.nan)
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
    d['ga_bp0'] = np.where(gaok, d.gaia_bp_rp - RCOEF['BPRP'] * e, np.nan); d['ga_rp0'] = np.where(gaok, 0.0, np.nan)
    if PS1_PHOT:                                   # PS1 point sources only (PSF - Kron r < 0.05, as the PS1 astrometric epochs)
        pok = d.ps_psf_kron_r.values < 0.05
        for b in 'grizy': d[f'ps_{b}0'] = np.where(pok & (d[f'ps_{b}_err'].values < 0.1), d[f'ps_{b}'] - R_PS[b] * e, np.nan)   # S/N > 10: no detection-limit bias (r 22-23: -0.18 mag)
    err = dict(ls_gr=np.hypot(d.ls_g_err, d.ls_r_err), ls_rz=np.hypot(d.ls_r_err, d.ls_z_err), ls_ri=np.hypot(d.ls_r_err, d.ls_i_err),
               ls_iz=np.hypot(d.ls_i_err, d.ls_z_err), ls_zw1=np.hypot(d.ls_z_err, d.ls_w1_err),
               sd_ug=np.hypot(d.sd_u_err, d.sd_g_err), sd_gr=np.hypot(d.sd_g_err, d.sd_r_err), sd_ri=np.hypot(d.sd_r_err, d.sd_i_err),
               cf_gr=ge_, cf_ri=ie_, ga_bprp=1.0857 * np.sqrt(1 / fb ** 2 + 1 / fr ** 2))
    if PS1_PHOT: err.update({f'ps_{a}{b}': np.hypot(d[f'ps_{a}_err'], d[f'ps_{b}_err']) for a, b in ('gr', 'ri', 'iz', 'zy')})
    for k in KS:
        a, b = COL[k][0], COL[k][1]; c = (d[a] - d[b]).values; s = np.asarray(err[k], float)
        ok = np.isfinite(c) & np.isfinite(s) & (s < 0.3)
        d[k] = np.where(ok, c, np.nan); d[f'{k}_e'] = np.where(ok, s, np.nan)
        d[f'{k}_s'] = COL[k][3](d) if COL[k][3] is not None else 'all'
    dk = 10 ** (d.dm.values / 5 + 1) / 1e3; rx, ry = reflex(d.ra.values, d.dec.values, dk)
    C = np.stack([np.stack([d.pm_cxx, d.pm_cxy], -1), np.stack([d.pm_cxy, d.pm_cyy], -1)], -2)
    _, _, cmu1, cmu2, Cc = to_gd1(d.ra.values, d.dec.values, d.pmra.values - rx, d.pmdec.values - ry, C)
    _, _, o1, o2 = to_gd1(d.ra.values, d.dec.values, d.pmra.values, d.pmdec.values)
    sc = np.ones(len(d))
    if 'src' in SC:                               # v2: per PM-source class (validate_full: cfht / cfht+sdss / sdss+1season)
        src = np.where(d.n_det_sdss.fillna(0) == 0, 'cfht', np.where(d.span_cfht.fillna(0) >= 0.5, 'cfht+sdss', 'sdss+1season'))
        sc[:] = np.nan
    for r in SC.itertuples():
        m = (d.span >= r.span_lo) & (d.span < r.span_hi) & (np.clip(d.rr, 15, 22.99) >= r.r_lo) & (np.clip(d.rr, 15, 22.99) < r.r_lo + 1)
        if 'src' in SC: m &= (src == r.src)
        sc[m.values] = r.scale
    if 'src' in SC:                               # a (class, span, r) cell absent from the validation -> that class's median scale
        for k_ in np.unique(src):
            f_ = np.isnan(sc) & (src == k_); sc[f_] = SC.scale[SC.src == k_].median() if (SC.src == k_).any() else SC.scale.median()
    csig = sc * np.sqrt((Cc[:, 0, 0] + Cc[:, 1, 1]) / 2)
    ge, gd_, gcr = d.gaia_pmra_error, d.gaia_pmdec_error, d.gaia_pmra_pmdec_corr
    Cg = np.stack([np.stack([ge ** 2, gcr * ge * gd_], -1), np.stack([gcr * ge * gd_, gd_ ** 2], -1)], -2)
    _, _, gmu1, gmu2, Cgg = to_gd1(d.gaia_ra.values, d.gaia_dec.values, d.gaia_pmra.values - rx, d.gaia_pmdec.values - ry, Cg)
    _, _, g1, g2 = to_gd1(d.gaia_ra.values, d.gaia_dec.values, d.gaia_pmra.values, d.gaia_pmdec.values)
    gsig = np.sqrt((Cgg[:, 0, 0] + Cgg[:, 1, 1]) / 2)
    gok = ((d.gaia_id > 0) & (d.gaia_astrometric_params_solved >= 31) & (d.gaia_ruwe < 1.4) & np.isfinite(gmu1)).values
    useg = gok & (gsig < np.where(np.isfinite(csig), csig, np.inf)); hasc = np.isfinite(cmu1)
    m1, m2 = np.where(useg, gmu1, cmu1), np.where(useg, gmu2, cmu2)        # reflex-corrected best single PM
    d['sig'] = np.where(useg, gsig, np.where(hasc, csig, np.nan))
    d['pm_box'] = (m1 > BOX['mu1'][0]) & (m1 < BOX['mu1'][1]) & (m2 > BOX['mu2'][0]) & (m2 < BOX['mu2'][1]) & (d.sig < SIGMAX)
    t1, t2 = np.polyval(P['mu1_poly'], d.phi1), np.polyval(P['mu2_poly'], d.phi1)     # observed-frame PM track
    d['dmu1'] = np.where(useg, g1, o1) - t1; d['dmu2'] = np.where(useg, g2, o2) - t2
    d['plx_ok'] = ~((d.gaia_id > 0) & (d.gaia_parallax - 3 * d.gaia_parallax_error > 0.2))
    d['pm_tbox'] = (np.abs(d.dmu1) < HW_PM[0]) & (np.abs(d.dmu2) < HW_PM[1]) & (d.sig < SIGMAX) & d.plx_ok
    d['cell1'] = np.floor(d.phi1 / CELL).astype(int); d['cell2'] = np.floor(d.phi2 / CELL).astype(int)
    d['b5'] = (np.floor(d.phi1 / 5) * 5).astype(int); d['half'] = np.where((d.b5 // 5) % 2 == 0, 'A', 'B')
    return d

# ---------- pass 1: footprint, median colour and PM errors, training candidates
RB = np.arange(16, 24.6, 0.25); RC = 0.5 * (RB[:-1] + RB[1:]); EB = np.logspace(-4, np.log10(0.3), 901); PB = np.logspace(-3, np.log10(SIGMAX), 901)
H = {k: np.zeros((len(RC), len(EB) - 1)) for k in KS}; HP = np.zeros((len(RC), len(PB) - 1))
strips = sorted(glob.glob(str(O / f'{SDIR}/strip_*.parquet'))); cells = []; TRN = []; CT = []; CTS = []
if SMOKE: lo, hi = map(int, SMOKE.split(':')); strips = strips[lo:hi]
for i, f in enumerate(strips):
    d = prep(f); cells.append(d[d.sig.notna() & d.pmra.notna()].groupby(['cell1', 'cell2']).size())
    for k in KS:
        m = np.isfinite(d[f'{k}_e']); H[k] += np.histogram2d(d.rr[m], d[f'{k}_e'][m], bins=[RB, EB])[0]
    m = d.sig < SIGMAX; HP += np.histogram2d(d.rr[m], d.sig[m], bins=[RB, PB])[0]
    TRN.append(d[(np.abs(d.d2) < ON) & d.pm_tbox])
    spur = d.phi1.between(-36, -24) & d.d2.between(0.4, 2.0)
    rg = np.where(np.abs(d.d2) < ON, 1, np.where((np.abs(d.d2) > OFF[0]) & (np.abs(d.d2) < OFF[1]) & ~spur, 0, -1))
    ct = ((d.sig < SIGMAX) & ((np.abs(d.dmu1) > CTRL_DMU) | (np.abs(d.dmu2) > CTRL_DMU))).values & (rg >= 0)
    CT.append(pd.DataFrame(dict(cell1=d.cell1.values[ct], cell2=d.cell2.values[ct], b5=d.b5.values[ct], on=rg[ct] == 1,
                                mb=np.clip(np.digitize(d.rr.values[ct], MBE) - 1, 0, len(MBE) - 2))).groupby(['cell1', 'cell2', 'b5', 'on', 'mb']).size())
    cs = ((d.sig < SIGMAX) & ((np.abs(d.dmu1) > CTRL_DMU) | (np.abs(d.dmu2) > CTRL_DMU)) & (np.abs(d.d2) < SKY)).values
    CTS.append(pd.DataFrame(dict(cell1=d.cell1.values[cs], cell2=d.cell2.values[cs], mb=np.clip(np.digitize(d.rr.values[cs], MBE) - 1, 0, len(MBE) - 2))).groupby(['cell1', 'cell2', 'mb']).size())
    print(f'pass 1 [{i + 1}/{len(strips)}] {Path(f).name}: {len(d)} point sources', flush=True)
cells = pd.concat(cells).groupby(level=[0, 1]).sum(); FP = set(cells[cells >= 3].index)
CT = pd.concat(CT).groupby(level=[0, 1, 2, 3, 4]).sum().rename('n').reset_index()
CT = CT[[(a, b) in FP for a, b in zip(CT.cell1, CT.cell2)]].groupby(['b5', 'mb', 'on']).n.sum().unstack('on', fill_value=0).rename(columns={True: 'c_on', False: 'c_off'})
CTS = pd.concat(CTS).groupby(level=[0, 1, 2]).sum().rename('n').reset_index(); CTS = CTS[[(a, b) in FP for a, b in zip(CTS.cell1, CTS.cell2)]]
CTS.to_csv(S_ / 'control_cells.csv', index=False)
TRN = pd.concat(TRN, ignore_index=True); TRN = TRN[[(a, b) in FP for a, b in zip(TRN.cell1, TRN.cell2)]].reset_index(drop=True)
def hist_median(h, edges):
    c = np.sqrt(edges[:-1] * edges[1:]); cs = np.cumsum(h, 1); n = cs[:, -1]; j = np.argmax(cs >= 0.5 * n[:, None], 1); return np.where(n >= 20, c[j], np.nan)
MED = {k: hist_median(H[k], EB) for k in KS}; MEDPM = hist_median(HP, PB)
def interp_med(med, r):
    g = np.isfinite(med); return np.interp(r, RC[g], med[g]) if g.sum() >= 2 else np.full(np.shape(r), np.nan)
medsig = lambda k, r: interp_med(MED[k], r)
print(f'footprint {len(FP) * CELL ** 2:.1f} deg2; training candidates (on-stream, tbox) {len(TRN)} (A {int((TRN.half == "A").sum())}, B {int((TRN.half == "B").sum())})', flush=True)
print('median sigma_mu per r_0 bin: ' + ', '.join(f'{r:.2f}:{s:.2f}' for r, s in zip(RC, MEDPM) if np.isfinite(s)), flush=True)
def pm_arms(d):
    hw = np.maximum.outer(NSIG_PM * interp_med(MEDPM, d.rr.values), np.array(HW_PM)); hw = np.where(np.isfinite(hw), hw, np.array(HW_PM))
    d['pm_tboxe'] = (np.abs(d.dmu1) < hw[:, 0]) & (np.abs(d.dmu2) < hw[:, 1]) & (d.sig < SIGMAX) & d.plx_ok
    return d

# ---------- loci (§6af process; a locus set LS = dict(offs, sint))
def halfw(LS, k, r): return np.maximum(W0, NSIG * np.sqrt(medsig(k, r) ** 2 + LS['sint'][k] ** 2))
def fit_offset(sel, k, sysv):
    dd = sel[k].values - iso_ms(k, sysv, sel.Mr.values); ok = np.isfinite(dd); rows = []
    rb = np.arange(np.floor(MR_LO * 4) / 4, 10.6, 0.75)
    for lo, hi in zip(rb[:-1], rb[1:]):
        m = ok & (sel.Mr.values >= lo) & (sel.Mr.values < hi)
        if m.sum() >= 3: rows.append((0.5 * (lo + hi), np.median(dd[m]), 1.2533 * 1.4826 * np.median(np.abs(dd[m] - np.median(dd[m]))) / np.sqrt(m.sum()) + 0.005, int(m.sum())))
    if not rows: return None
    T = np.array(rows); cf = np.polyfit(T[:, 0], T[:, 1], 2, w=1 / T[:, 2]) if len(T) >= 4 else np.array([0, 0, np.average(T[:, 1], weights=T[:, 3])])
    return dict(poly=cf.tolist(), lo=float(T[:, 0].min()), hi=float(T[:, 0].max()), bins=T.tolist())
def off_at(LS, k, sysv, Mr):
    o = LS['offs'].get((k, sysv))
    return np.full(np.shape(Mr), np.nan) if o is None else np.polyval(o['poly'], np.clip(Mr, o['lo'], o['hi']))
ISOK = {}
def colour_pass(LS, d, k):
    c = d[k].values; has = np.isfinite(c); ok = np.zeros(len(d), bool); hw = halfw(LS, k, d.rr.values); Mr = d.Mr.values; sysa = np.asarray(d[f'{k}_s'])
    if PS1_JOINT and k in PSJ: hw = np.maximum(W0, NSIG * np.sqrt(d[f'{k}_e'].values ** 2 + LS['sint'][k] ** 2))   # p2: own error
    for sv in np.unique(sysa[has]):
        m = has & (sysa == sv); ms = m & (Mr >= MR_LO); up = m & (Mr < MR_LO)
        ok[ms] = np.abs(c[ms] - iso_ms(k, sv, Mr[ms]) - off_at(LS, k, sv, Mr[ms])) < hw[ms]
        if up.any():
            a, b = iso_cols(k, sv); sh = float(off_at(LS, k, sv, np.array([MR_LO]))[0])
            if np.isfinite(sh):
                if (a, b) not in ISOK: ISOK[(a, b)] = [pd.DataFrame(dict(c0=(x[a] - x[b]).values, c1=0.0, M=x.CFHT_r.values)) for x in ISOS]
                ok[up] = iso_mask(c[up], Mr[up], ISOK[(a, b)], 0.0, cname=('c0', 'c1'), mname='M', color_err=hw[up] / NSIG, cshift=sh, nsig=NSIG)
        has &= ~(m & ~np.isfinite(off_at(LS, k, sv, np.clip(Mr, MR_LO, None))))
    return has, ok & has
PSJ = ('ps_gr', 'ps_ri', 'ps_iz', 'ps_zy'); P3SIG = float(stats.norm.cdf(NSIG) - stats.norm.cdf(-NSIG))
def ps1_joint(LS, d, HAS, OK):
    """p2: one PS1 test.  MS stars (M_r >= MR_LO): chi^2 = r^T C^-1 r over the available PS1 colours, r = colour - isochrone - locus
    offset, C = J diag(sigma_band^2) J^T (adjacent colours share a band: cov = -sigma_shared^2) + diag(s_int^2), each diagonal floored
    at (W0 / NSIG)^2 as the 1-d half-width floor W0; pass if chi^2 < chi^2_{n}(P3SIG) (the 3-sigma two-sided level of the 1-d cut).
    Sub-giants (M_r < MR_LO, iso_mask branch): every available PS1 colour passes its own-error cut."""
    J_ = [KS.index(k) for k in PSJ]; h = HAS[:, J_]; anyh = h.any(1); ok = np.zeros(len(d), bool); Mr = d.Mr.values
    ms = anyh & (Mr >= MR_LO); up = anyh & ~ms
    ok[up] = (~h[up] | OK[:, J_][up]).all(1)
    if ms.any():
        n = int(ms.sum()); hh = h[ms]; r = np.zeros((n, 4)); e2 = np.zeros((n, 5))
        for j, k in enumerate(PSJ): r[:, j] = d[k].values[ms] - iso_ms(k, 'all', Mr[ms]) - off_at(LS, k, 'all', Mr[ms])
        for j, b in enumerate('grizy'): e2[:, j] = d[f'ps_{b}_err'].values[ms] ** 2
        bad = (hh & ~np.isfinite(r)).any(1); e2 = np.nan_to_num(e2, nan=0.0); C = np.zeros((n, 4, 4))
        for j in range(4):
            C[:, j, j] = np.maximum(e2[:, j] + e2[:, j + 1] + LS['sint'][PSJ[j]] ** 2, (W0 / NSIG) ** 2)
            if j < 3: C[:, j, j + 1] = C[:, j + 1, j] = -e2[:, j + 1]
        C = np.where(hh[:, :, None] & hh[:, None, :], C, 0.0) + (~hh)[:, :, None] * np.eye(4)[None]   # marginalise missing colours
        r = np.where(hh, np.nan_to_num(r), 0.0); chi = np.einsum('ni,ni->n', r, np.linalg.solve(C, r[..., None])[..., 0])
        ok[ms] = (chi < stats.chi2.ppf(P3SIG, np.maximum(hh.sum(1), 1))) & ~bad
    return anyh, ok & anyh
def phot_flags(LS, d):
    HAS = np.zeros((len(d), len(KS)), bool); OK = np.zeros_like(HAS)
    for j, k in enumerate(KS): HAS[:, j], OK[:, j] = colour_pass(LS, d, k)
    nfail = (HAS & ~OK).sum(1); nav = HAS.sum(1)
    if PS1_JOINT:   # the PS1 block counts as one colour in the failure / availability counts
        hj, oj = ps1_joint(LS, d, HAS, OK); nj = [j for j, k in enumerate(KS) if k not in PSJ]
        nfail = (HAS[:, nj] & ~OK[:, nj]).sum(1) + (hj & ~oj); nav = HAS[:, nj].sum(1) + hj
    return HAS, OK, (nav >= 1) & (nfail == 0), (nav >= 3) & (nfail <= 1)
def fit_loci(T, label):
    LS = dict(offs={}, sint={k: 0.0 for k in KS}); B0 = T[T.Mr >= MR_LO]
    for sv in ('N', 'S'):
        m = (B0.ls_gr_s == sv) & (np.abs(B0.ls_gr - iso_ms('ls_gr', sv, B0.Mr.values)) < 0.15)
        o = fit_offset(B0[m], 'ls_gr', sv)
        if o: LS['offs'][('ls_gr', sv)] = o
    _, okg = colour_pass(LS, T, 'ls_gr'); sel = T[okg & (T.Mr >= MR_LO)]
    for it in range(3):
        for k in KS:
            for sv in np.unique(np.asarray(sel[f'{k}_s'])[np.isfinite(sel[k].values)]):
                o = fit_offset(sel[np.asarray(sel[f'{k}_s']) == sv], k, sv)
                if o: LS['offs'][(k, sv)] = o
                else: LS['offs'].pop((k, sv), None)
            s = sel[np.isfinite(sel[k]) & (sel.rr < 20.5)]
            if len(s) >= 10:
                res = s[k].values - np.array([iso_ms(k, sv, np.array([M]))[0] + off_at(LS, k, sv, np.array([M]))[0] for sv, M in zip(np.asarray(s[f'{k}_s']), s.Mr.values)])
                res = res[np.isfinite(res)]; rsd = 1.4826 * np.median(np.abs(res - np.median(res))); LS['sint'][k] = float(np.sqrt(max(0.0, rsd ** 2 - np.median(s[f'{k}_e']) ** 2)))
        _, _, pall, _ = phot_flags(LS, T); sel = T[pall & (T.Mr >= MR_LO)]
        print(f'loci {label} iteration {it}: training members {len(sel)}; ' + ', '.join(f'{k} n={int(np.isfinite(sel[k]).sum())} s_int={LS["sint"][k]:.3f}' for k in KS), flush=True)
    LS['n_train'] = len(sel); return LS
LOCI = {'all': fit_loci(TRN, 'all'), 'A': fit_loci(TRN[TRN.half == 'A'].reset_index(drop=True), 'A'), 'B': fit_loci(TRN[TRN.half == 'B'].reset_index(drop=True), 'B')}
json.dump({v: {f'{k}|{sv}': dict(o, s_int=L['sint'][k]) for (k, sv), o in L['offs'].items()} | {'_n_train': L['n_train']} for v, L in LOCI.items()},
          open(S_ / 'loci.json', 'w'), indent=1)

# ---------- pass 2: PM-arm rows in the on/off regions with the photometric flags of every locus set
def region(d):
    fp = np.array([(a, b) in FP for a, b in zip(d.cell1, d.cell2)])
    spur = d.phi1.between(-36, -24) & d.d2.between(0.4, 2.0)
    return fp & (np.abs(d.d2) < ON), fp & (np.abs(d.d2) > OFF[0]) & (np.abs(d.d2) < OFF[1]) & ~spur
ROWS = []
for i, f in enumerate(strips):
    d = pm_arms(prep(f)); on, off = region(d); d['on'], d['off'] = on, off
    d['sky'] = np.array([(a, b) in FP for a, b in zip(d.cell1, d.cell2)]) & (np.abs(d.d2) < SKY) if FINAL else np.zeros(len(d), bool)
    d = d[(d.pm_box | d.pm_tbox | d.pm_tboxe) & (on | off | d.sky)].reset_index(drop=True)
    if not len(d): continue
    new = {'faint': (d.rr >= 21).values}
    for vname, LS in LOCI.items():
        HAS, OK, pall, ptol = phot_flags(LS, d)
        new[f'p_all_{vname}'], new[f'p_tol1_{vname}'], new[f'p_lsgr_{vname}'] = pall, ptol, OK[:, KS.index('ls_gr')]
        new[f'p_tol1u_{vname}'] = pall | ptol
        for j, k in enumerate(KS): new[f'h_{k}_{vname}'], new[f'o_{k}_{vname}'] = HAS[:, j], OK[:, j]
    base = ['ra', 'dec', 'phi1', 'phi2', 'd2', 'cell1', 'cell2', 'rr', 'Mr', 'b5', 'half', 'on', 'off', 'sky', 'pm_box', 'pm_tbox', 'pm_tboxe', 'dmu1', 'dmu2', 'sig'] + [f'{k}{x}' for k in KS for x in ('', '_e', '_s')]
    keep = pd.concat([d[base], pd.DataFrame(new)], axis=1); ROWS.append(keep); print(f'pass 2 [{i + 1}/{len(strips)}] {Path(f).name}: {len(keep)} PM-arm rows', flush=True)
R = pd.concat(ROWS, ignore_index=True)
isA = (R.half == 'A').values; new = {}
for c in [f'p_{ph}' for ph in PHS] + [f'{t}_{k}' for k in KS for t in ('h', 'o')]:   # held-out = other half's loci; in-sample = own half's
    new[f'{c}_held'] = np.where(isA, R[f'{c}_B'], R[f'{c}_A']); new[f'{c}_ins'] = np.where(isA, R[f'{c}_A'], R[f'{c}_B'])
R = pd.concat([R, pd.DataFrame(new)], axis=1)
for v in ('all', 'ins', 'held'):   # colours available (a locus exists for the star's system): denominators of eff_av
    nav = np.sum([R[f'h_{k}_{v}'].values for k in KS], 0)
    R[f'av_all_{v}'], R[f'av_tol1_{v}'], R[f'av_lsgr_{v}'] = nav >= 1, nav >= 3, R[f'h_ls_gr_{v}'].values; R[f'av_tol1u_{v}'] = nav >= 1
R.to_parquet(S_ / 'pm_rows.parquet', index=False)
R = R[R.on | R.off].reset_index(drop=True); isA = (R.half == 'A').values   # scoring: on / off regions only (no-op unless FINAL)

# ---------- scoring
fpc = pd.DataFrame(list(FP), columns=['cell1', 'cell2']); fpc['p1'] = (fpc.cell1 + 0.5) * CELL; fpc['p2'] = (fpc.cell2 + 0.5) * CELL
fpc['d2'] = fpc.p2 - np.polyval(P['phi2_poly'], fpc.p1); fpc['b5'] = (np.floor(fpc.p1 / 5) * 5).astype(int)
fpc['on'] = np.abs(fpc.d2) < ON; fpc['off'] = (np.abs(fpc.d2) > OFF[0]) & (np.abs(fpc.d2) < OFF[1]) & ~(fpc.p1.between(-36, -24) & fpc.d2.between(0.4, 2.0))
A_ = fpc.groupby('b5').agg(A_on=('on', 'sum'), A_off=('off', 'sum')) * CELL ** 2; KA = (A_.A_on / A_.A_off).replace(np.inf, np.nan).dropna()
CT['k'] = CT.c_on / CT.c_off; CT['vk'] = CT.k ** 2 * (1 / CT.c_on + 1 / CT.c_off); CT['k_area'] = CT.index.get_level_values('b5').map(KA)
CTok = CT[(CT.c_on >= CTRL_MIN) & (CT.c_off >= CTRL_MIN) & CT.k_area.notna()]; CT.to_csv(S_ / 'background_k.csv')
print('control k per (phi1 bin, r_0 bin) vs area k:\n' + CT.round(4).to_string(), flush=True)
R['mb'] = np.clip(np.digitize(R.rr.values, MBE) - 1, 0, len(MBE) - 2)
key = pd.MultiIndex.from_arrays([R.b5.values, R.mb.values]); good = key.isin(CTok.index)
print(f'rows dropped (control bin < {CTRL_MIN} stars or no area): {int((~good).sum())} of {len(R)} ({int((~good & R.on.values).sum())} on-stream)', flush=True)
R = R[good].reset_index(drop=True); isA = (R.half == 'A').values
BI = pd.MultiIndex.from_arrays([R.b5.values, R.mb.values]).map({kk: i for i, kk in enumerate(CTok.index)}).values.astype(int); NB = len(CTok)
KN = dict(ctrl=(CTok.k.values, CTok.vk.values), area=(CTok.k_area.values, np.zeros(NB)))
Kb, VKb = KN['ctrl']; ONR = R.on.values
def parts(m):
    m = np.asarray(m, bool); return int((m & ONR).sum()), np.bincount(BI[m & ~ONR], minlength=NB)
def ex(m):
    """background-subtracted on-stream excess, its variance (Poisson + k), N_on, scaled background"""
    n, o = parts(m); bk = Kb @ o; return n - bk, n + (Kb ** 2) @ o + (o ** 2) @ VKb, n, bk
def eff(mpm, mpass):
    mpm = np.asarray(mpm, bool); mpass = np.asarray(mpass, bool); n1, o1 = parts(mpm & mpass); n2, o2 = parts(mpm & ~mpass)
    Ep, Ef = n1 - Kb @ o1, n2 - Kb @ o2; E = Ep + Ef
    if E <= 0: return np.nan, np.nan
    v = (Ef ** 2 * (n1 + (Kb ** 2) @ o1) + Ep ** 2 * (n2 + (Kb ** 2) @ o2)) / E ** 4 + (((Ep * o2 - Ef * o1) / E ** 2) ** 2) @ VKb
    return Ep / E, np.sqrt(v)
def diff(m1, m2):
    """E(m1) - E(m2) for disjoint m1, m2 and its variance"""
    n1, o1 = parts(m1); n2, o2 = parts(m2)
    return (n1 - Kb @ o1) - (n2 - Kb @ o2), n1 + n2 + (Kb ** 2) @ (o1 + o2) + ((o1 - o2) ** 2) @ VKb, n1, n2
SUB = dict(all=np.ones(len(R), bool), bright=~R.faint.values, faint=R.faint.values, halfA=isA, halfB=~isA)
rows = []
for norm in ('area', 'ctrl'):   # ctrl last: the later sections use it
  Kb, VKb = KN[norm]
  for pm in PMS:
      mpm = R[f'pm_{pm}'].values
      for ph in PHS:
          for sub, ms in SUB.items():
              E0, v0, n0, b0 = ex(mpm & ms)
              for sc_, v in (('full', 'all'), ('insample_half', 'ins'), ('heldout', 'held')):
                  mp = R[f'p_{ph}_{v}'].values; E, vE, n, bk = ex(mpm & ms & mp); e, se = eff(mpm & ms, mp)
                  ea, sea = eff(mpm & ms & R[f'av_{ph}_{v}'].values, mp)
                  rows.append(dict(norm=norm, pm=pm, phot=ph, subset=sub, score=sc_, E_pm=E0, sE_pm=np.sqrt(v0), N_on=n, bkg=bk, excess=E, sE=np.sqrt(vE),
                                   SN=E / np.sqrt(vE) if vE > 0 else np.nan, purity=E / n if n else np.nan, eff=e, s_eff=se, eff_av=ea, s_eff_av=sea))
              mi, mh = R[f'p_{ph}_ins'].values, R[f'p_{ph}_held'].values   # optimism: disjoint sets
              D, vD, n1, n2 = diff(mpm & ms & mi & ~mh, mpm & ms & ~mi & mh)
              rows.append(dict(norm=norm, pm=pm, phot=ph, subset=sub, score='optimism', E_pm=E0, sE_pm=np.sqrt(v0), N_on=n1 + n2, excess=D, sE=np.sqrt(vD),
                               SN=D / np.sqrt(vD) if vD > 0 else np.nan, eff=D / E0 if E0 > 0 else np.nan,
                               s_eff=np.sqrt(vD) / E0 if E0 > 0 else np.nan, n_ins_only=n1, n_held_only=n2))
T = pd.DataFrame(rows); T.to_csv(S_ / 'scores.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
print(T[T.subset.isin(['all', 'faint']) & (T.phot != 'lsgr')].round(3).to_string(index=False), flush=True)
# per 5-deg bin, held-out vs full, primary arm tbox + all
pb = []
for b5 in sorted(set(R.b5)):
    mb = (R.b5 == b5).values
    for pm, ph in (('tbox', 'all'), ('tboxe', 'tol1u' if FINAL else 'all')):
        for sc_, col in (('full', f'p_{ph}_all'), ('heldout', f'p_{ph}_held')):
            E, vE, n, bk = ex(R[f'pm_{pm}'].values & mb & R[col].values); pb.append(dict(b5=b5, half='A' if (b5 // 5) % 2 == 0 else 'B', pm=pm, phot=ph, score=sc_, excess=E, sE=np.sqrt(vE), N_on=n, bkg=bk))
PB_ = pd.DataFrame(pb); PB_.to_csv(S_ / 'scores_phi1.csv', index=False)
# leave-one-out per colour (tbox): stars passing every OTHER available colour; full vs held-out loci
lr = []
for sc_ in ('all', 'held'):
    H_ = np.stack([R[f'h_{k}_{sc_}'].values for k in KS], 1); OK_ = np.stack([R[f'o_{k}_{sc_}'].values for k in KS], 1); nfail = (H_ & ~OK_).sum(1)
    for j, k in enumerate(KS):
        base = R.pm_tbox.values & H_[:, j] & ((nfail - (H_[:, j] & ~OK_[:, j])) == 0)
        e, se = eff(base, OK_[:, j]); Eb, _, _, bk = ex(base); _, _, _, bkp = ex(base & OK_[:, j])
        lr.append(dict(colour=k, score='full' if sc_ == 'all' else 'heldout', N_on=int((base & R.on.values).sum()), excess=Eb, eff=e, s_eff=se,
                       rejection=1 - bkp / bk if bk > 0 else np.nan, s_int=LOCI['all']['sint'][k]))
LR = pd.DataFrame(lr); LR.to_csv(S_ / 'leave_one_out.csv', index=False); print(LR.round(3).to_string(index=False), flush=True)
# locus consistency A vs B
lc = []
for (k, sv) in sorted(set(LOCI['A']['offs']) | set(LOCI['B']['offs'])):
    oa, ob = LOCI['A']['offs'].get((k, sv)), LOCI['B']['offs'].get((k, sv))
    if oa is None or ob is None: lc.append(dict(colour=k, sys=sv, dof=0, note='locus in one half only')); continue
    ba = {round(r[0], 3): r for r in oa['bins']}; bb = {round(r[0], 3): r for r in ob['bins']}; cm = sorted(set(ba) & set(bb))
    z = np.array([(ba[c][1] - bb[c][1]) / np.hypot(ba[c][2], bb[c][2]) for c in cm]); chi2 = float((z ** 2).sum())
    lc.append(dict(colour=k, sys=sv, dof=len(cm), chi2=chi2, p=float(stats.chi2.sf(chi2, len(cm))) if len(cm) else np.nan,
                   max_abs_z=float(np.abs(z).max()) if len(cm) else np.nan, mean_diff=float(np.mean([ba[c][1] - bb[c][1] for c in cm])) if cm else np.nan,
                   n_A=int(sum(ba[c][3] for c in cm)), n_B=int(sum(bb[c][3] for c in cm)), sint_A=LOCI['A']['sint'][k], sint_B=LOCI['B']['sint'][k]))
LC = pd.DataFrame(lc); LC.to_csv(S_ / 'locus_consistency.csv', index=False); print(LC.round(4).to_string(index=False), flush=True)

# ---------- figures
fig, ax = plt.subplots(2, 4, figsize=(21, 8.5))
cols_ = dict(full='0.55', insample_half='C0', heldout='C3')
for r_, sub in enumerate(('bright', 'faint')):
    for c_, (q, lab) in enumerate((('eff', 'efficiency E(PM & phot) / E(PM)'), ('eff_av', 'efficiency among stars with the colours'), ('purity', 'purity (excess / N_on)'), ('SN', 'S/N'))):
        a = ax[r_, c_]; x0 = 0; ticks = []
        for pm in PMS:
            for ph in PHS:
                for j, sc_ in enumerate(('full', 'insample_half', 'heldout')):
                    s = T[(T.norm == 'ctrl') & (T.pm == pm) & (T.phot == ph) & (T.subset == sub) & (T.score == sc_)].iloc[0]
                    err = s[f's_{q}'] if q in ('eff', 'eff_av') else None
                    a.errorbar(x0 + (j - 1) * 0.25, s[q], yerr=err, fmt='o', ms=5, c=cols_[sc_], label=sc_ if (x0 == 0 and r_ == 0 and c_ == 0) else None)
                ticks.append((x0, f'{pm}\n{ph}')); x0 += 1
        a.set_xticks([t[0] for t in ticks]); a.set_xticklabels([t[1] for t in ticks], fontsize=7); a.set_title(f'{sub} (r$_0$ {"< 21" if sub == "bright" else ">= 21"}): {lab}', fontsize=9)
        a.grid(axis='y', lw=0.3)
ax[0, 0].legend(fontsize=8); fig.suptitle('GD-1 split-half validation: loci trained on all (grey), own half (blue), other half = held-out (red)', fontsize=11)
fig.tight_layout(); fig.savefig(S_ / 'fig_splithalf_scores.png', dpi=130); plt.close(fig)
kv = sorted(set(LOCI['A']['offs']) | set(LOCI['B']['offs'])); nc = 4; nr = int(np.ceil(len(kv) / nc))
fig, ax = plt.subplots(nr, nc, figsize=(4.3 * nc, 3.4 * nr)); ax = ax.ravel(); Mg = np.linspace(MR_LO, 10.4, 200)
for a, (k, sv) in zip(ax, kv):
    for vname, c in (('A', 'C0'), ('B', 'C3'), ('all', 'k')):
        o = LOCI[vname]['offs'].get((k, sv))
        if o is None: continue
        a.plot(Mg, off_at(LOCI[vname], k, sv, Mg), c=c, lw=1 if vname == 'all' else 1.5, ls='--' if vname == 'all' else '-', label=vname)
        if vname != 'all':
            bt = np.array(o['bins']); a.errorbar(bt[:, 0] + (0.05 if vname == 'B' else -0.05), bt[:, 1], yerr=bt[:, 2], fmt='o', ms=3, c=c)
    s = LC[(LC.colour == k) & (LC.sys == sv)].iloc[0]
    a.set_title(f'{k} [{sv}]  ' + (f'chi2 {s.chi2:.1f}/{int(s.dof)}  p={s.p:.2g}' if s.dof > 0 else 'one half only'), fontsize=8)
    a.set_xlabel('M$_r$', fontsize=8); a.axhline(0, c='0.7', lw=0.5)
ax[0].legend(fontsize=7); ax[0].set_ylabel('colour offset from MIST [Fe/H] = -2.0')
for a in ax[len(kv):]: a.axis('off')
fig.suptitle('Empirical locus offsets: half A (blue) vs half B (red) binned medians and quadratics; all-star fit dashed', fontsize=10)
fig.tight_layout(); fig.savefig(S_ / 'fig_splithalf_loci.png', dpi=120); plt.close(fig)
fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
for pm, mk in (('tbox', 'o'), ('tboxe', 's')):
    for sc_, c in (('full', '0.5'), ('heldout', 'C3')):
        s = PB_[(PB_.pm == pm) & (PB_.score == sc_)].sort_values('b5')
        ax[0].errorbar(s.b5 + 2.5 + (0.3 if sc_ == 'heldout' else 0) + (0.6 if pm == 'tboxe' else 0), s.excess, yerr=s.sE, fmt=mk, ms=4, c=c, label=f'{pm} {sc_}')
        ax[1].plot(s.b5 + 2.5 + (0.3 if sc_ == 'heldout' else 0) + (0.6 if pm == 'tboxe' else 0), s.excess / s.sE, mk, ms=4, c=c)
for b5 in sorted(set(R.b5)):
    if (b5 // 5) % 2 == 0:
        for a in ax: a.axvspan(b5, b5 + 5, color='C0', alpha=0.06, lw=0)
ax[0].set_ylabel('on-stream excess (tbox: phot all; tboxe: ' + ('tol1u)' if FINAL else 'all)')); ax[0].legend(fontsize=8, ncol=4); ax[1].set_ylabel('S/N'); ax[1].set_xlabel('$\\varphi_1$ (deg)  (shaded = half A)')
fig.tight_layout(); fig.savefig(S_ / 'fig_splithalf_phi1.png', dpi=130); plt.close(fig)
fig, ax = plt.subplots(1, 1, figsize=(11, 4.5)); x = np.arange(len(KS))
for j, (sc_, c) in enumerate((('full', '0.55'), ('heldout', 'C3'))):
    s = LR[LR.score == sc_].set_index('colour').loc[KS]
    ax.errorbar(x + (j - 0.5) * 0.25, s.eff, yerr=s.s_eff, fmt='o', c=c, label=f'efficiency ({sc_} loci)')
    ax.plot(x + (j - 0.5) * 0.25, s.rejection, 'x', c=c, ms=7, label=f'background rejected ({sc_} loci)')
ax.set_xticks(x); ax.set_xticklabels([f'{k}\n{int(n)}' for k, n in zip(KS, LR[LR.score == 'full'].set_index('colour').loc[KS].N_on)], fontsize=8)
ax.axhline(1, c='k', lw=0.5, ls=':'); ax.set_ylim(-0.1, 1.4); ax.legend(fontsize=8, ncol=2)
ax.set_title('leave-one-out per colour (tbox; stars passing every other available colour); label = on-stream N with the colour', fontsize=9)
fig.tight_layout(); fig.savefig(S_ / 'fig_splithalf_loo.png', dpi=130); plt.close(fig)
print('done', flush=True)
