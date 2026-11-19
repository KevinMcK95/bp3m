"""v3 BUILD (11-02; user: CFHT errors calibrated per DETECTION as for SDSS, not by a PM-level scale).  build_full_v2.py with:
 * frames from astrom_v3/ (calib_frame_v3: v2 maps and positions; covariance components cen / floor2 per axis (leave-one-out) /
   vpred (exact map prediction variance)); index full/frames_v3.csv; frames without ERRMOD = v3loo are a hard error;
 * detection covariance C = a(SNR)^2 cen + diag(floor2 + vpred), a(SNR) from held-out Gaia single detections (star-hash half 0;
   half 1 validates) (calib_sdss/errmodel/scale_model.json, cfht_err_model.py);
 * nested shared terms per axis (cfht_err_model.py: robust correlations of standardised held-out Gaia residuals, night_model.json):
   per star-night tau2 = rho_n(SNR) V and per star-season (round(year)) tau2s = rho_s(SNR) V; both are part of each detection's
   variance V, so D = V - tau2 - tau2s and Sigma = D + night blocks + season blocks, handled exactly by a two-level Woodbury
   correction of the per-source normal equations (tests/test_nested_woodbury.py: = dense GLS to 2e-15);
 * output strips_v3/ (v3g / v3ps1), master_v3.parquet.  SDSS and PS1 rows unchanged.
 * PS1 DR2 mean PSF photometry columns ps_g..ps_y (+ _err, observed), ps_sep, ps_nDetections, ps_qualityFlag, ps_objInfoFlag,
   ps_psf_kron_r, ps_tile_gap (strip touches one of the 5 unfetched tiles), matched at T_PS1 = 2012.0 within 1.0" (output only).
* GD1_CALIB=v4 (11-02 late; user HARD RULE: full 5D propagation of the Gaia calibrators in every calibration): the same build on
   the v4 calibrations -- frames astrom_v4/ (calib_frame_v4: header GAIAPROP = 5d_l21 required), index full/frames_v4.csv, SDSS
   external/sdss_dr17_astrom_cal_v4, CFHT error model calib_sdss_v4/errmodel, PS1 external/ps1_dr2_cal_full_v4 +
   calib_ps1_full_v4/season_model.json, output strips_v4 (strips_v4ps1 with GD1_PS1_EPOCH=1), master_v4.parquet.  Any explicitly
   given input dir that is not a v4 product is a hard error (no v3 / v4 mixing).  Default GD1_CALIB=v3 = unchanged v3 behaviour.
v2 docstring follows.
v2 BUILD (10-27, LAB_NOTEBOOK §6ai/§6ak; user: adopt SDSS epochs, the joint nonlinear LS-colour DCR, per-class PM scaling).
Differences from build_full.py (v1, kept for reproducibility):
 * frames from astrom_v2/ (calib_full_v2.py: joint per-CCD maps + DCR along the parallactic direction, spline in LS observed
   g-z, header DCR_Q / DCR_B0..7 / DCR_KP); index full/frames_v2.csv.
 * DCR colour per master = LS DR10 OBSERVED g-z.  Candidates (value, sigma): LS g-z at the seed (flux errors); Gaia G-RP, SDSS
   observed g-r, CFHT observed g-r, each mapped to g-z by a per-strip robust quadratic on stars with sigma(LS g-z) < 0.05 (sigma =
   the mapping's robust rms in the star's magnitude half, + the input colour error x local slope); the smallest sigma wins
   (dcr_colour_src 4 LS / 3 Gaia / 2 SDSS / 1 CFHT); none -> strip median, sigma = robust spread (src 0).
 * PM fit: 5 parameters per source (x0, y0, mu_x, mu_y, dc): dc = the colour error, prior N(0, sigma_c^2), design column = the
   frame's d corr / d c at the source colour -> the colour uncertainty is marginalised exactly and correlated across epochs as it
   should be.  Position-only sources: (x0, y0, dc).
 * SDSS DR17 calibrated epochs always included (GD1_SDSS_EPOCH behaviour); g frames enter the astrometry when GD1_G_ASTROM=1
   (test arm, output strips_v2g/).
Output full/strips_v2/ (strips_v2g/), master_v2.parquet.

Full-area GD-1 MegaCam catalogue (10-26 initial analysis): multi-epoch positions -> linear-motion PM fit per source, plus
external photometry (Legacy Surveys DR10, SDSS DR17) and Gaia DR3 columns.  Generalises build_catalog.py (prototype:
CFIS-master, two eras, PM = difference of era means) to any mix of eras.

Per 1-deg strip in phi1 (sources owned by the strip of their seed position; detections loaded with an 11" margin):
 1. Frames: astrom_full/<exp>.fits (calib_full.py).  r/i frames seed and carry the astrometry, ordered CFIS (>= 2017.5) ->
    2014-2017.5 -> pre-2014, longest exposure first; g frames attach afterwards (photometry only: g-band DCR residuals are
    too large for astrometry, prototype).
 2. Matching: nearest master within r(dt) = 0.35" + 0.03"/yr |t_frame - t_seed| (cap 1.0"; 30 mas/yr allowed), else the
    detection seeds a new master.  A master with two detections in one exposure is dropped (ambiguous; prototype rule).
 3. Colour for DCR: Gaia BP-RP if the source has a Gaia match; else observed LS DR10 g-r (or CFHT g-r) mapped to BP-RP by
    a linear fit on the strip's Gaia stars; else 1.0 (flag dcr_colour_src = 0).  Positions corrected by k (c - 1) per frame.
 4. PM: generalised least squares per source over its r/i detections with their full 2x2 covariances, x(t) = x0 + mu
    (t - t_ref), t_ref = weight-mean epoch; one 5-sigma (chi2_2 > 28.7) per-detection clip when >= 3 detections;
    chi2/dof, n_det, n_seasons, span reported.  Each detection enters once; no Gaia position/PM enters the fit (the Gaia
    stars are the calibrators of every frame, so a combined CFHT+Gaia PM would double-count).
 5. External: LS DR10 (0.7") and SDSS DR17 (1.0") matched at the position propagated with the CFHT PM to 2017.0 / 2003.0
    (PM used only when sigma < 5 mas/yr).  LS: dereddened g r i z (mw_transmission), W1/W2, type, maskbits, fracflux.
    SDSS: dereddened ugriz PSF mags, type, clean.  Gaia DR3 columns through the calibration match (gaia_id).
 6. Photometry: inverse-variance mean MAG_PSF per (band, filter generation): *_new = 2015+ (MP96x2), *_old = earlier.
Output full/strips/strip_<p1>.parquet; full/master.parquet concatenated by full_concat (run with 'concat').
GD1_SDSS_EPOCH=1 (10-27): SDSS DR17 single-epoch r-band detections recalibrated to Gaia DR3 (calib_sdss.py ->
external/sdss_dr17_astrom_cal/: per-field quadratic + per-run colour term, error model validated to r = 23) enter the step-4
PM fit as extra detections (each SDSS run = one independent image; matched to the nearest master within the same r(dt) rule
as CFHT; two detections from one run on one master -> that run's detections dropped for the master).  SDSS positions carry
their own DCR term, so no k (c - 1) is applied to them.  Adds n_det_sdss, span_cfht, n_season_cfht.  Output in
full/strips_sdss/ (and master_sdss.parquet) so the CFHT-only build stays intact.
Usage: build_full.py <p1> [<p1> ...] | concat"""
import sys, os, glob, time, json, numpy as np, pandas as pd
from pathlib import Path
from astropy.table import Table
from astropy.io import fits
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).parent))
from gd1_common import to_gd1, ebv_sfd
from calib_frame import fit_half
import calib_frame_v2 as C2
SDSS_EP = True; G_ASTROM = os.environ.get('GD1_G_ASTROM', '0') == '1'; SDIR = 'strips_v3g' if G_ASTROM else 'strips_v3'
PS1_EP = os.environ.get('GD1_PS1_EPOCH', '0') == '1'; PS1_FILT = os.environ.get('GD1_PS1_FILT', 'grizy')   # 10-29 test arm: calib_ps1.py epochs
PS1_CAL = os.environ.get('GD1_PS1_CAL_DIR', 'external/ps1_dr2_cal')                                        # 11-02: full-area run -> external/ps1_dr2_cal_full
PS1_SEASON = os.environ.get('GD1_PS1_SEASON_MODEL', 'calib_ps1/season_model.json')
if PS1_EP: SDIR = 'strips_v3ps1'
CALIB = os.environ.get('GD1_CALIB', 'v3')                                                                   # 11-02 late: v4 = 5D calibrations
if CALIB not in ('v3', 'v4'): raise ValueError(f'GD1_CALIB={CALIB!r}')
ASTROM, FRAMES_CSV, SDSS_CAL, GAIAPROP = 'astrom_v3', 'frames_v3.csv', 'sdss_dr17_astrom_cal', None
if CALIB == 'v4':
    if G_ASTROM: raise ValueError('GD1_CALIB=v4 with GD1_G_ASTROM is not defined')
    ASTROM, FRAMES_CSV, SDSS_CAL, GAIAPROP = 'astrom_v4', 'frames_v4.csv', 'sdss_dr17_astrom_cal_v4', '5d_l21'
    SDIR = 'strips_v4ps1' if PS1_EP else 'strips_v4'
    PS1_CAL = os.environ.get('GD1_PS1_CAL_DIR', 'external/ps1_dr2_cal_full_v4'); PS1_SEASON = os.environ.get('GD1_PS1_SEASON_MODEL', 'calib_ps1_full_v4/season_model.json')
    for _v in (PS1_CAL, PS1_SEASON, os.environ.get('GD1_ERRMODEL_DIR', 'calib_sdss_v4/errmodel'), os.environ.get('GD1_SDIR', SDIR)):
        if '_v4' not in _v: raise ValueError(f'GD1_CALIB=v4 but input / output {_v!r} is not a v4 product')
# v3 (11-02): per-detection CFHT error model (astrom_v3 components, a(SNR) on the centroid term, shared per-star-night term)
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
EMD = Path(os.environ.get('GD1_ERRMODEL_DIR', str(GD1_DIR / ('calib_sdss_v4/errmodel' if CALIB == 'v4' else 'calib_sdss/errmodel'))))
_SC = json.load(open(EMD / 'scale_model.json')); _NM = json.load(open(EMD / 'night_model.json'))     # hard error if absent
def a_of_snr(snr): return np.interp(np.log10(np.clip(snr, 1, None)), _SC['log_snr_knots'], _SC['a'])
def rho_n_of_snr(snr, ax): return np.interp(np.log10(np.clip(snr, 1, None)), _NM['log_snr_knots'], _NM[f'rho_n_{ax}'])   # per star-night (corr.)
def rho_s_of_snr(snr, ax): return np.interp(np.log10(np.clip(snr, 1, None)), _NM['log_snr_knots'], _NM[f'rho_s_{ax}'])   # per star-season (corr.)
# 10-29: MegaCam photometry calibrated per frame/CCD (photcal_frames.py: LS DR10 relative zero points anchored to the Elixir median;
# 103 frames had run with the 30.0 fallback zero point).  CCDs without a zero point give no photometry.  GD1_PHOTCAL=0 = pre-10-29.
PHOTCAL = os.environ.get('GD1_PHOTCAL', '1') == '1'
SDIR = os.environ.get('GD1_SDIR', SDIR)   # 10-29: release rebuild with provenance columns -> strips_v2p (PMs must equal strips_v2)
AST_BANDS = ['r', 'i', 'g'] if G_ASTROM else ['r', 'i']
G = GD1_DIR; OUT = G / 'full'; (OUT / SDIR).mkdir(parents=True, exist_ok=True)
MAS = 3.6e6; MARGIN = 11 / 3600
T_LS, T_SDSS = 2017.0, 2003.0
T_PS1 = 2012.0   # 11-02: PS1 DR2 mean-photometry epoch (objects' epochMean 2010-2014; a 1-yr offset moves a 10 mas/yr star 0.01")
PS1_TILES = {(round(float(l.split()[0]), 2), round(float(l.split()[1]), 2)) for fn in ('full_tiles.txt', 'pilot_tiles.txt')
             for l in open(GD1_DIR / 'external/ps1_dr2' / fn) if l.strip()}   # the fetched footprint
PS1_MISSING = {(132.0, 14.5), (147.0, 31.5), (175.5, 49.5), (178.5, 51.5), (198.5, 57.5)}   # fetch failures (MAST 500): coverage gap, never filled
def load_ps1_obj(ra_lo, ra_hi, de_lo, de_hi):
    """PS1 DR2 ObjectThin + MeanObject rows (external/ps1_dr2/obj_<tile>, 0.5-deg tiles, nDetections >= 3) over the region; the
    closed tile rectangles overlap on their edges -> each objID once.  A tile neither on disk nor in PS1_MISSING is a hard error."""
    parts, gap = [], []
    for a in np.arange(np.floor(ra_lo * 2) / 2, ra_hi + 1e-9, 0.5):
        for b in np.arange(np.floor(de_lo * 2) / 2, de_hi + 1e-9, 0.5):
            if (round(a, 2), round(b, 2)) not in PS1_TILES: continue          # outside the fetched GD-1 footprint
            f = G / f'external/ps1_dr2/obj_{a:07.2f}_{b:+06.2f}.parquet'
            if f.exists(): parts.append(pd.read_parquet(f))
            elif (round(a, 2), round(b, 2)) in PS1_MISSING: gap.append((a, b))
            else: raise FileNotFoundError(f'PS1 object tile missing: {f}')
    O = pd.concat(parts, ignore_index=True).drop_duplicates('objID') if parts else None
    return O, gap
if os.environ.get('GD1_SDSS_DEV') != '1':
    _n = len(glob.glob(str(G / f'external/{SDSS_CAL}/tile_*.parquet'))); _e = len(pd.read_csv(G / 'external/ls_dr10/tiles.csv'))
    if _n != _e: raise RuntimeError(f'calibrated SDSS epochs incomplete: {_n}/{_e} tiles (GD1_SDSS_DEV=1 for development only)')

def frame_index():
    f = OUT / FRAMES_CSV
    fs = sorted(f for f in glob.glob(str(G / f'{ASTROM}/*.fits')) if not f.endswith('.tmp.fits'))
    if f.exists():
        F = pd.read_csv(f)
        if len(F) == len(fs): return F
    rows = []
    for p in fs:
        h = fits.getheader(p, 1)
        p1, p2 = to_gd1(np.array([h['RA0']]), np.array([h['DEC0']]))
        q, b, kp = C2.header_dcr(h)
        if h.get('ERRMOD') != 'v3loo': raise RuntimeError(f'{p}: ERRMOD {h.get("ERRMOD")!r}, expected v3loo (calib_frame_v3)')
        if GAIAPROP and h.get('GAIAPROP') != GAIAPROP: raise RuntimeError(f'{p}: GAIAPROP {h.get("GAIAPROP")!r}, expected {GAIAPROP} (calib_frame_v4)')
        rows.append(dict(exp=h['EXP'], path=p, year=h['YEAR'], mjd=h['MJD'], band=h['BAND'], ra0=h['RA0'], dec0=h['DEC0'], phi1=p1[0], phi2=p2[0],
                         dcr_q=q, dcr_kp=kp, airmass=h.get('AIRMASS', np.nan), **{f'dcr_b{i}': v for i, v in enumerate(b)}))
    F = pd.DataFrame(rows); F.to_csv(f, index=False); return F

def unit(ra, dec):
    a, d = np.radians(ra), np.radians(dec); return np.c_[np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]
chord = lambda arcsec: 2 * np.sin(np.radians(arcsec / 3600) / 2)

def load_ext(sub, ra_lo, ra_hi, de_lo, de_hi):
    fs = [f for f in glob.glob(str(G / f'external/{sub}/tile_*.parquet'))
          if ra_lo - 0.5 <= float(Path(f).stem.split('_')[1]) <= ra_hi and de_lo - 0.5 <= float(Path(f).stem.split('_')[2]) <= de_hi]
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)

def load_gaia(ra_lo, ra_hi, de_lo, de_hi):
    parts = []
    for ra in range(int(np.floor(ra_lo)), int(np.floor(ra_hi)) + 1):
        for de in range(int(np.floor(de_lo)), int(np.floor(de_hi)) + 1):
            f = G / f'gaia_tiles/tile_{ra % 360:03d}_{de:+03d}.parquet'
            if not f.exists(): raise FileNotFoundError(f)
            parts.append(pd.read_parquet(f))
    return pd.concat(parts, ignore_index=True).drop_duplicates('source_id').set_index('source_id')

def load_gaia_phot(ra_lo, ra_hi, de_lo, de_hi):
    parts = []
    for ra in range(int(np.floor(ra_lo)), int(np.floor(ra_hi)) + 1):
        for de in range(int(np.floor(de_lo)), int(np.floor(de_hi)) + 1):
            f = G / f'gaia_tiles_phot/tile_{ra % 360:03d}_{de:+03d}.parquet'
            if not f.exists(): raise FileNotFoundError(f)
            parts.append(pd.read_parquet(f))
    return pd.concat(parts, ignore_index=True).drop_duplicates('source_id').set_index('source_id')

_PS1M = None
def ps1_season_points(Pd):
    """10-29 (user: collapse PS1 into seasons to keep the uncertainties honest).  PS1 detection errors are correlated (held-out Gaia
    stars, calib_ps1/season_cov.csv): per object across ALL seasons (rho_obj ~ 0.046), extra within a season (rho_season(m)) and within
    a night (rho_night(m)), in units of sqrt(v_i v_j).  One normal point per (object, season = floor(epoch + 0.5)): inverse-variance
    mean position and epoch; per-axis variance with the within-season correlations (object part excluded):
        V = [sum 1/v + rs ((sum u)^2 - sum u^2) + (rn - rs) sum_nights ((sum_n u)^2 - sum_n u^2)] / W^2,  u = 1/sqrt(v), W = sum 1/v
    and the loading a = sum u / W of the per-object PS1 offset (nuisance (bx, by) ~ N(0, rho_obj), shared by the object's season
    points: cov(s, t) = rho_obj a_s a_t), fitted in the PM solve.  Night = floor(MJD + 0.08) (Haleakala)."""
    global _PS1M
    if _PS1M is None:
        _PS1M = json.load(open(G / PS1_SEASON))
    M_ = _PS1M; v = Pd.cxx.to_numpy(float); u = 1 / np.sqrt(v)
    mjd = (Pd.year.to_numpy() - 2000.0) * 365.25 + 51544.5
    P = Pd.assign(season=np.floor(Pd.year + 0.5).astype(int), night=np.floor(mjd + 0.08).astype(int), w=1 / v, u=u, u2=u * u,
                  wra=Pd.ra / v, wde=Pd.dec / v, wt=Pd.year / v, wm=Pd.m / v)
    gs = P.groupby(['mid', 'season'], sort=False)
    g = gs.agg(W=('w', 'sum'), U=('u', 'sum'), U2=('u2', 'sum'), ra=('wra', 'sum'), dec=('wde', 'sum'), t=('wt', 'sum'), mm=('wm', 'sum'), n=('w', 'size'))
    gn = P.groupby(['mid', 'season', 'night'], sort=False).agg(Un=('u', 'sum'), U2n=('u2', 'sum'))
    gn['q'] = gn.Un ** 2 - gn.U2n; Qn = gn.groupby(level=[0, 1]).q.sum().reindex(g.index).to_numpy()
    mbar = g.mm / g.W
    rs = np.interp(mbar, M_['knots_m'], M_['rho_season']); rn = np.interp(mbar, M_['knots_m'], M_['rho_night'])
    V = (g.W + rs * (g.U ** 2 - g.U2) + (rn - rs) * Qn) / g.W ** 2
    out = pd.DataFrame(dict(mid=g.index.get_level_values(0), ra=(g.ra / g.W).to_numpy(), dec=(g.dec / g.W).to_numpy(), year=(g.t / g.W).to_numpy(),
                            cxx=V.to_numpy(), cyy=V.to_numpy(), cxy=0.0, band='ps1', exp='ps1_s' + g.index.get_level_values(1).astype(str),
                            ps1a=(g.U / g.W).to_numpy(), **{c_: 0.0 for c_ in DCOLS}))
    return out, int(g.n.sum())

_ZP = None
def photcal_zp():
    """(exp, ccd) -> zp, zp_ok from photcal/zp_ccd.csv (every CCD of every frame with detections; the caller checks coverage)."""
    global _ZP
    if _ZP is None:
        _ZP = pd.read_csv(G / 'photcal/zp_ccd.csv', usecols=['exp', 'ccd', 'zp', 'ok']).rename(columns={'ok': 'zp_ok'})
    return _ZP

DCOLS = ['dcr_q', 'dcr_kp'] + [f'dcr_b{i}' for i in range(len(C2.KN))]

def dcr_rows(c, R):
    """Per detection: correction (cx, cy) and d corr / d c (jx, jy) in mas for source colour c (LS g-z) and the detection's
    frame DCR parameters (SDSS rows carry zeros -> no correction, no colour dependence)."""
    KN = C2.KN; q = R.dcr_q.to_numpy(float); kp = R.dcr_kp.to_numpy(float); Bm = R[[f'dcr_b{i}' for i in range(len(KN))]].to_numpy(float)
    cc = np.clip(c, KN[0], KN[-1]); H = C2.hat(cc); p_ = (H * Bm).sum(1); s_ = kp * (cc - C2.C0)
    j = np.clip(np.searchsorted(KN, c, side='right') - 1, 0, len(KN) - 2); ins = (c > KN[0]) & (c < KN[-1]); ii = np.arange(len(c))
    dp = np.where(ins, (Bm[ii, j + 1] - Bm[ii, j]) / (KN[j + 1] - KN[j]), 0.0); ds = np.where(ins, kp, 0.0)
    sq, cq = np.sin(q), np.cos(q)
    return p_ * sq + s_ * cq, p_ * cq - s_ * sq, dp * sq + ds * cq, dp * cq - ds * sq

def strip(p1):
    t0 = time.time(); out = OUT / f'{SDIR}/strip_{p1:+04d}.parquet'
    F = frame_index(); F = F[np.abs(F.phi1 - (p1 + 0.5)) < 1.3]
    if not len(F):
        print(f'strip {p1}: no frames', flush=True); return
    cats = []
    for r in F.itertuples():
        d = Table.read(r.path).to_pandas()
        ph1, ph2 = to_gd1(d.ra.values, d.dec.values)
        d = d[(ph1 >= p1 - MARGIN) & (ph1 < p1 + 1 + MARGIN) & (d.mag_psf < 90) & (d.magerr_psf > 0)]
        if not len(d): continue
        a2 = a_of_snr(d.snr_win.values) ** 2                                        # v3: C = a(SNR)^2 cen + diag(floor2 + vpred)
        d = d.assign(cxx=a2 * d.cen_xx + d.floor2_x + d.vpred_x, cyy=a2 * d.cen_yy + d.floor2_y + d.vpred_y, cxy=a2 * d.cen_xy)
        d = d.assign(exp=r.exp, year=r.year, night=int(np.floor(r.mjd)), band=r.band, dcr_q=r.dcr_q, dcr_kp=r.dcr_kp, **{f'dcr_b{i}': getattr(r, f'dcr_b{i}') for i in range(len(C2.KN))})
        cats.append(d)
    if not cats:
        print(f'strip {p1}: no detections', flush=True); return
    era = lambda y: 0 if y >= 2017.5 else (1 if y >= 2014 else 2)
    order = sorted(range(len(cats)), key=lambda i: (cats[i].band.iloc[0] == 'g', era(cats[i].year.iloc[0]), -len(cats[i])))
    # --- 2. matching
    mra, mdec, mt = np.zeros(0), np.zeros(0), np.zeros(0); tree = None; rows = []
    for i in order:
        c = cats[i]; t = c.year.iloc[0]; u = unit(c.ra.values, c.dec.values)
        if tree is not None:
            dist, j = tree.query(u, distance_upper_bound=chord(1.0)); ok = np.isfinite(dist)
            jj = np.clip(j, 0, len(mra) - 1)
            ok &= dist <= chord(np.minimum(0.35 + 0.03 * np.abs(t - mt[jj]), 1.0))
        else:
            ok = np.zeros(len(c), bool); jj = np.zeros(len(c), int)
        ids = np.where(ok, jj, -1); new = np.where(~ok)[0]
        ids[new] = len(mra) + np.arange(len(new))
        mra = np.r_[mra, c.ra.values[new]]; mdec = np.r_[mdec, c.dec.values[new]]; mt = np.r_[mt, np.full(len(new), t)]
        rows.append(c.assign(mid=ids))
        if len(new): tree = cKDTree(unit(mra, mdec))
    A = pd.concat(rows, ignore_index=True); del rows, cats
    n_det0 = len(A)
    dup = A.duplicated(['mid', 'exp'], keep=False); bad = np.unique(A.mid.values[dup]); A = A[~A.mid.isin(bad)]
    mph1, _ = to_gd1(mra, mdec); own = (mph1 >= p1) & (mph1 < p1 + 1)
    A = A[own[A.mid.values]].reset_index(drop=True)
    M = pd.DataFrame(index=pd.Index(np.unique(A.mid.values), name='mid'))
    M['ra_seed'], M['dec_seed'], M['t_seed'] = mra[M.index], mdec[M.index], mt[M.index]
    # --- photometry per band / filter generation
    P = A.assign(iw=1 / A.magerr_psf ** 2, gen=np.where(A.year >= 2015.0, 'new', 'old'))
    if PHOTCAL:
        miss = set(P.exp) - set(photcal_zp().exp)
        if miss: raise RuntimeError(f'photcal: {len(miss)} frames with detections but no zero-point rows (rerun photcal_frames.py): {sorted(miss)[:5]}')
        P = P.merge(photcal_zp(), on=['exp', 'ccd'], how='left', validate='many_to_one')
        P = P[P.zp_ok.fillna(False).astype(bool)].copy(); P['mag_psf'] = P.mag_psf - P.zp
    for (b, gn), s in P.groupby(['band', 'gen']):
        g = s.assign(wm=s.iw * s.mag_psf).groupby('mid')[['iw', 'wm']].sum()
        M.loc[g.index, f'{b}_{gn}'] = g.wm / g.iw; M.loc[g.index, f'{b}_{gn}_err'] = 1 / np.sqrt(g.iw); M.loc[g.index, f'n_{b}_{gn}'] = s.groupby('mid').size()
    s = A[A.band.isin(['r', 'i']) & (A.spreaderr_model > 0)].assign(iw=lambda x: 1 / x.spreaderr_model ** 2)
    g = s.assign(ws=s.iw * s.spread_model).groupby('mid')[['iw', 'ws']].sum()
    M.loc[g.index, 'spread'] = g.ws / g.iw; M.loc[g.index, 'spreaderr'] = 1 / np.sqrt(g.iw)
    gid = A[A.gaia_id > 0].groupby('mid').gaia_id.agg(lambda x: x.mode().iloc[0])
    M['gaia_id'] = np.int64(-1); M.loc[gid.index, 'gaia_id'] = gid.values.astype(np.int64)
    del P, s, g                                           # 11-02 v4: memory only (strip -18 peaked 15 GB); outputs unchanged
    # --- external catalogues (LS at the seed position for the DCR colour; final matches after the PM fit)
    lo_ra, hi_ra, lo_de, hi_de = mra[M.index].min(), mra[M.index].max(), mdec[M.index].min(), mdec[M.index].max()
    LS = load_ext('ls_dr10', lo_ra, hi_ra, lo_de, hi_de); SD = load_ext('sdss_dr17', lo_ra, hi_ra, lo_de, hi_de)
    GA = load_gaia(lo_ra - 0.01, hi_ra + 0.01, lo_de - 0.01, hi_de + 0.01)
    lstree = cKDTree(unit(LS.ra.values, LS.dec.values))
    d0, j0 = lstree.query(unit(M.ra_seed.values, M.dec_seed.values), distance_upper_bound=chord(0.7)); okl = np.isfinite(d0); j0c = np.clip(j0, 0, len(LS) - 1)
    def lscol(b1, b2):
        f1, f2 = LS[f'flux_{b1}'].to_numpy(float)[j0c], LS[f'flux_{b2}'].to_numpy(float)[j0c]
        i1, i2 = LS[f'flux_ivar_{b1}'].to_numpy(float)[j0c], LS[f'flux_ivar_{b2}'].to_numpy(float)[j0c]
        with np.errstate(divide='ignore', invalid='ignore'):
            v = np.where(okl & (f1 > 0) & (f2 > 0), -2.5 * np.log10(f1 / f2), np.nan)
            e = np.where(np.isfinite(v) & (i1 > 0) & (i2 > 0), 1.0857 * np.sqrt(1 / (f1 ** 2 * i1) + 1 / (f2 ** 2 * i2)), np.nan)
        v = np.where(np.isfinite(e), v, np.nan); return v, e
    gz, egz = lscol('g', 'z')
    mref = pd.Series(np.nan, M.index)
    for c_ in ('r_new', 'r_old', 'i_new', 'i_old', 'g_new', 'g_old'):
        if c_ in M: mref = mref.fillna(M[c_])
    mref = mref.to_numpy(float)
    Gm = GA.reindex(M.gaia_id.values); GP = load_gaia_phot(lo_ra - 0.01, hi_ra + 0.01, lo_de - 0.01, hi_de + 0.01).reindex(M.gaia_id.values)
    grp = (Gm.phot_g_mean_mag - Gm.phot_rp_mean_mag).to_numpy(float)
    egrp = np.hypot(1.0857 / GP.phot_g_mean_flux_over_error.to_numpy(float), 1.0857 / GP.phot_rp_mean_flux_over_error.to_numpy(float))
    sdt = cKDTree(unit(SD.ra.values, SD.dec.values)); ds0, js0 = sdt.query(unit(M.ra_seed.values, M.dec_seed.values), distance_upper_bound=chord(1.0))
    oks0 = np.isfinite(ds0); js0 = np.clip(js0, 0, len(SD) - 1)
    sdg, sdr = SD.psfMag_g.to_numpy(float)[js0], SD.psfMag_r.to_numpy(float)[js0]
    sd_gr = np.where(oks0 & (sdg > 0) & (sdg < 30) & (sdr > 0) & (sdr < 30), sdg - sdr, np.nan)
    sd_egr = np.where(np.isfinite(sd_gr), np.hypot(SD.psfMagErr_g.to_numpy(float)[js0], SD.psfMagErr_r.to_numpy(float)[js0]), np.nan)
    def col_of(b):
        v = pd.Series(np.nan, M.index); e = pd.Series(np.nan, M.index)
        for gen in ('new', 'old'):
            if f'{b}_{gen}' in M: v = v.fillna(M[f'{b}_{gen}']); e = e.fillna(M[f'{b}_{gen}_err'])
        return v.to_numpy(float), e.to_numpy(float)
    (cg, ecg), (cr, ecr) = col_of('g'), col_of('r')
    cf_gr = cg - cr; cf_egr = np.hypot(ecg, ecr)
    cal = np.isfinite(gz) & (egz < 0.05)
    rob = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
    maps = {}
    def mapped(name, x, ex):
        ok_ = cal & np.isfinite(x) & np.isfinite(ex)
        if ok_.sum() < 200: maps[name] = None; return np.full(len(x), np.nan), np.full(len(x), np.nan)
        c = np.polyfit(x[ok_], gz[ok_], 2); r = gz[ok_] - np.polyval(c, x[ok_]); k = np.abs(r - np.median(r)) < 5 * rob(r)
        c = np.polyfit(x[ok_][k], gz[ok_][k], 2); r = gz[ok_] - np.polyval(c, x[ok_])
        mm = np.nanmedian(mref[ok_]); fb = ok_.copy(); fb[ok_] = mref[ok_] < mm
        s_b, s_f = rob(r[mref[ok_] < mm]), rob(r[~(mref[ok_] < mm)])
        smap = np.where(mref < mm, s_b, s_f); lo, hi = np.percentile(x[ok_], [1, 99])
        val = np.polyval(c, x); sig = np.sqrt(smap ** 2 + (np.abs(np.polyval(np.polyder(c), x)) * ex) ** 2)
        valid = np.isfinite(x) & np.isfinite(ex) & (x >= lo) & (x <= hi)
        maps[name] = dict(coef=c.tolist(), n=int(ok_.sum()), rms_bright=s_b, rms_faint=s_f)
        return np.where(valid, val, np.nan), np.where(valid, sig, np.nan)
    cands = [(4, gz, egz), (3, *mapped('gaia_grp', grp, egrp)), (2, *mapped('sdss_gr', sd_gr, sd_egr)), (1, *mapped('cfht_gr', cf_gr, cf_egr))]
    best_v = np.full(len(M), np.nan); best_e = np.full(len(M), np.inf); src = np.zeros(len(M), int)
    for k_, v, e in cands:
        better = np.isfinite(v) & np.isfinite(e) & (e < best_e); best_v[better] = v[better]; best_e[better] = e[better]; src[better] = k_
    pt = np.isfinite(gz)
    med, spread = (np.median(gz[pt]), rob(gz[pt])) if pt.sum() > 100 else (C2.C0, 1.0)
    none = src == 0; best_v[none] = med; best_e[none] = spread
    M['dcr_colour'] = best_v; M['dcr_colour_err'] = np.maximum(best_e, 1e-3); M['dcr_colour_src'] = src
    ls_gr_obs = lscol('g', 'r')[0]
    # --- 4. PM fit (r/i detections, DCR-corrected, full 2x2 covariances)
    R = A[A.band.isin(AST_BANDS) & (A.cxx > 0) & (A.cyy > 0)].copy(); del A          # 11-02 v4: A not used below (memory only)
    n_sdss_drop = 0
    SE = load_ext(SDSS_CAL, lo_ra, hi_ra, lo_de, hi_de)
    SE = SE[np.isfinite(SE.cxx) & (SE.cxx > 0)]
    ds, js = cKDTree(unit(mra, mdec)).query(unit(SE.ra_cal.values, SE.dec_cal.values), distance_upper_bound=chord(1.0))
    oks = np.isfinite(ds); js = np.clip(js, 0, len(mra) - 1)
    oks &= ds <= chord(np.minimum(0.35 + 0.03 * np.abs(SE.epoch.values - mt[js]), 1.0))
    oks &= np.isin(js, M.index.values)
    Sd = pd.DataFrame(dict(mid=js[oks], ra=SE.ra_cal.values[oks], dec=SE.dec_cal.values[oks], year=SE.epoch.values[oks],
                           cxx=SE.cxx.values[oks], cyy=SE.cyy.values[oks], cxy=SE.cxy.values[oks], band='sdss_r',
                           exp='sdss_' + SE.run.values[oks].astype(str), **{c_: 0.0 for c_ in DCOLS}))
    dup = Sd.duplicated(['mid', 'exp'], keep=False); n_sdss_drop = int(dup.sum()); Sd = Sd[~dup]
    R = pd.concat([R[['mid', 'ra', 'dec', 'year', 'cxx', 'cyy', 'cxy', 'band', 'exp', 'night', 'snr_win'] + DCOLS], Sd], ignore_index=True)
    # v3: the per-star-night shared term tau^2 is part of each CFHT detection's floor (it varies star to star within a frame), so the
    # detection's own variance is unchanged and only the same-night off-diagonal is added: D_i = C_i - tau^2 I, Sigma_night = D + tau^2 11^T
    # nested (11-02, cfht_err_pairs.py): season (round(year)) term tau2s and night term tau2, both inside the floor: D = C - tau2 - tau2s
    cfr = R.night.notna().values; sn_ = R.snr_win.fillna(1).values
    for ax, cc in (('x', 'cxx'), ('y', 'cyy')):
        tn = np.where(cfr, rho_n_of_snr(sn_, ax) * R[cc].values, 0.0); ts = np.where(cfr, rho_s_of_snr(sn_, ax) * R[cc].values, 0.0)   # rho x V
        f = np.minimum(1.0, 0.75 * R[cc].values / np.maximum(tn + ts, 1e-12))     # shared part capped at 75 % of the detection variance
        R[f't2{ax}'], R[f't2s{ax}'] = tn * f, ts * f; R[cc] = R[cc].values - (tn + ts) * f
    R['season'] = np.where(cfr, np.floor(R.year.values + 0.5), np.nan)
    n_ps1_drop = n_ps1 = 0
    if PS1_EP:   # 10-29: PS1 DR2 detections recalibrated to Gaia DR3 (calib_ps1.py; per-exposure colour terms -> no k(c) here); one image = one exposure
        fs_ = [f for f in glob.glob(str(G / PS1_CAL / 'tile_*.parquet'))
               if lo_ra - 0.5 <= float(Path(f).stem.split('_')[1]) <= hi_ra and lo_de - 0.5 <= float(Path(f).stem.split('_')[2]) <= hi_de]
        PE = pd.concat([pd.read_parquet(f, columns=['frameID', 'filt', 'epoch', 'm', 'ra_cal', 'dec_cal', 'cxx', 'cyy', 'cxy', 'point']) for f in fs_], ignore_index=True) if fs_ else None
        if PE is not None:
            PE = PE[PE.filt.isin(list(PS1_FILT)) & PE.point & np.isfinite(PE.cxx) & (PE.cxx > 0)]   # error model validated on point sources only
            dp, jp = cKDTree(unit(mra, mdec)).query(unit(PE.ra_cal.values, PE.dec_cal.values), distance_upper_bound=chord(1.0))
            okp = np.isfinite(dp); jp = np.clip(jp, 0, len(mra) - 1)
            okp &= dp <= chord(np.minimum(0.35 + 0.03 * np.abs(PE.epoch.values - mt[jp]), 1.0)); okp &= np.isin(jp, M.index.values)
            Pd = pd.DataFrame(dict(mid=jp[okp], ra=PE.ra_cal.values[okp], dec=PE.dec_cal.values[okp], year=PE.epoch.values[okp],
                                   cxx=PE.cxx.values[okp], cyy=PE.cyy.values[okp], cxy=PE.cxy.values[okp], band='ps1_' + PE.filt.values[okp],
                                   exp='ps1_' + PE.frameID.values[okp].astype(str), m=PE.m.values[okp], **{c_: 0.0 for c_ in DCOLS}))
            dup = Pd.duplicated(['mid', 'exp'], keep=False); n_ps1_drop = int(dup.sum()); Pd = Pd[~dup]
            Pd, n_ps1 = ps1_season_points(Pd)                       # season normal points + per-object offset loading (ps1a)
            R = pd.concat([R, Pd], ignore_index=True); del PE, Pd    # 11-02 v4: memory only
    if PS1_EP:
        R['ps1a'] = R.ps1a.fillna(0.0) if 'ps1a' in R else 0.0
        rho_obj = (_PS1M or json.load(open(G / PS1_SEASON)))['rho_obj']
    m = R.mid.values; cosd = np.cos(np.radians(mdec[m]))
    cx, cy, jx, jy = dcr_rows(M.dcr_colour.reindex(m).to_numpy(float), R)
    R['dx'] = (R.ra.values - mra[m]) * cosd * MAS + cx; R['dy'] = (R.dec.values - mdec[m]) * MAS + cy; R['jx'], R['jy'] = jx, jy
    det = R.cxx.values * R.cyy.values - R.cxy.values ** 2
    R['wxx'], R['wyy'], R['wxy'] = R.cyy.values / det, R.cxx.values / det, -R.cxy.values / det
    sigc_all = M.dcr_colour_err
    keep = np.ones(len(R), bool)
    for it in range(2):
        S = AX = AY = N = b = Gm = Km = HA = HU = Hy = IWK = Wsm = HAs = HUs = Hys = None   # 11-02 v4: free the previous iteration first (memory only)
        S = R[keep]; idx, inv = np.unique(S.mid.values, return_inverse=True)
        sw = np.bincount(inv, (S.wxx + S.wyy).values); tref = np.bincount(inv, ((S.wxx + S.wyy) * S.year).values) / sw
        tau = S.year.values - tref[inv]
        acc = lambda v: np.bincount(inv, v, minlength=len(idx))
        wxx, wyy, wxy, dx, dy = S.wxx.values, S.wyy.values, S.wxy.values, S.dx.values, S.dy.values
        # parameters (x0, y0, mu_x, mu_y, dc): design rows a_x = [1, 0, tau, 0, jx], a_y = [0, 1, 0, tau, jy]; prior dc ~ N(0, sigma_c^2)
        # PS1 arm (10-29): + (bx, by) = the per-object PS1 offset, design a_x[5] = a_y[6] = ps1a on PS1 season points, prior N(0, rho_obj)
        one, zer = np.ones(len(S)), np.zeros(len(S)); NP = 7 if PS1_EP else 5
        AX = np.stack([one, zer, tau, zer, S.jx.values] + ([S.ps1a.values, zer] if PS1_EP else []), 1)
        AY = np.stack([zer, one, zer, tau, S.jy.values] + ([zer, S.ps1a.values] if PS1_EP else []), 1)
        N = np.zeros((len(idx), NP, NP)); b = np.zeros((len(idx), NP))
        for p_ in range(NP):
            b[:, p_] = acc(AX[:, p_] * (wxx * dx + wxy * dy) + AY[:, p_] * (wxy * dx + wyy * dy))
            for q_ in range(p_, NP):
                v = acc(AX[:, p_] * (wxx * AX[:, q_] + wxy * AY[:, q_]) + AY[:, p_] * (wxy * AX[:, q_] + wyy * AY[:, q_])); N[:, p_, q_] = v; N[:, q_, p_] = v
        cfm = S.night.notna().values
        if cfm.any():                                      # v3: exact GLS with Sigma_group = D + T 1 1^T, T = diag(tau2), per (source, night)
            key = inv[cfm].astype(np.int64) * 1000000 + S.night.values[cfm].astype(np.int64); gk, gi = np.unique(key, return_inverse=True)
            gs = (gk // 1000000).astype(int); ng = len(gk); bc = lambda v: np.bincount(gi, v, minlength=ng)
            wx_, wy_, wq_ = wxx[cfm], wyy[cfm], wxy[cfm]; ax_, ay_ = AX[cfm], AY[cfm]; dx_, dy_ = dx[cfm], dy[cfm]
            Gm = np.stack([np.stack([bc(wx_ * ax_[:, p_] + wq_ * ay_[:, p_]) for p_ in range(NP)], -1),
                           np.stack([bc(wq_ * ax_[:, p_] + wy_ * ay_[:, p_]) for p_ in range(NP)], -1)], 1)          # (ng, 2, NP)
            ys = np.stack([bc(wx_ * dx_ + wq_ * dy_), bc(wq_ * dx_ + wy_ * dy_)], -1)                                 # (ng, 2)
            t2x = pd.Series(S.t2x.values[cfm]).groupby(gi).mean().values; t2y = pd.Series(S.t2y.values[cfm]).groupby(gi).mean().values
            Km = np.zeros((ng, 2, 2)); Km[:, 0, 0] = 1 / np.maximum(t2x, 1e-9) + bc(wx_); Km[:, 1, 1] = 1 / np.maximum(t2y, 1e-9) + bc(wy_); Km[:, 0, 1] = Km[:, 1, 0] = bc(wq_)
            Km = np.linalg.inv(Km)
            np.subtract.at(N, gs, np.einsum('gap,gab,gbq->gpq', Gm, Km, Gm)); np.subtract.at(b, gs, np.einsum('gap,gab,gb->gp', Gm, Km, ys))
            # season level: Sigma_season = blockdiag(Sigma_night) + Ts 1 1^T; per night U^T S^-1 A = (I - Ws K) G, U^T S^-1 U = Ws - Ws K Ws
            Wsm = np.zeros((ng, 2, 2)); Wsm[:, 0, 0] = bc(wx_); Wsm[:, 1, 1] = bc(wy_); Wsm[:, 0, 1] = Wsm[:, 1, 0] = bc(wq_)
            IWK = np.eye(2)[None] - np.einsum('gab,gbc->gac', Wsm, Km)
            HA = np.einsum('gab,gbp->gap', IWK, Gm); HU = np.einsum('gab,gbc->gac', IWK, Wsm); Hy = np.einsum('gab,gb->ga', IWK, ys)
            sea_g = pd.Series(S.season.values[cfm]).groupby(gi).first().values.astype(np.int64)
            sk, si = np.unique(gs.astype(np.int64) * 10000 + sea_g, return_inverse=True); ss = (sk // 10000).astype(int); nsg = len(sk)
            HAs = np.zeros((nsg, 2, NP)); HUs = np.zeros((nsg, 2, 2)); Hys = np.zeros((nsg, 2))
            np.add.at(HAs, si, HA); np.add.at(HUs, si, HU); np.add.at(Hys, si, Hy)
            t2sx = pd.Series(S.t2sx.values[cfm]).groupby(gi).mean().groupby(si).mean().values; t2sy = pd.Series(S.t2sy.values[cfm]).groupby(gi).mean().groupby(si).mean().values
            Ks = HUs.copy(); Ks[:, 0, 0] += 1 / np.maximum(t2sx, 1e-9); Ks[:, 1, 1] += 1 / np.maximum(t2sy, 1e-9); Ks = np.linalg.inv(Ks)
            np.subtract.at(N, ss, np.einsum('gap,gab,gbq->gpq', HAs, Ks, HAs)); np.subtract.at(b, ss, np.einsum('gap,gab,gb->gp', HAs, Ks, Hys))
        sigc = sigc_all.reindex(idx).to_numpy(float); N[:, 4, 4] += 1.0 / sigc ** 2
        if PS1_EP: N[:, 5, 5] += 1.0 / rho_obj; N[:, 6, 6] += 1.0 / rho_obj
        ymin = pd.Series(S.year.values).groupby(inv).min().values; ymax = pd.Series(S.year.values).groupby(inv).max().values
        span = ymax - ymin; ndet = acc(np.ones(len(S)))
        good = span >= 0.5
        Ninv = np.full_like(N, np.nan); sol = np.full_like(b, np.nan)
        Ninv[good] = np.linalg.inv(N[good]); sol[good] = np.einsum('nij,nj->ni', Ninv[good], b[good])
        if (~good).any():                                  # position + colour only for short spans
            sub = [0, 1, 4] + ([5, 6] if PS1_EP else []); N3 = N[~good][:, sub][:, :, sub]; b3 = b[~good][:, sub]; s3 = np.linalg.solve(N3, b3[..., None])[..., 0]
            sol[np.where(~good)[0][:, None], np.array(sub)[None, :]] = s3; sol[~good, 2:4] = 0
            N3i = np.linalg.inv(N3); Ninv[np.ix_(np.where(~good)[0], sub, sub)] = N3i
        rx = dx - sol[inv, 0] - sol[inv, 2] * tau - sol[inv, 4] * S.jx.values; ry = dy - sol[inv, 1] - sol[inv, 3] * tau - sol[inv, 4] * S.jy.values
        if PS1_EP: rx = rx - sol[inv, 5] * S.ps1a.values; ry = ry - sol[inv, 6] * S.ps1a.values
        chi = wxx * rx ** 2 + 2 * wxy * rx * ry + wyy * ry ** 2
        if it == 0:
            clip = (chi > 28.7) & (ndet[inv] >= 3) & good[inv]
            if not clip.any(): break
            keep[np.where(keep)[0][clip]] = False
    chi2 = acc(chi); nseason = pd.Series(np.round(S.year.values, 0)).groupby(inv).nunique().values
    ext = S.band.str.startswith(('sdss', 'ps1')).values; cf = ~ext; n_g = acc((S.band == 'g').values.astype(float)).astype(int)
    ycf = pd.Series(S.year.values[cf]).groupby(inv[cf])
    span_cf = (ycf.max() - ycf.min()).reindex(range(len(idx))).values
    ns_cf = pd.Series(np.round(S.year.values[cf], 0)).groupby(inv[cf]).nunique().reindex(range(len(idx))).fillna(0).astype(int).values
    nd_sd = acc(S.band.str.startswith('sdss').values.astype(float)).astype(int); nd_ps1 = acc(S.band.str.startswith('ps1').values.astype(float)).astype(int)
    # 10-29 provenance (output only; user: release catalogue says which telescopes / MegaCam eras each PM comes from).  Eras as in
    # the seeding order: early < 2014, mid 2014-2017.5, CFIS >= 2017.5; pm_src bit 1 early, 2 mid, 4 CFIS, 8 SDSS, 16 PS1 (GD1_PS1_EPOCH arm)
    yr = S.year.values; cnt = lambda m_: acc(m_.astype(float)).astype(int)
    nd_early, nd_mid, nd_cfis = cnt(cf & (yr < 2014)), cnt(cf & (yr >= 2014) & (yr < 2017.5)), cnt(cf & (yr >= 2017.5))
    prov = dict(n_det_early=nd_early, n_det_mid=nd_mid, n_det_cfis=nd_cfis, n_det_r=cnt((S.band == 'r').values), n_det_i=cnt((S.band == 'i').values),
                epoch_first=ymin, epoch_last=ymax,
                n_det_ps1=nd_ps1, pm_src=(nd_early > 0) * 1 + (nd_mid > 0) * 2 + (nd_cfis > 0) * 4 + (nd_sd > 0) * 8 + (nd_ps1 > 0) * 16,
                cov_x0x0=Ninv[:, 0, 0], cov_y0y0=Ninv[:, 1, 1], cov_x0y0=Ninv[:, 0, 1], cov_x0mux=Ninv[:, 0, 2], cov_x0muy=Ninv[:, 0, 3],
                cov_y0mux=Ninv[:, 1, 2], cov_y0muy=Ninv[:, 1, 3])
    Pm = pd.DataFrame(dict(x0=sol[:, 0], y0=sol[:, 1], pmra=sol[:, 2], pmdec=sol[:, 3], t_ref=tref,
                           pm_cxx=Ninv[:, 2, 2], pm_cyy=Ninv[:, 3, 3], pm_cxy=Ninv[:, 2, 3], pos_cxx=np.where(good, Ninv[:, 0, 0], np.nan),
                           n_det_ri=ndet.astype(int), n_season=nseason, span=span, chi2=chi2, dof=2 * ndet - np.where(good, 4, 2),
                           n_clipped=pd.Series(R.mid.values[~keep]).value_counts().reindex(idx).fillna(0).astype(int).values,
                           n_det_sdss=nd_sd, span_cfht=span_cf, n_season_cfht=ns_cf, n_det_g_astrom=n_g,
                           dcr_dc=sol[:, 4], dcr_dc_err=np.sqrt(Ninv[:, 4, 4]), **prov), index=idx)
    Pm.loc[~good, ['pmra', 'pmdec', 'pm_cxx', 'pm_cyy', 'pm_cxy']] = np.nan
    M = M.join(Pm)
    del R, S, Pm, AX, AY, N, b, Ninv, sol, Gm, Km, HA, HU, Hy, IWK, Wsm, HAs, HUs, Hys, SE, Sd   # 11-02 v4: memory only (not used below)
    cosm = np.cos(np.radians(M.dec_seed.values))
    M['ra'] = M.ra_seed + M.x0.fillna(0) / MAS / cosm; M['dec'] = M.dec_seed + M.y0.fillna(0) / MAS
    M['t_ref'] = M.t_ref.fillna(M.t_seed)
    usepm = np.isfinite(M.pmra) & (np.sqrt(M.pm_cxx) < 5) & (np.sqrt(M.pm_cyy) < 5)
    def at(t):
        dt = t - M.t_ref.values; pa = np.where(usepm, M.pmra, 0); pd_ = np.where(usepm, M.pmdec, 0)
        return M.ra.values + pa * dt / MAS / cosm, M.dec.values + pd_ * dt / MAS
    # --- 5. external photometry at propagated positions
    d1, j1 = lstree.query(unit(*at(T_LS)), distance_upper_bound=chord(0.7)); ok = np.isfinite(d1); j1 = np.clip(j1, 0, len(LS) - 1)
    M['ls_sep'] = np.where(ok, np.degrees(d1) * 3600, np.nan)
    for b_ in 'grizw':
        for b in ([b_] if b_ != 'w' else ['w1', 'w2']):
            f = LS[f'flux_{b}'].to_numpy(float)[j1]; iv = LS[f'flux_ivar_{b}'].to_numpy(float)[j1]
            tr = LS[f'mw_transmission_{b}'].to_numpy(float)[j1] if f'mw_transmission_{b}' in LS else np.ones(len(j1))
            with np.errstate(divide='ignore', invalid='ignore'):
                M[f'ls_{b}0'] = np.where(ok & (f > 0), 22.5 - 2.5 * np.log10(f / tr), np.nan)
                M[f'ls_{b}_err'] = np.where(ok & (f > 0) & (iv > 0), 1.0857 / (f * np.sqrt(iv)), np.nan)
                M[f'ls_{b}_snr'] = np.where(ok, f * np.sqrt(np.clip(iv, 0, None)), np.nan)
    for c in ('type', 'release', 'maskbits', 'fracflux_r', 'shape_r', 'ebv'):
        v = LS[c].to_numpy()[j1]; M[f'ls_{c}'] = np.where(ok, v, None if v.dtype == object else np.nan)
    M['ls_type'] = M.ls_type.fillna('').astype(str)
    sdtree = cKDTree(unit(SD.ra.values, SD.dec.values))
    d2, j2 = sdtree.query(unit(*at(T_SDSS)), distance_upper_bound=chord(1.0)); ok = np.isfinite(d2); j2 = np.clip(j2, 0, len(SD) - 1)
    for b in 'ugriz':
        M[f'sd_{b}0'] = np.where(ok, SD[f'psfMag_{b}'].to_numpy(float)[j2] - SD[f'extinction_{b}'].to_numpy(float)[j2], np.nan)
        M[f'sd_{b}_err'] = np.where(ok, SD[f'psfMagErr_{b}'].to_numpy(float)[j2], np.nan)
    M['sd_type'] = np.where(ok, SD.type.to_numpy()[j2], -1); M['sd_clean'] = np.where(ok, SD.clean.to_numpy()[j2], -1)
    # 11-02 PS1 DR2 mean PSF photometry (OBSERVED; the selection dereddens): nearest PS1 object within 1.0" of the position at T_PS1;
    # -999 / non-positive errors -> NaN; ps_nDetections, ps_qualityFlag, ps_objInfoFlag, ps_psf_kron_r (point-source test) carried
    PO, ps_gap = load_ps1_obj(lo_ra - 0.01, hi_ra + 0.01, lo_de - 0.01, hi_de + 0.01)
    if PO is not None and len(PO):
        d3, j3 = cKDTree(unit(PO.raMean.values, PO.decMean.values)).query(unit(*at(T_PS1)), distance_upper_bound=chord(1.0)); ok = np.isfinite(d3); j3 = np.clip(j3, 0, len(PO) - 1)
        M['ps_sep'] = np.where(ok, np.degrees(d3) * 3600, np.nan)
        for b in 'grizy':
            m_, e_ = PO[f'{b}MeanPSFMag'].to_numpy(float)[j3], PO[f'{b}MeanPSFMagErr'].to_numpy(float)[j3]; good = ok & (m_ > 0) & (e_ > 0)
            M[f'ps_{b}'] = np.where(good, m_, np.nan); M[f'ps_{b}_err'] = np.where(good, e_, np.nan)
        for c in ('nDetections', 'qualityFlag', 'objInfoFlag'): M[f'ps_{c}'] = np.where(ok, PO[c].to_numpy().astype(np.int64)[j3], -1)   # PS1 flags are unsigned
        pk = PO.rMeanPSFMag.to_numpy(float)[j3] - PO.rMeanKronMag.to_numpy(float)[j3]
        M['ps_psf_kron_r'] = np.where(ok & (PO.rMeanPSFMag.to_numpy(float)[j3] > 0) & (PO.rMeanKronMag.to_numpy(float)[j3] > 0), pk, np.nan)
    else:
        for c in ['ps_sep'] + [f'ps_{b}{x}' for b in 'grizy' for x in ('', '_err')] + ['ps_psf_kron_r']: M[c] = np.nan
        for c in ('nDetections', 'qualityFlag', 'objInfoFlag'): M[f'ps_{c}'] = -1
    M['ps_tile_gap'] = len(ps_gap) > 0
    gcols = ['ra', 'dec', 'parallax', 'parallax_error', 'pmra', 'pmra_error', 'pmdec', 'pmdec_error', 'pmra_pmdec_corr', 'phot_g_mean_mag',
             'phot_bp_mean_mag', 'phot_rp_mean_mag', 'bp_rp', 'ruwe', 'astrometric_params_solved', 'astrometric_excess_noise_sig']
    Gm = GA.reindex(M.gaia_id.values)[gcols]; Gm.columns = ['gaia_' + c for c in gcols]; Gm.index = M.index
    M = M.join(Gm); M['gaia_fit_half'] = (M.gaia_id > 0) & fit_half(np.where(M.gaia_id > 0, M.gaia_id, 0))
    M['phi1'], M['phi2'] = to_gd1(M.ra.values, M.dec.values); M['ebv_sfd'] = ebv_sfd(M.ra.values, M.dec.values)
    M = M.drop(columns=['x0', 'y0'])
    M.reset_index().assign(strip=p1).to_parquet(out, index=False)
    print(f'{time.strftime("%F %T")} strip {p1:+d}: {len(F)} frames, {n_det0} det, {len(bad)} ambiguous dropped, {len(M)} sources, '
          f'{np.isfinite(M.pmra).sum()} with PM (span >= 0.5 yr; {int((M.n_det_sdss > 0).sum())} with SDSS epochs; DCR colour src 4/3/2/1/0 = {np.bincount(M.dcr_colour_src, minlength=5)[::-1].tolist()}, maps {json.dumps({k: (None if v is None else round(v['rms_faint'], 3)) for k, v in maps.items()})}, {n_sdss_drop} SDSS same-run duplicates dropped; PS1 {n_ps1} det, {n_ps1_drop} same-exposure duplicates dropped), LS {np.isfinite(M.ls_sep).sum()}, SDSS {(M.sd_type >= 0).sum()}, '
          f'Gaia {(M.gaia_id > 0).sum()}; '
          f'{time.time() - t0:.0f}s', flush=True)

if __name__ == '__main__':
    if sys.argv[1] == 'concat':
        fs = sorted(glob.glob(str(OUT / f'{SDIR}/strip_*.parquet')))
        D = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
        D.to_parquet(OUT / ('master_v3g.parquet' if G_ASTROM else 'master_v4.parquet' if CALIB == 'v4' else 'master_v3.parquet'), index=False); print('master', len(D), 'from', len(fs), 'strips')
    else:
        for p in sys.argv[1:]: strip(int(p))
