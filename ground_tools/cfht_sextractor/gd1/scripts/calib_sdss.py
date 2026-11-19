"""SDSS DR17 single-epoch astrometry recalibrated to Gaia DR3 (10-27), so SDSS (2003-2008) can enter the CFHT PM fit as an
independent first epoch.  Input: external/sdss_dr17_astrom/ (fetch_sdss_dr17_astrom.py: PhotoObj mode 1+2 = every drift-scan
detection, r-band epoch mjd_r).  Positions used: r-band canonical centroids only (offsetRa_r = offsetDec_r = 0) with no
r-band centroid problem flag (BAD below).

Calibrators: SDSS type 6, 15 < psfMag_r < 20.5, matched to Gaia DR3 5p/6p (RUWE < 1.4, excess-noise sig < 2) propagated to
the field's mjd_r with the full Gaia position/PM covariance.  Only the fit_half (70 %) Gaia stars of calib_frame.py calibrate
(the same hash the CFHT frames use), so the remaining 30 % are held out of BOTH the CFHT and the SDSS calibration and can
validate SDSS+CFHT PMs against Gaia.  Within the 70 %, a second hash splits two folds for model selection (cross-fitted:
fit on one fold, score the other).

Residual model per SDSS field (run, camcol, field; u = (colc_r - 1024) / 1024, v = (rowc_r - 744.5) / 744.5):
  M0 none | M1 offset | M2 linear in (u, v) | M2c M2 + per-run colour slope | M2cf M2 + per-field colour slope |
  M3c quadratic + per-run colour slope | M4c cubic + per-run colour slope | M3q M3c + per-run (g-r)^2 |
  M3ri M3c + per-run r-i slope (10-27: red-end residual +2.4 mas at BP-RP > 2.5 after M3c; g-r saturates for M dwarfs).  Colour = SDSS (g - r) clipped to [-0.5, 2.5] minus 0.6 (DCR).
Weights 1 / (sig_c^2 + sig_gaia(t)^2 + s0^2); one 5-sigma clip of the training stars.  Error model of a calibrated position:
  var = (a sig_c)^2 + f^2 + var_pred, sig_c = r-band centroid error (rowcErr_r, colcErr_r x 0.396"), var_pred = the field
  fit's prediction variance (shared by the stars of one field).  (a, f) by maximum likelihood on the cross-fitted calibrator
  residuals (r < 20.5; Gaia propagated variance known) plus repeat detections in two runs < 1 yr apart from object-hash half 0
  (reaches r = 23); validated on the 30 % held-out Gaia stars and the repeat pairs of half 1.
Stages:  cv     -> calib_sdss/cv_scores.csv, cv_magbins.csv, fig_cv.png
         apply <model> <s0>  -> refit on all fit_half calibrators, external/sdss_dr17_astrom_cal/tile_*.parquet (every usable
                           detection: ra_cal, dec_cal, epoch, cxx/cyy/cxy in mas^2, field quality), calib_sdss/
                           validation (30 % held-out Gaia stars: pulls by magnitude), fig_validation.png
Set SDSS_DEV=1 to run on an incomplete fetch (development only; production needs every tile and no failed_tiles.csv).
11-02 late (v4; user HARD RULE: full 5D propagation always): the Gaia calibrators are propagated to the field's mjd_r with gaia5d
(position + PM + L21-corrected parallax from the Earth's barycentric position at mjd_r; full 5x5 covariance) -- GD1_GAIA_PROP=5d,
the default; GD1_GAIA_PROP=pm_legacy reproduces the PM-only pre-v4 calibration bit for bit (regression only).  Output dirs:
GD1_SDSS_Q (default calib_sdss) and GD1_SDSS_CAL_OUT (default external/sdss_dr17_astrom_cal); a 5D run must name non-legacy
dirs (the PM-only v3 products are never overwritten: hard error)."""
import sys, os, glob, time, numpy as np, pandas as pd
from pathlib import Path
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).parent))
from calib_frame import fit_half
import gaia5d
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; IN = G / 'external/sdss_dr17_astrom'
LEGACY_OUTC, LEGACY_Q = G / 'external/sdss_dr17_astrom_cal', G / 'calib_sdss'                  # PM-only products (v2p / v3 / v3ps1)
OUTC = Path(os.environ.get('GD1_SDSS_CAL_OUT', LEGACY_OUTC)); Q = Path(os.environ.get('GD1_SDSS_Q', LEGACY_Q)); Q.mkdir(exist_ok=True)
MAS = 3.6e6; PIX = 396.0; S0 = 25.0
DEV = os.environ.get('SDSS_DEV') == '1'
BITS = dict(EDGE=2, PEAKCENTER=5, SATURATED=18, NOTCHECKED=19, BADSKY=22, BAD_COUNTS_ERROR=40, SATUR_CENTER=43,
            INTERP_CENTER=44, DEBLEND_NOPEAK=46, CENTER_OFF_AIMAGE=49, MAYBE_CR=56, NOTCHECKED_CENTER=58)
BAD = np.uint64(sum(1 << b for b in BITS.values()))
COLS = ['objID', 'fieldID', 'run', 'camcol', 'field', 'mode', 'type', 'flags_r', 'ra', 'dec', 'rowc_r', 'colc_r', 'rowcErr_r',
        'colcErr_r', 'offsetRa_r', 'offsetDec_r', 'psfMag_g', 'psfMag_r', 'psfMag_i', 'psfMagErr_r', 'mjd_r', 'airmass_r', 'psfWidth_r']
MAGB = [15, 17, 18, 19, 19.5, 20, 20.5]

def tiles():
    fs = sorted(glob.glob(str(IN / 'tile_*.parquet')))
    n_exp = len(pd.read_csv(G / 'external/ls_dr10/tiles.csv'))
    if not DEV and (len(fs) != n_exp or (IN / 'failed_tiles.csv').exists()):
        raise RuntimeError(f'SDSS astrometry fetch incomplete: {len(fs)}/{n_exp} tiles (set SDSS_DEV=1 for development only)')
    return fs

def usable(d):
    """r-band canonical centroid without a centroid-problem flag."""
    return ((d.offsetRa_r == 0) & (d.offsetDec_r == 0) & ((d.flags_r.values.astype(np.uint64) & BAD) == 0)
            & (d.rowcErr_r > 0) & (d.colcErr_r > 0) & (d.rowcErr_r < 1) & (d.colcErr_r < 1)).values

def prep(d):
    d = d.copy()
    d['epoch'] = 2000.0 + (d.mjd_r - 51544.5) / 365.25
    d['sig_c'] = PIX * np.sqrt(0.5 * (d.rowcErr_r ** 2 + d.colcErr_r ** 2))
    d['u'] = (d.colc_r - 1024.0) / 1024.0; d['v'] = (d.rowc_r - 744.5) / 744.5
    gr = (d.psfMag_g - d.psfMag_r).where((d.psfMag_g > 0) & (d.psfMag_g < 30)); d['col'] = gr.clip(-0.5, 2.5).fillna(0.6) - 0.6
    ri = (d.psfMag_r - d.psfMag_i).where((d.psfMag_i > 0) & (d.psfMag_i < 30)); d['col2'] = ri.clip(-0.5, 2.5).fillna(0.2) - 0.2
    return d

def unit(ra, dec):
    a, b = np.radians(ra), np.radians(dec); return np.c_[np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)]
chord = lambda arcsec: 2 * np.sin(np.radians(arcsec / 3600) / 2)

def load_gaia(ra_lo, ra_hi, de_lo, de_hi):
    parts, names = [], []
    for ra in range(int(np.floor(ra_lo)), int(np.floor(ra_hi)) + 1):
        for de in range(int(np.floor(de_lo)), int(np.floor(de_hi)) + 1):
            f = G / f'gaia_tiles/tile_{ra % 360:03d}_{de:+03d}.parquet'
            if f.exists(): parts.append(pd.read_parquet(f)); names.append(f.name)
    g = pd.concat(parts, ignore_index=True).drop_duplicates('source_id')
    ok = (g.astrometric_params_solved.isin([31, 95]) & (g.ruwe < 1.4) & (g.astrometric_excess_noise_sig < 2) & np.isfinite(g.pmra))
    g = g[ok].reset_index(drop=True)
    if gaia5d.mode() == '5d': g['zp_l21'] = gaia5d.load_zp(g.source_id.values, names)     # v4: L21 zero point (hard error if missing)
    return g

def calibrators(fs):
    parts = []
    for f in fs:
        d = pd.read_parquet(f, columns=COLS)
        d = d[(d.type == 6) & (d.psfMag_r > 15) & (d.psfMag_r < 20.5)]; d = d[usable(d)]
        parts.append(d)
    S = prep(pd.concat(parts, ignore_index=True))
    Ga = load_gaia(S.ra.min() - 0.01, S.ra.max() + 0.01, S.dec.min() - 0.01, S.dec.max() + 0.01)
    dist, j = cKDTree(unit(Ga.ra.values, Ga.dec.values)).query(unit(S.ra.values, S.dec.values), distance_upper_bound=chord(1.5))
    ok = np.isfinite(dist); S = S[ok].reset_index(drop=True); g = Ga.iloc[j[ok]].reset_index(drop=True)
    rag, deg, S['gxx'], S['gyy'], S['gxy'] = gaia5d.predict_matched(g, S.mjd_r.values)   # v4: 5D (GD1_GAIA_PROP=pm_legacy: the pre-v4 lines)
    S['dx'] = (S.ra.values - rag) * np.cos(np.radians(S.dec.values)) * MAS; S['dy'] = (S.dec.values - deg) * MAS
    S['source_id'] = g.source_id.values; S['G'] = g.phot_g_mean_mag.values; S['bp_rp'] = g.bp_rp.values
    # gross mismatches: |residual - field median| > 0.5"
    med = S.groupby('fieldID')[['dx', 'dy']].transform('median')
    S = S[np.hypot(S.dx - med.dx, S.dy - med.dy) < 500].reset_index(drop=True)
    S['fit'] = fit_half(S.source_id.values)
    with np.errstate(over='ignore'):
        h = (S.source_id.values.astype(np.uint64) * np.uint64(0xD6E8FEB86659FD93)) >> np.uint64(63)
    S['fold'] = h.astype(int)
    return S

def design(u, v, kind):
    one = np.ones_like(u)
    if kind == 'M1': return one[:, None]
    if kind.startswith('M2'): return np.c_[one, u, v]
    if kind.startswith('M3'): return np.c_[one, u, v, u * u, u * v, v * v]
    if kind.startswith('M4'): return np.c_[one, u, v, u * u, u * v, v * v, u ** 3, u * u * v, u * v * v, v ** 3]
    raise ValueError(kind)

RUNCOL = ('M2c', 'M3c', 'M4c', 'M3q', 'M3ri')

def cbasis(D, kind):
    """Run colour basis: linear g-r (c models), + (g-r)^2 (M3q), + r-i (M3ri; g-r saturates for M dwarfs)."""
    c = D.col.values
    if kind == 'M3q': return np.c_[c, c * c]
    if kind == 'M3ri': return np.c_[c, D.col2.values]
    return c[:, None]

def fit_model(T, kind, s0=S0, n_iter=4):
    """Per-field polynomial (+ colour slope per run, or per field for M2cf), weighted by 1 / (sig_c^2 + gaia^2 + s0^2) in mas^-2,
    so each field's parameter covariance C = (A^T W A)^-1 is in mas^2.  Coordinate descent between the field polynomials and
    the run colour slopes; one 5-sigma clip after the second iteration."""
    if kind == 'M0': return dict(kind='M0', P={}, runk={}, s0=s0)
    w = 1.0 / (T.sig_c.values ** 2 + 0.5 * (T.gxx.values + T.gyy.values) + s0 ** 2)
    col = T.col.values; keep = np.ones(len(T), bool); runcol = kind in RUNCOL
    base = 'M2' if kind == 'M2cf' else ('M3' if kind in ('M3q', 'M3ri') else kind)
    CB = cbasis(T, kind) if runcol else np.zeros((len(T), 1))
    gidx = T.groupby('fieldID').indices; ridx = T.groupby('run').indices; run = T.run.values
    kx = np.zeros(len(T)); ky = np.zeros(len(T)); runk = {}     # kx, ky = the run colour CORRECTION per star (mas)
    for it in range(n_iter):
        rx = T.dx.values - kx; ry = T.dy.values - ky
        P = {}; px = np.full(len(T), np.nan); py = np.full(len(T), np.nan)
        for fid, ii in gidx.items():
            A = design(T.u.values[ii], T.v.values[ii], base)
            if kind == 'M2cf': A = np.c_[A, col[ii]]
            k = keep[ii]
            if k.sum() < A.shape[1] + 3: continue
            Aw = A[k] * w[ii][k][:, None]; N = A[k].T @ Aw
            try: C = np.linalg.inv(N)
            except np.linalg.LinAlgError: continue
            bx = C @ (Aw.T @ rx[ii][k]); by = C @ (Aw.T @ ry[ii][k]); P[fid] = (bx, by, C)
            px[ii] = A @ bx; py[ii] = A @ by
        if runcol:
            ex = T.dx.values - px; ey = T.dy.values - py; ok = keep & np.isfinite(ex)
            for r_, ii in ridx.items():
                ii = ii[ok[ii]]; B = CB[ii]; N = (B * w[ii][:, None]).T @ B
                if len(ii) > 10 * B.shape[1] and np.linalg.cond(N) < 1e10:
                    runk[r_] = (np.linalg.solve(N, (B * w[ii][:, None]).T @ ex[ii]), np.linalg.solve(N, (B * w[ii][:, None]).T @ ey[ii]))
            zero = np.zeros(CB.shape[1])
            kx = np.einsum('ij,ij->i', CB, np.array([runk.get(r_, (zero, zero))[0] for r_ in run]))
            ky = np.einsum('ij,ij->i', CB, np.array([runk.get(r_, (zero, zero))[1] for r_ in run]))
        if it == 1:
            zx = (T.dx.values - px - kx) * np.sqrt(w); zy = (T.dy.values - py - ky) * np.sqrt(w)
            keep &= ~(np.isfinite(zx) & (zx ** 2 + zy ** 2 > 28.7))
    return dict(kind=kind, P=P, runk=runk, s0=s0, n_clip=int((~keep).sum()))

def predict(M, D):
    """Predicted (dx, dy) and the prediction variance (mas^2; same for both axes: one weight per star) for rows of D;
    NaN where the field (or, for a run-colour model, the run) has no fit."""
    kind = M['kind']; n = len(D)
    if kind == 'M0': return np.zeros(n), np.zeros(n), np.zeros(n)
    base = 'M2' if kind == 'M2cf' else ('M3' if kind in ('M3q', 'M3ri') else kind)
    px = np.full(n, np.nan); py = np.full(n, np.nan); vp = np.full(n, np.nan)
    for fid, ix in D.groupby('fieldID').indices.items():
        if fid not in M['P']: continue
        bx, by, C = M['P'][fid]
        A = design(D.u.values[ix], D.v.values[ix], base)
        if kind == 'M2cf': A = np.c_[A, D.col.values[ix]]
        px[ix] = A @ bx; py[ix] = A @ by; vp[ix] = np.einsum('ni,ij,nj->n', A, C, A)
    if kind in RUNCOL:
        CB = cbasis(D, kind); nan = np.full(CB.shape[1], np.nan)
        px = px + np.einsum('ij,ij->i', CB, np.array([M['runk'].get(r_, (nan, nan))[0] for r_ in D.run.values]).reshape(n, -1))
        py = py + np.einsum('ij,ij->i', CB, np.array([M['runk'].get(r_, (nan, nan))[1] for r_ in D.run.values]).reshape(n, -1))
    return px, py, vp

def fit_errors(r, sc2, g2, vp):
    """ML (a, f) for var = a^2 sig_c^2 + f^2 + g2 + vp from residuals r (both axes stacked); one 5-sigma clip."""
    from scipy.optimize import minimize
    def nll(p, m):
        a, f = np.exp(p); var = a * a * sc2[m] + f * f + g2[m] + vp[m]; return 0.5 * np.sum(r[m] ** 2 / var + np.log(var))
    m = np.isfinite(r); p = minimize(nll, np.log([1.0, 20.0]), args=(m,), method='Nelder-Mead').x
    a, f = np.exp(p); z = r / np.sqrt(a * a * sc2 + f * f + g2 + vp); m &= np.abs(z) < 5
    p = minimize(nll, p, args=(m,), method='Nelder-Mead').x; a, f = np.exp(p)
    return a, f, m, nll(p, m)

MODELS = ('M0', 'M1', 'M2', 'M2c', 'M2cf', 'M3c', 'M4c', 'M3q', 'M3ri')

def cv(S, s0):
    T = S[S.fit].reset_index(drop=True); out = []
    for kind in MODELS:
        for k in (0, 1):
            M = fit_model(T[T.fold != k].reset_index(drop=True), kind, s0)
            H = T[T.fold == k]; px, py, vp = predict(M, H)
            out.append(H.assign(rx=H.dx - px, ry=H.dy - py, vp=vp, kind=kind))
        print(f'{time.strftime("%T")} cv {kind}: {np.isfinite(out[-1].rx).mean():.3f} of fold-1 held-out rows predicted', flush=True)
    A = pd.concat(out, ignore_index=True); A = A[np.isfinite(A.rx)]
    nk = A.groupby(['objID', 'source_id']).kind.transform('nunique'); A = A[nk == len(MODELS)]   # rows every model predicts
    sc, mb = [], []
    for kind in MODELS:
        R = A[A.kind == kind]
        r = np.r_[R.rx.values, R.ry.values]; sc2 = np.r_[R.sig_c.values, R.sig_c.values] ** 2
        g2 = np.r_[R.gxx.values, R.gyy.values]; vp = np.r_[R.vp.values, R.vp.values]
        a, f, m, L = fit_errors(r, sc2, g2, vp); z = r / np.sqrt(a * a * sc2 + f * f + g2 + vp)
        b = (R.psfMag_r < 18).values
        mad = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))
        sc.append(dict(model=kind, n_det=len(R), n_fields=R.fieldID.nunique(), a=a, floor_mas=f, nll=L, chi2dof=np.mean(z[m] ** 2),
                       clipped=1 - m.mean(), mean_rx=R.rx.mean(), mean_ry=R.ry.mean(), mad_bright_x=mad(R.rx[b]), mad_bright_y=mad(R.ry[b])))
        for lo, hi in zip(MAGB[:-1], MAGB[1:]):
            s = ((R.psfMag_r >= lo) & (R.psfMag_r < hi)).values
            mb.append(dict(model=kind, r_lo=lo, r_hi=hi, n=int(s.sum()), sig_c=np.median(R.sig_c[s]),
                           gaia=np.median(np.sqrt(0.5 * (R.gxx[s] + R.gyy[s]))), pred=np.median(np.sqrt(R.vp[s])),
                           mad_x=mad(R.rx[s]), mad_y=mad(R.ry[s])))
    sc = pd.DataFrame(sc); sc['dnll_vs_best'] = sc.nll - sc.nll.min()
    cbins = [0.3, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.5]
    cb = A[np.isfinite(A.bp_rp) & (A.psfMag_r < 19.5)].assign(cb=lambda d: pd.cut(d.bp_rp, cbins))
    cb = cb.groupby(['kind', 'cb'], observed=True).agg(n=('rx', 'size'), med_rx=('rx', 'median'), med_ry=('ry', 'median'),
                                                       e=('rx', lambda x: 1.2533 * 1.4826 * np.median(np.abs(x - np.median(x))) / np.sqrt(len(x)))).reset_index()
    cb['cb'] = cb.cb.astype(str); cv.colour_bins = cb
    return sc, pd.DataFrame(mb), A

def repeat_pairs():
    """Pairs of type-6 detections of one object in two different runs < 1 yr apart (calibrated tiles), with the object hash half."""
    parts = []
    for f in sorted(OUTC.glob('tile_*.parquet')):
        d = pd.read_parquet(f, columns=['objID', 'run', 'type', 'psfMag_r', 'ra_cal', 'dec_cal', 'epoch', 'sig_c', 'var_pred'])
        parts.append(d[d.type == 6])
    D = pd.concat(parts, ignore_index=True)
    pr = cKDTree(unit(D.ra_cal.values, D.dec_cal.values)).query_pairs(chord(0.5), output_type='ndarray'); i, j = pr[:, 0], pr[:, 1]
    k = (D.run.values[i] != D.run.values[j]) & (np.abs(D.epoch.values[i] - D.epoch.values[j]) < 1.0); i, j = i[k], j[k]
    cosd = np.cos(np.radians(D.dec_cal.values[i]))
    with np.errstate(over='ignore'):
        h = (np.minimum(D.objID.values[i], D.objID.values[j]).astype(np.uint64) * np.uint64(11400714819323198485)) >> np.uint64(63)
    return pd.DataFrame(dict(ddx=(D.ra_cal.values[i] - D.ra_cal.values[j]) * cosd * MAS, ddy=(D.dec_cal.values[i] - D.dec_cal.values[j]) * MAS,
                             sc2=D.sig_c.values[i] ** 2 + D.sig_c.values[j] ** 2, vp=D.var_pred.values[i] + D.var_pred.values[j],
                             r=np.maximum(D.psfMag_r.values[i], D.psfMag_r.values[j]), half=h.astype(int)))

def fit_error_model(C, P):
    """ML (a, f): var = a^2 sig_c^2 + f^2 + var_pred per detection.  C = cross-fitted calibrator residuals (+ Gaia variance, known);
    P = repeat-pair differences (two detections: 2 f^2).  One 5-sigma clip."""
    from scipy.optimize import minimize
    r = np.r_[C.rx, C.ry, P.ddx, P.ddy]; sc2 = np.r_[C.sig_c ** 2, C.sig_c ** 2, P.sc2, P.sc2]
    k = np.r_[np.ones(2 * len(C)), 2 * np.ones(2 * len(P))]; ex = np.r_[C.gxx + C.vp, C.gyy + C.vp, P.vp, P.vp]
    def nll(p, m):
        a, f = np.exp(p); var = a * a * sc2[m] + k[m] * f * f + ex[m]; return 0.5 * np.sum(r[m] ** 2 / var + np.log(var))
    m = np.isfinite(r); p = minimize(nll, np.log([1.0, 8.0]), args=(m,), method='Nelder-Mead').x
    a, f = np.exp(p); m &= np.abs(r / np.sqrt(a * a * sc2 + k * f * f + ex)) < 5
    p = minimize(nll, p, args=(m,), method='Nelder-Mead').x; return tuple(np.exp(p))

def apply(S, kind, s0, sfx):
    """Refit `kind` on every fit_half calibrator (weights with the CV floor), write calibrated positions for every usable detection,
    fit the error model (a, f) on the CV residuals + repeat pairs of object-hash half 0, and validate on (a) the 30 % held-out
    Gaia stars and (b) repeat pairs of half 1."""
    f_cv = float(pd.read_csv(Q / f'cv_scores{sfx}_s0{s0:g}.csv').set_index('model').loc[kind].floor_mas)
    M = fit_model(S[S.fit].reset_index(drop=True), kind, f_cv)
    ncal = S[S.fit].groupby('fieldID').size()
    print(f'{time.strftime("%T")} apply {kind}: weights floor {f_cv:.2f} mas; {len(M["P"])} fields fitted, {len(M["runk"])} runs, '
          f'{M["n_clip"]} calibrators clipped', flush=True)
    OUTC.mkdir(parents=True, exist_ok=True); tot = dict(rows=0, usable=0, out=0)
    keepc = ['objID', 'fieldID', 'run', 'camcol', 'field', 'mode', 'type', 'flags_r', 'psfMag_g', 'psfMagErr_g', 'psfMag_r', 'psfMagErr_r',
             'psfMag_i', 'psfMagErr_i', 'airmass_r', 'psfWidth_r', 'epoch', 'sig_c']
    for f in tiles():
        d = pd.read_parquet(f); tot['rows'] += len(d); d = d[usable(d)]; tot['usable'] += len(d)
        d = prep(d.reset_index(drop=True)); px, py, vp = predict(M, d); ok = np.isfinite(px) & np.isfinite(py)
        d = d[ok].copy(); px, py, vp = px[ok], py[ok], vp[ok]; tot['out'] += len(d)
        cosd = np.cos(np.radians(d.dec.values))
        o = d[keepc].copy()
        o['ra_cal'] = d.ra.values - px / MAS / cosd; o['dec_cal'] = d.dec.values - py / MAS
        o['dx_cal'] = px; o['dy_cal'] = py; o['var_pred'] = vp
        o['n_cal_field'] = ncal.reindex(d.fieldID.values).fillna(0).astype(int).values
        o.to_parquet(OUTC / Path(f).name, index=False)
    print(f'{time.strftime("%T")} wrote {tot["out"]} calibrated detections of {tot["usable"]} usable ({tot["rows"]} fetched) to {OUTC}', flush=True)
    C = pd.read_parquet(Q / f'cv_residuals{sfx}_s0{s0:g}.parquet'); C = C[C.kind == kind]
    P = repeat_pairs(); a_, f_ = fit_error_model(C, P[P.half == 0])
    print(f'{time.strftime("%T")} error model: a = {a_:.3f}, f = {f_:.2f} mas (CV residuals {len(C)}, repeat pairs half 0 {int((P.half == 0).sum())})', flush=True)
    for f in sorted(OUTC.glob('tile_*.parquet')):
        d = pd.read_parquet(f); d['cxx'] = a_ ** 2 * d.sig_c ** 2 + f_ ** 2 + d.var_pred; d['cyy'] = d.cxx; d['cxy'] = 0.0
        d.to_parquet(f, index=False)
    # (a) held-out Gaia stars
    H = S[~S.fit].reset_index(drop=True); px, py, vp = predict(M, H); H = H.assign(rx=H.dx - px, ry=H.dy - py, vp=vp); H = H[np.isfinite(H.rx)]
    rows = []
    for lo, hi in zip(MAGB[:-1], MAGB[1:]):
        s_ = H[(H.psfMag_r >= lo) & (H.psfMag_r < hi)]; sm = a_ ** 2 * s_.sig_c ** 2 + f_ ** 2 + s_.vp
        z = np.r_[s_.rx / np.sqrt(sm + s_.gxx), s_.ry / np.sqrt(sm + s_.gyy)]; zc = z[np.abs(z) < 5]
        rows.append(dict(test='heldout_gaia', r_lo=lo, r_hi=hi, n=len(s_), pull_mu=zc.mean(), pull_sd=zc.std(), pull_mad=1.4826 * np.median(np.abs(z)),
                         frac_gt5=np.mean(np.abs(z) >= 5), raw_mad=1.4826 * np.median(np.abs(np.r_[s_.dx, s_.dy] - np.median(np.r_[s_.dx, s_.dy]))),
                         cal_mad=1.4826 * np.median(np.abs(np.r_[s_.rx, s_.ry])), sig_model=np.median(np.sqrt(sm))))
    # (b) repeat pairs, half 1 (not used in the error-model fit)
    B = P[P.half == 1]; sv = np.sqrt(a_ ** 2 * B.sc2 + 2 * f_ ** 2 + B.vp)
    for lo, hi in zip([15, 18, 19, 20, 20.5, 21, 21.5, 22, 22.5], [18, 19, 20, 20.5, 21, 21.5, 22, 22.5, 23]):
        s_ = ((B.r >= lo) & (B.r < hi)).values
        if s_.sum() < 20: continue
        z = np.r_[B.ddx[s_] / sv[s_], B.ddy[s_] / sv[s_]]; zc = z[np.abs(z) < 5]
        rows.append(dict(test='repeat_pairs_half1', r_lo=lo, r_hi=hi, n=int(s_.sum()), pull_mu=zc.mean(), pull_sd=zc.std(), pull_mad=1.4826 * np.median(np.abs(z)),
                         frac_gt5=np.mean(np.abs(z) >= 5), cal_mad=1.4826 * np.median(np.abs(np.r_[B.ddx[s_], B.ddy[s_]])) / np.sqrt(2),
                         sig_model=np.median(sv[s_]) / np.sqrt(2)))
    V = pd.DataFrame(rows); V.to_csv(Q / f'validation{sfx}.csv', index=False)
    print(V.to_string(index=False, float_format=lambda x: f'{x:.3f}'), flush=True)
    pd.DataFrame([dict(kind=kind, a=a_, floor_mas=f_, weights_floor=f_cv, n_fields=len(M['P']), n_runs=len(M['runk']), **tot)]).to_csv(Q / f'apply_summary{sfx}.csv', index=False)
    pd.DataFrame([(r_, *np.r_[k_[0], k_[1]]) for r_, k_ in M['runk'].items()],
                 columns=['run'] + [f'kx{i}' for i in range(len(next(iter(M['runk'].values()))[0]))] + [f'ky{i}' for i in range(len(next(iter(M['runk'].values()))[0]))]).to_csv(Q / f'run_colour{sfx}.csv', index=False)
    return V

def figures(sfx, s0, kind):
    """fig_sdss_calib.png: (1) held-out residual scatter vs r per model (CV), (2) pulls vs r for both validation tests,
    (3) raw per-field median offsets on the sky (what the recalibration removes), (4) run colour slopes vs airmass."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    mb = pd.read_csv(Q / f'cv_magbins{sfx}_s0{s0:g}.csv'); V = pd.read_csv(Q / f'validation{sfx}.csv')
    C = pd.read_parquet(Q / f'cv_residuals{sfx}_s0{s0:g}.parquet'); C0 = C[C.kind == 'M0']
    rk = pd.read_csv(Q / f'run_colour{sfx}.csv')
    fig, ax = plt.subplots(1, 4, figsize=(22, 5))
    for i, (m, v) in enumerate(mb.groupby('model', sort=False)):
        x = 0.5 * (v.r_lo + v.r_hi); ax[0].plot(x, 0.5 * (v.mad_x + v.mad_y), 'o-', c=f'C{i}', label=m)
    v = mb[mb.model == kind]; x = 0.5 * (v.r_lo + v.r_hi)
    ax[0].plot(x, v.sig_c, 'k:', label='median SDSS centroid error'); ax[0].plot(x, v.gaia, 'k--', label='median Gaia error at SDSS epoch')
    ax[0].set_yscale('log'); ax[0].set_xlabel('SDSS r'); ax[0].set_ylabel('robust rms of SDSS - Gaia (mas, per axis)'); ax[0].legend(fontsize=7)
    ax[0].set_title('cross-fitted held-out residuals per model', fontsize=9)
    for t, mk in (('heldout_gaia', 'o-'), ('repeat_pairs_half1', 's--')):
        w = V[V.test == t]; x = 0.5 * (w.r_lo + w.r_hi)
        ax[1].plot(x, w.pull_sd, mk, label=f'{t}: pull sd'); ax[1].plot(x, w.pull_mu, mk, alpha=0.4, label=f'{t}: pull mean')
    ax[1].axhline(1, c='k', lw=0.8); ax[1].axhline(0, c='k', lw=0.5); ax[1].set_xlabel('SDSS r'); ax[1].set_ylabel('pull (5-sigma clipped)')
    ax[1].legend(fontsize=7); ax[1].set_title(f'{kind}: error model validation (data not used in the fit)', fontsize=9)
    F = C0.groupby('fieldID').agg(ra=('ra', 'median'), dec=('dec', 'median'), dx=('dx', 'median'), dy=('dy', 'median'))
    sc = ax[2].scatter(F.ra, F.dec, c=np.hypot(F.dx, F.dy), s=2, vmin=0, vmax=80, cmap='viridis'); plt.colorbar(sc, ax=ax[2], label='|median raw SDSS - Gaia| per field (mas)')
    ax[2].set_xlabel('RA'); ax[2].set_ylabel('Dec'); ax[2].set_title(f'raw field offsets (median {np.median(np.hypot(F.dx, F.dy)):.0f} mas)', fontsize=9)
    am = C.groupby('run').airmass_r.median().reindex(rk.run)
    ax[3].plot(am.values, rk.kx0, 'o', ms=3, label='kx (RA*)'); ax[3].plot(am.values, rk.ky0, 's', ms=3, label='ky (Dec)')
    ax[3].axhline(0, c='k', lw=0.5); ax[3].set_xlabel('median airmass of run'); ax[3].set_ylabel('colour slope (mas per mag of g-r)'); ax[3].legend(fontsize=7)
    ax[3].set_title('per-run DCR slopes', fontsize=9)
    fig.tight_layout(); fig.savefig(Q / f'fig_sdss_calib{sfx}.png', dpi=120); print('figure written', flush=True)

if __name__ == '__main__':
    if gaia5d.mode() == '5d' and (OUTC.resolve() == LEGACY_OUTC.resolve() or Q.resolve() == LEGACY_Q.resolve()):
        raise SystemExit('calib_sdss 5D run into the PM-only (v3) directories: set GD1_SDSS_Q / GD1_SDSS_CAL_OUT (e.g. calib_sdss_v4, external/sdss_dr17_astrom_cal_v4)')
    stage = sys.argv[1]; t0 = time.time(); fs = tiles()
    S = calibrators(fs)
    print(f'{time.strftime("%T")} {len(fs)} tiles; {len(S)} calibrator detections ({S.source_id.nunique()} Gaia stars, {S.fieldID.nunique()} fields, '
          f'{S.run.nunique()} runs; fit_half {S.fit.mean():.3f}); epochs {S.epoch.min():.2f}-{S.epoch.max():.2f}; '
          f'raw median dx {S.dx.median():.1f} dy {S.dy.median():.1f} mas', flush=True)
    sfx = '_dev' if DEV else ''
    if stage == 'cv':
        s0 = float(sys.argv[2]) if len(sys.argv) > 2 else S0
        sc, mb, A = cv(S, s0); sfx += f'_s0{s0:g}'
        A.to_parquet(Q / f'cv_residuals{sfx}.parquet', index=False)
        cv.colour_bins.to_csv(Q / f'cv_colourbins{sfx}.csv', index=False)
        print(cv.colour_bins.pivot(index='cb', columns='kind', values='med_rx').round(2).to_string())
        sc.to_csv(Q / f'cv_scores{sfx}.csv', index=False); mb.to_csv(Q / f'cv_magbins{sfx}.csv', index=False)
        print(sc.to_string(index=False, float_format=lambda x: f'{x:.3f}')); print(mb.to_string(index=False, float_format=lambda x: f'{x:.1f}'))
        nf = S[S.fit].groupby('fieldID').size()
        print('fit calibrators per field (both folds): ' + ', '.join(f'q{int(q*100)} {nf.quantile(q):.0f}' for q in (0.05, 0.25, 0.5, 0.75)), flush=True)
    elif stage == 'apply':
        apply(S, sys.argv[2], float(sys.argv[3]), sfx); figures(sfx, float(sys.argv[3]), sys.argv[2])
    print(f'done {time.time() - t0:.0f}s', flush=True)
