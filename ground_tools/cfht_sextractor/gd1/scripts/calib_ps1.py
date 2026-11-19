"""PS1 DR2 single-epoch astrometry recalibrated to Gaia DR3 (10-29; user: PS1 DR2 was tied to Gaia DR1, no PMs -> re-derive
each image's astrometry against Gaia DR3 ourselves, then test whether PS1 epochs (2009.4-2015.1) improve the GD-1 PMs).
Same method as calib_sdss.py (SDSS first epoch).  Input: external/ps1_dr2/ (fetch_ps1_dr2.py: Detection rows of objects with
nDetections >= 3, psfQfPerfect > 0.85; tiles overlap on their closed edges -> each detectID is kept once).

Unit of calibration = one PS1 image (imageID = one OTA chip of one exposure; 4846 x 4868 px, 0.256"/px):
  u = (xPos - 2423) / 2423, v = (yPos - 2434) / 2434.  The residual of the PS1 DR2 detection position against Gaia DR3
  (propagated to obsTime with the full position/PM covariance) is fitted per image by a polynomial in (u, v), plus a colour
  slope per EXPOSURE (frameID: DCR is common to the OTAs of one exposure) in each axis.
  Models: M0 none | M1 offset | M2 linear | M2c M2 + frame colour slope | M3c quadratic + frame colour | M4c cubic + frame colour
          | M3ri M3c + frame r-i slope.  Colour = PS1 mean (g - r) clipped to [-0.5, 2.5] minus 0.6; col2 = (r - i) clipped minus 0.2.
Calibrators: Gaia DR3 5p/6p, RUWE < 1.4, excess-noise sig < 2, matched within 1.5"; 14.5 < m_det < 21 (detection PSF AB mag);
only the fit_half (70 %) Gaia stars of calib_frame.py calibrate (the same hash as the CFHT frames and SDSS), so the other 30 %
stay held out of every calibration and validate the PMs; a second hash splits the 70 % into two cross-fitting folds.
Weights 1 / (sig_c^2 + sig_gaia(t)^2 + s0^2); one 5-sigma clip.  sig_c = PS1 detection error (raErr, decErr; arcsec -> mas).
Error model PER FILTER (g r i z y): var = s(m)^2 [(a sig_c)^2 + f^2] + var_pred, (a, f) by ML on the cross-fitted calibrator
residuals plus same-filter POINT-SOURCE repeat pairs of one object 1-60 days apart (different nights; PM moves < 0.17 yr x mu)
from object-hash half 0, then s(m) per magnitude bin on the same data (clipped pull sd = 1; mag_scale); validated on the 30 %
held-out Gaia stars and the repeat pairs of half 1 (point and extended reported separately; PS1 epochs enter the GD-1 PM
build only for point sources: point = PS1 mean PSF - Kron < 0.05 in i, else r).
Stages:  cv [s0]            -> calib_ps1/cv_scores_s0<s0>.csv, cv_magbins, cv_residuals
         apply <model> <s0> -> external/ps1_dr2_cal/tile_*.parquet (every usable detection: ra_cal, dec_cal, epoch, filter,
                               cxx/cyy/cxy mas^2), calib_ps1/validation.csv, apply_summary.csv, fig_ps1_calib.png
Env: sextr_cfht.  Usage: calib_ps1.py cv 10 | apply M3c 10
11-02 late (v4; user HARD RULE: full 5D propagation always): the Gaia calibrators are propagated to each detection's obsTime with
gaia5d (position + PM + L21-corrected parallax from the Earth's barycentric position at obsTime; full 5x5 covariance; gxx / gyy as
before) -- GD1_GAIA_PROP=5d, the default; pm_legacy reproduces the pre-v4 PM-only propagation bit for bit (regression only).  The
pilot outputs of this script (calib_ps1/, external/ps1_dr2_cal/) are PM-only and are never rewritten in 5D (hard error in __main__);
the 5D production runs through calib_ps1_full.py with its own PS1F_RUN / PS1F_OUT."""
import sys, os, glob, time, json, numpy as np, pandas as pd
from pathlib import Path
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).parent))
from calib_frame import fit_half
from calib_sdss import unit, chord, load_gaia, design, fit_errors
import gaia5d
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; IN = G / 'external/ps1_dr2'; OUTC = G / 'external/ps1_dr2_cal'
Q = G / 'calib_ps1'; Q.mkdir(exist_ok=True)
MAS = 3.6e6; S0 = 10.0; FILT = {1: 'g', 2: 'r', 3: 'i', 4: 'z', 5: 'y'}
DC = ['objID', 'detectID', 'imageID', 'filterID', 'obsTime', 'xPos', 'yPos', 'ra', 'dec', 'raErr', 'decErr', 'airMass', 'expTime',
      'psfFlux', 'psfFluxErr', 'psfQfPerfect', 'psfChiSq', 'extNSigma', 'infoFlag', 'infoFlag2', 'infoFlag3']
MAGB = [14.5, 16, 17, 18, 19, 19.5, 20, 20.5, 21]
RUNCOL = ('M2c', 'M3c', 'M4c', 'M3ri')

def tiles():
    T = [tuple(map(float, l.split()[:2])) for l in open(IN / 'pilot_tiles.txt') if l.strip()]
    fs = [IN / f'tile_{ra:07.2f}_{de:+06.2f}.parquet' for ra, de in T]
    miss = [f.name for f in fs if not f.exists()]
    if miss: raise RuntimeError(f'PS1 fetch incomplete: {len(miss)} of {len(fs)} pilot tiles missing ({miss[:3]} ...)')
    return fs

def load(fs, cols=DC):
    """Every detection once (closed tile rectangles overlap on the edges) + the object's PS1 mean colours."""
    D = pd.concat([pd.read_parquet(f, columns=cols) for f in fs], ignore_index=True).drop_duplicates('detectID')
    O = pd.concat([pd.read_parquet(str(f).replace('tile_', 'obj_'), columns=['objID', 'gMeanPSFMag', 'rMeanPSFMag', 'iMeanPSFMag', 'rMeanKronMag', 'iMeanKronMag'])
                   for f in fs], ignore_index=True).drop_duplicates('objID').set_index('objID')
    D = D.join(O, on='objID')
    I = pd.concat([pd.read_parquet(str(f).replace('tile_', 'img_'), columns=['imageID', 'frameID', 'ccdID']) for f in fs],
                  ignore_index=True).drop_duplicates('imageID').set_index('imageID')
    D = D.join(I, on='imageID')
    if D.frameID.isna().any(): raise RuntimeError(f'{int(D.frameID.isna().sum())} detections without ImageMeta')
    return D.reset_index(drop=True)

def prep(d):
    d = d.copy()
    d['epoch'] = 2000.0 + (d.obsTime - 51544.5) / 365.25
    d['sig_c'] = 1000.0 * np.sqrt(0.5 * (d.raErr ** 2 + d.decErr ** 2))
    d['m'] = -2.5 * np.log10(d.psfFlux / 3631.0)
    d['u'] = (d.xPos - 2423.0) / 2423.0; d['v'] = (d.yPos - 2434.0) / 2434.0
    ok = lambda x: x.where((x > 0) & (x < 30))
    d['col'] = (ok(d.gMeanPSFMag) - ok(d.rMeanPSFMag)).clip(-0.5, 2.5).fillna(0.6) - 0.6
    d['col2'] = (ok(d.rMeanPSFMag) - ok(d.iMeanPSFMag)).clip(-0.5, 2.5).fillna(0.2) - 0.2
    d['filt'] = d.filterID.map(FILT)
    # point source (object level, standard PS1 cut): PSF - Kron < 0.05 mag in i, else r; extended / unknown -> False.  The error
    # model is fitted and validated on point sources (10-29: galaxies in the repeat pairs drove a = 2.0-2.3 while held-out Gaia
    # stars needed ~1.3)
    pk = (ok(d.iMeanPSFMag) - ok(d.iMeanKronMag)).fillna(ok(d.rMeanPSFMag) - ok(d.rMeanKronMag))
    d['point'] = (pk < 0.05).values
    # the fitting code groups by 'fieldID' (image) and 'run' (colour-slope unit): here image and exposure
    d['fieldID'] = d.imageID.astype(np.int64); d['run'] = d.frameID.astype(np.int64)
    return d

def usable(d):
    return ((d.raErr > 0) & (d.decErr > 0) & (d.raErr < 0.5) & (d.decErr < 0.5) & (d.psfFlux > 0) & np.isfinite(d.xPos)).values

def calibrators(D):
    S = D[usable(D)]; S = prep(S[(S.psfFlux > 0)]); S = S[(S.m > 14.5) & (S.m < 21)].reset_index(drop=True)
    Ga = load_gaia(S.ra.min() - 0.01, S.ra.max() + 0.01, S.dec.min() - 0.01, S.dec.max() + 0.01)
    dist, j = cKDTree(unit(Ga.ra.values, Ga.dec.values)).query(unit(S.ra.values, S.dec.values), distance_upper_bound=chord(1.5))
    ok = np.isfinite(dist); S = S[ok].reset_index(drop=True); g = Ga.iloc[j[ok]].reset_index(drop=True)
    rag, deg, S['gxx'], S['gyy'], _ = gaia5d.predict_matched(g, S.obsTime.values)   # v4: 5D (GD1_GAIA_PROP=pm_legacy: the pre-v4 lines)
    S['dx'] = (S.ra.values - rag) * np.cos(np.radians(S.dec.values)) * MAS; S['dy'] = (S.dec.values - deg) * MAS
    S['source_id'] = g.source_id.values; S['G'] = g.phot_g_mean_mag.values; S['bp_rp'] = g.bp_rp.values
    med = S.groupby('fieldID')[['dx', 'dy']].transform('median')
    S = S[np.hypot(S.dx - med.dx, S.dy - med.dy) < 500].reset_index(drop=True)          # gross mismatches (> 0.5")
    # one PS1 object -> one Gaia star: drop objects matched to two Gaia stars (blends) and Gaia stars claimed by two objects
    n1 = S.groupby('objID').source_id.transform('nunique'); n2 = S.groupby('source_id').objID.transform('nunique')
    S = S[(n1 == 1) & (n2 == 1)].reset_index(drop=True)
    S['fit'] = fit_half(S.source_id.values)
    with np.errstate(over='ignore'):
        h = (S.source_id.values.astype(np.uint64) * np.uint64(0xD6E8FEB86659FD93)) >> np.uint64(63)
    S['fold'] = h.astype(int)
    return S

def cbasis(D, kind):
    c = D.col.values
    if kind == 'M3ri': return np.c_[c, D.col2.values]
    return c[:, None]

def fit_model(T, kind, s0=S0, n_iter=4):
    """calib_sdss.fit_model with image polynomials and per-exposure colour slopes (coordinate descent; one 5-sigma clip)."""
    if kind == 'M0': return dict(kind='M0', P={}, runk={}, s0=s0, n_clip=0)
    w = 1.0 / (T.sig_c.values ** 2 + 0.5 * (T.gxx.values + T.gyy.values) + s0 ** 2)
    keep = np.ones(len(T), bool); runcol = kind in RUNCOL
    base = 'M3' if kind == 'M3ri' else kind
    CB = cbasis(T, kind) if runcol else np.zeros((len(T), 1))
    gidx = T.groupby('fieldID').indices; ridx = T.groupby('run').indices; run = T.run.values
    kx = np.zeros(len(T)); ky = np.zeros(len(T)); runk = {}
    for it in range(n_iter):
        rx = T.dx.values - kx; ry = T.dy.values - ky
        P = {}; px = np.full(len(T), np.nan); py = np.full(len(T), np.nan)
        for fid, ii in gidx.items():
            A = design(T.u.values[ii], T.v.values[ii], base); k = keep[ii]
            if k.sum() < A.shape[1] + 3: continue
            Aw = A[k] * w[ii][k][:, None]; N = A[k].T @ Aw
            if np.linalg.cond(N) > 1e10: continue
            C = np.linalg.inv(N)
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
    """Predicted (dx, dy) and prediction variance (mas^2; the image polynomial's, the frame colour slope is well determined)."""
    kind = M['kind']; n = len(D)
    if kind == 'M0': return np.zeros(n), np.zeros(n), np.zeros(n)
    base = 'M3' if kind == 'M3ri' else kind
    px = np.full(n, np.nan); py = np.full(n, np.nan); vp = np.full(n, np.nan)
    for fid, ix in D.groupby('fieldID').indices.items():
        if fid not in M['P']: continue
        bx, by, C = M['P'][fid]; A = design(D.u.values[ix], D.v.values[ix], base)
        px[ix] = A @ bx; py[ix] = A @ by; vp[ix] = np.einsum('ni,ij,nj->n', A, C, A)
    if kind in RUNCOL:
        CB = cbasis(D, kind); nan = np.full(CB.shape[1], np.nan)
        px = px + np.einsum('ij,ij->i', CB, np.array([M['runk'].get(r_, (nan, nan))[0] for r_ in D.run.values]).reshape(n, -1))
        py = py + np.einsum('ij,ij->i', CB, np.array([M['runk'].get(r_, (nan, nan))[1] for r_ in D.run.values]).reshape(n, -1))
    return px, py, vp

MODELS = ('M0', 'M1', 'M2', 'M2c', 'M3c', 'M4c', 'M3ri')
mad = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))

def cv(S, s0):
    T = S[S.fit].reset_index(drop=True); out = []
    for kind in MODELS:
        for k in (0, 1):
            M = fit_model(T[T.fold != k].reset_index(drop=True), kind, s0)
            H = T[T.fold == k]; px, py, vp = predict(M, H)
            out.append(H.assign(rx=H.dx - px, ry=H.dy - py, vp=vp, kind=kind))
        print(f'{time.strftime("%T")} cv {kind}: {np.isfinite(out[-1].rx).mean():.3f} of fold-1 held-out rows predicted', flush=True)
    A = pd.concat(out, ignore_index=True); A = A[np.isfinite(A.rx)]
    nk = A.groupby('detectID').kind.transform('nunique'); A = A[nk == len(MODELS)]                 # rows every model predicts
    sc, mb = [], []
    for kind in MODELS:
        for fl in 'grizy':
            R = A[(A.kind == kind) & (A.filt == fl)]
            r = np.r_[R.rx.values, R.ry.values]; sc2 = np.r_[R.sig_c.values, R.sig_c.values] ** 2
            g2 = np.r_[R.gxx.values, R.gyy.values]; vp = np.r_[R.vp.values, R.vp.values]
            a, f, m, L = fit_errors(r, sc2, g2, vp); z = r / np.sqrt(a * a * sc2 + f * f + g2 + vp)
            b = (R.m < 18.5).values
            sc.append(dict(model=kind, filt=fl, n_det=len(R), n_images=R.fieldID.nunique(), a=a, floor_mas=f, nll=L,
                           chi2dof=np.mean(z[m] ** 2), clipped=1 - m.mean(), mean_rx=R.rx.mean(), mean_ry=R.ry.mean(),
                           mad_bright_x=mad(R.rx[b]), mad_bright_y=mad(R.ry[b])))
            for lo, hi in zip(MAGB[:-1], MAGB[1:]):
                s = ((R.m >= lo) & (R.m < hi)).values
                if s.sum() < 20: continue
                mb.append(dict(model=kind, filt=fl, m_lo=lo, m_hi=hi, n=int(s.sum()), sig_c=np.median(R.sig_c[s]),
                               gaia=np.median(np.sqrt(0.5 * (R.gxx[s] + R.gyy[s]))), pred=np.median(np.sqrt(R.vp[s])),
                               med_rx=np.median(R.rx[s]), med_ry=np.median(R.ry[s]), mad_x=mad(R.rx[s]), mad_y=mad(R.ry[s])))
    sc = pd.DataFrame(sc); sc['dnll_vs_best'] = sc.nll - sc.groupby('filt').nll.transform('min')
    cbins = [0.3, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.5]
    cb = A[np.isfinite(A.bp_rp) & (A.m < 20)].assign(cb=lambda d: pd.cut(d.bp_rp, cbins))
    cb = cb.groupby(['kind', 'filt', 'cb'], observed=True).agg(n=('rx', 'size'), med_rx=('rx', 'median'), med_ry=('ry', 'median'),
                                                                e=('rx', lambda x: 1.2533 * mad(x) / np.sqrt(len(x)))).reset_index()
    cb['cb'] = cb.cb.astype(str); cv.colour_bins = cb
    return sc, pd.DataFrame(mb), A

def repeat_pairs(D):
    """Same-filter detection pairs of one object 1-60 days apart (different nights), calibrated positions; consecutive in time
    per (object, filter) so each detection enters at most two pairs; object-hash half."""
    D = D.sort_values(['objID', 'filterID', 'epoch'])
    same = (D.objID.values[1:] == D.objID.values[:-1]) & (D.filterID.values[1:] == D.filterID.values[:-1])
    dtd = (D.epoch.values[1:] - D.epoch.values[:-1]) * 365.25
    k = np.nonzero(same & (dtd > 1) & (dtd < 60))[0]
    # disjoint pairs only (no detection in two pairs: the pull test assumes independent pairs)
    used = np.zeros(len(D) + 1, bool); sel = []
    for i in k:
        if not used[i] and not used[i + 1]: used[i] = used[i + 1] = True; sel.append(i)
    i = np.array(sel, int); j = i + 1
    cosd = np.cos(np.radians(D.dec_cal.values[i]))
    with np.errstate(over='ignore'):
        h = (D.objID.values[i].astype(np.uint64) * np.uint64(11400714819323198485)) >> np.uint64(63)
    return pd.DataFrame(dict(ddx=(D.ra_cal.values[i] - D.ra_cal.values[j]) * cosd * MAS, ddy=(D.dec_cal.values[i] - D.dec_cal.values[j]) * MAS,
                             sc2=D.sig_c.values[i] ** 2 + D.sig_c.values[j] ** 2, vp=D.var_pred.values[i] + D.var_pred.values[j],
                             m=np.maximum(D.m.values[i], D.m.values[j]), filt=D.filt.values[i], point=D.point.values[i], half=h.astype(int)))

def fit_error_model(C, P):
    from scipy.optimize import minimize
    r = np.r_[C.rx, C.ry, P.ddx, P.ddy]; sc2 = np.r_[C.sig_c ** 2, C.sig_c ** 2, P.sc2, P.sc2]
    k = np.r_[np.ones(2 * len(C)), 2 * np.ones(2 * len(P))]; ex = np.r_[C.gxx + C.vp, C.gyy + C.vp, P.vp, P.vp]
    def nll(p, m):
        a, f = np.exp(p); var = a * a * sc2[m] + k[m] * f * f + ex[m]; return 0.5 * np.sum(r[m] ** 2 / var + np.log(var))
    m = np.isfinite(r); p = minimize(nll, np.log([1.0, 8.0]), args=(m,), method='Nelder-Mead').x
    a, f = np.exp(p); m &= np.abs(r / np.sqrt(a * a * sc2 + k * f * f + ex)) < 5
    p = minimize(nll, p, args=(m,), method='Nelder-Mead').x; return tuple(np.exp(p))

EDGES = np.array([14.5, 16, 17, 18, 19, 19.5, 20, 20.5, 21, 21.5, 22, 23])

def mag_scale(C, P, a, f):
    """Per-magnitude-bin factor s(m) on the measurement variance (a^2 sig_c^2 + f^2), from the error-model training data only
    (cross-fitted calibrator residuals + point-source repeat pairs of object half 0): in each bin, s such that the 5-sigma-clipped
    pull sd is 1 (10-29: the two-parameter model left pulls 0.7-0.8 at m 17-19 and 1.1-1.2 at 20-21).  Returns (bin centres, s);
    bins with < 300 rows are dropped (s(m) is interpolated linearly and held constant beyond the end bins)."""
    from scipy.optimize import brentq
    r = np.r_[C.rx, C.ry, P.ddx, P.ddy]; mm = np.r_[C.m, C.m, P.m, P.m]
    meas = np.r_[a * a * C.sig_c ** 2 + f * f, a * a * C.sig_c ** 2 + f * f, a * a * P.sc2 + 2 * f * f, a * a * P.sc2 + 2 * f * f]
    oth = np.r_[C.gxx + C.vp, C.gyy + C.vp, P.vp, P.vp]
    cen, sc = [], []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        k = (mm >= lo) & (mm < hi) & np.isfinite(r)
        if k.sum() < 300: continue
        def g(s_):
            z = r[k] / np.sqrt(s_ * s_ * meas[k] + oth[k]); return np.std(z[np.abs(z) < 5]) - 1.0
        try: s_ = brentq(g, 0.2, 5.0)
        except ValueError: continue
        cen.append(0.5 * (lo + hi)); sc.append(s_)
    return np.array(cen), np.array(sc)

def apply(S, D, kind, s0):
    f_cv = pd.read_csv(Q / f'cv_scores_s0{s0:g}.csv').query('model == @kind')
    s0w = float(np.median(f_cv.floor_mas))                     # weights floor: median over filters of the CV floor
    M = fit_model(S[S.fit].reset_index(drop=True), kind, s0w)
    ncal = S[S.fit].groupby('fieldID').size()
    print(f'{time.strftime("%T")} apply {kind}: weights floor {s0w:.2f} mas; {len(M["P"])} images fitted, {len(M["runk"])} exposures, '
          f'{M["n_clip"]} calibrators clipped', flush=True)
    tot = dict(rows=len(D)); D = D[usable(D)]; tot['usable'] = len(D)
    D = prep(D.reset_index(drop=True)); px, py, vp = predict(M, D); ok = np.isfinite(px) & np.isfinite(py)
    D = D[ok].copy(); px, py, vp = px[ok], py[ok], vp[ok]; tot['out'] = len(D)
    cosd = np.cos(np.radians(D.dec.values))
    D['ra_cal'] = D.ra.values - px / MAS / cosd; D['dec_cal'] = D.dec.values - py / MAS
    D['dx_cal'] = px; D['dy_cal'] = py; D['var_pred'] = vp
    D['n_cal_image'] = ncal.reindex(D.fieldID.values).fillna(0).astype(int).values
    C = pd.read_parquet(Q / f'cv_residuals_s0{s0:g}.parquet'); C = C[C.kind == kind]
    P = repeat_pairs(D); E = {}
    for fl in 'grizy':
        E[fl] = fit_error_model(C[C.filt == fl], P[(P.half == 0) & (P.filt == fl) & P.point])
        print(f'{time.strftime("%T")} error model {fl}: a = {E[fl][0]:.3f}, f = {E[fl][1]:.2f} mas (CV rows {int((C.filt == fl).sum())}, '
              f'point-source pairs half 0 {int(((P.half == 0) & (P.filt == fl) & P.point).sum())})', flush=True)
    SC = {fl: mag_scale(C[C.filt == fl], P[(P.half == 0) & (P.filt == fl) & P.point], *E[fl]) for fl in 'grizy'}
    smag = lambda fl, m: np.interp(m, SC[fl][0], SC[fl][1])
    for fl in 'grizy':
        print(f'{time.strftime("%T")} magnitude scale {fl}: ' + ', '.join(f'{c:.2f}:{v:.2f}' for c, v in zip(*SC[fl])), flush=True)
    a_ = D.filt.map({k: v[0] for k, v in E.items()}).values; f_ = D.filt.map({k: v[1] for k, v in E.items()}).values
    s_ = np.ones(len(D))
    for fl in 'grizy':
        k = (D.filt == fl).values; s_[k] = smag(fl, D.m.values[k])
    D['cxx'] = s_ ** 2 * (a_ ** 2 * D.sig_c ** 2 + f_ ** 2) + D.var_pred; D['cyy'] = D.cxx; D['cxy'] = 0.0
    OUTC.mkdir(parents=True, exist_ok=True)
    keep = ['objID', 'detectID', 'imageID', 'frameID', 'ccdID', 'filterID', 'filt', 'epoch', 'm', 'psfFlux', 'psfFluxErr', 'airMass',
            'expTime', 'psfQfPerfect', 'psfChiSq', 'extNSigma', 'infoFlag', 'infoFlag2', 'infoFlag3', 'sig_c', 'ra', 'dec',
            'ra_cal', 'dec_cal', 'dx_cal', 'dy_cal', 'var_pred', 'cxx', 'cyy', 'cxy', 'n_cal_image', 'point']
    t0 = (np.floor(D.ra_cal * 2) / 2).values; t1 = (np.floor(D.dec_cal * 2) / 2).values      # re-tile on the calibrated position
    for (a, b), ix in D.groupby([t0, t1]).indices.items():
        D.iloc[ix][keep].to_parquet(OUTC / f'tile_{a:07.2f}_{b:+06.2f}.parquet', index=False)
    print(f'{time.strftime("%T")} wrote {tot["out"]} calibrated detections of {tot["usable"]} usable ({tot["rows"]} fetched) to {OUTC}', flush=True)
    # (a) held-out Gaia stars; (b) repeat pairs of half 1
    H = S[~S.fit].reset_index(drop=True); px, py, vp = predict(M, H); H = H.assign(rx=H.dx - px, ry=H.dy - py, vp=vp); H = H[np.isfinite(H.rx)]
    rows = []
    for fl in 'grizy':
        a, f = E[fl]; Hf = H[H.filt == fl]
        for lo, hi in zip(MAGB[:-1], MAGB[1:]):
            s_ = Hf[(Hf.m >= lo) & (Hf.m < hi)]
            if len(s_) < 20: continue
            sm = smag(fl, s_.m.values) ** 2 * (a ** 2 * s_.sig_c ** 2 + f ** 2) + s_.vp
            z = np.r_[s_.rx / np.sqrt(sm + s_.gxx), s_.ry / np.sqrt(sm + s_.gyy)]; zc = z[np.abs(z) < 5]
            rows.append(dict(test='heldout_gaia', filt=fl, m_lo=lo, m_hi=hi, n=len(s_), pull_mu_x=np.mean(s_.rx / np.sqrt(sm + s_.gxx)),
                             pull_mu_y=np.mean(s_.ry / np.sqrt(sm + s_.gyy)), pull_sd=zc.std(), pull_mad=1.4826 * np.median(np.abs(z)),
                             frac_gt5=np.mean(np.abs(z) >= 5), raw_mad=mad(np.r_[s_.dx, s_.dy]), cal_mad=1.4826 * np.median(np.abs(np.r_[s_.rx, s_.ry])),
                             sig_model=np.median(np.sqrt(sm))))
        for pt_ in (True, False):
          B = P[(P.half == 1) & (P.filt == fl) & (P.point == pt_)]; sv = np.sqrt(smag(fl, B.m.values) ** 2 * (a ** 2 * B.sc2 + 2 * f ** 2) + B.vp)
          for lo, hi in zip([14.5, 17, 18, 19, 20, 20.5, 21, 21.5, 22], [17, 18, 19, 20, 20.5, 21, 21.5, 22, 23]):
            s_ = ((B.m >= lo) & (B.m < hi)).values
            if s_.sum() < 20: continue
            z = np.r_[B.ddx[s_] / sv[s_], B.ddy[s_] / sv[s_]]; zc = z[np.abs(z) < 5]
            rows.append(dict(test='repeat_pairs_half1_' + ('point' if pt_ else 'extended'), filt=fl, m_lo=lo, m_hi=hi, n=int(s_.sum()), pull_mu_x=np.mean(B.ddx[s_] / sv[s_]),
                             pull_mu_y=np.mean(B.ddy[s_] / sv[s_]), pull_sd=zc.std(), pull_mad=1.4826 * np.median(np.abs(z)),
                             frac_gt5=np.mean(np.abs(z) >= 5), cal_mad=1.4826 * np.median(np.abs(np.r_[B.ddx[s_], B.ddy[s_]])) / np.sqrt(2),
                             sig_model=np.median(sv[s_]) / np.sqrt(2)))
    V = pd.DataFrame(rows); V.to_csv(Q / 'validation.csv', index=False)
    print(V.to_string(index=False, float_format=lambda x: f'{x:.3f}'), flush=True)
    pd.DataFrame([dict(kind=kind, filt=fl, a=E[fl][0], floor_mas=E[fl][1], mag_scale=json.dumps(dict(zip(SC[fl][0].round(2).tolist(), SC[fl][1].round(4).tolist()))), weights_floor=s0w, n_images=len(M['P']), n_exposures=len(M['runk']), **tot)
                  for fl in 'grizy']).to_csv(Q / 'apply_summary.csv', index=False)
    pd.DataFrame([(r_, *np.r_[k_[0], k_[1]]) for r_, k_ in M['runk'].items()],
                 columns=['frameID'] + [f'kx{i}' for i in range(len(next(iter(M['runk'].values()))[0]))]
                 + [f'ky{i}' for i in range(len(next(iter(M['runk'].values()))[0]))]).to_csv(Q / 'frame_colour.csv', index=False)
    H.to_parquet(Q / 'heldout_residuals.parquet', index=False)
    return V

if __name__ == '__main__':
    if gaia5d.mode() == '5d': raise SystemExit('calib_ps1.py pilot outputs are PM-only (v3); 5D PS1 runs go through calib_ps1_full.py with PS1F_RUN / PS1F_OUT')
    stage = sys.argv[1]; t0 = time.time(); fs = tiles()
    D = load(fs); S = calibrators(D)
    print(f'{time.strftime("%T")} {len(fs)} tiles; {len(D)} detections ({D.objID.nunique()} objects, {D.imageID.nunique()} images, '
          f'{D.frameID.nunique()} exposures); {len(S)} calibrator detections ({S.source_id.nunique()} Gaia stars, fit_half {S.fit.mean():.3f}); '
          f'epochs {S.epoch.min():.2f}-{S.epoch.max():.2f}; raw median dx {S.dx.median():.1f} dy {S.dy.median():.1f} mas', flush=True)
    nf = S[S.fit].groupby('fieldID').size()
    print('fit calibrators per image: ' + ', '.join(f'q{int(q*100)} {nf.quantile(q):.0f}' for q in (0.05, 0.25, 0.5, 0.75)), flush=True)
    if stage == 'cv':
        s0 = float(sys.argv[2]) if len(sys.argv) > 2 else S0
        sc, mb, A = cv(S, s0)
        A.to_parquet(Q / f'cv_residuals_s0{s0:g}.parquet', index=False)
        cv.colour_bins.to_csv(Q / f'cv_colourbins_s0{s0:g}.csv', index=False)
        sc.to_csv(Q / f'cv_scores_s0{s0:g}.csv', index=False); mb.to_csv(Q / f'cv_magbins_s0{s0:g}.csv', index=False)
        print(sc.to_string(index=False, float_format=lambda x: f'{x:.3f}'))
        print(mb[mb.model.isin(['M0', 'M3c'])].to_string(index=False, float_format=lambda x: f'{x:.1f}'))
    elif stage == 'apply':
        apply(S, D, sys.argv[2], float(sys.argv[3]))
    print(f'done {time.time() - t0:.0f}s', flush=True)
