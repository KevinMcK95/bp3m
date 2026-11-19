"""PS1 DR2 recalibration to Gaia DR3 over the FULL GD-1 PS1 footprint (11-02; user: fold PS1 into the GD-1 PM build everywhere).
Same method, model (M3ri), weights, error model (a, f per filter; s(m) mag_scale), validation and season-correlation model as the
10-29 pilot (calib_ps1.py, whose functions are imported unchanged), made to run in chunks because the full area (~20x the pilot's
11.5M detections) cannot be loaded at once.

Why chunking is exact: every fitted quantity of calib_ps1.fit_model is local to ONE exposure (frameID): per-image (OTA) polynomials
and per-exposure colour slopes, coordinate descent and the 5-sigma clip within the exposure, weights with a global constant s0.
So each exposure is owned by exactly one chunk (by its boresight) and calibrated there from ALL its detections:
  - a chunk loads every tile in which any image of an owned exposure has detections (index: img_<tile>.parquet lists every image
    with detections in that tile), plus one ring of neighbouring tiles (0.5 deg) so that the calibrator uniqueness cuts of
    calib_ps1.calibrators (one PS1 object <-> one Gaia star within 1.5") see every competing object;
  - tiles hold ALL detections of their objects (PS1 DR2 objects selected by mean position), so per-object quantities are complete;
  - detections listed in two tiles (closed rectangles) are kept once (calib_ps1.load: drop_duplicates detectID).
Global quantities are computed after all chunks, over all chunks' rows: CV scores and floors (-> the weights floor s0w = median over
filters of the M3ri CV floor, as calib_ps1.apply), the error model (a, f) and s(m) per filter from the M3ri cross-fitted calibrator
residuals + point-source repeat pairs of object half 0, validation on held-out Gaia (30 % hash) and repeat pairs of half 1, the
season-correlation model (ps1_season_cov.py / ps1_season_model.py run unchanged with their directory swapped).
Repeat pairs are built per CANONICAL object tile (the first tile, in the run's tile order, that lists the object), so every object's
detections are together and each pair is counted once.

Stages (python calib_ps1_full.py <stage> [args]; RUN dir = calib_ps1_full/ or $PS1F_RUN):
  index                 frame -> tiles map, frame boresights, canonical object tiles   (tile universe: $PS1F_TILES file, default
                        full_tiles.txt + pilot_tiles.txt, tiles present on disk only; missing tiles are listed, never filled)
  plan NCHUNK           frames -> chunks by boresight RA quantiles (each chunk's load set printed)
  cv CHUNK              cross-fitted residuals of all calib_ps1.MODELS for the chunk's owned exposures
  cvagg                 global CV scores / mag bins / colour bins (calib_ps1.cv aggregation), s0w
  apply CHUNK           M3ri fit (weights floor s0w) -> calibrated detections of owned exposures (intermediate, per canonical tile),
                        held-out Gaia residuals, frame colour slopes
  errors                repeat pairs per canonical tile, error model + s(m) per filter, validation.csv, apply_summary.csv
  write                 final per-detection covariance; re-tile on the calibrated position -> OUT tile_*.parquet (calib_ps1 columns)
  season                ps1_season_cov.py + ps1_season_model.py on the full held-out residuals -> RUN/season_model.json
Env sextr_cfht.  Outputs: external/ps1_dr2_cal_full/ ($PS1F_OUT) and calib_ps1_full/.
11-02 late (v4; user HARD RULE: full 5D propagation always): calib_ps1.calibrators now propagates the Gaia calibrators in 5D
(gaia5d; GD1_GAIA_PROP=5d default).  calib_ps1_full/ and external/ps1_dr2_cal_full/ hold the PM-only v3ps1 products: a 5D run must set
PS1F_RUN / PS1F_OUT to other directories (hard error otherwise), e.g. calib_ps1_full_v4 / external/ps1_dr2_cal_full_v4."""
import sys, os, glob, json, time, shutil, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import calib_ps1 as CP
from calib_sdss import fit_errors

from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; IN = CP.IN
RUN = Path(os.environ.get('PS1F_RUN', G / 'calib_ps1_full')); OUT = Path(os.environ.get('PS1F_OUT', G / 'external/ps1_dr2_cal_full'))
import gaia5d
if gaia5d.mode() == '5d' and (RUN.resolve() == (G / 'calib_ps1_full').resolve() or OUT.resolve() == (G / 'external/ps1_dr2_cal_full').resolve()):
    raise SystemExit('calib_ps1_full 5D run into the PM-only v3ps1 directories: set PS1F_RUN / PS1F_OUT (e.g. calib_ps1_full_v4, external/ps1_dr2_cal_full_v4)')
RUN.mkdir(parents=True, exist_ok=True)
KIND = 'M3ri'
CVCOLS = ['detectID', 'objID', 'fieldID', 'run', 'source_id', 'filt', 'm', 'sig_c', 'gxx', 'gyy', 'bp_rp', 'dx', 'dy', 'rx', 'ry', 'vp', 'kind']
log = lambda s: print(f'[{time.strftime("%m-%d %H:%M:%S")}] {s}', flush=True)
tag = lambda ra, de: f'{ra:07.2f}_{de:+06.2f}'

def universe():
    f = os.environ.get('PS1F_TILES')
    lists = [Path(f)] if f else [IN / 'full_tiles.txt', IN / 'pilot_tiles.txt']
    T = []
    for p in lists:
        for l in open(p):
            if l.strip(): T.append(tuple(map(float, l.split()[:2])))
    T = list(dict.fromkeys(T))
    have = [t for t in T if (IN / f'tile_{tag(*t)}.parquet').exists()]
    miss = [tag(*t) for t in T if t not in have]
    return have, miss

def stage_index():
    T, miss = universe()
    log(f'index: {len(T)} tiles present, {len(miss)} missing (coverage gap, never filled): {miss}')
    rows, objs = [], []
    for i, t in enumerate(T):
        I = pd.read_parquet(IN / f'img_{tag(*t)}.parquet', columns=['imageID', 'frameID', 'raBore', 'decBore'])
        rows.append(I.assign(ti=i))
        o = pd.read_parquet(IN / f'obj_{tag(*t)}.parquet', columns=['objID'])
        objs.append(o.assign(ti=i))
        if (i + 1) % 500 == 0: log(f'  index {i + 1}/{len(T)}')
    I = pd.concat(rows, ignore_index=True); I['imageID'] = I.imageID.astype(np.int64); I['frameID'] = I.frameID.astype(np.int64)
    O = pd.concat(objs, ignore_index=True); O['objID'] = O.objID.astype(np.int64)
    canon = O.groupby('objID').ti.min()                       # first tile (run order) listing the object
    F = I.groupby('frameID').agg(raBore=('raBore', 'first'), decBore=('decBore', 'first'), n_tiles=('ti', 'nunique'), n_images=('imageID', 'nunique'))
    FT = I[['frameID', 'ti']].drop_duplicates()
    pd.DataFrame(dict(ti=range(len(T)), ra0=[t[0] for t in T], de0=[t[1] for t in T])).to_parquet(RUN / 'tiles.parquet', index=False)
    F.reset_index().to_parquet(RUN / 'frames.parquet', index=False); FT.to_parquet(RUN / 'frame_tiles.parquet', index=False)
    canon.rename('canon_ti').reset_index().to_parquet(RUN / 'canon.parquet', index=False)
    json.dump(dict(tiles=len(T), missing=miss), open(RUN / 'universe.json', 'w'), indent=1)
    log(f'index: {len(F)} exposures, {I.imageID.nunique()} images, {len(canon)} objects ({int((O.groupby("objID").size() > 1).sum())} listed in > 1 tile); '
        f'tiles per exposure q50 {F.n_tiles.median():.0f} q99 {F.n_tiles.quantile(0.99):.0f} max {F.n_tiles.max()}')

def load_set(owned):
    T = pd.read_parquet(RUN / 'tiles.parquet'); FT = pd.read_parquet(RUN / 'frame_tiles.parquet')
    core = set(FT[FT.frameID.isin(owned)].ti)
    c = T[T.ti.isin(core)]; ring = set()
    for _, r in c.iterrows():                                   # one ring of neighbour tiles (calibrator uniqueness cuts)
        ring |= set(T[(np.abs(T.ra0 - r.ra0) <= 0.5 + 1e-9) & (np.abs(T.de0 - r.de0) <= 0.5 + 1e-9)].ti)
    ts = sorted(core | ring)
    return [IN / f'tile_{tag(r.ra0, r.de0)}.parquet' for r in T.set_index('ti').loc[ts].reset_index().itertuples()], len(core)

def stage_plan(n):
    """n > 0 (integer): boresight-RA quantiles (equal exposure counts).  n < 0: 2-D boresight grid of step |n| deg (Dec rows, RA
    columns of |n| / cos(dec) deg): the stream band is wide in Dec at fixed RA, so RA strips load ~300 tiles (~25 GB)."""
    F = pd.read_parquet(RUN / 'frames.parquet').sort_values('raBore')
    if n > 0:
        F['chunk'] = np.minimum((np.arange(len(F)) * n) // len(F), n - 1)
    else:
        s = -n; r = np.floor(F.decBore / s); c = np.floor(F.raBore * np.cos(np.radians((r + 0.5) * s)) / s)
        F['chunk'] = pd.factorize(pd.Series(list(zip(r, c))).astype(str), sort=True)[0]
        n = int(F.chunk.max()) + 1
    F[['frameID', 'chunk', 'raBore', 'decBore']].to_parquet(RUN / 'plan.parquet', index=False)
    for k in range(n):
        own = F[F.chunk == k].frameID.values; fs, nc = load_set(own)
        log(f'plan chunk {k}: {len(own)} exposures, boresight RA {F[F.chunk == k].raBore.min():.2f}-{F[F.chunk == k].raBore.max():.2f}; '
            f'load {len(fs)} tiles ({nc} touched by owned exposures)')

def chunk_data(k, keep_owned=False):
    """Loaded detections of the chunk and its calibrators.  Memory: calibrators() is given only the rows its own first cuts keep
    (usable, psfFlux > 0, 14.5 < m < 21: identical result, it applies exactly these cuts first); keep_owned returns the owned
    exposures' detections (apply), else None (cv)."""
    P = pd.read_parquet(RUN / 'plan.parquet'); own = set(P[P.chunk == k].frameID)
    fs, nc = load_set(own)
    D = CP.load(fs); D['frameID'] = D.frameID.astype(np.int64); n = len(D)
    with np.errstate(divide='ignore', invalid='ignore'):
        m = -2.5 * np.log10(D.psfFlux.values / 3631.0)
    pre = CP.usable(D) & (D.psfFlux.values > 0) & (m > 14.5) & (m < 21)
    S = CP.calibrators(D[pre])                                 # on everything loaded (uniqueness cuts see the neighbours)
    D = D[D.frameID.isin(own)].reset_index(drop=True) if keep_owned else None
    log(f'chunk {k}: {len(fs)} tiles loaded ({nc} core), {n} detections, {len(own)} owned exposures; '
        f'{len(S)} calibrator detections, owned {int(S.run.isin(own).sum())}')
    return D, S, own

def fit(T, kind, s0):
    """calib_ps1.fit_model, except that an EMPTY training set (a small edge chunk whose exposures have no calibrator in a fold) returns
    the empty model: in the single global fit those exposures get no image fit and no colour slope either (their rows are not
    predicted), so this is the exact equivalent; calib_ps1.fit_model itself fails on an empty table (einsum on a (0,) array)."""
    if kind != 'M0' and len(T) == 0: return dict(kind=kind, P={}, runk={}, s0=s0, n_clip=0)
    return CP.fit_model(T, kind, s0)

def pred(M, D):
    if len(D) == 0: z = np.zeros(0); return z, z, z
    return CP.predict(M, D)

def stage_cv(k):
    _, S, own = chunk_data(k)
    T = S[S.fit & S.run.isin(own)].reset_index(drop=True); out = []
    for kind in CP.MODELS:
        for f in (0, 1):
            M = fit(T[T.fold != f].reset_index(drop=True), kind, CP.S0)
            H = T[T.fold == f]; px, py, vp = pred(M, H)
            out.append(H.assign(rx=H.dx - px, ry=H.dy - py, vp=vp, kind=kind))
        log(f'chunk {k} cv {kind}: {np.isfinite(out[-1].rx).mean():.3f} of fold-1 held-out rows predicted')
    A = pd.concat(out, ignore_index=True); A = A[np.isfinite(A.rx)]
    nk = A.groupby('detectID').kind.transform('nunique'); A = A[nk == len(CP.MODELS)]          # rows every model predicts (per detection)
    A[CVCOLS].to_parquet(RUN / f'cv_chunk{k:02d}.parquet', index=False)
    log(f'chunk {k} cv: {len(A)} residual rows written')

def cv_rows(kind=None, cols=None):
    fs = sorted(RUN.glob('cv_chunk*.parquet'))
    filt = [('kind', '==', kind)] if kind else None
    return pd.concat([pd.read_parquet(f, columns=cols, filters=filt) for f in fs], ignore_index=True)

def fit_errors_fast(r, sc2, g2, vp):
    """calib_sdss.fit_errors with the masked arrays extracted once per minimisation instead of at every likelihood evaluation
    (11-02: ~14M rows per filter on the full area).  Same elementwise operations on the same arrays in the same order -> identical
    values, hence an identical Nelder-Mead path and result (verified on the pilot regression: cv_scores identical to the old code)."""
    from scipy.optimize import minimize
    def make(m):
        R2, S2, G2, V2 = r[m] ** 2, sc2[m], g2[m], vp[m]; V = np.empty_like(S2); T = np.empty_like(S2)
        def nll(p):      # in place, same operations in the same order as a * a * sc2 + f * f + g2 + vp; r^2 / var + log(var)
            a, f = np.exp(p); np.multiply(a * a, S2, out=V); np.add(V, f * f, out=V); np.add(V, G2, out=V); np.add(V, V2, out=V)
            np.divide(R2, V, out=T); np.log(V, out=V); np.add(T, V, out=T); return 0.5 * np.sum(T)
        return nll
    m = np.isfinite(r); p = minimize(make(m), np.log([1.0, 20.0]), method='Nelder-Mead').x
    a, f = np.exp(p); z = r / np.sqrt(a * a * sc2 + f * f + g2 + vp); m &= np.abs(z) < 5
    nll = make(m); p = minimize(nll, p, method='Nelder-Mead').x; a, f = np.exp(p)
    return a, f, m, nll(p)

def fit_error_model_fast(C, P):
    """calib_ps1.fit_error_model with the masked arrays extracted once per minimisation and the likelihood evaluated in place
    (11-02: ~30M rows per filter on the full area; per-evaluation fancy indexing made the kernel page-fault for hours).  The
    elementwise operations and their order are those of the original ((a a) sc2 + (k f) f + ex; r^2 / var + log var), so every
    likelihood value, the Nelder-Mead path and the result are identical (verified on the pilot regression: apply_summary identical)."""
    from scipy.optimize import minimize
    r = np.r_[C.rx, C.ry, P.ddx, P.ddy]; sc2 = np.r_[C.sig_c ** 2, C.sig_c ** 2, P.sc2, P.sc2]
    k = np.r_[np.ones(2 * len(C)), 2 * np.ones(2 * len(P))]; ex = np.r_[C.gxx + C.vp, C.gyy + C.vp, P.vp, P.vp]
    def make(m):
        R2, S2, K, EX = r[m] ** 2, sc2[m], k[m], ex[m]; V = np.empty_like(S2); T = np.empty_like(S2)
        def nll(p):
            a, f = np.exp(p); np.multiply(a * a, S2, out=V); np.multiply(K, f, out=T); np.multiply(T, f, out=T)
            np.add(V, T, out=V); np.add(V, EX, out=V); np.divide(R2, V, out=T); np.log(V, out=V); np.add(T, V, out=T)
            return 0.5 * np.sum(T)
        return nll
    m = np.isfinite(r); p = minimize(make(m), np.log([1.0, 8.0]), method='Nelder-Mead').x
    a, f = np.exp(p); m &= np.abs(r / np.sqrt(a * a * sc2 + k * f * f + ex)) < 5
    p = minimize(make(m), p, method='Nelder-Mead').x; return tuple(np.exp(p))

AGGCOLS = ['fieldID', 'filt', 'm', 'sig_c', 'gxx', 'gyy', 'bp_rp', 'rx', 'ry', 'vp', 'kind']

def stage_cvagg(kinds=None):
    """calib_ps1.cv aggregation (scores per model x filter, mag bins, colour bins) on the union of the chunks' residuals, one model per
    process (11-02: parallel parts RUN/cvagg_parts/<model>_*.csv; stage cvmerge writes the standard files)."""
    s0 = CP.S0; cbins = [0.3, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.5]; mad = CP.mad
    PD = RUN / 'cvagg_parts'; PD.mkdir(exist_ok=True)
    for kind in (kinds or CP.MODELS):
        sc, mb = [], []
        A = cv_rows(kind, AGGCOLS)
        for fl in 'grizy':
            R = A[A.filt == fl]
            r = np.r_[R.rx.values, R.ry.values]; sc2 = np.r_[R.sig_c.values, R.sig_c.values] ** 2
            g2 = np.r_[R.gxx.values, R.gyy.values]; vp = np.r_[R.vp.values, R.vp.values]
            a, f, m, L = fit_errors_fast(r, sc2, g2, vp); z = r / np.sqrt(a * a * sc2 + f * f + g2 + vp)
            b = (R.m < 18.5).values
            sc.append(dict(model=kind, filt=fl, n_det=len(R), n_images=R.fieldID.nunique(), a=a, floor_mas=f, nll=L,
                           chi2dof=np.mean(z[m] ** 2), clipped=1 - m.mean(), mean_rx=R.rx.mean(), mean_ry=R.ry.mean(),
                           mad_bright_x=mad(R.rx[b]), mad_bright_y=mad(R.ry[b])))
            for lo, hi in zip(CP.MAGB[:-1], CP.MAGB[1:]):
                s = ((R.m >= lo) & (R.m < hi)).values
                if s.sum() < 20: continue
                mb.append(dict(model=kind, filt=fl, m_lo=lo, m_hi=hi, n=int(s.sum()), sig_c=np.median(R.sig_c[s]),
                               gaia=np.median(np.sqrt(0.5 * (R.gxx[s] + R.gyy[s]))), pred=np.median(np.sqrt(R.vp[s])),
                               med_rx=np.median(R.rx[s]), med_ry=np.median(R.ry[s]), mad_x=mad(R.rx[s]), mad_y=mad(R.ry[s])))
        cb = A[np.isfinite(A.bp_rp) & (A.m < 20)].assign(cb=lambda d: pd.cut(d.bp_rp, cbins))
        cb = cb.groupby(['kind', 'filt', 'cb'], observed=True).agg(n=('rx', 'size'), med_rx=('rx', 'median'), med_ry=('ry', 'median'),
                                                                    e=('rx', lambda x: 1.2533 * mad(x) / np.sqrt(len(x)))).reset_index()
        cb['cb'] = cb.cb.astype(str)
        pd.DataFrame(sc).to_csv(PD / f'{kind}_scores.csv', index=False); pd.DataFrame(mb).to_csv(PD / f'{kind}_magbins.csv', index=False)
        cb.to_csv(PD / f'{kind}_colourbins.csv', index=False)
        log(f'cvagg {kind}: {len(A)} rows; floors ' + ', '.join(f'{r_["filt"]} {r_["floor_mas"]:.2f}' for r_ in sc))
        del A
        if kind == KIND:
            s0w = float(np.median([r_['floor_mas'] for r_ in sc]))
            json.dump(dict(s0w=s0w, kind=KIND), open(RUN / 'weights.json', 'w')); log(f'cvagg: weights floor s0w = {s0w:.4f} mas')

def stage_cvmerge():
    """Standard cv_scores / cv_magbins / cv_colourbins from the parts, model order of calib_ps1.MODELS; models without a part are
    listed as skipped (dnll_vs_best is then relative to the best AVAILABLE model per filter)."""
    s0 = CP.S0; PD = RUN / 'cvagg_parts'
    have = [k for k in CP.MODELS if (PD / f'{k}_scores.csv').exists()]; skipped = [k for k in CP.MODELS if k not in have]
    sc = pd.concat([pd.read_csv(PD / f'{k}_scores.csv', float_precision='round_trip') for k in have], ignore_index=True)
    sc['dnll_vs_best'] = sc.nll - sc.groupby('filt').nll.transform('min')
    sc.to_csv(RUN / f'cv_scores_s0{s0:g}.csv', index=False)
    pd.concat([pd.read_csv(PD / f'{k}_magbins.csv', float_precision='round_trip') for k in have], ignore_index=True).to_csv(RUN / f'cv_magbins_s0{s0:g}.csv', index=False)
    pd.concat([pd.read_csv(PD / f'{k}_colourbins.csv', float_precision='round_trip') for k in have], ignore_index=True).to_csv(RUN / f'cv_colourbins_s0{s0:g}.csv', index=False)
    json.dump(dict(models=have, skipped=skipped), open(RUN / 'cv_models.json', 'w'))
    print(sc.to_string(index=False, float_format=lambda x: f'{x:.3f}'), flush=True); log(f'cvmerge: models {have}; skipped {skipped}')

APPLY_KEEP = ['objID', 'detectID', 'imageID', 'frameID', 'ccdID', 'filterID', 'filt', 'epoch', 'm', 'psfFlux', 'psfFluxErr', 'airMass',
              'expTime', 'psfQfPerfect', 'psfChiSq', 'extNSigma', 'infoFlag', 'infoFlag2', 'infoFlag3', 'sig_c', 'ra', 'dec',
              'ra_cal', 'dec_cal', 'dx_cal', 'dy_cal', 'var_pred', 'n_cal_image', 'point']

def stage_apply(k):
    s0w = json.load(open(RUN / 'weights.json'))['s0w']
    D, S, own = chunk_data(k, keep_owned=True)
    So = S[S.run.isin(own)].reset_index(drop=True); del S
    M = fit(So[So.fit].reset_index(drop=True), KIND, s0w)
    ncal = So[So.fit].groupby('fieldID').size()
    log(f'chunk {k} apply {KIND}: weights floor {s0w:.2f} mas; {len(M["P"])} images fitted, {len(M["runk"])} exposures, {M["n_clip"]} calibrators clipped')
    tot = dict(rows=len(D)); D = D[CP.usable(D)]; tot['usable'] = len(D)
    D = CP.prep(D.reset_index(drop=True)); px, py, vp = pred(M, D); ok = np.isfinite(px) & np.isfinite(py)
    D = D[ok].copy(); px, py, vp = px[ok], py[ok], vp[ok]; tot['out'] = len(D)
    cosd = np.cos(np.radians(D.dec.values))
    D['ra_cal'] = D.ra.values - px / CP.MAS / cosd; D['dec_cal'] = D.dec.values - py / CP.MAS
    D['dx_cal'] = px; D['dy_cal'] = py; D['var_pred'] = vp
    D['n_cal_image'] = ncal.reindex(D.fieldID.values).fillna(0).astype(int).values
    canon = pd.read_parquet(RUN / 'canon.parquet').set_index('objID').canon_ti
    D['canon_ti'] = canon.reindex(D.objID.astype(np.int64).values).values
    if D.canon_ti.isna().any(): raise RuntimeError(f'chunk {k}: {int(D.canon_ti.isna().sum())} detections of objects without a tile')
    od = RUN / 'apply' / f'chunk{k:02d}'
    if od.exists(): shutil.rmtree(od)
    od.mkdir(parents=True)
    for ti, ix in D.groupby('canon_ti').indices.items():
        D.iloc[ix][APPLY_KEEP].to_parquet(od / f'ct{int(ti):05d}.parquet', index=False)
    H = So[~So.fit].reset_index(drop=True); px, py, vp = pred(M, H); H = H.assign(rx=H.dx - px, ry=H.dy - py, vp=vp); H = H[np.isfinite(H.rx)]
    H.to_parquet(RUN / f'heldout_chunk{k:02d}.parquet', index=False)
    if M['runk']:
        nc = len(next(iter(M['runk'].values()))[0])
        pd.DataFrame([(r_, *np.r_[k_[0], k_[1]]) for r_, k_ in M['runk'].items()],
                     columns=['frameID'] + [f'kx{i}' for i in range(nc)] + [f'ky{i}' for i in range(nc)]).to_csv(RUN / f'frame_colour_chunk{k:02d}.csv', index=False)
    json.dump(dict(chunk=k, n_images=len(M['P']), n_exposures=len(M['runk']), n_clip=M['n_clip'], **tot), open(RUN / f'apply_chunk{k:02d}.json', 'w'))
    log(f'chunk {k} apply: {tot["out"]} calibrated detections of {tot["usable"]} usable ({tot["rows"]} of owned exposures); {len(H)} held-out Gaia rows')

def canon_groups():
    out = {}
    for f in sorted(RUN.glob('apply/chunk*/ct*.parquet')):
        out.setdefault(f.name, []).append(f)
    return out

def pairs_all():
    P = []
    for i, (name, fs) in enumerate(sorted(canon_groups().items())):
        D = pd.concat([pd.read_parquet(f, columns=['objID', 'filterID', 'epoch', 'ra_cal', 'dec_cal', 'sig_c', 'var_pred', 'm', 'filt', 'point', 'detectID'])
                       for f in fs], ignore_index=True)
        if D.detectID.duplicated().any(): raise RuntimeError(f'{name}: {int(D.detectID.duplicated().sum())} detections calibrated twice')
        P.append(CP.repeat_pairs(D))
    return pd.concat(P, ignore_index=True)

def stage_errors():
    C = cv_rows(KIND); P = pairs_all(); P.to_parquet(RUN / 'repeat_pairs.parquet', index=False)
    log(f'errors: {len(C)} M3ri CV rows, {len(P)} repeat pairs ({int(P.point.sum())} point)')
    E = {}
    for fl in 'grizy':
        E[fl] = fit_error_model_fast(C[C.filt == fl], P[(P.half == 0) & (P.filt == fl) & P.point])
        log(f'error model {fl}: a = {E[fl][0]:.3f}, f = {E[fl][1]:.2f} mas (CV rows {int((C.filt == fl).sum())}, point-source pairs half 0 '
            f'{int(((P.half == 0) & (P.filt == fl) & P.point).sum())})')
    SC = {fl: CP.mag_scale(C[C.filt == fl], P[(P.half == 0) & (P.filt == fl) & P.point], *E[fl]) for fl in 'grizy'}
    for fl in 'grizy': log(f'magnitude scale {fl}: ' + ', '.join(f'{c:.2f}:{v:.2f}' for c, v in zip(*SC[fl])))
    smag = lambda fl, m: np.interp(m, SC[fl][0], SC[fl][1])
    del C                                                   # 11-02 v4 (memory only, <= 12 GB): the CV rows are not used below
    H = pd.concat([pd.read_parquet(f) for f in sorted(RUN.glob('heldout_chunk*.parquet'))], ignore_index=True)
    rows = []; mad = CP.mad
    for fl in 'grizy':                                      # calib_ps1.apply validation, verbatim logic
        a, f = E[fl]; Hf = H[H.filt == fl]
        for lo, hi in zip(CP.MAGB[:-1], CP.MAGB[1:]):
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
    json.dump({fl: [SC[fl][0].tolist(), SC[fl][1].tolist()] for fl in 'grizy'}, open(RUN / 'mag_scale_full.json', 'w'))   # full precision (the CSV's JSON is rounded)
    V = pd.DataFrame(rows); V.to_csv(RUN / 'validation.csv', index=False)
    print(V.to_string(index=False, float_format=lambda x: f'{x:.3f}'), flush=True)
    s0w = json.load(open(RUN / 'weights.json'))['s0w']
    J = [json.load(open(f)) for f in sorted(RUN.glob('apply_chunk*.json'))]
    tot = {c: sum(j[c] for j in J) for c in ('rows', 'usable', 'out')}
    pd.DataFrame([dict(kind=KIND, filt=fl, a=E[fl][0], floor_mas=E[fl][1], mag_scale=json.dumps(dict(zip(SC[fl][0].round(2).tolist(), SC[fl][1].round(4).tolist()))),
                       weights_floor=s0w, n_images=sum(j['n_images'] for j in J), n_exposures=sum(j['n_exposures'] for j in J), **tot)
                  for fl in 'grizy']).to_csv(RUN / 'apply_summary.csv', index=False)
    H.to_parquet(RUN / 'heldout_residuals.parquet', index=False)
    pd.concat([pd.read_csv(f) for f in sorted(RUN.glob('frame_colour_chunk*.csv'))], ignore_index=True).to_csv(RUN / 'frame_colour.csv', index=False)

def stage_write():
    A = pd.read_csv(RUN / 'apply_summary.csv').set_index('filt')
    E = {fl: (r.a, r.floor_mas) for fl, r in A.iterrows()}
    SC = {fl: (np.array(v[0]), np.array(v[1])) for fl, v in json.load(open(RUN / 'mag_scale_full.json')).items()}   # as calib_ps1.apply: unrounded s(m)
    stg = RUN / 'stage_write'
    if stg.exists(): shutil.rmtree(stg)
    stg.mkdir(); n = 0
    groups = sorted(canon_groups().items())
    for i, (name, fs) in enumerate(groups):
        D = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
        a_ = D.filt.map({k: v[0] for k, v in E.items()}).values; f_ = D.filt.map({k: v[1] for k, v in E.items()}).values
        s_ = np.ones(len(D))
        for fl in 'grizy':
            k = (D.filt == fl).values; s_[k] = np.interp(D.m.values[k], *SC[fl])
        D['cxx'] = s_ ** 2 * (a_ ** 2 * D.sig_c ** 2 + f_ ** 2) + D.var_pred; D['cyy'] = D.cxx; D['cxy'] = 0.0
        t0 = (np.floor(D.ra_cal * 2) / 2).values; t1 = (np.floor(D.dec_cal * 2) / 2).values     # re-tile on the calibrated position
        for (a, b), ix in D.groupby([t0, t1]).indices.items():
            d = stg / tag(a, b); d.mkdir(exist_ok=True); D.iloc[ix][CP_KEEP].to_parquet(d / f'{name}', index=False)
        n += len(D)
        if (i + 1) % 250 == 0: log(f'write {i + 1}/{len(groups)} canonical tiles, {n} detections')
    if OUT.exists(): raise RuntimeError(f'{OUT} exists: move it aside first (never overwritten in place)')
    OUT.mkdir(parents=True); m = 0
    for d in sorted(stg.iterdir()):
        X = pd.concat([pd.read_parquet(f) for f in sorted(d.iterdir())], ignore_index=True)
        X.to_parquet(OUT / f'tile_{d.name}.parquet', index=False); m += len(X)
    shutil.rmtree(stg)
    if m != n: raise RuntimeError(f'write: {m} rows out vs {n} in')
    log(f'write: {m} calibrated detections -> {len(list(OUT.glob("tile_*.parquet")))} tiles in {OUT}')

CP_KEEP = ['objID', 'detectID', 'imageID', 'frameID', 'ccdID', 'filterID', 'filt', 'epoch', 'm', 'psfFlux', 'psfFluxErr', 'airMass',
           'expTime', 'psfQfPerfect', 'psfChiSq', 'extNSigma', 'infoFlag', 'infoFlag2', 'infoFlag3', 'sig_c', 'ra', 'dec',
           'ra_cal', 'dec_cal', 'dx_cal', 'dy_cal', 'var_pred', 'cxx', 'cyy', 'cxy', 'n_cal_image', 'point']   # = calib_ps1.apply keep

def stage_season():
    """ps1_season_cov.py and ps1_season_model.py, unchanged except their directory (calib_ps1 -> RUN)."""
    for s in ('ps1_season_cov.py', 'ps1_season_model.py'):
        src = open(Path(__file__).parent / s).read()
        old = "Q = GD1_DIR / 'calib_ps1'"
        if src.count(old) != 1: raise RuntimeError(f'{s}: directory line not found exactly once')
        src = src.replace(old, f"Q = Path({str(RUN)!r})")
        exec(compile(src, s, 'exec'), {'__name__': '__main__', '__file__': str(Path(__file__).parent / s)})
    m = json.load(open(RUN / 'season_model.json')); m['source'] = f'season_cov.csv (held-out Gaia stars, PS1 full area, {RUN.name})'
    json.dump(m, open(RUN / 'season_model.json', 'w'), indent=1)

if __name__ == '__main__':
    st = sys.argv[1]; t0 = time.time()
    if st == 'index': stage_index()
    elif st == 'plan': stage_plan(int(sys.argv[2]))
    elif st == 'cv': stage_cv(int(sys.argv[2]))
    elif st == 'cvagg': stage_cvagg(sys.argv[2:] or None)
    elif st == 'cvmerge': stage_cvmerge()
    elif st == 'apply': stage_apply(int(sys.argv[2]))
    elif st == 'errors': stage_errors()
    elif st == 'write': stage_write()
    elif st == 'season': stage_season()
    else: raise SystemExit(f'unknown stage {st}')
    log(f'{st} done {time.time() - t0:.0f}s')
