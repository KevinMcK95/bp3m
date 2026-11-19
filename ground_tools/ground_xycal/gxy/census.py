#!/usr/bin/env python3
"""11-10 model-independent residual census (user: "figure out model independent versions of the calibration to understand how things
change as a function of crowding and magnitude and colour (eg atmospheric refraction and turbulence)").

Input: stage A's HELD-OUT residuals (fields/<survey>/<F>/p2a/cv_rows.parquet; Rubin: full_xy/<F>/gxy_p2a/): every row's residual comes
from a per-(visit, detector) fit on the OTHER star folds, so no pooled instrument / DCR / turbulence model enters.  Arms used:
  srvaff  the survey's own WCS + a per-VD affine (the GD-1-style recalibration),
  xy1     pixel x,y -> sky, per-VD affine (too low for PS1: the GPC1 OTA needs a quadratic, xy1 excess 110-140 mas in every PS1 field),
  xy2     per-VD quadratic, xy3 per-VD cubic;
none has a DCR term, so DCR, magnitude and crowding effects stay in the residuals and are MEASURED here, not fitted.
Residuals are projected on the zenith (z, positive toward the zenith, q = parallactic angle) and the perpendicular (p) direction.

Covariates per row: survey magnitude, colour c (the survey colour stage A uses for DCR), tan z, seeing (img.parquet), Gaia n10 (ALL Gaia
sources within 10 arcsec, from the field's big Gaia table -- Gaia's own crowding, never survey neighbours), |b|.
Statistics per bin (per survey x band x arm x component): n rows, n stars, median residual (robust bias) with error
1.2533 sigma_rob / sqrt(n_stars) (rows of one star are correlated, so n_stars, not n rows), robust excess sqrt(max(0, MAD^2 - median v))
and the ML excess (s >= 0 with <r^2 / (v + s^2)> = 1, as p2a.metrics), v = the arm's held-out model variance (stage A vz / vp columns,
written since 11-10; older cv_rows without them are skipped and listed).  Clipped rows (stage A's 5-sigma iterations) are KEPT in the
census by default -- they are part of the effect being measured -- and the fraction clipped is reported per bin.
Rows are subsampled per field by STAR (crc32(source_id) mod 1000 < 1000 * frac, frac set so a field gives <= MAX_ROWS rows).
Output: <ROOT>/census/<survey>/census_<tag>.csv (+ fields used / skipped) ; figures by census_fig.py.
Usage: census.py <survey> [tag] [field ...]   (no fields = every field with a stage A cv_rows.parquet)"""
import sys, os, json, time, zlib, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gxy import common as CM
from gxy.specs import SPECS
from scipy.spatial import cKDTree

ARMS = ('srvaff', 'xy1', 'xy2', 'xy3'); MAX_ROWS = int(os.environ.get('CENSUS_MAX_ROWS', 400000))
# 11-10 support cut (PS1 Garro_2 / Rubin_GC1 / Gran_2 diagnosis): a VD whose calibrators are few or cover a corner of the detector lets the
# held-out cubic extrapolate (4-7 of ~400 VDs per band, 50-100 stars in ~600 x 1400 px of 4800 x 4800, |r| up to 1e6 mas), which wrecks
# every mean-based statistic.  Census rows need a SUPPORTED VD: >= SUP_N calibrator rows and a span >= SUP_FRAC of the detector in x and y.
SUP_N = int(os.environ.get('CENSUS_SUP_N', 100)); SUP_FRAC = float(os.environ.get('CENSUS_SUP_FRAC', 0.5))
N10_EDGES = (0, 5, 15, 40, np.inf); N10_LAB = ('<5', '5-15', '15-40', '>=40')
TANZ_EDGES = (0, 0.3, 0.6, 1.0, 10.0)


def n10_all(f, sid):
    """Gaia all-source count within 10 arcsec (the star itself excluded) from the field's big Gaia table (every Gaia source of the box)."""
    G = pd.read_parquet(CM.ROOT / 'gaia_big' / f / 'gaia.parquet', columns=['source_id', 'ra', 'dec', 'b'])
    a, d = np.radians(G.ra.values), np.radians(G.dec.values); u = np.c_[np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]
    T = cKDTree(u); ix = pd.Index(G.source_id.values.astype(np.int64)).get_indexer(sid)
    if (ix < 0).any(): raise SystemExit(f'{f}: {(ix < 0).sum()} stage A stars not in the big Gaia table')
    r = 2 * np.sin(np.radians(10 / 3600) / 2)
    n = np.array([len(x) - 1 for x in T.query_ball_point(u[ix], r)], dtype=np.int32)
    return n, np.abs(G.b.values[ix])


def ptab(f):
    """provenance of the field's Gaia variant (11-10: stage A ran on variants built under different k_pos tables; recorded per field)"""
    try:
        m = json.load(open(CM.ROOT / 'gaia_big' / f / f'meta_{CM.gaia_model()}.json')); t = json.load(open(m['gaia_table'] + '.json'))
        pt = t.get('position_table', {}); return dict(gaia_variant_created=m.get('created'), kpos_sha=str(pt.get('sha256'))[:16], kpos_version=pt.get('version'))
    except Exception as e: return dict(kpos_sha=f'unknown ({type(e).__name__})')


def field_rows(sv, f):
    sp = SPECS[sv]; d = sp['root'] / f; p = d / ('gxy_p2a' if sv in ('rubin',) else 'p2a') / 'cv_rows.parquet'
    if not p.exists(): return None, 'no cv_rows'
    import pyarrow.parquet as pq; cols = pq.read_schema(p).names
    if 'xy1_vz' not in cols: return None, 'cv_rows without variance columns (stage A before 11-10)'
    want = ['visit', 'detector', 'band', 'source_id', 'gmag', 'c', 'tanz', 'q', 'mag', 'vgz', 'vgp']
    for a in ARMS: want += [f'{a}_r0', f'{a}_r1', f'{a}_vz', f'{a}_vp', f'{a}_clip']
    P = pd.read_parquet(p, columns=want + ['x', 'y'])
    I0 = pd.read_parquet(d / 'img.parquet', columns=['visit', 'detector', 'band', 'xSize', 'ySize'])
    V = P.groupby(['visit', 'detector', 'band']).agg(n=('x', 'size'), x0=('x', 'min'), x1=('x', 'max'), y0=('y', 'min'), y1=('y', 'max')).reset_index()
    V = V.merge(I0, on=['visit', 'detector', 'band'], how='left', validate='one_to_one')
    V['sup'] = (V.n >= SUP_N) & ((V.x1 - V.x0) >= SUP_FRAC * V.xSize) & ((V.y1 - V.y0) >= SUP_FRAC * V.ySize)
    P = P.merge(V[['visit', 'detector', 'band', 'sup']], on=['visit', 'detector', 'band'], how='left')
    n0, nvd0 = len(P), len(V); P = P[P.sup.values].reset_index(drop=True)
    sup_msg = f'support cut: {nvd0 - int(V.sup.sum())} of {nvd0} VDs, {n0 - len(P)} of {n0} rows dropped'
    us = np.unique(P.source_id.values.astype(np.int64)); h = np.array([zlib.crc32(str(s).encode()) % 1000 for s in us])
    frac = min(1.0, MAX_ROWS / max(len(P), 1)); keep = set(us[h < np.ceil(1000 * frac)])
    P = P[P.source_id.isin(keep)].reset_index(drop=True)
    I = pd.read_parquet(d / 'img.parquet', columns=['visit', 'detector', 'band', 'seeing'])
    P = P.merge(I, on=['visit', 'detector', 'band'], how='left', validate='many_to_one')
    sid = P.source_id.values.astype(np.int64); u, inv = np.unique(sid, return_inverse=True)
    n10, ab = n10_all(f, u); P['n10'] = n10[inv]; P['absb'] = ab[inv]
    zh = np.c_[np.sin(P.q.values), np.cos(P.q.values)]; ph = np.c_[np.cos(P.q.values), -np.sin(P.q.values)]
    out = P[['band', 'source_id', 'gmag', 'c', 'tanz', 'mag', 'seeing', 'n10', 'absb', 'vgz', 'vgp']].copy(); out['field'] = f
    for a in ARMS:
        R = P[[f'{a}_r0', f'{a}_r1']].values.astype(float)
        out[f'{a}_z'] = np.einsum('ni,ni->n', R, zh).astype(np.float32); out[f'{a}_p'] = np.einsum('ni,ni->n', R, ph).astype(np.float32)
        out[f'{a}_vz'] = P[f'{a}_vz'].values; out[f'{a}_vp'] = P[f'{a}_vp'].values; out[f'{a}_clip'] = P[f'{a}_clip'].values
    return out, f'{len(out)} rows ({frac:.3f} of stars); {sup_msg}'


def stats(r, v, sid, clip):
    ok = np.isfinite(r) & np.isfinite(v); r, v, sid, clip = r[ok], v[ok], sid[ok], clip[ok]
    n = len(r)
    if n < 30: return dict(n=n)
    ns = len(np.unique(sid)); med = float(np.median(r)); mad = 1.4826 * float(np.median(np.abs(r - med)))
    o = dict(n=n, n_star=ns, med=med, e_med=1.2533 * mad / np.sqrt(ns), sig_rob=mad, v_med=float(np.median(v)),
             ex_rob=float(np.sqrt(max(0.0, mad ** 2 - np.median(v)))), clip_frac=float(clip.mean()))
    g = lambda s2: np.mean(r ** 2 / (v + s2)) - 1
    if g(0.0) <= 0: o['ex_ml'] = 0.0
    else:
        lo, hi = -6.0, 8.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if g(10 ** mid) > 0: lo = mid
            else: hi = mid
        o['ex_ml'] = float(np.sqrt(10 ** hi))
    return o


def census(X):
    rows = []
    X = X.copy()
    X['mag_bin'] = np.floor(X.mag / 0.5) * 0.5 + 0.25
    X['c_bin'] = np.floor(X.c / 0.25) * 0.25 + 0.125
    X['tz_bin'] = pd.cut(X.tanz, TANZ_EDGES, right=False).astype(str)
    X['n10_bin'] = pd.cut(X.n10, N10_EDGES, right=False, labels=N10_LAB).astype(str)
    X['b_bin'] = np.where(X.absb < 10, '|b|<10', '|b|>=10')
    sq = X.groupby('band').seeing.transform(lambda s: pd.qcut(s.rank(method='first'), 3, labels=('good', 'mid', 'poor'))).astype(str)
    X['see_bin'] = sq
    axes = {'mag': ['mag_bin'], 'colour_tanz': ['c_bin', 'tz_bin'], 'n10': ['n10_bin'], 'n10_mag': ['n10_bin', 'mag_bin'],
            'seeing': ['see_bin'], 'seeing_mag': ['see_bin', 'mag_bin'], 'b_mag': ['b_bin', 'mag_bin'], 'all': []}
    for band, B in X.groupby('band'):
        for axis, keys in axes.items():
            groups = B.groupby(keys, observed=True) if keys else [((), B)]
            for k, S in groups:
                k = k if isinstance(k, tuple) else (k,)
                for a in ARMS:
                    for comp in ('z', 'p'):
                        o = stats(S[f'{a}_{comp}'].values.astype(float), S[f'{a}_v{comp}'].values.astype(float), S.source_id.values, S[f'{a}_clip'].values)
                        if o.get('n', 0) < 30: continue
                        rows.append(dict(band=band, axis=axis, **{kk: vv for kk, vv in zip(keys, k)}, arm=a, comp=comp,
                                         med_tanz=float(S.tanz.median()), med_c=float(S.c.median()), med_mag=float(S.mag.median()),
                                         med_vg=float(np.median(S[f'vg{comp}'])), **o))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    sv = sys.argv[1]; tag = sys.argv[2] if len(sys.argv) > 2 else time.strftime('%m%d')
    root = SPECS[sv]['root']; sub = 'gxy_p2a' if sv == 'rubin' else 'p2a'
    fields = sys.argv[3:] or sorted(p.parent.parent.name for p in root.glob(f'*/{sub}/cv_rows.parquet'))
    od = CM.ROOT / 'census' / sv; od.mkdir(parents=True, exist_ok=True)
    parts, log = [], []
    for i, f in enumerate(fields):
        t0 = time.time()
        try: P, msg = field_rows(sv, f)
        except SystemExit as e: P, msg = None, f'ERROR {e}'
        log.append(dict(field=f, used=P is not None, msg=msg, **ptab(f))); CM.log(f'[{i + 1}/{len(fields)}] {sv} {f}: {msg} ({time.time() - t0:.0f} s)')
        if P is not None: parts.append(P)
    pd.DataFrame(log).to_csv(od / f'census_{tag}_fields.csv', index=False)
    if not parts: raise SystemExit(f'{sv}: no field with census-ready stage A rows')
    X = pd.concat(parts, ignore_index=True); X.to_parquet(od / f'census_{tag}_rows.parquet', index=False)
    C = census(X); C.to_csv(od / f'census_{tag}.csv', index=False)
    CM.log(f'{sv}: census {tag}: {len(parts)} of {len(fields)} fields, {len(X):,} rows, {X.source_id.nunique():,} stars -> {od}/census_{tag}.csv')
