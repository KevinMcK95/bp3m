"""Survey-neutral helpers for the ground x, y calibration (DESIGN.md).  Geometry (gnomonic, site-dependent parallactic angle and
zenith distance), Earth barycentric positions, Gaia at an epoch (full 5D: Rubin extract_xy.propagate, imported unchanged), field
Gaia tables (the Rubin extraction's gaia.parquet: one Gaia model for every survey), Gaia matching, linking checks, colours."""
import os, sys, json, math, time, numpy as np, pandas as pd
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .gt_paths import data_root, work_root, lib_dir   # ground_tools/common/paths.py
ROOT = work_root('ground_xycal'); FIELDS = ROOT / 'fields'          # outputs: $GROUND_WORK_ROOT/ground_xycal (was kmckinnon's ground_xycal)
RUBIN = data_root('Rubin', 'LSST'); FULL_XY = RUBIN / 'full_xy'; FULL_DET = RUBIN / 'full_det'
GS = RUBIN / 'ground_surveys'
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'rubin_xy'))   # ground_tools/rubin_xy: extract_xy, p2a_vd_cv, rubin_resid, make_tiles (copies of the Rubin calib_explore code)
import extract_xy as EX                                    # propagate (5D), MAS, T2016 -- imported, never copied
MAS = EX.MAS
log = lambda *a: print(time.strftime('%m-%d %H:%M:%S'), *a, flush=True)


def gnom(ra, dec, ra0, dec0):
    """gnomonic (xi, eta) [mas] about (ra0, dec0) [deg]; identical to rubin_resid.gnom."""
    a, d, a0, d0 = map(np.radians, (ra, dec, ra0, dec0))
    c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    return (np.degrees(np.cos(d) * np.sin(a - a0) / c) * MAS,
            np.degrees((np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / c) * MAS)


def alt_geometry(ra, dec, mjd, lat_deg, lon_deg):
    """parallactic angle q [rad] (zenith direction, E of N: zhat = (sin q, cos q) in (xi, eta), as rubin_resid.parallactic), hour angle
    [h], zenith distance [deg] at a site; ra / dec / mjd scalars or arrays (UTC MJD)."""
    from astropy.time import Time
    lst = Time(np.atleast_1d(mjd), format='mjd', scale='utc').sidereal_time('apparent', longitude=lon_deg).deg
    H = np.radians(lst - np.atleast_1d(ra)); d = np.radians(np.atleast_1d(dec)); phi = np.radians(lat_deg)
    q = np.arctan2(np.sin(H), np.tan(phi) * np.cos(d) - np.sin(d) * np.cos(H))
    cz = np.sin(phi) * np.sin(d) + np.cos(phi) * np.cos(d) * np.cos(H)
    return q, np.degrees(H) / 15, np.degrees(np.arccos(np.clip(cz, -1, 1)))


def earth_xyz(mjd):
    """barycentric Earth [AU] at TAI MJD values (array) -> (n, 3); as extract_xy (scale tai)."""
    from astropy.time import Time
    from astropy.coordinates import get_body_barycentric
    return get_body_barycentric('earth', Time(np.atleast_1d(mjd), format='mjd', scale='tai')).xyz.to_value('AU').T


def field_query(f):
    """Rubin complete-detector footprint of field f (centre, query radius r + 0.35 deg) = the ground-survey tile footprint."""
    j = json.load(open(FULL_DET / f / 'query.json')); return float(j['ra']), float(j['dec']), float(j['query_radius_deg'])


def gaia_model():
    """11-07: the Gaia systematics model of the gxy run (env GXY_GAIA_MODEL; unset = v3real3, the 11-06 tables)."""
    import os
    return os.environ.get('GXY_GAIA_MODEL', 'v3real3')


def gaia_modes_on():
    """11-07: Gaia field modes in stage B (env GXY_GAIA_MODES=1): K shared N(0, 1) coefficients per field, M shift and R remainder."""
    import os
    return os.environ.get('GXY_GAIA_MODES', '0') == '1'


def gaia_tag():
    """arm suffix of the Gaia model ('' for v3real3; v3real4c -> '_g4c', v3real3_x -> '_g3_x') + 'fm' with the field modes.
    GXY_GAIA_TAG (11-07): extra letters after the model tag for a table rebuilt with a new bp3m position/noise table under the same model
    name (e.g. 'R' = kpos_hst_real4c.json with the RUWE nodes -> '_g4cR'), so the earlier arms' outputs are not overwritten."""
    m = gaia_model(); tag = '' if m == 'v3real3' else '_g' + m.replace('v3real', '') + os.environ.get('GXY_GAIA_TAG', '')
    return (tag or '_g3') + 'fm' if gaia_modes_on() else tag


def field_modes_path(f):
    """the field-mode npz of field f for the run's Gaia model (gaia_big meta.json / meta_<model>.json); hard error if not built."""
    m = gaia_model(); d = ROOT / 'gaia_big' / f
    mp = d / ('meta.json' if m == 'v3real3' else f'meta_{m}.json')
    if not mp.exists(): raise SystemExit(f'{f}: {mp.name} missing (gaia_big)')
    p = json.load(open(mp)).get('field_modes')
    if not p: raise SystemExit(f'{f}: field modes for {m} not built ({json.load(open(mp)).get("field_modes_error")})')
    return Path(p)


def gaia_table_path(f):
    """the big Gaia table of field f in the run's model: gaia_big/<F>/gaia.parquet (v3real3) or gaia_<model>.parquet (gaia_big.variant)."""
    m = gaia_model(); d = ROOT / 'gaia_big' / f
    p = d / ('gaia.parquet' if m == 'v3real3' else f'gaia_{m}.parquet')
    if not p.exists(): raise SystemExit(f'{f}: Gaia table for model {m} ({p}) not built (gaia_big.py --model {m})')
    return p


def survey_gaia(sv_dir, f):
    """the Gaia table a survey's det.gaia_row indexes: <sv_dir>/gaia.parquet (= the v3real3 big table) or, under another model, the big
    table of that model -- same rows in the same order (asserted: source_id identical), so gaia_row stays valid."""
    G0 = pd.read_parquet(sv_dir / 'gaia.parquet')
    if gaia_model() == 'v3real3': return G0
    G1 = pd.read_parquet(gaia_table_path(f))
    if len(G1) != len(G0) or not np.array_equal(G1.source_id.to_numpy(np.int64), G0.source_id.to_numpy(np.int64)):
        raise SystemExit(f'{f}: {gaia_model()} table rows differ from {sv_dir}/gaia.parquet (gaia_row would be wrong)')
    return G1


def field_gaia(f, big=True):
    """Gaia of field f for EVERY survey (11-06): the big table gaia_big/<F>/gaia.parquet (gaia_big.py; v3real3 corrected 5D + 5x5, sol,
    cal); hard error if absent (no fallback).  big=False: the Rubin extraction's table (full_xy/<F>/gaia.parquet; reference only)."""
    if big:
        if not (ROOT / 'gaia_big' / f / 'meta.json').exists(): raise SystemExit(f'{f}: big Gaia table (gaia_big/{f}) not built')
        p = gaia_table_path(f)                                           # 11-07: the run's Gaia model (GXY_GAIA_MODEL)
        return pd.read_parquet(p)
    if not (FULL_XY / f / 'meta.json').exists(): raise SystemExit(f'{f}: Rubin extraction (full_xy/{f}/meta.json) not finished -> no Gaia table')
    return pd.read_parquet(FULL_XY / f / 'gaia.parquet')


def gaia_box(f, big=True):
    """the Gaia box of field f from its *_G0.0_gaia.csv name (centre, w = RA-COORDINATE width, h = height, deg): big=True the big
    table's (gaia_big/<F>/Gaia), big=False the Rubin extraction's (full_det/<F>/Gaia)."""
    import glob as _g
    g0 = sorted(_g.glob(str((ROOT / 'gaia_big' if big else FULL_DET) / f / 'Gaia' / '*_G0.0_gaia.csv')))
    if len(g0) != 1: raise SystemExit(f'{f}: expected one *_G0.0_gaia.csv ({"big" if big else "Rubin"}), found {len(g0)}')
    m = EX.PAT.search(Path(g0[0]).name); return tuple(float(m[x]) for x in ('ra', 'dec', 'w', 'h'))


def in_box(ra, dec, box, inset_deg=0.01):
    """detections inside the field's Gaia box (inset so every detection has Gaia around it); survey ra / dec = bookkeeping.
    11-06: w is the RA-COORDINATE width of the ADQL BOX (Reticulum II, dec -54: sources span 3.747 deg of RA for w = 3.7475), so the RA
    test is on |d ra| itself; the inset (angular) is converted at the detection's dec."""
    ra0, de0, w, h = box
    return (np.abs((ra - ra0 + 180) % 360 - 180) < w / 2 - inset_deg / np.cos(np.radians(dec))) & (np.abs(dec - de0) < h / 2 - inset_deg)


def tiles_for(ra, de, r, T):
    from make_tiles import tiles_for as tf                 # ground_tools/rubin_xy/make_tiles.py (on sys.path above)
    return tf(ra, de, r, T)


def match_gaia(G, ra, dec, img_key, img_mjd, img_xyz, radius_arcsec=0.25):
    """nearest one-to-one Gaia match per image (as extract_xy): Gaia propagated in full 5D to the image epoch, survey ra / dec
    (bookkeeping only).  img_key: per-row image index; img_mjd / img_xyz indexed by it.  Returns gaia_row per row (-1 = none)."""
    gr = np.full(len(ra), -1, np.int64)
    for k, ix in pd.Series(np.arange(len(ra))).groupby(img_key).indices.items():
        ra0, de0 = float(np.median(ra[ix])), float(np.median(dec[ix])); hw = max(np.ptp(dec[ix]), np.ptp(ra[ix]) * math.cos(math.radians(de0))) / 2 + 0.02
        sel = np.where((np.abs(G.dec.values - de0) < hw) & (np.abs(((G.ra.values - ra0 + 180) % 360 - 180) * math.cos(math.radians(de0))) < hw))[0]
        if not len(sel): continue
        gra, gde, _ = EX.propagate(G.iloc[sel], img_mjd[k], img_xyz[k])
        px, py = gnom(gra, gde, ra0, de0); sx, sy = gnom(ra[ix], dec[ix], ra0, de0)
        dd, jj = cKDTree(np.c_[px, py]).query(np.c_[sx, sy], distance_upper_bound=radius_arcsec * 1e3)
        seen = set()
        for i in np.argsort(dd):
            if not np.isfinite(dd[i]): break
            if jj[i] in seen: continue
            seen.add(jj[i]); gr[ix[i]] = sel[jj[i]]
    return gr


def ids_int64(d, cols):
    """exact int64 ids per tile before any concat (mixed uint64 / int64 tiles would promote to float64 and merge 19-digit ids);
    hard error if a value cannot be represented."""
    for c in cols:
        if c not in d: continue
        v = d[c]
        if v.dtype.kind == 'f': raise SystemExit(f'id column {c} is float in a tile (precision already lost)')
        if v.dtype == np.uint64 and len(v) and int(v.max()) >= 2 ** 63: raise SystemExit(f'id column {c} >= 2**63')
        d[c] = v.astype(np.int64)
    return d


def unit(ra, dec):
    a, d = np.radians(ra), np.radians(dec); return np.c_[np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]


def fof(ra, dec, radius_arcsec):
    """friends-of-friends labels on the sphere."""
    X = unit(ra, dec); P = cKDTree(X).query_pairs(2 * np.sin(np.radians(radius_arcsec / 3600) / 2), output_type='ndarray'); n = len(ra)
    return connected_components(coo_matrix((np.ones(len(P), bool), (P[:, 0], P[:, 1])), shape=(n, n)), directed=False)[1]


def blend_guard(lab, visit, detector):
    """an object with two detections on one image (visit, detector) is ambiguous -> -1 (as extract_xy.link)."""
    img = pd.factorize(pd.Series(visit).astype(str) + ':' + pd.Series(detector).astype(str))[0]
    lab = pd.factorize(lab)[0]
    dup = pd.DataFrame(dict(lab=lab, img=img)).duplicated(['lab', 'img'], keep=False).values
    bad = np.zeros(lab.max() + 1, bool); bad[np.unique(lab[dup])] = True
    return np.where(bad[lab], -1, lab)


def colour_table(M, S, prim_pairs=(('g', 'i'), ('r', 'i'), ('i', 'z')), fill_pairs=(('r', 'i'), ('r', 'z'), ('g', 'r'), ('i', 'z'), ('i', 'y'))):
    """per-object colour for DCR from survey-native magnitudes M / errors S (DataFrames indexed by obj, columns = bands); the rule of
    extract_xy.colours (primary g - i where >= 100 objects have it, else r - i, else i - z; other pairs mapped onto the primary by a
    quadratic fitted on objects with both, scatter added in quadrature)."""
    get = lambda b, X: X[b] if b in X else pd.Series(np.nan, index=X.index)
    prim = next(((a_, b_) for a_, b_ in prim_pairs if (np.isfinite(get(a_, M) - get(b_, M))).sum() >= 100), prim_pairs[0])
    c = get(prim[0], M) - get(prim[1], M); ce = np.hypot(get(prim[0], S), get(prim[1], S))
    src = pd.Series(np.where(np.isfinite(c), f'{prim[0]}-{prim[1]}', ''), index=M.index)
    for a_, b_ in [p_ for p_ in fill_pairs if p_ != prim]:
        x = get(a_, M) - get(b_, M); xe = np.hypot(get(a_, S), get(b_, S)); both = np.isfinite(x) & np.isfinite(c) & (np.abs(x) < 4) & (ce < 0.05)
        if both.sum() < 100: continue
        p = np.polyfit(x[both], c[both], 2); res = c[both] - np.polyval(p, x[both]); scat = 1.4826 * np.median(np.abs(res - np.median(res)))
        fill = np.isfinite(x) & ~np.isfinite(c)
        c[fill] = np.polyval(p, x[fill]); ce[fill] = np.hypot(np.abs(np.polyval(np.polyder(p), x[fill])) * xe[fill], scat); src[fill] = f'{a_}-{b_}'
    O = M.add_prefix('m_'); O['c'] = c; O['c_err'] = ce; O['c_src'] = src; O.attrs['primary_colour'] = f'{prim[0]}-{prim[1]}'
    return O


def wcs_rotation(D, I, xcol='x', ycol='y'):
    """sky_rot per visit from the survey's own ra / dec (INITIALISATION ONLY; the per-visit affine absorbs any error exactly).
    Per image: linear fit (x, y) -> (xi, eta) about the image centre; angle th = atan2 of the image y axis on the sky (E of N) for
    parity-free robustness.  Two-way additive th_{v,d} = rot_v + phi_d (alternating circular means), rot_v returned [deg] with the
    gauge mean_d(phi_d) = 0.  Also returns the rms of the two-way residual (deg) as a check."""
    rows = []
    for (v, d), ix in D.groupby(['visit', 'detector']).indices.items():
        if len(ix) < 10: continue
        ra, de = D.ra.values[ix], D.dec.values[ix]; xi, eta = gnom(ra, de, np.median(ra), np.median(de))
        A = np.c_[np.ones(len(ix)), D[xcol].values[ix], D[ycol].values[ix]]
        cx = np.linalg.lstsq(A, xi, rcond=None)[0]; cy = np.linalg.lstsq(A, eta, rcond=None)[0]
        rows.append((v, d, math.atan2(cx[2], cy[2])))                    # direction of +y on the sky
    T = pd.DataFrame(rows, columns=['visit', 'detector', 'th'])
    # 11-06: start from a breadth-first walk over the bipartite (visit, detector) graph from the most-observed detector (mounting angles
    # spread over the full circle, e.g. PS1 OTAs, so a circular mean over detectors is no starting point: PS1 Aquarius II gave 44 deg
    # rms from phi = 0); then alternating circular means as before
    by_d = T.groupby('detector').indices; by_v = T.groupby('visit').indices; th = T.th.values; vv = T.visit.values; dd = T.detector.values
    phi = {T.detector.value_counts().index[0]: 0.0}; rv = {}; frontier = [('d', T.detector.value_counts().index[0])]
    while frontier:
        nxt = []
        for kind, key in frontier:
            for i in (by_d[key] if kind == 'd' else by_v[key]):
                if kind == 'd' and vv[i] not in rv: rv[vv[i]] = th[i] - phi[key]; nxt.append(('v', vv[i]))
                if kind == 'v' and dd[i] not in phi: phi[dd[i]] = th[i] - rv[key]; nxt.append(('d', dd[i]))
        frontier = nxt
    T = T[T.detector.isin(list(phi))].reset_index(drop=True); phi = pd.Series(phi)
    for _ in range(10):
        rot = (T.th - T.detector.map(phi)).groupby(T.visit).apply(lambda s: math.atan2(np.mean(np.sin(s)), np.mean(np.cos(s))))
        phi = (T.th - T.visit.map(rot)).groupby(T.detector).apply(lambda s: math.atan2(np.mean(np.sin(s)), np.mean(np.cos(s))))
        m = math.atan2(np.mean(np.sin(phi)), np.mean(np.cos(phi))); phi -= m
    rot = (T.th - T.detector.map(phi)).groupby(T.visit).apply(lambda s: math.atan2(np.mean(np.sin(s)), np.mean(np.cos(s))))
    res = np.angle(np.exp(1j * (T.th - T.visit.map(rot) - T.detector.map(phi))))
    return np.degrees(rot), float(np.degrees(np.sqrt(np.mean(res ** 2))))


def err_scale_tag():
    """arm-name suffix of the pixel-error model in use: '' (none: survey errors as quoted) or '_<stem>' of the GXY_ERRSCALE file."""
    import os; p = os.environ.get('GXY_ERRSCALE'); return f'_{Path(p).stem}' if p else ''


def err_scale(sv, D, I):
    """11-06 repeat-pair error model (errscale_seeing.py): xErr, yErr *= k(band, seeing) = exp(a_b + b_b ln seeing[arcsec]) of the row's
    exposure (I = img table: visit, detector, seeing).  Only when env GXY_ERRSCALE names a json {survey, model: 'Mk', bands: {b: [a, b]}};
    a missing band / seeing / survey mismatch is a hard error (no fallback).  Adds column err_k.  No env = unchanged (Rubin regression)."""
    import os; p = os.environ.get('GXY_ERRSCALE')
    if not p: return D
    E = json.load(open(p))
    if E['survey'] != sv: raise SystemExit(f'GXY_ERRSCALE {p} is for {E["survey"]}, not {sv}')
    s = D[['visit', 'detector']].merge(I[['visit', 'detector', 'seeing']], on=['visit', 'detector'], how='left', validate='many_to_one').seeing.values
    if not np.all(np.isfinite(s) & (s > 0)): raise SystemExit(f'err_scale {sv}: {int((~(np.isfinite(s) & (s > 0))).sum())} rows without a seeing value')
    miss = set(D.band.unique()) - set(E['bands'])
    if miss: raise SystemExit(f'err_scale {sv}: no error model for bands {sorted(miss)}')
    ab = np.array([E['bands'][b] for b in D.band.values]); k = np.exp(ab[:, 0] + ab[:, 1] * np.log(s))
    D = D.copy(); D['xErr'] = D.xErr.values * k; D['yErr'] = D.yErr.values * k; D['err_k'] = k
    return D
