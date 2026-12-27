"""
Ground-survey ingestion for the bp3m joint alignment (--use_cfht, --use_lsst).

Ground detectors become IMAGES in the joint solve — their alignments are solved
simultaneously with the HST images and the stellar astrometry. The bulk ground+Gaia
posteriors provide ONLY the initialization and a deliberately weak prior (widths =
prior_inflate x the posterior sigmas; default 10x, i.e. covariance x100 — the posterior
widths would double-count the Gaia stars that are in this solve again). The Gaia+ground
astrometric solutions are NOT used as priors on the stars: only the measured positions
enter, exactly as for HST images.

Star identities:
  * Gaia rows: the Gaia source id (joins the existing star list).
  * Faint (non-Gaia) rows: connected components of the match graph
    {(HST image, hst_index)} <-> {ground detections} over ALL surveys in the run — a
    ground source matched to HST detections in several HST images, or seen by both CFHT
    and LSST through the same HST detection, IS one star. Ids are deterministic
    negatives: -(component_rank + 1), stable for fixed inputs.  CFHT nodes keep their
    original (expnum, ext, src_index) form, so CFHT-only runs reproduce the original ids.

Frames:
  Ground "detector coordinates" are pseudo-pixels: gnomonic offsets of the ALIGNED sky
  positions at a tangent point local to the detector, divided by the store's pscale.
  The bulk alignment is already applied, so the initial transform is identity and the
  inflated bulk sigmas set the priors on the residual correction.

Moved here from data_loader_cfht (2026-10-05); data_loader_cfht keeps its function names
as wrappers.
"""
from __future__ import annotations

from pathlib import Path

import os
import numpy as np
import pandas as pd


def _union_find(edges):
    """Connected components over hashable nodes. Returns {node: root}."""
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in edges:
        ra_, rb_ = find(a), find(b)
        if ra_ != rb_:
            parent[ra_] = rb_
    return {n: find(n) for n in parent}


def collect_ground_matches(field_dir: Path, label: str, images=None) -> pd.DataFrame:
    """All matched_<label> rows across the field's HST images, one table.

    images : optional set of image names; when given, match tables of image directories outside it
             (earlier / larger selections of the same field) are ignored -- their rows would otherwise
             attach ground observations and fallback HST detections that the current run never cross-matched
             (gaia-model 2026-10-08, carried into the survey-free layer at the euclid-integration merge 11-12)."""
    field_dir = Path(field_dir)
    hst_root = field_dir / 'HST' / 'mastDownload' / 'HST'
    frames = []
    for d in sorted(hst_root.iterdir()):
        if images is not None and d.name not in images:
            continue
        f = d / f'matched_{label}.csv'
        if not f.exists():
            continue
        m = pd.read_csv(f, dtype={'gaia_source_id': str})
        m['hst_image'] = d.name
        frames.append(m)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df['is_gaia'] = (df.gaia_source_id.notna()
                     & (df.gaia_source_id.astype(str).str.len() > 3))
    return df


def _ground_node(label, r):
    n = (int(getattr(r, f'{label}_expnum')), int(getattr(r, f'{label}_ext')),
         int(getattr(r, f'{label}_src_index')))
    return n if label == 'cfht' else (label,) + n


LINK_VERSION = 2            # 2026-11-12: conflict-aware linking (v1 = plain connected components)
LINK_RADIUS_AS = 0.15       # max separation between the mean positions of two components being merged [arcsec]


def assign_faint_star_ids(matches_by_label: dict, link_radius_as: float = LINK_RADIUS_AS) -> dict:
    """Deterministic negative star ids for the faint (non-Gaia) matches, CONFLICT-AWARE (2026-11-12).

    v1 took plain connected components of the HST<->ground match graph; in deep fields a few wrong pair matches percolate
    (Reticulum II HST x Euclid: 22 % of faint 'stars' held >= 2 detections of one HST image, the largest 584 HST detections over
    90 arcsec).  v2: the edges (one per match row) are merged in order of match quality (residual_sigma, then a stable key); a merge
    is REFUSED when the joined component would hold two detections of one HST image, or two detections of one ground exposure
    (label, expnum), or when the two components' mean positions (each edge's ground position propagated to the HST epoch,
    <L>_ra_prop / <L>_dec_prop) differ by more than link_radius_as.  Rows whose edge was refused get link_ok = False (their HST and
    ground detections are in different stars; callers drop them); star_id is the component of the row's HST detection.
    matches_by_label: {label: matches DataFrame}; returns the same with 'star_id' and 'link_ok'."""
    rows = []
    for L, m in matches_by_label.items():
        f = m[~m.is_gaia]
        rs = f['residual_sigma'].to_numpy(float) if 'residual_sigma' in f else np.zeros(len(f))
        ra = f[f'{L}_ra_prop'].to_numpy(float); de = f[f'{L}_dec_prop'].to_numpy(float)
        for k, r in enumerate(f.itertuples()):
            g = _ground_node(L, r)
            rows.append((rs[k] if np.isfinite(rs[k]) else np.inf, repr(((r.hst_image, int(r.hst_index)), g)),
                         (r.hst_image, int(r.hst_index)), g, ('hst', r.hst_image), (L, int(getattr(r, f'{L}_expnum'))), ra[k], de[k]))
    rows.sort(key=lambda t: (t[0], t[1]))
    parent, keys, sx, sy, sz, n = {}, {}, {}, {}, {}, {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def init(node, key, x, y, z):
        if node not in parent:
            parent[node] = node; keys[node] = {key}; sx[node], sy[node], sz[node], n[node] = x, y, z, 1
    lim = np.radians(link_radius_as / 3600.0)
    for _q, _k, h, g, kh, kg, ra, de in rows:
        x, y, z = np.cos(np.radians(de)) * np.cos(np.radians(ra)), np.cos(np.radians(de)) * np.sin(np.radians(ra)), np.sin(np.radians(de))
        init(h, kh, x, y, z); init(g, kg, x, y, z)
        a, b = find(h), find(g)
        if a == b:
            continue
        if keys[a] & keys[b]:
            continue                                   # would put two detections of one image / exposure into one star
        va = np.array([sx[a], sy[a], sz[a]]) / n[a]; vb = np.array([sx[b], sy[b], sz[b]]) / n[b]
        cosang = np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb))
        if np.arccos(np.clip(cosang, -1, 1)) > lim:
            continue                                   # components too far apart: different stars
        if len(keys[a]) < len(keys[b]):
            a, b = b, a
        parent[b] = a; keys[a] |= keys[b]; sx[a] += sx[b]; sy[a] += sy[b]; sz[a] += sz[b]; n[a] += n[b]
    roots = {nd: find(nd) for nd in list(parent)}
    comp_nodes: dict = {}
    for nd, r in roots.items():
        comp_nodes.setdefault(r, []).append(nd)
    comp_key = {r: min(map(repr, ns)) for r, ns in comp_nodes.items()}
    ordered = sorted(comp_key, key=comp_key.get)
    comp_id = {r: -(i + 1) for i, r in enumerate(ordered)}
    out = {}
    for L, m in matches_by_label.items():
        o = m.copy()
        ids = np.zeros(len(o), dtype=np.int64); ok = np.ones(len(o), dtype=bool)
        for i, r in enumerate(o.itertuples()):
            if r.is_gaia:
                ids[i] = np.int64(r.gaia_source_id)
            else:
                ch = comp_id[roots[(r.hst_image, int(r.hst_index))]]; cg = comp_id[roots[_ground_node(L, r)]]
                ids[i] = ch; ok[i] = (ch == cg)
        o['star_id'] = ids; o['link_ok'] = ok
        out[L] = o
    return out


CORRNOISE_ENV = 'BP3M_EUCLID_CORRNOISE'
MODES_ENV = 'BP3M_EUCLID_MODES'


def load_corr_noise():
    """12-05 (euclid-cal step 4, user: the CHEAPER route first): BP3M_EUCLID_CORRNOISE=<json> with the correlated Euclid camera
    error term {s_x_mas, s_y_mas, ell_arcsec, f_mas, pix_arcsec, id}; None when unset.  Missing keys / file are hard errors."""
    import json
    f = os.environ.get(CORRNOISE_ENV, '')
    if not f:
        return None
    P = json.loads(Path(f).read_text())
    for k in ('s_x_mas', 's_y_mas', 'ell_arcsec', 'f_mas', 'pix_arcsec', 'id'):
        if k not in P:
            raise SystemExit(f'{CORRNOISE_ENV}={f}: key {k} missing')
    # 12-07 (euclid-cal step 2, user-confirmed 12-06): optional magnitude-dependent per-star-visit term f(m): 'f_knots_vis' + 'f_vals_mas'
    # (piecewise linear in the star's VIS magnitude = median store cal_mstar of its detections, constant outside); f_mas then unused.
    if ('f_knots_vis' in P) != ('f_vals_mas' in P):
        raise SystemExit(f'{CORRNOISE_ENV}={f}: f_knots_vis and f_vals_mas go together')
    if 'f_knots_vis' in P:
        kn, fv = np.asarray(P['f_knots_vis'], float), np.asarray(P['f_vals_mas'], float)
        if kn.ndim != 1 or kn.shape != fv.shape or len(kn) < 1 or np.any(np.diff(kn) <= 0) or np.any(fv < 0) or not np.all(np.isfinite(fv)):
            raise SystemExit(f'{CORRNOISE_ENV}={f}: invalid f(m) knots / values')
    if not (P['ell_arcsec'] > 0 and P['pix_arcsec'] > 0 and min(P['s_x_mas'], P['s_y_mas'], P['f_mas']) >= 0):
        raise SystemExit(f'{CORRNOISE_ENV}={f}: invalid values {P}')
    P['path'] = str(f)
    print(f"  {CORRNOISE_ENV}: s = ({P['s_x_mas']}, {P['s_y_mas']}) mas, ell {P['ell_arcsec']}\", f {(P['f_mas'] if 'f_knots_vis' not in P else 'f(m) ' + str(P['f_vals_mas']) + ' at VIS ' + str(P['f_knots_vis']))} mas ({P['id']}); "
          f"replaces the store per-object f_star factor (err_scale)")
    return P


def apply_corr_noise(stars_per_image, P):
    """Replace the store's per-object factor by the correlated model's equivalent factor (bp3m.pipeline.euclid_corr_noise): per star
    (its detections entering THIS solve, all Euclid quadrant images), per axis, fac = S_corr * sum(1/V) with
      Cov_ij = V_i d_ij + s^2 exp(-(d_ij/ell)^2) [same quadrant] + f^2 [same Euclid visit (obs)],
    V = store cov / err_scale (the E1x2 detection variance).  The detection sd becomes sqrt(V fac + floor^2); the x-y correlation
    coefficient is kept.  Exact for the inverse-variance star mean; cross-star / cross-epoch structure is not represented."""
    from bp3m.pipeline.euclid_corr_noise import star_mean_variance, star_mean_variance_per_det
    keys = [k for k, d in stars_per_image.items() if '_cn_vx' in d.columns]
    if not keys:
        return
    for k in keys:                                                          # 12-07: '_cn_m' only needed (and checked) for f(m)
        if '_cn_m' not in stars_per_image[k].columns:
            stars_per_image[k]['_cn_m'] = np.nan
    # 12-09: grouping keys (_cn_det short-range group, _cn_obs visit) come from the store (corr_noise_groups); with P['groups'] the
    # parameters are per detection (_cn_sx, _cn_sy, _cn_f, _cn_ell from the store's parameter group, e.g. SCA x filter)
    _pd = 'groups' in P
    _pcols = ['_cn_sx', '_cn_sy', '_cn_f', '_cn_ell'] if _pd else []
    if _pd and 'f_knots_vis' in P:
        raise SystemExit(f'{CORRNOISE_ENV}: per-group parameters and f(m) together are not supported')
    T = pd.concat([stars_per_image[k][['Gaia_id', '_cn_vx', '_cn_vy', '_cn_px', '_cn_py', '_cn_det', '_cn_obs', '_cn_ps', '_cn_m'] + _pcols]
                   .assign(_img=k, _row=np.arange(len(stars_per_image[k]))) for k in keys], ignore_index=True)
    ell, pix = (None if _pd else float(P['ell_arcsec'])), float(P['pix_arcsec'])
    fac = np.ones((len(T), 2))
    for _, ii in T.groupby('Gaia_id').indices.items():
        fx, fy = T._cn_px.to_numpy()[ii] * pix, T._cn_py.to_numpy()[ii] * pix
        q, o = T._cn_det.to_numpy()[ii], T._cn_obs.to_numpy()[ii]
        if _pd:
            _f, _el = T._cn_f.to_numpy()[ii], T._cn_ell.to_numpy()[ii]
            for a, col, scol in ((0, '_cn_vx', '_cn_sx'), (1, '_cn_vy', '_cn_sy')):
                v = T[col].to_numpy()[ii]
                fac[ii, a] = star_mean_variance_per_det(v, fx, fy, q, o, T[scol].to_numpy()[ii], _f, _el) * (1.0 / v).sum()
            continue
        if 'f_knots_vis' in P:                                              # 12-07: f(m) at the star's median VIS magnitude
            mm = T._cn_m.to_numpy()[ii]
            if not np.isfinite(mm).any():
                raise SystemExit(f'{CORRNOISE_ENV}: star {_} without a VIS magnitude (f(m) needs cal_mstar)')
            f_star = float(np.interp(np.nanmedian(mm), P['f_knots_vis'], P['f_vals_mas']))
        else:
            f_star = P['f_mas']
        for a, (col, s_) in enumerate((('_cn_vx', P['s_x_mas']), ('_cn_vy', P['s_y_mas']))):
            v = T[col].to_numpy()[ii]
            fac[ii, a] = star_mean_variance(v, fx, fy, q, o, s_, f_star, ell) * (1.0 / v).sum()
    T['_fx'], T['_fy'] = fac[:, 0], fac[:, 1]
    for k, g in T.groupby('_img'):
        d = stars_per_image[k]; r = g._row.to_numpy(); ps = d._cn_ps.to_numpy()[r]
        f2 = d._cn_f2.to_numpy()[r]
        xe, ye = d.x_hst_err.to_numpy(float).copy(), d.y_hst_err.to_numpy(float).copy()     # whole-column assignment (no chained / fragmented writes)
        sx_old, sy_old = xe[r] * ps, ye[r] * ps
        xe[r] = np.sqrt(d._cn_vx.to_numpy()[r] * g._fx.to_numpy() + f2) / ps
        ye[r] = np.sqrt(d._cn_vy.to_numpy()[r] * g._fy.to_numpy() + f2) / ps
        fxc, fyc, rat = np.ones(len(d)), np.ones(len(d)), np.full(len(d), np.nan)
        fxc[r], fyc[r] = g._fx.to_numpy(), g._fy.to_numpy()
        rat[r] = np.sqrt(xe[r] * ye[r] * ps * ps / (sx_old * sy_old))
        d = d.assign(x_hst_err=xe, y_hst_err=ye, corrnoise_fac_x=fxc, corrnoise_fac_y=fyc, corrnoise_sd_ratio=rat)
        stars_per_image[k] = d.drop(columns=[c for c in d.columns if c.startswith('_cn_')])
    print(f"  {CORRNOISE_ENV}: {len(T):,} Euclid detections of {T.Gaia_id.nunique():,} stars; factor median x {np.median(fac[:, 0]):.3f} "
          f"y {np.median(fac[:, 1]):.3f} (90 % {np.percentile(fac[:, 0], 90):.3f} / {np.percentile(fac[:, 1], 90):.3f})")


class EuclidModeStore:
    """12-05: per-detection Euclid-mode loadings written next to a calibrated store by the calibration side:
    <store>/<BP3M_EUCLID_MODES>/modes.json {K, names, camera_id, ...} and <unit>.parquet (det, src_index, me_<k>, mn_<k>: mas E / N
    per unit N(0, 1) latent).  A detection without a row is a hard error (no fallback)."""
    def __init__(self, root):
        import json
        sub = os.environ.get(MODES_ENV, '')
        self.dir = Path(root) / sub
        j = self.dir / 'modes.json'
        if not j.exists():
            raise SystemExit(f'{MODES_ENV}={sub}: {j} missing')
        self.meta = json.loads(j.read_text()); self.K = int(self.meta['K']); self._c = {}
        print(f"  {MODES_ENV}: {self.dir} K = {self.K} ({self.meta.get('kind', '?')})")

    def loadings(self, unit, det, src_index):
        if unit not in self._c:
            f = self.dir / f'{unit}.parquet'
            if not f.exists():
                raise SystemExit(f'{MODES_ENV}: {f} missing')
            self._c[unit] = pd.read_parquet(f).set_index(['det', 'src_index'])
        M = self._c[unit]
        idx = pd.MultiIndex.from_arrays([np.full(len(src_index), det), np.asarray(src_index)])
        miss = ~idx.isin(M.index)
        if miss.any():
            raise SystemExit(f'{MODES_ENV}: unit {unit} det {det}: {int(miss.sum())} detections without mode loadings')
        R = M.loc[idx]
        return np.stack([R[[f'me_{k}' for k in range(self.K)]].to_numpy(float),
                         R[[f'mn_{k}' for k in range(self.K)]].to_numpy(float)], axis=1)


def build_ground_images(field_dir, store, matches: pd.DataFrame,
                        prior_inflate: float = 10.0, min_stars: int = 5, all_units: bool = False):
    """Ground detector entries for the joint solve.

    Returns (images meta dict, stars_per_image dict, faint_catalog df).
    Meta mirrors the HST loader's fields; stars_df carries the pseudo-pixel
    detector coordinates, per-detection covariance, star ids and provenance
    tier for plotting (gaia_<L>_hst / gaia_<L> / <L>_hst).
    """
    from ground_to_gaia_xmatch.geometry import gnomonic
    from bp3m.pipeline.ground_stores import cap
    L, ps = store.label, store.pscale_mas
    images, stars_per_image = {}, {}
    if 'star_id' not in matches.columns:
        matches = assign_faint_star_ids({L: matches})[L]
    _groups = list(matches.groupby([f'{L}_expnum', f'{L}_ext']))
    # 12-09 (Roman-in-BP3M step 0): every former 'euclid' label gate is a store capability (bp3m.pipeline.ground_stores
    # StoreBase); EuclidStore fills them from the same BP3M_EUCLID_* variables, CFHT / LSST keep the all-off defaults.
    # 11-13 TEST (src_1113_expgrp, user: fit the WHOLE Euclid focal plane): with BP3M_EUCLID_ALLQUADS=1 (needs BP3M_EUCLID_EXPFRAME=1) every
    # other quadrant of the exposures that touch the field joins with its Gaia-matched stars only (tier gaia_<L>), so the shared exposure
    # transform (solver exposure groups) is fixed over the full focal plane.  Store needs Gaia matches over the full focal plane.
    # 11-24 (src_1124_ev16, telescope mode without HST): all_units=True = ALLQUADS + ALLUNITS on an empty match table (bp3m.pipeline.telescopes)
    _frame = cap(store, 'frame')
    if _frame not in ('sky', 'focal_plane'):
        raise SystemExit(f'{L}: unknown store frame {_frame!r}')
    _alld, _allu = cap(store, 'expand_detectors')(all_units)
    if _alld:
        _have = {k for k, _ in _groups}; _empty = matches.iloc[0:0]; _n0 = len(_groups)
        _units = sorted({int(k[0]) for k in _have})
        # 11-18 (src_1118_ev3, user: 3 r_h stores, all telescopes in one joint process), opt-in BP3M_EUCLID_ALLUNITS=1: EVERY exposure of
        # the store joins (Gaia-matched stars only, as the quadrants above), also exposures that touch no HST image.  Off: unchanged.
        if _allu:
            _units_hst = set(_units)
            _units = sorted(_units_hst | {int(u) for u in store.units.index})
            print(f'  {L} all units: {len(_units_hst)} exposures with HST matches + {len(_units) - len(_units_hst)} exposures without '
                  f'(store: {len(store.units)})')
        for _u in _units:
            for _d in store.detectors(_u):
                if (_u, _d) not in _have:
                    _groups.append(((_u, _d), _empty))
        print(f'  {L} all detectors: {_n0} detectors with HST matches + {len(_groups) - _n0} Gaia-only detectors of the same exposures considered')
    # 11-24 (src_1124_ev17, user: COSMOS "a handful of overlapping images (say, no more than 100)"): opt-in BP3M_EUCLID_QUAD_LIST=<csv with
    # unit, det> keeps ONLY those quadrant images of the store (after the ALLQUADS / ALLUNITS expansion); every listed quadrant must be a
    # quadrant of a store exposure (hard error otherwise).  Unset: unchanged.
    _ql = cap(store, 'detector_list')()
    if _ql:
        _QL = pd.read_csv(_ql)
        _want = {(int(u), int(d)) for u, d in zip(_QL['unit'], _QL['det'])}
        _su = set(int(x) for x in store.units.index)
        _bad = sorted(k for k in _want if k[0] not in _su or k[1] not in store.detectors(k[0]))
        if _bad:
            raise SystemExit(f'{L} detector list {_ql}: detectors not in the store: {_bad[:5]}')
        _n_all = len(_groups)
        _groups = [(k, g) for k, g in _groups if (int(k[0]), int(k[1])) in _want]
        print(f'  {L} detector list: {len(_groups)} of {_n_all} detectors kept ({len(_want)} listed, {_ql})')
    _cn = cap(store, 'corr_noise')()
    _md = cap(store, 'mode_store')()
    _g2p = cap(store, 'gaia_2p')() and hasattr(store, 'load_detector_2p')
    _expframe = cap(store, 'exposure_frame')()
    _egf = cap(store, 'exposure_group_family')
    for (unit, det), grp in _groups:
        post = store.bulk_posterior(int(unit), int(det))
        if post is None:
            continue
        src, mg, t = store.load_detector(int(unit), int(det))
        name = store.image_name(unit, det)
        # detections used in the joint solve: every matched row of this det
        rows = grp.drop_duplicates(f'{L}_src_index')
        sel = src.set_index('src_index').loc[
            rows[f'{L}_src_index'].to_numpy()]
        # ALSO include the detector's other Gaia-matched sources (they are
        # measurements of stars already in the solve, even without an HST
        # counterpart in this field -> tier gaia_<L>)
        extra = mg[~mg.src_index.isin(rows[f'{L}_src_index'])]
        tier = np.where(rows.is_gaia.to_numpy(), f'gaia_{L}_hst', f'{L}_hst')
        star_ids = rows.star_id.to_numpy()
        if len(extra):
            e_sel = src.set_index('src_index').loc[extra.src_index.to_numpy()]
            sel = pd.concat([sel, e_sel])
            star_ids = np.concatenate([
                star_ids, extra.gaia_source_id.astype(np.int64).to_numpy()])
            tier = np.concatenate([tier, [f'gaia_{L}'] * len(extra)])
        # 11-16 (src_1116_g2p, user: Gaia 2p + Euclid stars get proper motions for the first time): BP3M_EUCLID_GAIA2P=1 adds the
        # detector's Gaia 2-parameter matches (store.load_detector_2p) as ASTROMETRY-ONLY rows (tier gaia_<L>_2p; never alignment).
        _is2p = np.zeros(len(star_ids), bool)
        if _g2p:
            m2 = store.load_detector_2p(int(unit), int(det), src.src_index)
            m2 = m2[~m2.src_index.isin(sel.index if sel.index.name == 'src_index' else sel.src_index)] if len(m2) else m2
            m2 = m2[~m2.gaia_source_id.astype(np.int64).isin(star_ids)] if len(m2) else m2
            if len(m2):
                sel = pd.concat([sel, src.set_index('src_index').loc[m2.src_index.to_numpy()]])
                star_ids = np.concatenate([star_ids, m2.gaia_source_id.astype(np.int64).to_numpy()])
                tier = np.concatenate([tier, [f'gaia_{L}_extra'] * len(m2)]); _is2p = np.concatenate([_is2p, np.ones(len(m2), bool)])
        if len(sel) < min_stars:
            continue
        # Pseudo-pixels from the ALIGNED sky positions (ra_al/dec_al: bulk
        # posterior alignment already applied, still at the ground epoch) at a
        # tangent point local to THIS detector.  The bulk ra0_final is the
        # exposure-level tangent, 7-35 arcmin away from any one detector;
        # projecting there and handing the solver the exposure tangent forced
        # degree-scale delta_ra0 walks that the (tight) rotation/scale priors
        # fought — mass rejections.  With aligned coords at a local tangent
        # the initial transform is IDENTITY and the inflated bulk sigmas act
        # as priors on small corrections around it.
        # 11-13 TEST (src_1113_expgrp, user: exposure-level Euclid alignment with learned quadrant priors): BP3M_EUCLID_EXPFRAME=1
        # projects EVERY quadrant of an exposure about the EXPOSURE pointing (bulk_posterior ra0/dec0) so that identical (a, b, c, d,
        # dra0, ddec0) in two quadrants are literally the same exposure transformation; the solver's BP3M_EUCLID_GROUP_SIGMA coupling then
        # ties the quadrants (shared exposure transform + small deviations).  Individual quadrant priors are made ~flat (the exposure
        # level is then set by the data only: no Gaia star enters twice through the exposure-level Gaia pre-fit).
        if _frame == 'focal_plane':
            # 12-09: the store's own focal-plane X, Y [px of pscale_mas] + covariance [mas^2] in the X, Y axes, taken as they are
            # (no gnomonic of a pre-aligned sky position, no sign flip); the store's initial transform (bulk_posterior) sets
            # ra0 / dec0, the pivot and the INITIAL abcd (never a prior mean: the prior mean is the store's rot_deg / scale_ratio)
            for _k in ('X', 'Y', 'cov_xx', 'cov_yy', 'cov_xy'):
                if _k not in sel.columns:
                    raise SystemExit(f'{name}: focal-plane store without column {_k}')
            for _k in ('ra0', 'dec0', 'abcd', 'rot_deg', 'scale_ratio', 'Xo', 'Yo'):
                if _k not in post:
                    raise SystemExit(f'{name}: focal-plane store bulk_posterior without {_k!r}')
            ra0_d, dec0_d = float(post['ra0']), float(post['dec0'])
            _X, _Y = sel.X.to_numpy(float), sel.Y.to_numpy(float)
            f2 = store.pos_floor_mas ** 2
            sx = np.sqrt(sel.cov_xx.to_numpy(float) + f2)
            sy = np.sqrt(sel.cov_yy.to_numpy(float) + f2)
            rho = np.clip(sel.cov_xy.to_numpy(float) / (sx * sy), -0.99, 0.99)
            ex, ey, cxy = sx / ps, sy / ps, rho
        else:
            ra0_d = float(np.median(sel.ra_al.to_numpy()))
            dec0_d = float(np.median(sel.dec_al.to_numpy()))
            if _expframe:
                ra0_d, dec0_d = float(post['ra0']), float(post['dec0'])
            xi, eta = gnomonic(sel.ra_al.to_numpy(), sel.dec_al.to_numpy(),
                               ra0_d, dec0_d)
            # solver data side is plane_project: x along -RA, y along +Dec —
            # g2g gnomonic xi is east-positive, so negate xi for the pseudo-pixel
            # X (identity fcm + positive-parity rotation prior then hold exactly)
            _X, _Y = -xi / ps, eta / ps
            # per-detection errors: the catalogue covariance (+ the store floor) where
            # the survey reports one (LSST), else the store's constant floor (CFHT)
            if 'cov_xx' in sel.columns:
                f2 = store.pos_floor_mas ** 2
                sx = np.sqrt(sel.cov_xx.to_numpy(float) + f2)
                sy = np.sqrt(sel.cov_yy.to_numpy(float) + f2)
                # X = -xi flips the sign of the xi-eta covariance
                rho = np.clip(-sel.cov_xy.to_numpy(float) / (sx * sy), -0.99, 0.99)
                ex, ey, cxy = sx / ps, sy / ps, rho
            else:
                ex = ey = store.pos_floor_mas / ps
                cxy = 0.0
        stars_df = pd.DataFrame({
            'Gaia_id': star_ids,
            'X': _X, 'Y': _Y,
            'x_hst_err': ex,
            'y_hst_err': ey,
            'xy_hst_corr': cxy,
            'mag': sel.mag.to_numpy(), 'mag_err': sel.magerr.to_numpy(),
            'q_hst': 0.05, 'use_for_alignment': ~_is2p,
            'use_for_fit': True,
            'use_for_align_init_flag': ~_is2p,
            'provenance': tier,
        })
        # 12-05 (euclid-cal step 4): correlated-noise equivalent factor (BP3M_EUCLID_CORRNOISE) and Euclid-mode loadings
        # (BP3M_EUCLID_MODES); helper columns are consumed / dropped after the loop.  Both unset: nothing added.
        if _cn is not None or _md is not None:
            if 'cov_xx' not in sel.columns:
                raise SystemExit(f'{name}: correlated noise / modes ({L}) need a calibrated store with per-detection covariances')
            _six = sel.index.to_numpy() if sel.index.name == 'src_index' else sel.src_index.to_numpy()
            if _cn is not None:
                if 'err_scale' not in sel.columns:
                    raise SystemExit(f'{name}: BP3M_EUCLID_CORRNOISE needs the store err_scale column (the per-object f_star factor it replaces)')
                _es = sel.err_scale.to_numpy(float)
                if not (np.isfinite(_es).all() and (_es > 0).all()):
                    raise SystemExit(f'{name}: non-finite / non-positive err_scale')
                _f2c = store.pos_floor_mas ** 2
                stars_df['_cn_vx'] = sel.cov_xx.to_numpy(float) / _es
                stars_df['_cn_vy'] = sel.cov_yy.to_numpy(float) / _es
                stars_df['_cn_f2'] = _f2c
                stars_df['_cn_px'] = sel.x.to_numpy(float)
                stars_df['_cn_py'] = sel.y.to_numpy(float)
                _gq, _gv = store.corr_noise_groups(unit, det)              # Euclid: (quadrant, visit)
                stars_df['_cn_det'] = _gq
                stars_df['_cn_obs'] = _gv
                if 'groups' in _cn:                                         # 12-09: per-group parameters (e.g. Roman SCA x filter)
                    _pk = store.corr_noise_param_key(unit, det)
                    if _pk not in _cn['groups']:
                        raise SystemExit(f'{name}: correlated-noise parameters missing for group {_pk!r} ({_cn.get("path")})')
                    _gp = _cn['groups'][_pk]
                    stars_df['_cn_sx'], stars_df['_cn_sy'] = float(_gp['s_x_mas']), float(_gp['s_y_mas'])
                    stars_df['_cn_f'], stars_df['_cn_ell'] = float(_gp['f_mas']), float(_gp['ell_arcsec'])
                stars_df['_cn_ps'] = ps
                if 'f_knots_vis' in _cn and 'cal_mstar' not in sel.columns:
                    raise SystemExit(f'{name}: BP3M_EUCLID_CORRNOISE f(m) needs the store cal_mstar column')
                stars_df['_cn_m'] = sel.cal_mstar.to_numpy(float) if 'cal_mstar' in sel.columns else np.nan
            if _md is not None:
                _ML = _md.loadings(int(unit), int(det), _six)            # (n, 2, K) mas (E, N) per unit latent
                _em = {}
                for _k in range(_ML.shape[2]):
                    _em[f'em_dx_{_k}'] = (_ML[:, 0, _k] if _frame == 'focal_plane' else -_ML[:, 0, _k]) / ps      # sky: X = -xi / ps
                    _em[f'em_dy_{_k}'] = _ML[:, 1, _k] / ps
                stars_df = pd.concat([stars_df, pd.DataFrame(_em, index=stars_df.index)], axis=1)   # one insert (K up to ~130 modes)
        # duplicate star in one detector (should not happen) — keep first
        stars_df = stars_df.drop_duplicates('Gaia_id', keep='first')
        sA, sB, sC, sD = [max(sg, 1e-7) * prior_inflate
                          for sg in post['sigma_abcd']]
        sdx, sdy = [max(sg, 1.0) * prior_inflate
                    for sg in post['sigma_pointing_mas']]
        if _expframe:                                   # ~flat individual priors (see above)
            sA = sB = sC = sD = 1e-3; sdx = sdy = 1e4
        # bulk alignment is already applied to ra_al/dec_al, so the initial
        # transform is identity; the inflated bulk sigmas set the prior widths
        # on the residual correction the joint solve may apply.
        images[name] = dict(
            **store.image_meta(unit, det),
            expnum=int(unit), ext=int(det), ground_survey=L,
            hst_time_mjd=post['mjd'],
            ra0=ra0_d, dec0=dec0_d,
            # pseudo-pixels are already centered on the tangent point; the
            # solver's pivot default (2048, 2048) would otherwise be absorbed
            # by a 2048-px tangent-point walk
            Xo=0.0, Yo=0.0,
            pixel_scale=ps,
            orig_pixel_scale=ps,
            orig_rot_deg=0.0,
            initial_scale_ratio=1.0,
            pixel_scale_ratio=1.0,
            rotation_deg=0.0,
            on_skew=0.0, off_skew=0.0,
            fcm_abcd=np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
            # solver prior hooks (_make_image_prior meta overrides)
            sigma_rot_deg=float(np.degrees(np.hypot(sB, sC))),
            sigma_scale=float(np.hypot(sA, sD)),
            sigma_skew=float(0.5 * np.hypot(sA + sD, sB + sC)
                             * 0 + max(sA, sB, sC, sD)),
            sigma_pointing=float(max(sdx, sdy)),
            # 12-27 (audit review 192 item 4a): the Euclid quadrant width is a width ON THE SKY, as the exposure-group
            # coupling's; other ground surveys keep the coordinate unit they were set up with
            **({'sigma_pointing_on_sky': True} if str(L).lower().startswith('euclid') else {}),   # incl. tagged euclid_<tag>
            n_bulk_stars=post['n_stars'],
        )
        if _frame == 'focal_plane':
            _a = [float(v) for v in post['abcd']]
            images[name].update(Xo=float(post['Xo']), Yo=float(post['Yo']), orig_rot_deg=float(post['rot_deg']),
                                initial_scale_ratio=float(post['scale_ratio']), rotation_deg=float(post['rot_deg']),
                                fcm_abcd=np.array(_a + [0.0, 0.0]), store_frame='focal_plane')
        # 12-09: generic solver hooks (were 'euclid' ground_survey gates): exposure-group coupling key + its sigma variable, and the
        # opt-in astrometry-only test 3
        if _egf:
            images[name]['exposure_group'] = (str(_egf), int(unit))
            images[name]['exposure_group_sigma_env'] = cap(store, 'group_sigma_env')
        if cap(store, 'test3_astrom_only'):
            images[name]['test3_astrom_only'] = True
        stars_per_image[name] = stars_df
    if _cn is not None:
        apply_corr_noise(stars_per_image, _cn)
    # faint-star catalog entries (2p-style: flat PM/plx priors, position at
    # the mean matched HST epoch)
    faint = matches[~matches.is_gaia]
    cat_rows = []
    for sid, g in faint.groupby('star_id'):
        cat_rows.append(dict(
            Gaia_id=np.int64(sid),
            ra=float(g[f'{L}_ra_hst_epoch'].mean()
                     if f'{L}_ra_hst_epoch' in g else g[f'{L}_ra_prop'].mean()),
            dec=float(g[f'{L}_dec_hst_epoch'].mean()
                      if f'{L}_dec_hst_epoch' in g
                      else g[f'{L}_dec_prop'].mean()),
            n_hst_images=g.hst_image.nunique(),
            **{f'n_{L}_dets': g.groupby([f'{L}_expnum', f'{L}_ext']).ngroups},
        ))
    faint_catalog = pd.DataFrame(cat_rows)
    return images, stars_per_image, faint_catalog


def build_fallback_hst_images(field_dir, matches: pd.DataFrame, label: str = 'cfht',
                              pos_err_floor: float = 0.05,
                              pos_corr_table=None, pos_corr_model=None):
    """HST images with ground matches but NO Gaia cross-match: initialize from
    transformation_<label>_<exp>.csv (same schema and Gaia-frame convention as
    transformation.csv — the ground side was pre-aligned by the bulk posterior,
    so the relative fit already sits on top of it) and build their stars_df
    from the matched_<label> pairs (star ids: Gaia where known, faint negatives
    otherwise). Returns (images meta dict, stars_per_image dict)."""
    from bp3m.data_loader_flc import _read_image_meta, _build_stars_df
    L = label
    pos_corr = None
    if pos_corr_table is not None:
        from bp3m.pos_corr import PseudoGDCSet
        pos_corr = PseudoGDCSet(pos_corr_table)
    # learned GDC-residual correction, applied exactly as in the main FLC loader
    # (run_alignment has passed it since a7fd22a; this signature never took it)
    pcm = None
    if pos_corr_model is not None:
        from bp3m.pos_corr_basis import make_pos_corr; pcm = make_pos_corr(pos_corr_model)
    field_dir = Path(field_dir)
    hst_root = field_dir / 'HST' / 'mastDownload' / 'HST'
    matches = (matches if 'star_id' in matches.columns
               else assign_faint_star_ids({L: matches})[L])
    images, stars_per_image = {}, {}
    for img_name, grp in matches.groupby('hst_image'):
        d = hst_root / img_name
        if (__import__('bp3m.match_files', fromlist=['path']).path(d, 'transformation')).exists():
            continue        # normal Gaia-initialized image
        # best exposure = most matches with an existing transformation file
        best = None
        for exp, g in grp.groupby(f'{L}_expnum'):
            tf = d / f'transformation_{L}_{int(exp)}.csv'
            if tf.exists() and (best is None or len(g) > best[1]):
                best = (tf.name, len(g))
        if best is None:
            continue
        meta = _read_image_meta(d, img_name, transformation_file=best[0])
        if meta is None:
            continue
        meta[f'{L}_initialized'] = True
        override = (grp.drop_duplicates('hst_index')
                    [['hst_index', 'star_id']]
                    .rename(columns={'star_id': 'gaia_source_id'}))
        stars_df = _build_stars_df(d, img_name, None, pos_err_floor,
                                   pos_corr=pos_corr, meta=meta,
                                   match_override=override,
                                   pos_corr_model=pcm)
        if stars_df is None or len(stars_df) < 5:
            continue
        images[img_name] = meta
        stars_per_image[img_name] = stars_df
        print(f'    {img_name}: {L.upper()}-initialized ({best[0]}, '
              f'{len(stars_df)} matched detections)')
    return images, stars_per_image


__all__ = ['collect_ground_matches', 'assign_faint_star_ids', 'build_ground_images',
           'build_fallback_hst_images']
