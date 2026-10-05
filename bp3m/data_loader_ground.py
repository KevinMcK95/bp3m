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


def collect_ground_matches(field_dir: Path, label: str) -> pd.DataFrame:
    """All matched_<label> rows across the field's HST images, one table."""
    field_dir = Path(field_dir)
    hst_root = field_dir / 'HST' / 'mastDownload' / 'HST'
    frames = []
    for d in sorted(hst_root.iterdir()):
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


def assign_faint_star_ids(matches_by_label: dict) -> dict:
    """Deterministic negative star ids for the faint (non-Gaia) matches via connected
    components of the HST<->ground match graph over every survey in the run.
    matches_by_label: {label: matches DataFrame}; returns the same with 'star_id'."""
    edges = []
    for L, m in matches_by_label.items():
        for r in m[~m.is_gaia].itertuples():
            edges.append(((r.hst_image, int(r.hst_index)), _ground_node(L, r)))
    roots = _union_find(edges)
    # deterministic ordering: sort components by their smallest node repr
    comp_nodes: dict = {}
    for n, r in roots.items():
        comp_nodes.setdefault(r, []).append(n)
    comp_key = {r: min(map(repr, ns)) for r, ns in comp_nodes.items()}
    ordered = sorted(comp_key, key=comp_key.get)
    comp_id = {r: -(i + 1) for i, r in enumerate(ordered)}
    node_id = {n: comp_id[r] for n, r in roots.items()}
    out = {}
    for L, m in matches_by_label.items():
        o = m.copy()
        ids = np.zeros(len(o), dtype=np.int64)
        for i, r in enumerate(o.itertuples()):
            if r.is_gaia:
                ids[i] = np.int64(r.gaia_source_id)
            else:
                ids[i] = node_id[(r.hst_image, int(r.hst_index))]
        o['star_id'] = ids
        out[L] = o
    return out


def build_ground_images(field_dir, store, matches: pd.DataFrame,
                        prior_inflate: float = 10.0, min_stars: int = 5):
    """Ground detector entries for the joint solve.

    Returns (images meta dict, stars_per_image dict, faint_catalog df).
    Meta mirrors the HST loader's fields; stars_df carries the pseudo-pixel
    detector coordinates, per-detection covariance, star ids and provenance
    tier for plotting (gaia_<L>_hst / gaia_<L> / <L>_hst).
    """
    from ground_to_gaia_xmatch.geometry import gnomonic
    L, ps = store.label, store.pscale_mas
    images, stars_per_image = {}, {}
    if 'star_id' not in matches.columns:
        matches = assign_faint_star_ids({L: matches})[L]
    for (unit, det), grp in matches.groupby([f'{L}_expnum', f'{L}_ext']):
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
        ra0_d = float(np.median(sel.ra_al.to_numpy()))
        dec0_d = float(np.median(sel.dec_al.to_numpy()))
        xi, eta = gnomonic(sel.ra_al.to_numpy(), sel.dec_al.to_numpy(),
                           ra0_d, dec0_d)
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
        # solver data side is plane_project: x along -RA, y along +Dec —
        # g2g gnomonic xi is east-positive, so negate xi for the pseudo-pixel
        # X (identity fcm + positive-parity rotation prior then hold exactly)
        stars_df = pd.DataFrame({
            'Gaia_id': star_ids,
            'X': -xi / ps, 'Y': eta / ps,
            'x_hst_err': ex,
            'y_hst_err': ey,
            'xy_hst_corr': cxy,
            'mag': sel.mag.to_numpy(), 'mag_err': sel.magerr.to_numpy(),
            'q_hst': 0.05, 'use_for_alignment': True,
            'use_for_fit': True,
            'use_for_align_init_flag': True,
            'provenance': tier,
        })
        # duplicate star in one detector (should not happen) — keep first
        stars_df = stars_df.drop_duplicates('Gaia_id', keep='first')
        sA, sB, sC, sD = [max(sg, 1e-7) * prior_inflate
                          for sg in post['sigma_abcd']]
        sdx, sdy = [max(sg, 1.0) * prior_inflate
                    for sg in post['sigma_pointing_mas']]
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
            n_bulk_stars=post['n_stars'],
        )
        stars_per_image[name] = stars_df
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
        if (d / 'transformation.csv').exists():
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
