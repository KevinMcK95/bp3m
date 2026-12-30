"""
Step 5: Bayesian astrometric alignment and proper motion measurement (BP3M).

Calls bp3m directly via its Python API using the FLC pipeline data layout.
Results are written to:
    {output_dir}/{field}/BP3M_results/
        stellar_astrometry.csv      — per-star posterior PMs + positions
        image_transformations.csv   — per-image alignment parameters
        v_cov_marginalised.npy      — (N, 5, 5) full posterior covariance
        plots/                      — diagnostic figures

The ``stellar_astrometry.csv`` produced here is the primary science output
of the pipeline.
"""

from __future__ import annotations
from bp3m.hst_noise import DEFAULT_FLOOR_PX as _DEFAULT_FLOOR_PX      # 12-23: one default floor (0.01 px)

from bp3m.gaia_release import subdir as _gaia_subdir   # 12-02: <field>/Gaia (DR3) or <field>/Gaia_dr4 (DR4)
import sys
import os
from pathlib import Path
from typing import Optional

import numpy as np

def _ensure_bp3m(bp3m_dir=None):
    pass  # bp3m is installed as a package; no sys.path manipulation needed


def require_image_telescopes(imgs, wanted):
    """12-27 (audit review 236 item 2; no-fallback rule): every image telescope the run was asked for (HST / JWST) has at
    least one loaded image, or the run stops.  Before: a joint HST + JWST run without JWST match files solved HST alone
    under the joint name.  wanted None = the caller does not say (unchanged)."""
    if not wanted:
        return
    have = {str(m.get('telescope', 'HST')).upper() for m in imgs.values() if not m.get('ground_survey')}
    miss = [t for t in wanted if str(t).upper() not in have]
    if miss:
        raise RuntimeError(f'requested image telescope(s) {miss} have no image among the {len(imgs)} loaded (telescopes loaded: {sorted(have)}): '
                           f'their cross-match files are missing or every image of them failed.  Not solved without them (no fallback).')


def v1_images_not_loaded(v1_names, loaded):
    """12-27 (audit review 242 item 4): the HST / JWST exposures of a v1 run (its image names, chip suffix removed) with no loaded
    image; None when the v1 run has no list of names (not known)."""
    if v1_names is None:
        return None
    base = lambda n: str(n)[:-3] if str(n).endswith(('_hi', '_lo')) else str(n)
    have = {base(n) for n in loaded}
    return sorted({base(n) for n in v1_names if telescopes_of_image_names([n])} - have)


def telescopes_of_image_names(names):
    """12-27 (audit review 237 item 3): the image telescopes (HST / JWST) of a list of image names, e.g. a v1 run's images
    (run_config records no telescope list).  JWST exposures are named jw<11 digits>_...; store units (euclid_ / cfht_ /
    lsst_ / delve_) are not image telescopes and are left out; every other name is an HST exposure."""
    import re as _re
    out = set()
    for n in names or []:
        n = str(n)
        if n.split('_')[0] in ('euclid', 'cfht', 'lsst', 'delve'):
            continue
        out.add('JWST' if _re.match(r'^jw\d{11}_', n) else 'HST')
    return sorted(out)


def run_alignment(  # noqa: C901
    output_dir: Path,
    field_name: str,
    n_iter: int = 20,
    n_samples: int = 1000,
    mcmc_posteriors: bool = False,
    clip_sigma: float = 4.5,
    poly_order: int = 1,
    split_ccd: bool = True,
    min_stars_split_ccd: int = 20,
    use_sparse: bool = False,
    inflate_hst_errors: bool = True,
    two_phase_align: bool = False,
    fit_epoch_distortion: bool = False,
    epoch_dist_order: int = 3,
    epoch_gap_days: float = 180.0,
    epoch_dist_sigma: float = 10.0,
    epoch_breaks=None,
    epoch_dist_min_images: int = 3,
    use_indv_outputs: bool = False,
    extra_run_config: dict | None = None,
    test_hysteresis_delta: float = 1.0,
    min_align_demote: int = 5,
    epoch_dist_groupby: str = 'full',
    no_prefilter: bool = False,
    use_cfht: bool = False,
    cfht_dir=None,
    cfht_prior_inflate: float = 10.0,
    use_lsst: bool = False,
    lsst_dir=None,
    lsst_prior_inflate: float = 10.0,
    use_euclid: bool = False,
    euclid_dir=None,
    euclid_prior_inflate: float = 10.0,
    euclid_tag=None,
    telescopes=None,                 # 11-24 ev16: '--telescopes' (bp3m.pipeline.telescopes); None = legacy
    image_telescopes=None,           # 12-27 (INT-B): the run's image telescopes; only their folders are read; None = every folder that exists
    require_telescopes=None,         # 12-27 (review 236): image telescopes that must each have a loaded image (joint runs); None = not checked
    ground_extended_align: bool = False,
    prefit_clean_iters: int = 0,
    prefit_clean_sigma: float = 10.0,
    mask_tol_frac: float = 1e-3,
    no_plots: bool = False,
    images: list[str] | None = None,
    remove_images: list[str] | None = None,
    restrict_filters: list[str] | None = None,
    restrict_instdet: list[str] | None = None,
    bp3m_min_stars: int = 0,
    bp3m_dir: Path | None = None,
    checkpoint_dir: Path | None = None,
    prior_sigma_rot_deg: float | None = None,
    prior_sigma_scale: float | None = None,
    prior_sigma_skew: float | None = None,
    prior_sigma_pointing: float | None = None,
    prior_sigma_pair_rot_deg: float | None = None,
    prior_sigma_pair_scale: float | None = None,
    prior_sigma_pair_skew: float | None = None,
    prior_sigma_pair_pointing: float | None = None,
    use_pair_prior: bool = False,
    inflate_alpha_max: float = 3.0,
    use_influence_clip: bool = True,
    influence_k: float = 5.0,
    influence_floor_sr: float | None = None,
    influence_floor_sd: float = 3.0,
    influence_raw_cooks_d: bool = False,
    use_two_tier: bool = False,
    no_align_prior: bool = False,
    pos_err_floor: float = _DEFAULT_FLOOR_PX,
    plot_residuals: bool = False,
    plot_influence: bool = False,
    use_qso_anchors: bool = True,
    qso_anchors_csv: "Path | list | None" = None,
    gaia_epoch_obs: Optional[dict] = None,
    exclude_2p_from_alignment: bool = False,
    fit_chip_offset: bool = False,
    prior_sigma_chip_px: float | None = None,
    jwst_link: str = 'visit',
    jwst_link_sigma_module_mas: float | None = None,
    jwst_link_sigma_visit_mas: float | None = None,
    gaia_csv: "Path | list | None" = None,
    verbose_tests: bool = False,
    use_delve: bool = False,
    delve_use_for_align: bool = False,
    pos_corr_table=None,
    pos_corr_model=None,
    epoch_dist_prior=None,
    epoch_dist_prior_inflate: float = 2.0,
    n_processes: int = 1,
    indv_results_name: str | None = None,
) -> Path:
    """
    Run BP3M Bayesian alignment on a field.

    Parameters
    ----------
    output_dir       : pipeline root directory
    field_name       : field subdirectory name
    n_iter           : maximum EM outer iterations
    n_samples        : posterior samples for marginalisation
    clip_sigma       : MAD sigma for outlier rejection (0 = disabled)
    poly_order       : polynomial order for image transformation (1 = linear)
    split_ccd        : split ACS/WFC images into independent CCD halves
    min_stars_split_ccd : minimum stars per CCD half to allow splitting (default 20)
    use_sparse       : use sparse Schur-complement solver (faster for mosaics)
    inflate_hst_errors: enable per-image HST error inflation
    no_prefilter     : skip Phase-0 pre-filter pass
    no_plots         : skip diagnostic plot generation
    images           : restrict to these image names (None = all)
    remove_images    : exclude these image names
    restrict_filters : keep only images with these HST filters
    restrict_instdet : keep only images from these instrument+detector combos
    bp3m_dir         : override default bp3m location
    checkpoint_dir   : save/load fitting checkpoint here
    use_influence_clip  : enable test-4 Cook's D influence clipping
    influence_k         : adaptive multiplier k for sigma_resid and scaled_D thresholds (default 5.0)
    influence_floor_sr  : floor for sigma_resid threshold (None = theoretical chi(2) p99 ≈ 3.03)
    influence_floor_sd  : floor for scaled_D threshold (default 3.0)
    influence_raw_cooks_d : use raw Cook's D instead of null-normalised scaled_D
    no_align_prior      : zero out the alignment (a,b,c,d,delta_ra0,delta_dec0) prior

    Returns
    -------
    Path to output directory ({output_dir}/{field}/BP3M_results/)
    """
    _ensure_bp3m(bp3m_dir)

    from bp3m.data_loader_flc import load_image_data_flc
    from bp3m.data_loader_flc import build_index_maps
    from bp3m.solver import BP3MSolver
    from bp3m.solver_sparse import BP3MSolverSparse
    from bp3m.checkpointing import save_results

    import time
    import pandas as pd

    data_root   = Path(output_dir)
    from bp3m import synthetic_field as _synf          # 12-23 (audit YS-02): also for callers that do not come through bp3m_run
    _synf.guard(data_root / field_name, 'bp3m v1 alignment')
    output_bp3m = Path(bp3m_dir) if bp3m_dir is not None else data_root / field_name / "BP3M_results"
    output_bp3m.mkdir(parents=True, exist_ok=True)
    from bp3m.hardlinks import detach_tree as _detach_tree
    _n_det = _detach_tree(output_bp3m)
    if _n_det:
        print(f"  Detached {_n_det} hard-linked file(s) in {output_bp3m.name} (shared with a field copy) before rewriting")

    print("\n" + "─"*50)
    print("Step 5: Bayesian alignment (BP3M)")
    print("─"*50)
    print(f"  n_iter={n_iter}  n_samples={n_samples}  "
          f"clip_sigma={clip_sigma}  poly_order={poly_order}")
    _cmd = (
        f"run_bp3m.py {field_name} --data-root {data_root}"
        f" --flc-pipeline"
        f" --n-iter {n_iter}"
        f" --n-samples {n_samples}"
        f" --clip-sigma {clip_sigma}"
        f" --poly-order {poly_order}"
        + (" --split-ccd"          if split_ccd else "")
        + (" --fit-chip-offset"    if fit_chip_offset else "")
        + (f" --min-stars-split-ccd {min_stars_split_ccd}" if split_ccd and min_stars_split_ccd != 20 else "")
        + (" --inflate-hst-errors" if inflate_hst_errors else "")
        + (" --sparse"             if use_sparse else "")
        + (" --no-prefilter"       if no_prefilter else "")
        + (" --no-plots"           if no_plots else "")
        + (f" --images {' '.join(images)}"          if images else "")
        + (f" --remove-images {' '.join(remove_images)}" if remove_images else "")
        + (f" --restrict-to-hst-filters {' '.join(restrict_filters)}" if restrict_filters else "")
        + (f" --checkpoint {checkpoint_dir}"        if checkpoint_dir else "")
    )
    print(f"  run_bp3m command:\n    {_cmd}")

    # ── 11-24 (src_1124_ev16) telescope mode: --telescopes without 'hst' -> no HST loading at all (bp3m.pipeline.telescopes) ──
    from bp3m.pipeline.telescopes import parse_telescopes as _tel_parse, uses_hst as _tel_hst, \
        seed_gaia_catalog as _tel_seed, join_ground_only as _tel_join
    _tel = _tel_parse(telescopes)
    _tel_gaia_tables = None
    if _tel is not None:
        print(f"  telescopes: Gaia + {', '.join(sorted(_tel))}")
        if ('euclid' in _tel) != bool(use_euclid and euclid_dir is not None):
            raise SystemExit("--telescopes: 'euclid' listed iff --use_euclid with --euclid_dir")
    if _tel_hst(_tel):
        # ── Load data ─────────────────────────────────────────────────────────────
        print(f"\n  Loading FLC pipeline data for '{field_name}'...")
        imgs, stars_per_image, gaia_catalog = load_image_data_flc(
            data_root, field_name, pos_err_floor=pos_err_floor, telescopes=image_telescopes,
            restrict_images=set(images) if images is not None else None,
            gaia_csv=gaia_csv, use_delve=use_delve,
            delve_use_for_align=delve_use_for_align,
            pos_corr_table=pos_corr_table,
            pos_corr_model=pos_corr_model,
            n_processes=n_processes)
        if imgs is None or len(imgs) == 0:
            raise RuntimeError(
                f"No usable images found for '{field_name}'. "
                "Check that cross-matching completed successfully."
            )

        star_id_to_idx, image_names, star_in_image = build_index_maps(
            stars_per_image, gaia_catalog)

        # ── Image filtering ───────────────────────────────────────────────────────
        if images is not None:
            requested = set(images)
            image_names = [n for n in image_names if n in requested]
        if remove_images is not None:
            drop = set(remove_images)
            image_names = [n for n in image_names if n not in drop]
        if restrict_filters is not None:
            keep_filters = {f.upper() for f in restrict_filters}
            image_names = [n for n in image_names
                           if imgs[n].get('filter', '').upper() in keep_filters]
        if restrict_instdet is not None:
            keep_id = {s.upper() for s in restrict_instdet}
            image_names = [
                n for n in image_names
                if (imgs[n].get('instrument', '') + imgs[n].get('detector', '')).upper()
                   in keep_id
            ]

        if bp3m_min_stars > 0:
            before = len(image_names)
            # Count alignment-eligible stars only (use_for_alignment=True, excluding
            # DELVE-only rows which have negative Gaia_id and aren't used for alignment).
            image_names = [
                n for n in image_names
                if int(stars_per_image[n]["use_for_alignment"].sum()) >= bp3m_min_stars
                or imgs[n].get("prealign_only", False)      # JWST frames held by the visit link prior (never set for HST)
            ]
            dropped = before - len(image_names)
            if dropped:
                print(f"  --bp3m_min_stars {bp3m_min_stars}: dropped {dropped} image(s) "
                      f"with fewer than {bp3m_min_stars} alignment stars")

        if not image_names:
            raise RuntimeError("No images remain after filtering.")
        print(f"  Images: {len(image_names)}")

        # Rebuild index maps after filtering
        filtered_spi = {n: stars_per_image[n] for n in image_names}
        star_id_to_idx, image_names, star_in_image = build_index_maps(
            filtered_spi, gaia_catalog)

        # Filter gaia_catalog to observed stars
        observed_ids = set()
        for spi in filtered_spi.values():
            observed_ids.update(spi['Gaia_id'].values)
        gaia_catalog = (gaia_catalog[gaia_catalog['Gaia_id'].isin(observed_ids)]
                        .reset_index(drop=True))
        star_id_to_idx = {gid: i for i, gid in enumerate(gaia_catalog['Gaia_id'])}

        # Keep imgs in sync with filtered_spi (e.g. after --restrict_instdet)
        imgs = {n: imgs[n] for n in image_names}
        require_image_telescopes(imgs, require_telescopes)

        # ── Split CCD if requested ────────────────────────────────────────────────
        if split_ccd:
            from bp3m.data_loader_flc import split_images_by_ccd
            imgs, filtered_spi = split_images_by_ccd(
                imgs, filtered_spi, min_stars_per_ccd=min_stars_split_ccd)
            # remove_images may also name single chips (e.g. j9gz04tsq_hi): those can
            # only be matched after the split (exposure names are handled above)
            if remove_images is not None:
                _drop_chips = {n for n in remove_images if n.endswith(('_hi', '_lo'))}
                if _drop_chips:
                    filtered_spi = {n: v for n, v in filtered_spi.items() if n not in _drop_chips}
                    imgs = {n: v for n, v in imgs.items() if n in filtered_spi}
                    print(f"  remove_images: {len(_drop_chips)} chip name(s) removed after the CCD split")
            image_names = sorted(filtered_spi.keys())
            star_id_to_idx, image_names, star_in_image = build_index_maps(
                filtered_spi, gaia_catalog)

    else:
        if images is not None or remove_images is not None or restrict_filters is not None or restrict_instdet is not None or split_ccd:
            raise SystemExit('telescope mode without HST: HST image selections (--bp3m_images, --remove_images, filters, instdet, split_ccd) do not apply')
        gaia_catalog, _tel_gaia_tables = _tel_seed(data_root, field_name, gaia_csv)
        imgs, filtered_spi, image_names = {}, {}, []

    # ── Ground-survey detectors as jointly-solved images (--use_cfht, --use_lsst) ──
    # Positions only — the Gaia+ground astrometric solutions are NOT priors on
    # the stars. Image params init from the bulk posteriors with widths
    # inflated x <survey>_prior_inflate (posterior widths would double-count the
    # shared Gaia stars). Faint HST+ground stars join the star list with flat
    # PM/plx priors (2p handling).  One implementation for every survey
    # (bp3m.data_loader_ground); faint stars are linked across surveys.
    _ground = []
    if use_cfht and cfht_dir is not None:
        from bp3m.pipeline.ground_stores import CFHTStore
        _ground.append((CFHTStore(cfht_dir), cfht_prior_inflate))
    if use_lsst and lsst_dir is not None:
        _lroot = Path(lsst_dir) / 'fields' / field_name
        if _lroot.is_dir():
            from bp3m.pipeline.ground_stores import LSSTStore
            _ground.append((LSSTStore(_lroot), lsst_prior_inflate))
        else:
            print(f'  use_lsst: no LSST store at {_lroot} — run Step 4e first')
    if use_euclid and euclid_dir is not None:
        _eroot = Path(euclid_dir) / 'bp3m' / field_name
        if (_eroot / 'units.csv').exists():
            from bp3m.pipeline.euclid_store import EuclidStore
            _ground.append((EuclidStore(_eroot, tag=euclid_tag), euclid_prior_inflate))
        else:
            raise SystemExit(f'--use_euclid: no Euclid prep at {_eroot} (units.csv) -- run Step 4f first '
                             f'(11-28: no silent fit without Euclid)')
    elif use_euclid:
        raise SystemExit('--use_euclid without --euclid_dir')
    if _ground and not _tel_hst(_tel):
        imgs, filtered_spi, gaia_catalog, _maps = _tel_join(data_root, field_name, gaia_catalog, _ground)
        star_id_to_idx, image_names, star_in_image = _maps
    elif not _tel_hst(_tel):
        raise SystemExit('telescope mode without HST: no ground store could be loaded')
    elif _ground:
        from bp3m.pipeline.ground_join import join_ground
        imgs, filtered_spi, gaia_catalog, _maps = join_ground(
            data_root, field_name, imgs, filtered_spi, gaia_catalog, _ground,
            pos_err_floor, pos_corr_table=pos_corr_table, pos_corr_model=pos_corr_model,
            exclude_extended=not ground_extended_align)
        if _maps is not None:
            star_id_to_idx, image_names, star_in_image = _maps

    # ── Gaia stars without any image detection (src_1116_gonly; BP3M_GAIA_ONLY_STARS=1) ──
    from bp3m.pipeline.gaia_only import config_from_env as _go_cfg, add_gaia_only_stars as _go_add, \
        mark_detection_free as _go_mark
    _go_info = None
    _go_c = _go_cfg()
    if _go_c is not None:
        if images is not None and len(images) == 1:
            print("  BP3M_GAIA_ONLY_STARS=1 ignored for a single-image (indv) fit")
        else:
            gaia_catalog, _go_info = _go_add(data_root, field_name, gaia_catalog, _go_c)
            from bp3m.data_loader_flc import build_index_maps as _bim_go
            star_id_to_idx, image_names, star_in_image = _bim_go(filtered_spi, gaia_catalog)
            if extra_run_config is None:
                extra_run_config = {}
            extra_run_config = {**extra_run_config, 'gaia_only_stars': _go_info}

    # ── 12-27 (audit review 232 item 1): field modes for the Gaia stars another telescope brings in ──────────
    # ground_join / join_ground_only re-admit Gaia stars seen only by the store's units (outside the HST footprints).  With d4k
    # field modes they must be in the mode file like every other Gaia star with a PM, or the solver refuses the fit (1386zn).
    # HST-only runs do not come here: their file is settled by Step 4g of bp3m_run from the HST match tables, as before.
    from bp3m import gaia_d4k as _d4k_cov
    if _ground or _d4k_cov._PENDING_COVER_IDS is not None:      # ids handed on by Step 4g are settled here even if no store loaded
        from bp3m.gaia_model import current as _gm_cov
        if _d4k_cov.modes_on(_gm_cov()):
            from bp3m.pipeline.telescopes import gaia_tables as _tel_tabs_cov
            _d4k_cov.cover_catalogue(gaia_catalog, [str(p) for p in _tel_tabs_cov(data_root, field_name, gaia_csv)],
                                     what='joint catalogue with ' + (', '.join(type(_s).__name__ for _s, _ in _ground) or 'no store loaded'))

    # ── Initialise solver ─────────────────────────────────────────────────────
    # Skew prior: with a learned GDC correction the ACS time-dependent skew is
    # removed and the Phase D width applies; without one the raw TDD (~1e-4) must
    # stay free (instrument_config, 2026-09-30).  CLI --prior_sigma_skew overrides.
    _skew_hst_only = False   # d4k-jwst merge: the GDC model corrects HST positions only
    from bp3m.hst_prior import model_path as _hp_path, check_consistent as _hp_check
    _hp_check(pos_corr_model)   # 11-27: widths only with the correction + gauge_ref they were measured for
    if prior_sigma_skew is None and pos_corr_model and _hp_path() is None:   # 11-27: with --hst_prior_model the per-detector skew width applies
        from bp3m.instrument_config import SIGMA_SKEW_CORRECTED
        prior_sigma_skew = SIGMA_SKEW_CORRECTED
        _skew_hst_only = True     # the model corrects HST positions only
        print(f"  skew prior: pos_corr_model applied -> sigma_skew = {prior_sigma_skew:g}")
    if use_sparse and fit_epoch_distortion:
        raise ValueError("--fit_epoch_distortion is not supported with --sparse yet")
    SolverClass = BP3MSolverSparse if use_sparse else BP3MSolver
    solver = SolverClass(imgs, filtered_spi, gaia_catalog,
                          star_id_to_idx, image_names, star_in_image,
                          poly_order=poly_order,
                          exclude_2p_from_alignment=exclude_2p_from_alignment,
                          prior_sigma_rot_deg=prior_sigma_rot_deg,
                          prior_sigma_scale=prior_sigma_scale,
                          prior_sigma_skew=prior_sigma_skew,
                          prior_sigma_skew_hst_only=_skew_hst_only,
                          prior_sigma_pointing=prior_sigma_pointing,
                          prior_sigma_pair_rot_deg=prior_sigma_pair_rot_deg,
                          prior_sigma_pair_scale=prior_sigma_pair_scale,
                          prior_sigma_pair_skew=prior_sigma_pair_skew,
                          prior_sigma_pair_pointing=prior_sigma_pair_pointing,
                          use_pair_prior=use_pair_prior,
                          fit_chip_offset=fit_chip_offset,
                          prior_sigma_chip_px=prior_sigma_chip_px,
                          jwst_link=jwst_link,
                          jwst_link_sigma_module_mas=jwst_link_sigma_module_mas,
                          jwst_link_sigma_visit_mas=jwst_link_sigma_visit_mas,
                          fit_epoch_distortion=fit_epoch_distortion,
                          epoch_dist_order=epoch_dist_order,
                          epoch_gap_days=epoch_gap_days,
                          epoch_dist_sigma_mas=epoch_dist_sigma,
                          epoch_breaks=epoch_breaks,
                          epoch_dist_min_images=epoch_dist_min_images,
                          epoch_dist_groupby=epoch_dist_groupby)

    print(f"  Stars: {solver.n_stars}   Images: {solver.n_images}")
    _go_mark(solver, _go_info)

    # ── Calibration D prior import (--epoch_dist_prior) ─────────────────────
    # Recentre each matching D-group prior on IVW-combined calibration
    # coefficients (same inst/det/chip/filter, |dmjd|<183 d), widths =
    # combined sigma x inflate (transfer error dominates coefficient noise).
    if epoch_dist_prior and getattr(solver, 'n_ed', 0):
        import pandas as _pd
        _cal = _pd.concat([_pd.read_csv(_p) for _p in
                           str(epoch_dist_prior).split(',')],
                          ignore_index=True)
        # vet: same thresholds as the GDC-delta exporter
        _gs = (_cal.groupby(['instrument', 'detector', 'chip', 'filter',
                             'group'])
                   .agg(sig=('sigma_px', 'median'),
                        amp=('coeff_px', lambda v: abs(v).max()))
                   .reset_index())
        _bad = _gs[(_gs.sig > 0.05) | (_gs.amp > 0.15)]
        if len(_bad):
            _cal = _cal.merge(_bad.assign(_bad=True)
                              .drop(columns=['sig', 'amp']),
                              on=['instrument', 'detector', 'chip', 'filter',
                                  'group'], how='left')
            _cal = _cal[_cal._bad.isna()]
        _n_set = 0
        for _g, _grp in enumerate(solver.ed_groups):
            _m = _cal[(_cal.instrument == _grp['instrument'])
                      & (_cal.detector == _grp['detector'])
                      & (_cal.chip == _grp['chip'])
                      & (_cal['filter'] == _grp['filter'])
                      & (abs(_cal.mean_mjd - _grp['mean_mjd']) < 183.0)]
            if not len(_m):
                continue
            _vs, _ws = [], []
            for _, _gg in _m.groupby(['group'], sort=False):
                if len(_gg) != solver.ED_K:
                    continue
                _vs.append(_gg.coeff_px.to_numpy())
                _ws.append(1.0 / np.maximum(_gg.sigma_px.to_numpy(),
                                            1e-4) ** 2)
            if not _vs:
                continue
            _vs = np.array(_vs); _ws = np.array(_ws)
            _mu = (_vs * _ws).sum(axis=0) / _ws.sum(axis=0)
            _sig = np.sqrt(1.0 / _ws.sum(axis=0)) * epoch_dist_prior_inflate
            solver.set_epoch_dist_prior(_g, _mu, _sig)
            _n_set += 1
        print(f"  epoch_dist_prior: recentred {_n_set}/{len(solver.ed_groups)}"
              f" D-group priors on calibration values "
              f"(inflate x{epoch_dist_prior_inflate})")

    # 11-28 (fix 5 / fix 6): what the HST noise model and the learned GDC correction did NOT cover in this fit (counted,
    # recorded in run_config.json, WARNING printed)
    from bp3m import hst_noise as _hn_mod
    _hn_uncovered = _hn_mod.uncovered_counts(imgs, filtered_spi)
    _hn_unc_floor = _hn_mod.uncovered_floor(pos_err_floor) if _hn_mod.model_path() else None
    from bp3m.pos_corr_basis import status_summary as _pc_summary
    _pc_status = _pc_summary(imgs) if pos_corr_model else None
    from bp3m import run_provenance as _prov

    _indv_init_stats = None
    if use_indv_outputs:
        _indv_init_stats = _apply_indv_init(
            solver, image_names, data_root, field_name,
            indv_results_name=indv_results_name,
            run_settings=_indv_run_settings(
                gaia_csv=gaia_csv, pos_corr_model=pos_corr_model, pos_err_floor=pos_err_floor, poly_order=poly_order,
                fit_chip_offset=fit_chip_offset, split_ccd=split_ccd, pos_corr_table=pos_corr_table,
                exclude_2p_from_alignment=exclude_2p_from_alignment,
                prior_hyperparams_cli={
                    'sigma_rot_deg': prior_sigma_rot_deg, 'sigma_scale': prior_sigma_scale,
                    'sigma_skew': prior_sigma_skew, 'sigma_pointing_mas': prior_sigma_pointing,
                    'sigma_chip_px': prior_sigma_chip_px}))

    # ── QSO anchor prior injection ────────────────────────────────────────────
    # Replaces the diffuse global prior on PM+parallax with a tight secular-
    # aberration prior for vetted QSO anchors (inject_qso_anchors; v2 injects the same files, 11-28).
    print("\n  QSO anchor priors:")
    _injected_qso_ids = []
    _anchor_paths_used = []
    if use_qso_anchors:
        if qso_anchors_csv is not None:
            # Accept a single Path/str or a list of paths (multi-pointing)
            _anchor_paths = (
                [Path(p) for p in qso_anchors_csv]
                if isinstance(qso_anchors_csv, list)
                else [Path(qso_anchors_csv)]
            )
            from bp3m.gaia_model import check_anchor_files as _gm_check_anchors
            _gm_check_anchors(_anchor_paths)      # explicit files must exist (and be the model copy's own): no silent drop
        else:
            from .qso_vetting import find_qso_anchors
            _p = find_qso_anchors(Path(output_dir) / field_name / _gaia_subdir(), field_name)
            _anchor_paths = [_p] if _p is not None and _p.exists() else []
        _anchor_paths_used = list(_anchor_paths)
        if _anchor_paths:
            _injected_qso_ids = inject_qso_anchors(solver, star_id_to_idx, _anchor_paths, output_bp3m, 'alignment')
        else:
            print(f"    QSO anchor file not found")
            print(f"    Re-run from Phase 1 to generate it (or pass --no_qso_anchors)")
    else:
        print("    Disabled (--no_qso_anchors)")

    if gaia_epoch_obs:
        solver._add_gaia_epoch_obs(gaia_epoch_obs)

    # ── Fit ───────────────────────────────────────────────────────────────────
    clip = clip_sigma if clip_sigma > 0 else None
    t0 = time.time()
    r_hat, C_r, v_hat, C_vT, a_arr, K_img, _ = solver.fit(
        adaptive_delta=test_hysteresis_delta,
        min_align_demote=min_align_demote,
        n_iter=n_iter,
        clip_sigma=clip,
        inflate_hst_errors=inflate_hst_errors,
        two_phase_align=two_phase_align,
        inflate_alpha_max=inflate_alpha_max,
        prefilter=not no_prefilter,
        prefit_clean_iters=prefit_clean_iters,
        prefit_clean_sigma=prefit_clean_sigma,
        mask_tol_frac=mask_tol_frac,
        use_influence_clip=use_influence_clip,
        influence_k=influence_k,
        influence_floor_sr=influence_floor_sr,
        influence_floor_sd=influence_floor_sd,
        influence_raw_cooks_d=influence_raw_cooks_d,
        verbose_tests=verbose_tests,
        use_two_tier=use_two_tier,
        no_align_prior=no_align_prior,
    )
    print(f"  Fit completed in {time.time()-t0:.1f}s")
    C_r = _demoted_indv_covariance(solver, image_names, C_r)
    import os as _os_ea
    if _os_ea.environ.get('BP3M_EUCLID_ANCHOR', '') == '1':          # 11-17 src_1117_eanchor: per-image anchoring class in the outputs
        from bp3m.pipeline import euclid_anchor as _ea
        _ea_tab = _ea.run_class_table(data_root / field_name, image_names, imgs)
        _ea_tab.to_csv(output_bp3m / 'image_anchor_classes.csv', index=False)
        if _ea.LAST_JOIN.get('_extended'):
            pd.DataFrame({'star_id': sorted(_ea.LAST_JOIN['_extended'])}).to_csv(output_bp3m / 'euclid_extended_star_ids.csv', index=False)
        extra_run_config = {**(extra_run_config or {}), 'euclid_anchor': {
            'env': 'BP3M_EUCLID_ANCHOR=1', 'pm_tol_masyr': _ea.pm_tol(),
            'n_by_class': _ea_tab.loc[_ea_tab.in_solve, 'anchor_class'].value_counts().to_dict()}}
        print(f"  euclid_anchor: image_anchor_classes.csv written ({_ea_tab.loc[_ea_tab.in_solve, 'anchor_class'].value_counts().to_dict()})")

    # ── Sample posteriors ─────────────────────────────────────────────────────
    if mcmc_posteriors:
        print(f"  Drawing {n_samples} posterior samples (MCMC marginalisation)...")
        _, v_mean, v_cov = solver.sample_posteriors(
            r_hat, C_r, a_arr, K_img, C_vT, n_samples=n_samples)
    else:
        print(f"  Computing analytic marginalised posteriors...")
        v_mean, v_cov = solver.compute_analytic_posteriors(r_hat, C_r, a_arr, K_img, C_vT)

    # ── Save results ──────────────────────────────────────────────────────────
    _save_results(
        output_bp3m, solver, imgs, gaia_catalog, image_names,
        r_hat, C_r, v_hat, C_vT, v_mean, v_cov, K_img, a_arr,
        run_config={
            **(extra_run_config or {}),
            'telescopes': (sorted(_tel) if _tel is not None else None),          # 11-24 ev16 (None = legacy HST-based mode)
            'telescope_gaia_tables': _tel_gaia_tables,
            'ground_prior_own': __import__('os').environ.get('BP3M_LEGACY_GROUND_PRIOR', '') != '1',   # 11-24 ev16 per-telescope priors
            'use_indv_outputs': use_indv_outputs,
            # ground surveys joined (2026-11-12): the pop fit rebuilds the same stores from this list
            'ground_surveys': [dict(label=_st.label, root=str(_st.root), prior_inflate=float(_inf)) for _st, _inf in _ground],
            'gaia_model': getattr(getattr(solver, 'gaia_model', None), 'spec', None),
            **{k: v for k, v in __import__('bp3m.gaia_model', fromlist=['provenance']).provenance().items() if k != 'gaia_model'},
            'pos_corr_table': (str(pos_corr_table) if pos_corr_table else None),
            'pos_corr_model': (str(pos_corr_model) if pos_corr_model else None),
            'epoch_dist_prior': (str(epoch_dist_prior)
                                 if epoch_dist_prior else None),
            'pos_err_floor': pos_err_floor,
            'bp3m_min_stars': bp3m_min_stars,
            'remove_images': (sorted(remove_images) if remove_images else None),
            'prefit_clean_iters': prefit_clean_iters,
            'gaia_csv': ([str(p) for p in gaia_csv]
                         if isinstance(gaia_csv, (list, tuple))
                         else (str(gaia_csv) if gaia_csv is not None else None)),
            'test_hysteresis_delta': test_hysteresis_delta,
            'min_align_demote': min_align_demote,
            'indv_init_stats': _indv_init_stats,
            'n_iter':       n_iter,
            'n_samples':    n_samples,
            'clip_sigma':   clip_sigma,
            'split_ccd':    split_ccd,
            'inflate_hst_errors': inflate_hst_errors,
            'two_phase_align': two_phase_align,
            'fit_epoch_distortion': fit_epoch_distortion,
            'epoch_dist_order': epoch_dist_order,
            'epoch_gap_days': epoch_gap_days,
            'epoch_dist_sigma_mas': epoch_dist_sigma,
            'epoch_breaks': list(epoch_breaks) if epoch_breaks else [],
            'epoch_dist_min_images': epoch_dist_min_images,
            'epoch_dist_groupby': epoch_dist_groupby,
            'n_epoch_dist_groups': len(getattr(solver, 'ed_groups', [])),
            'poly_order':   poly_order,
            'fit_chip_offset': fit_chip_offset,
            # 11-28 audit A11 / fix 3: every remaining result-affecting setting of this fit, so v2 / cross-match / pop fit /
            # CTE / rotation inherit (or verify) it instead of re-deriving it from their own CLI defaults
            'min_stars_split_ccd': min_stars_split_ccd,
            'use_sparse': use_sparse,
            'no_prefilter': no_prefilter,
            'prefit_clean_sigma': prefit_clean_sigma,
            'mask_tol_frac': mask_tol_frac,
            'inflate_alpha_max': inflate_alpha_max,
            'fit_stop': getattr(solver, 'fit_stop', None),      # 12-24: set only with BP3M_PARAM_SETTLE (how the loop ended; settled or not)
            'use_influence_clip': use_influence_clip,
            'influence_k': influence_k,
            'influence_floor_sr': influence_floor_sr,
            'influence_floor_sd': influence_floor_sd,
            'influence_raw_cooks_d': influence_raw_cooks_d,
            'use_two_tier': use_two_tier,
            'no_align_prior': no_align_prior,
            'exclude_2p_from_alignment': exclude_2p_from_alignment,
            'exclude_extended': not ground_extended_align,
            'use_cfht': bool(use_cfht), 'cfht_dir': (str(cfht_dir) if cfht_dir is not None else None),
            'cfht_prior_inflate': cfht_prior_inflate,
            'use_lsst': bool(use_lsst), 'lsst_dir': (str(lsst_dir) if lsst_dir is not None else None),
            'lsst_prior_inflate': lsst_prior_inflate,
            'use_euclid': bool(use_euclid), 'euclid_dir': (str(euclid_dir) if euclid_dir is not None else None),
            'euclid_prior_inflate': euclid_prior_inflate, 'euclid_tag': euclid_tag,
            'use_delve': bool(use_delve), 'delve_use_for_align': bool(delve_use_for_align),
            'use_qso_anchors': bool(use_qso_anchors),
            'qso_anchors_files': [str(p) for p in _anchor_paths_used],
            'qso_anchors_injected': len(_injected_qso_ids),
            'indv_results_name': (indv_results_name or __import__('bp3m.gaia_release', fromlist=['recorded']).results_name('BP3M_indv_results')) if use_indv_outputs else None,
            'restrict_filters': (sorted(restrict_filters) if restrict_filters else None),
            'restrict_instdet': (sorted(restrict_instdet) if restrict_instdet else None),
            'images': (sorted(images) if images is not None else None),
            'hst_noise_uncovered': _hn_uncovered,
            'hst_noise_uncovered_floor_px': _hn_unc_floor,
            'pos_corr_status': _pc_status,
            'pos_corr_orbit': (__import__('bp3m.pos_corr_basis', fromlist=['orbit_summary']).orbit_summary(imgs) if pos_corr_model else None),
            'pos_corr_orbit_table': __import__('bp3m.orbit_table', fromlist=['record']).record(pos_corr_model),     # path + sha256; not compared
            'bp3m_env': _prov.env_record(),
            'code': _prov.code_record(),                       # 12-23 (audit T1): commit / dirty flag / hash of the code imported
            # 11-29 (decision 9): the cross-match files this fit read (path, key, kind, sha256); every downstream stage
            # (v2 cross-match, pop fit, CTE, rotation, egsf, ...) uses exactly these
            'match_files': __import__('bp3m.match_files', fromlist=['record']).record(
                image_names, Path(output_dir) / field_name / 'HST' / 'mastDownload' / 'HST'),
            # 11-28 (Euclid agent, item 4): the Euclid store(s) and their calibration_t14x2.json digests
            'euclid_stores': {str(_st.root): {'label': _st.label, 'tag': getattr(_st, 'tag', None),
                                              'pos_floor_mas': getattr(_st, 'pos_floor_mas', None),
                                              'calibration': getattr(_st, 'calibration', None)}
                              for _st, _inf in _ground if str(getattr(_st, 'label', '')).startswith('euclid')},
            'model_file_sha256': _prov.model_files(pos_corr_model=pos_corr_model,
                                                   ground_roots=[str(_st.root) for _st, _inf in _ground],
                                                   qso_anchor_files=_anchor_paths_used),
        },
    )

    # ── Star influence ────────────────────────────────────────────────────────
    print("  Computing star influence metrics...")
    try:
        import pandas as _pd
        influence_df = solver.compute_star_influence(r_hat, C_r, a_arr)
        influence_df.to_csv(output_bp3m / "star_influence.csv", index=False)
        print(f"  Saved: star_influence.csv  ({len(influence_df)} star-image pairs)")

        if not no_plots and plot_influence:
            from bp3m.plot_influence import plot_influence_diagnostics
            plot_dir = output_bp3m / "plots"
            plot_dir.mkdir(exist_ok=True)
            plot_influence_diagnostics(influence_df, plot_dir)
    except Exception as _exc:
        print(f"  WARNING: star influence computation failed — {_exc}")
        import traceback; traceback.print_exc()

    # ── Diagnostic plots ──────────────────────────────────────────────────────
    if not no_plots:
        try:
            from bp3m.pipeline.plot_results import make_plots
            print("  Generating diagnostic plots...")
            make_plots(solver, imgs, gaia_catalog,
                       r_hat, v_hat, v_mean, v_cov, C_vT, C_r,
                       output_dir=output_bp3m,
                       plot_residuals=plot_residuals,
                       qso_anchor_ids=_injected_qso_ids)
        except Exception as exc:
            print(f"  WARNING: plots failed — {exc}")

    if checkpoint_dir is not None:
        from bp3m.checkpointing import save_inputs, save_results as _save_ckpt
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
        save_inputs(solver, checkpoint_dir)
        _save_ckpt(r_hat, C_r, v_hat, v_mean, v_cov, C_vT,
                   K_img, solver, checkpoint_dir)

    print(f"\n  Results written to: {output_bp3m}")
    return output_bp3m


def inject_qso_anchors(solver, star_id_to_idx, anchor_paths, out_dir, stage='alignment'):
    """Tight secular-aberration prior for the vetted QSO anchors of anchor_paths (Quaia / MILLIQUAS / CRF3 match AND
    astrometric pass; model-copy domain cut): adds sigma_kappa^-2 to the PM rows of C_survey_inv and the matching
    secular-aberration RHS to C_survey_inv_dot_v (the Gaia measurement contribution stays unchanged).  Writes
    qso_anchors_used.csv into out_dir.  Returns the injected source_ids.  (Moved out of run_alignment 11-28 so bp3m-v2
    injects exactly the v1 anchors.)"""
    import pandas as _qpd
    _qdf_parts = [_qpd.read_csv(p, dtype={'source_id': 'int64'}) for p in anchor_paths]
    _qdf = (_qpd.concat(_qdf_parts, ignore_index=True).drop_duplicates('source_id') if len(_qdf_parts) > 1
            else _qdf_parts[0])
    _n_gaia_candidates = len(_qdf)
    _qdf_ok = _qdf[_qdf['is_qso_anchor'].fillna(False)]
    from bp3m.gaia_model import apply_anchor_domain as _gm_anchor_domain
    _qdf_ok = _gm_anchor_domain(_qdf_ok, stage)
    _n_anchors = len(_qdf_ok)

    # Breakdown: quaia / milliquas / crf
    _n_quaia = int(_qdf_ok.get('quaia_match', _qpd.Series(False)).sum())
    _n_mq = int(_qdf_ok.get('milliquas_match', _qpd.Series(False)).sum())
    _n_crf = int(_qdf_ok.get('gaia_crf_source', _qpd.Series(False)).sum())
    _n_5p = int(_qdf['has_5p_solution'].sum())
    _n_astrom = int(_qdf['astrometric_pass'].sum())

    print(f"    Gaia qso_candidates in field:  {_n_gaia_candidates}")
    print(f"    With 5p/6p Gaia solution:      {_n_5p}")
    print(f"    Astrometric cut survivors:     {_n_astrom}  "
          f"(|Δv|_Mahal < 3σ vs secular aberration + zero parallax)")
    print(f"    Quaia (source_id match):       "
          f"{int(_qdf['quaia_match'].sum())} candidates  →  {_n_quaia} anchors")
    print(f"    MILLIQUAS (RA/Dec match):      "
          f"{int(_qdf['milliquas_match'].sum())} candidates  →  {_n_mq} anchors")
    if _n_crf:
        print(f"    Gaia CRF3 (highest purity):    {_n_crf} anchors")
    print(f"    Vetted QSO anchors total:      {_n_anchors}  "
          f"(catalog match AND astrometric pass)")

    _sigma_qso_pm_inv_sq = (3.5e-4) ** -2
    _sigma_qso_plx_inv_sq = (1.0e-3) ** -2
    _injected = []
    for _, _qrow in _qdf_ok.iterrows():
        _sidx = star_id_to_idx.get(int(_qrow['source_id']))
        if _sidx is None:
            continue
        _pmra_ab = float(_qrow['pmra_aberr_uas']) * 1e-3
        _pmdec_ab = float(_qrow['pmdec_aberr_uas']) * 1e-3
        # NOTE (deliberate asymmetry): this tightens the SOLVE prior
        # (C_survey_inv / C_survey_inv_dot_v) but not v_prior/C_prior,
        # so test 1 still measures QSO stars against the Gaia
        # measurement alone.  A QSO pulled to the aberration PM is thus
        # judged for consistency with Gaia, not with its own anchor —
        # the test stays independent of the prior being imposed.
        solver.C_survey_inv[_sidx, 2, 2] += _sigma_qso_pm_inv_sq
        solver.C_survey_inv[_sidx, 3, 3] += _sigma_qso_pm_inv_sq
        solver.C_survey_inv[_sidx, 4, 4] += _sigma_qso_plx_inv_sq
        solver.C_survey_inv_dot_v[_sidx, 2] += _sigma_qso_pm_inv_sq * _pmra_ab
        solver.C_survey_inv_dot_v[_sidx, 3] += _sigma_qso_pm_inv_sq * _pmdec_ab
        _injected.append(int(_qrow['source_id']))

    from bp3m.gaia_model import write_anchors_used as _gm_anchors_used
    _gm_anchors_used(out_dir, _injected, stage, anchor_paths)
    if _injected:
        print(f"    Injected into {stage}:       {len(_injected)}  "
              f"(σ_κ = 0.35 µas/yr, σ_plx = 1 µas)")
    else:
        print(f"    Injected into {stage}:       0  "
              f"(none of the {_n_anchors} vetted anchors are in the HST field)")
    return _injected


# ── Prior fallback ───────────────────────────────────────────────────────────

def _apply_prior_fallback(v_cov_full, v_mean, C_prior_arr, v_prior_arr,
                          failed_prior_test=None, reason_out=None):
    """Return (v_cov_full, v_mean) with prior fallback applied in-place on copies.

    Stars get their posterior replaced with the prior when any of:
      1. Full 5D determinant: posterior less informative than prior.
      2. PM 2×2 block determinant: posterior PM less informative (catches cases
         where position improvement masks PM degradation from C_extra).
      3. failed_prior_test: star failed the Gaia-prior chi2 test (Gaia-
         incompatible) in the final iteration — the posterior mean is
         inconsistent with the prior regardless of covariance size.
    """
    v_cov_full = v_cov_full.copy()
    v_mean     = v_mean.copy()

    # Full 5D determinant check
    sign_post,  logdet_post  = np.linalg.slogdet(v_cov_full)
    sign_prior, logdet_prior = np.linalg.slogdet(C_prior_arr)
    use_prior = (sign_post > 0) & (sign_prior > 0) & (logdet_post > logdet_prior)

    # PM 2×2 block check (catches degradation hidden by position improvement)
    sign_pm_post,  logdet_pm_post  = np.linalg.slogdet(v_cov_full[:, 2:4, 2:4])
    sign_pm_prior, logdet_pm_prior = np.linalg.slogdet(C_prior_arr[:, 2:4, 2:4])
    use_prior_pm = ((sign_pm_post > 0) & (sign_pm_prior > 0) &
                    (logdet_pm_post > logdet_pm_prior))
    use_prior |= use_prior_pm

    # Stars that failed the Gaia-prior chi2 test — posterior inconsistent with prior
    if failed_prior_test is not None:
        use_prior |= failed_prior_test

    if reason_out is not None:
        # 12-24 (audit POP-05 / LV-1): why a row is the prior.  Bits: 1 = 5D determinant (posterior not tighter than the
        # prior), 2 = PM-block determinant, 4 = failed the Gaia-prior chi2 test.  Output only.
        _r = ((sign_post > 0) & (sign_prior > 0) & (logdet_post > logdet_prior)).astype(np.int64) + 2 * use_prior_pm.astype(np.int64)
        if failed_prior_test is not None:
            _r = _r + 4 * np.asarray(failed_prior_test, bool).astype(np.int64)
        reason_out['reason'] = _r

    if use_prior.any():
        v_cov_full[use_prior] = C_prior_arr[use_prior]
        v_mean[use_prior]     = v_prior_arr[use_prior]

    # The mask is returned so callers can RECORD which stars were replaced —
    # silent replacement left downstream consumers no way to tell a fitted
    # posterior from a prior echo.
    return v_cov_full, v_mean, use_prior


# ── Internal: write result CSVs and npy ─────────────────────────────────────

def compute_chi2_per_star(solver, r_hat, v_hat, image_names, use_key='use_for_astrom'):
    """Per-star chi2 using given transformation r_hat and astrometry v_hat.

    chi2_i = sum_{j: use[j]} resid_j @ C_hst_j_inv @ resid_j
    where resid_j = x_j^obs - (X_j @ r_k - JU_j @ v_hat_i)

    Returns
    -------
    chi2 : (n_stars,) float  — summed chi2 per star
    n_det : (n_stars,) int   — number of detections included
    """
    n_stars = solver.n_stars
    chi2 = np.zeros(n_stars)
    n_det = np.zeros(n_stars, dtype=int)

    for j, img in enumerate(image_names):
        d = solver._img_data.get(img)
        if d is None:
            continue
        use = d.get(use_key, d['use_for_fit'])
        if not use.any():
            continue

        r_j    = r_hat[j * solver.N_R:(j + 1) * solver.N_R]
        sidx   = d['sidx'][use]
        xys    = d['xys'][use]
        X_mat  = d['X_mat'][use]
        JU     = d['JU'][use]
        # Covariance must live in the same frame as the residual.  The residual
        # below is in Gaia pseudo-image coordinates, but C_hst is the DETECTOR-
        # frame covariance; using it directly rotates the error ellipse by the
        # image rotation (up to the full orientation for HST), biasing chi2 for
        # any anisotropic C_hst.  _compute_Cs applies Cs = J C_hst J^T, exactly
        # as compute_residuals does.  (Still the inflated C_hst — bp3m's chi2
        # convention measures against the applied error model.)
        Cs     = solver._compute_Cs(img, r_j)[use]   # (n, 2, 2), pseudo frame
        C_inv  = np.linalg.inv(Cs)                   # (n, 2, 2)

        v_star = v_hat[sidx]               # (n, 5)
        motion = np.einsum('nij,nj->ni', JU, v_star)   # (n, 2)
        x_pred = np.einsum('nkl,l->nk', X_mat, r_j) - motion  # (n, 2)
        resid  = xys - x_pred              # (n, 2)

        chi2_det = np.einsum('ni,nij,nj->n', resid, C_inv, resid)
        np.add.at(chi2, sidx, chi2_det)
        np.add.at(n_det, sidx, 1)

    return chi2, n_det


def _demoted_indv_covariance(solver, image_names, C_r):
    """Demoted (astrometry-only) images kept their warm-start r (the indv solution); give them that
    solution's covariance instead of the prior.  Cross-terms with other images are zeroed (the indv
    fit is independent of them).  Applied before the star posteriors, so PM marginalisation uses it."""
    dem = getattr(solver, '_align_demoted', set()) or set()
    blocks = getattr(solver, '_indv_C_r', {}) or {}
    if not dem or not blocks:
        return C_r
    nr = solver.N_R; C_r = np.array(C_r, copy=True); n = 0
    names = list(getattr(solver, 'image_names', None) or image_names)   # C_r follows the solver's image order
    for img in sorted(dem):
        if img not in blocks or img not in names:
            continue
        j = names.index(img); sl = slice(j * nr, (j + 1) * nr)
        C_r[sl, :] = 0.0; C_r[:, sl] = 0.0; C_r[sl, sl] = blocks[img]; n += 1
    if n:
        print(f"  {n} demoted image(s): covariance = their indv posterior (not the prior); "
              f"{len(dem) - n} without an indv block keep the prior")
    return C_r


# Individual-fit version: bump when the single-image fit or its outputs change, so cached indv
# results whose matched_gaia.csv md5 is unchanged are still refit (run_config 'indv_fit_version').
#   2 = 2026-10-01: Phase-0 pre-filter fix (51e5dba), gdc_labels.csv.gz export, pos_corr_model in key
#   3 = 2026-11-11: reference-domain cut (model copies: 5p/6p Gaia astrometry outside v3_domain not used)
# (moved here from bp3m_run.py 11-28 so the joint warm start can check it; bp3m_run imports it)
INDV_FIT_VERSION = 3

# 11-28 (audit A2 / A10): result-affecting keys of the indv fit's run_alignment kwargs (bp3m_run _run_kw).  The indv cache key
# is a sha256 over exactly these (indv_run_kw_sha), so a change of ANY of them refits; the non-listed kwargs are output /
# plotting / logging only (output_dir, field_name, no_plots, plot_*, verbose_tests, checkpoint_dir, image restrictions = None).
INDV_RESULT_KW = (
    'n_iter', 'n_samples', 'mcmc_posteriors', 'clip_sigma', 'poly_order', 'split_ccd', 'min_stars_split_ccd',
    'fit_chip_offset', 'prior_sigma_chip_px', 'pos_corr_model', 'pos_corr_table', 'inflate_hst_errors', 'two_phase_align',
    'fit_epoch_distortion', 'epoch_dist_order', 'epoch_gap_days', 'epoch_dist_sigma', 'epoch_breaks', 'epoch_dist_min_images',
    'epoch_dist_groupby', 'use_sparse', 'use_influence_clip', 'prior_sigma_rot_deg', 'prior_sigma_scale', 'prior_sigma_skew',
    'prior_sigma_pointing', 'inflate_alpha_max', 'influence_k', 'influence_floor_sr', 'influence_floor_sd',
    'influence_raw_cooks_d', 'use_two_tier', 'no_align_prior', 'pos_err_floor', 'qso_anchors_csv', 'use_delve',
    'delve_use_for_align', 'exclude_2p_from_alignment',
)


def indv_run_kw_record(run_kw: dict) -> tuple:
    """(the result-affecting part of an indv fit's run_alignment kwargs as JSON-able values, its sha256)."""
    import json as _json
    import hashlib as _hl

    def _js(v):
        if isinstance(v, Path):
            return str(v)
        if isinstance(v, (list, tuple)):
            return [_js(x) for x in v]
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        return v
    rec = {k: _js(run_kw.get(k)) for k in INDV_RESULT_KW}
    return rec, _hl.sha256(_json.dumps(rec, sort_keys=True).encode()).hexdigest()


def _gaia_md5_of(gaia_csv):
    """md5 of the Gaia file(s) a fit reads (the same string bp3m_run records as the indv 'gaia_csv_md5')."""
    import hashlib as _hl
    paths = gaia_csv if isinstance(gaia_csv, (list, tuple)) else [gaia_csv]
    from bp3m.file_hash import md5 as _fh      # 12-16 ramfix: chunked + memoised (same digest)
    return ','.join(_fh(p) for p in paths
                    if p is not None and Path(p).exists()) or None


def _indv_run_settings(gaia_csv, pos_corr_model, pos_err_floor, poly_order, fit_chip_offset, split_ccd,
                       pos_corr_table, exclude_2p_from_alignment, prior_hyperparams_cli):
    """The joint fit's settings an indv warm start must share (11-28, audit A2): compared per image in _apply_indv_init."""
    return {'gaia_csv_md5': _gaia_md5_of(gaia_csv),
            'pos_corr_model': (str(pos_corr_model) if pos_corr_model else None),
            'pos_corr_table': (str(pos_corr_table) if pos_corr_table else None),
            # 12-27 (audit review 248 item 8): a joint run with more than one image telescope has a floor per telescope
            'pos_err_floor': ({str(k).upper(): float(x) for k, x in pos_err_floor.items()} if isinstance(pos_err_floor, dict)
                              else float(pos_err_floor)),
            'poly_order': int(poly_order),
            'fit_chip_offset': bool(fit_chip_offset),
            'split_ccd': bool(split_ccd),
            'exclude_2p_from_alignment': bool(exclude_2p_from_alignment),
            'prior_hyperparams_cli': dict(prior_hyperparams_cli),
            # 12-24 (audit review 37): the alignment switches every single-image fit must have been made with (the pinned
            # values, NOT the joint fit's own): a field must not hold single-image fits of both kinds unnoticed
            'align_switches': dict(_prov_indv_switches()),
            'indv_fit_version': INDV_FIT_VERSION}


def _prov_indv_switches():
    from bp3m.run_provenance import INDV_SWITCHES
    return INDV_SWITCHES


# legacy value of a setting an older indv run_config does not record (the indv fits of that time never set it)
_INDV_LEGACY = {'pos_corr_table': None, 'exclude_2p_from_alignment': False}


def _indv_settings_mismatch(cfg, want):
    """(list of 'key: indv X != joint Y', list of keys the indv run_config cannot verify) for one indv fit."""
    bad, unver = [], []
    for k, v in want.items():
        if k == 'align_switches':               # recorded effective values; no record = the values before 12-24
            from bp3m.run_provenance import recorded_align_switches
            rec = recorded_align_switches(cfg)
            d = {kk: (rec.get(kk), vv) for kk, vv in v.items() if rec.get(kk) != vv}
            if d:
                bad.append(f'{k}: ' + ', '.join(f'{kk} indv {a} != required {b}' for kk, (a, b) in d.items()))
            continue
        if k == 'prior_hyperparams_cli':
            rec = cfg.get('prior_hyperparams_cli')
            if rec is None:                     # pre-11-27 indv fit: CLI-level widths not recorded
                unver.append(k)
                continue
            d = {kk: (rec.get(kk), vv) for kk, vv in v.items() if rec.get(kk) != vv}
            if d:
                bad.append(f'{k}: ' + ', '.join(f'{kk} indv {a} != joint {b}' for kk, (a, b) in d.items()))
            continue
        if k not in cfg:
            if k in _INDV_LEGACY:
                rec = _INDV_LEGACY[k]
            else:
                unver.append(k); continue
        else:
            rec = cfg[k]
        if k == 'pos_err_floor':
            if isinstance(rec, dict) or isinstance(v, dict):
                # 12-27: each fit's floor against the joint fit's floor of ITS OWN telescope(s); one missing = not the same
                from bp3m.hst_noise import floor_of_telescope as _fot
                _tl = sorted(telescopes_of_image_names(cfg.get('image_names') or [])) or ['HST']
                same = all(_fot(rec, _t) is not None and _fot(v, _t) is not None
                           and abs(_fot(rec, _t) - _fot(v, _t)) < 1e-12 for _t in _tl)
            else:
                same = rec is not None and abs(float(rec) - v) < 1e-12
        elif k in ('fit_chip_offset', 'split_ccd', 'exclude_2p_from_alignment'):
            same = bool(rec) == v
        else:
            same = rec == v
        if not same:
            bad.append(f'{k}: indv {rec!r} != joint {v!r}')
    return bad, unver


def _apply_indv_init(solver, image_names, data_root, field_name, indv_results_name=None, run_settings=None):
    """--use_indv_outputs: warm-start the joint fit from per-image fits.

    Asymmetric trust (2026-09-02 design):
      - r_init            <- indv posterior r (better than transformation.csv)
      - indv-REJECTED detections (present in the indv fit but excluded from
        both alignment and astrometry there): hard-blocked from the joint
        alignment tier (they failed chi2 even under Gaia-propagation-sized
        errors -> near-certain junk).  use_for_align_init_flag is cleared so
        trust-flag re-admission cannot bring them back.
      - indv-ACCEPTED alignment detections: seed the initial use_for_fit mask
        only; the joint tests refine freely (indv vetting is only good to the
        Gaia-propagation error scale).
      - alpha is NOT imported (indv alpha=1 is a blindness artifact).

    Per-image provenance: the indv fit must postdate the current
    matched_gaia.csv (exact md5 when the indv run recorded one) and the match
    sidecar must carry the current xmatch_algo_version.  Failing images fall
    back to the standard initialisation with a reason count.
    """
    import hashlib
    import json as _json
    import pandas as _pd
    from bp3m.pipeline.cross_match import XMATCH_ALGO_VERSION

    # 11-28 (audit A1): the folder named by --indv_results_name (it was always BP3M_indv_results: every r4c_* / Leo I arm with
    # a named indv folder started cold while its run_config said use_indv_outputs: true)
    indv_name = indv_results_name or __import__('bp3m.gaia_release', fromlist=['recorded']).results_name('BP3M_indv_results')   # 12-02: the release's indv dir
    indv_root = Path(data_root) / field_name / indv_name
    if not indv_root.is_dir():
        raise SystemExit(f"--use_indv_outputs: indv folder {indv_root} does not exist (--indv_results_name {indv_results_name!r})")
    print(f"  use_indv_outputs: warm start from {indv_root}")
    from bp3m.data_loader_flc import find_image_dir     # 12-27: each image's folder under its OWN telescope (JWST images always started cold)
    field_dir = Path(data_root) / field_name
    _unverified: dict = {}
    _sol_gid = np.zeros(solver.n_stars, dtype=np.int64)
    for _g, _i in solver.star_id_to_idx.items():
        _sol_gid[int(_i)] = np.int64(_g)

    stats = {'n_warm': 0, 'n_fallback': 0, 'n_rejected_dets': 0,
             'n_seed_dets': 0, 'fallback_reasons': {}}

    def _fb(reason, n=1):
        stats['n_fallback'] += n
        stats['fallback_reasons'][reason] = \
            stats['fallback_reasons'].get(reason, 0) + n

    _hst_unverified: list = []
    bases: dict[str, list] = {}
    for img in image_names:
        base = img[:-3] if img.endswith(('_hi', '_lo')) else img
        bases.setdefault(base, []).append(img)

    for base, subs in sorted(bases.items()):
        # Euclid-anchored images (BP3M_EUCLID_ANCHOR=1 only; the meta key exists nowhere else): never warm-started from an
        # individual fit -- rescued images' indv fits used the Gaia frame Euclid rejected, recovered ones have none
        if solver.images.get(subs[0], {}).get('euclid_anchor_class') in ('euclid_recovered', 'euclid_rescued'):
            _fb('Euclid-anchored (start = anchor)', len(subs)); continue
        d_indv = indv_root / base
        req = [d_indv / f for f in ('image_transformations.csv',
                                    'stellar_astrometry.csv',
                                    'use_for_fit.npz', 'star_indices.npz',
                                    'run_config.json')]
        if not all(f.exists() for f in req):
            _fb('no indv outputs', len(subs)); continue
        from bp3m import match_files as _mfw            # 11-29 (decision 9): the run's keyed / recorded files
        img_dir = find_image_dir(field_dir, base)
        matched = _mfw.path(img_dir, 'matched')
        sidecar = _mfw.path(img_dir, 'status')
        if not matched.exists():
            # 12-27 (audit review 252 item 5): a frame without a Gaia star has no match file and no solution of its own to start from
            _fb('no match file (frame placed by its siblings)' if _mfw.prealign_path(img_dir).exists() else 'no matched_gaia.csv', len(subs)); continue
        try:
            _cfg = _json.load(open(d_indv / 'run_config.json'))
        except Exception:
            _fb('unreadable indv run_config', len(subs)); continue
        if __import__('bp3m.gaia_release', fromlist=['recorded']).recorded(_cfg) != __import__('bp3m.gaia_release', fromlist=['recorded']).current().name:       # 12-02: never seed from another Gaia release's indv fit
            _fb('indv fit on another Gaia release', len(subs)); continue
        _md5_rec = _cfg.get('matched_gaia_md5')
        if _md5_rec is not None:
            if hashlib.md5(matched.read_bytes()).hexdigest() != _md5_rec:
                _fb('matches changed since indv fit (md5)', len(subs)); continue
        elif matched.stat().st_mtime >= (d_indv / 'stellar_astrometry.csv').stat().st_mtime:
            _fb('matches newer than indv fit', len(subs)); continue
        try:
            _ver = _json.load(open(sidecar)).get('params', {}).get('xmatch_algo_version')
        except Exception:
            _ver = None
        if _ver != XMATCH_ALGO_VERSION:
            _fb(f'match algo v{_ver} != v{XMATCH_ALGO_VERSION}', len(subs)); continue
        # Gaia error model (2026-10-28): never warm-start from an indv fit made with another Gaia model
        # (indv run_configs from before the key existed were default-model fits)
        from bp3m.gaia_model import GaiaModel as _GM, parse_recorded as _gm_rec
        _gm_indv = _gm_rec(_cfg.get('gaia_model')).spec
        _gm_now = getattr(getattr(solver, 'gaia_model', None), 'spec', _GM().spec)
        if _gm_indv != _gm_now:
            # 12-23 (audit, sixth review item 3): two mode files of ONE family (<stem>.npz and its _ext<N> copies) are the same
            # model for this image when the shared mode definition is identical and the rows of every star of the indv fit are
            # byte-identical in both files.  Checked per image and counted; anything else starts cold as before.
            _fam_ok, _fam_why = False, None
            try:
                _ga, _gb = _gm_rec(_cfg.get('gaia_model')), _gm_rec(_gm_now)
                if _ga.modes != 'none' and _gb.modes != 'none' and _ga.spec.replace(_ga.modes, '') == _gb.spec.replace(_gb.modes, ''):
                    from bp3m.gaia_d4k import modes_family_equivalent as _mfe
                    _ids_indv = _pd.read_csv(d_indv / 'stellar_astrometry.csv', usecols=['Gaia_id'], dtype={'Gaia_id': np.int64})['Gaia_id'].to_numpy()
                    _ids_now = np.concatenate([_sol_gid[np.asarray(solver._img_data[_s]['sidx'], int)] for _s in subs if _s in solver._img_data] or [np.zeros(0, np.int64)])
                    _fam_ok, _fam_why, _ = _mfe(_ga.modes, _gb.modes, np.r_[_ids_indv, _ids_now])
            except Exception as _e:
                _fam_ok, _fam_why = False, f'family check failed: {type(_e).__name__}'
            if not _fam_ok:
                _fb(f'Gaia model {_gm_indv} != {_gm_now}' + (f' [{_fam_why}]' if _fam_why else ''), len(subs)); continue
            stats['n_modes_family_equal'] = stats.get('n_modes_family_equal', 0) + len(subs)
        # 11-20 (handoff 15, C4): a Gaia model PACKAGE run warm-starts only from indv fits made with the same package, position table
        # and Gaia table (the spec string alone is the same for v3real4c and v3j2cand); a package-free run never from a package fit
        from bp3m.gaia_model import package_key as _gm_pkey, override_files as _gm_ov, files_md5 as _gm_md5
        _pk_now = _gm_pkey()
        if _cfg.get('gaia_package_key') != _pk_now:
            _fb(f"Gaia model package {_cfg.get('gaia_package_key')} != {_pk_now}", len(subs)); continue
        if _pk_now is not None and _cfg.get('gaia_csv_override_md5') != _gm_md5(_gm_ov()):
            _fb('Gaia model table changed since the indv fit (md5)', len(subs)); continue
        # 11-28: HST noise model / prior model / sibling prior of the indv fit must be this run's (hard error otherwise:
        # its outlier flags and transforms were made under another error / prior model); pre-11-28 indv fits do not
        # record them -> counted and warned once below
        from bp3m.hst_prior import check_recorded as _hst_check_rec
        if _hst_check_rec(_cfg, 'bp3m v1 (--use_indv_outputs)', f'indv fit {base}'):
            _hst_unverified.append(base)
        # 11-28 (audit A2): the full settings set of the indv fit must be the joint fit's (Gaia file md5, GDC model + gauge,
        # pseudo-GDC table, floor, poly order, 8p, chip split, 2p exclusion, prior widths, indv fit version)
        if run_settings is not None:
            _bad, _unv = _indv_settings_mismatch(_cfg, run_settings)
            for _k in _unv:
                _unverified[_k] = _unverified.get(_k, 0) + 1
            if _bad:
                _fb('settings differ: ' + _bad[0].split(':')[0], len(subs))
                stats.setdefault('settings_mismatch_examples', {}).setdefault(_bad[0].split(':')[0], f'{base}: {_bad[0]}')
                continue

        it = _pd.read_csv(d_indv / 'image_transformations.csv').set_index('image_name')
        try:
            _Ci_all = np.load(d_indv / 'C_r.npy')
        except Exception:
            _Ci_all = None
        sa = _pd.read_csv(d_indv / 'stellar_astrometry.csv',
                          dtype={'Gaia_id': np.int64})
        uff = np.load(d_indv / 'use_for_fit.npz')
        si  = np.load(d_indv / 'star_indices.npz')
        _ufa_p = d_indv / 'use_for_astrom.npz'
        ufa = np.load(_ufa_p) if _ufa_p.exists() else None
        gids_indv = sa['Gaia_id'].to_numpy(np.int64)

        for sub in subs:
            d = solver._img_data.get(sub)
            if d is None or sub not in it.index or sub not in si.files:
                _fb('sub-image mismatch (chip split?)'); continue
            row = it.loc[sub]
            nr = solver.N_R
            r_vec = np.asarray(d['r_init'], float).copy()
            r_vec[0:4] = [float(row['a']), float(row['b']),
                          float(row['c']), float(row['d'])]
            if nr > 4:
                r_vec[4] = -float(row.get('delta_ra0_mas', 0.0))
            if nr > 5:
                r_vec[5] = -float(row.get('delta_dec0_mas', 0.0))
            _poly_ok = True
            for k in range(6, nr):
                if f'r_{k}' in row.index:
                    r_vec[k] = float(row[f'r_{k}'])
                else:
                    _poly_ok = False
                    break
            if not _poly_ok:
                _fb('poly_order mismatch'); continue

            sidx_i = si[sub]
            m_fit  = uff[sub].astype(bool) if sub in uff.files else \
                     np.zeros(len(sidx_i), bool)
            m_ast  = (ufa[sub].astype(bool)
                      if (ufa is not None and sub in ufa.files) else m_fit)
            g_all  = gids_indv[sidx_i]
            g_fit  = gids_indv[sidx_i[m_fit]]
            g_keep = gids_indv[sidx_i[m_fit | m_ast]]
            g_rej  = np.setdiff1d(g_all, g_keep)

            jg   = _sol_gid[d['sidx']]
            seen = np.isin(jg, g_all)
            rej  = np.isin(jg, g_rej) if len(g_rej) else np.zeros(len(jg), bool)
            acc  = np.isin(jg, g_fit) if len(g_fit) else np.zeros(len(jg), bool)

            d['r_init'] = r_vec
            # the indv posterior covariance of this warm start: a DEMOTED (astrometry-only, r frozen)
            # image reports it instead of the prior (2026-10-02, user-approved; pointing prior 5"
            # otherwise leaks into every star PM measured through Gaia-poor / saturated images)
            if _Ci_all is not None:
                _jj = list(it.index).index(sub); _k = _Ci_all.shape[0] // len(it)
                if _k == nr:
                    _blk = _Ci_all[_jj * _k:(_jj + 1) * _k, _jj * _k:(_jj + 1) * _k]
                    if np.isfinite(_blk).all() and np.sqrt(abs(_blk[4, 4])) < 1000.0:
                        solver._indv_C_r = getattr(solver, '_indv_C_r', {})
                        solver._indv_C_r[sub] = _blk.copy()
            _uf = np.asarray(d['use_for_fit'], bool)
            # acceptance list seeds the mask (only where indv saw the star)
            _uf = _uf & np.where(seen, acc, True)
            # rejections are hard-blocked from alignment, incl. re-admission
            _uf &= ~rej
            d['use_for_fit'] = _uf
            if 'use_for_align_init_flag' in d:
                d['use_for_align_init_flag'] = \
                    np.asarray(d['use_for_align_init_flag'], bool) & ~rej
            stats['n_rejected_dets'] += int(rej.sum())
            stats['n_seed_dets']     += int((seen & acc).sum())
            stats['n_warm'] += 1

    print(f"  use_indv_outputs: warm-started {stats['n_warm']} images "
          f"({stats['n_seed_dets']} seeded alignment dets, "
          f"{stats['n_rejected_dets']} indv-rejected dets hard-blocked); "
          f"{stats['n_fallback']} images fell back")
    if stats.get('n_modes_family_equal'):
        print(f"    {stats['n_modes_family_equal']} image(s) used an indv fit made with another mode file of the same family "
              f"(shared definition identical, rows of the image's stars byte-identical)")
    for r, n in sorted(stats['fallback_reasons'].items()):
        print(f"    fallback [{r}]: {n} images")
    if _hst_unverified:
        print(f"  WARNING: {len(_hst_unverified)} indv fit(s) predate the recording of hst_noise_model / hst_prior_model / "
              f"hst_sibling_prior (11-28): their HST settings could NOT be verified against this run "
              f"(e.g. {', '.join(_hst_unverified[:3])})")
    for _k, _ex in sorted(stats.get('settings_mismatch_examples', {}).items()):
        print(f"    e.g. {_ex}")
    if _unverified:
        print(f"  WARNING: indv run_config(s) without these settings (older fits), NOT verified against the joint fit: "
              + ', '.join(f'{k} ({n} images)' for k, n in sorted(_unverified.items())))
    stats['indv_results_name'] = indv_name
    stats['settings_unverified'] = _unverified
    if stats['n_warm'] == 0:
        raise SystemExit(f"--use_indv_outputs: no image could be warm-started from {indv_root} (n_warm = 0; fallback reasons "
                         f"{stats['fallback_reasons']}).  Refit the indv folder with this run's settings, or drop "
                         f"--use_indv_outputs to start cold on purpose.")
    return stats


def _save_results(output_dir, solver, images, gaia_catalog, image_names,
                  r_hat, C_r, v_hat, C_vT, v_mean, v_cov, K_img, a_arr,
                  run_config: dict | None = None):
    import pandas as pd

    _failed_prior = ~getattr(solver, 'ok_star', np.ones(solver.n_stars, bool))
    # 12-23 (audit AUD-01 / SX-02, test T3; opt-in BP3M_ASTROM_TEST3=1, default off = unchanged): a star whose HST detections still
    # disagree after the residual test is not a good star.  ok_star becomes False and its row is the Gaia prior (prior_fallback True).
    _astrom_t3 = os.environ.get('BP3M_ASTROM_TEST3') == '1'
    _hst_fail = np.zeros(solver.n_stars, dtype=bool)
    if _astrom_t3:
        from bp3m.star_flags import hst_chi2_fail as _hcf
        _c2f, _n2f = compute_chi2_per_star(solver, r_hat, v_hat, image_names, use_key='use_for_astrom')
        _hst_fail = _hcf(_c2f, _n2f)
        _t3c = getattr(solver, '_astrom_test3_counts', {})
        _t3_elig = int(sum(v[0] for v in _t3c.values())); _t3_rem = int(sum(v[1] for v in _t3c.values()))
        print(f"  ASTROM-TEST3: {_t3_rem} of {_t3_elig} astrometry-only detections removed by the residual test; "
              f"{int(_hst_fail.sum())} star(s) still fail the HST chi2 test -> ok_star False, Gaia prior "
              f"({int((_hst_fail & ~_failed_prior).sum())} of them passed the Gaia test)")
        run_config = {**(run_config or {}), 'astrom_test3': True, 'astrom_test3_n_det_eligible': _t3_elig,
                      'astrom_test3_n_det_removed': _t3_rem, 'astrom_test3_n_star_fail': int(_hst_fail.sum())}
        _failed_prior = _failed_prior | _hst_fail
    _fb_reason = {}
    v_cov_full, v_mean, _used_prior = _apply_prior_fallback(
        v_cov + C_vT, v_mean, solver.C_prior, solver.v_prior,
        failed_prior_test=_failed_prior, reason_out=_fb_reason)

    # 1. Image transformation parameters
    rows = []
    for j, img in enumerate(image_names):
        cs   = j * solver.N_R
        r_j  = r_hat[cs: cs + solver.N_R]
        C_j  = C_r[cs: cs + solver.N_R, cs: cs + solver.N_R]
        d_img = solver._img_data[img]
        n_align  = int(np.sum(d_img['use_for_fit']))
        use_ast  = d_img.get('use_for_astrom', d_img['use_for_fit'])
        n_astrom = int(np.sum(use_ast & ~d_img['use_for_fit']))
        a, b, c, d = r_j[:4]
        alpha_applied = float(d_img.get('alpha_applied', 1.0))
        meta = images[img]
        rows.append(dict(
            image_name=img,
            n_stars_alignment=n_align,
            fit_support=__import__('bp3m.star_flags', fromlist=['fit_support']).fit_support(n_align),   # 12-23 (audit OR-1)
            n_stars_astrometry_only=n_astrom,
            a=a, b=b, c=c, d=d,
            delta_ra0_mas=(meta.get('ra0_final', meta['ra0']) - meta['ra0']) * 3_600_000.0,
            delta_dec0_mas=(meta.get('dec0_final', meta['dec0']) - meta['dec0']) * 3_600_000.0,
            ra0_final=meta.get('ra0_final', meta['ra0']),
            dec0_final=meta.get('dec0_final', meta['dec0']),
            pixel_scale_mas=np.sqrt(a*d - b*c) * images[img].get('orig_pixel_scale', 50.0),
            rotation_deg=np.degrees(np.arctan2(b - c, a + d)),
            on_skew=(a - d) / 2,
            off_skew=(b + c) / 2,
            sigma_a=np.sqrt(C_j[0,0]), sigma_b=np.sqrt(C_j[1,1]),
            sigma_c=np.sqrt(C_j[2,2]), sigma_d=np.sqrt(C_j[3,3]),
            sigma_dra0_mas=np.sqrt(C_j[4,4]),
            sigma_ddec0_mas=np.sqrt(C_j[5,5]),
            Xo_pivot=meta.get('Xo', 2048.0),
            Yo_pivot=meta.get('Yo', 2048.0),
            alpha=alpha_applied,
            # alpha_raw is the LAST measured inflation step (pre-cap);
            # saturated_alpha flags that the measurement hit inflate_alpha_max,
            # i.e. the residuals wanted more inflation than was applied.
            alpha_raw=float(d_img.get('alpha_raw', np.nan)),
            alpha_max=float(d_img.get('alpha_max', np.nan)),
            n_alpha_ref=int(d_img.get('n_alpha_ref', 0)),
            saturated_alpha=bool(
                np.isfinite(d_img.get('alpha_raw', np.nan))
                and np.isfinite(d_img.get('alpha_max', np.nan))
                and d_img.get('alpha_raw', 0.0) >= d_img.get('alpha_max', np.inf) - 1e-9),
            ed_group=int(getattr(solver, '_ed_gidx', {}).get(img, -1)),
            **{f'r_{k}': float(r_j[k]) for k in range(6, solver.N_R)},
            **({'chip_dx_px': float(r_j[solver.N_R - 2]), 'chip_dy_px': float(r_j[solver.N_R - 1]),
                'sigma_chip_dx_px': float(np.sqrt(C_j[solver.N_R - 2, solver.N_R - 2])),
                'sigma_chip_dy_px': float(np.sqrt(C_j[solver.N_R - 1, solver.N_R - 1]))}
               if getattr(solver, 'fit_chip_offset', False) else {}),
        ))
    pd.DataFrame(rows).to_csv(output_dir / "image_transformations.csv", index=False)

    # 2. Stellar astrometry
    g = gaia_catalog.copy()
    # n_images_used: detections used for alignment OR astrometry over every telescope;
    # n_hst_used / n_jwst_used: the per-telescope split (an HST-only run keeps
    # n_hst_used == n_images_used, as before the JWST integration).
    # d4k-jwst merge: the extra columns only when a non-HST telescope is in the solve (HST-only output unchanged)
    _by_tel = getattr(solver, 'gaia_n_used_by_tel', {}) or {}
    if any(_t != 'HST' for _t in _by_tel):
        g['n_images_used'] = solver.gaia_n_hst_used
        g['n_hst_used'] = _by_tel['HST'] if 'HST' in _by_tel else np.zeros(solver.n_stars, dtype=int)
        for _tel, _arr in _by_tel.items():
            if _tel != 'HST':
                g[f'n_{_tel.lower()}_used'] = _arr
    else:
        g['n_hst_used'] = solver.gaia_n_hst_used  # detections used for alignment OR astrometry

    # Per-star alignment detection count
    n_align = np.zeros(solver.n_stars, dtype=int)
    for img in image_names:
        d_img = solver._img_data.get(img)
        if d_img is not None:
            np.add.at(n_align, d_img['sidx'][d_img['use_for_fit']], 1)
    g['n_hst_alignment'] = n_align
    # 12-24 (audit, twentieth review; always written): how many of the star's initial alignment detections are still in
    # alignment.  After a failed Gaia test the detections are judged against the Gaia position, so a star can come back
    # with only the subset that agrees with Gaia (a good chi2 and a wrong motion).  A low fraction is a warning, not a cut.
    n_align_init = np.zeros(solver.n_stars, dtype=int)
    for img in image_names:
        d_img = solver._img_data.get(img)
        if d_img is not None and 'use_for_align_init' in d_img:
            np.add.at(n_align_init, d_img['sidx'][np.asarray(d_img['use_for_align_init'], dtype=bool)], 1)
    g['n_hst_alignment_init'] = n_align_init
    with np.errstate(invalid='ignore', divide='ignore'):
        g['align_kept_frac'] = np.where(n_align_init > 0, n_align / np.maximum(n_align_init, 1), np.nan)
    g['n_times_emptied'] = np.asarray(getattr(solver, 'n_times_emptied', np.zeros(solver.n_stars, dtype=int))).astype(int)   # times ALL admitted alignment detections were removed at once

    # Per-star chi2 using best-fit (r_hat, v_hat) for use_for_astrom detections
    chi2_hst, n_chi2 = compute_chi2_per_star(
        solver, r_hat, v_hat, image_names, use_key='use_for_astrom'
    )
    g['chi2_hst']   = chi2_hst
    g['n_det_chi2'] = n_chi2
    # Reduced chi2 (chi2 per 2-dof detection): 0 when no detections
    with np.errstate(invalid='ignore', divide='ignore'):
        g['chi2_hst_red'] = np.where(n_chi2 > 0, chi2_hst / (2 * n_chi2), np.nan)
    from bp3m.star_flags import hst_misfit as _hst_misfit, COLUMN as _MISFIT_COL
    g[_MISFIT_COL] = _hst_misfit(chi2_hst, n_chi2)       # 12-23 (audit SH-1): HST detections disagree with each other; ok_star unchanged
    # 12-23 (audit LV-1 / SX-02): stars that had HST detections when loaded and have none in the reported solution.  Their row
    # is Gaia alone.  Always written; ok_star follows it only with BP3M_ASTROM_TEST3=1 (below).
    _n_load = np.zeros(solver.n_stars, dtype=int)
    for img in image_names:
        d_img = solver._img_data.get(img)
        if d_img is not None and 'use_for_astrom_load' in d_img:
            np.add.at(_n_load, d_img['sidx'][d_img['use_for_astrom_load']], 1)
    g['n_det_loaded'] = _n_load
    g['hst_all_rejected'] = (_n_load > 0) & (n_chi2 == 0)

    # Star-level test diagnostics (parity with ground_to_gaia_xmatch).
    # sigma_from_gaia_prior = sqrt(chi2_gaia) from the FINAL star tests, so it
    # describes the solution actually written out; ok_star is that test's
    # verdict; prior_fallback records which rows below are the prior, not a fit.
    g['sigma_from_gaia_prior'] = solver.sigma_from_gaia_prior
    g['ok_star']               = getattr(solver, 'ok_star',
                                         np.ones(solver.n_stars, bool))
    if hasattr(solver, 'admit_retrial_state'):
        # 12-24 (audit LV-1; with BP3M_ADMIT_RETRIAL=1, the default since 12-24): 0 none, 1 readmitted once on a trial solution, 2 trial failed
        # tests 1-2 (Gaia and HST disagree), 3 trial passed but no detection agrees with it, 4 emptied again after its
        # readmission, 5 emptied at the last test (not retried).  *_trial: the last trial solution (prior + the star's
        # initial alignment detections) of a star in state 2 or 3 -- NOT a result; it is there so that a Gaia error or a
        # binary can be looked for.
        _st = np.asarray(solver.admit_retrial_state)
        _keep = np.isin(_st, (2, 3))
        g['admit_retrial_state'] = _st.astype(int)
        g['admit_retrial_n']     = np.where(_keep, solver.admit_retrial_n, 0)
        g['admit_retrial_ndrop'] = np.asarray(solver.admit_retrial_ndrop).astype(int)   # 1: the trial passed only without its worst detection
        g['admit_retrial_chi2']  = np.where(_keep, solver.admit_retrial_chi2, np.nan)
        g['pmra_trial']          = np.where(_keep, solver.admit_retrial_v[:, 2], np.nan)
        g['pmdec_trial']         = np.where(_keep, solver.admit_retrial_v[:, 3], np.nan)
        with np.errstate(invalid='ignore'):
            g['sigma_pmra_trial']  = np.where(_keep, np.sqrt(solver.admit_retrial_C[:, 2, 2]), np.nan)
            g['sigma_pmdec_trial'] = np.where(_keep, np.sqrt(solver.admit_retrial_C[:, 3, 3]), np.nan)
    if _astrom_t3:
        from bp3m.star_flags import FAIL_COLUMN as _FAILC
        g['ok_star_gaia_test'] = g['ok_star'].to_numpy(bool).copy()      # the Gaia-compatibility verdict alone (SX-02)
        g[_FAILC] = _hst_fail
        g['ok_star'] = g['ok_star'].to_numpy(bool) & ~_hst_fail & ~g['hst_all_rejected'].to_numpy(bool)
    g['prior_fallback']        = _used_prior
    g['prior_fallback_reason'] = _fb_reason['reason']   # 12-24: bits 1 = 5D determinant, 2 = PM determinant, 4 = failed prior / HST test; 0 = fitted
    g['delta_racosdec_bp3m'] = v_mean[:, 0]
    g['delta_dec_bp3m']      = v_mean[:, 1]
    g['pmra_bp3m']           = v_mean[:, 2]
    g['pmdec_bp3m']          = v_mean[:, 3]
    g['parallax_bp3m']       = v_mean[:, 4]

    g['sigma_delta_racosdec'] = np.sqrt(v_cov_full[:, 0, 0])
    g['sigma_delta_dec']      = np.sqrt(v_cov_full[:, 1, 1])
    g['sigma_pmra_bp3m']      = np.sqrt(v_cov_full[:, 2, 2])
    g['sigma_pmdec_bp3m']     = np.sqrt(v_cov_full[:, 3, 3])
    g['sigma_parallax_bp3m']  = np.sqrt(v_cov_full[:, 4, 4])

    _sig = np.sqrt(np.diagonal(v_cov_full, axis1=1, axis2=2))
    for col, i, j in [
        ('corr_dra_ddec', 0, 1), ('corr_dra_pmra', 0, 2),
        ('corr_dra_pmdec', 0, 3), ('corr_dra_plx', 0, 4),
        ('corr_ddec_pmra', 1, 2), ('corr_ddec_pmdec', 1, 3),
        ('corr_ddec_plx', 1, 4), ('corr_pmra_pmdec', 2, 3),
        ('corr_pmra_plx', 2, 4), ('corr_pmdec_plx', 3, 4),
    ]:
        denom = _sig[:, i] * _sig[:, j]
        g[col] = np.where(denom > 0, v_cov_full[:, i, j] / denom, np.nan)

    # Conditional (MAP alignment fixed)
    g['pmra_bp3m_cond']           = v_hat[:, 2]
    g['pmdec_bp3m_cond']          = v_hat[:, 3]
    g['parallax_bp3m_cond']       = v_hat[:, 4]
    g['sigma_pmra_bp3m_cond']     = np.sqrt(C_vT[:, 2, 2])
    g['sigma_pmdec_bp3m_cond']    = np.sqrt(C_vT[:, 3, 3])
    g['sigma_parallax_bp3m_cond'] = np.sqrt(C_vT[:, 4, 4])

    # ── Reported Gaia uncertainties = the ones BP3M actually used ────────────────
    # (user 2026-09-21: the catalogue we report as trustworthy carries the inflated +
    # floored Gaia errors, not the raw archive values.)  solver.C_survey is the 5x5
    # Gaia covariance AFTER the sigma multipliers (mult_*^2, by solution type) and the
    # Vasiliev & Baumgardt systematic floors, in the order (dRA*, dDec, pmra, pmdec, plx).
    # The raw archive values are preserved as *_error_raw / *_corr_raw, and
    # gaia_err_inflated marks the convention so downstream code cannot double-count.
    _Cs = getattr(solver, 'C_survey', None)
    if _Cs is not None and len(_Cs) == len(g):
        _ORDER = [('ra_error', 0), ('dec_error', 1), ('pmra_error', 2),
                  ('pmdec_error', 3), ('parallax_error', 4)]
        _sig_s = np.sqrt(np.diagonal(_Cs, axis1=1, axis2=2))
        for _c, _i in _ORDER:
            if _c in g.columns:
                g[_c + '_raw'] = g[_c].to_numpy()
            g[_c] = _sig_s[:, _i]
        # correlations change too: the floors are added to the diagonal only
        _CORR = [('ra_dec_corr', 0, 1), ('ra_pmra_corr', 0, 2), ('ra_pmdec_corr', 0, 3),
                 ('ra_parallax_corr', 0, 4), ('dec_pmra_corr', 1, 2), ('dec_pmdec_corr', 1, 3),
                 ('dec_parallax_corr', 1, 4), ('pmra_pmdec_corr', 2, 3),
                 ('parallax_pmra_corr', 2, 4), ('parallax_pmdec_corr', 3, 4)]
        for _c, _i, _j in _CORR:
            if _c in g.columns:
                g[_c + '_raw'] = g[_c].to_numpy()
            _den = _sig_s[:, _i] * _sig_s[:, _j]
            g[_c] = np.where(_den > 0, _Cs[:, _i, _j] / _den, np.nan)
        g['gaia_err_inflated'] = True

    g.to_csv(output_dir / "stellar_astrometry.csv", index=False)

    # 3. Full covariance arrays
    np.save(output_dir / "v_cov_marginalised.npy", v_cov)
    np.save(output_dir / "C_vT.npy", C_vT)
    _n_r_only = solver.N_R * solver.n_images
    # Gaia field modes (plan P4): the z block sits after the image (+ epoch-D) blocks; save its posterior separately and
    # keep C_r.npy / the epoch-D files in their legacy layout (marginalised over z)
    _n_gz = getattr(solver, 'n_gz', 0)
    # 12-05 (euclid-cal step 4): Euclid-mode latents sit LAST (after the Gaia-mode block); saved separately, then removed so the
    # Gaia-mode / epoch-D files below keep their layout (marginalised over the Euclid modes)
    _n_em = getattr(solver, 'n_em', 0)
    if _n_em and C_r is not None and C_r.shape[0] == _n_r_only + getattr(solver, 'n_ed', 0) + _n_gz + _n_em:
        _eo = C_r.shape[0] - _n_em
        _ec = C_r[_eo:, _eo:]; _emm = np.asarray(r_hat)[_eo:_eo + _n_em]
        np.save(output_dir / "C_euclid_modes.npy", _ec)
        import json as _json_em
        (output_dir / "euclid_modes.json").write_text(_json_em.dumps({
            'K': int(_n_em), 'names': list(solver.em_names), 'z_mean': _emm.tolist(),
            'z_sd': np.sqrt(np.clip(np.diag(_ec), 0, None)).tolist(),
            'source': __import__('os').environ.get('BP3M_EUCLID_MODES', ''),
            'note': 'z ~ N(0, I) per latent; loadings from the store mode files (bp3m.data_loader_ground)'}, indent=1))
        print(f"  Euclid modes: K = {_n_em}, |z| max {float(np.max(np.abs(_emm))):.3f}, sd median {float(np.median(np.sqrt(np.diag(_ec)))):.3f}")
        C_r = C_r[:_eo, :_eo]
    if _n_gz and C_r is not None and C_r.shape[0] == _n_r_only + getattr(solver, 'n_ed', 0) + _n_gz:
        _zo = C_r.shape[0] - _n_gz
        _zc = C_r[_zo:, _zo:]; _zm = np.asarray(r_hat)[_zo:_zo + _n_gz]; _zx = C_r[:_zo, _zo:]
        _n_gz_fit = _n_gz
        if getattr(solver, 'gaia_z_basis', None) is not None:      # 12-22: fitted in the reduced basis -> all K modes of the file
            from bp3m.gaia_model import expand_modes as _mr_exp
            _zm, _zc, _zx = _mr_exp(solver.gaia_z_basis, _zm, _zc, _zx); _n_gz = len(_zm)
        np.save(output_dir / "C_gaia_modes.npy", _zc)
        np.save(output_dir / "C_r_gaia_modes_cross.npy", _zx)
        import json as _json_gz
        _fm = solver.gaia_modes
        (output_dir / "gaia_field_modes.json").write_text(_json_gz.dumps({
            'K': int(_n_gz), 'K_fit': int(_n_gz_fit), 'z_mean': _zm.tolist(), 'z_sd': np.sqrt(np.clip(np.diag(_zc), 0, None)).tolist(),
            'modes_file': _fm.path, 'modes_md5': _fm.md5, 'modes_meta': _fm.meta,
            'n_sources_coupled': int(len(solver.gaia_gz_rows)),
            'note': 'z ~ N(0, I) prior per coefficient; posterior from this alignment (never chained into a later stage)'},
            indent=1))
        print(f"  Gaia field modes: z = {np.round(_zm, 3).tolist()}  sd = {np.round(np.sqrt(np.diag(_zc)), 3).tolist()}")
        C_r = C_r[:_zo, :_zo]
    if getattr(solver, 'n_ed', 0):
        # C_r.npy keeps its legacy shape/meaning: the per-image r-block
        # MARGINAL covariance (marginalised over the epoch-D coefficients).
        np.save(output_dir / "C_r.npy", C_r[:_n_r_only, :_n_r_only])
        np.save(output_dir / "C_epoch_distortion.npy", C_r[_n_r_only:, _n_r_only:])
        np.save(output_dir / "C_r_epoch_cross.npy", C_r[:_n_r_only, _n_r_only:])
        from bp3m.astro_utils import epoch_distortion_pairs
        _prs = epoch_distortion_pairs(solver._ed_order)
        _nsh = len(_prs)
        _rows = []
        _dvec = r_hat[_n_r_only:]
        _dsig = np.sqrt(np.maximum(np.diag(C_r[_n_r_only:, _n_r_only:]), 0.0))
        for _g, _grp in enumerate(solver.ed_groups):
            for _k in range(solver.ED_K):
                _axis = 'x' if _k < _nsh else 'y'
                _i, _j = _prs[_k % _nsh]
                _meta0 = solver.images[_grp['images'][0]]
                _rows.append(dict(
                    group=_g, instrument=_grp['instrument'],
                    detector=_grp['detector'], chip=_grp['chip'],
                    filter=_grp['filter'], epoch_id=_grp['epoch_id'],
                    mean_mjd=_grp['mean_mjd'], n_images=len(_grp['images']),
                    order=solver._ed_order,
                    half_x=2048.0,
                    half_y=(507.0 if str(_grp['detector']).upper() == 'IR'
                            else 1024.0),
                    pscale_mas=float(_meta0.get('orig_pixel_scale', 50.0)),
                    axis=_axis, leg_i=_i, leg_j=_j,
                    coeff_px=float(_dvec[_g * solver.ED_K + _k]),
                    sigma_px=float(_dsig[_g * solver.ED_K + _k]),
                ))
        import pandas as _pd
        _pd.DataFrame(_rows).to_csv(output_dir / "epoch_distortion.csv", index=False)
        print(f"  Saved: epoch_distortion.csv  ({len(solver.ed_groups)} chip-groups, "
              f"order {solver._ed_order}), C_epoch_distortion.npy")
        # Persist the D prior ACTUALLY applied per group (default zero-centred
        # diagonal, or the set_epoch_dist_prior() recentred values), so a
        # cross-field information-space combiner can subtract each field's
        # prior exactly once instead of once per field. Row order matches
        # ed_groups / epoch_distortion.csv; units are pixels (coeff space).
        _pm = np.zeros((len(solver.ed_groups), solver.ED_K))
        _pp = np.zeros_like(_pm)
        for _g, _grp in enumerate(solver.ed_groups):
            if _grp.get('prior_prec') is not None:
                _pm[_g] = _grp['prior_mean']
                _pp[_g] = _grp['prior_prec']
            else:
                _sig0 = solver._img_data[_grp['images'][0]]["ed_sigma_px"]
                _pp[_g] = _sig0 ** -2.0
        np.savez(output_dir / "epoch_distortion_prior.npz",
                 prior_mean_px=_pm, prior_prec_px=_pp)
        print(f"  Saved: epoch_distortion_prior.npz")
        # Linear-deviation aggregation: per-group inverse-variance-weighted
        # mean of each image's fitted-vs-header linear terms.  D itself starts
        # at degree 2 (deg 0-1 are alignment-degenerate), so the group-level
        # scale/rotation/skew deviation of the GDC lives in the per-image
        # (a,b,c,d) posteriors; this re-attributes it to the group for the
        # archive program.  Deviation matrix Delta = (F - P) P^{-1} with
        # F = fitted [[a,b],[c,d]], P = header prior; components follow bp3m
        # conventions (rot from b-c, on_skew (a-d)/2, off_skew (b+c)/2).
        _lin_rows = []
        _comp_names = ('scale', 'rot', 'on_skew', 'off_skew')
        for _g, _grp in enumerate(solver.ed_groups):
            _devs, _vars = [], []
            for _im in _grp['images']:
                _j = image_names.index(_im)
                _cs = _j * solver.N_R
                _F = r_hat[_cs:_cs + 4].reshape(2, 2)
                _P = solver._img_data[_im]['r_prior'][:4].reshape(2, 2)
                _Cj = C_r[_cs:_cs + 4, _cs:_cs + 4]
                _detP = _P[0, 0] * _P[1, 1] - _P[0, 1] * _P[1, 0]
                if abs(_detP) < 1e-12:
                    continue
                _Q = np.array([[_P[1, 1], -_P[0, 1]],
                               [-_P[1, 0], _P[0, 0]]]) / _detP
                _D = (_F - _P) @ _Q
                _sig2 = np.diag(_Cj)                       # var(a,b,c,d)
                _vD = np.empty((2, 2))                     # var of Delta elems
                _vD[0, 0] = _sig2[0]*_Q[0, 0]**2 + _sig2[1]*_Q[1, 0]**2
                _vD[0, 1] = _sig2[0]*_Q[0, 1]**2 + _sig2[1]*_Q[1, 1]**2
                _vD[1, 0] = _sig2[2]*_Q[0, 0]**2 + _sig2[3]*_Q[1, 0]**2
                _vD[1, 1] = _sig2[2]*_Q[0, 1]**2 + _sig2[3]*_Q[1, 1]**2
                _devs.append([(_D[0, 0] + _D[1, 1]) / 2,   # scale (fractional)
                              (_D[0, 1] - _D[1, 0]) / 2,   # rotation (rad)
                              (_D[0, 0] - _D[1, 1]) / 2,   # on-axis skew
                              (_D[0, 1] + _D[1, 0]) / 2])  # off-axis skew
                _vars.append([(_vD[0, 0] + _vD[1, 1]) / 4,
                              (_vD[0, 1] + _vD[1, 0]) / 4,
                              (_vD[0, 0] + _vD[1, 1]) / 4,
                              (_vD[0, 1] + _vD[1, 0]) / 4])
            if not _devs:
                continue
            _devs = np.asarray(_devs); _vars = np.asarray(_vars)
            _w = 1.0 / np.maximum(_vars, 1e-30)
            _mean = (_w * _devs).sum(0) / _w.sum(0)
            _msig = 1.0 / np.sqrt(_w.sum(0))
            _scat = _devs.std(0, ddof=1) if len(_devs) > 1 else np.zeros(4)
            _meta0 = solver.images[_grp['images'][0]]
            _hx = 2048.0
            _ps = float(_meta0.get('orig_pixel_scale', 50.0))
            _row = dict(group=_g, instrument=_grp['instrument'],
                        detector=_grp['detector'], chip=_grp['chip'],
                        filter=_grp['filter'], epoch_id=_grp['epoch_id'],
                        mean_mjd=_grp['mean_mjd'], n_images=len(_devs))
            for _k, _nm in enumerate(_comp_names):
                _row[f'{_nm}_dev'] = float(_mean[_k])
                _row[f'{_nm}_sigma'] = float(_msig[_k])
                _row[f'{_nm}_scatter'] = float(_scat[_k])
                # displacement this deviation produces at the chip x-edge
                _row[f'{_nm}_edge_mas'] = float(_mean[_k] * _hx * _ps)
            _lin_rows.append(_row)
        if _lin_rows:
            _pd.DataFrame(_lin_rows).to_csv(
                output_dir / "epoch_distortion_linear.csv", index=False)
            print("  Saved: epoch_distortion_linear.csv  (per-group IVW "
                  "linear deviations from header priors)")
            for _row in _lin_rows:
                _tag = (f"{_row['instrument']}/{_row['detector']}/"
                        f"{_row['chip']}/{_row['filter']}/e{_row['epoch_id']}")
                _parts = []
                for _nm in _comp_names:
                    _ns = (_row[f'{_nm}_dev'] / _row[f'{_nm}_sigma']
                           if _row[f'{_nm}_sigma'] > 0 else np.nan)
                    _parts.append(f"{_nm}={_row[f'{_nm}_edge_mas']:+.2f}mas"
                                  f"({_ns:+.1f}s)")
                print(f"    linear dev g{_row['group']} {_tag}: "
                      + "  ".join(_parts))
    else:
        np.save(output_dir / "C_r.npy", C_r)

    # 4. Per-detection use flags (for reproducibility and hierarchical modelling)
    # use_for_fit[img]   : (n,) bool — detection used for ALIGNMENT (constrains r_hat)
    # use_for_astrom[img]: (n,) bool — detection used for ASTROMETRY (constrains v_hat)
    # star_indices[img]  : (n,) int  — indices into stellar_astrometry.csv rows
    _fit_data    = {}
    _astrom_data = {}
    _idx_data    = {}
    for img in image_names:
        d_img = solver._img_data.get(img)
        if d_img is None:
            continue
        _fit_data[img]    = d_img['use_for_fit']
        _astrom_data[img] = d_img.get('use_for_astrom', d_img['use_for_fit'])
        _idx_data[img]    = d_img['sidx']
    np.savez(output_dir / "use_for_fit.npz",    **_fit_data)
    np.savez(output_dir / "use_for_astrom.npz", **_astrom_data)
    np.savez(output_dir / "star_indices.npz",   **_idx_data)

    # 5. Per-detection GDC-frame residuals
    # detections.npz: one group of arrays per image, keyed as {img}_{field}.
    #   {img}_X_c, {img}_Y_c       — centered GDC pixel positions (X - Xo, Y - Yo)
    #   {img}_dx_gdc, {img}_dy_gdc — residuals in GDC frame [pixels]  (J⁻¹ @ resid_pseudo)
    #   {img}_C_hst                — (n,2,2) measurement covariance in GDC frame
    #   {img}_sidx                 — star indices into stellar_astrometry.csv
    #   {img}_use_for_fit          — bool, used for transformation fitting
    #   {img}_use_for_astrom       — bool, used for stellar astrometry
    gdc_resid = solver.compute_gdc_residuals(r_hat, v_hat, C_r=C_r, C_vT=C_vT)
    _det_data = {}
    n_det_total = 0
    for img, rd in gdc_resid.items():
        _det_data[f"{img}_X_c"]            = rd["X_c"]
        _det_data[f"{img}_Y_c"]            = rd["Y_c"]
        _det_data[f"{img}_dx_gdc"]         = rd["dx_gdc"]
        _det_data[f"{img}_dy_gdc"]         = rd["dy_gdc"]
        _det_data[f"{img}_C_hst"]          = rd["C_hst"]
        _det_data[f"{img}_C_gdc_total"]    = rd["C_gdc_total"]
        _det_data[f"{img}_sidx"]           = rd["sidx"]
        _det_data[f"{img}_use_for_fit"]    = rd["use_for_fit"]
        _det_data[f"{img}_use_for_astrom"] = rd["use_for_astrom"]
        n_det_total += len(rd["sidx"])
    np.savez_compressed(output_dir / "detections.npz", **_det_data)

    print(f"  Saved: stellar_astrometry.csv  "
          f"({len(g)} stars, {g['n_hst_used'].sum()} HST detections)")
    print(f"  Saved: detections.npz  ({len(gdc_resid)} images, {n_det_total} detections)")

    # 6. Machine-readable run configuration for downstream tools (e.g. hst_catalog_crossmatch)
    import json as _json
    from bp3m.solver import _SIGMA_ROT_DEG, _SIGMA_SCALE, _SIGMA_SKEW, _SIGMA_POINTING
    config = {
        'poly_order':   solver.poly_order,
        'n_r_per_image': solver.N_R,
        'fit_chip_offset': bool(getattr(solver, 'fit_chip_offset', False)),   # 8p: 2 chip-offset cols after the poly terms
        'n_images':     len(image_names),
        'n_stars':      solver.n_stars,
        'image_names':  image_names,   # ordered to match C_r blocks
        # Prior hyperparameters (same for all images; per-image means below)
        'prior_hyperparams': {
            'sigma_rot_deg':           solver._prior_sigma_rot_deg,
            'sigma_scale':             solver._prior_sigma_scale,
            'sigma_skew':              solver._prior_sigma_skew,
            'sigma_pointing_mas':      solver._prior_sigma_pointing,
            'use_pair_prior':          solver._use_pair_prior,
            'sigma_pair_rot_deg':      solver._prior_sigma_pair_rot_deg,
            'sigma_pair_scale':        solver._prior_sigma_pair_scale,
            'sigma_pair_skew':         solver._prior_sigma_pair_skew,
            'sigma_pair_pointing_mas': solver._prior_sigma_pair_pointing,
            'sigma_chip_px':           getattr(solver, '_prior_sigma_chip_px', None),
            # d4k-jwst merge: JWST link keys only when the solve has link groups (HST run_config unchanged)
            **({'jwst_link':           getattr(solver, '_jwst_link', 'none'),
                'jwst_link_groups':    [dict(label=g['label'], level=g['level'], n=len(g['members']), sigmas=g['sigmas'])
                                        for g in getattr(solver, '_link_groups', [])]}
               if getattr(solver, '_link_groups', []) else {}),
        },
        # 11-27: the CLI-level widths (None = per-image value from the image meta, i.e. instrument_config / --hst_prior_model);
        # later stages (v2, pop fit) inherit THESE, so per-detector widths are not replaced by the global defaults above
        'prior_hyperparams_cli': {
            'sigma_rot_deg':           solver._sigma_rot_deg_cli,
            'sigma_scale':             solver._sigma_scale_cli,
            'sigma_skew':              solver._sigma_skew_cli,
            'sigma_pointing_mas':      solver._sigma_pointing_cli,
            'use_pair_prior':          solver._use_pair_prior,
            'sigma_pair_rot_deg':      solver._sigma_pair_rot_deg_cli,
            'sigma_pair_scale':        solver._sigma_pair_scale_cli,
            'sigma_pair_skew':         solver._sigma_pair_skew_cli,
            'sigma_pair_pointing_mas': solver._sigma_pair_pointing_cli,
            'sigma_chip_px':           getattr(solver, '_sigma_chip_px_cli', None),
        },
        # Per-image prior: mean vector r_prior and precision matrix C_r_prior_inv
        # (C_r_prior_inv varies per image because the Jacobian depends on rotation)
        'image_priors': {
            img: {
                'r_prior':       solver._img_data[img]['r_prior'].tolist(),
                'C_r_prior_inv': solver._img_data[img]['C_r_prior_inv'].tolist(),
            }
            for img in image_names
            if img in solver._img_data
        },
    }
    # 11-28: the HST noise / prior models and the RESOLVED sibling-prior setting in force for this fit (the environment carries
    # them from bp3m_run / the inheriting stage).  Before this only the indv cache key list named them, so the joint v1 / v2
    # run_config never recorded them and v2 / pop fit could not inherit them.  Explicit run_config keys still win.
    from bp3m import hst_noise as _hn, hst_prior as _hp
    config.update({'hst_noise_model': _hn.model_path(), 'hst_prior_model': _hp.model_path(),
                   'hst_sibling_prior': _hp.sibling_on(),
                   'hst_noise_readout': _hn.readout_record()})        # 11-29 (starHF3): readout-distance term in use?
    if run_config:
        config.update(run_config)
    from bp3m import synthetic_field as _synf_rec      # 12-23 (audit YS-02): 'synthetic': true + the marker, for a synthetic field only
    config.update(_synf_rec.record_for_output(output_dir))
    from bp3m.command_record import write_command_record
    write_command_record(output_dir, 'bp3m v1 alignment')
    with open(output_dir / 'run_config.json', 'w') as _f:
        _json.dump(config, _f, indent=2)
