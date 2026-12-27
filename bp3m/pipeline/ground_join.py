"""
Ground / external-survey images (CFHT, LSST, Euclid) joined to a loaded HST data set -- ONE implementation for the joint
alignment (run_alignment) and the pop fit (run_pop_fit).  Moved verbatim out of run_alignment.run_alignment on 2026-11-12
(euclid-integration; the pop fit loaded HST images only, so a pop fit of a --use_euclid / --use_cfht / --use_lsst v1 run
silently dropped every ground epoch).

join_ground(...) -> (imgs, filtered_spi, gaia_catalog, maps) with maps = build_index_maps(...) output, or None when no ground
match table was found (inputs returned unchanged).
"""
from __future__ import annotations

from bp3m.gaia_release import subdir as _gaia_subdir   # 12-02: <field>/Gaia (DR3) or <field>/Gaia_dr4 (DR4)
from pathlib import Path

import numpy as np



def extras_for_base(extra, base_name: str, image_name: str, meta: dict):
    """Rows of `extra` (detections of image_name, loader frame) that belong to the image entry base_name (audit YE-01 / YE-02,
    12-23).  An UNSPLIT entry (base_name == image_name) takes every row.  A split half (<image>_hi / <image>_lo) takes the rows
    of its chip by the rule of data_loader_flc.split_images_by_ccd: Y_orig (else Y) > y_split is the upper chip.  Every row
    goes to exactly one half."""
    if base_name == image_name or not base_name.endswith(('_hi', '_lo')):
        return extra
    import numpy as _np
    from bp3m.data_loader_flc import _get_amp_splits
    y = extra['Y_orig'] if 'Y_orig' in extra.columns else extra['Y']
    hi = _np.asarray(y, float) > _get_amp_splits(meta)['y_split']
    return extra[hi if base_name.endswith('_hi') else ~hi]


def make_store(label: str, root):
    """The store of one survey label at its root (recorded in run_config['ground_surveys'])."""
    if label == 'cfht':
        from bp3m.pipeline.ground_stores import CFHTStore
        return CFHTStore(root)
    if label == 'lsst':
        from bp3m.pipeline.ground_stores import LSSTStore
        return LSSTStore(root)
    if label == 'euclid' or label.startswith('euclid_'):          # euclid_<tag>: tagged variant (11-15)
        from bp3m.pipeline.euclid_store import EuclidStore
        return EuclidStore(root, tag=label[len('euclid_'):] or None)
    raise ValueError(f'unknown ground survey label {label!r}')


def stores_from_config(ground_surveys):
    """[(store, prior_inflate)] from run_config['ground_surveys'] (list of dicts label / root / prior_inflate)."""
    return [(make_store(g['label'], g['root']), float(g['prior_inflate'])) for g in (ground_surveys or [])]


def require_units(label, units, n_rows):
    """12-27 (audit review 236 item 2): a requested store whose match rows build NO unit (every unit under the star minimum)
    stops the run: it would be an HST-only solve under the joint name."""
    if not len(units):
        raise RuntimeError(f'use_{label}: {n_rows} match rows build 0 units of the store (every unit under the star minimum): the requested '
                           f'store would not be in the solve.  Not solved without it (no fallback).')


def join_ground(data_root, field_name, imgs, filtered_spi, gaia_catalog, stores,
                pos_err_floor, pos_corr_table=None, pos_corr_model=None, exclude_extended=False):
    """stores: list of (store, prior_inflate).  See the module docstring.
    exclude_extended (user 2026-11-15, alignment runs only): faint stars that a store classifies as extended
    (store.extended_star_ids; Euclid: median SPREAD_MODEL > 0.005) are demoted to astrometry-only in EVERY image
    (HST and ground): use_for_alignment / use_for_align_init_flag False, use_for_fit (astrometry eligibility) kept,
    so galaxies keep their own 5-parameter fit given the frame but never constrain the frame."""
    from bp3m.data_loader_flc import build_index_maps
    data_root = Path(data_root)
    _ground = list(stores)
    _maps = None
    if _ground:
        from bp3m.data_loader_ground import (collect_ground_matches, assign_faint_star_ids,
                                             build_ground_images, build_fallback_hst_images)
        import pandas as _pd_c
        # only the images of THIS run: the current MAST selection (incl. Gaia-failed images that the
        # ground fallback may admit) plus whatever is loaded; stale directories of earlier selections are
        # ignored (gaia-model 2026-10-08, carried into the ground layer at the euclid-integration merge 11-12)
        _sel = None
        try:
            import json as _json_c
            _sel_p = data_root / field_name / 'HST' / f'{field_name}_selected_obsids.json'
            if _sel_p.exists():
                _sel = set(map(str, _json_c.loads(_sel_p.read_text())))
                _sel |= {n[:-3] if n.endswith(('_hi', '_lo')) else n for n in imgs}
        except Exception:
            _sel = None
        _cms = {}
        for _st, _ in _ground:
            _m = collect_ground_matches(data_root / field_name, _st.label, images=_sel)
            # 2026-11-13 (src_1113_finite snapshot): Euclid detections whose pipeline position covariance is non-finite (NaN
            # raErr/decErr rows in the Vis-Cal catalogues; Fornax: 1 of 1.57M match rows -> NaN in the solve, singular C_r) carry
            # no usable error -> dropped here, logged; never replaced by a floor
            if _st.label.startswith('euclid') and len(_m) and hasattr(_st, 'root'):
                _drop = []
                for _u, _g in _m.groupby(f'{_st.label}_expnum'):
                    _Q = _pd_c.read_parquet(Path(_st.root) / 'quads' / f'{int(_u)}.parquet', columns=['det', 'src_index', 'cov_xx', 'cov_yy', 'cov_xy'])
                    _Qb = _Q[~(np.isfinite(_Q.cov_xx) & np.isfinite(_Q.cov_yy) & np.isfinite(_Q.cov_xy))]
                    if len(_Qb):
                        _k = _g[[f'{_st.label}_ext', f'{_st.label}_src_index']].astype('int64').rename(columns={f'{_st.label}_ext': 'det', f'{_st.label}_src_index': 'src_index'})   # label-aware (11-15, tagged stores)
                        _k = _k.reset_index().merge(_Qb[['det', 'src_index']].astype('int64'), on=['det', 'src_index'])
                        _drop.extend(_k['index'].tolist())
                print(f'  use_euclid: {len(_drop)} of {len(_m)} match rows point at Euclid detections with non-finite covariance -> dropped')
                if _drop:
                    _m = _m.drop(index=_drop).reset_index(drop=True)
            if len(_m):
                _cms[_st.label] = _m
            else:
                # 12-27 (audit review 236 item 2; no-fallback rule): a requested store with nothing to join STOPS the run.  Before:
                # a printed line and an HST-only solve under the joint result name (arm S of 1386zq, --skip_crossmatch in a tree
                # without the store's match files)
                _hd = data_root / field_name / 'HST' / 'mastDownload' / 'HST'
                _nt = sum(1 for _d in (_hd.iterdir() if _hd.is_dir() else []) if (_sel is None or _d.name in _sel) and (_d / f'matched_{_st.label}.csv').exists())
                if _nt == 0:
                    raise RuntimeError(f'use_{_st.label}: no matched_{_st.label} table in any image folder of this run: the HST x {_st.label.upper()} '
                                       f'cross-match (Step {_st.step}) has not been run for this tree (with --skip_crossmatch its files must '
                                       f'already be there).  Not solved without the requested store (no fallback).')
                raise RuntimeError(f'use_{_st.label}: {_nt} matched_{_st.label} table(s) hold no match row usable in the solve (no star in common, or every '
                                   f'row dropped): the requested store would join 0 units.  Not solved without it (no fallback); run without '
                                   f'the store if that is meant.')
        _ground = [(st, inf) for st, inf in _ground if st.label in _cms]
        if _cms:
            import os as _os_v2
            _V2 = _os_v2.environ.get('BP3M_EUCLID_V2', '') == '1'
            _v2_gids = set()
            if _V2:
                # 11-18 (src_1118_ev2): the v2 matching pass (bp3m.pipeline.euclid_v2) already decided every star identity (v2_star: Gaia id
                # or a negative key; each detection in one star) -> no re-linking here
                for _L in list(_cms):
                    _m = _cms[_L]
                    if 'v2_star' not in _m.columns:
                        raise RuntimeError(f'BP3M_EUCLID_V2=1 but matched_{_L} has no v2_star column (run euclid_v2 first; no fallback)')
                    _m['star_id'] = _m.v2_star.astype(np.int64); _m['link_ok'] = True; _m['is_gaia'] = _m.star_id > 0
                    # user rule 11-18: the v2 gate's error scale never reaches the likelihood (Euclid covariances come from the store)
                    assert 'likelihood_cov' not in _m.columns or (_m.likelihood_cov.dropna() == 'store_E1_uninflated').all(), 'v2 rows claim inflated covariances'
                    _cms[_L] = _m; _v2_gids |= set(_m.star_id[_m.star_id > 0].tolist())
                print(f'  BP3M_EUCLID_V2=1: v2 star identities used as given ({sum(len(m) for m in _cms.values())} edges)')
            else:
                _cms = assign_faint_star_ids(_cms)
            # 2026-11-12 (link v2): drop the faint rows whose HST <-> ground edge was refused by the conflict-aware linking
            for _L in list(_cms):
                _m = _cms[_L]; _bad = ~_m.is_gaia & ~_m.link_ok
                if _bad.any():
                    print(f'  use_{_L}: link v2 dropped {int(_bad.sum())} / {int((~_m.is_gaia).sum())} faint match rows (conflict / > link radius)')
                _cms[_L] = _m[~_bad].reset_index(drop=True)
            # 11-17 (src_1117_eanchor), opt-in BP3M_EUCLID_ANCHOR=1: Euclid-anchored HST images (bp3m.pipeline.euclid_anchor).  Rescued
            # images leave the standard HST path here (before the faint-star append); recovered + rescued images are built from their
            # anchor transformation and Euclid / anchored-frame Gaia pairs and join after the CFHT-style fallback below.  Off: skipped.
            _ea_imgs, _ea_spi, _ea_gids = {}, {}, set()
            _v2_ho_anc = []                           # (ev2) HST-only rows of anchored images -> catalogue rows below
            import os as _os_ea
            if _os_ea.environ.get('BP3M_EUCLID_ANCHOR', '') == '1':
                from bp3m.pipeline import euclid_anchor as _ea
                _ea.LAST_JOIN.clear()
                for _st, _ in _ground:
                    if not _st.label.startswith('euclid'):
                        continue
                    # 11-18 (ev2): BP3M_EUCLID_ANCHOR_LABEL = the label whose anchor files to use (the v1 label of a v2 run); unset = own label
                    _alab = _os_ea.environ.get('BP3M_EUCLID_ANCHOR_LABEL', '') or _st.label
                    _cls = _ea.image_classes(data_root / field_name, _alab, images=_sel)
                    _drp = _ea.drop_rescued(imgs, filtered_spi, _cls)
                    print(f'  euclid_anchor [{_st.label}]: classes {dict(__import__("collections").Counter(_cls.values()))}; '
                          f'{len(_drp)} rescued image(s) removed from the Gaia-frame HST path: {_drp}')
                    _mrows = _cms[_st.label]
                    if _V2:
                        # v2: the anchored images' HST detections of Gaia stars / HST-only stars (gaiaplus_ / hstonly_ tables) join as rows
                        _xr = []
                        for _img_a, _c_a in _cls.items():
                            if _c_a not in ('euclid_recovered', 'euclid_rescued'):
                                continue
                            for _fn in (f'gaiaplus_{_st.label}.csv', f'hstonly_{_st.label}.csv'):
                                _pa = data_root / field_name / 'HST' / 'mastDownload' / 'HST' / _img_a / _fn
                                if _pa.exists():
                                    _t = _pd_c.read_csv(_pa)
                                    if _fn.startswith('hstonly_'):
                                        _v2_ho_anc.append(_t)
                                    _xr.append(_pd_c.DataFrame({'hst_image': _img_a, 'hst_index': _t.hst_index.astype(int),
                                                                'star_id': _t.v2_star.astype(np.int64), 'residual_sigma': 0.0}))
                        if _xr:
                            _mrows = _pd_c.concat([_mrows] + _xr, ignore_index=True)
                    _ai, _as, _ag, _ac = _ea.build_anchored_hst_images(
                        data_root / field_name, _alab, _mrows, _cls, pos_err_floor,
                        pos_corr_table=pos_corr_table, pos_corr_model=pos_corr_model, use_anchor_gaia=not _V2)
                    _ea_imgs.update(_ai); _ea_spi.update(_as); _ea_gids |= _ag
                    _ea.LAST_JOIN[_st.label] = dict(classes=_cls, counts=_ac, dropped=_drp)
            cimgs, cstars, _faint_cats = {}, {}, []
            for _st, _inf in _ground:
                _ci, _cs, _fc = build_ground_images(
                    data_root / field_name, _st, _cms[_st.label], prior_inflate=_inf)
                require_units(_st.label, _ci, len(_cms[_st.label]))
                cimgs.update(_ci); cstars.update(_cs)
                if len(_fc):
                    _faint_cats.append(_fc[['Gaia_id', 'ra', 'dec']])
            faint_cat = (_pd_c.concat(_faint_cats).groupby('Gaia_id', as_index=False)
                         [['ra', 'dec']].mean() if _faint_cats
                         else _pd_c.DataFrame(columns=['Gaia_id', 'ra', 'dec']))
            imgs.update(cimgs)
            filtered_spi.update(cstars)
            # Gaia stars observed ONLY by a ground survey (tier gaia_<L>) were trimmed
            # from gaia_catalog by the HST observed-star filter above; without
            # their catalog rows the solver's isin(star_id_to_idx) mask
            # silently drops most ground detections. Re-admit them.
            _cids = set()
            for _df in cstars.values():
                _cids.update(_df.Gaia_id[_df.Gaia_id > 0].tolist())
            _cids |= _ea_gids                         # Gaia stars of Euclid-anchored HST images (empty unless BP3M_EUCLID_ANCHOR=1)
            _cids |= _v2_gids                         # Gaia stars of the v2 edges (empty unless BP3M_EUCLID_V2=1)
            _missing = _cids - set(gaia_catalog.Gaia_id)
            if _missing:
                # gaia_catalog (and gaia_catalog_full) were already trimmed
                # to HST-observed stars inside load_image_data_flc, so the
                # ground-only rows must come back from the Gaia CSVs directly.
                from bp3m.data_loader_flc import resolve_gaia_csvs
                _gfiles, _ = resolve_gaia_csvs(data_root / field_name)
                # 11-16 (src_1116_g2p) FIX: with whole-focal-plane Gaia the store matches Gaia stars outside the field's own Gaia box;
                # re-admitting only from the field box silently dropped them (Hor I 824 of 1,426 store calibrators, Pic I 3,150 of 3,430,
                # Col I 6,961 of 7,605).  Also read the Euclid Gaia list (<field>_gaia_files_euclid.json), as the SAME kind of table as the
                # field's files: the corrected table of the same model when the field uses an override (corrected_bp3m/<stem>_gaiacorr_<model>.csv).
                import json as _json, re as _re, os as _os
                _eul = Path(_os.environ['BP3M_EUCLID_GAIA_LIST']) if _os.environ.get('BP3M_EUCLID_GAIA_LIST') else data_root / field_name / _gaia_subdir() / f'{field_name}_gaia_files_euclid.json'      # 11-16 src_1116_gx3: explicit list (3 r_h stores)
                if _eul.exists():
                    # 11-24 ev16 FIX: (\w+) could not match a model tag with dots (v3j2cand_1.1.0_kposf5edb8fa) -> the RAW tables were re-read
                    _mm = [_re.search(r'_gaiacorr_(.+)\.csv$', str(_g)) for _g in _gfiles]
                    _model = _mm[0].group(1) if _mm and _mm[0] else None
                    _have = {Path(_g).name for _g in _gfiles}
                    for _e in _json.loads(_eul.read_text()):
                        _e = Path(_e) if Path(_e).is_absolute() else data_root / _e
                        # 12-03: release-aware copy (DR4: Gaia_dr4/corrected/<stem>_gaiacorr_tpb.csv, built if missing; DR3 unchanged)
                        from bp3m.gaia_release import ensure_model_copy as _gr_copy, check_stamp as _gr_chk
                        _c = _gr_copy(_e, _model) if _model else _e
                        if not _model:
                            _gr_chk(_e, 'Euclid Gaia list table')
                        if _c.name in _have:
                            continue
                        if not _c.exists():
                            raise FileNotFoundError(f'Euclid Gaia list entry without its table: {_c}')
                        _gfiles = list(_gfiles) + [_c]; _have.add(_c.name)
                    print(f'  use_ground: re-admission reads {len(_gfiles)} Gaia table(s) incl. the Euclid focal-plane list [src_1116_g2p]')
                _want = set(gaia_catalog.columns) | {'source_id', 'SOURCE_ID',
                                                     'ref_epoch'}
                _gadd = _pd_c.concat(
                    [__import__('bp3m.gaia_quality', fromlist=['read_gaia_csv']).read_gaia_csv(   # 12-03: one DR4 reader
                        _p, usecols=lambda c: c in _want, what='re-admission Gaia table')
                          .rename(columns={'SOURCE_ID': 'source_id'})
                     for _p in _gfiles], ignore_index=True)
                _gadd = (_gadd[_gadd.source_id.isin(_missing)]
                         .dropna(subset=['ra', 'dec'])
                         .sort_values('source_id')
                         .drop_duplicates('source_id')
                         .rename(columns={'source_id': 'Gaia_id',
                                          'ref_epoch': 'Gaia_time'})
                         .reindex(columns=gaia_catalog.columns))
                # 11-16 (src_1116_gonly) FIX: the re-admitted rows never went through the reference-domain cut of
                # load_image_data_flc (11-11 rule: no Gaia astrometry of out-of-domain 5p/6p stars) -> Hor I cfx: 354 of the
                # 2,531 re-admitted rows kept out-of-domain astrometry.  Same cut here (bp3m.gaia_model.apply_reference_domain).
                # 11-28 (audit E2): UNCONDITIONAL (it was opt-in with BP3M_READMIT_DOMAIN=1, which 177 / 219 runs_111x HST+Euclid
                # jobs lacked while their run_config claimed the cut); no-op without a Gaia model copy
                from bp3m.gaia_model import apply_reference_domain as _ard
                _gadd = _ard(_gadd.reset_index(drop=True), f'{field_name} re-admitted ground-only Gaia rows')
                gaia_catalog = _pd_c.concat([gaia_catalog, _gadd],
                                            ignore_index=True)
                print(f'  use_ground: {len(_gadd)} ground-only Gaia stars '
                      f're-admitted to the star catalog')
                if _os.environ.get('BP3M_EUCLID_ALLUNITS', '') == '1':
                    # 11-18 (ev3): Gaia stars seen only in exposures without HST must all come back; report any that cannot
                    _still = _missing - set(_gadd.Gaia_id)
                    print(f'  BP3M_EUCLID_ALLUNITS: {len(_missing)} ground-only Gaia ids to re-admit, {len(_still)} NOT found in the Gaia tables '
                          f'({len(_gfiles)} tables){" -- e.g. " + str(sorted(_still)[:5]) if _still else ""}')
            # Faint HST+ground stars: append their HST detections to the
            # NORMAL HST images' stars_df (they are absent from matched_gaia)
            # so each faint star is constrained by both instruments' epochs.
            # Same GDC handling as the main loader (pseudo-GDC table + learned
            # correction): the CFHT-only version omitted both until 2026-10-05.
            from bp3m.data_loader_flc import _build_stars_df as _bsd
            _pc_tab = _pcm_f = None
            if pos_corr_table is not None:
                from bp3m.pos_corr import PseudoGDCSet
                _pc_tab = PseudoGDCSet(pos_corr_table)
            if pos_corr_model is not None:
                from bp3m.pos_corr_basis import make_pos_corr
                _pcm_f = make_pos_corr(pos_corr_model)
            _hst_root = data_root / field_name / 'HST' / 'mastDownload' / 'HST'
            # The appended detections must carry the SAME position corrections as the Gaia-matched
            # detections of the same images (2026-10-07, And II --use_cfht: without them the GDC model
            # moved the Gaia stars by 0.1-0.3 px but not these faint stars, scattering the cfht_hst
            # tier's PMs by 1-4 mas/yr and erasing the (0,0) member cluster that GDC-off recovers).
            _pc_app, _pcm_app = None, None
            if pos_corr_table is not None:
                from bp3m.pos_corr import PseudoGDCSet as _PGS
                _pc_app = _PGS(pos_corr_table)
            if pos_corr_model:
                from bp3m.pos_corr_basis import make_pos_corr as _mpc
                _pcm_app = _mpc(pos_corr_model)
            _n_app = 0
            _faint_rows = _pd_c.concat([m[~m.is_gaia][['hst_image', 'hst_index', 'star_id']]
                                        for m in _cms.values()], ignore_index=True)
            for _img_nm, _g in _faint_rows.groupby('hst_image'):
                _base = [n for n in filtered_spi
                         if n == _img_nm or n.startswith(_img_nm + '_')]
                if not _base:
                    continue
                _ov = (_g.drop_duplicates('hst_index')
                       [['hst_index', 'star_id']]
                       .rename(columns={'star_id': 'gaia_source_id'}))
                _extra = _bsd(_hst_root / _img_nm, _img_nm, None,
                              pos_err_floor, meta=imgs.get(_base[0]),
                              match_override=_ov, pos_corr=_pc_app,
                              pos_corr_model=_pcm_app)
                if _extra is None or not len(_extra):
                    continue
                for _bn in _base:
                    _spi_df = filtered_spi[_bn]
                    # 12-23 (audit YE-01 / YE-02): the loader's own chip rule (extras_for_base), not a +-300 px window around
                    # the Gaia stars' Y range (which gave gap stars to BOTH halves and cut an unsplit image's faint stars)
                    _e = extras_for_base(_extra, _bn, _img_nm, imgs.get(_bn) or imgs.get(_base[0]) or {})
                    _e = _e[~_e.Gaia_id.isin(_spi_df.Gaia_id)]
                    if len(_e):
                        filtered_spi[_bn] = _pd_c.concat(
                            [_spi_df, _e], ignore_index=True)
                        _n_app += len(_e)
            print(f'  use_ground: {_n_app} faint-star HST detections appended '
                  f'to HST images')
            _v2_ho = []
            if _V2:
                # v2: Gaia-star HST detections found by the seeded re-match (Euclid edges or gaiaplus_<L>.csv) and HST-only stars
                # (hstonly_<L>.csv), appended exactly like the faint rows above (same GDC handling); a star already in the image is kept once
                _n_g = _n_h = _n_dup = 0
                for _L, _m in _cms.items():
                    _gr_all = _m[_m.is_gaia][['hst_image', 'hst_index', 'star_id']]
                    for _img_nm in sorted({(n[:-3] if n.endswith(('_hi', '_lo')) else n) for n in filtered_spi if not n.startswith(('euclid', 'cfht', 'lsst'))}):
                        _d = _hst_root / _img_nm
                        _parts = [_gr_all[_gr_all.hst_image == _img_nm][['hst_index', 'star_id']]]
                        if (_d / f'gaiaplus_{_L}.csv').exists():
                            _gp = _pd_c.read_csv(_d / f'gaiaplus_{_L}.csv'); _parts.append(_gp.rename(columns={'v2_star': 'star_id'})[['hst_index', 'star_id']])
                        if (_d / f'hstonly_{_L}.csv').exists():
                            _ho = _pd_c.read_csv(_d / f'hstonly_{_L}.csv'); _parts.append(_ho.rename(columns={'v2_star': 'star_id'})[['hst_index', 'star_id']])
                            _v2_ho.append(_ho)
                        _ov = _pd_c.concat(_parts, ignore_index=True).drop_duplicates('hst_index')
                        if not len(_ov):
                            continue
                        _base = [n for n in filtered_spi if n == _img_nm or n.startswith(_img_nm + '_')]
                        if not _base:
                            continue
                        _ov = _ov.rename(columns={'star_id': 'gaia_source_id'}); _ov['gaia_source_id'] = _ov.gaia_source_id.astype(np.int64)
                        _extra = _bsd(_d, _img_nm, None, pos_err_floor, meta=imgs.get(_base[0]), match_override=_ov, pos_corr=_pc_app,
                                      pos_corr_model=_pcm_app)
                        if _extra is None or not len(_extra):
                            continue
                        for _bn in _base:
                            _spi_df = filtered_spi[_bn]
                            _e = extras_for_base(_extra, _bn, _img_nm, imgs.get(_bn) or imgs.get(_base[0]) or {})      # 12-23 (audit YE-01 / YE-02): chip rule, no Y window
                            _e = _e[~_e.Gaia_id.isin(_spi_df.Gaia_id)]
                            # no double counting: a detection already in the image (same raw position) is never added again under another star
                            _dup = _pd_c.MultiIndex.from_arrays([_e.X_orig, _e.Y_orig]).isin(_pd_c.MultiIndex.from_arrays([_spi_df.X_orig, _spi_df.Y_orig]))
                            _n_dup += int(_dup.sum()); _e = _e[~_dup]
                            if len(_e):
                                filtered_spi[_bn] = _pd_c.concat([_spi_df, _e], ignore_index=True)
                                _n_g += int((_e.Gaia_id > 0).sum()); _n_h += int((_e.Gaia_id < 0).sum())
                print(f'  BP3M_EUCLID_V2=1: appended {_n_g} Gaia-star and {_n_h} HST-only / faint HST detections (v2 seeded re-match + tracklets); {_n_dup} already-present detections not re-added')

            # HST images whose Gaia xmatch failed but that match a ground survey:
            # brought back onto the frame via transformation_<label>_<exp>.csv
            for _L, _m in _cms.items():
                fimgs, fstars = build_fallback_hst_images(
                    data_root / field_name, _m, label=_L,
                    pos_err_floor=pos_err_floor, pos_corr_table=pos_corr_table,
                    pos_corr_model=pos_corr_model)
                fimgs = {k: v for k, v in fimgs.items() if k not in imgs}
                if fimgs:
                    imgs.update(fimgs)
                    filtered_spi.update({k: fstars[k] for k in fimgs})
                    print(f'  use_{_L}: {len(fimgs)} Gaia-less HST images '
                          f'recovered via {_L.upper()} relative alignments')
            if _ea_imgs:
                _ea_new = {k: v for k, v in _ea_imgs.items() if k not in imgs}
                imgs.update(_ea_new)
                filtered_spi.update({k: _ea_spi[k] for k in _ea_new})
                print(f'  euclid_anchor: {len(_ea_new)} Euclid-anchored HST images joined the solve: {sorted(_ea_new)}')
            if _ea_imgs or any(v.get('dropped') for v in (_ea.LAST_JOIN.values() if _os_ea.environ.get('BP3M_EUCLID_ANCHOR', '') == '1' else [])):
                # Gaia stars that only a rescued image's (rejected) Gaia pairs had observed: no detection left -> out of the catalogue
                _obs_ids = set()
                for _df in filtered_spi.values():
                    _obs_ids.update(_df.Gaia_id.tolist())
                _orph = (gaia_catalog.Gaia_id > 0) & ~gaia_catalog.Gaia_id.isin(_obs_ids)
                if _orph.any():
                    print(f'  euclid_anchor: {int(_orph.sum())} Gaia star(s) without any detection after the rescue removed from the catalogue')
                    gaia_catalog = gaia_catalog[~_orph].reset_index(drop=True)
            if _V2 and (_v2_ho or _v2_ho_anc):
                # HST-only stars: catalogue rows with the same diffuse 2p priors as the faint HST+Euclid stars (position at their mean HST epoch)
                _H = _pd_c.concat(_v2_ho + _v2_ho_anc, ignore_index=True)
                _H = _H[~_H.v2_star.isin(gaia_catalog.Gaia_id)]
                if len(_H):
                    from astropy.time import Time as _T_h
                    _g = _H.groupby('v2_star').agg(ra=('ra', 'mean'), dec=('dec', 'mean'), mjd=('mjd', 'mean')).reset_index()
                    _f = _pd_c.DataFrame({c: np.nan for c in gaia_catalog.columns}, index=range(len(_g)))
                    _f['Gaia_id'] = _g.v2_star.to_numpy(np.int64); _f['ra'] = _g.ra.to_numpy(); _f['dec'] = _g.dec.to_numpy()
                    _f['ra_error'] = 1000.0; _f['dec_error'] = 1000.0
                    for _cc in _f.columns:
                        if 'corr' in _cc:
                            _f[_cc] = 0.0
                    _f['Gaia_time'] = _T_h(_g.mjd.to_numpy(), format='mjd').jyear
                    _f['gmag'] = 25.0                          # Michalik parallax-prior magnitude proxy (faint), as the faint-star default
                    gaia_catalog = _pd_c.concat([gaia_catalog, _f], ignore_index=True)
                    print(f'  BP3M_EUCLID_V2=1: {len(_f)} HST-only stars added to the star catalogue')
            if len(faint_cat):
                from astropy.time import Time as _T_c
                _mean_mjd = float(np.mean([m['hst_time_mjd']
                                           for m in cimgs.values()])) \
                    if cimgs else 57000.0
                _f = _pd_c.DataFrame(
                    {c: np.nan for c in gaia_catalog.columns},
                    index=range(len(faint_cat)))
                _f['Gaia_id'] = faint_cat.Gaia_id.to_numpy()
                _f['ra'] = faint_cat.ra.to_numpy()
                _f['dec'] = faint_cat.dec.to_numpy()
                _f['ra_error'] = 1000.0
                _f['dec_error'] = 1000.0
                for _cc in _f.columns:
                    if 'corr' in _cc:
                        _f[_cc] = 0.0
                _f['Gaia_time'] = _T_c(_mean_mjd, format='mjd').jyear
                # G-mag proxy from the ground magnitude (Michalik plx prior needs a
                # finite magnitude; NaN would zero the parallax precision and can
                # leave H_vv exactly singular for detection-poor faint stars)
                for _L, _m in _cms.items():
                    if f'{_L}_rmag' in _m.columns:
                        _fm = _m.groupby(_m.star_id.astype(np.int64))[f'{_L}_rmag'].median()
                        _g_ = _f.Gaia_id.map(_fm)
                        _f['gmag'] = _f['gmag'].fillna(_g_) if 'gmag' in _f else _g_
                _f['gmag'] = _f['gmag'].fillna(20.0)
                gaia_catalog = _pd_c.concat([gaia_catalog, _f],
                                            ignore_index=True)
            # per-star provenance tier per survey (for plots + stellar_astrometry):
            # gaia_hst / gaia_<L>_hst / gaia_<L> / <L>_hst
            _hst_ids = set()
            for _nm, _df in filtered_spi.items():
                if _nm not in cstars:
                    _hst_ids.update(_df.Gaia_id.tolist())
            _gid = gaia_catalog['Gaia_id'].to_numpy()
            _in_h = np.isin(_gid, list(_hst_ids))
            _tiers = {}
            for _st, _ in _ground:
                _L = _st.label
                _ids_L = set()
                for _nm, _df in cstars.items():
                    if _nm.startswith(_L + '_'):
                        _ids_L.update(_df.Gaia_id.tolist())
                _fids_L = set(_cms[_L].star_id[~_cms[_L].is_gaia].astype(np.int64))
                _in_c = np.isin(_gid, list(_ids_L))
                gaia_catalog[f'{_L}_tier'] = np.where(
                    _gid < 0, np.where(np.isin(_gid, list(_fids_L)), f'{_L}_hst', 'other_hst'),
                    np.where(_in_c & _in_h, f'gaia_{_L}_hst',
                             np.where(_in_c, f'gaia_{_L}', 'gaia_hst')))
                if _L != 'cfht':                 # ground band for the tier-figure labels
                    _bu = _cms[_L][f'{_L}_expnum'].value_counts().idxmax()
                    gaia_catalog[f'{_L}_band'] = _st.band(_bu)
                _cm2 = _cms[_L].copy()
                _cm2['star_id'] = _cm2.star_id.astype(np.int64)
                # median ground magnitude per star (deep-CMD support for faint tier)
                if f'{_L}_rmag' in _cm2.columns:
                    gaia_catalog[f'{_L}_rmag'] = gaia_catalog.Gaia_id.map(
                        _cm2.groupby('star_id')[f'{_L}_rmag'].median())
                # per-star HST magnitude in the dominant HST filter_camera for the
                # tier-figure HST vs HST-ground deep CMD, on the VALIDATOR's
                # cross-image-normalised STMAG scale: mag_norm_wmean from
                # cross_match_catalog.csv where available (Gaia-matched stars),
                # else hst_mag_st_gdc + that image's cross_image_zp
                # (source_quality.csv) medianed per star (faint stars).
                if 'hst_mag_st_gdc' in _cm2.columns:
                    _fcmap = {}
                    for _n in _cm2.hst_image.unique():
                        _mt = imgs.get(_n) or imgs.get(_n + '_hi') \
                              or imgs.get(_n + '_lo')
                        if _mt and str(_mt.get('filter', '')).startswith('F'):
                            _fcmap[_n] = (f"{_mt['filter']}/{_mt['instrument']}"
                                          f"/{_mt['detector']}")
                    _fc = _cm2.hst_image.map(_fcmap)
                    if _fc.notna().any():
                        _dom_fc = _fc.value_counts().idxmax()
                        _zps = {}
                        for _n in [k for k, v in _fcmap.items() if v == _dom_fc]:
                            _sqp = __import__('bp3m.match_files', fromlist=['path']).path(_hst_root / _n, 'source_quality')   # 11-29
                            if _sqp.exists():
                                try:
                                    _zps[_n] = float(_pd_c.read_csv(
                                        _sqp, usecols=['cross_image_zp'],
                                        nrows=1).cross_image_zp.iloc[0])
                                except Exception:
                                    pass
                        _sub = _cm2[_cm2.hst_image.isin(_zps)
                                    & _cm2.hst_mag_st_gdc.notna()].copy()
                        if len(_sub):
                            _sub['mag_norm'] = (_sub.hst_mag_st_gdc
                                                + _sub.hst_image.map(_zps))
                            _hm = _sub.groupby('star_id').mag_norm.median()
                            gaia_catalog[f'hst_{_L}_mag'] = \
                                gaia_catalog.Gaia_id.map(_hm)
                            _ccat = __import__('bp3m.match_files', fromlist=['path']).field_path(
                                data_root / field_name, 'cross_match_catalog')       # 11-29: keyed / recorded
                            if _ccat.exists():
                                _cc = _pd_c.read_csv(
                                    _ccat, usecols=['gaia_source_id',
                                                    'filter_camera',
                                                    'mag_norm_wmean'])
                                # DELVE-only rows carry no Gaia id (NaN): drop them before the int cast
                                _cc = _cc[(_cc.filter_camera == _dom_fc)
                                          & _cc.mag_norm_wmean.notna()
                                          & _cc.gaia_source_id.notna()]
                                _wm = _cc.drop_duplicates('gaia_source_id') \
                                         .set_index(_cc.drop_duplicates(
                                             'gaia_source_id')
                                             .gaia_source_id.astype(np.int64)) \
                                         .mag_norm_wmean
                                gaia_catalog[f'hst_{_L}_mag'] = \
                                    gaia_catalog.Gaia_id.map(_wm).fillna(
                                        gaia_catalog[f'hst_{_L}_mag'])
                            gaia_catalog[f'hst_{_L}_filter'] = \
                                _dom_fc.split('/')[0]
                _tiers[_L] = _pd_c.concat(
                    [df.provenance for nm, df in cstars.items() if nm.startswith(_L + '_')]) \
                    .value_counts().to_dict() if cstars else {}
            if exclude_extended:
                _ext_ids = set()
                for _st, _ in _ground:
                    if hasattr(_st, 'extended_star_ids') and _st.label in _cms:
                        _ids, _cnt = _st.extended_star_ids(_cms[_st.label])
                        _ext_ids |= _ids
                        print(f'  use_{_st.label}: extended (galaxy) faint stars kept out of the alignment: {_cnt}')
                if _os_ea.environ.get('BP3M_EUCLID_ANCHOR', '') == '1':      # run outputs (euclid_extended_star_ids.csv)
                    _ea.LAST_JOIN['_extended'] = set(_ext_ids)
                if _ext_ids:
                    _ext_arr = np.fromiter(_ext_ids, dtype=np.int64)
                    _n_dem = _n_img = 0
                    for _nm in list(filtered_spi):
                        _df = filtered_spi[_nm]
                        _m = np.isin(_df.Gaia_id.to_numpy(np.int64), _ext_arr)
                        if not _m.any():
                            continue
                        _df = _df.copy()
                        _ua = _df['use_for_alignment'].to_numpy(bool)
                        _df['use_for_fit'] = _df['use_for_fit'].to_numpy(bool) | (_ua & _m)
                        _df.loc[_m, 'use_for_alignment'] = False
                        if 'use_for_align_init_flag' in _df.columns:
                            _df.loc[_m, 'use_for_align_init_flag'] = False
                        _n_dem += int(_m.sum()); _n_img += 1
                        filtered_spi[_nm] = _df
                    print(f'  galaxies out of the alignment: {len(_ext_ids)} extended faint stars, {_n_dem} detections '
                          f'in {_n_img} images set astrometry-only')
            # 11-16 (src_1116_eonly, user: "a version of the Euclid+gaia analysis for ret II using ONLY Euclid+gaia (ie throw out HST stars)"):
            # BP3M_EUCLID_ONLY=1 -> after the join, every non-ground (HST) image and every faint (non-Gaia) star is removed, so the solve and
            # the pop fit see Gaia stars with their Euclid detections only (a survey of ~constant depth over the whole Euclid area).
            import os as _os
            if _os.environ.get('BP3M_EUCLID_ONLY', '') == '1':
                _labels = tuple(_st.label + '_' for _st, _ in _ground)
                _hst = [_n for _n in list(filtered_spi) if not _n.startswith(_labels)]
                for _n in _hst:
                    filtered_spi.pop(_n, None)
                    if isinstance(imgs, dict): imgs.pop(_n, None)
                _nf = 0
                for _n in list(filtered_spi):
                    _df = filtered_spi[_n]; _k = _df['Gaia_id'].to_numpy() > 0
                    if not _k.all(): _nf += int((~_k).sum()); filtered_spi[_n] = _df[_k].reset_index(drop=True)
                gaia_catalog = gaia_catalog[gaia_catalog['Gaia_id'] > 0].reset_index(drop=True)
                print(f"  BP3M_EUCLID_ONLY=1: removed {len(_hst)} HST image(s) and {_nf} faint-star detections; {len(filtered_spi)} ground images, "
                      f"{len(gaia_catalog)} Gaia stars remain [src_1116_eonly]")
            # 11-16 (src_1116_fp): an image none of whose stars is in the star catalogue (seen with whole-focal-plane Gaia: a Euclid
            # quadrant whose only matched Gaia stars are not in the solve) crashed the solver on an empty image -> drop it, loudly.
            _cat_ids = set(gaia_catalog['Gaia_id'].tolist())
            _empty_imgs = [_n for _n in list(filtered_spi) if not filtered_spi[_n]['Gaia_id'].isin(_cat_ids).any()]
            if _empty_imgs:
                print(f"  WARNING: {len(_empty_imgs)} image(s) have no star in the star catalogue and are dropped from the solve: "
                      f"{_empty_imgs[:12]}{' ...' if len(_empty_imgs) > 12 else ''}")
                for _n in _empty_imgs:
                    filtered_spi.pop(_n, None)
                    if isinstance(imgs, dict): imgs.pop(_n, None)
            image_names = sorted(filtered_spi.keys())
            _maps = build_index_maps(
                filtered_spi, gaia_catalog)
            for _st, _ in _ground:
                _L = _st.label
                _n_det = sum(1 for nm in cimgs if nm.startswith(_L + '_'))
                _n_fa = int(_cms[_L].star_id[~_cms[_L].is_gaia].nunique())
                print(f"  use_{_L}: {_n_det} {_L.upper()} detectors joined the "
                      f"joint solve, {_n_fa} faint HST+{_L.upper()} stars "
                      f"added; detection tiers: {_tiers.get(_L, {})}")
    return imgs, filtered_spi, gaia_catalog, _maps
