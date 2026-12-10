"""12-09 (Roman-in-BP3M step 0): bit-identity driver for the store-capability refactor.  Run by tests/test_ground_caps_1209.py
TWICE, once with the pre-refactor tree (git b2f84d6) and once with the current tree first on PYTHONPATH; both runs pickle the same
products and the test compares them exactly.  Real data, read-only:
  * Euclid: the horologium_1 calibrated store of the 12-04 dr4q0 run (6 exposures x 144 quadrants), with the run's own
    BP3M_EUCLID_* settings (EXPFRAME, GAIA2P + EXTRA_DIR, SATFRAG, floor 0) -- telescope mode (all_units), HST-match path,
    ALLQUADS, QUAD_LIST, CORRNOISE (scalar f and f(m)), error paths;
  * LSST: the Sculptor_dSph DP2 store (18 detectors, DR3) on a match table made from its own Gaia matches + faint sources;
  * solver: BP3MSolver on the telescope-mode Euclid images (2 exposures, quadrant list), exposure groups on, a short fit.
usage: python ground_caps_regress_1209.py <out.pkl> <workdir>"""
import json, os, pickle, sys, traceback
from pathlib import Path

import numpy as np
import pandas as pd

EU_ROOT = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/euclid/runs_1204_dr4q0/cal_t14x2hyd4q/bp3m/horologium_1')
EU_TAG = 't14x2hyd4q'
EU_GAIA_LIST = '/home/jupyter-kmckinnon/data_bootes/bp3m/GaiaHub_results/horologium_1/Gaia_dr4/horologium_1_gaia_files_euclid3rh.json'
EU_GAIA_COPIES = sorted(Path('/bootes_raid6/users/kmckinnon/bp3m/GaiaHub_results/horologium_1/Gaia_dr4/corrected').glob('*_gaiacorr_tpb.csv'))
LSST_ROOT = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/Rubin/LSST/bp3m_store/fields/Sculptor_dSph')
EU_ENV = {'BP3M_GAIA_RELEASE': 'dr4', 'BP3M_EUCLID_FLOOR_MAS': '0', 'BP3M_EUCLID_PROVISIONAL_CAL': 'dr4q0nep_t14x2hyd4q_1204',
          'BP3M_EUCLID_GAIA_LIST': EU_GAIA_LIST, 'BP3M_EUCLID_EXTRA_DIR': 'matched_gaia_extra_sat',
          'BP3M_GAIA_FILES': os.pathsep.join(str(p) for p in EU_GAIA_COPIES), 'BP3M_EUCLID_ALLOW_LEGACY_FP': '1',   # regression input only
          'BP3M_GAIA_MODEL': 'release=dr4;zp=tpb;inflate=1.165'}   # the store's (12-04) interim DR4 model
ALL_ENV = sorted(set(EU_ENV) | {'BP3M_GAIA_FILES', 'BP3M_GAIA_MODEL', 'BP3M_EUCLID_EXPFRAME', 'BP3M_EUCLID_ALLQUADS', 'BP3M_EUCLID_ALLUNITS', 'BP3M_EUCLID_QUAD_LIST',
                                 'BP3M_EUCLID_CORRNOISE', 'BP3M_EUCLID_MODES', 'BP3M_EUCLID_GAIA2P', 'BP3M_EUCLID_SATFRAG',
                                 'BP3M_EUCLID_GROUP_SIGMA'})


def setenv(**kw):
    for k in ALL_ENV:
        os.environ.pop(k, None)
    for k, v in kw.items():
        os.environ[k] = str(v)


def canon(images, spi, faint=None):
    """picklable, order-preserving copy of the loader output."""
    im = {n: {k: (np.asarray(v) if isinstance(v, (np.ndarray, list, tuple)) and k != 'exposure_group' else v)
              for k, v in m.items() if k not in ('exposure_group', 'exposure_group_sigma_env', 'test3_astrom_only')}
          for n, m in images.items()}
    caps = {n: {k: m[k] for k in ('exposure_group', 'exposure_group_sigma_env', 'test3_astrom_only') if k in m} for n, m in images.items()}
    return dict(names=list(images), images=im, spi={n: d.reset_index(drop=True) for n, d in spi.items()},
                faint=None if faint is None else faint.reset_index(drop=True), caps=caps)


def eu_matches(store, units, n_quads=3, n_faint=25, seed=1):
    """HST-style match rows from the store itself: Gaia matches + faint sources of a few quadrants, fake HST image / index."""
    L = store.label; rng = np.random.default_rng(seed); rows = []; k = 0
    for u in units:
        mg = pd.read_parquet(EU_ROOT / 'matched_gaia' / f'{u}.parquet')
        for det in sorted(mg.det.unique())[:n_quads]:
            src, mgd, _ = store.load_detector(u, det)
            g = mgd.head(40)
            for r in g.itertuples():
                rows.append({f'{L}_expnum': u, f'{L}_ext': det, f'{L}_src_index': int(r.src_index), 'gaia_source_id': str(r.gaia_source_id),
                             'hst_image': f'fake{k % 4}', 'hst_index': k, 'residual_sigma': 0.1}); k += 1
            nf = src[~src.src_index.isin(mgd.src_index)]
            nf = nf.iloc[rng.choice(len(nf), min(n_faint, len(nf)), replace=False)]
            for r in nf.itertuples():
                rows.append({f'{L}_expnum': u, f'{L}_ext': det, f'{L}_src_index': int(r.src_index), 'gaia_source_id': None,
                             'hst_image': f'fake{k % 4}', 'hst_index': k, 'residual_sigma': 0.1,
                             f'{L}_ra_prop': float(r.ra_al), f'{L}_dec_prop': float(r.dec_al)}); k += 1
    m = pd.DataFrame(rows)
    m['is_gaia'] = m.gaia_source_id.notna() & (m.gaia_source_id.astype(str).str.len() > 3)
    return m


def lsst_matches(store, n_faint=30, seed=2):
    L = store.label; rng = np.random.default_rng(seed); rows = []; k = 0
    for (v, d) in sorted(store.metas):
        if store.bulk_posterior(v, d) is None:
            continue
        src, mg, _ = store.load_detector(v, d)
        for r in mg.head(60).itertuples():
            rows.append({f'{L}_expnum': v, f'{L}_ext': d, f'{L}_src_index': int(r.src_index), 'gaia_source_id': str(r.gaia_source_id),
                         'hst_image': f'fake{k % 5}', 'hst_index': k, 'residual_sigma': 0.1}); k += 1
        nf = src[~src.src_index.isin(mg.src_index.astype(int))]
        nf = nf.iloc[rng.choice(len(nf), min(n_faint, len(nf)), replace=False)]
        for r in nf.itertuples():
            rows.append({f'{L}_expnum': v, f'{L}_ext': d, f'{L}_src_index': int(r.src_index), 'gaia_source_id': None,
                         'hst_image': f'fake{k % 5}', 'hst_index': k, 'residual_sigma': 0.1,
                         f'{L}_ra_prop': float(r.ra_al), f'{L}_dec_prop': float(r.dec_al)}); k += 1
    m = pd.DataFrame(rows)
    m['is_gaia'] = m.gaia_source_id.notna() & (m.gaia_source_id.astype(str).str.len() > 3)
    return m


def err(fn):
    try:
        fn()
    except SystemExit as e:
        return f'SystemExit: {e}'
    except Exception as e:                                      # noqa: BLE001
        return f'{type(e).__name__}: {e}'
    return 'no error'


def main(out, work):
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    from bp3m.data_loader_ground import build_ground_images
    from bp3m.pipeline.euclid_store import EuclidStore
    from bp3m.pipeline.ground_stores import LSSTStore
    R = {}
    setenv(**EU_ENV)
    st = EuclidStore(EU_ROOT, tag=EU_TAG)
    L = st.label
    units = [int(u) for u in st.units.index]
    empty = pd.DataFrame({f'{L}_expnum': pd.Series(dtype='int64'), f'{L}_ext': pd.Series(dtype='int64'),
                          f'{L}_src_index': pd.Series(dtype='int64'), 'star_id': pd.Series(dtype='int64'),
                          'is_gaia': pd.Series(dtype=bool), 'link_ok': pd.Series(dtype=bool), 'gaia_source_id': pd.Series(dtype=str)})
    ql = work / 'quad_list.csv'
    pd.DataFrame({'unit': [units[0]] * 12 + [units[1]] * 12, 'det': list(range(30, 42)) * 2}).to_csv(ql, index=False)
    cn_s = work / 'corrnoise_scalar.json'
    cn_s.write_text(json.dumps(dict(s_x_mas=0.4, s_y_mas=0.35, ell_arcsec=40.0, f_mas=0.3, pix_arcsec=0.1, id='regress_scalar')))
    cn_m = work / 'corrnoise_fm.json'
    cn_m.write_text(json.dumps(dict(s_x_mas=0.4, s_y_mas=0.35, ell_arcsec=40.0, f_mas=0.0, pix_arcsec=0.1, id='regress_fm',
                                    f_knots_vis=[18.0, 21.0, 24.0], f_vals_mas=[0.2, 0.5, 1.5])))
    M = eu_matches(st, units[:2])
    from bp3m.data_loader_ground import assign_faint_star_ids
    M = assign_faint_star_ids({L: M})[L]; M = M[M.is_gaia | M.link_ok].reset_index(drop=True)
    gs = '0.00014,2.25e-06,2.35e-06,0.208'
    # E1: telescope mode, the run's settings, quadrant list (size)
    setenv(**EU_ENV, BP3M_EUCLID_EXPFRAME=1, BP3M_EUCLID_GAIA2P=1, BP3M_EUCLID_SATFRAG=1, BP3M_EUCLID_QUAD_LIST=ql, BP3M_EUCLID_GROUP_SIGMA=gs)
    R['E1_telescope'] = canon(*build_ground_images(EU_ROOT, st, empty, prior_inflate=10.0, all_units=True))
    # E1b: telescope mode, every quadrant of two exposures' worth is too big -> whole store but no SATFRAG (quadrant list off)
    setenv(**EU_ENV, BP3M_EUCLID_EXPFRAME=1)
    st_b = EuclidStore(EU_ROOT, tag=EU_TAG)
    R['E1b_telescope_allunits'] = canon(*build_ground_images(EU_ROOT, st_b, empty, prior_inflate=10.0, all_units=True))
    # E2: telescope mode + CORRNOISE f(m)
    setenv(**EU_ENV, BP3M_EUCLID_EXPFRAME=1, BP3M_EUCLID_GAIA2P=1, BP3M_EUCLID_QUAD_LIST=ql, BP3M_EUCLID_CORRNOISE=cn_m)
    R['E2_corrnoise_fm'] = canon(*build_ground_images(EU_ROOT, st, empty, prior_inflate=10.0, all_units=True))
    # E3: HST-match path, sky frame per quadrant, scalar CORRNOISE
    setenv(**EU_ENV, BP3M_EUCLID_CORRNOISE=cn_s)
    R['E3_hst_match_corrnoise'] = canon(*build_ground_images(EU_ROOT, st, M.copy(), prior_inflate=10.0))
    # E4: HST-match path + ALLQUADS + EXPFRAME + GAIA2P, list-restricted
    setenv(**EU_ENV, BP3M_EUCLID_EXPFRAME=1, BP3M_EUCLID_ALLQUADS=1, BP3M_EUCLID_GAIA2P=1, BP3M_EUCLID_QUAD_LIST=ql)
    R['E4_allquads'] = canon(*build_ground_images(EU_ROOT, st, M.copy(), prior_inflate=10.0))
    # E5: + ALLUNITS
    setenv(**EU_ENV, BP3M_EUCLID_EXPFRAME=1, BP3M_EUCLID_ALLQUADS=1, BP3M_EUCLID_ALLUNITS=1, BP3M_EUCLID_QUAD_LIST=ql)
    R['E5_allunits'] = canon(*build_ground_images(EU_ROOT, st, M.copy(), prior_inflate=10.0))
    # error paths
    setenv(**EU_ENV, BP3M_EUCLID_ALLUNITS=1)
    R['X1_allunits_without_allquads'] = err(lambda: build_ground_images(EU_ROOT, st, M.copy()))
    setenv(**EU_ENV, BP3M_EUCLID_ALLQUADS=1)
    R['X2_allquads_without_expframe'] = err(lambda: build_ground_images(EU_ROOT, st, M.copy()))
    setenv(**EU_ENV, BP3M_EUCLID_EXPFRAME=1, BP3M_EUCLID_ALLQUADS=1, BP3M_EUCLID_QUAD_LIST=work / 'bad_list.csv')
    pd.DataFrame({'unit': [units[0]], 'det': [144]}).to_csv(work / 'bad_list.csv', index=False)
    R['X3_bad_quad_list'] = err(lambda: build_ground_images(EU_ROOT, st, M.copy()))
    from bp3m.pipeline.telescopes import join_ground_only
    setenv(**EU_ENV)
    R['X4_join_without_expframe'] = err(lambda: join_ground_only(EU_ROOT.parent, 'horologium_1', None, [(st, 10.0)]))
    # LSST (DR3 store)
    setenv(BP3M_GAIA_RELEASE='dr3')
    ls = LSSTStore(LSST_ROOT)
    ML = assign_faint_star_ids({'lsst': lsst_matches(ls)})['lsst']
    ML = ML[ML.is_gaia | ML.link_ok].reset_index(drop=True)
    R['L1_lsst'] = canon(*build_ground_images(LSST_ROOT, ls, ML, prior_inflate=10.0))
    R['X5_join_lsst'] = err(lambda: join_ground_only(LSST_ROOT.parent, 'Sculptor_dSph', None, [(ls, 10.0)]))
    os.environ['BP3M_EUCLID_CORRNOISE'] = str(cn_s); os.environ['BP3M_EUCLID_EXPFRAME'] = '1'
    R['L2_lsst_with_euclid_env'] = canon(*build_ground_images(LSST_ROOT, ls, ML, prior_inflate=10.0))
    # solver: telescope mode on the quadrant list, exposure groups on, short fit
    setenv(**EU_ENV, BP3M_EUCLID_EXPFRAME=1, BP3M_EUCLID_GAIA2P=1, BP3M_EUCLID_QUAD_LIST=ql, BP3M_EUCLID_GROUP_SIGMA=gs)
    from bp3m.pipeline.telescopes import seed_gaia_catalog
    lst0 = work / 'empty_list.json'; lst0.write_text('[]')
    os.environ['BP3M_EUCLID_GAIA_LIST'] = str(lst0)                 # seeding only: the copies are given, no list tables (no copy builds)
    cat, _files = seed_gaia_catalog(work, 'horologium_1', [str(p) for p in EU_GAIA_COPIES])
    os.environ['BP3M_EUCLID_GAIA_LIST'] = EU_GAIA_LIST
    imgs, spi, cat2, maps = join_ground_only(EU_ROOT.parent, 'horologium_1', cat, [(st, 10.0)])
    R['S0_join'] = dict(canon(imgs, spi), cat=cat2.reset_index(drop=True), maps=(dict(maps[0]), list(maps[1])))
    from bp3m.solver import BP3MSolver
    s = BP3MSolver(imgs, spi, cat2, *maps)
    res = s.fit(n_iter=3)
    R['S1_groups'] = [(np.asarray(i), w) for i, w in s._euclid_groups]
    R['S1_fit'] = res
    R['S1_prior'] = {n: (np.asarray(d['r_prior']), np.asarray(d['C_r_prior_inv'])) for n, d in s._img_data.items() if d is not None}
    R['S1_test3'] = dict(getattr(s, '_euclid_test3_counts', {}))
    pickle.dump(R, open(out, 'wb'))
    print('done', sorted(R))


if __name__ == '__main__':
    os.environ['BP3M_EUCLID_TEST3'] = '1'      # read at solver import: the solver part runs with the astrometry-only test 3 on
    try:
        main(sys.argv[1], sys.argv[2])
    except Exception:
        traceback.print_exc(); sys.exit(1)
