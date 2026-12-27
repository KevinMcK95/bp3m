"""11-28 settings-propagation audit, Phase 1 fixes (AUDIT_1128.md): synthetic run_config dicts and small arrays.

Rule under test: a result-affecting setting is recorded at the stage that sets it and inherited downstream; a downstream
value that differs from the record is a hard error; an old run_config without the key keeps today's behaviour + a WARNING.
"""
import contextlib
import io
import json
import os
import shutil
import sys
import types

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bp3m import run_provenance as PV                                # noqa: E402
from bp3m import hst_noise as HN                                     # noqa: E402
from bp3m import hst_prior as HP                                     # noqa: E402

D = '/home/jupyter-kmckinnon/data_bootes/hst_dist_corr/ml/v13a/v13cA'
NOISE = f'{D}/noise_starH_r1.json'
PRIOR = f'{D}/priorC/calib_priors/bp3m_prior_calib_v13c_r2.json'
BASE = f'{D}/models_v13a_pinned_dmclamp'
GREF = f'{D}/priorC/rows8f_prior_model_v13c_g8.json'
PCM = f'{BASE}:v13a#gauge=affine8k,gauge_ref=prior:{GREF}'


def _run(fn):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            out = fn()
        except SystemExit as e:
            out = e
    return out, buf.getvalue()


def _clean():
    HN.set_model(None); HN.set_uncovered_floor(None); HP.set_model(None); HP.set_sibling(False)


# ── fix 3: environment and model-file provenance ─────────────────────────────────────────────────────────────────────
def test_env_record_classes():
    env = {'BP3M_EUCLID_GROUP_SIGMA': '1,2,3,4', 'BP3M_MEMOPT': '1', 'BP3M_HST_NOISE_MODEL': '/x', 'BP3M_MEMBER_COND_PLX': '1',
           'BP3M_SOMETHING_NEW': 'a', 'PATH': '/bin'}
    out, log = _run(lambda: PV.env_record(env))
    assert out['result_affecting'] == {'BP3M_EUCLID_GROUP_SIGMA': '1,2,3,4'}
    assert out['other'] == {'BP3M_MEMOPT': '1'} and out['managed'] == {'BP3M_HST_NOISE_MODEL': '/x'}
    assert out['stage'] == {'BP3M_MEMBER_COND_PLX': '1'} and out['unknown'] == {'BP3M_SOMETHING_NEW': 'a'}
    assert 'WARNING' in log and 'BP3M_SOMETHING_NEW' in log


def test_check_env_equal_differs_missing_and_old():
    rec = {'bp3m_env': PV.env_record({'BP3M_EUCLID_GROUP_SIGMA': '1,2,3,4', 'BP3M_MEMOPT': '1'})}
    assert PV.check_env(rec, 's', 'u', {'BP3M_EUCLID_GROUP_SIGMA': '1,2,3,4'}) == []          # other-class var may differ
    for env in ({'BP3M_EUCLID_GROUP_SIGMA': '9,2,3,4'}, {}, {'BP3M_EUCLID_GROUP_SIGMA': '1,2,3,4', 'BP3M_EUCLID_V2': '1'}):
        out, _ = _run(lambda: PV.check_env(rec, 's', 'u', env))
        assert isinstance(out, SystemExit), env                                                  # differ / unset / extra
    out, log = _run(lambda: PV.check_env({}, 's', 'u', {'BP3M_EUCLID_V2': '1'}))                 # old run_config: warning
    assert not isinstance(out, SystemExit) and 'WARNING' in log and 'BP3M_EUCLID_V2=1' in log


def test_model_files_hashes_and_check(tmp_path):
    _clean()
    try:
        HN.set_model(NOISE); HP.set_model(PRIOR)
        mf = PV.model_files(pos_corr_model=PCM)
        assert set(mf) >= {'hst_noise_model', 'hst_prior_model', 'gdc_model'}
        assert os.path.realpath(GREF) in mf['gdc_model'] and any(p.endswith('normalization.json') for p in mf['gdc_model'])
        PV.check_files({'model_file_sha256': mf}, 's', 'u')                                      # unchanged: fine
        f = tmp_path / 'm.json'; f.write_text('{"a": 1}')
        rec = {'model_file_sha256': {'x': {str(f): PV.sha256(f)}}}
        PV.check_files(rec, 's', 'u')
        f.write_text('{"a": 2}')
        out, _ = _run(lambda: PV.check_files(rec, 's', 'u'))
        assert isinstance(out, SystemExit) and 'changed' in str(out)
        f.unlink()
        out, _ = _run(lambda: PV.check_files(rec, 's', 'u'))
        assert isinstance(out, SystemExit) and 'missing' in str(out)
        out, log = _run(lambda: PV.check_files({}, 's', 'u'))
        assert out is None and 'WARNING' in log
    finally:
        _clean()


def test_setting_from_record():
    assert _run(lambda: PV.setting_from_record({'k': 3}, 'k', None, 's', 'u', 1))[0] == 3
    assert _run(lambda: PV.setting_from_record({'k': 3}, 'k', 3, 's', 'u', 1))[0] == 3
    assert isinstance(_run(lambda: PV.setting_from_record({'k': 3}, 'k', 4, 's', 'u', 1))[0], SystemExit)
    out, log = _run(lambda: PV.setting_from_record({}, 'k', None, 's', 'u', 1))
    assert out == 1 and 'WARNING' in log


def test_announce_gaia_env(monkeypatch):
    monkeypatch.setenv('BP3M_GAIA_MODEL', 'cov=fab_scalar;floor=diag;zp=none')
    _, log = _run(lambda: PV.announce_gaia_env('st'))
    assert 'BP3M_GAIA_MODEL is set in the environment' in log


# ── fix 1: indv warm start ─────────────────────────────────────────────────────────────────────────────────────────
def test_indv_settings_mismatch_full_set():
    from bp3m.pipeline import run_alignment as RA
    want = RA._indv_run_settings(gaia_csv=None, pos_corr_model=PCM, pos_err_floor=0.01, poly_order=1, fit_chip_offset=True,
                                 split_ccd=False, pos_corr_table=None, exclude_2p_from_alignment=False,
                                 prior_hyperparams_cli={'sigma_rot_deg': None, 'sigma_scale': None, 'sigma_skew': 1e-5,
                                                        'sigma_pointing_mas': None, 'sigma_chip_px': None})
    cfg = {'gaia_csv_md5': None, 'pos_corr_model': PCM, 'pos_corr_table': None, 'pos_err_floor': 0.01, 'poly_order': 1,
           'fit_chip_offset': True, 'split_ccd': False, 'exclude_2p_from_alignment': False,
           'prior_hyperparams_cli': {'sigma_rot_deg': None, 'sigma_scale': None, 'sigma_skew': 1e-5, 'sigma_pointing_mas': None,
                                     'sigma_chip_px': None, 'use_pair_prior': False},
           'indv_fit_version': RA.INDV_FIT_VERSION}
    assert RA._indv_settings_mismatch(cfg, want) == ([], [])
    for k, v in (('pos_corr_model', BASE + ':v13a'), ('pos_err_floor', 0.05), ('poly_order', 2), ('fit_chip_offset', False),
                 ('split_ccd', True), ('pos_corr_table', '/t.npz'), ('exclude_2p_from_alignment', True),
                 ('indv_fit_version', 2), ('gaia_csv_md5', 'abc')):
        bad, _ = RA._indv_settings_mismatch(dict(cfg, **{k: v}), want)
        assert bad and bad[0].startswith(k), (k, bad)
    bad, _ = RA._indv_settings_mismatch(dict(cfg, prior_hyperparams_cli=dict(cfg['prior_hyperparams_cli'], sigma_scale=3e-5)), want)
    assert bad and 'sigma_scale' in bad[0]                                                       # a prior-width sweep refits
    old = {k: v for k, v in cfg.items() if k not in ('pos_corr_table', 'exclude_2p_from_alignment', 'prior_hyperparams_cli')}
    bad, unv = RA._indv_settings_mismatch(old, want)                                             # pre-11-28 indv fit
    assert bad == [] and unv == ['prior_hyperparams_cli']                                        # legacy None / False match


def test_indv_named_folder_and_n_warm_zero_is_error(tmp_path):
    from bp3m.pipeline import run_alignment as RA
    s = types.SimpleNamespace(n_stars=0, star_id_to_idx={}, images={'j1': {}}, N_R=6, _img_data={})
    out, _ = _run(lambda: RA._apply_indv_init(s, ['j1'], tmp_path, 'F', indv_results_name='BP3M_indv_results_x'))
    assert isinstance(out, SystemExit) and 'BP3M_indv_results_x' in str(out) and 'does not exist' in str(out)
    (tmp_path / 'F' / 'BP3M_indv_results_x').mkdir(parents=True)
    out, log = _run(lambda: RA._apply_indv_init(s, ['j1'], tmp_path, 'F', indv_results_name='BP3M_indv_results_x'))
    assert isinstance(out, SystemExit) and 'n_warm = 0' in str(out)
    assert str(tmp_path / 'F' / 'BP3M_indv_results_x') in log                                    # the NAMED folder is read


def test_indv_cache_key_covers_every_result_kw():
    from bp3m.pipeline import run_alignment as RA
    base = {k: None for k in RA.INDV_RESULT_KW}
    base.update(n_iter=20, poly_order=1, pos_err_floor=0.05, exclude_2p_from_alignment=False, output_dir='/a', no_plots=True)
    rec, sha = RA.indv_run_kw_record(base)
    assert 'output_dir' not in rec and 'pos_corr_table' in rec and 'exclude_2p_from_alignment' in rec
    assert RA.indv_run_kw_record(dict(base, output_dir='/b', no_plots=False))[1] == sha          # output-only kwargs: same key
    for k in ('prior_sigma_scale', 'pos_corr_table', 'exclude_2p_from_alignment', 'two_phase_align', 'influence_k'):
        assert RA.indv_run_kw_record(dict(base, **{k: 1.5}))[1] != sha, k


# ── fix 2: v2 inheritance ─────────────────────────────────────────────────────────────────────────────────────────
def test_v2_inherits_v1_fit_settings():
    from bp3m.pipeline import run_iterate_v2 as RIV
    v1 = {'two_phase_align': True, 'prefit_clean_iters': 2, 'prefit_clean_sigma': 8.0, 'inflate_hst_errors': False,
          'no_align_prior': False, 'exclude_2p_from_alignment': True, 'test_hysteresis_delta': 0.5, 'min_align_demote': 3}
    out, _ = _run(lambda: RIV.inherit_v1_fit_settings(v1))
    assert out == v1
    out, _ = _run(lambda: RIV.inherit_v1_fit_settings(v1, cli_exclude_2p=True))
    assert out['exclude_2p_from_alignment'] is True
    v1b = dict(v1, exclude_2p_from_alignment=False)
    out, _ = _run(lambda: RIV.inherit_v1_fit_settings(v1b, cli_exclude_2p=True))
    assert isinstance(out, SystemExit)                                                            # CLI differs from v1
    out, log = _run(lambda: RIV.inherit_v1_fit_settings({}))                                     # old v1: pre-11-28 v2
    assert out == dict(RIV.V1_INHERITED) and log.count('WARNING') == len(RIV.V1_INHERITED)
    assert out['inflate_hst_errors'] is True and out['two_phase_align'] is False


def test_v2_qso_anchors_and_null_gdc(tmp_path, monkeypatch):
    from bp3m.pipeline import run_iterate_v2 as RIV
    a = tmp_path / 'q.csv'; a.write_text('source_id\n1\n')
    assert RIV.v1_qso_anchor_files({'qso_anchors_files': [str(a)], 'use_qso_anchors': True}) == [str(a)]
    assert RIV.v1_qso_anchor_files({'qso_anchors_files': [], 'use_qso_anchors': False}) is None
    out, log = _run(lambda: RIV.v1_qso_anchor_files({}))
    assert out is None and 'WARNING' in log
    out, _ = _run(lambda: RIV.v1_qso_anchor_files({'qso_anchors_files': [str(tmp_path / 'gone.csv')]}))
    assert isinstance(out, SystemExit)
    # recorded null = none, NEVER the config.toml default
    import bp3m_run
    monkeypatch.setattr(bp3m_run, '_config_value', lambda k: '/config/default:tag')
    assert RIV.resolve_pos_corr_model({'pos_corr_model': None}, None) is None
    assert RIV.resolve_pos_corr_model({'pos_corr_model': 'X:t'}, None) == 'X:t'
    out, log = _run(lambda: RIV.resolve_pos_corr_model({}, None))
    assert out == '/config/default:tag' and 'WARNING' in log
    # 11-29 (user): a CLI value that differs from v1's recorded one is now a hard error (it was an override)
    assert isinstance(_run(lambda: RIV.resolve_pos_corr_model({'pos_corr_model': 'X:t'}, 'none'))[0], SystemExit)


def test_result_dirs_suffix():
    from bp3m.pipeline import result_dirs as RD
    try:
        assert RD.set_from_v1('BP3M_results_ab') == {'v1': 'BP3M_results_ab', 'v2': 'BP3M_v2_results_ab',
                                                       'xmatch': 'hst_xmatch_ab'}
        RD.set_from_v1(None)
        assert (RD.v1(), RD.v2(), RD.xmatch()) == ('BP3M_results', 'BP3M_v2_results', 'hst_xmatch')
        out, _ = _run(lambda: RD.set_from_v1('my_dir'))
        assert isinstance(out, SystemExit)
    finally:
        RD.reset()


# ── fix 4: Euclid ─────────────────────────────────────────────────────────────────────────────────────────────────
def test_euclid_store_floor_follows_t13(tmp_path, monkeypatch):
    from bp3m.pipeline import euclid_store as ES
    pd.DataFrame({'unit': [1]}).to_csv(tmp_path / 'units.csv', index=False)
    monkeypatch.delenv('BP3M_EUCLID_FLOOR_MAS', raising=False)
    assert ES.EuclidStore(tmp_path).pos_floor_mas == 2.0                                          # no calibration: unchanged
    (tmp_path / 't13.json').write_text(json.dumps({'floor_env': 'BP3M_EUCLID_FLOOR_MAS=0'}))
    assert ES.EuclidStore(tmp_path).pos_floor_mas == 0.0                                          # the store's floor
    monkeypatch.setenv('BP3M_EUCLID_FLOOR_MAS', '0')
    assert ES.EuclidStore(tmp_path).pos_floor_mas == 0.0
    monkeypatch.setenv('BP3M_EUCLID_FLOOR_MAS', '2')
    with pytest.raises(ValueError, match='differs'):
        ES.EuclidStore(tmp_path)
    (tmp_path / 't13.json').write_text(json.dumps({'floor_env': 'FLOOR=1'}))
    with pytest.raises(ValueError, match='unparsed'):
        ES.store_floor_mas(tmp_path)


def test_euclid_prep_needs_gaia_model(tmp_path):
    from bp3m.pipeline import euclid_store as ES
    with pytest.raises(ValueError, match='gaia_model is required'):
        ES.prepare_field(tmp_path, 'F', euclid_dir=tmp_path)


def test_readmit_domain_unconditional(monkeypatch):
    from bp3m.pipeline import gaia_only as GO
    monkeypatch.delenv('BP3M_READMIT_DOMAIN', raising=False)
    assert GO.readmit_domain_on() is True
    src = open(os.path.join(ROOT, 'bp3m/pipeline/ground_join.py')).read()
    i = src.index("_ard(_gadd.reset_index(drop=True)")
    assert "BP3M_READMIT_DOMAIN', '') == '1'" not in src[i - 900:i]


# ── fix 5: HST noise ──────────────────────────────────────────────────────────────────────────────────────────────
def test_uncovered_keys_keep_legacy_floor_and_counts():
    _clean()
    try:
        HN.set_model(NOISE)
        meta = dict(instrument='WFC3', detector='IR', filter='F160W')
        c = np.full(3, 1e-4)
        assert np.allclose(HN.covariance(meta, np.zeros(3), c, c, 0 * c, 0.0)[0], 1e-4)         # unset: pre-11-28 (floor 0)
        HN.set_uncovered_floor(HN.LEGACY_FLOOR_PX)
        assert np.allclose(HN.covariance(meta, np.zeros(3), c, c, 0 * c, 0.0)[0], 1e-4 + HN.LEGACY_FLOOR_PX ** 2)   # 12-23: the constant (0.01 px since the user's 12-23 decision; was a literal 0.05)
        cov_meta = dict(instrument='ACS', detector='WFC', filter='F814W')                         # covered: model, unchanged
        a = HN.covariance(cov_meta, np.full(3, -12.0), c, c, 0 * c, 0.0)
        HN.set_uncovered_floor(None)
        assert np.allclose(a[0], HN.covariance(cov_meta, np.full(3, -12.0), c, c, 0 * c, 0.0)[0])
        imgs = {'a': meta, 'b': dict(meta), 'c': cov_meta, 'g': dict(meta, ground_survey='euclid')}
        spi = {'a': pd.DataFrame({'x': range(4)}), 'b': pd.DataFrame({'x': range(2)}), 'c': pd.DataFrame({'x': range(9)})}
        out, log = _run(lambda: HN.uncovered_counts(imgs, spi))
        assert out == {'WFC3/IR/F160W': {'n_images': 2, 'n_dets': 6}} and 'WARNING' in log
        HN.set_model(None)
        assert HN.uncovered_counts(imgs, spi) is None
    finally:
        _clean()


def test_noise_model_gdc_consistency(tmp_path):
    _clean()
    try:
        spec = json.load(open(NOISE))
        p = tmp_path / 'n.json'
        json.dump(spec, open(p, 'w')); HN.set_model(p)
        out, log = _run(lambda: HN.check_consistent(PCM))
        assert out is False and 'could NOT be verified' in log                                   # no record: warning
        spec['pos_corr_model'] = PCM; spec['folds'] = [0, 1, 2, 3]
        json.dump(spec, open(p, 'w')); HN.set_model(None); HN.set_model(p)
        assert _run(lambda: HN.check_consistent(PCM))[0] is True
        for bad in (f'{BASE}:v13a#gauge=affine8,gauge_ref=prior:{GREF}', f'{BASE}:other#gauge=affine8k,gauge_ref=prior:{GREF}', None):
            with pytest.raises(ValueError):
                HN.check_consistent(bad)
        del spec['pos_corr_model']; spec['pos_corr_model_base'] = BASE; spec['gauge_mode'] = 'affine8k'
        json.dump(spec, open(p, 'w')); HN.set_model(None); HN.set_model(p)
        assert _run(lambda: HN.check_consistent(PCM))[0] is True
        with pytest.raises(ValueError):
            HN.check_consistent(f'{BASE}:v13a#gauge=affine8,gauge_ref=prior:{GREF}')
    finally:
        _clean()


def test_uncovered_floor_inherited_and_checked(monkeypatch):
    _clean()
    try:
        cfg = {'hst_noise_model': NOISE, 'hst_prior_model': None, 'hst_sibling_prior': False, HP.UNC_KEY: 0.05}
        _run(lambda: HP.inherit_settings(cfg, 's', 'u'))
        assert HN.uncovered_floor(0.0) == 0.05
        _clean(); monkeypatch.setenv(HN.UNC_ENV, '0.01')
        out, _ = _run(lambda: HP.inherit_settings(cfg, 's', 'u'))
        assert isinstance(out, SystemExit) and HN.UNC_ENV in str(out)
        monkeypatch.delenv(HN.UNC_ENV); _clean(); HN.set_uncovered_floor(0.02)
        _run(lambda: HP.inherit_settings({k: v for k, v in cfg.items() if k != HP.UNC_KEY}, 's', 'u',
                                         legacy={'hst_noise_model': None}))
        assert os.environ.get(HN.UNC_ENV) is None                                                # old cfg: pre-11-28 floor
    finally:
        _clean()


def test_position_override_rows_are_marked():
    from bp3m.pipeline import data_loader_master as DLM
    fd = {'x': np.zeros(4), 'y': np.zeros(4), 'x_gdc': np.zeros(4), 'y_gdc': np.zeros(4), 'cov_xx': np.ones(4),
          'cov_yy': np.ones(4), 'cov_xy': np.zeros(4)}
    jac = [np.ones(4), np.zeros(4), np.zeros(4), np.ones(4)]
    try:
        DLM.set_position_overrides(pd.DataFrame({'obs_id': ['j1'], 'idx': [2], 'x_fit': [0.1], 'y_fit': [0.2],
                                                 'cov_xx_px': [0.3], 'cov_yy_px': [0.4], 'cov_xy_px': [0.0]}))
        assert DLM._apply_overrides('j1', fd, jac) == 1 and fd['_override_rows'] == {2}
        src = open(os.path.join(ROOT, 'bp3m/pipeline/data_loader_master.py')).read()
        assert '_ok = _ok & ~_is_ov' in src                                                        # excluded from the k^2 rows
    finally:
        DLM.set_position_overrides(pd.DataFrame(columns=['obs_id', 'idx', 'x_fit', 'y_fit', 'cov_xx_px', 'cov_yy_px', 'cov_xy_px']))


# ── fix 6: GDC runtime ────────────────────────────────────────────────────────────────────────────────────────────
def test_basis_without_normalization_is_error(tmp_path):
    from bp3m.pos_corr_basis import PosCorrBasis
    for ext in ('json', 'npz'):
        shutil.copy(f'{BASE}/basis_ACS_WFC_F814W_v13a.{ext}', tmp_path)
    with pytest.raises(FileNotFoundError, match='normalization.json'):
        PosCorrBasis(f'{tmp_path}:v13a')


def test_status_summary_counts():
    from bp3m.pos_corr_basis import status_summary, record_status
    a = types.SimpleNamespace(last_status='unmapped')
    m1 = dict(instrument='ACS', detector='WFC', filter='F555W'); record_status(m1, a, None)
    m2 = dict(instrument='ACS', detector='WFC', filter='F814W'); record_status(m2, types.SimpleNamespace(last_status='applied'), (1, 2))
    m3 = dict(instrument='WFC3', detector='UVIS', filter='F850LP', pos_corr_status='ungauged_prior_ref')
    out, log = _run(lambda: status_summary({'a': m1, 'b': m2, 'c': m3, 'g': dict(m1, ground_survey='euclid')}))
    assert out == {'unmapped': {'ACS/WFC/F555W': 1}, 'applied': {'ACS/WFC/F814W': 1},
                   'ungauged_prior_ref': {'WFC3/UVIS/F850LP': 1}}
    assert 'WARNING' in log and 'F850LP' in log


def test_prior_check_full_spec(tmp_path):
    _clean()
    try:
        HP.set_model(PRIOR)
        HP.check_consistent(PCM)                                                                   # the measured pair: fine
        with pytest.raises(ValueError, match='no MLP'):
            HP.check_consistent(f'{BASE}:v13a+mlp:{tmp_path}#gauge=affine8k,gauge_ref=prior:{GREF}')
        with pytest.raises(ValueError):
            HP.check_consistent(f'{BASE}:v13a:noorbit#gauge=affine8k,gauge_ref=prior:{GREF}')
        s = json.load(open(PRIOR)); s['pos_corr_model_base'] = BASE + ':v13a'
        p = tmp_path / 'p.json'; json.dump(s, open(p, 'w')); HP.set_model(p)
        HP.check_consistent(PCM)
        with pytest.raises(ValueError):
            HP.check_consistent(f'{BASE}:v13b#gauge=affine8k,gauge_ref=prior:{GREF}')               # recorded tag differs
    finally:
        _clean()


def test_pop_fit_gdc_must_equal_v1():
    from bp3m.pipeline.run_pop_fit import resolve_pos_corr_model_popfit as R
    assert R({'pos_corr_model': PCM}, None, 'u') == PCM
    assert R({'pos_corr_model': PCM}, PCM, 'u') == PCM
    assert R({'pos_corr_model': None}, 'none', 'u') is None
    for cli in ('none', BASE + ':v13a'):
        assert isinstance(_run(lambda: R({'pos_corr_model': PCM}, cli, 'u'))[0], SystemExit)
    assert isinstance(_run(lambda: R({'pos_corr_model': None}, PCM, 'u'))[0], SystemExit)
    out, log = _run(lambda: R({}, None, 'u'))
    assert out is None and 'WARNING' in log


# ── fix 7: standalone CTE / rotation inherit everything ───────────────────────────────────────────────────────────
def test_cte_inherits_alignment_settings(tmp_path):
    from bp3m.pipeline import run_alignment_cte as RAC
    _clean()
    try:
        cfg = {'pos_corr_model': None, 'pos_corr_table': None, 'pos_err_floor': 0.01, 'fit_chip_offset': True,
               'prior_hyperparams_cli': {'sigma_rot_deg': None, 'sigma_scale': 3e-5, 'sigma_skew': None,
                                         'sigma_pointing_mas': None, 'use_pair_prior': False, 'sigma_chip_px': 0.02},
               'hst_noise_model': None, 'hst_prior_model': None, 'hst_sibling_prior': False,
               'gaia_model': None, 'gaia_reference_domain': None, 'bp3m_env': PV.env_record({**PV.effective_switches(), 'BP3M_PARAM_SETTLE': 'off'}), 'model_file_sha256': {}}      # 12-25: the record is made from a dict, not from the test environment; it must name the stopping value the suite runs with ('off', tests/conftest.py)
        json.dump(cfg, open(tmp_path / 'run_config.json', 'w'))
        out, log = _run(lambda: RAC.inherit_alignment_settings(tmp_path, 'bp3m-cte'))
        assert not isinstance(out, SystemExit), out
        assert out['pos_err_floor'] == 0.01 and out['fit_chip_offset'] is True
        assert out['prior_kw'] == {'prior_sigma_scale': 3e-5, 'use_pair_prior': False, 'prior_sigma_chip_px': 0.02}
        out, _ = _run(lambda: RAC.inherit_alignment_settings(tmp_path, 'bp3m-cte', pos_err_floor=0.05))
        assert isinstance(out, SystemExit) and 'pos_err_floor' in str(out)
        rec = RAC.inherited_record(_run(lambda: RAC.inherit_alignment_settings(tmp_path, 'bp3m-cte'))[0])
        assert rec['pos_err_floor'] == 0.01 and 'bp3m_env' in rec and 'gaia_model' in rec
        os.remove(tmp_path / 'run_config.json')                                                   # no run_config: legacy
        out, log = _run(lambda: RAC.inherit_alignment_settings(tmp_path, 'bp3m-joint-cte', legacy_floor=5e-3))
        assert out['pos_err_floor'] == 5e-3 and out['pos_corr_model'] is None and 'WARNING' in log
    finally:
        _clean()


# ── fix 8: couplings ──────────────────────────────────────────────────────────────────────────────────────────────
def _pair_solver(n_chip=0, sigma_pair=None):
    from bp3m.solver import BP3MSolver
    s = BP3MSolver.__new__(BP3MSolver)
    s.N_R = 6 + n_chip; s.N_CHIP = n_chip; s.poly_order = 1
    s._use_pair_prior = True
    for k in ('rot_deg', 'scale', 'skew', 'pointing'):
        setattr(s, f'_sigma_pair_{k}_cli', None if sigma_pair is None else sigma_pair[k])
        setattr(s, f'_prior_sigma_pair_{k}', None if sigma_pair is None else sigma_pair[k])
    s.image_names, s.images, s._img_data = [], {}, {}
    tau = np.r_[np.full(4, 1e-3 ** -2), np.full(2, 50.0 ** -2), np.full(n_chip, 1.0)]
    for root, rot in (('jx01', 10.0), ('jx02', 40.0)):
        for sfx in ('_hi', '_lo'):
            nm = root + sfx
            th = np.radians(rot)
            s.image_names.append(nm)
            s.images[nm] = dict(dec0=0.0, orig_rot_deg=rot, initial_scale_ratio=1.0, instrument='ACS', detector='WFC', filter='F606W')
            s._img_data[nm] = dict(r_prior=np.r_[np.cos(th), np.sin(th), -np.sin(th), np.cos(th), 0, 0, np.zeros(n_chip)],
                                   C_r_prior_inv=np.diag(tau))
    return s


def test_pair_prior_is_hierarchical_n2():
    from bp3m.solver import DEG2RAD
    # pair widths below sqrt(2) x the per-image widths (prior: 1e-3 in a..d, 50 mas pointing)
    sp = dict(rot_deg=0.5 * 1e-3 / DEG2RAD, scale=5e-4, skew=5e-4, pointing=20.0)
    s = _pair_solver(sigma_pair=sp)
    _clean()
    out, _ = _run(lambda: (s._build_pair_groups(), s._build_sibling_couplings()))
    assert len(s._pair_groups) == 2 and len(s._sib_groups) == 2 and s._chip_pairs == []
    nr = 6
    for idx, Dm in s._sib_groups:
        P = [s._img_data[s.image_names[j]]['C_r_prior_inv'] for j in idx]
        Q = Dm.copy()
        for k in range(2):
            Q[k * nr:(k + 1) * nr, k * nr:(k + 1) * nr] += P[k]
        Sig = np.linalg.inv(Q)
        for k in range(2):                                                    # each chip keeps exactly its own prior
            assert np.allclose(Sig[k * nr:(k + 1) * nr, k * nr:(k + 1) * nr], np.linalg.inv(P[k]), rtol=1e-6, atol=1e-14)
        Dd = np.r_[np.eye(nr), -np.eye(nr)].T                                 # hi - lo
        Cd = Dd @ Sig @ Dd.T
        assert np.isclose(np.sqrt(Cd[4, 4]), sp['pointing'], rtol=1e-6)        # pair difference = the pair width
        meta = s.images[s.image_names[idx[0]]]
        G = s._sibling_param_map(meta)
        Cth = np.linalg.inv(G) @ Cd @ np.linalg.inv(G).T
        assert np.isclose(np.sqrt(Cth[0, 0]), sp['rot_deg'] * DEG2RAD, rtol=1e-6)
        assert np.isclose(np.sqrt(Cth[1, 1]), sp['scale'], rtol=1e-6)


def test_pair_prior_errors():
    big = dict(rot_deg=0.10, scale=5e-4, skew=2e-4, pointing=100.0)          # the instrument defaults: wider than sqrt(2) tau
    s = _pair_solver(sigma_pair=big)
    with pytest.raises(ValueError, match='chip-pair prior'):
        s._build_pair_groups(); s._build_sibling_couplings()
    s = _pair_solver(n_chip=2, sigma_pair=big)
    with pytest.raises(ValueError, match='8p'):
        s._build_pair_groups()


def test_no_align_prior_with_coupling_raises():
    from bp3m.solver import DEG2RAD
    s = _pair_solver(sigma_pair=dict(rot_deg=0.5 * 1e-3 / DEG2RAD, scale=5e-4, skew=5e-4, pointing=20.0))
    _run(lambda: (s._build_pair_groups(), s._build_sibling_couplings()))
    with pytest.raises(ValueError, match='no_align_prior with same-visit sibling / chip-pair prior'):
        s._check_no_align_prior_couplings()
    s._sib_groups = []; s._euclid_groups = [(np.arange(6), 1, np.eye(6))]
    with pytest.raises(ValueError, match='Euclid exposure-group'):
        s._check_no_align_prior_couplings()
    s._euclid_groups = []
    s._check_no_align_prior_couplings()                                       # nothing on: fine
    src = open(os.path.join(ROOT, 'bp3m/solver.py')).read()
    i = src.index('if no_align_prior:\n')
    assert src.index('self._check_no_align_prior_couplings()', i) < src.index('"C_r_prior_inv"] = np.zeros', i)


def test_sparse_refuses_no_align_prior():
    # (the Euclid exposure groups are hierarchical _sib_groups since user decision 7, so every path that applies the sibling
    # prior applies them too -- tests/test_euclid_groups_1128.py; the sparse solver still refused no_align_prior silently)
    from bp3m.solver_sparse import BP3MSolverSparse
    s = BP3MSolverSparse.__new__(BP3MSolverSparse)
    with pytest.raises(NotImplementedError, match='no_align_prior'):
        BP3MSolverSparse.fit(s, no_align_prior=True)


def test_cte_v2_fixed_point_refuses_priors():
    from bp3m.pipeline import cte_popfit_v2 as CV2
    s = types.SimpleNamespace(n_gz=0, _img_data={'a': {'C_r_prior_inv': np.eye(6)}}, _sib_groups=[], _euclid_groups=[])
    with pytest.raises(NotImplementedError, match='image priors'):
        CV2.run_cte_v2(s, ['a'], {}, {}, lambda *a, **k: None, np.array([0]), np.zeros(2), np.zeros(6), None,
                       method='fixed_point')


# ── fix 9: pop-fit fallbacks ──────────────────────────────────────────────────────────────────────────────────────
def test_pop_fit_lvd_and_noop_options(tmp_path):
    from bp3m.pipeline import run_pop_fit as RPF
    (tmp_path / 'dwarf_all.csv').write_text('key,distance_modulus,pmra,pmdec\nfoo,20.0,0.1,0.2\n')
    out, _ = _run(lambda: RPF.main(['--name', 'X', '--lvd_key', 'nope', '--lvd_dir', str(tmp_path)]))
    assert isinstance(out, SystemExit) and 'nope' in str(out)
    out, _ = _run(lambda: RPF.main(['--name', 'X', '--lvd_key', 'foo', '--lvd_dir', str(tmp_path)]))
    assert isinstance(out, SystemExit) and 'sigma_pm' in str(out)                                 # no vlos_sigma, no CLI value
    out, _ = _run(lambda: RPF.main(['--name', 'X', '--hst_max_per_image', '5']))
    assert isinstance(out, SystemExit) and 'master_v2' in str(out)


def test_pop_fit_v2_seed_no_fallback(tmp_path):
    from bp3m.pipeline import run_pop_fit as RPF
    (tmp_path / 'F').mkdir(); (tmp_path / 'F' / 'member_seed.csv').write_text('gaia_source_id\n1\n')
    with pytest.raises(FileNotFoundError, match='member_seed_v2'):
        RPF._resolve_member_seed(tmp_path, 'F', 'master_v2', None, True, False)
    assert RPF._resolve_member_seed(tmp_path, 'F', 'v1', None, True, False) == tmp_path / 'F' / 'member_seed.csv'


# ── fix 10: small ones ────────────────────────────────────────────────────────────────────────────────────────────
def test_a18_gauge_appended_before_prior_check():
    src = open(os.path.join(ROOT, 'bp3m_run.py')).read()
    assert src.index("args.pos_corr_model = f'{args.pos_corr_model}#gauge={args.pos_corr_gauge}'") < \
        src.index('_hp_check(args.pos_corr_model)')


def test_a13_crossmatch_run_config_strict(tmp_path):
    from bp3m.pipeline import hst_catalog_crossmatch as HCX
    assert HCX.read_run_config(tmp_path) == {}
    (tmp_path / 'run_config.json').write_text('{broken')
    out, _ = _run(lambda: HCX.read_run_config(tmp_path))
    assert isinstance(out, SystemExit) and 'unreadable' in str(out)
    ctx = HCX.indv_context(tmp_path, {'poly_order': 1, 'pos_err_floor': 0.01, 'indv_results_name': 'BP3M_indv_results_z',
                                      'hst_noise_model': None})
    assert ctx['name'] == 'BP3M_indv_results_z' and ctx['want']['pos_err_floor'] == 0.01 and 'gaia_csv_md5' not in ctx['want']


def test_a9_reference_domain_record(monkeypatch):
    from bp3m import gaia_model as GM
    monkeypatch.setattr(GM, 'model_copy', lambda: 'v3real4c')
    monkeypatch.delenv(GM.ENV_ACK_DOMAIN, raising=False)
    GM.check_reference_domain_record({'gaia_reference_domain': 'v3_domain'}, 's', 'u')
    GM.check_reference_domain_record(None, 's', 'u')
    out, _ = _run(lambda: GM.check_reference_domain_record({'gaia_model': 'x'}, 's', 'u'))
    assert isinstance(out, SystemExit) and 'ack_legacy_reference_domain' in str(out)
    monkeypatch.setenv(GM.ENV_ACK_DOMAIN, '1')
    out, log = _run(lambda: GM.check_reference_domain_record({'gaia_model': 'x'}, 's', 'u'))
    assert out is None and 'WARNING' in log
    monkeypatch.setattr(GM, 'model_copy', lambda: None)
    monkeypatch.delenv(GM.ENV_ACK_DOMAIN)
    GM.check_reference_domain_record({'gaia_model': 'x'}, 's', 'u')                               # no cut here: fine


# ── fix 4, Euclid calibration agent additions (11-28) ─────────────────────────────────────────────────────────────
def _t14x2_store(root, gaia='v3j2cand_1.1.0_kposX', nep=True, floor='BP3M_EUCLID_FLOOR_MAS=0 (E1 baked in)'):
    pd.DataFrame({'unit': [1]}).to_csv(root / 'units.csv', index=False)
    json.dump({'gaia_model': gaia, 'nep_only': nep, 'floor_env_required': floor, 'camera_id': 'cam',
               'fp_registration': {'kind': 'pixel'},      # 12-23: required by check_fp_registration since 72b9ce2 (12-06)
               'inputs': [{'role': 'camera', 'sha256': 'aa'}, {'role': 'E1x2 error model', 'sha256': 'bb'}],
               'output_quads': {'1': 'cc'}}, open(root / 'calibration_t14x2.json', 'w'))


def test_euclid_t14x2_store_provenance(tmp_path, monkeypatch):
    from bp3m.pipeline import euclid_store as ES
    from bp3m import gaia_model as GM
    monkeypatch.delenv('BP3M_EUCLID_FLOOR_MAS', raising=False)
    monkeypatch.setattr(GM, 'override_files', lambda: ['/x/Gaia/corrected_bp3m/F_gaiacorr_v3j2cand_1.1.0_kposX.csv'])
    _t14x2_store(tmp_path)
    st = ES.EuclidStore(tmp_path)
    assert st.pos_floor_mas == 0.0 and st.calibration['inputs'] == {'camera': 'aa', 'E1x2 error model': 'bb'}
    monkeypatch.setenv('BP3M_EUCLID_FLOOR_MAS', '2')
    with pytest.raises(ValueError, match='differs'):
        ES.EuclidStore(tmp_path)
    monkeypatch.delenv('BP3M_EUCLID_FLOOR_MAS')
    _t14x2_store(tmp_path, nep=False)
    with pytest.raises(ValueError, match='nep_only'):
        ES.EuclidStore(tmp_path)
    _t14x2_store(tmp_path, gaia='v3real4c')
    with pytest.raises(ValueError, match="run's"):
        ES.EuclidStore(tmp_path)
    _t14x2_store(tmp_path, floor=None)                                        # calibrated, no declared floor: error
    with pytest.raises(ValueError, match='declares no floor'):
        ES.EuclidStore(tmp_path)


def test_euclid_prep_refuses_calibrated_and_symlinks(tmp_path):
    from bp3m.pipeline import euclid_store as ES
    root = tmp_path / 'bp3m' / 'F'; root.mkdir(parents=True)
    (root / 't13.json').write_text('{}')
    with pytest.raises(RuntimeError, match='CALIBRATED'):
        ES.prepare_field(tmp_path, 'F', euclid_dir=tmp_path, gaia_model='m')
    (root / 't13.json').unlink()
    cam = tmp_path / 'cam_units.csv'; cam.write_text('unit\n1\n'); (root / 'units.csv').symlink_to(cam)
    with pytest.raises(RuntimeError):
        ES.prepare_field(tmp_path, 'F', euclid_dir=tmp_path, gaia_model='m')
    assert cam.read_text() == 'unit\n1\n'                                     # the camera store is untouched


def test_euclid_gaia_model_inherits_run(tmp_path, monkeypatch):
    from bp3m.pipeline import euclid_store as ES
    from bp3m import gaia_model as GM
    monkeypatch.setattr(GM, 'override_files', lambda: ['/a/x_gaiacorr_v3j2cand_1.1.0_kposX.csv'])
    assert ES.resolve_euclid_gaia_model(None, tmp_path) == 'v3j2cand_1.1.0_kposX'
    assert isinstance(_run(lambda: ES.resolve_euclid_gaia_model('v3real4c', tmp_path))[0], SystemExit)
    (tmp_path / 'prep.json').write_text(json.dumps({'gaia_model': 'v3real4c'}))
    assert isinstance(_run(lambda: ES.resolve_euclid_gaia_model(None, tmp_path))[0], SystemExit)
    monkeypatch.setattr(GM, 'override_files', lambda: None)
    assert isinstance(_run(lambda: ES.resolve_euclid_gaia_model(None, tmp_path / 'none'))[0], SystemExit)


def test_pop_fit_compares_euclid_store_record():
    from bp3m.pipeline.run_pop_fit import check_euclid_stores
    st = types.SimpleNamespace(label='euclid', root='/s', tag=None, pos_floor_mas=0.0, calibration={'inputs': {'camera': 'aa'}})
    rec = {'euclid_stores': {'/s': {'label': 'euclid', 'tag': None, 'pos_floor_mas': 0.0, 'calibration': {'inputs': {'camera': 'aa'}}}}}
    check_euclid_stores(rec, [st], 'u')
    st.calibration = {'inputs': {'camera': 'zz'}}
    assert isinstance(_run(lambda: check_euclid_stores(rec, [st], 'u'))[0], SystemExit)
    _, log = _run(lambda: check_euclid_stores({}, [st], 'u'))
    assert 'WARNING' in log
