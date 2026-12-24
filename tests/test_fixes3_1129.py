"""11-29 user decision 9: keyed HST x Gaia cross-match files (bp3m.match_files), the v2 GDC-override error and the F13
Euclid-CLI check.  Synthetic image directories (a dummy FLC, a 1-row catalogue FITS with GDC_ID) and a fake GaiaHub
process_single_image that writes matched_gaia.csv / transformation.csv into the directory it is given."""
import contextlib
import io
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bp3m import match_files as MF                                 # noqa: E402
from bp3m.pipeline import cross_match as CM                         # noqa: E402

V4 = '/x/ml/v4/gdc_basis_v2:C_r2'
V7 = '/x/ml/v7x/models_v7dX_pinned:v7dX+mlp:/x/run_final_X#gauge=affine8,gauge_ref=prior:/x/prior_model_sweep.json'


def _q(fn):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            return fn()
        except SystemExit as e:
            return e


def _image(root, name, gdc_id='g1'):
    from astropy.io import fits
    d = Path(root) / 'F' / 'HST' / 'mastDownload' / 'HST' / name
    d.mkdir(parents=True, exist_ok=True)
    # 12-24: a real (empty) FITS file: the absolute-brightness gate reads camera and filter from the exposure header
    fits.PrimaryHDU(header=fits.Header({'INSTRUME': 'ACS', 'DETECTOR': 'WFC', 'FILTER1': 'F814W', 'FILTER2': 'CLEAR2L'})).writeto(d / f'{name}_flc.fits', overwrite=True)
    h = fits.Header(); h['GDC_ID'] = gdc_id
    fits.BinTableHDU.from_columns([fits.Column(name='x_gdc', format='D', array=np.zeros(1))], header=h).writeto(
        d / f'{name}_flc_catalog.fits', overwrite=True)
    return d


def _params(pcm):
    return _q(lambda: CM.xmatch_params(pos_corr_model=pcm, verbose=False))[0]


def _fake_psi(tag):
    def psi(hst, gaia_df, **kw):
        r = Path(hst['root'])
        pd.DataFrame({'hst_index': [0, 1], 'gaia_source_id': [128, 256], 'tag': [tag, tag]}).to_csv(r / 'matched_gaia.csv', index=False)
        pd.DataFrame({'parameter': ['ra_cen', 'chance_fa_prob'], 'value': [1.0, 0.0]}).to_csv(r / 'transformation.csv', index=False)
        (r / 'processing_log.txt').write_text(f'fake {tag}\n')
    return psi


def _match(d, params, tag, monkeypatch):
    import gaia_cross_match.cross_match as GCM
    monkeypatch.setattr(GCM, 'process_single_image', _fake_psi(tag))
    hst = {'root': str(d), 'flc': str(d / f'{d.name}_flc.fits'), 'catalog': str(d / f'{d.name}_flc_catalog.fits')}
    pm = dict(params, gdc_id=CM.catalog_gdc_id(hst['catalog']))
    return CM._match_one((hst, pd.DataFrame({'source_id': [1]}), {'params_meta': pm}))


@pytest.fixture
def clean():
    MF.clear()
    yield
    MF.clear(); os.environ.pop('BP3M_REQUIRE_CACHED', None)


def test_keyed_write_and_read(tmp_path, monkeypatch, clean):
    d = _image(tmp_path, 'ja')
    p4 = _params(V4)
    name, n, err = _match(d, p4, 'v4', monkeypatch)
    assert err is None and n == 2
    k = MF.key_for(dict(p4, gdc_id='g1'))
    assert (d / f'matched_gaia_{k}.csv').exists() and (d / f'transformation_{k}.csv').exists()
    assert json.loads((d / f'xmatch_status_{k}.json').read_text())['status'] == 'success'
    assert not (d / 'matched_gaia.csv').exists() and not (d / 'xmatch_status.json').exists()      # no unkeyed write
    assert not list(d.glob('.xmatch_work_*'))                                                   # scratch removed
    MF.set_params(p4)
    assert MF.path(d, 'matched') == d / f'matched_gaia_{k}.csv' and MF.resolve(d)['kind'] == 'keyed'
    assert CM._xmatch_cache_status(d, dict(p4, gdc_id='g1'))[0] == 'skip'


def test_no_overwrite_across_keys_and_legacy_untouched(tmp_path, monkeypatch, clean):
    d = _image(tmp_path, 'jb')
    p4, p7 = _params(V4), _params(V7)
    # a legacy result of the v4 params (unkeyed files + xmatch_status.json)
    pd.DataFrame({'hst_index': [5], 'gaia_source_id': [384]}).to_csv(d / 'matched_gaia.csv', index=False)
    (d / 'transformation.csv').write_text('parameter,value\nra_cen,2.0\n')
    (d / 'xmatch_status.json').write_text(json.dumps({'status': 'success', 'n_matched': 1, 'params': dict(p4, gdc_id='g1')}))
    leg = {f: (d / f).read_bytes() for f in ('matched_gaia.csv', 'transformation.csv', 'xmatch_status.json')}
    # the v7 run: no file for its key -> matched into NEW keyed files
    assert CM._xmatch_cache_status(d, dict(p7, gdc_id='g1'))[0] == 'run'
    _match(d, p7, 'v7', monkeypatch)
    k7 = MF.key_for(dict(p7, gdc_id='g1'))
    assert (d / f'matched_gaia_{k7}.csv').exists()
    assert {f: (d / f).read_bytes() for f in leg} == leg                                          # legacy byte-identical
    # the v4 run adopts the legacy files (read-only); the v7 run reads its own
    MF.set_params(p4)
    r4 = MF.resolve(d)
    assert r4['kind'] == 'legacy' and MF.path(d, 'matched') == d / 'matched_gaia.csv'
    assert CM._xmatch_cache_status(d, dict(p4, gdc_id='g1'))[0] == 'skip'
    MF.set_params(p7)
    assert MF.path(d, 'matched') == d / f'matched_gaia_{k7}.csv'
    # a second v7 key write never touches another key's file
    sha7 = MF.sha256(d / f'matched_gaia_{k7}.csv')
    _match(_image(tmp_path, 'jc'), p7, 'v7b', monkeypatch)
    assert MF.sha256(d / f'matched_gaia_{k7}.csv') == sha7
    # materialize: a write for the legacy-adopted key goes to new keyed copies; legacy untouched
    MF.set_params(p4)
    r = MF.materialize(d)
    k4 = MF.key_for(dict(p4, gdc_id='g1'))
    assert r['kind'] == 'keyed' and (d / f'matched_gaia_{k4}.csv').read_bytes() == leg['matched_gaia.csv']
    assert {f: (d / f).read_bytes() for f in leg} == leg
    with pytest.raises(RuntimeError, match='legacy'):
        MF.guard_write(d / 'matched_gaia.csv')


def test_legacy_status_of_other_params_not_adopted(tmp_path, clean):
    d = _image(tmp_path, 'jd', gdc_id='g2')
    p4, p7 = _params(V4), _params(V7)
    pd.DataFrame({'hst_index': [5], 'gaia_source_id': [384]}).to_csv(d / 'matched_gaia.csv', index=False)
    (d / 'xmatch_status.json').write_text(json.dumps({'status': 'success', 'params': dict(p4, gdc_id='g2')}))
    MF.set_params(p7)
    assert MF.resolve(d)['kind'] == 'none' and not MF.path(d, 'matched').exists()
    (d / 'xmatch_status.json').write_text(json.dumps({'status': 'success', 'params': dict(p4, gdc_id='OTHER')}))
    MF.set_params(p4)
    assert MF.resolve(d)['kind'] == 'none'                          # another GDC table: not this key


def test_require_cached_allows_new_key_refuses_rewrite(tmp_path, monkeypatch, clean):
    d = _image(tmp_path, 'je')
    p4, p7 = _params(V4), _params(V7)
    _match(d, p4, 'v4', monkeypatch)
    MF._CREATED.clear()                                             # the file now "pre-exists" for a new process
    monkeypatch.setenv('BP3M_REQUIRE_CACHED', '1')
    name, n, err = _match(d, p7, 'v7', monkeypatch)                 # new key: allowed
    assert err is None and n == 2
    k4 = MF.key_for(dict(p4, gdc_id='g1'))
    _q(lambda: MF.finalize(d, dict(p4, gdc_id='g1'), group_pass=True))   # 11-29b: the v4 key's step completed earlier
    MF._CREATED.clear()
    with pytest.raises(RuntimeError, match='REQUIRE_CACHED'):
        MF.guard_write(d / f'matched_gaia_{k4}.csv')                 # in-place rewrite of an existing FINALIZED key


def test_downstream_readers_follow_recorded_files(tmp_path, monkeypatch, clean):
    d = _image(tmp_path, 'jf')
    p7 = _params(V7)
    _match(d, p7, 'v7', monkeypatch)
    pd.DataFrame({'hst_index': [9], 'gaia_source_id': [999]}).to_csv(d / 'matched_gaia.csv', index=False)   # decoy
    MF.set_params(p7)
    hst_root = d.parent
    rec = MF.record([d.name + '_hi', d.name + '_lo'], hst_root)
    assert rec['images'][d.name]['kind'] == 'keyed' and rec['images'][d.name]['sha256'] == MF.sha256(MF.path(d, 'matched'))
    rcfg = tmp_path / 'run_config.json'; rcfg.write_text(json.dumps({'match_files': rec}))
    MF.clear()
    assert _q(lambda: MF.use_recorded(rcfg, 't')) is True and MF.mode() == 'recorded'
    from bp3m.pipeline.hst_catalog_crossmatch import _load_gaia_match_lookup
    assert _load_gaia_match_lookup(d) == {0: 128, 1: 256}                        # the recorded file, not the decoy
    from bp3m.pipeline.explore_utils import load_cross_match_results
    assert set(load_cross_match_results(tmp_path, 'F')['gaia_source_id']) == {128, 256}
    assert MF.check_recorded_sha('t') == 1
    Path(rec['images'][d.name]['matched']).write_text('hst_index,gaia_source_id\n0,1\n')
    assert isinstance(_q(lambda: MF.check_recorded_sha('t')), SystemExit)
    # an old run_config without the record: legacy names + WARNING
    old = tmp_path / 'old_run_config.json'; old.write_text('{}')
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert MF.use_recorded(old, 't') is False
    assert 'WARNING' in buf.getvalue() and MF.path(d, 'matched') == d / 'matched_gaia.csv'


def test_reader_grep_routes_through_match_files():
    """Every HST-image reader of the cross-match files goes through bp3m.match_files (the remaining direct references are
    writers' scratch dirs, the legacy audit, ground-survey detector dirs or deletion on a PSF refit)."""
    import re, subprocess
    out = subprocess.run(['grep', '-rnE', r"/ ['\"](matched_gaia|transformation)\.csv['\"]", '--include=*.py', 'bp3m', 'bp3m_run.py'],
                         cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
    allowed = ('xmatch_groups.py', 'cross_match.py', 'synthetic.py', 'ground_stores.py', 'cross_match_cfht.py',
               'download_hst.py', 'match_files.py',
               'xmatch_drift.py', 'xmatch_seed_retry.py')          # 12-22: their own temporary folder only
    bad = [l for l in out if not any(a in l.split(':')[0] for a in allowed) and not re.match(r'^\S+:\d+:\s*#', l)]
    assert bad == [], bad


def test_skip_crossmatch_needs_files_of_the_key(tmp_path, clean):
    import bp3m_run
    d = _image(tmp_path, 'jg')
    MF.set_params(_params(V7))
    args = types.SimpleNamespace(telescope='HST', hst_im_type='_flc', skip_crossmatch=True, pos_corr_model=V7)
    out = _q(lambda: bp3m_run._mf_resolve_run(tmp_path, 'F', None, args))
    assert isinstance(out, SystemExit) and 'no cross-match files for this run' in str(out)


def test_v2_gdc_override_is_an_error():
    from bp3m.pipeline import run_iterate_v2 as RIV
    v1 = {'pos_corr_model': V7}
    assert _q(lambda: RIV.resolve_pos_corr_model(v1, V7)) == V7
    assert _q(lambda: RIV.resolve_pos_corr_model(v1, None)) == V7
    for cli in (V7.replace('prior_model_sweep.json', 'prior_model.json'),           # gauge_ref only (the Leo I 10-29 case)
                V7.replace('affine8', 'affine6'), V4, 'none'):
        assert isinstance(_q(lambda: RIV.resolve_pos_corr_model(v1, cli)), SystemExit), cli


def test_f13_pop_fit_euclid_cli_must_match_recorded_store(tmp_path):
    from bp3m.pipeline.run_pop_fit import check_euclid_cli
    E = str(tmp_path / 'euclid')
    v1 = {'ground_surveys': [{'label': 'euclid_t14x', 'root': f'{E}/bp3m/Leo_I', 'prior_inflate': 10.0}]}
    check_euclid_cli(v1, 'Leo_I', True, E, 't14x', 10.0, True, 'u')                                   # same: fine
    check_euclid_cli(v1, 'Leo_I', False, '/default', None, 10.0, False, 'u')                          # nothing given: fine
    for kw in (dict(euclid_dir=str(tmp_path / 'other')), dict(euclid_tag='t13j'), dict(euclid_tag=None),
               dict(euclid_prior_inflate=5.0)):
        a = dict(euclid_dir=E, euclid_tag='t14x', euclid_prior_inflate=10.0); a.update(kw)
        out = _q(lambda: check_euclid_cli(v1, 'Leo_I', True, a['euclid_dir'], a['euclid_tag'], a['euclid_prior_inflate'], True, 'u'))
        assert isinstance(out, SystemExit), kw
    out = _q(lambda: check_euclid_cli({'ground_surveys': []}, 'Leo_I', True, E, None, 10.0, True, 'u'))
    assert isinstance(out, SystemExit) and 'joined no Euclid' in str(out)
    # the recorded-store comparison (fixes-1128) still applies to the stores the pop fit rebuilds
    from bp3m.pipeline.run_pop_fit import check_euclid_stores
    st = types.SimpleNamespace(label='euclid_t14x', root=f'{E}/bp3m/Leo_I', tag='t14x', pos_floor_mas=0.0, calibration=None)
    out = _q(lambda: check_euclid_stores({'euclid_stores': {}}, [st], 'u'))
    assert isinstance(out, SystemExit)


# ── 11-29b: a run finishes its own keyed files; finalized keys stay protected; group-pass failure is fatal ────────
def test_own_keyed_files_rewritable_finalized_protected(tmp_path, monkeypatch, clean):
    d = _image(tmp_path, 'jh')
    p4 = _params(V4); pf = dict(p4, gdc_id='g1'); k = MF.key_for(pf)
    monkeypatch.setenv('BP3M_REQUIRE_CACHED', '1')
    _match(d, p4, 'v4', monkeypatch)                       # this process wrote them (in a pool, the parent registers them)
    sp = d / f'xmatch_status_{k}.json'
    MF.guard_write(sp)                                     # own file: rewritable within the run
    MF._CREATED.clear()                                    # "a pool worker wrote them": the parent registers them
    MF.mark_image_created(d, pf)
    MF.guard_write(sp)
    MF._CREATED.clear()                                    # a LATER run of an unfinalized key (stopped run) may complete it
    _q(lambda: MF.guard_write(sp))
    MF._CREATED.clear()
    assert _q(lambda: MF.finalize(d, pf, group_pass=True)) is True
    st = json.loads(sp.read_text())
    assert st['finalized'] is True and st['group_pass_enabled'] is True
    MF._CREATED.clear()                                    # a finalized key that existed BEFORE the run: protected
    for f in (sp, d / f'matched_gaia_{k}.csv', d / f'transformation_{k}.csv'):
        with pytest.raises(RuntimeError, match='finalized'):
            MF.guard_write(f)


def _run_xm(tmp_path, monkeypatch, group_pass, fail, validate=None):
    import gaia_cross_match.cross_match as GCM
    import gaia_cross_match.validator as GV
    from bp3m.pipeline import xmatch_groups as XG
    monkeypatch.setattr(GV, 'validate_target', validate or (lambda *a, **k: None))
    monkeypatch.setattr(GCM, 'load_gaia_data', lambda *a, **k: pd.DataFrame({'source_id': [1], 'ra': [0.0], 'dec': [0.0]}))
    def _rgp(*a, **k):
        if fail:
            raise ValueError('boom in the group pass')
        return 0
    monkeypatch.setattr(XG, 'run_group_pass', _rgp)
    return _q(lambda: CM.run_cross_match(tmp_path, 'F', n_processes=1, pos_corr_model=V4, group_pass=group_pass))


def test_group_pass_failure_is_fatal_and_disable_is_recorded(tmp_path, monkeypatch, clean):
    d = _image(tmp_path, 'ji')
    p4 = _params(V4); k = MF.key_for(dict(p4, gdc_id='g1'))
    _match(d, p4, 'v4', monkeypatch)                        # cached for the run's key: the 'no work' path
    with pytest.raises(ValueError, match='boom'):
        _run_xm(tmp_path, monkeypatch, group_pass=True, fail=True)
    assert not json.loads((d / f'xmatch_status_{k}.json').read_text()).get('finalized')    # not finalized after a failure
    _run_xm(tmp_path, monkeypatch, group_pass=False, fail=True)                            # disabled: no call, recorded
    st = json.loads((d / f'xmatch_status_{k}.json').read_text())
    assert st['finalized'] is True and st['group_pass_enabled'] is False


def test_euclid_calibration_file_by_declared_version(tmp_path, monkeypatch):
    from bp3m.pipeline import euclid_store as ES
    from bp3m import gaia_model as GM
    monkeypatch.delenv('BP3M_EUCLID_FLOOR_MAS', raising=False)
    monkeypatch.setattr(GM, 'override_files', lambda: ['/x/F_gaiacorr_v3j2cand_1.1.0_kposX.csv'])
    pd.DataFrame({'unit': [1]}).to_csv(tmp_path / 'units.csv', index=False)
    monkeypatch.delenv('BP3M_EUCLID_ALLOW_LEGACY_FP', raising=False)
    # 12-23 (audit T1-B): since 12-07 a store must record a pixel-defined focal plane; the test's calibration predates that
    good = {'gaia_model': 'v3j2cand_1.1.0_kposX', 'nep_only': True, 'floor_env_required': 'BP3M_EUCLID_FLOOR_MAS=0',
            'inputs': [{'role': 'camera', 'sha256': 'hh'}], 'fp_registration': {'kind': 'pixel'}}
    stale = dict(good, nep_only=False, inputs=[{'role': 'camera', 'sha256': 'old'}])
    (tmp_path / 't13.json').write_text(json.dumps({'version': 't14x2hy', 'floor_env': 'BP3M_EUCLID_FLOOR_MAS=0'}))
    (tmp_path / 'calibration_t14x2hy.json').write_text(json.dumps(good))
    (tmp_path / 'calibration_t14x2.json').write_text(json.dumps(stale))          # another version's file: never used
    assert ES.calibration_file(tmp_path).name == 'calibration_t14x2hy.json'
    st = _q(lambda: ES.EuclidStore(tmp_path))
    assert st.calibration['inputs'] == {'camera': 'hh'} and st.calibration['store_version'] == 't14x2hy'
    (tmp_path / 'calibration_t14x2hy.json').write_text(json.dumps(dict(good, nep_only=False)))   # checks kept
    with pytest.raises(ValueError, match='nep_only'):
        _q(lambda: ES.EuclidStore(tmp_path))
    (tmp_path / 'calibration_t14x2hy.json').unlink()                               # declared version without its file
    with pytest.raises(ValueError, match='declared version t14x2hy'):
        ES.calibration_file(tmp_path)
    (tmp_path / 't13.json').unlink(); (tmp_path / 'calibration_t14x2h.json').write_text(json.dumps(good))
    with pytest.raises(ValueError, match='several calibration files'):              # no declared version + ambiguous
        ES.calibration_file(tmp_path)
    (tmp_path / 'calibration_t14x2.json').unlink()
    assert ES.calibration_file(tmp_path).name == 'calibration_t14x2h.json'          # the single file


def test_completed_unfinalized_from_recorded(tmp_path, monkeypatch, clean):
    d = _image(tmp_path, 'jk')
    p4 = _params(V4); pf = dict(p4, gdc_id='g1'); k = MF.key_for(pf)
    _match(d, p4, 'v4', monkeypatch)                       # an earlier run that stopped before finalizing
    t0 = json.loads((d / f'xmatch_status_{k}.json').read_text())['timestamp']
    MF._CREATED.clear(); MF._COMPLETED.clear()
    monkeypatch.setenv('BP3M_REQUIRE_CACHED', '1')
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert MF.finalize(d, pf, group_pass=True) is True
    st = json.loads((d / f'xmatch_status_{k}.json').read_text())
    assert 'completing the UNFINALIZED key' in buf.getvalue()
    assert st['finalized'] and st['completed_unfinalized_from']['previous_status_timestamp'] == t0
    assert st['completed_unfinalized_from']['files'] == [f'xmatch_status_{k}.json']
    # a key finalized by the run that created it carries no such record
    d2 = _image(tmp_path, 'jl'); _match(d2, p4, 'v4', monkeypatch)
    _q(lambda: MF.finalize(d2, pf, group_pass=True))
    assert 'completed_unfinalized_from' not in json.loads((d2 / f'xmatch_status_{k}.json').read_text())


def test_validation_failure_is_fatal_unless_disabled(tmp_path, monkeypatch, clean):
    d = _image(tmp_path, 'jm')
    _match(d, _params(V4), 'v4', monkeypatch)
    def boom(*a, **k):
        raise RuntimeError('validator exploded')
    try:
        with pytest.raises(RuntimeError, match='validator exploded'):
            _run_xm(tmp_path, monkeypatch, group_pass=True, fail=False, validate=boom)
        assert CM.set_validation(False) is False
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            CM._validate_catalog_if_needed('F', tmp_path, force=True)          # disabled: skipped, said loudly
        assert 'DISABLED' in buf.getvalue()
        src = open(os.path.join(ROOT, 'bp3m_run.py')).read()
        assert "'xmatch_validation': not getattr(args, 'no_xmatch_validation', False)" in src      # recorded in run_config
    finally:
        CM.set_validation(True)


def test_euclid_store_without_pixel_focal_plane_is_refused(tmp_path, monkeypatch):
    """12-23 (audit T1-B): the refusal that made the test above fail for weeks is the intended behaviour; pin it."""
    from bp3m.pipeline import euclid_store as ES
    monkeypatch.delenv('BP3M_EUCLID_ALLOW_LEGACY_FP', raising=False)
    f = tmp_path / 'calibration_x.json'
    with pytest.raises(SystemExit):
        ES.check_fp_registration(tmp_path, f, {'gaia_model': 'm'})
    with pytest.raises(SystemExit):
        ES.check_fp_registration(tmp_path, f, {'fp_registration': {'kind': 'header'}})
    ES.check_fp_registration(tmp_path, f, {'fp_registration': {'kind': 'pixel'}})
