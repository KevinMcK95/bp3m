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
    (d / f'{name}_flc.fits').write_text('flc')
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
    MF._CREATED.clear()
    k4 = MF.key_for(dict(p4, gdc_id='g1'))
    with pytest.raises(RuntimeError, match='REQUIRE_CACHED'):
        MF.guard_write(d / f'matched_gaia_{k4}.csv')                 # in-place rewrite of an existing keyed file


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
               'download_hst.py', 'match_files.py')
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
