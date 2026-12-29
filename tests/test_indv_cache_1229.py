"""Which stored single-image fits a run uses again (bp3m.indv_cache, 12-29)."""
import copy
import hashlib
import json

import numpy as np
import pytest

from bp3m import indv_cache as IC
from test_modes_family_1223 import _write, family  # noqa: F401  (fixture)

SPEC = 'release=dr4;cov=as_given;floor=modes;zp=d4k;inflate=none;modes='


def _sha(kw):
    return hashlib.sha256(json.dumps(kw, sort_keys=True).encode()).hexdigest()


def _pair(tmp, modes, ids, image='jabc01abq', floor=0.01):
    """(stored record, its folder, a run that asks for exactly the same)."""
    from bp3m.run_provenance import recorded_align_switches
    kw = {'n_iter': 50, 'clip_sigma': 4.5, 'pos_err_floor': floor, 'use_sparse': True}
    par = {'n_iter': 50, 'clip_sigma': 4.5, 'pos_err_floor': floor, 'hst_sibling_prior': False, 'indv_fit_version': 7}
    cfg = {'image_names': [image], 'gaia_release': 'dr4', 'matched_gaia_md5': 'm1', 'gdc_id': 'g1', 'gaia_model': SPEC + str(modes),
           'gaia_csv_md5': 'c1', 'gaia_package_key': 'p1', 'indv_run_kw': kw, 'indv_run_kw_sha': _sha(kw), **par}
    d = tmp / 'fits' / image; d.mkdir(parents=True)
    (d / 'run_config.json').write_text(json.dumps(cfg))
    (d / 'stellar_astrometry.csv').write_text('Gaia_id,ra\n' + ''.join(f'{int(i)},1.0\n' for i in ids))
    run = {'release': 'dr4', 'matched_gaia_md5': 'm1', 'gdc_id': 'g1', 'gdc_file': 'x', 'gaia_spec': SPEC + str(modes),
           'gaia_csv_md5': 'c1', 'gaia_package_key': 'p1', 'align_switches': recorded_align_switches(cfg), 'kw': copy.deepcopy(kw),
           'kw_sha': _sha(kw), 'params': copy.deepcopy(par),
           'cli': dict.fromkeys(('pos_corr_table', 'exclude_2p_from_alignment', 'sigma_rot_deg', 'sigma_scale', 'sigma_skew',
                                 'sigma_pointing_mas', 'sigma_chip_px'))}
    return cfg, d, run


def _floor(run, f):
    run['kw']['pos_err_floor'] = f; run['kw_sha'] = _sha(run['kw']); run['params']['pos_err_floor'] = f


def test_the_same_settings_are_used_again(tmp_path, family):
    cfg, d, run = _pair(tmp_path, family['base'], family['ids'][:9])
    assert IC.stale(cfg, d, run) == ''


@pytest.mark.parametrize('key,value,reason', [
    ('release', 'dr3', 'gaia_release'), ('matched_gaia_md5', 'm2', 'matched_gaia_md5'), ('matched_gaia_md5', None, 'matched_gaia_md5'),
    ('gdc_id', 'g2', 'gdc_id'), ('gaia_csv_md5', 'c2', 'gaia_csv_md5'), ('gaia_package_key', None, 'gaia_package_key'),
    ('align_switches', {'other': 1}, 'align_switches')])
def test_one_changed_setting_is_refused_and_named(tmp_path, family, key, value, reason):
    cfg, d, run = _pair(tmp_path, family['base'], family['ids'][:9])
    run[key] = value
    assert IC.stale(cfg, d, run) == reason


def test_a_changed_fit_setting_is_named(tmp_path, family):
    cfg, d, run = _pair(tmp_path, family['base'], family['ids'][:9])
    run['kw']['clip_sigma'] = 3.0; run['kw_sha'] = _sha(run['kw'])
    assert IC.stale(cfg, d, run) == 'clip_sigma'
    cfg['indv_run_kw'] = dict(run['kw'])                      # the record does not belong to its own hash: not believed
    assert 'not recorded' in IC.stale(cfg, d, run)
    cfg, d, run = _pair(tmp_path / 'b', family['base'], family['ids'][:9])
    run['params']['indv_fit_version'] = 8
    assert IC.stale(cfg, d, run) == 'indv_fit_version'


@pytest.mark.parametrize('stored,asked,ok', [
    (0.01, {'HST': 0.01, 'JWST': 0.05}, True), ({'HST': 0.01, 'JWST': 0.05}, 0.01, True), ({'hst': 0.01}, {'HST': 0.01, 'JWST': 0.02}, True),
    (0.01, {'HST': 0.02, 'JWST': 0.01}, False), ({'HST': 0.02, 'JWST': 0.01}, 0.01, False), (0.01, {'JWST': 0.01}, False), (0.01, 0.02, False)])
def test_the_floor_of_the_images_own_telescope_decides(tmp_path, family, stored, asked, ok):
    cfg, d, run = _pair(tmp_path, family['base'], family['ids'][:9], floor=stored)
    _floor(run, asked)
    assert IC.stale(cfg, d, run) == ('' if ok else 'pos_err_floor')


def test_a_jwst_fit_is_compared_with_the_jwst_floor(tmp_path, family):
    cfg, d, run = _pair(tmp_path, family['base'], family['ids'][:9], image='jw01226001001_05201_00001_nrca1')
    _floor(run, {'HST': 0.01, 'JWST': 0.05})
    assert IC.stale(cfg, d, run) == 'pos_err_floor'
    _floor(run, {'HST': 0.05, 'JWST': 0.01})
    assert IC.stale(cfg, d, run) == ''


def test_an_extended_mode_file_is_the_same_model_only_for_identical_rows(tmp_path, family):
    f = family
    cfg, d, run = _pair(tmp_path, f['base'], f['ids'][:9])
    run['gaia_spec'] = SPEC + str(f['e1'])                    # all stars of the fit are in both files
    assert IC.stale(cfg, d, run) == ''
    cfg, d, run = _pair(tmp_path / 'b', f['e1'], np.r_[f['ids'][:9], f['add'][:1]])
    run['gaia_spec'] = SPEC + str(f['base'])                  # one star of the fit is missing from the run's file
    assert 'only one of the two files' in IC.stale(cfg, d, run)
    run['gaia_spec'] = SPEC + str(f['e2'])                    # its row differs in the last bit
    assert 'differ' in IC.stale(cfg, d, run)


def test_a_moved_folder_and_another_family(tmp_path, family, capsys):
    f = family; new = tmp_path / 'moved'; new.mkdir()
    for k in ('base', 'e1'):
        (new / f[k].name).write_bytes(f[k].read_bytes())
    cfg, d, run = _pair(tmp_path, f['base'], f['ids'][:9])
    run['gaia_spec'] = SPEC + str(new / f['base'].name)
    for q, h in ((f['base'], 'h1'), (new / f['base'].name, 'h1')):
        (q.parent / (q.name + '.json')).write_text(json.dumps({'sha256': h}))
    assert IC.stale(cfg, d, run) == ''
    (new / (f['base'].name + '.json')).write_text(json.dumps({'sha256': 'h2'}))      # both files there, other content
    assert 'other content' in IC.stale(cfg, d, run)
    cfg['gaia_model'] = SPEC + '/gone/' + f['base'].name                              # the recorded path is gone: said once
    IC._NOTED.clear(); capsys.readouterr()
    assert IC.stale(cfg, d, run) == '' and IC.stale(cfg, d, run) == ''
    assert capsys.readouterr().out.count('accepted by its name') == 1
    cfg['gaia_model'] = SPEC + str(f['e1']); run['gaia_spec'] = SPEC + str(new / f['e1'].name)
    assert 'another folder' in IC.stale(cfg, d, run)          # the name of an extended copy does not fix its content
    other = f['tmp'] / 'd4kmodes_x_fpaaaa_cccc.npz'; _write(other, f['ids'], f['M'], f['W'], f['R'])
    cfg['gaia_model'] = SPEC + str(f['base']); run['gaia_spec'] = SPEC + str(other)
    assert 'different mode-file families' in IC.stale(cfg, d, run)
    run['gaia_spec'] = SPEC.replace('inflate=none', 'inflate=1.1') + str(f['base'])
    assert IC.stale(cfg, d, run) == 'gaia_model'


def test_records_from_before_the_settings_hash(tmp_path, family):
    cfg, d, run = _pair(tmp_path, family['base'], family['ids'][:9])
    del cfg['indv_run_kw_sha'], cfg['indv_run_kw']
    assert IC.stale(cfg, d, run) == ''
    run['cli']['sigma_chip_px'] = 0.015
    assert IC.stale(cfg, d, run) == 'sigma_chip_px'
    cfg['prior_hyperparams_cli'] = {'sigma_chip_px': 0.015}
    assert IC.stale(cfg, d, run) == ''
    run['cli']['pos_corr_table'] = 't.csv'
    assert 'pos_corr_table' in IC.stale(cfg, d, run)


def test_the_list_and_the_printed_reasons(tmp_path, family):
    cfg, d, run = _pair(tmp_path, family['base'], family['ids'][:9])
    _, _, _ = _pair(tmp_path, family['base'], family['ids'][:9], image='jabc01acq')
    out = []
    runs = {'jabc01abq': run, 'jabc01acq': {**run, 'gdc_id': 'g2'}, 'jabc01adq': run}
    assert IC.cached(list(runs), tmp_path / 'fits', runs.get, log=out.append) == ['jabc01abq']
    assert len(out) == 1 and 'gdc_id: 1' in out[0] and 'no stored fit: 1' in out[0]


@pytest.mark.parametrize('bad', ['12.0', '1.28e5', 'x', ''])
def test_an_id_that_is_not_a_whole_number_is_refused(tmp_path, family, bad):
    cfg, d, run = _pair(tmp_path, family['base'], family['ids'][:9])
    with open(d / 'stellar_astrometry.csv', 'a') as f:
        f.write(f'{bad},1.0\n')
    run['gaia_spec'] = SPEC + str(family['e1'])
    assert 'not a whole number' in IC.stale(cfg, d, run)


def test_a_damaged_file_is_not_usable_and_does_not_stop_the_run(tmp_path, family):
    cfg, d, run = _pair(tmp_path, family['base'], family['ids'][:9])
    (d / 'stellar_astrometry.csv').write_text('')
    run['gaia_spec'] = SPEC + str(family['e1']); out = []
    assert IC.cached(['jabc01abq'], tmp_path / 'fits', lambda n: run, log=out.append) == []
    assert 'could not be compared' in out[0]


def _run_source():
    from pathlib import Path
    return (Path(__file__).resolve().parents[1] / 'bp3m_run.py').read_text()


def _want_keys():
    """The keys bp3m_run.py really asks for, read from its source."""
    import re
    s = _run_source(); i = s.index('_want_params = {')
    return re.findall(r"'(\w+)':", s[i:s.index('\n            }', i)])


def test_every_compared_setting_refuses_a_planted_difference(tmp_path, family):
    """Audit review 404 item 3d: moving the test out of bp3m_run.py has lost no key."""
    from bp3m.pipeline.run_alignment import INDV_RESULT_KW
    want = _want_keys()
    assert set(want) == {'n_iter', 'n_samples', 'clip_sigma', 'poly_order', 'split_ccd', 'fit_chip_offset', 'inflate_hst_errors',
                         'two_phase_align', 'pos_err_floor', 'hst_noise_model', 'hst_prior_model', 'hst_sibling_prior',
                         'pos_corr_model', 'indv_fit_version'}               # the list of the old function (a717f65)
    cfg, d, run = _pair(tmp_path, family['base'], family['ids'][:9])
    kw = {k: 0.01 if k == 'pos_err_floor' else 1 for k in INDV_RESULT_KW}
    par = {k: 0.01 if k == 'pos_err_floor' else 1 for k in want}
    cfg.update(par, indv_run_kw=kw, indv_run_kw_sha=_sha(kw)); run.update(kw=dict(kw), kw_sha=_sha(kw), params=dict(par))
    assert IC.stale(cfg, d, run) == ''
    for k in want:
        assert IC.stale(cfg, d, {**run, 'params': {**par, k: 2}}) == k
    for k in INDV_RESULT_KW:
        q = {**kw, k: 2}
        assert IC.stale(cfg, d, {**run, 'kw': q, 'kw_sha': _sha(q)}) == k
        c = {**cfg, 'indv_run_kw': {x: v for x, v in kw.items() if x != k}}; c['indv_run_kw_sha'] = _sha(c['indv_run_kw'])
        assert IC.stale(c, d, run) == k                       # a setting the stored fit did not record
    old = {k: v for k, v in cfg.items() if not k.startswith('indv_run_kw')}
    for k in run['cli']:
        assert k in IC.stale(old, d, {**run, 'cli': {**run['cli'], k: 1}})
    c = {k: v for k, v in cfg.items() if k != 'gdc_id'}
    assert IC.stale(c, d, run) == '' and IC.stale(c, d, {**run, 'gdc_file': 'OFFICIAL_JFRAME'}) == 'gdc_id'


def test_the_run_hands_over_everything_the_test_reads():
    import re
    s = _run_source(); i = s.index('def _run_of(_img):'); given = set(re.findall(r"'(\w+)':", s[i:s.index('_n_all = len(', i)]))
    from pathlib import Path
    read = set(re.findall(r"run\['(\w+)'\]", Path(IC.__file__).read_text()))
    assert read == given
    j = s.index('_cli_kw = {'); assert set(re.findall(r"'(\w+)':", s[j:i])) == {
        'pos_corr_table', 'exclude_2p_from_alignment', 'sigma_rot_deg', 'sigma_scale', 'sigma_skew', 'sigma_pointing_mas', 'sigma_chip_px'}
