"""12-27 (job 1386zu; audit review 240 item 4): in a joint HST + JWST run the cross-match files of BOTH telescopes must be
found.  The JWST matching step keys its files with its own common parameters (no HST GDC model, 10 px search, wide plate
priors, jwst_xmatch_version); the process selection was ONE parameter set, so after the JWST step every HST image was looked
up under the JWST set, not found, and dropped by the loader ('Skipped 8 directories'); with --skip_crossmatch the JWST images
were the ones not found.  The selection now carries one parameter set per image telescope."""
import json
import pytest
from pathlib import Path
from bp3m import match_files as mf

HP = {'xmatch_algo_version': 4, 'discovery_max_offset': 50, 'pos_corr_model': '/m/models:v13a', 'sigma_rot_deg': 0.03,
      'gaia_release': 'dr4'}
JP = dict(HP, discovery_max_offset=10, pos_corr_model=None, sigma_rot_deg=0.1, jwst_xmatch_version=1)
NAMES = {'HST': 'jabc01xyq', 'JWST': 'jw01305003001_02101_00001_nrca1'}


def _clean():
    import os
    for k in list(os.environ):
        if k.startswith('BP3M_XMATCH_PARAMS') or k in (mf.ENV_RECORD, mf.ENV_LEGACY):
            os.environ.pop(k, None)
    mf._CACHE.clear()


@pytest.fixture
def tree(tmp_path):
    _clean()
    dirs = {}
    for tel, P in (('HST', HP), ('JWST', JP)):
        d = tmp_path / 'F' / tel / 'mastDownload' / tel / NAMES[tel]
        d.mkdir(parents=True)
        kn = mf.names(mf.key_for(mf.image_params(d, P)))
        (d / kn['status']).write_text(json.dumps({'status': 'success', 'params': mf.image_params(d, P)}))
        for w in ('matched', 'transformation'):
            (d / kn[w]).write_text('x\n')
        dirs[tel] = d
    yield dirs
    _clean()


def test_both_found_after_the_jwst_step_left_its_selection(tree):
    mf.set_params_by_telescope({'HST': HP, 'JWST': JP})
    mf.set_params(JP)                       # what run_cross_match(telescope='JWST') leaves in the process
    for tel in ('HST', 'JWST'):
        assert mf.path(tree[tel], 'transformation').exists(), tel
        assert mf.path(tree[tel], 'matched').exists(), tel
        assert mf.resolve(tree[tel])['kind'] == 'keyed', tel


def test_both_found_when_no_matching_step_ran(tree):
    mf.set_params_by_telescope({'HST': HP, 'JWST': JP})
    mf.set_params(HP)                       # --skip_crossmatch: the selection of the run-key step (primary telescope)
    for tel in ('HST', 'JWST'):
        assert mf.path(tree[tel], 'transformation').exists(), tel


def test_one_parameter_set_alone_is_as_before(tree):
    """No per-telescope entry: an image resolves under the one selected set (keys and names unchanged)."""
    mf.set_params(HP)
    r = mf.resolve(tree['HST'])
    assert r['key'] == mf.key_for(mf.image_params(tree['HST'], HP)) and r['kind'] == 'keyed'
    assert mf.resolve(tree['JWST'])['kind'] == 'none'
    assert not mf.path(tree['JWST'], 'transformation').exists()


def test_per_telescope_entry_does_not_change_a_key(tree):
    mf.set_params(HP)
    k0 = mf.resolve(tree['HST'])['key']
    mf.set_params_by_telescope({'HST': HP, 'JWST': JP})
    assert mf.resolve(tree['HST'])['key'] == k0
    assert mf.resolve(tree['JWST'])['key'] == mf.key_for(mf.image_params(tree['JWST'], JP))


def test_telescope_of_a_folder(tree):
    assert mf.telescope_of_dir(tree['HST']) == 'HST' and mf.telescope_of_dir(tree['JWST']) == 'JWST'
    assert mf.telescope_of_dir(Path('/x/F/HST/mastDownload/HST/jw_like_name')) == 'HST'


def test_field_files_of_every_telescope(tree):
    fd = tree['HST'].parents[3]
    mf.set_params(HP); mf.set_field_mode(mf.run_key(HP))
    assert mf.field_paths(fd, 'cross_match_catalog') == [mf.field_path(fd, 'cross_match_catalog')]
    mf.set_params_by_telescope({'HST': HP, 'JWST': JP})
    got = mf.field_paths(fd, 'cross_match_catalog')
    assert got == [fd / mf.field_name('cross_match_catalog', mf.run_key(HP)),
                   fd / mf.field_name('cross_match_catalog', mf.run_key(JP))]
    mf.set_params_by_telescope({'HST': HP})
    assert mf.field_paths(fd, 'cross_match_catalog') == [fd / mf.field_name('cross_match_catalog', mf.run_key(HP))]


def test_record_finds_the_jwst_folder(tree):
    mf.set_params_by_telescope({'HST': HP, 'JWST': JP}); mf.set_params(HP)
    rec = mf.record([NAMES['HST'], NAMES['JWST']], tree['HST'].parent)
    for tel in ('HST', 'JWST'):
        assert rec['images'][NAMES[tel]]['kind'] == 'keyed' and rec['images'][NAMES[tel]]['matched'], tel
    assert set(rec['params_by_telescope']) == {'HST', 'JWST'}


def test_telescope_params_is_the_one_place():
    from bp3m.pipeline import cross_match as cm
    kw = dict(hst_pix_floor=0.5, min_matches=3, max_mag_diff=5.0, scale_sweep=False, discovery_max_offset=50,
              use_resid_floor=True, prior_sigma_rot_deg=None, prior_sigma_scale=None, prior_sigma_skew=None,
              init_resid_max=5.0, pos_corr_model='/m/models:v13a')
    h = cm.telescope_params('HST', verbose=False, **kw)
    assert h[0] == cm.xmatch_params(verbose=False, **kw)[0] and h[4] == '/m/models:v13a' and h[5] == 50
    j = cm.telescope_params('JWST', verbose=False, **kw)
    ref = cm.xmatch_params(verbose=False, **dict(kw, pos_corr_model=None, discovery_max_offset=cm.JWST_DISCOVERY_MAX_OFFSET))[0]
    assert j[0] == dict(ref, jwst_xmatch_version=cm.JWST_XMATCH_VERSION) and j[4] is None and j[5] == cm.JWST_DISCOVERY_MAX_OFFSET
    assert j[0] != h[0]


def test_the_run_and_the_workers_carry_the_per_telescope_selection():
    root = Path(mf.__file__).resolve().parents[1]
    assert mf.ENV_BYTEL in mf.ENV_KEYS
    run = (root / 'bp3m_run.py').read_text()
    assert 'set_params_by_telescope(' in run and 'ENV_KEYS' in run
    assert 'ENV_KEYS' in (root / 'bp3m' / 'data_loader_flc.py').read_text()
    assert 'telescope_params(' in (root / 'bp3m' / 'pipeline' / 'cross_match.py').read_text().split('def run_cross_match')[1]
