"""12-27 (audit reviews 219 items 1, 2; author R472, R473): the run's cross-match key must be the key of the FINAL Gaia model.

bp3m_run selected the key (match_files.set_params / set_field_mode) once, near the start, before Step 2b sets the field modes
(floor=none -> floor=modes).  run_cross_match sets it again after the modes, so an ordinary run reads the right files; a
--skip_crossmatch run never calls run_cross_match and looked under the early key: every image 'none', a hard stop.

Marks:
  1. the premise: for the d4k model the key with floor=none differs from the key with floor=modes, and the modes PATH is not in it;
  2. bp3m_run._mf_select_run_key(args) sets params + field mode to exactly what run_cross_match's own xmatch_params call gives
     under the current model (d4k with modes, d4k without modes, DR3), and returns that key;
  3. calling it again after the model changed moves the selection to the new key (this is the fix), and calling it again with an
     unchanged model changes nothing (DR3 and no-modes keys are the same bytes before and after Step 2b);
  4. main() calls it at the start AND after 'Gaia field modes requirement' and before the forkserver restart / any Step 3-4 pool,
     and nothing else between reads the selection; the legacy branch is not touched.
A real --skip_crossmatch run on a field with production's keyed files is a job, not this file."""
import os, sys, json, inspect, types
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
PKG = '/home/jupyter-kmckinnon/data_bootes/bp3m/pop_fit_review/freeze_d4k_0.9_provisional'
D4K = 'release=dr4;cov=as_given;floor=none;zp=d4k;inflate=none'
KEEP = ('BP3M_GAIA_MODEL', 'BP3M_GAIA_RELEASE', 'BP3M_GAIA_D4K_PACKAGE', 'BP3M_GAIA_D4K_DOMAIN', 'BP3M_XMATCH_PARAMS', 'BP3M_XMATCH_RECORD',
        'BP3M_XMATCH_LEGACY', 'BP3M_XMATCH_FIELD_MODE')


def _args(**kw):
    a = dict(cross_match_pix_floor=0.5, min_matches=3, max_mag_diff=5.0, scale_sweep=False, discovery_max_offset=50,
             auto_resid_floor=False, prior_sigma_rot_deg=None, prior_sigma_scale=None, prior_sigma_skew=None,
             xmatch_init_resid_max=5.0, pos_corr_model=None)
    a.update(kw); return types.SimpleNamespace(**a)


@pytest.fixture
def env():
    from bp3m import match_files as mf
    saved = {k: os.environ.get(k) for k in list(os.environ) if k.startswith(('BP3M_GAIA', 'BP3M_XMATCH', 'BP3M_MATCH'))}
    mf.clear()
    yield mf
    mf.clear()
    for k in [k for k in os.environ if k.startswith(('BP3M_GAIA', 'BP3M_XMATCH', 'BP3M_MATCH'))]:
        os.environ.pop(k, None)
    os.environ.update({k: v for k, v in saved.items() if v is not None})


def _model(kind):
    """Set the process model: 'd4k' (floor none), 'd4k_modes', 'dr3'."""
    from bp3m import gaia_model as gm
    if kind == 'dr3':
        os.environ['BP3M_GAIA_RELEASE'] = 'dr3'; os.environ.pop('BP3M_GAIA_MODEL', None); return gm.current()
    if not Path(PKG).is_dir():
        pytest.skip('frozen d4k package not on this machine')
    os.environ['BP3M_GAIA_RELEASE'] = 'dr4'; os.environ['BP3M_GAIA_D4K_PACKAGE'] = PKG; os.environ['BP3M_GAIA_D4K_DOMAIN'] = 'exclude'
    from dataclasses import replace
    m = gm.set_current(D4K)
    if kind == 'd4k_modes':
        m = gm.set_current(replace(m, floor='modes', modes='/some/where/d4kmodes_x.npz'))
    return m


def _xm(args):
    from bp3m.pipeline.cross_match import xmatch_params
    return json.loads(json.dumps(xmatch_params(
        hst_pix_floor=args.cross_match_pix_floor, min_matches=args.min_matches, max_mag_diff=args.max_mag_diff,
        scale_sweep=args.scale_sweep, discovery_max_offset=args.discovery_max_offset, use_resid_floor=args.auto_resid_floor,
        prior_sigma_rot_deg=args.prior_sigma_rot_deg, prior_sigma_scale=args.prior_sigma_scale, prior_sigma_skew=args.prior_sigma_skew,
        init_resid_max=args.xmatch_init_resid_max, pos_corr_model=args.pos_corr_model, verbose=False)[0], sort_keys=True, default=str))


def test_1_premise_the_key_follows_floor_and_not_the_modes_path(env):
    mf = env; a = _args()
    _model('d4k'); p0 = _xm(a)
    _model('d4k_modes'); p1 = _xm(a)
    assert p0['gaia_xmatch_model'].endswith('floor=none;zp=d4k;inflate=none') and 'floor=modes' in p1['gaia_xmatch_model']
    assert 'modes=' not in p1['gaia_xmatch_model'] and '/some/where' not in json.dumps(p1)
    assert {k for k in p0 if p0[k] != p1[k]} == {'gaia_xmatch_model'} and mf.run_key(p0) != mf.run_key(p1)


@pytest.mark.parametrize('kind', ['d4k', 'd4k_modes', 'dr3'])
def test_2_the_helper_selects_what_run_cross_match_would(env, kind, capsys):
    import bp3m_run
    mf = env; a = _args(pos_corr_model=None if kind == 'dr3' else '/x/models:v13a#gauge=affine8')
    _model(kind); want = _xm(a)
    k = bp3m_run._mf_select_run_key(a, 'test')
    assert k == mf.run_key(want) and mf.mode() == 'params' and mf.params_common() == want
    assert mf.run_key(mf.params_common()) == k
    out = capsys.readouterr().out
    assert f'cross-match key (run' in out and k in out and 'test' in out


def test_3_a_second_call_after_the_modes_moves_the_selection_and_only_then(env):
    import bp3m_run
    mf = env; a = _args(pos_corr_model='/x/models:v13a#gauge=affine8')
    _model('d4k'); k0 = bp3m_run._mf_select_run_key(a, 'start'); raw0 = os.environ[mf.ENV_PARAMS]
    assert bp3m_run._mf_select_run_key(a, 'again') == k0 and os.environ[mf.ENV_PARAMS] == raw0          # unchanged model: same bytes
    _model('d4k_modes'); k1 = bp3m_run._mf_select_run_key(a, 'Step 2b')
    assert k1 != k0 and mf.run_key(mf.params_common()) == k1 and 'floor=modes' in mf.params_common()['gaia_xmatch_model']
    _model('dr3'); mf.clear(); d0 = bp3m_run._mf_select_run_key(_args(), 'start'); rawd = os.environ[mf.ENV_PARAMS]
    assert bp3m_run._mf_select_run_key(_args(), 'Step 2b') == d0 and os.environ[mf.ENV_PARAMS] == rawd  # DR3: not a byte


def test_3b_the_cache_of_resolved_images_is_dropped_by_the_second_call(env):
    import bp3m_run
    mf = env; a = _args()
    _model('d4k'); bp3m_run._mf_select_run_key(a, 'start'); mf._CACHE['x'] = 1
    _model('d4k_modes'); bp3m_run._mf_select_run_key(a, 'Step 2b')
    assert 'x' not in mf._CACHE


def test_4_main_calls_the_helper_at_the_start_and_after_the_modes_before_any_later_pool():
    import bp3m_run
    src = inspect.getsource(bp3m_run.main)
    assert src.count('_mf_select_run_key(args,') == 2
    i0 = src.index('_mf_select_run_key(args,'); i1 = src.index('_mf_select_run_key(args,', i0 + 1)
    req = src.index("Gaia field modes requirement"); fs = src.index("_fs_restart('the Gaia model was final (Step 2b)')")
    assert i0 < src.index('# ── Step') < req < i1 < fs < src.index('run_psf_fitting(') < src.index('_mf_resolve_run(output_dir, field, _restrict, args)')
    assert 'legacy_match_files' in src[src.rfind('\n', 0, i1) - 200:i1]                     # the second call is not made for a legacy run
    between = src[i0 + 30:src.rfind('\n', 0, i1)].replace("getattr(args, 'legacy_match_files', False)", '')   # the guard of the second call names the option
    for word in ('_mf_sel.', 'match_files', 'params_common', 'set_field_mode', '_mf_resolve_run'):
        assert word not in between, word                                                    # nothing reads the selection in between
    assert '_xm_params0' not in src                                                          # the one helper, no second copy of the call
