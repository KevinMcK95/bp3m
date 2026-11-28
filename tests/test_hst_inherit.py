"""11-28: every consumer of an alignment inherits the alignment's HST noise model, prior model and sibling prior from its
run_config.json (bp3m.hst_prior.inherit_settings): recorded -> inherited; an explicit CLI / environment value that differs
-> hard error; a run_config without the keys (pre-11-28) -> the stage's old behaviour + a WARNING.

Paths: bp3m-v2 (run_iterate_v2), bp3m-pop-fit (run_pop_fit, all phases in its process), bp3m-pop-fit-rotation, the
standalone CTE alignments (run_alignment_cte), the v2 cross-match projection (hst_catalog_crossmatch) and the joint v1
warm start from indv fits (hst_prior.check_recorded, run_alignment --use_indv_outputs)."""
import contextlib
import io
import json
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bp3m import hst_noise as HN                                   # noqa: E402
from bp3m import hst_prior as HP                                   # noqa: E402
from bp3m.pipeline import run_iterate_v2 as RIV                    # noqa: E402
from bp3m.pipeline import run_pop_fit as RPF                       # noqa: E402
from bp3m.pipeline import run_pop_fit_rotation as RPR              # noqa: E402
from bp3m.pipeline import run_alignment_cte as RAC                 # noqa: E402
from bp3m.pipeline import hst_catalog_crossmatch as HCX            # noqa: E402

D = '/home/jupyter-kmckinnon/data_bootes/hst_dist_corr/ml/v13a/v13cA'
NOISE = f'{D}/noise_starH_r1.json'
PRIOR = f'{D}/priorC/calib_priors/bp3m_prior_calib_v13c_r2.json'          # with sibling widths
PRIOR_OLD = f'{D}/priorC/bp3m_prior_widths_v13c_8p.json'                  # widths only (another file)
PCM = f'{D}/models_v13a_pinned_dmclamp:v13a#gauge=affine8k,gauge_ref=prior:{D}/priorC/rows8f_prior_model_v13c_g8.json'
REC = {'hst_noise_model': NOISE, 'hst_prior_model': PRIOR, 'hst_sibling_prior': True, 'pos_corr_model': PCM}
REC_OFF = {'hst_noise_model': None, 'hst_prior_model': None, 'hst_sibling_prior': False}


def _clean():
    HN.set_model(None); HP.set_model(None); HP.set_sibling(False)


def _run(fn):
    """(result or the SystemExit, stdout)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            out = fn()
        except SystemExit as e:
            out = e
    return out, buf.getvalue()


def _state():
    return HP.current_settings()


def _want(rec):
    return {'hst_noise_model': os.path.realpath(rec['hst_noise_model']) if rec['hst_noise_model'] else None,
            'hst_prior_model': os.path.realpath(rec['hst_prior_model']) if rec['hst_prior_model'] else None,
            'hst_sibling_prior': bool(rec['hst_sibling_prior'])}


def _env_set():
    """A process state that a pre-11-28 'keep' path must leave alone / a 'clear' path must clear."""
    HN.set_model(NOISE); HP.set_model(PRIOR); HP.set_sibling(True)


def _check_common(call, legacy_clears):
    """call(cfg) runs the path's inheritance.  Checks inherit (on and off), env mismatch -> SystemExit, old config."""
    try:
        for rec in (REC, dict(REC_OFF, pos_corr_model=PCM)):
            _clean()
            out, log = _run(lambda: call(rec))
            assert not isinstance(out, SystemExit), out
            assert _state() == _want(rec), (_state(), rec)                    # inherited exactly
            assert 'HST settings from the' in log
        # explicit environment value that differs from the recorded one -> hard error, never an override
        for k, setter, val in (('hst_noise_model', HN.set_model, NOISE), ('hst_prior_model', HP.set_model, PRIOR_OLD),
                               ('hst_sibling_prior', HP.set_sibling, True)):
            _clean(); setter(val)
            rec = dict(REC_OFF, pos_corr_model=PCM)
            out, _ = _run(lambda: call(rec))
            assert isinstance(out, SystemExit) and k in str(out), (k, out)
        _clean(); HP.set_model(PRIOR_OLD)
        out, _ = _run(lambda: call(REC))
        assert isinstance(out, SystemExit) and 'hst_prior_model' in str(out)
        # an equal environment value is fine (the in-process chain bp3m-v2 -> cross-match sees its own setting)
        _clean(); _env_set()
        out, _ = _run(lambda: call(REC))
        assert not isinstance(out, SystemExit) and _state() == _want(REC)
        # pre-11-28 run_config: old behaviour + WARNING
        _clean(); _env_set()
        out, log = _run(lambda: call({'pos_corr_model': PCM}))
        assert not isinstance(out, SystemExit), out
        assert 'WARNING' in log and 'could NOT be verified' in log
        if legacy_clears:
            assert _state() == _want(REC_OFF), _state()
        else:
            assert _state() == _want(REC), _state()
    finally:
        _clean()


def test_v2_inherits_and_refuses_mismatch():
    _check_common(lambda c: RIV.inherit_hst_settings(c, None), legacy_clears=True)
    try:
        _clean()                                       # an explicit --hst_noise_model that differs from v1's is a hard error
        out, _ = _run(lambda: RIV.inherit_hst_settings(REC, 'none'))
        assert isinstance(out, SystemExit) and 'CLI' in str(out)
        _clean()
        out, _ = _run(lambda: RIV.inherit_hst_settings(REC, NOISE))      # equal: fine
        assert not isinstance(out, SystemExit) and _state() == _want(REC)
        _clean()                                       # pre-11-28 v1: --hst_noise_model still applies (old behaviour)
        out, log = _run(lambda: RIV.inherit_hst_settings({}, NOISE))
        assert _state() == dict(_want(REC_OFF), hst_noise_model=os.path.realpath(NOISE)) and 'WARNING' in log
    finally:
        _clean()


def test_pop_fit_inherits_and_refuses_mismatch():
    _check_common(lambda c: RPF.inherit_hst_settings(c, c.get('pos_corr_model')), legacy_clears=True)
    try:                                               # the prior widths need the correction model they were measured for
        _clean()
        try:
            _run(lambda: RPF.inherit_hst_settings(REC, None)); raise AssertionError('no pos_corr_model must fail')
        except ValueError:
            pass
    finally:
        _clean()


def test_rotation_inherits_and_old_config_untouched():
    # 11-28 (audit F7, fix 7): the rotation path's legacy setting now MATCHES the pop fit's (a pre-11-28 run_config ->
    # noise model, prior model and sibling prior all off + WARNING), so legacy_clears=True like test_pop_fit_*.  It was
    # False (process state kept) when the rotation path had its own legacy rule.
    _check_common(lambda c: RPR.inherit_hst_settings(c, c.get('pos_corr_model')), legacy_clears=True)


def test_cte_standalone_inherits_from_warm_start_run_config():
    with tempfile.TemporaryDirectory() as tmp:
        def call(cfg):
            with open(os.path.join(tmp, 'run_config.json'), 'w') as f:
                json.dump(cfg, f)
            return RAC.inherit_hst_settings(tmp)
        _check_common(call, legacy_clears=False)
        try:                                           # no run_config at all: state kept + warning
            os.remove(os.path.join(tmp, 'run_config.json'))
            _clean(); _env_set()
            out, log = _run(lambda: RAC.inherit_hst_settings(tmp))
            assert _state() == _want(REC) and 'WARNING' in log
        finally:
            _clean()


def test_crossmatch_inherits_and_applies_noise_model():
    _check_common(lambda c: HCX.inherit_hst_settings(c, 'BP3M_results'), legacy_clears=False)
    try:
        _clean(); HN.set_model(NOISE)
        meta = dict(instrument='ACS', detector='WFC', filter='F814W')
        rng = np.random.default_rng(1); n = 50
        mag = rng.uniform(-14, -9, n); cxx = rng.uniform(1e-4, 4e-4, n); cyy = rng.uniform(1e-4, 4e-4, n); cxy = 0.1 * cxx
        idx = np.sort(rng.choice(n, 30, replace=False))
        ox, oy, oxy = HCX.noise_covariances(meta, mag, cxx, cyy, cxy, idx, 0.01)
        ex, ey, exy = HN.covariance(meta, mag[idx], cxx[idx], cyy[idx], cxy[idx], 0.01)
        assert np.allclose(ox[idx], ex) and np.allclose(oy[idx], ey) and np.allclose(oxy[idx], exy)
        rest = np.setdiff1d(np.arange(n), idx)
        assert np.array_equal(ox[rest], cxx[rest]) and np.array_equal(oy[rest], cyy[rest])   # untouched rows
        assert not np.allclose(ex, cxx[idx] + 0.01 ** 2)                                     # the model, not the floor
    finally:
        _clean()


def test_indv_warm_start_check_recorded():
    try:
        _clean(); HN.set_model(NOISE); HP.set_model(PRIOR); HP.set_sibling(True)
        assert HP.check_recorded(REC, 'v1', 'indv') == []                                  # same settings
        for k, v in (('hst_noise_model', None), ('hst_prior_model', PRIOR_OLD), ('hst_sibling_prior', False)):
            out, _ = _run(lambda: HP.check_recorded(dict(REC, **{k: v}), 'v1', 'indv'))
            assert isinstance(out, SystemExit) and k in str(out), k
        assert HP.check_recorded({}, 'v1', 'indv') == list(HP.HST_KEYS)                     # pre-11-28: unverifiable
    finally:
        _clean()


def test_recorded_settings_round_trip():
    """What _save_results records (current_settings) is what a consumer inherits back."""
    try:
        _clean()
        out, _ = _run(lambda: RPF.inherit_hst_settings(REC, PCM))
        rec2 = dict(HP.current_settings(), pos_corr_model=PCM)
        _clean()
        _run(lambda: RPR.inherit_hst_settings(rec2, PCM))
        assert HP.current_settings() == _want(REC)
    finally:
        _clean()
