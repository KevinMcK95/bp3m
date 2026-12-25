"""Kevin 12-25 (relayed in audit note 72): BP3M_PARAM_SETTLE=0.05 is the default for the joint alignment (v1) and v2.
Single-image fits keep 'off' (pinned like the 12-24 alignment switches: they feed the GDC labels and were not part of the
marks).  'off' stays the explicit value for no rule; a v1 made before the switch counts as 'off'."""
import pytest


def test_unset_means_the_default_and_off_means_no_rule():
    from bp3m import solver as S
    assert S.PARAM_SETTLE_DEFAULT == 0.05
    assert S.param_settle_tol({}) == 0.05
    assert S.param_settle_tol({'BP3M_PARAM_SETTLE': ''}) == 0.05          # an empty value is not a value
    assert S.param_settle_tol({'BP3M_PARAM_SETTLE': 'off'}) is None
    assert S.param_settle_tol({'BP3M_PARAM_SETTLE': 'OFF '}) is None
    assert S.param_settle_tol({'BP3M_PARAM_SETTLE': '0.1'}) == 0.1
    for bad in ('0', '-1', '10', 'yes'):
        with pytest.raises(ValueError):
            S.param_settle_tol({'BP3M_PARAM_SETTLE': bad})


def test_the_record_holds_the_value_in_effect_with_nothing_set():
    from bp3m import run_provenance as P
    assert P.effective_other({})['BP3M_PARAM_SETTLE'] == '0.05'
    assert P.effective_other({'BP3M_PARAM_SETTLE': 'off'})['BP3M_PARAM_SETTLE'] == 'off'
    assert P.OTHER_LEGACY['BP3M_PARAM_SETTLE'] == 'off'                   # a record from before the switch
    assert P.recorded_other({})['BP3M_PARAM_SETTLE'] == 'off'


def test_v2_on_an_old_v1_with_nothing_set_is_refused_with_advice(capsys):
    """V3 at unit level: the old v1 has no record (= 'off'); the stage runs with nothing set (= 0.05)."""
    from bp3m import run_provenance as P
    OLD = {'bp3m_env': P.env_record({'BP3M_PARAM_SETTLE': 'off'})}; del OLD['bp3m_env']['effective_other']      # a record from before 12-25
    with pytest.raises(SystemExit) as e:
        P.check_env(OLD, 'bp3m-v2', 'BP3M_results_old', environ={})
    msg = str(e.value) + capsys.readouterr().out
    assert 'BP3M_PARAM_SETTLE' in msg and "set BP3M_PARAM_SETTLE=off" in msg
    P.check_env(OLD, 'bp3m-v2', 'BP3M_results_old', environ={'BP3M_PARAM_SETTLE': 'off'})      # with 'off' it runs


def test_single_image_fits_are_pinned_to_off():
    from bp3m import run_provenance as P
    env = {}
    P.pin_indv_switches(env)
    assert env['BP3M_PARAM_SETTLE'] == 'off' and P.INDV_OTHER == {'BP3M_PARAM_SETTLE': 'off'}
    with pytest.raises(SystemExit):
        P.pin_indv_switches({'BP3M_PARAM_SETTLE': '0.05'})                # an explicit other value: stopped
    env = {'BP3M_PARAM_SETTLE': '0.05', 'BP3M_INDV_SWITCH_TEST': '1'}
    P.pin_indv_switches(env)
    assert env['BP3M_PARAM_SETTLE'] == '0.05'                              # a declared test run may


def test_the_suite_itself_runs_the_old_tests_without_the_rule():
    """tests/conftest.py sets the values from before the switch for every test (BP3M_TEST_SWITCH_DEFAULTS=1 lifts it)."""
    import os
    from bp3m import solver as S
    if os.environ.get('BP3M_TEST_SWITCH_DEFAULTS', '') != '1':
        assert os.environ.get('BP3M_PARAM_SETTLE') == 'off' and S.param_settle_tol() is None
