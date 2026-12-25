"""12-25 (audit review 59, section 4 point 5): the switches of the matching step and of the stopping rule are classified,
their value IN EFFECT is recorded also when unset, and a stage that solves the alignment again must run with the same."""
import pytest
from bp3m import run_provenance as PV

NAMES = ('BP3M_MATCH_TRUST', 'BP3M_ABS_BRIGHTNESS_GATE', 'BP3M_ABS_BRIGHTNESS_REF', 'BP3M_XMATCH_DRIFT', 'BP3M_PARAM_SETTLE',
         'BP3M_MIN_PHASE_B', 'BP3M_ALPHA_SETTLE')


def test_defaults_are_recorded_when_unset(capsys):
    out = PV.env_record({})
    assert out['effective_other'] == {'BP3M_MATCH_TRUST': 'record', 'BP3M_ABS_BRIGHTNESS_GATE': 'record', 'BP3M_ABS_BRIGHTNESS_REF': 'default',
                                      'BP3M_XMATCH_DRIFT': '0', 'BP3M_PARAM_SETTLE': 'unset', 'BP3M_MIN_PHASE_B': '1', 'BP3M_ALPHA_SETTLE': 'unset'}
    assert set(out['effective_other']) == set(NAMES) == set(PV.OTHER_EFFECTIVE)


def test_set_values_are_classified_not_unknown(capsys):
    env = {'BP3M_ABS_BRIGHTNESS_GATE': 'on', 'BP3M_XMATCH_DRIFT': '1', 'BP3M_PARAM_SETTLE': '0.05', 'BP3M_MIN_PHASE_B': '10',
           'BP3M_ALPHA_SETTLE': '0.02', 'BP3M_ABS_BRIGHTNESS_REF': '/x/ref.csv', 'BP3M_MATCH_TRUST': 'record'}
    out = PV.env_record(env)
    assert out['unknown'] == {} and 'WARNING' not in capsys.readouterr().out
    assert out['match_and_stop'] == env
    assert out['effective_other'] == {'BP3M_MATCH_TRUST': 'record', 'BP3M_ABS_BRIGHTNESS_GATE': 'on', 'BP3M_ABS_BRIGHTNESS_REF': '/x/ref.csv',
                                      'BP3M_XMATCH_DRIFT': '1', 'BP3M_PARAM_SETTLE': '0.05', 'BP3M_MIN_PHASE_B': '10', 'BP3M_ALPHA_SETTLE': '0.02'}
    assert PV.env_record({'BP3M_PARAM_SETTLE': '0.050'})['effective_other']['BP3M_PARAM_SETTLE'] == '0.05'     # by value, not by spelling
    with pytest.raises(ValueError):
        PV.env_record({'BP3M_ABS_BRIGHTNESS_GATE': 'maybe'})
    with pytest.raises(ValueError):
        PV.env_record({'BP3M_PARAM_SETTLE': 'x'})


def test_a_stage_that_solves_again_must_match(capsys):
    v1 = {'bp3m_env': PV.env_record({'BP3M_PARAM_SETTLE': '0.05'})}
    assert PV.check_env(v1, 'bp3m-v2', 'v1', {'BP3M_PARAM_SETTLE': '0.05'}) == []
    with pytest.raises(SystemExit) as e:
        PV.check_env(v1, 'bp3m-v2', 'v1', {})                                # v2 without the rule on a v1 made with it
    assert 'BP3M_PARAM_SETTLE' in str(e.value)
    plain = {'bp3m_env': PV.env_record({})}
    for env in ({'BP3M_PARAM_SETTLE': '0.05'}, {'BP3M_MIN_PHASE_B': '10'}, {'BP3M_ABS_BRIGHTNESS_GATE': 'on'}, {'BP3M_XMATCH_DRIFT': '1'}):
        with pytest.raises(SystemExit):
            PV.check_env(plain, 'bp3m-v2', 'v1', env)
    assert PV.check_env(plain, 'bp3m-v2', 'v1', {'BP3M_MATCH_TRUST': 'record', 'BP3M_ABS_BRIGHTNESS_GATE': 'record'}) == []   # explicit default = default
    capsys.readouterr()
    assert PV.check_env(plain, 'bp3m-pop-fit', 'v1', {'BP3M_PARAM_SETTLE': '0.05'}) == []     # a stage that does not solve again: said, not refused
    assert 'BP3M_PARAM_SETTLE' in capsys.readouterr().out


def test_a_record_made_before_this_change_counts_as_the_old_values(capsys):
    old = PV.env_record({}); del old['effective_other']; old.pop('match_and_stop', None)
    assert PV.check_env({'bp3m_env': old}, 'bp3m-v2', 'v1', {}) == []
    with pytest.raises(SystemExit):
        PV.check_env({'bp3m_env': old}, 'bp3m-v2', 'v1', {'BP3M_PARAM_SETTLE': '0.05'})
    older = dict(old); older['unknown'] = {'BP3M_PARAM_SETTLE': '0.05'}        # a run of 12-24 that had set it: recorded under 'unknown' then
    assert PV.check_env({'bp3m_env': older}, 'bp3m-v2', 'v1', {'BP3M_PARAM_SETTLE': '0.05'}) == []
