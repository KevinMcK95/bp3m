"""12-25 (audit review 59, section 4 point 5): the switches of the matching step and of the stopping rule are classified,
their value IN EFFECT is recorded also when unset, and a stage that solves the alignment again must run with the same."""
import pytest
from bp3m import run_provenance as PV

NAMES = ('BP3M_MATCH_TRUST', 'BP3M_ABS_BRIGHTNESS_GATE', 'BP3M_ABS_BRIGHTNESS_REF', 'BP3M_XMATCH_DRIFT', 'BP3M_XMATCH_PEAK_SEED', 'BP3M_XMATCH_LOCAL_FILL', 'BP3M_XMATCH_HST_ERR_MAX', 'BP3M_XMATCH_TIGHT_GATE', 'BP3M_XMATCH_NEXT_TIER', 'BP3M_PARAM_SETTLE',
         'BP3M_MIN_PHASE_B')


def test_defaults_are_recorded_when_unset(capsys):
    out = PV.env_record({})
    assert out['effective_other'] == {'BP3M_MATCH_TRUST': 'record', 'BP3M_ABS_BRIGHTNESS_GATE': 'on', 'BP3M_ABS_BRIGHTNESS_REF': 'default',
                                      'BP3M_XMATCH_DRIFT': '0', 'BP3M_XMATCH_PEAK_SEED': 'off', 'BP3M_XMATCH_LOCAL_FILL': 'off', 'BP3M_XMATCH_HST_ERR_MAX': 'off', 'BP3M_XMATCH_TIGHT_GATE': 'off', 'BP3M_XMATCH_NEXT_TIER': 'off', 'BP3M_PARAM_SETTLE': '0.05', 'BP3M_MIN_PHASE_B': '1'}      # 0.05: the default since 12-25 (was 'off'); gate 'on': the default since 12-25 (was 'record')
    assert set(out['effective_other']) == set(NAMES) == set(PV.OTHER_EFFECTIVE)


def test_set_values_are_classified_not_unknown(capsys):
    env = {'BP3M_ABS_BRIGHTNESS_GATE': 'on', 'BP3M_XMATCH_DRIFT': '1', 'BP3M_PARAM_SETTLE': '0.05', 'BP3M_MIN_PHASE_B': '10',
           'BP3M_ABS_BRIGHTNESS_REF': '/x/ref.csv', 'BP3M_MATCH_TRUST': 'record'}
    out = PV.env_record(env)
    assert out['unknown'] == {} and 'WARNING' not in capsys.readouterr().out
    assert out['match_and_stop'] == env
    assert out['effective_other'] == {'BP3M_MATCH_TRUST': 'record', 'BP3M_ABS_BRIGHTNESS_GATE': 'on', 'BP3M_ABS_BRIGHTNESS_REF': '/x/ref.csv',
                                      'BP3M_XMATCH_DRIFT': '1', 'BP3M_XMATCH_PEAK_SEED': 'off', 'BP3M_XMATCH_LOCAL_FILL': 'off', 'BP3M_XMATCH_HST_ERR_MAX': 'off', 'BP3M_XMATCH_TIGHT_GATE': 'off', 'BP3M_XMATCH_NEXT_TIER': 'off', 'BP3M_PARAM_SETTLE': '0.05', 'BP3M_MIN_PHASE_B': '10'}
    assert PV.env_record({'BP3M_PARAM_SETTLE': '0.050'})['effective_other']['BP3M_PARAM_SETTLE'] == '0.05'     # by value, not by spelling
    with pytest.raises(ValueError):
        PV.env_record({'BP3M_ABS_BRIGHTNESS_GATE': 'maybe'})
    with pytest.raises(ValueError):
        PV.env_record({'BP3M_PARAM_SETTLE': 'x'})


def test_a_stage_that_solves_again_must_match(capsys):
    v1 = {'bp3m_env': PV.env_record({'BP3M_PARAM_SETTLE': '0.05'})}
    assert PV.check_env(v1, 'bp3m-v2', 'v1', {'BP3M_PARAM_SETTLE': '0.05'}) == []
    with pytest.raises(SystemExit) as e:
        PV.check_env(v1, 'bp3m-v2', 'v1', {'BP3M_PARAM_SETTLE': 'off'})             # v2 without the rule on a v1 made with it
    assert PV.check_env(v1, 'bp3m-v2', 'v1', {}) == []                       # 12-25: nothing set = 0.05 = the v1's value
    assert 'BP3M_PARAM_SETTLE' in str(e.value)
    plain = {'bp3m_env': PV.env_record({'BP3M_PARAM_SETTLE': 'off'})}                     # a v1 made without the rule (12-25: said explicitly)
    for env in ({'BP3M_PARAM_SETTLE': '0.05'}, {'BP3M_PARAM_SETTLE': 'off', 'BP3M_MIN_PHASE_B': '10'}):
        with pytest.raises(SystemExit):
            PV.check_env(plain, 'bp3m-v2', 'v1', env)
    assert PV.check_env(plain, 'bp3m-v2', 'v1', {'BP3M_MATCH_TRUST': 'record', 'BP3M_ABS_BRIGHTNESS_GATE': 'record', 'BP3M_PARAM_SETTLE': 'off'}) == []   # explicit default = default
    capsys.readouterr()
    assert PV.check_env(plain, 'bp3m-pop-fit', 'v1', {'BP3M_PARAM_SETTLE': '0.05'}) == []     # a stage that does not solve again: said, not refused
    assert 'BP3M_PARAM_SETTLE' in capsys.readouterr().out


def test_a_record_made_before_this_change_counts_as_the_old_values(capsys):
    old = PV.env_record({}); del old['effective_other']; old.pop('match_and_stop', None)
    assert PV.check_env({'bp3m_env': old}, 'bp3m-v2', 'v1', {'BP3M_PARAM_SETTLE': 'off'}) == []
    for env in ({'BP3M_PARAM_SETTLE': '0.05'}, {}):                          # 12-25: nothing set = 0.05 (was: nothing set runs)
        with pytest.raises(SystemExit):
            PV.check_env({'bp3m_env': old}, 'bp3m-v2', 'v1', env)
    older = dict(old); older['unknown'] = {'BP3M_PARAM_SETTLE': '0.05'}        # a run of 12-24 that had set it: recorded under 'unknown' then
    assert PV.check_env({'bp3m_env': older}, 'bp3m-v2', 'v1', {'BP3M_PARAM_SETTLE': '0.05'}) == []


# ---- audit review 60, section 3 ----
def test_off_is_a_value_one_can_set():
    from bp3m import solver as S
    for name, f in (('BP3M_PARAM_SETTLE', S.param_settle_tol),):
        assert f({name: 'off'}) is None and f({name: ' OFF '}) is None and f({}) == 0.05      # 12-25: unset = the default 0.05
        assert PV.effective_other({name: 'off'})[name] == 'off' and PV.effective_other({})[name] == '0.05'
    assert PV.OTHER_LEGACY['BP3M_PARAM_SETTLE'] == 'off' and 'BP3M_ALPHA_SETTLE' not in PV.OTHER_EFFECTIVE
    with pytest.raises(ValueError, match='removed'):
        PV.env_record({'BP3M_ALPHA_SETTLE': '0.02'})


def test_v2_on_an_old_v1_when_the_rule_is_in_effect(capsys):
    """Today the rule is in effect only when set; once it is a default the same holds for an unset environment.  An old
    v1 (made without the rule) must be refused WITH the value to set, and must run with that value."""
    old = PV.env_record({}); del old['effective_other']; old.pop('match_and_stop', None)
    for env in ({'BP3M_PARAM_SETTLE': '0.05'}, {}):                          # 12-25: {} is the default 0.05 now
        with pytest.raises(SystemExit) as e:
            PV.check_env({'bp3m_env': old}, 'bp3m-v2', 'v1', env)
        assert 'BP3M_PARAM_SETTLE=off' in str(e.value)
    assert PV.check_env({'bp3m_env': old}, 'bp3m-v2', 'v1', {'BP3M_PARAM_SETTLE': 'off'}) == []
    new = {'bp3m_env': PV.env_record({'BP3M_PARAM_SETTLE': '0.05', 'BP3M_MIN_PHASE_B': '3'})}
    with pytest.raises(SystemExit) as e:
        PV.check_env(new, 'bp3m-v2', 'v1', {'BP3M_PARAM_SETTLE': 'off'})
    assert 'BP3M_PARAM_SETTLE=0.05' in str(e.value) and 'BP3M_MIN_PHASE_B=3' in str(e.value)
    rec15 = PV.env_record({}); rec15['effective_other'] = dict(rec15['effective_other'], BP3M_PARAM_SETTLE='unset', BP3M_ALPHA_SETTLE='unset')
    assert PV.check_env({'bp3m_env': rec15}, 'bp3m-v2', 'v1', {'BP3M_PARAM_SETTLE': 'off'}) == []      # a record of 15e7cd7 said 'unset' for 'off'


def test_matching_switches_do_not_stop_a_stage_that_does_not_match(capsys):
    plain = {'bp3m_env': PV.env_record({})}
    assert PV.STAGES_MATCHING_HST == ()                                       # no later stage matches HST images to Gaia itself
    for env in ({'BP3M_ABS_BRIGHTNESS_GATE': 'record'}, {'BP3M_XMATCH_DRIFT': '1'}, {'BP3M_ABS_BRIGHTNESS_REF': '/x.csv'}):
        capsys.readouterr()
        assert PV.check_env(plain, 'bp3m-v2', 'v1', env) == []
        assert list(env)[0] in capsys.readouterr().out                        # said, not refused
    with pytest.raises(SystemExit) as e:
        PV.check_env({'bp3m_env': PV.env_record({'BP3M_ABS_BRIGHTNESS_REF': '/x.csv'})}, 'bp3m-v2', 'v1', {'BP3M_MIN_PHASE_B': '4'})
    assert 'BP3M_MIN_PHASE_B=1' in str(e.value) and 'BRIGHTNESS_REF' not in str(e.value).split('must run')[1]


def test_status_files_carry_the_effective_values():
    from bp3m.pipeline import cross_match as CM
    assert CM._code_and_env()['bp3m_effective_other'] == PV.effective_other()
