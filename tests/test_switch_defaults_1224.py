"""12-24 (Kevin; audit items 1 and 2): BP3M_ADMIT_RETRIAL (+ its image term) and the noalign image term are the defaults.
One place holds them (bp3m.run_provenance); every run_config records the effective values; a stage that reuses an alignment
must run with the alignment's values."""
import pytest
from bp3m import run_provenance as PV
from bp3m import solver as S

NAMES = sorted(PV.SWITCH_DEFAULTS)


def _clear(mp):
    for k in NAMES:
        mp.delenv(k, raising=False)


def test_defaults_when_nothing_is_set(monkeypatch):
    _clear(monkeypatch)
    assert PV.effective_switches() == {'BP3M_ADMIT_RETRIAL': '1', 'BP3M_ADMIT_RETRIAL_IMGCOV': '1', 'BP3M_ASTROM_IMGCOV': 'noalign',
                                       'BP3M_GAIA_TEST_STAT': 'sum', 'BP3M_POP_ASTROM_IMGCOV': 'noalign'}
    assert S.admit_retrial_on() and S.admit_retrial_imgcov_on() and S.astrom_imgcov_mode() == 'noalign' and S.gaia_test_stat() == 'sum'
    from bp3m.pipeline import run_pop_fit as RP
    assert RP._pop_astrom_imgcov_mode() == 'noalign'


def test_explicit_values_win_and_legacy_restores(monkeypatch):
    _clear(monkeypatch)
    for k, v in PV.SWITCH_LEGACY.items():
        monkeypatch.setenv(k, v)
    assert PV.effective_switches() == PV.SWITCH_LEGACY
    assert not S.admit_retrial_on() and not S.admit_retrial_imgcov_on() and S.astrom_imgcov_mode() == 'off'
    _clear(monkeypatch); monkeypatch.setenv('BP3M_ADMIT_RETRIAL', '0')
    assert PV.switch('BP3M_ADMIT_RETRIAL_IMGCOV') == '0'            # the image term follows the retrial switch when unset
    monkeypatch.setenv('BP3M_ADMIT_RETRIAL_IMGCOV', '1')
    with pytest.raises(ValueError):
        PV.effective_switches()
    _clear(monkeypatch); monkeypatch.setenv('BP3M_ADMIT_RETRIAL', '0'); monkeypatch.setenv('BP3M_GAIA_TEST_STAT', 'sub')
    with pytest.raises(ValueError):
        PV.effective_switches()
    _clear(monkeypatch); monkeypatch.setenv('BP3M_ASTROM_IMGCOV', 'yes')
    with pytest.raises(ValueError):
        S.astrom_imgcov_mode()


def test_record_holds_effective_values_and_switches_are_not_unknown(capsys):
    out = PV.env_record({'BP3M_ADMIT_RETRIAL': '0', 'BP3M_MEMOPT': '1'})
    assert out['effective']['BP3M_ADMIT_RETRIAL'] == '0' and out['effective']['BP3M_ADMIT_RETRIAL_IMGCOV'] == '0'
    assert out['effective']['BP3M_ASTROM_IMGCOV'] == 'noalign' and out['unknown'] == {}
    assert 'WARNING' not in capsys.readouterr().out
    assert PV.env_record({})['effective'] == PV.effective_switches({})


def test_downstream_stage_must_match_the_alignment():
    new = {'bp3m_env': PV.env_record({})}                                   # alignment made with the new defaults
    assert PV.check_env(new, 'v2', 'v1', {}) == []
    assert PV.check_env(new, 'pop', 'v1', {'BP3M_POP_ASTROM_IMGCOV': 'off'}) == []     # the pop-fit switch is the stage's own
    for env in ({'BP3M_ADMIT_RETRIAL': '0'}, {'BP3M_ASTROM_IMGCOV': 'off'}, {'BP3M_ADMIT_RETRIAL_IMGCOV': '0'}):
        with pytest.raises(SystemExit) as e:
            PV.check_env(new, 'v2', 'v1', env)
        assert 'solver switch' in str(e.value)
    # an alignment recorded before 12-24 (no 'effective'): it ran with everything off
    old = {'bp3m_env': {'result_affecting': {}, 'managed': {}, 'stage': {}, 'other': {}, 'unknown': {}}}
    with pytest.raises(SystemExit) as e:
        PV.check_env(old, 'v2', 'v1', {})
    msg = str(e.value)
    assert 'BP3M_ADMIT_RETRIAL=0' in msg and 'BP3M_ASTROM_IMGCOV=off' in msg and 'BP3M_ADMIT_RETRIAL_IMGCOV=0' in msg
    legacy = {k: PV.SWITCH_LEGACY[k] for k in PV.ALIGN_SWITCHES}
    assert PV.check_env(old, 'v2', 'v1', legacy) == []
    # ... unless that old alignment had set a switch itself (then recorded under 'unknown')
    old1 = {'bp3m_env': {'result_affecting': {}, 'managed': {}, 'stage': {}, 'other': {}, 'unknown': {'BP3M_ADMIT_RETRIAL': '1'}}}
    assert PV.check_env(old1, 'v2', 'v1', {'BP3M_ADMIT_RETRIAL': '1', 'BP3M_ADMIT_RETRIAL_IMGCOV': '0', 'BP3M_ASTROM_IMGCOV': 'off'}) == []
    with pytest.raises(SystemExit):
        PV.check_env(old1, 'v2', 'v1', legacy)
