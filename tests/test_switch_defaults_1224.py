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


def test_downstream_stage_must_match_the_alignment(capsys):
    new = {'bp3m_env': PV.env_record({})}                                   # alignment made with the new defaults
    assert PV.check_env(new, 'bp3m-v2', 'v1', {}) == []
    assert PV.check_env(new, 'bp3m-pop-fit', 'v1', {'BP3M_POP_ASTROM_IMGCOV': 'off'}) == []   # the pop-fit switch is the stage's own
    for env in ({'BP3M_ADMIT_RETRIAL': '0'}, {'BP3M_ASTROM_IMGCOV': 'off'}, {'BP3M_ADMIT_RETRIAL_IMGCOV': '0'}):
        with pytest.raises(SystemExit) as e:
            PV.check_env(new, 'bp3m-v2', 'v1', env)
        assert 'solver switch' in str(e.value)
    legacy = {k: PV.SWITCH_LEGACY[k] for k in PV.ALIGN_SWITCHES}
    legacy['BP3M_PARAM_SETTLE'] = 'off'      # 12-25: the stopping rule became a default too; an old alignment was made without it
    # an alignment recorded 11-28 .. 12-24 (no 'effective'), and one from before 11-28 (no 'bp3m_env' at all; audit review 37,
    # gap 1: every production v1 result): both ran with everything off -> v2 on the new defaults must stop
    old = {'bp3m_env': {'result_affecting': {}, 'managed': {}, 'stage': {}, 'other': {}, 'unknown': {}}}
    for cfg in (old, {}, {'pos_err_floor': 0.01}):
        with pytest.raises(SystemExit) as e:
            PV.check_env(cfg, 'bp3m-v2', 'v1', {})
        msg = str(e.value)
        assert 'BP3M_ADMIT_RETRIAL=0' in msg and 'BP3M_ASTROM_IMGCOV=off' in msg and 'BP3M_ADMIT_RETRIAL_IMGCOV=0' in msg
        assert PV.check_env(cfg, 'bp3m-v2', 'v1', legacy) == []
    # ... unless that old alignment had set a switch itself (then recorded under 'unknown')
    old1 = {'bp3m_env': {'result_affecting': {}, 'managed': {}, 'stage': {}, 'other': {}, 'unknown': {'BP3M_ADMIT_RETRIAL': '1'}}}
    assert PV.check_env(old1, 'bp3m-v2', 'v1', {'BP3M_ADMIT_RETRIAL': '1', 'BP3M_ADMIT_RETRIAL_IMGCOV': '0', 'BP3M_ASTROM_IMGCOV': 'off', 'BP3M_PARAM_SETTLE': 'off'}) == []
    with pytest.raises(SystemExit):
        PV.check_env(old1, 'bp3m-v2', 'v1', legacy)
    # bp3m-cte calls solver.fit (audit review 38): stopped like v2
    for cfg in (old, {}):
        with pytest.raises(SystemExit):
            PV.check_env(cfg, 'bp3m-cte', 'v1', {})
        assert PV.check_env(cfg, 'bp3m-cte', 'v1', legacy) == []
    assert PV.STAGES_RESOLVING_ALIGNMENT == ('bp3m-v2', 'bp3m-cte')
    # stages that never solve the alignment again are not stopped: they say so
    capsys.readouterr()
    for stage in ('bp3m-pop-fit', 'bp3m-pop-fit-rotation', 'bp3m-joint-cte', 'hst_catalog_crossmatch', 'bp3m-v2x'):   # exact names only
        for cfg in (old, {}):
            assert PV.check_env(cfg, stage, 'v1', {}) == []
        assert 'NOTE' in capsys.readouterr().out


def test_single_image_fits_are_pinned_to_the_old_values():
    env = {}
    assert PV.pin_indv_switches(env) == PV.INDV_SWITCHES == {k: PV.SWITCH_LEGACY[k] for k in PV.ALIGN_SWITCHES}
    assert all(env[k] == v for k, v in PV.INDV_SWITCHES.items())             # set in the environment: workers and record see it
    assert PV.env_record(env)['effective']['BP3M_ADMIT_RETRIAL'] == '0'
    with pytest.raises(SystemExit):
        PV.pin_indv_switches({'BP3M_ADMIT_RETRIAL': '1'})
    with pytest.raises(SystemExit):
        PV.pin_indv_switches({'BP3M_ASTROM_IMGCOV': 'noalign'})
    t = {'BP3M_INDV_SWITCH_TEST': '1'}
    assert PV.pin_indv_switches(t)['BP3M_ADMIT_RETRIAL'] == '1' and 'BP3M_ADMIT_RETRIAL' not in t


def test_recorded_switches_and_indv_mismatch():
    from bp3m.pipeline.run_alignment import _indv_settings_mismatch
    want = {'align_switches': dict(PV.INDV_SWITCHES)}
    assert PV.recorded_align_switches({}) == PV.INDV_SWITCHES and PV.recorded_align_switches(None) == PV.INDV_SWITCHES
    assert _indv_settings_mismatch({}, want) == ([], [])                                      # no record = old values
    assert _indv_settings_mismatch({'bp3m_env': PV.env_record(dict(PV.SWITCH_LEGACY))}, want) == ([], [])
    bad, unv = _indv_settings_mismatch({'bp3m_env': PV.env_record({})}, want)                 # a fit made on the new defaults
    assert len(bad) == 1 and 'BP3M_ADMIT_RETRIAL' in bad[0] and 'BP3M_ASTROM_IMGCOV' in bad[0] and unv == []
