"""Kevin 12-25 (his own word, evening): BP3M_ABS_BRIGHTNESS_GATE = 'on' is the default.  'record' stays available by
name; records made before the change are still read as 'record' (they were run that way); other values are refused."""
import pytest

from bp3m import abs_brightness as AB
from bp3m import run_provenance as RP


def test_default_is_on():
    assert AB.gate_mode({}) == 'on' and AB.gate_mode({AB.GATE_ENV: ''}) == 'on' and AB.gate_mode({AB.GATE_ENV: '  '}) == 'on'
    assert RP.OTHER_EFFECTIVE['BP3M_ABS_BRIGHTNESS_GATE']({}) == 'on'


def test_record_and_on_by_name_and_others_refused():
    assert AB.gate_mode({AB.GATE_ENV: 'record'}) == 'record' and AB.gate_mode({AB.GATE_ENV: 'ON'}) == 'on'
    with pytest.raises(ValueError):
        AB.gate_mode({AB.GATE_ENV: 'off'})


def test_old_records_are_still_read_as_record():
    assert RP.OTHER_LEGACY['BP3M_ABS_BRIGHTNESS_GATE'] == 'record'


def test_a_reject_verdict_is_enforced_by_default(monkeypatch):
    monkeypatch.delenv(AB.GATE_ENV, raising=False)
    assert AB.enforced({'verdict': 'reject', 'gate': AB.gate_mode()}) is True
    assert AB.enforced({'verdict': 'pass', 'gate': AB.gate_mode()}) is False
