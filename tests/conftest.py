"""12-02: Gaia DR4 became BP3M's default release (bp3m/gaia_release.py).  The tests written before that date encode DR3 models,
files and numbers, so every test runs with BP3M_GAIA_RELEASE=dr3 unless it sets the release itself (the DR4 tests do;
BP3M_TEST_GAIA_RELEASE=dr4 runs the whole suite on DR4)."""
import os
import sys

import pytest

# 12-27: test files that import helpers of another test file can run alone (they relied on a path line of whichever file came first)
if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(autouse=True)
def _gaia_release_for_legacy_tests(monkeypatch):
    monkeypatch.setenv('BP3M_GAIA_RELEASE', os.environ.get('BP3M_TEST_GAIA_RELEASE', 'dr3'))
    yield


@pytest.fixture(autouse=True)
def _solver_switches_for_legacy_tests(monkeypatch):
    """12-24 (Kevin): BP3M_ADMIT_RETRIAL, BP3M_ASTROM_IMGCOV and BP3M_POP_ASTROM_IMGCOV became default-on
    (bp3m.run_provenance.SWITCH_DEFAULTS).  The tests written before encode the fit as it was, so every test starts with the
    previous values (SWITCH_LEGACY) set explicitly; a test of the new behaviour sets or deletes the variables itself
    (tests/test_switch_defaults_1224.py tests the defaults).  BP3M_TEST_SWITCH_DEFAULTS=1 runs the whole suite on the new
    defaults instead."""
    if os.environ.get('BP3M_TEST_SWITCH_DEFAULTS', '') != '1':
        from bp3m.run_provenance import SWITCH_LEGACY
        for k, v in SWITCH_LEGACY.items():
            monkeypatch.setenv(k, v)
        monkeypatch.setenv('BP3M_PARAM_SETTLE', 'off')      # 12-25: the stopping rule became the default; the older tests encode the fit without it
    yield
