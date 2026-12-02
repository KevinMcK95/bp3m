"""12-02: Gaia DR4 became BP3M's default release (bp3m/gaia_release.py).  The tests written before that date encode DR3 models,
files and numbers, so every test runs with BP3M_GAIA_RELEASE=dr3 unless it sets the release itself (the DR4 tests do;
BP3M_TEST_GAIA_RELEASE=dr4 runs the whole suite on DR4)."""
import os

import pytest


@pytest.fixture(autouse=True)
def _gaia_release_for_legacy_tests(monkeypatch):
    monkeypatch.setenv('BP3M_GAIA_RELEASE', os.environ.get('BP3M_TEST_GAIA_RELEASE', 'dr3'))
    yield
