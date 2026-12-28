"""Field modes switched off (--no_gaia_field_modes) are recorded as the WORD 'none', not as an empty value.  cover_catalogue and its caller
tested for an empty value and opened a file named 'none' (hand trial 5 of T2-GE, 12-27; fault of 8b07ca6)."""
import inspect
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from bp3m import gaia_d4k, gaia_model


@pytest.fixture
def model_without_modes(monkeypatch):
    class M:                                   # what cover_catalogue asks of the model of a d4k run without field modes
        is_d4k, modes = True, 'none'
    monkeypatch.setattr(gaia_model, 'current', lambda: M)
    monkeypatch.setattr(gaia_d4k, 'ensure_modes_cover', lambda *a, **k: pytest.fail('a mode file was asked for'))


def test_the_off_value_is_the_word_none():
    assert {f.name: f.default for f in gaia_model.GaiaModel.__dataclass_fields__.values()}['modes'] == 'none'


@pytest.mark.parametrize('pending', [None, np.array([5], np.int64)])
def test_no_modes_nothing_to_cover(monkeypatch, model_without_modes, pending):
    monkeypatch.setattr(gaia_d4k, '_PENDING_COVER_IDS', pending)
    cat = pd.DataFrame({'Gaia_id': np.array([1, 2], np.int64), 'pmra': [0.1, np.nan]})
    assert gaia_d4k.cover_catalogue(cat, []) is None


def test_the_caller_uses_the_same_rule():
    from bp3m.pipeline import run_alignment
    src = inspect.getsource(run_alignment.run_alignment)
    assert "getattr(_gm_cov(), 'modes', None)" not in src
    assert '_d4k_cov.modes_on(_gm_cov())' in src
