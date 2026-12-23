"""12-23 (audit section 2, Kevin 12-22): the HST error floor default is 0.01 px, in one place; v2 never guesses its v1's floor."""
import inspect, re
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent


def test_one_constant_is_the_default():
    from bp3m import hst_noise as HN
    assert HN.DEFAULT_FLOOR_PX == 0.01
    assert HN.LEGACY_FLOOR_PX == 0.05          # floor of keys a noise model does not cover: unchanged (separate decision)


def test_alignment_entry_points_default_to_it():
    from bp3m import hst_noise as HN
    from bp3m.pipeline import run_alignment as RA, run_alignment_v2 as RV
    n = 0
    for mod in (RA, RV):
        for name, fn in inspect.getmembers(mod, inspect.isfunction):
            if fn.__module__ != mod.__name__:
                continue
            p = inspect.signature(fn).parameters.get('pos_err_floor')
            if p is not None and p.default is not inspect.Parameter.empty and p.default is not None:
                assert p.default == HN.DEFAULT_FLOOR_PX, (mod.__name__, name, p.default); n += 1
    assert n >= 2


def test_no_literal_005_floor_left_in_the_drivers():
    """Source check (the CLI resolution sits inside main(), which cannot be called without a field)."""
    for f in ('bp3m_run.py', 'bp3m/pipeline/run_iterate_v2.py', 'bp3m/pipeline/run_alignment.py', 'bp3m/pipeline/run_alignment_v2.py'):
        s = (ROOT / f).read_text()
        assert not re.search(r"pos_err_floor[^\n]{0,40}(=|else|,)\s*0\.05\b", s), f
    assert 'DEFAULT_FLOOR_PX' in (ROOT / 'bp3m_run.py').read_text()


def test_v2_refuses_a_v1_without_a_recorded_floor():
    from bp3m.pipeline import run_iterate_v2 as RI
    import pytest
    assert RI.inherit_pos_err_floor({'pos_err_floor': 0.05}, None) == 0.05          # old v1 fits keep THEIR floor
    assert RI.inherit_pos_err_floor({'pos_err_floor': 0.01}, None) == 0.01
    assert RI.inherit_pos_err_floor({'pos_err_floor': 0.05}, 0.05) == 0.05
    with pytest.raises(SystemExit):
        RI.inherit_pos_err_floor({}, None)                                           # not recorded: no guess
    with pytest.raises(SystemExit):
        RI.inherit_pos_err_floor({'pos_err_floor': 0.05}, 0.01)                      # v2 on other settings than its v1 (T9 / ALN-08)
