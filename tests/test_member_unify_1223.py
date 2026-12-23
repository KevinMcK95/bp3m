"""Audit POP-01 / T5 (12-23): --member_astrom_only leaves no member detection in one set of equations only."""
import types
import numpy as np
import pytest
from bp3m.pipeline.run_pop_fit import _unify_member_detections, MEMBER_ASTROM_ONLY_MODES


def _solver():
    d = {'sidx': np.array([0, 1, 2, 3, 4, 5]),
         'use_for_fit':    np.array([1, 0, 0, 1, 0, 0], bool),
         'use_for_astrom': np.array([1, 1, 1, 1, 1, 0], bool),
         'det_quality_ok': np.array([1, 1, 0, 1, 1, 1], bool)}
    return types.SimpleNamespace(n_stars=6, _img_data={'a': d, 'b': None})


MEM = np.array([0, 1, 2, 5])          # star 3, 4 are not members


def _mixed(s):
    d = s._img_data['a']; m = np.isin(d['sidx'], MEM)
    return int((m & d['use_for_astrom'] & ~d['use_for_fit']).sum())


def test_keep_changes_nothing():
    s = _solver(); before = {k: v.copy() for k, v in s._img_data['a'].items()}
    assert _unify_member_detections(s, ['a', 'b', 'missing'], MEM, 'keep') == (0, 0)
    assert all(np.array_equal(before[k], s._img_data['a'][k]) for k in before) and _mixed(s) == 2


def test_drop():
    s = _solver()
    assert _unify_member_detections(s, ['a', 'b'], MEM, 'drop') == (2, 0)
    d = s._img_data['a']
    assert list(d['use_for_astrom']) == [True, False, False, True, True, False] and list(d['use_for_fit']) == [True, False, False, True, False, False]
    assert _mixed(s) == 0 and _unify_member_detections(s, ['a'], MEM, 'drop') == (0, 0)          # idempotent


def test_promote_respects_the_detection_screen():
    s = _solver()
    assert _unify_member_detections(s, ['a', 'b'], MEM, 'promote') == (1, 1)       # star 1 promoted; star 2 fails det_quality_ok -> dropped
    d = s._img_data['a']
    assert list(d['use_for_fit']) == [True, True, False, True, False, False] and list(d['use_for_astrom']) == [True, True, False, True, True, False]
    assert _mixed(s) == 0
    assert d['use_for_astrom'][4] and not d['use_for_fit'][4]                       # the non-member's astrometry-only detection is untouched


def test_bad_mode():
    assert MEMBER_ASTROM_ONLY_MODES == ('keep', 'drop', 'promote')
    with pytest.raises(ValueError):
        _unify_member_detections(_solver(), ['a'], MEM, 'both')
