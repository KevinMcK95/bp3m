"""12-24 (Kevin's decision 5; audit reviews 33, 36, 40): the chance test of the +-1000 px search counts the search itself.
P_global = min(1, n_trials * P(N >= n | lam)), lam = (S + 1) / K, n_trials = (2 * search)^2 / (pi * tol^2)."""
import inspect
import numpy as np
import pytest
from scipy.stats import poisson
from gaia_cross_match import cross_match as CM


def test_old_single_solution_test_is_unchanged():
    lam, p = CM.chance_significance(3, [0] * 16)
    assert lam == 1e-3 and abs(p - 1.6654171665278094e-10) < 1e-22          # the value stored for 16 of the 17 artificial false matches


def test_formula_and_edge_with_empty_copies():
    lam, ntr, p = CM.chance_significance_global(7, [0] * 16, 1000)
    assert lam == 1.0 / 16 and abs(ntr - 4e6 / np.pi) < 1e-6
    assert abs(p - ntr * poisson.sf(6, 1.0 / 16)) < 1e-18 and p < 1e-6      # 7 counted matches pass (8.9e-7) ...
    assert CM.chance_significance_global(6, [0] * 16, 1000)[2] > 1e-6       # ... 6 do not
    assert CM.chance_significance_global(3, [0] * 16, 1000)[2] == 1.0       # the three-match case of the false matches: capped at 1


def test_counts_raise_lam_and_p_is_monotonic():
    lam, _, _ = CM.chance_significance_global(10, [2, 0, 1, 0] * 4, 1000)
    assert lam == (12 + 1) / 16
    ps = [CM.chance_significance_global(n, [1] * 16, 1000)[2] for n in range(1, 40)]
    assert all(a >= b for a, b in zip(ps, ps[1:])) and ps[0] == 1.0 and ps[-1] < 1e-30
    assert CM.chance_significance_global(28, [12] * 16, 1000)[2] == 1.0     # crowded field: 28 against 12 expected is not decisive


def test_trials_scale_with_window_and_tolerance():
    a = CM.chance_significance_global(9, [0] * 16, 1000, tol_px=1.0)
    b = CM.chance_significance_global(9, [0] * 16, 1000, tol_px=2.0)
    c = CM.chance_significance_global(9, [0] * 16, 500, tol_px=1.0)
    assert abs(a[1] / b[1] - 4.0) < 1e-9 and abs(a[1] / c[1] - 4.0) < 1e-9 and abs(a[2] / b[2] - 4.0) < 1e-9


def test_no_counts_is_an_error():
    with pytest.raises(ValueError):
        CM.chance_significance_global(5, [], 1000)


def test_very_wide_acceptance_uses_the_global_probability():
    """The +-1000 px attempt is accepted on chance_fa_prob_global and nothing else; a result without it is an error."""
    from bp3m.pipeline import cross_match as PX
    assert CM.LOOK_ELSEWHERE_MIN_OFFSET_PX == PX.VERY_WIDE_DISCOVERY_OFFSET == 1000
    src = inspect.getsource(PX)
    i = src.index('discovery_max_offset=VERY_WIDE_DISCOVERY_OFFSET'); blk = src[i:i + 1400]
    assert "'chance_fa_prob_global' not in _t3.index" in blk and 'raise RuntimeError' in blk
    assert "_fap3 = float(_t3['chance_fa_prob_global'])" in blk and '_fap3 = _fap_of()' not in blk
    assert 'chance_fa_prob_global' in inspect.getsource(CM.process_single_image)
