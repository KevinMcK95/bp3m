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
    lam, ntr, p = CM.chance_significance_global(7, [0] * 16, 999)            # the formula itself (K = 16 allowed below 1000 px)
    assert lam == 1.0 / 16 and abs(ntr - (2 * 999.0) ** 2 / np.pi) < 1e-6
    assert abs(p - ntr * poisson.sf(6, 1.0 / 16)) < 1e-18
    lam, ntr, p5 = CM.chance_significance_global(5, [0] * 1000, 1000)        # review 53: 1000 empty copies, lam = 0.001
    assert lam == 1e-3 and abs(ntr - 4e6 / np.pi) < 1e-6 and p5 < 1e-6
    assert CM.chance_significance_global(4, [0] * 1000, 1000)[2] < 1e-6      # 4 would pass the probability: rule 2 stops them
    assert CM.chance_significance_global(3, [0] * 1000, 1000)[2] > 1e-6      # the three-match case of the false matches


def test_widest_search_needs_1000_copies():
    with pytest.raises(ValueError):
        CM.chance_significance_global(7, [0] * 16, 1000)
    with pytest.raises(ValueError):
        CM.chance_significance_global(7, [0] * 999, 1000)


def test_shift_pattern():
    s = CM.look_elsewhere_shifts(); r = np.hypot(s[:, 0], s[:, 1])
    assert s.shape == (1000, 2) and r.min() >= 25.0 and r.max() <= 1000.0 and np.array_equal(s, CM.look_elsewhere_shifts())
    assert abs(np.mean(r < np.sqrt((25.0 ** 2 + 1000.0 ** 2) / 2)) - 0.5) < 0.01      # uniform in area
    q = [(s[:, 0] > 0) & (s[:, 1] > 0), (s[:, 0] < 0) & (s[:, 1] > 0), (s[:, 0] < 0) & (s[:, 1] < 0), (s[:, 0] > 0) & (s[:, 1] < 0)]
    assert all(230 <= k.sum() <= 270 for k in q)
    d = np.hypot(s[:, None, 0] - s[None, :, 0], s[:, None, 1] - s[None, :, 1]); d[np.diag_indices(1000)] = 1e9
    assert d.min() > 10.0                                                    # no two copies nearly the same


def test_very_wide_verdict_rules():
    from bp3m.pipeline.cross_match import very_wide_verdict as A
    ok = {'verdict': 'pass', 'diff': 0.3}
    assert A(1e-11, 5, ok)[0] and A(1e-11, 9, {'verdict': 'pass', 'diff': -1.0})[0]
    assert not A(1e-5, 30, ok)[0]                                            # rule 1
    assert not A(1e-11, 4, ok)[0] and '< 5' in A(1e-11, 4, ok)[1]            # rule 2
    for b in ({'verdict': 'pass', 'diff': 1.2}, {'verdict': 'pass', 'diff': -2.8}, {'verdict': 'reject', 'diff': 7.0},
              {'verdict': 'not_judged', 'diff': None}, {'verdict': 'label', 'diff': 0.1}, None):
        assert not A(1e-11, 5, b)[0] and not A(1e-11, 9, b)[0]               # rule 3, whatever the gate switch
        if isinstance(b, dict) and b.get('verdict') == 'reject':             # audit review 54: 'reject' refuses at any number
            assert not A(1e-11, 10, b)[0] and not A(1e-11, 500, b)[0] and A(1e-11, 10, b)[2] == 'brightness'
        else:                                                                # 10 or more counted, not 'reject': accepted
            assert A(1e-11, 10, b)[0]
    with pytest.raises(RuntimeError):
        A(1e-11, None, ok)
    assert A(1e-5, 30, ok)[2] == 'chance' and A(1e-11, 4, ok)[2] == 'chance'  # rules 1, 2: the way back admits these
    assert A(1e-11, 5, {'verdict': 'pass', 'diff': -2.8})[2] == 'brightness' and A(1e-11, 5, ok)[2] is None
    from bp3m import sibling_way_back as WB
    assert WB.ADMITTED_REASONS == ('chance',)


def test_counts_raise_lam_and_p_is_monotonic():
    lam, _, _ = CM.chance_significance_global(10, [2, 0, 1, 0] * 4, 999)
    assert lam == (12 + 1) / 16
    ps = [CM.chance_significance_global(n, [1] * 1000, 1000)[2] for n in range(1, 40)]
    assert all(a >= b for a, b in zip(ps, ps[1:])) and ps[0] == 1.0 and ps[-1] < 1e-30
    assert CM.chance_significance_global(28, [12] * 1000, 1000)[2] == 1.0     # crowded field: 28 against 12 expected is not decisive


def test_trials_scale_with_window_and_tolerance():
    a = CM.chance_significance_global(9, [0] * 1000, 1000, tol_px=1.0)
    b = CM.chance_significance_global(9, [0] * 1000, 1000, tol_px=2.0)
    c = CM.chance_significance_global(9, [0] * 1000, 500, tol_px=1.0)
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
    assert 'very_wide_verdict(round_fa_prob(_fap3, _pk_px)' in blk and 'rejected_candidate_' in src
    assert "'chance_fa_prob_global' not in _t3.index" in blk and 'raise RuntimeError' in blk
    assert "_fap3 = float(_t3['chance_fa_prob_global'])" in blk and '_fap3 = _fap_of()' not in blk
    assert "'counts_le'" in inspect.getsource(CM.process_single_image)
    assert 'chance_fa_prob_global' in inspect.getsource(CM.process_single_image)
