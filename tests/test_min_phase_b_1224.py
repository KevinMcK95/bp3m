"""12-24 (audit review 42): BP3M_MIN_PHASE_B, opt-in least number of Phase B iterations before a stop.  The behaviour is
tested on fields (marks P1-P4 of that review); here: the switch is read strictly and guards every Phase B stop."""
import inspect
import pytest
from bp3m import solver as S


def test_default_is_one_and_values_are_read():
    assert S.min_phase_b({}) == 1 and S.min_phase_b({'BP3M_MIN_PHASE_B': ''}) == 1
    assert S.min_phase_b({'BP3M_MIN_PHASE_B': '3'}) == 3 and S.min_phase_b({'BP3M_MIN_PHASE_B': ' 2 '}) == 2


@pytest.mark.parametrize('bad', ['0', '-1', '2.5', 'on', '03', '1e1'])
def test_invalid_values_are_errors(bad):
    with pytest.raises(ValueError):
        S.min_phase_b({'BP3M_MIN_PHASE_B': bad})


def test_guard_sits_before_every_phase_b_stop():
    src = inspect.getsource(S)
    i = src.index("_nb_done = (it_outer - _phase_b_start + 1) if _phase_b_start is not None else None")
    j = src.index("r_hat, C_r, a_arr, K_img, C_vT = _inner_converge(", i)
    blk = src[i:j]
    assert "_nb_done < _min_phase_b" in blk and "_stable_124 = False; _n_tol_stable = 0" in blk
    stops = [k for k in range(len(blk)) if blk.startswith('break', k)]
    assert len(stops) == 3                                         # the three Phase B stops, all after the guard ...
    # ... and each reached only through a condition on _stable_124 (the third is nested in the tolerance counter)
    assert blk.count('if _stable_124 and') == 2 and blk.count('if (_stable_124 and') == 1
    assert blk.count('if ') == 10       # as counted 12-24: _nb_done inline, min-count guard, three of the alpha-settle guard, three stop conditions, the nested counter test, the RAMFIX line
    assert src.count('_min_phase_b = min_phase_b()') == 1


# ---- BP3M_ALPHA_SETTLE (audit review 44) ----
def test_alpha_settle_switch():
    assert S.alpha_settle_tol({}) is None and S.alpha_settle_tol({'BP3M_ALPHA_SETTLE': '0.02'}) == 0.02
    for bad in ('0', '1', '-0.1', 'on', '2'):
        with pytest.raises(ValueError):
            S.alpha_settle_tol({'BP3M_ALPHA_SETTLE': bad})


def _ci(**k):          # clip_info rows: (image, n_use, n_tot, alpha_applied, alpha_raw, n_astrom_only)
    return [(n, 10, 10, a, r, 0) for n, (a, r) in k.items()]


def test_alpha_unsettled_exemptions_and_order():
    tr = {}
    w, st = S.alpha_unsettled(_ci(one=(1.0, 0.7), cap=(3.0, 1.4), ok=(1.2, 1.01), a=(1.3, 1.10), b=(1.5, 0.80)), 3.0, 0.02, tr)
    assert [n for n, _ in w] == ['b', 'a'] and st == [] and set(tr) == {'ok', 'a', 'b'}      # alpha = 1 and the cap are exempt
    assert S.alpha_unsettled(_ci(ok=(1.2, 1.019)), 3.0, 0.02, {})[0] == []


def test_alpha_unsettled_patience_and_forgetting():
    tr = {}
    for k in range(S.ALPHA_SETTLE_PATIENCE):                       # first call sets the best value; then no improvement
        w, st = S.alpha_unsettled(_ci(a=(1.3, 1.10)), 3.0, 0.02, tr)
        assert [n for n, _ in w] == ['a'] and st == []
    w, st = S.alpha_unsettled(_ci(a=(1.3, 1.10)), 3.0, 0.02, tr)
    assert w == [] and st == ['a']                                 # stalled: named, not waited for
    w, st = S.alpha_unsettled(_ci(a=(1.3, 1.05)), 3.0, 0.02, tr)
    assert [n for n, _ in w] == ['a'] and st == []                 # an improvement is waited for again
    S.alpha_unsettled(_ci(a=(1.0, 0.9)), 3.0, 0.02, tr)
    assert 'a' not in tr                                           # back at alpha = 1: forgotten


def test_alpha_guard_sits_before_the_stops():
    src = inspect.getsource(S)
    i = src.index("_uns, _stalled = alpha_unsettled(clip_info, inflate_alpha_max, _alpha_tol, _alpha_track)")
    assert src.index("_nb_done < _min_phase_b") < i < src.index('print(f"  Tests 1-4 stable (5p) — stopping.")')
    assert "if _alpha_tol is not None and _phase_b_start is not None:" in src
