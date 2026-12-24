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
    assert blk.count('if ') == 7        # the inline one of _nb_done, guard, three stop conditions, the nested counter test, the RAMFIX line: no other branch
    assert src.count('_min_phase_b = min_phase_b()') == 1
