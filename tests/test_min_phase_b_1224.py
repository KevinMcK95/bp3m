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
    # (12-24, review 46: the re-admissions condition gained '_want_stop is None and' in front; same guard)
    assert blk.count('if _stable_124 and') == 2 and blk.count('if (_want_stop is None and _stable_124 and') == 1
    assert src.count('_min_phase_b = min_phase_b()') == 1


# ---- BP3M_ALPHA_SETTLE (audit review 44) ----
def test_alpha_settle_switch():
    assert S.alpha_settle_tol({}) is None and S.alpha_settle_tol({'BP3M_ALPHA_SETTLE': '0.02'}) == 0.02
    for bad in ('0', '1', '-0.1', 'on', '2'):
        with pytest.raises(ValueError):
            S.alpha_settle_tol({'BP3M_ALPHA_SETTLE': bad})


def _ci(**k):          # clip_info rows: (image, n_use, n_tot, alpha_applied, alpha_raw, n_astrom_only)
    return [(n, 10, 10, a, 1.0, 0) for n, a in k.items()]


def test_alpha_unsettled_uses_the_applied_ratio():
    tr = {}
    w, st = S.alpha_unsettled(_ci(one=1.0, a=1.10, b=1.30, c=1.01), 3.0, 0.02, tr)       # all start from 1 (Phase A)
    assert [n for n, _ in w] == ['b', 'a'] and st == []
    w, _ = S.alpha_unsettled(_ci(one=1.0, a=1.10, b=1.31, c=1.01), 3.0, 0.02, tr)         # ratios 1, 1, 1.008, 1
    assert w == []


def test_alpha_unsettled_catches_drop_to_one_and_reaching_the_cap():   # audit review 45: 1.2 -> 1.0 and 2.5 -> 3.0
    tr = {'d': [1.2, float('inf'), 0], 'u': [2.5, float('inf'), 0], 'stay1': [1.0, float('inf'), 0], 'staycap': [3.0, float('inf'), 0]}
    w, st = S.alpha_unsettled(_ci(d=1.0, u=3.0, stay1=1.0, staycap=3.0), 3.0, 0.02, tr)
    assert sorted(n for n, _ in w) == ['d', 'u'] and st == []
    assert abs(dict(w)['u'] - 0.2) < 1e-12 and abs(dict(w)['d'] - (1 - 1 / 1.2)) < 1e-12


def test_alpha_unsettled_patience():
    tr = {}; a = 1.0
    for k in range(S.ALPHA_SETTLE_PATIENCE + 1):                    # grows by 10 % every iteration: never improves
        a *= 1.1; w, st = S.alpha_unsettled(_ci(x=a), 100.0, 0.02, tr)
    assert w == [] and st == ['x']
    w, st = S.alpha_unsettled(_ci(x=a * 1.05), 100.0, 0.02, tr)     # a smaller change: an improvement, waited for again
    assert [n for n, _ in w] == ['x'] and st == []


def test_param_move_and_switch():
    import numpy as np
    r0 = np.zeros(12); r1 = r0.copy(); r1[7] = 0.3; C = np.diag(np.r_[np.full(12, 4.0), 9.0, 9.0])        # two extra (non-image) rows
    v, name, k = S.param_move(r0, np.r_[r1, 5.0, 5.0], C, 2, 6, ['im0', 'im1'])
    assert abs(v - 0.15) < 1e-12 and name == 'im1' and k == 1
    C[7, 7] = 0.0                                                    # a fixed parameter is left out
    assert S.param_move(r0, r1, C[:12, :12], 2, 6, ['im0', 'im1'])[0] == 0.0
    assert np.isnan(S.param_move(None, r1, C, 2, 6, ['a', 'b'])[0])
    assert S.param_settle_tol({}) is None and S.param_settle_tol({'BP3M_PARAM_SETTLE': '0.05'}) == 0.05
    for bad in ('0', '-1', 'x', '10'):
        with pytest.raises(ValueError):
            S.param_settle_tol({'BP3M_PARAM_SETTLE': bad})


def test_alpha_guard_sits_before_the_stops():
    src = inspect.getsource(S)
    i = src.index("_uns, _stalled = alpha_unsettled(clip_info, inflate_alpha_max, _alpha_tol, _alpha_track)")
    assert src.index("_nb_done < _min_phase_b") < i < src.index('print(f"  Tests 1-4 stable (5p) — stopping.")')
    assert "if _alpha_tol is not None and _phase_b_start is not None:" in src
    assert src.count('param_move(_r_before, r_hat, C_r, self.n_images, self.N_R, self.image_names)') == 2


def test_param_stop_decision_factor_changes_masks_do_not():
    """Audit review 46: the masks are still, the stop is wanted, and the solve made under the new error factor moves
    the images.  The decision must use THAT solve: go on while it is above tol, stop when a later one is below."""
    st = [float('inf'), 0]
    assert S.param_stop_decision(0.57, 0.05, st) == 'go'            # first Phase B solve with the factor (And I: 0.57)
    assert S.param_stop_decision(0.20, 0.05, st) == 'go' and st == [0.20, 0]
    assert S.param_stop_decision(0.01, 0.05, st) == 'stop'
    assert S.param_stop_decision(float('nan'), 0.05, [float('inf'), 0]) == 'stop'      # no image parameter to judge


def test_param_stop_decision_stalls_after_patience():
    st = [float('inf'), 0]
    assert S.param_stop_decision(0.3, 0.05, st) == 'go'
    out = [S.param_stop_decision(0.3, 0.05, st) for _ in range(S.ALPHA_SETTLE_PATIENCE)]
    assert out[:-1] == ['go'] * (S.ALPHA_SETTLE_PATIENCE - 1) and out[-1] == 'stalled'


def test_param_settle_is_decided_after_the_solve():
    src = inspect.getsource(S)
    solve = src.index("r_hat, f'outer {it_outer+1}')")
    dec = src.index("_dec = param_stop_decision(_pmv[0], _param_tol, _pm_state)")
    final = src.index("r_hat, 'final (mask frozen)')")
    assert solve < dec < final
    assert "_pm_last" not in src                                     # the pre-solve form is gone
    # every Phase B stop either ends the loop (switch unset) or is only noted
    assert src.count("if _param_tol is None:\n") == 3 and src.count("_want_stop = '") == 3
    for msg in ('Tests 1-4 stable (5p) — stopping.', "f\"stopping.\")", "iters — stopping.\")"):
        i = src.index(msg)
        assert "if _param_tol is None:" in src[i:i + 160], msg
