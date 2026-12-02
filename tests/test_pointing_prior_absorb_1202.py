"""12-02: re-projection (_update_geometry) moves each image's pointing offset r[4:6] into its tangent point and resets
r[4:6] = 0.  The pointing prior and the couplings on r - r_prior (Euclid exposure groups) must keep acting on the TOTAL
offset from the header.  Before the fix r_prior[4:6] stayed 0, so every re-projection forgot them.  The AM 1 Gaia+Euclid
test (12-01) crept at ~0.99 per re-projection and did not converge in 100 inner steps.

Linear model of the synthetic tests (xys = X r - JU v + noise, X[:, 0, 4] = X[:, 1, 5] = 1): moving p into the tangent
point is xys -> xys - p with r[4:6] -> 0, so the analogue of _update_geometry is exact here.

  * one re-projection between two solves changes nothing (the fixed point is invariant): total = absorbed + r;
  * iterating solve + re-projection converges to the brute-force MAP (priors on the total) in a few steps;
  * the OLD behaviour (no prior shift) is reproduced and drifts away from the MAP (documents the bug);
  * _update_geometry calls the shift before r_hat[4:6] is reset.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bp3m.solver import BP3MSolver, _shift_pointing_prior   # noqa: E402
import test_euclid_groups_1128 as TEG                      # noqa: E402
import test_sibling_paths as TSP                           # noqa: E402

# Tight exposure coupling (pointing 0.2 mas) and noisy quadrants: the coupling dominates the quadrant pointing (P >> D),
# as for the faint AM 1 quadrants, so the old behaviour is slow and wrong.
EG_TIGHT = dict(rot_deg=0.05, scale=1e-3, skew=1e-3, pointing_mas=0.2)


def _setup(seed=12):
    old = dict(TEG.EG)
    TEG.EG.update(EG_TIGHT)
    try:
        s = TEG._problem(seed)
        for nm in s.image_names:                      # noisy Euclid quadrants (sig 0.5 -> 4)
            if nm.startswith('euclid_'):
                d = s._img_data[nm]
                d['Cs'] = d['Cs'] * 64.0
                d['xys'] = d['xys'] + np.random.default_rng(abs(hash(nm)) % 2**32).normal(0, 3.97, d['xys'].shape)
        s = TEG._build(s, False, True)
        grp = TEG._groups_def(s, False, True)
        rb, _ = TEG._brute(s, 'v1', grp)
    finally:
        TEG.EG.clear(); TEG.EG.update(old)
    return s, rb


def _absorb(s, r, fix):
    """_update_geometry analogue: move r[4:6] of every image into its 'tangent point' (xys -= p) and reset r[4:6]."""
    nr = s.N_R; r = r.copy()
    for j, nm in enumerate(s.image_names):
        d = s._img_data[nm]; rj = r[j * nr:(j + 1) * nr]
        d['xys'] = d['xys'] - rj[4:6][None, :]
        if fix:
            _shift_pointing_prior(d, rj)
        d['absorbed'] = d.get('absorbed', np.zeros(2)) + rj[4:6]
        rj[4:6] = 0.0
    return r


def _total(s, r):
    nr = s.N_R; t = r.copy()
    for j, nm in enumerate(s.image_names):
        t[j * nr + 4:j * nr + 6] += s._img_data[nm].get('absorbed', np.zeros(2))
    return t


def _iterate(fix, n):
    s, rb = _setup()
    r = TSP._r0(s)
    _, C = BP3MSolver._solve_one_pass(s, r)[:2]
    sd = np.sqrt(np.diag(C))
    hist = []
    for _ in range(n):
        r = BP3MSolver._solve_one_pass(s, r)[0]
        hist.append(np.max(np.abs(_total(s, r) - rb) / sd))
        r = _absorb(s, r, fix)
    return np.array(hist), s, r, rb, sd


def test_one_reprojection_leaves_the_solution_unchanged():
    s, rb = _setup()
    r1 = BP3MSolver._solve_one_pass(s, TSP._r0(s))[0]
    sd = np.sqrt(np.diag(BP3MSolver._solve_one_pass(s, r1)[1]))
    assert np.max(np.abs(r1 - rb) / sd) < 1e-6                     # linear problem: one pass = MAP
    r2 = BP3MSolver._solve_one_pass(s, _absorb(s, r1, fix=True))[0]
    assert np.max(np.abs(_total(s, r2) - rb) / sd) < 1e-6


def test_iteration_converges_to_the_map_with_the_fix():
    hist, *_ = _iterate(True, 6)
    assert np.all(hist < 1e-6), hist


def test_old_behaviour_drifts_away_from_the_map():
    hist, *_ = _iterate(False, 30)
    print('old behaviour: max |total - MAP| / sigma by re-projection:', np.round(hist[[0, 1, 4, 9, 29]], 3))
    assert hist[0] < 1e-6                                          # first solve is right ...
    assert hist[-1] > 0.3 and np.all(np.diff(hist[1:]) > -1e-9)    # ... then each re-projection drifts further


def test_update_geometry_shifts_the_prior_before_the_reset():
    src = open(os.path.join(ROOT, 'bp3m', 'solver.py')).read()
    s = src[src.index('    def _update_geometry'):]
    s = s[:s.index('\n    def ', 10)]
    i_shift = s.index('_shift_pointing_prior(d, r_j)')
    i_reset = s.index('r_hat[j_idx * nr + 4] = 0.0')
    assert i_shift < i_reset


def test_shift_never_in_place():
    rp = np.r_[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    d = dict(r_prior=rp)
    _shift_pointing_prior(d, np.r_[0, 0, 0, 0, 0.3, -0.2])
    assert np.all(rp[4:6] == 0) and np.allclose(d['r_prior'][4:6], [-0.3, 0.2])
