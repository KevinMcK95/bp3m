"""12-24: _apply_prior_fallback reports WHY a row is the prior (bits 1 = 5D determinant, 2 = PM determinant, 4 = failed test)."""
import numpy as np
from bp3m.pipeline.run_alignment import _apply_prior_fallback


def test_reason_bits_and_unchanged_outputs():
    Cp = np.tile(np.eye(5), (4, 1, 1)); vp = np.zeros((4, 5)); vm = np.ones((4, 5))
    Cq = Cp.copy()
    Cq[0] *= 0.5                                   # tighter everywhere: fitted
    Cq[1] *= 2.0                                   # wider everywhere: bits 1 and 2
    Cq[2] = np.diag([0.1, 0.1, 3.0, 3.0, 0.1])     # PM block wider, 5D determinant smaller: bit 2 only
    Cq[3] *= 0.5                                   # tighter, but failed the test: bit 4
    failed = np.array([False, False, False, True])
    out = {}
    C1, v1, used1 = _apply_prior_fallback(Cq, vm, Cp, vp, failed_prior_test=failed, reason_out=out)
    C0, v0, used0 = _apply_prior_fallback(Cq, vm, Cp, vp, failed_prior_test=failed)
    assert np.array_equal(C0, C1) and np.array_equal(v0, v1) and np.array_equal(used0, used1)
    assert out['reason'].tolist() == [0, 3, 2, 4]
    assert np.array_equal(out['reason'] > 0, used1)
