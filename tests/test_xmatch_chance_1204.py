"""12-04: the chance test never COUNTS DR4 q0 2p_flagged rows (user: match, not in chance test); _final_pass_count with g_count
must run (the first version did an in-place AND on a read-only pandas array) and drop exactly the uncounted rows."""
import numpy as np
from gaia_cross_match.cross_match import _final_pass_count


def _setup(n=20, seed=0):
    r = np.random.default_rng(seed)
    x = r.uniform(0, 1000, n); y = r.uniform(0, 1000, n)
    C = np.tile(np.eye(2) * 0.01, (n, 1, 1))
    kw = dict(xh_in_g=x, yh_in_g=y, x_g=x + 0.01, y_g=y - 0.01, M=np.eye(2), C_pix_hst=C, C_g=C,
              C_params=np.eye(6) * 1e-12, xs_o=500.0, ys_o=500.0, x_hst=x, y_hst=y, resid_cov=np.zeros((2, 2)),
              g_mag=np.full(n, 20.0), mag_hst=np.full(n, 20.0), zp=0.0, max_mag_diff=5.0)
    return kw


def test_all_counted_without_mask():
    assert _final_pass_count(**_setup()) == 20


def test_uncounted_rows_dropped():
    kw = _setup(); m = np.ones(20, bool); m[:7] = False
    assert _final_pass_count(**kw, g_count=m) == 13
    assert _final_pass_count(**kw, g_count=np.ones(20, bool)) == 20
