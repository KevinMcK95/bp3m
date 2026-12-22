"""12-22: drifting-pointing search (opt-in BP3M_XMATCH_DRIFT=1): shift recovery, no false peak, candidate and acceptance rules."""
import numpy as np
from bp3m.pipeline import xmatch_drift as xd


def _field(shift, n=300, frac=0.5, seed=1, half=900):
    r = np.random.default_rng(seed); th = np.radians(0.05); M = 1.0002 * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    h = r.uniform(-256, 256, (n, 2)); t = np.array([256.0, 256.0]); k = int(frac * n)
    g = np.vstack([h[:k] @ M.T + t + shift + r.normal(0, 0.2, (k, 2)), r.uniform(-half - 300, half + 800, (3000, 2))])
    return h, g, M, t


def test_shift_recovered():
    for s in ((-230.8, -114.0), (3.9, -3.9), (610.0, -480.0)):
        sh, pk, nx = xd.shift_search(*_field(np.array(s)), 900)
        assert np.hypot(*(sh - s)) < 0.3 and pk > xd.PEAK_MIN and pk > xd.PEAK_RATIO * nx


def test_chance_field_gives_no_peak():
    h, g, M, t = _field(np.zeros(2), frac=0.0)
    sh, pk, nx = xd.shift_search(h, g, M, t, 900)
    assert pk < xd.PEAK_RATIO * max(nx, 1.0)


def test_empty_gaia():
    h, g, M, t = _field(np.zeros(2))
    assert xd.shift_search(h, g[:0], M, t, 900)[1] == 0


def test_candidates_and_acceptance():
    assert xd.is_candidate('failed', 0, 200) and xd.is_candidate('success', 10, 297)
    assert not xd.is_candidate('success', 120, 300) and not xd.is_candidate('success', 20, 60)
    assert not xd.is_candidate('failed', 0, 10) and not xd.is_candidate('skipped', 0, 500)
    assert xd.accept(10, 180, 0.16) and not xd.accept(20, 90, 0.2) and not xd.accept(0, 30, 0.1)
    assert not xd.accept(5, 100, 0.9) and not xd.accept(5, 100, float('nan'))


def test_off_by_default(monkeypatch):
    monkeypatch.delenv('BP3M_XMATCH_DRIFT', raising=False); assert not xd.enabled()
    monkeypatch.setenv('BP3M_XMATCH_DRIFT', '1'); assert xd.enabled()


def test_brightest_cap():
    m = np.array([20.0, 18.0, np.nan, 19.0, 17.0])
    assert list(xd._brightest(m, 9)) == [0, 1, 2, 3, 4] and list(xd._brightest(m, 3)) == [1, 3, 4]
    assert len(xd._brightest(np.full(100, np.nan), 10)) == 10


def test_dense_field_memory():
    import tracemalloc
    h, g, M, t = _field(np.array([120.0, -75.0]), n=5000); tracemalloc.start()
    sh, pk, nx = xd.shift_search(h, g, M, t, 900); mem = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    assert np.hypot(*(sh - [120.0, -75.0])) < 0.3 and mem < 4e8


def test_window_follows_the_guess():
    """A drifted sibling's guess is >1000 px from the raw positions: the Gaia window must follow it (12-22: 19 of 20 recovered)."""
    h, g, M, t = _field(np.array([66.0, -73.0]), n=300); off = np.array([1300.0, -1290.0]); g, t = g + off, np.asarray(t) + off
    w, d = xd._select(h, g, M, t, 900, np.zeros(len(h)), np.zeros(len(g)))
    a, b = xd.shift_search(h, g, M, t, 900), xd.shift_search(h[d], g[w], M, t, 900)
    assert a[1] == b[1] and a[2] == b[2] and np.allclose(a[0], b[0]) and np.hypot(*(b[0] - [66.0, -73.0])) < 0.3
