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
