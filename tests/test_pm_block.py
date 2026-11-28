"""11-11 BP3M-side k_pm (bp3m.gaia_corrected pm_block): table validation and the per-row factors."""
import numpy as np
import pytest
from pathlib import Path

from bp3m import gaia_corrected as GC

P = Path('kpos_test.json')


def _classes(**kw):
    pb = dict(law='classes', g_edges=[18, 19, 20], mp_edges=[1],
              k_pm={'31': [[1.0, 1.4], [1.05, 1.3], [1.07, 1.2], [1.0, 0.9]], '95': [[1.2, 1.5], [1.2, 1.5], [1.2, 1.4], [1.04, 1.2]]},
              scale_parallax=False, qso_rows='unscaled', mp_max=5)
    pb.update(kw); return pb


def test_classes_factors():
    pb = _classes(); GC._check_pm_block(P, pb)
    g = np.array([17.0, 18.5, 19.5, 20.5, 17.0, 20.9]); sol = np.array([31, 31, 95, 95, 95, 31]); mp = np.array([0, 3, 0, 5, 1, 0.0])
    F = GC._pm_factors(pb, g, sol, mp)
    assert np.allclose(F[:, 0], [1.0, 1.3, 1.2, 1.2, 1.5, 1.0]) and np.allclose(F[:, 1], F[:, 0]) and np.allclose(F[:, 2], 1.0)


def test_axes_and_parallax():
    pb = _classes(k_pm_dec={'31': [[2.0, 2.0]] * 4, '95': [[2.0, 2.0]] * 4}, scale_parallax=True); GC._check_pm_block(P, pb)
    F = GC._pm_factors(pb, np.array([17.0]), np.array([31]), np.array([0.0]))
    assert np.allclose(F, [[1.0, 2.0, np.sqrt(2.0)]])


def test_parallax_per_sol():
    pb = _classes(scale_parallax={'31': False, '95': True}); GC._check_pm_block(P, pb)
    F = GC._pm_factors(pb, np.array([18.5, 18.5]), np.array([31, 95]), np.array([2.0, 2.0]))
    assert np.allclose(F, [[1.3, 1.3, 1.0], [1.5, 1.5, 1.5]])
    with pytest.raises(SystemExit):
        GC._check_pm_block(P, _classes(scale_parallax={'31': True}))


def test_log1p_law():
    pb = dict(law='log1p', g_edges=[18, 19, 20], a={'31': [0.0, 0.1, 0.0, 0.0], '95': [0.2] * 4}, b={'31': [0.3] * 4, '95': [0.0] * 4},
              scale_parallax=False, qso_rows='unscaled', mp_max=5); GC._check_pm_block(P, pb)
    F = GC._pm_factors(pb, np.array([17.0, 18.2, 19.0]), np.array([31, 31, 95]), np.array([0.0, 4.0, 2.0]))
    assert np.allclose(F[:, 0], [1.0, np.exp(0.1 + 0.3 * np.log(5.0)), np.exp(0.2)])


def test_hard_errors():
    with pytest.raises(SystemExit):
        GC._pm_factors(_classes(), np.array([17.0]), np.array([31]), np.array([np.nan]))   # no ipd value: no fallback
    with pytest.raises(SystemExit):
        GC._check_pm_block(P, _classes(k_pm={'31': [[1.0, 1.4]] * 3, '95': [[1.0, 1.4]] * 4}))   # wrong shape
    with pytest.raises(SystemExit):
        GC._check_pm_block(P, _classes(qso_rows='scaled'))
    with pytest.raises(SystemExit):
        GC._check_pm_block(P, {k: v for k, v in _classes().items() if k != 'mp_max'})
    with pytest.raises(SystemExit):
        GC._pm_factors(_classes(), np.array([17.0]), np.array([31]), np.array([5.5]))   # above the calibrated range: no extrapolation
    with pytest.raises(SystemExit):
        GC._check_pm_block(P, _classes(k_pm={'31': [[1.0, -1.0]] * 4, '95': [[1.0, 1.4]] * 4}))
