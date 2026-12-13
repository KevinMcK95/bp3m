"""unit tests for jerr_v5 (12-13)."""
import sys
from pathlib import Path
import numpy as np, pytest
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jerr_v5 as J


def em():
    c = dict(knots=[18, 21, 24], k=[1.0, 1.5, 2.0], floor_px=0.01, b_px=0.02)
    return dict(schema=J.SCHEMA, k_interp=J.K_INTERP, version='t', bright=dict(g='quad', m_b={'F146': -9.0}),
                cells={'WFI01|F146|L|self_col': dict(x=c, y=dict(c, floor_px=0.02)), 'WFI01|F146|Qv|self_col': dict(x=dict(c, floor_px=0.05), y=c)},
                latent=dict(form='T', loading={'F146': dict(nodes=[18, 22], vals=[-1, 1], norm_mu=0.5, norm_sd=2.0)},
                            sigma={'L': {'F146': dict(sigma_px=0.003)}}))


def test_var_pix_set_classes():
    e = em(); n = 3
    V = J.var_pix(e, [1, 1, 1], ['F146'] * 3, ['L', 'Qv', 'L'], np.array(['self_col'] * 3), [21, 21, 21], [-8, -8, -10], [0.1] * 3, [0.1] * 3)
    assert np.allclose(V[0], [1.5 ** 2 * 0.01 + 1e-4, 1.5 ** 2 * 0.01 + 4e-4])
    assert np.isclose(V[1, 0], 1.5 ** 2 * 0.01 + 0.05 ** 2)          # set Qv differs from L
    assert np.isclose(V[2, 0] - V[0, 0], 0.02 ** 2 * 1.0)             # bright term (m_b - m_read1)^2 = 1


def test_missing_cell_and_sigma_hard_error():
    with pytest.raises(SystemExit):
        J.var_pix(em(), [1], ['F146'], ['M'], np.array(['self_col']), [21], [-8], [0.1], [0.1])
    with pytest.raises(SystemExit):
        J.lat_sigma(em(), 'Qv', 'F146')
    assert J.lat_sigma(em(), 'L', 'F146') == 0.003


def test_h_lat_and_cls():
    h = J.h_lat(em(), np.array(['F146'] * 3), [17, 20, 23])
    assert np.allclose(h, [(-1 - 0.5) / 2, (0 - 0.5) / 2, (1 - 0.5) / 2])
    assert list(J.cls_of([True, False], [1.0, np.nan])) == ['gaia_col', 'self_nocol']
