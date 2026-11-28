"""11-27 bp3m.hst_noise: v13c round-1 starH noise applied per detection (k^2 (C + 1e-6) + c_floor + extra floor^2)."""
import json, os
import numpy as np
import pytest
from bp3m import hst_noise as H

V13 = '/home/jupyter-kmckinnon/data_bootes/hst_dist_corr/ml/v13a/v13cA/noise_starH_r1.json'
META = dict(instrument='ACS', detector='WFC', filter='F814W')


def test_off_is_old_floor():
    H.set_model(None)
    cxx, cyy, cxy = H.covariance(META, [-14, -10], [1e-4, -1e-6], [2e-4, 3e-4], [1e-5, 0], 0.05)
    assert np.allclose(cxx, [1e-4 + 0.0025, 0.0025]) and np.allclose(cyy, [2e-4 + 0.0025, 3e-4 + 0.0025]) and np.allclose(cxy, [1e-5, 0])


def test_v13_bins_and_extra_floor():
    H.set_model(V13); e = json.load(open(V13))['per_key']['ACS/WFC/F814W']
    mags = np.array([-14.0, -12.5, -10.0]); C = np.array([1e-4, 2e-4, 4e-4])
    for fl in (0.0, 0.01):
        cxx, cyy, cxy = H.covariance(META, mags, C, C, 0.5 * C, fl)
        k2 = np.asarray(e['s_meas'])
        exp = k2 * (C + 1e-6) + e['floor_px2'] + fl ** 2
        assert np.allclose(cxx, exp) and np.allclose(cyy, exp) and np.allclose(cxy, k2 * 0.5 * C)
    assert os.environ[H.ENV] == os.path.realpath(V13)
    H.set_model('none'); assert H.ENV not in os.environ


def test_uncovered_key_keeps_scalar_floor():
    H.set_model(V13)
    cxx, _, _ = H.covariance(dict(instrument='WFC3', detector='IR', filter='F160W'), [-12], [1e-4], [1e-4], [0], 0.05)
    assert np.allclose(cxx, 1e-4 + 0.0025)
    H.set_model(None)


def test_nan_mag_is_error():
    H.set_model(V13)
    with pytest.raises(ValueError):
        H.covariance(META, [np.nan], [1e-4], [1e-4], [0], 0.0)
    H.set_model(None)


def test_bad_model_rejected():
    import tempfile
    d = tempfile.mkdtemp(dir='/tmp/claude-22155/-bootes-raid6-users-kmckinnon-claude-bp3m/5aa187c6-5099-4e12-bb94-f0f6c4167d22/scratchpad')
    p = os.path.join(d, 'bad.json'); json.dump({'model': 'starH', 'per_key': {'A/B/C': {'mag_edges': [1], 's_meas': [1], 'floor_px2': 0}}}, open(p, 'w'))
    with pytest.raises(ValueError):
        H.set_model(p)
    with pytest.raises(FileNotFoundError):
        H.set_model(p + '.missing')
    H.set_model(None)
