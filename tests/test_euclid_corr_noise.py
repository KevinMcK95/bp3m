"""Tests of the correlated Euclid VIS error prototype (bp3m/pipeline/euclid_corr_noise.py)."""
import numpy as np
import pytest
from bp3m.pipeline import euclid_corr_noise as E


def test_kernel_same_quad_only():
    r = E.static_kernel([0, 10, 0], [0, 0, 0], [1, 1, 2], ell=40.0)
    assert r[0, 0] == 1 and r[0, 2] == 0 and r[2, 0] == 0
    assert np.isclose(r[0, 1], np.exp(-(10 / 40) ** 2))
    with pytest.raises(ValueError):
        E.static_kernel([0], [0], [0], ell=0)


def test_independent_limit():
    v = np.array([1.0, 2.0, 4.0])
    S = E.star_mean_variance(v, [0, 1e4, 2e4], [0, 0, 0], [0, 0, 0], [0, 1, 2], s=0.5, f=0.0, ell=40.0)
    # far apart + distinct visits: only the diagonal s^2 term survives -> 1/sum w + s^2 sum w^2 / (sum w)^2
    w = 1 / v
    assert np.isclose(S, 1 / w.sum() + 0.25 * (w ** 2).sum() / w.sum() ** 2)


def test_fully_correlated_limit():
    v = np.full(5, 1.0)
    S = E.star_mean_variance(v, np.zeros(5), np.zeros(5), np.zeros(5), np.zeros(5), s=0.4, f=0.3, ell=40.0)
    assert np.isclose(S, 1 / 5 + 0.16 + 0.09)     # coincident detections: static + visit terms do not average down


def test_block_matches_mean_variance_and_factor():
    rng = np.random.default_rng(1)
    n = 7
    v = rng.uniform(0.3, 2.0, n)
    fx, fy = rng.uniform(0, 100, n), rng.uniform(0, 100, n)
    quad, visit = rng.integers(0, 2, n), rng.integers(0, 2, n)
    V = E.star_block(v, v, np.zeros(n), fx, fy, quad, visit, 0.45, 0.45, 0.3, 40.0)
    w = np.zeros(2 * n); w[0::2] = 1 / v
    S_blk = w @ V @ w / w.sum() ** 2
    S = E.star_mean_variance(v, fx, fy, quad, visit, 0.45, 0.3, 40.0)
    assert np.isclose(S_blk, S)
    fac = E.equivalent_factor(v, fx, fy, quad, visit, 0.45, 0.3, 40.0)
    assert fac >= 1 and np.isclose(1 / (1 / (v * fac)).sum(), S)
    assert np.all(np.linalg.eigvalsh(V) > 0)


def test_monte_carlo_star_mean():
    rng = np.random.default_rng(2)
    n, s, f, ell = 6, 0.5, 0.2, 40.0
    v = np.full(n, 0.8); fx = np.array([0, 5, 30, 200, 210, 400.]); fy = np.zeros(n); quad = np.zeros(n); visit = np.array([0, 0, 0, 1, 1, 1])
    V = E.star_block(v, v, np.zeros(n), fx, fy, quad, visit, s, s, f, ell)[0::2, 0::2]
    e = rng.multivariate_normal(np.zeros(n), V, size=200000)
    assert np.isclose(e.mean(1).var(), E.star_mean_variance(v, fx, fy, quad, visit, s, f, ell), rtol=0.02)


def test_mode_loadings_hat_and_rotation():
    L = E.mode_loadings([20.0, 21.5, 30.0], [0.0, 0.0, np.pi / 2], knots=[20, 21, 22], sigma_x=[0.1, 0.2, 0.3], sigma_y=[1, 2, 3])
    assert L.shape == (3, 2, 6)
    assert np.allclose(L[0, :, 0], [0.1, 0]) and np.allclose(L[0, :, 3], [0, 1])
    assert np.allclose(L[1, 0, 1:3], [0.1, 0.15])                 # hat interpolation at 21.5
    assert np.allclose(L[2, :, 2], [0, 0.3]) and np.allclose(L[2, :, 5], [-3, 0])   # clamped + rotated 90 deg
