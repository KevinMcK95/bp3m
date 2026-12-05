"""Correlated Euclid VIS camera-error model (PROTOTYPE, 12-05; not wired into any default).

Held-out NEP tests (runs_1205_cal) found that the camera's dominant real error is a STATIC fine-scale focal-plane
residual (sd ~0.4 mas per axis, Gaussian correlation length ~40 arcsec, present in every CCD, achromatic, the same in
VIS_L and VIS_S) that the formal camera covariance (~0.03 mas) does not contain.  The production stores absorb it
in an independent per-detection floor plus a per-object factor (1 + f_star^2 / S_obj).  This module gives the
correlated alternative and an equivalent per-object factor that a store builder can apply without solver changes:

  Cov(e_i, e_j) = V_i delta_ij + s_ax^2 rho(d_ij) [same quadrant] + f^2 [same star, same Euclid visit]
  rho(d) = exp(-(d / ell)^2), d = focal-plane separation of the two detections (arcsec)

Star-mean variance (weights w = 1 / V):  S = sum_ij w_i w_j Cov_ij / (sum w)^2.
The equivalent per-object factor is fac = S_corr / S_indep, with S_indep = 1 / sum w: multiplying every detection's
V by fac reproduces S_corr for the inverse-variance star mean (it does NOT reproduce cross-star or
cross-epoch structure; that needs the full block, ``star_block``).

Low-rank global modes (``mode_loadings``): the magnitude-dependent faint terms (quadrant-common, focal-plane fixed)
enter as K shared N(0, 1) latents with per-detection loadings g_k(m) R(pa) e_ax, the same form as the
gdc-jackknife-cov GM modes (gm_dx_k / gm_dy_k), so the existing marginalisation can carry them.
"""
from __future__ import annotations

import numpy as np

__all__ = ['static_kernel', 'star_block', 'star_mean_variance', 'equivalent_factor', 'mode_loadings']


def static_kernel(fx, fy, quad, ell):
    """rho_ij = exp(-(d_ij/ell)^2) for detections in the same quadrant, 0 otherwise.  fx, fy and ell in the same units."""
    fx, fy, quad = np.asarray(fx, float), np.asarray(fy, float), np.asarray(quad)
    if ell <= 0:
        raise ValueError('ell must be > 0')
    d = np.hypot(fx[:, None] - fx[None], fy[:, None] - fy[None])
    return np.exp(-(d / ell) ** 2) * (quad[:, None] == quad[None])


def star_block(vxx, vyy, vxy, fx, fy, quad, visit, s_x, s_y, f, ell):
    """Full (2n x 2n) covariance of one star's n detections, ordered (x0, y0, x1, y1, ...)."""
    vxx, vyy, vxy = (np.asarray(a, float) for a in (vxx, vyy, vxy))
    n = len(vxx)
    V = np.zeros((2 * n, 2 * n))
    i = np.arange(n)
    V[2 * i, 2 * i], V[2 * i + 1, 2 * i + 1] = vxx, vyy
    V[2 * i, 2 * i + 1] = V[2 * i + 1, 2 * i] = vxy
    rho = static_kernel(fx, fy, quad, ell)
    sv = (np.asarray(visit)[:, None] == np.asarray(visit)[None]).astype(float)
    V[0::2, 0::2] += s_x * s_x * rho + f * f * sv
    V[1::2, 1::2] += s_y * s_y * rho + f * f * sv
    return V


def star_mean_variance(v, fx, fy, quad, visit, s, f, ell):
    """Per-axis star-mean variance with inverse-variance weights w = 1/v (v = independent per-detection variance)."""
    w = 1.0 / np.asarray(v, float)
    sw = w.sum()
    rho = static_kernel(fx, fy, quad, ell)
    sv = (np.asarray(visit)[:, None] == np.asarray(visit)[None]).astype(float)
    return 1.0 / sw + (s * s * (w @ rho @ w) + f * f * (w @ sv @ w)) / sw ** 2


def equivalent_factor(v, fx, fy, quad, visit, s, f, ell):
    """Per-object factor fac >= 1 with mean-variance(v * fac, independent) == star_mean_variance(...)."""
    w = 1.0 / np.asarray(v, float)
    return float(star_mean_variance(v, fx, fy, quad, visit, s, f, ell) * w.sum())


def mode_loadings(mag, pa_rad, knots, sigma_x, sigma_y):
    """Loadings (n, 2, K) of K = 2 * len(knots) global faint-term latents (hat basis in magnitude, one per focal-plane axis).

    sigma_x / sigma_y: per-knot prior sd (mas) of the focal-plane x / y term (from held-out residuals, not formal errors).
    Rotation focal plane -> sky (E, N) by the exposure position angle pa_rad (same convention as the store's R(q))."""
    mag = np.asarray(mag, float)
    knots = np.asarray(knots, float)
    K = len(knots)
    H = np.zeros((len(mag), K))
    m = np.clip(mag, knots[0], knots[-1])
    j = np.clip(np.searchsorted(knots, m) - 1, 0, K - 2)
    t = (m - knots[j]) / (knots[j + 1] - knots[j])
    H[np.arange(len(m)), j] = 1 - t
    H[np.arange(len(m)), j + 1] = t
    c, s_ = np.cos(np.asarray(pa_rad, float)), np.sin(np.asarray(pa_rad, float))
    L = np.zeros((len(mag), 2, 2 * K))
    for k in range(K):
        gx, gy = H[:, k] * sigma_x[k], H[:, k] * sigma_y[k]
        L[:, 0, k], L[:, 1, k] = c * gx, s_ * gx            # focal-plane x latent k
        L[:, 0, K + k], L[:, 1, K + k] = -s_ * gy, c * gy    # focal-plane y latent k
    return L
