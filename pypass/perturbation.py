"""Forward-model PSF perturbation (replacement for the drizzle accumulator).

The library PSF is stored as samples P[m, n] on a psf_scale x oversampled grid; the fit evaluates
it through cubic B-spline coefficients c = spline_filter(P) with the 4x4 stencil of
``_jax_kernel.eval_psf_on_tile``.  ``measure_psf_perturbation`` estimated a correction by
drizzling residual pixel values onto the grid at each star's fitted phase, smoothing, and adding
the result to P.  Estimating in the sample domain and applying through the spline operator is
only consistent for smooth structure; the stamps are placed at positions that already carry the
pixel-phase bias (so the correction inherits it); and outliers are rejected per star, not per
pixel.  Feeding such a correction back was seen to AMPLIFY pixel-phase patterns (user, 2026-09-23).

Here the correction is solved for directly through the operator the fit uses:

    resid[s, p]  =  f_s * sum_k B_k(u_sp, v_sp) dc_k             the coefficient perturbation dc
                  + df_s * P(u_sp, v_sp)                          per-star flux nuisance
                  + f_s * (ddx_s * dP/dx + ddy_s * dP/dy)         per-star position nuisance
                  + b_s                                           per-star pedestal
                  + noise,   weight 1/(var + (eps f P)^2), Huber-reweighted (IRLS)

with a smoothness (Laplacian) + ridge prior on dc, solved as one sparse least-squares problem
(scipy LSQR).  dc is converted back to sample-domain dP by evaluating the spline at the grid
nodes (exactly the inverse of spline_filter for an interior perturbation), so
``psf_cube + dP`` prefiltered gives ``c + dc``: what was fitted is what gets applied.  Finally the
flux-normalisation and first-moment content is projected out (dP <- dP - a P - bx dP/dx - by dP/dy)
so the correction cannot change zero points or centroids; those belong to the alignment and
the GDC.  The per-star position nuisances are what stop the phase-bias feedback: a stamp that
sits 5 mpx off no longer writes a dipole into dc.

Inputs are the on-disk products of one image: catalog rows (x, y, flux, sky, chip_ext, quality
flags), the residual FITS (SCI/VAR/MASK per chip) and the PSF cube / grid used for the fit.
"""
import numpy as np
from scipy import sparse
from scipy.ndimage import spline_filter
from scipy.sparse.linalg import lsqr

from ._jax_kernel import _bspline3_weights, _bspline3_dweights


def coefficient_operator(u, v, half, scale, K_side, k0):
    """Sparse rows of the B-spline evaluation operator for pixel offsets (u, v) [det px, pixel
    minus star], restricted to coefficient nodes k0 <= i,j < k0 + K_side of the full grid.
    Returns (rows, cols, vals, dvals_x, dvals_y) in COO form (n_pix*16 entries), where cols index
    the restricted node set; entries outside it are dropped (must be zero-padded elsewhere)."""
    xt = half + u * scale; yt = half + v * scale
    ix = np.floor(xt).astype(np.int64); iy = np.floor(yt).astype(np.int64)
    tx = xt - ix; ty = yt - iy
    kv = np.array([-1, 0, 1, 2])
    ixg = ix[:, None] + kv[None, :]; iyg = iy[:, None] + kv[None, :]           # (n,4)
    wx, wy = _bspline3_weights(tx), _bspline3_weights(ty)                     # (n,4)
    dwx, dwy = _bspline3_dweights(tx), _bspline3_dweights(ty)
    # full 4x4 outer products
    W = wy[:, :, None] * wx[:, None, :]                                       # (n,4,4) [iy, ix]
    DWx = wy[:, :, None] * dwx[:, None, :] * (-scale)                         # dP/dx_star
    DWy = dwy[:, :, None] * wx[:, None, :] * (-scale)
    I = iyg[:, :, None] - k0; J = ixg[:, None, :] - k0
    I = np.broadcast_to(I, W.shape); J = np.broadcast_to(J, W.shape)
    ok = (I >= 0) & (I < K_side) & (J >= 0) & (J < K_side)
    rows = np.broadcast_to(np.arange(len(u))[:, None, None], W.shape)
    cols = I * K_side + J
    return rows[ok], cols[ok], W[ok], DWx[ok], DWy[ok]


def coeffs_to_samples(dc_full):
    """Sample-domain values of the spline whose coefficients are dc_full (t=0 weights 1/6,4/6,1/6):
    exact inverse of spline_filter for perturbations vanishing at the array edge."""
    k = np.array([1.0, 4.0, 1.0]) / 6.0
    out = np.apply_along_axis(lambda a: np.convolve(a, k, mode='same'), 0, dc_full)
    out = np.apply_along_axis(lambda a: np.convolve(a, k, mode='same'), 1, out)
    return out


def fit_perturbation(stars, psf_local, psf_scale, hw_pert=5, eps=0.02, huber=2.5, n_irls=3,
                     lam_smooth=1.0, lam_ridge=0.02, sigma_ped=2.0, pin_moments=True, verbose=True):
    """Solve for the sample-domain PSF correction dP (same shape as the PSF array).

    stars : list of dicts with keys u, v (pixel offsets from the star, arrays), r (LEAVE-ONE-OUT
            stamp values: residual image with this star's own model f*P added back, minus the
            star's fitted sky; a remaining sky error is absorbed by the pedestal nuisance), var
            (pixel variance), flux (fitted flux), P, dPdx, dPdy (model PSF and gradients at the
            pixels, evaluated as in the fit).  The fitted quantity is r - flux * P.
    psf_local : the (sample-domain) PSF array used for these stars (central grid model is fine
            for the constraint projections).
    lam_smooth : weight of the discrete-Laplacian penalty on dc (in units of the data weights
            after normalisation by the median pixel weight); lam_ridge likewise for |dc|^2.
    """
    n_side = psf_local.shape[0]; half = n_side // 2; scale = int(psf_scale)
    R = (hw_pert + 1) * scale + 2                     # node radius covered by the pixels' stencils
    k0 = half - R; K_side = 2 * R + 1; K = K_side * K_side
    S = len(stars)
    # ---- assemble the sparse design matrix ----
    rows_l, cols_l, vals_l, rhs_l, w_l, star_of_row = [], [], [], [], [], []
    row0 = 0
    for s, st in enumerate(stars):
        n = len(st['u'])
        rr, cc, W, DWx, DWy = coefficient_operator(st['u'], st['v'], half, scale, K_side, k0)
        f = float(st['flux'])
        rows_l.append(row0 + rr); cols_l.append(cc); vals_l.append(f * W)
        # nuisance columns: K + 4*s + {0: df (P), 1: ddx (f dP/dx), 2: ddy (f dP/dy), 3: pedestal}
        Pmod = st['P']
        rows_l.append(row0 + np.arange(n)); cols_l.append(np.full(n, K + 4 * s + 0)); vals_l.append(Pmod)
        rows_l.append(row0 + np.arange(n)); cols_l.append(np.full(n, K + 4 * s + 1)); vals_l.append(f * st['dPdx'])
        rows_l.append(row0 + np.arange(n)); cols_l.append(np.full(n, K + 4 * s + 2)); vals_l.append(f * st['dPdy'])
        rows_l.append(row0 + np.arange(n)); cols_l.append(np.full(n, K + 4 * s + 3)); vals_l.append(np.ones(n))
        rhs_l.append(st['r'] - f * Pmod)                 # residual of the current model
        w_l.append(1.0 / np.maximum(st['var'] + (eps * f * np.maximum(Pmod, 0)) ** 2, 1e-10))
        star_of_row.append(np.full(n, s)); row0 += n
    rows = np.concatenate(rows_l); cols = np.concatenate(cols_l); vals = np.concatenate(vals_l)
    b = np.concatenate(rhs_l); w = np.concatenate(w_l); N = row0
    A = sparse.csr_matrix((vals, (rows, cols)), shape=(N, K + 4 * S))
    wmed = np.median(w)
    # ---- prior rows on dc: Laplacian smoothness + ridge (scaled to the data weights) ----
    idx = np.arange(K).reshape(K_side, K_side)
    lap_r, lap_c, lap_v = [], [], []
    rid = 0
    for i in range(1, K_side - 1):
        for j in range(1, K_side - 1):
            lap_r += [rid] * 5; lap_c += [idx[i, j], idx[i - 1, j], idx[i + 1, j], idx[i, j - 1], idx[i, j + 1]]
            lap_v += [4.0, -1.0, -1.0, -1.0, -1.0]; rid += 1
    Lap = sparse.csr_matrix((lap_v, (lap_r, lap_c)), shape=(rid, K + 4 * S))
    Rid = sparse.csr_matrix((np.ones(K), (np.arange(K), np.arange(K))), shape=(K, K + 4 * S))
    # magnitudes: data term ~ sum w r^2 with r ~ 1e-3 f; prior rows are in coefficient units
    # (fraction of flux).  Scale priors by sqrt(wmed) * median flux so lam ~ 1 is 'one pixel of
    # noise per node'.
    fmed = np.median([st['flux'] for st in stars])
    sp = np.sqrt(wmed) * fmed
    # Gauge fixing.  dc = a*c is exactly degenerate with df_s = a*f_s, and a dipole in dc with a
    # common shift of all ddx/ddy: pin the MEANS of the nuisances (df/f, ddx, ddy) to zero so
    # the shared part lives in dc, where project_moments removes it at the end.  A constant in
    # dP (x flux) is nearly degenerate with the pedestals for stars of similar flux: give each
    # pedestal a Gaussian prior of width sigma_ped around zero (the residual carries the fitted
    # sky, so with the sky prior in the fit the pedestal should be small).
    fl = np.array([st['flux'] for st in stars])
    g_rows = [np.zeros(S, int), np.ones(S, int), np.full(S, 2)]
    g_cols = [K + 4 * np.arange(S) + 0, K + 4 * np.arange(S) + 1, K + 4 * np.arange(S) + 2]
    g_vals = [1.0 / (S * fl), np.full(S, 1.0 / S), np.full(S, 1.0 / S)]
    Gauge = sparse.csr_matrix((np.concatenate(g_vals), (np.concatenate(g_rows), np.concatenate(g_cols))), shape=(3, K + 4 * S))
    Ped = sparse.csr_matrix((np.full(S, 1.0 / sigma_ped), (np.arange(S), K + 4 * np.arange(S) + 3)), shape=(S, K + 4 * S))
    prior = sparse.vstack([np.sqrt(lam_smooth) * sp * Lap, np.sqrt(lam_ridge) * sp * Rid, 1e3 * sp * Gauge, Ped]).tocsr()
    zeros_p = np.zeros(prior.shape[0])
    # ---- IRLS (Huber) with column scaling (nuisance columns are O(1), dc columns O(f)) ----
    wr = np.ones(N)
    x = None
    for it in range(n_irls):
        sw = np.sqrt(w * wr)
        Aw = sparse.diags(sw) @ A
        M = sparse.vstack([Aw, prior]).tocsr()
        cn = np.sqrt(np.asarray(M.multiply(M).sum(axis=0)).ravel()); cn = np.where(cn > 0, cn, 1.0)
        Ms = M @ sparse.diags(1.0 / cn)
        rhs = np.concatenate([sw * b, zeros_p])
        sol = lsqr(Ms, rhs, atol=1e-10, btol=1e-10, iter_lim=6000, x0=(x * cn if x is not None else None))
        x = sol[0] / cn
        res = (b - A @ x) * np.sqrt(w)                # standardised residuals
        wr = np.where(np.abs(res) <= huber, 1.0, huber / np.maximum(np.abs(res), 1e-12))
        if verbose:
            print(f'    IRLS {it+1}: lsqr iters {sol[2]}, standardised resid rms {np.sqrt(np.mean(res**2)):.3f}, '
                  f'downweighted {np.mean(wr < 1)*100:.1f}% of pixels, |dc| rms {np.sqrt(np.mean(x[:K]**2)):.2e}', flush=True)
    dc = np.zeros((n_side, n_side)); dc[k0:k0 + K_side, k0:k0 + K_side] = x[:K].reshape(K_side, K_side)
    dP = coeffs_to_samples(dc)
    nuis = x[K:].reshape(S, 4)
    info = dict(n_pix=N, n_stars=S, nuisance=nuis, wr=wr, K_side=K_side)
    if pin_moments:
        dP, info['pinned'] = project_moments(dP, psf_local, scale)
    return dP, info


def project_moments(dP, P, scale):
    """Remove the flux-normalisation and centroid content: dP -> dP - a P - bx dP/dx - by dP/dy,
    with (a, bx, by) from a least-squares fit over the PSF array.  Returns (dP', (a, bx, by))."""
    gy, gx = np.gradient(P)   # per grid step; direction/scale irrelevant for a projection
    B = np.column_stack([P.ravel(), gx.ravel(), gy.ravel()])
    coef, *_ = np.linalg.lstsq(B, dP.ravel(), rcond=None)
    return dP - (B @ coef).reshape(dP.shape), coef


def stars_from_products(cat, residual_hdul, psf_cube, xs, ys, psf_scale, hw_pert=5, flux_min=300.0,
                        flux_max=None, qfit_max=None, chi2_max=5.0, isolation=None, max_stars=None,
                        chip_yoff=None, rng=None):
    """Build the per-star inputs from an image's catalog + residual FITS.  The residual has every
    star's model subtracted; each star's OWN model is added back into its stamp (leave-one-out),
    exactly as measure_psf_perturbation does, and the PSF/gradients at the pixels come from the
    same spline evaluation of the same spatially-blended coefficients pypass fitted with."""
    from .core import interpolate_psf
    from ._jax_kernel import _bspline3_weights as _w, _bspline3_dweights as _dw
    rng = rng or np.random.default_rng(0)
    coeff_cube = np.array([spline_filter(p, order=3, output=np.float64) for p in psf_cube])
    n_side = psf_cube.shape[-1]; half = n_side // 2; scale = int(psf_scale)
    # Select for being STELLAR, not for being bright: qfit is sum|res|/sum|signal| and is set by
    # photon noise for faint stars, so a fixed qfit cut is a flux cut in disguise and would
    # remove exactly the stars that carry the CTE / magnitude-dependent terms.  Use pypass's
    # magnitude-locus classifier (is_star_candidate) instead; the fit's per-pixel weights and the
    # Huber loss give faint stars their proper (small) weight.
    star = (np.asarray(cat['is_star_candidate']).astype(bool) if 'is_star_candidate' in cat.dtype.names
            else np.ones(len(cat), bool))
    if qfit_max is not None:
        star &= cat['qfit'] < qfit_max
    good = (star & (cat['flux'] >= flux_min) & (cat['chi2'] < chi2_max) & (cat['converged'] != 0) & (cat['n_sat'] == 0))
    if flux_max is not None:
        good &= cat['flux'] < flux_max
    if isolation is not None:
        good &= np.asarray(cat['dist_nearest'], float) > isolation
    idx = np.flatnonzero(good)
    if max_stars is not None and len(idx) > max_stars:
        idx = rng.choice(idx, max_stars, replace=False)
    stars = []
    hp = hw_pert
    gy, gx = np.mgrid[-hp:hp + 1, -hp:hp + 1]
    for i in idx:
        r = cat[i]; ext = int(r['chip_ext'])
        try:
            sci = residual_hdul[f'SCI{ext}'].data; var = residual_hdul[f'VAR{ext}'].data; msk = residual_hdul[f'MASK{ext}'].data
        except KeyError:
            continue
        yoff = (chip_yoff or {}).get(ext, 2048.0 if ext == 4 else 0.0)
        x, y = float(r['x']), float(r['y']) - yoff
        ix, iy = int(round(x)), int(round(y))
        if not (hp <= ix < sci.shape[1] - hp and hp <= iy < sci.shape[0] - hp):
            continue
        sl = (slice(iy - hp, iy + hp + 1), slice(ix - hp, ix + hp + 1))
        m = (msk[sl] == 3) & np.isfinite(sci[sl]) & (var[sl] > 0)
        if m.sum() < 0.7 * m.size:
            continue
        u = (ix + gx - x).ravel()[m.ravel()]; v = (iy + gy - y).ravel()[m.ravel()]
        # model PSF and gradients at the pixels from the blended coefficients (same as the fit)
        cl = interpolate_psf(coeff_cube, xs, ys, float(r['x']), float(r['y']))
        xt = half + u * scale; yt = half + v * scale
        ixg = np.floor(xt).astype(int); iyg = np.floor(yt).astype(int); tx = xt - ixg; ty = yt - iyg
        kv = np.array([-1, 0, 1, 2])
        C = cl[np.clip(iyg[:, None] + kv, 0, n_side - 1)[:, :, None], np.clip(ixg[:, None] + kv, 0, n_side - 1)[:, None, :]]
        wx, wy, dwx, dwy = _w(tx), _w(ty), _dw(tx), _dw(ty)
        P = np.einsum('pi,pij,pj->p', wy, C, wx)
        dPdx = np.einsum('pi,pij,pj->p', wy, C, dwx) * (-scale); dPdy = np.einsum('pi,pij,pj->p', dwy, C, wx) * (-scale)
        f = float(r['flux'])
        stars.append(dict(u=u, v=v, r=sci[sl].ravel()[m.ravel()] + f * P - float(r['sky']), var=var[sl].ravel()[m.ravel()],
                          flux=f, P=P, dPdx=dPdx, dPdy=dPdy, x=float(r['x']), y=float(r['y']), ext=ext))
    return stars
