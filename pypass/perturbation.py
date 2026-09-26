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
                     lam_smooth=1.0, lam_ridge=0.02, sigma_ped=2.0, pin_moments=True, taper=True,
                     phase_gauge=False, phase_bins=6, gauge_weight=30.0, atol=1e-8, iter_lim=6000, verbose=True):
    """phase_gauge : constrain the per-star position nuisances to average to zero within each
    pixel-phase bin (stars must carry 'phx', 'phy' = x mod 1, y mod 1).  Without it the
    nuisances absorb the phase-dependent centroid bias b(phi) and the correction is never asked
    to remove it (the corrected PSF then centroids WORSE: Leo_I pair tests 2026-09-24); with it
    the phase-dependent dipole must be explained by the PSF's sub-pixel structure, which is
    Anderson's ePSF self-consistency condition."""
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
    # Node radius: pixels reach |u| <= hw_pert + 0.5, whose 4-node stencils touch nodes out to
    # (hw_pert + 0.5) * scale + 2.  Nodes beyond that have no data and were held only by the
    # weak prior -> a ring of large values at the window edge (seen 2026-09-24); exclude them.
    R = int(np.ceil((hw_pert + 0.5) * scale)) + 2
    # cap at the PSF array: a 12-px wing window reaches 2 nodes past a 101x101 (+-12.5 px) array;
    # stencil entries beyond it are dropped by coefficient_operator (the PSF is ~1e-5/px there)
    R = min(R, half)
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
    if phase_gauge and all('phx' in st for st in stars):
        phx = np.array([st['phx'] for st in stars]) % 1.0; phy = np.array([st['phy'] for st in stars]) % 1.0
        bidx = np.minimum((phx * phase_bins).astype(int), phase_bins - 1) * phase_bins + np.minimum((phy * phase_bins).astype(int), phase_bins - 1)
        row = 3
        for bi in np.unique(bidx):
            m = np.flatnonzero(bidx == bi)
            if len(m) < 20:
                continue
            for comp in (1, 2):
                g_rows.append(np.full(len(m), row)); g_cols.append(K + 4 * m + comp); g_vals.append(np.full(len(m), 1.0 / len(m))); row += 1
        n_gauge = row
    else:
        n_gauge = 3
    Gauge = sparse.csr_matrix((np.concatenate(g_vals), (np.concatenate(g_rows), np.concatenate(g_cols))), shape=(n_gauge, K + 4 * S))
    Ped = sparse.csr_matrix((np.full(S, 1.0 / sigma_ped), (np.arange(S), K + 4 * np.arange(S) + 3)), shape=(S, K + 4 * S))
    # gauge_weight: 1e3 makes the gauge exact but costs ~15x more LSQR iterations (profiled
    # 2026-09-25: 12,400 iterations, 785 s per image); the gauge only has to dominate the data
    # pull on a bin MEAN, which a much smaller weight already does
    prior = sparse.vstack([np.sqrt(lam_smooth) * sp * Lap, np.sqrt(lam_ridge) * sp * Rid, gauge_weight * sp * Gauge, Ped]).tocsr()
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
        sol = lsqr(Ms, rhs, atol=atol, btol=atol, iter_lim=iter_lim, x0=(x * cn if x is not None else None))
        x = sol[0] / cn
        res = (b - A @ x) * np.sqrt(w)                # standardised residuals
        wr = np.where(np.abs(res) <= huber, 1.0, huber / np.maximum(np.abs(res), 1e-12))
        if verbose:
            print(f'    IRLS {it+1}: lsqr iters {sol[2]}, standardised resid rms {np.sqrt(np.mean(res**2)):.3f}, '
                  f'downweighted {np.mean(wr < 1)*100:.1f}% of pixels, |dc| rms {np.sqrt(np.mean(x[:K]**2)):.2e}', flush=True)
    dc = np.zeros((n_side, n_side)); dc[k0:k0 + K_side, k0:k0 + K_side] = x[:K].reshape(K_side, K_side)
    dP = coeffs_to_samples(dc)
    if taper:
        # smooth cosine taper of the SAMPLE-domain correction from r = hw_pert - 1 (full) to
        # r = hw_pert + 0.5 px (zero): the outermost nodes are constrained by few pixels and the
        # PSF there is < 1e-4/px, so a correction beyond the window is noise by construction
        gy, gx = np.mgrid[:n_side, :n_side]; rpx = np.hypot(gx - half, gy - half) / scale
        r0, r1 = hw_pert - 1.0, hw_pert + 0.5
        tw = np.where(rpx <= r0, 1.0, np.where(rpx >= r1, 0.0, 0.5 * (1 + np.cos(np.pi * (rpx - r0) / (r1 - r0)))))
        dP = dP * tw
    nuis = x[K:].reshape(S, 4)
    # per-pixel residuals before/after the correction, normalised by the star's flux, with the
    # star's (u, v): lets the caller show what the correction explains
    fl_row = np.concatenate([np.full(len(st['u']), st['flux']) for st in stars])
    u_all = np.concatenate([st['u'] for st in stars]); v_all = np.concatenate([st['v'] for st in stars])
    x_nuis = x.copy(); x_nuis[:K] = 0.0
    info = dict(n_pix=N, n_stars=S, nuisance=nuis, wr=wr, K_side=K_side, u=u_all, v=v_all, w=w * wr, lsqr_iters=int(sol[2]),
                resid_before=(b - A @ x_nuis) / fl_row, resid_after=(b - A @ x) / fl_row,
                std_resid_rms=float(np.sqrt(np.mean(((b - A @ x) * np.sqrt(w)) ** 2))))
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
                          flux=f, P=P, dPdx=dPdx, dPdy=dPdy, x=float(r['x']), y=float(r['y']), ext=ext,
                          phx=float(r['x']) % 1.0, phy=float(r['y']) % 1.0))
    return stars


def _phase_bin_shift(stars, nuis, nb=6):
    """rms over populated pixel-phase bins of the mean position nuisance (mpx): 0 when the phase
    gauge is satisfied, i.e. the correction carries the phase-dependent centroid content"""
    if not all('phx' in st for st in stars):
        return None
    phx = np.array([st['phx'] for st in stars]) % 1.0; phy = np.array([st['phy'] for st in stars]) % 1.0
    b = np.minimum((phx * nb).astype(int), nb - 1) * nb + np.minimum((phy * nb).astype(int), nb - 1)
    cnt = np.bincount(b, minlength=nb * nb); ok = cnt >= 15
    mx = np.bincount(b, weights=nuis[:, 1], minlength=nb * nb) / np.maximum(cnt, 1); my = np.bincount(b, weights=nuis[:, 2], minlength=nb * nb) / np.maximum(cnt, 1)
    return float(np.sqrt(np.mean((mx[ok] ** 2 + my[ok] ** 2) / 2))) * 1e3 if ok.any() else None


def measure_perturbation_fm(records, residuals_by_chip, var_by_chip, masks_by_chip, psf_cube, xs, ys, psf_scale,
                            hw_pert=5, eps=0.02, flux_min=300.0, max_stars=8000, isolation=6.0, lam_smooth=1.0,
                            lam_ridge=0.02, rng_seed=0, phase_gauge=False, annulus_sky=True,
                            sky_inner=4, sky_outer=8, gauge_weight=30.0, atol=1e-8, iter_lim=6000, verbose=False,
                            min_stars=20, stars_only=False):
    """stars_only=True returns (stars, cand_used) after building the leave-one-out stamps (with the
    annulus sky) instead of fitting -- for the joint cross-image wing fit (sparse images, a few
    Gaia-confirmed stars each)."""
    """Drop-in replacement for diagnostics.measure_psf_perturbation built on fit_perturbation.

    records : StarRecords in CHIP-LOCAL coordinates with attribute _chip_ext (as the per-image
              wrapper prepares them); residuals_by_chip / var_by_chip / masks_by_chip : dict by
              sci_ext of the all-stars-subtracted residual, its variance image and the DQ mask
              (True = bad).  Returns dict(delta_psf (sample domain, moments pinned), n_stars,
              n_pix, profiles, maps, nuisance summary, info).
    """
    from .core import interpolate_psf
    from ._jax_kernel import _bspline3_weights as _w, _bspline3_dweights as _dw
    rng = np.random.default_rng(rng_seed)
    coeff_cube = np.array([spline_filter(p, order=3, output=np.float64) for p in psf_cube])
    n_side = psf_cube.shape[-1]; half = n_side // 2; scale = int(psf_scale)
    hp = hw_pert; gy, gx = np.mgrid[-hp:hp + 1, -hp:hp + 1]
    cand = [r for r in records if np.isfinite(r.flux) and r.flux >= flux_min and getattr(r, 'converged', True)
            and getattr(r, 'n_sat', 0) == 0 and getattr(r, 'is_star_candidate', True) and r.chi2 < 5.0
            and (isolation is None or getattr(r, 'dist_nearest', np.inf) > isolation)]
    if max_stars is not None and len(cand) > max_stars:
        cand = [cand[i] for i in rng.choice(len(cand), max_stars, replace=False)]
    stars = []; cand_used = []
    for r in cand:
        ext = getattr(r, '_chip_ext', None)
        if ext not in residuals_by_chip:
            continue
        sci = residuals_by_chip[ext]; var = var_by_chip.get(ext) if var_by_chip else None
        msk = masks_by_chip.get(ext) if masks_by_chip else None
        x, y = float(r.x), float(r.y); ix, iy = int(round(x)), int(round(y))
        if not (hp <= ix < sci.shape[1] - hp and hp <= iy < sci.shape[0] - hp):
            continue
        sl = (slice(iy - hp, iy + hp + 1), slice(ix - hp, ix + hp + 1))
        d = sci[sl]
        good = np.isfinite(d)
        if msk is not None:
            good &= ~msk[sl]
        if var is not None:
            v = var[sl]; good &= np.isfinite(v) & (v > 0)
        if good.sum() < 0.7 * good.size:
            continue
        u = (ix + gx - x).ravel()[good.ravel()]; vv = (iy + gy - y).ravel()[good.ravel()]
        cl = interpolate_psf(coeff_cube, xs, ys, x + getattr(r, '_x_offset', 0.0), y + getattr(r, '_y_offset', 0.0))
        xt = half + u * scale; yt = half + vv * scale
        ixg = np.floor(xt).astype(int); iyg = np.floor(yt).astype(int); tx = xt - ixg; ty = yt - iyg
        kv = np.array([-1, 0, 1, 2])
        C = cl[np.clip(iyg[:, None] + kv, 0, n_side - 1)[:, :, None], np.clip(ixg[:, None] + kv, 0, n_side - 1)[:, None, :]]
        wx, wy, dwx, dwy = _w(tx), _w(ty), _dw(tx), _dw(ty)
        P = np.einsum('pi,pij,pj->p', wy, C, wx)
        dPdx = np.einsum('pi,pij,pj->p', wy, C, dwx) * (-scale); dPdy = np.einsum('pi,pij,pj->p', dwy, C, wx) * (-scale)
        f = float(r.flux)
        varpix = (var[sl].ravel()[good.ravel()] if var is not None
                  else np.maximum(f * P, 0) + max(float(r.sky), 0.0) + 25.0)
        stars.append(dict(u=u, v=vv, r=d.ravel()[good.ravel()] + f * P - float(r.sky), var=varpix, flux=f, P=P, dPdx=dPdx, dPdy=dPdy,
                          phx=x % 1.0, phy=y % 1.0))
        cand_used.append(r)
    if len(stars) < min_stars:
        raise RuntimeError(f'measure_perturbation_fm: only {len(stars)} usable stars')
    if annulus_sky:
        # Re-measure each star's sky on the all-stars-subtracted residual annulus (median).  The
        # catalog sky of a free-sky fit can be off by +-100 e- for bright stars (flux-sky
        # degeneracy), far beyond the pedestal prior; the residual annulus is neighbour- and
        # wing-free, so this makes products from the current pipeline usable without a refit.
        from .core import estimate_sky_batch
        by_ext = {}
        for k, (r, st) in enumerate(zip(cand_used, stars)):
            by_ext.setdefault(r._chip_ext, []).append(k)
        for ext, ks in by_ext.items():
            xs_ = np.array([cand_used[k].x for k in ks]); ys_ = np.array([cand_used[k].y for k in ks])
            msk = masks_by_chip.get(ext) if masks_by_chip else None
            skv, _ = estimate_sky_batch(residuals_by_chip[ext], np.round(xs_).astype(int), np.round(ys_).astype(int), sky_inner, sky_outer, msk)
            for k, sv in zip(ks, skv):
                stars[k]['r'] = stars[k]['r'] + float(cand_used[k].sky) - float(sv)     # replace catalog sky by annulus sky
                stars[k]['sky_annulus'] = float(sv)
    if stars_only:
        return stars, cand_used
    P0 = psf_cube[len(psf_cube) // 2]
    dP, info = fit_perturbation(stars, P0, psf_scale, hw_pert=hp, eps=eps, lam_smooth=lam_smooth, lam_ridge=lam_ridge,
                                phase_gauge=phase_gauge, gauge_weight=gauge_weight, atol=atol, iter_lim=iter_lim, verbose=verbose)
    # radial profiles and uv maps
    yy, xx = np.mgrid[-8:9, -8:9]; rr = np.hypot(xx, yy); Pd = lambda A: A[half + yy * scale, half + xx * scale]
    bins = [(0, .5), (.5, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 4.5), (4.5, 5.5), (5.5, 6.5), (6.5, 8.5)]
    prof = lambda A: np.array([np.mean(Pd(A)[(rr >= p) & (rr < q)]) for p, q in bins])
    nb = 12; eg = np.linspace(-6, 6, nb + 1)
    iu = np.clip(np.searchsorted(eg, info['u']) - 1, 0, nb - 1); iv = np.clip(np.searchsorted(eg, info['v']) - 1, 0, nb - 1); idx = iu * nb + iv
    def uvmap(res):
        num = np.bincount(idx, weights=info['w'] * res, minlength=nb * nb); den = np.bincount(idx, weights=info['w'], minlength=nb * nb)
        with np.errstate(invalid='ignore', divide='ignore'):
            return (num / den).reshape(nb, nb)
    m_before, m_after = uvmap(info['resid_before']), uvmap(info['resid_after'])
    nu = info['nuisance']; fl = np.array([st['flux'] for st in stars])
    return dict(delta_psf=dP, n_stars=len(stars), n_pix=info['n_pix'], psf_center=P0,
                profile_bins=bins, profile_P=prof(P0), profile_dP=prof(dP),
                map_before=m_before, map_after=m_after, std_resid_rms=info['std_resid_rms'],
                nuisance=dict(dff_med=float(np.median(nu[:, 0] / fl)), dff_mad=float(1.4826 * np.median(np.abs(nu[:, 0] / fl - np.median(nu[:, 0] / fl)))),
                              ddx_med=float(np.median(nu[:, 1])), ddx_mad=float(1.4826 * np.median(np.abs(nu[:, 1] - np.median(nu[:, 1])))),
                              ddy_med=float(np.median(nu[:, 2])), ddy_mad=float(1.4826 * np.median(np.abs(nu[:, 2] - np.median(nu[:, 2])))),
                              ped_med=float(np.median(nu[:, 3])), ped_mad=float(1.4826 * np.median(np.abs(nu[:, 3] - np.median(nu[:, 3]))))),
                huber_frac=float(np.mean(info['wr'] < 1)), pinned=info.get('pinned'), eps=eps, hw_pert=hp, lsqr_iters=info['lsqr_iters'],
                phase_bin_shift_mpx=_phase_bin_shift(stars, info['nuisance']),
                lam_smooth=lam_smooth, lam_ridge=lam_ridge)


def plot_perturbation_fm(pert, cumulative_delta, psf_scale, output, title=''):
    """psf_perturbation.png replacement: this pass's correction per detector pixel, the cumulative
    correction as a fraction of the PSF, the star-pixel residual map before and after the
    correction, and the radial profiles."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    P0 = pert['psf_center']; n = P0.shape[0]; half = n // 2; s = int(psf_scale)
    yy, xx = np.mgrid[-8:9, -8:9]; Pd = lambda A: A[half + yy * s, half + xx * s]
    fig, axs = plt.subplots(2, 3, figsize=(15, 9))
    dpix = Pd(pert['delta_psf']) * 1e4
    v = np.nanpercentile(np.abs(dpix), 99) or 1.0
    im = axs[0, 0].imshow(dpix, origin='lower', extent=[-8.5, 8.5, -8.5, 8.5], cmap='RdBu_r', vmin=-v, vmax=v)
    axs[0, 0].set_title('this pass: dP per detector pixel (1e-4 of flux)'); fig.colorbar(im, ax=axs[0, 0], shrink=0.8)
    with np.errstate(invalid='ignore', divide='ignore'):
        frac = np.where(Pd(P0) > 1e-4, Pd(cumulative_delta) / Pd(P0), np.nan)
    im = axs[0, 1].imshow(frac, origin='lower', extent=[-8.5, 8.5, -8.5, 8.5], cmap='RdBu_r', vmin=-0.5, vmax=0.5)
    axs[0, 1].set_title('cumulative dP / P (where P > 1e-4)'); fig.colorbar(im, ax=axs[0, 1], shrink=0.8)
    r_c = [0.5 * (p + q) for p, q in pert['profile_bins']]
    ax = axs[0, 2]; ax.semilogy(r_c, np.abs(pert['profile_P']), 'k-', label='|P| model'); ax.semilogy(r_c, np.abs(pert['profile_dP']), 'r-', label='|dP| this pass')
    ax.set_xlabel('r (px)'); ax.set_ylabel('per detector pixel (fraction of flux)'); ax.legend(); ax.set_title('radial profiles')
    ax2 = ax.twinx(); ax2.plot(r_c, pert['profile_dP'] / np.where(pert['profile_P'] != 0, pert['profile_P'], np.nan), 'b--'); ax2.set_ylabel('dP / P', color='b')
    vm = np.nanpercentile(np.abs(pert['map_before'] * 1e4), 99) or 1.0
    for ax, m, lab in ((axs[1, 0], pert['map_before'], 'star residual map BEFORE (1e-4 of flux)'), (axs[1, 1], pert['map_after'], 'AFTER the correction')):
        im = ax.imshow(m.T * 1e4, origin='lower', extent=[-6, 6, -6, 6], cmap='RdBu_r', vmin=-vm, vmax=vm)
        ax.set_title(f"{lab}   rms {np.sqrt(np.nanmean(m**2))*1e4:.1f}"); fig.colorbar(im, ax=ax, shrink=0.8)
    nu = pert['nuisance']
    txt = (f"{pert['n_stars']} stars, {pert['n_pix']:,} pixels; hw_pert {pert['hw_pert']}, eps {pert['eps']}, lam {pert['lam_smooth']}/{pert['lam_ridge']}\n"
           f"standardised residual rms {pert['std_resid_rms']:.2f}; Huber-downweighted {pert['huber_frac']*100:.1f}% of pixels\n"
           f"nuisances: dF/F {nu['dff_med']:+.4f} (MAD {nu['dff_mad']:.4f}); dx {nu['ddx_med']*1e3:+.2f} mpx (MAD {nu['ddx_mad']*1e3:.1f}); "
           f"dy {nu['ddy_med']*1e3:+.2f} mpx (MAD {nu['ddy_mad']*1e3:.1f}); pedestal {nu['ped_med']:+.2f} e- (MAD {nu['ped_mad']:.2f})\n"
           f"dP/P at r=1,2,3,4 px: " + ', '.join(f"{a/b:+.2f}" for a, b in zip(pert['profile_dP'][1:5], pert['profile_P'][1:5]))
           + f"; pinned (a, bx, by) = {np.round(pert['pinned'], 4).tolist() if pert['pinned'] is not None else 'n/a'}")
    axs[1, 2].axis('off'); axs[1, 2].text(0.0, 0.95, txt, va='top', ha='left', fontsize=9, family='monospace', wrap=True)
    fig.suptitle(f'{title}  forward-model PSF perturbation', fontsize=12)
    fig.tight_layout(); fig.savefig(output, dpi=110); plt.close(fig)
