"""
bp3m-pop-fit — Population proper motion fitting post-processor.

Called after the standard bp3m run finishes.  Reads the same inputs as bp3m
(FLC pipeline: Bayesian_PMs/ + Gaia/) and the bp3m alignment outputs
(r_hat, alpha, use_for_fit flags from BP3M_results/) to fit the cluster
population mean proper motion μ_pop and jointly refine the per-image alignment.

The data-loading section mirrors run_alignment.py exactly (same loader,
same split_ccd logic, same image-name set taken from BP3M_results/run_config.json).

Steps
-----
1. Load same data as bp3m; split ACS chips; filter to v1 image set.
2. Load bp3m r_hat and alpha values; apply bp3m use_for_fit flags.
3. Estimate initial μ_pop from sigma-clipped Gaia PMs; select initial members.
4. Phase 1 (μ-only): hold r fixed at bp3m values — avoids r–μ degeneracy.
5. Phase 2 (joint):  jointly refine r and μ_pop; iterate member selection.
6. Save results to {target}/BP3M_pop_fit_results/.
7. Plot per-visit residual maps (before / after) in plots/residuals/.

Member prior
------------
Members receive the cluster PM prior  N(μ_pop, σ_pm² I₂) and the LVD parallax
prior N(plx_pop, σ_plx_tot²) on top of their Gaia prior (5p or 2p).
Non-members retain the standard Gaia prior unchanged.

With --perspective (2026-11-04) the member PM prior mean is the exact rigid-body perspective field instead of a
constant: N(A_i μ_pop + μ_r b_i, σ_pm² I₂), where μ_pop is the PM at the system centre, A_i rotates the centre's
east/north frame into member i's (geometry only), b_i = (ê_i·r̂0, n̂_i·r̂0) and μ_r = v_los / (4.74 d).  The model stays
linear in μ_pop; μ_r is fixed at its literature value and its uncertainty (v_los and distance errors) is propagated
exactly into σ_μpop through the solve's own sensitivity dμ̂/dμ_r.

Usage
-----
    bp3m-pop-fit --name "Leo I" \\
        --sigma_pm 0.0075 --plx_pop 0.003873 --sigma_plx_tot 0.0001425 \\
        --mu_pop_prior_sigma 0.5
"""

from __future__ import annotations

from bp3m.gaia_release import subdir as _gaia_subdir   # 12-02: <field>/Gaia (DR3) or <field>/Gaia_dr4 (DR4)
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

# 11-19 ev11 (memprof_1119, opt-in, default OFF = byte-identical to ev10):
#   BP3M_MEMOPT=1       no held previous-phase / previous-iteration C_shared during a solve, diagonal (un)scaling of Lambda in place,
#                       K_all / CvT_K of the final posterior step built in star chunks (BP3M_KALL_CHUNK_GB, default 2) -- bit-identical
#   BP3M_MEMOPT_CHOL=1  the shared-system inverse by in-place Cholesky (bp3m.solver._chol_inv_inplace) instead of np.linalg.inv;
#                       changes results at the 1e-15 relative level; not positive definite -> that solve is recomputed with the LU path
_MEMOPT = os.environ.get('BP3M_MEMOPT') == '1'
_MEMOPT_CHOL = os.environ.get('BP3M_MEMOPT_CHOL') == '1'
_CHOL_OFF_ONCE = [False]
# 11-19 ev12 (opt-in, default OFF = byte-identical to ev11): BP3M_MEMOPT_LU=1 -> the shared-system inverse through numpy's own LAPACK dgesv
# in place (bp3m.solver._inv_inplace_nplapack; byte-identical to np.linalg.inv); BP3M_MEMOPT_CHOL=final -> Cholesky only in the final
# posterior pass (_CHOL_FINAL_PASS set around that one call)
_MEMOPT_LU = os.environ.get('BP3M_MEMOPT_LU') == '1'
_MEMOPT_CHOL_FINAL = os.environ.get('BP3M_MEMOPT_CHOL') == 'final'
_CHOL_FINAL_PASS = [False]
_LU_OFF_ONCE = [False]
_RELEASED = object()      # ev11 MEMOPT: stands for a released C_shared_joint where only 'is None' is asked afterwards


# ── Rigid-body perspective field for the member PM prior (--perspective, user 2026-11-04) ─────────────────────────
# None = the legacy constant member mean (every code path below is then unchanged).  Set by run_pop_fit for one run:
#   {'A': (n_stars, 2, 2), 'b': (n_stars, 2), 'mu_r': float [mas/yr], 'sigma_mu_r': float, 'meta': dict}
_PERSP: "dict | None" = None
_JPRIOR: "dict | None" = None   # 2026-11-07 (masked handoff M4.3): joint Gaussian prior over (mu_pop, z) from the modes file's popfit_mu_*
                                 # (P_mm replaces C_pop_prior_inv; P_mz / P_zz enter the shared solve below); set by --mu_pop_prior_from_modes
_MPRIOR: "dict | None" = None   # 2026-11-07 (user): per-star prior membership probability from the Gaia-only pop_fit (P_prior_dwarf =
                                 # P(dwarf | position, CMD, flags) BEFORE kinematics: no Gaia astrometry in it, so no double counting);
                                 # set once per run by --member_prior_csv; the selector fills 'p_post' (posterior P(member | PM)).
_K_PM = 4.740470463533348          # km/s per (mas/yr × kpc)
_RCUT: "dict | None" = None     # src_1116_rcut: {'ok': (n_stars,) bool r_ell <= max, ...} (BP3M_MEMBER_MAX_RELL_RH); None = no radius trim
_GONLY: "np.ndarray | None" = None   # src_1116_gonly: (n_stars,) bool, Gaia-only stars (no detection) -> eligible members (BP3M_GAIA_ONLY_STARS)


def _sky_frame(ra, dec):
    """Unit position r̂, east ê and north n̂ vectors (…, 3) for ICRS (ra, dec) in degrees."""
    a, d = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float))
    r = np.stack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)], -1)
    e = np.stack([-np.sin(a), np.cos(a), np.zeros_like(a)], -1)
    n = np.stack([-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)], -1)
    return r, e, n


def perspective_field(ra, dec, ra0, dec0):
    """Exact rigid-body perspective for members at (ra, dec) of a system centred on (ra0, dec0).

    A system translating rigidly with centre PM μ0 = (µα*, µδ) (east/north at the centre) and line-of-sight velocity
    v_los, all members at distance d, has 3-D velocity V = 4.74 d (µα* ê0 + µδ n̂0) + v_los r̂0.  Member i, in its own
    east/north frame, shows µ_i = (V·ê_i, V·n̂_i) / (4.74 d) = A_i μ0 + μ_r b_i with
        A_i = [[ê_i·ê0, ê_i·n̂0], [n̂_i·ê0, n̂_i·n̂0]]   (geometry only: no distance, no v_los)
        b_i = (ê_i·r̂0, n̂_i·r̂0),   μ_r = v_los / (4.74 d)  [mas/yr].
    To first order in the separation: A_i rotates μ0 by ~Δα sin δ (local-frame convergence) and μ_r b_i is the
    perspective contraction / expansion −μ_r ρ.  Same formulae as pop_fit disp_profile.perspective (LAB 2.43).
    Returns A (n, 2, 2), b (n, 2)."""
    r, e, n = _sky_frame(ra, dec)
    r0, e0, n0 = _sky_frame(ra0, dec0)
    A = np.stack([np.stack([e @ e0, e @ n0], -1), np.stack([n @ e0, n @ n0], -1)], -2)
    b = np.stack([e @ r0, n @ r0], -1)
    return A, b


def _pm_mean(mu, sidx):
    """(len(sidx), 2) member PM prior means for stars sidx: A_i μ + μ_r b_i with --perspective, else μ."""
    sidx = np.asarray(sidx, int)
    mu = np.asarray(mu, float)
    if _PERSP is None:
        return np.broadcast_to(mu, (len(sidx), 2)).copy()
    return np.einsum('nij,j->ni', _PERSP['A'][sidx], mu) + _PERSP['mu_r'] * _PERSP['b'][sidx]


def _pm_A(sidx):
    """(len(sidx), 2, 2) d(prior mean)/dμ for stars sidx (identity without --perspective)."""
    sidx = np.asarray(sidx, int)
    if _PERSP is None:
        return np.broadcast_to(np.eye(2), (len(sidx), 2, 2)).copy()
    return _PERSP['A'][sidx]


# ── Initial μ_pop estimate from Gaia catalog PMs ─────────────────────────────

def _estimate_mu_pop(
    gaia_catalog: pd.DataFrame,
    n_sigma: float = 3.0,
    n_iter: int = 10,
) -> np.ndarray:
    """Sigma-clipped mean of Gaia proper motions (5p/6p stars only)."""
    pmra  = gaia_catalog['pmra'].to_numpy(float)
    pmdec = gaia_catalog['pmdec'].to_numpy(float)
    finite = np.isfinite(pmra) & np.isfinite(pmdec)
    pmra, pmdec = pmra[finite], pmdec[finite]
    if len(pmra) < 5:
        print("  WARNING: fewer than 5 stars with finite Gaia PMs — using (0, 0)")
        return np.zeros(2)

    keep = np.ones(len(pmra), dtype=bool)
    for _ in range(n_iter):
        if keep.sum() < 5:
            break
        med_ra  = float(np.median(pmra[keep]))
        med_dec = float(np.median(pmdec[keep]))
        dra, ddec = pmra[keep] - med_ra, pmdec[keep] - med_dec
        sigma   = max(float(np.median(np.hypot(dra, ddec))) / 0.6745, 0.01)
        new_keep = np.hypot(pmra - med_ra, pmdec - med_dec) < n_sigma * sigma
        if new_keep.sum() == keep.sum():
            break
        keep = new_keep

    mu = np.array([float(np.mean(pmra[keep])), float(np.mean(pmdec[keep]))])
    print(f"  Initial μ_pop (Gaia σ-clip, n={keep.sum()}/{len(pmra)}): "
          f"({mu[0]:+.4f}, {mu[1]:+.4f}) mas/yr")
    return mu


def _estimate_mu_pop_v1(
    pmra: np.ndarray,
    pmdec: np.ndarray,
    n_sigma: float = 3.0,
    n_iter: int = 10,
    mu_init: np.ndarray | None = None,
) -> np.ndarray:
    """Sigma-clipped mean of v1 bp3m proper motions (finite values only).

    If mu_init is given it seeds the first clip iteration; the iterative
    sigma-clip then proceeds as normal from that starting point.
    """
    finite = np.isfinite(pmra) & np.isfinite(pmdec)
    pmra_f, pmdec_f = pmra[finite], pmdec[finite]
    if len(pmra_f) < 5:
        print("  WARNING: fewer than 5 stars with finite v1 PMs — using (0, 0)")
        return np.zeros(2)

    if mu_init is not None:
        c_ra, c_dec = float(mu_init[0]), float(mu_init[1])
        dists  = np.hypot(pmra_f - c_ra, pmdec_f - c_dec)
        sigma  = max(float(np.median(dists)) / 0.6745, 0.01)
        keep   = dists < n_sigma * sigma
        if keep.sum() < 5:
            keep = np.ones(len(pmra_f), dtype=bool)
    else:
        keep = np.ones(len(pmra_f), dtype=bool)
    for _ in range(n_iter):
        if keep.sum() < 5:
            break
        med_ra  = float(np.median(pmra_f[keep]))
        med_dec = float(np.median(pmdec_f[keep]))
        dra, ddec = pmra_f[keep] - med_ra, pmdec_f[keep] - med_dec
        sigma   = max(float(np.median(np.hypot(dra, ddec))) / 0.6745, 0.01)
        new_keep = np.hypot(pmra_f - med_ra, pmdec_f - med_dec) < n_sigma * sigma
        if new_keep.sum() == keep.sum():
            break
        keep = new_keep

    mu = np.array([float(np.mean(pmra_f[keep])), float(np.mean(pmdec_f[keep]))])
    print(f"  Bootstrap μ_pop (v1 σ-clip, n={keep.sum()}/{len(pmra_f)}): "
          f"({mu[0]:+.4f}, {mu[1]:+.4f}) mas/yr")
    return mu


# ── Member selection from posterior stellar astrometry ────────────────────────

_NOFB = os.environ.get('BP3M_POPFIT_NO_MEMBER_FALLBACK') == '1'   # src_1124_ev18: no all-stars membership fallback (see _select_members_from_a)
_CONDPLX: "dict | None" = None  # BP3M_MEMBER_COND_PLX=1 -> membership test on PMs CONDITIONED on plx = plx_pop_eff (11-13 condmem, ported 11-16)


def _select_members_from_a(
    a_arr: np.ndarray,
    mu_pop: np.ndarray,
    n_hst: np.ndarray,
    C_vT: np.ndarray,
    sigma_pm: float,
    sigma_clip: float = 3.0,
    min_members: int = 5,
    pm_sys_floor: float = 0.2,   # retained for call-site compatibility, not used
    max_sigma_free_pm: float = 1.0,
) -> np.ndarray:
    """Select members by 2D Mahalanobis distance from mu_pop.

    C_vT is expected to be the diffuse-prior (free) covariance so the
    population prior does not pull stars into apparent membership.

    C_total = C_vT[star, 2:4, 2:4] + sigma_pm² · I   (measurement + intrinsic dispersion)
    chi2    = Δμ^T C_total^{-1} Δμ
    Kept    ← chi2 < sigma_clip²  AND  RMS free PM sigma < max_sigma_free_pm

    The sigma constraint prevents stars dominated by the diffuse prior (2p stars with
    few HST epochs) from trivially passing chi2 — their C_free is so large that any
    PM is consistent with mu_pop, providing no real membership evidence.

    Only stars with ≥1 HST detection are eligible.
    """
    eidx = np.where(n_hst >= 1)[0]
    if _GONLY is not None:              # src_1116_gonly: Gaia-only stars (no detection, full Gaia prior) are eligible like every star
        eidx = np.where((n_hst >= 1) | _GONLY)[0]
    if _RCUT is not None:               # src_1116_rcut: bulk-PM member trim r_ell <= BP3M_MEMBER_MAX_RELL_RH (same rule for every star)
        eidx = eidx[_RCUT['ok'][eidx]]
    if len(eidx) < min_members and not _NOFB:
        return eidx

    # Exclude stars with degenerate posteriors (C_vT=0, a_arr=0) — these are
    # stars that were excluded from the active solve by fit_members_only and have
    # no meaningful posterior.  Their a_arr=0 can trivially satisfy chi2<threshold
    # if mu_pop is near zero in the solver's internal frame.
    _has_valid_posterior = (C_vT[eidx, 2, 2] > 0) | (C_vT[eidx, 3, 3] > 0)
    eidx = eidx[_has_valid_posterior]
    if len(eidx) < min_members and not _NOFB:
        return eidx
    if _NOFB and len(eidx) == 0:
        raise SystemExit('BP3M_POPFIT_NO_MEMBER_FALLBACK: no eligible star for membership')

    pmra  = a_arr[eidx, 2]
    pmdec = a_arr[eidx, 3]

    C_pm_raw = C_vT[eidx, 2:4, 2:4].copy()
    if _CONDPLX is not None:
        # 11-13 (src_1113_condmem; ported 11-16 into src_1116_condmem): evaluate the member hypothesis with the parallax at the population
        # value -- PM | plx = plx_pop_eff (Gaussian conditioning of the free posterior; + the population parallax spread sigma_plx_tot
        # through the PM-plx covariance).  HST+Euclid-only stars in single-epoch HST footprints were rejected by the marginal sigma cut.
        cxx = C_vT[eidx, 4, 4]; cpx = C_vT[eidx, 2:4, 4]; okc = np.isfinite(cxx) & (cxx > 0)
        g = np.where(okc[:, None], cpx / np.where(okc, cxx, 1.0)[:, None], 0.0)
        dplx = np.where(okc, _CONDPLX['plx'] - a_arr[eidx, 4], 0.0)
        pmra = pmra + g[:, 0] * dplx; pmdec = pmdec + g[:, 1] * dplx
        C_pm_raw = C_pm_raw - np.einsum('ni,nj->nij', g, cpx) * okc[:, None, None] + np.einsum('ni,nj->nij', g, g) * _CONDPLX['sig'] ** 2
    C_pm_sub = C_pm_raw.copy()                                         # (n, 2, 2)
    C_pm_sub[:, 0, 0] += sigma_pm ** 2
    C_pm_sub[:, 1, 1] += sigma_pm ** 2
    if _PERSP is None:
        delta_pm = np.column_stack([pmra - mu_pop[0], pmdec - mu_pop[1]])  # (n, 2)
    else:                                                                   # vs the member's own perspective mean
        delta_pm = np.column_stack([pmra, pmdec]) - _pm_mean(mu_pop, eidx)
    chi2 = np.einsum('ni,nij,nj->n', delta_pm, np.linalg.inv(C_pm_sub), delta_pm)

    # Require PM to be meaningfully constrained; stars where C_free_pm is dominated
    # by the diffuse prior trivially pass chi2 and provide no membership evidence.
    sig_free = np.sqrt(np.maximum(
        (C_pm_raw[:, 0, 0] + C_pm_raw[:, 1, 1]) / 2, 0))                  # conditioned when _CONDPLX is set
    well_constrained = sig_free < max_sigma_free_pm

    keep = np.isfinite(chi2) & (chi2 < sigma_clip ** 2) & well_constrained
    if _MPRIOR is not None:
        # --member_prior_csv: P(member | PM) = p N_mem / (p N_mem + (1 - p) N_bg) with p the pop_fit prior (position + CMD + flags),
        # N_mem the member PM likelihood (the chi2 above with its normalisation) and N_bg a robust Gaussian of the non-member-like
        # stars' free PMs (chi2 > sigma_clip^2) estimated here each call (floor sigma_bg).  Stars with a prior: member iff P > 0.5
        # (and the free-PM constraint above); stars without one follow --member_prior_missing: 'seed' (the chi2 rule), 'bar', or a number.
        p_all = _MPRIOR['p']; p = p_all[eidx].copy(); miss = ~np.isfinite(p)
        if isinstance(_MPRIOR['missing'], float):
            p[miss] = _MPRIOR['missing']; miss[:] = False
        p = np.clip(p, _MPRIOR['clip'], 1.0 - _MPRIOR['clip'])
        _nb = np.isfinite(chi2) & (chi2 > sigma_clip ** 2) & np.isfinite(pmra) & np.isfinite(pmdec)
        if _nb.sum() < 10:
            raise SystemExit(f'member prior: only {int(_nb.sum())} non-member-like stars to estimate the background PM density')
        _bm = np.array([np.median(pmra[_nb]), np.median(pmdec[_nb])])
        _bs = np.maximum(1.4826 * np.array([np.median(np.abs(pmra[_nb] - _bm[0])), np.median(np.abs(pmdec[_nb] - _bm[1]))]), _MPRIOR['bg_floor'])
        C_bg = C_vT[eidx, 2:4, 2:4].copy(); C_bg[:, 0, 0] += _bs[0] ** 2; C_bg[:, 1, 1] += _bs[1] ** 2
        d_bg = np.column_stack([pmra - _bm[0], pmdec - _bm[1]])
        chi2_bg = np.einsum('ni,nij,nj->n', d_bg, np.linalg.inv(C_bg), d_bg)
        logN_mem = -0.5 * chi2 - 0.5 * np.log(np.linalg.det(C_pm_sub))
        logN_bg = -0.5 * chi2_bg - 0.5 * np.log(np.linalg.det(C_bg))
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            logit = np.log(p) - np.log1p(-p) + logN_mem - logN_bg
            p_post = 1.0 / (1.0 + np.exp(-logit))
        keep_p = np.isfinite(p_post) & (p_post > 0.5) & well_constrained
        if _MPRIOR['missing'] == 'bar':
            keep_p &= ~miss
        elif _MPRIOR['missing'] == 'seed':
            keep_p = np.where(miss, keep, keep_p)
        keep = keep_p
        pp = np.full(len(p_all), np.nan); pp[eidx] = np.where(miss & (_MPRIOR['missing'] != 'bar'), np.nan, p_post); _MPRIOR['p_post'] = pp
        _MPRIOR['bg'] = dict(mean=[float(v) for v in _bm], sigma=[float(v) for v in _bs], n=int(_nb.sum()))
        _MPRIOR['n_decided'] = int((~miss).sum()); _MPRIOR['n_kept_prior'] = int((keep_p & ~miss).sum())
    if keep.sum() < min_members:
        if _NOFB:
            # 11-24 (src_1124_ev18, opt-in BP3M_POPFIT_NO_MEMBER_FALLBACK=1): NO fallback -- the members are the stars that pass (a UFD can
            # have < min_members); zero passing members is a hard error.  Off (default): every well-constrained star (the legacy rule, which
            # on Hor II admitted all 99 candidates within 4 r_h, mostly ~700 pc disk stars, and drove the parallax offset to +1.4 mas).
            print(f'    membership: {int(keep.sum())} stars pass (< min_members {min_members}); kept as they are (no fallback)')
            if keep.sum() == 0:
                raise SystemExit('BP3M_POPFIT_NO_MEMBER_FALLBACK: no star passes the membership test')
        else:
            keep = np.isfinite(chi2) & well_constrained

    return eidx[keep]


def _compute_free_stellar_posterior(
    a: np.ndarray,
    C_vT: np.ndarray,
    member_sidx: np.ndarray,
    sigma_pm: float,
    sigma_plx_tot: float,
    mu_pop: np.ndarray,
    plx_pop: float,
    C_VG_inv_per_star: np.ndarray,
) -> tuple:
    """Return (a_free, C_vT_free) with the population prior removed for member stars.

    The regular solve bakes in sigma_pm^{-2} for members, pulling a[member, 2:4]
    toward mu_pop regardless of what the data says.  Evaluating membership from
    that posterior means members can never be demoted.  This function undoes the
    population prior contribution so _select_members_from_a sees what Gaia + HST
    alone imply.

    For 2p stars (no Gaia PM), removing the population prior makes H_free
    rank-deficient in the PM/parallax directions.  We add back the same diffuse
    prior that _joint_solve_pop applies to 2p non-members (C_VG_inv_per_star),
    giving exactly the posterior those stars would have as non-members.
    """
    if len(member_sidx) == 0:
        return a, C_vT

    # Inactive members with no data of any kind have C_vT left at zero by
    # _joint_solve_pop (H_vv was singular).  They are excluded from membership
    # evaluation by _select_members_from_a (n_hst == 0) anyway.
    _has_cvT = np.diagonal(C_vT[member_sidx], axis1=1, axis2=2).any(axis=1)
    member_sidx = member_sidx[_has_cvT]
    if len(member_sidx) == 0:
        return a, C_vT

    sigma_pm_inv_sq  = sigma_pm ** -2
    sigma_plx_inv_sq = sigma_plx_tot ** -2

    a_free    = a.copy()
    C_vT_free = C_vT.copy()

    # H_vv = C_vT^{-1}; recover information vector h = H_vv @ a
    H_mem = np.linalg.inv(C_vT[member_sidx])
    h_mem = np.einsum('nij,nj->ni', H_mem, a[member_sidx])

    # Strip the population prior from the normal equations
    H_mem[:, 2, 2] -= sigma_pm_inv_sq
    H_mem[:, 3, 3] -= sigma_pm_inv_sq
    H_mem[:, 4, 4] -= sigma_plx_inv_sq
    if _PERSP is None:
        h_mem[:, 2] -= sigma_pm_inv_sq * mu_pop[0]
        h_mem[:, 3] -= sigma_pm_inv_sq * mu_pop[1]
    else:                                    # the prior mean the solve used: A_i mu_pop + mu_r b_i
        h_mem[:, 2:4] -= sigma_pm_inv_sq * _pm_mean(mu_pop, member_sidx)
    h_mem[:, 4]    -= sigma_plx_inv_sq * plx_pop

    # For 2p member stars, add the diffuse prior that non-members get
    # (_joint_solve_pop line 350-355).  These stars have no Gaia PM so
    # H_free would otherwise be rank-deficient in the PM/parallax directions.
    # The diffuse prior has zero mean so only H_mem (not h_mem) changes.
    needs_diffuse = C_VG_inv_per_star[member_sidx, 2] > 0
    if needs_diffuse.any():
        ndx = member_sidx[needs_diffuse]
        for _k in range(5):
            H_mem[needs_diffuse, _k, _k] += C_VG_inv_per_star[ndx, _k]

    C_vT_free[member_sidx] = np.linalg.inv(H_mem)
    a_free[member_sidx]    = np.einsum('nij,nj->ni', C_vT_free[member_sidx], h_mem)

    return a_free, C_vT_free


# ── Initial member selection from Gaia catalog PMs ───────────────────────────

def _select_initial_members(
    pmra: np.ndarray,
    pmdec: np.ndarray,
    sigma_pmra: np.ndarray,
    sigma_pmdec: np.ndarray,
    corr_pm: np.ndarray,
    mu_pop: np.ndarray,
    member_sigma_clip: float,
    sigma_pm: float,
    pm_sys_floor: float = 0.2,
) -> np.ndarray:
    """Select initial member candidates from BP3M v1 (or Gaia fallback) PMs.

    Per-star threshold = member_sigma_clip × geometric mean PM uncertainty,
    where the total covariance is the per-star PM covariance plus
    (sigma_pm² + pm_sys_floor²) on the diagonal.
    Geometric mean sigma = det(C_total)^(1/4).
    """
    extra   = sigma_pm ** 2 + pm_sys_floor ** 2
    # NaN sigma propagates to NaN threshold → star not selected (correct: unknown uncertainty)
    var_ra  = sigma_pmra  ** 2 + extra
    var_dec = sigma_pmdec ** 2 + extra
    cov_off = np.where(np.isfinite(sigma_pmra) & np.isfinite(sigma_pmdec),
                       np.where(np.isfinite(corr_pm), corr_pm, 0.0)
                       * sigma_pmra * sigma_pmdec, 0.0)

    det_C      = np.maximum(var_ra * var_dec - cov_off ** 2, 1e-30)
    geom_sigma = det_C ** 0.25   # sqrt(sigma_1 * sigma_2)

    finite = np.isfinite(pmra) & np.isfinite(pmdec)
    dist   = np.where(finite, np.hypot(pmra - mu_pop[0], pmdec - mu_pop[1]), np.inf)
    return np.where(dist < member_sigma_clip * geom_sigma)[0]


# ── Load bp3m outputs from BP3M_results ───────────────────────────────────────

def _load_bp3m_outputs(
    bp3m_dir: Path,
    image_names: list[str],
    nr: int,
    solver,
) -> np.ndarray:
    """
    Read r_hat and alpha from BP3M_results/image_transformations.csv.
    Also applies the v1 alpha inflation to solver._img_data[img]['C_hst'].
    Returns r_hat (n_images * nr,).
    """
    xform_path = bp3m_dir / 'image_transformations.csv'
    xdf = pd.read_csv(xform_path)
    img_to_row = {str(row['image_name']): row for _, row in xdf.iterrows()}

    r_hat = np.zeros(len(image_names) * nr)
    missing = []
    n_alpha_applied = 0

    for j_idx, img in enumerate(image_names):
        row = img_to_row.get(img)
        if row is None:
            missing.append(img)
            continue
        cs = j_idx * nr
        r_hat[cs + 0] = float(row['a'])
        r_hat[cs + 1] = float(row['b'])
        r_hat[cs + 2] = float(row['c'])
        r_hat[cs + 3] = float(row['d'])
        if nr > 4:
            # r_j[4] = (ra0_current - ra0_true)*3.6e6.  At ra0_current=ra0_orig,
            # ra0_true≈ra0_final, so r_j[4] = (ra0_orig - ra0_final)*3.6e6
            # = -delta_ra0_mas.  Negate the stored offset.
            r_hat[cs + 4] = -float(row.get('delta_ra0_mas',  0.0))
        if nr > 5:
            r_hat[cs + 5] = -float(row.get('delta_dec0_mas', 0.0))
        for k in range(6, nr):
            r_hat[cs + k] = float(row.get(f'r_{k}', 0.0))

        # Apply v1 alpha to C_hst (HST position uncertainty inflation)
        alpha = float(row.get('alpha', 1.0))
        d = solver._img_data.get(img)
        if d is not None and alpha != 1.0:
            d['alpha_applied'] = alpha
            d['C_hst'] = alpha ** 2 * d['C_hst_orig']
            n_alpha_applied += 1

    if missing:
        raise RuntimeError(
            f"{len(missing)} solver images missing from "
            f"BP3M_results/image_transformations.csv: {missing[:5]} ..."
        )
    print(f"  r_hat loaded ({len(image_names)} images, {nr} params each); "
          f"alpha applied to {n_alpha_applied} images")
    return r_hat


# ── Apply bp3m use_for_fit / use_for_astrom flags ─────────────────────────────

def _apply_bp3m_flags(
    bp3m_dir: Path,
    solver,
    image_names: list[str],
) -> None:
    """
    Override solver use_for_fit and use_for_astrom from BP3M_results.
    Matches stars by Gaia_id (int64) to avoid float roundtrip corruption.
    """
    _uff_path = bp3m_dir / 'use_for_fit.npz'
    _ufa_path = bp3m_dir / 'use_for_astrom.npz'
    _si_path  = bp3m_dir / 'star_indices.npz'
    _sa_path  = bp3m_dir / 'stellar_astrometry.csv'

    if not all(p.exists() for p in [_uff_path, _si_path, _sa_path]):
        print("  WARNING: use_for_fit.npz / stellar_astrometry.csv not found — "
              "using default quality-cut flags")
        return

    _uff = np.load(_uff_path)
    _ufa = np.load(_ufa_path) if _ufa_path.exists() else None
    _si  = np.load(_si_path)
    _sa  = pd.read_csv(_sa_path, dtype={'Gaia_id': np.int64})
    _bp3m_gids = _sa['Gaia_id'].to_numpy(np.int64)

    # Per-image sets of Gaia_ids that have use_for_fit / use_for_astrom = True in v1
    def _gid_set_from_npz(npz_file):
        out: dict[str, frozenset] = {}
        for _img in npz_file.files:
            _mask = npz_file[_img].astype(bool)
            if _img not in _si:
                out[_img] = frozenset()
                continue
            _sidx = _si[_img]
            _gids = _bp3m_gids[_sidx[_mask]]
            # g != 0 (not g > 0): master_v2 mode has synthetic NEGATIVE ids
            # for HST-only stars whose flags must survive this mapping.
            out[_img] = frozenset(int(g) for g in _gids if g != 0)
        return out

    fit_per_img   = _gid_set_from_npz(_uff)
    astrom_per_img = _gid_set_from_npz(_ufa) if _ufa is not None else fit_per_img

    # Build solver star_index → Gaia_id lookup
    _sol_gid = np.zeros(solver.n_stars, dtype=np.int64)
    for _gid, _idx in solver.star_id_to_idx.items():
        _sol_gid[int(_idx)] = np.int64(_gid)

    n_fit_det = 0; n_astrom_det = 0
    for img in image_names:
        d = solver._img_data.get(img)
        if d is None:
            continue
        sidx_j = d['sidx']
        gids_j = _sol_gid[sidx_j]
        fit_set    = fit_per_img.get(img, frozenset())
        astrom_set = astrom_per_img.get(img, frozenset())
        d['use_for_fit']    = np.array([int(g) in fit_set    for g in gids_j], dtype=bool)
        d['use_for_astrom'] = np.array([int(g) in astrom_set for g in gids_j], dtype=bool)
        n_fit_det   += int(d['use_for_fit'].sum())
        n_astrom_det += int(d['use_for_astrom'].sum())

    all_fit = set(); all_astrom = set()
    for img in image_names:
        d = solver._img_data.get(img)
        if d is None:
            continue
        gids_j = _sol_gid[d['sidx']]
        all_fit.update(int(g) for g in gids_j[d['use_for_fit']])
        all_astrom.update(int(g) for g in gids_j[d['use_for_astrom']])

    has_ufa = _ufa is not None
    print(f"  use_for_fit:    {len(all_fit)} unique stars, {n_fit_det} detections")
    print(f"  use_for_astrom: {len(all_astrom)} unique stars, {n_astrom_det} detections"
          + ("" if has_ufa else " (no use_for_astrom.npz — used use_for_fit)"))


def member_list_sha256(star_id_to_idx, member_sidx):
    """SHA-256 of the final member list (audit SH-3 item 3, 2026-12-23).

    The text hashed is the members' Gaia ids as decimal integers, sorted
    ascending, joined by a newline with no trailing newline.  Two fits used
    the same members if and only if these agree; --freeze_member_seed alone
    does not guarantee that, because the sigma clip can still remove stars.
    """
    import hashlib
    _idx_to_id = {int(i): int(g) for g, i in star_id_to_idx.items()}
    _ids = sorted(_idx_to_id[int(i)] for i in np.asarray(member_sidx, int).ravel())
    return hashlib.sha256('\n'.join(str(g) for g in _ids).encode()).hexdigest()


def _restrict_images(names, imgs, restrict_filters, restrict_instdet, restrict_images=None, exclude_images=None):
    """--restrict_filters / --restrict_instdet (same semantics as bp3m) / --restrict_images
    (a text file of image base names, one per line, '#' comments; chip suffixes _hi/_lo
    are matched on the base name).  Used for the per-exposure-set pop fits (10-23).
    exclude_images: exposure names to leave out (--exclude_images on the v1 data path; port of 3c0ca12, 12-29; the v2 path
    leaves them out in load_master_v2).  A name that is not among `names` is a hard error: a mistyped name would leave the
    image in the fit."""
    out = list(names)
    if restrict_filters:
        keep = {f.upper() for f in restrict_filters}
        out = [n for n in out if str(imgs[n].get('filter', '')).upper() in keep]
    if restrict_instdet:
        keep = {s.upper() for s in restrict_instdet}
        out = [n for n in out if (str(imgs[n].get('instrument', ''))
                                  + str(imgs[n].get('detector', ''))).upper() in keep]
    if restrict_images:
        keep = {ln.strip().split('_')[0] for ln in open(restrict_images)
                if ln.strip() and not ln.startswith('#')}
        out = [n for n in out if n.split('_')[0] in keep]
    if restrict_filters or restrict_instdet or restrict_images:
        print(f"  image restriction: {len(out)}/{len(names)} images kept "
              f"(filters={restrict_filters}, instdet={restrict_instdet}, "
              f"images={restrict_images})")
        if not out:
            raise RuntimeError("no images left after --restrict_filters/--restrict_instdet/--restrict_images")
    if exclude_images:
        ex = {str(x).split('_')[0] for x in exclude_images}
        miss = sorted(ex - {n.split('_')[0] for n in names})
        if miss:
            raise RuntimeError(f"--exclude_images: {len(miss)} name(s) are not among the {len(names)} images of the fit: {miss[:10]}")
        n0 = len(out)
        out = [n for n in out if n.split('_')[0] not in ex]
        print(f"  exclude_images: {n0 - len(out)} of {n0} images left out ({len(ex)} exposure name(s))")
        if not out:
            raise RuntimeError("no images left after --exclude_images")
    return out


def split_missing_v1_images(missing, left_out):
    """The v1 image names absent from this fit, as (left out on purpose, not explained).  left_out: exposure names taken out by
    --exclude_images / --restrict_*; a chip name (_hi / _lo) belongs to its exposure.  Audit review 429 item 4 (12-29)."""
    base = {n: (n[:-3] if n.endswith(('_hi', '_lo')) else n) for n in missing}
    out = {(x[:-3] if x.endswith(('_hi', '_lo')) else x) for x in (left_out or ())}
    return sorted(n for n in missing if base[n] in out), sorted(n for n in missing if base[n] not in out)


# ── Joint population solve ────────────────────────────────────────────────────

def inherit_hst_settings(v1_cfg, pos_corr_model, upstream='BP3M_results'):
    """11-28: the source alignment's HST noise model / prior model / sibling prior (bp3m.hst_prior.inherit_settings): the
    pop fit never re-aligns, so it uses exactly those; an environment value that differs is a hard error.  Pre-11-28
    run_configs: the old pop-fit behaviour (all three off: set_model(None) / sibling off) + a WARNING.  The prior widths
    must match the correction model they were measured with (check_consistent)."""
    from bp3m.hst_prior import inherit_settings, check_models_consistent
    res = inherit_settings(v1_cfg, 'bp3m-pop-fit', upstream,
                           legacy={'hst_noise_model': None, 'hst_prior_model': None, 'hst_sibling_prior': False})
    check_models_consistent(pos_corr_model)      # 11-28: prior widths AND noise model (H7) against the correction
    return res


def check_euclid_cli(v1_cfg, field_name, use_euclid, euclid_dir, euclid_tag, euclid_prior_inflate, explicit, upstream):
    """11-29 (F13 check): --use_euclid / --euclid_dir / --euclid_tag / --euclid_prior_inflate given on the pop-fit CLI must
    name exactly the Euclid store the alignment recorded (run_config ground_surveys); the recorded store is what is joined,
    so a differing CLI value was silently ignored before.  Alignments without ground_surveys: the CLI defines the store
    (pre-11-12 behaviour)."""
    gs = v1_cfg.get('ground_surveys')
    if gs is None or not (use_euclid or explicit):
        return
    eu = [g for g in gs if str(g.get('label', '')).startswith('euclid')]
    if not eu:
        if use_euclid:
            raise SystemExit(f"bp3m-pop-fit: --use_euclid but the alignment {upstream} joined no Euclid store "
                             f"(ground_surveys {[g.get('label') for g in gs]})")
        return
    want_label = ('euclid_' + euclid_tag) if euclid_tag else 'euclid'
    want_root = os.path.realpath(str(Path(euclid_dir) / 'bp3m' / field_name))
    for g in eu:
        diffs = []
        if os.path.realpath(str(g['root'])) != want_root:
            diffs.append(f"store dir {g['root']} vs CLI {want_root}")
        if g.get('label') != want_label:
            diffs.append(f"label {g.get('label')} vs CLI {want_label} (--euclid_tag {euclid_tag})")
        if abs(float(g.get('prior_inflate', 10.0)) - float(euclid_prior_inflate)) > 1e-12:
            diffs.append(f"prior_inflate {g.get('prior_inflate')} vs CLI {euclid_prior_inflate}")
        if diffs:
            raise SystemExit(f"bp3m-pop-fit: the Euclid CLI options differ from the store the alignment {upstream} recorded: "
                             + '; '.join(diffs) + ' (drop them: the recorded store is used)')


def check_euclid_stores(v1_cfg, stores, upstream):
    """11-28 (Euclid agent, item 4): the Euclid stores the pop fit rebuilds must carry the alignment's recorded calibration
    (calibration_t14x2.json digest: camera / E1 / F8 / quads sha256) and floor; a difference is a hard error.  Alignments
    recorded before 11-28 (no 'euclid_stores'): WARNING."""
    rec = v1_cfg.get('euclid_stores')
    eu = [st for st in stores if str(getattr(st, 'label', '')).startswith('euclid')]
    if not eu:
        return
    if rec is None:
        print(f"  WARNING: pop fit: the {upstream} run_config records no euclid_stores (before 11-28): the Euclid store "
              f"calibration could NOT be verified against the alignment")
        return
    for st in eu:
        r = rec.get(str(st.root))
        if r is None:
            raise SystemExit(f"pop fit: Euclid store {st.root} is not one the alignment {upstream} used ({sorted(rec)})")
        for k in ('calibration', 'pos_floor_mas', 'tag'):
            now = getattr(st, k if k != 'calibration' else 'calibration', None)
            if r.get(k) != now:
                raise SystemExit(f"pop fit: Euclid store {st.root}: {k} {now!r} differs from the alignment's {r.get(k)!r}")


def resolve_pos_corr_model_popfit(v1_cfg, cli_value, upstream):
    """11-28 (audit fix 6): the pop fit never re-aligns, so its learned GDC correction IS the source alignment's.  A CLI
    --pos_corr_model that differs from the recorded one (incl. 'none' vs a model) is a hard error; a run_config without
    the key: the CLI value, else none (pre-11-28 behaviour) with a WARNING."""
    cli = None if cli_value is None else (None if str(cli_value).strip().lower() == 'none' else str(cli_value))
    if 'pos_corr_model' in v1_cfg:
        rec = v1_cfg['pos_corr_model'] or None
        if cli_value is not None and cli != rec:
            raise SystemExit(f"bp3m-pop-fit: --pos_corr_model {cli_value!r} differs from the {upstream} alignment's "
                             f"{rec!r}; the pop fit must use the alignment's correction (re-align for another one)")
        return rec
    print(f"  WARNING: bp3m-pop-fit: the {upstream} run_config.json records no pos_corr_model: using {cli!r} (not verifiable)")
    return cli


POP_ASTROM_IMGCOV_MODES = ('off', 'noalign', 'all')


def _pop_astrom_imgcov_mode():
    """12-24 (audit POP-05): BP3M_POP_ASTROM_IMGCOV = off (default, unchanged numbers) | noalign | all.

    Astrometry-only detections (use_for_astrom and not use_for_fit) enter the star equations with the image transformation
    taken as known.  'noalign': for an image with NO alignment detection the covariance of each such detection gains
    X C_r X^T, C_r = (image prior + nothing)^-1, so an image held only by a wide prior stops informing its stars (weight
    ~ 0) while an image held by a tight prior (Euclid) keeps them.  'all': the same term for every image, with
    C_r = (prior + the image's own alignment detections)^-1 (experimental: detections of one image are treated as
    independent, and the final K-based star covariance counts the image term again).  Sibling couplings are not in C_r
    (C_r is then too wide, never too narrow)."""
    from bp3m.run_provenance import switch as _sw      # DEFAULT noalign since 12-24 (Kevin); off = numbers as before
    return _sw('BP3M_POP_ASTROM_IMGCOV')


def _image_r_cov(H_j):
    """Covariance of one image's parameters from its information matrix; a direction with no information gets a huge
    variance (never zero).  Jacobi-scaled first: offsets (mas) and linear terms differ by ~16 decades."""
    H_j = np.asarray(H_j, float)
    dg = np.diag(H_j).copy()
    sc = np.where(dg > 0, 1.0 / np.sqrt(np.where(dg > 0, dg, 1.0)), 1.0)
    w, V = np.linalg.eigh(H_j * sc[:, None] * sc[None, :])
    var = np.where(w > 1e-10, 1.0 / np.where(w > 1e-10, w, 1.0), 1e30)
    return (V * var[None, :]) @ V.T * sc[:, None] * sc[None, :]


def astrom_imgcov_Cs_inv(mode, d, X, Cs, Cs_inv, use_fit, use_any):
    """Cs_inv with the image term of _pop_astrom_imgcov_mode applied to the astrometry-only rows (a copy), or Cs_inv itself
    when nothing applies; second value: (n astrometry-only, n alignment, weight kept) or None.  Shared by the rotation
    population fit and the CTE alignment (12-24, audit POP-05); _joint_solve_pop carries the same lines inline."""
    use_fit = np.asarray(use_fit, bool); ast = np.asarray(use_any, bool) & ~use_fit
    if mode == 'off' or not ast.any() or (mode != 'all' and use_fit.any()):
        return Cs_inv, None
    Hj = np.array(d['C_r_prior_inv'], float)
    if use_fit.any():
        Hj = Hj + np.einsum('nki,nkl,nlj->ij', X[use_fit], Cs_inv[use_fit], X[use_fit])
    t0 = float(np.trace(Cs_inv[ast], axis1=1, axis2=2).sum())
    out = Cs_inv.copy(); out[ast] = np.linalg.inv(Cs[ast] + np.einsum('nki,ij,nlj->nkl', X[ast], _image_r_cov(Hj), X[ast]))
    t1 = float(np.trace(out[ast], axis1=1, axis2=2).sum())
    return out, (int(ast.sum()), int(use_fit.sum()), t1 / t0 if t0 > 0 else float('nan'))


def no_align_images(solver, image_names):
    """Images with zero alignment detections but astrometry-only detections (audit POP-05): [(image, n_astrom_only,
    prior sigma of the two offsets)].  Reported by every population fit, whatever BP3M_POP_ASTROM_IMGCOV says."""
    out = []
    for img in image_names:
        d = solver._img_data.get(img)
        if d is None:
            continue
        uf = np.asarray(d['use_for_fit'], bool)
        ua = np.asarray(d.get('use_for_astrom', uf), bool)
        n_ast = int((ua & ~uf).sum())
        if uf.any() or n_ast == 0:
            continue
        C = _image_r_cov(d['C_r_prior_inv'])
        out.append((img, n_ast, float(np.sqrt(C[4, 4])), float(np.sqrt(C[5, 5]))))
    return out


def _joint_solve_pop(
    solver,
    image_names: list[str],
    member_sidx: np.ndarray,
    mu_pop_current: np.ndarray,
    sigma_pm: float,
    plx_pop: float,
    sigma_plx_tot: float,
    C_pop_prior_inv: np.ndarray,
    mu_pop_prior: np.ndarray,
    r_current: np.ndarray,
    fix_r: bool = False,
    z_weights: dict | None = None,
    qso_sidx: "np.ndarray | None" = None,
    qso_pmra: "np.ndarray | None" = None,
    qso_pmdec: "np.ndarray | None" = None,
    update_z: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    One Newton step for (Δr, Δμ_pop) with stellar astrometry marginalised out.

    Population prior
    ----------------
    Members    : H_vv[2:4,2:4] += σ_pm^{-2} I₂  (PM coupled to μ_pop)
                 H_vv[4,4]     += σ_plx^{-2}
    Non-members: Gaia prior (5p: C_survey_inv; 2p: C_survey_inv + diffuse prior)
                 Both 5p and 2p member stars get the population prior.

    Parameters
    ----------
    fix_r : if True solve for Δμ_pop only (Phase 1); else solve jointly (Phase 2).

    Returns
    -------
    r_hat, mu_pop_hat, C_shared, C_vT, a_arr, a_align_arr
    """
    try:
        from tqdm import tqdm as _tqdm
    except ImportError:
        def _tqdm(x, **kw):
            return x

    N_V   = 5          # stellar params: [Δα*, Δδ, μ_α*, μ_δ, plx]
    nr    = solver.N_R
    n_r   = len(image_names) * nr
    n_stars = solver.n_stars

    sigma_pm_inv_sq  = sigma_pm ** -2
    sigma_plx_inv_sq = sigma_plx_tot ** -2

    # Gaia field modes (plan P4): K shared N(0, 1) coefficients z after (r, mu), solved in BOTH phases (they shift every
    # Gaia PM, so mu_pop is marginalised over them); star-level coupling K_z = -C^-1 W (solver.gaia_Kz)
    n_gz  = getattr(solver, 'n_gz', 0)
    z_cur = solver.gaia_z if n_gz else None
    # 12-05 (euclid-cal step 4): Euclid-mode latents e (K = solver.n_em shared N(0, 1); per-detection loadings d['EM']) LAST,
    # solved in both phases and marginalised out of C_shared like z.  None: unchanged.
    n_em  = getattr(solver, 'n_em', 0)
    if n_em and not any(solver._img_data.get(i) is not None and solver._img_data[i].get('EM') is not None for i in image_names):
        n_em = 0
    e_cur = solver.em_z if n_em else None
    if fix_r:
        n_shared = 2 + n_gz + n_em
        idx_mu = slice(0, 2)
    else:
        n_shared = n_r + 2 + n_gz + n_em
        idx_r  = slice(0, n_r)
        idx_mu = slice(n_r, n_r + 2)
    idx_z = slice(n_shared - n_em - n_gz, n_shared - n_em)
    idx_e = slice(n_shared - n_em, n_shared)
    if n_em:
        H_ee = np.eye(n_em); rhs_e = -e_cur.copy()                  # N(0, I) prior
        Ke_star = np.zeros((n_stars, N_V, n_em))                    # sum over a star's fit detections of JU^T Cs^-1 EM
        XCsE = {}

    # ── H_vv: start from Gaia prior ───────────────────────────────────────────
    H_vv = solver.C_survey_inv.copy()

    # Add diffuse prior diagonal for non-member 2p stars
    _nonmem = np.ones(n_stars, dtype=bool)
    _nonmem[member_sidx] = False
    _nonmem_2p = _nonmem & (solver._C_VG_inv_per_star[:, 2] > 0)
    if _nonmem_2p.any():
        for _k in range(N_V):
            H_vv[_nonmem_2p, _k, _k] += solver._C_VG_inv_per_star[_nonmem_2p, _k]

    # Population prior for member stars (both 5p and 2p)
    H_vv[member_sidx, 2, 2] += sigma_pm_inv_sq
    H_vv[member_sidx, 3, 3] += sigma_pm_inv_sq
    H_vv[member_sidx, 4, 4] += sigma_plx_inv_sq

    # Information vector: start from Gaia prior contribution.
    # CONSISTENCY (2026-09-02): a single h channel feeds BOTH the r- and
    # mu-Schur corrections.  The old second channel (h_align: fit-only
    # detections against the FULL-precision C_vT) produced hybrid posteriors
    # a_align != a; feeding a_align to the r equation while the mu equation
    # saw a broke the joint fixed point wherever astrometry-only detections
    # exist — a slow mu_pop wander in v1 pop-fit, and a constant-rate runaway
    # in pop-fit v2 (astrom-only stars dominate).  Astrom-only detections
    # still never constrain r directly (K/XCsX are fit-masked); they only
    # sharpen the star posteriors that the shared solve conditions on.
    h_all = solver.C_survey_inv_dot_v.copy()
    if n_gz:          # Gaia term at the current field-mode coefficients: C^-1 (v_s - M - W z)
        h_all += np.einsum('nik,k->ni', solver.gaia_Kz, z_cur)

    # Population prior RHS for member stars
    if _PERSP is None:
        h_all[member_sidx, 2] += sigma_pm_inv_sq * mu_pop_current[0]
        h_all[member_sidx, 3] += sigma_pm_inv_sq * mu_pop_current[1]
    else:                    # --perspective: member i's prior mean m_i = A_i mu + mu_r b_i (linear in mu)
        _A_mem = _pm_A(member_sidx)
        _m_mem = _pm_mean(mu_pop_current, member_sidx)
        h_all[member_sidx, 2:4] += sigma_pm_inv_sq * _m_mem
    h_all[member_sidx, 4] += sigma_plx_inv_sq * plx_pop

    # QSO anchor prior: per-source secular aberration PM + zero parallax.
    # sigma_qso_pm = 0.35 µas/yr = 3.5e-4 mas/yr (σ_κ, Klioner 2021)
    # sigma_qso_plx = 1 µas = 1e-3 mas (cosmological source)
    # Prior is independent of mu_pop (NOT coupled to the free μ_pop parameter).
    if qso_sidx is not None and len(qso_sidx) > 0:
        _sigma_qso_pm_inv_sq  = (3.5e-4) ** -2
        _sigma_qso_plx_inv_sq = (1.0e-3) ** -2
        H_vv[qso_sidx, 2, 2] += _sigma_qso_pm_inv_sq
        H_vv[qso_sidx, 3, 3] += _sigma_qso_pm_inv_sq
        H_vv[qso_sidx, 4, 4] += _sigma_qso_plx_inv_sq
        h_all[qso_sidx, 2] += _sigma_qso_pm_inv_sq * qso_pmra
        h_all[qso_sidx, 3] += _sigma_qso_pm_inv_sq * qso_pmdec
        # RHS for parallax prior: 0 (plx_pop_qso = 0, so += 0)

    # ── Per-image accumulation ─────────────────────────────────────────────────
    K_img       = {}
    XCs_xresid  = {}
    _imgcov     = _pop_astrom_imgcov_mode()
    _imgcov_rec = {}      # image -> (n astrometry-only, n alignment, weight kept); left on the solver for the writer
    H_rr_block  = np.zeros((n_r, n_r))
    active_glob = np.zeros(n_stars, dtype=bool)

    for j_idx, img in enumerate(_tqdm(image_names, desc='  pop_solve',
                                      unit='img', ncols=90, leave=False)):
        d = solver._img_data.get(img)
        if d is None:
            K_img[img] = None
            continue

        sidx    = d['sidx']
        use_fit = d['use_for_fit']
        use_any = use_fit | d.get('use_for_astrom', use_fit)

        sidx_any = sidx[use_any]
        sidx_fit = sidx[use_fit]
        active_glob[sidx_any] = True

        cs  = j_idx * nr
        r_j = r_current[cs:cs + nr]

        JU  = d['JU']
        X   = d['X_mat']
        xys = d['xys']   # tangent-plane positions at current linearisation point

        Cs     = solver._compute_Cs(img, r_j)
        Cs_inv = np.linalg.inv(Cs)
        _ast_only = use_any & ~use_fit
        if _imgcov != 'off' and _ast_only.any() and (_imgcov == 'all' or not use_fit.any()):
            # audit POP-05: the image's own uncertainty enters its astrometry-only detections (see _pop_astrom_imgcov_mode)
            _Hj = np.array(d['C_r_prior_inv'], float)
            if use_fit.any():
                _Hj = _Hj + np.einsum('nki,nkl,nlj->ij', X[use_fit], Cs_inv[use_fit], X[use_fit])
            _Crj = _image_r_cov(_Hj)
            _t0 = float(np.trace(Cs_inv[_ast_only], axis1=1, axis2=2).sum())
            _Cs_a = Cs[_ast_only] + np.einsum('nki,ij,nlj->nkl', X[_ast_only], _Crj, X[_ast_only])
            Cs_inv = Cs_inv.copy(); Cs_inv[_ast_only] = np.linalg.inv(_Cs_a)
            _t1 = float(np.trace(Cs_inv[_ast_only], axis1=1, axis2=2).sum())
            _imgcov_rec[img] = (int(_ast_only.sum()), int(use_fit.sum()), _t1 / _t0 if _t0 > 0 else float('nan'))
        if z_weights is not None:
            _z = z_weights.get(img)
            if _z is not None:
                Cs_inv = Cs_inv * _z[:, None, None]

        x_pred  = np.einsum('nkl,l->nk', X, r_j)
        _EM = d.get('EM') if n_em else None
        if _EM is not None:
            x_pred = x_pred + np.einsum('nkl,l->nk', _EM, e_cur)
        x_resid = xys - x_pred

        JUT_Cs = np.einsum('nki,nkl->nil', JU, Cs_inv)
        K      = np.einsum('nik,nkl->nil', JUT_Cs, X)
        K_img[img] = K
        if _EM is not None:
            _Ef, _Cf = _EM[use_fit], Cs_inv[use_fit]
            H_ee += np.einsum('nki,nkl,nlj->ij', _Ef, _Cf, _Ef)
            rhs_e += np.einsum('nki,nkl,nl->i', _Ef, _Cf, x_resid[use_fit])
            np.add.at(Ke_star, sidx_fit, np.einsum('nik,nkl->nil', JUT_Cs[use_fit], _Ef))
            if not fix_r:
                XCsE[img] = np.einsum('nki,nkl,nlj->ij', X[use_fit], _Cf, _Ef)

        np.add.at(H_vv, sidx_any,
                  np.einsum('nik,nkj->nij', JUT_Cs[use_any], JU[use_any]))
        np.subtract.at(h_all, sidx_any,
                       np.einsum('nik,nk->ni', JUT_Cs[use_any], x_resid[use_any]))

        if not fix_r:
            XCsX = np.einsum('nki,nkl,nlj->ij',
                             X[use_fit], Cs_inv[use_fit], X[use_fit])
            H_rr_block[cs:cs + nr, cs:cs + nr] += XCsX + d['C_r_prior_inv']
            XCs_xresid[img] = np.einsum('nki,nkl,nl->ni',
                                         X[use_fit], Cs_inv[use_fit], x_resid[use_fit])

    try:
        solver._pop_astrom_imgcov = {'mode': _imgcov, 'images': _imgcov_rec}
    except AttributeError:
        pass
    # ── Stellar posteriors ────────────────────────────────────────────────────
    C_vT = np.zeros_like(H_vv)
    # Compute C_vT for every star whose H_vv is non-degenerate.
    # This covers active stars, inactive members, AND non-active non-member 5p
    # stars (which carry a full Gaia prior and should recover Gaia posteriors
    # when n_hst_used=0).  The _invertible guard skips truly data-less stars.
    _hdiag = np.diagonal(H_vv, axis1=1, axis2=2)
    _invertible = _hdiag.all(axis=1)
    _safe_sidx = np.where(_invertible)[0]
    if len(_safe_sidx) > 0:
        C_vT[_safe_sidx] = np.linalg.inv(H_vv[_safe_sidx])
    a = np.einsum('nij,nj->ni', C_vT, h_all)
    a_align = a   # single consistent posterior (see CONSISTENCY note above)

    # ── Shared system (μ or r+μ) ───────────────────────────────────────────────
    Lambda = np.zeros((n_shared, n_shared))
    rhs    = np.zeros(n_shared)

    n_mem = len(member_sidx)

    H_mu   = C_pop_prior_inv.copy()
    if _PERSP is None:
        H_mu  += sigma_pm_inv_sq * n_mem * np.eye(2)
        rhs_mu = (C_pop_prior_inv @ (mu_pop_prior - mu_pop_current)
                  - sigma_pm_inv_sq * n_mem * mu_pop_current)
    else:                    # -log prior = sum_i |v_i - A_i mu - mu_r b_i|^2 / 2 sigma^2 -> H = sigma^-2 sum A^T A
        H_mu  += sigma_pm_inv_sq * np.einsum('nki,nkj->ij', _A_mem, _A_mem)
        rhs_mu = (C_pop_prior_inv @ (mu_pop_prior - mu_pop_current)
                  - sigma_pm_inv_sq * np.einsum('nki,nk->i', _A_mem, _m_mem))

    if not fix_r:
        # 11-28: only touch the sibling machinery when couplings exist (duck-typed test solvers lack the methods); the pairs
        # index solver.image_names (hard error on another order)
        _sib_on = bool(getattr(solver, '_sib_groups', None))
        if _sib_on:
            solver._sib_check_order(image_names)
            solver._sib_add_H(H_rr_block, nr)    # 11-27 calib_priors: same-visit sibling coupling prior (none unless enabled)
        Lambda[idx_r,  idx_r]  = H_rr_block
        Lambda[idx_mu, idx_mu] = H_mu
        for j_idx, img in enumerate(image_names):
            d = solver._img_data.get(img)
            if d is None:
                continue
            cs = j_idx * nr
            rhs[cs:cs + nr] += d['C_r_prior_inv'] @ (d['r_prior'] - r_current[cs:cs + nr])
            if img in XCs_xresid:
                rhs[cs:cs + nr] += XCs_xresid[img].sum(axis=0)
        if _sib_on:
            solver._sib_add_rhs(rhs, r_current, nr)   # 11-27 sibling coupling prior (rhs block of r is first in the shared vector)
        # 11-28 (user decision 7): the Euclid exposure-group coupling is one of the hierarchical groups in solver._sib_groups
        # (applied above through _sib_add_H / _sib_add_rhs exactly as in the dense solver); the flat-mean terms are gone.
    else:
        Lambda[idx_mu, idx_mu] = H_mu

    # ── Schur correction for μ block ──────────────────────────────────────────
    if n_mem > 0:
        Cv_m = C_vT[member_sidx]
        if _PERSP is None:
            mu_mu_schur = sigma_pm_inv_sq ** 2 * Cv_m[:, 2:4, 2:4].sum(axis=0)
            rhs_mu += sigma_pm_inv_sq * a[member_sidx, 2:4].sum(axis=0)
        else:                # star-mu coupling is -sigma^-2 A_i on the PM block
            mu_mu_schur = sigma_pm_inv_sq ** 2 * np.einsum('nki,nkl,nlj->ij', _A_mem, Cv_m[:, 2:4, 2:4], _A_mem)
            rhs_mu += sigma_pm_inv_sq * np.einsum('nki,nk->i', _A_mem, a[member_sidx, 2:4])
        Lambda[idx_mu, idx_mu] -= mu_mu_schur

    if fix_r:
        rhs[idx_mu] = rhs_mu
    else:
        rhs[idx_mu] = rhs_mu
    if n_gz:
        _gr = solver.gaia_gz_rows; _Kz = solver.gaia_Kz[_gr]
        Cz = np.zeros((n_stars, N_V, n_gz)); Cz[_gr] = np.matmul(C_vT[_gr], _Kz)            # C_vT K_z per coupled source
        Lambda[idx_z, idx_z] += solver.gaia_WCW + np.eye(n_gz) - _Kz.reshape(-1, n_gz).T @ Cz[_gr].reshape(-1, n_gz)
        rhs[idx_z] += (solver.gaia_bz - solver.gaia_WCW @ z_cur - z_cur
                       + _Kz.reshape(-1, n_gz).T @ a_align[_gr].reshape(-1))
        if n_mem > 0:                                                            # (mu, z) Schur cross-block
            mz = (-sigma_pm_inv_sq * Cz[member_sidx, 2:4, :].sum(axis=0) if _PERSP is None
                  else -sigma_pm_inv_sq * np.einsum('nki,nkz->iz', _A_mem, Cz[member_sidx, 2:4, :]))
            Lambda[idx_mu, idx_z] += mz; Lambda[idx_z, idx_mu] += mz.T
        if _JPRIOR is not None:                                                  # joint (mu, z) prior: N((m_mu, 0), [[C_mu, C_mz], [C_mz^T, I]])
            _Pmz, _Pzz, _mmu = _JPRIOR['P_mz'], _JPRIOR['P_zz'], _JPRIOR['m_mu']      # precision blocks; P_mm is already C_pop_prior_inv
            Lambda[idx_z, idx_z] += _Pzz - np.eye(n_gz)
            rhs[idx_z] += (_Pzz - np.eye(n_gz)) @ (-z_cur) + _Pmz.T @ (_mmu - mu_pop_current)
            Lambda[idx_mu, idx_z] += _Pmz; Lambda[idx_z, idx_mu] += _Pmz.T
            rhs[idx_mu] += _Pmz @ (-z_cur)

    if n_em:          # Euclid-mode block: data + prior, star Schur, (mu, e) and (z, e) cross-blocks
        _er = np.where(np.abs(Ke_star).reshape(n_stars, -1).sum(1) > 0)[0]
        Ce = np.zeros((n_stars, N_V, n_em)); Ce[_er] = np.matmul(C_vT[_er], Ke_star[_er])     # C_vT Ke per coupled star
        Lambda[idx_e, idx_e] += H_ee - Ke_star[_er].reshape(-1, n_em).T @ Ce[_er].reshape(-1, n_em)
        rhs[idx_e] += rhs_e + Ke_star[_er].reshape(-1, n_em).T @ a_align[_er].reshape(-1)
        if n_mem > 0:
            me = (-sigma_pm_inv_sq * Ce[member_sidx, 2:4, :].sum(axis=0) if _PERSP is None
                  else -sigma_pm_inv_sq * np.einsum('nki,nke->ie', _A_mem, Ce[member_sidx, 2:4, :]))
            Lambda[idx_mu, idx_e] += me; Lambda[idx_e, idx_mu] += me.T
        if n_gz:
            ze = -_Kz.reshape(-1, n_gz).T @ Ce[_gr].reshape(-1, n_em)
            Lambda[idx_z, idx_e] += ze; Lambda[idx_e, idx_z] += ze.T
        if not fix_r:
            for j_idx, img in enumerate(image_names):
                if img in XCsE:
                    cs = j_idx * nr
                    Lambda[cs:cs + nr, idx_e] += XCsE[img]; Lambda[idx_e, cs:cs + nr] += XCsE[img].T

    # ── Per-image Schur corrections (joint solve only) ────────────────────────
    if not fix_r:
        member_set = set(int(s) for s in member_sidx)

        for j_idx, img in enumerate(image_names):
            d = solver._img_data.get(img)
            if d is None or K_img.get(img) is None:
                continue

            cs       = j_idx * nr
            sidx     = d['sidx']
            use_fit  = d['use_for_fit']
            use_fmem = use_fit & np.array([int(s) in member_set for s in sidx], dtype=bool)

            sidx_fit = sidx[use_fit]
            K_fit    = K_img[img][use_fit]
            Cv_fit   = C_vT[sidx_fit]

            CvT_K_fit = np.einsum('nij,njk->nik', Cv_fit, K_fit)
            Lambda[cs:cs + nr, cs:cs + nr] -= np.einsum('nji,njk->ik', K_fit, CvT_K_fit)
            rhs[cs:cs + nr]                += np.einsum('nji,nj->i',   K_fit, a_align[sidx_fit])
            if n_gz:                                                        # (r_j, z) Schur cross-block
                rz = K_fit.reshape(-1, nr).T @ Cz[sidx_fit].reshape(-1, n_gz)
                Lambda[cs:cs + nr, idx_z] -= rz; Lambda[idx_z, cs:cs + nr] -= rz.T
            if n_em:                                                        # (r_j, e) Schur cross-block
                re_ = K_fit.reshape(-1, nr).T @ Ce[sidx_fit].reshape(-1, n_em)
                Lambda[cs:cs + nr, idx_e] -= re_; Lambda[idx_e, cs:cs + nr] -= re_.T

            # (r, μ) cross-block
            if use_fmem.any():
                sidx_fm  = sidx[use_fmem]
                K_fm     = K_img[img][use_fmem]
                CvT_M_fm = C_vT[sidx_fm, :, 2:4]
                if _PERSP is not None:          # d(prior mean)/d mu = A_i
                    CvT_M_fm = np.einsum('njk,nkl->njl', CvT_M_fm, _pm_A(sidx_fm))
                KT_CvT_M = np.einsum('nji,njk->ik', K_fm, CvT_M_fm)
                Lambda[cs:cs + nr, idx_mu] -= sigma_pm_inv_sq * KT_CvT_M
                Lambda[idx_mu, cs:cs + nr] -= sigma_pm_inv_sq * KT_CvT_M.T

            # Cross-image (r, r) coupling
            for j2_idx, img2 in enumerate(image_names):
                if j2_idx <= j_idx:
                    continue
                d2 = solver._img_data.get(img2)
                if d2 is None or K_img.get(img2) is None:
                    continue
                use2   = d2['use_for_fit']
                sidx2  = d2['sidx'][use2]
                K2     = K_img[img2][use2]

                common, ix1, ix2 = np.intersect1d(sidx_fit, sidx2, return_indices=True)
                if len(common) == 0:
                    continue

                CvT_K2 = np.einsum('nij,njk->nik', C_vT[common], K2[ix2])
                block  = np.einsum('nji,njk->ik', K_fit[ix1], CvT_K2)
                cs2    = j2_idx * nr
                Lambda[cs:cs + nr, cs2:cs2 + nr] -= block
                Lambda[cs2:cs2 + nr, cs:cs + nr] -= block.T

    # ── --perspective: right-hand side of the shared system per unit mu_r ─────
    # mu_r enters only through the member prior means (mu_r b_i), i.e. linearly through h_all and rhs_mu, so the exact
    # sensitivity of the shared solution is d(delta)/d(mu_r) = C_shared @ rhs_c, with rhs_c the same assembly as rhs
    # for h_c = sigma^-2 b_i on the members' PM rows (a_c = C_vT h_c).  Used once at the end to marginalise mu_pop over
    # the literature v_los and distance uncertainty: C_mu += sigma_mu_r^2 J J^T.
    rhs_c = None
    if _PERSP is not None and n_mem > 0:
        rhs_c = np.zeros(n_shared)
        _b_mem = _PERSP['b'][member_sidx]
        _a_c = np.zeros((n_stars, N_V))
        _a_c[member_sidx] = sigma_pm_inv_sq * np.einsum('nij,nj->ni', C_vT[member_sidx][:, :, 2:4], _b_mem)
        rhs_c[idx_mu] = sigma_pm_inv_sq * (np.einsum('nki,nk->i', _A_mem, _a_c[member_sidx, 2:4])
                                           - np.einsum('nki,nk->i', _A_mem, _b_mem))
        if not fix_r:
            for j_idx, img in enumerate(image_names):
                d = solver._img_data.get(img)
                if d is None or K_img.get(img) is None:
                    continue
                _uf = d['use_for_fit']
                rhs_c[j_idx * nr:j_idx * nr + nr] += np.einsum('nji,nj->i', K_img[img][_uf], _a_c[d['sidx'][_uf]])
        if n_gz:
            rhs_c[idx_z] += _Kz.reshape(-1, n_gz).T @ _a_c[_gr].reshape(-1)
        if n_em:
            rhs_c[idx_e] += Ke_star[_er].reshape(-1, n_em).T @ _a_c[_er].reshape(-1)

    # ── Solve with diagonal preconditioning ───────────────────────────────────
    d_diag    = np.sqrt(np.maximum(np.abs(np.diag(Lambda)), 1e-30))
    d_inv     = 1.0 / d_diag
    _chol = (_MEMOPT_CHOL or (_MEMOPT_CHOL_FINAL and _CHOL_FINAL_PASS[0])) and not _CHOL_OFF_ONCE[0]
    _luip = _MEMOPT_LU and not _chol and not _LU_OFF_ONCE[0]
    if _MEMOPT or _chol or _luip:        # ev11: scale in place ((d_i * x_ij) * d_j, the same products)
        Lambda *= d_inv[:, None]
        Lambda *= d_inv[None, :]
        Lambda_sc = Lambda
        del Lambda
    else:
        Lambda_sc = d_inv[:, None] * Lambda * d_inv[None, :]
    if _chol:                            # ev11 BP3M_MEMOPT_CHOL: in-place Cholesky inverse
        from bp3m.solver import _chol_inv_inplace
        try:
            C_sc = _chol_inv_inplace(Lambda_sc)
        except np.linalg.LinAlgError as _e:
            print(f'    BP3M_MEMOPT_CHOL: {_e} -> this solve recomputed with the LU inverse')
            _CHOL_OFF_ONCE[0] = True
            try:
                return _joint_solve_pop(solver, image_names, member_sidx, mu_pop_current, sigma_pm, plx_pop, sigma_plx_tot,
                                        C_pop_prior_inv, mu_pop_prior, r_current, fix_r=fix_r, z_weights=z_weights,
                                        qso_sidx=qso_sidx, qso_pmra=qso_pmra, qso_pmdec=qso_pmdec, update_z=update_z)
            finally:
                _CHOL_OFF_ONCE[0] = False
        del Lambda_sc
    elif _luip:                          # ev12 BP3M_MEMOPT_LU: np.linalg.inv's own LAPACK call, in place (byte-identical)
        from bp3m.solver import _inv_inplace_nplapack
        try:
            C_sc = _inv_inplace_nplapack(Lambda_sc)
        except np.linalg.LinAlgError as _e:
            print(f'    BP3M_MEMOPT_LU: {_e} -> this solve recomputed with inv / pinv')
            _LU_OFF_ONCE[0] = True
            try:
                return _joint_solve_pop(solver, image_names, member_sidx, mu_pop_current, sigma_pm, plx_pop, sigma_plx_tot,
                                        C_pop_prior_inv, mu_pop_prior, r_current, fix_r=fix_r, z_weights=z_weights,
                                        qso_sidx=qso_sidx, qso_pmra=qso_pmra, qso_pmdec=qso_pmdec, update_z=update_z)
            finally:
                _LU_OFF_ONCE[0] = False
        del Lambda_sc
    else:
        try:
            C_sc = np.linalg.inv(Lambda_sc)
        except np.linalg.LinAlgError:
            C_sc = np.linalg.pinv(Lambda_sc)
    if _MEMOPT or _chol or _luip:        # ev11: unscale in place
        Lambda_sc = None
        C_sc *= d_inv[:, None]
        C_sc *= d_inv[None, :]
        C_shared = C_sc
        del C_sc
    else:
        C_shared = d_inv[:, None] * C_sc * d_inv[None, :]
    delta    = C_shared @ rhs
    solver._persp_dmu_dmur = (None if rhs_c is None else (C_shared @ rhs_c)[idx_mu].copy())
    if n_em:          # e update (kept on the solver); C_shared / delta marginalised over e, then the z block below as before
        solver._em_last = {'C': C_shared.copy(), 'fix_r': fix_r, 'e': e_cur + delta[idx_e]}
        if update_z:
            solver.em_z = e_cur + delta[idx_e]
            solver.em_z_cov = C_shared[idx_e, idx_e].copy()
        _keep_e = n_shared - n_em
        C_shared = C_shared[:_keep_e, :_keep_e]; delta = delta[:_keep_e]; n_shared = _keep_e
    if n_gz:          # z update (kept on the solver); C_shared keeps its legacy layout, marginalised over z
        solver._gaia_last = {'C': C_shared.copy(), 'fix_r': fix_r, 'z': z_cur + delta[idx_z]}
        if update_z:  # diagnostic solves (conditional mu, member-free posteriors) never move z
            solver.gaia_z = z_cur + delta[idx_z]
            solver.gaia_z_cov = C_shared[idx_z, idx_z].copy()
        _keep = n_shared - n_gz
        C_shared = C_shared[:_keep, :_keep]; delta = delta[:_keep]

    if fix_r:
        return r_current.copy(), mu_pop_current + delta, C_shared, C_vT, a, a_align, K_img
    else:
        return (r_current + delta[idx_r],
                mu_pop_current + delta[idx_mu],
                C_shared, C_vT, a, a_align, K_img)


# ── Per-image alpha update ────────────────────────────────────────────────────

def _compute_alpha_updates(
    solver,
    image_names: list[str],
    r_current: np.ndarray,
    a_arr: np.ndarray,
    alpha_damp: float = 0.5,
    alpha_max: float = 3.0,
) -> list:
    """
    Compute and apply per-image alpha inflation from HST-only residual chi2.

    Mirrors the v1 bp3m logic with under-relaxation to prevent 2-cycle oscillation:
        alpha_raw  = sqrt( median(sigma_resid²) / (2 ln 2) )
        alpha_new  = min(max(1.0, alpha_prev × alpha_raw^alpha_damp), alpha_max)

    alpha_damp=1.0 is the full unrelaxed step; alpha_damp=0.5 (default) takes a
    geometric-mean step that damps the 2-cycle without slowing convergence near
    the fixed point.

    where sigma_resid is the 2-D Mahalanobis distance using the currently
    inflated C_hst (no stellar-astrometry or alignment-parameter covariance).

    Returns a list of (img, n_use, n_tot, alpha_prev, alpha_raw, alpha_new).
    Updates solver._img_data[img]['alpha_applied'] and ['C_hst'] in place.
    """
    _MEDIAN_CHI2_2 = 2.0 * np.log(2.0)   # median of chi2(2)
    resid_hst = solver.compute_residuals(r_current, a_arr)   # HST-only, no C_r/C_vT

    info = []
    for img in image_names:
        rd = resid_hst.get(img)
        d  = solver._img_data.get(img)
        if rd is None or d is None:
            continue
        use_fit    = np.asarray(d['use_for_fit'], dtype=bool)
        n_use      = int(use_fit.sum())
        n_tot      = len(use_fit)
        alpha_prev = float(d.get('alpha_applied', 1.0))

        if n_use >= 4:
            chi2_use  = rd['sigma_resid'][use_fit] ** 2
            alpha_raw = float(np.sqrt(np.median(chi2_use) / _MEDIAN_CHI2_2))
        else:
            alpha_raw = 1.0

        alpha_new              = float(min(max(1.0, alpha_prev * alpha_raw ** alpha_damp),
                                           alpha_max))
        d['alpha_applied']     = alpha_new
        d['C_hst']             = alpha_new ** 2 * d['C_hst_orig']
        info.append((img, n_use, n_tot, alpha_prev, alpha_raw, alpha_new))

    return info


# ── Re-open detections based on Phase 3 residual thresholds ──────────────────

def _reopen_detections(
    solver,
    image_names: list[str],
    r_current: np.ndarray,
    a_arr: np.ndarray,
    adaptive_k: float = 3.0,
) -> list:
    """
    Use the Phase 3 solution to re-evaluate ALL detections against a per-image
    adaptive chi2 threshold derived from the currently-used (use_for_fit=True)
    set.  Any detection—including those excluded by v1 quality filters—is
    admitted to Phase 4 if its sigma_resid² falls below the threshold.

    The threshold mirrors v1's _adapt_thresh formula:
        thresh = max(p50 + k*(p50 - p16),  chi2_floor)
    where the percentiles are computed on sigma_resid² for the currently-used
    detections only, and chi2_floor = chi2.ppf(0.99, df=2) ≈ 9.21.

    Updates d['use_for_fit'] and d['use_for_astrom'] in place.

    Returns list of (img, n_before, n_after, n_added, n_removed, threshold).
    """
    from scipy.stats import chi2 as _chi2

    _FLOOR = float(_chi2.ppf(0.99, df=2))   # ≈ 9.21

    resid_all = solver.compute_residuals(r_current, a_arr)   # ALL detections

    info = []
    for img in image_names:
        rd = resid_all.get(img)
        d  = solver._img_data.get(img)
        if rd is None or d is None:
            continue

        sig_sq   = rd['sigma_resid'] ** 2           # (n,) all detections
        use_fit  = np.asarray(d['use_for_fit'], dtype=bool)
        n_before = int(use_fit.sum())

        # Threshold from currently-used good detections
        good = sig_sq[use_fit]
        if len(good) >= 10:
            p16   = float(np.percentile(good, 16))
            p50   = float(np.median(good))
            thresh = float(max(p50 + adaptive_k * max(p50 - p16, 1e-6), _FLOOR))
        else:
            thresh = _FLOOR

        ok = sig_sq < thresh

        # Preserve the v1 tier structure instead of flattening it.  The old
        # code set use_for_fit = use_for_astrom = ok, which (a) promoted
        # astrometry-only detections — DELVE-only stars, callback-admitted
        # HST-only stars — into the ALIGNMENT tier they were deliberately kept
        # out of, and (b) bypassed the solver's own hard ceilings.  Alignment
        # eligibility here is: the detection passed the loader's initial
        # alignment quality (use_for_align_init) OR v1's converged fit kept it
        # in alignment (use_fit at entry, i.e. the imported v1 tier) — the
        # pop-fit analogue of the solver's can_enter_fit ratchet.  Any detection
        # that passes the residual test may serve ASTROMETRY, which is the
        # re-opening this function exists for.
        align_eligible = (np.asarray(d.get('use_for_align_init', use_fit),
                                     dtype=bool) | use_fit)
        hard_ok = np.asarray(d.get('use_for_fit_max',
                                   np.ones_like(ok, dtype=bool)), dtype=bool)
        infl = d.get('influence_excl')
        if infl is not None:
            hard_ok = hard_ok & ~np.asarray(infl, dtype=bool)

        new_use    = ok & align_eligible & hard_ok
        new_astrom = ok & hard_ok
        n_after  = int(new_use.sum())
        n_added  = int(np.sum(new_use & ~use_fit))
        n_removed = int(np.sum(~new_use & use_fit))

        d['use_for_fit']    = new_use
        d['use_for_astrom'] = new_astrom

        n_total = int(d['n'])
        info.append((img, n_total, n_before, n_after, n_added, n_removed, thresh))

    return info


# ── Hard-weight Phase 4: population-aware Tests 1+2+3 ────────────────────────

def _hard_update_phase4(
    solver,
    image_names: list[str],
    r_current: np.ndarray,
    a_arr: np.ndarray,
    C_vT: np.ndarray,
    member_sidx: np.ndarray,
    mu_pop: np.ndarray,
    sigma_pm: float,
    plx_pop: float,
    sigma_plx_tot: float,
    ok_star_prev=None,
    adaptive_k: float = 5.0,
    adaptive_delta: float = 0.1,
    a_free: np.ndarray | None = None,
    C_free: np.ndarray | None = None,
    mu_pop_solve: np.ndarray | None = None,
) -> tuple:
    """
    Population-aware hard outlier rejection for Phase 4.

    Test 1  Gaia prior chi2 (adaptive, with hysteresis): identical to v1.
    Test 2  Prior chi2 (posterior+prior covariance):
              members     → compare PM+plx to mu_pop_solve (the value used in the
                            solve that produced a_arr, NOT the updated mu_pop)
              non-members → compare all 5 components to diffuse prior
    Test 3  Per-image position residual chi2 (adaptive, with hysteresis): v1.
    Test 4  Free-posterior PM vs mu_pop (updated) for member stars only.

    Updates solver._img_data[img]['use_for_fit'] and ['use_for_astrom'] in-place.
    Returns (ok_star, n_use_changed, info).
    """
    from scipy.stats import chi2 as chi2_dist

    floor_5 = float(chi2_dist.ppf(0.99, df=5))
    floor_2 = float(chi2_dist.ppf(0.99, df=2))

    def _adapt_thresh(values, k, fallback, floor=0.0):
        if len(values) < 10:
            return float(max(fallback, floor)), float('nan'), float('nan'), float('nan')
        p16 = float(np.percentile(values, 16))
        p50 = float(np.median(values))
        p84 = float(np.percentile(values, 84))
        return float(max(p50 + k * max(p50 - p16, 1e-6), floor)), p16, p50, p84

    observed = solver.gaia_n_hst_used > 0
    obs_5p   = observed & ~solver.gaia_2p
    obs_2p   = observed & solver.gaia_2p

    # ── Test 1: Gaia prior chi2 ───────────────────────────────────────────────
    delta_g    = a_arr - solver.v_survey                   # (n, 5)
    C_comb     = C_vT + solver.C_survey                    # (n, 5, 5)
    C_comb_inv = np.linalg.inv(C_comb)
    chi2_gaia  = np.einsum('ni,nij,nj->n', delta_g, C_comb_inv, delta_g)

    thresh_5a, _, _, _ = _adapt_thresh(chi2_gaia[obs_5p], adaptive_k,
                                        chi2_dist.ppf(0.95, df=5), floor_5)
    thresh_2a, _, _, _ = _adapt_thresh(chi2_gaia[obs_2p], adaptive_k,
                                        chi2_dist.ppf(0.95, df=2), floor_2)
    ok_gaia_admit = np.where(solver.gaia_2p, chi2_gaia < thresh_2a, chi2_gaia < thresh_5a)

    if ok_star_prev is not None and adaptive_delta > 0:
        thresh_5e, _, _, _ = _adapt_thresh(chi2_gaia[obs_5p], adaptive_k + adaptive_delta,
                                            chi2_dist.ppf(0.95, df=5), floor_5)
        thresh_2e, _, _, _ = _adapt_thresh(chi2_gaia[obs_2p], adaptive_k + adaptive_delta,
                                            chi2_dist.ppf(0.95, df=2), floor_2)
        ok_gaia_retain = np.where(solver.gaia_2p, chi2_gaia < thresh_2e, chi2_gaia < thresh_5e)
        ok_gaia = np.where(ok_star_prev, ok_gaia_retain, ok_gaia_admit)
    else:
        ok_gaia = ok_gaia_admit

    # ── Test 2: Prior chi2 (posterior + prior covariance) ─────────────────────
    # C_test = C_vT[relevant] + C_prior — mirrors Test 1's C_comb = C_vT + C_survey
    # IMPORTANT: use mu_pop_solve (the value that constrained a_arr) so that the
    # chi2 is not spuriously inflated by a mu_pop update between iterations.
    is_member = np.zeros(solver.n_stars, dtype=bool)
    is_member[member_sidx] = True

    _mu_t2 = mu_pop_solve if mu_pop_solve is not None else mu_pop

    # Members: PM + parallax vs population prior (df=3)
    _mean_t2 = _pm_mean(_mu_t2, np.arange(solver.n_stars))         # per-star member mean (constant w/o --perspective)
    delta_pop   = np.column_stack([
        a_arr[:, 2] - _mean_t2[:, 0],
        a_arr[:, 3] - _mean_t2[:, 1],
        a_arr[:, 4] - plx_pop,
    ])  # (n, 3)
    C_prior_pop = np.diag([sigma_pm ** 2, sigma_pm ** 2, sigma_plx_tot ** 2])  # (3,3)
    C_test_pop  = C_vT[:, 2:5, 2:5] + C_prior_pop[np.newaxis]                 # (n,3,3)
    chi2_pop    = np.einsum('ni,nij,nj->n',
                            delta_pop, np.linalg.inv(C_test_pop), delta_pop)

    # Non-members: all 5 components vs diffuse prior (df=5)
    # _sigma_diff_per_star is (n, 5); diffuse prior mean is 0
    sigma_diff_sq = solver._sigma_diff_per_star ** 2                           # (n,5)
    C_test_diff   = C_vT.copy()
    for _i in range(5):
        C_test_diff[:, _i, _i] += sigma_diff_sq[:, _i]
    chi2_diff = np.einsum('ni,nij,nj->n',
                          a_arr, np.linalg.inv(C_test_diff), a_arr)

    thresh_pop  = float(chi2_dist.ppf(0.9545, df=3))   # ≈ 7.8
    thresh_diff = float(chi2_dist.ppf(0.9545, df=5))   # ≈ 11.1

    ok_prior = np.where(is_member, chi2_pop < thresh_pop, chi2_diff < thresh_diff)
    ok_star  = ok_gaia & ok_prior

    n_fail_1 = int((~ok_gaia  & observed).sum())
    n_fail_2 = int((~ok_prior & ok_gaia & observed).sum())
    print(f"    [hard] Tests 1+2 (of {int(observed.sum())} observed): "
          f"{n_fail_1} Gaia-incompatible  {n_fail_2} prior-incompatible  "
          f"(thresh_5p={thresh_5a:.1f}  thresh_2p={thresh_2a:.1f}  "
          f"thresh_pop={thresh_pop:.1f}  thresh_diff={thresh_diff:.1f})")

    # ── Test 3: Per-image position residual chi2 ──────────────────────────────
    resid_hst = solver.compute_residuals(r_current, a_arr)

    _FLOOR          = float(chi2_dist.ppf(0.99, df=2))
    _MEDIAN_CHI2_2  = 2.0 * np.log(2.0)

    solver.gaia_n_hst_used[:] = 0
    n_use_changed = 0
    info = []

    for img in image_names:
        rd = resid_hst.get(img)
        d  = solver._img_data.get(img)
        if rd is None or d is None:
            continue

        sig_sq     = rd['sigma_resid'] ** 2
        sidx_img   = rd['sidx']
        prev_use   = np.asarray(d['use_for_fit'],          dtype=bool)
        align_init = np.asarray(d['use_for_align_init'],   dtype=bool)
        ok_here    = ok_star[sidx_img]

        ok_thresh_ref = ok_here & align_init
        if ok_thresh_ref.sum() < 10:
            ok_thresh_ref = ok_here

        thresh_a, _, _, _ = _adapt_thresh(sig_sq[ok_thresh_ref], adaptive_k,
                                           chi2_dist.ppf(0.95, df=2), floor=_FLOOR)
        thresh_e, _, _, _ = _adapt_thresh(sig_sq[ok_thresh_ref], adaptive_k + adaptive_delta,
                                           chi2_dist.ppf(0.95, df=2), floor=_FLOOR)

        ok_resid = np.where(prev_use, sig_sq < thresh_e, sig_sq < thresh_a)

        new_use  = ok_resid & ok_here
        new_use  = new_use & np.asarray(d['use_for_fit_max'], dtype=bool)
        infl_excl = d.get('influence_excl')
        if infl_excl is not None:
            new_use = new_use & ~np.asarray(infl_excl, dtype=bool)
        can_enter = align_init | prev_use
        new_use   = new_use & can_enter

        n_use_changed += int(np.sum(prev_use != new_use))

        new_use_astrom = np.asarray(d['use_for_astrom'], dtype=bool).copy()
        new_use_astrom[align_init] = new_use[align_init]
        d['use_for_fit']    = new_use
        d['use_for_astrom'] = new_use_astrom

        use_any = new_use | new_use_astrom
        np.add.at(solver.gaia_n_hst_used, sidx_img[use_any], 1)

        n_u = int(new_use.sum())
        chi2_u = sig_sq[new_use]
        alpha_raw = float(np.sqrt(np.median(chi2_u) / _MEDIAN_CHI2_2)) if n_u >= 4 else 1.0
        info.append((img, n_u, len(new_use), thresh_a, alpha_raw))

    # ── Test 4: Free-posterior PM vs pop mean (diagnostic only) ──────────────
    # Computes who would be demoted by the free-PM membership criterion.
    # Does NOT modify ok_star — excluding stars from use_for_fit here causes
    # the plate solution to wander and the loop to diverge.  Demotion is handled
    # by _select_members_from_a (same free posterior, chi2 < sigma_clip²) which
    # switches those stars to the diffuse prior in the next solve instead of
    # removing them from the fit entirely.
    if a_free is not None and C_free is not None and is_member.any():
        delta_free  = a_free[:, 2:4] - _pm_mean(mu_pop, np.arange(solver.n_stars))  # (n, 2)
        C_free_pm = C_free[:, 2:4, 2:4].copy()
        C_free_pm[:, 0, 0] += sigma_pm ** 2
        C_free_pm[:, 1, 1] += sigma_pm ** 2
        chi2_free = np.einsum('ni,nij,nj->n', delta_free,
                              np.linalg.inv(C_free_pm), delta_free)
        thresh_free = float(chi2_dist.ppf(0.9545, df=2))   # ≈ 6.18  (2σ in 2D)
        n_demote = int((is_member & (chi2_free >= thresh_free) & observed).sum())
        print(f"    [hard] Test 4 (free PM vs pop, df=2, thresh={thresh_free:.2f}): "
              f"{n_demote} member(s) will be demoted by membership update")

    return ok_star, n_use_changed, info


# ── PM vs properties figure (2 rows × 6 cols) ────────────────────────────────

def _plot_pm_vs_properties(
    output_dir,
    solver,
    image_names: list,
    gaia_catalog,
    a_free: np.ndarray,
    C_vT_free: np.ndarray,
    member_sidx: np.ndarray,
    mu_pop: np.ndarray,
    sigma_pm: float,
    field_name: str,
    qso_sidx: "np.ndarray | None" = None,
) -> None:
    """
    2×6 figure: diffuse-prior posterior PMs for member stars vs
    Gaia G magnitude (cols 0-1), mean HST x_raw (cols 2-3),
    mean HST y_raw (cols 4-5).  Row 0 = raw mas/yr; row 1 = normalised
    by individual posterior uncertainty.  Points coloured by 2D Mahalanobis
    distance from pop PM mean (marginalised PM covariance + sigma_pm^2 * I).
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    import matplotlib.colors as mcolors

    if len(member_sidx) == 0:
        return

    # ── Per-member arrays ─────────────────────────────────────────────────────
    # QSOs with tight priors have artificially small posterior σ — exclude from
    # the normalised row (row 1) so the comparison does not blow up.
    _is_qso_member = np.zeros(len(member_sidx), dtype=bool)
    if qso_sidx is not None and len(qso_sidx) > 0:
        _qso_set = set(qso_sidx.tolist())
        _is_qso_member = np.array([int(s) in _qso_set for s in member_sidx])

    pmra_m  = a_free[member_sidx, 2]
    pmdec_m = a_free[member_sidx, 3]
    sig_ra  = np.sqrt(np.maximum(C_vT_free[member_sidx, 2, 2], 0.0))
    sig_dec = np.sqrt(np.maximum(C_vT_free[member_sidx, 3, 3], 0.0))

    # 2D Mahalanobis distance from pop PM mean:
    #   C_total = C_pm_marg + sigma_pm^2 * I  (measurement + intrinsic dispersion)
    #   sigma_from_pop = sqrt(delta^T C_total^{-1} delta)
    C_pm_marg = C_vT_free[member_sidx, 2:4, 2:4].copy()   # (n, 2, 2)
    C_pm_marg[:, 0, 0] += sigma_pm ** 2
    C_pm_marg[:, 1, 1] += sigma_pm ** 2
    C_total_inv = np.linalg.inv(C_pm_marg)
    delta       = np.column_stack([pmra_m - mu_pop[0], pmdec_m - mu_pop[1]])  # (n, 2)
    chi2_pop    = np.einsum('ni,nij,nj->n', delta, C_total_inv, delta)
    sigma_from_pop = np.sqrt(np.maximum(chi2_pop, 0.0))

    gmag_arr = gaia_catalog['gmag'].to_numpy(float)
    gmag_m   = gmag_arr[member_sidx]

    # Mean HST x_raw / y_raw per member star (X_c + 2048, Y_c + 2048)
    _XO = 2048.0
    xsum  = np.zeros(solver.n_stars)
    ysum  = np.zeros(solver.n_stars)
    ncnt  = np.zeros(solver.n_stars, dtype=int)
    for img in image_names:
        d = solver._img_data.get(img)
        if d is None:
            continue
        sidx_img = d['sidx']
        use      = np.asarray(d['use_for_fit'], dtype=bool)
        np.add.at(xsum, sidx_img[use], d['X_c'][use] + _XO)
        np.add.at(ysum, sidx_img[use], d['Y_c'][use] + _XO)
        np.add.at(ncnt, sidx_img[use], 1)
    with np.errstate(invalid='ignore'):
        xraw_all = np.where(ncnt > 0, xsum / ncnt, np.nan)
        yraw_all = np.where(ncnt > 0, ysum / ncnt, np.nan)
    xraw_m = xraw_all[member_sidx]
    yraw_m = yraw_all[member_sidx]

    # ── Colour mapping ────────────────────────────────────────────────────────
    cmap  = cm.plasma_r
    vmin, vmax = 0.0, 3.0
    norm  = mcolors.Normalize(vmin=vmin, vmax=vmax)
    cols  = cmap(norm(sigma_from_pop))   # (n, 4) RGBA per star

    # ── Figure layout ─────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 6, figsize=(22, 7.5), constrained_layout=True)
    fig.suptitle(
        f'{field_name} — diffuse-prior PMs for member stars  '
        f'(N={len(member_sidx)}  μ_pop=({mu_pop[0]:+.3f},{mu_pop[1]:+.3f}) mas/yr  '
        f'colour = 2D σ from pop)',
        fontsize=11,
    )

    xs_list   = [gmag_m,  gmag_m,  xraw_m,  xraw_m,  yraw_m,  yraw_m]
    xlabs     = ['Gaia G (mag)'] * 2 + ['mean x_raw (px)'] * 2 + ['mean y_raw (px)'] * 2
    pm_vals   = [pmra_m,  pmdec_m, pmra_m,  pmdec_m, pmra_m,  pmdec_m]
    pm_errs   = [sig_ra,  sig_dec, sig_ra,  sig_dec, sig_ra,  sig_dec]
    pop_means = [mu_pop[0], mu_pop[1]] * 3
    ylabs_raw = [r'$\mu_{\alpha*}$ (mas/yr)', r'$\mu_\delta$ (mas/yr)'] * 3
    ylabs_nrm = [r'$(\mu_{\alpha*}-\mu_{\rm pop})/\sigma_{\mu_{\alpha*}}$',
                 r'$(\mu_\delta-\mu_{\rm pop})/\sigma_{\mu_\delta}$'] * 3

    def _draw_colored(ax, x, y, yerr, c_rgba, finite):
        """Draw errorbars in star colour, then scatter points on top."""
        for xi, yi, ei, ci in zip(x[finite], y[finite], yerr[finite], c_rgba[finite]):
            ax.errorbar(xi, yi, yerr=ei, fmt='none',
                        ecolor=ci, elinewidth=0.6, capsize=0, alpha=0.7)
        sc = ax.scatter(x[finite], y[finite], c=c_rgba[finite],
                        s=8, zorder=3, linewidths=0)
        return sc

    sc_ref = None
    for col in range(6):
        x      = xs_list[col]
        pm     = pm_vals[col]
        err    = pm_errs[col]
        mu_ref = pop_means[col]
        finite = np.isfinite(x) & np.isfinite(pm) & np.isfinite(err) & (err > 0)
        _xmin  = np.nanmin(x) if np.any(np.isfinite(x)) else 0.0
        _xmax  = np.nanmax(x) if np.any(np.isfinite(x)) else 1.0
        _xpad  = 0.05 * max(_xmax - _xmin, 1e-6)

        # ── Row 0: raw mas/yr ─────────────────────────────────────────────────
        ax0 = axes[0, col]
        if finite.any():
            sc = _draw_colored(ax0, x, pm, err, cols, finite)
            if sc_ref is None:
                sc_ref = sc
        ax0.axhline(mu_ref, color='firebrick', lw=1.2, ls='-', label=r'$\mu_{\rm pop}$')
        ax0.axhspan(mu_ref - sigma_pm, mu_ref + sigma_pm,
                    alpha=0.15, color='firebrick', label=r'$\pm\sigma_{\rm pm}$')
        # y-limits: median ± 5 * MAD of the plotted PMs
        if finite.any():
            _pm_f = pm[finite]
            _med  = float(np.median(_pm_f))
            _mad  = float(np.median(np.abs(_pm_f - _med)))
            _half = max(5.0 * _mad, sigma_pm * 3)
            ax0.set_ylim(_med - _half, _med + _half)
        ax0.set_xlim(_xmin - _xpad, _xmax + _xpad)
        ax0.set_xlabel(xlabs[col], fontsize=8)
        ax0.set_ylabel(ylabs_raw[col], fontsize=8)
        ax0.tick_params(labelsize=7)
        if col == 0:
            ax0.legend(fontsize=7, loc='upper right')

        # ── Row 1: normalised (QSOs excluded — tight prior makes σ meaningless) ─
        ax1 = axes[1, col]
        norm_pm  = (pm - mu_ref) / err
        norm_err = np.ones(len(pm))
        # Exclude QSO members from normalised plot
        finite_nonqso = finite & ~_is_qso_member
        if finite_nonqso.any():
            _draw_colored(ax1, x, norm_pm, norm_err, cols, finite_nonqso)
        ax1.axhline(0,  color='firebrick', lw=1.2, ls='-')
        ax1.axhspan(-1, 1, alpha=0.15, color='firebrick')
        ax1.axhline(-3, color='grey', lw=0.7, ls='--')
        ax1.axhline( 3, color='grey', lw=0.7, ls='--')
        ax1.set_xlim(_xmin - _xpad, _xmax + _xpad)
        ax1.set_xlabel(xlabs[col], fontsize=8)
        ax1.set_ylabel(ylabs_nrm[col], fontsize=8)
        ax1.tick_params(labelsize=7)
        if col == 0 and _is_qso_member.any():
            ax1.set_title(f'QSOs excluded (N={_is_qso_member.sum()})', fontsize=7)

    # Shared colorbar
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, shrink=0.6, pad=0.01, aspect=30)
    cbar.set_label(r'2D $\sigma$ from $\mu_{\rm pop}$  ($\sqrt{\Delta\mu^T\,C_{\rm tot}^{-1}\,\Delta\mu}$)',
                   fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    out_path = output_dir / 'pm_vs_properties.png'
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out_path.name}")


# ── QSO anchor diagnostic plots ──────────────────────────────────────────────

def _plot_qso_diagnostics(
    plot_dir,
    solver,
    gaia_catalog,
    a_free: np.ndarray,
    C_vT_free: np.ndarray,
    member_sidx: np.ndarray,
    qso_sidx: np.ndarray,
    qso_pmra_mas: np.ndarray,
    qso_pmdec_mas: np.ndarray,
    mu_pop: np.ndarray,
    field_name: str,
) -> None:
    """
    Three-panel QSO diagnostic figure:
      Panel 1 — All-star VPD with QSO anchors highlighted in gold
      Panel 2 — QSO-only VPD with secular-aberration prediction arrows
      Panel 3 — CMD (BP−RP vs G) with QSO anchors highlighted

    QSOs should appear near (pmra~0, pmdec~0) in the VPD, not at the cluster
    pop mean.  In the CMD they should occupy the blue, faint region (point-like
    AGN) rather than the cluster RGB/MS.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    pmra_all  = a_free[:, 2]
    pmdec_all = a_free[:, 3]

    is_member = np.zeros(solver.n_stars, dtype=bool)
    is_member[member_sidx] = True

    gmag    = gaia_catalog['gmag'].to_numpy(float)
    bp_rp   = (gaia_catalog.get('bp_rp', gaia_catalog.get('bpmag', None)) if True
               else None)
    if bp_rp is None:
        if 'bpmag' in gaia_catalog.columns and 'rpmag' in gaia_catalog.columns:
            bp_rp = gaia_catalog['bpmag'].to_numpy(float) - gaia_catalog['rpmag'].to_numpy(float)
        elif 'bp_rp' in gaia_catalog.columns:
            bp_rp = gaia_catalog['bp_rp'].to_numpy(float)
        else:
            bp_rp = np.full(solver.n_stars, np.nan)

    # ── Figure ────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5), constrained_layout=True)
    fig.suptitle(f'{field_name} — QSO anchor diagnostics  (N_qso={len(qso_sidx)})',
                 fontsize=11)

    # ── Panel 1: all-star VPD ─────────────────────────────────────────────────
    ax = axes[0]
    _ok_all    = np.isfinite(pmra_all) & np.isfinite(pmdec_all)
    _ok_mem    = _ok_all & is_member
    _ok_nomem  = _ok_all & ~is_member
    _ok_qso    = np.zeros(solver.n_stars, dtype=bool)
    _ok_qso[qso_sidx] = True
    _ok_qso   &= _ok_all

    ax.scatter(pmra_all[_ok_nomem],  pmdec_all[_ok_nomem],
               s=4, c='#aaaaaa', alpha=0.4, zorder=1, label='non-members')
    ax.scatter(pmra_all[_ok_mem],    pmdec_all[_ok_mem],
               s=6, c='steelblue', alpha=0.7, zorder=2, label=f'members (N={_ok_mem.sum()})')
    if _ok_qso.any():
        ax.scatter(pmra_all[_ok_qso], pmdec_all[_ok_qso],
                   s=60, c='gold', edgecolors='darkorange', linewidths=0.8,
                   zorder=5, marker='*', label=f'QSO anchors (N={_ok_qso.sum()})')
    ax.axhline(0, c='k', lw=0.5, ls='--', alpha=0.3)
    ax.axvline(0, c='k', lw=0.5, ls='--', alpha=0.3)
    ax.scatter(*mu_pop, s=120, c='firebrick', marker='+', linewidths=2.5,
               zorder=6, label=r'$\mu_{\rm pop}$')
    _pm_range = max(abs(mu_pop[0]), abs(mu_pop[1]), 3.0) * 2.5
    ax.set_xlim(-_pm_range, _pm_range)
    ax.set_ylim(-_pm_range, _pm_range)
    ax.set_xlabel(r'$\mu_{\alpha*}$ [mas/yr]', fontsize=9)
    ax.set_ylabel(r'$\mu_\delta$ [mas/yr]', fontsize=9)
    ax.set_title('All-star VPD', fontsize=10)
    ax.legend(fontsize=7, loc='upper right')
    ax.set_aspect('equal')

    # ── Panel 2: QSO-only VPD with secular aberration arrows ─────────────────
    ax2 = axes[1]
    qso_pm_ra  = pmra_all[qso_sidx]
    qso_pm_dec = pmdec_all[qso_sidx]
    ok_q = np.isfinite(qso_pm_ra) & np.isfinite(qso_pm_dec)

    if ok_q.any():
        ax2.scatter(qso_pm_ra[ok_q], qso_pm_dec[ok_q],
                    s=50, c='gold', edgecolors='darkorange', linewidths=0.8,
                    zorder=4, label='QSO bp3m PM')
        # Draw arrow from expected aberration to observed bp3m PM
        for ra_obs, dec_obs, ra_exp, dec_exp in zip(
                qso_pm_ra[ok_q], qso_pm_dec[ok_q],
                qso_pmra_mas[ok_q], qso_pmdec_mas[ok_q]):
            ax2.annotate('', xy=(ra_obs, dec_obs), xytext=(ra_exp, dec_exp),
                         arrowprops=dict(arrowstyle='->', color='darkorange',
                                         lw=0.8, alpha=0.7))
        ax2.scatter(qso_pmra_mas[ok_q], qso_pmdec_mas[ok_q],
                    s=30, c='white', edgecolors='darkorange', linewidths=1.0,
                    zorder=5, marker='o', label='secular aberration pred.')

    ax2.axhline(0, c='k', lw=0.5, ls='--', alpha=0.3)
    ax2.axvline(0, c='k', lw=0.5, ls='--', alpha=0.3)
    # Small VPD range centred near 0 (QSO PMs are ~0)
    _q_lim = 1.5
    ax2.set_xlim(-_q_lim, _q_lim)
    ax2.set_ylim(-_q_lim, _q_lim)
    ax2.set_xlabel(r'$\mu_{\alpha*}$ [mas/yr]', fontsize=9)
    ax2.set_ylabel(r'$\mu_\delta$ [mas/yr]', fontsize=9)
    ax2.set_title('QSO-only VPD  (arrows: pred → observed)', fontsize=10)
    ax2.legend(fontsize=7, loc='upper right')
    ax2.set_aspect('equal')

    # ── Panel 3: CMD with QSO markers ─────────────────────────────────────────
    ax3 = axes[2]
    bp_rp_arr = np.asarray(bp_rp, dtype=float)
    has_cmd   = np.isfinite(gmag) & np.isfinite(bp_rp_arr)

    ax3.scatter(bp_rp_arr[has_cmd & _ok_nomem], gmag[has_cmd & _ok_nomem],
                s=4, c='#aaaaaa', alpha=0.4, zorder=1)
    ax3.scatter(bp_rp_arr[has_cmd & _ok_mem], gmag[has_cmd & _ok_mem],
                s=6, c='steelblue', alpha=0.7, zorder=2)
    _cmd_qso = has_cmd & _ok_qso
    if _cmd_qso.any():
        ax3.scatter(bp_rp_arr[_cmd_qso], gmag[_cmd_qso],
                    s=80, c='gold', edgecolors='darkorange', linewidths=0.8,
                    zorder=5, marker='*', label=f'QSO anchors (N={_cmd_qso.sum()})')
        ax3.legend(fontsize=7, loc='lower right')
    ax3.invert_yaxis()
    ax3.set_xlabel('BP − RP [mag]', fontsize=9)
    ax3.set_ylabel('G [mag]', fontsize=9)
    ax3.set_title('CMD with QSO anchors', fontsize=10)

    out_path = plot_dir / 'qso_diagnostics.png'
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out_path.name}")


# ── Per-visit residual plots (before / after) ─────────────────────────────────

def _plot_pop_residual_maps(
    output_dir: Path,
    image_names: list[str],
    solver,
    r_before: np.ndarray,
    v_before: np.ndarray,
    r_after: np.ndarray,
    v_after: np.ndarray,
    C_vT_after: np.ndarray | None = None,
    prefix: str = 'final',
) -> None:
    """
    Per-visit 2-row scatter maps (v1 bp3m / pop-fit).
    Columns: dx_gdc, dy_gdc, dx/σ, dy/σ (latter pair when C_vT_after available).

    Geometry (JU, xys) is updated to the appropriate r_hat before each
    compute_gdc_residuals call to ensure correct Jacobians.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from collections import defaultdict as _defaultdict

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stage_labels = ['bp3m (before)', 'pop-fit (after)']
    nr    = solver.N_R
    saved = 0

    visit_groups: dict[str, list] = _defaultdict(list)
    for img in image_names:
        root = img[:-3] if img.endswith(('_hi', '_lo')) else img
        visit_groups[root].append(img)

    # Pre-compute GDC residuals for both stages.
    # IMPORTANT: JU and xys in each image's data dict are geometry-dependent
    # (_update_geometry writes them).  Must update geometry before each call.
    try:
        solver._update_geometry(r_before, v_before)
        gdc_before = solver.compute_gdc_residuals(r_before, v_before)
    except Exception as _exc:
        print(f"  WARNING: before-residuals failed — {_exc}")
        gdc_before = {}
    try:
        solver._update_geometry(r_after, v_after)
        # C_vT intentionally omitted: C_gdc_total gives measurement-only (HST+alpha)
        # uncertainty in GDC pixel units, which is the correct sigma for normalisation.
        gdc_after = solver.compute_gdc_residuals(r_after, v_after)
    except Exception as _exc:
        print(f"  WARNING: after-residuals failed — {_exc}")
        gdc_after = {}

    for root, imgs in visit_groups.items():
        rows_x  = [[], []]
        rows_y  = [[], []]
        rows_dx = [[], []]
        rows_dy = [[], []]
        sigma_dx_all: list = []
        sigma_dy_all: list = []
        total_n = 0
        total_n_possible = 0

        for img in imgs:
            d = solver._img_data.get(img)
            if d is None:
                continue
            use_any = d['use_for_fit'] | d.get('use_for_astrom', d['use_for_fit'])
            total_n_possible += int(d['n'])
            if not use_any.any():
                continue

            n_det = len(d['sidx'])
            for si, gdc in enumerate([gdc_before, gdc_after]):
                rd     = gdc.get(img, {})
                xc_all = rd.get('X_c',    np.zeros(n_det))
                yc_all = rd.get('Y_c',    np.zeros(n_det))
                dx_all = rd.get('dx_gdc', np.zeros(n_det))
                dy_all = rd.get('dy_gdc', np.zeros(n_det))
                rows_x [si].append(xc_all[use_any])
                rows_y [si].append(yc_all[use_any])
                rows_dx[si].append(dx_all[use_any])
                rows_dy[si].append(dy_all[use_any])

            rd_after = gdc_after.get(img, {})
            c_gdc_tot = rd_after.get('C_gdc_total')
            if c_gdc_tot is not None:
                sigma_dx_all.append(np.sqrt(np.maximum(c_gdc_tot[use_any, 0, 0], 0.0)))
                sigma_dy_all.append(np.sqrt(np.maximum(c_gdc_tot[use_any, 1, 1], 0.0)))

            total_n += int(use_any.sum())

        if total_n == 0:
            continue

        for si in range(2):
            rows_x [si] = np.concatenate(rows_x [si]) if rows_x [si] else np.array([])
            rows_y [si] = np.concatenate(rows_y [si]) if rows_y [si] else np.array([])
            rows_dx[si] = np.concatenate(rows_dx[si]) if rows_dx[si] else np.array([])
            rows_dy[si] = np.concatenate(rows_dy[si]) if rows_dy[si] else np.array([])

        sigma_dx  = np.concatenate(sigma_dx_all) if sigma_dx_all else None
        sigma_dy  = np.concatenate(sigma_dy_all) if sigma_dy_all else None
        has_sigma = (sigma_dx is not None
                     and np.any(np.isfinite(sigma_dx) & (sigma_dx > 0)))

        # Colorbar limits: use 68% spread (p84 - p16) / 2 of the after residuals,
        # floored at 0.01 px to avoid degenerate colorbars.
        _after_dx = rows_dx[1][np.isfinite(rows_dx[1])]
        _after_dy = rows_dy[1][np.isfinite(rows_dy[1])]
        def _half68(v):
            if len(v) < 4:
                return 0.05
            return max(float((np.percentile(v, 84) - np.percentile(v, 16)) / 2), 0.01)
        _vc = max(_half68(_after_dx), _half68(_after_dy))
        _vc_sig = 2.0

        n_cols = 4 if has_sigma else 2
        fig, axes = plt.subplots(2, n_cols, figsize=(n_cols * 5, 7),
                                 sharex=True, sharey=True,
                                 gridspec_kw={'hspace': 0.08, 'wspace': 0.06})
        if axes.ndim == 1:
            axes = axes[np.newaxis, :]

        fig.suptitle(f'{root}  n={total_n}/{total_n_possible} (used/total Gaia-matched)',
                     fontsize=10, y=0.99)

        for row_i, stage_lbl in enumerate(stage_labels):
            raw_pairs = [(rows_dx[row_i], 'dx_gdc (px)'),
                         (rows_dy[row_i], 'dy_gdc (px)')]
            if has_sigma:
                _sx = np.where(sigma_dx > 0, sigma_dx, np.nan)
                _sy = np.where(sigma_dy > 0, sigma_dy, np.nan)
                sig_pairs = [(rows_dx[row_i] / _sx, 'dx / σ_x'),
                             (rows_dy[row_i] / _sy, 'dy / σ_y')]
            else:
                sig_pairs = []
            all_pairs = raw_pairs + sig_pairs
            clims = [(-_vc, _vc)] * 2 + [(-_vc_sig, _vc_sig)] * len(sig_pairs)

            for col_i, ((vals, clbl), (vmin, vmax)) in enumerate(zip(all_pairs, clims)):
                ax = axes[row_i, col_i]
                ax.set_facecolor('#D8D8D8')
                ax.grid(True, which='major', color='white', linewidth=0.7, zorder=0)
                ax.grid(True, which='minor', color='white', linewidth=0.3, zorder=0)
                ax.minorticks_on()
                sc = ax.scatter(rows_x[row_i], rows_y[row_i], c=vals,
                                cmap='RdYlBu_r', vmin=vmin, vmax=vmax,
                                s=10, alpha=0.8, linewidths=0,
                                rasterized=True, zorder=2)
                cb = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
                cb.ax.tick_params(labelsize=7)
                if row_i == 0:
                    ax.set_title(clbl, fontsize=10, pad=4)
                ax.text(0.02, 0.97, stage_lbl, transform=ax.transAxes,
                        va='top', ha='left', fontsize=8,
                        bbox=dict(facecolor='white', alpha=0.75, pad=2, edgecolor='none'))
                ax.tick_params(labelsize=8)
                if col_i == 0:
                    ax.set_ylabel('y_raw (px)', fontsize=8)
                if row_i == 1:
                    ax.set_xlabel('x_raw (px)', fontsize=8)

        plt.savefig(output_dir / f'{prefix}_{root}.png', dpi=120, bbox_inches='tight')
        plt.close(fig)
        saved += 1

    print(f"  Saved {saved} residual map(s) to {output_dir}/")


# ── Soft-weight diagnostic plot ───────────────────────────────────────────────


def _plot_member_selection_panels(
    gaia_catalog, member_mask, pm_free, plx_free,
    field_dir, out_path, seed_mask=None, mu_pop=None,
    min_pair: int = 20, vpd_zoom: float = 3.0,
):
    """Final-membership panels: VPD, Gaia CMD, HST CMDs, colour-colour,
    parallax vs G — grey non-members, red members, orange = seeded but
    rejected. Mirrors notebook 07_member_selection's panel construction
    (keep the two in sync).
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from itertools import combinations

    n = len(gaia_catalog)
    gmag  = gaia_catalog['gmag'].to_numpy(float)
    bp_rp = (gaia_catalog['bp_rp'].to_numpy(float)
             if 'bp_rp' in gaia_catalog.columns else np.full(n, np.nan))

    # HST photometry from the validator catalogue, keyed by Gaia_id
    hst_mags: dict[str, np.ndarray] = {}
    # 11-29: keyed / recorded; 12-27: the catalogue of every image telescope of the run
    _mf_cmc = __import__('bp3m.match_files', fromlist=['path'])
    if any(p.exists() for p in _mf_cmc.field_paths(Path(field_dir), 'cross_match_catalog')):
        try:
            _cat  = _mf_cmc.read_field_csv(Path(field_dir), 'cross_match_catalog', dtype={'gaia_source_id': 'Int64'})[0]
            # 12-28: rows without a Gaia id (stars known from another survey only) are left out here and counted;
            # read as int64 one such row made the whole catalogue unusable.  'Int64' keeps every digit.
            _noid = (_cat['gaia_source_id'].isna() | (_cat['gaia_source_id'] == 0).fillna(False)).to_numpy(bool)
            if _noid.any():
                print(f"    (panels: {int(_noid.sum())} rows without a Gaia id in cross_match_catalog left out)")
            _cat  = _cat[~_noid].astype({'gaia_source_id': np.int64})
            _wide = (_cat.pivot_table(index='gaia_source_id',
                                      columns='filter_camera',
                                      values='mag_norm_wmean', aggfunc='first'))
            _gids = gaia_catalog['Gaia_id'].to_numpy(np.int64)
            for band in _wide.columns:
                _ser = _wide[band]
                hst_mags[str(band)] = (
                    pd.Series(_gids).map(_ser).to_numpy(float))
        except Exception as _exc:
            print(f"    (cross_match_catalog.csv unusable for panels: {_exc})")

    _WL = {'F275W': 275, 'F336W': 336, 'F390W': 390, 'F435W': 435,
           'F438W': 438, 'F475W': 475, 'F555W': 555, 'F606W': 606,
           'F625W': 625, 'F775W': 775, 'F814W': 814, 'F850LP': 900,
           'F110W': 1100, 'F125W': 1250, 'F160W': 1600}
    bands = sorted(hst_mags, key=lambda b: _WL.get(b.split('/')[0].upper(), 9999))

    def _n_joint(*arrs):
        m = np.ones(n, bool)
        for a in arrs:
            m &= np.isfinite(a)
        return int(m.sum())

    # Compact band labels: filter alone when unique, else filter/camera.
    _filt_counts: dict[str, int] = {}
    for _b in bands:
        _filt_counts[_b.split('/')[0]] = _filt_counts.get(_b.split('/')[0], 0) + 1

    def _short(b):
        parts = b.split('/')
        return parts[0] if _filt_counts.get(parts[0], 1) == 1 or len(parts) == 1 \
            else f'{parts[0]}/{parts[1]}'

    panels = [('VPD (pop-fit free PM)', pm_free[:, 0], pm_free[:, 1],
               'pmra [mas/yr]', 'pmdec [mas/yr]', False)]
    if np.isfinite(bp_rp).any():
        panels.append(('Gaia CMD', bp_rp, gmag, 'BP − RP', 'G', True))
    for i in range(len(bands)):
        for j in range(i + 1, len(bands)):
            b, r = bands[i], bands[j]
            # Same-filter cross-camera colours are 0 by construction: the
            # validator's per-source stats are grouped by FILTER, so both
            # filter_camera rows carry the identical mag_norm_wmean.
            if b.split('/')[0] == r.split('/')[0]:
                continue
            if _n_joint(hst_mags[b], hst_mags[r]) < min_pair:
                continue
            panels.append((f'{_short(b)} − {_short(r)} CMD',
                           hst_mags[b] - hst_mags[r], hst_mags[r],
                           f'{_short(b)} − {_short(r)}', _short(r), True))
    for b1, b2, b3 in combinations(bands, 3):
        if len({b.split('/')[0] for b in (b1, b2, b3)}) < 3:
            continue
        if _n_joint(hst_mags[b1], hst_mags[b2], hst_mags[b3]) < min_pair:
            continue
        s1, s2, s3 = _short(b1), _short(b2), _short(b3)
        panels.append((f'({s1}−{s2}) vs ({s2}−{s3})',
                       hst_mags[b1] - hst_mags[b2], hst_mags[b2] - hst_mags[b3],
                       f'{s1} − {s2}', f'{s2} − {s3}', False))
    panels.append(('Parallax', gmag, plx_free, 'G', 'parallax [mas]', False))

    ncol = 3
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 4.0 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax, (title, x, y, xl, yl, inv) in zip(axes, panels):
        xv = np.asarray(x, float); yv = np.asarray(y, float)
        fin = np.isfinite(xv) & np.isfinite(yv)
        if seed_mask is not None:
            # Four-way designation: seed membership × final membership
            _cats = [
                (~seed_mask & ~member_mask, dict(s=4, c='0.75', lw=0),
                 'Seed non-member, rejected'),
                (~seed_mask & member_mask, dict(s=10, c='royalblue', lw=0),
                 'Seed non-member, accepted'),
                (seed_mask & ~member_mask,
                 dict(s=14, facecolors='none', edgecolors='darkorange', lw=0.8),
                 'Seed member, rejected'),
                (seed_mask & member_mask, dict(s=8, c='crimson', lw=0),
                 'Seed member, accepted'),
            ]
        else:
            _cats = [
                (~member_mask, dict(s=4, c='0.75', lw=0), 'non-member'),
                (member_mask, dict(s=8, c='crimson', lw=0), 'member'),
            ]
        for _m, _kw, _lbl in _cats:
            ax.scatter(xv[fin & _m], yv[fin & _m], label=_lbl, **_kw)
        ax.set_xlabel(xl); ax.set_ylabel(yl)
        _ttl = f'{title}  ({int((fin & member_mask).sum())} mem)'
        ax.set_title(_ttl, fontsize=9 if len(_ttl) > 45 else 10)
        if inv:
            ax.invert_yaxis()
        if title.startswith('VPD'):
            _cx, _cy = ((float(mu_pop[0]), float(mu_pop[1]))
                        if mu_pop is not None else (0.0, 0.0))
            ax.plot([_cx], [_cy], marker='+', ms=14, c='k', mew=1.5, zorder=5)
            ax.set_xlim(_cx - vpd_zoom, _cx + vpd_zoom)
            ax.set_ylim(_cy - vpd_zoom, _cy + vpd_zoom)
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    axes[0].legend(fontsize=8, loc='upper right')
    fig.suptitle(f'Final members: {int(member_mask.sum())} of {n} stars',
                 y=1.001)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return out_path


def _plot_soft_weights_pop(
    z_weights_final: dict,
    p3_active: dict,
    solver,
    image_names: list[str],
    plot_dir: Path,
    student_t_nu: float,
    z_threshold: float = 0.8,
) -> None:
    """
    Two-panel diagnostic for Phase 4 soft-weight IRLS results.

    Left:  histogram of z values split by Phase-3-active vs re-admitted.
    Right: per-image bar chart of N_possible / N_threshold / N_eff,
           sorted by N_eff descending.

    Saved to plot_dir / 'soft_weights_diagnostic.png'.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    all_z        = []   # z values for threshold-passing detections
    all_p3       = []   # True if the detection was already active in Phase 3
    neff_per     = {}   # {img: (n_possible, n_thresh, n_eff)}

    for img in image_names:
        z = z_weights_final.get(img) if z_weights_final else None
        d = solver._img_data.get(img)
        if z is None or d is None:
            continue

        # Threshold-passing mask: detections that participate (z > 0 or use_for_fit)
        survivors = np.asarray(d['use_for_fit'], dtype=bool) | np.asarray(
            d.get('use_for_astrom', d['use_for_fit']), dtype=bool)
        p3_was_active = np.asarray(
            p3_active.get(img, np.zeros(len(z), dtype=bool)), dtype=bool)

        z_surv  = z[survivors]
        p3_surv = p3_was_active[survivors]
        all_z.extend(z_surv.tolist())
        all_p3.extend(p3_surv.tolist())

        n_possible = int(d['n'])
        n_thresh   = int(survivors.sum())
        n_eff      = float(z_surv.sum())
        neff_per[img] = (n_possible, n_thresh, n_eff)

    all_z  = np.array(all_z)
    all_p3 = np.array(all_p3, dtype=bool)

    n_thresh_total   = len(all_z)
    n_possible_total = sum(v[0] for v in neff_per.values())
    n_eff_total      = float(all_z.sum())
    pct = 100.0 * n_eff_total / max(n_thresh_total, 1)

    # Merge _hi/_lo chip pairs into per-FLC totals for the bar chart
    flc_per = {}   # {root: (n_possible, n_thresh, n_eff)}
    for img, (np_, nt, ne) in neff_per.items():
        root = img[:-3] if img.endswith(('_hi', '_lo')) else img
        if root in flc_per:
            flc_per[root] = (flc_per[root][0] + np_,
                             flc_per[root][1] + nt,
                             flc_per[root][2] + ne)
        else:
            flc_per[root] = (np_, nt, ne)

    flcs_sorted = sorted(flc_per, key=lambda i: flc_per[i][2], reverse=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # ── Left: z histogram ────────────────────────────────────────────────────
    ax = axes[0]
    bins = np.linspace(0, 1, 51)
    if all_p3.any():
        ax.hist(all_z[all_p3],  bins=bins, alpha=0.6, label='Phase-3 active',
                color='steelblue')
    if (~all_p3).any():
        ax.hist(all_z[~all_p3], bins=bins, alpha=0.6, label='Re-admitted (Phase 4)',
                color='darkorange')
    ax.axvline(z_threshold, color='red', lw=1, ls='--', label=f'z={z_threshold:.2f} threshold')
    ax.set_xlabel('z  (Student-t weight)')
    ax.set_ylabel('N detections')
    ax.set_title('Detection weight distribution')
    ax.legend(fontsize=9)

    # ── Right: N_possible / N_threshold / N_eff per FLC ──────────────────────
    ax2 = axes[1]
    x   = np.arange(len(flcs_sorted))
    nposs_vals   = [flc_per[r][0] for r in flcs_sorted]
    nthresh_vals = [flc_per[r][1] for r in flcs_sorted]
    neff_vals    = [flc_per[r][2] for r in flcs_sorted]
    ax2.bar(x, nposs_vals,   color='lightgrey',      label='N_possible (in solver)')
    ax2.bar(x, nthresh_vals, color='cornflowerblue', alpha=0.8, label='N_threshold')
    ax2.bar(x, neff_vals,    color='steelblue',      alpha=0.9, label='N_eff (Σz)')
    ax2.set_xticks(x)
    ax2.set_xticklabels(flcs_sorted, rotation=45, ha='right', fontsize=7)
    ax2.set_ylabel('Detections (both chips combined)')
    ax2.set_title('N_possible / N_threshold / N_eff per FLC (sorted by N_eff)')
    ax2.legend(fontsize=9)

    fig.suptitle(
        f'Soft-weight IRLS: detection weights (ν={student_t_nu:.0f})\n'
        f'N_possible={n_possible_total}  N_threshold={n_thresh_total}  '
        f'N_eff={n_eff_total:.0f} ({pct:.1f}%)',
        fontsize=11,
    )
    fig.tight_layout()
    out = Path(plot_dir) / 'soft_weights_diagnostic.png'
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"    Saved: {out}")


def _restrict_to_members(solver, image_names: list, member_sidx: np.ndarray) -> None:
    """Set use_for_fit=False for all detections belonging to non-member stars.

    Called each iteration when --fit_members_only is active.  Updates
    gaia_n_hst_used to reflect the new active set.
    """
    is_member = np.zeros(solver.n_stars, dtype=bool)
    is_member[member_sidx] = True
    for img in image_names:
        d = solver._img_data.get(img)
        if d is None:
            continue
        sidx_img = d['sidx']
        old_use  = np.asarray(d['use_for_fit'], dtype=bool)
        new_use  = old_use & is_member[sidx_img]
        d['use_for_fit'] = new_use
        if 'use_for_astrom' in d:
            d['use_for_astrom'] = np.asarray(d['use_for_astrom'], dtype=bool) & is_member[sidx_img]
    solver.gaia_n_hst_used[:] = 0
    for img in image_names:
        d = solver._img_data.get(img)
        if d is None:
            continue
        use_any = d['use_for_fit'] | d.get('use_for_astrom', d['use_for_fit'])
        np.add.at(solver.gaia_n_hst_used, d['sidx'][use_any], 1)


def _read_member_seed(path):
    """Parse a notebook-07/08 member seed CSV.  Returns (ids, source_indices):
    ids are Gaia source ids, or the deterministic synthetic id -(source_index+1)
    for HST-only rows of a v2 seed; source_indices (v2 only) are the
    master_combined_v2 rows, for the loader's cap exemption."""
    _seed = pd.read_csv(Path(path), dtype={'gaia_source_id': np.int64})
    if 'trusted' in _seed.columns:
        _seed = _seed[_seed['trusted'].astype(bool)]
    if 'source_index' in _seed.columns:
        _sgid = (_seed['gaia_source_id'].to_numpy(np.int64)
                 if 'gaia_source_id' in _seed.columns
                 else np.zeros(len(_seed), np.int64))
        _ssrc = pd.to_numeric(_seed['source_index'],
                              errors='coerce').fillna(-1).astype(np.int64)
        ids = [int(g) if g != 0 else int(-(si + 1)) for g, si in zip(_sgid, _ssrc)]
        return ids, set(int(si) for si in _ssrc if si >= 0)
    return [int(g) for g in _seed['gaia_source_id'].values], set()


def _resolve_member_seed(data_root, field_name, data_source, member_seed_csv,
                         use_member_seed, freeze_member_seed):
    """--use_member_seed / --freeze_member_seed: auto-locate the CSV written by
    notebook 07_member_selection (v1) / 08_member_selection_v2 (master_v2)."""
    if member_seed_csv is not None or not (use_member_seed or freeze_member_seed):
        return member_seed_csv
    # 11-28 (audit F16): master_v2 auto-locates ONLY member_seed_v2.csv; the silent fallback to the v1 seed (member_seed.csv,
    # drawn on another catalogue) is gone -- pass it explicitly with --member_seed_csv to use it on purpose
    _seed_cands = ([data_root / field_name / 'member_seed_v2.csv']
                   if data_source == 'master_v2'
                   else [data_root / field_name / 'member_seed.csv'])
    found = next((c for c in _seed_cands if c.exists()), None)
    if found is None and data_source == 'master_v2' and (data_root / field_name / 'member_seed.csv').exists():
        raise FileNotFoundError(f"use_member_seed/freeze_member_seed (master_v2): no member_seed_v2.csv in "
                                f"{data_root / field_name}; only the v1 seed member_seed.csv exists -- pass it with "
                                f"--member_seed_csv to use it on purpose (no silent fallback, 11-28)")
    if found is None:
        raise FileNotFoundError(
            f"use_member_seed/freeze_member_seed: no seed found at "
            f"{' or '.join(str(c) for c in _seed_cands)} — draw and save "
            f"one with notebook 07_member_selection (v1) / "
            f"08_member_selection_v2 (master_v2) first.")
    return found


def _admit_seed_detections(solver, image_names: list, seed_sidx: np.ndarray,
                           hst_only_glob: np.ndarray, as_fit: bool) -> tuple:
    """Frozen user seed (2026-09-17): HST-only sources enter the solver as
    synthetic 2p stars and the construction-time admission filter
    (ruwe/q_hst/resid) rejects nearly all of them, so their detections are
    neither fit nor astrometry detections, their PMs never leave the diffuse
    prior, n_hst == 0 and they can never be members (NGC_185: 43,177 of 43,425
    HST-only sources excluded; 4,248 of 40,244 seed stars counted as members
    although 39,943 have >= 3 epochs over 11 yr).

    Every detection of a seed star that passes the solver's hard ceiling
    (use_for_fit_max: initial residual <= 100 px) becomes an astrometry
    detection, so the star's PM is solved from its epochs and membership can
    tie it to mu_pop; with the members-fit modes it also becomes a fit
    detection so the member constrains the alignment across epochs.
    Returns (n_new_astrom, n_new_fit)."""
    is_seed = np.zeros(solver.n_stars, dtype=bool)
    is_seed[np.asarray(seed_sidx, int)] = True
    n_ast = n_fit = 0
    for img in image_names:
        d = solver._img_data.get(img)
        if d is None:
            continue
        sidx = d['sidx']
        sel = is_seed[sidx] & hst_only_glob[sidx]
        if 'use_for_fit_max' in d:
            sel &= np.asarray(d['use_for_fit_max'], dtype=bool)
        if 'det_quality_ok' in d:
            sel &= np.asarray(d['det_quality_ok'], dtype=bool)
        if not sel.any():
            continue
        use_fit = np.asarray(d['use_for_fit'], dtype=bool)
        use_ast = np.asarray(d.get('use_for_astrom', use_fit), dtype=bool)
        new_ast = use_ast | sel
        n_ast += int((new_ast & ~use_ast).sum())
        d['use_for_astrom'] = new_ast
        if as_fit:
            new_fit = use_fit | sel
            n_fit += int((new_fit & ~use_fit).sum())
            d['use_for_fit'] = new_fit
    return n_ast, n_fit


def _promote_hst_members(solver, image_names: list, member_sidx: np.ndarray,
                         hst_only_glob: np.ndarray, all_hst: bool = False) -> int:
    """--hst_members_fit: HST-only MEMBER detections become fit detections.

    A member's PM is tied to mu_pop by the population prior, which makes it a
    frame reference exactly like a Gaia star with a known PM; leaving these
    detections astrometry-only while their PMs still feed the mu_pop update
    gives the joint (r, mu_pop) iteration two different objectives and no
    common fixed point.  HST-only stars that are NOT members stay (or become
    again) astrometry-only.  Idempotent; composes with _restrict_to_members.
    all_hst=True (--hst_all_fit): EVERY HST-only detection (member or not)
    becomes a fit detection; non-members keep their diffuse PM prior, so they
    constrain the per-image geometry but not the frame's PM zero-point.
    Returns the number of newly promoted detections.
    """
    is_member = np.zeros(solver.n_stars, dtype=bool)
    is_member[member_sidx] = True
    n_prom = 0
    for img in image_names:
        d = solver._img_data.get(img)
        if d is None:
            continue
        sidx = d['sidx']
        hst_img = hst_only_glob[sidx]
        mem_img = is_member[sidx]
        use_fit = np.asarray(d['use_for_fit'], dtype=bool)
        use_ast = np.asarray(d.get('use_for_astrom', use_fit), dtype=bool)
        if all_hst:
            new_fit = use_fit | (use_ast & hst_img)
        else:
            promote = use_ast & hst_img & mem_img
            new_fit = (use_fit & ~(hst_img & ~mem_img)) | promote
        n_prom += int((new_fit & ~use_fit).sum())
        d['use_for_fit'] = new_fit
    return n_prom



MEMBER_ASTROM_ONLY_MODES = ('keep', 'drop', 'promote')


def _unify_member_detections(solver, image_names: list, member_sidx: np.ndarray, mode: str):
    """12-23 (audit POP-01 / YP-09, test T5): member detections that feed the star terms (and so mu_pop) but not the image
    equations ("astrometry-only": use_for_astrom and not use_for_fit) are either removed from both ('drop') or put into both
    ('promote').  'keep' does nothing (the behaviour until now).

    'promote' respects the same screens as the other promotions (use_for_fit_max, det_quality_ok); a member detection that
    cannot be promoted is dropped, so that no member detection is left in one set of equations only.
    Monotone: a detection dropped or promoted here stays so if its star later leaves the member list.
    Returns (n_dropped, n_promoted) of this call."""
    if mode not in MEMBER_ASTROM_ONLY_MODES:
        raise ValueError(f'member_astrom_only: {mode!r} is not one of {MEMBER_ASTROM_ONLY_MODES}')
    if mode == 'keep':
        return 0, 0
    is_member = np.zeros(solver.n_stars, dtype=bool)
    is_member[np.asarray(member_sidx, int)] = True
    n_drop = n_prom = 0
    for img in image_names:
        d = solver._img_data.get(img)
        if d is None or 'use_for_astrom' not in d:
            continue
        use_fit = np.asarray(d['use_for_fit'], dtype=bool)
        use_ast = np.asarray(d['use_for_astrom'], dtype=bool)
        mixed = is_member[d['sidx']] & use_ast & ~use_fit
        if not mixed.any():
            continue
        elig = np.zeros_like(mixed)
        if mode == 'promote':
            elig = mixed.copy()
            for k in ('use_for_fit_max', 'det_quality_ok'):
                if k in d:
                    elig &= np.asarray(d[k], dtype=bool)
        d['use_for_fit'] = use_fit | elig
        d['use_for_astrom'] = use_ast & ~(mixed & ~elig)
        n_prom += int(elig.sum()); n_drop += int((mixed & ~elig).sum())
    return n_drop, n_prom


# ── Main function ─────────────────────────────────────────────────────────────

def _posthoc_sigma_int(bp3m_dir, output_pfr, mu):
    """Post-hoc intrinsic PM dispersion (per axis): with alignment, members,
    and mu_pop frozen, maximise the 1-D profile likelihood

        L(sigma) = prod_i N(pm_i - mu_pop; 0, sigma_q_i^2 + sigma^2)

    over the pop-fit MEMBERS using the UNSHRUNK per-star PMs from the source
    bp3m solve (diffuse Gaia priors — the pop-fit member posteriors are
    LVD-shrunk toward mu_pop and would bias sigma low).  Approximation: the
    source solve's alignment differs slightly from the pop-fit-refined one.
    Writes sigma_int.json; no sampler needed (user-approved quick method).
    """
    import pandas as _pd
    from scipy.optimize import minimize_scalar as _mins
    try:
        pf = _pd.read_csv(output_pfr / 'stellar_astrometry.csv')
        src = _pd.read_csv(Path(bp3m_dir) / 'stellar_astrometry.csv')
    except FileNotFoundError:
        return
    if 'is_member' not in pf.columns:
        return
    ids = set(pf.loc[pf.is_member.astype(bool), 'Gaia_id'].astype(np.int64))
    from bp3m.star_flags import of_table as _misfit_of
    from bp3m.star_flags import n_detections_used as _n_used      # 12-27 (review 235): any telescope
    u = src[(_n_used(src) > 0) & ~src.prior_fallback.astype(bool) & ~_misfit_of(src)]      # 12-23 (audit SH-1)
    keep = set(u.Gaia_id.astype(np.int64)) & ids          # usability flags from the source run
    if 'gaia_only' in pf.columns:                         # src_1116_gonly: Gaia-only members (no detection; posterior = Gaia prior)
        keep |= set(pf.loc[pf.gaia_only.astype(bool), 'Gaia_id'].astype(np.int64)) & ids
    # Per-star PMs and errors from THIS solve (its alignment, its pos_err_floor, its alpha),
    # diffuse prior for every star.  Until 2026-09-25 they were read from the source v1
    # table, so --pos_err_floor never reached sigma_int / MAD / quoted sigma.
    if {'pmra_bp3m_free', 'sigma_pmra_bp3m_free'}.issubset(pf.columns):
        m = pf[pf.Gaia_id.astype(np.int64).isin(keep)].rename(columns={
            'pmra_bp3m_free': 'pmra_bp3m_u', 'pmdec_bp3m_free': 'pmdec_bp3m_u',
            'sigma_pmra_bp3m_free': 'sigma_pmra_bp3m_u', 'sigma_pmdec_bp3m_free': 'sigma_pmdec_bp3m_u'})
        _pm_src = 'this pop-fit solve, diffuse-prior posteriors'
    else:
        m = u[u.Gaia_id.astype(np.int64).isin(ids)].rename(columns={
            'pmra_bp3m': 'pmra_bp3m_u', 'pmdec_bp3m': 'pmdec_bp3m_u',
            'sigma_pmra_bp3m': 'sigma_pmra_bp3m_u', 'sigma_pmdec_bp3m': 'sigma_pmdec_bp3m_u'})
        _pm_src = 'source bp3m run (fallback: pop-fit table has no free sigmas)'
    if len(m) < 20:
        return
    out = {'n_members_used': int(len(m)),
           'method': 'profile-MLE, frozen mu_pop/members, unshrunk PMs',
           'pm_source': _pm_src}
    _smad = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
    _mean = None
    if _PERSP is not None:                  # each member about its own perspective mean A_i mu + mu_r b_i
        _pm_meta = _PERSP['meta']
        _Am, _bm = perspective_field(m['ra'].to_numpy(float), m['dec'].to_numpy(float), _pm_meta['ra0'], _pm_meta['dec0'])
        _mean = (np.einsum('nij,j->ni', _Am, [mu['mu_pop_ra_masyr'], mu['mu_pop_dec_masyr']]) + _PERSP['mu_r'] * _bm)
        out['perspective'] = True
    for _k, (ax, mu0) in enumerate((('ra', mu['mu_pop_ra_masyr']),
                                    ('dec', mu['mu_pop_dec_masyr']))):
        pm = m[f'pm{ax}_bp3m_u'].to_numpy(float)
        sq = m[f'sigma_pm{ax}_bp3m_u'].to_numpy(float)
        _g = np.isfinite(pm) & np.isfinite(sq) & (sq > 0)
        pm, sq = pm[_g], sq[_g]
        d = pm - (mu0 if _mean is None else _mean[_g, _k])
        s_mad = _smad(pm if _mean is None else d)
        dec_mad = float(np.sqrt(max(s_mad ** 2 - np.median(sq) ** 2, 0.0)))

        def _nll(sig):
            v = sq ** 2 + sig ** 2
            return 0.5 * np.sum(d ** 2 / v + np.log(v))
        res = _mins(_nll, bounds=(0.0, 1.0), method='bounded')
        s_hat = float(res.x if res.x > 1e-4 else 0.0)
        lo = hi = s_hat
        grid = np.linspace(0.0, 1.0, 2001)
        ok = np.array([_nll(g) for g in grid]) <= res.fun + 0.5
        if ok.any():
            lo, hi = float(grid[ok][0]), float(grid[ok][-1])
        out[f'sigma_int_{ax}_masyr'] = s_hat
        out[f'sigma_int_{ax}_68lo'] = lo
        out[f'sigma_int_{ax}_68hi'] = hi
        out[f'sigma_mad_{ax}'] = float(s_mad)
        out[f'sigma_mad_deconv_{ax}'] = dec_mad
        out[f'median_sigma_quoted_{ax}'] = float(np.median(sq))
        print(f"  sigma_int({ax}): MLE {s_hat*1e3:.1f} "
              f"[68%: {lo*1e3:.1f}-{hi*1e3:.1f}] uas/yr  "
              f"(MAD {s_mad*1e3:.1f}, deconv {dec_mad*1e3:.1f}, "
              f"med sigma_q {np.median(sq)*1e3:.1f})")
    _floor = mu.get('sigma_pm_masyr')
    if _floor:
        out['sigma_pm_prior_masyr'] = float(_floor)
        print(f"  (population prior / vlos-scale floor: {_floor*1e3:.1f} uas/yr)")
    with open(output_pfr / 'sigma_int.json', 'w') as _f:
        json.dump(out, _f, indent=2)
    print("  Saved: sigma_int.json")


# Galaxy anchors (2026-10-04): master_combined_v2 rows (source_index) of confirmed background galaxies, treated exactly
# like vetted QSO anchors -- secular-aberration PM prior + zero parallax at the QSO widths, barred from membership.
# Set from main() (--galaxy_anchors CSV with a source_index column); positions normally come from
_EXCLUDE_IMAGES = None     # --exclude_images (epoch / program subset tests)
# --position_overrides (forward-model eGSF centres with calibrated errors).
_GALAXY_ANCHOR_SI: "set | None" = None
_GAIA_ERROR_SCALE: float = 1.0      # --gaia_error_scale (1 = unchanged)

def run_pop_fit(
    output_dir: Path,
    field_name: str,
    bp3m_results_name: "str | None" = None,
    sigma_pm: float = 0.0075,
    plx_pop: float = 0.003873,
    sigma_plx_tot: float = 0.0001425,
    fit_plx_offset: bool = False,
    use_euclid: bool = False,
    euclid_dir=None,
    euclid_prior_inflate: float = 10.0,
    euclid_tag=None,
    plx_offset_prior_sigma: float = 0.1,
    mu_pop_prior_sigma: float = 0.5,
    n_iter_mu: int = 20,
    n_iter_joint: int = 20,
    n_iter_alpha: int = 20,
    alpha_damp: float = 0.5,
    n_iter_phase4: int = 0,
    phase4_mode: str = 'hard',
    student_t_nu: float = 50.0,
    z_threshold: float = 0.8,
    member_sigma_clip: float = 3.0,
    pm_sys_floor: float = 0.2,
    max_sigma_free_pm: float = 1.0,
    fit_members_only: bool = False,
    mu_pop_init: tuple[float, float] | None = None,
    mu_pop_init_source: str | None = None,
    member_seed_csv: "Path | str | None" = None,
    use_member_seed: bool = False,
    freeze_member_seed: bool = False,
    seed_preclip: float | None = None,
    seed_preclip_max_sigma: float = 1.0,
    photometric_veto: "Path | str | None" = None,
    freeze_mu_pop_init: bool = False,
    poly_order: int | None = None,
    no_plots: bool = False,
    plot_residuals: bool = False,
    fit_cte: bool = False,
    fit_cte_v2: bool = False,
    cte_v2_n_iter: int = 5,
    cte_v2_time_order: int = 1,
    cte_v2_group: str = 'filter',
    cte_v2_sigma_gamma: float = 0.03,
    cte_v2_method: str = 'newton',
    cte_v2_sigma_filter: float = 0.015,
    cte_v2_diag: bool = False,
    cte_mag_poly_order: int = 3,
    cte_spatial_order: int = 2,
    cte_time_poly_order: int = 0,
    cte_n_iter: int = 10,
    lib_dir: "Path | None" = None,
    use_qso_anchors: bool = True,
    qso_anchors_csv: "Path | str | list | None" = None,
    data_source: str = 'v1',
    hst_max_pm_unc: float = 5.0,
    hst_min_detect: int = 3,
    hst_max_per_image: int = 1000,
    det_chi2_threshold_v2: float | None = None,
    members_hst_only: bool = False,
    members_5p_only: bool = False,
    mu_pop_prior_from_modes: bool = False,
    member_prior_csv: "str | None" = None,
    member_prior_col: str = 'P_prior_dwarf',
    member_prior_id_col: str = 'source_id',
    member_prior_clip: float = 0.01,
    member_prior_missing: str = 'seed',
    member_prior_bg_floor: float = 1.0,
    keep_untrusted_members: bool = False,
    member_bp_rp_min: "float | None" = None,
    member_bp_rp_max: "float | None" = None,
    hst_members_fit: bool = False,
    member_astrom_only: str = 'keep',
    hst_all_fit: bool = False,
    pos_corr_table: "str | None" = None,
    pos_corr_model: "str | None" = None,
    pos_err_floor: "float | None" = None,
    poly_prior_px: "float | None" = None,
    restrict_filters: "list[str] | None" = None,
    restrict_instdet: "list[str] | None" = None,
    restrict_images: "str | None" = None,
    gaia_model: "str | None" = None,
    gaia_csv_override: "list | None" = None,
    perspective: "dict | None" = None,
    euclid_cli_explicit: bool = False,
    lvd_key: "str | None" = None,
    lvd_dir: "str | None" = None,
    lvd_params: "dict | None" = None,
) -> Path:
    """
    Run population PM fitting.

    Data loading mirrors run_alignment.py exactly:
      load_image_data_flc → split_images_by_ccd → build_index_maps → BP3MSolver
    v1 r_hat, alpha, and use_for_fit flags are loaded from BP3M_results/.
    """
    from bp3m.data_loader_flc import load_image_data_flc
    from bp3m.data_loader_flc import build_index_maps, split_images_by_ccd
    from bp3m.solver import BP3MSolver

    global _PERSP
    _PERSP = None             # module state is per run; set below once the star list exists (--perspective)
    global _RCUT
    _RCUT = None              # src_1116_rcut: set below once the star list exists (BP3M_MEMBER_MAX_RELL_RH)
    global _GONLY
    _GONLY = None             # src_1116_gonly: set below when Gaia-only stars are added
    if perspective is not None and fit_cte_v2 and cte_v2_method == 'fixed_point':
        raise NotImplementedError('--perspective with --cte_v2_method fixed_point: its gamma step marginalises mu_pop '
                                  'with a constant member mean; use the default newton method')
    if perspective is not None and fit_cte:
        raise NotImplementedError('--perspective with the legacy --fit_cte phase is not implemented; use --fit_cte_v2')
    t_start   = time.time()
    data_root  = Path(output_dir)
    if data_source == 'master_v2':
        # Joint pop-fit over the v2 master catalog (incl. HST-only stars):
        # warm start, alpha, and use flags come from BP3M_v2_results, which
        # shares the v1 output file contract.
        # 12-02: the v2 of the named (or the release's default) v1: BP3M_v2_results<sfx> (was hard-coded BP3M_v2_results,
        # so a suffixed / DR4 v1 chain read the field's default DR3 v2); data_loader_master reads the same chain via result_dirs
        from bp3m import gaia_release as _gr_pf
        from bp3m.pipeline import result_dirs as _rd_pf
        _v1n = bp3m_results_name or _gr_pf.default_upstream(data_root / field_name, 'BP3M_results')
        _rd_pf.set_from_v1(_v1n)
        bp3m_dir   = data_root / field_name / _rd_pf.v2()
        output_pfr = data_root / field_name / ('BP3M_pop_fit_v2_results' + _rd_pf.suffix_of(_v1n))
    else:
        if not bp3m_results_name:        # 12-02 (user): no v1 named -> the release's (BP3M_results / BP3M_results_dr4)
            from bp3m import gaia_release as _gr_pf
            bp3m_results_name = _gr_pf.default_upstream(data_root / field_name, 'BP3M_results')
        bp3m_dir   = data_root / field_name / bp3m_results_name
        if str(bp3m_results_name).startswith('BP3M_results'):   # the CTE phase after the fit reads the same chain (result_dirs)
            __import__('bp3m.pipeline.result_dirs', fromlist=['set_from_v1']).set_from_v1(bp3m_results_name)
        _sfx = ''
        if bp3m_results_name and bp3m_results_name != 'BP3M_results':
            _sfx = '_' + bp3m_results_name.replace('BP3M_results_', '')
        output_pfr = data_root / field_name / f'BP3M_pop_fit_results{_sfx}{os.environ.get("BP3M_POPFIT_OUT_TAG", "")}'   # condmem: optional tag
    output_pfr.mkdir(parents=True, exist_ok=True)

    # ── Read v1 run_config ─────────────────────────────────────────────────────
    _cfg_path = bp3m_dir / 'run_config.json'
    if not _cfg_path.exists():
        raise FileNotFoundError(
            f"run_config.json not found at {_cfg_path}. Run bp3m"
            + ("-v2" if data_source == 'master_v2' else "") + " first."
        )
    with open(_cfg_path) as _f:
        v1_cfg = json.load(_f)
    # 12-02 (user): the source alignment's Gaia release (run_config gaia_release; none = DR3), before anything reads Gaia
    __import__('bp3m.gaia_release', fromlist=['adopt_upstream']).adopt_upstream(
        v1_cfg, 'bp3m-pop-fit' + ('-v2' if data_source == 'master_v2' else ''), bp3m_dir.name)
    # 11-28 (fix 3): the source alignment's result-affecting BP3M_* environment and model files must be this run's (the pop
    # fit re-reads the environment and the model files itself: a difference used to change its results silently)
    from bp3m import run_provenance as _prov
    _prov.announce_gaia_env('bp3m-pop-fit')
    _prov.check_upstream(v1_cfg, 'bp3m-pop-fit', bp3m_dir.name)
    check_euclid_cli(v1_cfg, field_name, use_euclid, euclid_dir, euclid_tag, euclid_prior_inflate, euclid_cli_explicit,
                     bp3m_dir.name)                    # 11-29 (F13)
    # 11-29 (decision 9): the cross-match files the source alignment read (run_config match_files), sha256-checked
    from bp3m import match_files as _mfp
    if _mfp.use_recorded(_cfg_path, 'bp3m-pop-fit'):
        _mfp.check_recorded_sha('bp3m-pop-fit')
    # Gaia error model: the alignment's (recorded in its run_config), set before any worker pool exists
    from bp3m.gaia_model import resolve_inherited, resolve_inherited_files
    resolve_inherited_files(gaia_csv_override, v1_cfg, 'bp3m-pop-fit', bp3m_dir.name)
    resolve_inherited(gaia_model, v1_cfg, 'bp3m-pop-fit' + ('-v2' if data_source == 'master_v2' else ''),
                      f"{'v2' if data_source == 'master_v2' else 'v1'} ({bp3m_dir.name})")

    v1_image_names      = v1_cfg.get('image_names', [])
    v1_split_ccd        = bool(v1_cfg.get('split_ccd', True))
    min_stars_split_ccd = int(v1_cfg.get('min_stars_split_ccd') or 20)   # v2 run_configs record null = default
    if poly_order is None:
        poly_order = int(v1_cfg.get('poly_order', 1))
    # pseudo-GDC tables: mirror the source run unless overridden on the CLI
    if pos_corr_table is None:
        pos_corr_table = v1_cfg.get('pos_corr_table')
    elif str(pos_corr_table).lower() == 'none':
        pos_corr_table = None
    if pos_corr_table:
        print(f"  pos_corr_table: {', '.join(Path(t).name for t in str(pos_corr_table).split(',') if t.strip())}")
    pos_corr_model = resolve_pos_corr_model_popfit(v1_cfg, pos_corr_model, bp3m_dir.name)    # 11-28: must equal v1's
    if pos_corr_model:
        print(f"  pos_corr_model: {pos_corr_model}")
    # 11-28 (audit F9): the alignment's 2p exclusion and HST error inflation (alpha) are passed through: with
    # inflate_hst_errors recorded False the alignment never fitted alpha, so the pop fit does not either (n_iter_alpha = 0)
    from bp3m.run_provenance import setting_from_record as _sfr
    v1_exclude_2p = bool(_sfr(v1_cfg, 'exclude_2p_from_alignment', None, 'bp3m-pop-fit', bp3m_dir.name, False))
    v1_inflate = bool(v1_cfg.get('inflate_hst_errors', True))
    if not v1_inflate and n_iter_alpha > 0:
        print(f"  {bp3m_dir.name} ran with inflate_hst_errors = False: Phase 3 alpha updates off (n_iter_alpha "
              f"{n_iter_alpha} -> 0)")
        n_iter_alpha = 0

    # 11-27: inherit the v1 CLI-level widths (None -> per-image meta: instrument_config / --hst_prior_model); runs before
    # 11-27 recorded only the resolved global defaults, which then overrode the per-detector values (kept for those runs).
    _v1_hp = v1_cfg['prior_hyperparams_cli'] if 'prior_hyperparams_cli' in v1_cfg else v1_cfg.get('prior_hyperparams', {})
    if 'prior_hyperparams_cli' not in v1_cfg:
        print("  WARNING: source run_config has no prior_hyperparams_cli (pre-11-27): its resolved global prior widths override the per-detector ones")
    # 11-28: HST noise model, prior model and sibling prior = exactly the source alignment's (all phases of this pop fit,
    # incl. the CTE phases, run in this process on these settings); an environment value that differs is a hard error
    _hst = inherit_hst_settings(v1_cfg, pos_corr_model, bp3m_dir.name)
    v1_prior_sigma_rot_deg       = _v1_hp.get('sigma_rot_deg',           None)
    v1_prior_sigma_scale         = _v1_hp.get('sigma_scale',              None)
    v1_prior_sigma_skew          = _v1_hp.get('sigma_skew',               None)
    v1_prior_sigma_pointing      = _v1_hp.get('sigma_pointing_mas',       None)
    v1_use_pair_prior            = _v1_hp.get('use_pair_prior',             False)
    v1_fit_chip_offset           = bool(v1_cfg.get('fit_chip_offset', False))   # 8p: mirror the v1 layout
    v1_prior_sigma_chip_px       = _v1_hp.get('sigma_chip_px',             None)
    v1_prior_sigma_pair_rot_deg  = _v1_hp.get('sigma_pair_rot_deg',        None)
    v1_prior_sigma_pair_scale    = _v1_hp.get('sigma_pair_scale',           None)
    v1_prior_sigma_pair_skew     = _v1_hp.get('sigma_pair_skew',            None)
    v1_prior_sigma_pair_pointing = _v1_hp.get('sigma_pair_pointing_mas',    None)

    print("\n" + "─" * 60)
    print("BP3M pop-fit: population PM fitting")
    print("─" * 60)
    print(f"  field={field_name}")
    print(f"  σ_pm={sigma_pm} mas/yr  plx_pop={plx_pop} mas  "
          f"σ_plx_tot={sigma_plx_tot} mas")
    print(f"  μ_pop prior σ={mu_pop_prior_sigma} mas/yr  "
          f"member_sigma_clip={member_sigma_clip}  pm_sys_floor={pm_sys_floor} mas/yr")
    _p4_detail = (f"ν={student_t_nu:.1f}" if phase4_mode == 'soft'
                  else "hard-weight Tests 1+2+3")
    print(f"  n_iter: μ={n_iter_mu}  joint={n_iter_joint}  alpha={n_iter_alpha}  "
          f"phase4={n_iter_phase4} ({phase4_mode}: {_p4_detail})")
    print(f"  poly_order={poly_order}  split_ccd={v1_split_ccd}  "
          f"v1 images={len(v1_image_names)}")

    member_seed_csv = _resolve_member_seed(data_root, field_name, data_source,
                                           member_seed_csv, use_member_seed,
                                           freeze_member_seed)
    _seed_priority = None
    if member_seed_csv is not None and data_source == 'master_v2':
        _, _seed_priority = _read_member_seed(member_seed_csv)
        print(f"  Member seed {Path(member_seed_csv).name}: {len(_seed_priority)} "
              f"master_v2 rows exempt from the HST-only sigma_pmra cut and per-image cap")

    # Position-error floor for THIS solve.  Mirrors the source run's floor; an explicit
    # --pos_err_floor overrides it: the pop fit re-solves the alignment jointly with the
    # population prior, so the floor is a property of this solve (user 2026-09-23).
    # Applies to BOTH loaders: until 2026-09-25 the master_v2 branch never passed it, so
    # every v2 pop fit loaded positions at the loader default of 0.05 px.
    _floor = __import__('bp3m.hst_noise', fromlist=['recorded_floor']).recorded_floor(v1_cfg, 'bp3m-pop-fit', Path(bp3m_dir).name, pos_err_floor)   # 12-23 (audit S6): no assumed 0.05
    # 11-27: the HST noise model (bp3m/hst_noise.py) mirrors the source run; _floor is then an EXTRA floor
    _hn = _hst['hst_noise_model']            # set above (inherit_hst_settings, 11-28)
    if _hn:
        print(f"  hst_noise_model (source run): {_hn}; extra scalar floor {_floor} px")
    if pos_err_floor is not None:
        print(f"  pos_err_floor: {_floor} px (overrides the source run's "
              f"{v1_cfg.get('pos_err_floor', 'not recorded')})")

    if data_source == 'master_v2':
        # ── Load data from the v2 master catalog (incl. HST-only stars) ──────
        # load_master_v2 handles chip splitting and the epoch-distortion
        # detector correction internally, and synthesizes diffuse-prior
        # catalog rows (negative Gaia_id) for HST-only sources.
        from bp3m.pipeline.data_loader_master import load_master_v2
        print(f"\n  Loading v2 master-catalog data for '{field_name}'...")
        imgs, filtered_spi, gaia_catalog, _hst_only_mask = load_master_v2(
            data_root, field_name,
            hst_max_pm_unc=hst_max_pm_unc,
            hst_min_detect=hst_min_detect,
            hst_max_per_image=hst_max_per_image,
            det_chi2_threshold=det_chi2_threshold_v2,
            pos_corr_table=pos_corr_table,
            pos_corr_model=pos_corr_model,
            pos_err_floor=_floor,
            priority_source_indices=((set(_seed_priority or ()) | set(_GALAXY_ANCHOR_SI or ())) or None),
            exclude_images=_EXCLUDE_IMAGES)
        if imgs is None or len(imgs) == 0:
            raise RuntimeError(f"No usable v2 images found for '{field_name}'.")
        if _GAIA_ERROR_SCALE != 1.0:
            # 2026-10-04: test how much Gaia (incl. possible local zero-point systematics) drives the solution.
            # Only real Gaia sources (Gaia_id > 0); HST-only rows keep their synthetic diffuse priors.
            _real = gaia_catalog['Gaia_id'].to_numpy() > 0
            for _c in ('ra_error', 'dec_error', 'pmra_error', 'pmdec_error', 'parallax_error'):
                if _c in gaia_catalog.columns:
                    gaia_catalog.loc[_real, _c] = gaia_catalog.loc[_real, _c].astype(float) * _GAIA_ERROR_SCALE
            print(f"  Gaia astrometric errors x{_GAIA_ERROR_SCALE:g} for {int(_real.sum())} real Gaia sources (--gaia_error_scale)")
        # Keep only images the v2 fit actually solved (r_hat must exist).
        _xdf_names = set(pd.read_csv(
            bp3m_dir / 'image_transformations.csv')['image_name'].astype(str))
        _extra_imgs = sorted(n for n in filtered_spi if n not in _xdf_names)
        if _extra_imgs:
            print(f"  WARNING: {len(_extra_imgs)} loader images have no v2 "
                  f"transformation — dropped: {_extra_imgs[:4]} ...")
            filtered_spi = {n: d for n, d in filtered_spi.items()
                            if n in _xdf_names}
            imgs = {n: imgs[n] for n in filtered_spi}
        if restrict_filters or restrict_instdet or restrict_images:
            _keep = set(_restrict_images(sorted(filtered_spi), imgs, restrict_filters, restrict_instdet, restrict_images))
            filtered_spi = {n: d for n, d in filtered_spi.items() if n in _keep}
            imgs = {n: imgs[n] for n in filtered_spi}
        star_id_to_idx, image_names, star_in_image = build_index_maps(
            filtered_spi, gaia_catalog)
        print(f"  master_v2 star set: "
              f"{int((gaia_catalog['Gaia_id'] > 0).sum())} Gaia + "
              f"{int((gaia_catalog['Gaia_id'] < 0).sum())} HST-only")
    else:
        # ── Load data — mirrors run_alignment.py exactly ───────────────────────────
        print(f"\n  Loading bp3m input data for '{field_name}'...")
        _pct = pos_corr_table
        if _pct:
            print(f"  pop-fit: re-applying the run's pos_corr_table "
                  f"({Path(_pct).name} et al.) for position consistency")
        # Mirror the v1 run's loader settings: same pos_err_floor (a floor-0.01
        # run reloaded at the 0.05 default would inflate every position error)
        # and the same Gaia CSV(s) when the v1 run_config records them (older
        # configs fall back to the sidecar-aware resolver in the loader).
        # (_floor is decided above, before the data-source branch)
        _gcsv = v1_cfg.get('gaia_csv')
        # pos_corr_model MUST reach the loader (2026-10-02): it was resolved/printed above but never
        # passed, so pop-fits of model-corrected v1 runs fitted RAW positions against the corrected
        # v1 alignment (~0.08 px median bias) and rejected most seed members.
        # 11-24 (src_1124_ev16) telescope mode: a v1 run made without HST (run_config 'telescopes') is reloaded the same way
        # (bp3m.pipeline.telescopes: Gaia-seeded catalogue + every store exposure from the store), never through the HST loader
        _tel_v1 = v1_cfg.get('telescopes')
        check_exclude_images_data_path(_tel_v1, _EXCLUDE_IMAGES)
        if _tel_v1 is not None and 'hst' not in _tel_v1:
            from bp3m.pipeline.telescopes import seed_gaia_catalog as _tel_seed, join_ground_only as _tel_join
            from bp3m.pipeline.ground_join import stores_from_config
            _gs = v1_cfg.get('ground_surveys') or []
            if not _gs:
                raise SystemExit('pop fit: the v1 run (telescopes without hst) records no ground_surveys')
            # 11-28 (audit A11): seed from the Gaia tables the alignment RECORDED (telescope_gaia_tables); the resolved list must
            # equal it (hard error otherwise).  Old run_configs without the record: the previous resolution + a WARNING.
            _tg_rec = v1_cfg.get('telescope_gaia_tables')
            gaia_catalog, _tg_now = _tel_seed(data_root, field_name, _tg_rec if _tg_rec else _gcsv)
            if _tg_rec is None:
                print("  WARNING: pop fit: the alignment recorded no telescope_gaia_tables: Gaia tables re-resolved (not verifiable)")
            elif sorted(map(str, _tg_now)) != sorted(map(str, _tg_rec)):
                raise SystemExit(f"pop fit: telescope-mode Gaia tables {_tg_now} differ from the alignment's {_tg_rec}")
            _stores_tel = stores_from_config(_gs)
            check_euclid_stores(v1_cfg, [st for st, _i in _stores_tel], bp3m_dir.name)    # 11-28: same store calibration
            imgs, filtered_spi, gaia_catalog, _maps = _tel_join(data_root, field_name, gaia_catalog, _stores_tel)
            star_id_to_idx, image_names, star_in_image = _maps
            _miss = sorted(set(image_names) - set(v1_image_names)) if v1_image_names else []
            if _miss:
                raise SystemExit(f'pop fit: {len(_miss)} joined images not in the v1 run (e.g. {_miss[:3]}): ground inputs changed since v1')
            print(f"  telescopes {_tel_v1} (no HST): ground surveys joined {[g['label'] for g in _gs]}; {len(image_names)} images")
        else:
            imgs, stars_per_image, gaia_catalog = load_image_data_flc(
                data_root, field_name, pos_corr_table=_pct,
                pos_err_floor=_floor, gaia_csv=_gcsv,
                pos_corr_model=pos_corr_model,
                n_processes=min(8, os.cpu_count() or 1),
                write_summary=False)   # audit PF-1: a population fit only reads the field
            if imgs is None or len(imgs) == 0:
                raise RuntimeError(f"No usable images found for '{field_name}'.")

            star_id_to_idx, image_names, star_in_image = build_index_maps(
                stars_per_image, gaia_catalog)

            # Filter to the base names that v1 used (strip _hi/_lo before split)
            if v1_image_names:
                v1_bases = set()
                for n in v1_image_names:
                    base = n[:-3] if n.endswith(('_hi', '_lo')) else n
                    v1_bases.add(base)
                image_names = [n for n in image_names if n in v1_bases]
            _before = list(image_names)
            image_names = _restrict_images(image_names, imgs, restrict_filters, restrict_instdet, restrict_images,
                                           _EXCLUDE_IMAGES)
            _left_out = set(_before) - set(image_names)      # on purpose: checked against the v1 image set below
            if _EXCLUDE_IMAGES:
                print("  exclude_images: the alignment (r and its covariance) is the v1 fit's, in which these exposures took part: "
                      "this fit is not independent of them")
            if not image_names:
                raise RuntimeError(
                    "No images remain after filtering to v1 image set."
                )

            filtered_spi = {n: stars_per_image[n] for n in image_names}

            # Filter gaia_catalog to observed stars (same as run_alignment.py)
            observed_ids: set = set()
            for spi in filtered_spi.values():
                observed_ids.update(spi['Gaia_id'].values)
            gaia_catalog = (gaia_catalog[gaia_catalog['Gaia_id'].isin(observed_ids)]
                            .reset_index(drop=True))
            star_id_to_idx = {int(gid): i for i, gid in enumerate(gaia_catalog['Gaia_id'])}

            imgs = {n: imgs[n] for n in image_names}
            # 12-27 (audit review 237 item 3; no-fallback rule): a v2 / pop fit inherits its v1's image telescopes; one of them with no
            # image loaded now (e.g. the JWST match files gone) stops the run, as in the joint v1
            from bp3m.pipeline.run_alignment import require_image_telescopes, telescopes_of_image_names
            require_image_telescopes(imgs, telescopes_of_image_names(v1_image_names))
            _v1_gone = sorted({(n[:-3] if n.endswith(('_hi', '_lo')) else n) for n in (v1_image_names or [])
                               if n.split('_')[0] not in ('euclid', 'cfht', 'lsst', 'delve')} - set(image_names))
            if _EXCLUDE_IMAGES:      # left out on purpose: not 'not loaded'
                _v1_gone = split_missing_v1_images(_v1_gone, _left_out)[1]
            if _v1_gone:
                print(f"  WARNING: pop fit: {len(_v1_gone)} image(s) of the v1 run are not loaded now (e.g. {_v1_gone[:3]})")

            # Split ACS chips (same as run_alignment.py)
            if v1_split_ccd:
                imgs, filtered_spi = split_images_by_ccd(
                    imgs, filtered_spi, min_stars_per_ccd=min_stars_split_ccd)
                image_names = sorted(filtered_spi.keys())
                star_id_to_idx, image_names, star_in_image = build_index_maps(
                    filtered_spi, gaia_catalog)

            # ── Ground / Euclid images of the v1 run (2026-11-12) ────────────────────
            # The same stores and prior inflations as the v1 joint fit (run_config['ground_surveys']; CLI --use_euclid /
            # --euclid_dir for v1 runs made before the key existed), joined by the SAME code (bp3m.pipeline.ground_join), so
            # the pop fit sees every epoch the alignment used (it loaded HST images only before).
            _gs = v1_cfg.get('ground_surveys') or []
            if not _gs and use_euclid:
                _gs = [dict(label=('euclid_' + euclid_tag) if euclid_tag else 'euclid', root=str(Path(euclid_dir) / 'bp3m' / field_name), prior_inflate=euclid_prior_inflate)]
            for _g in _gs:                       # 11-28: a store without its prep is a hard error (no silent HST-only pop fit)
                if not (Path(_g['root']) / 'units.csv').exists():
                    raise SystemExit(f"pop fit: ground store {_g['label']} has no prep at {_g['root']} (units.csv)")
            if _gs:
                from bp3m.pipeline.ground_join import join_ground, stores_from_config
                _stores_pf = stores_from_config(_gs)
                check_euclid_stores(v1_cfg, [st for st, _i in _stores_pf], bp3m_dir.name)   # 11-28: same store calibration
                imgs, filtered_spi, gaia_catalog, _maps = join_ground(
                    data_root, field_name, imgs, filtered_spi, gaia_catalog, _stores_pf, _floor,
                    pos_corr_table=_pct, pos_corr_model=pos_corr_model)
                if _maps is not None:
                    star_id_to_idx, image_names, star_in_image = _maps
                _miss = sorted(set(image_names) - set(v1_image_names)) if v1_image_names else []
                if _miss:
                    raise SystemExit(f'pop fit: {len(_miss)} joined images not in the v1 run (e.g. {_miss[:3]}): ground inputs changed since v1')
                print(f'  ground surveys joined: {[g["label"] for g in _gs]}; {len(image_names)} images')

        # ── Apply the v1 epoch-distortion correction to the detector coords ──────
        # The v1 fit may have modelled positions as X r + B d; the pop-fit solver
        # models X r only, so correct the detections once at load time:
        # x' = x + R^{-1} (B d)  (see bp3m/epoch_distortion.py).
        from bp3m.epoch_distortion import EpochDistortion
        _ed_obj = EpochDistortion.load(bp3m_dir)
        if _ed_obj is None and v1_cfg.get('fit_epoch_distortion') and int(v1_cfg.get('n_epoch_dist_groups', 1) or 0) > 0:
            raise SystemExit(f"pop fit: {bp3m_dir.name} fitted the epoch distortion (run_config fit_epoch_distortion) but its "
                             f"D correction could not be loaded (11-28, audit F15: no silent uncorrected fallback)")
        if _ed_obj is not None:
            _xdf_ed = pd.read_csv(bp3m_dir / 'image_transformations.csv').set_index('image_name')
            _n_corr_img = 0
            for _img in image_names:
                if not _ed_obj.has(_img) or _img not in _xdf_ed.index:
                    continue
                _row = _xdf_ed.loc[_img]
                _meta = imgs[_img]
                _Xo = float(_meta.get('Xo', 2048.0)); _Yo = float(_meta.get('Yo', 2048.0))
                _df = filtered_spi[_img]
                _corr = _ed_obj.detector_correction(
                    _img,
                    _df['X'].to_numpy(float) - _Xo,
                    _df['Y'].to_numpy(float) - _Yo,
                    (_row['a'], _row['b'], _row['c'], _row['d']))
                _df['X'] = _df['X'].to_numpy(float) + _corr[:, 0]
                _df['Y'] = _df['Y'].to_numpy(float) + _corr[:, 1]
                _n_corr_img += 1
            print(f"  epoch-distortion: v1 D correction applied to detections in "
                  f"{_n_corr_img}/{len(image_names)} images "
                  f"({_ed_obj.n_groups()} groups)")
    # Warn about any mismatch with v1 image set
    if v1_image_names:
        v1_set  = set(v1_image_names)
        our_set = set(image_names)
        extra   = our_set - v1_set
        missing = v1_set - our_set
        if extra:
            print(f"  WARNING: {len(extra)} extra images not in v1 — dropping")
            image_names  = [n for n in image_names if n in v1_set]
            filtered_spi = {n: filtered_spi[n] for n in image_names}
            imgs         = {n: imgs[n] for n in image_names}
            star_id_to_idx, image_names, star_in_image = build_index_maps(
                filtered_spi, gaia_catalog)
        if missing:
            # 11-28 (audit F4): an image the alignment solved but the pop fit cannot load means its inputs changed since
            # the alignment (the pop fit would then solve another problem).  Hard error unless images were dropped on
            # purpose (--restrict_filters / --restrict_instdet / --restrict_images).
            # --exclude_images: only the names left out are explained, any other missing image stays an error (12-29).
            if _EXCLUDE_IMAGES and data_source != 'master_v2':
                _purpose, _unexplained = split_missing_v1_images(missing, _left_out)
                if _unexplained:
                    raise SystemExit(f"pop fit: {len(_unexplained)} v1 images missing from the loaded data and not left out by an option: "
                                     f"{_unexplained[:5]} ... (inputs changed since the alignment {bp3m_dir.name}: re-align)")
                print(f"  {len(_purpose)} v1 images not in this pop fit (left out on purpose): {_purpose[:5]} ...")
            elif restrict_filters or restrict_instdet or restrict_images:
                print(f"  {len(missing)} v1 images not in this pop fit (restricted on purpose): {sorted(missing)[:5]} ...")
            else:
                raise SystemExit(f"pop fit: {len(missing)} v1 images missing from the loaded data: {sorted(missing)[:5]} ... "
                                 f"(inputs changed since the alignment {bp3m_dir.name}: re-align)")

    # ── Gaia stars without any image detection (src_1116_gonly) ───────────────
    # The alignment's set when it had them (run_config 'gaia_only_stars'), else the BP3M_GAIA_ONLY_STARS environment.  Adding
    # them here to an alignment made without them is exact when no Gaia field modes are on: they have K = 0 in every image,
    # so they never touch r (the user's never-re-align rule stands); with field modes they couple to z -> re-align with them.
    from bp3m.pipeline.gaia_only import config_from_env as _go_cfg, add_gaia_only_stars as _go_add, \
        check_same_set as _go_same, mark_detection_free as _go_mark
    _go_rec = v1_cfg.get('gaia_only_stars')
    _go_env = _go_cfg()
    _go_info = None
    if _go_rec is not None or _go_env is not None:
        if data_source == 'master_v2':
            raise SystemExit('Gaia-only stars (BP3M_GAIA_ONLY_STARS) are implemented for the v1 data source only')
        _go_use = {k: _go_rec[k] for k in ('centre_ra', 'centre_dec', 'radius_deg')} if _go_rec is not None else _go_env
        if _go_rec is not None and _go_env is not None:
            for _k in ('centre_ra', 'centre_dec', 'radius_deg'):
                if not np.isclose(float(_go_env[_k]), float(_go_rec[_k]), rtol=0, atol=1e-12):
                    raise SystemExit(f'pop fit: BP3M_GAIA_ONLY_* {_k} = {_go_env[_k]} differs from the alignment\'s {_go_rec[_k]}')
        gaia_catalog, _go_info = _go_add(data_root, field_name, gaia_catalog, _go_use)
        if _go_rec is not None:
            _go_same(_go_info, _go_rec, 'pop fit')
            print(f"  Gaia-only stars: the alignment's set ({_go_info['n_added']} stars, same ids)")
        else:
            print(f"  Gaia-only stars added in the pop fit only (the alignment {bp3m_dir.name} was made without them; exact "
                  f"without Gaia field modes: K = 0 in every image)")
        star_id_to_idx, image_names, star_in_image = build_index_maps(filtered_spi, gaia_catalog)
        _GONLY = gaia_catalog['gaia_only'].to_numpy(bool)

    print(f"  Images: {len(image_names)}  ", end='')

    # ── QSO anchor loading ────────────────────────────────────────────────────
    _qso_sidx      = None
    _qso_pmra_mas  = None
    _qso_pmdec_mas = None
    _n_qso_anchors = 0
    _qso_used_ids, _qso_used_paths = [], []

    if use_qso_anchors:
        # Resolve which anchor CSV(s) to load.
        # qso_anchors_csv may be a single path, a list of paths, or None.
        # When None, fall back to globbing the Gaia dir (supports multiple
        # search-parameter sets whose files are concatenated + deduped).
        from .qso_vetting import find_qso_anchors
        from bp3m.gaia_model import model_anchor_files as _gm_model_anchors, check_anchor_files as _gm_check_anchors, \
            apply_anchor_domain as _gm_anchor_domain
        _gaia_dir = data_root / field_name / _gaia_subdir()
        if qso_anchors_csv is None and _gm_model_anchors() is not None:
            qso_anchors_csv = _gm_model_anchors()      # the model copy's own anchors (never the canonical vetting)
        if qso_anchors_csv is not None:
            _anchor_paths = ([Path(qso_anchors_csv)]
                             if not isinstance(qso_anchors_csv, list)
                             else [Path(p) for p in qso_anchors_csv])
            _gm_check_anchors(_anchor_paths)      # explicit files must exist (and be the model copy's own): no silent drop
        else:
            _p = find_qso_anchors(_gaia_dir, field_name)
            # Also collect any additional parameterised files that exist
            _all = sorted(_gaia_dir.glob(f"{field_name}_*_qso_anchors{__import__('bp3m.pipeline.qso_vetting', fromlist=['anchors_tag']).anchors_tag()}.csv"),
                          key=lambda p: p.stat().st_mtime)
            _anchor_paths = _all if _all else ([_p] if _p and _p.exists() else [])

        _anchor_paths = [p for p in _anchor_paths if p.exists()]

        if _anchor_paths:
            _qso_used_paths = list(_anchor_paths)
            try:
                _qdfs = [pd.read_csv(p, dtype={'source_id': 'int64'})
                         for p in _anchor_paths]
                _qdf = (pd.concat(_qdfs, ignore_index=True)
                        .drop_duplicates(subset=['source_id'])
                        .reset_index(drop=True)
                        if len(_qdfs) > 1 else _qdfs[0])
                _qdf_anchors = _gm_anchor_domain(_qdf[_qdf['is_qso_anchor'].fillna(False)], 'pop-fit')

                _nq_total = len(_qdf)
                _nq_5p    = int(_qdf['has_5p_solution'].sum())
                _nq_astro = int(_qdf['astrometric_pass'].sum())
                _nq_cat   = int(_qdf['catalog_match'].sum())
                _nq_anch  = len(_qdf_anchors)
                print(f"  QSO vetting summary ({len(_anchor_paths)} file(s)):")
                print(f"    Gaia qso_candidates:          {_nq_total}")
                print(f"    With 5p/6p solution:          {_nq_5p}")
                print(f"    Astrometric cut (<3σ):        {_nq_astro}")
                print(f"    Catalog match (Quaia/MILLIQUAS/CRF3): {_nq_cat}")
                print(f"    Vetted QSO anchors:           {_nq_anch}")

                _qso_idx_list = []
                _qso_pmra_list = []
                _qso_pmdec_list = []
                for _, _row in _qdf_anchors.iterrows():
                    _sidx = star_id_to_idx.get(int(_row['source_id']))
                    if _sidx is not None:
                        _qso_used_ids.append(int(_row['source_id']))
                        _qso_idx_list.append(_sidx)
                        _qso_pmra_list.append(float(_row['pmra_aberr_uas']) * 1e-3)
                        _qso_pmdec_list.append(float(_row['pmdec_aberr_uas']) * 1e-3)
                if _qso_idx_list:
                    _qso_sidx      = np.array(_qso_idx_list,  dtype=int)
                    _qso_pmra_mas  = np.array(_qso_pmra_list, dtype=float)
                    _qso_pmdec_mas = np.array(_qso_pmdec_list, dtype=float)
                    _n_qso_anchors = len(_qso_sidx)
                from bp3m.gaia_model import field_modes as _gm_fm
                if _gm_fm() is not None:
                    _gm_fm().check_anchors(_qso_used_ids)      # fail before solving: anchors must be outside the conditioning set
                print(f"    In HST field (in solver):     {_n_qso_anchors}  "
                      + ("← tight σ_κ prior applied" if _n_qso_anchors > 0
                         else "(none in HST FOV — prior not applied)"))
            except Exception as _qexc:      # 2026-10-29: a broken anchors file is a hard error (was a warning + no anchors)
                raise SystemExit(f"could not load QSO anchors {[str(p) for p in _anchor_paths]}: {_qexc}")
        else:
            print("  QSO anchor file not found; re-run from Phase 1 to generate it")
    else:
        print("  QSO anchors disabled (--no_qso_anchors)")

    if _GALAXY_ANCHOR_SI:
        from .secular_aberration import secular_aberration_pm
        _mc_g = pd.read_csv(data_root / field_name / __import__('bp3m.pipeline.result_dirs', fromlist=['xmatch']).xmatch() / 'master_combined_v2.csv', usecols=['ra0', 'dec0'], low_memory=False)
        _gi, _gra, _gde = [], [], []
        from bp3m.pipeline.data_loader_master import BAND_SPLIT_IDS
        for _si in sorted(_GALAXY_ANCHOR_SI):
            if _si >= len(_mc_g):
                continue
            _a, _d = secular_aberration_pm(float(_mc_g.ra0.iloc[_si]), float(_mc_g.dec0.iloc[_si]))
            # --galaxy_split_bands: every per-band piece of the galaxy is its own zero-motion anchor
            for _gid in ([g for g, _b, _n in BAND_SPLIT_IDS[_si]] if _si in BAND_SPLIT_IDS else [-(_si + 1)]):
                _sx = star_id_to_idx.get(int(_gid))
                if _sx is None:
                    continue
                _gi.append(_sx); _gra.append(float(_a) * 1e-3); _gde.append(float(_d) * 1e-3)
        if _gi:
            _qso_sidx = np.concatenate([_qso_sidx, np.array(_gi, int)]) if _qso_sidx is not None else np.array(_gi, int)
            _qso_pmra_mas = np.concatenate([_qso_pmra_mas, _gra]) if _qso_pmra_mas is not None else np.array(_gra)
            _qso_pmdec_mas = np.concatenate([_qso_pmdec_mas, _gde]) if _qso_pmdec_mas is not None else np.array(_gde)
            _n_qso_anchors = len(_qso_sidx)
        print(f"  Galaxy anchors: {len(_GALAXY_ANCHOR_SI)} requested, {len(_gi)} in the solver "
              f"(secular-aberration PM ~({np.median(_gra) if _gi else 0:+.4f}, {np.median(_gde) if _gi else 0:+.4f}) mas/yr, plx 0; barred from membership)")

    # ── Build solver ──────────────────────────────────────────────────────────
    solver = BP3MSolver(imgs, filtered_spi, gaia_catalog,
                        star_id_to_idx, image_names, star_in_image,
                        poly_order=poly_order,
                        prior_sigma_rot_deg=v1_prior_sigma_rot_deg,
                        prior_sigma_scale=v1_prior_sigma_scale,
                        prior_sigma_skew=v1_prior_sigma_skew,
                        prior_sigma_pointing=v1_prior_sigma_pointing,
                        prior_sigma_poly_px=poly_prior_px,
                        prior_sigma_pair_rot_deg=v1_prior_sigma_pair_rot_deg,
                        prior_sigma_pair_scale=v1_prior_sigma_pair_scale,
                        prior_sigma_pair_skew=v1_prior_sigma_pair_skew,
                        prior_sigma_pair_pointing=v1_prior_sigma_pair_pointing,
                        use_pair_prior=v1_use_pair_prior,
                        fit_chip_offset=v1_fit_chip_offset,
                        prior_sigma_chip_px=v1_prior_sigma_chip_px,
                        exclude_2p_from_alignment=v1_exclude_2p)       # 11-28 (F9): the alignment's 2p exclusion
    print(f"Stars: {solver.n_stars}  N_R/image: {solver.N_R}")
    if _go_info is not None:
        if getattr(solver, 'n_gz', 0) and _go_rec is None:
            raise SystemExit('Gaia-only stars with Gaia field modes couple to z (and through z to r): align with them '
                             '(BP3M_GAIA_ONLY_STARS=1 in the alignment) instead of adding them in the pop fit only')
        _go_mark(solver, _go_info)

    # ── src_1116_rcut: member radius trim for bulk PMs (user 11-16: "must be within 4 half light radii", off for debris searches) ──
    # Elliptical radius in LVD half-light units (rhalf = semi-major axis, arcmin; same definition as build_veto_multiband r_ell_rh),
    # applied to EVERY star the same way (no survey dependence): only who may be a member changes; every star stays in the joint solve.
    import os as _os_rc
    _rc_max = _os_rc.environ.get('BP3M_MEMBER_MAX_RELL_RH')
    if _rc_max:
        _rc_key = _os_rc.environ.get('BP3M_MEMBER_RELL_KEY')
        if not _rc_key:
            raise SystemExit('BP3M_MEMBER_MAX_RELL_RH needs BP3M_MEMBER_RELL_KEY (the LVD key; no default)')
        _rc_csv = Path(_os_rc.environ.get('BP3M_LVD_DIR', str(Path.home() / 'data_bootes' / 'bp3m' / 'local_volume_database' / 'data'))) / 'comb_all.csv'
        _rc_L = pd.read_csv(_rc_csv, low_memory=False)
        _rc_L = _rc_L[_rc_L['key'] == _rc_key]
        if len(_rc_L) != 1:
            raise SystemExit(f'BP3M_MEMBER_RELL_KEY {_rc_key!r}: {len(_rc_L)} rows in {_rc_csv}')
        _rc_L = _rc_L.iloc[0]
        _rc_ra, _rc_de, _rc_rh = float(_rc_L['ra']), float(_rc_L['dec']), float(_rc_L['rhalf'])
        _rc_e, _rc_pa = float(_rc_L['ellipticity']), float(_rc_L['position_angle'])
        _rc_shape = _os_rc.environ.get('BP3M_MEMBER_RELL_SHAPE')            # 'ell,pa' override, required when LVD has no shape
        if _rc_shape:
            _rc_e, _rc_pa = (float(v) for v in _rc_shape.split(','))
        if not all(np.isfinite(v) for v in (_rc_ra, _rc_de, _rc_rh, _rc_e, _rc_pa)) or _rc_rh <= 0:
            raise SystemExit(f'BP3M_MEMBER_MAX_RELL_RH: LVD {_rc_key} centre / rhalf / ellipticity / PA not all finite '
                             f'({_rc_ra}, {_rc_de}, {_rc_rh}, {_rc_e}, {_rc_pa}); set BP3M_MEMBER_RELL_SHAPE=ell,pa explicitly')
        _rc_sra = gaia_catalog['ra'].to_numpy(float); _rc_sde = gaia_catalog['dec'].to_numpy(float)
        if not (np.isfinite(_rc_sra).all() and np.isfinite(_rc_sde).all()):
            raise SystemExit('BP3M_MEMBER_MAX_RELL_RH: non-finite star positions in the solver catalogue')
        _rc_x = ((_rc_sra - _rc_ra + 180.0) % 360.0 - 180.0) * np.cos(np.radians(_rc_de)) * 60.0; _rc_y = (_rc_sde - _rc_de) * 60.0
        _rc_t = np.radians(_rc_pa)
        _rc_r = np.sqrt((_rc_x * np.sin(_rc_t) + _rc_y * np.cos(_rc_t)) ** 2
                        + ((-_rc_x * np.cos(_rc_t) + _rc_y * np.sin(_rc_t)) / (1.0 - _rc_e)) ** 2) / _rc_rh
        _RCUT = {'ok': _rc_r <= float(_rc_max), 'r_ell_rh': _rc_r,
                 'meta': {'max_r_ell_rh': float(_rc_max), 'lvd_key': _rc_key, 'ra0': _rc_ra, 'dec0': _rc_de, 'rhalf_arcmin': _rc_rh,
                          'ellipticity': _rc_e, 'position_angle': _rc_pa, 'shape_override': bool(_rc_shape),
                          'n_stars_inside': int((_rc_r <= float(_rc_max)).sum()), 'n_stars': int(len(_rc_r))}}
        print(f"  Member radius trim (BP3M_MEMBER_MAX_RELL_RH): r_ell <= {float(_rc_max):g} r_h about LVD {_rc_key} "
              f"(r_h {_rc_rh:.3f}', e {_rc_e:.2f}, PA {_rc_pa:.1f}): {_RCUT['meta']['n_stars_inside']} of {len(_rc_r)} stars may be members")

    # ── --perspective: exact rigid-body member means A_i mu_pop + mu_r b_i ─────
    if perspective is not None:
        _p = dict(perspective)
        for _k in ('ra0', 'dec0', 'vlos', 'sigma_vlos', 'd_kpc', 'sigma_d_kpc'):
            if _p.get(_k) is None or not np.isfinite(float(_p[_k])):
                raise SystemExit(f'--perspective: {_k} is missing (no fallback)')
        _pra = gaia_catalog['ra'].to_numpy(float); _pde = gaia_catalog['dec'].to_numpy(float)
        if not (np.isfinite(_pra).all() and np.isfinite(_pde).all()):
            raise SystemExit('--perspective: non-finite star positions in the solver catalogue')
        _PA, _Pb = perspective_field(_pra, _pde, float(_p['ra0']), float(_p['dec0']))
        _d, _sd, _v, _sv = (float(_p[k]) for k in ('d_kpc', 'sigma_d_kpc', 'vlos', 'sigma_vlos'))
        _mu_r = _v / (_K_PM * _d)
        _sig_mu_r = float(np.hypot(_sv / (_K_PM * _d), _mu_r * _sd / _d))
        _PERSP = {'A': _PA, 'b': _Pb, 'mu_r': float(_mu_r), 'sigma_mu_r': _sig_mu_r,
                  'meta': {'ra0': float(_p['ra0']), 'dec0': float(_p['dec0']), 'vlos_kms': _v, 'sigma_vlos_kms': _sv,
                           'd_kpc': _d, 'sigma_d_kpc': _sd, 'mu_r_masyr': float(_mu_r), 'sigma_mu_r_masyr': _sig_mu_r,
                           'source': _p.get('source', '')}}
        _sep = np.degrees(np.arccos(np.clip(np.einsum('ni,i->n', _sky_frame(_pra, _pde)[0],
                                                       _sky_frame(_p['ra0'], _p['dec0'])[0]), -1, 1)))
        print(f"  perspective: centre ({_p['ra0']:.5f}, {_p['dec0']:+.5f}), v_los {_v:+.2f} ± {_sv:.2f} km/s, "
              f"d {_d:.2f} ± {_sd:.2f} kpc -> mu_r {_mu_r * 1e3:+.2f} ± {_sig_mu_r * 1e3:.3f} uas/yr "
              f"[{_p.get('source', '')}]; stars out to {_sep.max() * 60:.1f}' "
              f"(|mu_r b| max {np.abs(_mu_r * _Pb).max() * 1e3:.2f} uas/yr; max |A - I| {np.abs(_PA - np.eye(2)).max():.2e})")

    # ── Load v1 r_hat and alpha ────────────────────────────────────────────────
    print("\n  Loading v1 alignment parameters (r_hat, alpha)...")
    r_bp3m = _load_bp3m_outputs(bp3m_dir, image_names, solver.N_R, solver)
    solver._update_R(r_bp3m)
    solver._update_geometry(r_bp3m, solver.v_survey)

    # ── Load v1 bp3m posteriors (for initial membership + before/after plots) ──
    v1_astrom_path = bp3m_dir / 'stellar_astrometry.csv'
    v_bp3m = solver.v_survey.copy()   # fallback: Gaia-only

    # Initial membership PM arrays — start from Gaia, override with v1 bp3m
    _pmra_init       = gaia_catalog['pmra'].to_numpy(float).copy()
    _pmdec_init      = gaia_catalog['pmdec'].to_numpy(float).copy()
    _sig_pmra_init   = gaia_catalog['pmra_error'].to_numpy(float).copy()
    _sig_pmdec_init  = gaia_catalog['pmdec_error'].to_numpy(float).copy()
    _corr_pm_init    = (gaia_catalog['pmra_pmdec_corr'].to_numpy(float).copy()
                        if 'pmra_pmdec_corr' in gaia_catalog.columns
                        else np.zeros(solver.n_stars))
    # Save original Gaia uncertainties before v1 overwrites (used as fallback below)
    _gaia_sig_pmra  = _sig_pmra_init.copy()
    _gaia_sig_pmdec = _sig_pmdec_init.copy()
    _gaia_corr_pm   = _corr_pm_init.copy()

    _v1_pm_loaded = False
    _v1_matched   = np.zeros(solver.n_stars, dtype=bool)
    if v1_astrom_path.exists():
        try:
            _v1 = pd.read_csv(v1_astrom_path)
            _v1['Gaia_id'] = _v1['Gaia_id'].astype(np.int64)
            _v1_idx = {int(g): i for i, g in enumerate(_v1['Gaia_id'])}

            _v_cols = ['delta_racosdec_bp3m', 'delta_dec_bp3m',
                       'pmra_bp3m', 'pmdec_bp3m', 'parallax_bp3m']
            _pm_sig_cols = ['sigma_pmra_bp3m', 'sigma_pmdec_bp3m', 'corr_pmra_pmdec']

            if all(c in _v1.columns for c in _v_cols):
                _v1_arr = _v1[_v_cols].to_numpy(float)
                for i, gid in enumerate(gaia_catalog['Gaia_id']):
                    j = _v1_idx.get(int(gid))
                    if j is not None:
                        v_bp3m[i] = _v1_arr[j]

            if all(c in _v1.columns for c in _pm_sig_cols):
                _v1_pm  = _v1[['pmra_bp3m', 'pmdec_bp3m']].to_numpy(float)
                _v1_sig = _v1[_pm_sig_cols].to_numpy(float)
                for i, gid in enumerate(gaia_catalog['Gaia_id']):
                    j = _v1_idx.get(int(gid))
                    if j is not None:
                        _pmra_init[i]      = _v1_pm[j, 0]
                        _pmdec_init[i]     = _v1_pm[j, 1]
                        _sig_pmra_init[i]  = _v1_sig[j, 0]
                        _sig_pmdec_init[i] = _v1_sig[j, 1]
                        _corr_pm_init[i]   = _v1_sig[j, 2]
                        _v1_matched[i]     = True
                _v1_pm_loaded = True
                # Restore Gaia sigmas wherever v1 wrote NaN (don't lose Gaia covariance)
                _sig_pmra_init  = np.where(np.isfinite(_sig_pmra_init),
                                           _sig_pmra_init,  _gaia_sig_pmra)
                _sig_pmdec_init = np.where(np.isfinite(_sig_pmdec_init),
                                           _sig_pmdec_init, _gaia_sig_pmdec)
                _corr_pm_init   = np.where(np.isfinite(_corr_pm_init),
                                           _corr_pm_init,   _gaia_corr_pm)

        except Exception as _exc:
            print(f"  WARNING: could not load v1 posteriors — {_exc}")

    if not _v1_pm_loaded:
        print("  WARNING: v1 stellar_astrometry.csv missing PM sigma columns; "
              "falling back to Gaia PMs for initial membership")

    # ── Apply v1 use_for_fit / use_for_astrom flags ───────────────────────────
    print("\n  Applying v1 detection flags...")
    _apply_bp3m_flags(bp3m_dir, solver, image_names)
    _hst_only_glob = gaia_catalog['Gaia_id'].to_numpy(np.int64) < 0

    # master_v2 consistency guard: the synthetic HST-only ids in BP3M_v2_results
    # are -(row+1) of the master catalog the ALIGNMENT used; if the master on
    # disk was rewritten afterwards (bp3m-v2 Step 3 without a closing
    # alignment) the flags / warm start below would be applied to the wrong
    # stars.  Compare positions of the shared synthetic ids.
    if data_source == 'master_v2':
        try:
            _sa_chk = pd.read_csv(bp3m_dir / 'stellar_astrometry.csv',
                                  dtype={'Gaia_id': np.int64}, usecols=['Gaia_id', 'ra', 'dec'])
            _sa_chk = _sa_chk[_sa_chk['Gaia_id'] < 0]
            _gc_ids = gaia_catalog['Gaia_id'].to_numpy(np.int64)
            _pos = {int(g): k for k, g in enumerate(_gc_ids) if g < 0}
            _idx = np.array([_pos.get(int(g), -1) for g in _sa_chk['Gaia_id']])
            _ok = _idx >= 0
            _rac = 'ra' if 'ra' in gaia_catalog.columns else 'ra0'
            _dec = 'dec' if 'dec' in gaia_catalog.columns else 'dec0'
            if _ok.sum() >= 20:
                _ra_g = gaia_catalog[_rac].to_numpy(float)[_idx[_ok]]
                _de_g = gaia_catalog[_dec].to_numpy(float)[_idx[_ok]]
                _sep = np.hypot((_sa_chk['ra'].to_numpy(float)[_ok] - _ra_g)
                                * np.cos(np.deg2rad(_de_g)) * 3.6e6,
                                (_sa_chk['dec'].to_numpy(float)[_ok] - _de_g) * 3.6e6)
                _bad = float(np.mean(_sep > 500.0))
                print(f"  master_v2 id check: {int(_ok.sum())} shared HST-only ids, "
                      f"median position offset {np.median(_sep):.0f} mas, "
                      f"{100*_bad:.0f}% beyond 0.5 arcsec")
                if _bad > 0.10:
                    raise RuntimeError(
                        f"BP3M_v2_results does not index the master_combined_v2.csv on disk "
                        f"({100*_bad:.0f}% of shared HST-only ids point at different stars). "
                        f"The master was re-crossmatched after the alignment. Re-align on the "
                        f"current catalog first:  bp3m-v2 --name {field_name} --align_only")
        except RuntimeError:
            raise
        except Exception as _exc:
            print(f"  WARNING: master_v2 id check skipped ({_exc})")

    if hst_members_fit and not _hst_only_glob.any():
        print("  --hst_members_fit: no HST-only stars in this star set — no effect")

    # ── Count HST detections per star ─────────────────────────────────────────
    _n_hst_det = np.zeros(solver.n_stars, dtype=int)
    for img in image_names:
        d = solver._img_data.get(img)
        if d is None:
            continue
        _use_a = d.get('use_for_astrom', d['use_for_fit'])
        np.add.at(_n_hst_det, d['sidx'][_use_a], 1)

    # ── Bootstrap μ_pop from v1 PMs ──────────────────────────────────────────
    _mu_init_arr = (np.array([float(mu_pop_init[0]), float(mu_pop_init[1])])
                    if mu_pop_init is not None else None)
    if _v1_pm_loaded:
        _pmra_v1_only  = np.where(_v1_matched, _pmra_init,  np.nan)
        _pmdec_v1_only = np.where(_v1_matched, _pmdec_init, np.nan)
    else:
        _pmra_v1_only  = _pmra_init
        _pmdec_v1_only = _pmdec_init

    if freeze_mu_pop_init and _mu_init_arr is not None:
        print(f"\n  Skipping bootstrap — using --mu_pop_init directly: "
              f"({_mu_init_arr[0]:+.4f}, {_mu_init_arr[1]:+.4f}) mas/yr")
        _mu_boot = _mu_init_arr.copy()
    elif _v1_pm_loaded:
        if _mu_init_arr is not None:
            print(f"\n  Bootstrapping μ_pop from v1 bp3m PMs (sigma-clip seeded at "
                  f"({_mu_init_arr[0]:+.4f}, {_mu_init_arr[1]:+.4f}) mas/yr)...")
        else:
            print("\n  Bootstrapping μ_pop from v1 bp3m PMs (sigma-clip)...")
        _mu_boot = _estimate_mu_pop_v1(_pmra_v1_only, _pmdec_v1_only,
                                       mu_init=_mu_init_arr)
    else:
        print("  WARNING: v1 PMs not loaded; using Gaia sigma-clip for μ_pop bootstrap")
        _mu_boot = _estimate_mu_pop(gaia_catalog)

    # ── Initial member selection using v1 PMs only ────────────────────────────
    member_seed_csv = _resolve_member_seed(data_root, field_name, data_source,
                                           member_seed_csv, use_member_seed,
                                           freeze_member_seed)
    if member_seed_csv is not None:
        # Hand-drawn seed (notebook 07/08): replaces the sigma-clip initial
        # selection. The phases still refine membership (frozen: remove only).
        _seed_path = Path(member_seed_csv)
        _seed_ids, _ = _read_member_seed(_seed_path)
        _found    = [star_id_to_idx[g] for g in _seed_ids if g in star_id_to_idx]
        _n_miss   = len(_seed_ids) - len(_found)
        member_sidx = np.array(sorted(_found), dtype=int)
        print(f"\n  Initial members from seed CSV {_seed_path.name}: "
              f"{len(member_sidx)} matched"
              + (f"  ({_n_miss} seed IDs not in this field's star list)" if _n_miss else ""))
        if len(member_sidx) < 3:
            raise ValueError(
                f"member_seed_csv matched only {len(member_sidx)} stars — "
                f"check that the IDs come from this field's catalogues.")
        # --seed_preclip: a loose seed can hold confident non-members (Gaia stars with well-measured PMs far from
        # the population) that would drag the first mu_pop solve before any clipping happens.  Drop seed stars
        # whose initial (v1 / Gaia) PM is > seed_preclip sigma from the initial mu_pop (LVD / --mu_pop_init, else
        # the bootstrap), using C_pm + sigma_pm^2 I; only stars with a well-measured PM (RMS sigma <
        # seed_preclip_max_sigma) can be dropped, so noisy HST-only stars are left to the iterations.
        if seed_preclip is not None and len(member_sidx):
            _ref = _mu_init_arr if _mu_init_arr is not None else _mu_boot
            _s = np.asarray(member_sidx, int)
            _pa, _pd = _pmra_v1_only[_s], _pmdec_v1_only[_s]
            _sa, _sd = _sig_pmra_init[_s], _sig_pmdec_init[_s]
            _rho = np.where(np.isfinite(_corr_pm_init[_s]), _corr_pm_init[_s], 0.0)
            _ok = np.isfinite(_pa) & np.isfinite(_pd) & np.isfinite(_sa) & np.isfinite(_sd)
            _well = _ok & (np.sqrt(0.5 * (_sa ** 2 + _sd ** 2)) < seed_preclip_max_sigma)
            _vxx = _sa ** 2 + sigma_pm ** 2; _vyy = _sd ** 2 + sigma_pm ** 2; _vxy = _rho * _sa * _sd
            _det = np.maximum(_vxx * _vyy - _vxy ** 2, 1e-30)
            _dx, _dy = _pa - _ref[0], _pd - _ref[1]
            _chi2 = np.where(_ok, (_vyy * _dx ** 2 - 2 * _vxy * _dx * _dy + _vxx * _dy ** 2) / _det, 0.0)
            _drop = _well & (_chi2 > seed_preclip ** 2)
            member_sidx = _s[~_drop]
            print(f"  seed_preclip {seed_preclip:g} sigma about ({_ref[0]:+.4f}, {_ref[1]:+.4f}) mas/yr: dropped "
                  f"{int(_drop.sum())} of {int(_well.sum())} well-measured seed stars (RMS sigma < "
                  f"{seed_preclip_max_sigma:g} mas/yr); {len(member_sidx)} initial members remain")
    else:
        print("\n  Selecting initial members from v1 bp3m PMs...")
        member_sidx = _select_initial_members(
            _pmra_v1_only, _pmdec_v1_only,
            _sig_pmra_init, _sig_pmdec_init, _corr_pm_init,
            _mu_boot, member_sigma_clip, sigma_pm, pm_sys_floor)
        print(f"  Initial members: {len(member_sidx)}")
    if _RCUT is not None:                    # src_1116_rcut: the seed obeys the same radius trim
        _rc_n0 = len(member_sidx); member_sidx = np.asarray(member_sidx, int)[_RCUT['ok'][np.asarray(member_sidx, int)]]
        print(f"  Member radius trim: {_rc_n0 - len(member_sidx)} initial members outside r_ell {_RCUT['meta']['max_r_ell_rh']:g} r_h dropped; {len(member_sidx)} remain")

    # Freeze semantics: membership refinement in the phases may REMOVE stars
    # from the seed-defined group but can never add stars from outside it.
    _seed_initial_sidx = (np.asarray(member_sidx, int).copy()
                          if member_seed_csv is not None else None)
    _seed_frozen_sidx = None
    if freeze_member_seed:
        _seed_frozen_sidx = np.asarray(member_sidx, int).copy()
        print(f"  Freeze: membership restricted to the {len(_seed_frozen_sidx)} "
              f"seed stars (phases can remove, never add)")
    if _seed_frozen_sidx is not None and _hst_only_glob.any():
        _n_ast, _n_fit = _admit_seed_detections(
            solver, image_names, _seed_frozen_sidx, _hst_only_glob,
            as_fit=bool(hst_members_fit or hst_all_fit))
        print(f"  Freeze: admitted {_n_ast} HST-only seed detections as astrometry"
              f"{f' (+{_n_fit} as fit)' if _n_fit else ''} past the construction filter")
        _n_hst_det = np.zeros(solver.n_stars, dtype=int)
        for img in image_names:
            d = solver._img_data.get(img)
            if d is None:
                continue
            _use_a = d.get('use_for_astrom', d['use_for_fit'])
            np.add.at(_n_hst_det, d['sidx'][_use_a], 1)
        print(f"  Freeze: seed stars with >=1 astrometry detection: "
              f"{int((_n_hst_det[_seed_frozen_sidx] >= 1).sum())}/{len(_seed_frozen_sidx)}")

    # --members_hst_only (TEST): forbid Gaia-matched stars from membership so
    # only HST-only stars inform mu_pop (they still contribute to their own
    # astrometry; alignment stars are unaffected).
    _gaia_pos_sidx = None
    if members_hst_only:
        _gaia_pos_sidx = np.where(
            gaia_catalog['Gaia_id'].to_numpy(np.int64) > 0)[0]
        print(f"  members_hst_only: {len(_gaia_pos_sidx)} Gaia-matched stars "
              f"barred from membership")

    # --member_prior_csv (2026-11-07, user): per-star prior membership probability from the Gaia-only pop_fit (membership.csv,
    # column P_prior_dwarf = P(dwarf | position, CMD, flags) before kinematics) -> the selector's Bayesian decision (see _MPRIOR).
    global _MPRIOR
    _MPRIOR = None
    if member_prior_csv is not None:
        _mp0 = pd.read_csv(Path(member_prior_csv), dtype={member_prior_id_col: np.int64})
        if member_prior_col not in _mp0.columns:
            raise SystemExit(f'--member_prior_csv: no column {member_prior_col!r} in {Path(member_prior_csv).name}')
        _n_unmasked = 0
        if 'astrometry_masked' in _mp0.columns and member_prior_col != 'P_prior_dwarf':
            # masked-fit membership.csv (handoff M4.5): P_dwarf is prior-only ONLY for astrometry_masked rows; an unmasked row's P_dwarf used
            # that star's Gaia PM -> no prior for it here (it falls under --member_prior_missing)
            _um = ~_mp0['astrometry_masked'].astype(bool).to_numpy(); _n_unmasked = int(_um.sum())
            _mp0.loc[_um, member_prior_col] = np.nan
        _mp = _mp0.drop_duplicates(member_prior_id_col).set_index(member_prior_id_col)[member_prior_col]
        _gids_all = gaia_catalog['Gaia_id'].to_numpy(np.int64)
        _pv = np.array(_mp.reindex(_gids_all).to_numpy(float), dtype=float, copy=True); _pv[_gids_all <= 0] = np.nan
        if member_prior_missing not in ('seed', 'bar'):
            try:
                _miss_rule = float(member_prior_missing)
            except ValueError:
                raise SystemExit(f"--member_prior_missing: 'seed', 'bar' or a probability, not {member_prior_missing!r}")
            if not 0.0 < _miss_rule < 1.0:
                raise SystemExit('--member_prior_missing: a probability must be in (0, 1)')
        else:
            _miss_rule = member_prior_missing
        if not 0.0 < member_prior_clip < 0.5:
            raise SystemExit('--member_prior_clip must be in (0, 0.5)')
        _MPRIOR = dict(p=_pv, missing=_miss_rule, clip=float(member_prior_clip), bg_floor=float(member_prior_bg_floor), p_post=None, bg=None,
                       csv=str(Path(member_prior_csv).resolve()), col=member_prior_col, n_prior=int(np.isfinite(_pv).sum()))
        _mi = np.asarray(member_sidx, int)
        print(f"  Member prior ({Path(member_prior_csv).name}, {member_prior_col}): {int(np.isfinite(_pv).sum())} of {len(_pv)} stars have a prior "
              f"({int(np.isfinite(_pv[_mi]).sum())} of the {len(_mi)} initial members; prior median there {np.nanmedian(_pv[_mi]):.3f}); "
              f"stars without one: {member_prior_missing}; clip [{member_prior_clip:g}, {1 - member_prior_clip:g}]; background sigma floor {member_prior_bg_floor:g} mas/yr"
              + (f"; {_n_unmasked} unmasked rows of the masked fit ignored (their {member_prior_col} is a posterior)" if _n_unmasked else ''))

    # --members_5p_only (TEST): bar stars WITHOUT a Gaia PM solution (2p
    # stars, and synthetic HST-only rows) from membership — their PMs are
    # frame-coupled, the ingredient of the mixed-membership mu<->r feedback.
    _no5p_sidx = None
    if members_5p_only:
        _no5p_sidx = np.where(~(
            np.isfinite(gaia_catalog['pmra'].to_numpy(float))
            & np.isfinite(gaia_catalog['pmdec'].to_numpy(float))))[0]
        print(f"  members_5p_only: {len(_no5p_sidx)} stars without Gaia PMs "
              f"barred from membership")

    # Membership (seeded, frozen or sigma-clipped) never bypasses the bad-data mask: a star
    # the solver will not trust for alignment (Gaia RUWE > 1.4; NaN RUWE = 2p/HST-only stays
    # trusted) is not a member either.  A seed lists LIKELY members; it does not make their
    # astrometry good (user 2026-10-12: 22 NGC_55 seed members with RUWE > 1.4 moved the
    # rotation mu_pop,dec by ~-30 uas/yr and made it floor-dependent).
    _untrusted_sidx = None
    if not keep_untrusted_members:
        _untrusted_sidx = np.where(~np.asarray(solver.gaia_trustworthy, bool))[0]
        _n_bar = len(np.intersect1d(np.asarray(member_sidx, int), _untrusted_sidx))
        print(f"  member quality mask: {len(_untrusted_sidx)} untrusted stars (solver trust rule: DR3 RUWE/excess-noise, DR4 q0 ref_ok) "
              f"barred from membership ({_n_bar} of the initial members; incl. {int(np.asarray(getattr(solver, 'gaia_domain_dropped', np.zeros(0, bool)), bool).sum())} outside the Gaia calibration domain)")
    # 12-23 (audit SH-1): stars whose HST detections disagree with each other in the source alignment (bp3m.star_flags) are
    # barred from membership as well, whatever keep_untrusted_members says (that switch is about the Gaia trust rule).
    from bp3m.star_flags import ids_of_file as _misfit_ids
    _mf_sidx = np.where(np.isin(gaia_catalog['Gaia_id'].to_numpy(np.int64), _misfit_ids(Path(bp3m_dir) / 'stellar_astrometry.csv')))[0]
    print(f"  member quality mask: {len(_mf_sidx)} star(s) with inconsistent HST detections (hst_misfit, source run {Path(bp3m_dir).name}) "
          f"barred from membership ({len(np.intersect1d(np.asarray(member_sidx, int), _mf_sidx))} of the initial members)")
    _untrusted_sidx = _mf_sidx if _untrusted_sidx is None else np.union1d(_untrusted_sidx, _mf_sidx)
    # Optional colour window on membership (user 2026-10-23, NGC 300: Gaia analyses of the region suggest fitting the red
    # stars, BP-RP > 1, separately from the full sample).  Stars outside the window, or without a Gaia colour, are barred
    # from membership exactly like untrusted stars (seeded or not); the alignment is unaffected.
    if member_bp_rp_min is not None or member_bp_rp_max is not None:
        _bprp = (gaia_catalog['bp_rp'].to_numpy(float) if 'bp_rp' in gaia_catalog.columns
                 else (gaia_catalog['bpmag'].to_numpy(float) - gaia_catalog['rpmag'].to_numpy(float)
                       if 'bpmag' in gaia_catalog.columns and 'rpmag' in gaia_catalog.columns else np.full(solver.n_stars, np.nan)))
        _lo = -np.inf if member_bp_rp_min is None else float(member_bp_rp_min); _hi = np.inf if member_bp_rp_max is None else float(member_bp_rp_max)
        _out = ~(np.isfinite(_bprp) & (_bprp >= _lo) & (_bprp <= _hi))
        _col_sidx = np.where(_out)[0]
        _untrusted_sidx = _col_sidx if _untrusted_sidx is None else np.union1d(_untrusted_sidx, _col_sidx)
        _n_bar_c = len(np.intersect1d(np.asarray(member_sidx, int), _col_sidx))
        print(f"  member colour window: BP-RP in [{_lo:g}, {_hi:g}] -> {len(_col_sidx)} stars outside / without colour barred "
              f"from membership ({_n_bar_c} of the initial members)")

    # A vetted QSO anchor is never a member: its secular-aberration prior REPLACES the
    # member prior (QSO anchor design).  Both at once tie mu_pop directly to the
    # aberration value -- NGC_300 2026-09-28: 5 seed "members" were anchors, pinning
    # mu_pop to (-0.0046, -0.0018) +- 0.0005 whatever the floor or seed.
    _qso_bar_sidx = (np.asarray(_qso_sidx, int)
                     if _qso_sidx is not None and len(_qso_sidx) else None)
    if _qso_bar_sidx is not None:
        _clash = np.intersect1d(np.asarray(member_sidx, int), _qso_bar_sidx)
        if len(_clash):
            _gids = gaia_catalog['Gaia_id'].to_numpy(np.int64)[_clash]
            print(f"  WARNING: {len(_clash)} initial member(s) are vetted QSO anchors — "
                  f"removed from membership (QSO prior wins): "
                  + ', '.join(str(int(g)) for g in _gids))

    # Photometric veto (notebook 07/08 *_photometric.csv): only stars that PASSED the photometric panels (CMDs /
    # colour-colour) can be members, whatever their astrometry; the astrometric selection only seeds membership.
    # Stars without a verdict (not shown in the notebook, e.g. above its SIG_PM_MAX gate) are treated as rejected
    # (user 10-15).
    _phot_veto_sidx = None
    if photometric_veto is not None:
        _pv = pd.read_csv(Path(photometric_veto), dtype={'gaia_source_id': np.int64})
        _pas = _pv[_pv['phot_status'].astype(str) == 'pass']
        if 'source_index' in _pas.columns:
            _sg = (_pas['gaia_source_id'].to_numpy(np.int64) if 'gaia_source_id' in _pas.columns
                   else np.zeros(len(_pas), np.int64))
            _ss = pd.to_numeric(_pas['source_index'], errors='coerce').fillna(-1).astype(np.int64).to_numpy()
            _pids = [int(g) if g != 0 else int(-(si + 1)) for g, si in zip(_sg, _ss)]
        else:
            _pids = [int(g) for g in _pas['gaia_source_id'].values]
        _pass_sidx = np.array(sorted(star_id_to_idx[g] for g in _pids if g in star_id_to_idx), dtype=int)
        _phot_veto_sidx = np.setdiff1d(np.arange(solver.n_stars), _pass_sidx)
        if _GONLY is not None and _GONLY.any():
            # src_1116_gonly: a Gaia-only star without a veto row would be barred silently -> hard error unless asked for
            _go_ids = gaia_catalog['Gaia_id'].to_numpy(np.int64)[_GONLY]
            _go_norow = ~np.isin(_go_ids, _pv['gaia_source_id'].to_numpy(np.int64))
            _go_rule = os.environ.get('BP3M_GAIA_ONLY_VETO_MISSING', 'error')
            _go_pass = int(np.isin(np.where(_GONLY)[0], _pass_sidx).sum())
            print(f"  photometric veto and the {int(_GONLY.sum())} Gaia-only stars: {_go_pass} pass, "
                  f"{int(_GONLY.sum()) - _go_pass - int(_go_norow.sum())} rejected, {int(_go_norow.sum())} without a row")
            if _go_norow.any() and _go_rule != 'bar':
                raise SystemExit(f"photometric veto {Path(photometric_veto).name} has no row for {int(_go_norow.sum())} of the "
                                 f"{int(_GONLY.sum())} Gaia-only stars (e.g. {_go_ids[_go_norow][:3].tolist()}): they would be barred "
                                 f"from membership silently.  Build the veto from an alignment made with BP3M_GAIA_ONLY_STARS=1 (its "
                                 f"stellar_astrometry.csv lists them), or set BP3M_GAIA_ONLY_VETO_MISSING=bar to bar them on purpose")
        _n_rej = int((_pv['phot_status'].astype(str) == 'reject').sum())
        print(f"  photometric veto {Path(photometric_veto).name}: {len(_pas)} passed / {_n_rej} rejected in the "
              f"photometric panels; {len(_pass_sidx)} passing stars in this solve may be members, the other "
              f"{len(_phot_veto_sidx)} (rejected or without a verdict) are barred "
              f"({len(np.intersect1d(np.asarray(member_sidx, int), _phot_veto_sidx))} of the initial members)")

    _CYC = {'hist': [], 'locked': None}      # 11-16 (src_1116_memfreeze): membership limit-cycle guard, see the end of _freeze_members
    def _freeze_members(_sidx):
        _sidx = np.asarray(_sidx, int)
        if _seed_frozen_sidx is not None:
            _sidx = np.intersect1d(_sidx, _seed_frozen_sidx)
        if _phot_veto_sidx is not None:
            _sidx = np.setdiff1d(_sidx, _phot_veto_sidx)
        if _gaia_pos_sidx is not None:
            _sidx = np.setdiff1d(_sidx, _gaia_pos_sidx)
        if _no5p_sidx is not None:
            _sidx = np.setdiff1d(_sidx, _no5p_sidx)
        if _untrusted_sidx is not None:
            _sidx = np.setdiff1d(_sidx, _untrusted_sidx)
        if _qso_bar_sidx is not None:
            _sidx = np.setdiff1d(_sidx, _qso_bar_sidx)
        # 11-16 (user agreed): hard in/out membership can enter a limit cycle (Ret II: 2008 <-> 2009 members, one star on the boundary,
        # mu flipping by 0.004 mas/yr every iteration, never converging).  When a member set REPEATS an earlier one (not the immediately
        # preceding one = convergence) and the states of that cycle differ by at most max(2, 0.2 %) stars, membership is frozen for the
        # rest of the fit at the stars common to all states of the cycle (the flipping boundary stars are left out).
        if _CYC['locked'] is not None:
            return _CYC['locked']
        _h = _CYC['hist']
        if len(_h) >= 2 and not np.array_equal(_sidx, _h[-1]):
            for _k in range(len(_h) - 2, max(-1, len(_h) - 9), -1):
                if np.array_equal(_sidx, _h[_k]):
                    _inter, _un = _h[_k], _h[_k]
                    for _s in _h[_k + 1:]:
                        _inter = np.intersect1d(_inter, _s); _un = np.union1d(_un, _s)
                    if len(_un) - len(_inter) <= max(2, int(0.002 * len(_un))):
                        _CYC['locked'] = _inter
                        print(f"    membership limit cycle (period {len(_h) - _k}, {len(_un) - len(_inter)} star(s) flipping): membership FROZEN at the "
                              f"{len(_inter)} stars common to all states of the cycle [src_1116_memfreeze]")
                        return _inter
                    break
        _h.append(_sidx)
        return _sidx

    if freeze_member_seed and np.isfinite(max_sigma_free_pm):
        # A frozen user seed IS the membership evidence: the phases may still
        # drop chi2 outliers against mu_pop, but must not drop members merely
        # because their free PM is poorly constrained (few epochs).  Without
        # this NGC_185 kept 2,294 of 40,244 seed members (2026-09-17).
        print(f"  Freeze: max_sigma_free_pm {max_sigma_free_pm} -> inf (poorly-constrained seed members stay members)")
        max_sigma_free_pm = np.inf
    member_sidx = _freeze_members(member_sidx)
    if members_hst_only or members_5p_only or _untrusted_sidx is not None or _phot_veto_sidx is not None:
        print(f"  Initial members after bars: {len(member_sidx)}")

    # ── μ_pop prior: weighted mean of initial members ─────────────────────────
    _extra = sigma_pm ** 2 + pm_sys_floor ** 2
    _mem_pm_ra   = _pmra_v1_only[member_sidx]
    _mem_pm_dec  = _pmdec_v1_only[member_sidx]
    _mem_sig_ra  = _sig_pmra_init[member_sidx]
    _mem_sig_dec = _sig_pmdec_init[member_sidx]
    _fin_m = np.isfinite(_mem_pm_ra) & np.isfinite(_mem_pm_dec)
    _n_prior_members = int(_fin_m.sum())
    if _fin_m.sum() >= 3:
        _wra  = 1.0 / (_mem_sig_ra[_fin_m]  ** 2 + _extra)
        _wdec = 1.0 / (_mem_sig_dec[_fin_m] ** 2 + _extra)
        _mu_ra_v1   = float(np.sum(_wra  * _mem_pm_ra[_fin_m])  / np.sum(_wra))
        _mu_dec_v1  = float(np.sum(_wdec * _mem_pm_dec[_fin_m]) / np.sum(_wdec))
        _unc_ra_v1  = float(1.0 / np.sqrt(np.sum(_wra)))
        _unc_dec_v1 = float(1.0 / np.sqrt(np.sum(_wdec)))
        _mu_v1_mean = np.array([_mu_ra_v1, _mu_dec_v1])
    else:
        _mu_v1_mean = None
        _unc_ra_v1 = _unc_dec_v1 = 0.0

    if freeze_mu_pop_init and _mu_init_arr is not None:
        # --freeze_mu_pop_init: the explicit hyperprior is centred on
        # --mu_pop_init, as documented. (Previously the v1-member weighted
        # mean silently overrode the centre, so a tiny --mu_pop_prior_sigma
        # pinned μ_pop to the v1 mean instead of the requested value.)
        mu_pop_prior = _mu_boot.copy()
        print(f"  μ_pop prior centred on --mu_pop_init (frozen): "
              f"({mu_pop_prior[0]:+.4f}, {mu_pop_prior[1]:+.4f}) mas/yr  "
              f"[prior σ = ±{mu_pop_prior_sigma:.2g} mas/yr]")
        if _mu_v1_mean is not None:
            print(f"  v1-member weighted mean (N={_n_prior_members}, reference only): "
                  f"({_mu_v1_mean[0]:+.4f} ± {_unc_ra_v1:.4f}, "
                  f"{_mu_v1_mean[1]:+.4f} ± {_unc_dec_v1:.4f}) mas/yr")
    elif _mu_v1_mean is not None:
        mu_pop_prior = _mu_v1_mean
        print(f"  μ_pop prior from v1 members (N={_n_prior_members}): "
              f"({mu_pop_prior[0]:+.4f} ± {_unc_ra_v1:.4f}, "
              f"{mu_pop_prior[1]:+.4f} ± {_unc_dec_v1:.4f}) mas/yr  "
              f"[prior σ = ±{mu_pop_prior_sigma:.2g} mas/yr]")
    else:
        print("  WARNING: too few members with finite v1 PMs; using bootstrap center as prior")
        mu_pop_prior = _mu_boot.copy()

    C_pop_prior_inv = np.eye(2) / mu_pop_prior_sigma ** 2
    global _JPRIOR
    _JPRIOR = None
    if mu_pop_prior_from_modes:
        # 2026-11-07 (handoff GAIA_MASKED_POPFIT_BP3M_HANDOFF.md M4.3): the masked Gaia-only fit's JOINT posterior over (mu_dwarf, field)
        # as the prior over (mu_pop, z): the modes file carries popfit_mu_mean / popfit_mu_cov / popfit_mu_z_cov (mu vs the whitened modes).
        # Replaces the LVD / v1-member prior (M4.4: the LVD priors are inside the export).
        _gm = getattr(solver, 'gaia_modes', None)
        if _gm is None or not getattr(solver, 'n_gz', 0):
            raise SystemExit('--mu_pop_prior_from_modes needs Gaia field modes (--gaia_field_modes with a pop_fit / masked export modes file)')
        _mz = np.load(_gm.path, allow_pickle=True)
        if 'popfit_mu_mean' not in _mz.files:
            raise SystemExit(f'--mu_pop_prior_from_modes: {Path(_gm.path).name} carries no popfit_mu_* arrays (not a masked-export modes file)')
        _mmu = np.asarray(_mz['popfit_mu_mean'], float); _Cmu = np.asarray(_mz['popfit_mu_cov'], float); _Cmz = np.asarray(_mz['popfit_mu_z_cov'], float)
        _K = int(solver.n_gz)
        if _Cmz.shape != (2, _K):
            raise SystemExit(f'--mu_pop_prior_from_modes: popfit_mu_z_cov is {_Cmz.shape}, (2, {_K}) expected')
        _Sig = np.block([[_Cmu, _Cmz], [_Cmz.T, np.eye(_K)]]); _Sig = 0.5 * (_Sig + _Sig.T)
        _ev = np.linalg.eigvalsh(_Sig)
        if _ev.min() <= 0:
            raise SystemExit(f'--mu_pop_prior_from_modes: the joint (mu, z) covariance is not positive definite (min eigenvalue {_ev.min():.2e})')
        _P = np.linalg.inv(_Sig)
        mu_pop_prior = _mmu.copy(); C_pop_prior_inv = _P[:2, :2].copy()
        _JPRIOR = dict(m_mu=_mmu, P_mz=_P[:2, 2:].copy(), P_zz=_P[2:, 2:].copy())
        _sd_c = np.sqrt(np.diag(_Cmu)); _sd_m = np.sqrt(np.diag(np.linalg.inv(C_pop_prior_inv)))
        print(f"  μ_pop prior JOINT with the field modes ({Path(_gm.path).name}): mean ({_mmu[0]:+.4f}, {_mmu[1]:+.4f}) mas/yr, "
              f"marginal sd ({_sd_c[0]:.4f}, {_sd_c[1]:.4f}), conditional on z ({_sd_m[0]:.4f}, {_sd_m[1]:.4f}); "
              f"|corr(mu, z)| max {np.abs(_Cmz / _sd_c[:, None]).max():.2f}  [handoff M4.3; LVD / v1-member prior replaced]")
    mu_pop_current  = mu_pop_prior.copy()

    # ── Nσ reference: the initial μ_pop, with its provenance ─────────────────
    # Every phase prints the Mahalanobis distance of the current μ_pop from
    # this reference, using that phase's own posterior μ_pop covariance.
    _mu_init_ref = _mu_boot.copy()
    if freeze_mu_pop_init and _mu_init_arr is not None:
        _mu_ref_label = f'--mu_pop_init [{mu_pop_init_source or "user"}]'
    elif _mu_init_arr is not None and mu_pop_init_source:
        _mu_ref_label = f'sigma-clip bootstrap seeded from [{mu_pop_init_source}] init'
    elif _v1_pm_loaded:
        _mu_ref_label = 'empirical v1 sigma-clip bootstrap'
    else:
        _mu_ref_label = 'empirical Gaia sigma-clip bootstrap'
    print(f"  Nσ reference: μ_init=({_mu_init_ref[0]:+.4f}, {_mu_init_ref[1]:+.4f}) mas/yr  "
          f"({_mu_ref_label})")

    def _nsig_init(_mu, _C2):
        """Mahalanobis distance of _mu from μ_init under 2×2 posterior cov _C2."""
        if _C2 is None:
            return np.nan
        try:
            _d = np.asarray(_mu, float) - _mu_init_ref
            return float(np.sqrt(_d @ np.linalg.solve(np.asarray(_C2, float), _d)))
        except Exception:
            return np.nan

    # Print Gaia weighted PM mean for the same initial members (reference only)
    _gaia_pmra_col   = gaia_catalog['pmra'].to_numpy(float)[member_sidx]
    _gaia_pmdec_col  = gaia_catalog['pmdec'].to_numpy(float)[member_sidx]
    _gaia_sig_ra_col = gaia_catalog['pmra_error'].to_numpy(float)[member_sidx]
    _gaia_sig_dec_col = gaia_catalog['pmdec_error'].to_numpy(float)[member_sidx]
    _gaia_fin = np.isfinite(_gaia_pmra_col) & np.isfinite(_gaia_pmdec_col)
    if _gaia_fin.sum() > 0:
        _gw_ra  = 1.0 / (_gaia_sig_ra_col[_gaia_fin]  ** 2 + _extra)
        _gw_dec = 1.0 / (_gaia_sig_dec_col[_gaia_fin] ** 2 + _extra)
        _gmu_ra  = float(np.sum(_gw_ra  * _gaia_pmra_col[_gaia_fin])  / np.sum(_gw_ra))
        _gmu_dec = float(np.sum(_gw_dec * _gaia_pmdec_col[_gaia_fin]) / np.sum(_gw_dec))
        _gunc_ra  = float(1.0 / np.sqrt(np.sum(_gw_ra)))
        _gunc_dec = float(1.0 / np.sqrt(np.sum(_gw_dec)))
        print(f"  Gaia PM mean for initial members (N={_gaia_fin.sum()}, reference only): "
              f"({_gmu_ra:+.4f} ± {_gunc_ra:.4f}, "
              f"{_gmu_dec:+.4f} ± {_gunc_dec:.4f}) mas/yr")

    # Recompute gaia_n_hst_used to reflect the v1 flags we just applied
    solver.gaia_n_hst_used[:] = 0
    for _img in image_names:
        _d = solver._img_data.get(_img)
        if _d is None:
            continue
        _use_any = _d['use_for_fit'] | _d.get('use_for_astrom', _d['use_for_fit'])
        np.add.at(solver.gaia_n_hst_used, _d['sidx'][_use_any], 1)

    # 12-24 (audit POP-05): images with no alignment detection whose astrometry-only detections still inform stars
    _na0 = no_align_images(solver, image_names)
    if _na0:
        print(f"  WARNING (POP-05): {len(_na0)} image(s) have NO alignment detection but "
              f"{sum(t[1] for t in _na0)} astrometry-only detection(s); BP3M_POP_ASTROM_IMGCOV={_pop_astrom_imgcov_mode()}"
              + (" -> they enter the star equations as if the image offset were known" if _pop_astrom_imgcov_mode() == 'off' else ""))
        for _t in _na0[:20]:
            print(f"    {_t[0]}: {_t[1]} detection(s), offset prior sigma {_t[2]:.3g} / {_t[3]:.3g} mas")

    # ── Shared parallax zero-point offset (user 2026-10-20) ─────────────────────
    # Pinning every member's parallax to the literature value ignores a local Gaia parallax zero-point; through each
    # star's PM-parallax covariance the pull toward plx_pop can drag mu_pop along.  With --fit_plx_offset the member
    # prior is N(plx_pop + delta, sigma_plx_tot^2) with ONE shared delta per field, re-estimated after every solve from the
    # members' FREE posteriors (population prior removed): delta = sum w (plx_free - plx_pop) / (sum w + sigma_delta^-2),
    # w = 1 / (C_free[4,4] + sigma_plx_tot^2), prior delta ~ N(0, plx_offset_prior_sigma^2).  Alternating with the joint
    # (r, mu_pop) solve this is block coordinate ascent on the marginal likelihood.
    _plx = {'eff': float(plx_pop), 'off': 0.0, 'sig': float('nan'), 'n': 0, 'hist': [], 'on': bool(fit_plx_offset), 'prior_sigma': float(plx_offset_prior_sigma)}
    global _CONDPLX
    if os.environ.get('BP3M_MEMBER_COND_PLX', '') == '1':
        _CONDPLX = {'plx': float(plx_pop), 'sig': float(sigma_plx_tot)}
        print(f"  membership test CONDITIONED on plx = plx_pop_eff ({plx_pop:.5f} mas, sigma {sigma_plx_tot:.5f}) [BP3M_MEMBER_COND_PLX=1, src_1116_condmem]")

    def _update_plx_offset(a_free, C_free, member_sidx_arg):
        if not fit_plx_offset or len(member_sidx_arg) == 0:
            return
        cf = C_free[member_sidx_arg, 4, 4]; ok = np.isfinite(cf) & (cf > 0)
        if ok.sum() < 5:
            return
        w = 1.0 / (cf[ok] + sigma_plx_tot ** 2); d = a_free[member_sidx_arg, 4][ok] - plx_pop
        wp = float(plx_offset_prior_sigma) ** -2
        off = float(np.sum(w * d) / (np.sum(w) + wp)); sig = float(1.0 / np.sqrt(np.sum(w) + wp))
        _plx.update(eff=plx_pop + off, off=off, sig=sig, n=int(ok.sum())); _plx['hist'].append(off)
        if _CONDPLX is not None: _CONDPLX['plx'] = plx_pop + off
        print(f"    parallax offset: delta={off * 1e3:+.4f} ± {sig * 1e3:.4f} uas (n={int(ok.sum())} members; plx_pop_eff={_plx['eff']:.6f} mas)")

    # ── Convenience wrapper: inject QSO anchor args into every _joint_solve call
    def _solve(member_sidx_arg, mu_pop_arg, r_arg,
               fix_r_arg=False, z_weights_arg=None, update_z_arg=True):
        return _joint_solve_pop(
            solver, image_names,
            member_sidx_arg, mu_pop_arg,
            sigma_pm, _plx['eff'], sigma_plx_tot,
            C_pop_prior_inv, mu_pop_prior,
            r_arg, fix_r=fix_r_arg, z_weights=z_weights_arg,
            qso_sidx=_qso_sidx,
            qso_pmra=_qso_pmra_mas,
            qso_pmdec=_qso_pmdec_mas,
            update_z=update_z_arg,
        )

    # 11-27 (user: fix A into production; gaiamag/leo_member_conv): the members' FREE posteriors that drive the parallax-offset
    # update and the membership test must be evaluated at the NEW (r, mu_pop).  _joint_solve_pop returns a_arr from BEFORE its
    # shared (r, mu_pop) step; with --fit_plx_offset that stale a_arr made delta track the previous prior centre (free plx moves
    # -0.75 x the delta step) -> two interleaved chains, a period-2 cycle on Leo I (534 <-> 539 members, mu_ra -43 <-> -100 uas/yr).
    # One extra fixed-r solve per iteration at the current state (same QSO / perspective / prior arguments through _solve).
    def _refresh_free_inputs(member_sidx_arg, mu_arg, r_arg, a_prev):
        solver._update_R(r_arg); solver._update_geometry(r_arg, a_prev)
        _, _, _, C_vT_n, a_n, _, _ = _solve(member_sidx_arg, mu_arg, r_arg, fix_r_arg=True, update_z_arg=False)
        return C_vT_n, a_n

    _iter_hist = []          # (phase, mu_pop, n_members, delta_plx) per joint iteration, for the non-convergence check

    def _check_no_cycle(phase_label, converged):
        """Hard error (user 11-27) when the last joint iterations alternate without shrinking (a limit cycle, not convergence)."""
        if converged or len(_iter_hist) < 5:
            return
        mu = np.array([h[1] for h in _iter_hist[-5:]]); d = np.diff(mu, axis=0)          # 4 steps
        for k in range(mu.shape[1]):
            dk = d[:, k]
            alt = np.all(dk[1:] * dk[:-1] < 0)
            if alt and abs(dk[-1]) > 1e-3 and abs(dk[-1]) >= 0.5 * abs(dk[-3]):
                raise RuntimeError(
                    f"pop fit {phase_label}: mu_pop component {k} alternates without shrinking over the last iterations "
                    f"(steps {np.round(dk * 1e3, 2).tolist()} uas/yr; members {[h[2] for h in _iter_hist[-5:]]}; "
                    f"plx offset {[None if h[3] is None else round(h[3] * 1e3, 2) for h in _iter_hist[-5:]]} uas) -- a limit cycle, "
                    f"not a converged solution (gaiamag/leo_member_conv)")

    # ── Phase 1: μ-only solve (r fixed at v1 values) ──────────────────────────
    print(f"\n  Phase 1: μ-only solve ({n_iter_mu} iterations, r fixed)...")
    r_current = r_bp3m.copy()
    C_shared_mu = None
    for mu_iter in range(n_iter_mu):
        _, mu_pop_new, C_shared_mu, C_vT, a_arr, _, _ = _solve(
            member_sidx, mu_pop_current, r_current, fix_r_arg=True,
        )
        delta_mu = float(np.max(np.abs(mu_pop_new - mu_pop_current)))
        _mu_pop_used = mu_pop_current.copy()   # mu_pop baked into a_arr
        mu_pop_current = mu_pop_new
        _a_free, _C_free = _compute_free_stellar_posterior(
            a_arr, C_vT, member_sidx, sigma_pm, sigma_plx_tot, _mu_pop_used, _plx['eff'],
            solver._C_VG_inv_per_star)
        _update_plx_offset(_a_free, _C_free, member_sidx)
        member_sidx = _freeze_members(_select_members_from_a(
            _a_free, mu_pop_current, _n_hst_det, _C_free, sigma_pm,
            sigma_clip=member_sigma_clip, pm_sys_floor=pm_sys_floor,
            max_sigma_free_pm=max_sigma_free_pm))
        print(f"    iter {mu_iter + 1}/{n_iter_mu}: "
              f"μ_pop=({mu_pop_current[0]:+.4f}, {mu_pop_current[1]:+.4f}) mas/yr  "
              f"Δμ={delta_mu:.4e}  Nσ_init={_nsig_init(mu_pop_current, C_shared_mu):.2f}  "
              f"members={len(member_sidx)}")
        if delta_mu < 1e-6:
            print(f"    Converged.")
            break

    if C_shared_mu is not None:
        sigma_mu_1 = np.sqrt(np.diag(C_shared_mu))
        print(f"  Phase 1 final: μ_pop=({mu_pop_current[0]:+.4f} ± {sigma_mu_1[0]:.4f}, "
              f"{mu_pop_current[1]:+.4f} ± {sigma_mu_1[1]:.4f}) mas/yr  "
              f"Nσ_init={_nsig_init(mu_pop_current, C_shared_mu):.2f} "
              f"(cov conditional on r fixed)")

    # ── Phase 2: joint solve (r + μ_pop) ─────────────────────────────────────
    # σ_μpop per iteration, from the JOINT shared covariance: the μ_pop block
    # is C_shared[n_r:, n_r:], i.e. marginal over the alignment r.  (Phase 1's
    # 2×2 C_shared is conditional on r fixed, which is why it is much smaller.)
    _n_r_shared = len(image_names) * solver.N_R

    def _mu_cov_of(_C_shared):
        """2×2 marginal μ_pop covariance block of the joint shared covariance."""
        return None if _C_shared is None else _C_shared[_n_r_shared:, _n_r_shared:]

    def _sigma_mu_of(_C_shared):
        _C2 = _mu_cov_of(_C_shared)
        if _C2 is None:
            return np.nan, np.nan
        _s = np.sqrt(np.diag(_C2))
        return float(_s[0]), float(_s[1])

    _unify_tot = [0, 0]

    def _unify(_msidx, _say=False):
        """12-23 (audit POP-01, T5): --member_astrom_only drop / promote, applied whenever the member list is (re)made."""
        _nd, _np_ = _unify_member_detections(solver, image_names, _msidx, member_astrom_only)
        _unify_tot[0] += _nd; _unify_tot[1] += _np_
        if _say or _nd or _np_:
            print(f"  --member_astrom_only {member_astrom_only}: {_nd} member detections dropped, {_np_} promoted to fit detections "
                  f"(totals so far {_unify_tot[0]} / {_unify_tot[1]})")

    if member_astrom_only != 'keep' and n_iter_joint > 0:
        _unify(member_sidx, _say=True)
    if hst_members_fit and n_iter_joint > 0:
        _n_prom = _promote_hst_members(solver, image_names, member_sidx, _hst_only_glob, all_hst=hst_all_fit)
        print(f"  --{'hst_all_fit' if hst_all_fit else 'hst_members_fit'}: {_n_prom} HST-only "
              f"{'' if hst_all_fit else 'member '}detections promoted to fit detections for the joint phases")
    print(f"\n  Phase 2: joint solve ({n_iter_joint} iterations)...")
    C_shared_joint = None
    for jt_iter in range(n_iter_joint):
        if _MEMOPT:                      # ev11: the previous iteration's n x n C_shared is not needed during the solve
            C_shared_joint = None
        r_new, mu_pop_new, C_shared_joint, C_vT, a_arr, _, _ = _solve(
            member_sidx, mu_pop_current, r_current,
        )
        delta_r  = float(np.max(np.abs(r_new - r_current)))
        delta_mu = float(np.max(np.abs(mu_pop_new - mu_pop_current)))
        r_current      = r_new
        mu_pop_current = mu_pop_new
        C_vT, a_arr = _refresh_free_inputs(member_sidx, mu_pop_current, r_current, a_arr)     # 11-27 fix A
        _mu_pop_used = mu_pop_current.copy()   # mu_pop baked into a_arr (the refreshed one)
        _a_free, _C_free = _compute_free_stellar_posterior(
            a_arr, C_vT, member_sidx, sigma_pm, sigma_plx_tot, _mu_pop_used, _plx['eff'],
            solver._C_VG_inv_per_star)
        _update_plx_offset(_a_free, _C_free, member_sidx)
        member_sidx = _freeze_members(_select_members_from_a(
            _a_free, mu_pop_current, _n_hst_det, _C_free, sigma_pm,
            sigma_clip=member_sigma_clip, pm_sys_floor=pm_sys_floor,
            max_sigma_free_pm=max_sigma_free_pm))
        if fit_members_only:
            _restrict_to_members(solver, image_names, member_sidx)
        if hst_members_fit:
            _promote_hst_members(solver, image_names, member_sidx, _hst_only_glob, all_hst=hst_all_fit)
        if member_astrom_only != 'keep':
            _unify(member_sidx)
        _iter_hist.append(('phase2', mu_pop_current.copy(), len(member_sidx), _plx['off'] if _plx['on'] else None))
        _smu = _sigma_mu_of(C_shared_joint)
        print(f"    iter {jt_iter + 1}/{n_iter_joint}: "
              f"μ_pop=({mu_pop_current[0]:+.4f}±{_smu[0]:.4f}, "
              f"{mu_pop_current[1]:+.4f}±{_smu[1]:.4f})  "
              f"Δr={delta_r:.3e}  Δμ={delta_mu:.3e}  "
              f"Nσ_init={_nsig_init(mu_pop_current, _mu_cov_of(C_shared_joint)):.2f}  "
              f"members={len(member_sidx)}")
        solver._update_R(r_current)
        solver._update_geometry(r_current, a_arr)
        if delta_r < 1e-6 and delta_mu < 1e-6:
            print(f"    Converged.")
            break
    if n_iter_alpha <= 0:
        _check_no_cycle('phase 2', converged=(delta_r < 1e-6 and delta_mu < 1e-6) if n_iter_joint > 0 else True)

    # ── Phase 3: joint solve + per-image alpha update ────────────────────────
    if n_iter_alpha > 0:
        print(f"\n  Phase 3: joint solve + alpha update ({n_iter_alpha} iterations)...")
        C_shared_joint_p3 = C_shared_joint   # may be updated in loop
        for al_iter in range(n_iter_alpha):
            if _MEMOPT:                  # ev11: neither the Phase-2 nor the previous iteration's C_shared is held during the solve
                C_shared_joint = C_shared_joint_p3 = None
            r_new, mu_pop_new, C_shared_joint_p3, C_vT, a_arr, _, _ = _solve(
                member_sidx, mu_pop_current, r_current,
            )
            solver._update_R(r_new)
            solver._update_geometry(r_new, a_arr)

            alpha_info = _compute_alpha_updates(solver, image_names, r_new, a_arr,
                                                 alpha_damp=alpha_damp)

            delta_r     = float(np.max(np.abs(r_new - r_current)))
            delta_mu    = float(np.max(np.abs(mu_pop_new - mu_pop_current)))
            r_current      = r_new
            mu_pop_current = mu_pop_new
            C_vT, a_arr = _refresh_free_inputs(member_sidx, mu_pop_current, r_current, a_arr)     # 11-27 fix A
            _mu_pop_used = mu_pop_current.copy()   # mu_pop baked into a_arr (the refreshed one)
            _a_free, _C_free = _compute_free_stellar_posterior(
                a_arr, C_vT, member_sidx, sigma_pm, sigma_plx_tot, _mu_pop_used, _plx['eff'],
                solver._C_VG_inv_per_star)
            _update_plx_offset(_a_free, _C_free, member_sidx)
            member_sidx = _freeze_members(_select_members_from_a(
                _a_free, mu_pop_current, _n_hst_det, _C_free, sigma_pm,
                sigma_clip=member_sigma_clip, pm_sys_floor=pm_sys_floor,
                max_sigma_free_pm=max_sigma_free_pm))
            if fit_members_only:
                _restrict_to_members(solver, image_names, member_sidx)
            if hst_members_fit:
                _promote_hst_members(solver, image_names, member_sidx, _hst_only_glob, all_hst=hst_all_fit)
            if member_astrom_only != 'keep':
                _unify(member_sidx)

            for img, n_use, n_tot, alpha_prev, alpha_raw, alpha_new in alpha_info:
                tag = '  ← raised' if alpha_new > alpha_prev + 1e-4 else (
                      '  ← lowered' if alpha_new < alpha_prev - 1e-4 else '')
                print(f"    {img}: {n_use:4d}/{n_tot:4d} align  "
                      f"α_prev={alpha_prev:.3f}  α_raw={alpha_raw:.3f}  "
                      f"α_new={alpha_new:.3f}{tag}")

            delta_alpha_max = (max(abs(ai[5] - ai[3]) for ai in alpha_info)
                               if alpha_info else 0.0)
            _iter_hist.append(('phase3', mu_pop_current.copy(), len(member_sidx), _plx['off'] if _plx['on'] else None))
            _smu = _sigma_mu_of(C_shared_joint_p3)
            print(f"    iter {al_iter + 1}/{n_iter_alpha}: "
                  f"μ_pop=({mu_pop_current[0]:+.4f}±{_smu[0]:.4f}, "
                  f"{mu_pop_current[1]:+.4f}±{_smu[1]:.4f})  "
                  f"Δr={delta_r:.3e}  Δμ={delta_mu:.3e}  "
                  f"Δα_max={delta_alpha_max:.3e}  "
                  f"Nσ_init={_nsig_init(mu_pop_current, _mu_cov_of(C_shared_joint_p3)):.2f}  "
                  f"members={len(member_sidx)}")
            if delta_r < 1e-6 and delta_mu < 1e-6 and delta_alpha_max < 1e-4:
                print(f"    Converged.")
                break
        _check_no_cycle('phase 3', converged=(delta_r < 1e-6 and delta_mu < 1e-6 and delta_alpha_max < 1e-4))

        C_shared_joint = C_shared_joint_p3

    # ── Re-open detections using Phase 3 residual thresholds ─────────────────
    _p3_active = None
    if n_iter_phase4 > 0:
        # Save Phase 3 active set for diagnostics / soft-weights plot
        _p3_active = {
            img: solver._img_data[img]['use_for_fit'].copy()
            for img in image_names
            if solver._img_data.get(img) is not None
        }

        # Re-evaluate ALL detections (including v1-excluded ones) against
        # per-image adaptive thresholds derived from the Phase 3 trusted set.
        print(f"\n  Re-evaluating all detections using Phase 3 thresholds...")
        reopen_info = _reopen_detections(
            solver, image_names, r_current, a_arr)
        n_total_added   = sum(r[4] for r in reopen_info)
        n_total_removed = sum(r[5] for r in reopen_info)
        n_grand_total   = sum(r[1] for r in reopen_info)
        n_grand_after   = sum(r[3] for r in reopen_info)
        for img, n_tot, nb, na, nadd, nrem, thr in reopen_info:
            parts = []
            if nadd > 0:
                parts.append(f"+{nadd}")
            if nrem > 0:
                parts.append(f"-{nrem}")
            change_str = f" ({', '.join(parts)})" if parts else ""
            print(f"    {img}: {na}/{n_tot} pass threshold"
                  f"  (p3_used={nb}){change_str}  thresh={thr:.2f}")
        print(f"    Total: {n_grand_after}/{n_grand_total} detections pass threshold  "
              f"(+{n_total_added} re-admitted  -{n_total_removed} removed  "
              f"vs Phase 3 active set)")

        # Recompute _n_hst_det to include newly re-admitted detections so that
        # stars whose all-detections were v1-excluded can now qualify as members.
        _n_hst_det = np.zeros(solver.n_stars, dtype=int)
        for _img in image_names:
            _d = solver._img_data.get(_img)
            if _d is None:
                continue
            _use = _d['use_for_fit'] | _d.get('use_for_astrom', _d['use_for_fit'])
            np.add.at(_n_hst_det, _d['sidx'][_use], 1)

    # ── Phase 4 ───────────────────────────────────────────────────────────────
    def _apply_z_threshold(z_dict: dict, thresh: float) -> dict:
        return {img: (z * (z >= thresh) if z is not None else None)
                for img, z in z_dict.items()}

    z_weights_final = None
    if n_iter_phase4 > 0 and phase4_mode == 'hard':
        # ── Phase 4 (hard): population-aware Tests 1+2+3, iterate until stable
        print(f"\n  Phase 4: hard-weight outlier rejection  "
              f"({n_iter_phase4} max iterations, α frozen)...")
        C_shared_joint_p4 = C_shared_joint
        ok_star_prev = None

        for h_iter in range(n_iter_phase4):
            if _MEMOPT:
                C_shared_joint = C_shared_joint_p4 = None
            r_new, mu_pop_new, C_shared_joint_p4, C_vT_p4, a_arr_p4, _, _ = _solve(
                member_sidx, mu_pop_current, r_current,
            )
            solver._update_R(r_new)
            solver._update_geometry(r_new, a_arr_p4)

            delta_r  = float(np.max(np.abs(r_new - r_current)))
            delta_mu = float(np.max(np.abs(mu_pop_new - mu_pop_current)))
            _mu_pop_used   = mu_pop_current.copy()
            r_current      = r_new
            mu_pop_current = mu_pop_new
            a_arr          = a_arr_p4

            _a_free, _C_free = _compute_free_stellar_posterior(
                a_arr, C_vT_p4, member_sidx, sigma_pm, sigma_plx_tot, _mu_pop_used, _plx['eff'],
                solver._C_VG_inv_per_star)
            _update_plx_offset(_a_free, _C_free, member_sidx)

            ok_star, n_use_changed, uff_info = _hard_update_phase4(
                solver, image_names, r_current, a_arr, C_vT_p4,
                member_sidx, mu_pop_current,
                sigma_pm, _plx['eff'], sigma_plx_tot,
                ok_star_prev=ok_star_prev,
                a_free=_a_free, C_free=_C_free,
                mu_pop_solve=_mu_pop_used,
            )
            ok_star_prev = ok_star

            member_sidx = _freeze_members(_select_members_from_a(
                _a_free, mu_pop_current, _n_hst_det, _C_free, sigma_pm,
                sigma_clip=member_sigma_clip, pm_sys_floor=pm_sys_floor,
                max_sigma_free_pm=max_sigma_free_pm))
            if fit_members_only:
                _restrict_to_members(solver, image_names, member_sidx)
            if hst_members_fit:
                _promote_hst_members(solver, image_names, member_sidx, _hst_only_glob, all_hst=hst_all_fit)
            if member_astrom_only != 'keep':
                _unify(member_sidx)

            n_use_img = sum(d['use_for_fit'].sum()
                            for d in (solver._img_data.get(img) for img in image_names)
                            if d is not None)
            _smu = _sigma_mu_of(C_shared_joint_p4)
            print(f"    iter {h_iter + 1}/{n_iter_phase4}: "
                  f"μ_pop=({mu_pop_current[0]:+.4f}±{_smu[0]:.4f}, "
                  f"{mu_pop_current[1]:+.4f}±{_smu[1]:.4f})  "
                  f"Δr={delta_r:.3e}  Δμ={delta_mu:.3e}  "
                  f"Δuse={n_use_changed}  "
                  f"Nσ_init={_nsig_init(mu_pop_current, _mu_cov_of(C_shared_joint_p4)):.2f}  "
                  f"members={len(member_sidx)}")
            if delta_r < 1e-6 and delta_mu < 1e-6 and n_use_changed == 0:
                print(f"    Converged.")
                break

        C_shared_joint = C_shared_joint_p4

    elif n_iter_phase4 > 0 and phase4_mode == 'soft':
        # ── Phase 4 (soft): Student-t IRLS ───────────────────────────────────
        print(f"\n  Phase 4: soft-weight IRLS  ν={student_t_nu:.1f}  z_threshold={z_threshold:.2f}  "
              f"({n_iter_phase4} iterations, α frozen)...")

        # Evaluate z on the Phase 3 active set (before re-opening) to show the
        # warm-start distribution.
        _reopened_flags = {
            img: solver._img_data[img]['use_for_fit'].copy()
            for img in image_names
            if solver._img_data.get(img) is not None
        }
        for _img in image_names:
            _d = solver._img_data.get(_img)
            if _d is not None and _img in _p3_active:
                _d['use_for_fit']    = _p3_active[_img].copy()
                _d['use_for_astrom'] = _p3_active[_img].copy()
        _z_p3, _, _ = solver._update_soft_weights(r_current, a_arr, student_t_nu)
        for _img in image_names:
            _d = solver._img_data.get(_img)
            if _d is not None and _img in _reopened_flags:
                _d['use_for_fit']    = _reopened_flags[_img]
                _d['use_for_astrom'] = _reopened_flags[_img].copy()
        _p3_z_vals = np.concatenate([
            _z_p3[img][_p3_active[img]]
            for img in image_names
            if _z_p3.get(img) is not None and img in _p3_active
        ])
        _pcts = np.percentile(_p3_z_vals, [0, 16, 50, 84, 100]) if len(_p3_z_vals) else [np.nan]*5
        print(f"  Phase 3 active set z-values (warm start):  "
              f"min={_pcts[0]:.3f}  p16={_pcts[1]:.3f}  p50={_pcts[2]:.3f}  "
              f"p84={_pcts[3]:.3f}  max={_pcts[4]:.3f}  "
              f"(n={len(_p3_z_vals)}, n_below_thresh={int((_p3_z_vals < z_threshold).sum())})")

        _z_raw, n_det_total, n_eff = solver._update_soft_weights(
            r_current, a_arr, student_t_nu)
        z_weights_final = _apply_z_threshold(_z_raw, z_threshold)
        C_shared_joint_sw = C_shared_joint

        for sw_iter in range(n_iter_phase4):
            if _MEMOPT:
                C_shared_joint = C_shared_joint_sw = None
            r_new, mu_pop_new, C_shared_joint_sw, C_vT_sw, a_arr_sw, _, _ = _solve(
                member_sidx, mu_pop_current, r_current, z_weights_arg=z_weights_final,
            )
            solver._update_R(r_new)
            solver._update_geometry(r_new, a_arr_sw)

            _z_raw_new, n_det_total, n_eff_new = solver._update_soft_weights(
                r_new, a_arr_sw, student_t_nu)
            z_new = _apply_z_threshold(_z_raw_new, z_threshold)

            delta_r  = float(np.max(np.abs(r_new - r_current)))
            delta_mu = float(np.max(np.abs(mu_pop_new - mu_pop_current)))
            delta_z  = float(sum(
                np.sum(np.abs(z_new[img] - z_weights_final[img]))
                for img in image_names
                if z_new.get(img) is not None and z_weights_final.get(img) is not None))

            _mu_pop_used   = mu_pop_current.copy()
            r_current      = r_new
            mu_pop_current = mu_pop_new
            z_weights_final = z_new
            a_arr           = a_arr_sw

            _a_free, _C_free = _compute_free_stellar_posterior(
                a_arr, C_vT_sw, member_sidx, sigma_pm, sigma_plx_tot, _mu_pop_used, _plx['eff'],
                solver._C_VG_inv_per_star)
            _update_plx_offset(_a_free, _C_free, member_sidx)
            member_sidx = _freeze_members(_select_members_from_a(
                _a_free, mu_pop_current, _n_hst_det, _C_free, sigma_pm,
                sigma_clip=member_sigma_clip, pm_sys_floor=pm_sys_floor,
                max_sigma_free_pm=max_sigma_free_pm))
            if fit_members_only:
                _restrict_to_members(solver, image_names, member_sidx)
            if hst_members_fit:
                _promote_hst_members(solver, image_names, member_sidx, _hst_only_glob, all_hst=hst_all_fit)
            if member_astrom_only != 'keep':
                _unify(member_sidx)

            _smu = _sigma_mu_of(C_shared_joint_sw)
            print(f"    iter {sw_iter + 1}/{n_iter_phase4}: "
                  f"n_eff={n_eff_new:.0f}/{n_det_total}  "
                  f"μ_pop=({mu_pop_current[0]:+.4f}±{_smu[0]:.4f}, "
                  f"{mu_pop_current[1]:+.4f}±{_smu[1]:.4f})  "
                  f"Δr={delta_r:.3e}  Δμ={delta_mu:.3e}  Δz={delta_z:.3e}  "
                  f"Nσ_init={_nsig_init(mu_pop_current, _mu_cov_of(C_shared_joint_sw)):.2f}  "
                  f"members={len(member_sidx)}")
            if delta_r < 1e-6 and delta_mu < 1e-6 and delta_z < 1e-2:
                print(f"    Converged.")
                break

        C_shared_joint = C_shared_joint_sw

    n_r = len(image_names) * solver.N_R
    if C_shared_joint is None:
        # n_iter_joint=0 (e.g. pop-fit v2 frozen-alignment default): the
        # Phase-1 mu covariance is the final one.
        sigma_mu_joint = sigma_mu_1
    else:
        sigma_mu_joint = np.sqrt(np.diag(C_shared_joint[n_r:, n_r:]))
    print(f"\n  Final: μ_pop=({mu_pop_current[0]:+.4f} ± {sigma_mu_joint[0]:.4f}, "
          f"{mu_pop_current[1]:+.4f} ± {sigma_mu_joint[1]:.4f}) mas/yr  "
          f"Nσ_init={_nsig_init(mu_pop_current, C_shared_joint[n_r:, n_r:] if C_shared_joint is not None else np.diag(sigma_mu_joint ** 2)):.2f}")
    print(f"  Final members: {len(member_sidx)}")

    # ── CTE phase v2 (2026-10-06): per-detection chip/camera CTE model, fitted inside the production solve ──
    # Runs BEFORE the final posterior pass so mu_pop.json, stellar astrometry and the analytic posteriors are all
    # CTE-corrected; membership and z-weights stay frozen.  See bp3m/pipeline/cte_popfit_v2.py.
    _cte_C_mu = None
    _cte_summary = None
    if fit_cte_v2 and cte_v2_method == 'fixed_point' and getattr(solver, 'n_gz', 0):
        raise NotImplementedError('--cte_v2_method fixed_point does not handle the Gaia field-mode block; use the default '
                                  'newton method')
    if fit_cte_v2:
        from .cte_popfit_v2 import run_cte_v2
        _mu_nocte = mu_pop_current.copy()
        _frozen = C_shared_joint is None
        _CvT_cte = _a_cte = None
        if cte_v2_method == 'fixed_point':          # legacy loop: conditioned start state (it never moves z)
            _, _, _, _CvT_cte, _a_cte, _, _ = _solve(member_sidx, mu_pop_current, r_current, fix_r_arg=_frozen,
                                                     z_weights_arg=z_weights_final)
        r_current, mu_pop_current, _C_cte, _, _, _cte_info = run_cte_v2(
            solver, image_names, filtered_spi, star_id_to_idx,
            lambda m, mu, r, fx, z, uz=True: _solve(m, mu, r, fix_r_arg=fx, z_weights_arg=z, update_z_arg=uz),
            member_sidx, mu_pop_current, r_current, _a_cte, C_vT=_CvT_cte,
            anchor_sidx=_qso_sidx, sigma_pm=sigma_pm, sigma_plx_tot=sigma_plx_tot, C_pop_prior_inv=C_pop_prior_inv, fix_r=_frozen, z_weights=z_weights_final,
            n_iter=cte_v2_n_iter, time_order=cte_v2_time_order, output_dir=output_pfr, group_by=cte_v2_group, sigma_gamma=cte_v2_sigma_gamma,
            method=cte_v2_method, sigma_filter=cte_v2_sigma_filter, diag=cte_v2_diag)
        if not _cte_info.get('skipped'):
            if not _frozen and _C_cte is not None:
                C_shared_joint = _C_cte
                sigma_mu_joint = np.sqrt(np.diag(C_shared_joint[n_r:, n_r:]))
            if _cte_info.get('C_mu_cte') is not None:
                _cte_C_mu = np.asarray(_cte_info['C_mu_cte'], float)
            _cte_summary = {k: _cte_info.get(k) for k in (
                'method', 'groups', 'group_by', 'time_order', 'sigma_gamma_prior_px', 'sigma_filter_prior_px', 'frozen_r',
                'n_gaia_modes', 'mu_nocte', 'mu_cte', 'sigma_mu_cte', 'n_solves')}
            print(f"  CTE v2: mu_pop ({_mu_nocte[0]:+.4f}, {_mu_nocte[1]:+.4f}) -> "
                  f"({mu_pop_current[0]:+.4f}, {mu_pop_current[1]:+.4f}) mas/yr")

    # ── Final posterior pass at convergence ───────────────────────────────────
    print("\n  Final posterior pass...")
    if _MEMOPT and C_shared_joint is not None:   # ev11: below only 'C_shared_joint is None' is asked
        C_shared_joint = _RELEASED
    _CHOL_FINAL_PASS[0] = _MEMOPT_CHOL_FINAL          # ev12 BP3M_MEMOPT_CHOL=final: Cholesky in this pass only
    try:
        _, _, C_shared_final, C_vT_final, v_mean, _, K_img_final = _solve(
            member_sidx, mu_pop_current, r_current, z_weights_arg=z_weights_final, update_z_arg=False,
        )
    finally:
        _CHOL_FINAL_PASS[0] = False
    _gaia_final = getattr(solver, '_gaia_last', None)
    _persp_J = getattr(solver, '_persp_dmu_dmur', None)      # d mu_hat / d mu_r of the final (joint) solve
    if _PERSP is not None and os.environ.get('BP3M_PERSPECTIVE_CHECK') and _persp_J is not None:
        # Self-test (test runs only): the analytic sensitivity against a finite difference of two solves at the same
        # linearisation point.  mu_r enters the solve linearly, so the two must agree to rounding.
        _mr0 = _PERSP['mu_r']; _dmr = 0.01
        _mu_a = _solve(member_sidx, mu_pop_current, r_current, z_weights_arg=z_weights_final, update_z_arg=False)[1]
        _PERSP['mu_r'] = _mr0 + _dmr
        try:
            _mu_b = _solve(member_sidx, mu_pop_current, r_current, z_weights_arg=z_weights_final, update_z_arg=False)[1]
        finally:
            _PERSP['mu_r'] = _mr0
        _fd = (np.asarray(_mu_b) - np.asarray(_mu_a)) / _dmr
        print(f"  perspective self-test: d mu/d mu_r analytic ({_persp_J[0]:+.6f}, {_persp_J[1]:+.6f}) vs finite "
              f"difference ({_fd[0]:+.6f}, {_fd[1]:+.6f}); max |diff| {np.abs(_fd - _persp_J).max():.2e}")

    # ── Analytic marginalised posteriors (joint r + μ_pop propagation) ──────────
    print("\n  Computing analytic marginalised posteriors...")
    C_r     = C_shared_final[:n_r, :n_r]
    C_mu    = C_shared_final[n_r:, n_r:]    # (2, 2) μ_pop posterior covariance
    C_r_mu  = C_shared_final[:n_r, n_r:]    # (n_r, 2) r–μ_pop cross-covariance

    # Step 1: r-only extra covariance (existing analytic formula)
    v_mean_marg, v_cov_r = solver.compute_analytic_posteriors(
        r_current, C_r, v_mean, K_img_final, C_vT_final)

    # Step 2: build K_all (n_stars × 5 × n_r_tot) — same loop as compute_analytic_posteriors
    nr      = solver.N_R
    n_r_tot = nr * solver.n_images
    # src_1116_gonly: rows >= solver._gonly_start are Gaia-only stars without detections (K = 0) -> arrays for the detected
    # rows only (_nk = n_stars when the switch is off: unchanged code path)
    _nk = getattr(solver, '_gonly_start', None) if not getattr(solver, 'n_gz', 0) else None
    _nk = solver.n_stars if _nk is None else int(_nk)
    def _cvt_k_rows(_rows):
        """ev11 MEMOPT: C_vT K_all for the star rows _rows only (same np.add.at order per element as the full build)."""
        _loc = np.full(_nk, -1, np.int64); _loc[_rows] = np.arange(len(_rows))
        _Kc = np.zeros((len(_rows), 5, n_r_tot))
        for _j, _img in enumerate(solver.image_names):
            if K_img_final.get(_img) is None:
                continue
            _d = solver._img_data[_img]
            _use = _d['use_for_fit'] | _d.get('use_for_astrom', _d['use_for_fit'])
            if not _use.any():
                continue
            _sidx = _d['sidx'][_use]
            _in = _loc[_sidx] >= 0
            if _in.any():
                np.add.at(_Kc[:, :, _j * nr:_j * nr + nr], _loc[_sidx[_in]], K_img_final[_img][_use][_in])
        return np.einsum('nij,njk->nik', C_vT_final[_rows], _Kc)

    _mem_k = member_sidx[member_sidx < _nk]          # members with detections (all members when the switch is off)
    if _MEMOPT:   # ev11: no (n_det_stars x 5 x n_r) K_all / CvT_K; members' rows now, the C_extra_cross rows in chunks below
        K_all = None
        CvT_K = None
        CvT_K_mem = _cvt_k_rows(np.asarray(_mem_k, np.int64))
    else:
        K_all   = np.zeros((_nk, 5, n_r_tot))
        for _j, _img in enumerate(solver.image_names):
            if K_img_final.get(_img) is None:
                continue
            _d = solver._img_data[_img]
            _use = _d['use_for_fit'] | _d.get('use_for_astrom', _d['use_for_fit'])
            if not _use.any():
                continue
            _sidx = _d['sidx'][_use]
            np.add.at(K_all[:, :, _j * nr:_j * nr + nr], _sidx, K_img_final[_img][_use])

        # A_i = C_vT_i @ K_all_i  (sensitivity of v_i to r, n_stars × 5 × n_r_tot)
        CvT_K = np.einsum('nij,njk->nik', C_vT_final[:_nk], K_all)
        CvT_K_mem = None

    # ── Frame-marginalised μ_pop covariance (cut posterior; frozen-r mode) ────
    # μ̂ is a function of the frozen frame r̂.  Conditional on r̂ its
    # covariance is C_mu_cond; r̂ itself carries the ALIGNMENT-ONLY posterior
    # C_r_align from the upstream v1/v2 run.  Marginalising over the frame as
    # a single SHARED nuisance:
    #     C_mu_total = C_mu_cond + B C_r_align Bᵀ,   B = ∂μ̂/∂r̂
    # B is assembled from the same per-star response matrices (CvT_K) used by
    # compute_analytic_posteriors — the K-based propagation, so no double
    # counting: C_mu_cond is detection noise given the frame; the second term
    # is the alignment information that determined the frame.  The frame term
    # is common-mode by construction: it does NOT average down with the
    # number of members (naive per-star inflation would).  The overlap
    # correlation from members that are also alignment stars is neglected
    # (slightly conservative).
    _C_mu_total = None
    if C_shared_joint is None:
        _, _, _C_mu_cond, _, _, _, _ = _solve(
            member_sidx, mu_pop_current, r_current, fix_r_arg=True,
            z_weights_arg=z_weights_final, update_z_arg=False)
        _persp_J = getattr(solver, '_persp_dmu_dmur', None)  # frozen-r mode: the r-conditional sensitivity
        if _PERSP is None:
            _B_mu = (sigma_pm ** -2) * (
                _C_mu_cond @ (CvT_K_mem if _MEMOPT else CvT_K[_mem_k])[:, 2:4, :].sum(axis=0))
        else:
            _B_mu = (sigma_pm ** -2) * (
                _C_mu_cond @ np.einsum('nki,nkr->ir', _pm_A(_mem_k), (CvT_K_mem if _MEMOPT else CvT_K[_mem_k])[:, 2:4, :]))
        _C_r_align = None
        try:
            _C_r_file = np.load(bp3m_dir / 'C_r.npy')
            _pos = {n: k for k, n in enumerate(v1_image_names)}
            if (all(img in _pos for img in image_names)
                    and _C_r_file.shape[0] == len(v1_image_names) * nr):
                _sel = np.concatenate([
                    np.arange(_pos[img] * nr, _pos[img] * nr + nr)
                    for img in image_names])
                _C_r_align = _C_r_file[np.ix_(_sel, _sel)]
            else:
                print("  WARNING: cannot map upstream C_r.npy onto the "
                      "pop-fit image set — using the pop-fit C_r for the "
                      "frame floor instead")
        except Exception as _exc:
            print(f"  WARNING: upstream C_r.npy unavailable ({_exc}) — "
                  f"using the pop-fit C_r for the frame floor")
        if _C_r_align is None:
            _C_r_align = C_r
        _C_frame = _B_mu @ _C_r_align @ _B_mu.T
        _C_frame = 0.5 * (_C_frame + _C_frame.T)
        _C_mu_total = _C_mu_cond + _C_frame
        _s_c = np.sqrt(np.diag(_C_mu_cond))
        _s_f = np.sqrt(np.maximum(np.diag(_C_frame), 0.0))
        _s_t = np.sqrt(np.diag(_C_mu_total))
        print("  Frame-marginalised μ_pop uncertainty (cut posterior):")
        print(f"    conditional on r_hat: ({_s_c[0]:.4f}, {_s_c[1]:.4f}) mas/yr")
        print(f"    frame floor         : ({_s_f[0]:.4f}, {_s_f[1]:.4f}) mas/yr")
        print(f"    marginalised        : ({_s_t[0]:.4f}, {_s_t[1]:.4f}) mas/yr")
        sigma_mu_joint = _s_t

    # Step 3: μ_pop sensitivity for member stars
    #   ∂v_i/∂μ_pop = σ_pm^{-2} C_vT_i[:, 2:4]  (only for members, 0 for non-members)
    B_all = np.zeros((solver.n_stars, 5, 2))
    B_all[member_sidx] = (sigma_pm ** -2) * C_vT_final[member_sidx, :, 2:4]
    if _PERSP is not None:                  # d v_i / d mu = sigma^-2 C_vT_i[:, 2:4] A_i
        B_all[member_sidx] = np.einsum('njk,nkl->njl', B_all[member_sidx], _pm_A(member_sidx))

    # Step 4: full extra covariance = A C_r A^T + A C_{r,μ} B^T + B C_{μ,r} A^T + B C_μ B^T
    C_extra_mu    = np.einsum('nik,kl,njl->nij', B_all, C_mu, B_all)
    C_extra_cross = np.zeros((solver.n_stars, 5, 5))
    if _MEMOPT:   # ev11: the same per-star algebra over star chunks (BP3M_KALL_CHUNK_GB, default 2 GB for K + C_vT K + temporaries)
        _chunk = max(1, int(float(os.environ.get('BP3M_KALL_CHUNK_GB', '2')) * 1e9 // (8 * 5 * max(n_r_tot, 1) * 3)))
        for _lo in range(0, _nk, _chunk):
            _hi = min(_nk, _lo + _chunk)
            _Ck = _cvt_k_rows(np.arange(_lo, _hi))
            C_extra_cross[_lo:_hi] = (np.einsum('nik,kl,njl->nij', _Ck, C_r_mu,   B_all[_lo:_hi]) +
                                      np.einsum('nik,kl,njl->nij', B_all[_lo:_hi],  C_r_mu.T, _Ck))
            del _Ck
    else:
        C_extra_cross[:_nk] = (np.einsum('nik,kl,njl->nij', CvT_K, C_r_mu,   B_all[:_nk]) +
                               np.einsum('nik,kl,njl->nij', B_all[:_nk],  C_r_mu.T, CvT_K))
    v_cov      = v_cov_r + C_extra_cross + C_extra_mu

    # Gaia field modes (plan P4): each star's sensitivity to z, A_z = C_vT K_z, with the joint (r, mu, z) covariance of the
    # final pass: + A_z C_zz A_z^T + (A_r C_rz A_z^T + B C_muz A_z^T + transposes)
    _gz_terms = None
    if getattr(solver, 'n_gz', 0) and _gaia_final is not None and not _gaia_final['fix_r']:
        _Cf = _gaia_final['C']; _nz = solver.n_gz; _iz = slice(_Cf.shape[0] - _nz, _Cf.shape[0])
        assert _Cf.shape[0] == n_r + 2 + _nz, _Cf.shape
        _C_zz = _Cf[_iz, _iz]; _C_rz = _Cf[:n_r, _iz]; _C_mz = _Cf[n_r:n_r + 2, _iz]

        def _gz_terms(_CvT, _K_img, _B):
            _A_z = np.einsum('nij,njk->nik', _CvT, solver.gaia_Kz)
            _Ka = np.zeros((solver.n_stars, 5, n_r_tot))
            for _j2, _img2 in enumerate(solver.image_names):
                if _K_img.get(_img2) is None:
                    continue
                _d2 = solver._img_data[_img2]; _u2 = _d2['use_for_fit'] | _d2.get('use_for_astrom', _d2['use_for_fit'])
                if _u2.any():
                    np.add.at(_Ka[:, :, _j2 * nr:_j2 * nr + nr], _d2['sidx'][_u2], _K_img[_img2][_u2])
            _A_r = np.einsum('nij,njk->nik', _CvT, _Ka)
            _X = np.einsum('nik,kl,njl->nij', _A_r, _C_rz, _A_z)
            if _B is not None:
                _X = _X + np.einsum('nik,kl,njl->nij', _B, _C_mz, _A_z)
            return np.einsum('nik,kl,njl->nij', _A_z, _C_zz, _A_z) + _X + np.swapaxes(_X, 1, 2)
        v_cov = v_cov + _gz_terms(C_vT_final, K_img_final, B_all)
        print(f"  Gaia field modes: z = {np.round(_gaia_final['z'], 3).tolist()}  "
              f"sd = {np.round(np.sqrt(np.diag(_C_zz)), 3).tolist()} (included in mu_pop and per-star covariances)")
    v_cov_full = v_cov + C_vT_final   # full marginal covariance per star

    # ── Diffuse-prior stellar posteriors (no population prior for any star) ──────
    print("\n  Computing diffuse-prior (free) stellar posteriors...")
    _, _, _, C_vT_free_sol, v_mean_free_cond, _, K_img_free = _solve(
        np.array([], dtype=int),   # no members → no population prior
        mu_pop_current, r_current, fix_r_arg=True, update_z_arg=False,
    )
    v_mean_free_marg, v_cov_free_sol = solver.compute_analytic_posteriors(
        r_current, C_r, v_mean_free_cond, K_img_free, C_vT_free_sol)
    if _gz_terms is not None:           # Gaia field modes: the free posteriors' sensitivity to z (and its r cross terms)
        v_cov_free_sol = v_cov_free_sol + _gz_terms(C_vT_free_sol, K_img_free, None)

    # ── Save results (mirrors _save_results in run_alignment.py) ─────────────
    print("\n  Saving results...")

    from bp3m.pipeline.run_alignment import compute_chi2_per_star

    # 1. image_transformations.csv — same columns as v1 including sigmas
    _rows = []
    for j_idx, img in enumerate(image_names):
        cs    = j_idx * solver.N_R
        r_j   = r_current[cs:cs + solver.N_R]
        C_j   = C_r[cs:cs + solver.N_R, cs:cs + solver.N_R]
        d_img = solver._img_data.get(img, {}) or {}
        use_ast = d_img.get('use_for_astrom', d_img.get('use_for_fit', np.zeros(0, bool)))
        a, b, c, d = r_j[:4]
        _meta      = imgs.get(img, {})
        _ra0_orig  = _meta.get('ra0',  float('nan'))
        _dec0_orig = _meta.get('dec0', float('nan'))
        _ra0_final  = _meta.get('ra0_final',  _ra0_orig)
        _dec0_final = _meta.get('dec0_final', _dec0_orig)
        _rows.append(dict(
            image_name=img,
            n_stars_alignment=int(np.sum(d_img.get('use_for_fit', np.zeros(0, bool)))),
            fit_support=__import__('bp3m.star_flags', fromlist=['fit_support']).fit_support(int(np.sum(d_img.get('use_for_fit', np.zeros(0, bool))))),   # 12-23 (audit OR-1)
            n_stars_astrometry_only=int(np.sum(
                use_ast & ~d_img.get('use_for_fit', np.zeros(0, bool)))),
            a=a, b=b, c=c, d=d,
            delta_ra0_mas=(_ra0_final - _ra0_orig) * 3_600_000.0 if solver.N_R > 4 else 0.0,
            delta_dec0_mas=(_dec0_final - _dec0_orig) * 3_600_000.0 if solver.N_R > 5 else 0.0,
            ra0_final=_ra0_final,
            dec0_final=_dec0_final,
            pixel_scale_mas=(np.sqrt(a * d - b * c)
                             * imgs.get(img, {}).get('orig_pixel_scale', 50.0)),
            rotation_deg=np.degrees(np.arctan2(b - c, a + d)),
            on_skew=(a - d) / 2,
            off_skew=(b + c) / 2,
            sigma_a=np.sqrt(C_j[0, 0]),   sigma_b=np.sqrt(C_j[1, 1]),
            sigma_c=np.sqrt(C_j[2, 2]),   sigma_d=np.sqrt(C_j[3, 3]),
            sigma_dra0_mas=np.sqrt(C_j[4, 4]) if solver.N_R > 4 else 0.0,
            sigma_ddec0_mas=np.sqrt(C_j[5, 5]) if solver.N_R > 5 else 0.0,
            alpha=float(d_img.get('alpha_applied', 1.0)),
            **{f'r_{k}': float(r_j[k]) for k in range(6, solver.N_R)},
        ))
    pd.DataFrame(_rows).to_csv(output_pfr / 'image_transformations.csv', index=False)
    print(f"  Saved: image_transformations.csv  ({len(_rows)} images)")

    # 2. stellar_astrometry.csv — same columns as v1 plus is_member
    g = gaia_catalog.copy()
    g['n_hst_used']      = solver.gaia_n_hst_used

    n_align_per_star = np.zeros(solver.n_stars, dtype=int)
    for img in image_names:
        d_img = solver._img_data.get(img)
        if d_img is not None:
            np.add.at(n_align_per_star, d_img['sidx'][d_img['use_for_fit']], 1)
    g['n_hst_alignment'] = n_align_per_star

    chi2_hst, n_chi2 = compute_chi2_per_star(
        solver, r_current, v_mean, image_names, use_key='use_for_astrom')
    g['chi2_hst']     = chi2_hst
    g['n_det_chi2']   = n_chi2
    with np.errstate(invalid='ignore', divide='ignore'):
        g['chi2_hst_red'] = np.where(n_chi2 > 0, chi2_hst / (2 * n_chi2), np.nan)
    from bp3m.star_flags import hst_misfit as _hst_misfit, COLUMN as _MISFIT_COL
    g[_MISFIT_COL] = _hst_misfit(chi2_hst, n_chi2)       # 12-23 (audit SH-1): from THIS solve's residuals

    g['delta_racosdec_bp3m'] = v_mean_marg[:, 0]
    g['delta_dec_bp3m']      = v_mean_marg[:, 1]
    g['pmra_bp3m']           = v_mean_marg[:, 2]
    g['pmdec_bp3m']          = v_mean_marg[:, 3]
    g['parallax_bp3m']       = v_mean_marg[:, 4]

    g['sigma_delta_racosdec'] = np.sqrt(np.maximum(v_cov_full[:, 0, 0], 0.0))
    g['sigma_delta_dec']      = np.sqrt(np.maximum(v_cov_full[:, 1, 1], 0.0))
    g['sigma_pmra_bp3m']      = np.sqrt(np.maximum(v_cov_full[:, 2, 2], 0.0))
    g['sigma_pmdec_bp3m']     = np.sqrt(np.maximum(v_cov_full[:, 3, 3], 0.0))
    g['sigma_parallax_bp3m']  = np.sqrt(np.maximum(v_cov_full[:, 4, 4], 0.0))

    _sig = np.sqrt(np.maximum(np.diagonal(v_cov_full, axis1=1, axis2=2), 0.0))
    for col, i, j in [
        ('corr_dra_ddec', 0, 1), ('corr_dra_pmra', 0, 2),
        ('corr_dra_pmdec', 0, 3), ('corr_dra_plx', 0, 4),
        ('corr_ddec_pmra', 1, 2), ('corr_ddec_pmdec', 1, 3),
        ('corr_ddec_plx', 1, 4), ('corr_pmra_pmdec', 2, 3),
        ('corr_pmra_plx', 2, 4), ('corr_pmdec_plx', 3, 4),
    ]:
        denom = _sig[:, i] * _sig[:, j]
        g[col] = np.where(denom > 0, v_cov_full[:, i, j] / denom, np.nan)

    # Conditional (MAP alignment fixed) — v_mean is the conditional mean
    g['pmra_bp3m_cond']           = v_mean[:, 2]
    g['pmdec_bp3m_cond']          = v_mean[:, 3]
    g['parallax_bp3m_cond']       = v_mean[:, 4]
    g['sigma_pmra_bp3m_cond']     = np.sqrt(np.maximum(C_vT_final[:, 2, 2], 0.0))
    g['sigma_pmdec_bp3m_cond']    = np.sqrt(np.maximum(C_vT_final[:, 3, 3], 0.0))
    g['sigma_parallax_bp3m_cond'] = np.sqrt(np.maximum(C_vT_final[:, 4, 4], 0.0))

    g['pmra_bp3m_free_cond']     = v_mean_free_cond[:, 2]
    g['pmdec_bp3m_free_cond']    = v_mean_free_cond[:, 3]
    g['parallax_bp3m_free_cond'] = v_mean_free_cond[:, 4]
    g['pmra_bp3m_free']          = v_mean_free_marg[:, 2]
    g['pmdec_bp3m_free']         = v_mean_free_marg[:, 3]
    g['parallax_bp3m_free']      = v_mean_free_marg[:, 4]
    # full marginal covariance of the diffuse-prior posteriors (same construction
    # as v1's sigma_pm*_bp3m: C_extra from the alignment + C_vT)
    _vcf = v_cov_free_sol + C_vT_free_sol
    g['sigma_pmra_bp3m_free']    = np.sqrt(np.maximum(_vcf[:, 2, 2], 0.0))
    g['sigma_pmdec_bp3m_free']   = np.sqrt(np.maximum(_vcf[:, 3, 3], 0.0))
    g['corr_pmra_pmdec_free']    = _vcf[:, 2, 3] / np.sqrt(np.maximum(_vcf[:, 2, 2] * _vcf[:, 3, 3], 1e-30))
    _is_member_arr               = np.zeros(solver.n_stars, dtype=bool)
    if member_sidx is not None and len(member_sidx) > 0:
        _is_member_arr[member_sidx] = True
    g['is_member']               = _is_member_arr
    if _MPRIOR is not None:
        g['p_member_prior']      = _MPRIOR['p']
        g['p_member']            = _MPRIOR['p_post'] if _MPRIOR.get('p_post') is not None else np.full(solver.n_stars, np.nan)

    g.to_csv(output_pfr / 'stellar_astrometry.csv', index=False)
    print(f"  Saved: stellar_astrometry.csv  "
          f"({len(g)} stars, {solver.gaia_n_hst_used.sum()} HST detections)")

    # 3. Covariance arrays
    np.save(output_pfr / 'v_cov_marginalised.npy', v_cov)
    np.save(output_pfr / 'C_vT.npy',              C_vT_final)
    np.save(output_pfr / 'C_r.npy',               C_r)
    np.save(output_pfr / 'C_joint.npy',            C_shared_final)  # (n_r+2) × (n_r+2)
    print(f"  Saved: v_cov_marginalised.npy, C_vT.npy, C_r.npy, C_joint.npy")

    # 4. Detection flags
    _fit_data = {}; _astrom_data = {}; _idx_data = {}
    for img in image_names:
        d_img = solver._img_data.get(img)
        if d_img is None:
            continue
        _fit_data[img]    = d_img['use_for_fit']
        _astrom_data[img] = d_img.get('use_for_astrom', d_img['use_for_fit'])
        _idx_data[img]    = d_img['sidx']
    np.savez(output_pfr / 'use_for_fit.npz',    **_fit_data)
    np.savez(output_pfr / 'use_for_astrom.npz', **_astrom_data)
    np.savez(output_pfr / 'star_indices.npz',   **_idx_data)

    # 5. Per-detection GDC-frame residuals (same keys as v1 detections.npz)
    try:
        gdc_fin = solver.compute_gdc_residuals(r_current, v_mean, C_r=C_r, C_vT=C_vT_final)
        _det_data: dict = {}
        n_det_total = 0
        for img, rd in gdc_fin.items():
            _det_data[f'{img}_X_c']            = rd['X_c']
            _det_data[f'{img}_Y_c']            = rd['Y_c']
            _det_data[f'{img}_dx_gdc']         = rd['dx_gdc']
            _det_data[f'{img}_dy_gdc']         = rd['dy_gdc']
            _det_data[f'{img}_C_hst']          = rd['C_hst']
            _det_data[f'{img}_C_gdc_total']    = rd['C_gdc_total']
            _det_data[f'{img}_sidx']           = rd['sidx']
            _det_data[f'{img}_use_for_fit']    = rd['use_for_fit']
            _det_data[f'{img}_use_for_astrom'] = rd['use_for_astrom']
            n_det_total += len(rd['sidx'])
        np.savez_compressed(output_pfr / 'detections.npz', **_det_data)
        print(f"  Saved: detections.npz  ({len(gdc_fin)} images, {n_det_total} detections)")
    except Exception as _exc:
        print(f"  WARNING: detections.npz failed — {_exc}")

    # 6. mu_pop.json
    _C_mu = (C_shared_final[n_r:, n_r:] if _C_mu_total is None
             else _C_mu_total)           # (2, 2) μ_pop posterior covariance
    _sigma_mu_nocte_unc = None
    if _cte_C_mu is not None:
        # CTE v2 (newton): the CTE coefficients are part of the same linear-Gaussian model; the marginal mu_pop
        # covariance is the gamma-conditional one + S C_gamma S^T (S = d mu / d gamma measured by the production solve).
        _sigma_mu_nocte_unc = np.array(sigma_mu_joint, float).copy()
        _C_mu = _C_mu + _cte_C_mu
        sigma_mu_joint = np.sqrt(np.asarray(sigma_mu_joint, float) ** 2 + np.clip(np.diag(_cte_C_mu), 0, None))
        print(f"  CTE v2: sigma_mu_pop ({_sigma_mu_nocte_unc[0]:.4f}, {_sigma_mu_nocte_unc[1]:.4f}) -> "
              f"({sigma_mu_joint[0]:.4f}, {sigma_mu_joint[1]:.4f}) mas/yr with the CTE-coefficient uncertainty")
    _persp_summary = None
    if _PERSP is not None:
        # mu_r = v_los / (4.74 d) is fixed at its literature value; its uncertainty is a shared nuisance that moves every
        # member mean coherently.  Linear model -> exact marginal: C_mu += sigma_mu_r^2 J J^T, J = d mu_hat / d mu_r.
        if _persp_J is None:
            raise RuntimeError('--perspective: no d mu / d mu_r from the final solve')
        _J = np.asarray(_persp_J, float)
        _C_mur = _PERSP['sigma_mu_r'] ** 2 * np.outer(_J, _J)
        _sig_before = np.array(sigma_mu_joint, float).copy()
        _C_mu = _C_mu + _C_mur
        sigma_mu_joint = np.sqrt(_sig_before ** 2 + np.diag(_C_mur))
        _mean_f = _pm_mean(mu_pop_current, member_sidx)
        _dfield = _mean_f - np.asarray(mu_pop_current, float)[None, :]
        _persp_summary = dict(_PERSP['meta'], d_mu_d_mu_r=[float(v) for v in _J],
                              mu_r_term_masyr=[float(v) for v in _J * _PERSP['mu_r']],
                              sigma_mu_pop_from_mu_r=[float(v) for v in np.sqrt(np.diag(_C_mur))],
                              member_field_rms_uasyr=[float(v) for v in 1e3 * np.sqrt(np.mean(_dfield ** 2, axis=0))],
                              member_field_max_uasyr=float(1e3 * np.abs(_dfield).max()),
                              note='mu_pop = PM at (ra0, dec0); member i prior mean A_i mu_pop + mu_r b_i (exact rigid '
                                   'translation); sigma_mu_pop_* include sigma_mu_r^2 J J^T')
        print(f"  perspective: d mu/d mu_r = ({_J[0]:+.4f}, {_J[1]:+.4f}); mu_r term ({_J[0] * _PERSP['mu_r'] * 1e3:+.3f}, "
              f"{_J[1] * _PERSP['mu_r'] * 1e3:+.3f}) uas/yr; sigma from mu_r ({np.sqrt(_C_mur[0, 0]) * 1e3:.4f}, "
              f"{np.sqrt(_C_mur[1, 1]) * 1e3:.4f}) uas/yr; member field rms ({_persp_summary['member_field_rms_uasyr'][0]:.2f}, "
              f"{_persp_summary['member_field_rms_uasyr'][1]:.2f}) max {_persp_summary['member_field_max_uasyr']:.2f} uas/yr")
    _corr_mu = (float(_C_mu[0, 1] / (sigma_mu_joint[0] * sigma_mu_joint[1]))
                if (sigma_mu_joint[0] > 0 and sigma_mu_joint[1] > 0) else 0.0)

    # Gaia-alone pop PM posterior for the final member stars.
    # Uses solver.C_survey (already inflated and floored identically to bp3m fitting)
    # plus sigma_pm^2 on diagonal to marginalise over individual star true PMs.
    _g_pmra  = solver.v_survey[member_sidx, 2]   # pmra in solver frame
    _g_pmdec = solver.v_survey[member_sidx, 3]   # pmdec in solver frame
    # PM 2x2 block of solver.C_survey (indices 2,3 = pmra, pmdec)
    _g_C_pm  = solver.C_survey[member_sidx][:, 2:4, 2:4]   # (n, 2, 2)
    _g_ok    = np.isfinite(_g_pmra) & np.isfinite(_g_pmdec) & (
        np.isfinite(_g_C_pm[:, 0, 0]) & (_g_C_pm[:, 0, 0] > 0) &
        np.isfinite(_g_C_pm[:, 1, 1]) & (_g_C_pm[:, 1, 1] > 0))
    if _g_ok.sum() >= 2:
        _Lambda_g = np.zeros((2, 2))
        _h_g      = np.zeros(2)
        _gA = _pm_A(member_sidx); _gc = _pm_mean(np.zeros(2), member_sidx)    # identity / zero w/o --perspective
        for _k in np.where(_g_ok)[0]:
            # Total per-star covariance = bp3m Gaia cov + intrinsic dispersion
            # (marginalises over individual star true PMs ~ N(mu_pop, sigma_pm^2 I))
            _C_k     = _g_C_pm[_k].copy()
            _C_k[0, 0] += sigma_pm ** 2
            _C_k[1, 1] += sigma_pm ** 2
            _Ci  = np.linalg.inv(_C_k)
            if _PERSP is None:
                _Lambda_g += _Ci
                _h_g      += _Ci @ np.array([_g_pmra[_k], _g_pmdec[_k]])
            else:            # same perspective model as the BP3M fit: pm_k ~ N(A_k mu + c_k, C_k)
                _Lambda_g += _gA[_k].T @ _Ci @ _gA[_k]
                _h_g      += _gA[_k].T @ _Ci @ (np.array([_g_pmra[_k], _g_pmdec[_k]]) - _gc[_k])
        _C_mu_g    = np.linalg.inv(_Lambda_g)
        _mu_g      = _C_mu_g @ _h_g
        _sig_g     = np.sqrt(np.diag(_C_mu_g))
        _corr_mu_g = (float(_C_mu_g[0, 1] / (_sig_g[0] * _sig_g[1]))
                      if (_sig_g[0] > 0 and _sig_g[1] > 0) else 0.0)
    else:
        _mu_g = np.array([np.nan, np.nan])
        _sig_g = np.array([np.nan, np.nan])
        _corr_mu_g = np.nan

    mu_result = {
        'mu_pop_ra_masyr':       float(mu_pop_current[0]),
        'mu_pop_dec_masyr':      float(mu_pop_current[1]),
        'sigma_mu_pop_ra':       float(sigma_mu_joint[0]),
        'sigma_mu_pop_dec':      float(sigma_mu_joint[1]),
        # frozen-r mode: conditional/frame decomposition of sigma_mu
        # (sigma_mu_pop_* above = frame-marginalised cut posterior)
        'sigma_mu_cond_ra':      (float(np.sqrt(_C_mu_cond[0, 0]))
                                  if _C_mu_total is not None else None),
        'sigma_mu_cond_dec':     (float(np.sqrt(_C_mu_cond[1, 1]))
                                  if _C_mu_total is not None else None),
        'sigma_mu_frame_ra':     (float(np.sqrt(max(_C_frame[0, 0], 0)))
                                  if _C_mu_total is not None else None),
        'sigma_mu_frame_dec':    (float(np.sqrt(max(_C_frame[1, 1], 0)))
                                  if _C_mu_total is not None else None),
        'corr_mu_pop_ra_dec':    _corr_mu,
        'mu_gaia_ra_masyr':      float(_mu_g[0]),
        'mu_gaia_dec_masyr':     float(_mu_g[1]),
        'sigma_mu_gaia_ra':      float(_sig_g[0]),
        'sigma_mu_gaia_dec':     float(_sig_g[1]),
        'corr_mu_gaia_ra_dec':   _corr_mu_g,
        'n_members':             int(len(member_sidx)),
        'member_list_sha256':    member_list_sha256(solver.star_id_to_idx, member_sidx),
        'member_astrom_only':    str(member_astrom_only),          # 12-23 (audit POP-01, T5)
        'n_member_det_dropped':  int(_unify_tot[0]), 'n_member_det_promoted': int(_unify_tot[1]),
        'n_members_gaia_finite': int(_g_ok.sum()),
        'sigma_pm_masyr':        float(sigma_pm),
        'plx_pop_mas':           float(plx_pop),
        'sigma_plx_tot_mas':     float(sigma_plx_tot),
        'fit_plx_offset':        bool(fit_plx_offset),
        'plx_offset_mas':        float(_plx['off']),
        'sigma_plx_offset_mas':  float(_plx['sig']),
        'plx_offset_n_members':  int(_plx['n']),
        'plx_pop_eff_mas':       float(_plx['eff']),
        'plx_offset_prior_sigma_mas': float(plx_offset_prior_sigma),
        'mu_pop_prior_ra':       float(mu_pop_prior[0]),
        'mu_pop_prior_dec':      float(mu_pop_prior[1]),
        'mu_pop_prior_sigma':    float(mu_pop_prior_sigma),
    }
    if _persp_summary is not None:                     # absent = constant member mean (legacy output unchanged)
        mu_result['perspective'] = _persp_summary
    if _cte_summary is not None:
        mu_result['cte_v2'] = dict(_cte_summary, sigma_mu_pop_gamma_conditional=(
            None if _sigma_mu_nocte_unc is None else [float(v) for v in _sigma_mu_nocte_unc]),
            note='sigma_mu_pop_* include the CTE-coefficient uncertainty (S C_gamma S^T); details in cte_v2.json')
    if getattr(solver, 'n_gz', 0) and _gaia_final is not None:
        _Cz_f = _gaia_final['C'][-solver.n_gz:, -solver.n_gz:]; _zf_f = np.asarray(solver.gaia_z, float)
        if getattr(solver, 'gaia_z_basis', None) is not None:      # 12-22: reduced basis -> all K modes of the file
            from bp3m.gaia_model import expand_modes as _mr_exp
            _zf_f, _Cz_f, _ = _mr_exp(solver.gaia_z_basis, _zf_f, _Cz_f)
        mu_result['gaia_field_modes'] = {
            'K': int(len(_zf_f)), 'K_fit': int(solver.n_gz), 'z_mean': [float(v) for v in _zf_f],
            'z_sd': [float(v) for v in np.sqrt(np.clip(np.diag(_Cz_f), 0, None))],
            'modes_file': solver.gaia_modes.path, 'modes_md5': solver.gaia_modes.md5, 'modes_meta': solver.gaia_modes.meta,
            'note': 'sigma_mu_pop and the per-star covariances are marginalised over z; prior N(0, I)'}
    if _RCUT is not None:                              # src_1116_rcut (absent = switch off)
        mu_result['member_radius_trim'] = dict(_RCUT['meta'], n_members_outside=int((~_RCUT['ok'][np.asarray(member_sidx, int)]).sum()))
    if _go_info is not None:                           # src_1116_gonly (absent = switch off, legacy output unchanged)
        mu_result['gaia_only_stars'] = dict(_go_info, n_members_gaia_only=int(_GONLY[np.asarray(member_sidx, int)].sum())
                                            if len(member_sidx) else 0, from_alignment=_go_rec is not None)
    if _MPRIOR is not None:
        mu_result['member_prior'] = {k: _MPRIOR[k] for k in ('csv', 'col', 'n_prior', 'missing', 'clip', 'bg_floor', 'bg', 'n_decided', 'n_kept_prior') if k in _MPRIOR}
    if _JPRIOR is not None:
        # 11-07: prior-vs-data consistency.  With the joint prior the posterior mu marginal is N(mu_post, C_post); removing the prior's
        # marginal N(m_mu, C_mu) gives the data-only estimate (C_data^-1 = C_post^-1 - C_mu^-1, valid when C_post < C_mu) and the
        # Mahalanobis distance of the data from the prior, chi2(2) ~ 2 when the HST frame and the Gaia-only field agree.  Sculptor 11-07:
        # the two were ~5 sigma apart while the combined error was 0.008 mas/yr -- the combined error is meaningless then.
        _mz = np.load(solver.gaia_modes.path, allow_pickle=True); _Cmu = np.asarray(_mz['popfit_mu_cov'], float); _mmu = np.asarray(_mz['popfit_mu_mean'], float)
        _Cpost = np.array([[float(mu_result['sigma_mu_pop_ra']) ** 2, 0.0], [0.0, float(mu_result['sigma_mu_pop_dec']) ** 2]])
        _mupost = np.array([float(mu_result['mu_pop_ra_masyr']), float(mu_result['mu_pop_dec_masyr'])])
        _pull = _mupost - _mmu; _chi2_pull = float(_pull @ np.linalg.inv(_Cmu) @ _pull)      # posterior vs the prior, in prior sigmas (always defined)
        _cons = {'m_mu': [float(v) for v in _mmu], 'sd_mu_prior': [float(v) for v in np.sqrt(np.diag(_Cmu))], 'posterior_minus_prior': [float(v) for v in _pull],
                 'chi2_posterior_vs_prior_2dof': _chi2_pull}
        print(f"  prior pull: posterior - prior = ({_pull[0]:+.4f}, {_pull[1]:+.4f}) mas/yr = chi2(2) {_chi2_pull:.1f} in prior sigmas"
              + ('  ** the data moved mu far outside the Gaia-only prior: HST frame tie vs Gaia-only field inconsistent **' if _chi2_pull > 9.21 else ''))
        try:
            _Pd = np.linalg.inv(_Cpost) - np.linalg.inv(_Cmu)
            if np.all(np.linalg.eigvalsh(_Pd) > 0):
                _Cd = np.linalg.inv(_Pd); _mud = _Cd @ (np.linalg.inv(_Cpost) @ _mupost - np.linalg.inv(_Cmu) @ _mmu)
                _d = _mud - _mmu; _chi2 = float(_d @ np.linalg.inv(_Cd + _Cmu) @ _d)
                _cons.update(mu_data=[float(v) for v in _mud], sd_mu_data=[float(v) for v in np.sqrt(np.diag(_Cd))], delta_data_minus_prior=[float(v) for v in _d],
                             chi2_2dof=_chi2, note='data-only mu = posterior with the prior marginal removed; chi2 of (data - prior) with both covariances')
                print(f"  prior-vs-data consistency: data-only mu ({_mud[0]:+.4f} ± {np.sqrt(_Cd[0, 0]):.4f}, {_mud[1]:+.4f} ± {np.sqrt(_Cd[1, 1]):.4f}) vs prior "
                      f"({_mmu[0]:+.4f} ± {np.sqrt(_Cmu[0, 0]):.4f}, {_mmu[1]:+.4f} ± {np.sqrt(_Cmu[1, 1]):.4f}): chi2(2) = {_chi2:.1f}"
                      + ('  ** INCONSISTENT (> 9.2, p < 0.01): the combined error is not credible **' if _chi2 > 9.21 else ''))
            else:
                _cons['note'] = 'posterior not tighter than the prior in every direction: data-only estimate undefined'
        except np.linalg.LinAlgError as _e:
            _cons['note'] = f'consistency check failed: {_e}'
        mu_result['mu_pop_prior_joint'] = {'m_mu': [float(v) for v in _JPRIOR['m_mu']], 'modes_file': solver.gaia_modes.path, 'consistency': _cons,
                                           'note': 'joint (mu, z) prior from the masked Gaia-only export (handoff M4.3); P_mm replaced the LVD prior'}
    # 12-24 (audit POP-05): always written
    _na1 = no_align_images(solver, image_names)
    _ic = getattr(solver, '_pop_astrom_imgcov', None) or {'mode': _pop_astrom_imgcov_mode(), 'images': {}}
    mu_result['astrom_only_image_cov'] = {
        'mode': _ic['mode'], 'n_images_no_align': len(_na1), 'n_astrom_only_det_in_no_align_images': int(sum(t[1] for t in _na1)),
        'images_no_align': [{'image': t[0], 'n_astrom_only': t[1], 'prior_sigma_offset_mas': [t[2], t[3]]} for t in _na1],
        'n_images_reweighted': len(_ic['images']),
        'n_det_weight_below_half': int(sum(v[0] for v in _ic['images'].values() if not v[2] > 0.5)),
        'reweighted': {k: {'n_astrom_only': v[0], 'n_align': v[1], 'weight_kept': v[2]} for k, v in _ic['images'].items()},
        'note': 'audit POP-05; mode off = astrometry-only detections enter the star equations with the image taken as known; '
                'the last solve of the run is recorded'}
    if _na1:
        print(f"  POP-05: {len(_na1)} image(s) without alignment detections at the end of the fit (mode {_ic['mode']})")
    with open(output_pfr / 'mu_pop.json', 'w') as _f:
        json.dump(mu_result, _f, indent=2)

    # 7. run_config.json (+ qso_anchors_used.csv, handoff C5)
    from bp3m.gaia_model import write_anchors_used as _gm_anchors_used
    _gm_anchors_used(output_pfr, _qso_used_ids, 'pop-fit' + ('-v2' if data_source == 'master_v2' else ''), _qso_used_paths)
    from bp3m.solver import _SIGMA_ROT_DEG, _SIGMA_SCALE, _SIGMA_SKEW, _SIGMA_POINTING
    with open(output_pfr / 'run_config.json', 'w') as _f:
        json.dump({
            # 12-27 (audit review 238 item 3): v1 images that were not loaded in this run (a printed line is lost)
            'exclude_images': sorted(_EXCLUDE_IMAGES) if _EXCLUDE_IMAGES else None,
            'v1_images_not_loaded': list(locals().get('_v1_gone') or []), 'n_v1_images_not_loaded': len(locals().get('_v1_gone') or []),
            'poly_order': poly_order, 'n_r_per_image': solver.N_R,
            'n_images': len(image_names),
            'n_stars': solver.n_stars, 'image_names': image_names,
            'sigma_pm': sigma_pm, 'plx_pop': plx_pop,
            'sigma_plx_tot': sigma_plx_tot,
            'mu_pop_prior_sigma': mu_pop_prior_sigma,
            'n_iter_mu': n_iter_mu, 'n_iter_joint': n_iter_joint,
            'hst_members_fit': bool(hst_members_fit), 'hst_all_fit': bool(hst_all_fit),
            'member_astrom_only': str(member_astrom_only),
            'poly_prior_px': poly_prior_px, 'restrict_filters': restrict_filters, 'restrict_instdet': restrict_instdet, 'restrict_images': restrict_images,
            'pos_err_floor_override': pos_err_floor,   # None = mirrored the v1 run's floor
            'pos_err_floor': _floor,
            **__import__('bp3m.gaia_model', fromlist=['provenance']).provenance(),
            'pos_corr_model': (str(pos_corr_model) if pos_corr_model else None),
            'pos_corr_table': (str(pos_corr_table) if pos_corr_table else None),
            **__import__('bp3m.hst_prior', fromlist=['current_settings']).current_settings(),   # 11-28 (inherited)
            'hst_noise_readout': __import__('bp3m.hst_noise', fromlist=['readout_record']).readout_record(),     # 11-29 (starHF3)
            'member_sigma_clip': member_sigma_clip,
            **({} if _PERSP is None else {'perspective': _PERSP['meta']}),
            # 11-28 (audit F12 / F13): provenance of the pop fit's own inputs and switches
            'source_alignment_dir': str(bp3m_dir),
            'source_alignment_run_config_sha256': _prov.sha256(_cfg_path),
            'data_source': data_source,
            'member_seed_csv': (str(member_seed_csv) if member_seed_csv is not None else None),
            'member_seed_md5': (__import__('hashlib').md5(Path(member_seed_csv).read_bytes()).hexdigest()
                                if member_seed_csv is not None and Path(member_seed_csv).exists() else None),
            'membership_options': {
                'use_member_seed': bool(use_member_seed), 'freeze_member_seed': bool(freeze_member_seed),
                'seed_preclip': seed_preclip, 'seed_preclip_max_sigma': seed_preclip_max_sigma,
                'photometric_veto': (str(photometric_veto) if photometric_veto else None),
                'z_threshold': z_threshold, 'member_sigma_clip': member_sigma_clip, 'pm_sys_floor': pm_sys_floor,
                'max_sigma_free_pm': max_sigma_free_pm, 'fit_members_only': bool(fit_members_only),
                'members_hst_only': bool(members_hst_only), 'members_5p_only': bool(members_5p_only),
                'member_prior_csv': member_prior_csv, 'member_prior_col': member_prior_col,
                'member_prior_id_col': member_prior_id_col, 'member_prior_clip': member_prior_clip,
                'member_prior_missing': member_prior_missing, 'member_prior_bg_floor': member_prior_bg_floor,
                'keep_untrusted_members': bool(keep_untrusted_members), 'member_bp_rp_min': member_bp_rp_min,
                'member_bp_rp_max': member_bp_rp_max, 'mu_pop_prior_from_modes': bool(mu_pop_prior_from_modes),
                'freeze_mu_pop_init': bool(freeze_mu_pop_init)},
            'lvd_key': lvd_key, 'lvd_dir': lvd_dir, 'lvd_params': lvd_params,
            'mu_pop_init': (list(map(float, mu_pop_init)) if mu_pop_init is not None else None),
            'mu_pop_init_source': mu_pop_init_source,
            'n_iter_alpha': n_iter_alpha, 'n_iter_phase4': n_iter_phase4, 'phase4_mode': phase4_mode,
            'fit_plx_offset': bool(fit_plx_offset),
            'cte': {'fit_cte': bool(fit_cte), 'fit_cte_v2': bool(fit_cte_v2), 'cte_v2_n_iter': cte_v2_n_iter,
                    'cte_v2_time_order': cte_v2_time_order, 'cte_v2_group': cte_v2_group,
                    'cte_v2_sigma_gamma': cte_v2_sigma_gamma, 'cte_v2_method': cte_v2_method,
                    'cte_v2_sigma_filter': cte_v2_sigma_filter, 'cte_mag_poly_order': cte_mag_poly_order,
                    'cte_spatial_order': cte_spatial_order, 'cte_time_poly_order': cte_time_poly_order,
                    'cte_n_iter': cte_n_iter},
            'exclude_2p_from_alignment': v1_exclude_2p, 'inflate_hst_errors': v1_inflate,
            'bp3m_env': _prov.env_record(),
            'code': _prov.code_record(),
            'mu_pop_ra': float(mu_pop_current[0]),
            'mu_pop_dec': float(mu_pop_current[1]),
            'n_members': int(len(member_sidx)),
            'split_ccd': v1_split_ccd,
            'fit_chip_offset': v1_fit_chip_offset,
            'prior_hyperparams': {
                'sigma_rot_deg':           solver._prior_sigma_rot_deg,
                'sigma_scale':             solver._prior_sigma_scale,
                'sigma_skew':              solver._prior_sigma_skew,
                'sigma_pointing_mas':      solver._prior_sigma_pointing,
                'use_pair_prior':          solver._use_pair_prior,
                'sigma_pair_rot_deg':      solver._prior_sigma_pair_rot_deg,
                'sigma_pair_scale':        solver._prior_sigma_pair_scale,
                'sigma_pair_skew':         solver._prior_sigma_pair_skew,
                'sigma_pair_pointing_mas': solver._prior_sigma_pair_pointing,
                'sigma_chip_px':           getattr(solver, '_prior_sigma_chip_px', None),
            },
            # 11-27: the CLI-level widths (None = per-image value from the image meta, i.e. instrument_config / --hst_prior_model);
            # later stages (v2, pop fit) inherit THESE, so per-detector widths are not replaced by the global defaults above
            'prior_hyperparams_cli': {
                'sigma_rot_deg':           solver._sigma_rot_deg_cli,
                'sigma_scale':             solver._sigma_scale_cli,
                'sigma_skew':              solver._sigma_skew_cli,
                'sigma_pointing_mas':      solver._sigma_pointing_cli,
                'use_pair_prior':          solver._use_pair_prior,
                'sigma_pair_rot_deg':      solver._sigma_pair_rot_deg_cli,
                'sigma_pair_scale':        solver._sigma_pair_scale_cli,
                'sigma_pair_skew':         solver._sigma_pair_skew_cli,
                'sigma_pair_pointing_mas': solver._sigma_pair_pointing_cli,
                'sigma_chip_px':           getattr(solver, '_sigma_chip_px_cli', None),
            },
            'image_priors': {
                img: {
                    'r_prior':       solver._img_data[img]['r_prior'].tolist(),
                    'C_r_prior_inv': solver._img_data[img]['C_r_prior_inv'].tolist(),
                }
                for img in image_names
                if img in solver._img_data
            },
        }, _f, indent=2)
    print(f"  Saved: mu_pop.json, run_config.json")
    try:
        _posthoc_sigma_int(bp3m_dir, output_pfr, mu_result)
    except Exception as _e:
        print(f"  WARNING: sigma_int post-hoc failed: {_e}")

    # 8. Star influence
    try:
        influence_df = solver.compute_star_influence(r_current, C_r, v_mean)
        influence_df.to_csv(output_pfr / 'star_influence.csv', index=False)
        print(f"  Saved: star_influence.csv  ({len(influence_df)} star-image pairs)")
    except Exception as _exc:
        print(f"  WARNING: star_influence.csv failed — {_exc}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    if not no_plots:
        try:
            _mem_mask = np.zeros(solver.n_stars, bool)
            _mem_mask[np.asarray(member_sidx, int)] = True
            _seed_mask = None
            if _seed_initial_sidx is not None:
                _seed_mask = np.zeros(solver.n_stars, bool)
                _seed_mask[_seed_initial_sidx] = True
            _panels_png = _plot_member_selection_panels(
                gaia_catalog, _mem_mask,
                v_mean_free_marg[:, 2:4], v_mean_free_marg[:, 4],
                field_dir=data_root / field_name,
                out_path=output_pfr / 'plots' / 'member_selection_panels.png',
                seed_mask=_seed_mask, mu_pop=mu_pop_current,
            )
            print(f"  Saved: {_panels_png}")
        except Exception as _exc:
            print(f"  WARNING: member_selection_panels.png failed — {_exc}")

        if z_weights_final is not None and _p3_active is not None:
            try:
                print("\n  Plotting soft-weight diagnostic...")
                _plot_soft_weights_pop(
                    z_weights_final, _p3_active,
                    solver, image_names,
                    plot_dir=output_pfr / 'plots',
                    student_t_nu=student_t_nu,
                    z_threshold=z_threshold,
                )
            except Exception as _exc:
                print(f"  WARNING: soft_weights_diagnostic plot failed — {_exc}")

        try:
            from bp3m.pipeline.plot_results import make_plots
            print("\n  Generating diagnostic plots...")
            # Temporarily restore Phase 3 use_for_fit flags so that
            # chi2_hst_distributions uses the tightly-curated Phase 3 sample
            # rather than all re-opened detections (which include borderline
            # ones up to the threshold and inflate the chi2 distribution).
            if _p3_active is not None:
                for _img in image_names:
                    _d = solver._img_data.get(_img)
                    if _d is not None and _img in _p3_active:
                        _d['use_for_fit']    = _p3_active[_img].copy()
                        _d['use_for_astrom'] = _p3_active[_img].copy()
            make_plots(solver, imgs, gaia_catalog,
                       r_current, v_mean, v_mean_marg, v_cov, C_vT_final, C_r,
                       output_dir=output_pfr,
                       plot_residuals=False,
                       member_sidx=member_sidx,
                       mu_pop=mu_pop_current,
                       v_mean_free=v_mean_free_marg,
                       v_cov_free=v_cov_free_sol,
                       C_vT_free=C_vT_free_sol)
        except Exception as _exc:
            print(f"  WARNING: make_plots failed — {_exc}")

        try:
            _plot_dir = output_pfr / 'plots'
            _plot_dir.mkdir(parents=True, exist_ok=True)
            _plot_pm_vs_properties(
                _plot_dir, solver, image_names, gaia_catalog,
                v_mean_free_marg, C_vT_free_sol,
                member_sidx, mu_pop_current, sigma_pm, field_name,
                qso_sidx=_qso_sidx,
            )
        except Exception as _exc:
            print(f"  WARNING: _plot_pm_vs_properties failed — {_exc}")

        # QSO-only VPD + CMD diagnostic plot
        if _qso_sidx is not None and len(_qso_sidx) > 0:
            try:
                _plot_qso_diagnostics(
                    _plot_dir, solver, gaia_catalog,
                    v_mean_free_marg, C_vT_free_sol,
                    member_sidx, _qso_sidx, _qso_pmra_mas, _qso_pmdec_mas,
                    mu_pop_current, field_name,
                )
            except Exception as _exc:
                print(f"  WARNING: _plot_qso_diagnostics failed — {_exc}")

        # ── Residual maps — last; off by default (one figure per image is
        # the slowest step of the run; enable with --plot_residuals) ───────────
        if plot_residuals:
            _plot_dir = output_pfr / 'plots' / 'residuals'
            print(f"\n  Plotting before/after residual maps ({len(image_names)} images)...")
            try:
                _plot_pop_residual_maps(
                    _plot_dir, image_names, solver,
                    r_before=r_bp3m,   v_before=v_bp3m,
                    r_after=r_current, v_after=v_mean,
                    C_vT_after=C_vT_final,
                    prefix='final',
                )
            except Exception as _exc:
                print(f"  WARNING: residual maps failed — {_exc}")
        else:
            print("\n  Residual maps skipped (pass --plot_residuals to generate them).")
        solver._update_geometry(r_current, v_mean)

    # ── Optional CTE phase ────────────────────────────────────────────────────
    if fit_cte:
        print("  WARNING: --fit_cte is the July CTE phase (members-only alignment, anchors dropped, no-op on unsplit "
              "images; review 2026-10-06) -- use --fit_cte_v2")
        from .run_alignment_cte import run_cte_phase_after_popfit
        cte_params, r_cte, mu_pop_cte, _ = run_cte_phase_after_popfit(
            solver=solver,
            image_names=image_names,
            stars_per_image=filtered_spi,
            gaia_catalog=gaia_catalog,
            r_hat=r_current,
            mu_pop_hat=mu_pop_current,
            member_sidx=member_sidx,
            sigma_pm=sigma_pm,
            plx_pop=_plx['eff'],                       # shared parallax offset (10-20): the CTE phase starts from the fitted centre
            plx_state=(_plx if fit_plx_offset else None),   # ... and keeps re-estimating it in its joint loop
            sigma_plx_tot=sigma_plx_tot,
            mu_pop_prior=mu_pop_prior,
            C_pop_prior_inv=C_pop_prior_inv,
            mag_poly_order=cte_mag_poly_order,
            spatial_order=cte_spatial_order,
            time_poly_order=cte_time_poly_order,
            n_iter_cte=cte_n_iter,
            output_dir=output_pfr,
        )
        import numpy as _np
        _cte_out = {}
        for chip in ('hi', 'lo'):
            p = cte_params.get(chip)
            if p is not None:
                _cte_out[f'{chip}_gamma_x'] = p.gamma_x
                _cte_out[f'{chip}_gamma_y'] = p.gamma_y
        _cte_path = output_pfr / 'cte_params.npz'
        _np.savez(_cte_path, **_cte_out)
        print(f"  Saved CTE params: {_cte_path}")
        # 11-28 (audit F16): the legacy CTE phase re-solves mu_pop but its value was never written (mu_pop.json kept the
        # pre-CTE value): record it beside, and in, mu_pop.json so no reader takes the pre-CTE number for the CTE result
        _mpc = _np.asarray(mu_pop_cte, float).ravel()
        if _mpc.size < 2 or not _np.all(_np.isfinite(_mpc[:2])):
            raise SystemExit(f"--fit_cte: the legacy CTE phase returned no finite mu_pop ({mu_pop_cte!r})")
        _cte_mu = {'mu_pop_ra_masyr': float(_mpc[0]), 'mu_pop_dec_masyr': float(_mpc[1]),
                   'note': 'mu_pop after the legacy --fit_cte phase (run_cte_phase_after_popfit); mu_pop.json main keys are '
                           'the pre-CTE solution'}
        with open(output_pfr / 'mu_pop_cte.json', 'w') as _f:
            json.dump(_cte_mu, _f, indent=2)
        _mj = json.loads((output_pfr / 'mu_pop.json').read_text())
        _mj['legacy_fit_cte'] = _cte_mu
        with open(output_pfr / 'mu_pop.json', 'w') as _f:
            json.dump(_mj, _f, indent=2)
        print(f"  Saved: mu_pop_cte.json (legacy --fit_cte mu_pop = ({_mpc[0]:+.4f}, {_mpc[1]:+.4f}) mas/yr)")

    elapsed = time.time() - t_start
    print(f"\n  Done in {elapsed:.1f}s")
    from bp3m.command_record import write_command_record
    write_command_record(output_pfr, 'bp3m-pop-fit')
    print(f"  Results: {output_pfr}")
    return output_pfr


# ── CLI entry point ───────────────────────────────────────────────────────────

def _lookup_lvd(lvd_dir: Path, key: str) -> dict:
    """Look up an LVD entry by key and return derived pop-fit parameters.

    Searches dwarf_all.csv then gc_harris.csv.  Returns a dict with any
    subset of:
      plx_pop          — cluster parallax (mas), from distance_modulus
      sigma_plx_tot    — parallax prior width (mas), from distance uncertainty
      mu_pop_init      — (pmra, pmdec) tuple (mas/yr), from pmra/pmdec columns
      mu_pop_prior_sigma — prior width on μ_pop (mas/yr), 3× max(PM errors)
      sigma_pm         — internal PM dispersion (mas/yr), vlos_sigma/(4.7405 d_kpc)
      d_kpc            — distance (kpc), for informational printing
    """
    import numpy as np
    import pandas as pd

    lvd_dir = Path(lvd_dir)
    # dwarf_all + Harris GCs first; then the dwarf-hosted / ambiguous GC tables (e.g. lmc_gc-ngc_1916) and the
    # combined table as a last resort (2026-10-01).
    for csv_name in ('dwarf_all.csv', 'gc_harris.csv', 'gc_dwarf_hosted.csv', 'gc_ambiguous.csv', 'comb_all.csv'):
        csv = lvd_dir / csv_name
        if not csv.exists():
            continue
        df = pd.read_csv(csv, low_memory=False)
        if 'key' not in df.columns:
            continue
        rows = df[df['key'] == key]
        if len(rows) == 0:
            continue

        row = rows.iloc[0]
        params: dict = {}

        mu = float(row.get('distance_modulus', np.nan))
        if np.isfinite(mu):
            d_kpc = 10 ** (mu / 5 + 1) / 1000
            params['plx_pop'] = 1.0 / d_kpc   # mas
            params['d_kpc']   = d_kpc

            mu_ep = float(row.get('distance_modulus_ep', np.nan))
            mu_em = float(row.get('distance_modulus_em', np.nan))
            errs  = [v for v in (mu_ep, mu_em) if np.isfinite(v)]
            if errs:
                err    = float(np.mean(errs))
                d_hi   = 10 ** ((mu + err) / 5 + 1) / 1000
                d_lo   = 10 ** ((mu - err) / 5 + 1) / 1000
                sigma_d = (d_hi - d_lo) / 2.0
                params['sigma_plx_tot'] = sigma_d / d_kpc ** 2   # mas
                params['sigma_d_kpc'] = float(sigma_d)

            # Internal PM dispersion from the line-of-sight velocity dispersion,
            # assuming isotropy: sigma_pm [mas/yr] = sigma_vlos [km/s] / (4.7405 d [kpc])
            vlos_sig = float(row.get('vlos_sigma', np.nan))
            if np.isfinite(vlos_sig) and vlos_sig > 0:
                params['sigma_pm'] = vlos_sig / (4.740470463533348 * d_kpc)

        pmra  = float(row.get('pmra',  np.nan))
        pmdec = float(row.get('pmdec', np.nan))
        if np.isfinite(pmra) and np.isfinite(pmdec):
            params['mu_pop_init'] = (pmra, pmdec)

            pm_errs = [float(row.get(c, np.nan))
                       for c in ('pmra_ep', 'pmra_em', 'pmdec_ep', 'pmdec_em')]
            pm_errs = [v for v in pm_errs if np.isfinite(v) and v > 0]
            if pm_errs:
                params['mu_pop_prior_sigma'] = 3.0 * float(max(pm_errs))

        # --perspective inputs: centre and systemic line-of-sight velocity (error = mean of the LVD em / ep)
        for _c, _k in (('ra', 'ra0'), ('dec', 'dec0')):
            _x = float(row.get(_c, np.nan))
            if np.isfinite(_x):
                params[_k] = _x
        _vl = float(row.get('vlos_systemic', np.nan))
        if np.isfinite(_vl):
            params['vlos'] = _vl
            _ve = [float(row.get(c, np.nan)) for c in ('vlos_systemic_em', 'vlos_systemic_ep')]
            _ve = [v for v in _ve if np.isfinite(v) and v >= 0]
            if _ve:
                params['sigma_vlos'] = float(np.mean(_ve))
        return params

    raise ValueError(f"LVD key {key!r} not found in {lvd_dir} "
                     f"(searched dwarf_all, gc_harris, gc_dwarf_hosted, gc_ambiguous, comb_all)")


# 11-28 (audit F10): options read only by the master_v2 data path (load_master_v2 / the master catalogue); on the v1 branch
# they did nothing, silently.  Given with the v1 data source -> hard error.
V2_ONLY_OPTIONS = ('hst_max_pm_unc', 'hst_min_detect', 'hst_max_per_image', 'det_chi2_threshold_v2', 'hst_members_fit',
                   'hst_all_fit', 'members_hst_only', 'galaxy_anchors', 'galaxy_split_bands', 'position_overrides')


def check_exclude_images_data_path(telescopes, exclude_images):
    """--exclude_images is applied where the HST images are loaded; a v1 run made without HST has another loader, which would
    not see it: hard error, never a silent no-op (12-29)."""
    if exclude_images and telescopes is not None and 'hst' not in telescopes:
        raise SystemExit(f"bp3m-pop-fit: --exclude_images is not supported for a v1 run without HST (telescopes {telescopes}): "
                         f"the {len(exclude_images)} exposure(s) would stay in the fit")


def check_v1_branch_noops(parser, args):
    if getattr(args, 'use_master_v2', False):
        return
    given = [o for o in V2_ONLY_OPTIONS if hasattr(args, o) and getattr(args, o) != parser.get_default(o)]
    if given:
        raise SystemExit(f"bp3m-pop-fit: --{' / --'.join(given)} act on the master_v2 data path only (--use_master_v2); "
                         f"with the v1 data source they would do nothing")


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(
        prog='bp3m-pop-fit',
        description='Population PM fitting post-processor (run after bp3m).',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--bp3m_results_name', type=str, default=None,
                        help='Read bp3m outputs from this results dir name '
                             '(e.g. BP3M_results_ab_pgdc_f01_acs); pop-fit '
                             'outputs go to BP3M_pop_fit_results_<suffix>.')
    parser.add_argument('--name', required=True,
                        help='Target name (must match the field directory from bp3m)')
    parser.add_argument('--output_dir', type=str, default='.',
                        help='Root output directory (same as passed to bp3m)')
    parser.add_argument('--sigma_pm', type=float, default=None,
                        help='Cluster PM dispersion (mas/yr). Derived from --lvd_key '
                             'vlos_sigma and distance if both exist; otherwise defaults '
                             'to 0.0075 (Leo I).')
    parser.add_argument('--plx_pop', type=float, default=None,
                        help='Cluster parallax (mas). Derived from --lvd_key distance if '
                             'not given; otherwise defaults to 0.003873 (Leo I).')
    parser.add_argument('--sigma_plx_tot', type=float, default=None,
                        help='Total parallax uncertainty (mas) for pop prior. Derived from '
                             '--lvd_key distance uncertainty if not given; otherwise '
                             'defaults to 0.0001425 (Leo I).')
    parser.add_argument('--use_euclid', action='store_true',
                        help='Join the Euclid VIS quadrant images of the v1 run (only needed when the v1 run_config predates the '
                             'ground_surveys key; otherwise the recorded surveys are joined automatically; 2026-11-12).')
    parser.add_argument('--euclid_dir', type=str, default='/home/jupyter-kmckinnon/data_bootes/bp3m/euclid')
    parser.add_argument('--euclid_prior_inflate', type=float, default=10.0)
    parser.add_argument('--euclid_tag', type=str, default=None, help='Euclid product tag of the v1 run (label euclid_<tag>)')
    parser.add_argument('--fit_plx_offset', action='store_true',
                        help='Fit ONE shared parallax zero-point offset for the field (member prior N(plx_pop + delta, sigma_plx_tot^2); '
                             'delta re-estimated from the members\' free posteriors after every solve; user 2026-10-20).')
    parser.add_argument('--plx_offset_prior_sigma', type=float, default=0.1,
                        help='Gaussian prior width (mas) on the shared parallax offset (default 0.1 mas, effectively free).')
    parser.add_argument('--mu_pop_prior_sigma', type=float, default=None,
                        help='Gaussian prior width on μ_pop (mas/yr). If --lvd_key provides '
                             'a literature PM uncertainty, set to 3× that value; otherwise '
                             'defaults to 0.5.')
    parser.add_argument('--ack_legacy_reference_domain', action='store_true',
                        help='Acknowledge that the source run_config predates the Gaia reference-domain record while this '
                             'pop fit applies the cut (11-28, audit A9: hard error otherwise)')
    parser.add_argument('--no_gaia_field_modes', action='store_true',
                        help='11-30: run without the REQUIRED Gaia field modes of a model with a correlated field term (v3 copies / '
                             'v3j2cand): tests and reproducing older alignments only; recorded (BP3M_NO_GAIA_FIELD_MODES=1)')
    parser.add_argument('--lvd_key', type=str, default=None,
                        help='Local Volume Database key (e.g. "leo_1", "ngc_0055") to '
                             'automatically derive plx_pop, sigma_plx_tot, mu_pop_init, and '
                             'mu_pop_prior_sigma. Explicit CLI values always override LVD '
                             'values.')
    parser.add_argument('--lvd_dir', type=str, default=None,
                        help='Path to the LVD data directory containing dwarf_all.csv and '
                             'gc_harris.csv. Falls back to $BP3M_LVD_DIR, then '
                             '~/data_bootes/bp3m/local_volume_database/data/')
    parser.add_argument('--n_iter_mu', type=int, default=20,
                        help='Phase 1 (μ-only) solve iterations')
    parser.add_argument('--n_iter_joint', type=int, default=20,
                        help='Phase 2 (joint r+μ) solve iterations')
    parser.add_argument('--n_iter_alpha', type=int, default=20,
                        help='Phase 3 (joint r+μ+alpha) solve iterations (0 to skip)')
    parser.add_argument('--alpha_damp', type=float, default=0.5,
                        help='Under-relaxation for alpha update: alpha_new = alpha_prev * '
                             'alpha_raw^alpha_damp (0.5=geometric mean; 1.0=full step, may oscillate)')
    parser.add_argument('--n_iter_phase_4', type=int, default=0,
                        help='Phase 4 iterations (default 0 = skip; Phase 4 is '
                             'experimental and can diverge)')
    parser.add_argument('--phase4_mode', type=str, default='hard',
                        choices=['hard', 'soft'],
                        help='Phase 4 mode: hard=population-aware Tests 1+2+3 (default), '
                             'soft=Student-t IRLS')
    parser.add_argument('--student_t_nu', type=float, default=50.0,
                        help='[soft mode only] Student-t degrees of freedom '
                             '(larger = harder, 50 ≈ nearly hard exclusion)')
    parser.add_argument('--z_threshold', type=float, default=0.8,
                        help='[soft mode only] Minimum z weight for a detection to contribute; '
                             'detections below this are hard-excluded (default 0.8)')
    parser.add_argument('--member_sigma_clip', type=float, default=3.0,
                        help='Mahalanobis sigma threshold for membership selection (default 3.0)')
    parser.add_argument('--max_sigma_free_pm', type=float, default=1.0,
                        help='Maximum free-posterior RMS PM sigma (mas/yr) for membership '
                             'eligibility; stars dominated by diffuse prior (2p, few epochs) '
                             'are excluded (default 1.0)')
    parser.add_argument('--pm_sys_floor', type=float, default=0.2,
                        help='Systematic PM floor added in quadrature to per-star '
                             'PM uncertainty for membership radius (mas/yr)')
    parser.add_argument('--poly_order', type=int, default=None,
                        help='Polynomial order (default: read from BP3M_results/run_config.json)')
    parser.add_argument('--no_plots', action='store_true',
                        help='Skip diagnostic plot generation')
    parser.add_argument('--plot_residuals', action='store_true',
                        help='Also write the per-image before/after residual maps '
                             '(plots/residuals/); off by default because it is '
                             'the slowest step of the run')
    parser.add_argument('--fit_members_only', action='store_true',
                        help='When set, only identified members are used in the astrometric '
                             'fit from Phase 2 onwards; non-members are excluded from '
                             'use_for_fit each iteration')
    parser.add_argument('--mu_pop_init', type=float, nargs=2,
                        metavar=('PMRA', 'PMDEC'), default=None,
                        help='Initial μ_pop estimate in mas/yr (pmra pmdec). Seeds the '
                             'sigma-clip bootstrap as the starting centre. Combine with '
                             '--freeze_mu_pop_init to skip the bootstrap entirely. '
                             '(e.g. --mu_pop_init -0.06 -0.11)')
    parser.add_argument('--use_member_seed', action='store_true',
                        help='Use <field>/member_seed.csv (saved by notebook '
                             '07_member_selection) as the initial member selection.')
    parser.add_argument('--freeze_member_seed', action='store_true',
                        help='Like --use_member_seed, but membership refinement can only '
                             'REMOVE stars from the seed set — stars outside the seed can '
                             'never become members.  NOT a fixed member list: the sigma clip '
                             'still removes stars, so two runs with the same seed can end with '
                             'different members; compare member_list_sha256 in mu_pop.json.')
    parser.add_argument('--seed_preclip', type=float, default=None,
                        help='Before the first solve, drop seed stars whose initial PM is more than this many '
                             'sigma (C_pm + sigma_pm^2) from the initial mu_pop (LVD / --mu_pop_init); only stars '
                             'with RMS PM sigma < --seed_preclip_max_sigma can be dropped. Default: off.')
    parser.add_argument('--seed_preclip_max_sigma', type=float, default=1.0,
                        help='Only seed stars with an RMS initial PM sigma below this (mas/yr) are pre-clipped.')
    parser.add_argument('--photometric_veto', type=str, default=None,
                        help='CSV from notebook 07/08 (<seed>_photometric.csv: source_index / gaia_source_id, '
                             'phot_status pass|reject): only stars that PASSED the photometric panels can be members '
                             '(rejected stars and stars without a verdict are barred).')
    parser.add_argument('--member_seed_csv', type=str, default=None,
                        help='CSV with gaia_source_id (+ optional trusted bool) from the '
                             'interactive selection notebook (07_member_selection). '
                             'Replaces the sigma-clip initial member selection; the '
                             'fit phases still refine membership from there.')
    parser.add_argument('--freeze_mu_pop_init', action='store_true',
                        help='Skip the sigma-clip bootstrap and use --mu_pop_init directly '
                             'as the starting μ_pop and prior centre. Useful for sparse '
                             'fields where the bootstrap wanders from the literature value.')
    parser.add_argument('--fit_cte', action='store_true',
                        help='After pop-fit convergence, run a CTE phase: warm-start the '
                             'CTE model (γ only, r and μ_pop fixed), then jointly fit '
                             '(r, γ, μ_pop) with alpha and membership frozen.')
    parser.add_argument('--fit_cte_v2', action='store_true',
                        help='CTE phase v2 (2026-10-06): per-detection ACS/UVIS chip CTE model (readout distance x mag x '
                             'time), fitted from members + alignment stars inside the production pop-fit solve (anchors, '
                             'z-weights, frozen/free r kept), applied before the final posterior pass. Replaces --fit_cte.')
    parser.add_argument('--cte_v2_n_iter', type=int, default=5, help='CTE v2 outer iterations (default 5)')
    parser.add_argument('--cte_v2_time_order', type=int, default=1, help='CTE v2 time order: 0 constant, 1 + linear (default)')
    parser.add_argument('--cte_v2_group', choices=['filter', 'chip', 'epoch', 'visit'], default='filter',
                        help="CTE v2 gamma blocks: per camera chip x filter (default since 11-03; hierarchical prior: shared chip "
                             "block sigma_gamma + per-filter deviation sigma_filter), one per camera chip (the 10-06..11-02 "
                             "default), per chip x epoch (half-year), or per chip x visit; epoch/visit blocks are shared by all "
                             "sibling images (use --cte_v2_time_order 0 with them)")
    parser.add_argument('--cte_v2_method', choices=['newton', 'fixed_point'], default='newton',
                        help='CTE v2 solver: exact linear-response Newton solve with the production pop-fit solve (default '
                             'since 11-03; works with --gaia_field_modes; propagates the CTE uncertainty into mu_pop) or the '
                             'legacy outer fixed-point loop (unstable on Sculptor; kept to reproduce old runs)')
    parser.add_argument('--cte_v2_sigma_filter', type=float, default=0.015,
                        help='CTE v2 group_by=filter: prior sigma [px] of each filter\'s deviation from its camera-chip block')
    parser.add_argument('--cte_v2_diag', action='store_true',
                        help='CTE v2 newton: also measure the information with the alignment fixed and the legacy '
                             'fixed-point map (diagnostics; ~2x the solves)')
    parser.add_argument('--cte_v2_sigma_gamma', type=float, default=0.03,
                        help='CTE v2 Gaussian prior sigma per coefficient [px] (default 0.03; ACS 2025 residuals reach ~0.1 px)')
    parser.add_argument('--cte_mag_poly_order', type=int, default=3,
                        help='CTE magnitude polynomial order (default 3)')
    parser.add_argument('--cte_spatial_order', type=int, default=2,
                        help='CTE spatial polynomial order (default 2)')
    parser.add_argument('--cte_time_poly_order', type=int, default=0,
                        help='CTE time polynomial order (default 0; 1 adds constant-in-time block)')
    parser.add_argument('--cte_n_iter', type=int, default=10,
                        help='CTE joint loop iterations (default 10)')
    parser.add_argument('--lib_dir', type=str, default=None,
                        help='BP3M library directory (from bp3m-setup).  Used to run QSO '
                             'vetting on demand if {field}/Gaia/{field}_qso_anchors.csv '
                             'is not yet present.  Reads config.toml if omitted.')
    parser.add_argument('--no_qso_anchors', action='store_true',
                        help='Disable QSO anchor priors.  By default the solver loads '
                             '{field}/Gaia/{field}_*_qso_anchors.csv (produced at Phase 1) '
                             'and applies tight secular-aberration '
                             'PM + zero-parallax priors to vetted QSOs.')
    parser.add_argument('--gaia_error_scale', type=float, default=1.0,
                        help='multiply every real Gaia source\'s astrometric errors (pos, PM, parallax) after loading; 1000 = '
                             'Gaia effectively uninformative (galaxy/HST-only frame test); 2 = Gaia floor-excess test (2026-10-04)')
    parser.add_argument('--galaxy_anchors', type=str, default=None,
                        help='CSV with source_index (master_combined_v2 rows) of background galaxies used as zero-motion '
                             'anchors: secular-aberration PM + zero-parallax priors (QSO widths), never members (2026-10-04)')
    parser.add_argument('--galaxy_split_bands', action='store_true',
                        help='split every galaxy anchor into one source per camera/filter band (DETECTOR/FILTER), each '
                             'anchored at zero motion: per-band eGSF templates are only compared within their band '
                             '(free per-band position offset; 2026-10-06)')
    parser.add_argument('--exclude_images', type=str, default=None,
                        help='text file, one exposure name (obs id) per line: they are left out of the fit, on the '
                             'v1 and on the v2 data path (epoch / program subset tests, 2026-10-06; v1 since 12-29).  The alignment '
                             'stays the source run\'s, in which they took part: the fit is not independent of them')
    parser.add_argument('--position_overrides', type=str, default=None,
                        help='parquet of model-based centres (egsf_fwd: obs_id, idx, x_fit, y_fit, cov_*_px) replacing the '
                             'pypass positions of those catalogue rows when the v2 master data are loaded (2026-10-04)')
    parser.add_argument('--use_master_v2', action='store_true',
                        help='JOINT pop-fit v2: load the full v2 master '
                             'catalog (incl. HST-only stars, synthetic '
                             'negative ids) via load_master_v2; warm start, '
                             'alpha and use flags come from BP3M_v2_results; '
                             'results go to BP3M_pop_fit_v2_results')
    parser.add_argument('--hst_max_pm_unc', type=float, default=5.0,
                        help='master_v2: max sigma_pmra_xmatch for HST-only '
                             'sources (default 5.0 mas/yr)')
    parser.add_argument('--hst_min_detect', type=int, default=3,
                        help='master_v2: min detections per HST-only source '
                             '(default 3)')
    parser.add_argument('--hst_max_per_image', type=int, default=1000,
                        help='master_v2: per-image cap on HST-only sources, '
                             'ranked by PM precision (default 1000; raise to '
                             'use more faint stars)')
    parser.add_argument('--mu_pop_prior_from_modes', action='store_true',
                        help='2026-11-07 (masked handoff M4.3): take the JOINT (mu_dwarf, field) posterior of the masked Gaia-only fit as the prior '
                             'over (mu_pop, z) from the modes file built by bp3m_run --gaia_popfit_export (replaces --mu_pop_prior_sigma / LVD)')
    parser.add_argument('--member_prior_csv', type=str, default=None,
                        help='2026-11-07: per-star PRIOR membership probability from the Gaia-only pop_fit (gal_fitting_results/<key>/'
                             'membership.csv, column P_prior_dwarf = P(dwarf | position, CMD, flags) before kinematics, no Gaia astrometry). '
                             'Membership then = P(member | PM) > 0.5 with the member PM likelihood vs a robust Gaussian of the non-member-like '
                             "stars' free PMs; stars without a prior follow --member_prior_missing.  Outputs p_member_prior / p_member.")
    parser.add_argument('--member_prior_col', type=str, default='P_prior_dwarf', help='column of --member_prior_csv (default P_prior_dwarf)')
    parser.add_argument('--member_prior_id_col', type=str, default='source_id', help='Gaia id column of --member_prior_csv (default source_id)')
    parser.add_argument('--member_prior_clip', type=float, default=0.01, help='priors clipped to [clip, 1 - clip] (default 0.01)')
    parser.add_argument('--member_prior_missing', type=str, default='seed',
                        help="stars without a prior (not in the pop_fit sample, HST-only): 'seed' = the usual chi2 rule (default), 'bar', or a probability")
    parser.add_argument('--member_prior_bg_floor', type=float, default=1.0, help='floor on the background PM sigma per axis (mas/yr, default 1)')
    parser.add_argument('--members_5p_only', action='store_true',
                        help='TEST: bar stars without Gaia PM solutions (2p, '
                             'HST-only) from membership')
    parser.add_argument('--member_bp_rp_min', type=float, default=None,
                        help='Only stars with Gaia BP-RP >= this value can be members (alignment unaffected)')
    parser.add_argument('--member_bp_rp_max', type=float, default=None,
                        help='Only stars with Gaia BP-RP <= this value can be members')
    parser.add_argument('--keep_untrusted_members', action='store_true',
                        help='TEST: let stars failing the solver trust rule (DR3 RUWE/excess-noise, DR4 q0 ref_ok) be '
                             'members; by default they are barred whatever the seed says')
    parser.add_argument('--members_hst_only', action='store_true',
                        help='TEST: bar Gaia-matched stars from membership; '
                             'only HST-only stars inform mu_pop')
    parser.add_argument('--member_astrom_only', choices=MEMBER_ASTROM_ONLY_MODES, default='keep',
                        help='12-23 (audit POP-01, test T5): what to do with MEMBER detections that feed the star terms and mu_pop but '
                             'not the image equations.  keep (default): as before.  drop: remove them from both.  promote: put them '
                             'into the image equations too (those failing the detection screens are dropped).  A test switch until '
                             'T5 decides the default.')
    parser.add_argument('--hst_members_fit', action='store_true',
                        help='master_v2: let HST-only MEMBER stars constrain the '
                             'alignment in the joint phases (their PMs are tied to '
                             'mu_pop by the population prior, so they are frame '
                             'references). Without this, HST-only members feed mu_pop '
                             'but not r, and the joint iteration has no consistent '
                             'fixed point (Pal5/E3 drift, 2026-09-16).')
    parser.add_argument('--pos_corr_table', type=str, default=None,
                        help='Comma-separated pseudo-GDC npz table(s) applied in memory at '
                             'catalog load (bp3m --pos_corr_table). Default: the table list '
                             'recorded by the source bp3m / bp3m-v2 run; pass "none" to apply '
                             'no tables even if the source run used some.')
    parser.add_argument('--pos_err_floor', type=float, default=None,
                        help='position-error floor (px) for THIS solve; default mirrors the '
                             'v1 run. Lets a 0.05-floor alignment be refit at e.g. 0.02.')
    parser.add_argument('--pos_corr_model', type=str, default=None,
                        help="learned GDC correction model (DIR[:TAG]); default: mirror the source run's run_config; 'none' disables")
    parser.add_argument('--poly_prior_px', type=float, default=None,
                        help='Gaussian prior on the degree>=2 transformation terms: allowed '
                             'displacement (px) at the detector edge per term (e.g. 0.3). '
                             'Needed for --poly_order 3, which is otherwise unconstrained.')
    parser.add_argument('--gaia_csv_override', type=str, nargs='+', default=None,
                        help='Gaia CSV override; default: the one recorded by the alignment (a different value is a hard error)')
    parser.add_argument('--gaia_model', type=str, default=None,
                        help='Gaia error / systematics model (bp3m/gaia_model.py); default: the one recorded by the '
                             'alignment this pop fit runs on.  A different value is a hard error.')
    parser.add_argument('--restrict_filters', type=str, nargs='+', default=None,
                        help='Keep only images taken with these HST filters (e.g. F606W)')
    parser.add_argument('--restrict_instdet', type=str, nargs='+', default=None,
                        help='Keep only these instrument+detector combos (e.g. ACSWFC WFC3UVIS)')
    parser.add_argument('--restrict_images', type=str, default=None,
                        help='Text file of image base names (one per line) to keep: per-exposure-set pop fits')
    parser.add_argument('--hst_all_fit', action='store_true',
                        help='master_v2: let EVERY HST-only source (member or not) '
                             'constrain the alignment in the joint phases, as the '
                             'v2 alignment itself does; non-members keep the diffuse '
                             'PM prior. Implies --hst_members_fit.')
    parser.add_argument('--det_chi2_threshold_v2', type=float, default=None,
                        help='master_v2: drop individual detections with '
                             'Phase-4 chi2 above this (e.g. 9.0)')
    parser.add_argument('--qso_anchors_csv', type=str, default=None, nargs='+',
                        help='Explicit path(s) to qso_anchors CSV file(s).  When multiple '
                             'paths are given they are concatenated and deduped by source_id.  '
                             'Overrides the default glob in {field}/Gaia/.')

    parser.add_argument('--perspective', action='store_true',
                        help='Member PM prior mean = exact rigid-body perspective field A_i mu_pop + mu_r b_i (mu_pop = '
                             'the PM at the system centre; mu_r = v_los / 4.74 d, its uncertainty propagated into '
                             'sigma_mu_pop).  Centre, v_los and distance from --lvd_key unless given below; a missing '
                             'value is a hard error.  Default off (constant member mean).')
    parser.add_argument('--perspective_vlos', type=float, nargs=2, default=None, metavar=('VLOS', 'SIGMA'),
                        help='--perspective: systemic line-of-sight velocity and its uncertainty [km/s] (overrides the '
                             'LVD; for systems without an LVD v_los give a literature value, or 0 and a broad sigma to '
                             'marginalise over an unknown v_los)')
    parser.add_argument('--perspective_centre', type=float, nargs=2, default=None, metavar=('RA', 'DEC'),
                        help='--perspective: system centre [deg] (overrides the LVD position)')
    parser.add_argument('--perspective_distance', type=float, nargs=2, default=None, metavar=('D_KPC', 'SIGMA_KPC'),
                        help='--perspective: distance and its uncertainty [kpc] (overrides the LVD distance)')

    args = parser.parse_args(argv)
    check_v1_branch_noops(parser, args)          # 11-28 (audit F10)
    if getattr(args, 'ack_legacy_reference_domain', False):
        import os as _os_ack
        _os_ack.environ['BP3M_ACK_LEGACY_REFERENCE_DOMAIN'] = '1'      # read by gaia_model.check_reference_domain_record
    if getattr(args, 'no_gaia_field_modes', False):
        import os as _os_nm
        _os_nm.environ['BP3M_NO_GAIA_FIELD_MODES'] = '1'               # read by gaia_model.require_field_modes (11-30)
    global _GAIA_ERROR_SCALE
    _GAIA_ERROR_SCALE = float(getattr(args, 'gaia_error_scale', 1.0) or 1.0)
    if getattr(args, 'galaxy_anchors', None):
        global _GALAXY_ANCHOR_SI
        _GALAXY_ANCHOR_SI = set(pd.read_csv(args.galaxy_anchors).source_index.astype(int))
        print(f"  galaxy anchors: {len(_GALAXY_ANCHOR_SI)} source_index rows from {args.galaxy_anchors}")
        if getattr(args, 'galaxy_split_bands', False):
            from bp3m.pipeline.data_loader_master import set_band_split
            print(f"  galaxy anchors split per camera/filter band: {set_band_split(_GALAXY_ANCHOR_SI)} sources")
    global _EXCLUDE_IMAGES
    _EXCLUDE_IMAGES = None
    if getattr(args, 'exclude_images', None):
        _EXCLUDE_IMAGES = {l.strip().split()[0] for l in open(args.exclude_images) if l.strip() and not l.startswith('#')}
        print(f"  exclude_images: {len(_EXCLUDE_IMAGES)} exposures from {args.exclude_images}")
    if getattr(args, 'position_overrides', None):
        from bp3m.pipeline.data_loader_master import set_position_overrides
        print(f"  position overrides: {set_position_overrides(args.position_overrides)} catalogue rows from {args.position_overrides}")

    # ── Resolve LVD-derived parameters ───────────────────────────────────────
    _sigma_pm         = args.sigma_pm          # None if not given by user
    _plx_pop          = args.plx_pop           # None if not given by user
    _sigma_plx_tot    = args.sigma_plx_tot     # None if not given by user
    _mu_pop_prior_sigma = args.mu_pop_prior_sigma  # None if not given by user
    _mu_pop_init      = (tuple(args.mu_pop_init) if args.mu_pop_init is not None
                         else None)
    _mu_init_src      = 'user' if args.mu_pop_init is not None else None
    _lvd = {}

    if args.lvd_key is not None:
        import os
        _lvd_dir = (args.lvd_dir
                    or os.environ.get('BP3M_LVD_DIR')
                    or str(Path.home() / 'data_bootes' / 'bp3m'
                           / 'local_volume_database' / 'data'))
        try:
            _lvd = _lookup_lvd(Path(_lvd_dir), args.lvd_key)
            print(f"LVD lookup for key={args.lvd_key!r} (dir={_lvd_dir}):")
            if 'd_kpc' in _lvd:
                print(f"  distance   = {_lvd['d_kpc']:.2f} kpc")
            if 'plx_pop' in _lvd:
                print(f"  plx_pop    = {_lvd['plx_pop']:.4e} mas")
            if 'sigma_plx_tot' in _lvd:
                print(f"  σ_plx_tot  = {_lvd['sigma_plx_tot']:.4e} mas")
            if 'mu_pop_init' in _lvd:
                print(f"  μ_pop_init = {_lvd['mu_pop_init']} mas/yr")
            if 'mu_pop_prior_sigma' in _lvd:
                print(f"  μ_pop σ    = {_lvd['mu_pop_prior_sigma']:.4f} mas/yr")
            if 'sigma_pm' in _lvd:
                print(f"  σ_pm       = {_lvd['sigma_pm']:.4f} mas/yr  "
                      f"(from vlos_sigma / 4.7405 d)")
            # Only fill in values the user did not supply explicitly
            if _sigma_pm is None:
                _sigma_pm = _lvd.get('sigma_pm')
            if _plx_pop is None:
                _plx_pop = _lvd.get('plx_pop')
            if _sigma_plx_tot is None:
                _sigma_plx_tot = _lvd.get('sigma_plx_tot')
            if _mu_pop_init is None and 'mu_pop_init' in _lvd:
                _mu_pop_init = _lvd['mu_pop_init']
                _mu_init_src = 'LVD'
            if _mu_pop_prior_sigma is None and 'mu_pop_prior_sigma' in _lvd:
                _mu_pop_prior_sigma = _lvd['mu_pop_prior_sigma']
        except Exception as exc:
            # 11-28 (audit F8): an unknown key / unreadable LVD fell back to the LEO I defaults below (silently wrong
            # population priors for any other target): hard error
            raise SystemExit(f"bp3m-pop-fit: LVD lookup for --lvd_key {args.lvd_key!r} failed ({exc})")
        _miss_lvd = [n for n, v in (('sigma_pm', _sigma_pm), ('plx_pop', _plx_pop), ('sigma_plx_tot', _sigma_plx_tot),
                                    ('mu_pop_prior_sigma', _mu_pop_prior_sigma)) if v is None]
        if _miss_lvd:
            raise SystemExit(f"bp3m-pop-fit: LVD {args.lvd_key!r} has no value for {_miss_lvd} and none was given on the "
                             f"CLI (--{' / --'.join(_miss_lvd)}); the Leo I defaults are not a fallback (11-28, audit F8)")

    # Apply fallback defaults for any still-unset parameters (no --lvd_key: the historical Leo I defaults, with a WARNING)
    _dflt = [n for n, v in (('sigma_pm', _sigma_pm), ('plx_pop', _plx_pop), ('sigma_plx_tot', _sigma_plx_tot),
                            ('mu_pop_prior_sigma', _mu_pop_prior_sigma)) if v is None]
    if _dflt:
        print(f"WARNING: no --lvd_key and no CLI value for {_dflt}: using the Leo I defaults")
    if _sigma_pm is None:
        _sigma_pm = 0.0075
    if _plx_pop is None:
        _plx_pop = 0.003873
    if _sigma_plx_tot is None:
        _sigma_plx_tot = 0.0001425
    if _mu_pop_prior_sigma is None:
        _mu_pop_prior_sigma = 0.5

    # --perspective inputs: CLI overrides, else the LVD row (a missing value is a hard error inside run_pop_fit)
    _perspective = None
    if args.perspective:
        _lk = f'LVD:{args.lvd_key}' if args.lvd_key else 'none'
        _c = args.perspective_centre or (_lvd.get('ra0'), _lvd.get('dec0'))
        _v = args.perspective_vlos or (_lvd.get('vlos'), _lvd.get('sigma_vlos'))
        _dd = args.perspective_distance or (_lvd.get('d_kpc'), _lvd.get('sigma_d_kpc'))
        _perspective = {
            'ra0': _c[0], 'dec0': _c[1], 'vlos': _v[0], 'sigma_vlos': _v[1], 'd_kpc': _dd[0], 'sigma_d_kpc': _dd[1],
            'source': (f"centre {'CLI' if args.perspective_centre else _lk}; "
                       f"v_los {'CLI' if args.perspective_vlos else _lk}; "
                       f"distance {'CLI' if args.perspective_distance else _lk}")}

    # Resolve lib_dir: CLI arg > config.toml
    _lib_dir_arg = args.lib_dir
    if _lib_dir_arg is None:
        try:
            import re, os
            _cfg = Path(os.environ.get('BP3M_HOME', Path.home() / '.bp3m')) / 'config.toml'
            if _cfg.exists():
                _m = re.search(r'^lib_dir\s*=\s*["\']([^"\']+)["\']',
                               _cfg.read_text(), re.MULTILINE)
                if _m:
                    _lib_dir_arg = _m.group(1)
        except Exception:
            pass

    _out_pfr = run_pop_fit(
        bp3m_results_name=args.bp3m_results_name,
        output_dir=Path(args.output_dir).resolve(),
        field_name=args.name.replace(' ', '_'),
        sigma_pm=_sigma_pm,
        plx_pop=_plx_pop,
        fit_plx_offset=bool(getattr(args, 'fit_plx_offset', False)),
        use_euclid=bool(getattr(args, 'use_euclid', False)), euclid_dir=getattr(args, 'euclid_dir', None),
        euclid_prior_inflate=float(getattr(args, 'euclid_prior_inflate', 10.0)), euclid_tag=getattr(args, 'euclid_tag', None),
        plx_offset_prior_sigma=float(getattr(args, 'plx_offset_prior_sigma', 0.1)),
        sigma_plx_tot=_sigma_plx_tot,
        mu_pop_prior_sigma=_mu_pop_prior_sigma,
        n_iter_mu=args.n_iter_mu,
        n_iter_joint=args.n_iter_joint,
        n_iter_alpha=args.n_iter_alpha,
        alpha_damp=args.alpha_damp,
        n_iter_phase4=args.n_iter_phase_4,
        phase4_mode=args.phase4_mode,
        student_t_nu=args.student_t_nu,
        z_threshold=args.z_threshold,
        member_sigma_clip=args.member_sigma_clip,
        pm_sys_floor=args.pm_sys_floor,
        max_sigma_free_pm=args.max_sigma_free_pm,
        fit_members_only=args.fit_members_only,
        mu_pop_init=_mu_pop_init,
        mu_pop_init_source=_mu_init_src,
        member_seed_csv=args.member_seed_csv,
        use_member_seed=args.use_member_seed,
        freeze_member_seed=args.freeze_member_seed,
        seed_preclip=args.seed_preclip,
        seed_preclip_max_sigma=args.seed_preclip_max_sigma,
        photometric_veto=args.photometric_veto,
        freeze_mu_pop_init=args.freeze_mu_pop_init,
        poly_order=args.poly_order,
        no_plots=args.no_plots,
        plot_residuals=args.plot_residuals,
        fit_cte=args.fit_cte,
        fit_cte_v2=args.fit_cte_v2,
        cte_v2_n_iter=args.cte_v2_n_iter,
        cte_v2_time_order=args.cte_v2_time_order,
        cte_v2_group=args.cte_v2_group,
        cte_v2_sigma_gamma=args.cte_v2_sigma_gamma,
        cte_v2_method=args.cte_v2_method,
        cte_v2_sigma_filter=args.cte_v2_sigma_filter,
        cte_v2_diag=args.cte_v2_diag,
        cte_mag_poly_order=args.cte_mag_poly_order,
        cte_spatial_order=args.cte_spatial_order,
        cte_time_poly_order=args.cte_time_poly_order,
        cte_n_iter=args.cte_n_iter,
        lib_dir=Path(_lib_dir_arg) if _lib_dir_arg else None,
        use_qso_anchors=not args.no_qso_anchors,
        qso_anchors_csv=[Path(p) for p in args.qso_anchors_csv] if args.qso_anchors_csv else None,
        data_source='master_v2' if args.use_master_v2 else 'v1',
        pos_corr_model=args.pos_corr_model,      # 2026-10-04: the CLI flag was never passed through (silently ignored)
        hst_max_pm_unc=args.hst_max_pm_unc,
        hst_min_detect=args.hst_min_detect,
        hst_max_per_image=args.hst_max_per_image,
        det_chi2_threshold_v2=args.det_chi2_threshold_v2,
        members_hst_only=args.members_hst_only,
        members_5p_only=args.members_5p_only,
        mu_pop_prior_from_modes=args.mu_pop_prior_from_modes,
        member_prior_csv=args.member_prior_csv, member_prior_col=args.member_prior_col, member_prior_id_col=args.member_prior_id_col,
        member_prior_clip=args.member_prior_clip, member_prior_missing=args.member_prior_missing, member_prior_bg_floor=args.member_prior_bg_floor,
        keep_untrusted_members=args.keep_untrusted_members,
        member_bp_rp_min=args.member_bp_rp_min,
        member_bp_rp_max=args.member_bp_rp_max,
        hst_members_fit=args.hst_members_fit or args.hst_all_fit,
        member_astrom_only=args.member_astrom_only,
        hst_all_fit=args.hst_all_fit,
        pos_corr_table=args.pos_corr_table,
        pos_err_floor=args.pos_err_floor,
        poly_prior_px=args.poly_prior_px,
        restrict_filters=args.restrict_filters,
        restrict_instdet=args.restrict_instdet,
        restrict_images=args.restrict_images,
        gaia_model=args.gaia_model,
        gaia_csv_override=args.gaia_csv_override,
        perspective=_perspective,
        lvd_key=args.lvd_key,
        euclid_cli_explicit=(getattr(args, 'euclid_tag', None) is not None
                             or getattr(args, 'euclid_dir', None) != parser.get_default('euclid_dir')
                             or float(getattr(args, 'euclid_prior_inflate', 10.0)) != float(parser.get_default('euclid_prior_inflate'))),
        lvd_dir=(_lvd_dir if args.lvd_key is not None else None),
        lvd_params=({k: (list(v) if isinstance(v, tuple) else v) for k, v in _lvd.items()} if _lvd else None),
    )

    # Save the command only on successful completion so interrupted runs
    # do not overwrite the record of the last successful invocation.
    import sys as _sys, shlex as _shlex
    from datetime import datetime as _datetime
    # The run returns its own (possibly suffixed) output directory, so a --bp3m_results_name
    # run records its command beside its own results instead of in the default directory.
    _cmd_file = Path(_out_pfr) / 'bp3m_pop_fit_command.txt'
    _cmd_file.parent.mkdir(parents=True, exist_ok=True)
    _cmd_file.write_text(
        f"# {_datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        + ' '.join(_shlex.quote(a) for a in _sys.argv) + '\n'
    )
