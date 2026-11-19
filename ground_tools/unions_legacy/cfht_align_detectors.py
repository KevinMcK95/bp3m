"""
cfht_align_detectors.py — per-detector bp3m-style alignment solver for CFHT/UNIONS × Gaia.

Coordinate system
-----------------
All positions in gnomonic tangent-plane (xi, eta) in mas, centred on (ra0, dec0).
Source measurement: src_xi_mas, src_eta_mas  (from xmatch catalog)
Reference:          gaia_xi at Gaia ref epoch (unpropagated — see _precompute_geometry)

Model (mirrors BP3M Eq. 8)
--------------------------
xys_k = X_mat_k @ r_j - JU_k @ v_k + noise_k

where  r_j    = [A, B, C, D, dx, dy]          (6 params per detector)
       v_k    = (Δα*, Δδ, μα*, μδ, ϖ)          (5-param stellar update)
       X_mat  = [[xi_s, eta_s, 0, 0, 1, 0],    (2×6 per star)
                 [0, 0, xi_s, eta_s, 0, 1]]
       JU     = U  (since J≈I in gnomonic plane) = [[1,0,dt,0,plx_ra*],
                                                    [0,1,0,dt,plx_dec]]
       C_s    = R_j @ C_src @ R_j.T             R_j = [[A,B],[C,D]]

Gaia covariance inflation (identical to bp3m _cache_gaia):
   C_survey *= mult_6p/mult_5p/mult_2p  then += diag([0,0,pm_sys^2,pm_sys^2,plx_sys^2])

Output directory:  bp3m_results/cfht_{expnum}/{ext}/

Phase structure:
   Phase 0 — one solve + outlier rejection (pre-filter)
   Phase 1 — inner converge (fixed star set)
   Phase 2 — EM outer loop: _update_use_for_fit → _inner_converge → repeat

Usage
-----
    conda run -n bp3m-test python cfht_align_detectors.py --expnum 2496941
    conda run -n bp3m-test python cfht_align_detectors.py --expnum 2496941 3141304
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2 as chi2_dist
from astropy.time import Time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.collections import LineCollection

from bp3m.astro_utils import (
    get_tele_position, get_parallax_factors, build_U_matrix,
    michalik_sigma_plx_prior,
    GAIA_SYS_DICT, RAD2MAS, DEG2RAD,
)

# ── Constants ────────────────────────────────────────────────────────────────

N_R = 6   # alignment params per detector: (A, B, C, D, dx, dy)
N_V = 5   # stellar params: (Δα*, Δδ, μα*, μδ, ϖ)

_SIGMA_POS = 1e6    # mas — flat position prior (2p / no-PM stars)
_SIGMA_PM  = 100.0  # mas/yr — flat PM prior for 2p stars

# Default prior widths for CFHT (very loose — effectively flat initially)
_DEFAULT_SIGMA_ROT_DEG  = 10.0    # rotation (bp3m default 0.10 deg)
_DEFAULT_SIGMA_SCALE    = 0.10    # pixel scale ratio
_DEFAULT_SIGMA_SKEW     = 0.01    # skew
_DEFAULT_SIGMA_POINTING = 1e6     # pointing offset (mas)

_INIT_RESID_CLIP_MAS = 5000.0  # hard initial rejection: ~1/4 MegaCam pixel = 47 mas; use 5 arcsec

from gt_paths import data_root, work_root   # ground_tools/common/paths.py: raw inputs $GROUND_DATA_ROOT, products $GROUND_WORK_ROOT
XMATCH_ROOT  = work_root('CFHT', 'UNIONS') / 'Gaia_xmatch'
RESULTS_ROOT = work_root('CFHT', 'UNIONS') / 'bp3m_results'


# ── Helper: build prior (mirrors bp3m solver._make_image_prior) ────────────

def _make_prior(A0, B0, C0, D0, dx0, dy0,
                sigma_rot_deg=_DEFAULT_SIGMA_ROT_DEG,
                sigma_scale=_DEFAULT_SIGMA_SCALE,
                sigma_skew=_DEFAULT_SIGMA_SKEW,
                sigma_pointing=_DEFAULT_SIGMA_POINTING):
    """Return (r_prior, C_r_prior_inv) — identical Jacobian to bp3m."""
    r_prior = np.array([A0, B0, C0, D0, dx0, dy0], dtype=float)
    s   = np.sqrt(A0**2 + B0**2)
    rot = np.arctan2(B0, A0)
    cr, sr = np.cos(rot), np.sin(rot)

    J = np.array([[-s*sr, cr,  1,  0],
                  [ s*cr, sr,  0,  1],
                  [-s*cr,-sr,  0,  1],
                  [-s*sr, cr, -1,  0]], dtype=float)
    sig = np.array([sigma_rot_deg*DEG2RAD, sigma_scale, sigma_skew, sigma_skew])
    C_abcd = J @ np.diag(sig**2) @ J.T

    C_inv = np.zeros((6, 6))
    try:
        C_inv[:4, :4] = np.linalg.inv(C_abcd)
    except np.linalg.LinAlgError:
        C_inv[:4, :4] = np.diag(1.0 / (np.maximum(np.diag(C_abcd), 1e-60)))
    C_inv[4, 4] = sigma_pointing**-2
    C_inv[5, 5] = sigma_pointing**-2
    return r_prior, C_inv


# ── Main solver class ────────────────────────────────────────────────────────

class CFHTAlignmentSolver:
    """
    Per-detector alignment solver for CFHT/UNIONS, mirroring bp3m.BP3MSolver.

    Supports joint solve over multiple images (multi-visit) but defaults to
    single-image (per-detector) operation.

    Parameters
    ----------
    image_records : list of dict
        One entry per image (detector × visit).  Each dict must contain:
          'name'     : str     unique label (e.g. 'cfht_2496941_ext01')
          'expnum'   : int
          'ext'      : int
          'mjd'      : float   MJD of observation
          'ra0'      : float   tangent-point RA  (deg)
          'dec0'     : float   tangent-point Dec (deg)
          'matched'  : DataFrame  xmatch rows for this detector
          'A0','B0','C0','D0' : float  cross-match affine params
          'dx0','dy0'         : float  cross-match offsets (mas, for propagated Gaia)
    gaia_df : DataFrame
        Full Gaia catalog for this field (merged across images).
        Required columns: source_id, ra, dec, ref_epoch,
        ra_error, dec_error, pmra, pmra_error, pmdec, pmdec_error,
        parallax, parallax_error, ra_dec_corr, ra_parallax_corr,
        ra_pmra_corr, ra_pmdec_corr, dec_parallax_corr, dec_pmra_corr,
        dec_pmdec_corr, parallax_pmra_corr, parallax_pmdec_corr,
        pmra_pmdec_corr, gmag, ruwe, astrometric_params_solved
    star_id_to_idx : dict   source_id (int64) -> row index in gaia_df
    """

    def __init__(self, image_records, gaia_df, star_id_to_idx,
                 sigma_rot_deg=None, sigma_scale=None,
                 sigma_skew=None, sigma_pointing=None):
        self.image_names  = [r['name'] for r in image_records]
        self.image_meta   = {r['name']: r for r in image_records}
        self.n_images     = len(image_records)
        self.N_R          = N_R

        self._sigma_rot_deg  = sigma_rot_deg  if sigma_rot_deg  is not None else _DEFAULT_SIGMA_ROT_DEG
        self._sigma_scale    = sigma_scale    if sigma_scale    is not None else _DEFAULT_SIGMA_SCALE
        self._sigma_skew     = sigma_skew     if sigma_skew     is not None else _DEFAULT_SIGMA_SKEW
        self._sigma_pointing = sigma_pointing if sigma_pointing is not None else _DEFAULT_SIGMA_POINTING

        self.gaia_df       = gaia_df.reset_index(drop=True)
        self.star_id_to_idx = star_id_to_idx
        self.n_stars       = len(gaia_df)

        self._setup_gaia_priors()
        self._precompute_geometry()

    # ── Gaia prior setup (exact mirror of bp3m._cache_gaia) ─────────────────

    def _setup_gaia_priors(self):
        g = self.gaia_df

        def _get(col, default=0.0):
            if col in g.columns:
                return g[col].fillna(default).to_numpy(float)
            return np.full(self.n_stars, default)

        ruwe = _get('ruwe', np.nan)
        self.gaia_trustworthy = np.isnan(ruwe) | (ruwe <= 1.4)
        self.gaia_g   = _get('gmag', 20.0)
        self.gaia_ra  = _get('ra',  0.0)
        self.gaia_dec = _get('dec', 0.0)
        ref_epoch = _get('ref_epoch', 2016.0)
        self.gaia_time = Time(ref_epoch, format='jyear', scale='tcb')

        self.gaia_n_obs_used = np.zeros(self.n_stars, dtype=int)
        self.sigma_from_gaia_prior = np.zeros(self.n_stars, dtype=float)
        self.ok_star = np.ones(self.n_stars, dtype=bool)

        # Classify 5p / 6p / 2p (mirrors bp3m exactly)
        aps = _get('astrometric_params_solved', 3.0).astype(int)
        self.gaia_6p = aps == 95          # 6-parameter (pseudocolour)
        self.gaia_5p = (aps == 31) & ~self.gaia_6p  # 5-parameter
        self.gaia_2p = ~self.gaia_5p & ~self.gaia_6p
        self.full_gaia_astrometry = (
            np.isfinite(_get('pmra', np.nan)) &
            np.isfinite(_get('pmdec', np.nan)) &
            np.isfinite(_get('parallax', np.nan))
        )

        # v_survey: (0,0, pmra, pmdec, parallax) — corrections relative to Gaia
        self.v_survey = np.zeros((self.n_stars, N_V))
        for col, idx in [('pmra', 2), ('pmdec', 3), ('parallax', 4)]:
            self.v_survey[:, idx] = _get(col, 0.0)

        # Build C_survey (5×5 Gaia covariance per star)
        ra_e    = _get('ra_error',         1e6)
        dec_e   = _get('dec_error',        1e6)
        pmra_e  = _get('pmra_error',       1e3)
        pmdec_e = _get('pmdec_error',      1e3)
        plx_e   = _get('parallax_error',   1e3)

        corr_pairs = [
            (0,1, _get('ra_dec_corr')),
            (0,2, _get('ra_pmra_corr')),
            (0,3, _get('ra_pmdec_corr')),
            (0,4, _get('ra_parallax_corr')),
            (1,2, _get('dec_pmra_corr')),
            (1,3, _get('dec_pmdec_corr')),
            (1,4, _get('dec_parallax_corr')),
            (2,3, _get('pmra_pmdec_corr')),
            (2,4, _get('parallax_pmra_corr')),
            (3,4, _get('parallax_pmdec_corr')),
        ]
        sigmas   = np.stack([ra_e, dec_e, pmra_e, pmdec_e, plx_e], axis=1)
        corr_mat = np.zeros((self.n_stars, N_V, N_V))
        for i in range(N_V):
            corr_mat[:, i, i] = 1.0
        for i, j, arr in corr_pairs:
            corr_mat[:, i, j] = arr
            corr_mat[:, j, i] = arr

        C = sigmas[:, :, None] * corr_mat * sigmas[:, None, :]

        # ── Apply GAIA_SYS_DICT inflation (identical to bp3m lines 325-330) ──
        C[self.gaia_6p] *= GAIA_SYS_DICT['mult_6p']
        C[self.gaia_5p] *= GAIA_SYS_DICT['mult_5p']
        C[self.gaia_2p] *= GAIA_SYS_DICT['mult_2p']
        sys_diag = np.array([0, 0,
                              GAIA_SYS_DICT['pm_sys_err'],
                              GAIA_SYS_DICT['pm_sys_err'],
                              GAIA_SYS_DICT['parallax_sys_err']])**2
        C += np.diag(sys_diag)[None, :, :]  # broadcast over n_stars

        self.C_survey = C
        self.v_prior  = self.v_survey
        self.C_prior  = self.C_survey

        # Invert C_survey: full 5×5 for 5p/6p, 2×2 position block for 2p
        self.C_survey_inv = np.zeros_like(C)
        fga = self.full_gaia_astrometry
        if fga.any():
            self.C_survey_inv[fga] = np.linalg.inv(C[fga])
        if (~fga).any():
            self.C_survey_inv[~fga, :2, :2] = np.linalg.inv(C[~fga, :2, :2])
        self.C_survey_inv_dot_v = np.einsum('nij,nj->ni', self.C_survey_inv, self.v_survey)

        # ── Diffuse prior for 2p stars (Michalik et al. 2015 for parallax) ───
        needs_diffuse = self.gaia_2p.copy()
        sigma_plx_prior = np.full(self.n_stars, np.inf)
        if needs_diffuse.any():
            sigma_plx_prior[needs_diffuse] = michalik_sigma_plx_prior(
                self.gaia_ra[needs_diffuse],
                self.gaia_dec[needs_diffuse],
                self.gaia_g[needs_diffuse],
            )

        # _C_VG_inv: (n_stars, N_V) diagonal precision additions for diffuse prior
        self._C_VG_inv = np.zeros((self.n_stars, N_V), dtype=float)
        self._C_VG_inv[needs_diffuse, 0] = _SIGMA_POS**-2
        self._C_VG_inv[needs_diffuse, 1] = _SIGMA_POS**-2
        self._C_VG_inv[needs_diffuse, 2] = _SIGMA_PM**-2
        self._C_VG_inv[needs_diffuse, 3] = _SIGMA_PM**-2
        fin_plx = needs_diffuse & np.isfinite(sigma_plx_prior)
        self._C_VG_inv[fin_plx, 4] = sigma_plx_prior[fin_plx]**-2

        # _sigma_diff: (n_stars, N_V) for diffuse-prior outlier test
        self._sigma_diff_per_star = np.full((self.n_stars, N_V), 1e9)
        self._sigma_diff_per_star[needs_diffuse, 0] = 1e4
        self._sigma_diff_per_star[needs_diffuse, 1] = 1e4
        self._sigma_diff_per_star[needs_diffuse, 2] = _SIGMA_PM
        self._sigma_diff_per_star[needs_diffuse, 3] = _SIGMA_PM
        self._sigma_diff_per_star[fin_plx, 4] = sigma_plx_prior[fin_plx]

    # ── Geometry precomputation ──────────────────────────────────────────────

    def _precompute_geometry(self):
        """
        For each image: compute JU, X_mat, xys (unpropagated Gaia at Gaia epoch),
        C_src (source position covariance), r_prior, C_r_prior_inv.

        xys is the UNPROPAGATED Gaia position in the gnomonic frame:
            xys[k] = gaia_xi_propagated[k] - JU[k] @ v_survey[k]
        so that the model   xys = X@r - JU@v + noise
        gives correct residuals at v = v_survey (catalog PM/plx values).
        """
        print("Precomputing geometry...")
        self._img_data = {}
        self.gaia_n_obs_used[:] = 0

        for img in self.image_names:
            meta    = self.image_meta[img]
            matched = meta['matched']

            # ── Build star index array for this detector ─────────────────────
            ids  = matched['gaia_source_id'].astype('int64').values
            sidx_list, row_list = [], []
            for i, gid in enumerate(ids):
                if gid in self.star_id_to_idx:
                    sidx_list.append(self.star_id_to_idx[gid])
                    row_list.append(i)
            if len(sidx_list) < 6:
                self._img_data[img] = None
                continue

            sidx = np.array(sidx_list, dtype=int)
            rows = np.array(row_list, dtype=int)
            sub  = matched.iloc[rows].reset_index(drop=True)
            n    = len(sidx)

            # ── Source positions (mas, in tangent plane) ─────────────────────
            xi_s  = sub['src_xi_mas'].values.astype(float)
            eta_s = sub['src_eta_mas'].values.astype(float)

            # ── Source position covariance ───────────────────────────────────
            # Use the raw CFHT measurement covariance (src_cov_*), NOT
            # sigma_xi/eta_mas.  The latter are the *total* match covariance
            # C_g + C_proj + C_model + resid_cov, so using them double-counts
            # the Gaia uncertainty that _setup_gaia_priors already applies as
            # the prior — and for 2p stars C_g ~ 1000 mas swamps everything,
            # making the CFHT measurement look ~75x worse than it is.
            C_src = np.zeros((n, 2, 2))
            if 'src_cov_xx' in sub.columns:
                C_src[:, 0, 0] = sub['src_cov_xx'].values.astype(float)
                C_src[:, 1, 1] = sub['src_cov_yy'].values.astype(float)
                C_src[:, 0, 1] = C_src[:, 1, 0] = sub['src_cov_xy'].values.astype(float)
            else:
                # Legacy xmatch output without src_cov_* — fall back, but warn:
                # results will be biased by the Gaia double-count described above.
                print("    WARNING: no src_cov_* columns; falling back to "
                      "sigma_xi/eta_mas (Gaia covariance double-counted). "
                      "Re-run the cross-match to fix.")
                C_src[:, 0, 0] = sub['sigma_xi_mas'].values.astype(float)**2
                C_src[:, 1, 1] = sub['sigma_eta_mas'].values.astype(float)**2

            # ── Time and parallax factors ────────────────────────────────────
            cfht_time = Time(meta['mjd'], format='mjd')
            cfht_yr   = cfht_time.jyear
            gaia_yr   = self.gaia_time[sidx].jyear  # per-star Gaia epoch
            dt_yr     = cfht_yr - gaia_yr            # (n,) years

            tele_xyz = get_tele_position(cfht_time, curr_id='earth')
            meta['tele_xyz'] = tele_xyz

            d_plx_ra  = np.zeros(n)
            d_plx_dec = np.zeros(n)
            for k in range(n):
                d_plx_ra[k], d_plx_dec[k] = get_parallax_factors(
                    self.gaia_ra[sidx[k]], self.gaia_dec[sidx[k]], tele_xyz)

            # ── JU matrix (J=I, so JU = U) — (n, 2, 5) ─────────────────────
            JU = np.zeros((n, 2, N_V))
            for k in range(n):
                JU[k] = build_U_matrix(dt_yr[k], d_plx_ra[k], d_plx_dec[k])

            # ── X_mat — (n, 2, 6) ────────────────────────────────────────────
            X_mat = np.zeros((n, 2, N_R))
            X_mat[:, 0, 0] = xi_s;  X_mat[:, 0, 1] = eta_s;  X_mat[:, 0, 4] = 1.
            X_mat[:, 1, 2] = xi_s;  X_mat[:, 1, 3] = eta_s;  X_mat[:, 1, 5] = 1.

            # ── xys: UNPROPAGATED Gaia position in tangent plane ─────────────
            # gaia_xi_mas from xmatch = propagated to CFHT epoch.
            # We need unpropagated: xys = gaia_xi_propagated - JU @ v_survey
            xi_g_prop  = sub['gaia_xi_mas'].values.astype(float)
            eta_g_prop = sub['gaia_eta_mas'].values.astype(float)
            gaia_prop  = np.stack([xi_g_prop, eta_g_prop], axis=1)  # (n, 2)

            v_s = self.v_survey[sidx]                               # (n, 5)
            motion = np.einsum('nij,nj->ni', JU, v_s)              # (n, 2)
            xys    = gaia_prop - motion                             # (n, 2)

            # ── Initial alignment parameters ─────────────────────────────────
            A0  = float(meta.get('A0', 1.0))
            B0  = float(meta.get('B0', 0.0))
            C0  = float(meta.get('C0', 0.0))
            D0  = float(meta.get('D0', 1.0))
            dx0 = float(meta.get('dx0', 0.0))
            dy0 = float(meta.get('dy0', 0.0))
            r_prior, C_r_prior_inv = _make_prior(
                A0, B0, C0, D0, dx0, dy0,
                sigma_rot_deg  = self._sigma_rot_deg,
                sigma_scale    = self._sigma_scale,
                sigma_skew     = self._sigma_skew,
                sigma_pointing = self._sigma_pointing,
            )
            r_init = r_prior.copy()

            # ── Initial residual screening ────────────────────────────────────
            R0   = np.array([[A0, B0], [C0, D0]])
            pred0 = np.einsum('ij,nj->ni', R0, np.stack([xi_s, eta_s], axis=1))
            pred0[:, 0] += dx0;  pred0[:, 1] += dy0
            resid0    = gaia_prop - pred0
            med0      = np.nanmedian(resid0, axis=0)
            resid0_c  = resid0 - med0
            resid_mag = np.hypot(resid0_c[:, 0], resid0_c[:, 1])
            ok_init   = resid_mag <= _INIT_RESID_CLIP_MAS

            # Initial trust mask: trustworthy Gaia RUWE
            use_init = ok_init & self.gaia_trustworthy[sidx]
            if use_init.sum() < 4:
                use_init = ok_init.copy()

            n_rej_init = int(np.sum(~use_init))
            if n_rej_init > 0:
                print(f"  {img}: {n_rej_init}/{n} rejected by initial residual screen")

            self.gaia_n_obs_used[sidx[use_init]] += 1

            self._img_data[img] = {
                'sidx'              : sidx,
                'n'                 : n,
                'xys'               : xys,           # (n, 2) unpropagated Gaia
                'JU'                : JU,             # (n, 2, 5)
                'X_mat'             : X_mat,          # (n, 2, 6)
                'C_src'             : C_src.copy(),   # (n, 2, 2) source pos cov (current, may be inflated)
                'C_src_orig'        : C_src.copy(),   # (n, 2, 2) original source pos cov (never modified)
                'alpha_applied'     : 1.0,            # current cumulative alpha factor
                'r_prior'           : r_prior,        # (6,)
                'r_init'            : r_init,         # (6,)
                'C_r_prior_inv'     : C_r_prior_inv,  # (6, 6)
                'use_for_fit'       : use_init.copy(),
                'use_for_fit_max'   : ok_init.copy(),
                'use_for_align_init': use_init.copy(),
                'A0': A0, 'B0': B0, 'C0': C0, 'D0': D0,
            }

        n_total = sum(d['n'] for d in self._img_data.values() if d)
        print(f"  Done: {n_total} star–image pairs across {self.n_images} image(s).")

    # ── Transformed source covariance C_s = R @ C_src @ R.T ────────────────

    def _compute_Cs(self, img, r_j):
        """C_s[k] = R_j @ C_src[k] @ R_j.T  where R_j = [[A,B],[C,D]]."""
        d    = self._img_data[img]
        R_j  = np.array([[r_j[0], r_j[1]], [r_j[2], r_j[3]]])
        return R_j @ d['C_src'] @ R_j.T   # (n, 2, 2) via broadcast

    # ── Single solve pass (Schur complement) ────────────────────────────────

    def _solve_one_pass(self, r_current):
        """
        Single linear solve: marginalise over stellar astrometry analytically.

        Returns
        -------
        r_hat   : (n_r,)  absolute alignment parameter vector
        C_r     : (n_r, n_r)  posterior covariance of r
        a_arr   : (n_stars, 5)  stellar posterior mean (given r_hat)
        K_img   : dict{img → (n, 5, 6)}
        C_vT    : (n_stars, 5, 5)  conditional stellar covariance
        """
        nr    = N_R
        n_r   = nr * self.n_images

        # ── Prior on stellar astrometry ──────────────────────────────────────
        H_vv   = self.C_survey_inv.copy()                      # (n_stars, 5, 5)
        H_vv[:, np.arange(N_V), np.arange(N_V)] += self._C_VG_inv  # add diffuse prior

        h_align = self.C_survey_inv_dot_v.copy()              # (n_stars, 5)
        h_all   = self.C_survey_inv_dot_v.copy()

        H_rr       = np.zeros((n_r, n_r))
        K_img      = {}
        XCs_xresid = {}

        for j_idx, img in enumerate(self.image_names):
            d  = self._img_data.get(img)
            cs = j_idx * nr
            H_rr[cs:cs+nr, cs:cs+nr] += self._img_data[img]['C_r_prior_inv'] if d is not None else 0

            if d is None:
                K_img[img] = None
                continue

            use_align = d['use_for_fit']
            use_any   = use_align  # for now, same as align (no astrometry-only sources)
            sidx_any  = d['sidx'][use_any]
            sidx_aln  = d['sidx'][use_align]

            r_j    = r_current[cs:cs+nr]
            JU     = d['JU']      # (n, 2, 5)
            X      = d['X_mat']   # (n, 2, 6)
            xys    = d['xys']     # (n, 2)

            Cs     = self._compute_Cs(img, r_j)     # (n, 2, 2)
            Cs_inv = np.linalg.inv(Cs)              # (n, 2, 2)

            x_pred  = np.einsum('nij,j->ni', X, r_j)    # (n, 2)
            x_resid = xys - x_pred                       # (n, 2)

            JUT_Cs = np.einsum('nki,nkl->nil', JU, Cs_inv)  # (n, 5, 2)

            # H_vv / h_all: stellar astrometry contributions
            np.add.at(H_vv, sidx_any,
                      np.einsum('nik,nkj->nij', JUT_Cs[use_any], JU[use_any]))
            np.subtract.at(h_all, sidx_any,
                           np.einsum('nik,nk->ni', JUT_Cs[use_any], x_resid[use_any]))
            np.subtract.at(h_align, sidx_aln,
                           np.einsum('nik,nk->ni', JUT_Cs[use_align], x_resid[use_align]))

            K = np.einsum('nik,nkl->nil', JUT_Cs, X)     # (n, 5, 6)
            K_img[img] = K

            XCsX = np.einsum('nki,nkl,nlj->ij', X[use_align], Cs_inv[use_align], X[use_align])
            H_rr[cs:cs+nr, cs:cs+nr] += XCsX
            XCs_xresid[img] = np.einsum('nki,nkl,nl->ni',
                                        X[use_align], Cs_inv[use_align], x_resid[use_align])
            H_rr[cs:cs+nr, cs:cs+nr] += d['C_r_prior_inv']

        # ── H_vv inversion → C_vT ─────────────────────────────────────────
        C_vT    = np.linalg.inv(H_vv)                              # (n_stars, 5, 5)
        a_align = np.einsum('nij,nj->ni', C_vT, h_align)
        a_all   = np.einsum('nij,nj->ni', C_vT, h_all)

        # ── Schur complement ─────────────────────────────────────────────────
        Cr_inv = H_rr.copy()
        rhs    = np.zeros(n_r)

        for j_idx, img in enumerate(self.image_names):
            d  = self._img_data.get(img)
            cs = j_idx * nr
            rhs[cs:cs+nr] += (self._img_data[img]['C_r_prior_inv']
                              @ (self._img_data[img]['r_prior'] - r_current[cs:cs+nr]))
            if d is None or K_img[img] is None:
                continue
            use  = d['use_for_fit']
            sidx = d['sidx'][use]
            K    = K_img[img][use]

            rhs[cs:cs+nr] += XCs_xresid[img].sum(axis=0)

            CvT_K    = np.einsum('nij,njk->nik', C_vT[sidx], K)
            KT_CvT_K = np.einsum('nji,njk->ik', K, CvT_K)
            Cr_inv[cs:cs+nr, cs:cs+nr] -= KT_CvT_K
            rhs[cs:cs+nr] += np.einsum('nji,nj->i', K, a_align[sidx])

            # Cross-image Schur blocks (shared stars between images)
            for j2, img2 in enumerate(self.image_names):
                if j2 <= j_idx:
                    continue
                d2 = self._img_data.get(img2)
                if d2 is None or K_img.get(img2) is None:
                    continue
                use2  = d2['use_for_fit']
                sidx2 = d2['sidx'][use2]
                K2    = K_img[img2][use2]
                common, idx1, idx2 = np.intersect1d(sidx, sidx2, return_indices=True)
                if len(common) == 0:
                    continue
                cs2 = j2 * nr
                CvT_K2 = np.einsum('nij,njk->nik', C_vT[common], K2[idx2])
                block  = np.einsum('nji,njk->ik', K[idx1], CvT_K2)
                Cr_inv[cs:cs+nr,   cs2:cs2+nr] -= block
                Cr_inv[cs2:cs2+nr, cs:cs+nr]   -= block.T

        # ── Diagonal preconditioner + solve ─────────────────────────────────
        d_diag    = np.sqrt(np.maximum(np.abs(np.diag(Cr_inv)), 1e-30))
        d_inv     = 1.0 / d_diag
        Cr_inv_sc = d_inv[:, None] * Cr_inv * d_inv[None, :]
        try:
            C_r_sc = np.linalg.inv(Cr_inv_sc)
        except np.linalg.LinAlgError:
            C_r_sc = np.linalg.pinv(Cr_inv_sc)
        C_r     = d_inv[:, None] * C_r_sc * d_inv[None, :]
        delta_r = C_r @ rhs
        r_hat   = r_current + delta_r

        return r_hat, C_r, a_all, K_img, C_vT

    # ── Residual computation ─────────────────────────────────────────────────

    def compute_residuals(self, r_hat, v_hat, C_r=None, C_vT=None):
        """
        Compute per-star residuals in the tangent-plane (mas).

        Returns dict keyed by image name; each value has:
            xi_s, eta_s  : (n,) source positions (mas)
            resid_xi, resid_eta : (n,) residuals (mas)
            sigma_xi, sigma_eta : (n,) 1-sigma total uncertainty
            sigma_resid : (n,) 2D Mahalanobis distance
            sidx, use   : (n,) arrays
        """
        result = {}
        nr = N_R
        for j_idx, img in enumerate(self.image_names):
            d  = self._img_data.get(img)
            if d is None:
                continue
            cs   = j_idx * nr
            r_j  = r_hat[cs:cs+nr]
            sidx = d['sidx']
            use  = d['use_for_fit']

            X    = d['X_mat']    # (n, 2, 6)
            JU   = d['JU']       # (n, 2, 5)
            xys  = d['xys']      # (n, 2)

            pred  = (np.einsum('nij,j->ni', X, r_j)
                     - np.einsum('nij,nj->ni', JU, v_hat[sidx]))
            resid = xys - pred   # (n, 2)

            C_total = self._compute_Cs(img, r_j).copy()   # (n, 2, 2)
            if C_vT is not None:
                C_total += np.einsum('nik,nkl,njl->nij', JU, C_vT[sidx], JU)
            if C_r is not None:
                C_r_j = C_r[cs:cs+nr, cs:cs+nr]
                C_total += np.einsum('nik,kl,njl->nij', X, C_r_j, X)

            sx = np.sqrt(np.maximum(C_total[:, 0, 0], 0.))
            sy = np.sqrt(np.maximum(C_total[:, 1, 1], 0.))
            C_total_inv = np.linalg.inv(C_total)
            mah2        = np.einsum('ni,nij,nj->n', resid, C_total_inv, resid)
            sigma_resid = np.sqrt(np.maximum(mah2, 0.))

            xi_s  = d['X_mat'][:, 0, 0]
            eta_s = d['X_mat'][:, 0, 1]
            result[img] = {
                'xi_s':       xi_s,
                'eta_s':      eta_s,
                'resid_xi':   resid[:, 0],
                'resid_eta':  resid[:, 1],
                'sigma_xi':   sx,
                'sigma_eta':  sy,
                'sigma_resid': sigma_resid,
                'sidx':        sidx,
                'use':         use,
            }
        return result

    # ── Outlier rejection (_update_use_for_fit) ──────────────────────────────

    def _adapt_thresh(self, values, k, fallback, floor=0.0):
        """p50 + k*(p50-p16), floored at floor; fallback when <10 points."""
        if len(values) < 10:
            return float(max(fallback, floor)), float('nan'), float('nan'), float('nan')
        p16 = float(np.percentile(values, 16))
        p50 = float(np.median(values))
        p84 = float(np.percentile(values, 84))
        return float(max(p50 + k*max(p50-p16, 1e-6), floor)), p16, p50, p84

    def _update_use_for_fit(self, r_hat, v_hat, C_r, C_vT, clip_sigma,
                            chi2_pval=0.95, iteration=0,
                            adaptive_k=5.0, adaptive_delta=0.1,
                            ok_star_prev=None,
                            skip_star_tests=False,
                            chi2_threshold=None,
                            inflate_errors=True,
                            inflate_from_iter=3,
                            inflate_alpha_max=3.0):
        """
        Three-test outlier rejection + alpha inflation mirroring bp3m._update_use_for_fit.

        Test 1: Gaia prior chi2  (star-level, global)
        Test 2: Diffuse prior chi2 (star-level, global)
        Test 3: Per-image position residual chi2 (image-level)
        Alpha:  Inflate C_src when median chi2 > expected (starting at inflate_from_iter)
        """
        observed = self.gaia_n_obs_used > 0

        floor_5 = float(chi2_dist.ppf(0.99, df=5))
        floor_2 = float(chi2_dist.ppf(0.99, df=2))

        # ── Test 1: Gaia prior chi2 ──────────────────────────────────────────
        delta_g  = v_hat - self.v_prior
        C_comb   = C_vT + self.C_prior
        C_c_inv  = np.linalg.inv(C_comb)
        chi2_g   = np.einsum('ni,nij,nj->n', delta_g, C_c_inv, delta_g)

        obs_5p = observed & ~self.gaia_2p
        obs_2p = observed & self.gaia_2p
        th5, p16_5, p50_5, p84_5 = self._adapt_thresh(
            chi2_g[obs_5p], adaptive_k, chi2_dist.ppf(chi2_pval, df=5), floor=floor_5)
        th2, p16_2, p50_2, p84_2 = self._adapt_thresh(
            chi2_g[obs_2p], adaptive_k, chi2_dist.ppf(chi2_pval, df=2), floor=floor_2)

        ok_gaia_admit = np.where(self.gaia_2p, chi2_g < th2, chi2_g < th5)

        if ok_star_prev is not None and adaptive_delta > 0:
            th5_out, *_ = self._adapt_thresh(
                chi2_g[obs_5p], adaptive_k+adaptive_delta,
                chi2_dist.ppf(chi2_pval, df=5), floor=floor_5)
            th2_out, *_ = self._adapt_thresh(
                chi2_g[obs_2p], adaptive_k+adaptive_delta,
                chi2_dist.ppf(chi2_pval, df=2), floor=floor_2)
            ok_gaia_retain = np.where(self.gaia_2p, chi2_g < th2_out, chi2_g < th5_out)
            ok_gaia = np.where(ok_star_prev, ok_gaia_retain, ok_gaia_admit)
        else:
            ok_gaia = ok_gaia_admit
            th5_out = th5

        # ── Test 2: Diffuse prior chi2 (fixed threshold) ─────────────────────
        chi2_diff   = np.sum((v_hat / self._sigma_diff_per_star)**2, axis=1)
        thresh_diff = float(chi2_dist.ppf(chi2_dist.cdf(4.0, df=1), df=5))  # ≈11.1
        ok_diffuse  = chi2_diff < thresh_diff

        ok_star = ok_gaia & ok_diffuse
        self.sigma_from_gaia_prior[:] = np.sqrt(np.maximum(chi2_g, 0.))

        if skip_star_tests:
            ok_star = np.ones(self.n_stars, dtype=bool)
        else:
            n_obs       = int(observed.sum())
            n_fail_gaia = int((~ok_gaia & observed).sum())
            n_fail_diff = int((~ok_diffuse & ok_gaia & observed).sum())
            hyst = f"→{th5_out:.2f}" if ok_star_prev is not None and adaptive_delta > 0 else ""
            def _pct_str(p16, p50, p84, n):
                if np.isnan(p16):
                    return f"(n={n}, <10)"
                return f"[{p16:.1f},{p50:.1f},{p84:.1f}] (n={n})"
            print(f"    thresh  5p+6p:{th5:.2f}{hyst} {_pct_str(p16_5,p50_5,p84_5,int(obs_5p.sum()))}  "
                  f"df=2:{th2:.2f} {_pct_str(p16_2,p50_2,p84_2,int(obs_2p.sum()))}  "
                  f"diffuse:{thresh_diff:.1f}")
            print(f"    chi2 outliers (of {n_obs} observed): "
                  f"{n_fail_gaia} Gaia-incompatible, {n_fail_diff} diffuse")

        # ── Test 3: Per-image position chi2 + alpha inflation ────────────────
        # Use HST-only chi2 (no C_r, no C_vT) for the threshold test —
        # identical to bp3m which uses resid_hst for this purpose.
        resid_hst = self.compute_residuals(r_hat, v_hat)

        _MED_CHI2_2 = 2.0 * np.log(2.0)
        self.gaia_n_obs_used[:] = 0
        info = []
        n_use_changed = 0

        for img, rd in resid_hst.items():
            sidx   = rd['sidx']
            sig_sq = rd['sigma_resid']**2

            ok_glob      = ok_star[sidx]
            init_trusted = np.asarray(self._img_data[img]['use_for_align_init'])
            ok_ref = ok_glob & init_trusted
            if ok_ref.sum() < 10:
                ok_ref = ok_glob

            if chi2_threshold is not None:
                thresh_admit = float(chi2_threshold)
                thresh_expel = thresh_admit * (1.0 + adaptive_delta / adaptive_k)
            else:
                thresh_admit, *_ = self._adapt_thresh(
                    sig_sq[ok_ref], adaptive_k, chi2_dist.ppf(chi2_pval, df=2), floor=floor_2)
                thresh_expel, *_ = self._adapt_thresh(
                    sig_sq[ok_ref], adaptive_k+adaptive_delta,
                    chi2_dist.ppf(chi2_pval, df=2), floor=floor_2)

            ok_resid_admit = sig_sq < thresh_admit
            prev_use = np.asarray(self._img_data[img]['use_for_fit'])
            if adaptive_delta > 0:
                ok_resid = np.where(prev_use, sig_sq < thresh_expel, ok_resid_admit)
            else:
                ok_resid = ok_resid_admit

            new_use = ok_resid & ok_glob
            new_use = np.asarray(new_use, dtype=bool) & np.asarray(
                self._img_data[img]['use_for_fit_max'])
            infl_excl = self._img_data[img].get('influence_excl')
            if infl_excl is not None:
                new_use &= ~infl_excl
            align_init  = np.asarray(init_trusted, dtype=bool)
            current_fit = np.asarray(prev_use, dtype=bool)
            new_use &= (align_init | current_fit)

            n_use_changed += int(np.sum(current_fit != new_use))
            self._img_data[img]['use_for_fit'] = new_use
            self.gaia_n_obs_used[sidx[new_use]] += 1

            # Alpha: estimate noise inflation from residual chi2 of accepted stars
            if new_use.sum() >= 4:
                chi2_in   = sig_sq[new_use]
                alpha_raw = float(np.sqrt(np.median(chi2_in) / _MED_CHI2_2))
                alpha_raw = min(alpha_raw, inflate_alpha_max)
            else:
                alpha_raw = 1.0

            # Apply alpha inflation to C_src (mirrors bp3m inflate_hst_errors)
            if inflate_errors and iteration >= inflate_from_iter:
                alpha_prev = self._img_data[img].get('alpha_applied', 1.0)
                alpha_j    = float(max(1.0, alpha_prev * alpha_raw))
                self._img_data[img]['alpha_applied'] = alpha_j
                self._img_data[img]['C_src'] = (
                    alpha_j**2 * self._img_data[img]['C_src_orig'])
            else:
                alpha_j = self._img_data[img].get('alpha_applied', 1.0)

            alpha_tag = " [α-inflated]" if inflate_errors and iteration >= inflate_from_iter else ""
            info.append((img, int(new_use.sum()), len(new_use), alpha_j, alpha_raw, 0))

        return info, ok_star, n_use_changed

    # ── Cook's D influence clipping (test 4) ─────────────────────────────────

    def _apply_influence_clip(self, r_hat, C_r, a_arr,
                               k_sigma_resid=5.0, k_scaled_d=5.0,
                               floor_sigma_resid=None, floor_scaled_d=3.0):
        """Mirrors bp3m._apply_influence_clip; ratchet semantics."""
        if floor_sigma_resid is None:
            floor_sigma_resid = float(np.sqrt(chi2_dist.ppf(0.99, df=2)))

        nr = N_R
        per_img = {}
        all_sr, all_sd = [], []

        for j_idx, img in enumerate(self.image_names):
            d = self._img_data.get(img)
            if d is None or d['use_for_fit'].sum() < 4:
                continue

            if 'influence_excl' not in d:
                d['influence_excl'] = np.zeros(d['n'], dtype=bool)
            already_excl = d['influence_excl']
            use      = np.asarray(d['use_for_fit'])
            eligible = use & ~already_excl

            cs    = j_idx * nr
            r_j   = r_hat[cs:cs+nr]
            C_r_j = C_r[cs:cs+nr, cs:cs+nr]
            sidx  = d['sidx']
            X     = d['X_mat']
            JU    = d['JU']
            xys   = d['xys']

            Cs     = self._compute_Cs(img, r_j)
            Cs_inv = np.linalg.inv(Cs)

            pred  = (np.einsum('nij,j->ni', X, r_j)
                     - np.einsum('nij,nj->ni', JU, a_arr[sidx]))
            resid = xys - pred
            mah2  = np.einsum('ni,nij,nj->n', resid, Cs_inv, resid)
            sigma_resid = np.sqrt(np.maximum(mah2, 0.))

            CsR    = np.einsum('nij,nj->ni', Cs_inv, resid)
            XtCsR  = np.einsum('nij,ni->nj', X, CsR)
            delta_r = XtCsR @ C_r_j
            cooks_d = np.sum(XtCsR * delta_r, axis=1) / nr

            XCrX    = np.einsum('nik,kl,njl->nij', X, C_r_j, X)
            leverage = np.einsum('nij,nji->n', Cs_inv, XCrX)

            safe_lev = np.where(leverage > 1e-12, leverage, np.inf)
            test_d   = cooks_d * nr / safe_lev

            per_img[img] = (use, already_excl, eligible, sidx, sigma_resid, test_d)
            if eligible.any():
                all_sr.extend(sigma_resid[eligible].tolist())
                all_sd.extend(test_d[eligible].tolist())

        def _adapt(vals, k, floor):
            arr = np.array(vals)
            if len(arr) < 10:
                return float(floor)
            p16 = float(np.percentile(arr, 16))
            p50 = float(np.median(arr))
            return float(max(p50 + k*max(p50-p16, 1e-6), floor))

        thresh_sr = _adapt(all_sr, k_sigma_resid, floor_sigma_resid)
        thresh_sd = _adapt(all_sd, k_scaled_d, floor_scaled_d)

        n_new = 0
        for img, (use, already_excl, eligible, sidx, sigma_resid, test_d) in per_img.items():
            d = self._img_data[img]
            new_flag = use & ~already_excl & (sigma_resid > thresh_sr) & (test_d > thresh_sd)
            if new_flag.any() and (use & ~new_flag).sum() >= 4:
                d['influence_excl'] = already_excl | new_flag
                d['use_for_fit']    = use & ~new_flag
                n_new += int(new_flag.sum())

        return n_new, thresh_sr, thresh_sd

    # ── Public fit interface ─────────────────────────────────────────────────

    def fit(self, n_iter=20, tol=1e-4, clip_sigma=4.5,
            inflate_errors=True,
            inflate_from_iter=3, inflate_alpha_max=3.0,
            min_outer_iters=None,
            prefilter=True, use_influence_clip=True,
            influence_k=5.0, floor_scaled_d=3.0,
            verbose=True):
        """
        Phase 0/1/2 EM loop (mirrors bp3m.BP3MSolver.fit).

        Returns
        -------
        r_hat, C_r, v_hat, C_vT, a_arr, K_img
        """
        r_hat = np.concatenate([self._img_data[img]['r_init']
                                 for img in self.image_names])
        C_r   = None

        _pnames = ['A', 'B', 'C', 'D', 'dx', 'dy']
        nr = N_R

        def _inner_converge(r_hat, label):
            for it in range(500):
                r_new, C_r_i, a_i, K_i, CvT_i = self._solve_one_pass(r_hat)
                diff  = np.abs(r_new - r_hat)
                delta = float(np.max(diff))
                r_hat = r_new
                if verbose and it % 10 == 0:
                    print(f"  {label} step {it+1}: max|Δr|={delta:.3e}")
                if delta < tol:
                    if verbose:
                        print(f"  {label}: converged in {it+1} steps (max|Δr|={delta:.3e})")
                    return r_hat, C_r_i, a_i, K_i, CvT_i
            if verbose:
                print(f"  {label}: WARNING max|Δr|={delta:.3e} (did not converge)")
            return r_hat, C_r_i, a_i, K_i, CvT_i

        # min_outer: match bp3m — 4 when inflation is enabled, 2 otherwise
        _default_min = 4 if inflate_errors else 2
        min_outer = int(min_outer_iters) if min_outer_iters is not None else _default_min

        # ── Phase 0: pre-filter ───────────────────────────────────────────────
        if prefilter and clip_sigma is not None:
            if verbose:
                print(' Phase 0: pre-filter (one solve + position outlier rejection)')
            r_hat, C_r, a_arr, K_img, C_vT = self._solve_one_pass(r_hat)
            self._update_use_for_fit(r_hat, a_arr, C_r, C_vT, clip_sigma,
                                     ok_star_prev=None, skip_star_tests=True,
                                     inflate_errors=False)
            n_in  = sum(d['use_for_fit'].sum() for d in self._img_data.values() if d)
            n_tot = sum(d['n'] for d in self._img_data.values() if d)
            if verbose:
                print(f"  Pre-filter: {n_in}/{n_tot} stars accepted\n")

        # ── Phase 1: initial convergence ─────────────────────────────────────
        if verbose:
            print(' Phase 1: convergence with pre-filtered sample')
        r_hat, C_r, a_arr, K_img, C_vT = _inner_converge(r_hat, 'init')

        # ── Phase 2: EM outlier rejection ────────────────────────────────────
        if clip_sigma is not None:
            if verbose:
                infl_str = (f"  inflate_errors=True (from iter {inflate_from_iter})"
                            if inflate_errors else "  inflate_errors=False")
                print(f'\n Phase 2: EM outlier rejection{infl_str}')
            ok_star_prev = np.ones(self.n_stars, dtype=bool)
            _n_consec_stable = 0

            for it_outer in range(n_iter):
                clip_info, ok_star_new, n_use_chg = self._update_use_for_fit(
                    r_hat, a_arr, C_r, C_vT, clip_sigma,
                    ok_star_prev=ok_star_prev, iteration=it_outer,
                    inflate_errors=inflate_errors,
                    inflate_from_iter=inflate_from_iter,
                    inflate_alpha_max=inflate_alpha_max)

                n_global_chg = int(np.sum(ok_star_prev != ok_star_new))
                n_total_chg  = n_global_chg + n_use_chg

                if n_global_chg == 0 and n_use_chg == 0:
                    _n_consec_stable += 1
                else:
                    _n_consec_stable = 0

                # Test 4: influence clip — only after min_outer and only when
                # tests 1-3 have been stable for < 2 consecutive iters
                n_inf = 0
                _t4_thresh_sr = _t4_thresh_sd = float('nan')
                if use_influence_clip and it_outer >= min_outer and _n_consec_stable < 2:
                    n_inf, _t4_thresh_sr, _t4_thresh_sd = self._apply_influence_clip(
                        r_hat, C_r, a_arr, k_sigma_resid=influence_k,
                        k_scaled_d=influence_k, floor_scaled_d=floor_scaled_d)
                    n_total_chg += n_inf

                if verbose:
                    t4_str = ""
                    if use_influence_clip:
                        t4_str = f", {n_inf} test-4"
                        if it_outer >= min_outer and _n_consec_stable < 2:
                            t4_str += (f"  [thresh_sr={_t4_thresh_sr:.2f}"
                                       f"  thresh_sd={_t4_thresh_sd:.2f}]")
                    print(f"\n  Outer iter {it_outer+1}: {n_global_chg} test-1/2, "
                          f"{n_use_chg} test-3{t4_str}  ({n_total_chg} total)")
                    for img, n_use, n_tot, alpha_j, alpha_raw, _ in clip_info:
                        inflated = inflate_errors and it_outer >= inflate_from_iter
                        if inflated:
                            alpha_str = f"α_applied={alpha_j:.3f}  α_raw={alpha_raw:.3f}"
                        else:
                            alpha_str = f"α={alpha_j:.3f}  α_raw={alpha_raw:.3f}"
                        print(f"    {img}: {n_use}/{n_tot}  {alpha_str}")

                ok_star_prev = ok_star_new.copy()

                # Stop only once tests 1-4 are ALL stable AND min_outer is satisfied
                if (n_global_chg == 0 and n_use_chg == 0
                        and n_inf == 0 and it_outer >= min_outer):
                    if verbose:
                        print("  Tests 1–4 stable — stopping.")
                    break

                r_hat, C_r, a_arr, K_img, C_vT = _inner_converge(r_hat, f'outer {it_outer+1}')
            else:
                if verbose:
                    print(f"  Stopped after {n_iter} outer iterations.")

        v_hat = a_arr.copy()
        self.ok_star = ok_star_prev.copy() if clip_sigma is not None else np.ones(self.n_stars, bool)
        return r_hat, C_r, v_hat, C_vT, a_arr, K_img

    # ── Analytic marginalised posteriors ─────────────────────────────────────

    def compute_analytic_posteriors(self, a_arr, K_img, C_vT, C_r):
        """v_mean = a_arr; C_extra = C_vT_K @ C_r @ C_vT_K.T."""
        nr    = N_R
        n_r   = nr * self.n_images
        K_all = np.zeros((self.n_stars, 5, n_r))
        for j_idx, img in enumerate(self.image_names):
            if K_img.get(img) is None:
                continue
            d    = self._img_data[img]
            use  = d['use_for_fit']
            sidx = d['sidx'][use]
            K    = K_img[img][use]
            cs   = j_idx * nr
            np.add.at(K_all[:, :, cs:cs+nr], sidx, K)
        CvT_K   = np.einsum('nij,njk->nik', C_vT, K_all)
        C_extra = CvT_K @ C_r @ np.swapaxes(CvT_K, -1, -2)
        return a_arr.copy(), C_extra

    # ── Save results ─────────────────────────────────────────────────────────

    def save_results(self, r_hat, C_r, v_hat, C_vT, v_mean, v_cov, output_dir):
        """Write bp3m-compatible output files to output_dir."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        nr = N_R

        # 1. Transformation parameters
        rows = []
        for j_idx, img in enumerate(self.image_names):
            cs = j_idx * nr
            r_j = r_hat[cs:cs+nr]
            C_j = C_r[cs:cs+nr, cs:cs+nr]
            d   = self._img_data[img]
            A, B, C, D, dx, dy = r_j
            meta = self.image_meta[img]
            rows.append(dict(
                image_name   = img,
                expnum       = meta['expnum'],
                ext          = meta['ext'],
                mjd          = meta['mjd'],
                ra0          = meta['ra0'],
                dec0         = meta['dec0'],
                n_stars_alignment = int(d['use_for_fit'].sum()),
                A=A, B=B, C=C, D=D, dx=dx, dy=dy,
                scale        = float(np.sqrt(A*D - B*C)),
                rotation_deg = float(np.degrees(np.arctan2(B-C, A+D))),
                on_skew      = float((A-D)/2),
                off_skew     = float((B+C)/2),
                sigma_A  = float(np.sqrt(C_j[0,0])),
                sigma_B  = float(np.sqrt(C_j[1,1])),
                sigma_C  = float(np.sqrt(C_j[2,2])),
                sigma_D  = float(np.sqrt(C_j[3,3])),
                sigma_dx = float(np.sqrt(C_j[4,4])),
                sigma_dy = float(np.sqrt(C_j[5,5])),
            ))
        pd.DataFrame(rows).to_csv(out / 'image_transformations.csv', index=False)

        # 2. Stellar astrometry
        g = self.gaia_df.copy()
        g['n_obs_used'] = self.gaia_n_obs_used
        v_cov_full = v_cov + C_vT

        g['delta_racosdec']        = v_mean[:, 0]
        g['delta_dec']             = v_mean[:, 1]
        g['pmra_cfht']             = v_mean[:, 2]
        g['pmdec_cfht']            = v_mean[:, 3]
        g['parallax_cfht']         = v_mean[:, 4]
        g['sigma_delta_racosdec']  = np.sqrt(np.maximum(v_cov_full[:, 0, 0], 0.))
        g['sigma_delta_dec']       = np.sqrt(np.maximum(v_cov_full[:, 1, 1], 0.))
        g['sigma_pmra_cfht']       = np.sqrt(np.maximum(v_cov_full[:, 2, 2], 0.))
        g['sigma_pmdec_cfht']      = np.sqrt(np.maximum(v_cov_full[:, 3, 3], 0.))
        g['sigma_parallax_cfht']   = np.sqrt(np.maximum(v_cov_full[:, 4, 4], 0.))
        g['sigma_from_gaia_prior'] = self.sigma_from_gaia_prior
        g['ok_star']               = self.ok_star
        # Conditional (MAP alignment fixed)
        g['pmra_cfht_cond']        = v_hat[:, 2]
        g['pmdec_cfht_cond']       = v_hat[:, 3]
        g['parallax_cfht_cond']    = v_hat[:, 4]
        g['sigma_pmra_cond']       = np.sqrt(np.maximum(C_vT[:, 2, 2], 0.))
        g['sigma_pmdec_cond']      = np.sqrt(np.maximum(C_vT[:, 3, 3], 0.))
        g['sigma_parallax_cond']   = np.sqrt(np.maximum(C_vT[:, 4, 4], 0.))

        g.to_csv(out / 'stellar_astrometry.csv', index=False)

        # 3. Full covariance arrays
        np.save(out / 'v_cov_marginalised.npy', v_cov)
        np.save(out / 'C_vT.npy',               C_vT)
        np.save(out / 'C_r.npy',                C_r)

        # 4. Detection flags
        fit_d, idx_d = {}, {}
        for img in self.image_names:
            d = self._img_data.get(img)
            if d is None:
                continue
            fit_d[img] = d['use_for_fit']
            idx_d[img] = d['sidx']
        np.savez(out / 'use_for_fit.npz', **fit_d)
        np.savez(out / 'star_indices.npz', **idx_d)

        # 5. Per-detection residuals
        det_data = {}
        resids = self.compute_residuals(r_hat, v_hat, C_r=C_r, C_vT=C_vT)
        for img, rd in resids.items():
            det_data[f'{img}_xi_s']        = rd['xi_s']
            det_data[f'{img}_eta_s']       = rd['eta_s']
            det_data[f'{img}_resid_xi']    = rd['resid_xi']
            det_data[f'{img}_resid_eta']   = rd['resid_eta']
            det_data[f'{img}_sigma_xi']    = rd['sigma_xi']
            det_data[f'{img}_sigma_eta']   = rd['sigma_eta']
            det_data[f'{img}_sigma_resid'] = rd['sigma_resid']
            det_data[f'{img}_sidx']        = rd['sidx']
            det_data[f'{img}_use']         = rd['use']
        np.savez_compressed(out / 'detections.npz', **det_data)

        # 6. Gaia classification flags & priors (needed for plot recreation)
        gaia_flags = {
            'gaia_5p':               self.gaia_5p,
            'gaia_2p':               self.gaia_2p,
            'gaia_6p':               self.gaia_6p,
            'full_gaia_astrometry':  self.full_gaia_astrometry,
            'gaia_trustworthy':      self.gaia_trustworthy,
            'ok_star':               self.ok_star,
        }
        np.savez(out / 'gaia_flags.npz', **gaia_flags)

        # 7. Gaia survey PMs/parallax and covariance (for plots)
        np.save(out / 'v_survey.npy',  self.v_survey)
        np.save(out / 'C_survey.npy',  self.C_survey)

        # 8. Image metadata
        img_meta = {img: json.dumps(self.image_meta[img], default=str)
                    for img in self.image_names}
        with open(out / 'image_metadata.json', 'w') as f:
            json.dump(img_meta, f, indent=2)

        # 9. Run config
        cfg = {
            'n_images':       self.n_images,
            'n_stars':        self.n_stars,
            'image_names':    self.image_names,
            'prior_hyperparams': {
                'sigma_rot_deg':   self._sigma_rot_deg,
                'sigma_scale':     self._sigma_scale,
                'sigma_skew':      self._sigma_skew,
                'sigma_pointing':  self._sigma_pointing,
            },
            'gaia_sys_dict': GAIA_SYS_DICT,
        }
        with open(out / 'run_config.json', 'w') as f:
            json.dump(cfg, f, indent=2)

        print(f"  Saved results to {out}")
        return out

    # ── Diagnostic plots ─────────────────────────────────────────────────────

    def make_plots(self, r_hat, v_hat, v_mean, v_cov, C_vT, C_r, output_dir,
                   plot_residuals=True):
        """Generate all diagnostic plots matching bp3m output, in output_dir/plots/."""
        plot_dir = Path(output_dir) / 'plots'
        resid_plot_dir = plot_dir / 'residuals'
        plot_dir.mkdir(parents=True, exist_ok=True)
        resid_plot_dir.mkdir(parents=True, exist_ok=True)

        # ── Full marginal covariance (r-propagation + conditional) ───────────
        v_cov_full = v_cov + C_vT   # (n_stars, 5, 5)

        # ── Gaia catalog columns ──────────────────────────────────────────────
        g = self.gaia_df

        def _gc(col, default=np.nan):
            if col in g.columns:
                return pd.to_numeric(g[col], errors='coerce').to_numpy(float)
            return np.full(self.n_stars, default)

        gmag    = _gc('gmag', 20.0)
        ra      = _gc('ra',   0.0)
        dec     = _gc('dec',  0.0)
        bp_rp   = _gc('bp_rp', np.nan)

        # ── PM quantities ─────────────────────────────────────────────────────
        pmra_cfht  = v_mean[:, 2]
        pmdec_cfht = v_mean[:, 3]
        pmra_gaia  = self.v_survey[:, 2]
        pmdec_gaia = self.v_survey[:, 3]
        has_gaia   = self.full_gaia_astrometry   # bool (n_stars,)

        C_pm_gaia  = self.C_survey[:, 2:4, 2:4]
        sig_pmra_gaia  = np.sqrt(np.maximum(C_pm_gaia[:, 0, 0], 0.))
        sig_pmdec_gaia = np.sqrt(np.maximum(C_pm_gaia[:, 1, 1], 0.))
        rho_gaia       = (C_pm_gaia[:, 0, 1]
                          / np.where(sig_pmra_gaia * sig_pmdec_gaia > 0,
                                     sig_pmra_gaia * sig_pmdec_gaia, np.nan))
        sig_pm_gaia = _pm_geom_unc(sig_pmra_gaia, sig_pmdec_gaia, rho_gaia)

        C_pm_cfht  = v_cov_full[:, 2:4, 2:4]
        det_cfht   = np.linalg.det(C_pm_cfht)
        sig_pm_cfht = np.where(det_cfht > 0, det_cfht ** 0.25, np.nan)
        cfht_converged = (sig_pm_cfht < 90)
        sig_pmra_cfht  = np.sqrt(np.maximum(C_pm_cfht[:, 0, 0], 0.))
        sig_pmdec_cfht = np.sqrt(np.maximum(C_pm_cfht[:, 1, 1], 0.))
        rho_cfht       = (C_pm_cfht[:, 0, 1]
                          / np.where(sig_pmra_cfht * sig_pmdec_cfht > 0,
                                     sig_pmra_cfht * sig_pmdec_cfht, np.nan))

        # ── Figure 1: 1:1 PM comparison (top) + PM unc vs mag + improvement ──
        print("  Plotting 1:1 PM comparison + uncertainty vs magnitude...")

        fig = plt.figure(figsize=(13, 11 / 2 * 3), layout='constrained')
        gs  = fig.add_gridspec(3, 2)
        ax_pmra  = fig.add_subplot(gs[0, 0])
        ax_pmdec = fig.add_subplot(gs[0, 1])
        ax_unc   = fig.add_subplot(gs[1, :])
        ax_improve = fig.add_subplot(gs[2, :])

        _gaia_nq = has_gaia   # 5p stars (no QSO exclusion needed for CFHT)
        _gaia_only = _gaia_nq  # all 5p

        for ax, gaia_pm, cfht_pm, sig_g, sig_b, comp in zip(
                [ax_pmra, ax_pmdec],
                [pmra_gaia, pmdec_gaia],
                [pmra_cfht, pmdec_cfht],
                [sig_pmra_gaia, sig_pmdec_gaia],
                [sig_pmra_cfht, sig_pmdec_cfht],
                [r'$\mu_{\alpha*}$', r'$\mu_\delta$']):
            if _gaia_only.any():
                ax.errorbar(gaia_pm[_gaia_only], cfht_pm[_gaia_only],
                            xerr=sig_g[_gaia_only], yerr=sig_b[_gaia_only],
                            fmt='o', ms=3, lw=0.5, alpha=0.5, color='grey',
                            label='Gaia 5p', zorder=2)
            lim = _padded_lim(gaia_pm[_gaia_nq], cfht_pm[_gaia_nq])
            ax.plot(lim, lim, 'k--', lw=1, zorder=4)
            ax.set_xlim(lim); ax.set_ylim(lim)
            ax.set_xlabel(f'{comp} Gaia prior [mas/yr]')
            ax.set_ylabel(f'{comp} CFHT [mas/yr]')
            ax.set_title(f'{comp}: CFHT vs Gaia prior PM')
            ax.set_aspect('equal')
            ax.legend(fontsize=7, loc='upper left')
            _style_ax(ax)

        # Uncertainty vs magnitude panel
        _cfht_gaia_conv = cfht_converged & has_gaia
        ax_unc.scatter(gmag[_gaia_nq], sig_pm_gaia[_gaia_nq],
                       s=6, alpha=0.7, color='#444444', label='Gaia prior', zorder=2)
        if _cfht_gaia_conv.any():
            ax_unc.scatter(gmag[_cfht_gaia_conv], sig_pm_cfht[_cfht_gaia_conv],
                           s=6, alpha=0.85, color='mediumseagreen', label='CFHT', zorder=3)
        _cfht_2p_conv = cfht_converged & (~has_gaia)
        if _cfht_2p_conv.any():
            ax_unc.scatter(gmag[_cfht_2p_conv], sig_pm_cfht[_cfht_2p_conv],
                           s=8, alpha=0.8, color='mediumpurple', marker='s',
                           label='CFHT Gaia 2p', zorder=4)
        ax_unc.set_xlabel('G [mag]')
        ax_unc.set_ylabel(r'$(\det\,C_{\mu})^{1/4}$ [mas/yr]')
        ax_unc.set_title(r'Geometric-mean PM uncertainty $(\det\,C_{\mu})^{1/4}$ vs magnitude')
        ax_unc.legend()
        ax_unc.set_yscale('log')
        xlim = ax_unc.get_xlim()
        _style_ax(ax_unc)

        # Improvement factor panel
        if _gaia_only.any() and _cfht_gaia_conv[_gaia_only].any():
            _imp_m = _gaia_only & _cfht_gaia_conv
            ax_improve.scatter(gmag[_imp_m],
                               sig_pm_gaia[_imp_m] / sig_pm_cfht[_imp_m],
                               s=6, alpha=0.6, color='grey', label='Gaia 5p', zorder=2)
        ax_improve.set_xlabel('G [mag]')
        ax_improve.set_ylabel('PM Improvement Factor')
        ax_improve.set_title('PM uncertainty improvement vs magnitude compared to Gaia prior')
        ax_improve.set_xlim(xlim)
        ax_improve.axhline(1.0, c='k', lw=2, ls='--', zorder=-1e10)
        ax_improve.legend(fontsize=7)
        _style_ax(ax_improve)

        fig.suptitle('Proper motion comparison', fontsize=13)
        _save(fig, plot_dir / 'pm_one_to_one.png')

        # ── Figure 2: PM vector diagrams coloured by geometric-mean uncertainty
        print("  Plotting PM vector diagrams...")

        # Separate 5p (Gaia prior available) and 2p (CFHT-only PMs)
        cfht_5p_conv = cfht_converged & has_gaia      # Gaia 5p stars w/ CFHT posteriors
        cfht_2p_conv = cfht_converged & ~has_gaia     # Gaia 2p stars w/ CFHT posteriors

        gaia_pmra_h  = pmra_gaia[has_gaia]
        gaia_pmdec_h = pmdec_gaia[has_gaia]
        cfht_pmra_5p = pmra_cfht[cfht_5p_conv]
        cfht_pmdec_5p = pmdec_cfht[cfht_5p_conv]
        cfht_pmra_2p = pmra_cfht[cfht_2p_conv]
        cfht_pmdec_2p = pmdec_cfht[cfht_2p_conv]

        full_xlim = _padded_lim(gaia_pmra_h)
        full_ylim = _padded_lim(gaia_pmdec_h)
        zoom_xcen = np.nanmedian(gaia_pmra_h)
        zoom_ycen = np.nanmedian(gaia_pmdec_h)
        zoom_xhw  = max(np.abs(np.nanpercentile(gaia_pmra_h,  [16, 84]) - zoom_xcen))
        zoom_yhw  = max(np.abs(np.nanpercentile(gaia_pmdec_h, [16, 84]) - zoom_ycen))
        zoom_hw   = max(zoom_xhw, zoom_yhw) * 1.15
        zoom_xlim = (zoom_xcen - zoom_hw, zoom_xcen + zoom_hw)
        zoom_ylim = (zoom_ycen - zoom_hw, zoom_ycen + zoom_hw)

        c_gaia = sig_pm_gaia[has_gaia]
        c_cfht_5p = sig_pm_cfht[cfht_5p_conv]
        c_cfht_2p = sig_pm_cfht[cfht_2p_conv]
        all_unc = np.concatenate([c_gaia[np.isfinite(c_gaia)],
                                  c_cfht_5p[np.isfinite(c_cfht_5p)],
                                  c_cfht_2p[np.isfinite(c_cfht_2p)]])
        vmin_u = max(float(np.nanpercentile(all_unc, 2)), 1e-6)
        vmax_u = float(np.nanpercentile(all_unc, 98))
        norm_unc = mcolors.LogNorm(vmin=vmin_u, vmax=vmax_u)
        cmap_unc = 'plasma'

        fig, axes = plt.subplots(2, 2, figsize=(13, 12), layout='constrained')
        sc_last = None
        for row, xlim, ylim, suffix in zip(
                [0, 1],
                [full_xlim, zoom_xlim],
                [full_ylim, zoom_ylim],
                ['full range', 'zoom (68% CI)']):
            # Column 0: Gaia
            ax = axes[row, 0]
            sc = ax.scatter(gaia_pmra_h, gaia_pmdec_h, c=c_gaia, s=6,
                            norm=norm_unc, cmap=cmap_unc, alpha=0.8, zorder=2)
            ax.axhline(0, c='k', lw=1, ls='--', zorder=1e10)
            ax.axvline(0, c='k', lw=1, ls='--', zorder=1e10)
            ax.set_xlim(xlim); ax.set_ylim(ylim)
            ax.set_xlabel(r'$\mu_{\alpha*}$ [mas/yr]')
            ax.set_ylabel(r'$\mu_\delta$ [mas/yr]')
            ax.set_title(f'Gaia — {suffix}')
            ax.set_aspect('equal')
            _style_ax(ax)
            sc_last = sc

            # Column 1: CFHT (5p + 2p)
            ax = axes[row, 1]
            if cfht_5p_conv.any():
                ax.scatter(cfht_pmra_5p, cfht_pmdec_5p, c=c_cfht_5p, s=6,
                          norm=norm_unc, cmap=cmap_unc, alpha=0.8, zorder=2,
                          label='Gaia 5p')
            if cfht_2p_conv.any():
                sc = ax.scatter(cfht_pmra_2p, cfht_pmdec_2p, c=c_cfht_2p, s=8,
                               marker='s', norm=norm_unc, cmap=cmap_unc, alpha=0.65,
                               zorder=2, label='Gaia 2p')
            ax.axhline(0, c='k', lw=1, ls='--', zorder=1e10)
            ax.axvline(0, c='k', lw=1, ls='--', zorder=1e10)
            ax.set_xlim(xlim); ax.set_ylim(ylim)
            ax.set_xlabel(r'$\mu_{\alpha*}$ [mas/yr]')
            ax.set_ylabel(r'$\mu_\delta$ [mas/yr]')
            ax.set_title(f'CFHT — {suffix}')
            ax.set_aspect('equal')
            if row == 0:
                ax.legend(fontsize=7, loc='upper left')
            _style_ax(ax)
            sc_last = sc

        cbar = fig.colorbar(sc_last, ax=axes, shrink=0.6, pad=0.02, aspect=30)
        cbar.set_label(r'$(\det\,C_{\mu})^{1/4}$ [mas/yr]')
        fig.suptitle('PM vector diagrams coloured by geometric-mean uncertainty', fontsize=13)
        _save(fig, plot_dir / 'pm_vector_diagram.png')

        # ── Figure 2b: PM vector diagrams with covariance error bars ─────────
        print("  Plotting PM vector diagrams with error bars...")

        C_pm_gaia_h = self.C_survey[has_gaia, 2:4, 2:4]
        C_pm_cfht_5p_h = C_pm_cfht[cfht_5p_conv]
        C_pm_cfht_2p_h = C_pm_cfht[cfht_2p_conv]

        fig, axes = plt.subplots(2, 2, figsize=(13, 12), layout='constrained')
        sc_last = None
        for row, xlim, ylim, suffix in zip(
                [0, 1],
                [full_xlim, zoom_xlim],
                [full_ylim, zoom_ylim],
                ['full range', 'zoom (68% CI)']):
            # Column 0: Gaia with error bars
            ax = axes[row, 0]
            _pm_error_bars(ax, gaia_pmra_h, gaia_pmdec_h, C_pm_gaia_h)
            sc = ax.scatter(gaia_pmra_h, gaia_pmdec_h, c=c_gaia, s=6,
                            norm=norm_unc, cmap=cmap_unc, alpha=0.8, zorder=2)
            ax.axhline(0, c='k', lw=1, ls='--', zorder=1e10)
            ax.axvline(0, c='k', lw=1, ls='--', zorder=1e10)
            ax.set_xlim(xlim); ax.set_ylim(ylim)
            ax.set_xlabel(r'$\mu_{\alpha*}$ [mas/yr]')
            ax.set_ylabel(r'$\mu_\delta$ [mas/yr]')
            ax.set_title(f'Gaia — {suffix}')
            ax.set_aspect('equal')
            _style_ax(ax)
            sc_last = sc

            # Column 1: CFHT (5p + 2p) with error bars
            ax = axes[row, 1]
            if cfht_5p_conv.any():
                _pm_error_bars(ax, cfht_pmra_5p, cfht_pmdec_5p, C_pm_cfht_5p_h)
                ax.scatter(cfht_pmra_5p, cfht_pmdec_5p, c=c_cfht_5p, s=6,
                          norm=norm_unc, cmap=cmap_unc, alpha=0.8, zorder=2,
                          label='Gaia 5p')
            if cfht_2p_conv.any():
                _pm_error_bars(ax, cfht_pmra_2p, cfht_pmdec_2p, C_pm_cfht_2p_h)
                sc = ax.scatter(cfht_pmra_2p, cfht_pmdec_2p, c=c_cfht_2p, s=8,
                               marker='s', norm=norm_unc, cmap=cmap_unc, alpha=0.65,
                               zorder=2, label='Gaia 2p')
            ax.axhline(0, c='k', lw=1, ls='--', zorder=1e10)
            ax.axvline(0, c='k', lw=1, ls='--', zorder=1e10)
            ax.set_xlim(xlim); ax.set_ylim(ylim)
            ax.set_xlabel(r'$\mu_{\alpha*}$ [mas/yr]')
            ax.set_ylabel(r'$\mu_\delta$ [mas/yr]')
            ax.set_title(f'CFHT — {suffix}')
            ax.set_aspect('equal')
            if row == 0:
                ax.legend(fontsize=7, loc='upper left')
            _style_ax(ax)
            sc_last = sc

        cbar = fig.colorbar(sc_last, ax=axes, shrink=0.6, pad=0.02, aspect=30)
        cbar.set_label(r'$(\det\,C_{\mu})^{1/4}$ [mas/yr]')
        fig.suptitle(
            'PM vector diagrams with 1σ principal-axis error bars\n'
            r'(coloured by $(\det\,C_{\mu})^{1/4}$)', fontsize=13)
        _save(fig, plot_dir / 'pm_vector_diagram_errorbars.png')

        # ── Figure 2c: CFHT PM coloured by detector position ─────────────────
        print("  Plotting CFHT PM vector diagram coloured by detector position...")

        # Accumulate xi_s/eta_s per star (average across images for multi-visit)
        xi_sum  = np.zeros(self.n_stars)
        eta_sum = np.zeros(self.n_stars)
        det_cnt = np.zeros(self.n_stars, dtype=int)
        for img in self.image_names:
            rd = self._img_data.get(img)
            if rd is None:
                continue
            sidx_img = rd['sidx']
            xi_sum[sidx_img]  += rd['X_mat'][:, 0, 0]
            eta_sum[sidx_img] += rd['X_mat'][:, 0, 1]
            det_cnt[sidx_img] += 1

        obs_mask = det_cnt > 0
        xi_star_all  = np.where(obs_mask, xi_sum  / np.maximum(det_cnt, 1), np.nan)
        eta_star_all = np.where(obs_mask, eta_sum / np.maximum(det_cnt, 1), np.nan)

        # Accumulate CFHT PMs (both 5p and 2p)
        all_cfht_pmra = np.concatenate([cfht_pmra_5p, cfht_pmra_2p]) if cfht_5p_conv.any() or cfht_2p_conv.any() else np.array([])
        all_cfht_pmdec = np.concatenate([cfht_pmdec_5p, cfht_pmdec_2p]) if cfht_5p_conv.any() or cfht_2p_conv.any() else np.array([])

        cfht_full_xlim = _padded_lim(all_cfht_pmra) if len(all_cfht_pmra) > 0 else (0, 1)
        cfht_full_ylim = _padded_lim(all_cfht_pmdec) if len(all_cfht_pmdec) > 0 else (0, 1)
        _bx_cen = np.nanmedian(all_cfht_pmra) if len(all_cfht_pmra) > 0 else 0
        _by_cen = np.nanmedian(all_cfht_pmdec) if len(all_cfht_pmdec) > 0 else 0
        _bx_hw  = max(np.abs(np.nanpercentile(all_cfht_pmra,  [16, 84]) - _bx_cen)) if len(all_cfht_pmra) > 0 else 1
        _by_hw  = max(np.abs(np.nanpercentile(all_cfht_pmdec, [16, 84]) - _by_cen)) if len(all_cfht_pmdec) > 0 else 1
        _b_hw   = max(_bx_hw, _by_hw) * 1.15
        cfht_zoom_xlim = (_bx_cen - _b_hw, _bx_cen + _b_hw)
        cfht_zoom_ylim = (_by_cen - _b_hw, _by_cen + _b_hw)

        def _lin_norm(vals):
            fin = vals[np.isfinite(vals)]
            if len(fin) < 2:
                return mcolors.Normalize(vmin=0, vmax=1)
            vlo, vhi = np.nanpercentile(fin, [2, 98])
            return mcolors.Normalize(vmin=vlo, vmax=vhi)

        xi_star_5p  = xi_star_all[cfht_5p_conv]
        eta_star_5p = eta_star_all[cfht_5p_conv]
        xi_star_2p  = xi_star_all[cfht_2p_conv]
        eta_star_2p = eta_star_all[cfht_2p_conv]

        norm_xi  = _lin_norm(np.concatenate([xi_star_5p, xi_star_2p]) if cfht_5p_conv.any() or cfht_2p_conv.any() else np.array([]))
        norm_eta = _lin_norm(np.concatenate([eta_star_5p, eta_star_2p]) if cfht_5p_conv.any() or cfht_2p_conv.any() else np.array([]))

        fig, axes = plt.subplots(2, 2, figsize=(13, 12), layout='constrained')
        sc_xi = sc_eta = None
        for row, xlim, ylim, row_label in zip(
                [0, 1],
                [cfht_full_xlim, cfht_zoom_xlim],
                [cfht_full_ylim, cfht_zoom_ylim],
                ['full range', 'zoom (68% CI)']):
            for col, xi_5p, eta_5p, xi_2p, eta_2p, pmra_5p, pmdec_5p, pmra_2p, pmdec_2p, norm_c, coord_label in zip(
                    [0, 1],
                    [xi_star_5p, xi_star_5p],
                    [eta_star_5p, eta_star_5p],
                    [xi_star_2p, xi_star_2p],
                    [eta_star_2p, eta_star_2p],
                    [cfht_pmra_5p, cfht_pmra_5p],
                    [cfht_pmdec_5p, cfht_pmdec_5p],
                    [cfht_pmra_2p, cfht_pmra_2p],
                    [cfht_pmdec_2p, cfht_pmdec_2p],
                    [norm_xi, norm_eta],
                    [r'$\xi_s$ [mas]', r'$\eta_s$ [mas]']):
                ax = axes[row, col]
                if cfht_5p_conv.any():
                    ax.scatter(pmra_5p, pmdec_5p, c=xi_5p if col == 0 else eta_5p, s=6,
                              norm=norm_c, cmap='plasma', alpha=0.8, zorder=2, label='Gaia 5p')
                if cfht_2p_conv.any():
                    sc = ax.scatter(pmra_2p, pmdec_2p, c=xi_2p if col == 0 else eta_2p, s=8,
                                   marker='s', norm=norm_c, cmap='plasma', alpha=0.65,
                                   zorder=2, label='Gaia 2p')
                ax.axhline(0, c='k', lw=1, ls='--', zorder=1e10)
                ax.axvline(0, c='k', lw=1, ls='--', zorder=1e10)
                ax.set_xlim(xlim); ax.set_ylim(ylim)
                ax.set_xlabel(r'$\mu_{\alpha*}$ [mas/yr]')
                ax.set_ylabel(r'$\mu_\delta$ [mas/yr]')
                ax.set_title(f'CFHT — {row_label}  (colour: {coord_label})')
                ax.set_aspect('equal')
                if row == 0:
                    ax.legend(fontsize=7, loc='upper left')
                _style_ax(ax)
                if row == 0 and col == 0:
                    sc_xi = sc if cfht_2p_conv.any() else (ax.collections[-1] if cfht_5p_conv.any() else None)
                if row == 0 and col == 1:
                    sc_eta = sc if cfht_2p_conv.any() else (ax.collections[-1] if cfht_5p_conv.any() else None)

        if sc_xi is not None:
            cbar_xi = fig.colorbar(sc_xi, ax=axes[:, 0], shrink=0.6, pad=0.02, aspect=30)
            cbar_xi.set_label(r'$\xi_s$ [mas]')
        if sc_eta is not None:
            cbar_eta = fig.colorbar(sc_eta, ax=axes[:, 1], shrink=0.6, pad=0.02, aspect=30)
            cbar_eta.set_label(r'$\eta_s$ [mas]')
        fig.suptitle('CFHT proper motions coloured by tangent-plane source position', fontsize=13)
        _save(fig, plot_dir / 'pm_vector_diagram_detector_pos.png')

        # ── Figure 3: chi2 distributions (3-panel) ────────────────────────────
        print("  Plotting chi2 distributions...")
        _plot_chi2_distributions_cfht(self, r_hat, v_hat, plot_dir)

        # ── Figure 4: sky map + CMD ───────────────────────────────────────────
        print("  Plotting sky distribution and colour-magnitude diagrams...")
        pm_size = np.sqrt(pmra_cfht ** 2 + pmdec_cfht ** 2)
        pm_unc  = np.sqrt(sig_pmra_cfht ** 2 + sig_pmdec_cfht ** 2)
        ok = cfht_converged & np.isfinite(gmag) & np.isfinite(pm_size)
        is_2p = ~(self.gaia_5p | self.gaia_6p)  # 2p stars (no Gaia 5p/6p astrometry)
        _plot_sky_and_cmd_cfht(ra, dec, gmag, bp_rp, pm_size, pm_unc, ok, plot_dir,
                               is_member=is_2p)  # mark 2p stars

        # ── Figure 5: per-image residual maps (3×2) ───────────────────────────
        if not plot_residuals:
            print(f"  All plots saved to {plot_dir}/")
            return
        print("  Plotting per-image residuals...")

        resid_dict = self.compute_residuals(r_hat, v_hat, C_r=C_r, C_vT=C_vT)

        for img in sorted(resid_dict.keys()):
            rd  = resid_dict[img]
            use = rd['use']
            if use.sum() == 0:
                continue

            sidx  = rd['sidx']
            xi_s  = rd['xi_s']
            eta_s = rd['eta_s']
            rx    = rd['resid_xi']
            ry    = rd['resid_eta']
            sx    = rd['sigma_xi']
            sy    = rd['sigma_eta']

            # sigma-normalised residuals
            sr_x = np.where(sx > 0, rx / sx, np.nan)
            sr_y = np.where(sy > 0, ry / sy, np.nan)

            pmra_img  = pmra_cfht[sidx]
            pmdec_img = pmdec_cfht[sidx]

            use_c = use & cfht_converged[sidx]

            fig, axes = plt.subplots(3, 2, figsize=(13, 15), layout='constrained')

            # Row 0: xi/eta residuals [mas]
            for ax, res_mas, comp in zip(axes[0], [rx, ry], ['ξ', 'η']):
                vmax = np.nanpercentile(np.abs(res_mas[use]), 95)
                sc = ax.scatter(xi_s[use], eta_s[use], c=res_mas[use],
                                s=10, cmap='RdYlBu_r', vmin=-vmax, vmax=vmax,
                                alpha=0.8, zorder=2)
                ax.scatter(xi_s[~use], eta_s[~use], c='0.7', s=5, alpha=0.3, zorder=1)
                fig.colorbar(sc, ax=ax, label=f'residual {comp} [mas]')
                ax.set_xlabel(r'$\xi_s$ [mas]')
                ax.set_ylabel(r'$\eta_s$ [mas]')
                ax.set_title(f'{img}  residual {comp}  (n={use.sum()})')
                ax.set_aspect('equal')
                _style_ax(ax)

            # Row 1: sigma-normalised residuals
            for ax, sr, comp in zip(axes[1], [sr_x, sr_y], ['ξ', 'η']):
                finite = np.isfinite(sr[use])
                vmax_s = np.nanpercentile(np.abs(sr[use][finite]), 95) if finite.any() else 3.
                sc = ax.scatter(xi_s[use], eta_s[use], c=sr[use],
                                s=10, cmap='RdYlBu_r', vmin=-vmax_s, vmax=vmax_s,
                                alpha=0.8, zorder=2)
                ax.scatter(xi_s[~use], eta_s[~use], c='0.7', s=5, alpha=0.3, zorder=1)
                fig.colorbar(sc, ax=ax, label=f'residual {comp} / σ [σ]')
                ax.set_xlabel(r'$\xi_s$ [mas]')
                ax.set_ylabel(r'$\eta_s$ [mas]')
                rms_sr = np.nanstd(sr[use]) if use.any() else np.nan
                ax.set_title(f'{img}  σ-residual {comp}  (RMS = {rms_sr:.2f} σ)')
                ax.set_aspect('equal')
                _style_ax(ax)

            # Row 2: CFHT PM on detector
            for ax, pm_vals, comp_tex in zip(
                    axes[2],
                    [pmra_img, pmdec_img],
                    [r'$\mu_{\alpha*}$', r'$\mu_\delta$']):
                pm_use = pm_vals[use_c]
                if len(pm_use) > 0 and np.isfinite(pm_use).any():
                    p16, p84 = np.nanpercentile(pm_use, [16, 84])
                else:
                    p16, p84 = -5, 5
                sc = ax.scatter(xi_s[use_c], eta_s[use_c], c=pm_vals[use_c],
                                s=10, cmap='viridis', vmin=p16, vmax=p84,
                                alpha=0.8, zorder=2)
                fig.colorbar(sc, ax=ax, label=f'{comp_tex} CFHT [mas/yr]')
                ax.set_xlabel(r'$\xi_s$ [mas]')
                ax.set_ylabel(r'$\eta_s$ [mas]')
                ax.set_title(f'{img}  {comp_tex} CFHT  '
                             f'(clim: [{p16:.2f}, {p84:.2f}] mas/yr)')
                ax.set_aspect('equal')
                _style_ax(ax)

            fig.suptitle(f'CFHT detector residuals & proper motions — {img}', fontsize=12)
            _save(fig, resid_plot_dir / f'residuals_{img}.png')

        print(f"  All plots saved to {plot_dir}/")


# ── Plot helper functions (mirror bp3m/pipeline/plot_results.py) ─────────────

def _pm_geom_unc(sig_pmra, sig_pmdec, rho):
    """Geometric-mean PM uncertainty: (det C_pm)^(1/4)."""
    rho = np.clip(np.nan_to_num(rho), -0.9999, 0.9999)
    det = sig_pmra ** 2 * sig_pmdec ** 2 * (1.0 - rho ** 2)
    return np.where((sig_pmra > 0) & (sig_pmdec > 0), det ** 0.25, np.nan)


def _pm_error_bars(ax, pmra, pmdec, C_pm, color='gray', alpha=0.18, lw=0.6):
    """Draw 1σ principal-axis error bars for each point in a PM vector diagram."""
    eigvals, eigvecs = np.linalg.eigh(C_pm)
    half_axes = np.sqrt(np.maximum(eigvals, 0.))
    centers = np.stack([pmra, pmdec], axis=1)
    delta   = eigvecs * half_axes[:, np.newaxis, :]
    segs = np.concatenate([
        np.stack([centers - delta[:, :, 0], centers + delta[:, :, 0]], axis=1),
        np.stack([centers - delta[:, :, 1], centers + delta[:, :, 1]], axis=1),
    ], axis=0)
    lc = LineCollection(segs, colors=color, alpha=alpha, linewidths=lw, zorder=1)
    ax.add_collection(lc)


def _padded_lim(*arrays, pad=0.04):
    """Return (lo, hi) spanning all values in *arrays with a fractional pad."""
    lo = min(np.nanmin(a) for a in arrays)
    hi = max(np.nanmax(a) for a in arrays)
    margin = (hi - lo) * pad
    return lo - margin, hi + margin


def _style_ax(ax):
    """Apply consistent grid + minor-tick style."""
    ax.minorticks_on()
    ax.grid(True, which='major', linestyle='-',  linewidth=0.5, alpha=0.6)
    ax.grid(True, which='minor', linestyle=':',  linewidth=0.3, alpha=0.4)
    ax.tick_params(which='both', direction='in', top=True, right=True)


def _save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'    Saved: {path}')


def _plot_chi2_distributions_cfht(solver, r_hat, v_hat, plot_dir):
    """Three-panel diagnostic for the CFHT-only chi2 per star per image."""
    from scipy.stats import chi2 as chi2_dist_mod

    resid_cfht = solver.compute_residuals(r_hat, v_hat)

    per_img_chi2  = {}
    per_img_all   = {}
    per_img_alpha = {}
    _MEDIAN_CHI2_2 = 2.0 * np.log(2.0)   # median of chi2(2)

    for img, rd in resid_cfht.items():
        use    = solver._img_data[img]['use_for_fit']
        chi2_v = rd['sigma_resid'] ** 2
        per_img_all[img]  = chi2_v
        per_img_chi2[img] = chi2_v[use]
        med = np.median(chi2_v[use]) if use.sum() >= 2 else np.nan
        per_img_alpha[img] = float(max(1.0, np.sqrt(med / _MEDIAN_CHI2_2)))

    all_accepted = np.concatenate(list(per_img_chi2.values()))
    all_vals     = np.concatenate(list(per_img_all.values()))

    thresholds = {
        '0.99':   chi2_dist_mod.ppf(0.99,   df=2),
        '0.999':  chi2_dist_mod.ppf(0.999,  df=2),
        '0.9999': chi2_dist_mod.ppf(0.9999, df=2),
    }
    thresh_colors = {'0.99': 'royalblue', '0.999': 'darkorange', '0.9999': 'crimson'}

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('CFHT-only chi2 distributions at convergence', fontsize=13)

    # Panel 1: histogram vs chi2(2) theory
    ax = axes[0]
    clip = np.percentile(all_accepted, 99.5)
    bins = np.linspace(0, max(clip, 20), 80)
    ax.hist(all_accepted, bins=bins, density=True, color='steelblue',
            alpha=0.6, label='accepted stars')
    xx = np.linspace(0.01, bins[-1], 400)
    ax.plot(xx, chi2_dist_mod.pdf(xx, df=2), 'k-', lw=1.5, label='χ²(2) theory')
    for label, thr in thresholds.items():
        ax.axvline(thr, color=thresh_colors[label], lw=1.2, ls='--',
                   label=f'q={label}  ({thr:.1f})')
    ax.set_xlabel('σ_resid² (CFHT-only chi2)')
    ax.set_ylabel('Density')
    ax.set_title('Distribution (accepted stars)')
    ax.legend(fontsize=8)
    ax.set_xlim(0, bins[-1])

    # Panel 2: CDF with surviving fractions
    ax = axes[1]
    sorted_chi2 = np.sort(all_accepted)
    cdf = np.arange(1, len(sorted_chi2) + 1) / len(sorted_chi2)
    ax.plot(sorted_chi2, cdf, color='steelblue', lw=1.5)
    ax.plot(np.sort(all_vals), np.arange(1, len(all_vals) + 1) / len(all_vals),
            color='gray', lw=1, ls=':', alpha=0.7, label='all (incl. excluded)')
    for label, thr in thresholds.items():
        frac = float((all_accepted < thr).mean())
        ax.axvline(thr, color=thresh_colors[label], lw=1.2, ls='--',
                   label=f'q={label}: {100*frac:.1f}% survive')
    ax.set_xlabel('σ_resid² threshold')
    ax.set_ylabel('Cumulative fraction')
    ax.set_title('CDF — surviving fraction vs. threshold')
    ax.legend(fontsize=8)
    ax.set_xlim(0, max(thresholds['0.9999'] * 1.3, np.percentile(all_accepted, 98)))
    ax.set_ylim(0, 1)

    # Panel 3: per-image median chi2 bar chart
    ax = axes[2]
    img_names = list(per_img_chi2.keys())
    medians   = [np.median(per_img_chi2[im]) for im in img_names]
    alphas    = [per_img_alpha[im] for im in img_names]
    order   = np.argsort(medians)[::-1]
    names_s = [img_names[i] for i in order]
    meds_s  = [medians[i]   for i in order]
    alps_s  = [alphas[i]    for i in order]
    y    = np.arange(len(names_s))
    bar_h = max(0.3, min(0.8, 12.0 / max(len(names_s), 1)))
    bars = ax.barh(y, meds_s, height=bar_h, color='steelblue', alpha=0.7,
                   label='median chi2')
    for bar, alp in zip(bars, alps_s):
        bar.set_facecolor('tomato' if alp > 2 else 'steelblue')
    for i, (med, alp) in enumerate(zip(meds_s, alps_s)):
        ax.text(med + 0.05, i, f'α={alp:.2f}', va='center', fontsize=6)
    for label, thr in thresholds.items():
        ax.axvline(thr, color=thresh_colors[label], lw=1.0, ls='--', alpha=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(names_s, fontsize=max(5, min(8, 200 // max(len(names_s), 1))))
    ax.set_xlabel('Median σ_resid² (CFHT-only chi2, accepted stars)')
    ax.set_title('Per-image: median chi2 & alpha\n(red = α > 2)')
    finite_meds = [m for m in meds_s if np.isfinite(m)]
    xlim_right = max(max(finite_meds) * 1.25 if finite_meds else 0,
                     thresholds['0.999'] * 1.1)
    ax.set_xlim(0, xlim_right)
    ax.legend(fontsize=8)

    plt.tight_layout()
    _save(fig, plot_dir / 'chi2_distributions.png')


def _plot_sky_and_cmd_cfht(ra, dec, gmag, bp_rp, pm_size, pm_unc, ok, plot_dir,
                            is_member=None, fname='sky_cmd_pm.png',
                            color_label='Gaia BP − RP (mag)', mag_label='Gaia G (mag)'):
    """Three panels: sky map coloured by |PM|, CMD coloured by |PM|, CMD coloured by σ_PM.
    is_member marks 2p Gaia stars (None to skip, bool array to mark with squares)."""
    pm_vals  = pm_size[ok & (pm_size > 0)]
    unc_vals = pm_unc[ok & (pm_unc > 0)]
    if len(pm_vals) < 2 or len(unc_vals) < 2:
        return
    vmin_pm  = float(np.nanpercentile(pm_vals,  1))
    vmax_pm  = float(np.nanpercentile(pm_vals, 99))
    vmin_unc = float(np.nanpercentile(unc_vals,  1))
    vmax_unc = float(np.nanpercentile(unc_vals, 99))
    norm_pm  = mcolors.LogNorm(vmin=max(vmin_pm,  1e-3), vmax=vmax_pm)
    norm_unc = mcolors.LogNorm(vmin=max(vmin_unc, 1e-3), vmax=vmax_unc)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), layout='constrained')

    # ── Sky panel ────────────────────────────────────────────────────────────
    ax = axes[0]
    ok_sky = ok
    sc = None
    if is_member is not None:
        is_mem_sky = is_member[ok_sky]
        if (~is_mem_sky).any():
            sc = ax.scatter(ra[ok_sky][~is_mem_sky], dec[ok_sky][~is_mem_sky],
                           c=pm_size[ok_sky][~is_mem_sky], s=6,
                           norm=norm_pm, cmap='plasma', alpha=0.8, zorder=2,
                           linewidths=0, rasterized=True, label='Gaia 5p/6p')
        if is_mem_sky.any():
            sc = ax.scatter(ra[ok_sky][is_mem_sky], dec[ok_sky][is_mem_sky],
                           c=pm_size[ok_sky][is_mem_sky], s=8, marker='s',
                           norm=norm_pm, cmap='plasma', alpha=0.65, zorder=2,
                           linewidths=0, rasterized=True, label='Gaia 2p')
    else:
        sc = ax.scatter(ra[ok_sky], dec[ok_sky], c=pm_size[ok_sky], s=6,
                       norm=norm_pm, cmap='plasma', alpha=0.8, zorder=2,
                       linewidths=0, rasterized=True)
    if sc is not None:
        plt.colorbar(sc, ax=ax, label='|PM| (mas/yr)')
    ax.set_xlabel('R.A. (deg)')
    ax.set_ylabel('Dec. (deg)')
    ax.set_title('Sky distribution  (colour = |PM|)')
    ax.invert_xaxis()
    if is_member is not None:
        ax.legend(fontsize=7, loc='upper right')
    _style_ax(ax)

    # ── CMD panel 1: PM size ─────────────────────────────────────────────────
    ax = axes[1]
    has_cmd = ok & np.isfinite(bp_rp)
    sc = None
    if has_cmd.any():
        if is_member is not None:
            is_mem_cmd = is_member[has_cmd]
            if (~is_mem_cmd).any():
                sc = ax.scatter(bp_rp[has_cmd][~is_mem_cmd], gmag[has_cmd][~is_mem_cmd],
                               c=pm_size[has_cmd][~is_mem_cmd], s=6,
                               norm=norm_pm, cmap='plasma', alpha=0.8, zorder=2,
                               linewidths=0, rasterized=True, label='Gaia 5p/6p')
            if is_mem_cmd.any():
                sc = ax.scatter(bp_rp[has_cmd][is_mem_cmd], gmag[has_cmd][is_mem_cmd],
                               c=pm_size[has_cmd][is_mem_cmd], s=8, marker='s',
                               norm=norm_pm, cmap='plasma', alpha=0.65, zorder=2,
                               linewidths=0, rasterized=True, label='Gaia 2p')
        else:
            sc = ax.scatter(bp_rp[has_cmd], gmag[has_cmd], c=pm_size[has_cmd], s=6,
                           norm=norm_pm, cmap='plasma', alpha=0.8, zorder=2,
                           linewidths=0, rasterized=True)
        if sc is not None:
            plt.colorbar(sc, ax=ax, label='|PM| (mas/yr)')
    ax.set_xlabel(color_label)
    ax.set_ylabel(mag_label)
    ax.set_title('CMD  (colour = |PM|)')
    ax.invert_yaxis()
    if is_member is not None and has_cmd.any():
        ax.legend(fontsize=7, loc='upper right')
    _style_ax(ax)

    # ── CMD panel 2: PM uncertainty ──────────────────────────────────────────
    ax = axes[2]
    sc = None
    if has_cmd.any():
        if is_member is not None:
            is_mem_cmd = is_member[has_cmd]
            if (~is_mem_cmd).any():
                sc = ax.scatter(bp_rp[has_cmd][~is_mem_cmd], gmag[has_cmd][~is_mem_cmd],
                               c=pm_unc[has_cmd][~is_mem_cmd], s=6,
                               norm=norm_unc, cmap='viridis', alpha=0.8, zorder=2,
                               linewidths=0, rasterized=True, label='Gaia 5p/6p')
            if is_mem_cmd.any():
                sc = ax.scatter(bp_rp[has_cmd][is_mem_cmd], gmag[has_cmd][is_mem_cmd],
                               c=pm_unc[has_cmd][is_mem_cmd], s=8, marker='s',
                               norm=norm_unc, cmap='viridis', alpha=0.65, zorder=2,
                               linewidths=0, rasterized=True, label='Gaia 2p')
        else:
            sc = ax.scatter(bp_rp[has_cmd], gmag[has_cmd], c=pm_unc[has_cmd], s=6,
                           norm=norm_unc, cmap='viridis', alpha=0.8, zorder=2,
                           linewidths=0, rasterized=True)
        if sc is not None:
            plt.colorbar(sc, ax=ax, label='σ_PM (mas/yr)')
    ax.set_xlabel(color_label)
    ax.set_ylabel(mag_label)
    ax.set_title('CMD  (colour = σ_PM)')
    ax.invert_yaxis()
    if is_member is not None and has_cmd.any():
        ax.legend(fontsize=7, loc='upper right')
    _style_ax(ax)

    _save(fig, plot_dir / fname)


# ── Data loading helpers ─────────────────────────────────────────────────────

def _load_gaia_catalog(expnum, xmatch_root=XMATCH_ROOT):
    """Load and return the Gaia catalog CSV for this exposure."""
    gaia_dir = xmatch_root / f'cfht_{expnum}' / 'Gaia'
    csvs = list(gaia_dir.glob('*_gaia.csv'))
    if not csvs:
        raise FileNotFoundError(f"No Gaia catalog CSV in {gaia_dir}")
    gaia_df = pd.read_csv(csvs[0])
    # Rename Gaia columns to match bp3m conventions
    rename = {
        'source_id': 'gaia_source_id',
        'gmag': 'gmag',
    }
    gaia_df = gaia_df.rename(columns={k: v for k, v in rename.items() if k in gaia_df.columns})
    # Ensure gaia_source_id is int64
    gaia_df['gaia_source_id'] = gaia_df['gaia_source_id'].astype('int64')
    # Add 'gmag' alias if needed
    if 'gmag' not in gaia_df.columns and 'phot_g_mean_flux' in gaia_df.columns:
        # already computed in CSV as 'gmag'
        pass
    return gaia_df


def _load_xmatch(expnum, xmatch_root=XMATCH_ROOT):
    """Load all_matched_gaia.csv for this exposure."""
    csv = xmatch_root / f'cfht_{expnum}' / 'xmatch' / 'all_matched_gaia.csv'
    if not csv.exists():
        raise FileNotFoundError(f"Missing xmatch CSV: {csv}")
    df = pd.read_csv(csv)
    df['gaia_source_id'] = df['gaia_source_id'].astype('int64')
    return df


def _load_transformations(expnum, xmatch_root=XMATCH_ROOT):
    """Load and pivot all_transformations.csv for this exposure."""
    csv = xmatch_root / f'cfht_{expnum}' / 'xmatch' / 'all_transformations.csv'
    if not csv.exists():
        raise FileNotFoundError(f"Missing transformations CSV: {csv}")
    trans = pd.read_csv(csv)
    # Drop rows where parameter == 'ext' to avoid collision when pivoting
    trans = trans[trans['parameter'] != 'ext']
    wide = (trans.pivot_table(index='ext', columns='parameter', values='value', aggfunc='first')
            .reset_index())
    wide.columns.name = None
    wide['ext'] = wide['ext'].astype(int)
    return wide


# ── Per-detector processor ───────────────────────────────────────────────────

def process_detector(expnum, ext, matched_df, trans_wide, gaia_df,
                     xmatch_root=XMATCH_ROOT,
                     results_root=RESULTS_ROOT,
                     sigma_rot_deg=None, sigma_scale=None,
                     sigma_skew=None, sigma_pointing=None,
                     n_iter=20, clip_sigma=4.5,
                     plot=False,
                     verbose=True):
    """
    Run the full bp3m-style solver for one detector.

    Parameters
    ----------
    expnum, ext   : int   exposure number and detector extension
    matched_df    : DataFrame  rows from all_matched_gaia.csv for this ext
    trans_wide    : DataFrame  wide-format transformations CSV (one row per ext)
    gaia_df       : DataFrame  full Gaia catalog (all stars in field)
    """
    n_match = len(matched_df)
    if n_match < 6:
        print(f"  [{expnum} ext{ext:02d}] only {n_match} matches — skip")
        return None

    # Initial alignment parameters from cross-match
    trow = trans_wide[trans_wide['ext'] == ext]
    if len(trow) == 0:
        print(f"  [{expnum} ext{ext:02d}] no transformation row — skip")
        return None
    trow = trow.iloc[0]

    A0   = float(trow.get('A',    1.0))
    B0   = float(trow.get('B',    0.0))
    C0   = float(trow.get('C',    0.0))
    D0   = float(trow.get('D',    1.0))
    ra0  = float(trow.get('ra0',  0.0))
    dec0 = float(trow.get('dec0', 0.0))
    mjd  = float(trow.get('mjd',  0.0))

    # dx0/dy0 from pivot-point formula (all coords in mas in gnomonic frame)
    xs_o = float(trow.get('xs_o', 0.0))
    ys_o = float(trow.get('ys_o', 0.0))
    xt_o = float(trow.get('xt_o', 0.0))
    yt_o = float(trow.get('yt_o', 0.0))
    dx0  = xt_o - A0*xs_o - B0*ys_o
    dy0  = yt_o - C0*xs_o - D0*ys_o

    # Build star catalog: union of all Gaia IDs in this detector
    ids_in_match = set(matched_df['gaia_source_id'].astype('int64').tolist())
    gaia_sub = gaia_df[gaia_df['gaia_source_id'].isin(ids_in_match)].copy().reset_index(drop=True)
    if len(gaia_sub) == 0:
        print(f"  [{expnum} ext{ext:02d}] no Gaia stars — skip")
        return None

    star_id_to_idx = {int(gid): i for i, gid in enumerate(gaia_sub['gaia_source_id'])}

    img_name = f'cfht_{expnum}_ext{ext:02d}'
    image_records = [{
        'name':    img_name,
        'expnum':  expnum,
        'ext':     ext,
        'mjd':     mjd,
        'ra0':     ra0,
        'dec0':    dec0,
        'matched': matched_df,
        'A0': A0, 'B0': B0, 'C0': C0, 'D0': D0,
        'dx0': dx0, 'dy0': dy0,
    }]

    solver = CFHTAlignmentSolver(
        image_records, gaia_sub, star_id_to_idx,
        sigma_rot_deg=sigma_rot_deg,
        sigma_scale=sigma_scale,
        sigma_skew=sigma_skew,
        sigma_pointing=sigma_pointing,
    )

    if verbose:
        print(f"  [{expnum} ext{ext:02d}] {len(gaia_sub)} stars  fitting...")

    r_hat, C_r, v_hat, C_vT, a_arr, K_img = solver.fit(
        n_iter=n_iter, clip_sigma=clip_sigma,
        inflate_errors=True, inflate_from_iter=3, inflate_alpha_max=3.0,
        verbose=verbose)

    v_mean, v_cov = solver.compute_analytic_posteriors(a_arr, K_img, C_vT, C_r)

    out_dir = results_root / f'cfht_{expnum}' / f'{ext:02d}'
    solver.save_results(r_hat, C_r, v_hat, C_vT, v_mean, v_cov, out_dir)
    if plot:
        solver.make_plots(r_hat, v_hat, v_mean, v_cov, C_vT, C_r, out_dir)

    # Summary
    n_used = int(solver._img_data[img_name]['use_for_fit'].sum())
    n_tot  = int(solver._img_data[img_name]['n'])
    nr = N_R
    A, B, C, D, dx, dy = r_hat[:6]
    resid_d = solver.compute_residuals(r_hat, v_hat)
    rd = resid_d[img_name]
    use = rd['use']
    rms_xi  = float(np.sqrt(np.mean(rd['resid_xi'][use]**2)))  if use.any() else float('nan')
    rms_eta = float(np.sqrt(np.mean(rd['resid_eta'][use]**2))) if use.any() else float('nan')
    print(f"  [{expnum} ext{ext:02d}] {n_used}/{n_tot} stars  "
          f"rms xi={rms_xi:.2f} eta={rms_eta:.2f} mas")
    return out_dir


def _concatenate_detector_transforms(expnum, results_root=RESULTS_ROOT, verbose=True):
    """Concatenate all per-detector image_transformations.csv into all_transformations.csv."""
    exp_dir = results_root / f'cfht_{expnum}'
    if not exp_dir.exists():
        return

    # Find all detector directories with image_transformations.csv
    dfs = []
    for det_dir in sorted(exp_dir.iterdir()):
        if not det_dir.is_dir():
            continue
        csv_path = det_dir / 'image_transformations.csv'
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            dfs.append(df)

    if not dfs:
        return

    # Concatenate all detector CSVs
    all_trans = pd.concat(dfs, ignore_index=True)

    # Save to exposure-level all_transformations.csv
    out_path = exp_dir / 'all_transformations.csv'
    all_trans.to_csv(out_path, index=False)
    if verbose:
        print(f"  Saved {len(all_trans)} transform rows to {out_path.name}")


def process_image(expnum,
                  xmatch_root=XMATCH_ROOT,
                  results_root=RESULTS_ROOT,
                  verbose=True,
                  n_workers=1,
                  **kwargs):
    """
    Run per-detector bp3m solver for one CFHT exposure.

    Loads the xmatch, Gaia catalog, and transformations CSV, then
    processes each detector sequentially (n_workers=1) or in parallel.
    """
    t0 = time.time()
    print(f"\n[{expnum}] Loading catalogs...")

    try:
        matched = _load_xmatch(expnum, xmatch_root)
        trans   = _load_transformations(expnum, xmatch_root)
        gaia_df = _load_gaia_catalog(expnum, xmatch_root)
    except FileNotFoundError as e:
        print(f"[{expnum}] ERROR: {e}")
        return None

    print(f"[{expnum}] {len(matched)} matches, {matched['ext'].nunique()} detectors, "
          f"{len(gaia_df)} Gaia stars")

    exts = sorted(matched['ext'].unique().astype(int))
    ok_dirs = []
    for ext in exts:
        det_df = matched[matched['ext'] == ext].copy().reset_index(drop=True)
        out = process_detector(
            expnum, ext, det_df, trans, gaia_df,
            xmatch_root=xmatch_root,
            results_root=results_root,
            verbose=verbose,
            **kwargs)
        if out is not None:
            ok_dirs.append(out)

    # Concatenate all per-detector transforms into exposure-level all_transformations.csv
    _concatenate_detector_transforms(expnum, results_root, verbose=verbose)

    dt = time.time() - t0
    print(f"\n[{expnum}] Done: {len(ok_dirs)}/{len(exts)} detectors  ({dt:.0f} s)")
    return ok_dirs


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description='CFHT/UNIONS per-detector bp3m alignment')
    ap.add_argument('--expnum',          nargs='+', type=int, required=True)
    ap.add_argument('--ext',             nargs='+', type=int, default=None,
                    help='Specific detector extension(s) to process (default: all)')
    ap.add_argument('--sigma_rot_deg',   type=float, default=None)
    ap.add_argument('--sigma_scale',     type=float, default=None)
    ap.add_argument('--sigma_skew',      type=float, default=None)
    ap.add_argument('--sigma_pointing',  type=float, default=None)
    ap.add_argument('--clip_sigma',      type=float, default=4.5)
    ap.add_argument('--n_iter',          type=int,   default=20)
    ap.add_argument('--xmatch_root',     type=Path,  default=XMATCH_ROOT)
    ap.add_argument('--results_root',    type=Path,  default=RESULTS_ROOT)
    ap.add_argument('--plot',            action='store_true',
                    help='Generate diagnostic plots (default: off, plots slow down analysis)')
    ap.add_argument('--quiet',           action='store_true')
    args = ap.parse_args()

    kw = dict(
        sigma_rot_deg  = args.sigma_rot_deg,
        sigma_scale    = args.sigma_scale,
        sigma_skew     = args.sigma_skew,
        sigma_pointing = args.sigma_pointing,
        clip_sigma     = args.clip_sigma,
        n_iter         = args.n_iter,
        xmatch_root    = args.xmatch_root,
        results_root   = args.results_root,
        plot           = args.plot,
        verbose        = not args.quiet,
    )

    for expnum in args.expnum:
        if args.ext is not None:
            # Process only specified detectors
            try:
                matched = _load_xmatch(expnum, args.xmatch_root)
                trans   = _load_transformations(expnum, args.xmatch_root)
                gaia_df = _load_gaia_catalog(expnum, args.xmatch_root)
            except FileNotFoundError as e:
                print(f"[{expnum}] ERROR: {e}")
                continue
            for ext in args.ext:
                det_df = matched[matched['ext'] == ext].copy().reset_index(drop=True)
                process_detector(expnum, ext, det_df, trans, gaia_df,
                                 xmatch_root=args.xmatch_root,
                                 results_root=args.results_root,
                                 **{k: v for k, v in kw.items()
                                    if k not in ('xmatch_root', 'results_root')})
        else:
            process_image(expnum, **kw)


if __name__ == '__main__':
    main()
