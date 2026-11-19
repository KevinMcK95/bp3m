"""
cfht_unions_gaia_xmatch.py

Cross-match CFHT/UNIONS MegaCam photcal catalogs against Gaia DR3.
Mirrors the BP3M / gaia_cross_match approach as closely as possible.

Coordinate frame: gnomonic tangent plane (xi, eta) in mas, centred on the
image pointing (ra0, dec0).  Gaia is propagated to the image MJD (PM +
parallax, ref epoch J2016.0).  Per-source positional uncertainties are
propagated from pixel space via the polynomial WCS Jacobian stored in
cfht_unions_detectors.csv.

4p discovery: tier-walk over magerr × mag cuts, stars only (photflags & 1 == 0).
Voting histogram finds the residual (xi, eta) offset between the photcal WCS
and Gaia.  Best tier selected by minimum red_cost = total log-prob / n_matches.

6p affine refinement: expands to all sources (stars + non-stars) after a good
4p seed is found.  Final pass also uses all sources.

Processing is parallelised at the image level; all 40 CCDs of one image are
processed sequentially within a single worker.
"""

import argparse
import sys
import time
import warnings
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.spatial import KDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── BP3M / gaia_cross_match imports ──────────────────────────────────────────
from bp3m.pipeline.download_gaia import download_gaia
from gaia_cross_match.cross_match import propagate_gaia_with_cov
from gaia_cross_match.catalog_matcher import (
    fit_4p_weighted, fit_affine_weighted, apply_affine,
    compute_mahalanobis, compute_logprob_cost,
    find_scale_and_offset,
)
from bp3m.instrument_config import SIGMA_ROT_DEG, SIGMA_SCALE, SIGMA_SKEW

# ── Paths ─────────────────────────────────────────────────────────────────────
from gt_paths import data_root, work_root   # ground_tools/common/paths.py: raw inputs $GROUND_DATA_ROOT, products $GROUND_WORK_ROOT
SRC          = data_root('CFHT', 'UNIONS')   # raw inputs (cat_files), read only
BASE         = work_root('CFHT', 'UNIONS')   # products: detector table (cfht_unions_build_catalog.py), Gaia_xmatch/
CAT_DIR      = SRC / 'cat_files'
DET_CSV      = BASE / 'cfht_unions_detectors.csv'
GAIA_XMATCH_ROOT = BASE / 'Gaia_xmatch'
# Structure: Gaia_xmatch/cfht_{expnum}/Gaia/         ← Gaia download cache
#            Gaia_xmatch/cfht_{expnum}/xmatch/det_{ext:02d}/  ← per-detector outputs

# ── Gaia server aliases ───────────────────────────────────────────────────────
GAIA_SERVERS = {
    'default':    None,                                  # astroquery built-in ESA server
    'heidelberg': 'https://gaia.ari.uni-heidelberg.de/', # ARI mirror
}

# ── Constants ─────────────────────────────────────────────────────────────────
POLY_ORDER       = 3
GAIA_BOX_DEG     = 1.3        # MegaCam FOV ≈ 1° × 1°; extra margin for CCDs near edge
CFHT_PIX_FLOOR   = 10.0       # mas: systematic astrometric floor on CFHT sources
DISC_MAX_MAS     = 3000       # mas: discovery search radius for offset histogram
DISC_BIN_MAS     = 100        # mas: offset histogram bin size
MAX_MAG_DIFF     = 3.0        # |G_Gaia - r_CFHT| rejection threshold
INIT_RESID_MAX   = 500.0      # mas: max init-6p seed residual (sanity gate)
MIN_MATCHES      = 4          # minimum accepted matches for a valid result
REFINE_RADIUS    = 4 * DISC_MAX_MAS  # mas: KDTree search radius during 6p / final pass

# Tier quality limits — analog of qfit_limits × mag_limits in BP3M.
# magerr < threshold on CFHT stars (stars only in the 4p stage).
MAGERR_LIMITS    = [0.02, 0.05, 0.10, 0.20, np.inf]


# ── Polynomial helpers (same as cfht_unions_build_catalog.py) ─────────────────

def _n_terms(order):
    return (order + 1) * (order + 2) // 2


def _dpoly_dx(x, y, order):
    """Jacobian term: d/dx of each poly basis function (normalised coords)."""
    cols = []
    for p in range(order + 1):
        for i in range(p + 1):
            j = p - i
            cols.append(np.zeros_like(x) if i == 0 else i * x**(i-1) * y**j)
    return np.column_stack(cols)


def _dpoly_dy(x, y, order):
    """Jacobian term: d/dy of each poly basis function (normalised coords)."""
    cols = []
    for p in range(order + 1):
        for i in range(p + 1):
            j = p - i
            cols.append(np.zeros_like(x) if j == 0 else x**i * j * y**(j-1))
    return np.column_stack(cols)


def _gnomonic_mas(ra, dec, ra0, dec0):
    """Gnomonic projection → (xi, eta) in mas."""
    r2d = np.pi / 180
    ra_r, dec_r   = ra  * r2d, dec  * r2d
    ra0_r, dec0_r = ra0 * r2d, dec0 * r2d
    denom = (np.sin(dec0_r)*np.sin(dec_r)
             + np.cos(dec0_r)*np.cos(dec_r)*np.cos(ra_r - ra0_r))
    xi  = (np.cos(dec_r)*np.sin(ra_r - ra0_r) / denom) / r2d * 3.6e6    # mas
    eta = ((np.cos(dec0_r)*np.sin(dec_r)
            - np.sin(dec0_r)*np.cos(dec_r)*np.cos(ra_r - ra0_r)) / denom) / r2d * 3.6e6
    return xi, eta


# ── Per-CCD processor ─────────────────────────────────────────────────────────

def _process_ccd(ext, src_ext, det,
                 xi_g_img, eta_g_img, C_g_all,
                 g_has_pms, g_clean, g_mag, g_err,
                 g_pmra, g_pmdec, g_bprp, ra_prop, dec_prop, gaia_src_id):
    """
    Cross-match one CCD against Gaia.

    src_ext    : DataFrame subset for this ext (all quality flags still present)
    det        : Series  — detectors.csv row for this ext/expnum
    xi/eta_g_img : Gaia positions in image gnomonic tangent plane, mas (n_gaia,)
    C_g_all    : (n_gaia, 2, 2) Gaia covariances in mas²  [propagated, inflated]
    g_*        : per-Gaia-source arrays, same ordering as xi_g_img

    Returns dict {matched: DataFrame, transform: dict} or None on failure.
    """
    ra0 = float(det['ra0']);  dec0 = float(det['dec0'])
    x0  = float(det['x0']);   y0   = float(det['y0'])
    xs  = float(det['xs']);   ys   = float(det['ys'])
    npar = _n_terms(POLY_ORDER)
    cx = np.array([float(det[f'cx{k}']) for k in range(npar)])
    cy = np.array([float(det[f'cy{k}']) for k in range(npar)])

    # ── 1. Filter CFHT sources ────────────────────────────────────────────────
    good = ((src_ext['flags'] == 0)
            & ((src_ext['photflags'] & 2) == 0)
            & ((src_ext['photflags'] & 4) == 0))
    src = src_ext[good].reset_index(drop=True)
    if len(src) < MIN_MATCHES:
        print(f"  Too few clean sources after flag filter: {len(src)} / {len(src_ext)} "
              f"(need {MIN_MATCHES}) — aborting.")
        return None

    is_star = ((src['photflags'].values & 1) == 0)   # bit-1 set = non-stellar

    # ── 2. Project CFHT sources to (xi, eta) in mas ───────────────────────────
    xi_src, eta_src = _gnomonic_mas(src['ra'].values, src['dec'].values, ra0, dec0)

    # ── 3. Source covariance via WCS Jacobian ─────────────────────────────────
    xc = (src['x'].values - x0) / xs
    yc = (src['y'].values - y0) / ys
    sigma_px = np.clip(src['flux_radius'].values * src['magerr'].values / 1.28,
                       0.002, np.inf)

    dPdxc = _dpoly_dx(xc, yc, POLY_ORDER)
    dPdyc = _dpoly_dy(xc, yc, POLY_ORDER)

    # dxi/dx in arcsec/px → mas/px (×1000)
    dxi_dx   = (dPdxc @ cx) / xs * 1000
    dxi_dy   = (dPdyc @ cx) / ys * 1000
    deta_dx  = (dPdxc @ cy) / xs * 1000
    deta_dy  = (dPdyc @ cy) / ys * 1000

    s_xi  = np.sqrt((dxi_dx * sigma_px)**2  + (dxi_dy * sigma_px)**2  + CFHT_PIX_FLOOR**2)
    s_eta = np.sqrt((deta_dx * sigma_px)**2 + (deta_dy * sigma_px)**2 + CFHT_PIX_FLOOR**2)
    C_src = np.zeros((len(src), 2, 2))
    C_src[:, 0, 0] = s_xi**2
    C_src[:, 1, 1] = s_eta**2

    mag_s  = src['mag'].values
    merr_s = src['magerr'].values

    # ── 4. Filter Gaia to this CCD's footprint + margin ───────────────────────
    margin = DISC_MAX_MAS + 500
    xi_lo,  xi_hi  = xi_src.min()  - margin, xi_src.max()  + margin
    eta_lo, eta_hi = eta_src.min() - margin, eta_src.max() + margin
    in_ccd = ((xi_g_img  >= xi_lo) & (xi_g_img  <= xi_hi)
              & (eta_g_img >= eta_lo) & (eta_g_img <= eta_hi))
    if in_ccd.sum() < MIN_MATCHES:
        print(f"  Too few Gaia stars in CCD footprint: {in_ccd.sum()} (need {MIN_MATCHES}) — aborting.")
        return None

    g_idx_ccd = np.where(in_ccd)[0]
    xi_g    = xi_g_img[g_idx_ccd];    eta_g    = eta_g_img[g_idx_ccd]
    C_g     = C_g_all[g_idx_ccd];     g_err_c  = g_err[g_idx_ccd]
    g_hpms  = g_has_pms[g_idx_ccd];   g_cln    = g_clean[g_idx_ccd]
    g_m     = g_mag[g_idx_ccd];       g_pmra_c = g_pmra[g_idx_ccd]
    g_pmdec_c = g_pmdec[g_idx_ccd];   g_bprp_c = g_bprp[g_idx_ccd]
    g_ra_p    = ra_prop[g_idx_ccd];   g_dec_p  = dec_prop[g_idx_ccd]
    g_sid     = gaia_src_id[g_idx_ccd]

    # ── 5. CCD-local coordinates (CCD star centroid → origin) ─────────────────
    star_mask = is_star & np.isfinite(mag_s)
    n_stars = star_mask.sum()
    print(f"  CFHT catalog: {len(src)} sources, {n_stars} confirmed stars "
          f"({100*n_stars/max(len(src),1):.1f}%)")
    if n_stars < MIN_MATCHES:
        print(f"  Too few stars ({n_stars} < {MIN_MATCHES}) — aborting.")
        return None
    xi_cen  = float(np.median(xi_src[star_mask]))
    eta_cen = float(np.median(eta_src[star_mask]))

    xi_s_loc  = xi_src  - xi_cen;   eta_s_loc = eta_src - eta_cen
    xi_g_loc  = xi_g    - xi_cen;   eta_g_loc = eta_g   - eta_cen

    # ── 6. Magnitude sweep limits ─────────────────────────────────────────────
    star_mags = mag_s[star_mask]
    mag_limits = np.arange(star_mags.min() + 1.0, star_mags.max() + 0.5, 1.0)
    if len(mag_limits) == 0:
        mag_limits = np.array([star_mags.max()])
    mag_limits[-1] = star_mags.max()

    # ── 7. 4p Discovery ───────────────────────────────────────────────────────
    _all_g = np.ones(len(xi_g_loc), dtype=bool)
    gaia_tiers = [
        ("clean 5p",    g_cln & g_hpms),
        ("clean 5p+2p", g_cln),
        ("all Gaia",    _all_g),
    ]
    n_tiers = len(MAGERR_LIMITS) * len(mag_limits)
    print(f"  Walking over {n_tiers} tiers for 4P discovery...")

    discovered = []

    for g_tier_name, g_seed_mask in gaia_tiers:
        n_seed = g_seed_mask.sum()
        if n_seed < MIN_MATCHES:
            print(f"  Skipping Gaia tier '{g_tier_name}': only {n_seed} stars available.")
            continue
        print(f"  Trying 4P discovery [{g_tier_name}] ({n_seed} Gaia in CCD footprint,"
              f" {n_stars} CFHT stars)")

        xi_seed  = xi_g_loc[g_seed_mask]
        eta_seed = eta_g_loc[g_seed_mask]
        C_seed   = C_g[g_seed_mask]
        err_seed = g_err_c[g_seed_mask]
        m_seed   = g_m[g_seed_mask]

        for qlim in MAGERR_LIMITS:
            for mlim in mag_limits:
                s_mask = (star_mask & (merr_s <= qlim) & (mag_s <= mlim))
                if s_mask.sum() < MIN_MATCHES:
                    continue
                s_idx = np.where(s_mask)[0]

                # Vote on (xi, eta) offset
                _, offset_peaks, offset_hist, xed, yed = find_scale_and_offset(
                    xi_seed, eta_seed, err_seed,
                    xi_s_loc[s_idx], eta_s_loc[s_idx], mag_s[s_idx],
                    cov1=C_seed, cov2=C_src[s_idx],
                    x_cen=0.0, y_cen=0.0,
                    max_offset=DISC_MAX_MAS, bin_size=DISC_BIN_MAS, top_n=3,
                    ds_range=(0.0, 0.0), n_scales=1,
                    return_histogram=True,
                )
                dx_off, dy_off, peak_score = offset_peaks[0]

                # Shift Gaia by voted offset → expected CFHT source positions
                xi_shifted  = xi_seed  + dx_off
                eta_shifted = eta_seed + dy_off

                # KDTree match: try tight radius first, fall back to looser
                tree_s = KDTree(np.column_stack([xi_s_loc[s_idx], eta_s_loc[s_idx]]))
                match_radius = None
                for r in [400.0, 1500.0]:
                    dists, h_near = tree_s.query(
                        np.column_stack([xi_shifted, eta_shifted]),
                        k=1, distance_upper_bound=r)
                    if (dists < r).sum() >= MIN_MATCHES:
                        match_radius = r
                        break
                if match_radius is None:
                    continue

                valid = dists < match_radius
                g_v   = np.where(g_seed_mask)[0][valid]   # CCD-level Gaia indices
                h_v   = s_idx[h_near[valid]]              # source indices

                # Greedy dedup by log-prob cost
                dx_v  = xi_s_loc[h_v]  - (xi_g_loc[g_v]  + dx_off)
                dy_v  = eta_s_loc[h_v] - (eta_g_loc[g_v] + dy_off)
                C_tot = C_g[g_v] + C_src[h_v]
                costs = compute_logprob_cost(dx_v, dy_v, C_tot)
                mdf = (pd.DataFrame({'g': g_v, 'h': h_v, 'c': costs})
                       .sort_values('c').drop_duplicates('g').drop_duplicates('h'))
                if len(mdf) < MIN_MATCHES:
                    continue

                g_b = mdf['g'].values.copy()
                h_b = mdf['h'].values.copy()
                mag_diffs = g_m[g_b] - mag_s[h_b]
                zp     = np.median(mag_diffs)
                cur_M  = np.eye(2)

                # Iterative 4p fit with sigma rejection
                ok = True
                for _ in range(5):
                    res4, _, C_params, _ = fit_4p_weighted(
                        xi_s_loc[h_b], eta_s_loc[h_b],
                        xi_g_loc[g_b],  eta_g_loc[g_b],
                        C_src[h_b], C_g[g_b],
                        initial_M=cur_M,
                        scale_prior=1.0,
                        scale_sigma=SIGMA_SCALE,
                        rot_sigma=np.radians(SIGMA_ROT_DEG),
                    )
                    fA, fB, fC, fD, xs_o, ys_o, xt_o, yt_o = res4
                    cur_M = np.array([[fA, fB], [fC, fD]])

                    xi_pred, eta_pred = apply_affine(
                        xi_s_loc[h_b], eta_s_loc[h_b],
                        fA, fB, fC, fD, xs_o, ys_o, xt_o, yt_o)
                    dx_v = xi_g_loc[g_b]  - xi_pred
                    dy_v = eta_g_loc[g_b] - eta_pred
                    ds   = np.sqrt(dx_v**2 + dy_v**2)

                    p16, p50 = np.nanpercentile(ds, [16, 50])
                    thresh   = min(max(p50 + 3*(p50 - p16), 1.0), match_radius)
                    keep     = (ds < thresh) & (np.abs(mag_diffs - zp) < MAX_MAG_DIFF)

                    if keep.sum() < MIN_MATCHES:
                        ok = False;  break

                    g_b = g_b[keep];   h_b = h_b[keep]
                    mag_diffs = g_m[g_b] - mag_s[h_b]
                    zp = np.median(mag_diffs)
                    if np.all(keep):
                        break   # converged

                if not ok or len(g_b) < MIN_MATCHES:
                    continue

                # Sanity: scale ≈ 1, rotation ≈ 0 (WCS already aligned to Gaia)
                scale_fit = np.sqrt(fA*fD - fB*fC)
                rot_fit   = np.degrees(np.arctan2(fB - fC, fA + fD))
                if not (0.98 <= scale_fit <= 1.02 and abs(rot_fit) < 0.2):
                    continue

                xi_pred_b, eta_pred_b = apply_affine(
                    xi_s_loc[h_b], eta_s_loc[h_b],
                    fA, fB, fC, fD, xs_o, ys_o, xt_o, yt_o)
                dx_f = xi_g_loc[g_b]  - xi_pred_b
                dy_f = eta_g_loc[g_b] - eta_pred_b
                red_cost = np.mean(compute_logprob_cost(dx_f, dy_f, C_g[g_b] + C_src[h_b]))

                peaks_str = "  |  ".join(
                    f"dξ={dx:.0f},dη={dy:.0f}(s={s:.2f})"
                    for dx, dy, s in offset_peaks)
                print(f"    q<{qlim} m<{mlim:.1f}: {len(g_b)} pairs, "
                      f"red_cost={red_cost:.2f}, zp={zp:.3f}, "
                      f"scale={scale_fit:.6f}, rot={rot_fit:.4f}deg | "
                      f"offsets: {peaks_str}")

                discovered.append({
                    'fA': fA, 'fB': fB, 'fC': fC, 'fD': fD,
                    'xs_o': xs_o, 'ys_o': ys_o, 'xt_o': xt_o, 'yt_o': yt_o,
                    'C_params': C_params, 'zp': zp,
                    'g_v': g_b, 'h_v': h_b,
                    'red_cost': red_cost, 'n_match': len(g_b),
                    'qlim': qlim, 'mlim': mlim, 'g_tier': g_tier_name,
                    'offset_hist': offset_hist, 'offset_xed': xed, 'offset_yed': yed,
                    'offset_peaks': list(offset_peaks),
                })

        if discovered:
            break   # don't try looser Gaia quality tiers if we found something

    if not discovered:
        return None

    best = min(discovered, key=lambda x: x['red_cost'])
    fA, fB, fC, fD = best['fA'], best['fB'], best['fC'], best['fD']
    xs_o, ys_o, xt_o, yt_o = best['xs_o'], best['ys_o'], best['xt_o'], best['yt_o']
    zp     = best['zp']
    g_b    = best['g_v'];   h_b = best['h_v']
    M      = np.array([[fA, fB], [fC, fD]])
    C_params = best['C_params']

    print(f"    4p best: q<{best['qlim']} m<{best['mlim']:.1f} "
          f"[{best['g_tier']}]  {best['n_match']} pairs  "
          f"scale={np.sqrt(fA*fD-fB*fC):.6f}  "
          f"rot={np.degrees(np.arctan2(fB-fC,fA+fD)):.4f}°  "
          f"zp={zp:.3f}  red_cost={best['red_cost']:.2f}", flush=True)

    # ── 8. 6p Affine Refinement (all sources) ─────────────────────────────────
    res6, _, C_params, _ = fit_affine_weighted(
        xi_s_loc[h_b], eta_s_loc[h_b],
        xi_g_loc[g_b],  eta_g_loc[g_b],
        C_src[h_b], C_g[g_b],
        initial_M=M,
        sigma_rot_deg=SIGMA_ROT_DEG, sigma_scale=SIGMA_SCALE, sigma_skew=None,
        skew_prior=SIGMA_SKEW,
    )
    fA, fB, fC, fD, xs_o, ys_o, xt_o, yt_o = res6
    M = np.array([[fA, fB], [fC, fD]])

    # Init-residual sanity gate (same as BP3M's init_resid_max check)
    xi_pred0, eta_pred0 = apply_affine(
        xi_s_loc[h_b], eta_s_loc[h_b],
        fA, fB, fC, fD, xs_o, ys_o, xt_o, yt_o)
    dx0 = xi_g_loc[g_b]  - xi_pred0
    dy0 = eta_g_loc[g_b] - eta_pred0
    init_rx = 0.5 * float(np.diff(np.nanpercentile(dx0, [16, 84]))[0])
    init_ry = 0.5 * float(np.diff(np.nanpercentile(dy0, [16, 84]))[0])
    if max(init_rx, init_ry) > INIT_RESID_MAX:
        return None   # spurious 4p seed

    resid_cov = np.diag([init_rx**2, init_ry**2])
    _ratio0   = np.sqrt(fA*fD - fB*fC)
    _rot0     = np.degrees(np.arctan2(fB - fC, fA + fD))
    _on0      = 0.5 * (fA - fD);  _off0 = 0.5 * (fB + fC)
    print(f"  Init 6P: {len(h_b)} seeds, scale={_ratio0:.6f}, rot={_rot0:.4f}deg, "
          f"on_skew={_on0:.2e}, off_skew={_off0:.2e}, "
          f"resid=[{init_rx:.2f},{init_ry:.2f}]mas, zp={zp:.3f}")
    tree_g = KDTree(np.column_stack([xi_g_loc, eta_g_loc]))

    # Iterative 6p expansion (all sources)
    for it in range(10):
        xi_pred, eta_pred = apply_affine(
            xi_s_loc, eta_s_loc, fA, fB, fC, fD, xs_o, ys_o, xt_o, yt_o)
        ds_all, g_idxs = tree_g.query(
            np.column_stack([xi_pred, eta_pred]),
            k=5, distance_upper_bound=REFINE_RADIUS)
        h_all  = np.repeat(np.arange(len(xi_s_loc)), 5)
        valid  = ds_all.ravel() < REFINE_RADIUS
        h_v    = h_all[valid];   g_v = g_idxs.ravel()[valid]
        if len(h_v) < MIN_MATCHES:
            break

        dx_v  = xi_g_loc[g_v]  - xi_pred[h_v]
        dy_v  = eta_g_loc[g_v] - eta_pred[h_v]
        C_proj = np.einsum('ij,njk,lk->nil', M, C_src[h_v], M)
        dxh_v  = xi_s_loc[h_v]  - xs_o
        dyh_v  = eta_s_loc[h_v] - ys_o
        J6 = np.zeros((len(h_v), 2, 6))
        J6[:, 0, 0], J6[:, 0, 1], J6[:, 0, 2] = dxh_v, dyh_v, 1.0
        J6[:, 1, 3], J6[:, 1, 4], J6[:, 1, 5] = dxh_v, dyh_v, 1.0
        C_model = np.einsum('nij,jk,nlk->nil', J6, C_params, J6)
        C_total = C_g[g_v] + C_proj + C_model + resid_cov

        sigs_v  = compute_mahalanobis(dx_v, dy_v, C_total)
        costs_v = compute_logprob_cost(dx_v, dy_v, C_total)
        mag_diffs = g_m[g_v] - mag_s[h_v]
        costs_v += ((mag_diffs - zp) / 1.0)**2
        costs_v[np.abs(mag_diffs - zp) > MAX_MAG_DIFF] = np.inf

        mdf = (pd.DataFrame({'h': h_v, 'g': g_v, 's': sigs_v, 'c': costs_v,
                              'dx': dx_v, 'dy': dy_v, 'md': mag_diffs})
               .sort_values('c').drop_duplicates('g').drop_duplicates('h'))
        good = mdf[(mdf['s'] < 5.0) & (np.abs(mdf['md'] - zp) < MAX_MAG_DIFF)]
        if len(good) < MIN_MATCHES:
            break

        h_f = good['h'].values;   g_f = good['g'].values
        res6_new, _, C_params, _ = fit_affine_weighted(
            xi_s_loc[h_f], eta_s_loc[h_f],
            xi_g_loc[g_f],  eta_g_loc[g_f],
            C_src[h_f], C_g[g_f],
            initial_M=M,
            sigma_rot_deg=SIGMA_ROT_DEG, sigma_scale=SIGMA_SCALE, sigma_skew=None,
            skew_prior=SIGMA_SKEW,
        )
        change = abs(res6_new[0] - fA) + abs(res6_new[1] - fB)
        fA, fB, fC, fD, xs_o, ys_o, xt_o, yt_o = res6_new
        M = np.array([[fA, fB], [fC, fD]])

        rx_it = 0.5 * float(np.diff(np.nanpercentile(good['dx'], [16, 84]))[0])
        ry_it = 0.5 * float(np.diff(np.nanpercentile(good['dy'], [16, 84]))[0])
        resid_cov = np.diag([rx_it**2, ry_it**2])
        zp = float(np.median(good['md']))
        _ratio_it = np.sqrt(fA*fD - fB*fC)
        _rot_it   = np.degrees(np.arctan2(fB - fC, fA + fD))
        print(f"  Iter {it}: {len(h_f)} matches, scale={_ratio_it:.6f}, rot={_rot_it:.4f}deg, "
              f"resid=[{rx_it:.2f},{ry_it:.2f}]mas, zp={zp:.3f}")
        if it > 3 and change < 1e-10:
            break

    # ── 9. Final pass (all sources, sigma < 5) ────────────────────────────────
    xi_pred, eta_pred = apply_affine(
        xi_s_loc, eta_s_loc, fA, fB, fC, fD, xs_o, ys_o, xt_o, yt_o)
    ds_all, g_idxs = tree_g.query(
        np.column_stack([xi_pred, eta_pred]),
        k=5, distance_upper_bound=REFINE_RADIUS)
    h_all  = np.repeat(np.arange(len(xi_s_loc)), 5)
    valid  = ds_all.ravel() < REFINE_RADIUS
    h_v    = h_all[valid];   g_v = g_idxs.ravel()[valid]

    if len(h_v) < MIN_MATCHES:
        return None

    dx_v  = xi_g_loc[g_v]  - xi_pred[h_v]
    dy_v  = eta_g_loc[g_v] - eta_pred[h_v]
    C_proj = np.einsum('ij,njk,lk->nil', M, C_src[h_v], M)
    dxh_v  = xi_s_loc[h_v]  - xs_o
    dyh_v  = eta_s_loc[h_v] - ys_o
    J6 = np.zeros((len(h_v), 2, 6))
    J6[:, 0, 0], J6[:, 0, 1], J6[:, 0, 2] = dxh_v, dyh_v, 1.0
    J6[:, 1, 3], J6[:, 1, 4], J6[:, 1, 5] = dxh_v, dyh_v, 1.0
    C_model  = np.einsum('nij,jk,nlk->nil', J6, C_params, J6)
    C_total_f = C_g[g_v] + C_proj + C_model + resid_cov

    sigs_f  = compute_mahalanobis(dx_v, dy_v, C_total_f)
    costs_f = compute_logprob_cost(dx_v, dy_v, C_total_f)
    mag_diffs_f = g_m[g_v] - mag_s[h_v]
    costs_f += ((mag_diffs_f - zp) / 1.0)**2
    costs_f[np.abs(mag_diffs_f - zp) > MAX_MAG_DIFF] = np.inf

    fin_all = (pd.DataFrame({'h': h_v, 'g': g_v, 's': sigs_f, 'c': costs_f,
                              'dx': dx_v, 'dy': dy_v, 'md': mag_diffs_f,
                              'cxx': C_total_f[:, 0, 0], 'cyy': C_total_f[:, 1, 1]})
               .sort_values('c').drop_duplicates('g').drop_duplicates('h'))
    in_fin   = (fin_all['s'] < 5.0) & (np.abs(fin_all['md'] - zp) < MAX_MAG_DIFF)
    fin      = fin_all[in_fin]
    fin_rej  = fin_all[~in_fin]
    if len(fin) < MIN_MATCHES:
        return None

    h_fin = fin['h'].values;   g_fin = fin['g'].values
    h_rej = fin_rej['h'].values; g_rej = fin_rej['g'].values
    print(f"  Final matches found: {len(fin)}")

    # ── 10. Build output tables ───────────────────────────────────────────────
    ratio    = np.sqrt(fA*fD - fB*fC)
    rot      = np.degrees(np.arctan2(fB - fC, fA + fD))
    on_skew  = 0.5 * (fA - fD)
    off_skew = 0.5 * (fB + fC)
    rx_fin   = 0.5 * float(np.diff(np.nanpercentile(fin['dx'], [16, 84]))[0])
    ry_fin   = 0.5 * float(np.diff(np.nanpercentile(fin['dy'], [16, 84]))[0])

    def _build_match_df(h_idx, g_idx, fin_rows):
        return pd.DataFrame({
            'src_index':        h_idx,
            'gaia_source_id':   g_sid[g_idx],
            'src_x':            src['x'].values[h_idx],
            'src_y':            src['y'].values[h_idx],
            'src_ra':           src['ra'].values[h_idx],
            'src_dec':          src['dec'].values[h_idx],
            'src_xi_mas':       xi_src[h_idx],
            'src_eta_mas':      eta_src[h_idx],
            'src_mag':          mag_s[h_idx],
            'src_magerr':       merr_s[h_idx],
            'src_is_star':      is_star[h_idx],
            # Raw CFHT measurement covariance in mas^2 (C_src).  This is the
            # source error ALONE — cfht_align_detectors.py must use these, not
            # sigma_xi/eta_mas, which are the *total* match covariance
            # (C_g + C_proj + C_model + resid_cov) and would double-count the
            # Gaia uncertainty the solver already applies as its prior.
            'src_cov_xx':       C_src[h_idx, 0, 0],
            'src_cov_yy':       C_src[h_idx, 1, 1],
            'src_cov_xy':       C_src[h_idx, 0, 1],
            'has_gaia_pms':     g_hpms[g_idx],
            'gaia_xi_mas':      xi_g[g_idx],
            'gaia_eta_mas':     eta_g[g_idx],
            'gaia_ra_prop':     g_ra_p[g_idx],
            'gaia_dec_prop':    g_dec_p[g_idx],
            'gaia_gmag':        g_m[g_idx],
            'gaia_bprp':        g_bprp_c[g_idx],
            'gaia_pmra':        g_pmra_c[g_idx],
            'gaia_pmdec':       g_pmdec_c[g_idx],
            'residual_xi_mas':  fin_rows['dx'].values,
            'residual_eta_mas': fin_rows['dy'].values,
            'sigma_xi_mas':     np.sqrt(fin_rows['cxx'].values),
            'sigma_eta_mas':    np.sqrt(fin_rows['cyy'].values),
            'residual_sigma':   fin_rows['s'].values,
            'residual_mag':     fin_rows['md'].values - zp,
            'zp':               zp,
        })

    matched  = _build_match_df(h_fin, g_fin, fin)
    rejected = _build_match_df(h_rej, g_rej, fin_rej)

    transform = {
        'fA': fA, 'fB': fB, 'fC': fC, 'fD': fD,
        'xs_o': xs_o, 'ys_o': ys_o, 'xt_o': xt_o, 'yt_o': yt_o,
        'scale': ratio, 'rotation_deg': rot,
        'on_skew': on_skew, 'off_skew': off_skew,
        'zp': zp, 'n_matches': len(fin),
        'resid_xi_rms_mas': rx_fin, 'resid_eta_rms_mas': ry_fin,
        'xi_cen_mas': xi_cen, 'eta_cen_mas': eta_cen,
        'ra0': ra0, 'dec0': dec0, 'mjd': float(det['mjd']),
        'ext': ext,
        '4p_g_tier': best['g_tier'],
        '4p_qlim': best['qlim'],
        '4p_mlim': best['mlim'],
        'init_resid_xi_mas': init_rx, 'init_resid_eta_mas': init_ry,
    }

    return {
        'matched':      matched,
        'rejected':     rejected,
        'transform':    transform,
        'offset_hist':  best.get('offset_hist'),
        'offset_xed':   best.get('offset_xed'),
        'offset_yed':   best.get('offset_yed'),
        'offset_peaks': best.get('offset_peaks', []),
    }


# ── Diagnostic plots ─────────────────────────────────────────────────────────

def _make_diagnostic_plots(matched, rejected, tr, det_dir, expnum, ext):
    """5×2 diagnostic figure matching BP3M's layout, adapted for CFHT."""
    image_name = f"CFHT {expnum}  det {ext:02d}"

    all_df = pd.concat([matched, rejected], ignore_index=True)

    m_stars    = matched[matched['src_is_star'].astype(bool)]
    m_nonstars = matched[~matched['src_is_star'].astype(bool)]

    def _sc(ax, df, col_x, col_y, **kw):
        sub = rejected if df is None else df
        ax.scatter(sub[col_x], sub[col_y], **kw)

    fig, axes = plt.subplots(5, 2, figsize=(14, 24/4*5))
    fig.suptitle(f"Match Diagnostics: {image_name}", fontsize=18)

    # ── 0,0: Field Map (CFHT pixel x/y) ──────────────────────────────────────
    ax = axes[0, 0]
    if len(rejected) > 0:
        ax.scatter(rejected['src_x'], rejected['src_y'],
                   c='red', alpha=0.3, s=5, label='Rejected')
    if len(m_nonstars) > 0:
        ax.scatter(m_nonstars['src_x'], m_nonstars['src_y'],
                   c='orange', alpha=0.6, s=12, label='Matched non-star')
    if len(m_stars) > 0:
        ax.scatter(m_stars['src_x'], m_stars['src_y'],
                   c='blue', alpha=0.6, s=10, label='Matched star')
    ax.set_xlabel('X (px)'); ax.set_ylabel('Y (px)')
    ax.set_title('Field Map (pixels)'); ax.legend(fontsize=7)

    # ── 0,1: Gaia Proper Motions ──────────────────────────────────────────────
    ax = axes[0, 1]
    if len(rejected) > 0:
        ax.scatter(rejected['gaia_pmra'], rejected['gaia_pmdec'],
                   c='red', alpha=0.15, s=5, label='Rejected')
    if len(m_nonstars) > 0:
        ax.scatter(m_nonstars['gaia_pmra'], m_nonstars['gaia_pmdec'],
                   c='orange', alpha=0.6, s=12, label='Matched non-star')
    if len(m_stars) > 0:
        ax.scatter(m_stars['gaia_pmra'], m_stars['gaia_pmdec'],
                   c='blue', alpha=0.6, s=10, label='Matched star')
    ax.set_xlabel('PMRA (mas/yr)'); ax.set_ylabel('PMDec (mas/yr)')
    ax.set_title('Gaia Proper Motions'); ax.legend(fontsize=7)

    # ── 1,0: Gaia CMD (G vs BP-RP) ───────────────────────────────────────────
    ax = axes[1, 0]
    if 'gaia_bprp' in all_df.columns:
        if len(rejected) > 0:
            ax.scatter(rejected['gaia_bprp'], rejected['gaia_gmag'],
                       c='red', alpha=0.15, s=5, label='Rejected')
        if len(m_nonstars) > 0:
            ax.scatter(m_nonstars['gaia_bprp'], m_nonstars['gaia_gmag'],
                       c='orange', alpha=0.6, s=12, label='Matched non-star')
        if len(m_stars) > 0:
            ax.scatter(m_stars['gaia_bprp'], m_stars['gaia_gmag'],
                       c='blue', alpha=0.6, s=10, label='Matched star')
        ax.invert_yaxis()
        ax.set_xlabel('BP − RP (mag)'); ax.set_ylabel('Gaia G (mag)')
        ax.set_title('Gaia Color-Magnitude Diagram'); ax.legend(fontsize=7)

    # ── 1,1: G vs G-CFHT (photometric calibration) ───────────────────────────
    ax = axes[1, 1]
    zp = float(tr['zp'])
    for sub, col, lbl in [(rejected, 'red', 'Rejected'),
                           (m_nonstars, 'orange', 'Matched non-star'),
                           (m_stars, 'blue', 'Matched star')]:
        if len(sub) > 0:
            color_cfht = sub['gaia_gmag'] - sub['src_mag']
            ax.scatter(color_cfht, sub['gaia_gmag'],
                       c=col, alpha=0.5 if col != 'red' else 0.15, s=12 if col != 'red' else 5,
                       label=lbl)
    ax.axvline(zp, color='black', ls='--', lw=1, label=f'ZP={zp:.3f}')
    ax.invert_yaxis()
    ax.set_xlabel('G − CFHT (mag)'); ax.set_ylabel('Gaia G (mag)')
    ax.set_title('Gaia G − CFHT Color-Magnitude'); ax.legend(fontsize=7)

    # ── 2,0: (ξ,η) Residual Scatter ──────────────────────────────────────────
    ax = axes[2, 0]
    if len(rejected) > 0:
        ax.scatter(rejected['residual_xi_mas'], rejected['residual_eta_mas'],
                   c='red', alpha=0.2, s=8)
    if len(m_nonstars) > 0:
        ax.scatter(m_nonstars['residual_xi_mas'], m_nonstars['residual_eta_mas'],
                   c='orange', alpha=0.6, s=12, label='Matched non-star')
    if len(m_stars) > 0:
        ax.scatter(m_stars['residual_xi_mas'], m_stars['residual_eta_mas'],
                   c='blue', alpha=0.6, s=10, label='Matched star')
    ax.axhline(0, color='black', ls='--', alpha=0.5)
    ax.axvline(0, color='black', ls='--', alpha=0.5)
    if len(matched) > 0:
        lim = max(matched['residual_xi_mas'].abs().max(),
                  matched['residual_eta_mas'].abs().max()) * 2.5
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel('Δξ (mas)'); ax.set_ylabel('Δη (mas)')
    ax.set_title('(ξ,η) Residuals'); ax.legend(fontsize=7)

    # ── 2,1: Normalized Residuals ─────────────────────────────────────────────
    ax = axes[2, 1]
    if len(rejected) > 0:
        sx_r = rejected['sigma_xi_mas'].values
        sy_r = rejected['sigma_eta_mas'].values
        ax.scatter(rejected['residual_xi_mas']/sx_r,
                   rejected['residual_eta_mas']/sy_r,
                   c='red', alpha=0.15, s=8)
    for sub, col in [(m_nonstars, 'orange'), (m_stars, 'blue')]:
        if len(sub) > 0:
            sx, sy = sub['sigma_xi_mas'].values, sub['sigma_eta_mas'].values
            ax.scatter(sub['residual_xi_mas']/sx, sub['residual_eta_mas']/sy,
                       c=col, alpha=0.5, s=15)
    ax.add_artist(plt.Circle((0, 0), 1, color='black', fill=False, ls='--', alpha=0.5))
    ax.add_artist(plt.Circle((0, 0), 5, color='red',   fill=False, ls=':', alpha=0.5))
    ax.set_xlim(-8, 8); ax.set_ylim(-8, 8)
    ax.set_xlabel('Δξ / σ_ξ'); ax.set_ylabel('Δη / σ_η')
    ax.set_title('Normalized Residuals')

    # ── 3,0: |residual| vs Gaia mag (log y) ──────────────────────────────────
    ax = axes[3, 0]
    mag_min = all_df['gaia_gmag'].min(); mag_max = all_df['gaia_gmag'].max()
    mag_pad = (mag_max - mag_min) * 0.05
    if len(rejected) > 0:
        dr_r = np.sqrt(rejected['residual_xi_mas']**2 + rejected['residual_eta_mas']**2)
        ax.scatter(rejected['gaia_gmag'], dr_r, c='red', alpha=0.15, s=5, label='Rejected')
    for sub, col, lbl in [(m_nonstars, 'orange', 'Non-star'),
                           (m_stars, 'blue', 'Star')]:
        if len(sub) > 0:
            dr = np.sqrt(sub['residual_xi_mas']**2 + sub['residual_eta_mas']**2)
            ax.scatter(sub['gaia_gmag'], dr, c=col, alpha=0.5, s=10, label=lbl)
    ax.set_yscale('log')
    ax.set_xlabel('Gaia G (mag)'); ax.set_ylabel('|residual| (mas)')
    ax.set_title('Residual vs Gaia Mag'); ax.legend(fontsize=7)
    ax.set_xlim(mag_min - mag_pad, mag_max + mag_pad)

    # ── 3,1: Sigma histogram ──────────────────────────────────────────────────
    ax = axes[3, 1]
    bins = np.linspace(0, 10, 50)
    if len(m_nonstars) > 0:
        ax.hist(m_nonstars['residual_sigma'], bins=bins, color='orange', alpha=0.5, label='Non-star')
    if len(m_stars) > 0:
        ax.hist(m_stars['residual_sigma'],    bins=bins, color='blue',   alpha=0.6, label='Star')
    if len(rejected) > 0:
        rej_near = rejected[rejected['residual_sigma'] < 10.0]
        ax.hist(rej_near['residual_sigma'], bins=bins, color='red', alpha=0.3, label='Rejected (<10σ)')
    ax.axvline(5, color='red', ls='--')
    ax.set_yscale('log')
    ax.set_xlabel('σ (Mahalanobis)'); ax.set_ylabel('Count (log)')
    ax.set_title('Sigma Distribution'); ax.legend(fontsize=7)

    # ── 4,0: Sigma vs Gaia mag ────────────────────────────────────────────────
    ax = axes[4, 0]
    if len(rejected) > 0:
        rej_near = rejected[rejected['residual_sigma'] < 15.0]
        ax.scatter(rej_near['gaia_gmag'], rej_near['residual_sigma'],
                   c='red', alpha=0.15, s=5, label='Rejected (<15σ)')
    for sub, col, lbl in [(m_nonstars, 'orange', 'Non-star'),
                           (m_stars, 'blue', 'Star')]:
        if len(sub) > 0:
            ax.scatter(sub['gaia_gmag'], sub['residual_sigma'],
                       c=col, alpha=0.5, s=10, label=lbl)
    ax.axhline(5, color='red', ls='--', label='Threshold (5σ)')
    ax.set_xlabel('Gaia G (mag)'); ax.set_ylabel('σ (Mahalanobis)')
    ax.set_title('Sigma vs Gaia Mag'); ax.legend(fontsize=7)
    ax.set_xlim(mag_min - mag_pad, mag_max + mag_pad)

    # ── 4,1: Color-color (BP-RP vs G-CFHT) ───────────────────────────────────
    ax = axes[4, 1]
    if 'gaia_bprp' in all_df.columns:
        for sub, col, lbl in [(rejected, 'red', 'Rejected'),
                               (m_nonstars, 'orange', 'Non-star'),
                               (m_stars, 'blue', 'Star')]:
            if len(sub) > 0:
                color_cfht = sub['gaia_gmag'] - sub['src_mag']
                ax.scatter(sub['gaia_bprp'], color_cfht,
                           c=col, alpha=0.5 if col != 'red' else 0.15,
                           s=12 if col != 'red' else 5, label=lbl)
        ax.invert_yaxis()
        ax.set_xlabel('BP − RP (mag)'); ax.set_ylabel('G − CFHT (mag)')
        ax.set_title('Color-Color Diagram'); ax.legend(fontsize=7)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(det_dir / 'diagnostic_plots.png', dpi=150)
    plt.close(fig)


def _save_offset_histogram(result, det_dir, expnum, ext):
    """Save the discovery voting histogram (mirrors BP3M's offset_histogram.png)."""
    hist = result.get('offset_hist')
    if hist is None:
        return
    xed  = result['offset_xed']
    yed  = result['offset_yed']
    peaks = result.get('offset_peaks', [])
    tr   = result['transform']

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = hist.T.copy().astype(float)
    disp[disp == 0] = np.nan
    im = ax.imshow(disp, origin='lower', aspect='equal',
                   extent=[xed[0], xed[-1], yed[0], yed[-1]], cmap='viridis')
    plt.colorbar(im, ax=ax, label='weighted density')
    for dx, dy, _ in peaks:
        ax.axvline(dx, color='red', lw=0.8, ls='--', alpha=0.7)
        ax.axhline(dy, color='red', lw=0.8, ls='--', alpha=0.7)
    ax.set_xlabel('Δξ  (mas)')
    ax.set_ylabel('Δη  (mas)')
    ax.set_title(f"CFHT {expnum} det {ext:02d}  |  "
                 f"best q<{tr['4p_qlim']} m<{tr['4p_mlim']:.1f}  [{tr['4p_g_tier']}]")
    fig.tight_layout()
    fig.savefig(det_dir / 'offset_histogram.png', dpi=120)
    plt.close(fig)


# ── Per-image processor ───────────────────────────────────────────────────────

def process_image(args):
    expnum, cat_path, det_filter, gaia_processes, gaia_timeout, gaia_server = args
    t0 = time.time()
    print(f"\n[{expnum}] Starting...", flush=True)

    # ── 1. Load photcal catalog ───────────────────────────────────────────────
    cat = pd.read_csv(
        cat_path, comment='#', sep=r'\s+', header=None,
        names=['ra', 'dec', 'x', 'y', 'ext', 'mag', 'magerr',
               'flux_radius', 'flags', 'photflags'])

    # ── 2. Load detector WCS rows ─────────────────────────────────────────────
    det_all = pd.read_csv(DET_CSV)
    det_img = det_all[det_all['expnum'] == expnum].set_index('ext')
    if len(det_img) == 0:
        print(f"[{expnum}] No detector rows — skipping.", flush=True)
        return

    ra0  = float(det_img.iloc[0]['ra0'])
    dec0 = float(det_img.iloc[0]['dec0'])
    mjd  = float(det_img.iloc[0]['mjd'])
    if not np.isfinite(mjd):
        print(f"[{expnum}] MJD missing (not in r-band .sum file) — skipping.", flush=True)
        return

    # ── 3. Download / cache Gaia for this pointing ───────────────────────────
    # download_gaia creates: Gaia_xmatch/cfht_{expnum}/Gaia/cfht_{expnum}_ra..._gaia.csv
    field_name = f"cfht_{expnum}"
    # search_width must be in RA degrees; at high dec, on-sky width is compressed
    # by cos(dec), so divide to preserve GAIA_BOX_DEG on-sky extent in RA
    gaia_search_width = GAIA_BOX_DEG / max(np.cos(np.deg2rad(dec0)), 0.1)
    gaia_df = download_gaia(
        ra=ra0, dec=dec0,
        search_width=gaia_search_width, search_height=GAIA_BOX_DEG,
        output_dir=GAIA_XMATCH_ROOT, field_name=field_name,
        max_gmag=22.0, n_processes=gaia_processes,
        query_timeout=gaia_timeout,
        max_spatial_strip_deg=0.2,
        gaia_tap_server=gaia_server,
    )
    # NOTE: do NOT hard-filter on clean_label.  clean_label is derived from RUWE,
    # which Gaia 2p sources do not have, so it is False for *every* 2p star — a
    # hard filter here silently removed 100% of them before cross-matching, which
    # made the "clean 5p+2p" discovery tiers below identical to the "all Gaia"
    # tiers and left zero 2p stars in the matched output.  clean_label is carried
    # through as the g_clean *mask* instead and used only to seed the discovery
    # tiers; the 6P refinement and final pass use the full in-field catalog.
    gaia_src_id = gaia_df['source_id'].to_numpy(dtype=np.int64)
    _n_clean = int(gaia_df['clean_label'].astype(bool).sum())
    _n_pm    = int(np.isfinite(gaia_df['pmra'].values).sum())
    print(f"[{expnum}] Gaia: {len(gaia_df)} stars "
          f"({_n_clean} clean, {_n_pm} 5p/6p, {len(gaia_df) - _n_pm} 2p)", flush=True)

    # ── 4. Propagate Gaia to image MJD (PM + parallax) ───────────────────────
    # propagate_gaia_with_cov uses ref_epoch from the DataFrame (J2016.0)
    # and returns Ct: (n, 5, 5) propagated covariance in mas (ra*, dec, plx, pmra, pmdec)
    ra_prop, dec_prop, Ct = propagate_gaia_with_cov(gaia_df, mjd)
    C_g_all   = Ct[:, 0:2, 0:2].copy()   # 2×2 (ra*, dec) covariance in mas²
    g_err_all = np.power(np.maximum(np.linalg.det(C_g_all), 1e-30), 0.25)
    g_has_pms = np.isfinite(gaia_df['pmra'].values)
    g_clean   = gaia_df['clean_label'].values.astype(bool)   # seed mask only (see note above)
    g_mag     = gaia_df['gmag'].values
    g_pmra    = gaia_df['pmra'].values
    g_pmdec   = gaia_df['pmdec'].values
    g_bprp    = gaia_df['bp_rp'].values

    # ── 5. Project Gaia to image tangent plane (xi, eta) in mas ─────────────
    xi_g_img, eta_g_img = _gnomonic_mas(ra_prop, dec_prop, ra0, dec0)

    # ── 6. Process each CCD sequentially ─────────────────────────────────────
    img_dir   = GAIA_XMATCH_ROOT / f"cfht_{expnum}"
    xmatch_dir = img_dir / 'xmatch'
    xmatch_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    for ext in sorted(cat['ext'].unique()):
        if det_filter is not None and ext != det_filter:
            continue
        if ext not in det_img.index:
            continue
        det_row = det_img.loc[ext]
        src_ext = cat[cat['ext'] == ext].copy()
        print(f"[{expnum}] ext {ext:2d}: {len(src_ext)} raw sources ...", flush=True)

        det_dir = xmatch_dir / f"det_{ext:02d}"
        det_dir.mkdir(exist_ok=True)

        # Capture all processing output for per-detector log (mirrors BP3M)
        import io as _io
        orig_stdout = sys.stdout
        log_buf = _io.StringIO()
        sys.stdout = log_buf

        try:
            print(f"--- Processing CFHT {expnum}  det {ext:02d} ---")
            result = _process_ccd(
                ext=ext, src_ext=src_ext, det=det_row,
                xi_g_img=xi_g_img, eta_g_img=eta_g_img,
                C_g_all=C_g_all,
                g_has_pms=g_has_pms, g_clean=g_clean,
                g_mag=g_mag, g_err=g_err_all,
                g_pmra=g_pmra, g_pmdec=g_pmdec, g_bprp=g_bprp,
                ra_prop=ra_prop, dec_prop=dec_prop,
                gaia_src_id=gaia_src_id,
            )
        finally:
            sys.stdout = orig_stdout
            log_content = log_buf.getvalue()
            print(log_content, end='', flush=True)         # echo to terminal
            (det_dir / 'processing_log.txt').write_text(log_content)

        if result is None:
            print(f"[{expnum}] ext {ext:2d}: FAILED", flush=True)
            summary_rows.append({'expnum': expnum, 'ext': ext, 'status': 'failed',
                                  'n_matches': 0})
        else:
            tr = result['transform']
            result['matched'].to_csv(det_dir / 'matched_gaia.csv', index=False)
            # transformation.csv: parameter/value rows (matches BP3M format)
            params_list = ['A','B','C','D','xs_o','ys_o','xt_o','yt_o',
                           'scale','rotation_deg','on_skew','off_skew','zp',
                           'ra0','dec0','mjd','ext',
                           'resid_xi_rms_mas','resid_eta_rms_mas',
                           '4p_g_tier','4p_qlim','4p_mlim',
                           'init_resid_xi_mas','init_resid_eta_mas']
            vals_list   = [tr.get(p.lower().replace('a','fA').replace('b','fB')
                                   .replace('c','fC').replace('d','fD'), tr.get(p))
                           for p in params_list]
            # Build cleanly with explicit key mapping
            tr_rows = [
                ('A',  tr['fA']), ('B',  tr['fB']), ('C',  tr['fC']), ('D',  tr['fD']),
                ('xs_o', tr['xs_o']), ('ys_o', tr['ys_o']),
                ('xt_o', tr['xt_o']), ('yt_o', tr['yt_o']),
                ('scale',        tr['scale']),
                ('rotation_deg', tr['rotation_deg']),
                ('on_skew',      tr['on_skew']),
                ('off_skew',     tr['off_skew']),
                ('zp',           tr['zp']),
                ('ra0',          tr['ra0']),
                ('dec0',         tr['dec0']),
                ('mjd',          tr['mjd']),
                ('ext',          tr['ext']),
                ('resid_xi_rms_mas',   tr['resid_xi_rms_mas']),
                ('resid_eta_rms_mas',  tr['resid_eta_rms_mas']),
                ('4p_g_tier',    tr['4p_g_tier']),
                ('4p_qlim',      tr['4p_qlim']),
                ('4p_mlim',      tr['4p_mlim']),
                ('init_resid_xi_mas',  tr['init_resid_xi_mas']),
                ('init_resid_eta_mas', tr['init_resid_eta_mas']),
            ]
            pd.DataFrame(tr_rows, columns=['parameter', 'value'])\
              .to_csv(det_dir / 'transformation.csv', index=False)
            _make_diagnostic_plots(result['matched'], result['rejected'],
                                   tr, det_dir, expnum, ext)
            _save_offset_histogram(result, det_dir, expnum, ext)
            n   = tr['n_matches']
            rx  = tr['resid_xi_rms_mas']
            ry  = tr['resid_eta_rms_mas']
            print(f"[{expnum}] ext {ext:2d}: {n:4d} matches  "
                  f"resid=({rx:.1f},{ry:.1f}) mas  "
                  f"scale={tr['scale']:.6f}  rot={tr['rotation_deg']:.4f}°  "
                  f"zp={tr['zp']:.3f}  "
                  f"[{tr['4p_g_tier']} q<{tr['4p_qlim']} m<{tr['4p_mlim']:.1f}]",
                  flush=True)
            row = {'expnum': expnum, 'ext': ext, 'status': 'ok'}
            row.update(tr)
            summary_rows.append(row)

    # ── 7. Save per-image summary ─────────────────────────────────────────────
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(xmatch_dir / 'xmatch_summary.csv', index=False)

    # ── 8. Concatenate per-detector outputs into xmatch/ ─────────────────────
    tr_pieces, match_pieces = [], []
    for ext_row in det_img.index:
        det_dir = xmatch_dir / f"det_{ext_row:02d}"
        tr_file = det_dir / 'transformation.csv'
        mg_file = det_dir / 'matched_gaia.csv'
        if tr_file.exists():
            tf = pd.read_csv(tr_file)           # parameter/value rows
            tf.insert(0, 'ext', ext_row)
            tr_pieces.append(tf)
        if mg_file.exists():
            mf = pd.read_csv(mg_file)
            mf.insert(0, 'ext', ext_row)
            match_pieces.append(mf)

    if tr_pieces:
        pd.concat(tr_pieces, ignore_index=True)\
          .to_csv(xmatch_dir / 'all_transformations.csv', index=False)
    if match_pieces:
        pd.concat(match_pieces, ignore_index=True)\
          .to_csv(xmatch_dir / 'all_matched_gaia.csv', index=False)

    elapsed = time.time() - t0
    n_ok    = (summary['status'] == 'ok').sum()
    print(f"\n[{expnum}] Done in {elapsed:.1f}s: {n_ok}/{len(summary)} CCDs matched",
          flush=True)


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='CFHT/UNIONS Gaia cross-match')
    parser.add_argument('expnums', nargs='+', type=int,
                        help='Exposure numbers to process')
    parser.add_argument('--n_workers', type=int, default=1,
                        help='Parallel image workers (default: 1)')
    parser.add_argument('--det', type=int, default=None,
                        help='Process only this detector extension number')
    parser.add_argument('--gaia_processes', type=int, default=1,
                        help='Parallel Gaia TAP query workers (default: 1)')
    parser.add_argument('--gaia_timeout', type=int, default=300,
                        help='Gaia TAP query timeout in seconds (default: 300)')
    parser.add_argument('--gaia_server', type=str, default='default',
                        choices=['default', 'heidelberg'],
                        help='Gaia TAP server: default (ESA) or heidelberg (ARI)')
    args = parser.parse_args()

    worker_args = []
    for expnum in args.expnums:
        cat_path = CAT_DIR / f"{expnum}p.photcal.cat"
        if not cat_path.exists():
            print(f"WARNING: cat file not found: {cat_path}", file=sys.stderr)
            continue
        worker_args.append((expnum, cat_path, args.det,
                            args.gaia_processes, args.gaia_timeout,
                            GAIA_SERVERS[args.gaia_server]))

    if not worker_args:
        print("No valid images to process."); return

    if args.n_workers > 1 and len(worker_args) > 1:
        with Pool(processes=args.n_workers) as pool:
            pool.map(process_image, worker_args)
    else:
        for wa in worker_args:
            process_image(wa)


if __name__ == '__main__':
    main()
