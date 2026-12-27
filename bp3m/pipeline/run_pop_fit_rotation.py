"""
Population PM fitting with a disk rotation model — NGC 55 and NGC 300 only.

Extends bp3m-pop-fit by replacing the isotropic σ_pm prior with a
position-dependent rotation prediction for each candidate member star.

Rotation model
--------------
For a star at sky offset (Δα cosδ, Δδ) from the galaxy centre:

    ξ  =  Δα cosδ · sin(PA + θ) + Δδ · cos(PA + θ)   [along major axis, arcsec]
    η  =  Δα cosδ · cos(PA + θ) − Δδ · sin(PA + θ)   [along minor axis, arcsec]

    X  =  ξ · (d_kpc · 4.84814e-6)                   [deproject, kpc]
    Y  = (η / cos i) · (d_kpc · 4.84814e-6)           [deproject, kpc]
    R  =  sqrt(X² + Y²)                               [deprojected radius, kpc]
    φ  =  atan2(Y, X)                                  [azimuthal angle in disk]

    v_ξ  = −f · V_rot(R) · sin φ                       [km/s, along major axis]
    v_η  = +f · V_rot(R) · cos φ · cos i               [km/s, along minor axis]

    Δμ_ra*  = (v_ξ · sin(PA+θ) + v_η · cos(PA+θ)) / (d_kpc · 4.74047)   [mas/yr]
    Δμ_dec  = (v_ξ · cos(PA+θ) − v_η · sin(PA+θ)) / (d_kpc · 4.74047)   [mas/yr]

Free parameters (fitted alongside μ_pop)
-----------------------------------------
  f           : stellar-to-HI rotation speed ratio (asymmetric drift).
                Prior: N(f0, σ_f²).  f0=1 for no prior correction; σ_f≈0.2.
  theta_offset: kinematic PA offset from literature photometric PA (radians).
                Prior: N(0, σ_θ²).  σ_θ ≈ deg2rad(10°).

Galaxy parameters (hardcoded, literature values)
-------------------------------------------------
NGC 55:
  Centre      : (3.7233, −39.1967) deg
  Distance    : 1932 kpc  (DM=26.43, σ_DM=0.12)
  PA          : 108 deg   (receding major axis, N through E)
  Inclination : 84 deg
  V_rot       : flat at 90.6 km/s beyond R_turn = 1.0 kpc
  f0 prior    : 1.0 ± 0.2   (σ_f)
  θ prior     : 0.0 ± 10°   (σ_θ in deg)

NGC 300:
  Centre      : (13.7229, −37.6844) deg
  Distance    : 2089 kpc  (DM=26.60, σ_DM=0.06)
  PA          : 290 deg   (receding major axis)
  Inclination : 42 deg
  V_rot       : flat at 90.0 km/s beyond R_turn = 1.5 kpc
  f0 prior    : 1.0 ± 0.2
  θ prior     : 0.0 ± 10°

References
----------
NGC 55  HI kinematics: Puche et al. 1991; inclination: Westmeier et al. 2013
NGC 300 HI kinematics: Puche et al. 1990; inclination: Westmeier et al. 2011
"""

from __future__ import annotations

from bp3m.gaia_release import subdir as _gaia_subdir   # 12-02: <field>/Gaia (DR3) or <field>/Gaia_dr4 (DR4)
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ── Galaxy parameter table ─────────────────────────────────────────────────────

_DEG2RAD = np.pi / 180.0
_ARCSEC2KPC = 4.84814e-6   # 1 arcsec at 1 kpc = 4.84814e-6 kpc

# Tilted-ring models from HI kinematic studies.
# Columns: ring radius (arcsec) — the ring's MAJOR-AXIS (galactocentric
# angular) radius, as tabulated by the HI studies — V_rot (km/s), PA of the
# receding major axis (deg), i (deg).  Per-star lookups must therefore use the
# elliptical radius sqrt(xi^2 + (eta/cos i)^2); see compute_rotation_offsets.

# NGC 55 — Westmeier, Koribalski & Braun 2013, MNRAS 434, 3511, Table 4
# (verified row by row against the published table, 2026-09-22)
_NGC55_TRING = np.array([
    [150,   18.7, 110.3, 84.5],
    [250,   37.0, 109.9, 81.0],
    [350,   47.5, 109.8, 78.1],
    [450,   59.2, 110.4, 76.4],
    [550,   73.1, 109.7, 75.4],
    [650,   80.6, 109.5, 75.1],
    [750,   87.4, 109.4, 73.9],
    [850,   90.6, 109.3, 73.1],
    [950,   89.1, 108.7, 71.6],
    [1050,  84.2, 107.5, 69.7],
    [1150,  80.1, 104.9, 68.1],
    [1250,  80.5, 102.0, 67.1],
    [1350,  82.5,  99.5, 67.0],
    [1450,  79.7,  97.4, 67.5],
    [1550,  73.1,  97.5, 67.3],
    [1650,  70.5,  95.8, 67.1],
    [1750,  67.9,  95.6, 66.5],
    [1850,  69.5,  93.6, 66.3],
    [1950,  69.7,  93.4, 66.5],
])

# NGC 300 — Westmeier, Braun & Koribalski 2011, MNRAS 410, 2217, Table 2
# (verified row by row against the published table, 2026-09-22)
_NGC300_TRING = np.array([
    [100,   43.3, 290.6, 39.9],
    [200,   66.5, 289.3, 40.5],
    [300,   75.4, 289.5, 42.6],
    [400,   80.3, 290.2, 44.6],
    [500,   83.5, 289.9, 45.8],
    [600,   88.4, 290.5, 46.5],
    [700,   92.2, 293.2, 49.0],
    [800,   95.7, 297.8, 51.0],
    [900,   96.8, 304.4, 51.3],
    [1000,  98.8, 311.1, 49.9],
    [1100,  98.3, 316.4, 49.3],
    [1200,  95.4, 319.4, 49.7],
    [1300,  92.8, 321.6, 49.9],
    [1400,  90.7, 324.2, 48.9],
    [1500,  89.1, 327.1, 47.0],
    [1600,  87.8, 329.6, 46.6],
    [1700,  88.4, 331.4, 45.3],
    [1800,  89.1, 331.9, 44.3],
    [1900,  87.3, 332.0, 42.7],
    [2000,  82.7, 331.7, 43.3],
])

# NGC 3109 — Carignan et al. 2013, ApJ 772, 15 (KAT-7 science verification), Figure 8:
# the tilted-ring model fitted to the robust-weighted VLA-ANGST data, whole galaxy.  That
# figure is the only per-ring model from the high-resolution data — the KAT-7 panels are
# beam-smeared at the radii the HST members occupy — so it was digitised (user, 2026-09-22;
# points kept in bp3m/reference/carignan2013_ngc3109_fig8.json).
#
# V_rot here is the OBSERVED rotation velocity, not asymmetric-drift corrected: it tracks the
# V0 column of the paper's Table 10 to ~1.5 km/s (240" 28.0 vs 29.2, 480" 45.5 vs 47.0,
# 960" 63.9 vs 64.6), not the corrected V_C.  The stellar/HI ratio f absorbs that scaling.
# PA and i are lightly median-smoothed, as the paper does with its own profiles.  The r=0 row
# makes the interpolation rise linearly from the centre instead of clamping to the innermost
# ring, which matters because the members sit at a median radius of ~2 arcmin.
# Beyond the Holmberg radius (13.3 arcmin = 798") the warp makes both angles noisy.
_NGC3109_TRING = np.array([
    [    0.0,   0.0,  92.97, 47.89],
    [   19.3,   5.4,  92.97, 47.89],
    [   40.4,   6.9,  85.62, 48.75],
    [   59.6,   8.5,  84.07, 49.54],
    [   78.9,  10.8,  84.39, 50.37],
    [  100.0,  13.1,  88.31, 50.37],
    [  119.3,  16.2,  93.39, 50.37],
    [  138.6,  18.5,  96.50, 58.62],
    [  159.6,  20.0,  97.63, 62.75],
    [  180.7,  22.3,  97.63, 62.82],
    [  200.0,  24.6,  97.63, 63.58],
    [  219.3,  26.9,  97.63, 61.93],
    [  240.4,  29.2,  97.63, 61.86],
    [  259.6,  30.8,  98.47, 61.10],
    [  278.9,  32.3,  98.47, 61.10],
    [  300.0,  34.6,  97.63, 62.75],
    [  319.3,  35.4,  96.78, 62.75],
    [  340.4,  37.7,  96.78, 62.75],
    [  359.6,  38.5,  96.78, 62.75],
    [  378.9,  40.0,  96.78, 62.75],
    [  400.0,  41.5,  96.78, 63.58],
    [  419.3,  43.1,  97.63, 63.58],
    [  440.4,  44.6,  97.63, 63.58],
    [  459.6,  46.2,  97.63, 62.75],
    [  478.9,  46.9,  99.32, 62.75],
    [  500.0,  48.5,  99.32, 62.75],
    [  519.3,  49.2, 100.17, 62.75],
    [  540.4,  50.8, 101.02, 61.93],
    [  559.6,  51.5, 101.02, 61.10],
    [  578.9,  51.5, 101.02, 61.10],
    [  600.0,  52.3, 101.86, 61.10],
    [  619.3,  53.1, 101.86, 61.93],
    [  640.4,  54.6, 101.86, 62.75],
    [  659.6,  55.4, 101.86, 62.75],
    [  680.7,  56.2, 100.17, 63.58],
    [  700.0,  56.9, 100.17, 63.58],
    [  719.3,  56.9, 100.17, 63.58],
    [  740.4,  57.7, 100.17, 64.40],
    [  759.6,  59.2, 101.02, 64.40],
    [  778.9,  59.2, 100.24, 64.40],
    [  800.0,  60.0, 101.02, 66.06],
    [  819.3,  60.8,  98.47, 66.81],
    [  840.4,  61.5,  98.47, 66.95],
    [  859.6,  62.3,  97.63, 67.71],
    [  878.9,  62.3,  97.63, 76.03],
    [  900.0,  63.1,  98.47, 67.71],
    [  919.3,  63.1, 100.39, 67.17],
    [  940.4,  63.1, 102.49, 66.59],
    [  959.6,  64.6, 104.41, 66.06],
    [  980.7,  64.6, 104.41, 62.75],
    [ 1000.0,  65.4, 104.41, 66.06],
    [ 1019.3,  66.2, 104.41, 62.75],
    [ 1040.4,  66.2, 100.17, 66.88],
])

GALAXY_PARAMS: dict[str, dict] = {
    'NGC_55': dict(
        # DYNAMICAL centre.  NGC 55 has no point-like nucleus, so Westmeier+2013 fitted the
        # ring centre with rotcur and found it 3.4+-1.0 arcmin E and 1.3+-0.3 arcmin S of the
        # optical centre (Table 1: 00h14m53.6s, -39d11'47.9" = 3.72333, -39.19664).  The rings
        # are concentric about the dynamical centre, so that is the origin the model needs.
        ra_cen=3.79645, dec_cen=-39.21831,
        d_kpc=1932.0,                            # cf. 1.9 Mpc adopted by Westmeier+2013
        plx_pop=5.176e-4,                        # mas
        sigma_plx_tot=2.86e-5,                   # mas
        # Representative inner-disk values (for display / mu_pop.json only)
        pa_deg=110.3,                            # PA of receding major axis at innermost ring
        inc_deg=84.5,
        sigma_pm_disp=0.001,                     # residual PM dispersion (mas/yr, after rotation removed)
        f0=1.0, sigma_f=0.20,                    # prior on f_star_mult
        sigma_theta_deg=10.0,                    # prior on theta_offset (deg)
        mu_pop_init=(-0.0044, -0.0023),
        tilted_ring=_NGC55_TRING,                # full tilted-ring model; overrides pa_deg/inc_deg
    ),
    'NGC_300': dict(
        # Optical core position, which Westmeier+2011 held FIXED in rotcur and state is
        # consistent with the dynamical centre of the innermost rings (their footnote 2).
        ra_cen=13.7229, dec_cen=-37.6844,
        d_kpc=2089.0,                            # cf. 1.9 Mpc adopted by Westmeier+2011 (-9%)
        plx_pop=4.786e-4,
        sigma_plx_tot=1.323e-5,
        pa_deg=290.6,
        inc_deg=39.9,
        sigma_pm_disp=0.001,
        f0=1.0, sigma_f=0.20,
        sigma_theta_deg=10.0,
        mu_pop_init=(-0.0042, -0.0027),
        tilted_ring=_NGC300_TRING,
    ),
    'NGC_3109': dict(
        # Optical centre (Carignan+2013 Table 1: 10h03m06.7s, -26d09'32"), which their
        # tilted-ring fit found coincident with the rotation centre.
        ra_cen=150.77792, dec_cen=-26.15889,
        d_kpc=1300.0,                            # 1.30 +- 0.02 Mpc (Cepheids)
        plx_pop=7.6923e-4,                       # mas = 1/d_kpc
        sigma_plx_tot=1.18e-5,                   # 1.5% distance uncertainty
        pa_deg=93.0,                             # innermost digitised ring (display only)
        inc_deg=47.9,                            # innermost digitised ring; the flat disc
                                                 # beyond 240" sits at ~63 deg, and the
                                                 # photometric value is 73.5 in I, 69.5 at
                                                 # 3.6 um -- a discrepancy the paper discusses
        sigma_pm_disp=0.0024,                    # 15 km/s HI dispersion inside 3 arcmin
        f0=1.0, sigma_f=0.20,
        sigma_theta_deg=10.0,
        mu_pop_init=(0.0, 0.0),
        tilted_ring=_NGC3109_TRING,
    ),
}


# ── Rotation model geometry ────────────────────────────────────────────────────
#
# References
# ----------
# NGC 55 tilted-ring model:
#   Westmeier, T., Koribalski, B. S., & Braun, R. 2013, MNRAS, 434, 3511 (Table 4)
#   PA is the gipsy/rotcur convention: receding major axis, measured N through E.
# NGC 300 tilted-ring model:
#   Westmeier, T., Braun, R., & Koribalski, B. S. 2011, MNRAS, 410, 2217 (Table 2)
#
# Kinematic model geometry:
#   van der Hulst, J. M., et al. 1992, AJ, 103, 1457
#   Begeman, K. G. 1989, A&A, 223, 47
#
# The projected angular radius of each star is used to interpolate V_rot(ϑ),
# PA(ϑ), and i(ϑ) from the HI tilted-ring table.  Each star is then deprojected
# using its local ring parameters to obtain the azimuthal angle φ, and the
# expected transverse velocity is projected back onto the sky:
#
#   v_ξ  = −V_rot · sin φ            [along deprojected major axis, km/s]
#   v_η  = +V_rot · cos φ · cos i    [along minor axis on sky, km/s]
#   Δμ_ra*  = (v_ξ sin PA + v_η cos PA) / (d_kpc · κ)
#   Δμ_dec  = (v_ξ cos PA − v_η sin PA) / (d_kpc · κ)
#   κ = 4.74047  km/s per (mas/yr · kpc)



_COPY_SUFFIX_RE = re.compile(r'_(fs_[A-Za-z0-9]+|sweep|copy|rot)$')


def _galaxy_key(field_name: str) -> str:
    """GALAXY_PARAMS key for a field directory.

    Floor sweeps run on copies of the field (NGC_55_fs_mlp and the like) so the parent's
    BP3M_results stays at the 0.05-floor run the membership was drawn from.  A copy is the
    same galaxy, so a recognised copy suffix is stripped before the lookup.
    """
    if field_name in GALAXY_PARAMS:
        return field_name
    return _COPY_SUFFIX_RE.sub('', field_name)

def compute_rotation_offsets(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    gp: dict,
    f: float = 1.0,
    theta_offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute per-star rotation PM offsets (Δμ_ra*, Δμ_dec) in mas/yr.

    Uses the tilted-ring model stored in gp['tilted_ring'] (Westmeier et al.):
    V_rot, PA, and inclination are linearly interpolated at each star's projected
    angular radius.  theta_offset (radians) is added to every ring's PA as a
    global kinematic offset free parameter.

    Parameters
    ----------
    ra_deg, dec_deg : star sky positions (degrees)
    gp              : galaxy parameter dict from GALAXY_PARAMS
    f               : stellar/HI rotation speed ratio (asymmetric-drift factor)
    theta_offset    : global kinematic PA offset added to every ring's PA (radians)

    Returns
    -------
    dmu_ra, dmu_dec : (n_stars,) arrays in mas/yr
    """
    d_kpc   = gp['d_kpc']
    kappa   = 4.74047   # km/s per (mas/yr · kpc)

    # Sky offsets in arcsec (East positive, North positive)
    cos_dec = np.cos(gp['dec_cen'] * _DEG2RAD)
    x_as    = (ra_deg  - gp['ra_cen']) * cos_dec * 3600.0
    y_as    = (dec_deg - gp['dec_cen'])            * 3600.0

    tring = gp.get('tilted_ring')
    if tring is not None:
        # Ring radii are the rings' MAJOR-AXIS (galactocentric angular) radii,
        # so the correct per-star lookup radius is the elliptical radius
        # sqrt(xi^2 + (eta/cos i)^2), not the circular projected radius
        # sqrt(x^2 + y^2).  The circular radius matches only on the major axis;
        # near the minor axis it under-selects rings by a factor 1/cos(i) —
        # ~1.3x for NGC 300 (i~40 deg), up to ~10x for NGC 55 (i~84 deg) —
        # pulling V_rot/PA/inc from too-far-in rings.  The elliptical radius
        # depends on the ring geometry it selects, so solve by fixed point:
        # PA/inc vary slowly with radius and 3 iterations converge to well
        # under a ring spacing.
        r_tbl = tring[:, 0]
        r_ell = np.sqrt(x_as**2 + y_as**2)      # start from circular radius
        for _ in range(3):
            pa_it  = np.interp(r_ell, r_tbl, tring[:, 2]) * _DEG2RAD + theta_offset
            inc_it = np.interp(r_ell, r_tbl, tring[:, 3]) * _DEG2RAD
            ci_it  = np.maximum(np.abs(np.cos(inc_it)), 0.05)
            xi_it  = x_as * np.sin(pa_it) + y_as * np.cos(pa_it)
            eta_it = x_as * np.cos(pa_it) - y_as * np.sin(pa_it)
            r_ell  = np.sqrt(xi_it**2 + (eta_it / ci_it)**2)

        vrot_r   = np.interp(r_ell, r_tbl, tring[:, 1])   # km/s
        pa_r_rad = np.interp(r_ell, r_tbl, tring[:, 2]) * _DEG2RAD + theta_offset
        inc_r    = np.interp(r_ell, r_tbl, tring[:, 3])   # degrees
        cos_i    = np.cos(inc_r * _DEG2RAD)               # per-star array

        V_rot = f * vrot_r

    else:
        # Fallback: single flat values from gp (no tilted-ring table)
        pa_r_rad = gp['pa_deg'] * _DEG2RAD + theta_offset
        cos_i    = np.cos(gp['inc_deg'] * _DEG2RAD)
        # Arctangent rotation curve (Courteau 1997) requires deprojected R
        # — computed below after xi/eta
        V_rot    = None  # filled after deprojection

    # Project sky offsets onto local major / minor axis
    xi  =  x_as * np.sin(pa_r_rad) + y_as * np.cos(pa_r_rad)
    eta =  x_as * np.cos(pa_r_rad) - y_as * np.sin(pa_r_rad)

    # Deproject η → disk Y (guard against edge-on singularity)
    cos_i_safe = np.where(np.abs(cos_i) > 0.05, cos_i,
                          0.05 * np.sign(np.where(cos_i >= 0, 1.0, -1.0)))
    scale = d_kpc * _ARCSEC2KPC
    X     = xi  * scale
    Y     = eta / cos_i_safe * scale

    phi = np.arctan2(Y, X)

    if V_rot is None:
        R     = np.sqrt(X**2 + Y**2)
        v_flat = gp['v_rot_flat']
        r_turn = gp['r_turn_kpc']
        V_rot  = f * v_flat * (2.0 / np.pi) * np.arctan(R / max(r_turn, 1e-6))

    # Transverse sky velocity components
    v_xi  = -V_rot * np.sin(phi)
    v_eta =  V_rot * np.cos(phi) * cos_i

    v_east  = v_xi * np.sin(pa_r_rad) + v_eta * np.cos(pa_r_rad)
    v_north = v_xi * np.cos(pa_r_rad) - v_eta * np.sin(pa_r_rad)

    dmu_ra  = v_east  / (d_kpc * kappa)
    dmu_dec = v_north / (d_kpc * kappa)

    # Near-side ambiguity.  A receding-side PA and an inclination fix the line-of-sight
    # field but not the sense of rotation on the sky: the mirror disc (i -> 180-i, i.e.
    # the other side nearer) gives an identical v_los and a transverse field of exactly
    # the opposite sign.  Neither HI paper states which side of the disc is nearer, so the
    # choice is exposed and can be decided by which sign the measured PMs prefer.
    sign = float(gp.get('rot_sign', 1.0))
    return sign * dmu_ra, sign * dmu_dec


def compute_rotation_offsets_jacobian(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    gp: dict,
    f: float,
    theta_offset: float,
    eps_f: float = 1e-4,
    eps_theta: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Numerical Jacobian of (dmu_ra, dmu_dec) w.r.t. (f, theta_offset).

    Returns
    -------
    ddmu_ra_df, ddmu_dec_df, ddmu_ra_dtheta, ddmu_dec_dtheta
    Each shape (n_stars,).
    """
    r0, d0 = compute_rotation_offsets(ra_deg, dec_deg, gp, f, theta_offset)
    rf, df = compute_rotation_offsets(ra_deg, dec_deg, gp, f + eps_f, theta_offset)
    rt, dt = compute_rotation_offsets(ra_deg, dec_deg, gp, f, theta_offset + eps_theta)

    return (rf - r0) / eps_f, (df - d0) / eps_f, (rt - r0) / eps_theta, (dt - d0) / eps_theta


# ── Modified _joint_solve_pop with rotation model ─────────────────────────────
#
# Copy of run_pop_fit._joint_solve_pop with two targeted changes:
#
#  1. Per-star member prior RHS:
#       h_all[s, 2/3] += σ^{-2} · (μ_pop[0/1] + rot_ra/dec[s])
#     (base code has σ^{-2} · μ_pop[0/1] only).
#
#  2. Schur RHS correction for μ_pop:
#       rhs_mu += σ^{-2} · Σ a_s[2:4]        (same as base)
#       rhs_mu -= σ^{-2} · Σ rot_ra/dec[s]   (NEW: rotation contribution)
#
# This is exact for fixed rotation (fit_f=False, fit_theta=False).
# The 4D extension for free f/θ is deferred.

def inherit_hst_settings(v1_cfg, pos_corr_model, upstream='BP3M_results'):
    """11-28: exactly as run_pop_fit.inherit_hst_settings (audit F7: the rotation path's legacy setting now matches the pop
    fit's): a pre-11-28 run_config gets the pop fit's pre-11-28 behaviour (noise model, prior model and sibling prior all
    off) + a WARNING; the prior widths and the noise model must match the correction model."""
    from bp3m.hst_prior import inherit_settings, check_models_consistent
    res = inherit_settings(v1_cfg, 'bp3m-pop-fit-rotation', upstream,
                           legacy={'hst_noise_model': None, 'hst_prior_model': None, 'hst_sibling_prior': False})
    check_models_consistent(pos_corr_model)
    return res


def _joint_solve_pop_rot(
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
    rot_ra: "np.ndarray | None" = None,
    rot_dec: "np.ndarray | None" = None,
    fit_f: bool = False,
    fit_theta: bool = False,
    f_current: float = 1.0,
    theta_current: float = 0.0,
    gp: "dict | None" = None,
    gaia_ra: "np.ndarray | None" = None,
    gaia_dec: "np.ndarray | None" = None,
) -> tuple:
    """
    One Newton step for (Δr, Δμ_pop) with per-star rotation prior.

    Per-star member prior centre: (μ_pop[0] + rot_ra[s], μ_pop[1] + rot_dec[s]).
    When fit_f or fit_theta, jointly solves for f/θ alongside μ (fix_r=True only).

    Returns 9-tuple: (r_hat, mu_pop_hat, f_new, theta_new, C_shared, C_vT, a, a_align, K_img).
    """
    try:
        from tqdm import tqdm as _tqdm
    except ImportError:
        def _tqdm(x, **kw):
            return x

    _rot_ra  = rot_ra  if rot_ra  is not None else np.zeros(solver.n_stars)
    _rot_dec = rot_dec if rot_dec is not None else np.zeros(solver.n_stars)

    n_free = int(fit_f) + int(fit_theta)
    assert fix_r or n_free == 0, "f/θ fitting requires fix_r=True"

    # Jacobians for f/θ (only needed if n_free > 0)
    _jfr = _jfd = _jtr = _jtd = None
    if n_free > 0 and gp is not None and gaia_ra is not None:
        _jfr, _jfd, _jtr, _jtd = compute_rotation_offsets_jacobian(
            gaia_ra, gaia_dec, gp, f_current, theta_current)

    # Indices for extended params
    _idx_f = 2 if fit_f else None
    _idx_t = (3 if fit_f else 2) if fit_theta else None

    N_V   = 5
    nr    = solver.N_R
    n_r   = len(image_names) * nr
    n_stars = solver.n_stars

    sigma_pm_inv_sq  = sigma_pm ** -2
    sigma_plx_inv_sq = sigma_plx_tot ** -2

    if fix_r:
        n_shared = 2 + n_free
    else:
        n_shared = n_r + 2
        idx_r  = slice(0, n_r)
        idx_mu = slice(n_r, n_r + 2)

    # ── H_vv: start from Gaia prior ───────────────────────────────────────────
    H_vv = solver.C_survey_inv.copy()

    _nonmem = np.ones(n_stars, dtype=bool)
    _nonmem[member_sidx] = False
    _nonmem_2p = _nonmem & (solver._C_VG_inv_per_star[:, 2] > 0)
    if _nonmem_2p.any():
        for _k in range(N_V):
            H_vv[_nonmem_2p, _k, _k] += solver._C_VG_inv_per_star[_nonmem_2p, _k]

    H_vv[member_sidx, 2, 2] += sigma_pm_inv_sq
    H_vv[member_sidx, 3, 3] += sigma_pm_inv_sq
    H_vv[member_sidx, 4, 4] += sigma_plx_inv_sq

    # CONSISTENCY (ported from run_pop_fit 890496b, 2026-09-28): a single h channel
    # feeds BOTH the r- and mu-Schur corrections.  The old second channel (h_align:
    # fit-only detections against the FULL-precision C_vT) produced hybrid posteriors
    # a_align != a; feeding a_align to the r equation while the mu equation saw a broke
    # the joint fixed point wherever astrometry-only detections exist.  Astrom-only
    # detections still never constrain r directly (K/XCsX are fit-masked).
    h_all = solver.C_survey_inv_dot_v.copy()

    # ── Population prior RHS — rotation-corrected ────────────────────────────
    h_all[member_sidx, 2] += sigma_pm_inv_sq * (mu_pop_current[0] + _rot_ra[member_sidx])
    h_all[member_sidx, 3] += sigma_pm_inv_sq * (mu_pop_current[1] + _rot_dec[member_sidx])
    h_all[member_sidx, 4] += sigma_plx_inv_sq * plx_pop

    if qso_sidx is not None and len(qso_sidx) > 0:
        _sigma_qso_pm_inv_sq  = (3.5e-4) ** -2
        _sigma_qso_plx_inv_sq = (1.0e-3) ** -2
        H_vv[qso_sidx, 2, 2] += _sigma_qso_pm_inv_sq
        H_vv[qso_sidx, 3, 3] += _sigma_qso_pm_inv_sq
        H_vv[qso_sidx, 4, 4] += _sigma_qso_plx_inv_sq
        h_all[qso_sidx, 2] += _sigma_qso_pm_inv_sq * qso_pmra
        h_all[qso_sidx, 3] += _sigma_qso_pm_inv_sq * qso_pmdec

    # ── Per-image accumulation ─────────────────────────────────────────────────
    K_img       = {}
    XCs_xresid  = {}
    H_rr_block  = np.zeros((n_r, n_r))
    active_glob = np.zeros(n_stars, dtype=bool)

    for j_idx, img in enumerate(_tqdm(image_names, desc='  pop_rot_solve',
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
        xys = d['xys']

        Cs     = solver._compute_Cs(img, r_j)
        Cs_inv = np.linalg.inv(Cs)
        # 12-24 (audit POP-05): same opt-in image term as run_pop_fit._joint_solve_pop (BP3M_POP_ASTROM_IMGCOV; off = unchanged)
        from bp3m.pipeline.run_pop_fit import _pop_astrom_imgcov_mode as _icm, astrom_imgcov_Cs_inv as _ici
        Cs_inv, _ic_rec = _ici(_icm(), d, X, Cs, Cs_inv, use_fit, use_any)
        if _ic_rec is not None:
            try:
                solver._pop_astrom_imgcov_rot = dict(getattr(solver, '_pop_astrom_imgcov_rot', {}), **{img: _ic_rec})
            except AttributeError:
                pass
        if z_weights is not None:
            _z = z_weights.get(img)
            if _z is not None:
                Cs_inv = Cs_inv * _z[:, None, None]

        x_pred  = np.einsum('nkl,l->nk', X, r_j)
        x_resid = xys - x_pred

        JUT_Cs = np.einsum('nki,nkl->nil', JU, Cs_inv)
        K      = np.einsum('nik,nkl->nil', JUT_Cs, X)
        K_img[img] = K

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

    # ── Stellar posteriors ────────────────────────────────────────────────────
    C_vT = np.zeros_like(H_vv)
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
    H_mu  += sigma_pm_inv_sq * n_mem * np.eye(2)
    rhs_mu = (C_pop_prior_inv @ (mu_pop_prior - mu_pop_current)
              - sigma_pm_inv_sq * n_mem * mu_pop_current)

    if not fix_r:
        # 11-28 calib_priors: same-visit sibling coupling prior, exactly as run_pop_fit._joint_solve_pop (H and rhs of the r
        # block, which is first in the shared vector).  The rotation model changes only the per-STAR member prior centre;
        # r is the solver's N_R-per-image vector, so the coupling is the solver's unchanged.  With fix_r (incl. the f / theta
        # fits) r is not solved and the prior does not enter, as in the pop fit.  No couplings (prior off) = no change.
        _sib_on = bool(getattr(solver, '_sib_groups', None))
        if _sib_on:
            solver._sib_check_order(image_names)
            solver._sib_add_H(H_rr_block, nr)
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
            solver._sib_add_rhs(rhs, r_current, nr)
    else:
        Lambda[:2, :2] = H_mu

    # ── Schur correction for μ block ──────────────────────────────────────────
    if n_mem > 0:
        Cv_m = C_vT[member_sidx]
        mu_mu_schur = sigma_pm_inv_sq ** 2 * Cv_m[:, 2:4, 2:4].sum(axis=0)
        if fix_r:
            Lambda[:2, :2] -= mu_mu_schur
        else:
            Lambda[idx_mu, idx_mu] -= mu_mu_schur
        # Schur RHS: posterior star means contribute, with rotation offset removed
        rhs_mu += sigma_pm_inv_sq * a[member_sidx, 2:4].sum(axis=0)
        rhs_mu -= sigma_pm_inv_sq * np.array([
            _rot_ra[member_sidx].sum(),
            _rot_dec[member_sidx].sum(),
        ])

    if fix_r:
        rhs[:2] = rhs_mu
    else:
        rhs[idx_mu] = rhs_mu

    # ── Extended block (f, θ) — fix_r only ───────────────────────────────────
    if n_free > 0 and n_mem > 0 and _jfr is not None:
        jacs = []
        ext_indices = []
        prior_inv_sqs = []
        prior_centers = []
        param_vals = []

        if fit_f:
            jacs.append(np.column_stack([_jfr[member_sidx], _jfd[member_sidx]]))
            ext_indices.append(_idx_f)
            _sf   = gp.get('sigma_f', 0.2) if gp else 0.2
            _f0   = gp.get('f0', 1.0)      if gp else 1.0
            prior_inv_sqs.append(_sf ** -2)
            prior_centers.append(_f0)
            param_vals.append(f_current)

        if fit_theta:
            jacs.append(np.column_stack([_jtr[member_sidx], _jtd[member_sidx]]))
            ext_indices.append(_idx_t)
            _st = (gp['sigma_theta_deg'] * _DEG2RAD) if gp else (10.0 * _DEG2RAD)
            prior_inv_sqs.append(_st ** -2)
            prior_centers.append(0.0)
            param_vals.append(theta_current)

        Cv_m_pm = C_vT[member_sidx, 2:4, 2:4]
        a_pm_m  = a[member_sidx, 2:4]
        rot_m   = np.column_stack([_rot_ra[member_sidx], _rot_dec[member_sidx]])
        resid_m = a_pm_m - mu_pop_current[None, :] - rot_m

        for ii, (i_idx, jac_i, p_inv_sq, p_ctr, p_val) in enumerate(
                zip(ext_indices, jacs, prior_inv_sqs, prior_centers, param_vals)):
            data_ii  = sigma_pm_inv_sq    * np.einsum('ni,ni->',  jac_i, jac_i)
            schur_ii = sigma_pm_inv_sq**2 * np.einsum('ni,nij,nj->', jac_i, Cv_m_pm, jac_i)
            Lambda[i_idx, i_idx] += p_inv_sq + data_ii - schur_ii

            data_mu_i  = sigma_pm_inv_sq    * jac_i.sum(axis=0)
            schur_mu_i = sigma_pm_inv_sq**2 * np.einsum('nij,nj->i', Cv_m_pm, jac_i)
            Lambda[0, i_idx] += data_mu_i[0] - schur_mu_i[0]
            Lambda[1, i_idx] += data_mu_i[1] - schur_mu_i[1]
            Lambda[i_idx, 0]  = Lambda[0, i_idx]
            Lambda[i_idx, 1]  = Lambda[1, i_idx]

            rhs[i_idx] = (sigma_pm_inv_sq * np.einsum('ni,ni->', jac_i, resid_m)
                          - p_inv_sq * (p_val - p_ctr))

        if n_free == 2:
            jac_0, jac_1 = jacs
            i0, i1 = ext_indices
            data_01  = sigma_pm_inv_sq    * np.einsum('ni,ni->',  jac_0, jac_1)
            schur_01 = sigma_pm_inv_sq**2 * np.einsum('ni,nij,nj->', jac_0, Cv_m_pm, jac_1)
            Lambda[i0, i1] += data_01 - schur_01
            Lambda[i1, i0]  = Lambda[i0, i1]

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

            if use_fmem.any():
                sidx_fm  = sidx[use_fmem]
                K_fm     = K_img[img][use_fmem]
                CvT_M_fm = C_vT[sidx_fm, :, 2:4]
                KT_CvT_M = np.einsum('nji,njk->ik', K_fm, CvT_M_fm)
                Lambda[cs:cs + nr, idx_mu] -= sigma_pm_inv_sq * KT_CvT_M
                Lambda[idx_mu, cs:cs + nr] -= sigma_pm_inv_sq * KT_CvT_M.T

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

    # ── Solve with diagonal preconditioning ───────────────────────────────────
    d_diag    = np.sqrt(np.maximum(np.abs(np.diag(Lambda)), 1e-30))
    d_inv     = 1.0 / d_diag
    Lambda_sc = d_inv[:, None] * Lambda * d_inv[None, :]
    try:
        C_sc = np.linalg.inv(Lambda_sc)
    except np.linalg.LinAlgError:
        C_sc = np.linalg.pinv(Lambda_sc)
    C_shared = d_inv[:, None] * C_sc * d_inv[None, :]
    delta    = C_shared @ rhs

    if fix_r:
        f_new     = f_current     + delta[_idx_f] if (fit_f     and _idx_f is not None) else f_current
        theta_new = theta_current + delta[_idx_t] if (fit_theta and _idx_t is not None) else theta_current
        return r_current.copy(), mu_pop_current + delta[:2], f_new, theta_new, C_shared, C_vT, a, a_align, K_img
    else:
        return (r_current + delta[idx_r],
                mu_pop_current + delta[idx_mu],
                f_current, theta_current,
                C_shared, C_vT, a, a_align, K_img)


# ── Modified _select_members_from_a with rotation-corrected distance ──────────

def _select_members_from_a_rot(
    a_arr: np.ndarray,
    mu_pop: np.ndarray,
    n_hst: np.ndarray,
    C_vT: np.ndarray,
    sigma_pm: float,
    rot_ra: np.ndarray,
    rot_dec: np.ndarray,
    sigma_clip: float = 3.0,
    min_members: int = 5,
    max_sigma_free_pm: float = 1.0,
    pm_sys_floor: float = 0.0,
) -> np.ndarray:
    """
    Select members by Mahalanobis distance from (μ_pop + rot_offset[star]).

    Identical to _select_members_from_a except delta_pm uses the
    per-star rotation-corrected expected PM.
    """
    eidx = np.where(n_hst >= 1)[0]
    if len(eidx) < min_members:
        return eidx

    _has_valid = (C_vT[eidx, 2, 2] > 0) | (C_vT[eidx, 3, 3] > 0)
    eidx = eidx[_has_valid]
    if len(eidx) < min_members:
        return eidx

    pmra  = a_arr[eidx, 2]
    pmdec = a_arr[eidx, 3]

    mu_exp_ra  = mu_pop[0] + rot_ra[eidx]
    mu_exp_dec = mu_pop[1] + rot_dec[eidx]

    C_pm_sub = C_vT[eidx, 2:4, 2:4].copy()
    C_pm_sub[:, 0, 0] += sigma_pm ** 2 + pm_sys_floor ** 2
    C_pm_sub[:, 1, 1] += sigma_pm ** 2 + pm_sys_floor ** 2
    delta_pm = np.column_stack([pmra - mu_exp_ra, pmdec - mu_exp_dec])
    chi2 = np.einsum('ni,nij,nj->n', delta_pm, np.linalg.inv(C_pm_sub), delta_pm)

    sig_free = np.sqrt(np.maximum(
        (C_vT[eidx, 2, 2] + C_vT[eidx, 3, 3]) / 2, 0))
    well_constrained = sig_free < max_sigma_free_pm

    keep = np.isfinite(chi2) & (chi2 < sigma_clip ** 2) & well_constrained
    if keep.sum() < min_members:
        keep = np.isfinite(chi2) & well_constrained
    return eidx[keep]


# ── Modified _compute_free_stellar_posterior ──────────────────────────────────

def _compute_free_stellar_posterior_rot(
    a: np.ndarray,
    C_vT: np.ndarray,
    member_sidx: np.ndarray,
    sigma_pm: float,
    sigma_plx_tot: float,
    mu_pop: np.ndarray,
    plx_pop: float,
    C_VG_inv_per_star: np.ndarray,
    rot_ra: np.ndarray,
    rot_dec: np.ndarray,
) -> tuple:
    """
    Remove the rotation-aware population prior to get the free stellar posterior.

    Identical to _compute_free_stellar_posterior except the stripped prior
    centre is (μ_pop[0] + rot_ra[star], μ_pop[1] + rot_dec[star]).
    """
    if len(member_sidx) == 0:
        return a, C_vT

    _has_cvT = np.diagonal(C_vT[member_sidx], axis1=1, axis2=2).any(axis=1)
    member_sidx = member_sidx[_has_cvT]
    if len(member_sidx) == 0:
        return a, C_vT

    sigma_pm_inv_sq  = sigma_pm ** -2
    sigma_plx_inv_sq = sigma_plx_tot ** -2

    a_free    = a.copy()
    C_vT_free = C_vT.copy()

    H_mem = np.linalg.inv(C_vT[member_sidx])
    h_mem = np.einsum('nij,nj->ni', H_mem, a[member_sidx])

    H_mem[:, 2, 2] -= sigma_pm_inv_sq
    H_mem[:, 3, 3] -= sigma_pm_inv_sq
    H_mem[:, 4, 4] -= sigma_plx_inv_sq

    h_mem[:, 2] -= sigma_pm_inv_sq * (mu_pop[0] + rot_ra[member_sidx])
    h_mem[:, 3] -= sigma_pm_inv_sq * (mu_pop[1] + rot_dec[member_sidx])
    h_mem[:, 4] -= sigma_plx_inv_sq * plx_pop

    needs_diffuse = C_VG_inv_per_star[member_sidx, 2] > 0
    if needs_diffuse.any():
        ndx = member_sidx[needs_diffuse]
        for _k in range(5):
            H_mem[needs_diffuse, _k, _k] += C_VG_inv_per_star[ndx, _k]

    C_vT_free[member_sidx] = np.linalg.inv(H_mem)
    a_free[member_sidx]    = np.einsum('nij,nj->ni', C_vT_free[member_sidx], h_mem)

    return a_free, C_vT_free


# ── Sky PM plot ────────────────────────────────────────────────────────────────

def _plot_sky_pm_members(output_dir, stellar_csv_path: "Path", mu_pop: np.ndarray,
                         field_name: str, gp: dict) -> None:
    """
    3×2 figure: member stars' sky positions coloured by μ_ra* (left) and
    μ_dec (right) for three rows:
      row 0 — pop-prior posteriors  (pmra_bp3m / pmdec_bp3m)
      row 1 — diffuse-prior posteriors (pmra_bp3m_free / pmdec_bp3m_free)
      row 2 — gas-predicted PMs from tilted-ring model on a dense sky grid
               (μ_pop + rot_offset evaluated at every grid point)

    Colour limits are computed from the data rows (rows 0 & 1) and reused
    for the gas row so all three share the same scale.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(stellar_csv_path)
    mem = df[df['is_member'].astype(bool)].copy()
    if len(mem) == 0:
        return

    ra_m  = mem['ra'].to_numpy(float)
    dec_m = mem['dec'].to_numpy(float)

    pmra_pop   = mem['pmra_bp3m'].to_numpy(float)
    pmdec_pop  = mem['pmdec_bp3m'].to_numpy(float)
    pmra_free  = mem['pmra_bp3m_free'].to_numpy(float)
    pmdec_free = mem['pmdec_bp3m_free'].to_numpy(float)

    # Rows 0 & 2 share limits from pop-prior data (narrow, comparable to gas model).
    # Row 1 (diffuse prior) gets its own wider limits.
    spread_ra_pop  = max(np.nanpercentile(np.abs(pmra_pop  - mu_pop[0]), 95), 0.001)
    spread_dec_pop = max(np.nanpercentile(np.abs(pmdec_pop - mu_pop[1]), 95), 0.001)
    spread_ra_free  = max(np.nanpercentile(np.abs(pmra_free  - mu_pop[0]), 95), 0.001)
    spread_dec_free = max(np.nanpercentile(np.abs(pmdec_free - mu_pop[1]), 95), 0.001)
    limits_pop  = [(mu_pop[0] - spread_ra_pop,  mu_pop[0] + spread_ra_pop),
                   (mu_pop[1] - spread_dec_pop, mu_pop[1] + spread_dec_pop)]
    limits_free = [(mu_pop[0] - spread_ra_free,  mu_pop[0] + spread_ra_free),
                   (mu_pop[1] - spread_dec_free, mu_pop[1] + spread_dec_free)]

    # Dense sky grid covering the field footprint
    pad = 0.02  # deg
    ra_lo,  ra_hi  = ra_m.min()  - pad, ra_m.max()  + pad
    dec_lo, dec_hi = dec_m.min() - pad, dec_m.max() + pad
    N_grid = 300
    ra_vec  = np.linspace(ra_lo,  ra_hi,  N_grid)
    dec_vec = np.linspace(dec_lo, dec_hi, N_grid)
    ra_grid, dec_grid = np.meshgrid(ra_vec, dec_vec)
    dmu_ra_grid, dmu_dec_grid = compute_rotation_offsets(
        ra_grid.ravel(), dec_grid.ravel(), gp)
    pmra_gas_grid  = (mu_pop[0] + dmu_ra_grid ).reshape(N_grid, N_grid)
    pmdec_gas_grid = (mu_pop[1] + dmu_dec_grid).reshape(N_grid, N_grid)

    # row_idx, label, pmra, pmdec, limits
    rows = [
        (0, 'pop prior',         pmra_pop,       pmdec_pop,       limits_pop),
        (1, 'diffuse prior',     pmra_free,       pmdec_free,      limits_free),
        (2, 'gas (tilted-ring)', pmra_gas_grid,  pmdec_gas_grid,  limits_pop),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(13, 13), constrained_layout=True)
    fig.suptitle(f'{field_name} — member PMs on sky (N={len(mem)})', fontsize=13)

    for row_idx, row_label, pmra_vals, pmdec_vals, lims in rows:
        for col, (pm_vals, pm_label, (vmin, vmax)) in enumerate([
            (pmra_vals,  r'$\mu_{\alpha^*}$ (mas/yr)', lims[0]),
            (pmdec_vals, r'$\mu_\delta$ (mas/yr)',     lims[1]),
        ]):
            ax = axes[row_idx, col]
            if row_idx == 2:
                sc = ax.pcolormesh(ra_vec, dec_vec, pm_vals, cmap='RdBu_r',
                                   vmin=vmin, vmax=vmax, rasterized=True)
            else:
                sc = ax.scatter(ra_m, dec_m, c=pm_vals, s=6, cmap='RdBu_r',
                                vmin=vmin, vmax=vmax, rasterized=True)
            plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.02, label=pm_label)
            ax.set_xlabel('RA (deg)')
            ax.set_ylabel('Dec (deg)')
            ax.set_title(f'{row_label}  —  {pm_label}')
            ax.invert_xaxis()

    out_path = output_dir / 'sky_pm_members.png'
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: sky_pm_members.png")


# ── Main entry point ───────────────────────────────────────────────────────────


def _posthoc_sigma_int_rot(bp3m_dir, output_pfr, mu, member_ids, rot_by_id):
    """Post-hoc intrinsic PM dispersion for the rotation model (per axis).

    Ported from run_pop_fit._posthoc_sigma_int, with one change that matters here: the
    residual is taken about mu_pop PLUS each star's modelled rotation offset, so what is
    measured is the scatter the rotation model fails to explain, not the rotation itself.

    With alignment, members, mu_pop and the rotation field frozen, maximise the profile
    likelihood  L(sigma) = prod_i N(pm_i - mu_pop - rot_i; 0, sigma_q_i^2 + sigma^2)
    over the members, using the UNSHRUNK per-star PMs from the source bp3m solve — the
    pop-fit member posteriors are shrunk toward mu_pop and would bias sigma low.
    """
    from scipy.optimize import minimize_scalar as _mins
    try:
        src = pd.read_csv(Path(bp3m_dir) / 'stellar_astrometry.csv',
                          dtype={'Gaia_id': np.int64})
    except FileNotFoundError:
        return None
    need = {'pmra_bp3m', 'pmdec_bp3m', 'sigma_pmra_bp3m', 'sigma_pmdec_bp3m',
            'n_hst_used', 'prior_fallback'}
    if not need.issubset(src.columns):
        print(f"  sigma_int: source table is missing {sorted(need - set(src.columns))} — skipped")
        return None
    from bp3m.star_flags import of_table as _misfit_of
    from bp3m.star_flags import n_detections_used as _n_used      # 12-27 (review 235): any telescope
    u = src[(_n_used(src) > 0) & ~src.prior_fallback.astype(bool) & ~_misfit_of(src)]      # 12-23 (audit SH-1)
    m = u[u.Gaia_id.isin(member_ids)].copy()
    # Per-star PMs/errors from THIS solve's diffuse-prior posteriors (its alignment and
    # pos_err_floor), not the source run's -- same fix as run_pop_fit (2026-09-25).
    _pm_src = 'source bp3m run (fallback)'
    try:
        pf = pd.read_csv(Path(output_pfr) / 'stellar_astrometry.csv', dtype={'Gaia_id': np.int64})
        if {'pmra_bp3m_free', 'sigma_pmra_bp3m_free'}.issubset(pf.columns):
            pf = pf[pf.Gaia_id.isin(set(m.Gaia_id))].set_index('Gaia_id')
            m = m.set_index('Gaia_id').loc[pf.index].reset_index()
            for ax in ('ra', 'dec'):
                m[f'pm{ax}_bp3m'] = pf[f'pm{ax}_bp3m_free'].to_numpy()
                m[f'sigma_pm{ax}_bp3m'] = pf[f'sigma_pm{ax}_bp3m_free'].to_numpy()
            _pm_src = 'this pop-fit solve, diffuse-prior posteriors'
    except FileNotFoundError:
        pass
    if len(m) < 20:
        print(f"  sigma_int: only {len(m)} usable members — skipped")
        return None
    _rot = np.array([rot_by_id.get(int(g), (0.0, 0.0)) for g in m['Gaia_id']], float)

    out = {'n_members_used': int(len(m)),
           'method': 'profile-MLE, frozen mu_pop/members/rotation, unshrunk PMs',
           'pm_source': _pm_src}
    _smad = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
    for _k, (ax, mu0) in enumerate((('ra', mu['mu_pop_ra_masyr']),
                                    ('dec', mu['mu_pop_dec_masyr']))):
        pm = m[f'pm{ax}_bp3m'].to_numpy(float)
        sq = m[f'sigma_pm{ax}_bp3m'].to_numpy(float)
        d  = pm - mu0 - _rot[:, _k]
        good = np.isfinite(d) & np.isfinite(sq) & (sq > 0)
        d, sq = d[good], sq[good]
        s_mad = _smad(d)
        dec_mad = float(np.sqrt(max(s_mad ** 2 - np.median(sq) ** 2, 0.0)))

        def _nll(sig):
            v = sq ** 2 + sig ** 2
            return 0.5 * np.sum(d ** 2 / v + np.log(v))
        res = _mins(_nll, bounds=(0.0, 1.0), method='bounded')
        s_hat = float(res.x if res.x > 1e-4 else 0.0)
        grid = np.linspace(0.0, 1.0, 2001)
        ok = np.array([_nll(g) for g in grid]) <= res.fun + 0.5
        lo, hi = (float(grid[ok][0]), float(grid[ok][-1])) if ok.any() else (s_hat, s_hat)
        out[f'sigma_int_{ax}_masyr'] = s_hat
        out[f'sigma_int_{ax}_68lo']  = lo
        out[f'sigma_int_{ax}_68hi']  = hi
        out[f'sigma_mad_{ax}']         = float(s_mad)
        out[f'sigma_mad_deconv_{ax}']  = dec_mad
        out[f'median_sigma_quoted_{ax}'] = float(np.median(sq))
        out[f'n_used_{ax}'] = int(good.sum())
        print(f"  sigma_int({ax}) about mu+rotation: MLE {s_hat*1e3:.1f} "
              f"[68%: {lo*1e3:.1f}-{hi*1e3:.1f}] uas/yr  "
              f"(MAD {s_mad*1e3:.1f}, deconv {dec_mad*1e3:.1f}, "
              f"med sigma_q {np.median(sq)*1e3:.1f})")
    _prior = mu.get('sigma_pm_masyr')
    if _prior:
        out['sigma_pm_prior_masyr'] = float(_prior)
        print(f"  (the value ASSUMED for this run was {_prior*1e3:.1f} uas/yr — "
              f"sigma_mu_pop scales with it)")
    out['rot_sign'] = mu.get('rot_sign')
    out['f_star_mult'] = mu.get('f_star_mult')
    with open(Path(output_pfr) / 'sigma_int.json', 'w') as _f:
        json.dump(out, _f, indent=2)
    print("  Saved: sigma_int.json")
    return out


def run_pop_fit_rotation(
    output_dir: Path,
    field_name: str,
    sigma_pm: float | None = None,
    mu_pop_prior_sigma: float = 0.5,
    n_iter_mu: int = 20,
    n_iter_joint: int = 20,
    n_iter_alpha: int = 20,
    alpha_damp: float = 0.5,
    member_sigma_clip: float = 3.0,
    pm_sys_floor: float = 0.25,
    max_sigma_free_pm: float = 3.0,
    fit_f: bool = True,
    fit_theta: bool = True,
    f_init: float = 1.0,
    n_iter_ft: int = 20,
    mu_pop_init: tuple[float, float] | None = None,
    plx_pop: float | None = None,
    sigma_plx_tot: float | None = None,
    fit_plx_offset: bool = False,
    plx_offset_prior_sigma: float = 0.1,
    lvd_key: str | None = None,
    lvd_dir: "Path | str | None" = None,
    no_plots: bool = False,
    use_qso_anchors: bool = True,
    qso_anchors_csv: "Path | str | list | None" = None,
    bp3m_results_name: "str | None" = None,
    pos_corr_table: "str | None" = None,
    pos_corr_model: "str | None" = None,
    pos_err_floor: "float | None" = None,
    member_seed_csv: "Path | str | None" = None,
    use_member_seed: bool = False,
    freeze_member_seed: bool = False,
    keep_untrusted_members: bool = False,
    d_kpc: "float | None" = None,
    rotation_sign: float = 1.0,
) -> Path:
    """
    Run rotation-model pop-fit for NGC_55 or NGC_300.

    Uses hardcoded galaxy parameters from GALAXY_PARAMS.
    For the first tests use fit_f=False, fit_theta=False (fixed rotation at
    f=1.0, theta=0.0).  Full f/θ fitting is a deferred extension.
    """
    from bp3m.data_loader_flc import load_image_data_flc
    from bp3m.data_loader_flc import build_index_maps, split_images_by_ccd
    from bp3m.solver import BP3MSolver
    from bp3m.pipeline.run_pop_fit import (
        _load_bp3m_outputs, _apply_bp3m_flags,
        _select_initial_members, _estimate_mu_pop_v1, _estimate_mu_pop,
        _compute_alpha_updates, _read_member_seed, _resolve_member_seed,
    )
    from bp3m.pipeline.qso_vetting import find_qso_anchors

    gp = GALAXY_PARAMS.get(_galaxy_key(field_name))
    if gp is None:
        raise ValueError(
            f"Unknown field '{field_name}'. "
            f"run_pop_fit_rotation only supports: {list(GALAXY_PARAMS)}"
        )

    # gp is the shared module-level table, so take a copy before overriding anything on it.
    gp = dict(gp)
    gp['rot_sign'] = float(rotation_sign)
    if d_kpc is not None:
        # The distance enters twice: it converts the tabulated V_rot (km/s) into a PM, and it
        # sets the parallax prior.  Keep them consistent, and keep the prior's FRACTIONAL width,
        # since that encodes the distance uncertainty rather than an absolute parallax error.
        _frac = gp['sigma_plx_tot'] / gp['plx_pop']
        gp['d_kpc']         = float(d_kpc)
        gp['plx_pop']       = 1.0 / float(d_kpc)          # mas, for d in kpc
        gp['sigma_plx_tot'] = _frac * gp['plx_pop']
        print(f"  d_kpc override: {d_kpc} kpc -> plx_pop={gp['plx_pop']:.4e} mas, "
              f"sigma_plx_tot={gp['sigma_plx_tot']:.4e} mas ({_frac*100:.1f}% width kept)")
    if rotation_sign != 1.0:
        print(f"  rotation_sign={rotation_sign:+.0f}: the transverse rotation field is "
              f"{'reversed' if rotation_sign < 0 else 'as tabulated'} (near-side choice)")

    if sigma_pm is None:
        sigma_pm = gp['sigma_pm_disp']
    if mu_pop_init is None:
        mu_pop_init = gp['mu_pop_init']

    _plx_pop       = plx_pop       if plx_pop       is not None else gp['plx_pop']
    _sigma_plx_tot = sigma_plx_tot if sigma_plx_tot is not None else gp['sigma_plx_tot']

    if lvd_key is not None:
        import os
        from bp3m.pipeline.run_pop_fit import _lookup_lvd
        _lvd_dir = (lvd_dir or os.environ.get('BP3M_LVD_DIR')
                    or str(Path.home() / 'data_bootes' / 'bp3m'
                           / 'local_volume_database' / 'data'))
        try:
            _lvd = _lookup_lvd(Path(_lvd_dir), lvd_key)
            if plx_pop       is None and 'plx_pop'       in _lvd: _plx_pop       = _lvd['plx_pop']
            if sigma_plx_tot is None and 'sigma_plx_tot' in _lvd: _sigma_plx_tot = _lvd['sigma_plx_tot']
            if mu_pop_init   is None and 'mu_pop_init'   in _lvd: mu_pop_init    = _lvd['mu_pop_init']
        except Exception as exc:
            print(f"WARNING: LVD lookup failed ({exc}); using GALAXY_PARAMS values.")

    plx_pop       = _plx_pop
    sigma_plx_tot = _sigma_plx_tot

    t_start    = time.time()
    data_root  = Path(output_dir)
    # Same convention as run_pop_fit: a suffixed source directory writes a suffixed output, so
    # comparison runs (e.g. BP3M_results_gdcnew) do not overwrite one another.
    if not bp3m_results_name:            # 12-02 (user): no v1 named -> the release's (BP3M_results / BP3M_results_dr4)
        bp3m_results_name = __import__('bp3m.gaia_release', fromlist=['default_upstream']).default_upstream(
            data_root / field_name, 'BP3M_results')
    bp3m_dir   = data_root / field_name / bp3m_results_name
    _sfx = ''
    if bp3m_results_name and bp3m_results_name != 'BP3M_results':
        _sfx = '_' + str(bp3m_results_name).replace('BP3M_results_', '')
    output_pfr = data_root / field_name / f'BP3M_pop_fit_rotation_results{_sfx}'
    output_pfr.mkdir(parents=True, exist_ok=True)

    # ── Read v1 run_config ─────────────────────────────────────────────────────
    _cfg_path = bp3m_dir / 'run_config.json'
    if not _cfg_path.exists():
        raise FileNotFoundError(
            f"BP3M_results/run_config.json not found at {_cfg_path}. Run bp3m first."
        )
    with open(_cfg_path) as _f:
        v1_cfg = json.load(_f)
    __import__('bp3m.gaia_release', fromlist=['adopt_upstream']).adopt_upstream(v1_cfg, 'bp3m-pop-fit-rotation', bp3m_dir.name)
    # 11-28 (audit A8 / F7): as run_pop_fit -- the alignment's result-affecting environment and model files, and its Gaia
    # model + files (resolve_inherited_files, then resolve_inherited, which runs check_zp_consistency)
    from bp3m import run_provenance as _prov
    from bp3m.gaia_model import resolve_inherited as _gm_resolve, resolve_inherited_files as _gm_resolve_files
    _prov.announce_gaia_env('bp3m-pop-fit-rotation')
    _prov.check_upstream(v1_cfg, 'bp3m-pop-fit-rotation', bp3m_dir.name)
    from bp3m import match_files as _mfr          # 11-29 (decision 9): the alignment's recorded cross-match files
    if _mfr.use_recorded(_cfg_path, 'bp3m-pop-fit-rotation'):
        _mfr.check_recorded_sha('bp3m-pop-fit-rotation')
    _gm_resolve_files(None, v1_cfg, 'bp3m-pop-fit-rotation', bp3m_dir.name)
    _gm_resolve(None, v1_cfg, 'bp3m-pop-fit-rotation', bp3m_dir.name)

    # Mirror the source run's position corrections unless overridden, so the rotation fit loads
    # catalogues exactly the way the alignment did. 'none' disables. Ported from run_pop_fit
    # 2026-09-22: without this the rotation fit silently ignored the learned GDC correction.
    if pos_corr_table is None:
        pos_corr_table = v1_cfg.get('pos_corr_table')
    elif str(pos_corr_table).lower() == 'none':
        pos_corr_table = None
    # 11-28 (fix 6 / F7): the learned GDC correction must be the alignment's (as run_pop_fit; a differing CLI value errors)
    from bp3m.pipeline.run_pop_fit import resolve_pos_corr_model_popfit as _rpcm
    pos_corr_model = _rpcm(v1_cfg, pos_corr_model, bp3m_dir.name)
    if pos_corr_table:
        print(f"  pos_corr_table: {', '.join(Path(t).name for t in str(pos_corr_table).split(',') if t.strip())}")
    if pos_corr_model:
        print(f"  pos_corr_model: {pos_corr_model}")

    v1_image_names      = v1_cfg.get('image_names', [])
    v1_split_ccd        = bool(v1_cfg.get('split_ccd', True))
    min_stars_split_ccd = int(v1_cfg.get('min_stars_split_ccd') or 20)   # v2 run_configs record null = default
    poly_order          = int(v1_cfg.get('poly_order', 1))

    # 11-28: inherit the source alignment's HST noise / prior model / sibling prior and its CLI-level prior widths, exactly
    # as run_pop_fit does (until 11-28 this path inherited none of them: the per-detector widths of --hst_prior_model
    # were replaced by the resolved global defaults, and the noise model / sibling prior were whatever the environment
    # held).  Old run_configs (no keys) are unchanged: environment as is + a WARNING; prior_hyperparams as before.
    inherit_hst_settings(v1_cfg, pos_corr_model, bp3m_dir.name)
    if 'prior_hyperparams_cli' in v1_cfg:
        _v1_hp = v1_cfg['prior_hyperparams_cli'] or {}
    else:
        _v1_hp = v1_cfg.get('prior_hyperparams', {})
        print("  WARNING: source run_config has no prior_hyperparams_cli (pre-11-27): its resolved global prior widths are used")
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
    print("BP3M pop-fit (rotation model)")
    print("─" * 60)
    print(f"  field={field_name}")
    _tring = gp.get('tilted_ring')
    _rot_desc = (f"tilted-ring ({len(_tring)} rings, "
                 f"Vrot={_tring[0,1]:.0f}–{_tring[-1,1]:.0f} km/s)"
                 if _tring is not None
                 else f"Vrot={gp.get('v_rot_flat','?')} km/s")
    print(f"  PA={gp['pa_deg']}°  i={gp['inc_deg']}°  "
          f"{_rot_desc}  d={gp['d_kpc']} kpc")
    print(f"  fit_f={fit_f}  fit_theta={fit_theta}")
    print(f"  σ_pm={sigma_pm} mas/yr  plx_pop={plx_pop} mas  "
          f"σ_plx_tot={sigma_plx_tot} mas")
    print(f"  μ_pop prior σ={mu_pop_prior_sigma} mas/yr  "
          f"member_sigma_clip={member_sigma_clip}  pm_sys_floor={pm_sys_floor} mas/yr")
    print(f"  n_iter: μ={n_iter_mu}  joint={n_iter_joint}  alpha={n_iter_alpha}  ft={n_iter_ft}")
    print(f"  poly_order={poly_order}  split_ccd={v1_split_ccd}  "
          f"v1 images={len(v1_image_names)}")

    # ── Load data ──────────────────────────────────────────────────────────────
    print(f"\n  Loading bp3m input data for '{field_name}'...")
    # Floor for this solve: mirror the source run (until 2026-09-25 the loader default of
    # 0.05 px was always used here); --pos_err_floor overrides it.
    _floor = __import__('bp3m.hst_noise', fromlist=['recorded_floor']).recorded_floor(v1_cfg, 'bp3m-pop-fit-rotation', Path(bp3m_dir).name, pos_err_floor)   # 12-23 (audit S6): no assumed 0.05
    print(f"  pos_err_floor: {_floor} px ({'override' if pos_err_floor is not None else 'source run'})")
    imgs, stars_per_image, gaia_catalog = load_image_data_flc(
        data_root, field_name,
        pos_corr_table=pos_corr_table, pos_corr_model=pos_corr_model,
        pos_err_floor=_floor, gaia_csv=v1_cfg.get('gaia_csv'),
        write_summary=False)   # audit PF-1: a population fit only reads the field
    if imgs is None or len(imgs) == 0:
        raise RuntimeError(f"No usable images found for '{field_name}'.")

    star_id_to_idx, image_names, star_in_image = build_index_maps(
        stars_per_image, gaia_catalog)

    if v1_image_names:
        v1_bases = set()
        for n in v1_image_names:
            base = n[:-3] if n.endswith(('_hi', '_lo')) else n
            v1_bases.add(base)
        image_names = [n for n in image_names if n in v1_bases]
    if not image_names:
        raise RuntimeError("No images remain after filtering to v1 image set.")

    filtered_spi = {n: stars_per_image[n] for n in image_names}

    observed_ids: set = set()
    for spi in filtered_spi.values():
        observed_ids.update(spi['Gaia_id'].values)
    gaia_catalog = (gaia_catalog[gaia_catalog['Gaia_id'].isin(observed_ids)]
                    .reset_index(drop=True))
    star_id_to_idx = {int(gid): i for i, gid in enumerate(gaia_catalog['Gaia_id'])}

    imgs = {n: imgs[n] for n in image_names}

    if v1_split_ccd:
        imgs, filtered_spi = split_images_by_ccd(
            imgs, filtered_spi, min_stars_per_ccd=min_stars_split_ccd)
        image_names = sorted(filtered_spi.keys())
        star_id_to_idx, image_names, star_in_image = build_index_maps(
            filtered_spi, gaia_catalog)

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
            print(f"  WARNING: {len(missing)} v1 images missing from loaded data: "
                  f"{sorted(missing)[:5]} ...")

    print(f"  Images: {len(image_names)}  ", end='')

    # ── QSO anchor loading ────────────────────────────────────────────────────
    _qso_sidx      = None
    _qso_pmra_mas  = None
    _qso_pmdec_mas = None
    _n_qso_anchors = 0

    _gaia_dir = data_root / field_name / _gaia_subdir()
    if use_qso_anchors:
        if qso_anchors_csv is not None:
            _anchor_paths = ([Path(qso_anchors_csv)]
                             if not isinstance(qso_anchors_csv, list)
                             else [Path(p) for p in qso_anchors_csv])
        else:
            _p = find_qso_anchors(_gaia_dir, field_name)
            _all = sorted(_gaia_dir.glob(f"{field_name}_*_qso_anchors{__import__('bp3m.pipeline.qso_vetting', fromlist=['anchors_tag']).anchors_tag()}.csv"),
                          key=lambda p: p.stat().st_mtime)
            _anchor_paths = _all if _all else ([_p] if _p and _p.exists() else [])

        _anchor_paths = [p for p in _anchor_paths if p.exists()]

        if _anchor_paths:
            try:
                _qdfs = [pd.read_csv(p, dtype={'source_id': 'int64'})
                         for p in _anchor_paths]
                _qdf = (pd.concat(_qdfs, ignore_index=True)
                        .drop_duplicates(subset=['source_id'])
                        .reset_index(drop=True)
                        if len(_qdfs) > 1 else _qdfs[0])
                _qdf_anchors = _qdf[_qdf['is_qso_anchor'].fillna(False)]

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

                _qso_idx_list, _qso_pmra_list, _qso_pmdec_list = [], [], []
                for _, _row in _qdf_anchors.iterrows():
                    _sidx = star_id_to_idx.get(int(_row['source_id']))
                    if _sidx is not None:
                        _qso_idx_list.append(_sidx)
                        _qso_pmra_list.append(float(_row['pmra_aberr_uas']) * 1e-3)
                        _qso_pmdec_list.append(float(_row['pmdec_aberr_uas']) * 1e-3)
                if _qso_idx_list:
                    _qso_sidx      = np.array(_qso_idx_list,  dtype=int)
                    _qso_pmra_mas  = np.array(_qso_pmra_list, dtype=float)
                    _qso_pmdec_mas = np.array(_qso_pmdec_list, dtype=float)
                    _n_qso_anchors = len(_qso_sidx)
                print(f"    In HST field (in solver):     {_n_qso_anchors}  "
                      + ("← tight σ_κ prior applied" if _n_qso_anchors > 0
                         else "(none in HST FOV — prior not applied)"))
            except Exception as _qexc:
                print(f"  WARNING: could not load QSO anchors — {_qexc}")
        else:
            print("  QSO anchor file not found; re-run from Phase 1 to generate it")
    else:
        print("  QSO anchors disabled (--no_qso_anchors)")

    # ── Build solver ──────────────────────────────────────────────────────────
    solver = BP3MSolver(imgs, filtered_spi, gaia_catalog,
                        star_id_to_idx, image_names, star_in_image,
                        poly_order=poly_order,
                        prior_sigma_rot_deg=v1_prior_sigma_rot_deg,
                        prior_sigma_scale=v1_prior_sigma_scale,
                        prior_sigma_skew=v1_prior_sigma_skew,
                        prior_sigma_pointing=v1_prior_sigma_pointing,
                        prior_sigma_pair_rot_deg=v1_prior_sigma_pair_rot_deg,
                        prior_sigma_pair_scale=v1_prior_sigma_pair_scale,
                        prior_sigma_pair_skew=v1_prior_sigma_pair_skew,
                        prior_sigma_pair_pointing=v1_prior_sigma_pair_pointing,
                        use_pair_prior=v1_use_pair_prior,
                        fit_chip_offset=v1_fit_chip_offset,
                        prior_sigma_chip_px=v1_prior_sigma_chip_px)
    print(f"Stars: {solver.n_stars}  N_R/image: {solver.N_R}")

    # ── Load v1 r_hat and alpha ────────────────────────────────────────────────
    print("\n  Loading v1 alignment parameters (r_hat, alpha)...")
    r_bp3m = _load_bp3m_outputs(bp3m_dir, image_names, solver.N_R, solver)
    solver._update_R(r_bp3m)
    solver._update_geometry(r_bp3m, solver.v_survey)

    # ── Load v1 bp3m posteriors for initial membership ────────────────────────
    v1_astrom_path = bp3m_dir / 'stellar_astrometry.csv'
    v_bp3m = solver.v_survey.copy()

    _pmra_init       = gaia_catalog['pmra'].to_numpy(float).copy()
    _pmdec_init      = gaia_catalog['pmdec'].to_numpy(float).copy()
    _sig_pmra_init   = gaia_catalog['pmra_error'].to_numpy(float).copy()
    _sig_pmdec_init  = gaia_catalog['pmdec_error'].to_numpy(float).copy()
    _corr_pm_init    = (gaia_catalog['pmra_pmdec_corr'].to_numpy(float).copy()
                        if 'pmra_pmdec_corr' in gaia_catalog.columns
                        else np.zeros(solver.n_stars))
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
                _sig_pmra_init  = np.where(np.isfinite(_sig_pmra_init),
                                           _sig_pmra_init,  _gaia_sig_pmra)
                _sig_pmdec_init = np.where(np.isfinite(_sig_pmdec_init),
                                           _sig_pmdec_init, _gaia_sig_pmdec)
                _corr_pm_init   = np.where(np.isfinite(_corr_pm_init),
                                           _corr_pm_init,   _gaia_corr_pm)
        except Exception as _exc:
            print(f"  WARNING: could not load v1 posteriors — {_exc}")

    # ── Apply v1 use_for_fit flags ─────────────────────────────────────────────
    print("\n  Applying v1 detection flags...")
    _apply_bp3m_flags(bp3m_dir, solver, image_names)

    # ── Count HST detections per star ─────────────────────────────────────────
    _n_hst_det = np.zeros(solver.n_stars, dtype=int)
    for img in image_names:
        d = solver._img_data.get(img)
        if d is None:
            continue
        _use_a = d.get('use_for_astrom', d['use_for_fit'])
        np.add.at(_n_hst_det, d['sidx'][_use_a], 1)

    # ── Bootstrap μ_pop ────────────────────────────────────────────────────────
    _mu_init_arr = np.array([float(mu_pop_init[0]), float(mu_pop_init[1])])
    if _v1_pm_loaded:
        _pmra_v1_only  = np.where(_v1_matched, _pmra_init,  np.nan)
        _pmdec_v1_only = np.where(_v1_matched, _pmdec_init, np.nan)
    else:
        _pmra_v1_only  = _pmra_init
        _pmdec_v1_only = _pmdec_init

    print(f"\n  Skipping bootstrap — using --mu_pop_init directly: "
          f"({_mu_init_arr[0]:+.4f}, {_mu_init_arr[1]:+.4f}) mas/yr")
    _mu_boot = _mu_init_arr.copy()

    # ── Initial member selection ───────────────────────────────────────────────
    print("\n  Selecting initial members from v1 bp3m PMs...")
    # A hand-drawn member seed replaces the sigma-clip selection (the phases still refine
    # membership; frozen means remove-only). Ported from run_pop_fit 2026-09-22 together with the
    # September fixes that stopped seed members being dropped by the free-PM rule.
    member_seed_csv = _resolve_member_seed(data_root, field_name, 'v1',
                                           member_seed_csv, use_member_seed,
                                           freeze_member_seed)
    if member_seed_csv is not None:
        _seed_path = Path(member_seed_csv)
        _seed_ids, _ = _read_member_seed(_seed_path)
        _found  = [star_id_to_idx[g] for g in _seed_ids if g in star_id_to_idx]
        _n_miss = len(_seed_ids) - len(_found)
        member_sidx = np.array(sorted(_found), dtype=int)
        print(f"\n  Initial members from seed CSV {_seed_path.name}: {len(member_sidx)} matched"
              + (f"  ({_n_miss} seed IDs not in this field's star list)" if _n_miss else ""))
        if len(member_sidx) < 3:
            raise RuntimeError(
                f"member_seed_csv matched only {len(member_sidx)} stars — check the field.")
        if freeze_member_seed:
            # With a frozen seed the free-PM quality rule must not remove members: a seed star with
            # a poorly constrained free PM is still a member by construction. The chi2 clip stays.
            max_sigma_free_pm = float('inf')
            print("  freeze_member_seed: seed membership is remove-only; "
                  "max_sigma_free_pm disabled")
    else:
        member_sidx = _select_initial_members(
            _pmra_v1_only, _pmdec_v1_only,
            _sig_pmra_init, _sig_pmdec_init, _corr_pm_init,
            _mu_boot, member_sigma_clip, sigma_pm, pm_sys_floor)
        print(f"  Initial members: {len(member_sidx)}")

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
            member_sidx = np.setdiff1d(np.asarray(member_sidx, int), _qso_bar_sidx)

    # Membership (seeded, frozen or sigma-clipped) never bypasses the bad-data mask: a star
    # the solver will not trust for alignment (Gaia RUWE > 1.4; NaN RUWE = 2p stays trusted)
    # is not a member either.  A seed lists LIKELY members; it does not make their astrometry
    # good (user 2026-10-12: 22 NGC_55 seed members with RUWE > 1.4 moved mu_pop,dec by
    # ~-30 uas/yr and made it depend on the position floor).
    _untrusted_sidx = None
    if not keep_untrusted_members:
        _untrusted_sidx = np.where(~np.asarray(solver.gaia_trustworthy, bool))[0]
        _n_bar = len(np.intersect1d(np.asarray(member_sidx, int), _untrusted_sidx))
        member_sidx = np.setdiff1d(np.asarray(member_sidx, int), _untrusted_sidx)
        print(f"  member quality mask: {len(_untrusted_sidx)} untrusted stars (solver trust rule: DR3 RUWE/excess-noise, DR4 q0 ref_ok) "
              f"barred from membership; {_n_bar} initial member(s) removed, "
              f"{len(member_sidx)} remain")
    # 12-23 (audit SH-1): stars whose HST detections disagree with each other in the source alignment (bp3m.star_flags) are barred
    # from membership as well, whatever keep_untrusted_members says.
    from bp3m.star_flags import ids_of_file as _misfit_ids
    _mf_sidx = np.where(np.isin(gaia_catalog['Gaia_id'].to_numpy(np.int64), _misfit_ids(Path(bp3m_dir) / 'stellar_astrometry.csv')))[0]
    _n_bar_mf = len(np.intersect1d(np.asarray(member_sidx, int), _mf_sidx))
    member_sidx = np.setdiff1d(np.asarray(member_sidx, int), _mf_sidx)
    print(f"  member quality mask: {len(_mf_sidx)} star(s) with inconsistent HST detections (hst_misfit, source run {Path(bp3m_dir).name}) "
          f"barred from membership; {_n_bar_mf} initial member(s) removed, {len(member_sidx)} remain")
    _untrusted_sidx = _mf_sidx if _untrusted_sidx is None else np.union1d(_untrusted_sidx, _mf_sidx)

    # ── μ_pop prior ────────────────────────────────────────────────────────────
    _extra = sigma_pm ** 2 + pm_sys_floor ** 2
    _mem_pm_ra   = _pmra_v1_only[member_sidx]
    _mem_pm_dec  = _pmdec_v1_only[member_sidx]
    _mem_sig_ra  = _sig_pmra_init[member_sidx]
    _mem_sig_dec = _sig_pmdec_init[member_sidx]
    _fin_m = np.isfinite(_mem_pm_ra) & np.isfinite(_mem_pm_dec)
    if _fin_m.sum() >= 3:
        _wra  = 1.0 / (_mem_sig_ra[_fin_m]  ** 2 + _extra)
        _wdec = 1.0 / (_mem_sig_dec[_fin_m] ** 2 + _extra)
        _mu_ra_v1   = float(np.sum(_wra  * _mem_pm_ra[_fin_m])  / np.sum(_wra))
        _mu_dec_v1  = float(np.sum(_wdec * _mem_pm_dec[_fin_m]) / np.sum(_wdec))
        _unc_ra_v1  = float(1.0 / np.sqrt(np.sum(_wra)))
        _unc_dec_v1 = float(1.0 / np.sqrt(np.sum(_wdec)))
        mu_pop_prior = np.array([_mu_ra_v1, _mu_dec_v1])
    else:
        print("  WARNING: too few members; using bootstrap center as prior")
        mu_pop_prior = _mu_boot.copy()
        _unc_ra_v1 = _unc_dec_v1 = 0.0
    _n_prior_members = int(_fin_m.sum())
    print(f"  μ_pop prior from v1 members (N={_n_prior_members}): "
          f"({mu_pop_prior[0]:+.4f} ± {_unc_ra_v1:.4f}, "
          f"{mu_pop_prior[1]:+.4f} ± {_unc_dec_v1:.4f}) mas/yr  "
          f"[prior σ = ±{mu_pop_prior_sigma:.2f} mas/yr]")

    C_pop_prior_inv = np.eye(2) / mu_pop_prior_sigma ** 2
    mu_pop_current  = mu_pop_prior.copy()

    solver.gaia_n_hst_used[:] = 0
    for _img in image_names:
        _d = solver._img_data.get(_img)
        if _d is None:
            continue
        _use_any = _d['use_for_fit'] | _d.get('use_for_astrom', _d['use_for_fit'])
        np.add.at(solver.gaia_n_hst_used, _d['sidx'][_use_any], 1)

    # ── Precompute rotation offsets ────────────────────────────────────────────
    f_current     = float(f_init)
    theta_current = 0.0
    gaia_ra  = gaia_catalog['ra'].to_numpy(float)
    gaia_dec = gaia_catalog['dec'].to_numpy(float)
    rot_ra, rot_dec = compute_rotation_offsets(
        gaia_ra, gaia_dec, gp, f=f_current, theta_offset=theta_current)
    print(f"\n  Rotation offsets (f={f_current}, θ={np.degrees(theta_current):.1f}°): "
          f"rms(Δμ_ra*)={np.std(rot_ra):.4f}  "
          f"rms(Δμ_dec)={np.std(rot_dec):.4f} mas/yr")

    # ── Shared parallax zero-point offset (user 2026-10-20; same as run_pop_fit): member prior N(plx_pop + delta, sigma_plx_tot^2),
    # one delta per field, re-estimated after every solve from the members' free posteriors.
    _plx = {'eff': float(plx_pop), 'off': 0.0, 'sig': float('nan'), 'n': 0, 'hist': []}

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
        print(f"    parallax offset: delta={off * 1e3:+.4f} ± {sig * 1e3:.4f} uas (n={int(ok.sum())} members; plx_pop_eff={_plx['eff']:.6f} mas)")

    # ── Convenience wrapper ────────────────────────────────────────────────────
    def _solve(member_sidx_arg, mu_pop_arg, r_arg,
               fix_r_arg=False, z_weights_arg=None,
               fit_f_arg=False, fit_theta_arg=False,
               f_arg=1.0, theta_arg=0.0):
        return _joint_solve_pop_rot(
            solver, image_names,
            member_sidx_arg, mu_pop_arg,
            sigma_pm, _plx['eff'], sigma_plx_tot,
            C_pop_prior_inv, mu_pop_prior,
            r_arg, fix_r=fix_r_arg, z_weights=z_weights_arg,
            qso_sidx=_qso_sidx,
            qso_pmra=_qso_pmra_mas,
            qso_pmdec=_qso_pmdec_mas,
            rot_ra=rot_ra,
            rot_dec=rot_dec,
            fit_f=fit_f_arg, fit_theta=fit_theta_arg,
            f_current=f_arg, theta_current=theta_arg,
            gp=gp, gaia_ra=gaia_ra, gaia_dec=gaia_dec,
        )

    def _free_posterior(a_arg, C_vT_arg, msidx_arg, mu_pop_arg):
        return _compute_free_stellar_posterior_rot(
            a_arg, C_vT_arg, msidx_arg,
            sigma_pm, sigma_plx_tot, mu_pop_arg, _plx['eff'],
            solver._C_VG_inv_per_star, rot_ra, rot_dec)

    # Freeze semantics, matching run_pop_fit: the phases may REMOVE stars from the
    # seed-defined group but never add stars from outside it.  Without this the
    # re-selection grew NGC_55 from the 1052 seed members to 1204 (2026-09-22).
    _seed_frozen_sidx = (np.asarray(member_sidx, int).copy()
                         if (freeze_member_seed and member_seed_csv is not None) else None)
    if _seed_frozen_sidx is not None:
        print(f"  Freeze: membership restricted to the {len(_seed_frozen_sidx)} "
              f"seed stars (phases can remove, never add)")

    def _select_members(a_free_arg, mu_pop_arg, C_free_arg):
        _sidx = _select_members_from_a_rot(
            a_free_arg, mu_pop_arg, _n_hst_det, C_free_arg,
            sigma_pm, rot_ra, rot_dec,
            sigma_clip=member_sigma_clip,
            max_sigma_free_pm=max_sigma_free_pm,
            pm_sys_floor=pm_sys_floor)
        if _seed_frozen_sidx is not None:
            _sidx = np.intersect1d(_sidx, _seed_frozen_sidx)
        if _qso_bar_sidx is not None:
            _sidx = np.setdiff1d(_sidx, _qso_bar_sidx)
        if _untrusted_sidx is not None:
            _sidx = np.setdiff1d(_sidx, _untrusted_sidx)
        return _sidx

    # ── Phase 1: μ-only solve ─────────────────────────────────────────────────
    print(f"\n  Phase 1: μ-only solve ({n_iter_mu} iterations, r fixed)...")
    r_current = r_bp3m.copy()
    C_shared_mu = None
    for mu_iter in range(n_iter_mu):
        _, mu_pop_new, _, _, C_shared_mu, C_vT, a_arr, _, _ = _solve(
            member_sidx, mu_pop_current, r_current, fix_r_arg=True)
        delta_mu = float(np.max(np.abs(mu_pop_new - mu_pop_current)))
        _mu_pop_used = mu_pop_current.copy()
        mu_pop_current = mu_pop_new
        _a_free, _C_free = _free_posterior(a_arr, C_vT, member_sidx, _mu_pop_used)
        _update_plx_offset(_a_free, _C_free, member_sidx)
        member_sidx = _select_members(_a_free, mu_pop_current, _C_free)
        print(f"    iter {mu_iter + 1}/{n_iter_mu}: "
              f"μ_pop=({mu_pop_current[0]:+.4f}, {mu_pop_current[1]:+.4f}) mas/yr  "
              f"Δμ={delta_mu:.4e}  members={len(member_sidx)}")
        if delta_mu < 1e-6:
            print(f"    Converged.")
            break

    if C_shared_mu is not None:
        sigma_mu_1 = np.sqrt(np.diag(C_shared_mu))
        print(f"  Phase 1 final: μ_pop=({mu_pop_current[0]:+.4f} ± {sigma_mu_1[0]:.4f}, "
              f"{mu_pop_current[1]:+.4f} ± {sigma_mu_1[1]:.4f}) mas/yr")

    # ── Phase 2: joint solve ─────────────────────────────────────────────────
    print(f"\n  Phase 2: joint solve ({n_iter_joint} iterations)...")
    C_shared_joint = None
    for jt_iter in range(n_iter_joint):
        r_new, mu_pop_new, _, _, C_shared_joint, C_vT, a_arr, _, _ = _solve(
            member_sidx, mu_pop_current, r_current)
        delta_r  = float(np.max(np.abs(r_new - r_current)))
        delta_mu = float(np.max(np.abs(mu_pop_new - mu_pop_current)))
        _mu_pop_used = mu_pop_current.copy()
        r_current      = r_new
        mu_pop_current = mu_pop_new
        _a_free, _C_free = _free_posterior(a_arr, C_vT, member_sidx, _mu_pop_used)
        _update_plx_offset(_a_free, _C_free, member_sidx)
        member_sidx = _select_members(_a_free, mu_pop_current, _C_free)
        print(f"    iter {jt_iter + 1}/{n_iter_joint}: "
              f"μ_pop=({mu_pop_current[0]:+.4f}, {mu_pop_current[1]:+.4f})  "
              f"Δr={delta_r:.3e}  Δμ={delta_mu:.3e}  members={len(member_sidx)}")
        solver._update_R(r_current)
        solver._update_geometry(r_current, a_arr)
        if delta_r < 1e-6 and delta_mu < 1e-6:
            print(f"    Converged.")
            break

    # ── Phase 3: joint solve + alpha update ───────────────────────────────────
    if n_iter_alpha > 0:
        print(f"\n  Phase 3: joint solve + alpha update ({n_iter_alpha} iterations)...")
        C_shared_joint_p3 = C_shared_joint
        for al_iter in range(n_iter_alpha):
            r_new, mu_pop_new, _, _, C_shared_joint_p3, C_vT, a_arr, _, _ = _solve(
                member_sidx, mu_pop_current, r_current)
            solver._update_R(r_new)
            solver._update_geometry(r_new, a_arr)

            alpha_info = _compute_alpha_updates(solver, image_names, r_new, a_arr,
                                                alpha_damp=alpha_damp)

            delta_r     = float(np.max(np.abs(r_new - r_current)))
            delta_mu    = float(np.max(np.abs(mu_pop_new - mu_pop_current)))
            _mu_pop_used = mu_pop_current.copy()
            r_current      = r_new
            mu_pop_current = mu_pop_new
            _a_free, _C_free = _free_posterior(a_arr, C_vT, member_sidx, _mu_pop_used)
            _update_plx_offset(_a_free, _C_free, member_sidx)
            member_sidx = _select_members(_a_free, mu_pop_current, _C_free)

            delta_alpha_max = (max(abs(ai[5] - ai[3]) for ai in alpha_info)
                               if alpha_info else 0.0)
            print(f"    iter {al_iter + 1}/{n_iter_alpha}: "
                  f"μ_pop=({mu_pop_current[0]:+.4f}, {mu_pop_current[1]:+.4f})  "
                  f"Δr={delta_r:.3e}  Δμ={delta_mu:.3e}  "
                  f"Δα_max={delta_alpha_max:.3e}  members={len(member_sidx)}")
            if delta_r < 1e-6 and delta_mu < 1e-6 and delta_alpha_max < 1e-4:
                print(f"    Converged.")
                break

        C_shared_joint = C_shared_joint_p3

    # ── Phase 4: free f/θ fitting ─────────────────────────────────────────────
    C_shared_ft = None
    sigma_f_final = sigma_theta_final = np.nan
    if (fit_f or fit_theta) and n_iter_ft > 0:
        print(f"\n  Phase 4: f/θ fitting ({n_iter_ft} iterations, r fixed, members frozen)...")
        # Member set is frozen during f/θ inner optimization.
        # Hard chi² thresholding makes membership discontinuous in f/θ space, causing
        # oscillation if we re-select each iteration.  One re-selection runs at the end.
        _member_sidx_ft = member_sidx.copy()
        for ft_iter in range(n_iter_ft):
            _, mu_pop_new, f_new, theta_new, C_shared_ft, C_vT, a_arr, _, _ = _solve(
                _member_sidx_ft, mu_pop_current, r_current,
                fix_r_arg=True,
                fit_f_arg=fit_f, fit_theta_arg=fit_theta,
                f_arg=f_current, theta_arg=theta_current)
            delta_mu    = float(np.max(np.abs(mu_pop_new - mu_pop_current)))
            delta_f     = abs(f_new     - f_current)     if fit_f     else 0.0
            delta_theta = abs(theta_new - theta_current) if fit_theta else 0.0
            _mu_pop_used = mu_pop_current.copy()
            # Snapshot the rot offsets the solve just baked into a_arr, BEFORE
            # recomputing them with the updated (f, theta): the free-posterior
            # strip below must remove exactly what was added.
            _rot_ra_used, _rot_dec_used = rot_ra, rot_dec
            mu_pop_current = mu_pop_new
            f_current      = f_new
            theta_current  = theta_new
            rot_ra, rot_dec = compute_rotation_offsets(
                gaia_ra, gaia_dec, gp, f=f_current, theta_offset=theta_current)
            print(f"    iter {ft_iter + 1}/{n_iter_ft}: "
                  f"μ_pop=({mu_pop_current[0]:+.4f}, {mu_pop_current[1]:+.4f})  "
                  f"f={f_current:.4f}  θ={np.degrees(theta_current):+.3f}°  "
                  f"Δμ={delta_mu:.3e}  Δf={delta_f:.3e}")
            if delta_mu < 1e-6 and delta_f < 1e-6 and delta_theta < 1e-8:
                print(f"    Converged.")
                break
        # Final member re-selection using converged (f, θ).
        # STRIP with what the last solve baked in (_mu_pop_used and the
        # pre-update rot offsets) — the _free_posterior closure late-binds
        # rot_ra/rot_dec, which were just recomputed with the NEW (f, θ), so it
        # cannot be used here.  SELECT against the updated model, as every
        # other phase does.  Negligible when Phase 4 converged; wrong by the
        # last step size when n_iter_ft was exhausted.
        _a_free, _C_free = _compute_free_stellar_posterior_rot(
            a_arr, C_vT, _member_sidx_ft,
            sigma_pm, sigma_plx_tot, _mu_pop_used, _plx['eff'],
            solver._C_VG_inv_per_star, _rot_ra_used, _rot_dec_used)
        _update_plx_offset(_a_free, _C_free, _member_sidx_ft)
        member_sidx = _select_members(_a_free, mu_pop_current, _C_free)
        print(f"  Phase 4 final member re-selection: {len(member_sidx)}")

        if C_shared_ft is not None:
            n_ext = int(fit_f) + int(fit_theta)
            # C_shared_ft is (2+n_ext, 2+n_ext); f is [2], θ is [2 or 3]
            if fit_f:
                sigma_f_final = float(np.sqrt(max(C_shared_ft[2, 2], 0.0)))
            if fit_theta:
                _it = 3 if fit_f else 2
                sigma_theta_final = float(np.sqrt(max(C_shared_ft[_it, _it], 0.0)))

    n_r = len(image_names) * solver.N_R
    # When Phase 4 ran, mu_pop_current came from the (mu, f, theta) solves, so
    # its uncertainty is the Phase-4 covariance's mu block — which also carries
    # the mu/f/theta degeneracy.  The Phase-2/3 joint covariance is stale then.
    if C_shared_ft is not None:
        sigma_mu_joint = np.sqrt(np.maximum(np.diag(C_shared_ft[:2, :2]), 0.0))
    elif C_shared_joint is not None:
        sigma_mu_joint = np.sqrt(np.diag(C_shared_joint[n_r:, n_r:]))
    else:
        sigma_mu_joint = np.array([np.nan, np.nan])
    print(f"\n  Final: μ_pop=({mu_pop_current[0]:+.4f} ± {sigma_mu_joint[0]:.4f}, "
          f"{mu_pop_current[1]:+.4f} ± {sigma_mu_joint[1]:.4f}) mas/yr")
    print(f"  f={f_current:.4f} ± {sigma_f_final:.4f}  "
          f"θ={np.degrees(theta_current):+.3f}° ± {np.degrees(sigma_theta_final):.3f}°")
    print(f"  Final members: {len(member_sidx)}")

    # ── Rotation-model goodness of fit ─────────────────────────────────────────
    # The near-side choice reverses the whole transverse field, so the members' own PMs
    # can decide it: compare the member chi2 about (mu_pop + rotation) with the chi2 about
    # mu_pop alone.  Only the measurement covariance and the intrinsic dispersion enter —
    # not pm_sys_floor, which exists to make member SELECTION forgiving and would swamp a
    # rotation signal of order V/(4.74 d) ~ 10 uas/yr.
    _chi2_rot = _chi2_norot = float('nan')
    try:
        _a_gof, _C_gof = _free_posterior(a_arr, C_vT, member_sidx, mu_pop_current)
        _pm  = _a_gof[member_sidx, 2:4]
        _Cpm = _C_gof[member_sidx, 2:4, 2:4].copy()
        _Cpm[:, 0, 0] += sigma_pm ** 2
        _Cpm[:, 1, 1] += sigma_pm ** 2
        _Cinv = np.linalg.inv(_Cpm)
        _exp_rot = np.column_stack([mu_pop_current[0] + rot_ra[member_sidx],
                                    mu_pop_current[1] + rot_dec[member_sidx]])
        _exp_flat = np.broadcast_to(mu_pop_current, _exp_rot.shape)
        _good = np.all(np.isfinite(_pm), axis=1) & np.all(np.isfinite(_Cpm), axis=(1, 2))
        for _tag, _exp in (('rot', _exp_rot), ('norot', _exp_flat)):
            _d = (_pm - _exp)[_good]
            _c = float(np.sum(np.einsum('ni,nij,nj->n', _d, _Cinv[_good], _d)) / (2 * _good.sum()))
            if _tag == 'rot':
                _chi2_rot = _c
            else:
                _chi2_norot = _c
        print(f"  Rotation goodness of fit on {int(_good.sum())} members: "
              f"chi2/2N = {_chi2_rot:.4f} with rotation, {_chi2_norot:.4f} without "
              f"(delta = {_chi2_rot - _chi2_norot:+.4f}, sign={gp.get('rot_sign', 1.0):+.0f})")
    except Exception as _gof_exc:
        print(f"  WARNING: rotation goodness-of-fit diagnostic failed — {_gof_exc}")

    # ── Final posterior pass ───────────────────────────────────────────────────
    print("\n  Final posterior pass...")
    _, _, _, _, C_shared_final, C_vT_final, v_mean, _, K_img_final = _solve(
        member_sidx, mu_pop_current, r_current)

    # ── Analytic marginalised posteriors ──────────────────────────────────────
    print("\n  Computing analytic marginalised posteriors...")
    C_r    = C_shared_final[:n_r, :n_r]
    C_mu   = C_shared_final[n_r:, n_r:]
    C_r_mu = C_shared_final[:n_r, n_r:]

    v_mean_marg, v_cov_r = solver.compute_analytic_posteriors(
        r_current, C_r, v_mean, K_img_final, C_vT_final)

    nr      = solver.N_R
    n_r_tot = nr * solver.n_images
    K_all   = np.zeros((solver.n_stars, 5, n_r_tot))
    for _j, _img in enumerate(solver.image_names):
        if K_img_final.get(_img) is None:
            continue
        _d = solver._img_data[_img]
        _use = _d['use_for_fit'] | _d.get('use_for_astrom', _d['use_for_fit'])
        if not _use.any():
            continue
        _sidx = _d['sidx'][_use]
        np.add.at(K_all[:, :, _j * nr:_j * nr + nr], _sidx, K_img_final[_img][_use])

    CvT_K = np.einsum('nij,njk->nik', C_vT_final, K_all)

    B_all = np.zeros((solver.n_stars, 5, 2))
    B_all[member_sidx] = (sigma_pm ** -2) * C_vT_final[member_sidx, :, 2:4]

    C_extra_mu    = np.einsum('nik,kl,njl->nij', B_all, C_mu, B_all)
    C_extra_cross = (np.einsum('nik,kl,njl->nij', CvT_K, C_r_mu,   B_all) +
                     np.einsum('nik,kl,njl->nij', B_all,  C_r_mu.T, CvT_K))
    v_cov      = v_cov_r + C_extra_cross + C_extra_mu
    v_cov_full = v_cov + C_vT_final

    # ── Diffuse-prior reference posteriors ─────────────────────────────────────
    print("\n  Computing diffuse-prior (free) stellar posteriors...")
    _, _, _, _, _, C_vT_free_sol, v_mean_free_cond, _, K_img_free = _solve(
        np.array([], dtype=int), mu_pop_current, r_current, fix_r_arg=True)
    v_mean_free_marg, v_cov_free_sol = solver.compute_analytic_posteriors(
        r_current, C_r, v_mean_free_cond, K_img_free, C_vT_free_sol)

    # ── Save results ───────────────────────────────────────────────────────────
    print("\n  Saving results...")

    from bp3m.pipeline.run_alignment import compute_chi2_per_star

    # image_transformations.csv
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

    # stellar_astrometry.csv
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
    _vcf = v_cov_free_sol + C_vT_free_sol
    g['sigma_pmra_bp3m_free']    = np.sqrt(np.maximum(_vcf[:, 2, 2], 0.0))
    g['sigma_pmdec_bp3m_free']   = np.sqrt(np.maximum(_vcf[:, 3, 3], 0.0))
    g['corr_pmra_pmdec_free']    = _vcf[:, 2, 3] / np.sqrt(np.maximum(_vcf[:, 2, 2] * _vcf[:, 3, 3], 1e-30))

    _is_member_arr = np.zeros(solver.n_stars, dtype=bool)
    if member_sidx is not None and len(member_sidx) > 0:
        _is_member_arr[member_sidx] = True
    g['is_member'] = _is_member_arr

    # Rotation model columns
    g['rot_pm_ra_masyr']  = rot_ra
    g['rot_pm_dec_masyr'] = rot_dec

    g.to_csv(output_pfr / 'stellar_astrometry.csv', index=False)
    print(f"  Saved: stellar_astrometry.csv  "
          f"({len(g)} stars, {solver.gaia_n_hst_used.sum()} HST detections)")

    # Covariance arrays
    np.save(output_pfr / 'v_cov_marginalised.npy', v_cov)
    np.save(output_pfr / 'C_vT.npy',              C_vT_final)
    np.save(output_pfr / 'C_r.npy',               C_r)
    np.save(output_pfr / 'C_joint.npy',            C_shared_final)
    print(f"  Saved: v_cov_marginalised.npy, C_vT.npy, C_r.npy, C_joint.npy")

    # Detection flags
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

    # Per-detection GDC residuals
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

    # mu_pop.json (with rotation model fields)
    _C_mu_out = C_shared_final[n_r:, n_r:]
    _corr_mu = (float(_C_mu_out[0, 1] / (sigma_mu_joint[0] * sigma_mu_joint[1]))
                if (sigma_mu_joint[0] > 0 and sigma_mu_joint[1] > 0) else 0.0)

    _g_pmra  = solver.v_survey[member_sidx, 2]
    _g_pmdec = solver.v_survey[member_sidx, 3]
    _g_C_pm  = solver.C_survey[member_sidx][:, 2:4, 2:4]
    _g_ok    = (np.isfinite(_g_pmra) & np.isfinite(_g_pmdec) &
                np.isfinite(_g_C_pm[:, 0, 0]) & (_g_C_pm[:, 0, 0] > 0) &
                np.isfinite(_g_C_pm[:, 1, 1]) & (_g_C_pm[:, 1, 1] > 0))
    if _g_ok.sum() >= 2:
        _Lambda_g = np.zeros((2, 2))
        _h_g      = np.zeros(2)
        for _k in np.where(_g_ok)[0]:
            _C_k     = _g_C_pm[_k].copy()
            _C_k[0, 0] += sigma_pm ** 2
            _C_k[1, 1] += sigma_pm ** 2
            _Ci  = np.linalg.inv(_C_k)
            _Lambda_g += _Ci
            _h_g      += _Ci @ np.array([_g_pmra[_k], _g_pmdec[_k]])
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
        'corr_mu_pop_ra_dec':    _corr_mu,
        'mu_gaia_ra_masyr':      float(_mu_g[0]),
        'mu_gaia_dec_masyr':     float(_mu_g[1]),
        'sigma_mu_gaia_ra':      float(_sig_g[0]),
        'sigma_mu_gaia_dec':     float(_sig_g[1]),
        'corr_mu_gaia_ra_dec':   _corr_mu_g,
        'n_members':             int(len(member_sidx)),
        'member_list_sha256':    __import__('bp3m.pipeline.run_pop_fit', fromlist=['member_list_sha256']).member_list_sha256(solver.star_id_to_idx, member_sidx),
        'n_members_gaia_finite': int(_g_ok.sum()),
        'sigma_pm_masyr':        float(sigma_pm),
        'plx_pop_mas':           float(plx_pop),
        'sigma_plx_tot_mas':     float(sigma_plx_tot),
        'fit_plx_offset':        bool(fit_plx_offset),
        'plx_offset_mas':        float(_plx['off']),
        'sigma_plx_offset_mas':  float(_plx['sig']),
        'plx_offset_n_members':  int(_plx['n']),
        'plx_pop_eff_mas':       float(_plx['eff']),
        'mu_pop_prior_ra':       float(mu_pop_prior[0]),
        'mu_pop_prior_dec':      float(mu_pop_prior[1]),
        'mu_pop_prior_sigma':    float(mu_pop_prior_sigma),
        # Rotation model fields
        'f_star_mult':           float(f_current),
        'sigma_f_star_mult':     None if np.isnan(sigma_f_final) else float(sigma_f_final),
        'theta_offset_deg':      float(np.degrees(theta_current)),
        'sigma_theta_offset_deg': None if np.isnan(sigma_theta_final) else float(np.degrees(sigma_theta_final)),
        'pa_deg':                float(gp['pa_deg']),
        'inc_deg':               float(gp['inc_deg']),
        'rotation_model':        'tilted_ring' if gp.get('tilted_ring') is not None else 'arctangent',
        'n_tilted_rings':        int(len(gp['tilted_ring'])) if gp.get('tilted_ring') is not None else None,
        'd_kpc':                 float(gp['d_kpc']),
        'rot_sign':              float(gp.get('rot_sign', 1.0)),
        'chi2_red_with_rotation':    None if not np.isfinite(_chi2_rot)   else float(_chi2_rot),
        'chi2_red_without_rotation': None if not np.isfinite(_chi2_norot) else float(_chi2_norot),
        'ra_cen':                float(gp['ra_cen']),
        'dec_cen':               float(gp['dec_cen']),
        'fit_f':                 fit_f,
        'fit_theta':             fit_theta,
    }
    with open(output_pfr / 'mu_pop.json', 'w') as _f:
        json.dump(mu_result, _f, indent=2)

    # Measured (rather than assumed) intrinsic dispersion about mu_pop + rotation.
    try:
        _gid_arr = gaia_catalog['Gaia_id'].to_numpy(np.int64)   # positional, like star_id_to_idx
        _ids = {int(_gid_arr[i]) for i in member_sidx}
        _rot_by_id = {int(_gid_arr[i]): (float(rot_ra[i]), float(rot_dec[i]))
                      for i in member_sidx}
        _posthoc_sigma_int_rot(bp3m_dir, output_pfr, mu_result, _ids, _rot_by_id)
    except Exception as _si_exc:
        print(f"  WARNING: sigma_int post-hoc failed — {_si_exc}")

    # run_config.json
    from bp3m.solver import _SIGMA_ROT_DEG, _SIGMA_SCALE, _SIGMA_SKEW, _SIGMA_POINTING
    with open(output_pfr / 'run_config.json', 'w') as _f:
        json.dump({
            'poly_order': poly_order, 'n_r_per_image': solver.N_R,
            'n_images': len(image_names),
            'n_stars': solver.n_stars, 'image_names': image_names,
            'sigma_pm': sigma_pm, 'plx_pop': plx_pop,
            'sigma_plx_tot': sigma_plx_tot,
            'mu_pop_prior_sigma': mu_pop_prior_sigma,
            'n_iter_mu': n_iter_mu, 'n_iter_joint': n_iter_joint,
            'n_iter_ft': n_iter_ft,
            'member_sigma_clip': member_sigma_clip,
            'mu_pop_ra': float(mu_pop_current[0]),
            'mu_pop_dec': float(mu_pop_current[1]),
            'n_members': int(len(member_sidx)),
            'split_ccd': v1_split_ccd,
            'fit_chip_offset': v1_fit_chip_offset,
            **__import__('bp3m.hst_prior', fromlist=['current_settings']).current_settings(),   # 11-28 (inherited)
            'hst_noise_readout': __import__('bp3m.hst_noise', fromlist=['readout_record']).readout_record(),     # 11-29 (starHF3)
            # 11-28 (A8): the inherited correction / floor / Gaia inputs and this stage's provenance
            'source_alignment_dir': str(bp3m_dir),
            'pos_corr_model': (str(pos_corr_model) if pos_corr_model else None),
            'pos_corr_table': (str(pos_corr_table) if pos_corr_table else None),
            'pos_err_floor': _floor,
            'pos_err_floor_override': pos_err_floor,
            **__import__('bp3m.gaia_model', fromlist=['provenance']).provenance(),
            'bp3m_env': _prov.env_record(),
            'code': _prov.code_record(),
            'f_star_mult': float(f_current),
            'sigma_f_star_mult': None if np.isnan(sigma_f_final) else float(sigma_f_final),
            'theta_offset_deg': float(np.degrees(theta_current)),
            'sigma_theta_offset_deg': None if np.isnan(sigma_theta_final) else float(np.degrees(sigma_theta_final)),
            'fit_f': fit_f,
            'fit_theta': fit_theta,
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

    if not no_plots:
        # ── make_plots (VPD, CMD, chi², etc.) ─────────────────────────────────
        try:
            from bp3m.pipeline.plot_results import make_plots
            print("\n  Generating diagnostic plots...")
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

        # ── PM vs G-mag / HST x / HST y ───────────────────────────────────────
        # Subtract per-star rotation offsets so the plot shows residuals from
        # the expected rotation pattern rather than from mu_pop alone.
        try:
            from bp3m.pipeline.run_pop_fit import _plot_pm_vs_properties
            _plot_dir_plots = output_pfr / 'plots'
            _plot_dir_plots.mkdir(parents=True, exist_ok=True)
            print("\n  Plotting PM vs properties...")
            _dmu_ra, _dmu_dec = compute_rotation_offsets(
                gaia_ra, gaia_dec, gp, f=f_current, theta_offset=theta_current)
            _v_free_rotcorr = v_mean_free_marg.copy()
            _v_free_rotcorr[:, 2] -= _dmu_ra
            _v_free_rotcorr[:, 3] -= _dmu_dec
            _plot_pm_vs_properties(
                _plot_dir_plots, solver, image_names, gaia_catalog,
                _v_free_rotcorr, C_vT_free_sol,
                member_sidx, mu_pop_current, sigma_pm, field_name,
            )
        except Exception as _exc:
            print(f"  WARNING: _plot_pm_vs_properties failed — {_exc}")

        # ── Sky position coloured by PM ────────────────────────────────────────
        try:
            print("\n  Plotting sky PM map for members...")
            _plot_sky_pm_members(
                output_pfr / 'plots',
                output_pfr / 'stellar_astrometry.csv',
                mu_pop_current, field_name, gp,
            )
        except Exception as _exc:
            print(f"  WARNING: sky_pm_members plot failed — {_exc}")

        # ── Residual maps (before = bp3m, after = pop-fit-rotation) — last ────
        _plot_dir_res = output_pfr / 'plots' / 'residuals'
        print(f"\n  Plotting before/after residual maps ({len(image_names)} images)...")
        try:
            from bp3m.pipeline.run_pop_fit import _plot_pop_residual_maps
            _plot_pop_residual_maps(
                _plot_dir_res, image_names, solver,
                r_before=r_bp3m,   v_before=v_bp3m,
                r_after=r_current, v_after=v_mean,
                C_vT_after=C_vT_final,
                prefix='final',
            )
        except Exception as _exc:
            print(f"  WARNING: residual maps failed — {_exc}")

    t_elapsed = time.time() - t_start
    print(f"\n  Done in {t_elapsed:.1f}s")
    from bp3m.command_record import write_command_record
    write_command_record(output_pfr, 'bp3m-pop-fit-rotation')
    return output_pfr


def main():
    import argparse

    parser = argparse.ArgumentParser(
        prog='bp3m-pop-fit-rotation',
        description='Rotation-model pop-fit for NGC 55 / NGC 300 (run after bp3m).',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--name', required=True,
                        help='Field directory name. A sweep copy (e.g. NGC_55_fs_mlp) resolves '
                             'to its parent galaxy; supported galaxies: '
                             + ', '.join(GALAXY_PARAMS))
    parser.add_argument('--output_dir', type=str, default='.')
    parser.add_argument('--sigma_pm', type=float, default=None,
                        help='Residual PM dispersion (mas/yr) after rotation removed. '
                             'Defaults to galaxy-specific value.')
    parser.add_argument('--mu_pop_prior_sigma', type=float, default=0.5)
    parser.add_argument('--fit_plx_offset', action='store_true', help='Fit ONE shared parallax zero-point offset for the field (user 2026-10-20).')
    parser.add_argument('--plx_offset_prior_sigma', type=float, default=0.1, help='Gaussian prior width (mas) on the shared parallax offset.')
    parser.add_argument('--n_iter_mu',    type=int, default=20)
    parser.add_argument('--n_iter_joint', type=int, default=20)
    parser.add_argument('--n_iter_alpha', type=int, default=20)
    parser.add_argument('--alpha_damp',   type=float, default=0.5)
    parser.add_argument('--member_sigma_clip', type=float, default=3.0)
    parser.add_argument('--pm_sys_floor', type=float, default=0.25)
    parser.add_argument('--max_sigma_free_pm', type=float, default=3.0)
    parser.add_argument('--f_init',       type=float, default=1.0,
                        help='Initial (and fixed, if --no_fit_f) stellar/HI rotation speed ratio (default 1.0)')
    parser.add_argument('--no_fit_f',     action='store_true',
                        help='Hold f_star_mult fixed at f_init throughout')
    parser.add_argument('--no_fit_theta', action='store_true',
                        help='Hold theta_offset fixed at 0.0')
    parser.add_argument('--n_iter_ft',    type=int, default=20,
                        help='Phase 4 iterations for f/θ fitting (ignored if both --no_fit_f and --no_fit_theta)')
    parser.add_argument('--plx_pop',       type=float, default=None,
                        help='Cluster parallax (mas); overrides GALAXY_PARAMS and LVD')
    parser.add_argument('--sigma_plx_tot', type=float, default=None,
                        help='Parallax prior width (mas); overrides GALAXY_PARAMS and LVD')
    parser.add_argument('--lvd_key',  type=str, default=None,
                        help='LVD entry key to auto-fill plx_pop/sigma_plx_tot/mu_pop_init')
    parser.add_argument('--lvd_dir',  type=str, default=None,
                        help='Path to LVD data/ directory (falls back to $BP3M_LVD_DIR '
                             'or ~/data_bootes/bp3m/local_volume_database/data/)')
    parser.add_argument('--d_kpc', type=float, default=None,
                        help='Distance (kpc); overrides GALAXY_PARAMS and rescales the parallax '
                             'prior (plx_pop = 1/d_kpc, fractional width preserved)')
    parser.add_argument('--rotation_sign', type=float, default=1.0, choices=[1.0, -1.0],
                        help='Sense of rotation on the sky. The HI velocity field fixes the '
                             'receding side but not which side of the disc is nearer, and the '
                             'mirror disc gives a transverse field of the opposite sign.')
    parser.add_argument('--no_plots',       action='store_true')
    parser.add_argument('--no_qso_anchors', action='store_true',
                        help='Disable QSO secular-aberration anchor prior')
    parser.add_argument('--member_seed_csv', type=str, default=None,
                        help='CSV of Gaia IDs defining the initial members, replacing the '
                             'sigma-clip selection')
    parser.add_argument('--use_member_seed', action='store_true',
                        help='auto-locate the member seed written for this field')
    parser.add_argument('--freeze_member_seed', action='store_true',
                        help='seed membership is remove-only: disables the free-PM quality cut so '
                             'seed stars are not dropped for a poorly constrained free PM')
    parser.add_argument('--keep_untrusted_members', action='store_true',
                        help='TEST: let stars failing the solver trust rule (DR3 RUWE/excess-noise, DR4 q0 ref_ok) be '
                             'members; by default they are barred whatever the seed says')
    parser.add_argument('--bp3m_results_name', type=str, default=None,
                        help="source results directory (default BP3M_results); a suffixed one "
                             "writes a matching BP3M_pop_fit_rotation_results_<suffix>")
    parser.add_argument('--pos_corr_table', type=str, default=None,
                        help="pseudo-GDC table(s); default mirrors the source run, 'none' disables")
    parser.add_argument('--pos_corr_model', type=str, default=None,
                        help="learned GDC-residual model DIR[:TAG]; default mirrors the source run, "
                             "'none' disables")
    parser.add_argument('--pos_err_floor', type=float, default=None,
                        help='HST position-error floor [px] for this solve; default mirrors the source run')
    parser.add_argument('--qso_anchors_csv', type=str, default=None, nargs='+')

    args = parser.parse_args()

    _out_pfr = run_pop_fit_rotation(
        output_dir=Path(args.output_dir).resolve(),
        field_name=args.name,
        sigma_pm=args.sigma_pm,
        mu_pop_prior_sigma=args.mu_pop_prior_sigma,
        n_iter_mu=args.n_iter_mu,
        n_iter_joint=args.n_iter_joint,
        n_iter_alpha=args.n_iter_alpha,
        alpha_damp=args.alpha_damp,
        member_sigma_clip=args.member_sigma_clip,
        pm_sys_floor=args.pm_sys_floor,
        max_sigma_free_pm=args.max_sigma_free_pm,
        fit_f=not args.no_fit_f,
        fit_theta=not args.no_fit_theta,
        f_init=args.f_init,
        n_iter_ft=args.n_iter_ft,
        plx_pop=args.plx_pop,
        fit_plx_offset=bool(getattr(args, 'fit_plx_offset', False)),
        plx_offset_prior_sigma=float(getattr(args, 'plx_offset_prior_sigma', 0.1)),
        sigma_plx_tot=args.sigma_plx_tot,
        lvd_key=args.lvd_key,
        lvd_dir=args.lvd_dir,
        no_plots=args.no_plots,
        use_qso_anchors=not args.no_qso_anchors,
        qso_anchors_csv=[Path(p) for p in args.qso_anchors_csv] if args.qso_anchors_csv else None,
        bp3m_results_name=args.bp3m_results_name,
        pos_corr_table=args.pos_corr_table,
        pos_corr_model=args.pos_corr_model,
        pos_err_floor=args.pos_err_floor,
        member_seed_csv=args.member_seed_csv,
        use_member_seed=args.use_member_seed,
        freeze_member_seed=args.freeze_member_seed,
        keep_untrusted_members=args.keep_untrusted_members,
        d_kpc=args.d_kpc,
        rotation_sign=args.rotation_sign,
    )

    # Save the command only on successful completion so interrupted runs
    # do not overwrite the record of the last successful invocation.
    import sys as _sys, shlex as _shlex
    from datetime import datetime as _datetime
    # The run returns its own (possibly suffixed) output directory, so a --bp3m_results_name
    # run records its command beside its own results instead of in the default directory.
    _cmd_file = Path(_out_pfr) / 'bp3m_pop_fit_rotation_command.txt'
    _cmd_file.parent.mkdir(parents=True, exist_ok=True)
    _cmd_file.write_text(
        f"# {_datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        + ' '.join(_shlex.quote(a) for a in _sys.argv) + '\n'
    )
