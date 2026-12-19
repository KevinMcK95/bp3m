"""
Survey-design study: how strongly the shared image alignment correlates the proper motions of different stars,
as a function of the observing strategy (number of epochs, pointing / roll / dither pattern, field of view, mosaic
overlap, telescope mix) -- and therefore when a catalogue of per-star results with independent error bars is a
fair data product and when it is not.

Exact linear-Gaussian (Fisher) calculation, no Monte Carlo:
  stars   v_i = (x, y, mu_x, mu_y, plx)              [mas, mas/yr, mas] in the tangent plane of the system centre
  images  r_e = polynomial distortion + offset, per axis: coefficients of [1, u, v, u^2, uv, v^2, ...], u = (X - c_e)/R
          (R = half the field of view), all coefficients in mas at the field edge
  data    X_ie = pos_i(t_e) + sum_k r_e,k m_k(u_i) + noise,   pos_i(t) = x_i + mu_i (t - 2016) + plx_i f(t)
  priors  Gaia 5p stars: their Gaia (x, mu, plx) at 2016.0; other stars diffuse (flat position, 100 mas/yr, plx
          prior plx_prior_faint); image coefficients N(0, prior) (offset prior_off, linear prior_lin * R, higher
          prior_hi)
Eliminating the stars (5x5 blocks) leaves the alignment system S (n_r x n_r); with C_r = S^-1 the posterior PM
covariance of stars i, j is
          Cov(mu_i, mu_j) = delta_ij D_i + G_i C_r G_j^T,     D_i = (P_ii^-1)_pm,  G_i = (P_ii^-1 P_i,r)_pm
i.e. a per-star part plus a low-rank shared part (the same structure as bp3m's pop fit).  The member PMs y_i then
have Cov = blockdiag(D_i + sigma_int^2 I) + H H^T; every estimator below is linear (or quadratic) in y, so its
true error, the error an 'independent stars' catalogue would claim, and the optimal (full-covariance) error are
exact.

Catalogue conventions:
  marg ('independent catalogue'): per-star MARGINAL errors D_i + (H H^T)_ii (what a per-source catalogue reports:
        Gaia / LSST style), stars treated as independent
  cond: per-star errors with the alignment taken as exact (D_i only)
  gls : full covariance (optimal, calibrated by construction)

    python -m bp3m.pipeline.survey_design run --set strategy --run sd_1113
    python -m bp3m.pipeline.survey_design plot --run sd_1113
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

GAIA_EPOCH = 2016.0
D4K_PACKAGE = '/bootes_raid6/users/kmckinnon/bp3m/pop_fit_review/freeze_d4k_0.9_provisional'
MAS_PER_ARCMIN = 60_000.0
DEFAULT_OUT = Path('~/data_bootes/bp3m/synthetic_pop/survey_design').expanduser()


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════

@dataclass
class Block:
    """One telescope / programme: a set of epochs, each a (mosaic of) rigid exposure(s)."""
    name: str = 'tel'
    epochs: "tuple | None" = None   # explicit epoch times (yr); else n_epochs spread over [t0, t0 + span]
    n_epochs: int = 2
    t0: float = 2024.0
    span: float = 10.0
    n_exp: int = 1                  # exposures per epoch (each its own alignment)
    fov: float = 3.4                # arcmin, side of one square rigid exposure
    tiles: int = 1                  # tiles x tiles mosaic per exposure set
    overlap: float = 0.2            # mosaic overlap (fraction of fov)
    dither: float = 0.05            # arcmin: per-exposure random offset, uniform in +-dither
    epoch_shift: float = 0.0        # arcmin: per-epoch random shift of the whole pattern, uniform in +-epoch_shift
    roll: str = 'fixed'             # 'fixed' | 'random' (per epoch)
    sig_det: tuple = (1.5, 6.0)     # mas per detection, log-uniform in the star's brightness rank
    poly_order: int = 1
    prior_off: float = 5000.0       # mas
    prior_lin: float = 1e-4         # dimensionless (rotation / scale / skew)
    prior_hi: float = 20.0          # mas at the field edge, order >= 2 terms


@dataclass
class Design:
    name: str
    blocks: list = field(default_factory=list)
    label: str = ''
    group: str = ''
    n_epochs_total: int = 0


@dataclass
class System:
    n_mem: int = 1500
    r_h: float = 2.5                # arcmin, Plummer
    member_box: float = 1.5         # arcmin half-width: the estimators use the members inside this central box
                                    # (inside the HST-like footprint), identical for every design; every other
                                    # star still takes part in the alignment
    mem_gaia_frac: float = 0.4      # members with Gaia 5p astrometry (G 19-21)
    gaia_density: float = 0.5       # field Gaia 5p stars per arcmin^2 (high latitude, G < 21)
    faint_density: float = 2.0      # field stars without Gaia per arcmin^2
    sigma_int: float = 0.1          # mas/yr: member dispersion (weights, dispersion statistics)
    max_field: int = 3000           # field stars beyond this are represented by weighted super-stars
    plx_prior_faint: float = 1.0    # mas, diffuse parallax prior for non-Gaia stars
    seed: int = 1
    # background galaxies: zero proper motion and parallax by construction (absolute anchors re-measured in every
    # image), position free; per-detection error = galaxy_sig_factor x a faint star's
    galaxy_density: float = 0.0     # per arcmin^2
    galaxy_sig_factor: float = 3.0
    galaxy_pm_prior: float = 1e-4   # mas/yr: numerically 'exactly zero'
    # Gaia release (12-18): per-star error law, reference epoch, d4k correlated field term (shared modes, DR4 only)
    gaia_law: str = 'dr3_formula'   # 'dr3_formula' (all runs before 12-18) | 'dr3_measured' | 'd4k'
    gaia_epoch: float = 2016.0
    field_term: bool = False
    d4k_package: str = D4K_PACKAGE
    # error-budget knobs (1 = realistic): field Gaia (reference) star prior errors, all per-detection errors
    gaia_ref_scale: float = 1.0
    det_scale: float = 1.0


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Stars and exposures
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════

# Measured per-star Gaia errors (median over 10 high-latitude BP3M fields: Leo_I, draco_2, Draco_dSph, Sculptor_dSph, Bootes_I,
# crater_2, sextans_1, Fornax_dSph, ursa_major_2, Leo_T; every DR3 cone against its DR4 twin; DR3 = rows with a PM, DR4 = d4k
# 0.9.0-provisional reference rows, covariance as d4k gives it), 0.25-mag bins, 12-18.  pos at the release epoch (mas), pm (mas/yr),
# plx (mas).  Usable field-star density is the same in both releases (DR4/DR3 = 1.01 at G < 21).
_LAW_G = np.array([14.125, 14.375, 14.625, 14.875, 15.125, 15.375, 15.625, 15.875, 16.125, 16.375, 16.625, 16.875, 17.125, 17.375,
                   17.625, 17.875, 18.125, 18.375, 18.625, 18.875, 19.125, 19.375, 19.625, 19.875, 20.125, 20.375, 20.625, 20.875,
                   21.125])
_LAW = {
    'dr3_measured': dict(
        pm=np.array([0.01871, 0.0205, 0.02261, 0.02508, 0.02776, 0.03098, 0.03471, 0.03891, 0.04469, 0.05045, 0.05727, 0.06561, 0.07454,
                     0.0866, 0.09986, 0.1152, 0.1352, 0.1575, 0.185, 0.218, 0.2534, 0.2986, 0.3597, 0.4394, 0.5578, 0.7264, 1.068, 1.717,
                     2.201]),
        pos=np.array([0.01603, 0.01693, 0.0194, 0.02062, 0.02298, 0.02751, 0.02912, 0.03328, 0.037, 0.04218, 0.04782, 0.05401, 0.06084,
                      0.07045, 0.08131, 0.09298, 0.1082, 0.1269, 0.1481, 0.1749, 0.207, 0.249, 0.2951, 0.3566, 0.4404, 0.564, 0.8159,
                      1.286, 1.611]),
        plx=np.array([0.02035, 0.02223, 0.02481, 0.02678, 0.03018, 0.03534, 0.0381, 0.04356, 0.04747, 0.05514, 0.06179, 0.07026, 0.07944,
                      0.09156, 0.1065, 0.1217, 0.1412, 0.1656, 0.1919, 0.2277, 0.2693, 0.3227, 0.3821, 0.4638, 0.5641, 0.719, 1.029,
                      1.57, 2.352])),
    'd4k': dict(
        pm=np.array([0.008635, 0.008739, 0.009588, 0.01007, 0.01104, 0.01227, 0.01331, 0.01505, 0.01657, 0.01851, 0.0209, 0.0232,
                     0.02733, 0.03084, 0.03633, 0.0405, 0.0481, 0.05608, 0.0663, 0.07805, 0.09165, 0.1082, 0.1288, 0.1563, 0.2, 0.2562,
                     0.3726, 0.7543, 1.759]),
        pos=np.array([0.01028, 0.01116, 0.01257, 0.01384, 0.01577, 0.01783, 0.01987, 0.02211, 0.02524, 0.02861, 0.0324, 0.03685,
                      0.04254, 0.0488, 0.05618, 0.06423, 0.07564, 0.08776, 0.1022, 0.1198, 0.1437, 0.1701, 0.2001, 0.2425, 0.3006,
                      0.3841, 0.5483, 1.047, 2.095]),
        plx=np.array([0.01377, 0.01477, 0.01667, 0.01784, 0.02047, 0.02283, 0.02548, 0.02813, 0.03182, 0.03602, 0.04112, 0.04641,
                      0.05319, 0.0619, 0.07107, 0.08124, 0.09668, 0.111, 0.1314, 0.1572, 0.1895, 0.2241, 0.2657, 0.3203, 0.3988,
                      0.5043, 0.726, 1.364, 2.736])),
}


def _gaia_err(G, law: str = 'dr3_formula'):
    """(pos, pm, plx) per-star Gaia errors.  'dr3_formula' = the original toy law (0.5 mas/yr at G = 20, used by every run before
    12-18); 'dr3_measured' / 'd4k' = the measured medians above (log-interpolated in G)."""
    G = np.asarray(G, float)
    if law == 'dr3_formula':
        s_pm = np.maximum(0.02, 0.5 * 10 ** (0.2 * (G - 20.0)))     # DR3-like: 0.5 mas/yr at G = 20
        return 0.8 * s_pm, s_pm, s_pm                                # pos (mas, 2016.0), pm, plx
    t = _LAW[law]
    f = lambda y: np.exp(np.interp(G, _LAW_G, np.log(y)))           # noqa: E731
    return f(t['pos']), f(t['pm']), f(t['plx'])


FIELD_CENTRE = (152.0, 30.0)     # deg: nominal high-latitude field centre for the d4k correlated field term (tangent plane)


def _field_modes(st: pd.DataFrame, gaia: np.ndarray, sysm, tol: float = 1e-2):
    """d4k correlated field term (large kernel + curl PM field, the package's own field_cov) over the Gaia stars, as loadings W
    (n, 3, K) on K shared N(0, 1) coefficients (pmra, pmdec, parallax rows; 0 for non-Gaia stars): eigen-decomposition of the exact
    kernel, truncated at 1 - tol of the trace (a <=2 deg field: 3 near-constant large-kernel offsets + 2 curl modes carry ~99 %);
    the truncated remainder diag(K - W W^T) is returned as R (n, 3), an independent per-star variance (as FieldModes' R).
    Super-stars carry the field term of their position (fully correlated copies)."""
    from bp3m.gaia_d4k import load as _d4k_load
    pkg = _d4k_load(sysm.d4k_package)
    idx = np.where(gaia)[0]
    ra_c, de_c = FIELD_CENTRE
    de = de_c + st['y'].to_numpy(float)[idx] / 60.0
    ra = ra_c + st['x'].to_numpy(float)[idx] / 60.0 / np.cos(np.radians(de_c))
    K = pkg.V.field_cov(pkg.m, ra, de, st['G'].to_numpy(float)[idx], ra_c, de_c)          # (n, 3, n, 3)
    n = len(idx)
    K2 = 0.5 * (K.reshape(3 * n, 3 * n) + K.reshape(3 * n, 3 * n).T)
    w, V = np.linalg.eigh(K2)
    w = np.clip(w[::-1], 0.0, None); V = V[:, ::-1]
    k = int(np.searchsorted(np.cumsum(w) / w.sum(), 1.0 - tol) + 1)
    Wg = (V[:, :k] * np.sqrt(w[:k])).reshape(n, 3, k)
    W = np.zeros((len(st), 3, k))
    W[idx] = Wg
    R = np.zeros((len(st), 3))
    R[idx] = np.clip(np.diagonal(K2).reshape(n, 3) - np.einsum('nik,nik->ni', Wg, Wg), 0.0, None)
    return W, R


def make_stars(sysm: System, radius: float) -> pd.DataFrame:
    """Members (Plummer, identical for every design) + uniform field stars inside `radius` arcmin."""
    rng = np.random.default_rng([sysm.seed, 1])
    n = sysm.n_mem
    u = rng.random(n) * 0.95                                # projected Plummer: N(<R) = R^2 / (R^2 + r_h^2)
    r = sysm.r_h * np.sqrt(u / (1 - u))                      # (truncated at ~4.4 r_h)
    th = rng.random(n) * 2 * np.pi
    mem = pd.DataFrame(dict(x=r * np.cos(th), y=r * np.sin(th), member=True))
    mem['gaia'] = rng.random(n) < sysm.mem_gaia_frac
    mem['G'] = np.where(mem['gaia'], 19.0 + 2.0 * rng.random(n), np.nan)
    mem['rank'] = np.where(mem['gaia'], 0.35 + 0.3 * rng.random(n), 0.55 + 0.45 * rng.random(n))
    mem['weight'] = 1.0
    mem['galaxy'] = False
    rng2 = np.random.default_rng([sysm.seed, 2])
    area = np.pi * radius ** 2
    out = [mem]
    for gaia, dens in ((True, sysm.gaia_density), (False, sysm.faint_density)):
        nf = rng2.poisson(dens * area)
        frac = nf / max(1, (sysm.gaia_density + sysm.faint_density) * area)
        keep = int(min(nf, max(50, round(sysm.max_field * frac))))
        rr = radius * np.sqrt(rng2.random(keep))
        tt = rng2.random(keep) * 2 * np.pi
        f = pd.DataFrame(dict(x=rr * np.cos(tt), y=rr * np.sin(tt), member=False, gaia=gaia))
        # G: N(<G) ~ 10^(0.25 G) between 14 and 21 (inverse CDF)
        uu = rng2.random(keep)
        f['G'] = (np.log10(10 ** (0.25 * 14) + uu * (10 ** (0.25 * 21) - 10 ** (0.25 * 14))) / 0.25) if gaia else np.nan
        f['rank'] = ((f['G'] - 14.0) / 7.0 * 0.65) if gaia else (0.5 + 0.5 * rng2.random(keep))
        f['weight'] = nf / keep if keep else 1.0
        f['galaxy'] = False
        out.append(f)
    if sysm.galaxy_density > 0:                            # own RNG stream: stars identical with or without galaxies
        rng3 = np.random.default_rng([sysm.seed, 3])
        ng = rng3.poisson(sysm.galaxy_density * area)
        keep = int(min(ng, sysm.max_field))
        rr = radius * np.sqrt(rng3.random(keep))
        tt = rng3.random(keep) * 2 * np.pi
        out.append(pd.DataFrame(dict(x=rr * np.cos(tt), y=rr * np.sin(tt), member=False, gaia=False, G=np.nan,
                                     rank=0.5 + 0.5 * rng3.random(keep), weight=ng / keep if keep else 1.0,
                                     galaxy=True)))
    st = pd.concat(out, ignore_index=True)
    return st


def _epoch_times(b: Block, rng) -> np.ndarray:
    if b.epochs is not None:
        return np.asarray(b.epochs, float)
    if b.n_epochs == 1:
        return np.array([b.t0])
    base = b.t0 + b.span * np.arange(b.n_epochs) / (b.n_epochs - 1)
    if b.n_epochs <= 3:
        return base
    # many visits: each inside the observing season (+-0.25 yr around the season centre t0 mod 1)
    return np.round(base - b.t0) + b.t0 + 0.5 * (rng.random(b.n_epochs) - 0.5)


def make_exposures(design: Design, seed: int) -> list[dict]:
    import zlib
    rng = np.random.default_rng([seed, 11, zlib.crc32(design.name.encode())])
    ex = []
    for b in design.blocks:
        times = _epoch_times(b, rng)
        step = b.fov * (1.0 - b.overlap)
        offs = (np.arange(b.tiles) - (b.tiles - 1) / 2.0) * step
        tile_c = np.array([(ox, oy) for ox in offs for oy in offs])
        for t in times:
            roll = rng.random() * 2 * np.pi if b.roll == 'random' else 0.0
            R = np.array([[np.cos(roll), -np.sin(roll)], [np.sin(roll), np.cos(roll)]])
            shift = b.epoch_shift * (2 * rng.random(2) - 1)
            for k in range(b.n_exp):
                d = b.dither * (2 * rng.random(2) - 1)
                for tc in tile_c:
                    ex.append(dict(block=b.name, t=float(t), roll=roll, c=shift + d + R @ tc, fov=b.fov,
                                   sig_lo=b.sig_det[0], sig_hi=b.sig_det[1], order=b.poly_order,
                                   prior=(b.prior_off, b.prior_lin, b.prior_hi)))
    return ex


def _monomials(u, v, order):
    cols = []
    for deg in range(order + 1):
        for j in range(deg + 1):
            cols.append(u ** (deg - j) * v ** j)
    return np.stack(cols, axis=-1)                                     # (n, m)


def _plx_factor(t):
    ph = 2 * np.pi * (np.asarray(t, float) - 0.22)                       # toy: ecliptic latitude ~30 deg
    return np.sin(ph), 0.5 * np.cos(ph)


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Fisher system
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════

def build_and_solve(st: pd.DataFrame, ex: list[dict], sysm: System, want: np.ndarray):
    """Returns (D (n_want,2,2) per-star conditional PM cov, Gm (2 n_want, n_r) PM loadings on the alignment, C_r,
    n_det, per-star detection counts of `want`)."""
    n = len(st)
    x = st['x'].to_numpy() * MAS_PER_ARCMIN
    y = st['y'].to_numpy() * MAS_PER_ARCMIN
    wgt = st['weight'].to_numpy(float)
    rank = st['rank'].to_numpy(float)
    gaia = st['gaia'].to_numpy(bool)
    gal = st['galaxy'].to_numpy(bool) if 'galaxy' in st else np.zeros(n, bool)
    # star priors (precision, 5x5 diagonal)
    P = np.zeros((n, 5, 5))
    sp, sm, sx = _gaia_err(st['G'].to_numpy(float), sysm.gaia_law)
    gp = np.stack([sp, sp, sm, sm, sx], 1)
    gp = np.where((~st['member'].to_numpy(bool))[:, None], gp * sysm.gaia_ref_scale, gp)
    prior = np.where(gaia[:, None], gp, np.array([1e6, 1e6, 100.0, 100.0, sysm.plx_prior_faint]))
    gpm = sysm.galaxy_pm_prior
    prior = np.where(gal[:, None], np.array([1e6, 1e6, gpm, gpm, gpm]), prior)
    sigmul = np.where(gal, sysm.galaxy_sig_factor, 1.0) * sysm.det_scale
    P[:, range(5), range(5)] = wgt[:, None] / prior ** 2
    # exposures
    m_of = [len(_monomials(np.zeros(1), np.zeros(1), e['order'])[0]) for e in ex]
    off = np.concatenate([[0], np.cumsum([2 * m for m in m_of])])
    n_r = int(off[-1])
    S = np.zeros((n_r, n_r))
    det_star, det_cols, det_K = [], [], []
    for e_i, e in enumerate(ex):
        R = e['fov'] * MAS_PER_ARCMIN / 2.0
        ca, sa = np.cos(e['roll']), np.sin(e['roll'])
        dx, dy = x - e['c'][0] * MAS_PER_ARCMIN, y - e['c'][1] * MAS_PER_ARCMIN
        u, v = (ca * dx + sa * dy) / R, (-sa * dx + ca * dy) / R      # detector frame, [-1, 1]
        ins = np.where((np.abs(u) <= 1) & (np.abs(v) <= 1))[0]
        m = m_of[e_i]
        o = off[e_i]
        pri = np.full(m, e['prior'][2])
        pri[0] = e['prior'][0]
        if m > 1:
            pri[1:3] = e['prior'][1] * R
        S[range(o, o + 2 * m), range(o, o + 2 * m)] += 1.0 / np.tile(pri, 2) ** 2
        if len(ins) == 0:
            continue
        # sky-frame monomials (rotation of the polynomial basis is a reparametrisation; use detector coordinates)
        M = _monomials(u[ins], v[ins], e['order'])                       # (k, m)
        sig = e['sig_lo'] * (e['sig_hi'] / e['sig_lo']) ** rank[ins] * sigmul[ins]
        w = wgt[ins] / sig ** 2                                         # (k,)
        dt = e['t'] - sysm.gaia_epoch
        fx, fy = _plx_factor(e['t'])
        Jx = np.array([1.0, 0.0, dt, 0.0, fx])
        Jy = np.array([0.0, 1.0, 0.0, dt, fy])
        P[ins] += w[:, None, None] * (np.outer(Jx, Jx) + np.outer(Jy, Jy))[None]
        MtWM = (M * w[:, None]).T @ M
        S[o:o + m, o:o + m] += MtWM
        S[o + m:o + 2 * m, o + m:o + 2 * m] += MtWM
        # P_i,r for this exposure: (k, 5, 2m)
        K = np.zeros((len(ins), 5, 2 * m))
        K[:, :, :m] = w[:, None, None] * Jx[None, :, None] * M[:, None, :]
        K[:, :, m:] = w[:, None, None] * Jy[None, :, None] * M[:, None, :]
        det_star.append(ins)
        det_cols.append(np.repeat(np.arange(o, o + 2 * m)[None], len(ins), 0))
        det_K.append(K)
    kz = 0
    if sysm.field_term:
        # d4k correlated field term: v_gaia = s + W z + e, z ~ N(0, I_K), appended to the shared vector after the
        # alignment.  Gaia likelihood: star-z cross term Lambda_i W_i (same sign as the detections' J^T w M),
        # z-z = sum W^T Lambda W + I.  The truncated remainder R adds to the Gaia PM/parallax variances.
        W3, R3 = _field_modes(st, gaia, sysm)                               # (n, 3, K): pmra, pmdec, plx
        kz = W3.shape[2]
        W5 = np.zeros((n, 5, kz))
        W5[:, 2:5] = W3
        var = prior ** 2
        var[:, 2:5] = np.where(gaia[:, None], var[:, 2:5] + R3, var[:, 2:5])
        lam = np.where(gaia[:, None], wgt[:, None] / var, 0.0)              # Gaia precision only (diagonal)
        P[:, range(5), range(5)] += np.where(gaia[:, None], lam - wgt[:, None] / prior ** 2, 0.0)   # detections kept
        Kz_all = lam[:, :, None] * W5                                        # (n, 5, K), zero for non-Gaia
        Sz = np.eye(kz) + np.einsum('nik,ni,nil->kl', W5, lam, W5)
    # pad to a common width (mixed polynomial orders); padded columns point at a sink row/column n_r, dropped below
    Wd = max(c.shape[1] for c in det_cols)
    det_cols = [np.pad(c, ((0, 0), (0, Wd - c.shape[1])), constant_values=n_r) for c in det_cols]
    det_K = [np.pad(k, ((0, 0), (0, 0), (0, Wd - k.shape[2]))) for k in det_K]
    S = np.pad(S, ((0, 1), (0, 1)))
    if kz:                                   # z block after the sink row/column n_r
        S = np.pad(S, ((0, kz), (0, kz)))
        S[n_r + 1:, n_r + 1:] += Sz
        zcols = np.arange(n_r + 1, n_r + 1 + kz)
    ds = np.concatenate(det_star)
    dc = np.concatenate(det_cols)
    dK = np.concatenate(det_K)
    order = np.argsort(ds, kind='stable')
    ds, dc, dK = ds[order], dc[order], dK[order]
    bounds = np.searchsorted(ds, np.arange(n + 1))
    Pinv = np.linalg.inv(P)
    pos_w = -np.ones(n, int)
    pos_w[want] = np.arange(len(want))
    Gm = np.zeros((2 * len(want), n_r + 1 + kz))
    ndet_w = np.zeros(len(want), int)
    for i in range(n):
        a, b = bounds[i], bounds[i + 1]
        if a == b:
            continue
        cols = dc[a:b].reshape(-1)                                       # (k * 2m)
        Ki = np.transpose(dK[a:b], (1, 0, 2)).reshape(5, -1)              # (5, k * 2m)
        if kz and gaia[i]:
            cols = np.concatenate([cols, zcols])
            Ki = np.concatenate([Ki, Kz_all[i]], axis=1)
        PiK = Pinv[i] @ Ki
        S[np.ix_(cols, cols)] -= Ki.T @ PiK
        if pos_w[i] >= 0:
            j = pos_w[i]
            Gm[2 * j:2 * j + 2, cols] = PiK[2:4]
            ndet_w[j] = b - a
    keep = np.r_[np.arange(n_r), np.arange(n_r + 1, n_r + 1 + kz)]       # drop the sink
    S = S[np.ix_(keep, keep)]
    S = 0.5 * (S + S.T)
    Gm = Gm[:, keep]
    L = np.linalg.cholesky(S)
    Linv = np.linalg.solve(L, np.eye(len(S)))
    C_r = Linv.T @ Linv
    D = Pinv[want][:, 2:4, 2:4]
    return D, Gm, C_r, len(ds), ndet_w, Pinv


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Estimators
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════

REL = ('mu_x', 'mu_y', 'split_x', 'split_y', 'inout_x', 'inout_y', 'omega', 'kappa')


def _design_matrix(xm, ym, seed):
    n = len(xm)
    rng = np.random.default_rng([seed, 53])
    sp = np.where(rng.random(n) < 0.5, -0.5, 0.5)
    r = np.hypot(xm, ym)
    io = np.where(r > np.median(r), 0.5, -0.5)
    X = np.zeros((n, 2, 8))
    X[:, 0, 0] = X[:, 1, 1] = 1.0
    X[:, 0, 2] = X[:, 1, 3] = sp
    X[:, 0, 4] = X[:, 1, 5] = io
    X[:, 0, 6], X[:, 1, 6] = -ym, xm
    X[:, 0, 7], X[:, 1, 7] = xm, ym
    return X.reshape(2 * n, 8)


def _blockdiag_inv(B):
    return np.linalg.inv(B)


def estimator_stats(D, Sh, sigma_int, X):
    """True / claimed / optimal covariances of linear estimators theta = A y for the 'marg' and 'cond' independent
    catalogues and the full-covariance GLS.  y ordering: (star, axis) interleaved."""
    n = D.shape[0]
    s2I = sigma_int ** 2 * np.eye(2)
    V = Sh.copy()
    for i in range(n):
        V[2 * i:2 * i + 2, 2 * i:2 * i + 2] += D[i] + s2I
    out = {}
    Vinv = np.linalg.inv(V)
    out['gls'] = np.linalg.inv(X.T @ Vinv @ X)
    shd = np.stack([Sh[2 * i:2 * i + 2, 2 * i:2 * i + 2] for i in range(n)])
    for name, E in (('marg', D + shd + s2I), ('cond', D + s2I)):
        Wb = np.linalg.inv(E)
        W = np.zeros_like(V)
        for i in range(n):
            W[2 * i:2 * i + 2, 2 * i:2 * i + 2] = Wb[i]
        F = X.T @ W @ X
        Fi = np.linalg.inv(F)
        A = Fi @ X.T @ W
        out[f'{name}_claim'] = Fi
        out[f'{name}_true'] = A @ V @ A.T
    return out


def _blocks(M, n):
    out = np.zeros_like(M)
    for i in range(n):
        out[2 * i:2 * i + 2, 2 * i:2 * i + 2] = M[2 * i:2 * i + 2, 2 * i:2 * i + 2]
    return out


def dispersion_stats(D, Sh, sigma_int):
    """First-order bias of the REML dispersion fit (common mean marginalised; the estimator of the internal-dynamics
    section) when the stars are treated as independent, in units of its statistical error.  With the assumed
    covariance V0 and REML projector P = V0^-1 - V0^-1 X (X^T V0^-1 X)^-1 X^T V0^-1, the expected REML score under
    the true covariance V0 + dV is (1/2) tr(P dV P), the Fisher information (1/2) tr(P P), so
        bias(sigma^2) = tr(P dV P) / tr(P P),   sd(sigma^2) = (tr(P P) / 2)^-1/2
    cond: V0 = blockdiag(D + s^2), dV = Sh;  marg: V0 = blockdiag(D + Sh_ii + s^2), dV = Sh - blockdiag(Sh_ii);
    gls (full covariance): unbiased, sd from P built on the true covariance."""
    n = D.shape[0]
    X = np.tile(np.eye(2), (n, 1))
    base = np.zeros((2 * n, 2 * n))
    for i in range(n):
        base[2 * i:2 * i + 2, 2 * i:2 * i + 2] = D[i] + sigma_int ** 2 * np.eye(2)
    shb = _blocks(Sh, n)
    res = {}
    for name, V0, dV in (('cond', base, Sh), ('marg', base + shb, Sh - shb), ('gls', base + Sh, None)):
        Vi = np.linalg.inv(V0)
        VX = Vi @ X
        P = Vi - VX @ np.linalg.solve(X.T @ VX, VX.T)
        trPP = float(np.sum(P * P))
        sd = (0.5 * trPP) ** -0.5
        res[f'disp_sd_s2_{name}'] = sd
        res[f'disp_sd_sigma_{name}'] = sd / (2 * sigma_int)
        if dV is not None:
            b = float(np.sum((P @ dV) * P)) / trPP
            res[f'disp_bias_s2_{name}'] = b
            res[f'disp_z_{name}'] = b / sd
            # equivalent bias in sigma at the true sigma_int, and the spurious sigma of a cold system
            res[f'disp_bias_sigma_{name}'] = float(np.sqrt(max(sigma_int ** 2 + b, 0.0)) - sigma_int)
    return res


def evaluate(design: Design, sysm: System, verbose=True) -> dict:
    t0 = time.time()
    ex = make_exposures(design, sysm.seed)
    # star field: cover every exposure
    reach = max(np.hypot(*e['c']) + e['fov'] / np.sqrt(2) for e in ex) + 0.5
    st = make_stars(sysm, reach)
    box = (np.abs(st['x']) < sysm.member_box) & (np.abs(st['y']) < sysm.member_box)
    want = np.where(st['member'] & box)[0]
    D, Gm, C_r, n_det, ndet_w, Pinv = build_and_solve(st, ex, sysm, want)
    obs = ndet_w > 0
    want, D, ndet_w = want[obs], D[obs], ndet_w[obs]
    Gm = Gm.reshape(-1, 2, Gm.shape[1])[obs].reshape(-1, Gm.shape[1])
    Lr = np.linalg.cholesky(C_r + 1e-18 * np.eye(len(C_r)) * np.trace(C_r) / len(C_r))
    H = Gm @ Lr
    Sh = H @ H.T
    n = len(want)
    xm = st['x'].to_numpy()[want]
    ym = st['y'].to_numpy()[want]
    X = _design_matrix(xm, ym, sysm.seed)
    Xb = np.tile(np.eye(2), (n, 1))
    rec = dict(design=design.name, label=design.label, group=design.group, n_epochs=design.n_epochs_total,
               n_exposures=len(ex), n_r=int(C_r.shape[0]), n_det=int(n_det), n_members=int(n),
               n_field_gaia_eff=float(st.loc[~st['member'] & st['gaia'], 'weight'].sum()),
               field_radius_arcmin=float(reach), med_det_per_member=float(np.median(ndet_w)))
    # per-exposure census: members and Gaia reference (field 5p) stars inside each rigid exposure (weighted)
    xy = st[['x', 'y']].to_numpy()
    wref = np.where(~st['member'] & st['gaia'], st['weight'], 0.0).astype(float)
    wmem = st['member'].to_numpy(float)
    nref, nmem = [], []
    for e in ex:
        c, s = np.cos(e['roll']), np.sin(e['roll'])
        d = xy - e['c']
        u, v = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
        inside = (np.abs(u) <= e['fov'] / 2) & (np.abs(v) <= e['fov'] / 2)
        nref.append(wref[inside].sum()); nmem.append(wmem[inside].sum())
    rec['ref_per_exp'] = float(np.median(nref))
    rec['mem_per_exp'] = float(np.median(nmem))
    rec['fov_arcmin'] = float(np.median([e['fov'] for e in ex]))
    shd = np.stack([Sh[2 * i:2 * i + 2, 2 * i:2 * i + 2] for i in range(n)])
    e_cond = np.sqrt(0.5 * (D[:, 0, 0] + D[:, 1, 1]))
    e_marg = np.sqrt(0.5 * (D[:, 0, 0] + D[:, 1, 1] + shd[:, 0, 0] + shd[:, 1, 1]))
    rec['pm_err_cond_med'] = float(np.median(e_cond))
    rec['pm_err_marg_med'] = float(np.median(e_marg))
    rec['shared_frac_med'] = float(np.median(1 - (e_cond / e_marg) ** 2))
    g = st['gaia'].to_numpy()[want]
    _, s_pm, _ = _gaia_err(st['G'].to_numpy()[want][g], sysm.gaia_law)
    rec['pm_err_gaia_med'] = float(np.median(s_pm)) if g.any() else np.nan
    rec['gaia_bulk_sigma'] = float((np.sum(1 / (s_pm ** 2 + sysm.sigma_int ** 2))) ** -0.5) if g.any() else np.nan
    rec['n_field_modes'] = 0
    if sysm.field_term and g.any():
        # Gaia-only bulk motion with the field term: GLS over blockdiag(s^2 + sigma_int^2) + W W^T (members with Gaia)
        Wm, Rm = _field_modes(st.iloc[want[g]].reset_index(drop=True), np.ones(int(g.sum()), bool), sysm)
        Wm = Wm[:, 0:2, :]
        rec['n_field_modes'] = int(Wm.shape[2])
        d = 1.0 / (s_pm ** 2 + 0.5 * (Rm[:, 0] + Rm[:, 1]) + sysm.sigma_int ** 2)
        F = d.sum() * np.eye(2)
        P = np.einsum('n,nik->ik', d, Wm)
        M = np.eye(Wm.shape[2]) + np.einsum('n,nik,nil->kl', d, Wm, Wm)
        F = F - P @ np.linalg.solve(M, P.T)
        rec['gaia_bulk_sigma_indep'] = rec['gaia_bulk_sigma']
        rec['gaia_bulk_sigma'] = float(np.sqrt(np.mean(np.diag(np.linalg.inv(F)))))
    # common-mode (frame) floor of the bulk motion: shared variance of the plain member mean
    rec['frame_floor'] = float(np.sqrt(0.5 * (Sh[0::2, 0::2].sum() + Sh[1::2, 1::2].sum())) / n)
    # bulk motion alone
    sb = estimator_stats(D, Sh, sysm.sigma_int, Xb)
    for k in ('gls', 'marg_claim', 'marg_true', 'cond_claim', 'cond_true'):
        rec[f'bulk_{k}'] = float(np.sqrt(np.mean(np.diag(sb[k]))))
    rec['bulk_infl_marg'] = rec['bulk_marg_true'] / rec['bulk_marg_claim']
    rec['bulk_infl_cond'] = rec['bulk_cond_true'] / rec['bulk_cond_claim']
    # relative motions (joint model)
    sr = estimator_stats(D, Sh, sysm.sigma_int, X)
    groups = {'split': [2, 3], 'inout': [4, 5], 'omega': [6], 'kappa': [7]}
    for gname, idx in groups.items():
        for k in ('gls', 'marg_claim', 'marg_true', 'cond_claim', 'cond_true'):
            rec[f'{gname}_{k}'] = float(np.sqrt(np.mean(np.diag(sr[k])[idx])))
        rec[f'{gname}_infl_marg'] = rec[f'{gname}_marg_true'] / rec[f'{gname}_marg_claim']
        rec[f'{gname}_infl_cond'] = rec[f'{gname}_cond_true'] / rec[f'{gname}_cond_claim']
    rec.update(dispersion_stats(D, Sh, sysm.sigma_int))
    rec['seconds'] = time.time() - t0
    if verbose:
        print(f"  [{design.name}] {len(ex)} exposures, n_r {C_r.shape[0]}, {n} members, "
              f"{rec['n_field_gaia_eff']:.0f} field Gaia (eff.)  pm {1e3 * rec['pm_err_marg_med']:.0f} uas/yr "
              f"(shared {100 * rec['shared_frac_med']:.0f} %)  bulk gls {1e3 * rec['bulk_gls']:.1f} / "
              f"claimed {1e3 * rec['bulk_marg_claim']:.1f} (x{rec['bulk_infl_marg']:.2f})  inout x"
              f"{rec['inout_infl_marg']:.2f} omega x{rec['omega_infl_marg']:.2f}  disp bias/sd cond "
              f"{rec['disp_z_cond']:+.1f} marg {rec['disp_z_marg']:+.1f} (sd sigma {1e3 * rec['disp_sd_sigma_gls']:.1f})"
              f"  ({rec['seconds']:.0f} s)", flush=True)
    return rec


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Scenario sets
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════

STRATEGIES = {
    'fixed':  ('same pointing (HST-like, ±3″ dithers)', dict(fov=3.4, dither=0.05)),
    'rolled': ('dithered (±1′) + random roll', dict(fov=3.4, dither=1.0, roll='random')),
    'mosaic': ('3×3 mosaic, 20 % overlap, rolled', dict(fov=3.4, tiles=3, overlap=0.2, dither=0.5, roll='random')),
    'wide30': ('30′ field of view (Euclid/Roman-like)', dict(fov=30.0, dither=3.0, roll='random')),
    'wide120': ('2° field of view (LSST-like)', dict(fov=120.0, dither=12.0, roll='random')),
}


def strategy_designs(n_list=(2, 3, 5, 10, 20, 50, 100, 200)) -> list[Design]:
    """Same detector precision (1.5-6 mas per detection), same stars, same 10-yr window (2024-2034): only the
    pointing pattern / field of view and the number of epochs change."""
    out = []
    for key, (lab, kw) in STRATEGIES.items():
        for n in n_list:
            if key == 'mosaic' and n > 100:
                continue
            out.append(Design(f'{key}_e{n:03d}', [Block(key, n_epochs=n, **kw)], label=lab, group=key,
                              n_epochs_total=n))
    return out


def telescope_designs() -> list[Design]:
    """Telescope-like presets.  HST ACS/WFC: 3.4' rigid, 4 exposures per epoch; Euclid VIS ~0.7 deg, Roman WFI
    ~0.5 deg (rigid single affine: an idealisation); LSST 2 deg here (3.5 deg real) with 200 visits and per-visit
    10-40 mas (atmosphere)."""
    hst = dict(fov=3.4, dither=0.05, n_exp=4, sig_det=(1.5, 6.0))
    euclid = dict(fov=42.0, dither=1.0, n_exp=4, sig_det=(4.0, 16.0))
    roman = dict(fov=32.0, dither=1.0, n_exp=4, sig_det=(2.0, 8.0))
    lsst = dict(fov=120.0, dither=12.0, roll='random', sig_det=(10.0, 40.0))
    d = [
        Design('hst2', [Block('hst', epochs=(2006.3, 2017.3), **hst)], 'HST, 2 epochs, same pointing', 'tel', 2),
        Design('hst3', [Block('hst', epochs=(2006.3, 2011.3, 2017.3), **hst)], 'HST, 3 epochs, same pointing', 'tel', 3),
        Design('hst10', [Block('hst', n_epochs=10, t0=2006.3, span=11.0, **hst)], 'HST, 10 epochs, same pointing',
               'tel', 10),
        Design('hst_euclid_roman', [Block('hst', epochs=(2006.3,), **hst), Block('euclid', epochs=(2025.3,), **euclid),
                                    Block('roman', epochs=(2028.3,), **roman)],
               'HST 2006 + Euclid 2025 + Roman 2028', 'tel', 3),
        Design('euclid_roman', [Block('euclid', epochs=(2025.3,), **euclid), Block('roman', epochs=(2028.3,), **roman)],
               'Euclid 2025 + Roman 2028', 'tel', 2),
        Design('lsst200', [Block('lsst', n_epochs=200, t0=2025.8, span=10.0, **lsst)], 'LSST-like, 200 visits / 10 yr',
               'tel', 200),
        Design('lsst200_o3', [Block('lsst', n_epochs=200, t0=2025.8, span=10.0, poly_order=3, **lsst)],
               'LSST-like, 200 visits, cubic per-visit distortion', 'tel', 200),
    ]
    return d


AREA_FOV = (3.4, 5.0, 8.0, 12.0, 20.0, 30.0, 50.0, 80.0, 120.0)


def area_designs(n_list=(2, 20, 200), fovs=AREA_FOV) -> list[Design]:
    """Field-of-view sweep at a fixed observing pattern (dither 10 % of the field, random roll per epoch), same
    detector precision, same stars and 10-yr window: only the size of the rigidly aligned unit and the number of
    epochs change."""
    return [Design(f'area_f{fov:05.1f}_e{n:03d}', [Block('area', n_epochs=n, fov=fov, dither=0.1 * fov, roll='random')],
                   label=f'{fov:g}′ field', group=f'e{n:03d}', n_epochs_total=n)
            for n in n_list for fov in fovs]


SETS = {'strategy': strategy_designs, 'telescope': telescope_designs, 'area': area_designs}

# Gaia release presets (12-18).  'dr3' = the toy as run before 12-18 (formula law, 2016.0, no field term);
# 'dr4' = measured d4k 0.9 per-star errors, epoch 2017.5, d4k correlated field term as shared modes.
GAIA_PRESETS = {
    'dr3': dict(),
    'dr3m': dict(gaia_law='dr3_measured'),
    'dr4': dict(gaia_law='d4k', gaia_epoch=2017.5, field_term=True),
}


def run(set_name: str, run_name: str, out_root: Path = DEFAULT_OUT, only=None, gaia: str = 'dr3'):
    out = Path(out_root) / run_name
    out.mkdir(parents=True, exist_ok=True)
    sysm = System(**GAIA_PRESETS[gaia])
    rows = []
    csv = out / f'{set_name}.csv'
    done = set(pd.read_csv(csv)['design']) if csv.exists() else set()
    if csv.exists():
        rows = pd.read_csv(csv).to_dict('records')
    for d in SETS[set_name]():
        if (only and d.name not in only) or d.name in done:
            continue
        rows.append(evaluate(d, sysm))
        pd.DataFrame(rows).to_csv(csv, index=False)
    (out / 'system.json').write_text(json.dumps(dataclasses.asdict(sysm), indent=1))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(prog='bp3m-survey-design', description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('run')
    a.add_argument('--set', default='strategy', choices=sorted(SETS))
    a.add_argument('--run', required=True)
    a.add_argument('--only', default=None)
    a.add_argument('--out_root', default=str(DEFAULT_OUT))
    a.add_argument('--gaia', default='dr3', choices=sorted(GAIA_PRESETS))
    p = sub.add_parser('plot')
    p.add_argument('--run', required=True)
    p.add_argument('--out_root', default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)
    if args.cmd == 'run':
        run(args.set, args.run, Path(args.out_root), args.only.split(',') if args.only else None, args.gaia)
    else:
        from bp3m.pipeline.survey_design_plots import main as pmain
        pmain(args.run, Path(args.out_root))


if __name__ == '__main__':
    main()
