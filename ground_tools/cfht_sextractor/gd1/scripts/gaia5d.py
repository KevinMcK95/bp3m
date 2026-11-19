"""Full 5-D propagation of Gaia DR3 reference stars to an observation epoch (11-02, GD-1 v4; user HARD RULE 11-02: "full 5d
astrometric propagation is always required.  A calibration is not accurate if parallax was ignored.  This is true of all telescopes.").

Replaces the PM-only propagation of the GD-1 two-step calibrations (calib_frame.at_epoch for CFHT, calib_sdss / calib_ps1
calibrators(), the held-out residuals of cfht_err_diag / cfht_err_model), which moved the stars with the PM only and carried
no parallax term in the propagated covariance.

Model (linearised astrometric model of the Gaia / Hipparcos reductions, rigorous direction):
    u(t) = < u0 + tau (p mu_a* + q mu_d) - varpi' b_E(t) / 1 au >          (all angles in radians, <.> = normalise)
  u0, p, q = unit vector and local triad (east, north) at the DR3 position (ref_epoch 2016.0); tau = (MJD - 57388.5) / 365.25
  Julian years (J2016.0); b_E(t) = barycentric position of the Earth (geocentre) at the exposure MJD (astropy
  get_body_barycentric('earth'), 'builtin' ERFA epv00 ephemeris, time scale UTC -> TDB: the convention of
  bp3m.astro_utils.get_tele_position); varpi' = parallax - zp_L21 (Lindegren+21 zero point, bp3m.gaia_zp, computed in the bp3m
  env by gaia_zp_tiles.py -> gaia_tiles_zp/).  Radial velocity 0 (perspective acceleration < 1 uas here).  Observer = geocentre:
  the topocentric term (Earth radius = 4.3e-5 au) is < 0.01 % of the parallax displacement.
  To first order: d(alpha*) = varpi' f_a + mu_a* tau, d(delta) = varpi' f_d + mu_d tau with the parallax factors
    f_a = X sin(a) - Y cos(a),  f_d = X cos(a) sin(d) + Y sin(a) sin(d) - Z cos(d)        ((X, Y, Z) = b_E in au)
  (= bp3m.astro_utils.get_parallax_factors, sign fixed 2026-09-01).
Covariance at the epoch: C(t) = J C5 J^T,  J = [[1, 0, f_a, tau, 0], [0, 1, f_d, 0, tau]] on (alpha*, delta, varpi, mu_a*, mu_d)
  with the FULL published 5x5 covariance (all 10 correlations).  The L21 zero-point uncertainty (a few uas, common to all stars)
  is not added (< 1e-4 of the per-star position variance at G > 15).  Cross-epoch covariance of the prediction (for shared-error
  tests): Cov(t_i, t_k) = J_i C5 J_k^T = (J_i L)(J_k L)^T, L L^T = C5 (loadings()).
Why the zero point is applied: the L21 zero point is a bias of the PUBLISHED parallax (Gaia's along-scan systematics project onto
  the parallax parameter); the true parallactic displacement seen from another telescope is varpi_true f, varpi_true = varpi - zp.
  The same corrected parallax is what the BP3M Gaia model uses at every level (memory feedback_parallax_zero_point, 10-28).  At
  zp ~ -0.02 to -0.04 mas the effect is <= 0.04 mas per star here (vs CFHT 5-30 mas, PS1 15-20, SDSS 9): applied by rule.
2p sources (astrometric_params_solved = 3): no parallax / PM -> no defensible motion model (their DR3 position is a 2016.0 position
  whose error already includes a PM prior of the 2p solution).  They are NEVER calibrators (calib_frame*.fitstar, calib_sdss /
  calib_ps1 load_gaia: 5p / 6p only); in the CFHT frame matcher (gaia_match) they stay at their 2016.0 position with their
  position covariance only, exactly as before (match context only, never in a fit or a pull).

Functions: earth_bary_au, parallax_factors, cov5, loadings, propagate, at_epoch5d (drop-in for calib_frame.at_epoch), predict_matched
(drop-in for the inline propagation of calib_sdss / calib_ps1 calibrators()), load_zp (sidecar join).  Env: sextr_cfht (numpy, astropy)."""
import os, numpy as np, pandas as pd
from pathlib import Path

MAS = 3.6e6
MAS2RAD = np.pi / 180 / MAS
GAIA_REF_MJD = 57388.5          # J2016.0 = JD 2457389.0
JYEAR = 365.25
TAG = '5d_l21'                  # header value of the propagation (GAIAPROP)
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G1 = GD1_DIR
ZP_DIR = G1 / 'gaia_tiles_zp'
CORR = [('ra', 'dec'), ('ra', 'parallax'), ('ra', 'pmra'), ('ra', 'pmdec'), ('dec', 'parallax'), ('dec', 'pmra'), ('dec', 'pmdec'),
        ('parallax', 'pmra'), ('parallax', 'pmdec'), ('pmra', 'pmdec')]
P5 = ['ra', 'dec', 'parallax', 'pmra', 'pmdec']

def mode():
    """GD1_GAIA_PROP: '5d' (default, the rule) or 'pm_legacy' (the pre-v4 PM-only propagation, for regression tests ONLY)."""
    m = os.environ.get('GD1_GAIA_PROP', '5d')
    if m not in ('5d', 'pm_legacy'): raise ValueError(f'GD1_GAIA_PROP={m!r}: expected 5d or pm_legacy')
    return m

def earth_bary_au(mjd):
    """Barycentric (ICRS) position of the geocentre in au, (n, 3), at UTC MJD (astropy builtin ephemeris, as bp3m)."""
    from astropy.time import Time
    from astropy.coordinates import get_body_barycentric, solar_system_ephemeris
    import astropy.units as u
    mjd = np.atleast_1d(np.asarray(mjd, float))
    um, inv = np.unique(mjd, return_inverse=True)              # one ephemeris call per distinct epoch
    with solar_system_ephemeris.set('builtin'):
        e = get_body_barycentric('earth', Time(um, format='mjd', scale='utc'))
    B = np.c_[e.x.to_value(u.au), e.y.to_value(u.au), e.z.to_value(u.au)]
    return B[inv.ravel()]

def parallax_factors(ra, dec, B):
    """(f_a, f_d): displacement in (alpha*, delta) per unit parallax for Earth barycentric position B (n, 3) or (3,) in au."""
    a, d = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float)); B = np.asarray(B, float)
    X, Y, Z = (B[..., 0], B[..., 1], B[..., 2])
    return X * np.sin(a) - Y * np.cos(a), X * np.cos(a) * np.sin(d) + Y * np.sin(a) * np.sin(d) - Z * np.cos(d)

def cov5(g):
    """(n, 5, 5) published covariance of (alpha*, delta, varpi, mu_a*, mu_d) in mas, mas/yr (all 10 correlations)."""
    s = np.stack([np.asarray(g[f'{c}_error'], float) for c in P5], -1)
    R = np.broadcast_to(np.eye(5), (len(s), 5, 5)).copy()
    for a, b in CORR:
        i, k = P5.index(a), P5.index(b); r = np.nan_to_num(np.asarray(g[f'{a}_{b}_corr'], float))
        R[:, i, k] = R[:, k, i] = r
    return R * s[:, :, None] * s[:, None, :]

def jac(fa, fd, tau):
    """(n, 2, 5) Jacobian of the predicted (alpha*, delta) offsets w.r.t. the 5 parameters."""
    fa, fd, tau = np.broadcast_arrays(np.atleast_1d(fa), np.atleast_1d(fd), np.atleast_1d(tau))
    J = np.zeros((len(fa), 2, 5)); J[:, 0, 0] = 1; J[:, 1, 1] = 1
    J[:, 0, 2] = fa; J[:, 1, 2] = fd; J[:, 0, 3] = tau; J[:, 1, 4] = tau
    return J

def loadings(C5, J):
    """(n, 2, 5) W = J L with L L^T = C5 (Cholesky; eigen square root where C5 is not numerically positive definite), so that the
    prediction covariance between two epochs of one star is W_i W_k^T (and the variance at one epoch W W^T)."""
    try:
        L = np.linalg.cholesky(C5)
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(C5); L = V * np.sqrt(np.clip(w, 0, None))[:, None, :]
    return J @ L

def _check(g):
    if 'ref_epoch' in g and not np.all(np.asarray(g['ref_epoch'], float) == 2016.0):
        raise ValueError('gaia5d: ref_epoch != 2016.0 present (DR3 only)')

def propagate(g, mjd, zp=None, need_zp=True):
    """Apparent (geocentric) position of Gaia DR3 sources at UTC MJD `mjd` (scalar or per row), full 5D.
    g: DataFrame / dict of Gaia DR3 columns (ra, dec, parallax, pmra, pmdec, their errors and the 10 correlations,
    astrometric_params_solved).  zp: L21 zero point (mas) per row (column zp_l21 of g if None).
    Returns dict: ra, dec (deg), cxx, cyy, cxy (mas^2 in alpha*, delta), fa, fd, tau, has5 (5p / 6p), and J (n, 2, 5), C5.
    Rows without a 5-parameter solution (2p): ra, dec = DR3 2016.0 position, covariance = position part only, has5 False."""
    _check(g)
    ra0, de0 = np.asarray(g['ra'], float), np.asarray(g['dec'], float); n = len(ra0)
    mjd = np.broadcast_to(np.asarray(mjd, float), (n,))
    aps = np.asarray(g['astrometric_params_solved'])
    has5 = np.isin(aps, (31, 95)) & np.isfinite(np.asarray(g['parallax'], float)) & np.isfinite(np.asarray(g['pmra'], float)) & np.isfinite(np.asarray(g['pmdec'], float))
    if zp is None: zp = np.asarray(g['zp_l21'], float) if 'zp_l21' in g else None
    if zp is None:
        if need_zp: raise ValueError('gaia5d.propagate: no L21 zero point (zp_l21) given; load it with load_zp (rule: L21 at all levels)')
        zp = np.zeros(n)
    zp = np.asarray(zp, float)
    if need_zp and not np.all(np.isfinite(zp[has5])):
        raise ValueError(f'gaia5d.propagate: {int((~np.isfinite(zp[has5])).sum())} 5p/6p sources without an L21 zero point')
    tau = (mjd - GAIA_REF_MJD) / JYEAR
    B = earth_bary_au(mjd)
    fa, fd = parallax_factors(ra0, de0, B)
    plx = np.where(has5, np.asarray(g['parallax'], float) - np.nan_to_num(zp), 0.0)
    pa = np.where(has5, np.asarray(g['pmra'], float), 0.0); pd_ = np.where(has5, np.asarray(g['pmdec'], float), 0.0)
    a, d = np.radians(ra0), np.radians(de0)
    u0 = np.c_[np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]
    p = np.c_[-np.sin(a), np.cos(a), np.zeros(n)]
    q = np.c_[-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)]
    r = u0 + (tau * pa * MAS2RAD)[:, None] * p + (tau * pd_ * MAS2RAD)[:, None] * q - (plx * MAS2RAD)[:, None] * B
    r /= np.linalg.norm(r, axis=1)[:, None]
    ra = np.degrees(np.arctan2(r[:, 1], r[:, 0])) % 360; dec = np.degrees(np.arcsin(np.clip(r[:, 2], -1, 1)))
    ra = np.where(has5, ra, ra0); dec = np.where(has5, dec, de0)
    gg = {k: np.asarray(g[k], float) for k in [f'{c}_error' for c in P5] + [f'{a}_{b}_corr' for a, b in CORR]}
    for c in ('parallax', 'pmra', 'pmdec'): gg[f'{c}_error'] = np.where(has5, gg[f'{c}_error'], 0.0)
    C5 = cov5(gg)
    J = jac(np.where(has5, fa, 0.0), np.where(has5, fd, 0.0), np.where(has5, tau, 0.0))
    C2 = J @ C5 @ np.swapaxes(J, -1, -2)
    return dict(ra=ra, dec=dec, cxx=C2[:, 0, 0], cyy=C2[:, 1, 1], cxy=C2[:, 0, 1], fa=fa, fd=fd, tau=tau, has5=has5, J=J, C5=C5)

def pm_legacy(g, dt):
    """The pre-v4 propagation (calib_sdss / calib_ps1 calibrators(), verbatim): PM only, linear in RA, position / PM covariance."""
    cosd = np.cos(np.radians(g.dec.values))
    rag = g.ra.values + g.pmra.values * dt / MAS / cosd; deg = g.dec.values + g.pmdec.values * dt / MAS
    e = lambda c: g[c].values
    gxx = e('ra_error') ** 2 + dt ** 2 * e('pmra_error') ** 2 + 2 * dt * e('ra_pmra_corr') * e('ra_error') * e('pmra_error')
    gyy = e('dec_error') ** 2 + dt ** 2 * e('pmdec_error') ** 2 + 2 * dt * e('dec_pmdec_corr') * e('dec_error') * e('pmdec_error')
    gxy = (e('ra_dec_corr') * e('ra_error') * e('dec_error') + dt * e('ra_pmdec_corr') * e('ra_error') * e('pmdec_error')
           + dt * e('dec_pmra_corr') * e('dec_error') * e('pmra_error') + dt ** 2 * e('pmra_pmdec_corr') * e('pmra_error') * e('pmdec_error'))
    return rag, deg, gxx, gyy, gxy

def predict_matched(g, mjd):
    """(ra, dec, gxx, gyy, gxy) of matched Gaia calibrators at their detections' UTC MJD (per row), per GD1_GAIA_PROP.
    The legacy mode reproduces calib_sdss / calib_ps1 bit for bit (epoch = 2000 + (mjd - 51544.5) / 365.25, dt = epoch - ref_epoch)."""
    if mode() == 'pm_legacy':
        ep = 2000.0 + (np.asarray(mjd, float) - 51544.5) / 365.25
        return pm_legacy(g, ep - g.ref_epoch.values)
    P = propagate(g, mjd)
    if not P['has5'].all(): raise ValueError('predict_matched: calibrators must be 5p / 6p')
    return P['ra'], P['dec'], P['cxx'], P['cyy'], P['cxy']

def at_epoch5d(g, mjd, ra0, dec0):
    """Drop-in for calib_frame.at_epoch(g, year, ra0, dec0) with the full 5D propagation at the (mid-exposure) UTC MJD:
    columns xi, eta (tangent plane at ra0, dec0), cxx, cyy, cxy (mas^2), fitstar (5p / 6p, RUWE < 1.4, excess-noise sig < 2, as
    before); plus fa, fd (parallax factors) for diagnostics.  2p rows: 2016.0 position, position covariance, fitstar False."""
    from val_common import tangent
    g = g.copy(); P = propagate(g, mjd)
    g['xi'], g['eta'] = tangent(P['ra'], P['dec'], ra0, dec0)
    g['cxx'], g['cyy'], g['cxy'] = P['cxx'], P['cyy'], P['cxy']
    g['fa'], g['fd'] = P['fa'], P['fd']
    has = g.astrometric_params_solved.values >= 31
    if not np.array_equal(has, P['has5']): raise ValueError('at_epoch5d: 5p/6p sources without finite parallax / PM')
    g['fitstar'] = has & (g.ruwe < 1.4) & (g.astrometric_excess_noise_sig < 2)
    return g

def load_zp(source_id, tiles):
    """L21 zero point (mas) per source_id from gaia_tiles_zp/<tile>.parquet (tile names as gaia_tiles/); hard error if a tile or a
    source is missing (no fallback).  Returns a float array aligned with source_id (NaN for 2p: no parallax, never used)."""
    parts = []
    for t in tiles:
        f = ZP_DIR / t
        if not f.exists(): raise FileNotFoundError(f'L21 zero-point tile missing: {f} (run gaia_zp_tiles.py in bp3m-test)')
        parts.append(pd.read_parquet(f, columns=['source_id', 'zp_l21', 'has_parallax']))
    Z = pd.concat(parts, ignore_index=True).drop_duplicates('source_id').set_index('source_id')
    sid = np.asarray(source_id, np.int64)
    miss = ~np.isin(sid, Z.index.values)
    if miss.any(): raise KeyError(f'load_zp: {int(miss.sum())} source_ids without a zero-point row')
    z = Z.zp_l21.reindex(sid).to_numpy(float)
    bad = Z.has_parallax.reindex(sid).to_numpy(bool) & ~np.isfinite(z)
    if bad.any(): raise ValueError(f'load_zp: {int(bad.sum())} sources with a parallax but no zero point')
    return z
