"""Shared helpers for the validation scripts."""
import os, sys, numpy as np, pandas as pd
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(__file__))
from ldac import read_ldac

from gt_paths import data_root, work_root        # ground_tools/common/paths.py (GROUND_WORK_ROOT / GROUND_DATA_ROOT)
ROOT = str(work_root('cfht_sextractor'))           # recipe work dir: frames.txt, out/, validation/ (was kmckinnon's cfht_sextractor)
VAL = f'{ROOT}/validation'
DEG2MAS2 = 3.6e6 ** 2

def frames():
    """DataFrame of downloaded frames: group, exp, ra, dec, filter, exptime, mjd."""
    rows = [l.split() for l in open(f'{ROOT}/frames.txt') if l.strip()]
    f = pd.DataFrame(rows, columns=['group', 'exp', 'ra', 'dec', 'filter', 'exptime', 'mjd'])
    for c in ['ra', 'dec', 'exptime', 'mjd']:
        f[c] = f[c].astype(float)
    f['band'] = f['filter'].str[0]
    return f.set_index('exp')

def load_cat(exp, group=None):
    if group is None:
        group = frames().loc[exp, 'group']
    return read_ldac(f"{ROOT}/{os.environ.get('CAT_DIR', 'out')}/{group}/{exp}.cat.ldac")

def tangent(ra, dec, ra0, dec0):
    """Gnomonic projection, returns xi, eta in degrees."""
    ra, dec, ra0, dec0 = map(np.radians, (ra, dec, ra0, dec0))
    c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
    xi = np.cos(dec) * np.sin(ra - ra0) / c
    eta = (np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / c
    return np.degrees(xi), np.degrees(eta)

def match(ra1, dec1, ra2, dec2, r_arcsec):
    """Nearest-neighbour match 1 -> 2; returns (i1, i2, sep_arcsec) for pairs within r."""
    ra0, dec0 = np.median(ra1), np.median(dec1)
    x1, y1 = tangent(ra1, dec1, ra0, dec0); x2, y2 = tangent(ra2, dec2, ra0, dec0)
    t = cKDTree(np.c_[x2, y2])
    d, j = t.query(np.c_[x1, y1], distance_upper_bound=r_arcsec / 3600)
    ok = np.isfinite(d)
    return np.where(ok)[0], j[ok], d[ok] * 3600

def poly_design(x, y, order):
    cols = [np.ones_like(x)]
    for n in range(1, order + 1):
        for k in range(n + 1):
            cols.append(x ** (n - k) * y ** k)
    return np.vstack(cols).T

def fit_poly(xs, ys, xt, yt, order=1, w=None, nclip=3, clip=4.0):
    """Fit (xt, yt) = P(xs, ys) by least squares with sigma clipping. Returns predict(x, y) and jacobian(x, y)."""
    x0, y0, s = np.mean(xs), np.mean(ys), max(np.ptp(xs), np.ptp(ys), 1e-9)
    u, v = (xs - x0) / s, (ys - y0) / s
    keep = np.ones(len(xs), bool)
    w = np.ones(len(xs)) if w is None else w
    for _ in range(nclip + 1):
        A = poly_design(u[keep], v[keep], order) * np.sqrt(w[keep])[:, None]
        cx = np.linalg.lstsq(A, xt[keep] * np.sqrt(w[keep]), rcond=None)[0]
        cy = np.linalg.lstsq(A, yt[keep] * np.sqrt(w[keep]), rcond=None)[0]
        A_all = poly_design(u, v, order)
        r = np.hypot(xt - A_all @ cx, yt - A_all @ cy)
        sig = 1.4826 * np.median(r[keep]) + 1e-12
        keep = r < clip * sig
    def predict(x, y):
        A = poly_design((x - x0) / s, (y - y0) / s, order)
        return A @ cx, A @ cy
    def jac(x, y, h=1e-3):
        px1, py1 = predict(x + h, y); px0, py0 = predict(x - h, y)
        qx1, qy1 = predict(x, y + h); qx0, qy0 = predict(x, y - h)
        return np.stack([np.stack([(px1 - px0), (qx1 - qx0)], -1), np.stack([(py1 - py0), (qy1 - qy0)], -1)], -2) / (2 * h)
    return predict, jac, keep

def whiten(dx, dy, cxx, cyy, cxy):
    """Whitened residual components z1, z2 (Cholesky) and per-axis pulls dx/sqrt(cxx), dy/sqrt(cyy)."""
    l11 = np.sqrt(cxx)
    l21 = cxy / l11
    l22 = np.sqrt(np.clip(cyy - l21 ** 2, 1e-30, None))
    z1 = dx / l11
    z2 = (dy - l21 * z1) / l22
    return z1, z2, dx / np.sqrt(cxx), dy / np.sqrt(cyy)

def robust(z):
    z = np.asarray(z); z = z[np.isfinite(z)]
    if len(z) < 5:
        return np.nan, np.nan, np.nan, len(z)
    med = np.median(z); rs = 1.4826 * np.median(np.abs(z - med))
    zc = z[np.abs(z - med) < 5 * max(rs, 1e-9)]
    return med, rs, np.std(zc), len(z)

def read_photcal(exp):
    p = f'{data_root("CFHT/UNIONS/cat_files")}/{exp}.photcal.cat'        # read-only input
    a = np.loadtxt(p, comments='#')
    return pd.DataFrame(a, columns=['ra', 'dec', 'x', 'y', 'ext', 'mag', 'magerr', 'flux_radius', 'flags', 'photflags'])

def gaia_at_epoch(name, mjd, ra0, dec0):
    """Gaia DR3 5p/6p sources propagated (linear, no parallax) from 2016.0 to the frame epoch, in the tangent plane
    at (ra0, dec0). Returns DataFrame with xi, eta (deg) and covariance cxx, cyy, cxy (mas^2)."""
    g = pd.read_csv(f'{VAL}/gaia/{name}.csv')
    g = g[g.astrometric_params_solved >= 31].copy()
    dt = (2000.0 + (mjd - 51544.5) / 365.25) - 2016.0
    cosd = np.cos(np.radians(g.dec))
    g['ra_e'] = g.ra + g.pmra * dt / 3.6e6 / cosd
    g['dec_e'] = g.dec + g.pmdec * dt / 3.6e6
    sa, sd, spa, spd = g.ra_error, g.dec_error, g.pmra_error, g.pmdec_error
    caa = sa ** 2 + 2 * dt * g.ra_pmra_corr * sa * spa + dt ** 2 * spa ** 2
    cdd = sd ** 2 + 2 * dt * g.dec_pmdec_corr * sd * spd + dt ** 2 * spd ** 2
    cad = (g.ra_dec_corr * sa * sd + dt * (g.ra_pmdec_corr * sa * spd + g.dec_pmra_corr * sd * spa)
           + dt ** 2 * g.pmra_pmdec_corr * spa * spd)
    g['cxx'], g['cyy'], g['cxy'] = caa, cdd, cad
    g['xi'], g['eta'] = tangent(g.ra_e.values, g.dec_e.values, ra0, dec0)
    return g

def match_offset(ra1, dec1, ra2, dec2, r0=5.0, r=0.5):
    """Match 1 -> 2 after removing a global offset (median of nearest neighbours within r0 arcsec)."""
    ra0, dec0 = np.median(ra1), np.median(dec1)
    x1, y1 = tangent(ra1, dec1, ra0, dec0); x2, y2 = tangent(ra2, dec2, ra0, dec0)
    t = cKDTree(np.c_[x2, y2])
    d, j = t.query(np.c_[x1, y1], distance_upper_bound=r0 / 3600)
    ok = np.isfinite(d)
    ox, oy = np.median(x2[j[ok]] - x1[ok]), np.median(y2[j[ok]] - y1[ok])
    d, j = t.query(np.c_[x1 + ox, y1 + oy], distance_upper_bound=r / 3600)
    ok = np.isfinite(d)
    return np.where(ok)[0], j[ok], d[ok] * 3600

def gaia_match(ccd, xi, eta, snr, gx, gy, r_final=0.4):
    """Per-CCD robust match of CFHT tangent-plane positions (xi, eta, deg; from the crude Elixir header WCS) to Gaia
    (gx, gy): offset search by a 2-D histogram of all separations < 40", 1" match, per-CCD cubic map, re-match
    within r_final arcsec. Returns jj (Gaia index or -1), ok, and the mapped positions (px, py) of every source."""
    tree = cKDTree(np.c_[gx, gy])
    jj = np.full(len(xi), -1); ok = np.zeros(len(xi), bool)
    PX, PY = np.full(len(xi), np.nan), np.full(len(xi), np.nan)
    for k in np.unique(ccd):
        s = np.where(ccd == k)[0]
        br = s[snr[s] > 30]
        if len(br) < 25:
            continue
        nb = tree.query_ball_point(np.c_[xi[br], eta[br]], r=60.0 / 3600)
        if not any(len(n) for n in nb):
            continue
        dxs = np.concatenate([gx[n] - xi[b] for b, n in zip(br, nb) if n]) * 3600
        dys = np.concatenate([gy[n] - eta[b] for b, n in zip(br, nb) if n]) * 3600
        H, ex, ey = np.histogram2d(dxs, dys, bins=40, range=[[-60, 60], [-60, 60]])   # 3" bins: tolerant of rotation/scale errors
        ia, ib = np.unravel_index(np.argmax(H), H.shape)
        cx, cy = (ex[ia] + ex[ia + 1]) / 2, (ey[ib] + ey[ib + 1]) / 2
        near = (np.abs(dxs - cx) < 4) & (np.abs(dys - cy) < 4)
        ox, oy = np.median(dxs[near]) / 3600, np.median(dys[near]) / 3600
        # affine on a 4" match, then cubic on a 1" match
        d0, j0 = tree.query(np.c_[xi[s] + ox, eta[s] + oy], distance_upper_bound=4.0 / 3600)
        m0 = np.isfinite(d0) & (snr[s] > 20)
        if m0.sum() < 25:
            continue
        pa, _, _ = fit_poly(xi[s][m0], eta[s][m0], gx[j0[m0]], gy[j0[m0]], order=1, clip=3.0, nclip=5)
        ax_, ay_ = pa(xi[s], eta[s])
        d1, j1 = tree.query(np.c_[ax_, ay_], distance_upper_bound=1.0 / 3600)
        m1 = np.isfinite(d1) & (snr[s] > 20)
        if m1.sum() < 25:
            continue
        pred, _, _ = fit_poly(xi[s][m1], eta[s][m1], gx[j1[m1]], gy[j1[m1]], order=3)
        px, py = pred(xi[s], eta[s])
        d3, j3 = tree.query(np.c_[px, py], distance_upper_bound=0.6 / 3600)   # one more cubic iteration
        m3 = np.isfinite(d3) & (snr[s] > 10)
        if m3.sum() >= 25:
            pred, _, _ = fit_poly(xi[s][m3], eta[s][m3], gx[j3[m3]], gy[j3[m3]], order=3)
            px, py = pred(xi[s], eta[s])
        PX[s], PY[s] = px, py
        d2, j2 = tree.query(np.c_[px, py], distance_upper_bound=r_final / 3600)
        m2 = np.isfinite(d2)
        jj[s[m2]] = j2[m2]; ok[s[m2]] = True
    return jj, ok, PX, PY
