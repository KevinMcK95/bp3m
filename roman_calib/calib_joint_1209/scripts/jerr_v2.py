"""jerr_v2 (12-11): jerr with k(m) CONTINUOUS in m (coordinator 12-11): k(m) = np.interp(m, bin_centres, k_bins) at the star's OWN
magnitude, clamped to the end values outside the calibrated centres (K_INTERP), used identically by the fit (_fit_axis likelihood and
clips) and the evaluation (var_pix).  Models carry k_interp = K_INTERP; load() refuses any other (jerr v1 = step in m within a bin).
jerr (12-11, user-approved Roman error-model form): new_cov = k^2 raw_cov + floor_cov, in DETECTOR PIXELS, per SCA x filter x
colour class (has F087-F146 colour / no colour: own class), x and y SEPARATE:
    var_x = k_x(m)^2 x_err^2 + f_x^2,   var_y = k_y(m)^2 y_err^2 + f_y^2,   cov_xy = 0 (raw pipeline covariance is diagonal)
k(m): values at 1-mag bins (centre b + 0.5, b = floor(mag)), linear in m between calibrated bins (n >= NMIN), flat beyond them.
floor f: constant in magnitude.  (No colour-value or position dependence of k in this version.)
Fit (fit_cells): Roman-only CAL rows used in the converged camera fit, leverage-corrected residuals mapped to detector pixels
(r = M^{-1} e / sqrt(1 - lev/2)); per (SCA, filter, class, axis) maximum likelihood of N(0, k_b^2 s^2 + f^2) over all its bins jointly
(parameters log k_b, log f), with two 5-sigma clip passes.  Schema 'roman_wfi_errmodel/4'.  Never pooled across SCAs or filters."""
import json
import numpy as np
from scipy.optimize import minimize

SCHEMA = 'roman_wfi_errmodel/4'
NMIN = 30
MB_LO, MB_HI = 14, 25
K_INTERP = 'linear_in_m_at_bin_centres, clamped'


def k_of_m(mag, bins, kv):
    """continuous k(m): linear in m between the calibrated bin centres b + 0.5, clamped to the end values beyond them."""
    return np.interp(np.asarray(mag, float), np.asarray(bins, float) + 0.5, np.asarray(kv, float))


def cls_of(col):
    return np.where(np.isfinite(np.asarray(col, float)), 'col', 'nocol')


def _fit_axis(r, s, mb, m):
    """ML fit of var = k(m)^2 s^2 + f^2 (k(m) continuous, k_of_m) with bins mb = clip(floor(m), 14, 25) selecting the rows (n >= NMIN); returns {bin: k}, f, n, clip fraction."""
    keep = np.isfinite(r) & np.isfinite(s) & (s > 0)
    for _ in range(3):
        bins = [b for b in np.unique(mb[keep]) if (keep & (mb == b)).sum() >= NMIN]
        if not bins:
            return None
        sel = keep & np.isin(mb, bins); bi = np.searchsorted(bins, mb[sel]); rr, ss, mm = r[sel], s[sel], m[sel]
        def nll(p):
            k = k_of_m(mm, bins, np.exp(p[:-1])); f = np.exp(p[-1]); v = k * k * ss * ss + f * f
            return np.sum(rr * rr / v + np.log(v))
        k0 = [np.log(max(np.sqrt(max(np.median(rr[bi == j] ** 2 / ss[bi == j] ** 2) / 0.455, 1e-4)), 0.05)) for j in range(len(bins))]
        p0 = np.r_[k0, np.log(max(0.1 * np.median(ss), 1e-4))]
        res = minimize(nll, p0, method='L-BFGS-B', bounds=[(np.log(0.05), np.log(50))] * len(bins) + [(np.log(1e-5), np.log(1.0))])
        k = np.exp(res.x[:-1]); f = float(np.exp(res.x[-1]))
        kk = k_of_m(m, bins, k)
        v = kk * kk * s * s + f * f
        new = np.isfinite(r) & np.isfinite(s) & (s > 0) & (r * r < 25 * v)
        if np.array_equal(new, keep):
            break
        keep = new
    tot = np.isfinite(r) & np.isfinite(s)
    return dict(k={int(b): float(x) for b, x in zip(bins, k)}, floor_px=f, n=int(sel.sum()), clip_frac=float(1 - keep[tot].mean()),
                converged=bool(res.success))


def fit_cells(det, filt, mag, col, rx, ry, sx, sy, log=print):
    mag = np.asarray(mag, float); mb = np.clip(np.floor(mag), MB_LO, MB_HI).astype(int); cl = cls_of(col); cells = {}
    keys = np.array([f'WFI{int(d):02d}|{f}|{c}' for d, f, c in zip(det, filt, cl)], dtype=object)
    for i, k in enumerate(np.unique(keys)):
        m = keys == k
        cx = _fit_axis(rx[m], sx[m], mb[m], mag[m]); cy = _fit_axis(ry[m], sy[m], mb[m], mag[m])
        if cx is None or cy is None:
            raise SystemExit(f'error model: cell {k} has no magnitude bin with n >= {NMIN} (no fallback)')
        cells[k] = dict(x=cx, y=cy)
        if i % 40 == 0: log(f'errfit {i + 1}/{len(np.unique(keys))} {k}: kx {cx["k"]}, fx {cx["floor_px"]:.4f} px')
    return cells


def load(path):
    e = json.load(open(path))
    if e.get('schema') != SCHEMA:
        raise SystemExit(f'{path}: schema {e.get("schema")!r}, expected {SCHEMA}')
    if e.get('k_interp') != K_INTERP:
        raise SystemExit(f'{path}: k_interp {e.get("k_interp")!r}, expected {K_INTERP!r} (jerr v1 step-in-bin models are not jerr_v2 models)')
    return e


def var_pix(em, det, filt, mag, col, sx, sy):
    """(n, 2) per-axis variances [px^2] from the error model; unknown cell = hard error."""
    if em.get('k_interp') != K_INTERP:
        raise SystemExit(f'error model {em.get("version")}: k_interp {em.get("k_interp")!r}, expected {K_INTERP!r}')
    mag = np.asarray(mag, float); cells = em['cells']; cl = cls_of(col)
    keys = np.array([f'WFI{int(d):02d}|{f}|{c}' for d, f, c in zip(det, filt, cl)], dtype=object)
    out = np.full((len(keys), 2), np.nan)
    for k in np.unique(keys):
        if k not in cells:
            raise SystemExit(f'error model {em.get("version")}: no cell {k} (no fallback)')
        m = keys == k
        for a, (ax, s) in enumerate((('x', sx), ('y', sy))):
            c = cells[k][ax]; kd = {int(t): float(v) for t, v in c['k'].items()}; b = np.array(sorted(kd)); kv = np.array([kd[t] for t in b])
            kk = k_of_m(mag[m], b, kv)
            out[m, a] = kk ** 2 * np.asarray(s, float)[m] ** 2 + c['floor_px'] ** 2
    return out


def cov_r(M, vp):
    """r-space (mas^2) covariance M diag(vp) M^T."""
    return np.einsum('nij,nj,nkj->nik', M, vp, M)


def compare(a, b):
    """stability table: per cell x axis, k ratio (median over common bins) and floor ratio b / a."""
    rows = []
    for k in sorted(set(a['cells']) & set(b['cells'])):
        for ax in ('x', 'y'):
            ca, cb = a['cells'][k][ax], b['cells'][k][ax]
            ka = {int(t): float(v) for t, v in ca['k'].items()}; kb = {int(t): float(v) for t, v in cb['k'].items()}; com = sorted(set(ka) & set(kb))
            rows.append(dict(cell=k, axis=ax, k_ratio_med=float(np.median([kb[t] / ka[t] for t in com])) if com else np.nan,
                             k_ratio_max_dev=float(np.max([abs(kb[t] / ka[t] - 1) for t in com])) if com else np.nan,
                             floor_ratio=cb['floor_px'] / ca['floor_px']))
    return rows
