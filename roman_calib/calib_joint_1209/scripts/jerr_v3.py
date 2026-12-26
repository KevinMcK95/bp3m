"""jerr_v3 (12-12, user decision for v3_1211d): Roman error model fitted ROBUSTLY to binned residual variances (Euclid cam16 kf_fit2
style), replacing the Gaussian-ML jerr_v2 (its 5-sigma self-clipped ML is dominated by the non-Gaussian shoulders: floors collapse to 0 and
k blows up to 4-6 at the bright end; kfdiag_1211c).  v3_1211c's jerr_v2 model is SUPERSEDED, not adopted.
Form (unchanged user rule): var_axis = k_axis(m)^2 err_axis^2 + f_axis^2 in DETECTOR PIXELS, cov_xy = 0, per SCA x filter x colour class
(col = finite F087-F146 colour / nocol = own class) x axis (x, y separate); floor constant in magnitude.  Never pooled.
k(m): 3-knot piecewise linear, knots = [bright cut of the filter, 21.0, the cell x axis faint data limit (centre of its faintest 0.5-mag bin
with n >= NMIN)], k(m) = np.interp(m, knots, k_knots): linear between knots, CLAMPED (constant) beyond the end knots (K_INTERP).
Fit (fit_cells): rows = Roman-only CAL rows used in the converged camera fit, leverage-corrected detector-pixel residuals r; 0.5-mag bins
(floor(2m)/2, centre + 0.25) from the bright cut, n >= NMIN; robust bin variance s2 = median(r^2) / 0.45494 (Gaussian-equivalent; tail-
insensitive), its error s2 * 1.66 / sqrt(n), C = median raw variance err^2 of the bin; weighted least squares of s2 = k(m_c)^2 C + f^2 with
bounds k in [0.05, 50], f in [0, 1] px.  Colourless (nocol) cells: Gaussian hierarchical prior on each knot value centred on the MEDIAN over
the 18 SCAs of the coloured-class fits of the same filter x axis, width HSK (absolute, in k).  Schema 'roman_wfi_errmodel/5'."""
import json
import numpy as np
from scipy.optimize import least_squares

SCHEMA = 'roman_wfi_errmodel/5'
NMIN = 40
MAD = 0.45494
KNOT_MID = 21.0
FAINT_CAP = 26.0          # as Euclid kf_fit2 pw3_band_knots (faint knot capped at 26)
HSK = 0.15
K_INTERP = 'piecewise_linear_at_3_knots, clamped'
FIT = 'robust_binned_wlsq (kf_fit2 style): s2 = median(r^2)/0.45494 per 0.5-mag bin, n >= 40, sigma = s2*1.66/sqrt(n), C = bin median raw variance'


def cls_of(col):
    return np.where(np.isfinite(np.asarray(col, float)), 'col', 'nocol')


def k_of_m(mag, knots, kv):
    """k(m) piecewise linear between the knots, clamped (constant) beyond the end knots."""
    return np.interp(np.asarray(mag, float), np.asarray(knots, float), np.asarray(kv, float))


def bin_table(r, s, m, cut):
    """0.5-mag bins from the bright cut: mb (lower edge), mc, n, s2 (robust), C (median raw var); only n >= NMIN."""
    ok = np.isfinite(r) & np.isfinite(s) & (s > 0) & np.isfinite(m)
    r, s, m = r[ok], s[ok], m[ok]; mb = np.floor(m * 2) / 2
    ub, inv = np.unique(mb, return_inverse=True); out = []
    for j, b in enumerate(ub):
        w = inv == j
        if w.sum() < NMIN or b + 0.5 <= cut: continue
        out.append((b, b + 0.25, int(w.sum()), float(np.median(r[w] ** 2) / MAD), float(np.median(s[w] ** 2))))
    return np.array(out, float).reshape(-1, 5)


def knots_for(cut, bt):
    mf = min(float(bt[:, 1].max()), FAINT_CAP); mid = KNOT_MID if cut + 0.25 < KNOT_MID < mf - 0.25 else 0.5 * (cut + mf)
    return [float(cut), float(mid), mf]


def fit_axis(bt, cut, prior=None):
    """weighted LSQ on the bin table; prior = 3 knot-value centres (nocol only).  Returns dict."""
    if len(bt) < 3:
        return None
    kn = knots_for(cut, bt); mc, n, s2, C = bt[:, 1], bt[:, 2], bt[:, 3], bt[:, 4]; sig = s2 * 1.66 / np.sqrt(n)
    def res(p):
        r = (k_of_m(mc, kn, p[:3]) ** 2 * C + p[3] ** 2 - s2) / sig
        return r if prior is None else np.r_[r, (p[:3] - np.asarray(prior)) / HSK]
    s = least_squares(res, x0=[1.5, 1.2, 1.0, 0.01], bounds=([0.05] * 3 + [0.0], [50.0] * 3 + [1.0]))
    k = s.x[:3]; f = float(s.x[3])
    return dict(knots=kn, k=[float(v) for v in k], floor_px=f, n=int(n.sum()), n_bins=int(len(bt)), m_range=[float(mc.min()), float(mc.max())],
                chi2_bins=float(np.mean(s.fun[:len(bt)] ** 2)), prior=None if prior is None else [float(v) for v in prior], prior_sd=None if prior is None else HSK,
                at_bound=dict(floor0=bool(f < 1e-4), k_lo=[bool(v <= 0.0501) for v in k], k_hi=[bool(v >= 49.9) for v in k]), converged=bool(s.success))


def fit_cells(det, filt, mag, col, rx, ry, sx, sy, cut, log=print):
    """cut = {filter: bright cut}.  Coloured cells first; nocol priors = median over SCAs of the coloured knot values (same filter x axis)."""
    mag = np.asarray(mag, float); cl = cls_of(col)
    keys = np.array([f'WFI{int(d):02d}|{f}|{c}' for d, f, c in zip(det, filt, cl)], dtype=object)
    uk = sorted(np.unique(keys), key=lambda k: (k.split('|')[2] != 'col', k)); cells = {}; tabs = {}
    for k in uk:
        m = keys == k; f = k.split('|')[1]
        tabs[k] = {a: bin_table(np.asarray(r, float)[m], np.asarray(s, float)[m], mag[m], float(cut[f])) for a, r, s in (('x', rx, sx), ('y', ry, sy))}
    prior = {}
    for i, k in enumerate(uk):
        _, f, c = k.split('|'); cells[k] = {}
        if c == 'nocol' and not prior:
            for kk, v in cells.items():
                if kk.split('|')[2] != 'col': continue
                for a in ('x', 'y'): prior.setdefault((kk.split('|')[1], a), []).append(v[a]['k'])
            prior = {q: np.median(np.array(v), axis=0) for q, v in prior.items()}
        for a in ('x', 'y'):
            pr = prior.get((f, a)) if c == 'nocol' else None
            if c == 'nocol' and pr is None:
                raise SystemExit(f'error model: no coloured-class prior for {f} {a} (no fallback)')
            r = fit_axis(tabs[k][a], float(cut[f]), pr)
            if r is None:
                raise SystemExit(f'error model: cell {k} axis {a} has {len(tabs[k][a])} bins with n >= {NMIN} (< 3; no fallback)')
            cells[k][a] = r
        if i % 40 == 0: log(f'errfit {i + 1}/{len(uk)} {k}: kx {np.round(cells[k]["x"]["k"], 3).tolist()} at {np.round(cells[k]["x"]["knots"], 2).tolist()}, fx {cells[k]["x"]["floor_px"]:.4f} px')
    return cells, tabs, {f'{q[0]}|{q[1]}': [float(x) for x in v] for q, v in prior.items()}


def load(path):
    e = json.load(open(path))
    if e.get('schema') != SCHEMA:
        raise SystemExit(f'{path}: schema {e.get("schema")!r}, expected {SCHEMA}')
    if e.get('k_interp') != K_INTERP:
        raise SystemExit(f'{path}: k_interp {e.get("k_interp")!r}, expected {K_INTERP!r}')
    return e


def var_pix(em, det, filt, mag, col, sx, sy):
    """(n, 2) per-axis variances [px^2]; unknown cell = hard error."""
    if em.get('schema') != SCHEMA or em.get('k_interp') != K_INTERP:
        raise SystemExit(f'error model {em.get("version")}: schema/k_interp {em.get("schema")!r}/{em.get("k_interp")!r}, expected {SCHEMA}/{K_INTERP!r}')
    mag = np.asarray(mag, float); cells = em['cells']; cl = cls_of(col)
    keys = np.array([f'WFI{int(d):02d}|{f}|{c}' for d, f, c in zip(det, filt, cl)], dtype=object)
    out = np.full((len(keys), 2), np.nan)
    for k in np.unique(keys):
        if k not in cells:
            raise SystemExit(f'error model {em.get("version")}: no cell {k} (no fallback)')
        m = keys == k
        for a, (ax, s) in enumerate((('x', sx), ('y', sy))):
            c = cells[k][ax]
            out[m, a] = k_of_m(mag[m], c['knots'], c['k']) ** 2 * np.asarray(s, float)[m] ** 2 + c['floor_px'] ** 2
    return out


def cov_r(M, vp):
    """r-space (mas^2) covariance M diag(vp) M^T."""
    return np.einsum('nij,nj,nkj->nik', M, vp, M)


def compare(a, b):
    """stability table b vs a: per cell x axis, k ratio at the three knots (k evaluated at b's knots for both) and floor ratio."""
    rows = []
    for k in sorted(set(a['cells']) & set(b['cells'])):
        for ax in ('x', 'y'):
            ca, cb = a['cells'][k][ax], b['cells'][k][ax]; kn = cb['knots']
            ra = k_of_m(kn, ca['knots'], ca['k']); rb = np.asarray(cb['k'])
            rows.append(dict(cell=k, axis=ax, k_ratio_med=float(np.median(rb / ra)), k_ratio_max_dev=float(np.max(np.abs(rb / ra - 1))),
                             floor_ratio=cb['floor_px'] / ca['floor_px'] if ca['floor_px'] > 0 else np.nan,
                             floor_diff_mas=110.0 * (cb['floor_px'] - ca['floor_px'])))
    return rows
