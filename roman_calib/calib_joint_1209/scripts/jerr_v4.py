"""jerr_v4 (12-12, user decision for v3_1211d): Roman error model 'pw3b + kernel', schema 'roman_wfi_errmodel/6'.
Per row (detector px, cov_xy = 0), per SCA x filter x ROW CLASS (gaia_col / gaia_nocol / self_col / self_nocol: Gaia and Roman-only rows are
separate classes, Euclid lesson) x axis, never pooled across SCAs:
    V_axis = k_axis(m)^2 C_axis + f_axis^2 + b_axis^2 g(m_read1; m_b)
  k(m): 3-knot piecewise linear (jerr_v3 knots: bright cut, 21, cell faint limit), clamped beyond the end knots, >= 0.05 (as Euclid kf_pw3).
  C: per-row raw PSF centroid variance (x_err^2, y_err^2).
  g: bright-only quadratic in FIRST-READ instrumental magnitude m_read1 = -2.5 log10(rate * frame_time * reads in resultant 0):
     g = (m_b - m_read1)^2 for m_read1 < m_b, else 0 (Euclid kf_bright.g_bright, form 'quad').  m_b per filter or shared (model['bright']).
Within-image correlated term (Euclid euclid_corr_noise form, group = exposure x SCA instead of quadrant):
    Cov(e_i, e_j) += s1_ax^2 exp(-(d_ij / l1)^2) + s2_ax^2 exp(-(d_ij / l2)^2)   for i != j in the same exposure x SCA (d in detector px)
  per filter (amplitudes per SCA, hierarchical); its zero-lag value K(0) = s1^2 + s2^2 is PART of the fitted floor f^2 (f^2 = f_white^2 + K(0)),
  so the per-row variance V above is the TOTAL variance and the option-B solve weights are diag(V) (user 12-12: kernel only at zero lag in the
  weights; cross-star structure not in the weights).  Optional same-star same-visit term f_sv(m) (Euclid f(m)) in model['star_visit'].
Kernel forms (model['kernel']['kform']): 'abs' as above; 'corrcoef' (j34e/j34g 12-12): Cov_ij = sqrt(V_i V_j) c(d), c = c1 exp(-(d/l1)^2)
  + c2 exp(-(d/l2)^2) (stored as s1_px = sqrt(c1), s2_px = sqrt(c2), dimensionless): the zero-lag correlated part is c(0) V_i, so V stays the
  total and nothing is added on top of the floor (full_cov sets diag = V).
Functions: cls_of, k_of_m, g_bright, var_pix, kernel_cov, full_cov, load."""
import json
import numpy as np

SCHEMA = 'roman_wfi_errmodel/6'
MAD = 0.45494
K_INTERP = 'piecewise_linear_at_3_knots, clamped, >= 0.05'
G_FORM = 'quad'


def cls_of(is_gaia, col):
    return np.char.add(np.where(np.asarray(is_gaia, bool), 'gaia_', 'self_'), np.where(np.isfinite(np.asarray(col, float)), 'col', 'nocol'))


def k_of_m(mag, knots, kv):
    return np.maximum(np.interp(np.asarray(mag, float), np.asarray(knots, float), np.asarray(kv, float)), 0.05)


def g_bright(mi, m_b, form=G_FORM):
    d = np.clip(np.asarray(m_b, float) - np.asarray(mi, float), 0, None)
    return d if form == 'lin' else d * d


def load(path):
    e = json.load(open(path))
    if e.get('schema') != SCHEMA or e.get('k_interp') != K_INTERP:
        raise SystemExit(f'{path}: schema/k_interp {e.get("schema")!r}/{e.get("k_interp")!r}, expected {SCHEMA}/{K_INTERP!r}')
    return e


def mb_of(em, filt):
    b = em['bright']['m_b']
    return float(b[filt]) if isinstance(b, dict) else float(b)


def var_pix(em, det, filt, rcls, mag, m_read1, sx, sy, white=False):
    """(n, 2) per-axis TOTAL variance [px^2] (white=True: minus the kernel zero-lag K(0), i.e. the independent part).  Unknown cell = hard error."""
    mag, mi = np.asarray(mag, float), np.asarray(m_read1, float); cells = em['cells']
    keys = np.array([f'WFI{int(d):02d}|{f}|{c}' for d, f, c in zip(det, filt, rcls)], dtype=object)
    out = np.full((len(keys), 2), np.nan)
    for k in np.unique(keys):
        if k not in cells: raise SystemExit(f'error model {em.get("version")}: no cell {k} (no fallback)')
        m = keys == k; f = k.split('|')[1]; mb = mb_of(em, f)
        for a, (ax, s) in enumerate((('x', sx), ('y', sy))):
            c = cells[k][ax]
            v = k_of_m(mag[m], c['knots'], c['k']) ** 2 * np.asarray(s, float)[m] ** 2 + c['floor_px'] ** 2 + c['b_px'] ** 2 * g_bright(mi[m], mb, em['bright']['g'])
            if white: v = v - kernel_k0(em, int(k[3:5]), f, ax)
            out[m, a] = v
    return out


def kernel_par(em, det, filt, ax):
    K = em['kernel']['filters'][filt][ax]
    s1 = K['s1_px'] * np.exp(0.5 * K['eta1'].get(f'WFI{det:02d}', 0.0))
    s2 = (K['s2_px'] * np.exp(0.5 * K['eta2'].get(f'WFI{det:02d}', 0.0))) if K.get('s2_px') else 0.0
    return s1, K['l1_px'], s2, K.get('l2_px') or 1.0


def kernel_k0(em, det, filt, ax):
    s1, _, s2, _ = kernel_par(em, det, filt, ax)
    return s1 * s1 + s2 * s2


def kernel_form(em):
    return em['kernel'].get('kform', 'abs')


def full_cov(em, det, filt, ax, x, y, V):
    """(n, n) TOTAL covariance [px^2] of n detections of ONE exposure x SCA, axis ax, with total per-row variances V (diag = V, no double count).
    kform 'abs'     : off-diagonal = s1^2 exp(-(d/l1)^2) + s2^2 exp(-(d/l2)^2)      (K(0) assumed inside V)
    kform 'corrcoef': off-diagonal = sqrt(V_i V_j) [c1 exp(-(d/l1)^2) + c2 exp(-(d/l2)^2)]  (f(m) = sqrt(V(m)); white part (1 - c1 - c2) V)"""
    V = np.asarray(V, float); d = np.hypot(np.subtract.outer(x, x), np.subtract.outer(y, y))
    if kernel_form(em) == 'corrcoef':
        c1, l1, c2, l2 = kernel_par(em, det, filt, ax)                 # s -> sqrt(c): kernel_par returns sqrt(c_d)
        C = (c1 * c1 * np.exp(-(d / l1) ** 2) + (c2 * c2 * np.exp(-(d / l2) ** 2) if c2 > 0 else 0.0)) * np.sqrt(np.outer(V, V))
    else:
        C = kernel_cov(em, det, filt, ax, x, y)
    np.fill_diagonal(C, V)
    return C


def kernel_cov(em, det, filt, ax, x, y):
    """(n, n) within-image kernel covariance [px^2] of n detections of ONE exposure x SCA (diagonal = K(0))."""
    s1, l1, s2, l2 = kernel_par(em, det, filt, ax)
    d = np.hypot(np.subtract.outer(x, x), np.subtract.outer(y, y))
    return s1 * s1 * np.exp(-(d / l1) ** 2) + (s2 * s2 * np.exp(-(d / l2) ** 2) if s2 > 0 else 0.0)
