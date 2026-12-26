"""jerr_v5 (12-13, option A' approved by the user): Roman error model 'pw3b + set + latent', schema 'roman_wfi_errmodel/7'.
Per row (detector px, cov_xy = 0), per SCA x filter x DATA SET (field: L, M, P, Qv) x row class (gaia_col / gaia_nocol / self_col / self_nocol) x axis:
    V_axis = k_axis(m)^2 C_axis + f_axis^2 + b_axis^2 g(m_read1; m_b)          (forms as jerr_v4; fitted on latent-cleaned residuals, j36b)
plus a per-exposure 2-D latent shift in detector px, common to all SCAs of the exposure (marginalised in the solve, jsolve_v5 'lat'):
    d_i = h_f(m_i) eta_e,  eta_e ~ N(0, sigma_{set,f}^2 I),  h_f = model['latent']['loading'][f] (form 'T': tabulated in AB mag, linear,
    clamped; form 'S': tanh in -2.5 log10 S/N + bright hinge), normalised as (raw - norm_mu) / norm_sd.
V is the variance GIVEN the latent (no double counting: the latent is not in V).  No within-image kernel unless model['kernel'] is set.
Functions: cls_of, k_of_m, g_bright, var_pix, h_lat, lat_sigma, load."""
import json
import numpy as np

SCHEMA = 'roman_wfi_errmodel/7'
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


def cell_key(det, filt, set_, rcls):
    return f'WFI{int(det):02d}|{filt}|{set_}|{rcls}'


def var_pix(em, det, filt, set_, rcls, mag, m_read1, sx, sy):
    """(n, 2) per-axis variance [px^2] given the latent.  Unknown cell = hard error (no fallback)."""
    mag, mi = np.asarray(mag, float), np.asarray(m_read1, float); cells = em['cells']
    keys = np.array([cell_key(d, f, s, c) for d, f, s, c in zip(det, filt, set_, rcls)], dtype=object)
    out = np.full((len(keys), 2), np.nan)
    for k in np.unique(keys):
        if k not in cells: raise SystemExit(f'error model {em.get("version")}: no cell {k} (no fallback)')
        m = keys == k; f = k.split('|')[1]; mb = float(em['bright']['m_b'][f])
        for a, (ax, s) in enumerate((('x', sx), ('y', sy))):
            c = cells[k][ax]
            out[m, a] = k_of_m(mag[m], c['knots'], c['k']) ** 2 * np.asarray(s, float)[m] ** 2 + c['floor_px'] ** 2 + c['b_px'] ** 2 * g_bright(mi[m], mb, em['bright']['g'])
    return out


def h_lat(em, filt, mag, snr=None):
    """per-row latent loading h (dimensionless, normalised)."""
    L = em['latent']; filt = np.asarray(filt); mag = np.asarray(mag, float); out = np.full(len(mag), np.nan)
    for f in np.unique(filt):
        if f not in L['loading']: raise SystemExit(f'latent: no loading for {f} (no fallback)')
        p = L['loading'][f]; m = filt == f
        if L['form'] == 'T':
            raw = np.interp(mag[m], p['nodes'], p['vals'])
        else:
            if snr is None: raise SystemExit('latent form S needs snr')
            l = -2.5 * np.log10(np.asarray(snr, float)[m]); raw = np.tanh((l - p['l0']) / p['w']) + p['c'] * np.clip(p['mb'] - mag[m], 0, None)
        out[m] = (raw - p['norm_mu']) / p['norm_sd']
    return out


def lat_sigma(em, set_, filt):
    """prior sigma [px] of the latent for a (set, filter); missing = hard error."""
    try:
        return float(em['latent']['sigma'][set_][filt]['sigma_px'])
    except KeyError:
        raise SystemExit(f'latent: no sigma for set {set_} filter {filt} (no fallback)')
