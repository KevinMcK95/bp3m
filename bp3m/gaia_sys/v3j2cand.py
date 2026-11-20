"""v3j2cand.py — standalone, strict reference implementation of a pop_fit Gaia systematics MODEL PACKAGE (schema 1; model v3j2cand = J2_CAND, DR3).
pop_fit side (gaia-sys), 2026-11-19.  STAGING: nothing is frozen until the user freezes.
Dependencies: numpy and the Python standard library only (json, hashlib, csv, os).  No pop_fit or bp3m imports.

CONTRACT (handoff §15.0)
  - load(package_dir) reads manifest.json and verifies the sha256 of every file it lists.
  - It REFUSES (hard error) an unknown schema_version, model term, JSON key, frame id, zero-point id or quasar rule.  It never ignores a key.
  - It then runs self_test() on the package's test table, against the manifest tolerances.
  - Every constant comes from the package files: the parallax zero point, the CG&B21 + J2 frame, the term constants, G_ref / G_bright and the
    n10 definition.  Nothing DR-specific is hard-coded here: the only literals are the B-spline order (cubic) and the JSON key / id
    vocabulary this code implements.
  - Inputs: a missing required column, or a NaN / non-finite value where the model needs one, is a hard error.  Nothing is ever filled.

WHAT evaluate() RETURNS, per source (vectorised):
  dpmra, dpmdec   mas/yr to SUBTRACT from pmra, pmdec: the frame correction (frame id from the manifest; 0 for quasars);
  zp              mas to SUBTRACT from parallax, after L21 + qso_sys (stars; 0 for quasars);
  cov             (N, 3, 3) noise covariance, pop order (pmra, pmdec, parallax), in (mas/yr)^2 / mas^2:
                  N = D S D + diag(floor^2 + sigma_crowd^2) + a a^T o B_short d^2.
                  D = diag(k_pm, k_pm, k_plx) from the J2_CAND k-law.  The PM crowding amplitude is multiplied by the crowding-G spline.
  kernel_params(model): the correlated-kernel parameters exactly as the JSON defines them.  amplitude(): the per-source field amplitudes.

NOT COVERED (unchanged from real4c; BP3M's existing code):
  - L21, qso_sys, the 6p pseudocolour conditioning (upstream; the input covariance must be the conditioned one);
  - the mid / large field GP: conditioning on quasars, kriging, field modes.  The kernel is in kernel_params(); quasar conditioning noise =
    evaluate() on the quasar rows;
  - quality / domain cuts, heavy tails, membership.

INPUT COLUMNS: see manifest.json "inputs" (names, units, definitions, which rows need them) and "gaia_inputs" (WHAT TO DOWNLOAD: archive
tables, ADQL column names, the input-name mapping, derived inputs (n10, is_qso) with ADQL templates, an example query).
required_gaia_columns(model) and adql_template(model, kind) read that spec; check_download_spec() runs at load.
assert_compatible(model, {term: model_id}) refuses consumer-side terms listed in incompatible_consumer_terms or calibrated on another model.  Quasar rule (manifest quality_terms = stars_only):
quasars keep their real features in the tables, but the quality terms are evaluated with RUWE := 1, ipd_frac_multi_peak := 0 and n10 := 0.
So those three columns are required (finite) for stars only.

Run directly: python -I v3j2cand.py [package_dir]  ->  strict load + self-test; exit 1 on failure.
"""
import csv
import hashlib
import json
import os
import numpy as np

SCHEMA_VERSIONS = {'1'}
MODEL_IDS = {'v3j2cand'}
TERMS = {'k_law.real4c6', 'floor', 'crowd.pm', 'crowd.plx', 'kernel.short', 'kernel.mid', 'kernel.large', 'zp.nodes',
         'cand_pm.x_mp', 'cand_pm.x_gr', 'cand_pm.c5G', 'cand_pm.cgG', 'cand_plx.x_mp', 'frame.cgb21j2'}
FRAME_IDS = {'cgb21j2'}
ZP_IDS = {'zp_nodes_after_L21_qso_sys'}
QUALITY_RULES = {'stars_only'}
JSON_KEYS = {'B_large', 'B_mid', 'B_short', 'G_bright', 'G_ref', 'a6', 'beta_plx', 'beta_pm', 'bright_frame', 'cand_plx', 'cand_pm', 'crowd_plx',
             'crowd_pm', 'dens', 'floor_plx', 'floor_pm', 'gamma_short', 'k_plx', 'k_pm', 'kernel_forms', 'kernel_parametrisation', 'n10_definition',
             'n10_radius_arcsec', 'n10_sources', 'noise_terms', 'order', 'provenance', 'ruwe_term', 'theta_large_deg', 'theta_mid_deg',
             'theta_short_deg', 'zp', 'zp_nodes'}
CAND_PM_KEYS = {'c5G', 'cgG', 'gr_mean', 'mp_mean', 'mp_nan', 'name', 'source', 'x_gr', 'x_mp'}
CAND_PLX_KEYS = {'mp_mean', 'mp_nan', 'name', 'note', 'x_mp', 'x_mp_sd_folds'}
SPLINE_KEYS = {'coef', 'knots', 'mean'}
KERNEL_FORM_KEYS = {'short', 'mid', 'large', 'amplitude', 'k', 'crowd', 'zp'}   # descriptive strings of the forms implemented below
FRAME_KEYS = {'frame_id', 'supersedes_frame_id', 'definition', 'cgb21', 'j2', 'units', 'notes_superseding_json_strings'}
MANIFEST_KEYS = {'schema_version', 'model_id', 'data_release', 'created', 'status', 'terms', 'files', 'params_file', 'frame_file', 'test_table',
                 'frame', 'parallax_zp', 'quality_terms', 'quasar_rule', 'n10', 'inputs', 'outputs', 'tolerances', 'training_information',
                 'domain', 'dr3_dr4', 'open_items', 'not_covered', 'gaia_inputs', 'incompatible_consumer_terms', 'version', 'license', 'citation'}
# the input names evaluate() consumes (code vocabulary); the manifest's gaia_inputs must say how to obtain EACH of them (checked at load)
MODEL_INPUTS = {'ra', 'dec', 'phot_g_mean_mag', 'astrometric_params_solved', 'ruwe', 'ipd_frac_multi_peak', 'n10', 'is_qso',
                'pmra_error', 'pmdec_error', 'parallax_error', 'pmra_pmdec_corr', 'parallax_pmra_corr', 'parallax_pmdec_corr'}
GAIA_INPUT_KEYS = {'data_release', 'tables', 'model_inputs', 'model_columns', 'upstream_columns', 'derived', 'templates', 'example_query', 'notes'}
# fixed vocabulary of the JSON's descriptive strings this code implements (a different value = a different model: refuse)
JSON_STRINGS = {'dens': 'log(1 + n10/10)', 'order': 'plx, pmra, pmdec', 'n10_sources': 'all', 'ruwe_term': 'stars'}
PERM = [1, 2, 0]                                  # pop component j = JSON component PERM[j]


class ModelError(Exception):
    pass


def _refuse(cond, msg):
    if cond:
        raise ModelError(msg)


def _sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def _unknown(have, known, where):
    extra = set(have) - set(known)
    _refuse(bool(extra), f'{where}: unknown key(s) {sorted(extra)} - refusing (a key this code does not implement is never ignored)')


def load(package_dir, self_test=True):
    """Strict package load: manifest, sha256 of every listed file, vocabulary checks, then the self-test.  Returns the model dict."""
    P = os.path.abspath(package_dir)
    M = json.load(open(os.path.join(P, 'manifest.json')))
    _unknown(M, MANIFEST_KEYS, 'manifest.json')
    _refuse(str(M.get('schema_version')) not in SCHEMA_VERSIONS, f"unknown schema_version {M.get('schema_version')!r}")
    _refuse(M.get('model_id') not in MODEL_IDS, f"unknown model_id {M.get('model_id')!r}")
    _refuse(set(M['terms']) != TERMS, f"model terms differ from the implemented set: unknown {sorted(set(M['terms']) - TERMS)}, "
                                      f"missing {sorted(TERMS - set(M['terms']))}")
    _refuse(M['frame']['id'] not in FRAME_IDS, f"unknown frame id {M['frame']['id']!r}")
    _refuse(M['parallax_zp']['id'] not in ZP_IDS, f"unknown parallax zero-point id {M['parallax_zp']['id']!r}")
    _refuse(M['quality_terms'] not in QUALITY_RULES, f"unknown quality-term rule {M['quality_terms']!r}")
    for f, h in M['files'].items():
        fp = os.path.join(P, f)
        _refuse(not os.path.isfile(fp), f'package file missing: {f}')
        _refuse(_sha(fp) != h, f'sha256 mismatch: {f}')
    for f in (M['params_file'], M['frame_file'], M['test_table']):
        _refuse(f not in M['files'], f'{f} is not covered by the manifest checksums')
    c = json.load(open(os.path.join(P, M['params_file'])))
    _unknown(c, JSON_KEYS, M['params_file'])
    _unknown(c['cand_pm'], CAND_PM_KEYS, 'cand_pm'); _unknown(c['cand_plx'], CAND_PLX_KEYS, 'cand_plx')
    _unknown(c['cand_pm']['c5G'], SPLINE_KEYS, 'cand_pm.c5G'); _unknown(c['cand_pm']['cgG'], SPLINE_KEYS, 'cand_pm.cgG')
    _unknown(c['kernel_forms'], KERNEL_FORM_KEYS, 'kernel_forms')
    for k, v in JSON_STRINGS.items():
        _refuse(c[k] != v, f'{k} = {c[k]!r}: this code implements {v!r} only')
    _refuse(len(c['k_pm']) != 6 or len(c['k_plx']) != 6, 'k-law must have 6 coefficients (real4c base)')
    _refuse(float(c['n10_radius_arcsec']) != float(M['n10']['radius_arcsec']), 'n10 radius differs between the manifest and the parameters')
    fr = json.load(open(os.path.join(P, M['frame_file'])))
    _unknown(fr, FRAME_KEYS, M['frame_file'])
    _refuse(fr['frame_id'] != M['frame']['id'], 'frame file id differs from the manifest frame id')
    check_download_spec(M)
    for k in ('B_short', 'B_mid', 'B_large'):
        c[k + '_pop'] = np.asarray(c[k], float)[np.ix_(PERM, PERM)]
    m = dict(params=c, frame=fr, manifest=M, dir=P)
    if self_test:
        ok, err = _self_test(m)
        _refuse(not ok, f'self-test FAILED against {M["test_table"]}: {err}')
        m['self_test'] = err
    return m


# ---------------- download spec (all from the manifest) ----------------
def check_download_spec(M):
    """Every input evaluate() consumes must have a download / derivation recipe in manifest gaia_inputs; refuse otherwise."""
    gi = M.get('gaia_inputs')
    _refuse(gi is None, 'manifest has no gaia_inputs (download spec)')
    _unknown(gi, GAIA_INPUT_KEYS, 'gaia_inputs')
    _refuse(gi['data_release'] != M['data_release'], 'gaia_inputs data_release differs from the manifest data_release')
    mi = gi['model_inputs']
    _refuse(set(mi) != MODEL_INPUTS, f"gaia_inputs.model_inputs must cover exactly the model inputs: unknown {sorted(set(mi) - MODEL_INPUTS)}, "
                                     f"missing {sorted(MODEL_INPUTS - set(mi))}")
    for name, spec in mi.items():
        if spec['source'] == 'column':
            _refuse(spec['adql_column'] not in gi['model_columns'], f'{name}: column {spec["adql_column"]!r} not in gaia_inputs.model_columns')
            _refuse(spec['table'] not in gi['tables'], f'{name}: table {spec["table"]!r} not in gaia_inputs.tables')
        elif spec['source'] == 'derived':
            _refuse(spec['recipe'] not in gi['derived'], f'{name}: derived recipe {spec["recipe"]!r} missing')
            _refuse(gi['derived'][spec['recipe']]['template'] not in gi['templates'], f'{name}: ADQL template missing')
        else:
            _refuse(True, f'{name}: unknown input source {spec["source"]!r}')
    return True


def required_gaia_columns(m, upstream=False):
    """ADQL column names to download from the main table (manifest order); upstream=True adds the columns the surrounding pipeline needs."""
    gi = m['manifest']['gaia_inputs']
    cols = list(gi['model_columns'])
    if upstream:
        cols += [c for c in gi['upstream_columns']['columns'] if c not in cols]
    return cols


def adql_template(m, kind, **kw):
    """ADQL text of template `kind` (manifest gaia_inputs.templates), formatted with the manifest values (+ kw).  Kinds: see the manifest."""
    gi = m['manifest']['gaia_inputs']
    _refuse(kind not in gi['templates'], f'unknown ADQL template {kind!r}; known {sorted(gi["templates"])}')
    t = gi['templates'][kind]
    vals = dict(columns=', '.join('g.' + c for c in required_gaia_columns(m, kw.pop('upstream', False))),
                table=gi['tables']['main'], qso_table=gi['tables']['quasar'], radius_deg=repr(float(m['manifest']['n10']['radius_arcsec']) / 3600.0))
    vals.update(kw)
    return t.format(**vals)


def assert_compatible(m, consumer_terms):
    """consumer_terms: mapping {term_name: model_id it was calibrated on}.  Refuse terms the manifest lists as incompatible, and any term tied to another model_id."""
    bad = {t: mid for t, mid in consumer_terms.items()
           if t in m['manifest']['incompatible_consumer_terms'] or mid != m['manifest']['model_id']}
    _refuse(bool(bad), f'consumer terms incompatible with {m["manifest"]["model_id"]}: {bad} (double counting / other model_id; see manifest incompatible_consumer_terms)')
    return True


# ---------------- inputs ----------------
def _arr(data, k, n=None):
    _refuse(k not in data, f'missing required input column {k!r}')
    a = np.asarray(data[k])
    _refuse(n is not None and len(a) != n, f'input column {k!r} has length {len(a)} (expected {n})')
    return a


def _finite(a, name, mask=None):
    bad = ~np.isfinite(np.asarray(a, float))
    if mask is not None:
        bad &= mask
    _refuse(bool(bad.any()), f'input {name!r}: {int(bad.sum())} non-finite value(s) where the model needs one (never filled)')
    return np.asarray(a, float)


def _inputs(m, data):
    n = len(_arr(data, 'ra'))
    q = _arr(data, 'is_qso', n)
    _refuse(q.dtype != bool, "'is_qso' must be boolean")
    st = ~q
    ra, dec = _finite(_arr(data, 'ra', n), 'ra'), _finite(_arr(data, 'dec', n), 'dec')
    G = _finite(_arr(data, 'phot_g_mean_mag', n), 'phot_g_mean_mag')
    sol = _arr(data, 'astrometric_params_solved', n).astype(int)
    _refuse(bool(np.any((sol != 31) & (sol != 95))), 'astrometric_params_solved must be 31 (5p) or 95 (6p)')
    ruwe = np.where(q, 1.0, _finite(_arr(data, 'ruwe', n), 'ruwe', st))                   # quasar rule (manifest quality_terms)
    mp = np.where(q, 0.0, _finite(_arr(data, 'ipd_frac_multi_peak', n), 'ipd_frac_multi_peak', st))
    n10 = np.where(q, 0.0, _finite(_arr(data, 'n10', n), 'n10', st))
    if 'cov_pop' in data:
        S = np.asarray(data['cov_pop'], float)
        _refuse(S.shape != (n, 3, 3), "'cov_pop' must have shape (N, 3, 3)")
        _finite(S.reshape(n, 9), 'cov_pop')
    else:
        e = [_finite(_arr(data, k, n), k) for k in ('pmra_error', 'pmdec_error', 'parallax_error')]
        r = [_finite(_arr(data, k, n), k) for k in ('pmra_pmdec_corr', 'parallax_pmra_corr', 'parallax_pmdec_corr')]
        S = np.zeros((n, 3, 3)); S[:, [0, 1, 2], [0, 1, 2]] = np.column_stack(e) ** 2
        for (i, j), rr in zip(((0, 1), (0, 2), (1, 2)), r):
            S[:, i, j] = S[:, j, i] = rr * e[i] * e[j]
    return dict(ra=ra, dec=dec, G=G, sol=sol, ruwe=ruwe, mp=mp, n10=n10, q=q, S=S)


# ---------------- model pieces ----------------
def _bspline_basis(x, knots):
    """Cubic B-spline design matrix (numpy Cox-de Boor) on the clamped knot vector [k0]*3 + knots + [kend]*3; x clipped to [k0, kend - 1e-9]."""
    kn = np.asarray(knots, float); t = np.r_[[kn[0]] * 3, kn, [kn[-1]] * 3]
    x = np.clip(np.asarray(x, float), kn[0], kn[-1] - 1e-9)
    B = ((t[None, :-1] <= x[:, None]) & (x[:, None] < t[None, 1:])).astype(float)       # degree 0, len(t) - 1 columns
    for p in range(1, 4):
        nb = len(t) - 1 - p; Bn = np.zeros((len(x), nb))
        for i in range(nb):
            d1 = t[i + p] - t[i]; d2 = t[i + p + 1] - t[i + 1]
            if d1 > 0:
                Bn[:, i] += (x - t[i]) / d1 * B[:, i]
            if d2 > 0:
                Bn[:, i] += (t[i + p + 1] - x) / d2 * B[:, i + 1]
        B = Bn
    return B


def _spin_to_pm(ra, dec, w):
    a = np.radians(ra); d = np.radians(dec)
    dra = -np.sin(d) * np.cos(a) * w[:, 0] - np.sin(d) * np.sin(a) * w[:, 1] + np.cos(d) * w[:, 2]
    dde = np.sin(a) * w[:, 0] - np.cos(a) * w[:, 1]
    return dra / 1e3, dde / 1e3


def frame_delta(m, ra, dec, G, q):
    """(dpmra, dpmdec) mas/yr to SUBTRACT; CG&B21 + J2 spins from the frame file; 0 for quasars."""
    fr = m['frame']; g = np.asarray(G, float); w = np.zeros((len(g), 3))
    for gmin, gmax, wx, wy, wz in fr['cgb21']['rows']:
        s = (g >= gmin) & (g < gmax); w[s] = (wx, wy, wz)
    da, dd = _spin_to_pm(ra, dec, w)
    j = fr['j2']; e0, e1 = float(j['g_extra_max']), float(j['g_ramp_max'])
    wj = (g < e0)[:, None] * np.asarray(j['omega_extra'], float)[None] + \
        (((g >= e0) & (g < e1)) * np.clip((e1 - g) / (e1 - e0), 0, 1))[:, None] * np.asarray(j['omega_ramp'], float)[None]
    ja, jd = _spin_to_pm(ra, dec, wj)
    return np.where(q, 0.0, da + ja), np.where(q, 0.0, dd + jd)


def amplitude(m, G, sol):
    """(N, 3) field amplitudes a_c = exp(beta_c (G - G_ref)) x a6 [6p], pop order."""
    c = m['params']; g = np.asarray(G, float) - c['G_ref']
    a = np.stack([np.exp(c['beta_pm'] * g), np.exp(c['beta_pm'] * g), np.exp(c['beta_plx'] * g)], 1)
    return a * np.where(np.asarray(sol) == 95, c['a6'], 1.0)[:, None]


def _dens(n10):
    return np.log1p(np.asarray(n10, float) / 10.0)                    # JSON 'dens' = log(1 + n10/10) (checked at load)


def noise_cov(m, x):
    c = m['params']; G, sol, r, mp, S = x['G'], x['sol'], x['ruwe'], x['mp'], x['S']
    g = G - c['G_ref']; six = (sol == 95).astype(float); five = 1.0 - six; dens = _dens(x['n10'])
    lk = lambda v: v[0] + v[1] * g + v[2] * dens + v[3] * six + v[4] * (r - 1.0) + v[5] * np.minimum(G - c['G_bright'], 0.0)
    kpm, kplx = np.exp(lk(c['k_pm'])), np.exp(lk(c['k_plx']))
    cp = c['cand_pm']; xl = np.log1p(mp)
    dlk = np.zeros(len(G)); dcr = np.zeros(len(G))
    dlk += cp['x_mp'] * (xl - cp['mp_mean'])
    dlk += cp['x_gr'] * (g * (r - 1.0) - cp['gr_mean'])
    B = _bspline_basis(G, cp['c5G']['knots']) * five[:, None]; dlk += (B - np.asarray(cp['c5G']['mean'])) @ np.asarray(cp['c5G']['coef'])
    B = _bspline_basis(G, cp['cgG']['knots']); dcr += (B - np.asarray(cp['cgG']['mean'])) @ np.asarray(cp['cgG']['coef'])
    kpm = kpm * np.exp(dlk)
    cx = c['cand_plx']; kplx = kplx * np.exp(cx['x_mp'] * (xl - cx['mp_mean']))
    D = np.stack([kpm, kpm, kplx], 1)
    out = S * D[:, :, None] * D[:, None, :]
    cr = lambda v: np.exp(v[0] + v[1] * g) * dens
    var = np.stack([c['floor_pm']**2 + (cr(c['crowd_pm']) * np.exp(dcr))**2, c['floor_pm']**2 + (cr(c['crowd_pm']) * np.exp(dcr))**2,
                    c['floor_plx']**2 + cr(c['crowd_plx'])**2], 1)
    out = out + np.einsum('ni,ij->nij', var, np.eye(3))
    a = amplitude(m, G, sol); d2 = np.exp(2 * c['gamma_short'] * dens)
    return out + np.einsum('ni,nj->nij', a, a) * c['B_short_pop'][None] * d2[:, None, None]


def zp_star(m, G, q):
    c = m['params']
    return np.where(q, 0.0, np.interp(G, c['zp_nodes'], c['zp']))


def evaluate(m, data):
    """data: mapping of input columns (manifest 'inputs'; either cov_pop or the six DR3 error / correlation columns).  Returns a dict of outputs."""
    x = _inputs(m, data)
    dra, dde = frame_delta(m, x['ra'], x['dec'], x['G'], x['q'])
    return dict(dpmra=dra, dpmdec=dde, zp=zp_star(m, x['G'], x['q']), cov=noise_cov(m, x))


def kernel_params(m):
    c = m['params']
    out = {k: c[k] for k in ('B_short', 'B_mid', 'B_large', 'theta_short_deg', 'theta_mid_deg', 'theta_large_deg', 'gamma_short', 'beta_plx',
                             'beta_pm', 'a6', 'G_ref', 'kernel_forms', 'kernel_parametrisation', 'order')}
    out.update({k + '_pop': c[k + '_pop'] for k in ('B_short', 'B_mid', 'B_large')}); out['pop_order'] = 'pmra, pmdec, plx'
    return out


# ---------------- self-test ----------------
UNIQ = [(0, 0, 'pmra_pmra'), (1, 1, 'pmdec_pmdec'), (2, 2, 'plx_plx'), (0, 1, 'pmra_pmdec'), (0, 2, 'pmra_plx'), (1, 2, 'pmdec_plx')]


def _self_test(m):
    M = m['manifest']; tol = M['tolerances']
    with open(os.path.join(m['dir'], M['test_table'])) as f:
        rows = list(csv.DictReader(f))
    col = lambda k: np.array([float(r[k]) if r[k] != '' else np.nan for r in rows])
    n = len(rows); S = np.zeros((n, 3, 3))
    for i, j, nm in UNIQ:
        S[:, i, j] = S[:, j, i] = col(f'S_{nm}')
    data = {'ra': col('ra'), 'dec': col('dec'), 'phot_g_mean_mag': col('G'), 'astrometric_params_solved': col('sol').astype(int),
            'ruwe': col('ruwe'), 'ipd_frac_multi_peak': col('ipd_frac_multi_peak'), 'n10': col('n10'),
            'is_qso': np.array([r['is_qso'] in ('True', 'true', '1') for r in rows]), 'cov_pop': S}
    o = evaluate(m, data)
    err = {f'cov_{nm}_rel': float(np.max(np.abs(o['cov'][:, i, j] - col(f'N_j2_{nm}')) / np.maximum(np.abs(col(f'N_j2_{nm}')), 1e-300)))
           for i, j, nm in UNIQ}
    err.update(dpmra_abs=float(np.max(np.abs(o['dpmra'] - col('dpmra_j2')))), dpmdec_abs=float(np.max(np.abs(o['dpmdec'] - col('dpmdec_j2')))),
               zp_abs=float(np.max(np.abs(o['zp'] - col('zp_star')))))
    ok = all(v <= tol['cov_rel'] for k, v in err.items() if k.startswith('cov_')) and \
        all(err[k] <= tol['offset_abs'] for k in ('dpmra_abs', 'dpmdec_abs', 'zp_abs'))
    return ok, err


def self_test(m):
    """Re-run the package test table against the manifest tolerances; raises ModelError on failure, returns the error summary."""
    ok, err = _self_test(m)
    _refuse(not ok, f'self-test FAILED: {err}')
    return err


if __name__ == '__main__':
    import sys
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    try:
        mod = load(d)
    except ModelError as ex:
        print('LOAD REFUSED:', ex); sys.exit(1)
    for k, v in mod['self_test'].items():
        print(f'{k:22s} {v:.3e}')
    print(f"PASS: {mod['manifest']['model_id']} ({mod['manifest']['data_release']}), {len(mod['manifest']['files'])} files verified")
