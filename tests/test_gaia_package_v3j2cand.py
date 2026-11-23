"""Gaia model package v3j2cand 1.1.0 (J2_CAND, schema 2, FROZEN 11-20; 1.0.0 refused) through BP3M's integration path (handoff 15, contract 0.B / 0.C).

  C2  the package test table through bp3m.gaia_package (BP3M column names -> V.evaluate) within the manifest tolerances;
  C1  negative packages (one extra JSON key, an extra cand_pm key, an unknown manifest term, an unknown frame id, an unknown schema,
      a tampered file without a sha update, an unpinned manifest) are REFUSED, built as temporary copies (never the frozen package);
  C4  hst_1111_real4c_kpm and every real4c-calibrated position table are refused; --gaia_kpos none is test-only;
      inputs: missing column / NaN star multi-peak are hard errors; quasars evaluate with NaN quality features (quasar rule);
      the corrected-table builder evaluates offsets / covariance ONLY through the package (synthetic field, no network), the
      real4c-era code paths assert for the package kernel, and the old models are unchanged by the package build.
Package: $BP3M_GAIA_PACKAGE_TEST (default the frozen pop_fit_review/freeze_v3j2cand).  Work dir for the negative copies:
$BP3M_TEST_WORKDIR (default ~/data_bootes/bp3m/gaia_j2cand_1120/negtests).  Runs under pytest, or directly:
    PYTHONPATH=<worktree> python tests/test_gaia_package_v3j2cand.py
"""
import json, os, shutil, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PKG = Path(os.environ.get('BP3M_GAIA_PACKAGE_TEST', str(Path.home() / 'data_bootes/bp3m/pop_fit_review/freeze_v3j2cand_1.1')))
PKG_100 = Path.home() / 'data_bootes/bp3m/pop_fit_review/freeze_v3j2cand'          # 1.0.0: superseded, must be REFUSED
WORK = Path(os.environ.get('BP3M_TEST_WORKDIR', str(Path.home() / 'data_bootes/bp3m/gaia_j2cand_1120/negtests')))
MANIFEST_SHA = '693f059a325f93a29149ee86fea17e44a6849d6144d2d385e26ca9c678679b13'
KPOS_SHA = 'f5edb8fa594b640f432248b145b12eb5674bd4b38498329e98d3a98231a9dd57'      # 11-23 installed table (hst_1123_v3j2cand_1.1_geom_cons)
KPOS_OLD_SHA = '41d0e6b59945962608b8981b596abf0614be04d8ad26fa98b1213c368d3815f2'   # hst_1123_v3j2cand_1.1_geom: superseded
KPOS_VERSION = 'hst_1123_v3j2cand_1.1_geom_cons'
INSTALLED_KEY = f'{KPOS_VERSION}:kpos_hst_v3j2cand_1.1_cons.json:{KPOS_SHA}'
UNIQ = [(0, 0, 'pmra_pmra'), (1, 1, 'pmdec_pmdec'), (2, 2, 'plx_plx'), (0, 1, 'pmra_pmdec'), (0, 2, 'pmra_plx'), (1, 2, 'pmdec_plx')]

from bp3m import gaia_package as GP          # noqa: E402
from bp3m import gaia_corrected as GC        # noqa: E402


def _raises(fn, exc=(SystemExit,), contains=None):
    try:
        fn()
    except exc as ex:                        # noqa: PERF203
        if contains is not None:
            assert contains in str(ex), f'refused, but not for the expected reason: {ex}'
        return str(ex)
    raise AssertionError('not refused')


def _pkg():
    return GP.Package(PKG)


# -- C2: the test table through BP3M's wrapper -------------------------------------------------------------------------------
def test_strict_load_pins_and_self_test():
    p = _pkg()
    assert p.manifest_sha256 == MANIFEST_SHA == GP.PINNED['v3j2cand']['manifest_sha256'] and p.version == '1.1.0'
    assert p.module_sha256 == p.manifest['files']['v3j2cand.py']          # vendored unchanged
    assert p.frame_id == 'cgb21j2' and p.V.quality_rule(p.m) == {'multi_peak': 'shared', 'ruwe': 'stars_only', 'n10': 'stars_only'}
    assert p.m['edges'] == {'c5G_off_below_G': 12.75, 'cgG_clamp_max_G': 20.5}
    assert p.manifest['quasar_flag']['source'] == 'gaia_crf3' and p.manifest['quasar_flag']['table'] == 'gaiadr3.agn_cross_id'
    pr = p.provenance()
    assert pr['version'] == '1.1.0' and pr['manifest_sha256'] == MANIFEST_SHA and pr['quasar_flag']['source'] == 'gaia_crf3'
    tol = p.manifest['tolerances']
    assert max(v for k, v in p.self_test.items() if k.startswith('cov')) <= tol['cov_rel']
    assert max(p.self_test[k] for k in ('dpmra_abs', 'dpmdec_abs', 'zp_abs')) <= tol['offset_abs']


def test_table_through_bp3m_wrapper():
    p = _pkg(); tol = p.manifest['tolerances']
    T = pd.read_csv(PKG / p.manifest['test_table'])
    n = len(T); S = np.zeros((n, 3, 3))
    for i, j, nm in UNIQ:
        S[:, i, j] = S[:, j, i] = T[f'S_{nm}'].to_numpy(float)
    df = pd.DataFrame({'ra': T.ra, 'dec': T.dec, 'gmag': T.G, 'astrometric_params_solved': T.sol.astype(int), 'ruwe': T.ruwe,
                       'ipd_frac_multi_peak': T.ipd_frac_multi_peak})      # BP3M column names (gmag)
    q = T.is_qso.astype(str).isin(['True', 'true', '1']).to_numpy()
    o = p.evaluate(df, is_qso=q, n10=T.n10.to_numpy(float), cov_pop=S)
    for i, j, nm in UNIQ:
        want = T[f'N_j2_{nm}'].to_numpy(float)
        rel = np.max(np.abs(o['cov'][:, i, j] - want) / np.maximum(np.abs(want), 1e-300))
        assert rel <= tol['cov_rel'], (nm, rel)
    for k, c in (('dpmra', 'dpmra_j2'), ('dpmdec', 'dpmdec_j2'), ('zp', 'zp_star')):
        assert np.max(np.abs(o[k] - T[c].to_numpy(float))) <= tol['offset_abs'], k
    # the frame is ONE correction (CG&B21 + J2), not CG&B21 alone: G < 14.5 stars differ from the real4c frame column
    bright = (T.G < 14.5).to_numpy() & ~q
    assert np.max(np.abs(o['dpmra'][bright] - T.dpmra_cgb.to_numpy(float)[bright])) > 1e-3
    assert (o['dpmra'][q] == 0).all() and (o['zp'][q] == 0).all()


# -- C1: negative packages ---------------------------------------------------------------------------------------------------
def _variant(name, edit, update_sha=True):
    WORK.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix=f'{name}_', dir=WORK))
    shutil.rmtree(d); shutil.copytree(PKG, d, ignore=shutil.ignore_patterns('__pycache__'))
    for f in d.iterdir():
        f.chmod(0o644)
    touched = edit(d)
    if update_sha and touched:
        mp = d / 'manifest.json'; M = json.loads(mp.read_text())
        for f in touched:
            if f in M['files']:
                M['files'][f] = GP._sha(d / f)
        mp.write_text(json.dumps(M, indent=1))
    return d


def _jedit(fn, path, value):
    def e(d):
        p = d / fn; c = json.loads(p.read_text()); o = c
        for k in path[:-1]:
            o = o[k]
        o[path[-1]] = value
        p.write_text(json.dumps(c, indent=1)); return [fn]
    return e


def _manifest_edit(fn):
    def e(d):
        p = d / 'manifest.json'; M = json.loads(p.read_text()); fn(M); p.write_text(json.dumps(M, indent=1)); return []
    return e


PF = json.loads((PKG / 'manifest.json').read_text())['params_file']


def _jdel(fn, path):
    def e(d):
        p = d / fn; c = json.loads(p.read_text()); o = c
        for k in path[:-1]:
            o = o[k]
        o.pop(path[-1])
        p.write_text(json.dumps(c, indent=1)); return [fn]
    return e


NEG = [('extra_json_key', _jedit(PF, ['x_new_term'], 0.1), True, 'unknown key'),
       ('extra_cand_pm_key', _jedit(PF, ['cand_pm', 'x_ruwe2'], 0.05), True, 'unknown key'),
       ('missing_off_below_G', _jdel(PF, ['cand_pm', 'c5G', 'off_below_G']), True, 'missing required key'),
       ('missing_clamp_max_G', _jdel(PF, ['cand_pm', 'cgG', 'clamp_max_G']), True, 'missing required key'),
       ('bad_edge_value', _jedit(PF, ['cand_pm', 'cgG', 'clamp_max_G'], 'x'), True, 'finite number or null'),
       ('quality_mismatch', _jedit(PF, ['quality_terms', 'multi_peak'], 'stars_only'), True, 'quality_terms differ'),
       ('unknown_quality_rule', _manifest_edit(lambda M: M['quality_terms'].__setitem__('ruwe', 'shared')), False, 'implements'),
       ('quasar_flag_quaia', _manifest_edit(lambda M: M['quasar_flag'].__setitem__('source', 'quaia')), False, 'unknown quasar_flag source'),
       ('quasar_flag_extra_key', _manifest_edit(lambda M: M['quasar_flag'].__setitem__('x', 1)), False, 'unknown key'),
       ('missing_quasar_flag', _manifest_edit(lambda M: M.pop('quasar_flag')), False, 'quasar_flag'),
       ('staging_status_on_release', _manifest_edit(lambda M: M.__setitem__('status', 'STAGING - NOT FROZEN')), False, 'FROZEN status'),
       ('version_mismatch', _manifest_edit(lambda M: M.__setitem__('version', '1.2.0')), False, 'model_version'),
       ('unknown_manifest_term', _manifest_edit(lambda M: M['terms'].append('cand_pm.x_new')), False, 'model terms differ'),
       ('extra_manifest_key', _manifest_edit(lambda M: M.__setitem__('x_extra', 1)), False, 'unknown key'),
       ('unknown_frame_id', _jedit('manifest.json', ['frame', 'id'], 'cgb21'), False, 'unknown frame id'),
       ('unknown_schema', _jedit('manifest.json', ['schema_version'], '3'), False, 'unknown schema_version'),
       ('tampered_params_no_sha', _jedit(PF, ['floor_pm'], 0.02), False, 'sha256 mismatch'),
       ('tampered_frame_no_sha', _jedit('v3j2cand_frame.json', ['j2', 'g_ramp_max'], 15.0), False, 'sha256 mismatch')]


def test_negative_packages_refused():
    """Each copy is refused twice: (a) by BP3M's pin of the manifest sha256 (any edit changes the manifest or a file), and (b) by
    the package's own strict loader through BP3M's path with the pin widened to the copy (the key / term / frame / schema / sha
    guards themselves)."""
    out = {}
    for name, ed, upd, expect in NEG:
        d = _variant(name, ed, upd)
        print('  negative:', name, flush=True)
        try:
            msg_a = _raises(lambda: GP.Package(d), contains='')
            pin = dict(GP.PINNED); GP.PINNED['v3j2cand'] = dict(pin['v3j2cand'], manifest_sha256=GP._sha(d / 'manifest.json'))
            try:
                msg_b = _raises(lambda: GP.Package(d), contains=expect)
            finally:
                GP.PINNED.clear(); GP.PINNED.update(pin)
            out[name] = (msg_a[:100], msg_b[:140])
        finally:
            shutil.rmtree(d, ignore_errors=True)
    return out


def test_vendored_module_must_match_package():
    """A package whose v3j2cand.py differs from the vendored copy (sha256 updated in the manifest) is refused."""
    def e(d):
        p = d / 'v3j2cand.py'; p.write_text(p.read_text() + '\n# edited\n'); return ['v3j2cand.py']
    d = _variant('edited_module', e, True)
    try:
        pin = dict(GP.PINNED); GP.PINNED['v3j2cand'] = dict(pin['v3j2cand'], manifest_sha256=GP._sha(d / 'manifest.json'))
        try:
            return _raises(lambda: GP.Package(d), contains='re-vendor unchanged')
        finally:
            GP.PINNED.clear(); GP.PINNED.update(pin)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_v100_refused():
    """The superseded 1.0.0 package (read-only, the real directory) is refused: by the manifest pin, and -- with the pin widened to its
    manifest -- by the pinned schema / version (the vendored 1.1 module itself still reads schema 1, so the pin is what refuses it)."""
    if not PKG_100.exists():
        return 'skip: no 1.0.0 package'
    a = _raises(lambda: GP.Package(PKG_100), contains='not the pinned')
    pin = dict(GP.PINNED); GP.PINNED['v3j2cand'] = dict(pin['v3j2cand'], manifest_sha256=GP._sha(PKG_100 / 'manifest.json'))
    try:
        b = _raises(lambda: GP.Package(PKG_100), contains='pinned schema 2 / 1.1.0')
    finally:
        GP.PINNED.clear(); GP.PINNED.update(pin)
    return dict(pin=a[:160], schema=b[:160])


def test_no_default_package():
    old = os.environ.pop(GP.ENV_PACKAGE, None)
    try:
        return _raises(lambda: GP.package_dir(None), contains='no default model')
    finally:
        if old is not None:
            os.environ[GP.ENV_PACKAGE] = old


# -- C4: BP3M-side terms -----------------------------------------------------------------------------------------------------
def test_kpm_and_real4c_tables_refused():
    p = _pkg(); out = {}
    repo = Path(GC.__file__).resolve().parent / 'data' / 'gaia_sys'
    out['kpos_hst_real4c.json (hst_1111_real4c_kpm)'] = _raises(lambda: GP.kpos_choice(p, str(repo / 'kpos_hst_real4c.json')),
                                                                contains='hst_1111_real4c_kpm')
    out['direct assert_compatible'] = _raises(lambda: p.check_consumer_terms({'hst_1111_real4c_kpm': 'v3real4c'}), contains='incompatible')
    out['hst_1111_real4c_kpm even if tagged v3j2cand'] = _raises(lambda: p.check_consumer_terms({'hst_1111_real4c_kpm': 'v3j2cand'}))
    g1109 = Path.home() / 'data_bootes/bp3m/science_census/gaia_model_dev/kpos_real4c_1107/kpos_hst_real4c_1109_geom.json'
    if g1109.exists():
        out['kpos_hst_real4c_1109_geom.json'] = _raises(lambda: GP.kpos_choice(p, str(g1109)), contains='v3real4c')
    old = os.environ.pop(GP.ENV_KPOS_NONE_TEST, None)
    try:
        out['kpos none (production)'] = _raises(lambda: GP.kpos_choice(p, 'none'), contains='TESTS ONLY')
        assert GP.kpos_choice(p, None)['key'] == GP.kpos_choice(p, 'installed')['key'] == INSTALLED_KEY   # unset = the installed table
        os.environ[GP.ENV_KPOS_NONE_TEST] = '1'
        assert GP.kpos_choice(p, 'none')['key'] == 'none-TEST-ONLY'
    finally:
        os.environ.pop(GP.ENV_KPOS_NONE_TEST, None)
        if old is not None:
            os.environ[GP.ENV_KPOS_NONE_TEST] = old
    # a refitted table carrying model_id v3j2cand + the manifest sha256 is accepted; one with a real4c pm_block is refused
    WORK.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix='kpos_', dir=WORK))
    try:
        t = json.loads((repo / 'kpos_hst_real4c.json').read_text()); t.pop('pm_block')
        t.update(version='hst_test_v3j2cand_kpos', model_id='v3j2cand', package_manifest_sha256=p.manifest_sha256)
        (d / 'ok.json').write_text(json.dumps(t)); c = GP.kpos_choice(p, str(d / 'ok.json'))
        assert c['choice'] == 'table' and c['terms'] == {'hst_test_v3j2cand_kpos': 'v3j2cand'}
        t2 = dict(t, pm_block={'law': 'log1p', 'version': 'hst_1111_real4c_kpm'}); (d / 'bad.json').write_text(json.dumps(t2))
        out['v3j2cand table + real4c pm_block'] = _raises(lambda: GP.kpos_choice(p, str(d / 'bad.json')), contains='hst_1111_real4c_kpm')
        t3 = dict(t, package_manifest_sha256='0' * 64); (d / 'other.json').write_text(json.dumps(t3))
        out['v3j2cand table, other manifest'] = _raises(lambda: GP.kpos_choice(p, str(d / 'other.json')), contains='fitted with package manifest')
    finally:
        shutil.rmtree(d, ignore_errors=True)
    return out


def test_installed_kpos_table():
    """11-23: the installed HST position table of v3j2cand 1.1.0: sha256-pinned, model_id / manifest / module inside, passes
    assert_compatible, is the default; a modified copy at the installed location and tables tied to another package are refused."""
    p = _pkg(); out = {}
    f = GP.installed_kpos(p)
    assert f.name == 'kpos_hst_v3j2cand_1.1_cons.json' and GP._sha(f) == KPOS_SHA
    t = json.loads(f.read_text())
    assert (t['model_id'], t['package_version'], t['package_manifest_sha256'], t['package_module_sha256'], t['version']) == \
        ('v3j2cand', '1.1.0', MANIFEST_SHA, p.module_sha256, KPOS_VERSION)
    assert t['k_pos']['31'] == [1.357, 1.1185, 1.1904, 1.0845] and t['k_pos']['95'] == [1.3118, 1.0403, 1.1514, 1.2257]   # 5p bright = p84
    assert [t['k_pos_16_84']['31'][g][1] for g in (0, 1)] == t['k_pos']['31'][:2]
    old_tab = Path.home() / 'data_bootes/bp3m/gaia_j2cand_1120/kpos_refit_1.1/kpos_hst_v3j2cand_1.1.json'
    if old_tab.exists():
        assert GP._sha(old_tab) == KPOS_OLD_SHA
        out['superseded fitted table (hst_1123_v3j2cand_1.1_geom)'] = _raises(lambda: GP.kpos_choice(p, str(old_tab)), contains='SUPERSEDED')
    c = GP.kpos_choice(p, str(f))
    assert c['installed'] and c['key'] == INSTALLED_KEY and c['sha256'] == KPOS_SHA and c['version'] == KPOS_VERSION
    assert c['terms'] == {KPOS_VERSION: 'v3j2cand'} and 'warning' not in c
    assert p.key(c).endswith(f'|kpos={INSTALLED_KEY}') and p.provenance(kpos=c)['kpos']['version'] == KPOS_VERSION
    WORK.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix='kposinst_', dir=WORK)); old = GP.DATA
    try:
        tt = dict(t, k_pos=dict(t['k_pos'], **{'31': [1.0] * 4}))          # a modified copy at the installed location
        (d / f.name).write_text(json.dumps(tt)); GP.DATA = d
        out['modified installed copy'] = _raises(lambda: GP.kpos_choice(p, None), contains='not the pinned')
        (d / f.name).unlink()
        out['installed copy missing'] = _raises(lambda: GP.kpos_choice(p, 'installed'), contains='missing')
        GP.DATA = old
        for k, v, why in (('model_id', 'v3real4c', 'v3real4c'), ('package_manifest_sha256', '68fb395c' + '0' * 56, 'fitted with package manifest'),
                          ('package_module_sha256', '0' * 64, 'fitted with package module')):
            (d / f'{k}.json').write_text(json.dumps(dict(t, **{k: v})))
            out[f'table with another {k}'] = _raises(lambda: GP.kpos_choice(p, str(d / f'{k}.json')), contains=why)
        (d / 'kpm.json').write_text(json.dumps(dict(t, pm_block={'law': 'log1p', 'version': 'hst_1111_real4c_kpm'})))
        out['installed table + real4c k_pm block'] = _raises(lambda: GP.kpos_choice(p, str(d / 'kpm.json')), contains='hst_1111_real4c_kpm')
        (d / 'other_ok.json').write_text(json.dumps(dict(t, version='hst_test_other', k_pos=dict(t['k_pos'], **{'95': [1.3, 1.0, 1.1, 1.2]}))))
        c2 = GP.kpos_choice(p, str(d / 'other_ok.json'))                   # another table fitted with this package: allowed, flagged
        assert not c2['installed'] and 'not the installed' in c2['warning']
    finally:
        GP.DATA = old
        shutil.rmtree(d, ignore_errors=True)
    # the real4c-era code hashes do not see the package table (installing it does not invalidate cached v3real* tables)
    assert f.name not in GC._code_hashes(package=False)
    return out


def test_field_mode_conditioning_noise_from_package():
    """11-23 (handoff 15 section 6 item 6): field-mode / pop_fit-prior QSO conditioning noise = the package quasar noise (V.evaluate,
    is_qso True, quality_terms), passed through the vendored build_gp_v3 with an identity noise law (bitwise); kernel = the package's."""
    from bp3m import gaia_modes as GMo
    from bp3m.gaia_sys import gaia_v3 as GV3
    p = _pkg(); r = np.random.default_rng(5); M = 40
    ra, dec = 150 + r.normal(0, .5, M), 2 + r.normal(0, .5, M); G = r.uniform(17, 20.9, M); sol = r.choice([31, 95], M)
    mp = r.choice([0., 0., 1., 4.], M); e = r.uniform(.1, 1., (M, 3)); S = np.einsum('ni,nj->nij', e, e) * (np.eye(3) + 0.1 * (1 - np.eye(3)))
    N = GMo.package_qso_noise(p, ra, dec, G, sol, mp, S)
    o = p.V.evaluate(p.m, dict(ra=ra, dec=dec, phot_g_mean_mag=G, astrometric_params_solved=sol, ruwe=np.full(M, np.nan), ipd_frac_multi_peak=mp,
                               n10=np.full(M, np.nan), is_qso=np.ones(M, bool), cov_pop=S))
    assert np.array_equal(N, o['cov'])
    cal = GMo.package_cal(p)
    assert np.array_equal(GV3.noise_cov(cal, N, G, np.zeros(M), sol), N)
    assert not np.array_equal(GMo.package_qso_noise(p, ra, dec, G, sol, np.zeros(M), S), N)       # real multi-peak enters (shared)
    real4c = GC.load_kernel('real4c')
    for k in ('B_mid_pop', 'B_large_pop', 'theta_mid_deg', 'theta_large_deg', 'beta_pm', 'beta_plx', 'a6', 'G_ref'):
        assert np.array_equal(np.asarray(cal[k]), np.asarray(real4c[k])), k                         # kernel unchanged from real4c
    _raises(lambda: GMo.package_qso_noise(p, ra, dec, G, sol, np.full(M, np.nan), S), contains='non-finite')
    return dict(max_rel_vs_real4c_law=float(np.max(np.abs(np.sqrt(np.einsum('nii->ni', N) / np.einsum('nii->ni', GV3.noise_cov(real4c, S, G, np.zeros(M), sol, np.ones(M)))) - 1))))


def test_inputs_never_filled():
    p = _pkg()
    df = pd.DataFrame({'ra': [10., 20., 30.], 'dec': [-5., 5., 40.], 'gmag': [12., 17., 19.5], 'astrometric_params_solved': [31, 95, 31],
                       'ruwe': [1.0, 1.1, np.nan], 'ipd_frac_multi_peak': [0., 2., 3.]})
    S = np.tile(np.diag([0.01, 0.01, 0.01]), (3, 1, 1)); q = np.array([False, False, True]); n10 = np.array([3., 0., np.nan])
    o = p.evaluate(df, q, n10, S)                                           # quasar row with NaN RUWE / n10: quasar rule (stars_only)
    assert np.isfinite(o['cov']).all() and o['zp'][2] == 0 and o['dpmra'][2] == 0
    bad = df.copy(); bad.loc[0, 'ipd_frac_multi_peak'] = np.nan
    _raises(lambda: p.evaluate(bad, q, n10, S), contains='non-finite')
    badq = df.copy(); badq.loc[2, 'ipd_frac_multi_peak'] = np.nan                 # 1.1: multi_peak 'shared' -> required for quasars too
    _raises(lambda: p.evaluate(badq, q, n10, S), contains='non-finite')
    # the quasar's real multi-peak enters (shared): mp 3 vs 0 changes the quasar covariance, RUWE does not
    o0 = p.evaluate(df.assign(ipd_frac_multi_peak=[0., 2., 0.]), q, n10, S)
    assert o['cov'][2, 0, 0] > o0['cov'][2, 0, 0]
    o1 = p.evaluate(df.assign(ruwe=[1.0, 1.1, 1.35]), q, n10, S)
    assert np.array_equal(o1['cov'][2], o['cov'][2])
    _raises(lambda: p.evaluate(df.drop(columns=['ipd_frac_multi_peak']), q, n10, S), contains='missing')
    _raises(lambda: p.evaluate(df, q, np.array([np.nan, 0., np.nan]), S), contains='non-finite')


def test_real4c_paths_unreachable_for_package():
    for fn in (lambda: GC.load_kernel('j2cand'), lambda: GC.kernel_path('j2cand')):
        _raises(fn, exc=(AssertionError,), contains='unreachable')


# -- the corrected-table builder (synthetic field, no network) ---------------------------------------------------------------
def gp_ok(meta):
    gp = meta['gaia_package']
    return gp['version'] == '1.1.0' and gp['manifest_sha256'] == MANIFEST_SHA and gp['quasar_flag']['source'] == 'gaia_crf3'


def test_builder_uses_the_package_only():
    try:
        import pytest                                          # noqa: F401  (test_gaia_corrected imports it; bp3m-test has none)
    except ImportError:
        import types
        sys.modules['pytest'] = types.ModuleType('pytest')
    import test_gaia_corrected as TGC
    from bp3m.gaia_sys import prep as P
    WORK.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix='build_', dir=WORK))
    env = {k: os.environ.get(k) for k in (GP.ENV_PACKAGE, GP.ENV_KPOS, GP.ENV_KPOS_NONE_TEST)}
    try:
        fp, ap, sp, F, S, qso = TGC._field(tmp)
        s = pd.read_csv(sp); r = np.random.default_rng(7)
        s['ipd_frac_multi_peak'] = r.choice([0, 0, 0, 1, 3, 5], len(s)).astype(float); s['gmag'] = s.gmag - 6 * (r.random(len(s)) < 0.1)
        s.to_csv(sp, index=False)
        F = F.merge(s[['source_id', 'gmag']], on='source_id', suffixes=('_x', '')).drop(columns='gmag_x')[F.columns]
        F.to_csv(fp, index=False)
        f = F[F.astrometric_params_solved.isin([31, 95]) & F.pmra.notna()]
        n = pd.Series(r.integers(0, 40, len(f)), index=f.source_id.to_numpy(np.int64)); nf = tmp / 'T_n10.parquet'
        n.rename('n10_all').reset_index().to_parquet(nf)
        crf = pd.Series(f.source_id.isin(list(qso)[:3]).to_numpy(), index=f.source_id.to_numpy(np.int64)); cf = tmp / 'T_crf3.parquet'
        crf.rename('is_crf3').reset_index().to_parquet(cf)
        os.environ[GP.ENV_PACKAGE] = str(PKG); os.environ[GP.ENV_KPOS] = 'none'; os.environ[GP.ENV_KPOS_NONE_TEST] = '1'
        cap = {}
        orig = GP.Package.evaluate

        def rec(self, df, is_qso, n10, cov_pop):
            cap.update(df=df.copy(), q=np.array(is_qso), n10=np.array(n10), S=np.array(cov_pop))
            return orig(self, df, is_qso, n10, cov_pop)
        GP.Package.evaluate = rec
        try:
            w = GC.build(fp, ap, sp, models=['v3j2cand'], verbose=False, n10_all=n, n10_file=nf, crf3=crf, crf3_file=cf,
                         out_dir=tmp / 'out')
        finally:
            GP.Package.evaluate = orig
        C = pd.read_csv(w['v3j2cand'][0], dtype={'source_id': 'int64'}); meta = json.loads(Path(str(w['v3j2cand'][0]) + '.json').read_text())
        w0 = GC.build(fp, ap, sp, models=['corrvals'], verbose=False, out_dir=tmp / 'old')     # the old model, its own build
        R = pd.read_csv(w0['corrvals'][0], dtype={'source_id': 'int64'})
        _raises(lambda: GC.build(fp, ap, sp, models=['v3j2cand', 'corrvals'], verbose=False, n10_all=n, n10_file=nf, crf3=crf,
                                 crf3_file=cf, out_dir=tmp / 'mix'), contains='cannot share a build')
        assert w['v3j2cand'][0].name.endswith('_gaiacorr_v3j2cand_1.1.0_kposnone.csv') and meta['model'] == 'v3j2cand_1.1.0_kposnone'
        assert gp_ok(meta)
        gp = meta['gaia_package']
        assert gp['manifest_sha256'] == MANIFEST_SHA and gp['frame_id'] == 'cgb21j2' and gp['kpos']['key'] == 'none-TEST-ONLY'
        assert meta['calibration'] == 'gaia_dr3_kernel_v3_j2cand_1.1.json' and 'package_frame:cgb21j2' in meta['corrections']
        has = C.pmra.notna().to_numpy() & C.astrometric_params_solved.isin([31, 95]).to_numpy()
        # (1) per-star 3x3 = the vendored package on the builder's inputs (evaluated rows: in-domain stars + model quasars), after the
        # CSV round trip
        o = GP.Package(PKG).evaluate(cap['df'], cap['q'], cap['n10'], cap['S'])
        ev = C.source_id.isin(cap['df'].source_id).to_numpy()
        assert np.array_equal(C.source_id[ev].to_numpy(), cap['df'].source_id.to_numpy())
        assert ev.sum() == meta['kernel_terms']['n_noise_evaluated'] and (C.v3_domain | (C.value_source == 'qso'))[ev].all()
        got = P.cov(C[ev], P.P5)[:, 2:, 2:]
        assert np.max(np.abs(got - o['cov']) / np.abs(o['cov']).max(axis=(1, 2))[:, None, None]) < 1e-12
        # (2) offsets: j2 values + package offsets = the model-free corrected values (corrvals: L21, 6p, qso_sys, real2p zp)
        cal2 = GC.load_kernel('real2p'); from bp3m.gaia_sys import gaia_v3 as GV3
        star = ev & C.value_source.isin(['calib_sample', 'extended']).to_numpy() & R.value_source.isin(['calib_sample', 'extended']).to_numpy()
        hs = np.where(star[ev])[0]
        assert np.allclose(C.pmra[star] + o['dpmra'][hs], R.pmra[star], rtol=0, atol=1e-12)
        assert np.allclose(C.pmdec[star] + o['dpmdec'][hs], R.pmdec[star], rtol=0, atol=1e-12)
        zp2 = GV3.zp_star(cal2, C.gmag[star].to_numpy(float))
        assert np.allclose(C.parallax[star] + o['zp'][hs], R.parallax[star] + zp2, rtol=0, atol=1e-12)
        assert (np.abs(o['dpmra'][hs]) > 0).sum() > 0                       # some synthetic stars are bright (G < 14.5)
        # (3) quasar class = catalog-matched AND CRF3; catalog-matched non-CRF3 rows excluded (no domain, never anchors)
        # 1.1 quasar_flag: the catalog-matched non-CRF3 row is a STAR (star preparation, stellar noise; listed in the sidecar)
        nc = sorted(set(int(i) for i in qso) - set(int(i) for i in crf.index[crf.to_numpy()]))
        qx = C.source_id.isin(nc).to_numpy()
        assert qx.sum() == len(qso) - 3 and C.value_source[qx].isin(['calib_sample', 'extended']).all()
        assert sorted(meta['kernel_terms']['catalog_qso_not_crf3_ids_as_stars']) == nc and (C.value_source == 'qso').sum() == 3
        A = pd.read_csv(w['v3j2cand'][1], dtype={'source_id': 'int64'})
        assert not A.is_qso_anchor[~A.is_crf3].any()
        assert json.loads(Path(str(w['v3j2cand'][1]) + '.json').read_text())['gaia_package']['manifest_sha256'] == MANIFEST_SHA
        # (4) the quasar rows used their REAL multi-peak (quality_terms multi_peak shared)
        qe = cap['q']
        assert np.array_equal(cap['df'].ipd_frac_multi_peak.to_numpy(float)[qe], s.set_index('source_id').ipd_frac_multi_peak.loc[cap['df'].source_id[qe]].to_numpy(float))
        # (5) 11-23: the INSTALLED position table (default): table tag, sidecar position table (file, sha256, version), package kpos key;
        # PM block / values identical to the kposnone build, positions scaled by the table (k_pos >= 1 + floors: never smaller)
        os.environ.pop(GP.ENV_KPOS_NONE_TEST, None); GP.set_kpos(GP.load(), None)
        F2 = F[(F.astrometric_params_solved.isin([31, 95]) & F.pmra.notna()) | (F.astrometric_params_solved == 3)]
        scan = pd.DataFrame({'scan_direction_strength_k2': r.uniform(0.05, 0.6, len(F2)), 'scan_direction_mean_k2': r.uniform(-90, 90, len(F2))},
                            index=pd.Index(F2.source_id.to_numpy(np.int64), name='source_id')); sf = tmp / 'T_scan.parquet'; scan.reset_index().to_parquet(sf)
        n2 = pd.concat([n, pd.Series(r.integers(0, 40, int((F2.astrometric_params_solved == 3).sum())),
                                     index=F2.source_id[F2.astrometric_params_solved == 3].to_numpy(np.int64))])
        wk = GC.build(fp, ap, sp, models=['v3j2cand'], verbose=False, n10_all=n2, n10_file=nf, crf3=crf, crf3_file=cf, scan=scan, scan_file=sf,
                      out_dir=tmp / 'kpos')
        K = pd.read_csv(wk['v3j2cand'][0], dtype={'source_id': 'int64'}); mk = json.loads(Path(str(wk['v3j2cand'][0]) + '.json').read_text())
        assert wk['v3j2cand'][0].name.endswith(f'_gaiacorr_v3j2cand_1.1.0_kpos{KPOS_SHA[:8]}.csv') and mk['model'] == f'v3j2cand_1.1.0_kpos{KPOS_SHA[:8]}'
        pt = mk['kernel_terms']['position_table'] if 'position_table' in mk.get('kernel_terms', {}) else mk['position_table']
        assert (pt['file'], pt['sha256'], pt['version']) == ('kpos_hst_v3j2cand_1.1_cons.json', KPOS_SHA, KPOS_VERSION)
        assert mk['gaia_package']['kpos']['key'] == INSTALLED_KEY and mk['gaia_package']['kpos']['version'] == KPOS_VERSION
        Ak = json.loads(Path(str(wk['v3j2cand'][1]) + '.json').read_text())
        assert Ak['gaia_package']['kpos']['key'] == INSTALLED_KEY
        Kp, Cp = P.cov(K[ev], P.P5), P.cov(C[ev], P.P5)
        assert np.max(np.abs(Kp[:, 2:, 2:] - Cp[:, 2:, 2:]) / np.abs(Cp[:, 2:, 2:]).max(axis=(1, 2))[:, None, None]) < 1e-12
        for c_ in ('pmra', 'pmdec', 'parallax'):
            assert np.array_equal(K[c_].to_numpy(float), C[c_].to_numpy(float), equal_nan=True)
        st5 = ev & (C.value_source != 'qso').to_numpy()
        rat = np.sqrt(Kp[st5[ev], 0, 0] / Cp[st5[ev], 0, 0])
        assert (rat >= 1 - 1e-12).all() and (rat > 1.01).mean() > 0.5
        return dict(rows=int(has.sum()), evaluated=int(ev.sum()), n_bright_offsets=int((np.abs(o['dpmra'][hs]) > 0).sum()), catalog_qso_as_stars=int(qx.sum()),
                    installed_table_ra_err_ratio_median=float(np.median(rat)))
    finally:
        for k, v in env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        GP._CACHE.clear()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    fails = 0
    for name, fn in [(k, v) for k, v in dict(globals()).items() if k.startswith('test_') and callable(v)]:
        try:
            r = fn()
            print(f'PASS {name}' + (f'  {json.dumps(r, default=str)[:1500]}' if r else ''), flush=True)
        except (Exception, SystemExit) as ex:                  # noqa: BLE001
            fails += 1
            import traceback
            print(f'FAIL {name}: {type(ex).__name__}: {ex}'); traceback.print_exc()
    print('ALL PASS' if not fails else f'{fails} FAILURE(S)')
    sys.exit(1 if fails else 0)
