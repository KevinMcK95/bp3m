"""Gaia model package v3j2cand 1.0.0 (J2_CAND, FROZEN 11-20) through BP3M's integration path (handoff 15, contract 0.B / 0.C).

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
PKG = Path(os.environ.get('BP3M_GAIA_PACKAGE_TEST', str(Path.home() / 'data_bootes/bp3m/pop_fit_review/freeze_v3j2cand')))
WORK = Path(os.environ.get('BP3M_TEST_WORKDIR', str(Path.home() / 'data_bootes/bp3m/gaia_j2cand_1120/negtests')))
MANIFEST_SHA = '68fb395c6270828b9d3d699dc56a7fa86ae037d8c268b34695f52fe4321977f4'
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
    assert p.manifest_sha256 == MANIFEST_SHA == GP.PINNED['v3j2cand']
    assert p.module_sha256 == p.manifest['files']['v3j2cand.py']          # vendored unchanged
    assert p.frame_id == 'cgb21j2' and p.manifest['quality_terms'] == 'stars_only'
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


NEG = [('extra_json_key', _jedit('gaia_dr3_kernel_v3_j2cand.json', ['x_new_term'], 0.1), True, 'unknown key'),
       ('extra_cand_pm_key', _jedit('gaia_dr3_kernel_v3_j2cand.json', ['cand_pm', 'x_ruwe2'], 0.05), True, 'unknown key'),
       ('unknown_manifest_term', _manifest_edit(lambda M: M['terms'].append('cand_pm.x_new')), False, 'model terms differ'),
       ('extra_manifest_key', _manifest_edit(lambda M: M.__setitem__('x_extra', 1)), False, 'unknown key'),
       ('unknown_frame_id', _jedit('manifest.json', ['frame', 'id'], 'cgb21'), False, 'unknown frame id'),
       ('unknown_schema', _jedit('manifest.json', ['schema_version'], '2'), False, 'unknown schema_version'),
       ('tampered_params_no_sha', _jedit('gaia_dr3_kernel_v3_j2cand.json', ['floor_pm'], 0.02), False, 'sha256 mismatch'),
       ('tampered_frame_no_sha', _jedit('v3j2cand_frame.json', ['j2', 'g_ramp_max'], 15.0), False, 'sha256 mismatch')]


def test_negative_packages_refused():
    """Each copy is refused twice: (a) by BP3M's pin of the manifest sha256 (any edit changes the manifest or a file), and (b) by
    the package's own strict loader through BP3M's path with the pin widened to the copy (the key / term / frame / schema / sha
    guards themselves)."""
    out = {}
    for name, ed, upd, expect in NEG:
        d = _variant(name, ed, upd)
        try:
            msg_a = _raises(lambda: GP.Package(d), contains='')
            pin = dict(GP.PINNED); GP.PINNED['v3j2cand'] = GP._sha(d / 'manifest.json')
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
        pin = dict(GP.PINNED); GP.PINNED['v3j2cand'] = GP._sha(d / 'manifest.json')
        try:
            return _raises(lambda: GP.Package(d), contains='re-vendor unchanged')
        finally:
            GP.PINNED.clear(); GP.PINNED.update(pin)
    finally:
        shutil.rmtree(d, ignore_errors=True)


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
        out['kpos unset'] = _raises(lambda: GP.kpos_choice(p, None), contains='required')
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


def test_inputs_never_filled():
    p = _pkg()
    df = pd.DataFrame({'ra': [10., 20., 30.], 'dec': [-5., 5., 40.], 'gmag': [12., 17., 19.5], 'astrometric_params_solved': [31, 95, 31],
                       'ruwe': [1.0, 1.1, np.nan], 'ipd_frac_multi_peak': [0., 2., np.nan]})
    S = np.tile(np.diag([0.01, 0.01, 0.01]), (3, 1, 1)); q = np.array([False, False, True]); n10 = np.array([3., 0., np.nan])
    o = p.evaluate(df, q, n10, S)                                           # quasar row with NaN quality features: quasar rule
    assert np.isfinite(o['cov']).all() and o['zp'][2] == 0 and o['dpmra'][2] == 0
    bad = df.copy(); bad.loc[0, 'ipd_frac_multi_peak'] = np.nan
    _raises(lambda: p.evaluate(bad, q, n10, S), contains='non-finite')
    _raises(lambda: p.evaluate(df.drop(columns=['ipd_frac_multi_peak']), q, n10, S), contains='missing')
    _raises(lambda: p.evaluate(df, q, np.array([np.nan, 0., np.nan]), S), contains='non-finite')


def test_real4c_paths_unreachable_for_package():
    for fn in (lambda: GC.load_kernel('j2cand'), lambda: GC.kernel_path('j2cand')):
        _raises(fn, exc=(AssertionError,), contains='unreachable')


# -- the corrected-table builder (synthetic field, no network) ---------------------------------------------------------------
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
            w = GC.build(fp, ap, sp, models=['v3j2cand', 'corrvals'], verbose=False, n10_all=n, n10_file=nf, crf3=crf, crf3_file=cf,
                         out_dir=tmp / 'out')
        finally:
            GP.Package.evaluate = orig
        C = pd.read_csv(w['v3j2cand'][0], dtype={'source_id': 'int64'}); meta = json.loads(Path(str(w['v3j2cand'][0]) + '.json').read_text())
        R = pd.read_csv(w['corrvals'][0], dtype={'source_id': 'int64'})
        assert w['v3j2cand'][0].name.endswith('_gaiacorr_v3j2cand_kposnone.csv') and meta['model'] == 'v3j2cand_kposnone'
        gp = meta['gaia_package']
        assert gp['manifest_sha256'] == MANIFEST_SHA and gp['frame_id'] == 'cgb21j2' and gp['kpos']['key'] == 'none-TEST-ONLY'
        assert meta['calibration'] == 'gaia_dr3_kernel_v3_j2cand.json' and 'package_frame:cgb21j2' in meta['corrections']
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
        star = ev & C.value_source.isin(['calib_sample', 'extended']).to_numpy()
        hs = np.where(star[ev])[0]
        assert np.allclose(C.pmra[star] + o['dpmra'][hs], R.pmra[star], rtol=0, atol=1e-12)
        assert np.allclose(C.pmdec[star] + o['dpmdec'][hs], R.pmdec[star], rtol=0, atol=1e-12)
        zp2 = GV3.zp_star(cal2, C.gmag[star].to_numpy(float))
        assert np.allclose(C.parallax[star] + o['zp'][hs], R.parallax[star] + zp2, rtol=0, atol=1e-12)
        assert (np.abs(o['dpmra'][hs]) > 0).sum() > 0                       # some synthetic stars are bright (G < 14.5)
        # (3) quasar class = catalog-matched AND CRF3; catalog-matched non-CRF3 rows excluded (no domain, never anchors)
        qx = C.value_source == 'qso_not_crf3'
        assert qx.sum() == len(qso) - 3 and not C.v3_domain[qx].any()
        A = pd.read_csv(w['v3j2cand'][1], dtype={'source_id': 'int64'})
        assert not A.is_qso_anchor[~A.is_crf3].any()
        assert json.loads(Path(str(w['v3j2cand'][1]) + '.json').read_text())['gaia_package']['manifest_sha256'] == MANIFEST_SHA
        # (4) the old models are untouched by a package build next to them
        w0 = GC.build(fp, ap, sp, models=['corrvals'], verbose=False, out_dir=tmp / 'old')
        assert pd.read_csv(w0['corrvals'][0]).equals(pd.read_csv(w['corrvals'][0]))
        return dict(rows=int(has.sum()), evaluated=int(ev.sum()), n_bright_offsets=int((np.abs(o['dpmra'][hs]) > 0).sum()), q_excluded=int(qx.sum()))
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
        except Exception as ex:                                # noqa: BLE001
            fails += 1
            import traceback
            print(f'FAIL {name}: {type(ex).__name__}: {ex}'); traceback.print_exc()
    print('ALL PASS' if not fails else f'{fails} FAILURE(S)')
    sys.exit(1 if fails else 0)
