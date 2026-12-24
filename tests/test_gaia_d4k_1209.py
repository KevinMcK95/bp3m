"""12-09: the Gaia DR4 model d4k in BP3M (bp3m/gaia_d4k.py, bp3m/gaia_model.py).

Covers: the package test table reproduced through the BP3M path (cone + d4kin_v2 sidecar -> gaia_d4k.correct -> the 5x5 written into
the copy), the model gate (DR4 default = d4k, no x1.165 on top, never on DR3), the refusals (DR3 + d4k, d4k + x1.165, missing sidecar,
2p through d4k, unknown / tampered package, raw table under d4k), the domain policy, inherited stages, the field modes, and (when the
scratch smoke field exists) the reticulum_2 smoke copy.

The package directory comes from BP3M_TEST_D4K_PACKAGE (default: the 0.9 provisional freeze); tests skip when it is absent.  Work files
go to pytest's basetemp (run with --basetemp under ~/data_bootes/bp3m/dr4_bp3m/..., never /tmp)."""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PKG = Path(os.environ.get('BP3M_TEST_D4K_PACKAGE',
                          '/home/jupyter-kmckinnon/data_bootes/bp3m/pop_fit_review/freeze_d4k_0.9_provisional'))
SMOKE = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/dr4_bp3m/d4k_smoke_1209/GaiaHub_results/reticulum_2/Gaia_dr4/'
             'reticulum_2_ra53.8800_dec-54.0590_w0.8519_h0.5000_G0.0_gaia.csv')
pytestmark = pytest.mark.skipif(not (PKG / 'manifest.json').is_file(), reason='d4k package not available')


@pytest.fixture
def dr4(monkeypatch):
    from bp3m import gaia_d4k as D
    monkeypatch.setenv('BP3M_GAIA_RELEASE', 'dr4')
    for k in ('BP3M_GAIA_MODEL', 'BP3M_GAIA_FILES', D.ENV_DOMAIN):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv(D.ENV_PACKAGE, str(PKG))
    return D


def _test_table():
    return pd.read_parquet(PKG / 'd4k_test_table_0.9.parquet')


def _fake_cone(tmp: Path, T: pd.DataFrame, n2p: int = 3) -> Path:
    """A DR4 cone + d4kin_v2 cache sidecar made of the package test-table rows (+ n2p 2p rows).  The position block is synthetic."""
    rng = np.random.default_rng(7)
    n = len(T)
    cone = pd.DataFrame({
        'source_id': T.source_id.to_numpy(np.int64), 'ra': T.ra, 'dec': T.dec, 'ref_epoch': 2017.5,
        'ra_error': rng.uniform(0.05, 0.5, n), 'dec_error': rng.uniform(0.05, 0.5, n), 'ra_dec_corr': rng.uniform(-.3, .3, n),
        'astrometric_params': T.astrometric_params_solved.astype(int), 'astro_pipeline': 3, 'quality_flag': 0,
        'gmag': T.phot_g_mean_mag.astype(float), 'gaia_crf_source': T.is_qso.astype(bool)})
    for c in ('ra_parallax_corr', 'ra_pmra_corr', 'ra_pmdec_corr', 'dec_parallax_corr', 'dec_pmra_corr', 'dec_pmdec_corr'):
        cone[c] = rng.uniform(-.2, .2, n)
    import bp3m.gaia_d4k as D
    for k in D.load().V.INPUTS:
        if k in ('source_id', 'is_qso', 'astrometric_params_solved', 'phot_g_mean_mag') or k in D.SIDE_ONLY:
            continue
        cone[k] = T[k].astype(float).to_numpy()
    if n2p:
        two = cone.iloc[:n2p].copy()
        two['source_id'] = (np.arange(n2p, dtype=np.int64) + 1) * 128 * 7919
        two['astrometric_params'] = 3
        for c in ('parallax', 'pmra', 'pmdec', 'parallax_error', 'pmra_error', 'pmdec_error', 'pseudocolour', 'ruwe',
                  'ra_parallax_corr', 'ra_pmra_corr', 'ra_pmdec_corr', 'dec_parallax_corr', 'dec_pmra_corr', 'dec_pmdec_corr',
                  'parallax_pmra_corr', 'parallax_pmdec_corr', 'pmra_pmdec_corr', 'tentative_parallax_bias'):
            two[c] = np.nan
        cone = pd.concat([cone, two], ignore_index=True)
    tmp.mkdir(parents=True, exist_ok=True)
    p = tmp / 'F_box_G0.0_gaia.csv'
    cone.to_csv(p, index=False)
    six = cone.astrometric_params.to_numpy() == 95
    S = pd.DataFrame({'source_id': cone.source_id.to_numpy(np.int64), 'astrometric_params': cone.astrometric_params.to_numpy(),
                      'astro_pipeline': 3, 'quality_flag': 0, 'corrupt_G': False, 'd4k_eligible': six,
                      'ipd_gof_harmonic_phase': cone.ipd_gof_harmonic_phase.to_numpy(float)})
    for k in D.SIDE_ONLY:
        v = np.full(len(cone), np.nan)
        v[:n] = T[k].to_numpy(float)
        S[k] = v
    S['n10_out_of_domain'] = S.n10 > 137
    S['n10_low_conf'] = (S.n10 >= 80) & (S.n10 <= 137)
    sp = D.sidecar_path(p)
    S.to_parquet(sp)
    Path(str(sp)[:-8] + '.json').write_text(json.dumps(dict(
        definitions_version=D.SIDECAR_DEFS + ' (test)', mode='cache', input=str(p), output=str(sp), n_rows=len(S), unavailable_file=None)))
    return p


def _C5(df):
    from bp3m.gaia_d4k import cov5
    return cov5(df)


# ── 1. the package test table through the BP3M path ─────────────────────────────────────────────────────────────────────────────
def test_package_table_through_bp3m(dr4, tmp_path):
    D = dr4
    T = _test_table()
    p = _fake_cone(tmp_path / 'tt', T)
    df, counts = D.correct(pd.read_csv(p, dtype={'source_id': np.int64}), p, policy='keep_flagged')
    six = df.astrometric_params.to_numpy() == 95
    assert (df.d4k_status[six] == 'd4k').all() and (df.d4k_status[~six] == '2p').all()
    d = df[six].reset_index(drop=True)
    assert (d.source_id.to_numpy() == T.source_id.to_numpy()).all()
    for got, exp in (('parallax', 'exp_plx_corr'), ('pmra', 'exp_pmra_corr'), ('pmdec', 'exp_pmdec_corr'),
                     ('d4k_mean_pmra', 'exp_mean_pmra'), ('d4k_mean_plx', 'exp_mean_plx'), ('d4k_zp_star', 'exp_zp_star')):
        assert np.allclose(d[got], T[exp], rtol=1e-9, atol=1e-12), got
    C = _C5(d)
    for (i, j), c in {(2, 2): 'pmra_pmra', (2, 3): 'pmra_pmdec', (2, 4): 'pmra_plx', (3, 3): 'pmdec_pmdec', (3, 4): 'pmdec_plx',
                      (4, 4): 'plx_plx'}.items():
        e = T[f'exp_cov_{c}'].to_numpy(float)
        assert np.allclose(C[:, i, j], e, rtol=1e-9, atol=1e-12 * np.abs(e).max()), c
    assert np.allclose(np.log(d.d4k_k_plx), T.exp_logk_plx, atol=1e-9)
    V = D.load().V                                       # the test table carries the beyond-G bit (the package self-test's comparison)
    assert ((d.d4k_flags.to_numpy() & V.FLAG_BEYOND_G) == (T.exp_flag.to_numpy().astype(np.int64) & V.FLAG_BEYOND_G)).all()
    # position block = catalogue; cross terms = catalogue x k; full 5x5 PSD
    Ccat = _C5(d.rename(columns=lambda c: c[:-4] if c.endswith('_cat') else (c + '_x' if c + '_cat' in d.columns else c)))
    assert np.allclose(C[:, :2, :2], Ccat[:, :2, :2], rtol=1e-12)
    k = d[['d4k_k_pmra', 'd4k_k_pmdec', 'd4k_k_plx']].to_numpy(float)
    assert np.allclose(C[:, :2, 2:], Ccat[:, :2, 2:] * k[:, None, :], rtol=1e-9, atol=1e-15)
    # PSD by construction whenever the catalogue 5x5 is (the synthetic position correlations here are not always)
    okS = np.linalg.eigvalsh(Ccat).min(1) >= 0
    assert okS.sum() > 0.9 * len(okS)
    assert (np.linalg.eigvalsh(C[okS]).min(1) > -1e-12 * np.abs(C[okS]).max((1, 2))).all()
    # 2p rows: catalogue position errors, nothing else
    t = df[~six]
    assert np.allclose(t.ra_error, t.ra_error_cat) and np.isnan(t.d4k_k_plx).all()
    assert counts['status']['d4k'] == six.sum() and counts['interim_factor_replaced'] == 1.165


def test_domain_policy_default_excludes(dr4, tmp_path):
    D = dr4
    T = _test_table()
    p = _fake_cone(tmp_path / 'dp', T, n2p=0)
    df, counts = D.correct(pd.read_csv(p, dtype={'source_id': np.int64}), p)
    assert D.domain_policy() == 'exclude'
    ood = (df.d4k_flags.to_numpy() & D.load().V.FLAG_OUT_OF_DOMAIN) != 0
    assert ood.any()
    assert (df.d4k_status.to_numpy()[ood] == 'excluded_domain').all() and (df.d4k_status.to_numpy()[~ood] == 'd4k').all()
    # excluded rows keep the catalogue values / errors (the reference-domain cut blanks them downstream)
    x = df[ood]
    assert np.allclose(x.pmra, x.pmra_orig) and np.allclose(x.pmra_error, x.pmra_error_cat)
    from bp3m import gaia_model as GM
    cat = df.rename(columns={'source_id': 'Gaia_id', 'ref_epoch': 'Gaia_time'})
    cat['q0_sol'] = '6p'; cat['q0_ref_ok'] = True
    out = GM.apply_reference_domain(cat.copy(), 'test')
    assert out.gaia_astrometry_dropped.to_numpy()[ood].all() and np.isnan(out.pmra.to_numpy()[ood]).all()
    assert not out.gaia_astrometry_dropped.to_numpy()[~ood].any() and len(out) == len(cat)


# ── 2. model gate + refusals ─────────────────────────────────────────────────────────────────────────────────────────────────────
def test_model_gate(dr4, monkeypatch):
    from bp3m import gaia_model as GM
    m = GM.current()
    assert m.is_d4k and m.is_default and m.spec == GM.DR4_D4K and m.correction_mode == 'd4k'
    assert GM.GaiaModel.parse('release=dr4;zp=d4k;floor=modes;modes=x.npz').floor == 'modes'
    for bad in ('release=dr4;zp=d4k;inflate=1.165', 'release=dr4;inflate=1.165;zp=d4k', 'release=dr4;zp=d4k;cov=fab_scalar',
                'release=dr4;zp=d4k;floor=diag', 'zp=d4k', 'cov=as_given;floor=none;zp=d4k'):
        with pytest.raises(ValueError):
            GM.GaiaModel.parse(bad)
    # DR3 + d4k
    monkeypatch.setenv('BP3M_GAIA_RELEASE', 'dr3')
    monkeypatch.setenv('BP3M_GAIA_MODEL', GM.DR4_D4K)
    with pytest.raises(SystemExit):
        GM.current()


def test_inflate_refusals(dr4, monkeypatch):
    from bp3m import gaia_model as GM
    C = np.tile(np.eye(5), (2, 1, 1))
    with pytest.raises(SystemExit):                     # d4k model on a raw (non-d4k) table
        GM.inflate(C.copy(), np.ones(2, bool), np.zeros(2, bool))
    with pytest.raises(SystemExit):
        GM.inflate_pm_sigma(np.ones(2), np.ones(2), np.ones(2, bool), np.ones(2, bool))
    st = np.array(['d4k', '2p'], object)
    assert np.array_equal(GM.inflate(C.copy(), np.ones(2, bool), np.zeros(2, bool), d4k_status=st), C)   # as given
    s1, _ = GM.inflate_pm_sigma(np.ones(2), np.ones(2), np.ones(2, bool), np.ones(2, bool), d4k_status=st)
    assert np.allclose(s1, 1.0)
    monkeypatch.setenv('BP3M_GAIA_MODEL', GM.DR4_INTERIM)  # x1.165 on top of a d4k table: refused
    with pytest.raises(SystemExit):
        GM.inflate(C.copy(), np.ones(2, bool), np.zeros(2, bool), d4k_status=st)


def test_missing_sidecar_and_double_correction(dr4, tmp_path):
    D = dr4
    T = _test_table().iloc[:40]
    p = _fake_cone(tmp_path / 'ms', T)
    raw = pd.read_csv(p, dtype={'source_id': np.int64})
    df, _ = D.correct(raw.copy(), p)
    with pytest.raises(SystemExit):                     # a corrected table is never corrected again
        D.correct(df, p)
    D.sidecar_path(p).unlink()
    with pytest.raises(SystemExit):
        D.correct(raw.copy(), p)
    with pytest.raises(SystemExit):
        D.build_copy(p)


def test_unlisted_nan_is_hard_error(dr4, tmp_path):
    D = dr4
    T = _test_table().groupby('is_qso').head(20).reset_index(drop=True)
    T.loc[T.index[~T.is_qso][0], 'ruwe'] = np.nan
    p = _fake_cone(tmp_path / 'nan', T)
    with pytest.raises(SystemExit):
        D.correct(pd.read_csv(p, dtype={'source_id': np.int64}), p)


def test_2p_through_d4k_refused(dr4):
    D = dr4
    V, m = D.load().V, D.load().m
    T = _test_table().iloc[:5]
    data = {k: (T[k].to_numpy() if k != 'astrometric_params_solved' else np.full(5, 3.0)) for k in V.INPUTS}
    with pytest.raises(V.ModelError):
        V.evaluate(m, data)


def test_package_refusals(dr4, tmp_path, monkeypatch):
    D = dr4
    monkeypatch.delenv(D.ENV_PACKAGE)
    with pytest.raises(SystemExit):
        D.package_dir('')                               # no package: hard error (no fallback)
    with pytest.raises(SystemExit):
        D.load(tmp_path)                                # not a package
    # unknown version (manifest edited + sums updated consistently): not pinned
    q = tmp_path / 'pkg_unknown'
    shutil.copytree(PKG, q, ignore=shutil.ignore_patterns('__pycache__', 'validation'))
    M = json.loads((q / 'manifest.json').read_text()); M['version'] = '0.9.9-unknown'
    (q / 'manifest.json').write_text(json.dumps(M))
    sums = [ln.split(None, 1) for ln in (q / 'SHA256SUMS').read_text().splitlines() if ln.strip()]
    (q / 'SHA256SUMS').write_text(''.join(f'{D._sha(q / n.strip()) if n.strip() == "manifest.json" else h}  {n.strip()}\n'
                                          for h, n in sums))
    with pytest.raises(SystemExit, match='not integrated'):
        D.Package(q, self_test=False)
    # tampered module (sums NOT updated)
    t = tmp_path / 'pkg_tampered'
    shutil.copytree(PKG, t, ignore=shutil.ignore_patterns('__pycache__', 'validation'))
    with open(t / 'd4k.py', 'a') as f:
        f.write('\n# tampered\n')
    with pytest.raises(SystemExit, match='sha256'):
        D.Package(t, self_test=False)


def test_provenance_and_inherit(dr4, monkeypatch):
    D = dr4
    from bp3m import gaia_model as GM
    pkg = D.load()
    prov = GM.provenance()
    assert prov['gaia_correction_mode'] == 'd4k' and prov['gaia_d4k']['manifest_sha256'] == pkg.manifest_sha256
    assert prov['gaia_d4k_domain_policy'] == 'exclude' and prov['gaia_d4k']['version'] == pkg.version
    up = {'gaia_d4k': prov['gaia_d4k'], 'gaia_d4k_domain_policy': 'keep_flagged'}
    monkeypatch.delenv(D.ENV_PACKAGE)
    assert GM.resolve_inherited_d4k(GM.current(), up, 'v2', 'indv').manifest_sha256 == pkg.manifest_sha256
    assert D.domain_policy() == 'keep_flagged'
    bad = dict(up, gaia_d4k=dict(prov['gaia_d4k'], manifest_sha256='0' * 64))
    with pytest.raises(SystemExit):
        GM.resolve_inherited_d4k(GM.current(), bad, 'v2', 'indv')
    with pytest.raises(SystemExit):
        GM.resolve_inherited_d4k(GM.current(), {'gaia_release': 'dr4'}, 'v2', 'indv')


def test_propagate_full_5d(dr4, tmp_path):
    D = dr4
    T = _test_table().iloc[:30]
    p = _fake_cone(tmp_path / 'pr', T, n2p=0)
    df, _ = D.correct(pd.read_csv(p, dtype={'source_id': np.int64}), p, policy='keep_flagged')
    ra0, de0, C0 = D.propagate(df, 2017.5, np.zeros(3))
    C = D.cov5(df)
    assert np.allclose(ra0, df.ra, rtol=0, atol=1e-12) and np.allclose(C0, C[:, :2, :2])
    ra1, de1, C1 = D.propagate(df, 2027.5, np.zeros(3))
    assert np.allclose(de1, df.dec + 10 * df.pmdec / 3.6e6, rtol=0, atol=1e-12)
    U = np.zeros((2, 5)); U[0, 0] = U[1, 1] = 1; U[0, 2] = U[1, 3] = 10.0
    assert np.allclose(C1, np.einsum('ij,njk,lk->nil', U, C, U))       # full 5D (cross terms included)
    with pytest.raises(SystemExit):
        D.propagate(df.assign(ref_epoch=2016.0), 2027.5, np.zeros(3))


# ── 3. field modes + the smoke field ───────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.skipif(not Path(str(SMOKE)[:-4] + '_d4kin_v2.parquet').is_file(), reason='smoke field sidecar not built')
def test_smoke_field_copy_and_modes(dr4, monkeypatch):
    D = dr4
    c = D.build_copy(SMOKE)
    meta = json.loads(Path(str(c) + '.json').read_text())
    assert meta['zp'] == 'd4k' and meta['gaia_release'] == 'dr4' and meta['correction_mode'] == 'd4k'
    assert meta['d4k_package']['manifest_sha256'] == D.load().manifest_sha256 and 'model' not in meta
    D.check_copy(c)
    k = meta['counts']
    assert k['status']['d4k'] > 0.5 * k['n_6p'] and k['n_6p'] + k['n_2p'] == k['n_rows']
    mp = D.ensure_field_modes([c], (53.88, -54.059))
    z = np.load(mp)
    assert float(z['check_rel_err']) <= D.MODE_TOL and np.all(z['M'] == 0)
    assert (np.linalg.eigvalsh(z['R']).min(1) > -1e-10).all()
    sid = pd.read_csv(c, usecols=['source_id', 'd4k_status'], dtype={'source_id': np.int64})
    assert set(z['source_id'].tolist()) == set(sid.source_id[sid.d4k_status == 'd4k'].tolist())
    from bp3m.gaia_model import FieldModes, set_current, current
    from dataclasses import replace
    monkeypatch.setenv('BP3M_GAIA_MODEL', os.environ.get('BP3M_GAIA_MODEL', ''))   # 12-24: set_current writes os.environ; without this the model leaked into later tests
    set_current(replace(current(), floor='modes', modes=str(mp)))
    assert current().is_d4k and current().floor == 'modes'


def test_crossmatch_cov_under_d4k(dr4, tmp_path):
    """gaia_cross_match.construct_gaia_cov: a d4k table -> its covariance exactly (no x1.165); a raw DR4 table -> hard error."""
    D = dr4
    from gaia_cross_match.cross_match import construct_gaia_cov
    T = _test_table().groupby('is_qso').head(15).reset_index(drop=True)
    p = _fake_cone(tmp_path / 'xm', T)
    raw = pd.read_csv(p, dtype={'source_id': np.int64}).assign(gaia_release='dr4')
    df, _ = D.correct(raw.copy(), p)
    C = construct_gaia_cov(df)
    u = (df.d4k_status == 'd4k').to_numpy()
    want = D.cov5(df[u])[:, :, [0, 1, 4, 2, 3]][:, [0, 1, 4, 2, 3], :]     # (ra, dec, plx, pmra, pmdec)
    assert np.allclose(C[u], want, rtol=1e-12)
    with pytest.raises(SystemExit):
        construct_gaia_cov(raw)
