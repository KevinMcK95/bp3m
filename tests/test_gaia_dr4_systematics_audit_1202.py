"""12-02 (user): every part of BP3M must use the DR4 interim model on DR4 (parallax - tentative_parallax_bias, every astrometric
error x 1.165, nothing else) and never a DR3 systematic / floor.  Audit fixes:
  * gaia_cross_match.construct_gaia_cov applied the DR3 Fabricius multipliers + VB21 floors to DR4 tables, and load_gaia_data
    the raw DR4 parallax (no tpb);
  * the DR4 cross-match key now carries the error model (old DR4 matches never reused);
  * euclid_anchor.gaia_at_epoch used the raw DR4 covariance (no x 1.165);
  * DR3-tied products (CFHT / LSST stores, DELVE priors, DR3 Euclid preps, the DR3 model-copy builder) are hard errors on DR4.
DR3 behaviour is unchanged throughout."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _rel(monkeypatch, name):
    monkeypatch.setenv('BP3M_GAIA_RELEASE', name)
    monkeypatch.delenv('BP3M_GAIA_MODEL', raising=False)
    monkeypatch.delenv('BP3M_GAIA_FILES', raising=False)
    if name == 'dr4':                           # 12-09: the DR4 default is d4k (tests/test_gaia_d4k_1209.py); these tests cover the
        from bp3m.gaia_model import DR4_INTERIM  # interim tpb / x1.165 path, now reachable only by its explicit spec
        monkeypatch.setenv('BP3M_GAIA_MODEL', DR4_INTERIM)


def _table(n=4, dr4=True, seed=0):
    r = np.random.default_rng(seed)
    d = dict(source_id=(np.arange(n) + 1) << 7, ra=10 + r.normal(0, 1e-3, n), dec=20 + r.normal(0, 1e-3, n),
             ra_error=r.uniform(0.1, 1, n), dec_error=r.uniform(0.1, 1, n), parallax=r.normal(0.1, 0.1, n),
             parallax_error=r.uniform(0.1, 1, n), pmra=r.normal(0, 1, n), pmdec=r.normal(0, 1, n),
             pmra_error=r.uniform(0.1, 1, n), pmdec_error=r.uniform(0.1, 1, n), ra_dec_corr=r.uniform(-.3, .3, n),
             parallax_pmra_corr=r.uniform(-.3, .3, n), pmra_pmdec_corr=r.uniform(-.3, .3, n),
             pseudocolour=np.where(np.arange(n) % 2, 1.5, np.nan), gmag=r.uniform(17, 20, n), ref_epoch=2017.5 if dr4 else 2016.0)
    df = pd.DataFrame(d)
    if dr4:
        df['tentative_parallax_bias'] = 0.017
        df['gaia_release'] = 'dr4'
    return df


def test_crossmatch_cov_keyed_on_table(monkeypatch):
    for env in ('dr3', 'dr4'):
        _check_cov(monkeypatch, env)


def _check_cov(monkeypatch, env):
    """DR4 table -> published covariance x 1.165^2 exactly (no Fabricius, no floor); DR3 table -> unchanged DR3 inflation,
    whatever the process release (ground_to_gaia_xmatch reads DR3 tables under any env)."""
    _rel(monkeypatch, env)
    from gaia_cross_match.cross_match import construct_gaia_cov
    from bp3m.astro_utils import GAIA_SYS_DICT as S
    t4 = _table(dr4=True)
    errs = t4[['ra_error', 'dec_error', 'parallax_error', 'pmra_error', 'pmdec_error']].to_numpy()
    C4 = construct_gaia_cov(t4)
    assert np.allclose(np.sqrt(np.einsum('nii->ni', C4)), 1.165 * errs, rtol=1e-12)
    # correlations unchanged
    k = C4[:, 0, 1] / np.sqrt(C4[:, 0, 0] * C4[:, 1, 1])
    assert np.allclose(k, t4.ra_dec_corr)
    t3 = _table(dr4=False)
    C3 = construct_gaia_cov(t3)
    six = np.isfinite(t3.pseudocolour.to_numpy())
    m = np.where(six, S['mult_6p'], S['mult_5p'])
    e3 = t3[['ra_error', 'dec_error', 'parallax_error', 'pmra_error', 'pmdec_error']].to_numpy()
    want = (m[:, None] * e3) ** 2 + np.array([0, 0, S['parallax_sys_err'], S['pm_sys_err'], S['pm_sys_err']]) ** 2
    assert np.allclose(np.einsum('nii->ni', C3), want, rtol=1e-12)


def test_crossmatch_loader_applies_tpb_dr4_only(monkeypatch, tmp_path):
    from bp3m import gaia_release as GR
    from gaia_cross_match.cross_match import load_gaia_data
    for sub, rel in (('Gaia', 'dr3'), ('Gaia_dr4', 'dr4')):
        d = tmp_path / 'F' / sub; d.mkdir(parents=True)
        t = _table(dr4=(rel == 'dr4')).assign(bp_rp=0.8)
        p = d / 'F_box_G0.0_gaia.csv'; t.to_csv(p, index=False)
        if rel == 'dr4':
            p.with_suffix('.query.json').write_text(json.dumps(GR.stamp({'adql': 'x'}, 'dr4')))
            from tests.dr4_q0_testutil import q0_ready
            q0_ready(p)                                   # 12-03: DR4 reads need the q0 inputs + sidecar
    _rel(monkeypatch, 'dr4')
    g4 = load_gaia_data('F', str(tmp_path))
    assert np.allclose(g4.parallax, g4.parallax_orig - 0.017) and np.allclose(g4.zp_tpb, 0.017)
    _rel(monkeypatch, 'dr3')
    g3 = load_gaia_data('F', str(tmp_path))
    assert 'zp_tpb' not in g3.columns and np.allclose(g3.parallax, _table(dr4=False).parallax)
    # a DR4 row with a parallax but no tentative_parallax_bias is a hard error
    p4 = tmp_path / 'F' / 'Gaia_dr4' / 'F_box_G0.0_gaia.csv'
    t = pd.read_csv(p4); t.loc[0, 'tentative_parallax_bias'] = np.nan; t.to_csv(p4, index=False)
    from tests.dr4_q0_testutil import q0_ready
    q0_ready(p4)                                          # sidecar of the edited cone (else: stale-sidecar SystemExit first)
    _rel(monkeypatch, 'dr4')
    with pytest.raises(ValueError):
        load_gaia_data('F', str(tmp_path))


def test_crossmatch_key_carries_dr4_model(monkeypatch):
    from bp3m.pipeline.cross_match import xmatch_params
    _rel(monkeypatch, 'dr4')
    k4 = xmatch_params(verbose=False)[0]
    assert k4['gaia_xmatch_model'] == 'release=dr4;zp=tpb;inflate=1.165' and k4['gaia_catalog_dir'] == 'Gaia_dr4'
    assert k4['gaia_quality_rule'].startswith('dr4_q0:q0') and 'q0_z_cstar' in k4['gaia_quality_rule']   # 12-03: no pre-q0 reuse
    _rel(monkeypatch, 'dr3')
    k3 = xmatch_params(verbose=False)[0]
    assert not {'gaia_xmatch_model', 'gaia_release', 'gaia_catalog_dir', 'gaia_quality_rule'} & set(k3)          # DR3 keys unchanged


def test_euclid_gaia_at_epoch_dr4_inflated(monkeypatch):
    from bp3m.pipeline.euclid_anchor import gaia_at_epoch
    _rel(monkeypatch, 'dr4')
    t4 = _table(dr4=True); xyz = np.array([1.0, 0.0, 0.0])
    _, _, C4 = gaia_at_epoch(t4, 2018.3, xyz)
    _rel(monkeypatch, 'dr3')
    t3 = t4.drop(columns=['gaia_release'])
    _, _, C3 = gaia_at_epoch(t3, 2018.3, xyz)                       # DR3 env, unstamped table -> raw (unchanged behaviour)
    assert np.allclose(C4, 1.165 ** 2 * C3, rtol=1e-12)


def test_dr3_tied_products_refused_on_dr4(monkeypatch, tmp_path):
    from bp3m.pipeline.ground_stores import CFHTStore
    _rel(monkeypatch, 'dr4')
    with pytest.raises(SystemExit):
        CFHTStore(tmp_path)
    _rel(monkeypatch, 'dr3')
    CFHTStore(tmp_path)                                             # DR3 unchanged
    # DELVE priors
    from bp3m.data_loader_flc import load_image_data_flc
    _rel(monkeypatch, 'dr4')
    with pytest.raises(SystemExit, match='DELVE'):
        load_image_data_flc(tmp_path, 'F', use_delve=True)
    # Euclid prep without the DR4 tables' model
    from bp3m.pipeline import euclid_store as ES
    (tmp_path / 'prep.json').write_text(json.dumps({'gaia_model': None}))
    monkeypatch.setattr(ES, 'run_gaia_tag', lambda: 'tpb')
    with pytest.raises(SystemExit):
        ES.resolve_euclid_gaia_model(None, tmp_path)
    (tmp_path / 'prep.json').write_text(json.dumps({'gaia_model': 'tpb'}))
    assert ES.resolve_euclid_gaia_model(None, tmp_path) == 'tpb'
    # the DR3 model-copy builder on a DR4 table
    from bp3m import gaia_corrected as GC
    p = tmp_path / 'f_gaia.csv'; _table(dr4=True).to_csv(p, index=False)
    with pytest.raises(SystemExit):
        GC.build(p, tmp_path / 'a.csv', tmp_path / 's.csv')


def test_table_release_helper(monkeypatch):
    from bp3m.gaia_release import table_release
    _rel(monkeypatch, 'dr4')
    assert table_release(_table(dr4=True)) == 'dr4'
    assert table_release(_table(dr4=False)) == 'dr4'                 # no column -> process release
    assert table_release(_table(dr4=False), default='dr3') == 'dr3'
    bad = _table(dr4=True); bad.loc[0, 'gaia_release'] = 'dr3'
    with pytest.raises(ValueError):
        table_release(bad)


_ALLOWED = {   # files that may name the DR3 multipliers / floors directly (definitions, the DR3 branch of the gate, DR3-only tools)
    'bp3m/astro_utils.py', 'bp3m/gaia_model.py', 'bp3m/pipeline/catalog_utils.py', 'bp3m/gaia_corrected.py',
    'gaia_cross_match/cross_match.py', 'ground_to_gaia_xmatch/align/solver.py', 'bp3m/pipeline/qso_vetting.py',
    'bp3m/solver.py', 'bp3m/pipeline/hst_catalog_crossmatch.py', 'bp3m/pipeline/header_frame.py'}


def test_no_new_direct_dr3_error_model_sites():
    """Regression guard: a new module that applies the DR3 multipliers / floors itself (instead of bp3m.gaia_model.inflate) would
    put DR3 systematics on DR4 data.  Lists every non-test file naming them; new ones must go through the gate."""
    pat = re.compile(r"GAIA_SYS_DICT\s*\[\s*'(mult_[256]p|pm_sys_err|parallax_sys_err)'|gaia_cov_scale_vector|gaia_uwu_p")
    hits = set()
    for pkg in ('bp3m', 'gaia_cross_match', 'ground_to_gaia_xmatch', 'pypass'):
        for f in (ROOT / pkg).rglob('*.py'):
            rel = str(f.relative_to(ROOT))
            if '/tests/' in rel or rel.startswith('tests/'):
                continue
            if pat.search(f.read_text(errors='ignore')):
                hits.add(rel)
    assert hits <= _ALLOWED, sorted(hits - _ALLOWED)
