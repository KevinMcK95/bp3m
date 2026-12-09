"""12-02: Gaia DR4 as the default release (bp3m/gaia_release.py; design dr4_bp3m/DR4_BP3M_DESIGN.md).

Covers: release defaults and routing, the Gaia-model gate (no DR3 component on DR4, interim inflation), the DR4 reference
selection, the tentative_parallax_bias copy, release stamps, and that DR3 behaviour (query, model, aberration) is unchanged."""
import json
import os

import numpy as np
import pandas as pd
import pytest


def _rel(monkeypatch, name, interim=True):
    """12-09: the DR4 default model is d4k (tests/test_gaia_d4k_1209.py); these 12-02 tests exercise the interim model, now
    reachable only by its explicit spec -> BP3M_GAIA_MODEL=DR4_INTERIM on DR4 unless interim=False."""
    from bp3m.gaia_model import DR4_INTERIM
    if name is None:
        monkeypatch.delenv('BP3M_GAIA_RELEASE', raising=False)
    else:
        monkeypatch.setenv('BP3M_GAIA_RELEASE', name)
    if name == 'dr4' and interim:
        monkeypatch.setenv('BP3M_GAIA_MODEL', DR4_INTERIM)
    else:
        monkeypatch.delenv('BP3M_GAIA_MODEL', raising=False)
    monkeypatch.delenv('BP3M_GAIA_FILES', raising=False)


def test_default_release_is_dr4_and_routing(monkeypatch, tmp_path):
    from bp3m import gaia_release as GR
    _rel(monkeypatch, None)
    r = GR.current()
    assert r.name == 'dr4' and r.subdir == 'Gaia_dr4' and r.ref_epoch == 2017.5
    assert abs(r.ref_mjd - 57936.375) < 1e-9
    assert GR.get('dr3').ref_mjd == 57388.5                      # the DR3 value hard-coded in download_hst
    assert GR.gaia_dir(tmp_path, 'F') == tmp_path / 'F' / 'Gaia_dr4'
    assert GR.gaia_dir(tmp_path, 'F', 'dr3') == tmp_path / 'F' / 'Gaia'
    assert GR.results_name('BP3M_results') == 'BP3M_results_dr4'
    assert GR.results_name('BP3M_results_dr4') == 'BP3M_results_dr4'
    assert GR.results_name('BP3M_results', 'dr3') == 'BP3M_results'
    with pytest.raises(ValueError):
        GR.get('dr5')


def test_dr3_model_unchanged(monkeypatch):
    from bp3m import gaia_model as GM
    _rel(monkeypatch, 'dr3')
    m = GM.current()
    assert m == GM.GaiaModel() and m.spec == 'cov=fab_scalar;floor=diag;zp=l21' and m.is_default
    assert GM.GaiaModel.parse('cov=as_given;floor=none').spec == 'cov=as_given;floor=none;zp=l21'
    # inflate(): the published DR3 numbers (Fabricius 6p 1.22, VB21 floors)
    C = np.tile(np.eye(5), (2, 1, 1)) * 0.01
    out = GM.inflate(C.copy(), is_6p=np.array([True, False]), is_5p=np.array([False, True]))
    from bp3m.astro_utils import GAIA_SYS_DICT as S
    assert np.isclose(out[0, 2, 2], 0.01 * S['mult_6p'] ** 2 + S['pm_sys_err'] ** 2)
    assert np.isclose(out[1, 4, 4], 0.01 * S['mult_5p'] ** 2 + S['parallax_sys_err'] ** 2)


def test_dr4_model_gate(monkeypatch):
    from bp3m import gaia_model as GM
    _rel(monkeypatch, 'dr4', interim=False)
    d = GM.current()                                              # 12-09: the DR4 default is d4k
    assert d.is_d4k and d.spec == GM.DR4_D4K and d.is_default and GM.GaiaModel.parse('release=dr4') == d
    _rel(monkeypatch, 'dr4')
    m = GM.current()
    assert m.release == 'dr4' and m.zp == 'tpb' and m.cov == 'as_given' and m.floor == 'none' and m.inflate_factor == 1.165
    assert m.spec == 'release=dr4;cov=as_given;floor=none;zp=tpb;inflate=1.165' and not m.is_default and not m.is_d4k
    assert GM.GaiaModel.parse(m.spec) == m
    for bad in ('release=dr4;zp=l21;inflate=1.165', 'release=dr4;cov=fab_scalar;inflate=1.165',
                'release=dr4;floor=diag;inflate=1.165', 'release=dr4;floor=modes;modes=x.npz;inflate=1.165', 'release=dr4;zp=tpb'):
        with pytest.raises(ValueError):
            GM.GaiaModel.parse(bad)
    for bad in ('zp=tpb', 'cov=as_given;inflate=1.2'):
        with pytest.raises(ValueError):
            GM.GaiaModel.parse(bad)
    # a DR3 model in a DR4 run (and the reverse) is a hard error
    with pytest.raises(SystemExit):
        GM.set_current('cov=fab_scalar;floor=diag;zp=l21')
    monkeypatch.setenv('BP3M_GAIA_MODEL', 'cov=fab_scalar;floor=diag;zp=l21')
    with pytest.raises(SystemExit):
        GM.current()
    monkeypatch.setenv('BP3M_GAIA_RELEASE', 'dr3')
    monkeypatch.setenv('BP3M_GAIA_MODEL', GM.DR4_INTERIM)
    with pytest.raises(SystemExit):
        GM.current()


def test_dr4_inflation_only(monkeypatch):
    from bp3m import gaia_model as GM
    _rel(monkeypatch, 'dr4')
    rng = np.random.default_rng(1)
    A = rng.normal(size=(3, 5, 5)); C = A @ A.transpose(0, 2, 1)
    out = GM.inflate(C.copy(), is_6p=np.ones(3, bool), is_5p=np.zeros(3, bool))
    assert np.allclose(out, C * 1.165 ** 2)                       # no floor, no type multiplier, correlations unchanged
    s1, s2 = GM.inflate_pm_sigma(np.array([0.1, 0.2]), np.array([0.3, np.nan]), np.array([True, False]),
                                 np.array([True, False]))
    assert np.allclose(s1, [0.1 * 1.165, 0.2]) and np.isclose(s2[0], 0.3 * 1.165)


def _raw(n6=5, n2=2):
    sid = (np.arange(1, n6 + n2 + 1, dtype=np.int64) * 128 + 4_000_000_000_000_000_000)
    df = pd.DataFrame({'source_id': sid, 'astro_pipeline': 3, 'quality_flag': 0,
                       'astrometric_params': [95] * n6 + [3] * n2, 'ref_epoch': 2017.5,
                       'parallax': [0.5] * n6 + [np.nan] * n2, 'tentative_parallax_bias': [-0.05] * n6 + [np.nan] * n2,
                       'ruwe': [1.0] * (n6 - 1) + [2.0] + [1.1] * n2, 'gmag': 18.0, 'unreliable_astrometry': False,
                       'phot_g_mean_flux': 1000.0, 'phot_g_mean_flux_error': 1.0, 'phot_bp_mean_flux': 400.0,
                       'phot_bp_mean_flux_error': 2.0, 'phot_rp_mean_flux': 800.0, 'phot_rp_mean_flux_error': 2.0,
                       'phot_bp_n_obs': 20, 'phot_rp_n_obs': 20, 'phot_bp_n_blended_transits': 2, 'phot_rp_n_blended_transits': 2})
    return df


def test_dr4_select_rules():
    from bp3m.pipeline.download_gaia import dr4_select
    raw = _raw()
    extra = raw.iloc[:3].copy()
    extra['source_id'] = extra['source_id'] + 1                  # non-AGIS ids (odd: SEAPipe components)
    extra['astro_pipeline'] = [2, 7, 8]
    q = raw.iloc[:1].copy(); q['source_id'] += 128 * 1000; q['quality_flag'] = 5
    z = raw.iloc[:1].copy(); z['source_id'] += 128 * 2000; z['phot_bp_n_obs'] = 0; z['phot_rp_n_obs'] = 0
    z['phot_bp_mean_flux'] = 0.0
    df, st = dr4_select(pd.concat([raw, extra, q, z], ignore_index=True))
    assert st['dropped_not_agis'] == 3 and st['dropped_agis_quality_flag_nonzero'] == 1
    assert st['n_selected'] == 8 and st['n_6p'] == 6 and st['n_2p'] == 2
    assert df['clean_label'].sum() == 7                           # the ruwe = 2 row is flagged, not dropped
    assert (df['gaia_release'] == 'dr4').all() and df['source_id'].is_monotonic_increasing
    assert 'phot_bp_rp_excess_factor' not in df.columns and np.isclose(df['phot_bp_rp_flux_ratio_dr4'].iloc[0], 1.2)
    zr = df[df['phot_bp_n_obs'] == 0].iloc[0]
    assert np.isnan(zr['beta']) and np.isnan(zr['bpmag_error'])  # zero flux / counts: NaN, never a division error
    bad = _raw(); bad.loc[0, 'source_id'] += 1
    with pytest.raises(RuntimeError, match='multiples of 128'):
        dr4_select(bad)
    bad = _raw(); bad.loc[0, 'tentative_parallax_bias'] = np.nan
    with pytest.raises(RuntimeError, match='tentative_parallax_bias'):
        dr4_select(bad)
    bad = _raw(); bad.loc[0, 'ref_epoch'] = 2016.0
    with pytest.raises(RuntimeError, match='ref_epoch'):
        dr4_select(bad)


def _write_dr4_table(tmp_path, stamped=True):
    from bp3m import gaia_release as GR
    from bp3m.pipeline.download_gaia import dr4_select
    df, _ = dr4_select(_raw())
    p = tmp_path / 'F_ra1.0000_dec+1.0000_w0.1000_h0.1000_G0.0_gaia.csv'
    df.to_csv(p, index=False)
    if stamped:
        p.with_suffix('.query.json').write_text(json.dumps(GR.stamp({'adql': 'x'}, 'dr4')))
    return p


def test_tpb_copy_and_stamps(monkeypatch, tmp_path):
    from bp3m import gaia_release as GR
    from bp3m.gaia_zp import build_copy_tpb, zp_of
    _rel(monkeypatch, 'dr4')
    p = _write_dr4_table(tmp_path)
    c = build_copy_tpb(p)
    assert c.parent.name == 'corrected' and c.name.endswith('_gaiacorr_tpb.csv') and zp_of(c) == 'tpb'
    d = pd.read_csv(c, dtype={'source_id': np.int64})
    six = d['astrometric_params'] == 95
    assert np.allclose(d.loc[six, 'parallax'], 0.55) and d.loc[~six, 'parallax'].isna().all()
    assert GR.sidecar_release(c) == 'dr4'
    GR.check_stamp(c, rel='dr4', df=d)
    with pytest.raises(SystemExit):
        GR.check_stamp(c, rel='dr3')                              # a DR3 run refuses DR4 files
    assert build_copy_tpb(p) == c                                 # reused (same source md5)
    (tmp_path / 'u').mkdir()
    q = _write_dr4_table(tmp_path / 'u', stamped=False)
    with pytest.raises(SystemExit):
        build_copy_tpb(q)                                         # unstamped = legacy DR3: refused for DR4
    legacy = tmp_path / 'legacy_gaia.csv'; pd.DataFrame({'source_id': [1]}).to_csv(legacy, index=False)
    GR.check_stamp(legacy, rel='dr3')
    with pytest.raises(SystemExit):
        GR.check_stamp(legacy, rel='dr4')


def test_zp_consistency_dr4(monkeypatch, tmp_path):
    from bp3m import gaia_model as GM
    from bp3m.gaia_zp import build_copy_tpb
    _rel(monkeypatch, 'dr4')
    with pytest.raises(SystemExit):
        GM.check_zp_consistency()                                 # no tpb copy in use
    p = _write_dr4_table(tmp_path)
    GM.set_override_files([build_copy_tpb(p)])
    GM.check_zp_consistency()
    prov = GM.provenance()
    assert prov['gaia_release'] == 'dr4' and prov['gaia_model'].startswith('release=dr4')
    assert 'PROVISIONAL' in prov['gaia_quality_rule'] and prov['gaia_provisional']


def test_dr3_query_and_aberration_unchanged():
    """The DR3 download query and the DR3 aberration are byte-identical to the 973b634 code."""
    from bp3m.pipeline.download_gaia import _build_query, _cache_stem
    q = _build_query('gaiadr3.gaia_source', 10.0, -20.0, 0.3, 0.2)
    assert q.startswith('SELECT source_id , l, b, ra, ra_error') and 'FROM gaiadr3.gaia_source WHERE CONTAINS' in q
    assert 'phot_bp_rp_excess_factor' in q and 'astrometric_excess_noise_sig' in q
    assert _cache_stem('F', 1, 2, 0.1, 0.2, 0.0, None) == 'F_ra1.0000_dec+2.0000_w0.1000_h0.2000_G0.0_gaia'
    from bp3m.pipeline.secular_aberration import secular_aberration_pm
    a, d = secular_aberration_pm(np.array([10.0]), np.array([-20.0]))
    a_gc, d_gc = np.deg2rad(266.40499), np.deg2rad(-28.93617); ra, de = np.deg2rad(10.0), np.deg2rad(-20.0)
    assert np.isclose(a[0], 5.05 * np.cos(d_gc) * np.sin(a_gc - ra))
    assert np.isclose(d[0], 5.05 * (-np.sin(de) * np.cos(d_gc) * np.cos(a_gc - ra) + np.cos(de) * np.sin(d_gc)))
    a4, _ = secular_aberration_pm(np.array([268.5 + 180.0]), np.array([32.2]), 5.83, 268.5, -32.2)
    assert abs(a4[0]) < 1e-9                                      # antapex: no apparent motion


def test_dr4_query_shape():
    from bp3m.pipeline.download_gaia import _build_query_dr4, _count_query
    q = _build_query_dr4(10.0, -20.0, 0.3, 0.2)
    assert 'FROM gaiadr4.all_source_astrometry AS a LEFT OUTER JOIN gaiadr4.all_source_photometry AS p' in q
    assert 'a.astrometric_params AS astrometric_params_solved' in q and '/' not in q.split(' FROM ')[0]  # no ADQL division
    assert _count_query(q).startswith('SELECT COUNT(*) AS n_rows FROM gaiadr4.all_source_astrometry')


def test_xmatch_key_carries_release(monkeypatch, tmp_path):
    from bp3m.pipeline.cross_match import xmatch_params, _params_match
    from bp3m import match_files as MF
    _rel(monkeypatch, 'dr3')
    p3 = xmatch_params(verbose=False)[0]
    assert 'gaia_release' not in p3                               # DR3 keys / names unchanged
    _rel(monkeypatch, 'dr4')
    p4 = xmatch_params(verbose=False)[0]
    assert p4['gaia_release'] == 'dr4' and MF.run_key(p4) != MF.run_key(p3)
    assert p4['gaia_catalog_dir'] == 'Gaia_dr4' and 'gaia_catalog_dir' not in p3  # 12-02 fix: DR4 key != the bad 3b33aaaf files
    assert MF.run_key(p4) != MF.run_key({k: v for k, v in p4.items() if k != 'gaia_catalog_dir'})
    assert not _params_match(p3, p4)                              # a legacy (DR3) status is never adopted on DR4
    MF.clear()
    with pytest.raises(SystemExit):
        MF.path(tmp_path, 'matched')                              # unkeyed DR3 names refused on DR4
    MF.set_legacy(True)
    with pytest.raises(SystemExit):
        MF.path(tmp_path, 'matched')
    MF.clear()
    cfg = tmp_path / 'run_config.json'; cfg.write_text(json.dumps({'match_files': {'images': {}}}))
    with pytest.raises(SystemExit):
        MF.use_recorded(cfg)                                      # a pre-12-02 (DR3) alignment record
    cfg.write_text(json.dumps({'gaia_release': 'dr4', 'match_files': {'images': {}}}))
    assert MF.use_recorded(cfg)
    MF.clear()
    _rel(monkeypatch, 'dr3')
    assert MF.path(tmp_path, 'matched') == tmp_path / 'matched_gaia.csv'


def test_hst_gaia_cross_match_reads_release_folder(monkeypatch, tmp_path):
    """12-02 bug: gaia_cross_match.load_gaia_data / validator._load_gaia_phot hard-coded <field>/Gaia, so the Leo I DR4
    run's keyed (gaia_release=dr4) match files were built from the DR3 catalogue.  Each release must read its own folder,
    and a catalogue of the wrong release in it is a hard error."""
    from bp3m import gaia_release as GR
    from gaia_cross_match.cross_match import load_gaia_data
    from gaia_cross_match.validator import _load_gaia_phot
    cols = dict(ra=[10.0], dec=[20.0], pmra=[0.1], pmdec=[0.2], parallax=[0.3], gmag=[19.0],
                phot_bp_mean_mag=[19.5], phot_rp_mean_mag=[18.5])
    for sub, sid, rel in (('Gaia', 1 << 7, 'dr3'), ('Gaia_dr4', 2 << 7, 'dr4')):
        d = tmp_path / 'F' / sub; d.mkdir(parents=True)
        p = d / 'F_box_G0.0_gaia.csv'
        extra = dict(tentative_parallax_bias=[0.02]) if rel == 'dr4' else {}
        pd.DataFrame(dict(source_id=[sid], ref_epoch=[GR.get(rel).ref_epoch], **cols, **extra)).to_csv(p, index=False)
        if rel == 'dr4':
            p.with_suffix('.query.json').write_text(json.dumps(GR.stamp({'adql': 'x'}, 'dr4')))
            from tests.dr4_q0_testutil import q0_ready
            q0_ready(p)                                   # 12-03: DR4 reads need the q0 inputs + sidecar
    for rel, sid in (('dr3', 1 << 7), ('dr4', 2 << 7)):
        _rel(monkeypatch, rel)
        df = load_gaia_data('F', str(tmp_path))
        import gaia_cross_match.cross_match as _cm; assert df is not None and list(df['source_id']) == [sid], (rel, _cm.__file__, load_gaia_data.__module__, None if df is None else list(df['source_id']))
        ph = _load_gaia_phot(str(tmp_path), 'F')
        assert ph is not None and list(ph.index) == [sid], (rel, None if ph is None else list(ph.index))
    # an unstamped (= DR3) catalogue in the DR4 folder is refused
    (tmp_path / 'F' / 'Gaia_dr4' / 'F_box_G0.0_gaia.query.json').unlink()
    _rel(monkeypatch, 'dr4')
    with pytest.raises(SystemExit):
        load_gaia_data('F', str(tmp_path))
    with pytest.raises(SystemExit):
        _load_gaia_phot(str(tmp_path), 'F')
