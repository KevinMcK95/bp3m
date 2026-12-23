"""Gaia DR4 quality rule q0 (spec SPEC_BP3M_DR4_QUALITY_q0.md, pop_fit session 12-03) and the DR4 input manifest.

  * vendored package sha256 + q0 parity on test_table_q0.parquet (0 mismatches), through the vendored module AND bp3m.gaia_quality
  * manifest: the frozen cone SELECT equals the 12-02 strings (cone caches stay valid); every q0 input + every upstream pop-fit
    manifest column is either a cone column or a sidecar column
  * DR3 path bit-identical (read_gaia_csv == pd.read_csv; solver trust rule unchanged)
  * DR4: missing sidecar = hard error naming the backfill command; 2p rows kept (cross-match load, solver trust); 2p_flagged never ref_ok
  * real-data checks (skipped without the mirror / reference): fresh local DR4 download of a small cone carries every manifest
    column; n10 / n10_56 equal the reference script count_n10_dr4.py on one cone
  * repo-wide guard: no RUWE comparison / clean_label / trust rule on DR4 paths outside bp3m/gaia_quality (DR3 allow-list)
"""
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from bp3m import gaia_quality as GQ            # noqa: E402
from bp3m import gaia_dr4_inputs as GI         # noqa: E402

PKG = GQ.PKG_DIR
DR4_ROOT = Path(os.environ.get('GAIA_DR4_ROOT', '/bootes_raid6/users/kmckinnon/gaia_dr4'))
REF_N10 = Path('/bootes_raid6/users/kmckinnon/bp3m/pop_fit_review/dr4_online/systematics_dr4/count_n10_dr4.py')
LEO = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/GaiaHub_results/Leo_I/Gaia_dr4')


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ── vendored package ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_package_sha256():
    sums = {}
    for line in (PKG / 'SHA256SUMS').read_text().splitlines():
        if line.strip():
            h, name = line.split()
            sums[name.lstrip('*')] = h
    for name, h in GQ.PKG_SHA256.items():
        assert _sha(PKG / name) == h, name
        assert sums.get(name) == h, name
    assert _sha(PKG / 'gaia_inputs_q0.json') == GI.UPSTREAM_SHA256
    GQ.verify_package()


def _table():
    T = pd.read_parquet(PKG / 'test_table_q0.parquet')
    assert T.source_id.dtype == np.int64 and (T.source_id % 128 == 0).all()
    return T


def _compare(o, T):
    bad = {}
    for k, v in o.items():
        e = T['exp_' + k].to_numpy()
        ok = (np.isclose(v, e, rtol=1e-9, atol=1e-9, equal_nan=True) if k == 'z_cstar'
              else np.asarray(v).astype(str) == e.astype(str))
        bad[k] = int((~ok).sum())
    return bad


def test_q0_parity_vendored_module():
    T = _table()
    o = GQ.module().quality_dr4(T, is_qso=T.is_qso.to_numpy())
    bad = _compare(o, T)
    assert sum(bad.values()) == 0, bad
    assert len(T) == 34257


def test_q0_parity_through_bp3m_column_names():
    """bp3m.gaia_quality.compute on the table renamed to BP3M cone names (INPUT_MAP) reproduces every expected output."""
    T = _table()
    ren = {k: v for k, v in GQ.INPUT_MAP.items() if k != v}
    C = T.rename(columns=ren)
    o = GQ.compute(C, is_qso=T.is_qso.to_numpy())
    bad = _compare(o, T)
    assert sum(bad.values()) == 0, bad
    A = GQ.annotate(C, is_qso=T.is_qso.to_numpy())
    assert (A.clean_label.to_numpy() == A.q0_clean.to_numpy()).all()
    s = A.q0_sol.astype(str)
    assert A.loc[s == '2p', 'q0_ref_ok'].all() and not A.loc[s == '2p', 'q0_clean'].any()
    assert not A.loc[s == '2p_flagged', 'q0_ref_ok'].any()
    assert not A.loc[T.is_qso.to_numpy(bool), 'q0_clean'].any()


def test_no_ruwe_input():
    assert 'ruwe' not in GQ.INPUT_MAP and 'ruwe' not in GQ.INPUT_COLS
    src = (PKG / 'gaia_dr4_quality.py').read_text()
    assert not re.search(r"['\"]ruwe['\"]", src, re.I)          # never read as a column (the docstring says "No RUWE")


# ── manifest ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────
LEGACY_1202 = {
    'astrometry': (
        "a.source_id, a.ref_epoch, a.ra, a.ra_error, a.dec, a.dec_error, a.parallax, a.parallax_error, "
        "a.pmra, a.pmra_error, a.pmdec, a.pmdec_error, "
        "a.ra_dec_corr, a.ra_parallax_corr, a.ra_pmra_corr, a.ra_pmdec_corr, a.dec_parallax_corr, a.dec_pmra_corr, "
        "a.dec_pmdec_corr, a.parallax_pmra_corr, a.parallax_pmdec_corr, a.pmra_pmdec_corr, "
        "a.pseudocolour, a.pseudocolour_error, a.ra_pseudocolour_corr, a.dec_pseudocolour_corr, a.parallax_pseudocolour_corr, "
        "a.pmra_pseudocolour_corr, a.pmdec_pseudocolour_corr, a.nu_eff_used_in_astrometry, "
        "a.l, a.b, a.ecl_lat, "
        "a.astro_pipeline, a.quality_flag, a.astrometric_params, a.astrometric_params AS astrometric_params_solved, "
        "a.unreliable_astrometry, a.spurious_class, a.duplicated_source, a.blended, a.astrometric_primary_flag, "
        "a.tentative_parallax_bias, a.ruwe, a.astrometric_gof_al, a.astrometric_chi2_al, a.astrometric_excess_noise, "
        "a.astrometric_sigma5d_max, a.astrometric_n_obs_al, a.astrometric_n_good_obs_al, a.astrometric_matched_transits, "
        "a.visibility_periods_used, a.matched_transits, a.blended_transits, a.mean_parallax_factor_al, "
        "a.ipd_gof_harmonic_amplitude, a.ipd_frac_multi_peak, a.ipd_frac_odd_win, a.ipd_frac_high_gof, "
        "a.raw_g_mean_mag, a.sea_env_flag, a.in_gaia_source"),
    'photometry': (
        "p.phot_g_mean_flux, p.phot_g_mean_flux_error, p.phot_bp_mean_flux, p.phot_bp_mean_flux_error, "
        "p.phot_rp_mean_flux, p.phot_rp_mean_flux_error, "
        "p.phot_g_mean_mag AS gmag, p.phot_bp_mean_mag AS bpmag, p.phot_rp_mean_mag AS rpmag, p.bp_rp, "
        "p.phot_bp_n_blended_transits, p.phot_rp_n_blended_transits, "
        "p.phot_bp_n_contaminated_transits, p.phot_rp_n_contaminated_transits, p.phot_g_n_obs, p.phot_bp_n_obs, p.phot_rp_n_obs, "
        "p.unreliable_g, p.unreliable_bp, p.unreliable_rp, p.nu_eff, p.nu_eff_error"),
    'flags': "f.non_single_star, f.in_qso_candidates, f.in_galaxy_candidates, f.phot_variable_flag",
    'dsc': "g.classprob_dsc_combmod_quasar, g.classprob_dsc_combmod_galaxy, g.classprob_dsc_combmod_star",
}


@pytest.mark.parametrize('group', sorted(LEGACY_1202))
def test_cone_select_frozen(group):
    assert GI.select_sql(group) == LEGACY_1202[group]


def test_download_gaia_uses_manifest():
    from bp3m.pipeline import download_gaia as DG
    assert DG._DR4_ASTROMETRY_COLS == LEGACY_1202['astrometry']
    assert DG._DR4_PHOTOMETRY_COLS == LEGACY_1202['photometry']
    assert DG._DR4_FLAGS_COLS == LEGACY_1202['flags']
    assert DG._DR4_DSC_COLS == LEGACY_1202['dsc']


def test_manifest_covers_q0_inputs_and_upstream():
    m = GI.manifest()
    cone = {e['column'] for e in m['cone']}
    side = set(GI.sidecar_columns())
    for c in GQ.INPUT_MAP.values():
        assert c in cone or c in side, c
    assert set(GI.DERIVED_COLS) <= side
    up = json.loads((PKG / 'gaia_inputs_q0.json').read_text())
    n = {t.split(' ')[0]: len(v) for t, v in up['tables'].items()}
    assert n == {'AllSourceAstrometry': 67, 'AllSourcePhotometry': 23, 'AllSourceFlags': 5, 'GaiaSource': 9}, n
    srcs = {(e['table'], e['source_column']) for e in m['cone']}
    for t, cols in up['tables'].items():
        t = t.split(' ')[0]
        for c in cols:
            c = c if isinstance(c, str) else c['column']
            covered = c in {sc for _, sc in srcs} or c in side or c in cone
            assert covered, f'{t}.{c} not stored'
    assert 'ruwe' not in m.get('q0_inputs', [])


# ── DR3 path bit-identical ────────────────────────────────────────────────────────────────────────────────────────────────────
def _dr3_csv(tmp_path):
    rng = np.random.default_rng(1)
    n = 50
    df = pd.DataFrame({'source_id': (rng.integers(1, 2**40, n) * 128).astype(np.int64), 'ra': rng.uniform(0, 1, n),
                       'dec': rng.uniform(0, 1, n), 'pmra': rng.normal(0, 1, n), 'ruwe': rng.uniform(0.8, 2.0, n),
                       'clean_label': rng.integers(0, 2, n).astype(bool)})
    p = tmp_path / 'X_ra0.5_dec0.5_w1_h1_G0.0_gaia.csv'
    df.to_csv(p, index=False)
    return p


def test_dr3_read_identical(tmp_path):
    p = _dr3_csv(tmp_path)
    for uc in (None, ['source_id', 'ra', 'ruwe']):
        a = GQ.read_gaia_csv(p, usecols=uc, dtype={'source_id': np.int64})
        b = pd.read_csv(p, usecols=uc, dtype={'source_id': np.int64})
        pd.testing.assert_frame_equal(a, b)
    assert 'q0_ref_ok' not in GQ.read_gaia_csv(p).columns


def test_dr3_reference_domain_untouched_and_solver_rule_text():
    """DR3 solver trust is the frozen RUWE / AEN rule (source check: the DR3 branch is still present verbatim)."""
    src = (REPO / 'bp3m' / 'solver.py').read_text()
    assert 'self.gaia_trustworthy = np.isnan(ruwe) | (ruwe <= 1.4)' in src


# ── DR4 behaviour ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
def _dr4_cone(tmp_path):
    T = _table()
    ren = {k: v for k, v in GQ.INPUT_MAP.items() if k != v}
    C = T.rename(columns=ren).iloc[:400].copy()
    C['gaia_release'] = 'dr4'
    C['in_gaia_source'] = True
    C['ra'] = np.linspace(10, 10.1, len(C)); C['dec'] = 20.0
    for c in ('pmra', 'pmdec', 'parallax'):
        C[c] = np.where(C.astrometric_params.to_numpy() == 95, 1.0, np.nan)
    C['ruwe'] = 9.9                                   # q0 must ignore RUWE entirely
    C['clean_label'] = True                           # legacy RUWE column of the cone: replaced by q0_clean on read
    C['ref_epoch'] = 2017.5
    keep = (C.quality_flag.to_numpy() == 0) & (C.astro_pipeline.to_numpy() == 3)
    cone = tmp_path / 'Y_ra10.05_dec20_w0.2_h0.1_G0.0_gaia.csv'
    C2 = C[keep].drop(columns=['phot_proc_flag'] + [c for c in C.columns if c.startswith('exp_') or c == 'is_qso'])
    C2.to_csv(cone, index=False)
    (tmp_path / (cone.name + '.json')).write_text(json.dumps({'gaia_release': 'dr4'}))
    return cone, C, keep


def test_dr4_missing_sidecar_is_hard_error(tmp_path, monkeypatch):
    cone, _, _ = _dr4_cone(tmp_path)
    monkeypatch.setattr(GQ, 'path_release', lambda p: 'dr4')
    with pytest.raises(SystemExit) as e:
        GQ.read_gaia_csv(cone)
    assert 'python -m bp3m.gaia_dr4_inputs backfill' in str(e.value)


def test_dr4_reads_keep_2p_and_trust_is_ref_ok(tmp_path, monkeypatch):
    """With a sidecar: 2p rows (no colour) survive the read, ref_ok is the trust rule, 2p_flagged never ref_ok, RUWE ignored."""
    cone, C, keep = _dr4_cone(tmp_path)
    monkeypatch.setattr(GQ, 'path_release', lambda p: 'dr4')
    sc = C[['source_id', 'phot_proc_flag']].copy()
    for c in GI.sidecar_columns():
        if c not in sc.columns:
            sc[c] = 0 if c in ('n10', 'n10_56') else np.nan
    sc['gaia_crf_source'] = False
    two_pf = C[~keep & (C.astrometric_params.to_numpy() == 3) & (C.quality_flag.to_numpy() != 0)]
    t2 = pd.read_csv(cone, nrows=0)
    t2 = pd.concat([t2, two_pf[[c for c in t2.columns if c in two_pf.columns]]], ignore_index=True)
    monkeypatch.setattr(GI, 'load_sidecar', lambda cone_, md5=None: (sc, t2, {}))
    df = GQ.read_gaia_csv(cone)
    n_keep = int(keep.sum())
    assert len(df) == n_keep + len(two_pf)
    s = df.q0_sol.astype(str)
    assert (s == '2p').sum() > 0 and df.loc[s == '2p', 'q0_ref_ok'].all()
    assert len(two_pf) == 0 or not df.loc[s == '2p_flagged', 'q0_ref_ok'].any()
    assert (df.clean_label == df.q0_clean).all()
    # solver-side trust on DR4 = reference domain = ~dropped = ref_ok (no RUWE although every ruwe = 9.9)
    from bp3m import gaia_model as GMd
    out = GMd.apply_reference_domain(df.copy()) if 'apply_reference_domain' in dir(GMd) else None
    if out is not None:
        res = out[0] if isinstance(out, tuple) else out
        assert (~res.gaia_astrometry_dropped.to_numpy(bool) == df.q0_ref_ok.to_numpy(bool)).all()
    # cross-match seed mask keeps 2p
    assert GQ.seed_mask(df)[(s == '2p').to_numpy()].all()
    cal = GQ.calibrator_mask(df)
    assert not cal[(s != 'full').to_numpy()].any()


def test_require_dr4_epoch():
    GQ.require_dr4_epoch(pd.DataFrame({'ref_epoch': [2017.5, 2017.5]}))
    with pytest.raises(SystemExit):
        GQ.require_dr4_epoch(pd.DataFrame({'ref_epoch': [2016.0, 2017.5]}))


# ── real data (mirror / reference script) ────────────────────────────────────────────────────────────────────────────────────
needs_mirror = pytest.mark.skipif(not (DR4_ROOT / 'GaiaSource').exists(), reason='no local DR4 mirror')


@needs_mirror
def test_fresh_local_download_has_manifest_columns(tmp_path, monkeypatch):
    """Fresh local DR4 download of a small cone (Leo I centre, 1.2' box): cone + sidecar carry every manifest column, q0 annotated."""
    monkeypatch.setenv('BP3M_GAIA_RELEASE', 'dr4')
    monkeypatch.setenv('GAIA_DR4_ROOT', str(DR4_ROOT))
    from bp3m.pipeline import download_gaia as DG
    df = DG.download_gaia(152.1146, 12.3065, 0.02, 0.02, tmp_path, 'T_q0', gaia_release='dr4', quiet=True)
    cones = sorted(tmp_path.rglob('*_G0.0_gaia.csv'))
    assert len(cones) == 1, cones
    hdr = set(pd.read_csv(cones[0], nrows=0).columns)
    m = GI.manifest()
    for c in [e['column'] for e in m['cone']]:
        assert c in hdr, c
    for c in GI.sidecar_columns():
        assert c in df.columns, c
    assert {'n10', 'n10_56', 'q0_sol', 'q0_ref_ok', 'q0_clean', 'phot_class', 'z_cstar'} <= set(df.columns)
    assert df.source_id.dtype == np.int64 and (df.source_id % 128 == 0).all()
    p = GI.sidecar_paths(cones[0])
    assert all(Path(x).exists() for x in p.values()), p
    meta = json.loads(Path(p['meta']).read_text())
    assert meta['manifest_sha256'] == GI.manifest_sha256()


@needs_mirror
@pytest.mark.skipif(not REF_N10.exists(), reason='reference count_n10_dr4.py absent')
def test_crowding_matches_reference_on_leo_i(tmp_path):
    """n10 / n10_56 of bp3m.gaia_dr4_crowding == the pop_fit reference script (run as a subprocess oracle) on 600 Leo I stars."""
    cones = sorted(LEO.glob('*_G0.0_gaia.csv'))
    if not cones:
        pytest.skip('no Leo I DR4 cone')
    from bp3m import gaia_dr4_crowding as CR
    C = pd.read_csv(cones[0], usecols=['source_id', 'ra', 'dec'], dtype={'source_id': np.int64})
    C = C.iloc[np.linspace(0, len(C) - 1, 600).astype(int)].reset_index(drop=True)
    fin, fout = tmp_path / 'in.parquet', tmp_path / 'out.parquet'
    C.to_parquet(fin, index=False)
    env = dict(os.environ, GAIA_DR4_ROOT=str(DR4_ROOT))
    env.pop('PYTHONPATH', None)
    r = subprocess.run([sys.executable, str(REF_N10), str(fin), str(fout), '--procs', '2'], env=env, capture_output=True, text=True,
                       timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    ref = pd.read_parquet(fout).set_index('source_id').reindex(C.source_id)
    mine, _, _ = CR.counts(C.source_id, C.ra, C.dec)
    assert (ref['n10'].to_numpy() == mine.n10.to_numpy()).all()
    assert (ref['n10_56'].to_numpy() == mine.n10_56.to_numpy()).all()


# ── repo-wide guard ──────────────────────────────────────────────────────────────────────────────────────────────────────────
RUWE_CMP = re.compile(r"\bruwe\b.{0,40}?[<>]=?\s*\d|\d\s*[<>]=?.{0,12}\bruwe\b|RUWE_MAX", re.I)
CLEAN_LABEL = re.compile(r"\bclean_label\b")
# DR3-only code (frozen definition) and comment / docstring references; each entry = (file, substring of the allowed line)
ALLOW = {
    'bp3m/gaia_quality.py': None, 'bp3m/gaia_dr4_inputs.py': None,             # the one DR4 place
    'bp3m/pipeline/catalog_utils.py': None,                                    # DR3 apply_quality_flags (frozen)
    'bp3m/gaia_corrected.py': None, 'bp3m/gaia_sys/prep.py': None,             # DR3 kernel builds (refuse DR4 tables)
    'bp3m/gaia_modes.py': None, 'bp3m/qso_allsky.py': None,                    # DR3 QSO TAP queries (DR4 QSO rule = open gap)
    'bp3m/gaia_release.py': None,                                              # LEGACY constant + DR3 run_config text
    'bp3m/pipeline/download_gaia.py': None,                                    # DR3 flags + frozen DR4 cache text (legacy col)
    'bp3m/gaia_d4k.py': ['n10 > 137, star RUWE'],                              # module docstring prose, not a rule (12-23)
    'bp3m/gaia_store.py': ["['clean_label'] * ('clean_label' in keep)"],       # column pass-through, not a rule (12-23)
    'bp3m/solver.py': ['ruwe <= 1.4', 'lost to ruwe/q_hst/resid filter'],     # DR3 branch of _cache_gaia; a log message
    'bp3m/gaia_sys/gaia_v3.py': None,                                          # DR3 v3 kernel (RUWE is a kernel covariate)
    'bp3m/pipeline/run_pop_fit_v2.py': ["df['ruwe'].to_numpy(float) > 1.4", 'sources with RUWE > 1.4'],  # DR3 else-branch of q0_ref_ok
    'gaia_cross_match/cross_match.py': ['clean_label', 'ruwe <= 1.4', 'RUWE'], # DR3 fall-through after gq.seed_mask
    'ground_to_gaia_xmatch/gaia_field.py': None,                               # DR3 fall-through after gq.seed_mask
    'ground_to_gaia_xmatch/align/solver.py': ['ruwe <= 1.4'],                  # DR3 branch after gq.ref_ok
    'ground_to_gaia_xmatch/discovery.py': None, 'ground_to_gaia_xmatch/instruments/base.py': None,
    'ground_to_gaia_xmatch/instruments/cfht.py': None, 'ground_to_gaia_xmatch/instruments/lsst.py': None,  # docstrings
}
SCAN = ['bp3m', 'gaia_cross_match', 'ground_to_gaia_xmatch']


def test_repo_guard_no_dr4_ruwe_or_clean_label_rules():
    bad = []
    for d in SCAN:
        for p in sorted((REPO / d).rglob('*.py')):
            rel = str(p.relative_to(REPO))
            if '/data/' in rel or rel.startswith('bp3m/notebooks'):
                continue
            for i, line in enumerate(p.read_text(errors='replace').splitlines(), 1):
                code = line.split('#', 1)[0]
                if not (RUWE_CMP.search(code) or CLEAN_LABEL.search(code)):
                    continue
                if rel in ALLOW and (ALLOW[rel] is None or any(a in line for a in ALLOW[rel])):
                    continue
                bad.append(f'{rel}:{i}: {line.strip()[:120]}')
    assert not bad, 'RUWE / clean_label rule outside bp3m.gaia_quality (add q0 or allow-list a DR3 line):\n' + '\n'.join(bad)


def test_dr4_consumers_import_the_one_module():
    """Every DR4 consumer reaches bp3m.gaia_quality (consistency table of the 12-03 report)."""
    users = ['bp3m/pipeline/download_gaia.py', 'bp3m/data_loader_flc.py', 'bp3m/pipeline/data_loader_master.py',
             'bp3m/pipeline/telescopes.py', 'bp3m/pipeline/gaia_only.py', 'bp3m/pipeline/ground_join.py', 'bp3m/gaia_model.py',
             'bp3m/pipeline/run_pop_fit_v2.py', 'bp3m/pipeline/euclid_store.py', 'bp3m/pipeline/euclid_anchor.py',
             'bp3m/pipeline/hst_catalog_crossmatch.py', 'gaia_cross_match/cross_match.py', 'ground_to_gaia_xmatch/gaia_field.py',
             'ground_to_gaia_xmatch/align/solver.py', 'ground_to_gaia_xmatch/instruments/lsst.py',
             'ground_to_gaia_xmatch/instruments/cfht.py']
    for u in users:
        s = (REPO / u).read_text()
        assert re.search(r'gaia_quality|gaia_dr4_inputs', s), u
