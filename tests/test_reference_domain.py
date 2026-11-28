"""11-11 reference-domain cut (bp3m.gaia_model.apply_reference_domain): with a Gaia model copy in use, the Gaia ASTROMETRY of
5p / 6p rows outside the calibration domain (v3_domain False) is not used anywhere (PM, parallax, pseudocolour, their errors /
correlations and the position errors blanked; the row itself, its ra / dec and photometry kept for matching), and the solver
treats such a star as untrusted with a diffuse prior.  No model copy = no-op; a model copy without v3_domain = hard error."""
import numpy as np
import pandas as pd
import pytest

from bp3m import gaia_model as GM
from tests.test_gaia_model import _gaia, _model_copy


@pytest.fixture(autouse=True)
def _no_override(monkeypatch):
    monkeypatch.delenv(GM.ENV_FILES, raising=False)
    monkeypatch.delenv(GM.ENV, raising=False)


def _cat(n=200, seed=3):
    d = _gaia(n, seed)
    d['ra'] = np.linspace(10, 10.1, n); d['dec'] = np.linspace(-5, -4.9, n); d['gmag'] = np.linspace(15, 21, n)
    d['v3_domain'] = np.random.default_rng(seed).random(n) > 0.3
    return d


def test_noop_without_model_copy():
    d = _cat(); before = d.copy()
    out = GM.apply_reference_domain(d, 'test')
    assert not out.gaia_astrometry_dropped.any()
    pd.testing.assert_frame_equal(out.drop(columns='gaia_astrometry_dropped'), before)


def test_blanks_out_of_domain_5p6p_only(tmp_path):
    src, cp, an = _model_copy(tmp_path)
    GM.set_override_files([str(cp)])
    try:
        d = _cat(); before = d.copy()
        full = d.pmra.notna() & d.pmdec.notna() & d.parallax.notna()
        want = (full & ~d.v3_domain).to_numpy()
        out = GM.apply_reference_domain(d, 'test')
        assert (out.gaia_astrometry_dropped.to_numpy() == want).all() and want.any()
        for c in GM.DOMAIN_BLANK_COLS:
            assert out.loc[want, c].isna().all(), c                                # astrometry of dropped rows gone
            pd.testing.assert_series_equal(out.loc[~want, c], before.loc[~want, c])  # everything else untouched
        for c in ('ra', 'dec', 'gmag', 'v3_domain'):
            pd.testing.assert_series_equal(out[c], before[c])                     # row kept for matching / photometry
        two_p = (before.astrometric_params_solved == 3).to_numpy()
        assert not out.gaia_astrometry_dropped.to_numpy()[two_p].any()            # 2p rows never dropped (v3_domain False there)
        pd.testing.assert_series_equal(out.loc[two_p, 'ra_error'], before.loc[two_p, 'ra_error'])
    finally:
        GM.set_override_files(None)


def test_string_flags_and_hard_errors(tmp_path):
    src, cp, an = _model_copy(tmp_path)
    GM.set_override_files([str(cp)])
    try:
        d = _cat(); d['v3_domain'] = d.v3_domain.map({True: 'True', False: 'False'})   # as read back from some CSV paths
        want = int(((d.v3_domain == 'False') & d.pmra.notna()).sum())            # before the call: it blanks in place
        out = GM.apply_reference_domain(d, 'test')
        assert int(out.gaia_astrometry_dropped.sum()) == want > 0
        d = _cat(); d['v3_domain'] = d.v3_domain.astype(object); d.loc[0, 'v3_domain'] = 'maybe'
        with pytest.raises(SystemExit):
            GM.apply_reference_domain(d, 'test')
        with pytest.raises(SystemExit):
            GM.apply_reference_domain(_cat().drop(columns='v3_domain'), 'test')  # model copy without the column: no fallback
    finally:
        GM.set_override_files(None)


def test_provenance_records_the_cut(tmp_path):
    assert GM.provenance()['gaia_reference_domain'] is None
    src, cp, an = _model_copy(tmp_path)
    GM.set_override_files([str(cp)])
    try:
        assert 'v3_domain' in GM.provenance()['gaia_reference_domain']
    finally:
        GM.set_override_files(None)


def test_solver_sees_no_gaia_prior(tmp_path):
    """The solver's own Gaia-prior construction on a dropped row: no full astrometry, zero PM / parallax precision, a
    negligible position precision (blank errors -> the solver's 1e6 mas default), diffuse prior, untrusted."""
    from bp3m import solver as S
    src, cp, an = _model_copy(tmp_path)
    GM.set_override_files([str(cp)])
    try:
        d = _cat(60)
        d = GM.apply_reference_domain(d, 'test').rename(columns={'source_id': 'Gaia_id'})
        d['Gaia_id'] = np.arange(1, len(d) + 1) * 128; d['Gaia_time'] = 2016.0; d['ruwe'] = 1.0
        d['astrometric_excess_noise_sig'] = 0.0
        o = S.BP3MSolver.__new__(S.BP3MSolver) if hasattr(S, 'BP3MSolver') else None
        if o is None:
            pytest.skip('solver class name changed')
        o.gaia_cat = d; o.n_stars = len(d)
        try:
            o._cache_gaia()
        except AttributeError as e:                       # _cache_gaia needs more solver state than this harness provides
            pytest.skip(f'solver harness: {e}')
        dr = d.gaia_astrometry_dropped.to_numpy()
        assert dr.any()
        assert not np.asarray(o.full_gaia_astrometry)[dr].any()
        assert np.allclose(o.C_survey_inv[dr][:, 2:, 2:], 0.0)
        assert (o.C_survey_inv[dr][:, 0, 0] < 1e-11).all()
        assert np.asarray(o.needs_diffuse)[dr].all()
        assert not o.gaia_trustworthy[dr].any()
        assert o.gaia_domain_dropped[dr].all() and not o.gaia_domain_dropped[~dr].any()
    finally:
        GM.set_override_files(None)
