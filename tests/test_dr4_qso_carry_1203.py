"""12-03 (user): the DR4 quasar rule (spec q0 §4) is used wherever QSOs are selected on DR4 (bp3m.gaia_quality.qso_mask_dr4), and
per-image matched Gaia tables carry the q0 columns + n10 / n10_56 / beta on DR4 (bp3m.gaia_quality.match_carry); DR3 unchanged."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from bp3m import gaia_quality as GQ            # noqa: E402


def _annotated(n=None):
    T = pd.read_parquet(GQ.PKG_DIR / 'test_table_q0.parquet')
    if n:
        T = T.iloc[:n].copy()
    ren = {k: v for k, v in GQ.INPUT_MAP.items() if k != v}
    C = T.rename(columns=ren)
    q = T.is_qso.to_numpy(bool)
    A = GQ.annotate(C, is_qso=q)
    A['gaia_release'] = 'dr4'
    A['gaia_crf_source'] = q
    return T, A, q


def test_qso_mask_dr4_is_spec_rule():
    T, A, q = _annotated()
    m = GQ.qso_mask_dr4(A)
    exp = q & (T.exp_sol.astype(str).to_numpy() == 'full') & T.exp_astrom_ok.to_numpy(bool)
    assert q.sum() > 300 and (m == exp).all()
    assert 0 < m.sum() < q.sum()                                     # the rule removes some CRF4 quasars
    # spec §4 directly from the inputs: full row & ipd_gof_harmonic_amplitude < 0.2 & astrometric_gof_al < 3 (no Eq. 44, no C*)
    full = T.exp_sol.astype(str).to_numpy() == 'full'
    direct = q & full & (T.ipd_gof_harmonic_amplitude.to_numpy(float) < 0.2) & (T.astrometric_gof_al.to_numpy(float) < 3)
    assert (m == direct).all()
    assert not A.loc[m, 'q0_clean'].any()


def test_qso_mask_dr4_hard_errors():
    T, A, q = _annotated(4000)
    with pytest.raises(SystemExit):
        GQ.qso_mask_dr4(A.drop(columns=['gaia_crf_source']))       # sidecar column missing
    with pytest.raises(SystemExit):
        GQ.qso_mask_dr4(A.drop(columns=['q0_astrom_ok']))
    B = GQ.annotate(A.drop(columns=[c for c in GQ.OUTPUT_COLS if c in A.columns]))   # annotated WITHOUT is_qso
    B['gaia_crf_source'] = q
    if (q & B.q0_clean.to_numpy(bool)).any():
        with pytest.raises(SystemExit):
            GQ.qso_mask_dr4(B)


def test_match_carry_dr3_empty_dr4_columns():
    D3 = pd.DataFrame({'source_id': np.arange(5, dtype=np.int64) * 128, 'ra': np.arange(5.0), 'ruwe': 1.0})
    assert GQ.match_carry(D3) == {}
    assert GQ.match_carry(D3.assign(gaia_release='dr3'), [0, 2]) == {}
    T, A, q = _annotated(200)
    with pytest.raises(SystemExit):                                  # DR4 without the sidecar / beta columns
        GQ.match_carry(A)
    A['n10'] = np.arange(len(A)); A['n10_56'] = np.arange(len(A)) // 2; A['beta'] = np.linspace(-1, 1, len(A))
    idx = np.array([5, 3, 150, 3])
    d = GQ.match_carry(A, idx)
    assert list(d) == GQ.MATCH_CARRY_COLS
    for c in GQ.MATCH_CARRY_COLS:
        assert len(d[c]) == len(idx)
        np.testing.assert_array_equal(d[c].astype(str), A[c].to_numpy()[idx].astype(str))
    assert set(GQ.MATCH_CARRY_COLS) >= {'q0_phot_class', 'q0_z_cstar', 'n10', 'n10_56', 'beta'}


def test_dr3_only_qso_samplers(monkeypatch):
    from bp3m import gaia_modes as GMo, gaia_release as GR
    monkeypatch.setenv('BP3M_GAIA_RELEASE', 'dr4')
    if GR.current().name != 'dr4':
        pytest.skip('release not switchable by env in this process')
    with pytest.raises(SystemExit):
        GMo._dr3_only_qso('test')


def test_keep_cols_dr3_unchanged_dr4_carries():
    base = ['source_id', 'ra', 'dec', 'ruwe', 'q0_sol', 'n10']
    dr3 = ['source_id', 'ra', 'dec', 'ruwe', 'beta', 'phot_g_mean_mag']               # DR3 cones carry beta too
    assert GQ.keep_cols(base, dr3) == ['source_id', 'ra', 'dec', 'ruwe']              # DR3 selection exactly as before
    dr4 = dr3 + GQ.OUTPUT_COLS + ['n10', 'n10_56', 'gaia_release']
    k = GQ.keep_cols(base, dr4)
    assert set(GQ.MATCH_CARRY_COLS) <= set(k) and k[:6] == base and 'phot_g_mean_mag' not in k
