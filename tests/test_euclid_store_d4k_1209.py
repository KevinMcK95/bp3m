"""12-09: euclid_store._field_gaia under d4k must apply the reference-domain cut (user rule 11-11; d4k D3/D4): calibrators are
q0 calibrator_mask & d4k_status == 'd4k'.  Before the fix, d4k-excluded rows (out of domain / corrupt G) entered the Euclid store
with RAW catalogue errors.  Real-data test on the NEP calibration cone (skipped when the package / table are not on disk)."""
import json, os
from pathlib import Path
import numpy as np
import pytest

PKG = os.environ.get('BP3M_TEST_D4K_PACKAGE', '')
RAW = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/ground_xycal/gaia_big/Euclid_NEP_CAL/Gaia_dr4/'
           'Euclid_NEP_CAL_ra268.8543_dec+65.2885_w4.2699_h1.7783_G0.0_gaia.csv')
TAG = 'd4k_0.9.0-provisional_exclude'


@pytest.mark.skipif(not PKG or not RAW.exists(), reason='d4k package or NEP cone not on disk')
def test_store_calibrators_are_d4k_only(tmp_path, monkeypatch):
    monkeypatch.setenv('BP3M_GAIA_RELEASE', 'dr4')
    monkeypatch.setenv('BP3M_GAIA_D4K_PACKAGE', PKG)
    from bp3m.pipeline import euclid_store as ES
    from bp3m import gaia_quality as GQ, gaia_release as GR
    if not GR.model_copy_path(RAW, TAG, GR.current()).exists():
        pytest.skip('NEP d4k copy not built')
    lst = tmp_path / 'list.json'; lst.write_text(json.dumps([str(RAW)]))
    G = ES._field_gaia(RAW.parent.parent, TAG, str(lst))
    assert (G['d4k_status'].astype(str) == 'd4k').all()
    F = GQ.load_dr4_gaia(GR.model_copy_path(RAW, TAG, GR.current()), dtype={'source_id': np.int64}, what='ref')
    want = GQ.calibrator_mask(F, 'ref') & (F['d4k_status'].astype(str) == 'd4k').to_numpy()
    assert set(G.source_id) == set(F.source_id[want])
    assert want.sum() < GQ.calibrator_mask(F, 'ref').sum()      # the cut actually removes q0 calibrators outside the domain
