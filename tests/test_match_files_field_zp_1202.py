"""12-02 (user: "the dr4 crossmatch needs to have its own mag zp offsets"): a downstream stage (bp3m-v2 / hst_catalog_crossmatch)
reads the magnitude_zp_offsets file RECORDED by its alignment -- the keyed one, never the unkeyed DR3 file -- whatever the cwd;
a vanished recorded file is an error; on DR4 an unkeyed read is refused."""
import json
import os

import pandas as pd
import pytest


def _field(tmp_path):
    root = tmp_path / 'GH'; F = root / 'Fld'; (F / 'BP3M_results_x_dr4').mkdir(parents=True)
    pd.DataFrame({'image': ['a', 'b'], 'cross_image_zp': [0.30, -0.01]}).to_csv(F / 'magnitude_zp_offsets_0123456789abcdef.csv', index=False)
    pd.DataFrame({'image': ['a', 'b'], 'cross_image_zp': [9.0, 9.0]}).to_csv(F / 'magnitude_zp_offsets.csv', index=False)   # DR3 legacy
    rc = F / 'BP3M_results_x_dr4' / 'run_config.json'
    rc.write_text(json.dumps({'gaia_release': 'dr4', 'match_files': {
        'selection': 'params', 'field_files': {'magnitude_zp_offsets': 'Fld/magnitude_zp_offsets_0123456789abcdef.csv'}, 'images': {}}}))
    return root, F, rc


def test_recorded_keyed_zp_any_cwd(tmp_path, monkeypatch):
    from bp3m import match_files as mf
    from bp3m.pipeline.hst_catalog_crossmatch import _load_zp_offsets
    root, F, rc = _field(tmp_path)
    monkeypatch.setenv('BP3M_GAIA_RELEASE', 'dr4'); monkeypatch.setenv(mf.ENV_RECORD, str(rc)); mf._RECORD_CACHE.clear()
    here = os.getcwd()
    try:
        for cwd in (root, tmp_path):                 # the data root (the pipeline's cwd) and elsewhere
            os.chdir(cwd)
            df, p = _load_zp_offsets(F, with_path=True)
            assert p.name == 'magnitude_zp_offsets_0123456789abcdef.csv' and df['cross_image_zp'].tolist() == [0.30, -0.01]
    finally:
        os.chdir(here)


def test_recorded_zp_missing_is_error(tmp_path, monkeypatch):
    from bp3m import match_files as mf
    root, F, rc = _field(tmp_path)
    (F / 'magnitude_zp_offsets_0123456789abcdef.csv').unlink()
    monkeypatch.setenv('BP3M_GAIA_RELEASE', 'dr4'); monkeypatch.setenv(mf.ENV_RECORD, str(rc)); mf._RECORD_CACHE.clear()
    with pytest.raises(SystemExit):
        mf.field_path(F, 'magnitude_zp_offsets')


def test_dr4_unkeyed_zp_refused(tmp_path, monkeypatch):
    from bp3m import match_files as mf
    root, F, rc = _field(tmp_path)
    for k in (mf.ENV_RECORD, mf.ENV_PARAMS, mf.ENV_LEGACY):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv('BP3M_GAIA_RELEASE', 'dr4')
    with pytest.raises(SystemExit):
        mf.field_path(F, 'magnitude_zp_offsets')
