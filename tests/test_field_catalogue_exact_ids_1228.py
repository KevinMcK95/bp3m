"""12-28: ids of the field catalogue are read exactly, also when some rows have none.  Read without a type, one empty cell makes
the column decimal and rounds the ids (Phoenix: 41 of 328 stars were still found by id in the ground step, without a word)."""
import numpy as np
import pandas as pd
import pytest

from bp3m import match_files as mf

IDS = [4611686018427387905, 2306034008347312896 + 128, 512]


@pytest.mark.parametrize('empty', [False, True])
@pytest.mark.parametrize('kw', [{}, {'usecols': ['gaia_source_id', 'filter_camera', 'mag_norm_wmean']},
                                {'dtype': {'filter_camera': str}}])
def test_ids_exact(tmp_path, monkeypatch, empty, kw):
    monkeypatch.delenv('BP3M_MATCH_PARAMS', raising=False)
    rows = [f'{g},F606W/ACS,{20 + i}' for i, g in enumerate(IDS)] + ([',F606W/ACS,25'] if empty else [])
    (tmp_path / 'cross_match_catalog.csv').write_text('gaia_source_id,filter_camera,mag_norm_wmean\n' + '\n'.join(rows) + '\n')
    d, paths = mf.read_field_csv(tmp_path, 'cross_match_catalog', **kw)
    assert len(paths) == 1 and len(d) == 3 + empty
    k = d[d.gaia_source_id.notna()]
    assert [int(g) for g in k.gaia_source_id] == IDS
    # as the ground step uses it: magnitudes looked up by the star's own id
    m = k.set_index(k.gaia_source_id.astype(np.int64)).mag_norm_wmean
    assert pd.Series(np.array(IDS, np.int64)).map(m).tolist() == [20, 21, 22]


def test_callers_dict_is_not_changed(tmp_path, monkeypatch):
    monkeypatch.delenv('BP3M_MATCH_PARAMS', raising=False)
    (tmp_path / 'cross_match_catalog.csv').write_text('gaia_source_id,a\n5,1\n')
    t = {'a': float}
    mf.read_field_csv(tmp_path, 'cross_match_catalog', dtype=t)
    assert t == {'a': float}
