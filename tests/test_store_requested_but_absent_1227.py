"""12-27 (audit review 236 item 2): a run that asks for a store (Euclid / CFHT / LSST / DELVE) and finds no match table of it,
or tables without a row, or builds no unit of it, STOPS.  Before: a printed line and an HST-only solve under the joint name
(arm S of 1386zq) -- the silent fallback the no-fallback rule forbids."""
from types import SimpleNamespace
import pandas as pd
import pytest
from bp3m.pipeline import ground_join as gj


def _field(tmp_path, tables):
    d = tmp_path / 'F' / 'HST' / 'mastDownload' / 'HST'
    for img, rows in tables.items():
        (d / img).mkdir(parents=True)
        if rows is not None:
            pd.DataFrame(rows, columns=['gaia_source_id', 'hst_index', 'euclidx_expnum', 'euclidx_ext']).to_csv(d / img / 'matched_euclidx.csv', index=False)
    return tmp_path


def _join(root, stores):
    return gj.join_ground(root, 'F', {'img1': {}}, {'img1': pd.DataFrame()}, pd.DataFrame({'Gaia_id': [1]}), stores, 0.01)


def test_no_match_table_of_a_requested_store_is_an_error(tmp_path):
    root = _field(tmp_path, {'img1': None})
    with pytest.raises(RuntimeError, match='no matched_euclidx table'):
        _join(root, [(SimpleNamespace(label='euclidx', step='4f'), 10.0)])


def test_tables_without_a_row_are_an_error_with_their_own_text(tmp_path):
    root = _field(tmp_path, {'img1': []})
    with pytest.raises(RuntimeError, match='no match row'):
        _join(root, [(SimpleNamespace(label='euclidx', step='4f'), 10.0)])


def test_no_store_requested_is_untouched(tmp_path):
    root = _field(tmp_path, {'img1': None})
    imgs, spi, cat, maps = _join(root, [])
    assert list(imgs) == ['img1'] and maps is None


def test_zero_units_built_is_an_error():
    with pytest.raises(RuntimeError, match='0 units'):
        gj.require_units('euclidx', {}, 12)
    gj.require_units('euclidx', {'euclidx_1_1': {}}, 12)
