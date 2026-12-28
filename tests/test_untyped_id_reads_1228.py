"""12-28 (audit review 335 item 2): the remaining readers of Gaia ids keep every digit when a cell is empty."""
import ast
from pathlib import Path

import numpy as np
import pandas as pd

A, B = 2306034008347312896, 2306034008347312896 + 128          # one number as decimals
ROOT = Path(__file__).resolve().parents[1]


def test_epoch_download_asks_for_the_right_ids(tmp_path, monkeypatch):
    from bp3m.pipeline.download_gaia_epoch import collect_matched_source_ids
    monkeypatch.delenv('BP3M_MATCH_PARAMS', raising=False)
    d = tmp_path / 'HST' / 'mastDownload' / 'HST' / 'jaaaaaaaq'
    d.mkdir(parents=True)
    (d / 'matched_gaia.csv').write_text(f'gaia_source_id,x\n{B},1\n,2\n{A},3\n')
    assert collect_matched_source_ids(tmp_path) == [A, B]


def test_photometric_bridge_joins_the_right_star(tmp_path, monkeypatch):
    from bp3m.pipeline import photometric_zp as pz
    monkeypatch.setattr(pz._RD, 'xmatch', lambda *a: 'X')
    monkeypatch.setattr(pz._RD, 'v2', lambda *a: 'V2')
    monkeypatch.setattr(pz._RD, 'v1', lambda *a: 'V1')
    (tmp_path / 'X').mkdir()
    (tmp_path / 'V1').mkdir()
    ids = [A + 256 * i for i in range(30)] + [B + 256 * i for i in range(30)]
    (tmp_path / 'X' / 'master_combined_v2.csv').write_text('gaia_source_id\n' + '\n'.join(map(str, ids)) + '\n""\n')
    pd.DataFrame(dict(Gaia_id=ids, gmag=[18.0] * 30 + [19.0] * 30, bp_rp=1.0)).to_csv(tmp_path / 'V1' / 'stellar_astrometry.csv', index=False)
    st = pd.DataFrame(dict(comp=[0] * 30 + [1] * 30 + [-1], mag=20.0))
    seen = {}
    merge = pd.DataFrame.merge

    def keep(self, right, *a, **k):
        out = merge(self, right, *a, **k)
        if 'Gaia_id' in out.columns and 'comp' in out.columns:
            seen.setdefault('m', out)
        return out
    monkeypatch.setattr(pd.DataFrame, 'merge', keep)
    try:
        pz.gaia_bridge(tmp_path, 'F606W', st)
    except (KeyError, AttributeError):          # columns of later steps are not part of this test
        pass
    m = seen['m']
    assert len(m) == 60 and (m.gmag[m.comp == 0] == 18).all() and (m.gmag[m.comp == 1] == 19).all()


def test_every_read_of_the_master_table_gives_the_id_a_type():
    """run_alignment_cte's validation figure sits inside a long function: its read is checked in the source."""
    src = (ROOT / 'bp3m/pipeline/run_alignment_cte.py').read_text()
    calls = [c for c in ast.walk(ast.parse(src)) if isinstance(c, ast.Call) and getattr(c.func, 'attr', '') == 'read_csv'
             and c.args and getattr(c.args[0], 'id', '') == 'master_csv']
    assert calls and all('gaia_source_id' in (ast.get_source_segment(src, c) or '') for c in calls)


def test_epoch_download_stops_at_an_unreadable_match_file(tmp_path, monkeypatch):
    """12-28 (audit review 336 item 2): was passed over without a word, and its stars got no epoch data."""
    import pytest
    from bp3m.pipeline.download_gaia_epoch import collect_matched_source_ids
    monkeypatch.delenv('BP3M_MATCH_PARAMS', raising=False)
    for n, t in (('jaaaaaaaq', f'gaia_source_id,x\n{A},1\n'), ('jbbbbbbbq', 'no_such_column\n1\n')):
        d = tmp_path / 'HST' / 'mastDownload' / 'HST' / n
        d.mkdir(parents=True)
        (d / 'matched_gaia.csv').write_text(t)
    with pytest.raises(RuntimeError, match='jbbbbbbbq'):
        collect_matched_source_ids(tmp_path)
