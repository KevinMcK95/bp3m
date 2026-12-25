"""Audit review 83 (TW-1 second pass): two runs of the same code wrote {field}_failed_obsids.json with the same four names
in a different ORDER (the order in which worker threads finished).  The file is written sorted by name."""
import json

import pandas as pd


def test_failed_obsids_file_is_sorted_by_name(tmp_path):
    from bp3m.pipeline import download_hst as DH
    prod = pd.DataFrame({'productSubGroupDescription': ['FLC'] * 5, 'obs_id': ['ic7468e5q', 'ic7466gtq', 'ic7400aaq', 'ic7466gsq', 'ic7468e4q']})
    outs = []
    for order in (['ic7466gtq', 'ic7466gsq', 'ic7468e5q', 'ic7468e4q'], ['ic7468e4q', 'ic7468e5q', 'ic7466gsq', 'ic7466gtq']):
        d = tmp_path / order[0]; d.mkdir()
        DH._write_selected_obsids(prod, d, 'fld', '_flc', {k: f'reason {k}' for k in order})
        outs.append((d / 'fld_failed_obsids.json').read_bytes())
        assert list(json.loads(outs[-1])) == sorted(order) and json.loads(outs[-1])['ic7466gsq'] == 'reason ic7466gsq'
        assert json.loads((d / 'fld_selected_obsids.json').read_text()) == ['ic7400aaq']
    assert outs[0] == outs[1]
