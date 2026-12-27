"""12-27 (job 1386zv): a joint HST + JWST v1 records its position-error floor per telescope ({'HST': px, 'JWST': px}).  The
later stages that take ONE floor from the record (bp3m-v2, the master cross-match, the pop fits) crashed on it with a
TypeError (float(dict)).  Until they carry a floor per image telescope they STOP with a message that says so; a one-number
record is read as before.  And the per-telescope cross-match selection is a classified run variable."""
import pytest


def test_v2_stops_clearly_on_a_per_telescope_floor():
    from bp3m.pipeline import run_iterate_v2 as RI
    with pytest.raises(SystemExit, match='per image telescope'):
        RI.inherit_pos_err_floor({'pos_err_floor': {'HST': 0.01, 'JWST': 0.02}}, None)
    assert RI.inherit_pos_err_floor({'pos_err_floor': 0.01}, None) == 0.01
    assert RI.inherit_pos_err_floor({'pos_err_floor': {'HST': 0.01}}, None) == 0.01      # one telescope in the record: its floor


def test_recorded_floor_stops_clearly_on_a_per_telescope_floor():
    from bp3m import hst_noise as HN
    with pytest.raises(SystemExit, match='per image telescope'):
        HN.recorded_floor({'pos_err_floor': {'HST': 0.01, 'JWST': 0.02}}, 'stage', 'up')
    assert HN.recorded_floor({'pos_err_floor': {'HST': 0.01, 'JWST': 0.02}}, 'stage', 'up', 0.03) == 0.03   # explicit value wins
    assert HN.recorded_floor({'pos_err_floor': 0.02}, 'stage', 'up') == 0.02
    assert HN.single_floor({'HST': 0.01}, 'stage') == 0.01 and HN.single_floor(0.05, 'stage') == 0.05
    assert HN.single_floor(None, 'stage') is None


def test_master_crossmatch_takes_the_floor_through_the_one_reader():
    from pathlib import Path
    import bp3m
    s = (Path(bp3m.__file__).parent / 'pipeline' / 'hst_catalog_crossmatch.py').read_text()
    assert "float(_run_cfg.get('pos_err_floor') or 0.0)" not in s and 'single_floor(' in s


def test_per_telescope_selection_is_a_classified_variable():
    from bp3m import run_provenance as RP, match_files as mf
    assert mf.ENV_BYTEL in RP.MANAGED_ENV and mf.ENV_PARAMS in RP.MANAGED_ENV
