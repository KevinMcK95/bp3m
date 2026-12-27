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


# ── audit review 248 items 4, 8: the places that remained ───────────────────────────────────────
JW = 'jw01305003001_02101_00001_nrca1'


def _want(floor):
    from bp3m.pipeline import run_alignment as RA
    return RA._indv_run_settings(gaia_csv=None, pos_corr_model=None, pos_err_floor=floor, poly_order=1, fit_chip_offset=True,
                                 split_ccd=False, pos_corr_table=None, exclude_2p_from_alignment=False,
                                 prior_hyperparams_cli={'sigma_skew': 1e-5})


def _cfg(floor, names):
    from bp3m.pipeline import run_alignment as RA
    return {'gaia_csv_md5': None, 'pos_corr_model': None, 'pos_corr_table': None, 'pos_err_floor': floor, 'poly_order': 1,
            'fit_chip_offset': True, 'split_ccd': False, 'exclude_2p_from_alignment': False,
            'prior_hyperparams_cli': {'sigma_skew': 1e-5}, 'indv_fit_version': RA.INDV_FIT_VERSION, 'image_names': names}


def _floor_bad(cfg, want):
    from bp3m.pipeline import run_alignment as RA
    return [b for b in RA._indv_settings_mismatch(cfg, want)[0] if b.startswith('pos_err_floor')]


def test_indv_settings_with_a_floor_per_telescope():
    """Each single-image fit's recorded floor is compared with the joint fit's floor of ITS OWN telescope."""
    w = _want({'HST': 0.01, 'JWST': 0.02})
    assert w['pos_err_floor'] == {'HST': 0.01, 'JWST': 0.02}
    assert _floor_bad(_cfg(0.01, ['jabc01xyq']), w) == [] and _floor_bad(_cfg(0.02, [JW]), w) == []
    assert _floor_bad(_cfg(0.02, ['jabc01xyq']), w) and _floor_bad(_cfg(0.01, [JW]), w)      # the other telescope's floor: mismatch
    assert _floor_bad(_cfg({'HST': 0.01, 'JWST': 0.02}, [JW]), w) == []                      # a per-telescope record on the fit
    assert _floor_bad(_cfg({'HST': 0.01, 'JWST': 0.05}, [JW]), w)
    assert _floor_bad(_cfg({'HST': 0.01}, [JW]), w)                                          # the fit's telescope missing from its record
    assert _floor_bad(_cfg(0.02, [JW]), _want({'HST': 0.01}))                                # ... or from the joint fit's
    assert _floor_bad(_cfg(0.01, [JW]), _want({'HST': 0.01, 'JWST': 0.01})) == []            # equal pair
    assert _want(0.01)['pos_err_floor'] == 0.01                                              # one number: as before
    assert _floor_bad(_cfg(0.01, ['jabc01xyq']), _want(0.01)) == [] and _floor_bad(_cfg(0.05, ['jabc01xyq']), _want(0.01))


def test_uncovered_floor_with_a_floor_per_telescope(monkeypatch):
    from bp3m import hst_noise as HN
    monkeypatch.delenv(HN.UNC_ENV, raising=False)
    assert HN.uncovered_floor(0.01) == 0.01 and HN.uncovered_floor(None) == 0.0
    assert HN.uncovered_floor({'HST': 0.01, 'JWST': 0.02}) == {'HST': 0.01, 'JWST': 0.02}
    monkeypatch.setenv(HN.UNC_ENV, '0.05')
    assert HN.uncovered_floor({'HST': 0.01, 'JWST': 0.02}) == 0.05


def test_cte_stage_takes_the_floor_through_single_floor():
    from pathlib import Path
    import bp3m
    s = (Path(bp3m.__file__).parent / 'pipeline' / 'run_alignment_cte.py').read_text()
    assert "rec = float(c['pos_err_floor'])" not in s and "single_floor(c['pos_err_floor'], stage)" in s
