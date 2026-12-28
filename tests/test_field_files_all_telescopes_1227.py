"""12-27 (audit review 244 A3): in a run with more than one image telescope every reader of the keyed field files
(cross_match_catalog / magnitude_zp_offsets) reads the files of ALL image telescopes, or stops.  A reader that silently
takes the first telescope's file is the fault of job 1386zu again.  And an unreadable selection file of a telescope is
printed, not swallowed."""
import json
import os
import pytest
from pathlib import Path
from bp3m import match_files as mf

HP = {'xmatch_algo_version': 4, 'discovery_max_offset': 50, 'pos_corr_model': '/m/models:v13a', 'gaia_release': 'dr4'}
JP = dict(HP, discovery_max_offset=10, pos_corr_model=None, jwst_xmatch_version=1)


def _clean():
    for k in list(os.environ):
        if k.startswith('BP3M_XMATCH_PARAMS') or k in (mf.ENV_RECORD, mf.ENV_LEGACY):
            os.environ.pop(k, None)
    mf._CACHE.clear()


@pytest.fixture
def fd(tmp_path):
    _clean()
    d = tmp_path / 'F'; d.mkdir()
    (d / mf.field_name('magnitude_zp_offsets', mf.run_key(HP))).write_text('image,cross_image_zp\nja,0.1\njb,0.2\n')
    (d / mf.field_name('magnitude_zp_offsets', mf.run_key(JP))).write_text('image,cross_image_zp\njw1,0.3\n')
    yield d
    _clean()


def test_read_field_csv_one_telescope_is_the_one_file(fd):
    mf.set_params(HP); mf.set_field_mode(mf.run_key(HP))
    df, paths = mf.read_field_csv(fd, 'magnitude_zp_offsets')
    assert list(df.image) == ['ja', 'jb'] and paths == [mf.field_path(fd, 'magnitude_zp_offsets')]


def test_read_field_csv_reads_every_telescope(fd):
    mf.set_params(HP); mf.set_field_mode(mf.run_key(HP)); mf.set_params_by_telescope({'HST': HP, 'JWST': JP})
    df, paths = mf.read_field_csv(fd, 'magnitude_zp_offsets')
    assert sorted(df.image) == ['ja', 'jb', 'jw1'] and len(paths) == 2


def test_read_field_csv_none_when_no_file(fd):
    mf.set_params(HP); mf.set_field_mode(mf.run_key(HP))
    df, paths = mf.read_field_csv(fd, 'cross_match_catalog')
    assert df is None and paths == []


def test_single_file_reader_stops_with_two_telescopes(fd):
    mf.set_params(HP); mf.set_field_mode(mf.run_key(HP))
    assert mf.field_path_single(fd, 'magnitude_zp_offsets', 'egsf') == mf.field_path(fd, 'magnitude_zp_offsets')
    mf.set_params_by_telescope({'HST': HP, 'JWST': JP})
    with pytest.raises(RuntimeError, match='egsf.*2 image telescopes'):
        mf.field_path_single(fd, 'magnitude_zp_offsets', 'egsf')
    (fd / mf.field_name('magnitude_zp_offsets', mf.run_key(JP))).unlink()      # only one telescope has a file: that file
    assert mf.field_path_single(fd, 'magnitude_zp_offsets', 'egsf') == fd / mf.field_name('magnitude_zp_offsets', mf.run_key(HP))


def test_no_reader_takes_the_first_telescopes_file_silently():
    root = Path(mf.__file__).resolve().parents[1]
    readers = {'bp3m/pipeline/ground_join.py': 'read_field_csv(', 'bp3m/pipeline/hst_catalog_crossmatch.py': 'read_field_csv(',
               'bp3m/pipeline/run_pop_fit.py': 'read_field_csv(', 'bp3m/pipeline/photometric_zp.py': 'read_field_csv(',
               'bp3m/pipeline/egsf.py': 'field_path_single(', 'bp3m/data_loader_flc.py': 'field_paths('}
    for f, call in readers.items():
        s = (root / f).read_text()
        assert call in s, (f, call)
        assert s.count('.field_path(') == (1 if f.endswith('data_loader_flc.py') else 0), f     # loader: the 'not found' message path
    run = (root / 'bp3m_run.py').read_text()
    assert "field_path_single(Path(output_dir) / field, 'cross_match_catalog'" in run


def test_unreadable_selection_file_is_an_error(tmp_path):
    # 12-27 (INT-C, audit review 153): was 'printed, then every image folder is taken'; now the run stops
    import bp3m_run
    d = tmp_path / 'F' / 'JWST'; d.mkdir(parents=True)
    (d / 'F_selected_obsids.json').write_text('{not json')
    with pytest.raises(RuntimeError, match='F_selected_obsids.json'):
        bp3m_run._selection_of(tmp_path, 'F', 'JWST')
    (d / 'F_selected_obsids.json').write_text(json.dumps(['jw1']))
    assert bp3m_run._selection_of(tmp_path, 'F', 'JWST') == ['jw1']
    assert bp3m_run._selection_of(tmp_path, 'F', 'HST') is None
