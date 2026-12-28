"""12-27, merge points INT-A, B, C, G and the PSF half of INT-F (audit reviews 153, 163, 164).
Rule: a list of images (selected / failed observations) that EXISTS and cannot be read stops the run, for either telescope; a missing one is
None and is never read as 'the other telescope's list is the whole selection'.  The loader reads the image folders of the run's telescopes."""
import csv, gzip, json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
JW = 'jw01305003001_02101_00001_nrca1'


def _w(d, tel, what, text):
    p = d / 'F' / tel; p.mkdir(parents=True, exist_ok=True); (p / f'F_{what}_obsids.json').write_text(text)


# ---- INT-A, INT-C: the lists --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('text', ['["h1", ', '7', 'null', ''])
@pytest.mark.parametrize('tel', ['HST', 'JWST'])
def test_unreadable_list_is_an_error_and_a_missing_one_is_none(tmp_path, tel, text):
    from bp3m import image_lists as IL
    assert IL.selected(tmp_path / 'F', tel) is None and IL.failed(tmp_path / 'F', [tel]) == {}
    _w(tmp_path, tel, 'selected', text)
    with pytest.raises(RuntimeError, match='F_selected_obsids.json'):
        IL.selected(tmp_path / 'F', tel)
    _w(tmp_path, tel, 'failed', text)
    with pytest.raises(RuntimeError, match='F_failed_obsids.json'):
        IL.failed(tmp_path / 'F', [tel])


def test_failed_lists_of_both_forms(tmp_path):
    from bp3m import image_lists as IL
    _w(tmp_path, 'HST', 'failed', '{"h1": "EXPTIME=0"}'); _w(tmp_path, 'JWST', 'failed', json.dumps([JW])); _w(tmp_path, 'HST', 'selected', '[]')
    assert IL.failed(tmp_path / 'F', ['HST', 'JWST']) == {'h1': 'EXPTIME=0', JW: 'failed'} and IL.selected(tmp_path / 'F', 'HST') == []


@pytest.mark.parametrize('f', ['bp3m_run.py', 'bp3m/pipeline/residual_export.py', 'bp3m/pipeline/visit_prealign.py', 'bp3m/pipeline/ground_join.py'])
def test_no_reader_parses_a_list_itself(f):
    # weak test (source reading): these four swallowed an unreadable list; all of them go through bp3m.image_lists
    s = (ROOT / f).read_text()
    assert 'image_lists' in s
    for l in s.splitlines():
        assert not ('loads(' in l and ('_obsids' in l or 'manifest' in l.lower() and 'MANIFEST' not in l or '_m_tel' in l or '_fm.' in l)), l


# ---- INT-B: the loader ---------------------------------------------------------------------------------------------------------
def _both(tmp_path):
    for t, n in (('HST', 'jx01abq'), ('JWST', JW)):
        (tmp_path / 'F' / t / 'mastDownload' / t / n).mkdir(parents=True)
    return tmp_path / 'F'


def test_loader_reads_the_folders_of_the_runs_telescopes(tmp_path, capsys):
    from bp3m.data_loader_flc import run_image_roots
    fd = _both(tmp_path); names = lambda r: [p.name for p in r]
    assert names(run_image_roots(fd, None)) == ['HST', 'JWST'] == names(run_image_roots(fd, ['JWST', 'HST']))        # None = as before
    capsys.readouterr()
    assert names(run_image_roots(fd, ['HST'])) == ['HST'] and 'JWST' in capsys.readouterr().out                        # not silent
    assert names(run_image_roots(fd, ['HST'], {'jx01abq'})) == ['HST']
    with pytest.raises(RuntimeError, match=JW):                                 # asked for by name, of a telescope the run does not use
        run_image_roots(fd, ['HST'], {'jx01abq', JW})


def test_run_alignment_hands_its_telescopes_to_the_loader(tmp_path, monkeypatch):
    from bp3m import data_loader_flc as DL
    from bp3m.pipeline import run_alignment as RA
    got = {}
    class Stop(Exception): pass
    def load(*a, **k):
        got.update(k); raise Stop
    monkeypatch.setattr(DL, 'load_image_data_flc', load)
    if hasattr(RA, 'load_image_data_flc'):
        monkeypatch.setattr(RA, 'load_image_data_flc', load)
    _both(tmp_path)
    with pytest.raises(Stop):
        RA.run_alignment(output_dir=tmp_path, field_name='F', image_telescopes=['HST'])
    assert got['telescopes'] == ['HST']


# ---- INT-G: in_selection of the label export -----------------------------------------------------------------------------------
def _export(tmp_path, hst, jwst, names=('jx01abq', 'jx02abq', JW)):
    from bp3m.pipeline import residual_export as RE
    root = tmp_path / 'F' / 'BP3M_indv_results'
    for i in names:
        d = root / i; d.mkdir(parents=True); (d / 'detections.npz').write_bytes(b'')
        for f in (RE.LABEL_FILE, RE.HDR_FILE):
            with gzip.open(d / f, 'wt') as fh:
                fh.write(f'image,gaia_id,v\n{i},128,1.5\n')
        (d / RE.IMAGE_FILE).write_text(json.dumps({'image': i, 'label_version': RE.LABEL_VERSION}))
    if hst is not None: _w(tmp_path, 'HST', 'selected', hst)
    if jwst is not None: _w(tmp_path, 'JWST', 'selected', jwst)
    log = []; out = []
    for again in (0, 1):                                    # full build, then an incremental one (the two writers)
        if again:
            (root / names[0] / RE.IMAGE_FILE).touch()
        RE.consolidate_field('F', tmp_path, log=log.append)
        t = {}
        for k in ('stage1', 'images'):
            with gzip.open(root / RE.FIELD_FILES[k], 'rt') as fh:
                t[k] = {r['image']: r.get('in_selection') for r in csv.DictReader(fh)}
        out.append(t)
    assert out[0] == out[1] and out[0]['stage1'] == out[0]['images']
    return out[0]['stage1'], '\n'.join(log)


def test_selection_both_lists_and_hst_only(tmp_path):
    a, _ = _export(tmp_path / 'a', '["jx01abq"]', json.dumps([JW])); assert a == {'jx01abq': 'True', 'jx02abq': 'False', JW: 'True'}
    b, _ = _export(tmp_path / 'b', '["jx01abq"]', None, ('jx01abq', 'jx02abq')); assert b == {'jx01abq': 'True', 'jx02abq': 'False'}
    c, _ = _export(tmp_path / 'c', None, None, ('jx01abq', 'jx02abq')); assert c == {'jx01abq': None, 'jx02abq': None}       # no column


def test_missing_list_of_one_telescope_gives_unknown_not_false(tmp_path):
    a, log = _export(tmp_path / 'a', None, json.dumps([JW])); assert a == {'jx01abq': '', 'jx02abq': '', JW: 'True'}
    assert 'no selection list of HST' in log
    b, log = _export(tmp_path / 'b', '["jx01abq"]', None); assert b == {'jx01abq': 'True', 'jx02abq': 'False', JW: ''} and 'no selection list of JWST' in log


def test_unreadable_list_stops_the_export(tmp_path):
    with pytest.raises(RuntimeError, match='F_selected_obsids.json'):
        _export(tmp_path, '["jx01abq", ', json.dumps([JW]))


# ---- INT-F: the PSF side --------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('small', ['STDPSF', 'STDGDC', None])
def test_small_library_file_is_absent_on_both_sides(tmp_path, capsys, small):
    import inspect
    from bp3m.pipeline import download_hst as DH
    for k in ('STDPSF', 'STDGDC'):
        for t in ('STDPSFs', 'STDGDCs', 'PSFs', 'GDCs'):
            d = tmp_path / t / 'ACSWFC'
            if t.startswith(k) or t == k[3:] + 's':
                d.mkdir(parents=True); (d / f'{k}_ACSWFC_F814W.fits').write_bytes(b' ' * (2879 if k == small else 2880))
    fn = next(f for n, f in inspect.getmembers(DH, inspect.isfunction) if 'available' in n and 'combo' in n)
    r = fn(tmp_path)
    assert bool(r) == (small is None), r
    assert ('treated as absent' in capsys.readouterr().out) == (small is not None)
