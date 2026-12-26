"""Audit review 96 item 2 (12-25): a MARKED image has unusable star positions whatever the key.  When the run's own key
still holds an older 'success' for it (17 of the 314 marked images), the fits must leave it out: match_files.path gives
no matched / transformation file for a marked image under any selection, says so once, and the alignment's run_config
record names it ('marked_left_out').  The old key's files are not rewritten."""
import json, importlib.util, pathlib
import pandas as pd

_sp = importlib.util.spec_from_file_location('_t3_helpers', pathlib.Path(__file__).with_name('test_fixes3_1129.py'))
T3 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(T3)
from bp3m.pipeline import cross_match as CM
from bp3m import match_files as MF

MARK = dict(status='failed', n_matched=0, reason='moving-target exposure', marked_by='mark_action_mt2.py (12-25, Kevin decision 2)', moving_target={'verdict': 'fail'})


def _matched(tmp_path, monkeypatch, name):
    MF.clear(); d = T3._image(tmp_path, name); p = T3._params(T3.V4)
    assert T3._match(d, p, 'v4', monkeypatch)[1] == 2                 # a success under the run's key
    MF.clear(); MF.set_params(p)
    return d, p


def test_no_matched_file_for_a_marked_image_whatever_the_key(tmp_path, monkeypatch, capsys):
    d, p = _matched(tmp_path, monkeypatch, 'jmk'); g, _ = _matched(tmp_path, monkeypatch, 'jgood')
    assert MF.path(d, 'matched').exists() and MF.path(d, 'transformation').exists()
    mark = d / 'xmatch_status_0123456789abcdef.json'; mark.write_text(json.dumps(MARK)); MF.invalidate()
    before = {f.name: f.read_bytes() for f in d.iterdir() if f.is_file()}
    for w in ('matched', 'transformation'):
        q = MF.path(d, w); assert not q.exists() and 'marked_failed' in q.name, q
    assert MF.path(d, 'status').exists()                               # the status stays readable
    assert MF.path(g, 'matched').exists()                              # control: an unmarked image
    out = capsys.readouterr().out
    assert out.count('jmk') == 1 and 'marked failed' in out and 'left out' in out      # said once, not per call
    rec = MF.record(['jmk', 'jgood'], d.parent)
    assert rec['images']['jmk']['matched'] is None and rec['images']['jgood']['matched'] is not None
    assert rec['marked_left_out']['jmk']['marked_by'] == MARK['marked_by'] and 'jgood' not in rec['marked_left_out']
    assert before == {f.name: f.read_bytes() for f in d.iterdir() if f.is_file()}       # nothing rewritten
    mark.unlink(); MF.invalidate()                                     # restore
    assert MF.path(d, 'matched').exists() and MF.record(['jmk'], d.parent)['marked_left_out'] == {}
    MF.clear()


def test_the_loader_gate_reads_it(tmp_path, monkeypatch):
    # data_loader_flc skips an image whose transformation / matched path does not exist (its own rule, unchanged); this
    # checks that the two places ask match_files.path, so the rule above reaches them
    import inspect
    from bp3m import data_loader_flc as DL
    s = inspect.getsource(DL)
    assert s.count('.path(img_dir, "transformation")') >= 1 and s.count('.path(img_dir, "matched")') >= 1
