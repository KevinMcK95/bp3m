"""Audit review 95 item 1 (12-25, BLOCKER): an image MARKED failed (a keyed cross-match status with status 'failed' and
'marked_by') must stay failed.  Before, nothing in the matching read the mark: the own search, a retry, a seed and the
visit-group pass could all install a new match and write 'success' without 'marked_by'.
Wanted: (a) not matched by its own search / retry / seed under any key; (b) never rematched, never a seed, never in the
master list of the group pass; (c) the mark stays and a new key gets a 'failed' status that copies it; (d) named in the
log.  Only the restore tool (which puts the old status file back) lifts it.
The group pass itself is tested here at its entry (the marked folder never reaches it) and at its install step; the full
'three good siblings bring it back' case is the real scratch run on NGC_6093_M_80 (ibz135), old code against new."""
import json, importlib.util, pathlib
import pandas as pd, pytest

_sp = importlib.util.spec_from_file_location('_t3_helpers', pathlib.Path(__file__).with_name('test_fixes3_1129.py'))
T3 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(T3)
import gaia_cross_match.cross_match as GCM
from bp3m.pipeline import cross_match as CM
from bp3m.pipeline import xmatch_groups as XG
from bp3m import match_files as MF
from bp3m import marked as MK

MARK = dict(status='failed', n_matched=0, reason='exposure with trailed stars (named list)', marked_by='mark_action_tr2.py (12-25, Kevin decision 3)', trailed_stars={'m_major_px': 3.1},
            previous={'status': 'success', 'n_matched': 40})


def _img(tmp_path, name='jmark'):
    MF.clear(); d = T3._image(tmp_path, name); p = T3._params(T3.V4)
    hst = {'root': str(d), 'flc': str(d / f'{name}_flc.fits'), 'catalog': str(d / f'{name}_flc_catalog.fits')}
    pm = dict(p, gdc_id=CM.catalog_gdc_id(hst['catalog']))
    return d, hst, pm


def _psi_counting(calls):
    f = T3._fake_psi('new')
    def psi(hst, gaia_df, **kw):
        calls.append(1); f(hst, gaia_df, **kw)
    return psi


def test_own_search_does_not_touch_a_marked_image(tmp_path, monkeypatch, capsys):
    d, hst, pm = _img(tmp_path); k = MF.key_for(pm); sp = d / f'xmatch_status_{k}.json'
    sp.write_text(json.dumps(dict(MARK, params=pm))); before = sp.read_text(); calls = []
    monkeypatch.setattr(GCM, 'process_single_image', _psi_counting(calls))
    name, n, err = CM._match_one((hst, pd.DataFrame({'source_id': [1]}), {'params_meta': pm}))
    assert err is None and n == 0 and calls == []                      # the matcher was never called
    assert sp.read_text() == before and not (d / f'matched_gaia_{k}.csv').exists()
    assert 'marked failed' in capsys.readouterr().out
    MF.clear()


def test_a_new_key_gets_a_failed_status_that_copies_the_mark(tmp_path, monkeypatch):
    d, hst, pm = _img(tmp_path); old = d / 'xmatch_status_0123456789abcdef.json'
    old.write_text(json.dumps(dict(MARK, params={'other': 1}))); calls = []
    monkeypatch.setattr(GCM, 'process_single_image', _psi_counting(calls))
    name, n, err = CM._match_one((hst, pd.DataFrame({'source_id': [1]}), {'params_meta': pm}))
    k = MF.key_for(pm); st = json.loads((d / f'xmatch_status_{k}.json').read_text())
    assert err is None and n == 0 and calls == [] and not (d / f'matched_gaia_{k}.csv').exists()
    assert st['status'] == 'failed' and st['n_matched'] == 0 and st['marked_by'] == MARK['marked_by'] and st['mark_copied_from'] == old.name
    assert 'trailed' in st['reason'] and 'marked failed' in st['reason']
    rec, unread = MK.marked_record(d)
    assert rec['status_file'] == old.name and unread == []             # the mark itself, not its copy
    old.write_text(json.dumps({'status': 'success', 'n_matched': 40}))  # the restore tool puts the old status back
    assert MK.marked_record(d)[0] is None                              # a copy alone is no mark
    MF.clear()


def test_no_writer_records_a_success_for_a_marked_image(tmp_path):
    d, hst, pm = _img(tmp_path)
    (d / 'xmatch_status_0123456789abcdef.json').write_text(json.dumps(MARK))
    with pytest.raises(RuntimeError, match='marked failed'):
        CM._write_xmatch_status(d, 'success', pm, n_matched=5, abs_brightness={'verdict': 'pass', 'gate': 'on', 'table': 'x'}, origin={'how': 'own_search'})
    with pytest.raises(RuntimeError, match='marked failed'):
        XG._accept(type('M', (), {'name': d.name, 'root': d})(), d / 'nowhere', 5, pm, {}, True, None, abs_brightness={'verdict': 'pass', 'gate': 'on', 'table': 'x'}, origin={'how': 'group_pass', 'guess_from': ['a']})
    MF.clear()


def test_the_group_pass_never_sees_a_marked_image(tmp_path, monkeypatch):
    seen = []; log = []
    folders = []
    for nm in ('jgooda', 'jgoodb', 'jgoodc', 'jmark'):
        d, hst, pm = _img(tmp_path, nm); folders.append(hst)
    (pathlib.Path(folders[3]['root']) / 'xmatch_status_0123456789abcdef.json').write_text(json.dumps(MARK))
    def lg(fs, cache_path=None):
        seen.extend(pathlib.Path(f['root']).name for f in fs); return []
    monkeypatch.setattr(XG, 'light_groups', lg)
    XG.run_group_pass(folders, pd.DataFrame(), {}, lambda m: {}, {}, log=log.append)
    assert seen == ['jgooda', 'jgoodb', 'jgoodc']
    assert any('jmark' in l and 'marked failed' in l for l in log)
    MF.clear()


def test_an_unreadable_status_file_is_named(tmp_path):
    d, hst, pm = _img(tmp_path)
    (d / 'xmatch_status_bad.json').write_text('{not json')
    rec, unread = MK.marked_record(d)
    assert rec is None and unread == ['xmatch_status_bad.json']
    MF.clear()


def test_unmarked_images_are_matched_as_before(tmp_path, monkeypatch):
    d, hst, pm = _img(tmp_path); calls = []
    (d / 'xmatch_status_0123456789abcdef.json').write_text(json.dumps({'status': 'failed', 'n_matched': 0, 'reason': 'no matches found'}))
    monkeypatch.setattr(GCM, 'process_single_image', _psi_counting(calls))
    name, n, err = CM._match_one((hst, pd.DataFrame({'source_id': [1]}), {'params_meta': pm}))
    assert err is None and n == 2 and len(calls) >= 1
    MF.clear()


def test_a_restore_lifts_the_copy_under_another_key(tmp_path, monkeypatch):
    # audit review 96 item 1 (its own sequence): mark -> run under another key (copy written) -> restore the original.
    # Before: the copy was read as 'previously failed' and the image stayed failed under that key until forced.
    d, hst, pm = _img(tmp_path); old = d / 'xmatch_status_0123456789abcdef.json'
    old.write_text(json.dumps(dict(MARK, params={'other': 1}))); calls = []
    monkeypatch.setattr(GCM, 'process_single_image', _psi_counting(calls))
    CM._match_one((hst, pd.DataFrame({'source_id': [1]}), {'params_meta': pm}))
    assert calls == [] and CM._xmatch_cache_status(d, pm)[0] == 'skip'              # while the mark stands: not run
    old.write_text(json.dumps({'status': 'success', 'n_matched': 40, 'params': {'other': 1}}))     # restore
    MF.invalidate()
    act, why = CM._xmatch_cache_status(d, pm)
    assert act == 'run' and 'mark' in why and 'lifted' in why, (act, why)
    name, n, err = CM._match_one((hst, pd.DataFrame({'source_id': [1]}), {'params_meta': pm}))
    st = json.loads((d / f'xmatch_status_{MF.key_for(pm)}.json').read_text())
    assert err is None and n == 2 and len(calls) >= 1 and st['status'] == 'success' and 'mark_copied_from' not in st and 'marked_by' not in st
    MF.clear()
