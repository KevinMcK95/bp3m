"""Audit review 97 item 1 (12-25): two kinds of mark.
 'exposure' (moving target, trailed stars): the exposure is unusable.  No match, no seed, no label, no reader, any key.
 'match'    (the 296 spike matches): the MATCH of one key was false, the exposure may be good.  The verdict holds for
            that key's file only: no reader and no label takes that key's match; the image MAY be matched again (own
            search, retry, group pass); a new solution within 5 px of the marked shift (when the mark stores one) is
            refused; another key's good match stays readable (legacy_ngc4258_00 j96h16miq: one key marked, others good).
The kind is explicit ('mark_kind') or derived from the records the marking tools wrote; an unknown kind is an error."""
import json, importlib.util, pathlib
import pandas as pd, pytest

_sp = importlib.util.spec_from_file_location('_t3_helpers', pathlib.Path(__file__).with_name('test_fixes3_1129.py'))
T3 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(T3)
import gaia_cross_match.cross_match as GCM
from bp3m.pipeline import cross_match as CM
from bp3m.pipeline import xmatch_groups as XG
from bp3m import match_files as MF
from bp3m import marked as MK

EXPO = dict(status='failed', n_matched=0, reason='exposure with trailed stars', marked_by='mark_action_tr2.py (12-25, Kevin decision 3)', trailed_stars={'m_major_px': 3.1})
MATCH = dict(status='failed', n_matched=0, reason='absolute brightness: +9.97 mag', marked_by='mark_action.py (12-24, Kevin decision 3)', abs_brightness={'verdict': 'reject', 'value': 9.97})


def _img(tmp_path, name):
    MF.clear(); d = T3._image(tmp_path, name); p = T3._params(T3.V4)
    hst = {'root': str(d), 'flc': str(d / f'{name}_flc.fits'), 'catalog': str(d / f'{name}_flc_catalog.fits')}
    return d, hst, dict(p, gdc_id=CM.catalog_gdc_id(hst['catalog'])), p


def _psi(calls, xt=0.0):
    def psi(hst, gaia_df, **kw):
        calls.append(1); r = pathlib.Path(hst['root'])
        pd.DataFrame({'hst_index': [0, 1], 'gaia_source_id': [128, 256]}).to_csv(r / 'matched_gaia.csv', index=False)
        pd.DataFrame({'parameter': ['x_cen', 'y_cen', 'xs_o', 'ys_o', 'A', 'B', 'C', 'D', 'xt_o', 'yt_o', 'chance_fa_prob'],
                      'value': [100.0, 100.0, 100.0, 100.0, 1.0, 0.0, 0.0, 1.0, 100.0 + xt, 100.0, 0.0]}).to_csv(r / 'transformation.csv', index=False)
        (r / 'processing_log.txt').write_text('fake\n')
    return psi


def test_kind_is_explicit_or_derived_and_unknown_is_an_error():
    assert MK.kind_of(EXPO) == 'exposure' and MK.kind_of(dict(EXPO, trailed_stars=None, moving_target={'verdict': 'fail'})) == 'exposure'
    assert MK.kind_of(MATCH) == 'match'
    assert MK.kind_of(dict(MATCH, mark_kind='exposure')) == 'exposure'            # the explicit word wins
    with pytest.raises(ValueError, match='kind'):
        MK.kind_of(dict(status='failed', marked_by='some_tool.py'))
    with pytest.raises(ValueError, match='kind'):
        MK.kind_of(dict(MATCH, mark_kind='other'))


def test_match_mark_image_is_matched_again_and_other_keys_stay_readable(tmp_path, monkeypatch):
    # j96h16miq's situation: the run's key is good, another key carries a 'match' mark
    d, hst, pm, p = _img(tmp_path, 'jmatch'); calls = []
    (d / 'xmatch_status_0123456789abcdef.json').write_text(json.dumps(MATCH))
    assert MK.exposure_mark(d) is None and not MK.is_marked(d)
    monkeypatch.setattr(GCM, 'process_single_image', _psi(calls))
    name, n, err = CM._match_one((hst, pd.DataFrame({'source_id': [1]}), {'params_meta': pm}))
    k = MF.key_for(pm); st = json.loads((d / f'xmatch_status_{k}.json').read_text())
    assert err is None and n == 2 and calls and st['status'] == 'success' and 'marked_by' not in st and 'mark_copied_from' not in st
    MF.clear(); MF.set_params(p)
    assert MF.path(d, 'matched').exists()                                # the good key is readable
    XG_seen = []
    monkeypatch.setattr(XG, 'light_groups', lambda fs, cache_path=None: XG_seen.extend(pathlib.Path(f['root']).name for f in fs) or [])
    XG.run_group_pass([hst], pd.DataFrame(), {}, lambda m: {}, {}, log=lambda *_: None)
    assert XG_seen == ['jmatch']                                         # not left out of the group pass
    MF.clear()


def test_match_mark_of_the_run_key_new_search_may_replace_it_but_not_at_the_marked_shift(tmp_path, monkeypatch, capsys):
    d, hst, pm, p = _img(tmp_path, 'jown'); k = MF.key_for(pm); sp = d / f'xmatch_status_{k}.json'
    mark = dict(MATCH, params=pm, marked_shift=[40.0, 0.0]); sp.write_text(json.dumps(mark)); calls = []
    MF.clear(); MF.set_params(p)
    assert not MF.path(d, 'matched').exists()                            # no reader takes the marked key's match
    # (1) a new solution within 5 px of the marked shift is refused; the mark stays byte for byte
    before = sp.read_text(); monkeypatch.setattr(GCM, 'process_single_image', _psi(calls, xt=42.0))
    name, n, err = CM._match_one((hst, pd.DataFrame({'source_id': [1]}), {'params_meta': pm}))
    assert err is None and n == 0 and calls and sp.read_text() == before and not (d / f'matched_gaia_{k}.csv').exists()
    assert 'marked shift' in capsys.readouterr().out
    # (2) a failed new attempt does not erase the mark either
    monkeypatch.setattr(GCM, 'process_single_image', lambda hst, gaia_df, **kw: None)
    CM._match_one((hst, pd.DataFrame({'source_id': [1]}), {'params_meta': pm})); assert sp.read_text() == before
    # (3) a new solution elsewhere is installed; the old mark is kept inside the new status
    monkeypatch.setattr(GCM, 'process_single_image', _psi(calls, xt=0.0))
    name, n, err = CM._match_one((hst, pd.DataFrame({'source_id': [1]}), {'params_meta': pm}))
    st = json.loads(sp.read_text())
    assert err is None and n == 2 and st['status'] == 'success' and 'marked_by' not in st
    assert st['superseded_mark']['marked_by'] == MATCH['marked_by'] and st['superseded_mark']['shift'] == [40.0, 0.0]
    # (4) and a later rematch still refuses the marked shift (the mark's shift is remembered)
    monkeypatch.setattr(GCM, 'process_single_image', _psi(calls, xt=38.0))
    assert MK.refuse_new_solution(sp, _mk_tr(tmp_path, 38.0)) is not None and MK.refuse_new_solution(sp, _mk_tr(tmp_path, 0.0)) is None
    MF.clear()


def _mk_tr(tmp_path, xt):
    f = tmp_path / f'tr_{xt}.csv'
    pd.DataFrame({'parameter': ['x_cen', 'y_cen', 'xs_o', 'ys_o', 'A', 'B', 'C', 'D', 'xt_o', 'yt_o'], 'value': [100.0, 100.0, 100.0, 100.0, 1.0, 0.0, 0.0, 1.0, 100.0 + xt, 100.0]}).to_csv(f, index=False)
    return f


def test_exposure_mark_still_blocks_everything(tmp_path, monkeypatch):
    d, hst, pm, p = _img(tmp_path, 'jexpo'); calls = []
    (d / 'xmatch_status_0123456789abcdef.json').write_text(json.dumps(EXPO))
    monkeypatch.setattr(GCM, 'process_single_image', _psi(calls))
    name, n, err = CM._match_one((hst, pd.DataFrame({'source_id': [1]}), {'params_meta': pm}))
    assert n == 0 and calls == [] and MK.is_marked(d)
    MF.clear(); MF.set_params(p)
    assert 'marked_failed' in MF.path(d, 'matched').name
    MF.clear()


def test_an_unknown_kind_stops_the_image_with_an_error(tmp_path, monkeypatch):
    d, hst, pm, p = _img(tmp_path, 'junk')
    (d / 'xmatch_status_0123456789abcdef.json').write_text(json.dumps(dict(status='failed', marked_by='some_tool.py')))
    with pytest.raises(ValueError, match='kind'):
        MK.marks(d)
    MF.clear()


def test_the_marked_shift_is_refused_under_every_key(tmp_path):
    # audit review 98 item 2: a false place on the sky does not become true with another key (a new GDC gives a new key;
    # the cena_ucd-320 matches pass the brightness gate).  The real sdq shift, stored under key A; key B asks.
    d = tmp_path / 'id6h06sdq'; d.mkdir()
    A, B, C = (d / f'xmatch_status_{k}.json' for k in ('aaaa000011112222', 'bbbb000011112222', 'cccc000011112222'))
    A.write_text(json.dumps(dict(MATCH, mark_kind='match', marked_shift=[-699.3, 556.7])))
    assert MK.refuse_new_solution(A, _mk_tr(tmp_path, 0.0)) is None
    tr = tmp_path / 'tr_cena.csv'
    pd.DataFrame({'parameter': ['x_cen', 'y_cen', 'xs_o', 'ys_o', 'A', 'B', 'C', 'D', 'xt_o', 'yt_o'],
                  'value': [100.0, 100.0, 100.0, 100.0, 1.0, 0.0, 0.0, 1.0, 100.0 - 698.0, 100.0 + 555.0]}).to_csv(tr, index=False)
    assert MK.refuse_new_solution(A, tr) is not None
    r = MK.refuse_new_solution(B, tr)                        # B has no status file at all
    assert r is not None and 'xmatch_status_aaaa000011112222.json' in r
    # the shift kept inside a later success of key A ('superseded_mark') still refuses, for key A and for key C
    A.write_text(json.dumps(dict(status='success', n_matched=5, superseded_mark=dict(kind='match', status_file=A.name, marked_by='m', reason='r', shift=[-699.3, 556.7]))))
    assert MK.refuse_new_solution(A, tr) is not None and MK.refuse_new_solution(C, tr) is not None
    assert MK.refuse_new_solution(C, _mk_tr(tmp_path, 0.0)) is None


def test_a_later_failure_does_not_lose_the_shift_kept_in_a_success(tmp_path, monkeypatch):
    # key A: mark with a shift -> new solution elsewhere (success keeps 'superseded_mark') -> a later rematch FAILS:
    # the failed status must still carry the marked shift, or the false place could come back.
    d, hst, pm, p = _img(tmp_path, 'jlate'); k = MF.key_for(pm); sp = d / f'xmatch_status_{k}.json'; calls = []
    sp.write_text(json.dumps(dict(MATCH, params=pm, marked_shift=[40.0, 0.0])))
    monkeypatch.setattr(GCM, 'process_single_image', _psi(calls, xt=0.0))
    CM._match_one((hst, pd.DataFrame({'source_id': [1]}), {'params_meta': pm}))
    assert json.loads(sp.read_text())['status'] == 'success'
    CM._write_xmatch_status(d, 'failed', pm, reason='later rematch found nothing')
    st = json.loads(sp.read_text())
    assert st['status'] == 'failed' and st['superseded_mark']['shift'] == [40.0, 0.0]
    assert MK.refuse_new_solution(sp, _mk_tr(tmp_path, 41.0)) is not None
    XG._write_status(d, dict(status='failed', reason='group pass bookkeeping'), path=sp)
    assert json.loads(sp.read_text())['superseded_mark']['shift'] == [40.0, 0.0]
    MF.clear()
