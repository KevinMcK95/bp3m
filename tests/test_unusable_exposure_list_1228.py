"""12-28 (audit review 356 item 2): an exposure marked in ONE field is unusable in every field that holds it."""
import json
import pytest
from bp3m import marked as MK
from bp3m import match_files as MF


def _copy(root, field, image, **st):
    d = root / field / 'HST' / 'mastDownload' / 'HST' / image; d.mkdir(parents=True)
    (d / 'xmatch_status_k1.json').write_text(json.dumps({'status': 'success', 'n_matched': 9, **st}))
    return d


@pytest.fixture
def lst(tmp_path, monkeypatch):
    p = tmp_path / 'unusable_exposures.csv'; p.write_text('image,marked_in,marked_by,reason\nj8bad001q,FA,tool,trailed stars\n')
    monkeypatch.setattr(MK, 'LIST', p); MF._MARK_CACHE.clear(); yield p; MF._MARK_CACHE.clear()


def test_a_copy_in_another_field_is_blocked_everywhere(tmp_path, lst):
    from bp3m.pipeline import residual_export as RE
    bad, good = _copy(tmp_path, 'FB', 'j8bad001q'), _copy(tmp_path, 'FB', 'j8good01q')
    assert MK.is_marked(bad) and not MK.is_marked(good) and 'FA' in MK.exposure_mark(bad)['reason']
    assert set(MF.marked_left_out(['j8bad001q_hi', 'j8good01q'], bad.parent)) == {'j8bad001q'}
    assert MF.path(bad, 'matched').name == '.no_matched_marked_failed'
    assert RE.marked_failed(tmp_path, 'FB', 'j8bad001q') is not None and RE.marked_failed(tmp_path, 'FB', 'j8good01q') is None
    with pytest.raises(RuntimeError, match='marked failed'):
        MK.refuse_success(bad, 'test')


def test_the_copied_status_of_a_listed_exposure_is_not_taken_as_lifted(tmp_path, lst):
    d = _copy(tmp_path, 'FB', 'j8bad001q'); c = {'status': 'failed', **MK.copy_fields(MK.exposure_mark(d))}
    assert not MK.lifted_copy(d, c)
    lst.write_text('image,marked_in,marked_by,reason\n'); MK._LISTED.clear()
    assert MK.lifted_copy(d, c) and not MK.is_marked(d)


def test_every_folder_of_an_exposure_is_named(tmp_path, lst):
    _copy(tmp_path, 'FA', 'j8bad001q', status='failed', marked_by='t', mark_kind='exposure'); _copy(tmp_path, 'FB', 'j8bad001q')
    assert [(f, m is not None) for f, _, m in MK.copies(tmp_path, 'j8bad001q')] == [('FA', True), ('FB', False)]


def test_a_missing_list_is_an_error_and_a_polariser_record_is_an_exposure_mark(tmp_path, monkeypatch):
    assert MK.kind_of({'status': 'failed', 'marked_by': 'mark_action_pol.py (12-28)', 'polariser': {'element': ['POL0V']}}) == 'exposure'
    monkeypatch.setattr(MK, 'LIST', tmp_path / 'none.csv')
    with pytest.raises(FileNotFoundError):
        MK.is_marked(_copy(tmp_path, 'FB', 'j8good01q'))


def test_the_shipped_list_reads():
    MK._LISTED.clear(); assert MK.listed('jept05d9q') and MK.listed('j8o813grq') and MK.listed('j8gh08a3q') and MK.listed('j8zzzzzzq') is None and len(MK._LISTED[str(MK.LIST)]) == 59
