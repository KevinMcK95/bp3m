"""Audit review 97 item 2 (12-25): a stage that reads a recorded alignment (v2, CTE, pop fit, ...) must not silently
lose the detections of an image that the alignment FITTED and that was marked since.  It stops with an error naming the
images ("rerun the alignment"); BP3M_ALLOW_MARKED_IN_RECORD=1 turns the error into a WARNING."""
import json
import pytest
from bp3m import match_files as MF

EXPO = dict(status='failed', n_matched=0, reason='trailed', marked_by='mark_action_tr2.py', trailed_stars={'m_major_px': 3.0})
MATCH = dict(status='failed', n_matched=0, reason='absolute brightness', marked_by='mark_action.py (12-24, Kevin decision 3)', abs_brightness={'verdict': 'reject'})
K = 'aaaa000011112222'


def _field(tmp_path, monkeypatch, record=True):
    monkeypatch.setenv('BP3M_GAIA_RELEASE', 'dr4'); monkeypatch.delenv('BP3M_ALLOW_MARKED_IN_RECORD', raising=False); MF.clear()
    f = tmp_path / 'fld'; h = f / 'HST' / 'mastDownload' / 'HST'; imgs = {}
    for n in ('jaaa01aaq', 'jbbb01bbq'):
        (h / n).mkdir(parents=True)
        imgs[n] = {'key': K, 'kind': 'keyed', 'matched': f'fld/HST/mastDownload/HST/{n}/matched_gaia_{K}.csv', 'status': f'fld/HST/mastDownload/HST/{n}/xmatch_status_{K}.json'}
    cfg = {'gaia_release': 'dr4', 'image_names': ['jaaa01aaq_hi', 'jaaa01aaq_lo', 'jbbb01bbq_hi']}
    if record: cfg['match_files'] = {'images': imgs}
    (f / 'BP3M_results').mkdir(); p = f / 'BP3M_results' / 'run_config.json'; p.write_text(json.dumps(cfg))
    return h, p


def test_an_alignment_with_no_marked_image_is_read_as_before(tmp_path, monkeypatch):
    h, p = _field(tmp_path, monkeypatch)
    (h / 'jbbb01bbq' / 'xmatch_status_9999000011112222.json').write_text(json.dumps(MATCH))     # a 'match' mark of ANOTHER key
    assert MF.use_recorded(p, 'bp3m-v2') is True
    MF.clear()


@pytest.mark.parametrize('mark,key', [(EXPO, '9999000011112222'), (MATCH, K)])
def test_an_alignment_that_fitted_an_image_marked_since_stops(tmp_path, monkeypatch, capsys, mark, key):
    h, p = _field(tmp_path, monkeypatch)
    (h / 'jaaa01aaq' / f'xmatch_status_{key}.json').write_text(json.dumps(mark))
    with pytest.raises(SystemExit) as e:
        MF.use_recorded(p, 'bp3m-v2')
    assert 'jaaa01aaq' in str(e.value) and 'marked' in str(e.value) and 'rerun' in str(e.value) and 'jbbb01bbq' not in str(e.value)
    monkeypatch.setenv('BP3M_ALLOW_MARKED_IN_RECORD', '1')
    assert MF.use_recorded(p, 'bp3m-v2') is True
    out = capsys.readouterr().out
    assert 'WARNING' in out and 'jaaa01aaq' in out and 'BP3M_ALLOW_MARKED_IN_RECORD' in out
    MF.clear()


def test_an_old_alignment_without_a_record_is_checked_by_its_image_names(tmp_path, monkeypatch):
    h, p = _field(tmp_path, monkeypatch, record=False)
    (h / 'jaaa01aaq' / 'xmatch_status_9999000011112222.json').write_text(json.dumps(EXPO))
    with pytest.raises(SystemExit) as e:
        MF.use_recorded(p, 'bp3m-v2')
    assert 'jaaa01aaq' in str(e.value)
    MF.clear()


# ── audit review 104 item 4: an alignment that records NO key for an image with a 'match' mark ─────────────────────
@pytest.mark.parametrize('verdict,stops', [('pass', False), ('reject', True), ('not_judged', True), ('ERROR', True), ('NOFILE', True)])
def test_no_recorded_key_judges_the_unkeyed_match_by_brightness(tmp_path, monkeypatch, verdict, stops):
    # old alignments record no match key.  Their image has a 'match' mark (on a later key).  The unkeyed match they read is
    # judged by brightness; 'reject', 'cannot be judged', an error or a missing file all STOP (silence was the fault).
    from bp3m import abs_brightness as AB
    h, p = _field(tmp_path, monkeypatch, record=False)
    (h / 'jaaa01aaq' / 'xmatch_status_9999000011112222.json').write_text(json.dumps(MATCH))
    if verdict != 'NOFILE':
        (h / 'jaaa01aaq' / 'matched_gaia.csv').write_text('x\n'); (h / 'jaaa01aaq' / 'jaaa01aaq_flc.fits').write_text('')
    def judge(m, flc, path=None):
        if verdict == 'ERROR': raise KeyError('no reference')
        return {'verdict': verdict, 'reason': 'test'}
    monkeypatch.setattr(AB, 'judge_files', judge)
    if stops:
        with pytest.raises(SystemExit) as e:
            MF.use_recorded(p, 'bp3m-v2')
        assert 'jaaa01aaq' in str(e.value) and 'unkeyed' in str(e.value)
    else:
        assert MF.use_recorded(p, 'bp3m-v2') is False            # no record: legacy names, as before
    MF.clear()
