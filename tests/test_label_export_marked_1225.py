"""Audit reviews 92 item 2 and 93 item 1 (12-25): an image that was MARKED failed (a keyed cross-match status with
status 'failed' and a 'marked_by' record: the 296 spike matches, the moving-target images, the exposures with trailed
stars) gets no GDC label under ANY results name.  Before, the older results names (BP3M_indv_results, _dr4, _q0*) kept the
rows, and a label build reading an old name took the images back in.  The builder reads the image's own status files at
every consolidation; nothing stored is trusted."""
import gzip, json, importlib.util, pathlib

_sp = importlib.util.spec_from_file_location('_mt_helpers', pathlib.Path(__file__).with_name('test_label_export_moving_target_1225.py'))
H = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(H)
from bp3m.pipeline import residual_export as RE

LOGOFF = lambda *_: None


def _status(data, F, name, key, **kw):
    p = data / F / 'HST' / 'mastDownload' / 'HST' / name / f'xmatch_status_{key}.json'
    p.write_text(json.dumps(dict(kw))); return p


def _mark(data, F, name, key='0123456789abcdef'):
    return _status(data, F, name, key, status='failed', n_matched=0, reason='exposure with trailed stars (named list)',
                   marked_by='mark_action_tr2.py (12-25, Kevin decision 3)', trailed_stars={'m_major_px': 3.1}, previous={'status': 'success', 'n_matched': 40})


def test_a_marked_image_gets_no_label_under_any_results_name(tmp_path):
    data, F, indv = H._setup(tmp_path); log = []
    other = data / F / 'BP3M_indv_results_q0_old'                    # a second, older results name with the same images
    import shutil; shutil.copytree(indv, other, copy_function=shutil.copy2)
    _status(data, F, 'aaaa01aaq', 'ffff000011112222', status='success', n_matched=40)      # the old key's own status: untouched
    _mark(data, F, 'aaaa01aaq')
    for root in (indv, other):
        man = RE.consolidate_field(F, data, indv_root=root, log=log.append)
        for f in RE.FIELD_FILES.values():
            assert H._images(root / f) == ['dddd01ddq'], (root.name, f)
        assert 'aaaa01aaq' not in man['images']
        r = man['marked_failed']['refused']['aaaa01aaq']
        assert r['marked_by'].startswith('mark_action_tr2.py') and 'trailed' in r['reason'] and r['status_file'] == 'xmatch_status_0123456789abcdef.json'
    assert sum('aaaa01aaq' in l and 'marked' in l and 'NO GDC label' in l for l in log) == 2


def test_an_image_marked_after_its_consolidation_is_removed(tmp_path):
    data, F, indv = H._setup(tmp_path)
    RE.consolidate_field(F, data, log=LOGOFF)
    assert 'aaaa01aaq' in H._images(indv / RE.FIELD_FILES['stage1'])
    _mark(data, F, 'aaaa01aaq')                                       # no fit changed
    man = RE.consolidate_field(F, data, log=LOGOFF)
    for f in RE.FIELD_FILES.values():
        assert H._images(indv / f) == ['dddd01ddq'], f
    assert list(man['marked_failed']['refused']) == ['aaaa01aaq']


def test_an_ordinary_failed_or_success_status_refuses_nothing(tmp_path):
    data, F, indv = H._setup(tmp_path)
    _status(data, F, 'aaaa01aaq', '0123456789abcdef', status='failed', n_matched=0, reason='no matches found')    # not marked
    _status(data, F, 'dddd01ddq', '0123456789abcdef', status='success', n_matched=40, marked_by='x')              # not failed
    (data / F / 'HST' / 'mastDownload' / 'HST' / 'dddd01ddq' / 'xmatch_status_bad.json').write_text('{not json')  # unreadable: skipped
    man = RE.consolidate_field(F, data, log=LOGOFF)
    assert sorted(man['images']) == ['aaaa01aaq', 'dddd01ddq'] and man['marked_failed']['refused'] == {}
    assert RE.marked_failed(data, F, 'aaaa01aaq') is None and RE.marked_failed(data, F, 'dddd01ddq') is None


def test_the_per_image_export_refuses_a_marked_image_and_follows_a_restore(tmp_path):
    data, F, indv = H._setup(tmp_path); name = 'aaaa01aaq'; d = indv / name
    (data / F / 'HST' / 'mastDownload' / 'HST' / name / f'{name}_flc_catalog.fits').write_bytes(b'')
    (d / 'run_config.json').write_text('{}')
    p = _mark(data, F, name)
    n = RE.export_gdc_labels(d, F, data, name)
    assert n == 0 and not (d / RE.LABEL_FILE).exists() and not (d / RE.HDR_FILE).exists()
    rec = json.loads((d / RE.IMAGE_FILE).read_text())
    assert rec['label_refused'] == 'marked_failed' and rec['marked_failed']['marked_by'].startswith('mark_action_tr2.py') and rec['label_version'] == RE.LABEL_VERSION
    assert d not in RE.stale_exports(F, data)                         # the refusal is current while the mark stands
    p.unlink()                                                        # the mark is taken back (restore)
    assert RE.refusal_outdated(d, F, data) and d in RE.stale_exports(F, data)
    man = RE.consolidate_field(F, data, log=LOGOFF)
    assert name not in man['images'] and name in man['stale_or_missing_export']      # no rows until it is exported again


# ── audit review 97: 'match' marks (the false MATCH of one key) ───────────────────────────────────────────────────
MATCHMARK = dict(status='failed', n_matched=0, reason='absolute brightness: +9.97 mag', marked_by='mark_action.py (12-24, Kevin decision 3)',
                 abs_brightness={'verdict': 'reject', 'value': 9.97})


def _own_match(data, F, indv, name, key, verdict, monkeypatch_rec):
    """The fit folder <indv>/<name> says it read key <key>; the brightness verdict of that key's matched file is <verdict>."""
    img = data / F / 'HST' / 'mastDownload' / 'HST' / name
    m = img / f'matched_gaia_{key}.csv'; m.write_text('gaia_source_id\n1\n')
    (indv / name / 'run_config.json').write_text(json.dumps({'match_files': {'images': {name: {
        'key': key, 'matched': str(m.relative_to(data)), 'status': str((img / f'xmatch_status_{key}.json').relative_to(data))}}}}))
    monkeypatch_rec[str(m)] = verdict


def test_match_mark_refuses_its_own_key_and_judges_other_keys_by_their_own_match(tmp_path, monkeypatch):
    # j96h16miq's situation: the d4k key is marked (false match); an older results name read another key
    data, F, indv = H._setup(tmp_path); verdicts = {}
    from bp3m import abs_brightness as AB
    monkeypatch.setattr(AB, 'judge_files', lambda m, flc, path=None: {'verdict': verdicts[str(m)], 'reason': 'test'})
    old_good = data / F / 'BP3M_indv_results_q0_good'; old_bad = data / F / 'BP3M_indv_results_q0_bad'
    import shutil; shutil.copytree(indv, old_good, copy_function=shutil.copy2); shutil.copytree(indv, old_bad, copy_function=shutil.copy2)
    name = 'aaaa01aaq'; mk = 'eeee000011112222'
    _status(data, F, name, mk, **MATCHMARK)
    _own_match(data, F, indv, name, mk, 'reject', verdicts)                    # the fit that read the marked key itself
    _own_match(data, F, old_good, name, '1111000011112222', 'pass', verdicts)  # another key, normal brightness
    _own_match(data, F, old_bad, name, '2222000011112222', 'reject', verdicts) # another key, false too
    assert RE.marked_failed(data, F, name) is None                             # no exposure mark: not refused everywhere
    man = RE.consolidate_field(F, data, indv_root=indv, log=LOGOFF)
    assert name not in man['images'] and man['marked_failed']['refused'][name]['kind'] == 'match'
    man = RE.consolidate_field(F, data, indv_root=old_good, log=LOGOFF)
    assert name in man['images'] and name in H._images(old_good / RE.FIELD_FILES['stage1'])       # the good old match keeps its labels
    man = RE.consolidate_field(F, data, indv_root=old_bad, log=LOGOFF)
    assert name not in man['images'] and man['marked_failed']['refused'][name]['kind'] == 'match_other_key' and man['marked_failed']['refused'][name]['verdict'] == 'reject'


def test_match_mark_other_key_that_cannot_be_judged_is_refused_and_said(tmp_path, monkeypatch):
    data, F, indv = H._setup(tmp_path); verdicts = {}; name = 'aaaa01aaq'
    from bp3m import abs_brightness as AB
    monkeypatch.setattr(AB, 'judge_files', lambda m, flc, path=None: {'verdict': verdicts[str(m)], 'reason': 'no columns'})
    _status(data, F, name, 'eeee000011112222', **MATCHMARK)
    _own_match(data, F, indv, name, '3333000011112222', 'not_judged', verdicts)
    man = RE.consolidate_field(F, data, log=LOGOFF)
    assert name not in man['images'] and man['marked_failed']['refused'][name]['verdict'] == 'not_judged'
