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
                   marked_by='mark_action_tr2.py (12-25, Kevin decision 3)', previous={'status': 'success', 'n_matched': 40})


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
