"""12-26 (audit review 175 item 2, way 2 of author reply R391): the repaired stage-1 row matching (366bd5c) is marked per
image by a key of its own in the image record, 'stage1_match' = 'bias-0.01', and NOT by a higher LABEL_VERSION: a higher
version would make the first run on any field re-export every image of it.

a. the key is written by a stage-1 export WITHOUT an error only;
b. the field's image table and manifest carry it per image; an image without the key has an EMPTY value, no default;
d. a field with re-exported and old images side by side works;
e. an old record (no key) is still 'current': no run re-exports it by itself, and LABEL_VERSION is 2.
(c, the refusal, is in hst_dist_corr.)"""
import json, shutil
import pandas as pd
from bp3m.pipeline import residual_export as RE
from tests.test_label_export_rematch_1226 import _PCM, _field


def _old_copy(data, fit, name, new='jtest01bbq'):
    """a second fit folder whose record is that of an export made BEFORE the key existed (key removed, own name)"""
    old = fit.parent / new; shutil.copytree(fit, old)
    rec = json.loads((old / RE.IMAGE_FILE).read_text()); rec.pop('stage1_match', None); rec['image'] = new
    (old / RE.IMAGE_FILE).write_text(json.dumps(rec, indent=1))
    return old


def test_the_value_and_the_version():
    assert RE.STAGE1_MATCH == 'bias-0.01' and RE.LABEL_VERSION == 2 and RE.REMATCH_TOL_PX == 0.01


def test_a_good_export_writes_the_key(tmp_path, monkeypatch):
    monkeypatch.setattr(RE, '_pos_corr', lambda spec: _PCM())
    data, fit, name = _field(tmp_path)
    assert RE.export_gdc_labels(fit, 'F', data, name, pos_corr_model='fake:model') == 300
    rec = json.loads((fit / RE.IMAGE_FILE).read_text())
    assert rec['stage1_match'] == 'bias-0.01' and rec['stage1_error'] is None and rec['label_version'] == 2


def test_a_stage1_error_writes_no_key(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(RE, '_pos_corr', lambda spec: _PCM())
    data, fit, name = _field(tmp_path, stray=True)
    assert RE.export_gdc_labels(fit, 'F', data, name, pos_corr_model='fake:model') == 0
    rec = json.loads((fit / RE.IMAGE_FILE).read_text())
    assert rec['stage1_error'] and not rec.get('stage1_match')
    man = RE.consolidate_field('F', data, log=lambda *a: None)
    assert man['stage1_match'] == {}
    t = pd.read_csv(fit.parent / RE.FIELD_FILES['images'])
    assert 'stage1_match' not in t.columns or t.stage1_match.isna().all()


def test_a_mixed_field_carries_the_key_per_image_and_empty_for_the_old_one(tmp_path, monkeypatch):
    monkeypatch.setattr(RE, '_pos_corr', lambda spec: _PCM())
    data, fit, name = _field(tmp_path)
    RE.export_gdc_labels(fit, 'F', data, name, pos_corr_model='fake:model')
    old = _old_copy(data, fit, name)
    man = RE.consolidate_field('F', data, log=lambda *a: None)
    assert set(man['images']) == {name, old.name}
    assert man['stage1_match'] == {name: 'bias-0.01'}                                    # the old image is NOT listed
    t = pd.read_csv(fit.parent / RE.FIELD_FILES['images'], dtype=str, keep_default_na=False).set_index('image')
    assert t.loc[name, 'stage1_match'] == 'bias-0.01' and t.loc[old.name, 'stage1_match'] == ''     # empty, no default
    # and the other order of consolidation (old image first, the re-exported one added later: the carried-over path)
    shutil.rmtree(fit); man = RE.consolidate_field('F', data, log=lambda *a: None)
    assert man['stage1_match'] == {}
    data2, fit2, name2 = _field(tmp_path / 'again') if (tmp_path / 'again').mkdir() is None else None
    shutil.copytree(fit2, fit); shutil.rmtree(data2)
    RE.export_gdc_labels(fit, 'F', data, name, pos_corr_model='fake:model')
    man = RE.consolidate_field('F', data, log=lambda *a: None)
    assert man['stage1_match'] == {name: 'bias-0.01'}
    t = pd.read_csv(fit.parent / RE.FIELD_FILES['images'], dtype=str, keep_default_na=False).set_index('image')
    assert t.loc[name, 'stage1_match'] == 'bias-0.01' and t.loc[old.name, 'stage1_match'] == ''


def test_an_old_export_is_not_exported_again_by_itself(tmp_path, monkeypatch):
    monkeypatch.setattr(RE, '_pos_corr', lambda spec: _PCM())
    data, fit, name = _field(tmp_path)
    RE.export_gdc_labels(fit, 'F', data, name, pos_corr_model='fake:model')
    old = _old_copy(data, fit, name)
    assert RE.export_is_current(old) and RE.export_is_current(fit)
    assert RE.stale_exports('F', data) == []
    called = []
    monkeypatch.setattr(RE, 'export_gdc_labels', lambda *a, **k: called.append(a) or 0)
    before = (old / RE.IMAGE_FILE).read_bytes()
    RE.export_field('F', data, workers=1, log=lambda *a: None)
    assert called == [] and (old / RE.IMAGE_FILE).read_bytes() == before
