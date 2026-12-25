"""Audit review 75 / 76, wiring point 2: the GDC label builder gives no label to a moving-target exposure (MTFLAG=T) whose
trail verdict (bp3m.moving_target) is not 'pass': 'fail' AND 'unknown'.  The builder judges the image itself from its files
at every consolidation (an image consolidated earlier is judged again); only the MTFLAG header value is remembered."""
import gzip, json, os, time

import numpy as np
from astropy.io import fits

from bp3m.pipeline import residual_export as RE


def _fit(root, name, t):
    d = root / name; d.mkdir(parents=True, exist_ok=True); (d / 'detections.npz').write_bytes(b'')
    with gzip.open(d / RE.LABEL_FILE, 'wt') as f:
        f.write('image,gaia_id,dx_gdc\n' + ''.join(f'{name},{4611686018427387904 + 128 * k},{0.1 * k!r}\n' for k in range(3)))
    with gzip.open(d / RE.HDR_FILE, 'wt') as f:
        f.write('image,gaia_id,pred_y\n' + ''.join(f'{name},{4611686018427387904 + 128 * k},{0.2 * k!r}\n' for k in range(3)))
    (d / RE.IMAGE_FILE).write_text(json.dumps({'image': name, 'label_version': RE.LABEL_VERSION}))
    os.utime(d / 'detections.npz', (t - 10, t - 10)); os.utime(d / RE.IMAGE_FILE, (t, t))


def _flc(data_root, field, name, mt):
    d = data_root / field / 'HST' / 'mastDownload' / 'HST' / name; d.mkdir(parents=True, exist_ok=True)
    h0 = fits.Header(); h0['MTFLAG'] = mt; h0['EXPTIME'] = 134.0; h0['ROOTNAME'] = name
    h1 = fits.Header(); h1['CD1_1'] = 0.04 / 3600; h1['CD1_2'] = 0.0; h1['CD2_1'] = 0.0; h1['CD2_2'] = 0.04 / 3600
    fits.HDUList([fits.PrimaryHDU(header=h0), fits.ImageHDU(np.zeros((2, 2)), header=h1)]).writeto(d / f'{name}_flc.fits', overwrite=True)
    return d


def _jit(d, name, rate_px_s):
    t = 2.95 + 3.0 * np.arange(45); off = rate_px_s * (t - t[0]) * 0.04 / 3600.0
    e = fits.BinTableHDU.from_columns([fits.Column('Seconds', 'E', array=t), fits.Column('RA', 'D', array=150.0 + off),
                                       fits.Column('DEC', 'D', array=np.zeros(45))]); e.header['EXPNAME'] = name[:8] + 'j'
    fits.HDUList([fits.PrimaryHDU(), e]).writeto(d / f'{name[:8]}j_jit.fits', overwrite=True)


def _images(path):
    with gzip.open(path, 'rt') as f:
        rows = f.read().splitlines()
    k = rows[0].split(',').index('image') if rows and 'image' in rows[0].split(',') else None
    return sorted({r.split(',')[k] for r in rows[1:]}) if k is not None else []


def _setup(tmp_path):
    data, F = tmp_path / 'data', 'fld'; indv = data / F / 'BP3M_indv_results'; t = time.time() - 1000
    for name, mt, rate in (('aaaa01aaq', 'F', None), ('bbbb01bbq', 'T', 0.4), ('cccc01ccq', 'T', None), ('dddd01ddq', 'T', 0.005)):
        _fit(indv, name, t); d = _flc(data, F, name, mt)
        if rate is not None: _jit(d, name, rate)
    return data, F, indv


def test_fail_and_unknown_get_no_label_and_are_named(tmp_path):
    data, F, indv = _setup(tmp_path); log = []
    man = RE.consolidate_field(F, data, log=log.append)
    for f in RE.FIELD_FILES.values():
        assert _images(indv / f) == ['aaaa01aaq', 'dddd01ddq'], f                     # not-a-moving-target and 'pass' only
    assert sorted(man['images']) == ['aaaa01aaq', 'dddd01ddq']
    ref = man['moving_target']['refused']
    assert sorted(ref) == ['bbbb01bbq', 'cccc01ccq'] and ref['bbbb01bbq']['verdict'] == 'fail' and ref['cccc01ccq']['verdict'] == 'unknown'
    assert ref['bbbb01bbq']['span_px'] > 50 and 'trail unknown' in ref['cccc01ccq']['reason']
    assert man['moving_target']['passed'] == ['dddd01ddq'] and man['mtflag'] == {'aaaa01aaq': 'F', 'bbbb01bbq': 'T', 'cccc01ccq': 'T', 'dddd01ddq': 'T'}
    txt = '\n'.join(log)
    assert 'bbbb01bbq' in txt and 'cccc01ccq' in txt and 'moving-target' in txt and '2 image(s)' in txt


def test_an_image_consolidated_before_is_judged_again(tmp_path):
    data, F, indv = _setup(tmp_path)
    RE.consolidate_field(F, data, log=lambda *_: None)
    before = gzip.open(indv / RE.FIELD_FILES['stage1'], 'rt').read().splitlines()
    assert 'dddd01ddq' in _images(indv / RE.FIELD_FILES['stage1'])
    _jit(data / F / 'HST' / 'mastDownload' / 'HST' / 'dddd01ddq', 'dddd01ddq', 0.4)     # the jitter file now shows a 53 px trail; no fit changed
    man = RE.consolidate_field(F, data, log=lambda *_: None)
    for f in RE.FIELD_FILES.values():
        assert _images(indv / f) == ['aaaa01aaq'], f
    assert 'dddd01ddq' in man['moving_target']['refused'] and 'dddd01ddq' not in man['images']
    after = gzip.open(indv / RE.FIELD_FILES['stage1'], 'rt').read().splitlines()
    assert [l for l in before if l.startswith('aaaa01aaq')] == [l for l in after if l.startswith('aaaa01aaq')]   # the other image's rows as before
    # and the other way: a jitter file that arrives later lets an 'unknown' image in
    _jit(data / F / 'HST' / 'mastDownload' / 'HST' / 'cccc01ccq', 'cccc01ccq', 0.001)
    man = RE.consolidate_field(F, data, log=lambda *_: None)
    assert _images(indv / RE.FIELD_FILES['stage1']) == ['aaaa01aaq', 'cccc01ccq'] and 'cccc01ccq' not in man['moving_target']['refused']


def test_an_image_whose_exposure_file_is_missing_is_named_not_passed_silently(tmp_path):
    data, F, indv = _setup(tmp_path); log = []
    (data / F / 'HST' / 'mastDownload' / 'HST' / 'aaaa01aaq' / 'aaaa01aaq_flc.fits').unlink()
    man = RE.consolidate_field(F, data, log=log.append)
    assert man['moving_target']['mtflag_not_read'] == ['aaaa01aaq'] and 'aaaa01aaq' in '\n'.join(log)
    assert 'aaaa01aaq' in man['images']                      # stated limit: without the exposure file MTFLAG cannot be read; the image stays and is named


def test_the_per_image_export_refuses_too(tmp_path):
    data, F, indv = _setup(tmp_path); name = 'bbbb01bbq'; d = indv / name
    (data / F / 'HST' / 'mastDownload' / 'HST' / name / f'{name}_flc_catalog.fits').write_bytes(b'')
    assert (d / RE.LABEL_FILE).exists() and (d / RE.HDR_FILE).exists()
    n = RE.export_gdc_labels(d, F, data, name)
    assert n == 0 and not (d / RE.LABEL_FILE).exists() and not (d / RE.HDR_FILE).exists()
    rec = json.loads((d / RE.IMAGE_FILE).read_text())
    assert rec['label_refused'] == 'moving_target' and rec['moving_target']['verdict'] == 'fail' and rec['label_version'] == RE.LABEL_VERSION


def test_a_refused_record_is_not_current_once_the_verdict_is_pass(tmp_path):
    """Audit review 77 (hole reproduced there): per-image export refuses an 'unknown' image and writes a current record;
    the jitter file arrives; the image must NOT sit in the manifest without rows: it is stale, by name, and exported again."""
    data, F, indv = _setup(tmp_path); name = 'cccc01ccq'; d = indv / name; img = data / F / 'HST' / 'mastDownload' / 'HST' / name
    (img / f'{name}_flc_catalog.fits').write_bytes(b''); (d / 'run_config.json').write_text('{}')
    assert RE.export_gdc_labels(d, F, data, name) == 0 and not (d / RE.LABEL_FILE).exists()
    assert RE.stale_exports(F, data, images=[name]) == []                      # still unknown: the refusal stands, nothing to redo
    man = RE.consolidate_field(F, data, log=lambda *_: None)
    assert name in man['moving_target']['refused'] and name not in man['stale_or_missing_export']
    _jit(img, name, 0.001)                                                     # the jitter file arrives: verdict 'pass'
    assert [p.name for p in RE.stale_exports(F, data, images=[name])] == [name]
    log = []; man = RE.consolidate_field(F, data, log=log.append)
    assert name in man['stale_or_missing_export'] and name not in man['images'] and name not in man['moving_target']['passed']
    assert name not in _images(indv / RE.FIELD_FILES['stage1']) and name in '\n'.join(log)
    _fit(indv, name, time.time())                                              # the normal path exports it again (stand-in: files + record)
    man = RE.consolidate_field(F, data, log=lambda *_: None)
    assert name in man['images'] and name in man['moving_target']['passed'] and name not in man['stale_or_missing_export']
    for f in RE.FIELD_FILES.values():
        assert name in _images(indv / f), f


def test_a_refused_record_is_not_current_when_the_limit_changed(tmp_path, monkeypatch):
    from bp3m import moving_target as MT
    data, F, indv = _setup(tmp_path); name = 'bbbb01bbq'; d = indv / name
    (data / F / 'HST' / 'mastDownload' / 'HST' / name / f'{name}_flc_catalog.fits').write_bytes(b''); (d / 'run_config.json').write_text('{}')
    RE.export_gdc_labels(d, F, data, name)
    assert RE.stale_exports(F, data, images=[name]) == []
    monkeypatch.setattr(MT, 'LIMIT_PX', 100.0)                                 # 53.6 px now passes
    assert [p.name for p in RE.stale_exports(F, data, images=[name])] == [name]
