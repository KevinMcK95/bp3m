"""12-11: bp3m.pipeline.roman_camera, schema v3 (calib_joint_1209/PRODUCT_SCHEMA_v3.md; products v3_1211a = e1 mode 'full',
v3_1211b = e1 mode 'sixp').

  * each shipped v3 product reproduces its OWN check parquet (max |d| at float tolerance);
  * the e1 reference-file term is applied to BAM-0009 (e1 group) detections only, in the product's mode (sixp = exactly a per-SCA 6p);
  * a detection without a colour (NaN) gets colour term 0 (identical to colour = c0);
  * unknown camera / error-model schemas are refused; a full-mode product without its pixel-grid sidecar is refused;
  * the v3 error model is reporting-only and opaque (error_model() refuses); the bright cut is enforced; pinned mag columns are ~0.
Products are read from the calibration's product directory (read-only); tests needing an absent product are skipped.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from bp3m.pipeline import roman_camera as RC

PRODUCT_DIR = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209/product')
VERSIONS = {'v3_1211a': 'full', 'v3_1211b': 'sixp'}
TOL_PX = 1e-12
BAM_BASE, BAM_E1 = 'roman_wfi_bam_0012.asdf', 'roman_wfi_bam_0009.asdf'


def _have(v):
    return (PRODUCT_DIR / f'roman_wfi_camera_{v}.json').exists()


def _load(v, d=PRODUCT_DIR):
    return RC.RomanCamera.from_json(d / f'roman_wfi_camera_{v}.json', d / f'roman_wfi_errmodel_{v}.json', provisional_ok=v)


def _copy(v, tmp, skip=(), cam_edit=None, err_edit=None):
    """copy a product's files into tmp (optionally editing the JSONs / leaving files out)."""
    cam = json.loads((PRODUCT_DIR / f'roman_wfi_camera_{v}.json').read_text())
    files = [cam['evaluator']['module'], cam['evaluator']['roman_module'], cam['check']['file'], cam['e1_reference']['file'],
             f'e1ref_pix_{v}.json', f'e1ref_pix_{v}.npz', f'roman_wfi_errmodel_{v}.json']
    for f in files:
        if f not in skip and (PRODUCT_DIR / f).exists():
            shutil.copyfile(PRODUCT_DIR / f, tmp / f)
    if cam_edit:
        cam_edit(cam)
    (tmp / f'roman_wfi_camera_{v}.json').write_text(json.dumps(cam))
    if err_edit:
        e = json.loads((PRODUCT_DIR / f'roman_wfi_errmodel_{v}.json').read_text()); err_edit(e)
        (tmp / f'roman_wfi_errmodel_{v}.json').write_text(json.dumps(e))
    return tmp


def _rows(cam, n=400, seed=5, bright_ok=True):
    rng = np.random.default_rng(seed)
    det = rng.integers(1, 19, n); x = rng.uniform(0, 4087, n); y = rng.uniform(0, 4087, n)
    filt = np.array(cam.filters, dtype=object)[rng.integers(0, len(cam.filters), n)]
    lo = np.array([cam.bright_cut[f] for f in filt]) + (0.01 if bright_ok else 0.0)
    mag = rng.uniform(lo, 25.0)
    col = rng.uniform(-0.6, 0.6, n)
    return det, filt, x, y, mag, col


def test_vendored_v3_evaluator_is_pinned():
    f = Path(RC.__file__).parent / RC.VENDORED_V3['file']
    assert RC._sha256(f) == RC.VENDORED_V3['sha256']


@pytest.mark.parametrize('v', list(VERSIONS))
def test_reproduces_own_check(v):
    if not _have(v):
        pytest.skip(f'{v} not shipped yet')
    cam = _load(v)
    assert cam.schema_version == 3 and cam.e1['mode'] == VERSIONS[v]
    assert cam.check_max_abs_px() <= TOL_PX


@pytest.mark.parametrize('v', list(VERSIONS))
def test_e1_term_only_on_bam0009_rows(v):
    if not _have(v):
        pytest.skip(f'{v} not shipped yet')
    cam = _load(v); det, filt, x, y, mag, col = _rows(cam)
    d0 = cam.evaluate_raw(det, filt, x, y, mag, col, np.zeros(len(x), bool))
    d1 = cam.evaluate_raw(det, filt, x, y, mag, col, np.ones(len(x), bool))
    half = np.arange(len(x)) % 2 == 0
    dm = cam.evaluate_raw(det, filt, x, y, mag, col, half)
    assert np.array_equal(dm[~half], d0[~half]) and np.allclose(dm[half], d1[half], rtol=0, atol=TOL_PX)
    assert np.abs(d1 - d0).max() > 1e-3                                   # the e1 group really differs
    ref = cam.e1_ref_dpix(det, x, y)                                       # mode-specific shape of the reference-file term
    for s in np.unique(det):
        m = det == s; A = np.c_[np.ones(m.sum()), (x[m] - 2043.5) / 2044, (y[m] - 2043.5) / 2044]
        res = ref[m] - A @ np.linalg.lstsq(A, ref[m], rcond=None)[0]
        if VERSIONS[v] == 'sixp':
            assert np.abs(res).max() < 1e-9                                # exactly a per-SCA 6p
        else:
            assert np.abs(res).max() > 1e-3                                # full e1ref has a non-6p part
    # BAM path: base rows untouched, e1 rows = the e1 group (needs supported references; v3_1211a's references are empty -> refused)
    bam = np.where(half, BAM_E1, BAM_BASE).astype(object)
    if all(r['supported'] for r in cam.references.values()):
        de = cam.evaluate(det, filt, x, y, mag, col, bam)
        assert np.array_equal(de, dm)
    else:
        with pytest.raises(RC.RomanCameraError, match='not supported'):
            cam.evaluate(det, filt, x, y, mag, col, bam)


@pytest.mark.parametrize('v', list(VERSIONS))
def test_no_colour_row_gives_zero_colour_term(v):
    if not _have(v):
        pytest.skip(f'{v} not shipped yet')
    cam = _load(v); det, filt, x, y, mag, _ = _rows(cam); e1 = np.zeros(len(x), bool)
    c0 = float(cam.cfg['c0'])
    dn = cam.evaluate_raw(det, filt, x, y, mag, np.full(len(x), np.nan), e1)
    dz = cam.evaluate_raw(det, filt, x, y, mag, np.full(len(x), c0), e1)
    dc = cam.evaluate_raw(det, filt, x, y, mag, np.full(len(x), c0 + 0.3), e1)
    assert np.array_equal(dn, dz)
    assert np.abs(dc - dz).max() > 0                                      # the colour term is live


@pytest.mark.parametrize('v', list(VERSIONS))
def test_bright_cut_and_floor(v):
    if not _have(v):
        pytest.skip(f'{v} not shipped yet')
    cam = _load(v)
    assert cam.floor_px == pytest.approx(0.01)
    assert set(cam.bright_cut) == set(cam.filters)
    det, filt, x, y, mag, col = _rows(cam, n=20)
    mag = mag.copy(); mag[3] = cam.bright_cut[filt[3]] - 0.2
    bam = np.full(len(x), BAM_BASE, dtype=object)
    with pytest.raises(RC.RomanCameraError, match='bright cut'):
        cam.evaluate(det, filt, x, y, mag, col, bam)
    assert cam.bright_mask(filt, mag).sum() == 1


@pytest.mark.parametrize('v', list(VERSIONS))
def test_v3_error_model_is_opaque_and_refused(v):
    if not _have(v):
        pytest.skip(f'{v} not shipped yet')
    cam = _load(v)
    assert cam.errmodel_block['schema'] == 'roman_wfi_errmodel/3'
    with pytest.raises(RC.RomanCameraError, match='REPORTING ONLY'):
        cam.error_model([1], ['F146'], [20.0], np.eye(2)[None])
    with pytest.raises(RC.RomanCameraError, match='REPORTING ONLY'):
        cam.corr_mas(1, 'F146')


@pytest.mark.parametrize('v', list(VERSIONS))
def test_unknown_schemas_refused(v, tmp_path):
    if not _have(v):
        pytest.skip(f'{v} not shipped yet')
    d = _copy(v, tmp_path, cam_edit=lambda c: c.update(schema='roman_wfi_camera/9'))
    with pytest.raises(RC.RomanCameraError, match='unknown camera schema'):
        _load(v, d)
    d2 = tmp_path / 'e'; d2.mkdir()
    _copy(v, d2, err_edit=lambda e: e.update(schema='roman_wfi_errmodel/99'))
    with pytest.raises(RC.RomanCameraError, match='error-model schema'):
        _load(v, d2)


def test_full_mode_needs_sidecar(tmp_path):
    v = 'v3_1211a'
    if not _have(v):
        pytest.skip(f'{v} not shipped yet')
    d = _copy(v, tmp_path, skip=(f'e1ref_pix_{v}.json',))
    with pytest.raises(RC.RomanCameraError, match='sidecar'):
        _load(v, d)


def test_sixp_needs_coefficients(tmp_path):
    v = 'v3_1211b'
    if not _have(v):
        pytest.skip(f'{v} not shipped yet')
    d = _copy(v, tmp_path, cam_edit=lambda c: c['e1_reference'].pop('sixp_coef_px'))
    with pytest.raises(RC.RomanCameraError, match='sixp_coef_px'):
        _load(v, d)


@pytest.mark.parametrize('v', list(VERSIONS))
def test_mag_pin_violation_refused(v, tmp_path):
    if not _have(v):
        pytest.skip(f'{v} not shipped yet')

    def bump(c):
        s0 = {b: a for b, a, _n in c['blocks']}['mag']; K = len(c['cfg']['mag_knots']); nf = len(c['cfg']['filters'])
        fi = c['cfg']['filters'].index(c['cfg']['mag_pin_filters'][0]); c['theta'][s0 + ((0 * nf + fi) * 2) * K * 2] = 0.01
    d = _copy(v, tmp_path, cam_edit=bump)
    with pytest.raises(RC.RomanCameraError, match='pinned'):
        _load(v, d)
