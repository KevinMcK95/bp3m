"""12-12: bp3m.pipeline.roman_camera, schema /5 (calib_joint_1209/PRODUCT_SCHEMA_v5.md): the v3 camera + the applied error model
roman_wfi_errmodel/5 (calib scripts/jerr_v3.py: robust binned fit, k_interp 'piecewise_linear_at_3_knots, clamped'),
new_cov = K raw_cov K + diag(floor_x^2, floor_y^2) in detector px^2, each cell x axis with its own 3 knots [bright cut, 21, faint limit].

  * em5 == jerr_v3.var_pix (the calibration's own function) on synthetic cells and on the shipped v3_1211d model (when present);
  * colour-class routing as /4 (finite colour -> col, NaN / +-inf -> nocol; a missing class cell is a hard error);
  * k(m) piecewise linear between the 3 knots and CLAMPED beyond the end knots (exact values);
  * malformed /5 models are refused (knot count / order, first knot != bright cut, k <= 0, wrong k_interp, /4-style cells);
  * the /4 API (error_model with colour= and cov_raw_px2=, k_floor, apply_error_model once) works unchanged on /5.
Loader tests run on a synthetic /5 product built from v3_1211b (else v3_1211a); tests of the shipped v3_1211d skip while it is absent.
"""
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bp3m.pipeline import roman_camera as RC

ROOT = Path(__file__).resolve().parents[1]
CALIB = ROOT / 'roman_calib' / 'calib_joint_1209'
PRODUCT_DIR = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209/product')
V5 = 'v3_1211d'
FLOAT_TOL = 1e-14


def _jerr():
    spec = importlib.util.spec_from_file_location('calib_jerr_v3', CALIB / 'scripts' / 'jerr_v3.py')
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


J = _jerr()
FILTERS = ['F062', 'F087', 'F106', 'F129', 'F146', 'F158', 'F184', 'F213']
SRC = next((v for v in ('v3_1211b', 'v3_1211a') if (PRODUCT_DIR / f'roman_wfi_camera_{v}.json').exists()), None)


def _have(v):
    return (PRODUCT_DIR / f'roman_wfi_camera_{v}.json').exists() and (PRODUCT_DIR / f'roman_wfi_errmodel_{v}.json').exists()


def _cut(src=None):
    if src is None:
        return {f: 17.0 + 0.1 * i for i, f in enumerate(FILTERS)}
    cam = json.loads((PRODUCT_DIR / f'roman_wfi_camera_{src}.json').read_text())
    return {k: float(v) for k, v in cam['bright_cut'].items() if k != 'rule'}


def _synthetic_cells(cut, seed=5, filters=FILTERS):
    rng = np.random.default_rng(seed); cells = {}
    for d in range(1, 19):
        for f in filters:
            for q in ('col', 'nocol'):
                c = {}
                for ax in ('x', 'y'):
                    kn = [cut[f], 21.0, float(rng.uniform(23.0, 25.5))]
                    c[ax] = dict(knots=kn, k=[float(v) for v in rng.uniform(0.7, 3.0, 3)], floor_px=float(rng.uniform(0.0, 0.02)), n=100)
                cells[f'WFI{d:02d}|{f}|{q}'] = c
    return cells


def _rows(n=3000, seed=13, filters=FILTERS):
    rng = np.random.default_rng(seed)
    det = rng.integers(1, 19, n); filt = np.array(filters, dtype=object)[rng.integers(0, len(filters), n)]
    mag = rng.uniform(11.0, 28.0, n)
    col = np.where(rng.random(n) < 0.6, rng.uniform(-0.5, 1.5, n), np.nan)
    sx = rng.uniform(0.003, 0.2, n); sy = rng.uniform(0.003, 0.2, n)
    return det, filt, mag, col, sx, sy


def _em(cells):
    return dict(schema=J.SCHEMA, k_interp=J.K_INTERP, version='syn', cells=cells)


def test_constants_match_jerr_v3():
    assert J.SCHEMA in RC.SCHEMA_V5['errmodel_schemas']
    assert J.K_INTERP == RC.EM5_K_INTERP == 'piecewise_linear_at_3_knots, clamped'


def test_em5_matches_jerr_v3_var_pix_synthetic():
    cells = _synthetic_cells(_cut()); det, filt, mag, col, sx, sy = _rows()
    ref = J.var_pix(_em(cells), det, filt, mag, col, sx, sy)
    K, F, _ = RC.em5_kf(cells, det, filt, mag, col)
    got = K ** 2 * np.c_[sx ** 2, sy ** 2] + F ** 2
    assert np.isfinite(ref).all() and np.max(np.abs(got - ref) / ref) <= FLOAT_TOL


def test_em5_knots_linear_and_clamped():
    cells = {'WFI04|F146|col': dict(x=dict(knots=[18.3, 21.0, 24.5], k=[2.0, 1.4, 1.1], floor_px=0.01),
                                    y=dict(knots=[18.3, 21.0, 23.0], k=[3.0, 1.0, 2.0], floor_px=0.02))}
    mag = np.array([5.0, 18.0, 18.3, 19.65, 21.0, 22.75, 24.5, 30.0]); n = len(mag)
    K, F, _ = RC.em5_kf(cells, [4] * n, ['F146'] * n, mag, np.zeros(n))
    assert np.allclose(K[:, 0], [2.0, 2.0, 2.0, 1.7, 1.4, 1.25, 1.1, 1.1], rtol=0, atol=1e-14)
    assert np.allclose(K[:, 1], [3.0, 3.0, 3.0, 2.0, 1.0, 1.875, 2.0, 2.0], rtol=0, atol=1e-14)
    assert np.all(F[:, 0] == 0.01) and np.all(F[:, 1] == 0.02)


def test_em5_colour_routing_and_missing_cell():
    c1 = dict(x=dict(knots=[17, 21, 24], k=[2, 2, 2], floor_px=0.0), y=dict(knots=[17, 21, 24], k=[3, 3, 3], floor_px=0.0))
    c2 = dict(x=dict(knots=[17, 21, 24], k=[5, 5, 5], floor_px=0.0), y=dict(knots=[17, 21, 24], k=[7, 7, 7], floor_px=0.0))
    cells = {'WFI03|F146|col': c1, 'WFI03|F146|nocol': c2}
    col = np.array([0.3, np.nan, np.inf, -np.inf])
    K, _, keys = RC.em5_kf(cells, ['WFI03'] * 4, ['F146'] * 4, np.full(4, 19.0), col)
    assert np.array_equal(K, [[2, 3], [5, 7], [5, 7], [5, 7]])
    assert list(J.cls_of(col)) == ['col', 'nocol', 'nocol', 'nocol']
    with pytest.raises(RC.RomanCameraError, match='no cell'):
        RC.em5_kf({'WFI03|F146|col': c1}, ['WFI03'], ['F146'], [19.0], [np.nan])
    with pytest.raises(RC.RomanCameraError, match='non-finite'):
        RC.em5_kf(cells, ['WFI03'], ['F146'], [np.nan], [0.1])


def _make_v5(tmp, cells=None, err_edit=None, cam_edit=None, src=None):
    src = src or SRC
    cam = json.loads((PRODUCT_DIR / f'roman_wfi_camera_{src}.json').read_text())
    for f in (cam['evaluator']['module'], cam['evaluator']['roman_module'], cam['check']['file'], cam['e1_reference']['file'],
              f'e1ref_pix_{src}.json', f'e1ref_pix_{src}.npz'):
        if (PRODUCT_DIR / f).exists():
            shutil.copyfile(PRODUCT_DIR / f, tmp / f)
    cam['schema'] = 'roman_wfi_camera/5'
    cam['weights'] = dict(mode='errmodel', errmodel_file=f'roman_wfi_errmodel_{src}.json', errmodel_version='syn', rule='synthetic test')
    err = dict(schema='roman_wfi_errmodel/5', version=src, provisional=True, camera_version=cam['version'], k_interp=J.K_INTERP,
               cells=cells if cells is not None else _synthetic_cells(_cut(src), filters=cam['cfg']['filters']))
    if cam_edit:
        cam_edit(cam)
    if err_edit:
        err_edit(err)
    (tmp / f'roman_wfi_camera_{src}.json').write_text(json.dumps(cam))
    (tmp / f'roman_wfi_errmodel_{src}.json').write_text(json.dumps(err))
    return RC.RomanCamera.from_json(tmp / f'roman_wfi_camera_{src}.json', tmp / f'roman_wfi_errmodel_{src}.json', provisional_ok=src)


needs_src = pytest.mark.skipif(SRC is None, reason='no v3 camera product to build a synthetic /5 product from')


@needs_src
def test_synthetic_v5_loads_and_applies(tmp_path):
    cam = _make_v5(tmp_path)
    assert cam.schema_version == 5 and cam.floor_px is None and cam.check_max_abs_px() <= 1e-12
    det, filt, mag, col, sx, sy = _rows(filters=cam.filters)
    C = np.zeros((len(mag), 2, 2)); C[:, 0, 0] = sx ** 2; C[:, 1, 1] = sy ** 2
    V = cam.error_model(det, filt, mag, colour=col, cov_raw_px2=C)
    ref = J.var_pix(cam.err, det, filt, mag, col, sx, sy)
    assert np.max(np.abs(V[:, [0, 1], [0, 1]] - ref) / ref) <= FLOAT_TOL and np.all(V[:, 0, 1] == 0)
    df = pd.DataFrame(dict(sca=det[:3], filt=filt[:3], mag=mag[:3], colour=col[:3], cov_raw_px_xx=sx[:3] ** 2, cov_raw_px_xy=0.0, cov_raw_px_yy=sy[:3] ** 2))
    out = RC.apply_error_model(df, cam)
    assert np.allclose(out[['cov_px_xx', 'cov_px_yy']].to_numpy(), ref[:3], rtol=1e-14, atol=0)
    with pytest.raises(RC.RomanCameraError, match='refusing to apply it twice'):
        RC.apply_error_model(out, cam)
    with pytest.raises(RC.RomanCameraError, match='schema-v1 error-model API'):
        cam.a_of_m([1], ['F087'], [18.0])


def _first(e):
    return e['cells'][sorted(e['cells'])[0]]


@needs_src
@pytest.mark.parametrize('bad, match', [
    (lambda e: _first(e)['x'].update(knots=[17.0, 21.0]), 'finite increasing knots'),
    (lambda e: _first(e)['x'].update(knots=[_first(e)['x']['knots'][0], 25.0, 21.0]), 'finite increasing knots'),
    (lambda e: _first(e)['x'].update(k=[1.0, -1.0, 1.0]), 'k > 0'),
    (lambda e: _first(e)['x'].update(knots=[10.0, 21.0, 24.0]), 'bright cut'),
    (lambda e: _first(e)['x'].update(floor_px=-0.1), 'floor_px'),
    (lambda e: _first(e)['x'].pop('knots'), 'missing'),
    (lambda e: e.update(k_interp='linear_in_m_at_bin_centres, clamped'), 'k_interp'),
    (lambda e: e.update(schema='roman_wfi_errmodel/4'), 'schema'),
])
def test_malformed_v5_refused(tmp_path, bad, match):
    with pytest.raises(RC.RomanCameraError, match=match):
        _make_v5(tmp_path, err_edit=bad)


@needs_src
def test_v5_camera_refuses_v4_errmodel_cells(tmp_path):
    def to_v4(e):
        for c in e['cells'].values():
            for ax in ('x', 'y'):
                c[ax] = dict(k={'18': 1.0}, floor_px=0.01)
    with pytest.raises(RC.RomanCameraError, match='missing'):
        _make_v5(tmp_path, err_edit=to_v4)


needs_v5 = pytest.mark.skipif(not _have(V5), reason=f'{V5} product absent (v3_1211d not built yet)')


@needs_v5
def test_v3_1211d_reproduces_own_check_and_jerr_v3():
    cam = RC.RomanCamera.from_json(PRODUCT_DIR / f'roman_wfi_camera_{V5}.json', PRODUCT_DIR / f'roman_wfi_errmodel_{V5}.json', provisional_ok=V5)
    assert cam.schema_version == 5 and cam.check_max_abs_px() <= 1e-12
    src = json.loads((PRODUCT_DIR.parent / cam.err['source']['file']).read_text())
    assert src['cells'] == cam.err['cells'] and cam.err['k_interp'] == J.K_INTERP
    det, filt, mag, col, sx, sy = _rows(n=5000, filters=cam.filters)
    keep = np.array([f'WFI{d:02d}|{f}|{q}' in cam.em4_cells for d, f, q in zip(det, filt, J.cls_of(col))])
    det, filt, mag, col, sx, sy = (a[keep] for a in (det, filt, mag, col, sx, sy))
    C = np.zeros((len(mag), 2, 2)); C[:, 0, 0] = sx ** 2; C[:, 1, 1] = sy ** 2
    V = cam.error_model(det, filt, mag, colour=col, cov_raw_px2=C)
    ref = J.var_pix(src, det, filt, mag, col, sx, sy)
    assert len(mag) > 1000 and np.max(np.abs(V[:, [0, 1], [0, 1]] - ref) / ref) <= FLOAT_TOL
