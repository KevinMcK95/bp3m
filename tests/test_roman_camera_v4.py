"""12-11: bp3m.pipeline.roman_camera, schema /4 (calib_joint_1209/PRODUCT_SCHEMA_v4.md): the v3 camera + the applied error model
roman_wfi_errmodel/4 (calib scripts/jerr_v2.py, k_interp 'linear_in_m_at_bin_centres, clamped'), new_cov = K raw_cov K + diag(floor_x^2, floor_y^2) in detector px^2.

  * the shipped v3_1211c product reproduces its OWN check parquet (max |d| at float tolerance);
  * error_model() == jerr_v2.var_pix (the calibration's own function) on sample rows (the shipped model, and a synthetic /4 model);
  * colour-class routing: finite colour -> 'col' cell, NaN colour -> 'nocol' cell (its own class), never mixed;
  * k(m) is CONTINUOUS in m: np.interp(m, b + 0.5, k_b) at the detection's own magnitude, linear between calibrated bin centres;
    magnitudes outside the calibrated centres are CLAMPED to the end values (m below the first centre -> first k, above the last centre
    -> last k, incl. m < 14 and m > 26); the floor is constant; non-finite magnitudes and missing cells are hard errors (no fallback);
  * an error model without k_interp = 'linear_in_m_at_bin_centres, clamped' is refused (jerr v1 step-in-bin models);
  * the schema-v1 error-model API (a_of_m, corr_mas, cov_pipe_mas2) is refused on /4; apply_error_model applies it once only;
  * malformed /4 error models are refused by the loader.
Loader tests that need a /4 product run on a synthetic /4 product built from v3_1211b (else v3_1211a) (camera re-labelled /4 + a synthetic
roman_wfi_errmodel/4) until v3_1211c exists; tests of the shipped v3_1211c are skipped while it is absent.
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
V4 = 'v3_1211c'
FLOAT_TOL = 1e-14          # relative, on variances


def _jerr():
    spec = importlib.util.spec_from_file_location('calib_jerr_v2', CALIB / 'scripts' / 'jerr_v2.py')
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


J = _jerr()
FILTERS = ['F062', 'F087', 'F106', 'F129', 'F146', 'F158', 'F184', 'F213']


def _have(v):
    return (PRODUCT_DIR / f'roman_wfi_camera_{v}.json').exists() and (PRODUCT_DIR / f'roman_wfi_errmodel_{v}.json').exists()


def _synthetic_cells(seed=3, filters=FILTERS):
    """every SCA x filter x class, x/y separate; k bins a random contiguous run inside 14..25, k and floors all distinct."""
    rng = np.random.default_rng(seed); cells = {}
    for d in range(1, 19):
        for f in filters:
            for q in ('col', 'nocol'):
                c = {}
                for ax in ('x', 'y'):
                    lo = int(rng.integers(14, 19)); hi = int(rng.integers(lo, 26))
                    c[ax] = dict(k={str(b): float(rng.uniform(0.8, 2.5)) for b in range(lo, hi + 1)},
                                 floor_px=float(rng.uniform(0.002, 0.03)), n=100, clip_frac=0.01, converged=True)
                cells[f'WFI{d:02d}|{f}|{q}'] = c
    return cells


def _rows(n=3000, seed=11, filters=FILTERS):
    rng = np.random.default_rng(seed)
    det = rng.integers(1, 19, n); filt = np.array(filters, dtype=object)[rng.integers(0, len(filters), n)]
    mag = rng.uniform(11.0, 28.0, n)                                   # deliberately beyond 14..26 on both sides
    col = np.where(rng.random(n) < 0.6, rng.uniform(-0.5, 1.5, n), np.nan)
    sx = rng.uniform(0.003, 0.2, n); sy = rng.uniform(0.003, 0.2, n)
    return det, filt, mag, col, sx, sy


# ── pure error-model function vs jerr (no product needed) ──────────────────────────────────────────────────────────────────────
def test_em4_matches_jerr_var_pix_synthetic():
    cells = _synthetic_cells(); det, filt, mag, col, sx, sy = _rows()
    ref = J.var_pix(dict(cells=cells, version='syn', k_interp=J.K_INTERP), det, filt, mag, col, sx, sy)
    got = RC.em4_var_px(cells, det, filt, mag, col, sx ** 2, sy ** 2)
    assert np.isfinite(ref).all()
    assert np.max(np.abs(got - ref) / ref) <= FLOAT_TOL


def test_jerr_constants_match_loader():
    assert (J.MB_LO, J.MB_HI) == (RC.EM4_MB_LO, RC.EM4_MB_HI)
    assert J.SCHEMA in RC.SCHEMA_V4['errmodel_schemas']
    assert J.K_INTERP == RC.EM4_K_INTERP == 'linear_in_m_at_bin_centres, clamped'


def test_colour_class_routing():
    cells = {'WFI03|F146|col': dict(x=dict(k={'18': 2.0}, floor_px=0.0), y=dict(k={'18': 3.0}, floor_px=0.0)),
             'WFI03|F146|nocol': dict(x=dict(k={'18': 5.0}, floor_px=0.0), y=dict(k={'18': 7.0}, floor_px=0.0))}
    col = np.array([0.3, np.nan, -2.0, np.inf, -np.inf])                # +-inf counts as no colour (not finite), as in jerr
    K, F, keys = RC.em4_kf(cells, ['WFI03'] * 5, ['F146'] * 5, np.full(5, 18.4), col)
    assert list(keys) == ['WFI03|F146|col', 'WFI03|F146|nocol', 'WFI03|F146|col', 'WFI03|F146|nocol', 'WFI03|F146|nocol']
    assert np.array_equal(K, [[2, 3], [5, 7], [2, 3], [5, 7], [5, 7]])
    assert list(J.cls_of(col)) == ['col', 'nocol', 'col', 'nocol', 'nocol']
    # a missing class cell is a hard error, never routed to the other class
    with pytest.raises(RC.RomanCameraError, match='no cell WFI03\\|F146\\|nocol'):
        RC.em4_kf({'WFI03|F146|col': cells['WFI03|F146|col']}, ['WFI03'], ['F146'], [18.0], [np.nan])


def test_k_continuous_in_m_and_clamped_as_jerr_v2():
    kx = {'17': 1.2, '18': 1.6, '20': 2.4}                              # calibrated centres 17.5, 18.5, 20.5 (bin 19 absent)
    cells = {'WFI09|F087|col': dict(x=dict(k=kx, floor_px=0.01), y=dict(k={'16': 1.1}, floor_px=0.02))}
    mag = np.array([5.0, 13.99, 14.0, 17.0, 17.5, 17.75, 18.0, 18.5, 19.0, 19.5, 20.5, 20.9, 26.0, 40.0])
    n = len(mag)
    K, F, _ = RC.em4_kf(cells, [9] * n, ['F087'] * n, mag, np.zeros(n))
    # linear in m between centres (17.5 -> 1.2, 18.5 -> 1.6, 20.5 -> 2.4), clamped beyond 17.5 and 20.5
    want = np.array([1.2, 1.2, 1.2, 1.2, 1.2, 1.3, 1.4, 1.6, 1.8, 2.0, 2.4, 2.4, 2.4, 2.4])
    assert np.allclose(K[:, 0], want, rtol=0, atol=1e-14)
    assert np.all(K[:, 1] == 1.1) and np.all(F[:, 0] == 0.01) and np.all(F[:, 1] == 0.02)
    # continuity: no step at integer magnitudes (the jerr v1 step-in-bin rule jumped there)
    e = 1e-9; Kl, _, _ = RC.em4_kf(cells, [9] * 2, ['F087'] * 2, [19.0 - e, 19.0 + e], [0.0, 0.0])
    assert abs(Kl[1, 0] - Kl[0, 0]) < 1e-8
    em = dict(cells=cells, k_interp=J.K_INTERP)
    ref = J.var_pix(em, [9] * n, ['F087'] * n, mag, np.zeros(n), np.full(n, 0.05), np.full(n, 0.07))
    got = RC.em4_var_px(cells, [9] * n, ['F087'] * n, mag, np.zeros(n), np.full(n, 0.05) ** 2, np.full(n, 0.07) ** 2)
    assert np.max(np.abs(got - ref) / ref) <= FLOAT_TOL
    with pytest.raises(RC.RomanCameraError, match='non-finite'):
        RC.em4_kf(cells, [9], ['F087'], [np.nan], [0.0])


# ── synthetic /4 product (v3_1211b camera re-labelled /4 + synthetic errmodel) ──────────────────────────────────────────────────
def _make_v4(tmp, cells=None, cam_edit=None, err_edit=None, src=None):
    src = src or SRC
    cam = json.loads((PRODUCT_DIR / f'roman_wfi_camera_{src}.json').read_text())
    for f in (cam['evaluator']['module'], cam['evaluator']['roman_module'], cam['check']['file'], cam['e1_reference']['file'],
              f'e1ref_pix_{src}.json', f'e1ref_pix_{src}.npz'):
        if (PRODUCT_DIR / f).exists():
            shutil.copyfile(PRODUCT_DIR / f, tmp / f)
    cam['schema'] = 'roman_wfi_camera/4'
    cam['weights'] = dict(mode='errmodel', errmodel_file=f'roman_wfi_errmodel_{src}.json', errmodel_version='syn', rule='synthetic test')
    err = dict(schema='roman_wfi_errmodel/4', version=src, provisional=True, camera_version=cam['version'], k_interp=J.K_INTERP,
               cells=cells if cells is not None else _synthetic_cells(filters=cam['cfg']['filters']))
    if cam_edit:
        cam_edit(cam)
    if err_edit:
        err_edit(err)
    (tmp / f'roman_wfi_camera_{src}.json').write_text(json.dumps(cam))
    (tmp / f'roman_wfi_errmodel_{src}.json').write_text(json.dumps(err))
    return RC.RomanCamera.from_json(tmp / f'roman_wfi_camera_{src}.json', tmp / f'roman_wfi_errmodel_{src}.json', provisional_ok=src)


SRC = next((v for v in ('v3_1211b', 'v3_1211a') if (PRODUCT_DIR / f'roman_wfi_camera_{v}.json').exists()), None)   # v3 camera base
needs_v3b = pytest.mark.skipif(SRC is None, reason='no v3 camera product to build a synthetic /4 product from')


@needs_v3b
def test_synthetic_v4_loads_and_applies(tmp_path):
    cam = _make_v4(tmp_path)
    assert cam.schema_version == 4 and cam.floor_px is None
    assert cam.check_max_abs_px() <= 1e-12                             # camera part identical to the v3 source
    det, filt, mag, col, sx, sy = _rows(filters=cam.filters)
    C = np.zeros((len(mag), 2, 2)); C[:, 0, 0] = sx ** 2; C[:, 1, 1] = sy ** 2
    V = cam.error_model(det, filt, mag, colour=col, cov_raw_px2=C)
    ref = J.var_pix(cam.err, det, filt, mag, col, sx, sy)
    assert np.max(np.abs(V[:, [0, 1], [0, 1]] - ref) / ref) <= FLOAT_TOL and np.all(V[:, 0, 1] == 0) and np.all(V[:, 1, 0] == 0)
    # a full raw covariance maps as K C K (off-diagonal scaled by k_x k_y, floor on the diagonal only)
    C2 = C.copy(); C2[:, 0, 1] = C2[:, 1, 0] = 0.3 * sx * sy
    K, F, _ = cam.k_floor(det, filt, mag, col)
    V2 = cam.error_model(det, filt, mag, colour=col, cov_raw_px2=C2)
    assert np.allclose(V2[:, 0, 1], K[:, 0] * K[:, 1] * C2[:, 0, 1], rtol=1e-14, atol=0)
    assert np.allclose(V2[:, [0, 1], [0, 1]], V[:, [0, 1], [0, 1]], rtol=1e-14, atol=0)


@needs_v3b
def test_v1_errapi_refused_and_apply_once(tmp_path):
    cam = _make_v4(tmp_path)
    C = np.tile(np.eye(2) * 1e-3, (3, 1, 1))
    with pytest.raises(RC.RomanCameraError, match='schema-v1 error-model API'):
        cam.a_of_m([1, 2, 3], ['F087'] * 3, [18.0] * 3)
    with pytest.raises(RC.RomanCameraError, match='schema-v1 error-model API'):
        cam.corr_mas(1, 'F087')
    with pytest.raises(RC.RomanCameraError, match='pass colour= and cov_raw_px2='):
        cam.error_model([1, 2, 3], ['F087'] * 3, [18.0] * 3, C)
    with pytest.raises(RC.RomanCameraError, match='pass colour= and cov_raw_px2='):
        cam.error_model([1, 2, 3], ['F087'] * 3, [18.0] * 3, cov_raw_px2=C)    # colour must be explicit
    df = pd.DataFrame(dict(sca=[1, 2, 3], filt=['F087', 'F146', 'F213'], mag=[15.0, 19.2, 24.0], colour=[0.1, np.nan, 0.4],
                           cov_raw_px_xx=[1e-3, 2e-3, 3e-3], cov_raw_px_xy=[0.0, 0.0, 0.0], cov_raw_px_yy=[4e-3, 5e-3, 6e-3]))
    out = RC.apply_error_model(df, cam)
    ref = J.var_pix(cam.err, df.sca, df.filt, df.mag, df.colour, np.sqrt(df.cov_raw_px_xx), np.sqrt(df.cov_raw_px_yy))
    assert np.allclose(out[['cov_px_xx', 'cov_px_yy']].to_numpy(), ref, rtol=1e-14, atol=0)
    with pytest.raises(RC.RomanCameraError, match='refusing to apply it twice'):
        RC.apply_error_model(out, cam)


@needs_v3b
@pytest.mark.parametrize('bad, match', [
    (lambda e: e['cells'].update({'WFI19|F087|col': e['cells']['WFI01|F087|col']}), 'cell key'),
    (lambda e: e['cells'].update({'WFI01|F999|col': e['cells']['WFI01|F087|col']}), 'cell key'),
    (lambda e: e['cells'].update({'WFI01|F087|blue': e['cells']['WFI01|F087|col']}), 'cell key'),
    (lambda e: e['cells']['WFI01|F087|col'].pop('y'), 'axis y missing'),
    (lambda e: e['cells']['WFI01|F087|col']['x']['k'].update({'13': 1.0}), 'k bins outside'),
    (lambda e: e['cells']['WFI01|F087|col']['x']['k'].update({'18': -1.0}), 'k <= 0'),
    (lambda e: e['cells']['WFI01|F087|col']['x'].update(floor_px=-0.01), 'floor_px'),
    (lambda e: e.update(schema='roman_wfi_errmodel/3'), 'schema'),
    (lambda e: e.update(camera_version='other'), 'error model for camera'),
    (lambda e: e.pop('k_interp'), 'missing'),
    (lambda e: e.update(k_interp='step_in_bin'), 'k_interp'),
])
def test_malformed_v4_errmodel_refused(tmp_path, bad, match):
    with pytest.raises(RC.RomanCameraError, match=match):
        _make_v4(tmp_path, err_edit=bad)


@needs_v3b
def test_v4_weights_block_checked(tmp_path):
    with pytest.raises(RC.RomanCameraError, match='weights'):
        _make_v4(tmp_path, cam_edit=lambda c: c['weights'].update(mode='floor'))
    with pytest.raises(RC.RomanCameraError, match='weights'):
        _make_v4(tmp_path, cam_edit=lambda c: c['weights'].update(errmodel_file='roman_wfi_errmodel_other.json'))


@needs_v3b
def test_missing_cell_at_apply_is_hard_error(tmp_path):
    cells = _synthetic_cells(); cells.pop('WFI05|F146|nocol')
    cam = _make_v4(tmp_path, cells=cells)
    C = np.tile(np.eye(2) * 1e-3, (1, 1, 1))
    cam.error_model([5], ['F146'], [19.0], colour=[0.2], cov_raw_px2=C)          # the col cell exists
    with pytest.raises(RC.RomanCameraError, match='no cell WFI05\\|F146\\|nocol'):
        cam.error_model([5], ['F146'], [19.0], colour=[np.nan], cov_raw_px2=C)


# ── the shipped v3_1211c product ──────────────────────────────────────────────────────────────────────────────────────────────
needs_v4 = pytest.mark.skipif(not _have(V4), reason=f'{V4} product absent (job 935)')


def _load_v4():
    return RC.RomanCamera.from_json(PRODUCT_DIR / f'roman_wfi_camera_{V4}.json', PRODUCT_DIR / f'roman_wfi_errmodel_{V4}.json',
                                    provisional_ok=V4)


@needs_v4
def test_v3_1211c_reproduces_own_check():
    cam = _load_v4()
    assert cam.schema_version == 4 and cam.meta['e1_reference']['mode'] == 'sixp'
    assert cam.check_max_abs_px() <= 1e-12


@needs_v4
def test_v3_1211c_error_model_matches_jerr():
    cam = _load_v4(); src = json.loads((PRODUCT_DIR.parent / cam.err['source']['file']).read_text())
    assert src['cells'] == cam.err['cells'] and cam.err['k_interp'] == J.K_INTERP   # the product carries the fitted model unchanged
    det, filt, mag, col, sx, sy = _rows(n=5000, filters=cam.filters)
    keep = np.array([f'WFI{d:02d}|{f}|{q}' in cam.em4_cells for d, f, q in zip(det, filt, J.cls_of(col))])
    det, filt, mag, col, sx, sy = (a[keep] for a in (det, filt, mag, col, sx, sy))
    C = np.zeros((len(mag), 2, 2)); C[:, 0, 0] = sx ** 2; C[:, 1, 1] = sy ** 2
    V = cam.error_model(det, filt, mag, colour=col, cov_raw_px2=C)
    ref = J.var_pix(src, det, filt, mag, col, sx, sy)
    assert len(mag) > 1000 and np.max(np.abs(V[:, [0, 1], [0, 1]] - ref) / ref) <= FLOAT_TOL
