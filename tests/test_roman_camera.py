"""12-09 (Roman-in-BP3M step 1): bp3m.pipeline.roman_camera.

  * equality with the calibration's evaluator jsolve.camera_dpix to < 1 uas on a frozen fixture (tests/data/roman_camera_1209,
    synthetic theta on the test1_L layout + a colour block; built by make_fixture.py from the calibration's jsolve, read-only),
    and on the shipped product check parquet once the product exists (skipped until then);
  * BAM variant selection (BAM 0012 base, BAM 0009 = e1 terms added; an unknown BAM or e1 detections without e1 terms refused);
  * the error model applies a(m) and the floor exactly once (bins, interpolation, clamping, n >= 20; corr never on the diagonal);
  * missing fields / wrong schema / sha / layout and an un-opted provisional product are refused.
"""
import copy
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bp3m.pipeline import roman_camera as RC

FIX = Path(__file__).resolve().parent / 'data' / 'roman_camera_1209'
PRODUCT_DIR = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209/product')
UAS_PX = 1e-3 / 110.0                                  # 1 micro-arcsec in WFI pixels (0.11"/px)
SPLIT_TEXT = 'dataset,role\nr_synth_wfi01_f146,CAL\n'
HOLD_TEXT = 'dataset,role\nr_synth_hold_wfi01_f146,HOLDOUT\n'
ROMAN_STUB = '# synthetic frozen Roman module (test fixture)\n'


def _product(tmp, cam_edit=None, err_edit=None):
    """Assemble the synthetic product in tmp (JSONs, frozen evaluator copies, split files); returns (camera, errmodel, split_root)."""
    d = tmp / 'product'
    d.mkdir(exist_ok=True)
    cam = json.loads((FIX / 'camera_synth.json').read_text()); err = json.loads((FIX / 'errmodel_synth.json').read_text())
    if cam_edit:
        cam_edit(cam)
    if err_edit:
        err_edit(err)
    shutil.copyfile(Path(RC.__file__).parent / RC.VENDORED['file'], d / 'jsolve_synth_1209.py')
    (d / 'roman_wfi_synth_1209.py').write_text(ROMAN_STUB)
    (tmp / 'split_synth.csv').write_text(SPLIT_TEXT); (tmp / 'holdout_synth.csv').write_text(HOLD_TEXT)
    cp, ep = d / 'camera.json', d / 'errmodel.json'
    cp.write_text(json.dumps(cam)); ep.write_text(json.dumps(err))
    return cp, ep, tmp


def _load(tmp, cam_edit=None, err_edit=None, **kw):
    cp, ep, root = _product(tmp, cam_edit, err_edit)
    kw.setdefault('provisional_ok', 'synth_1209')
    return RC.RomanCamera.from_json(cp, ep, split_root=root, **kw)


def test_vendored_evaluator_is_pinned():
    f = Path(RC.__file__).parent / RC.VENDORED['file']
    assert hashlib.sha256(f.read_bytes()).hexdigest() == RC.VENDORED['sha256']
    cam = json.loads((FIX / 'camera_synth.json').read_text())
    assert cam['fixture']['reference_sha256'] == RC.VENDORED['sha256'], 'fixture built from another jsolve than the vendored one'


def test_equal_to_jsolve_camera_dpix_within_1uas(tmp_path):
    cam = _load(tmp_path)
    C = pd.read_parquet(FIX / 'check_synth.parquet')
    unc = (C.sca == 16) & (C.filt == 'F062')                   # the fixture's uncalibrated SCA x filter: refused, compared without it
    assert unc.any()
    with pytest.raises(RC.RomanCameraError, match='not calibrated'):
        r = C[unc].iloc[:1]
        cam.evaluate(r.sca.to_numpy(), r.filt.to_numpy(), r.x.to_numpy(), r.y.to_numpy(), r.mag.to_numpy(), r.col.to_numpy(), r.bam.to_numpy())
    C = C[~unc].reset_index(drop=True)
    d = cam.evaluate(C.sca.to_numpy(), C.filt.to_numpy(), C.x.to_numpy(), C.y.to_numpy(), C.mag.to_numpy(), C.col.to_numpy(),
                     C.bam.to_numpy())
    dd = np.abs(d - C[['dx', 'dy']].to_numpy())
    print(f'roman_camera vs jsolve.camera_dpix: {len(C)} rows, max |d| {dd.max():.3e} px = {dd.max() * 110e3:.3e} uas; '
          f'signal max {np.abs(C[["dx", "dy"]].to_numpy()).max():.3f} px')
    assert dd.max() < UAS_PX
    assert np.isnan(C.col).any() and (C.mag < 15).any() and (C.mag > 23).any()      # the fixture covers no-colour and clamped mags


def _v1_checks():
    """shipped check parquets of SCHEMA V1 products only (v3 products: tests/test_roman_camera_v3.py)."""
    out = []
    for chk in sorted(PRODUCT_DIR.glob('check_*.parquet')):
        cj = PRODUCT_DIR / f'roman_wfi_camera_{chk.stem[len("check_"):]}.json'
        if cj.exists() and json.loads(cj.read_text()).get('schema') == RC.SCHEMA['camera_schema']:
            out.append(chk)
    return out


@pytest.mark.skipif(not _v1_checks(), reason='no schema-v1 Roman camera product (check parquet) shipped')
def test_equal_to_shipped_check_parquet():
    chk = _v1_checks()[-1]
    ver = chk.stem[len('check_'):]
    cam = RC.RomanCamera.from_json(PRODUCT_DIR / f'roman_wfi_camera_{ver}.json', PRODUCT_DIR / f'roman_wfi_errmodel_{ver}.json',
                                   provisional_ok=ver)
    C = pd.read_parquet(chk)
    need = {'sca', 'filt', 'x', 'y', 'mag', 'col', 'bam', 'dx', 'dy'}
    assert need <= set(C.columns), f'{chk.name}: columns {sorted(C.columns)} (expected {sorted(need)})'
    d = cam.evaluate(C.sca.to_numpy(), C.filt.to_numpy(), C.x.to_numpy(), C.y.to_numpy(), C.mag.to_numpy(), C.col.to_numpy(),
                     C.bam.to_numpy())
    assert np.abs(d - C[['dx', 'dy']].to_numpy()).max() < UAS_PX


def test_bam_variant_selection(tmp_path):
    cam = _load(tmp_path)
    n = 50; rng = np.random.default_rng(3)
    x, y = rng.uniform(0, 4087, n), rng.uniform(0, 4087, n)
    args = (np.full(n, 5), np.full(n, 'F146'), x, y, np.full(n, 20.0), np.full(n, np.nan))
    base = cam.evaluate(*args, 'roman_wfi_bam_0012.asdf')
    e1 = cam.evaluate(*args, '/some/crds/path/roman_wfi_bam_0009.asdf')                   # basename decides
    th = cam.theta_blocks['e1'][(5 - 1) * 6:(5 - 1) * 6 + 6]                              # SCA 5: (1, u, v) x 2 axes
    u, v = 2 * x / RC.NPIX - 1, 2 * y / RC.NPIX - 1
    want = np.c_[th[0] + th[1] * u + th[2] * v, th[3] + th[4] * u + th[5] * v]
    assert np.abs((e1 - base) - want).max() < 1e-12
    assert cam.is_e1(np.array([1, 2]), np.array(['roman_wfi_bam_0009.asdf', 'roman_wfi_bam_0012.asdf'])).tolist() == [True, False]
    with pytest.raises(RC.RomanCameraError, match='not supported'):
        cam.evaluate(*args, 'roman_wfi_bam_0013.asdf')


def _drop_e1_block(c):
    names = [b[0] for b in c['blocks']]
    i = names.index('e1'); s0, n = c['blocks'][i][1], c['blocks'][i][2]
    c['theta'] = c['theta'][:s0] + c['theta'][s0 + n:]; c['blocks'].pop(i)
    c['cfg']['terms'] = [t for t in c['cfg']['terms'] if t != 'e1']


def test_bam_0009_without_e1_terms_refused(tmp_path):
    (tmp_path / 'a').mkdir()
    with pytest.raises(RC.RomanCameraError, match='e1 terms'):        # references declare a BAM 0009 group, product has no e1
        _load(tmp_path / 'a', cam_edit=_drop_e1_block)

    def no_e1_refs(c):
        _drop_e1_block(c)
        for r in c['references'].values():
            r['bam'].pop('roman_wfi_bam_0009.asdf'); r['distortion'].pop('e1')
    (tmp_path / 'b').mkdir()
    cam = _load(tmp_path / 'b', cam_edit=no_e1_refs)
    with pytest.raises(RC.RomanCameraError, match='not supported'):
        cam.evaluate([1], ['F146'], [10.0], [10.0], [20.0], [np.nan], ['roman_wfi_bam_0009.asdf'])
    cam.evaluate([1], ['F146'], [10.0], [10.0], [20.0], [np.nan], ['roman_wfi_bam_0012.asdf'])


def test_error_model_floor_and_a_exactly_once(tmp_path):
    cam = _load(tmp_path)
    cell = json.loads((FIX / 'errmodel_synth.json').read_text())['cells']['WFI03|F158']
    fl = cell['floor_mas']
    # a(m): bins 18 1.8, 19 1.3, 20 1.0, 22 1.1, 23 0.9 (24: n = 12 < 20, not calibrated)
    mag = np.array([12.0, 18.2, 20.99, 21.3, 22.0, 23.7, 24.5, 30.0])
    a, _ = cam.a_of_m(np.full(8, 3), np.full(8, 'F158'), mag)
    assert np.allclose(a, [1.8, 1.8, 1.0, 1.05, 1.1, 0.9, 0.9, 0.9], rtol=0, atol=1e-12)
    Cp = np.zeros((8, 2, 2))
    V0 = cam.error_model(np.full(8, 3), np.full(8, 'F158'), mag, Cp)
    assert np.array_equal(V0, np.broadcast_to(fl ** 2 * np.eye(2), (8, 2, 2)))                # zero pipeline error -> floor^2 exactly
    Cp = np.tile(np.array([[4.0, 1.0], [1.0, 9.0]]), (8, 1, 1))
    V = cam.error_model(np.full(8, 3), np.full(8, 'F158'), mag, Cp)
    assert np.allclose(V, a[:, None, None] ** 2 * Cp + fl ** 2 * np.eye(2), rtol=0, atol=1e-12)
    # corr is not on the diagonal; a cell without corr returns None
    assert cam.corr_mas(3, 'F158') == 0.7 and cam.corr_mas(4, 'F158') is None
    df = pd.DataFrame(dict(sca=[3, 3], filt=['F158', 'F158'], mag=[20.5, 21.3], cov_pipe_xx=[4.0, 4.0], cov_pipe_xy=[1.0, 1.0],
                           cov_pipe_yy=[9.0, 9.0]))
    d1 = RC.apply_error_model(df, cam)
    assert np.allclose(d1.cov_xx, [4.0 + fl ** 2, 1.05 ** 2 * 4.0 + fl ** 2]) and np.allclose(d1.cov_xy, [1.0, 1.05 ** 2])
    with pytest.raises(RC.RomanCameraError, match='twice'):
        RC.apply_error_model(d1, cam)
    with pytest.raises(RC.RomanCameraError, match='not calibrated'):                            # missing SCA x filter cell
        cam.error_model([16], ['F062'], [20.0], np.zeros((1, 2, 2)))
    with pytest.raises(RC.RomanCameraError, match='not calibrated'):
        cam.evaluate([16], ['F062'], [10.0], [10.0], [20.0], [np.nan], ['roman_wfi_bam_0012.asdf'])
    with pytest.raises(RC.RomanCameraError, match='magnitude'):
        cam.error_model([3], ['F158'], [np.nan], np.zeros((1, 2, 2)))


def test_provisional_needs_explicit_opt_in(tmp_path):
    for i, ok in enumerate((None, 'other_version')):
        (tmp_path / str(i)).mkdir()
        with pytest.raises(RC.RomanCameraError, match='PROVISIONAL'):
            _load(tmp_path / str(i), provisional_ok=ok)
    (tmp_path / 'r').mkdir()

    def released(c):
        c['provisional'] = False
    with pytest.raises(RC.RomanCameraError, match='PROVISIONAL'):                               # the error model is still provisional
        _load(tmp_path / 'r', cam_edit=released, provisional_ok=None)
    (tmp_path / 'r2').mkdir()
    assert _load(tmp_path / 'r2', cam_edit=released, err_edit=lambda e: e.update(provisional=False), provisional_ok=None).provisional is False


TOP_CAMERA = list(RC.SCHEMA['camera'])


@pytest.mark.parametrize('key', TOP_CAMERA)
def test_missing_camera_key_refused(tmp_path, key):
    with pytest.raises(RC.RomanCameraError):
        _load(tmp_path, cam_edit=lambda c: c.pop(key))


@pytest.mark.parametrize('edit,match', [
    (lambda c: c['gaia_model'].pop('spec'), 'gaia_model'),
    (lambda c: c['training'].update(datasets=[]), 'datasets'),
    (lambda c: c['cfg'].pop('mag_knots'), 'cfg'),
    (lambda c: c['cfg'].pop('col_knots'), 'col'),
    (lambda c: c['references'].pop('WFI07'), 'WFI07'),
    (lambda c: c['references']['WFI02'].pop('supported'), 'references'),
    (lambda c: c['evaluator'].pop('sha256'), 'evaluator'),
    (lambda c: c.update(schema='roman_wfi_camera/2'), 'schema'),
    (lambda c: c.update(provenance_pin='v0'), 'provenance'),
    (lambda c: c['split_files'][0].update(sha256='0' * 64), 'changed'),
    (lambda c: c['holdout'].update(path='nope.csv'), 'not found'),
    (lambda c: c['evaluator'].update(sha256='1' * 64), 'sha256'),
    (lambda c: c.update(theta=c['theta'][:-1]), 'theta'),
    (lambda c: c['cfg'].update(terms=[t for t in c['cfg']['terms'] if t != 'mag']), 'dropped'),
    (lambda c: c['cfg'].update(cam_nint=c['cfg']['cam_nint'] + 1), 'layout'),
    (lambda c: c['blocks'].insert(0, ['aff', 0, 6]), 'camera blocks'),
])
def test_bad_camera_refused(tmp_path, edit, match):
    with pytest.raises(RC.RomanCameraError, match=match):
        _load(tmp_path, cam_edit=edit)


@pytest.mark.parametrize('edit,match', [
    (lambda e: e.pop('cells'), 'cells'),
    (lambda e: e['cells']['WFI01|F146'].pop('floor_mas'), 'floor_mas'),
    (lambda e: e['cells']['WFI01|F146'].pop('n_m'), 'n_m'),
    (lambda e: e.update(camera_version='other'), 'camera'),
    (lambda e: e.update(schema='x'), 'schema'),
    (lambda e: e['cells']['WFI01|F146']['n_m'].update({k: 5 for k in e['cells']['WFI01|F146']['n_m']}), 'calibrated'),
])
def test_bad_errmodel_refused(tmp_path, edit, match):
    with pytest.raises(RC.RomanCameraError, match=match):
        _load(tmp_path, err_edit=edit)


def test_sha_pins_and_frozen_evaluator(tmp_path):
    cp, ep, root = _product(tmp_path)
    with pytest.raises(RC.RomanCameraError, match='pinned'):
        RC.RomanCamera.from_json(cp, ep, split_root=root, provisional_ok='synth_1209', camera_sha256='0' * 64)
    good = hashlib.sha256(cp.read_bytes()).hexdigest()
    RC.RomanCamera.from_json(cp, ep, split_root=root, provisional_ok='synth_1209', camera_sha256=good)
    (cp.parent / 'jsolve_synth_1209.py').write_text('# edited\n')
    with pytest.raises(RC.RomanCameraError, match='frozen module'):
        RC.RomanCamera.from_json(cp, ep, split_root=root, provisional_ok='synth_1209')
    (cp.parent / 'jsolve_synth_1209.py').unlink()
    with pytest.raises(RC.RomanCameraError, match='not found'):
        RC.RomanCamera.from_json(cp, ep, split_root=root, provisional_ok='synth_1209')


def test_instrument_config_wfi():
    from bp3m.instrument_config import get_instrument_config, INSTRUMENT_CONFIG
    assert all(INSTRUMENT_CONFIG[('WFI', f'WFI{d:02d}')]['pixel_scale'] == 0.11 for d in range(1, 19))
    assert get_instrument_config('WFI', 'WFI07')['pixel_scale'] == 0.11
