"""Roman WFI camera model for BP3M (12-09, Roman-in-BP3M step 1; design roman/ROMAN_BP3M_INTEGRATION_DESIGN_1209.md).

The camera and error model are the products of the Roman joint calibration (calib_joint_1209), schema v1
(calib_joint_1209/PRODUCT_SCHEMA_v1.md):
  product/roman_wfi_camera_<ver>.json     camera coefficients (cfg, blocks, theta in DETECTOR PIXELS) + provenance
  product/roman_wfi_errmodel_<ver>.json   per SCA x filter floor, a(m), correlated term
  product/jsolve_<ver>.py, roman_wfi_<ver>.py   frozen reference evaluator / Roman module (sha256 in the camera JSON)

One evaluator: the camera correction is jsolve.camera_dpix, VENDORED into bp3m as bp3m/pipeline/roman_jsolve_v1209.py (a verbatim
copy, sha256 VENDORED['sha256']).  A product whose frozen evaluator has another sha256 is refused (re-vendor first), so BP3M and the
calibration can never evaluate different code.  Everything else here is the product contract: schema / sha checks, BAM-group
selection, the error model and the provisional opt-in.  Every missing input is a hard error (no fallback).

  cam = RomanCamera.from_json(camera_json, errmodel_json, provisional_ok=None)
  dpix = cam.evaluate(sca, filt, x, y, mag, colour, bam)        # (n, 2) px; corrected pixel = (x + dx, y + dy)
  C = cam.error_model(sca, filt, mag, cov_pipe_mas2)            # (n, 2, 2) mas^2 = a(m)^2 C_pipe + floor^2 I   (once)
  cam.corr_mas(sca, filt)                                        # common (exposure, SCA) offset sd per axis, or None

Schema v3 (12-11, calib_joint_1209/PRODUCT_SCHEMA_v3.md; products v3_1211a, v3_1211b): the loader dispatches on the camera JSON's
`schema` ('roman_wfi_camera/1', '/3' or '/4'); any other schema is refused.  v3 adds:
  * evaluator jsolve_v3 (vendored verbatim as roman_jsolve_v1211.py, VENDORED_V3): blocks cam, fdel, ph, mag (with cfg.mag_pin_filters
    columns pinned ~0), coll / colg (colour F087-F146, c clipped to [cfg.col_lo, cfg.col_hi], NaN colour -> colour term 0), e1;
  * e1_reference: the fixed reference-file term ADDED to BAM-0009 (e1 group) detections only, mode
      'full' (v3_1211a): e1ref on a per-SCA 17 x 17 pixel grid, cubic, from the sidecar e1ref_pix_<ver>.json/.npz (written by
             calib j10e; its source sha256 must equal e1_reference.sha256); products without e1_reference.mode are 'full' (j10c era);
      'sixp' (v3_1211b): only the per-SCA 6p part, coefficients e1_reference.sixp_coef_px[WFIxx] (rows 1, u, v; columns dx, dy px);
  * bright_cut {filter: mag}: detections brighter than the cut are outside the calibrated range -> evaluate() refuses them
    (allow_bright=True to evaluate anyway, knowingly); weights.floor_px = the fixed weight floor of the calibration (cam.floor_px);
  * the v3 error model is REPORTING ONLY and is kept OPAQUE (cam.errmodel_block, versioned by its schema).  error_model() refuses it.
Schema '/4' (PRODUCT_SCHEMA_v4.md; v3_1211c on) = the v3 camera fitted with weights from, and shipped with, the error model
'roman_wfi_errmodel/4' (calib jerr.py), which IS applied:  cov_px = K C_raw K + diag(floor_x^2, floor_y^2) in DETECTOR px^2,
K = diag(k_x(m), k_y(m)), C_raw = the raw pipeline pixel covariance (diag(x_err^2, y_err^2) in the calibration -> jerr.var_pix exactly).
Cells 'WFIxx|<filter>|col' / '|nocol' (no-colour detections are their own class); errmodel.k_interp must be
'linear_in_m_at_bin_centres, clamped': k(m) = np.interp(m, b + 0.5, k_b) at the detection's own magnitude (continuous in m, linear
between the calibrated bin centres, clamped to the end values beyond the first / last centre); floor constant in magnitude.
  cam.error_model(sca, filt, mag, colour=..., cov_raw_px2=...)  (v4);  cam.k_floor(sca, filt, mag, colour)  (v4).
  cam.check_max_abs_px()     reproduces the product's own check parquet (max |d| px).
Schema '/5' (PRODUCT_SCHEMA_v5.md; v3_1211d on) = /4 with the error model 'roman_wfi_errmodel/5' (calib jerr_v3.py, robust binned fit):
same form and cells, but each cell x axis carries its own 3 knots and k values (knots = [bright cut, 21.0, faint data limit]) and
errmodel.k_interp must be 'piecewise_linear_at_3_knots, clamped': k(m) = np.interp(m, knots, k) (constant beyond the end knots).
  The /4 API (error_model with colour= and cov_raw_px2=, k_floor, apply_error_model on cov_raw_px_* columns) is unchanged.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

__all__ = ['RomanCamera', 'RomanCameraError', 'SCHEMA', 'SCHEMA_V3', 'VENDORED', 'VENDORED_V3', 'CAMERA_BLOCKS', 'CAMERA_BLOCKS_V3',
           'N_SCA', 'NPIX', 'apply_error_model']

N_SCA = 18
NPIX = 4088
CAMERA_BLOCKS = ('cam', 'fdel', 'ph', 'mag', 'col', 'e1')         # exposure blocks (aff, aff2, scaoff, scalin) are never in a product
EXPOSURE_BLOCKS = ('aff', 'aff2', 'scaoff', 'scalin')
BAM_ROLES = ('base', 'e1')
MAG_BIN_MIN, MAG_BIN_MAX, MAG_BIN_MIN_N = 14, 25, 20
DEFAULT_SPLIT_ROOT = Path('/home/jupyter-kmckinnon/data_bootes/bp3m')   # split_files / holdout paths are relative to this

# the vendored evaluator: verbatim copy of calib_joint_1209/scripts/jsolve.py (12-09 22:30 snapshot)
VENDORED = dict(module='bp3m.pipeline.roman_jsolve_v1209', file='roman_jsolve_v1209.py',
                source='/home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209/scripts/jsolve.py',
                sha256='7f16f67153e86a8e3038ff0388570e10abb3c92b67f8bd9f7460844b71601905', vendored='2026-12-09')

# ── THE schema (PRODUCT_SCHEMA_v1.md); one place to update ─────────────────────────────────────────────────────────────────
SCHEMA = {
    'camera_schema': 'roman_wfi_camera/1',
    'errmodel_schema': 'roman_wfi_errmodel/1',
    'provenance_pin': 'v1_1209',
    'camera': {'schema': str, 'version': str, 'provisional': bool, 'created': str, 'provenance_pin': str, 'gaia_model': dict,
               'training': dict, 'split_files': list, 'holdout': dict, 'references': dict, 'baseline': dict, 'cfg': dict,
               'blocks': list, 'theta': list, 'gauge': str, 'per_exposure_model': dict, 'evaluator': dict, 'known_issues': list,
               'gates': dict},
    'gaia_model': {'name': str, 'version': str, 'spec': str, 'epoch': (int, float), 'reference_domain_cut': bool},
    'training': {'sets': list, 'role': str, 'datasets': list},
    'split_file': {'path': str, 'sha256': str},
    'holdout': {'path': str, 'sha256': str},
    'baseline': {'vframe_centre_v2v3_arcsec': list, 'reference_wcs': list, 'distortion': list, 'bam': str},
    'cfg': {'terms': list, 'cam_nint': int, 'fdeg': int, 'nh': int, 'ref_filt': str, 'filters': list, 'mag_knots': list,
            'm0': (int, float), 'colour': dict},
    'cfg_col': {'col_knots': list, 'c0': (int, float)},
    'colour': {'name': str, 'blue': str, 'red': str},
    'reference_sca': {'bam': dict, 'distortion': dict, 'epsf': (dict, list, str), 'supported': bool},
    'evaluator': {'module': str, 'function': str, 'sha256': str, 'roman_module': str, 'sha256_roman': str},
    'errmodel': {'schema': str, 'version': str, 'provisional': bool, 'camera_version': str, 'rule': str, 'mag': (str, dict),
                 'cells': dict},
    'errmodel_cell': {'floor_mas': (int, float), 'a_m': dict, 'n_m': dict, 'corr_mas': (int, float, type(None)), 'n_exp_corr': int},
}


# ── schema v3 (PRODUCT_SCHEMA_v3.md) ────────────────────────────────────────────────────────────────────────────────────────
VENDORED_V3 = dict(module='bp3m.pipeline.roman_jsolve_v1211', file='roman_jsolve_v1211.py',
                   source='/home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209/scripts/jsolve_v3.py',
                   sha256='78322bf97f6e954e265114a6d8f9a1dc9e8a9a404afba83c924693689a8ec094', vendored='2026-12-11')
CAMERA_BLOCKS_V3 = ('cam', 'fdel', 'ph', 'mag', 'magb', 'col', 'coll', 'colg', 'e1')
E1_MODES = ('full', 'sixp')
MAG_PIN_TOL_PX = 1e-4                                   # pinned mag(u,v) columns (prior BIG) must be ~0
SCHEMA_V3 = {
    'camera_schema': 'roman_wfi_camera/3',
    'errmodel_schemas': ('roman_wfi_errmodel/3',),      # known (opaque, reporting-only) error-model blocks for a v3 camera
    'provenance_pin': 'v1_1209',
    'camera': {'schema': str, 'version': str, 'provisional': bool, 'created': str, 'provenance_pin': str, 'gaia_model': dict,
               'training': dict, 'split_files': list, 'holdout': list, 'references': dict, 'baseline': dict, 'cfg': dict,
               'blocks': list, 'theta': list, 'magb': dict, 'colour_terms': dict, 'mag_pin': dict, 'bright_cut': dict,
               'weights': dict, 'e1_reference': dict, 'gauge': str, 'per_exposure_model': dict, 'evaluator': dict,
               'known_issues': list, 'gates': dict, 'check': dict},
    'gaia_model': {'epoch': (int, float), 'reference_domain_cut': bool},
    'training': {'sets': list, 'role': str, 'datasets': list},
    'split_file': {'path': str, 'sha256': str},
    'baseline': {'vframe_centre_v2v3_arcsec': list, 'reference_wcs': list},
    'cfg': {'terms': list, 'cam_nint': int, 'fdeg': int, 'nh': int, 'ref_filt': str, 'filters': list, 'mag_knots': list,
            'm0': (int, float), 'colour': dict},
    'cfg_colour_terms': {'c0': (int, float), 'col_lo': (int, float), 'col_hi': (int, float)},
    'colour': {'name': str, 'blue': str, 'red': str},
    'reference_sca': {'bam': dict, 'reference_files': dict, 'supported': bool},
    'weights': {'floor_px': (int, float)},
    'e1_reference': {'file': str, 'sha256': str},
    'evaluator': {'module': str, 'function': str, 'sha256': str, 'roman_module': str, 'sha256_roman': str},
    'check': {'file': str, 'sha256': str},
    'errmodel': {'schema': str, 'version': str, 'provisional': bool, 'camera_version': str},
}


# ── schema v4 (PRODUCT_SCHEMA_v4.md): v3 camera + weights from the k^2 raw + floor error model (roman_wfi_errmodel/4) ──────────
SCHEMA_V4 = {
    'camera_schema': 'roman_wfi_camera/4',
    'errmodel_schemas': ('roman_wfi_errmodel/4',),
    'weights': {'mode': str, 'errmodel_file': str, 'errmodel_version': str},
    'errmodel': {'schema': str, 'version': str, 'provisional': bool, 'camera_version': str, 'k_interp': str, 'cells': dict},
    'errmodel_axis': {'k': dict, 'floor_px': (int, float)},
}
EM4_MB_LO, EM4_MB_HI = 14, 25                            # jerr_v2.MB_LO / MB_HI: calibrated magnitude bins lie in 14..25
EM4_K_INTERP = 'linear_in_m_at_bin_centres, clamped'   # jerr_v2.K_INTERP: the only k(m) rule accepted
COLOUR_CLASSES = ('col', 'nocol')

# ── schema v5 (PRODUCT_SCHEMA_v5.md): v4 with the robust 3-knot error model (roman_wfi_errmodel/5, calib jerr_v3) ─────────────
SCHEMA_V5 = {
    'camera_schema': 'roman_wfi_camera/5',
    'errmodel_schemas': ('roman_wfi_errmodel/5',),
    'weights': SCHEMA_V4['weights'],
    'errmodel': SCHEMA_V4['errmodel'],
    'errmodel_axis': {'knots': list, 'k': list, 'floor_px': (int, float)},
}
EM5_K_INTERP = 'piecewise_linear_at_3_knots, clamped'   # jerr_v3.K_INTERP: the only k(m) rule accepted for /5
EM5_NKNOT = 3


class RomanCameraError(ValueError):
    pass


def em4_kf(cells, sca, filt, mag, colour):
    """roman_wfi_errmodel/4 per-row k and floor, (n, 2) each [axis x, y], exactly as calib jerr_v2.var_pix (k_interp
    'linear_in_m_at_bin_centres, clamped'): k(m) = np.interp(m, b + 0.5, k_b) at the detection's OWN magnitude -- continuous in m,
    linear between the calibrated bin centres b + 0.5, clamped to the end values below the first / above the last centre;
    floor constant in magnitude;
    cell 'WFIxx|<filter>|col' if the colour is finite, else 'WFIxx|<filter>|nocol' (own class).  Missing cell / non-finite mag = error."""
    mag = np.asarray(mag, float); n = len(mag)
    if not np.isfinite(mag).all():
        raise RomanCameraError('non-finite Roman magnitude in the error model')
    sca = np.broadcast_to(np.asarray(sca, dtype=object), (n,)); filt = np.broadcast_to(np.asarray(filt, dtype=object), (n,))
    cl = np.where(np.isfinite(np.broadcast_to(np.asarray(colour, float), (n,))), 'col', 'nocol')
    keys = np.array([f'{sca_name(s)}|{f}|{c}' for s, f, c in zip(sca, filt, cl)], dtype=object)
    K = np.full((n, 2), np.nan); F = np.full((n, 2), np.nan)
    for k in np.unique(keys):
        if k not in cells:
            raise RomanCameraError(f'error model: no cell {k} (no fallback)')
        m = keys == k
        for a, ax in enumerate(('x', 'y')):
            c = cells[k][ax]; kd = {int(t): float(v) for t, v in c['k'].items()}; b = np.array(sorted(kd), float)
            K[m, a] = np.interp(mag[m], b + 0.5, np.array([kd[int(t)] for t in b])); F[m, a] = float(c['floor_px'])
    return K, F, keys


def em5_kf(cells, sca, filt, mag, colour):
    """roman_wfi_errmodel/5 per-row k and floor, (n, 2) each [axis x, y], exactly as calib jerr_v3.var_pix (k_interp
    'piecewise_linear_at_3_knots, clamped'): k(m) = np.interp(m, knots, k) with the cell x axis's own 3 knots -- linear between
    knots, constant beyond the end knots; floor constant in magnitude; cells as /4.  Missing cell / non-finite mag = error."""
    mag = np.asarray(mag, float); n = len(mag)
    if not np.isfinite(mag).all():
        raise RomanCameraError('non-finite Roman magnitude in the error model')
    sca = np.broadcast_to(np.asarray(sca, dtype=object), (n,)); filt = np.broadcast_to(np.asarray(filt, dtype=object), (n,))
    cl = np.where(np.isfinite(np.broadcast_to(np.asarray(colour, float), (n,))), 'col', 'nocol')
    keys = np.array([f'{sca_name(s)}|{f}|{c}' for s, f, c in zip(sca, filt, cl)], dtype=object)
    K = np.full((n, 2), np.nan); F = np.full((n, 2), np.nan)
    for k in np.unique(keys):
        if k not in cells:
            raise RomanCameraError(f'error model: no cell {k} (no fallback)')
        m = keys == k
        for a, ax in enumerate(('x', 'y')):
            c = cells[k][ax]
            K[m, a] = np.interp(mag[m], np.asarray(c['knots'], float), np.asarray(c['k'], float)); F[m, a] = float(c['floor_px'])
    return K, F, keys


def em4_var_px(cells, sca, filt, mag, colour, var_raw_x, var_raw_y):
    """(n, 2) per-axis variance [px^2] = k_axis^2 var_raw_axis + floor_axis^2 (= jerr.var_pix)."""
    K, F, _ = em4_kf(cells, sca, filt, mag, colour); n = len(K)
    vr = np.c_[np.broadcast_to(np.asarray(var_raw_x, float), (n,)), np.broadcast_to(np.asarray(var_raw_y, float), (n,))]
    return K ** 2 * vr + F ** 2


def _sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _need(d, spec, what):
    if not isinstance(d, dict):
        raise RomanCameraError(f'{what}: expected a dict, got {type(d).__name__}')
    miss = [k for k in spec if k not in d]
    if miss:
        raise RomanCameraError(f'{what}: missing {miss}')
    bad = [(k, type(d[k]).__name__) for k, t in spec.items()
           if not isinstance(d[k], t) or (t in (int, float, (int, float)) and isinstance(d[k], bool))]
    if bad:
        raise RomanCameraError(f'{what}: wrong types {bad}')


def sca_name(sca) -> str:
    """'WFI07' from 7 / '7' / 'WFI07'."""
    s = str(sca).upper()
    d = int(s[3:]) if s.startswith('WFI') else int(s)
    if not 1 <= d <= N_SCA:
        raise RomanCameraError(f'SCA {sca!r} outside WFI01..WFI{N_SCA:02d}')
    return f'WFI{d:02d}'


def _jsolve(V=None):
    import importlib
    V = VENDORED if V is None else V
    mod = importlib.import_module(V['module'])
    f = Path(mod.__file__)
    if _sha256(f) != V['sha256']:
        raise RomanCameraError(f'vendored evaluator {f} was edited (sha256 differs from VENDORED); re-vendor, never edit')
    return mod


class RomanCamera:
    """A loaded, checked Roman WFI camera + error model product (schema v1)."""

    def __init__(self, cam: dict, err: dict, paths: dict):
        self.schema_version = 1
        self.floor_px = None; self.bright_cut = None; self.e1 = None; self.errmodel_block = None   # v3-only attributes
        self.meta, self.err, self.paths = cam, err, paths
        self.version = cam['version']
        self.provisional = bool(cam['provisional'] or err['provisional'])
        self.cfg = cam['cfg']
        self.filters = list(self.cfg['filters'])
        self.blocks = {b: (int(s0), int(n)) for b, s0, n in cam['blocks']}
        th = np.asarray(cam['theta'], float)
        self.theta_blocks = {b: th[s0:s0 + n] for b, (s0, n) in self.blocks.items()}
        self.references = {k: v for k, v in cam['references'].items()}
        self._cells = {}
        for k, c in err['cells'].items():
            bins = sorted(int(b) for b in c['a_m'])
            bins = [b for b in bins if int(c['n_m'][str(b)]) >= MAG_BIN_MIN_N]
            if not bins:
                raise RomanCameraError(f'error model cell {k}: no calibrated magnitude bin (n >= {MAG_BIN_MIN_N})')
            self._cells[k] = dict(floor=float(c['floor_mas']), bins=np.asarray(bins, float),
                                  a=np.asarray([float(c['a_m'][str(b)]) for b in bins]),
                                  corr=None if c['corr_mas'] is None else float(c['corr_mas']))

    # ── loading ──────────────────────────────────────────────────────────────────────────────────────────────────────────
    @classmethod
    def from_json(cls, camera_json, errmodel_json, provisional_ok: "str | None" = None, camera_sha256: "str | None" = None,
                  errmodel_sha256: "str | None" = None, split_root=DEFAULT_SPLIT_ROOT):
        """Load and check a product.  provisional_ok: the product version, to accept a provisional product knowingly (explicit
        opt-in; anything else refuses it).  camera_sha256 / errmodel_sha256: pins of the two JSON files (checked when given).
        split_root: base of the relative split / hold-out paths (their sha256 are checked)."""
        cp, ep = Path(camera_json), Path(errmodel_json)
        for p in (cp, ep):
            if not p.exists():
                raise RomanCameraError(f'{p}: not found')
        if camera_sha256 is not None and _sha256(cp) != camera_sha256:
            raise RomanCameraError(f'{cp}: sha256 differs from the pinned {camera_sha256}')
        if errmodel_sha256 is not None and _sha256(ep) != errmodel_sha256:
            raise RomanCameraError(f'{ep}: sha256 differs from the pinned {errmodel_sha256}')
        cam, err = json.loads(cp.read_text()), json.loads(ep.read_text())
        sch = cam.get('schema') if isinstance(cam, dict) else None
        if sch in (SCHEMA_V3['camera_schema'], SCHEMA_V4['camera_schema'], SCHEMA_V5['camera_schema']):
            return cls._from_json_v3(cp, ep, cam, err, provisional_ok,
                                     schema_version={SCHEMA_V3['camera_schema']: 3, SCHEMA_V4['camera_schema']: 4, SCHEMA_V5['camera_schema']: 5}[sch])
        if sch != SCHEMA['camera_schema']:
            raise RomanCameraError(f'{cp.name}: unknown camera schema {sch!r} (known: {SCHEMA["camera_schema"]!r}, '
                                   f'{SCHEMA_V3["camera_schema"]!r}, {SCHEMA_V4["camera_schema"]!r}, {SCHEMA_V5["camera_schema"]!r})')
        S = SCHEMA
        _need(cam, S['camera'], f'{cp.name}')
        if cam['schema'] != S['camera_schema']:
            raise RomanCameraError(f'{cp.name}: schema {cam["schema"]!r}, expected {S["camera_schema"]!r}')
        if cam['provenance_pin'] != S['provenance_pin']:
            raise RomanCameraError(f'{cp.name}: provenance pin {cam["provenance_pin"]!r}, expected {S["provenance_pin"]!r}')
        for k in ('gaia_model', 'training', 'holdout', 'baseline', 'evaluator', 'cfg'):
            _need(cam[k], S[k], f'{cp.name} {k}')
        if not cam['training']['datasets']:
            raise RomanCameraError(f'{cp.name}: training.datasets is empty')
        if not cam['split_files']:
            raise RomanCameraError(f'{cp.name}: split_files is empty')
        for i, sf in enumerate(cam['split_files'] + [cam['holdout']]):
            _need(sf, S['split_file'], f'{cp.name} split_files[{i}]')
            f = Path(sf['path']) if Path(sf['path']).is_absolute() else Path(split_root) / sf['path']
            if not f.exists():
                raise RomanCameraError(f'{cp.name}: split / hold-out file {f} not found')
            if _sha256(f) != sf['sha256']:
                raise RomanCameraError(f'{cp.name}: {f} changed since the calibration (sha256)')
        cfg = cam['cfg']
        _need(cfg['colour'], S['colour'], f'{cp.name} cfg.colour')
        for b, f in (('ref_filt', cfg['ref_filt']), ('colour.blue', cfg['colour']['blue']), ('colour.red', cfg['colour']['red'])):
            if f not in cfg['filters']:
                raise RomanCameraError(f'{cp.name}: cfg {b} {f!r} not in cfg.filters')
        # blocks: camera blocks only, contiguous from 0, sizes = the evaluator's Design, and exactly the camera terms of cfg.terms
        names = [b[0] for b in cam['blocks']]
        if any(b in EXPOSURE_BLOCKS for b in names) or any(b not in CAMERA_BLOCKS for b in names) or len(set(names)) != len(names):
            raise RomanCameraError(f'{cp.name}: blocks {names}: camera blocks {CAMERA_BLOCKS} only, each once')
        cam_terms = [t for t in cfg['terms'] if t not in EXPOSURE_BLOCKS]
        if set(cam_terms) != set(names):
            raise RomanCameraError(f'{cp.name}: cfg.terms camera blocks {cam_terms} != product blocks {names} (a term would be dropped)')
        if 'col' in names:
            _need(cfg, S['cfg_col'], f'{cp.name} cfg (col block)')
        s = 0
        for b, s0, n in cam['blocks']:
            if int(s0) != s:
                raise RomanCameraError(f'{cp.name}: block {b} starts at {s0}, expected {s} (contiguous)')
            s += int(n)
        if s != len(cam['theta']):
            raise RomanCameraError(f'{cp.name}: theta has {len(cam["theta"])} values, blocks need {s}')
        if not np.all(np.isfinite(np.asarray(cam['theta'], float))):
            raise RomanCameraError(f'{cp.name}: non-finite theta')
        J = _jsolve()
        c2 = dict(cfg); c2['terms'] = names
        des = J.Design(c2, 1, N_SCA, cfg['filters'], 'e1' in names)
        want = {b: n for b, _s, n in des.blocks}
        got = {b: int(n) for b, _s, n in cam['blocks']}
        if want != got:
            raise RomanCameraError(f'{cp.name}: block sizes {got} differ from the evaluator layout {want}')
        # references per SCA
        refs = cam['references']
        miss = [f'WFI{d:02d}' for d in range(1, N_SCA + 1) if f'WFI{d:02d}' not in refs]
        if miss:
            raise RomanCameraError(f'{cp.name}: references missing for {miss}')
        for k, r in refs.items():
            _need(r, S['reference_sca'], f'{cp.name} references[{k}]')
            roles = set(r['bam'].values())
            if not roles <= set(BAM_ROLES) or 'base' not in roles:
                raise RomanCameraError(f'{cp.name} references[{k}]: BAM roles {sorted(roles)} (need base, optional e1)')
            if 'e1' in roles and 'e1' not in names:
                raise RomanCameraError(f'{cp.name} references[{k}]: an e1 (BAM 0009) group but no e1 terms in the product')
            for role in roles:
                if role not in r['distortion']:
                    raise RomanCameraError(f'{cp.name} references[{k}]: no distortion reference for the {role} group')
        # evaluator: the product's frozen copies exist, match their sha256, and the reference evaluator IS the vendored one
        ev = cam['evaluator']
        if ev['function'] != 'camera_dpix':
            raise RomanCameraError(f'{cp.name}: evaluator function {ev["function"]!r} (camera_dpix expected)')
        for key, sk in (('module', 'sha256'), ('roman_module', 'sha256_roman')):
            f = cp.parent / ev[key]
            if not f.exists():
                raise RomanCameraError(f'{cp.name}: frozen {key} {f} not found')
            if _sha256(f) != ev[sk]:
                raise RomanCameraError(f'{cp.name}: frozen {key} {f.name} sha256 differs from the product record')
        if ev['sha256'] != VENDORED['sha256']:
            raise RomanCameraError(f'{cp.name}: the product evaluator ({ev["sha256"][:12]}) is not the vendored one '
                                   f'({VENDORED["sha256"][:12]}, {VENDORED["file"]}); re-vendor it into bp3m first')
        # error model
        _need(err, S['errmodel'], f'{ep.name}')
        if err['schema'] != S['errmodel_schema']:
            raise RomanCameraError(f'{ep.name}: schema {err["schema"]!r}, expected {S["errmodel_schema"]!r}')
        if err['camera_version'] != cam['version']:
            raise RomanCameraError(f'{ep.name}: error model for camera {err["camera_version"]!r}, not {cam["version"]!r}')
        if not err['cells']:
            raise RomanCameraError(f'{ep.name}: no cells')
        for k, c in err['cells'].items():
            _need(c, S['errmodel_cell'], f'{ep.name} cells[{k}]')
            sca, _, flt = k.partition('|')
            if sca_name(sca) != sca or flt not in cfg['filters']:
                raise RomanCameraError(f'{ep.name}: cell key {k!r} (WFIxx|<filter of cfg.filters>)')
            if set(c['a_m']) - set(c['n_m']):
                raise RomanCameraError(f'{ep.name} cells[{k}]: a_m bins without n_m')
            if not (c['floor_mas'] >= 0 and (c['corr_mas'] is None or c['corr_mas'] >= 0)):
                raise RomanCameraError(f'{ep.name} cells[{k}]: negative floor / corr')
            if any(not (MAG_BIN_MIN <= int(b) <= MAG_BIN_MAX) or not float(a) > 0 for b, a in c['a_m'].items()):
                raise RomanCameraError(f'{ep.name} cells[{k}]: a_m bins outside {MAG_BIN_MIN}..{MAG_BIN_MAX} or a <= 0')
        # provisional: explicit opt-in by version
        if cam['provisional'] or err['provisional']:
            if provisional_ok != cam['version']:
                raise RomanCameraError(f'Roman camera {cam["version"]} is PROVISIONAL; accept it explicitly with '
                                       f'provisional_ok={cam["version"]!r} (got {provisional_ok!r})')
            print(f'  RomanCamera: PROVISIONAL product {cam["version"]} accepted (explicit opt-in)')
        return cls(cam, err, dict(camera=str(cp), errmodel=str(ep), camera_sha256=_sha256(cp), errmodel_sha256=_sha256(ep)))

    # ── schema v3 ────────────────────────────────────────────────────────────────────────────────────────────────────────────
    @classmethod
    def _from_json_v3(cls, cp: Path, ep: Path, cam: dict, err: dict, provisional_ok, schema_version=3):
        """schema v3, v4 and v5 cameras (v4 = v3 + weights from the roman_wfi_errmodel/4 error model; v5 = the same with the
        roman_wfi_errmodel/5 robust 3-knot error model)."""
        S = dict(SCHEMA_V3)
        if schema_version in (4, 5):
            SV = SCHEMA_V4 if schema_version == 4 else SCHEMA_V5
            S.update(weights=SV['weights'], errmodel=SV['errmodel'], errmodel_schemas=SV['errmodel_schemas'])
        _need(cam, S['camera'], f'{cp.name}')
        if cam['provenance_pin'] != S['provenance_pin']:
            raise RomanCameraError(f'{cp.name}: provenance pin {cam["provenance_pin"]!r}, expected {S["provenance_pin"]!r}')
        for k in ('gaia_model', 'training', 'baseline', 'cfg', 'weights', 'e1_reference', 'evaluator', 'check'):
            _need(cam[k], S[k], f'{cp.name} {k}')
        if not cam['training']['datasets'] or not cam['split_files'] or not cam['holdout']:
            raise RomanCameraError(f'{cp.name}: training.datasets, split_files and holdout must be non-empty')
        for i, sf in enumerate(cam['split_files'] + cam['holdout']):        # v3 paths are absolute
            _need(sf, S['split_file'], f'{cp.name} split_files/holdout[{i}]')
            f = Path(sf['path'])
            if not f.is_absolute() or not f.exists():
                raise RomanCameraError(f'{cp.name}: split / hold-out file {f} not found (absolute path required)')
            if _sha256(f) != sf['sha256']:
                raise RomanCameraError(f'{cp.name}: {f} changed since the calibration (sha256)')
        cfg = cam['cfg']
        _need(cfg['colour'], S['colour'], f'{cp.name} cfg.colour')
        for b, f in (('ref_filt', cfg['ref_filt']), ('colour.blue', cfg['colour']['blue']), ('colour.red', cfg['colour']['red'])):
            if f not in cfg['filters']:
                raise RomanCameraError(f'{cp.name}: cfg {b} {f!r} not in cfg.filters')
        names = [b[0] for b in cam['blocks']]
        if any(b not in CAMERA_BLOCKS_V3 for b in names) or len(set(names)) != len(names):
            raise RomanCameraError(f'{cp.name}: blocks {names}: camera blocks {CAMERA_BLOCKS_V3} only, each once')
        cam_terms = [t for t in cfg['terms'] if t not in EXPOSURE_BLOCKS]
        if set(cam_terms) != set(names):
            raise RomanCameraError(f'{cp.name}: cfg.terms camera blocks {cam_terms} != product blocks {names} (a term would be dropped)')
        if bool(cam['magb'].get('included')) != ('magb' in names):
            raise RomanCameraError(f'{cp.name}: magb.included={cam["magb"].get("included")} but blocks {names}')
        if 'coll' in names or 'colg' in names:
            _need(cfg, S['cfg_colour_terms'], f'{cp.name} cfg (colour blocks)')
            inc = cam['colour_terms'].get('included', [])
            if sorted(inc) != sorted(t for t in ('coll', 'colg') if t in names):
                raise RomanCameraError(f'{cp.name}: colour_terms.included {inc} != colour blocks in {names}')
        s = 0
        for b, s0, n in cam['blocks']:
            if int(s0) != s:
                raise RomanCameraError(f'{cp.name}: block {b} starts at {s0}, expected {s} (contiguous)')
            s += int(n)
        th = np.asarray(cam['theta'], float)
        if s != len(th) or not np.all(np.isfinite(th)):
            raise RomanCameraError(f'{cp.name}: theta has {len(th)} values (blocks need {s}) or is non-finite')
        J = _jsolve(VENDORED_V3)
        c2 = dict(cfg); c2['terms'] = names
        des = J.Design(c2, 1, N_SCA, cfg['filters'], 'e1' in names)
        want = {b: n for b, _s, n in des.blocks}; got = {b: int(n) for b, _s, n in cam['blocks']}
        if want != got:
            raise RomanCameraError(f'{cp.name}: block sizes {got} differ from the evaluator layout {want}')
        pins = list(cfg.get('mag_pin_filters') or [])
        if sorted(pins) != sorted(cam['mag_pin'].get('filters', [])):
            raise RomanCameraError(f'{cp.name}: cfg.mag_pin_filters {pins} != mag_pin.filters {cam["mag_pin"].get("filters")}')
        if pins:
            if 'mag' not in names:
                raise RomanCameraError(f'{cp.name}: mag_pin without a mag block')
            s0 = dict((b, int(a)) for b, a, _n in cam['blocks'])['mag']; K = len(cfg['mag_knots']); nf = len(cfg['filters'])
            for f in pins:
                if f not in cfg['filters']:
                    raise RomanCameraError(f'{cp.name}: pinned filter {f!r} not in cfg.filters')
                fi = cfg['filters'].index(f)
                for sca in range(N_SCA):
                    a = s0 + ((sca * nf + fi) * 2) * K * 2
                    if np.abs(th[a:a + 4 * K]).max() > MAG_PIN_TOL_PX:
                        raise RomanCameraError(f'{cp.name}: pinned mag(u,v) columns of {f} WFI{sca + 1:02d} not ~0 '
                                               f'(max {np.abs(th[a:a + 4 * K]).max():.2e} px > {MAG_PIN_TOL_PX})')
        bc = {k: float(v) for k, v in cam['bright_cut'].items() if k != 'rule'}
        if set(bc) != set(cfg['filters']) or not all(np.isfinite(list(bc.values()))):
            raise RomanCameraError(f'{cp.name}: bright_cut must give a finite cut for every filter of cfg.filters (got {sorted(bc)})')
        if schema_version == 3:
            fl = float(cam['weights']['floor_px'])
            if not fl > 0:
                raise RomanCameraError(f'{cp.name}: weights.floor_px must be > 0')
        else:
            fl = None
            if cam['weights']['mode'] != 'errmodel' or cam['weights']['errmodel_file'] != ep.name:
                raise RomanCameraError(f'{cp.name}: weights must be mode errmodel with errmodel_file {ep.name!r} '
                                       f'(got {cam["weights"]["mode"]!r}, {cam["weights"]["errmodel_file"]!r})')
        refs = cam['references']
        miss = [f'WFI{d:02d}' for d in range(1, N_SCA + 1) if f'WFI{d:02d}' not in refs]
        if miss:
            raise RomanCameraError(f'{cp.name}: references missing for {miss}')
        for k, r in refs.items():
            _need(r, S['reference_sca'], f'{cp.name} references[{k}]')
            roles = set(r['bam'].values())
            if not roles <= set(BAM_ROLES) or 'base' not in roles:
                raise RomanCameraError(f'{cp.name} references[{k}]: BAM roles {sorted(roles)} (need base, optional e1)')
            if 'e1' in roles and 'e1' not in names:
                raise RomanCameraError(f'{cp.name} references[{k}]: an e1 (BAM 0009) group but no e1 terms in the product')
        # e1 reference-file term
        er = cam['e1_reference']; ev = cam['evaluator']
        mode = er.get('mode')
        if mode is None:                                    # j10c-era product: the documented term is the FULL e1ref_dpix
            if 'e1ref_dpix(' not in str(ev.get('e1', '')):
                raise RomanCameraError(f'{cp.name}: e1_reference has no mode and evaluator.e1 does not name e1ref_dpix')
            mode = 'full'
        if mode not in E1_MODES:
            raise RomanCameraError(f'{cp.name}: e1_reference.mode {mode!r} not in {E1_MODES}')
        e1 = dict(mode=mode)
        if mode == 'sixp':
            co = er.get('sixp_coef_px')
            if not isinstance(co, dict) or sorted(co) != [f'WFI{d:02d}' for d in range(1, N_SCA + 1)]:
                raise RomanCameraError(f'{cp.name}: e1_reference.sixp_coef_px must give WFI01..WFI18')
            e1['coef'] = {int(k[3:]): np.asarray(v, float) for k, v in co.items()}
            if any(c.shape != (3, 2) or not np.isfinite(c).all() for c in e1['coef'].values()):
                raise RomanCameraError(f'{cp.name}: e1_reference.sixp_coef_px entries must be finite 3 x 2')
        else:
            sj = cp.parent / f'e1ref_pix_{cam["version"]}.json'
            if not sj.exists():
                raise RomanCameraError(f'{cp.name}: e1 mode full needs the pixel-grid sidecar {sj.name} (calib j10e)')
            sd = json.loads(sj.read_text())
            if sd.get('source', {}).get('sha256') != er['sha256'] or sd.get('version') != cam['version']:
                raise RomanCameraError(f'{sj.name}: sidecar is not for this product (source sha256 / version differ)')
            sn = cp.parent / sd['file']
            if not sn.exists() or _sha256(sn) != sd['sha256']:
                raise RomanCameraError(f'{sj.name}: {sn.name} missing or sha256 differs')
            z = np.load(sn)
            e1['g'] = np.asarray(z['g'], float); e1['dx'] = np.asarray(z['dx'], float); e1['dy'] = np.asarray(z['dy'], float)
            ng = len(e1['g'])
            if e1['dx'].shape != (N_SCA, ng, ng) or e1['dy'].shape != (N_SCA, ng, ng):
                raise RomanCameraError(f'{sn.name}: grids must be (18, {ng}, {ng})')
            e1['sidecar'] = dict(json=str(sj), sha256=_sha256(sj))
        # frozen evaluator copies, check file
        if ev['function'] != 'camera_dpix':
            raise RomanCameraError(f'{cp.name}: evaluator function {ev["function"]!r} (camera_dpix expected)')
        for key, sk in (('module', 'sha256'), ('roman_module', 'sha256_roman')):
            f = cp.parent / ev[key]
            if not f.exists() or _sha256(f) != ev[sk]:
                raise RomanCameraError(f'{cp.name}: frozen {key} {f.name} missing or sha256 differs from the product record')
        if ev['sha256'] != VENDORED_V3['sha256']:
            raise RomanCameraError(f'{cp.name}: the product evaluator ({ev["sha256"][:12]}) is not the vendored v3 one '
                                   f'({VENDORED_V3["sha256"][:12]}, {VENDORED_V3["file"]}); re-vendor it into bp3m first')
        ck = cp.parent / cam['check']['file']
        if not ck.exists() or _sha256(ck) != cam['check']['sha256']:
            raise RomanCameraError(f'{cp.name}: check file {ck.name} missing or sha256 differs')
        # error model: versioned, opaque (reporting only in v3)
        _need(err, S['errmodel'], f'{ep.name}')
        if err['schema'] not in S['errmodel_schemas']:
            raise RomanCameraError(f'{ep.name}: error-model schema {err["schema"]!r} unknown for a v3 camera '
                                   f'(known: {S["errmodel_schemas"]})')
        if err['camera_version'] != cam['version']:
            raise RomanCameraError(f'{ep.name}: error model for camera {err["camera_version"]!r}, not {cam["version"]!r}')
        if schema_version in (4, 5):
            KI = EM4_K_INTERP if schema_version == 4 else EM5_K_INTERP
            if err['k_interp'] != KI:
                raise RomanCameraError(f'{ep.name}: k_interp {err["k_interp"]!r}, expected {KI!r}')
            cells4 = err['cells']
            for k, c in cells4.items():
                sca, f_, q = (k.split('|') + ['', ''])[:3]
                try:
                    ok_sca = sca_name(sca) == sca
                except (ValueError, RomanCameraError):
                    ok_sca = False
                if not ok_sca or k.count('|') != 2 or f_ not in cfg['filters'] or q not in COLOUR_CLASSES:
                    raise RomanCameraError(f'{ep.name}: cell key {k!r} (WFIxx|<filter of cfg.filters>|col or nocol)')
                for ax in ('x', 'y'):
                    if ax not in c:
                        raise RomanCameraError(f'{ep.name} cells[{k}]: axis {ax} missing')
                    if schema_version == 5:
                        _need(c[ax], SCHEMA_V5['errmodel_axis'], f'{ep.name} cells[{k}].{ax}')
                        try:
                            kn = np.asarray(c[ax]['knots'], float); kv5 = np.asarray(c[ax]['k'], float)
                        except (TypeError, ValueError):
                            raise RomanCameraError(f'{ep.name} cells[{k}].{ax}: knots / k must be lists of numbers')
                        if kn.shape != (EM5_NKNOT,) or kv5.shape != (EM5_NKNOT,) or not (np.isfinite(kn).all() and np.isfinite(kv5).all()) \
                                or not (np.diff(kn) > 0).all() or not (kv5 > 0).all():
                            raise RomanCameraError(f'{ep.name} cells[{k}].{ax}: need {EM5_NKNOT} finite increasing knots and {EM5_NKNOT} k > 0')
                        if abs(kn[0] - bc[f_]) > 1e-9:
                            raise RomanCameraError(f'{ep.name} cells[{k}].{ax}: first knot {kn[0]} is not the bright cut {bc[f_]} of {f_}')
                        if not (float(c[ax]['floor_px']) >= 0 and np.isfinite(float(c[ax]['floor_px']))):
                            raise RomanCameraError(f'{ep.name} cells[{k}].{ax}: floor_px must be finite and >= 0')
                        continue
                    _need(c[ax], SCHEMA_V4['errmodel_axis'], f'{ep.name} cells[{k}].{ax}')
                    try:
                        kv = {int(t): float(v) for t, v in c[ax]['k'].items()}
                    except (TypeError, ValueError):
                        raise RomanCameraError(f'{ep.name} cells[{k}].{ax}: k must map integer bins to numbers')
                    if not kv or any(not (EM4_MB_LO <= t <= EM4_MB_HI) or not (v > 0 and np.isfinite(v)) for t, v in kv.items()):
                        raise RomanCameraError(f'{ep.name} cells[{k}].{ax}: k bins outside {EM4_MB_LO}..{EM4_MB_HI}, empty, or k <= 0')
                    if not (float(c[ax]['floor_px']) >= 0 and np.isfinite(float(c[ax]['floor_px']))):
                        raise RomanCameraError(f'{ep.name} cells[{k}].{ax}: floor_px must be finite and >= 0')
        if cam['provisional'] or err['provisional']:
            if provisional_ok != cam['version']:
                raise RomanCameraError(f'Roman camera {cam["version"]} is PROVISIONAL; accept it explicitly with '
                                       f'provisional_ok={cam["version"]!r} (got {provisional_ok!r})')
            print(f'  RomanCamera: PROVISIONAL product {cam["version"]} accepted (explicit opt-in)')
        self = cls.__new__(cls)
        self.schema_version = schema_version
        self.meta, self.err = cam, err
        self.paths = dict(camera=str(cp), errmodel=str(ep), camera_sha256=_sha256(cp), errmodel_sha256=_sha256(ep), check=str(ck))
        self.version = cam['version']; self.provisional = bool(cam['provisional'] or err['provisional'])
        self.cfg = cfg; self.filters = list(cfg['filters'])
        self.blocks = {b: (int(s0), int(n)) for b, s0, n in cam['blocks']}
        self.theta_blocks = {b: th[s0:s0 + n] for b, (s0, n) in self.blocks.items()}
        self.references = dict(refs)
        self.bright_cut = bc; self.floor_px = fl; self.colour = dict(cfg['colour']); self.e1 = e1
        self.errmodel_block = dict(schema=err['schema'], use=err.get('use'), payload=err)   # v3: opaque, never applied
        self._cells = {}
        self.em4_cells = err['cells'] if schema_version in (4, 5) else None                # v4 / v5: applied by error_model()
        return self

    def e1_ref_dpix(self, sca_idx1, x, y):
        """(n, 2) px: the fixed e1 reference-file term for BAM-0009 detections (sca 1..18), per the product's e1 mode."""
        d = np.asarray(sca_idx1, int); x = np.asarray(x, float); y = np.asarray(y, float); out = np.zeros((len(d), 2))
        for s in np.unique(d):
            m = d == s
            if self.e1['mode'] == 'sixp':
                out[m] = np.c_[np.ones(m.sum()), (x[m] - 2043.5) / 2044, (y[m] - 2043.5) / 2044] @ self.e1['coef'][int(s)]
            else:
                from scipy.interpolate import RegularGridInterpolator
                g = self.e1['g']; pts = np.c_[np.clip(y[m], 4, 4083), np.clip(x[m], 4, 4083)]
                out[m, 0] = RegularGridInterpolator((g, g), self.e1['dx'][int(s) - 1], method='cubic')(pts)
                out[m, 1] = RegularGridInterpolator((g, g), self.e1['dy'][int(s) - 1], method='cubic')(pts)
        return out

    def evaluate_raw(self, sca, filt, x, y, mag, colour, is_e1):
        """v3 camera correction (n, 2) px with the e1 group given directly (is_e1, bool per row) instead of the BAM name: the vendored
        jsolve_v3.camera_dpix + the e1 reference-file term on is_e1 rows.  No bright-cut / reference checks (evaluate() does those)."""
        if self.schema_version not in (3, 4, 5):
            raise RomanCameraError('evaluate_raw is for schema v3 / v4 / v5 products')
        x = np.asarray(x, float); n = len(x)
        y, mag, colour = (np.broadcast_to(np.asarray(a, float), (n,)) for a in (y, mag, colour))
        filt = np.broadcast_to(np.asarray(filt, dtype=object), (n,)); is_e1 = np.broadcast_to(np.asarray(is_e1, bool), (n,))
        bad = sorted(set(filt.tolist()) - set(self.filters))
        if bad:
            raise RomanCameraError(f'filters {bad} not in camera {self.version} ({self.filters})')
        si = self._sca_index(np.broadcast_to(np.asarray(sca, dtype=object), (n,)))
        fi = np.array([self.filters.index(f) for f in filt], int)
        dp = _jsolve(VENDORED_V3).camera_dpix(self.cfg, self.theta_blocks, x, y, si, fi, x - np.round(x), y - np.round(y),
                                               np.asarray(mag, float), np.asarray(colour, float), np.asarray(is_e1, bool))
        if is_e1.any():
            dp[is_e1] += self.e1_ref_dpix(si[is_e1] + 1, x[is_e1], y[is_e1])
        return dp

    def bright_mask(self, filt, mag):
        """(n,) bool: detection brighter than the product's bright cut for its filter (outside the calibrated range)."""
        mag = np.asarray(mag, float); filt = np.broadcast_to(np.asarray(filt, dtype=object), mag.shape)
        return mag < np.array([self.bright_cut[f] for f in filt], float)

    def _evaluate_v3(self, sca, filt, x, y, mag, colour, bam, allow_bright=False):
        x = np.asarray(x, float); n = len(x)
        y, mag = (np.broadcast_to(np.asarray(a, float), (n,)) for a in (y, mag))
        sca = np.broadcast_to(np.asarray(sca, dtype=object), (n,)); filt = np.broadcast_to(np.asarray(filt, dtype=object), (n,))
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise RomanCameraError('non-finite pixel position')
        if not np.isfinite(mag).all():
            raise RomanCameraError('non-finite Roman magnitude (the magnitude term is evaluated for every detection)')
        bad = sorted(set(filt.tolist()) - set(self.filters))
        if bad:
            raise RomanCameraError(f'filters {bad} not in camera {self.version} ({self.filters})')
        br = self.bright_mask(filt, mag)
        if br.any() and not allow_bright:
            raise RomanCameraError(f'{int(br.sum())} detections brighter than the bright cut of camera {self.version} '
                                   f'({ {k: v for k, v in self.bright_cut.items()} }): outside the calibrated range '
                                   '(cut them, or pass allow_bright=True knowingly)')
        e1 = self.is_e1(sca, np.broadcast_to(np.asarray(bam, dtype=object), (n,)))
        return self.evaluate_raw(sca, filt, x, y, mag, colour, e1)

    def check_max_abs_px(self):
        """max |d| [px] between this loader and the product's own check parquet (det, x, y, filt, mag, col, is_e1, dx, dy)."""
        import pandas as pd
        C = pd.read_parquet(self.paths['check'])
        d = self.evaluate_raw(C.det.to_numpy(), C.filt.to_numpy(), C.x.to_numpy(), C.y.to_numpy(), C.mag.to_numpy(),
                              C.col.to_numpy(), C.is_e1.to_numpy())
        return float(np.abs(d - C[['dx', 'dy']].to_numpy()).max())

    def _no_v1_errapi(self, what):
        raise RomanCameraError(f'camera {self.version} (schema /{self.schema_version}): {what} is the schema-v1 error-model API; use '
                               'error_model(sca, filt, mag, colour=..., cov_raw_px2=...) or k_floor(sca, filt, mag, colour)')

    def k_floor(self, sca, filt, mag, colour):
        """schema /4 and /5: per-row k and floor [px], (n, 2) each (axis x, y), and the cell keys (exactly jerr_v2 / jerr_v3)."""
        if self.schema_version not in (4, 5):
            raise RomanCameraError('k_floor is for schema /4 and /5 products')
        return (em4_kf if self.schema_version == 4 else em5_kf)(self.em4_cells, sca, filt, mag, colour)

    def _no_v3_errmodel(self):
        raise RomanCameraError(f'camera {self.version}: the schema-v3 error model ({self.errmodel_block["schema"]}) is REPORTING ONLY '
                               'and is not applied in BP3M; the Roman error model new_cov = k^2 raw_cov + floor_cov (per detector x '
                               'filter, x and y separate) is pending a later error-model schema.  Weights: cam.floor_px.')

    # ── camera ───────────────────────────────────────────────────────────────────────────────────────────────────────────────
    def is_e1(self, sca, bam):
        """(n,) bool: the detection's BAM reference is the e1 (BAM 0009) group of its SCA.  A BAM that the product does not list
        for that SCA is a hard error; so is an e1 detection without e1 terms."""
        sca = np.atleast_1d(sca); bam = np.broadcast_to(np.asarray(bam, dtype=object), sca.shape)
        out = np.zeros(len(sca), bool)
        for s in np.unique(sca):
            k = sca_name(s); r = self.references[k]
            if not r['supported']:
                raise RomanCameraError(f'{k}: not supported by camera {self.version}')
            m = sca == s
            for b in set(bam[m].tolist()):
                name = Path(str(b)).name
                if name not in r['bam']:
                    raise RomanCameraError(f'{k}: BAM reference {name!r} not supported by camera {self.version} '
                                           f'(supported: {sorted(r["bam"])})')
                role = r['bam'][name]
                if role == 'e1' and 'e1' not in self.blocks:
                    raise RomanCameraError(f'{k}: {name} detections need the e1 terms, which camera {self.version} lacks')
                out[m & (bam == b)] = role == 'e1'
        return out

    def _sca_index(self, sca):
        return np.array([int(sca_name(s)[3:]) - 1 for s in np.atleast_1d(sca)], int)

    def evaluate(self, sca, filt, x, y, mag, colour, bam, allow_bright=False):
        """Camera correction (n, 2) [detector px] of detections on SCA sca (1..18 or 'WFIxx'), filter filt, catalogue pixel x, y
        (x_psf, y_psf, 0-based), Roman AB mag, native colour (cfg.colour; NaN = no colour -> colour term 0), BAM reference file.
        Corrected pixel = (x + dx, y + dy).  The evaluator is the vendored jsolve.camera_dpix (the calibration's own code).
        Schema v3: the vendored jsolve_v3 + the e1 reference-file term; detections brighter than the bright cut are refused unless
        allow_bright=True (v1 products have no bright cut)."""
        if self.schema_version in (3, 4, 5):
            return self._evaluate_v3(sca, filt, x, y, mag, colour, bam, allow_bright=allow_bright)
        x = np.asarray(x, float); n = len(x)
        y, mag, colour = (np.broadcast_to(np.asarray(a, float), (n,)) for a in (y, mag, colour))
        sca = np.broadcast_to(np.asarray(sca, dtype=object), (n,)); filt = np.broadcast_to(np.asarray(filt, dtype=object), (n,))
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise RomanCameraError('non-finite pixel position')
        if not np.isfinite(mag).all():
            raise RomanCameraError('non-finite Roman magnitude (the magnitude term is evaluated for every detection)')
        bad = sorted(set(filt.tolist()) - set(self.filters))
        if bad:
            raise RomanCameraError(f'filters {bad} not in camera {self.version} ({self.filters})')
        for s, f in set(zip([sca_name(v) for v in sca], filt.tolist())):
            if f'{s}|{f}' not in self._cells:
                raise RomanCameraError(f'{s}|{f}: SCA x filter not calibrated in {self.version} (no error-model cell)')
        e1 = self.is_e1(sca, np.broadcast_to(np.asarray(bam, dtype=object), (n,)))
        fi = np.array([self.filters.index(f) for f in filt], int)
        J = _jsolve()
        return J.camera_dpix(self.cfg, self.theta_blocks, x, y, self._sca_index(sca), fi, x - np.round(x), y - np.round(y),
                             mag, colour, e1)

    # ── error model ──────────────────────────────────────────────────────────────────────────────────────────────────────────
    def _cell(self, s, f):
        if self.schema_version == 3:
            self._no_v3_errmodel()
        if self.schema_version in (4, 5):
            self._no_v1_errapi('_cell / corr_mas')
        k = f'{sca_name(s)}|{f}'
        if k not in self._cells:
            raise RomanCameraError(f'{k}: SCA x filter not calibrated in {self.version} (no error-model cell)')
        return self._cells[k]

    def a_of_m(self, sca, filt, mag):
        """a(m): bin b = clip(floor(mag), 14, 25); linear in b between calibrated bins (n >= 20), flat beyond them."""
        if self.schema_version == 3:
            self._no_v3_errmodel()
        if self.schema_version in (4, 5):
            self._no_v1_errapi('a_of_m')
        mag = np.asarray(mag, float)
        if not np.isfinite(mag).all():
            raise RomanCameraError('non-finite Roman magnitude in the error model')
        n = len(mag); sca = np.broadcast_to(np.asarray(sca, dtype=object), (n,)); filt = np.broadcast_to(np.asarray(filt, dtype=object), (n,))
        b = np.clip(np.floor(mag), MAG_BIN_MIN, MAG_BIN_MAX)
        a = np.empty(n)
        keys = np.array([f'{sca_name(s)}|{f}' for s, f in zip(sca, filt)], dtype=object)
        for k in np.unique(keys):
            c = self._cell(*k.split('|')); m = keys == k
            a[m] = np.interp(b[m], c['bins'], c['a'])
        return a, keys

    def error_model(self, sca, filt, mag, cov_pipe_mas2=None, *, colour=None, cov_raw_px2=None):
        """schema /4: (n, 2, 2) DETECTOR px^2 = K cov_raw_px2 K + diag(floor_x^2, floor_y^2), K = diag(k_x(m), k_y(m)) of the
        (SCA, filter, colour class) cell; cov_raw_px2 = the raw pipeline pixel covariance (n, 2, 2), colour = native colour (NaN ->
        the nocol class; required, so the class is never guessed).  Applied once (apply_error_model refuses calibrated tables).
        Schema /1: (n, 2, 2) mas^2 = a(m)^2 C_pipe + floor^2 I, C_pipe = the pipeline covariance mapped through the baseline Jacobian to
        focal-plane mas^2 (the caller's mapping).  The floor and a(m) are applied here, once; the correlated (exposure, SCA) term is
        NOT added (corr_mas).  Use apply_error_model on tables: it refuses a table that was already calibrated."""
        if self.schema_version == 3:
            self._no_v3_errmodel()
        if self.schema_version in (4, 5):
            if cov_pipe_mas2 is not None or colour is None or cov_raw_px2 is None:
                raise RomanCameraError(f'schema /{self.schema_version} error_model: pass colour= and cov_raw_px2= (raw pixel covariance, px^2), '
                                       'not cov_pipe_mas2')
            C = np.asarray(cov_raw_px2, float)
            if C.ndim != 3 or C.shape[1:] != (2, 2) or not np.isfinite(C).all():
                raise RomanCameraError('cov_raw_px2: finite (n, 2, 2) raw pixel covariance in px^2 required')
            K, F, _ = self.k_floor(sca, filt, mag, colour)
            if len(K) != len(C):
                raise RomanCameraError('cov_raw_px2 and mag lengths differ')
            V = K[:, :, None] * C * K[:, None, :]
            V[:, 0, 0] += F[:, 0] ** 2; V[:, 1, 1] += F[:, 1] ** 2
            return V
        if colour is not None or cov_raw_px2 is not None:
            raise RomanCameraError('colour / cov_raw_px2 are schema /4 and /5 arguments')
        C = np.asarray(cov_pipe_mas2, float)
        if C.ndim != 3 or C.shape[1:] != (2, 2) or not np.isfinite(C).all():
            raise RomanCameraError('cov_pipe_mas2: finite (n, 2, 2) pipeline covariance in mas^2 required')
        a, keys = self.a_of_m(sca, filt, mag)
        fl = np.array([self._cells[k]['floor'] for k in keys])
        return a[:, None, None] ** 2 * C + (fl ** 2)[:, None, None] * np.eye(2)

    def corr_mas(self, sca, filt):
        """sd [mas, per axis] of the common offset of all detections of one (exposure, SCA) (covariance corr^2 between them), or
        None when the cell has none.  Carry it as a latent per (exposure, SCA) or in the full covariance, never on the diagonal."""
        return self._cell(sca, filt)['corr']


ERRMODEL_MARK = 'roman_errmodel'


def apply_error_model(df, cam: RomanCamera):
    """df (one row per detection: sca, filt, mag, cov_pipe_xx / _xy / _yy [mas^2]) -> a copy with cov_xx / cov_xy / cov_yy
    (calibrated) and the marker column roman_errmodel = <camera version>.  A table that carries the marker (or calibrated cov_*
    columns) is refused: the floor and a(m) enter exactly once."""
    if ERRMODEL_MARK in df.columns or any(c in df.columns for c in ('cov_xx', 'cov_xy', 'cov_yy', 'cov_px_xx', 'cov_px_xy', 'cov_px_yy')):
        raise RomanCameraError(f'error model already applied ({ERRMODEL_MARK} / cov_* columns present): refusing to apply it twice')
    if cam.schema_version in (4, 5):
        # schema /4 and /5: columns sca, filt, mag, colour (NaN = nocol), cov_raw_px_xx / _xy / _yy [px^2] -> cov_px_xx / _xy / _yy
        C = np.stack([np.stack([df.cov_raw_px_xx.to_numpy(float), df.cov_raw_px_xy.to_numpy(float)], -1),
                      np.stack([df.cov_raw_px_xy.to_numpy(float), df.cov_raw_px_yy.to_numpy(float)], -1)], 1)
        V = cam.error_model(df.sca.to_numpy(), df.filt.to_numpy(), df.mag.to_numpy(float), colour=df.colour.to_numpy(float),
                            cov_raw_px2=C)
        return df.assign(cov_px_xx=V[:, 0, 0], cov_px_xy=V[:, 0, 1], cov_px_yy=V[:, 1, 1], **{ERRMODEL_MARK: cam.version})
    C = np.stack([np.stack([df.cov_pipe_xx.to_numpy(float), df.cov_pipe_xy.to_numpy(float)], -1),
                  np.stack([df.cov_pipe_xy.to_numpy(float), df.cov_pipe_yy.to_numpy(float)], -1)], 1)
    V = cam.error_model(df.sca.to_numpy(), df.filt.to_numpy(), df.mag.to_numpy(float), C)
    return df.assign(cov_xx=V[:, 0, 0], cov_xy=V[:, 0, 1], cov_yy=V[:, 1, 1], **{ERRMODEL_MARK: cam.version})
