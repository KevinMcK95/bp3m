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
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

__all__ = ['RomanCamera', 'SCHEMA', 'VENDORED', 'CAMERA_BLOCKS', 'N_SCA', 'NPIX', 'apply_error_model']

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


class RomanCameraError(ValueError):
    pass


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


def _jsolve():
    import importlib
    mod = importlib.import_module(VENDORED['module'])
    f = Path(mod.__file__)
    if _sha256(f) != VENDORED['sha256']:
        raise RomanCameraError(f'vendored evaluator {f} was edited (sha256 differs from VENDORED); re-vendor, never edit')
    return mod


class RomanCamera:
    """A loaded, checked Roman WFI camera + error model product (schema v1)."""

    def __init__(self, cam: dict, err: dict, paths: dict):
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

    def evaluate(self, sca, filt, x, y, mag, colour, bam):
        """Camera correction (n, 2) [detector px] of detections on SCA sca (1..18 or 'WFIxx'), filter filt, catalogue pixel x, y
        (x_psf, y_psf, 0-based), Roman AB mag, native colour (cfg.colour; NaN = no colour -> colour term 0), BAM reference file.
        Corrected pixel = (x + dx, y + dy).  The evaluator is the vendored jsolve.camera_dpix (the calibration's own code)."""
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
        k = f'{sca_name(s)}|{f}'
        if k not in self._cells:
            raise RomanCameraError(f'{k}: SCA x filter not calibrated in {self.version} (no error-model cell)')
        return self._cells[k]

    def a_of_m(self, sca, filt, mag):
        """a(m): bin b = clip(floor(mag), 14, 25); linear in b between calibrated bins (n >= 20), flat beyond them."""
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

    def error_model(self, sca, filt, mag, cov_pipe_mas2):
        """(n, 2, 2) mas^2 = a(m)^2 C_pipe + floor^2 I, C_pipe = the pipeline covariance mapped through the baseline Jacobian to
        focal-plane mas^2 (the caller's mapping).  The floor and a(m) are applied here, once; the correlated (exposure, SCA) term is
        NOT added (corr_mas).  Use apply_error_model on tables: it refuses a table that was already calibrated."""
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
    if ERRMODEL_MARK in df.columns or any(c in df.columns for c in ('cov_xx', 'cov_xy', 'cov_yy')):
        raise RomanCameraError(f'error model already applied ({ERRMODEL_MARK} / cov_* columns present): refusing to apply it twice')
    C = np.stack([np.stack([df.cov_pipe_xx.to_numpy(float), df.cov_pipe_xy.to_numpy(float)], -1),
                  np.stack([df.cov_pipe_xy.to_numpy(float), df.cov_pipe_yy.to_numpy(float)], -1)], 1)
    V = cam.error_model(df.sca.to_numpy(), df.filt.to_numpy(), df.mag.to_numpy(float), C)
    return df.assign(cov_xx=V[:, 0, 0], cov_xy=V[:, 0, 1], cov_yy=V[:, 1, 1], **{ERRMODEL_MARK: cam.version})
