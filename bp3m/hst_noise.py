"""HST per-detection position noise from the GDC calibration (user 11-27: adopt v13c with its round-1 noise).

The 'starH' noise model is fitted together with the learned GDC correction (hst_dist_corr/ml/v12j2b/src_l6/noise_h.py,
fit_noise_hst.py; v13c: ml/v13a/v13cA/noise_starH_r1.json):

    Nr = k^2(key, mag bin) c_meas + c_floor(key) I + c_align          (2x2, px^2)

key = 'INST/DET/FILT' (e.g. 'ACS/WFC/F814W'), mag = the catalogue's instrumental magnitude (column 'mag'), and
c_meas = the catalogue GDC-frame covariance (cov_*_gdc) + (1e-3 px)^2 I, exactly as the training labels
(extract_header_frame.FLOOR_PX).  c_align is the self-calibration's alignment uncertainty; BP3M fits the alignment
itself, so it is not added here.  Magnitudes outside the fitted bins take the end bins (the fit spans the Gaia range).

With a model set, a detection whose key the model covers gets
    C = k^2 (C_cat + 1e-6 I) + c_floor I + pos_err_floor^2 I
(pos_err_floor = an EXTRA floor, 0 unless given explicitly: floor sweeps stay meaningful), and a key the model does not
cover (WFC3/IR, WFPC2, ground) keeps the scalar floor: C = C_cat + pos_err_floor^2 I, reported once per key.
The model path travels in the environment (BP3M_HST_NOISE_MODEL) so loader worker processes see it, and is recorded
in run_config.json ('hst_noise_model') so v2 and the pop fit inherit it.
"""
from __future__ import annotations
import json
import os
import numpy as np

ENV = 'BP3M_HST_NOISE_MODEL'
FLOOR_MEAS_PX = 1e-3
_STATE = {'path': None, 'spec': None}
_UNCOVERED: set = set()


def _validate(path):
    s = json.load(open(path))
    if s.get('model') != 'starH':
        raise ValueError(f'{path}: noise model is {s.get("model")!r}, not starH')
    for k, e in s['per_key'].items():
        if len(e['s_meas']) != len(e['mag_edges']) + 1:
            raise ValueError(f'{path}: {k}: {len(e["s_meas"])} s_meas for {len(e["mag_edges"])} edges')
        if min(e['s_meas']) <= 0 or e['floor_px2'] < 0:
            raise ValueError(f'{path}: {k}: non-positive s_meas or negative floor')
    return s


def set_model(path):
    """Activate (path) or clear (None / 'none') the HST noise model for this process and its children."""
    if path is None or str(path).strip().lower() in ('', 'none'):
        os.environ.pop(ENV, None); _STATE.update(path=None, spec=None); return None
    path = os.path.realpath(str(path))
    if not os.path.isfile(path):
        raise FileNotFoundError(f'HST noise model {path} not found')
    _STATE.update(path=path, spec=_validate(path)); os.environ[ENV] = path
    return path


def model_path():
    p = os.environ.get(ENV) or None
    if p != _STATE['path']:
        if p is None:
            _STATE.update(path=None, spec=None)
        else:
            _STATE.update(path=p, spec=_validate(p))
    return _STATE['path']


def covers(instrument, detector, filt) -> bool:
    return model_path() is not None and f'{instrument}/{detector}/{filt}' in _STATE['spec']['per_key']


def covariance(meta, mag, cxx, cyy, cxy, pos_err_floor):
    """Per-detection (cxx, cyy, cxy) in px^2 for the rows of one image (meta: instrument / detector / filter)."""
    cxx = np.maximum(np.asarray(cxx, float), 0.0); cyy = np.maximum(np.asarray(cyy, float), 0.0); cxy = np.asarray(cxy, float)
    f2 = float(pos_err_floor or 0.0) ** 2
    key = f'{(meta or {}).get("instrument", "")}/{(meta or {}).get("detector", "")}/{(meta or {}).get("filter", "")}'
    if model_path() is None or key not in _STATE['spec']['per_key']:
        if model_path() is not None and key not in _UNCOVERED:
            _UNCOVERED.add(key)
            print(f'  hst_noise: {key} not in {os.path.basename(_STATE["path"])} -> scalar floor {pos_err_floor} px', flush=True)
        return cxx + f2, cyy + f2, cxy
    e = _STATE['spec']['per_key'][key]; mag = np.asarray(mag, float)
    if np.isnan(mag).any():
        raise ValueError(f'hst_noise: {int(np.isnan(mag).sum())} {key} rows without an instrumental magnitude')
    s = np.asarray(e['s_meas'], float)[np.searchsorted(np.asarray(e['mag_edges'], float), mag, side='right')]
    fl = float(e['floor_px2']) + f2; m2 = FLOOR_MEAS_PX ** 2
    return s * (cxx + m2) + fl, s * (cyy + m2) + fl, s * cxy
