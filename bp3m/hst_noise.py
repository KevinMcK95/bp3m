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
cover (WFC3/IR, WFPC2, ground) keeps the LEGACY scalar floor (11-28: uncovered_floor(), 0.05 px unless an explicit floor was
given): C = C_cat + floor^2 I, reported once per key and counted per run (uncovered_counts -> run_config).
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

# 11-28 (audit H8, user decision 4): a key the model does NOT cover keeps the LEGACY scalar floor (the pre-noise-model
# default 0.05 px, or the explicit --bp3m_pos_err_floor), not the model run's extra floor (0 by default).  bp3m_run sets it in
# the environment (workers inherit it); run_config records it ('hst_noise_uncovered_floor_px') with the per-key counts
# ('hst_noise_uncovered'); downstream stages inherit the recorded value.  Unset = the floor passed in (pre-11-28 behaviour).
UNC_ENV = 'BP3M_HST_NOISE_UNCOVERED_FLOOR'
LEGACY_FLOOR_PX = 0.05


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


def set_uncovered_floor(px):
    """Floor [px] for keys the model does not cover (None: unset -> the floor passed to covariance())."""
    if px is None:
        os.environ.pop(UNC_ENV, None); return None
    os.environ[UNC_ENV] = repr(float(px))
    return float(px)


def uncovered_floor(pos_err_floor):
    v = os.environ.get(UNC_ENV)
    return float(v) if v not in (None, '') else float(pos_err_floor or 0.0)


def uncovered_counts(images, stars_per_image):
    """{key: {'n_images', 'n_dets'}} of the HST images whose INST/DET/FILT the model does not cover (None: no model).
    Ground / Euclid images (meta 'ground_survey') are not HST detections and are skipped."""
    if model_path() is None:
        return None
    out = {}
    for name, meta in (images or {}).items():
        if meta is None or meta.get('ground_survey'):
            continue
        key = f'{meta.get("instrument", "")}/{meta.get("detector", "")}/{meta.get("filter", "")}'
        if key in _STATE['spec']['per_key']:
            continue
        e = out.setdefault(key, {'n_images': 0, 'n_dets': 0})
        e['n_images'] += 1
        df = (stars_per_image or {}).get(name)
        e['n_dets'] += 0 if df is None else int(len(df))
    if out:
        print(f"  WARNING hst_noise: {sum(e['n_images'] for e in out.values())} image(s) / "
              f"{sum(e['n_dets'] for e in out.values())} detection(s) of keys not in {os.path.basename(_STATE['path'])} keep "
              f"the scalar floor {uncovered_floor(0.0) if os.environ.get(UNC_ENV) else 'pos_err_floor'} px: "
              + ', '.join(f"{k} ({e['n_images']})" for k, e in sorted(out.items())))
    return out


def _gdc_parts(spec):
    """(realpath dir, tag, noorbit, realpath mlp dir | None, gauge mode, gauge ref) of a pos_corr_model spec."""
    from bp3m.pos_corr_gauge import split_spec
    base, mode, ref = split_spec(str(spec), with_ref=True)
    base, _, mlp = str(base).partition('+mlp:')
    parts = base.split(':')
    if ref and ref.startswith('prior:'):
        ref = 'prior:' + os.path.realpath(ref[len('prior:'):])
    return (os.path.realpath(parts[0]), parts[1] if len(parts) > 1 else '', len(parts) > 2 and parts[2] == 'noorbit',
            os.path.realpath(mlp) if mlp else None, mode, ref)


def check_consistent(pos_corr_model):
    """11-28 (audit H7): a noise model that records the GDC it was fitted with ('pos_corr_model': full spec, or
    'pos_corr_model_base' [+ 'gauge_mode' / 'gauge_ref']) must be used with that correction (hard error otherwise).  Training
    folds ('folds' / 'train_folds') are reported.  A model without the record: WARNING (not verifiable)."""
    if model_path() is None:
        return None
    s = _STATE['spec']; name = os.path.basename(_STATE['path'])
    rec_full, rec_base = s.get('pos_corr_model'), s.get('pos_corr_model_base')
    folds = s.get('folds', s.get('train_folds'))
    if folds is not None:
        print(f"  hst_noise: {name} trained on folds {folds}")
    if rec_full is None and rec_base is None:
        print(f"  WARNING hst_noise: {name} records no GDC model / gauge it was fitted with: its consistency with this run's "
              f"pos_corr_model {pos_corr_model!r} could NOT be verified")
        return False
    if not pos_corr_model:
        raise ValueError(f"hst_noise_model {_STATE['path']} was fitted with GDC {rec_full or rec_base}; this run applies none")
    got = _gdc_parts(pos_corr_model)
    if rec_full is not None:
        want = _gdc_parts(rec_full)
        if got != want:
            raise ValueError(f"hst_noise_model {_STATE['path']} was fitted with GDC {rec_full}; this run uses {pos_corr_model!r}")
        return True
    wb = _gdc_parts(rec_base)
    bad = got[0] != wb[0] or (wb[1] and got[1] != wb[1]) or got[2] != wb[2] or got[3] != wb[3]
    if s.get('gauge_mode') and got[4] != s['gauge_mode']:
        bad = True
    if s.get('gauge_ref'):
        wr = s['gauge_ref']
        wr = ('prior:' + os.path.realpath(wr[len('prior:'):])) if wr.startswith('prior:') else wr
        bad = bad or got[5] != wr
    if bad:
        raise ValueError(f"hst_noise_model {_STATE['path']} was fitted with GDC {rec_base} (gauge {s.get('gauge_mode')}, "
                         f"ref {s.get('gauge_ref')}); this run uses {pos_corr_model!r}")
    return True


def covariance(meta, mag, cxx, cyy, cxy, pos_err_floor):
    """Per-detection (cxx, cyy, cxy) in px^2 for the rows of one image (meta: instrument / detector / filter)."""
    cxx = np.maximum(np.asarray(cxx, float), 0.0); cyy = np.maximum(np.asarray(cyy, float), 0.0); cxy = np.asarray(cxy, float)
    f2 = float(pos_err_floor or 0.0) ** 2
    key = f'{(meta or {}).get("instrument", "")}/{(meta or {}).get("detector", "")}/{(meta or {}).get("filter", "")}'
    if model_path() is None:
        return cxx + f2, cyy + f2, cxy
    if key not in _STATE['spec']['per_key']:
        fu = uncovered_floor(pos_err_floor)            # 11-28 (H8): the legacy floor, not the model run's extra floor
        if key not in _UNCOVERED:
            _UNCOVERED.add(key)
            print(f'  hst_noise: {key} not in {os.path.basename(_STATE["path"])} -> scalar floor {fu} px', flush=True)
        return cxx + fu ** 2, cyy + fu ** 2, cxy
    e = _STATE['spec']['per_key'][key]; mag = np.asarray(mag, float)
    if np.isnan(mag).any():
        raise ValueError(f'hst_noise: {int(np.isnan(mag).sum())} {key} rows without an instrumental magnitude')
    s = np.asarray(e['s_meas'], float)[np.searchsorted(np.asarray(e['mag_edges'], float), mag, side='right')]
    fl = float(e['floor_px2']) + f2; m2 = FLOOR_MEAS_PX ** 2
    return s * (cxx + m2) + fl, s * (cyy + m2) + fl, s * cxy
