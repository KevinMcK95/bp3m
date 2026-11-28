"""HST per-image prior WIDTHS from the GDC calibration (user 11-27: the v13c prior replaces the old v5oct option-C one).

Every new GDC correction comes with its own per-image prior model: the CENTRES are the gauge reference
(pos_corr_model '#gauge=affine8,gauge_ref=prior:<prior_model.json>'), the WIDTHS per INST/DET are this file
(e.g. hst_dist_corr/ml/v13a/v13cA/priorC/bp3m_prior_widths_v13c_8p.json):

    {"model": "hst_prior_widths", "pos_corr_model_base": DIR, "gauge_ref": "prior:PATH",
     "per_det": {"ACS/WFC": {"sigma_rot_deg", "sigma_scale", "sigma_skew", "sigma_chip_px"}, ...}}

With a file set, bp3m.instrument_config.get_instrument_config overlays the per-detector widths (every consumer that builds
per-image priors from it: v1 / v2 loaders, pop fit), and the scalar "skew with a correction model" override
(SIGMA_SKEW_CORRECTED for all images) is not applied.  Explicit --prior_sigma_* CLI values still win (logged).
check_consistent(pos_corr_model) makes it a hard error to use the widths with another correction or gauge reference.
The path travels in the environment (BP3M_HST_PRIOR_MODEL) and run_config.json ('hst_prior_model'; v2 / pop fit inherit).
"""
from __future__ import annotations
import json
import os

ENV = 'BP3M_HST_PRIOR_MODEL'
SIB_ENV = 'BP3M_HST_SIBLING_PRIOR'      # '1' = same-visit sibling coupling on (needs 'sibling' widths in the model file)
KEYS = ('sigma_rot_deg', 'sigma_scale', 'sigma_skew', 'sigma_chip_px')
SIB_KEYS = ('sigma_rot_deg', 'sigma_scale', 'sigma_skew', 'sigma_pointing_mas', 'sigma_chip_px')
_STATE = {'path': None, 'spec': None}


def _validate(path):
    s = json.load(open(path))
    if s.get('model') != 'hst_prior_widths':
        raise ValueError(f'{path}: model is {s.get("model")!r}, not hst_prior_widths')
    for k in ('pos_corr_model_base', 'gauge_ref', 'per_det'):
        if not s.get(k):
            raise ValueError(f'{path}: missing {k}')
    for det, e in s['per_det'].items():
        miss = [k for k in KEYS if not (isinstance(e.get(k), (int, float)) and e[k] > 0)]
        if miss:
            raise ValueError(f'{path}: {det}: missing / non-positive {miss}')
        c = e.get('chip')                         # optional (11-27 calib_priors): detector-frame chip-offset centre / width
        if c is not None:
            if len(c.get('sigma_px', [])) != 2 or min(c['sigma_px']) <= 0 or not c.get('eras'):
                raise ValueError(f'{path}: {det}: chip block needs sigma_px [sx, sy] > 0 and eras')
            for er in c['eras']:
                if not all(k in er for k in ('lo', 'hi', 'centre_px', 'slope_px_per_yr', 'ref_year')):
                    raise ValueError(f'{path}: {det}: chip era needs lo, hi, ref_year, centre_px, slope_px_per_yr')
        b = e.get('sibling')                      # optional: same-visit sibling widths (one image about its visit mean)
        if b is not None:
            miss = [k for k in SIB_KEYS if k not in b]
            if miss or len(b['sigma_chip_px']) != 2:
                raise ValueError(f'{path}: {det}: sibling block missing {miss} (sigma_chip_px = [sx, sy])')
    return s


def set_model(path):
    if path is None or str(path).strip().lower() in ('', 'none'):
        os.environ.pop(ENV, None); _STATE.update(path=None, spec=None); return None
    path = os.path.realpath(str(path))
    if not os.path.isfile(path):
        raise FileNotFoundError(f'HST prior-width model {path} not found')
    _STATE.update(path=path, spec=_validate(path)); os.environ[ENV] = path
    return path


def model_path():
    p = os.environ.get(ENV) or None
    if p != _STATE['path']:
        _STATE.update(path=p, spec=_validate(p) if p else None)
    return _STATE['path']


def overlay(instrument, detector, cfg: dict) -> dict:
    """cfg with this detector's widths (unchanged when no model is set or the detector is not in it)."""
    if model_path() is None:
        return cfg
    e = _STATE['spec']['per_det'].get(f'{instrument}/{detector}')
    if e is None:
        return cfg
    out = dict(cfg); out.update({k: float(e[k]) for k in KEYS}); out['sigma_skew_corrected'] = float(e['sigma_skew'])
    return out


def check_consistent(pos_corr_model):
    """Hard error unless the run's correction model + gauge reference are the ones these widths were measured for."""
    if model_path() is None:
        return
    s = _STATE['spec']
    if not pos_corr_model:
        raise ValueError(f'hst_prior_model {_STATE["path"]} needs pos_corr_model {s["pos_corr_model_base"]} (none given)')
    from bp3m.pos_corr_gauge import split_spec
    base, mode, ref = split_spec(str(pos_corr_model), with_ref=True)
    bdir = os.path.realpath(base.partition('+mlp:')[0].partition(':')[0])
    want_ref = s['gauge_ref']
    if want_ref.startswith('prior:'):
        want_ref = 'prior:' + os.path.realpath(want_ref[len('prior:'):])
    got_ref = ('prior:' + os.path.realpath(ref[len('prior:'):])) if ref and ref.startswith('prior:') else ref
    want_mode = s.get('gauge_mode')                # 11-27 calib_priors: the chip prior is defined for one gauge mode (affine8k)
    if bdir != os.path.realpath(s['pos_corr_model_base']) or got_ref != want_ref or mode is None or (want_mode and mode != want_mode):
        raise ValueError(f'hst_prior_model {_STATE["path"]} was measured for {s["pos_corr_model_base"]} with gauge_ref {s["gauge_ref"]} '
                         f'(gauge mode {want_mode or "any"}); '
                         f'this run uses {pos_corr_model!r}')


def chip_prior_det(instrument, detector, mjd):
    """(centre (2,), cov (2, 2)) of the upper-chip offset in DETECTOR px (calibration convention: measured - Gaia-predicted of
    the upper chip relative to the lower one, after the GDC correction), or None (no model / no chip block / no era)."""
    if model_path() is None:
        return None
    e = _STATE['spec']['per_det'].get(f'{instrument}/{detector}')
    c = None if e is None else e.get('chip')
    if c is None or mjd is None:
        return None
    yr = 2000.0 + (float(mjd) - 51544.5) / 365.25
    for er in c['eras']:
        if er['lo'] <= yr < er['hi']:
            ye = min(max(yr, float(er.get('year_min', yr))), float(er.get('year_max', yr)))     # no extrapolation past the data
            cen = [float(v) + float(sl) * (ye - float(er['ref_year'])) for v, sl in zip(er['centre_px'], er['slope_px_per_yr'])]
            return [cen, [[float(c['sigma_px'][0]) ** 2, 0.0], [0.0, float(c['sigma_px'][1]) ** 2]]]
    return None


def set_sibling(on):
    if on:
        os.environ[SIB_ENV] = '1'
    else:
        os.environ.pop(SIB_ENV, None)
    return bool(on)


def sibling_widths(instrument, detector):
    """dict of SIB_KEYS (one image about its visit mean) when the sibling prior is on and the model has them, else None."""
    if os.environ.get(SIB_ENV) != '1':
        return None
    if model_path() is None:
        raise ValueError(f'{SIB_ENV}=1 needs an hst_prior_model with sibling widths')
    e = _STATE['spec']['per_det'].get(f'{instrument}/{detector}')
    return None if e is None else e.get('sibling')
