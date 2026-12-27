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

Same-visit SIBLING coupling prior (11-27; default ON since 11-28 whenever the model carries 'sibling' widths,
resolve_sibling(); --no_hst_sibling_prior opts out with a warning): BP3M_HST_SIBLING_PRIOR in the environment, resolved value
in run_config.json ('hst_sibling_prior').  Implemented in every solve path: dense / sparse solver, pop fit, rotation pop fit,
CTE joint solve and the CTE v2 frozen-frame response.

CONDITION BEFORE PRODUCTION USE (12-27, audit review 194 item 2).  The coupling's pointing width is a width on the sky, but
HST's own pointing prior (5000 mas) is in the RA COORDINATE, so a visit's common shift is tied as a common coordinate
shift (one cos(dec) per group, solver._sibling_group_precision).  A true common SKY shift then leaves shift x (ratio of the
members' cosines - 1) unexplained: 500 mas over a 10 arcsec dither at dec -72 costs 0.07 mas, over 100 arcsec 0.75 mas,
against a width near 0.2 mas.  Before this prior is switched on in production, HST's own pointing prior must be stated on
the sky as well (meta sigma_pointing_on_sky, as Euclid quadrants).  The solver prints the largest cosine ratio of a group.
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
    want_ref = s['gauge_ref']
    if want_ref.startswith('prior:'):
        want_ref = 'prior:' + os.path.realpath(want_ref[len('prior:'):])
    got_ref = ('prior:' + os.path.realpath(ref[len('prior:'):])) if ref and ref.startswith('prior:') else ref
    want_mode = s.get('gauge_mode')                # 11-27 calib_priors: the chip prior is defined for one gauge mode (affine8k)
    # 11-28 (audit H10): the FULL base spec dir[:tag[:noorbit]][+mlp:dir], not only the directory.  The recorded
    # pos_corr_model_base may carry a tag (then the run's tag must equal it; a dir-only record accepts the dir's tag) and an
    # MLP (absent = none: widths measured without the MLP residual do not apply to a +mlp run); 'pos_corr_tag' / 'mlp' keys
    # are accepted as well.
    def _bp(sp):
        b, _, m = str(sp).partition('+mlp:'); pp = b.split(':')
        return (os.path.realpath(pp[0]), pp[1] if len(pp) > 1 else '', len(pp) > 2 and pp[2] == 'noorbit',
                os.path.realpath(m) if m else None)
    g, w = _bp(base), _bp(s['pos_corr_model_base'])
    w_tag = w[1] or s.get('pos_corr_tag') or ''
    w_mlp = w[3] if w[3] is not None else (os.path.realpath(s['mlp']) if s.get('mlp') else None)
    base_ok = g[0] == w[0] and (not w_tag or g[1] == w_tag) and g[2] == w[2] and g[3] == w_mlp
    if not base_ok or got_ref != want_ref or mode is None or (want_mode and mode != want_mode):
        raise ValueError(f'hst_prior_model {_STATE["path"]} was measured for {s["pos_corr_model_base"]}'
                         f'{":" + w_tag if w_tag and not w[1] else ""}{" (no MLP)" if w_mlp is None else ""} with gauge_ref '
                         f'{s["gauge_ref"]} (gauge mode {want_mode or "any"}); this run uses {pos_corr_model!r}')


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


def sibling_on():
    """The sibling prior setting in force (the environment carries it to workers / sub-stages)."""
    return os.environ.get(SIB_ENV) == '1'


def has_sibling_widths():
    """True when an HST prior model is set and at least one of its detectors carries a 'sibling' block."""
    return model_path() is not None and any(e.get('sibling') is not None for e in _STATE['spec']['per_det'].values())


def resolve_sibling(requested):
    """Resolve and set the sibling prior (11-28, user-approved: ON by default with a model that has sibling widths).

    requested: True (--hst_sibling_prior), False (--no_hst_sibling_prior), None (default).
      no prior model         -> off (unchanged behaviour); True is a hard error (nothing to take the widths from)
      model, requested False -> off, with a WARNING (explicit opt-out)
      model with sibling widths, None / True -> on
      model WITHOUT any sibling widths: True -> hard error; None -> off (the default applies only to models that carry them)
    Returns the resolved bool (record it in run_config.json as 'hst_sibling_prior')."""
    if model_path() is None:
        if requested:
            raise ValueError('--hst_sibling_prior needs --hst_prior_model (calibrated sibling widths)')
        return set_sibling(False)
    if requested is False:
        print(f'  WARNING: --no_hst_sibling_prior: the calibrated same-visit sibling prior of {_STATE["path"]} is OFF '
              f'(explicit opt-out; the default with this model is on)')
        return set_sibling(False)
    if not has_sibling_widths():
        if requested:
            raise ValueError(f'--hst_sibling_prior: hst_prior_model {_STATE["path"]} has no "sibling" widths for any detector')
        print(f'  hst_sibling_prior: off (hst_prior_model {_STATE["path"]} carries no sibling widths)')
        return set_sibling(False)
    print(f'  hst_sibling_prior: on ({"explicit" if requested else "default with this hst_prior_model"})')
    return set_sibling(True)


def sibling_widths(instrument, detector):
    """dict of SIB_KEYS (one image about its visit mean) when the sibling prior is on, else None.
    On: a detector absent from the model's per_det gets no coupling (as it gets no per-detector widths, overlay());
    a detector the model DOES calibrate but without a 'sibling' block is a hard error (no silent partial prior)."""
    if not sibling_on():
        return None
    if model_path() is None:
        raise ValueError(f'{SIB_ENV}=1 needs an hst_prior_model with sibling widths')
    e = _STATE['spec']['per_det'].get(f'{instrument}/{detector}')
    if e is None:
        return None
    if e.get('sibling') is None:
        raise ValueError(f'hst sibling prior is on but hst_prior_model {_STATE["path"]} has no sibling widths for '
                         f'{instrument}/{detector} (run with --no_hst_sibling_prior, or add the block to the model)')
    return e['sibling']


def check_models_consistent(pos_corr_model):
    """11-28: prior widths (check_consistent) AND noise model (hst_noise.check_consistent, H7) against the run's correction."""
    from bp3m import hst_noise
    if model_path() is not None:
        check_consistent(pos_corr_model)
    hst_noise.check_consistent(pos_corr_model)


# ── 11-28: inheritance of the HST noise / prior / sibling settings by every consumer of an alignment ────────────────────
HST_KEYS = ('hst_noise_model', 'hst_prior_model', 'hst_sibling_prior')
UNC_KEY = 'hst_noise_uncovered_floor_px'            # 11-28 (H8): floor of the keys the noise model does not cover
_KEEP = 'keep'


def _norm_model(v):
    if v is None or str(v).strip().lower() in ('', 'none'):
        return None
    return os.path.realpath(str(v))


def current_settings():
    """The HST noise model, prior model and sibling setting in force in this process (as _save_results records them)."""
    from bp3m import hst_noise
    return {'hst_noise_model': hst_noise.model_path(), 'hst_prior_model': model_path(), 'hst_sibling_prior': sibling_on()}


def inherit_settings(cfg, stage, upstream, cli=None, legacy=_KEEP):
    """Set this process's HST noise model / prior model / sibling prior from the upstream alignment's run_config (user
    11-28: a downstream stage uses EXACTLY the alignment's settings, as prior_hyperparams_cli is inherited).

    cfg      : the upstream run_config.json dict (None / {} = no run_config).
    stage    : name of this stage (messages); upstream: which run_config (messages).
    cli      : explicit values given to this stage, {key: value}; None / absent = not given.  Models: a path or 'none';
               sibling: True / False.  The environment at call time counts as explicit too (BP3M_HST_NOISE_MODEL /
               BP3M_HST_PRIOR_MODEL set, BP3M_HST_SIBLING_PRIOR=1).
    legacy   : for a key the run_config does not record (runs before 11-28): 'keep' (leave the process state, i.e. the
               stage's behaviour before 11-28) or {key: value} to set (the stage's pre-11-28 action).  A WARNING says the
               setting could not be verified.

    Recorded key + an explicit value that differs -> SystemExit (never a silent override: re-align instead).
    Returns current_settings() after resolution."""
    from bp3m import hst_noise
    cfg = cfg or {}
    cli = dict(cli or {})
    env = {'hst_noise_model': os.environ.get(hst_noise.ENV) or None, 'hst_prior_model': os.environ.get(ENV) or None,
           'hst_sibling_prior': True if os.environ.get(SIB_ENV) == '1' else None}
    setters = {'hst_noise_model': hst_noise.set_model, 'hst_prior_model': set_model, 'hst_sibling_prior': set_sibling}
    missing = []
    for k in HST_KEYS:                                   # models first: the sibling check needs the prior model
        if k in cfg:
            rec = bool(cfg[k]) if k == 'hst_sibling_prior' else _norm_model(cfg[k])
            for src, val in (('CLI', cli.get(k)), ('environment', env[k])):
                if val is None:
                    continue
                v = bool(val) if k == 'hst_sibling_prior' else _norm_model(val)
                if v != rec:
                    raise SystemExit(f'{stage}: {k} = {v!r} ({src}) differs from the {upstream} alignment\'s recorded '
                                     f'{rec!r}; a downstream stage must use exactly the alignment\'s settings (re-align '
                                     f'from indv with the new setting instead)')
            if k == 'hst_sibling_prior' and rec and model_path() is None:
                raise SystemExit(f'{stage}: {upstream} run_config records hst_sibling_prior=true without an hst_prior_model')
            setters[k](rec)
            if k == 'hst_sibling_prior' and rec and not has_sibling_widths():
                raise SystemExit(f'{stage}: {upstream} ran with the sibling prior but hst_prior_model {model_path()} '
                                 f'now carries no sibling widths')
        else:
            missing.append(k)
            if legacy != _KEEP and k in legacy:
                setters[k](legacy[k])
    # 11-28 (H8): the floor of the keys the noise model does not cover (recorded value inherited; an environment value that
    # differs is a hard error; not recorded -> the pre-11-28 behaviour: the stage's own pos_err_floor)
    if UNC_KEY in cfg:
        rec = cfg[UNC_KEY]
        envv = os.environ.get(hst_noise.UNC_ENV)
        if envv not in (None, '') and (rec is None or abs(float(envv) - float(rec)) > 1e-12):
            raise SystemExit(f'{stage}: {hst_noise.UNC_ENV}={envv} (environment) differs from the {upstream} alignment\'s '
                             f'recorded {UNC_KEY} {rec!r}')
        hst_noise.set_uncovered_floor(rec)
    elif legacy != _KEEP:
        hst_noise.set_uncovered_floor(None)
    if missing:
        how = 'process state left as is' if legacy == _KEEP else 'pre-11-28 behaviour of this stage'
        print(f'  WARNING: {stage}: the {upstream} run_config.json records no {", ".join(missing)} (run before 11-28): '
              f'these HST settings could NOT be verified against the alignment ({how}: '
              + ', '.join(f'{k}={v}' for k, v in current_settings().items() if k in missing) + ')')
    res = current_settings()
    rec_k = [k for k in HST_KEYS if k in cfg]
    if rec_k:
        print(f'  {stage}: HST settings from the {upstream} alignment: ' + ', '.join(f'{k}={res[k]}' for k in rec_k))
    return res


def check_recorded(cfg, stage, upstream):
    """11-28: for a stage that runs with its OWN settings but takes results from an upstream fit (the joint v1 warm-started
    from indv fits): the upstream's recorded HST settings must equal the ones in force here (SystemExit otherwise).
    Returns the keys the upstream run_config does not record (pre-11-28: not verifiable; the caller warns)."""
    cur = current_settings(); missing = []
    for k in HST_KEYS:
        if k not in (cfg or {}):
            missing.append(k); continue
        rec = bool(cfg[k]) if k == 'hst_sibling_prior' else _norm_model(cfg[k])
        if rec != cur[k]:
            raise SystemExit(f'{stage}: {upstream} was fitted with {k}={rec!r} but this run uses {cur[k]!r}; refit it '
                             f'(--force_indv_refit) or run with its settings')
    from bp3m import hst_noise
    if UNC_KEY in (cfg or {}) and cur['hst_noise_model'] is not None:     # 11-28 (H8): recorded since this fix
        envv = os.environ.get(hst_noise.UNC_ENV)
        a = None if cfg[UNC_KEY] is None else float(cfg[UNC_KEY]); b = None if envv in (None, '') else float(envv)
        if b is not None and a != b:              # unset here = the run's pos_err_floor (compared by the caller)
            raise SystemExit(f'{stage}: {upstream} was fitted with {UNC_KEY}={a!r} but this run uses {b!r}; refit it')
    return missing
