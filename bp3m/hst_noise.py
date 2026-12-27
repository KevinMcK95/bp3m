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
cover (WFC3/IR, WFPC2, ground) keeps the LEGACY scalar floor (11-28: uncovered_floor(); 0.01 px since 12-23, was 0.05, unless an explicit floor was
given): C = C_cat + floor^2 I, reported once per key and counted per run (uncovered_counts -> run_config).
The model path travels in the environment (BP3M_HST_NOISE_MODEL) so loader worker processes see it, and is recorded
in run_config.json ('hst_noise_model') so v2 and the pop fit inherit it.

11-29 (starHF3, hst_dist_corr/ml/v13a/v13cA/noise_starHF3/BP3M_CHANGE_SPEC.md): a model with readout_model
'parallel_linear_v1' scales the k^2 term by g = 1 + beta d / 2048, d = the PARALLEL readout distance of the detection from its
RAW catalogue (x, y, chip_ext) (readout_distance(); bit-identical to the training's fit_noise_hf3.dpar), beta per key
('beta_par') or per amplifier ('beta_par_amp', A-D as pos_corr_basis._amp).  Keys without a beta (and models without
readout_model: starH r1, starHF, starHF2) are unchanged.  run_config records it ('hst_noise_readout', readout_record()).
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
# default (0.01 px since 12-23; was 0.05), or the explicit --bp3m_pos_err_floor), not the model run's extra floor (0 by default).  bp3m_run sets it in
# the environment (workers inherit it); run_config records it ('hst_noise_uncovered_floor_px') with the per-key counts
# ('hst_noise_uncovered'); downstream stages inherit the recorded value.  Unset = the floor passed in (pre-11-28 behaviour).
UNC_ENV = 'BP3M_HST_NOISE_UNCOVERED_FLOOR'
LEGACY_FLOOR_PX = 0.01          # 12-23 (user 12-23: "I want 0.01 pix to be the default floor for now"): was 0.05
# 12-23 (audit section 2, user decision 12-22): THE default scalar HST position-error floor when no noise model is given.
# One constant for bp3m_run, run_alignment and run_alignment_v2 (it was a literal 0.05 in each).  LEGACY_FLOOR_PX above (keys a
# noise model does not cover, user decision 4 of 11-28) is a separate setting; the user set it to 0.01 px as well on 12-23.
DEFAULT_FLOOR_PX = 0.01


# 11-29 (starHF3): parallel readout distance.  HALF = the y offset the training subtracts from an ext-4 (top chip) row's raw
# catalogue y (hst_dist_corr/ml/v13a/v13cA/noise_starHF3/src/fit_noise_hf3.py HALF; bp3m.pos_corr_basis: 2051 for WFC3).
READOUT_MODEL = 'parallel_linear_v1'
READOUT_HALF_PX = {'ACS/WFC': 2048.0, 'WFC3/UVIS': 2051.0}


def _det_key(key):
    return '/'.join(str(key).split('/')[:2])


def _beta(e):
    """('amp', [4 floats]) | ('par', float) | None for a per-key entry (training spec_pulls_var: beta_par_amp wins)."""
    if e.get('beta_par_amp') is not None:
        return 'amp', [float(b) for b in e['beta_par_amp']]
    if e.get('beta_par') is not None:
        return 'par', float(e['beta_par'])
    return None


def _validate(path):
    s = json.load(open(path))
    if s.get('model') != 'starH':
        raise ValueError(f'{path}: noise model is {s.get("model")!r}, not starH')
    rm = s.get('readout_model')
    if rm is not None and rm != READOUT_MODEL:
        raise ValueError(f'{path}: readout_model {rm!r} is not {READOUT_MODEL!r} (the only one bp3m implements)')
    for k, e in s['per_key'].items():
        if len(e['s_meas']) != len(e['mag_edges']) + 1:
            raise ValueError(f'{path}: {k}: {len(e["s_meas"])} s_meas for {len(e["mag_edges"])} edges')
        if min(e['s_meas']) <= 0 or e['floor_px2'] < 0:
            raise ValueError(f'{path}: {k}: non-positive s_meas or negative floor')
        bam = e.get('beta_par_amp')
        if bam is not None:
            if not isinstance(bam, (list, tuple)) or len(bam) != 4:
                raise ValueError(f'{path}: {k}: beta_par_amp must be a list of 4 (amplifiers A-D), got {bam!r}')
        bp = e.get('beta_par')
        if bp is not None and (isinstance(bp, bool) or not isinstance(bp, (int, float))):
            raise ValueError(f'{path}: {k}: beta_par must be a float, got {bp!r}')
        b = _beta(e)
        if b is None:
            continue
        if rm is None:              # a beta the runtime would silently drop (spec: no readout_model -> g = 1)
            raise ValueError(f'{path}: {k} carries a readout beta but the model has no readout_model')
        vals = b[1] if b[0] == 'amp' else [b[1]]
        if not all(np.isfinite(v) and v > -1.0 for v in vals):        # g = 1 + beta d/2048 > 0 for every d in [0, 2048]
            raise ValueError(f'{path}: {k}: readout beta {vals} must be finite and > -1')
        dk = _det_key(k)
        if dk not in READOUT_HALF_PX:
            raise ValueError(f'{path}: {k}: readout beta for {dk}, which has no readout geometry in bp3m (ACS/WFC, WFC3/UVIS only)')
        half = e.get('readout_half_px', s.get('readout_half_px'))
        if half is None or float(half) not in (2048.0, 2051.0) or float(half) != READOUT_HALF_PX[dk]:
            raise ValueError(f'{path}: {k}: readout_half_px {half!r} (must be {READOUT_HALF_PX[dk]:g} for {dk})')
        vs = e.get('visit_scale')
        if vs and vs.get('keep', True) and float(vs.get('fold4_gain_mean_inflation', np.nan)) > 0:
            # spec section 5 (a): its text inflates k^2 by exp(tau^2/2), but the training's fold4_gain_mean_inflation scales the
            # TOTAL variance (k^2 g c + floor): not implemented until that is settled -- never applied or dropped silently
            raise ValueError(f'{path}: {k}: visit_scale with fold4_gain_mean_inflation > 0 (mean inflation, spec section 5a) is '
                             f'not implemented in bp3m')
    return s


def readout_geometry(det_key, x, y, chip, offsets=None):
    """(d, amp): parallel readout distance d [px] (clipped to [0, 2048]) and amplifier (0..3 = A..D) of detections from their
    RAW catalogue x, y (full-frame, as the cross-match uses) and chip_ext, on the PHYSICAL chip (11-29, decision 10:
    bp3m.chip_geometry.physical_chip with the catalogue's CHIP{ext}_Y_OFFSET `offsets`; a single-extension subarray of the
    top chip has chip_ext 1).  Bottom chip (reads at y = 0): d = y; top chip: d = 2048 - (y - HALF), HALF = 2048 (ACS/WFC),
    2051 (WFC3/UVIS).  Full frames: bit-identical to the starHF3 training (fit_noise_hf3.dpar / amp_of).

    Hard errors: a detector without this geometry; missing / non-finite coordinates; chip_ext other than 1 / 4; an AMBIGUOUS
    row (WFC3/UVIS chip_ext 1 at 2048 <= y < 2051 without the catalogue offsets); a y that contradicts its chip."""
    from bp3m.chip_geometry import physical_chip
    dk = _det_key(det_key)
    if dk not in READOUT_HALF_PX:
        raise ValueError(f'hst_noise.readout_distance: no readout geometry for {det_key!r} (ACS/WFC, WFC3/UVIS only)')
    if x is None or y is None or chip is None:
        raise ValueError(f'hst_noise.readout_distance: {det_key}: raw x, y and chip_ext are required')
    x = np.asarray(x, float); y = np.asarray(y, float); chip = np.asarray(chip).astype(int)
    if not (x.shape == y.shape == chip.shape):
        raise ValueError(f'hst_noise.readout_distance: {det_key}: x {x.shape}, y {y.shape}, chip {chip.shape} differ in shape')
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError(f'hst_noise.readout_distance: {det_key}: {int((~(np.isfinite(x) & np.isfinite(y))).sum())} row(s) '
                         f'without finite raw x, y')
    try:
        pchip, ych = physical_chip(dk, chip, y, offsets)
    except ValueError as e:
        raise ValueError(f'hst_noise.readout_distance: {e}')
    return np.clip(np.where(pchip == 1, ych, 2048.0 - ych), 0.0, 2048.0), amplifier(x, pchip)


def readout_distance(det_key, x, y, chip, offsets=None):
    """Parallel readout distance d [px] on the physical chip (readout_geometry)."""
    return readout_geometry(det_key, x, y, chip, offsets)[0]


def amplifier(x, chip):
    """Amplifier 0..3 = A, B, C, D (pos_corr_basis._amp; training fit_noise_hf3.amp_of)."""
    return np.where(np.asarray(chip).astype(int) == 4, 0, 2) + (np.asarray(x, float) >= 2048)


def readout_record():
    """run_config entry 'hst_noise_readout': whether (and for which keys) the noise uses the readout distance (None: no model)."""
    if model_path() is None:
        return None
    s = _STATE['spec']; per = s['per_key']
    kb = sorted(k for k, e in per.items() if (_beta(e) or ('',))[0] == 'par')
    ka = sorted(k for k, e in per.items() if (_beta(e) or ('',))[0] == 'amp')
    return {'uses_readout_distance': bool(kb or ka), 'readout_model': s.get('readout_model'),
            'keys_beta_par': kb, 'keys_beta_par_amp': ka,
            'visit_scale_not_applied': sorted(k for k, e in per.items() if e.get('visit_scale')),
            'coordinates': 'raw catalogue x, y, chip_ext + CHIPn_Y_OFFSET -> physical chip (d = y | 2048 - (y - HALF), HALF ACS/WFC 2048, WFC3/UVIS 2051; '
                           'clipped to [0, 2048]; g = 1 + beta d / 2048)' if (kb or ka) else None}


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


def single_floor(rec, stage):
    """12-27 (job 1386zv): ONE position-error floor from a recorded value.  A joint run with more than one image telescope
    records {'HST': px, 'JWST': px} (each in its detector's own pixels); a stage that applies one floor to every image cannot
    use that and STOPS (it crashed with a TypeError before).  A record with one telescope gives that telescope's floor."""
    if rec is None:
        return None
    if isinstance(rec, dict):
        if len(rec) == 1:
            return float(next(iter(rec.values())))
        raise SystemExit(f"{stage}: the alignment records a position-error floor per image telescope ({rec}); this stage applies "
                         f"one floor to every image and does not yet carry one per image telescope.  Not run with one of them "
                         f"for all images.")
    return float(rec)


def floor_of_telescope(rec, telescope):
    """12-27 (audit review 248 item 8): the floor of ONE image telescope from a floor given as one number (every telescope)
    or per telescope; None when it is not given for that telescope (or not at all)."""
    if rec is None:
        return None
    if isinstance(rec, dict):
        v = {str(k).upper(): x for k, x in rec.items()}.get(str(telescope).upper())
        return None if v is None else float(v)
    return float(rec)


def recorded_floor(cfg, stage, upstream, cli_value=None):
    """12-23 (audit S6): the position-error floor a later stage takes from the alignment it starts from.  An explicit value wins;
    otherwise the alignment's recorded pos_err_floor; if it recorded none, STOP.  No value is assumed: alignments from before
    the floor was recorded used 0.05 px by the default of their time, but that cannot be verified from the record, and the
    default has since changed to 0.01 px."""
    if cli_value is not None:
        return float(cli_value)
    if cfg and 'pos_err_floor' in cfg and cfg['pos_err_floor'] is not None:
        return single_floor(cfg['pos_err_floor'], stage)
    raise SystemExit(f"{stage}: the {upstream} run_config records no pos_err_floor and none was given.  Give --pos_err_floor "
                     f"explicitly (alignments older than the record used 0.05 px by default; today's default is "
                     f"{DEFAULT_FLOOR_PX} px); no value is assumed.")


def uncovered_floor(pos_err_floor):
    v = os.environ.get(UNC_ENV)
    if v not in (None, ''):
        return float(v)
    if isinstance(pos_err_floor, dict):        # 12-27: a joint run's floor per image telescope (recorded as given)
        return {str(k): float(x) for k, x in pos_err_floor.items()}
    return float(pos_err_floor or 0.0)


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


def covariance(meta, mag, cxx, cyy, cxy, pos_err_floor, x=None, y=None, chip=None, offsets=None):
    """Per-detection (cxx, cyy, cxy) in px^2 for the rows of one image (meta: instrument / detector / filter).
    x, y, chip: the RAW catalogue x, y, chip_ext of the same rows (required when the key has a readout beta); offsets: the
    catalogue's {ext: CHIP{ext}_Y_OFFSET} (bp3m.chip_geometry.offsets_from_header) for the physical chip (11-29)."""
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
    b = _beta(e)
    if b is not None:                      # 11-29 (starHF3): k^2 (1 + beta d / 2048), d from the raw x, y, chip_ext
        if x is None or y is None or chip is None:
            raise ValueError(f'hst_noise: {key} has a readout term ({_STATE["spec"].get("readout_model")}) but the raw x, y, '
                             f'chip_ext of the rows were not given')
        if np.shape(x) != mag.shape:
            raise ValueError(f'hst_noise: {key}: {np.shape(x)} raw x for {mag.shape} rows')
        d, amp = readout_geometry(key, x, y, chip, offsets)
        beta = np.asarray(b[1], float)[amp] if b[0] == 'amp' else b[1]
        s = s * (1.0 + beta * (d / 2048.0))                    # as the training: dn = d / 2048, g = 1 + beta dn
    fl = float(e['floor_px2']) + f2; m2 = FLOOR_MEAS_PX ** 2
    return s * (cxx + m2) + fl, s * (cyy + m2) + fl, s * cxy
