"""Absolute brightness check of an HST-Gaia match (12-24; Kevin's decision 3 of 12-24, audit reviews 31-36).

Why.  The matcher's magnitude limit (max_mag_diff) is measured from the image's own FREE zero point, and the validator's
0.05 mag test compares images with each other.  Neither knows how bright a Gaia star should be in a filter.  Matches of
Gaia stars to detections on bleed columns / diffraction spikes of saturated stars (which have no catalogue entry) passed
both: 297 of 67,230 accepted images, all more than 5 mag from their filter's normal value.

Value.      median(hst_mag_ab - gaia_gmag) over the matched rows with has_gaia_pms True (rows the match counts).
Reference.  the normal value per (camera, filter): REF_FILE, frozen; built from accepted images with >= REF_MIN_N such rows.
Rule (frozen with the audit before use; the numbers were chosen after seeing the data, so a hold-out is required):
  limit = max(LIMIT_MAG, SCATTER_K * the filter's robust scatter in the table)   [7.65 F225W, 6.15 F275W, 5 elsewhere]
  * |value - reference| > limit and fewer than LABEL_ONLY_N such rows  -> 'reject'  (the match is not accepted)
  * |value - reference| > limit and >= LABEL_ONLY_N such rows          -> 'label'   (kept; strongly reddened true
                                                                                         matches reach 4.6 mag in blue filters)
  * no row with a Gaia motion, or no reference for the camera / filter      -> 'not_judged' (kept, and SAID so: never a pass)
  * otherwise                                                               -> 'pass'
It cannot catch a wrong partner of the right brightness; that is the position veto's job.
The gate judges a match when it is MADE.  It does not look at stored matches: the 296 images marked failed on 12-24/25
still have older 'success' status files under other settings keys (25 files of 12-03 to 12-07; audit review 57).  Code
opens a match only by its exact key, so they are not used today, but a run with one of those old settings would read
the false match back, with the gate at 'on' or not."""
from __future__ import annotations

import csv
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

LIMIT_MAG = 5.0        # reject / label beyond this many mag from the filter's reference, or beyond ...
SCATTER_K = 5.0        # ... this many times the filter's robust scatter in the table (column mad), whichever is LARGER.
                       # 12-24 audit review 48: with 3-5 stars the median of (ultraviolet - G) lands anywhere in the colour
                       # range; idxf02lqq (F275W, 5.09 mag off) is a TRUE match.  Limits: F225W 7.65, F275W 6.15, else 5.
LABEL_ONLY_N = 20      # with at least this many Gaia-motion rows the image is only labelled, never rejected
REF_MIN_N = 20         # an image contributes to a reference only with at least this many Gaia-motion rows
REF_MIN_IMAGES = 5     # a (camera, filter) has a reference only with at least this many such images
REF_FILE = Path(__file__).resolve().parent / 'data' / 'abs_brightness_reference.csv'
VERDICTS = ('pass', 'reject', 'label', 'not_judged')
# The frozen table (audit review 47: a version and a hash, so the limit does not wander when images are added).
TABLE_VERSION = '2026-12-24a'
TABLE_SHA256 = 'd5fa3744fff2ef111ff9b3f73b293817e514c90657069c72c64694618fedf778'
# BP3M_ABS_BRIGHTNESS_GATE: 'on' (DEFAULT since 12-25, Kevin's decision: a 'reject' verdict stops the match from being
# recorded as a success) or 'record' (the verdict is computed and written to the status file, nothing is rejected).
# Records made before the change are read as 'record' (run_provenance.OTHER_LEGACY).
GATE_ENV = 'BP3M_ABS_BRIGHTNESS_GATE'
GATE_MODES = ('record', 'on')


def gate_mode(environ=None) -> str:
    v = str((os.environ if environ is None else environ).get(GATE_ENV, '') or '').strip().lower() or 'on'
    if v not in GATE_MODES:
        raise ValueError(f"{GATE_ENV}={v!r}: use one of {GATE_MODES}")
    return v


def enforced(rec) -> bool:
    """True if this verdict record must stop the match from being recorded (verdict 'reject' with the gate 'on')."""
    return isinstance(rec, dict) and rec.get('verdict') == 'reject' and rec.get('gate') == 'on'


@lru_cache(maxsize=4)
def _load(path: str) -> dict:
    out = {}
    with open(path, newline='') as f:
        for r in csv.DictReader(l for l in f if not l.startswith('#')):
            if int(r['n_images']) >= REF_MIN_IMAGES:
                mad = float(r['mad']) if r.get('mad') not in (None, '') else 0.0
                out[(r['camera'].strip().upper(), r['filter'].strip().upper())] = (float(r['reference']), mad)
    if not out:
        raise ValueError(f'abs_brightness: no reference in {path}')
    return out


@lru_cache(maxsize=1)
def _check_frozen(p: str) -> None:
    import hashlib
    h = hashlib.sha256(open(p, 'rb').read()).hexdigest()
    if h != TABLE_SHA256:
        raise RuntimeError(f'abs_brightness: {p} is not the frozen table {TABLE_VERSION} (sha256 {h[:16]}..., expected '
                           f'{TABLE_SHA256[:16]}...); a new table needs a new TABLE_VERSION and TABLE_SHA256')


def reference(camera: str, filt: str, path=None):
    """Reference value for (camera, filter), or None.  A missing table is an error (no silent pass)."""
    p = str(path or os.environ.get('BP3M_ABS_BRIGHTNESS_REF') or REF_FILE)
    if not os.path.isfile(p):
        raise FileNotFoundError(f'abs_brightness: reference table {p} not found')
    if p == str(REF_FILE):
        _check_frozen(p)
    return _row(camera, filt, p)[0]


def _row(camera, filt, p):
    return _load(p).get((str(camera).strip().upper(), str(filt).strip().upper()), (None, None))


def limit(camera: str, filt: str, path=None):
    """The limit for (camera, filter): max(LIMIT_MAG, SCATTER_K * scatter of the table); None without a reference."""
    reference(camera, filt, path)                              # existence and hash checks
    p = str(path or os.environ.get('BP3M_ABS_BRIGHTNESS_REF') or REF_FILE)
    ref, mad = _row(camera, filt, p)
    return None if ref is None else max(LIMIT_MAG, SCATTER_K * float(mad))


def value(hst_mag_ab, gaia_gmag, has_gaia_pms):
    """(median(hst_mag_ab - gaia_gmag) over rows with a Gaia motion and finite magnitudes, number of such rows)."""
    d = np.asarray(hst_mag_ab, float) - np.asarray(gaia_gmag, float)
    k = np.asarray(has_gaia_pms).astype(bool) & np.isfinite(d)
    n = int(k.sum())
    return (float(np.median(d[k])) if n else float('nan')), n


def judge(hst_mag_ab, gaia_gmag, has_gaia_pms, camera: str, filt: str, path=None) -> dict:
    """The verdict record (written to the match status file as 'abs_brightness')."""
    v, n = value(hst_mag_ab, gaia_gmag, has_gaia_pms)
    ref = reference(camera, filt, path)
    lim = limit(camera, filt, path)
    rec = {'value': v if n else None, 'n_gaia_pm': n, 'camera': str(camera), 'filter': str(filt), 'reference': ref,
           'diff': None, 'limit_mag': lim, 'label_only_n': LABEL_ONLY_N, 'gate': gate_mode(),
           'table': (TABLE_VERSION if path is None and not os.environ.get('BP3M_ABS_BRIGHTNESS_REF') else str(path or os.environ.get('BP3M_ABS_BRIGHTNESS_REF')))}
    if n == 0:
        return dict(rec, verdict='not_judged', reason='no matched star with a Gaia motion')
    if ref is None:
        return dict(rec, verdict='not_judged', reason=f'no reference for {camera} {filt}')
    d = v - ref
    rec['diff'] = d
    if abs(d) <= lim:
        return dict(rec, verdict='pass', reason='')
    why = (f'median (HST AB - Gaia G) of {n} star(s) with Gaia motions is {v:+.2f}, {d:+.2f} mag from the {camera} {filt} '
           f'reference {ref:+.2f} (limit {lim:.2f})')
    if n >= LABEL_ONLY_N:
        return dict(rec, verdict='label', reason=why + f'; kept: {n} >= {LABEL_ONLY_N} stars (labelled only)')
    return dict(rec, verdict='reject', reason=why + ' -- not a match of these stars (saturation spike / bleed column?)')


KEPT = ('pass', 'label', 'not_judged')     # verdicts with which a match may be recorded as a success


def judge_files(matched_csv, flc_path, path=None) -> dict:
    """judge() for a matched file and its exposure.  The ONE entry point of every place that records a successful
    match (tests/test_abs_brightness_1224.py guards that).  A matched file without the three columns (another
    telescope's table) is 'not_judged' and says so; a missing reference table is an error."""
    import pandas as pd
    need = ('hst_mag_ab', 'gaia_gmag', 'has_gaia_pms')
    t = pd.read_csv(str(matched_csv), usecols=lambda c: c in need)
    cam, filt = camera_filter(flc_path)
    miss = [c for c in need if c not in t.columns]
    if miss:
        reference(cam, filt, path)                      # the table must exist even when this image cannot be judged
        return {'value': None, 'n_gaia_pm': 0, 'camera': cam, 'filter': filt, 'reference': None, 'diff': None,
                'limit_mag': LIMIT_MAG, 'label_only_n': LABEL_ONLY_N, 'gate': gate_mode(), 'verdict': 'not_judged',
                'reason': f"matched file has no column(s) {', '.join(miss)}"}
    return judge(t['hst_mag_ab'].to_numpy(), t['gaia_gmag'].to_numpy(), t['has_gaia_pms'].to_numpy(), cam, filt, path)


def require_kept(rec, where: str) -> dict:
    """Raise unless rec is a verdict record that allows a success to be written (the guard inside the status writers):
    a verdict in KEPT, or 'reject' made with the gate in 'record' mode (written, not enforced)."""
    if isinstance(rec, dict) and rec.get('verdict') == 'reject' and rec.get('gate') == 'record':
        return rec
    if not isinstance(rec, dict) or rec.get('verdict') not in KEPT:
        raise RuntimeError(f"{where}: a successful match needs an abs_brightness verdict in {KEPT}; got "
                           f"{rec.get('verdict') if isinstance(rec, dict) else rec!r}")
    return rec


def camera_filter(flc_path) -> tuple:
    """('INSTRUME/DETECTOR', filter) from the exposure's primary header (first non-CLEAR of FILTER, FILTER1, FILTER2)."""
    from astropy.io import fits
    h = fits.getheader(str(flc_path), 0)
    ff = [str(h.get(q, '') or '') for q in ('FILTER', 'FILTER1', 'FILTER2')]
    ff = [q for q in ff if q and not q.upper().startswith('CLEAR')]
    return f"{h.get('INSTRUME', '?')}/{h.get('DETECTOR', '?')}", (ff[0] if ff else '?')
