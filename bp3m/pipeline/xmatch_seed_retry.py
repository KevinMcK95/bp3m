"""Seeded cross-match retry from an image's OWN earlier (q0k-era) plate solution (12-15, user-approved design).

Opt-in only: env BP3M_XMATCH_SEED_LIST=<csv with columns image, seed_transformation> (written by the 12-15 lost-image
census, retry_seed_list.csv, one field at a time).  For a listed image whose keyed status of the run's key is 'failed':
  * the keyed status / log of that failed attempt are copied to *.pre_seedretry_1215 (kept, never deleted),
  * the old solution (transformation*.csv: g = M (h - s_o) + t_o in the OLD header frame) is carried through the sky into
    the CURRENT header frame (get_hst_params of today's catalogue) -> guess (M, t),
  * process_single_image runs ONCE with guess_affine (direct association within 1.5 px, else 4P discovery narrowed to
    +-10 px).  Every gate is the production one, unchanged: min-matches (incl. counted / 2p_flagged rule), residual sigma
    <= 1 px, chance-coincidence P < 1e-3 + min counted pairs, plausibility gate.  No wide / very-wide attempts.
  * the result must also agree with the seed (max over the catalogue footprint <= ACCEPT_PX = 2 px, as the visit-group
    pass) and its zero point with the old one (|dzp| <= ZP_TOL_MAG).  Otherwise it is discarded (status failed).
Images that are not listed are untouched by this module.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

SEED_RETRY_VERSION = 2          # 2 (12-23): residual-sigma gate judged on well-predicted Gaia rows (TIGHT_ERR_PX)
TIGHT_ERR_PX = 0.5              # user OK 12-23: the 1 px scatter gate uses rows whose predicted Gaia position is good to < this (>= 8 rows, else all)
ACCEPT_PX = 2.0
GUESS_MAX_OFFSET = 10.0
ZP_TOL_MAG = 1.0
BACKUP_SUFFIX = '.pre_seedretry_1215'

_LIST = None


def seed_list() -> dict:
    """{image: seed_transformation path} from BP3M_XMATCH_SEED_LIST, or {} (feature off)."""
    global _LIST
    p = os.environ.get('BP3M_XMATCH_SEED_LIST')
    if not p:
        return {}
    if _LIST is None:
        df = pd.read_csv(p)
        missing = [c for c in ('image', 'seed_transformation') if c not in df.columns]
        if missing:
            raise RuntimeError(f'BP3M_XMATCH_SEED_LIST {p}: missing columns {missing}')
        _LIST = dict(zip(df['image'].astype(str), df['seed_transformation'].astype(str)))
        for img, t in _LIST.items():          # no fallback data: a listed seed must exist
            if not Path(t).exists():
                raise RuntimeError(f'BP3M_XMATCH_SEED_LIST: seed transformation of {img} missing: {t}')
    return _LIST


def is_seeded(name: str) -> bool:
    return name in seed_list()


def backup_failed(root: Path, kt: dict) -> list:
    """Copy (never move) the failed attempt's keyed status / log; refuse if a backup already exists (no overwrite)."""
    done = []
    for p in (kt['status'], root / f"processing_log_xmatch_{kt['key']}.txt"):
        if p.exists():
            b = p.with_name(p.name + BACKUP_SUFFIX)
            if b.exists():
                raise RuntimeError(f'seed retry: backup {b} already exists (retry already run for this key?) -- refusing')
            shutil.copy2(p, b); done.append(b.name)
    return done


def _frame(d: dict) -> dict:
    return {k: float(d[k]) for k in ('ra_cen', 'dec_cen', 'x_cen', 'y_cen', 'pixel_scale', 'orientat')}


def guess_from_seed(seed_trans_path, params: dict, xr, yr):
    """Old solution -> (M, t) in today's header frame (g = M (h - c) + t, c = params x_cen / y_cen), via the sky."""
    from gaia_cross_match import sibling_seed as ss
    tr = ss.read_transformation(seed_trans_path)
    hx, hy = ss._grid(xr, yr)
    gxo = tr['A'] * (hx - tr['xs_o']) + tr['B'] * (hy - tr['ys_o']) + tr['xt_o']
    gyo = tr['C'] * (hx - tr['xs_o']) + tr['D'] * (hy - tr['ys_o']) + tr['yt_o']
    ra, de = ss.frame_to_sky(gxo, gyo, _frame(tr))
    gx, gy = ss.sky_to_frame(ra, de, _frame(params))
    c = np.array([params['x_cen'], params['y_cen']])
    X = np.column_stack([hx - c[0], hy - c[1], np.ones_like(hx)])
    px, *_ = np.linalg.lstsq(X, gx, rcond=None)
    py, *_ = np.linalg.lstsq(X, gy, rcond=None)
    M = np.array([[px[0], px[1]], [py[0], py[1]]]); t = np.array([px[2], py[2]])
    lin = float(np.max(np.hypot(X @ px - gx, X @ py - gy)))
    return (M, t), dict(seed_zp=float(tr.get('zp', np.nan)), seed_frame_lin_err_px=lin,
                        seed_frame_shift_px=float(np.median(np.hypot(gx - gxo, gy - gyo))))


def catalogue_extent(catalog):
    from astropy.io import fits
    cat = fits.getdata(catalog)
    x = np.asarray(cat['x_gdc'], float); y = np.asarray(cat['y_gdc'], float)
    ok = np.isfinite(x) & np.isfinite(y)
    return ((float(np.percentile(x[ok], 1)), float(np.percentile(x[ok], 99))),
            (float(np.percentile(y[ok], 1)), float(np.percentile(y[ok], 99))))


def run_seeded(hst_dict: dict, gaia_df, psi_kw: dict, work: Path, name: str):
    """One seeded attempt into the scratch dir `work`.  Returns (ok, note)."""
    from gaia_cross_match.cross_match import process_single_image, get_hst_params
    from gaia_cross_match import sibling_seed as ss
    seed = seed_list()[name]
    params = get_hst_params(hst_dict['flc'], catalog_file=hst_dict['catalog'])
    xr, yr = catalogue_extent(hst_dict['catalog'])
    guess, note = guess_from_seed(seed, params, xr, yr)
    note.update(version=SEED_RETRY_VERSION, seed_transformation=seed, accept_px=ACCEPT_PX, guess_max_offset=GUESS_MAX_OFFSET, resid_tight_px=TIGHT_ERR_PX)
    process_single_image(hst_dict, gaia_df, discovery_max_offset=int(np.ceil(GUESS_MAX_OFFSET)),
                         guess_affine=guess, guess_max_offset=GUESS_MAX_OFFSET, resid_tight_px=TIGHT_ERR_PX, **psi_kw)
    out, tp = work / 'matched_gaia.csv', work / 'transformation.csv'
    from gaia_cross_match import cross_match as _gcm
    _why = _gcm.LAST_REFUSAL.pop(_gcm.refusal_key(hst_dict['flc']), None)      # 12-27: which gate (as the ordinary search records it)
    if not (out.exists() and tp.exists()):
        note['result'] = 'rejected by the production gates' + (f": {_why['reason']}" if _why else ' (see processing_log_xmatch)')
        return False, note
    new = ss.read_transformation(tp)
    c = np.array([params['x_cen'], params['y_cen']])
    M = np.array([[new['A'], new['B']], [new['C'], new['D']]])
    tn = M @ (c - np.array([new['xs_o'], new['ys_o']])) + np.array([new['xt_o'], new['yt_o']])
    hx, hy = ss._grid(xr, yr)
    H = np.column_stack([hx - c[0], hy - c[1]])
    d = float(np.max(np.hypot(*((H @ M.T + tn) - (H @ guess[0].T + guess[1])).T)))
    note['agree_px'] = round(d, 3); note['zp_new'] = float(new.get('zp', np.nan)); note['n_matched'] = int(len(pd.read_csv(out)))
    note['chance_fa_prob'] = float(new.get('chance_fa_prob', np.nan))
    dzp = abs(note['zp_new'] - note['seed_zp'])
    if d > ACCEPT_PX:
        note['result'] = f'disagrees with the seed by {d:.2f} px (> {ACCEPT_PX})'
    elif np.isfinite(dzp) and dzp > ZP_TOL_MAG:
        note['result'] = f'zero point {note["zp_new"]:+.2f} vs seed {note["seed_zp"]:+.2f} (> {ZP_TOL_MAG} mag)'
    else:
        note['result'] = 'accepted'
        return True, note
    for f in ('matched_gaia.csv', 'transformation.csv'):
        (work / f).unlink(missing_ok=True)
    with open(work / 'processing_log.txt', 'a') as lf:
        lf.write(f"\n  seed retry: result discarded: {note['result']}\n")
    return False, note
