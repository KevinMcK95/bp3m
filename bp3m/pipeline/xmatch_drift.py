"""Drifting-pointing search (2026-12-22, opt-in: BP3M_XMATCH_DRIFT=1), run just before the visit-group completion.

Short multi-target visits (2-2.5 s UVIS subarrays, programmes idi5* / iev9*) lose their pointing by up to 20-45 arcsec while the
header still gives the planned position.  Discovery looks only near the header position, so such an image either fails or is
accepted on a handful of chance pairs.  For every image that failed, or matched few stars given its detections:
  1. rotation + scale from the nearest well-matched image of the same visit (header values when there is none);
  2. a pair-histogram search for the shift (1-px bins, 3x3 sum; +-900 px, +-1500 px without a sibling);
  3. only if the peak is unambiguous, the normal match (process_single_image, every production gate) from that guess.
Second round: a rejected image is tried once more when round 1 recovered an image of its visit (which then lends rotation, scale and offset).
The old result stays unless the new one is decisively better (accept()).  Off by default: nothing changes without the switch."""
from __future__ import annotations

import os, shutil
from pathlib import Path

import numpy as np
import pandas as pd
from bp3m import match_trust as _mt   # 12-25: origin record of an accepted match (pure module)

DRIFT_VERSION = 1
MAX_OLD = 25              # candidates: failed, or at most this many matches ...
MAX_OLD_FRAC = 0.15       # ... and at most this fraction of the detections
MIN_DET = 40
SIB_MIN = 40              # matches a sibling needs to lend its rotation / scale
HALF_SIB, HALF_NOSIB = 900, 1500          # px
PEAK_MIN, PEAK_RATIO = 30, 5.0            # peak pair count, and ratio to the next peak
MAX_ROUNDS = 5
MAX_PAIRS = 1.5e9                          # detection x Gaia pairs of one SHIFT search; above it both lists keep their brightest
                                           # (never fewer than 5000 each; the match itself always uses all)
MIN_NEW, GAIN, MAX_RESID_PX = 40, 5.0, 0.6


def enabled() -> bool:
    return os.environ.get('BP3M_XMATCH_DRIFT') == '1'


def is_candidate(status: str, n_old: int, n_det: int) -> bool:
    if n_det < MIN_DET or status not in ('success', 'failed'):
        return False
    return status == 'failed' or (n_old <= MAX_OLD and n_old <= MAX_OLD_FRAC * n_det)


def accept(n_old: int, n_new: int, resid_px: float) -> bool:
    return bool(n_new >= MIN_NEW and n_new > GAIN * max(n_old, 1) and np.isfinite(resid_px) and resid_px < MAX_RESID_PX)


def shift_search(h, g, M, t, half: int, block: int = 0):
    """Shift (px) added to t that best maps detections h (relative to the reference pixel) onto Gaia g: (shift, peak, next peak).
    Two passes over blocks of detections (histogram, then the pairs at the peak): no pair list is held, so dense fields stay small."""
    from scipy.ndimage import uniform_filter
    G0 = np.asarray(h) @ np.asarray(M).T + np.asarray(t); g = np.asarray(g, float)
    if len(g):
        lo, hi = (G0.min(0) - half, G0.max(0) + half) if len(G0) else (0, 0)
        g = g[np.all((g > lo) & (g < hi), axis=1)]
    if not len(g) or not len(G0):
        return np.zeros(2), 0.0, 0.0
    block = block or max(1, int(4e6 // len(g)))
    b = np.arange(-half, half + 1.0); H = np.zeros((2 * half, 2 * half))
    def pairs(i):
        return (g[:, 0][:, None] - G0[i:i + block, 0]).ravel(), (g[:, 1][:, None] - G0[i:i + block, 1]).ravel()
    for i in range(0, len(G0), block):
        dx, dy = pairs(i); k = (np.abs(dx) < half) & (np.abs(dy) < half)
        H += np.histogram2d(dx[k], dy[k], [b, b])[0]
    H = uniform_filter(H, 3, mode='constant') * 9
    a = np.unravel_index(H.argmax(), H.shape); peak = float(H[a])
    H[max(0, a[0] - 6):a[0] + 7, max(0, a[1] - 6):a[1] + 7] = 0
    px, py = [], []
    for i in range(0, len(G0), block):
        dx, dy = pairs(i); k = (np.abs(dx - b[a[0]] - 0.5) < 2) & (np.abs(dy - b[a[1]] - 0.5) < 2)
        px.append(dx[k]); py.append(dy[k])
    px, py = np.concatenate(px), np.concatenate(py)
    if not len(px):
        return np.zeros(2), peak, float(H.max())
    return np.array([np.median(px), np.median(py)], float), peak, float(H.max())


def _brightest(mag, n_max: int):
    """Index of the n_max brightest (all, in order, when there are no more than that; without magnitudes: an even subsample)."""
    if len(mag) <= n_max:
        return np.arange(len(mag))
    m = np.where(np.isfinite(mag), mag, np.inf)
    return np.sort(np.argsort(m, kind='stable')[:n_max]) if np.isfinite(mag).any() else np.linspace(0, len(mag) - 1, n_max).astype(int)


def _select(h, g, M, t, half: int, mag, gmag):
    """(Gaia rows, detections) for one shift search: Gaia inside the box of the detections AS MAPPED BY THE GUESS (M, t) +- half (the
    guess of a drifted sibling is far from the raw positions), and only the brightest of both above MAX_PAIRS pairs."""
    G0 = np.asarray(h) @ np.asarray(M).T + np.asarray(t)
    w = np.where(np.all((g > G0.min(0) - half) & (g < G0.max(0) + half), axis=1))[0]; n = len(h) * len(w)
    if n <= MAX_PAIRS:
        return w, np.arange(len(h))
    f = np.sqrt(MAX_PAIRS / n)
    return w[_brightest(np.asarray(gmag, float)[w], max(5000, int(f * len(w))))], _brightest(mag, max(5000, int(f * len(h))))


def _xy(catalog):
    from astropy.io import fits
    c = fits.getdata(catalog); x, y = np.asarray(c['x_gdc'], float), np.asarray(c['y_gdc'], float)
    k = np.isfinite(x) & np.isfinite(y)
    mag = next((np.asarray(c[n], float) for n in ('mag_gdc', 'mag_st_gdc', 'mag', 'MAG') if n in c.dtype.names), np.full(len(x), np.nan))
    return x[k], y[k], mag[k]


def _drift_task(args):
    """Worker: guess + search + production match of one image in a scratch folder; writes nothing else."""
    hst, sib, kw, gaia, tmp = args
    from gaia_cross_match import sibling_seed as ss
    from gaia_cross_match.cross_match import get_hst_params
    from bp3m.pipeline.xmatch_groups import _group_task
    note = dict(version=DRIFT_VERSION, sibling=sib['name'] if sib else None)
    try:
        P = get_hst_params(hst['flc'], catalog_file=hst['catalog']); x, y, mag = _xy(hst['catalog'])
        c = np.array([P['x_cen'], P['y_cen']]); ext = lambda v: (float(np.percentile(v, 1)), float(np.percentile(v, 99)))
        if sib:
            S = ss.load_sibling(sib['flc'], sib['catalog'], sib['trans'], get_hst_params)
            M, t, _ = ss.predicted_affine(P, ss.measure_header_error(S['params'], S['trans'], S['xr'], S['yr']), ext(x), ext(y)); half = HALF_SIB
        else:
            M, t, half = np.eye(2) * P['initial_scale'], c.copy(), HALF_NOSIB
        fr = {k: P[k] for k in ('ra_cen', 'dec_cen', 'x_cen', 'y_cen', 'pixel_scale', 'orientat')}
        gx, gy = ss.sky_to_frame(gaia['ra'].to_numpy(float), gaia['dec'].to_numpy(float), fr)
        ok = np.isfinite(gx) & np.isfinite(gy); h = np.column_stack([x, y]) - c; g = np.column_stack([gx, gy])[ok]
        w, d = _select(h, g, M, t, half, mag, gaia['gmag'].to_numpy(float)[ok])
        sh, peak, nxt = shift_search(h[d], g[w], M, t, half)
        note.update(shift_px=[round(float(v), 2) for v in sh], peak=peak, next_peak=nxt)
        if peak < PEAK_MIN or peak < PEAK_RATIO * max(nxt, 1.0):
            note['result'] = 'no unambiguous shift'
            return hst['root'], None, 0, note
        _, tmp, n, err = _group_task((hst, kw, (M, t + sh), tmp, gaia))
        if err:
            note['error'] = err; note['result'] = f'error: {err}'
        elif n:
            m = pd.read_csv(Path(tmp) / 'matched_gaia.csv', usecols=['residual_x', 'residual_y'])
            note['resid_px'] = round(float(np.hypot(m.residual_x, m.residual_y).median()), 4)
        else:
            note['result'] = 'no matches'
        return hst['root'], tmp, n, note
    except Exception as e:
        note['error'] = note['result'] = f'error: {type(e).__name__}: {e}'
        return hst['root'], None, 0, note


def run_drift_pass(folders: list, gaia_df, match_kwargs: dict, params_meta_for, n_processes: int = 4, apply: bool = True, log=print):
    """Returns ({image: note}, number installed).  gaia_df: the field rows of the cross-match (discs of half-diagonal + 90 arcsec, wider than the search)."""
    from types import SimpleNamespace
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    from astropy.io import fits
    from bp3m.pipeline import cross_match as cm, xmatch_groups as xg
    m = xg._mf(); info = {}
    for f in folders:
        r = Path(f['root']); st = xg._status(r)
        info[r.name] = dict(f=f, root=r, status=st.get('status', ''), n=int(st.get('n_matched', 0) or 0))
    cand = []
    for nm, i in info.items():
        if i['status'] == 'failed' or (i['status'] == 'success' and i['n'] <= MAX_OLD):
            kf = m.names(m.key_for(params_meta_for(SimpleNamespace(catalog=i['f']['catalog']))))
            sp = i['root'] / kf['status']
            if os.environ.get('BP3M_REQUIRE_CACHED') == '1' and sp.exists() and str(sp.resolve()) not in m._CREATED:
                continue                                   # matches of an earlier run are never rewritten in a re-alignment
            if is_candidate(i['status'], i['n'], len(_xy(i['f']['catalog'])[0])):
                cand.append(nm)
    log(f"  drifting-pointing search: {len(cand)} of {len(info)} image(s) failed or matched few stars")
    if not cand:
        return {}, 0
    tree = cm.gaia_unit_tree(gaia_df)
    t0 = {}
    def _t(n):
        if n not in t0:
            t0[n] = float(fits.getheader(info[n]['f']['flc'], 0).get('EXPSTART') or np.nan)
        return t0[n]
    def _sib(n):
        s = [(abs(_t(q) - _t(n)), q) for q, i in info.items()
             if q != n and q[:6] == n[:6] and i['status'] == 'success' and i['n'] >= SIB_MIN]
        s = [v for v in s if np.isfinite(v[0])]
        if not s:
            return None
        q = min(s)[1]; f = info[q]['f']
        return dict(name=q, flc=f['flc'], catalog=f['catalog'], trans=str(m.path(info[q]['root'], 'transformation')))
    def _task(n, sib):
        i = info[n]; f = i['f']
        return ({'root': str(i['root']), 'flc': f['flc'], 'catalog': f['catalog']}, sib, match_kwargs,
                cm._gaia_subset_for_image(f['flc'], gaia_df, tree=tree), str(i['root'] / '.xmatch_drift_tmp'))
    notes, n_ok, won = {}, 0, []
    def _done(out):
        nonlocal n_ok
        root, tmp, n, note = out; nm = Path(root).name; i = info[nm]; note.update(n_before=i['n'], n_new=int(n))
        _abr = xg.brightness_gate(tmp, i['f']['flc']) if (n and not note.get('error') and accept(i['n'], n, note.get('resid_px', np.nan))) else None
        if xg.gate_rejects(_abr):      # 12-24: absolute brightness gate; old result kept
            note['result'] = f"absolute brightness: {_abr['reason']}"; note['abs_brightness'] = _abr
        elif _abr is not None:
            note['result'] = 'accepted'; n_ok += 1; won.append(nm)
            if apply:
                note['reason'] = f"drifting pointing: shift {note['shift_px']} px, guess from {note['sibling'] or 'the header'}"
                mem = SimpleNamespace(root=i['root'], name=nm, catalog=i['f']['catalog'])
                xg._accept(mem, Path(tmp), n, params_meta_for(mem), note, True, None, abs_brightness=_abr, origin=_mt.make_origin('drift_search', guess_from=[note['sibling'] or 'the header']))
                i['status'], i['n'] = 'success', int(n)          # a possible sibling for round 2
        else:
            note.setdefault('result', 'not decisively better: old result kept')
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
        notes[nm] = note
        log(f"    {nm}: {note['n_before']} -> {n} (guess {note['sibling'] or 'header'}, shift {note.get('shift_px')}, peak {note.get('peak')} / {note.get('next_peak')}): {note['result']}")
    def _round(todo):
        sibs = {n: _sib(n) for n in todo}          # fixed before the round: results never depend on the order of completion
        if n_processes > 1 and len(todo) > 1:
            nw = min(n_processes, len(todo))
            with ProcessPoolExecutor(max_workers=nw, mp_context=mp.get_context('forkserver')) as ex:
                for _, fu in cm.bounded_as_completed(ex, todo, lambda e, n: e.submit(_drift_task, _task(n, sibs[n])), 2 * nw):
                    _done(fu.result())
        else:
            for n in todo:
                _done(_drift_task(_task(n, sibs[n])))
        return sibs
    had = _round(cand)
    for k in range(2, MAX_ROUNDS + 1):         # again from every newly matched image that is nearer in time than the last guess
        again = [n for n in cand if n not in won and (_sib(n) or {}).get('name') != (had[n] or {}).get('name')] if apply and won else []
        if not again:
            break
        log(f"  drifting-pointing search, round {k}: {len(again)} image(s) with a newly matched image in their visit")
        had.update(_round(again))
    err = [f"{k}: {v['error']}" for k, v in notes.items() if v.get('error')]
    log(f"  drifting-pointing search: {n_ok} image(s) re-matched, {len(cand) - n_ok} unchanged")
    if err:
        raise RuntimeError(f"drifting-pointing search: code error in {len(err)} image(s): " + '; '.join(err[:5]))
    return notes, n_ok
