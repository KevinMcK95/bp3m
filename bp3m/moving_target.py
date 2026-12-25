"""Moving-target exposures with a trail (Kevin 12-25, decision 2; audit reviews 73 and 74).  PURE MODULE: nothing calls it yet.

HST exposures taken in moving-target mode (primary header MTFLAG = T) track a solar-system body; the stars trail.  The rule:

    MTFLAG = T  and  span of the pointing track over the exposure > LIMIT_PX (2 px)  ->  'fail'  (a failed observation)
    MTFLAG = T  and  span <= 2 px                                                   ->  'pass'
    MTFLAG = T  and  no jitter file / fewer than MIN_ROWS (3) usable rows      ->  'unknown': not failed and not passed
                                                                                  silently; label "trail unknown", NO GDC label
    MTFLAG not T                                                              ->  'not_moving_target' (not judged)

The motion is measured from the exposure's jitter file (*_jit.fits, one table per exposure, columns Seconds, RA, DEC, one
row per 3 s): the SPAN of the track = the largest distance on the sky between any two usable rows, in image pixels,
scaled by EXPTIME / (Seconds of the last row - Seconds of the first row), because the rows do not span the whole
exposure (4 rows of a 12 s exposure span 9 s).  The net motion (first to last row, scaled alike) is kept in the record
but not judged: HST's orbital motion bends the track, and one that goes out 3 px and comes back has net 0 while the
stars are smeared over 3 px (audit review 75).  RA differences are wrapped to +-180 deg.  The pointing change between two exposures read from the headers is NEVER used: it counts
telescope offsets as motion and misses HST's own orbital motion (audit review 73; my MOVTARG/mt_trail.csv was wrong both ways).
"""
from __future__ import annotations

import os

import numpy as np

LIMIT_PX = 2.0
MIN_ROWS = 3
END_TOL_S = 0.01          # a row is 'after the end' when its Seconds exceed EXPTIME by more than this


def _is_mt(flag) -> bool:
    return flag is True or str(flag).strip().upper() in ('T', 'TRUE')


def _out(verdict, reason, **kw):
    d = {'verdict': verdict, 'failed': verdict == 'fail', 'gdc_label_ok': verdict in ('pass', 'not_moving_target'),
         'reason': reason, 'limit_px': LIMIT_PX, 'net_px': None, 'raw_px': None, 'span_px': None, 'judged_px': None, 'rows': 0, 'rows_after_end': 0}
    d.update(kw)
    return d


def judge(mtflag, exptime, pix_arcsec, seconds, ra, dec) -> dict:
    """The verdict for one exposure.  seconds, ra (deg), dec (deg): the rows of its jitter table (or None).  Returns
    {'verdict', 'failed', 'gdc_label_ok', 'reason', 'limit_px', 'span_px' = 'judged_px' (largest distance between two
    rows, scaled to EXPTIME), 'net_px' (first to last row, scaled), 'raw_px' (first to last row, not scaled), 'rows'}."""
    if not _is_mt(mtflag):
        return _out('not_moving_target', 'MTFLAG is not T')
    try:
        t = np.asarray(seconds, float).ravel(); a = np.asarray(ra, float).ravel(); d = np.asarray(dec, float).ravel()
    except (TypeError, ValueError):
        t = a = d = np.zeros(0)
    if not (len(t) == len(a) == len(d)):
        return _out('unknown', 'trail unknown: jitter columns of different length')
    try:
        ex = float(exptime); ps = float(pix_arcsec)
    except (TypeError, ValueError):
        ex = ps = float('nan')
    ok = np.isfinite(t) & np.isfinite(a) & np.isfinite(d) & (a != 0.0)
    # no row after the end of the exposure (audit review 81): a closing row stamped after EXPTIME can already show the
    # telescope leaving (j8mbjdu7q: 36 arcsec in a row at 501.0 s of a 500 s exposure)
    late = ok & (t > ex + END_TOL_S) if np.isfinite(ex) and ex > 0 else np.zeros(len(t), bool)
    n_late = int(late.sum()); ok &= ~late
    t, a, d = t[ok], a[ok], d[ok]
    if len(t) < MIN_ROWS:
        return _out('unknown', f'trail unknown: {len(t)} usable jitter rows inside the exposure (at least {MIN_ROWS} needed)',
                    rows=int(len(t)), rows_after_end=n_late)
    span = float(t[-1] - t[0])
    if not (np.isfinite(ex) and ex > 0 and np.isfinite(ps) and ps > 0 and span > 0):
        return _out('unknown', f'trail unknown: EXPTIME {exptime!r}, pixel scale {pix_arcsec!r}, jitter time span {span:g} s',
                    rows=int(len(t)), rows_after_end=n_late)
    # positions in px relative to the first row; the RA difference wrapped to +-180 deg (a track across RA 0 / 360)
    x = ((a - a[0] + 180.0) % 360.0 - 180.0) * np.cos(np.radians(d[0])) * 3600.0 / ps
    y = (d - d[0]) * 3600.0 / ps
    raw = float(np.hypot(x[-1], y[-1]))
    net = raw * ex / span
    far = 0.0                                               # the largest distance between ANY two usable rows
    for i in range(0, len(x), 512):                         # in blocks: a 3000 s exposure has 1000 rows
        far = max(far, float(np.max(np.hypot(x[i:i + 512, None] - x[None, :], y[i:i + 512, None] - y[None, :]))))
    sp = far * ex / span
    v = 'fail' if sp > LIMIT_PX else 'pass'
    return _out(v, f"moving-target exposure (MTFLAG=T): the pointing track has a span of {sp:.2f} px over the exposure "
                   f"({'above' if v == 'fail' else 'not above'} the limit of {LIMIT_PX:g} px; net motion {net:.2f} px)",
                net_px=round(net, 3), raw_px=round(raw, 3), span_px=round(sp, 3), judged_px=round(sp, 3), rows=int(len(t)), rows_after_end=n_late,
                span_s=round(span, 2), exptime=ex, pix_arcsec=round(ps, 6))


def judge_files(flc_path, jit_paths) -> dict:
    """judge() for an image file and the candidate jitter files of its folder.  The table used is the one whose EXPNAME
    shares the first 8 characters with the image's ROOTNAME (a file with a single table without EXPNAME is taken if its
    file name does).  No such table: 'unknown'."""
    from astropy.io import fits
    h0 = fits.getheader(flc_path, 0)
    if not _is_mt(h0.get('MTFLAG')):
        return judge(h0.get('MTFLAG'), None, None, None, None, None)
    h1 = fits.getheader(flc_path, 1)
    try:
        ps = 3600.0 * float(np.sqrt(abs(h1['CD1_1'] * h1['CD2_2'] - h1['CD1_2'] * h1['CD2_1'])))
    except (KeyError, TypeError, ValueError):
        ps = None
    root = str(h0.get('ROOTNAME') or os.path.basename(str(flc_path)).split('_')[0]).strip().lower()[:8]
    for jp in sorted(str(p) for p in (jit_paths or [])):
        with fits.open(jp) as hd:
            for e in hd[1:]:
                name = str(e.header.get('EXPNAME') or '').strip().lower()
                if not name and len(hd) == 2:
                    name = os.path.basename(jp).split('_')[0].lower()
                if name[:8] != root or e.data is None:
                    continue
                cols = {c.lower(): c for c in e.columns.names}
                if not all(c in cols for c in ('seconds', 'ra', 'dec')):
                    continue
                v = judge(h0.get('MTFLAG'), h0.get('EXPTIME'), ps, e.data[cols['seconds']], e.data[cols['ra']], e.data[cols['dec']])
                v['jitter_file'] = os.path.basename(jp)
                return v
    v = _out('unknown', 'trail unknown: no jitter table for this exposure')
    v['jitter_file'] = None
    return v
