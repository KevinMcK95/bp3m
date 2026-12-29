"""Local motion for Gaia stars WITHOUT a measured motion, in the matching step (12-28; audit R640-R664, reviews 327-349).

The matcher places such stars at a typical motion of the field ('fill', field_fill_from_table: ONE value for the whole Gaia
box).  Where the box is dominated by other stars than the images (47Tuc, NGC_6397, NGC_362 and 20 more fields) that value is
wrong by up to ~10 mas/yr: 1 to 2 px in 2002 images.  Rule L2:

  rows     finite motion, pmra_error and pmdec_error < 0.5 mas/yr
  cells    a fixed grid on the sky, 3 arcmin in dec and in ra * cos(dec of the row of cells): the value depends on the place and
           the Gaia table only, not on the image, its epoch or the image list
  area     disc of 4.5 arcmin about the cell centre; with < 100 rows 9, then 18 arcmin; still < 100: the field value stays
  choice   the mode of these rows (field_typical_astrometry) replaces the field value only where the rows PROVE it:
           N(< 1 mas/yr of the new) - N(< 1 mas/yr of the old) > 5 sqrt(sum of both) and the two are > 0.5 mas/yr apart
  small    where that proves nothing: the same test with the disc of 1.5, then 3 arcmin (>= 100 rows): a small cluster on a
           rich field is averaged away at 4.5 arcmin (Lynga_7; audit reviews 360, 361).  NO larger disc after a failure: it
           reaches a neighbour (cells beside Terzan_5) or finds chance clumps (NGC_3109)
  table    the Gaia table the run has loaded (model-corrected), rows outside the model's domain included: in a cluster's core
           nearly all rows are outside, and without them its value is not proven
  star     a star without a motion takes the value (and width) of its own cell, every other star the field value

Switch BP3M_XMATCH_LOCAL_FILL: 'off' (DEFAULT: nothing changes, to the last digit) | 'on'.  It is NOT part of the match key
(as BP3M_XMATCH_DRIFT).  A match made with it carries 'match_motion': 'local' in its status file (the 'switches in effect' of
that file are those of its LAST writer, which may only have added a note).  With 'on', an image that touches a proven cell and
whose match does not carry the record counts as NOT done (redo_reason), and visit groups are looked at again (group_key):
no field holds both kinds of match in silence.  'match_motion_discs' says how many of the image's cells that hold stars
without a motion were proven by which disc ('4.5 arcmin: 3, 1.5 arcmin: 1'); absent = none of its stars took a cell value.  Not redone, but named: marked images and those placed by a special search.
DR4 only (it replaces the whole-field value, which DR3 tables do not have).  Parallax: the field value, unchanged."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

ENV = 'BP3M_XMATCH_LOCAL_FILL'
CELL_DEG = 3 / 60.
RADII_ARCMIN = (4.5, 9., 18.)
SMALL_ARCMIN = (1.5, 3.)   # tried only where RADII_ARCMIN prove nothing
MIN_ROWS = 100
MAX_ERR = 0.5          # mas/yr
MIN_APART = 0.5        # mas/yr


def mode(env=None) -> str:
    """'on' | 'off' (default); anything else is an error.  Read at call time."""
    v = str((os.environ if env is None else env).get(ENV, '') or '').strip().lower() or 'off'
    if v not in ('on', 'off'):
        raise ValueError(f"{ENV}={v!r}: 'on' or 'off'")
    return v


NOTE = 'local_motion.txt'      # written by the matcher in the image's scratch folder; its text goes into the status file


def leave_note(work, discs: str) -> None:
    (Path(work) / NOTE).write_text(discs)


def clear_note(work) -> None:
    (Path(work) / NOTE).unlink(missing_ok=True)


def record(work=None) -> dict:
    """What a status file of a match attempt made NOW must carry ({} with the switch off: files unchanged)."""
    if mode() != 'on':
        return {}
    p = Path(work) / NOTE if work is not None else None
    return {'match_motion': 'local', **({'match_motion_discs': p.read_text()} if p is not None and p.exists() else {})}


def group_key(params_key: dict, field_fill) -> dict:
    """The visit-group memory's params: another key when local values are in use (a member that failed with the field value may be
    found now; its match file, which the memory looks at, is the same: none)."""
    return dict(params_key, match_motion='local') if (field_fill or {}).get('cells') else params_key


SPECIAL = ('drift_search', 'seeded_retry', 'second_round', 'way_back')


def redo_reason(status: "dict | None", image_path, field_fill: dict, marked: bool = False) -> tuple:
    """('redo' | 'keep' | 'special', text) for an image whose cached match would be kept."""
    if marked or not status or status.get('match_motion') == 'local' or status.get('status') not in ('success', 'failed') or not field_fill.get('cells'):
        return 'keep', ''
    from bp3m.gaia_store import image_disc
    from bp3m.pipeline.cross_match import GAIA_SUBSET_MARGIN_ARCSEC
    d = image_disc(image_path, GAIA_SUBSET_MARGIN_ARCSEC)
    if d is None:
        raise RuntimeError(f"{ENV}=on: no place on the sky for {image_path} (header)")
    n = sum(c in field_fill['cells'] for c in cells_of_discs([d]))
    if not n:
        return 'keep', ''
    if (status.get('origin') or {}).get('how') in SPECIAL or status.get('seed_retry') or status.get('drift'):
        return 'special', 'placed by a special search with the field motion'
    return 'redo', f'matched with the field motion, {n} sky cell(s) of its own are proven'


def cell_of(ra, dec):
    """(j, k) of the grid; arrays or numbers, degrees."""
    j = np.floor(np.asarray(dec, float) / CELL_DEG).astype(int)
    k = np.floor(np.mod(np.asarray(ra, float), 360.) * np.cos(np.radians((j + .5) * CELL_DEG)) / CELL_DEG).astype(int)
    return j, k


def cells_of_discs(discs) -> list:
    """Sorted cells that touch any (ra, dec, radius_deg)."""
    out = set()
    for ra, dec, r in discs:
        for j in range(int(np.floor((dec - r) / CELL_DEG)), int(np.floor((dec + r) / CELL_DEG)) + 1):
            d0 = (j + .5) * CELL_DEG; c = np.cos(np.radians(d0)); n = int(np.ceil(360. * c / CELL_DEG))
            m = int(np.ceil(r / CELL_DEG)) + 1; k0 = int(np.floor((ra % 360.) * c / CELL_DEG))
            for k in range(k0 - m, k0 + m + 1):
                x = ((k + .5) * CELL_DEG - (ra % 360.) * c)
                if np.hypot(x, d0 - dec) <= r + CELL_DEG * .75:
                    out.add((j, k % max(n, 1)))
    return sorted(out)


def cell_values(gaia_df, field_fill: dict, cells) -> dict:
    """{(j, k): (pmra, pmdec, pm_sig, radius of the disc that proved it in arcmin)} of the cells whose rows prove another value than the field's.  gaia_df = the WHOLE field."""
    from bp3m.astro_utils import field_typical_astrometry
    a, b = gaia_df['pmra'].to_numpy(float), gaia_df['pmdec'].to_numpy(float)
    ok = np.isfinite(a) & np.isfinite(b) & (gaia_df['pmra_error'].to_numpy(float) < MAX_ERR) & (gaia_df['pmdec_error'].to_numpy(float) < MAX_ERR)
    dec = gaia_df['dec'].to_numpy(float)[ok]; o = np.argsort(dec, kind='stable')
    dec = dec[o]; ra = gaia_df['ra'].to_numpy(float)[ok][o]; a = a[ok][o]; b = b[ok][o]
    f = (float(field_fill['pmra']), float(field_fill['pmdec'])); out = {}
    for j, k in cells:
        d0 = (j + .5) * CELL_DEG; r0 = (k + .5) * CELL_DEG / np.cos(np.radians(d0))
        lo, hi = np.searchsorted(dec, [d0 - RADII_ARCMIN[-1] / 60. - 1e-9, d0 + RADII_ARCMIN[-1] / 60. + 1e-9])
        s = np.hypot(((ra[lo:hi] - r0 + 180) % 360 - 180) * np.cos(np.radians(d0)), dec[lo:hi] - d0) * 60
        enough = [R for R in RADII_ARCMIN if (s < R).sum() >= MIN_ROWS][:1]
        if not enough:
            continue
        for R in enough + [R for R in SMALL_ARCMIN if (s < R).sum() >= MIN_ROWS]:
            q = s < R
            x, y = a[lo:hi][q], b[lo:hi][q]
            m = field_typical_astrometry(x, y)
            n_new = int((np.hypot(x - m['pmra'], y - m['pmdec']) < 1).sum()); n_old = int((np.hypot(x - f[0], y - f[1]) < 1).sum())
            if n_new - n_old > 5 * np.sqrt(n_new + n_old) and np.hypot(m['pmra'] - f[0], m['pmdec'] - f[1]) > MIN_APART:
                out[(j, k)] = (float(m['pmra']), float(m['pmdec']), float(m['pm_sig']), float(R))
                break
    return out


def add_cells(field_fill: dict, gaia_df, image_paths) -> dict:
    """field_fill with 'cells' for these images; an image whose place cannot be read is an error, never the old value in silence."""
    from bp3m.gaia_store import image_disc
    from bp3m.pipeline.cross_match import GAIA_SUBSET_MARGIN_ARCSEC
    discs = []
    for p in image_paths:
        d = image_disc(p, GAIA_SUBSET_MARGIN_ARCSEC)
        if d is None:
            raise RuntimeError(f"{ENV}=on: no place on the sky for {p} (header)")
        discs.append(d)
    cells = cells_of_discs(discs); v = cell_values(gaia_df, field_fill, cells)
    return dict(field_fill, cells=v, n_cells=len(cells))


def discs_used(cells: dict) -> str:
    """'4.5 arcmin: 3, 1.5 arcmin: 1': how many of these cells were proven by which disc (for the logs)."""
    r = [v[3] for v in cells.values()]
    return ', '.join(f'{x:g} arcmin: {r.count(x)}' for x in sorted(set(r), reverse=True)) or 'none'


def for_rows(gaia_df, field_fill: dict) -> dict:
    """field_fill with one value per row ('row_pmra', 'row_pmdec', 'row_pm_sig'); unchanged when it holds no cell."""
    cells = field_fill.get('cells')
    if not cells:
        return field_fill
    j, k = cell_of(gaia_df['ra'].to_numpy(float), gaia_df['dec'].to_numpy(float))
    keys = sorted(cells); at = {c: i for i, c in enumerate(keys)}
    q = np.fromiter((at.get(c, -1) for c in zip(j.tolist(), k.tolist())), int, len(j)); h = q >= 0
    out = dict(field_fill)
    for i, c in enumerate(('pmra', 'pmdec', 'pm_sig')):
        v = np.full(len(gaia_df), float(field_fill[c])); v[h] = np.array([cells[x][i] for x in keys])[q[h]]
        out['row_' + c] = v
    no = ~np.isfinite(gaia_df['pmra'].to_numpy(float))
    out['discs'] = discs_used({keys[x]: cells[keys[x]] for x in np.unique(q[h & no])})
    out['n_local'] = int((h & no).sum()); out['n_no_motion'] = int(no.sum())
    return out
