"""SDSS DR17 single-epoch astrometry for GD-1 (10-27): PhotoObj (mode 1 primary + mode 2 secondary detections, i.e. every
drift-scan run that imaged the object; no coadds -- Stripe 82 is outside the footprint) joined to Field for the per-band epoch
(mjd_r, mjd_g), airmass, seeing and the field's astrometric-calibration errors (muErr_r, nuErr_r).  Same 0.5-deg tiles and
depth cut as fetch_sdss_dr17.py (psfMag_r < 23.5 or psfMag_g < 23.5).  r-band pixel centroids (rowc_r, colc_r) and the
r-minus-canonical offsets (offsetRa_r, offsetDec_r) are kept so the calibration can use r-band positions only.  One parquet
per tile in external/sdss_dr17_astrom/ (cached).  2 workers, retries; failed tiles listed and the script exits non-zero
(no partial-catalogue fallback).  flags_r = r-band flags (the r-band centroid is the astrometric position; clean and flags combine all bands)."""
import sys, time, numpy as np, pandas as pd
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from astroquery.sdss import SDSS
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; OUT = G / 'external/sdss_dr17_astrom'; OUT.mkdir(parents=True, exist_ok=True)
tiles = [tuple(r) for r in pd.read_csv(G / 'external/ls_dr10/tiles.csv')[['ra0', 'dec0']].itertuples(index=False)]; T = 0.5
PC = ('objID, fieldID, run, rerun, camcol, field, mode, type, clean, flags, flags_r, resolveStatus, ra, dec, raErr, decErr, '
      'rowc_r, colc_r, rowcErr_r, colcErr_r, offsetRa_r, offsetDec_r, offsetRa_g, offsetDec_g, '
      + ', '.join(f'psfMag_{b}, psfMagErr_{b}' for b in 'gri'))
FC = 'mjd_r, mjd_g, airmass_r, airmass_g, psfWidth_r, muErr_r, nuErr_r, quality'
COLS = ', '.join(f'p.{c.strip()}' for c in PC.split(',')) + ', ' + ', '.join(f'f.{c.strip()}' for c in FC.split(','))
NAMES = [c.strip() for c in PC.split(',')] + [c.strip() for c in FC.split(',')]
def fetch(t):
    ra0, de0 = t; f = OUT / f'tile_{ra0:07.2f}_{de0:+06.2f}.parquet'
    if f.exists(): return t, -1, 0.0, None
    q = (f'SELECT {COLS} FROM PhotoObj p JOIN Field f ON f.fieldID = p.fieldID WHERE p.ra >= {ra0} AND p.ra < {ra0 + T} '
         f'AND p.dec >= {de0} AND p.dec < {de0 + T} AND (p.psfMag_r < 23.5 OR p.psfMag_g < 23.5)')
    t0 = time.time(); err = None
    for k in range(6):
        try:
            r = SDSS.query_sql(q, data_release=17, timeout=600)
            d = r.to_pandas() if r is not None else pd.DataFrame(columns=NAMES)
            if len(d) >= 500000: raise RuntimeError(f'{len(d)} rows: SkyServer row cap reached')
            d.to_parquet(f, index=False); return t, len(d), time.time() - t0, None
        except Exception as ex: err = str(ex)[:120]; time.sleep(30 * (k + 1))
    return t, 0, time.time() - t0, err
n = len(tiles); ok = done = 0; fails = []; print(f'{n} tiles', flush=True)
with ThreadPoolExecutor(2) as ex:
    for fu in as_completed([ex.submit(fetch, t) for t in tiles]):
        t, nr, dt, err = fu.result(); done += 1
        if err: fails.append((t, err)); print(f'{time.strftime("%H:%M:%S")} [{done}/{n}] tile {t} FAILED: {err}', flush=True); continue
        ok += 1
        if nr >= 0 and (done % 50 == 0 or done < 4): print(f'{time.strftime("%H:%M:%S")} [{done}/{n}] tile {t} rows {nr} in {dt:.1f}s; success {ok}/{done}', flush=True)
print(f'{time.strftime("%H:%M:%S")} SDSS DR17 ASTROM FETCH DONE: {ok}/{n} tiles ok, {len(fails)} failed', flush=True)
if fails: pd.DataFrame([(a, b, e) for (a, b), e in fails], columns=['ra0', 'dec0', 'err']).to_csv(OUT / 'failed_tiles.csv', index=False); sys.exit(1)
