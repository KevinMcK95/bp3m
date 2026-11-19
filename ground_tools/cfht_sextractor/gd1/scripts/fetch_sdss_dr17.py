"""External photometry for GD-1 (10-24): SDSS DR17 PhotoPrimary ugriz PSF magnitudes (u band = metallicity-sensitive colour)
over the same 0.5-deg tiles as fetch_ls_dr10.py (external/ls_dr10/tiles.csv), psfMag_r < 23.5 or psfMag_g < 23.5, via SkyServer
SQL (astroquery).  One parquet per tile in external/sdss_dr17/ (cached).  2 workers, retries; failed tiles listed and the
script exits non-zero (no partial-catalogue fallback)."""
import sys, time, numpy as np, pandas as pd
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from astroquery.sdss import SDSS
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; OUT = G / 'external/sdss_dr17'; OUT.mkdir(parents=True, exist_ok=True)
tiles = [tuple(r) for r in pd.read_csv(G / 'external/ls_dr10/tiles.csv')[['ra0', 'dec0']].itertuples(index=False)]; T = 0.5
COLS = 'objID, ra, dec, type, clean, flags, ' + ', '.join(f'psfMag_{b}, psfMagErr_{b}, extinction_{b}' for b in 'ugriz')
def fetch(t):
    ra0, de0 = t; f = OUT / f'tile_{ra0:07.2f}_{de0:+06.2f}.parquet'
    if f.exists(): return t, -1, 0.0, None
    q = f'SELECT {COLS} FROM PhotoPrimary WHERE ra >= {ra0} AND ra < {ra0 + T} AND dec >= {de0} AND dec < {de0 + T} AND (psfMag_r < 23.5 OR psfMag_g < 23.5)'
    t0 = time.time(); err = None
    for k in range(6):
        try:
            r = SDSS.query_sql(q, data_release=17, timeout=600)
            d = r.to_pandas() if r is not None else pd.DataFrame(columns=[c.strip() for c in COLS.split(',')])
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
print(f'{time.strftime("%H:%M:%S")} SDSS DR17 FETCH DONE: {ok}/{n} tiles ok, {len(fails)} failed', flush=True)
if fails: pd.DataFrame([(a, b, e) for (a, b), e in fails], columns=['ra0', 'dec0', 'err']).to_csv(OUT / 'failed_tiles.csv', index=False); sys.exit(1)
