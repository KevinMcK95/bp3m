"""External photometry for GD-1 (user 10-24: cross-match to external surveys instead of downloading more MegaCam filters).
Legacy Surveys DR10 Tractor catalogue (BASS/MzLS g r z in the north, DECaLS g r (i) z in the south, unWISE W1/W2, Gaia ref)
from NOIRLab Astro Data Lab TAP, over 0.5 x 0.5 deg RA/Dec tiles that touch any GD-1 MegaCam frame footprint (prototype +
expansion + +-3 deg extension).  brick_primary only; any of g/r/z brighter than 25 mag.  One parquet per tile in
external/ls_dr10/ (cached; reruns skip finished tiles).  4 workers, retries with backoff; a tile that still fails is listed
and the script exits non-zero (no partial-catalogue fallback).  Log: idx/n_total, rows, seconds, running success rate."""
import sys, time, numpy as np, pandas as pd, pyvo
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; OUT = G / 'external/ls_dr10'; OUT.mkdir(parents=True, exist_ok=True)
F = pd.concat([pd.read_csv(G / f'coverage/{f}')[['ra_c', 'dec_c']] for f in ('selected_frames.csv', 'expansion_frames.csv', 'ext3_frames.csv')])
T = 0.5; tiles = set()
for r in F.itertuples():
    hw = 0.48 / np.cos(np.radians(r.dec_c)) + 0.05
    for ra in np.arange(np.floor((r.ra_c - hw) / T) * T, r.ra_c + hw, T):
        for de in np.arange(np.floor((r.dec_c - 0.52) / T) * T, r.dec_c + 0.52, T): tiles.add((round(ra % 360, 2), round(de, 2)))
tiles = sorted(tiles); pd.DataFrame(tiles, columns=['ra0', 'dec0']).to_csv(OUT / 'tiles.csv', index=False)
COLS = ('ls_id, ra, dec, type, release, maskbits, fitbits, ebv, ref_cat, ref_id, gaia_phot_g_mean_mag, shape_r, '
        + ', '.join(f'flux_{b}, flux_ivar_{b}, mw_transmission_{b}, nobs_{b}' for b in 'griz') + ', fracflux_g, fracflux_r, fracflux_z, fracmasked_r, '
        + 'flux_w1, flux_w2, flux_ivar_w1, flux_ivar_w2')
svc = pyvo.dal.TAPService('https://datalab.noirlab.edu/tap')
def fetch(t):
    ra0, de0 = t; f = OUT / f'tile_{ra0:07.2f}_{de0:+06.2f}.parquet'
    if f.exists(): return t, -1, 0.0, None
    q = (f'SELECT {COLS} FROM ls_dr10.tractor WHERE brick_primary = 1 AND ra >= {ra0} AND ra < {ra0 + T} AND dec >= {de0} AND dec < {de0 + T} '
         'AND (flux_g > 0.1 OR flux_r > 0.1 OR flux_z > 0.1)')
    t0 = time.time(); err = None
    for k in range(6):
        try:
            d = svc.search(q, maxrec=2_000_000).to_table().to_pandas()
            for c in d.columns:
                if d[c].dtype == object: d[c] = d[c].apply(lambda v: v.decode() if isinstance(v, bytes) else v)
            d.to_parquet(f, index=False); return t, len(d), time.time() - t0, None
        except Exception as ex: err = str(ex)[:120]; time.sleep(30 * (k + 1))
    return t, 0, time.time() - t0, err
print(f'{len(tiles)} tiles of {T} deg ({len(tiles) * T * T:.0f} deg2 box area) touching {len(F)} MegaCam frames', flush=True)
n = len(tiles); ok = done = 0; fails = []
with ThreadPoolExecutor(4) as ex:
    for fu in as_completed([ex.submit(fetch, t) for t in tiles]):
        t, nr, dt, err = fu.result(); done += 1
        if err: fails.append((t, err)); print(f'{time.strftime("%H:%M:%S")} [{done}/{n}] tile {t} FAILED: {err}', flush=True); continue
        ok += 1
        if nr >= 0 and (done % 25 == 0 or done < 6): print(f'{time.strftime("%H:%M:%S")} [{done}/{n}] tile {t} rows {nr} in {dt:.1f}s; success {ok}/{done}', flush=True)
print(f'{time.strftime("%H:%M:%S")} LS DR10 FETCH DONE: {ok}/{n} tiles ok, {len(fails)} failed', flush=True)
if fails: pd.DataFrame([(a, b, e) for (a, b), e in fails], columns=['ra0', 'dec0', 'err']).to_csv(OUT / 'failed_tiles.csv', index=False); sys.exit(1)
