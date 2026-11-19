"""Gaia DR3 for the full GD-1 MegaCam footprint (10-26 full-area analysis): 1 x 1 deg RA/Dec tiles touching any frame of
coverage/{selected,expansion,ext3}_frames.csv (frame half-size 0.6 deg + the 1.3-deg calibration radius), ESA archive async queries, 5p
covariance terms + photometry.  One parquet per tile in gaia_tiles/ (cached).  3 workers, retries with backoff; a tile
that still fails is listed and the script exits non-zero (no partial-catalogue fallback).
Log: time [idx/n] tile rows seconds success."""
import sys, time, numpy as np, pandas as pd
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from astroquery.gaia import Gaia
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; OUT = G / 'gaia_tiles'; OUT.mkdir(exist_ok=True)
Gaia.ROW_LIMIT = -1
F = pd.concat([pd.read_csv(G / f'coverage/{f}')[['ra_c', 'dec_c']] for f in ('selected_frames.csv', 'expansion_frames.csv', 'ext3_frames.csv')])
tiles = set()
for r in F.itertuples():
    hw = 1.9 / np.cos(np.radians(r.dec_c))
    for ra in np.arange(np.floor(r.ra_c - hw), r.ra_c + hw, 1.0):
        for de in np.arange(np.floor(r.dec_c - 1.9), r.dec_c + 1.9, 1.0): tiles.add((int(ra) % 360, int(de)))
tiles = sorted(tiles); pd.DataFrame(tiles, columns=['ra0', 'dec0']).to_csv(OUT / 'tiles.csv', index=False)
COLS = """source_id, ra, dec, ra_error, dec_error, parallax, parallax_error, pmra, pmra_error, pmdec, pmdec_error,
 ra_dec_corr, ra_parallax_corr, ra_pmra_corr, ra_pmdec_corr, dec_parallax_corr, dec_pmra_corr, dec_pmdec_corr,
 parallax_pmra_corr, parallax_pmdec_corr, pmra_pmdec_corr, phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, bp_rp,
 ruwe, astrometric_params_solved, astrometric_excess_noise, astrometric_excess_noise_sig, ref_epoch"""
def fetch(t):
    ra0, de0 = t; f = OUT / f'tile_{ra0:03d}_{de0:+03d}.parquet'
    if f.exists(): return t, -1, 0.0, None
    q = f'SELECT {COLS} FROM gaiadr3.gaia_source WHERE ra >= {ra0} AND ra < {ra0 + 1} AND dec >= {de0} AND dec < {de0 + 1}'
    t0 = time.time(); err = None
    for k in range(6):
        try:
            d = Gaia.launch_job_async(q).get_results().to_pandas()
            d['source_id'] = d['source_id'].astype('int64'); d.to_parquet(f, index=False); return t, len(d), time.time() - t0, None
        except Exception as ex: err = repr(ex)[:120]; time.sleep(20 * (k + 1))
    return t, 0, time.time() - t0, err
n = len(tiles); ok = done = 0; fails = []
print(f'{time.strftime("%F %T")} {n} tiles of 1 deg touching {len(F)} frames', flush=True)
with ThreadPoolExecutor(3) as ex:
    for fu in as_completed([ex.submit(fetch, t) for t in tiles]):
        t, nr, dt, err = fu.result(); done += 1
        if err: fails.append((t, err)); print(f'{time.strftime("%T")} [{done}/{n}] tile {t} FAILED: {err}', flush=True); continue
        ok += 1
        if nr >= 0 and (done % 50 == 0 or done < 4): print(f'{time.strftime("%T")} [{done}/{n}] tile {t} rows {nr} in {dt:.1f}s; success {ok}/{done}', flush=True)
print(f'{time.strftime("%F %T")} GAIA TILES DONE: {ok}/{n} ok, {len(fails)} failed', flush=True)
if fails: pd.DataFrame([(a, b, e) for (a, b), e in fails], columns=['ra0', 'dec0', 'err']).to_csv(OUT / 'failed_tiles.csv', index=False); sys.exit(1)
