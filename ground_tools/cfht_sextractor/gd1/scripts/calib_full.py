"""Full-area astrometric calibration (10-26): calib_frame.calibrate() unchanged (per-CCD cubic to Gaia DR3 at the frame
epoch, frame DCR colour term, 70/30 hash split of the Gaia stars), but Gaia comes from the 1-deg tiles of gaia_tiles/
(fetch_gaia_tiles.py) around each frame instead of the prototype's 16 boxes.  Output astrom_full/<exp>.fits (+ .qa.csv).
A frame whose Gaia tiles are missing is a hard error (no fallback).  Usage: calib_full.py <cat.ldac> [...]"""
import sys, os, time, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import calib_frame
from ldac import read_ldac
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; OUT = G / 'astrom_full'; OUT.mkdir(exist_ok=True)

def gaia_near(ra0, dec0, r=1.3):
    hw = r / np.cos(np.radians(dec0)); parts = []
    for ra in range(int(np.floor(ra0 - hw)), int(np.floor(ra0 + hw)) + 1):
        for de in range(int(np.floor(dec0 - r)), int(np.floor(dec0 + r)) + 1):
            f = G / f'gaia_tiles/tile_{ra % 360:03d}_{de:+03d}.parquet'
            if not f.exists():
                raise FileNotFoundError(f'Gaia tile missing: {f}')
            parts.append(pd.read_parquet(f))
    return pd.concat(parts, ignore_index=True).drop_duplicates('source_id').reset_index(drop=True)

for cat in sys.argv[1:]:
    exp = os.path.basename(cat).split('.')[0]; out = OUT / f'{exp}.fits'
    if out.exists():
        continue
    t0 = time.time()
    D = read_ldac(cat)
    ra0, dec0 = np.median(D.ALPHAWIN_J2000), np.median(D.DELTAWIN_J2000)
    tmp = OUT / f'{exp}.tmp.fits'                    # atomic: a killed run leaves only *.tmp.* files, never a partial <exp>.fits
    calib_frame.calibrate(cat, str(tmp), gaia_near(ra0, dec0))
    os.replace(OUT / f'{exp}.tmp.qa.csv', OUT / f'{exp}.qa.csv'); os.replace(tmp, out)
    print(f'  {exp} {time.time() - t0:.0f}s', flush=True)
