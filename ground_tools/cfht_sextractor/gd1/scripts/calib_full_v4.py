"""v4 driver (11-02 late; HARD RULE full 5D propagation): calib_full_v3.py with calib_frame_v4 (v3 maps / error components, Gaia
calibrators propagated in 5D with the L21-corrected parallax); output astrom_v4/ (GD1_ASTROM_OUT overrides, for tests).  The Gaia
tiles get their L21 zero point from gaia_tiles_zp/ (gaia_zp_tiles.py, bp3m env; a missing tile / source is a hard error).
v3 docstring follows.
v3 driver (11-02): calib_full_v2.py with calib_frame_v3 (same maps, per-detection error components); output astrom_v3/
(GD1_ASTROM_OUT overrides, for tests).  v2 docstring follows.
Full-area astrometric calibration v2 (10-27): calib_frame_v2.calibrate (joint nonlinear DCR along the parallactic direction in
LS DR10 observed g-z) for every catalogued frame.  Gaia from gaia_tiles/ (1.3-deg radius, as calib_full.py); LS g-z of each Gaia
star from external/ls_dr10 tiles (nearest within 0.5", Gaia 2016 vs LS ~2017 positions; observed fluxes, both > 0).  A missing
Gaia or LS tile is a hard error (no fallback).  Output astrom_v2/<exp>.fits (+ .qa.csv); v1 astrom_full/ is untouched.
Usage: calib_full_v2.py <cat.ldac> [...]"""
import sys, os, glob, time, numpy as np, pandas as pd
from pathlib import Path
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).parent))
import calib_frame_v4, gaia5d
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; OUT = Path(os.environ.get('GD1_ASTROM_OUT', G / 'astrom_v4')); OUT.mkdir(exist_ok=True)
LST = pd.read_csv(G / 'external/ls_dr10/tiles.csv')

def gaia_near(ra0, dec0, r=1.3):
    hw = r / np.cos(np.radians(dec0)); parts = []; names = []
    for ra in range(int(np.floor(ra0 - hw)), int(np.floor(ra0 + hw)) + 1):
        for de in range(int(np.floor(dec0 - r)), int(np.floor(dec0 + r)) + 1):
            f = G / f'gaia_tiles/tile_{ra % 360:03d}_{de:+03d}.parquet'
            if not f.exists(): raise FileNotFoundError(f'Gaia tile missing: {f}')
            parts.append(pd.read_parquet(f)); names.append(f.name)
    g = pd.concat(parts, ignore_index=True).drop_duplicates('source_id').reset_index(drop=True)
    g['zp_l21'] = gaia5d.load_zp(g.source_id.values, names)                # v4: L21 zero point (hard error if missing)
    return g

def ls_gz(gaia, ra0, dec0, r=1.3):
    """LS observed g-z per Gaia source_id (NaN where no LS match / non-positive flux).  Every LS tile overlapping the region
    must exist on disk (tiles.csv lists the fetched set; a region tile outside it means the LS coverage there is absent)."""
    hw = r / np.cos(np.radians(dec0))
    T = LST[(LST.ra0 + 0.5 >= ra0 - hw) & (LST.ra0 <= ra0 + hw) & (LST.dec0 + 0.5 >= dec0 - r) & (LST.dec0 <= dec0 + r)]
    fs = [G / f'external/ls_dr10/tile_{a:07.2f}_{b:+06.2f}.parquet' for a, b in zip(T.ra0, T.dec0)]
    miss = [str(f) for f in fs if not f.exists()]
    if miss: raise FileNotFoundError(f'LS tiles missing: {miss[:3]}')
    L = pd.concat([pd.read_parquet(f, columns=['ra', 'dec', 'flux_g', 'flux_z']) for f in fs], ignore_index=True)
    u = lambda a, d: np.c_[np.cos(np.radians(d)) * np.cos(np.radians(a)), np.cos(np.radians(d)) * np.sin(np.radians(a)), np.sin(np.radians(d))]
    d, j = cKDTree(u(L.ra.values, L.dec.values)).query(u(gaia.ra.values, gaia.dec.values), distance_upper_bound=2 * np.sin(np.radians(0.5 / 3600) / 2))
    ok = np.isfinite(d); j = np.clip(j, 0, len(L) - 1); fg, fz = L.flux_g.values[j], L.flux_z.values[j]
    with np.errstate(divide='ignore', invalid='ignore'):
        gz = np.where(ok & (fg > 0) & (fz > 0), -2.5 * np.log10(fg / fz), np.nan)
    m = pd.Series(gz, index=gaia.source_id.values)
    m = m[~m.index.duplicated()]
    return lambda sid: m.reindex(np.asarray(sid)).to_numpy(float)

if __name__ == '__main__':
    from ldac import read_ldac
    for cat in sys.argv[1:]:
        exp = os.path.basename(cat).split('.')[0]; out = OUT / f'{exp}.fits'
        if out.exists(): continue
        t0 = time.time(); D = read_ldac(cat)
        ra0, dec0 = np.median(D.ALPHAWIN_J2000), np.median(D.DELTAWIN_J2000)
        gaia = gaia_near(ra0, dec0); tmp = OUT / f'{exp}.tmp.fits'
        calib_frame_v4.calibrate(cat, str(tmp), gaia, ls_gz(gaia, ra0, dec0))
        os.replace(OUT / f'{exp}.tmp.qa.csv', OUT / f'{exp}.qa.csv'); os.replace(tmp, out)
        print(f'  {exp} {time.time() - t0:.0f}s', flush=True)
