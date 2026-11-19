"""Lindegren+21 Gaia DR3 parallax zero point for every GD-1 Gaia tile (11-02, GD-1 v4 5D calibration).  RUN IN THE BP3M ENV
(bp3m-test): the zero point is computed by bp3m.gaia_zp.compute_zp (official gaiadr3_zeropoint package, clipped strictly inside
the calibrated range + same-type median fill, BUILD_VERSION 2) -- the BP3M convention at every level (memory
feedback_parallax_zero_point), never re-implemented in a side env.
Inputs gaia_tiles/tile_*.parquet (astrometry) + gaia_tiles_zpin/tile_*.parquet (fetch_gaia_zpcols.py: nu_eff_used_in_astrometry,
pseudocolour, ecl_lat, astrometric_params_solved, phot_g_mean_mag of the SAME rectangle queries).  Every tile must exist in both with
identical source_id sets and identical solution types / G (hard error otherwise; no fallback).  One compute_zp call over all rows
(the median fill is global per solution type).  Output gaia_tiles_zp/tile_*.parquet: source_id, zp_l21 (mas; parallax_corrected =
parallax - zp_l21), zp_l21_extrap, has_parallax; gaia_tiles_zp/summary.json.  Usage: python gaia_zp_tiles.py"""
import sys, json, glob, datetime, numpy as np, pandas as pd
from pathlib import Path
import os; sys.path.insert(0, os.path.realpath(os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', '..', '..', '..')))   # this checkout (bp3m)
from bp3m import gaia_zp
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; IN, ZI, OUT = G / 'gaia_tiles', G / 'gaia_tiles_zpin', G / 'gaia_tiles_zp'
OUT.mkdir(exist_ok=True)
fs = sorted(glob.glob(str(IN / 'tile_*.parquet')))
parts = []
for f in fs:
    n = Path(f).name; z = ZI / n
    if not z.exists(): raise FileNotFoundError(f'zero-point inputs missing for {n} (fetch_gaia_zpcols.py)')
    a = pd.read_parquet(f, columns=['source_id', 'parallax', 'astrometric_params_solved', 'phot_g_mean_mag'])
    b = pd.read_parquet(z)
    if len(a) != len(b) or not np.array_equal(np.sort(a.source_id.values), np.sort(b.source_id.values)):
        raise RuntimeError(f'{n}: source_id sets differ ({len(a)} vs {len(b)})')
    m = a.merge(b, on='source_id', suffixes=('', '_z'), validate='one_to_one')
    if not (m.astrometric_params_solved.values == m.astrometric_params_solved_z.values).all(): raise RuntimeError(f'{n}: solution types differ')
    gg = m.phot_g_mean_mag.values; gz = m.phot_g_mean_mag_z.values
    if not np.array_equal(np.isnan(gg), np.isnan(gz)) or np.nanmax(np.abs(gg - gz), initial=0) > 1e-5: raise RuntimeError(f'{n}: G differs')
    parts.append(m.assign(tile=n))
D = pd.concat(parts, ignore_index=True)
print(f'{len(fs)} tiles, {len(D)} rows ({D.source_id.nunique()} unique)', flush=True)
D['gmag'] = D.phot_g_mean_mag
zp, ex = gaia_zp.compute_zp(D)
D['zp_l21'] = zp; D['zp_l21_extrap'] = ex
D['has_parallax'] = np.isfinite(D.parallax.values) & D.astrometric_params_solved.isin([31, 95]).values
bad = D.has_parallax & ~np.isfinite(D.zp_l21)
# BP3M convention (bp3m.gaia_zp.build_copy: parallax = parallax - zp only where zp is finite): a 5p / 6p source whose zero point is
# undefined -- compute_zp needs G and ecl_lat; these have no phot_g_mean_mag -- keeps its published parallax (zp_l21 = 0, flagged
# zp_l21_undefined).  Any other cause is a hard error.
why = ~np.isfinite(D.phot_g_mean_mag) | ~np.isfinite(D.ecl_lat)
if (bad & ~why).any(): raise RuntimeError(f'{int((bad & ~why).sum())} sources with a parallax, G and ecl_lat but no zero point')
D['zp_l21_undefined'] = bad.values; D.loc[bad, 'zp_l21'] = 0.0
print(f'{int(bad.sum())} 5p/6p sources without G (zero point undefined): published parallax kept (BP3M convention)', flush=True)
for n, ix in D.groupby('tile').indices.items():
    D.iloc[ix][['source_id', 'zp_l21', 'zp_l21_extrap', 'zp_l21_undefined', 'has_parallax']].to_parquet(OUT / n, index=False)
try:
    from importlib.metadata import version; pv = version('gaiadr3_zeropoint')
except Exception:
    pv = 'unknown'
h = D[D.has_parallax]
S = dict(zp=gaia_zp.TAG, build_version=gaia_zp.BUILD_VERSION, package=f'gaiadr3_zeropoint {pv}', n_tiles=len(fs), n_rows=int(len(D)),
         n_parallax=int(len(h)), n_extrapolated=int(h.zp_l21_extrap.sum()), n_undefined_no_G=int(h.zp_l21_undefined.sum()), n_median_filled=int(gaia_zp.compute_zp.n_median_filled),
         zp_median_5p=float(h[(h.astrometric_params_solved == 31) & ~h.zp_l21_undefined].zp_l21.median()), zp_median_6p=float(h[(h.astrometric_params_solved == 95) & ~h.zp_l21_undefined].zp_l21.median()),
         zp_q05_q95=[float(h.zp_l21.quantile(0.05)), float(h.zp_l21.quantile(0.95))], created=datetime.datetime.now().isoformat(timespec='seconds'))
json.dump(S, open(OUT / 'summary.json', 'w'), indent=1); print(json.dumps(S, indent=1), flush=True)
