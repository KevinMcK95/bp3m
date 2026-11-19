"""GD-1 joint solve, stage B input: SDSS DR17 single-epoch r-band detections (2026-10-30; design gd1/JOINT_SOLVE_DESIGN.md).
The calibrated SDSS positions (calib_sdss.py M3ri: per-field quadratic in (u, v) + per-run g-r and r-i slopes) are the linearisation
point; the joint solve adds per FIELD a Delta quadratic (sep block, 2 x 6) and per RUN Delta colour slopes (full block: x and y
slopes on SDSS (g-r) - 0.6 and (r-i) - 0.2, clipped as calib_sdss.prep), sign -1 (phi = correction added to the calibrated position).
Measurement covariance C_meas = (a sig_c)^2 + f^2 = cxx - var_pred (the field fit's prediction variance is the frame uncertainty the
joint solve now models); var_pred kept for the two-step reproduction (B0: C = cxx, frames fixed = build_full_v2).
Association = build_full_v2: nearest MegaCam master (all masters of the prep, incl. ambiguous ones) within r(dt) = 0.35" +
0.03"/yr |t - t_seed| (cap 1"), must be a kept star; a star with two detections in one run -> that run's detections dropped.
Output gd1/joint/<TAG>/dets_sdss.npz (same keys as dets.npz; 'e' = run block, 'blk' = field block), sdss_fields.parquet,
sdss_runs.parquet.  Usage: joint_prep_sdss.py <TAG>"""
import sys, glob, json, time, numpy as np, pandas as pd
from pathlib import Path
from astropy.time import Time
from astropy.coordinates import get_body_barycentric
from scipy.spatial import cKDTree
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR
TAG = sys.argv[1] if len(sys.argv) > 1 else 'pilot_m18'
D = G / 'joint' / TAG
MAS = 3.6e6
log = lambda *a: print(time.strftime('%F %T'), *a, flush=True)

def unit(ra, dec):
    a, d = np.radians(ra), np.radians(dec); return np.c_[np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]
chord = lambda arcsec: 2 * np.sin(np.radians(arcsec / 3600) / 2)

def main():
    t0 = time.time()
    S = pd.read_parquet(D / 'stars.parquet', columns=['mid', 'ra_seed', 'dec_seed', 't_seed'])
    z = np.load(D / 'ckpt/m.npz'); mra, mdec, mt = z['mra'], z['mdec'], z['mt']
    lo_ra, hi_ra, lo_de, hi_de = S.ra_seed.min(), S.ra_seed.max(), S.dec_seed.min(), S.dec_seed.max()
    fs = [f for f in glob.glob(str(G / 'external/sdss_dr17_astrom_cal/tile_*.parquet'))
          if lo_ra - 0.5 <= float(Path(f).stem.split('_')[1]) <= hi_ra and lo_de - 0.5 <= float(Path(f).stem.split('_')[2]) <= hi_de]
    cal = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True).drop_duplicates('objID')
    raw = pd.concat([pd.read_parquet(str(f).replace('sdss_dr17_astrom_cal', 'sdss_dr17_astrom'), columns=['objID', 'rowc_r', 'colc_r'])
                     for f in fs], ignore_index=True).drop_duplicates('objID')
    cal = cal[np.isfinite(cal.cxx) & (cal.cxx > 0)].merge(raw, on='objID', how='left', validate='one_to_one')
    if cal.colc_r.isna().any(): raise RuntimeError('calibrated SDSS rows without a raw (colc_r, rowc_r)')
    log(f'{TAG}: {len(fs)} SDSS tiles, {len(cal)} calibrated detections')
    ds, js = cKDTree(unit(mra, mdec)).query(unit(cal.ra_cal.values, cal.dec_cal.values), distance_upper_bound=chord(1.0))
    ok = np.isfinite(ds); js = np.clip(js, 0, len(mra) - 1)
    ok &= ds <= chord(np.minimum(0.35 + 0.03 * np.abs(cal.epoch.values - mt[js]), 1.0))
    sidx = pd.Series(np.arange(len(S)), index=S.mid.values)
    ok &= np.isin(js, S.mid.values)
    C = cal[ok].assign(s=sidx.reindex(js[ok]).values.astype(np.int64))
    dup = C.duplicated(['s', 'run'], keep=False); n_dup = int(dup.sum()); C = C[~dup].sort_values(['s', 'epoch'], kind='stable').reset_index(drop=True)
    log(f'matched to stars: {len(C)} detections on {C.s.nunique()} stars ({n_dup} same-run duplicates dropped)')
    s = C.s.values; cosd = np.cos(np.radians(S.dec_seed.values[s]))
    y = np.c_[(C.ra_cal.values - S.ra_seed.values[s]) * cosd * MAS, (C.dec_cal.values - S.dec_seed.values[s]) * MAS]
    vp = C.var_pred.values; cm = np.c_[C.cxx.values - vp, C.cyy.values - vp, C.cxy.values]
    if (cm[:, 0] <= 0).any(): raise RuntimeError('SDSS cxx - var_pred not positive')
    mjd = (C.epoch.values - 2000.0) * 365.25 + 51544.5
    um, uinv = np.unique(np.round(mjd, 4), return_inverse=True)            # one Earth position per scan time (rounded 8.6 s)
    xyz = get_body_barycentric('earth', Time(um, format='mjd', scale='utc')).xyz.to_value('AU')[:, uinv]
    ra_r, de_r = np.radians(S.ra_seed.values[s]), np.radians(S.dec_seed.values[s]); X, Y, Z = xyz
    plx = np.c_[X * np.sin(ra_r) - Y * np.cos(ra_r), X * np.cos(ra_r) * np.sin(de_r) + Y * np.sin(ra_r) * np.sin(de_r) - Z * np.cos(de_r)]
    u = (C.colc_r.values - 1024.0) / 1024.0; v = (C.rowc_r.values - 744.5) / 744.5
    gr = (C.psfMag_g - C.psfMag_r).where((C.psfMag_g > 0) & (C.psfMag_g < 30)); c1 = (gr.clip(-0.5, 2.5).fillna(0.6) - 0.6).values
    ri = (C.psfMag_r - C.psfMag_i).where((C.psfMag_i > 0) & (C.psfMag_i < 30)); c2 = (ri.clip(-0.5, 2.5).fillna(0.2) - 0.2).values
    Dd = np.zeros((len(C), 2, 8), np.float32); Dd[:, 0, 0] = -c1; Dd[:, 0, 1] = -c2; Dd[:, 1, 2] = -c1; Dd[:, 1, 3] = -c2
    fk, finv = np.unique(C.fieldID.values, return_inverse=True); rk, rinv = np.unique(C.run.values, return_inverse=True)
    np.savez(D / 'dets_sdss.npz', star=s.astype(np.int32), e=rinv.astype(np.int32), blk=finv.astype(np.int32), y=y, cm=cm,
             fl2=np.zeros(len(C)), fv2=vp, tau=C.epoch.values - 2016.0, plx=plx, j=np.zeros((len(C), 2)), u=u.astype(np.float32),
             v=v.astype(np.float32), D=Dd, mag=C.psfMag_r.values.astype(np.float32),
             snr=(1.0857 / C.psfMagErr_r.clip(1e-4)).values.astype(np.float32), spread=np.where(C.type.values == 6, 0.0, 1.0).astype(np.float32))
    pd.DataFrame(dict(blk=np.arange(len(fk)), fieldID=fk, n_det=np.bincount(finv))).to_parquet(D / 'sdss_fields.parquet', index=False)
    pd.DataFrame(dict(e=np.arange(len(rk)), run=rk, n_det=np.bincount(rinv))).to_parquet(D / 'sdss_runs.parquet', index=False)
    json.dump(dict(n_tiles=len(fs), n_cal=len(cal), n_det=len(C), n_star=int(C.s.nunique()), n_dup=n_dup, n_fields=len(fk), n_runs=len(rk),
                   created=time.strftime('%F %T')), open(D / 'prep_sdss.json', 'w'), indent=1)
    log(f'wrote dets_sdss.npz: {len(C)} detections, {len(fk)} fields, {len(rk)} runs ({time.time() - t0:.0f} s)')

if __name__ == '__main__':
    main()
