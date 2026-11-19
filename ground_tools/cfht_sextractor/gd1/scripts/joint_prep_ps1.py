"""GD-1 joint solve, stage C input: PS1 DR2 single-epoch detections (11-02; design gd1/JOINT_SOLVE_DESIGN.md §2 PS1 stage C).
Linearisation point = the calib_ps1_full calibrated positions (external/ps1_dr2_cal_full: per-image M3ri quadratic in the OTA's (u, v) +
per-exposure g-r and r-i slopes); the joint solve adds per IMAGE (OTA-exposure) a Delta quadratic (sep block, 2 x 6, as SDSS fields)
and per EXPOSURE (frameID) Delta colour slopes (full block, 4: x / y slopes on PS1 mean (g-r) - 0.6 and (r-i) - 0.2, clipped as
calib_ps1.prep), sign -1 (phi = correction added to the calibrated position).  Point sources only (calib_ps1 'point': the PS1 error
model is fitted and validated on point sources; the two-step used PS1 epochs only for them).
Measurement covariance v = cxx - var_pred (the image fit's prediction variance is the frame uncertainty the joint solve models).
Correlations (calib_ps1_full/season_model.json, in units of sqrt(v_i v_j)): per object rho_obj, extra within a season (floor(epoch +
0.5)) rho_season(m), extra within a night (floor(MJD + 0.08), Haleakala) rho_night(m) -> nested per-star random effects (bp3m.ground.joint
re_grp / re_lam): levels (night, season, object), loadings lam_axis = sqrt(rho_l(m) v_axis); independent part D = (1 - sum rho) C.
Association = the SDSS rule (build_full_v2): nearest MegaCam master within r(dt) = 0.35" + 0.03"/yr |t - t_seed| (cap 1"), must be a
kept star; a star with two detections in one PS1 exposure -> that exposure's detections of the star dropped.
Output gd1/joint/<TAG>/dets_ps1.npz (dets keys + grp (n, 3) global group ids, lam (n, 3, 2)), ps1_images.parquet, ps1_frames.parquet,
prep_ps1.json.  Usage: joint_prep_ps1.py <TAG>"""
import sys, glob, json, time, numpy as np, pandas as pd
from pathlib import Path
from astropy.time import Time
from astropy.coordinates import get_body_barycentric
from scipy.spatial import cKDTree
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR
TAG = sys.argv[1]
D = G / 'joint' / TAG
CAL = G / 'external/ps1_dr2_cal_full'; RAW = G / 'external/ps1_dr2'
SEASON = json.load(open(G / 'calib_ps1_full/season_model.json'))
MAS = 3.6e6
log = lambda *a: print(time.strftime('%F %T'), *a, flush=True)
unit = lambda ra, dec: np.c_[np.cos(np.radians(dec)) * np.cos(np.radians(ra)), np.cos(np.radians(dec)) * np.sin(np.radians(ra)), np.sin(np.radians(dec))]
chord = lambda arcsec: 2 * np.sin(np.radians(arcsec / 3600) / 2)
CC = ['objID', 'detectID', 'imageID', 'frameID', 'filt', 'epoch', 'm', 'ra_cal', 'dec_cal', 'var_pred', 'cxx', 'cyy', 'cxy', 'point']


def tiles(d, lo_ra, hi_ra, lo_de, hi_de, pad):
    out = []
    for f in sorted(glob.glob(str(d / 'tile_*.parquet'))):
        ra, de = map(float, Path(f).stem.split('_')[1:3])
        if lo_ra - pad <= ra <= hi_ra + pad and lo_de - pad <= de <= hi_de + pad: out.append(Path(f))
    return out


def main():
    t0 = time.time()
    S = pd.read_parquet(D / 'stars.parquet', columns=['mid', 'ra_seed', 'dec_seed', 't_seed'])
    ck = D / 'ckpt/m.npz'
    if ck.exists():                                           # all masters (incl. dropped ambiguous ones), as the SDSS association
        z = np.load(ck); mra, mdec, mt = z['mra'], z['mdec'], z['mt']; kept = S.mid.to_numpy()
    else:                                                     # (smoke subsets: the kept stars only)
        mra, mdec, mt = S.ra_seed.to_numpy(), S.dec_seed.to_numpy(), S.t_seed.to_numpy(); kept = np.arange(len(S))
        S = S.assign(mid=np.arange(len(S)))
    tree = cKDTree(unit(mra, mdec)); sidx = pd.Series(np.arange(len(S)), index=S.mid.to_numpy())
    lo_ra, hi_ra, lo_de, hi_de = S.ra_seed.min(), S.ra_seed.max(), S.dec_seed.min(), S.dec_seed.max()
    fs = tiles(CAL, lo_ra, hi_ra, lo_de, hi_de, 0.5)
    parts = []; n_all = 0
    for f in fs:
        c = pd.read_parquet(f, columns=CC); n_all += len(c)
        c = c[c.point.astype(bool) & np.isfinite(c.cxx) & (c.cxx > c.var_pred) & (c.cyy > c.var_pred)]
        if not len(c): continue
        ds, js = tree.query(unit(c.ra_cal.to_numpy(), c.dec_cal.to_numpy()), distance_upper_bound=chord(1.0))
        ok = np.isfinite(ds); js = np.clip(js, 0, len(mra) - 1)
        ok &= ds <= chord(np.minimum(0.35 + 0.03 * np.abs(c.epoch.to_numpy() - mt[js]), 1.0))
        ok &= np.isin(js, kept)
        if ok.any(): parts.append(c[ok].assign(s=sidx.reindex(js[ok]).to_numpy().astype(np.int64)))
    C = pd.concat(parts, ignore_index=True).drop_duplicates('detectID')
    log(f'{TAG}: {len(fs)} calibrated PS1 tiles, {n_all} detections, {len(C)} point-source detections matched to stars')
    # raw OTA pixel positions (u, v) and the object's PS1 mean colours
    want = set(C.detectID.to_numpy()); objs = set(C.objID.to_numpy()); R, O = [], []
    for f in tiles(RAW, lo_ra, hi_ra, lo_de, hi_de, 1.0):
        r = pd.read_parquet(f, columns=['detectID', 'xPos', 'yPos', 'obsTime']); r = r[r.detectID.isin(want)]
        if len(r): R.append(r)
        o = pd.read_parquet(str(f).replace('tile_', 'obj_'), columns=['objID', 'gMeanPSFMag', 'rMeanPSFMag', 'iMeanPSFMag']); o = o[o.objID.isin(objs)]
        if len(o): O.append(o)
    R = pd.concat(R, ignore_index=True).drop_duplicates('detectID'); O = pd.concat(O, ignore_index=True).drop_duplicates('objID')
    C = C.merge(R, on='detectID', how='left').merge(O, on='objID', how='left')
    if C.xPos.isna().any(): raise RuntimeError(f'{int(C.xPos.isna().sum())} calibrated PS1 detections without a raw (xPos, yPos)')
    if C.gMeanPSFMag.isna().all(): raise RuntimeError('no PS1 object rows')
    dup = C.duplicated(['s', 'frameID'], keep=False); n_dup = int(dup.sum())
    C = C[~dup].sort_values(['s', 'epoch'], kind='stable').reset_index(drop=True)
    log(f'joined raw / object rows; {n_dup} same-exposure duplicates dropped -> {len(C)} detections on {C.s.nunique()} stars')
    s = C.s.to_numpy(); cosd = np.cos(np.radians(S.dec_seed.to_numpy()[s]))
    y = np.c_[(C.ra_cal.to_numpy() - S.ra_seed.to_numpy()[s]) * cosd * MAS, (C.dec_cal.to_numpy() - S.dec_seed.to_numpy()[s]) * MAS]
    vx, vy = C.cxx.to_numpy() - C.var_pred.to_numpy(), C.cyy.to_numpy() - C.var_pred.to_numpy()
    if not (vx * vy - C.cxy.to_numpy() ** 2 > 0).all(): raise RuntimeError('PS1 cxx - var_pred covariance not positive definite')
    m = C.m.to_numpy(); kn = SEASON['knots_m']
    rho = np.c_[np.interp(m, kn, SEASON['rho_night']), np.interp(m, kn, SEASON['rho_season']), np.full(len(C), SEASON['rho_obj'])]
    frac = 1.0 - rho.sum(1)
    if (frac <= 0.2).any(): raise RuntimeError('season model leaves < 20 % independent variance')
    cm = np.c_[frac * vx, frac * vy, frac * C.cxy.to_numpy()]
    lam = np.sqrt(rho[:, :, None] * np.c_[vx, vy][:, None, :])                          # (n, 3 levels, 2 axes)
    mjd = C.obsTime.to_numpy()
    if np.abs(2000.0 + (mjd - 51544.5) / 365.25 - C.epoch.to_numpy()).max() > 1e-6: raise RuntimeError('epoch / obsTime mismatch')
    night = np.floor(mjd + 0.08).astype(np.int64); season = np.floor(C.epoch.to_numpy() + 0.5).astype(np.int64)
    grp = np.c_[s * 100000 + (night - 50000), s * 100000 + 90000 + (season - 2000), s * 100000 + 99999].astype(np.int64)
    um, uinv = np.unique(np.round(mjd, 5), return_inverse=True)
    xyz = get_body_barycentric('earth', Time(um, format='mjd', scale='utc')).xyz.to_value('AU')[:, uinv]
    ra_r, de_r = np.radians(S.ra_seed.to_numpy()[s]), np.radians(S.dec_seed.to_numpy()[s]); X, Y, Z = xyz
    plx = np.c_[X * np.sin(ra_r) - Y * np.cos(ra_r), X * np.cos(ra_r) * np.sin(de_r) + Y * np.sin(ra_r) * np.sin(de_r) - Z * np.cos(de_r)]
    u = (C.xPos.to_numpy() - 2423.0) / 2423.0; v = (C.yPos.to_numpy() - 2434.0) / 2434.0
    ok_ = lambda x: x.where((x > 0) & (x < 30))
    c1 = ((ok_(C.gMeanPSFMag) - ok_(C.rMeanPSFMag)).clip(-0.5, 2.5).fillna(0.6) - 0.6).to_numpy()
    c2 = ((ok_(C.rMeanPSFMag) - ok_(C.iMeanPSFMag)).clip(-0.5, 2.5).fillna(0.2) - 0.2).to_numpy()
    Dd = np.zeros((len(C), 2, 8), np.float32); Dd[:, 0, 0] = -c1; Dd[:, 0, 1] = -c2; Dd[:, 1, 2] = -c1; Dd[:, 1, 3] = -c2
    ik, iinv = np.unique(C.imageID.to_numpy(), return_inverse=True); fk, finv = np.unique(C.frameID.to_numpy(), return_inverse=True)
    np.savez(D / 'dets_ps1.npz', star=s.astype(np.int32), e=finv.astype(np.int32), blk=iinv.astype(np.int32), y=y, cm=cm,
             fl2=np.zeros(len(C)), fv2=C.var_pred.to_numpy(), tau=C.epoch.to_numpy() - 2016.0, plx=plx, j=np.zeros((len(C), 2)),
             u=u.astype(np.float32), v=v.astype(np.float32), D=Dd, mag=m.astype(np.float32),
             snr=np.full(len(C), np.nan, np.float32), spread=np.zeros(len(C), np.float32), grp=grp, lam=lam,
             filt=C.filt.to_numpy().astype('U1'))
    pd.DataFrame(dict(blk=np.arange(len(ik)), imageID=ik, n_det=np.bincount(iinv))).to_parquet(D / 'ps1_images.parquet', index=False)
    pd.DataFrame(dict(e=np.arange(len(fk)), frameID=fk, n_det=np.bincount(finv))).to_parquet(D / 'ps1_frames.parquet', index=False)
    json.dump(dict(n_tiles=len(fs), n_cal_bbox=int(n_all), n_det=len(C), n_star=int(C.s.nunique()), n_dup=n_dup, n_images=len(ik), n_frames=len(fk),
                   filters=C.filt.value_counts().to_dict(), season_model=SEASON, independent_fraction_median=float(np.median(frac)),
                   created=time.strftime('%F %T')), open(D / 'prep_ps1.json', 'w'), indent=1)
    log(f'wrote dets_ps1.npz: {len(C)} detections, {len(ik)} images, {len(fk)} exposures; median independent fraction {np.median(frac):.3f} '
        f'({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()
