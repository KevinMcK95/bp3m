#!/usr/bin/env python3
"""PS1 DR2 adapter (DESIGN.md section 4): the field's PS1 tiles (Rubin/LSST/ground_surveys/external/ps1_dr2, fetch_ps1_dr2.py) ->
fields/ps1/<F>/{det, img, obj, gaia}.parquet + meta.json in the standard (Rubin full_xy) schema.

  visit = frameID (exposure), detector = ccdID (OTA), band = g r i z y (filterID 1-5), sourceId = detectID (kept once: closed tiles)
  x, y = xPos, yPos [px] (+- xPosErr, yPosErr) = THE data; PS1 ra / dec (+- raErr, decErr; arcsec -> deg) for matching / tests only
  cuts (as the GD-1 calibration): fetch psfQfPerfect > 0.85, psfFlux > 0, xPosErr > 0; here 0 < raErr, decErr < 0.5", finite xPos
  point = PS1 mean PSF - Kron < 0.05 mag in i, else r (object level); obj = PS1 objID, -1 when two detections share one image
  img: mjd = obsTime (mid-exposure, checked = expStart + expTime / 2), q / ha / zenith distance at Haleakala for the image's median
       position, bore = FrameMeta raBore / decBore, sky_rot from the PS1 WCS (common.wcs_rotation: init only), Earth XYZ
  obj: PS1 MeanObject PSF mags grizy -> colour (common.colour_table, primary g - i)
  gaia: the Rubin extraction's table for the field (identical Gaia model for every survey); matched per image at its epoch (5D)
Every tile of the field must be on disk (no fallback: a missing tile is a hard error).  Usage: adapt_ps1.py <field> ..."""
import sys, json, time, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gxy import common as CM
from gxy.specs import SPECS
SP = SPECS['ps1']; EXT = CM.GS / 'external' / 'ps1_dr2'; FILT = {1: 'g', 2: 'r', 3: 'i', 4: 'z', 5: 'y'}
DC = ['objID', 'detectID', 'imageID', 'filterID', 'obsTime', 'xPos', 'yPos', 'xPosErr', 'yPosErr', 'ra', 'dec', 'raErr', 'decErr',
      'posAngle', 'pltScale', 'psfFlux', 'psfFluxErr', 'psfQfPerfect', 'psfChiSq', 'extNSigma', 'infoFlag', 'infoFlag2', 'infoFlag3']


def tiles(f):
    TF = pd.read_csv(CM.GS / 'tiles_fields.csv'); t = TF[(TF.field == f) & (TF.survey == 'ps1')]
    if len(t) != 1: raise SystemExit(f'{f}: not a PS1 field in tiles_fields.csv')
    T = float(t['T'].iloc[0]); ra, de, r = CM.field_query(f)
    out = [EXT / f'tile_{a0:08.3f}_{d0:+07.3f}_T{T:g}.parquet' for a0, d0 in CM.tiles_for(ra, de, r, T)]
    miss = [p.name for p in out if not p.exists()]
    if miss: raise SystemExit(f'{f}: {len(miss)} of {len(out)} PS1 tiles missing (e.g. {miss[:3]}) -- fetch incomplete')
    # 11-10: a tile the fetcher completed with ZERO detections (south of the PS1 3pi limit, Dec < -30) is written schema-less; it holds
    # no data, so it is dropped here (counted).  A zero-row tile north of Dec -29.5 would be suspicious -> hard error.
    import pyarrow.parquet as _pq
    empty = [p for p in out if _pq.ParquetFile(p).metadata.num_rows == 0]
    bad = [p.name for p in empty if float(p.name.split('_')[2]) > -29.5]
    if bad: raise SystemExit(f'{f}: zero-row PS1 tiles inside the 3pi footprint: {bad[:3]}')
    if empty: print(f'{f}: {len(empty)} of {len(out)} PS1 tiles are empty (Dec < -29.5, outside 3pi): skipped', flush=True)
    return [p for p in out if p not in empty]


def run(f):
    t0 = time.time(); od = SP['root'] / f; od.mkdir(parents=True, exist_ok=True)
    G = CM.field_gaia(f); fs = tiles(f)
    D = pd.concat([CM.ids_int64(pd.read_parquet(p, columns=DC), ('objID', 'detectID', 'imageID')) for p in fs], ignore_index=True); n_in = len(D)
    D = D.drop_duplicates('detectID').reset_index(drop=True); n_dedup = len(D)
    I = pd.concat([CM.ids_int64(pd.read_parquet(str(p).replace('tile_', 'img_')), ('imageID', 'frameID')) for p in fs], ignore_index=True).drop_duplicates('imageID').set_index('imageID')
    O = pd.concat([CM.ids_int64(pd.read_parquet(str(p).replace('tile_', 'obj_')), ('objID',)) for p in fs], ignore_index=True).drop_duplicates('objID').set_index('objID')
    ok = (D.raErr > 0) & (D.decErr > 0) & (D.raErr < 0.5) & (D.decErr < 0.5) & (D.psfFlux > 0) & np.isfinite(D.xPos) & np.isfinite(D.yPos) & (D.xPosErr > 0) & (D.yPosErr > 0)
    D = D[ok.values].reset_index(drop=True)
    miss = set(D.imageID) - set(I.index)
    if miss: raise SystemExit(f'{f}: {len(miss)} imageIDs without ImageMeta')
    D = D.join(I[['frameID', 'ccdID', 'expStart', 'expTime', 'airmass', 'raBore', 'decBore', 'nAxis1', 'nAxis2', 'psfFWHM']], on='imageID')
    mid = D.expStart + D.expTime / 2 / 86400; dt = np.abs(D.obsTime - mid) * 86400
    if np.nanmax(dt) > 1.0: raise SystemExit(f'{f}: obsTime differs from mid-exposure by up to {np.nanmax(dt):.1f} s')
    S = pd.DataFrame(dict(visit=D.frameID.astype(np.int64), detector=D.ccdID.astype(np.int64), band=D.filterID.map(FILT), sourceId=D.detectID.astype(np.int64),
                          x=D.xPos, y=D.yPos, xErr=D.xPosErr, yErr=D.yPosErr, mag=-2.5 * np.log10(D.psfFlux / 3631.0), magerr=1.0857 * D.psfFluxErr / D.psfFlux,
                          ra=D.ra, dec=D.dec, raErr=D.raErr / 3600, decErr=D.decErr / 3600, ra_dec_Cov=0.0, objID=D.objID.astype(np.int64),
                          psfChiSq=D.psfChiSq, extNSigma=D.extNSigma, infoFlag=D.infoFlag, infoFlag2=D.infoFlag2, infoFlag3=D.infoFlag3, mjd_row=D.obsTime))
    if S.band.isna().any(): raise SystemExit(f'{f}: unknown filterID')
    # 11-06: tiles overhang the field's Gaia box (SDSS 0.5-deg tiles: 13 of 42 Aquarius II exposures had no Gaia at all) -> keep the box
    inb = CM.in_box(S.ra.values, S.dec.values, CM.gaia_box(f)); n_outside = int((~inb).sum()); S = S[inb].reset_index(drop=True)
    okm = lambda x: x.where((x > 0) & (x < 30))
    pk = (okm(O.iMeanPSFMag) - okm(O.iMeanKronMag)).fillna(okm(O.rMeanPSFMag) - okm(O.rMeanKronMag))
    S['point'] = S.objID.map(pk < 0.05).fillna(False).astype(bool).values
    S['obj'] = CM.blend_guard(S.objID.values, S.visit.values, S.detector.values)
    # images
    rot, rot_rms = CM.wcs_rotation(S, None)
    g = S.groupby(['visit', 'detector'])
    Im = g.agg(band=('band', 'first'), mjd=('mjd_row', 'median'), det_ra=('ra', 'median'), det_dec=('dec', 'median'), n_src=('x', 'size')).reset_index()
    fr = D.drop_duplicates('frameID').set_index('frameID')
    Im['bore_ra'] = Im.visit.map(fr.raBore); Im['bore_dec'] = Im.visit.map(fr.decBore); Im['airmass'] = Im.visit.map(fr.airmass); Im['exptime'] = Im.visit.map(fr.expTime)
    cc = D.drop_duplicates(['frameID', 'ccdID']).set_index(['frameID', 'ccdID'])
    key = list(zip(Im.visit, Im.detector))
    Im['xSize'] = cc.nAxis1.reindex(key).values.astype(int); Im['ySize'] = cc.nAxis2.reindex(key).values.astype(int); Im['seeing'] = cc.psfFWHM.reindex(key).values
    q, ha, zd = CM.alt_geometry(Im.det_ra.values, Im.det_dec.values, Im.mjd.values, *SP['site'])
    Im['q'] = q; Im['ha_h'] = ha; Im['zd'] = zd; Im['tanz'] = np.tan(np.radians(zd)); Im['sky_rot'] = Im.visit.map(rot).values; Im['era'] = 0
    if Im.sky_rot.isna().any():                                             # exposures whose every chip has < 10 detections in the field
        bad = set(Im.visit[Im.sky_rot.isna()]); n_bad = int(S.visit.isin(bad).sum())
        CM.log(f'  {f}: {len(bad)} exposures without a WCS rotation (every image < 10 detections) -> dropped ({n_bad} rows)')
        S = S[~S.visit.isin(bad)].reset_index(drop=True); Im = Im[~Im.visit.isin(bad)].reset_index(drop=True)
    xyz = CM.earth_xyz(Im.mjd.values); Im['earth_x'], Im['earth_y'], Im['earth_z'] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    # Gaia, per image at its epoch
    ik = pd.factorize(pd.Series(list(zip(S.visit, S.detector))))[0]; ikey = pd.Series(list(zip(S.visit, S.detector))).drop_duplicates()
    pos = {k: i for i, k in enumerate(zip(Im.visit, Im.detector))}
    order = np.array([pos[k] for k in ikey.values])
    S['gaia_row'] = CM.match_gaia(G, S.ra.values, S.dec.values, ik, Im.mjd.values[order], xyz[order])
    S['sol'] = np.where(S.gaia_row >= 0, G.sol.values[np.clip(S.gaia_row, 0, None)], 0)
    # objects: PS1 mean PSF mags -> colour
    M = pd.DataFrame({b: okm(O[f'{b}MeanPSFMag']) for b in 'grizy'}); E = pd.DataFrame({b: O[f'{b}MeanPSFMagErr'].where(M[b].notna()) for b in 'grizy'})
    oid = S[S.obj >= 0].drop_duplicates('obj').set_index('obj').objID
    Oc = CM.colour_table(M.reindex(oid.values).set_axis(oid.index), E.reindex(oid.values).set_axis(oid.index))
    Oc['n_det'] = S[S.obj >= 0].groupby('obj').size(); Oc['n_vis'] = S[S.obj >= 0].groupby('obj').visit.nunique(); Oc = Oc.reset_index().rename(columns={'index': 'obj'})
    S.drop(columns=['objID']).to_parquet(od / 'det.parquet', index=False); Im.to_parquet(od / 'img.parquet', index=False)
    Oc.to_parquet(od / 'obj.parquet', index=False); G.to_parquet(od / 'gaia.parquet', index=False)
    m = S.gaia_row >= 0
    meta = dict(survey='ps1', field=f, created=time.strftime('%F %T'), n_tiles=len(fs), n_rows_in=int(n_in), n_after_detectID_dedup=int(n_dedup), n_outside_gaia_box=n_outside, n_clean=int(len(S)),
                n_point=int(S.point.sum()), n_images=int(len(Im)), n_visits=int(Im.visit.nunique()), n_gaia_matched=int(m.sum()), n_gaia5_matched=int((S.sol == 5).sum()),
                n_gaia_cal_matched=int(G.cal.values[S.gaia_row[m]].sum()), n_obj=int(len(Oc)), n_obj_colour=int(np.isfinite(Oc.c).sum()),
                primary_colour=Oc.attrs.get('primary_colour'), sky_rot_two_way_rms_deg=rot_rms, years=[float(S.mjd_row.min()), float(S.mjd_row.max())],
                note='x, y are the data; PS1 ra / dec only for matching, linking, the sky_rot initialisation and the srv test arms')
    json.dump(meta, open(od / 'meta.json', 'w'), indent=1)
    CM.log(f'ps1 {f}: {len(S):,} clean ({meta["n_point"]:,} point) of {n_in:,} ({n_dedup:,} after detectID dedup); {len(Im)} images / {meta["n_visits"]} exposures; '
           f'Gaia matched {meta["n_gaia_matched"]:,} (cal {meta["n_gaia_cal_matched"]:,}); {len(Oc):,} objects ({meta["n_obj_colour"]:,} colour); '
           f'sky_rot two-way rms {rot_rms:.3f} deg ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    for f in sys.argv[1:]: run(f)
