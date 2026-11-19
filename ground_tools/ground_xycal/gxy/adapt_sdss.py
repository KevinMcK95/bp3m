#!/usr/bin/env python3
"""SDSS DR17 adapter (DESIGN.md section 4): the field's SDSS astrometry tiles (Rubin/LSST/ground_surveys/external/sdss_dr17_astrom,
fetch_sdss_dr17_astrom.py: PhotoObj modes 1 + 2 = every drift-scan detection) -> fields/sdss/<F>/ in the standard schema.

Drift scan: a "visit" is a block of K consecutive fields of one run (all six camcols; field numbers are simultaneous across camcols),
visit = run * 10000 + field // K; detector = camcol; band = r (r-band canonical centroids only).
  x = colc_r, y = rowc_r + 1361 (field - K floor(field / K))   [px; field step 1361 rows = 35.8 s], xSize = 2048, ySize = 1361 K + 128
  time per row t = mjd_r(field) + rowc_r / ROWS_PER_S / 86400; the image epoch (Gaia propagation) = mean over its rows (<= 5 min)
  cuts: as the GD-1 calibration (calib_sdss.usable): offsetRa_r = offsetDec_r = 0, no BAD r-band flag, 0 < row / col errors < 1 px
  OVERLAP DUPLICATES (no-double-counting rule): consecutive fields of a run share 128 rows of the same pixels; detections of one
  (run, camcol) within 0.5" of each other are one source measured twice from the same photons -> keep the one nearest its field's
  row centre (744.5)
  point = type 6; obj = friends-of-friends 0.5" over all runs, -1 when two detections share one image (visit, camcol)
  colour: per object, error-weighted mean psfMag g, r, i over its detections -> common.colour_table (primary g - i)
  sky_rot from the SDSS WCS (common.wcs_rotation; init only); q / ha / zenith distance at APO for the image's median position / epoch
Gaia: the Rubin extraction's table for the field.  Usage: adapt_sdss.py <field> ...   (env GXY_SDSS_K, default 1; output fields/sdss_k<K>/)"""
import sys, os, json, time, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gxy import common as CM
from gxy.specs import SPECS
K = int(os.environ.get('GXY_SDSS_K', 1)); SP = SPECS[f'sdss_k{K}']; EXT = CM.GS / 'external' / 'sdss_dr17_astrom'
STEP = 1361; ROWS_PER_S = STEP / 35.824                                  # 11-06: median field-to-field mjd_r step in the DP2 tiles
BITS = dict(EDGE=2, PEAKCENTER=5, SATURATED=18, NOTCHECKED=19, BADSKY=22, BAD_COUNTS_ERROR=40, SATUR_CENTER=43,
            INTERP_CENTER=44, DEBLEND_NOPEAK=46, CENTER_OFF_AIMAGE=49, MAYBE_CR=56, NOTCHECKED_CENTER=58)   # = GD-1 calib_sdss.BITS
BAD = np.uint64(sum(1 << b for b in BITS.values()))


def tiles(f):
    ra, de, r = CM.field_query(f)
    out = [EXT / f'tile_{a0:07.2f}_{d0:+06.2f}.parquet' for a0, d0 in CM.tiles_for(ra, de, r, 0.5)]
    fl = EXT / 'failed_tiles.csv'
    if fl.exists():                                                         # stale only if every listed tile was written after it
        Fl = pd.read_csv(fl); t_fl = fl.stat().st_mtime
        bad = [p.name for p in (EXT / f'tile_{a0:07.2f}_{d0:+06.2f}.parquet' for a0, d0 in zip(Fl.ra0, Fl.dec0)) if not p.exists() or p.stat().st_mtime < t_fl]
        if bad: raise SystemExit(f'SDSS fetch: {len(bad)} tiles of failed_tiles.csv still missing (e.g. {bad[:3]})')
    have = [p for p in out if p.exists()]
    if not have: raise SystemExit(f'{f}: no SDSS tiles')
    # tiles with no SDSS coverage were never written by the fetcher only if the query failed -> every tile must exist
    miss = [p.name for p in out if not p.exists()]
    if miss: raise SystemExit(f'{f}: {len(miss)} of {len(out)} SDSS tiles missing (e.g. {miss[:3]})')
    return out


def run(f):
    t0 = time.time(); od = SP['root'] / f; od.mkdir(parents=True, exist_ok=True)
    G = CM.field_gaia(f); fs = tiles(f)
    # 11-06: tiles from the astroquery fetch store objID as uint64, the REST re-fetches as int64; concatenating the mix promotes to
    # float64 and merges distinct 19-digit ids (68,851 -> 708 'unique').  SDSS ids < 2**63 -> exact int64 cast per tile first.
    D = pd.concat([CM.ids_int64(pd.read_parquet(p), ('objID', 'fieldID')) for p in fs], ignore_index=True); n_in = len(D)
    D = D.drop_duplicates('objID').reset_index(drop=True)
    ok = ((D.offsetRa_r == 0) & (D.offsetDec_r == 0) & ((D.flags_r.values.astype(np.uint64) & BAD) == 0)
          & (D.rowcErr_r > 0) & (D.colcErr_r > 0) & (D.rowcErr_r < 1) & (D.colcErr_r < 1)).values
    D = D[ok].reset_index(drop=True); n_ok = len(D)
    # overlap duplicates within (run, camcol)
    # only pairs from DIFFERENT fields of one (run, camcol) can be the same pixels twice (two close detections within one field are
    # distinct deblended sources and both stay); of each such pair the detection farther from its field's row centre is dropped
    from scipy.spatial import cKDTree
    keep = np.ones(len(D), bool); dcen = np.abs(D.rowc_r.values - 744.5); fld = D.field.values
    for (rn, cc), ix in D.groupby(['run', 'camcol']).indices.items():
        if len(ix) < 2: continue
        P = cKDTree(CM.unit(D.ra.values[ix], D.dec.values[ix])).query_pairs(2 * np.sin(np.radians(0.5 / 3600) / 2), output_type='ndarray')
        if not len(P): continue
        a, b = ix[P[:, 0]], ix[P[:, 1]]; diff = fld[a] != fld[b]; a, b = a[diff], b[diff]
        keep[np.where(dcen[a] > dcen[b], a, b)] = False
    n_dup = int((~keep).sum()); D = D[keep].reset_index(drop=True)
    blk = D.field.values // K
    S = pd.DataFrame(dict(visit=(D.run.values.astype(np.int64) * 10000 + blk), detector=D.camcol.astype(np.int64), band='r', sourceId=D.objID.astype(np.int64),
                          x=D.colc_r, y=D.rowc_r + STEP * (D.field.values - K * blk), xErr=D.colcErr_r, yErr=D.rowcErr_r,
                          mag=D.psfMag_r, magerr=D.psfMagErr_r, point=(D.type == 6).values, ra=D.ra, dec=D.dec,
                          raErr=D.raErr / 3600, decErr=D.decErr / 3600, ra_dec_Cov=0.0, run=D.run, field=D.field, mode=D['mode'],
                          mjd_row=D.mjd_r + D.rowc_r / ROWS_PER_S / 86400, airmass=D.airmass_r, seeing=D.psfWidth_r, field_quality=D.quality,
                          **{f'psfMag_{b}': D[f'psfMag_{b}'] for b in 'gi'}, **{f'psfMagErr_{b}': D[f'psfMagErr_{b}'] for b in 'gi'}))
    S['psfMag_r'] = S.mag; S['psfMagErr_r'] = S.magerr
    # 11-06: tiles overhang the field's Gaia box (SDSS 0.5-deg tiles: 13 of 42 Aquarius II exposures had no Gaia at all) -> keep the box
    inb = CM.in_box(S.ra.values, S.dec.values, CM.gaia_box(f)); n_outside = int((~inb).sum()); S = S[inb].reset_index(drop=True)
    S['obj'] = CM.blend_guard(CM.fof(S.ra.values, S.dec.values, 0.5), S.visit.values, S.detector.values)
    rot, rot_rms = CM.wcs_rotation(S, None)
    Im = S.groupby(['visit', 'detector']).agg(band=('band', 'first'), mjd=('mjd_row', 'mean'), det_ra=('ra', 'median'), det_dec=('dec', 'median'),
                                              airmass=('airmass', 'mean'), seeing=('seeing', 'median'), n_src=('x', 'size')).reset_index()
    bo = S.groupby('visit').agg(bore_ra=('ra', 'median'), bore_dec=('dec', 'median'))
    Im['bore_ra'] = Im.visit.map(bo.bore_ra); Im['bore_dec'] = Im.visit.map(bo.bore_dec); Im['xSize'] = 2048; Im['ySize'] = STEP * K + 128
    q, ha, zd = CM.alt_geometry(Im.det_ra.values, Im.det_dec.values, Im.mjd.values, *SP['site'])
    Im['q'] = q; Im['ha_h'] = ha; Im['zd'] = zd; Im['tanz'] = np.tan(np.radians(zd)); Im['sky_rot'] = Im.visit.map(rot).values; Im['era'] = 0
    if Im.sky_rot.isna().any():                                             # a block with < 10 detections on every camcol
        bad = set(Im.visit[Im.sky_rot.isna()]); CM.log(f'  {f}: {len(bad)} blocks without a WCS rotation -> dropped ({int(S.visit.isin(bad).sum())} rows)')
        S = S[~S.visit.isin(bad)].reset_index(drop=True); Im = Im[~Im.visit.isin(bad)].reset_index(drop=True)
    xyz = CM.earth_xyz(Im.mjd.values); Im['earth_x'], Im['earth_y'], Im['earth_z'] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    ik = pd.factorize(pd.Series(list(zip(S.visit, S.detector))))[0]; ikey = pd.Series(list(zip(S.visit, S.detector))).drop_duplicates()
    pos = {k: i for i, k in enumerate(zip(Im.visit, Im.detector))}; order = np.array([pos[k] for k in ikey.values])
    S['gaia_row'] = CM.match_gaia(G, S.ra.values, S.dec.values, ik, Im.mjd.values[order], xyz[order])
    S['sol'] = np.where(S.gaia_row >= 0, G.sol.values[np.clip(S.gaia_row, 0, None)], 0)
    # colours: error-weighted mean psfMag per object and band
    Dk = S; M, E = {}, {}                                                    # per-detection g / r / i of the same run, carried in S
    for b in 'gri':
        m = Dk[f'psfMag_{b}'].where((Dk[f'psfMag_{b}'] > 0) & (Dk[f'psfMag_{b}'] < 30)); e = Dk[f'psfMagErr_{b}'].clip(lower=0.005)
        w = (1 / e ** 2).where(m.notna()); A = pd.DataFrame(dict(obj=S.obj, wm=w * m, w=w))[S.obj >= 0].groupby('obj').sum(min_count=1)
        M[b] = A.wm / A.w; E[b] = 1 / np.sqrt(A.w)
    Oc = CM.colour_table(pd.DataFrame(M), pd.DataFrame(E))
    Oc['n_det'] = S[S.obj >= 0].groupby('obj').size(); Oc['n_vis'] = S[S.obj >= 0].groupby('obj').run.nunique(); Oc = Oc.reset_index()
    S.to_parquet(od / 'det.parquet', index=False); Im.to_parquet(od / 'img.parquet', index=False); Oc.to_parquet(od / 'obj.parquet', index=False)
    G.to_parquet(od / 'gaia.parquet', index=False)
    m = S.gaia_row >= 0
    meta = dict(survey=f'sdss_k{K}', field=f, K_fields_per_visit=K, created=time.strftime('%F %T'), n_tiles=len(fs), n_rows_in=int(n_in), n_usable=int(n_ok),
                n_overlap_duplicates_dropped=n_dup, n_outside_gaia_box=n_outside, n_clean=int(len(S)), n_point=int(S.point.sum()), n_images=int(len(Im)), n_visits=int(Im.visit.nunique()),
                n_runs=int(S.run.nunique()), n_gaia_matched=int(m.sum()), n_gaia5_matched=int((S.sol == 5).sum()), n_gaia_cal_matched=int(G.cal.values[S.gaia_row[m]].sum()),
                n_obj=int(len(Oc)), n_obj_colour=int(np.isfinite(Oc.c).sum()), primary_colour=Oc.attrs.get('primary_colour'), sky_rot_two_way_rms_deg=rot_rms,
                years=[float(S.mjd_row.min()), float(S.mjd_row.max())],
                note='x, y are the data; SDSS ra / dec only for matching, linking, the sky_rot initialisation and the srv test arms')
    json.dump(meta, open(od / 'meta.json', 'w'), indent=1)
    CM.log(f'sdss_k{K} {f}: {len(S):,} clean ({meta["n_point"]:,} point) of {n_in:,}; {n_dup:,} overlap duplicates dropped; {len(Im)} images / {meta["n_visits"]} blocks / '
           f'{meta["n_runs"]} runs; Gaia matched {meta["n_gaia_matched"]:,} (cal {meta["n_gaia_cal_matched"]:,}); {len(Oc):,} objects; sky_rot rms {rot_rms:.3f} deg '
           f'({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    for f in sys.argv[1:]: run(f)
