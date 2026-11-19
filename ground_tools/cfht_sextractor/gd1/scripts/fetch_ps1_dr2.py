"""PS1 DR2 single-epoch detections + mean photometry per 0.5-deg LS tile via MAST CasJobs batch jobs (10-28; user: PS1 DR2
was tied to Gaia DR1 (no PMs) -> we re-derive each image's astrometry against Gaia DR3 ourselves, from the chip pixels).
Objects come from the HTM-indexed dbo.fGetObjFromRectEq (closed rectangle: edge objects may sit in two tiles; readers keep
each detectID once).  Per tile, three MyDB tables (batch queue, the quick queue times out on these joins), each downloaded, row-count checked
against count(*) in MyDB, written to external/ps1_dr2/, then dropped:
  det_<tile>   Detection rows of ObjectThin objects in the tile rectangle, nDetections >= 3, psfFlux > 0,
               xPosErr > 0, psfQfPerfect > 0.85: epoch, filter, chip pixels (xPos, yPos +- err), PS1 sky position (reference
               only), plate scale / position angle, airmass, exptime, zp, PSF flux/shape/chi2, flags, imageID
  obj_<tile>   ObjectThin + MeanObject for the same objects: mean position, PS1 mean PSF/Kron mags grizy, flags
  img_<tile>   ImageMeta (+ FrameMeta: boresight, airmass, exposure start) of every imageID in det_<tile>
A failed tile is a hard error for that tile (no partial file); the driver retries failed tiles once, then exits non-zero.
Credentials only through ps1_casjobs (never printed).  Usage: fetch_ps1_dr2.py <tiles.txt: ra0 dec0 per line> [workers]"""
import sys, os, time, numpy as np, pandas as pd
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(Path(__file__).parent))
from ps1_casjobs import session, _Scrubbed
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; OUT = G / 'external/ps1_dr2'; OUT.mkdir(parents=True, exist_ok=True)
DCOLS = ('objID detectID imageID filterID obsTime xPos yPos xPosErr yPosErr ra dec raErr decErr pltScale posAngle airMass expTime zp '
         'psfFlux psfFluxErr psfQfPerfect psfChiSq psfMajorFWHM psfMinorFWHM psfTheta extNSigma sky infoFlag infoFlag2 infoFlag3').split()
OCOLS = ('o.objID o.raMean o.decMean o.raMeanErr o.decMeanErr o.epochMean o.nDetections o.qualityFlag o.objInfoFlag ' +
         ' '.join(f'm.{b}MeanPSFMag m.{b}MeanPSFMagErr m.{b}MeanKronMag m.{b}MeanPSFMagNpt m.{b}Flags' for b in 'grizy')).split()
ICOLS = ('i.imageID i.frameID i.ccdID i.filterID i.astroScat i.nAstroRef i.recalAstroScatX i.recalAstroScatY i.recalNAstroStars '
         'i.psfFWHM i.photoZero i.nAxis1 i.nAxis2 f.expStart f.expTime f.airmass f.raBore f.decBore').split()

def src(ra0, dec0):
    # HTM-indexed rectangle (a plain raMean/decMean range scans the whole ObjectThin table: 10-28 test job ran > 1 h);
    # the function's rectangle is closed, so objects exactly on a tile edge can appear in two tiles -> the reader keeps
    # each detectID once (no detection may enter twice)
    return f'dbo.fGetObjFromRectEq({ra0}, {dec0}, {ra0 + 0.5}, {dec0 + 0.5}) r join ObjectThin o on o.objID = r.objID'

def where(ra0, dec0):
    return 'o.nDetections >= 3'

def job(jobs, p, q, table, task):
    try:
        jobs.drop_table_if_exists(table)
        jid = jobs.submit(q, task_name=task, estimate=60); st = jobs.monitor(jid)
        if st[0] != 5: raise RuntimeError(f'{table}: CasJobs status {st}')
        n = int(jobs.quick(f'select count(*) as n from mydb.{table}', context='MYDB', astropy=True)['n'][0])
        t = jobs.fast_table(table).to_pandas() if n else pd.DataFrame()
        if len(t) != n: raise RuntimeError(f'{table}: downloaded {len(t)} rows, MyDB has {n}')
        jobs.drop_table(table); return t
    except _Scrubbed: raise
    except Exception as e: raise _Scrubbed(f'{type(e).__name__}: {str(e).replace(p, "***")}') from None

def tile(ra0, dec0):
    tag = f'{ra0:07.2f}_{dec0:+06.2f}'; fo = OUT / f'tile_{tag}.parquet'
    if fo.exists(): return tag, 'skip', 0
    t0 = time.time(); jobs, p = session(); s = tag.replace('.', 'p').replace('+', 'P').replace('-', 'M')
    D = job(jobs, p, f"select {', '.join('d.' + c for c in DCOLS)} into mydb.det_{s} from {src(ra0, dec0)} join Detection d on d.objID = o.objID "
                     f"where {where(ra0, dec0)} and d.psfFlux > 0 and d.xPosErr > 0 and d.psfQfPerfect > 0.85", f'det_{s}', f'gd1_det_{s}')
    O = job(jobs, p, f"select {', '.join(OCOLS)} into mydb.obj_{s} from {src(ra0, dec0)} join MeanObject m on m.objID = o.objID where {where(ra0, dec0)}",
            f'obj_{s}', f'gd1_obj_{s}')
    ids = sorted(set(D.imageID.astype('int64'))) if len(D) else []
    I = pd.DataFrame()
    for k in range(0, len(ids), 2000):                                    # imageID list in chunks (query length)
        chunk = ','.join(map(str, ids[k:k + 2000]))
        I = pd.concat([I, job(jobs, p, f"select {', '.join(ICOLS)} into mydb.img_{s} from ImageMeta i join FrameMeta f on f.frameID = i.frameID "
                                       f"where i.imageID in ({chunk})", f'img_{s}', f'gd1_img_{s}')], ignore_index=True)
    if len(ids) and set(I.imageID.astype('int64')) != set(ids): raise RuntimeError(f'{tag}: ImageMeta missing for {len(set(ids) - set(I.imageID))} images')
    tmp = OUT / f'tile_{tag}.tmp'
    D.to_parquet(f'{tmp}.det'); O.to_parquet(f'{tmp}.obj'); I.to_parquet(f'{tmp}.img')
    os.replace(f'{tmp}.obj', OUT / f'obj_{tag}.parquet'); os.replace(f'{tmp}.img', OUT / f'img_{tag}.parquet'); os.replace(f'{tmp}.det', fo)
    return tag, f'{len(D)} det, {len(O)} obj, {len(I)} images', time.time() - t0

if __name__ == '__main__':
    T = [tuple(map(float, l.split()[:2])) for l in open(sys.argv[1]) if l.strip()]; W = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    def safe(rd):
        try: return tile(*rd), None
        except Exception as e: return None, f'{rd}: {e}'
    for attempt in (1, 2):
        bad = []
        with ThreadPoolExecutor(W) as ex:
            for i, (res, err) in enumerate(ex.map(safe, T)):
                if err: bad.append(T[i]); print(f'[{time.strftime("%m-%d %H:%M:%S")}] [{i + 1}/{len(T)}] FAILED {err}', flush=True)
                else: print(f'[{time.strftime("%m-%d %H:%M:%S")}] [{i + 1}/{len(T)}] {res[0]} {res[1]} ({res[2]:.0f}s)', flush=True)
        if not bad: print('PS1 FETCH DONE', flush=True); sys.exit(0)
        print(f'attempt {attempt}: {len(bad)} tiles failed', flush=True); T = bad
    sys.exit(f'PS1 FETCH INCOMPLETE: {len(T)} tiles failed twice')
