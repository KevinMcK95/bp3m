"""
Build the CFHT/UNIONS WCS catalog for bp3m.

For each .photcal.cat file found in cat_files/:
  1. Look up image pointing + MJD from cfis.r.sum
  2. Gnomonic-project RA/Dec onto tangent plane (xi, eta) in arcsec
  3. Fit cubic polynomial (xi,eta) = f(x,y) per CCD via weighted lstsq
  4. Record per-CCD: pointing, plate scale, rotation, polynomial coefficients

Primary output:
  cfht_unions_detectors.csv  — per-CCD metadata + polynomial coefficients
                               (21200 images × 40 CCDs ≈ 848k rows)

Optional per-source output (large — skip by default):
  cfht_unions_sources.csv    — per-source xi/eta/sigma (use --write_sources)
"""

import numpy as np
import pandas as pd
from pathlib import Path
from multiprocessing import Pool, cpu_count
from astropy.time import Time
import warnings
import argparse
import sys
import time

# ── Paths ─────────────────────────────────────────────────────────────────────

from gt_paths import data_root, work_root   # ground_tools/common/paths.py: raw inputs $GROUND_DATA_ROOT, products $GROUND_WORK_ROOT
SRC      = data_root('CFHT', 'UNIONS')   # raw inputs, read only
BASE     = work_root('CFHT', 'UNIONS')   # outputs
CAT_DIR  = SRC / 'cat_files'
SUM_FILE = SRC / 'cfis.r.sum'

OUT_DETECTORS = BASE / 'cfht_unions_detectors.csv'
OUT_SOURCES   = BASE / 'cfht_unions_sources.csv'

POLY_ORDER    = 3
MEGACAM_SCALE = 0.187   # arcsec/px nominal (for sigma_pos floor only)
WRITE_BATCH   = 500     # flush detectors to disk every N images

# ── Polynomial helpers ─────────────────────────────────────────────────────────

def n_terms(order):
    return (order + 1) * (order + 2) // 2

def poly_terms(x, y, order):
    cols = []
    for p in range(order + 1):
        for i in range(p + 1):
            cols.append(x**i * y**(p - i))
    return np.column_stack(cols)

def dpoly_terms_dx(x, y, order):
    cols = []
    for p in range(order + 1):
        for i in range(p + 1):
            j = p - i
            cols.append(np.zeros_like(x) if i == 0 else i * x**(i-1) * y**j)
    return np.column_stack(cols)

def dpoly_terms_dy(x, y, order):
    cols = []
    for p in range(order + 1):
        for i in range(p + 1):
            j = p - i
            cols.append(np.zeros_like(x) if j == 0 else x**i * j * y**(j-1))
    return np.column_stack(cols)

def fit_poly(x, y, xi, eta, weights, order):
    A  = poly_terms(x, y, order)
    sw = np.sqrt(weights)[:, None]
    Aw = A * sw
    cx = np.linalg.lstsq(Aw, xi  * sw[:, 0], rcond=None)[0]
    cy = np.linalg.lstsq(Aw, eta * sw[:, 0], rcond=None)[0]
    return cx, cy, xi - A @ cx, eta - A @ cy

def gnomonic_project(ra, dec, ra0, dec0):
    r2d = np.pi / 180
    ra_r = ra * r2d;  dec_r = dec * r2d
    ra0_r = ra0 * r2d;  dec0_r = dec0 * r2d
    denom = (np.sin(dec0_r)*np.sin(dec_r)
             + np.cos(dec0_r)*np.cos(dec_r)*np.cos(ra_r - ra0_r))
    xi  = (np.cos(dec_r)*np.sin(ra_r - ra0_r) / denom) / r2d * 3600
    eta = ((np.cos(dec0_r)*np.sin(dec_r)
            - np.sin(dec0_r)*np.cos(dec_r)*np.cos(ra_r - ra0_r)) / denom) / r2d * 3600
    return xi, eta

# ── Load .sum file ─────────────────────────────────────────────────────────────

def load_sum(sum_file):
    df = pd.read_csv(sum_file, sep=r'\s+', comment='#',
                     names=['expnum','ra','dec','exptime','datetime',
                            'iq','ellip','maglim','ml_eval','vis_eval',
                            'qso_flag1','qso_flag2','qso_flag3','qso_flag4','qso_flag5',
                            'pointing','use'],
                     header=0)
    df['expnum'] = df['expnum'].astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        df['mjd'] = Time(df['datetime'].tolist(), format='isot', scale='utc').mjd
    return df.set_index('expnum')

# ── Per-image worker (runs in subprocess) ─────────────────────────────────────

def _process_worker(args):
    """
    Process one image. Returns (detectors_df, sources_df or None).
    Designed to be called via multiprocessing.Pool — all args packed into
    a single tuple so imap works cleanly.
    """
    cat_path, sum_dict, write_sources = args
    cat_path = Path(cat_path)
    expnum = int(cat_path.name.split('p.')[0])

    try:
        cat = pd.read_csv(cat_path, comment='#', sep=r'\s+', header=None,
                          names=['ra','dec','x','y','ext','mag','magerr',
                                 'flux_radius','flags','photflags'])
        good = (cat['flags'] == 0) & ((cat['photflags'] & 2) == 0)
        cat  = cat[good].copy()
        if len(cat) < 10:
            return None

        if sum_dict is not None:
            ra0    = sum_dict['ra'];   dec0   = sum_dict['dec']
            mjd    = sum_dict['mjd'];  iq     = sum_dict['iq']
            maglim = sum_dict['maglim']
        else:
            ra0  = float(np.median(cat['ra'].values))
            dec0 = float(np.median(cat['dec'].values))
            mjd = iq = maglim = float('nan')

        cat['xi'], cat['eta'] = gnomonic_project(
            cat['ra'].values, cat['dec'].values, ra0, dec0)
        cat['sigma_pos'] = cat['flux_radius'] * cat['magerr'] / 1.28

        npar = n_terms(POLY_ORDER)
        detector_rows = []
        source_rows   = [] if write_sources else None

        for ext in sorted(cat['ext'].unique()):
            sub = cat[cat['ext'] == ext]
            if len(sub) < npar * 2:
                continue

            x0 = sub['x'].mean();  y0 = sub['y'].mean()
            xs = (sub['x'].max() - sub['x'].min()) / 2 or 1
            ys = (sub['y'].max() - sub['y'].min()) / 2 or 1
            xc = (sub['x'].values - x0) / xs
            yc = (sub['y'].values - y0) / ys

            sigma_as = sub['sigma_pos'].values * MEGACAM_SCALE
            w = 1.0 / np.clip(sigma_as, 0.002, np.inf)**2

            cx, cy, res_xi, res_eta = fit_poly(
                xc, yc, sub['xi'].values, sub['eta'].values, w, POLY_ORDER)

            # Plate scale and rotation from Jacobian at chip centre
            dxi_dx  = cx[2] / xs;  dxi_dy  = cx[1] / ys
            deta_dx = cy[2] / xs;  deta_dy = cy[1] / ys
            det_J   = dxi_dx * deta_dy - dxi_dy * deta_dx

            det_row = {
                'expnum':             expnum,
                'ext':                int(ext),
                'ra0':                ra0,
                'dec0':               dec0,
                'mjd':                mjd,
                'iq_arcsec':          iq,
                'maglim':             maglim,
                'plate_scale_mas_px': np.sqrt(abs(det_J)) * 1000,
                'rotation_deg':       np.degrees(np.arctan2(deta_dx, dxi_dx)),
                'x0': x0, 'y0': y0, 'xs': xs, 'ys': ys,
                'n_stars':            len(sub),
                'rms_xi_uas':         np.sqrt(np.mean(res_xi**2))  * 1e6,
                'rms_eta_uas':        np.sqrt(np.mean(res_eta**2)) * 1e6,
            }
            for k in range(npar):
                det_row[f'cx{k}'] = cx[k]
                det_row[f'cy{k}'] = cy[k]
            detector_rows.append(det_row)

            if write_sources:
                dP_dxc = dpoly_terms_dx(xc, yc, POLY_ORDER)
                dP_dyc = dpoly_terms_dy(xc, yc, POLY_ORDER)
                s_xc = sub['sigma_pos'].values / xs
                s_yc = sub['sigma_pos'].values / ys
                s_xi  = np.sqrt((dP_dxc @ cx * s_xc)**2 + (dP_dyc @ cx * s_yc)**2)
                s_eta = np.sqrt((dP_dxc @ cy * s_xc)**2 + (dP_dyc @ cy * s_yc)**2)
                for k, (_, row) in enumerate(sub.iterrows()):
                    source_rows.append({
                        'expnum': expnum, 'ext': int(ext),
                        'ra': row['ra'], 'dec': row['dec'],
                        'xi': row['xi'], 'eta': row['eta'],
                        'sigma_xi_mas':  s_xi[k]  * 1000,
                        'sigma_eta_mas': s_eta[k] * 1000,
                        'res_xi_uas':   res_xi[k]  * 1e6,
                        'res_eta_uas':  res_eta[k] * 1e6,
                        'mag': row['mag'], 'magerr': row['magerr'],
                        'flux_radius': row['flux_radius'],
                        'mjd': mjd, 'ra0': ra0, 'dec0': dec0,
                    })

        if not detector_rows:
            return None

        det_df = pd.DataFrame(detector_rows)
        src_df = pd.DataFrame(source_rows) if write_sources else None
        return det_df, src_df

    except Exception as e:
        return None

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Build CFHT/UNIONS WCS catalog')
    parser.add_argument('--n_workers', type=int, default=8,
                        help='Number of parallel workers (default: 8)')
    parser.add_argument('--write_sources', action='store_true',
                        help='Also write per-source table (large — ~50 GB)')
    parser.add_argument('--limit', type=int, default=None,
                        help='Process only the first N images (for testing)')
    args = parser.parse_args()

    print('Loading .sum file ...')
    sum_df = load_sum(SUM_FILE)
    print(f'  {len(sum_df)} images in sum file')

    cat_files = sorted(CAT_DIR.glob('*.photcal.cat'))
    if args.limit:
        cat_files = cat_files[:args.limit]
    n_total = len(cat_files)
    print(f'  {n_total} cat files to process')
    print(f'  Workers: {args.n_workers}  Write sources: {args.write_sources}')

    # Build worker args — convert sum rows to plain dicts (picklable)
    worker_args = []
    for cp in cat_files:
        expnum = int(cp.name.split('p.')[0])
        if expnum in sum_df.index:
            row = sum_df.loc[expnum]
            sd = {'ra': float(row['ra']), 'dec': float(row['dec']),
                  'mjd': float(row['mjd']), 'iq': float(row['iq']),
                  'maglim': float(row['maglim'])}
        else:
            sd = None
        worker_args.append((str(cp), sd, args.write_sources))

    # ── Run in parallel, flush to disk in batches ──────────────────────────────
    for f in [OUT_DETECTORS, OUT_SOURCES]:
        if f.exists():
            f.unlink()

    n_done = 0; n_ok = 0; n_failed = 0
    batch_det = []; batch_src = []
    det_first = True; src_first = True
    t0 = time.time()

    def flush():
        nonlocal batch_det, batch_src, det_first, src_first
        if batch_det:
            df = pd.concat(batch_det, ignore_index=True)
            df.to_csv(OUT_DETECTORS, mode='a', header=det_first, index=False)
            det_first = False
            batch_det = []
        if args.write_sources and batch_src:
            df = pd.concat(batch_src, ignore_index=True)
            df.to_csv(OUT_SOURCES, mode='a', header=src_first, index=False)
            src_first = False
            batch_src = []

    with Pool(processes=args.n_workers) as pool:
        for result in pool.imap_unordered(_process_worker, worker_args, chunksize=4):
            n_done += 1

            if result is None:
                n_failed += 1
            else:
                det_df, src_df = result
                n_ok += 1
                batch_det.append(det_df)
                if args.write_sources and src_df is not None:
                    batch_src.append(src_df)

            # Progress report every 100 images
            if n_done % 100 == 0 or n_done == n_total:
                elapsed = time.time() - t0
                rate = n_done / elapsed
                eta  = (n_total - n_done) / rate if rate > 0 else 0
                print(f'  {n_done}/{n_total}  ok={n_ok}  failed={n_failed}'
                      f'  {rate:.1f} img/s  ETA {eta/60:.1f} min',
                      flush=True)

            if len(batch_det) >= WRITE_BATCH or n_done == n_total:
                flush()

    elapsed = time.time() - t0
    print(f'\nDone in {elapsed/60:.1f} min')
    print(f'  {n_ok} images succeeded  {n_failed} failed')
    print(f'  Detectors → {OUT_DETECTORS}')
    if args.write_sources:
        print(f'  Sources   → {OUT_SOURCES}')

    # Quick summary of the detector table
    det = pd.read_csv(OUT_DETECTORS)
    print(f'\nDetector table: {len(det)} rows ({det["expnum"].nunique()} images × ~{len(det)/max(det["expnum"].nunique(),1):.0f} CCDs)')
    print(f'  Plate scale: {det["plate_scale_mas_px"].median():.2f} ± {det["plate_scale_mas_px"].std():.2f} mas/px')
    print(f'  RMS xi:      {det["rms_xi_uas"].median():.1f} µas median')

if __name__ == '__main__':
    main()
