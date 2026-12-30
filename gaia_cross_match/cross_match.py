import os
import re
import glob
import argparse
import warnings
import numpy as np
import pandas as pd
import sys
import time
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from astropy.coordinates import get_body_barycentric, solar_system_ephemeris
from scipy.spatial import KDTree
from concurrent.futures import ProcessPoolExecutor, as_completed
from .miracle_match import miracle_match, rd2x, rd2y
from .catalog_matcher import fit_affine_weighted, fit_4p_weighted, apply_affine, compute_mahalanobis, compute_logprob_cost, find_offset, find_scale_and_offset
from . import jwst_saturation as _jsat
from bp3m.instrument_config import get_instrument_config, SIGMA_ROT_DEG, SIGMA_SCALE, SIGMA_SKEW
from bp3m.astro_utils import (GAIA_SYS_DICT, get_tele_position,
                              get_parallax_factors, propagate_gaia_positions)

def load_gaia_data(target, data_dir, store_footprint=None, store_columns=None):
    from bp3m import gaia_release as _gr      # 12-02: the release's own folder (Gaia / Gaia_dr4), never DR3 on a DR4 run
    gaia_path = os.path.join(data_dir, target, _gr.subdir(), "*_gaia.csv")
    gaia_files = sorted(glob.glob(gaia_path))
    if not gaia_files:
        print(f"No Gaia CSV files found in {gaia_path}"); return None
    print(f"Reading {len(gaia_files)} Gaia CSV files...")
    from bp3m import gaia_store as _gs
    if _gs.enabled() and _gr.is_dr4() and __import__('bp3m.gaia_model', fromlist=['current']).current().is_d4k:
        # 12-16 store1 (BP3M_GAIA_STORE=1): the same table from the shared tiled store -- only the rows inside store_footprint
        # (None = all) and, if given, only store_columns; rows / order / index / dtypes as the one-pass read below
        df = _gs.xm_table(target, gaia_files, store_footprint, store_columns)
        if 'bp_rp' not in df.columns and 'phot_bp_mean_mag' in df.columns and 'phot_rp_mean_mag' in df.columns:
            df['bp_rp'] = df['phot_bp_mean_mag'] - df['phot_rp_mean_mag']
        return _dr4_tpb(df)
    # Normalise SOURCE_ID → source_id per-file BEFORE concat so that pandas
    # never fills the source_id column with NaN (which would promote int64→float64
    # and silently corrupt Gaia source IDs through floating-point rounding).
    df_list = []
    if os.environ.get('BP3M_RAMFIX') == '1' and _gr.is_dr4() and __import__('bp3m.gaia_model', fromlist=['current']).current().is_d4k \
            and __import__('bp3m.gaia_xmcache', fromlist=['enabled']).enabled():
        _df = _load_gaia_data_onepass(gaia_files)
        if _df is not None:
            return _df
        print("  (cross-match tables differ in columns / dtypes: the concatenating read below)")
    for f in gaia_files:
        # 12-03 (user): the one DR4 reader (bp3m.gaia_quality: sidecar + 2p_flagged rows + q0); DR3 = the same pd.read_csv
        _dt = {'source_id': np.int64, 'SOURCE_ID': np.int64}
        _d4k = _gr.is_dr4() and __import__('bp3m.gaia_model', fromlist=['current']).current().is_d4k
        from bp3m import gaia_xmcache as _xmc
        if _d4k and _xmc.enabled():
            # 12-16 ramfix2 (fix 4a): the d4k-corrected cone from its keyed cache (built once; exact pickle); the stamp check as below
            _build = lambda f=f: _xm_build(f, _dt)       # 12-16 ramfix6: chunked read + correction (_xm_build)
            dfi, _how = _xmc.load_or_build(f, _dt, _build)
            _gr.check_stamp(f, 'cross-match Gaia catalogue', df=dfi)
            print(f"  d4k cross-match table {os.path.basename(f)}: {len(dfi)} rows ({_how}; BP3M_RAMFIX xmcache)")
        else:
            dfi = __import__('bp3m.gaia_quality', fromlist=['read_gaia_csv']).read_gaia_csv(
                f, dtype=_dt, what='cross-match Gaia catalogue')
            _gr.check_stamp(f, 'cross-match Gaia catalogue', df=dfi)   # hard error on a release mismatch
            if _d4k:
                # 12-09: Gaia DR4 model d4k -- the cross-match corrects each cone itself (exactly bp3m.gaia_d4k.build_copy's values / covariance)
                dfi, _c = __import__('bp3m.gaia_d4k', fromlist=['correct']).correct(dfi, f)
        if 'SOURCE_ID' in dfi.columns and 'source_id' not in dfi.columns:
            dfi = dfi.rename(columns={'SOURCE_ID': 'source_id'})
        df_list.append(dfi)
    df = pd.concat(df_list, ignore_index=True)
    df = df.drop_duplicates(subset=["source_id"])
    if 'bp_rp' not in df.columns and 'phot_bp_mean_mag' in df.columns and 'phot_rp_mean_mag' in df.columns:
        df['bp_rp'] = df['phot_bp_mean_mag'] - df['phot_rp_mean_mag']
    mask = np.isfinite(df['ra']) & np.isfinite(df['dec']) & np.isfinite(df['gmag'])
    # 12-03 (user: keep 2p stars): on DR4 a row without a colour (most 2p rows) is never dropped; DR3 unchanged
    if 'bp_rp' in df.columns and not _gr.is_dr4(): mask &= np.isfinite(df['bp_rp'])
    df = df[mask]
    if _gr.is_dr4():
        df = _dr4_tpb(df)
    return df


def _xm_build(f, _dt):
    """12-16 ramfix6 (BP3M_RAMFIX xmcache build): read_gaia_csv + gaia_d4k.correct of one cone, the finished rows corrected in chunks
    of BP3M_XMCACHE_CHUNK (default 500000) with the d4k sidecar read once; a cone of one chunk is corrected whole (as before).
    Identical to correct(read_gaia_csv(f)) (row-wise steps; validated)."""
    from bp3m import gaia_release as _gr, gaia_quality as _GQ, gaia_d4k as _D
    _ch = int(os.environ.get('BP3M_XMCACHE_CHUNK', '500000'))
    pend, parts, side = None, [], None
    for c in _GQ.read_gaia_csv_chunks(f, _ch, dtype=_dt, what='cross-match Gaia catalogue'):
        _gr.check_stamp(f, 'cross-match Gaia catalogue', df=c)
        if pend is None and not parts:
            pend = c
            continue
        if side is None:
            side = _D.read_sidecar(f)
        if pend is not None:
            parts.append(_D.correct(pend, f, sidecar=side)[0]); pend = None
        parts.append(_D.correct(c, f, sidecar=side)[0])
        del c
    if pend is not None:
        return _D.correct(pend, f)
    del side
    # the row chunks go to gaia_xmcache as they are (joined column by column while the cache is written)
    cnt = _D.summarize(pd.concat([q[['d4k_status', 'd4k_n10_low_conf', 'd4k_flags']] for q in parts], ignore_index=True), _D.load().V)
    cnt.update(chunked_rows=_ch, sidecar=_D.sidecar_path(f).name, sidecar_sha256=_D._sha(_D.sidecar_path(f)))
    print(f"    read + d4k correct in {len(parts)} chunks of {_ch} rows")
    return parts, cnt


def _load_gaia_data_onepass(gaia_files):
    """12-16 ramfix6 (BP3M_RAMFIX, d4k xmcache): load_gaia_data's concat -> drop_duplicates('source_id') -> finite ra / dec / gmag
    -> _dr4_tpb in ONE pass: each cone (cache) is read, its kept rows taken (first occurrence over the cones in order, finite) and the
    cone released before the next is read; the kept rows carry their position in the concatenation as index, as before.
    Returns None (caller falls back to the concatenating read) when the cones differ in columns or dtypes."""
    from bp3m import gaia_release as _gr, gaia_xmcache as _xmc
    _dt = {'source_id': np.int64, 'SOURCE_ID': np.int64}
    pieces, pos, seen, off, ref = [], [], [], 0, None
    for f in gaia_files:
        dfi, _how = _xmc.load_or_build(f, _dt, lambda f=f: _xm_build(f, _dt))
        _gr.check_stamp(f, 'cross-match Gaia catalogue', df=dfi)
        print(f"  d4k cross-match table {os.path.basename(f)}: {len(dfi)} rows ({_how}; BP3M_RAMFIX xmcache, one pass)")
        if 'SOURCE_ID' in dfi.columns and 'source_id' not in dfi.columns:
            dfi = dfi.rename(columns={'SOURCE_ID': 'source_id'})
        sig = (list(dfi.columns), [str(t) for t in dfi.dtypes])
        if ref is None:
            ref = sig
        elif sig != ref:
            return None
        sid = dfi['source_id'].to_numpy(); n_i = len(dfi)
        dup = np.array(pd.Series(sid).duplicated(keep='first').to_numpy(), dtype=bool)     # own writable copy (pandas CoW)
        if seen:
            dup = dup | np.isin(sid, np.concatenate(seen))
        fin = (np.isfinite(dfi['ra']) & np.isfinite(dfi['dec']) & np.isfinite(dfi['gmag'])).to_numpy(bool)
        k = np.flatnonzero(~dup & fin)
        # kept rows taken one column at a time, each source column released at once (the cache frame is not consolidated)
        pc = {}
        for c in list(dfi.columns):
            pc[c] = dfi[c].take(k).reset_index(drop=True)
            del dfi[c]
        pieces.append(pc); pos.append(off + k)
        seen.append(sid); off += n_i
        del dfi, sid, pc
    del seen
    cols = ref[0]
    out = {}
    for c in cols:                                  # joined one column at a time; the pieces' columns released as they go
        out[c] = pd.concat([q.pop(c) for q in pieces], ignore_index=True) if len(pieces) > 1 else pieces[0].pop(c)
    del pieces
    df = pd.DataFrame(out, copy=False)
    del out
    df.index = pd.Index(np.concatenate(pos).astype(np.int64))
    if 'bp_rp' not in df.columns and 'phot_bp_mean_mag' in df.columns and 'phot_rp_mean_mag' in df.columns:
        df['bp_rp'] = df['phot_bp_mean_mag'] - df['phot_rp_mean_mag']
    return _dr4_tpb(df)


def _dr4_tpb(df):
    """12-02 (user: DR4 corrections everywhere): the DR4 interim parallax correction in the cross-match too, parallax =
    parallax_orig - tentative_parallax_bias, exactly as bp3m.gaia_zp.build_copy_tpb (the table the alignment uses).  A row with a
    parallax but no tentative_parallax_bias is a hard error (as there)."""
    if 'zp_tpb' in df.columns or 'd4k_status' in df.columns:     # already a tpb copy / d4k-corrected (tpb inside)
        return df
    plx = df['parallax'].to_numpy(float); z = df['tentative_parallax_bias'].to_numpy(float)
    has = np.isfinite(plx)
    if (has & ~np.isfinite(z)).any():
        raise ValueError(f'Gaia DR4 cross-match table: {int((has & ~np.isfinite(z)).sum())} rows with a parallax but no '
                         f'tentative_parallax_bias')
    df = df.copy()
    df['parallax_orig'] = plx
    df['zp_tpb'] = np.where(has, z, np.nan)
    df['parallax'] = np.where(has, plx - np.where(has, z, 0.0), np.nan)
    return df


def gaia_table_release(df) -> str:
    """Release of a cross-match Gaia table, keyed on the TABLE (its gaia_release stamp column), not the process release, so callers
    outside BP3M's release chain (ground_to_gaia_xmatch on <field>/Gaia DR3 tables) keep the DR3 inflation whatever
    BP3M_GAIA_RELEASE is.  No column -> dr3."""
    from bp3m import gaia_release as _gr
    return _gr.table_release(df, default='dr3')

def find_hst_image_folders(target, data_dir):
    hst_root = os.path.join(data_dir, target, "HST")
    folders = []
    for root, dirs, files in os.walk(hst_root):
        image_name = root.split('/')[-1]
        cat_fname = f"{image_name}_flc_catalog.fits"
        if cat_fname in files:
            flc_files = glob.glob(os.path.join(root, "*_flc.fits"))
            if flc_files:
                folders.append({"root": root, "catalog": os.path.join(root, cat_fname), "flc": flc_files[0]})
    return folders

# Science and DQ extension pairs, and PSF-grid y-offsets, per chip
# (sci_ext, dq_ext, y_offset_for_psf_grid)
_CHIP_CONFIG = {
    ('ACS',  'WFC'):  [(1, 3, 0.0), (4, 6, 2048.0)],
    ('ACS',  'HRC'):  [(1, 2, 0.0)],
    ('ACS',  'SBC'):  [(1, 2, 0.0)],
    ('WFC3', 'UVIS'): [(1, 3, 0.0), (4, 6, 2048.0)],
    ('WFC3', 'IR'):   [(1, 2, 0.0)],
}


def get_chip_config(instrume, detector):
    """Return per-chip configuration for a two-chip instrument.

    Parameters
    ----------
    instrume : str  e.g. 'ACS'
    detector : str  e.g. 'WFC'

    Returns
    -------
    list of (sci_ext, dq_ext, y_offset) tuples, one per chip.
    y_offset is added to image-y to get detector-y for PSF grid lookup.
    """
    key = (instrume.strip().upper(), detector.strip().upper())
    config = _CHIP_CONFIG.get(key)
    if config is None:
        warnings.warn(f"Unknown instrument/detector {key}; assuming single chip at ext 1.")
        return [(1, 2, 0.0)]
    return config


ORIENTAT_FIT_MAX_DEG = 1.0      # never move the orientation further than this from ORIENTAT
SCALE_FIT_MAX_FRAC = 5e-3       # never move the JWST scale prior centre further than this from config x VA_SCALE


def _scale_in_gdc_frame(catalog_file, ra_cen, dec_cen):
    """Plate scale (mas per GDC pixel) of the GDC-corrected frame implied by the catalogue's header WCS:
    affine fit of the tangent-plane offsets of the pypass RA/Dec (full header WCS incl. its SIP distortion)
    against x_gdc/y_gdc.  The GDC tables map raw pixels into a frame with its own linear term relative to
    the header CD matrix (NIRCam +2..7e-4 SW / +1.5..2e-3 LW, NIRISS -1..-4e-4, MIRI -3e-4 in scale and
    0.1-0.2 deg in rotation, 2026-10-07: M92/M4/Draco), so the per-exposure prior centre must be measured
    in the GDC frame rather than taken as a per-detector constant x VA_SCALE (that mispredicted NIRISS by
    up to 3e-4).  None if it cannot be determined."""
    t = fits.getdata(catalog_file)
    ra = np.asarray(t['ra'], float); de = np.asarray(t['dec'], float)
    xg = np.asarray(t['x_gdc'], float); yg = np.asarray(t['y_gdc'], float)
    ok = np.isfinite(ra) & np.isfinite(de) & np.isfinite(xg) & np.isfinite(yg)
    if ok.sum() < 10:
        return None
    idx = np.where(ok)[0]
    if len(idx) > 3000:
        idx = idx[np.linspace(0, len(idx) - 1, 3000).astype(int)]
    xi = rd2x(ra[idx], de[idx], ra_cen, dec_cen) * 3.6e6      # mas
    eta = rd2y(ra[idx], de[idx], ra_cen, dec_cen) * 3.6e6
    X = np.column_stack([xg[idx], yg[idx], np.ones(len(idx))])
    try:
        M = np.linalg.lstsq(X, np.column_stack([xi, eta]), rcond=None)[0][:2].T
    except np.linalg.LinAlgError:
        return None
    s = float(np.sqrt(abs(np.linalg.det(M))))
    return s if np.isfinite(s) and s > 0 else None


def _orientat_in_gdc_frame(catalog_file, ra_cen, dec_cen, x_cen, y_cen, pixel_scale, orientat):
    """Orientation (deg) of the GDC-corrected frame, fitted from the catalogue's header-WCS RA/Dec and
    x_gdc/y_gdc so that the header-only guess has zero rotation.  None if it cannot be determined."""
    t = __import__("gaia_cross_match.catcache", fromlist=["table"]).table(catalog_file)   # 12-18 ps3z: Step 4c cache (else getdata)
    ra = np.asarray(t['ra'], float); de = np.asarray(t['dec'], float)
    xg = np.asarray(t['x_gdc'], float); yg = np.asarray(t['y_gdc'], float)
    ok = np.isfinite(ra) & np.isfinite(de) & np.isfinite(xg) & np.isfinite(yg)
    if ok.sum() < 10:
        return None
    idx = np.where(ok)[0]
    if len(idx) > 3000:
        idx = idx[np.linspace(0, len(idx) - 1, 3000).astype(int)]
    ra, de, xg, yg = ra[idx], de[idx], xg[idx], yg[idx]
    sdeg = pixel_scale / 3600.0
    dx = rd2x(ra, de, ra_cen, dec_cen); dy = rd2y(ra, de, ra_cen, dec_cen)
    u = -dx / sdeg; v = dy / sdeg                      # sky offsets in unrotated pixel units

    def _rot_for(ori):
        th = np.radians(-ori)
        R = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
        g = np.column_stack([u, v]) @ np.linalg.inv(R).T      # header-frame coordinates (minus centre)
        X = np.column_stack([xg - xg.mean(), yg - yg.mean(), np.ones_like(xg)])
        a, b, _ = np.linalg.lstsq(X, g[:, 0], rcond=None)[0]
        c, d, _ = np.linalg.lstsq(X, g[:, 1], rcond=None)[0]
        return float(np.degrees(np.arctan2(b - c, a + d)))

    r0 = _rot_for(orientat)
    best = min((orientat + r0, orientat - r0), key=lambda o: abs(_rot_for(o)))
    if abs(best - orientat) > ORIENTAT_FIT_MAX_DEG or abs(_rot_for(best)) > 0.1 * max(abs(r0), 1e-3) + 1e-3:
        return None
    return float(best)


def get_hst_params(flc_file, catalog_file=None):
    with fits.open(flc_file) as hdul:
        header0 = hdul[0].header
        instrument, detector = header0.get('INSTRUME', ''), header0.get('DETECTOR', '')
        config = _CHIP_CONFIG.get((instrument.upper(), detector.upper()))

        sci_hdrs = {h.header.get('EXTVER', 1): h.header for h in hdul if h.name == 'SCI'}
        if not sci_hdrs and len(hdul) > 1: sci_hdrs = {1: hdul[1].header}
        if not sci_hdrs: return None
        ext_header = list(sci_hdrs.values())[0]
        naxis1, naxis2 = ext_header.get('NAXIS1', 4096), ext_header.get('NAXIS2', 2048)

        # Use the primary chip (y_offset=0 in _CHIP_CONFIG) as the WCS reference.
        # Each chip has its own CRVAL tangent point; averaging CRVAL and CRPIX across
        # chips produces a (ra_cen, dec_cen) that does not correspond to (x_cen, y_cen)
        # in the GDC frame, introducing a systematic positional offset.
        primary_extver = sorted(sci_hdrs.keys())[0]  # default: first chip
        primary_y_offset = 0.0
        if config is not None:
            for extver_idx, (_, _, y_off) in enumerate(config):
                if y_off == 0.0:
                    primary_extver = extver_idx + 1  # EXTVER is 1-based
                    primary_y_offset = 0.0
                    break
        primary_hdr = sci_hdrs.get(primary_extver, ext_header)
        _is_jwst = instrument.strip().upper() in ('NIRCAM', 'NIRISS', 'MIRI')
        ra_cen  = primary_hdr.get('CRVAL1', 0.0)
        dec_cen = primary_hdr.get('CRVAL2', 0.0)
        x_cen   = primary_hdr.get('CRPIX1', naxis1 / 2.0)
        y_cen   = primary_hdr.get('CRPIX2', naxis2 / 2.0) + primary_y_offset
        # Orientation of +y at the reference pixel: HST writes ORIENTAT; JWST _cal headers
        # do not, but the CD matrix carries the same angle (atan2(CD1_2, CD2_2); checked
        # against PA_APER on NIRCam A/B, NIRISS and MIRI frames, 2026-10).
        orientat = primary_hdr.get('ORIENTAT', None)
        if orientat is None:
            try:
                orientat = float(np.degrees(np.arctan2(float(primary_hdr['CD1_2']), float(primary_hdr['CD2_2']))))
            except Exception:
                orientat = float(primary_hdr.get('PA_APER', 0.0) or 0.0)
        _icfg = get_instrument_config(instrument, detector)
        pixel_scale   = _icfg["pixel_scale"]
        # scale prior centre = instrument constant x this exposure's velocity-aberration factor (as bp3m.data_loader_flc);
        # JWST writes the same quantity as VA_SCALE in the SCI header
        try:
            _vaf = float(primary_hdr.get('VAFACTOR', primary_hdr.get('VA_SCALE', header0.get('VAFACTOR', 1.0))) or 1.0)
        except (TypeError, ValueError):
            _vaf = 1.0
        if not np.isfinite(_vaf) or abs(_vaf - 1.0) > 5e-4:
            _vaf = 1.0
        initial_scale = _icfg["initial_scale"] * _vaf

        if _is_jwst:
            # JWST: mid-exposure epoch (EXPMID = MJD-AVG = EPH_TIME of the observatory
            # ephemeris in the header) and the observatory's barycentric position
            # (JWST_X/Y/Z, km, equatorial ICRS; from Liwen Chen's bp3m fork).  L2 is
            # ~0.01 AU from Earth: a <=1% correction to the parallax factor.
            obs_epoch_mjd = float(header0.get('EXPMID', 0.0) or 0.0) or 0.5 * (
                float(header0.get('EXPSTART', 51544)) + float(header0.get('EXPEND', header0.get('EXPSTART', 51544))))
            try:
                tele_xyz = np.array([float(primary_hdr['JWST_X']), float(primary_hdr['JWST_Y']),
                                     float(primary_hdr['JWST_Z'])]) / 149597870.7
                if not np.all(np.isfinite(tele_xyz)) or not (0.5 < np.linalg.norm(tele_xyz) < 1.5):
                    tele_xyz = None
            except Exception:
                tele_xyz = None
        else:
            expstart = header0.get('EXPSTART', 51544); obs_epoch_mjd = expstart
            tele_xyz = None

    # When catalogs contain CHIP{ext}_CRPIX1_GDC / CHIP{ext}_CRPIX2_GDC keys,
    # override (ra/dec/x/y)_cen with those GDC-corrected positions averaged across
    # chips.  Keys without the _GDC suffix are raw (uncorrected) and must not be used.
    if catalog_file is not None:
        try:
            with fits.open(catalog_file) as cat_hdul:
                cat_hdr = cat_hdul[1].header
                prefixes = sorted({k.split('_CRPIX1_GDC')[0]
                                   for k in cat_hdr.keys()
                                   if k.endswith('_CRPIX1_GDC') and k.startswith('CHIP')})
                x_vals, y_vals, ra_vals, dec_vals = [], [], [], []
                for pfx in prefixes:
                    cx  = cat_hdr.get(f'{pfx}_CRPIX1_GDC')
                    cy  = cat_hdr.get(f'{pfx}_CRPIX2_GDC')
                    ra  = cat_hdr.get(f'{pfx}_CRVAL1')
                    dec = cat_hdr.get(f'{pfx}_CRVAL2')
                    if all(v is not None for v in [cx, cy, ra, dec]):
                        x_vals.append(float(cx));  y_vals.append(float(cy))
                        ra_vals.append(float(ra)); dec_vals.append(float(dec))
                if x_vals:
                    x_cen, y_cen     = np.mean(x_vals),  np.mean(y_vals)
                    ra_cen, dec_cen  = np.mean(ra_vals), np.mean(dec_vals)
        except Exception:
            pass

    # ORIENTAT describes the RAW pixel frame at the image's reference pixel; the matching frame is the
    # GDC-corrected one.  Their rotation differs by the local distortion rotation, which is negligible
    # near the chip centre but 0.2-0.35 deg at the corner reference pixel of a subarray (UVIS2-C512C,
    # -C1K1C, -2K2C: solutions came out 0.21-0.33 deg from ORIENTAT and failed the 4P |rot| < 0.2 deg
    # gate).  The pypass catalogue holds RA/Dec from the FULL header WCS (incl. its distortion terms)
    # and the GDC positions of every detection, so the orientation of the GDC frame is fitted here
    # (2026-10-01; predicts the measured offsets to <= 0.024 deg, full frames to 0.001 deg).  Positions
    # are never corrected with the header distortion -- it only sets this initial orientation.
    orientat_header = orientat
    if catalog_file is not None:
        try:
            _ori = _orientat_in_gdc_frame(catalog_file, ra_cen, dec_cen, x_cen, y_cen, pixel_scale, orientat)
            if _ori is not None:
                orientat = _ori
        except Exception:
            pass
    # JWST: the scale prior centre is the GDC frame's own plate scale from the header WCS (SIP), not the
    # per-detector constant x VA_SCALE (2026-10-07; see _scale_in_gdc_frame).  Propagates through
    # transformation.csv ('initial_scale') to the v1/v2/pop-fit loaders and the prealign writers.
    initial_scale_header = initial_scale
    scale_source = 'config_va'
    if _is_jwst and catalog_file is not None:
        try:
            _s = _scale_in_gdc_frame(catalog_file, ra_cen, dec_cen)
            if _s is not None:
                _isr = _s / 1000.0 / pixel_scale
                if abs(_isr - initial_scale_header) <= SCALE_FIT_MAX_FRAC:
                    initial_scale = float(_isr); scale_source = 'wcs_gdc'
        except Exception:
            pass

    return {"ra_cen": ra_cen, "dec_cen": dec_cen, "x_cen": x_cen, "y_cen": y_cen,
            "pixel_scale": pixel_scale, "initial_scale": initial_scale,
            "initial_scale_header": initial_scale_header, "scale_source": scale_source,
            "wcsname": str(primary_hdr.get('WCSNAME', '') or ''),
            # d4k-jwst merge: the header scan / provenance windows are part of the JWST-only prototype (None for HST)
            "header_scan_arcsec": header_scan_window_arcsec(primary_hdr.get('WCSNAME', ''), 'JWST') if _is_jwst else None,
            "near_header_arcsec": near_header_arcsec(primary_hdr.get('WCSNAME', ''), 'JWST') if _is_jwst else None,
            "obs_epoch_mjd": obs_epoch_mjd, "orientat": orientat, "orientat_header": orientat_header,
            "naxis1": naxis1, "naxis2": naxis2,
            "instrument": instrument, "detector": detector,
            "tele_xyz": tele_xyz,     # observatory barycentric position (AU) or None -> Earth
            "chip_dims": {ext: (h.get('NAXIS1'), h.get('NAXIS2')) for ext, h in sci_hdrs.items()}}

def construct_gaia_cov(df, zero_pm=False, fill_pm_plx=None):
    n = len(df)
    errors = np.zeros((n, 5))
    errors[:, 0], errors[:, 1] = df['ra_error'].values, df['dec_error'].values

    if zero_pm:
        errors[:, 2] = 20.0 # 20 mas
        errors[:, 3], errors[:, 4] = 100.0, 100.0 # 100 mas/yr
    else:
        # 2p stars: the error fill sets the effective SEARCH WINDOW after
        # propagation.  The legacy 100 mas/yr made every candidate within
        # ~2 px look consistent, so in dense high-PM fields mismatches
        # survived regardless of where the prediction was centred.  With a
        # field-typical fill available, use 2x the field PM dispersion about
        # the mode instead — a wrong candidate 75 mas off-track becomes a
        # multi-sigma outlier and the star is left unmatched rather than
        # poisoned.
        if fill_pm_plx is not None and "pm_sig" in fill_pm_plx:
            # Width = 2x the field dispersion, combined in quadrature with
            # 0.4x the mode amplitude: guarantees a genuine ZERO-PM star is
            # never more than ~2.5 sigma from the mode-propagated prediction,
            # even in kinematically cold high-PM fields where the clipped
            # dispersion alone would hard-reject real non-members.  The
            # one-to-one cost competition + magnitude term (which did the
            # actual phantom rejection in Omega Cen) arbitrate within the
            # window.
            _mode_amp = float(np.hypot(fill_pm_plx.get("pmra", 0.0),
                                       fill_pm_plx.get("pmdec", 0.0)))
            _pm_fill = float(np.hypot(2.0 * fill_pm_plx["pm_sig"],
                                      0.4 * _mode_amp))
            if 'row_pmra' in fill_pm_plx:          # 12-28 BP3M_XMATCH_LOCAL_FILL: one value per star
                _pm_fill = pd.Series(np.hypot(2.0 * fill_pm_plx['row_pm_sig'],
                                              0.4 * np.hypot(fill_pm_plx['row_pmra'], fill_pm_plx['row_pmdec'])), index=df.index)
            _plx_fill = max(float(np.hypot(2.0 * fill_pm_plx.get("plx_sig", 10.0),
                                           0.4 * abs(fill_pm_plx.get("plx", 0.0)))),
                            0.1)
        else:
            _pm_fill, _plx_fill = 100.0, 20.0
        errors[:, 2] = df['parallax_error'].fillna(_plx_fill).values
        errors[:, 3], errors[:, 4] = df['pmra_error'].fillna(_pm_fill).values, df['pmdec_error'].fillna(_pm_fill).values

    corrs = {(0, 1): 'ra_dec_corr', (0, 2): 'ra_parallax_corr', (0, 3): 'ra_pmra_corr', (0, 4): 'ra_pmdec_corr',
             (1, 2): 'dec_parallax_corr', (1, 3): 'dec_pmra_corr', (1, 4): 'dec_pmdec_corr',
             (2, 3): 'parallax_pmra_corr', (2, 4): 'parallax_pmdec_corr', (3, 4): 'pmra_pmdec_corr'}
    covs = np.zeros((n, 5, 5))
    for i in range(5): covs[:, i, i] = errors[:, i]**2

    if not zero_pm:
        for (i, j), col in corrs.items():
            if col in df.columns:
                val = df[col].fillna(0.0).values
                c = val * errors[:, i] * errors[:, j]
                covs[:, i, j] = c; covs[:, j, i] = c

    gaia_6p = np.isfinite(df['pseudocolour'])
    gaia_5p = np.isfinite(df['pmra']) & ~gaia_6p
    gaia_2p = np.isfinite(df['ra']) & ~gaia_5p & ~gaia_6p

    if gaia_table_release(df) == 'dr4':
        # 12-02 (user): DR4 interim model only -- every published (co)variance x 1.165^2, no Fabricius multiplier, no VB21 floor
        # (bp3m.gaia_model.inflate with the DR4 interim model; correlations unchanged).  Before this fix a DR4 cross-match
        # applied the DR3 Fabricius x1.22 / x1.05 multipliers and the VB21 0.026 / 0.011 floors.
        # 12-09: the process's DR4 model (d4k: the table's d4k covariance as given, required to be a d4k table; interim: x1.165)
        from bp3m.gaia_model import inflate as _inflate, DR4_INTERIM, current as _gm_cur, d4k_status_of as _d4s
        _m = _gm_cur() if _gm_cur().release == 'dr4' else DR4_INTERIM
        return _inflate(covs, gaia_6p.to_numpy(bool), gaia_5p.to_numpy(bool), idx=(0, 1, 3, 4, 2), model=_m, d4k_status=_d4s(df))

    #inflate Gaia covs according to literature (mult_* are sigma multipliers)
    covs[gaia_6p] *= GAIA_SYS_DICT['mult_6p']**2
    covs[gaia_5p] *= GAIA_SYS_DICT['mult_5p']**2
    covs[gaia_2p] *= GAIA_SYS_DICT['mult_2p']**2

    #add Gaia systematics according to literature (values in GAIA_SYS_DICT,
    #from E. Vasiliev and H. Baumgardt 2021, MNRAS 505, 5978-6002).
    #Ordering here is the Gaia-archive one: (ra, dec, parallax, pmra, pmdec).
    covs += np.diag(np.array([0, 0, GAIA_SYS_DICT['parallax_sys_err'],
                              GAIA_SYS_DICT['pm_sys_err'], GAIA_SYS_DICT['pm_sys_err']])**2)

    return covs

def propagate_gaia_with_cov(df, target_mjd, zero_pm=False, fill_pm_plx=None, tele_xyz=None):
    """Gaia positions and 2x2 sky covariance propagated to target_mjd.

    tele_xyz: observer barycentric position (AU, ICRS) for the parallax factors; None
    uses the Earth centre (HST's 6.9e3 km orbit is negligible; JWST passes its header
    ephemeris position, see get_hst_params).
    """
    ref_epoch = df['ref_epoch'].iloc[0] if 'ref_epoch' in df.columns else 2016.0
    t_hst = Time(target_mjd, format='mjd')
    dt = (t_hst.jyear - ref_epoch)
    n = len(df)
    ra, dec = np.radians(df['ra'].values), np.radians(df['dec'].values)

    if zero_pm:
        plx = np.zeros(n)
        pmra, pmdec = np.zeros(n), np.zeros(n)
    else:
        # Stars without their own solution (2p) are propagated at the
        # field-typical astrometry when provided — NOT at 0 PM, which in
        # dense high-PM fields matches them to the wrong source (the one
        # nearest the un-propagated position).
        _f = fill_pm_plx or {"pmra": 0.0, "pmdec": 0.0, "plx": 0.0}
        plx = df['parallax'].fillna(_f["plx"]).values
        _r = 'row_pmra' in _f                      # 12-28 BP3M_XMATCH_LOCAL_FILL: one value per star
        pmra  = df['pmra'].fillna(pd.Series(_f['row_pmra'], index=df.index) if _r else _f["pmra"]).values
        pmdec = df['pmdec'].fillna(pd.Series(_f['row_pmdec'], index=df.index) if _r else _f["pmdec"]).values

    # Canonical propagation + parallax factors from bp3m.astro_utils — do NOT
    # re-derive this physics inline (see propagate_gaia_positions docstring).
    if tele_xyz is None:
        with solar_system_ephemeris.set('builtin'):
            tele_xyz = get_tele_position(t_hst, curr_id='earth')
    tele_xyz = np.asarray(tele_xyz, dtype=float)
    p_ra_cosdec, p_dec = get_parallax_factors(
        df['ra'].values, df['dec'].values, tele_xyz)
    ra_prop, dec_prop = propagate_gaia_positions(
        df['ra'].values, df['dec'].values, pmra, pmdec, plx, dt, tele_xyz)
    C0 = construct_gaia_cov(df, zero_pm=zero_pm, fill_pm_plx=fill_pm_plx)
    J = np.zeros((n, 2, 5))
    J[:, 0, 0], J[:, 0, 2], J[:, 0, 3] = 1.0, p_ra_cosdec, dt
    J[:, 1, 1], J[:, 1, 2], J[:, 1, 4] = 1.0, p_dec, dt
    Ct = np.einsum('nij,njk,nlk->nil', J, C0, J)
    return ra_prop, dec_prop, Ct

def project_gaia_cov_to_pixel(Ct, ra, dec, params):
    """Projects sky-frame covariance (mas²) into 2x2 instrument pixel-frame covariance."""
    n = len(ra)
    mas_to_px = 1.0 / (params['pixel_scale'] * 1000.0)
    theta_init = np.radians(-params['orientat'])

    J_proj = np.zeros((n, 2, 2))
    J_proj[:, 0, 0] =  np.cos(theta_init) * mas_to_px
    J_proj[:, 0, 1] = -np.sin(theta_init) * mas_to_px
    J_proj[:, 1, 0] =  np.sin(theta_init) * mas_to_px
    J_proj[:, 1, 1] =  np.cos(theta_init) * mas_to_px

    C_pix = np.einsum('nij,njk,nlk->nil', J_proj, Ct, J_proj)
    return C_pix

def save_diagnostic_plots(out_dir, image_name, matched_df, rejected_df):
    """Generates diagnostic plots.

    Colour scheme:
      blue   — matched star candidates (hst_is_star == True)
      orange — matched non-star sources (hst_is_star == False)
      red    — rejected / unmatched
    """
    fig, axes = plt.subplots(5, 2, figsize=(14, 24/4*5))
    fig.suptitle(f"Match Diagnostics: {image_name}", fontsize=18)
    all_df = pd.concat([matched_df, rejected_df])

    has_star_col = 'hst_is_star' in matched_df.columns
    if has_star_col:
        m_stars  = matched_df[matched_df['hst_is_star'].astype(bool)]
        m_nonstars = matched_df[~matched_df['hst_is_star'].astype(bool)]
    else:
        m_stars, m_nonstars = matched_df, matched_df.iloc[0:0]

    def _scatter_matched(ax, col_x, col_y, **kwargs):
        if len(m_nonstars) > 0:
            ax.scatter(m_nonstars[col_x], m_nonstars[col_y],
                       c='orange', alpha=0.6, s=12, label='Matched non-star', **kwargs)
        if len(m_stars) > 0:
            ax.scatter(m_stars[col_x], m_stars[col_y],
                       c='blue', alpha=0.6, s=10, label='Matched star', **kwargs)

    # 1. Pixel Positions
    ax = axes[0, 0]
    lines_px = [[(r.x, r.y), (r.hx, r.hy)] for r in all_df.itertuples()]
    ax.add_collection(LineCollection(lines_px, colors='grey', alpha=0.1, linewidths=0.5, zorder=1))
    ax.scatter(all_df['hx'], all_df['hy'], c='grey', s=2, alpha=0.3, zorder=2)
    if len(rejected_df) > 0:
        ax.scatter(rejected_df['x'], rejected_df['y'], c='red', alpha=0.3, s=5, label='Rejected Gaia', zorder=3)
    if len(m_nonstars) > 0:
        ax.scatter(m_nonstars['x'], m_nonstars['y'], c='orange', alpha=0.6, s=12, label='Matched non-star', zorder=4)
    if len(m_stars) > 0:
        ax.scatter(m_stars['x'], m_stars['y'], c='blue', alpha=0.6, s=10, label='Matched star', zorder=5)
    if len(matched_df) > 0:
        x_m, y_m = matched_df['x'], matched_df['y']
        px_p, py_p = (x_m.max()-x_m.min())*0.05, (y_m.max()-y_m.min())*0.05
        ax.set_xlim(x_m.min()-px_p, x_m.max()+px_p); ax.set_ylim(y_m.min()-py_p, y_m.max()+py_p)
    ax.set_xlabel("X_Gaia (pixels)"); ax.set_ylabel("Y_Gaia (pixels)"); ax.set_title("Field Map (Pixels)"); ax.legend(fontsize=7)

    # 2. Gaia CMD (G vs BP-RP)
    ax = axes[1, 0]
    if 'color' in matched_df.columns:
        if len(rejected_df) > 0:
            ax.scatter(rejected_df['color'], rejected_df['mag'], c='red', alpha=0.15, s=5, label='Rejected')
        _scatter_matched(ax, 'color', 'mag')
        ax.invert_yaxis(); ax.set_xlabel("BP - RP (mag)"); ax.set_ylabel("Gaia G (mag)"); ax.set_title("Gaia Color-Magnitude Diagram"); ax.legend(fontsize=7)
    else:
        ax.text(0.5, 0.5, "BP-RP not available", ha='center', va='center'); ax.set_title("CMD Placeholder")

    # 3. Gaia vs HST CMD (G vs G-HST_mag)
    ax = axes[1, 1]
    if len(rejected_df) > 0:
        ax.scatter(rejected_df['color_hst'], rejected_df['mag'], c='red', alpha=0.15, s=5, label='Rejected')
    _scatter_matched(ax, 'color_hst', 'mag')
    ax.invert_yaxis(); ax.set_xlabel("Gaia G - HST (mag)"); ax.set_ylabel("Gaia G (mag)"); ax.set_title("Gaia G - HST Color-Magnitude"); ax.legend(fontsize=7)

    # 4. XY Residual Scatter
    ax = axes[2, 0]
    if len(rejected_df) > 0:
        ax.scatter(rejected_df['dx'], rejected_df['dy'], c='red', alpha=0.2, s=8)
    _scatter_matched(ax, 'dx', 'dy')
    ax.axhline(0, color='black', linestyle='--', alpha=0.5); ax.axvline(0, color='black', linestyle='--', alpha=0.5)
    if len(matched_df) > 0:
        lim = max(matched_df['dx'].abs().max(), matched_df['dy'].abs().max()) * 2.5
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("dX (pixels)"); ax.set_ylabel("dY (pixels)"); ax.set_title("XY Residuals")

    # 5. Normalized Residuals
    ax = axes[2, 1]
    if len(rejected_df) > 0:
        rsx, rsy = np.sqrt(rejected_df['cxx']), np.sqrt(rejected_df['cyy'])
        ax.scatter(rejected_df['dx']/rsx, rejected_df['dy']/rsy, c='red', alpha=0.15, s=8)
    for sub_df, col in [(m_nonstars, 'orange'), (m_stars, 'blue')]:
        if len(sub_df) > 0:
            sx, sy = np.sqrt(sub_df['cxx']), np.sqrt(sub_df['cyy'])
            ax.scatter(sub_df['dx']/sx, sub_df['dy']/sy, c=col, alpha=0.5, s=15)
    ax.add_artist(plt.Circle((0, 0), 1, color='black', fill=False, linestyle='--', alpha=0.5))
    ax.add_artist(plt.Circle((0, 0), 5, color='red', fill=False, linestyle=':', alpha=0.5))
    ax.set_xlim(-8, 8); ax.set_ylim(-8, 8); ax.set_xlabel("dX / sigma_x"); ax.set_ylabel("dY / sigma_y"); ax.set_title("Normalized Residuals")

    # Calculate shared magnitude limits for Panels 6 and 8
    if len(all_df) > 0:
        mag_min, mag_max = all_df['mag'].min(), all_df['mag'].max()
        mag_pad = (mag_max - mag_min) * 0.05
        mag_lims = (mag_min - mag_pad, mag_max + mag_pad)
    else:
        mag_lims = None

    # 6. Combined Residual vs Gaia Magnitude (Log-Scaled Y)
    ax = axes[3, 0]
    if len(rejected_df) > 0:
        res_r = np.sqrt(rejected_df['dx']**2 + rejected_df['dy']**2)
        ax.scatter(rejected_df['mag'], res_r, c='red', alpha=0.15, s=5, label='Rejected')
    for sub_df, col, lbl in [(m_nonstars, 'orange', 'Non-star'), (m_stars, 'blue', 'Star')]:
        if len(sub_df) > 0:
            res = np.sqrt(sub_df['dx']**2 + sub_df['dy']**2)
            ax.scatter(sub_df['mag'], res, c=col, alpha=0.5, s=10, label=lbl)
    ax.set_yscale('log'); ax.set_xlabel("Gaia G Magnitude"); ax.set_ylabel("Residual Size (pixels)"); ax.set_title("Residual Magnitude vs Gaia Mag"); ax.legend(fontsize=7)
    if mag_lims: ax.set_xlim(mag_lims)

    # 7. Sigma Histogram
    ax = axes[3, 1]
    bins = np.linspace(0, 10, 50)
    if len(m_nonstars) > 0:
        ax.hist(m_nonstars['sigma'], bins=bins, color='orange', alpha=0.5, label='Non-star')
    if len(m_stars) > 0:
        ax.hist(m_stars['sigma'], bins=bins, color='blue', alpha=0.6, label='Star')
    if len(rejected_df) > 0:
        rej_near = rejected_df[rejected_df['sigma'] < 10.0]
        ax.hist(rej_near['sigma'], bins=bins, color='red', alpha=0.3, label='Rejected (<10s)')
    ax.axvline(5, color='red', linestyle='--'); ax.set_yscale('log'); ax.set_xlabel("Sigma"); ax.set_ylabel("Count (Log)"); ax.set_title("Sigma Distribution"); ax.legend(fontsize=7)

    # 8. Residual Sigma vs Gaia Magnitude
    ax = axes[4, 0]
    if len(rejected_df) > 0:
        rej_near = rejected_df[rejected_df['sigma'] < 15.0]
        ax.scatter(rej_near['mag'], rej_near['sigma'], c='red', alpha=0.15, s=5, label='Rejected (<15s)')
    for sub_df, col, lbl in [(m_nonstars, 'orange', 'Non-star'), (m_stars, 'blue', 'Star')]:
        if len(sub_df) > 0:
            ax.scatter(sub_df['mag'], sub_df['sigma'], c=col, alpha=0.5, s=10, label=lbl)
    ax.axhline(5, color='red', linestyle='--', label='Threshold (5s)')
    ax.set_xlabel("Gaia G Magnitude"); ax.set_ylabel("Residual Sigma"); ax.set_title("Sigma vs Gaia Magnitude"); ax.legend(fontsize=7)
    if mag_lims: ax.set_xlim(mag_lims)

    # 9. Color vs Color
    ax = axes[4, 1]
    if 'color' in matched_df.columns:
        if len(rejected_df) > 0:
            ax.scatter(rejected_df['color'], rejected_df['color_hst'], c='red', alpha=0.15, s=5, label='Rejected')
        _scatter_matched(ax, 'color', 'color_hst')
        ax.invert_yaxis(); ax.set_xlabel("BP - RP (mag)"); ax.set_ylabel("G - HST (mag)"); ax.set_title("Color-Color Diagram"); ax.legend(fontsize=7)
    else:
        ax.text(0.5, 0.5, "BP-RP not available", ha='center', va='center'); ax.set_title("CMD Placeholder")

    # 10. Gaia Proper Motions (PMRA vs PMDec)
    ax = axes[0, 1]
    if len(rejected_df) > 0:
        ax.scatter(rejected_df['pmra'], rejected_df['pmdec'], c='red', alpha=0.15, s=5, label='Rejected')
    _scatter_matched(ax, 'pmra', 'pmdec')
    ax.set_xlabel("PMRA (mas/yr)"); ax.set_ylabel("PMDec (mas/yr)"); ax.set_title("Gaia Proper Motions"); ax.legend(fontsize=7)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95]); plt.savefig(os.path.join(out_dir, "diagnostic_plots.png"), dpi=150); plt.close()

class FileLogger(object):
    def __init__(self, filename, mode="w"): self.log = open(filename, mode)
    def write(self, message): self.log.write(message)
    def flush(self): self.log.flush()

# ---------------------------------------------------------------------------
# Discovery and refinement helpers
# ---------------------------------------------------------------------------

def _plot_offset_histogram(hist, xed, yed, peaks, title, filepath):
    fig, ax = plt.subplots(figsize=(6, 5))
    with np.errstate(divide='ignore', invalid='ignore'):
        # log_hist = np.log10(hist.T + 1e-30)
        log_hist = np.log10(hist.T)
        log_hist = hist.T
        log_hist[log_hist == 0] = np.nan
        # finite = log_hist[np.isfinite(log_hist)]
        # log_hist[~np.isfinite(log_hist)] = finite.min() if len(finite) else 0
    im = ax.imshow(log_hist, origin='lower', aspect='equal',
                   extent=[xed[0], xed[-1], yed[0], yed[-1]], cmap='viridis')
    plt.colorbar(im, ax=ax, label='log10(weighted density)')
    for dx, dy, _ in peaks:
        ax.axvline(dx, color='red', lw=0.8, ls='--', alpha=0.7)
        ax.axhline(dy, color='red', lw=0.8, ls='--', alpha=0.7)
    ax.set_xlabel('dx  (HST − Gaia guess, pixels)')
    ax.set_ylabel('dy  (HST − Gaia guess, pixels)')
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(filepath, dpi=120)
    plt.close(fig)


def _save_offset_histogram(best, image_name, out_dir):
    if best.get('offset_hist') is None:
        return
    ds_str = f"ds={best.get('best_ds', 0.0):+.4f}"
    title = f'{image_name}  |  best tier q<{best["q"]} m<{best["m"]:.1f}  {ds_str}'
    _plot_offset_histogram(best['offset_hist'], best['offset_xed'], best['offset_yed'],
                           best.get('offset_peaks', []), title,
                           os.path.join(out_dir, 'offset_histogram.png'))


def _run_4p_discovery(hst_d, gaia_f, params, max_mag_diff, scale_sweep=False, discovery_max_offset=50,
                      seed_quality_mask=None, debug_verbose=False,
                      sigma_rot_deg=None, sigma_scale=None,
                      forced=None, selection='lowest_cost', mask_before_cap=False, seed_radii=None):
    """mask_before_cap (12-05 fix 3, HST on DR4): the seed quality mask selects the rows BEFORE the 1000-row cap (DR4 bedin_1: 341
    of the 1000 slots went to non-ref_ok rows and discovery failed).
    selection: 'lowest_cost' (legacy rule; DELVE / CFHT / other callers) or 'evaluate' (HST,
    2026-10-01: one candidate per agreeing tier cluster, refined and chance-tested by the caller).

    Tier-walks qfit x mag limits to find a physically plausible 4P similarity seed.

    hst_d  keys: x, y, mag, C, qfit, chi2
    gaia_f keys: x, y, C, mag, err, has_pms, xguess, yguess

    seed_radii: radii (px) tried in turn for the seed pairs (nearest HST partner of each Gaia row after the histogram's shift).
    None = the present [40, 100].  The second round of the widest search passes one small radius (audit review 188 item 2: with
    1,000 Gaia rows the 40 px step adds tens of chance pairs to ~9 true ones and the 4-parameter fit is lost; trace 1385zj).

    Returns best-tier dict or None.
    """
    if hst_d is None or len(hst_d['x']) == 0:
        print('  4P discovery: no HST sources in this tier — skipping')
        return None
    seed_margin = 2000
    near = (np.abs(gaia_f['x'] - params['x_cen']) <= seed_margin) & \
           (np.abs(gaia_f['y'] - params['y_cen']) <= seed_margin)
    field_idx = np.where(near)[0]
    # 12-27 (audit reviews 206, 207; trace 1385zm): a row with a non-finite position, covariance or magnitude is kept OUT of the seed
    # pairs.  fit_4p_weighted sums over all pairs, so ONE such row made every parameter nan (legacy_bulge_01 jfhl85vmq: one catalogue
    # row off the chip edge, raw x = -0.92, with a nan corrected-frame covariance): the image stopped with a TypeError, or, with a
    # non-finite Gaia row, a true match was lost without a word.  With no such row nothing here changes anything.
    _fin2 = lambda d, keys: np.logical_and.reduce([np.isfinite(np.asarray(d[k], float)).reshape(len(d['x']), -1).all(axis=1) for k in keys])
    _h_ok = _fin2(hst_d, ('x', 'y', 'mag', 'C'))
    _g_ok = _fin2(gaia_f, ('x', 'y', 'xguess', 'yguess', 'C', 'mag', 'err'))
    _n_bad_h, _n_bad_g = int((~_h_ok).sum()), int((~_g_ok[field_idx]).sum())
    if _n_bad_h or _n_bad_g:
        print(f"  4P discovery: {_n_bad_h} HST and {_n_bad_g} Gaia rows with a non-finite position, covariance or magnitude are kept out of the seed pairs")
        field_idx = field_idx[_g_ok[field_idx]]
        if not _h_ok.any():
            print('  4P discovery: no HST source with finite position, covariance and magnitude — skipping')
            return None
    if mask_before_cap and seed_quality_mask is not None:
        field_idx = field_idx[np.asarray(seed_quality_mask, bool)[field_idx]]
    n_subset = 1000
    if len(field_idx) > n_subset:
        seed_idx = field_idx[np.argsort(gaia_f['err'][field_idx])[:n_subset]]
    else:
        seed_idx = field_idx
    # Forced anchors (previously-matched Gaia-common stars): ALWAYS part of
    # the seed sample and of every q/mag tier — trustworthy pairs vote on
    # offsets alongside whatever new (possibly faint) candidates each tier
    # admits. forced = (h_indices_into_hst_d, g_indices_into_gaia_f).
    _fh, _fg = (None, None) if forced is None else forced
    if (_n_bad_h or _n_bad_g) and _fg is not None and len(_fg):           # a forced anchor with a non-finite row on either side is no anchor
        _fok = _h_ok[np.asarray(_fh)] & _g_ok[np.asarray(_fg)]; _fh, _fg = np.asarray(_fh)[_fok], np.asarray(_fg)[_fok]
    if _fg is not None and len(_fg):
        seed_idx = np.unique(np.concatenate([seed_idx, np.asarray(_fg)]))

    xg_s = gaia_f['xguess'][seed_idx]
    yg_s = gaia_f['yguess'][seed_idx]
    Cg_s = gaia_f['C'][seed_idx]

    qfit_limits = [0.1, 0.2, 0.3, 0.5, 1.0, np.inf]
    _hm = hst_d['mag'] if not _n_bad_h else hst_d['mag'][_h_ok]            # the magnitude tiers span the finite rows
    mag_limits = np.arange(_hm.min() + 1.0, _hm.max() + 0.5, 1.0)
    if len(mag_limits) == 0:
        mag_limits = [_hm.max()]
    mag_limits[-1] = _hm.max()

    discovered = []
    _dbg = {'valid_seed_fail': 0, 'dedup<3': 0, 'sigma_rej<3': 0, 'scale_rot_fail': 0}
    if _n_bad_h or _n_bad_g:
        _dbg['nonfinite_rows_out'] = _n_bad_h + _n_bad_g
    print(f"  Walking over {len(qfit_limits)*len(mag_limits)} tiers for 4P discovery...")

    for qlim in qfit_limits:
        for mlim in mag_limits:
            curr_q_mag_lims = (hst_d['qfit'] <= qlim) & (hst_d['mag'] <= mlim)
            h_mask = curr_q_mag_lims & (hst_d['qfit'] > 0.0) & (hst_d['chi2'] < 5.0)
            if np.sum(h_mask) < 3:
                h_mask = curr_q_mag_lims & (hst_d['qfit'] >= 0.0) & (hst_d['chi2'] < 5.0)
            if np.sum(h_mask) < 3:
                h_mask = curr_q_mag_lims & (hst_d['qfit'] >= 0.0) & (hst_d['chi2'] < 10.0)
            if _fh is not None and len(_fh):
                h_mask = h_mask.copy(); h_mask[np.asarray(_fh)] = True
            if _n_bad_h:
                h_mask = h_mask & _h_ok
            if np.sum(h_mask) < 3:
                continue
            h_idx_tier = np.where(h_mask)[0]

            if seed_quality_mask is not None:
                hist_keep = seed_quality_mask[seed_idx]
            else:
                hist_keep = np.ones(len(xg_s), dtype=bool)
                if np.sum(gaia_f['has_pms'][seed_idx]) >= 3:
                    hist_keep = gaia_f['has_pms'][seed_idx].copy()
            if _fg is not None and len(_fg):
                hist_keep = hist_keep | np.isin(seed_idx, np.asarray(_fg))
            if np.sum(hist_keep) < 3:
                continue

            best_ds, offset_peaks, tier_hist, tier_xed, tier_yed = find_scale_and_offset(
                xg_s[hist_keep], yg_s[hist_keep], gaia_f['err'][seed_idx][hist_keep],
                hst_d['x'][h_idx_tier], hst_d['y'][h_idx_tier], hst_d['mag'][h_idx_tier],
                cov1=Cg_s[hist_keep], cov2=hst_d['C'][h_idx_tier],
                x_cen=params['x_cen'], y_cen=params['y_cen'],
                max_offset=discovery_max_offset, bin_size=1, top_n=3,
                ds_range=(-0.02, 0.02) if scale_sweep else (0.0, 0.0), n_scales=41 if scale_sweep else 1,
                return_histogram=True
            )
            # every top peak of the tier's offset histogram seeds its own 4P solution (2026-10-08): with the
            # deterministic KDE a chance peak can outrank the true one in every tier; the random draws used to
            # surface the true one only some of the time.  Candidates are then clustered and chance-tested.
            for dx_off, dy_off, _peak_score in offset_peaks[:(DISCOVERY_PEAKS_PER_TIER if _PROTO else 1)]:
                if _PROTO and _peak_score <= 0:
                    continue
                xg_tier = xg_s + best_ds * (xg_s - params['x_cen']) + dx_off
                yg_tier = yg_s + best_ds * (yg_s - params['y_cen']) + dy_off

                # Try 40px (tight prior) then 100px (header fallback)
                valid_seed = False
                for cur_rad in ([40.0, 100.0] if seed_radii is None else [float(_r) for _r in seed_radii]):
                    tree_h_tier = KDTree(np.column_stack([hst_d['x'][h_idx_tier], hst_d['y'][h_idx_tier]]))
                    dists, h_idxs_tier = tree_h_tier.query(np.column_stack([xg_tier, yg_tier]), k=1, distance_upper_bound=cur_rad)
                    valid_idx = dists < cur_rad
                    if np.sum(valid_idx) >= 3:
                        valid_seed = True
                        break
                if not valid_seed:
                    _dbg['valid_seed_fail'] += 1
                    if debug_verbose and _dbg['valid_seed_fail'] <= 3:
                        n40 = np.sum(dists < 40.0)
                        n100 = np.sum(dists < 100.0)
                        print(f"    DBG valid_seed fail q<{qlim} m<{mlim:.1f}: "
                              f"peak=({dx_off:.1f},{dy_off:.1f}) score={_peak_score:.3f}, "
                              f"n_hst={np.sum(h_mask)}, @40px={n40}, @100px={n100}")
                    continue

                # Greedy 1-to-1 cleanup using log-probability cost
                h_v_full = h_idx_tier[h_idxs_tier[valid_idx]]
                g_v_seed = np.where(valid_idx)[0]
                dx = hst_d['x'][h_v_full] - xg_tier[g_v_seed]
                dy = hst_d['y'][h_v_full] - yg_tier[g_v_seed]
                C_tot_seed = Cg_s[g_v_seed] + hst_d['C'][h_v_full]
                costs_seed = compute_logprob_cost(dx, dy, C_tot_seed)
                mdf_seed = pd.DataFrame({'g_seed': g_v_seed, 'h_full': h_v_full, 'c': costs_seed})\
                             .sort_values('c').drop_duplicates('h_full').drop_duplicates('g_seed')
                if len(mdf_seed) < 3:
                    _dbg['dedup<3'] += 1
                    if debug_verbose and _dbg['dedup<3'] <= 3:
                        print(f"    DBG dedup<3 q<{qlim} m<{mlim:.1f}: {np.sum(valid_idx)} pairs → {len(mdf_seed)} after dedup")
                    continue

                h_b_idx = mdf_seed['h_full'].values
                g_b_full_idx = seed_idx[mdf_seed['g_seed'].values]
                xh_b, yh_b = hst_d['x'][h_b_idx], hst_d['y'][h_b_idx]
                xg_b, yg_b = gaia_f['x'][g_b_full_idx], gaia_f['y'][g_b_full_idx]
                mag_diffs = gaia_f['mag'][g_b_full_idx] - hst_d['mag'][h_b_idx]
                curr_keep = np.ones(len(xh_b), dtype=bool)
                if np.sum(gaia_f['has_pms'][g_b_full_idx]) >= 3:
                    curr_keep = gaia_f['has_pms'][g_b_full_idx].copy()
                zp = np.median(mag_diffs[curr_keep])
                cur_M = np.eye(2)

                # Iterative 4P fit with sigma rejection
                _fit_nonfinite = False
                for _ in range(5):
                    res_4p, _, C_params, _ = fit_4p_weighted(
                        xh_b[curr_keep], yh_b[curr_keep],
                        xg_b[curr_keep], yg_b[curr_keep],
                        hst_d['C'][h_b_idx[curr_keep]],
                        gaia_f['C'][g_b_full_idx[curr_keep]],
                        initial_M=cur_M,
                        scale_prior=params['initial_scale'],
                        scale_sigma=sigma_scale if sigma_scale is not None else SIGMA_SCALE,
                        rot_sigma=np.radians(sigma_rot_deg if sigma_rot_deg is not None else SIGMA_ROT_DEG))
                    A, B, C, D, xs_o, ys_o, xt_o, yt_o = res_4p
                    cur_M = np.array([[A, B], [C, D]])

                    xh_p, yh_p = apply_affine(xh_b, yh_b, A, B, C, D, xs_o, ys_o, xt_o, yt_o)
                    dx_v, dy_v = xg_b - xh_p, yg_b - yh_p
                    C_proj = np.einsum('ij,njk,lk->nil', cur_M, hst_d['C'][h_b_idx], cur_M)
                    dxh_v, dyh_v = xh_b - xs_o, yh_b - ys_o
                    J = np.zeros((len(dxh_v), 2, 4))
                    J[:, 0, 0], J[:, 0, 1], J[:, 0, 2] = dxh_v, -dyh_v, 1.0
                    J[:, 1, 0], J[:, 1, 1], J[:, 1, 3] = dyh_v, dxh_v, 1.0
                    C_model = np.einsum('nij,jk,nlk->nil', J, C_params, J)
                    # Add a 1px discovery floor so chi2/cost are on a consistent
                    # scale regardless of Gaia quality (5p vs 2p) or star brightness.
                    # Correct matches have small pixel residuals → negative costs;
                    # false matches have large residuals → positive costs.
                    # The floor does not affect sigma rejection (which uses ds_4p).
                    _disc_floor = np.eye(2)[np.newaxis] * 1.0**2
                    C_tot_v = gaia_f['C'][g_b_full_idx] + C_proj + C_model + _disc_floor
                    sigs_v = compute_mahalanobis(dx_v, dy_v, C_tot_v)
                    costs_v = compute_logprob_cost(dx_v, dy_v, C_tot_v)
                    chi2 = np.sum(sigs_v[curr_keep])
                    cost = np.sum(costs_v[curr_keep])

                    ds_4p = np.sqrt(dx_v**2 + dy_v**2)
                    finite_dists = np.isfinite(ds_4p)
                    if not (finite_dists & curr_keep).any():
                        # 12-27 (audit review 206 item 2d): the fit came back non-finite although the non-finite rows are out (above).
                        # np.nanpercentile of the empty set returns ONE nan and the unpacking below raised TypeError.  This tier fails
                        # under its own name, ALWAYS with a printed line, and the walk goes on.
                        _fit_nonfinite = True
                        _dbg['fit_nonfinite'] = _dbg.get('fit_nonfinite', 0) + 1
                        print(f"    fit_nonfinite q<{qlim} m<{mlim:.1f}: the 4-parameter fit of {int(curr_keep.sum())} seed pairs gave a non-finite result "
                              f"(inputs finite); this tier is dropped and the search goes on")
                        break
                    p16, p50 = np.nanpercentile(ds_4p[finite_dists & curr_keep], [16, 50])
                    thresh = min(max(p50 + 3*(p50-p16), 1), cur_rad)
                    if not np.isfinite(thresh):
                        thresh = cur_rad

                    # Discovery sigma-rejection uses only the pixel-distance threshold.
                    # Gaia formal uncertainties (~0.01px) are far smaller than the
                    # multi-pixel residuals expected from a noisy 4-5 pair 4P fit, so a
                    # Mahalanobis threshold (sigs_v < 5) would always reject all pairs.
                    # The scale/rotation sanity check below catches spurious transforms.
                    good_v = (ds_4p < thresh) & (np.abs(mag_diffs - zp) < max_mag_diff)
                    if np.sum(good_v) < 3:
                        break
                    if np.all(curr_keep == good_v):
                        break
                    curr_keep[:] = good_v
                    zp = np.median(mag_diffs[curr_keep])

                if _fit_nonfinite:
                    continue
                g_b_full_idx = g_b_full_idx[curr_keep]
                h_b_idx = h_b_idx[curr_keep]
                if np.sum(good_v) < 3:
                    _dbg['sigma_rej<3'] += 1
                    if debug_verbose and _dbg['sigma_rej<3'] <= 3:
                        print(f"    DBG sigma_rej<3 q<{qlim} m<{mlim:.1f}: "
                              f"{len(mdf_seed)} pairs → {np.sum(good_v)} after rejection "
                              f"(dists={np.round(np.sqrt(dx_v**2+dy_v**2),1).tolist()})")
                    continue

                scale_fit = np.sqrt(A*D - B*C)
                rot_fit = np.degrees(np.arctan2(B - C, A + D))
                _scale_ok = 0.98*params['initial_scale'] <= scale_fit <= 1.02*params['initial_scale']
                _rot_ok = abs(rot_fit) < 0.2
                if not (_scale_ok and _rot_ok):
                    _dbg['scale_rot_fail'] += 1
                    if debug_verbose and _dbg['scale_rot_fail'] <= 5:
                        print(f"    DBG scale/rot fail q<{qlim} m<{mlim:.1f}: "
                              f"scale={scale_fit:.4f} (need {0.98*params['initial_scale']:.4f}–{1.02*params['initial_scale']:.4f}), "
                              f"rot={rot_fit:.3f}° (need |rot|<0.2°)")
                if _scale_ok and _rot_ok:
                    red_chi2 = chi2 / (2*len(h_b_idx) - 4)
                    red_cost = cost / len(h_b_idx)
                    zp_tier = np.median(gaia_f['mag'][g_b_full_idx] - hst_d['mag'][h_b_idx])
                    discovered.append({
                        'A': A, 'B': B, 'C': C, 'D': D,
                        'xs_o': xs_o, 'ys_o': ys_o, 'xt_o': xt_o, 'yt_o': yt_o,
                        'n_match': len(h_b_idx), 'red_chi2': red_chi2, 'red_cost': red_cost,
                        'q': qlim, 'm': mlim, 'zp': zp_tier,
                        'h_v': h_b_idx, 'g_v': g_b_full_idx,
                        'best_ds': best_ds,
                        'offset_peaks': offset_peaks,
                        'offset_hist': tier_hist, 'offset_xed': tier_xed, 'offset_yed': tier_yed,
                    })
                    peaks_str = "  |  ".join(f"dx={dx:.1f},dy={dy:.1f}(s={s:.2f})" for dx, dy, s in offset_peaks)
                    print(f"    q<{qlim} m<{mlim:.1f}: {len(h_b_idx)} stars, red_chi2={red_chi2:.3f}, "
                          f"red_cost={red_cost:.2f}, zp={zp_tier:.3f}, scale={scale_fit:.6f}, rot={rot_fit:.4f} | "
                          f"offsets(ds={best_ds:+.4f}): {peaks_str}")

    if not discovered:
        if debug_verbose:
            print(f"    DBG failure summary: {_dbg}")
        return None
    if selection == 'evaluate':
        return _select_discovery(discovered, params)
    return min(discovered, key=lambda x: x['red_cost'])


CHANCE_SHIFTS_PX = (25.0, 50.0)   # rings of 8 shifted copies of the final solution
CHANCE_FA_PROB = 1e-3             # accept only if P(N >= N_real | Poisson(lambda_chance)) < this
CHANCE_MAG_WIN = 1.5              # half-width of the test's zero-point window (optical / IR filters)
CHANCE_MAG_WIN_UV = 3.5           # UV filters (PHOTPLAM < 4000 A): G-HST spans several mag (NGC 300 F225W -4..+2)
                                  # Fixed per filter class: an adaptive (3 x MAD) window let a spurious set with
                                  # uniformly spread G-HST widen it to 11 mag (47 Tuc j8c051t9q, 2026-10-01).
Q0_2PF_MAX_OFFSET_PX = 10.0        # 12-04 (user): DR4 q0 2p_flagged rows join the FINAL pass only, within 10 px of the converged
                                  # solution and the other stars' zero-point with the max_mag_diff limit (|dmag - zp| < max_mag_diff,
                                  # 5 mag; user 12-04 evening: the looser limit, not the chance window)
CHANCE_SIGMA_MAX = 2.0            # the test counts pairs within this many sigma: real matches sit well
                                  # inside it, chance pairs are uniform over the 5-sigma area (~16% inside)
# 12-05 (user-approved audit fixes, DR4 only; DR3 behaviour and keys unchanged):
CHANCE_MIN_PAIRS = 3              # fix 5: the chance test needs >= this many counted pairs (1 pair vs the lambda floor 1e-3 passed)
RESID_RMS_MAX_PX = 1.0            # fix 6: robust per-axis residual sigma of the counted matches above this -> rejected
                                  # (15 wrong bedin_1 solutions at 2-24 px passed the chance test; real ones ~0.1 px)


def audit_fixes_on() -> bool:
    """12-05: the audit fixes (2p fill from the whole field, seed mask before the cap, 2p_flagged never seeds / never counted for
    min_matches, >= CHANCE_MIN_PAIRS, residual-rms gate) apply to DR4 runs; DR3 runs keep the frozen algorithm of their keys."""
    try:
        from bp3m import gaia_release as _gr
        return _gr.current().name != 'dr3'
    except Exception:
        return False


def field_fill_from_table(gaia_df):
    """12-05 fix 2 (audit L6): the 2p propagation fill for a whole FIELD, from its q0_ref_ok rows with their own PMs.  Computed
    per image subset it was dominated by poor DR4 rows (m_082: pm_sig 29.7 mas/yr vs 9.1 field-wide) or by a handful of stars
    (Pal_14: 0.30).  None on tables without q0 columns (DR3: the per-image rule is kept)."""
    if gaia_df is None or 'q0_ref_ok' not in gaia_df.columns:
        return None
    from bp3m.astro_utils import field_typical_astrometry
    ok = gaia_df['q0_ref_ok'].fillna(False).to_numpy(bool) & np.isfinite(gaia_df['pmra'].to_numpy(float))
    src = 'q0_ref_ok rows'
    if ok.sum() == 0:
        ok = np.isfinite(gaia_df['pmra'].to_numpy(float)); src = 'all rows with PMs (no q0_ref_ok row has a PM)'
    f = field_typical_astrometry(gaia_df['pmra'].to_numpy(float)[ok], gaia_df['pmdec'].to_numpy(float)[ok],
                                 plx=gaia_df['parallax'].to_numpy(float)[ok] if 'parallax' in gaia_df else None)
    f['source'] = f'whole field, {src}'
    return f


def tight_mask(err, lim, min_n=8):
    """12-23 (user OK; seeded retry only): rows whose own predicted Gaia position is good to < lim px.  None = off (lim None / 0) or
    fewer than min_n such rows (the caller then keeps the standard rule)."""
    if not lim:
        return None
    k = np.asarray(err, float) < float(lim)
    return k if int(k.sum()) >= min_n else None


def counted_resid_sigma(dx, dy, has_pms, ref_ok=None):
    """Robust per-axis residual sigma (half the 16-84 percentile width, max of x and y) of counted matches, from the best star set
    with >= 3 rows: q0_ref_ok rows with their own PMs, else rows with PMs, else all.  12-05 smoke: over ALL counted / PM rows the
    poor DR4 rows of galaxy / distant-GC fields set the width (501 / 169 of 10.6k q0i solutions > 1 px, incl. real ones such as
    Pal_14); over ref_ok rows 87 (bedin_1 wrong solutions, IC_1613, kdg_063, low-N galaxy fields)."""
    dx, dy, hp = np.asarray(dx, float), np.asarray(dy, float), np.asarray(has_pms, bool)
    if ref_ok is not None and (np.asarray(ref_ok, bool) & hp).sum() >= 3:
        k = np.asarray(ref_ok, bool) & hp
        dx, dy = dx[k], dy[k]
    elif hp.sum() >= 3:
        dx, dy = dx[hp], dy[hp]
    if len(dx) < 2:
        return float('nan')
    return float(max(0.5 * np.diff(np.percentile(dx, [16, 84]))[0], 0.5 * np.diff(np.percentile(dy, [16, 84]))[0]))


def _final_pass_count(xh_in_g, yh_in_g, x_g, y_g, M, C_pix_hst, C_g, C_params, xs_o, ys_o, x_hst, y_hst,
                      resid_cov, g_mag, mag_hst, zp, max_mag_diff, zp_win=None, mag_win=CHANCE_MAG_WIN, g_count=None):
    """Number of one-to-one pairs the final pass would accept for these Gaia positions, counting only
    pairs within CHANCE_MAG_WIN of zp_win (default zp).  g_count (bool per Gaia row, 12-04): rows that may be COUNTED; the others
    (DR4 q0 2p_flagged) still take part in the one-to-one assignment but are never counted (user 12-04: match, not in the chance test)."""
    tree = KDTree(np.column_stack([x_g, y_g]))
    ds, g_idxs = tree.query(np.column_stack([xh_in_g, yh_in_g]), k=5, distance_upper_bound=100)
    h_v = np.repeat(np.arange(len(xh_in_g)), 5); valid = ds.flatten() < 100
    h_v, g_v = h_v[valid], g_idxs.flatten()[valid]
    if len(h_v) == 0:
        return 0
    dx_v, dy_v = x_g[g_v] - xh_in_g[h_v], y_g[g_v] - yh_in_g[h_v]
    C_proj = np.einsum('ij,njk,lk->nil', M, C_pix_hst[h_v], M)
    J = np.zeros((len(h_v), 2, 6)); dxh, dyh = x_hst[h_v] - xs_o, y_hst[h_v] - ys_o
    J[:, 0, 0], J[:, 0, 1], J[:, 0, 2] = dxh, dyh, 1.0
    J[:, 1, 3], J[:, 1, 4], J[:, 1, 5] = dxh, dyh, 1.0
    C_tot = C_g[g_v] + C_proj + np.einsum('nij,jk,nlk->nil', J, C_params, J) + resid_cov
    sig = compute_mahalanobis(dx_v, dy_v, C_tot); cost = compute_logprob_cost(dx_v, dy_v, C_tot)
    md = g_mag[g_v] - mag_hst[h_v]; cost = cost + ((md - zp) / 1.0) ** 2
    if g_count is not None:   # 12-04: the same 2p_flagged candidate gates as the final pass
        _gc = np.asarray(g_count, bool)
        _kp = ~((~_gc[g_v]) & ((np.hypot(dx_v, dy_v) > Q0_2PF_MAX_OFFSET_PX) | (np.abs(md - zp) > max_mag_diff)))
        h_v, g_v, sig, cost, md = h_v[_kp], g_v[_kp], sig[_kp], cost[_kp], md[_kp]
    df = pd.DataFrame({'h': h_v, 'g': g_v, 's': sig, 'c': cost, 'md': md}).sort_values('c')
    df = df.drop_duplicates('g').drop_duplicates('h')
    zc = zp if zp_win is None else zp_win
    ok = ((df['s'] < CHANCE_SIGMA_MAX) & (np.abs(df['md'] - zp) < max_mag_diff)
          & (np.abs(df['md'] - zc) < min(max_mag_diff, mag_win))).to_numpy().copy()
    if g_count is not None:
        ok = ok & np.asarray(g_count, bool)[df['g'].to_numpy()]
    return int(ok.sum())


def chance_significance(n_real, counts):
    """(lambda, false-alarm probability) of n_real matches given the shifted-solution counts."""
    from scipy.stats import poisson
    lam = max(float(np.mean(counts)), 1e-3)
    return lam, float(poisson.sf(n_real - 1, lam))


# 12-24 (Kevin's decision 5; audit reviews 33, 36, 40): the test above asks "is THIS solution better than chance?".  A search
# over +-1000 px tries about a million offsets, and the best of a million chance solutions looks significant: 3 matches at the
# old floor lam = 0.001 gave P = 1.7e-10.  For searches of at least LOOK_ELSEWHERE_MIN_OFFSET_PX:
#   lam      = (S + 1) / K     S = sum of the K shifted-copy counts.  With all copies empty the data only say lam < ~1/K
#                              (K = 16 until the evening of 12-24: 0.0625; now K >= 1000, see below)
#   n_trials = (2 * search_px)^2 / (pi * LOOK_ELSEWHERE_TOL_PX^2)       independent offsets in the searched window
#   P_global = min(1, n_trials * P(N >= n | lam))
# Rotation / scale freedom of the search is not counted (it would raise n_trials further).  The narrower searches keep the
# single-solution test (a trial factor there costs true few-star matches; audit review 36).
LOOK_ELSEWHERE_MIN_OFFSET_PX = 1000
LOOK_ELSEWHERE_TOL_PX = 1.0
# 12-24 evening (audit review 53): lam = (S + 1) / K with K = 16 says 0.0625 when every copy is empty, where the density of the
# two lists says ~0.002: the true GD-1 visit je2r07 (5 counted matches, confirmed star by star against an overlapping visit)
# was rejected.  For the +-1000 px search lam now comes from LOOK_ELSEWHERE_N_COPIES shifted copies of the final solution, spread
# uniformly in AREA over the ring 25..1000 px (the offsets the search itself tries), in a fixed (not random) pattern.  Two rules
# go with it (the chance test guards against chance only, not against structure such as diffraction spikes):
#   at least LOOK_ELSEWHERE_MIN_COUNTED counted matches;
#   below LOOK_ELSEWHERE_BRIGHT_BELOW counted matches the absolute brightness verdict must be 'pass' AND within
#   LOOK_ELSEWHERE_BRIGHT_MAG of the filter reference, whatever the gate switch says (applied in bp3m.pipeline.cross_match).
# Limit: a copy shifted by up to 1000 px overlaps the HST list less than the true solution does, so lam is somewhat low.
LOOK_ELSEWHERE_N_COPIES = 1000
LOOK_ELSEWHERE_SHIFT_RANGE_PX = (25.0, 1000.0)
LOOK_ELSEWHERE_MIN_COUNTED = 5
LOOK_ELSEWHERE_BRIGHT_BELOW = 10
LOOK_ELSEWHERE_BRIGHT_MAG = 1.0


def look_elsewhere_shifts(n=LOOK_ELSEWHERE_N_COPIES, r_range=LOOK_ELSEWHERE_SHIFT_RANGE_PX):
    """(n, 2) shifts in px: a golden-angle spiral, uniform in area over r_range.  Deterministic."""
    i = np.arange(int(n)) + 0.5
    r = np.sqrt(r_range[0] ** 2 + (r_range[1] ** 2 - r_range[0] ** 2) * i / int(n))
    t = i * np.pi * (3.0 - np.sqrt(5.0))
    return np.column_stack([r * np.cos(t), r * np.sin(t)])


def chance_significance_global(n_real, counts, search_px, tol_px=LOOK_ELSEWHERE_TOL_PX):
    """(lam, n_trials, P_global) of n_real counted matches found by a search over +-search_px (see above)."""
    from scipy.stats import poisson
    counts = np.asarray(counts, float)
    if counts.size == 0:
        raise ValueError('chance_significance_global: no shifted-copy counts')
    if float(search_px) >= LOOK_ELSEWHERE_MIN_OFFSET_PX and counts.size < LOOK_ELSEWHERE_N_COPIES:
        raise ValueError(f'chance_significance_global: {counts.size} shifted copies for a +-{search_px} px search; '
                         f'at least {LOOK_ELSEWHERE_N_COPIES} are required (audit review 53)')
    lam = (float(counts.sum()) + 1.0) / counts.size
    n_trials = (2.0 * float(search_px)) ** 2 / (np.pi * float(tol_px) ** 2)
    return lam, n_trials, float(min(1.0, n_trials * poisson.sf(n_real - 1, lam)))


DISCOVERY_AGREE_PX = 3.0    # two tier solutions agree if they map the footprint within this
MAX_DISCOVERY_CANDIDATES = 6   # distinct discovery clusters evaluated end to end (4 -> 6 with 3 peaks per tier, 2026-10-08)
DISCOVERY_PEAKS_PER_TIER = 3   # offset-histogram peaks per tier that seed a 4P solution
# d4k-jwst merge: the 2026-10-08 cross-match prototype (deterministic KDE, 3 peaks per tier, 6 candidates, header scan,
# header-provenance plausibility, low-N triangles) applies to JWST images only; HST images keep the d4k-line matcher
# (seeded MC KDE, 1 peak per tier, 4 candidates, none of the extra seeds / gates).  Set per image by process_single_image.
MAX_DISCOVERY_CANDIDATES_HST = 4
_PROTO = False


def _set_proto(on: bool):
    global _PROTO
    _PROTO = bool(on)
    from . import catalog_matcher as _cmod
    _cmod.DETERMINISTIC_KDE = bool(on)


def _max_candidates():
    return MAX_DISCOVERY_CANDIDATES if _PROTO else MAX_DISCOVERY_CANDIDATES_HST


def _select_discovery(discovered, params):
    """Pick the 4P seed the tiers AGREE on (user 2026-10-01).

    The old rule (lowest red_cost) favours tiny seed sets: on 47 Tuc j8fw01b6q ~40 tiers found the
    same ~960-star solution at offset (0,0) but a lone 3-star tier with scale 0.971 / rot 0.19 deg had
    a lower cost and became a 430-pair chance solution.  Now: cluster tier solutions that map the
    footprint within DISCOVERY_AGREE_PX, take the cluster supported by the most tiers (ties: most
    stars), and inside it the lowest-cost solution among those with >= half the cluster's largest
    seed set.  A single discovered solution is returned unchanged."""
    if len(discovered) == 1:
        return discovered[0]
    gx, gy = np.meshgrid(np.linspace(-1800, 1800, 5), np.linspace(-1800, 1800, 5))
    hx = params['x_cen'] + gx.ravel(); hy = params['y_cen'] + gy.ravel()
    P = np.array([np.column_stack(apply_affine(hx, hy, d['A'], d['B'], d['C'], d['D'],
                                               d['xs_o'], d['ys_o'], d['xt_o'], d['yt_o']))
                  for d in discovered])                                   # (n, 25, 2)
    D = np.max(np.hypot(P[:, None, :, 0] - P[None, :, :, 0], P[:, None, :, 1] - P[None, :, :, 1]), axis=2)
    agree = D < DISCOVERY_AGREE_PX
    support = agree.sum(axis=1)
    nmax = np.array([max(discovered[j]['n_match'] for j in np.where(agree[i])[0]) for i in range(len(discovered))])
    order = sorted(range(len(discovered)), key=lambda i: (support[i], nmax[i]), reverse=True)
    reps, assigned = [], set()
    for i in order:
        if i in assigned:
            continue
        members = [discovered[j] for j in np.where(agree[i])[0]]
        assigned |= set(np.where(agree[i])[0].tolist())
        nm = max(d['n_match'] for d in members)
        reps.append((int(support[i]), min((d for d in members if d['n_match'] >= 0.5 * nm), key=lambda d: d['red_cost'])))
    old = min(discovered, key=lambda d: d['red_cost'])
    # the legacy lowest-cost pick is ALWAYS evaluated (second, after the best-supported cluster): with
    # >= MAX_DISCOVERY_CANDIDATES clusters it used to be cut off (GOODS-N j91we8mgq: its 6-match,
    # 0.06 px solution was never tried)
    _rest = [r for r in reps if r[1] is not old]
    if reps[0][1] is old:
        reps = [reps[0]] + _rest
    else:
        reps = [reps[0], (next((r[0] for r in reps if r[1] is old), 1), old)] + _rest[1:]
    pick = reps[0][1]
    pick['_alternatives'] = [r[1] for r in reps[1:]]
    print(f"  Discovery selection: {len(discovered)} tier solutions in {len(reps)} distinct clusters "
          f"(support {[r[0] for r in reps[:_max_candidates()]]}); candidates go through refinement + "
          f"chance test, the most significant wins")
    return pick


def _run_affine_refinement(best_4p, hst_d, gaia_f, tree_gaia, max_mag_diff, use_resid_floor=True,
                           sigma_rot_deg=None, sigma_scale=None, sigma_skew=None, resid_tight_px=None):
    """
    Upgrades 4P seeds to a 6P affine transform and iterates until convergence.

    hst_d  keys: x, y, mag, C
    gaia_f keys: x, y, C, mag

    Returns (A, B, C, D, xs_o, ys_o, xt_o, yt_o, C_params, resid_cov, zp, h_f, g_f).
    """
    A, B, C, D = best_4p['A'], best_4p['B'], best_4p['C'], best_4p['D']
    xs_o, ys_o = best_4p['xs_o'], best_4p['ys_o']
    xt_o, yt_o = best_4p['xt_o'], best_4p['yt_o']
    zp = best_4p['zp']
    h_idx_b, g_idx_b = best_4p['h_v'], best_4p['g_v']
    M = np.array([[A, B], [C, D]])

    # Upgrade 4P seeds to initial 6P affine fit
    xh_b, yh_b = hst_d['x'][h_idx_b], hst_d['y'][h_idx_b]
    xg_b, yg_b = gaia_f['x'][g_idx_b], gaia_f['y'][g_idx_b]
    fit_res, _, C_params, _ = fit_affine_weighted(
        xh_b, yh_b, xg_b, yg_b, hst_d['C'][h_idx_b], gaia_f['C'][g_idx_b],
        initial_M=M,
        sigma_rot_deg=sigma_rot_deg, sigma_scale=sigma_scale, sigma_skew=sigma_skew,
        skew_prior=SIGMA_SKEW if sigma_skew is None else 0)
    A, B, C, D, xs_o, ys_o, xt_o, yt_o = fit_res
    M = np.array([[A, B], [C, D]])

    xh_in_g, yh_in_g = apply_affine(xh_b, yh_b, A, B, C, D, xs_o, ys_o, xt_o, yt_o)
    dx_v, dy_v = xg_b - xh_in_g, yg_b - yh_in_g
    resid_sigma_x = 0.5 * np.diff(np.nanpercentile(dx_v, [16, 84]))[0]
    resid_sigma_y = 0.5 * np.diff(np.nanpercentile(dy_v, [16, 84]))[0]
    init_resid_x, init_resid_y = resid_sigma_x, resid_sigma_y
    resid_cov = np.diag(np.array([resid_sigma_x, resid_sigma_y])**2) if use_resid_floor else np.zeros((2, 2))

    ratio, rot = np.sqrt(A*D-B*C), np.degrees(np.arctan2(B-C, A+D))
    print(f"  Init 6P: {len(xh_b)} seeds, scale={ratio:.6f}, rot={rot:.4f}deg, "
          f"on_skew={0.5*(A-D):.2e}, off_skew={0.5*(B+C):.2e}, "
          f"resid=[{resid_sigma_x:.4f},{resid_sigma_y:.4f}]px, zp={zp:.3f}")

    h_f, g_f = h_idx_b, g_idx_b
    for it in range(10):
        xh_in_g, yh_in_g = apply_affine(hst_d['x'], hst_d['y'], A, B, C, D, xs_o, ys_o, xt_o, yt_o)
        ds, g_idxs = tree_gaia.query(np.column_stack([xh_in_g, yh_in_g]), k=5, distance_upper_bound=100)
        h_idx_all = np.repeat(np.arange(len(hst_d['x'])), 5)
        valid = ds.flatten() < 100
        h_v, g_v = h_idx_all[valid], g_idxs.flatten()[valid]
        if len(h_v) < 3:
            print(f"  Iter {it}: only {len(h_v)} candidates within 100px. Breaking.")
            break

        dx_v, dy_v = gaia_f['x'][g_v] - xh_in_g[h_v], gaia_f['y'][g_v] - yh_in_g[h_v]
        C_proj = np.einsum('ij,njk,lk->nil', M, hst_d['C'][h_v], M)
        dxh_v, dyh_v = hst_d['x'][h_v] - xs_o, hst_d['y'][h_v] - ys_o
        J = np.zeros((len(h_v), 2, 6))
        J[:, 0, 0], J[:, 0, 1], J[:, 0, 2] = dxh_v, dyh_v, 1.0
        J[:, 1, 3], J[:, 1, 4], J[:, 1, 5] = dxh_v, dyh_v, 1.0
        C_model = np.einsum('nij,jk,nlk->nil', J, C_params, J)
        C_total = gaia_f['C'][g_v] + C_proj + C_model + resid_cov

        sigs_v = compute_mahalanobis(dx_v, dy_v, C_total)
        costs_v = compute_logprob_cost(dx_v, dy_v, C_total)
        mag_diffs = gaia_f['mag'][g_v] - hst_d['mag'][h_v]
        costs_v += ((mag_diffs - zp) / 1.0)**2
        costs_v[np.abs(mag_diffs - zp) > max_mag_diff] = np.inf
        if gaia_f.get('fit_ok') is not None:   # 12-04: DR4 q0 2p_flagged rows never drive the solution (final pass only)
            costs_v[~gaia_f['fit_ok'][g_v]] = np.inf

        mdf = pd.DataFrame({'h': h_v, 'g': g_v, 's': sigs_v, 'c': costs_v,
                             'dx': dx_v, 'dy': dy_v})\
                .sort_values('c').drop_duplicates('g').drop_duplicates('h')
        mdf['mag_diff'] = gaia_f['mag'][mdf['g'].values] - hst_d['mag'][mdf['h'].values]
        good = mdf[(mdf['s'] < 5.0) & (np.abs(mdf['mag_diff'] - zp) < max_mag_diff)]
        if gaia_f.get('fit_ok') is not None:
            good = good[gaia_f['fit_ok'][good['g'].values]]
        if len(good) < 3:
            print(f"  Iter {it}: only {len(good)} stars passed sigma<5 filter. Breaking.")
            break

        h_f, g_f = good['h'].values, good['g'].values
        fit_res_new, _, C_params, _ = fit_affine_weighted(
            hst_d['x'][h_f], hst_d['y'][h_f], gaia_f['x'][g_f], gaia_f['y'][g_f],
            hst_d['C'][h_f], gaia_f['C'][g_f], initial_M=M,
            sigma_rot_deg=sigma_rot_deg, sigma_scale=sigma_scale, sigma_skew=sigma_skew,
            skew_prior=SIGMA_SKEW if sigma_skew is None else 0)
        change = np.abs(fit_res_new[0] - A) + np.abs(fit_res_new[1] - B)
        A, B, C, D, xs_o, ys_o, xt_o, yt_o = fit_res_new
        M = np.array([[A, B], [C, D]])

        _tk = tight_mask(gaia_f['err'][g_f], resid_tight_px); _gd = good if _tk is None else good[_tk]   # 12-23: seeded retry
        resid_sigma_x = 0.5 * np.diff(np.nanpercentile(_gd['dx'], [16, 84]))[0]
        resid_sigma_y = 0.5 * np.diff(np.nanpercentile(_gd['dy'], [16, 84]))[0]
        resid_cov = np.diag(np.array([resid_sigma_x, resid_sigma_y])**2) if use_resid_floor else np.zeros((2, 2))
        zp = np.median(good['mag_diff'])

        ratio, rot = np.sqrt(A*D-B*C), np.degrees(np.arctan2(B-C, A+D))
        print(f"  Iter {it}: {len(h_f)} matches, scale={ratio:.6f}, rot={rot:.4f}deg, "
              f"resid=[{resid_sigma_x:.4f},{resid_sigma_y:.4f}]px, zp={zp:.3f}")
        if it > 5 and change < 1e-11:
            break

    return A, B, C, D, xs_o, ys_o, xt_o, yt_o, C_params, resid_cov, zp, h_f, g_f, init_resid_x, init_resid_y


# ---------------------------------------------------------------------------
# Main per-image processor
# ---------------------------------------------------------------------------

_PCM_CACHE = {}


PLAUS_SCALE = 6e-4            # |ratio / (header scale x VAFACTOR) - 1| allowed for a final solution
PLAUS_ROT_DEG = 0.15          # |rotation vs header| allowed
PLAUS_SKEW = 1e-3             # |on-/off-axis skew| allowed
PLAUS_MAX_N = 30              # the plausibility gate only applies below this many significant matches (high-N
                              # solutions cannot be bent onto chance pairs; old headers may be > 0.15 deg off)
PLAUS_NSIG = 5.0              # ... plus this many fitted sigmas (low-N solutions are poorly constrained)
CR_SEED_CONC = 1.05          # concentration above which a detection is too sharp for the PSF
CR_SEED_QFIT = 0.10          # ... only when the PSF fit is also poor (qfit above this)
GUESS_SEED_RADIUS_PX = 1.5   # direct association radius around a guess-predicted Gaia position
# Header-first seed (2026-10-08, legacy_bulge_00: 966 of 2277 images -- mostly deep 2012-14 ACS frames with
# ~90k detections -- failed because the offset-histogram vote had no peak above the chance floor, although
# their Gaia-tied header WCS was within ~1 px).  When the header WCS is Gaia-tied (WCSNAME contains GAIA),
# associate Gaia and HST directly at the header prediction first; the normal gates (refinement, plausibility,
# chance test) decide, and discovery runs only if that fails.  Env BP3M_XMATCH_HEADER_FIRST=0 disables it.
HEADER_SEED_RADIUS_PX = 2.0
HEADER_PLAUS_FAP = 1e-10
TRIANGLES = os.environ.get('BP3M_XMATCH_TRIANGLES', '1') != '0'
TRI_REQUIRE = os.environ.get('BP3M_XMATCH_TRI_REQUIRE', '1') != '0'   # low-N solutions need triangle support
TRI_AGREE_PX = 4.0           # a solution 'has triangle support' if it maps the header centre within this of one
TRI_STRONG_FAP = 1e-12       # without triangle support, a low-N vote solution needs this chance probability      # beyond the header-label window a solution must beat this chance probability
HEADER_FIRST = os.environ.get('BP3M_XMATCH_HEADER_FIRST', '1') != '0'
# Header-neighbourhood scan (2026-10-08): instead of trusting the header point, score every offset within a
# window set by the header's WCS provenance with a TIGHT association (1 px cells, magnitude-consistent), take the
# peak, and hand it to the direct-association seed.  Windows from the archive census of solid solutions
# (chance P < 1e-10; 67k images): Gaia-tied p99 0.34", 2MASS 0.33", GSC2.4.2 0.48-2.7", GSC2.4.0 2.9",
# HSC 3.0 8.3"; JWST (FGS on GSC 3.2) 2.0" (commissioning-era M92 2.6").  Headers without an a-posteriori
# solution (bare IDC_*, OPUS: p99 38") keep the offset-histogram discovery.
def near_header_arcsec(wcsname, telescope='HST'):
    """Radius within which a low-N solution is a priori plausible for this header provenance (about twice the
    90th percentile of solid solutions, archive census 2026-10-08); None = no such prior (unfitted headers)."""
    w = str(wcsname or '').upper()
    if telescope == 'JWST':
        return 1.0
    if 'GAIA' in w or '2MASS' in w:
        return 0.5
    if 'GSC242' in w:
        return 0.7
    if 'GSC240' in w:
        return 2.5
    if 'HSC' in w:
        return 1.0
    return None


def header_scan_window_arcsec(wcsname, telescope='HST'):
    w = str(wcsname or '').upper()
    if telescope == 'JWST':
        return 3.0
    if 'GAIA' in w or '2MASS' in w:
        return 1.0
    if 'GSC242' in w:
        return 3.0
    if 'GSC240' in w:
        return 5.0
    if 'HSC' in w:
        return 10.0
    return None


def _header_scan_offset(hst_d, gaia_f, window_px, max_mag_diff, min_peak=5):
    """(dx, dy, n_peak, n_bg) of the best HST-minus-guess offset within +-window_px, from a tight 3-D
    (dx, dy, dm) histogram of all Gaia-HST pairs in the window (1 px x 1 px x 0.5 mag cells, 2x2x2 summed);
    None if the peak has fewer than min_peak pairs."""
    hx, hy, hm = np.asarray(hst_d['x'], float), np.asarray(hst_d['y'], float), np.asarray(hst_d['mag'], float)
    gx, gy, gm = np.asarray(gaia_f['xguess'], float), np.asarray(gaia_f['yguess'], float), np.asarray(gaia_f['mag'], float)
    ok = np.isfinite(hx) & np.isfinite(hy) & np.isfinite(hm)
    hx, hy, hm = hx[ok], hy[ok], hm[ok]
    if len(hx) == 0 or len(gx) == 0:
        return None
    tree = KDTree(np.column_stack([hx, hy]))
    lists = tree.query_ball_point(np.column_stack([gx, gy]), r=float(window_px) * 1.415)
    gi = np.repeat(np.arange(len(gx)), [len(l) for l in lists])
    hi = np.fromiter((j for l in lists for j in l), int, count=len(gi))
    if len(gi) < min_peak:
        return None
    dx, dy, dm = hx[hi] - gx[gi], hy[hi] - gy[gi], gm[gi] - hm[hi]
    sel = (np.abs(dx) <= window_px) & (np.abs(dy) <= window_px) & np.isfinite(dm)
    dx, dy, dm = dx[sel], dy[sel], dm[sel]
    if len(dx) < min_peak:
        return None
    nb = int(np.ceil(window_px)) * 2 + 1
    eb = np.linspace(-window_px - 0.5, window_px + 0.5, nb + 1)
    mlo, mhi = np.nanpercentile(dm, 1), np.nanpercentile(dm, 99)
    mb = np.arange(mlo - 0.5, mhi + 1.0, 0.5)
    H, _ = np.histogramdd(np.column_stack([dx, dy, dm]), bins=(eb, eb, mb))
    S = H.copy()
    S[:-1] += H[1:]; S[:, :-1] += S[:, 1:].copy(); S[:, :, :-1] += S[:, :, 1:].copy()
    k = np.unravel_index(int(np.argmax(S)), S.shape)
    n_peak = int(S[k])
    if n_peak < min_peak:
        return None
    m = (dx >= eb[k[0]]) & (dx < eb[min(k[0] + 2, nb)]) & (dy >= eb[k[1]]) & (dy < eb[min(k[1] + 2, nb)]) \
        & (dm >= mb[k[2]]) & (dm < mb[min(k[2] + 2, len(mb) - 1)])
    n_bg = float(np.median(S[S > 0])) if np.any(S > 0) else 0.0
    return float(np.median(dx[m])), float(np.median(dy[m])), n_peak, n_bg


# Low-N geometric candidates (2026-10-08, user: GaiaHub's triangle matching for N_trust < ~20).  With few trusted
# Gaia stars the offset vote rests on 3-4 coincident pairs; a matched TRIANGLE (shape, size, orientation and
# magnitudes all consistent) is far harder to produce by chance.  Rotation and scale are held near the header
# (Gaia guesses are already in the header pixel frame), so the invariants are absolute side lengths and the
# orientation of the longest side, not only ratios.
TRI_MAX_TRUST = 20           # use triangles when the clean 5p Gaia count in the footprint is below this
TRI_N_GAIA = 20              # brightest Gaia stars used to form triangles
TRI_N_HST = 120              # brightest HST sources used to form triangles
TRI_LEN_TOL = 0.004          # fractional side-length tolerance (scale near header + position errors)
TRI_ROT_TOL_DEG = 0.5        # orientation tolerance of the longest side
TRI_MIN_SIDE_PX = 30.0       # ignore tiny triangles (orientation undefined)
TRI_DM_TOL = 1.0             # the three Gaia-HST magnitude differences must agree within this


def _tri_build(x, y, idx):
    """Triangles over points idx: canonical vertex order (A opposite the shortest side, C opposite the longest),
    side lengths (L1<=L2<=L3), longest-side angle, parity; triangles with two nearly equal sides are skipped."""
    from itertools import combinations
    T = np.array(list(combinations(idx, 3)), int)
    if len(T) == 0:
        return None
    P = np.stack([np.column_stack([x[T[:, k]], y[T[:, k]]]) for k in range(3)], axis=1)   # (n,3,2)
    opp = np.stack([np.hypot(*(P[:, 2] - P[:, 1]).T), np.hypot(*(P[:, 0] - P[:, 2]).T), np.hypot(*(P[:, 1] - P[:, 0]).T)], 1)
    o = np.argsort(opp, axis=1)                                     # vertex order by length of the opposite side
    L = np.take_along_axis(opp, o, 1)
    ok = (L[:, 0] >= TRI_MIN_SIDE_PX) & (np.diff(L, axis=1).min(axis=1) > 2 * TRI_LEN_TOL * L[:, 2])
    T, P, o, L = T[ok], P[ok], o[ok], L[ok]
    V = np.take_along_axis(T, o, 1)                                 # (A, B, C) original indices
    Pa, Pb, Pc = (np.take_along_axis(P, o[:, k][:, None, None].repeat(2, 2), 1)[:, 0] for k in range(3))
    ang = np.degrees(np.arctan2(*(Pb - Pa)[:, ::-1].T))            # longest side is A-B (opposite C)
    par = np.sign((Pb - Pa)[:, 0] * (Pc - Pa)[:, 1] - (Pb - Pa)[:, 1] * (Pc - Pa)[:, 0])
    return dict(V=V, L=L, ang=ang, par=par)


def _triangle_offsets(hst_d, gaia_f, seed_mask, max_mag_diff, top=3):
    """Offset hypotheses (dx, dy, n_tri, n_support) from geometrically matched Gaia/HST triangles, best first."""
    gx, gy, gm = gaia_f['xguess'], gaia_f['yguess'], gaia_f['mag']
    hx, hy, hm = np.asarray(hst_d['x'], float), np.asarray(hst_d['y'], float), np.asarray(hst_d['mag'], float)
    q = np.asarray(hst_d.get('qfit', np.zeros(len(hx))), float)
    okh = np.isfinite(hx) & np.isfinite(hy) & np.isfinite(hm) & ~(q > 0.5)
    if okh.sum() < 3:
        return []
    # Gaia stars predicted INSIDE the detector footprint, 5p and 2p alike: the clean-5p 'trusted' set of a sparse
    # field is mostly bright stars just off the chip, while the stars that match are faint 2p ones (jb5x36tpq:
    # 6 of 7 trusted stars off-chip, 4 of 5 matches non-trusted).
    pad = 30.0
    x0, x1, y0, y1 = hx[okh].min() - pad, hx[okh].max() + pad, hy[okh].min() - pad, hy[okh].max() + pad
    gi = np.where(np.isfinite(gx) & np.isfinite(gy) & np.isfinite(gm) & (gx > x0) & (gx < x1) & (gy > y0) & (gy < y1))[0]
    if len(gi) < 3:
        return []
    gi = gi[np.argsort(gm[gi])][:TRI_N_GAIA]
    hi = np.where(okh)[0]
    hi = hi[np.argsort(hm[hi])][:TRI_N_HST]
    G, H = _tri_build(gx, gy, gi), _tri_build(hx, hy, hi)
    if G is None or H is None or len(G['L']) == 0 or len(H['L']) == 0:
        return []
    tree = KDTree(H['L'])
    hyp = []
    for k in range(len(G['L'])):
        cand = tree.query_ball_point(G['L'][k], r=TRI_LEN_TOL * G['L'][k, 2] * 1.8)
        for j in cand:
            if np.any(np.abs(H['L'][j] / G['L'][k] - 1) > TRI_LEN_TOL * 2) or H['par'][j] != G['par'][k]:
                continue
            da = (H['ang'][j] - G['ang'][k] + 180) % 360 - 180
            if abs(da) > TRI_ROT_TOL_DEG:
                continue
            ga, ha = G['V'][k], H['V'][j]
            dm = gm[ga] - hm[ha]
            if np.ptp(dm) > TRI_DM_TOL:
                continue
            hyp.append((float(np.mean(hx[ha] - gx[ga])), float(np.mean(hy[ha] - gy[ga])), float(np.median(dm))))
    if not hyp:
        return []
    Hy = np.array(hyp)
    key = np.round(Hy[:, :2] / 2.0).astype(int)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(-cnt)
    tree_h = KDTree(np.column_stack([hx[okh], hy[okh]])); hm_ok = hm[okh]
    out = []
    for c in order[:10]:
        m = inv.ravel() == c
        dx, dy, zp = (float(np.median(Hy[m, i])) for i in range(3))
        d, j = tree_h.query(np.column_stack([gx + dx, gy + dy]), k=1, distance_upper_bound=2.5)
        okp = np.isfinite(d)
        sup = int(np.sum(okp & (np.abs((gm - hm_ok[np.minimum(j, len(hm_ok) - 1)]) - zp) < TRI_DM_TOL)))
        out.append((dx, dy, int(cnt[c]), sup))
    out.sort(key=lambda r: (-r[3], -r[2]))
    return [r for r in out if r[3] >= 3][:top]



def _guess_direct_seed(guess_affine, params, hst_d, gaia_f, max_mag_diff, min_matches,
                       radius_px=GUESS_SEED_RADIUS_PX):
    """Seed pairs straight from a trusted guess transform (visit-group completion): each Gaia
    source's predicted HST position takes the nearest HST source within GUESS_SEED_RADIUS_PX
    (widened by its propagated Gaia error), one-to-one, magnitude-consistent.  Bypasses the
    offset-histogram discovery, which in crowded fields locks onto chance peaks.  Returns a
    discovery-style dict for _run_affine_refinement, or None (caller falls back to discovery)."""
    M, t = np.asarray(guess_affine[0], float), np.asarray(guess_affine[1], float)
    c = np.array([params['x_cen'], params['y_cen']])
    h = np.einsum('ij,nj->ni', np.linalg.inv(M), np.column_stack([gaia_f['x'], gaia_f['y']]) - t) + c
    rad = np.maximum(radius_px, 3.0 * np.asarray(gaia_f['err'], float))
    tree = KDTree(np.column_stack([hst_d['x'], hst_d['y']]))
    d, j = tree.query(h, k=4, distance_upper_bound=float(np.max(rad)))
    rows = []
    _fok = gaia_f.get('fit_ok')
    for gi in range(len(h)):
        if _fok is not None and audit_fixes_on() and not _fok[gi]:
            continue   # 12-05 fix 4: 2p_flagged rows are never seeds
        for k in range(d.shape[1]):
            if np.isfinite(d[gi, k]) and d[gi, k] < rad[gi]:
                rows.append((gi, int(j[gi, k]), float(d[gi, k]), float(gaia_f['mag'][gi] - hst_d['mag'][j[gi, k]])))
    if len(rows) < min_matches:
        return None
    df = pd.DataFrame(rows, columns=['g', 'h', 'd', 'dm'])
    zp = float(np.median(df.sort_values('d').drop_duplicates('g')['dm']))
    df = df[np.abs(df['dm'] - zp) < max_mag_diff]
    df['cost'] = df['d'] ** 2 + (df['dm'] - zp) ** 2          # position (px) + magnitude (mag) consistency
    df = df.sort_values('cost').drop_duplicates('g').drop_duplicates('h')
    if len(df) < min_matches:
        return None
    zp = float(np.median(df['dm']))
    return {'A': M[0, 0], 'B': M[0, 1], 'C': M[1, 0], 'D': M[1, 1],
            'xs_o': c[0], 'ys_o': c[1], 'xt_o': t[0], 'yt_o': t[1],
            'n_match': int(len(df)), 'red_chi2': float('nan'), 'red_cost': float('nan'),
            'q': 'guess', 'm': float('nan'), 'zp': zp,
            'h_v': df['h'].to_numpy(), 'g_v': df['g'].to_numpy(), 'offset_hist': None}


def _pos_corr_applier(spec):
    """Learned GDC-correction applier (bp3m.pos_corr_basis), one per spec per worker process."""
    if spec not in _PCM_CACHE:
        from bp3m.pos_corr_basis import make_pos_corr
        _PCM_CACHE[spec] = make_pos_corr(spec)
    return _PCM_CACHE[spec]


# 12-25 (audit review 93 item 4): the last refusal of an image's candidates by a gate of this matcher, per image name, for
# the caller's status reason (same process).  Cleared at the start of every attempt.
LAST_REFUSAL = {}


def refusal_key(flc) -> str:
    """Key of LAST_REFUSAL: the exposure file's name without '_flc.fits' / '_flt.fits' (matcher and caller use this one
    function; 12-25, audit review 95: the caller used the folder name, which differs from the matcher's name for FLT files)."""
    b = os.path.basename(str(flc))
    for e in ('_flc.fits', '_flt.fits'):
        if b.endswith(e):
            return b[:-len(e)]
    return b


def valid_catalog_rows(hst_cat):
    """(usable rows, rows dropped for a non-finite corrected position, rows dropped for a non-finite corrected covariance at a
    finite position).  12-27 (audit review 208 item 3): a detection centred off the pixel grid can carry a corrected position
    and a nan Jacobian, hence nan cov_*_gdc (legacy_bulge_01 jfhl85vmq row 91026, raw x = -0.92).  Its position covariance is
    built from those columns for every step of the match, so the row is not usable and is dropped here, with the rows whose
    corrected position is not finite (as before)."""
    pos = np.isfinite(hst_cat['x_gdc'].astype(float)) & np.isfinite(hst_cat['y_gdc'].astype(float))
    cov = np.ones(len(hst_cat), bool)
    for _c in ('cov_xx_gdc', 'cov_yy_gdc', 'cov_xy_gdc'):
        if _c in hst_cat.dtype.names:
            cov &= np.isfinite(hst_cat[_c].astype(float))
    return pos & cov, int((~pos).sum()), int((pos & ~cov).sum())


def process_single_image(hst, gaia_df, hst_pix_floor=0.01, min_matches=3, zero_pm=False, max_mag_diff=3.0, scale_sweep=False, discovery_max_offset=50, use_resid_floor=True, sigma_rot_deg=None, sigma_scale=None, sigma_skew=None, init_resid_max=5.0, pos_corr_model=None,
                         guess_affine=None, guess_max_offset=10.0, log_mode="w", raise_errors=False, field_fill=None, resid_tight_px=None, seed_radii=None):
    """guess_affine: optional (M, t) predicting this image's HST-pixel -> Gaia-frame mapping
    g = M (h - c) + t, c = (x_cen, y_cen) of its header frame (visit-group completion: own previous
    solution or the sibling-transferred header error).  The Gaia guess positions are then taken from
    it and the 4P offset search is narrowed to +-guess_max_offset px; every gate is unchanged."""
    start_time = time.time()
    _search_px0 = discovery_max_offset   # 12-24: the window this attempt searches (a seeded guess narrows the variable below)
    image_name = os.path.basename(hst['flc']).replace("_flc.fits", "")
    if image_name.endswith('_cal.fits'):      # merge 12-26: JWST stage-2 product (d4k-jwst-1213); HST names exactly as on d4k-1209
        image_name = image_name[:-len('_cal.fits')]
    LAST_REFUSAL.pop(refusal_key(hst['flc']), None)
    log_file, original_stdout = os.path.join(hst['root'], "processing_log.txt"), sys.stdout
    sys.stdout = FileLogger(log_file, log_mode)
    if log_mode == "a":
        print(f"\n===== retry: discovery_max_offset={discovery_max_offset} px =====")
    print(f"Starting {image_name}...", file=original_stdout)
    try:
        print(f"--- Processing HST image: {image_name} ---")
        params = get_hst_params(hst['flc'], catalog_file=hst['catalog'])
        if params is None:
            print(f"Finished {image_name}: Failed to load parameters.", file=original_stdout)
            return
        params['min_matches'] = min_matches
        _set_proto(str(params.get('instrument', '')).strip().upper() in ('NIRCAM', 'NIRISS', 'MIRI'))   # d4k-jwst merge
        try:
            _photplam = float(fits.getval(hst['flc'], 'PHOTPLAM', ext=1))
        except Exception:
            try:
                _photplam = float(fits.getval(hst['flc'], 'PHOTPLAM', ext=0))
            except Exception:
                _photplam = np.nan
        _chance_mag_win = CHANCE_MAG_WIN_UV if (np.isfinite(_photplam) and _photplam < 4000.0) else CHANCE_MAG_WIN
        _abg_win = None
        if str(params.get('instrument', '')).strip().upper() in ('NIRCAM', 'NIRISS', 'MIRI'):
            _h0 = fits.getheader(hst['flc'], 0)
            _jfilt = _jsat.jwst_filter_name(_h0)
            _abg_win = _jsat.jwst_abg_window(params['instrument'], params['detector'], _jfilt)
            if str(params['instrument']).strip().upper() == 'MIRI':
                _chance_mag_win = _jsat.MIRI_CHANCE_MAG_WIN

        # --- Propagate Gaia to HST epoch and project to pixel frame ---
        from bp3m.astro_utils import field_typical_astrometry
        _fixes = audit_fixes_on()
        if _fixes and field_fill is None and 'q0_ref_ok' in gaia_df.columns:
            raise ValueError('12-05 fix 2: DR4 cross-match needs the whole-field 2p fill (field_fill=field_fill_from_table(field table))')
        if _fixes and field_fill is not None:
            _fill = dict(field_fill)
        else:
            _fill = field_typical_astrometry(
                gaia_df['pmra'].values, gaia_df['pmdec'].values,
                plx=gaia_df['parallax'].values if 'parallax' in gaia_df else None)
        if _fill["method"] != "none":
            print(f"  2p propagation fill ({_fill['method']}, n={_fill['n']}{', ' + _fill['source'] if 'source' in _fill else ''}): "
                  f"pm=({_fill['pmra']:+.2f},{_fill['pmdec']:+.2f}) "
                  f"±{_fill.get('pm_sig', float('nan')):.2f} mas/yr  "
                  f"plx={_fill['plx']:+.3f} ±{_fill.get('plx_sig', float('nan')):.2f} mas")
        from gaia_cross_match import local_fill as _lf
        _lf.clear_note(hst['root'])
        if _fill.get('cells'):
            _fill = _lf.for_rows(gaia_df, _fill)
            if _fill['discs'] != 'none':
                _lf.leave_note(hst['root'], _fill['discs'])
            print(f"  local motion ({_lf.ENV}=on): {_fill['n_local']} of {_fill['n_no_motion']} rows without a motion take their sky cell's value (cells by disc: {_fill['discs']})")
        ra_prop, dec_prop, Ct = propagate_gaia_with_cov(
            gaia_df, params['obs_epoch_mjd'], zero_pm=zero_pm, tele_xyz=params.get('tele_xyz'),
            fill_pm_plx=_fill)
        dx_deg_full = rd2x(ra_prop, dec_prop, params['ra_cen'], params['dec_cen'])
        dy_deg_full = rd2y(ra_prop, dec_prop, params['ra_cen'], params['dec_cen'])
        scale_deg = params['pixel_scale'] / 3600.0
        mas_to_px = 1.0 / (params['pixel_scale'] * 1000.0)

        # Convert sky covariance (mas²) to pixel frame, accounting for +X = -RA
        C_pix_gaia = Ct * mas_to_px**2
        C_pix_gaia[:, 0, :] *= -1
        C_pix_gaia[:, :, 0] *= -1
        x_gaia_proj = params['x_cen'] - dx_deg_full / scale_deg
        y_gaia_proj = params['y_cen'] + dy_deg_full / scale_deg

        # Rotate Gaia positions into the approximate HST detector frame using ORIENTAT
        theta_init = np.radians(-params['orientat'])
        init_rot_mat    = np.array([[ np.cos(theta_init), np.sin(theta_init)],
                                    [-np.sin(theta_init), np.cos(theta_init)]])
        init_inv_rot_mat = np.linalg.inv(init_rot_mat)
        xy_gaia_proj = np.einsum('ij,nj->ni',
                                  init_inv_rot_mat,
                                  np.column_stack([x_gaia_proj, y_gaia_proj])
                                  - np.array([params['x_cen'], params['y_cen']]))\
                       + np.array([params['x_cen'], params['y_cen']])
        x_gaia_proj, y_gaia_proj = xy_gaia_proj[:, 0], xy_gaia_proj[:, 1]
        C_pix_gaia = np.einsum('ij,njk,lk->nil', init_inv_rot_mat, C_pix_gaia, init_inv_rot_mat)
        gaia_err_total = np.power(np.linalg.det(C_pix_gaia), 0.25)
        has_gaia_pms = np.isfinite(gaia_df['pmra'].to_numpy())

        # --- Filter to stars near the HST field ---
        margin = 3000
        in_field = (np.abs(x_gaia_proj - params['x_cen']) <= margin) & \
                   (np.abs(y_gaia_proj - params['y_cen']) <= margin)
        if not np.any(in_field):
            print(f"Finished {image_name}: No stars in field.", file=original_stdout)
            return

        x_g_in    = x_gaia_proj[in_field]
        y_g_in    = y_gaia_proj[in_field]
        C_g_in    = C_pix_gaia[in_field]
        g_err_in  = gaia_err_total[in_field]
        g_mag_in  = gaia_df['gmag'].values[in_field]
        # 12-04 (user): DR4 q0 2p_flagged rows stay match candidates but are NOT counted by the chance-coincidence test (they are
        # mostly spurious G 21-22 single-period rows and doubled the chance background in sparse fields: 863 -> q0 lost 101 fits / 19 fields)
        _g_count_in = (gaia_df['q0_sol'].astype(str).values[in_field] != '2p_flagged') if 'q0_sol' in gaia_df.columns else np.ones(int(in_field.sum()), bool)
        g_color_in = gaia_df['bp_rp'].values[in_field] if 'bp_rp' in gaia_df.columns else None
        g_pmra_in  = gaia_df['pmra'].values[in_field]
        g_pmdec_in = gaia_df['pmdec'].values[in_field]
        ra_in, dec_in = ra_prop[in_field], dec_prop[in_field]
        in_has_pms = has_gaia_pms[in_field]

        # Gaia quality flag: RUWE ≤ 1.4 (precomputed as clean_label during download).
        # 12-03 (user): DR4 seed mask = q0 ref_ok (bp3m.gaia_quality.seed_mask; 2p included, no RUWE)
        if 'q0_ref_ok' in gaia_df.columns:
            in_clean = __import__('bp3m.gaia_quality', fromlist=['seed_mask']).seed_mask(gaia_df, 'cross-match Gaia')[in_field]
        elif 'clean_label' in gaia_df.columns:
            in_clean = gaia_df['clean_label'].values[in_field].astype(bool)
        elif 'ruwe' in gaia_df.columns:
            _ruwe = gaia_df['ruwe'].values[in_field]
            in_clean = np.isfinite(_ruwe) & (_ruwe <= 1.4)
        else:
            in_clean = np.ones(int(in_field.sum()), dtype=bool)

        # --- Load HST catalog ---
        hst_cat = fits.getdata(hst['catalog'])

        # Require is_star_candidate; skip image if absent
        if 'is_star_candidate' not in hst_cat.dtype.names:
            msg = (f'\n  WARNING: {image_name} catalog is missing the '
                   f'is_star_candidate column — image SKIPPED.\n'
                   f'  Re-run PSF fitting to produce updated catalogs before cross-matching.')
            print(msg)
            print(f'Finished {image_name}: SKIPPED — no is_star_candidate column.', file=original_stdout)
            return

        _orig_row_idx = np.arange(len(hst_cat))
        _valid, _n_bad_pos, _n_bad_cov = valid_catalog_rows(hst_cat)
        if not _valid.all():
            if _n_bad_pos:
                print(f'  Dropping {_n_bad_pos} NaN/inf rows from HST catalog')
            if _n_bad_cov:
                print(f'  Dropping {_n_bad_cov} rows with a non-finite corrected covariance (cov_xx_gdc / cov_yy_gdc / cov_xy_gdc) at a finite position from HST catalog')
            hst_cat = hst_cat[_valid]
            _orig_row_idx = _orig_row_idx[_valid]
        # JWST saturated stars (2026-10-12, gaia_cross_match.jwst_saturation): DQ-SATURATED cluster centroids
        # (anchors, below) and removal of the spike / wing detections around them; the core detection stays
        _is_jwst_img = str(params.get('instrument', '')).strip().upper() in ('NIRCAM', 'NIRISS', 'MIRI')
        _sat_g = None            # saturated-cluster centroids in the GDC frame
        _n_sat_drop = 0
        _is_core = np.zeros(len(hst_cat), bool)     # saturated-core detections (biased photometry)
        if _is_jwst_img:
            _scx, _scy, _sreq = _jsat.saturated_clusters(hst['flc'])
            if len(_scx):
                _r2g = _jsat.raw_to_gdc(hst_cat['x'], hst_cat['y'], hst_cat['x_gdc'], hst_cat['y_gdc'])
                if _r2g is not None:
                    _sat_g = _r2g(_scx, _scy)
                _drop, _core, _fitted = _jsat.near_saturation(hst_cat['x'], hst_cat['y'], _scx, _scy, _sreq)
                _n_sat_drop = int(_drop.sum())
                _is_core = _core
                print(f'  JWST saturated clusters: {len(_scx)}; {_n_sat_drop} catalogue sources within '
                      f'max({_jsat.JWST_SAT_EXCL_PX:.0f} px, {_jsat.JWST_SAT_EXCL_REQ:.0f} r_eq) of one dropped '
                      f'(spike / wing detections), {int(_core.sum())} core detections kept '
                      f'({"fitted cores" if _fitted else "masked cores"})')
                if _n_sat_drop:
                    hst_cat = hst_cat[~_drop]
                    _orig_row_idx = _orig_row_idx[~_drop]
                    _is_core = _is_core[~_drop]
        if _is_jwst_img:
            _psig = np.sqrt(np.maximum(hst_cat['cov_xx_gdc'].astype(float), hst_cat['cov_yy_gdc'].astype(float)))
            _bad_sig = ~(_psig <= _jsat.JWST_MAX_POS_SIG_PX)
            if _bad_sig.any():
                print(f'  {int(_bad_sig.sum())} detections with position error > {_jsat.JWST_MAX_POS_SIG_PX:g} px '
                      f'(unconverged fits) dropped')
                hst_cat = hst_cat[~_bad_sig]
                _orig_row_idx = _orig_row_idx[~_bad_sig]
                _is_core = _is_core[~_bad_sig]
        from gaia_cross_match import match_rules as _mr      # 12-28: opt-in rules, HST only
        _mr_err = 0.0 if _is_jwst_img else _mr.hst_err_max()
        _mr_gate = not _is_jwst_img and _mr.tight_gate()
        _mr_tier = not _is_jwst_img and _mr.next_tier()
        if _mr_err:
            _he = np.sqrt(np.maximum(np.asarray(hst_cat['cov_xx_gdc'], float), np.asarray(hst_cat['cov_yy_gdc'], float)))
            _ek = _he <= _mr_err
            print(f"  {_mr.ERR_ENV}={_mr_err:g}: {int((~_ek).sum())} of {len(_ek)} detections have a stated position error above it "
                  f"(star candidates among them: {int((~_ek & np.asarray(hst_cat['is_star_candidate'], bool)).sum())}): they take no part")
            hst_cat = hst_cat[_ek]
            _orig_row_idx = _orig_row_idx[_ek]
            _is_core = _is_core[_ek]
        x_hst      = hst_cat['x_gdc'].astype(float)
        y_hst      = hst_cat['y_gdc'].astype(float)
        # Learned GDC correction (same applier and sign as the BP3M loaders: corrected = x_gdc - bias),
        # so the cross-match sees the same frame the alignment will fit (user 2026-09-30).
        if pos_corr_model:
            # 12-30 (audit review 500 item 1): a correction that cannot be evaluated is an ERROR of the image (status 'error', matched again
            # in the next run).  Until now it was a warning, the match was made on uncorrected positions and stored under the key of
            # corrected ones.  'No model for this instrument / filter' (None) is not an error.
            _pcm = _pos_corr_applier(pos_corr_model)
            _mb = _pcm.bias(hst_cat, _pcm.read_header(hst['flc']))
            if _mb is not None:
                x_hst = x_hst - np.asarray(_mb[0], float); y_hst = y_hst - np.asarray(_mb[1], float)
                print(f'  Learned GDC correction applied ({pos_corr_model}): median |bias| = {np.median(np.hypot(_mb[0], _mb[1])) if len(x_hst) else 0.0:.4f} px' + ('' if len(x_hst) else ' (no detection)'))
            else:
                print(f'  Learned GDC correction: no model for this instrument/filter — positions unchanged')
        mag_hst_gdc = hst_cat['mag_gdc'].astype(float)
        is_star    = hst_cat['is_star_candidate'].astype(bool)
        mag_err_hst = hst_cat['mag_err_gdc'].astype(float) if 'mag_err_gdc' in hst_cat.dtype.names else None
        if 'mag_st_gdc' not in hst_cat.dtype.names:
            raise ValueError(
                f"Catalog missing 'mag_st_gdc' column — stale py1pass output. "
                f"Delete the catalog so py1pass will re-run."
            )
        mag_hst = hst_cat['mag_st_gdc'].astype(float)
        mag_system = 'ST'
        if _is_jwst_img and not np.any(np.isfinite(mag_hst)) and 'mag_ab_gdc' in hst_cat.dtype.names:   # d4k-jwst: JWST only
            # JWST catalogs have no STMAG (no F_lambda zero point in the headers); the
            # calibrated magnitude is AB from PIXAR_SR.  It plays the same role here
            # (zero-point estimate, magnitude window, residual_mag) and is written to
            # the usual hst_mag_st_gdc column with hst_mag_system = 'AB'.
            mag_hst = hst_cat['mag_ab_gdc'].astype(float)
            mag_system = 'AB'
        # 12-06: an FLC calibrated with PHOTCORR=OMIT has PHOTFLAM = 0, so every ST magnitude is NaN (lmc_gc-ngc_1844
        # ibca21azq / ibca21b0q, program 11914). The magnitude-matched discovery cannot run: the image is unusable data
        # (status 'failed', the field goes on), not a code error. No instrumental-magnitude fallback (no-fallback rule).
        if len(mag_hst) == 0:          # 12-30 (audit review 510 item 6): not a matter of the photometry
            print("  no detection in the catalogue: nothing to match")
            print(f"Finished {image_name}: no detection in the catalogue.", file=original_stdout)
            return
        if not np.isfinite(mag_hst).any():
            print("  HST catalogue has no finite ST magnitudes (PHOTFLAM = 0 / PHOTCORR=OMIT in the FLC header): "
                  "image unusable for the magnitude-matched cross-match")
            print(f"Finished {image_name}: no ST photometry (PHOTFLAM = 0) — image unusable.", file=original_stdout)
            return
        mag_st_hst  = mag_hst   # kept for output saving below
        mag_ab_hst  = hst_cat['mag_ab'].astype(float)     if 'mag_ab'      in hst_cat.dtype.names else None
        mag_ab_gdc_hst = hst_cat['mag_ab_gdc'].astype(float) if 'mag_ab_gdc' in hst_cat.dtype.names else None
        C_pix_hst = np.zeros((len(x_hst), 2, 2))
        C_pix_hst[:, 0, 0] = hst_cat['cov_xx_gdc'].astype(float) + hst_pix_floor**2
        C_pix_hst[:, 1, 1] = hst_cat['cov_yy_gdc'].astype(float) + hst_pix_floor**2
        C_pix_hst[:, 0, 1] = hst_cat['cov_xy_gdc'].astype(float)
        C_pix_hst[:, 1, 0] = C_pix_hst[:, 0, 1]

        n_stars = is_star.sum()
        print(f'  HST catalog: {len(x_hst)} sources, {n_stars} star candidates ({100*n_stars/len(x_hst):.1f}%)')

        # Scale-adjusted Gaia guess positions for seeding.
        # initial_scale is the HST→Gaia scale from the 4P fit, so the inverse
        # (Gaia→HST) is 1/initial_scale — same logic as using init_inv_rot_mat.
        inv_initial_scale = 1.0 / params['initial_scale']
        xg_guess_in = params['x_cen'] + (x_g_in - params['x_cen']) * inv_initial_scale
        yg_guess_in = params['y_cen'] + (y_g_in - params['y_cen']) * inv_initial_scale

        gaia_field = {
            'x': x_g_in, 'y': y_g_in, 'C': C_g_in, 'mag': g_mag_in,
            'err': g_err_in, 'has_pms': in_has_pms,
            'xguess': xg_guess_in, 'yguess': yg_guess_in,
            # 12-04: 2p_flagged rows are matched in the final pass but never fit the transform / zp nor count in the chance test
            'fit_ok': None if bool(np.all(_g_count_in)) else np.asarray(_g_count_in, bool),
        }
        # JWST saturated-core anchors: the header offset measured from the saturated clusters of bright Gaia
        # stars (independent of the catalogue's spike / wing detections).  Seeds the match below and gates every
        # candidate solution: one that does not put the anchors on their cores is rejected.
        _anc = None
        if _sat_g is not None:
            _hok = np.isfinite(x_hst) & np.isfinite(y_hst)
            _fp = (x_hst[_hok].min(), x_hst[_hok].max(), y_hst[_hok].min(), y_hst[_hok].max()) if _hok.any() else (0, 0, 0, 0)
            _awin = float(params.get('header_scan_arcsec') or 3.0) / float(params['pixel_scale'])
            _anc = _jsat.anchor_offset(_sat_g[0], _sat_g[1], xg_guess_in, yg_guess_in, g_mag_in, _awin, _fp)
            if _anc is None:
                print(f"  Saturated-core anchors: no significant offset peak (+-{_awin:.0f} px, G < {_jsat.JWST_ANCHOR_GMAX:g})")
            else:
                print(f"  Saturated-core anchors: header offset dx={_anc['dx']:+.2f} dy={_anc['dy']:+.2f} px from "
                      f"{_anc['n_peak']} of {_anc['n_pairs']} bright-Gaia / cluster pairs (P={_anc['fap']:.1e}); "
                      f"{len(_anc['anchors'][0])} anchors")
        if _anc is not None and guess_affine is None:
            # centre the guesses (and so every offset search) on the anchored header offset
            gaia_field['xguess'] = xg_guess_in + _anc['dx']
            gaia_field['yguess'] = yg_guess_in + _anc['dy']
        if guess_affine is not None:
            _M, _t = np.asarray(guess_affine[0], float), np.asarray(guess_affine[1], float)
            _c = np.array([params['x_cen'], params['y_cen']])
            _h = np.einsum('ij,nj->ni', np.linalg.inv(_M), np.column_stack([x_g_in, y_g_in]) - _t) + _c
            _sh = np.hypot(_h[:, 0] - xg_guess_in, _h[:, 1] - yg_guess_in)
            gaia_field['xguess'], gaia_field['yguess'] = _h[:, 0], _h[:, 1]
            discovery_max_offset = int(np.ceil(guess_max_offset))
            print(f"  Guess transform supplied (visit-group completion): Gaia guesses moved by median "
                  f"{np.median(_sh):.2f} px vs the header guess; offset search +-{discovery_max_offset} px")
        # 4P discovery uses high-confidence star candidates only (tight qfit/chi2
        # tiers make the geometric matching more reliable).  The 6P affine
        # refinement and final pass use all sources: non-stars contribute
        # additional positional constraints once a good transform seed exists.
        star_indices = np.where(is_star)[0]   # full-array indices of star candidates
        # CR-like seeds (2026-10-01): in images where AstroDrizzle never flagged cosmic rays (single,
        # un-associated exposures, e.g. GOODS-N ibtm9hbmq: 26.5k detections, mostly CRs), detections
        # sharper than the PSF (1x1 concentration > CR_SEED_CONC) or whose central pixel the PSF fit
        # itself sigma-clipped (concentration NaN although the pixel is not DQ-flagged) are excluded
        # from the DISCOVERY seeds only (qfit -> NaN fails every tier); refinement and the final pass
        # still see every detection.
        _q_disc = hst_cat['qfit'].astype(float).copy()
        _names = hst_cat.dtype.names
        if 'concentration' in _names and 'dq_3x3' in _names:
            _dq3 = np.asarray(hst_cat['dq_3x3'])
            # a catalogue fitted with DQ 4096 ignored (cr_flag_ignored, pypass BP3M_PYPASS_CR_FLAG=auto) is treated like an
            # image without CR flags: the flag there marks stars, not cosmic rays
            _cr_ign = 'cr_flag_ignored' in _names and bool(np.any(hst_cat['cr_flag_ignored']))
            if _cr_ign or not np.any((_dq3 & 4096) != 0):
                _conc = np.asarray(hst_cat['concentration'], float)
                _dq1 = np.asarray(hst_cat['dq_1x1']) if 'dq_1x1' in _names else np.zeros(len(_conc), int)
                if _cr_ign: _dq1 = _dq1 & ~4096
                # ... AND a poor PSF fit: bright real stars can have their core clipped (NaN concentration)
                # yet fit perfectly (pgc_039646 j8hozqkrq: 4 of 6 Gaia stars, qfit 0.02-0.05)
                _qf = hst_cat['qfit'].astype(float)
                _cr_like = ((np.isfinite(_conc) & (_conc > CR_SEED_CONC)) | (~np.isfinite(_conc) & (_dq1 == 0))) \
                           & ~(_qf <= CR_SEED_QFIT)
                if _cr_like.any():
                    _q_disc[_cr_like] = np.nan
                    print(f"  No AstroDrizzle CR flags in this image: {int(_cr_like.sum())} of {len(_conc)} detections "
                          f"look like cosmic rays (concentration > {CR_SEED_CONC} or core clipped by the fit, with qfit > {CR_SEED_QFIT}) — "
                          f"excluded from the discovery seeds")
        hst_data = {
            'x': x_hst[is_star], 'y': y_hst[is_star], 'mag': mag_hst[is_star],
            'C': C_pix_hst[is_star],
            'qfit': _q_disc[is_star],
            'chi2': hst_cat['chi2'].astype(float)[is_star],
        }
        # All HST sources (stars + non-stars) with qfit/chi2 — used in the
        # second round of discovery tiers when the stars-only round fails.
        # Including non-stars gives more histogram pairs in sparse Gaia fields
        # where only a few star-class sources overlap with Gaia positions.
        hst_data_all_disc = {
            'x': x_hst, 'y': y_hst, 'mag': mag_hst,
            'C': C_pix_hst,
            'qfit': _q_disc,
            'chi2': hst_cat['chi2'].astype(float),
        }
        # All sources (stars + non-stars) for 6P refinement and final pass.
        hst_data_all = {
            'x': x_hst, 'y': y_hst, 'mag': mag_hst,
            'C': C_pix_hst,
        }
        tree_gaia_all = KDTree(np.column_stack([x_g_in, y_g_in]))

        # --- 4P Discovery (tiered fallback) ---
        # Within each Gaia quality tier, try HST star candidates first, then
        # all HST sources (stars + non-stars).  Only advance to a looser Gaia
        # quality when both HST variants fail.
        #   Tier 1: clean Gaia 5p / HST stars
        #   Tier 2: clean Gaia 5p / all HST
        #   Tier 3: clean Gaia 5p+2p / HST stars
        #   Tier 4: clean Gaia 5p+2p / all HST
        #   Tier 5: all Gaia / HST stars
        #   Tier 6: all Gaia / all HST  (last resort)
        # In all cases the Gaia seed only controls the offset histogram; affine
        # refinement and the final pass always use the full in-field Gaia catalog.
        _all_gaia = np.ones(len(x_g_in), dtype=bool)
        if _fixes:   # 12-05 fix 4: 2p_flagged rows never seed discovery (final pass only), in the 'all Gaia' tiers too
            _all_gaia = np.asarray(_g_count_in, bool).copy()
            in_clean = np.asarray(in_clean, bool) & _all_gaia
        _disc_tiers = [
            # (label,               Gaia seed mask,         HST data,          stars-only flag)
            ("clean 5p / HST stars",    in_clean & in_has_pms, hst_data,          True),
            ("clean 5p / all HST",      in_clean & in_has_pms, hst_data_all_disc, False),
            ("clean 5p+2p / HST stars", in_clean,              hst_data,          True),
            ("clean 5p+2p / all HST",   in_clean,              hst_data_all_disc, False),
            ("all Gaia / HST stars",    _all_gaia,             hst_data,          True),
            ("all Gaia / all HST",      _all_gaia,             hst_data_all_disc, False),
        ]
        best, used_tier, _used_stars_only = None, None, True
        if guess_affine is not None:
            best = _guess_direct_seed(guess_affine, params, hst_data_all_disc, gaia_field,
                                      max_mag_diff, max(3, int(min_matches)))
            if best is not None:
                used_tier, _used_stars_only = 'guess transform, direct association', False
                print(f"  Guess-seeded association: {best['n_match']} Gaia-HST pairs within "
                      f"{GUESS_SEED_RADIUS_PX} px of their predicted positions (zp={best['zp']:.3f}) "
                      f"-> 6P refinement")
            else:
                print("  Guess-seeded association found < 3 pairs -> narrowed 4P discovery")
        _scan_seed = None
        _extra_seeds = []
        if best is None and _anc is not None:
            # direct association at the anchored offset: an extra candidate next to the discovery ones (which now
            # search around the same offset); the anchor gate then decides between them
            _s0 = float(params['initial_scale']); _c0 = np.array([params['x_cen'], params['y_cen']])
            _anc_seed = _guess_direct_seed((_s0 * np.eye(2), _c0 - _s0 * np.array([_anc['dx'], _anc['dy']])), params,
                                           hst_data_all_disc, gaia_field, max_mag_diff, max(3, int(min_matches)),
                                           radius_px=HEADER_SEED_RADIUS_PX)
            if _anc_seed is not None:
                _anc_seed['_full_idx'] = True
                _anc_seed['q'], _anc_seed['m'] = 'anchor', float('nan')
                _extra_seeds.append(_anc_seed)
                print(f"  Anchor-seeded association: {_anc_seed['n_match']} Gaia-HST pairs within {HEADER_SEED_RADIUS_PX} px "
                      f"of the anchored prediction (zp={_anc_seed['zp']:.3f}) -> extra candidate")
            else:
                print("  Anchor-seeded association found < 3 pairs (discovery searches around the anchored offset)")
        _tri, _n_trust = [], None
        _win_as = params.get('header_scan_arcsec')
        if best is None and guess_affine is None and HEADER_FIRST and _win_as:
            _win_px = float(_win_as) / float(params['pixel_scale'])
            _off = _header_scan_offset(hst_data_all_disc, gaia_field, _win_px, max_mag_diff)
            if _off is None:
                print(f"  Header scan ({params['wcsname'] or 'JWST'}; +-{_win_as}\" = +-{_win_px:.0f} px): no peak -> 4P discovery")
            else:
                _dx, _dy, _npk, _nbg = _off
                _s0 = float(params['initial_scale'])
                _c0 = np.array([params['x_cen'], params['y_cen']])
                _scan_seed = _guess_direct_seed((_s0 * np.eye(2), _c0 - _s0 * np.array([_dx, _dy])), params, hst_data_all_disc,
                                                gaia_field, max_mag_diff, max(5, int(min_matches)), radius_px=HEADER_SEED_RADIUS_PX)
                print(f"  Header scan ({params['wcsname'] or 'JWST'}; +-{_win_as}\" = +-{_win_px:.0f} px): peak at "
                      f"dx={_dx:+.2f} dy={_dy:+.2f} px with {_npk} pairs (median occupied cell {_nbg:.1f}); "
                      + (f"{_scan_seed['n_match']} direct pairs -> extra candidate (chosen by chance probability against discovery)"
                         if _scan_seed is not None else "< 5 direct pairs -> discovery only"))
                if _scan_seed is not None:
                    _scan_seed['_full_idx'] = True
                    _scan_seed['q'], _scan_seed['m'] = 'scan', float('nan')
                    _extra_seeds.append(_scan_seed)
        _hx_ok = np.isfinite(x_hst) & np.isfinite(y_hst)
        _n_trust = int(np.sum((gaia_field['xguess'] > x_hst[_hx_ok].min()) & (gaia_field['xguess'] < x_hst[_hx_ok].max())
                              & (gaia_field['yguess'] > y_hst[_hx_ok].min()) & (gaia_field['yguess'] < y_hst[_hx_ok].max())))
        if _PROTO and best is None and guess_affine is None and TRIANGLES and 3 <= _n_trust < TRI_MAX_TRUST:
            _tri = _triangle_offsets(hst_data_all_disc, gaia_field, in_clean & in_has_pms, max_mag_diff)
            _s0 = float(params['initial_scale']); _c0 = np.array([params['x_cen'], params['y_cen']])
            print(f"  Triangle candidates ({_n_trust} Gaia in the footprint < {TRI_MAX_TRUST}): "
                  + (', '.join(f"dx={a:+.1f} dy={b:+.1f} px ({n} triangles, {sp} stars)" for a, b, n, sp in _tri) or 'none'))
            for _a, _b, _ntri, _sup in _tri:
                _sd = _guess_direct_seed((_s0 * np.eye(2), _c0 - _s0 * np.array([_a, _b])), params, hst_data_all_disc,
                                         gaia_field, max_mag_diff, 3, radius_px=2.5)
                if _sd is not None:
                    _sd['_full_idx'] = True
                    _sd['q'], _sd['m'] = f'tri{_ntri}', float('nan')
                    _extra_seeds.append(_sd)
        _tier_at, _n_tiers = -1, 1
        for _tier_k, (_tier_name, _seed_mask, _hst_d, _stars_only) in enumerate([] if best is not None else _disc_tiers):
            _tier_at = _tier_k
            _n_seed = int(_seed_mask.sum())
            if _n_seed < 3:
                print(f"  Skipping tier '{_tier_name}': only {_n_seed} Gaia stars available.")
                continue
            if _hst_d is None or len(_hst_d['x']) == 0:
                print(f"  Skipping tier '{_tier_name}': no HST sources after the tier's cuts.")
                continue
            print(f"  Trying 4P discovery [{_tier_name}] ({_n_seed} Gaia in field, "
                  f"{len(_hst_d['x'])} HST sources)...")
            best = _run_4p_discovery(_hst_d, gaia_field, params, max_mag_diff, selection='evaluate',
                                      scale_sweep=scale_sweep,
                                      discovery_max_offset=discovery_max_offset,
                                      seed_quality_mask=_seed_mask,
                                      debug_verbose=True,
                                      sigma_rot_deg=sigma_rot_deg,
                                      sigma_scale=sigma_scale, mask_before_cap=_fixes, seed_radii=seed_radii)
            if best is not None:
                used_tier = _tier_name
                _used_stars_only = _stars_only
                break
            print(f"  4P Discovery failed [{_tier_name}] — trying next tier...")
        if best is None and _extra_seeds:
            best, used_tier = _extra_seeds.pop(0), 'header scan / triangle / anchor seed (discovery failed at all tiers)'
        if best is None:
            print(f"Finished {image_name}: 4P Discovery failed at all tiers.", file=original_stdout)
            return
        print(f"  4P Discovery Succeeded [{used_tier}]: Best Q<{best['q']}, Mag<{best['m']:.1f} "
              f"({best['n_match']} matches, red_chi2={best['red_chi2']:.2f}, red_cost={best['red_cost']:.2f})")

        def _evaluate(cand):

            # --- Affine Refinement (all sources) ---
            # Seed indices from 4P discovery index into the HST dataset used for that
            # tier.  For the stars-only round, remap to full-array indices; for the
            # all-sources round they are already full-array indices.
            if _used_stars_only and not cand.get('_full_idx'):
                best_all = {**cand, 'h_v': star_indices[cand['h_v']]}
            else:
                best_all = cand
            A, B, C, D, xs_o, ys_o, xt_o, yt_o, C_params, resid_cov, zp, h_f, g_f, _init_rx, _init_ry = \
                _run_affine_refinement(best_all, hst_data_all, gaia_field, tree_gaia_all, max_mag_diff, use_resid_floor=use_resid_floor,
                                       sigma_rot_deg=sigma_rot_deg, sigma_scale=sigma_scale, sigma_skew=sigma_skew,
                                       resid_tight_px=resid_tight_px)

            # Sanity check: if the 4P seed was spurious, the Init 6P residuals
            # (on the seed pairs before any iteration inflates resid_cov) are large.
            # Correct matches have sub-pixel Init 6P residuals; wrong matches have
            # multi-pixel residuals even before the 6P iterates.
            # Since the chance-coincidence test (2026-10-01) the seed-residual gate only warns: a crowded
            # field's real seed set can be >16% mispairs (47 Tuc j8fw01b6q: 10 px at Init 6P, 0.4-0.8 px and
            # 1263 matches after refinement); spurious seeds are rejected by the chance test instead.
            if max(_init_rx, _init_ry) > init_resid_max:
                print(f"  WARNING: Init 6P seed residuals large ({_init_rx:.2f},{_init_ry:.2f}px > {init_resid_max}) — "
                      f"refining anyway; the chance-coincidence test decides")

            M = np.array([[A, B], [C, D]])

            # Plausibility of the refined plate solution vs the header (2026-10-01): with few pairs the 6P fit
            # can bend onto chance coincidences and make them look tight (47 Tuc j8c051t9q: scale -850 ppm,
            # 6 pairs "significant"); genuine solutions (282, 10 fields) sit within -277..+92 ppm, |rot| < 0.06 deg,
            # |skew| < 2.4e-4.
            _ratio = float(np.sqrt(A * D - B * C)); _rot = float(np.degrees(np.arctan2(B - C, A + D)))
            _dsc = _ratio / params['initial_scale'] - 1.0
            _on, _off = 0.5 * (A - D), 0.5 * (B + C)
            # parameter uncertainties from the refinement covariance (order A, B, xt, C, D, yt): a poorly
            # constrained low-N solution may sit far from the header without being wrong
            _V = np.asarray(C_params, float)
            _ss = float(np.sqrt(max(_V[0, 0] + _V[4, 4] + 2 * _V[0, 4], 0.0)) / 2 / max(_ratio, 1e-9))
            _sr = float(np.degrees(np.sqrt(max(_V[1, 1] + _V[3, 3] - 2 * _V[1, 3], 0.0)) / 2))
            _sk = float(np.sqrt(max(_V[0, 0] + _V[4, 4] - 2 * _V[0, 4], _V[1, 1] + _V[3, 3] + 2 * _V[1, 3], 0.0)) / 2)
            print(f"  Plate solution vs header: scale {_dsc * 1e6:+.0f} +- {_ss * 1e6:.0f} ppm, rot {_rot:+.3f} +- {_sr:.3f} deg, "
                  f"skew ({_on:+.1e},{_off:+.1e}) +- {_sk:.1e}")
            _implaus = bool(abs(_dsc) > PLAUS_SCALE + PLAUS_NSIG * _ss or abs(_rot) > PLAUS_ROT_DEG + PLAUS_NSIG * _sr
                            or max(abs(_on), abs(_off)) > PLAUS_SKEW + PLAUS_NSIG * _sk)
            if _implaus:
                print(f"  Plate solution beyond tolerance + {PLAUS_NSIG:.0f} sigma of the header — rejected unless the "
                      f"chance test finds >= {PLAUS_MAX_N} significant matches")

            # --- Final pass: gather all candidates with the converged transform ---
            xh_in_g, yh_in_g = apply_affine(x_hst, y_hst, A, B, C, D, xs_o, ys_o, xt_o, yt_o)
            ds, g_idxs = tree_gaia_all.query(np.column_stack([xh_in_g, yh_in_g]), k=5, distance_upper_bound=100)
            h_idx_all = np.repeat(np.arange(len(x_hst)), 5)
            valid = ds.flatten() < 100
            h_v, g_v = h_idx_all[valid], g_idxs.flatten()[valid]

            dx_v, dy_v = x_g_in[g_v] - xh_in_g[h_v], y_g_in[g_v] - yh_in_g[h_v]
            C_proj = np.einsum('ij,njk,lk->nil', M, C_pix_hst[h_v], M)
            dxh_v, dyh_v = x_hst[h_v] - xs_o, y_hst[h_v] - ys_o
            J = np.zeros((len(h_v), 2, 6))
            J[:, 0, 0], J[:, 0, 1], J[:, 0, 2] = dxh_v, dyh_v, 1.0
            J[:, 1, 3], J[:, 1, 4], J[:, 1, 5] = dxh_v, dyh_v, 1.0
            C_model = np.einsum('nij,jk,nlk->nil', J, C_params, J)
            C_total = C_g_in[g_v] + C_proj + C_model + resid_cov

            sigs_v = compute_mahalanobis(dx_v, dy_v, C_total)
            costs_v = compute_logprob_cost(dx_v, dy_v, C_total)
            mag_diffs = g_mag_in[g_v] - mag_hst[h_v]
            costs_v += ((mag_diffs - zp) / 1.0)**2
            costs_v[np.abs(mag_diffs - zp) > max_mag_diff] = np.inf
            _pf_bad = (~_g_count_in[g_v]) & ((np.hypot(dx_v, dy_v) > Q0_2PF_MAX_OFFSET_PX)
                                             | (np.abs(mag_diffs - zp) > max_mag_diff))
            if _pf_bad.any():   # 12-04 (user): 2p_flagged pairs outside 10 px / max_mag_diff of the zero-point are never candidates
                _kp = ~_pf_bad
                h_v, g_v, sigs_v, costs_v, dx_v, dy_v, mag_diffs, C_total = (h_v[_kp], g_v[_kp], sigs_v[_kp], costs_v[_kp],
                                                                              dx_v[_kp], dy_v[_kp], mag_diffs[_kp], C_total[_kp])

            final_mdf = pd.DataFrame({
                'h': h_v, 'g': g_v, 's': sigs_v, 'c': costs_v,
                'dx': dx_v, 'dy': dy_v, 'mag_diff': mag_diffs,
                'cxx': C_total[:, 0, 0], 'cyy': C_total[:, 1, 1],
            }).sort_values('c')
            all_mdf   = final_mdf.drop_duplicates('g')
            final_mdf = final_mdf.drop_duplicates('g').drop_duplicates('h')
            final_mdf = final_mdf[(final_mdf['s'] < 5.0) & (np.abs(final_mdf['mag_diff'] - zp) < max_mag_diff)]

            h_final, g_final = final_mdf['h'].values, final_mdf['g'].values
            print(f"  Final matches found: {len(h_final)}")
            if len(h_final) == 0:
                return dict(ok=False, reason='Final match filtering removed all stars.')
            if len(h_final) < max(3, int(min_matches)):
                return dict(ok=False, reason=f'only {len(h_final)} final matches (< {max(3, int(min_matches))}) — rejected.')
            if _fixes:
                _cnt_all = np.asarray(_g_count_in, bool)[g_final]
                if int(_cnt_all.sum()) < max(3, int(min_matches)):   # 12-05 fix 4: 2p_flagged rows do not count toward min_matches
                    return dict(ok=False, reason=f'only {int(_cnt_all.sum())} counted final matches (2p_flagged excluded; '
                                                 f'< {max(3, int(min_matches))}) — rejected.')
                _rs = counted_resid_sigma(final_mdf['dx'].values[_cnt_all], final_mdf['dy'].values[_cnt_all],
                                          in_has_pms[g_final][_cnt_all], ref_ok=np.asarray(in_clean, bool)[g_final][_cnt_all])
                _tk = tight_mask(np.where(_cnt_all, g_err_in[g_final], np.inf), resid_tight_px)
                if _tk is not None:   # 12-23 (user OK): seeded retry judges the scatter on well-predicted Gaia rows only
                    print(f"  Seeded retry: residual sigma of all counted matches {_rs:.3f} px; judged on {int(_tk.sum())} rows "
                          f"with a predicted Gaia position good to < {resid_tight_px} px")
                    _rs = counted_resid_sigma(final_mdf['dx'].values[_tk], final_mdf['dy'].values[_tk], np.ones(int(_tk.sum()), bool))
                print(f"  Residual sigma of the counted matches: {_rs:.3f} px (gate {RESID_RMS_MAX_PX} px)")
                _judged = False
                if _mr_gate:      # 12-28 BP3M_XMATCH_TIGHT_GATE: the well-measured stars alone decide, where there are enough
                    _tt = _cnt_all & np.asarray(in_has_pms, bool)[g_final] & (np.asarray(g_err_in, float)[g_final] < _mr.GATE_ERR_PX)
                    if int(_tt.sum()) >= _mr.GATE_MIN_ROWS:
                        _gl = _mr.gate_limit(int(_tt.sum()))
                        _rt = counted_resid_sigma(final_mdf['dx'].values[_tt], final_mdf['dy'].values[_tt], np.ones(int(_tt.sum()), bool))
                        print(f"  {_mr.GATE_ENV}=on: {int(_tt.sum())} well-measured rows, width {_rt:.3f} px (gate {_gl:.3f} px)")
                        if not (_rt <= _gl):
                            return dict(ok=False, reason=f'residual sigma {_rt:.2f} px of {int(_tt.sum())} well-measured rows > {_gl:.3f} px — wrong solution rejected.')
                        _judged = True
                    else:
                        print(f"  {_mr.GATE_ENV}=on: {int(_tt.sum())} well-measured rows (< {_mr.GATE_MIN_ROWS}): the ordinary gate applies")
                if not _judged and not (_rs <= RESID_RMS_MAX_PX):   # 12-05 fix 6
                    return dict(ok=False, reason=f'residual sigma {_rs:.2f} px > {RESID_RMS_MAX_PX} px — wrong solution rejected.')
            # JWST absolute photometric gate: the matched stars' AB - G must look like stars, not like the
            # spike / wing detections of saturated stars (5-8 mag too faint).  Measured on the matches that are not
            # saturated cores: a fitted partially saturated core reads up to ~2 mag faint (M4 NIRISS F150W: +3.4),
            # and frames whose every match is a core (all Gaia stars saturated) are left to the anchor gate.
            _nc = ~_is_core[final_mdf['h'].values]
            _abg = (float(-np.median(final_mdf['mag_diff'].values[_nc])) if mag_system == 'AB' and _nc.sum() >= 3
                    else float('nan'))
            if _abg_win is not None and np.isfinite(_abg) and not (_abg_win[0] <= _abg <= _abg_win[1]):
                print(f"  AB - G of the matches = {_abg:+.2f} outside [{_abg_win[0]:+.2f}, {_abg_win[1]:+.2f}] for {_jfilt}")
                return dict(ok=False, reason=f'matched stars AB - G = {_abg:+.2f} mag outside the {_jfilt} window '
                                             f'[{_abg_win[0]:+.2f}, {_abg_win[1]:+.2f}] (saturated-star artefacts?) — rejected.')

            # --- Chance-coincidence test: the same solution shifted by tens of px ---
            _cnt_f = _g_count_in[final_mdf['g'].values]   # 12-04: the window centre comes from COUNTED rows only (not 2p_flagged)
            _md_core = final_mdf['mag_diff'].values[(final_mdf['s'].values < CHANCE_SIGMA_MAX) & _cnt_f]
            if len(_md_core) == 0:
                _md_core = final_mdf['mag_diff'].values[_cnt_f] if _cnt_f.any() else final_mdf['mag_diff'].values
            _zc = float(np.median(_md_core))   # window centre = the matches' own zp
            _mwin = _chance_mag_win
            _counts = []
            for _r in CHANCE_SHIFTS_PX:
                for _a in np.radians(np.arange(0, 360, 45) + (22.5 if _r != CHANCE_SHIFTS_PX[0] else 0.0)):
                    _counts.append(_final_pass_count(
                        xh_in_g, yh_in_g, x_g_in + _r * np.cos(_a), y_g_in + _r * np.sin(_a), M, C_pix_hst, C_g_in,
                        C_params, xs_o, ys_o, x_hst, y_hst, resid_cov, g_mag_in, mag_hst, zp, max_mag_diff, zp_win=_zc,
                        mag_win=_mwin, g_count=_g_count_in))
            _n_win = int(((np.abs(final_mdf['mag_diff'].values - _zc) < min(max_mag_diff, _mwin))
                          & (final_mdf['s'].values < CHANCE_SIGMA_MAX) & _g_count_in[final_mdf['g'].values]).sum())   # 12-04: 2p_flagged not counted
            _lam, _fap = chance_significance(_n_win, _counts)
            print(f"  Chance-coincidence test: {_n_win} of {len(h_final)} matches within {CHANCE_SIGMA_MAX} sigma and {_mwin:.1f} mag of zp vs {_lam:.2f} expected by chance "
                  f"(shifted copies: median {np.median(_counts):.0f}, max {max(_counts)}) -> false-alarm P = {_fap:.2e}")
            if _implaus and _n_win < PLAUS_MAX_N:
                return dict(ok=False, n_win=_n_win, lam=_lam, fap=_fap,
                            reason=f'implausible plate solution (scale {_dsc * 1e6:+.0f} ppm, rot {_rot:+.3f} deg) with only {_n_win} significant matches — rejected.')
            if _fixes and _n_win < CHANCE_MIN_PAIRS:   # 12-05 fix 5
                return dict(ok=False, n_win=_n_win, lam=_lam, fap=_fap,
                            reason=f'only {_n_win} counted pairs in the chance window (< {CHANCE_MIN_PAIRS}) — rejected.')
            if _fap >= CHANCE_FA_PROB:
                return dict(ok=False, n_win=_n_win, lam=_lam, fap=_fap,
                            reason=f'match set not significant against chance ({_n_win} vs {_lam:.1f} expected, P={_fap:.2e}) — spurious solution rejected.')
            _counts_le = None
            if guess_affine is None and _search_px0 >= LOOK_ELSEWHERE_MIN_OFFSET_PX:   # 12-24 evening: lam of the widest search
                _counts_le = [_final_pass_count(
                    xh_in_g, yh_in_g, x_g_in + _sx, y_g_in + _sy, M, C_pix_hst, C_g_in,
                    C_params, xs_o, ys_o, x_hst, y_hst, resid_cov, g_mag_in, mag_hst, zp, max_mag_diff, zp_win=_zc,
                    mag_win=_mwin, g_count=_g_count_in) for _sx, _sy in look_elsewhere_shifts()]
            return dict(ok=True, cand=cand, A=A, B=B, C=C, D=D, xs_o=xs_o, ys_o=ys_o, xt_o=xt_o, yt_o=yt_o, M=M,
                        C_params=C_params, resid_cov=resid_cov, zp=zp, xh_in_g=xh_in_g, yh_in_g=yh_in_g,
                        final_mdf=final_mdf, all_mdf=all_mdf, h_final=h_final, g_final=g_final,
                        _lam=_lam, _fap=_fap, n_win=_n_win, counts=list(_counts), counts_le=_counts_le)


        _cands = [best] + list(best.get('_alternatives', []))[:_max_candidates() - 1]
        _cands = _cands + [c for c in _extra_seeds if c is not best]
        _results = []
        for _k, _cand in enumerate(_cands):
            if len(_cands) > 1:
                print(f"  --- candidate {_k + 1}/{len(_cands)}: q<{_cand['q']} m<{_cand['m']:.1f} ({_cand['n_match']} seeds) ---")
            _results.append(_evaluate(_cand))
        _good = [r for r in _results if r['ok']]
        # 12-28 BP3M_XMATCH_NEXT_TIER: all candidates of this tier refused -> the next tier, as when none was found; the
        # false-alarm probability is multiplied by the number of tiers whose candidates were judged
        while _mr_tier and not _good and guess_affine is None and _tier_at + 1 < len(_disc_tiers):
            _best2 = None
            for _tier_k in range(_tier_at + 1, len(_disc_tiers)):
                _tier_at = _tier_k
                _tier_name, _seed_mask, _hst_d, _stars_only = _disc_tiers[_tier_k]
                if int(_seed_mask.sum()) < 3 or _hst_d is None or len(_hst_d['x']) == 0:
                    continue
                print(f"  {_mr.TIER_ENV}=on: all candidates of [{used_tier}] refused -> trying 4P discovery [{_tier_name}]")
                _best2 = _run_4p_discovery(_hst_d, gaia_field, params, max_mag_diff, selection='evaluate', scale_sweep=scale_sweep,
                                           discovery_max_offset=discovery_max_offset, seed_quality_mask=_seed_mask, debug_verbose=True,
                                           sigma_rot_deg=sigma_rot_deg, sigma_scale=sigma_scale, mask_before_cap=_fixes, seed_radii=seed_radii)
                if _best2 is not None:
                    break
            if _best2 is None:
                break
            best, used_tier, _used_stars_only = _best2, _tier_name, _stars_only
            _n_tiers += 1
            _cands = [best] + list(best.get('_alternatives', []))[:_max_candidates() - 1]
            _res2 = []
            for _k, _cand in enumerate(_cands):
                print(f"  --- [{used_tier}] candidate {_k + 1}/{len(_cands)}: q<{_cand['q']} m<{_cand['m']:.1f} ({_cand['n_match']} seeds) ---")
                r = _evaluate(_cand)
                if r['ok']:
                    r['_fap'] = min(1.0, r['_fap'] * _n_tiers)
                    if not r['_fap'] < CHANCE_FA_PROB:
                        r = dict(ok=False, reason=f"not significant against chance after {_n_tiers} tiers (P={r['_fap']:.2e}) — spurious solution rejected.")
                _res2.append(r)
            _good = [r for r in _res2 if r['ok']]
            if _good:                   # else the first tier's refusals stay the reason that is recorded
                _results = _res2
                print(f"  {_mr.TIER_ENV}=on: accepted at tier {_n_tiers} of those judged [{used_tier}] (P x {_n_tiers})")
        if _anc is not None and _good:
            _agree = []
            for r in _good:
                _med, _frac = _jsat.anchor_agreement(r['A'], r['B'], r['C'], r['D'], r['xs_o'], r['ys_o'], r['xt_o'],
                                                     r['yt_o'], x_g_in, y_g_in, _anc['anchors'])
                r['_anc_med'], r['_anc_frac'] = _med, _frac
                if _med < _jsat.JWST_ANCHOR_TOL_PX and _frac >= _jsat.JWST_ANCHOR_MIN_FRAC:
                    _agree.append(r)
                else:
                    print(f"  Rejected: solution puts the {len(_anc['anchors'][0])} saturated-core anchors {_med:.1f} px "
                          f"(median) from their cores ({100 * _frac:.0f}% within {_jsat.JWST_ANCHOR_TOL_PX:g} px)")
            if not _agree:
                _results = [dict(reason=f"no solution agrees with the saturated-core anchors (header offset "
                                        f"{_anc['dx']:+.1f},{_anc['dy']:+.1f} px from {len(_anc['anchors'][0])} anchors)")]
            _good = _agree
        # header-provenance plausibility (2026-10-08): a solution farther from the header than its WCS label ever
        # shows in solid solutions (the scan window) must be highly significant; marginal far-off solutions in
        # sparse fields (archive census: 933 suspect 'successes', e.g. Gaia-tied headers at 2-6") are rejected.
        if _win_as and _good:
            _ps = float(params['pixel_scale'])
            def _off_as(r):
                return float(np.hypot(r['xt_o'] - r['xs_o'], r['yt_o'] - r['ys_o'])) * _ps
            # (an anchor-confirmed solution is exempt: the saturated cores measured where the header really is)
            _implaus = [r for r in _good if _off_as(r) > float(_win_as) and r['_fap'] > HEADER_PLAUS_FAP and _anc is None]
            if _implaus:
                for r in _implaus:
                    print(f"  Rejected: {_off_as(r):.2f}\" from a {params['wcsname'] or 'JWST'} header (window {_win_as}\") "
                          f"with only P={r['_fap']:.1e} against chance")
                _good = [r for r in _good if r not in _implaus]
                if not _good:
                    _results = [dict(reason=f"solution {_off_as(_implaus[0]):.2f}\" from a {params['wcsname'] or 'JWST'} header "
                                            f"(window {_win_as}\") and only P={_implaus[0]['_fap']:.1e} against chance — implausible")]
        # (anchor agreement is the stronger geometric confirmation: no triangle requirement then)
        if _PROTO and TRIANGLES and TRI_REQUIRE and _good and _n_trust is not None and _n_trust < TRI_MAX_TRUST and _anc is None:
            _c0 = np.array([params['x_cen'], params['y_cen']]); _s0 = float(params['initial_scale'])
            def _gc(r):
                return np.array([r['A'] * (_c0[0] - r['xs_o']) + r['B'] * (_c0[1] - r['ys_o']) + r['xt_o'],
                                 r['C'] * (_c0[0] - r['xs_o']) + r['D'] * (_c0[1] - r['ys_o']) + r['yt_o']])
            _tri_pts = [_c0 - _s0 * np.array([a, b]) for a, b, _n, _sp in _tri]
            _sup = [r for r in _good if any(np.hypot(*(_gc(r) - tp)) < TRI_AGREE_PX for tp in _tri_pts)]
            if _sup:
                # a geometrically confirmed solution exists: it wins over vote-only ones
                if len(_sup) < len(_good):
                    print(f"  Triangle check ({_n_trust} Gaia in the footprint): {len(_good) - len(_sup)} vote-only "
                          f"solution(s) dropped in favour of {len(_sup)} triangle-supported one(s)")
                _good = _sup
            else:
                # no triangle support: only very significant vote solutions survive (690-image test: genuine low-N
                # solutions had P <= 4e-14, the spurious 'suspects' P >= 1.7e-10)
                # ... or lie where the header provenance says it should (COSMOS 2026-10-09: genuine 3-5-match
                # solutions 0.1-0.7\" from GSC/HSC/Gaia-tied headers were dropped; the false locks sit 1.1-2.8\" out)
                _near = params.get('near_header_arcsec'); _ps = float(params['pixel_scale'])
                def _oa(r):
                    return float(np.hypot(r['xt_o'] - r['xs_o'], r['yt_o'] - r['ys_o'])) * _ps
                _strong = [r for r in _good if r['_fap'] <= TRI_STRONG_FAP or (_near is not None and _oa(r) <= _near)]
                if len(_strong) < len(_good):
                    print(f"  Triangle check ({_n_trust} Gaia in the footprint): no triangle support; "
                          f"{len(_good) - len(_strong)} vote-only solution(s) with P > {TRI_STRONG_FAP:.0e} and > "
                          f"{_near}\" from the header dropped")
                if not _strong:
                    _results = [dict(reason=f"no triangle-supported solution, no vote solution with P <= {TRI_STRONG_FAP:.0e} "
                                            f"and none within {_near}\" of the header ({_n_trust} Gaia in the footprint)")]
                _good = _strong
        if not _good:
            print(f"Finished {image_name}: {_results[0]['reason']}", file=original_stdout)
            LAST_REFUSAL[refusal_key(hst['flc'])] = {'search_px': _search_px0, 'reason': str(_results[0]['reason'])}
            return
        _pick = min(_good, key=lambda r: (r['_fap'], -r['n_win']))
        if len(_cands) > 1:
            print(f"  Candidate chosen: {_results.index(_pick) + 1}/{len(_cands)} ({_pick['n_win']} matches vs "
                  f"{_pick['_lam']:.1f} by chance, P={_pick['_fap']:.2e})")
        best = _pick['cand']
        A, B, C, D = _pick['A'], _pick['B'], _pick['C'], _pick['D']
        xs_o, ys_o, xt_o, yt_o = _pick['xs_o'], _pick['ys_o'], _pick['xt_o'], _pick['yt_o']
        M, C_params, resid_cov, zp = _pick['M'], _pick['C_params'], _pick['resid_cov'], _pick['zp']
        xh_in_g, yh_in_g = _pick['xh_in_g'], _pick['yh_in_g']
        final_mdf, all_mdf = _pick['final_mdf'], _pick['all_mdf']
        h_final, g_final = _pick['h_final'], _pick['g_final']
        _lam, _fap = _pick['_lam'], _pick['_fap']
        _glob = None
        if guess_affine is None and _search_px0 >= LOOK_ELSEWHERE_MIN_OFFSET_PX:   # 12-24: look-elsewhere form for the widest search
            _cle = _pick['counts_le']
            _glam, _gtr, _gfap = chance_significance_global(_pick['n_win'], _cle, _search_px0)
            _gfap = min(1.0, _gfap * _n_tiers)      # 12-28: x 1 unless a later tier was judged
            _glob = (_search_px0, _pick['n_win'], _glam, _gtr, _gfap, len(_cle), int(np.sum(_cle)), int(np.max(_cle)))
            print(f"  Chance test over the +-{_search_px0} px search: {_pick['n_win']} counted matches, lam = {_glam:.4f} "
                  f"((sum {int(np.sum(_cle))} of {len(_cle)} shifted-copy counts + 1) / {len(_cle)}; largest {int(np.max(_cle))}), "
                  f"{_gtr:.3g} trial offsets -> P_global = {_gfap:.2e}")

        # --- Save offset histogram plot for the chosen discovery tier ---
        _save_offset_histogram(best, image_name, hst['root'])

        # --- Build diagnostic dataframe ---
        diag_df = pd.DataFrame({
            'h_idx': all_mdf['h'], 'g_idx': all_mdf['g'],
            'x': x_g_in[all_mdf['g']], 'y': y_g_in[all_mdf['g']],
            'hx': xh_in_g[all_mdf['h']], 'hy': yh_in_g[all_mdf['h']],
            'ra': ra_in[all_mdf['g']], 'dec': dec_in[all_mdf['g']],
            'dx': all_mdf['dx'], 'dy': all_mdf['dy'],
            'sigma': all_mdf['s'], 'cxx': all_mdf['cxx'], 'cyy': all_mdf['cyy'],
            'mag': g_mag_in[all_mdf['g']], 'mag_hst': mag_hst[all_mdf['h']],
            'pmra': g_pmra_in[all_mdf['g']], 'pmdec': g_pmdec_in[all_mdf['g']],
            'hst_is_star': is_star[all_mdf['h'].values],
        })
        if g_color_in is not None:
            diag_df['color'] = g_color_in[diag_df['g_idx']]
        diag_df['color_hst'] = diag_df['mag'] - diag_df['mag_hst'] - zp

        final_match_keys = set(zip(h_final, g_final))
        is_m = diag_df.apply(lambda r: (int(r.h_idx), int(r.g_idx)) in final_match_keys, axis=1)
        if not np.any(is_m):
            print(f"Finished {image_name}: Final match filtering removed all stars.", file=original_stdout)
            return

        # --- Save outputs ---
        save_diagnostic_plots(hst['root'], image_name, diag_df[is_m], diag_df[~is_m])
        final_matches = diag_df[is_m].copy()

        output = Table()
        output['hst_index']      = _orig_row_idx[final_matches['h_idx'].values]
        output['hst_x_gdc']      = x_hst[final_matches['h_idx'].values]
        output['hst_y_gdc']      = y_hst[final_matches['h_idx'].values]
        output['hst_mag_gdc']    = mag_hst_gdc[final_matches['h_idx'].values]
        if mag_err_hst is not None:
            output['hst_mag_err_gdc']= mag_err_hst[final_matches['h_idx'].values]
        if mag_st_hst is not None:
            output['hst_mag_st_gdc'] = mag_st_hst[final_matches['h_idx'].values]
        if mag_ab_hst is not None:
            output['hst_mag_ab']     = mag_ab_hst[final_matches['h_idx'].values]
        if _is_jwst_img:      # d4k-jwst merge: JWST columns only (HST matched files unchanged)
            if mag_ab_gdc_hst is not None:
                output['hst_mag_ab_gdc'] = mag_ab_gdc_hst[final_matches['h_idx'].values]
            output['hst_mag_system']  = np.full(len(final_matches), mag_system)   # system of hst_mag_st_gdc
        output['gaia_source_id'] = gaia_df.iloc[in_field]['source_id'].to_numpy(dtype=np.int64)[final_matches['g_idx'].values]
        output['has_gaia_pms']   = has_gaia_pms[in_field][final_matches['g_idx'].values]
        output['gaia_ra_prop']   = ra_in[final_matches['g_idx'].values]
        output['gaia_dec_prop']  = dec_in[final_matches['g_idx'].values]
        output['gaia_gmag']      = g_mag_in[final_matches['g_idx'].values]
        # residual_mag uses the same calibrated magnitude that was used for ZP
        # estimation (mag_hst = mag_st_gdc when available, else mag_gdc).
        mag_hst_for_resid = mag_hst[final_matches['h_idx'].values]
        output['residual_mag']   = output['gaia_gmag'] - (mag_hst_for_resid + zp)
        output['residual_x']     = final_matches['dx'].values
        output['residual_y']     = final_matches['dy'].values
        output['residual_sigma'] = final_matches['sigma'].values
        output['hst_is_star']    = is_star[final_matches['h_idx'].values]
        # 12-03 (user): DR4 matched tables carry the q0 quality / blending class / C* / crowding of each Gaia star ({} on DR3)
        _gi = np.flatnonzero(np.asarray(in_field))[final_matches['g_idx'].values]
        for _c, _v in __import__('bp3m.gaia_quality', fromlist=['match_carry']).match_carry(
                gaia_df, _gi, what=f'{image_name} matched_gaia').items():
            output[_c] = _v
        output.write(os.path.join(hst['root'], "matched_gaia.csv"), format='ascii.csv', overwrite=True)

        ratio, rot = np.sqrt(A*D - B*C), np.degrees(np.arctan2(B-C, A+D))
        on_skew, off_skew = 0.5*(A-D), 0.5*(B+C)
        trans_out = Table()
        trans_out['parameter'] = ['A','B','C','D','xs_o','ys_o','xt_o','yt_o',
                                   'ratio','rot_deg','on_skew','off_skew','zp',
                                   'ra_cen','dec_cen','x_cen','y_cen','pixel_scale','orientat']
        trans_out['value'] = [A, B, C, D, xs_o, ys_o, xt_o, yt_o,
                               ratio, rot, on_skew, off_skew, zp,
                               params['ra_cen'], params['dec_cen'],
                               params['x_cen'], params['y_cen'],
                               params['pixel_scale'], params['orientat']]
        trans_out.add_row(['n_chance_expected', _lam]); trans_out.add_row(['chance_fa_prob', _fap])
        if _glob is not None:   # 12-24: only for a search of >= LOOK_ELSEWHERE_MIN_OFFSET_PX (other attempts: file unchanged)
            for _gk, _gv in zip(('chance_search_px', 'chance_n_win', 'chance_lam_global', 'chance_trials', 'chance_fa_prob_global',
                                    'chance_le_copies', 'chance_le_sum', 'chance_le_max'), _glob):
                trans_out.add_row([_gk, _gv])
        # scale prior centre used here (numeric only: read_transformation float()s every value)
        if _is_jwst_img:      # d4k-jwst merge: JWST rows only (HST transformation files unchanged)
            trans_out.add_row(['initial_scale', params['initial_scale']])
            trans_out.add_row(['initial_scale_header', params.get('initial_scale_header', params['initial_scale'])])
            # JWST saturated-star guards (numeric; NaN = not applicable)
            trans_out.add_row(['n_near_sat_dropped', float(_n_sat_drop)])
            trans_out.add_row(['n_sat_anchors', float(len(_anc['anchors'][0])) if _anc is not None else 0.0])
            trans_out.add_row(['sat_anchor_dx', _anc['dx'] if _anc is not None else float('nan')])
            trans_out.add_row(['sat_anchor_dy', _anc['dy'] if _anc is not None else float('nan')])
            trans_out.add_row(['sat_anchor_resid_px', float(_pick.get('_anc_med', float('nan')))])
            trans_out.add_row(['ab_minus_g', float(-np.median(final_matches['mag'].values - final_matches['mag_hst'].values))
                               if mag_system == 'AB' else float('nan')])
        trans_out.write(os.path.join(hst['root'], "transformation.csv"), format='ascii.csv', overwrite=True)
        print(f"Finished {image_name}: Found {len(final_matches)} matches in {time.time()-start_time:.2f}s.", file=original_stdout)

    except Exception as e:
        import traceback
        print(f"Finished {image_name}: Error - {e}", file=original_stdout)
        traceback.print_exc(file=original_stdout)
        if raise_errors:   # 12-04: the bp3m pipeline re-raises so a code error is never cached as "no matches"
            raise
    finally:
        try:
            if hasattr(sys.stdout, 'log'):
                sys.stdout.log.close()   # FileLogger never closed its handle
        except Exception:
            pass
        sys.stdout = original_stdout

def main():
    parser = argparse.ArgumentParser(description="Parallel Gaia-HST catalog cross-matcher with covariance weighting and magnitude rejection.")
    parser.add_argument("--target", required=True,
                        help="Target name (e.g. Fornax_dSph). Expects data in [data_dir]/[target]/Gaia and [data_dir]/[target]/HST")
    parser.add_argument("--data-dir", default="./data",
                        help="Root directory containing target data folders. Default: ./data")
    parser.add_argument("--threads", type=int, default=os.cpu_count(),
                        help="Number of parallel processing threads. Default: All available cores")
    parser.add_argument("--hst-pix-floor", type=float, default=0.01,
                        help="Minimum HST positional uncertainty (pixels) added in quadrature to reported errors. Default: 0.01")
    parser.add_argument("--min-matches", type=int, default=3,
                        help="Minimum number of seeds required for initial match. Default: 3")
    parser.add_argument("--zero-gaia-pm", action="store_true",
                        help="Set all Gaia PMs and Parallaxes to 0 with large default uncertainties. Useful for debugging.")
    parser.add_argument("--scale-sweep", action="store_true",
                        help="Enable simultaneous scale+offset sweep during 4P discovery (slower but more robust when pixel scale is uncertain).")
    parser.add_argument("--image", type=str, default=None,
                        help="Process only this image (by observation ID). Useful for debugging.")

    args = parser.parse_args()
    gaia_df = load_gaia_data(args.target, args.data_dir)
    if gaia_df is None: return

    hst_folders = find_hst_image_folders(args.target, args.data_dir)
    if args.image:
        hst_folders = [h for h in hst_folders if h['root'].split('/')[-1] == args.image]
        if not hst_folders:
            print(f"No image folder found for '{args.image}'"); return
    print(f"Found {len(hst_folders)} images. Processing with {args.threads} threads...")

    with ProcessPoolExecutor(max_workers=args.threads) as executor:
        futures = {executor.submit(process_single_image, hst, gaia_df, args.hst_pix_floor, args.min_matches, args.zero_gaia_pm, scale_sweep=args.scale_sweep,
                                   field_fill=(field_fill_from_table(gaia_df) if audit_fixes_on() else None)): hst for hst in hst_folders}
        for f in as_completed(futures):
            f.result()
    print("All tasks completed.")

    from .validator import validate_target
    print("\n--- Running cross-image validation ---")
    validate_target(args.target, args.data_dir)

if __name__ == "__main__": main()
