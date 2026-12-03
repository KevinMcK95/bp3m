"""
HST x ground-survey cross-match (Step 4d CFHT/UNIONS, Step 4e LSST), survey-free.

Unlike the DELVE step, both sides are already Gaia-aligned (HST via transformation.csv
from the Gaia cross-match; the ground detectors via their per-detector Gaia alignment),
so no affine discovery is needed. The match runs in the shared Gaia tangent frame in
three tiers per (HST image, ground detector) pair:

  1. ANCHOR — Gaia stars matched independently on both sides (5p and 2p) are trusted as
     correct. They calibrate a per-pair magnitude zeropoint (with a linear colour term
     when enough stars) and a residual relative offset (dxi, deta) after propagating
     each star from the ground epoch to the HST epoch with its own Gaia PM/parallax
     (field-typical fill for 2p stars).
  2. FAINT — HST detections without a Gaia match vs ground sources without a Gaia match.
     Ground positions are propagated to the HST epoch with the field-typical PM/parallax
     (parallax factors evaluated at BOTH epochs), the anchor offset applied, and pairs
     accepted within a k-sigma positional gate plus a magnitude gate through the anchor
     zeropoint.
  3. Output per HST image: matched_<label>.csv (anchor + faint rows), diagnostic plots,
     processing logs — mirroring the DELVE outputs. An xmatch_<label>_status.json sidecar
     caches success and failure, keyed on the catalogue's GDC_ID and the matched_gaia.csv md5.

Moved here unchanged from cross_match_cfht (2026-10-05) so CFHT and LSST share one
implementation; every file and column name is prefixed by the store's label, which for
CFHT reproduces the original names exactly.  The HST side uses the GDC-corrected pixel
frame; whether the flc_catalog x/y are already GDC-corrected is VERIFIED at runtime
against the known matched_gaia pairs rather than assumed.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from ground_to_gaia_xmatch.geometry import inverse_gnomonic
from ground_to_gaia_xmatch.match_table import read_transformation
from bp3m.astro_utils import (get_tele_position, get_parallax_factors,
                              field_typical_astrometry)

MAS_PER_DEG = 3.6e6
SIGMA_FILL_PM = 5.0          # mas/yr — unknown-PM scatter for faint sources


# ── HST side ─────────────────────────────────────────────────────────────────

def load_hst_image(img_dir: Path):
    """(catalog_df, matched_gaia_df, transform_dict, gdc_mode) for one image.

    catalog_df gains ra_al/dec_al through the HST transformation. gdc_mode
    records whether flc_catalog x/y needed the matched_gaia GDC offsets
    ('shifted') or matched directly ('direct') — verified empirically on the
    known Gaia pairs, never assumed.
    """
    from astropy.io import fits
    img_dir = Path(img_dir)
    name = img_dir.name
    t = read_transformation(__import__('bp3m.match_files', fromlist=['path']).path(img_dir, 'transformation'))
    mg = pd.read_csv(__import__('bp3m.match_files', fromlist=['path']).path(img_dir, 'matched'),
                     dtype={'gaia_source_id': str})
    with fits.open(img_dir / f'{name}_flc_catalog.fits') as h:
        # native-endian copies (numpy 2.x removed ndarray.newbyteorder)
        cat = pd.DataFrame({
            c: np.ascontiguousarray(h[1].data[c]).astype(
                h[1].data[c].dtype.newbyteorder('='), copy=False)
            for c in ('x', 'y', 'mag', 'mag_err', 'qfit', 'chi2', 'flux')})
        _cols = h[1].columns.names
        _xg = (np.asarray(h[1].data['x_gdc'], float), np.asarray(h[1].data['y_gdc'], float)) if {'x_gdc', 'y_gdc'} <= set(_cols) else None
    cat['hst_index'] = cat.index
    if _xg is not None:
        # 2026-11-12: base = the catalogue's OWN GDC-corrected positions (every detection).  The transformation was fitted to
        # matched_gaia's hst_x/y_gdc, which differ from the catalogue x/y_gdc by a smooth 0.1-0.5 px (two GDC versions); only that
        # SMALL difference is interpolated from the Gaia stars (linear inside their hull, nearest outside; median if < 4 stars).  The
        # old 'shifted' mode interpolated the FULL GDC offset (8-14 px median, tens of px at ACS chip corners) from 5-60 Gaia stars and
        # moved faint detections by up to ~1" (Reticulum II HST x Euclid, 11-12).
        cat['x_gdc_cat'], cat['y_gdc_cat'] = _xg
        _j = mg.merge(cat[['hst_index', 'x_gdc_cat', 'y_gdc_cat']], on='hst_index', how='inner')
        for axis, gcol in (('x', 'hst_x_gdc'), ('y', 'hst_y_gdc')):
            dv = (_j[gcol] - _j[f'{axis}_gdc_cat']).to_numpy(float)
            if len(_j) >= 4:
                from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
                pts = _j[['x_gdc_cat', 'y_gdc_cat']].to_numpy()
                q = cat[['x_gdc_cat', 'y_gdc_cat']].to_numpy()
                try:
                    v = LinearNDInterpolator(pts, dv)(q); v = np.where(np.isfinite(v), v, NearestNDInterpolator(pts, dv)(q))
                except Exception:
                    v = np.full(len(cat), np.nanmedian(dv))
            else:
                v = np.full(len(cat), np.nanmedian(dv) if len(dv) else 0.0)
            cat[f'{axis}_gdc'] = cat[f'{axis}_gdc_cat'] + v
    # Empirical GDC check: compare catalog (x,y) at matched hst_index rows
    # against matched_gaia (hst_x_gdc, hst_y_gdc).
    j = mg.merge(cat[['hst_index', 'x', 'y']], left_on='hst_index', right_on='hst_index', how='inner')
    ddx = j['hst_x_gdc'] - j['x']
    gdc_mode = 'catalogue_gdc' if _xg is not None else ('direct' if np.nanmedian(np.abs(ddx)) < 0.05 else 'shifted')
    if gdc_mode == 'shifted':
        # Interpolate the (smooth) GDC offset from the matched stars onto
        # every catalog detection — adequate for matching (GDC gradients are
        # smooth on 100-px scales); the joint solve later re-derives exact
        # positions through the standard loader.
        from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
        pts = j[['x', 'y']].to_numpy()
        for axis, gcol, rcol in (('x', 'hst_x_gdc', '_dx'),
                                 ('y', 'hst_y_gdc', '_dy')):
            dv = (j[gcol] - j[axis]).to_numpy()
            try:
                f = LinearNDInterpolator(pts, dv)
                v = f(cat[['x', 'y']].to_numpy())
                fn = NearestNDInterpolator(pts, dv)
                v = np.where(np.isfinite(v), v,
                             fn(cat[['x', 'y']].to_numpy()))
            except Exception:
                v = np.full(len(cat), np.nanmedian(dv))
            cat[rcol] = v
        cat['x_gdc'] = cat['x'] + cat['_dx']
        cat['y_gdc'] = cat['y'] + cat['_dy']
    elif gdc_mode == 'direct':
        cat['x_gdc'], cat['y_gdc'] = cat['x'], cat['y']

    # GaiaHub pseudo-image convention (verified empirically on Draco,
    # 1.6 mas median vs gaia_ra_prop): the transformation maps GDC px into
    # Gaia pseudo-image px; sky offsets are
    #   (xi, eta) = R(-orientat) @ diag(-1, +1) @ (XY_t - [x_cen, y_cen]) * ps
    # with pixel_scale stored in ARCSEC.
    ps = float(t.get('pixel_scale', 0.05)) * 1000.0
    M = np.array([[t['A'], t['B']], [t['C'], t['D']]])
    v = M @ np.vstack([(cat.x_gdc - t['xs_o']).to_numpy(),
                       (cat.y_gdc - t['ys_o']).to_numpy()])
    Xt, Yt = v[0] + t['xt_o'], v[1] + t['yt_o']
    a = -(Xt - t['x_cen']) * ps
    b = (Yt - t['y_cen']) * ps
    rot = np.radians(-float(t.get('orientat', 0.0)))
    xi_al = np.cos(rot) * a - np.sin(rot) * b
    eta_al = np.sin(rot) * a + np.cos(rot) * b
    cat['xi_al'], cat['eta_al'] = xi_al, eta_al
    cat['ra_al'], cat['dec_al'] = inverse_gnomonic(
        xi_al, eta_al, t['ra_cen'], t['dec_cen'])
    return cat, mg, t, gdc_mode


def _hst_frame_check(cat, mg, t):
    """Median |predicted - gaia| [mas] over the matched pairs — sanity that
    the transformation convention reproduces the Gaia positions."""
    j = mg.merge(cat[['hst_index', 'ra_al', 'dec_al']], on='hst_index')
    cosd = np.cos(np.radians(t['dec_cen']))
    d = np.hypot((j.ra_al - j.gaia_ra_prop) * cosd,
                 j.dec_al - j.gaia_dec_prop) * MAS_PER_DEG
    return float(np.nanmedian(d)), len(j)


# ── Matching via the shared gaia_cross_match machinery ──────────────────────
#
# Per (HST image, ground exposure): build an external-catalog DataFrame in the
# DELVE schema and call process_single_image_delve(label=<label>,
# out_suffix=f'_{unit}') — the SAME iterative 4p->6p relative-alignment
# fits, sigma-clipping, magnitude/colour diagnostics, 10-panel figure and
# processing log as the Gaia/DELVE cross-matches. Gaia-matched ground sources
# carry their own Gaia PM/plx (+errors); non-Gaia sources carry the
# field-typical fill with SIGMA_FILL_PM errors, so the match covariance
# widens with dt in the standard way. Ground positions are apparent at the
# ground epoch: the per-source parallax displacement at that epoch is subtracted
# (barycentric-ising them) so the machinery's plx*p(t_hst) term then models
# the parallax difference between BOTH epochs.

def build_ext_df(store, unit, dets, gaia_lookup, fill,
                 det_cache) -> "pd.DataFrame | None":
    """External-catalog rows (DELVE schema) for one exposure's detectors."""
    from astropy.time import Time
    L = store.label
    frames = []
    for det in dets:
        key = (int(unit), int(det))
        if key not in det_cache:
            try:
                det_cache[key] = store.load_detector(unit, det)
            except Exception:
                det_cache[key] = None
        if det_cache[key] is None:
            continue
        src, mg, t = det_cache[key]
        d = src[['ra_al', 'dec_al', 'mag', 'magerr', 'src_index', 'sig_mas']].copy()
        d = d.rename(columns={'ra_al': 'ra', 'dec_al': 'dec'})
        d['source_id'] = store.encode(unit, det, d.src_index.to_numpy())
        d[f'{L}_mjd'] = float(t['mjd'])
        # Gaia astrometry for the Gaia-matched sources
        if len(mg):
            d = d.merge(mg[['src_index', 'gaia_source_id']],
                        on='src_index', how='left')
            gm = mg[['src_index', 'gaia_source_id']].merge(
                gaia_lookup.rename(columns={'ra': 'gaia_ra',
                                            'dec': 'gaia_dec'}),
                on='gaia_source_id', how='left')
            d = d.merge(gm.drop(columns=['gaia_source_id']),
                        on='src_index', how='left')
        else:
            d['gaia_source_id'] = ''
            for c in ('pmra', 'pmdec', 'parallax', 'pmra_error',
                      'pmdec_error', 'parallax_error', 'bp_rp', 'gmag',
                      'rpmag', 'gaia_ra', 'gaia_dec'):
                d[c] = np.nan
        frames.append(d)
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    has_gaia = df['pmra'].notna()
    df['has_gaia'] = has_gaia
    df['pmra'] = df.pmra.fillna(fill['pmra'])
    df['pmdec'] = df.pmdec.fillna(fill['pmdec'])
    df['parallax'] = df.parallax.fillna(fill['plx'])
    df['pmra_error'] = df.get('pmra_error', pd.Series(np.nan, df.index)) \
        .fillna(SIGMA_FILL_PM)
    df['pmdec_error'] = df.get('pmdec_error', pd.Series(np.nan, df.index)) \
        .fillna(SIGMA_FILL_PM)
    df['parallax_error'] = df.get('parallax_error',
                                  pd.Series(np.nan, df.index)).fillna(1.0)
    df['ra_error'] = df.pop('sig_mas').to_numpy(float)
    df['dec_error'] = df['ra_error']
    df['ref_epoch'] = Time(df[f'{L}_mjd'].iloc[0], format='mjd').jyear
    # Barycentric-ise the apparent ground positions: subtract the parallax
    # displacement AT THE GROUND EPOCH (per-source plx).
    # observer: the store's own barycentric position when it has one (Euclid at L2, per exposure; 2026-11-12,
    # same convention as the JWST meta['tele_xyz']), else the Earth centre (ground sites: <= 4e-5 AU)
    _obs = (store.tele_xyz(unit) if hasattr(store, 'tele_xyz')
            else get_tele_position(Time(df[f'{L}_mjd'].iloc[0], format='mjd'), curr_id='earth'))
    p_ra, p_de = get_parallax_factors(df.ra.to_numpy(), df.dec.to_numpy(), _obs)
    cosd = np.cos(np.radians(df.dec.to_numpy()))
    df['ra'] = df.ra - df.parallax.to_numpy() * p_ra / MAS_PER_DEG / cosd
    df['dec'] = df.dec - df.parallax.to_numpy() * p_de / MAS_PER_DEG
    return df


def match_one_image(store, img_dir, units, gaia_lookup, fill, det_cache,
                    make_plots=True,
                    sigma_rot_deg=0.01, sigma_scale=1e-3, sigma_skew=1e-3,
                    discovery_max_offset=10, max_mag_diff=5.0,
                    init_resid_max=5.0):
    """Cross-match one HST image against each overlapping ground exposure via
    the shared single-image machinery; union the per-exposure tables into
    matched_<label>.csv."""
    from gaia_cross_match.cross_match_delve import process_single_image_delve
    L = store.label
    img_dir = Path(img_dir)
    name = img_dir.name
    hst = dict(root=str(img_dir), flc=str(img_dir / f'{name}_flc.fits'),
               catalog=str(img_dir / f'{name}_flc_catalog.fits'))
    # HST filter wavelength -> blue-minus-red colour ordering vs the ground band
    from astropy.io import fits as _fits
    _hdr = _fits.getheader(hst['flc'], 0)
    _filt = next((str(_hdr.get(k, '')) for k in ('FILTER', 'FILTER1', 'FILTER2')
                  if str(_hdr.get(k, '')).startswith('F')), 'F606W')
    import re as _re
    _lam_hst = float((_re.findall(r'F(\d+)', _filt) or ['606'])[0])
    mjd_hst = float(_hdr.get('EXPSTART', 0.0))

    def _colour(unit):
        lam_g, band = store.lam_nm(unit), store.band(unit)
        if _lam_hst < lam_g:
            return -1.0, f'HST {_filt} − {band}_{L.upper()}'
        return 1.0, f'{band}_{L.upper()} − HST {_filt}'
    # footprint selection (per-detector catalog bounding boxes)
    try:
        cat, hmg, ht, gdc_mode = load_hst_image(img_dir)
        chk_mas, n_chk = _hst_frame_check(cat, hmg, ht)
    except Exception as exc:
        return name, 0, 0, 0, 0, f'HST load failed: {exc}'
    if chk_mas > 60.0:
        return name, 0, 0, 0, 0, f'HST frame check failed ({chk_mas:.0f} mas)'
    h_ra_lo, h_ra_hi = cat.ra_al.min(), cat.ra_al.max()
    h_de_lo, h_de_hi = cat.dec_al.min(), cat.dec_al.max()
    pad = 30.0 / 3600.0
    n_total = 0
    parts = []
    diag_all, field_all = [], []
    _c_sign, _c_lbl = _colour(units.unit.iloc[0]) if len(units) else (1.0, '')
    for unit in units.unit.astype(np.int64):
        fp_key = ('fp', int(unit))
        if fp_key not in det_cache:
            try:
                det_cache[fp_key] = store.footprints(unit)
            except Exception:
                det_cache[fp_key] = None
        fp = det_cache[fp_key]
        if fp is None:
            continue
        hit = fp[(fp.ra_min - pad < h_ra_hi) & (fp.ra_max + pad > h_ra_lo)
                 & (fp.dec_min - pad < h_de_hi) & (fp.dec_max + pad > h_de_lo)]
        if not len(hit):
            continue
        ext_df = build_ext_df(store, unit, list(hit.det), gaia_lookup, fill, det_cache)
        if ext_df is None or not len(ext_df):
            continue
        _c_sign, _c_lbl = _colour(unit)
        # forced anchors: Gaia stars matched on BOTH sides
        _fp = None
        if len(hmg):
            _j = hmg[['hst_index', 'gaia_source_id']].merge(
                ext_df[['source_id', 'gaia_source_id']].dropna(),
                on='gaia_source_id')
            if len(_j):
                _fp = _j[['hst_index', 'source_id']].to_numpy()
        try:
            diag_ret = process_single_image_delve(
                hst, ext_df, label=L, mag_col='mag',
                out_suffix=f'_{unit}',
                sigma_rot_deg=sigma_rot_deg, sigma_scale=sigma_scale,
                sigma_skew=sigma_skew,
                discovery_max_offset=discovery_max_offset,
                max_mag_diff=max_mag_diff, init_resid_max=init_resid_max,
                gaia_cmd=True, color_hst_label=_c_lbl,
                color_hst_sign=_c_sign,
                make_plots=False, make_offset_plots=make_plots,
                return_diag=True,
                forced_pairs=_fp)
        except Exception as exc:
            parts.append((unit, None, str(exc)))
            continue
        if diag_ret is not None:
            dd, fdf = diag_ret
            dd = dd.assign(**{f'{L}_expnum': unit,
                              f'{L}_mjd': float(ext_df[f'{L}_mjd'].iloc[0])})
            diag_all.append(dd)
            if fdf is not None:
                field_all.append(fdf.assign(**{f'{L}_expnum': unit}))
        mcsv = img_dir / f'matched_{L}_{unit}.csv'
        if mcsv.exists():
            m = pd.read_csv(mcsv)
            m[f'{L}_expnum'] = unit
            _u, _d, _s = store.decode(m[f'{L}_source_id'].astype(np.int64).to_numpy())
            m[f'{L}_ext'] = _d
            m[f'{L}_src_index'] = _s
            m[f'{L}_mjd'] = float(ext_df[f'{L}_mjd'].iloc[0])
            # Gaia labels of the matched ground sources, keyed by (det, src_index): src_index restarts at 0 on
            # every detector, so a dict keyed by src_index alone handed the Gaia id of detector A's source k to
            # detector B's source k (gaia-model fix 2026-10-08, Ursa Minor; ported here at the euclid-integration
            # merge 11-12 -- the lsst-integration branch predates it).
            gaia_ids = {}
            for key in {(int(unit), int(e)) for e in m[f'{L}_ext']}:
                dc = det_cache.get(key)
                if dc is not None and len(dc[1]):
                    gaia_ids.update({(key[1], int(s_)): g for s_, g in
                                     zip(dc[1].src_index, dc[1].gaia_source_id)})
            m['gaia_source_id'] = [gaia_ids.get((int(e), int(i)), '')
                                   for e, i in zip(m[f'{L}_ext'], m[f'{L}_src_index'])]
            parts.append((unit, m, None))
            n_total += len(m)
        else:
            parts.append((unit, None, 'no matches'))
    good = [m for _, m, e in parts if m is not None]
    union = None
    n_gaia = n_faint = 0
    if good:
        union = pd.concat(good, ignore_index=True)
        union.to_csv(img_dir / f'matched_{L}.csv', index=False)
        _g = union.gaia_source_id.notna() & \
            (union.gaia_source_id.astype(str).str.len() > 3)
        n_gaia, n_faint = int(_g.sum()), int((~_g).sum())
    if make_plots and diag_all:
        try:
            _plot_union_diagnostics(
                store, img_dir, name, pd.concat(diag_all, ignore_index=True),
                pd.concat(field_all, ignore_index=True) if field_all else None,
                union, ht, hst_mjd=mjd_hst, gaia_lookup=gaia_lookup,
                det_cache=det_cache, color_label=_c_lbl, color_sign=_c_sign)
        except Exception as exc:
            import traceback; traceback.print_exc()
    errs = '; '.join(f'{e}:{err}' for e, m, err in parts if err)
    n_exp = sum(1 for _, m, e in parts if m is not None)
    return name, n_total, n_gaia, n_faint, n_exp, (errs or None)


def _cache_keys(img_dir, label='cfht'):
    """What a ground match of this image depends on: the distortion table behind the
    HST catalogue (GDC_ID / GDC_FILE) and the Gaia cross-match it is anchored to."""
    import hashlib
    from bp3m.pipeline.cross_match import catalog_gdc_id
    name = img_dir.name
    cat = img_dir / f'{name}_flc_catalog.fits'
    gdc_file = None
    try:
        from astropy.io import fits as _fits
        gdc_file = _fits.getheader(str(cat), 1).get('GDC_FILE')
    except Exception:
        pass
    mg = __import__('bp3m.match_files', fromlist=['path']).path(img_dir, 'matched')
    md5 = hashlib.md5(mg.read_bytes()).hexdigest() if mg.exists() else None
    # label_version 2 (2026-10-08): Gaia labels keyed by (det, src_index); the key name keeps the gaia-model
    # CFHT spelling ('cfht_label_version') so CFHT matches already redone on gaia-model stay cached
    return {'gdc_id': catalog_gdc_id(cat), 'matched_gaia_md5': md5, f'{label}_label_version': 2}, gdc_file


def _cache_status(label, img_dir, keys, gdc_file, store_key=None, single_pointing=True):
    """('skip'|'run', reason).  Success AND failure are cached in
    xmatch_<label>_status.json; either is redone when a key changes.  A legacy
    matched_<label>.csv (no sidecar) is reused unless its catalogue was re-corrected
    onto an OFFICIAL ACS/WFC table (it was then matched on VINTAGE_2005 positions)."""
    import json as _json
    if store_key is not None:
        keys = dict(keys, store=store_key)
    sp = img_dir / f'xmatch_{label}_status.json'
    if sp.exists():
        try:
            st = _json.loads(sp.read_text())
        except Exception:
            return 'run', 'unreadable status'
        old_keys = st.get('keys') or {}
        if f'{label}_exps_md5' not in old_keys and single_pointing:
            # status written before the per-image exposure key existed: the single-pointing inventory it used
            # is the current one (gaia-model 2026-10)
            keys = {k: v for k, v in keys.items() if k != f'{label}_exps_md5'}
        if old_keys != keys:
            return 'run', 'inputs changed'
        return 'skip', f"previously {st.get('status')}"
    if (img_dir / f'matched_{label}.csv').exists():
        # a legacy match (no sidecar) predates label_version 2 and carries wrong Gaia labels: redo it once
        return 'run', 'legacy match predates label_version 2'
    return 'run', 'never attempted'


def _write_status(label, img_dir, keys, n, err, store_key=None):
    import json as _json, datetime as _dt
    if store_key is not None:
        keys = dict(keys, store=store_key)
    (img_dir / f'xmatch_{label}_status.json').write_text(_json.dumps({
        'status': 'success' if n > 0 else 'failed', 'n_matched': int(n),
        'reason': err or '', 'keys': keys,
        'timestamp': _dt.datetime.now().isoformat(timespec='seconds')}, indent=2))


def _image_units(store, img_dir, units):
    """Coarse per-image gate (gaia-model 2026-10, generalised): the inventory exposures whose footprint could reach
    this HST image's centre (transformation.csv ra_cen / dec_cen) within store.half_deg.  Returns (subset, md5 of the
    sorted unit ids) -- the md5 is a cache key, so an image is rematched when its candidate list changes."""
    import hashlib
    t = read_transformation(__import__('bp3m.match_files', fromlist=['path']).path(img_dir, 'transformation'))
    ra_c, dec_c = float(t['ra_cen']), float(t['dec_cen'])
    sep = np.hypot((units.ra0 - ra_c) * np.cos(np.radians(dec_c)), units.dec0 - dec_c)
    sub = units[sep < store.half_deg + 0.1].reset_index(drop=True)
    ids = ','.join(str(e) for e in sorted(sub.unit.astype(np.int64)))
    return sub, hashlib.md5(ids.encode()).hexdigest()


def run_cross_match_ground(store, output_dir, field_name,
                           ra=None, dec=None, radius_deg=None, gaia_csv=None,
                           make_plots=True, force=False, store_key=None, pointings=None):
    """Driver: HST x ground cross-match for every PSF-fit image, via the shared
    gaia_cross_match single-image machinery (DELVE-parity outputs: per-exposure
    matched_<label>_<unit>.csv + 10-panel diagnostics + processing logs, plus a union
    matched_<label>.csv per image).  store_key (e.g. the LSST detector selection) joins
    the cache keys, so a changed store re-matches the field."""
    L = store.label
    t0 = time.time()
    field_dir = Path(output_dir) / field_name
    hst_root = field_dir / 'HST' / 'mastDownload' / 'HST'
    print(f'\nStep {store.step}: {store.title}  (store: {store.root})')
    if pointings is None:
        pointings = [(ra, dec, radius_deg, radius_deg)]
    inv = [store.inventory(p_ra, p_dec, max(p_sw, p_sh)) for p_ra, p_dec, p_sw, p_sh in pointings]
    units = (pd.concat(inv, ignore_index=True).sort_values('sep_deg' if 'sep_deg' in inv[0] else 'unit')
             .drop_duplicates('unit').reset_index(drop=True))
    if len(pointings) > 1:
        print(f'  inventory over {len(pointings)} pointings: ' + ', '.join(str(len(d)) for d in inv) + ' exposures each')
    if not len(units):
        print(f'  no {L.upper()} coverage for this field — skipping')
        return []
    print(f'  {len(units)} candidate {L.upper()} exposures')

    from bp3m.data_loader_flc import resolve_gaia_csvs
    if gaia_csv is not None:
        paths = ([Path(p) for p in gaia_csv]
                 if isinstance(gaia_csv, (list, tuple)) else [Path(gaia_csv)])
    else:
        paths, _ = resolve_gaia_csvs(field_dir)
    use = ('SOURCE_ID', 'source_id', 'ra', 'dec', 'pmra', 'pmdec',
           'parallax', 'bp_rp', 'gmag', 'rpmag',
           'pmra_error', 'pmdec_error', 'parallax_error', 'ref_epoch')
    gl = pd.concat([pd.read_csv(p, usecols=lambda c: c in use)
                    .rename(columns={'SOURCE_ID': 'source_id'})
                    for p in paths]).drop_duplicates('source_id')
    gl['gaia_source_id'] = gl['source_id'].astype(str)
    gl = gl.drop(columns=['source_id'])
    fill = field_typical_astrometry(gl.pmra.dropna(), gl.pmdec.dropna(),
                                    plx=gl.parallax.dropna())
    print(f"  2p/faint propagation fill: pm=({fill['pmra']:+.2f},"
          f"{fill['pmdec']:+.2f}) mas/yr  plx={fill['plx']:+.3f} mas")

    img_dirs = [d for d in sorted(hst_root.iterdir())
                if (__import__('bp3m.match_files', fromlist=['path']).path(d, 'matched')).exists()
                and (__import__('bp3m.match_files', fromlist=['path']).path(d, 'transformation')).exists()]
    todo, why = [], {}
    for d in img_dirs:
        keys, gfile = _cache_keys(d, L)
        d_units = units
        if getattr(store, 'half_deg', None) is not None and {'ra0', 'dec0'} <= set(units.columns):
            try:
                d_units, keys[f'{L}_exps_md5'] = _image_units(store, d, units)
            except Exception:
                d_units = units     # no usable centre: let the footprint test decide
        act, reason = (('run', 'forced') if force
                       else _cache_status(L, d, keys, gfile, store_key, single_pointing=len(pointings) == 1))
        if act == 'run':
            todo.append((d, keys, d_units)); why[reason] = why.get(reason, 0) + 1
    print(f'  {len(img_dirs)} images with Gaia xmatch, {len(todo)} to do'
          + (f"  ({', '.join(f'{v} {k}' for k, v in why.items())})" if why else ''))
    det_cache: dict = {}
    results = []
    for i, (d, keys, d_units) in enumerate(todo, 1):
        # clear old products so a failed retry cannot re-read stale per-exposure matches
        import re as _re                     # 11-15: this label's own tables only (see cross_match_direct.run_direct_match)
        _own = _re.compile(r'^matched_' + _re.escape(L) + r'(_\d+)?(_v\d+)?\.csv$')
        for _old in [f_ for f_ in d.glob(f'matched_{L}*.csv') if _own.match(f_.name)]:
            _old.unlink()
        nm, n, n_g, n_f, n_e, err = match_one_image(
            store, d, d_units, gl, fill, det_cache, make_plots=make_plots)
        _write_status(L, d, keys, n, err, store_key)
        status = (f'{n} matches ({n_g} Gaia, {n_f} faint) '
                  f'across {n_e} {L.upper()} exposures'
                  + (f'  [{err}]' if err else ''))
        print(f'  [{i:3d}/{len(todo)}] {nm}: {status}', flush=True)
        results.append((nm, n, err))
    n_ok = sum(1 for _, n, e in results if n > 0)
    print(f'  Step {store.step} done: {n_ok}/{len(todo)} images matched '
          f'({time.time()-t0:.0f}s)')
    if make_plots:
        try:
            make_validation_plots(L, output_dir, field_name)
        except Exception as exc:
            print(f'  {L.upper()} validation plots failed: {exc}')
    return results


def _plot_union_diagnostics(store, img_dir, name, diag, field, union, ht,
                            hst_mjd, gaia_lookup, det_cache,
                            color_label, color_sign):
    """One figure per HST image concatenating ALL exposures — the SAME
    10-panel figure as the DELVE/Gaia cross-matches (shared plot function),
    with the ground panel substitutions: sky-offset field map, 5p Gaia +
    2p Gaia+ground PM VPD, Gaia CMD, HST-depth HSTxground CMD, and the
    ground-HST vs Gaia G-RP colour-colour."""
    from gaia_cross_match.cross_match_delve import _save_diagnostic_plots_delve
    L = store.label
    m = diag[diag.is_matched]
    r = diag[~diag.is_matched]
    # 2p Gaia+ground PM estimates from the union table
    pm2p = None
    if union is not None and len(union):
        u = union[union.gaia_source_id.notna()].copy()
        u['gaia_source_id'] = u.gaia_source_id.astype(str)
        gl = gaia_lookup.rename(columns={'ra': 'gaia_ra', 'dec': 'gaia_dec'})
        j = u.merge(gl, on='gaia_source_id', how='left', suffixes=('', '_gl'))
        j2 = j[j.pmra.isna() & j.gaia_ra.notna()]
        if len(j2):
            from astropy.time import Time
            cosd = np.cos(np.radians(ht['dec_cen']))
            from bp3m.gaia_release import ref_epochs as _ref_epochs
            # 12-03: the Gaia row's own reference epoch (DR4 2017.5), not a hard-coded 2016.0 (diagnostic 2p PM panel)
            dt = Time(j2[f'{L}_mjd'].to_numpy(), format='mjd').jyear - _ref_epochs(j2)
            ok = np.abs(dt) > 0.5
            pm2p = pd.DataFrame({
                'pmra': ((j2[f'{L}_ra_prop'] - j2.gaia_ra) * cosd * 3.6e6
                         / np.where(ok, dt, np.nan)),
                'pmdec': ((j2[f'{L}_dec_prop'] - j2.gaia_dec) * 3.6e6
                          / np.where(ok, dt, np.nan))}).dropna()
    _save_diagnostic_plots_delve(
        str(img_dir), f'{name} (all exposures)', m, r,
        delve_field_df=field, label=L, out_suffix='',
        gaia_cmd=True, color_hst_label=color_label,
        color_hst_sign=color_sign,
        sky_center=(ht['ra_cen'], ht['dec_cen']),
        pm2p_df=pm2p, cmd2_hst_axis=True)


def make_validation_plots(label, output_dir, field_name):
    """Field-level deep-CMD validation figures for the HST x ground match —
    the analogues of plots_validate_delve_{cmds,cc}.png, produced by the same
    validator plotting code:
        plots_validate_<label>_cmds.png — all pairwise HST+ground CMDs
        plots_validate_<label>_cc.png   — all colour-colour triplets
    Uses per-image HST st magnitudes and the union of matched_<label> tables,
    so the CMDs reach the full (fainter-than-Gaia) match depth."""
    from gaia_cross_match.validator import _plot_delve_photometry
    from bp3m.data_loader_ground import collect_ground_matches
    field_dir = Path(output_dir) / field_name
    matches = collect_ground_matches(field_dir, label)
    if not len(matches):
        print(f'  no matched_{label} tables — skipping {label.upper()} validation plots')
        return
    summ = pd.read_csv(field_dir / 'HST' /
                       'image_transformation_summaries.csv',
                       usecols=['image_name', 'filter', 'instrument'])
    fmap = dict(zip(summ.image_name, summ['filter'] + '/'
                    + summ.instrument))
    cat = pd.DataFrame({
        'gaia_source_id': pd.to_numeric(matches.gaia_source_id,
                                        errors='coerce'),
        'delve_source_id': matches[f'{label}_source_id'],
        'delve_rmag': matches[f'{label}_rmag'],
        'filter_camera': matches.hst_image.map(fmap).fillna('UNK/UNK'),
        'n_trustworthy': 1,
        'mag_norm_wmean': matches.get('hst_mag_st_gdc',
                                      matches.get('hst_mag_gdc')),
    })
    n_filters = cat.filter_camera.str.split('/').str[0].nunique()
    _plot_delve_photometry(cat, None, str(Path(output_dir)), field_name,
                           n_filters, label=label)
    print(f'  {label.upper()} validation figures: plots_validate_{label}_cmds/cc.png '
          f'({len(cat)} match rows, {n_filters} HST filters)')


__all__ = ['run_cross_match_ground', 'match_one_image', 'build_ext_df',
           'load_hst_image', 'make_validation_plots']
