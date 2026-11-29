"""
Direct HST x pre-aligned-survey cross-match (2026-11-12, Euclid).

Why: the DELVE-style per-(HST image, exposure) matcher (cross_match_ground.match_one_image -> process_single_image_delve) searches
for an offset; in the deepest HST catalogues against Euclid VIS it locked onto false peaks (Reticulum II: 189 / 884 image-exposure
pairs with median match residual 8-14 px, 52 % of the match rows; good pairs 0.6 px), and the bad pairs percolated the faint-star
linking.  Both sides here are ALREADY tied to Gaia to a few mas (HST: transformation.csv; Euclid: the exposure-level affine of
EuclidStore.prepare_field), so no offset search is needed:

  HST detection: catalogue x/y -> GDC -> transformation -> (ra_al, dec_al) at the HST epoch (cross_match_ground.load_hst_image).
  Euclid detection: aligned position at the Euclid epoch made barycentric and carried with the Gaia 5D solution (Gaia-matched) or the
    field-typical fill PM / parallax (others) by cross_match_ground.build_ext_df; propagated here to the HST epoch for the Earth
    observer (HST) with the same parallax factors as the solver.
  Match: mutual nearest neighbours within MATCH_RADIUS_AS, one-to-one; a pair is rejected when HST (matched_gaia) and Euclid
    (EuclidStore matched_gaia) give DIFFERENT Gaia ids.

Outputs per HST image: matched_<label>.csv in the schema the loaders read (hst_index, hst_x_gdc, hst_y_gdc, hst_mag_st_gdc,
hst_mag_ab, <L>_source_id, <L>_ra_prop / <L>_dec_prop / <L>_ra_hst_epoch / <L>_dec_hst_epoch, <L>_rmag, residual_x / residual_y
[HST px, along RA* / Dec], residual_sigma, <L>_expnum, <L>_ext, <L>_src_index, <L>_mjd, gaia_source_id, match_method='direct') and
xmatch_<label>_status.json (keys incl. match_method / radius).  A previous matched_<label>*.csv is moved to *_v1.csv once (kept).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.time import Time

from bp3m.astro_utils import get_tele_position, get_parallax_factors
from bp3m.pipeline.cross_match_ground import load_hst_image, build_ext_df, _hst_frame_check, MAS_PER_DEG
from ground_to_gaia_xmatch.geometry import gnomonic

MATCH_RADIUS_AS = 0.12
MATCH_VERSION = 2            # 2: match in the HST GDC pixel frame (user 11-12), catalogue x_gdc as stored


def _hst_extra_columns(img_dir: Path, idx):
    from astropy.io import fits
    name = img_dir.name
    with fits.open(img_dir / f'{name}_flc_catalog.fits') as h:
        d = h[1].data; cols = d.columns.names
        g = lambda c: (np.asarray(d[c])[idx] if c in cols else np.full(len(idx), np.nan))
        return dict(hst_mag_st_gdc=g('mag_st_gdc'), hst_mag_ab=g('mag_ab'), hst_mag_gdc=g('mag_gdc'), hst_mag_err_gdc=g('mag_err_gdc'),
                    hst_is_star=g('is_star_candidate'))


def sky_to_gdc_px(ra, dec, t):
    """Inverse of the image transformation (cross_match_ground.load_hst_image convention): sky -> the image's GDC pixel frame.
    (xi, eta) = R(-orientat) diag(-1, +1) (XY_t - [x_cen, y_cen]) ps;  XY_t = M (x_gdc - xs_o) + xt_o."""
    ps = float(t.get('pixel_scale', 0.05)) * 1000.0
    xi, eta = gnomonic(np.asarray(ra, float), np.asarray(dec, float), float(t['ra_cen']), float(t['dec_cen']))
    rot = np.radians(-float(t.get('orientat', 0.0)))
    aa = np.cos(rot) * xi + np.sin(rot) * eta; bb = -np.sin(rot) * xi + np.cos(rot) * eta
    Xt = float(t['x_cen']) - aa / ps; Yt = float(t['y_cen']) + bb / ps
    M = np.array([[t['A'], t['B']], [t['C'], t['D']]], float)
    v = np.linalg.solve(M, np.vstack([Xt - float(t['xt_o']), Yt - float(t['yt_o'])]))
    return v[0] + float(t['xs_o']), v[1] + float(t['ys_o']), ps


def match_image_direct(store, img_dir, units, gaia_lookup, fill, det_cache, radius_as=MATCH_RADIUS_AS):
    """Match in the HST image's GDC PIXEL frame (user 11-12: never in RA / Dec): the external detections, propagated to the HST epoch
    (Earth observer), are projected through the image's own transformation; HST detections are the catalogue's x_gdc / y_gdc as stored."""
    from astropy.io import fits
    from bp3m.pipeline.cross_match_ground import read_transformation
    from bp3m.pipeline.ground_stores import _is_num
    L = store.label; img_dir = Path(img_dir); name = img_dir.name
    t = {k: (float(v) if _is_num(v) else v) for k, v in read_transformation(__import__('bp3m.match_files', fromlist=['path']).path(img_dir, 'transformation')).items()}
    with fits.open(img_dir / f'{name}_flc_catalog.fits') as h:
        d = h[1].data
        hx = np.asarray(d['x_gdc'], float); hy = np.asarray(d['y_gdc'], float)
    mg = pd.read_csv(__import__('bp3m.match_files', fromlist=['path']).path(img_dir, 'matched'), dtype={'gaia_source_id': str})
    if os.environ.get('BP3M_GAIA_MAGGATE', '') == '1' or os.environ.get('BP3M_GAIA_POSGATE', '') == '1':   # 11-18 opt-in GaiaHub-pair gates (gaia_pair_gate)
        from bp3m.pipeline import gaia_pair_gate as _gpg
        mg, _img_ok = _gpg.gated_match(img_dir, mg)
        if not _img_ok:
            mg = mg.iloc[0:0]
    # frame check: Gaia (the xmatch's own propagated positions) projected -> must land on matched_gaia hst_x/y_gdc
    gx, gy, ps_mas = sky_to_gdc_px(mg.gaia_ra_prop, mg.gaia_dec_prop, t)
    chk = float(np.median(np.hypot(gx - mg.hst_x_gdc, gy - mg.hst_y_gdc))) * ps_mas if len(mg) else np.nan
    if not np.isfinite(chk) or chk > 60.0:
        return None, f'HST frame check failed ({chk:.0f} mas)'
    mjd_hst = float(fits.getheader(img_dir / f'{name}_flc.fits', 0).get('EXPSTART'))
    t_hst = Time(mjd_hst, format='mjd'); tele = get_tele_position(t_hst, curr_id='earth')
    from scipy.spatial import cKDTree
    ok_h = np.isfinite(hx) & np.isfinite(hy); hidx = np.where(ok_h)[0]
    th = cKDTree(np.c_[hx[ok_h], hy[ok_h]])
    hgid = dict(zip(mg.hst_index.astype(int), mg.gaia_source_id.astype(str)))
    # footprint pre-selection on the sky (bookkeeping only): the HST detections' sky box through the transformation
    from ground_to_gaia_xmatch.geometry import inverse_gnomonic
    rad_px = radius_as * 1000.0 / ps_mas
    pad = 30.0 / 3600.0
    cat_sky = load_hst_image(img_dir)[0]
    lo_r, hi_r, lo_d, hi_d = cat_sky.ra_al.min(), cat_sky.ra_al.max(), cat_sky.dec_al.min(), cat_sky.dec_al.max()
    parts = []
    for unit in units.unit.astype(np.int64):
        fpk = ('fp', int(unit))
        if fpk not in det_cache:
            det_cache[fpk] = store.footprints(unit)
        fp = det_cache[fpk]
        hit = fp[(fp.ra_min - pad < hi_r) & (fp.ra_max + pad > lo_r) & (fp.dec_min - pad < hi_d) & (fp.dec_max + pad > lo_d)]
        if not len(hit):
            continue
        E = build_ext_df(store, unit, list(hit.det), gaia_lookup, fill, det_cache)
        if E is None or not len(E):
            continue
        dt = (t_hst.jyear - Time(E[f'{L}_mjd'].iloc[0], format='mjd').jyear)
        cosd = np.cos(np.radians(E.dec.to_numpy()))
        p_ra, p_de = get_parallax_factors(E.ra.to_numpy(), E.dec.to_numpy(), tele)
        ra_p = E.ra.to_numpy() + (E.pmra.to_numpy() * dt + E.parallax.to_numpy() * p_ra) / MAS_PER_DEG / cosd
        de_p = E.dec.to_numpy() + (E.pmdec.to_numpy() * dt + E.parallax.to_numpy() * p_de) / MAS_PER_DEG
        ex, ey, _ = sky_to_gdc_px(ra_p, de_p, t)
        te = cKDTree(np.c_[ex, ey])
        d1, j1 = te.query(np.c_[hx[ok_h], hy[ok_h]], distance_upper_bound=rad_px)      # HST -> Euclid
        d2, j2 = th.query(np.c_[ex, ey], distance_upper_bound=rad_px)                  # Euclid -> HST
        okm = np.isfinite(d1)
        hl = np.where(okm)[0]; ej = j1[okm]
        mutual = j2[ej] == hl
        hl, ej = hl[mutual], ej[mutual]
        if not len(hl):
            continue
        hi = hidx[hl]
        egid = E.gaia_source_id.fillna('').astype(str).replace({'nan': '', 'None': ''}).to_numpy()[ej]
        hg = np.array([hgid.get(int(i), '') for i in hi])
        eg_ok = np.array([len(a) > 3 for a in egid], bool); hg_ok = np.array([len(a) > 3 for a in hg], bool)
        conflict = eg_ok & hg_ok & (egid != hg)
        hi, ej, egid, hg = hi[~conflict], ej[~conflict], egid[~conflict], hg[~conflict]
        gid = np.where([len(a) > 3 for a in egid], egid, np.where([len(a) > 3 for a in hg], hg, ''))
        rx, ry = hx[hi] - ex[ej], hy[hi] - ey[ej]                                     # HST px
        sig_e = E.ra_error.to_numpy()[ej] / ps_mas
        s_pm = np.hypot(E.pmra_error.to_numpy()[ej], E.pmdec_error.to_numpy()[ej]) / np.sqrt(2) * abs(dt) / ps_mas
        res_sig = np.hypot(rx, ry) / np.sqrt(sig_e ** 2 + s_pm ** 2 + 0.5 ** 2)
        u_, d_, s_ = store.decode(E.source_id.astype(np.int64).to_numpy()[ej])
        m = pd.DataFrame({'hst_index': hi, 'hst_x_gdc': hx[hi], 'hst_y_gdc': hy[hi],
                          f'{L}_source_id': E.source_id.astype(np.int64).to_numpy()[ej],
                          f'{L}_ra_prop': ra_p[ej], f'{L}_dec_prop': de_p[ej], f'{L}_ra_hst_epoch': ra_p[ej], f'{L}_dec_hst_epoch': de_p[ej],
                          f'{L}_x_hst': ex[ej], f'{L}_y_hst': ey[ej], f'{L}_rmag': E.mag.to_numpy()[ej],
                          'residual_x': rx, 'residual_y': ry, 'residual_sigma': res_sig,
                          f'{L}_expnum': u_, f'{L}_ext': d_, f'{L}_src_index': s_, f'{L}_mjd': float(E[f'{L}_mjd'].iloc[0]),
                          'gaia_source_id': gid, 'match_method': 'direct_gdc_px', 'frame_check_mas': chk})
        parts.append(m)
    if not parts:
        return None, 'no matches'
    M = pd.concat(parts, ignore_index=True)
    for k, v in _hst_extra_columns(img_dir, M.hst_index.to_numpy(int)).items():
        M[k] = v
    return M, None


def run_direct_match(store, output_dir, field_name, gaia_csv=None, radius_as=MATCH_RADIUS_AS, images=None):
    from bp3m.data_loader_flc import resolve_gaia_csvs
    from bp3m.pipeline.cross_match_ground import field_typical_astrometry
    L = store.label; t0 = time.time()
    field_dir = Path(output_dir) / field_name; hst_root = field_dir / 'HST' / 'mastDownload' / 'HST'
    paths = ([Path(p) for p in gaia_csv] if isinstance(gaia_csv, (list, tuple)) else [Path(gaia_csv)]) if gaia_csv else resolve_gaia_csvs(field_dir)[0]
    use = ('SOURCE_ID', 'source_id', 'ra', 'dec', 'pmra', 'pmdec', 'parallax', 'bp_rp', 'gmag', 'rpmag', 'pmra_error', 'pmdec_error', 'parallax_error')
    gl = pd.concat([pd.read_csv(p, usecols=lambda c: c in use).rename(columns={'SOURCE_ID': 'source_id'}) for p in paths]).drop_duplicates('source_id')
    gl['gaia_source_id'] = gl.source_id.astype(str); gl = gl.drop(columns=['source_id'])
    fill = field_typical_astrometry(gl.pmra.dropna(), gl.pmdec.dropna(), plx=gl.parallax.dropna())
    units = store.inventory(*_field_centre(field_dir), 5.0)
    img_dirs = [d for d in sorted(hst_root.iterdir()) if (__import__('bp3m.match_files', fromlist=['path']).path(d, 'matched')).exists() and (__import__('bp3m.match_files', fromlist=['path']).path(d, 'transformation')).exists()
                and (images is None or d.name in images)]
    det_cache = {}; res = []
    # 11-17 (src_1117_eanchor, user: "I want the HST images to be recovered through comparisons with Euclid"), opt-in
    # BP3M_EUCLID_ANCHOR=1: every selected image with a catalogue is classified and Euclid-anchored first (bp3m.pipeline.euclid_anchor);
    # Gaia-failed images (euclid_recovered) and images whose Gaia frame Euclid rejects (euclid_rescued) are matched through their
    # Euclid anchor; every 'gaia' image takes the unchanged match_image_direct below.  Off: this block is skipped.
    _ea_cls = None
    if os.environ.get('BP3M_EUCLID_ANCHOR', '') == '1':
        from bp3m.pipeline import euclid_anchor as _ea
        _sel_p = hst_root.parent.parent / f'{field_name}_selected_obsids.json'
        if not _sel_p.exists():
            raise FileNotFoundError(f'BP3M_EUCLID_ANCHOR=1: {_sel_p} missing (the run selection defines the images to anchor; no fallback)')
        _sel = set(map(str, json.loads(_sel_p.read_text())))
        _anc_dirs = [d for d in sorted(hst_root.iterdir()) if d.name in _sel and (images is None or d.name in images)
                     and (d / f'{d.name}_flc_catalog.fits').exists() and (d / f'{d.name}_flc.fits').exists()]
        print(f'Euclid anchor stage (BP3M_EUCLID_ANCHOR=1): {len(_anc_dirs)} selected HST images with catalogues', flush=True)
        _ea_R, _ea_anchored = _ea.anchor_field(store, field_dir, _anc_dirs, units, paths, fill, det_cache, out_dir=field_dir)
        _ea_cls = dict(zip(_ea_R.image, _ea_R['class']))
        img_dirs = [d for d in _anc_dirs if _ea_cls.get(d.name) in _ea.CLASSES]
    # 11-18 (src_1118_classmatch, coordinator-approved for COSMOS), opt-in BP3M_EUCLID_CLASSMATCH=1: the Gaia-frame images are matched
    # class-aware too (galaxies at zero PM instead of the field-typical star PM; point-like non-Gaia with the widened radius; likely
    # cosmic rays counted and excluded; per-row class audit columns).  Off: match_image_direct exactly as before.
    _cm_on = os.environ.get('BP3M_EUCLID_CLASSMATCH', '') == '1'
    if _cm_on:
        from bp3m.pipeline import euclid_anchor as _ea
        _cm_G = _ea.load_gaia(paths)
        print(f'Class-aware match (BP3M_EUCLID_CLASSMATCH=1): galaxies zero PM, point-like radius hypot({radius_as}", {_ea.pm_tol():g} mas/yr |dt|)', flush=True)
    print(f'Direct HST x {L.upper()} match: {len(img_dirs)} HST images, {len(units)} {L} exposures, radius {radius_as}"', flush=True)
    for i, d in enumerate(img_dirs, 1):
        if _ea_cls is not None and _ea_cls[d.name] != 'gaia':
            _t, _MG, _cl, _inf = _ea_anchored[d.name]
            _fg, _fe = _inf.get('fit_gaia') or {}, _inf.get('fit_ext') or {}
            _chk = _fg.get('med_mas') if (_fg.get('n') or 0) >= 3 else _fe.get('med_mas')
            M, err, _cm_st = _ea.match_image_anchored(store, d, units, gl, fill, det_cache, _t, _MG, _cl, _chk, radius_as)
        elif _cm_on:
            M, err, _cm_st = _ea.match_image_gaiaframe(store, d, units, gl, fill, det_cache, _cm_G, radius_as)
        else:
            M, err = match_image_direct(store, d, units, gl, fill, det_cache, radius_as)
        # 11-15 23:20: ONLY this label's own tables.  The old prefix glob matched_{L}*.csv also caught other tags sharing the prefix
        # (label euclid_t11 matched matched_euclid_t11m*.csv; the untagged label euclid matched every tagged table) and renamed /
        # deleted them: Hor II, Pic I, Col I lost matched_euclid_t11m.csv to a later tag-t11 match tonight.
        import re as _re
        _own = _re.compile(r'^matched_' + _re.escape(L) + r'(_\d+)?(_v\d+)?\.csv$')
        for old in [f_ for f_ in d.glob(f'matched_{L}*.csv') if _own.match(f_.name)]:
            if not old.name.endswith('_v1.csv'):
                v1 = old.with_name(old.stem + '_v1.csv')
                if not v1.exists():
                    old.rename(v1)
                else:
                    old.unlink()
        n = 0 if M is None else len(M)
        if M is not None:
            M.to_csv(d / f'matched_{L}.csv', index=False)
        _keys = {'match_method': 'direct_gdc_px', 'match_version': MATCH_VERSION, 'radius_as': radius_as}
        if _ea_cls is not None:
            _keys['anchor_class'] = _ea_cls[d.name]
            if _ea_cls[d.name] != 'gaia':
                _keys.update(match_method='euclid_anchor_gdc_px', pm_tol_masyr=_ea.pm_tol())
        if _cm_on and (_ea_cls is None or _ea_cls[d.name] == 'gaia'):
            _keys.update(match_method='classmatch_gdc_px', pm_tol_masyr=_ea.pm_tol())
        if _cm_on or (_ea_cls is not None and _ea_cls[d.name] != 'gaia'):
            _keys['class_stats'] = _cm_st
        (d / f'xmatch_{L}_status.json').write_text(json.dumps({'status': 'success' if n else 'failed', 'n_matched': n, 'reason': err or '',
                                                              'keys': _keys},
                                                             indent=2))
        ng = 0 if M is None else int((M.gaia_source_id.astype(str).str.len() > 3).sum())
        print(f'  [{i:3d}/{len(img_dirs)}] {d.name}: {n} matches ({ng} Gaia)' + (f'  [{err}]' if err else '')
              + (f'  [{_ea_cls[d.name]}]' if _ea_cls is not None and _ea_cls[d.name] != 'gaia' else '')
              + (f"  [classes gaia/ext/pt {_cm_st.get('n_rows_gaia', 0)}/{_cm_st.get('n_rows_ext', 0)}/{_cm_st.get('n_rows_pt', 0)}, confused "
                 f"{_cm_st.get('n_confused_gaia', 0)}/{_cm_st.get('n_confused_ext', 0)}/{_cm_st.get('n_confused_pt', 0)}, likely-CR Euclid detections "
                 f"excluded within r0 of an HST detection {_cm_st.get('n_cr_near_hst', 0)}]"
                 if (_cm_on or (_ea_cls is not None and _ea_cls[d.name] != 'gaia')) else ''), flush=True)
        res.append((d.name, n, err))
    # 11-18 (src_1118_ev2, user), opt-in BP3M_EUCLID_MAGGATE=1 with the class-aware match: photometric-consistency GATE on every
    # (image, HST detection) pair (bp3m.pipeline.euclid_maggate; never in the likelihood).  Off: skipped.
    if _cm_on and os.environ.get('BP3M_EUCLID_MAGGATE', '') == '1':
        from bp3m.pipeline import euclid_maggate as _mg
        _mg.gate_v1_tables(hst_root, L, store.root, [r_[0] for r_ in res if r_[1]], log=lambda m_: print(m_, flush=True))
    print(f'  direct match done ({time.time() - t0:.0f}s)', flush=True)
    return res


def _field_centre(field_dir):
    import re
    cmd = (Path(field_dir) / 'bp3m_command.txt').read_text()
    m = re.findall(r'--ra ([-\d.]+) --dec ([-\d.]+)', cmd)[-1]
    return float(m[0]), float(m[1])


__all__ = ['run_direct_match', 'match_image_direct', 'MATCH_RADIUS_AS']
