"""Per-image GDC residual (label) table written by the individual-image fit (user 2026-10-01).

hst_dist_corr/ml/extract_labels.py used to rebuild this table for every image in a second pass,
re-opening the FLC (all SCI headers), the pypass catalogue, detections.npz,
stellar_astrometry.csv and image_transformations.csv over NFS (M31 alone stalled the file server).
The indv fit has all of it at hand, so it now writes the same rows to
<indv dir>/gdc_labels.csv.gz and the label build becomes a concatenation.

Rows/columns reproduce extract_labels.one_image (same 0.75 px catalogue match, same names), with
two differences: ALL Gaia stars are kept (column is_5p marks the 5-parameter ones the label build
used), and the image's jitter summary (jitter_summary.json, written at download) is flattened into
jif_* / jit_* columns.  Hold-out flags are left to the label build (they depend on holdouts.json).

Learned GDC correction provenance (user 2026-10-01): when the fit ran with a pos_corr_model the
residuals dx_gdc/dy_gdc are measured AFTER that correction.  Every row carries the model spec
(gdc_corr_model, '' when none) and the per-detection bias the loader subtracted
(gdc_corr_bx/by, GDC px; corrected = x_gdc - bias), so a later training round can learn either a
residual on top of the applied model or a fresh correction relative to the official GDC by adding
the bias back.  pos_corr_table (the older binned tables) is recorded by spec only.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

LABEL_FILE = 'gdc_labels.csv.gz'
HDR_FILE = 'gdc_hdr.csv.gz'          # header-frame (model-independent) rows, bp3m.pipeline.header_frame
IMAGE_FILE = 'gdc_image.json'        # per-image record; written LAST, so it marks a complete export
LABEL_VERSION = 2
# every per-image header keyword the hst_dist_corr GDC chain reads (image_features HDR0/HDR1,
# extract_header_frame, chip_geometry, jitter_accumulate), so it never re-opens FLC headers
HDR0_ALL = ['MOONANGL', 'SUNANGLE', 'SUN_ALT', 'POSTARG1', 'POSTARG2', 'FLASHLVL', 'FLASHCUR', 'FGSLOCK', 'GYROMODE',
            'SUBARRAY', 'EXPFLAG', 'PCTECORR', 'APERTURE', 'CCDAMP', 'ATODGNA', 'ATODGNB', 'ATODGNC', 'ATODGND',
            'READNSEA', 'CCDOFSTA', 'BIASLEVA', 'BIASLEVB', 'BIASLEVC', 'BIASLEVD', 'DATE-OBS', 'TIME-OBS', 'EXPSTART',
            'EXPEND', 'EXPTIME', 'DARKTIME', 'PA_V3', 'RA_TARG', 'DEC_TARG', 'ASN_ID', 'OBSTYPE', 'PRIMESI', 'POSTNSTX',
            'POSTNSTY', 'POSTNSTZ', 'CCDGAIN', 'FLASHDUR', 'PCTEFRAC', 'PROPOSID', 'VAFACTOR', 'INSTRUME', 'DETECTOR',
            'FILTER', 'FILTER1', 'FILTER2', 'IMAGETYP', 'TARGNAME', 'ROOTNAME']
HDR1_ALL = ['MDRIZSKY', 'ORIENTAT', 'VAFACTOR', 'CCDCHIP', 'LTV1', 'LTV2', 'BINAXIS1', 'NAXIS1', 'NAXIS2', 'MEANDARK',
            'MEANBLEV', 'MEANFLSH', 'WCSNAME', 'CRPIX1', 'CRPIX2', 'CRVAL1', 'CRVAL2', 'IDCSCALE', 'CD1_1', 'CD1_2',
            'CD2_1', 'CD2_2']
HDR_KEYS = ['EXPSTART', 'EXPTIME', 'PA_V3', 'CCDGAIN', 'FLASHDUR', 'PCTEFRAC', 'SUN_ALT',
            'PROPOSID', 'SUBARRAY', 'POSTARG1', 'POSTARG2', 'VAFACTOR', 'ASN_ID', 'APERTURE']
# JWST (2026-10-11): stage-2 _cal.fits keywords for the same per-image record / label columns.  Primary header:
HDR0_JWST = ['TELESCOP', 'INSTRUME', 'DETECTOR', 'MODULE', 'CHANNEL', 'FILTER', 'PUPIL', 'PROGRAM', 'OBSERVTN', 'VISIT',
             'VISITGRP', 'SEQ_ID', 'ACT_ID', 'EXPOSURE', 'EXP_TYPE', 'EXPSTART', 'EXPMID', 'EXPEND', 'EFFEXPTM',
             'DURATION', 'READPATT', 'NGROUPS', 'NINTS', 'NFRAMES', 'GROUPGAP', 'SUBARRAY', 'SUBSTRT1', 'SUBSTRT2',
             'SUBSIZE1', 'SUBSIZE2', 'FASTAXIS', 'SLOWAXIS', 'PATTTYPE', 'PATT_NUM', 'NUMDTHPT', 'PATTSIZE',
             'SUBPXPTS', 'SUBPXNUM', 'XOFFSET', 'YOFFSET', 'APERNAME', 'PPS_APER', 'TARGPROP', 'TARG_RA', 'TARG_DEC',
             'GS_ORDER', 'GSSTRTTM', 'GSENDTIM', 'GS_RA', 'GS_DEC', 'GS_URA', 'GS_UDEC', 'GS_MAG', 'GS_UMAG',
             'GS_V3_PA', 'VISITYPE', 'CAL_VER', 'CRDS_CTX', 'DATE-OBS', 'TIME-OBS']
# ... and SCI extension (pointing, velocity aberration, WCS reference, ephemeris):
HDR1_JWST = ['PA_V3', 'PA_APER', 'V2_REF', 'V3_REF', 'VPARITY', 'V3I_YANG', 'RA_REF', 'DEC_REF', 'ROLL_REF',
             'VA_SCALE', 'VA_RA', 'VA_DEC', 'CRPIX1', 'CRPIX2', 'CRVAL1', 'CRVAL2', 'PC1_1', 'PC1_2', 'PC2_1',
             'PC2_2', 'CDELT1', 'CDELT2', 'NAXIS1', 'NAXIS2', 'PHOTMJSR', 'PHOTUJA2', 'PIXAR_SR', 'PIXAR_A2',
             'JWST_X', 'JWST_Y', 'JWST_Z', 'JWST_DX', 'JWST_DY', 'JWST_DZ', 'BKGLEVEL', 'S_REGION']
# label columns shared with HST (same names, JWST equivalents) + JWST-only columns
HDR_KEYS_JWST = {'expstart': ('h0', 'EXPSTART'), 'exptime': ('h0', 'EFFEXPTM'), 'pa_v3': ('h1', 'PA_V3'),
                 'proposid': ('h0', 'PROGRAM'), 'subarray': ('h0', 'SUBARRAY'), 'vafactor': ('h1', 'VA_SCALE'),
                 'aperture': ('h0', 'APERNAME'), 'module': ('h0', 'MODULE'), 'channel': ('h0', 'CHANNEL'),
                 'pupil': ('h0', 'PUPIL'), 'observtn': ('h0', 'OBSERVTN'), 'visit': ('h0', 'VISIT'),
                 'exposure': ('h0', 'EXPOSURE'), 'patt_num': ('h0', 'PATT_NUM'), 'numdthpt': ('h0', 'NUMDTHPT'),
                 'readpatt': ('h0', 'READPATT'), 'ngroups': ('h0', 'NGROUPS'), 'pa_aper': ('h1', 'PA_APER'),
                 'gs_mag': ('h0', 'GS_MAG'), 'bkglevel': ('h1', 'BKGLEVEL')}


def image_files(data_root, field_name: str, image_name: str):
    """(telescope, image dir, science FITS, pypass catalogue) of one image, searching every telescope root
    ({field}/HST/mastDownload/HST, {field}/JWST/mastDownload/JWST).  The FITS / catalogue are the HST
    _flc names when absent (callers test .exists())."""
    from bp3m.data_loader_flc import find_image_dir, _image_file, _catalog_file
    hst_root = Path(data_root) / field_name / 'HST' / 'mastDownload' / 'HST' / image_name
    img_root = find_image_dir(Path(data_root) / field_name, image_name)
    tel = img_root.parent.name if img_root.parent.name in ('HST', 'JWST') else 'HST'
    if tel != 'JWST':          # d4k-jwst merge: HST exactly as before (the _flc names under HST/mastDownload/HST)
        return 'HST', hst_root, hst_root / f'{image_name}_flc.fits', hst_root / f'{image_name}_flc_catalog.fits'
    flc = _image_file(img_root, image_name) or img_root / f'{image_name}_flc.fits'
    cat_p = _catalog_file(img_root, image_name) or img_root / f'{image_name}_flc_catalog.fits'
    return tel, img_root, flc, cat_p


def _jitter_columns(img_root: Path) -> dict:
    p = img_root / 'jitter_summary.json'
    out = {}
    try:
        j = json.loads(p.read_text())
    except Exception:
        return out
    for grp in ('jif', 'jit'):
        for k, v in (j.get(grp) or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[f'{grp}_{k}'] = float(v)
    out['fgslock'] = j.get('fgslock')
    return out


@lru_cache(maxsize=4)
def _pos_corr(spec: str):
    from bp3m.pos_corr_basis import make_pos_corr
    return make_pos_corr(spec)


def _jsonable(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, float) and not np.isfinite(v):
        return None
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    return str(v)


def moving_target_verdict(data_root, field_name: str, image_name: str, telescope: str = 'HST'):
    """(MTFLAG text or None, verdict dict or None) of one image, read from ITS files (12-25, audit reviews 75 / 76).
    MTFLAG None = the exposure file could not be read.  The verdict (bp3m.moving_target.judge_files, jitter files of the
    image folder) is made only for MTFLAG = T.  Nothing stored is trusted: a jitter file that arrives later changes it."""
    from astropy.io import fits
    from bp3m import moving_target as MT
    img_root = Path(data_root) / field_name / telescope / 'mastDownload' / telescope / image_name
    flc = next((f for f in (img_root / f'{image_name}_flc.fits', img_root / f'{image_name}_flt.fits') if f.exists()), None)
    if flc is None:
        return None, None
    try:
        flag = fits.getheader(flc, 0).get('MTFLAG')
    except Exception:
        return None, None
    if not MT._is_mt(flag):
        return 'F', None
    try:
        return 'T', MT.judge_files(flc, sorted(img_root.glob('*_jit.fits')))
    except Exception as exc:
        v = MT._out('unknown', f'trail unknown: {type(exc).__name__}: {exc}'); v['jitter_file'] = None
        return 'T', v


def marked_failed(data_root, field_name: str, image_name: str, telescope: str = 'HST'):
    """Record of an image that was MARKED failed, or None (12-25, audit reviews 92 / 93): any keyed cross-match status of
    the image (xmatch_status_<key>.json) with status 'failed' and a 'marked_by' entry: the spike matches of the brightness
    gate, the moving-target images, the exposures with trailed stars.  Such an image gets no GDC label under ANY results
    name, whatever key that name was matched with.  Read from the image's own files at every call; an unreadable status
    file is skipped."""
    img_root = Path(data_root) / field_name / telescope / 'mastDownload' / telescope / str(image_name)
    from bp3m import marked as _mk
    rec, unread = _mk.marked_record(img_root)          # one rule for the matching and the labels (audit review 95)
    if unread:
        _UNREADABLE[str(image_name)] = unread
    return rec


_UNREADABLE = {}       # image -> unreadable status files seen by marked_failed (named in the consolidation log)


def match_mark_refusal(fit_dir, data_root, field_name: str, image_name: str, telescope: str = 'HST'):
    """Refusal record or None for a fit folder of an image that carries a 'match' mark (12-25, audit review 97: the MATCH of
    one key was false, the exposure may be good).  The fit is judged by the match IT read (run_config 'match_files'):
      - it read the marked key                      -> refused, kind 'match';
      - it read another key (or the unkeyed files)  -> that match's own brightness verdict decides: only 'pass' keeps the
        labels; 'reject' and 'not_judged' are refused, kind 'match_other_key' (an image known to attract a false match
        gets no label from a match that cannot be judged).
    None when the image has no 'match' mark."""
    from bp3m import marked as _mk
    img_root = Path(data_root) / field_name / telescope / 'mastDownload' / telescope / str(image_name)
    mm = _mk.match_marks(img_root)
    if not mm:
        return None
    try:
        rec = ((json.loads((Path(fit_dir) / 'run_config.json').read_text()).get('match_files') or {}).get('images') or {}).get(str(image_name)) or {}
    except Exception:
        rec = {}
    st_name = Path(rec['status']).name if rec.get('status') else None
    for m in mm:
        if st_name == m['status_file'] or (rec.get('key') and m['status_file'] == f"xmatch_status_{rec['key']}.json"):
            return {'kind': 'match', 'status_file': m['status_file'], 'marked_by': m['marked_by'], 'reason': m['reason']}
    from bp3m import match_files as _mfl               # no record: the unkeyed file of the oldest results names
    matched = (Path(data_root) / rec['matched']) if rec.get('matched') else img_root / _mfl.LEGACY['matched']
    flc = next((f for f in (img_root / f'{image_name}_flc.fits', img_root / f'{image_name}_flt.fits') if f.exists()), None)
    try:
        from bp3m import abs_brightness as _ab
        v = _ab.judge_files(matched, flc)
        verdict, why = str(v.get('verdict')), str(v.get('reason', ''))
    except Exception as exc:
        verdict, why = 'not_judged', f'{type(exc).__name__}: {exc}'
    if verdict == 'pass':
        return None
    return {'kind': 'match_other_key', 'status_file': mm[0]['status_file'], 'marked_by': mm[0]['marked_by'], 'verdict': verdict,
            'matched': str(matched.name), 'reason': f"the image has a 'match' mark ({mm[0]['status_file']}); the match this fit read "
                                                    f"({matched.name}) has brightness verdict {verdict}: {why}"}


def refusal_outdated(indv_dir, field_name: str, data_root) -> bool:
    """True when <indv_dir> holds a 'label_refused = moving_target' record that no longer holds: the image's verdict NOW
    (its own files) is 'pass' or it is no moving target, or the limit differs from the one the record was made with.
    Such an export is NOT current: the image is stale and is exported again by the normal path (audit review 77: a
    jitter file that arrived after the refusal left the image in the manifest without a single row)."""
    from bp3m import moving_target as MT
    d = Path(indv_dir)
    try:
        rec = json.loads((d / IMAGE_FILE).read_text())
    except Exception:
        return False
    if rec.get('label_refused') == 'marked_failed':       # 12-25: current only while the mark stands (a restore takes it back)
        return marked_failed(data_root, field_name, d.name) is None and match_mark_refusal(d, data_root, field_name, d.name) is None
    if rec.get('label_refused') != 'moving_target':
        return False
    if (rec.get('moving_target') or {}).get('limit_px') != MT.LIMIT_PX:
        return True
    fl, v = moving_target_verdict(data_root, field_name, d.name)
    if fl is None:
        return False                                  # exposure file not on disk: nothing to export from either
    return v is None or v['verdict'] == 'pass'


def export_is_current(output_dir) -> bool:
    """True when <output_dir> holds a complete export of the current LABEL_VERSION that postdates the fit."""
    out_dir = Path(output_dir); rec_p = out_dir / IMAGE_FILE; det = out_dir / 'detections.npz'
    try:
        rec = json.loads(rec_p.read_text())
        return (int(rec.get('label_version', 0)) == LABEL_VERSION
                and (not det.exists() or rec_p.stat().st_mtime >= det.stat().st_mtime))
    except Exception:
        return False


def stage1_error(output_dir):
    """The stage-1 error text of an image's last label export (its record), or None: no error, or no record."""
    try:
        return json.loads((Path(output_dir) / IMAGE_FILE).read_text()).get('stage1_error') or None
    except Exception:
        return None


def export_gdc_labels(output_dir, field_name: str, data_root, image_name: str,
                      telescope: str | None = None, pos_corr_model=None, pos_corr_table=None) -> int:
    """Write the GDC label export of a single-image fit into <output_dir>; returns the Stage-1 row count.

    Files: gdc_labels.csv.gz (Stage-1 residual rows of this fit), gdc_hdr.csv.gz (header-frame,
    model-independent rows), gdc_image.json (per-image record; written last).  Reads only files
    on disk, so it can (re)build the export of an image whose fit is cached and not redone.
    The telescope (HST / JWST) is found from where the image lives; *telescope* is accepted for
    backward compatibility and ignored."""
    from astropy.io import fits
    from scipy.spatial import cKDTree
    out_dir = Path(output_dir)
    image_name = str(image_name).replace('_hi', '').replace('_lo', '')
    tel, img_root, flc, cat_p = image_files(data_root, field_name, image_name)
    if tel == 'JWST':
        pos_corr_model = None          # learned GDC corrections are HST-only (the loader applies none to JWST)
    if not (out_dir / 'detections.npz').exists() or not flc.exists() or not cat_p.exists():
        return 0
    # 12-25 (Kevin decision 2; audit reviews 75 / 76): a moving-target exposure whose trail verdict is not 'pass'
    # ('fail' or 'unknown') gets NO label rows.  The record says why; consolidate_field judges the image again itself.
    # merge 12-26: the telescope is `tel` (image_files); *telescope* is None by default since the JWST branch.  HST: as on d4k-1209.
    # JWST: none of the three checks below is made (as on d4k-jwst-1213) -- needs decision
    _mk = marked_failed(data_root, field_name, image_name, tel) if tel == 'HST' else None      # 12-25 (audit reviews 92 / 93): marked failed -> no label
    if _mk is None and tel == 'HST':
        _mk = match_mark_refusal(out_dir, data_root, field_name, image_name, tel)      # review 97: 'match' marks, per key
    if _mk is not None:
        for f in (LABEL_FILE, HDR_FILE):
            if (out_dir / f).exists():
                (out_dir / f).unlink()
        (out_dir / IMAGE_FILE).write_text(json.dumps({'image': image_name, 'field': field_name, 'label_version': LABEL_VERSION, 'n_stage1': 0,
                                                     'label_refused': 'marked_failed', 'marked_failed': _mk}, indent=1, default=_jsonable))
        return 0
    _mtf, _mtv = moving_target_verdict(data_root, field_name, image_name, tel) if tel == 'HST' else (None, None)
    if _mtv is not None and _mtv['verdict'] != 'pass':
        for f in (LABEL_FILE, HDR_FILE):
            if (out_dir / f).exists():
                (out_dir / f).unlink()
        (out_dir / IMAGE_FILE).write_text(json.dumps({'image': image_name, 'field': field_name, 'label_version': LABEL_VERSION, 'n_stage1': 0,
                                                     'label_refused': 'moving_target', 'moving_target': _mtv}, indent=1, default=_jsonable))
        return 0
    try:
        n_rows, s1_err = _export_stage1(out_dir, field_name, image_name, img_root, flc, cat_p,
                                        pos_corr_model, pos_corr_table, tel), None
    except Exception as exc:
        n_rows, s1_err = 0, f'{type(exc).__name__}: {exc}'
        # 12-26 (audit review 171 item 2): the fit does not fail for this, but the loss of a whole image is said, here and
        # in the record (stage1_error) and in the field manifest (consolidate_field)
        print(f"  WARNING: GDC label export of {image_name} ({field_name}): NO stage-1 label rows written: {s1_err}", flush=True)
    if n_rows == 0 and (out_dir / LABEL_FILE).exists():
        (out_dir / LABEL_FILE).unlink()               # never leave rows of an earlier export behind
    _export_header_frame_and_record(out_dir, field_name, image_name, img_root, flc, cat_p,
                                    pos_corr_model, pos_corr_table, n_rows, s1_err, tel)
    return n_rows


def _export_header_frame_and_record(out_dir, field_name, image_name, img_root, flc, cat_p,
                                    pos_corr_model, pos_corr_table, n_stage1, stage1_error=None, telescope='HST'):
    import hashlib
    from astropy.io import fits
    from bp3m.pipeline.header_frame import frame_geometry, header_frame_inputs, trusted_ids
    jw = telescope == 'JWST'
    with fits.open(flc, memmap=True) as hd:
        ph = hd[0].header; h1 = (hd['SCI'] if jw else hd[1]).header.copy()
        sci = {}
        for e in range(1, len(hd)):
            if hd[e].header.get('EXTNAME') == 'SCI':
                sci[e] = {k: _jsonable(hd[e].header.get(k)) for k in ('CCDCHIP', 'MDRIZSKY', 'LTV1', 'LTV2', 'NAXIS1', 'NAXIS2')}
        h0 = {k.replace('-', '_'): _jsonable(ph.get(k)) for k in (HDR0_JWST if jw else HDR0_ALL)}
        ph = ph.copy()
    h1d = {k: _jsonable(h1.get(k)) for k in (HDR1_JWST if jw else HDR1_ALL)}
    try:
        tr = pd.read_csv(__import__('bp3m.match_files', fromlist=['path']).path(img_root, 'transformation')).set_index('parameter')['value']
        tr = {k: _jsonable(v) for k, v in tr.items()}
    except Exception:
        tr = {}
    with fits.open(cat_p, memmap=True) as hc:
        cat_hdr1 = hc[1].header.copy(); cat = hc[1].data
        geom = frame_geometry(ph, h1, cat_hdr1, telescope=telescope, transformation=tr)
        n_hdr = 0; hdr_err = None
        try:
            mg = __import__('bp3m.match_files', fromlist=['path']).path(img_root, 'matched')
            if mg.exists():
                matched = pd.read_csv(mg, dtype={'gaia_source_id': np.int64})
                sa = pd.read_csv(out_dir / 'stellar_astrometry.csv', dtype={'Gaia_id': np.int64}, low_memory=False)
                rows = header_frame_inputs(matched, sa, cat, geom, trusted_ids([out_dir]), cat_hdr1=cat_hdr1)
                if rows is not None and len(rows):
                    rows.insert(0, 'image', image_name); rows.insert(0, 'field', field_name)
                    rows.to_csv(out_dir / HDR_FILE, index=False); n_hdr = len(rows)
        except Exception as exc:
            hdr_err = f'{type(exc).__name__}: {exc}'
        gdc_id, gdc_file = cat_hdr1.get('GDC_ID'), cat_hdr1.get('GDC_FILE')
    if n_hdr == 0 and (out_dir / HDR_FILE).exists():
        (out_dir / HDR_FILE).unlink()                 # never leave rows of an earlier export behind
    md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest() if p.exists() else None
    def _js(p):
        try:
            return json.loads(p.read_text())
        except Exception:
            return {}
    xs = _js(__import__('bp3m.match_files', fromlist=['path']).path(img_root, 'status')); rc = _js(out_dir / 'run_config.json')
    try:
        xf = pd.read_csv(out_dir / 'image_transformations.csv').to_dict(orient='records')
        xf = [{k: _jsonable(v) for k, v in r.items()} for r in xf]
    except Exception:
        xf = []
    geom_j = {k: (v if k == 'M' else _jsonable(v)) for k, v in geom.items()}
    rec = {'field': field_name, 'image': image_name, **({'telescope': telescope} if jw else {}), 'label_version': LABEL_VERSION,
           'n_stage1_rows': int(n_stage1), 'n_hdr_rows': int(n_hdr), 'stage1_error': stage1_error, 'hdr_error': hdr_err,
           'stage1_match': STAGE1_MATCH if stage1_error is None else None,
           'header_frame': geom_j, 'h0': h0, 'h1': h1d, 'sci_ext': {str(k): v for k, v in sci.items()},
           'jitter': {k: _jsonable(v) for k, v in _jitter_columns(img_root).items()},
           'jitter_present': (img_root / 'jitter_summary.json').exists(),
           'catalog_gdc_id': _jsonable(gdc_id), 'catalog_gdc_file': _jsonable(gdc_file),
           'matched_gaia_md5': md5(__import__('bp3m.match_files', fromlist=['path']).path(img_root, 'matched')),
           'matched_gaia_file': str(__import__('bp3m.match_files', fromlist=['path']).path(img_root, 'matched')),
           'xmatch_status': _jsonable(xs.get('status')), 'xmatch_gdc_id': _jsonable((xs.get('params') or {}).get('gdc_id')),
           'indv_gdc_id': _jsonable(rc.get('gdc_id')), 'indv_matched_gaia_md5': _jsonable(rc.get('matched_gaia_md5')),
           'indv_fit_version': _jsonable(rc.get('indv_fit_version')),
           'gdc_corr_model': str(pos_corr_model) if pos_corr_model else '',
           'gdc_corr_table': str(pos_corr_table) if pos_corr_table else '',
           'pos_err_floor': _jsonable(rc.get('pos_err_floor')),
           'transformation_csv': tr, 'image_transformations': xf}
    tmp = out_dir / (IMAGE_FILE + '.tmp')
    tmp.write_text(json.dumps(rec, indent=1)); tmp.replace(out_dir / IMAGE_FILE)


REMATCH_TOL_PX = 0.01      # a fitted detection and its catalogue row (x_gdc - bias) agree to rounding; audit review 169: 0.000 px in 17 images
# 12-26 (audit review 175 item 2): the image record's 'stage1_match' names the rule by which the stage-1 rows found their
# catalogue rows.  Written only by a stage-1 export that ended without an error; exports made before 366bd5c have no such key
# (ACS rows were lost there, R381).  A key of its own and NOT a higher LABEL_VERSION: a higher version would make the first
# run on any field re-export every image of it (export_is_current).
STAGE1_MATCH = 'bias-0.01'


def _export_stage1(out_dir, field_name, image_name, img_root, flc, cat_p, pos_corr_model, pos_corr_table,
                   telescope='HST') -> int:
    from astropy.io import fits
    from scipy.spatial import cKDTree
    det = np.load(out_dir / 'detections.npz', allow_pickle=True)
    keys = [k for k in det.files if k.endswith('_sidx')]
    if not keys:
        return 0
    sa = pd.read_csv(out_dir / 'stellar_astrometry.csv', dtype={'Gaia_id': np.int64},
                     usecols=lambda c: c in ('Gaia_id', 'pmra', 'pmdec', 'parallax', 'pmra_error', 'pmdec_error',
                                             'parallax_error', 'gmag', 'bp_rp', 'ruwe', 'Gaia_time'))
    xf = pd.read_csv(out_dir / 'image_transformations.csv')
    jw = telescope == 'JWST'
    ph = fits.getheader(flc, 0)
    if jw:
        from bp3m.data_loader_flc import _get_filter
        h1s = fits.getheader(flc, 'SCI')
        hdr = {k: (ph if src == 'h0' else h1s).get(kw) for k, (src, kw) in HDR_KEYS_JWST.items()}
        filt = _get_filter(ph)                        # NIRISS: FILTER=CLEAR, band in PUPIL
    else:
        hdr = {k.lower(): ph.get(k) for k in HDR_KEYS}
        filt = ph.get('FILTER') or (ph.get('FILTER1') if str(ph.get('FILTER1', '')).startswith('F') else ph.get('FILTER2'))
    inst, detc = ph.get('INSTRUME'), ph.get('DETECTOR')
    sky_ext = {}
    with fits.open(flc, memmap=True) as hd:
        for e in range(1, len(hd)):
            if hd[e].header.get('EXTNAME') == 'SCI':
                sky_ext[e] = float(hd[e].header.get('MDRIZSKY', np.nan))
    cat = fits.getdata(cat_p, 1)
    from bp3m.chip_geometry import read_offsets as _read_offsets, physical_chip as _physical_chip   # 11-29 (decision 10)
    cat_offsets = _read_offsets(cat_p)
    cat_xy = np.column_stack([cat['x_gdc'].astype(float), cat['y_gdc'].astype(float)])
    fin = np.isfinite(cat_xy).all(axis=1)
    cat = cat[fin]; cat_xy = cat_xy[fin]
    if len(cat) == 0:
        return 0
    names = cat.dtype.names
    pcm, pc_hdr = None, None
    if pos_corr_model and not jw:
        pcm = _pos_corr(str(pos_corr_model)); pc_hdr = pcm.read_header(flc)
    # 12-26 (audit review 169 item 6): the fit's positions are the CORRECTED ones (x_gdc - bias).  Until now the catalogue row
    # of a detection was looked for among the UNCORRECTED x_gdc / y_gdc inside 0.75 px and a detection without a neighbour was
    # left out silently: every star whose learned correction exceeds 0.75 px lost its label row (ACS, growing with time: 59 %
    # of rows kept in 2025).  Compare like with like inside REMATCH_TOL_PX; a detection without a partner is an error.
    cat_xy_fit = cat_xy
    if pcm is not None:
        b_all = pcm.bias(cat, pc_hdr)
        # 12-30 (audit review 485): with an orbit table the correction evaluated here must use the orbit values the fit used
        from bp3m.pos_corr_basis import check_recorded_orbit
        _rc = out_dir / 'run_config.json'; _rec = (json.loads(_rc.read_text()).get('pos_corr_orbit') or {}) if _rc.exists() else {}
        check_recorded_orbit(next((v for k, v in _rec.items() if str(k)[:9] == str(image_name)[:9]), None), pcm, image_name)
        if b_all is not None:
            cat_xy_fit = cat_xy - np.column_stack([np.asarray(b_all[0], float), np.asarray(b_all[1], float)])
    tree = cKDTree(cat_xy_fit)
    rows = []
    for k in keys:
        sub = k[:-5]
        row_xf = xf[xf.image_name.astype(str) == sub]
        if not len(row_xf):
            continue
        r = row_xf.iloc[0]
        sidx = det[f'{sub}_sidx'].astype(int)
        Xc, Yc = det[f'{sub}_X_c'], det[f'{sub}_Y_c']
        dx, dy = det[f'{sub}_dx_gdc'], det[f'{sub}_dy_gdc']
        Ch, Ct = det[f'{sub}_C_hst'], det[f'{sub}_C_gdc_total']
        uff = det[f'{sub}_use_for_fit'].astype(bool)
        ufa = det[f'{sub}_use_for_astrom'].astype(bool) if f'{sub}_use_for_astrom' in det.files else uff
        Xg, Yg = Xc + float(r['Xo_pivot']), Yc + float(r['Yo_pivot'])
        d_, j_ = tree.query(np.column_stack([Xg, Yg]), distance_upper_bound=REMATCH_TOL_PX)
        keep = np.isfinite(d_)
        if not keep.all():
            d_far = cKDTree(cat_xy_fit).query(np.column_stack([Xg, Yg])[~keep])[0] if len(cat_xy_fit) else np.array([np.inf])
            raise RuntimeError(f'{image_name} ({sub}): {int((~keep).sum())} of {len(keep)} fitted detections have no catalogue row within '
                               f'{REMATCH_TOL_PX} px of their position (nearest: median {float(np.median(d_far)):.3f} px, max {float(np.max(d_far)):.3f} px); '
                               f'the catalogue or the position correction is not the one the fit read'
                               + (f'; this fit names a position table (pos_corr_table {pos_corr_table}) whose shifts the export does not subtract'
                                  if pos_corr_table else '') + '. No label file written.')
        s = sa.iloc[sidx]
        p5 = (np.isfinite(s.pmra.to_numpy()) & np.isfinite(s.pmdec.to_numpy())
              & np.isfinite(s.parallax.to_numpy()))
        c = cat[j_[keep]]
        chip = c['chip_ext'].astype(int) if 'chip_ext' in names else np.where(c['y'] >= 2048, 4, 1)
        chip_phys = _physical_chip((inst, detc), chip, c['y'].astype(float), cat_offsets)[0]     # PHYSICAL chip
        g = lambda col: s[col].to_numpy()[keep]
        cc = lambda col, dt=float: (c[col].astype(dt) if col in names else np.full(int(keep.sum()), np.nan))
        bxy = pcm.bias(c, pc_hdr) if pcm is not None else None
        if bxy is None:
            bxy = (np.zeros(int(keep.sum())), np.zeros(int(keep.sum())))
        rows.append(pd.DataFrame({
            'field': field_name, 'image': image_name, 'sub_image': sub, 'gaia_id': g('Gaia_id'),
            'is_5p': p5[keep],
            'dx_gdc': dx[keep], 'dy_gdc': dy[keep],
            'chst_xx': Ch[keep, 0, 0], 'chst_yy': Ch[keep, 1, 1], 'chst_xy': Ch[keep, 0, 1],
            'ctot_xx': Ct[keep, 0, 0], 'ctot_yy': Ct[keep, 1, 1], 'ctot_xy': Ct[keep, 0, 1],
            'use_for_fit': uff[keep], 'use_for_astrom': ufa[keep], 'X_c': Xc[keep], 'Y_c': Yc[keep],
            'x': cc('x'), 'y': cc('y'), 'chip_ext': chip, 'chip': chip_phys, 'x_gdc': cc('x_gdc'), 'y_gdc': cc('y_gdc'),
            'flux': cc('flux'), 'sky': cc('sky'), 'qfit': cc('qfit'), 'chi2': cc('chi2'),
            'psf_frac': cc('psf_frac'), 'n_sat': cc('n_sat'), 'n_neighbors': cc('n_neighbors'),
            'dist_nearest': cc('dist_nearest'), 'dist_nearest_brighter': cc('dist_nearest_brighter'),
            'mag_inst': cc('mag'), 'concentration': cc('concentration'), 'cr_recovered': cc('cr_recovered'),
            'dq_3x3': cc('dq_3x3'),
            'gmag': g('gmag'), 'bp_rp': g('bp_rp'), 'ruwe': g('ruwe'), 'parallax': g('parallax'),
            'pmra': g('pmra'), 'pmdec': g('pmdec'), 'pmra_error': g('pmra_error'), 'pmdec_error': g('pmdec_error'),
            'mdrizsky': [sky_ext.get(int(e), np.nan) for e in chip],
            'a': r['a'], 'b': r['b'], 'c_': r['c'], 'd': r['d'], 'alpha': r.get('alpha', 1.0),
            'n_align': r['n_stars_alignment'], 'match_dist': d_[keep],
            'gdc_corr_bx': np.asarray(bxy[0], float), 'gdc_corr_by': np.asarray(bxy[1], float),
        }))
    if not rows:
        return 0
    df = pd.concat(rows, ignore_index=True)
    const = {**hdr, **_jitter_columns(img_root)}
    df = pd.concat([df, pd.DataFrame({k: [v] * len(df) for k, v in const.items()})], axis=1)
    # JWST: exposure MIDPOINT (the epoch the loader / solver use for JWST frames); HST: EXPSTART as before
    df['mjd'] = float(ph['EXPMID'] if jw and ph.get('EXPMID') is not None else ph['EXPSTART'])
    df['filter'] = filt; df['instrument'] = inst; df['detector'] = detc
    if jw:
        df['telescope'] = telescope               # d4k-jwst merge: JWST rows only (HST labels unchanged)
    df['year'] = 2000.0 + (df['mjd'] - 51544.5) / 365.25
    df['phase_x'] = np.mod(df['x'], 1.0); df['phase_y'] = np.mod(df['y'], 1.0)
    # 11-29 (decision 10): y_chip on the PHYSICAL chip ('chip'; 'chip_ext' stays the FITS extension); JWST: one SCA per file
    df['y_chip'] = y_on_chip(df['y'], df['chip'], inst, jw)
    df['n_sat'] = df['n_sat'].fillna(0).astype(int)
    df['gdc_corr_model'] = str(pos_corr_model) if pos_corr_model else ''
    df['gdc_corr_dir'] = str(getattr(pcm, 'dir', '')) if pcm is not None else ''
    df['gdc_corr_table'] = str(pos_corr_table) if pos_corr_table else ''
    df['label_version'] = LABEL_VERSION
    df = df.copy()
    df.to_csv(out_dir / LABEL_FILE, index=False)
    return len(df)


def _export_one(args):
    """Pool worker: (re)export one indv result dir with the settings ITS fit used (run_config.json)."""
    indv_dir, field_name, data_root = args
    d = Path(indv_dir)
    try:
        rc = json.loads((d / 'run_config.json').read_text())
        __import__('bp3m.gaia_release', fromlist=['adopt_upstream']).adopt_upstream(rc, 'residual_export', d.name)   # 12-02
        n = export_gdc_labels(d, field_name, data_root, d.name,
                              pos_corr_model=rc.get('pos_corr_model'), pos_corr_table=rc.get('pos_corr_table'))
        return d.name, n, None
    except Exception as exc:
        return d.name, 0, f'{type(exc).__name__}: {exc}'


def stale_exports(field_name: str, data_root, images=None, indv_root=None) -> list:
    """Indv result dirs of a field that hold a fit (detections.npz + run_config.json) but no current export."""
    root = Path(indv_root) if indv_root else Path(data_root) / field_name / 'BP3M_indv_results'
    if not root.is_dir():
        return []
    dirs = [root / i for i in images] if images is not None else sorted(p for p in root.iterdir() if p.is_dir())
    return [d for d in dirs if (d / 'detections.npz').exists() and (d / 'run_config.json').exists()
            and (not export_is_current(d) or refusal_outdated(d, field_name, data_root))]


def export_field(field_name: str, data_root, images=None, workers: int = 4, log=print, indv_root=None) -> dict:
    """(Re)build the GDC export of every indv fit of a field that lacks a current one, WITHOUT refitting
    (2026-10-02: images whose fit is cached must still contribute up-to-date label rows)."""
    import time
    from concurrent.futures import ProcessPoolExecutor
    todo = stale_exports(field_name, data_root, images, indv_root)
    out = {'field': field_name, 'stale': len(todo), 'ok': 0, 'failed': 0, 'rows': 0}
    if not todo:
        log(f"  GDC export: all indv results of {field_name} current (label_version {LABEL_VERSION})")
        return out
    log(f"  GDC export: rebuilding {len(todo)} indv result(s) of {field_name} without refitting "
        f"(label_version {LABEL_VERSION}, {workers} workers)")
    t0 = time.time(); args = [(str(d), field_name, str(data_root)) for d in todo]
    def _run(it):
        for k, (img, n, err) in enumerate(it, 1):
            if err:
                out['failed'] += 1
                log(f"  [{time.strftime('%Y-%m-%d %H:%M:%S')}] {img} ({k}/{len(todo)}) export FAILED: {err}")
            else:
                out['ok'] += 1; out['rows'] += n
            if k % 100 == 0 or k == len(todo):
                log(f"  [{time.strftime('%Y-%m-%d %H:%M:%S')}] GDC export {k}/{len(todo)}: {out['ok']} ok, "
                    f"{out['failed']} failed, {out['rows']} rows ({time.time() - t0:.0f}s)")
    if workers > 1 and len(todo) > 1:
        import multiprocessing as mp
        with ProcessPoolExecutor(max_workers=min(workers, len(todo)), mp_context=mp.get_context('forkserver')) as ex:
            _run(ex.map(_export_one, args, chunksize=4))
    else:
        _run(map(_export_one, args))
    return out


FIELD_FILES = {'stage1': 'gdc_labels_field.csv.gz', 'hdr': 'gdc_hdr_field.csv.gz', 'images': 'gdc_images_field.csv.gz'}
MANIFEST = 'gdc_export_manifest.json'


def flatten_record(rec: dict) -> dict:
    """One gdc_image.json record -> one flat row (h0_*, h1_*, hf_*, sci<ext>_*, tr_*, jitter, provenance)."""
    row = {k: v for k, v in rec.items() if not isinstance(v, (dict, list))}
    for k, v in (rec.get('h0') or {}).items(): row[f'h0_{k}'] = v
    for k, v in (rec.get('h1') or {}).items(): row[f'h1_{k}'] = v
    for k, v in (rec.get('header_frame') or {}).items():
        if k == 'M':
            (row['hf_M11'], row['hf_M12']), (row['hf_M21'], row['hf_M22']) = v
        else:
            row[f'hf_{k}'] = v
    for e, d in (rec.get('sci_ext') or {}).items():
        for k, v in d.items(): row[f'sci{e}_{k}'] = v
    for k, v in (rec.get('transformation_csv') or {}).items(): row[f'tr_{k}'] = v
    row.update(rec.get('jitter') or {})
    row['image_transformations_json'] = json.dumps(rec.get('image_transformations') or [])
    return row


def _read_part(root, i, key):
    """One image's rows of one field table, read exactly as consolidate_field always has (None: no file)."""
    d = root / i
    if key == 'images':
        return pd.DataFrame([flatten_record(json.loads((d / IMAGE_FILE).read_text()))])
    f = d / (LABEL_FILE if key == 'stage1' else HDR_FILE)
    return pd.read_csv(f, dtype={'gaia_id': np.int64}, low_memory=False, float_precision='round_trip') if f.exists() else None    # 12-24: exact values (see consolidate_field)


def _image_telescope(name):
    from bp3m.pipeline.run_alignment import telescopes_of_image_names
    return 'JWST' if telescopes_of_image_names([name]) == ['JWST'] else 'HST'


def _in_selection(images, sel):
    """True / False per row; empty (NaN) for the images of a telescope without a selection list.  sel = {telescope: set or None}."""
    im = images.astype(str)
    of = {n: (np.nan if sel[_image_telescope(n)] is None else n in sel[_image_telescope(n)]) for n in im.unique()}
    v = im.map(of)
    return v if any(x is np.nan for x in of.values()) else v.astype(bool)


IMAGE_ROWS_AT_ONCE = 200


def _stream_table(root, redo, key, sel, tmp):
    """12-18 (streaming consolidation, RAM fix): the same file as pd.concat(parts).to_csv(tmp) without holding the table.
    Pass 1 reads each part once for its columns / dtypes only; the target schema is pd.concat of the ZERO-ROW parts (pandas 3:
    concat dtypes depend on the parts' dtypes and missing columns only, never on values or row counts, so this is the concat's
    own schema).  Pass 2 re-reads each part, casts it through pd.concat([target0, part]) (the concat's own casting) and appends
    it to one gzip stream; in_selection is added per part under the old rule (any rows at all and a selection).  Peak = one
    part.  Returns the row count."""
    import gzip
    zero, n = [], 0
    for i in redo:
        p = _read_part(root, i, key)
        if p is not None:
            zero.append(p.iloc[:0].copy()); n += len(p)      # 12-19 ps3c: .copy() -- a zero-row iloc slice is a VIEW that kept every part's data alive through pass 1 (1131: > 12 GB on legacy_bulge_00)
        del p
    if not zero:
        pd.DataFrame().to_csv(tmp, index=False)
        return 0
    t0 = pd.concat(zero, ignore_index=True); del zero
    with gzip.open(tmp, 'wt', encoding='utf-8', newline='') as fh:
        if n == 0:
            t0.to_csv(fh, index=False)
            return 0
        first = True
        # 12-30 (audit review 508 item 4): the image table has ONE row and hundreds of columns per image; joined one by one it took
        # most of an hour for 9,035 images.  Joined in batches, t0 still first (each value cast as before): the same bytes.
        step = IMAGE_ROWS_AT_ONCE if key == 'images' else 1
        for a in range(0, len(redo), step):
            parts = [p for p in (_read_part(root, i, key) for i in redo[a:a + step]) if p is not None]
            if not parts:
                continue
            p = pd.concat([t0] + parts, ignore_index=True); del parts
            if sel is not None:
                p['in_selection'] = _in_selection(p['image'], sel)
            if len(p) or first:
                p.to_csv(fh, index=False, header=first); first = False
            del p
    return n


def y_on_chip(y, chip, inst, jwst=False):
    """y on the PHYSICAL chip (11-29, decision 10).  HST: rows of chip 4 lose the catalogue's chip step (2051 px for WFC3,
    2048 px otherwise); every other chip keeps y.  JWST: one SCA per file, y unchanged.  (12-26: the expression of the
    label export as a function, so the test can check values, audit review 163 item 3.)"""
    y = np.asarray(y, float)
    if jwst:
        return y
    return np.where(np.asarray(chip) == 4, y - (2051.0 if inst == 'WFC3' else 2048.0), y)


def consolidate_field(field_name: str, data_root, indv_root=None, log=print, out_root=None) -> dict:
    # 12-18 ps3y: out_root (default indv root) for outputs + previous manifest; a full rebuild streams (_stream_table)
    """Gather every CURRENT per-image export of a field into one file per table (+ manifest), so the GDC
    work reads three files per field instead of three per image (2026-10-02).

    Incremental: images whose gdc_image.json is unchanged since the last consolidation are carried over
    from the existing field files; changed/new images are re-read; images without a current export
    (stale, failed fit, removed) are dropped and listed in the manifest.  in_selection marks images in
    the field's current MAST selection ({field}_selected_obsids.json)."""
    import time
    root = Path(indv_root) if indv_root else Path(data_root) / field_name / 'BP3M_indv_results'
    if not root.is_dir():
        return {}
    t0 = time.time()
    dirs = sorted(p for p in root.iterdir() if p.is_dir())
    cur, stale = {}, []
    for d in dirs:
        rp = d / IMAGE_FILE
        if (d / 'detections.npz').exists() and export_is_current(d) and not refusal_outdated(d, field_name, data_root):
            cur[d.name] = rp.stat().st_mtime
        elif (d / 'detections.npz').exists():
            stale.append(d.name)
    _mt_again = [i for i in stale if export_is_current(root / i)]      # only an outdated moving-target refusal is both
    if _mt_again:
        log(f"  GDC export: {len(_mt_again)} image(s) of {field_name} were refused a label as moving-target exposures and "
            f"their verdict has changed since; they have NO rows until they are exported again: {' '.join(_mt_again)}")
    # every telescope's current selection (12-27, INT-G): an unreadable list is an error; the rows of a telescope WITHOUT a list
    # get an empty in_selection (unknown, never False); no list at all = no column, as before
    from bp3m import image_lists
    sel = {t: image_lists.selected(Path(data_root) / field_name, t) for t in ('HST', 'JWST')}
    if all(v is None for v in sel.values()):
        sel = None
    else:
        for _t, _v in sel.items():
            _n = sum(_image_telescope(i) == _t for i in cur)
            if _v is None and _n:
                log(f"  GDC export: {field_name} has no selection list of {_t}: in_selection is left empty (unknown) for its {_n} image(s)")
        sel = {t: None if v is None else set(v) for t, v in sel.items()}
    # 12-25 (audit reviews 75 / 76): moving-target exposures.  Every image with MTFLAG = T is judged HERE, at every
    # consolidation, from its own files (an image consolidated before is judged again); 'fail' and 'unknown' get no label
    # and are named.  Only the MTFLAG header value is remembered (previous manifest), so the other images' exposure files
    # are opened once, not at every consolidation.
    try:
        _mt_old = dict(json.loads(((Path(out_root) if out_root else root) / MANIFEST).read_text()).get('mtflag') or {})
    except Exception:
        _mt_old = {}
    mtflag, mt_ref, mt_pass, mt_noread = {}, {}, [], []
    for i in sorted(cur):
        if _mt_old.get(i) == 'F':
            mtflag[i] = 'F'; continue
        fl, v = moving_target_verdict(data_root, field_name, i)
        if fl is None:
            mt_noread.append(i); continue
        mtflag[i] = fl
        if v is not None:
            if v['verdict'] == 'pass':
                mt_pass.append(i)
            else:
                mt_ref[i] = v
    for i in mt_ref:
        cur.pop(i)
    if mt_ref:
        log(f"  GDC export: {len(mt_ref)} image(s) of {field_name} are moving-target exposures (MTFLAG=T) without a 'pass' "
            f"trail verdict and get NO GDC label: " + '; '.join(f"{i} [{v['verdict']}: {v['reason']}]" for i, v in mt_ref.items()))
    if mt_noread:
        log(f"  GDC export: MTFLAG could not be read for {len(mt_noread)} image(s) of {field_name} (no exposure file on disk); "
            f"they are NOT judged as moving targets: {' '.join(mt_noread)}")
    # 12-25 (audit reviews 92 / 93): images MARKED failed get no label under any results name; judged here, at every
    # consolidation, from the image's own status files (an image consolidated before is judged again).
    mk_ref = {}
    for i in sorted(cur):
        _m = marked_failed(data_root, field_name, i)
        if _m is None:
            _m = match_mark_refusal(root / i, data_root, field_name, i)      # review 97: 'match' marks, judged per key
        if _m is not None:
            mk_ref[i] = _m
    for i in mk_ref:
        cur.pop(i)
    _ur = {i: _UNREADABLE[i] for i in sorted(cur) if i in _UNREADABLE}
    if _ur:
        log(f"  GDC export: WARNING unreadable cross-match status file(s) of {len(_ur)} image(s) of {field_name} (not read as a "
            f"mark): " + '; '.join(f"{i} [{' '.join(v)}]" for i, v in _ur.items()))
    if mk_ref:
        log(f"  GDC export: {len(mk_ref)} image(s) of {field_name} are marked failed and get NO GDC label: "
            + '; '.join(f"{i} [{m['marked_by']}: {m['reason'][:80]}]" for i, m in mk_ref.items()))
    out = Path(out_root) if out_root else root          # 12-18: outputs (and the previous manifest) may go elsewhere (tests)
    old_man = {}
    try:
        old_man = json.loads((out / MANIFEST).read_text())
        if int(old_man.get('label_version', 0)) != LABEL_VERSION:
            old_man = {}
    except Exception:
        old_man = {}
    keep = {i for i, t in cur.items() if old_man.get('images', {}).get(i) == t}
    if keep and not all((out / f).exists() for f in FIELD_FILES.values()):
        keep = set()
    redo = [i for i in cur if i not in keep]
    tables = {}
    for key, fname in FIELD_FILES.items():
        if not keep:
            # 12-18 streaming (RAM fix): a full rebuild never holds a table (legacy_bulge_00: 10 M stage-1 rows, 25 GB)
            tmp = out / (fname + '.tmp.gz')
            tables[key] = _stream_table(root, redo, key, sel, tmp); tmp.replace(out / fname)
            continue
        parts = []
        if keep:
            try:
                # 12-24 (audit mark M2, trial 1381w): float_precision='round_trip'.  The default (fast) parser moved some
                # carried-over values by one unit in the last place on EVERY incremental consolidation.
                old = pd.read_csv(out / fname, dtype={'gaia_id': np.int64} if key != 'images' else None, low_memory=False,
                                  float_precision='round_trip')
            except pd.errors.EmptyDataError:
                # a previous consolidation with zero rows (e.g. no header-frame rows in a 3-star field) leaves an
                # empty gzip; nothing to carry over (2026-10-06: 12 fields failed here on every backlog pass)
                old = None
            if old is not None and 'image' in old.columns:
                parts.append(old[old['image'].astype(str).isin(keep)])
        for i in redo:
            d = root / i
            if key == 'images':
                parts.append(pd.DataFrame([flatten_record(json.loads((d / IMAGE_FILE).read_text()))]))
            else:
                f = d / (LABEL_FILE if key == 'stage1' else HDR_FILE)
                if f.exists():
                    parts.append(pd.read_csv(f, dtype={'gaia_id': np.int64}, low_memory=False, float_precision='round_trip'))
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        if len(df) and sel is not None:
            df['in_selection'] = _in_selection(df['image'], sel)
        tables[key] = len(df)
        tmp = out / (fname + '.tmp.gz')
        df.to_csv(tmp, index=False); tmp.replace(out / fname)
        del df, parts
    s1_bad = {}                       # 12-26 (audit review 171 item 2b): images whose stage-1 export stopped with an error
    for i in sorted(cur):
        _e = stage1_error(root / i)
        if _e:
            s1_bad[i] = _e
    if s1_bad:
        log(f"  GDC export: {len(s1_bad)} image(s) of {field_name} have NO stage-1 label rows because of a stage-1 error: "
            f"{' '.join(list(s1_bad)[:30])}{' ...' if len(s1_bad) > 30 else ''} (first: {next(iter(s1_bad.values()))[:200]})")
    s1_match = {}                     # 12-26 (audit review 175 item 2b): per image, ONLY the images whose record has the key
    for i in sorted(cur):
        try:
            _v = json.loads((root / i / IMAGE_FILE).read_text()).get('stage1_match')
        except Exception:
            _v = None
        if _v:
            s1_match[i] = _v
    man = {'field': field_name, 'label_version': LABEL_VERSION, 'built': time.strftime('%Y-%m-%d %H:%M:%S'),
           'images': cur, 'stale_or_missing_export': stale, 'mtflag': mtflag,
           'moving_target': {'refused': mt_ref, 'passed': mt_pass, 'mtflag_not_read': mt_noread},
           'marked_failed': {'refused': mk_ref},
           'stage1_error': s1_bad,
           'stage1_match': s1_match,
           'n_rows': {k: int(v) for k, v in tables.items()}, 'files': FIELD_FILES}
    tmp = out / (MANIFEST + '.tmp'); tmp.write_text(json.dumps(man, indent=1, default=_jsonable)); tmp.replace(out / MANIFEST)
    log(f"  GDC export consolidated: {field_name} {len(cur)} images ({len(redo)} re-read, {len(keep)} carried over"
        f"{', ' + str(len(stale)) + ' without a current export' if stale else ''}); rows stage-1 "
        f"{man['n_rows']['stage1']}, header-frame {man['n_rows']['hdr']} -> {out} ({time.time() - t0:.0f}s)")
    return man


def main():
    import argparse, os
    ap = argparse.ArgumentParser(description='(Re)build the per-image GDC label export of finished indv fits '
                                             'without refitting (bp3m.pipeline.residual_export).')
    ap.add_argument('--name', nargs='+', required=True, help='field name(s)')
    ap.add_argument('--output_dir', default=os.getcwd(), help='GaiaHub_results root (default: cwd)')
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    for f in a.name:
        r = export_field(f, a.output_dir, workers=a.workers)
        print(f"{f}: {r['stale']} stale, {r['ok']} exported, {r['failed']} failed, {r['rows']} stage-1 rows", flush=True)
        consolidate_field(f, a.output_dir)


if __name__ == '__main__':
    main()
