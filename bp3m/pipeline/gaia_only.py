"""Gaia stars WITHOUT any image detection in the joint fit and the pop fit (src_1116_gonly, 2026-11-16).

User (11-16): "we want a general process that combines all telescopes. Whether or not a star is seen in one survey or another
shouldn't matter (eg we don't want to throw out Gaia stars that don't have HST) ... Everything needs to be fit fairly together. They
must be folded into the pop fit, not separate afterwards."

Opt-in (environment, so the alignment and the pop fit see the same switch):
    BP3M_GAIA_ONLY_STARS=1            add the Gaia-only stars
    BP3M_GAIA_ONLY_CENTRE=ra,dec      centre of the region (deg; required, no default)
    BP3M_GAIA_ONLY_RADIUS_DEG=r       radius of the region (deg; required, no default)
    BP3M_READMIT_DOMAIN=1             (separate fix) the reference-domain cut on the Gaia rows ground_join re-admits
                                      (ground_join.join_ground; before this snapshot those rows kept out-of-domain astrometry)

Region = a circle about the system centre, not the survey footprints: membership is a property of the star's position relative
to the system, and a footprint-defined region would make the star set depend on which survey happened to cover a spot (the
thing the user wants gone).  The circle must lie inside the union of the Gaia query boxes of the tables in use (hard error
otherwise: a circle beyond the downloaded Gaia area would silently lose stars).

Which stars: every row of the field's Gaia tables (the same corrected model copies the run uses: the override files =
Gaia/corrected_bp3m/<stem>_gaiacorr_<model>.csv, plus the Euclid focal-plane list <field>/Gaia/<field>_gaia_files_euclid.json
or $BP3M_EUCLID_GAIA_LIST mapped to the corrected copies of the same model, as ground_join's re-admission) that
  - is inside the circle,
  - is not already in the star list (no star twice),
  - keeps a full 5-parameter Gaia solution after the reference-domain cut (bp3m.gaia_model.apply_reference_domain):
    2p rows and out-of-domain 5p / 6p rows carry no PM information without detections and are not added,
  - is not a vetted QSO anchor of its table's anchors file (an undetected QSO informs nothing and is never a member),
  - has no faint (non-Gaia, negative id) star of the star list within MATCH_ARCSEC (that would be the SAME object entered twice:
    once with its detections and once with its Gaia prior; such stars are counted and NOT added -- see the report).
The rows go through the same column selection / renaming / domain cut as load_image_data_flc and are appended at the END of the
star catalogue (existing star indices unchanged), with column gaia_only = True (False for every other star) and every
<label>_tier column = 'gaia_only'.  The solver then builds their Gaia prior exactly as for every other Gaia star (same error
model spec, same corrected values incl. the parallax zero point, same field-mode coupling when modes are on).  Without field
modes they have K = 0 in every image: their posterior is their Gaia prior and they leave the image transformations unchanged.
"""
from __future__ import annotations

from bp3m.gaia_release import subdir as _gaia_subdir   # 12-02: <field>/Gaia (DR3) or <field>/Gaia_dr4 (DR4)
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

ENV = 'BP3M_GAIA_ONLY_STARS'
ENV_CENTRE = 'BP3M_GAIA_ONLY_CENTRE'
ENV_RADIUS = 'BP3M_GAIA_ONLY_RADIUS_DEG'
ENV_READMIT_DOMAIN = 'BP3M_READMIT_DOMAIN'
ENV_VETO_MISSING = 'BP3M_GAIA_ONLY_VETO_MISSING'     # pop fit: 'error' (default) or 'bar'
MATCH_ARCSEC = 0.5                                    # same-object test against the faint (non-Gaia) stars of the star list
TIER = 'gaia_only'

# the columns load_image_data_flc keeps (its _gaia_usecols); only those that are also in the star catalogue are used
_GAIA_USECOLS = {
    "SOURCE_ID", "source_id", "ra", "dec", "ra_error", "dec_error",
    "ra_dec_corr", "ra_parallax_corr", "ra_pmra_corr", "ra_pmdec_corr",
    "dec_parallax_corr", "dec_pmra_corr", "dec_pmdec_corr",
    "parallax", "parallax_error", "parallax_pmra_corr",
    "parallax_pmdec_corr", "pmra", "pmra_error", "pmra_pmdec_corr",
    "pmdec", "pmdec_error", "ref_epoch", "ruwe", "pseudocolour",
    "gmag", "gmag_error", "bpmag", "bpmag_error", "rpmag", "rpmag_error",
    "bp_rp", "bp_rp_error", "astrometric_excess_noise_sig", "v3_domain",
    "q0_sol", "q0_astrom_ok", "q0_ref_ok", "q0_clean", "q0_colour_ok", "q0_reason", "phot_class", "z_cstar", "n10", "n10_56", "d4k_status", "d4k_flags", "d4k_n10_low_conf", "d4k_k_pmra", "d4k_k_pmdec", "d4k_k_plx",   # 12-03: DR4 quality q0
}


def config_from_env() -> "dict | None":
    """The switch from the environment, or None when off.  Missing / malformed centre or radius = hard error (no default)."""
    if os.environ.get(ENV, '') != '1':
        return None
    c = os.environ.get(ENV_CENTRE, '').strip()
    r = os.environ.get(ENV_RADIUS, '').strip()
    if not c or not r:
        raise SystemExit(f'{ENV}=1 needs {ENV_CENTRE}=ra,dec and {ENV_RADIUS}=<deg> (no default region)')
    try:
        ra, dec = (float(v) for v in c.split(','))
        rad = float(r)
    except ValueError:
        raise SystemExit(f'{ENV_CENTRE}={c!r} / {ENV_RADIUS}={r!r}: expected "ra,dec" and a number (deg)')
    if not (np.isfinite(ra) and np.isfinite(dec) and np.isfinite(rad) and rad > 0 and -90 <= dec <= 90):
        raise SystemExit(f'{ENV_CENTRE}={c!r} / {ENV_RADIUS}={r!r}: out of range')
    return {'centre_ra': ra, 'centre_dec': dec, 'radius_deg': rad}


def readmit_domain_on() -> bool:
    """11-28 (audit E2): the re-admitted-row domain cut is unconditional; BP3M_READMIT_DOMAIN no longer switches it."""
    return True


def _sep_deg(ra1, dec1, ra0, dec0):
    ra1, dec1 = np.radians(np.asarray(ra1, float)), np.radians(np.asarray(dec1, float))
    ra0, dec0 = np.radians(ra0), np.radians(dec0)
    s = (np.sin((dec1 - dec0) / 2) ** 2 + np.cos(dec1) * np.cos(dec0) * np.sin((ra1 - ra0) / 2) ** 2)
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(s, 0, 1))))


def _sidecar(p: Path) -> dict:
    s = Path(str(p) + '.json')
    return json.loads(s.read_text()) if s.exists() else {}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def gaia_tables(data_root, field_name) -> "tuple[list[Path], str | None]":
    """The field's Gaia tables in precedence order (field files first, then the Euclid focal-plane list), and the model name.
    Same mapping as ground_join's re-admission, but every listed table must be the SAME kind of table as the field's (a model
    copy of the same model, built from the current canonical CSV), else hard error."""
    from bp3m.data_loader_flc import resolve_gaia_csvs
    data_root = Path(data_root)
    files, _ = resolve_gaia_csvs(data_root / field_name)
    files = [Path(f) for f in files]
    # 11-24 ev16 FIX: (\w+) could not match a model tag with dots (v3j2cand_1.1.0_kposf5edb8fa) -> RAW tables for the Euclid list
    mm = [re.search(r'_gaiacorr_(.+)\.csv$', str(f)) for f in files]
    model = mm[0].group(1) if mm and mm[0] else None
    if any(bool(m) != bool(model) for m in mm) or (model and any(m.group(1) != model for m in mm)):
        raise SystemExit(f'{ENV}: the field Gaia tables mix models / plain copies: {[f.name for f in files]}')
    eul = (Path(os.environ['BP3M_EUCLID_GAIA_LIST']) if os.environ.get('BP3M_EUCLID_GAIA_LIST')
           else data_root / field_name / _gaia_subdir() / f'{field_name}_gaia_files_euclid.json')
    if eul.exists():
        if model is None:
            from bp3m.gaia_model import override_files
            if override_files():
                raise SystemExit(f'{ENV}: the field uses override tables that are not model copies ({[f.name for f in files]}); '
                                 f'the Euclid Gaia list {eul.name} cannot be mapped to the same kind of table')
        have = {f.name for f in files}
        for e in json.loads(eul.read_text()):
            e = Path(e) if Path(e).is_absolute() else data_root / e
            # 12-03: release-aware copy (DR4: Gaia_dr4/corrected/<stem>_gaiacorr_tpb.csv, built if missing; DR3 unchanged)
            from bp3m.gaia_release import ensure_model_copy as _gr_copy, check_stamp as _gr_chk
            c = _gr_copy(e, model) if model else e
            if not model:
                _gr_chk(e, 'Euclid Gaia list table')
            if c.name in have:
                continue
            if not c.exists():
                raise FileNotFoundError(f'{ENV}: Euclid Gaia list entry without its table: {c}')
            files.append(c); have.add(c.name)
    from bp3m.gaia_release import is_dr4_copy_tag as _dr4tag
    if _dr4tag(model):                          # 12-03 DR4 (12-09 + d4k): every table a copy of its CURRENT DR4 source table (md5)
        from bp3m.gaia_zp import _md5 as _zp_md5
        from bp3m.gaia_release import check_stamp as _gr_chk
        _zp_want = 'tpb' if model == 'tpb' else 'd4k'
        for f in files:
            meta = _sidecar(f)
            src = Path(str(meta.get('source', '')))
            if meta.get('zp') != _zp_want or meta.get('gaia_release') != 'dr4':
                raise SystemExit(f'{ENV}: {f.name} is not a DR4 {_zp_want} copy')
            if _zp_want == 'd4k':
                __import__('bp3m.gaia_d4k', fromlist=['check_copy']).check_copy(f)
            if not src.exists() or _zp_md5(src) != meta.get('source_md5'):
                raise SystemExit(f'{ENV}: {f.name} was not built from the current {src} (md5); rebuild it')
            _gr_chk(f, f'{ENV} table')
        return files, model
    if model:                                   # every table: same model + calibration, built from the current canonical CSV
        ref = _sidecar(files[0])
        for f in files:
            meta = _sidecar(f)
            if meta.get('model') != model or meta.get('sha256_calibration') != ref.get('sha256_calibration'):
                raise SystemExit(f'{ENV}: {f.name} is not a {model} copy with the field table\'s calibration')
            src = f.resolve().parent.parent / str(meta.get('source_csv', ''))
            if not meta.get('source_csv') or not src.exists() or _sha256(src) != meta.get('sha256_source_csv'):
                raise SystemExit(f'{ENV}: {f.name} was not built from the current {meta.get("source_csv")} (sha256); rebuild it')
    return files, model


def _query_box(table: Path, model) -> dict:
    """The Gaia query (centre, width, height) a table was downloaded with (<canonical stem>.query.json)."""
    if __import__('bp3m.gaia_release', fromlist=['is_dr4_copy_tag']).is_dr4_copy_tag(model):   # DR4 copy: sidecar names the source
        canon = Path(_sidecar(table)['source'])
    else:
        canon = (table.resolve().parent.parent / _sidecar(table)['source_csv']) if model else table
    q = canon.with_name(canon.name[:-4] + '.query.json')
    if not q.exists():
        raise SystemExit(f'{ENV}: no query record {q.name} for {table.name} (cannot check that the region is covered)')
    d = json.loads(q.read_text())
    return {k: float(d[k]) for k in ('ra', 'dec', 'search_width', 'search_height')}


def _check_coverage(boxes, cfg):
    """Every point of the circle must lie inside at least one query box (0.1 % margin)."""
    ra0, dec0, r = cfg['centre_ra'], cfg['centre_dec'], cfg['radius_deg']
    th = np.linspace(0, 2 * np.pi, 721)
    # points on the circle (small-circle approximation is fine at the sub-arcsec level for r <~ few deg; exact offsets used)
    dec = dec0 + r * np.sin(th)
    ra = ra0 + r * np.cos(th) / np.cos(np.radians(dec))
    pts = np.c_[np.r_[ra, ra0], np.r_[dec, dec0]]
    inside = np.zeros(len(pts), bool)
    for b in boxes:
        dra = (pts[:, 0] - b['ra'] + 180.0) % 360.0 - 180.0
        inside |= ((np.abs(pts[:, 1] - b['dec']) <= 0.4995 * b['search_height'])
                   & (np.abs(dra) * np.cos(np.radians(pts[:, 1])) <= 0.4995 * b['search_width']))
    if not inside.all():
        raise SystemExit(f'{ENV}: the region (centre {ra0:.5f}, {dec0:+.5f}, radius {r} deg) extends beyond the Gaia query boxes of '
                         f'the tables in use ({len(boxes)} boxes); {int((~inside).sum())} of {len(pts)} test points outside -- '
                         f'reduce {ENV_RADIUS} or download a larger Gaia area')


def _anchor_ids(table: Path, model) -> set:
    """Vetted QSO anchors (is_qso_anchor) of one table: the model copy's own anchors file (same source CSV), else the canonical
    <prefix>_qso_anchors*.csv next to the table.  A table without its anchors file = hard error (no fallback).
    12-03 DR4: QSO vetting is unavailable on DR4 until P3 (Quaia is keyed by DR3 source_id; DR4_BP3M_DESIGN: DR4 runs use
    --no_qso_anchors), so a DR4 tpb table has no anchors file: no vetted-QSO exclusion (recorded as qso_exclusion in the info).
    An anchors file next to the DR4 source table, if one exists, is used."""
    if __import__('bp3m.gaia_release', fromlist=['is_dr4_copy_tag']).is_dr4_copy_tag(model):
        src = Path(_sidecar(table)['source'])
        m = re.match(r'^(.*)_G[0-9.]+_gaia', src.name)
        hits = sorted(src.parent.glob(f'{m.group(1)}_qso_anchors*.csv')) if m else []
        if not hits:
            return set()
        if len(hits) != 1:
            raise SystemExit(f'{ENV}: expected at most one QSO anchors file for {src.name}, found {[h.name for h in hits]}')
        a = pd.read_csv(hits[0], usecols=['source_id', 'is_qso_anchor'], dtype={'source_id': 'int64'})
        return set(a.source_id[a.is_qso_anchor.fillna(False).astype(bool)].astype(np.int64).tolist())
    if model:
        meta = _sidecar(table)
        hits = [a for a in sorted(table.resolve().parent.glob(f'*_qso_anchors_{model}.csv'))
                if _sidecar(a).get('source_csv') == meta.get('source_csv')
                and _sidecar(a).get('sha256_source_csv') == meta.get('sha256_source_csv')]
    else:
        m = re.match(r'^(.*)_G[0-9.]+_gaia', table.name)
        hits = sorted(table.parent.glob(f'{m.group(1)}_qso_anchors*.csv')) if m else []
    if len(hits) != 1:
        raise SystemExit(f'{ENV}: expected one QSO anchors file for {table.name}, found {[h.name for h in hits]}')
    a = pd.read_csv(hits[0], usecols=['source_id', 'is_qso_anchor'], dtype={'source_id': 'int64'})
    return set(a.source_id[a.is_qso_anchor.fillna(False).astype(bool)].astype(np.int64).tolist())


def add_gaia_only_stars(data_root, field_name, gaia_catalog: pd.DataFrame, cfg: dict):
    """Append the Gaia-only stars (see the module docstring) to gaia_catalog.  Returns (gaia_catalog, info)."""
    from bp3m.gaia_model import apply_reference_domain
    tables, model = gaia_tables(data_root, field_name)
    _check_coverage([_query_box(t, model) for t in tables], cfg)
    want = (set(gaia_catalog.columns) & _GAIA_USECOLS) | {'source_id', 'SOURCE_ID', 'ref_epoch', 'v3_domain'}
    frames = []
    for t in tables:
        d = __import__('bp3m.gaia_quality', fromlist=['read_gaia_csv']).read_gaia_csv(   # 12-03: one DR4 reader
            t, usecols=lambda c: c in want, dtype={'source_id': 'int64', 'SOURCE_ID': 'int64'}, what='Gaia-only table')
        frames.append(d.rename(columns={'SOURCE_ID': 'source_id'}))
    # precedence: the field table first, then the Euclid list in its order (the same source can carry slightly different
    # corrected values in different tables: 6p conditioning is sample dependent) -- dedup BEFORE a stable sort
    raw = (pd.concat(frames, ignore_index=True).dropna(subset=['ra', 'dec'])
           .drop_duplicates('source_id', keep='first').sort_values('source_id', kind='stable').reset_index(drop=True))
    n_rows = len(raw)
    raw = raw.rename(columns={'source_id': 'Gaia_id', 'ref_epoch': 'Gaia_time'})
    in_reg = _sep_deg(raw.ra, raw.dec, cfg['centre_ra'], cfg['centre_dec']) <= cfg['radius_deg']
    have = set(gaia_catalog['Gaia_id'].astype(np.int64).tolist())
    cand = raw[in_reg & ~raw.Gaia_id.isin(have).to_numpy()].reset_index(drop=True)
    n_in_reg = int(in_reg.sum())
    n_present = n_in_reg - len(cand)
    cand = apply_reference_domain(cand, f'{field_name} Gaia-only candidates')
    full = np.ones(len(cand), bool)
    for c in ('pmra', 'pmdec', 'parallax'):
        full &= np.isfinite(cand[c].to_numpy(float))
    dropped = cand['gaia_astrometry_dropped'].to_numpy(bool)
    is6 = np.isfinite(cand['pseudocolour'].to_numpy(float)) if 'pseudocolour' in cand.columns else np.zeros(len(cand), bool)
    n_2p = int((~full & ~dropped).sum()); n_dom = int(dropped.sum())
    qso = set()
    for t in tables:
        qso |= _anchor_ids(t, model)
    is_qso = cand.Gaia_id.isin(qso).to_numpy()
    keep = full & ~is_qso
    # same object as a faint (non-Gaia) star of the star list?  (positions at the Gaia epoch vs the faint star's mean position)
    faint = gaia_catalog[gaia_catalog['Gaia_id'] < 0]
    dup_faint = np.zeros(len(cand), bool)
    if len(faint) and keep.any():
        from scipy.spatial import cKDTree
        dec0 = np.radians(cfg['centre_dec'])
        fx = np.c_[faint.ra.to_numpy(float) * np.cos(dec0), faint.dec.to_numpy(float)] * 3600.0
        cx = np.c_[cand.ra.to_numpy(float) * np.cos(dec0), cand.dec.to_numpy(float)] * 3600.0
        dist, _ = cKDTree(fx).query(cx, distance_upper_bound=MATCH_ARCSEC)
        dup_faint = np.isfinite(dist)
    n_dup = int((keep & dup_faint).sum())
    keep &= ~dup_faint
    add = cand[keep].reset_index(drop=True)
    n0 = len(gaia_catalog)
    gc = gaia_catalog.copy()
    gc['gaia_only'] = False
    add = add.reindex(columns=gc.columns)
    add['gaia_only'] = True
    add['gaia_astrometry_dropped'] = False
    for c in gc.columns:
        if c.endswith('_tier'):
            add[c] = TIER
        elif c.endswith('_band') and gc[c].notna().any():
            add[c] = gc[c].dropna().iloc[0]
    for c in gc.columns:                       # keep the catalogue dtypes where the new rows allow it (ids stay int64)
        if gc[c].dtype == bool and add[c].notna().all():
            add[c] = add[c].astype(bool)
    add['Gaia_id'] = add['Gaia_id'].astype(np.int64)
    out = pd.concat([gc, add], ignore_index=True)
    out['Gaia_id'] = out['Gaia_id'].astype(np.int64)
    if out['Gaia_id'].duplicated().any():
        raise RuntimeError(f'{ENV}: duplicate Gaia_id after the addition (first {out.Gaia_id[out.Gaia_id.duplicated()].head(3).tolist()})')
    ids = add['Gaia_id'].to_numpy(np.int64)
    a6 = np.isfinite(add['pseudocolour'].to_numpy(float)) if 'pseudocolour' in add.columns else np.zeros(len(add), bool)
    info = {'centre_ra': cfg['centre_ra'], 'centre_dec': cfg['centre_dec'], 'radius_deg': cfg['radius_deg'],
            'tables': [str(t) for t in tables], 'model': model, 'n_table_rows': n_rows, 'n_in_region': n_in_reg,
            'n_already_in_star_list': n_present, 'n_added': int(len(add)), 'n_added_5p': int((~a6).sum()), 'n_added_6p': int(a6.sum()),
            'n_skipped_2p': n_2p, 'n_skipped_out_of_domain': n_dom, 'n_skipped_qso_anchor': int((full & is_qso).sum()),
            'n_skipped_same_as_faint_star': n_dup, 'match_arcsec': MATCH_ARCSEC, 'first_index': int(n0),
            **({'qso_exclusion': 'vetted QSO anchors of the DR4 tables where an anchors file exists; none otherwise (DR4 QSO vetting '
                                 'unavailable until P3)'} if model == 'tpb' else {}),
            'ids_sha256': hashlib.sha256(np.sort(ids).tobytes()).hexdigest()}
    print(f"  {ENV}=1: region ({cfg['centre_ra']:.5f}, {cfg['centre_dec']:+.5f}) r = {cfg['radius_deg']} deg over {len(tables)} Gaia "
          f"table(s): {n_in_reg} Gaia rows inside, {n_present} already in the star list; ADDED {len(add)} Gaia-only stars "
          f"({info['n_added_5p']} 5p, {info['n_added_6p']} 6p) with zero detections; not added: {n_2p} 2p, {n_dom} outside the "
          f"Gaia calibration domain, {info['n_skipped_qso_anchor']} vetted QSO anchors, {n_dup} within {MATCH_ARCSEC}\" of a faint "
          f"(non-Gaia) star of the star list [src_1116_gonly]")
    return out, info


def check_same_set(info: dict, rec: dict, where: str):
    """The pop fit's Gaia-only set must be the alignment's (when the alignment had them)."""
    for k in ('centre_ra', 'centre_dec', 'radius_deg'):
        if not np.isclose(float(info[k]), float(rec[k]), rtol=0, atol=1e-12):
            raise SystemExit(f'{where}: Gaia-only region {k} {info[k]} differs from the alignment\'s {rec[k]}')
    if info['ids_sha256'] != rec.get('ids_sha256'):
        raise SystemExit(f'{where}: the Gaia-only star set differs from the alignment\'s ({info["n_added"]} vs {rec.get("n_added")} '
                         f'stars): inputs changed since the alignment')


def mark_detection_free(solver, info) -> None:
    """Tell the solver that rows >= first_index have no detections (K = 0 in every image), so the (n_stars x 5 x n_r)
    propagation arrays are built for the detected rows only.  Off when Gaia field modes couple every source to z."""
    if info is None or info['n_added'] == 0 or getattr(solver, 'n_gz', 0):
        return
    n0 = int(info['first_index'])
    for img, d in solver._img_data.items():
        if d is not None and len(d['sidx']) and int(np.max(d['sidx'])) >= n0:
            raise RuntimeError(f'{ENV}: image {img} has a detection of a Gaia-only star (index >= {n0})')
    solver._gonly_start = n0
