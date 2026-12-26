"""
data_loader_master.py  —  BP3M v2 data loader from master_combined_v2.csv.

Reads the master HST cross-match catalog and builds BP3M input arrays that
include both Gaia-matched stars (with full Gaia prior) and HST-only stars
(with zero Gaia inverse covariance, Michalik parallax prior, 100 mas/yr PM
prior).

Intended for use with run_alignment_v2.py / V2AlignmentCallback.

Interface
---------
(images, stars_per_image, gaia_catalog, hst_only_mask) = load_master_v2(...)

This is the same (images, stars_per_image, gaia_catalog) triple expected by
BP3MSolver, augmented with hst_only_mask — a boolean array of length n_stars
that is True for synthetic HST-only rows in gaia_catalog.

HST-only source treatment
--------------------------
- Gaia_id : sequential negative int64 (e.g. -1, -2, ...) — never conflicts
  with positive Gaia source IDs.
- gaia_catalog row : ra/dec from ra_xmatch/dec_xmatch; pmra=pmdec=parallax=NaN;
  pseudocolour=NaN → solver classifies as gaia_2p → Michalik+100-mas/yr prior.
  ra_error=dec_error=1e6 → effectively flat position prior.
- use_for_alignment = False in stars_per_image → solver initialises use_for_fit=False.
  V2AlignmentCallback flips use_for_fit=True at iteration ≥ hst_enable_iter.

Detection set construction
---------------------------
For each source row in master_combined_v2.csv:
  - If pass2_hst_indices is populated: use it as the complete detection set
    (it supersedes the per-filter hst_indices_* columns, which are a subset).
  - Otherwise: union the hst_indices_* columns.
  - Remove any (sub_name, catalog_index) pair where sub_name appears in the
    outlier_images column.

Quality cuts applied at load time
-----------------------------------
HST-only sources must satisfy:
  sigma_pmra_xmatch < hst_max_pm_unc  (default 5 mas/yr)
  n_detect_fit >= hst_min_detect       (default 2)

Per-image cap:
  For each image, rank HST-only sources by sigma_pmra_xmatch and retain at
  most hst_max_per_image (default 1000).  Sources eliminated from an image
  lose that detection; if the remaining count drops below hst_min_detect the
  source is excluded entirely.

Detection uniqueness:
  Every (sub_name, catalog_index) pair must appear in at most one source row.
  An exception is raised if this invariant is violated.
"""

from __future__ import annotations

from bp3m.gaia_release import subdir as _gaia_subdir   # 12-02: <field>/Gaia (DR3) or <field>/Gaia_dr4 (DR4)
import glob
import os
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

def _ensure_bp3m():
    pass  # bp3m is installed as a package; no sys.path manipulation needed


# ── Constants ─────────────────────────────────────────────────────────────────
_MAX_SAT_FRAC      = 0.25   # matches data_loader_flc._MAX_SAT_FRAC
_MIN_POS_ERR_PX    = 0.05   # positional systematics floor (px), added in quadrature

# HST-only eligibility defaults
_HST_MAX_PM_UNC    = 5.0    # mas/yr — global quality cut
_HST_MIN_DETECT    = 2      # minimum detections after outlier removal + per-image cap
_HST_MAX_PER_IMAGE = 1000   # maximum HST-only sources contributing to any single image

# Gaia catalog columns to load
_GAIA_COLS = [
    "source_id", "ra", "dec", "ra_error", "dec_error", "ra_dec_corr",
    "ra_parallax_corr", "ra_pmra_corr", "ra_pmdec_corr",
    "dec_parallax_corr", "dec_pmra_corr", "dec_pmdec_corr",
    "parallax", "parallax_error", "parallax_pmra_corr", "parallax_pmdec_corr",
    "pmra", "pmra_error", "pmra_pmdec_corr", "pmdec", "pmdec_error",
    "ref_epoch", "ruwe", "pseudocolour", "gmag", "gmag_error",
    "bpmag", "bpmag_error", "rpmag", "rpmag_error", "bp_rp", "bp_rp_error",
    "astrometric_excess_noise_sig", "v3_domain",   # 11-11: v3_domain from model copies (reference domain cut)
    "q0_sol", "q0_astrom_ok", "q0_ref_ok", "q0_clean", "q0_colour_ok", "q0_reason", "phot_class", "z_cstar", "n10", "n10_56", "d4k_status", "d4k_flags", "d4k_n10_low_conf", "d4k_k_pmra", "d4k_k_pmdec", "d4k_k_plx",   # 12-03: DR4 quality q0
]

# Correlation and error columns that solver expects; filled with NaN if absent
_EXTRA_COLS = [
    "ra_dec_corr", "ra_parallax_corr", "ra_pmra_corr", "ra_pmdec_corr",
    "dec_parallax_corr", "dec_pmra_corr", "dec_pmdec_corr",
    "parallax_pmra_corr", "parallax_pmdec_corr", "pmra_pmdec_corr",
    "pmra_error", "pmdec_error", "parallax_error",
    "gmag_error", "bpmag", "bpmag_error", "rpmag", "rpmag_error",
]


# ── Helper functions ──────────────────────────────────────────────────────────

def _sub_name_to_base(sub_name: str) -> str:
    """Strip _hi/_lo CCD suffix to get the base image name."""
    for sfx in ("_lo", "_hi"):
        if sub_name.endswith(sfx):
            return sub_name[: -len(sfx)]
    return sub_name


def _parse_detections_column(val) -> list[tuple[str, int]]:
    """Parse 'sname:idx,sname:idx,...' into list of (sname, idx) pairs.

    The master catalog uses comma as the primary separator, but some rows
    also contain semicolons as a secondary separator (from the crossmatch
    pipeline writing inconsistently).  Both are handled here.
    """
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return []
    # Normalise: replace semicolons with commas, then split
    normalised = str(val).replace(";", ",")
    result = []
    for token in normalised.split(","):
        token = token.strip()
        if ":" not in token:
            continue
        sname, cidx_str = token.rsplit(":", 1)
        try:
            result.append((sname.strip(), int(cidx_str.strip())))
        except ValueError:
            continue
    return result


def _parse_outlier_images(val) -> set[str]:
    """Parse outlier_images column (comma- or semicolon-separated sub_names)."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return set()
    # Support both comma (current writer) and semicolon (legacy) separators.
    normalised = str(val).replace(";", ",")
    return {s.strip() for s in normalised.split(",") if s.strip()}


def _parse_det_chi2(val) -> dict[str, float]:
    """Parse det_chi2 column ('sname:chi2,...') into {sname: chi2} dict."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return {}
    result: dict[str, float] = {}
    for token in str(val).split(","):
        token = token.strip()
        if not token:
            continue
        parts = token.rsplit(":", 1)
        if len(parts) != 2:
            continue
        try:
            result[parts[0].strip()] = float(parts[1])
        except ValueError:
            continue
    return result


def _estimate_gmag(row: pd.Series,
                   color_offsets: dict[str, float] | None = None) -> float:
    """Estimate G magnitude from available HST magnitudes.

    color_offsets maps filter name → median(G − filter_mag) computed from
    Gaia-matched sources.  When provided the G estimate is filter_mag +
    offset; without it the HST magnitude is used directly (cap at 20).
    """
    _FILTER_COLS = (
        ("F606W", "mag_wmean_F606W"),
        ("F475W", "mag_wmean_F475W"),
        ("F435W", "mag_wmean_F435W"),
        ("F814W", "mag_wmean_F814W"),
        ("F555W", "mag_wmean_F555W"),
    )
    for filt, col in _FILTER_COLS:
        val = row.get(col, np.nan)
        if isinstance(val, (int, float)) and np.isfinite(float(val)):
            fmag = float(val)
            if color_offsets and filt in color_offsets:
                return fmag + color_offsets[filt]
            return min(fmag, 20.0)
    return 20.0


# ── Model-based position overrides (2026-10-04) ───────────────────────────────
# Galaxies measured with forward-modelled templates (egsf_fwd) instead of pypass PSF fits: per (base obs, catalog row),
# the model centre in RAW combined-frame pixels and its raw-pixel covariance.  Applied when the catalogue is loaded:
# x, y replaced; x_gdc/y_gdc moved by the catalogue's local GDC Jacobian (jac_*_gdc); covariance mapped through it.
# Everything downstream (learned GDC correction, floor, epoch distortion, sub-image split) is unchanged.
_POSITION_OVERRIDES: dict = {}


def set_position_overrides(table) -> int:
    """table: DataFrame / parquet path with obs_id, idx, x_fit, y_fit, cov_xx_px, cov_yy_px, cov_xy_px."""
    import pandas as _pd
    t = _pd.read_parquet(table) if isinstance(table, (str, Path)) else table
    _POSITION_OVERRIDES.clear()
    for r in t.itertuples():
        _POSITION_OVERRIDES.setdefault(str(r.obs_id), {})[int(r.idx)] = (float(r.x_fit), float(r.y_fit),
                                                                       float(r.cov_xx_px), float(r.cov_yy_px), float(r.cov_xy_px))
    return sum(len(v) for v in _POSITION_OVERRIDES.values())


def _apply_overrides(base: str, fd: dict | None, jac) -> int:
    ov = _POSITION_OVERRIDES.get(base)
    if not ov or fd is None or jac is None:
        return 0
    n = 0
    for ci, (xf, yf, cxx, cyy, cxy) in ov.items():
        if ci < 0 or ci >= len(fd["x"]):
            continue
        J = np.array([[jac[0][ci], jac[1][ci]], [jac[2][ci], jac[3][ci]]])
        d = np.array([xf - fd["x"][ci], yf - fd["y"][ci]])
        g = J @ d
        C = J @ np.array([[cxx, cxy], [cxy, cyy]]) @ J.T
        fd["x"][ci], fd["y"][ci] = xf, yf
        fd["x_gdc"][ci] += g[0]; fd["y_gdc"][ci] += g[1]
        fd["cov_xx"][ci], fd["cov_yy"][ci], fd["cov_xy"][ci] = C[0, 0], C[1, 1], C[0, 1]
        fd.setdefault("_override_rows", set()).add(int(ci))
        n += 1
    return n


# Per-band source split (2026-10-06).  HST-only sources whose master row is listed here (galaxy anchors) are split
# into one solver source per camera/filter band (DETECTOR/FILTER, e.g. WFC/F814W vs UVIS/F814W): each band's
# eGSF template has its own centre, so positions are only compared across epochs WITHIN a band (equivalent to a
# free per-band position offset).  The band with the most detections keeps the deterministic id -(si+1); the
# others get -(si+1) - k*BAND_ID_STRIDE (k = 1, 2, ...).  Bands with < 2 detections are dropped (no motion
# information).  BAND_SPLIT_IDS maps si -> [(Gaia_id, band, n_det), ...] for the caller (anchor priors).
BAND_ID_STRIDE = 10**9
_BAND_SPLIT_SI: set = set()
BAND_SPLIT_IDS: dict = {}
_BAND_CACHE: dict = {}


def set_band_split(source_indices) -> int:
    _BAND_SPLIT_SI.clear()
    _BAND_SPLIT_SI.update(int(s) for s in (source_indices or ()))
    BAND_SPLIT_IDS.clear()
    return len(_BAND_SPLIT_SI)


def _band_of(hst_root: Path, sub_name: str) -> str:
    base = _sub_name_to_base(sub_name)
    if base not in _BAND_CACHE:
        from astropy.io import fits
        from bp3m.data_loader_flc import find_image_dir, _image_file
        _d = find_image_dir(hst_root, base)
        h = fits.getheader(_image_file(_d, base) or _d / f"{base}_flc.fits", 0)
        # PUPIL covers JWST NIRISS imaging (FILTER=CLEAR, band in PUPIL)
        filt = next((str(h.get(k, '')).strip() for k in ('FILTER', 'PUPIL', 'FILTER1', 'FILTER2')
                     if str(h.get(k, '')).strip().upper().startswith('F')), '?')
        _BAND_CACHE[base] = f"{str(h.get('DETECTOR', '?')).strip()}/{filt}"
    return _BAND_CACHE[base]


def _split_recs_by_band(recs: list, hst_root: Path) -> list:
    out, n_split, n_pieces, n_dropped = [], 0, 0, 0
    for rec in recs:
        si = int(rec.get("source_index", -1))
        if rec["has_gaia"] or si not in _BAND_SPLIT_SI:
            out.append(rec)
            continue
        by_band: dict = {}
        for det in rec["detections"]:
            by_band.setdefault(_band_of(hst_root, det[0]), ([], []))[0].append(det)
        for det in rec.get("outlier_detections", []):
            by_band.setdefault(_band_of(hst_root, det[0]), ([], []))[1].append(det)
        order = sorted(by_band, key=lambda b: -len(by_band[b][0]))
        ids = []
        for k, band in enumerate(order):
            prim, outl = by_band[band]
            if len(prim) < 2:
                n_dropped += len(prim) + len(outl)
                continue
            piece = dict(rec)
            piece["detections"], piece["outlier_detections"] = prim, outl
            piece["Gaia_id"] = np.int64(-(si + 1) - len(ids) * BAND_ID_STRIDE)
            ids.append((int(piece["Gaia_id"]), band, len(prim)))
            out.append(piece)
        BAND_SPLIT_IDS[si] = ids
        n_split += len(ids) > 1
        n_pieces += len(ids)
    print(f"  Band split: {len(BAND_SPLIT_IDS)} listed sources -> {n_pieces} per-band sources "
          f"({n_split} span >1 band; {n_dropped} detections in single-detection bands dropped)")
    return out


def _load_fits_catalog(cat_path: Path) -> dict | None:
    """Load a _flc_catalog.fits file into numpy arrays. Returns None if missing."""
    if not cat_path.exists():
        return None
    with fits.open(cat_path, memmap=False) as h:
        tbl = h[1].data
        return {
            "x":      tbl["x"].astype(float),
            "y":      tbl["y"].astype(float),
            "x_gdc":  tbl["x_gdc"].astype(float),
            "y_gdc":  tbl["y_gdc"].astype(float),
            "cov_xx": tbl["cov_xx_gdc"].astype(float),
            "cov_yy": tbl["cov_yy_gdc"].astype(float),
            "cov_xy": tbl["cov_xy_gdc"].astype(float),
            "flux":    tbl["flux"].astype(float),
            "mag":     tbl["mag"].astype(float),
            "mag_gdc": tbl["mag_gdc"].astype(float),
            "qfit":   tbl["qfit"].astype(float),
            "n_sat":  tbl["n_sat"].astype(int),
            # learned GDC correction inputs (pos_corr_basis.bias reads x, y, chip_ext, mag, sky)
            "chip_ext": (tbl["chip_ext"].astype(int) if "chip_ext" in tbl.names
                         else np.where(tbl["y"] >= 2048, 4, 1)),
            # 11-29 (starHF3): the noise model's readout distance never uses an INFERRED chip_ext (hst_noise raises instead)
            "_chip_ext_in_catalog": "chip_ext" in tbl.names,
            # 11-29 (decision 10): per-extension detector offsets -> PHYSICAL chip (bp3m.chip_geometry)
            "_chip_y_offsets": __import__('bp3m.chip_geometry', fromlist=['offsets_from_header']).offsets_from_header(h[1].header),
            "sky":    (tbl["sky"].astype(float) if "sky" in tbl.names else None),
            "_jac":   (tuple(tbl[c].astype(float) for c in ("jac_xx_gdc", "jac_xy_gdc", "jac_yx_gdc", "jac_yy_gdc"))
                       if "jac_xx_gdc" in tbl.names else None),
        }


# ── Public entry point ────────────────────────────────────────────────────────

def load_master_v2(
    data_root,
    field_name: str,
    hst_max_pm_unc: float = _HST_MAX_PM_UNC,
    hst_min_detect: int = _HST_MIN_DETECT,
    hst_max_per_image: int = _HST_MAX_PER_IMAGE,
    pos_err_floor: float = _MIN_POS_ERR_PX,
    det_chi2_threshold: float | None = None,
    pos_corr_table: "str | Path | None" = None,
    priority_source_indices: "set[int] | None" = None,
    pos_corr_model: "str | Path | None" = None,
    min_stars_split_ccd: "int | None" = None,
    exclude_images: "set[str] | None" = None,
) -> tuple[dict, dict, pd.DataFrame, np.ndarray]:
    """
    Load BP3M v2 inputs from {field_dir}/hst_xmatch/master_combined_v2.csv.

    exclude_images : exposure names (obs ids) whose detections are dropped before loading
        (epoch / program subset tests, 2026-10-06); sources falling below hst_min_detect
        without Gaia are dropped like any other detection loss.

    pos_corr_model : learned GDC-residual model (bp3m --pos_corr_model), applied in memory
        exactly as the v1 loader does (data_loader_flc): bias evaluated per detection from
        its catalog row + FLC header, subtracted from x_gdc/y_gdc after any pos_corr_table
        and before the epoch-distortion term (2026-10-02; until then this path raised).

    priority_source_indices : master_combined_v2 row indices (e.g. a user member
        seed from notebook 08) that must survive the HST-only selection: they
        bypass the sigma_pmra quality cut and the per-image top-N cap (the
        sanity cuts |PM|<30 mas/yr, |plx|<5 mas and n_detect>=hst_min_detect
        still apply).  2026-09-17: without this the cap silently dropped
        ~90% of the And_VII / Leo_I / NGC_185 seed members.

    Parameters
    ----------
    data_root      : root output directory
    field_name     : field subdirectory name
    hst_max_pm_unc : global quality cut on sigma_pmra_xmatch for HST-only sources
    hst_min_detect : minimum detections after outlier removal + per-image cap
    hst_max_per_image : per-image cap on HST-only source count (ranked by sigma_pmra)
    pos_err_floor  : minimum positional uncertainty in pixels
    pos_corr_table : comma-separated pseudo-GDC npz table(s) (bp3m
        --pos_corr_table).  Applied IN MEMORY to the catalog positions of
        matching inst/det/filter images exactly as data_loader_flc does for
        the v1 solve; nothing on disk is modified.
    det_chi2_threshold : if set, exclude individual (star, image) detections whose
        per-detection chi2 from the Phase 4 fit exceeds this value.  Requires a
        ``det_chi2`` column in master_combined_v2.csv (written by
        hst_catalog_crossmatch.py ≥ current version).  Detections missing from
        det_chi2 (old catalogues) are kept.  Suggested value: 9.0 (≈3σ).

    Returns
    -------
    images : dict[sub_name -> meta dict]
        Image metadata dicts as returned by data_loader_flc._read_image_meta.
        Keys include _hi/_lo suffixes exactly as they appear in sub_names.
    stars_per_image : dict[sub_name -> pd.DataFrame]
        Per-image source tables.  HST-only sources have use_for_alignment=False.
    gaia_catalog : pd.DataFrame
        Rows 0..N_gaia-1 : real Gaia sources observed in these images.
        Rows N_gaia..N_gaia+N_hst-1 : synthetic HST-only rows (gaia_2p=True).
    hst_only_mask : (n_stars,) bool
        True for the synthetic HST-only rows in gaia_catalog.
    """
    if pos_corr_model is not None and str(pos_corr_model).lower() == 'none':
        pos_corr_model = None
    _ensure_bp3m()
    from bp3m.data_loader_flc import _read_image_meta  # private but stable
    from bp3m.data_loader_flc import find_image_dir, _image_file, _catalog_file

    data_root  = Path(data_root)
    field_dir  = data_root / field_name
    from bp3m.pipeline import result_dirs as _rd
    xmatch_dir = field_dir / _rd.xmatch()
    hst_root   = field_dir / "HST" / "mastDownload" / "HST"
    gaia_dir   = field_dir / _gaia_subdir()

    # ── Master catalog ────────────────────────────────────────────────────────
    master_path = xmatch_dir / "master_combined_v2.csv"
    if not master_path.exists():
        raise FileNotFoundError(f"master_combined_v2.csv not found: {master_path}")

    print(f"  Loading master catalog: {master_path}")
    # Read gaia_source_id directly as int64.  The column stores exact integer
    # strings (0 for HST-only, no NaN), so no float64 round-trip occurs.
    master = pd.read_csv(master_path, low_memory=False,
                         dtype={'gaia_source_id': np.int64})
    hst_idx_cols = [c for c in master.columns if c.startswith("hst_indices_")]

    # ── Real Gaia catalog ─────────────────────────────────────────────────────
    # Prefer the current run's sidecar file list over the glob (which would
    # concatenate every historical Gaia query in the directory).
    from bp3m.data_loader_flc import resolve_gaia_csvs
    gaia_files, _ = resolve_gaia_csvs(gaia_dir.parent)
    gaia_files = [str(f) for f in gaia_files]
    if not gaia_files:
        raise FileNotFoundError(f"No Gaia catalog files found in {gaia_dir}")

    # Read source_id as int64 for both column-name conventions.
    # Specifying both keys is safe: pandas silently ignores dtype entries
    # for columns that don't exist in the file.
    _gaia_id_dtype = {"source_id": np.int64, "SOURCE_ID": np.int64}
    # 12-22 (user: never read more than needed): only the Gaia rows of sources in the master catalogue are used below, so a DR4
    # table is read in row chunks and each chunk cut to those ids.  BP3M_V2_GAIA_FULL=1: the old whole-table read.
    from bp3m import gaia_quality as _gq_v2
    _want_v2 = (np.unique(master["gaia_source_id"].to_numpy(dtype=np.int64)) if "gaia_source_id" in master.columns else None)
    if (_want_v2 is not None and os.environ.get("BP3M_V2_GAIA_FULL") != "1"
            and all(_gq_v2.path_release(f) == "dr4" for f in gaia_files)):
        _parts_v2 = []; _n_v2 = 0
        for f in gaia_files:
            for _c in _gq_v2.read_gaia_csv_chunks(f, 100000, dtype=_gaia_id_dtype, what='v2 master Gaia table'):
                _c = _c.rename(columns={"SOURCE_ID": "source_id"}); _n_v2 += len(_c)
                _k = np.isin(_c["source_id"].to_numpy(dtype=np.int64), _want_v2)
                _parts_v2.append(_c[_k].copy() if _k.any() else _c.iloc[:0].copy())
        gaia_raw = pd.concat(_parts_v2, ignore_index=True).drop_duplicates("source_id")
        del _parts_v2
        print(f"  Gaia rows: {len(gaia_raw):,} of {_n_v2:,} kept (sources of the master catalogue)")
    else:
        gaia_raw = pd.concat(
            [__import__('bp3m.gaia_quality', fromlist=['read_gaia_csv']).read_gaia_csv(f, dtype=_gaia_id_dtype, what='v2 master Gaia table')
             .rename(columns={"SOURCE_ID": "source_id"})
             for f in gaia_files],
            ignore_index=True,
        ).drop_duplicates("source_id")

    gaia_real = (
        gaia_raw[__import__('bp3m.gaia_quality', fromlist=['keep_cols']).keep_cols(_GAIA_COLS, gaia_raw.columns)]   # 12-03: + DR4 carry
        .dropna(subset=["ra", "dec"])
        .sort_values("source_id")
        .drop_duplicates("source_id", keep="first")
        .reset_index(drop=True)
    )
    gaia_real.rename(columns={"source_id": "Gaia_id", "ref_epoch": "Gaia_time"}, inplace=True)
    # 11-11: Gaia astrometry of rows outside the model copy's calibration domain is not used (bp3m.gaia_model)
    from bp3m.gaia_model import apply_reference_domain as _gm_ref_domain
    gaia_real = _gm_ref_domain(gaia_real, "v2 master Gaia catalogue")

    gaia_id_set: set = set(gaia_real["Gaia_id"].values)

    # ── Compute color offsets G − filter_mag from Gaia-matched rows ───────────
    # Used to convert HST magnitudes to an estimated G magnitude for HST-only
    # sources, giving a realistic trend instead of a pileup at G=20.
    color_offsets: dict[str, float] = {}
    if "gaia_source_id" in master.columns and "gmag" in gaia_real.columns:
        _gaia_gmag = gaia_real.set_index("Gaia_id")["gmag"]
        _matched = master[master.get("has_gaia_match", pd.Series(False)).astype(bool)].copy()
        if len(_matched) == 0:
            # Fallback: rows with a valid gaia_source_id
            _matched = master[pd.to_numeric(
                master["gaia_source_id"], errors='coerce').notna()].copy()
        _matched_gid = pd.to_numeric(
            _matched["gaia_source_id"], errors='coerce').fillna(0).astype(np.int64)
        _matched_gmag = _matched_gid.map(_gaia_gmag)

        for _filt, _col in (("F606W", "mag_wmean_F606W"), ("F475W", "mag_wmean_F475W"),
                             ("F435W", "mag_wmean_F435W"), ("F814W", "mag_wmean_F814W"),
                             ("F555W", "mag_wmean_F555W")):
            if _col not in _matched.columns:
                continue
            _hst_mag = pd.to_numeric(_matched[_col], errors='coerce')
            _valid = np.isfinite(_hst_mag.values) & np.isfinite(_matched_gmag.values)
            if _valid.sum() >= 5:
                color_offsets[_filt] = float(np.median(
                    (_matched_gmag.values - _hst_mag.values)[_valid]))

    # ── Parse detections and classify sources ─────────────────────────────────
    print(f"  Parsing {len(master)} source rows...")

    # Pre-extract gaia_source_id as int64 BEFORE the iterrows loop.
    # iterrows() recasts int64 columns to float64 in mixed-dtype DataFrames
    # (confirmed pandas 3.0.2), which causes catastrophic precision loss for
    # 19-digit Gaia IDs.  Extracting the array first preserves exact int64 values.
    _gaia_src_ids = (master["gaia_source_id"].to_numpy(dtype=np.int64)
                     if "gaia_source_id" in master.columns
                     else np.zeros(len(master), dtype=np.int64))

    source_records: list[dict] = []

    # 12-22: plain per-row dicts of the columns the loop reads (iterrows built a Series over every column for each source)
    _loop_cols = [c for c in dict.fromkeys(['dec_xmatch', 'det_chi2', 'has_gaia_match', 'n_detect_fit', 'outlier_images', 'parallax_xmatch', 'pass2_hst_indices', 'pmdec_xmatch', 'pmra_xmatch', 'ra_xmatch', 'sigma_pmra_xmatch'] + list(hst_idx_cols)
                                           + ["mag_wmean_F606W", "mag_wmean_F475W", "mag_wmean_F435W", "mag_wmean_F814W", "mag_wmean_F555W"])
                  if c in master.columns]
    _loop_vals = [master[c].tolist() for c in _loop_cols]
    for row_i, _vals in enumerate(zip(*_loop_vals)):
        row = dict(zip(_loop_cols, _vals))
        # Select detection set: pass2_hst_indices supersedes hst_indices_*
        pass2 = _parse_detections_column(row.get("pass2_hst_indices", ""))
        if pass2:
            pairs = pass2
        else:
            pairs = []
            for col in hst_idx_cols:
                pairs.extend(_parse_detections_column(row.get(col, "")))
            # Deduplicate: first by exact (sub_name, cat_idx), then by sub_name.
            # A source should have at most one detection per image; if the same
            # sub_name appears with two different cat_idx values (matched to two
            # catalog entries in the same image), keep the first occurrence.
            seen_pair: set = set()
            seen_sub: set = set()
            deduped = []
            for p in pairs:
                if p in seen_pair:
                    continue
                seen_pair.add(p)
                if p[0] in seen_sub:
                    continue
                seen_sub.add(p[0])
                deduped.append(p)
            pairs = deduped

        # Phase 4 outliers: keep them in a SEPARATE list so they enter the
        # solver with use_for_alignment=False but are never discarded.
        # The BP3M EM loop can re-enable them (test-3 re-admission) if their
        # residuals are acceptable at the current transformation.
        _outlier_subs = set(_parse_outlier_images(row.get("outlier_images", "")))
        outlier_pairs = [(s, c) for s, c in pairs if s in _outlier_subs]
        pairs         = [(s, c) for s, c in pairs if s not in _outlier_subs]
        # Skip only if there are no detections at all (primary OR outlier).
        if not pairs and not outlier_pairs:
            continue

        # Remove detections whose Phase 4 per-detection chi2 exceeds threshold
        if det_chi2_threshold is not None:
            _det_chi2_map = _parse_det_chi2(row.get("det_chi2", ""))
            if _det_chi2_map:
                pairs = [
                    (s, c) for s, c in pairs
                    if _det_chi2_map.get(s, 0.0) <= det_chi2_threshold
                ]
            if not pairs:
                continue

        # Classify: has_gaia / gaia_id
        has_gaia = bool(row.get("has_gaia_match", False))
        gaia_id: np.int64 | None = None
        if has_gaia:
            # Use pre-extracted int64 array — iterrows() loses precision on 19-digit IDs.
            raw_id = int(_gaia_src_ids[row_i])
            try:
                gaia_id = np.int64(raw_id)
                if gaia_id == 0:
                    has_gaia = False
                elif gaia_id not in gaia_id_set:
                    print(f"  Warning: gaia_source_id {gaia_id} (row {row_i}) "
                          f"not in Gaia catalog — skipping source")
                    continue
            except (ValueError, TypeError):
                has_gaia = False

        source_records.append({
            "has_gaia":       has_gaia,
            "source_index":   int(row_i),   # row of master_combined_v2.csv
            "gaia_id":        gaia_id,
            "ra":             float(row["ra_xmatch"]),
            "dec":            float(row["dec_xmatch"]),
            "gmag":           _estimate_gmag(row, color_offsets=color_offsets),
            "sigma_pmra":     float(row.get("sigma_pmra_xmatch", np.inf)),
            "n_detect_fit":   int(row.get("n_detect_fit", len(pairs))),
            "detections":     pairs,           # primary (non-outlier) detections
            "outlier_detections": outlier_pairs,  # Phase-6 flagged; start inactive
            # Crossmatch PM estimates — used to seed v_survey when HST-only sources
            # are first enabled (avoids bulk-PM=0 bias pulling the transformation)
            "pmra_xmatch":    float(row.get("pmra_xmatch",  np.nan) or np.nan),
            "pmdec_xmatch":   float(row.get("pmdec_xmatch", np.nan) or np.nan),
            # Signed parallax, kept alongside the abs value below: it seeds the
            # diffuse-prior parallax mean when the source is enabled in v2.
            "parallax_xmatch": float(row.get("parallax_xmatch", np.nan) or np.nan),
            # PM magnitude and parallax from crossmatch (for HST-only quality cuts)
            "pm_abs_masyr":   float(np.hypot(
                float(row.get("pmra_xmatch",  0) or 0),
                float(row.get("pmdec_xmatch", 0) or 0))),
            "parallax_xmatch_abs": abs(float(row.get("parallax_xmatch", 0) or 0)),
            # Per-image Phase-6 chi2 values: {sub_name: chi2}.  Used by the
            # soft-weight IRLS to warm-start z weights without an extra solve.
            "det_chi2_by_img": _parse_det_chi2(row.get("det_chi2", "")),
        })

    n_gaia_srcs  = sum(1 for r in source_records if r["has_gaia"])
    n_hst_srcs   = sum(1 for r in source_records if not r["has_gaia"])
    print(f"  Parsed: {n_gaia_srcs} Gaia, {n_hst_srcs} HST-only sources")

    # ── Global quality cut for HST-only ──────────────────────────────────────
    # Thresholds for excluding implausibly large PM/parallax HST-only sources.
    # Large PM/plx are likely measurement artefacts (bad cross-matches, blends,
    # cosmic rays) that would torque the transformation if included.
    _HST_MAX_PM_ABS    = 30.0   # mas/yr  — total PM magnitude
    _HST_MAX_PLX_ABS   =  5.0   # mas     — absolute parallax
    _prio = set(int(i) for i in priority_source_indices) if priority_source_indices else set()
    eligible: list[dict] = []
    n_prio_seen = n_prio_elig = 0
    for rec in source_records:
        if rec["has_gaia"]:
            eligible.append(rec)
            continue
        _is_prio = rec["source_index"] in _prio
        n_prio_seen += _is_prio
        if ((_is_prio or rec["sigma_pmra"] < hst_max_pm_unc) and
              rec["n_detect_fit"] >= hst_min_detect and
              rec.get("pm_abs_masyr", 0.0) <= _HST_MAX_PM_ABS and
              rec.get("parallax_xmatch_abs", 0.0) <= _HST_MAX_PLX_ABS):
            eligible.append(rec)
            n_prio_elig += _is_prio

    n_elig_hst = sum(1 for r in eligible if not r["has_gaia"])
    print(f"  After global quality cut (σ_PM<{hst_max_pm_unc}, n≥{hst_min_detect}, "
          f"|PM|<{_HST_MAX_PM_ABS}, |plx|<{_HST_MAX_PLX_ABS}): "
          f"{n_elig_hst} HST-only eligible")

    # ── Per-image top-N cap for HST-only ──────────────────────────────────────
    # Build: sub_name → [(sigma_pmra, src_idx_in_eligible), ...]
    img_hst_candidates: dict[str, list[tuple[float, int]]] = {}
    for src_i, rec in enumerate(eligible):
        if not rec["has_gaia"]:
            for sub_name, _ in rec["detections"]:
                img_hst_candidates.setdefault(sub_name, []).append(
                    (rec["sigma_pmra"], src_i)
                )

    # For each image, retain only top hst_max_per_image HST-only sources
    image_include: dict[str, set[int]] = {}
    for sub_name, candidates in img_hst_candidates.items():
        candidates.sort(key=lambda t: t[0])
        image_include[sub_name] = {src_i for _, src_i in candidates[:hst_max_per_image]}
        if _prio:   # priority (seed) sources are exempt from the cap
            image_include[sub_name] |= {src_i for _, src_i in candidates
                                        if eligible[src_i]["source_index"] in _prio}

    # Apply cap: rebuild detection lists for HST-only sources
    valid_recs: list[dict] = []
    for src_i, rec in enumerate(eligible):
        if rec["has_gaia"]:
            valid_recs.append(rec)
            continue
        # Keep only detections in images where this source is in the top-N
        kept = [(s, c) for s, c in rec["detections"]
                if src_i in image_include.get(s, set())]
        if len(kept) >= hst_min_detect:
            new_rec = dict(rec)
            new_rec["detections"] = kept
            valid_recs.append(new_rec)

    n_valid_gaia = sum(1 for r in valid_recs if r["has_gaia"])
    n_valid_hst  = sum(1 for r in valid_recs if not r["has_gaia"])
    print(f"  After per-image cap (top-{hst_max_per_image}): "
          f"{n_valid_gaia} Gaia, {n_valid_hst} HST-only sources")
    if _prio:
        n_prio_kept = sum(1 for r in valid_recs if not r["has_gaia"] and r["source_index"] in _prio)
        print(f"  Priority (seed) HST-only sources: {len(_prio)} requested, {n_prio_seen} in master, "
              f"{n_prio_elig} pass sanity/n_detect, {n_prio_kept} kept (cap-exempt)")

    # ── Detection uniqueness: deduplicate (first-in-wins by quality order) ────
    # Sort valid_recs so that higher-quality sources claim their detections first.
    # Gaia sources first, then by n_detect_fit desc, then sigma_pmra asc.
    # This ensures that when the master catalog has degenerate duplicate rows
    # (sigma_pmra=NaN, n_detect_fit=0), the valid source keeps its detections.
    def _quality_key(r):
        gaia_first = 0 if r["has_gaia"] else 1
        ndet = -r.get("n_detect_fit", 0)      # higher n_detect first
        sigma = r.get("sigma_pmra", np.inf)    # lower sigma first
        return (gaia_first, ndet, sigma)

    valid_recs.sort(key=_quality_key)

    # Assign Gaia_ids (used for dedup tracking).  HST-only sources get a
    # DETERMINISTIC synthetic id -(source_index + 1): stable across quality-
    # gate settings and across tools, so member seeds and v2 use_for_fit
    # flags keyed on the master row always map to the same star.
    for rec in valid_recs:
        if rec["has_gaia"]:
            rec["Gaia_id"] = np.int64(rec["gaia_id"])
        else:
            rec["Gaia_id"] = np.int64(-(rec["source_index"] + 1))

    detection_owner: dict[tuple[str, int], np.int64] = {}
    dedup_recs: list[dict] = []
    n_stripped = 0
    for rec in valid_recs:
        clean_dets = []
        for det in rec["detections"]:
            if det not in detection_owner:
                detection_owner[det] = rec["Gaia_id"]
                clean_dets.append(det)
            else:
                n_stripped += 1
        if not rec["has_gaia"] and len(clean_dets) < hst_min_detect:
            continue  # source lost too many detections to conflicts
        new_rec = dict(rec)
        new_rec["detections"] = clean_dets
        dedup_recs.append(new_rec)

    if n_stripped > 0:
        print(f"  Deduplication: removed {n_stripped} conflicting detections "
              f"({len(valid_recs) - len(dedup_recs)} sources dropped below threshold)")
    valid_recs = dedup_recs

    if _BAND_SPLIT_SI:
        valid_recs = _split_recs_by_band(valid_recs, hst_root)

    # v2 (2026-10-07): sibling-predicted JWST frames without a Gaia match or an epoch anchor are excluded from the
    # solve -- they add no PM information and their 20-100 mas placement drags anchored siblings through the
    # visit links.  BP3M_KEEP_SIBLING_FRAMES=1 keeps them (diagnostics).
    try:
        import os as _os
        if _os.environ.get('BP3M_KEEP_SIBLING_FRAMES', '0') != '1':
            from bp3m.data_loader_flc import sibling_only_images as _sib_only
            _sib = _sib_only(field_dir)
            if _sib:
                print(f"  {len(_sib)} sibling-predicted JWST frame(s) without Gaia match / epoch anchor excluded from the v2 solve")
                exclude_images = set(str(x) for x in (exclude_images or [])) | _sib
    except Exception as _e_sib:
        print(f"  (sibling-only frame exclusion skipped: {_e_sib})")
    if exclude_images:
        _ex = {str(x) for x in exclude_images}; kept = []; n_drop_det = 0
        for rec in valid_recs:
            dets = [(sn, i) for sn, i in rec["detections"] if _sub_name_to_base(sn) not in _ex]
            n_drop_det += len(rec["detections"]) - len(dets)
            if not dets or (not rec["has_gaia"] and len(dets) < hst_min_detect):
                continue
            rec2 = dict(rec); rec2["detections"] = dets; kept.append(rec2)
        print(f"  exclude_images: {len(_ex)} exposures excluded -> {n_drop_det} detections dropped, "
              f"{len(valid_recs) - len(kept)} sources lost")
        valid_recs = kept

    # ── Load image metadata ───────────────────────────────────────────────────
    all_sub_names: set[str] = {s for rec in valid_recs for s, _ in rec["detections"]}

    images: dict[str, dict] = {}
    skipped_meta: list[str] = []
    base_meta_cache: dict[str, dict | None] = {}

    from tqdm import tqdm
    # visit-prealigned images (Gaia-failed, aligned to siblings on HST stars) take their metadata
    # from transformation_prealign.csv (same schema), like the CFHT relative-alignment path
    try:
        from bp3m.pipeline.visit_prealign import load_prealign
        _pre_df, _ = load_prealign(field_dir)
        _prealigned = set(_pre_df['image_name'].astype(str)) if _pre_df is not None else set()
        from bp3m.pipeline import result_dirs as _rd
        _v1x = Path(field_dir) / _rd.v1() / 'image_transformations.csv'
        if _prealigned and _v1x.exists():      # a v1 solution wins (its offsets refer to transformation.csv) ...
            from bp3m.pipeline.visit_prealign import epoch_override_names
            _override = epoch_override_names(_pre_df)          # ... except over an epoch anchor (failed/suspect xmatch)
            _prealigned -= ({_sub_name_to_base(n) for n in pd.read_csv(_v1x, usecols=['image_name'])['image_name'].astype(str)}
                            - _override)
    except Exception:
        _prealigned = set()
    try:        # JWST sibling-predicted frames (no Gaia match): their v1 solution refers to transformation_prealign.csv
        from bp3m.data_loader_flc import prealign_only_images as _pre_only_fn
        _jwst_pre = _pre_only_fn(field_dir)          # d4k-jwst: their prealign file is keyed (match_files.prealign_path)
        _prealigned = set(_prealigned) | _jwst_pre
    except Exception:
        _jwst_pre = set()
    for sub_name in tqdm(sorted(all_sub_names), desc="  Loading image metadata",
                         unit="img", dynamic_ncols=True):
        base = _sub_name_to_base(sub_name)
        if base not in base_meta_cache:
            img_dir = find_image_dir(hst_root, base)
            base_meta_cache[base] = _read_image_meta(
                img_dir, base, transformation_file=(__import__('bp3m.match_files', fromlist=['prealign_path']).prealign_path(img_dir).name
                                                    if base in _jwst_pre else
                                                    'transformation_prealign.csv' if base in _prealigned else None))
        meta = base_meta_cache[base]
        if meta is None:
            skipped_meta.append(sub_name)
        else:
            for sfx in ("_lo", "_hi"):
                if sub_name.endswith(sfx):
                    cp = meta.get(f"chip_pointing{sfx}")
                    if cp is not None:
                        meta = dict(meta)
                        meta["ra0"]  = cp["ra0"]
                        meta["dec0"] = cp["dec0"]
                        meta["Xo"]   = cp["Xo"]
                        meta["Yo"]   = cp["Yo"]
                    break
            images[sub_name] = meta

    if skipped_meta:
        print(f"  Warning: metadata missing for {len(skipped_meta)} sub-images "
              f"(skipped): {skipped_meta[:5]}{'...' if len(skipped_meta)>5 else ''}")

    valid_sub_names = set(images.keys())

    # ── Epoch-distortion correction from the v1 fit (None if not fitted) ─────
    _pos_corr = None
    if pos_corr_table is not None:
        from bp3m.pos_corr import PseudoGDCSet
        _pos_corr = PseudoGDCSet(pos_corr_table)
        print(f"  Pseudo-GDC corrections: {_pos_corr.summary}")
    _n_pc_imgs = 0
    _pcm, _pcm_hdr, _n_pcm_imgs = None, {}, 0
    if pos_corr_model is not None:
        from bp3m.pos_corr_basis import make_pos_corr
        _pcm = make_pos_corr(str(pos_corr_model))
        print(f"  Learned GDC correction (pos_corr_model): {_pcm.summary}")

    from bp3m.epoch_distortion import EpochDistortion
    from bp3m.pipeline import result_dirs as _rd
    _v1_dir = Path(data_root) / field_name / _rd.v1()
    _ed_obj = EpochDistortion.load(_v1_dir)
    if _ed_obj is None:                     # 11-28 (audit F15): no silent uncorrected fallback when v1 had the correction
        try:
            _v1c = json.loads((_v1_dir / 'run_config.json').read_text())
        except FileNotFoundError:
            _v1c = {}
        if _v1c.get('fit_epoch_distortion') and int(_v1c.get('n_epoch_dist_groups', 1) or 0) > 0:
            raise SystemExit(f"load_master_v2: {_v1_dir.name} fitted the epoch distortion but its D correction could not "
                             f"be loaded")
    _ed_abcd: dict[str, tuple] = {}
    if _ed_obj is not None:
        _xdf_ed = pd.read_csv(_v1_dir / 'image_transformations.csv')
        _ed_abcd = {str(r.image_name): (r.a, r.b, r.c, r.d)
                    for r in _xdf_ed.itertuples()}
        print(f"  epoch-distortion: applying v1 D correction "
              f"({_ed_obj.n_groups()} groups) to master detections")

    # ── Load FITS catalogs (cached per base image) ────────────────────────────
    fits_cache: dict[str, dict | None] = {}
    psf_hw_cache: dict[str, int] = {}

    def _get_fits(sub_name: str) -> tuple[dict | None, int]:
        base = _sub_name_to_base(sub_name)
        if base not in fits_cache:
            _idir = find_image_dir(hst_root, base)
            cat_path = _catalog_file(_idir, base) or _idir / f"{base}_flc_catalog.fits"
            fits_cache[base] = _load_fits_catalog(cat_path)
            if _POSITION_OVERRIDES and fits_cache[base] is not None:
                _n_ov = _apply_overrides(base, fits_cache[base], fits_cache[base].get("_jac"))
                if _n_ov:
                    print(f"    position overrides (model-based galaxy centres): {base}: {_n_ov} rows")
            psf_path = find_image_dir(hst_root, base) / "psf_params.json"
            if psf_path.exists():
                with open(psf_path) as f:
                    hw = int(json.load(f).get("half_width", 3))
            else:
                hw = 3
            psf_hw_cache[base] = hw
        return fits_cache[base], psf_hw_cache[base]

    # ── Group detections by sub_name ──────────────────────────────────────────
    # Track (sub_name, Gaia_id) → cat_idx to detect duplicate assignments.
    _img_gaia_seen: dict[tuple[str, np.int64], int] = {}
    img_records: dict[str, list[dict]] = {}
    for rec in valid_recs:
        _chi2_by_img = rec.get("det_chi2_by_img", {})
        # Primary (non-outlier) detections
        for sub_name, cat_idx in rec["detections"]:
            if sub_name not in valid_sub_names:
                continue
            _key = (sub_name, rec["Gaia_id"])
            if _key in _img_gaia_seen:
                _prev_ci = _img_gaia_seen[_key]
                _tag = f"gaia_id={rec['Gaia_id']}" if rec["has_gaia"] else f"hst_id={rec['Gaia_id']}"
                print(f"  WARNING: duplicate ({_tag}) in {sub_name}: "
                      f"cat_idx={_prev_ci} (primary) and cat_idx={cat_idx} (primary) "
                      f"— keeping first, dropping second")
                continue
            _img_gaia_seen[_key] = cat_idx
            img_records.setdefault(sub_name, []).append({
                "Gaia_id":      rec["Gaia_id"],
                "cat_idx":      cat_idx,
                "is_gaia":      rec["has_gaia"],
                "is_outlier":   False,
                "det_chi2_val": _chi2_by_img.get(sub_name, np.nan),
            })
        # Outlier detections: included but flagged inactive at startup
        for sub_name, cat_idx in rec.get("outlier_detections", []):
            if sub_name not in valid_sub_names:
                continue
            _key = (sub_name, rec["Gaia_id"])
            if _key in _img_gaia_seen:
                _prev_ci = _img_gaia_seen[_key]
                _tag = f"gaia_id={rec['Gaia_id']}" if rec["has_gaia"] else f"hst_id={rec['Gaia_id']}"
                print(f"  WARNING: duplicate ({_tag}) in {sub_name}: "
                      f"cat_idx={_prev_ci} (primary) and cat_idx={cat_idx} (outlier) "
                      f"— keeping first, dropping outlier")
                continue
            _img_gaia_seen[_key] = cat_idx
            img_records.setdefault(sub_name, []).append({
                "Gaia_id":      rec["Gaia_id"],
                "cat_idx":      cat_idx,
                "is_gaia":      rec["has_gaia"],
                "is_outlier":   True,
                "det_chi2_val": _chi2_by_img.get(sub_name, np.nan),
            })

    # ── Build per-image DataFrames ────────────────────────────────────────────
    stars_per_image: dict[str, pd.DataFrame] = {}
    skipped_fits: list[str] = []

    for sub_name in tqdm(sorted(img_records.keys()), desc="  Loading image catalogs",
                         unit="img", dynamic_ncols=True):
        recs_img = img_records[sub_name]
        fits_data, half_width = _get_fits(sub_name)
        if fits_data is None:
            skipped_fits.append(sub_name)
            continue

        n = len(recs_img)
        window_area = (2 * half_width + 1) ** 2
        n_cat = len(fits_data["x"])

        gaia_ids    = np.empty(n, dtype=np.int64)
        X           = np.full(n, np.nan)
        Y           = np.full(n, np.nan)
        X_orig      = np.full(n, np.nan)
        Y_orig      = np.full(n, np.nan)
        x_err       = np.ones(n)
        y_err       = np.ones(n)
        xy_cor      = np.zeros(n)
        qfit_arr    = np.full(n, -1.0)
        mag_arr     = np.full(n, np.nan)
        is_gaia     = np.zeros(n, dtype=bool)
        ok_sat      = np.zeros(n, dtype=bool)
        is_outlier  = np.zeros(n, dtype=bool)   # Phase 6-flagged outlier
        det_chi2_arr = np.full(n, np.nan)        # Phase 6 per-detection chi2
        flux_arr    = np.full(n, np.nan)
        cidx        = np.full(n, -1, dtype=int)

        # positional floor in this image's own pixels (pos_err_floor may be per telescope)
        if isinstance(pos_err_floor, dict):
            _mt = (base_meta_cache.get(_sub_name_to_base(sub_name)) or {}).get("telescope", "HST")
            _floor_img = float(pos_err_floor.get(str(_mt).upper(), pos_err_floor.get("HST", _MIN_POS_ERR_PX)))
        else:
            _floor_img = float(pos_err_floor)

        for k, r in enumerate(recs_img):
            ci = r["cat_idx"]
            gaia_ids[k]   = r["Gaia_id"]
            is_gaia[k]       = r["is_gaia"]
            is_outlier[k]    = r.get("is_outlier", False)
            det_chi2_arr[k]  = r.get("det_chi2_val", np.nan)

            if ci < 0 or ci >= n_cat:
                continue  # leaves NaN X/Y → filtered out below

            cxx = fits_data["cov_xx"][ci]
            cyy = fits_data["cov_yy"][ci]
            cxy = fits_data["cov_xy"][ci]
            sx = np.sqrt(max(cxx, 0.0) + _floor_img**2)
            sy = np.sqrt(max(cyy, 0.0) + _floor_img**2)
            denom = sx * sy
            rho = float(np.clip(cxy / denom if denom > 0 else 0.0, -0.9999, 0.9999))

            cidx[k]      = ci
            X[k]         = fits_data["x_gdc"][ci]
            Y[k]         = fits_data["y_gdc"][ci]
            # (epoch-distortion correction applied vectorised below)
            X_orig[k]    = fits_data["x"][ci]
            Y_orig[k]    = fits_data["y"][ci]
            x_err[k]     = sx
            y_err[k]     = sy
            xy_cor[k]    = rho
            qfit_arr[k]  = fits_data["qfit"][ci]
            mag_arr[k]   = fits_data["mag"][ci]
            flux_arr[k]  = fits_data["flux"][ci]
            ok_sat[k]    = (fits_data["n_sat"][ci] / window_area) < _MAX_SAT_FRAC

        # 11-27: HST noise model (bp3m.hst_noise, v13c round-1 noise): covered keys get
        # k^2 (C + 1e-6) + c_floor + floor^2 instead of C + floor^2 (same as the v1 loader)
        from bp3m.hst_noise import covers as _hn_covers, covariance as _hn_cov
        _meta_hn = images.get(sub_name)
        if _meta_hn is not None and _hn_covers(_meta_hn.get("instrument", ""), _meta_hn.get("detector", ""), _meta_hn.get("filter", "")):
            _ok = cidx >= 0
            # 11-28 (audit H15): position-OVERRIDE rows (eGSF forward-model galaxy centres, --position_overrides) carry the
            # override's own CALIBRATED covariance; the starH k^2(mag) scaling was fitted on pypass PSF-fit stellar
            # covariances and does not describe a template fit, so it is NOT applied to them: they keep catalogue
            # (override) covariance + pos_err_floor^2, exactly as before the noise model existed.
            _ovr = fits_data.get("_override_rows") if fits_data is not None else None
            if _ovr:
                _is_ov = np.isin(cidx, np.fromiter(_ovr, dtype=int)) & _ok
                if _is_ov.any():
                    _ok = _ok & ~_is_ov
                    print(f"    hst_noise: {sub_name}: {int(_is_ov.sum())} position-override row(s) keep their calibrated "
                          f"covariance + floor (noise k^2 not applied to template-fit centres)")
            if _ok.any():
                _ci = cidx[_ok]
                _cxx, _cyy, _cxy = _hn_cov(_meta_hn, fits_data["mag"][_ci], fits_data["cov_xx"][_ci],
                                           fits_data["cov_yy"][_ci], fits_data["cov_xy"][_ci], pos_err_floor,
                                           # 11-29 (starHF3): RAW catalogue x, y, chip_ext (override rows are excluded above)
                                           x=fits_data["x"][_ci], y=fits_data["y"][_ci],
                                           chip=(fits_data["chip_ext"][_ci] if fits_data.get("_chip_ext_in_catalog") else None),
                                           offsets=fits_data.get("_chip_y_offsets"))
                x_err[_ok] = np.sqrt(_cxx); y_err[_ok] = np.sqrt(_cyy)
                _den = x_err[_ok] * y_err[_ok]
                xy_cor[_ok] = np.clip(np.where(_den > 0, _cxy / np.where(_den > 0, _den, 1.0), 0.0), -0.9999, 0.9999)

        # Pseudo-GDC centroid correction (PSF-model bias), same tables and
        # same in-memory application as the v1 loader (data_loader_flc): the
        # bias is evaluated at the raw (x, y, flux) and subtracted from x_gdc.
        if _pos_corr is not None:
            _meta_pc = images.get(sub_name)
            _fin = np.isfinite(X) & np.isfinite(Y)
            if _meta_pc is not None and _fin.any():
                _mjd = float(_meta_pc.get("hst_time_mjd", 0.0))
                _ts = _pos_corr.match(_meta_pc.get("instrument", ""),
                                      _meta_pc.get("detector", ""),
                                      _meta_pc.get("filter", ""), _mjd)
                if _ts:
                    _n_pc_imgs += 1
                for _t in (_ts or []):
                    _bx, _by = _t.bias(X_orig[_fin], Y_orig[_fin], flux_arr[_fin], _mjd)
                    X[_fin] = X[_fin] - _bx
                    Y[_fin] = Y[_fin] - _by

        # Learned GDC correction (same per-row evaluation and sign as data_loader_flc)
        if _pcm is not None:
            _base = _sub_name_to_base(sub_name)
            _sel = np.isfinite(X) & np.isfinite(Y) & (cidx >= 0)
            if _sel.any():
                if _base not in _pcm_hdr:
                    _ipath = _image_file(find_image_dir(hst_root, _base), _base)
                    # the learned GDC model is HST-only: no correction for JWST exposures
                    from astropy.io import fits as _fits_pcm
                    _inst = str(_fits_pcm.getheader(_ipath, 0).get('INSTRUME', '')).strip().upper() if _ipath else ''
                    _pcm_hdr[_base] = (_pcm.read_header(_ipath)
                                       if _ipath is not None and _inst not in ('NIRCAM', 'NIRISS', 'MIRI') else None)
                _ci = cidx[_sel]
                _cols = [fits_data["x"][_ci], fits_data["y"][_ci], fits_data["chip_ext"][_ci], fits_data["mag"][_ci]]
                _names = ["x", "y", "chip_ext", "mag"]
                if fits_data.get("sky") is not None:
                    _cols.append(fits_data["sky"][_ci]); _names.append("sky")
                if _pcm_hdr[_base] is not None:
                    _mb = _pcm.bias(np.rec.fromarrays(_cols, names=_names), _pcm_hdr[_base])
                    from bp3m.pos_corr_basis import record_status as _pc_rec      # 11-28 (H9): per-image outcome
                    _pc_rec(images.get(sub_name), _pcm, _mb)
                else:   # JWST exposure: the learned GDC model is HST-only
                    _mb = None
                if _mb is not None:
                    X[_sel] = X[_sel] - _mb[0]
                    Y[_sel] = Y[_sel] - _mb[1]
                    _n_pcm_imgs += 1

        # Epoch-distortion correction from the v1 fit (x' = x + R^{-1} B d):
        # keeps the v2 solve consistent with a v1 fit that modelled X r + B d.
        if _ed_obj is not None and _ed_obj.has(sub_name) and sub_name in _ed_abcd:
            _fin = np.isfinite(X) & np.isfinite(Y)
            if _fin.any():
                _meta_ed = images.get(sub_name, {})
                _Xo = float(_meta_ed.get('Xo', 2048.0))
                _Yo = float(_meta_ed.get('Yo', 2048.0))
                _corr = _ed_obj.detector_correction(
                    sub_name, X[_fin] - _Xo, Y[_fin] - _Yo, _ed_abcd[sub_name])
                X[_fin] = X[_fin] + _corr[:, 0]
                Y[_fin] = Y[_fin] + _corr[:, 1]

        ok_pos = np.isfinite(X) & np.isfinite(Y)

        # Per-detection official-GDC Jacobian d(x_gdc,y_gdc)/d(x,y) and chip (CTE phase v2 maps raw-detector CTE
        # shifts into the GDC frame with these; 2026-10-06).  NaN when the catalogue predates the jac columns.
        _jcols = {c: np.full(n, np.nan) for c in ("jac_xx_gdc", "jac_xy_gdc", "jac_yx_gdc", "jac_yy_gdc")}
        _chip = np.full(n, -1, dtype=int)
        _okc = cidx >= 0
        if _okc.any():
            if fits_data.get("_jac") is not None:
                for _c, _a in zip(_jcols, fits_data["_jac"]):
                    _jcols[_c][_okc] = np.asarray(_a, float)[cidx[_okc]]
            if fits_data.get("chip_ext") is not None:
                _chip[_okc] = np.asarray(fits_data["chip_ext"], int)[cidx[_okc]]
        # 11-29 (decision 10): the PHYSICAL chip (1 bottom / 4 top; a single-extension top-chip subarray has chip_ext 1)
        _chip_phys = np.full(n, -1, dtype=int)
        if _okc.any() and fits_data is not None:
            _m_cp = images.get(sub_name) or {}
            from bp3m.chip_geometry import physical_chip as _phys_chip
            _chip_phys[_okc] = _phys_chip((_m_cp.get("instrument", ""), _m_cp.get("detector", "")),
                                          _chip[_okc] if fits_data.get("_chip_ext_in_catalog") else None,
                                          np.asarray(fits_data["y"], float)[cidx[_okc]], fits_data.get("_chip_y_offsets"))[0]

        # use_for_alignment: True for Gaia sources that pass position/saturation
        # quality cuts AND were NOT flagged as Phase 6 astrometric outliers.
        # use_for_align_init_flag: True even for Phase-6 outliers — they are real
        # Gaia detections, just temporarily inactive.  The BP3M EM loop can
        # re-enable them via test-3 re-admission if their residuals improve.
        use_for_align_full = is_gaia & ok_pos & ok_sat          # without outlier filter
        use_for_align      = use_for_align_full & ~is_outlier   # initial fit flag
        # Detection-level bad-data mask, independent of Gaia status: finite position, not
        # saturated, not a Phase-6 outlier, valid PSF fit (q_hst > 0).  HST-only detections
        # that the v2 enable step or a member seed admits must pass it (user 2026-10-12).
        det_quality_ok     = ok_pos & ok_sat & ~is_outlier & (qfit_arr > 0)

        df = pd.DataFrame({
            "Gaia_id":                 gaia_ids,
            "X":                       X,
            "Y":                       Y,
            "X_orig":                  X_orig,
            "Y_orig":                  Y_orig,
            "x_hst_err":               x_err,
            "y_hst_err":               y_err,
            "xy_hst_corr":             xy_cor,
            "q_hst":                   qfit_arr,
            "mag":                     mag_arr,
            "use_for_alignment":       use_for_align,
            "use_for_align_init_flag": use_for_align_full,
            "use_for_fit":             use_for_align,
            "det_quality_ok":          det_quality_ok,
            "det_chi2":                det_chi2_arr,
            "chip_ext":                _chip,
            "chip_phys":               _chip_phys,
            **_jcols,
        })

        df = df[ok_pos].reset_index(drop=True)
        if len(df) > 0:
            stars_per_image[sub_name] = df

    if _pos_corr is not None:
        print(f"  Pseudo-GDC corrections applied to {_n_pc_imgs}/{len(stars_per_image)} sub-images")
    if _pcm is not None:
        print(f"  Learned GDC correction applied to {_n_pcm_imgs}/{len(stars_per_image)} sub-images")
    if skipped_fits:
        print(f"  Warning: FITS catalog missing for {len(skipped_fits)} sub-images "
              f"(skipped): {skipped_fits[:5]}{'...' if len(skipped_fits)>5 else ''}")

    # ── Merge _hi/_lo pairs with too few Gaia alignment stars ────────────────
    # A chip split is only kept when BOTH halves have ≥ _MIN_GAIA_PER_CHIP
    # Gaia-matched (use_for_alignment=True) stars.  Chips with fewer stars are
    # combined into a single unsplit image so the transformation is not under-
    # constrained.  HST-only stars do NOT count toward this threshold.
    _MIN_GAIA_PER_CHIP = int(min_stars_split_ccd) if min_stars_split_ccd else 20   # v1's min_stars_split_ccd
    bases_with_split = set()
    for sname in list(stars_per_image.keys()):
        if sname.endswith("_hi") or sname.endswith("_lo"):
            bases_with_split.add(sname[:-3])

    n_merged = 0
    for base in sorted(bases_with_split):
        hi_name = base + "_hi"
        lo_name = base + "_lo"
        df_hi = stars_per_image.get(hi_name)
        df_lo = stars_per_image.get(lo_name)

        # Count Gaia alignment stars in each half
        n_gaia_hi = int(df_hi["use_for_alignment"].sum()) if df_hi is not None else 0
        n_gaia_lo = int(df_lo["use_for_alignment"].sum()) if df_lo is not None else 0

        if n_gaia_hi < _MIN_GAIA_PER_CHIP or n_gaia_lo < _MIN_GAIA_PER_CHIP:
            # Merge: combine both halves under the base image name
            parts = [d for d in [df_hi, df_lo] if d is not None]
            if not parts:
                continue
            merged_df = pd.concat(parts, ignore_index=True)
            # Remove duplicate Gaia_ids (keep first; both halves share the same
            # FITS catalog so there should be no genuine duplicates here)
            merged_df = merged_df.drop_duplicates(subset="Gaia_id", keep="first")
            stars_per_image[base] = merged_df
            # Use the base meta (same dict for both halves)
            if base not in images and hi_name in images:
                images[base] = images[hi_name]
            for sname in [hi_name, lo_name]:
                stars_per_image.pop(sname, None)
                images.pop(sname, None)
            n_merged += 1

    if n_merged > 0:
        print(f"  Merged {n_merged} _hi/_lo pair(s) with <{_MIN_GAIA_PER_CHIP} "
              f"Gaia alignment stars per chip into unsplit images.")

    # ── Build gaia_catalog ────────────────────────────────────────────────────
    # Determine which Gaia IDs are actually used (some may have been lost due to
    # missing FITS catalogs or metadata)
    used_gaia_ids: set[np.int64] = set()
    for df in stars_per_image.values():
        used_gaia_ids.update(df["Gaia_id"].values)

    gaia_used_ids_real = used_gaia_ids & gaia_id_set
    gaia_real_subset = (
        gaia_real[gaia_real["Gaia_id"].isin(gaia_used_ids_real)]
        .copy()
        .reset_index(drop=True)
    )
    _gid_to_srcidx = {int(r["Gaia_id"]): int(r["source_index"])
                      for r in valid_recs if r["has_gaia"]}
    gaia_real_subset["source_index"] = np.array(
        [_gid_to_srcidx.get(int(g), -1) for g in gaia_real_subset["Gaia_id"]],
        dtype=np.int64)

    # Collect surviving HST-only records (Gaia_id < 0 and present in some image)
    hst_only_survivors = [
        rec for rec in valid_recs
        if not rec["has_gaia"] and rec["Gaia_id"] in used_gaia_ids
    ]

    n_gaia_final = len(gaia_real_subset)
    n_hst_final  = len(hst_only_survivors)

    if n_hst_final > 0:
        hst_rows = pd.DataFrame({
            "Gaia_id":      [r["Gaia_id"] for r in hst_only_survivors],
            "source_index": np.array([r["source_index"]
                                      for r in hst_only_survivors], np.int64),
            "ra":           [r["ra"]      for r in hst_only_survivors],
            "dec":          [r["dec"]     for r in hst_only_survivors],
            "Gaia_time":    [__import__('bp3m.gaia_release', fromlist=['current']).current().ref_epoch] * n_hst_final,
            "gmag":         [r["gmag"]    for r in hst_only_survivors],
            # NaN PM/parallax → solver classifies as gaia_2p (flat PM prior)
            "pmra":         [np.nan] * n_hst_final,
            "pmdec":        [np.nan] * n_hst_final,
            "parallax":     [np.nan] * n_hst_final,
            # Large position errors → flat position prior
            "ra_error":     [1e6] * n_hst_final,
            "dec_error":    [1e6] * n_hst_final,
            # NaN ruwe → treated as trustworthy in _cache_gaia
            "ruwe":         [np.nan] * n_hst_final,
            # NaN pseudocolour → not 6p
            "pseudocolour": [np.nan] * n_hst_final,
            # Crossmatch PM seed — used to init v_survey when these sources are enabled
            "pmra_xmatch":  [r.get("pmra_xmatch",  np.nan) for r in hst_only_survivors],
            "pmdec_xmatch": [r.get("pmdec_xmatch", np.nan) for r in hst_only_survivors],
            "parallax_xmatch": [r.get("parallax_xmatch", np.nan)
                                for r in hst_only_survivors],
        })
        gaia_catalog = pd.concat([gaia_real_subset, hst_rows], ignore_index=True)
    else:
        gaia_catalog = gaia_real_subset.copy()

    # Fill in any missing columns that the solver expects
    for col in _EXTRA_COLS:
        if col not in gaia_catalog.columns:
            gaia_catalog[col] = np.nan

    if "Gaia_time" not in gaia_catalog.columns:
        gaia_catalog["Gaia_time"] = __import__('bp3m.gaia_release', fromlist=['current']).current().ref_epoch

    # hst_only_mask aligned to gaia_catalog index
    hst_only_mask = np.zeros(len(gaia_catalog), dtype=bool)
    hst_only_mask[n_gaia_final:] = True

    # ── Final summary ─────────────────────────────────────────────────────────
    n_images  = len(stars_per_image)
    n_dets    = sum(len(df) for df in stars_per_image.values())
    n_gaia_dets = sum(
        int(df["use_for_alignment"].sum()) for df in stars_per_image.values()
    )
    print(f"\n  v2 data loaded:")
    print(f"    images:           {n_images}")
    print(f"    gaia_catalog:     {n_gaia_final} Gaia + {n_hst_final} HST-only "
          f"= {len(gaia_catalog)} total")
    print(f"    total detections: {n_dets}  "
          f"({n_gaia_dets} Gaia alignment + {n_dets-n_gaia_dets} HST-only)")

    return images, stars_per_image, gaia_catalog, hst_only_mask
