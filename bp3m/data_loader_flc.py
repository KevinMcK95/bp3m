"""
Data loader for the new HST pipeline whose outputs live under::

    {data_root}/{field_name}/HST/mastDownload/HST/{image_name}/

Expected files per image directory
------------------------------------
{img}_flc.fits              HST image (header-only needed; two SCI extensions)
{img}_flc_catalog.fits      PSF-fit source catalog (positions + covariances)
transformation.csv          Initial alignment onto the Gaia frame
matched_gaia.csv            HST↔Gaia cross-match (hst_index ↔ gaia_source_id)

Gaia catalog
------------
Loaded from {data_root}/{field_name}/Gaia/*_gaia.csv, same location and column
names as the existing load_image_data() loader.

Returns
-------
Same (images, stars_per_image, gaia_catalog) triple as load_image_data(), so
the rest of the BP3M pipeline (solver, run_bp3m.py, etc.) is unchanged.

Also writes a summary CSV
-------------------------
{data_root}/{field_name}/HST/image_transformation_summaries.csv
with one row per usable image, containing all metadata extracted from the
FITS headers and transformation.csv.  This file mimics the columns expected
by load_image_data() so the existing loader can read it if needed.
"""

from __future__ import annotations

from bp3m.gaia_release import subdir as _gaia_subdir   # 12-02: <field>/Gaia (DR3) or <field>/Gaia_dr4 (DR4)
import glob
import json
import os
from pathlib import Path

import numpy as np
from bp3m.pos_corr_basis import make_pos_corr   # basis or MLP GDC-correction applier (2026-09-30)
import pandas as pd
from astropy.io import fits
from bp3m.instrument_config import get_instrument_config

# Minimum position uncertainty floor applied to PSF-fit centroids before they
# reach BP3M.  Added IN QUADRATURE (2026-09-02, was a max() clamp): models an
# independent per-detection positional systematic (residual distortion, CTE,
# cross-filter centroid shifts — measured at the multi-mas level) while
# preserving the relative weighting of detections.  Overridable via
# --bp3m_pos_err_floor; 0.05 px ≈ 2.5 mas (ACS): covers the measured epoch
# systematics (Draco 0.01-px runs demoted whole early-ACS epochs, 2026-09-02).
_MIN_POS_ERR_PX: float = 0.05

# Maximum fraction of the PSF fitting window that may be saturated for a source
# to be eligible as an initial alignment star.  Half-width is read from
# psf_params.json (default 3 → 7×7 = 49 pixels).  Sources above this threshold
# start with use_for_alignment=False but can still be re-admitted by the BP3M
# Phase 2 EM loop through residual-based tests.
_MAX_SAT_FRAC: float = 0.25


# ── Helpers ───────────────────────────────────────────────────────────────────

_LDR_STATE: dict = {}


def _loader_pool_init(g2i, pos_err_floor, pos_corr_table, pin_blas=True, pos_corr_model=None, match_env=None):
    """Worker initializer for the parallel image loader (BLAS pinned to 1,
    per-worker PseudoGDCSet rebuilt from the table path). pin_blas=False when
    called in-process for the serial path — never pin the parent's BLAS."""
    if pin_blas:
        for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                   "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[_v] = "1"
    if match_env is not None:      # 11-29: the parent's cross-match file selection (a forkserver may predate it)
        for _k, _v in match_env.items():
            if _v is None:
                os.environ.pop(_k, None)
            else:
                os.environ[_k] = _v
        __import__('bp3m.match_files', fromlist=['invalidate']).invalidate()
    _LDR_STATE["g2i"] = g2i
    _LDR_STATE["floor"] = pos_err_floor
    if pos_corr_table is not None:
        from bp3m.pos_corr import PseudoGDCSet
        _LDR_STATE["pc"] = PseudoGDCSet(pos_corr_table)
    else:
        _LDR_STATE["pc"] = None
    if pos_corr_model is not None:
        from bp3m.pos_corr_basis import make_pos_corr      # basis (basis_*.json) or MLP (*_shared_*.json) model dir
        _LDR_STATE["pcm"] = make_pos_corr(pos_corr_model)
    else:
        _LDR_STATE["pcm"] = None


def _load_one_image(work):
    """One image's meta + stars_df (parallel loader worker)."""
    img_dir_str, img_name = work
    img_dir = Path(img_dir_str)
    meta = _read_image_meta(img_dir, img_name)
    # a failed / demoted re-match can leave a STALE transformation.csv without matched_gaia.csv
    from bp3m import match_files as _mf_pre       # d4k-jwst: keyed match / prealign files of the run's key
    _jwst_dir = str(img_dir.parent).endswith("JWST")      # HST images never take this branch (HST path = d4k line)
    _unmatched = _jwst_dir and (meta is None or not _mf_pre.path(img_dir, "matched").exists())
    _pre_p = _mf_pre.prealign_path(img_dir) if _unmatched else None
    if _unmatched and _pre_p.exists():
        # JWST frame without a Gaia solution but with a sibling-predicted transformation
        # (xmatch_groups.write_jwst_sibling_prealign): admitted with ZERO stars; the solver's
        # link prior (bp3m.jwst_links) ties its transformation to the matched detectors of
        # its visit.  HST prealign files are consumed by v2 only (visit_prealign.load_prealign).
        _m = _read_image_meta(img_dir, img_name, transformation_file=_pre_p.name)
        if _m is not None and str(_m.get("telescope", "HST")).upper() == "JWST":
            _m["prealign_only"] = True
            return img_name, _m, _empty_stars_df(), False
    if meta is None:
        return img_name, None, None, False
    pc = _LDR_STATE["pc"]
    # pos_err_floor: one value, or {'HST': px, 'JWST': px} resolved by the image's
    # telescope (floors stay in each detector's own pixels, user 2026-10-07)
    _floor = _LDR_STATE["floor"]
    if isinstance(_floor, dict):
        _floor = float(_floor.get(meta.get("telescope", "HST"), _floor.get("HST", _MIN_POS_ERR_PX)))
    stars_df = _build_stars_df(img_dir, img_name, _LDR_STATE["g2i"],
                               _floor, pos_corr=pc, meta=meta,
                               pos_corr_model=_LDR_STATE.get("pcm"))
    matched = (pc is not None and stars_df is not None
               and pc.match(meta.get("instrument", ""),
                            meta.get("detector", ""),
                            meta.get("filter", ""),
                            float(meta.get("hst_time_mjd", 0.0))) is not None)
    return img_name, meta, stars_df, matched


def resolve_gaia_csvs(field_path):
    """Gaia CSV paths for a field, plus whether they came from the sidecar.

    Prefers Gaia/{field}_gaia_files.json — written by bp3m_run with exactly
    the current pointings' files — over the *_gaia.csv glob, which loads and
    concatenates every historical Gaia query in the directory (slow for big
    fields, and can mix stale queries into the catalog). Falls back to the
    glob when the sidecar is missing, empty, or stale.
    """
    # A Gaia-model arm's override files (bp3m.gaia_model.set_override_files) replace the canonical ones at every level;
    # never mixed with the glob.  (2026-10-28)
    from .gaia_model import override_files as _gaia_override
    _ov = _gaia_override()
    if _ov:
        missing = [p for p in _ov if not Path(p).exists()]
        if missing:
            raise FileNotFoundError(f"Gaia override file(s) missing: {missing}")
        from .gaia_release import check_stamp as _gr_check
        for p in _ov:
            _gr_check(p, 'Gaia override table')       # 12-02: never a DR3 table in a DR4 run (or the reverse)
        return [Path(p) for p in _ov], False
    from .gaia_release import current as _gr_current, check_stamp as _gr_check
    _dr4 = _gr_current().name == 'dr4'
    field_path = Path(field_path)
    gaia_dir = field_path / _gaia_subdir()
    sidecar = gaia_dir / f"{field_path.name}_gaia_files.json"
    if sidecar.exists():
        try:
            paths = [Path(p) for p in json.loads(sidecar.read_text())]
            paths = [p for p in paths if p.exists()]
            if paths:
                for p in paths:
                    _gr_check(p, 'field Gaia table')
                return paths, True
        except (json.JSONDecodeError, OSError):
            pass
    if _dr4:
        # 12-02: DR4 reads exactly the run's list, never a directory glob (no fallback data)
        raise FileNotFoundError(f"Gaia DR4: no usable file list {sidecar} (run the Gaia download step)")
    return ([Path(f) for f in sorted(glob.glob(str(gaia_dir / "*_gaia.csv")))],
            False)


class GaiaIdFloatMap:
    """float(source_id) -> int64 source_id, vectorised (np.searchsorted on sorted float keys).

    Same answers as the dict ``{float(g): np.int64(g) for g in ids}`` built in catalogue order: on a
    float64 collision (two 19-digit ids rounding to the same double) the LAST id in catalogue order wins,
    exactly as dict assignment does.  Replaces that 3M-entry dict for dense fields (2026-10-12 profile:
    2.9 s per 47Tuc_JWST_dev worker to build, and a pickled copy per loader process)."""

    def __init__(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        f = ids.astype(np.float64)
        order = np.argsort(f, kind="stable")          # stable: equal keys stay in catalogue order
        fs, gs = f[order], ids[order]
        last = np.ones(len(fs), dtype=bool)
        if len(fs) > 1:
            last[:-1] = fs[1:] != fs[:-1]
        self.keys, self.vals = fs[last], gs[last]

    def lookup(self, floats, missing=-1) -> np.ndarray:
        floats = np.asarray(floats, dtype=np.float64)
        out = np.full(floats.shape, np.int64(missing), dtype=np.int64)
        if len(self.keys) == 0 or floats.size == 0:
            return out
        i = np.clip(np.searchsorted(self.keys, floats), 0, len(self.keys) - 1)
        hit = self.keys[i] == floats                   # NaN never hits (as a dict lookup of a NaN misses)
        out[hit] = self.vals[i[hit]]
        return out

    def get(self, f, default=None):
        """dict.get-compatible single lookup."""
        if len(self.keys) == 0:
            return default
        f = float(f)
        i = min(int(np.searchsorted(self.keys, f)), len(self.keys) - 1)
        return np.int64(self.vals[i]) if self.keys[i] == f else default


def _in_sorted(sorted_ids: np.ndarray, values) -> np.ndarray:
    """Boolean membership of ``values`` in the ascending int64 array ``sorted_ids`` (O(n log N); replaces
    ``Series.isin(set)``, which re-hashes the whole N-element set on every call: 1.5 s per image against
    47Tuc_JWST_dev's 3M Gaia ids)."""
    values = np.asarray(values, dtype=np.int64)
    if len(sorted_ids) == 0 or values.size == 0:
        return np.zeros(values.shape, dtype=bool)
    i = np.clip(np.searchsorted(sorted_ids, values), 0, len(sorted_ids) - 1)
    return sorted_ids[i] == values


# Slim Gaia catalogue cache (2026-10-12): every --fit_indv_images_only worker used to re-read the whole field
# Gaia CSV for its one frame (47Tuc_JWST_dev: 3.0M rows / 1.7 GB, 22 s of a 43 s frame).  The processed
# gaia_catalog (column subset, dropna, sort, dedup, rename) is written once as parquet next to the CSVs and
# reused while every input CSV keeps its size and mtime; parquet keeps the int64 ids and float64 columns
# exactly.  Bump _GAIA_SLIM_VERSION whenever the processing below changes.
_GAIA_SLIM_VERSION = 2   # 2: + astrometric_excess_noise_sig (gaia-model merge 11-10)


def _gaia_slim_cache_path(paths, mode: str) -> "Path | None":
    import hashlib
    try:
        items = []
        for p in paths:
            st = Path(p).stat()
            items.append((str(Path(p).resolve()), st.st_size, st.st_mtime_ns))
    except OSError:
        return None
    blob = json.dumps({"v": _GAIA_SLIM_VERSION, "mode": mode, "files": items})
    return Path(paths[0]).parent / ".bp3m_gaia_slim" / f"{hashlib.md5(blob.encode()).hexdigest()[:20]}.parquet"


def _read_gaia_slim(path: "Path | None"):
    if path is None or not path.exists():
        return None
    try:
        return pd.read_parquet(path)
    except Exception:
        return None


def _write_gaia_slim(path: "Path | None", df: pd.DataFrame) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)                          # atomic: concurrent readers see the old or the new file
    except Exception as exc:
        print(f"  (Gaia slim cache not written: {exc})")


# Science-image suffixes per telescope product: HST FLC/FLT, JWST stage-2 CAL.
_IMAGE_SUFFIXES = ("_flc", "_flt", "_cal")
_JWST_INSTRUMENTS = {"NIRCAM", "NIRISS", "MIRI"}
_KM_PER_AU = 149597870.7


def _image_file(img_dir: Path, img_name: str) -> "Path | None":
    """The image's science FITS file ({name}_flc.fits, _flt or _cal), or None."""
    for s in _IMAGE_SUFFIXES:
        p = img_dir / f"{img_name}{s}.fits"
        if p.exists():
            return p
    return None


def _catalog_file(img_dir: Path, img_name: str) -> "Path | None":
    """The pypass catalog next to the science image, or None."""
    for s in _IMAGE_SUFFIXES:
        p = img_dir / f"{img_name}{s}_catalog.fits"
        if p.exists():
            return p
    return None


def image_roots(field_dir) -> list:
    """Existing per-telescope image roots of a field: {field}/HST/mastDownload/HST and
    {field}/JWST/mastDownload/JWST (in that order)."""
    field_dir = Path(field_dir)
    return [field_dir / t / "mastDownload" / t for t in ("HST", "JWST")
            if (field_dir / t / "mastDownload" / t).is_dir()]


def run_image_roots(field_dir, telescopes=None, restrict_images=None) -> list:
    """12-27 (INT-B, audit review 153): the image roots of the run's telescopes.  A folder of another telescope is named and not
    read (an HST run without a selection list would have loaded the field's JWST images); an image asked for by name that lies
    only there is an error.  telescopes None = every folder that exists (callers that take their images from a v1 run)."""
    roots = image_roots(field_dir)
    if telescopes is None:
        return roots
    want = {str(t).upper() for t in telescopes}
    use = [r for r in roots if r.name in want]
    for r in (r for r in roots if r.name not in want):
        asked = sorted(n for n in (restrict_images or ()) if (r / n).is_dir() and not any((u / n).is_dir() for u in use))
        if asked:
            raise RuntimeError(f"{len(asked)} requested image(s) are {r.name} images and the run's image telescopes are {sorted(want)}: {asked[:5]}")
        print(f"  Image folder of {r.name} not read: the run's image telescopes are {sorted(want)}")
    return use


def find_image_dir(root_or_field, base: str) -> Path:
    """Directory of image *base* in a field.  *root_or_field* is either the field
    directory or one telescope root ({field}/{TEL}/mastDownload/{TEL}); every
    telescope root is searched, so v2 code written against a single HST root finds
    JWST exposures too.  Falls back to the HST path when the image is absent."""
    p = Path(root_or_field)
    field_dir = p.parents[2] if p.name in ("HST", "JWST") and p.parent.name == "mastDownload" else p
    for r in image_roots(field_dir):
        if (r / base).is_dir():
            return r / base
    return field_dir / "HST" / "mastDownload" / "HST" / base


def matched_ids_of_image(field_dir, base: str):
    """Gaia ids (int64) in the run's match file of one image of any telescope.  ValueError: ids not stored as integers."""
    from bp3m import match_files as _mf
    return pd.read_csv(_mf.path(find_image_dir(field_dir, base), 'matched'), usecols=['gaia_source_id'],
                       dtype={'gaia_source_id': np.int64})['gaia_source_id'].to_numpy()


def image_log_tag(field_dir, base: str) -> dict:
    """filter / instrument / detector of one image of any telescope from its primary header ({} when it cannot be read)."""
    from astropy.io import fits
    try:
        h = fits.getheader(str(_image_file(find_image_dir(field_dir, base), base)), 0)
        return {'filter': _get_filter(h), 'instrument': str(h.get('INSTRUME', '')).strip(), 'detector': str(h.get('DETECTOR', '')).strip()}
    except Exception:
        return {}


def _telescope_of(instrument: str) -> str:
    return "JWST" if str(instrument).strip().upper() in _JWST_INSTRUMENTS else "HST"


def _get_filter(h0) -> str:
    """Return the science filter name, handling ACS (FILTER1/2), WFC3 (FILTER) and
    JWST (FILTER; NIRISS imaging has FILTER=CLEAR with the band in PUPIL)."""
    filt = h0.get("FILTER", "")
    if filt and str(filt).strip().upper() == "CLEAR" and str(h0.get("PUPIL", "")).strip():
        return str(h0.get("PUPIL", "")).strip()
    if filt:
        return str(filt).strip()
    # ACS: one slot is CLEAR, the other is the science filter
    f1 = str(h0.get("FILTER1", "")).strip()
    f2 = str(h0.get("FILTER2", "")).strip()
    if "CLEAR" in f1.upper():
        return f2
    return f1


def _pixel_scale_from_cd(cd11, cd12, cd21, cd22) -> float:
    """Return pixel scale in mas/pix from the CD matrix."""
    return np.sqrt(abs(cd11 * cd22 - cd12 * cd21)) * 3600.0 * 1000.0


def _fcm_to_abcd(A, B, C, D, orig_rot_deg: float) -> np.ndarray:
    """
    Convert fast_cross_match transformation parameters to BP3M (a,b,c,d).

    The fast_cross_match affine maps HST pixels → Gaia pixels after applying
    orig_rot (= -orientat).  BP3M's (a,b,c,d) maps HST-centered pixels to the
    unrotated Gaia pseudo-image frame.  The relationship is:

        [[a,b],[c,d]] = R_cw(orig_rot_deg) @ [[A,B],[C,D]]

    where R_cw(θ) = [[cosθ, sinθ], [-sinθ, cosθ]] and Xo=Yo=2048 (BP3M pivot).
    The bulk image offset is now captured by Δα0/Δδ0 (free parameters) rather
    than by pixel translations w/z (removed).
    """
    deg2rad = np.pi / 180.0
    rot_rad = orig_rot_deg * deg2rad
    cos_r, sin_r = np.cos(rot_rad), np.sin(rot_rad)
    R_cw = np.array([[cos_r, sin_r], [-sin_r, cos_r]])
    M    = np.array([[A, B], [C, D]])
    abcd = (R_cw @ M).ravel()
    return np.array([abcd[0], abcd[1], abcd[2], abcd[3]])


def _read_image_meta(img_dir: Path, img_name: str,
                     transformation_file: "str | None" = None) -> dict | None:
    """
    Extract all metadata needed by BP3MSolver from the FLC FITS header and
    transformation.csv.  Returns None if any required file is missing.
    transformation_file overrides the default 'transformation.csv' — used for
    HST images whose Gaia cross-match failed but that have a CFHT relative
    alignment (transformation_cfht_<exp>.csv, same schema/frame).
    """
    flc_path  = img_dir / f"{img_name}_flc.fits"
    if not flc_path.exists():      # d4k-jwst merge: a JWST _cal image; HST exactly as before (the _flc file only)
        flc_path = img_dir / f"{img_name}_cal.fits" if (img_dir / f"{img_name}_cal.fits").exists() else None
    tran_path = (img_dir / transformation_file) if transformation_file else __import__('bp3m.match_files', fromlist=['path']).path(img_dir, "transformation")   # 11-29: keyed

    if flc_path is None or not tran_path.exists():
        return None

    # ── FITS header ───────────────────────────────────────────────────────────
    with fits.open(flc_path, memmap=False) as hdu:
        h0 = hdu[0].header
        h1 = hdu["SCI", 1].header

        instrument = str(h0.get("INSTRUME", "")).strip()
        detector   = str(h0.get("DETECTOR", "")).strip()
        filt       = _get_filter(h0)
        telescope  = _telescope_of(instrument)

        # Mid-exposure MJD (JWST: EXPSTART/EXPEND exist too; EXPMID is their mean and
        # the epoch of the observatory ephemeris in the header)
        expstart = float(h0["EXPSTART"])
        expend   = float(h0["EXPEND"])
        hst_time_mjd = 0.5 * (expstart + expend)
        if telescope == "JWST" and h0.get("EXPMID") is not None:
            hst_time_mjd = float(h0["EXPMID"])

        # Pixel scale and rotation from primary SCI extension CD matrix
        cd11 = float(h1["CD1_1"]); cd12 = float(h1["CD1_2"])
        cd21 = float(h1["CD2_1"]); cd22 = float(h1["CD2_2"])
        real_pixel_scale_mas = _pixel_scale_from_cd(cd11, cd12, cd21, cd22)
        # Velocity-aberration factor (SCI extension): the GDC-frame plate scale of
        # this exposure is initial_scale x VAFACTOR (Leo I 2026-09-30: posterior
        # scale ratio - constant = 1.07 x (VAFACTOR-1), r = 0.99 for ACS; the
        # hst_dist_corr label projection has always used IDCSCALE x VAFACTOR).
        # JWST writes the same quantity as VA_SCALE.
        try:
            vafactor = float(h1.get("VAFACTOR", h1.get("VA_SCALE", h0.get("VAFACTOR", 1.0))) or 1.0)
        except (TypeError, ValueError):
            vafactor = 1.0
        if not np.isfinite(vafactor) or abs(vafactor - 1.0) > 5e-4:
            vafactor = 1.0

        # Observer barycentric position for the parallax factors: JWST carries its
        # ephemeris (JWST_X/Y/Z, km, equatorial ICRS, at EXPMID) in the SCI header;
        # L2 is ~0.01 AU from Earth (<=1% of the parallax factor).  None -> the
        # solver uses the Earth centre (HST).  From Liwen Chen's bp3m fork.
        tele_xyz = None
        if telescope == "JWST":
            try:
                tele_xyz = np.array([float(h1["JWST_X"]), float(h1["JWST_Y"]),
                                     float(h1["JWST_Z"])]) / _KM_PER_AU
                if not np.all(np.isfinite(tele_xyz)) or not (0.5 < np.linalg.norm(tele_xyz) < 1.5):
                    tele_xyz = None
            except Exception:
                tele_xyz = None

    # ── transformation.csv ───────────────────────────────────────────────────
    tdf = pd.read_csv(tran_path).set_index("parameter")["value"]

    A, B, C, D = float(tdf["A"]),  float(tdf["B"]),  float(tdf["C"]),  float(tdf["D"])
    xs_o = float(tdf["xs_o"]); ys_o = float(tdf["ys_o"])
    xt_o = float(tdf["xt_o"]); yt_o = float(tdf["yt_o"])
    x_cen = float(tdf["x_cen"]); y_cen = float(tdf["y_cen"])
    ra_cen  = float(tdf["ra_cen"]); dec_cen = float(tdf["dec_cen"])
    pscale_arcsec = float(tdf["pixel_scale"])       # arcsec/pix
    orientat      = float(tdf["orientat"])           # degrees, like PA_APER
    rot_deg       = float(tdf["rot_deg"])
    ratio         = float(tdf.get("ratio",   1.0))
    on_skew       = float(tdf.get("on_skew", 0.0))
    off_skew      = float(tdf.get("off_skew", 0.0))

    orig_pixel_scale_mas = pscale_arcsec * 1000.0   # mas/pix

    # Scale prior centre: HST = instrument constant x VAFACTOR (Leo I calibration); JWST = the GDC
    # frame's plate scale from the header WCS, measured by the cross-match and written to
    # transformation.csv / transformation_prealign.csv as 'initial_scale' (2026-10-07; the
    # per-detector constant x VA_SCALE mispredicted it by up to 3e-4 for NIRISS).  One definition for
    # the cross-match, v1, v2 and both pop-fit loaders.
    initial_scale_ratio = get_instrument_config(instrument, detector)["initial_scale"] * vafactor
    scale_prior_source = "config_va"
    if telescope == "JWST" and "initial_scale" in tdf.index:
        try:
            _isr = float(tdf["initial_scale"])
            if np.isfinite(_isr) and 0.9 < _isr < 1.1:
                initial_scale_ratio = _isr; scale_prior_source = "wcs_gdc"
        except (TypeError, ValueError):
            pass

    meta = {
        # Pointing / tangent point
        "ra0":  ra_cen,
        "dec0": dec_cen,
        # Pixel scale and rotation
        # orientat is the PA of the HST image y-axis (N→E), which is the
        # negative of the BP3M rotation angle θ (arctan2(b-c, a+d)).
        # Empirically: orientat_Fornax = +112.48° ↔ orig_rot_Fornax = -112.48°,
        # so orig_rot_deg = -orientat.
        "pixel_scale":     real_pixel_scale_mas,   # mas/pix (from CD matrix)
        "rotation_deg":    -orientat,
        "orig_pixel_scale": orig_pixel_scale_mas,  # mas/pix (nominal, from CSV)
        "orig_rot_deg":    -orientat,
        "pixel_scale_ratio": ratio,
        # Per-instrument config: initial scale ratio (prior mean) and hyperprior
        # sigma widths.  Sourced from instrument_config so cross-match and the
        # BP3M solver always use consistent values.  Solver uses these as
        # per-image defaults; explicit CLI overrides take precedence.
        "initial_scale_ratio": initial_scale_ratio,
        "scale_prior_source":  scale_prior_source,
        "vafactor":            vafactor,
        **{k: v for k, v in get_instrument_config(instrument, detector).items()
           if k.startswith("sigma_")},
        "on_skew":  on_skew,
        "off_skew": off_skew,
        # Timing
        "hst_time_mjd": hst_time_mjd,
        # Observer position (AU, barycentric ICRS) or None for the Earth centre
        "tele_xyz":     tele_xyz,
        # Instrument
        "telescope":  telescope,
        "instrument": instrument,
        "detector":   detector,
        "filter":     filt,
        # Centering pivot (used as Xo, Yo in X_mat construction)
        "Xo": x_cen,
        "Yo": y_cen,
        # Gaia pseudo-image pivot (target of initial transformation)
        "Wo": xt_o,
        "Zo": yt_o,
        # Initial transformation coefficients
        "AG": A, "BG": B, "CG": C, "DG": D,
        # Source pivot (needed to reconstruct the full initial transform)
        "xs_o": xs_o, "ys_o": ys_o,
        "xt_o": xt_o, "yt_o": yt_o,
        # Pre-converted BP3M (a,b,c,d) from the cross-match solution.
        # Used to initialise r_hat before the first EM iteration; the prior
        # (r_prior, C_r_prior_inv) is still derived from the WCS header and
        # is unaffected by this value.
        "fcm_abcd": _fcm_to_abcd(A, B, C, D, -orientat),
        # Per-chip tangent-point info (lo = lower chip, hi = upper chip).
        # Populated from the catalog FITS header (CHIP{n}_CRPIX{1,2}_GDC /
        # CHIP{n}_CRVAL{1,2}) when the catalog file is present.  None otherwise.
        "chip_pointing_lo": None,
        "chip_pointing_hi": None,
    }

    # ── Per-chip pointing from catalog FITS (optional) ────────────────────────
    cat_path = _catalog_file(img_dir, img_name)
    if cat_path is not None:
        try:
            with fits.open(cat_path, memmap=False) as cat_hdu:
                cat_hdr = cat_hdu[1].header
            # Collect all CHIP prefixes that have both _CRPIX1_GDC and CRVAL1
            prefixes = sorted({
                k.split("_CRPIX1_GDC")[0]
                for k in cat_hdr.keys()
                if k.endswith("_CRPIX1_GDC") and k.startswith("CHIP")
            })
            chip_pts = []
            for pfx in prefixes:
                xo  = cat_hdr.get(f"{pfx}_CRPIX1_GDC")
                yo  = cat_hdr.get(f"{pfx}_CRPIX2_GDC")
                ra0 = cat_hdr.get(f"{pfx}_CRVAL1")
                dc0 = cat_hdr.get(f"{pfx}_CRVAL2")
                if all(v is not None for v in [xo, yo, ra0, dc0]):
                    chip_pts.append({
                        "Xo": float(xo), "Yo": float(yo),
                        "ra0": float(ra0), "dec0": float(dc0),
                    })
            if len(chip_pts) == 2:
                # Sort by Yo: smaller Yo → lower chip (_lo), larger → upper (_hi)
                chip_pts.sort(key=lambda p: p["Yo"])
                meta["chip_pointing_lo"] = chip_pts[0]
                meta["chip_pointing_hi"] = chip_pts[1]
        except Exception:
            pass  # catalog absent or malformed — fall back to shared pointing

    # 11-27 (calib_priors): calibrated upper-chip offset prior (detector px; solver maps it to the pseudo-image frame)
    from bp3m.hst_prior import chip_prior_det as _hp_chip
    _cp = _hp_chip(instrument, detector, hst_time_mjd)
    if _cp is not None:
        meta["chip_prior_det"] = _cp

    return meta


def _build_stars_df(img_dir: Path, img_name: str,
                    gaia_float_to_int64: dict | None = None,
                    pos_err_floor: float = _MIN_POS_ERR_PX,
                    pos_corr=None, meta=None,
                    match_override: "pd.DataFrame | None" = None,
                    pos_corr_model=None,
                    require_match_file: bool = True,
                    ) -> pd.DataFrame | None:
    """
    Build the per-image source DataFrame expected by BP3MSolver.

    Columns:  Gaia_id, X, Y, X_orig, Y_orig,
              x_hst_err, y_hst_err, xy_hst_corr,
              q_hst, mag, use_for_alignment, use_for_fit

    X, Y       = x_gdc, y_gdc  (GDC-corrected positions, full-frame pixels)
    X_orig, Y_orig = x, y      (raw detector positions,  full-frame pixels)
    Errors derived from the GDC covariance matrix (cov_xx/yy/xy_gdc).

    gaia_float_to_int64 : float64-keyed dict mapping float(source_id) → int64
        source_id.  Required to safely recover exact int64 Gaia source IDs
        from matched_gaia.csv files where gaia_source_id may have been stored
        as float64 (scientific notation), which loses the last ~3 digits of
        the 19-digit integer.  When None, a direct int64 cast is used (safe
        only when the CSV was written with integer formatting).
    """
    cat_path   = img_dir / f"{img_name}_flc_catalog.fits"
    if not cat_path.exists() and (img_dir / f"{img_name}_cal_catalog.fits").exists():
        cat_path = img_dir / f"{img_name}_cal_catalog.fits"       # d4k-jwst merge: JWST _cal catalogue (HST exactly as before)
    match_path = __import__('bp3m.match_files', fromlist=['path']).path(img_dir, "matched")      # 11-29 (decision 9): the run's keyed / recorded file

    # require_match_file=False (Euclid-anchored images, bp3m.pipeline.euclid_anchor, BP3M_EUCLID_ANCHOR=1 only): the pairs come
    # entirely from match_override and the image has no matched_gaia.csv (Gaia cross-match failed)
    if not cat_path.exists() or (require_match_file and not match_path.exists()):
        return None
    if not require_match_file and match_override is None:
        raise ValueError('require_match_file=False needs match_override')
    # The learned GDC-residual model is HST-only (trained on ACS/WFC and WFC3/UVIS)
    if pos_corr_model is not None and meta is not None and meta.get("telescope", "HST") != "HST":
        pos_corr_model = None

    # ── Source catalog ────────────────────────────────────────────────────────
    with fits.open(cat_path, memmap=False) as cat_hdu:
        tbl = cat_hdu[1].data
        cat_x      = tbl["x"].astype(float)
        cat_y      = tbl["y"].astype(float)
        cat_xgdc   = tbl["x_gdc"].astype(float)
        cat_ygdc   = tbl["y_gdc"].astype(float)
        # Pseudo-GDC centroid correction (PSF-model bias), applied in memory
        # only — the catalog on disk is never modified.
        if pos_corr is not None and meta is not None:
            _mjd = float(meta.get("hst_time_mjd", 0.0))
            _ts = pos_corr.match(meta.get("instrument", ""),
                                 meta.get("detector", ""),
                                 meta.get("filter", ""), _mjd)
            for _t in (_ts or []):
                _bx, _by = _t.bias(tbl["x"].astype(float),
                                   tbl["y"].astype(float),
                                   tbl["flux"].astype(float), _mjd)
                cat_xgdc = cat_xgdc - _bx
                cat_ygdc = cat_ygdc - _by
        # Learned GDC-residual model (hst_dist_corr Stage 2): evaluated per
        # detection from the catalog row + FLC header, in memory only.
        if pos_corr_model is not None:
            _hdr = pos_corr_model.read_header(_image_file(img_dir, img_name))
            _mb = pos_corr_model.bias(tbl, _hdr)
            from bp3m.pos_corr_basis import record_status as _pc_rec      # 11-28 (H9): per-image outcome -> run_config
            _pc_rec(meta, pos_corr_model, _mb)
            if _mb is not None:
                cat_xgdc = cat_xgdc - _mb[0]
                cat_ygdc = cat_ygdc - _mb[1]
        cat_cov_xx = tbl["cov_xx_gdc"].astype(float)
        cat_cov_yy = tbl["cov_yy_gdc"].astype(float)
        cat_cov_xy = tbl["cov_xy_gdc"].astype(float)
        cat_mag    = tbl["mag"].astype(float)
        cat_qfit   = tbl["qfit"].astype(float)
        cat_n_sat  = tbl["n_sat"].astype(int)
        # 11-29 (starHF3): raw chip_ext for the noise model's readout distance (None: absent -> hst_noise raises if it needs it)
        cat_chip   = tbl["chip_ext"].astype(int) if "chip_ext" in tbl.names else None
        # 11-29 (decision 10): per-extension detector offsets -> PHYSICAL chip (bp3m.chip_geometry)
        from bp3m.chip_geometry import offsets_from_header as _chip_offsets
        cat_chip_offsets = _chip_offsets(cat_hdu[1].header)

    # ── Matched Gaia cross-match ──────────────────────────────────────────────
    # CFHT-fallback path: (hst_index, gaia_source_id[int64 star id]) pairs
    # supplied by the caller — everything else still comes from this image's
    # own catalog products.
    match = (match_override if match_override is not None
             else pd.read_csv(match_path))
    # 11-18 (src_1118_ev2), opt-in BP3M_GAIA_MAGGATE=1: photometric gate on the GaiaHub pairs (bp3m.pipeline.gaia_pair_gate; gate only,
    # the file is not modified); < MIN_CONSISTENT consistent pairs = no usable Gaia frame -> the image leaves the Gaia path.  Off: unchanged.
    if match_override is None and (os.environ.get('BP3M_GAIA_MAGGATE', '') == '1' or os.environ.get('BP3M_GAIA_POSGATE', '') == '1'):
        from bp3m.pipeline import gaia_pair_gate as _gpg
        match, _img_ok = _gpg.gated_match(img_dir, match)
        if not _img_ok:
            return None

    hst_idx = match["hst_index"].to_numpy(int)

    # Gaia source IDs may have been written as float64 scientific notation in
    # matched_gaia.csv (e.g. "3.88155130191373e+18"), which loses the last ~3
    # digits of the 19-digit integer.  Detect the column dtype: when pandas
    # reads integer strings it returns int64; when it reads scientific notation
    # it returns float64.  Only use the float→int64 lookup for the latter case
    # to avoid collisions introduced by the float rounding step.
    sid_col = match["gaia_source_id"]
    if sid_col.dtype == np.float64 and gaia_float_to_int64 is not None:
        raw_floats = sid_col.to_numpy(float)
        _sentinel  = np.int64(-1)
        if isinstance(gaia_float_to_int64, GaiaIdFloatMap):
            gaia_ids = gaia_float_to_int64.lookup(raw_floats, missing=_sentinel)
        else:
            gaia_ids = np.array(
                [gaia_float_to_int64.get(f, _sentinel) for f in raw_floats],
                dtype=np.int64)
        # Drop rows whose float ID couldn't be mapped (shouldn't happen for
        # stars that originated from this Gaia catalog, but guard just in case)
        valid = gaia_ids != _sentinel
        if not valid.all():
            hst_idx  = hst_idx[valid]
            gaia_ids = gaia_ids[valid]
    else:
        gaia_ids = sid_col.to_numpy(np.int64)

    # Pull catalog values for matched rows
    x_orig = cat_x[hst_idx]
    y_orig = cat_y[hst_idx]
    x_gdc  = cat_xgdc[hst_idx]
    y_gdc  = cat_ygdc[hst_idx]
    cov_xx = cat_cov_xx[hst_idx]
    cov_yy = cat_cov_yy[hst_idx]
    cov_xy = cat_cov_xy[hst_idx]
    mag    = cat_mag[hst_idx]
    qfit   = cat_qfit[hst_idx]
    n_sat  = cat_n_sat[hst_idx]

    # Positional systematics floor, in quadrature (preserves relative weights); with an HST noise model
    # (bp3m.hst_noise, 11-27 v13c round-1 noise) the covered keys get k^2 (C + 1e-6) + c_floor + floor^2 instead
    from bp3m.hst_noise import covariance as _hst_cov
    cov_xx, cov_yy, cov_xy = _hst_cov(meta, mag, cov_xx, cov_yy, cov_xy, pos_err_floor,      # 11-29: + RAW x, y, chip_ext
                                      x=x_orig, y=y_orig, chip=(cat_chip[hst_idx] if cat_chip is not None else None),
                                      offsets=cat_chip_offsets)
    sig_x = np.sqrt(cov_xx)
    sig_y = np.sqrt(cov_yy)

    denom = sig_x * sig_y
    corr  = np.where(denom > 0, cov_xy / denom, 0.0)
    corr  = np.clip(corr, -0.9999, 0.9999)

    # Saturation fraction criterion: use psf_params.json half_width if available
    psf_params_path = img_dir / "psf_params.json"
    if psf_params_path.exists():
        with open(psf_params_path) as _f:
            _psf_params = json.load(_f)
        half_width = int(_psf_params.get("half_width", 3))
    else:
        half_width = 3
    window_area = (2 * half_width + 1) ** 2
    ok_sat = (n_sat / window_area) < _MAX_SAT_FRAC

    df = pd.DataFrame({
        "Gaia_id":         gaia_ids,
        "X":               x_gdc,
        "Y":               y_gdc,
        "X_orig":          x_orig,
        "Y_orig":          y_orig,
        "x_hst_err":       sig_x,
        "y_hst_err":       sig_y,
        "xy_hst_corr":     corr,
        "q_hst":           qfit,
        "mag":             mag,
        "use_for_alignment": ok_sat,
        "use_for_fit":       ok_sat,
    })
    return df


def prealign_only_images(field_dir) -> set:
    """Image names whose solve metadata lives in transformation_prealign.csv: a sibling-predicted frame
    (JWST visit siblings, xmatch_groups.write_jwst_sibling_prealign) with NO Gaia match of its own.  v1 admits
    them with zero stars (prealign_only) and v2 (hst_catalog_crossmatch / data_loader_master) must read the
    same file, since the v1 offsets refer to it."""
    out = set()
    for r in image_roots(Path(field_dir)):
        for d in r.iterdir():
            if not d.is_dir() or not str(d.parent).endswith("JWST"):     # d4k-jwst: JWST frames only (HST prealign is v2's)
                continue
            from bp3m import match_files as _mf_pre
            if _mf_pre.prealign_path(d).exists() and not _mf_pre.path(d, "matched").exists():
                out.add(d.name)
    return out


def sibling_only_images(field_dir) -> set:
    """prealign-only images whose transformation_prealign.csv is a visit-SIBLING prediction (no Gaia match, no
    epoch anchor).  Their geometry is only good to 20-100 mas; in a v2 solve they carry no PM information (their
    stars have no other epoch there) but, through the visit link prior, they drag the anchored siblings of their
    module off the HST-propagated frame (And XIV 2026-10-07: 1 mas/yr member-PM drift per anchoring pass)."""
    out = set()
    for name in prealign_only_images(field_dir):
        try:
            from bp3m import match_files as _mf_pre
            v = pd.read_csv(_mf_pre.prealign_path(find_image_dir(Path(field_dir), name))).set_index("parameter")["value"]
            if str(v.get("prealign_source", "jwst_visit_siblings")) == "jwst_visit_siblings":
                out.add(name)
        except Exception:
            out.add(name)
    return out


def _empty_stars_df() -> pd.DataFrame:
    """stars_df with no rows (prealign-only JWST frames); same columns/dtypes as _build_stars_df."""
    return pd.DataFrame({
        "Gaia_id": np.array([], dtype=np.int64), "X": np.array([], float), "Y": np.array([], float),
        "X_orig": np.array([], float), "Y_orig": np.array([], float),
        "x_hst_err": np.array([], float), "y_hst_err": np.array([], float), "xy_hst_corr": np.array([], float),
        "q_hst": np.array([], float), "mag": np.array([], float),
        "use_for_alignment": np.array([], bool), "use_for_fit": np.array([], bool),
    })


def _build_delve_only_stars_df(
    img_dir: Path,
    img_name: str,
    gaia_hst_indices: set,
    delve_id_to_gaia_id: dict,
    pos_err_floor: float = _MIN_POS_ERR_PX,
    delve_use_for_align: bool = False,
    pos_corr_model=None,
    pos_corr=None, meta=None,
) -> pd.DataFrame | None:
    """
    Build a stars_df for DELVE-only detections (hst_index not in matched_gaia.csv).
    Reads positions and errors from the PSF catalog by hst_index.

    Parameters
    ----------
    gaia_hst_indices   : set of hst_index values already claimed by matched_gaia.csv
    delve_id_to_gaia_id: dict mapping delve_source_id (int64) → synthetic negative Gaia_id
    """
    cat_path   = img_dir / f"{img_name}_flc_catalog.fits"
    delve_path = img_dir / "matched_delve.csv"
    if not cat_path.exists() or not delve_path.exists():
        return None

    delve = pd.read_csv(delve_path)
    if 'hst_index' not in delve.columns or 'delve_source_id' not in delve.columns:
        return None
    delve_only = delve[~delve['hst_index'].isin(gaia_hst_indices)].copy()
    if len(delve_only) == 0:
        return None

    with fits.open(cat_path, memmap=False) as hdu:
        tbl = hdu[1].data
        cat_x      = tbl["x"].astype(float)
        cat_y      = tbl["y"].astype(float)
        cat_xgdc   = tbl["x_gdc"].astype(float)
        cat_ygdc   = tbl["y_gdc"].astype(float)
        # Pseudo-GDC centroid correction (PSF-model bias), applied in memory
        # only — the catalog on disk is never modified.
        if pos_corr is not None and meta is not None:
            _mjd = float(meta.get("hst_time_mjd", 0.0))
            _ts = pos_corr.match(meta.get("instrument", ""),
                                 meta.get("detector", ""),
                                 meta.get("filter", ""), _mjd)
            for _t in (_ts or []):
                _bx, _by = _t.bias(tbl["x"].astype(float),
                                   tbl["y"].astype(float),
                                   tbl["flux"].astype(float), _mjd)
                cat_xgdc = cat_xgdc - _bx
                cat_ygdc = cat_ygdc - _by
        # Learned GDC-residual model (hst_dist_corr Stage 2): evaluated per
        # detection from the catalog row + FLC header, in memory only.
        if pos_corr_model is not None:
            _hdr = pos_corr_model.read_header(_image_file(img_dir, img_name))
            _mb = pos_corr_model.bias(tbl, _hdr)
            if _mb is not None:
                cat_xgdc = cat_xgdc - _mb[0]
                cat_ygdc = cat_ygdc - _mb[1]
        cat_cov_xx = tbl["cov_xx_gdc"].astype(float)
        cat_cov_yy = tbl["cov_yy_gdc"].astype(float)
        cat_cov_xy = tbl["cov_xy_gdc"].astype(float)
        cat_mag    = tbl["mag"].astype(float)
        cat_qfit   = tbl["qfit"].astype(float)
        cat_n_sat  = tbl["n_sat"].astype(int)
        # 11-29 (starHF3): raw chip_ext for the noise model's readout distance (None: absent -> hst_noise raises if it needs it)
        cat_chip   = tbl["chip_ext"].astype(int) if "chip_ext" in tbl.names else None
        # 11-29 (decision 10): per-extension detector offsets -> PHYSICAL chip (bp3m.chip_geometry)
        from bp3m.chip_geometry import offsets_from_header as _chip_offsets
        cat_chip_offsets = _chip_offsets(hdu[1].header)

    hst_idx       = delve_only['hst_index'].values.astype(int)
    delve_src_ids = delve_only['delve_source_id'].values.astype(np.int64)
    gaia_ids      = np.array([delve_id_to_gaia_id.get(int(did), 0)
                               for did in delve_src_ids], dtype=np.int64)
    # Drop any that have no mapping (shouldn't happen)
    valid = gaia_ids != 0
    if not valid.all():
        hst_idx       = hst_idx[valid]
        gaia_ids      = gaia_ids[valid]

    from bp3m.hst_noise import covariance as _hst_cov       # 11-27: HST noise model (see _build_stars_df)
    _cxx, _cyy, _cxy = _hst_cov(meta, cat_mag[hst_idx], cat_cov_xx[hst_idx], cat_cov_yy[hst_idx], cat_cov_xy[hst_idx], pos_err_floor,
                                x=cat_x[hst_idx], y=cat_y[hst_idx], chip=(cat_chip[hst_idx] if cat_chip is not None else None),
                                offsets=cat_chip_offsets)
    sig_x = np.sqrt(_cxx)
    sig_y = np.sqrt(_cyy)
    denom = sig_x * sig_y
    corr  = np.where(denom > 0, _cxy / denom, 0.0)
    corr  = np.clip(corr, -0.9999, 0.9999)

    half_width  = 3
    window_area = (2 * half_width + 1) ** 2
    ok_sat = (cat_n_sat[hst_idx] / window_area) < _MAX_SAT_FRAC

    return pd.DataFrame({
        "Gaia_id":         gaia_ids,
        "X":               cat_xgdc[hst_idx],
        "Y":               cat_ygdc[hst_idx],
        "X_orig":          cat_x[hst_idx],
        "Y_orig":          cat_y[hst_idx],
        "x_hst_err":       sig_x,
        "y_hst_err":       sig_y,
        "xy_hst_corr":     corr,
        "q_hst":           cat_qfit[hst_idx],
        "mag":             cat_mag[hst_idx],
        "use_for_alignment": ok_sat if delve_use_for_align else np.zeros(len(gaia_ids), dtype=bool),
        "use_for_fit":       ok_sat,
    })


# ── CCD/amplifier split utilities ────────────────────────────────────────────
# Moved here from data_loader.py so that all active pipeline code imports from
# data_loader_flc and data_loader.py (legacy loader) is unused.

_AMP_SPLITS = {
    "ACSWFC":   {"x_split": 2048.0, "y_split": 2048.0},
    "WFC3UVIS": {"x_split": 2048.0, "y_split": 2047.0},
}
_AMP_SPLITS_DEFAULT = {"x_split": 2048.0, "y_split": 2048.0}


def _get_amp_splits(meta: dict) -> dict:
    """Return the x_split / y_split dict for the instrument+detector in *meta*."""
    key = (meta.get("instrument", "") + meta.get("detector", "")).upper()
    return _AMP_SPLITS.get(key, _AMP_SPLITS_DEFAULT)


_TWO_CHIP_DETECTORS = {"ACSWFC", "WFC3UVIS"}


def chip_hi_mask(meta: dict, y, image_name: str | None = None):
    """Upper-chip (``_hi`` half) mask for the 8p chip-offset column of an UNSPLIT image.

    ``y`` is ``Y_orig`` (full-frame raw y) when available, else the GDC-frame y
    (the inter-chip gap keeps both on the same side of ``y_split``).  Returns
    None for single-chip detectors and for ``_hi``/``_lo`` split halves, where
    there is nothing to offset.
    """
    key = (meta.get("instrument", "") + meta.get("detector", "")).upper()
    if key not in _TWO_CHIP_DETECTORS:
        return None
    if image_name is not None and image_name.endswith(("_hi", "_lo")):
        return None
    return np.asarray(y, float) > _get_amp_splits(meta)["y_split"]


def split_images_by_ccd(images, stars_per_image, min_stars_per_ccd: int = 20):
    """
    Split each image into two independent CCD halves along the Y boundary.

    For ACS/WFC the chips meet at Y_orig = 2048; for WFC3/UVIS at Y_orig = 2047
    (chip 1 starts at y_combined=2048, so lo: y≤2047, hi: y≥2048).
    The boundary is looked up per-image from ``_AMP_SPLITS`` using the
    ``instrument`` and ``detector`` fields stored in *images*.

    Each half inherits identical pointing/scale metadata from its parent and
    is initialised from the same r_prior.  Fitting them independently gives
    each physical CCD its own r_j vector, which is correct because they have
    independent distortion patterns.

    Naming convention
    -----------------
    ``{img}_lo``  — stars with Y_orig ≤ y_split  (lower chip)
    ``{img}_hi``  — stars with Y_orig >  y_split  (upper chip)

    If all stars in an image fall on one side, only that entry is created.
    If either half has fewer than *min_stars_per_ccd* stars, the image is kept
    whole (not split) so the transformation can still be constrained.

    Parameters
    ----------
    images : dict[str -> dict]
        Image metadata (as returned by load_image_data_flc).
        Must contain ``instrument`` and ``detector`` keys.
    stars_per_image : dict[str -> pd.DataFrame]
        Per-image source tables.  Must contain ``Y_orig`` (falls back to ``Y``).
    min_stars_per_ccd : int
        Minimum stars required on each CCD half to allow splitting.  Images
        where either half falls below this threshold are kept unsplit.
        Default: 20.

    Returns
    -------
    new_images, new_stars_per_image : dicts with ``_lo`` / ``_hi`` suffixes
        for split images, or unchanged keys for images kept whole.
    """
    new_images = {}
    new_spi = {}

    for img in sorted(images.keys()):
        meta   = images[img]
        df     = stars_per_image[img]
        # Only the two-chip HST detectors are split.  _get_amp_splits falls back to
        # the ACS/WFC boundary for any unknown detector, which would cut a single-chip
        # image (ACS/HRC, WFC3/IR, every JWST detector) at y=2048 whenever both halves
        # held >= min_stars_per_ccd stars (fix from Liwen Chen's bp3m fork).
        _key = (meta.get("instrument", "") + meta.get("detector", "")).upper()
        if _key not in _TWO_CHIP_DETECTORS:
            new_images[img] = dict(meta)
            new_spi[img]    = df
            continue
        y_col  = 'Y_orig' if 'Y_orig' in df.columns else 'Y'
        y_vals = df[y_col].to_numpy(float)
        y_split = _get_amp_splits(meta)["y_split"]

        lo_mask = y_vals <= y_split
        hi_mask = y_vals >  y_split
        n_lo, n_hi = lo_mask.sum(), hi_mask.sum()

        if n_lo < min_stars_per_ccd or n_hi < min_stars_per_ccd:
            print(f"    {img}: lo={n_lo}, hi={n_hi} stars — below "
                  f"min_stars_per_ccd={min_stars_per_ccd}, keeping unsplit")
            new_images[img] = dict(meta)
            new_spi[img]    = df
            continue

        for suffix, mask in [('_lo', lo_mask), ('_hi', hi_mask)]:
            sub_df = df[mask].reset_index(drop=True)
            if len(sub_df) == 0:
                continue
            sub_meta = dict(meta)
            cp = meta.get(f"chip_pointing{suffix}")  # chip_pointing_lo / _hi
            if cp is not None:
                sub_meta["ra0"]  = cp["ra0"]
                sub_meta["dec0"] = cp["dec0"]
                sub_meta["Xo"]   = cp["Xo"]
                sub_meta["Yo"]   = cp["Yo"]
            new_images[img + suffix] = sub_meta
            new_spi[img + suffix]    = sub_df

    return new_images, new_spi


def build_index_maps(stars_per_image, gaia_catalog):
    """
    Build integer index maps for vectorized access.

    Returns
    -------
    star_id_to_idx : dict[Gaia_id -> int]
    image_names : list[str]   (sorted)
    star_in_image : dict[image_name -> np.ndarray of star indices]
        Maps per-image rows to global star indices.
    """
    star_id_to_idx = {gid: i for i, gid in enumerate(gaia_catalog["Gaia_id"])}
    image_names = sorted(stars_per_image.keys())

    star_in_image = {}
    for img in image_names:
        df = stars_per_image[img]
        idxs = np.array([star_id_to_idx[gid] for gid in df["Gaia_id"]
                         if gid in star_id_to_idx], dtype=int)
        mask = df["Gaia_id"].isin(star_id_to_idx)
        star_in_image[img] = idxs

    return star_id_to_idx, image_names, star_in_image


# ── Public entry point ────────────────────────────────────────────────────────

_GAIA_RAW_OVERRIDE = None     # 12-16 ramfix: rows passed by the indv parent (worker side)
_KEEP_GAIA_RAW = False        # 12-16 ramfix: parent side, keep the raw table of the next load
_LAST_GAIA_RAW = None
_INDV_MIN_STARS = None        # 12-22: set by the indv worker when the parent loaded no image; see IndvSkip


class IndvSkip(RuntimeError):
    """12-22: a single-image fit whose image has no usable Gaia star or fewer than --bp3m_min_stars (the parent used to load
    every image first to drop these; now the image's own worker finds out when it loads it)."""



def load_image_data_flc(data_root, field_name: str,
                        pos_err_floor: float = _MIN_POS_ERR_PX,
                        restrict_images: "set[str] | frozenset[str] | None" = None,
                        gaia_csv: "str | Path | list | None" = None,
                        use_delve: bool = False,
                        delve_use_for_align: bool = False,
                        pos_corr_table: "str | Path | None" = None,
                        n_processes: int = 1,
                        pos_corr_model: "str | None" = None,
                        write_summary: bool = True,
                        telescopes: "list[str] | None" = None):
    """
    Load BP3M inputs from the new FLC-based pipeline layout.

    telescopes : the run's image telescopes ('HST', 'JWST'); only their image
        folders are read.  None = every telescope folder of the field.

    write_summary : the field-level HST/image_transformation_summaries.csv is
        written only when this is True and the load is not restricted to an
        image list.  Population fits pass False: they are readers of a field
        and must not replace a file that the alignment pipeline owns (audit
        PF-1, 2026-12-23).

    Directory layout expected::

        {data_root}/{field_name}/
            HST/mastDownload/HST/
                {img_name}/
                    {img_name}_flc.fits
                    {img_name}_flc_catalog.fits
                    transformation.csv
                    matched_gaia.csv
            Gaia/
                *_gaia.csv   (same format as the existing pipeline)

    Returns
    -------
    images : dict[image_name → dict]
    stars_per_image : dict[image_name → pd.DataFrame]
    gaia_catalog : pd.DataFrame
        Same types and column conventions as load_image_data().
    """
    if use_delve:
        from bp3m.gaia_release import is_dr4 as _is_dr4
        if _is_dr4():      # 12-02 (user: nothing DR3 on a DR4 run): the DELVE match + frame are tied to Gaia DR3 (<field>/Gaia)
            raise SystemExit('use_delve: the DELVE cross-match and its frame are tied to Gaia DR3; a Gaia DR4 run cannot use them '
                             '(rerun the DELVE match on DR4 first, or set BP3M_GAIA_RELEASE=dr3)')
    data_root  = Path(data_root)
    field_path = data_root / field_name
    # one root per telescope: {field}/HST/mastDownload/HST, {field}/JWST/mastDownload/JWST
    image_roots = run_image_roots(field_path, telescopes, restrict_images)
    hst_root   = field_path / "HST" / "mastDownload" / "HST"
    gaia_dir   = field_path / _gaia_subdir()

    if not image_roots:
        raise FileNotFoundError(
            f"No image directory found for {field_name}: expected "
            f"{field_path / 'HST' / 'mastDownload' / 'HST'} or {field_path / 'JWST' / 'mastDownload' / 'JWST'}")

    # ── Gaia catalog ──────────────────────────────────────────────────────────
    # Only the gaia_cols subset (below) survives into gaia_catalog, so restrict
    # (resolver for the no-explicit-path case is module-level: resolve_gaia_csvs)
    # parsing to those columns — Gaia archive CSVs are ~100 columns wide and
    # parse time dominates dense-field loads otherwise.
    _gaia_usecols = {
        "SOURCE_ID", "source_id", "ra", "dec", "ra_error", "dec_error",
        "ra_dec_corr", "ra_parallax_corr", "ra_pmra_corr", "ra_pmdec_corr",
        "dec_parallax_corr", "dec_pmra_corr", "dec_pmdec_corr",
        "parallax", "parallax_error", "parallax_pmra_corr",
        "parallax_pmdec_corr", "pmra", "pmra_error", "pmra_pmdec_corr",
        "pmdec", "pmdec_error", "ref_epoch", "ruwe", "pseudocolour",
        "gmag", "gmag_error", "bpmag", "bpmag_error", "rpmag", "rpmag_error",
        "bp_rp", "bp_rp_error", "astrometric_excess_noise_sig",
        "v3_domain",                # 11-11: model copies only (reference domain cut)
        "q0_sol", "q0_astrom_ok", "q0_ref_ok", "q0_clean", "q0_colour_ok", "q0_reason", "phot_class", "z_cstar", "n10", "n10_56", "d4k_status", "d4k_flags", "d4k_n10_low_conf", "d4k_k_pmra", "d4k_k_pmdec", "d4k_k_plx",   # 12-03: DR4 quality q0 (bp3m.gaia_quality)
    }

    from . import gaia_store as _gstore
    _gs_fp = None
    if _gstore.enabled() and _GAIA_RAW_OVERRIDE is None:
        # 12-16 store1 (BP3M_GAIA_STORE=1): the Gaia rows inside the subset discs of the images loaded here (every Gaia source
        # matched in an image lies inside its disc: bp3m.pipeline.cross_match._gaia_subset_for_image), from the shared store
        from .pipeline.cross_match import GAIA_SUBSET_MARGIN_ARCSEC as _gs_margin
        _gs_dirs = [d for d in sorted(p for p in hst_root.iterdir() if p.is_dir())
                    if (restrict_images is None or d.name in restrict_images) and (d / f'{d.name}_flc.fits').exists()]
        _gs_fp = _gstore.images_footprint([d / f'{d.name}_flc.fits' for d in _gs_dirs], _gs_margin) if _gs_dirs else None
        if _gs_fp is not None:
            print(f"Gaia store footprint: {_gs_fp.describe()} ({len(_gs_dirs)} images)", flush=True)

    def _read_gaia_csv(path):
        # 12-03 (user): one DR4 Gaia reader (bp3m.gaia_quality: sidecar + q0); DR3 = the same pd.read_csv as before
        if _gstore.enabled():
            return _gstore.copy_rows(field_name, [path], _gs_fp, usecols=lambda c: c in _gaia_usecols)[0] \
                     .rename(columns={"SOURCE_ID": "source_id"})
        from .gaia_quality import read_gaia_csv as _rgc
        return _rgc(path, usecols=lambda c: c in _gaia_usecols, what='Gaia catalogue') \
                 .rename(columns={"SOURCE_ID": "source_id"})

    # 12-16 ramfix (BP3M_RAMFIX=1): an indv worker gets the rows of the field Gaia table it needs from the parent (the
    # rows whose source_id is matched in its image, in the table's own order) instead of re-reading the whole table per image;
    # every later step keeps only the observed rows (the trim below), so the result is the same
    global _LAST_GAIA_RAW
    # Which CSVs, and how they are combined (each mode keeps its original de-duplication order)
    if _GAIA_RAW_OVERRIDE is not None:
        _gaia_mode, _gaia_paths = "override", []      # merge 12-26: ours' override branch, read in _build_gaia_catalog below
    elif gaia_csv is not None:
        if isinstance(gaia_csv, (list, tuple)):
            _gaia_mode, _gaia_paths = "list", [Path(p) for p in gaia_csv]
            missing = [p for p in _gaia_paths if not p.exists()]
            if missing:
                raise FileNotFoundError(f"Gaia CSV(s) not found: {missing}")
        else:
            gaia_csv = Path(gaia_csv)
            if not gaia_csv.exists():
                raise FileNotFoundError(f"Gaia CSV not found: {gaia_csv}")
            _gaia_mode, _gaia_paths = "single", [gaia_csv]
    else:
        _gaia_paths, _from_sidecar = resolve_gaia_csvs(field_path)
        if not _gaia_paths:
            raise FileNotFoundError(f"No Gaia catalog files found in {gaia_dir}")
        _gaia_mode = "resolved"

    def _build_gaia_catalog():
        global _LAST_GAIA_RAW
        if _gaia_mode == "override":
            gaia_raw = _GAIA_RAW_OVERRIDE
            print(f"Gaia catalog: {len(gaia_raw)} rows of the field table passed by the parent (BP3M_RAMFIX)", flush=True)
        elif _gaia_mode == "list":
            gaia_frames = [_read_gaia_csv(p) for p in _gaia_paths]
            gaia_raw = (pd.concat(gaia_frames, ignore_index=True)
                        .drop_duplicates("source_id"))
            print(f"Loading {len(_gaia_paths)} Gaia catalogs "
                  f"({len(gaia_raw)} unique stars)")
        elif _gaia_mode == "single":
            print(f"Loading Gaia catalog: {_gaia_paths[0].name}", flush=True)
            import time as _time
            _t0 = _time.time()
            gaia_raw = _read_gaia_csv(_gaia_paths[0])
            print(f"  {len(gaia_raw)} rows in {_time.time()-_t0:.1f}s", flush=True)
        else:
            if _from_sidecar:
                print(f"Loading {len(_gaia_paths)} Gaia CSV(s) from the "
                      f"{field_name}_gaia_files.json sidecar.")
            elif len(_gaia_paths) > 1:
                print(f"Loading {len(_gaia_paths)} Gaia CSV files (concatenated).")
            gaia_frames = [_read_gaia_csv(f) for f in _gaia_paths]
            gaia_raw = pd.concat(gaia_frames, ignore_index=True).drop_duplicates("source_id")

        if _KEEP_GAIA_RAW:
            _LAST_GAIA_RAW = gaia_raw                 # 12-16 ramfix: the parent keeps the table it read once
        gaia_cols = [
            "source_id", "ra", "dec", "ra_error", "dec_error", "ra_dec_corr",
            "ra_parallax_corr", "ra_pmra_corr", "ra_pmdec_corr",
            "dec_parallax_corr", "dec_pmra_corr", "dec_pmdec_corr",
            "parallax", "parallax_error", "parallax_pmra_corr", "parallax_pmdec_corr",
            "pmra", "pmra_error", "pmra_pmdec_corr", "pmdec", "pmdec_error",
            "ref_epoch", "ruwe", "pseudocolour", "gmag", "gmag_error",
            "bpmag", "bpmag_error", "rpmag", "rpmag_error", "bp_rp", "bp_rp_error",
            "astrometric_excess_noise_sig", "v3_domain",
            "q0_sol", "q0_astrom_ok", "q0_ref_ok", "q0_clean", "q0_colour_ok", "q0_reason", "phot_class", "z_cstar", "n10", "n10_56", "d4k_status", "d4k_flags", "d4k_n10_low_conf", "d4k_k_pmra", "d4k_k_pmdec", "d4k_k_plx",
        ]
        gaia_catalog = (
            gaia_raw[__import__('bp3m.gaia_quality', fromlist=['keep_cols']).keep_cols(gaia_cols, gaia_raw.columns)]   # 12-03: + DR4 carry
            .dropna(subset=["ra", "dec"])
            .sort_values("source_id")
            .drop_duplicates("source_id", keep="first")
            .reset_index(drop=True)
        )
        gaia_catalog.rename(
            columns={"source_id": "Gaia_id", "ref_epoch": "Gaia_time"}, inplace=True
        )
        # 11-11: Gaia astrometry of rows outside the model copy's calibration domain is not used (bp3m.gaia_model)
        from .gaia_model import apply_reference_domain as _gm_ref_domain
        gaia_catalog = _gm_ref_domain(gaia_catalog, f"{field_name} Gaia catalogue")
        return gaia_catalog

    # d4k-jwst merge: no slim parquet cache (it was keyed on the input CSVs only, not on the Gaia model / domain /
    # DR4 sidecar settings this build depends on): the catalogue is built exactly as on the d4k line
    gaia_catalog = _build_gaia_catalog()

    # Build a float64-keyed lookup for recovering exact int64 Gaia IDs from
    # matched_gaia.csv files that stored gaia_source_id as float (scientific
    # notation).  float(int64_id) is the same rounding that pandas applies when
    # writing an int64 column as float, so the dict keys match what the CSV
    # reader returns even when precision is lost.
    # (GaiaIdFloatMap: same answers as that dict, vectorised.)
    gaia_float_to_int64 = GaiaIdFloatMap(gaia_catalog["Gaia_id"].to_numpy(np.int64))

    # ── Per-image data ────────────────────────────────────────────────────────
    img_dirs = sorted((p for r in image_roots for p in r.iterdir() if p.is_dir()),
                      key=lambda p: p.name)

    images: dict          = {}
    stars_per_image: dict = {}
    summary_rows: list    = []

    # ascending int64 (gaia_catalog is sorted by source_id): membership by binary search
    gaia_ids_sorted = gaia_catalog["Gaia_id"].to_numpy(np.int64)
    if len(gaia_ids_sorted) > 1 and not np.all(gaia_ids_sorted[1:] >= gaia_ids_sorted[:-1]):
        gaia_ids_sorted = np.sort(gaia_ids_sorted)

    _pos_corr = None
    _n_corr_imgs: list = []
    if pos_corr_table is not None:
        from bp3m.pos_corr import PseudoGDCSet
        _pos_corr = PseudoGDCSet(pos_corr_table)
        print(f"  Pseudo-GDC corrections: {_pos_corr.summary}")
    if pos_corr_model is not None:
        from bp3m.pos_corr_basis import make_pos_corr
        print(f"  Learned GDC correction (pos_corr_model): {make_pos_corr(pos_corr_model).summary}")

    skipped = []
    observed_gaia_ids: set = set()
    _n_load = (len(img_dirs) if restrict_images is None
               else min(len(img_dirs), len(restrict_images)))
    _work = [(str(d), d.name) for d in img_dirs
             if restrict_images is None or d.name in restrict_images]

    if n_processes > 1 and len(_work) > 8:
        # Parallel per-image loading: order-preserving map, same worker code
        # path as serial (meta + stars_df + pos_corr match flag per image).
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing as _mp
        _ctx = _mp.get_context("forkserver")
        _pool = ProcessPoolExecutor(
            max_workers=min(n_processes, len(_work)),
            mp_context=_ctx, initializer=_loader_pool_init,
            initargs=(gaia_float_to_int64, pos_err_floor, pos_corr_table, True, pos_corr_model,
                      {k: os.environ.get(k) for k in __import__('bp3m.match_files', fromlist=['ENV_KEYS']).ENV_KEYS}))
        _results = _pool.map(_load_one_image, _work, chunksize=8)
    else:
        _pool = None
        _loader_pool_init(gaia_float_to_int64, pos_err_floor, pos_corr_table, pos_corr_model=pos_corr_model,
                          pin_blas=False)
        _results = map(_load_one_image, _work)

    if _n_load > 50:
        from tqdm import tqdm as _tqdm
        _results = _tqdm(_results, total=len(_work),
                         desc="  Loading image data", unit="img",
                         dynamic_ncols=True)
    for img_name, meta, stars_df, _corr_matched in _results:
        if meta is None:
            skipped.append(img_name)
            continue
        if _corr_matched:
            _n_corr_imgs.append(img_name)
        _prealign_only = bool(meta.get("prealign_only", False))
        if (stars_df is None or len(stars_df) == 0) and not _prealign_only:
            skipped.append(img_name)
            continue

        # Keep only stars that are in the Gaia catalog
        in_gaia = _in_sorted(gaia_ids_sorted, stars_df["Gaia_id"].to_numpy())
        stars_df = stars_df[in_gaia].reset_index(drop=True)
        if len(stars_df) == 0 and not _prealign_only:
            skipped.append(img_name)
            continue

        images[img_name]          = meta
        stars_per_image[img_name] = stars_df

        # Track which Gaia sources are observed (set accumulation; a
        # full-catalog isin per image is O(n_images x n_gaia) — minutes of
        # silent stall on Omega_Cen's 1677 images)
        observed_gaia_ids.update(stars_df["Gaia_id"].values)

        summary_rows.append({
            "image_name":       img_name,
            "ra":               meta["ra0"],
            "dec":              meta["dec0"],
            "real_img_pix_scale": meta["pixel_scale"],
            "rot":              meta["rotation_deg"],
            "orig_pixel_scale": meta["orig_pixel_scale"],
            "orig_rot":         meta["orig_rot_deg"],
            "pix_scale_ratio":  meta["pixel_scale_ratio"],
            "on_axis_skew":     meta["on_skew"],
            "off_axis_skew":    meta["off_skew"],
            "HST_time":         meta["hst_time_mjd"],
            "instrument":       meta["instrument"],
            "detector":         meta["detector"],
            "filter":           meta["filter"],
            "Xo":               meta["Xo"],
            "Yo":               meta["Yo"],
            "Wo":               meta["Wo"],
            "Zo":               meta["Zo"],
            "AG":               meta["AG"],
            "BG":               meta["BG"],
            "CG":               meta["CG"],
            "DG":               meta["DG"],
            "xs_o":             meta["xs_o"],
            "ys_o":             meta["ys_o"],
            "xt_o":             meta["xt_o"],
            "yt_o":             meta["yt_o"],
            "n_matched":        len(stars_df),
        })

    if _pool is not None:
        _pool.shutdown()

    keep_gaia_mask = gaia_catalog["Gaia_id"].isin(observed_gaia_ids).to_numpy()

    if _pos_corr is not None:
        print(f"  Pseudo-GDC applied to {len(_n_corr_imgs)}/{len(images)} "
              f"loaded images (others: no matching inst/det/filter)")

    _n_pre = sum(1 for m in images.values() if m.get("prealign_only"))
    if _n_pre:
        print(f"  {_n_pre} JWST frame(s) admitted with a sibling-predicted transformation and no Gaia stars "
              f"(transformation_prealign.csv; geometry from the visit link prior)")
    _n_jw = sum(1 for m in images.values() if str(m.get("telescope", "HST")).upper() == "JWST")
    if _n_jw:
        _n_wcs = sum(1 for m in images.values() if m.get("scale_prior_source") == "wcs_gdc")
        print(f"  JWST scale prior centre: header-WCS GDC-frame scale for {_n_wcs}/{_n_jw} frame(s)"
              + (f" (config x VA_SCALE for the other {_n_jw - _n_wcs}: no 'initial_scale' in their transformation file)" if _n_wcs < _n_jw else ""))
    if skipped:
        print(f"  Skipped {len(skipped)} directories (missing required files): "
              f"{skipped}")

    # ── Cross-match catalog: per-image trustworthiness ────────────────────────
    # cross_match_catalog.csv (one row per star×filter_camera) records which
    # images each star is trustworthy in.  Initial use_for_alignment rules:
    #
    #   Global exclusion (all images):
    #     n_trustworthy == 0, or any_trustworthy False → excluded (poor cross-match consistency)
    #       (this comment said "<= 1" until 12-23; the code below has used == 0 throughout)
    #     is_star_any_image == False        → excluded (classified non-star everywhere)
    #
    #   Per-image exclusion (specific star×image pair):
    #     img in outlier_images            → excluded (cross-match photometric outlier)
    #     (non_star_images is NOT applied per-image: per-exposure PSF-fit
    #      classifications are unreliable for faint stars in ACS data.
    #      The global is_star_any_image=False guard is sufficient.)
    #
    # All excluded pairs remain candidates for re-admission by the Phase 2 EM
    # residual tests — exclusion here only affects the initial alignment sample.
    # The is_star tier (all > any > neither) naturally emerges from how populated
    # non_star_images is: is_star_all_images=True stars have no non_star_images.
    xm_path = __import__('bp3m.match_files', fromlist=['path']).field_path(field_path, "cross_match_catalog")   # 11-29: keyed by the run key
    # 12-27 (job 1386zu): each matching step (one per image telescope) writes its own catalogue; rows name their images, so the
    # catalogues of all image telescopes of the run are read together.  One telescope: the one file, as before.
    _xm_paths = [p for p in __import__('bp3m.match_files', fromlist=['path']).field_paths(field_path, "cross_match_catalog") if p.exists()]
    xm = None
    if _xm_paths:
        xm_path = _xm_paths[0]
        xm = (pd.read_csv(xm_path, dtype={"gaia_source_id": str}) if len(_xm_paths) == 1 else
              pd.concat([pd.read_csv(p, dtype={"gaia_source_id": str}) for p in _xm_paths], ignore_index=True, sort=False))
        if len(_xm_paths) > 1:
            print(f"  Cross-match catalogues of {len(_xm_paths)} image telescopes read together: {[p.name for p in _xm_paths]}")
        has_star_cols = "is_star_any_image" in xm.columns

        def _parse_imglist(raw) -> set:
            if pd.isna(raw) or str(raw).strip() == "":
                return set()
            return {s.strip() for s in str(raw).split(",") if s.strip()}

        # Build (gaia_source_id, img_name) → trusted bool.
        # zip over pre-extracted columns instead of iterrows: identical per-row
        # values without a pandas Series per row (iterrows dominated dense-field
        # load time).
        trust_lookup: dict[tuple[str, str], bool] = {}
        # 12-16 ramfix (BP3M_RAMFIX=1): a restricted load (indv fits) only needs the keys of its own images; rows whose
        # image_list cannot name one of them (substring test) are skipped.  _rf_ids keeps the warning check below on all rows.
        _rf_keep = (set(stars_per_image) if (os.environ.get('BP3M_RAMFIX') == '1' and restrict_images is not None) else None)
        _rf_ids = set() if _rf_keep is not None else None
        _col = lambda name, default: (xm[name].to_numpy() if name in xm.columns
                                      else np.full(len(xm), default, object))
        for sid_raw, il_raw, out_raw, n_trust_raw, any_trust_raw, star_raw in zip(
                xm["gaia_source_id"].to_numpy(), xm["image_list"].to_numpy(),
                _col("outlier_images", ""), xm["n_trustworthy"].to_numpy(),
                xm["any_trustworthy"].to_numpy(),
                _col("is_star_any_image", True)):
            sid      = str(sid_raw)
            if _rf_keep is not None:
                _il = str(il_raw)
                if any(s.strip() for s in _il.split(",")):
                    _rf_ids.add(sid)
                if not any(k in _il for k in _rf_keep):
                    continue
            img_list = [s.strip() for s in str(il_raw).split(",") if s.strip()]

            outlier_set  = _parse_imglist(out_raw)
            # Per-image non-star flags are unreliable: a faint star can fail the
            # PSF-fit quality criterion in one exposure but pass in another.
            # The global is_star_any_image=False check (above) is the conservative
            # guard; per-image non-star exclusion is too aggressive for ACS images
            # where ~30% of detections get misclassified in individual exposures.
            excluded_set = outlier_set

            n_trust   = int(n_trust_raw)
            any_trust = bool(any_trust_raw)
            is_star_any = bool(star_raw) if has_star_cols else True

            # Global exclusion: never trustworthy OR non-star in every image.
            # n_trust == 0 means the star was an outlier in every image it appeared
            # in — a strong sign of a bad cross-match or chance alignment.
            # n_trust == 1 is allowed: the star was consistent in at least one
            # image, which is the best we can do for sparsely-observed or
            # single-image fields.  Per-image exclusion below handles any
            # image-specific quality issues for such stars.
            globally_excluded = (n_trust == 0) or (not is_star_any)

            for img in img_list:
                if _rf_keep is not None and img not in _rf_keep:
                    continue
                if globally_excluded:
                    trusted = False
                elif any_trust:
                    trusted = img not in excluded_set
                else:
                    trusted = False
                trust_lookup[(sid, img)] = trusted

        # Apply to each image's use_for_alignment / use_for_fit
        n_flagged = 0
        # Guard against a silently useless catalogue: ids here are matched as
        # STRINGS, so a legacy cross_match_catalog.csv whose gaia_source_id was
        # float-formatted ("3.88e+18") matches nothing and every pair defaults
        # to trusted=True below.  Detect that case and say so.
        _catalog_ids = _rf_ids if _rf_keep is not None else {sid for sid, _ in trust_lookup}
        _star_ids = set()
        for _df in stars_per_image.values():
            _star_ids.update(_df["Gaia_id"].astype(str))
        if _catalog_ids and not (_catalog_ids & _star_ids):
            print("  WARNING: cross_match_catalog.csv gaia_source_id values match "
                  "NO loaded star ids (float-formatted legacy catalogue?) — the "
                  "trustworthiness filter is a no-op this run.")
        for img_name, df in stars_per_image.items():
            for gid in df["Gaia_id"].astype(str):
                trust_lookup.setdefault((gid, img_name), True)

            trusted_mask = np.array([
                trust_lookup[(gid, img_name)]
                for gid in df["Gaia_id"].astype(str)
            ])
            before = int(df["use_for_alignment"].sum())
            # Snapshot BEFORE the trust filter.  The solver reads this as the
            # Phase-6 flag: a pair with use_for_align_init_flag=True but
            # use_for_alignment=False is a real match flagged inactive by the
            # cross-match.  Phase-6 pairs are currently excluded from BOTH
            # tiers (alignment re-admission widened ngc_7099 member PMs;
            # astrometry-tier re-admission fed blend epochs back into stellar
            # PMs and cascaded into test-3/4 expulsions -- tried and reverted
            # 2026-09-02).  The flag is kept for diagnostics and for a future
            # post-solve per-star refit.
            # Without this column the module docstring's promise that "excluded
            # pairs remain candidates for re-admission" was false in the v1
            # pipeline -- only the v2 master loader ever set it, so trust-
            # flagged pairs (2349 on Leo_I) were permanently excluded.
            df["use_for_align_init_flag"] = df["use_for_alignment"].copy()
            df["use_for_alignment"] = df["use_for_alignment"] & trusted_mask
            df["use_for_fit"]       = df["use_for_fit"]       & trusted_mask
            n_flagged += before - int(df["use_for_alignment"].sum())

        print(f"  Cross-match catalog applied: {n_flagged} star-image pairs "
              f"flagged not-trustworthy (use_for_alignment→False)"
              + (f"  [is_star columns present]" if has_star_cols else ""))
    else:
        print(f"  No cross_match_catalog.csv found at {xm_path}; "
              f"skipping trustworthiness filter")

    # ── Trim Gaia catalog to observed stars ───────────────────────────────────
    gaia_catalog = (
        gaia_catalog[keep_gaia_mask]
        .sort_values("Gaia_id")
        .reset_index(drop=True)
    )

    # DELVE-only sources have synthetic negative Gaia IDs.  Exclude them when
    # DELVE is not requested so the Gaia-only analysis is unaffected.
    if not use_delve and 'Gaia_id' in gaia_catalog.columns:
        n_before = len(gaia_catalog)
        gaia_catalog = gaia_catalog[gaia_catalog['Gaia_id'] >= 0].reset_index(drop=True)
        n_removed = n_before - len(gaia_catalog)
        if n_removed > 0:
            print(f"  DELVE-only sources excluded (no --delve_dir): {n_removed} rows removed")

    # ── DELVE prior enrichment ─────────────────────────────────────────────────
    # Merge per-source DELVE PM covariance columns onto gaia_catalog so the
    # solver can tighten the PM prior for Gaia+DELVE matched stars.
    _DELVE_PRIOR_COLS = [
        'delve_pmra', 'delve_pmdec',
        'delve_pmra_error', 'delve_pmdec_error',
        'delve_parallax', 'delve_parallax_error',
        'delve_ra_error', 'delve_dec_error',
        'delve_ra_cat', 'delve_dec_cat',
        'delve_corr_ra_dec', 'delve_corr_ra_plx', 'delve_corr_ra_pmra',
        'delve_corr_ra_pmdec', 'delve_corr_dec_plx', 'delve_corr_dec_pmra',
        'delve_corr_dec_pmdec', 'delve_corr_plx_pmra', 'delve_corr_plx_pmdec',
        'delve_corr_pmra_pmdec',
        # Photometry — carried through to gaia_cat so sky CMD plots can use DELVE colours
        'delve_gmag', 'delve_rmag', 'delve_imag', 'delve_zmag',
    ]
    if xm is not None and use_delve:
        xm_gaia = xm[xm['gaia_source_id'].notna()].copy()
        avail = [c for c in _DELVE_PRIOR_COLS if c in xm_gaia.columns]
        if avail:
            xm_gaia['_gid'] = pd.to_numeric(
                xm_gaia['gaia_source_id'], errors='coerce')
            xm_prior = (xm_gaia.dropna(subset=['_gid'])
                        .groupby('_gid')[avail].first().reset_index()
                        .rename(columns={'_gid': 'Gaia_id'}))
            xm_prior['Gaia_id'] = xm_prior['Gaia_id'].astype(np.int64)
            gaia_catalog = gaia_catalog.merge(xm_prior, on='Gaia_id', how='left')
            # Nullify astrometric columns for entries with incomplete 5×5 covariance
            # (handles cached matched_delve.csv that predates the cross-match filter).
            _sig_cols_gc = ['delve_ra_error', 'delve_dec_error', 'delve_pmra_error',
                            'delve_pmdec_error', 'delve_parallax_error']
            _present = [c for c in _sig_cols_gc if c in gaia_catalog.columns]
            if _present:
                _valid = np.ones(len(gaia_catalog), dtype=bool)
                for _c in _present:
                    _s = pd.to_numeric(gaia_catalog[_c], errors='coerce')
                    _valid &= _s.notna() & (_s > 0)
                _astrom_null = [c for c in _DELVE_PRIOR_COLS if c in gaia_catalog.columns]
                gaia_catalog.loc[~_valid, _astrom_null] = np.nan
            n_delve_pm = int(gaia_catalog.get('delve_pmra_error', pd.Series(dtype=float)).notna().sum())
            print(f"  DELVE priors merged: {n_delve_pm} Gaia sources with DELVE PM covariance")

    # ── DELVE-only star loading ────────────────────────────────────────────────
    # Collect DELVE sources (across all images) whose HST detections were never
    # matched to Gaia.  Add them as synthetic catalog rows so the solver can
    # constrain their PMs using the DELVE prior.
    delve_only_rows: list[dict] = []    # one entry per unique delve_source_id
    delve_id_to_gaia_id: dict[int, int] = {}

    for img_dir in (img_dirs if use_delve else []):
        img_name = img_dir.name
        if restrict_images is not None and img_name not in restrict_images:
            continue
        if img_name not in images:
            continue

        delve_path = img_dir / "matched_delve.csv"
        gaia_path  = __import__('bp3m.match_files', fromlist=['path']).path(img_dir, "matched")
        if not delve_path.exists():
            continue

        delve = pd.read_csv(delve_path)
        if 'hst_index' not in delve.columns or 'delve_source_id' not in delve.columns:
            continue

        gaia_hst_idx: set = set()
        if gaia_path.exists():
            gaia_match = pd.read_csv(gaia_path, usecols=['hst_index'])
            gaia_hst_idx = set(gaia_match['hst_index'].tolist())

        delve_only = delve[~delve['hst_index'].isin(gaia_hst_idx)].copy()
        for _, row in delve_only.iterrows():
            did = int(row['delve_source_id'])
            if did not in delve_id_to_gaia_id:
                # synthetic negative Gaia_id — unique, negative, fits int64
                delve_id_to_gaia_id[did] = -did
                # Collect astrometry for the synthetic catalog entry
                delve_only_rows.append({
                    'delve_source_id': did,
                    'ra':    row.get('delve_ra_prop', np.nan),
                    'dec':   row.get('delve_dec_prop', np.nan),
                    'pmra':  row.get('delve_pmra', np.nan),
                    'pmdec': row.get('delve_pmdec', np.nan),
                    'delve_pmra':              row.get('delve_pmra', np.nan),
                    'delve_pmdec':             row.get('delve_pmdec', np.nan),
                    'delve_pmra_error':        row.get('delve_pmra_error', np.nan),
                    'delve_pmdec_error':       row.get('delve_pmdec_error', np.nan),
                    'delve_parallax':          row.get('delve_parallax', np.nan),
                    'delve_parallax_error':    row.get('delve_parallax_error', np.nan),
                    'delve_ra_error':          row.get('delve_ra_error', np.nan),
                    'delve_dec_error':         row.get('delve_dec_error', np.nan),
                    'delve_ra_cat':            row.get('delve_ra_cat', np.nan),
                    'delve_dec_cat':           row.get('delve_dec_cat', np.nan),
                    'delve_corr_ra_dec':       row.get('delve_corr_ra_dec', 0.0),
                    'delve_corr_ra_plx':       row.get('delve_corr_ra_plx', 0.0),
                    'delve_corr_ra_pmra':      row.get('delve_corr_ra_pmra', 0.0),
                    'delve_corr_ra_pmdec':     row.get('delve_corr_ra_pmdec', 0.0),
                    'delve_corr_dec_plx':      row.get('delve_corr_dec_plx', 0.0),
                    'delve_corr_dec_pmra':     row.get('delve_corr_dec_pmra', 0.0),
                    'delve_corr_dec_pmdec':    row.get('delve_corr_dec_pmdec', 0.0),
                    'delve_corr_plx_pmra':     row.get('delve_corr_plx_pmra', 0.0),
                    'delve_corr_plx_pmdec':    row.get('delve_corr_plx_pmdec', 0.0),
                    'delve_corr_pmra_pmdec':   row.get('delve_corr_pmra_pmdec', 0.0),
                    'delve_gmag': row.get('delve_gmag', np.nan),
                    'delve_rmag': row.get('delve_rmag', np.nan),
                    'delve_imag': row.get('delve_imag', np.nan),
                    'delve_zmag': row.get('delve_zmag', np.nan),
                    'gmag':  row.get('delve_rmag', np.nan),  # r ≈ G for red stars
                })

    if delve_only_rows:
        delve_only_df = pd.DataFrame(delve_only_rows)
        delve_only_df['Gaia_id']   = delve_only_df['delve_source_id'].apply(
            lambda did: delve_id_to_gaia_id[int(did)])
        delve_only_df['Gaia_time'] = 2016.0

        # Ensure all Gaia columns exist (NaN for missing ones)
        for col in gaia_catalog.columns:
            if col not in delve_only_df.columns:
                delve_only_df[col] = np.nan

        gaia_catalog = pd.concat(
            [gaia_catalog, delve_only_df[gaia_catalog.columns]],
            ignore_index=True)

        # Add DELVE-only detections to stars_per_image
        n_delve_only_added = 0
        for img_dir in img_dirs:
            img_name = img_dir.name
            if restrict_images is not None and img_name not in restrict_images:
                continue
            if img_name not in images:
                continue

            gaia_path = __import__('bp3m.match_files', fromlist=['path']).path(img_dir, "matched")
            gaia_hst_idx = set()
            if gaia_path.exists():
                gaia_match = pd.read_csv(gaia_path, usecols=['hst_index'])
                gaia_hst_idx = set(gaia_match['hst_index'].tolist())

            delve_only_stars = _build_delve_only_stars_df(
                img_dir, img_name, gaia_hst_idx, delve_id_to_gaia_id, pos_err_floor,
                delve_use_for_align=delve_use_for_align,
                pos_corr_model=(_LDR_STATE.get('pcm') if _LDR_STATE.get('pcm') is not None else (make_pos_corr(pos_corr_model) if pos_corr_model else None)),
                pos_corr=_pos_corr, meta=images.get(img_name))
            if delve_only_stars is not None and len(delve_only_stars):
                # Keep only sources that made it into gaia_catalog
                valid_ids = set(gaia_catalog['Gaia_id'].values)
                delve_only_stars = delve_only_stars[
                    delve_only_stars['Gaia_id'].isin(valid_ids)].reset_index(drop=True)
                if len(delve_only_stars):
                    existing = stars_per_image[img_name]
                    stars_per_image[img_name] = pd.concat(
                        [existing, delve_only_stars], ignore_index=True)
                    n_delve_only_added += len(delve_only_stars)

        print(f"  DELVE-only: {len(delve_id_to_gaia_id)} unique sources, "
              f"{n_delve_only_added} per-image detections added")

    # ── Write image summary CSV ───────────────────────────────────────────────
    # Full loads only: a restricted load (per-image indv fits, resume passes)
    # would clobber the field-level summary with a partial one — last writer
    # wins, and downstream completeness checks then under-count the field.
    if summary_rows and restrict_images is None and write_summary:
        summary_df  = pd.DataFrame(summary_rows)
        # legacy location {field}/HST/ (the HST root's grandparent); hst_root no longer exists since the
        # loader iterates image_roots (HST + JWST) -- pop-fit v1 on And_XIV_JWST_dev hit the NameError
        summary_path = field_path / "HST" / "image_transformation_summaries.csv"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        # private name, then rename: two loads at once cannot leave a torn file
        _tmp_summary = summary_path.with_name(f"{summary_path.name}.tmp{os.getpid()}")
        summary_df.to_csv(_tmp_summary, index=False)
        os.replace(_tmp_summary, summary_path)
        print(f"  Image summary written to '{summary_path}'")

    print(f"  {len(images)} images loaded, "
          f"{len(gaia_catalog)} Gaia sources observed")
    for img_name, df in sorted(stars_per_image.items()):
        meta = images[img_name]
        print(f"    {img_name}: {len(df)} matched stars  "
              f"[{meta['instrument']}/{meta['detector']} {meta['filter']}]")

    if _INDV_MIN_STARS is not None and restrict_images is not None and len(restrict_images) == 1:
        _n1 = len(stars_per_image.get(next(iter(restrict_images)), ()))
        if _n1 == 0 or _n1 < _INDV_MIN_STARS:
            raise IndvSkip(f'{_n1} usable Gaia stars (--bp3m_min_stars {_INDV_MIN_STARS})')
    return images, stars_per_image, gaia_catalog
