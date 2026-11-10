"""
Step 4: Cross-match HST PSF catalogs against Gaia using gaia_cross_match.

For each image directory that contains {obs_id}_flc_catalog.fits, calls
gaia_cross_match.cross_match.process_single_image and writes:
    matched_gaia.csv        — HST↔Gaia matched pairs
    transformation.csv      — affine transformation parameters
    diagnostic_plots.png    — 8-panel diagnostic figure
    offset_histogram.png    — 2D offset histogram from discovery step

Gaia data is loaded from {output_dir}/{field}/Gaia/*.csv.

Extension note
--------------
JWST cross-matching will use the same gaia_cross_match code once it handles
JWST-specific pixel scales and FITS header conventions. Pass telescope='JWST'
once that support is in place.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from bp3m.instrument_config import (
    XMATCH_SIGMA_ROT_DEG   as _DEFAULT_SIGMA_ROT_DEG,
    XMATCH_SIGMA_SCALE     as _DEFAULT_SIGMA_SCALE,
    XMATCH_SIGMA_SKEW      as _DEFAULT_SIGMA_SKEW,
)


def _find_image_folders(output_dir: Path, field_name: str,
                         telescope: str = 'HST', im_type: str | None = None) -> list[dict]:
    """
    Return list of dicts with keys {root, catalog, flc} for each image that
    has both a science FITS file and a matching _catalog.fits.  The key is named
    'flc' for every telescope (JWST: the _cal.fits file).
    """
    if im_type is None:
        im_type = '_cal' if telescope.upper() == 'JWST' else '_flc'
    root = (Path(output_dir) / field_name / telescope.upper()
            / "mastDownload" / telescope.upper())
    folders = []
    if not root.exists():
        return folders
    for obs_dir in sorted(root.iterdir()):
        if not obs_dir.is_dir():
            continue
        name   = obs_dir.name
        suffix = f"{im_type}.fits"
        flc    = obs_dir / f"{name}{suffix}"
        cat    = obs_dir / f"{name}{suffix.replace('.fits', '_catalog.fits')}"
        if flc.exists() and cat.exists():
            folders.append({'root': str(obs_dir), 'catalog': str(cat), 'flc': str(flc)})
    return folders


def _write_xmatch_status(root: Path, status: str, params_meta: dict,
                          reason: str = '', n_matched: int = 0) -> None:
    """Write xmatch_status.json recording the outcome of a cross-match attempt."""
    import datetime
    (root / 'xmatch_status.json').write_text(json.dumps({
        'status':    status,
        'reason':    reason,
        'n_matched': n_matched,
        'params':    params_meta,
        'timestamp': datetime.datetime.now().isoformat(timespec='seconds'),
    }, indent=2))


def _annotate_image_quality(folders, flagged: dict) -> None:
    """Record the image-quality flag (possible trailing) in each flagged image's xmatch_status.json,
    after matching and the group pass, so downstream steps can see it."""
    if not flagged:
        return
    for f in folders:
        name = Path(f['root']).name
        if name not in flagged:
            continue
        p = Path(f['root']) / 'xmatch_status.json'
        try:
            st = json.loads(p.read_text())
            st['image_quality'] = flagged[name]
            tmp = p.with_name('.xmatch_status.json.tmp'); tmp.write_text(json.dumps(st, indent=2, default=str))
            import os as _os; _os.replace(tmp, p)
            print(f"  {name}: possibly trailed (axis ratio {flagged[name]['axis_ratio']:.2f}, coherence "
                  f"{flagged[name]['pa_coherence']:.2f}) -> {st.get('status')} with {st.get('n_matched', 0)} matches")
        except Exception as e:
            print(f"  WARNING: could not record image quality for {name}: {e}")


def _detach_hardlinked_outputs(roots) -> int:
    """Private copies of hard-linked cross-match outputs before they are rewritten in place
    (Leo_I shares matched_gaia.csv with its *_fs_* copies, nlink 10).  Non-FITS files in each
    image dir and in the HST dir above it; pypass products (*.fits, psf_*) stay shared."""
    from bp3m.hardlinks import detach_tree
    keep = lambda name: name.endswith('.fits') or name.startswith('psf_')
    dirs = {Path(r) for r in roots} | {Path(r).parent.parent.parent for r in roots}
    return sum(detach_tree(d, recursive=False, keep_shared=keep) for d in dirs)


WIDE_DISCOVERY_OFFSET = 150   # px; second attempt for images that fail at discovery_max_offset
# JWST (2026-10-07): the FGS guide-star headers are good to ~0.1" (Draco: 5-50 mas), so the 4P offset search is
# capped at 10 px (SW 0.31", LW 0.63") and the wide / very-wide retries are skipped.  With the 50 px window the
# diffraction-spike / wing detections of the SATURATED Gaia stars (G < 19 saturates in 300 s NIRCam frames)
# reproduced the Gaia pattern at a 0.3-1.5" offset and passed with 6-11 'matches' (Draco program 4513, module B).
JWST_DISCOVERY_MAX_OFFSET = 10
MARGINAL_FA_PROB = 1e-6       # a first success less significant than this also gets the wide attempt
# Third attempt (2026-10-06) for images whose header WCS is NOT Gaia-aligned: short (2.5 s) SMC/LMC
# Cepheid snapshots (programs 14648/15146/17097, WCSNAME IDC_2731450pi) carry header pointing errors
# of 7-75" (median 27", i.e. 200-1900 px), beyond the 150 px wide window.  Accepted only when the
# chance-coincidence test is decisive (false-alarm P < VERY_WIDE_FA_PROB).
VERY_WIDE_DISCOVERY_OFFSET = 1000   # px (40" UVIS, 50" WFC)
VERY_WIDE_FA_PROB = 1e-6


def _header_wcs_gaia_aligned(flc_path) -> bool:
    """True if the exposure's active WCS is an a-posteriori Gaia solution (WCSNAME contains 'GAIA')."""
    try:
        from astropy.io import fits as _fits
        return 'GAIA' in str(_fits.getval(str(flc_path), 'WCSNAME', ext=1) or '').upper()
    except Exception:
        return False

# Current matching-algorithm version (see params_meta note in run_cross_match).
#   (2026-10-06) very-wide (1000 px) third attempt for non-Gaia header WCS, chance-test gated: deliberately NOT a
#   version bump (user 2026-10-06) -- it only changes the outcome of images that FAIL at v4, and those are re-run with
#   --retry_failed_xmatch (BP3M_XMATCH_RETRY_FAILED=1) instead of a full archive rematch.
XMATCH_ALGO_VERSION = 4
JWST_XMATCH_VERSION = 1   # JWST-only logic (gaia_cross_match.jwst_saturation); a params_meta key only for JWST


def catalog_gdc_changed(catalog_path) -> bool:
    """True if the catalogue was re-corrected onto an OFFICIAL_JFRAME table (ACS/WFC)."""
    try:
        from astropy.io import fits as _fits
        return 'OFFICIAL' in str(_fits.getheader(str(catalog_path), 1).get('GDC_FILE') or '')
    except Exception:
        return False


def catalog_gdc_id(catalog_path) -> str | None:
    """GDC_ID recorded in a pypass catalogue (table header), or None for
    catalogues written before provenance was added (2026-09-24)."""
    try:
        from astropy.io import fits as _fits
        v = _fits.getheader(str(catalog_path), 1).get('GDC_ID')
        return str(v) if v else None
    except Exception:
        return None


def _params_match(saved: dict | None, current: dict) -> bool:
    """Cache-key comparison.  'gdc_id' (the distortion table the catalogue's
    x_gdc/y_gdc came from) is part of the key, so a swapped table forces a
    rematch.  A sidecar written before the tag existed is accepted (compared
    without it) ONLY when the catalogue's table never changed: current key
    'gdc_changed' is True for catalogues moved to an OFFICIAL_JFRAME table.
    (bp3m-fix-gdc removed cross-match products in only ONE directory of each
    hard-linked catalogue, so the other field copies kept VINTAGE_2005 matches,
    e.g. 590 images in 47Tuc -- found 2026-09-27.)"""
    saved = dict(saved or {})
    cur = dict(current)
    changed = cur.pop('gdc_changed', False)
    if 'gdc_id' not in saved:
        if changed:
            return False
        cur.pop('gdc_id', None)
    return saved == cur


def _xmatch_cache_status(hst_root: Path, params_meta: dict
                          ) -> tuple[str, str]:
    """Return (action, reason) where action is 'skip' or 'run'.

    Reads xmatch_status.json to determine if a previous attempt (success,
    failure, or deliberate skip) still applies for the current params.
    Falls back to the old matched_gaia.csv + xmatch_params.json pair for
    directories that pre-date xmatch_status.json.
    """
    status_path = hst_root / 'xmatch_status.json'
    if status_path.exists():
        try:
            saved = json.loads(status_path.read_text())
        except Exception:
            return 'run', 'could not read xmatch_status.json'
        if not _params_match(saved.get('params'), params_meta):
            return 'run', 'params changed'
        st = saved.get('status', 'unknown')
        if st == 'success':
            if (hst_root / 'matched_gaia.csv').exists():
                return 'skip', f"previously matched ({saved.get('n_matched', '?')} stars)"
            return 'run', 'status=success but matched_gaia.csv missing'
        if st == 'skipped' and 'trailed exposure' in str(saved.get('reason', '')):
            # trailed images are matched since 2026-10-02 (flag only); re-judge old skips
            return 'run', 'previously skipped as trailed (now flag-only)'
        if st == 'failed' and os.environ.get('BP3M_XMATCH_RETRY_FAILED') == '1':
            # --retry_failed_xmatch (2026-10-06): re-run only failed images (very-wide third attempt)
            return 'run', 'previously failed; retry requested'
        if st in ('failed', 'skipped'):
            return 'skip', f"previously {st}: {saved.get('reason', '')}"
        return 'run', f'unknown status: {st}'

    # ── Legacy fallback: directories without xmatch_status.json ─────────────
    out         = hst_root / 'matched_gaia.csv'
    params_path = hst_root / 'xmatch_params.json'
    if not out.exists():
        return 'run', 'no previous result'
    if not params_path.exists():
        return 'run', 'results exist but no params sidecar'
    try:
        saved = json.loads(params_path.read_text())
    except Exception:
        return 'run', 'could not read xmatch_params.json'
    _chg = params_meta.get('gdc_changed', False)
    if _chg and 'gdc_id' not in saved:
        return 'run', 'legacy sidecar on a re-corrected catalogue'
    diffs = [k for k, v in params_meta.items() if k != 'gdc_changed' and saved.get(k) != v
             and not (k == 'gdc_id' and 'gdc_id' not in saved)]
    if diffs:
        return 'run', f'params changed: {diffs}'
    return 'skip', 'matched_gaia.csv + matching xmatch_params.json (legacy cache)'


def _has_mag_calibration(catalog_path: Path) -> bool:
    """Return True if the catalog contains at least one finite magnitude value."""
    try:
        import numpy as np
        from astropy.table import Table
        t = Table.read(str(catalog_path), columns=['mag'])
        return bool(np.any(np.isfinite(t['mag'])))
    except Exception:
        return True   # if we can't tell, don't skip


# The Gaia catalogue is shipped to each worker ONCE via the pool
# initializer.  Passing it inside every task pickled/unpickled a ~10^5-row
# DataFrame per image, which fragments the worker heaps — glibc never
# returns those arenas, so RSS grows monotonically through the image list
# (looks exactly like a leak at --n_processes 32 on a big field).
_WORKER_GAIA_DF = None
_WORKER_GAIA_PATH = None



GAIA_SUBSET_MARGIN_ARCSEC = 90.0   # beyond the image half-diagonal: header errors (GSC-era HST ~1", early JWST 2.6"),
                                    # the very-wide 300 px offset search (~15-20") and Gaia PM propagation (<0.3")


def gaia_unit_tree(gaia_df):
    """cKDTree on the unit vectors of the catalogue positions (for _gaia_subset_for_image)."""
    from scipy.spatial import cKDTree
    ra = np.radians(gaia_df['ra'].to_numpy(float)); de = np.radians(gaia_df['dec'].to_numpy(float))
    return cKDTree(np.column_stack([np.cos(de) * np.cos(ra), np.cos(de) * np.sin(ra), np.sin(de)]))


def _gaia_subset_for_image(image_path, gaia_df, margin_arcsec: float = GAIA_SUBSET_MARGIN_ARCSEC, tree=None):
    """Rows of *gaia_df* within (image half-diagonal + margin) of the image centre, from the SCI header WCS
    keywords only (no catalogue read).  Workers used to load the WHOLE field catalogue each (12 workers x a
    7e6-row bulge catalogue = tens of GB, user 2026-10-07); a 63" NIRCam or 3.4' ACS frame needs a few hundred
    rows.  Falls back to the full table if the header cannot be parsed."""
    try:
        from astropy.io import fits as _fits
        ra_c, dec_c, rad = [], [], 0.0
        with _fits.open(image_path, memmap=True) as hd:
            scis = [h for h in hd if h.name.upper() == 'SCI' and h.header.get('NAXIS', 0) == 2] or [hd[1]]
            for h in scis:
                hh = h.header
                nx, ny = float(hh['NAXIS1']), float(hh['NAXIS2'])
                cd = np.array([[hh.get('CD1_1', hh.get('CDELT1', 0.0) * hh.get('PC1_1', 1.0)), hh.get('CD1_2', hh.get('CDELT1', 0.0) * hh.get('PC1_2', 0.0))],
                               [hh.get('CD2_1', hh.get('CDELT2', 0.0) * hh.get('PC2_1', 0.0)), hh.get('CD2_2', hh.get('CDELT2', 0.0) * hh.get('PC2_2', 1.0))]], float)
                crpix = np.array([hh.get('CRPIX1', nx / 2), hh.get('CRPIX2', ny / 2)], float)
                corners = np.array([[0.5, 0.5], [nx + 0.5, 0.5], [0.5, ny + 0.5], [nx + 0.5, ny + 0.5]]) - crpix
                off = corners @ cd.T                                   # deg in the tangent plane about CRVAL
                ra0, dec0 = float(hh['CRVAL1']), float(hh['CRVAL2'])
                ra_c.append(ra0 + float(off[:, 0].mean()) / max(np.cos(np.radians(dec0)), 1e-6)); dec_c.append(dec0 + float(off[:, 1].mean()))
                rad = max(rad, float(np.hypot(off[:, 0] - off[:, 0].mean(), off[:, 1] - off[:, 1].mean()).max()))
        ra_m, dec_m = float(np.mean(ra_c)), float(np.mean(dec_c))
        if len(ra_c) > 1:       # two-chip images: radius about the common centre
            rad += float(max(np.hypot((np.array(ra_c) - ra_m) * np.cos(np.radians(dec_m)), np.array(dec_c) - dec_m)))
        r_deg = rad + margin_arcsec / 3600.0
        if tree is not None:          # unit-vector KD-tree built once per field: ms per image instead of 0.3-0.7 s on 1.8e6 rows
            c = np.array([np.cos(np.radians(dec_m)) * np.cos(np.radians(ra_m)), np.cos(np.radians(dec_m)) * np.sin(np.radians(ra_m)), np.sin(np.radians(dec_m))])
            idx = tree.query_ball_point(c, 2.0 * np.sin(np.radians(r_deg) / 2.0))
            return gaia_df.iloc[np.sort(np.asarray(idx, int))]
        ra = gaia_df['ra'].to_numpy(float); de = gaia_df['dec'].to_numpy(float)
        dra = (ra - ra_m + 180.0) % 360.0 - 180.0
        sep = np.hypot(dra * np.cos(np.radians(dec_m)), de - dec_m)
        sub = gaia_df[sep <= r_deg]
        return sub if len(sub) else gaia_df.iloc[0:0]
    except Exception:
        return gaia_df

def _pool_init(gaia_path):
    # Workers receive a PATH, not the DataFrame: shipping the ~10^5-row
    # catalogue through the pool pipes deadlocked at worker-respawn waves
    # (n_workers x max_tasks_per_child tasks — e.g. exactly 400 images at
    # 16 workers).  Each worker loads the file once, lazily.
    global _WORKER_GAIA_PATH
    _WORKER_GAIA_PATH = gaia_path


def _get_worker_gaia():
    global _WORKER_GAIA_DF
    if _WORKER_GAIA_DF is None:
        _WORKER_GAIA_DF = pd.read_pickle(_WORKER_GAIA_PATH)
    return _WORKER_GAIA_DF


def _match_one(args):
    """Worker: cross-match one image. Returns (image_name, n_matched, error)."""
    if len(args) == 3:          # the df (now the per-image Gaia subset) is passed directly
        hst_dict, gaia_df, kwargs = args
        if gaia_df is None or len(gaia_df) == 0:
            gaia_df = _get_worker_gaia() if _WORKER_GAIA_PATH else gaia_df
    else:
        hst_dict, kwargs = args
        gaia_df = _get_worker_gaia()
    from gaia_cross_match.cross_match import process_single_image

    root        = Path(hst_dict['root'])
    name        = root.name
    params_meta = kwargs.get('params_meta', {})
    params_path = root / 'xmatch_params.json'

    try:
        # Remove legacy sidecar before running.
        if params_path.exists():
            params_path.unlink()

        out = root / 'matched_gaia.csv'
        pre_mtime = out.stat().st_mtime if out.exists() else None

        _psi_kw = dict(
            hst_pix_floor=kwargs.get('hst_pix_floor', 0.5),
            min_matches=kwargs.get('min_matches', 3),
            zero_pm=kwargs.get('zero_pm', False),
            max_mag_diff=kwargs.get('max_mag_diff', 3.0),
            scale_sweep=kwargs.get('scale_sweep', False),
            use_resid_floor=kwargs.get('use_resid_floor', True),
            sigma_rot_deg=kwargs.get('prior_sigma_rot_deg', None),
            sigma_scale=kwargs.get('prior_sigma_scale', None),
            sigma_skew=kwargs.get('prior_sigma_skew', None),
            init_resid_max=kwargs.get('init_resid_max', 5.0),
            pos_corr_model=kwargs.get('pos_corr_model', None),
        )
        _off = kwargs.get('discovery_max_offset', 50)
        _is_jwst = str(kwargs.get('telescope', 'HST')).upper() == 'JWST'   # no wide retries: header is Gaia-tied
        process_single_image(hst_dict, gaia_df, discovery_max_offset=_off, **_psi_kw)
        post_mtime = out.stat().st_mtime if out.exists() else None
        file_updated = post_mtime is not None and post_mtime != pre_mtime
        # Wide-window retry (2026-10-01): a header more than ~50 px off (47 Tuc j8c051t9q, a
        # FIT_IMG_GSC242 solution) cannot be found inside the default offset search.  The
        # chance-coincidence test guards the wider search against spurious solutions.
        def _fap_of():
            try:
                _t = pd.read_csv(root / 'transformation.csv').set_index('parameter')['value']
                return float(_t.get('chance_fa_prob', 0.0))
            except Exception:
                return 1.0
        _marginal = file_updated and _fap_of() > MARGINAL_FA_PROB
        # JWST: the wide retry stays available (early-mission headers can be 2" off: M92 ERS 1334, 2022-06);
        # the chance-coincidence test and the Step-4c sibling-consistency gate guard against spurious solutions
        if (not file_updated or _marginal) and _off < WIDE_DISCOVERY_OFFSET:
            # a marginal first success (e.g. 7 pairs vs 1.3 by chance) can hide the real solution
            # outside the default window: run the wide attempt and keep the more significant one
            import shutil as _sh
            _keep = ('matched_gaia.csv', 'transformation.csv', 'diagnostic_plots.png', 'offset_histogram.png')
            _bak = root / '.xmatch_first_attempt'
            if _marginal:
                _bak.mkdir(exist_ok=True)
                for _f in _keep:
                    if (root / _f).exists():
                        _sh.copy2(root / _f, _bak / _f)
                _fap1 = _fap_of()
            _pre2 = out.stat().st_mtime if out.exists() else None
            process_single_image(hst_dict, gaia_df, discovery_max_offset=WIDE_DISCOVERY_OFFSET,
                                 log_mode='a', **_psi_kw)
            _post2 = out.stat().st_mtime if out.exists() else None
            _wide_new = _post2 is not None and _post2 != _pre2
            if _marginal:
                if not (_wide_new and _fap_of() < _fap1):
                    for _f in _keep:          # the first attempt stays
                        if (_bak / _f).exists():
                            _sh.copy2(_bak / _f, root / _f)
                _sh.rmtree(_bak, ignore_errors=True)
                file_updated = True
            else:
                file_updated = _wide_new
            post_mtime = out.stat().st_mtime if out.exists() else None
        if (not file_updated and not _is_jwst and max(_off, WIDE_DISCOVERY_OFFSET) < VERY_WIDE_DISCOVERY_OFFSET
                and kwargs.get('very_wide_retry', True) and not _header_wcs_gaia_aligned(hst_dict['flc'])):
            _pre3 = out.stat().st_mtime if out.exists() else None
            process_single_image(hst_dict, gaia_df, discovery_max_offset=VERY_WIDE_DISCOVERY_OFFSET,
                                 log_mode='a', **_psi_kw)
            _post3 = out.stat().st_mtime if out.exists() else None
            if _post3 is not None and _post3 != _pre3:
                _fap3 = _fap_of()
                if _fap3 < VERY_WIDE_FA_PROB:
                    file_updated = True
                else:   # not decisive at this window size: discard
                    for _f in ('matched_gaia.csv', 'transformation.csv'):
                        if (root / _f).exists():
                            (root / _f).unlink()
                    with open(root / 'processing_log.txt', 'a') as _lf:
                        _lf.write(f"  very-wide attempt rejected: chance false-alarm P = {_fap3:.2e} "
                                  f">= {VERY_WIDE_FA_PROB:g}\n")
        n = len(pd.read_csv(str(out))) if file_updated else 0
        if file_updated and n > 0:
            if params_meta:
                params_path.write_text(json.dumps(params_meta, indent=2))
            _write_xmatch_status(root, 'success', params_meta, n_matched=n)
        else:
            # No new output (process_single_image returned early or found no
            # matches).  Delete any stale matched_gaia.csv so the old result
            # isn't mistaken for a fresh success on the next run.
            if out.exists():
                out.unlink()
            _write_xmatch_status(root, 'failed', params_meta,
                                  reason='no matches found (gaia_cross_match produced no output)')
        return name, n, None
    except Exception as exc:
        _write_xmatch_status(root, 'failed', params_meta, reason=str(exc))
        return name, 0, str(exc)


def _validate_catalog_if_needed(field_name: str, output_dir,
                                force: bool = False) -> None:
    """Run validate_target if cross_match_catalog.csv is missing, stale, or forced.

    force=True is passed whenever any images were newly (re-)matched, so the
    catalog always reflects the current state of the matched_gaia.csv files.
    """
    cat_path = Path(output_dir) / field_name / "cross_match_catalog.csv"
    _new_phot_cols = ('gaia_gmag_error', 'gaia_bpmag', 'gaia_bpmag_error',
                      'gaia_rpmag', 'gaia_rpmag_error')

    needs_validate = force
    if not needs_validate:
        if not cat_path.exists():
            print("  cross_match_catalog.csv not found — running validator...")
            needs_validate = True
        else:
            header = pd.read_csv(cat_path, nrows=0)
            if not all(c in header.columns for c in _new_phot_cols):
                print("  cross_match_catalog.csv is missing photometry columns — "
                      "re-running validator to update it...")
                needs_validate = True

    if needs_validate:
        try:
            from gaia_cross_match.validator import validate_target
            validate_target(field_name, str(Path(output_dir)))
        except Exception as _e:
            print(f"  WARNING: cross-image validation failed — {_e}")


def run_cross_match(
    output_dir: Path,
    field_name: str,
    telescope: str = 'HST',
    im_type: str = '_flc',
    n_processes: int = 4,
    hst_pix_floor: float = 0.5,   # match the bp3m CLI default (--cross_match_pix_floor)
    min_matches: int = 3,
    zero_pm: bool = False,
    max_mag_diff: float = 3.0,
    scale_sweep: bool = False,
    discovery_max_offset: int = 50,
    use_resid_floor: bool = True,
    force_rematch: bool = False,
    image_id: str | None = None,
    restrict_to_obsids: list[str] | None = None,
    lib_dir: "Path | None" = None,
    run_qso_vetting: bool = False,
    force_validate: bool = False,
    prior_sigma_rot_deg: float | None = None,
    prior_sigma_scale: float | None = None,
    prior_sigma_skew: float | None = None,
    pos_corr_model: str | None = None,
    init_resid_max: float = 5.0,
    group_pass: bool = True,
    force_group_pass: bool = False,
    exposure_pass: bool = True,
) -> list[Path]:
    """
    Cross-match all PSF-fit HST catalogs in a field against Gaia.

    Cached results are always reused when the saved cross-match parameters match
    the current call.  Pass ``force_rematch=True`` to re-match regardless.

    Parameters
    ----------
    output_dir           : pipeline root directory
    field_name           : field subdirectory name
    telescope            : 'HST' (JWST planned)
    n_processes          : parallel workers
    hst_pix_floor        : minimum positional uncertainty floor (pixels)
    min_matches          : minimum seed matches required for 4P discovery
    zero_pm              : set all Gaia PMs to 0 (debugging)
    max_mag_diff         : maximum allowed magnitude difference for matching
    scale_sweep          : sweep over pixel scale during 4P discovery (slower)
    discovery_max_offset : half-width of the offset histogram search during 4P
                           discovery (pixels); default 50
    use_resid_floor      : if False, zero out the per-iteration empirical residual
                           covariance added to C_total during affine refinement
    force_rematch        : re-match even if matched_gaia.csv and matching params exist
    image_id             : process only this single observation ID
    group_pass           : Step 4c visit-group completion (bp3m.pipeline.xmatch_groups): failed and
                           sibling-inconsistent images are rematched from the header error their
                           visit siblings measured; complete members are left alone.  Groups whose
                           members and matches are unchanged since their last pass are skipped.
    force_group_pass     : redo Step 4c for every group even if unchanged

    Returns
    -------
    List of matched_gaia.csv paths
    """
    if telescope.upper() not in ('HST', 'JWST'):
        raise NotImplementedError(
            f"Cross-matching for telescope '{telescope}' is not implemented (HST, JWST).")
    if im_type is None:
        im_type = '_cal' if telescope.upper() == 'JWST' else '_flc'

    from gaia_cross_match.cross_match import load_gaia_data

    print("\n" + "─"*50)
    print(f"Step 4: Cross-matching {telescope.upper()} ↔ Gaia")
    print("─"*50)

    # The field Gaia table is loaded lazily (2026-10-12): a fully cached rerun only needs it if Step 4c
    # finds a changed visit group (47Tuc_JWST_dev: ~1 min of CSV parsing for nothing otherwise).
    _gaia_box: dict = {}

    def _gaia():
        if 'df' not in _gaia_box:
            _gaia_box['df'] = load_gaia_data(field_name, str(Path(output_dir)))
        if _gaia_box['df'] is None:
            raise RuntimeError("could not load Gaia catalogue")
        return _gaia_box['df']

    folders = _find_image_folders(output_dir, field_name,
                                   telescope=telescope, im_type=im_type)
    if image_id:
        folders = [f for f in folders if Path(f['root']).name == image_id]

    if restrict_to_obsids is not None:
        keep = set(restrict_to_obsids)
        folders = [f for f in folders if Path(f['root']).name in keep]
        if not folders:
            print(f"  No image folders match the provided selection of {len(keep)} obs_ids.")
            return []

    if not folders:
        print("  No image catalogs found to cross-match.")
        return []

    _n_det = _detach_hardlinked_outputs([Path(f['root']) for f in folders])
    if _n_det:
        print(f"  Detached {_n_det} hard-linked cross-match output file(s) (shared with a field copy) before rewriting")

    if telescope.upper() == 'JWST' and pos_corr_model:
        # the learned GDC correction is an HST model: the BP3M loaders never apply it to JWST positions, so the JWST
        # cross-match neither applies it nor swaps in the tight solver plate priors it implies (rot 0.03 deg, scale
        # 2e-5, skew 1e-5); JWST keeps the XMATCH_* widths of the no-model path (2026-10-12)
        print(f"  JWST: learned GDC correction {pos_corr_model} is HST-only — not applied; plate priors stay at the "
              f"no-model widths")
        pos_corr_model = None
    if telescope.upper() == 'JWST' and discovery_max_offset > JWST_DISCOVERY_MAX_OFFSET:
        print(f"  JWST: 4P offset search capped at +-{JWST_DISCOVERY_MAX_OFFSET} px (Gaia-tied FGS headers; was {discovery_max_offset})")
        discovery_max_offset = JWST_DISCOVERY_MAX_OFFSET
    params_meta = {
        # Matching-algorithm version: bump on any change to the matching
        # LOGIC (not just parameters) so every cached result in the archive
        # self-invalidates on the next touch.  Policy (2026-09-02): ANY
        # algorithm change bumps this, no equivalence arguments.
        #   v1/absent = legacy 0-PM propagation, 100 mas/yr 2p fill
        #   v2 = mode-centred 2p propagation + dispersion window
        #   v3 = + zero-PM coverage term in the 2p window; API pix-floor
        #        default aligned to the CLI (0.5 px)
        #   v4 = (2026-10-01) multi-candidate discovery evaluation, chance-
        #        coincidence test, sigma-aware low-N plausibility gate, CR-like
        #        seeding, GDC-frame orientation, wide/marginal retry,
        #        trailed-exposure skip, Step 4c visit-group completion
        'xmatch_algo_version':  XMATCH_ALGO_VERSION,
        'hst_pix_floor':        hst_pix_floor,
        'min_matches':          min_matches,
        'zero_pm':              zero_pm,
        'max_mag_diff':         max_mag_diff,
        'scale_sweep':          scale_sweep,
        'discovery_max_offset': discovery_max_offset,
        'use_resid_floor':      use_resid_floor,
        'sigma_rot_deg':        prior_sigma_rot_deg if prior_sigma_rot_deg is not None else _DEFAULT_SIGMA_ROT_DEG,
        'sigma_scale':          prior_sigma_scale   if prior_sigma_scale   is not None else _DEFAULT_SIGMA_SCALE,
        'sigma_skew':           prior_sigma_skew    if prior_sigma_skew    is not None else _DEFAULT_SIGMA_SKEW,
        'init_resid_max':       init_resid_max,
        'pos_corr_model':       (str(pos_corr_model) if pos_corr_model else None),
    }
    if telescope.upper() == 'JWST':
        # JWST-only matching version (HST caches unaffected).  1 = (2026-10-12) saturated-core anchors, spike / wing
        # sources near saturated clusters dropped, AB - G gate, MIRI chance window, non-science frames skipped
        params_meta['jwst_xmatch_version'] = JWST_XMATCH_VERSION
    # With a learned GDC correction the catalog frame is the corrected one, so the plate
    # priors are the (tight, data-driven) solver priors; without it the raw header frame
    # keeps the loose XMATCH_* widths (uncorrected ACS TDD skew etc.).  CLI values win.
    if pos_corr_model:
        from bp3m.instrument_config import SIGMA_ROT_DEG, SIGMA_SCALE, SIGMA_SKEW_CORRECTED
        if prior_sigma_rot_deg is None: prior_sigma_rot_deg = SIGMA_ROT_DEG
        if prior_sigma_scale   is None: prior_sigma_scale   = SIGMA_SCALE
        if prior_sigma_skew    is None: prior_sigma_skew    = SIGMA_SKEW_CORRECTED
        params_meta.update(sigma_rot_deg=prior_sigma_rot_deg, sigma_scale=prior_sigma_scale, sigma_skew=prior_sigma_skew)
        print(f"  cross-match with learned GDC correction {pos_corr_model}: priors rot {prior_sigma_rot_deg} deg, scale {prior_sigma_scale}, skew {prior_sigma_skew}")

    def _group_pass():
        # HST: visit / guide-star / WCSNAME header keys.  JWST (2026-10-07): PROGRAM / OBSERVTN / VISIT /
        # GDSTARID — every detector of every dither of a visit is a sibling (bp3m.visit_groups), so the
        # NIRCam SW frames that see 0-3 Gaia stars are seeded from the LW / NIRISS frames of the same visit.
        if not group_pass:
            return 0
        from .xmatch_groups import run_group_pass
        _kw = {'hst_pix_floor': hst_pix_floor, 'min_matches': min_matches, 'zero_pm': zero_pm,
               'max_mag_diff': max_mag_diff, 'scale_sweep': scale_sweep,
               'discovery_max_offset': discovery_max_offset, 'use_resid_floor': use_resid_floor,
               'prior_sigma_rot_deg': prior_sigma_rot_deg, 'prior_sigma_scale': prior_sigma_scale,
               'prior_sigma_skew': prior_sigma_skew, 'init_resid_max': init_resid_max,
               'pos_corr_model': (str(pos_corr_model) if pos_corr_model else None),
               'telescope': telescope.upper()}
        print("\n  Step 4c: visit-group completion (sibling-seeded rematch of failed / inconsistent images)")
        try:
            _n_changed = run_group_pass(
                folders, _gaia, _kw,
                lambda m: dict(params_meta, gdc_id=catalog_gdc_id(m.catalog)), dict(params_meta),
                n_processes=n_processes, force=force_group_pass,
                cache_path=Path(output_dir) / field_name / telescope.upper() / 'visit_groups_cache.json')
            if telescope.upper() == 'JWST':
                # frames with no (or a demoted) Gaia solution: sibling-predicted transformation_prealign.csv so the
                # loader admits them with zero stars and the solver link prior determines their geometry
                from .xmatch_groups import write_jwst_sibling_prealign
                write_jwst_sibling_prealign(folders, log=print)
                if exposure_pass:
                    # Step 4d (2026-10-23): exposure-level NIRCam alignment -- all SCAs of an exposure on the calibrated
                    # focal plane (bp3m/data/nircam_sca_layout.csv), one pooled Gaia fit, written back per SCA in the
                    # per-image schema (frames with a trusted >= 8-star solution keep it).  And XIV: 140/140 frames
                    # solved from 14 exposure fits vs 34/140 per SCA.
                    from .xmatch_exposure import run_exposure_pass
                    print("\n  Step 4d: exposure-level NIRCam alignment (calibrated SCA layout, pooled Gaia fit)")
                    run_exposure_pass(folders, _gaia(), dict(params_meta), log=print, force=force_group_pass)
            return _n_changed
        except Exception as _ge:
            import traceback
            print(f"  WARNING: visit-group completion failed — {_ge}")
            traceback.print_exc()
            return 0

    from tqdm import tqdm
    work = []
    skipped = []
    skipped_nophot = []
    skipped_nonsci = []
    flagged_trailed: dict = {}
    for hst in tqdm(folders, desc="  Checking cross-match cache", unit="img",
                    dynamic_ncols=True):
        root = Path(hst['root'])
        name = root.name
        # per-image key: which distortion table produced this catalogue
        params_meta_img = dict(params_meta, gdc_id=catalog_gdc_id(hst['catalog']))

        if not force_rematch:
            action, reason = _xmatch_cache_status(
                root, dict(params_meta_img, gdc_changed=catalog_gdc_changed(hst['catalog'])))
            if action == 'skip':
                skipped.append(name)
                continue
            # BP3M_REQUIRE_CACHED=1 (2026-10-28): never silently rewrite an existing match during a re-alignment
            if os.environ.get('BP3M_REQUIRE_CACHED') == '1' and (root / 'matched_gaia.csv').exists():
                raise RuntimeError(f"BP3M_REQUIRE_CACHED: {name} would be re-matched ({reason}) -- refusing to rewrite "
                                   f"matched_gaia.csv")

        # JWST non-science exposures (target acquisition, coronagraph / weak-lens / grism pupils): recorded as
        # skipped with the reason, as the download step's failed-observation manifest does
        if telescope.upper() == 'JWST':
            try:
                from astropy.io import fits as _fits
                from .download_hst import _nonscience_reason_jwst
                _ns = _nonscience_reason_jwst(_fits.getheader(hst['flc'], 0))
            except Exception:
                _ns = None
            if _ns:
                for _f in ('matched_gaia.csv', 'transformation.csv'):
                    if (root / _f).exists():
                        (root / _f).unlink()
                _write_xmatch_status(root, 'skipped', params_meta_img, reason=_ns)
                skipped_nonsci.append(f"{name} ({_ns})")
                continue

        # Skip images without photometric calibration — their mag column is all
        # NaN so they cannot contribute to magnitude-based cross-matching.
        if not _has_mag_calibration(Path(hst['catalog'])):
            _write_xmatch_status(root, 'skipped', params_meta_img,
                                  reason='no photometric calibration (PHOTFLAM/EXPTIME missing)')
            skipped_nophot.append(name)
            continue

        # Possibly trailed exposures are FLAGGED, not skipped (user 2026-10-02): the metric also fires on
        # catalogues dominated by streaks / cosmic rays (NGC_288 j9l929e0q, whose v3 match was real),
        # and the chance-coincidence test already rejects the chance-pair solutions trailing produces.
        from .image_quality import image_quality as _iq
        _q = _iq(hst['flc'], hst['catalog'])
        if _q.get('trailed'):
            flagged_trailed[name] = {k: _q.get(k) for k in ('trailed', 'axis_ratio', 'pa_coherence', 'pa_deg', 'n_sources')}

        work.append((hst, None, {     # Gaia table filled in below (lazy load)
            'hst_pix_floor':        hst_pix_floor,
            'min_matches':          min_matches,
            'zero_pm':              zero_pm,
            'max_mag_diff':         max_mag_diff,
            'scale_sweep':          scale_sweep,
            'discovery_max_offset': discovery_max_offset,
            'use_resid_floor':      use_resid_floor,
            'params_meta':          params_meta_img,
            'prior_sigma_rot_deg':  prior_sigma_rot_deg,
            'prior_sigma_scale':    prior_sigma_scale,
            'prior_sigma_skew':     prior_sigma_skew,
            'init_resid_max':       init_resid_max,
            'pos_corr_model':       (str(pos_corr_model) if pos_corr_model else None),
            'telescope':            telescope.upper(),
        }))

    if skipped:
        print(f"  {len(skipped)} image(s) already matched — skipping.")
    if skipped_nophot:
        print(f"  {len(skipped_nophot)} image(s) skipped — no photometric calibration (PHOTFLAM missing): "
              f"{', '.join(skipped_nophot)}")
    if skipped_nonsci:
        print(f"  {len(skipped_nonsci)} JWST non-science image(s) skipped: {', '.join(skipped_nonsci)}")
    if flagged_trailed:
        print(f"  {len(flagged_trailed)} image(s) look trailed (image_quality.json) — matched anyway, flagged in "
              f"xmatch_status.json: {', '.join(flagged_trailed)}")
    if not work:
        print("  All cross-matches up to date.")
        _n_grp = _group_pass()
        _validate_catalog_if_needed(field_name, output_dir,
                                    force=force_rematch or force_validate or _n_grp > 0)
        existing = [Path(f['root']) / "matched_gaia.csv" for f in folders]
        # Still run QSO vetting if the anchors file is missing
        if run_qso_vetting:
            _anchor = Path(output_dir) / field_name / "Gaia" / f"{field_name}_qso_anchors{__import__('bp3m.pipeline.qso_vetting', fromlist=['anchors_tag']).anchors_tag()}.csv"
            if not _anchor.exists():
                try:
                    from .qso_vetting import vet_qso_candidates
                    print("\n" + "─" * 50)
                    print("Step 4b: QSO anchor vetting")
                    print("─" * 50)
                    vet_qso_candidates(
                        field_name=field_name,
                        output_dir=output_dir,
                        lib_dir=lib_dir,
                    )
                except Exception as _qexc:
                    print(f"  WARNING: QSO vetting failed — {_qexc}")
        return [p for p in existing if p.exists()]

    try:
        gaia_df = _gaia()
    except RuntimeError:
        print("  ERROR: could not load Gaia catalogue.")
        return []
    work = [(w[0], gaia_df, w[2]) for w in work]
    print(f"  Gaia stars:  {len(gaia_df)}")
    print(f"  Images to process: {len(work)}")
    _cmd = (
        f"gaia_cross_match --target {field_name} --data-dir {output_dir}"
        f" --hst-pix-floor {hst_pix_floor}"
        f" --min-matches {min_matches}"
        f" --max-mag-diff {max_mag_diff}"
        + (" --zero-gaia-pm" if zero_pm else "")
        + (" --scale-sweep"  if scale_sweep else "")
    )
    print(f"  gaia_cross_match command (per image):\n    {_cmd}")

    results = []
    if n_processes > 1 and len(work) > 1:
        import multiprocessing as _mp
        # Each task carries only the Gaia rows near its image (user 2026-10-07): the per-worker copy of the
        # full field catalogue (7e6 rows for the bulge / M22 fields) was the memory hog of the lanes.
        _tree = gaia_unit_tree(gaia_df)
        _subs = [_gaia_subset_for_image(w[0]['flc'], gaia_df, tree=_tree) for w in work]
        _ns = np.array([len(x) for x in _subs])
        print(f"  Gaia rows per image task: median {int(np.median(_ns))}, max {int(_ns.max())} (of {len(gaia_df)})")
        _gaia_cache = (Path(output_dir) / field_name / "Gaia"
                       / ".xmatch_gaia_worker_cache.pkl")
        gaia_df.to_pickle(_gaia_cache)      # fallback only (empty-subset tasks reload the full table)
        try:
            # NOTE: no max_tasks_per_child — mid-pool worker respawn under
            # forkserver deadlocks at exactly n_workers x 25 tasks (observed
            # at image 400 with 16 processes, repeatedly).  Memory is
            # recycled by rebuilding the whole pool every _BATCH images
            # instead; worker turnover only happens at executor construction.
            _BATCH = 300
            for _b0 in range(0, len(work), _BATCH):
                _batch = work[_b0:_b0 + _BATCH]
                with ProcessPoolExecutor(
                        max_workers=min(n_processes, len(_batch)),
                        mp_context=_mp.get_context("forkserver"),
                        initializer=_pool_init,
                        initargs=(str(_gaia_cache),)) as ex:
                    futures = {ex.submit(_match_one, (w[0], _subs[_b0 + _k], w[2])): w
                               for _k, w in enumerate(_batch)}
                    for fut in as_completed(futures):
                        name, n, err = fut.result()
                        if err:
                            print(f"  ERROR {name}: {err}")
                        else:
                            print(f"  {name}: {n} matches")
                            results.append(Path(next(
                                f['root'] for f in folders
                                if Path(f['root']).name == name
                            )) / "matched_gaia.csv")
        finally:
            try:
                _gaia_cache.unlink()
            except OSError:
                pass
    else:
        for w in tqdm(work, desc="  Cross-matching", unit="img",
                      dynamic_ncols=True):
            name, n, err = _match_one(w)
            if err:
                print(f"  ERROR {name}: {err}")
            else:
                print(f"  {name}: {n} matches")
                results.append(Path(next(
                    f['root'] for f in folders
                    if Path(f['root']).name == name
                )) / "matched_gaia.csv")

    _group_pass()
    _annotate_image_quality(folders, flagged_trailed)

    # Run cross-image validation — always forced after any fresh matching.
    print("\n  Running cross-image validation...")
    _validate_catalog_if_needed(field_name, output_dir, force=True)

    # Include previously-cached successful results in the return list.
    # Exclude images flagged as skipped (no photometric calibration) or failed.
    for hst in folders:
        root = Path(hst['root'])
        p = root / 'matched_gaia.csv'
        if p not in results and p.exists():
            # Don't include results from no-photflam skips even if a stale
            # matched_gaia.csv somehow exists from an older run.
            status_path = root / 'xmatch_status.json'
            if status_path.exists():
                try:
                    st = json.loads(status_path.read_text()).get('status', 'success')
                    if st == 'skipped':
                        continue
                except Exception:
                    pass
            results.append(p)

    print(f"  Cross-match complete: {len(results)}/{len(folders)} available.")

    # ── QSO anchor vetting (Quaia + MILLIQUAS + astrometric cut) ─────────────
    if run_qso_vetting:
        try:
            from .qso_vetting import vet_qso_candidates
            print("\n" + "─" * 50)
            print("Step 4b: QSO anchor vetting")
            print("─" * 50)
            vet_qso_candidates(
                field_name=field_name,
                output_dir=output_dir,
                lib_dir=lib_dir,
            )
        except Exception as _qexc:
            print(f"  WARNING: QSO vetting failed — {_qexc}")
    else:
        print("  QSO vetting skipped (--no_qso_anchors)")

    return results
