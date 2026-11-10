"""
Step 1: Download Gaia DR3 data for a sky region.

Queries the Gaia TAP archive in parallel magnitude bins (to stay within row
limits), applies quality flags, and saves a single CSV to:
    {output_dir}/{field_name}/Gaia/{field_name}_ra{ra}_{dec}_w{w}_h{h}_G{min}[_{max}].csv

A JSON sidecar with the same stem records all query parameters so that cache
validity can be checked precisely on subsequent runs.

Adapted from GaiaHub (del Pino et al.) — query structure, magnitude binning,
and quality-flag logic follow the original implementation exactly.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from multiprocessing import Pool
from math import log10, floor

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u

from .catalog_utils import correct_flux_excess_factor, apply_quality_flags


# ── ADQL column lists ────────────────────────────────────────────────────────

_ASTROMETRIC_COLS = (
    "l, b, ra, ra_error, dec, dec_error, "
    "parallax, parallax_error, pmra, pmra_error, pmdec, pmdec_error, "
    "radial_velocity, radial_velocity_error, "
    "ra_dec_corr, ra_parallax_corr, ra_pmra_corr, ra_pmdec_corr, "
    "dec_parallax_corr, dec_pmra_corr, dec_pmdec_corr, "
    "parallax_pmra_corr, parallax_pmdec_corr, pmra_pmdec_corr"
)

_PHOTOMETRIC_COLS = (
    "phot_g_mean_flux, "
    "phot_g_mean_mag AS gmag, "
    "(1.086*phot_g_mean_flux_error/phot_g_mean_flux) AS gmag_error, "
    "phot_bp_mean_mag AS bpmag, "
    "(1.086*phot_bp_mean_flux_error/phot_bp_mean_flux) AS bpmag_error, "
    "phot_rp_mean_mag AS rpmag, "
    "(1.086*phot_rp_mean_flux_error/phot_rp_mean_flux) AS rpmag_error, "
    "bp_rp, "
    "sqrt(power((1.086*phot_bp_mean_flux_error/phot_bp_mean_flux),2) "
    "    + power((1.086*phot_rp_mean_flux_error/phot_rp_mean_flux),2)) AS bp_rp_error"
)

_QUALITY_COLS = (
    "ecl_lat, pseudocolour, nu_eff_used_in_astrometry, "
    "visibility_periods_used, astrometric_excess_noise_sig, "
    "astrometric_params_solved, astrometric_n_good_obs_al, astrometric_chi2_al, "
    "phot_bp_rp_excess_factor, ruwe, "
    "(phot_bp_n_blended_transits+phot_rp_n_blended_transits)*1.0/"
    "(phot_bp_n_obs+phot_rp_n_obs) AS beta, "
    "ipd_gof_harmonic_amplitude, "
    "phot_bp_n_contaminated_transits, phot_rp_n_contaminated_transits, "
    "ref_epoch, "
    "classprob_dsc_combmod_quasar, classprob_dsc_combmod_galaxy, "
    "classprob_dsc_combmod_star, in_qso_candidates, in_galaxy_candidates"
)

# Columns added in the 2025-07 update; used to detect stale no-sidecar caches.
_DSC_COLS = ('classprob_dsc_combmod_quasar', 'in_qso_candidates')

# Columns to SELECT from gaiadr3.galaxy_candidates.
# Key morphology columns (UNITS: radius_sersic / radius_de_vaucouleurs are in MAS):
#   radius_sersic — effective half-light radius in MAS; primary extent indicator.
#                   Divide by 1000 to get arcsec.  Only populated when the Sérsic
#                   fit converged; NULL for many sources (fit did not converge).
#   n_sersic      — Sérsic index (n≈1=disk, n≈4=de Vaucouleurs elliptical)
#   l2_sersic     — L2 norm of Sérsic fit residuals (quality; lower = better)
#   flags_sersic  — bit flags for fit convergence/quality (non-zero = caveats)
# Both Sérsic and de Vaucouleurs fits are included.
# Excludes morph_params_corr_vec_sersic and morph_params_corr_vec_de_vaucouleurs
# (array types, cannot be serialised to CSV).
_GALAXY_CANDIDATES_COLS = (
    "source_id, "
    "vari_best_class_name, vari_best_class_score, "
    "classprob_dsc_combmod_galaxy, classprob_dsc_combmod_quasar, "
    "classlabel_dsc, classlabel_dsc_joint, classlabel_oa, "
    "redshift_ugc, redshift_ugc_lower, redshift_ugc_upper, "
    "n_transits, source_selection_flags, "
    "radius_sersic, radius_sersic_error, "
    "n_sersic, n_sersic_error, "
    "ellipticity_sersic, ellipticity_sersic_error, "
    "posangle_sersic, posangle_sersic_error, "
    "intensity_sersic, intensity_sersic_error, "
    "l2_sersic, flags_sersic, "
    "radius_de_vaucouleurs, radius_de_vaucouleurs_error, "
    "ellipticity_de_vaucouleurs, ellipticity_de_vaucouleurs_error, "
    "l2_de_vaucouleurs, flags_de_vaucouleurs"
)

# Columns to SELECT from gaiadr3.qso_candidates (excludes array-type
# morph_params_corr_vec which cannot be serialised to CSV).
_QSO_CANDIDATES_COLS = (
    "source_id, gaia_crf_source, astrometric_selection_flag, "
    "vari_best_class_name, vari_best_class_score, "
    "classprob_dsc_combmod_quasar, classprob_dsc_combmod_galaxy, "
    "classlabel_dsc, classlabel_dsc_joint, classlabel_oa, "
    "fractional_variability_g, structure_function_index, "
    "structure_function_index_scatter, qso_variability, non_qso_variability, "
    "vari_agn_membership_score, "
    "redshift_qsoc, redshift_qsoc_lower, redshift_qsoc_upper, "
    "ccfratio_qsoc, zscore_qsoc, flags_qsoc, "
    "n_transits, intensity_quasar, intensity_quasar_error, "
    "intensity_hostgalaxy, intensity_hostgalaxy_error, "
    "radius_hostgalaxy, radius_hostgalaxy_error, "
    "sersic_index, sersic_index_error, "
    "ellipticity_hostgalaxy, ellipticity_hostgalaxy_error, "
    "posangle_hostgalaxy, posangle_hostgalaxy_error, "
    "host_galaxy_detected, host_galaxy_flag, "
    "l2_norm, source_selection_flags"
)


# ── Query helpers ────────────────────────────────────────────────────────────

def resolve_target(name):
    """Resolve a target name to (ra_deg, dec_deg) via Simbad."""
    from astroquery.simbad import Simbad
    custom = Simbad()
    custom.add_votable_fields('dim')
    tbl = custom.query_object(name)
    if tbl is None:
        raise ValueError(f"Simbad could not resolve '{name}'")

    # Newer astroquery returns lowercase columns with ra/dec already in degrees.
    # Older versions return uppercase 'RA'/'DEC' as sexagesimal strings.
    if 'ra' in tbl.colnames:
        ra  = float(tbl['ra'][0])
        dec = float(tbl['dec'][0])
    else:
        coo = SkyCoord(ra=tbl['RA'], dec=tbl['DEC'], unit=(u.hourangle, u.deg))
        ra  = float(coo.ra.deg[0])
        dec = float(coo.dec.deg[0])

    # Try to read angular size for auto search radius
    search_radius = None
    for col in ('galdim_majaxis', 'GALDIM_MAJAXIS'):
        if col not in tbl.colnames:
            continue
        try:
            val = tbl[col][0]
            if val is not None and float(val) > 0:
                search_radius = max(round(float(2. * val / 60.), 2), 0.1)
        except Exception:
            pass
        break
    return ra, dec, search_radius


def _build_query(source_table, ra, dec, width, height):
    """Build ADQL query string for a rectangular sky region."""
    box = (f"CONTAINS(POINT('ICRS',{source_table}.ra,{source_table}.dec),"
           f"BOX('ICRS',{ra:.8f},{dec:.8f},{width:.8f},{height:.8f}))=1")
    qcols = _QUALITY_COLS
    if 'dr3' in source_table and 'ruwe' not in qcols:
        qcols = 'ruwe, ' + qcols
    cols = f", {_ASTROMETRIC_COLS}, {_PHOTOMETRIC_COLS}, {qcols}"
    return f"SELECT source_id {cols} FROM {source_table} WHERE {box}"


def _mag_bins(min_mag, max_mag, area):
    """Log-spaced magnitude bins using a density-adaptive scheme."""
    # n is the number of bin edges; minimum 2 to produce at least 1 bin.
    n = max(2, round((max_mag - min_mag) * max_mag**2 * area * 5e-5))
    return 1.0 + max_mag - np.logspace(
        log10(1.0), log10(1.0 + max_mag - min_mag), num=int(n))


def _sky_patches(ra, dec, width, height, patch_size_deg):
    """Split a sky region into approximately square patches.

    Each patch is patch_size_deg on a side in sky coordinates:
      - dec height  = patch_size_deg
      - RA width    = patch_size_deg / cos(strip_dec)  [degrees of RA]

    Returns list of (patch_ra, patch_dec, patch_width, patch_height).
    """
    n_dec = max(1, int(np.ceil(height / patch_size_deg)))
    dec_edges = np.linspace(dec - height / 2, dec + height / 2, n_dec + 1)

    patches = []
    for i in range(n_dec):
        s_dec    = 0.5 * (dec_edges[i] + dec_edges[i + 1])
        s_height = float(dec_edges[i + 1] - dec_edges[i])
        ra_patch = patch_size_deg / max(np.cos(np.deg2rad(s_dec)), 0.017)
        n_ra     = max(1, int(np.ceil(width / ra_patch)))
        ra_edges = np.linspace(ra - width / 2, ra + width / 2, n_ra + 1)
        for j in range(n_ra):
            s_ra    = 0.5 * (ra_edges[j] + ra_edges[j + 1])
            s_width = float(ra_edges[j + 1] - ra_edges[j])
            patches.append((s_ra, s_dec, s_width, s_height))

    return patches


_QUERY_TIMEOUT = 300   # seconds per attempt
_QUERY_RETRIES = 3


# Full TAP service URLs for known Gaia mirrors.
# GaiaClass wraps TapPlus and appends its own server_context, so for non-ESA
# mirrors we bypass GaiaClass and use TapPlus directly with the complete URL.
_GAIA_TAP_URLS = {
    'https://gea.esac.esa.int/':              None,   # use default GaiaClass
    'https://gaia.ari.uni-heidelberg.de/':    'https://gaia.ari.uni-heidelberg.de/tap',
}


# Default mirror (user 2026-09-26): Heidelberg ARI.  Same gaiadr3 schema and columns as ESA
# (booleans come back as 0/1 int16, which every consumer reads via astype(bool)); ~10x faster
# per query and not subject to the ESA archive's DR4-preparation 500 errors.  Pass
# gaia_tap_server='esa' (or the ESA URL) to use the ESA archive explicitly.
DEFAULT_GAIA_TAP_SERVER = 'https://gaia.ari.uni-heidelberg.de/'


def _make_gaia_client(gaia_tap_server: str | None):
    """Return a Gaia TAP client for the given server URL (None -> DEFAULT_GAIA_TAP_SERVER)."""
    from astroquery.gaia import Gaia
    if gaia_tap_server is None:
        gaia_tap_server = DEFAULT_GAIA_TAP_SERVER
    if str(gaia_tap_server).lower() in ('esa', 'https://gea.esac.esa.int/', 'https://gea.esac.esa.int'):
        return Gaia
    tap_url = _GAIA_TAP_URLS.get(gaia_tap_server)
    if tap_url is None:
        # Unrecognised URL — fall back to GaiaClass with the URL as-is
        from astroquery.gaia import GaiaClass
        return GaiaClass(gaia_tap_server=gaia_tap_server,
                         show_server_messages=False)
    from astroquery.utils.tap.core import TapPlus
    return TapPlus(url=tap_url)


# Row limit requested from TAP servers.  Heidelberg (DaCHS) silently truncates any job to its
# DEFAULT output limit of 100,000 rows unless MAXREC is passed (hard limit 10,000,000); ESA has no
# such default.  Found 2026-09-28: NGC_6121's 3.9x3.5 deg catalogue had three magnitude bins cut at
# exactly 100,000 rows each, halving the Gaia stars available to the alignment.
GAIA_MAXREC = 10_000_000


def _launch_async(client, query, upload_resource=None, upload_table_name=None):
    """launch_job_async with an explicit row limit, and refuse a result that hit it.  Optional VOTable upload (TAP_UPLOAD)."""
    from astroquery.utils.tap.core import TapPlus
    from astroquery.gaia import GaiaClass
    up = dict(upload_resource=upload_resource, upload_table_name=upload_table_name) if upload_resource is not None else {}
    if isinstance(client, TapPlus) and not isinstance(client, GaiaClass):
        job = client.launch_job_async(query, maxrec=GAIA_MAXREC, **up)
    else:
        # ESA (GaiaClass): since the archive release of 2026-10-14 (GACS 3.15) an async job WITHOUT an explicit MAXREC is cut at
        # 50,000 rows (capabilities outputLimit default = hard = 50,000; tested 11-04 on a 59,047-row cone: 50,000 without MAXREC,
        # 59,047 with it).  GaiaClass.launch_job_async has no maxrec argument, so call the TapPlus method on the ESA client.
        job = TapPlus.launch_job_async(client, query, maxrec=GAIA_MAXREC, **up)
    return job


_TAP_LIMITS = (100_000, 50_000, 2_000, 3_000_000, GAIA_MAXREC)    # 50,000: ESA default since 2026-10-14


def _count_query(full_q: str) -> str:
    """The COUNT(*) form of a 'SELECT <cols> FROM <table> WHERE ...' query (same FROM/WHERE, so the same selection)."""
    i = full_q.upper().find(' FROM ')
    if i < 0:
        raise ValueError(f'cannot build a COUNT(*) query from {full_q[:80]!r}')
    return 'SELECT COUNT(*) AS n_rows' + full_q[i:]


def _true_row_count(full_q: str, gaia_tap_server: str | None) -> int:
    """COUNT(*) of the selection on the server's synchronous endpoint (one row back, so no output limit applies)."""
    import pyvo
    server = gaia_tap_server or DEFAULT_GAIA_TAP_SERVER
    if str(server).lower() in ('esa', 'https://gea.esac.esa.int/', 'https://gea.esac.esa.int'):
        url = 'https://gea.esac.esa.int/tap-server/tap'
    else:
        url = _GAIA_TAP_URLS.get(server)
    if not url:
        raise RuntimeError(f'no synchronous TAP URL for server {server!r}')
    res = pyvo.dal.TAPService(url).run_sync(_count_query(full_q), maxrec=10, timeout=600)
    if str(res.query_status).upper() != 'OK':
        raise RuntimeError(f'COUNT(*) query status {res.query_status!r}')
    return int(res.to_table()['n_rows'][0])


def _check_not_truncated(n_rows, what='Gaia query', full_q=None, gaia_tap_server=None):
    """Refuse a result that sits exactly at a known server output limit -- unless a COUNT(*) of the same selection confirms that
    the limit IS the true count (2026-11-07: OC_Berkeley_39's core patch holds exactly 2,000 sources on both Heidelberg and ESA;
    without the confirmation the guard rejected a complete result three times over).  Returns True when the count confirmed it."""
    if n_rows not in _TAP_LIMITS:
        return False
    if full_q is not None:
        try:
            n_true = _true_row_count(full_q, gaia_tap_server)
        except Exception as exc:      # noqa: BLE001
            raise RuntimeError(f'{what} returned exactly {n_rows} rows -- a TAP output limit; the confirming COUNT(*) failed '
                               f'({exc!r}); refusing the result') from exc
        if n_true == n_rows:
            print(f'  [Gaia] {what} returned exactly {n_rows} rows (a TAP output limit) and COUNT(*) confirms {n_true} rows: '
                  f'complete, accepted', flush=True)
            return True
        raise RuntimeError(f'{what} returned exactly {n_rows} rows -- a TAP output limit, not the true count '
                           f'(COUNT(*) = {n_true}); refusing a truncated catalogue (split the query further)')
    raise RuntimeError(f'{what} returned exactly {n_rows} rows -- a TAP output limit, not the '
                       f'true count; refusing a truncated catalogue (split the query further)')


def _n_csv_rows(path) -> int:
    with open(path, 'rb') as f:
        return max(sum(1 for _ in f) - 1, 0)


def _cached_catalogue_suspect(df, meta_path, area=None, min_gmag=None, max_gmag=None):
    """Reason string if a CACHED catalogue may be truncated at a TAP row limit, else None.

    Trusted only when (a) its sidecar carries row_limit_verified (every query of that download
    passed _check_not_truncated; written since 2026-10-05), or (b) it holds fewer than 100,000
    rows in total: a Heidelberg-capped magnitude bin contributes exactly 100,000 rows on its own,
    so a smaller total proves no bin was capped.  Everything else is re-queried once.
    Recomputing the per-bin histogram was tried and rejected: Sagittarius_dSph (938,877 cached
    rows, 7,060,384 real) showed a single bin at 100,000 under recomputed edges although most of
    its bins had been capped -- the download-time edges are not reliably reproducible."""
    try:
        if json.loads(Path(meta_path).read_text()).get('row_limit_verified'):
            return None
    except Exception:
        pass
    if len(df) in _TAP_LIMITS:
        return f'{len(df)} rows = a TAP output limit'
    if len(df) >= 100_000:
        return f'{len(df)} rows >= 100,000 without a verified sidecar (a capped bin cannot be excluded)'
    return None


def _submit_gaia_sync(full_q: str, gaia_tap_server: str | None) -> pd.DataFrame:
    """BP3M_GAIA_SYNC=1 (2026-11-04): the query on the mirror's SYNCHRONOUS endpoint with an explicit MAXREC.  Heidelberg's async
    queue stalled on 11-04 (jobs QUEUED for > 4 h, none EXECUTING) while sync answered a dense 0.34 deg M4 cone in 14 s with
    every row (31,964 = COUNT, status OK).  The result must carry TAP status OK (an OVERFLOW = truncated result is a hard error)
    and pass _check_not_truncated.  Not for ESA (its sync jobs are capped), not with uploads."""
    import pyvo
    url = _GAIA_TAP_URLS.get(gaia_tap_server or DEFAULT_GAIA_TAP_SERVER)
    if not url:
        raise RuntimeError(f'BP3M_GAIA_SYNC: no synchronous TAP URL for server {gaia_tap_server!r}')
    res = pyvo.dal.TAPService(url).run_sync(full_q, maxrec=GAIA_MAXREC, timeout=float(os.environ.get('BP3M_GAIA_SYNC_TIMEOUT', 1800)))
    if str(res.query_status).upper() != 'OK':
        raise RuntimeError(f'Gaia sync query status {res.query_status!r} (truncated or failed); refusing the result')
    df = res.to_table().to_pandas()
    _check_not_truncated(len(df), full_q=full_q, gaia_tap_server=gaia_tap_server)
    return df


def _submit_gaia_async(full_q: str, gaia_tap_server: str | None = None, upload_resource=None,
                       upload_table_name=None) -> pd.DataFrame:
    """Submit one Gaia TAP async job and return the result as a DataFrame (optionally with an uploaded VOTable)."""
    if os.environ.get('BP3M_GAIA_SYNC') == '1' and upload_resource is None:
        return _submit_gaia_sync(full_q, gaia_tap_server)
    client = _make_gaia_client(gaia_tap_server)
    job = _launch_async(client, full_q, upload_resource, upload_table_name)
    result = job.get_results().to_pandas()
    _check_not_truncated(len(result), full_q=full_q, gaia_tap_server=gaia_tap_server)
    try:
        import io as _io
        _dev_null = _io.StringIO()
        _orig_stdout, _orig_stderr = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = _dev_null
        try:
            client.remove_jobs([job.jobid])
        finally:
            sys.stdout, sys.stderr = _orig_stdout, _orig_stderr
    except Exception:
        pass
    return result


def _query_mag_bin(args):
    """Worker: launch one Gaia TAP query for a spatial+magnitude slice."""
    import concurrent.futures
    import time

    query, min_g, max_g, ind_dir, cache_key, label, n, n_total, timeout, gaia_tap_server = args
    full_q = (query +
              f" AND (phot_g_mean_mag > {min_g:.4f})"
              f" AND (phot_g_mean_mag <= {max_g:.4f})")

    cache_path = None
    if ind_dir is not None:
        cache_path = Path(ind_dir) / f"{cache_key}_G_{min_g:.4f}_{max_g:.4f}.csv"
        if cache_path.exists():
            _cached = pd.read_csv(cache_path)
            if len(_cached) not in _TAP_LIMITS or cache_path.with_suffix('.count_ok').exists():
                return _cached
            # a bin cached before the MAXREC fix (2026-09-28) can sit exactly at a TAP
            # output limit: truncated, not complete -- re-query it
            print(f"  [Gaia] cached bin {cache_path.name} has exactly {len(_cached)} rows "
                  f"(a TAP output limit) -- re-querying", flush=True)

    print(f"  Bin {n}/{n_total}: querying {label} G {min_g:.2f}–{max_g:.2f} ...",
          flush=True)
    print(f"  ADQL: {full_q}", flush=True)
    last_exc = None
    for attempt in range(_QUERY_RETRIES):
        try:
            # NOT ThreadPoolExecutor: its context-manager exit joins the
            # worker (shutdown(wait=True)), so a hung TAP socket blocked
            # here for hours AFTER the timeout fired (observed 2026-09-13).
            # A daemon thread + queue enforces a true wall-clock cap.
            import threading
            import queue as _tq

            _out: "_tq.Queue" = _tq.Queue(maxsize=1)

            def _worker():
                try:
                    _out.put(('ok',
                              _submit_gaia_async(full_q, gaia_tap_server)))
                except Exception as exc:      # noqa: BLE001
                    _out.put(('err', exc))

            threading.Thread(target=_worker, daemon=True).start()
            try:
                _status, _payload = _out.get(timeout=timeout)
            except _tq.Empty:
                raise concurrent.futures.TimeoutError()
            if _status == 'err':
                raise _payload
            result = _payload
            if cache_path is not None:
                result.to_csv(cache_path, index=False)
                if len(result) in _TAP_LIMITS:
                    # the submit path accepted it only after COUNT(*) confirmed the row count: mark the cached bin as complete
                    cache_path.with_suffix('.count_ok').write_text(f'{len(result)}\n')
            print(f"  Bin {n}/{n_total}: {len(result)} stars  "
                  f"({label} G {min_g:.2f}–{max_g:.2f})")
            return result
        except concurrent.futures.TimeoutError:
            last_exc = TimeoutError(
                f"Gaia TAP query timed out after {timeout}s"
            )
            wait = 30 * (attempt + 1)
            if attempt < _QUERY_RETRIES - 1:
                print(f"    Timeout (attempt {attempt+1}/{_QUERY_RETRIES}), "
                      f"retrying in {wait}s ...", flush=True)
                time.sleep(wait)
        except Exception as e:
            last_exc = e
            wait = 15 * (attempt + 1)
            if attempt < _QUERY_RETRIES - 1:
                print(f"    Error: {e} (attempt {attempt+1}/{_QUERY_RETRIES}), "
                      f"retrying in {wait}s ...", flush=True)
                time.sleep(wait)
    raise RuntimeError(
        f"Gaia query for bin {n}/{n_total} ({label} G {min_g:.2f}–{max_g:.2f}) "
        f"failed after {_QUERY_RETRIES} attempts: {last_exc}"
    ) from last_exc


# ── Cache helpers ────────────────────────────────────────────────────────────

def _cache_stem(field_name: str, ra: float, dec: float,
                search_width: float, search_height: float,
                min_gmag: float, max_gmag: float | None) -> str:
    """Build informative filename stem for the Gaia cache files.

    The stem always ends in '_gaia' so the CSV matches the '*_gaia.csv' glob
    used by bp3m's data_loader_flc.
    """
    base = (f"{field_name}_ra{ra:.4f}_dec{dec:+.4f}"
            f"_w{search_width:.4f}_h{search_height:.4f}"
            f"_G{min_gmag:.1f}")
    if max_gmag is not None:
        base += f"_{max_gmag:.1f}"
    return base + "_gaia"


def _query_metadata(ra: float, dec: float, search_width: float,
                    search_height: float, min_gmag: float,
                    max_gmag: float | None, source_table: str,
                    sigma_flux_excess: float, only_5p: bool,
                    adql: str) -> dict:
    """Build the sidecar metadata dict to be saved alongside the CSV."""
    return {
        "ra": ra,
        "dec": dec,
        "search_width": search_width,
        "search_height": search_height,
        "min_gmag": min_gmag,
        "max_gmag": max_gmag,
        "source_table": source_table,
        "sigma_flux_excess": sigma_flux_excess,
        "only_5p": only_5p,
        "adql": adql,
    }


def _check_cache(csv_path: Path, meta_path: Path,
                 current_meta: dict) -> tuple[bool, list[str]]:
    """
    Return (cache_valid, list_of_differences).

    cache_valid is True only when both files exist and all metadata values match.
    """
    if not csv_path.exists():
        return False, []
    if not meta_path.exists():
        return False, ["no sidecar — cannot verify query match"]

    try:
        saved = json.loads(meta_path.read_text())
    except Exception as e:
        return False, [f"could not read sidecar: {e}"]

    _FLOAT_KEYS = {"ra", "dec", "search_width", "search_height",
                   "min_gmag", "max_gmag", "sigma_flux_excess"}
    _FLOAT_TOL  = 1e-4  # 4th decimal place in degrees (~0.36 arcsec)

    diffs = []
    for key, cur_val in current_meta.items():
        if key == "adql":
            continue  # checked separately below (verbose)
        saved_val = saved.get(key, "<missing>")
        if key in _FLOAT_KEYS and isinstance(saved_val, (int, float)):
            if abs(float(saved_val) - float(cur_val)) > _FLOAT_TOL:
                diffs.append(f"  {key}: saved={saved_val!r}  current={cur_val!r}")
        elif saved_val != cur_val:
            diffs.append(f"  {key}: saved={saved_val!r}  current={cur_val!r}")

    if saved.get("adql") != current_meta["adql"]:
        diffs.append("  adql: query string differs")

    return len(diffs) == 0, diffs


# ── Public API ───────────────────────────────────────────────────────────────

def download_gaia(
    ra: float,
    dec: float,
    search_width: float,
    search_height: float,
    output_dir: Path,
    field_name: str,
    min_gmag: float = 0.0,
    max_gmag: float | None = None,
    source_table: str = 'gaiadr3.gaia_source',
    sigma_flux_excess: float = 3.0,
    only_5p: bool = False,
    n_processes: int = 4,
    query_timeout: int = 300,
    force_redownload: bool = False,
    quiet: bool = False,
    max_spatial_strip_deg: float | None = None,
    gaia_tap_server: str | None = None,
) -> pd.DataFrame:
    """
    Download and quality-filter Gaia stars in a rectangular sky region.

    Cached results are always used when available. The output CSV filename
    encodes the query geometry and magnitude limits; a JSON sidecar records all
    parameters so cache validity can be checked on subsequent runs.  Pass
    ``force_redownload=True`` to re-query the archive regardless.

    When ``max_spatial_strip_deg`` is set the dec range is subdivided into
    strips of at most that height before querying, which avoids TAP timeouts
    for dense or wide fields.  Each strip+magnitude-bin combination is cached
    independently under ``individual_queries/``.

    Individual magnitude-bin query results are always cached under
    ``{gaia_dir}/individual_queries/`` to speed up re-runs.

    Parameters
    ----------
    ra, dec            : centre coordinates (degrees)
    search_width/height: box size (degrees)
    output_dir         : pipeline root directory
    field_name         : subdirectory name (e.g. 'Sculptor_dSph')
    min_gmag           : brightest G magnitude to query (default 0 = no bright limit)
    max_gmag           : faintest G magnitude to query (None = no limit)
    source_table       : Gaia TAP table name
    sigma_flux_excess  : threshold for flux excess factor clipping
    only_5p            : restrict to 5-param astrometric solutions only
    n_processes        : parallel query workers (1 = serial)
    force_redownload   : ignore cache and re-query the Gaia archive
    quiet              : suppress interactive prompts

    Returns
    -------
    pd.DataFrame  — quality-filtered Gaia catalogue with all required columns
    """
    gaia_dir = Path(output_dir) / field_name / "Gaia"
    gaia_dir.mkdir(parents=True, exist_ok=True)

    stem     = _cache_stem(field_name, ra, dec, search_width, search_height,
                           min_gmag, max_gmag)
    out_path = gaia_dir / f"{stem}.csv"
    meta_path = gaia_dir / f"{stem}.query.json"

    # Gaia DR3 survey limit is ~G=21.5; using 99 as a sentinel would
    # generate a huge number of unnecessary magnitude bins.  G=22 gives
    # a small margin beyond the survey limit without blowing up the bin count.
    _max_gmag = max_gmag if max_gmag is not None else 22.0
    query = _build_query(source_table, ra, dec, search_width, search_height)
    current_meta = _query_metadata(ra, dec, search_width, search_height,
                                   min_gmag, max_gmag, source_table,
                                   sigma_flux_excess, only_5p, query)

    if not force_redownload:
        cache_ok, diffs = _check_cache(out_path, meta_path, current_meta)
        if cache_ok:
            _cached = pd.read_csv(out_path)
            _why = _cached_catalogue_suspect(
                _cached, meta_path,
                search_width * search_height * abs(np.cos(np.deg2rad(dec))), min_gmag, _max_gmag)
            if _why is None:
                print(f"[Gaia] Loading cached catalogue: {out_path}")
                return _cached
            # catalogues cached before the MAXREC fix (2026-09-28): 94 fields held a magnitude bin
            # of exactly 100,000 rows, a spatially patchy subset of the box (found 2026-10-05)
            print(f"[Gaia] Cached catalogue {out_path.name} may be truncated ({_why}) -- re-downloading")
        elif out_path.exists():
            if diffs == ["no sidecar — cannot verify query match"]:
                _header = pd.read_csv(out_path, nrows=0)
                _cached = (pd.read_csv(out_path)
                           if all(c in _header.columns for c in _DSC_COLS) else None)
                if _cached is not None and len(_cached) not in _TAP_LIMITS:
                    print(f"[Gaia] WARNING: cached CSV found but no query sidecar — "
                          f"loading anyway: {out_path}")
                    return _cached
                elif _cached is not None:
                    print(f"[Gaia] Cached CSV {out_path.name} has exactly {len(_cached)} rows "
                          f"(a TAP output limit, i.e. truncated) -- re-downloading")
                else:
                    print(f"[Gaia] Cached CSV is missing DSC classification columns "
                          f"— re-downloading to add them.")
            else:
                print(f"[Gaia] Cached query differs from current request "
                      f"— re-downloading:")
                for d in diffs:
                    print(d)

    print("\n" + "─"*50)
    print("Step 1: Downloading Gaia data")
    print("─"*50)
    print(f"  Centre:  ({ra:.4f}, {dec:.4f}) deg")
    print(f"  Box:     {search_width:.4f} × {search_height:.4f} deg")
    max_str = str(max_gmag) if max_gmag is not None else 'no limit'
    print(f"  G range: {min_gmag} – {max_str}")
    print(f"  Table:   {source_table}")

    ind_dir = gaia_dir / "individual_queries"
    ind_dir.mkdir(exist_ok=True)

    # Build patch list: one patch covers the full field; more when splitting.
    if max_spatial_strip_deg is not None:
        patches = _sky_patches(ra, dec, search_width, search_height,
                               max_spatial_strip_deg)
    else:
        patches = [(ra, dec, search_width, search_height)]

    n_patches = len(patches)
    if n_patches > 1:
        print(f"  Sky patches: {n_patches}  "
              f"(~{max_spatial_strip_deg:.2f} deg squares)")

    # Build the full work list: one entry per (patch, mag-bin) combination.
    args = []
    for p_idx, (p_ra, p_dec, p_w, p_h) in enumerate(patches):
        p_area = p_w * p_h * abs(np.cos(np.deg2rad(p_dec)))
        p_bins = _mag_bins(min_gmag, _max_gmag, p_area)
        p_query = _build_query(source_table, p_ra, p_dec, p_w, p_h)
        if n_patches > 1:
            # cache key encodes patch bounds so resizing patches invalidates cache
            ra_lo  = p_ra  - p_w / 2;  ra_hi  = p_ra  + p_w / 2
            dec_lo = p_dec - p_h / 2;  dec_hi = p_dec + p_h / 2
            cache_key = (f"{field_name}"
                         f"_ralo{ra_lo:+.5f}_rahi{ra_hi:+.5f}"
                         f"_declo{dec_lo:+.5f}_dechi{dec_hi:+.5f}")
            label = f"patch {p_idx+1}/{n_patches}"
        else:
            cache_key = field_name
            label = ""
        for b_idx in range(len(p_bins) - 1):
            args.append((p_query, p_bins[b_idx+1], p_bins[b_idx],
                         ind_dir, cache_key, label, None, None, query_timeout,
                         gaia_tap_server))

    # Renumber for display now that total count is known.
    n_total = len(args)
    area = search_width * search_height * abs(np.cos(np.deg2rad(dec)))
    print(f"  Total query bins: {n_total}  (full area {area:.4f} deg²)")
    args = [(*a[:6], i+1, n_total, a[8], a[9]) for i, a in enumerate(args)]

    if n_total > 1 and n_processes > 1:
        workers = min(n_total, 20, n_processes * 2)
        with Pool(workers) as pool:
            chunks = pool.map(_query_mag_bin, args)
    else:
        chunks = [_query_mag_bin(a) for a in args]

    df = pd.concat(chunks, ignore_index=True)
    df = df.drop_duplicates(subset=['source_id'])
    print(f"  Raw stars before quality filter: {len(df)}")

    # Apply quality flags (needs phot_bp_rp_excess_factor column)
    if 'phot_bp_rp_excess_factor' in df.columns and 'bp_rp' in df.columns:
        df = apply_quality_flags(df, sigma_flux_excess=sigma_flux_excess,
                                  use_5p=only_5p)
    else:
        df['clean_label'] = True

    # Remove sidecar BEFORE writing the CSV so an interrupted write leaves no
    # stale sidecar that could mark a partial file as valid on the next run.
    if meta_path.exists():
        meta_path.unlink()

    df.to_csv(out_path, index=False)
    # every query of this download passed _check_not_truncated (row-limit guard, 2026-10-05)
    meta_path.write_text(json.dumps(dict(current_meta, row_limit_verified=True, n_rows=int(len(df))),
                                    indent=2))

    import shutil as _shutil
    _shutil.rmtree(ind_dir, ignore_errors=True)

    n_clean = df['clean_label'].sum()
    print(f"  Stars after quality filter: {n_clean} / {len(df)}")
    print(f"  Saved: {out_path}")
    print(f"  Query metadata: {meta_path}")

    download_gaia_qso_candidates(ra, dec, search_width, search_height,
                                  output_dir, field_name,
                                  force_redownload=force_redownload,
                                  gaia_tap_server=gaia_tap_server)
    download_gaia_galaxy_candidates(ra, dec, search_width, search_height,
                                     output_dir, field_name,
                                     force_redownload=force_redownload,
                                     gaia_tap_server=gaia_tap_server)
    return df


def download_gaia_qso_candidates(
    ra: float,
    dec: float,
    search_width: float,
    search_height: float,
    output_dir: Path,
    field_name: str,
    force_redownload: bool = False,
    gaia_tap_server: str | None = None,
) -> pd.DataFrame | None:
    """Download Gaia DR3 qso_candidates for the same sky region.

    Saves to:
        {output_dir}/{field_name}/Gaia/{field_name}_ra{ra}_dec{dec}_w{w}_h{h}_qso_candidates.csv

    Returns the DataFrame, or None if the query fails.  The result is always
    cached — pass ``force_redownload=True`` to re-query the archive.

    Key columns unique to this table (not in gaiadr3.gaia_source):
      gaia_crf_source          — Gaia CRF3 membership (highest-quality anchors)
      redshift_qsoc            — photometric redshift
      fractional_variability_g — G-band flux variability amplitude
      structure_function_index — AGN variability structure function exponent
      vari_agn_membership_score — combined AGN membership score
      classlabel_dsc_joint     — string classification label
      host_galaxy_detected     — resolved host galaxy flag (unresolved preferred)
      qso_variability          — variability-based QSO probability score
    """
    gaia_dir = Path(output_dir) / field_name / "Gaia"
    gaia_dir.mkdir(parents=True, exist_ok=True)

    out_path = (gaia_dir /
                f"{field_name}_ra{ra:.4f}_dec{dec:+.4f}"
                f"_w{search_width:.4f}_h{search_height:.4f}_qso_candidates.csv")

    _ABERR_COLS = ('pmra_aberr_uas', 'pmdec_aberr_uas')

    if (not force_redownload and out_path.exists()
            and _n_csv_rows(out_path) in _TAP_LIMITS):     # cached before the row-limit guard
        print(f"[Gaia] Cached {out_path.name} sits exactly at a TAP row limit -- re-downloading")
        force_redownload = True
    if not force_redownload and out_path.exists():
        result = pd.read_csv(out_path)
        if not all(c in result.columns for c in _ABERR_COLS):
            print(f"[Gaia] Adding secular aberration columns to cached qso_candidates...")
            result = _add_secular_aberration(result)
            result.to_csv(out_path, index=False)
        else:
            print(f"[Gaia] Loading cached qso_candidates: {out_path}")
        return result

    box = (f"CONTAINS(POINT('ICRS',g.ra,g.dec),"
           f"BOX('ICRS',{ra:.8f},{dec:.8f},{search_width:.8f},{search_height:.8f}))=1")
    # Include g.ra/dec so the output CSV is self-contained for spatial cross-matching.
    query = (f"SELECT q.{_QSO_CANDIDATES_COLS.replace(', ', ', q.')}, g.ra, g.dec "
             f"FROM gaiadr3.qso_candidates AS q "
             f"JOIN gaiadr3.gaia_source AS g ON q.source_id = g.source_id "
             f"WHERE {box}")

    print(f"\n[Gaia] Downloading qso_candidates for {field_name}...")
    try:
        # 2026-11-04: through _submit_gaia_async, so BP3M_GAIA_SYNC also covers the candidate tables (they went straight to the
        # stalled async queue); the same truncation checks apply on both paths.
        result = _submit_gaia_async(query, gaia_tap_server)   # includes the row-limit guard (COUNT(*)-confirmed)
        result = _add_secular_aberration(result)
        result.to_csv(out_path, index=False)
        print(f"  qso_candidates: {len(result)} sources → {out_path}")
        return result
    except Exception as e:
        # 2026-11-04: a hard error (no fallback data): this was a warning + None, so a field could end up without its
        # qso_candidates table and only fail later, or silently lose its qso anchors / exclusions.
        raise RuntimeError(f"qso_candidates download failed for {field_name}: {e}") from e


def _add_secular_aberration(df: pd.DataFrame) -> pd.DataFrame:
    """Add pmra_aberr_uas / pmdec_aberr_uas columns (µas/yr) in place."""
    from .secular_aberration import secular_aberration_pm
    pmra, pmdec = secular_aberration_pm(df['ra'].values, df['dec'].values)
    df = df.copy()
    df['pmra_aberr_uas']  = pmra
    df['pmdec_aberr_uas'] = pmdec
    return df


def download_gaia_galaxy_candidates(
    ra: float,
    dec: float,
    search_width: float,
    search_height: float,
    output_dir: Path,
    field_name: str,
    force_redownload: bool = False,
    gaia_tap_server: str | None = None,
) -> "pd.DataFrame | None":
    """Download Gaia DR3 galaxy_candidates for the same sky region.

    Saves to:
        {output_dir}/{field_name}/Gaia/{field_name}_ra{ra}_dec{dec}_w{w}_h{h}_galaxy_candidates.csv

    Returns the DataFrame, or None if the query fails.  The result is always
    cached — pass ``force_redownload=True`` to re-query the archive.

    Key morphology columns for astrometric use:
      radius_sersic    — effective half-light radius in MAS (divide by 1000 for
                         arcsec); primary indicator of how extended the source is.
                         NULL when the Sérsic fit did not converge (~most sources).
                         Use to set position uncertainty inflation in the solver.
      n_sersic         — Sérsic index (n≈1 disk, n≈4 de Vaucouleurs elliptical)
      l2_sersic        — L2 norm of Sérsic fit residuals; outliers → poor fit
      flags_sersic     — bit flags for convergence / fit quality
      classprob_dsc_combmod_galaxy — DSC galaxy probability (cut at e.g. > 0.5)
      redshift_ugc     — photometric redshift from the UGC module
    """
    gaia_dir = Path(output_dir) / field_name / "Gaia"
    gaia_dir.mkdir(parents=True, exist_ok=True)

    out_path = (gaia_dir /
                f"{field_name}_ra{ra:.4f}_dec{dec:+.4f}"
                f"_w{search_width:.4f}_h{search_height:.4f}_galaxy_candidates.csv")

    _ABERR_COLS = ('pmra_aberr_uas', 'pmdec_aberr_uas')

    if (not force_redownload and out_path.exists()
            and _n_csv_rows(out_path) in _TAP_LIMITS):     # cached before the row-limit guard
        print(f"[Gaia] Cached {out_path.name} sits exactly at a TAP row limit -- re-downloading")
        force_redownload = True
    if not force_redownload and out_path.exists():
        result = pd.read_csv(out_path)
        if not all(c in result.columns for c in _ABERR_COLS):
            print(f"[Gaia] Adding secular aberration columns to cached galaxy_candidates...")
            result = _add_secular_aberration(result)
            result.to_csv(out_path, index=False)
        else:
            print(f"[Gaia] Loading cached galaxy_candidates: {out_path}")
        return result

    box = (f"CONTAINS(POINT('ICRS',g.ra,g.dec),"
           f"BOX('ICRS',{ra:.8f},{dec:.8f},{search_width:.8f},{search_height:.8f}))=1")
    # Include g.ra/dec so the output CSV is self-contained for spatial cross-matching.
    query = (f"SELECT g2.{_GALAXY_CANDIDATES_COLS.replace(', ', ', g2.')}, g.ra, g.dec "
             f"FROM gaiadr3.galaxy_candidates AS g2 "
             f"JOIN gaiadr3.gaia_source AS g ON g2.source_id = g.source_id "
             f"WHERE {box}")

    print(f"\n[Gaia] Downloading galaxy_candidates for {field_name}...")
    try:
        # 2026-11-04: through _submit_gaia_async, so BP3M_GAIA_SYNC also covers the candidate tables (they went straight to the
        # stalled async queue); the same truncation checks apply on both paths.
        result = _submit_gaia_async(query, gaia_tap_server)   # includes the row-limit guard (COUNT(*)-confirmed)
        result = _add_secular_aberration(result)
        result.to_csv(out_path, index=False)
        print(f"  galaxy_candidates: {len(result)} sources → {out_path}")
        return result
    except Exception as e:
        # 2026-11-04: a hard error (no fallback data): this was a warning + None, so a field could end up without its
        # galaxy_candidates table and only fail later, or silently lose its galaxy anchors / exclusions.
        raise RuntimeError(f"galaxy_candidates download failed for {field_name}: {e}") from e


def find_qso_catalogs(lib_dir: Path | None) -> dict[str, Path | None]:
    """Return paths to the MILLIQUAS and Quaia FITS files in lib_dir.

    Returns a dict with keys 'quaia' and 'milliquas', each either a Path to
    the FITS file or None if not found.  Call from the field cross-match step
    to locate the reference catalogs for QSO vetting.
    """
    result: dict[str, Path | None] = {'quaia': None, 'milliquas': None}
    if lib_dir is None:
        return result
    qso_dir = Path(lib_dir) / "qso_catalogs"
    if not qso_dir.exists():
        return result
    for name, filename in (('quaia', 'quaia_G20.5.fits'),
                            ('milliquas', 'milliquas.fits')):
        p = qso_dir / filename
        if p.exists():
            result[name] = p
    return result
