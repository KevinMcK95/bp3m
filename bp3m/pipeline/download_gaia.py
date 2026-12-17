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

# DR4 (12-02): the same quantities under their DR4 names (vari_best_class_score -> vari_best_class_prob, n_transits ->
# n_transits_af / n_transits_sm, sersic_index -> n_sersic; astrometric_selection_flag no longer exists).
_QSO_CANDIDATES_COLS_DR4 = (
    "source_id, gaia_crf_source, "
    "vari_best_class_name, vari_best_class_prob, "
    "classprob_dsc_combmod_quasar, classprob_dsc_combmod_galaxy, "
    "classlabel_dsc, classlabel_dsc_joint, classlabel_oa, "
    "fractional_variability_g, structure_function_index, "
    "structure_function_index_scatter, qso_variability, non_qso_variability, "
    "vari_agn_membership_score, "
    "redshift_qsoc, redshift_qsoc_lower, redshift_qsoc_upper, "
    "ccfratio_qsoc, zscore_qsoc, flags_qsoc, "
    "n_transits_af, n_transits_sm, intensity_quasar, intensity_quasar_error, "
    "intensity_hostgalaxy, intensity_hostgalaxy_error, "
    "radius_hostgalaxy, radius_hostgalaxy_error, "
    "n_sersic, n_sersic_error, "
    "ellipticity_hostgalaxy, ellipticity_hostgalaxy_error, "
    "posangle_hostgalaxy, posangle_hostgalaxy_error, "
    "host_galaxy_detected, host_galaxy_flag, "
    "l2_norm, source_selection_flags"
)
_GALAXY_CANDIDATES_COLS_DR4 = (
    "source_id, "
    "vari_best_class_name, vari_best_class_prob, "
    "classprob_dsc_combmod_galaxy, classprob_dsc_combmod_quasar, "
    "classlabel_dsc, classlabel_dsc_joint, classlabel_oa, "
    "redshift_ugc, redshift_ugc_lower, redshift_ugc_upper, "
    "n_transits_af, n_transits_sm, source_selection_flags, "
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


# ── Query helpers ────────────────────────────────────────────────────────────

def resolve_target(name):
    """Resolve a target name to (ra_deg, dec_deg) via Simbad."""
    from bp3m.offline import refuse as _offline_refuse; _offline_refuse('Simbad name resolution (give --ra/--dec)')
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


# ── Gaia DR4 (2026-12-02, user: DR4 is the default; design dr4_bp3m/DR4_BP3M_DESIGN.md) ─────────────────────────────────────
# all_source_astrometry (a) LEFT JOIN all_source_photometry (p), all_source_flags (f), gaia_source (g, DSC class probabilities
# only).  Output names follow BP3M's internal (DR3-download) names where the quantity is the same; DR4-only quantities keep their
# DR4 names.  Columns removed in DR4 (astrometric_excess_noise_sig, phot_bp_rp_excess_factor, radial_velocity in the astrometry
# table) are NOT emulated: the DR3 quality rule (AEN_sig, Riello C*) never runs on DR4.
# astrometric_params (3 = 2p, 95 = 6p; no 5p in DR4) is also exported as astrometric_params_solved, whose 3 / 95 codes are the
# same as DR3's.  ruwe / astrometric_gof_al / astrometric_excess_noise are RESCALED in DR4: DR3 thresholds do not transfer.
# 12-03 (user): the DR4 cone select is built from ONE manifest (bp3m/data/gaia_dr4_inputs.json "cone"; bp3m.gaia_dr4_inputs).  Its
# order / spelling is frozen (tests/test_dr4_inputs_q0_1203.py: identical to the 12-02 strings) so every cached cone stays valid; the
# rest of the pop_fit input manifest (gaia_inputs_q0.json) is stored in the per-cone sidecar (ensure_sidecar below).
from .. import gaia_dr4_inputs as _GI
_DR4_ASTROMETRY_COLS = _GI.select_sql('astrometry')
_DR4_PHOTOMETRY_COLS = _GI.select_sql('photometry')
# gmag_error / bpmag_error / rpmag_error / bp_rp_error / beta are computed after download (_dr4_derived): DR4 has zero fluxes and
# zero BP+RP n_obs on some rows, which made the server-side ratios fail with "division by zero" (Heidelberg 12-02).
_DR4_FLAGS_COLS = _GI.select_sql('flags')
_DR4_DSC_COLS = _GI.select_sql('dsc')
_DR4_MAG_COL = 'p.phot_g_mean_mag'


def _build_query_dr4(ra, dec, width, height):
    """ADQL for one DR4 box: every all_source_astrometry row in the box (all pipelines / quality flags; the AGIS selection is
    applied after download so the dropped rows are counted and kept in the raw file)."""
    from .. import gaia_release as _gr
    r = _gr.get('dr4')
    box = (f"CONTAINS(POINT('ICRS',a.ra,a.dec),"
           f"BOX('ICRS',{ra:.8f},{dec:.8f},{width:.8f},{height:.8f}))=1")
    return (f"SELECT {_DR4_ASTROMETRY_COLS}, {_DR4_PHOTOMETRY_COLS}, {_DR4_FLAGS_COLS}, {_DR4_DSC_COLS} "
            f"FROM {r.source_table} AS a "
            f"LEFT OUTER JOIN {r.photometry_table} AS p ON p.source_id = a.source_id "
            f"LEFT OUTER JOIN {r.flags_table} AS f ON f.source_id = a.source_id "
            f"LEFT OUTER JOIN {r.dsc_table} AS g ON g.source_id = a.source_id "
            f"WHERE {box}")


def _dr4_derived(df: pd.DataFrame) -> pd.DataFrame:
    """The derived photometric columns the DR3 download computes in ADQL (same formulas; NaN where a flux or count is 0 / NULL)."""
    df = df.copy()
    with np.errstate(divide='ignore', invalid='ignore'):
        def _merr(b):
            f = df[f'phot_{b}_mean_flux'].to_numpy(float)
            e = df[f'phot_{b}_mean_flux_error'].to_numpy(float)
            return np.where(f > 0, 1.086 * e / f, np.nan)
        df['gmag_error'], df['bpmag_error'], df['rpmag_error'] = _merr('g'), _merr('bp'), _merr('rp')
        df['bp_rp_error'] = np.sqrt(df['bpmag_error'] ** 2 + df['rpmag_error'] ** 2)
        nobs = df['phot_bp_n_obs'].to_numpy(float) + df['phot_rp_n_obs'].to_numpy(float)
        nbl = df['phot_bp_n_blended_transits'].to_numpy(float) + df['phot_rp_n_blended_transits'].to_numpy(float)
        df['beta'] = np.where(nobs > 0, nbl / nobs, np.nan)
    return df


def dr4_select(raw: pd.DataFrame) -> "tuple[pd.DataFrame, dict]":
    """The BP3M DR4 reference selection from a raw all_source_astrometry download.

    Keeps astro_pipeline = 3 (AGIS DR4) & quality_flag = 0 & finite G; 2p (astrometric_params = 3) and 6p (= 95) both.
    Pipelines 0 / 2 / 6 / 7 / 8 are dropped (2 = DR3-carried astrometry at 2016.0: using it would double count DR3).
    Hard errors (no fallback data): an AGIS id that is not a multiple of 128, a code other than 3 / 95, a 6p row without
    tentative_parallax_bias, a ref_epoch other than 2017.5, duplicate source_ids.
    Adds clean_label = ruwe <= 1.4 (LEGACY column of the cone CSV, kept so cached cones and their sidecar text stay valid; it is
    NEVER used: every DR4 reader goes through bp3m.gaia_quality.read_gaia_csv, which sets clean_label := q0_clean -- user 12-03,
    no RUWE on DR4), the DR4 BP/RP flux ratio
    C = (I_BP + I_RP) / I_G as phot_bp_rp_flux_ratio_dr4 (never named phot_bp_rp_excess_factor: the DR3 Riello C* must not
    run on it), and a gaia_release = 'dr4' column.  Sorted by source_id (D8)."""
    from .. import gaia_release as _gr
    rel = _gr.get('dr4')
    n0 = len(raw)
    stats = {'n_raw': int(n0)}
    for c in ('astro_pipeline', 'quality_flag', 'astrometric_params'):
        stats[f'raw_counts_{c}'] = {str(k): int(v) for k, v in raw[c].value_counts(dropna=False).sort_index().items()}
    agis = raw['astro_pipeline'].to_numpy() == _gr.DR4_ASTRO_PIPELINE_AGIS
    qok = raw['quality_flag'].to_numpy() == 0
    gok = np.isfinite(pd.to_numeric(raw['gmag'], errors='coerce').to_numpy(float))
    stats['dropped_not_agis'] = int((~agis).sum())
    stats['dropped_agis_quality_flag_nonzero'] = int((agis & ~qok).sum())
    stats['dropped_agis_q0_no_g'] = int((agis & qok & ~gok).sum())
    df = _dr4_derived(raw.loc[agis & qok & gok])
    if df['source_id'].duplicated().any():
        raise RuntimeError(f"DR4 selection: {int(df['source_id'].duplicated().sum())} duplicate source_ids")
    sid = df['source_id'].astype('int64')
    if (sid % 128 != 0).any():
        raise RuntimeError(f"DR4 selection: {int((sid % 128 != 0).sum())} AGIS source_ids are not multiples of 128 "
                           f"(precision loss on read?)")
    codes = set(int(c) for c in df['astrometric_params'].unique())
    if not codes <= set(rel.codes_2p + rel.codes_6p):
        raise RuntimeError(f"DR4 selection: unexpected astrometric_params codes {sorted(codes)}")
    is6 = df['astrometric_params'].to_numpy() == 95
    no_tpb = is6 & ~np.isfinite(df['tentative_parallax_bias'].to_numpy(float))
    if no_tpb.any():
        raise RuntimeError(f"DR4 selection: {int(no_tpb.sum())} 6p rows without tentative_parallax_bias (no fallback zero point)")
    ep = set(np.round(df['ref_epoch'].to_numpy(float), 6))
    if ep and ep != {rel.ref_epoch}:
        raise RuntimeError(f"DR4 selection: ref_epoch values {sorted(ep)} != {rel.ref_epoch}")
    ruwe = df['ruwe'].to_numpy(float)
    df['clean_label'] = np.isfinite(ruwe) & (ruwe <= _gr.DR4_RUWE_MAX)
    with np.errstate(divide='ignore', invalid='ignore'):
        df['phot_bp_rp_flux_ratio_dr4'] = ((df['phot_bp_mean_flux'].to_numpy(float) + df['phot_rp_mean_flux'].to_numpy(float))
                                           / df['phot_g_mean_flux'].to_numpy(float))
    df['gaia_release'] = 'dr4'
    df = df.sort_values('source_id', kind='mergesort').reset_index(drop=True)
    stats.update(n_selected=int(len(df)), n_6p=int(is6.sum()), n_2p=int((~is6).sum()),
                 n_clean_label=int(df['clean_label'].sum()),
                 n_unreliable_astrometry=int((pd.to_numeric(df['unreliable_astrometry'].astype('object').replace({'true': 1, 'false': 0, True: 1, False: 0}), errors='coerce') == 1).sum()),
                 selection=f'astro_pipeline={_gr.DR4_ASTRO_PIPELINE_AGIS} & quality_flag=0 & finite G',
                 clean_label_rule=f'ruwe <= {_gr.DR4_RUWE_MAX} (PROVISIONAL)')
    return df, stats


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


_ESA_LOGGED_IN = False


def _esa_login(client):
    """12-02: log in to the ESA archive with the user's ~/.gaia_credentials (two lines, user then password; mode 600, written by
    the user) when it exists: anonymous ESA queries are refused when the queue is full (DR4 release week).  The file is read
    only by astroquery in-process; its values are never printed, logged or put on a command line."""
    global _ESA_LOGGED_IN
    cred = Path.home() / '.gaia_credentials'
    if _ESA_LOGGED_IN or not cred.is_file():
        return
    import contextlib, io as _io
    with contextlib.redirect_stdout(_io.StringIO()), contextlib.redirect_stderr(_io.StringIO()):
        client.login(credentials_file=str(cred))
    _ESA_LOGGED_IN = True
    print('  [Gaia] ESA archive: logged in (~/.gaia_credentials)', flush=True)


def _make_gaia_client(gaia_tap_server: str | None):
    """Return a Gaia TAP client for the given server URL (None -> DEFAULT_GAIA_TAP_SERVER)."""
    from bp3m.offline import refuse as _offline_refuse; _offline_refuse('Gaia TAP client (the local cone / store input is missing)')
    from astroquery.gaia import Gaia
    if gaia_tap_server is None:
        gaia_tap_server = DEFAULT_GAIA_TAP_SERVER
    if str(gaia_tap_server).lower() in ('esa', 'https://gea.esac.esa.int/', 'https://gea.esac.esa.int'):
        _esa_login(Gaia)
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
    from bp3m.offline import refuse as _offline_refuse; _offline_refuse('Gaia TAP query (pyvo)')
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
    from bp3m.offline import refuse as _offline_refuse; _offline_refuse('Gaia TAP query (pyvo)')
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

    query, min_g, max_g, ind_dir, cache_key, label, n, n_total, timeout, gaia_tap_server = args[:10]
    mag_col = args[10] if len(args) > 10 else 'phot_g_mean_mag'
    if min_g is None:            # DR4: the rows without G (counted and kept in the raw file, never in the BP3M selection)
        full_q = query + f" AND ({mag_col} IS NULL)"
        bin_tag = "G_null"
    else:
        full_q = (query +
                  f" AND ({mag_col} > {min_g:.4f})"
                  f" AND ({mag_col} <= {max_g:.4f})")
        bin_tag = f"G_{min_g:.4f}_{max_g:.4f}"

    cache_path = None
    if ind_dir is not None:
        cache_path = Path(ind_dir) / f"{cache_key}_{bin_tag}.csv"
        if cache_path.exists():
            _cached = pd.read_csv(cache_path, dtype={'source_id': 'int64'})
            if len(_cached) not in _TAP_LIMITS or cache_path.with_suffix('.count_ok').exists():
                return _cached
            # a bin cached before the MAXREC fix (2026-09-28) can sit exactly at a TAP
            # output limit: truncated, not complete -- re-query it
            print(f"  [Gaia] cached bin {cache_path.name} has exactly {len(_cached)} rows "
                  f"(a TAP output limit) -- re-querying", flush=True)

    _grange = 'G NULL' if min_g is None else f"G {min_g:.2f}–{max_g:.2f}"
    print(f"  Bin {n}/{n_total}: querying {label} {_grange} ...",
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
                  f"({label} {_grange})")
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
        f"Gaia query for bin {n}/{n_total} ({label} {_grange}) "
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
    source_table: str | None = None,
    sigma_flux_excess: float = 3.0,
    only_5p: bool = False,
    n_processes: int = 4,
    query_timeout: int = 300,
    force_redownload: bool = False,
    quiet: bool = False,
    max_spatial_strip_deg: float | None = None,
    gaia_tap_server: str | None = None,
    gaia_release: str | None = None,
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
    source_table       : Gaia TAP table name (None = the release's table; DR4 accepts only its own)
    gaia_release       : 'dr3' / 'dr4' (None = the process release, bp3m.gaia_release; default DR4 since 12-02)
    sigma_flux_excess  : threshold for flux excess factor clipping
    only_5p            : restrict to 5-param astrometric solutions only
    n_processes        : parallel query workers (1 = serial)
    force_redownload   : ignore cache and re-query the Gaia archive
    quiet              : suppress interactive prompts

    Returns
    -------
    pd.DataFrame  — quality-filtered Gaia catalogue with all required columns
    """
    from .. import gaia_release as _gr
    rel = _gr.get(gaia_release)
    is_dr4 = rel.name == 'dr4'
    if source_table is None:
        source_table = rel.source_table
    if is_dr4:
        if source_table != rel.source_table:
            raise SystemExit(f"Gaia DR4: source_table must be {rel.source_table} (got {source_table!r}); "
                             f"use --gaia_release dr3 for DR3 tables")
        if only_5p:
            raise SystemExit("Gaia DR4 has no 5-parameter solutions: --only_5p is a DR3 option")
    elif source_table.lower().startswith('gaiadr4'):
        raise SystemExit(f"source_table {source_table!r} is a DR4 table but the run's Gaia release is DR3")
    gaia_dir = _gr.gaia_dir(output_dir, field_name, rel)
    gaia_dir.mkdir(parents=True, exist_ok=True)

    stem     = _cache_stem(field_name, ra, dec, search_width, search_height,
                           min_gmag, max_gmag)
    out_path = gaia_dir / f"{stem}.csv"
    meta_path = gaia_dir / f"{stem}.query.json"

    # Gaia DR3 survey limit is ~G=21.5; using 99 as a sentinel would
    # generate a huge number of unnecessary magnitude bins.  G=22 gives
    # a small margin beyond the survey limit without blowing up the bin count.
    _max_gmag = max_gmag if max_gmag is not None else 22.0
    _bq = _build_query_dr4 if is_dr4 else (lambda *a: _build_query(source_table, *a))
    query = _bq(ra, dec, search_width, search_height)
    current_meta = _query_metadata(ra, dec, search_width, search_height,
                                   min_gmag, max_gmag, source_table,
                                   sigma_flux_excess, only_5p, query)
    if is_dr4:
        current_meta = _gr.stamp(current_meta, rel)
        current_meta['selection'] = (f'astro_pipeline={_gr.DR4_ASTRO_PIPELINE_AGIS} & quality_flag=0 & finite G; '
                                     f'clean_label = ruwe <= {_gr.DR4_RUWE_MAX} (PROVISIONAL)')
    raw_path = gaia_dir / f"{stem}_raw_asa.csv"     # DR4: every ASA row in the box (all pipelines; not a *_gaia.csv)

    if not force_redownload:
        cache_ok, diffs = _check_cache(out_path, meta_path, current_meta)
        if cache_ok:
            # 12-16 ramfix3 (BP3M_RAMFIX=1, DR4): Step 1's table only feeds Step 2's footprint counts / plot (ra, dec, gmag) and
            # this cache check (row count, gaia_release stamp): read just those columns (same rows); the full table is read
            # where it is used (cross-match, alignment)
            _light = is_dr4 and os.environ.get('BP3M_RAMFIX') == '1'
            if _light:
                _hdr = pd.read_csv(out_path, nrows=0).columns
                _light = 'source_id' in _hdr and all(c in _hdr for c in ('ra', 'dec', 'gmag'))
            if _light:
                _cached = pd.read_csv(out_path, usecols=[c for c in ('source_id', 'gaia_release') if c in _hdr],
                                      dtype={'source_id': 'int64'})
            else:
                _cached = pd.read_csv(out_path, dtype={'source_id': 'int64'})
            if is_dr4:
                _gr.check_stamp(out_path, 'cached Gaia DR4 catalogue', rel, _cached)
            _why = _cached_catalogue_suspect(
                _cached, meta_path,
                search_width * search_height * abs(np.cos(np.deg2rad(dec))), min_gmag, _max_gmag)
            if _why is None:
                print(f"[Gaia] Loading cached catalogue: {out_path}")
                if is_dr4:              # 12-03: the DR4 input sidecar (manifest columns, crowding, 2p_flagged rows) + quality q0
                    if _light:
                        del _cached
                        return _dr4_finish(out_path, usecols=['source_id', 'ra', 'dec', 'gmag'])
                    return _dr4_finish(out_path)
                return _cached
            # catalogues cached before the MAXREC fix (2026-09-28): 94 fields held a magnitude bin
            # of exactly 100,000 rows, a spatially patchy subset of the box (found 2026-10-05)
            print(f"[Gaia] Cached catalogue {out_path.name} may be truncated ({_why}) -- re-downloading")
        elif out_path.exists() and is_dr4:
            # DR4 never loads an unverified table: an unstamped / differing cache is re-downloaded (never edited in place)
            print(f"[Gaia] Cached DR4 query differs from the current request or has no sidecar -- re-downloading:")
            for d in diffs:
                print(d)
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
    print(f"  Table:   {source_table}" + (f" (+ {rel.photometry_table}, {rel.flags_table}, {rel.dsc_table})" if is_dr4 else ''))
    print(f"  Release: Gaia {rel.name.upper()}  -> {gaia_dir}")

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
        p_query = _bq(p_ra, p_dec, p_w, p_h)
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
                         gaia_tap_server) + ((_DR4_MAG_COL,) if is_dr4 else ()))
        if is_dr4:      # rows without a G magnitude: counted and kept in the raw file
            args.append((p_query, None, None, ind_dir, cache_key, label, None, None, query_timeout, gaia_tap_server,
                         _DR4_MAG_COL))

    # Renumber for display now that total count is known.
    n_total = len(args)
    area = search_width * search_height * abs(np.cos(np.deg2rad(dec)))
    args = [(*a[:6], i+1, n_total, *a[8:]) for i, a in enumerate(args)]
    from . import download_gaia_dr4_local as _lq
    _access = {'gaia_access': 'tap', 'gaia_tap_server': gaia_tap_server or 'heidelberg (default)'}
    if is_dr4 and _lq.enabled():
        # 12-02: the local Parquet copy, the SAME rows / columns as the TAP bins' union (validated on Leo I: every cell identical)
        print(f"  Access:  LOCAL Parquet copy {os.environ[_lq.ENV]} (no TAP; one read of the box, G bins' union applied)")
        _access = _lq.provenance()
        df = _lq.query_box(ra, dec, search_width, search_height, min_gmag, _max_gmag,
                           f"{_DR4_ASTROMETRY_COLS}, {_DR4_PHOTOMETRY_COLS}, {_DR4_FLAGS_COLS}, {_DR4_DSC_COLS}",
                           mag_col=_DR4_MAG_COL.split('.', 1)[1])
    else:
        print(f"  Total query bins: {n_total}  (full area {area:.4f} deg²)")
        if n_total > 1 and n_processes > 1:
            workers = min(n_total, 20, n_processes * 2)
            with Pool(workers) as pool:
                chunks = pool.map(_query_mag_bin, args)
        else:
            chunks = [_query_mag_bin(a) for a in args]

        df = pd.concat(chunks, ignore_index=True)
    df = df.drop_duplicates(subset=['source_id'])
    print(f"  Raw stars before quality filter: {len(df)}")

    dr4_stats = None
    if is_dr4:
        # the raw ASA download is kept next to the selection (its own name; never globbed as *_gaia.csv)
        raw = df.sort_values('source_id', kind='mergesort').reset_index(drop=True)
        raw_meta = raw_path.with_suffix('.json')
        if raw_meta.exists():
            raw_meta.unlink()
        raw.to_csv(raw_path, index=False)
        raw_meta.write_text(json.dumps(_gr.stamp(dict(current_meta, n_rows=int(len(raw)), content='raw all_source_astrometry '
                                                      'rows in the box (all pipelines and quality flags)', **_access), rel), indent=2))
        df, dr4_stats = dr4_select(raw)
        print(f"  DR4 raw rows: {dr4_stats['n_raw']:,}; dropped not-AGIS {dr4_stats['dropped_not_agis']:,}, "
              f"AGIS quality_flag!=0 {dr4_stats['dropped_agis_quality_flag_nonzero']:,}, no G {dr4_stats['dropped_agis_q0_no_g']:,}; "
              f"kept {dr4_stats['n_selected']:,} ({dr4_stats['n_6p']:,} 6p, {dr4_stats['n_2p']:,} 2p)")
        print(f"  DR4 raw table: {raw_path}")
    elif 'phot_bp_rp_excess_factor' in df.columns and 'bp_rp' in df.columns:
        # Apply quality flags (needs phot_bp_rp_excess_factor column)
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
    _final_meta = dict(current_meta, row_limit_verified=True, n_rows=int(len(df)), **(_access if is_dr4 else {}))
    if dr4_stats is not None:
        _final_meta.update(dr4_selection=dr4_stats, raw_table=raw_path.name)
    meta_path.write_text(json.dumps(_final_meta, indent=2))

    import shutil as _shutil
    _shutil.rmtree(ind_dir, ignore_errors=True)

    n_clean = df['clean_label'].sum()
    print(f"  Stars after quality filter: {n_clean} / {len(df)}")
    print(f"  Saved: {out_path}")
    print(f"  Query metadata: {meta_path}")

    download_gaia_qso_candidates(ra, dec, search_width, search_height,
                                  output_dir, field_name,
                                  force_redownload=force_redownload,
                                  gaia_tap_server=gaia_tap_server,
                                  gaia_release=gaia_release)
    download_gaia_galaxy_candidates(ra, dec, search_width, search_height,
                                     output_dir, field_name,
                                     force_redownload=force_redownload,
                                     gaia_tap_server=gaia_tap_server,
                                     gaia_release=gaia_release)
    if is_dr4:
        return _dr4_finish(out_path)
    return df


def _dr4_finish(out_path, usecols=None):
    """12-03 (user): every DR4 cone gets its input sidecar (bp3m.gaia_dr4_inputs: all pop_fit manifest columns, n10 / n10_56,
    margin neighbours, 2p_flagged rows) automatically; the returned table is the q0-annotated cone (bp3m.gaia_quality)."""
    from .. import gaia_quality as _GQ
    _GI.ensure_sidecar(out_path)
    df = _GQ.read_gaia_csv(out_path, usecols=usecols, dtype={'source_id': np.int64}, what='Gaia DR4 cone')
    s = _GQ.summary(df)
    print(f"  Gaia DR4 quality {_GQ.RULE_ID}: {s['n']:,} rows ({s['full']:,} full, {s['2p']:,} 2p, {s['2p_flagged']:,} 2p_flagged); "
          f"ref_ok {s['ref_ok']:,}, clean {s['clean']:,}")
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
    gaia_release: str | None = None,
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
    from .. import gaia_release as _gr
    rel = _gr.get(gaia_release)
    if rel.name == 'dr4':
        return _download_candidates_dr4('qso', ra, dec, search_width, search_height, output_dir, field_name,
                                        force_redownload, gaia_tap_server)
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


def _download_candidates_dr4(kind, ra, dec, search_width, search_height, output_dir, field_name,
                             force_redownload=False, gaia_tap_server=None):
    """DR4 qso_candidates / galaxy_candidates for the box, into <field>/Gaia_dr4/ with a release-stamped sidecar.
    Positions are all_source_astrometry's (the candidate tables carry none).  Secular-aberration columns use the DR4-measured glide
    (5.83 µas/yr toward (268.5, -32.2) deg), never the DR3 value.  A cache without a matching stamped sidecar is re-downloaded."""
    from .. import gaia_release as _gr
    rel = _gr.get('dr4')
    gaia_dir = _gr.gaia_dir(output_dir, field_name, rel)
    gaia_dir.mkdir(parents=True, exist_ok=True)
    out_path = (gaia_dir / f"{field_name}_ra{ra:.4f}_dec{dec:+.4f}"
                f"_w{search_width:.4f}_h{search_height:.4f}_{kind}_candidates.csv")
    meta_path = Path(str(out_path) + '.json')
    table, cols, al = ((rel.qso_table, _QSO_CANDIDATES_COLS_DR4, 'q') if kind == 'qso'
                       else (rel.galaxy_table, _GALAXY_CANDIDATES_COLS_DR4, 'c'))
    # positions from all_source_astrometry (every pipeline's rows; the same source_id): the gaia_source box join was dropped by
    # both Heidelberg (502) and ESA (connection closed) on 12-02, the ASA join answers in ~2 min
    box = (f"CONTAINS(POINT('ICRS',a.ra,a.dec),"
           f"BOX('ICRS',{ra:.8f},{dec:.8f},{search_width:.8f},{search_height:.8f}))=1")
    query = (f"SELECT {al}.{cols.replace(', ', f', {al}.')}, a.ra, a.dec, a.ref_epoch, a.astro_pipeline "
             f"FROM {table} AS {al} "
             f"JOIN {rel.source_table} AS a ON {al}.source_id = a.source_id "
             f"WHERE {box}")
    from .secular_aberration import KAPPA_DR4_UAS_YR, RA_APEX_DR4_DEG, DEC_APEX_DR4_DEG
    meta = _gr.stamp({'adql': query, 'kind': f'{kind}_candidates',
                      'secular_aberration': {'kappa_uas_yr': KAPPA_DR4_UAS_YR, 'ra_apex_deg': RA_APEX_DR4_DEG,
                                             'dec_apex_deg': DEC_APEX_DR4_DEG, 'source': 'Gaia DR4 glide (DR4 papers §5)'}}, rel)
    if not force_redownload and out_path.exists() and meta_path.exists():
        saved = json.loads(meta_path.read_text())
        if all(saved.get(k) == v for k, v in meta.items()):
            print(f"[Gaia] Loading cached DR4 {kind}_candidates: {out_path}")
            return pd.read_csv(out_path, dtype={'source_id': 'int64'})
        print(f"[Gaia] Cached DR4 {kind}_candidates sidecar differs -- re-downloading")
    print(f"\n[Gaia] Downloading DR4 {kind}_candidates for {field_name}...")
    from . import download_gaia_dr4_local as _lq
    if _lq.enabled():
        # 12-02: local Parquet copy, the same rows / columns as the TAP join (validated on Leo I: 252 QSO / 153 galaxy, identical)
        result = _lq.query_candidates_box(kind, ra, dec, search_width, search_height, cols)
        _acc = _lq.provenance(('all_source_astrometry', f'{kind}_candidates'))
        return _finish_candidates_dr4(result, kind, out_path, meta_path, meta, _acc)
    import time as _time
    last = None
    for attempt in range(_QUERY_RETRIES):        # transient archive errors (Heidelberg 502 proxy errors on 12-02)
        try:
            result = _submit_gaia_async(query, gaia_tap_server)   # row-limit guard (COUNT(*)-confirmed)
            break
        except Exception as e:      # noqa: BLE001
            last = e
            print(f"    DR4 {kind}_candidates attempt {attempt + 1}/{_QUERY_RETRIES} failed: {str(e)[:200]}", flush=True)
            if attempt < _QUERY_RETRIES - 1:
                _time.sleep(30 * (attempt + 1))
    else:
        raise RuntimeError(f"DR4 {kind}_candidates download failed for {field_name}: {last}") from last
    return _finish_candidates_dr4(result, kind, out_path, meta_path, meta,
                                  {'gaia_access': 'tap', 'gaia_tap_server': gaia_tap_server or 'heidelberg (default)'})


def _finish_candidates_dr4(result, kind, out_path, meta_path, meta, access):
    result = _add_secular_aberration(result, release='dr4')
    result['gaia_release'] = 'dr4'
    result = result.sort_values('source_id', kind='mergesort').reset_index(drop=True)
    if meta_path.exists():
        meta_path.unlink()
    result.to_csv(out_path, index=False)
    meta_path.write_text(json.dumps(dict(meta, n_rows=int(len(result)), row_limit_verified=True, **access), indent=2))
    print(f"  DR4 {kind}_candidates: {len(result)} sources → {out_path}")
    return result


def _add_secular_aberration(df: pd.DataFrame, release: str = 'dr3') -> pd.DataFrame:
    """Add pmra_aberr_uas / pmdec_aberr_uas columns (µas/yr) in place."""
    from .secular_aberration import (secular_aberration_pm, KAPPA_DR4_UAS_YR, RA_APEX_DR4_DEG,
                                     DEC_APEX_DR4_DEG)
    if release == 'dr4':
        pmra, pmdec = secular_aberration_pm(df['ra'].values, df['dec'].values, KAPPA_DR4_UAS_YR,
                                            RA_APEX_DR4_DEG, DEC_APEX_DR4_DEG)
    else:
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
    gaia_release: str | None = None,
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
    from .. import gaia_release as _gr
    rel = _gr.get(gaia_release)
    if rel.name == 'dr4':
        return _download_candidates_dr4('galaxy', ra, dec, search_width, search_height, output_dir, field_name,
                                        force_redownload, gaia_tap_server)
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
