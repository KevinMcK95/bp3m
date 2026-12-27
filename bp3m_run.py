#!/usr/bin/env python3
"""
bp3m — end-to-end pipeline combining Gaia and HST data to
measure improved proper motions.

Usage examples
--------------
# By target name (Simbad-resolved):
  bp3m --name "Sculptor dSph" --lib_dir ./lib

# By coordinates:
  bp3m --ra 15.039 --dec -33.709 --search_radius 0.3 --lib_dir ./lib

# Resume after cross-match (e.g. to re-run alignment with different params):
  bp3m --name "Sculptor dSph" --lib_dir ./lib \\
      --skip_download --skip_psf --skip_crossmatch \\
      --n_bp3m_iter 30 --bp3m_clip_sigma 3.5

Pipeline steps
--------------
  1  download_gaia    Download Gaia DR3 catalogue
  2  download_hst     Search MAST and download HST FLC images
  3  psf_fitting      PSF-fit each FLC image (py1pass)
  4  cross_match      Cross-match HST ↔ Gaia (fast_cross_match)
  5  alignment        Bayesian alignment + proper motions (BP3M)

Extension note
--------------
JWST support is planned. Pass --telescope JWST once py1pass and
fast_cross_match have been updated for JWST data.
"""

import argparse
import re
import sys
import os
from pathlib import Path
from multiprocessing import cpu_count

import numpy as np
import pandas as pd



# Individual-fit version: defined in bp3m.pipeline.run_alignment since 11-28 (the joint warm start checks it too)
from bp3m.pipeline.run_alignment import INDV_FIT_VERSION  # noqa: E402

def _config_lib_dir() -> str | None:
    """Read lib_dir from config.toml if it exists (written by bp3m-setup).

    Config location: $BP3M_HOME/config.toml, or ~/.bp3m/config.toml by default.
    """
    import os
    bp3m_home = Path(os.environ["BP3M_HOME"]) if "BP3M_HOME" in os.environ else Path.home() / ".bp3m"
    config = bp3m_home / "config.toml"
    if not config.exists():
        return None
    try:
        text = config.read_text()
        m = re.search(r'^lib_dir\s*=\s*["\']([^"\']+)["\']', text, re.MULTILINE)
        return m.group(1) if m else None
    except Exception:
        return None


def _config_value(key: str) -> str | None:
    """Read a string key from $BP3M_HOME/config.toml (same file/format as lib_dir)."""
    import os
    bp3m_home = Path(os.environ["BP3M_HOME"]) if "BP3M_HOME" in os.environ else Path.home() / ".bp3m"
    config = bp3m_home / "config.toml"
    if not config.exists():
        return None
    try:
        m = re.search(rf'^{key}\s*=\s*["\']([^"\']+)["\']', config.read_text(), re.MULTILINE)
        return m.group(1) if m else None
    except Exception:
        return None


def _parse_args():
    p = argparse.ArgumentParser(
        prog='bp3m',
        description='Measure proper motions by combining Gaia + HST data.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # ── Target ────────────────────────────────────────────────────────────────
    tgt = p.add_argument_group('Target (provide name OR ra+dec)')
    tgt.add_argument('--name', type=str, default=None,
                     help='Target name (resolved via Simbad). '
                          'Used as the field directory name.')
    tgt.add_argument('--ra',  type=float, nargs='+', default=None,
                     help='Centre R.A. (degrees). Multiple values enable multi-pointing mode.')
    tgt.add_argument('--dec', type=float, nargs='+', default=None,
                     help='Centre Dec. (degrees). Must match the number of --ra values.')
    tgt.add_argument('--search_radius', type=float, nargs='+', default=None,
                     help='Circular search radius (degrees). A single value is broadcast '
                          'to all pointings. Converted to an equal-area box per pointing.')
    tgt.add_argument('--search_width',  type=float, default=None,
                     help='Search box width  (degrees, overrides --search_radius; '
                          'applied uniformly to all pointings)')
    tgt.add_argument('--search_height', type=float, default=None,
                     help='Search box height (degrees, overrides --search_radius; '
                          'applied uniformly to all pointings)')

    # ── DELVE ─────────────────────────────────────────────────────────────────
    _DEFAULT_DELVE_DIR = '/bootes_raid6/users/kmckinnon/bp3m/DELVE_ProperMotion/PMCatalog'
    dlv = p.add_argument_group('DELVE options (optional)')
    dlv.add_argument('--use_delve', action='store_true',
                     help='Incorporate DELVE proper-motion priors into the fit. '
                          'If not given, all DELVE steps are silently skipped.')
    dlv.add_argument('--delve_dir', type=str, default=_DEFAULT_DELVE_DIR,
                     help=f'Path to the directory containing DELVE PM_hp*.fits tile files. '
                          f'Default: {_DEFAULT_DELVE_DIR}')
    dlv.add_argument('--delve_use_for_align', action='store_true',
                     help='Allow DELVE-only sources to contribute to image alignment '
                          '(off by default; may be useful when DELVE astrometry improves).')
    dlv.add_argument('--force_redownload_delve', action='store_true',
                     help='Regenerate the DELVE CSV even if a cached one already exists.')
    dlv.add_argument('--skip_delve_crossmatch', action='store_true',
                     help='Skip DELVE cross-matching (use existing matched_delve.csv).')
    dlv.add_argument('--force_rematch_delve', action='store_true',
                     help='Re-run DELVE cross-matching even if matched_delve.csv already exists.')

    # ── Gaia ──────────────────────────────────────────────────────────────────
    g = p.add_argument_group('Gaia options')
    g.add_argument('--min_gmag', type=float, default=0.0,
                   help='Brightest G magnitude (default 0.0 = no bright limit)')
    g.add_argument('--max_gmag', type=float, default=None,
                   help='Faintest G magnitude (default: no limit)')
    g.add_argument('--gaia_release', type=str, default=None, choices=('dr3', 'dr4'),
                   help='Gaia data release for every stage (bp3m/gaia_release.py; env BP3M_GAIA_RELEASE). Default dr4 (user '
                        '12-02): gaiadr4.all_source_astrometry AGIS rows (quality_flag=0; 2p + 6p) + photometry / flags, in '
                        '<field>/Gaia_dr4/, Gaia model d4k (12-09; --gaia_d4k_package), results in BP3M_results_dr4 / '
                        '<suffix>_dr4.  dr3 reproduces the DR3 pipeline bit for bit (<field>/Gaia/, BP3M_results).')
    g.add_argument('--gaia_data_path', '--gaia_dr4_local', dest='gaia_data_path', type=str, default=None, metavar='PATH',
                   help='12-16 (user): read EVERY Gaia input from the local Gaia DR4 archive at PATH (the mirror layout: '
                        '<PATH>/<Category>/<Table>/data/region=*/...; ours: /bootes_raid6/users/kmckinnon/gaia_dr4) -- the cone and '
                        'candidate tables, the DR4 input sidecar (dr4extra / crowding), the d4kin inputs (spurious_signal incl.).  A '
                        'missing table / column / file is a hard error naming it; never a fall-back to the server.  Default (no '
                        'PATH): the ESA / TAP services.  --gaia_dr4_local is an exact alias; env GAIA_DR4_ROOT is the env alias '
                        '(a different value than PATH is a hard error).  Recorded in run_config.json (gaia_data_mode / '
                        'gaia_data_path).  DR4 only.')
    g.add_argument('--gaia_store_path', type=str, default=None, metavar='PATH',
                   help='12-16: folder of the shared tiled Gaia store (BP3M_GAIA_STORE=1; env alias BP3M_GAIA_STORE_ROOT, a different '
                        'value is a hard error).  Default: <output_dir>/gaia_store; never inside the Gaia data path.  Ours: '
                        '/bootes_raid6/users/kmckinnon/bp3m/gaia_store.  Recorded in run_config.json.')
    g.add_argument('--gaia_spur_pinned', type=str, default=None, metavar='DIR',
                   help='12-16, optional, local mode only: spurious_signal values PINNED to earlier TAP downloads for every id in '
                        'DIR (DIR/spur_index from build_spur_index.py + every DIR/spur_fetch_*/ with done.json; ours: '
                        '/bootes_raid6/users/kmckinnon/bp3m/dr4_bp3m/d4kin_1208): those ids keep their TAP values (float64), all '
                        'others come from PATH (the mirror stores sig35 as float32).  Env alias BP3M_GAIA_SPUR_PINNED.')
    g.add_argument('--source_table', type=str, default=None,
                   help='Gaia TAP source table (default: the release\'s, gaiadr3.gaia_source for DR3; DR4 accepts only its own)')
    g.add_argument('--sigma_flux_excess', type=float, default=3.0,
                   help='Sigma for flux-excess-factor clipping (default 3.0)')
    g.add_argument('--only_5p', action='store_true',
                   help='Restrict to 5-parameter Gaia solutions only')

    # ── HST ───────────────────────────────────────────────────────────────────
    h = p.add_argument_group('HST / telescope options')
    h.add_argument('--telescope', type=str, nargs='+', default=['HST'],
                   help='Telescope(s): HST (default), JWST, or both (--telescope HST JWST). '
                        'Each telescope downloads to its own {field}/{TEL}/ root. '
                        'JWST is currently supported through Step 2 (MAST download); '
                        'PSF fitting, cross-matching and alignment follow (JWST work '
                        'adapted from Liwen Chen\'s bp3m fork).')
    h.add_argument('--target_name', type=str, nargs='+', default=None,
                   help='Keep only MAST observations whose target_name contains one of '
                        'these substrings (case-insensitive), e.g. LMC-ASTROMETRIC-FIELD')
    h.add_argument('--hst_filters', type=str, nargs='+', default=None,
                   help='Required filters, e.g. F814W F606W F850LP '
                        '(default: all filters with PSF+GDC in lib_dir). '
                        'Use MAST filter names (e.g. F850LP not F850L).')
    h.add_argument('--hst_im_type', type=str, default='_flc',
                   help='Image type: _flc (default) or _flt')
    h.add_argument('--hst_exptime_min', type=float, default=2.0,
                   help='Minimum average exposure time per image set (s)')
    h.add_argument('--hst_exptime_max', type=float, default=np.inf,
                   help='Maximum average exposure time per image set (s)')
    h.add_argument('--jwst_im_type', type=str, default='_cal',
                   help='JWST image product: _cal (default; stage-2 per-detector exposures)')
    h.add_argument('--jwst_exptime_min', type=float, default=2.0,
                   help='Minimum effective exposure time per JWST exposure (s)')
    h.add_argument('--jwst_exptime_max', type=float, default=np.inf,
                   help='Maximum effective exposure time per JWST exposure (s)')
    h.add_argument('--time_baseline', type=float, default=None,
                   help='Minimum HST–Gaia time baseline in days (default: no limit)')
    h.add_argument('--obs_date_min', type=str, default=None,
                   help='Earliest HST observation date to include (ISO, e.g. 2005-01-01). '
                        'Default: no lower limit.')
    h.add_argument('--obs_date_max', type=str, default=None,
                   help='Latest HST observation date to include (ISO, e.g. 2020-12-31). '
                        'Default: no upper limit.')
    h.add_argument('--instruments', type=str, nargs='+', default=None,
                   help='HST instrument/detector combinations to include '
                        '(e.g. ACS/WFC WFC3/UVIS). Default: all supported instruments '
                        'that have PSF and GDC files in lib_dir.')
    h.add_argument('--field_ids', type=str, nargs='+', default=None,
                   help='Field IDs to download. Integers from the table '
                        '(space-separated), "y"/"all" to download everything, '
                        'or "n"/"0" to skip download. Default: interactive prompt.')

    # ── PSF fitting ───────────────────────────────────────────────────────────
    psf = p.add_argument_group('PSF fitting (py1pass)')
    # lib_dir comes from $BP3M_HOME/config.toml (written by bp3m-setup; here it points to
    # /bootes_raid6/users/kmckinnon/bp3m_lib).  Without a config, fall back to where
    # bp3m-setup installs the library -- never GaiaHub-master/lib (a different, mixed set).
    _lib_default = _config_lib_dir()
    if not _lib_default:
        from bp3m.setup import DEFAULT_LIB_DIR as _setup_lib
        _lib_default = str(_setup_lib)
        print(f"WARNING: no lib_dir in $BP3M_HOME/config.toml; using {_lib_default}", file=sys.stderr)
    psf.add_argument('--lib_dir', type=str,
                     default=_lib_default,
                     help='Library directory containing STDPSFs/ and STDGDCs/ '
                          'subdirectories. Defaults to the path set by bp3m-setup '
                          f'(currently: {_lib_default})')
    psf.add_argument('--fmin', type=float, default=None,
                     help='Directly set the pypass flux detection threshold in electrons. '
                          'Overrides both --mag_st_max and --fmin_thresh when given.')
    psf.add_argument('--fmin_thresh', type=float, default=None,
                     help='Hard lower bound on the minimum source flux in electrons '
                          '(default 40). Acts as a floor: fmin will never go below '
                          'this value even when mag_st_max would imply a lower threshold. '
                          'Ignored if --fmin is given.')
    psf.add_argument('--mag_st_max', type=float, default=None,
                     help='Faint ST-magnitude limit used to set the detection threshold '
                          '(default 28). Converted to a flux threshold per image using '
                          'PHOTFLAM and EXPTIME; floored at fmin_thresh. '
                          'Ignored if --fmin is given.')
    psf.add_argument('--hmin', type=int, default=None,
                     help='NMS radius in pixels (default 4)')
    psf.add_argument('--n_passes', type=int, default=None,
                     help='Total PSF fit passes (default 2)')
    psf.add_argument('--n_discovery_passes', type=int, default=None,
                     help='How many of those passes include new-source detection '
                          '(default: n_passes-1, i.e. last pass is refit-only)')
    psf.add_argument('--psf_max_iter', type=int, default=None,
                     help='Max iterations for PSF fit convergence (default 100)')
    psf.add_argument('--conc_limit', type=float, default=None,
                     help='Concentration lower bound for star/non-star classification '
                          '(upper bound = 1/conc_limit, default 0.9)')
    psf.add_argument('--sat_threshold', type=float, default=None,
                     help='Saturation DN threshold (default 60000)')

    # ── Gaia DR4 epoch astrometry (Step 4b) ──────────────────────────────────
    dr4 = p.add_argument_group('Gaia DR4 epoch astrometry (Step 4b, optional)')
    dr4.add_argument('--use_gaia_dr4_epoch', action='store_true',
                     help='Download Gaia DR4 epoch astrometry for cross-matched sources '
                          'and re-solve 5D parameters with gaiasupdate. Requires the '
                          'gaiasupdate package (pip install gaiasupdate) and a working '
                          'ESA DataLink connection (or --dr4_prerelease_votable for '
                          'offline testing with the ESA pre-release sample).')
    dr4.add_argument('--dr4_access', type=str, default='datalink',
                     choices=['datalink', 'prerelease'],
                     help='Epoch data access method: datalink (default, requires ESA '
                          'credentials for non-public releases) or prerelease (local '
                          'VOTable, set --dr4_prerelease_votable).')
    dr4.add_argument('--dr4_prerelease_votable', type=str, default=None,
                     help='Path to the ESA pre-release epoch astrometry VOTable '
                          '(required when --dr4_access=prerelease).')
    dr4.add_argument('--dr4_data_release', type=str, default='Gaia DR4',
                     help='DataLink data-release string (default "Gaia DR4"; use '
                          '"Gaia DR4_INT4" for the internal pre-release).')
    dr4.add_argument('--dr4_credentials', type=str, default=None,
                     help='Path to ESA archive credentials file (for DataLink access).')
    dr4.add_argument('--dr4_model', type=str, default='5p_single_source',
                     choices=['5p_single_source', '3p_single_source_without_offsets',
                              '6p_constrained_colour', '6p_perspective_acceleration'],
                     help='gaiasupdate astrometric model for epoch re-solve '
                          '(default 5p_single_source).')
    dr4.add_argument('--dr4_no_replace_pms', action='store_true',
                     help='Store epoch solutions as extra columns but do NOT replace '
                          'pmra/pmdec/parallax priors in the solver.')
    dr4.add_argument('--force_rerun_dr4_epoch', action='store_true',
                     help='Re-download and re-solve even if epoch cache exists.')

    # ── Cross-matching ────────────────────────────────────────────────────────
    xm = p.add_argument_group('Cross-matching (fast_cross_match)')
    xm.add_argument('--cross_match_pix_floor', type=float, default=0.5,
                    help='HST positional uncertainty floor in pixels applied during cross-matching (default 0.5)')
    xm.add_argument('--min_matches', type=int, default=3,
                    help='Minimum seed matches for 4P discovery (default 3)')
    xm.add_argument('--max_mag_diff', type=float, default=5.0,
                    help='Maximum Gaia–HST magnitude difference (default 5.0)')
    xm.add_argument('--scale_sweep', action='store_true',
                    help='Enable pixel-scale sweep during 4P discovery (slower)')
    xm.add_argument('--discovery_max_offset', type=int, default=50,
                    help='Half-width of the offset histogram search during 4P discovery in pixels (default 50)')
    xm.add_argument('--auto_resid_floor', action='store_true',
                    help='Enable the per-iteration empirical residual covariance floor during affine refinement (default: off)')
    xm.add_argument('--xmatch_init_resid_max', type=float, default=5.0,
                    help='Maximum allowed init 6P residual (px) after 4P discovery before '
                         'declaring the seed spurious and skipping the image (default 5.0). '
                         'Fields with large Gaia scatter or long epoch baselines may need a '
                         'higher value; use 2.0 to restore the old conservative behaviour.')
    xm.add_argument('--no_qso_anchors', action='store_true',
                    help='Skip QSO anchor vetting (Quaia + MILLIQUAS cross-match + '
                         'astrometric cut). By default QSO vetting runs after cross-matching '
                         'and saves {field}/Gaia/{field}_qso_anchors.csv for pop-fit.')

    # ── Alignment (BP3M) ──────────────────────────────────────────────────────
    bp = p.add_argument_group('Bayesian alignment (BP3M)')
    bp.add_argument('--n_bp3m_iter', type=int, default=50,
                    help='Maximum BP3M outer iterations (default 50)')
    bp.add_argument('--n_samples', type=int, default=1000,
                    help='Posterior samples for uncertainty estimation (default 1000). '
                         'Only used when --mcmc_posteriors is set.')
    bp.add_argument('--mcmc_posteriors', action='store_true',
                    help='Use Monte Carlo sampling to marginalise over C_r instead of '
                         'the default exact analytic Big_C approach. The analytic method '
                         'is more accurate when few Gaia alignment stars are available; '
                         'this flag restores the old sampling behaviour for comparison.')
    bp.add_argument('--bp3m_clip_sigma', type=float, default=4.5,
                    help='MAD sigma threshold for outlier rejection (default 4.5; '
                         '0 = disabled)')
    bp.add_argument('--poly_order', type=int, default=1,
                    help='Polynomial order for image transformation (default 1=linear)')
    bp.add_argument('--no_split_ccd', action='store_true',
                    help='Disable per-CCD splitting for ACS/WFC images (default: split enabled)')
    bp.add_argument('--min_stars_split_ccd', type=int, default=20,
                    help='Minimum stars required on each CCD half to allow splitting. '
                         'Images where either half has fewer than N stars are kept unsplit. '
                         'Only applies when --no_split_ccd is not set. (default: 20)')
    bp.add_argument('--fit_chip_offset', action='store_true',
                    help='8p image model: the two chips of an unsplit ACS/WFC or WFC3/UVIS image share '
                         'the 4 linear terms and the pointing, plus a 2-D translation of the upper chip '
                         '(prior width --prior_sigma_chip_px). Meant for --no_split_ccd runs.')
    bp.add_argument('--prior_sigma_chip_px', type=float, default=None,
                    help='8p chip-offset prior width in pixels (default 0.01 from the Phase D archive fits)')
    bp.add_argument('--two_phase_align', action='store_true',
                    help='Two-phase alignment: converge with alpha OFF first '
                         '(rejection via adaptive thresholds only), then '
                         're-converge with the per-image alpha model enabled, '
                         'warm-started from the Phase A geometry.')
    bp.add_argument('--fit_epoch_distortion', action='store_true',
                    help='Fit a shared low-order distortion correction per '
                         '(instrument, detector, chip, filter, epoch) group, '
                         'Legendre basis of total degree 2..order (degrees 0-1 '
                         'excluded: degenerate with per-image alignment).')
    bp.add_argument('--epoch_dist_order', type=int, default=3,
                    help='Maximum total degree of the epoch-distortion basis')
    bp.add_argument('--epoch_gap_days', type=float, default=180.0,
                    help='Time gap that starts a new epoch group')
    bp.add_argument('--epoch_dist_sigma', type=float, default=10.0,
                    help='Gaussian prior width per epoch-distortion coefficient (mas)')
    bp.add_argument('--epoch_breaks', type=float, nargs='+', default=None,
                    help='Explicit epoch boundaries (decimal years), overrides '
                         'gap clustering at these times')
    bp.add_argument('--epoch_dist_min_images', type=int, default=3,
                    help='Minimum images for a group to receive a correction')
    bp.add_argument('--epoch_dist_groupby', type=str, default='full',
                    choices=['full', 'no_filter', 'no_epoch', 'static'],
                    help='Grouping granularity for the shared distortion: '
                         'full = inst/det/chip/filter x epoch (default); '
                         'no_filter = inst/det/chip x epoch; '
                         'no_epoch = one static D per inst/det/chip/filter; '
                         'static = one static D per inst/det/chip.')
    bp.add_argument('--no_inflate_hst_errors', action='store_true',
                    help='Disable per-image HST error inflation (default: inflation enabled)')
    bp.add_argument('--no_align_prior', action='store_true',
                    help='Disable the alignment parameter prior (a,b,c,d,delta_ra0,delta_dec0). '
                         'Sets the prior precision to zero so posteriors are determined entirely '
                         'by the data. Useful for diagnosing prior-driven biases.')
    bp.add_argument('--test_hysteresis_delta', type=float, default=1.0,
                    help='Width of the reject/re-admit dead-band for tests '
                         '1-3 (adaptive_k + delta for expulsion vs adaptive_k '
                         'for admission). Was effectively 0.1; 1.0 gives a '
                         '~20%% threshold gap that stops borderline '
                         'detections from oscillating.')
    bp.add_argument('--min_align_demote', type=int, default=5,
                    help='Images whose alignment-star count falls below this '
                         'are demoted to astrometry-only with their '
                         'transformation frozen at the last converged value '
                         '(re-promoted at count >= N+3). 0 disables.')
    bp.add_argument('--use_indv_outputs', action='store_true',
                    help='Warm-start the joint fit from BP3M_indv_results/: '
                         'per-image r_init from the indv posterior, indv-'
                         'rejected detections hard-blocked from alignment, '
                         'indv-accepted ones seed the initial mask (still '
                         'refined by the joint tests). Requires indv fits '
                         'run on the SAME cross-match outputs (checked per '
                         'image; mismatches fall back with a warning).')
    bp.add_argument('--hst_noise_model', type=str, default=None,
                    help='HST per-detection noise model fitted with the GDC correction (bp3m/hst_noise.py; starH json, e.g. '
                         'hst_dist_corr/ml/v13a/v13cA/noise_starH_r1.json): covered INST/DET/FILT keys get k^2(mag) (C + 1e-6) '
                         '+ c_floor, and --bp3m_pos_err_floor becomes an EXTRA floor (default 0 with a model). Default: the '
                         'hst_noise_model key of $BP3M_HOME/config.toml; "none" disables. Recorded in run_config.json (v2 / pop fit inherit).')
    bp.add_argument('--hst_prior_model', type=str, default=None,
                    help='Per-image prior WIDTHS per INST/DET measured with the GDC correction (bp3m/hst_prior.py, e.g. '
                         'hst_dist_corr/ml/v13a/v13cA/priorC/bp3m_prior_widths_v13c_8p.json); valid only with the pos_corr_model + '
                         'gauge_ref it names (hard error otherwise). Default: config.toml hst_prior_model; "none" disables. '
                         'Explicit --prior_sigma_* still override. Recorded in run_config.json (v2 / pop fit inherit).')
    _sib = bp.add_mutually_exclusive_group()
    _sib.add_argument('--hst_sibling_prior', dest='hst_sibling_prior', action='store_true', default=None,
                      help='Same-visit, same-orbit SIBLING coupling prior with the calibrated widths of --hst_prior_model (its '
                           '"sibling" block): each image\'s plate / pointing / chip terms about its orbit mean (bp3m/solver.py; '
                           'all solve paths incl. CTE / rotation / CTE v2). DEFAULT ON (11-28) whenever the hst_prior_model in use '
                           'carries sibling widths; this flag makes it a hard error if it does not. Resolved value recorded in '
                           'run_config.json (v2 / pop fit inherit).')
    _sib.add_argument('--no_hst_sibling_prior', dest='hst_sibling_prior', action='store_false', default=None,
                      help='Explicit opt-out of the default-on sibling prior (logged as a WARNING; recorded as false).')
    bp.add_argument('--jwst_pos_err_floor', type=float, default=None,
                    help='Positional systematics floor for JWST detections, in JWST pixels, added in quadrature. '
                         'Default (d4k-jwst merge): the --bp3m_pos_err_floor value (the legacy JWST default was 0.05 px).')
    bp.add_argument('--bp3m_pos_err_floor', type=float, default=None,
                    help='Per-detection positional systematics floor in pixels, added '
                         'IN QUADRATURE to the HST uncertainties before BP3M '
                         '(default 0.01 px = 0.5 mas ACS/WFC, 0.4 mas WFC3/UVIS, '
                         '1.3 mas WFC3/IR; 0 with --hst_noise_model; models residual distortion/CTE/cross-filter '
                         'systematics and prevents numerically unstable residuals for '
                         'very bright stars)')
    bp.add_argument('--no_influence_clip', action='store_true',
                    help='Disable test-4 Cook\'s D influence clipping (default: enabled; '
                         'targets moderate-outlier high-leverage detections missed by the sigma threshold)')
    bp.add_argument('--prior_sigma_rot_deg', type=float, default=None,
                    help='Plate rotation prior width in degrees (default: per-instrument, ACS 0.03 / UVIS 0.02 '
                         'from the 2026-09-30 Phase D archive fits; pre-2026-09-30: 0.1)')
    bp.add_argument('--prior_sigma_scale', type=float, default=None,
                    help='Plate scale prior width, fractional (default 2e-5 around initial_scale x VAFACTOR; pre-2026-09-30: 5e-4 around a constant)')
    bp.add_argument('--prior_sigma_skew', type=float, default=None,
                    help='Plate skew prior width (default 1e-4 without a correction model, 1e-5 with --pos_corr_model; pre-2026-09-30: 2e-4)')
    bp.add_argument('--prior_sigma_pointing', type=float, default=None,
                    help='Pointing offset prior width in mas (default 5000.0)')
    bp.add_argument('--no_indv_exposure_joint', action='store_true',
                    help='Fit every JWST NIRCam SCA alone in --fit_indv_images_only (default since 2026-10-23: the SCAs of '
                         'one exposure are fitted together, coupled by the exposure link prior and the pooled cross-match)')
    bp.add_argument('--jwst_link', choices=['none', 'module', 'visit', 'exposure'], default='exposure',
                    help='Couple the transformation DEVIATIONS of the JWST detectors of one visit (bp3m.jwst_links): '
                         "'module' ties the SW+LW detectors of a NIRCam module across the dithers (5 mas / 3.6\" / 1e-4), "
                         "'visit' (default) adds a loose tie across modules and the NIRISS parallel (25 mas); 'none' = independent frames")
    bp.add_argument('--jwst_link_sigma_module_mas', type=float, default=None,
                    help='Pointing width (mas) of the visit x module link prior (default 5)')
    bp.add_argument('--jwst_link_sigma_visit_mas', type=float, default=None,
                    help='Pointing width (mas) of the whole-visit link prior (default 25)')
    bp.add_argument('--inflate_alpha_max', type=float, default=3.0,
                    help='Per-iteration cap on the alpha error-inflation multiplier (default 3.0; '
                         'pre-2026-08-05 default was 10.0)')
    bp.add_argument('--influence_k', type=float, default=5.0,
                    help='Adaptive multiplier k for test-4 sigma_resid and scaled_D thresholds '
                         '(thresh = max(p50 + k*(p50-p16), floor); default 5.0)')
    bp.add_argument('--influence_floor_sr', type=float, default=None,
                    help='Floor for sigma_resid threshold (default: theoretical chi(2) p99 ≈ 3.03)')
    bp.add_argument('--influence_floor_sd', type=float, default=3.0,
                    help='Floor for scaled_D threshold (default 3.0)')
    bp.add_argument('--influence_raw_cooks_d', action='store_true',
                    help='Use raw Cook\'s D instead of null-normalised scaled_D=D*N_R/leverage. '
                         'Raw D is biased against sparse images but matches pre-normalisation behaviour.')
    bp.add_argument('--verbose_tests', action='store_true',
                    help='Print per-iteration breakdown of flagged detections by '
                         'Gaia solution type (2p vs 5p/6p) and chip (_hi/_lo)')
    bp.add_argument('--two_tier', action='store_true',
                    help='Enable two-tier alignment/astrometry system: stars that fail '
                         'ok_gaia can still constrain their own astrometry at 3× the '
                         'alignment threshold (use_for_astrom independent of use_for_fit)')
    bp.add_argument('--sparse', action='store_true',
                    help='Use sparse solver (faster for large mosaics)')
    bp.add_argument('--bp3m_images', type=str, nargs='+', default=None,
                    help='Restrict BP3M to these image names')
    bp.add_argument('--bp3m_all_images', action='store_true',
                    help='Use all available images for BP3M, ignoring the '
                         'field_id selection from the HST download step')
    bp.add_argument('--bp3m_remove_images', type=str, nargs='+', default=None,
                    help='Exclude these images from BP3M')
    bp.add_argument('--restrict_filters', type=str, nargs='+', default=None,
                    help='Keep only images with these filters for BP3M')
    bp.add_argument('--restrict_instdet', type=str, nargs='+', default=None,
                    help='Keep only images from these instrument+detector combinations '
                         'for BP3M (e.g. ACSWFC WFC3UVIS)')
    bp.add_argument('--bp3m_min_stars', type=int, default=0,
                    help='Exclude images with fewer than this many Gaia cross-matched '
                         'stars from BP3M (default: 0 = keep all images)')
    bp.add_argument('--bp3m_mask_tol_frac', type=float, default=1e-3,
                    help='Phase-2 stop: tolerated mask flicker as a fraction of '
                         'total detections, sustained mask_tol_iters times '
                         '(default 1e-3; prototype code stopped at 5e-2)')
    cf = p.add_argument_group('CFHT/UNIONS integration')
    cf.add_argument('--use_cfht', action='store_true',
                    help='Step 4d: cross-match HST catalogs against the local '
                         'CFHT/UNIONS store, then include the matched CFHT '
                         'detectors as jointly-solved images in BP3M')
    cf.add_argument('--cfht_dir', type=str,
                    default='/bootes_raid6/users/kmckinnon/bp3m/CFHT/UNIONS',
                    help='CFHT/UNIONS store root (default: bootes UNIONS)')
    ls = p.add_argument_group('LSST integration (DP2, user design 2026-10-05)')
    ls.add_argument('--use_lsst', action='store_true',
                    help='Step 4e: build/refresh the LSST store around this field\'s HST '
                         'images (every LSST detector touching an HST image, downloaded '
                         'whole and cached per visit/detector), Gaia-align it, cross-match '
                         'the HST catalogs against it, then include the matched LSST '
                         'detectors as jointly-solved images in BP3M.  Needs an RSP token '
                         '(RSP_TOKEN or ~/.rsp_token).')
    ls.add_argument('--lsst_dir', type=str,
                    default='/bootes_raid6/users/kmckinnon/bp3m/Rubin/LSST/bp3m_store',
                    help='LSST store root (detcache/ + fields/<field>/)')
    ls.add_argument('--lsst_bands', type=str, nargs='+', default=None,
                    help='restrict LSST to these bands (default: all)')
    ls.add_argument('--lsst_prior_inflate', type=float, default=10.0,
                    help='LSST image-prior widths = this x the per-detector alignment '
                         'posterior sigmas (default 10, as for CFHT)')
    eu = p.add_argument_group('Euclid integration (DR1 VIS, user 2026-11-12)')
    eu.add_argument('--use_euclid', action='store_true',
                    help='Step 4f: prepare the field\'s Euclid DR1 VIS per-exposure catalogues (downloaded by '
                         'euclid/euclid_fetch.py: every exposure touching the HST images), align each exposure to the '
                         'corrected Gaia (5D at L2), cross-match the HST catalogs against it, then include the matched '
                         'VIS quadrants as jointly-solved images (pipeline distortion, linear terms fitted by BP3M).')
    eu.add_argument('--euclid_dir', type=str, default='/home/jupyter-kmckinnon/data_bootes/bp3m/euclid',
                    help='Euclid root (store/<obs_id>/ catalogues, fields/<field>/euclid_frames.csv, bp3m/<field>/ prep)')
    eu.add_argument('--euclid_tag', type=str, default=None,
                    help='tag for a Euclid variant (e.g. cal5): products are labelled euclid_<tag> (matched_euclid_<tag>*.csv, '
                         'euclid_<tag>_* images), so several Euclid variants live side by side in the MAIN field folder '
                         '(user 2026-11-15: no field copies).  Default: label euclid')
    eu.add_argument('--euclid_extended_align', action='store_true',
                    help='let Euclid-extended faint sources (galaxies) constrain the alignment (pre-11-15 behaviour).  Default: '
                         'galaxies are astrometry-only (user 2026-11-15)')
    eu.add_argument('--euclid_prior_inflate', type=float, default=10.0,
                    help='Euclid quadrant-prior widths = this x the store constants (EuclidStore.quad_sigma_*; default 10)')
    eu.add_argument('--euclid_gaia_model', type=str, default=None,
                    help='corrected Gaia tables used to align the Euclid exposures.  Default (11-28): the run\'s own corrected '
                         'Gaia model (the old default v3real4c is gone); a value that differs from the run\'s or from the '
                         'store\'s prep.json gaia_model is a hard error')
    eu.add_argument('--euclid_anchor', action='store_true',
                    help='11-17 (src_1117_eanchor): Euclid-anchored HST images -- sets BP3M_EUCLID_ANCHOR=1: HST images whose Gaia '
                         'cross-match failed (euclid_recovered) or whose Gaia frame the calibrated Euclid store rejects (euclid_rescued) '
                         'get their cross-match and starting frame from Euclid and join the joint solve with the standard header prior '
                         '(bp3m.pipeline.euclid_anchor).  Equivalent to exporting BP3M_EUCLID_ANCHOR=1.  Off: unchanged behaviour')
    eu.add_argument('--euclid_provisional_calibration', type=str, default=None,
                    help='12-03 (Gaia DR4 stop-gap): accept the Euclid store calibration with this PROVISIONAL id (its '
                         'calibration_<version>.json provisional.id, e.g. a camera / error model trained on the interim DR4 Gaia '
                         'model).  Without it a DR4 run refuses a provisional calibration.  Sets BP3M_EUCLID_PROVISIONAL_CAL '
                         '(result-affecting, recorded in run_config gaia_provisional)')
    eu.add_argument('--euclid_anchor_pmtol', type=float, default=None,
                    help='unknown-PM allowance [mas/yr] of point-like non-Gaia Euclid sources in the anchored match '
                         '(BP3M_EUCLID_ANCHOR_PMTOL; default 10)')
    cf.add_argument('--cfht_prior_inflate', type=float, default=10.0,
                    help='CFHT image-prior widths = this x the bulk posterior '
                         'sigmas (posterior widths double-count the shared '
                         'Gaia stars; default 10)')
    bp.add_argument('--prefit_clean_sigma', type=float, default=10.0,
                    help='Phase 0.5 rejection sigma (loose on purpose: residuals '
                         'at frozen r still contain the alignment error; default 10)')
    bp.add_argument('--prefit_clean_iters', type=int, default=0,
                    help='Phase 0.5: iterate stellar-astrometry solves + rejection '
                         'tests at FROZEN r (initialization) this many times before '
                         'the joint fit, removing obviously bad stars/detections '
                         'early (default: 0 = off)')
    bp.add_argument('--n_processes_psf', type=int, default=2,
                    help='Worker count for the PSF-fitting (pypass) step '
                         'ONLY. pypass workers are RAM-heavy (~2-3 GB each; '
                         '16 workers = 35-50 GB and breaches the 64 GB '
                         'per-user cap), so this defaults to a safe 2 '
                         'regardless of --n_processes. (Will later default '
                         'to --n_processes.)')
    bp.add_argument('--epoch_dist_prior', type=str, default=None,
                    help='Comma-separated epoch_distortion.csv paths from '
                         'calibration fields: recentre matching D-group '
                         'priors on the calibration coefficients (requires '
                         '--fit_epoch_distortion).')
    bp.add_argument('--epoch_dist_prior_inflate', type=float, default=2.0)
    bp.add_argument('--pos_corr_table', type=str, default=None,
                    help='Pseudo-GDC centroid-correction table (npz from '
                         'stdpsf_builder/make_pseudo_gdc.py). Applied IN '
                         'MEMORY at catalog load to matching inst/det/filter '
                         'images; nothing on disk is modified.')
    bp.add_argument('--pos_corr_model', type=str, default=None,
                    help='Learned GDC-residual correction: basis bundle DIR[:TAG[:noorbit]] (bp3m/pos_corr_basis.py) or MLP '
                         'model dir/json paths; applied per detection at catalog load in the cross-match, v1, v2 and pop-fit. '
                         'Default: the pos_corr_model key of $BP3M_HOME/config.toml; "none" disables. Composes with --pos_corr_table.')
    bp.add_argument('--pos_corr_gauge', type=str, default=None, choices=['none', 'affine6', 'affine8'],
                    help='Gauge fix for --pos_corr_model (bp3m/pos_corr_gauge.py): remove each image\'s least-squares affine '
                         '(6p; affine8 adds the upper-chip offset of --fit_chip_offset) projection of the learned correction, so it '
                         'supplies only non-linear shape and the tight per-image priors stay valid. Appended to the model spec as '
                         '"#gauge=MODE" (recorded in run_config.json; v2 and pop-fit inherit it). Default: none (model as trained).')
    bp.add_argument('--gaia_uwu_mag', action='store_true',
                    help='use the magnitude-dependent Gaia unit-weight uncertainties (Fabricius '
                         '2021 Fig.19/20) instead of the scalar 1.05/1.22; parallax and '
                         'position/PM take different curves, so the covariance scales by the outer '
                         'product of the per-parameter sigma multipliers')
    bp.add_argument('--gaia_model', type=str, default=None,
                    help='Gaia error / systematics model for every stage (bp3m/gaia_model.py), e.g. "cov=fab_mag;floor=diag". '
                         'cov: fab_scalar (default) | fab_mag | as_given; floor: diag (default) | none | modes. Set before any '
                         'worker pool exists, so indv workers inherit it; recorded in run_config.json.')
    bp.add_argument('--gaia_d4k_package', type=str, default=None, metavar='DIR',
                    help='12-09: the Gaia DR4 model package d4k (e.g. pop_fit_review/freeze_d4k_0.9_provisional), REQUIRED for Gaia DR4 '
                         '(the DR4 default model; env BP3M_GAIA_D4K_PACKAGE; no default, no fallback to x1.165).  SHA256SUMS + pinned '
                         'manifest + the package self-test at load; version / sha256 recorded in run_config (bp3m/gaia_d4k.py).  Needs '
                         '<stem>_gaia_d4kin_v2.parquet next to every DR4 cone.')
    bp.add_argument('--gaia_d4k_domain', type=str, default=None, choices=('exclude', 'keep_flagged'),
                    help='12-09: d4k rows outside the model calibration domain (any d4k out-of-domain flag: G range, n10 > 137, star RUWE, '
                         'multi-peak, visibility periods): exclude (DEFAULT, user rule 11-11: row kept for matching, Gaia astrometry '
                         'not used) or keep_flagged (used with the extrapolated d4k covariance; recorded).  Env BP3M_GAIA_D4K_DOMAIN.')
    bp.add_argument('--gaia_csv_override', type=str, nargs='+', default=None,
                    help='Gaia CSV(s) that replace the field\'s canonical files at every stage (a Gaia-model arm\'s corrected '
                         'copy, Gaia/corrected/*_gaiacorr_<model>.csv; never *_gaia.csv).  Recorded with md5 in run_config; '
                         'bp3m-v2 and the pop fits inherit it.  The field sidecar keeps the canonical list.')
    bp.add_argument('--gaia_corrected', type=str, default=None,
                    help='Build (or reuse) and use the BP3M-native corrected Gaia table of this model for every stage '
                         '(bp3m/gaia_corrected.py, handoff 3.4 / 7): v3real4c (the FINAL DR3 model: real4c kernel, 6-term noise incl. RUWE / G < 13, CG&B 2021 bright frame; 11-07), v3real3 (kernel-v3 real3 values + covariance AS GIVEN, all-source '
                         'n10 counted server-side, positions x measured k_pos), v3real3_fab (positions x Fabricius), v3real3_mc '
                         '(median-centred 6p conditioning); the real2p family v3real2p / _gm / _fab / _mc and corrvals '
                         '(corrected values, published errors) for A/B.  Downloads a conditioning sample around the field '
                         'once; sets --gaia_model to the matching spec unless given.')
    bp.add_argument('--gaia_model_package', type=str, default=None, metavar='DIR',
                    help='11-20 (handoff 15): the Gaia systematics MODEL PACKAGE directory (e.g. pop_fit_review/freeze_v3j2cand) for '
                         '--gaia_corrected v3j2cand; also env BP3M_GAIA_PACKAGE.  Required (no default model, no fallback): strict load '
                         '(sha256 of every file, unknown terms / keys / frame ids refused) + the package self-test; recorded in run_config.')
    bp.add_argument('--gaia_kpos', type=str, default=None, metavar='installed|TABLE|none',
                    help='11-20: Gaia position table for a model package (k_pos, position floors, RUWE nodes) fitted on HST WITH THAT '
                         'package (model_id + manifest sha256 inside; checked by the package assert_compatible).  Default (unset or '
                         '"installed", 11-23): the table installed for the pinned package release (bp3m/data/gaia_sys/'
                         'kpos_hst_v3j2cand_1.1_cons.json, hst_1123_v3j2cand_1.1_geom_cons, sha256-pinned; the fitted _geom table is superseded).  Real4c tables are refused.  '
                         '"none" (unit factor, no floor) is TEST ONLY: refused unless BP3M_GAIA_KPOS_NONE_TEST=1.')
    bp.add_argument('--gaia_field_modes', action='store_true',
                    help='With --gaia_corrected v3real3* / v3real2p*: build (or reuse) the kernel-v3 Gaia field-mode file for the field '
                         '(bp3m/gaia_modes.py; QSO-conditioned, BP3M anchors excluded) and fit its K shared coefficients '
                         '(spec floor=modes;modes=<npz>, the per-star VB21 floor off).  Later stages inherit it.')
    bp.add_argument('--gaia_modes_pad_arcsec', type=float, default=20.0,
                    help='Padding around the image footprints for the Gaia sources that get field modes (default 20 arcsec)')
    bp.add_argument('--no_gaia_field_modes', action='store_true',
                    help='11-30 (user: field modes are REQUIRED for a Gaia model with a correlated field term, i.e. every v3 copy / '
                         'v3j2cand): explicit opt-out for tests and for reproducing older runs only.  Recorded (BP3M_NO_GAIA_FIELD_MODES=1, '
                         'run_config gaia_field_modes_required); later stages must opt out too.')
    bp.add_argument('--gaia_popfit_prior', type=str, default=None, metavar='RUN_DIR',
                    help='With --gaia_field_modes (2026-11-07, user): replace the QSO-only conditioning of the field modes by the Gaia-only '
                         'pop_fit posterior of this run directory (gal_fitting_results/<key>/<key>_trace.nc): its GP field, free 6p PM offset and '
                         'magnitude / colour trends, with their joint posterior covariance, as the modes file (bp3m/gaia_popfit_prior.py; '
                         'no solver change).  Needs --gaia_popfit_key and --gaia_popfit_gp_inputs.  Later stages inherit the file.')
    bp.add_argument('--gaia_popfit_export', type=str, default=None, metavar='NPZ',
                    help='2026-11-07 (handoff GAIA_MASKED_POPFIT_BP3M_HANDOFF.md): the MASKED Gaia-only fit\'s masked_astrometry_export.npz as the '
                         'field-modes file (field at its inducing points, 6p offset, trends, with the joint posterior; no QSO conditioning of '
                         'BP3M\'s own, M4.2) and the joint (mu_dwarf, field) prior for the pop-fit stage (popfit_mu_* arrays, M4.3).  With '
                         '--gaia_field_modes; exclusive with --gaia_popfit_prior.  --gaia_popfit_inflate / --gaia_popfit_terms apply.')
    bp.add_argument('--gaia_popfit_key', type=str, default=None, help='pop_fit run key of the field (e.g. leo_1)')
    bp.add_argument('--gaia_popfit_gp_inputs', type=str, default=None, metavar='NPZ',
                    help="pop_fit's `fit.py --dump-gp-inputs` file of that run (its conditioning QSOs, centre, extent, n_rings, calibration): "
                         'the GP is rebuilt from it and must reproduce the stored gp_sys_center draws (hard error otherwise)')
    bp.add_argument('--gaia_popfit_inflate', type=float, default=1.0,
                    help='Factor on the imported posterior covariance (>= 1; the same Gaia stars entered the pop_fit: double counting)')
    bp.add_argument('--gaia_popfit_terms', type=str, default='gp,6p,trends',
                    help="Which pop_fit terms enter: comma list of gp, 6p, trends (default all three)")
    bp.add_argument('--qso_anchors_csv', type=str, nargs='+', default=None,
                    help='QSO anchor CSV(s) to use instead of the vetted canonical ones (a Gaia-model arm builds its own from '
                         'the corrected copy).  Hard error if missing.')
    bp.add_argument('--bp3m_results_suffix', type=str, default=None,
                    help='Write the joint-fit outputs to '
                         'BP3M_results_<suffix> instead of BP3M_results '
                         '(A/B tests without overwriting existing results).')
    bp.add_argument('--force_indv_refit', action='store_true',
                    help='With --fit_indv_images_only: refit every image even '
                         'if cached results are current (same matched_gaia '
                         'md5 and fit parameters).')
    bp.add_argument('--indv_results_name', type=str, default=None,
                    help='With --fit_indv_images_only: write to this directory name '
                         'instead of BP3M_indv_results (e.g. BP3M_indv_results_nosplit '
                         'for a --no_split_ccd sweep that must not clobber the campaign '
                         'results or their resume cache).')
    bp.add_argument('--fit_indv_images_only', action='store_true',
                    help='Run BP3M separately on each image and save results in '
                         'BP3M_indv_results/{image_name}/. Skips the joint multi-image fit.')
    bp.add_argument('--exclude_2p_from_alignment', action='store_true',
                    help='Exclude Gaia 2-parameter (position-only) stars from the '
                         'image-transformation alignment; images with too few non-2p '
                         'stars are dropped entirely')

    # ── Synthetic tests ───────────────────────────────────────────────────────
    syn = p.add_argument_group('Synthetic tests (requires completed cross-match, Step 4)')
    syn.add_argument('--test_synthetic', action='store_true',
                     help='Run synthetic data test after cross-match. '
                          'Generates synthetic observations from real data, runs BP3M, '
                          'and compares recovered parameters to ground truth.')
    syn.add_argument('--synthetic_draw_from_prior', action='store_true',
                     help='Draw true stellar parameters from Gaia prior N(v_gaia, C_gaia) '
                          'instead of using MAP values as truth (default: MAP values).')
    syn.add_argument('--synthetic_zero_parallax', action='store_true',
                     help='Set true parallax = 0 for all stars.')
    syn.add_argument('--synthetic_true_gaia', action='store_true',
                     help='Feed true stellar parameters directly as the Gaia prior mean '
                          '(zero Gaia measurement noise). Useful for isolating HST noise.')
    syn.add_argument('--synthetic_jitter_sigma', type=float, default=0.0,
                     help='Std dev of Gaussian perturbation added to true transformation '
                          'parameters (default 0 = no perturbation).')
    syn.add_argument('--synthetic_seed', type=int, default=42,
                     help='Random seed for synthetic data generation (default 42).')
    syn.add_argument('--synthetic_only_5p', action='store_true',
                     help='Exclude 2-param Gaia stars (no measured PM/parallax) from '
                          'the synthetic test. Useful for isolating whether 2-param '
                          'stars affect image parameter estimation.')
    syn.add_argument('--synthetic_all_5p_gaia', action='store_true',
                     help='Give 2-param Gaia stars synthetic 5-param Gaia measurements '
                          '(PM+parallax drawn with median errors from real 5-param stars). '
                          'Tests whether BP3M handles all-5p Gaia data correctly; the '
                          'true PM is still drawn from N(0,10²).')
    syn.add_argument('--synthetic_true_pm', type=float, nargs=2,
                     metavar=('PMRA', 'PMDEC'), default=None,
                     help='Override ALL stars true PM: draw from N((PMRA,PMDEC), width²). '
                          'Generates self-consistent catalog = truth + Gaia noise. '
                          'Example: --synthetic_true_pm 5.0 -5.0')
    syn.add_argument('--synthetic_true_pm_width', type=float, default=0.1,
                     help='1σ width of the true PM distribution (mas/yr, default 0.1).')
    syn.add_argument('--synthetic_true_parallax', type=float, default=None,
                     help='Override ALL stars true parallax: draw from N(VAL, width²). '
                          'Use a positive value for physically meaningful parallaxes. '
                          'Example: --synthetic_true_parallax 5.0')
    syn.add_argument('--synthetic_true_parallax_width', type=float, default=0.1,
                     help='1σ width of the true parallax distribution (mas, default 0.1).')

    # ── Pipeline control ──────────────────────────────────────────────────────
    ctl = p.add_argument_group('Pipeline control')
    ctl.add_argument('--output_dir', type=str, default='.',
                     help='Root output directory (default: current directory)')
    ctl.add_argument('--n_processes', type=int, default=-1,
                     help='Number of cores to use (-1 = all available, default)')
    ctl.add_argument('--gaia_tap_server', type=str, default=None,
                    help='Gaia TAP server for catalogue downloads (default: Heidelberg ARI, '
                         'https://gaia.ari.uni-heidelberg.de/ -- faster and less 500-prone '
                         'than ESA; pass "esa" for the ESA archive)')
    ctl.add_argument('--skip_download', action='store_true',
                     help='Skip Gaia and HST downloads (use existing files)')
    ctl.add_argument('--force_redownload_gaia', action='store_true',
                     help='Re-query Gaia archive even if local CSV already exists')
    ctl.add_argument('--gaia_timeout', type=int, default=300,
                     help='Per-bin Gaia TAP query timeout in seconds (default 300). '
                          'Increase for large fields with slow archive responses.')
    ctl.add_argument('--include_proprietary', action='store_true',
                     help='Proprietary / recent HST data: (1) the MAST search keeps observations from the last '
                          'year (normally cut) — downloads need a MAST token (~/.mast_token, $BP3M_HOME/mast_token '
                          'or $MAST_API_TOKEN); (2) every valid local FLC under HST/mastDownload/ that is not in the '
                          'MAST selection (e.g. data downloaded by hand) is added to the image set for PSF fitting, '
                          'cross-matching, indv and joint fits.')
    ctl.add_argument('--force_redownload_hst', action='store_true',
                     help='Re-search MAST and re-download HST files even if cached (pypass products are kept; a changed delivery is refit via the FLC fingerprint)')
    ctl.add_argument('--mast_refresh_days', type=int, default=30, metavar='N',
                     help='Re-query MAST if the cached obs table is older than N days '
                          '(default 30). Set to 0 to always re-query, or use '
                          '--skip_mast_download to never re-query.')
    ctl.add_argument('--synthetic_field', action='store_true',
                     help='12-23 (audit YS-02): the field folder is SYNTHETIC (it carries SYNTHETIC_FIELD.json; see bp3m/synthetic_field.py '
                          'and docs/SYNTHETIC_FIELD.md).  Required to run such a folder and refused for any other; every run_config.json '
                          'of the run is marked "synthetic": true.  Changes nothing in the fit.')
    ctl.add_argument('--offline', action='store_true',
                     help='12-17: refuse ANY network use (sets BP3M_OFFLINE=1 for this run and every subprocess / worker): a socket guard '
                          'raises on any connection, astropy internet / IERS downloads are off, and each known download site (MAST, '
                          'Gaia TAP, Simbad, guide stars, DR4 epoch) fails with the missing local input named.  Needs --skip_mast_download '
                          '(HST) and --ra/--dec.  Also on with env BP3M_OFFLINE=1.')
    ctl.add_argument('--skip_mast_download', action='store_true',
                     help='Use cached MAST obs table as-is, regardless of age. '
                          'Useful when re-running alignment without network access.')
    ctl.add_argument('--force_refit_psf', action='store_true',
                     help='Re-run PSF fitting even if catalogs already exist, starting '
                          'from the bare stdpsf (ignores any stored psf_delta.npy). '
                          'Pass --n_psf_iter 2 alongside this to explicitly apply a '
                          'stored delta in the second iteration.')
    ctl.add_argument('--clean_psf', action='store_true',
                     help='Start PSF fitting from the bare stdpsf, ignoring any stored '
                          'psf_delta.npy. Overrides --apply_psf_delta.')
    ctl.add_argument('--apply_psf_delta', action='store_true',
                     help='Load the stored psf_delta.npy (if present) as the starting PSF '
                          'model for the first fitting iteration. By default the bare stdpsf '
                          'is always used.')
    ctl.add_argument('--n_psf_iter', type=int, default=None,
                     help='Number of iterative PSF fitting passes (default: 1). Pass 2 to '
                          'enable the iterative PSF correction (fit → measure δP → re-fit '
                          'with corrected PSF). WARNING: applying δP in a second pass can '
                          'degrade the 2-D pixel-phase distribution for sparse fields; '
                          'only recommended when many bright stars (≳1000) are available.')
    ctl.add_argument('--reclassify_stars', action='store_true',
                     help='Re-run star classification on existing PSF catalogs using the '
                          'current --conc_limit, without re-fitting PSFs. Regenerates '
                          'concentration plots and invalidates the cross-match cache.')
    ctl.add_argument('--remeasure_psf_perturbation', action='store_true',
                     help='Re-measure PSF perturbation on existing catalogs without re-fitting. '
                          'Reconstructs residual images from catalog star models and regenerates '
                          'psf_delta.npy and psf_perturbation.png for each image.')
    ctl.add_argument('--force_rematch', action='store_true',
                     help='Re-run cross-matching even if matched_gaia.csv already exists')
    ctl.add_argument('--indv_discover_all_disk', action='store_true',
                     help='With --fit_indv_images_only: discover candidate images by fully loading EVERY image '
                          'directory on disk (the pre-2026-10-06 behaviour) instead of the current selection with '
                          'loading deferred to images that need fitting')
    ctl.add_argument('--retry_failed_xmatch', action='store_true',
                     help='Re-run the cross-match only for images whose xmatch_status is "failed" at the current '
                          'algorithm version (successful matches are kept); 2026-10-06, pairs with the very-wide '
                          '(1000 px) third attempt for non-Gaia header WCS')
    ctl.add_argument('--no_xmatch_validation', action='store_true',
                     help='Do NOT run the cross-image validation (cross_match_catalog / magnitude_zp_offsets / '
                          'source_quality); a validation failure is otherwise a hard error (11-29).  Recorded in run_config '
                          '(xmatch_validation)')
    ctl.add_argument('--no_xmatch_group_pass', action='store_true',
                     help='Skip Step 4c (visit-group completion: failed or sibling-inconsistent '
                          'images rematched from the header error their visit siblings measured)')
    ctl.add_argument('--force_xmatch_group_pass', action='store_true',
                     help='Redo Step 4c for every visit group, even groups unchanged since their last pass')
    ctl.add_argument('--force_validate', action='store_true',
                     help='Re-run cross-image validation (regenerate cross_match_catalog.csv) '
                          'without re-running cross-matching')
    ctl.add_argument('--telescopes', type=str, default=None,
                     help='11-24 ev16: the run\'s telescopes besides Gaia (always included), comma list of hst, euclid, jwst; unset = '
                          'legacy (HST + --use_* surveys).  Without hst: no HST stage runs, the star catalogue is seeded from the Gaia '
                          'tables and Euclid images come from the store (bp3m.pipeline.telescopes).  Env BP3M_TELESCOPES as default.')
    ctl.add_argument('--skip_psf', action='store_true',
                     help='Skip PSF fitting (use existing catalogs)')
    ctl.add_argument('--skip_crossmatch', action='store_true',
                     help='Skip cross-matching: use the existing cross-match files OF THIS RUN\'S KEY (keyed '
                          'matched_gaia_<key>.csv, or an unkeyed matched_gaia.csv whose xmatch_status.json records these '
                          'params); an image without them is a hard error (11-29, decision 9)')
    ctl.add_argument('--legacy_match_files', action='store_true',
                     help='With --skip_crossmatch: read the unkeyed matched_gaia.csv / transformation.csv WHATEVER '
                          'params they were made with (pre-11-29 behaviour, to reproduce old runs); the per-image '
                          'mismatch audit is recorded in run_config (skip_crossmatch_audit)')
    ctl.add_argument('--skip_alignment', action='store_true',
                     help='Skip BP3M alignment (stop after cross-match)')
    ctl.add_argument('--no_plots', action='store_true',
                     help='Suppress all diagnostic plot generation')
    ctl.add_argument('--indv_jwst_plot_every', type=int, default=20,
                     help='With --fit_indv_images_only: diagnostic plots for every Nth JWST frame only '
                          '(1 = every frame, 0 = none; default 20).  Plots were ~10 s of a ~20-40 s JWST '
                          'indv fit (2026-10-12 profile).  HST images are always plotted unless --no_plots.')
    ctl.add_argument('--plot_residuals', action='store_true',
                     help='Generate per-image HST XY residual maps (slow for large fields; off by default)')
    ctl.add_argument('--plot_influence', action='store_true',
                     help='Generate Cook\'s D influence diagnostic plots (slow; off by default)')
    ctl.add_argument('--quiet', action='store_true',
                     help='Non-interactive mode; use defaults without prompts')
    ctl.add_argument('--checkpoint_dir', type=str, default=None,
                     help='Save BP3M checkpoint to this directory for later re-use')
    ctl.add_argument('--single-image', dest='single_image', action='store_true',
                     help='Process images one at a time (serial), giving each image '
                          '--n_processes cores via JAX pmap.  Default is to process '
                          'multiple images simultaneously with one core each, which '
                          'gives much higher throughput when fitting >10 images.')

    args = p.parse_args()
    # --telescope HST JWST / --telescope HST,JWST / --telescope jwst -> ['HST', 'JWST'];
    # args.telescope stays a single string (the first telescope) for the pipeline steps
    # that still handle one telescope at a time.  (Parsing rule from Liwen Chen's fork.)
    _tels: list[str] = []
    for _t in args.telescope:
        for _u in str(_t).split(','):
            _u = _u.strip().upper()
            if _u and _u not in _tels:
                _tels.append(_u)
    _bad = [t for t in _tels if t not in ('HST', 'JWST')]
    if _bad:
        p.error(f"--telescope: unsupported telescope(s) {_bad}; choose from HST, JWST")
    args.image_telescopes = _tels or ['HST']   # d4k-jwst merge: NOT args.telescopes (the 11-24 --telescopes mode string)
    args.telescope = args.image_telescopes[0]
    return args


_FIELD_IDS_ALL = 'all'   # sentinel: download all without prompting


def _parse_field_ids(raw: list[str] | None):
    """
    Convert raw --field_ids strings to what download_hst_images expects.

    None (not provided)  → None          (show interactive prompt)
    'y' / 'all' / 'yes'  → _FIELD_IDS_ALL  (download all without prompting)
    'n' / 'no'           → [0]           (skip download)
    integers             → list[int]
    """
    if raw is None:
        return None
    joined = ' '.join(raw).strip().lower()
    if joined in ('y', 'yes', 'all'):
        return _FIELD_IDS_ALL
    if joined in ('n', 'no', '0'):
        return [0]
    try:
        return [int(x) for x in raw]
    except ValueError:
        print(f"  WARNING: could not parse --field_ids {raw!r} — downloading all.")
        return _FIELD_IDS_ALL


def _resolve_pointings(args):
    """
    Resolve target coordinates into a list of (ra, dec, search_width, search_height)
    pointings and store as args.pointings.

    Also sets args.ra/dec/search_radius/search_width/search_height to the FIRST
    pointing's values for backward compatibility with code that uses them directly.
    """
    from bp3m.pipeline.download_gaia import resolve_target

    ras  = list(args.ra)  if args.ra  is not None else None
    decs = list(args.dec) if args.dec is not None else None

    # ── Single-pointing from Simbad ───────────────────────────────────────────
    if ras is None or decs is None:
        if args.name is None:
            print("ERROR: provide --name or both --ra and --dec.", file=sys.stderr)
            sys.exit(1)
        if ras is not None or decs is not None:
            print("ERROR: provide both --ra and --dec (or neither).", file=sys.stderr)
            sys.exit(1)
        print(f"Resolving '{args.name}' via Simbad...")
        auto_r = None
        try:
            ra_s, dec_s, auto_r = resolve_target(args.name)
            ras, decs = [ra_s], [dec_s]
            if args.search_radius is None and auto_r is not None:
                print(f"  Auto search radius from Simbad: {auto_r:.3f} deg")
        except Exception as exc:
            print(f"  Simbad lookup failed: {exc}")
            if not args.quiet:
                ras  = [float(input('  Enter R.A. (degrees): '))]
                decs = [float(input('  Enter Dec. (degrees): '))]
            else:
                print("ERROR: Could not resolve target coordinates.", file=sys.stderr)
                sys.exit(1)
        if args.search_radius is None and auto_r is not None:
            args.search_radius = [auto_r]

    # ── Validate ra/dec lengths ────────────────────────────────────────────────
    if len(ras) != len(decs):
        print(f"ERROR: --ra ({len(ras)} values) and --dec ({len(decs)} values) "
              f"must have the same number of values.", file=sys.stderr)
        sys.exit(1)
    n = len(ras)

    # Multi-pointing requires an explicit --name
    if n > 1 and args.name is None:
        print("ERROR: --name is required when multiple --ra/--dec values are given.",
              file=sys.stderr)
        sys.exit(1)

    # ── Search radius per pointing ────────────────────────────────────────────
    srs_raw = args.search_radius  # None | list[float]
    if srs_raw is None:
        if not args.quiet:
            _sr = float(
                input('Search radius not set. Enter value in degrees [0.25]: ')
                or 0.25)
        else:
            _sr = 0.25
        srs = [_sr] * n
    elif len(srs_raw) == 1:
        srs = list(srs_raw) * n       # broadcast
    elif len(srs_raw) == n:
        srs = list(srs_raw)
    else:
        print(f"ERROR: --search_radius must have 1 or {n} value(s), "
              f"got {len(srs_raw)}.", file=sys.stderr)
        sys.exit(1)

    # ── Build (ra, dec, sw, sh) per pointing ──────────────────────────────────
    pointings: list[tuple[float, float, float, float]] = []
    for ra_i, dec_i, sr_i in zip(ras, decs, srs):
        sw_i = (args.search_width  if args.search_width  is not None
                else 2.0 * sr_i / max(abs(np.cos(np.deg2rad(dec_i))), 0.01))
        sh_i = (args.search_height if args.search_height is not None
                else 2.0 * sr_i)
        pointings.append((float(ra_i), float(dec_i), float(sw_i), float(sh_i)))

    # ── Mutate args for backward compat (primary = first pointing) ────────────
    args.ra            = pointings[0][0]
    args.dec           = pointings[0][1]
    args.search_width  = pointings[0][2]
    args.search_height = pointings[0][3]
    args.search_radius = srs[0]
    args.pointings     = pointings

    if args.name is None:
        args.name = f"ra_{args.ra:.3f}_dec_{args.dec:.3f}"
    args.name = args.name.replace(' ', '_')

    print(f"\n  Field:  {args.name}")
    if n == 1:
        print(f"  Centre: ({args.ra:.5f}, {args.dec:.5f}) deg")
        print(f"  Box:    {args.search_width:.4f} × {args.search_height:.4f} deg")
    else:
        print(f"  Multi-pointing ({n} pointings):")
        for i, (ra_i, dec_i, sw_i, sh_i) in enumerate(pointings):
            print(f"    [{i+1}] RA={ra_i:.5f}  Dec={dec_i:+.5f}  "
                  f"box={sw_i:.4f}×{sh_i:.4f} deg")



_INDV_MODES_EXPECT = None      # 12-17 modes fix: the parent's Gaia model + field-modes status (set in every indv worker)


def _indv_modes_expect():
    """12-17 modes fix: what every indv worker must see (the parent's model spec and field-modes status)."""
    from bp3m.gaia_model import current as _c, field_modes_status as _s
    return {'spec': _c().spec, 'status': _s()}


def _indv_modes_guard(expect):
    """12-17 modes fix (coordinator): an indv worker that expects field modes but does not have them raises; it never fits.
    Raised before the image's output folder is touched."""
    from bp3m.gaia_model import current as _c, field_modes_status as _s
    spec, st = _c().spec, _s()
    bad = []
    if st == 'MISSING':
        bad.append('field modes MISSING in the worker')
    if expect is not None:
        if expect['status'] == 'met' and st != 'met':
            bad.append(f"parent field modes 'met', worker {st!r}")
        if spec != expect['spec']:
            bad.append(f"worker model {spec!r} != parent model {expect['spec']!r}")
    if st == 'met' and not Path(_c().modes).is_file():
        bad.append(f'modes file missing: {_c().modes}')
    if bad:
        raise RuntimeError('GAIA_FIELD_MODES_GUARD: ' + '; '.join(bad))
    return st


def _indv_pool_init(match_env=None, parent_env=None, modes_expect=None):
    """Initializer for the --fit_indv_images_only worker pool: cap BLAS
    threading (each worker solves a small single-image system; n_processes
    workers x multi-threaded BLAS would oversubscribe the box) and force a
    headless matplotlib backend.  Respects explicit user settings.
    12-17 modes fix: a forkserver child has the environment of the moment the forkserver started (in-run Gaia store tile
    builds started it in Step 1, before Step 2b set the field-modes model), so the parent's whole environment at pool
    creation is applied first (parent_env), and the expected model is kept for _indv_modes_guard."""
    global _INDV_MODES_EXPECT
    if parent_env is not None:
        for _k in [k for k in os.environ if k not in parent_env]:
            os.environ.pop(_k, None)
        os.environ.update(parent_env)
    _INDV_MODES_EXPECT = modes_expect
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(_v, "1")
    os.environ.setdefault("MPLBACKEND", "Agg")
    for _k, _v in (match_env or {}).items():      # 11-29: the parent's cross-match file selection
        if _v is None:
            os.environ.pop(_k, None)
        else:
            os.environ[_k] = _v


def _run_indv_one(img_name, run_kw, indv_root, extra_cfg):
    """Worker for --fit_indv_images_only.

    Runs a single-image alignment fit with all solver output redirected to
    BP3M_indv_results/{image}/processing_log.txt (mirroring the per-image
    logs written by the PSF-fitting and cross-match steps), so the parent
    can print one summary line per image instead of the full solver output.
    Returns (image, err, n_align_used, n_astrom_used, n_detections, seconds).
    """
    import contextlib
    import time
    import traceback

    t0 = time.time()
    out_dir = Path(indv_root) / img_name
    out_dir.mkdir(parents=True, exist_ok=True)
    err = None
    n_fit = n_astrom = n_det = -1
    with open(out_dir / "processing_log.txt", "w", buffering=1) as log, \
            contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        try:
            import matplotlib
            matplotlib.use("Agg", force=True)
            from bp3m.pipeline.run_alignment import run_alignment
            run_alignment(images=[img_name], bp3m_dir=out_dir,
                          extra_run_config=extra_cfg,
                          min_align_demote=0,  # never freeze a single-image fit
                          **run_kw)
        except Exception as exc:  # full traceback goes to the log
            traceback.print_exc()
            err = f"{type(exc).__name__}: {exc}"
        if err is None:
            # GDC/PSF label rows for the hst_dist_corr training (replaces the slow
            # extract_labels second pass); failures never fail the fit
            try:
                from bp3m.pipeline.residual_export import export_gdc_labels, LABEL_FILE, stage1_error
                _n = export_gdc_labels(out_dir, run_kw['field_name'], run_kw['output_dir'], img_name,
                                       pos_corr_model=run_kw.get('pos_corr_model'),
                                       pos_corr_table=run_kw.get('pos_corr_table'))
                _e = stage1_error(out_dir)             # 12-26 (audit review 171 item 2a): never 'Saved' for a failed export
                if _e:
                    print(f"  WARNING: {LABEL_FILE} NOT saved for {img_name}: {_e}")
                else:
                    print(f"  Saved: {LABEL_FILE}  ({_n} rows)")
            except Exception:
                print("  WARNING: GDC label export failed")
                traceback.print_exc()
    if err is None:
        try:
            with np.load(out_dir / "use_for_fit.npz") as zf:
                n_fit = int(sum(int(np.sum(zf[k] > 0)) for k in zf.files))
                n_det = int(sum(int(np.asarray(zf[k]).size) for k in zf.files))
            with np.load(out_dir / "use_for_astrom.npz") as za:
                n_astrom = int(sum(int(np.sum(za[k] > 0)) for k in za.files))
        except Exception:
            pass
    return img_name, err, n_fit, n_astrom, n_det, time.time() - t0


def _run_indv_one_rf(img_name, run_kw, indv_root, extra_cfg, gaia_rows=None, min_stars=None):
    """12-16 ramfix: _run_indv_one with the image's own rows of the field Gaia table (None: the loader reads the table)."""
    _indv_modes_guard(_INDV_MODES_EXPECT)          # 12-17 modes fix: raise, never fit without the expected field modes
    import bp3m.data_loader_flc as _dlf
    _dlf._GAIA_RAW_OVERRIDE = gaia_rows
    _dlf._INDV_MIN_STARS = min_stars               # 12-22: not None = the parent loaded no image; the loader raises IndvSkip
    _new = not (Path(indv_root) / img_name).exists()
    try:
        _res = _run_indv_one(img_name, run_kw, indv_root, extra_cfg)
        if _res[1] and _res[1].startswith('IndvSkip:') and _new:      # as before: a dropped image leaves no folder
            _d = Path(indv_root) / img_name
            if [p.name for p in _d.iterdir()] == ['processing_log.txt']:
                (_d / 'processing_log.txt').unlink(); _d.rmdir()
        return _res
    finally:
        _dlf._GAIA_RAW_OVERRIDE = None; _dlf._INDV_MIN_STARS = None


def _selection_of(output_dir, field, telescope):
    """<field>/<TEL>/<field>_selected_obsids.json of an image telescope, or None when there is none.  12-27 (audit review 244
    A3): a file that cannot be read is PRINTED (then None = every image folder of the telescope is taken), not swallowed."""
    _mp = Path(output_dir) / field / str(telescope).upper() / f"{field}_selected_obsids.json"
    if not _mp.exists():
        return None
    try:
        return __import__('json').loads(_mp.read_text())
    except Exception as _e:
        print(f"  WARNING: selection file {_mp} cannot be read ({type(_e).__name__}: {_e}): every {str(telescope).upper()} image "
              f"folder of the field is taken")
        return None


def _mf_select_run_key(args, stage):
    """Select the run's keyed cross-match files (bp3m.match_files) from the CURRENT Gaia model and the run's matching
    arguments: the same xmatch_params call run_cross_match makes.  Returns the run key and prints it with the stage.
    Called at the start of main() and again when the Gaia model is final (12-27, audit review 219)."""
    from bp3m import match_files as mf
    from bp3m.pipeline.cross_match import telescope_params
    # 12-27 (job 1386zu): one parameter set PER IMAGE TELESCOPE (the JWST matching step keys its files with its own set).
    # The process-wide set is the first telescope's; with more than one image telescope the per-telescope sets are selected
    # too, so the files of every telescope are found whichever matching step ran last (or none, --skip_crossmatch).
    _tels = [str(t).upper() for t in (getattr(args, 'image_telescopes', None) or ['HST'])]
    _p = lambda _t: telescope_params(
        _t, hst_pix_floor=args.cross_match_pix_floor, min_matches=args.min_matches, max_mag_diff=args.max_mag_diff,
        scale_sweep=args.scale_sweep, discovery_max_offset=args.discovery_max_offset,
        use_resid_floor=args.auto_resid_floor, prior_sigma_rot_deg=args.prior_sigma_rot_deg,
        prior_sigma_scale=args.prior_sigma_scale, prior_sigma_skew=args.prior_sigma_skew,
        init_resid_max=args.xmatch_init_resid_max, pos_corr_model=args.pos_corr_model, verbose=False)[0]
    mf.set_params(_p(_tels[0]))
    mf.set_params_by_telescope({_t: _p(_t) for _t in _tels} if len(_tels) > 1 else None)
    rk = mf.run_key(mf.params_common())
    mf.set_field_mode(rk)
    print(f'  cross-match key (run; {stage}): {rk} (files matched_gaia_<image key>.csv; pos_corr_model {args.pos_corr_model})'
          + (f" | per image telescope: { {_t: mf.run_key(_q) for _t, _q in sorted(mf.params_by_telescope().items())} }"
             if len(_tels) > 1 else ''))
    return rk


def _mf_resolve_run(output_dir, field, restrict, args):
    """11-29 (decision 9): after Step 4 (or with --skip_crossmatch), every image of the run must have cross-match files of
    the run's key: keyed matched_gaia_<key>.csv, or an unkeyed matched_gaia.csv adopted because its xmatch_status.json records
    exactly these params.  --skip_crossmatch + an image without them = hard error (re-run without --skip_crossmatch: it
    matches into new keyed files, allowed under BP3M_REQUIRE_CACHED; or --legacy_match_files to reproduce an old run).
    Field-level products: the keyed ones of the run key when they exist; the legacy ones when EVERY image resolved to its
    legacy files; else the validation builds the keyed ones (new files)."""
    from bp3m import match_files as mf
    from bp3m.pipeline.cross_match import _find_image_folders, _validate_catalog_if_needed
    folders = _find_image_folders(output_dir, field, telescope=args.telescope, im_type=args.hst_im_type)
    if restrict is not None:
        keep = set(restrict)
        folders = [f for f in folders if Path(f['root']).name in keep]
    _bt = mf.params_by_telescope()
    if _bt:
        # 12-27 (job 1386zu): the last matching step leaves ITS set as the process-wide one: back to the first telescope's
        # (the field-level choice below is made for it), and the images of the other telescopes are checked too
        _t0 = str(args.telescope).upper()
        if _t0 in _bt and mf.params_common() != _bt[_t0]:
            mf.set_params(_bt[_t0])
        for _t in [t for t in getattr(args, 'image_telescopes', []) if str(t).upper() != _t0]:
            _fo = _find_image_folders(output_dir, field, telescope=_t,
                                      im_type={'HST': args.hst_im_type, 'JWST': getattr(args, 'jwst_im_type', None)}[str(_t).upper()])
            _mo = _selection_of(output_dir, field, _t)      # the telescope's own selection (None: every image folder)
            folders += [f for f in _fo if _mo is None or Path(f['root']).name in set(_mo)]
    kinds, none = {}, []
    for f in folders:
        r = mf.resolve(Path(f['root']))
        kinds[r['kind']] = kinds.get(r['kind'], 0) + 1
        if r['kind'] == 'none':
            none.append(Path(f['root']).name)
    print(f"  cross-match files for this run's key: {kinds}")
    if none and args.skip_crossmatch:
        raise SystemExit(f"--skip_crossmatch: {len(none)} image(s) have no cross-match files for this run's key "
                         f"(pos_corr_model {args.pos_corr_model}; e.g. {none[:5]}).  Run without --skip_crossmatch (it matches "
                         f"them into NEW keyed files, allowed under BP3M_REQUIRE_CACHED), or reproduce an old run with "
                         f"--legacy_match_files.")
    fd = Path(output_dir) / field
    rk = mf.run_key(mf.params_common())
    if (fd / mf.field_name('cross_match_catalog', rk)).exists():
        mf.set_field_mode(rk)
    elif folders and kinds.get('legacy', 0) == len(folders):
        mf.set_field_mode('legacy')
        print('  every image uses its adopted legacy cross-match files: the legacy cross_match_catalog.csv / '
              'magnitude_zp_offsets.csv are used')
    else:
        mf.set_field_mode(rk)
        _validate_catalog_if_needed(field, output_dir)          # writes the KEYED field products (new files)


def _indv_units(names, field_dir, exposure_joint=True):
    """[[image, ...], ...]: the NIRCam SCAs of one JWST exposure form one unit (fitted together with the exposure link
    prior, 2026-10-23); every other image is a unit of its own.  Prealign-only siblings of the exposure (zero Gaia stars,
    transformation_prealign.csv from the pooled cross-match) are added to their unit: the link prior gives them their
    geometry.  Order: largest units first (load balance)."""
    from bp3m.jwst_links import parse_jwst_name
    from bp3m.data_loader_flc import find_image_dir as _fd
    units, by_expo = [], {}
    for n in names:
        p = parse_jwst_name(n) if exposure_joint else None
        if p is not None and p['det'].startswith('nrc'):
            by_expo.setdefault(p['exposure'], []).append(n)
        else:
            units.append([n])
    for ekey, mem in by_expo.items():
        try:
            d0 = _fd(field_dir, mem[0]).parent
            for d in sorted(d0.glob(ekey + '_nrc*')):
                n = d.name
                from bp3m import match_files as _mf_u      # d4k-jwst: keyed prealign / match files
                if n not in mem and _mf_u.prealign_path(d).exists() and not _mf_u.path(d, 'matched').exists():
                    mem.append(n)
        except Exception:
            pass
        units.append(sorted(mem))
    return sorted(units, key=lambda u: -len(u))


def _run_indv_unit(names, run_kw, indv_root, cfg_map):
    """One indv unit: a single image -> _run_indv_one; a NIRCam exposure -> one joint solve of its SCAs in
    BP3M_indv_results/<exposure>__expo/, then the per-image products the indv consumers read (image_transformations.csv
    row, k x k C_r block, run_config.json with the image's own matched_gaia_md5, detections / use_for_* arrays, GDC labels)
    are written to BP3M_indv_results/<image>/ exactly as a single-image fit would.  Returns [(image, err, ...), ...]."""
    if len(names) == 1:
        return [_run_indv_one(names[0], run_kw, indv_root, cfg_map[names[0]])]
    import contextlib, json, shutil, time, traceback
    from bp3m.jwst_links import parse_jwst_name
    t0 = time.time(); ekey = parse_jwst_name(names[0])['exposure']; joint = Path(indv_root) / f"{ekey}__expo"
    joint.mkdir(parents=True, exist_ok=True); err = None
    with open(joint / "processing_log.txt", "w", buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        try:
            import matplotlib; matplotlib.use("Agg", force=True)
            from bp3m.pipeline.run_alignment import run_alignment
            run_alignment(images=list(names), bp3m_dir=joint, extra_run_config={'exposure_joint': ekey, 'exposure_joint_images': list(names), 'indv_fit_version': INDV_FIT_VERSION},
                          min_align_demote=0, **run_kw)
        except Exception as exc:
            traceback.print_exc(); err = f"{type(exc).__name__}: {exc}"
    if err is not None:
        return [(n, err, -1, -1, -1, time.time() - t0) for n in names]
    out = []
    try:
        it = pd.read_csv(joint / 'image_transformations.csv'); cfg = json.loads((joint / 'run_config.json').read_text())
        C = np.load(joint / 'C_r.npy'); order = list(cfg['image_names']); k = C.shape[0] // max(len(order), 1)
        npz = {fn: dict(np.load(joint / fn)) for fn in ('detections.npz', 'use_for_fit.npz', 'use_for_astrom.npz', 'star_indices.npz') if (joint / fn).exists()}
    except Exception as exc:
        return [(n, f"split failed: {type(exc).__name__}: {exc}", -1, -1, -1, time.time() - t0) for n in names]
    for n in names:
        d = Path(indv_root) / n; d.mkdir(parents=True, exist_ok=True); t1 = time.time(); e = None; n_fit = n_astrom = n_det = -1
        with open(d / "processing_log.txt", "w") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                print(f"exposure-joint indv fit: {ekey} ({len(names)} SCAs); solver log in {joint.name}/processing_log.txt")
                rows = it.index[it.image_name.astype(str) == n].tolist()
                if not rows or n not in order:
                    raise RuntimeError('image absent from the joint solution (dropped by the loader?)')
                j = order.index(n); it.iloc[rows].to_csv(d / 'image_transformations.csv', index=False)
                np.save(d / 'C_r.npy', C[j * k:(j + 1) * k, j * k:(j + 1) * k])
                c1 = dict(cfg); c1.update(cfg_map.get(n, {})); c1['image_names'] = [n]; c1['n_images'] = 1; c1['exposure_joint'] = ekey; c1['exposure_joint_images'] = list(names)
                if 'image_priors' in cfg and isinstance(cfg['image_priors'], dict):
                    c1['image_priors'] = {n: cfg['image_priors'].get(n)}
                (d / 'run_config.json').write_text(json.dumps(c1, indent=2))
                for fn, arrs in npz.items():
                    sub = {kk: v for kk, v in arrs.items() if kk == n or kk.startswith(n + '_')}
                    if sub: np.savez(d / fn, **sub)
                for fn in ('stellar_astrometry.csv',):
                    if (joint / fn).exists(): shutil.copy2(joint / fn, d / fn)
                try:
                    from bp3m.pipeline.residual_export import export_gdc_labels, LABEL_FILE
                    _n = export_gdc_labels(d, run_kw['field_name'], run_kw['output_dir'], n, pos_corr_model=run_kw.get('pos_corr_model'), pos_corr_table=run_kw.get('pos_corr_table'))
                    print(f"  Saved: {LABEL_FILE}  ({_n} rows)")
                except Exception:
                    print("  WARNING: GDC label export failed"); traceback.print_exc()
                try:
                    with np.load(d / "use_for_fit.npz") as zf:
                        n_fit = int(sum(int(np.sum(zf[kk] > 0)) for kk in zf.files)); n_det = int(sum(int(np.asarray(zf[kk]).size) for kk in zf.files))
                    with np.load(d / "use_for_astrom.npz") as za:
                        n_astrom = int(sum(int(np.sum(za[kk] > 0)) for kk in za.files))
                except Exception:
                    n_fit = n_astrom = n_det = 0
            except Exception as exc:
                traceback.print_exc(); e = f"{type(exc).__name__}: {exc}"
        out.append((n, e, n_fit, n_astrom, n_det, time.time() - t1))
    return out


def main():
    from bp3m.run_provenance import announce_gaia_env as _announce_gaia_env
    _announce_gaia_env('bp3m')         # 11-28 (F18): Gaia model / files inherited from the ENVIRONMENT are said out loud
    args = _parse_args()
    if getattr(args, 'synthetic_field', False):                    # 12-23 (audit YS-02): consent, inherited by every worker / later stage
        os.environ['BP3M_SYNTHETIC_OK'] = '1'
    if getattr(args, 'offline', False) or os.environ.get('BP3M_OFFLINE', '') == '1':      # 12-17 offline mode (bp3m/offline.py)
        from bp3m.offline import install_guard as _offline_guard
        if args.ra is None or args.dec is None:
            raise SystemExit('--offline / BP3M_OFFLINE=1: give --ra and --dec (target-name resolution needs Simbad)')
        _offline_guard()
        args.offline = True
        print('  OFFLINE: BP3M_OFFLINE=1 -- every network call is refused (socket guard + astropy internet off)')
    # 11-24 (src_1124_ev16) telescope mode: Gaia + the listed telescopes (bp3m.pipeline.telescopes); without hst every HST stage is off
    from bp3m.pipeline.telescopes import parse_telescopes as _tel_parse, uses_hst as _tel_hst
    _TEL = _tel_parse(getattr(args, 'telescopes', None)); _USE_HST = _tel_hst(_TEL)
    if _TEL is not None:
        args.telescopes = ','.join(sorted(_TEL)); os.environ['BP3M_TELESCOPES'] = args.telescopes      # pop fit / workers inherit
        if ('euclid' in _TEL) != bool(getattr(args, 'use_euclid', False)):
            raise SystemExit("--telescopes: list 'euclid' iff --use_euclid is given")
    if not _USE_HST:
        # 11-30: --gaia_field_modes allowed without HST (Gaia + Euclid / ground): full-table modes (no image footprints, Step 2b)
        for _k in ('fit_indv_images_only', 'test_synthetic', 'use_gaia_dr4_epoch', 'use_delve', 'use_cfht', 'use_lsst'):
            if getattr(args, _k, False):
                raise SystemExit(f'--telescopes {args.telescopes}: --{_k} needs HST images (not run)')
        args.skip_psf = True; args.skip_crossmatch = True
        print(f'  telescopes: Gaia + {args.telescopes}: HST download / PSF / cross-match / individual fits are not run')
    # 12-02 (user): Gaia release for every stage; DR4 is the default.  Set in the environment before any worker pool exists.
    from bp3m import gaia_release as _gr
    _REL = _gr.set_current(getattr(args, 'gaia_release', None) or os.environ.get(_gr.ENV) or _gr.DEFAULT)
    args.gaia_release = _REL.name
    if getattr(args, 'test_synthetic', False):
        # 12-23 (audit YS-02): say so at the start.  On DR4 the built-in synthetic test wrote an unkeyed tree and stopped at the
        # first match-file lookup after generating everything; with epoch distortion its last step has no model for it.
        if _REL.name == 'dr4':
            raise SystemExit('--test_synthetic does not run on DR4: it writes an unkeyed match tree, which DR4 refuses.  Its generator '
                             'also shares the solver\'s geometry (audit YS-01), so it is not an independent test.  For a synthetic '
                             'field on DR4 see docs/SYNTHETIC_FIELD.md (--synthetic_field).')
        if getattr(args, 'fit_epoch_distortion', False):
            raise SystemExit('--test_synthetic with --fit_epoch_distortion: the conditional-solve step has no epoch-distortion model; '
                             'not run.')
    _env_root = os.environ.get('GAIA_DR4_ROOT')
    if getattr(args, 'gaia_data_path', None):
        # 12-02 / 12-16: every Gaia input from the local DR4 archive (bp3m.pipeline.download_gaia_dr4_local); before any worker pool
        if _REL.name != 'dr4':
            raise SystemExit('--gaia_data_path is a Gaia DR4 option; the run uses Gaia DR3')
        if not Path(args.gaia_data_path).is_dir():
            raise SystemExit(f'--gaia_data_path {args.gaia_data_path}: not a directory')
        _p = str(Path(args.gaia_data_path).resolve())
        if _env_root and str(Path(_env_root).resolve()) != _p:
            raise SystemExit(f'--gaia_data_path {_p} differs from the environment GAIA_DR4_ROOT={_env_root} (hard error: one Gaia '
                             f'data path per run)')
        os.environ['GAIA_DR4_ROOT'] = _p
    elif _env_root:
        args.gaia_data_path = str(Path(_env_root).resolve())    # env alias (back-compat with existing wrappers): local mode
        if not Path(args.gaia_data_path).is_dir():
            raise SystemExit(f'GAIA_DR4_ROOT={_env_root}: not a directory')
    _env_pin = os.environ.get('BP3M_GAIA_SPUR_PINNED')
    if getattr(args, 'gaia_spur_pinned', None):
        if not getattr(args, 'gaia_data_path', None):
            raise SystemExit('--gaia_spur_pinned needs --gaia_data_path (local mode)')
        _q = str(Path(args.gaia_spur_pinned).resolve())
        if not (Path(_q) / 'spur_index' / 'index.json').is_file():
            raise SystemExit(f'--gaia_spur_pinned {_q}: no spur_index/index.json')
        if _env_pin and str(Path(_env_pin).resolve()) != _q:
            raise SystemExit(f'--gaia_spur_pinned {_q} differs from the environment BP3M_GAIA_SPUR_PINNED={_env_pin}')
        os.environ['BP3M_GAIA_SPUR_PINNED'] = _q
    elif _env_pin and not getattr(args, 'gaia_data_path', None):
        raise SystemExit('BP3M_GAIA_SPUR_PINNED is set but the run has no --gaia_data_path (local mode only)')
    if args.source_table is None:
        args.source_table = _REL.source_table
    if _REL.name == 'dr4':
        # no DR3 correction, model, table or file on DR4 (user 12-02): every DR3-model option is refused, not ignored
        for _k, _why in (('gaia_corrected', 'DR3 model copies (v3* / v3j2cand)'), ('gaia_model_package', 'a DR3 model package'),
                         ('gaia_kpos', 'kpos_hst* Gaia-error tables fitted on DR3'),
                         ('gaia_popfit_export', 'a DR3 pop-fit export'), ('gaia_popfit_prior', 'a DR3 pop-fit prior'),
                         ('gaia_uwu_mag', 'Fabricius+21 DR3 multipliers'), ('only_5p', 'DR3 5p solutions (DR4 has none)'),
                         ('gaia_csv_override', 'an external Gaia table (DR4 uses its own tpb copy)')):
            if getattr(args, _k, None):
                raise SystemExit(f'--gaia_release dr4: --{_k} selects {_why}; not allowed with Gaia DR4 (user 12-02)')
        args.bp3m_results_suffix = (_gr.results_name(args.bp3m_results_suffix) if args.bp3m_results_suffix else 'dr4')
        args.indv_results_name = _gr.results_name(args.indv_results_name or 'BP3M_indv_results')
        print(f'  Gaia release: DR4 ({_REL.source_table} AGIS, quality_flag=0; <field>/{_REL.subdir}/); results -> '
              f'BP3M_results_{args.bp3m_results_suffix}, {args.indv_results_name}; PROVISIONAL: {"; ".join(_REL.provisional)}')
    else:
        print('  Gaia release: DR3')
    if getattr(args, 'euclid_provisional_calibration', None):   # 12-03: explicit, recorded opt-in (bp3m.pipeline.euclid_store)
        _ep_env = os.environ.get('BP3M_EUCLID_PROVISIONAL_CAL')
        if _ep_env and _ep_env != args.euclid_provisional_calibration:
            raise SystemExit(f'--euclid_provisional_calibration {args.euclid_provisional_calibration} differs from '
                             f'BP3M_EUCLID_PROVISIONAL_CAL={_ep_env}')
        if not getattr(args, 'use_euclid', False):
            raise SystemExit('--euclid_provisional_calibration needs --use_euclid')
        os.environ['BP3M_EUCLID_PROVISIONAL_CAL'] = args.euclid_provisional_calibration
    if getattr(args, 'euclid_anchor', False):                 # 11-17 src_1117_eanchor: the switch is the env (read by every layer)
        os.environ['BP3M_EUCLID_ANCHOR'] = '1'
        if getattr(args, 'euclid_anchor_pmtol', None) is not None:
            os.environ['BP3M_EUCLID_ANCHOR_PMTOL'] = str(args.euclid_anchor_pmtol)
        print('  --euclid_anchor: BP3M_EUCLID_ANCHOR=1 (Euclid-anchored HST images)')
    if getattr(args, 'retry_failed_xmatch', False):
        os.environ['BP3M_XMATCH_RETRY_FAILED'] = '1'     # read by cross_match._xmatch_cache_status (pool workers inherit)
    # Learned GDC correction: CLI > $BP3M_HOME/config.toml pos_corr_model > none; "none" disables (arm-A tests)
    if getattr(args, 'pos_corr_model', None) is None:
        args.pos_corr_model = _config_value('pos_corr_model')
        if args.pos_corr_model:
            print(f'  pos_corr_model (config.toml default): {args.pos_corr_model}')
    if args.pos_corr_model is not None and str(args.pos_corr_model).strip().lower() == 'none':
        args.pos_corr_model = None
    # 11-27 HST noise model (bp3m/hst_noise.py): CLI > config.toml hst_noise_model > none.  With a model the scalar
    # --bp3m_pos_err_floor is an extra floor that defaults to 0; without one it defaults to hst_noise.DEFAULT_FLOOR_PX (0.01 px).
    if args.hst_noise_model is None:
        args.hst_noise_model = _config_value('hst_noise_model')
        if args.hst_noise_model:
            print(f'  hst_noise_model (config.toml default): {args.hst_noise_model}')
    from bp3m.hst_noise import set_model as _hn_set
    args.hst_noise_model = _hn_set(args.hst_noise_model)
    # 11-28 (audit A18): append the gauge BEFORE the prior-model consistency check (it compared the gauge-less spec, so
    # --pos_corr_gauge together with --hst_prior_model always raised)
    if args.pos_corr_model and getattr(args, 'pos_corr_gauge', None) not in (None, 'none') and '#gauge=' not in str(args.pos_corr_model):
        args.pos_corr_model = f'{args.pos_corr_model}#gauge={args.pos_corr_gauge}'
        print(f'  pos_corr_model with gauge fix: {args.pos_corr_model}')
    if args.hst_prior_model is None:
        args.hst_prior_model = _config_value('hst_prior_model')
    from bp3m.hst_prior import set_model as _hp_set, check_consistent as _hp_check
    args.hst_prior_model = _hp_set(args.hst_prior_model)
    if args.hst_prior_model:
        _hp_check(args.pos_corr_model); print(f'  hst_prior_model: {args.hst_prior_model}')
    # 11-28: sibling prior ON by default with a prior model that has sibling widths; --no_hst_sibling_prior opts out (warning)
    from bp3m.hst_prior import resolve_sibling as _hp_sib_resolve
    try:
        args.hst_sibling_prior = _hp_sib_resolve(args.hst_sibling_prior)
    except ValueError as _e_sib:
        raise SystemExit(str(_e_sib))
    _floor_explicit = args.bp3m_pos_err_floor is not None
    if args.bp3m_pos_err_floor is None:
        from bp3m.hst_noise import DEFAULT_FLOOR_PX as _hn_default          # 12-23: 0.01 px (was a literal 0.05)
        args.bp3m_pos_err_floor = 0.0 if args.hst_noise_model else _hn_default
    from bp3m.hst_noise import set_uncovered_floor as _hn_unc, check_consistent as _hn_check, LEGACY_FLOOR_PX as _hn_legacy
    if args.hst_noise_model:
        print(f'  hst_noise_model: {args.hst_noise_model} (extra scalar floor {args.bp3m_pos_err_floor} px)')
        # 11-28 (audit H8, user decision 4): keys the model does not cover keep the legacy floor (explicit floor, else LEGACY_FLOOR_PX = 0.01 px since 12-23; was 0.05)
        _unc = _hn_unc(args.bp3m_pos_err_floor if _floor_explicit else _hn_legacy)
        print(f'  hst_noise_model: keys it does not cover keep the scalar floor {_unc} px (legacy)')
        _hn_ro = __import__('bp3m.hst_noise', fromlist=['readout_record']).readout_record()     # 11-29 (starHF3)
        if _hn_ro and _hn_ro['uses_readout_distance']:
            print(f"  hst_noise_model: readout-distance term ({_hn_ro['readout_model']}) for "
                  f"{len(_hn_ro['keys_beta_par']) + len(_hn_ro['keys_beta_par_amp'])} key(s) "
                  f"({len(_hn_ro['keys_beta_par_amp'])} per amplifier); raw catalogue x, y, chip_ext")
        # 11-28 (audit H7): the noise model's recorded GDC / gauge must be this run's (when the model records them)
        try:
            _hn_check(args.pos_corr_model)
        except ValueError as _e_hn:
            raise SystemExit(str(_e_hn))
    else:
        _hn_unc(None)
    # 12-13 (campaign smoke): --gaia_d4k_package / --gaia_d4k_domain are needed already by the cross-match key below
    # (xmatch_params loads the d4k package and records the domain policy); export them now (a conflicting env is a hard error)
    from bp3m import gaia_d4k as _d4k_early
    for _a_d4k, _e_d4k in (('gaia_d4k_package', _d4k_early.ENV_PACKAGE), ('gaia_d4k_domain', _d4k_early.ENV_DOMAIN)):
        _v_d4k = getattr(args, _a_d4k, None)
        if _v_d4k:
            if os.environ.get(_e_d4k) and os.environ[_e_d4k] != _v_d4k:
                raise SystemExit(f'--{_a_d4k} {_v_d4k} conflicts with {_e_d4k}={os.environ[_e_d4k]}')
            os.environ[_e_d4k] = _v_d4k
    # 11-29 (decision 9): keyed cross-match files.  The run's cross-match key (bp3m.pipeline.cross_match.xmatch_params) selects
    # its files in every stage of this process and its workers (bp3m.match_files); --legacy_match_files reads the unkeyed
    # files whatever their params (reproduction of pre-11-29 runs, --skip_crossmatch only)
    from bp3m.pipeline.cross_match import set_validation as _xm_set_validation
    if not _xm_set_validation(not getattr(args, 'no_xmatch_validation', False)):
        print('  WARNING --no_xmatch_validation: the cross-image validation is DISABLED (recorded in run_config)')
    __import__('bp3m.pipeline.trust_table', fromlist=['mode']).mode()   # 12-25: BP3M_MATCH_TRUST checked before any write (audit review 59)
    from bp3m import match_files as _mf_sel
    if getattr(args, 'legacy_match_files', False):
        if not args.skip_crossmatch:
            raise SystemExit('--legacy_match_files needs --skip_crossmatch (a cross-match always writes keyed files)')
        _mf_sel.set_legacy(True)
        print('  WARNING --legacy_match_files: the unkeyed matched_gaia.csv / transformation.csv are read whatever params '
              'they were made with (audit recorded in run_config)')
    else:
        _mf_select_run_key(args, 'start; set again after Step 2b, when the Gaia model is final')
    if getattr(args, 'gaia_uwu_mag', False):
        from bp3m.astro_utils import set_gaia_uwu_mag
        set_gaia_uwu_mag(True)
        print('  Gaia uncertainties: magnitude-dependent UWU (Fabricius 2021 Fig.19/20)')
    # 11-20 (handoff 15): Gaia model PACKAGE (v3j2cand): strict load + self-test now, before any worker pool exists (env inherited)
    from bp3m.gaia_corrected import MODELS as _gc_M, PACKAGE_KERNELS as _gc_PK
    _gc_is_pkg = _gc_M.get(getattr(args, 'gaia_corrected', None) or '', (None,) * 4)[3] in _gc_PK
    if _gc_is_pkg:
        from bp3m import gaia_package as _GP
        _pkg = _GP.set_package(getattr(args, 'gaia_model_package', None))      # hard error without a package
        if _pkg.model_id != _gc_PK[_gc_M[args.gaia_corrected][3]]:
            raise SystemExit(f'--gaia_corrected {args.gaia_corrected} needs package {_gc_PK[_gc_M[args.gaia_corrected][3]]}, got {_pkg.model_id}')
        _kc = _GP.set_kpos(_pkg, getattr(args, 'gaia_kpos', None))
        # 11-23: --gaia_field_modes / --gaia_popfit_* ported (bp3m.gaia_modes package_cal / package_qso_noise: package kernel, CRF3
        # conditioning QSOs with the package quasar noise; the pop_fit prior rebuilds pop_fit's GP with the package quasar noise)
        print(f'  Gaia model package {_pkg.model_id} {_pkg.manifest.get("version")} (manifest {_pkg.manifest_sha256[:12]}, module '
              f'{_pkg.module_sha256[:12]}, frame {_pkg.frame_id}); self-test max cov rel '
              f'{max(v for k, v in _pkg.self_test.items() if k.startswith("cov")):.1e}; kpos {_kc["key"]}'
              + (f'  *** {_kc["warning"]} ***' if _kc.get('warning') else ''))
    elif getattr(args, 'gaia_model_package', None) or getattr(args, 'gaia_kpos', None) or os.environ.get('BP3M_GAIA_PACKAGE'):
        raise SystemExit('--gaia_model_package / --gaia_kpos / BP3M_GAIA_PACKAGE need --gaia_corrected <package model> (v3j2cand)')
    if getattr(args, 'gaia_corrected', None):
        if getattr(args, 'gaia_csv_override', None):
            raise SystemExit('--gaia_corrected and --gaia_csv_override are exclusive')
        from bp3m.gaia_corrected import default_spec as _gc_spec
        if getattr(args, 'gaia_model', None) is None:
            args.gaia_model = _gc_spec(args.gaia_corrected)       # validated against the table by check_model_copies
    if getattr(args, 'gaia_field_modes', False):
        from bp3m.gaia_corrected import MODELS as _gc_models
        from bp3m.gaia_model import GaiaModel as _GM_fm, current as _gm_cur_fm
        _fm_d4k = (_GM_fm.parse(args.gaia_model) if getattr(args, 'gaia_model', None) else _gm_cur_fm()).is_d4k   # 12-13: d4k modes (Step 2b)
        if not _fm_d4k and _gc_models.get(getattr(args, 'gaia_corrected', None) or '', (None,) * 4)[2] != 'v3_noise_cov':
            raise SystemExit('--gaia_field_modes needs --gaia_corrected v3real4c* / v3real3* / v3real2p* / v3j2cand (the modes are conditioned in the v3 convention)')
    # 11-30 (user): Gaia field modes are a REQUIREMENT for every model with a correlated field term (the v3 noise-covariance copies,
    # v3j2cand): their per-star covariance excludes the mid / large field GP, which only the modes carry.  Fail before any download.
    from bp3m.gaia_corrected import MODELS as _gc_models_req
    if getattr(args, 'no_gaia_field_modes', False):
        if getattr(args, 'gaia_field_modes', False):
            raise SystemExit('--gaia_field_modes and --no_gaia_field_modes are exclusive')
        os.environ['BP3M_NO_GAIA_FIELD_MODES'] = '1'              # read by gaia_model.require_field_modes in every stage
        print('  WARNING: --no_gaia_field_modes: Gaia field modes OFF (tests / reproducing older runs only; recorded)')
    elif (_gc_models_req.get(getattr(args, 'gaia_corrected', None) or '', (None,) * 4)[2] == 'v3_noise_cov'
          and not getattr(args, 'gaia_field_modes', False)):
        raise SystemExit(f'--gaia_corrected {args.gaia_corrected}: this Gaia model has a correlated field term (kernel mid / large) that '
                         f'its per-star covariance excludes; --gaia_field_modes is required (user 11-30).  --no_gaia_field_modes opts out '
                         f'(tests / reproducing older runs only; recorded).')
    if getattr(args, 'gaia_popfit_export', None):
        if getattr(args, 'gaia_popfit_prior', None):
            raise SystemExit('--gaia_popfit_export and --gaia_popfit_prior are exclusive')
        if not getattr(args, 'gaia_field_modes', False):
            raise SystemExit('--gaia_popfit_export needs --gaia_field_modes (it replaces the modes file)')
        if not Path(args.gaia_popfit_export).exists():
            raise SystemExit(f'--gaia_popfit_export {args.gaia_popfit_export}: no such file')
        if args.gaia_popfit_inflate < 1.0:
            raise SystemExit('--gaia_popfit_inflate must be >= 1')
        args.gaia_popfit_terms = tuple(t.strip() for t in args.gaia_popfit_terms.split(',') if t.strip())
    if getattr(args, 'gaia_popfit_prior', None):
        if not getattr(args, 'gaia_field_modes', False):
            raise SystemExit('--gaia_popfit_prior needs --gaia_field_modes (it replaces the modes file)')
        if not (args.gaia_popfit_key and args.gaia_popfit_gp_inputs):
            raise SystemExit('--gaia_popfit_prior needs --gaia_popfit_key and --gaia_popfit_gp_inputs')
        if not Path(args.gaia_popfit_gp_inputs).exists():
            raise SystemExit(f'--gaia_popfit_gp_inputs {args.gaia_popfit_gp_inputs}: no such file')
        _pt = Path(args.gaia_popfit_prior) / 'gal_fitting_results' / args.gaia_popfit_key / f'{args.gaia_popfit_key}_trace.nc'
        if not _pt.exists():
            raise SystemExit(f'--gaia_popfit_prior: no trace {_pt}')
        if args.gaia_popfit_inflate < 1.0:
            raise SystemExit('--gaia_popfit_inflate must be >= 1')
        args.gaia_popfit_terms = tuple(t.strip() for t in args.gaia_popfit_terms.split(',') if t.strip())
    if getattr(args, 'gaia_model', None) is not None:
        from bp3m.gaia_model import GaiaModel, set_current
        _gm = GaiaModel.parse(args.gaia_model)
        if getattr(args, 'gaia_uwu_mag', False) and _gm.cov != 'fab_mag':
            raise SystemExit(f'--gaia_uwu_mag contradicts --gaia_model {args.gaia_model!r}')
        set_current(_gm)
    from bp3m.gaia_model import current as _gaia_current, set_override_files as _gaia_set_files
    from bp3m import gaia_d4k as _d4k
    if _gaia_current().is_d4k:
        # 12-09 (user): the DR4 model d4k -- the package directory is required (no default, no fallback); loaded + self-tested now,
        # before any worker pool exists (workers inherit BP3M_GAIA_D4K_PACKAGE / BP3M_GAIA_D4K_DOMAIN)
        _pk = _d4k.set_package(getattr(args, 'gaia_d4k_package', None) or os.environ.get(_d4k.ENV_PACKAGE) or None)
        _pol = _d4k.set_domain_policy(getattr(args, 'gaia_d4k_domain', None) or os.environ.get(_d4k.ENV_DOMAIN))
        print(f'  Gaia DR4 model d4k {_pk.version} ({_pk.path}; manifest {_pk.manifest_sha256[:12]}), self-test PASS, domain policy {_pol}')
    elif getattr(args, 'gaia_d4k_package', None) or getattr(args, 'gaia_d4k_domain', None):
        raise SystemExit(f'--gaia_d4k_package / --gaia_d4k_domain with Gaia model {_gaia_current().spec}: d4k is not the model in use '
                         f'(and is never stacked with x1.165)')
    elif getattr(args, 'gaia_field_modes', False) and _gaia_current().release == 'dr4':
        raise SystemExit('--gaia_field_modes on Gaia DR4 needs the d4k model (the interim x1.165 has no field term)')
    if not _gaia_current().is_default:
        print(f'  Gaia model: {_gaia_current().spec}')
    if getattr(args, 'gaia_csv_override', None):
        print(f'  Gaia CSV override: {_gaia_set_files(args.gaia_csv_override)}')

    # Wire --n_processes to thread limits.
    # In parallel image mode (default): workers set their own limits; the main
    # process only needs env vars for any numpy work it does before spawning.
    # In single-image mode: also configure JAX pmap devices so the single image
    # can use n_processes virtual CPU devices for fit_batch_jax.
    if args.n_processes != -1:
        _n = str(args.n_processes)
        os.environ['OMP_NUM_THREADS']      = _n
        os.environ['OPENBLAS_NUM_THREADS'] = _n
        os.environ['MKL_NUM_THREADS']      = _n
        try:
            import threadpoolctl as _tpc
            _tpc.threadpool_limits(limits=args.n_processes)
        except ImportError:
            pass
        if args.single_image:
            # Only initialize JAX in the main process for single-image mode.
            # In parallel mode workers import JAX themselves with jax_num_cpu_devices=1.
            try:
                import jax as _jax
                _jax.config.update('jax_num_cpu_devices', args.n_processes)
            except Exception:
                pass

    print("=" * 55)
    print("BP3M Analysis")
    print("=" * 55)

    _resolve_pointings(args)

    output_dir = Path(args.output_dir)
    from bp3m import synthetic_field as _synf          # 12-23 (audit YS-02): marker and consent must agree, before anything is read or written
    _syn_marker = _synf.guard(output_dir / args.name, 'bp3m')
    if _syn_marker is not None:
        print(f'  SYNTHETIC FIELD: {output_dir / args.name} ({_synf.MARKER}: {_syn_marker}); every run_config of this run is marked synthetic')
    from bp3m import gaia_store as _gstore_root
    if _gstore_root.enabled() or getattr(args, 'gaia_store_path', None):
        # 12-16 store5: the store folder, once per run (before any worker pool): --gaia_store_path, env alias, else <output_dir>/gaia_store
        args.gaia_store_path = str(_gstore_root.set_root(getattr(args, 'gaia_store_path', None), output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    field = args.name

    # ── Gaia directory and per-pointing CSV paths ─────────────────────────────
    from bp3m.pipeline.download_gaia import _cache_stem
    from bp3m.gaia_release import gaia_dir as _gr_gaia_dir
    _gaia_dir = _gr_gaia_dir(output_dir, field)          # <field>/Gaia (DR3) or <field>/Gaia_dr4 (DR4)

    def _gaia_csv_path_for(ra_i, dec_i, sw_i, sh_i):
        stem = _cache_stem(field, ra_i, dec_i, sw_i, sh_i,
                           args.min_gmag, args.max_gmag)
        p = _gaia_dir / f"{stem}.csv"
        if p.exists():
            return p
        # Exact cache-stem miss (older naming convention, different gmag
        # limits, float formatting): match the pointing against the ra/dec
        # encoded in existing *_gaia.csv names instead of returning None —
        # a None here makes downstream loaders glob and concatenate EVERY
        # historical Gaia file in the field.
        import re as _re
        _pats = (_re.compile(r'_ra_([\d.]+)_dec_([+-]?[\d.]+)_'),
                 _re.compile(r'_ra([\d.]+)_dec([+-]?[\d.]+)_'))
        best, best_dist = None, 1e-3   # deg tolerance on the pointing centre
        for f in sorted(_gaia_dir.glob("*_gaia.csv"),
                        key=lambda q: q.stat().st_mtime, reverse=True):
            for pat in _pats:
                m = pat.search(f.name)
                if m:
                    dist = max(abs(float(m.group(1)) - ra_i),
                               abs(float(m.group(2)) - dec_i))
                    if dist < best_dist:
                        best, best_dist = f, dist
                    break
        if best is not None:
            print(f"  Gaia CSV cache-stem miss — matched by pointing: "
                  f"{best.name}")
        return best

    # ── Step 1: Download Gaia (one query per pointing) ────────────────────────
    gaia_df = None
    gaia_csv_paths: list[Path] = []

    if not args.skip_download:
        from bp3m.pipeline.download_gaia import download_gaia
        _n_pt = len(args.pointings)
        for _pi, (_ra_i, _dec_i, _sw_i, _sh_i) in enumerate(args.pointings):
            if _n_pt > 1:
                print(f"\n  [Gaia pointing {_pi+1}/{_n_pt}] "
                      f"RA={_ra_i:.5f}  Dec={_dec_i:+.5f}")
            _gdf_i = download_gaia(
                ra=_ra_i, dec=_dec_i,
                search_width=_sw_i, search_height=_sh_i,
                output_dir=output_dir, field_name=field,
                min_gmag=args.min_gmag, max_gmag=args.max_gmag,
                source_table=args.source_table,
                sigma_flux_excess=args.sigma_flux_excess,
                only_5p=args.only_5p,
                n_processes=args.n_processes,
                query_timeout=args.gaia_timeout,
                force_redownload=args.force_redownload_gaia,
                quiet=args.quiet,
                gaia_tap_server=args.gaia_tap_server,
                gaia_release=args.gaia_release,
            )
            _p_i = _gaia_csv_path_for(_ra_i, _dec_i, _sw_i, _sh_i)
            if _p_i is not None:
                gaia_csv_paths.append(_p_i)
            if _gdf_i is not None and len(_gdf_i) > 0:
                if gaia_df is None:
                    gaia_df = _gdf_i
                else:
                    import pandas as _pd_gaia
                    gaia_df = (_pd_gaia.concat([gaia_df, _gdf_i], ignore_index=True)
                               .drop_duplicates('source_id')
                               .reset_index(drop=True))

    # Resolve any Gaia CSV paths not yet found (skip_download path)
    for _ra_i, _dec_i, _sw_i, _sh_i in args.pointings:
        _p_i = _gaia_csv_path_for(_ra_i, _dec_i, _sw_i, _sh_i)
        if _p_i is not None and _p_i not in gaia_csv_paths:
            gaia_csv_paths.append(_p_i)

    # Write the Gaia file list sidecar so downstream tools know which files belong
    import json as _json_gaia
    _gaia_dir.mkdir(parents=True, exist_ok=True)
    _gaia_files_json = _gaia_dir / f"{field}_gaia_files.json"
    _gaia_files_json.write_text(
        _json_gaia.dumps([str(p) for p in gaia_csv_paths], indent=2))

    from bp3m.gaia_model import override_files as _gaia_override, current as _gm_cur, set_override_files as _gm_set_files, \
        check_zp_consistency as _gm_check_zp
    if getattr(args, 'gaia_corrected', None):
        # BP3M-native corrected table (handoff 3.4): legacy QSO vetting (catalog matches) -> conditioning sample -> tables
        from bp3m.gaia_corrected import legacy_anchors as _gc_anchors, ensure_field as _gc_ensure
        _gc_copies = []
        for _ra_i, _dec_i, _sw_i, _sh_i in args.pointings:
            _p_i = _gaia_csv_path_for(_ra_i, _dec_i, _sw_i, _sh_i)
            if _p_i is None:
                raise SystemExit(f'--gaia_corrected: no Gaia CSV for pointing ({_ra_i}, {_dec_i})')
            _a_i = _gc_anchors(output_dir, field, _ra_i, _dec_i, _sw_i, _sh_i, lib_dir=Path(args.lib_dir) if args.lib_dir else None)
            _gc_copies.append(_gc_ensure(_p_i, _a_i, _ra_i, _dec_i, _sw_i, _sh_i, args.gaia_corrected))
        _gm_set_files(_gc_copies)
        print(f'  Gaia corrected tables ({args.gaia_corrected}): {[p.name for p in _gc_copies]}')
    if _gm_cur().zp == 'l21' and not _gaia_override():
        # Lindegren+21 parallax zero point (default since 2026-10-28): every stage reads the L21-corrected copy of the field's
        # Gaia CSV(s) through the override (bp3m.gaia_zp); copies are reused when their sidecar matches the source md5.
        from bp3m.gaia_zp import build_copy as _zp_build
        try:
            _copies = [_zp_build(p) for p in gaia_csv_paths]
        except ImportError:
            raise SystemExit("Gaia model zp=l21 (default) needs the gaiadr3-zeropoint package, a bp3m dependency: "
                             "pip install gaiadr3-zeropoint (--gaia_model ...;zp=none reproduces legacy runs)")
        _gm_set_files(_copies)
    if _gm_cur().is_d4k and not _gaia_override():
        # 12-09 (user): Gaia DR4 model d4k -- every stage reads the d4k copy of each cone (corrected values + d4k covariance)
        for p in gaia_csv_paths:
            from bp3m.gaia_release import check_stamp as _gr_chk
            _gr_chk(p, 'field Gaia table')
        if os.environ.get('BP3M_COPY_STREAM', '1') != '0':
            # 12-20 ps3cs (user OK): the d4k copy is built chunk by chunk (bp3m/gaia_copy_stream.py; same file and sidecar;
            # gaia_d4k.py unchanged).  BP3M_COPY_STREAM=0: the whole-table build_copy.
            from bp3m import gaia_copy_stream as _gcs
            _gcs.install()
        _gm_set_files([_d4k.build_copy(p) for p in gaia_csv_paths])
        from bp3m import gaia_store as _gstore
        if _gstore.enabled():
            # 12-16 store3 (BP3M_GAIA_STORE=1): records + tiles of this run's Gaia tables in the shared store (X: every cone the
            # cross-match reads; C: this run's d4k copies).  A NEW field registers its tables here (built above from local files only).
            from bp3m.gaia_store_build import ensure_field as _gs_ensure
            if os.environ.get('BP3M_STORE_STREAM_REGISTER', '1') != '0':
                # 12-18 ps3s: records registered chunk by chunk (bp3m/gaia_store_stream.py; same record; gaia_store_build.py and
                # so the store key unchanged).  BP3M_STORE_STREAM_REGISTER=0: the whole-table registration.
                from bp3m import gaia_store_stream as _gss
                _gss.install()
            _gs_ensure(field, X=sorted(_gaia_dir.glob('*_gaia.csv')), C=[Path(p) for p in _gaia_override()])
    if _gm_cur().zp == 'tpb' and not _gaia_override():
        # 12-02 (user): Gaia DR4 parallax = published - tentative_parallax_bias, through the same corrected-copy override as L21
        from bp3m.gaia_zp import build_copy_tpb as _tpb_build
        for p in gaia_csv_paths:
            from bp3m.gaia_release import check_stamp as _gr_chk
            _gr_chk(p, 'field Gaia table')
        _gm_set_files([_tpb_build(p) for p in gaia_csv_paths])
    _gm_check_zp()
    if _gaia_override():
        gaia_csv_paths = [Path(p) for p in _gaia_override()]
        print(f"  Gaia catalogue: override {[p.name for p in gaia_csv_paths]} (canonical sidecar left unchanged)")

    # For alignment etc., pass explicit list (avoids stale-file glob)
    # Single-pointing: pass the one path; multi-pointing: pass the list.
    gaia_csv_path: Path | list | None = (
        gaia_csv_paths[0] if len(gaia_csv_paths) == 1
        else gaia_csv_paths if gaia_csv_paths
        else None
    )

    # ── Step 1b: QSO anchor vetting (one run per pointing) ───────────────────
    from bp3m.pipeline.qso_vetting import qso_anchors_path as _qap
    _qso_anchors_csvs: list[Path] = []
    _any_qso_new = False
    from bp3m.gaia_model import model_copy as _gm_model_copy, model_anchor_files as _gm_model_anchors, \
        check_anchor_files as _gm_check_anchors
    _gm_mc = _gm_model_copy()        # pop_fit model copy: its own anchors file is used, never a canonical re-vetting
    for _ra_i, _dec_i, _sw_i, _sh_i in ([] if _gm_mc else args.pointings):
        _qso_csv_i = _qap(_gaia_dir, field, _ra_i, _dec_i, _sw_i, _sh_i)
        if not args.no_qso_anchors and not _qso_csv_i.exists():
            if not _any_qso_new:
                from bp3m.pipeline.qso_vetting import vet_qso_candidates
                print("\n" + "─"*50)
                print("Step 1b: QSO anchor vetting")
                print("─"*50)
                _any_qso_new = True
            try:
                vet_qso_candidates(
                    field_name=field, output_dir=output_dir,
                    ra=_ra_i, dec=_dec_i,
                    search_width=_sw_i, search_height=_sh_i,
                    lib_dir=Path(args.lib_dir) if args.lib_dir else None,
                )
            except Exception as _qe:
                print(f"  WARNING: QSO vetting failed — {_qe}")
        if _qso_csv_i.exists():
            _qso_anchors_csvs.append(_qso_csv_i)
    if not _any_qso_new and _qso_anchors_csvs:
        print(f"\n  [Step 1b] QSO anchors already cached "
              f"({len(_qso_anchors_csvs)} pointing(s))")

    # Alignment accepts a single CSV or a list
    _qso_anchors_csv: Path | list | None = (
        _qso_anchors_csvs[0] if len(_qso_anchors_csvs) == 1
        else _qso_anchors_csvs if _qso_anchors_csvs
        else None
    )
    if getattr(args, 'qso_anchors_csv', None):
        _missing_q = [p for p in args.qso_anchors_csv if not Path(p).exists()]
        if _missing_q:
            raise SystemExit(f'--qso_anchors_csv: missing {_missing_q}')
        _qso_anchors_csv = [Path(p) for p in args.qso_anchors_csv]
        _qso_anchors_csv = _qso_anchors_csv[0] if len(_qso_anchors_csv) == 1 else _qso_anchors_csv
        print(f'  QSO anchors: explicit {args.qso_anchors_csv}')
    if _gm_mc and not args.no_qso_anchors:
        if getattr(args, 'qso_anchors_csv', None):
            _gm_check_anchors(args.qso_anchors_csv)
        _qa = _gm_model_anchors()
        _qso_anchors_csv = _qa[0] if len(_qa) == 1 else _qa
        print(f'  QSO anchors: model copy {_gm_mc} -> {[p.name for p in _qa]}')
    # Helper: True when the qso anchors value is non-empty (Path or non-empty list)
    def _qso_exists(v):
        if v is None:
            return False
        if isinstance(v, list):
            return len(v) > 0
        return v.exists()

    # ── Step 1c: Download DELVE catalogue (one query per pointing) ──────────
    delve_csv_path: "Path | None" = None
    if args.use_delve and not args.skip_download:
        from bp3m.pipeline.download_delve import download_delve as _dl_delve
        print("\n" + "─"*50)
        print("Step 1c: DELVE proper-motion catalogue")
        print("─"*50)
        _delve_frames = []
        for _pi, (_ra_i, _dec_i, _sw_i, _sh_i) in enumerate(args.pointings):
            _ddf = _dl_delve(
                ra=_ra_i, dec=_dec_i,
                search_width=_sw_i, search_height=_sh_i,
                output_dir=output_dir, field_name=field,
                delve_dir=args.delve_dir,
                force_redownload=args.force_redownload_delve,
            )
            if _ddf is not None:
                _delve_frames.append(_ddf)
        if _delve_frames:
            # point downstream steps at the first (or only) DELVE CSV
            from bp3m.pipeline.download_delve import _cache_stem as _dlve_stem
            _delve_dir_out = output_dir / field / "DELVE"
            _delve_csvs = sorted(_delve_dir_out.glob("*_delve.csv"))
            if _delve_csvs:
                delve_csv_path = _delve_csvs[0]
        else:
            print("  No DELVE tiles found for this field — DELVE steps disabled.")
    elif args.use_delve:
        # skip_download path: find any existing DELVE CSV
        _delve_dir_out = output_dir / field / "DELVE"
        _delve_csvs = sorted(_delve_dir_out.glob("*_delve.csv")) if _delve_dir_out.exists() else []
        if _delve_csvs:
            delve_csv_path = _delve_csvs[0]

    # ── Step 2: Download HST ─────────────────────────────────────────────────
    if not args.skip_download and _USE_HST:
        from bp3m.pipeline.download_hst import download_hst_images
        # Load Gaia catalog for footprint star counts if not already in memory
        if gaia_df is None and gaia_csv_paths:
            from bp3m.pipeline.explore_utils import load_gaia_catalog
            _frames = []
            for _gp in gaia_csv_paths:
                try:
                    _frames.append(load_gaia_catalog(_gp))
                except Exception:
                    pass
            if _frames:
                import pandas as _pd_g2
                gaia_df = (_pd_g2.concat(_frames, ignore_index=True)
                           .drop_duplicates('source_id').reset_index(drop=True)
                           if len(_frames) > 1 else _frames[0])
        if gaia_df is None:
            # Last-resort fallback: glob any Gaia CSV
            _candidates = sorted(_gaia_dir.glob("*_gaia.csv"))
            if _candidates:
                from bp3m.pipeline.explore_utils import load_gaia_catalog
                gaia_df = load_gaia_catalog(_candidates[0])
        _extra_pt = args.pointings[1:] if len(args.pointings) > 1 else None
        # One MAST search + download per telescope, each into {field}/{TEL}/ with its
        # own obs table and manifest (per-telescope exposure-time limits and product).
        _tel_opts = {
            'HST':  dict(im_type=args.hst_im_type,  t_exptime_min=args.hst_exptime_min,
                         t_exptime_max=args.hst_exptime_max),
            'JWST': dict(im_type=args.jwst_im_type, t_exptime_min=args.jwst_exptime_min,
                         t_exptime_max=args.jwst_exptime_max),
        }
        for _tel in args.image_telescopes:
            download_hst_images(
                ra=args.ra, dec=args.dec,
                search_width=args.search_width, search_height=args.search_height,
                output_dir=output_dir, field_name=field,
                hst_filters=args.hst_filters,
                time_baseline_days=args.time_baseline,
                obs_date_min=args.obs_date_min,
                obs_date_max=args.obs_date_max,
                telescope=_tel,
                instruments=args.instruments,
                lib_dir=Path(args.lib_dir),
                gaia_df=gaia_df,
                field_ids=_parse_field_ids(args.field_ids),
                quiet=args.quiet,
                force_redownload=args.force_redownload_hst,
                mast_refresh_days=args.mast_refresh_days,
                skip_mast_download=args.skip_mast_download,
                n_processes=args.n_processes,
                extra_pointings=_extra_pt,
                delve_csv_path=delve_csv_path if _tel == 'HST' else None,
                include_recent=args.include_proprietary,
                target_name=args.target_name,
                **_tel_opts[_tel],
            )

    # Image product suffix per telescope (Steps 3+ read the images by this suffix)
    _im_type_of = {'HST': args.hst_im_type, 'JWST': args.jwst_im_type}
    _im_type_first = _im_type_of[args.telescope]
    # Positional systematics floor per telescope, in each detector's own pixels
    # d4k-jwst merge: a per-telescope dict only when the field has JWST images (HST-only runs pass the float, as before);
    # the JWST floor defaults to the HST one (--bp3m_pos_err_floor)
    if args.jwst_pos_err_floor is None:
        args.jwst_pos_err_floor = args.bp3m_pos_err_floor
    _pos_err_floor_by_tel = ({'HST': args.bp3m_pos_err_floor, 'JWST': args.jwst_pos_err_floor}
                             if (output_dir / field / 'JWST' / 'mastDownload' / 'JWST').is_dir() else args.bp3m_pos_err_floor)

    # 12-16 ramfix2: the Step 1 Gaia table is used only by Step 2 (footprint star counts); with BP3M_RAMFIX=1 it is released
    # here instead of being held for the whole run (no later use; outputs unchanged)
    if os.environ.get('BP3M_RAMFIX') == '1':
        gaia_df = None; _gdf_i = None; _frames = None
        import gc as _gc_s2
        _gc_s2.collect()

    # Read manifest of selected obsids written by step 2 (persists across runs)
    import json as _json
    _hst_dir = output_dir / field / args.telescope.upper()
    _manifest = _hst_dir / f"{field}_selected_obsids.json"
    _failed_manifest = _hst_dir / f"{field}_failed_obsids.json"
    _selected_obsids: list[str] | None = None
    if _manifest.exists():
        try:
            _selected_obsids = _json.loads(_manifest.read_text())
        except Exception:
            pass
    # If the failed manifest doesn't exist yet (e.g. step 2 was skipped on this
    # run and the failed-obs check has never been written), scan on-disk FLC
    # files now so downstream steps never accidentally process bad images.
    if not _failed_manifest.exists() and _manifest.exists() and _selected_obsids:
        from bp3m.pipeline.download_hst import _check_exptime as _cet
        _mast_root = _hst_dir / "mastDownload" / args.telescope.upper()
        _scanned_failed: dict[str, str] = {}
        for _oid in list(_selected_obsids):
            _flc = _mast_root / _oid / f"{_oid}_{_im_type_first.lstrip('_')}.fits"
            if _flc.exists():
                _reason = _cet(_flc, args.telescope)
                if _reason:
                    _scanned_failed[_oid] = _reason
        if _scanned_failed:
            # Remove from selected list and write both manifests
            _selected_obsids = [o for o in _selected_obsids if o not in _scanned_failed]
            _manifest.write_text(_json.dumps(_selected_obsids, indent=2))
            _failed_manifest.write_text(_json.dumps(dict(sorted(_scanned_failed.items())), indent=2))   # 12-25: sorted (audit review 83)

    if _failed_manifest.exists():
        try:
            _failed = _json.loads(_failed_manifest.read_text())
            if _failed:
                print(f"\nNOTE: {len(_failed)} image(s) are failed observations and will be "
                      f"skipped in all pipeline steps:")
                for _oid, _reason in sorted(_failed.items()):
                    print(f"  {_oid}: {_reason}")
        except Exception:
            pass

    # --include_proprietary: add valid local FLCs that the MAST selection does not list
    # (hand-downloaded / exclusive-access data), user 2026-10-01.
    if getattr(args, 'include_proprietary', False):
        from bp3m.pipeline.download_hst import _check_exptime as _cet2
        _mast_root2 = _hst_dir / "mastDownload" / args.telescope.upper()
        _failed_set = set()
        if _failed_manifest.exists():
            try:
                _failed_set = set(_json.loads(_failed_manifest.read_text()))
            except Exception:
                pass
        _sel = list(_selected_obsids or [])
        _added = []
        for _d in sorted(_mast_root2.glob('*')) if _mast_root2.exists() else []:
            _flc = _d / f"{_d.name}_{_im_type_first.lstrip('_')}.fits"
            if _d.name in _sel or _d.name in _failed_set or not _flc.exists():
                continue
            if _cet2(_flc, args.telescope):
                continue
            _sel.append(_d.name); _added.append(_d.name)
        if _added:
            _selected_obsids = _sel
            _manifest.write_text(_json.dumps(_selected_obsids, indent=2))
            print(f"\n--include_proprietary: added {len(_added)} local image(s) not in the MAST selection: "
                  + ', '.join(_added))

    # ── Check that we have images before continuing ───────────────────────────
    if _USE_HST and _selected_obsids is not None and len(_selected_obsids) == 0:
        print("\nNo HST images available to process. Check your search "
              "parameters (filters, instruments, search radius, dates).")
        return

    # ── Resolve active image set for steps 3 onwards ─────────────────────────
    # --bp3m_images restricts ALL downstream steps (PSF, cross-match, BP3M),
    # not just the alignment step.  Resolve it now so every step uses the same
    # filtered list.  _selected_obsids is the full set from the download
    # manifest; _bp3m_images is the (possibly narrower) working set.
    _bp3m_images = args.bp3m_images
    if _bp3m_images is None and not args.bp3m_all_images and _selected_obsids is not None:
        _bp3m_images = _selected_obsids
        # joint runs: the working set is the union of every telescope's Step-2 manifest
        for _tel in args.image_telescopes[1:]:
            _m_tel = output_dir / field / _tel / f"{field}_selected_obsids.json"
            try:
                _extra = _json.loads(_m_tel.read_text()) if _m_tel.exists() else []
            except Exception as _e_sel:          # 12-27 (audit review 237 item 3): never silent: an unreadable file is not a missing one
                print(f"  WARNING: selection file of {_tel} could not be read ({_m_tel}): {type(_e_sel).__name__}: {_e_sel}"); _extra = []
            if not _m_tel.exists():
                print(f"  WARNING: no selection file of {_tel} ({_m_tel}): no {_tel} image joins the working set")
            _bp3m_images = list(_bp3m_images) + [o for o in _extra if o not in set(_bp3m_images)]
    # An explicit --bp3m_images list must never resurrect a FAILED observation (2026-10-07: an And XVII
    # footprint subset carried four EXPTIME=0 'EXCESSIVE DOWNTIME' ACS exposures past the Step-2 filter and
    # pypass fitted them).  Drop anything listed in any telescope's failed-observation manifest.
    if args.bp3m_images is not None and _bp3m_images:
        _failed_all: dict = {}
        for _tel in args.image_telescopes:
            _fm = output_dir / field / _tel / f"{field}_failed_obsids.json"
            try:
                _fj = _json.loads(_fm.read_text()) if _fm.exists() else {}
                _failed_all.update(_fj if isinstance(_fj, dict) else {o: 'failed' for o in _fj})
            except Exception:
                pass
        _drop = [o for o in _bp3m_images if o in _failed_all]
        if _drop:
            print(f"\nWARNING: --bp3m_images lists {len(_drop)} failed observation(s); dropped from the working set:")
            for _o in _drop:
                print(f"    {_o}: {_failed_all[_o]}")
            _bp3m_images = [o for o in _bp3m_images if o not in _failed_all]
    # _restrict is what we pass as restrict_to_obsids to every step from 3 on.
    _restrict = _bp3m_images  # may be None (→ process all on-disk images)
    if not _USE_HST:                 # 11-24 ev16 telescope mode: no HST image selection reaches any step (the HST manifest is ignored)
        _bp3m_images = None; _restrict = None; _selected_obsids = None

    # ── Filter by --restrict_instdet for steps 3 onwards ─────────────────────
    # BP3M does its own instdet filtering from image metadata, but steps 3/4
    # only know about obsids — so narrow _restrict here using the cached MAST
    # obs table (data_products CSV joined with obs CSV).  Falls back to reading
    # FITS headers if the CSVs aren't present.
    if args.restrict_instdet and _restrict is not None:
        import pandas as _pd
        _keep_id = {s.upper().replace('/', '') for s in args.restrict_instdet}

        def _instdet_key(name: str) -> str:
            return name.upper().replace('/', '')

        _obsid_to_instdet: dict[str, str] = {}
        _dp_csv = _hst_dir / f"{field}_data_products.csv"
        _obs_csv = _hst_dir / f"{field}_obs.csv"
        if _dp_csv.exists() and _obs_csv.exists():
            try:
                _dp  = _pd.read_csv(str(_dp_csv))
                _obs = _pd.read_csv(str(_obs_csv))
                _flc = _dp[_dp['productFilename'].str.endswith('_flc.fits', na=False)
                           | _dp['productFilename'].str.endswith('_flt.fits', na=False)]
                _merged = _flc.merge(
                    _obs[['obsid', 'instrument_name']],
                    left_on='parent_obsid', right_on='obsid', how='left')
                for _, _row in _merged.iterrows():
                    _oid = str(_row['obs_id'])
                    _inst = str(_row.get('instrument_name', ''))
                    if _inst and _inst != 'nan':
                        _obsid_to_instdet[_oid] = _instdet_key(_inst)
            except Exception as _e:
                print(f"  WARNING: could not read MAST CSVs for instdet filter: {_e}")
        if not _obsid_to_instdet:
            # Fallback: read FITS headers.
            _mast_root = _hst_dir / "mastDownload" / args.telescope.upper()
            _im_suffix = _im_type_first.lstrip('_') + '.fits'
            for _oid in _restrict:
                _flc_path = _mast_root / _oid / f"{_oid}_{_im_suffix}"
                if _flc_path.exists():
                    try:
                        from astropy.io import fits as _fits_hdr
                        with _fits_hdr.open(str(_flc_path)) as _h:
                            _inst = _h[0].header.get('INSTRUME', '').strip()
                            _det  = _h[0].header.get('DETECTOR', '').strip()
                        _obsid_to_instdet[_oid] = (_inst + _det).upper()
                    except Exception:
                        pass

        if _obsid_to_instdet:
            _before = len(_restrict)
            _restrict = [o for o in _restrict
                         if _obsid_to_instdet.get(o, '') in _keep_id]
            _bp3m_images = _restrict
            print(f"  --restrict_instdet {args.restrict_instdet}: "
                  f"{_before} → {len(_restrict)} images")
        else:
            print("  WARNING: --restrict_instdet specified but could not determine "
                  "instrument for any obsid — skipping filter for steps 3/4.")

    # ── Step 2b: Gaia field modes (--gaia_field_modes; needs the images for their footprints) ──────────────
    def _fm_image_files():
        # 10-29 (user): the working HST / JWST images whose footprints select the Gaia sources that get field modes
        import glob as _glob
        _imgs = []
        for _tel, _pat in (('HST', '_fl[ct].fits'), ('JWST', '_cal.fits')):
            for _d in sorted(_glob.glob(str(output_dir / field / _tel / 'mastDownload' / _tel / '*'))):
                _n = Path(_d).name
                # 12-15 seeded retry: BP3M_FIELD_MODES_IMAGES=selected -> the footprints of the production image set
                # (the download selection), not the --bp3m_images subset, so the cached production modes file is reused
                _fm_set = (_selected_obsids if os.environ.get('BP3M_FIELD_MODES_IMAGES') == 'selected' else _restrict)
                if _fm_set is not None and _n not in set(_fm_set):
                    continue
                _f = sorted(_glob.glob(f'{_d}/{_n}{_pat}'))
                if _f:
                    _imgs.append(_f[0])
        if not _imgs and _USE_HST:
            raise SystemExit('--gaia_field_modes: no working images found for their footprints')
        return _imgs

    def _fm_half_diag(_cen):
        # 11-02: the field Gaia extent (half-diagonal about _cen, deg) that the footprint selection needs to drop stray footprints
        # (b0ad81f).  Max over pointings of centre offset + box half-diagonal.
        from astropy.coordinates import SkyCoord as _SC
        import astropy.units as _u
        _c0 = _SC(_cen[0] * _u.deg, _cen[1] * _u.deg)
        return max(float(_c0.separation(_SC(p[0] * _u.deg, p[1] * _u.deg)).deg) + 0.5 * float(np.hypot(p[2], p[3])) for p in args.pointings)

    if getattr(args, 'gaia_field_modes', False) and _gm_cur().is_d4k:
        # 12-09: the d4k correlated field term (large kernel + curl PM field) as field modes on every d4k row of the copies in use
        from dataclasses import replace as _dc_replace
        from bp3m.gaia_model import set_current as _gm_setc
        _cen = (float(np.mean([p[0] for p in args.pointings])), float(np.mean([p[1] for p in args.pointings])))
        # the tables = the run catalogue's (the d4k copies + the Euclid focal-plane list as d4k copies, bp3m.pipeline.telescopes.gaia_tables):
        # (FieldModes.align hard-errors on a solver source with a PM missing from the file).  12-13: with HST / JWST images only the
        # d4k rows inside the image footprints + --gaia_modes_pad_arcsec get modes (the v3 10-29 rule; the full-cone file of
        # smc_gc-ngc_0265 was 13 GB, loaded by every indv worker); without images (Gaia + Euclid / ground) every d4k row, as before.
        from bp3m.pipeline.telescopes import gaia_tables as _tel_tables
        # 12-18 ps3x (user-approved): finer inducing-grid steps after the existing ones (GD1 3-pointing failed at 1/12: err 2.3e-3,
        # 235 points).  Set here, not in gaia_d4k.py, so the Gaia store key (code_sha256 of gaia_d4k.py) is unchanged.  The steps are
        # tried in order and the first passing one is used, so every field that passed before gets the same file; MAX_INDUCING caps.
        _GR_EXTRA = (1 / 16, 1 / 24, 1 / 32)
        if tuple(_d4k.GRID_REFINE[-len(_GR_EXTRA):]) != _GR_EXTRA:
            _d4k.GRID_REFINE = tuple(_d4k.GRID_REFINE) + _GR_EXTRA
        _fm_imgs = _fm_image_files() if _USE_HST else None
        _exp0 = os.environ.get('BP3M_EXPECT_FIELD_MODES')
        if _exp0:
            # 12-18 ps3x (user-approved): the seeded retry REUSES the field's production modes file as is (1004 / 1067 intent); the
            # file must exist next to the d4k copies, verify (sha256 of its json), carry the loaded package and the current copies
            # (md5) and centre.  No modes are built; any mismatch is a hard error.
            _cps = [Path(os.path.abspath(p)) for p in _tel_tables(output_dir, field, [Path(p) for p in _gaia_override()])]
            _modes = _cps[0].parent / _exp0
            _mj = Path(str(_modes) + '.json')
            if not (_modes.is_file() and _mj.is_file()):
                raise SystemExit(f'BP3M_EXPECT_FIELD_MODES: production modes file {_modes} (or its json) missing')
            import json as _json_x
            _mm = _json_x.loads(_mj.read_text())
            _pk = _d4k.load()
            if _mm.get('sha256') != _d4k._sha(_modes):
                raise SystemExit(f'BP3M_EXPECT_FIELD_MODES: {_modes.name} sha256 differs from its json')
            if (_mm.get('d4k_package') or {}).get('manifest_sha256') != _pk.manifest_sha256:
                raise SystemExit(f'BP3M_EXPECT_FIELD_MODES: {_modes.name} built with another d4k package')
            if sorted(_mm.get('copies_md5') or []) != sorted(_d4k._md5(p) for p in _cps):
                raise SystemExit(f'BP3M_EXPECT_FIELD_MODES: {_modes.name} built from other d4k copies than this run uses')
            if [round(float(c), 6) for c in (_mm.get('centre') or [])] != [round(float(c), 6) for c in _cen]:
                raise SystemExit(f'BP3M_EXPECT_FIELD_MODES: {_modes.name} centre {_mm.get("centre")} != {_cen}')
            print(f'  BP3M_EXPECT_FIELD_MODES: reusing the production modes file {_modes.name} '
                  f'({_mm.get("n_sources")} sources, footprint key {_mm.get("footprint_key")}); not rebuilt')
        else:
            _modes = _d4k.ensure_field_modes([str(p) for p in _tel_tables(output_dir, field, [Path(p) for p in _gaia_override()])], _cen,
                                         image_files=_fm_imgs or None, half_diag_deg=(_fm_half_diag(_cen) if _fm_imgs else None),
                                         pad_arcsec=args.gaia_modes_pad_arcsec)
        _exp = os.environ.get('BP3M_EXPECT_FIELD_MODES')
        if _exp and Path(_modes).name != _exp:      # 12-15 seeded retry: must reuse the production modes file
            raise SystemExit(f'BP3M_EXPECT_FIELD_MODES: field modes {Path(_modes).name} != production {_exp}')
        _gm_setc(_dc_replace(_gm_cur(), floor='modes', modes=str(Path(_modes).resolve())))
        print(f'  Gaia field modes (d4k field_cov): {Path(_modes).name} -> model {_gm_cur().spec}')
    elif getattr(args, 'gaia_field_modes', False):
        # 10-29 (user): modes only for the Gaia sources inside the working images (+ padding), not the whole Gaia box: every
        # star the solver can see (saturated / unmatched ones too), small files, ~20 s per field, cached and reused
        from bp3m.gaia_modes import ensure_modes as _gc_modes
        from bp3m.gaia_model import GaiaModel as _GMod, set_current as _gm_setc
        _imgs = _fm_image_files()
        _fm_csvs, _fm_copies = [_gaia_csv_path_for(*p) for p in args.pointings], _gc_copies
        if not _USE_HST:
            # 11-30: Gaia + Euclid / ground (no HST images): modes for EVERY Gaia source of the field tables ('full-table'
            # footprint key); FieldModes.align still hard-errors if a solver source with a PM is missing from the file.
            # 12-01: the tables = the telescope-mode catalogue's (run copies + Euclid focal-plane list), not the pointing table alone
            from bp3m.pipeline.telescopes import gaia_mode_tables as _tel_mode_tables
            _imgs = None
            _fm_csvs, _fm_copies = _tel_mode_tables(output_dir, field, _gc_copies)
            print(f'  Gaia field modes, telescopes {args.telescopes}: no HST footprints -> full-table modes on {len(_fm_csvs)} Gaia table(s) '
                  f'(the telescope-mode catalogue tables): {[p.name for p in _fm_csvs]}')
        _cen = (float(np.mean([p[0] for p in args.pointings])), float(np.mean([p[1] for p in args.pointings])))
        _hd = _fm_half_diag(_cen)        # 11-02: None here made every --gaia_field_modes run with images fail (TypeError)
        _modes = _gc_modes(_fm_csvs, _fm_copies, _cen, _hd, args.gaia_corrected,
                           lib_dir=args.lib_dir, image_files=_imgs, pad_arcsec=args.gaia_modes_pad_arcsec)
        if getattr(args, 'gaia_popfit_export', None):
            # 11-07 (handoff M1-M6): the MASKED Gaia-only fit's export as the modes file (+ joint mu prior for the pop-fit stage)
            from bp3m.gaia_popfit_prior import ensure_masked_export_modes as _pf_masked
            _modes = _pf_masked(_modes, _fm_csvs, args.gaia_popfit_export, args.gaia_corrected,
                                inflate=args.gaia_popfit_inflate, terms=args.gaia_popfit_terms)
        if getattr(args, 'gaia_popfit_prior', None):
            # 11-07 (user): the Gaia-only pop_fit posterior (GP field, 6p offset, trends) as the modes file instead of the QSO-only conditioning
            from bp3m.gaia_popfit_prior import ensure_popfit_modes as _pf_modes
            _modes = _pf_modes(_modes, _fm_csvs, args.gaia_popfit_prior, args.gaia_popfit_key,
                               args.gaia_popfit_gp_inputs, args.gaia_corrected, inflate=args.gaia_popfit_inflate, terms=args.gaia_popfit_terms)
        _m0 = _gm_cur()
        from dataclasses import replace as _dc_replace          # 12-09: keep every other field (release, inflate) of the model
        _gm_setc(_dc_replace(_m0, cov=_m0.cov, floor='modes', modes=str(Path(_modes).resolve())))   # absolute: later stages may run elsewhere
        print(f'  Gaia field modes ({len(_imgs) if _imgs else "full table"}{" images" if _imgs else ""}): {Path(_modes).name} -> model {_gm_cur().spec}')
    from bp3m.gaia_model import require_field_modes as _gm_require_modes
    print(f'  Gaia field modes requirement: {_gm_require_modes("bp3m_run")}')     # 11-30 (user): hard error if missing
    # 12-17 modes fix: a forkserver started before this point (Step 1 in-run Gaia store tile builds) holds the environment of
    # that moment, without the field-modes model; stop it so every later pool (cross-match, loader, indv) starts from now on.
    # 12-27 (audit review 219): the cross-match key holds the Gaia model's floor (none -> modes above), so the key selected at
    # the start is not the run's key on d4k with field modes.  run_cross_match selects it again itself; a --skip_crossmatch run
    # does not get there and looked under the early key (every image 'none': a hard stop).  Select it again here, before any
    # pool of Step 3 / 4 starts (workers inherit the environment).  Unchanged model (DR3, no modes): the same bytes.
    if not getattr(args, 'legacy_match_files', False):
        _mf_select_run_key(args, 'final Gaia model, Step 2b')
    from bp3m.forkserver_env import restart_if_running as _fs_restart
    _fs_restart('the Gaia model was final (Step 2b)')

    # ── Step 3: PSF fitting ───────────────────────────────────────────────────
    # One pass per telescope (same pypass engine; JWST io layer in pypass.io).  The
    # first telescope uses the resolved working set; any further telescope its own
    # Step-2 manifest.
    def _manifest_obsids(_tel: str):
        _m = output_dir / field / _tel / f"{field}_selected_obsids.json"
        try:
            return _json.loads(_m.read_text()) if _m.exists() else None
        except Exception:
            return None

    if not args.skip_psf:
        from bp3m.pipeline.psf_fitting import run_psf_fitting
        for _tel in args.image_telescopes:
            run_psf_fitting(
                output_dir=output_dir, field_name=field,
                lib_dir=Path(args.lib_dir),
                telescope=_tel,
                im_type=_im_type_of[_tel],
                n_processes=args.n_processes_psf,
                verbose=not args.quiet,
                force_refit=args.force_refit_psf,
                clean_psf=args.clean_psf,
                apply_psf_delta=args.apply_psf_delta,
                n_psf_iter=args.n_psf_iter,
                parallel=not args.single_image,
                fmin=args.fmin, fmin_thresh=args.fmin_thresh, mag_st_max=args.mag_st_max, hmin=args.hmin,
                n_passes=args.n_passes, n_discovery_passes=args.n_discovery_passes,
                max_iter_fit=args.psf_max_iter,
                sat_threshold=args.sat_threshold, conc_limit=args.conc_limit,
                restrict_to_obsids=_restrict if _tel == args.telescope else _manifest_obsids(_tel),
            )

    elif _USE_HST and _restrict is not None:
        # 12-16 guard (user): with --skip_psf a selected image whose FLC is on disk but has no catalogue (e.g. an FLC re-downloaded
        # after a size mismatch) would silently never be cross-matched or fitted -- hard error, run without --skip_psf
        _sfx = args.hst_im_type + '_catalog.fits'
        _nocat = [o for o in _restrict
                  if (_hst_dir / 'mastDownload' / args.telescope.upper() / o / f'{o}{args.hst_im_type}.fits').exists()
                  and not (_hst_dir / 'mastDownload' / args.telescope.upper() / o / f'{o}{_sfx}').exists()]
        if _nocat:
            raise SystemExit(f'--skip_psf: {len(_nocat)} selected image(s) have no PSF catalogue ({", ".join(_nocat[:8])}'
                             f'{" ..." if len(_nocat) > 8 else ""}); run without --skip_psf so they are fitted')

    if args.reclassify_stars:
        from bp3m.pipeline.psf_fitting import reclassify_psf_catalogs
        reclassify_psf_catalogs(
            output_dir=output_dir, field_name=field,
            telescope=args.telescope,
            im_type=args.hst_im_type,
            conc_limit=args.conc_limit,
            restrict_to_obsids=_restrict,
            lib_dir=Path(args.lib_dir) if args.lib_dir else None,
            n_processes=args.n_processes,
            parallel=not args.single_image,
        )

    if args.remeasure_psf_perturbation:
        from bp3m.pipeline.psf_fitting import remeasure_psf_perturbation
        remeasure_psf_perturbation(
            output_dir=output_dir, field_name=field,
            lib_dir=Path(args.lib_dir),
            telescope=args.telescope,
            im_type=args.hst_im_type,
            restrict_to_obsids=_restrict,
            verbose=not args.quiet,
        )

    # ── Step 4: Cross-matching ────────────────────────────────────────────────
    # One pass per telescope.  The learned GDC correction model is HST-only: JWST
    # images are matched on their Anderson GDC positions alone.
    if not args.skip_crossmatch:
        from bp3m.pipeline.cross_match import run_cross_match
        for _tel in args.image_telescopes:
            run_cross_match(
                pos_corr_model=args.pos_corr_model if _tel == 'HST' else None,
                output_dir=output_dir, field_name=field,
                telescope=_tel,
                im_type=_im_type_of[_tel],
                n_processes=args.n_processes,
                hst_pix_floor=args.cross_match_pix_floor,
                min_matches=args.min_matches,
                max_mag_diff=args.max_mag_diff,
                scale_sweep=args.scale_sweep,
                discovery_max_offset=args.discovery_max_offset,
                use_resid_floor=args.auto_resid_floor,
                force_rematch=args.force_rematch,
                restrict_to_obsids=_restrict if _tel == args.telescope else _manifest_obsids(_tel),
                lib_dir=Path(args.lib_dir) if args.lib_dir else None,
                run_qso_vetting=False,
                force_validate=getattr(args, 'force_validate', False),
                group_pass=not getattr(args, 'no_xmatch_group_pass', False),
                force_group_pass=getattr(args, 'force_xmatch_group_pass', False),
                prior_sigma_rot_deg=args.prior_sigma_rot_deg,
                prior_sigma_scale=args.prior_sigma_scale,
                prior_sigma_skew=args.prior_sigma_skew,
                init_resid_max=args.xmatch_init_resid_max,
            )

    # ── 11-28 (A1 A/B finding): --skip_crossmatch reuses the existing matches -- compare their cross-match settings with
    # the ones this run would use (per image; recorded in run_config, loud WARNING; NOT an error: reusing matches is a
    # legitimate test recipe) ────────────────────────────────────────────────────────────────────────────────────────
    _xm_audit = None
    if args.skip_crossmatch and _USE_HST and not args.skip_alignment and args.legacy_match_files:
        from bp3m.pipeline.cross_match import xmatch_params as _xm_params, skip_crossmatch_audit as _xm_audit_fn
        _xm_pm = _xm_params(
            hst_pix_floor=args.cross_match_pix_floor, min_matches=args.min_matches, max_mag_diff=args.max_mag_diff,
            scale_sweep=args.scale_sweep, discovery_max_offset=args.discovery_max_offset,
            use_resid_floor=args.auto_resid_floor, prior_sigma_rot_deg=args.prior_sigma_rot_deg,
            prior_sigma_scale=args.prior_sigma_scale, prior_sigma_skew=args.prior_sigma_skew,
            init_resid_max=args.xmatch_init_resid_max, pos_corr_model=args.pos_corr_model, verbose=False)[0]
        _xm_audit = _xm_audit_fn(output_dir, field, _xm_pm, restrict_to_obsids=_restrict,
                                 telescope=args.telescope, im_type=args.hst_im_type)

    # ── 11-29 (decision 9): every image this run uses must have cross-match files of the run's key; decide which
    # field-level validation products (cross_match_catalog / magnitude_zp_offsets) belong to them ──────────────────
    if _USE_HST and not args.legacy_match_files:
        _mf_resolve_run(output_dir, field, _restrict, args)

    # ── Step 4d: CFHT/UNIONS cross-matching (optional) ───────────────────────
    if args.use_cfht and not args.skip_crossmatch:
        from bp3m.pipeline.cross_match_cfht import run_cross_match_cfht
        run_cross_match_cfht(
            output_dir=output_dir, field_name=field,
            cfht_dir=args.cfht_dir,
            pointings=args.pointings,
            gaia_csv=gaia_csv_path,
            force=args.force_rematch if hasattr(args, 'force_rematch')
            else False)

    # ── Step 4e: LSST store + cross-matching (optional) ──────────────────────
    if getattr(args, 'use_lsst', False) and not args.skip_crossmatch:
        from bp3m.pipeline.lsst_store import build_lsst_store
        from bp3m.pipeline.ground_stores import LSSTStore
        from bp3m.pipeline.cross_match_ground import run_cross_match_ground
        _lroot = build_lsst_store(output_dir, field, lsst_dir=args.lsst_dir,
                                  bands=args.lsst_bands,
                                  gaia_timeout=getattr(args, 'gaia_timeout', 600))
        if _lroot is not None:
            import json as _json_l
            _sel = _json_l.loads((Path(_lroot) / 'lsst_selection.json').read_text())
            _ra0, _dec0, _sw0, _sh0 = args.pointings[0]
            run_cross_match_ground(
                LSSTStore(_lroot), output_dir=output_dir, field_name=field,
                ra=_ra0, dec=_dec0, radius_deg=max(_sw0, _sh0),
                gaia_csv=gaia_csv_path,
                force=args.force_rematch if hasattr(args, 'force_rematch') else False,
                store_key=f"{_sel.get('n_detectors')}det/{_sel.get('built')}")

    # ── Step 4f: Euclid DR1 VIS prep + cross-matching (optional) ────────────
    if getattr(args, 'use_euclid', False) and not args.skip_crossmatch:
        from bp3m.pipeline.euclid_store import EuclidStore, prepare_field as _eu_prep
        from bp3m.pipeline.cross_match_ground import run_cross_match_ground
        print('\n' + '─' * 50 + '\nStep 4f: Euclid DR1 VIS prep\n' + '─' * 50)
        # 11-28: the Euclid Gaia model = the run's (resolve_euclid_gaia_model: CLI / store prep.json must agree); a CALIBRATED
        # store (t13j / t14x / t14x2: files symlinked into the camera store) is used as it is, never re-prepared
        from bp3m.pipeline.euclid_store import is_calibrated_store as _eu_cal, resolve_euclid_gaia_model as _eu_gm
        _eroot0 = Path(args.euclid_dir) / 'bp3m' / field
        args.euclid_gaia_model = _eu_gm(args.euclid_gaia_model, _eroot0)
        if _eroot0.exists() and _eu_cal(_eroot0):
            print(f'  Euclid store {_eroot0} is calibrated: prep not rebuilt (Gaia model {args.euclid_gaia_model})')
            _eroot = _eroot0
        else:
            _eroot = _eu_prep(output_dir, field, euclid_dir=args.euclid_dir, gaia_model=args.euclid_gaia_model)
        _eu_units = __import__('pandas').read_csv(Path(_eroot) / 'units.csv')
        run_cross_match_ground(
            EuclidStore(_eroot, tag=getattr(args, 'euclid_tag', None)), output_dir=output_dir, field_name=field, pointings=args.pointings,
            gaia_csv=gaia_csv_path,
            force=args.force_rematch if hasattr(args, 'force_rematch') else False,
            store_key=f"{len(_eu_units)}exp/{'/'.join(map(str, sorted(_eu_units.unit)))[:200]}")

    # forced validation without a cross-match (this branch originally paired with
    # `if not args.skip_crossmatch:` above; the Step 4d insertion had re-attached it
    # to the CFHT condition — restored 2026-10-05)
    if args.skip_crossmatch and getattr(args, 'force_validate', False):
        from bp3m.pipeline.cross_match import _validate_catalog_if_needed
        print("\n" + "─"*50)
        print("Step 4: Cross-image validation (forced)")
        print("─"*50)
        _validate_catalog_if_needed(field, output_dir, force=True)

    # ── Step 4c: DELVE cross-matching (optional) ─────────────────────────────
    if delve_csv_path is not None and not args.skip_delve_crossmatch:
        from bp3m.pipeline.cross_match_delve import run_cross_match_delve
        run_cross_match_delve(
            output_dir=output_dir, field_name=field,
            delve_csv_path=delve_csv_path,
            telescope=args.telescope,
            im_type=args.hst_im_type,
            n_processes=args.n_processes,
            hst_pix_floor=args.cross_match_pix_floor,
            min_matches=args.min_matches,
            max_mag_diff=args.max_mag_diff,
            scale_sweep=args.scale_sweep,
            discovery_max_offset=args.discovery_max_offset,
            use_resid_floor=args.auto_resid_floor,
            force_rematch=args.force_rematch_delve,
            restrict_to_obsids=_restrict,
            lib_dir=Path(args.lib_dir) if args.lib_dir else None,
            prior_sigma_rot_deg=args.prior_sigma_rot_deg,
            prior_sigma_scale=args.prior_sigma_scale,
            prior_sigma_skew=args.prior_sigma_skew,
            init_resid_max=args.xmatch_init_resid_max,
        )

        # Auto-validate: cross_match_catalog.csv must be regenerated after DELVE
        # crossmatch so it includes DELVE PM columns (used by the solver for
        # Gaia+DELVE PM priors and correct trustworthiness counts).  This is
        # needed when switching from a Gaia-only run to --use_delve without
        # --force_validate.
        import pandas as _pd_tmp
        from bp3m.pipeline.cross_match import _validate_catalog_if_needed
        _cat_path = __import__('bp3m.match_files', fromlist=['path']).field_path_single(Path(output_dir) / field, 'cross_match_catalog', 'DELVE re-validation')   # 11-29: keyed; 12-27: one telescope's file or stop
        _needs_delve_validate = not _cat_path.exists()
        if not _needs_delve_validate:
            _hdr = _pd_tmp.read_csv(_cat_path, nrows=0)
            if 'delve_pmra' not in _hdr.columns:
                print("  cross_match_catalog.csv lacks DELVE columns — "
                      "re-validating to merge DELVE data...")
                _needs_delve_validate = True
        if _needs_delve_validate:
            _validate_catalog_if_needed(field, output_dir, force=True)

    # ── Step 4b: Gaia DR4 epoch astrometry (optional) ────────────────────────
    _gaia_epoch_obs_for_solver: dict | None = None

    if getattr(args, 'use_gaia_dr4_epoch', False):
        from bp3m.pipeline.download_gaia_epoch import (
            collect_matched_source_ids,
            download_epoch_astrometry,
            prepare_epoch_obs_for_solver,
            merge_epoch_solutions_into_catalog,
        )
        import glob as _glob
        import pandas as _pd
        print("\n" + "=" * 55)
        print("Step 4b: Gaia DR4 epoch astrometry")
        print("=" * 55)

        matched_sids = collect_matched_source_ids(output_dir)
        print(f"  Cross-matched sources: {len(matched_sids)}")

        # epoch cache is stored at output_dir/Gaia/epoch (without field),
        # matching the path used by run_gaia_dr4_epoch
        epoch_dir = output_dir / "Gaia" / "epoch"
        epoch_dir.mkdir(parents=True, exist_ok=True)

        epoch_data = download_epoch_astrometry(
            matched_sids,
            epoch_cache_dir=epoch_dir,
            access=args.dr4_access,
            prerelease_votable=args.dr4_prerelease_votable,
            data_release=args.dr4_data_release,
            credentials_file=args.dr4_credentials,
            n_workers=min(args.n_processes, 8) if args.n_processes > 0 else 4,
            force=args.force_rerun_dr4_epoch,
        )
        print(f"  Epoch data available: {len(epoch_data)} sources")

        if epoch_data:
            # Load the Gaia summary catalog to extract AGIS PM+parallax values.
            # Prefer the gaia_files.json sidecar (multi-pointing aware) over glob.
            _gaia_files_json_ep = _gaia_dir / f"{field}_gaia_files.json"
            if _gaia_files_json_ep.exists():
                try:
                    import json as _json_ep
                    _gaia_csvs_ep = _json_ep.loads(_gaia_files_json_ep.read_text())
                except Exception:
                    _gaia_csvs_ep = []
            else:
                _gaia_csvs_ep = sorted(_glob.glob(
                    str(_gaia_dir / "*_gaia.csv")))
            if _gaia_csvs_ep:
                _gdf_parts = [_pd.read_csv(p) for p in _gaia_csvs_ep]
                _gdf = (_pd.concat(_gdf_parts, ignore_index=True)
                        .drop_duplicates("source_id") if len(_gdf_parts) > 1
                        else _gdf_parts[0])
                _gdf["source_id"] = _gdf["source_id"].astype("int64")
                _gaia_epoch_obs_for_solver = prepare_epoch_obs_for_solver(
                    epoch_data, _gdf,
                )
                n_ep = len(_gaia_epoch_obs_for_solver)
                print(f"  Precomputed AL obs for {n_ep} sources "
                      f"(will be injected into BP3M solve)")
            else:
                print("  WARNING: no *_gaia.csv found — cannot prepare AL obs")

    # ── Step 5a: Synthetic data generation (optional) ─────────────────────────

    if args.test_synthetic:
        from bp3m.pipeline.synthetic import generate_synthetic_data, compare_synthetic_results

        # Build a unique subdirectory name so different configurations don't
        # overwrite each other (e.g. 'synthetic_only5p_seed43').
        _syn_parts = ["synthetic"]
        if args.synthetic_only_5p:
            _syn_parts.append("only5p")
        if getattr(args, 'synthetic_all_5p_gaia', False):
            _syn_parts.append("all5pgaia")
        _true_pm = getattr(args, 'synthetic_true_pm', None)
        _true_plx = getattr(args, 'synthetic_true_parallax', None)
        if _true_pm is not None:
            _syn_parts.append(f"pm{_true_pm[0]:g}_{_true_pm[1]:g}"
                              .replace('-', 'm').replace('.', 'p'))
        if _true_plx is not None:
            _syn_parts.append(f"plx{_true_plx:g}".replace('-', 'm').replace('.', 'p'))
        if _bp3m_images is not None:
            _syn_parts.append(f"n{len(_bp3m_images)}")
        if args.synthetic_seed != 42:
            _syn_parts.append(f"seed{args.synthetic_seed}")
        syn_name = "_".join(_syn_parts)

        print("\n" + "=" * 55)
        print(f"Synthetic test — generating observations → {syn_name}/")
        print("=" * 55)
        generate_synthetic_data(
            output_dir=output_dir,
            field_name=field,
            telescope=args.telescope,
            im_type=args.hst_im_type,
            draw_from_prior=args.synthetic_draw_from_prior,
            zero_parallax=args.synthetic_zero_parallax,
            true_gaia=args.synthetic_true_gaia,
            jitter_sigma=args.synthetic_jitter_sigma,
            seed=args.synthetic_seed,
            only_5p=args.synthetic_only_5p,
            all_5p_gaia=getattr(args, 'synthetic_all_5p_gaia', False),
            true_pm_center=(tuple(_true_pm) if _true_pm is not None else None),
            true_pm_width=args.synthetic_true_pm_width,
            true_parallax_center=_true_plx,
            true_parallax_width=args.synthetic_true_parallax_width,
            images=_bp3m_images,
            syn_name=syn_name,
        )

    # ── Step 4g (12-23): the field modes must hold every matched d4k star ──────────────────────────────────
    # Step 2b selects the mode file's sources from the HEADER footprints (+ pad) before any matching; an image matched at a
    # pointing farther off than the pad then failed 'N Gaia sources with a PM are not in the mode file' (87 images in the
    # Magellanic Cloud fields, 12-23).  Now that the matches of this run are final, the missing matched d4k sources are added
    # by bp3m.gaia_d4k.ensure_modes_cover (extension file; original rows unchanged) and that file becomes the model.
    from bp3m.gaia_model import current as _gm_cur_g
    if _USE_HST and getattr(args, 'gaia_field_modes', False) and _gm_cur_g().is_d4k and getattr(_gm_cur_g(), 'modes', None):
        import pandas as _pd_g
        from dataclasses import replace as _dc_replace_g
        from bp3m.gaia_model import set_current as _gm_setc_g
        from bp3m import match_files as _mf_g, gaia_d4k as _d4k_g
        from bp3m.pipeline.telescopes import gaia_tables as _tel_tables_g
        _need_g = []
        for _f_g in _fm_image_files():
            _m_g = _mf_g.path(Path(_f_g).parent, 'matched')
            if _m_g.exists():
                _t_g = _pd_g.read_csv(_m_g, usecols=['gaia_source_id', 'has_gaia_pms'], dtype={'gaia_source_id': np.int64})
                _need_g.append(_t_g.gaia_source_id[_t_g.has_gaia_pms.astype(bool)].to_numpy(np.int64))
        _joint_store_g = (bool(getattr(args, 'use_euclid', False) or getattr(args, 'use_cfht', False) or getattr(args, 'use_lsst', False))
                          and not getattr(args, 'fit_indv_images_only', False))
        if _need_g and _joint_store_g:
            # 12-27 (audit review 232 item 1a): a joint run with another telescope's store makes ONE call, with the union of these
            # ids and the Gaia stars the store brings in, when the joint catalogue is final (run_alignment -> gaia_d4k.cover_catalogue)
            _d4k_g.defer_cover(np.concatenate(_need_g))
            print(f'  Step 4g: {len(np.unique(np.concatenate(_need_g)))} matched HST Gaia ids handed on; the field modes are settled once, '
                  f'with the joint catalogue (other telescope in the fit)')
        elif _need_g:
            _cur_g = Path(_gm_cur_g().modes)
            _new_g = _d4k_g.ensure_modes_cover(_cur_g, [str(p) for p in _tel_tables_g(output_dir, field, [Path(p) for p in _gaia_override()])],
                                               np.concatenate(_need_g))
            if Path(_new_g).resolve() != _cur_g.resolve():
                _gm_setc_g(_dc_replace_g(_gm_cur_g(), modes=str(Path(_new_g).resolve())))
                print(f'  Step 4g: Gaia field modes now {Path(_new_g).name} -> model {_gm_cur_g().spec}')

    # ── Step 5: Bayesian alignment ────────────────────────────────────────────
    if not args.skip_alignment:
        from bp3m.pipeline.run_alignment import run_alignment

        if args.fit_indv_images_only:
            # 12-24 (audit review 37): single-image fits keep the alignment switches from before 12-24 (set in the environment
            # here, before any worker starts) until the new defaults are tested on them
            _indv_switches = __import__('bp3m.run_provenance', fromlist=['pin_indv_switches']).pin_indv_switches()
            # Discover the filtered image list (mirrors run_alignment's filtering).
            from bp3m.data_loader_flc import load_image_data_flc
            from bp3m.data_loader import build_index_maps

            # Discovery (2026-10-06): by default start from the field's current SELECTION and defer the full
            # per-image data load (catalogue + matched_gaia + learned-correction evaluation) until after the
            # resume check, so only images that will actually be fitted are loaded.  The old behaviour --
            # fully loading EVERY directory on disk to build a name list (M31: 13,716 dirs, ~1 h per rerun) --
            # is kept for --indv_discover_all_disk / --bp3m_all_images (user wants on-disk discovery).
            _defer_load = (_bp3m_images is not None and not args.indv_discover_all_disk)
            # image dirs are looked up in every telescope root ({field}/HST/..., {field}/JWST/...;
            # 2026-10-11: JWST frames get indv fits + GDC label exports exactly like HST images)
            from bp3m.data_loader_flc import find_image_dir as _find_dir_ix, _image_file as _img_file_ix, \
                _catalog_file as _cat_file_ix
            if _defer_load:
                # no matched_gaia.csv -> no Gaia stars -> the full loader would have skipped it too
                def _pooled_prealign(_n):
                    # zero-star NIRCam SCA placed by the exposure-level cross-match (xmatch_exposure): fitted in its exposure unit
                    try:
                        _pp = __import__('bp3m.match_files', fromlist=['prealign_path']).prealign_path(_find_dir_ix(output_dir / field, _n))
                        return _pp.exists() and 'jwst_exposure_pooled' in _pp.read_text()
                    except Exception:
                        return False
                _indv_names = [n for n in sorted(set(_bp3m_images))
                               if __import__('bp3m.match_files', fromlist=['path']).path(_find_dir_ix(output_dir / field, n), 'matched').exists()
                               or (not args.no_indv_exposure_joint and _pooled_prealign(n))]
                _imgs_all, _spi_all = {}, {}
                if args.restrict_filters or args.restrict_instdet:
                    from astropy.io import fits as _fits_ix
                    from bp3m.data_loader_flc import _get_filter as _gf_ix
                    for _n in _indv_names:
                        try:
                            _h0 = _fits_ix.getheader(str(_img_file_ix(_find_dir_ix(output_dir / field, _n), _n)), 0)
                            _imgs_all[_n] = {'filter': _gf_ix(_h0), 'instrument': str(_h0.get('INSTRUME', '')).strip(),
                                             'detector': str(_h0.get('DETECTOR', '')).strip()}
                        except Exception:
                            _imgs_all[_n] = {}
                print(f"  Indv discovery: {len(_indv_names)} selected images with a Gaia cross-match "
                      f"(data loaded later only for images that need fitting; --indv_discover_all_disk for all on-disk)")
            else:
                import bp3m.data_loader_flc as _dlf_rf
                _dlf_rf._KEEP_GAIA_RAW = os.environ.get('BP3M_RAMFIX') == '1'   # 12-16 ramfix
                _imgs_all, _spi_all, _gaia_all = load_image_data_flc(
                    output_dir, field, pos_err_floor=_pos_err_floor_by_tel,
                    gaia_csv=gaia_csv_path,
                    # merge 12-26: parallel load (d4k-jwst-1213) only when the field has JWST images; HST-only runs load as on d4k-1209 -- needs decision
                    **({'n_processes': args.n_processes} if isinstance(_pos_err_floor_by_tel, dict) else {}))
                _dlf_rf._KEEP_GAIA_RAW = False
                _, _indv_names, _ = build_index_maps(_spi_all, _gaia_all)
                if not args.no_indv_exposure_joint:
                    # zero-star NIRCam SCAs placed by the exposure-level cross-match (prealign_only, xmatch_exposure) join
                    # their exposure unit: the exposure link prior gives them their geometry
                    _indv_names = sorted(set(_indv_names) | {n for n, m in _imgs_all.items() if m.get('prealign_only') and n.lower().startswith('jw')
                                                             and 'nrc' in n.lower()})

            if _bp3m_images is not None:
                _req = set(_bp3m_images)
                _indv_names = [n for n in _indv_names if n in _req]
            if args.bp3m_remove_images:
                _drop = set(args.bp3m_remove_images)
                _indv_names = [n for n in _indv_names if n not in _drop]
            if args.restrict_filters:
                _kf = {f.upper() for f in args.restrict_filters}
                _indv_names = [n for n in _indv_names
                               if _imgs_all[n].get('filter', '').upper() in _kf]
            if args.restrict_instdet:
                _kid = {s.upper() for s in args.restrict_instdet}
                _indv_names = [
                    n for n in _indv_names
                    if (_imgs_all[n].get('instrument', '') +
                        _imgs_all[n].get('detector', '')).upper() in _kid
                ]
            if args.bp3m_min_stars > 0 and not _defer_load:
                # per exposure UNIT for NIRCam SCAs (fitted together, 2026-10-23), per frame otherwise
                from bp3m.jwst_links import parse_jwst_name as _pjn0
                def _ukey0(_n):
                    _p = _pjn0(_n) if not args.no_indv_exposure_joint else None
                    return _p['exposure'] if (_p is not None and _p['det'].startswith('nrc')) else None
                _ustars0 = {}
                for _n in _indv_names:
                    _k = _ukey0(_n)
                    if _k is not None:
                        _ustars0[_k] = _ustars0.get(_k, 0) + len(_spi_all.get(_n, []))
                _indv_names = [n for n in _indv_names
                               if (_ustars0[_ukey0(n)] if _ukey0(n) is not None else len(_spi_all.get(n, []))) >= args.bp3m_min_stars]

            _indv_root = output_dir / field / (args.indv_results_name or "BP3M_indv_results")

            # Gaia provenance for the indv cache (2026-10-28): the Gaia file(s) actually used (md5) and the Gaia model
            import hashlib as _hlg
            from bp3m.file_hash import md5 as _fh_md5     # 12-16 ramfix: chunked + memoised (same digest)
            _gaia_md5 = ','.join(_fh_md5(_p)
                                 for _p in (gaia_csv_path if isinstance(gaia_csv_path, (list, tuple)) else [gaia_csv_path])
                                 if _p is not None and Path(_p).exists()) or None
            from bp3m.gaia_model import current as _gaia_current, GaiaModel as _GaiaModel, package_key as _gm_pkey
            _gaia_spec = _gaia_current().spec
            _gaia_pkey = _gm_pkey()

            def _indv_extra_cfg(_img_name):
                """Record exact match provenance in each indv run_config so
                --use_indv_outputs can verify the joint fit sees the same
                cross-match outputs (md5, not mtime heuristics)."""
                import hashlib as _hl
                _m = __import__('bp3m.match_files', fromlist=['path']).path(_find_dir_ix(output_dir / field, _img_name), 'matched')   # d4k-jwst: HST dir as before, JWST dirs too
                _cfg_mf = {'matched_gaia_file': str(_m)}
                _cfg = {'indv_fit_version': INDV_FIT_VERSION, 'gaia_csv_md5': _gaia_md5,
                        'indv_run_kw': _indv_kw, 'indv_run_kw_sha': _indv_kw_sha,     # 11-28 (A2): full cache key
                        **_cfg_mf}
                if _xm_audit is not None:      # 11-28: this image's reused matches vs the run's cross-match settings
                    _cfg['xmatch_params_mismatch'] = _xm_audit['images'].get(_img_name)
                if _gaia_pkey is not None:     # 11-20 (C4): model package + position table in the cache key
                    _cfg['gaia_package_key'] = _gaia_pkey
                if _m.exists():
                    _cfg['matched_gaia_md5'] = _hl.md5(_m.read_bytes()).hexdigest()
                    _cfg['matched_gaia_mtime'] = _m.stat().st_mtime
                # distortion table behind the catalogue's x_gdc/y_gdc
                from bp3m.pipeline.cross_match import catalog_gdc_id as _cgid
                _cat = _cat_file_ix(_m.parent, _img_name) or (_m.parent / f'{_img_name}_flc_catalog.fits')
                _cfg['gdc_id'] = _cgid(_cat)
                try:
                    from astropy.io import fits as _fits
                    _cfg['gdc_file'] = _fits.getheader(str(_cat), 1).get('GDC_FILE')
                except Exception:
                    _cfg['gdc_file'] = None
                return _cfg
            _run_kw = dict(
                output_dir=output_dir, field_name=field,
                n_iter=args.n_bp3m_iter,
                n_samples=args.n_samples,
                mcmc_posteriors=args.mcmc_posteriors,
                clip_sigma=args.bp3m_clip_sigma,
                poly_order=args.poly_order,
                split_ccd=not args.no_split_ccd,
                min_stars_split_ccd=args.min_stars_split_ccd,
                fit_chip_offset=args.fit_chip_offset,
                prior_sigma_chip_px=args.prior_sigma_chip_px,
                pos_corr_model=args.pos_corr_model,      # indv fits in the same corrected frame as the joint fit (2026-09-30)
                inflate_hst_errors=not args.no_inflate_hst_errors,
                two_phase_align=args.two_phase_align,
                fit_epoch_distortion=args.fit_epoch_distortion,
                epoch_dist_order=args.epoch_dist_order,
                epoch_gap_days=args.epoch_gap_days,
                epoch_dist_sigma=args.epoch_dist_sigma,
                epoch_breaks=args.epoch_breaks,
                epoch_dist_min_images=args.epoch_dist_min_images,
                epoch_dist_groupby=args.epoch_dist_groupby,
                use_sparse=args.sparse,
                no_plots=args.no_plots,
                remove_images=None,
                restrict_filters=None,
                restrict_instdet=None,
                bp3m_min_stars=0,
                checkpoint_dir=None,
                use_influence_clip=not args.no_influence_clip,
                prior_sigma_rot_deg=args.prior_sigma_rot_deg,
                prior_sigma_scale=args.prior_sigma_scale,
                prior_sigma_skew=args.prior_sigma_skew,
                prior_sigma_pointing=args.prior_sigma_pointing,
                jwst_link=args.jwst_link,
                jwst_link_sigma_module_mas=args.jwst_link_sigma_module_mas,
                jwst_link_sigma_visit_mas=args.jwst_link_sigma_visit_mas,
                inflate_alpha_max=args.inflate_alpha_max,
                influence_k=args.influence_k,
                influence_floor_sr=args.influence_floor_sr,
                influence_floor_sd=args.influence_floor_sd,
                influence_raw_cooks_d=args.influence_raw_cooks_d,
                verbose_tests=args.verbose_tests,
                use_two_tier=args.two_tier,
                no_align_prior=args.no_align_prior,
                pos_err_floor=_pos_err_floor_by_tel,
                plot_residuals=args.plot_residuals,
                plot_influence=args.plot_influence,
                gaia_csv=gaia_csv_path,
                qso_anchors_csv=(_qso_anchors_csv
                                 if _qso_exists(_qso_anchors_csv) else None),
                use_delve=args.use_delve,
                delve_use_for_align=args.delve_use_for_align,
                # 11-28 (audit A10): the indv fits use the joint fit's pseudo-GDC table and 2p exclusion (both were missing:
                # a joint fit with them warm-started from indv fits made without)
                pos_corr_table=args.pos_corr_table,
                exclude_2p_from_alignment=args.exclude_2p_from_alignment,
            )
            # 11-28 (audit A2): the cache key covers EVERY result-affecting _run_kw entry (sha256 over INDV_RESULT_KW)
            from bp3m.pipeline.run_alignment import indv_run_kw_record as _indv_kw_rec
            _indv_kw, _indv_kw_sha = _indv_kw_rec(_run_kw)

            # ── Resume: skip images whose indv results are current ─────────
            # (same matched_gaia.csv md5 — recorded by _indv_extra_cfg — and
            # the same key fit parameters in run_config.json).
            import json as _json
            _cfg_map = {_img: _indv_extra_cfg(_img) for _img in _indv_names}
            _want_params = {
                'n_iter': args.n_bp3m_iter, 'n_samples': args.n_samples,
                'clip_sigma': args.bp3m_clip_sigma,
                'poly_order': args.poly_order,
                'split_ccd': not args.no_split_ccd,
                'fit_chip_offset': args.fit_chip_offset,
                'inflate_hst_errors': not args.no_inflate_hst_errors,
                'two_phase_align': args.two_phase_align,
                'pos_err_floor': args.bp3m_pos_err_floor,
                'hst_noise_model': args.hst_noise_model,
                'hst_prior_model': args.hst_prior_model,
                'hst_sibling_prior': bool(args.hst_sibling_prior),
                'pos_corr_model': (str(args.pos_corr_model) if args.pos_corr_model else None),
                'indv_fit_version': INDV_FIT_VERSION,
            }

            def _indv_cached(_img):
                _d = _indv_root / _img
                if not ((_d / 'run_config.json').exists()
                        and (_d / 'stellar_astrometry.csv').exists()):
                    return False
                try:
                    _cfg = _json.loads((_d / 'run_config.json').read_text())
                except Exception:
                    return False
                if __import__('bp3m.gaia_release', fromlist=['recorded']).recorded(_cfg) != __import__('bp3m.gaia_release', fromlist=['recorded']).current().name:
                    return False                # 12-02: an indv fit on another Gaia release is never reused
                _md5 = _cfg_map[_img].get('matched_gaia_md5')
                if _md5 is None or _cfg.get('matched_gaia_md5') != _md5:
                    return False
                # GDC table changed under the catalogue (bp3m-fix-gdc) -> refit.
                # A run_config written before the tag existed is accepted only
                # if the catalogue was NOT re-corrected: every ACS/WFC catalogue
                # moved to an OFFICIAL_JFRAME table was fitted on VINTAGE_2005
                # positions (a new cross-match can give a byte-identical
                # matched_gaia.csv, so the md5 alone does not catch it).
                if 'gdc_id' in _cfg:
                    if _cfg['gdc_id'] != _cfg_map[_img].get('gdc_id'):
                        return False
                elif 'OFFICIAL' in str(_cfg_map[_img].get('gdc_file') or ''):
                    return False
                # Gaia model / file (2026-10-28).  Caches written before these keys existed were default-model fits on
                # the canonical file; a recorded md5 must match the file used now.
                from bp3m.gaia_model import parse_recorded as _gm_rec
                if _gm_rec(_cfg.get('gaia_model')).spec != _gaia_spec:
                    return False
                if _cfg.get('gaia_csv_md5') is not None and _cfg['gaia_csv_md5'] != _gaia_md5:
                    return False
                if _cfg.get('gaia_package_key') != _gaia_pkey:     # 11-20: another model package / none (C4)
                    return False
                # 12-24 (audit review 37): a cached fit made with other alignment switches is never reused (no record = old values)
                if __import__('bp3m.run_provenance', fromlist=['recorded_align_switches']).recorded_align_switches(_cfg) != _indv_switches:
                    return False
                # 11-28 (A2): the sha256 over every result-affecting _run_kw entry; caches written before it existed keep
                # the per-key check below, plus the settings those fits could not have had (pos_corr_table / 2p exclusion:
                # never passed to indv fits before 11-28) and the CLI prior widths when recorded (11-27+)
                if 'indv_run_kw_sha' in _cfg:
                    if _cfg['indv_run_kw_sha'] != _indv_kw_sha:
                        return False
                else:
                    if args.pos_corr_table or args.exclude_2p_from_alignment:
                        return False
                    _hpc = _cfg.get('prior_hyperparams_cli')
                    for _hk, _av in (('sigma_rot_deg', args.prior_sigma_rot_deg), ('sigma_scale', args.prior_sigma_scale),
                                     ('sigma_pointing_mas', args.prior_sigma_pointing), ('sigma_chip_px', args.prior_sigma_chip_px)):
                        if _av is not None and (_hpc is None or _hpc.get(_hk) != _av):
                            return False
                    if args.prior_sigma_skew is not None and (_hpc is None or _hpc.get('sigma_skew') != args.prior_sigma_skew):
                        return False
                # 11-28: an indv fit written before 'hst_sibling_prior' was recorded ran without it (absent = False)
                return all(_cfg.get(_k, False if _k == 'hst_sibling_prior' else None) == _v
                           for _k, _v in _want_params.items())

            _n_all = len(_indv_names)
            if not args.force_indv_refit:
                _cached = [n for n in _indv_names if _indv_cached(n)]
                _indv_names = [n for n in _indv_names if n not in set(_cached)]
                if _cached:
                    print(f"  {len(_cached)}/{_n_all} images cached "
                          f"(md5 + fit params match) — skipping; "
                          f"--force_indv_refit to redo")
                    # cached fits still contribute GDC label rows: (re)build any export that is
                    # missing or of an older label_version from the files on disk (no refit)
                    try:
                        from bp3m.pipeline.residual_export import export_field as _export_field
                        _export_field(field, output_dir, images=_cached, indv_root=_indv_root,
                                      workers=max(1, min(args.n_processes, 8)))
                    except Exception as _exc_ex:
                        print(f"  WARNING: GDC export of cached images failed: {_exc_ex}")

            if os.environ.get('BP3M_INDV_KEEP_EXISTING') == '1':
                # 12-16 (snapshot src_1216_guards only): never refit an image that already has a folder in the results dir
                # (new folders only; an existing fit stays as it is even if its cache key no longer matches)
                _kept = [n for n in _indv_names if (_indv_root / n / 'image_transformations.csv').exists()]
                _indv_names = [n for n in _indv_names if n not in set(_kept)]
                print(f"  BP3M_INDV_KEEP_EXISTING: {len(_kept)} image(s) with an existing fit kept as they are (not refitted)")
            # 12-22 (user: never read every image first): the parent loads no image data.  Each worker loads its own image and its
            # own Gaia rows (from the store, or cut from one read of the table by the parent below); an image without usable stars is
            # dropped by its worker (IndvSkip).  BP3M_INDV_PRELOAD=1: the old whole-list load.  Not with --use_delve (its synthetic
            # sources are numbered over the loaded images).
            _lazy = (_defer_load and os.environ.get('BP3M_RAMFIX') == '1' and not args.use_delve
                     and os.environ.get('BP3M_INDV_PRELOAD') != '1')
            _lazy_raw = None
            if _lazy and _indv_names:
                import bp3m.gaia_store as _gst_lz
                if not _gst_lz.enabled():
                    import bp3m.data_loader_flc as _dlf_lz
                    _dlf_lz._KEEP_GAIA_RAW = True
                    load_image_data_flc(output_dir, field, pos_err_floor=args.bp3m_pos_err_floor, gaia_csv=gaia_csv_path,
                                        restrict_images={_indv_names[0]})
                    _dlf_lz._KEEP_GAIA_RAW = False
                    _lazy_raw = _dlf_lz._LAST_GAIA_RAW; _dlf_lz._LAST_GAIA_RAW = None
                    if _lazy_raw['source_id'].duplicated().any():
                        print('  indv: duplicate source_id rows in the Gaia table -> each worker reads the whole table'); _lazy_raw = None
                print(f"  indv: {len(_indv_names)} images to fit, none loaded in advance (Gaia rows per image from "
                      f"{'the store' if _gst_lz.enabled() else 'one read of the field table'})")
            if _defer_load and _indv_names and not _lazy:
                # full data load ONLY for images that will be fitted; same cuts as the old discovery
                import bp3m.data_loader_flc as _dlf_rf
                _dlf_rf._KEEP_GAIA_RAW = os.environ.get('BP3M_RAMFIX') == '1'   # 12-16 ramfix
                _imgs_all, _spi_all, _gaia_all = load_image_data_flc(
                    output_dir, field, pos_err_floor=_pos_err_floor_by_tel,
                    gaia_csv=gaia_csv_path, restrict_images=set(_indv_names),
                    # merge 12-26: parallel load (d4k-jwst-1213) only when the field has JWST images; HST-only runs load as on d4k-1209 -- needs decision
                    **({'n_processes': args.n_processes} if isinstance(_pos_err_floor_by_tel, dict) else {}))
                _dlf_rf._KEEP_GAIA_RAW = False
                _, _loaded, _ = build_index_maps(_spi_all, _gaia_all)
                _loaded = set(_loaded)
                _n_before = len(_indv_names)
                # --bp3m_min_stars applies to the exposure UNIT for NIRCam SCAs (2026-10-23: the SCAs of one exposure are
                # fitted together; a 1-star SCA is constrained by its siblings), per frame otherwise
                from bp3m.jwst_links import parse_jwst_name as _pjn
                def _unit_key(_n):
                    _p = _pjn(_n) if not args.no_indv_exposure_joint else None
                    return _p['exposure'] if (_p is not None and _p['det'].startswith('nrc')) else None
                _unit_stars = {}
                for _n in _indv_names:
                    _k = _unit_key(_n)
                    if _k is not None:
                        _unit_stars[_k] = _unit_stars.get(_k, 0) + len(_spi_all.get(_n, []))
                _indv_names = [n for n in _indv_names if (n in _loaded or (_unit_key(n) is not None and n in _imgs_all))
                               and (args.bp3m_min_stars <= 0
                                    or (_unit_stars[_unit_key(n)] if _unit_key(n) is not None else len(_spi_all.get(n, []))) >= args.bp3m_min_stars)]
                if len(_indv_names) < _n_before:
                    print(f"  {_n_before - len(_indv_names)} image(s) dropped after loading "
                          f"(no usable Gaia stars or < --bp3m_min_stars)")

            # 12-16 ramfix (BP3M_RAMFIX=1): read the field Gaia table ONCE (above) and give each image only the rows of the
            # sources matched in it (same order); release the parent's full-field copies before the workers start
            _rf_rows = None; _rf_sid = None
            import bp3m.data_loader_flc as _dlf_rf2
            _rf_raw = _dlf_rf2._LAST_GAIA_RAW
            _dlf_rf2._LAST_GAIA_RAW = None
            if os.environ.get('BP3M_RAMFIX') == '1' and _rf_raw is not None and _indv_names:
                if _rf_raw['source_id'].duplicated().any():
                    print('  BP3M_RAMFIX: the Gaia table has duplicate source_id rows -> per-image Gaia rows OFF (whole-table reads)')
                else:
                    _rf_sid = _rf_raw['source_id'].to_numpy()
                    _rf_rows = {}
                    for _n in _indv_names:
                        _ids = np.unique(np.asarray(_spi_all[_n]['Gaia_id'].to_numpy(), dtype=np.int64))
                        _rf_rows[_n] = _rf_raw[np.isin(_rf_sid, _ids)]
                    _nr = np.array([len(v) for v in _rf_rows.values()])
                    print(f'  BP3M_RAMFIX: per-image Gaia rows median {int(np.median(_nr))}, max {int(_nr.max())} of {len(_rf_raw)} field rows')
                del _rf_sid
            del _rf_raw
            if os.environ.get('BP3M_RAMFIX') == '1':
                _spi_all = None                 # 12-16 ramfix: only _imgs_all (log tags) is used below
                try:
                    del _gaia_all
                except NameError:
                    pass
                import gc as _gc_rf
                _gc_rf.collect()
                from bp3m import file_hash as _fh_rf
                from bp3m.gaia_model import current as _gm_cur_rf
                _modes_rf = _gm_cur_rf().modes
                if _modes_rf and _modes_rf != 'none' and Path(_modes_rf).is_file():
                    _fh_rf.md5(_modes_rf)          # 12-22: FieldModes records the md5; only the sha256 was cached -> every worker re-read the file
                os.environ[_fh_rf.ENV] = _fh_rf.export_env()      # workers reuse the parent's file digests

            from datetime import datetime as _dt
            _units = _indv_units(_indv_names, output_dir / field, exposure_joint=not args.no_indv_exposure_joint)
            _n_units = len(_units); _n_joint = sum(1 for _u in _units if len(_u) > 1)
            for _u in _units:
                for _n_ in _u:
                    if _n_ not in _cfg_map:
                        _cfg_map[_n_] = _indv_extra_cfg(_n_)
            _indv_names = [_n_ for _u in _units for _n_ in _u]
            if _n_joint:
                print(f"  Exposure-joint indv: {_n_joint} NIRCam exposure(s) fitted as one solve each "
                      f"({sum(len(_u) for _u in _units if len(_u) > 1)} SCAs, link prior '{args.jwst_link}'); --no_indv_exposure_joint for per-SCA fits")
            _n_total = len(_indv_names)
            _n_proc = max(1, min(args.n_processes, max(_n_units, 1)))
            print("\n" + "─"*50)
            print(f"Individual image fitting: {_n_total} images "
                  f"({_n_proc} process{'es' if _n_proc > 1 else ''})")
            print(f"Output: {_indv_root}")
            print("Per-image logs: {image}/processing_log.txt")
            print(f"Start: {_dt.now():%Y-%m-%d %H:%M:%S}")
            print("─"*50, flush=True)

            _n_ok, _n_fail, _n_done, _n_skip = 0, 0, 0, 0

            def _rows_for(_n):
                """Gaia rows of one image: the parent's cut (preload), a cut of the table read once (lazy), or None (store / table)."""
                if _lazy_raw is None:
                    return (_rf_rows or {}).get(_n)
                import pandas as _pd_lz
                from bp3m import match_files as _mf_lz
                try:
                    _m = _pd_lz.read_csv(_mf_lz.path(output_dir / field / 'HST' / 'mastDownload' / 'HST' / _n, 'matched'),
                                         usecols=['gaia_source_id'], dtype={'gaia_source_id': np.int64})
                except ValueError:                 # old file with float ids: the worker reads the same table itself
                    print(f'  {_n}: matched ids are not integers -> its worker reads the whole Gaia table'); return None
                return _lazy_raw[_lazy_raw['source_id'].isin(_m['gaia_source_id'])]

            def _tag_of(_n):
                if _n in _imgs_all or not _lazy:
                    return _imgs_all.get(_n, {})
                from astropy.io import fits as _fits_lz
                from bp3m.data_loader_flc import _get_filter as _gf_lz
                try:
                    _h = _fits_lz.getheader(str(output_dir / field / 'HST' / 'mastDownload' / 'HST' / _n / f'{_n}_flc.fits'), 0)
                    return {'filter': _gf_lz(_h), 'instrument': str(_h.get('INSTRUME', '')).strip(), 'detector': str(_h.get('DETECTOR', '')).strip()}
                except Exception:
                    return {}
            _min_lz = max(int(args.bp3m_min_stars or 0), 0) if _lazy else None

            # JWST indv campaigns plot a sample of frames (--indv_jwst_plot_every); HST unchanged
            _kw_noplot = dict(_run_kw, no_plots=True)
            _jw_names = [n for n in _indv_names
                         if str(_imgs_all.get(n, {}).get('telescope', '')).upper() == 'JWST'
                         or n.lower().startswith('jw')]
            _every = args.indv_jwst_plot_every
            _jw_noplot = {n for _k, n in enumerate(_jw_names) if _every <= 0 or _k % _every != 0}
            if _jw_noplot and not args.no_plots:
                print(f"  Diagnostic plots for {len(_jw_names) - len(_jw_noplot)}/{len(_jw_names)} JWST frame(s) "
                      f"(--indv_jwst_plot_every {_every})")

            def _kw_for(_img):
                return _kw_noplot if _img in _jw_noplot else _run_kw

            from bp3m.jwst_links import parse_jwst_name as _pjn_u

            def _hst_unit(_u):      # merge 12-26: a unit of one image that is not a JWST frame (MAST JWST stem or loader telescope)
                return (len(_u) == 1 and _pjn_u(_u[0]) is None
                        and str(_imgs_all.get(_u[0], {}).get('telescope', '')).upper() != 'JWST')

            def _indv_report(_res):
                _img_r, _err, _n_fit, _n_astrom, _n_det, _dt_s = _res
                _im = _tag_of(_img_r)
                _tag = "/".join(str(_im.get(_k) or '?')
                                for _k in ('instrument', 'detector', 'filter'))
                _ts = _dt.now().strftime('%Y-%m-%d %H:%M:%S')
                if _err and _err.startswith('IndvSkip:'):
                    print(f"  [{_ts}] {_img_r} ({_n_done}/{_n_total}) {_tag}  dropped: {_err[10:]}", flush=True)
                    return None
                if _err:
                    print(f"  [{_ts}] {_img_r} ({_n_done}/{_n_total}) {_tag}  "
                          f"FAILED: {_err} — see {_img_r}/processing_log.txt",
                          flush=True)
                    return False
                print(f"  [{_ts}] {_img_r} ({_n_done}/{_n_total}) {_tag}  "
                      f"align {_n_fit}/{_n_det}, astrom {_n_astrom}  "
                      f"[{_dt_s:.1f}s]", flush=True)
                return True

            if _n_proc > 1 and _n_total > 0:
                import multiprocessing as _mp
                from concurrent.futures import (ProcessPoolExecutor,
                                                as_completed)
                # NOTE: no max_tasks_per_child — mid-pool worker respawn under
                # forkserver deadlocks at exactly n_workers x 25 tasks (seen
                # at image 400 on Omega_Cen/47Tuc, same signature as the old
                # xmatch hang).  Memory is recycled by rebuilding the whole
                # pool every _BATCH images instead.
                _BATCH = 300
                for _b0 in range(0, _n_units, _BATCH):
                    _batch = _units[_b0:_b0 + _BATCH]
                    with ProcessPoolExecutor(
                            max_workers=min(_n_proc, len(_batch)),
                            mp_context=_mp.get_context("forkserver"),
                            initializer=_indv_pool_init,
                            initargs=({k: os.environ.get(k) for k in (*__import__('bp3m.match_files', fromlist=['ENV_KEYS']).ENV_KEYS,
                                                                      'BP3M_RAMFIX', 'BP3M_FILE_HASH_CACHE')},
                                      dict(os.environ), _indv_modes_expect())) as _ex:     # 12-17 modes fix
                        # merge 12-26: an HST image (a unit of one) runs exactly as on d4k-1209 (_run_indv_one_rf); a JWST unit
                        # (one frame or the SCAs of a NIRCam exposure) runs as on d4k-jwst-1213 (_run_indv_unit) -- needs decision
                        _futs = {(_ex.submit(_run_indv_one_rf, _u[0], _run_kw,
                                             _indv_root,
                                             _cfg_map[_u[0]], _rows_for(_u[0]), _min_lz) if _hst_unit(_u) else
                                  _ex.submit(_run_indv_unit, _u, _kw_for(_u[0]),
                                             _indv_root,
                                             {_i: _cfg_map[_i] for _i in _u})): _u
                                 for _u in _batch}
                        for _fut in as_completed(_futs):
                            try:
                                _ress = _fut.result()
                            except Exception as _exc:
                                _ress = [(_i, f"{type(_exc).__name__}: {_exc}", -1, -1, -1, 0.0) for _i in _futs[_fut]]
                            else:
                                if _hst_unit(_futs[_fut]):
                                    _ress = [_ress]
                            for _res in _ress:
                                if _res[1] and 'GAIA_FIELD_MODES_GUARD' in str(_res[1]):     # 12-17: abort the run, fit nothing more
                                    _ex.shutdown(wait=True, cancel_futures=True)
                                    raise SystemExit(f'indv worker for {_res[0]}: {_res[1]} (no image of this run is valid)')
                                _n_done += 1
                                _r1 = _indv_report(_res)
                                if _r1 is None:
                                    _n_skip += 1
                                elif _r1:
                                    _n_ok += 1
                                else:
                                    _n_fail += 1
            else:
                globals()['_INDV_MODES_EXPECT'] = _indv_modes_expect()      # 12-17 modes fix: same guard in the serial path
                for _u in _units:
                  for _res in ([_run_indv_one_rf(_u[0], _run_kw, _indv_root,
                                                 _cfg_map[_u[0]], _rows_for(_u[0]), _min_lz)] if _hst_unit(_u) else
                               _run_indv_unit(_u, _kw_for(_u[0]), _indv_root, {_i: _cfg_map[_i] for _i in _u})):
                    _n_done += 1
                    _r1 = _indv_report(_res)
                    if _r1 is None:
                        _n_skip += 1
                    elif _r1:
                        _n_ok += 1
                    else:
                        _n_fail += 1

            print("─"*50)
            print(f"End: {_dt.now():%Y-%m-%d %H:%M:%S}")
            print(f"\nIndividual fitting complete: {_n_ok} succeeded, {_n_fail} failed" + (f", {_n_skip} dropped (no usable Gaia stars or < --bp3m_min_stars)" if _n_skip else ""))
            # 12-23 (audit OR-1; user 12-23): "succeeded" includes fits that rest on fewer than 3 alignment stars and so mostly
            # return their prior.  They are kept, but counted here and labelled in image_transformations.csv (fit_support).
            try:
                import csv as _csv_s
                from bp3m.star_flags import fit_support as _fs_s
                _sup = {'ok': 0, 'thin': 0, 'prior_dominated': 0, 'no_stars': 0}
                for _img in _indv_names:
                    _f_s = Path(_indv_root) / _img / 'image_transformations.csv'
                    if _f_s.is_file():
                        with open(_f_s) as _h_s:
                            for _row_s in _csv_s.DictReader(_h_s):
                                _sup[_fs_s(float(_row_s['n_stars_alignment']))] += 1
                print(f"Fit support (alignment stars per fitted image or chip): {_sup['ok']} ok (>= 6), {_sup['thin']} thin (3-5), "
                      f"{_sup['prior_dominated']} prior-dominated (1-2: effectively not measured), {_sup['no_stars']} with NO alignment star (the prior, unchanged)")
            except Exception as _e_s:
                print(f"  fit-support count not made: {type(_e_s).__name__}: {_e_s}")
            # one file per table per field for the GDC work (refit AND cached images)
            try:
                from bp3m.pipeline.residual_export import consolidate_field as _consolidate
                _consolidate(field, output_dir, indv_root=_indv_root)
            except Exception as _exc_cf:
                print(f"  WARNING: GDC export consolidation failed: {_exc_cf}")
            from bp3m.command_record import write_command_record
            write_command_record(_indv_root, 'bp3m indv fits', note=f'{_n_ok} succeeded, {_n_fail} failed')

        elif args.test_synthetic:
            # 11-29: the synthetic tree carries unkeyed files (written by generate_synthetic_data): read them as such
            from bp3m import match_files as _mf_syn
            _mf_syn.clear(); _mf_syn.set_legacy(True)
            # Run BP3M on the synthetic directory tree.
            # The synthetic data lives at {output_dir}/{field}/{syn_name}/,
            # so we pass output_dir={output_dir}/{field} and field_name=syn_name.
            print("\n" + "=" * 55)
            print(f"Synthetic test — running BP3M on {syn_name}/")
            print("=" * 55)
            run_alignment(
                output_dir=output_dir / field,
                field_name=syn_name,
                n_iter=args.n_bp3m_iter,
                n_samples=args.n_samples,
                mcmc_posteriors=args.mcmc_posteriors,
                clip_sigma=args.bp3m_clip_sigma,
                poly_order=args.poly_order,
                split_ccd=not args.no_split_ccd,
                min_stars_split_ccd=args.min_stars_split_ccd,
                fit_chip_offset=args.fit_chip_offset,
                prior_sigma_chip_px=args.prior_sigma_chip_px,
                inflate_hst_errors=not args.no_inflate_hst_errors,
                two_phase_align=args.two_phase_align,
                fit_epoch_distortion=args.fit_epoch_distortion,
                epoch_dist_order=args.epoch_dist_order,
                epoch_gap_days=args.epoch_gap_days,
                epoch_dist_sigma=args.epoch_dist_sigma,
                epoch_breaks=args.epoch_breaks,
                epoch_dist_min_images=args.epoch_dist_min_images,
                epoch_dist_groupby=args.epoch_dist_groupby,
                use_sparse=args.sparse,
                no_plots=args.no_plots,
                images=_bp3m_images,
                remove_images=args.bp3m_remove_images,
                restrict_filters=args.restrict_filters,
                restrict_instdet=args.restrict_instdet,
                bp3m_min_stars=args.bp3m_min_stars,
                prefit_clean_iters=args.prefit_clean_iters,
                prefit_clean_sigma=args.prefit_clean_sigma,
                use_cfht=args.use_cfht,
                cfht_dir=args.cfht_dir,
                cfht_prior_inflate=args.cfht_prior_inflate,
                use_lsst=args.use_lsst,
                lsst_dir=args.lsst_dir,
                lsst_prior_inflate=args.lsst_prior_inflate,
                use_euclid=getattr(args, 'use_euclid', False),
                euclid_dir=getattr(args, 'euclid_dir', None),
                euclid_prior_inflate=getattr(args, 'euclid_prior_inflate', 10.0),
                euclid_tag=getattr(args, 'euclid_tag', None),
                ground_extended_align=getattr(args, 'euclid_extended_align', False),
                mask_tol_frac=args.bp3m_mask_tol_frac,
                checkpoint_dir=Path(args.checkpoint_dir) if args.checkpoint_dir else None,
                use_influence_clip=not args.no_influence_clip,
                prior_sigma_rot_deg=args.prior_sigma_rot_deg,
                prior_sigma_scale=args.prior_sigma_scale,
                prior_sigma_skew=args.prior_sigma_skew,
                prior_sigma_pointing=args.prior_sigma_pointing,
                jwst_link=args.jwst_link,
                jwst_link_sigma_module_mas=args.jwst_link_sigma_module_mas,
                jwst_link_sigma_visit_mas=args.jwst_link_sigma_visit_mas,
                inflate_alpha_max=args.inflate_alpha_max,
                influence_k=args.influence_k,
                influence_floor_sr=args.influence_floor_sr,
                influence_floor_sd=args.influence_floor_sd,
                influence_raw_cooks_d=args.influence_raw_cooks_d,
                verbose_tests=args.verbose_tests,
                use_two_tier=args.two_tier,
                no_align_prior=args.no_align_prior,
                pos_err_floor=_pos_err_floor_by_tel,
                use_indv_outputs=args.use_indv_outputs,
                indv_results_name=args.indv_results_name,
                test_hysteresis_delta=args.test_hysteresis_delta,
                min_align_demote=args.min_align_demote,
                plot_residuals=args.plot_residuals,
                plot_influence=args.plot_influence,
                use_qso_anchors=not args.no_qso_anchors,
                qso_anchors_csv=_qso_anchors_csv if _qso_exists(_qso_anchors_csv) else None,
                exclude_2p_from_alignment=args.exclude_2p_from_alignment,
                gaia_csv=gaia_csv_path,
                use_delve=args.use_delve,
                delve_use_for_align=args.delve_use_for_align,
            )
            # ── Step 5b: Compare synthetic results to truth ────────────────────
            print("\n" + "=" * 55)
            print("Synthetic test — comparing results to truth")
            print("=" * 55)
            from bp3m.pipeline.synthetic import compare_synthetic_results, run_conditional_solve
            compare_synthetic_results(
                output_dir=output_dir,
                field_name=field,
                syn_name=syn_name,
            )
            # ── Step 5c: Conditional solve with r fixed at r_true ─────────────
            print("\n" + "=" * 55)
            print("Synthetic test — conditional solve (r = r_true)")
            print("=" * 55)
            run_conditional_solve(
                output_dir=output_dir,
                field_name=field,
                syn_name=syn_name,
                split_ccd=not args.no_split_ccd,
                min_stars_split_ccd=args.min_stars_split_ccd,
                poly_order=args.poly_order,
                inflate_hst_errors=not args.no_inflate_hst_errors,
            )          # 12-23 (audit YS-02): 8 keywords this function never accepted (two_phase_align, epoch_*) removed: TypeError since 09-01
        else:
            _joint_bp3m_dir = None
            if args.bp3m_results_suffix:
                _joint_bp3m_dir = (output_dir / field /
                                   f"BP3M_results_{args.bp3m_results_suffix}")
                print(f"  Joint-fit outputs -> {_joint_bp3m_dir}")
            run_alignment(
                require_telescopes=(list(args.image_telescopes) if len(args.image_telescopes) > 1 else None),      # 12-27 (review 236): no HST-only solve under a joint name
                output_dir=output_dir, field_name=field,
                n_processes=args.n_processes,
                n_iter=args.n_bp3m_iter,
                n_samples=args.n_samples,
                mcmc_posteriors=args.mcmc_posteriors,
                clip_sigma=args.bp3m_clip_sigma,
                poly_order=args.poly_order,
                split_ccd=not args.no_split_ccd,
                min_stars_split_ccd=args.min_stars_split_ccd,
                fit_chip_offset=args.fit_chip_offset,
                prior_sigma_chip_px=args.prior_sigma_chip_px,
                inflate_hst_errors=not args.no_inflate_hst_errors,
                two_phase_align=args.two_phase_align,
                fit_epoch_distortion=args.fit_epoch_distortion,
                epoch_dist_order=args.epoch_dist_order,
                epoch_gap_days=args.epoch_gap_days,
                epoch_dist_sigma=args.epoch_dist_sigma,
                epoch_breaks=args.epoch_breaks,
                epoch_dist_min_images=args.epoch_dist_min_images,
                epoch_dist_groupby=args.epoch_dist_groupby,
                use_sparse=args.sparse,
                no_plots=args.no_plots,
                images=_bp3m_images,
                remove_images=args.bp3m_remove_images,
                restrict_filters=args.restrict_filters,
                restrict_instdet=args.restrict_instdet,
                bp3m_min_stars=args.bp3m_min_stars,
                prefit_clean_iters=args.prefit_clean_iters,
                prefit_clean_sigma=args.prefit_clean_sigma,
                use_cfht=args.use_cfht,
                cfht_dir=args.cfht_dir,
                cfht_prior_inflate=args.cfht_prior_inflate,
                use_lsst=args.use_lsst,
                lsst_dir=args.lsst_dir,
                lsst_prior_inflate=args.lsst_prior_inflate,
                use_euclid=getattr(args, 'use_euclid', False),
                euclid_dir=getattr(args, 'euclid_dir', None),
                euclid_prior_inflate=getattr(args, 'euclid_prior_inflate', 10.0),
                euclid_tag=getattr(args, 'euclid_tag', None),
                telescopes=getattr(args, 'telescopes', None),        # 11-24 ev16
                ground_extended_align=getattr(args, 'euclid_extended_align', False),
                mask_tol_frac=args.bp3m_mask_tol_frac,
                checkpoint_dir=Path(args.checkpoint_dir) if args.checkpoint_dir else None,
                use_influence_clip=not args.no_influence_clip,
                prior_sigma_rot_deg=args.prior_sigma_rot_deg,
                prior_sigma_scale=args.prior_sigma_scale,
                prior_sigma_skew=args.prior_sigma_skew,
                prior_sigma_pointing=args.prior_sigma_pointing,
                jwst_link=args.jwst_link,
                jwst_link_sigma_module_mas=args.jwst_link_sigma_module_mas,
                jwst_link_sigma_visit_mas=args.jwst_link_sigma_visit_mas,
                inflate_alpha_max=args.inflate_alpha_max,
                influence_k=args.influence_k,
                influence_floor_sr=args.influence_floor_sr,
                influence_floor_sd=args.influence_floor_sd,
                influence_raw_cooks_d=args.influence_raw_cooks_d,
                verbose_tests=args.verbose_tests,
                use_two_tier=args.two_tier,
                no_align_prior=args.no_align_prior,
                pos_err_floor=_pos_err_floor_by_tel,
                use_indv_outputs=args.use_indv_outputs,
                indv_results_name=args.indv_results_name,      # 11-28 (A1): the named indv folder (was always the default)
                extra_run_config={**({'skip_crossmatch_audit': _xm_audit} if _xm_audit is not None else {}),
                                  # 11-29b: the cross-match step of this run and whether its visit-group pass was enabled
                                  'xmatch_step_run': (not args.skip_crossmatch) and _USE_HST,
                                  'xmatch_group_pass': not getattr(args, 'no_xmatch_group_pass', False),
                                  'xmatch_validation': not getattr(args, 'no_xmatch_validation', False)},
                bp3m_dir=_joint_bp3m_dir,
                pos_corr_table=args.pos_corr_table,
                pos_corr_model=args.pos_corr_model,
                epoch_dist_prior=args.epoch_dist_prior,
                epoch_dist_prior_inflate=args.epoch_dist_prior_inflate,
                test_hysteresis_delta=args.test_hysteresis_delta,
                min_align_demote=args.min_align_demote,
                plot_residuals=args.plot_residuals,
                plot_influence=args.plot_influence,
                use_qso_anchors=not args.no_qso_anchors,
                qso_anchors_csv=_qso_anchors_csv if _qso_exists(_qso_anchors_csv) else None,
                gaia_epoch_obs=_gaia_epoch_obs_for_solver,
                exclude_2p_from_alignment=args.exclude_2p_from_alignment,
                gaia_csv=gaia_csv_path,
                use_delve=args.use_delve,
                delve_use_for_align=args.delve_use_for_align,
            )

    # Save the command only on successful completion so interrupted runs
    # do not overwrite the record of the last successful invocation.
    import shlex as _shlex
    from datetime import datetime as _datetime
    _cmd_file = output_dir / field / 'bp3m_command.txt'
    _cmd_file.parent.mkdir(parents=True, exist_ok=True)
    from bp3m.command_record import replace_text as _replace_text
    _replace_text(_cmd_file,
        f"# {_datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        + ' '.join(_shlex.quote(a) for a in sys.argv) + '\n'
    )   # temp + rename: never write through a hard link shared with a field copy

    print("\n" + "=" * 55)
    print("Pipeline complete.")
    if args.test_synthetic:
        print(f"Synthetic results: "
              f"{output_dir / field / syn_name / 'BP3M_results' / 'synthetic_comparison.csv'}")
    else:
        _res_dir = (f"BP3M_results_{args.bp3m_results_suffix}"
                    if getattr(args, 'bp3m_results_suffix', None) else 'BP3M_results')
        print(f"Results: {output_dir / field / _res_dir / 'stellar_astrometry.csv'}")
    print("=" * 55)


if __name__ == '__main__':
    main()
