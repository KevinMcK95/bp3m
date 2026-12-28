"""
bp3m-v2 — Iterative BP3M v2 + master crossmatch pipeline.

Steps
-----
1. Master crossmatch  (once, using BP3M_results/)
   → writes hst_xmatch/master_combined.csv + master_combined_v2.csv

For each refinement cycle (default 1):
  2. BP3M v2 alignment  (using master_combined_v2.csv)
     → writes BP3M_v2_results/
  3. Master crossmatch  (using BP3M_v2_results/)
     → overwrites hst_xmatch/master_combined.csv + master_combined_v2.csv

Usage
-----
    bp3m-v2 --name "Leo I"

    # Skip the initial crossmatch (already done):
    bp3m-v2 --name "Leo I" --skip_initial_crossmatch

    # Skip both the initial crossmatch and the first v2 BP3M (already done):
    bp3m-v2 --name "Leo I" --skip_initial_crossmatch --start_cycle 2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def inherit_hst_settings(v1_cfg, hst_noise_model_cli=None):
    """11-28: the v1 alignment's HST noise model / prior model / sibling prior (bp3m.hst_prior.inherit_settings); a
    --hst_noise_model that differs from the recorded one is a hard error.  Pre-11-28 v1 run_configs: the old v2 behaviour
    (noise: --hst_noise_model else none; prior model: none; sibling: off) + a WARNING."""
    from bp3m.hst_prior import inherit_settings
    return inherit_settings(v1_cfg, 'bp3m-v2', 'v1 (BP3M_results)', cli={'hst_noise_model': hst_noise_model_cli},
                            legacy={'hst_noise_model': hst_noise_model_cli, 'hst_prior_model': None, 'hst_sibling_prior': False})


# 11-28 (audit A4 / A5 / H14): v1 fit settings bp3m-v2 inherits, with the pre-11-28 v2 value used when the v1 run_config
# does not record the key (a WARNING says so).  exclude_2p_from_alignment also has a CLI flag (a differing value is a hard error).
V1_INHERITED = (
    ('two_phase_align', False), ('prefit_clean_iters', 0), ('prefit_clean_sigma', 10.0), ('inflate_hst_errors', True),
    ('no_align_prior', False), ('exclude_2p_from_alignment', False), ('test_hysteresis_delta', 1.0), ('min_align_demote', 5),
)


def inherit_v1_fit_settings(v1_cfg, cli_exclude_2p=None):
    """{key: value} of V1_INHERITED for run_alignment_v2 (bp3m.run_provenance.setting_from_record: recorded -> inherited;
    a differing CLI value -> SystemExit; not recorded -> the pre-11-28 v2 value + WARNING)."""
    from bp3m.run_provenance import setting_from_record
    out = {}
    for k, legacy in V1_INHERITED:
        cli = cli_exclude_2p if k == 'exclude_2p_from_alignment' else None
        out[k] = setting_from_record(v1_cfg, k, cli, 'bp3m-v2', 'v1', legacy,
                                     same=(lambda a, b: bool(a) == bool(b)) if isinstance(legacy, bool) else None)
    return out


def v1_qso_anchor_files(v1_cfg):
    """11-28 (audit A6): the QSO anchor files the v1 alignment injected (v2 injects the same ones).  A v1 run_config without
    the record: none (the pre-11-28 v2 behaviour) + WARNING."""
    if 'qso_anchors_files' not in v1_cfg:
        print("  WARNING: bp3m-v2: the v1 run_config.json records no qso_anchors_files (run before 11-28): v2 injects NO QSO "
              "anchors (pre-11-28 v2 behaviour; re-run v1 to inherit them)")
        return None
    if not v1_cfg.get('use_qso_anchors', True):
        return None
    files = list(v1_cfg.get('qso_anchors_files') or [])
    missing = [f for f in files if not Path(f).exists()]
    if missing:
        raise SystemExit(f"bp3m-v2: the v1 alignment's QSO anchor file(s) are gone: {missing}")
    return files or None


def resolve_pos_corr_model(v1_cfg, cli_value):
    """11-28 (audit H14): a v1 run_config that RECORDS pos_corr_model: null means none -- no config.toml fallback.  Only a
    v1 run_config without the key (very old runs) falls back to the config.toml default, with a WARNING."""
    if cli_value is not None:
        cli = None if str(cli_value).lower() == 'none' else cli_value
        # 11-29 (user): a CLI --pos_corr_model that differs from v1's recorded one (incl. ANY gauge / gauge_ref
        # difference) is a hard error, as in the pop fit -- v2 must project and align in v1's GDC frame
        if 'pos_corr_model' in v1_cfg:
            rec = v1_cfg['pos_corr_model'] or None
            from bp3m.hst_noise import _gdc_parts
            same = (cli is None and rec is None) or (cli is not None and rec is not None and _gdc_parts(cli) == _gdc_parts(rec))
            if not same:
                raise SystemExit(f"bp3m-v2: --pos_corr_model {cli_value!r} differs from the v1 alignment's recorded {rec!r} "
                                 f"(GDC base / tag / MLP / gauge mode / gauge_ref); re-align v1 for another correction")
            return rec
        return cli
    if 'pos_corr_model' in v1_cfg:
        return v1_cfg['pos_corr_model'] or None
    try:
        from bp3m_run import _config_value
        val = _config_value('pos_corr_model')
    except Exception:
        val = None
    print(f"  WARNING: bp3m-v2: the v1 run_config.json records no pos_corr_model: config.toml default {val!r} (pre-11-28)")
    return val


def inherit_pos_err_floor(v1_cfg: dict, requested):
    """12-23 (audit section 2 / T9 / ALN-08): the v2 position-error floor IS its v1 alignment's recorded one.
    Not recorded -> SystemExit (it was guessed as 0.05 px); requested and different -> SystemExit (v2 on other settings than
    its v1).  An old v1 that recorded 0.05 keeps 0.05: the 0.01 px default applies to NEW v1 alignments only."""
    rec = v1_cfg.get('pos_err_floor')
    if rec is None:
        raise SystemExit("v2: the v1 run_config.json records no pos_err_floor, so the floor of the alignment this run builds "
                         "on is unknown. Re-run the v1 alignment (it records the floor), do not guess one here.")
    rec = __import__('bp3m.hst_noise', fromlist=['single_floor']).single_floor(rec, 'bp3m-v2')     # 12-27: per-telescope record = clear stop
    if requested is not None and abs(float(requested) - rec) > 1e-12:
        raise SystemExit(f"v2: --pos_err_floor {requested} differs from the v1 alignment's recorded {rec} px. v2 must use its "
                         f"v1's settings; re-run v1 with the floor you want.")
    if requested is None:
        print(f"  pos_err_floor not specified — using v1 value: {rec}")
    return rec


def main():
    parser = argparse.ArgumentParser(
        prog='bp3m-v2',
        description='Iterative BP3M v2 + master crossmatch pipeline.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Field ──────────────────────────────────────────────────────────────────
    parser.add_argument('--name', required=True,
                        help='Target name — must match the field directory created by bp3m '
                             '(spaces are replaced with underscores, e.g. "Leo I" → Leo_I)')
    parser.add_argument('--output_dir', type=str, default='.',
                        help='Root output directory (default: current directory)')

    # ── Iteration control ──────────────────────────────────────────────────────
    parser.add_argument('--n_refine', type=int, default=1,
                        help='Number of (v2 BP3M → crossmatch) cycles to run')
    parser.add_argument('--skip_initial_crossmatch', action='store_true',
                        help='Skip step 1 (initial crossmatch); use existing master catalogs')
    parser.add_argument('--start_cycle', type=int, default=1,
                        help='Start at this refinement cycle number (1-based); '
                             'skips earlier cycles (useful for resuming)')

    # ── BP3M v2 parameters ─────────────────────────────────────────────────────
    parser.add_argument('--n_iter', type=int, default=None,
                        help='Maximum BP3M outer iterations per cycle (default: the v1 run\'s n_iter, else 20)')
    parser.add_argument('--n_samples', type=int, default=1000,
                        help='Posterior samples for marginalisation')
    parser.add_argument('--clip_sigma', type=float, default=None,
                        help='MAD sigma for outlier rejection (0 = disabled; default: the v1 run\'s value, else 4.5)')
    parser.add_argument('--poly_order', type=int, default=None,
                        help='Polynomial order for image transformation '
                             '(default: the v1 run\'s value from BP3M_results/run_config.json)')
    parser.add_argument('--fit_chip_offset', type=lambda s: str(s).lower() in ('1', 'true', 'yes'),
                        default=None, metavar='BOOL',
                        help='8p image model: shared linear terms + pointing + a 2-D upper-chip offset '
                             '(default: the v1 run\'s value from BP3M_results/run_config.json)')
    parser.add_argument('--prior_sigma_chip_px', type=float, default=None,
                        help='8p chip-offset prior width in px (default: per-instrument, ACS 0.08 / UVIS 0.045)')
    parser.add_argument('--pos_err_floor', type=float, default=None,
                        help='Minimum per-detection positional uncertainty in pixels, '
                             'added in quadrature (bp3m --bp3m_pos_err_floor). Default: '
                             'the v1 run\'s value from BP3M_results/run_config.json (required there; a different value is a hard error)')
    parser.add_argument('--hst_noise_model', type=str, default=None,
                        help='HST noise model (bp3m --hst_noise_model, bp3m/hst_noise.py). Default: the v1 run\'s value '
                             'from BP3M_results/run_config.json; a value that differs from the recorded one is a hard '
                             'error (11-28: v2 uses exactly the v1 settings).')
    parser.add_argument('--pos_corr_table', type=str, default=None,
                        help='Comma-separated pseudo-GDC npz table(s) (bp3m --pos_corr_table), '
                             'applied in memory at catalog load. Default: whatever the v1 run '
                             'recorded in BP3M_results/run_config.json (possibly none)')
    parser.add_argument('--pos_corr_model', type=str, default=None,
                        help='Learned GDC-correction model spec (bp3m --pos_corr_model, e.g. DIR:TAG[:noorbit]); '
                             'default: the v1 run\'s value from BP3M_results/run_config.json; "none" disables')
    parser.add_argument('--no_pos_corr_table', action='store_true',
                        help='Apply no pseudo-GDC tables even if the v1 run used some')
    parser.add_argument('--hst_enable_iter', type=int, default=5,
                        help='Outer iteration at which HST-only sources are enabled')
    parser.add_argument('--hst_max_pm_unc', type=float, default=5.0,
                        help='Global PM uncertainty cut for HST-only eligibility (mas/yr)')
    parser.add_argument('--max_pm_masyr', type=float, default=100.,
                        help='Largest proper motion (mas/yr) allowed when matching HST sources between '
                             'epochs (within-filter match radius grows by max_pm_masyr * dt). The default '
                             '100 lets chance pairings dominate sparse multi-year fields (Hydra II 2016-2020: '
                             '66%% spurious); ~10 suits distant targets')
    parser.add_argument('--hst_max_per_image', type=int, default=1000,
                        help='Per-image cap on HST-only source count')
    parser.add_argument('--hst_pm_sigma_diffuse', type=float, default=100.0,
                        help='Diffuse PM prior sigma (mas/yr) for HST-only stars in v2 '
                             'alignment (default 100)')
    parser.add_argument('--det_chi2_threshold', type=float, default=None,
                        help='Exclude (star,image) pairs with Phase-4 per-detection '
                             'chi2 above this value (suggested: 9.0 = 3sigma)')
    parser.add_argument('--sparse', action='store_true',
                        help='Use sparse Schur-complement solver')
    parser.add_argument('--no_prefilter', action='store_true',
                        help='Skip BP3M Phase-0 pre-filter pass')
    parser.add_argument('--no_influence_clip', action='store_true',
                        help="Disable test-4 Cook's D influence clipping")
    parser.add_argument('--influence_k', type=float, default=5.0,
                        help='Adaptive multiplier k for test-4 sigma_resid and scaled_D thresholds '
                             '(thresh = max(p50 + k*(p50-p16), floor); default 5.0)')
    parser.add_argument('--influence_floor_sr', type=float, default=None,
                        help='Floor for sigma_resid threshold (default: theoretical chi(2) p99 ≈ 3.03)')
    parser.add_argument('--influence_floor_sd', type=float, default=3.0,
                        help='Floor for scaled_D threshold (default 3.0)')
    parser.add_argument('--diag_influence_path', type=str, default=None,
                        help='If set, write per-detection Cook\'s D diagnostics to this CSV path')
    parser.add_argument('--soft_weights', action='store_true',
                        help='Use Student-t IRLS soft weights instead of hard tests 1-4')
    parser.add_argument('--student_t_nu', type=float, default=50.0,
                        help='Student-t degrees of freedom for soft-weight IRLS')
    parser.add_argument('--hst_align', action='store_true',
                        help='TEST (2026-10-02): HST-only detections also constrain the alignment '
                             '(diffuse PM prior: geometry only; the frame PM stays set by Gaia)')
    parser.add_argument('--visit_prealign', action='store_true',
                        help='TEST (2026-10-02): before the initial crossmatch, align Gaia-failed images to '
                             'their visit siblings on HST stars (indv/v1 anchor + header offsets) and carry '
                             'that solution (rows, covariance, pointing prior) into the crossmatch and v2 solve')
    parser.add_argument('--epoch_anchor', action='store_true',
                        help='TEST (2026-10-02): before the initial crossmatch, align exposures whose Gaia cross-match '
                             'failed or is a suspect low-N solution to the EXISTING v2 catalogue (BP3M_v2_results) '
                             'propagated to their epoch (offset vote + clipped affine on HST stars); the solutions '
                             'replace the source-run ones in the crossmatch and v2 solve.  Run after a first v2 pass.')
    parser.add_argument('--exclude_2p_from_alignment', action='store_true', default=None,
                        help='Exclude 2-parameter Gaia stars from the alignment solve '
                             '(they still contribute to their own astrometric posteriors).  Default: the v1 run\'s '
                             'value (11-28; a differing value is a hard error)')
    parser.add_argument('--bp3m_results_name', type=str, default=None,
                        help='v1 alignment directory to start from (BP3M_results_<sfx>); the v2 products go to '
                             'BP3M_v2_results_<sfx> and hst_xmatch_<sfx> (the field\'s default v2 products are not touched)')
    parser.add_argument('--v2_suffix', type=str, default=None,
                        help='Write BP3M_v2_results_<suffix> and hst_xmatch_<suffix> (default: the suffix of '
                             '--bp3m_results_name, i.e. none for BP3M_results).  For check runs that must not touch the '
                             'field\'s v2 products.')
    parser.add_argument('--ack_legacy_reference_domain', action='store_true',
                        help='Acknowledge that the v1 run_config predates the Gaia reference-domain record while this run '
                             'applies the cut (11-28, audit A9: hard error otherwise)')
    parser.add_argument('--no_gaia_field_modes', action='store_true',
                        help='11-30: run without the REQUIRED Gaia field modes (tests / reproducing older v1 runs only; recorded)')

    # ── Crossmatch parameters ──────────────────────────────────────────────────
    parser.add_argument('--match_n_sigma', type=float, default=5.0,
                        help='Match radius in units of combined positional sigma')
    parser.add_argument('--mag_n_sigma', type=float, default=3.0,
                        help='Magnitude match threshold in units of combined photometric sigma')
    parser.add_argument('--mag_floor', type=float, default=0.10,
                        help='Minimum magnitude tolerance regardless of photometric error (mag)')
    parser.add_argument('--min_detections', type=int, default=2,
                        help='Minimum detections for a source to appear in the master catalog')
    parser.add_argument('--cross_filter_radius_mas', type=float, default=200.,
                        help='Match radius for cross-filter association (mas)')
    parser.add_argument('--no_final_align', action='store_true',
                        help='Do NOT run the closing alignment on the final master catalog. '
                             'By default bp3m-v2 ends with an alignment so that BP3M_v2_results '
                             'refers to the rows of the master_combined_v2.csv left on disk '
                             '(the refinement crossmatch rewrites that file and re-indexes the '
                             'HST-only sources; without the closing alignment the two disagree '
                             'and bp3m-pop-fit-v2 / the selection notebook mis-identify stars).')
    parser.add_argument('--align_only', action='store_true',
                        help='Only run the alignment on the existing master_combined_v2.csv '
                             '(no crossmatch before or after). Use it to bring an older '
                             'BP3M_v2_results back in step with its master catalog.')
    parser.add_argument('--gaia_csv', default=None,
                        help='Gaia catalog CSV for Gaia recovery (auto-detected if not given)')
    parser.add_argument('--gaia_csv_override', nargs='+', default=None,
                        help='Gaia CSV override; default: the one recorded by the v1 alignment (a different value is a hard error)')
    parser.add_argument('--gaia_model', default=None,
                        help='Gaia error / systematics model (bp3m/gaia_model.py); default: the one recorded by the v1 '
                             'alignment (BP3M_results/run_config.json).  A different value is a hard error.')
    parser.add_argument('--no_save_detections', action='store_true',
                        help='Skip saving per-filter detection catalogs')
    parser.add_argument('--phase4_outlier_sigma', type=float, default=3.5,
                        help='Per-detection chi2 sigma threshold for Phase 4 outlier rejection')
    parser.add_argument('--zp_max_corr', type=float, default=None,
                        help='Max ZP correction to apply (mag). Default: 0.0 when pre-measured ZP exists, 3.0 otherwise')
    parser.add_argument('--stop_after_gaia_residuals', action='store_true',
                        help='Print Phase 1+2 Gaia match residuals then exit (for debugging pointing offsets)')

    args = parser.parse_args()

    output_dir = Path(args.output_dir).expanduser()
    field      = args.name.replace(' ', '_')
    field_dir  = output_dir / field

    if not field_dir.exists():
        print(f"Error: field directory not found: {field_dir}")
        print(f"  (looked for '{field}' — make sure --name matches what bp3m used)")
        sys.exit(1)

    from bp3m.pipeline.hst_catalog_crossmatch import run_hst_crossmatch
    from bp3m.pipeline.run_alignment_v2 import run_alignment_v2

    # 11-28 (audit A12): a suffixed v1 (--bp3m_results_name) -> suffixed v2 / cross-match directories
    from bp3m.pipeline import result_dirs as _rd
    if not args.bp3m_results_name:     # 12-02 (user): no v1 named -> the release's v1 (BP3M_results / BP3M_results_dr4)
        from bp3m import gaia_release as _gr_v2
        args.bp3m_results_name = _gr_v2.default_upstream(field_dir, 'BP3M_results')
    _rd.set_from_v1(args.bp3m_results_name, args.v2_suffix)
    bp3m_v1_dir = field_dir / _rd.v1()
    bp3m_v2_dir = field_dir / _rd.v2()
    xmatch_dir  = field_dir / _rd.xmatch()
    if args.bp3m_results_name or args.v2_suffix:
        print(f"  --bp3m_results_name / --v2_suffix: v1 {bp3m_v1_dir.name} -> v2 {bp3m_v2_dir.name}, cross-match {xmatch_dir.name}")
        if not bp3m_v1_dir.is_dir():
            raise SystemExit(f"bp3m-v2: {bp3m_v1_dir} does not exist")
    if args.ack_legacy_reference_domain:
        import os as _os_ack
        _os_ack.environ['BP3M_ACK_LEGACY_REFERENCE_DOMAIN'] = '1'
    if args.no_gaia_field_modes:
        import os as _os_nm
        _os_nm.environ['BP3M_NO_GAIA_FIELD_MODES'] = '1'      # read by gaia_model.require_field_modes (11-30)

    # Default poly_order / pos_err_floor to whatever v1 used, if not explicitly
    # specified, so the v2 solve sees the same per-detection error model.
    _v1_cfg_path = bp3m_v1_dir / 'run_config.json'
    _v1_cfg = {}
    if _v1_cfg_path.exists():
        import json as _json
        _v1_cfg = _json.load(open(_v1_cfg_path))
        __import__('bp3m.gaia_release', fromlist=['adopt_upstream']).adopt_upstream(_v1_cfg, 'bp3m-v2', f'v1 ({bp3m_v1_dir.name})')
    # 11-28 (fix 3): the v1 alignment's result-affecting BP3M_* environment and model files must be this run's
    from bp3m import run_provenance as _prov
    _prov.announce_gaia_env('bp3m-v2')
    _prov.check_upstream(_v1_cfg if _v1_cfg_path.exists() else None, 'bp3m-v2', f'v1 ({bp3m_v1_dir.name})')
    # 11-29 (decision 9): the cross-match files the v1 alignment read (run_config match_files), sha256-checked
    if _v1_cfg_path.exists():
        from bp3m import match_files as _mfv
        if _mfv.use_recorded(_v1_cfg_path, 'bp3m-v2'):
            _mfv.check_recorded_sha('bp3m-v2')
    from bp3m.gaia_model import resolve_inherited, resolve_inherited_files
    resolve_inherited_files(args.gaia_csv_override, _v1_cfg if _v1_cfg_path.exists() else None, 'bp3m-v2', f'v1 ({bp3m_v1_dir.name})')
    resolve_inherited(args.gaia_model, _v1_cfg if _v1_cfg_path.exists() else None, 'bp3m-v2', f'v1 ({bp3m_v1_dir.name})')
    # 11-28: HST noise model / prior model / sibling prior = exactly the v1 alignment's (recorded in its run_config);
    # an explicit --hst_noise_model (or environment value) that differs is a hard error.  v1 run_configs from before
    # 11-28 do not record them: pre-11-28 behaviour (noise: --hst_noise_model else none; prior model: none; sibling:
    # off) with a WARNING that they could not be verified.
    args.hst_noise_model = inherit_hst_settings(_v1_cfg, args.hst_noise_model)['hst_noise_model']
    args.pos_corr_model = resolve_pos_corr_model(_v1_cfg, args.pos_corr_model)   # 11-28 (H14): recorded null = none
    args.pos_err_floor = inherit_pos_err_floor(_v1_cfg, args.pos_err_floor)     # 12-23: never guessed, never different
    for _key, _default in (('poly_order', 1), ('pos_corr_table', None),
                           ('fit_chip_offset', False),
                           ('n_iter', 20), ('clip_sigma', 4.5)):
        if getattr(args, _key) is None:
            if _key in _v1_cfg:
                setattr(args, _key, _v1_cfg[_key])
                print(f"  {_key} not specified — using v1 value: {getattr(args, _key)}")
            else:
                setattr(args, _key, _default)
                print(f"  {_key} not specified and not in v1 run_config.json — defaulting to {_default}")
    if str(args.pos_corr_model).lower() == 'none':
        args.pos_corr_model = None
    # 11-28 (H7 / H10): the inherited noise / prior models against this run's correction (full spec)
    from bp3m.hst_prior import check_models_consistent as _hp_models_check
    try:
        _hp_models_check(args.pos_corr_model)
    except ValueError as _e_hm:
        raise SystemExit(f'bp3m-v2: {_e_hm}')
    # 11-28 (fix 2): the v1 fit settings and QSO anchors
    _v1_fit = inherit_v1_fit_settings(_v1_cfg, args.exclude_2p_from_alignment)
    _v1_qso = v1_qso_anchor_files(_v1_cfg)
    print("  v1 fit settings: " + ", ".join(f"{k}={v}" for k, v in _v1_fit.items())
          + f"; QSO anchors: {_v1_qso or 'none'}")
    if args.no_pos_corr_table:
        args.pos_corr_table = None
        print("  --no_pos_corr_table: pseudo-GDC tables disabled")
    elif args.pos_corr_table:
        _missing = [t for t in str(args.pos_corr_table).split(',') if t.strip() and not Path(t.strip()).exists()]
        if _missing:
            print(f"Error: pos_corr_table file(s) not found: {_missing}")
            sys.exit(1)

    # Alignment priors: the v1 run's prior hyperparameters (incl. the tight GDC-corrected set) unless
    # given here (2026-10-02, user: v2 must use what v1 used).  run_alignment_v2 still applies the
    # corrected skew width when a model is set and v1 recorded nothing.
    # 11-27: the v1 CLI-level widths (None -> per-image meta / --hst_prior_model); pre-11-27 runs: the resolved values (old behaviour)
    _hp = (_v1_cfg['prior_hyperparams_cli'] if 'prior_hyperparams_cli' in _v1_cfg else _v1_cfg.get('prior_hyperparams')) or {}
    # (hst_prior_model / hst_sibling_prior: set above from v1 by inherit_settings, 11-28)
    _prior_kw = {k_out: _hp[k_in] for k_in, k_out in (
        ('sigma_rot_deg', 'prior_sigma_rot_deg'), ('sigma_scale', 'prior_sigma_scale'),
        ('sigma_skew', 'prior_sigma_skew'), ('sigma_pointing_mas', 'prior_sigma_pointing'),
        ('sigma_pair_rot_deg', 'prior_sigma_pair_rot_deg'), ('sigma_pair_scale', 'prior_sigma_pair_scale'),
        ('sigma_pair_skew', 'prior_sigma_pair_skew'), ('sigma_pair_pointing_mas', 'prior_sigma_pair_pointing'),
        ('use_pair_prior', 'use_pair_prior')) if _hp.get(k_in) is not None}
    if args.prior_sigma_chip_px is None and _hp.get('sigma_chip_px') is not None:
        args.prior_sigma_chip_px = _hp['sigma_chip_px']
    if _prior_kw:
        print("  alignment priors from v1: " + ", ".join(f"{k}={v}" for k, v in _prior_kw.items()))
    _min_split = _v1_cfg.get('min_stars_split_ccd')

    crossmatch_kwargs = dict(
        field_dir                = field_dir,
        output_dir               = xmatch_dir,
        gaia_csv                 = Path(args.gaia_csv) if args.gaia_csv else None,
        match_n_sigma            = args.match_n_sigma,
        mag_n_sigma              = args.mag_n_sigma,
        mag_floor                = args.mag_floor,
        min_detections           = args.min_detections,
        cross_filter_radius_mas  = args.cross_filter_radius_mas,
        max_pm_masyr             = args.max_pm_masyr,
        save_detections          = not args.no_save_detections,
        phase4_outlier_sigma     = args.phase4_outlier_sigma,
        anchor_bp3m_dir              = bp3m_v1_dir if bp3m_v1_dir.exists() else None,
        zp_max_corr                  = args.zp_max_corr,
        stop_after_gaia_residuals    = args.stop_after_gaia_residuals,
    )

    from bp3m.pipeline.run_alignment import telescopes_of_image_names
    bp3m_kwargs = dict(
        v1_image_names=_v1_cfg.get('image_names'),
        require_telescopes=telescopes_of_image_names(_v1_cfg.get('image_names')),      # 12-27 (audit review 241)
        output_dir           = output_dir,
        field_name           = field,
        n_iter               = args.n_iter,
        n_samples            = args.n_samples,
        clip_sigma           = args.clip_sigma,
        poly_order           = args.poly_order,
        fit_chip_offset      = bool(args.fit_chip_offset),
        prior_sigma_chip_px  = args.prior_sigma_chip_px,
        pos_err_floor        = args.pos_err_floor,
        pos_corr_table       = args.pos_corr_table,
        pos_corr_model       = args.pos_corr_model,
        use_sparse           = args.sparse,
        no_prefilter         = args.no_prefilter,
        hst_enable_iter      = args.hst_enable_iter,
        hst_max_pm_unc       = args.hst_max_pm_unc,
        hst_max_per_image    = args.hst_max_per_image,
        hst_pm_sigma_diffuse = args.hst_pm_sigma_diffuse,
        det_chi2_threshold   = args.det_chi2_threshold,
        use_influence_clip   = not args.no_influence_clip,
        influence_k          = args.influence_k,
        influence_floor_sr   = args.influence_floor_sr,
        influence_floor_sd   = args.influence_floor_sd,
        diag_influence_path  = args.diag_influence_path,
        use_soft_weights              = args.soft_weights,
        student_t_nu                  = args.student_t_nu,
        min_stars_split_ccd           = _min_split,
        hst_align                     = args.hst_align,
        qso_anchors_files             = _v1_qso,
        inherited                     = dict(_v1_fit, qso_anchors_files=_v1_qso, pos_corr_model=args.pos_corr_model),
        **_v1_fit,
        **_prior_kw,
    )

    if args.align_only:
        args.skip_initial_crossmatch = True
        args.n_refine = 0
        print("--align_only: aligning on the existing master_combined_v2.csv, no crossmatch")

    # ── Step 0: visit pre-alignment of Gaia-failed images (opt-in) ─────────────
    from bp3m.pipeline.visit_prealign import run_visit_prealign, set_prealign_enabled, run_epoch_anchor
    if (args.visit_prealign or args.epoch_anchor) and (args.bp3m_results_name or args.v2_suffix):
        print("  NOTE: visit prealign / epoch anchoring use the suffixed directories "
              f"({xmatch_dir.name}/prealign, {bp3m_v2_dir.name})")
    if args.visit_prealign:
        print(f"\n# Step 0: visit pre-alignment (Gaia-failed images -> visit siblings, HST stars)")
        run_visit_prealign(field_dir, bp3m_v1_dir)
    elif not args.epoch_anchor:
        set_prealign_enabled(field_dir, False)
    if args.epoch_anchor:
        print(f"\n# Step 0b: epoch anchoring (failed / suspect low-N cross-matches -> v2 catalogue at their epoch)")
        run_epoch_anchor(field_dir, bp3m_v2_dir)

    # ── Step 1: initial crossmatch ─────────────────────────────────────────────
    if not args.skip_initial_crossmatch:
        print(f"\n{'#'*60}")
        print(f"# Step 1: initial master crossmatch  (using BP3M_results/)")
        print(f"{'#'*60}")
        if not bp3m_v1_dir.exists():
            print(f"Error: BP3M_results/ not found at {bp3m_v1_dir}")
            print("Run the initial bp3m alignment first, or use --skip_initial_crossmatch")
            sys.exit(1)
        run_hst_crossmatch(**crossmatch_kwargs, bp3m_results_dir=bp3m_v1_dir,
                           cycle_id=0)
    else:
        print(f"\nSkipping initial crossmatch (--skip_initial_crossmatch).")
        v2_csv = xmatch_dir / 'master_combined_v2.csv'
        if not v2_csv.exists():
            print(f"Error: expected {v2_csv} but it does not exist.")
            sys.exit(1)

    # ── Refinement cycles ──────────────────────────────────────────────────────
    for cycle in range(1, args.n_refine + 1):
        if cycle < args.start_cycle:
            print(f"\nSkipping cycle {cycle} (--start_cycle={args.start_cycle}).")
            continue

        print(f"\n{'#'*60}")
        print(f"# Refinement cycle {cycle}/{args.n_refine}")
        print(f"{'#'*60}")

        print(f"\n--- Step 2 (cycle {cycle}): BP3M v2 alignment ---")
        run_alignment_v2(**bp3m_kwargs)

        print(f"\n--- Step 3 (cycle {cycle}): master crossmatch (using BP3M_v2_results/) ---")
        run_hst_crossmatch(**crossmatch_kwargs, bp3m_results_dir=bp3m_v2_dir,
                           cycle_id=cycle)

    # ── Closing alignment ─────────────────────────────────────────────────────
    # Step 3 rewrote master_combined_v2.csv: its row set (and therefore the
    # synthetic HST-only ids -(row+1)) differs from the catalog the last
    # alignment used, and BP3M_v2_results would no longer index the master on
    # disk (2026-09-16: every field affected; And_VII pop-fit exploded).  End
    # with an alignment on the final catalog so the two always agree.
    if (args.n_refine >= args.start_cycle and args.n_refine > 0 and not args.no_final_align) \
            or args.align_only:
        print(f"\n--- Closing alignment on the final master_combined_v2.csv ---")
        run_alignment_v2(**bp3m_kwargs)
    # provenance: hard-link the master the results refer to next to them
    try:
        import os as _os
        _snap = bp3m_v2_dir / 'master_combined_v2_aligned.csv'
        if _snap.exists() or _snap.is_symlink():
            _snap.unlink()
        # a real copy, not a hard link: a later crossmatch rewrites master_combined_v2.csv in
        # place and would silently change the snapshot of the catalog these results index
        import shutil as _shutil
        _shutil.copy2(xmatch_dir / 'master_combined_v2.csv', _snap)
    except Exception as _exc:
        print(f"  WARNING: could not snapshot master_combined_v2.csv into BP3M_v2_results: {_exc}")


    # Save the command only on successful completion so interrupted runs
    # do not overwrite the record of the last successful invocation.
    import sys as _sys, shlex as _shlex
    from datetime import datetime as _datetime
    _cmd_file = bp3m_v2_dir / 'bp3m_v2_command.txt'
    _cmd_file.parent.mkdir(parents=True, exist_ok=True)
    _cmd_file.write_text(
        f"# {_datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        + ' '.join(_shlex.quote(a) for a in _sys.argv) + '\n'
    )

    print(f"\n{'#'*60}")
    print(f"# Done.")
    print(f"#   Results: {bp3m_v2_dir}")
    print(f"#   Catalog: {xmatch_dir / 'master_combined_v2.csv'}")
    print(f"{'#'*60}")


if __name__ == '__main__':
    main()
