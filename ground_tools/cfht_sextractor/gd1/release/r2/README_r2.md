# GD-1 CFHT MegaCam proper-motion catalogue — release r2 (2026-11-17)

Every source in the CFHT MegaCam GD-1 field that has a proper motion: **10,794,101 sources**, one row each.
Release r1 (2026-10-29, `../r1/`) held all 41.8 M detected sources with the older calibrate-then-fit astrometry; r2 holds only sources with a
PM, from the current **joint solve**.

| File | Contents |
|---|---|
| `gd1_megacam_pm_r2.parquet` | The catalogue (zstd Parquet, 189 columns, 7.4 GB). |
| `members_r2.csv` | The 2,667 production members (`sel_member`), all columns. |
| `exposures_r2.csv` | Every MegaCam exposure used: id, epoch, band, pointing, airmass, era. |
| `summary_r2.json` | Counts and provenance of this build. |

Built by `scripts/make_release_r2.py` (job log `../make_release_r2.log`).

## Which sources are included

A row is written if the source has either:
- **a joint-solve PM** (`has_joint_pm = True`): **10,754,686** sources; or
- **only a Gaia DR3 PM** (`has_joint_pm = False`): **39,415** Gaia stars the joint solve left without an active solution. Their PM is in
  `gaia_pmra / gaia_pmdec` (and `pmra / pmdec` are NaN). They are included because the production member selection uses their Gaia PMs
  (147 selection rows, 10 members).

## Astrometry: joint solve B1r3

MegaCam exposures (2,778 frames, 2003–2025), SDSS DR17 r-band drift-scan positions (2003–2008) and corrected Gaia DR3 (systematics model real3,
with the correlated field modes) are fitted **jointly**: every frame's distortion and every star's position, PM and parallax at once (25 tiles
along the stream, runs listed in `summary_r2.json`).

- Positions `ra, dec` (deg) are at epoch `t_ref` = 2016.0.
- `pmra` (= μα cos δ), `pmdec` in mas/yr; covariance `pm_cxx, pm_cyy, pm_cxy` in (mas/yr)²: the **total** covariance, including the frame
  calibration uncertainty and the Gaia field modes. `pm_cxx_cond / pm_cyy_cond` are the same **without** the frame part.
- Parallax `plx` (mas), `plx_var`, and `pmra_plx_cov, pmdec_plx_cov`.
  - The PM is **marginal over parallax**. Non-Gaia stars have a parallax prior N(0, 1 mas²).
  - For a PM at an assumed parallax w0 (e.g. 1/d for GD-1): pm + C_pm,plx / plx_var × (w0 − plx).
  - Its covariance is given as `pm_cxx_plxfix, pm_cyy_plxfix, pm_cxy_plxfix`, and in the GD-1 frame as `pm_phi*_var_plxfix`.
- `pos_cxx`, `cov_x0x0 / y0y0 / x0y0`, `cov_x0mux …`: position and position–PM covariances at 2016.0.
- `pm_phi1` (= μφ1 cos φ2), `pm_phi2` and their covariance `pm_phi1_var, pm_phi2_var, pm_phi1_phi2_cov`: the PM rotated to the GD-1 frame
  (Koposov et al. 2010). **Not** corrected for the solar reflex motion.
- `phi1, phi2`: GD-1 frame coordinates (deg).
- PM errors are calibrated per detection, so `pm_err_scale = 1`. `pm_err_class` is cfht / cfht+sdss / sdss+1season.
- **Gaia stars:** `j_gaia_prior = True` marks calibrators whose joint PM **combines** Gaia and ground data, so it is not independent of Gaia.
  `gaia_fit_half` marks the 70 % hash subset of Gaia stars used to calibrate; the other 30 % are held out.
- Fit diagnostics: `chi2, dof, n_clipped, j_active, j_n_used, j_match`.
  - `j_match`: 2 = same source seed, 1 = matched by position, 0 = unmatched.
- `v3_pmra, v3_pmdec, v3_pm_c*`: the previous (calibrate-then-fit, v3 + PS1) PMs, for comparison only.

### Provenance

| Column | Meaning |
|---|---|
| `pm_src` | Bitmask of what entered the PM: 1 = MegaCam early (< 2014), 2 = mid (2014–2017.5), 4 = CFIS (≥ 2017.5), 8 = SDSS DR17, 16 = PS1. Rebuilt from the detection counts (same convention as r1). |
| `pm_fit` | Fit label: `joint_B1r3` (joint PM) or `none`. |
| `n_det_early / mid / cfis`, `n_det_r / i`, `n_det_sdss`, `n_det_ps1`, `n_det_ri` | Detections per era / band / survey in the PM fit. |
| `span`, `span_cfht`, `n_season`, `n_season_cfht`, `epoch_first`, `epoch_last` | Time coverage. |
| `megacam_multi_era` | MegaCam detections in at least two eras. |
| `dcr_colour`, `dcr_colour_err`, `dcr_colour_src`, `dcr_dc`, `dcr_dc_err` | Colour used for the differential chromatic refraction term, and the fitted term. |

## Photometry (all magnitudes with errors)

- **CFHT MegaCam** `g_new, r_new, i_new` (filter generation MP96x2, 2015+) and `g_old, r_old, i_old` (MP96x1, before 2015), with `*_err` and
  `n_*` (number of measurements).
  - Inverse-variance mean SExtractor PSF magnitudes.
  - Each frame and CCD has its own zero point from Legacy Surveys DR10 stars, anchored to Elixir.
  - **Observed, not dereddened.**
  - g and i are joined from the photometry-calibrated v2p build by source id. They are identical to r1, and CFHT r agrees exactly between the
    two builds; both were checked.
  - CFIS-only areas have no CFHT g / i.
- **Legacy Surveys DR10** `ls_g0, ls_r0, ls_i0, ls_z0, ls_w10, ls_w20` (**dereddened**), `ls_*_err`, `ls_*_snr`, `ls_type`, `ls_maskbits`, …
- **SDSS DR17** `sd_u0 … sd_z0` (**dereddened**), `sd_*_err`, `sd_type`, `sd_clean`.
- **Pan-STARRS1 DR2** `ps_g … ps_y` (as published), `ps_*_err`, quality flags.
- **Gaia DR3** `gaia_phot_g_mean_mag`, `gaia_phot_bp_mean_mag`, `gaia_phot_rp_mean_mag`, `gaia_bp_rp`, plus the Gaia astrometry `gaia_ra … gaia_pmdec_error`,
  `gaia_parallax(_error)`, `gaia_ruwe`, `gaia_astrometric_params_solved`, `gaia_astrometric_excess_noise_sig`.
- `ebv_sfd`: SFD reddening.  `spread`, `spreaderr`: SExtractor morphology.
- `gaia_id` > 0: Gaia DR3 source_id of the match; −1 = no Gaia match.

## Member selection (production, on the joint PMs)

**There are no membership probabilities.** The production selection is a cut. The contamination is estimated statistically from control cells
(`full/select_final_joint_r3/background_k.csv`), not per star.
- `sel_candidate` = passes the PM cut (`sel_pm_tboxe`: track-following PM box widened by the PM error) and the colour cut (`sel_phot_tol1u`: all
  available colour loci, at most one failure when ≥ 3 colours), and lies within |Δφ2| < 3° (`sel_sky_region`).  **8,898** candidates.
- `sel_member` = a candidate within |Δφ2| < 0.25° of the track.  **2,667** members (identical to the production selection).
- `sel_*` values exist only for point-like sources with r0 16–24.5 in the selection's φ1 range that pass at least one PM box; elsewhere NaN / False.
  `sel_dmu_phi1 / sel_dmu_phi2` are the PM offsets from the track; `sel_pm_sig` is the PM error used.

## Identifiers

`gd1_id` = (strip + 1000) × 10⁸ + `mid`: the same identifier as in r1, so r1 and r2 rows can be joined directly. `strip` = floor(φ1).

## Known limitations

- Gaia systematics model **real3** (the final DR3 model is real4c); a real4c rerun of the joint solve is pending.
- PS1 epochs are not in the PMs (photometry only).
- The faint-end error scale (r > 23) has χ²/dof 1.3–1.5 in the joint solve: errors there may be somewhat under-quoted.
