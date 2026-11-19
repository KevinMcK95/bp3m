# GD-1 CFHT MegaCam catalogue — release r1 (2026-10-29)

This release is every source detected in the CFHT MegaCam imaging of the GD-1 field. It contains proper motions from
multi-epoch MegaCam astrometry, optionally with SDSS DR17 single-epoch positions; external photometry; Gaia DR3
cross-matches; and the production GD-1 member selection.

- One row per source: **41,847,136** sources.
- **10,791,322** sources have a proper motion.
- Footprint: φ1 ≈ −67° to +9° along GD-1 (Koposov et al. 2010 frame), |φ2| up to a few degrees.

| File | Contents |
|---|---|
| `gd1_megacam_r1.parquet` | The catalogue (zstd Parquet, 150 columns, 10.2 GB). |
| `members_r1.csv` | The 2,296 production members (`sel_member`): all catalogue columns. |
| `exposures_r1.csv` | Every MegaCam exposure used: id, epoch, band, pointing centre, airmass, era. This is the input for coverage and selection-function modelling. |
| `summary_r1.json` | Counts: rows, PMs, PM provenance classes, exposures per era and band. |

## How the measurements were made

### Astrometry

Each MegaCam exposure (2,778 frames, 2003–2025) was mapped to Gaia DR3 at its own epoch:
- per-CCD polynomial distortion maps;
- a differential-chromatic-refraction (DCR) term along the parallactic direction, as a spline in Legacy Surveys DR10 observed g−z colour.

Only a fixed **70% hash subset of Gaia stars** (`gaia_fit_half = True`) was used to calibrate any frame. The other 30% are held out of every calibration and validate the proper motions.

Detections of one source are linked across epochs. For each source a linear motion is fitted with generalised least squares:
- parameters: x0, y0, μx, μy, plus a DCR-colour nuisance term that is marginalised;
- inputs: the full 2×2 covariance of each detection;
- one 5σ per-detection clip.

**No Gaia position or PM enters any source's fit.** For Gaia stars in the 70% calibration set, the MegaCam PM is still pulled toward Gaia through the frame maps, so treat them as not independent of Gaia.

### SDSS DR17 first epoch

SDSS r-band drift-scan positions (2003–2008), each recalibrated to Gaia DR3:
- per-field quadratic plus per-run colour term;
- the same 70/30 Gaia split;
- error model validated on the held-out stars and on repeat detections down to r = 23.

These enter the PM fit as extra detections, with one SDSS run treated as one image.

### Photometry

Inverse-variance mean SExtractor PSF magnitudes per band and filter generation:
- `*_old` = before 2015 (MegaCam MP96x1 filters);
- `*_new` = 2015 and later (MP96x2 filters).

Every frame and CCD has its own zero point, calibrated against Legacy Surveys DR10 PSF stars:
- colour terms per band × filter generation × LS region;
- re-centred so that the median over Elixir-calibrated CCDs is zero. Magnitudes are therefore the Elixir MegaCam AB natural system on average, with LS DR10 setting each frame's and CCD's relative zero point;
- per-CCD calibrator scatter is 0.016 mag;
- CCDs without enough calibrators contribute **no** photometry; nothing is filled in.

CFHT magnitudes are **observed, not dereddened**. External photometry (`ls_*0`, `sd_*0`) **is** dereddened.

### Member selection (production, GD-1 track from this data)

A source is a **candidate** (`sel_candidate`) if it passes both:
- **PM cut:** inside a track-following PM box with the error-scaled PM (`sel_pm_tboxe`);
- **colour cut:** passes every available colour–magnitude/colour–colour locus, with at most one failure when at least three colours exist (`sel_phot_tol1u`).

It must also lie within |Δφ2| < 3° (`sel_sky_region`). A **member** (`sel_member`) is a candidate with |Δφ2| < 0.25° of the track.

`sel_*` columns are filled only for point-like sources with r0 16–24.5 inside the selection's φ1 range that pass at least one PM box. Everywhere else they are NaN or False. The background is estimated per sky bin from off-stream control regions. Members are therefore a high-likelihood sample, not a pure one: expect roughly 430 background stars among the 2,296 (`full/select_final_v2p/scores.csv`).

## Proper-motion provenance

| Column | Meaning |
|---|---|
| `pm_src` | Bitmask of what entered the fit: 1 = MegaCam early (< 2014), 2 = MegaCam mid (2014–2017.5), 4 = MegaCam CFIS (≥ 2017.5), 8 = SDSS DR17, 16 = PS1 (not used in r1). 0 = source detected only in g (g frames give photometry, not astrometry). |
| `megacam_multi_era` | Detections in at least two of the three MegaCam eras. |
| `n_det_early`, `n_det_mid`, `n_det_cfis` | MegaCam r/i detections in the PM fit, per era. |
| `n_det_r`, `n_det_i` | The same detections, per band. |
| `n_det_sdss`, `n_det_ps1` | External detections in the fit. |
| `n_det_ri` | Total detections in the fit, including SDSS. |
| `span`, `span_cfht` | Epoch span of all detections, and of the MegaCam detections only (yr). |
| `n_season`, `n_season_cfht` | Distinct years with detections. |
| `epoch_first`, `epoch_last` | First and last epoch. |
| `pm_err_class` | PM error-validation class: `cfht` (no SDSS), `cfht+sdss` (SDSS plus at least 0.5 yr of MegaCam), `sdss+1season` (SDSS plus one MegaCam season). |

A PM is fitted only when the span is at least 0.5 yr. Otherwise `pmra`/`pmdec` are NaN and only the position is fitted.

## Errors — important

`pm_cxx`, `pm_cyy`, `pm_cxy` are the **formal** fit covariances (mas²/yr²). Validation against held-out Gaia DR3 stars shows they are too small by a factor `pm_err_scale` (typically 1.1–1.5). The factor depends on PM class, span and r0, and comes from `full/pm_scale_v2p.csv`.

**Multiply the PM standard deviations by `pm_err_scale`, i.e. the covariance by its square.** The production selection does this. Beyond r ≈ 22 the scale is extrapolated (the class median), because Gaia does not reach there.

- `cov_*`: the full position–PM covariance of the fit at `t_ref` (mas, mas/yr; x = RA·cos δ). Use it to propagate positions to other epochs.
- `pm_phi1`, `pm_phi2` and `pm_phi1_var`, `pm_phi2_var`, `pm_phi1_phi2_cov`: the PM and its formal covariance rotated into the GD-1 frame. **Not corrected for solar reflex motion.**

## Columns

### Identity and position

| Column | Meaning |
|---|---|
| `gd1_id` | Unique id = (strip + 1000) × 10⁸ + mid. |
| `strip` | 1° φ1 strip that owns the source. |
| `mid` | Index within the strip. |
| `ra`, `dec` | Fitted position (deg, ICRS, Gaia DR3 frame) at epoch `t_ref`. |
| `t_ref` | Weight-mean epoch of the fit (decimal yr). |
| `ra_seed`, `dec_seed`, `t_seed` | First detection that created the source. |
| `phi1`, `phi2` | GD-1 frame coordinates (deg). |
| `ebv_sfd` | SFD98 E(B−V). |

### Astrometric fit

| Column | Meaning |
|---|---|
| `pmra`, `pmdec` | PM (mas/yr); `pmra` includes cos δ. |
| `pm_cxx`, `pm_cyy`, `pm_cxy` | Formal PM covariance (see Errors). |
| `pos_cxx` | Variance of x0 (mas²), only where a PM was fitted. |
| `cov_x0x0` … `cov_y0muy` | Full position–PM covariance at `t_ref`. |
| `chi2`, `dof` | Fit χ² and degrees of freedom (2 per detection, minus 4 if a PM was fitted, 2 otherwise). |
| `n_clipped` | Detections removed by the 5σ clip. |
| `dcr_colour` | LS g−z colour used for the DCR correction. |
| `dcr_colour_err` | Its uncertainty, used as the prior width on the fitted colour correction. |
| `dcr_colour_src` | Source of that colour: 4 LS g−z; 3 Gaia G−RP mapped; 2 SDSS g−r mapped; 1 CFHT g−r mapped; 0 strip median. |
| `dcr_dc`, `dcr_dc_err` | Fitted colour correction and its error. |
| `n_det_g_astrom` | Always 0 in r1 (g frames carry no astrometry). |

### Morphology

| Column | Meaning |
|---|---|
| `spread`, `spreaderr` | Inverse-variance mean SExtractor SPREAD_MODEL over r/i. Point sources have spread − 2·spreaderr < 0.003. |

### CFHT photometry (observed AB, calibrated per CCD)

| Column | Meaning |
|---|---|
| `{g,r,i}_{new,old}` | Mean PSF magnitude. |
| `*_err` | Its error. |
| `n_{g,r,i}_{new,old}` | Number of detections averaged. |

### Legacy Surveys DR10

The match is at the source position propagated to 2017.0 (radius 0.7″).

| Column | Meaning |
|---|---|
| `ls_sep` | Match separation. |
| `ls_{g,r,i,z}0`, `ls_w10`, `ls_w20` | Dereddened magnitudes (`mw_transmission`), with `*_err` and `*_snr`. |
| `ls_type`, `ls_release`, `ls_maskbits`, `ls_fracflux_r`, `ls_shape_r`, `ls_ebv` | As in DR10. Release 9011 = north (no i band); 10000 = south. |

### SDSS DR17 photometry

The match is at 2003.0 (radius 1″).

| Column | Meaning |
|---|---|
| `sd_{u,g,r,i,z}0` | Dereddened PSF magnitudes, with `*_err`. |
| `sd_type`, `sd_clean` | As in SDSS; −1 = no match. |

### Gaia DR3

| Column | Meaning |
|---|---|
| `gaia_id` | Gaia DR3 source_id; −1 = no match. |
| `gaia_*` | Published DR3 values. No zero-point correction or error inflation is applied. |
| `gaia_fit_half` | True = this star helped calibrate the frames (see Astrometry). |

### Selection

| Column | Meaning |
|---|---|
| `sel_dphi2` | φ2 offset from the track (deg). |
| `sel_r0` | Dereddened r used by the selection (CFHT r, else LS r). |
| `sel_Mr` | sel_r0 minus the track distance modulus. |
| `sel_dmu_phi1`, `sel_dmu_phi2` | Best single PM (Gaia if more precise, else error-scaled MegaCam) minus the track PM, reflex-corrected (mas/yr). |
| `sel_pm_sig` | Error of that PM. |
| `sel_pm_box` / `sel_pm_tbox` / `sel_pm_tboxe` | PM selections: fixed box / track box / track box with errors (production). |
| `sel_phot_all` | Passes every colour locus. |
| `sel_phot_tol1u` | At most one locus failure (production). |
| `sel_phot_tol1u_heldout_loci` | The same, with loci fitted on the other half of the sky (overfitting check). |
| `sel_onstream_region` / `sel_offstream_region` / `sel_sky_region` | \|Δφ2\| < 0.25 / 0.75–3 (minus the spur box) / < 3 deg. |
| `sel_candidate`, `sel_member` | See Member selection. |

## Selection effects to model

1. **Depth and epoch coverage vary strongly with position.** The MegaCam programmes differ (early CFHTLS/legacy, 2014–2017 programmes, CFIS from 2017). `exposures_r1.csv` gives every exposure's centre, epoch and band (MegaCam field of view about 1° × 1°). `pm_src` and the per-era counts show what each source had.
2. **PM availability:**
   - 19.0M sources are CFIS-only (`pm_src = 4`). 16.5M of them have no PM (CFIS span < 0.5 yr); 2.4M have a short-baseline CFIS-only PM.
   - SDSS extends many PMs to 15–20 yr baselines, but only to SDSS depth (r ≈ 22–23).
3. **Photometric completeness:**
   - Each CCD's photometry needs at least 10 LS DR10 calibrators. 549 of 106,482 CCDs fail this and contribute no photometry.
   - 24 frames have empty catalogues.
4. **LS DR10 north/south boundary:** colours differ at the 0.01–0.1 mag level across the north/south boundary (`ls_release`), and LS-North has no i band.

## Changes before r1

- **2026-10-29:** 103 frames had been processed without an Elixir photometric zero point (fallback zero point, about 1.3 mag too bright). Every frame is now calibrated per CCD against LS DR10. Proper motions are unchanged by the fix (99.9% move by < 0.1σ). The member list changed by −94 / +58, mostly at φ1 −15 to −12, and the on-stream background fell by 6%.
- PS1 DR2 epochs are being tested (pilot region only) and are **not** included.

Contact: Kevin McKinnon. Pipeline scripts: `cfht_sextractor/gd1/scripts/` (`build_full_v2.py`, `photcal_frames.py`, `calib_sdss.py`, `gd1_full_splithalf.py`, `make_release.py`).
