# GD-1 with CFHT: back-of-the-envelope test (2026-10-14)

Question: do deep CFHT photometry and 10+ yr CFHT-only proper motions (legacy MegaPrime 2006-2010 -> UNIONS/CFIS r
2019-2021) reveal more GD-1-like stars than Gaia DR3 alone? This is a prototype. It uses the SExtractor+PSFEx
recipe in `../README.md` and per-CCD cubic maps to Gaia DR3 at each frame's epoch, not the collaborators'
distortion model.

## Layout
| path | contents |
|---|---|
| `coverage/` | CADC footprint query (`gd1_wide_planes*.csv`, |phi2| < 6, -70 < phi1 < 10, all public g/r/i/z planes), coverage map `fig_coverage.png`, legacy pointings `legacy_pointings_region.csv`, `selected_frames.csv`, logs |
| `data/<role>/` | downloaded frames (`legacyg`, `legacyr`, `legacyi`, `cfis_r`, `deboer_g`) |
| `out/<role>/` | recipe catalogues (`<exp>.cat.ldac`, `.psf`, `.psfex.csv`, `.log`) |
| `gaia/` | Gaia DR3 boxes (half-width 1.1 deg) around every legacy pointing |
| `astrom/` | per-frame calibrated catalogues (`<exp>.fits`) and per-CCD fit QA (`<exp>.qa.csv`) |
| `analysis/` | `master.fits`, `pm_validation.csv`, `gd1_track.json`, `gd1_counts_DM*.csv`, figures |
| `isochrones/`, `dust/` | MIST v1.2 CFHT isochrones ([Fe/H] = -2.0, -2.5), SFD98 NGP map |
| `scripts/` | `query_gd1_wide.py`, `coverage.py`, `select_frames.py`, `download_all.sh`, `run_lanes.sh`, `fetch_gaia.py`/`fetch_all_gaia.sh`, `calib_frame.py`/`calib_all.sh`, `build_catalog.py`, `validate_pm.py`, `gd1_common.py`, `gd1_test.py`, `finish_chain.sh` |

## Method
1. **Coverage** (`coverage.py`): each public MegaPrime g/r/i plane is placed as a 1x1 deg square in (phi1, phi2)
   of the Koposov+10 frame (hard-coded rotation identical to gala's `GD1Koposov10`).
   * "Legacy" means 2003-2010 frames of at least 100 s. "CFIS" means CFIS/UNIONS r frames from 2017-2022.
2. **Processing**: the recipe runs unchanged (PSFEx auto sampling), in 2 lanes of 8 single-thread CCD jobs (niced).
3. **Astrometry** (`calib_frame.py`), per frame and per CCD:
   1. Coarse offset search, because the Elixir header WCS is off by up to about 15".
   2. Cubic map from the windowed positions to Gaia DR3 propagated to the frame epoch, with propagated
      covariances.
   3. The fit uses a hash-selected half of the Gaia 5p/6p stars (RUWE < 1.4, excess-noise significance < 2,
      point-like, S/N > 20). The other half is held out for validation. DR3 source_ids are all even, so a parity
      split does not work.
   4. **Differential chromatic refraction (DCR)** is large. The pass-1 residuals of g frames at airmass 1.25 run
      at -20 mas per mag of BP-RP in alpha*. A frame-wide linear colour term (kx, ky) is therefore fitted and
      removed before the final cubic.
   5. Errors: C = 0.95² C_quoted + (floor_ccd² + fit_var_ccd) I. Here floor_ccd is the bright-star excess variance
      over the quoted CFHT plus Gaia errors, and fit_var_ccd = rms² × 20 / n_fit.
4. **Epochs and PMs** (`build_catalog.py`):
   * The master list is the merged CFIS-r detections. Legacy and de Boer detections attach by nearest neighbour
     within 0.6" (legacy, allowing 30 mas/yr over 16 yr) or 0.4" (de Boer).
   * Positions get the per-frame DCR correction k (c − 1). c is Gaia BP−RP, or a linear proxy from CFHT g−r.
   * Legacy positions use r/i frames only, because g-band DCR residuals are too large.
   * Per epoch, the mean position is scalar-weighted. PM = Δpos / Δt, with C_pm = (C_L + C_C) / Δt².
   * Photometry is the inverse-variance mean MAG_PSF: g from legacy plus de Boer, r from CFIS only.
5. **GD-1 test** (`gd1_test.py`):
   * The local track and PM are derived empirically from Gaia in the region: the on-track-minus-control PM peak,
     then iterated constant phi2 and PM.
   * Dereddening uses SFD98 with the Schlafly & Finkbeiner (2011) coefficients.
   * The CMD mask is the MIST 12.6 Gyr isochrone ([Fe/H] = −2.0 and −2.5) at DM = 14.5, with a colour width of
     max(0.06, 2σ_g−r). The isochrone colour zero-point is shifted to match Gaia-selected members (see results).
   * Samples:
     - (a) Gaia only;
     - (b) CFHT g, r plus Gaia PM;
     - (c) CFHT g, r plus CFHT PM, with |Δμ| < max(2, 2σ_μ) and σ_μ < 2.5 mas/yr.
   * On-stream is |Δphi2| < 0.25 deg; off-stream is 1.5 < |Δphi2| < 6 deg.
   * All samples are restricted to the same footprint: 0.05 deg cells holding CFHT PMs.

## Results

### Coverage and frame selection
* **CADC holdings:** 12,197 public g/r/i/z planes lie within |phi2| < 6.5, -70 < phi1 < 10. Of these, 2,668 are
  legacy frames (2003-2010, at least 100 s) and 2,073 are CFIS-r frames from 2017-2022.
* **Overlap:** legacy and CFIS overlap with a baseline of at least 10 yr on about 46 deg² (186 cells of 0.25 deg²).
  Almost all of it is off-track: W3 at phi1 +4 to +10, phi2 < -2, and scattered PI fields.
* **On-track overlap** (|phi2| < 1.5) exists only at phi1 -43 to -37, about 4.5 deg², from three sources:
  * 06BO04 Wilkinson g/i (200 s, 2006.9);
  * 10AB99 Cypriano g/r (850 s, 2010.1);
  * 09BD91/09AD99 Morrison g/r/i (140 s, 2010.1).
* **Where CFIS does not help:** the large CFHTLS Very-Wide area at phi1 -66 to -58 has no CFIS coverage, because CFIS
  is limited to Dec > ~30.
* **Selected test region** (phi1 -46 to -33): 16 legacy pointings.
  * On or near the track: 06BO04 OSD1-6, Cypriano, Morrison.
  * Controls at phi2 -3 to -5.3: 06AF26/07AF08/10AT08, Hoekstra 08AC07/09AC08, Kawaguchi 03AF21.
* **Frames processed:** 105 were selected and 84 processed after trimming:
  * 44 legacy (g/r/i);
  * 34 CFIS-r (2019.0-2019.03);
  * 6 de Boer g (2016.3).
  * Download: 31 GB. Recipe outputs: 2.3 GB.
* **Final footprint** (0.05 deg cells with CFHT PMs): 9.9 deg². On-stream area is 0.80 deg²; off-stream area is 5.79 deg²
  (3.53 deg² at positive phi2, 2.26 deg² at negative). The median baseline is 12.05 yr.

### Runtime
* **Wall time:** 84 frames in about 5.5 h (13:26 to 18:53), as 2 lanes of 8 niced CCD jobs. The server load was
  170-250 on 152 cores, shared.
* **Per frame:** median 7.8 min wall per frame per lane, up to 15 min. That is about 1-2 CPU-h per frame for the
  deep (450-850 s) frames.
* **Analysis chain:** calibration, build, validation and three GD-1 runs take about 7 min.

### Astrometric calibration (per-CCD cubic to Gaia DR3 at epoch, `astrom/*.qa.csv`)
The bright-star floor is the per-CCD excess over the quoted plus Gaia errors.

| epoch/band | floor (median) | bright rms | map sigma |
|---|---|---|---|
| CFIS r | 2.3 mas | 3.0 mas | 2.4 mas |
| legacy i | 2.6 mas | 4.0 mas | 3.2 mas |
| legacy r | 2.6 mas | 4.5 mas | 3.6 mas |
| legacy g | 5.6 mas | 6.7 mas | 5.5 mas |
| de Boer g | 3.1 mas | 3.9 mas | 3.2 mas |

* The cubic was used on 80 % of CCDs; sparse CCDs fell back to a quadratic.
* DCR colour terms:

  | frames | alpha* (mas/mag BP-RP) | delta (mas/mag BP-RP) |
  |---|---|---|
  | 06BO04 g, airmass 1.25-1.28 | -20 to -22 | -5 to -7 |
  | i | about -3 | about -1 |
  | CFIS r | about +-2 | about -2.5 |

  Without the term, g-band floors are 14 mas. That is why legacy epoch positions use r/i frames only.

### CFHT PMs vs Gaia DR3 (`analysis/pm_validation.csv`, `fig_pm_validation.png`)
The validation stars are the 30 % hash-held-out Gaia stars, not used in any map.

| r | n | pull mu (a*, d) | pull sigma (a*, d) | rms(mu_CFHT − mu_Gaia) | median sigma_CFHT (quoted) | median sigma_Gaia |
|---|---|---|---|---|---|---|
| 16-17 | 302 | +0.12, -0.06 | 1.17, 1.35 | 0.51 mas/yr | 0.36 | 0.06 |
| 17-18 | 565 | +0.00, -0.12 | 1.23, 1.40 | 0.50 | 0.31 | 0.09 |
| 18-19 | 910 | +0.01, -0.14 | 1.18, 1.32 | 0.53 | 0.33 | 0.16 |
| 19-20 | 1346 | -0.08, -0.08 | 1.28, 1.33 | 0.71 | 0.36 | 0.31 |
| 20-21 | 1597 | -0.01, -0.01 | 1.12, 1.20 | 1.07 | 0.46 | 0.67 |
| 21-22 | 265 | -0.10, +0.13 | 1.08, 1.15 | 1.63 | 0.59 | 1.29 |

* **Bright stars:** CFHT-only PMs reach about 0.5 mas/yr over 12 yr, which is about 4 mas per epoch.
* **Quoted errors are too small by 1.2-1.4.** The analysis scales the PM covariances by 1.24. The fit-half stars
  show pulls of 0.6-0.9, which shows the per-CCD cubic overfits with 20-40 stars per CCD.
* **Median offsets** are at most 0.05 mas/yr.

### GD-1 test (DM 14.5; `analysis/gd1_counts_DM*.csv`, figures `fig_gd1_{sky,cmd,pm,counts}_DM14.5.png`)
* **Gaia track in this patch:** phi2 = +0.115 deg, (mu_phi1*, mu_phi2) = (-13.25, -3.29) mas/yr, from 64 stars.
* **Isochrone colour shift:** the MIST CFHT isochrone needs Δ(g−r) = +0.18 ± 0.04 to match 24 Gaia-selected members.
  This covers system/zero-point/age differences; the turnoff sits at r0 ≈ 18.

| sample | mag range | N on | N off | density on/off (per deg²) | excess | S/N |
|---|---|---|---|---|---|---|
| (a) Gaia only | G0 15-21 | 27 | 29 | 34.0 / 5.0 | 23.0 | 4.4 |
| (b) CFHT g,r + Gaia PM | r0 15-22 | 22 | 6 | 27.7 / 1.0 | 21.2 | 4.5 |
| (c) CFHT g,r + CFHT PM | r0 15-24 | 58 | 36 | 73.0 / 6.2 | 53.1 | 6.9 |
| (c) of which r0 ≥ 21 (beyond Gaia) | r0 21-24 | 36 | 26 | | 32.4 | 5.4 (approx) |
| (c0) CFHT g,r, no PM cut | r0 15-24 | 789 | 4976 | 992 / 859 | 106 | 3.6 |

* **(c) by magnitude:** excess 2.9 / 4.6 / 6.6 / 6.0 / 12.9 / 11.3 / 8.3 in the bins r0 = 17-18, 18-19, ..., 23-24.
* **DM sensitivity:** DM 14.3 and 14.7 give (c) S/N 7.2 and 6.7, and the same (a)/(b) results.
* **Conclusion:**
  * **More candidates:** CFHT photometry plus CFHT-only 12-yr PMs recover about 2.3x as many GD-1 candidates as
    Gaia DR3 in the same footprint: about 53 against 23 excess stars.
  * **Higher S/N:** 6.9 against 4.4. Most of the gain is at r0 = 21-24, below Gaia's limit.
  * **PMs are essential:** photometry alone gives only S/N 3.6.
  * **The detection:** the PM-space difference map (on − scaled off) for r0 ≥ 21 shows the GD-1 clump at
    (-13.3, -3.3) mas/yr, in CFHT PMs alone.
  * **Background suppression:** with Gaia PMs, CFHT photometry gives a 5x lower background than the Gaia
    BP-RP box, at the same excess.

### Caveats
* **No distortion model:** this is back-of-the-envelope work without the collaborators' distortion corrections.
  Per-CCD cubics on 20-40 Gaia stars overfit, giving held-out pulls of 1.2-1.4. Residual distortion beyond cubic
  and epoch-specific CFHT systematics (focus, atmospheric image motion) set the ~4 mas per-epoch floor.
* **Colour terms:**
  * DCR is corrected with a linear BP-RP term per frame. For non-Gaia stars the colour comes from a g-r proxy
    whose fit was poorly constrained in the final run (BP-RP = 0.44 (g-r) + 1.16), so faint-star DCR residuals
    of 1-3 mas in r/i remain. That is about 0.1-0.3 mas/yr, small against the 2 mas/yr window.
  * g/r MegaCam filter generations (MP9401/MP9402, MP9601/MP9602) are mixed, and the photometry uses Elixir zero
    points without recalibration. The isochrone colour offset absorbs a global term only.
* **Small area:** the on-stream area is only 0.8 deg², over phi1 -41 to -37. The track is constant in phi2 with a
  constant PM, the on-band is |Δphi2| < 0.25, and the PM window is max(2, 2σ) mas/yr. The off-stream area lies on
  both sides: 3-5.3 deg below, 1.5-3.4 deg above (Morrison, OSD2-4). The above side may contain cocoon/spur stars,
  which would bias the background up, i.e. conservative.
* **Mild circularity:** the isochrone colour shift and the track/PM are derived from Gaia stars in the same
  footprint. This calibrates the system, it does not select CFHT-only stars.
* **Unbalanced depth:** legacy g depth varies (120-850 s), and de Boer g covers only |phi2| < 0.5. The comparison
  restricts to r0 < 24, but the on/off depth is not perfectly balanced.

### Recommendations for a full-scale version
1. **Run the whole on-track overlap,** phi1 -45 to -35 including OSD3/4 and all CFIS frames, and add the spur
   region (phi1 -35 to -25, phi2 ≈ +1), where CFIS plus Hoekstra/Soucail legacy fields exist. Include
   de Boer 2015/16 g/r as a third epoch: 9-yr baseline to legacy, 3 yr to CFIS.
2. **Replace the per-CCD cubics** with the collaborators' focal-plane distortion model plus per-exposure low-order
   terms, fit jointly across overlapping exposures. This removes the overfit; the expected bright PM error is
   ~0.3 mas/yr.
3. **Fit DCR properly:** a per-exposure DCR term along the parallactic angle, using CFHT colours from a joint
   photometric solution, and use g epochs with it.
4. **Calibrate photometry** to a common system (Pan-STARRS/UNIONS photcal or Gaia XP synthetic photometry) per CCD,
   and replace the empirical isochrone shift.
5. **Use a likelihood, not hard cuts:** a stream-plus-background mixture model in (phi2, PM, CMD), with PM errors
   from the held-out calibration. The full CFIS area at phi1 -50 to -10 is about 30-50 deg² of overlap at
   φ2 ±5; only the patch tested here has legacy epochs, so elsewhere CFIS-only plus de Boer gives a 3-yr
   baseline, of photometry-only value.
6. **CFHTLS Very-Wide (phi1 -66 to -58)** has no CFIS second epoch. Pairing it with Pan-STARRS/DECaLS/LSST epochs
   would require the ground_to_gaia_xmatch machinery.


## Full-area initial analysis (10-26)
All outputs in `full/` (LAB_NOTEBOOK.md §6ad for the numbers). Chain: `scripts/full_chain_1026.sh`.

| step | script | output |
|---|---|---|
| Gaia DR3, 1-deg tiles (1.9 deg around every listed frame) | `fetch_gaia_tiles.py` | `gaia_tiles/` (1154 tiles) |
| per-frame calibration (prototype `calib_frame.calibrate`, Gaia from tiles; atomic writes) | `calib_full.py` | `astrom_full/` |
| catalogue per 1-deg phi1 strip: epoch-aware matching, GLS PM fit (r/i, full 2x2 cov, 5-sigma clip), DCR colour from Gaia / LS, LS DR10 + SDSS DR17 matched at PM-propagated positions, Gaia columns | `build_full.py` | `full/strips/strip_<p1>.parquet`, `full/frames.csv` |
| PM validation on held-out Gaia stars -> error scale per (baseline, r) | `validate_full.py` | `full/pm_validation_full.csv`, `full/pm_scale.csv` |
| track (phi2, PM, DM vs phi1) from Gaia, anchored at phi1 = -40 | `gd1_full_track.py` | `full/gd1_track_full.json` |
| multi-band locus chi2 + PM selection, on/off counts, arms a/b/c/d/p | `gd1_full_select.py` (`GD1_OFF_HI=1.5` for the near-off check) | `full/select/`, `full/select_off1.5/` |
| figures | `gd1_full_figures.py` | `full/fig_full_*.png` |

Input frame list: the 1439 frames catalogued on 10-26 12:15 (`full/frames_input_1026.txt`); rerun the chain when the
SExtractor lanes finish (calibration and strips are cached per frame / recomputed per strip).
The full catalogue (24.9 M rows) is never concatenated in memory: every script reads the strips column-wise.
