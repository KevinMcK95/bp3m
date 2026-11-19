# One pixel-level astrometric calibration for every ground survey (design, 11-06)

User 11-06: "put the code together for the PS1 and SDSS analysis that makes it similar to the LSST calibration. Ideally, we
develop/use a general method for most/all ground-based telescopes with minimal per-telescope differences."

## 1. Principle

The Rubin x, y calibration (`Rubin/LSST/calib_explore/XY_CALIB_DESIGN.md`, code in `calib_explore/xy/`) is already survey-neutral in
its model. Every ground survey is mapped to the same detection / image / object tables, and one model fits them all:

```
  xi = E_v( I_{d,b,e}(x, y) ) + DCR_b(c) tan z zhat_v + T_v(xi)        [mas, gnomonic about the exposure boresight]
```

- I: static instrument per detector d, band b and era e.
- E: per-exposure affine plus a low-order focal-plane polynomial.
- DCR: a colour spline times tan z, along the zenith direction.
- T: turbulence (Rubin P3/P4).
- Stars: full 5D. Gaia enters as each star's 5×5 prior.
- Survey RA/Dec are used for matching, for linking and for the initial rotation only, never as data.

The per-survey part is small: an **adapter** that writes the tables, and a **spec** of a few numbers.

## 2. Standard tables (`fields/<survey>/<field>/`, the Rubin `full_xy` schema)

| table | rows | required columns |
|---|---|---|
| `det.parquet` | one per detection | `visit, detector, band, sourceId` (survey detection id, unique), `x, y, xErr, yErr` [px] (the data), `mag, magerr, point, obj` (linked object, −1 = blend / chain), `gaia_row, sol`, survey `ra, dec, raErr, decErr` [deg], `ra_dec_Cov` [deg²] (tests and matching only) |
| `img.parquet` | one per (visit, detector) | `band, mjd` (mid-exposure), `tanz, q` (parallactic angle, zenith direction E of N), `ha_h, bore_ra, bore_dec, sky_rot` [deg], `xSize, ySize, airmass, seeing, earth_x/y/z` [AU], `era` |
| `obj.parquet` | one per object | `obj, c, c_err, c_src` (survey-native colour for DCR), mean magnitudes |
| `gaia.parquet` | Gaia in the field box | v3real3 corrected 5D + 5×5, `sol, cal` (from the Rubin extraction of the same field; identical Gaia for every survey) |

Notes on the columns:
- `visit` is the exposure (PS1 `frameID`; for SDSS a block of K drift-scan fields of one run).
- `detector` is the chip (PS1 OTA `ccdID`; SDSS `camcol`).

## 3. Spec: the only per-telescope numbers

| | Rubin | PS1 (GPC1) | SDSS (drift scan) |
|---|---|---|---|
| site (lat, lon E) | −30.2446, −70.7494 | 20.7083, −156.2571 | 32.7803, −105.8203 |
| pixel normalisation | 2000 px | 2423 px | 1024 px |
| focal-plane scale U0 | 6.3e6 mas | 5.8e6 mas | 4.5e6 mas |
| instrument basis | 2D polynomial in (x, y) | 2D polynomial in (x, y) | 1D polynomial in col, plus linear in row (TDI averages the static distortion along the scan) |
| `sky_rot` | `dp2.Visit.skyRotation` | from the survey WCS: two-way fit (angle per image = rotation per exposure + mounting per chip) | from the survey WCS: scan direction per block |
| era | runs split 2025-08 | one era (tested by CV) | one era |
| colour (DCR) | Rubin g − i (fallbacks mapped) | PS1 mean g − i (fallbacks mapped) | SDSS g − i per object, from per-run PSF magnitudes |

On `sky_rot`: the exposure affine absorbs any error in it exactly. It only puts the instrument terms into one frame across
exposures, so the survey WCS is good enough for it.

## 4. Survey-specific reductions (adapters)

**PS1 DR2.**
- Detections come from `Detection`: `xPos, yPos ± err` on the OTA chip, mid-exposure `obsTime`.
- Each `detectID` is kept once, since tiles overlap on their closed edges.
- Cuts as in the GD-1 calibration: `psfQfPerfect > 0.85`, `psfFlux > 0`, 0 < err < 0.5″.
- point = PS1 mean PSF − Kron < 0.05 (i, else r).
- obj = PS1 `objID`. An object with two detections on one image is set to −1.
- Later CV arms:
  - the magnitude-dependent "Koppenhöfer" shift on some OTAs, as a per-chip spline in instrumental magnitude;
  - per-cell offsets (8 × 8 cells per OTA).

**SDSS DR17.**
- r-band canonical centroids only (`offsetRa_r = offsetDec_r = 0`), with the GD-1 BAD flag mask and centroid errors < 1 px.
- x = `colc_r`; y = `rowc_r` + 1361 (field − block start). Each field step is 1361 rows, 35.8 s.
- t = `mjd_r` + `rowc_r` / (1361 / 35.8 s).
- Pseudo-exposure = K consecutive fields of one run (K = 8, about 4.8 min / 1.2°; tested by CV).
- **Overlap duplicates:** consecutive fields of a run share 128 rows of the same pixels. A source there is measured twice from the
  same photons, so only one detection per (run, camcol) source is kept (closest to its field's row centre). This follows the
  no-double-counting rule.
- obj: friends-of-friends at 0.5″ over all runs. Objects with two detections in one (visit, camcol) become −1.

## 5. Stages (same as Rubin)

- **Stage A** (`gxy/stage_a.py`): per (visit, detector) polynomials in pixels against Gaia (5D-propagated), star-fold CV,
  optional global DCR. Compared with the survey's own RA/Dec ("srv") and srv + per-image affine ("srvaff", the GD-1-style recalibration).
- **Stage B** (`gxy/stage_b.py`): instrument pooled over all fields of one survey, per-exposure E, per-VD affine random effect,
  DCR, LM Gauss–Newton. The coefficients and their covariance are saved, for the era / run shrinkage prior.
- **Then:** turbulence (Rubin P3); the joint likelihood in `bp3m.ground.joint` (P4), where every survey is one instrument block; and
  cross-survey linking (`Rubin/LSST/ground_surveys/PLAN.md` §3).
- **Regression:** on Rubin data, `stage_a` / `stage_b` must reproduce `p2a_vd_cv.py` / `p2b_pool.py` (`gxy/test_regress_rubin.py`).

## 6. Pilot fields

| field | surveys |
|---|---|
| Aquarius II, Aquarius IV, Virgo III | PS1 + SDSS + Rubin: the cross-survey checks |
| NGC 6981, COSMOS | SDSS + Rubin |
| NGC 7099, NGC 6121, Rubin-GC1 | PS1 + Rubin |
| GD-1 | the old RA/Dec-based PS1/SDSS recalibration, as the comparison baseline |

## 7. Hierarchical priors for sibling visits and detector offsets (user 11-10; plan)

User 11-10: "similar to HST and JWST work, we might need/want to build priors for sibling visits and for the alignment offsets between
detectors for the ground based telescopes. This might help with some of those outlier cases".
The outliers: stage A per-VD xy3 blows up (|r| to 1e6 mas) on VDs whose calibrators are few or sit in a corner of the detector (PS1
Garro_2 / Rubin_GC1: 4-7 of ~400 VDs per band, 50-100 stars over ~600 x 1400 px of 4800 x 4800).  A free per-VD polynomial has no
information outside its stars; a prior from the VD's siblings does.  Same structure as the HST 8p chip-offset priors and the JWST
visit links (bp3m/jwst_links.py: module / visit deviations coupled across the detectors of a visit):
  per-VD polynomial  theta_{v,d} = I_{d,b,e} (static instrument, pooled)  +  E_v (exposure: affine + low-order focal-plane term, shared by
                     every detector of the exposure)  +  S_{s(v),d} (sibling group s = same night / pointing / dither set: shared
                     deviation)  +  delta_{v,d} (VD-specific, small)
  priors: delta ~ N(0, Sigma_delta_{d,b}), S ~ N(0, Sigma_S), detector-to-detector offsets within an exposure ~ N(layout_d, Sigma_layout)
  -- the covariances MEASURED, not guessed: from well-supported VDs (>= 300 calibrators spanning >= 80 % of the detector), per survey,
  the per-VD coefficients' scatter decomposed by a random-effects fit into exposure / sibling / VD parts (as the JWST rerun posteriors were
  to replace the Draco-run link widths).  Validation: held-out stars of under-supported VDs with the prior vs the free fit; the census
  then uses the prior-conditioned arm.  Steps: (1) stage A writes per-VD coefficients + covariances (well-supported VDs); (2)
  gxy/prior_census.py decomposes them per survey x band x detector; (3) stage A arm 'xyKp' = per-VD fit with that prior; (4) stage B's
  per-VD random effect gets the measured Sigma_delta instead of a free width.  Every survey (Rubin, PS1, SDSS, MegaCam).
