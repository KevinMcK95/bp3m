# GD-1 joint astrometric solve (BP3M-style): design note

2026-10-30. The user prefers a BP3M-style joint solve over the current two-step method. In the joint solve the frame calibrations and the star motions are solved together, and Gaia enters once, as a prior. Lab notebook: §6bk onwards.

## 1. What the build does now (two-step)

1. **Per-frame calibration** (`calib_frame_v2.py`, `calib_sdss.py`, `calib_ps1.py`).
   - Each MegaCam CCD-exposure gets a cubic map onto Gaia DR3 at the frame epoch, plus an exposure-wide DCR function (spline along the parallactic direction in LS g−z, with a linear perpendicular term).
   - The map is fitted only on the ~20–40 fit-half Gaia stars on that CCD.
   - SDSS fields and PS1 OTA-images are handled the same way.
2. **Per-source PM fit** (`build_full_v2.py`): generalised least squares (GLS) on the calibrated positions. Each detection's covariance is `S²C_q + (floor² + fitvar) I`.

**Deficiencies:**
- **(a) Most stars are unused for calibration.** The ~40 M non-Gaia sources never constrain the frames. Map errors are large: `fit_sigma` 2–7 mas per detection, comparable to the floor, from 20–40 calibrators on 20 parameters.
- **(b) Map errors are treated as independent per detection, but they are not.**
  - They are shared by every star on a CCD-exposure. That doesn't matter for one star's PM.
  - Through the same Gaia calibrators, whose Gaia PM errors propagate coherently to every epoch, they are also correlated between the epochs of one star. That does bias the PM error budget, and it correlates neighbouring stars' PMs.
- **(c) CCDs with fewer than 12 calibrators get no calibration** and are lost.
- **(d) Floors are underestimated.** They come from fit residuals without a leverage correction, which underestimates the variance by ≈ (1 − p/n), about 1/3 for 10 parameters per axis on 30 stars.
- **(e) Calibrator PMs can't be combined with Gaia.** A Gaia calibrator's PM can't be combined with its own Gaia PM without double counting, because Gaia already fixed the frames.
- **(f) Parallax is ignored.** That includes the Gaia calibrators' predicted positions, an offset of ≲ 1 mas per frame.

## 2. Model

Detection i of star j(i), on CCD-exposure k(i) of exposure e(i). Positions are local tangent offsets in mas from the star's seed position.

    y_i = A_i θ_j + F_i φ + ε_i,      ε_i ~ N(0, C_i)

- **Star parameters** `θ_j = (x0, y0, μα*, μδ, ϖ, dc)` at t_ref = 2016.0. Design rows:
  - `A_i,x = [1, 0, τ_i, 0, p_α,i, j_x,i]`
  - `A_i,y = [0, 1, 0, τ_i, p_δ,i, j_y,i]`
  - `τ = t − 2016`; `p` = parallax factors from the Earth's barycentric position (`bp3m.astro_utils` convention, sign fixed 2026-09).
  - `j = ∂corr/∂c` is the DCR slope at the star's colour, as in v2. `dc` is the colour error, with prior N(0, σ_c²), so the colour uncertainty is marginalised once and stays correlated across epochs.
- **Frame parameters φ** are corrections to the per-frame calibration, which is the linearisation point. Each is a full basis with no informative prior, so the joint solution does not depend on where we start, to first order in the (mas-sized) correction.
  - **MegaCam:** per CCD-exposure, a Δ cubic in the CCD's normalised tangent coordinates (2 × 10 coefficients). Per exposure, a Δ DCR: 7 spline knots (the C0 knot is fixed at 0, so the constant stays with the CCD maps) plus the perpendicular slope. The v2 second-difference penalty (σ 3 mas) applies to the total DCR spline b0 + Δb.
  - **SDSS (stage B):** per field, a Δ quadratic; per run, Δ colour terms (as in `calib_sdss`).
  - **PS1 (stage C):** per OTA-exposure, a Δ quadratic; per exposure, Δ colour terms (as in `calib_ps1`). PS1 adds star-level random effects for the measured per-object and per-season correlations (`season_model.json`): (bx, by) per object, plus per-season offsets. These replace the season normal points, which can't be used once exposures carry their own frame parameters. The correlation model is re-measured on joint-solve residuals.
- **Gaia** enters once, as a Gaia DR3 5-parameter prior on (x0, y0, μ, ϖ). It is applied only to fit-half calibrator stars: 5p/6p, RUWE < 1.4, excess-noise significance < 2, `fit_half` hash (70 %).
  - The 30 % held-out stars never get a Gaia prior. They enter as ordinary stars and are used only for validation.
  - Stage A uses the catalogue covariance, the same input as v2p, so the method change is isolated. BP3M's corrected Gaia inputs (`gaia_corrected` v3real2p: k_pos + position floor, PM block from kernel v3) are a later arm.
- **Non-Gaia stars:**
  - x0, y0: free.
  - μ: prior N(0, 1000² mas²/yr²), i.e. flat. It only regularises single-season stars.
  - ϖ: prior N(0, 1 mas²), default 1 mas. The flag `plx_prior=0` fixes ϖ = 0 instead, which is v2p's assumption. Its effect on faint PM errors is reported.
- **Noise:** `C_i = J S² C_q J^T + f_k² I`.
  - S = 0.95, as in v2. C_q is the quoted WIN covariance pushed through the map Jacobian. In the astrom_v2 tables it equals cxx − (floor_qa² + fitvar_qa).
  - The v2 `fitvar` term is removed: frame uncertainty is now modelled explicitly (§4).
  - The floor f_k per CCD-exposure is re-estimated from the joint residuals of bright detections (S/N > 50, stars with ≥ 3 detections), with each detection's leverage subtracted from its degrees of freedom: Σ rᵀ(C+f²I)⁻¹r = Σ(2 − h_i).

**No double counting:**
- Each detection enters the likelihood once.
- Each Gaia measurement enters once, as one star's prior. Held-out stars carry none.
- Passive stars (§3) don't enter the frame equations: their detections are used only for their own θ, conditional on φ̂, with frame uncertainty propagated.
- The output PM of a calibrator star is the combined Gaia + ground estimate, and is flagged. A ground-only PM isn't produced for calibrators.

## 3. Solver

- **Active vs passive stars:**
  - Active: point-like (star-level |spread_model| < 0.005), ≥ 2 unclipped detections. Their detections constrain φ.
  - Passive: everything else, e.g. galaxies, whose seeing-dependent centroids shouldn't define frames, and single detections. Passive stars are solved after φ̂.
- **Reduced system:** star parameters are eliminated analytically, since N_ss is block-diagonal with 6×6 blocks. The reduced frame system `S φ = r` (`S = N_ff − N_fs N_ss⁻¹ N_sf + P_f`) is solved by preconditioned conjugate gradients (PCG) without forming S. Each matrix-vector product is a gather/scatter over detections. This is a ubercal / WCSfit-type solve with exact marginalisation over the stars.
- **Preconditioner:** block-Jacobi with the exact Schur diagonal blocks. A star has at most one detection per CCD-exposure (duplicates are dropped as ambiguous), so each block is `Σ_i F_iᵀ H_i F_i` with `H_i = W_i − W_i A_i N_jj⁻¹ A_iᵀ W_i` (2×2).
- **Iteration:**
  1. Solve.
  2. Clip detections with χ²₂ > 28.7, only for stars with ≥ 3 detections (as v2).
  3. Re-estimate the floors.
  4. Solve again (3 rounds).
- **Scale:**
  - Pilot: ~11 M detections, 237 r exposures, ~9k CCD-exposures (~190k frame parameters).
  - Full footprint: ~2.8k exposures, ~140 M detections. That needs overlapping tiles: each star's output comes from exactly one tile (its core), and frame parameters are re-solved per tile.

## 4. Uncertainties

- **Per-star covariance:** `Cov(θ_j) = N_jj⁻¹ + B_j Cov(φ) B_jᵀ`, with `B_j = N_jj⁻¹ N_jf`.
  - The first term is the conditional part (exact).
  - The second is the frame part, estimated from K perturb-and-solve samples φ* ~ N(0, S⁻¹). For each sample, data noise and prior noise are drawn and the reduced system solved; then θ*_j = −B_j φ*. The default is K = 64, with a Monte Carlo error on the frame term of about √(2/K) ≈ 18 %, so a few % on the total.
  - Both terms are reported (`*_cond` and total).
- **Between-star covariance:** neighbouring stars' PM errors are correlated through shared frames, which matters for population means along the stream. The frame samples carry that covariance. Shipping a few samples per star is a later option for the collaborator.

## 5. Pilot and decision rule

Pilot region: strips φ1 −18..−16, the PS1 pilot area.
- The domain is every r/i exposure whose centre is within 2.2° of φ1 = −16.5, using whole CCDs.
- Evaluation is on stars with φ1 ∈ [−18, −15), all of whose frames are in the domain.

| Arm | Data | Frames | Gaia | Purpose |
|---|---|---|---|---|
| A0 | MegaCam r/i | fixed (per-frame calibration, v2 covariances incl. fitvar) | none in the star fit | reproduce v2p's MegaCam-only PMs (sanity) |
| A1 | MegaCam r/i | joint Δ cubic + Δ DCR | prior on fit-half calibrators | the method change |
| B0 / B1 | + SDSS | fixed / joint | as A | |
| C1 | + PS1 | joint | as A | |

**Metrics** (held-out Gaia stars, G bins 14–17, 17–18, 18–19, 19–19.5, 19.5–20, 20–20.5, 20.5–21):
- PM pull mean and σ, conditional and total.
- Median quoted σ_μ, and the true error σ × pull σ.
- Mean PM offset relative to Gaia (frame bias).

**Other checks:**
- Detection χ²/dof against magnitude.
- Faint-star quoted σ_μ against r.
- Floors before and after.
- Frame-part fraction of the PM variance.
- Pair correlation of held-out PM residuals against separation, compared with the sample prediction.

**Adopt** if, on held-out stars at every G bin:
- the true PM error is lower than A0's (B1 vs B0 for the production comparison);
- pulls are honest (σ within ±0.1 of 1);
- the mean offset is consistent with zero.

## 6. Code

- **`bp3m/ground/joint.py`** (bp3m repo, environment `bp3m-test`): instrument-agnostic problem, Schur-PCG solver, frame samples, floors and leverages. Folding ground data into BP3M is the stated long-term direction, so the solver lives there.
- **GD-1 adapter scripts** (`gd1/scripts`, environment `sextr_cfht`):
  - `joint_prep.py`: domain, frames, matching (the v2 rules), DCR colours from v2p, Gaia priors, parallax factors.
  - `joint_run.py`: the arms; runs in `bp3m-test` from a code snapshot.
  - `joint_eval.py`: metrics and figures.
- **Outputs:** `gd1/joint/<tag>/`.
