# Roman WFI joint calibration product, schema v5 (calib_joint_1209)

v5 (12-12, user decision on the error-model form, Euclid kf_fit2 / pw3 style). Written by `scripts/j10h_product.py`
(j10g + jerr_v3). Everything is as in v4 (PRODUCT_SCHEMA_v4.md) except the error model.

- **Schema strings:** `"roman_wfi_camera/5"` and `"roman_wfi_errmodel/5"`.
- **Error model (`roman_wfi_errmodel/5`, scripts/jerr_v3.py):** detector pixels, per SCA x filter x colour class (`col` / `nocol`),
  x and y separate, never pooled.
  - `var_axis = k_axis(m)^2 err_axis^2 + f_axis^2`, cov_xy = 0; err = raw catalogue x_psf_err / y_psf_err; floor f constant in mag.
  - `k(m) = np.interp(m, knots, k)` with exactly 3 knots per cell x axis: [bright cut of the filter (gates/bright_cut_1211.json
    `adopted`), 21.0, faint data limit = centre of the faintest 0.5-mag bin with n >= 40, capped at 26]. Linear between knots,
    clamped beyond the end knots. `k_interp` = `"piecewise_linear_at_3_knots, clamped"` is required. Knots are PER CELL (reported).
  - Cell: `cells["WFIxx|<filter>|<col|nocol>"][axis] = {"knots": [3], "k": [3], "floor_px", "n", "n_bins", "m_range", "chi2_bins",
    "prior", "prior_sd", "at_bound", "converged"}`. A missing cell is a hard error.
  - Validation (bp3m/pipeline/roman_camera.py): 3 finite increasing knots, first knot == bright cut, 3 k > 0, floor >= 0.
  - Fit: robust binned weighted LSQ: per 0.5-mag bin (n >= 40) s2 = median(r^2)/0.45494, sigma = 1.66 s2/sqrt(n), C = bin-median
    raw variance; model k(m_bin)^2 C + f^2. Bounds k in [0.05, 50], f in [0, 1] px.
  - `nocol` cells: Gaussian prior on each knot value centred on the median over SCAs of the `col` fits (same filter x axis), sd 0.15.
- **Recipe:** as v4 (pass 1 raw + 0.001 px floor; pass 2 = THE error model; pass 3 camera refit; stability refit).
- v3_1211c (errmodel /4, jerr_v2) is SUPERSEDED, not adopted.
