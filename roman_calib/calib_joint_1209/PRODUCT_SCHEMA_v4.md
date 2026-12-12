# Roman WFI joint calibration product, schema v4 (calib_joint_1209)

v4 (12-11, user-approved error-model form). It is written by `scripts/j10g_product.py` (12-11: j10f + jerr_v2 continuous k(m)). Everything is as in v3 (PRODUCT_SCHEMA_v3.md),
including the e1_reference modes (`sixp` for v3_1211b onwards), except the following.

- **Schema strings:** `schema` = `"roman_wfi_camera/4"` and `"roman_wfi_errmodel/4"`.
- **Camera `weights`:** `{"mode": "errmodel", "errmodel_file", "errmodel_version", "rule", "stability"}`. There is no `floor_px`. The
  camera was fitted with weights W = inv(M diag(var_x, var_y) M^T) from the error model below.
- **Error model (`roman_wfi_errmodel/4`, scripts/jerr_v2.py):** in DETECTOR PIXELS, per SCA x filter x colour class, with x and y separate.
  - Colour classes: `col` = F087-F146 colour available; `nocol` = no colour, which is its own class.
  - Variance per axis: `var_x = k_x(m)^2 x_err^2 + f_x^2` and `var_y = k_y(m)^2 y_err^2 + f_y^2`, with cov_xy = 0. Here x_err and y_err
    are the raw catalogue errors x_psf_err and y_psf_err.
  - `k(m)`: one value per 1-mag bin b = floor(mag) (centre b + 0.5), with bins clipped to 14..25 and kept when n >= 30. The model is
    evaluated CONTINUOUSLY at each detection's own magnitude: k(m) = np.interp(m, b + 0.5, k_b), linear between the calibrated bin
    centres and clamped to the end values beyond them. `errmodel.k_interp` = `"linear_in_m_at_bin_centres, clamped"` is required
    (scripts/jerr_v2.py; the pass-2 likelihood uses the same k(m)). jerr v1 models (k as a step within each bin, no k_interp) are refused.
  - Floor `f`: constant in magnitude.
  - k does not depend on colour value or on detector position in this version.
  - Cells: `cells["WFIxx|<filter>|<col|nocol>"] = {"x": {"k": {bin: k}, "floor_px", "n", "clip_frac", "converged"}, "y": {...}}`.
    Every cell a detection needs must exist; a missing cell is a hard error.
  - Fit: maximum likelihood on the leverage-corrected residuals (detector px) of the Roman-only CAL rows used in the converged camera
    fit, with 5-sigma clips.
- **Recipe:**
  - Pass 1: raw errors + a 0.001 px floor; camera to convergence.
  - Pass 2: fit k and f on the pass-1 residuals. This is THE error model.
  - Pass 3: refit the camera with these weights.
  - Then refit k and f on the pass-3 residuals as a stability check only (`weights.stability`, a CSV of k and floor ratios).
- **BP3M:** new_cov = k^2 raw_cov + floor_cov, as above.
