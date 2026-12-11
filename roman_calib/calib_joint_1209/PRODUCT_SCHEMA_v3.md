# Roman WFI joint calibration product, schema v3 (calib_joint_1209)

v3 (12-11; user-approved full build): written by `scripts/j10c_product.py`; reference evaluator `jsolve_v3` (frozen as
`product/jsolve_<ver>.py`). Changes from v2 (everything not listed here is as in the v2 text below):

- `schema` = `"roman_wfi_camera/3"` and `"roman_wfi_errmodel/3"`.
- New camera blocks `coll` and `colg` (colour, `cfg.colour` = F087-F146; see section 4):
  - `coll`: per SCA x filter x axis, `(c - c0)` -> dx, dy in px, with c clipped to `[cfg.col_lo, cfg.col_hi]`.
    Column `(sca*nf + fi)*2 + axis`. Gauge: sum over the 18 SCAs = 0 per filter x axis.
  - `colg`: per SCA x filter x axis, `(c - c0) * (u, v)`. Column `((sca*nf + fi)*2 + axis)*2 + j`, with j = 0 for u and 1 for v.
  - Prior sigma 0.03 px/mag for both (`cfg.prior_sigma`). Fitted on all rows, Gaia and Roman-only.
  - Rows without a colour (F087 or F146 missing for the star key) carry 0.
  - `cfg.c0` = CAL median colour; `cfg.col_lo` / `col_hi` = CAL 2 / 98 % quantiles.
- `cfg.mag_pin_filters` (e.g. `["F087"]`): the `mag` (mag x (u, v)) columns of these filters are pinned to 0. The term is dropped for that filter.
- `magb` is NOT adopted (`magb.included = false`, no `magb` block). The key stays for schema continuity.
- New top-level keys:

| key | type | content |
|---|---|---|
| `colour_terms` | dict | `included` (subset of coll, colg), `colour`, `c0`, `clip`, `prior_sigma_px_per_mag`, `gauge`, `rule` |
| `mag_pin` | dict | `{"filters": [...], "meaning": ...}` |
| `bright_cut` | dict | per filter Roman AB mag: detections with mag < cut were dropped from the fit AND all gates; `rule`. Science use outside the calibrated range is unsupported |
| `weights` | dict | `{"floor_px": 0.01, "rule": fixed floor added in quadrature to the catalogue covariance}` |
| `holdout_gate` | dict | `gates/holdout_<tag>.json` (+ sha256). Records 0 hold-out datasets in CAL or TEST, CAL/TEST disjoint, all fit rows CAL. The product is refused if it fails |
| `gates` | dict | now `{<gtag>: {path, sha256, json}}`, one entry per TEST set (L, M, Qv) |

- Error-model JSON: `use = "REPORTING ONLY"`. It is never fed back into the fit (the weights are the fixed floor). `rule` and `cells`
  are dicts keyed by gate tag (one per TEST set).
- Bright cut, adopted 12-11 (`gates/bright_cut_1211.json`, from `scripts/j20_bright_cut.py`):
  - Rule: cut = (faintest per-SCA 50 %-SATURATED-flag onset) + 0.3 mag. User-fixed values: F146 18.3 and F087 17.3.
  - Adopted cuts (AB): F062 17.6, F087 17.3, F106 17.3, F129 17.2, F146 18.3, F158 17.1, F184 16.3, F213 16.1.
- Training sets: L, M, Qv (Q split by whole visit, `roman/cal/SPLIT_Q_1210.csv`) and P; CAL role only.
  Not every v2 section below applies under v3:
  - Section 2 (`magb`): the description is kept but the block is not part of v3 products.
  - Section 4 (colour): the hat-basis `col` is not used under v3. Colour enters through `coll` / `colg` as above.

---

(v2 text follows)

## 1. Camera JSON: top-level keys

| key | type | content |
|---|---|---|
| `schema` | str | `"roman_wfi_camera/2"` |
| `version` | str | `<ver>` |
| `provisional` | bool | `true` until the user releases it |
| `created` | str | ISO time |
| `provenance_pin` | str | `"v1_1209"` (Roman catalogue provenance; roman_provenance.check_catalog must pass) |
| `gaia_model` | dict | `{"name":"d4k","version":"0.9.0-provisional","package":<path>,"manifest_sha256":..,"spec":"release=dr4;cov=as_given;floor=none;zp=d4k;inflate=none","epoch":2017.5,"reference_domain_cut":true,"calibrators":"d4k_status=='d4k' & q0 cal"}` |
| `training` | dict | `{"sets":[..], "role":"CAL", "datasets":[<dataset names r..._wfiNN_fXXX>], "n_exposures":..,"n_rows":..,"n_keys_gaia":..,"n_keys_roman":..}` |
| `split_files` | list | `[{"path":"roman/cal/SPLIT_M_1209.csv","sha256":..}, ...]` (L uses SPLIT_L_1209b.csv; README files listed too) |
| `holdout` | dict | the 12-08 science hold-out file + sha256 (never used in fitting); NGC 300 never trains |
| `references` | dict | per SCA, see below |
| `baseline` | dict | `{"vframe_centre_v2v3_arcsec":[V2,V3], "reference_wcs":[18 dataset names], "distortion":[18 file names], "bam":"roman_wfi_bam_0012.asdf", "frame":"gnomonic about V0, arcsec"}` |
| `cfg` | dict | Design config: `terms`, `cam_nint`, `fdeg`, `nh`, `ref_filt`, `filters`, `mag_knots`, `m0`, `magb_knots`, `col_knots`, `c0`, `colour`, `prior_sigma` (per-block overrides of the default prior sigmas) |
| `blocks` | list | `[[name, start, n], ...]` into `theta`. Camera blocks only: `cam`, `fdel`, `ph`, `mag`, `magb`, `col` (if fitted), `e1`. Exposure blocks (`aff`, ...) are NOT in the product |
| `magb` | dict | `{"included": bool, "knots": [..] or null, "note": ..}`. `included=false`: no `magb` block in `blocks`/`theta` and `magb_knots` is ignored (b(m) = 0) |
| `theta` | list[float] | camera coefficients (units: detector pixels) |
| `gauge` | str | `"camera blocks carry no focal-plane-wide 6p (cam at ref_filt, each fdel, e1); the per-exposure affine is always fitted in science"` |
| `per_exposure_model` | dict | the ladder level adopted by the gates, e.g. `{"terms":["aff"], "meaning":"6p affine baseline focal plane -> exposure tangent plane"}` |
| `evaluator` | dict | `{"module":"jsolve_<ver>.py","function":"camera_dpix","sha256":..,"roman_module":"roman_wfi_<ver>.py","sha256_roman":..}` |
| `known_issues` | list[str] | WFI07 hole mask, WFI16 has no LMC-M training data, grid-edge behaviour, NGC 300 WFI13/14 offset, dither-fallback cells, etc. |
| `gates` | dict | path + sha256 of the gate tables and a summary |

`references` layout, one entry per SCA `"WFI01"`..`"WFI18"`:

```
{"bam": {"roman_wfi_bam_0012.asdf": "base", "roman_wfi_bam_0009.asdf": "e1"},
 "distortion": {"base": <file>, "e1": <file of the M13 E1 group>},
 "epsf": <ePSF/psf reference names seen in the training catalogues' meta, per group>,
 "supported": true}
```

A catalogue whose BAM is not in `bam` is NOT supported. The loader must raise an error, not fall back.

## 2. Evaluating the camera

Reference: `camera_dpix(cfg, theta_blocks, x, y, sca, fi, phx, phy, mag, col, is_e1)` returns `(n,2)` = `(dx, dy)` in detector pixels.

- `theta_blocks = {name: theta[start:start+n]}`.
- `x, y` = catalogue `x_psf, y_psf` (0-based).
- `sca` = detector - 1.
- `fi` = index of the filter in `cfg.filters`.
- `phx = x - round(x)`, `phy = y - round(y)`.
- `mag` = Roman AB: `-2.5 log10(psf_flux/nJy) + 31.4`.
- `col` = see section 4.
- `is_e1` = see section 3.

The corrected pixel is `(x + dx, y + dy)`. It goes through the pinned baseline distortion of that SCA to (V2, V3), then gnomonic
about V0 to focal-plane (fx, fy) in arcsec. The per-exposure affine is then fitted in science.

The magnitude term is ONE function, evaluated identically for every detection (Gaia-matched or not). It was constrained by
Roman-internal matches only. A BP3M reimplementation must agree with camera_dpix to 1 µas. Test against `product/check_<ver>.parquet`
(inputs + expected dx, dy on random rows), which ships with the product.

Basis summary (the frozen code is authoritative):
- `cam`: cubic B-spline tensor, `cam_nint` uniform intervals on `xs = x/4088, ys = y/4088` (clipped to [0,1)).
- `fdel`: 2-d Legendre of total degree ≤ `fdeg` on `u = 2 xs - 1, v = 2 ys - 1`, per SCA×filter. The ref_filt delta is 0.
- `ph`: Fourier in pixel phase (`nh` harmonics, sin and cos) per filter; the x-phase terms act on dx only, the y-phase terms on dy only.
- `mag` (changed 12-09 23:00): per SCA×filter, hat(mag) on `mag_knots` (zero at `m0`, flat beyond the end knots) TIMES the within-SCA
  gradients `u` and `v` (no constant term). A per-SCA constant offset versus magnitude is common to every exposure of a star, so it is
  absorbed by the Roman-only star positions UNLESS the star is dithered onto another SCA; the per-SCA shift is carried by `magb`
  (below), so `mag` keeps no constant term.
  Column order: `(((sca*nf + fi)*2 + axis)*K + k)*2 + j`, with `j` = 0 for u and 1 for v.
- `magb` (v2): per SCA x filter x axis, `b(m) = sum_k c_k * max(0, p_k - m)` in pixels with hinges `p_k` = `magb_knots`
  (default `[20, 18]`; the largest knot is the PIVOT). b = 0 for m >= pivot; no constant term. Column order
  `((sca*nf + fi)*2 + axis)*K + k`; coefficients in px per magnitude. Fitted from Roman-only rows only (columns zero on Gaia rows in the
  fit; Gaia rows are held-out checks), evaluated identically on every detection. Constrained by stars dithered across SCAs.
  Gauge: sum over the 18 SCAs = 0 per filter x axis x hinge (a focal-plane-common b(m) moves every detection of a star equally and is
  absorbed by its key). Prior sigma 0.02 px/mag unless `cfg.prior_sigma.magb` says otherwise. Pivot choice: gtest5_L per-cell signed
  pull mu (rms over SCA x filter cells) reaches the faint-end level at mag 20 (Roman-only 0.12/0.15 at 20 vs 0.30/0.42 at 18).
- `col`: same structure as `mag`, with hat(colour) on `col_knots` (zero at `c0`), per SCA×filter, times `u` and `v`.
- `e1`: the FITTED RESIDUAL only: per SCA `1, u, v` for each axis (same u, v as fdel), with prior sigma 0.1 px and the 6p gauge.

## 3. BAM 0009 terms

e1 total (pixels) = `e1ref_dpix(det, x, y)` + the `e1` block.
- `e1ref_dpix` is the REFERENCE-FILE difference. It is computed by scripts/j13_e1_ref.py from the pinned WCS files: the M13 E1 F146 file
  (BAM 0009) minus the Q F146 file (BAM 0012), both detector -> v2v3, mapped to the focal plane, with a focal-plane-wide 6p removed.
  It is converted to pixels by the baseline Jacobian.
- It is shipped as a 17x17 grid per SCA (`e1ref/<name>.npz`, name and sha256 in `e1_reference`). It is evaluated by cubic interpolation,
  clamped to the grid span [4, 4083].
- Version e1ref_1209a: 27 mas rms over the focal plane, 11-51 mas per SCA, of which all but about 4 mas is a per-SCA 6p.
- Control (two BAM 0012 files): 0.00 mas.

These stay a theta block named `e1` (6 per SCA). `is_e1 = (catalogue meta ref_file BAM == "roman_wfi_bam_0009.asdf")`, from the
catalogue's own metadata. In the training data this is exactly M13 epoch 1. `e1` is ADDED to the base model for those detections.

## 4. Colour

`cfg.colour`:

```
{"name":"F087-F146", "blue":"F087", "red":"F146",
 "definition": per star key: unweighted mean Roman AB mag (clean detections) in blue minus that in red;
               star key = Gaia DR4 source_id, else the star's Roman-only cross-match key;
               the same value for every detection of the star,
 "default": "if either filter is missing: colour term = 0"}
```

- `cfg.col_knots` holds the data quantiles (2, 25, 50, 75, 98 %).
- `cfg.c0` holds the median colour.
- Colours outside the knots are clamped flat.
- If `col` is not among the blocks, there is no colour term.

## 5. Error-model JSON

Top-level keys: `schema` (`"roman_wfi_errmodel/2"`), `version`, `provisional`, `camera_version`, `rule`, `mag`, `cells`.

`cells["WFIxx|Fyyy"]` (detector 2-digit, filter) has these keys:
- `floor_mas` (per axis)
- `a_m`: {"<bin>": a}
- `n_m`: {"<bin>": n}
- `corr_mas` (per axis, or null)
- `n_exp_corr`

`mag` is the Roman AB magnitude above. Bin `b` = floor(mag) covers [b, b+1). The bins span 14..25: mag < 14 maps to bin 14, and mag ≥ 25 maps to bin 25.

a(m) evaluation:
- `b = clip(floor(mag), 14, 25)`, then `a = interp(b, calibrated bins, a values)`.
- This is linear in bin index between calibrated bins, and CLAMPED (flat) beyond the first and last calibrated bin.
- Only bins with n ≥ 20 are calibrated.

Variance rule, per axis, in mas²:

```
var_white = a(m)^2 * sigma_pipe^2 + floor_mas^2
```

- `sigma_pipe^2` = pipeline variance on that axis (x_psf_err², y_psf_err²), mapped through the baseline Jacobian to focal-plane mas.
- In development, the mean of the two axes was used.
- The product evaluator will apply a(m) to the full 2x2 mapped covariance: `C = a^2 J diag(xerr^2, yerr^2) J^T + floor^2 I`.

`corr_mas` is the correlated term. It is a COMMON offset per (exposure, SCA) per axis, i.e. the covariance between two detections of the
same exposure and SCA is `corr_mas^2` on each axis (0 otherwise). It is measured after the per-exposure affine. BP3M should carry it
either as a latent offset per (exposure, SCA) with prior N(0, corr_mas²), or in the full covariance. Adding it to the diagonal is only an
approximation, used for gate pulls.

A cell missing for a SCA×filter (e.g. no training data) means that combination is unsupported. The loader must raise an error.
