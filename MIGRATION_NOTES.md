# MIGRATION NOTES: real4c to v3j2cand 1.1.0 (J2_CAND), branch `gaia-j2cand` (from f02b4b9)

These notes follow the contract in `hst_dist_corr/GAIA_SYSTEMATICS_BP3M_HANDOFF.md` §15, 0.B/0.C, and §15.1 (1.1.0), with the migration order of §8.

The package is `~/data_bootes/bp3m/pop_fit_review/freeze_v3j2cand_1.1/` (read-only, schema 2, FROZEN 11-20). Its manifest sha256 is `693f059a…9b13`, pinned with version 1.1.0 and schema 2 in `bp3m/gaia_package.py:31`.

**v3j2cand 1.0.0 (`freeze_v3j2cand/`, manifest `68fb395c…`) is superseded and REFUSED.** Its products under `gaia_j2cand_1120/` (hvs3/, kpos_refit/, the B4 `_vJ2` run) are kept as a record only.

## Changes 1.0.0 → 1.1.0 on this branch (commit 845acb6)
- **Module:** `bp3m/gaia_sys/v3j2cand.py` re-vendored unchanged from 1.1 (sha256 `7b8d4945…`; reads schema 1 and 2).
- **Pin:** `PINNED` holds the 1.1.0 manifest sha, version and schema. A 1.0.0 package fails the pin and, with the pin widened, the schema/version check (tested on the real 1.0.0 directory).
- **Quasar flag:** the manifest `quasar_flag` must be `gaia_crf3` / `gaiadr3.agn_cross_id` (`QUASAR_FLAG`, :32), and the CRF3 download mirrors must query that table.
  - The QSO rows of a package table are now the catalog-matched rows that are CRF3 members.
  - Other vetted QSOs (Quaia / MILLIQUAS outside CRF3) are **STARS**: star preparation, stellar noise, frame and zp, `is_qso = False`. They are listed in the sidecar as `catalog_qso_not_crf3_ids_as_stars`.
  - This replaces the 1.0.0-era exclusion (`qso_not_crf3`).
- **Quasar rule:** quasar multi-peak is now real (`quality_terms.multi_peak = shared`). RUWE and n10 stay stars-only. Both are applied by the package, and BP3M adds no rule.
- **Edges:** `c5G.off_below_G = 12.75` and `cgG.clamp_max_G = 20.5`, handled by the package. They are recorded in provenance as `edges`.
- **Release tag:** every product name carries the release tag `v3j2cand_1.1.0`: the conditioning sample, n10, CRF3, the table (`*_gaiacorr_v3j2cand_1.1.0_kposnone.csv`) and the anchors. 1.0.0 products therefore never match a 1.1 cache key, and the package key starts with `v3j2cand_1.1.0`.
- **Builds:** a build holds either only package models or none, because the QSO row sets differ.
- **§8 erratum (real4c k5 sign):** nothing here relied on the text. The real4c path runs the vendored code, and a grep finds no ×0.62 / ×0.36 constant.

All outputs and evidence are in `~/data_bootes/bp3m/gaia_j2cand_1120/`.

## Code changes (file:line at the branch head)

### `bp3m/gaia_sys/v3j2cand.py` (new)
- This is the package reference module, vendored **unchanged** (1.1: sha256 `7b8d4945…`).
- `gaia_package.Package` refuses the vendored copy if its sha256 differs from `manifest.files['v3j2cand.py']`.

### `bp3m/gaia_package.py` (new): strict consumer
- **Settings:** `ENV_PACKAGE` / `ENV_KPOS` / `ENV_KPOS_NONE_TEST` (:26-28).
- **Pinned release:** `PINNED` (:31), giving manifest sha, version and schema. `QUASAR_FLAG` (:32) lists the quasar definitions implemented.
- **`package_dir` (:54):** the package directory is required. There is no default.
- **`Package` (:73):**
  - Checks the manifest pin, the schema/version, `quasar_flag`, and the vendored module.
  - `tag` (:120) is the release tag used in file names (`v3j2cand_1.1.0`).
  - Loads with `V.load`, which checks the sha256 of every file, refuses unknown schema/term/key/frame/zp/quasar rule, and runs the self-test.
  - `provenance()` and `key()` give the package identity for sidecars and cache keys: version, schema, quality_terms, edges, quasar_flag, supersedes, manifest and module sha.
  - `evaluate()` maps BP3M column names to the package inputs and calls `V.evaluate`. Nothing is filled.
  - `check_consumer_terms()` calls `V.assert_compatible`.
- **`load` / `set_package` / `active` (:187-202).**
- **Position table, `kpos_choice` (:218):**
  - The table must carry `model_id` v3j2cand and `package_manifest_sha256`.
  - All its terms go through `V.assert_compatible`.
  - `none` is TEST ONLY: it is refused unless `BP3M_GAIA_KPOS_NONE_TEST=1`.
  - `real4c_interim` does not exist (user, 11-20).
- **`ensure_quasar_ids` (:281):**
  - Gaia-CRF3 flags from the package template `quasar_ids`.
  - Uses Heidelberg sync (ESA as second mirror), an explicit MAXREC, and requires status OK.
  - Cached in `Gaia/corrected_bp3m/crf3/<stem>_v3j2cand_1.1.0_crf3.parquet` with a sidecar.
- **`n10_query_for` (:312):** the package template `n10_count` for `bp3m.gaia_n10`.

### `bp3m/gaia_n10.py` (:38-60, :113-128, :140, :156, :174)
- New optional `query_for(tab)` argument, which supplies the package template.
- The template's count column is `n10`.
- With `query_for`, the sidecar records the template and a cache is reused only if its recorded query matches.
- Default behaviour is unchanged.

### `bp3m/gaia_corrected.py`
- **Model registry:**
  - `MODELS['v3j2cand']` (:68) and `PACKAGE_KERNELS` (:69).
  - `_pkg_guard` (:72): `load_kernel` and `kernel_path` **assert** for the package kernel, so the real4c-era code paths cannot be reached.
  - `_package` (:78).
  - `table_tag` (:86): the file/model tag is `v3j2cand_1.1.0_kposnone` or `v3j2cand_1.1.0_kpos<sha8>`.
- **Conditioning sample:**
  - `package_sample_cols` (:217): `SAMPLE_QUERY_COLS` plus every manifest column it lacks (today only `ref_epoch`).
  - `download_conditioning_sample(pkg=)` (:256):
    - writes its own `*_condsample_r*_v3j2cand_1.1.0.csv`;
    - fails hard if a manifest column is missing;
    - puts `gaia_package` in the sidecar.
  - The canonical field download is **unchanged** on purpose. Changing its query would re-download and overwrite every field's `*_gaia.csv`. The package inputs come from the package's own sample download, cross-checked against the field CSV (gmag, ruwe, solution type).
- **Code hashes:** `_code_hashes(package=True)` (:301) covers the package module and wrapper, not gaia_v3 / bright_frame.
- **n10 and scan:**
  - `ensure_n10_counts(pkg=)` (:314) uses the template, its own cache file, and a radius check.
  - `scan_needed` (:339) handles kpos `none`.
  - `kpos_path` / `kpos_table` (:360) use the package position table, never a real4c one.
- **Position factor:** `_position_factor 'unit'` (:550) is used for kpos `none`.
- **`build()` package branch:**
  - The package-only guard is at :579. The quasar set (catalog-matched AND CRF3) is at :592. The kernel-loop branch is at :700.
  - **Quasar rows (1.1 `quasar_flag`):** catalog-matched AND CRF3. Other catalog-matched rows are stars, listed in the sidecar.
  - **Noise:** `V.evaluate` runs only on in-domain star rows plus the model's quasar rows. Out-of-domain rows keep the conditioned published block. They have no Gaia astrometry downstream. Nothing is clipped. The old real4c path clipped RUWE / G, which the package does not.
  - **Offsets:** frame `cgb21j2` and zp for every star row, from `V.frame_delta` / `V.zp_star`. They are asserted equal to `evaluate()`. They are applied after the 6p conditioning and the quality cuts, as in §8. CG&B21 is never applied separately.
  - **Model loop (:808-950):**
    - positions are `hst` (package table) or `unit`;
    - sidecar `gaia_package` (model_id, manifest/module sha256, frame id, kpos choice, self-test);
    - corrections `package_zp:…` and `package_frame:cgb21j2`;
    - audit columns `ipd_frac_multi_peak` and `is_crf3`;
    - the anchors file uses the package quasar noise (1.1: real multi-peak; RUWE 1, n10 0) and only CRF3 rows can anchor.
- **`default_spec` (:955):** `cov=as_given;floor=none;zp=l21`.
- **`ensure_field` (:987):**
  - runs the package downloads (sample, n10, CRF3);
  - reuses a cached table only if the manifest sha, module sha, kpos key and CRF3 file sha all match.

### `bp3m/gaia_model.py`
- `provenance()` adds `gaia_package` only when a package is in use, so old run_configs are byte-identical.
- `package_provenance` (:145) and `package_key` (:154).
- `resolve_inherited_package` (:163, called at :247): downstream v2 / pop-fit stages inherit the alignment's package and kpos choice, or fail hard.
- `check_model_copies` (:414, :426): with a package set:
  - a canonical table or a real4c copy is refused;
  - a package copy must match the loaded package and kpos;
  - a package copy without a package set is refused.

### `bp3m_run.py`
- New flags `--gaia_model_package` and `--gaia_kpos` (:475).
- **Package setup (:885-902; set_package at :890):**
  - strict load and self-test before any worker pool exists;
  - the kpos choice is checked;
  - package flags or env without `--gaia_corrected v3j2cand` are refused.
- **Indv cache key (C4):** `gaia_package_key` is written by `_indv_extra_cfg` (:1753) and must match in `_indv_cached` (:1867).

### `bp3m/pipeline/run_alignment.py` (:1006-1014)
- The v1 warm start from indv fits needs the same package key, plus the same table md5 for package runs.
- This matters because the spec string alone is identical for v3real4c and v3j2cand.

### `tests/test_gaia_package_v3j2cand.py` (new)
- Covers C1, C2 and C4, the input rules, the unreachable real4c paths, and the builder on a synthetic field.
- 1.1 additions:
  - 20 negative packages built from 1.1, including missing or invalid schema-2 edge keys, a quality_terms mismatch, `quasar_flag` set to quaia / given an extra key / missing, a staging status, and a version mismatch;
  - the real 1.0.0 package is refused;
  - quasar multi-peak is required, and enters the quasar covariance while RUWE does not;
  - the non-CRF3 catalog QSO becomes a star.
- Runs without pytest (bp3m-test has none).

## Flags and environment
- `--gaia_corrected v3j2cand --gaia_model_package <freeze_v3j2cand_1.1> [--gaia_kpos installed | <table> | none]` (unset = installed = `kpos_hst_v3j2cand_1.1.json`, 11-23).
  - The env equivalents are `BP3M_GAIA_PACKAGE` and `BP3M_GAIA_KPOS`.
  - `none` needs `BP3M_GAIA_KPOS_NONE_TEST=1` (tests only).
- `BP3M_GAIA_SYNC=1` as usual.
  - The conditioning sample is fetched by synchronous Heidelberg slices.
  - n10 and CRF3 are fetched by sync upload joins with an explicit MAXREC and a status check.

## Unreachable for v3j2cand (assert / hard error, never a silent branch)
- `gaia_v3.py`, `bright_frame.py`, the kernel JSONs and `load_kernel` / `kernel_path`.
- Real4c k_pos / k_pm tables (`hst_1111_real4c_kpm`, `hst_1109_real4c_geom`).
- Canonical or real4c Gaia tables while a package is set.

## Test commands
```
cd <worktree>; PYTHONPATH=$PWD conda run -n bp3m-test python tests/test_gaia_package_v3j2cand.py
SHIM_TMP=~/data_bootes/bp3m/gaia_j2cand_1120/shim_tmp PYTHONPATH=$PWD conda run -n bp3m-test python \
    ~/data_bootes/bp3m/gaia_j2cand_1120/tools/run_pytest_shim.py tests/test_gaia_corrected.py tests/test_gaia_model.py tests/test_gaia_modes.py
PYTHONPATH=$PWD BP3M_GAIA_SYNC=1 conda run -n bp3m-test python ~/data_bootes/bp3m/gaia_j2cand_1120/tools/c3_hvs3_1.1.py   # C3 (network)
bash ~/data_bootes/bp3m/gaia_j2cand_1120/tools/bench_chain_1.1.sh                                                       # B4 OFF / J2 (1.1)
```

## What remains
1. **k_pos refit: DONE and INSTALLED (11-23, commit 993499c).** See "Installed HST position table" below.
2. **Field modes (`--gaia_field_modes`) and the Gaia pop-fit prior / masked export: PORTED (11-23, commit f7bf508).** See "Field modes and pop-fit prior" below.
   - After the port, rebuild per field: kernel unchanged, so only the QSO noise and the conditioning set (CRF3 only) change.
3. **Per field:** rebuild the corrected tables and QSO-anchor files with v3j2cand (new names; nothing deleted), then re-align once per arm (C4 keys force indv refits).
4. **The Euclid snapshot port** (`euclid/src_*`) and Pedro's `handoff-pedro` branch: neither touched; port this branch's diff.
5. **Decisions recorded:**
   - Non-CRF3 vetted QSOs are stars (1.1 `quasar_flag`; HVS3 3/7, Leo I 6/33, Draco 12/126).
   - Out-of-domain rows are not evaluated (conditioned published block, no astrometry downstream).
   - The 1.0.0 status-string inconsistency is fixed in 1.1: the loader checks version against status.

## Installed HST position table (11-23, commit 993499c)
- **File:** `bp3m/data/gaia_sys/kpos_hst_v3j2cand_1.1.json`, byte copy of `gaia_j2cand_1120/kpos_refit_1.1/` (ssh job 446d, rc 0, 11-23 09:48; user-approved).
  - version `hst_1123_v3j2cand_1.1_geom`; sha256 `41d0e6b59945962608b8981b596abf0614be04d8ad26fa98b1213c368d3815f2`; model_id v3j2cand; package manifest `693f059a…`, module `7b8d4945…`.
  - `bp3m/data` is gitignored: the file is force-added.
- **`gaia_package.KPOS_INSTALLED`** pins it (file, version, sha256, package manifest).
  - `--gaia_kpos` unset or `installed` = this table. A modified or missing installed copy is refused.
  - Every table (installed or an explicit path) still goes through `V.assert_compatible`, the model_id, and the manifest (+ module) sha checks. Tables tied to another model or package are refused; `none` stays TEST ONLY.
  - An explicit table fitted with the same package but not the installed one is accepted with a warning (future refits).
- **Provenance:** kpos key = `<version>:<file>:<sha256>` (package key → indv cache key `gaia_package_key`); the `kpos` dict (version, sha256, installed) is in run_config `gaia_package` and in every table / anchors / modes sidecar; table sidecars also carry `position_table` (file, sha256, version, all terms).
- The real4c-era code hashes exclude the package table, so installing it does not invalidate cached v3real* tables.

### Evidence (11-23)
- **CI:** `tests/test_gaia_package_v3j2cand.py` ALL PASS (12 tests; `logs/tests_port1123.log`): installed table pinned / default / tampered copy refused / other model, manifest or module refused / real4c k_pm block refused; builder with the installed table (PM block and values identical to kposnone, positions only scaled).
- **C4:** `hst_1111_real4c_kpm`, the 1109 geom table, kpos `none` without the test env: refused (same test).
- **Shim Gaia tests:** 24 passed, 1 failed (pre-existing `test_real3_uses_all_source_counts`), 2 skipped: unchanged.
- **HVS3 end to end** (`tools/c3_hvs3_kpos11.py`, `logs/c3_hvs3_kpos11.log`, figure `hvs3_1.1/fig_hvs3_kpos11_pos_err.png`): table `…_gaiacorr_v3j2cand_1.1.0_kpos41d0e6b5.csv`.
  - PM block and values identical to the 1.1 kposnone table (max |diff| 0); position block = the table law by hand to 6e-16.
  - ESA TAP was down (non-VOTable replies); the scan moments are the science cache of the same source set (cross-checked 11-09), equal to a fresh Heidelberg download 840/840.
  - σ_pos = sqrt((σ_ra² + σ_dec²)/2), in-domain stars, vs the real4c table (`hst_1111_real4c_kpm`); medians (16–84 %):

  | sol | G | n | σ r4c (mas) | σ j2+kpos (mas) | ratio |
  |---|---|---|---|---|---|
  | 5p | < 18 | 195 | 0.173 | 0.177 | 1.023 (1.022–1.023) |
  | 5p | 18–19 | 94 | 0.217 | 0.219 | 1.012 (1.007–1.016) |
  | 5p | 19–20 | 58 | 0.356 | 0.352 | 0.994 (0.983–0.998) |
  | 5p | ≥ 20 | 28 | 0.561 | 0.562 | 1.002 (0.987–1.003) |
  | 6p | < 18 | 2 | 0.329 | 0.414 | 1.261 |
  | 6p | 18–19 | 24 | 0.288 | 0.314 | 1.090 (1.060–1.125) |
  | 6p | 19–20 | 74 | 0.435 | 0.433 | 0.997 (0.965–1.037) |
  | 6p | ≥ 20 | 134 | 0.919 | 0.906 | 0.994 (0.982–1.010) |

  - Provenance: table sidecar `position_table` (file, sha, version) and `gaia_package.kpos`; anchors sidecar; run_config `gaia_package.kpos` (installed True); indv key ends `kpos=hst_1123_v3j2cand_1.1_geom:kpos_hst_v3j2cand_1.1.json:41d0e6b5…`. The kposnone copy is refused with the installed table set.
- **B4 v1 (NGC_6638, `bench_b4/validation`):** OFF12 (old model, this branch) vs REF (clean f02b4b9): 0 files not byte-identical. J2K (v3j2cand + installed table, no test env): rc 0, 1:39, 1.25 GiB peak; run_config kpos installed True. (ESA down: scan moments = the science cache of the same source set.)

### CAVEAT: k_pos at its lower bound (KPOS_KMIN = 1)
The fit parametrises k_pos = 1 + exp(x) with x ≥ −6, so k ≥ 1.0025 (the bound). Bootstrap = 10 field-resampled replicates per solution type (5p: `…iso_axiss…final_5p_boot.npz`; 6p: 5 seeds × 2, `…scan_axiss…final_s20?_6p_boot.npz`).

| bin | best k | boot median | 16–84 % | replicates at the bound (k < 1.003) | k < 1.01 | below best |
|---|---|---|---|---|---|---|
| 5p G < 18 | 1.0237 | 1.104 | 1.024–1.357 | 1/10 | 1/10 | 2/10 |
| 5p 18–19 | 1.0051 | 1.006 | 1.005–1.119 | 0/10 | 6/10 | 3/10 |
| 5p 19–20 | 1.1904 | 1.182 | 1.090–1.212 | 0/10 | 0 | 6/10 |
| 5p 20–21 | 1.0845 | 1.069 | 1.039–1.100 | 1/10 | 1/10 | 8/10 |
| 6p G < 18 | 1.3118 | 1.315 | 1.009–1.648 | 2/10 | 2/10 | 5/10 |
| 6p 18–19 | 1.0403 | 1.015 | 1.003–1.047 | **4/10** | 5/10 | 6/10 |
| 6p 19–20 | 1.1514 | 1.130 | 1.060–1.156 | 1/10 | 1/10 | 7/10 |
| 6p 20–21 | 1.2257 | 1.212 | 1.205–1.263 | 0/10 | 0 | 6/10 |

- 5p G < 18 and 18–19: the best fit sits at the lower edge of the interval. The replicates are bimodal: 5p G < 18 has 5/10 at k ≤ 1.025 (one exactly at the bound) and 5/10 at 1.18–1.53; 5p 18–19 has 6/10 at k ≤ 1.006 and 4/10 at 1.09–1.14. The fit is pressing on KPOS_KMIN = 1 (published errors not overestimated); k is degenerate with the n10-class position floor, which dominates bright stars.
- The same holds for 6p 18–19 (4/10 replicates at the bound), which the user did not flag.
- Impact (HVS3 5p): the floor carries 93 % (G < 18) and 66 % (18–19) of the position variance; k at the bootstrap p84 instead of the best fit would raise σ_pos by ×1.027 and ×1.040.
- 10 replicates only: the quoted 16–84 % are coarse.

## Conservative 5p bright k_pos: hst_1123_v3j2cand_1.1_geom_cons (user decisions 11-23)
- **(b)** For 5p G < 18 and 18–19, k_pos = the bootstrap p84 (1.357 and 1.1185; fitted values were 1.0237 and 1.0051), because those bootstraps are bimodal at the k = 1 bound. Every other entry, including 6p, stays as fitted.
  - Table `kpos_refit_1.1/kpos_hst_v3j2cand_1.1_cons.json` (the original is kept), sha256 `f5edb8fa594b640f432248b145b12eb5674bd4b38498329e98d3a98231a9dd57`. Its provenance records the note, the fitted values and the parent sha.
  - Installed as `bp3m/data/gaia_sys/kpos_hst_v3j2cand_1.1_cons.json`; `KPOS_INSTALLED` re-pinned to it.
  - The fitted `hst_1123_v3j2cand_1.1_geom` (41d0e6b5…) is removed from the tree (kept in git history, 993499c). It is listed in `KPOS_SUPERSEDED` and REFUSED everywhere, not only as the default.
- **(a)** POST_PERSTAR is accepted for v3j2cand runs at the measured level (≤ 1.9e-11 normalised on B4).
- **Evidence:**
  - CI ALL PASS (12 tests, incl. the superseded table refused; `logs/tests_cons.log`); C4 refusals unchanged; shim 24/1 (pre-existing)/2.
  - HVS3 (`tools/c3_hvs3_kpos11cons.py`, `logs/c3_hvs3_kpos11cons.log`, figure `hvs3_1.1/fig_hvs3_kpos11cons_pos_err.png`): σ_pos ratio vs real4c, 5p G < 18 1.052 (16–84 1.030–1.094; fitted table 1.023); 5p 18–19 1.057 (1.051–1.065; was 1.012). All other bins unchanged. Position block = table law to 6e-16.

## Production snapshot `euclid/src_1123_ev14` (11-23; ev13 kept as the record; not launched)
- Built as ev13 + `gaia_j2cand_1120/ev13_to_ev14.patch` (`git diff 4a6461b 98aa567`, sha256 `9d11686d…`). Full patch vs f02b4b9: `gaia_j2cand_1.1_cons_vs_f02b4b9.patch` (sha256 `af1fc734…`).
- The Gaia-model files equal branch 98aa567; the installed table is `kpos_hst_v3j2cand_1.1_cons.json` (f5edb8fa…). `README_ev14.txt` lists the switches (POST_PERSTAR for v1, second pass and v3j2cand), shas and MEM_GB.
- **B4 v3j2cand OFF:** ev14 vs ev13 (`_vE14OFF` vs `_vE13OFFnc`): 0 files not byte-identical.
- **B4 v3j2cand ON:** ALL switches + cons table (`_vE14J2ALLb`): rc 0, 1:26, 1.25 GiB; run_config kpos `_geom_cons`, installed True.
  - `runs/v1_vE14J2ALL` holds only a refused mis-invocation (wrong package path; no results; NOTE.txt).
- Rebuild plan (not launched): `gaia_j2cand_1120/REBUILD_PLAN.md`.

## Field modes and pop-fit prior (11-23, commit f7bf508; handoff §15 §6 items 6–7, §15.1)
- **Kernel:** from the package (`V.kernel_params`), identical to the real4c kernel (B_mid, B_large, B_short, θ, β, a6, G_ref: max |diff| 0).
- **QSO conditioning noise:** `gaia_modes.package_qso_noise` = `V.evaluate` with is_qso True under the package quality_terms (real ipd_frac_multi_peak, shared; RUWE and n10 star-only), on the raw published block as in the real4c recipe.
  - The vendored `gaia_v3.build_gp_v3` (never edited) does the kriging. It gets the package covariance as q_S with an identity noise law (`package_cal`: k = 1, no floor, crowding or short term), asserted to return q_S bit for bit.
- **Conditioning set (BP3M field modes):** Gaia-CRF3 members only (manifest quasar_flag; pop_fit notes the CRF3-only flag is for external consumers). Other MILLIQUAS-vetted candidates are dropped and counted in the sidecar (`n_not_crf3_dropped`).
  - Their package inputs come by source_id through the package template `by_source_id` (`gaia_package.ensure_qso_features`, cached + sidecar; G cross-check at 1e-5 mag, since the TAP G is float32); CRF3 via `quasar_ids`.
- **Names / reuse:** `ensure_modes` uses the package table tag (anchors and modes names `…_v3j2cand_1.1.0_kpos41d0e6b5…`) and the package key in its reuse check; sidecars carry `gaia_package` + key.
- **Pop-fit prior (`--gaia_popfit_prior`):** rebuilds pop_fit's GP with the package quasar noise on the dumped conditioning QSOs. pop_fit 1.1 makes every MILLIQUAS-vetted conditioning QSO a quasar row (pending S32), so the prior follows pop_fit's set, not CRF3 only.
  - The dump must carry `q_mp`; without it the run is a hard error.
  - **OPEN:** pop_fit 1.1 `fit.py --dump-gp-inputs` does not save q_mp yet, and no 1.1 dump exists (the 11-20 dump lane died). Until the pop_fit side adds it, `--gaia_popfit_prior` cannot run with v3j2cand.
- **Masked export (`--gaia_popfit_export`):** kernel only (no QSO conditioning, M4.2); the export's `calib_sha256` must equal the package params sha.
- **bp3m_run:** the package refusal of `--gaia_field_modes` / `--gaia_popfit_*` is removed.

### Evidence (HVS3, `tools/port_modes_prior_hvs3.py`, `logs/port_modes_prior_hvs3.log`, figure `port_1123/fig_port_modes_prior_hvs3.png`)
- **A. real4c path:** real4c field modes + a synthetic real4c pop-fit-prior file built by the clean f02b4b9 snapshot and by this branch: all 10 arrays of each byte-identical, meta identical (timings / created / code hashes excluded).
- **B. package modes:**
  - 209 vetted QSOs, 197 CRF3 used (12 dropped).
  - Conditioning noise == the FROZEN package module (imported from the package dir) `evaluate()` bitwise.
  - The whole conditioning == pop_fit's own 1.1 `build_gp_v3` (q_mp) on the same inputs: m_Z 5e-16, L_Z 9e-17, W3 / FITC 0, centre posterior 3e-16 relative.
  - QSO σ_pmra package / real4c law: median 0.998 (0.956–1.083; mp > 0 for 8 %).
  - vs real4c modes: K 57 → 57; centre field (4.36, −0.79, −4.79) → (5.49, −1.05, −5.09) µas(/yr) ± ~(18, 20, 11); M pmra median shift +1.2 µas/yr; field sd unchanged (ratio 1.000).
- **C. package prior:**
  - Synthetic trace + dump from pop_fit's 1.1 GP: gp_sys_center draws reproduced to 3.5e-18 mas/yr.
  - A dump without q_mp is refused.
  - With the real4c QSO noise the centre would move by 0.35 µas/yr, so the verification would fail.
- **D. masked export:** accepted with the package params sha (centroid reproduced exactly); refused with another sha.
- **CI:** `test_field_mode_conditioning_noise_from_package` (no network).
- **No overwrite (11-23 fix, coordinator / user hard rule):** `ensure_modes` reuses a modes file when inputs, footprints, MODES_VERSION, model / package key and the COMPUTATION code (vendored gaia_v3 / qso_prep; package module via the key) match. The wrapper modules `gaia_modes.py` / `gaia_package.py` are recorded but not compared (an output-changing edit there must bump MODES_VERSION).
  - If the canonical file exists and does not match, the rebuild goes to a NEW name `<stem>_r<key8>.npz`; an existing file is never rebuilt in place (a non-matching `_r<key8>` file is a hard error).
  - Evidence (`tools/modes_noclobber_hvs3.py`, `logs/modes_noclobber_hvs3.log`, HVS3 real4c copies in `port_1123/noclobber/`):
    - S1: f02b4b9 builds the modes; this branch reuses it (same path; npz + sidecar sha and mtime unchanged).
    - S2: an existing file recorded with another gaia_v3.py sha is kept untouched; the rebuild goes to `…_fpfull-tab_r715d9447.npz`, with arrays byte-identical to the existing file.
  - The pop-fit prior / masked-export reuse checks do not compare code (as before), so they never rebuild on a code edit.

## Acceptance evidence for 1.1.0 (11-20)
- **C1 / C2 / C4:** `tests/test_gaia_package_v3j2cand.py` ALL PASS (10 tests; log `gaia_j2cand_1120/logs/tests_1.1.log`).
  - **C2:** the 1.1 test table passes through BP3M's wrapper within the manifest tolerances (cov rel ≤ 1e-9, offsets ≤ 1e-6).
  - **C1:** 20 negative 1.1 copies are refused by the pin and by the strict loader. The real 1.0.0 package is refused.
  - **C4:** `hst_1111_real4c_kpm`, the 1109 geom table and kpos `none` without the test env are refused.
- **Existing Gaia tests (shim):** 24 passed, 1 failed (pre-existing), 2 skipped. Unchanged.
- **C3, HVS3:** fresh 1.1-tagged copy, `hvs3_1.1/`; log `logs/c3_hvs3_1.1.log`.
  - Table covariance vs the frozen 1.1 module on the same 616 rows: max abs 3.6e-15, max rel 5.6e-15.
  - Values vs real4c + CG&B21: max 2.8e-14 mas/yr; parallax identical.
  - n10 from the template is identical on 616/616 rows.
  - Quasars: 4 CRF3. The other 3 catalog-matched QSOs are now stars. Anchors drop from 7 (r4c) to 4.
  - Provenance: version 1.1.0, schema 2, manifest `693f059a…`, module `7b8d4945…`, quality_terms, edges and quasar_flag, in the table, anchors, sample and run_config.
  - A 1.0.0-built table is refused with 1.1 loaded (`logs/c3_v100_table_refused.log`), and so are the real4c and canonical tables.
  - σ_pmra ratio j2 1.1 / r4c table (r4c includes `hst_1111` k_pm): all stars 0.972; 5p G 12.75–14.5: 1.025.
  - HVS3 has no 5p star at G < 12.75 and only 5 faint crowded stars at G > 20.5 (0.949; vs the real4c law without k_pm 1.003).
- **NGC_6638 (B4 copy, dense):** `logs/sigma_ratio_ngc6638_1.1.log`. σ_pmra ratio j2 1.1 / r4c table (incl. k_pm), medians with 5–95 %:

  | bin | n | median | 5–95 % |
  |---|---|---|---|
  | bright 5p, G < 12.75 | 51 | 1.067 | 0.74–1.43 |
  | 5p, G 12.75–14.5 | 485 | 0.992 | — |
  | G 17–19 | 19,696 | 0.896 | — |
  | faint crowded, G > 20.5 (all n10 ≥ 10) | 354 | 0.966 | 0.90–1.03 |
  | all in-domain stars | 71,033 | 0.881 | — |

  NGC_6638 has no CRF3 quasars.
- **B4 bench:** results in `bench_b4/validation/`.
  - OFF11 (this branch, old model) vs REF (clean f02b4b9): 11/11 data files and `run_config.json` byte-identical.
  - J211 (1.1, kpos none TEST ONLY): runs end to end, rc 0, 6:55, 1.23 GiB peak. `run_config` records `gaia_package` 1.1.0 with the sha.
- **k_pos refit dry run (1.1):** see "What remains" 1.

## Acceptance evidence for 1.0.0 (11-20, superseded; kept for the record)
- **C1 / C2 / C4:** `tests/test_gaia_package_v3j2cand.py` ALL PASS (9 tests).
  - The negative packages are refused both by the manifest pin and by the package's own strict loader.
  - The test table passes through BP3M's wrapper: max cov rel 4e-16 against the 1e-9 tolerance, offsets exact.
  - `kpos_hst_real4c.json` (hst_1111_real4c_kpm), `kpos_hst_real4c_1109_geom.json` (v3real4c) and `--gaia_kpos none` without the test env are all refused.
- **Existing Gaia tests (pytest shim):** 24 passed, 1 failed, 2 skipped, identical on f02b4b9 and on this branch. The failure, `test_real3_uses_all_source_counts`, is pre-existing: its counts miss 2p rows.
- **C3, HVS3:** full log in `gaia_j2cand_1120/logs/c3_hvs3.log`.
- **B4 bench (NGC_6638 v1, the memprof pattern, on a real-file copy):**
  - OFF (this branch, old model) vs REF (clean f02b4b9): all 11 data files and `run_config.json` are byte-identical.
  - J2 (`--gaia_corrected v3j2cand`, kpos none TEST ONLY): runs end to end (rc 0, 13 min including the package downloads, 1.18 GiB peak). `run_config` records `gaia_package`.

## Production snapshot BUILT: `euclid/src_1123_ev13` (11-23; not launched)
- `src_1119_ev12` copied (ev12 untouched) and patched with `gaia_j2cand_1120/gaia_j2cand_1.1_kpos_ports_vs_f02b4b9.patch` (`git diff f02b4b9 <head> -- bp3m tests bp3m_run.py`; regenerated after the no-overwrite fix, see below).
  - Clean `patch -p1` (run_alignment offset −158; bp3m_run +43/+48/+83); the `.orig` backups were removed.
  - The installed table sha is verified in the snapshot.
- `README_ev13.txt` covers: switches, package path + manifest sha, kpos table + sha, MEM_GB (pop fit ~8, solve 12–14).
- **Tests in ev13:** CI ALL PASS; shim 24/1 (pre-existing)/2.
- **Validation** (`tools/validate_ev13.sh`, memprof_1119 benches, new suffixes `_vE13*`, logs `logs/validate_ev13_B*.log`, figure `ev13_validation/fig_ev13_validation.png`):
  - With v3j2cand OFF, ev13 vs ev12 with the same switches gives 0 files not byte-identical on B1 (OFF / LU / PS / ALL), B2 (OFF / LU / PS) and B4 (OFF / LU / PS / ALL). ALL compares against an ev12 ALL run made here (`_vALL12`).
  - **v3j2cand ON:** B4 with ev13 + ALL switches + package + installed table: rc 0, 1.25 GiB.
    - Against the no-switch worktree run: sigmas ≤ 2.2e-16 relative; `v_cov_marginalised` ≤ 1.9e-11 normalised. The exception is 452 near-zero-variance entries (σ < 1e-8), which differ by roundoff from the POST_PERSTAR summation order.
    - B1 / B2 ON were not run: they need a v3j2cand alignment of the bench field first.
  - **After the no-overwrite fix (9386702):** ev13 updated with the incremental `gaia_modes.py` diff (now equal to the branch head). Full patch regenerated: `gaia_j2cand_1.1_kpos_ports_noclobber_vs_f02b4b9.patch`, sha256 `6c7300df…`. B4 OFF rerun (`_vE13OFFnc`): 0 files not byte-identical vs ev12 OFF12.

## Production snapshot for the restart: v3j2cand 1.1.0 + the ev12 switches (MEMOPT / LU / POST_PERSTAR, SATFRAG) (PLAN of 11-20; executed as src_1123_ev13 above)
- **Adopted switches (user 11-20 00:21; `euclid/src_1119_ev12/README_ev12.txt`):**
  - `BP3M_MEMOPT=1` and `BP3M_MEMOPT_LU=1`: second-pass solves, pop fits and v1.
  - `BP3M_POST_PERSTAR=1`: second-pass solves and v1, NOT the pop fit.
  - `BP3M_MEMOPT_CHOL` was dropped.
  - `BP3M_EUCLID_SATFRAG=1` (user 11-19, every field): the Euclid saturated-fragment mask, already in ev12 (`bp3m/pipeline/euclid_store.py`, `load_detector`). This branch does not touch `euclid_store.py`, so there is no overlap.
- **Overlap with this branch:**
  - `solver.py` and `run_pop_fit.py`: **none**. This branch does not touch them (`_solve_one_pass`, `compute_analytic_posteriors`, helpers :226-256, `_joint_solve_pop`, the K_all chunking and the C_shared release are all ev12-only).
  - `gaia_corrected.py`, `gaia_model.py`, `gaia_n10.py`: identical in ev12 and f02b4b9, so this branch's version applies as is.
  - `bp3m_run.py`: different hunks.
    - This branch: argparse (+2 flags), the package block in `main()`, and the indv cache key (`_indv_extra_cfg` / `_indv_cached`).
    - ev12: other argparse / main / stage hunks.
  - `run_alignment.py`: one hunk here (the `_apply_indv_init` package-key check), next to ev12's indv-init edits.
- **Check done 11-20 (1.1):**
  - `git diff f02b4b9 845acb6 -- bp3m tests bp3m_run.py` is saved as `gaia_j2cand_1120/gaia_j2cand_1.1_vs_f02b4b9.patch`. It includes the 1.1 module, the pin and the quasar-flag code.
  - `patch --dry-run -p1` on `src_1119_ev12` applies cleanly (rc 0): run_alignment at offset -158; bp3m_run at +43 / +48 / +83. Nothing was written.
  - The 1.0.0 patch (`gaia_j2cand_vs_f02b4b9.patch`) is superseded. Never apply it.
- **Plan, in order, after the k_pos refit table exists and the user confirms:**
  1. Copy `src_1119_ev12` to a new snapshot, e.g. `src_11xx_ev12j`. Never edit ev12 itself.
  2. Apply the patch with `patch -p1`.
  3. Add `bp3m/data/gaia_sys/kpos_hst_v3j2cand_1.1.json` (the refit; model_id v3j2cand, package 1.1.0 and its sha inside).
  4. In the snapshot, run:
     - `tests/test_gaia_package_v3j2cand.py`;
     - the shim run of the Gaia tests;
     - `validate_ev12.sh` B4, with switches on and off, byte-identical to ev12;
     - the SATFRAG off/on checks of its adoption (off byte-identical to ev12; HVS3 on reproduces ev12).
  5. Rerun the B4 v3j2cand bench with the real kpos table (no `BP3M_GAIA_KPOS_NONE_TEST`).
  6. Start production with:
     - `--gaia_corrected v3j2cand --gaia_model_package …/freeze_v3j2cand_1.1 --gaia_kpos …/kpos_hst_v3j2cand_1.1.json`;
     - `BP3M_MEMOPT=1 BP3M_MEMOPT_LU=1`, plus `BP3M_POST_PERSTAR=1` for v1 and second-pass solves only (not pop fits);
     - `BP3M_EUCLID_SATFRAG=1` for Euclid second-pass writes and solves;
     - `BP3M_GAIA_SYNC=1` and `BP3M_REQUIRE_CACHED=1` as usual. The new Gaia model forces an indv refit through the C4 keys, but no re-match.
  7. Port the same diff to main (commit, push, reinstall when no jobs run) and to the handoff-pedro branch.
- **Why the switches and the package are independent:** the switches change only how the solver inverts and accumulates. The package changes only the Gaia tables and keys read before the solve. The indv / v1 cache keys added here make a v3j2cand run refit indv instead of reusing real4c fits, whatever the switches are.
