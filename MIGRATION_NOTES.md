# MIGRATION NOTES: real4c to v3j2cand 1.0.0 (J2_CAND), branch `gaia-j2cand` (from f02b4b9)

These notes follow the contract in `hst_dist_corr/GAIA_SYSTEMATICS_BP3M_HANDOFF.md` §15, 0.B/0.C, and the migration order of §8.

The package is `~/data_bootes/bp3m/pop_fit_review/freeze_v3j2cand/` (read-only). Its manifest sha256 is `68fb395c…77f4`, pinned in `bp3m/gaia_package.py:30`.

All outputs and evidence are in `~/data_bootes/bp3m/gaia_j2cand_1120/`.

## Code changes (file:line at the branch head)

### `bp3m/gaia_sys/v3j2cand.py` (new)
- This is the package reference module, vendored **unchanged** (sha256 `f2b1803a…`).
- `gaia_package.Package` refuses the vendored copy if its sha256 differs from `manifest.files['v3j2cand.py']`.

### `bp3m/gaia_package.py` (new): strict consumer
- **Settings:** `ENV_PACKAGE` / `ENV_KPOS` / `ENV_KPOS_NONE_TEST` (:26-28).
- **Pinned manifests:** `PINNED` (:30).
- **`package_dir` (:52):** the package directory is required. There is no default.
- **`Package` (:71):**
  - Checks the manifest pin and the vendored module.
  - Loads with `V.load`, which checks the sha256 of every file, refuses unknown schema/term/key/frame/zp/quasar rule, and runs the self-test.
  - `provenance()` and `key()` give the package identity for sidecars and cache keys.
  - `evaluate()` maps BP3M column names to the package inputs and calls `V.evaluate`. Nothing is filled.
  - `check_consumer_terms()` calls `V.assert_compatible`.
- **`load` / `set_package` / `active` (:163-178).**
- **Position table, `kpos_choice` (:194):**
  - The table must carry `model_id` v3j2cand and `package_manifest_sha256`.
  - All its terms go through `V.assert_compatible`.
  - `none` is TEST ONLY: it is refused unless `BP3M_GAIA_KPOS_NONE_TEST=1`.
  - `real4c_interim` does not exist (user, 11-20).
- **`ensure_quasar_ids` (:257):**
  - Gaia-CRF3 flags from the package template `quasar_ids`.
  - Uses Heidelberg sync (ESA as second mirror), an explicit MAXREC, and requires status OK.
  - Cached in `Gaia/corrected_bp3m/crf3/<stem>_v3j2cand_crf3.parquet` with a sidecar.
- **`n10_query_for` (:287):** the package template `n10_count` for `bp3m.gaia_n10`.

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
  - `table_tag` (:86): the file/model tag is `v3j2cand_kposnone` or `v3j2cand_kpos<sha8>`.
- **Conditioning sample:**
  - `package_sample_cols` (:216): `SAMPLE_QUERY_COLS` plus every manifest column it lacks (today only `ref_epoch`).
  - `download_conditioning_sample(pkg=)` (:255):
    - writes its own `*_condsample_r*_v3j2cand.csv`;
    - fails hard if a manifest column is missing;
    - puts `gaia_package` in the sidecar.
  - The canonical field download is **unchanged** on purpose. Changing its query would re-download and overwrite every field's `*_gaia.csv`. The package inputs come from the package's own sample download, cross-checked against the field CSV (gmag, ruwe, solution type).
- **Code hashes:** `_code_hashes(package=True)` (:300) covers the package module and wrapper, not gaia_v3 / bright_frame.
- **n10 and scan:**
  - `ensure_n10_counts(pkg=)` (:313) uses the template, its own cache file, and a radius check.
  - `scan_needed` (:338) handles kpos `none`.
  - `kpos_path` / `kpos_table` (:359, :378) use the package position table, never a real4c one.
- **Position factor:** `_position_factor 'unit'` (:549) is used for kpos `none`.
- **`build()` package branch:**
  - The kernel-loop branch is at :685.
  - **Quasar rows:** catalog-matched AND CRF3. Catalog-matched rows that are not in CRF3 become `value_source='qso_not_crf3'`, `v3_domain` False and never anchor. They are listed in the sidecar.
  - **Noise:** `V.evaluate` runs only on in-domain star rows plus the model's quasar rows. Out-of-domain rows keep the conditioned published block. They have no Gaia astrometry downstream. Nothing is clipped. The old real4c path clipped RUWE / G, which the package does not.
  - **Offsets:** frame `cgb21j2` and zp for every star row, from `V.frame_delta` / `V.zp_star`. They are asserted equal to `evaluate()`. They are applied after the 6p conditioning and the quality cuts, as in §8. CG&B21 is never applied separately.
  - **Model loop (:794-930):**
    - positions are `hst` (package table) or `unit`;
    - sidecar `gaia_package` (model_id, manifest/module sha256, frame id, kpos choice, self-test);
    - corrections `package_zp:…` and `package_frame:cgb21j2`;
    - audit columns `ipd_frac_multi_peak` and `is_crf3`;
    - the anchors file uses the package quasar noise (RUWE 1, mp 0, n10 0) and only CRF3 rows can anchor.
- **`default_spec` (:942):** `cov=as_given;floor=none;zp=l21`.
- **`ensure_field` (:974):**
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
- **Package setup (:885-902):**
  - strict load and self-test before any worker pool exists;
  - the kpos choice is checked;
  - `--gaia_field_modes` / `--gaia_popfit_*` are refused for packages (not ported);
  - package flags or env without `--gaia_corrected v3j2cand` are refused.
- **Indv cache key (C4):** `gaia_package_key` is written by `_indv_extra_cfg` (:1753) and must match in `_indv_cached` (:1867).

### `bp3m/pipeline/run_alignment.py` (:1006-1013)
- The v1 warm start from indv fits needs the same package key, plus the same table md5 for package runs.
- This matters because the spec string alone is identical for v3real4c and v3j2cand.

### `tests/test_gaia_package_v3j2cand.py` (new)
- Covers C1, C2 and C4, the input rules, the unreachable real4c paths, and the builder on a synthetic field.
- Runs without pytest (bp3m-test has none).

## Flags and environment
- `--gaia_corrected v3j2cand --gaia_model_package <freeze_v3j2cand> --gaia_kpos <kpos_hst_v3j2cand.json | none>`.
  - The env equivalents are `BP3M_GAIA_PACKAGE` and `BP3M_GAIA_KPOS`.
  - `none` needs `BP3M_GAIA_KPOS_NONE_TEST=1` (tests only).
- `BP3M_GAIA_SYNC=1` as usual.
  - The conditioning sample is fetched by synchronous Heidelberg slices.
  - n10 and CRF3 are fetched by sync upload joins with an explicit MAXREC and a status check.

## Unreachable for v3j2cand (assert / hard error, never a silent branch)
- `gaia_v3.py`, `bright_frame.py`, the kernel JSONs and `load_kernel` / `kernel_path`.
- Real4c k_pos / k_pm tables (`hst_1111_real4c_kpm`, `hst_1109_real4c_geom`).
- `gaia_modes` / `gaia_popfit_prior` (they call `load_kernel` and assert).
- Canonical or real4c Gaia tables while a package is set.

## Test commands
```
cd <worktree>; PYTHONPATH=$PWD conda run -n bp3m-test python tests/test_gaia_package_v3j2cand.py
SHIM_TMP=~/data_bootes/bp3m/gaia_j2cand_1120/shim_tmp PYTHONPATH=$PWD conda run -n bp3m-test python \
    ~/data_bootes/bp3m/gaia_j2cand_1120/tools/run_pytest_shim.py tests/test_gaia_corrected.py tests/test_gaia_model.py tests/test_gaia_modes.py
PYTHONPATH=$PWD BP3M_GAIA_SYNC=1 conda run -n bp3m-test python ~/data_bootes/bp3m/gaia_j2cand_1120/tools/c3_hvs3.py   # C3 (network)
bash ~/data_bootes/bp3m/gaia_j2cand_1120/tools/bench_chain.sh                                                         # B4 REF / OFF / J2
```

## What remains
1. **k_pos refit (user 11-20: FIRST; not launched).**
   - Scripts are in `gaia_j2cand_1120/kpos_refit/`: `make_stage3j.py` (asserted ports of the kpos_corr_1110 stage3d / floorgeom / stage3f scripts), `run_refit_v3j2cand.sh` and `finalize_table.py`.
   - The output is `kpos_hst_v3j2cand.json`, carrying model_id and the package sha.
   - Until it exists, production v3j2cand runs are refused (kpos `none` is test only).
2. **Field-mode files (`--gaia_field_modes`) and the Gaia pop-fit prior/export:** these are not ported.
   - The QSO conditioning noise must come from `Package.evaluate` (quasar rule).
   - The vendored `gaia_v3.build_gp_v3` computes it with real4c.
   - They are refused today.
   - After the port, rebuild per field: kernel unchanged, so only the QSO noise changes.
3. **Per field:** rebuild the corrected tables and QSO-anchor files with v3j2cand (new names; nothing deleted), then re-align once per arm (C4 keys force indv refits).
4. **The Euclid snapshot port** (`euclid/src_*`) and Pedro's `handoff-pedro` branch: neither touched; port this branch's diff.
5. **Open decisions:**
   - BP3M-vetted QSOs that are not in CRF3 (HVS3 3/7, Leo I 6/33, Draco 12/126) are excluded under the strict reading of the manifest quasar class.
   - Out-of-domain rows are not evaluated.
   - The manifest `status` string still says "STAGING - NOT FROZEN" while the README and handoff say FROZEN. The sha256 is the pinned one.

## Acceptance evidence (11-20)
- **C1 / C2 / C4:** `tests/test_gaia_package_v3j2cand.py` ALL PASS (9 tests).
  - The negative packages are refused both by the manifest pin and by the package's own strict loader.
  - The test table passes through BP3M's wrapper: max cov rel 4e-16 against the 1e-9 tolerance, offsets exact.
  - `kpos_hst_real4c.json` (hst_1111_real4c_kpm), `kpos_hst_real4c_1109_geom.json` (v3real4c) and `--gaia_kpos none` without the test env are all refused.
- **Existing Gaia tests (pytest shim):** 24 passed, 1 failed, 2 skipped, identical on f02b4b9 and on this branch. The failure, `test_real3_uses_all_source_counts`, is pre-existing: its counts miss 2p rows.
- **C3, HVS3:** full log in `gaia_j2cand_1120/logs/c3_hvs3.log`.
- **B4 bench (NGC_6638 v1, the memprof pattern, on a real-file copy):**
  - OFF (this branch, old model) vs REF (clean f02b4b9): all 11 data files and `run_config.json` are byte-identical.
  - J2 (`--gaia_corrected v3j2cand`, kpos none TEST ONLY): runs end to end (rc 0, 13 min including the package downloads, 1.18 GiB peak). `run_config` records `gaia_package`.

## Production snapshot for the restart: v3j2cand + the ev12 memory/speed switches (PLAN, not merged)
- **Adopted switches (user 11-20 00:21; `euclid/src_1119_ev12/README_ev12.txt`):**
  - `BP3M_MEMOPT=1` and `BP3M_MEMOPT_LU=1`: second-pass solves, pop fits and v1.
  - `BP3M_POST_PERSTAR=1`: second-pass solves and v1, NOT the pop fit.
  - `BP3M_MEMOPT_CHOL` was dropped.
- **Overlap with this branch:**
  - `solver.py` and `run_pop_fit.py`: **none**. This branch does not touch them (`_solve_one_pass`, `compute_analytic_posteriors`, helpers :226-256, `_joint_solve_pop`, the K_all chunking and the C_shared release are all ev12-only).
  - `gaia_corrected.py`, `gaia_model.py`, `gaia_n10.py`: identical in ev12 and f02b4b9, so this branch's version applies as is.
  - `bp3m_run.py`: different hunks.
    - This branch: argparse (+2 flags), the package block in `main()`, and the indv cache key (`_indv_extra_cfg` / `_indv_cached`).
    - ev12: other argparse / main / stage hunks.
  - `run_alignment.py`: one hunk here (the `_apply_indv_init` package-key check), next to ev12's indv-init edits.
- **Check done 11-20:**
  - `git diff f02b4b9 gaia-j2cand -- bp3m tests bp3m_run.py` is saved as `gaia_j2cand_1120/gaia_j2cand_vs_f02b4b9.patch`.
  - `patch --dry-run -p1` on `src_1119_ev12` applies cleanly: run_alignment at offset -158; bp3m_run hunks at +43 / +48 / +83. Nothing was written.
- **Plan, in order, after the k_pos refit table exists and the user confirms:**
  1. Copy `src_1119_ev12` to a new snapshot, e.g. `src_11xx_ev12j`. Never edit ev12 itself.
  2. Apply the patch with `patch -p1`.
  3. Add `bp3m/data/gaia_sys/kpos_hst_v3j2cand.json` (the refit).
  4. In the snapshot, run `tests/test_gaia_package_v3j2cand.py`, the shim run of the Gaia tests, and `validate_ev12.sh` B4 (switches on and off: byte-identical to ev12).
  5. Rerun the B4 v3j2cand bench with the real kpos table (no `BP3M_GAIA_KPOS_NONE_TEST`).
  6. Start production with `--gaia_corrected v3j2cand --gaia_model_package … --gaia_kpos …/kpos_hst_v3j2cand.json`, plus `BP3M_MEMOPT=1 BP3M_MEMOPT_LU=1` (+ `BP3M_POST_PERSTAR=1` for v1 and second-pass solves only).
  7. Port the same diff to main (commit, push, reinstall when no jobs run) and to the handoff-pedro branch.
- **Why the switches and the package are independent:** the switches change only how the solver inverts and accumulates. The package changes only the Gaia tables and keys read before the solve. The indv / v1 cache keys added here make a v3j2cand run refit indv instead of reusing real4c fits, whatever the switches are.
