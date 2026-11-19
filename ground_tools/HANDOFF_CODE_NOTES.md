# ground_tools: code notes for the `handoff-pedro` branch (2026-11-19)

This branch is meant to be forked and run from **your own clone**. Nothing in it writes into kmckinnon's trees when you run it
as another user:
- outputs go under `$GROUND_WORK_ROOT`;
- `guard_output()` refuses any output path that resolves into `/bootes_raid6/users/kmckinnon` or `/home/jupyter-kmckinnon`
  (symlinks such as `~/data_kevin` included) unless the user is `jupyter-kmckinnon`.

Branch history (base `c0c1eb7`, branch `gaia-model`):
1. snapshot of kmckinnon's uncommitted tracked changes (k_pos table `hst_1111_real4c_kpm`, `INDV_FIT_VERSION = 3`);
2. `ground_tools/`: loose ground code copied verbatim;
3. configurable paths, plus the output guard;
4. env specs;
5. this file.

---------------------------------------------------------------------------------------------------------------------

## 1. What was added

| dir | from (`K` = `/bootes_raid6/users/kmckinnon/bp3m`) | content |
|---|---|---|
| `common/` | new | `paths.py` (helpers), `paths.sh` (bash twin), `__init__.py` |
| `cfht_sextractor/` | `K/cfht_sextractor` | `scripts/` (*.py, *.sh), `config/` (SExtractor / PSFEx configs), `README.md`, `RESULTS.md`, `dp2/*.py,*.sh`, `cosmos/run_lanes_cosmos.sh`, `cosmos/coverage/*.py`, `cosmos/scripts/download_cosmos.sh` |
| `cfht_sextractor/gd1/` | `K/cfht_sextractor/gd1` | `scripts/` (104 .py + 22 .sh, no `.bak`), `README.md`, `JOINT_SOLVE_DESIGN.md`, `joint/JOINT_R3_STATUS.md`, `release/r1/README_r1.md`, `release/r2/README_r2.md` |
| `ground_xycal/` | `K/ground_xycal` | `gxy/` (code, no `.bak`), `DESIGN.md`, `run_*.sh`, `resume_after_restart_1110.sh` (not `src_c0c1eb7`, `fields`, census outputs, logs) |
| `unions_legacy/` | `K/CFHT/UNIONS/*.py` (top level) | 11 legacy UNIONS build / Gaia-xmatch / alignment scripts |
| `rubin_xy/` | `K/Rubin/LSST/calib_explore/{xy/extract_xy.py, xy/p2a_vd_cv.py, rubin_resid.py}`, `K/Rubin/LSST/ground_surveys/scripts/make_tiles.py` | only what gxy imports: `extract_xy` (`propagate`, `PAT`, `MAS`, `T2016`, `c5`), `p2a_vd_cv` (stage_a / stage_b / vd_coeffs), `rubin_resid` (imported by both at module load), `make_tiles` (`common.tiles_for`) |
| `envs/` | `conda env export --no-builds` | `bp3m-ground.yml` (env `bp3m-pedro`, from `bp3m-test`), `sextr-cfht.yml` (env `sextr-pedro`, from `sextr_cfht`); no prefix, no editable bp3m |
| `gt_paths.py` (x6) | new | identical shims next to the plain-file scripts (`cfht_sextractor/scripts`, `dp2`, `gd1/scripts`, `ground_xycal/gxy`, `unions_legacy`, `rubin_xy`). Each one appends the checkout root to `sys.path` and re-exports `ground_tools.common.paths` |
| `.gitignore` | new | data formats, logs, pids, output dirs: outputs can never be committed |

Not copied: data, catalogues, FITS, parquet, npz, logs, pid files, outputs, `.bak*`, `__pycache__`, files > 1 MB, the
`src_c0c1eb7` snapshot, and the rest of the Rubin `calib_explore` tree.

Secrets scan (`token|password|passwd|secret|api_key|BEGIN .*PRIVATE`, plus `bearer|authorization|*_token|ghp_|github_pat`):
- one hit, `cfht_sextractor/gd1/scripts/ps1_casjobs.py`. It READS `~/.casjobs_credentials` of the running user at run time
  and scrubs the password from exceptions. It contains no literal credential, so it was kept;
- no credential files were copied;
- the env specs hit only on package names (`asttokens`, `secretstorage`).

`environment.yml` (repo root) gained `numba`, `pyarrow`, `healpy` and `pyvo`.

---------------------------------------------------------------------------------------------------------------------

## 2. Environment variables

| var | meaning | default | used by |
|---|---|---|---|
| `GROUND_DATA_ROOT` | read-only input root | `/bootes_raid6/users/kmckinnon/bp3m` | `paths.data_root()`, `paths.sh gt_data_root`, `bp3m_run.py` (`--cfht_dir`, `--delve_dir` defaults), `ground_to_gaia_xmatch/delve.py` |
| `GROUND_WORK_ROOT` | output root, **required** by every writing script (no default; unset = clear `SystemExit` / exit 2) | none | `paths.work_root()`, `gt_work_root`, `ground_to_gaia_xmatch/scripts/new_field.py` (`--root` default) |
| `SEXTR_BIN` | dir with `sex` / `psfex` (and the SExtractor env's `python`) | `$CONDA_PREFIX/bin` | `gt_sextr_path` in every lane / extraction script |
| `BP3M_HOME` | unchanged bp3m meaning: `config.toml` gives `lib_dir`, `pos_corr_model` | `~/.bp3m` | `paths.lib_dir()` (via `bp3m.pipeline.qso_vetting._resolve_lib_dir`; fallback `$GROUND_DATA_ROOT/../bp3m_lib`) |
| `BP3M_ENV` / `SEXTR_ENV` | conda env names for `conda run -n` in job scripts | `bp3m-test` / `sextr_cfht` | gd1 `joint_chain_1105.sh`, `joint_chain_m68_1110.sh`, `joint_job_*.sh`; `launch_bulk_cfht.sh` (`BP3M_ENV`); `unions_legacy` subprocesses (`BP3M_ENV`) |
| `BP3M_PY` / `SEXTR_PY` | direct python of the bp3m / SExtractor env in job scripts | `python` on PATH (after `gt_sextr_path` for `SEXTR_PY`) | gd1 shell scripts, `gxy/spot.sh` (`BP3M_PY`) |
| `JOINT_SRC` | checkout whose `bp3m/ground/joint.py` the gd1 joint jobs snapshot into `joint/<TAG>/code_*` | this checkout | gd1 `joint_chain_1105.sh`, `joint_chain_m68_1110.sh`, `joint_job_arms.sh`, `joint_job_pilot.sh` |
| `FIELD_ROOT` / `REPO` | `launch_bulk_cfht.sh`: field root (required, written) / checkout | none / this checkout | `ground_to_gaia_xmatch/scripts/launch_bulk_cfht.sh` |
| `GXY_MEGACAM_SRC` | MegaCam LDAC tree that `gxy/adapt_megacam.py` reads | `$GROUND_DATA_ROOT/cfht_sextractor` | `gxy/adapt_megacam.py` |
| `GT_USER_OVERRIDE` | **tests only**: user name that `paths.sh gt_guard_output` checks | `id -un` | `paths.sh` |

Work-tree layout under `$GROUND_WORK_ROOT`: each tool's working dir holds the products it writes and later re-reads. Raw
inputs come from `$GROUND_DATA_ROOT`, or from read-only symlinks you place in the working dir (as in draft A section 8).

| tool | working dir | what it expects there (symlink read-only inputs if you reuse kmckinnon's) |
|---|---|---|
| cfht_sextractor recipe (`run_batch.sh`, `val_*`, `query_*`, `fetch_gaia.py`) | `$GROUND_WORK_ROOT/cfht_sextractor` | `data/`, `out/`, `frames.txt`, `validation/` |
| dp2 / cosmos lanes and downloads | `$GROUND_WORK_ROOT/cfht_sextractor/{dp2,cosmos}` | `dp2_dl_order.txt` (from `select_dp2_megacam.py`), `coverage/cosmos_dl_order.txt`, `data/`, `out/` |
| GD-1 (`gd1_common.G1` / `GD1_DIR`, all gd1 scripts) | `$GROUND_WORK_ROOT/cfht_sextractor/gd1` | real dirs `astrom_v4 full joint release calib_sdss calib_ps1* external analysis`; raw inputs `data data_w4 out out_w4 gaia gaia_tiles gaia_tiles_zp external/{ls_dr10,sdss_dr17_astrom,ps1_dr2,sdss_dr17} isochrones dust coverage coverage_wide4` |
| ground_xycal (`gxy.common.ROOT`) | `$GROUND_WORK_ROOT/ground_xycal` | `fields/`, `gaia_big/`, `census/`, `logs/`, `errscale/` |
| legacy UNIONS scripts | `$GROUND_WORK_ROOT/CFHT/UNIONS` | `cfht_unions_detectors.csv`, `Gaia_xmatch/`, `bp3m_results/`, `analysis/` (raw `cat_files/`, `cfis.r.sum` come from `$GROUND_DATA_ROOT/CFHT/UNIONS`) |
| `ground_to_gaia_xmatch` | `--field-root` (CLI, guarded) | see draft A section 8.5 |
| `bp3m_run.py` | `--output_dir` (CLI, guarded) | bp3m field layout |

---------------------------------------------------------------------------------------------------------------------

## 3. Every path change (file:line refers to the copied original / HEAD `c0c1eb7`; before -> after)

### bp3m / ground_to_gaia_xmatch (tracked code)
- `bp3m_run.py:47+`: new `_DEFAULT_GROUND_DATA_ROOT`, `_PROTECTED_*` constants, `_ground_data_root()` and
  `_guard_output_dir(path, user=None)`.
- `bp3m_run.py:110`: `_DEFAULT_DELVE_DIR = '/bootes_raid6/users/kmckinnon/bp3m/DELVE_ProperMotion/PMCatalog'` ->
  `os.path.join(_ground_data_root(), 'DELVE_ProperMotion/PMCatalog')`.
- `bp3m_run.py:419`: `--cfht_dir` default `'/bootes_raid6/users/kmckinnon/bp3m/CFHT/UNIONS'` ->
  `os.path.join(_ground_data_root(), 'CFHT/UNIONS')`.
- `bp3m_run.py:952`: after `output_dir = Path(args.output_dir)`, a new `_guard_output_dir(output_dir)` (a no-op for
  jupyter-kmckinnon; `SystemExit` for others inside kmckinnon's trees). With `GROUND_DATA_ROOT` unset the defaults are
  byte-identical (checked, section 6).
- `ground_to_gaia_xmatch/delve.py:49`: `DEFAULT_DELVE_DIR = '/bootes_raid6/.../PMCatalog'` ->
  `os.path.join($GROUND_DATA_ROOT or '/bootes_raid6/users/kmckinnon/bp3m', 'DELVE_ProperMotion/PMCatalog')`.
- `ground_to_gaia_xmatch/layout.py` (end): new `guard_field_root(field_root)`. It uses `ground_tools.common.paths.guard_output`,
  loaded from this checkout's file if `ground_tools` is not importable.
- `ground_to_gaia_xmatch/scripts/{run_xmatch,run_align,run_bulk,run_validate,backfill_sentinels,diagnose_transforms}.py`:
  `guard_field_root(args.field_root)` right after `parse_args`.
- `ground_to_gaia_xmatch/scripts/new_field.py:31`: `DEFAULT_ROOT = Path('/home/jupyter-kmckinnon/.../Rubin/LSST')` ->
  `$GROUND_WORK_ROOT/Rubin/LSST` if set, else the old path (refused for other users). `:156`: `guard_field_root(field_root)`.
- `ground_to_gaia_xmatch/scripts/launch_bulk_cfht.sh:18-19`: `REPO=/bootes_raid6/users/kmckinnon/claude/bp3m`,
  `FIELD_ROOT=/home/jupyter-kmckinnon/.../CFHT/UNIONS` -> `REPO=${REPO:-<this checkout>}`, `FIELD_ROOT=${FIELD_ROOT:?required}`,
  then `gt_guard_output "$FIELD_ROOT"`. `-n bp3m-test` -> `-n "$BP3M_ENV"`.

### cfht_sextractor
- `scripts/run_batch.sh:4-5`, `scripts/run_samp0_test.sh:3-4`, `scripts/after_batch1.sh:3`:
  `cd "$(dirname "$0")/.."` + `PATH=/home/jupyter-kmckinnon/.conda/envs/sextr_cfht/bin:$PATH` -> `S=<script dir>`, source
  `paths.sh`, `cd $(gt_work_root cfht_sextractor)`, `gt_sextr_path`. `scripts/run_frame.sh` / `scripts/run_batch.sh` ->
  `"$S/run_frame.sh"` / `"$S/run_batch.sh"`.
- `scripts/run_lanes_locked.sh:8-9`: `R=/home/jupyter-kmckinnon/.../cfht_sextractor/scripts`, PATH -> `R=$S` (the script's own
  dir), `gt_guard_output "$D"`, `gt_sextr_path`.
- `scripts/download_test_set.sh:3`: `S=scripts/download_cadc.sh` -> `<script dir>/download_cadc.sh`, plus `gt_guard_output "$PWD"`.
- `scripts/val_common.py:7`: `ROOT = '/home/jupyter-kmckinnon/.../cfht_sextractor'` -> `str(work_root('cfht_sextractor'))`;
  `:90` UNIONS photcal path -> `data_root('CFHT/UNIONS/cat_files')`.
- `scripts/val_depth.py:33`: UNIONS photcal path -> `data_root(...)`.
- `scripts/fetch_gaia.py:6`: `.../cfht_sextractor/validation/gaia/{name}.csv` ->
  `work_root('cfht_sextractor','validation','gaia')/{name}.csv`, with `makedirs`. The script dir is appended to `sys.path`,
  because the script is run with `python -I`.
- `scripts/query_gd1.py:44`, `scripts/query_w3.py:31`: `.../cfht_sextractor/{gd1_megaprime_planes,w3_planes}.csv` ->
  `work_root('cfht_sextractor')/...`.
- `dp2/select_dp2_megacam.py:14-15`: `H = <script dir>` -> `work_root('cfht_sextractor','dp2')` (mkdir), and
  `sys.path.insert(0, '/home/.../ground_xycal')` -> `ground_tools/ground_xycal`. `:22`:
  `.../science_census/oc_megacam_1105/megaprime_planes.parquet` -> `data_root(...)`.
- `dp2/run_lanes_dp2.sh:6-7`, `cosmos/run_lanes_cosmos.sh:5-6`: `cd "$(dirname "$0")"` + PATH -> `cd $(gt_work_root
  cfht_sextractor/{dp2,cosmos})`, `gt_sextr_path`. `../scripts/run_frame.sh` -> `"$S/../scripts/run_frame.sh"`.
- `dp2/download_dp2.sh:5`, `cosmos/scripts/download_cosmos.sh:4`: `cd <script dir>`, `D=../scripts/download_cadc2.sh` -> the
  work dir, and `D=<script dir>/../(../)scripts/download_cadc2.sh`.

### cfht_sextractor/gd1/scripts
- `gd1_common.py:5`: `G1 = '/home/jupyter-kmckinnon/.../gd1'` -> lazy module attributes `G1` (str) / `GD1_DIR` (Path) =
  `work_root('cfht_sextractor','gd1')`. `ebv_sfd` / `load_iso` read `dust/`, `isochrones/` via `_g1()`. Importing the helpers
  alone needs no `GROUND_WORK_ROOT`.
- `build_catalog.py:14`, `calib_frame.py:22`, `validate_pm.py:8`: local `G1 = '...'` -> `from gd1_common import G1`.
- `calib_frame.py:17`, `validate_pm.py:6`, `joint_prep.py:33`: `sys.path.insert(0, '/home/.../cfht_sextractor/scripts')` ->
  `<this file>/../../scripts`. `validate_pm.py:13`: `G1 + '/scripts'` -> `<this file's dir>`.
- `gd1_test.py:15`, `gd1_summary_fig.py:13`, `gd1_talk_figures.py:7`, `gd1_vpd.py:12`: `sys.path.insert(0, '/home/.../gd1/scripts')`
  -> `<this file's dir>`. `gd1_test.py` also imports `G1` explicitly, because a lazy attribute is not in `import *`.
- `gaia_zp_tiles.py:12`: `sys.path.insert(0, '/bootes_raid6/users/kmckinnon/claude/bp3m')` -> this checkout's root.
- `compare_ps1_full_regress.py:5`, `fig_ps1_full_summary.py:11`, `gd1_talk_gaia_vs_new.py:14`, `gd1_talk_input.py:15`,
  `gd1_talk_maps_gaia_vs_new.py:20`: `G = Path('/home/.../gd1')` -> `GD1_DIR`.
- `coverage.py:5`, `select_frames.py:3`: `B = '/home/.../gd1/coverage'` -> `f'{G1}/coverage'`.
- `fetch_gaia.py:7`: `.../gd1/gaia/{name}.csv` -> `f'{G1}/gaia/{name}.csv'` (makedirs; script dir appended for `python -I`).
- `query_gd1_allfilt.py:28,52`, `query_gd1_wide.py:44`: `.../gd1/coverage/...` -> `f'{G1}/coverage/...'`.
- `joint_gaia_r3.py:39`: `LIB = Path('/bootes_raid6/users/kmckinnon/bp3m_lib')` -> `gt_paths.lib_dir()`.
- **Copy-relative work dir, 66 files.** `Path(__file__).resolve().parents[1]` -> `GD1_DIR` (the gd1 *code* dir is no longer the
  data dir). A `from gd1_common import GD1_DIR` line was inserted before the first use. Locations: build_full.py:38,
  build_full_v2.py:61, build_full_v3.py:87, calib_full.py:10, calib_full_v2.py:11, calib_full_v3.py:13, calib_full_v4.py:17,
  calib_ps1.py:37, calib_ps1_full.py:42, calib_sdss.py:37, calib_sdss_v1.py:30, cfht_err_diag.py:23, cfht_err_model.py:36,
  cfht_err_pairs.py:24, compare_builds_v2.py:8, compare_members_v2p.py:7, compare_ps1_pilot.py:7, diag_colour.py:18,
  diag_dcr_models.py:23, diag_dcr_models_v1.py:19, diag_gpr.py:19, diag_turbulence.py:20, diff_v2p.py:6,
  fetch_gaia_photerr.py:13, fetch_gaia_tiles.py:10, fetch_gaia_zpcols.py:14, fetch_ls_dr10.py:10, fetch_ps1_dr2.py:18,
  fetch_sdss_dr17.py:9, fetch_sdss_dr17_astrom.py:12, fig_ps1_calib.py:6, gaia5d.py:42, gaia_zp_tiles.py:14,
  gd1_baseline_features.py:8, gd1_baseline_map.py:9, gd1_baseline_scenarios.py:16, gd1_faint_track_snmap.py:7,
  gd1_faint_track_v4cmp.py:9, gd1_final_maps.py:13, gd1_full_cmd_allbands.py:42, gd1_full_figures.py:12,
  gd1_full_select.py:28, gd1_full_select_pw.py:26, gd1_full_splithalf.py:48, gd1_full_splithalf_joint.py:50,
  gd1_full_splithalf_sigmax.py:50, gd1_full_track.py:17, gd1_pm_depth_map.py:10, gd1_ps1_colour_diag.py:11,
  gd1_ps1_colour_diag_figs.py:9, gd1_v4_compare.py:13, joint_eval.py:10, joint_export.py:21, joint_gaia_r3.py:34,
  joint_prep.py:36, joint_prep_ps1.py:20, joint_prep_sdss.py:16, joint_run.py:44, make_release.py:16, make_release_r2.py:17,
  photcal_frames.py:25, ps1_season_cov.py:13, ps1_season_model.py:8, test_calib_v2.py:12, validate_full.py:14,
  xmatch_external_proto.py:11 (some files have further uses on later lines, all replaced).
  `calib_ps1_full.py:377`, which text-patches the `Q = ... / 'calib_ps1'` line of `ps1_season_*.py`, now matches
  `Q = GD1_DIR / 'calib_ps1'`.
- **Shell, copy-relative** (`calib_all.sh`, `run_lanes.sh`, `run_lanes_w4.sh`, `download_all.sh`, `download_expansion.sh`,
  `download_ext3.sh`, `download_w4.sh`, `fetch_all_gaia.sh`, `finish_chain.sh`, `full_chain_1026.sh`, `lane_reverse_1028.sh`,
  `query_allfilt_when_up.sh`, `run_calib_v3.sh`; line 3-7 `cd "$(dirname "$0")/.."` / `cd /home/.../gd1`):
  - the cd now goes to `cd $(gt_work_root cfht_sextractor/gd1)`, with `SD` = the script dir;
  - `scripts/X` -> `$SD/X`;
  - `../scripts/` -> `$SD/../../scripts/`;
  - kmckinnon's `sextr_cfht/bin` PATH -> `gt_sextr_path`;
  - `.../sextr_cfht/bin/python` -> `${SEXTR_PY:-python}`;
  - `.../bp3m-test/bin/python` -> `${BP3M_PY:-python}`;
  - `download_all.sh:5`: the absolute `coverage/dl_part_` -> relative;
  - `full_chain_1026.sh` heredoc: `sys.path.insert(0, 'scripts')` -> `$SD` passed via env.
- **Shell, job scripts** (`job_release_r2.sh:4`, `run_ps1_full_regress.sh:3`, `run_ps1_full_after_cvagg.sh:5`,
  `joint_job_arms.sh:5,7`, `joint_job_pilot.sh:6,8`, `joint_chain_1105.sh:9-10,15-16,33-34`, `joint_chain_m68_1110.sh:9-10,15-16,29-30`):
  - `G=/home/.../gd1` -> `G=$(gt_work_root cfht_sextractor/gd1)`;
  - `cd $G/scripts` and `$G/scripts/` -> `$SD`;
  - `J=.../ssh_jobs` removed (unused in these scripts);
  - `SL=.../user-22155.slice` -> `user-$(id -u).slice`;
  - `cp /bootes_raid6/users/kmckinnon/claude/bp3m/bp3m/ground/joint.py` and the `git rev-parse` -> `$JOINT_SRC` (default: this
    checkout);
  - `-n bp3m-test` / `-n sextr_cfht` -> `${BP3M_ENV:-bp3m-test}` / `${SEXTR_ENV:-sextr_cfht}`;
  - absolute pythons -> `${BP3M_PY:-python}` / `${SEXTR_PY:-python}`;
  - memory-gate thresholds (45 / 20 / 12 GB) are unchanged.

### ground_xycal/gxy
- `common.py:10`: `ROOT = Path('/home/.../ground_xycal')` -> `work_root('ground_xycal')`.
- `common.py:11`: `RUBIN = Path('/home/.../Rubin/LSST')` -> `data_root('Rubin','LSST')`.
- `common.py:13`: `sys.path` inserts of kmckinnon's `calib_explore/xy` and `calib_explore` -> `ground_tools/rubin_xy`.
- `common.py:128`: `sys.path.insert(0, GS/'scripts')` removed; `make_tiles` now comes from `rubin_xy`.
- `adapt_megacam.py:32`: `sys.path.insert(0, '/home/.../cfht_sextractor/scripts')` -> `ground_tools/cfht_sextractor/scripts`.
  `:38`: `CS = Path('/home/.../cfht_sextractor')` -> `$GXY_MEGACAM_SRC` or `data_root('cfht_sextractor')`.
- `gaia_big.py:20`: `LIB = Path('/bootes_raid6/users/kmckinnon/bp3m_lib')` -> `CM.lib_dir()`.
- `fig_spot_qpost_1107.py:5`: `H = Path('/home/.../ground_xycal')` -> `work_root('ground_xycal')`.
- `fig_errscale_1107.py:7`: `R = <code dir>` -> `work_root('ground_xycal')`.
- `test_regress_rubin.py:10`: `X = Path('/home/.../Rubin/LSST/full_xy')` -> `data_root('Rubin','LSST','full_xy')`.
- `spot.sh:8`: `G=/home/.../ground_xycal`, `PY=.../bp3m-test/bin/python` -> `G=$(gt_work_root ground_xycal)`,
  `PY=${BP3M_PY:-python}`, `gxy/` -> `$GX/gxy/` (code dir), `sys.path.insert(0, '$G')` -> `'$GX'`.

### rubin_xy
- `extract_xy.py:28-30`:
  - `R=/home/.../Rubin/LSST` -> `data_root('Rubin','LSST')` (read only);
  - `LIB` -> `lib_dir()`;
  - `sys.path` inserts of kmckinnon's `calib_explore{,/cal1102}` -> this dir;
  - `:127` the output dir is guarded.
- `rubin_resid.py:23`: `R` -> `data_root('Rubin','LSST')`; `:101` the output dir is guarded.
- `p2a_vd_cv.py:182`: the output dir is guarded.
- `make_tiles.py:10`: `H`, `FD` -> `data_root(...)`; `main()` is guarded.

### unions_legacy
- `cfht_unions_build_catalog.py:30-35`: `BASE=/home/.../CFHT/UNIONS` -> `SRC=data_root('CFHT','UNIONS')`, used for `cat_files` and
  `cfis.r.sum`; `BASE=work_root('CFHT','UNIONS')` for the outputs.
- `cfht_unions_gaia_xmatch.py:49-52`: `CAT_DIR` from `SRC`; `DET_CSV` and `Gaia_xmatch` under `work_root('CFHT','UNIONS')`.
- `cfht_align_detectors.py:77-78`, `cfht_alignment_analysis{,_fast}.py:16-20`, `cfht_create_plots.py:25-27`,
  `run_all_alignment.py:36-38`:
  - `XMATCH_ROOT`, `RESULTS_ROOT`, `ANALYSIS_DIR` -> under `work_root('CFHT','UNIONS')`;
  - `SCRIPT_DIR` -> `Path(__file__).parent` (the cwd of the `cfht_align_detectors.py` subprocesses);
  - `conda run -n bp3m-test` -> `$BP3M_ENV`, default `bp3m-test`;
  - `ANALYSIS_DIR.mkdir` gained `parents=True`.
- `focal_plane_geometry.py:27`, `focal_plane_stability.py:22`: `BASE` -> `work_root('CFHT','UNIONS')`.
- `plate_solution_explore.py:19-20`: `CAT` -> `data_root(...)`, `OUT` -> `work_root('CFHT','UNIONS')`.

---------------------------------------------------------------------------------------------------------------------

## 4. Remaining hard-coded kmckinnon paths

From `grep -rn 'jupyter-kmckinnon\|/bootes_raid6/users/kmckinnon' ground_tools bp3m_run.py ground_to_gaia_xmatch`, 96 hits,
excluding this file:

| category | where |
|---|---|
| **guard constants** | `bp3m_run.py:53-54` (`_PROTECTED_*`); `common/paths.py:21-22`; `common/paths.sh:11-12` |
| **read-only defaults** (= `GROUND_DATA_ROOT` unset) | `bp3m_run.py:52`; `common/paths.py:20` (`DEFAULT_DATA_ROOT`); `common/paths.sh:10`; `ground_to_gaia_xmatch/delve.py:51` |
| **guarded legacy default** | `ground_to_gaia_xmatch/scripts/new_field.py:35` (used only if `GROUND_WORK_ROOT` is unset; refused for other users) |
| **comments / docs** | `bp3m_run.py:62,208,987`; `common/paths.py:6,14,40,60,98`; `common/paths.sh:2,8`; `ground_to_gaia_xmatch/layout.py:180`; `cfht_sextractor/README.md:15` ("Everything lives in /home/jupyter-kmckinnon/..."; read it as `$GROUND_DATA_ROOT/cfht_sextractor`) |
| **reference-only scripts** (header says "kmckinnon-specific, reference only"; line 2 refuses any user but jupyter-kmckinnon) | `ground_xycal/run_*.sh` (19 files) and `ground_xycal/resume_after_restart_1110.sh`; `cfht_sextractor/gd1/scripts/joint_chain_r3_pilot_1102.sh`, `joint_chain_r3_next_1102.sh` |

Other read-only inputs that live in kmckinnon's tree but are reached through `GROUND_DATA_ROOT` (no literal path):
- the UNIONS store (`CFHT/UNIONS`: `cat_files`, `cfis.r.sum`, the detector table);
- DELVE (`DELVE_ProperMotion/PMCatalog`);
- Rubin (`Rubin/LSST/{full_det,full_xy,dp2_targets}`);
- `science_census/oc_megacam_1105/megaprime_planes.parquet`;
- the MegaCam LDAC tree (`cfht_sextractor/{dp2,cosmos,gd1}/out*`, `dp2/dp2_megacam_frames.csv`);
- `bp3m_lib` (through `$BP3M_HOME/config.toml`).

---------------------------------------------------------------------------------------------------------------------

## 5. What was NOT made configurable, and why

- **ground_xycal `run_*.sh` (19) and `resume_after_restart_1110.sh`.** These are dated orchestration of kmckinnon's runs. They:
  - gate memory on his `jupyter-kmckinnon.service` / `user-22155` cgroups;
  - export his `BP3M_HOME`;
  - run the frozen `src_c0c1eb7` snapshot or his live checkout;
  - wait on ssh_jobs ids, and restart his live MegaCam lanes.

  They were too entangled to fix without changing behaviour. They are marked reference only and refuse to run for other users.
  Run the gxy steps directly instead:

  ```
  PYTHONPATH=<clone> python ground_tools/ground_xycal/gxy/adapt_megacam.py <F>
  -> gaia_big.py [--model v3real4c] <F>
  -> stage_a.py megacam <F>
  -> census.py ...
  ```

  `GROUND_WORK_ROOT`, `BP3M_HOME` and `BP3M_GAIA_SYNC=1` must be set; `GXY_GAIA_MODEL` / `GXY_GAIA_MODES` as in
  `run_full_1110.sh`. Note: kmckinnon's production gxy runs keep the `hst_1109_real4c_geom` k_pos table (`KPOS_FROZEN`),
  while this branch's bp3m has `hst_1111_real4c_kpm` (commit 1).
- **`gd1/scripts/joint_chain_r3_pilot_1102.sh`, `joint_chain_r3_next_1102.sh`.** They gate on kmckinnon's ssh_jobs GDC
  training job `186_v7dR_train_retry2`. Marked reference only; use `joint_chain_1105.sh` as the template.
- **gxy survey `rubin` (`specs.py`, root = `FULL_XY` = `$GROUND_DATA_ROOT/Rubin/LSST/full_xy`).** Stage A/B for the Rubin arm
  write into the Rubin extraction tree (kmckinnon's): Unix permissions block it, and it is not part of the MegaCam handoff. The
  `megacam`, `ps1`, `sdss_k*` and `rubin_g` arms write under `$GROUND_WORK_ROOT/ground_xycal/fields`.
- **rubin_xy `main()`s** (`extract_xy`, `rubin_resid`, `p2a_vd_cv.run`, `make_tiles.main`): only the pure helpers are needed by
  gxy. Their output dirs stay in the read-only Rubin tree and are guarded, so for anyone but kmckinnon they refuse to run.
- **Relative-to-cwd scripts** (`cosmos/coverage/select_cosmos.py`, `scripts/download_cadc*.sh`, `scripts/run_frame.sh`,
  `run_ccd*.sh`, most `scripts/*.py`): they take CLI paths or write to the cwd, so they are safe by construction. Run them from
  your own work dir.
- **Docs** (`README.md`, `RESULTS.md`, gd1 READMEs, `JOINT_R3_STATUS.md`, `DESIGN.md`) are verbatim. Their paths describe
  kmckinnon's tree.
- **Python versions.** `build_full_v2.py` / `build_full_v3.py` use Python >= 3.12 f-string syntax: they compile under
  `sextr_cfht` (3.14) but not under `bp3m-test` (3.11), exactly like the originals. Run them in the SExtractor env.
- **Output layout.** `JOINT_CODE` snapshots, numba caches (`NUMBA_CACHE_DIR`) and the internal output layout of each tool are
  unchanged. Set `NUMBA_CACHE_DIR` under your own data dir.

---------------------------------------------------------------------------------------------------------------------

## 6. Verification (2026-11-19, kmckinnon's `bp3m-test` / `sextr_cfht` envs, `PYTHONPATH=<worktree>`)

- **Syntax (Python).** In-memory `compile()` of every `.py` in `ground_tools` plus the changed bp3m files: 192 files. In
  `bp3m-test` (3.11) the only 2 failures are `build_full_v2.py` / `build_full_v3.py`, which are pre-existing (the originals fail
  identically on 3.11). Under `sextr_cfht` (3.14), the 181 `ground_tools` files have 0 errors.
- **Syntax (shell).** `bash -n` on all 60 `.sh` in `ground_tools` and `ground_to_gaia_xmatch`: 0 errors.
- **Imports.** All resolve inside the worktree: `bp3m`, `gaia_cross_match`, `ground_to_gaia_xmatch`,
  `ground_tools.common.paths`, `bp3m_run`, and from `gxy.common` the `extract_xy`, `p2a_vd_cv`, `rubin_resid` and `make_tiles`
  modules (`ground_tools/rubin_xy`).
- **Python guard** (`guard_output`, simulated users):
  - as `jupyter-kmckinnon`, kmckinnon paths pass;
  - as `jupyter-pedrowcdias`, `/bootes_raid6/users/kmckinnon/bp3m/CFHT/UNIONS`,
    `/home/jupyter-kmckinnon/data_bootes/bp3m/GaiaHub_results/x` and `/home/jupyter-kmckinnon/x/../y` are refused;
  - `/bootes_raid6/users/pedrowcdias/cfht_work/x` passes, and so does `/bootes_raid6/users/kmckinnonX/foo` (no prefix bug);
  - `work_root()` with `GROUND_WORK_ROOT` unset gives `SystemExit` with the help text; with `GROUND_WORK_ROOT` in kmckinnon's
    tree it gives `PermissionError` for pedro.
- **Other guards.**
  - `layout.guard_field_root` refuses the UNIONS store for pedro and passes his own field root.
  - `bp3m_run._guard_output_dir`: kmckinnon passes; pedro is refused under `GaiaHub_results`; pedro's own path passes.
  - `paths.sh` (`GT_USER_OVERRIDE`): kmckinnon path as pedro gives rc 3; pedro path gives rc 0; as kmckinnon gives rc 0;
    `gt_work_root` with the variable unset gives rc 2.
- **Defaults.** `bp3m_run._parse_args()`:
  - with `GROUND_DATA_ROOT` unset, `--cfht_dir /bootes_raid6/users/kmckinnon/bp3m/CFHT/UNIONS`,
    `--delve_dir /bootes_raid6/users/kmckinnon/bp3m/DELVE_ProperMotion/PMCatalog`, `--output_dir .`, identical to HEAD;
  - with `GROUND_DATA_ROOT=/x`, they become `/x/CFHT/UNIONS` and `/x/DELVE_ProperMotion/PMCatalog`.
- **gd1_common.** It imports without `GROUND_WORK_ROOT`. `G1` / `GD1_DIR` resolve to
  `$GROUND_WORK_ROOT/cfht_sextractor/gd1`, and `val_common.ROOT` to `$GROUND_WORK_ROOT/cfht_sextractor`.
- **Tests.** `tests/test_ground_joint.py`: 6/6 PASS, with `bp3m.ground.joint` from the worktree. pytest is not installed in
  `bp3m-test`, so the test functions were called directly, in batches under a 110 s cap, on a server at load ~148:
  - `test_joint_matches_dense`: 77 s;
  - `test_random_effects_and_coupling_match_dense`: 46 s;
  - the other four: < 2 s each.

  The first try at the whole file hit a 170 s cap while numba compiled.
