# Running a synthetic field folder (audit YS-02, 2026-12-23)

A synthetic field is an ordinary field folder whose inputs were generated. It runs through the production path:
nothing in the solver, the loader's cuts or the priors knows that it is synthetic.

## The marker and the flag

- Put `SYNTHETIC_FIELD.json` in the top level of the field folder: a JSON object with `"synthetic": true` and
  whatever the generator wants to record (generator, seed, truth file, date).
- Run with `bp3m ... --synthetic_field` (it sets `BP3M_SYNTHETIC_OK=1` for the run, its workers and later stages).
  For `bp3m-pop-fit`, `bp3m-v2` and the CTE stage, set `BP3M_SYNTHETIC_OK=1` in the environment.
- Refused (`bp3m/synthetic_field.py`):
  - the flag on a folder without the marker;
  - a marked folder without the flag;
  - a marked folder that holds a result folder whose `run_config.json` is not marked synthetic;
  - a marked folder under a root listed in `BP3M_PRODUCTION_ROOTS` (separated by `:`).
- Every `run_config.json` of the run carries `"synthetic": true` and `"synthetic_marker"` (the marker's content).
  A later stage reads that record through `run_provenance.check_upstream` and stops on a mismatch.
- Not yet stamped: `mu_pop.json` and other outputs of later stages.

## Files one individual image fit touches

Measured, not read from the code: a Python audit hook logged every `open`, `listdir`, `scandir` and `glob` of one
production individual fit (Leo I `ibgr01syq`, DR4 d4k, field modes on, offline, one worker; job 1374 of 12-23).
`os.path.exists` and `stat` calls are not logged, so files that are only tested for existence are missing here.
`<F>` is the field folder, `<img>` the image, `<key>` a 16-character match-file key, `<cone>` the Gaia cone name.

**Per image, `<F>/HST/mastDownload/HST/<img>/`**
- `<img>_flc.fits` (header and WCS), `<img>_flc_catalog.fits` (the detections)
- `matched_gaia_<key>.csv`, `transformation_<key>.csv`, `xmatch_status_<key>.json`
- `psf_params.json`, `jitter_summary.json`
- The jitter lookup also globs `<visit>*/*_jit.fits` and `<visit>*/*_flc.fits` in sibling folders and opened one
  sibling FLC and two `_jit.fits` files. In a scratch tree with linked inputs it does so in the folder the links
  point to.

**Field level, `<F>/HST/`**
- `<F>_obs.csv`, `<F>_data_products.csv`, `<F>_obs_params.json`, `<F>_selected_obsids.json`,
  `<F>_failed_obsids.json`, `.verify_cache.json`, `visit_groups_cache.json`
- `<F>/cross_match_catalog_<key>.csv` (trust flags)

**Gaia, `<F>/Gaia_dr4/`**
- `<cone>_gaia.csv`, `<cone>_gaia.query.json`, and the DR4 supplements `<cone>_gaia_d4kin_v2.{json,parquet}`,
  `_d4kin_v2.unavailable.csv`, `_dr4extra.{json,parquet}`, `_dr4nbr.parquet`, `_q02pf.parquet`
  (Leo I has two cones, G0.0 and G16.0; both sets were read)
- `<F>_qso_candidates.csv` (read even with `--no_qso_anchors`)
- `corrected/<cone>_gaiacorr_d4k_<version>_exclude.csv` and its `.json`
- `corrected/d4k_image_footprints.json`, `corrected/d4kmodes_<version>_fp<..>_<..>.npz` and its `.json`
- `xmcache/<cone>_xmcache_d4k_<version>_exclude_<..>.pkl`
- Written here by the run: `<F>_gaia_files.json`, the mode file's `.extlock`, the xmcache files.

**Outside the field folder**
- the d4k package folder (`--gaia_d4k_package`): 14 files including `d4k.py`, `manifest.json`, `SHA256SUMS`
- the GDC model folder of `--pos_corr_model` (two files per camera and filter, plus `normalization.json`), the gauge
  prior JSON, and the prior's base model `hst_dist_corr/ml/v4/gdc_basis_v2` (same layout)
- the library folders `bp3m_lib/STDGDCs/<camera>` and `bp3m_lib/STDPSFs/<camera>` (listed)
- `gaia_dr4/*/_MD5SUM.txt` of five DR4 tables (release check), `~/.bp3m/config.toml`

**Written:** the image's result folder (`image_transformations.csv`, `stellar_astrometry.csv`, `star_influence.csv`,
`detections.npz`, `run_config.json`, covariance files, `gdc_*.gz`, plots) and the field-level `gdc_*_field` files.

The full list is `bp3m_audit_response/ys02/files_one_image.txt` on the server (not in the repository).

## Not provided yet

- **Which columns and keys of each file are read.** The list above is files only.
- A writer for these files. The existing generator (`bp3m/pipeline/synthetic.py`, `--test_synthetic`) writes an
  unkeyed tree that DR4 refuses, and its geometry is the solver's own (audit YS-01).
- A small DR4 case in the test suite.
