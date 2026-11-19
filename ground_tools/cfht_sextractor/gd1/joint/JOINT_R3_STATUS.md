# GD-1 joint solve: real3 Gaia prior, PS1 stage C, spur tiles. Status 11-02 (written before the Jupyter restart)

LAB draft: `science_census/cte_dither/LAB_drafts/gd1_joint_r3_1102.md`, §6cj. Design: `gd1/JOINT_SOLVE_DESIGN.md`.

## Code (all tested)
- **bp3m 1fdb3b6** (branch gaia-model), `bp3m/ground/joint.py`:
  - coupled measurements with a shared global block (Gaia real3 + field modes z, entering once);
  - exact nested per-star random effects (PS1 night ⊂ season ⊂ object).
  - With both features off, the results are identical to the previous code.
  - `tests/test_ground_joint.py`: 5/5 pass against a dense direct solve.
- **gd1/scripts:**
  - `joint_gaia_r3.py <TAG> [sample field qso n10 build modes]`: real3 inputs per domain, all bp3m code.
  - `joint_prep_ps1.py <TAG>`: PS1 stage-C detections plus random-effect groups and loadings.
  - `joint_run.py`, new arms:
    - B1r3: real3 + modes.
    - B1r3s: real3 per-star part only.
    - C1 = B1r3 + PS1; C1s = B1r3s + PS1.
    - All of them: QSO-anchor physical prior on vetted QSO calibrators.
    - `JOINT_BATCH` sets the sample batch. Detection arrays not needed after build are freed.
    - Pre-change backup: `joint_run.py.bak_1102_pre_r3`.
  - `joint_export.py <TAG> <ARM> [strips_joint_r3]`: core-strip catalogues in the strips_v3ps1 convention.
  - `joint_eval.py`: `JOINT_EVAL_SUFFIX` sets the output suffix; the new arms are plotted.
  - Chains: `joint_chain_r3_pilot_1102.sh`, then `joint_chain_r3_next_1102.sh` (exec'd at the end of the pilot chain).
- **Smoke** (`joint/smoke`, φ2 slice), plumbing only:
  - B1r3s, B1r3 and C1 all run.
  - The `load()` refactor reproduces B1r3 exactly.
  - The export matches v3ps1 PMs (median |Δμ| / σ = 0.13).

## Data built
- `joint/pilot_m18/gaia_r3/`: conditioning sample, field table, QSO candidates / anchors, n10 counts, v3real3 table and anchors.
- The field modes are being built on ssh (job 188).
- `joint/pilot_m18/dets_ps1.npz`: built on Jupyter at 22:30 (see `pilot_m18/prep_ps1.log`). If it is missing or incomplete, the next chain builds it.

## Running / queued: ssh job 188 (`ssh_jobs/running/188_gd1_joint_r3_pilot.sh`), ONE sequential chain
1. Pilot modes, then B1r3s and B1r3 (K = 64, batch 8). They wait for 186_v7dR_train_retry2 to end and slice anon < 20 GB.
2. Then `JOINT_EVAL_SUFFIX=_r3 joint_eval.py` writes `pilot_m18/eval_r3.csv` and `fig_joint_eval_r3.png`, and creates `.r3_pilot_done`.
3. Then `exec joint_chain_r3_next_1102.sh`:
   - first the spur tiles `tile_m40` … `tile_m25` (cores φ1 [−40, −37) … [−25, −22)). Per tile: prep → prep_sdss → gaia_r3 → modes → run → export to `full/strips_joint_r3/` → eval.
   - LAST: pilot `prep_ps1` (if needed), then C1 (batch 4), then eval of all pilot arms, then `.c1_pilot_done`. The pilot has 7.0 M matched PS1 point-source detections on top of 10.5 M MegaCam, an estimated ~43 GB, so C1 waits for anon < 12 GB.
- **Controls:**
  - `gd1/joint/TILE_ARM` holds the tile arm (default B1r3; write `C1` to use PS1 if the pilot C1 wins).
  - `touch gd1/joint/STOP_TILES` stops the chain between tiles.
  - `gd1/joint/TILES_STREAM` takes extra tiles, as space-separated `tag:p1c:lo:hi`.
- Provenance note: from B1r3s onwards the pilot chain runs the live `scripts/joint_run.py`, which the C1 refactor has changed since the chain started. B1r3 is identical on smoke. The SNAP copy in `pilot_m18/code_*_r3` is the earlier version. Per-tile and C1 snapshots are taken at their own start.

## How to resume after an interruption
- Find where it stopped: `tail ssh_jobs/logs/188_gd1_joint_r3_pilot.log`.
- Remove an incomplete arm directory (one without `run.json`).
- Re-queue the same chain as one new job, e.g. `ssh_jobs/queue/188b_gd1_joint_r3_resume.sh` with `exec .../joint_chain_r3_pilot_1102.sh` and `# MEM_GB=38`. Every finished step is skipped, and the end of the chain continues into the next stage.

## Open items
- The selection needs a `'joint_r3': ('strips_joint_r3', '_joint_r3')` entry in the SDIR map of `gd1_full_splithalf.py`. Not made: another agent owns that script.
- CFHT shared night / season terms and the faint a(SNR) scale (v3 error model) are not yet in the joint arms; the random-effect machinery is ready for them.
- Stream tiles beyond the spur: add them to `TILES_STREAM`, about 1-1.5 h each.
