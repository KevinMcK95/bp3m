#!/bin/bash
# kmckinnon-specific, reference only: dated orchestration of kmckinnon's runs (his cgroup memory gates, BP3M_HOME, frozen
# src_c0c1eb7 snapshot / live checkout, ssh_jobs runner, live MegaCam lanes); paths are NOT made configurable.  Run the gxy
# steps directly instead (see ground_tools/HANDOFF_CODE_NOTES.md).
[ "$(id -un)" = jupyter-kmckinnon ] || { echo "$0: kmckinnon-specific, reference only (see header)" >&2; exit 1; }
# 11-07 08:55: ground side of the RUWE-node position table (bp3m/data/gaia_sys/kpos_hst_real4c.json, Leo I validated 08:47).
# Waits for the qpost chain (SPOT FIXPOST DONE) and the PS1 qes1_g4cfm validate re-run (pid 646332) -- they read the current g4c
# tables -- then rebuilds every gaia_big v3real4c variant (gaia_big.variant: bp3m's cache key forces the corrected table rebuild; the
# field modes are reused) and re-spots each survey under the arm tag 'R' (GXY_GAIA_TAG=R -> _g4cR / _g4cRfm; the qg4c / qg4cfm arms stay).
G=/home/jupyter-kmckinnon/data_bootes/bp3m/ground_xycal; cd $G; ts() { date '+%m-%d %H:%M:%S'; }
export BP3M_HOME=/bootes_raid6/users/kmckinnon/.bp3m PYTHONPATH=/bootes_raid6/users/kmckinnon/claude/bp3m BP3M_GAIA_SYNC=1
until grep -q "SPOT FIXPOST DONE" logs/spot_qpost_1107.log && ! kill -0 646332 2>/dev/null; do sleep 120; done
echo "$(ts) chain + validate re-run finished; rebuilding v3real4c variants"
for f in Aquarius_II Aquarius_IV COSMOS_field NGC_6981 NGC_7099 NGC_6121 Rubin_GC1 Virgo_III; do
  for x in gaia_v3real4c.parquet meta_v3real4c.json; do [ -e gaia_big/$f/$x ] && mv gaia_big/$f/$x gaia_big/$f/${x%.*}_pre_ruwe_1107.${x##*.}; done
done
/home/jupyter-kmckinnon/.conda/envs/bp3m-test/bin/python -u gxy/gaia_big.py --model v3real4c Aquarius_II Aquarius_IV COSMOS_field NGC_6981 NGC_7099 NGC_6121 Rubin_GC1 Virgo_III > logs/gaia_real4c_ruwe_1107.log 2>&1; echo "$(ts) GAIA REAL4C RUWE rebuild rc=$?"
for f in Aquarius_II Aquarius_IV COSMOS_field NGC_6981 NGC_7099 NGC_6121 Rubin_GC1 Virgo_III; do [ -e gaia_big/$f/gaia_v3real4c.parquet ] || { echo "$(ts) ABORT: $f variant missing"; exit 1; }; done
export GXY_GAIA_MODEL=v3real4c GXY_GAIA_TAG=R
(
  for s in rubin_g sdss_k1; do
    bash gxy/spot.sh $s rg4c > logs/spot_${s}_rg4c.log 2>&1; echo "$(ts) $s rg4c done"
    GXY_GAIA_MODES=1 bash gxy/spot.sh $s rg4cfm > logs/spot_${s}_rg4cfm.log 2>&1; echo "$(ts) $s rg4cfm done"
  done
) &
(
  export GXY_ERRSCALE=$G/errscale/ps1_es1.json GXY_GAIA_MODES=1
  bash gxy/spot.sh ps1 res1_g4cfm > logs/spot_ps1_res1_g4cfm.log 2>&1; echo "$(ts) ps1 res1_g4cfm done"
) &
wait; echo "$(ts) SPOT RUWE DONE"
