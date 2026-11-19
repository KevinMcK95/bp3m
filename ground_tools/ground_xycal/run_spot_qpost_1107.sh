#!/bin/bash
# kmckinnon-specific, reference only: dated orchestration of kmckinnon's runs (his cgroup memory gates, BP3M_HOME, frozen
# src_c0c1eb7 snapshot / live checkout, ssh_jobs runner, live MegaCam lanes); paths are NOT made configurable.  Run the gxy
# steps directly instead (see ground_tools/HANDOFF_CODE_NOTES.md).
[ "$(id -un)" = jupyter-kmckinnon ] || { echo "$0: kmckinnon-specific, reference only (see header)" >&2; exit 1; }
# 11-07 05:40: full cross-telescope spot set on the FINAL posterior code (QR elimination per visit, exact Ni, gap-checked gauge cut).
# param_var now = the dense J H+ J^T, SDSS COSMOS median 1.0001).  Supersedes the base (02:20) and the stopped g4c chain.
G=/home/jupyter-kmckinnon/data_bootes/bp3m/ground_xycal; cd $G; ts() { date '+%m-%d %H:%M:%S'; }
export BP3M_HOME=/bootes_raid6/users/kmckinnon/.bp3m PYTHONPATH=/bootes_raid6/users/kmckinnon/claude/bp3m
(
  for s in rubin_g sdss_k1; do
    bash gxy/spot.sh $s qbase > logs/spot_${s}_qbase.log 2>&1; echo "$(ts) $s qbase done"
    GXY_GAIA_MODEL=v3real4c bash gxy/spot.sh $s qg4c > logs/spot_${s}_qg4c.log 2>&1; echo "$(ts) $s qg4c done"
    GXY_GAIA_MODEL=v3real4c GXY_GAIA_MODES=1 bash gxy/spot.sh $s qg4cfm > logs/spot_${s}_qg4cfm.log 2>&1; echo "$(ts) $s qg4cfm done"
  done
) &
(
  export GXY_ERRSCALE=$G/errscale/ps1_es1.json
  bash gxy/spot.sh ps1 qes1 > logs/spot_ps1_qes1.log 2>&1; echo "$(ts) ps1 qes1 done"
  GXY_GAIA_MODEL=v3real4c GXY_GAIA_MODES=1 bash gxy/spot.sh ps1 qes1_g4cfm > logs/spot_ps1_qes1_g4cfm.log 2>&1; echo "$(ts) ps1 qes1_g4cfm done"
) &
wait; echo "$(ts) SPOT FIXPOST DONE"
