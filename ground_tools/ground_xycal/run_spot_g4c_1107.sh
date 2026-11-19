#!/bin/bash
# kmckinnon-specific, reference only: dated orchestration of kmckinnon's runs (his cgroup memory gates, BP3M_HOME, frozen
# src_c0c1eb7 snapshot / live checkout, ssh_jobs runner, live MegaCam lanes); paths are NOT made configurable.  Run the gxy
# steps directly instead (see ground_tools/HANDOFF_CODE_NOTES.md).
[ "$(id -un)" = jupyter-kmckinnon ] || { echo "$0: kmckinnon-specific, reference only (see header)" >&2; exit 1; }
# 11-07: cross-telescope spot tests of the Gaia-model change (v3real4c) and the stage B field modes (GXY_GAIA_MODES=1).
# Rubin (rubin_g) / SDSS (sdss_k1): arms g4c (real4c) and g4cfm (+ field modes) vs the real3 'base' spot runs of 02:20.
# PS1: es1 (seeing scale) in both arms: es1 (real3, no modes) and es1_g4cfm, sequential (memory).
G=/home/jupyter-kmckinnon/data_bootes/bp3m/ground_xycal; cd $G; ts() { date '+%m-%d %H:%M:%S'; }
export BP3M_HOME=/bootes_raid6/users/kmckinnon/.bp3m PYTHONPATH=/bootes_raid6/users/kmckinnon/claude/bp3m
(
  for s in rubin_g sdss_k1; do
    GXY_GAIA_MODEL=v3real4c bash gxy/spot.sh $s g4c > logs/spot_${s}_g4c.log 2>&1; echo "$(ts) $s g4c done"
    GXY_GAIA_MODEL=v3real4c GXY_GAIA_MODES=1 bash gxy/spot.sh $s g4cfm > logs/spot_${s}_g4cfm.log 2>&1; echo "$(ts) $s g4cfm done"
  done
) &
(
  export GXY_ERRSCALE=$G/errscale/ps1_es1.json
  bash gxy/spot.sh ps1 es1 > logs/spot_ps1_es1.log 2>&1; echo "$(ts) ps1 es1 done"
  GXY_GAIA_MODEL=v3real4c GXY_GAIA_MODES=1 bash gxy/spot.sh ps1 es1_g4cfm > logs/spot_ps1_es1_g4cfm.log 2>&1; echo "$(ts) ps1 es1_g4cfm done"
) &
wait; echo "$(ts) SPOT G4C DONE"
