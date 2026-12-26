#!/bin/bash
# 12-10 request A: BEFORE / MODEL / AFTER vs Gaia, detector frame; camera test7_L (M13 L CAL only). M13 L TEST (4x4) then LMC Q (all CAL
# images; none trained test7_L) then M TEST (F146 only).  RAM-gated, sequential.
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh; source scripts/gate_cg_roman.sh
run(){ local lab=$1; shift; gate 14
  ( ulimit -v 26000000; OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 nice $PY -u scripts/j17_bma.py "$@" > logs/j17_$lab.log 2>&1 ); local rc=$?
  echo "$(date '+%F %T') $lab rc=$rc"; return $rc; }
run L test7_L --set L --roles TEST --nb 4 || exit $?
run Q test7_L --set Q --roles CAL --cell_target 1000 || exit $?
run M test7_L --set M --roles TEST --filters F146 --cell_target 1000; exit $?
