#!/bin/bash
# 12-10: BEFORE/MODEL/AFTER with the per-(exposure, SCA) 6p also removed in every panel (ladder aff,scaoff,scalin), LMC Q (all images
# held out from test7_L) and M13 L TEST (4x4); then basis-capacity (j18) on the Q rows of both ladders.  RAM-gated, sequential.
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh; source scripts/gate_cg_roman.sh
run(){ local lab=$1; shift; gate 14
  ( ulimit -v 26000000; OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 nice $PY -u "$@" > logs/$lab.log 2>&1 ); local rc=$?
  echo "$(date '+%F %T') $lab rc=$rc"; return $rc; }
run j17b_Q scripts/j17b_bma.py test7_L --set Q --roles CAL --cell_target 1000 --ladder aff,scaoff,scalin || exit $?
run j17b_L scripts/j17b_bma.py test7_L --set L --roles TEST --nb 4 --ladder aff,scaoff,scalin || exit $?
run j18_Q_aff scripts/j18_basis_capacity.py gates/bma_test7_L_Q_rows.parquet || exit $?
run j18_Q_sca6p scripts/j18_basis_capacity.py gates/bma_test7_L_Q_lad-aff-scaoff-scalin_rows.parquet; exit $?
