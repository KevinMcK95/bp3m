#!/bin/bash
# detector-frame model + held-out residual maps for the fixed-floor builds (after run_L7); read-only; RAM-gated
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh; source scripts/gate_cg_roman.sh
until grep -q "gtest7b_L rc=\|test7b\?_L rc=[1-9]" logs/run_L7.log; do sleep 60; done
grep -q "gtest7b_L rc=0" logs/run_L7.log || { echo "run_L7 did not finish cleanly"; exit 2; }
for t in test7_L test7b_L; do
  gate 4
  ( ulimit -v 8000000; OMP_NUM_THREADS=2 nice $PY -u scripts/j15_detframe.py models $t --filters F146,F087 > logs/j15_models_$t.log 2>&1 ); rc=$?
  echo "$(date '+%F %T') j15 models $t rc=$rc"; [ $rc -ne 0 ] && exit $rc
  gate 10
  ( ulimit -v 24000000; OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 nice $PY -u scripts/j15_detframe.py resid $t --filters F146,F087 --test_sets L --floor_px 0.01 > logs/j15_resid_$t.log 2>&1 ); rc=$?
  echo "$(date '+%F %T') j15 resid $t rc=$rc"; [ $rc -ne 0 ] && exit $rc
done
