#!/bin/bash
# M13 on the e1ref-corrected matching: test5_L (e1 prior 0.1 px), test5w_L (0.3 px), then gates on TEST with the full ladder; RAM-gated
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh; source scripts/gate_cg_roman.sh
for t in "test5_L 0.1" "test5w_L 0.3"; do set -- $t
  gate 10
  ( ulimit -v 24000000; OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 nice $PY -u scripts/j08_build.py $1 --sets L --terms aff,cam,fdel,ph,mag,e1 --cam_nint 3 --iters 4 --e1_sigma $2 > logs/j08_$1.log 2>&1 ); rc=$?
  echo "$(date '+%F %T') $1 rc=$rc"; [ $rc -ne 0 ] && exit $rc
done
gate 10
( ulimit -v 24000000; OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 nice $PY -u scripts/j09_gates.py gtest5_L test5_L --test_sets L --ladder "aff;aff,scaoff;aff,scaoff,scalin" --compare_old v0_1208g_cap > logs/j09_gtest5_L.log 2>&1 ); rc=$?
echo "$(date '+%F %T') gtest5_L rc=$rc"; exit $rc
