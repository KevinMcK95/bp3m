#!/bin/bash
# 12-10 user rule: FIXED floor 0.01 px (HST way). M13 CAL fits test7_L (no magb) and test7b_L (+magb), gated on M13 TEST with the same
# fixed-floor ladder weights for every model; error model for pulls only. RAM-gated; sequential.
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh; source scripts/gate_cg_roman.sh
B="--sets L --cam_nint 3 --iters 4 --e1_sigma 0.1 --floor_px 0.01"
gate 10
( ulimit -v 24000000; OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 nice $PY -u scripts/j08c_build.py test7_L $B --terms aff,cam,fdel,ph,mag,e1 > logs/j08_test7_L.log 2>&1 ); rc=$?
echo "$(date '+%F %T') test7_L rc=$rc"; [ $rc -ne 0 ] && exit $rc
gate 10
( ulimit -v 24000000; OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 nice $PY -u scripts/j08c_build.py test7b_L $B --terms aff,cam,fdel,ph,mag,magb,e1 --magb_knots 20,18 > logs/j08_test7b_L.log 2>&1 ); rc=$?
echo "$(date '+%F %T') test7b_L rc=$rc"; [ $rc -ne 0 ] && exit $rc
G="--test_sets L --ladder aff;aff,scaoff;aff,scaoff,scalin --compare_old v0_1208g_cap --floor_px 0.01"
gate 10
( ulimit -v 24000000; OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 nice $PY -u scripts/j09c_gates.py gtest7_L test7_L $G --compare_cam test5_L > logs/j09_gtest7_L.log 2>&1 ); rc=$?
echo "$(date '+%F %T') gtest7_L rc=$rc"; [ $rc -ne 0 ] && exit $rc
gate 10
( ulimit -v 24000000; OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 nice $PY -u scripts/j09c_gates.py gtest7b_L test7b_L $G --compare_cam test7_L > logs/j09_gtest7b_L.log 2>&1 ); rc=$?
echo "$(date '+%F %T') gtest7b_L rc=$rc"; exit $rc
