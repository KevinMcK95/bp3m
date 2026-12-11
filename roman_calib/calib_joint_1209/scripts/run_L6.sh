#!/bin/bash
# M13 test of the approved per-SCA x filter bright-end magnitude shift (magb, hinges at 20 and 18; pivot 20): CAL fit, TEST gates vs test5_L and v0_1208g_cap
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh; source scripts/gate_cg_roman.sh
until grep -q "rc=" logs/run_full_dry_b.log; do sleep 30; done
gate 10
( ulimit -v 24000000; OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 nice $PY -u scripts/j08b_build.py test6b_L --sets L --terms aff,cam,fdel,ph,mag,magb,e1 --cam_nint 3 --iters 4 --e1_sigma 0.1 --magb_knots 20,18 > logs/j08_test6b_L.log 2>&1 ); rc=$?
echo "$(date '+%F %T') test6b_L rc=$rc"; [ $rc -ne 0 ] && exit $rc
gate 10
( ulimit -v 24000000; OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 nice $PY -u scripts/j09b_gates.py gtest6b_L test6b_L --test_sets L --ladder "aff;aff,scaoff;aff,scaoff,scalin" --compare_cam test5_L --compare_old v0_1208g_cap > logs/j09_gtest6b_L.log 2>&1 ); rc=$?
echo "$(date '+%F %T') gtest6b_L rc=$rc"; exit $rc
