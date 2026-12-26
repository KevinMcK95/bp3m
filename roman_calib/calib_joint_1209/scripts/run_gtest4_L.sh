#!/bin/bash
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh; source scripts/gate_cg_roman.sh
gate 10
( ulimit -v 24000000; OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 nice $PY -u scripts/j09_gates.py gtest4_L test4_L --test_sets L --ladder "aff;aff,scaoff" --compare_old v0_1208g_cap > logs/j09_gtest4_L.log 2>&1 ); rc=$?
echo "$(date '+%F %T') gtest4_L rc=$rc"; exit $rc
