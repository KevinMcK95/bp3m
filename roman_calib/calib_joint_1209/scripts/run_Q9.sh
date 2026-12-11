#!/bin/bash
# 12-10: LMC-trained cameras (coordinator step 3: colour vs magnitude separation on LMC; Figure A showed the M13-only camera does not
# transfer to LMC).  test9_Q = test7 form on Q CAL (all 201 Q images; stratified Roman-only sampling, Gaia kept); test9c_Q = + coll/colg.
# Scored on M TEST (held out from test9*, test7_L and the OLD camera) and on M13 L TEST (held out; has colour).  Waits for run_L8.sh.
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh; source scripts/gate_cg_roman.sh
until grep -q "j09_gtest8_L rc=\|rc=[1-9]" logs/run_L8.log; do sleep 60; done
step(){ local lab=$1; shift; gate 18
  ( ulimit -v 30000000; OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 nice $PY -u "$@" > logs/$lab.log 2>&1 ); local rc=$?
  echo "$(date '+%F %T') $lab rc=$rc"; return $rc; }
B="--sets Q --cam_nint 3 --iters 4 --floor_px 0.01 --cell_target 1000"
step j08_test9_Q scripts/j08d_build.py test9_Q $B --terms aff,cam,fdel,ph,mag || exit $?
step j08_test9c_Q scripts/j08d_build.py test9c_Q $B --terms aff,cam,fdel,ph,mag,coll,colg --coll_sigma 0.03 --colg_sigma 0.03 || exit $?
step j17b_M9 scripts/j17b_bma.py test9_Q --set M --roles TEST --filters F146 --cell_target 1000 --ladder aff,scaoff,scalin || exit $?
G="--ladder aff;aff,scaoff;aff,scaoff,scalin --compare_old v0_1208g_cap --floor_px 0.01"
step j09_gtest9_M scripts/j09d_gates.py gtest9_M test9_Q --test_sets M $G --compare_cam test7_L --cell_target 1000 || exit $?
step j09_gtest9c_L scripts/j09d_gates.py gtest9c_L test9c_Q --test_sets L $G --compare_cam test9_Q || exit $?
exit 0
