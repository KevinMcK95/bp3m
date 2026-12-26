#!/bin/bash
# 12-10: test7c_L (test7 with the F087 mag(u,v) term dropped) and test8_L (test7 + linear colour + colour x (u, v) per SCA x filter x axis,
# prior 0.03 px/mag each, fitted on all rows; fixed floor 0.01 px).  M13 CAL fits, gated on M13 TEST vs test7_L and old.  RAM-gated.
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh; source scripts/gate_cg_roman.sh
B="--sets L --cam_nint 3 --iters 4 --e1_sigma 0.1 --floor_px 0.01"
G="--test_sets L --ladder aff;aff,scaoff;aff,scaoff,scalin --compare_old v0_1208g_cap --floor_px 0.01 --compare_cam test7_L"
step(){ local lab=$1; shift; gate 12
  ( ulimit -v 24000000; OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 nice $PY -u "$@" > logs/$lab.log 2>&1 ); local rc=$?
  echo "$(date '+%F %T') $lab rc=$rc"; return $rc; }
step j08_test7c_L scripts/j08d_build.py test7c_L $B --terms aff,cam,fdel,ph,mag,e1 --mag_pin_filters F087 || exit $?
step j08_test8_L scripts/j08d_build.py test8_L $B --terms aff,cam,fdel,ph,mag,coll,colg,e1 --coll_sigma 0.03 --colg_sigma 0.03 || exit $?
step j09_gtest7c_L scripts/j09d_gates.py gtest7c_L test7c_L $G || exit $?
step j09_gtest8_L scripts/j09d_gates.py gtest8_L test8_L $G; exit $?
