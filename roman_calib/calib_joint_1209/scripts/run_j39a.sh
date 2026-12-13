#!/bin/bash
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh; source scripts/gate_cg_roman.sh
gate 8
( ulimit -v 24000000; OMP_NUM_THREADS=4 nice $PY -u scripts/j39a_gradcoh.py 1213d 1213d > logs/j39a_gradcoh_1213d.log 2>&1 ); rc=$?
echo "$(date '+%F %T') j39a rc=$rc"; exit $rc
