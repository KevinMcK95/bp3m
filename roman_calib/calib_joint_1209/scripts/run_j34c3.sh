#!/bin/bash
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source scripts/gate_cg_roman.sh
gate 8
( ulimit -v 20000000; OMP_NUM_THREADS=4 nice /home/jupyter-kmckinnon/.conda/envs/bp3m-test/bin/python -u scripts/j34c3_gates_v4.py 1211d5_p2cc --before 1211d_p2 > logs/j34c3_gates_1211d5_p2cc.log 2>&1 ); rc=$?
echo "$(date '+%F %T') j34c3 rc=$rc"; exit $rc
