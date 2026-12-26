#!/bin/bash
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source scripts/gate_cg_roman.sh
gate 8
( ulimit -v 20000000; OMP_NUM_THREADS=4 nice /home/jupyter-kmckinnon/.conda/envs/bp3m-test/bin/python -u scripts/j36b_errfit_v5.py 1213c_p2 1213b > logs/j36b_errfit_1213c_p2.log 2>&1 ); rc=$?
echo "$(date '+%F %T') j36b rc=$rc"; exit $rc
