#!/bin/bash
# j34b v3_1211d pass-2 error-model fit (12-12).  Alone on Jupyter; gate 10 GB; ulimit 24 GB; rc captured.
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source scripts/gate_cg_roman.sh
gate 10
( ulimit -v 24000000; OMP_NUM_THREADS=4 nice /home/jupyter-kmckinnon/.conda/envs/bp3m-test/bin/python -u scripts/j34b_errfit_v4.py 1211d4_p2 > logs/j34b_errfit_1211d4_p2.log 2>&1 ); rc=$?
echo "$(date '+%F %T') j34b 1211d4_p2 rc=$rc"; exit $rc
