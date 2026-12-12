#!/bin/bash
# j34a v3_1211d error-model statistics (12-12).  Alone on Jupyter; gate 14 GB (5.9M rows + catalogue metadata); ulimit 28 GB; rc captured.
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source scripts/gate_cg_roman.sh
gate 14
( ulimit -v 28000000; OMP_NUM_THREADS=4 nice /home/jupyter-kmckinnon/.conda/envs/bp3m-test/bin/python -u scripts/j34a_errstats.py full_1211c1 > logs/j34a_errstats_1212.log 2>&1 ); rc=$?
echo "$(date '+%F %T') j34a errstats_1212 rc=$rc"; exit $rc
