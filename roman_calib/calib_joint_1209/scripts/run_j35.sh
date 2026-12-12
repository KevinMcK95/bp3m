#!/bin/bash
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source scripts/gate_cg_roman.sh
gate 6
( ulimit -v 16000000; OMP_NUM_THREADS=2 nice /home/jupyter-kmckinnon/.conda/envs/bp3m-test/bin/python -u scripts/j35_faintoff.py > logs/j35_faintoff_1212.log 2>&1 ); rc=$?
echo "$(date '+%F %T') j35 rc=$rc"; exit $rc
