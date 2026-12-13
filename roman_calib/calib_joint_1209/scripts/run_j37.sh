#!/bin/bash
# usage: run_j37.sh <gtag> <errmodel> [extra args]   (Roman env for asdf; one heavy job, RAM gate)
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh; source scripts/gate_cg_roman.sh
gate 14
G=$1; EM=$2; shift 2
( ulimit -v 34000000; OMP_NUM_THREADS=4 nice $PY -u scripts/j37_gates_v5.py $G full_1211c1 $EM "$@" > logs/j37_gates_$G.log 2>&1 ); rc=$?
echo "$(date '+%F %T') j37 $G rc=$rc"; exit $rc
