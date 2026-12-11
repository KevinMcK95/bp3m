#!/bin/bash
# bright-end diagnostics (fixed cameras, ladder on M13 TEST); RAM-gated; read-only w.r.t. the running chain
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh; source scripts/gate_cg_roman.sh
gate 8
( ulimit -v 20000000; OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 nice $PY -u scripts/j14_bright_diag.py bdiag5_L --camera test5_L --test_sets L --cell_target 1500 > logs/j14_bdiag5_L.log 2>&1 ); rc=$?
echo "$(date '+%F %T') bdiag5_L rc=$rc"; exit $rc
