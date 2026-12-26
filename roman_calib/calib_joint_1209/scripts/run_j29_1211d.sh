#!/bin/bash
# v3_1211d pass 2 (12-12, coordinator OK to run on Jupyter alongside satres): j29 robust 3-knot error model on the full_1211c1 pass-1 rows.
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source scripts/gate_cg_roman.sh
gate 8
( ulimit -v 20000000; OMP_NUM_THREADS=4 nice /home/jupyter-kmckinnon/.conda/envs/bp3m-test/bin/python -u scripts/j29_kferr.py full_1211c1 1211d_p2 --kfdiag kfdiag_1211c --figs > logs/j29_1211d_p2.log 2>&1 ); rc=$?
echo "$(date '+%F %T') j29 1211d_p2 rc=$rc"; exit $rc
