#!/bin/bash
# cinfo_1212 (12-12, coordinator-requested read-only diagnostic, Jupyter): j30 per-row raw C information test + C drivers.
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source scripts/gate_cg_roman.sh
gate 12
( ulimit -v 30000000; OMP_NUM_THREADS=4 nice /home/jupyter-kmckinnon/.conda/envs/bp3m-test/bin/python -u scripts/j30_cinfo.py full_1211c1 gates/errmodel_1211d_p2.json > logs/j30_cinfo_1212.log 2>&1 ); rc=$?
echo "$(date '+%F %T') j30 cinfo_1212 rc=$rc"; exit $rc
