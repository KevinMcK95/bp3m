#!/bin/bash
# j33 image-level / intra-image correlation + provenance diagnostic (12-12, read-only).  Alone on Jupyter; gate 8 GB; ulimit 20 GB; rc captured.
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source scripts/gate_cg_roman.sh
gate 8
( ulimit -v 20000000; OMP_NUM_THREADS=4 nice /home/jupyter-kmckinnon/.conda/envs/bp3m-test/bin/python -u scripts/j33_imgcorr.py full_1211c1 gates/errmodel_1211d_p2.json > logs/j33_imgcorr_1212.log 2>&1 ); rc=$?
echo "$(date '+%F %T') j33 imgcorr_1212 rc=$rc"; exit $rc
