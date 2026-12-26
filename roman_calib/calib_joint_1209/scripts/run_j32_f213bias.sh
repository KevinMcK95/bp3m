#!/bin/bash
# j32 F213 bright-x bias diagnostic (12-12, read-only).  Waits for the j31 runner (pid 1434234) so only one RAM-heavy step runs on Jupyter;
# gate 8 GB (gate_cg_roman.sh); ulimit 20 GB; rc captured; new outputs only.
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
while kill -0 1434234 2>/dev/null; do sleep 60; done
source scripts/gate_cg_roman.sh
gate 8
( ulimit -v 20000000; OMP_NUM_THREADS=4 nice /home/jupyter-kmckinnon/.conda/envs/bp3m-test/bin/python -u scripts/j32_f213bias.py full_1211c1 > logs/j32_f213bias_1212.log 2>&1 ); rc=$?
echo "$(date '+%F %T') j32 f213bias_1212 rc=$rc"; exit $rc
