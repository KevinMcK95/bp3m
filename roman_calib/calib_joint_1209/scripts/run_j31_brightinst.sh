#!/bin/bash
# brightinst_1212 (12-12, coordinator add-on, read-only diagnostic, Jupyter): j31 bright excess over 1211d_p2 in instrumental magnitudes.
# Waits for the satres continuation (pid 1431168; needs satres Qv rows), then RAM gate and run.
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
while kill -0 1431168 2>/dev/null; do sleep 60; done
source scripts/gate_cg_roman.sh
gate 8
( ulimit -v 25000000; OMP_NUM_THREADS=4 nice /home/jupyter-kmckinnon/.conda/envs/bp3m-test/bin/python -u scripts/j31_bright_inst.py full_1211c1 gates/errmodel_1211d_p2.json --satres L,M,Qv > logs/j31_brightinst_1212.log 2>&1 ); rc=$?
echo "$(date '+%F %T') j31 brightinst_1212 rc=$rc"; exit $rc
