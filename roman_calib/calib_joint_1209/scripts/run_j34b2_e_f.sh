#!/bin/bash
# 12-12: j34b2 (missing-cell fix) -> j34e (kernel form test) -> j34f (image x SCA constant).  Sequential, alone on Jupyter, gated, rc captured.
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source scripts/gate_cg_roman.sh
PY=/home/jupyter-kmckinnon/.conda/envs/bp3m-test/bin/python
gate 10
( ulimit -v 24000000; OMP_NUM_THREADS=4 nice $PY -u scripts/j34b2_errfit_v4.py 1211d5_p2 > logs/j34b2_errfit_1211d5_p2.log 2>&1 ); rc=$?
echo "$(date '+%F %T') j34b2 1211d5_p2 rc=$rc"; [ $rc -ne 0 ] && exit $rc
gate 6
( ulimit -v 16000000; OMP_NUM_THREADS=4 nice $PY -u scripts/j34e_kernel_form.py 1211d5_p2 > logs/j34e_kform_1211d5_p2.log 2>&1 ); rc=$?
echo "$(date '+%F %T') j34e 1211d5_p2 rc=$rc"; [ $rc -ne 0 ] && exit $rc
gate 4
( ulimit -v 12000000; OMP_NUM_THREADS=2 nice $PY -u scripts/j34f_imgconst.py > logs/j34f_imgconst_1212b.log 2>&1 ); rc=$?
echo "$(date '+%F %T') j34f rc=$rc"; exit $rc
