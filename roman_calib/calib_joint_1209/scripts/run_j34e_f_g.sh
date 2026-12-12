#!/bin/bash
# 12-12: j34e (bin fix) -> j34g (corrcoef kernel) -> j34f (image x SCA constant).  Sequential, gated, rc captured.
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source scripts/gate_cg_roman.sh
PY=/home/jupyter-kmckinnon/.conda/envs/bp3m-test/bin/python
gate 6
( ulimit -v 16000000; OMP_NUM_THREADS=4 nice $PY -u scripts/j34e_kernel_form.py 1211d5_p2 > logs/j34e_kform_1211d5_p2b.log 2>&1 ); rc=$?
echo "$(date '+%F %T') j34e 1211d5_p2 rc=$rc"; [ $rc -ne 0 ] && exit $rc
( ulimit -v 8000000; OMP_NUM_THREADS=2 nice $PY -u scripts/j34g_kernel_cc.py 1211d5_p2 > logs/j34g_kcc_1211d5_p2.log 2>&1 ); rc=$?
echo "$(date '+%F %T') j34g rc=$rc"
gate 4
( ulimit -v 12000000; OMP_NUM_THREADS=2 nice $PY -u scripts/j34f_imgconst.py > logs/j34f_imgconst_1212b.log 2>&1 ); rc2=$?
echo "$(date '+%F %T') j34f rc=$rc2"; [ $rc -ne 0 ] && exit $rc; exit $rc2
