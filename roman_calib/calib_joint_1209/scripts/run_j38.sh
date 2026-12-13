#!/bin/bash
# j38 chain (12-13, read-only follow-ups): dump (heavy, Roman env) -> j37b-style cell report -> j38b robust xi/G4 -> j38c bright poly -> j38d L F062.
# One step at a time, RAM-gated; rc captured after each step.
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh; source scripts/gate_cg_roman.sh
T=1213d; EM=1213d_p2
gate 14
( ulimit -v 36000000; OMP_NUM_THREADS=4 nice $PY -u scripts/j38_dump.py $T full_1211c1 $EM --sets L,M,Qv --roles TEST,CAL > logs/j38_dump_$T.log 2>&1 ); rc=$?
echo "$(date '+%F %T') j38_dump rc=$rc"; [ $rc -ne 0 ] && exit $rc
for s in j38b_robust_xi j38c_bright_poly; do
  gate 8
  ( ulimit -v 24000000; OMP_NUM_THREADS=4 nice $PY -u scripts/$s.py $T $T > logs/${s}_$T.log 2>&1 ); rc=$?
  echo "$(date '+%F %T') $s rc=$rc"; [ $rc -ne 0 ] && exit $rc
done
( ulimit -v 24000000; nice $PY -u scripts/j38d_l_f062.py $T $T > logs/j38d_l_f062_$T.log 2>&1 ); rc=$?
echo "$(date '+%F %T') j38d rc=$rc"; exit $rc
