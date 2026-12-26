#!/bin/bash
# satres_1211 (12-11, user-approved read-only diagnostic, Jupyter): relaxed TEST extraction (SATURATED allowed) -> match -> held-out Gaia
# residuals under v3_1211c (full_1211c + errmodel_1211c_p2; falls back to NOTHING: hard stop if 935b did not finish done) -> onsets/figures.
# Waits for 935b; RAM-gated on the Jupyter cgroup (anon + need <= 58 GB of the 64 GB cap) and host MemAvailable; rc captured per step.
J=/home/jupyter-kmckinnon/data_bootes/bp3m/ssh_jobs
until [ -e $J/done/935b_roman_v3c_errmodel_1211.end ] || [ -e $J/failed/935b_roman_v3c_errmodel_1211.end ] || [ -e $J/cancelled/935b_roman_v3c_errmodel_1211.end ]; do sleep 120; done
[ -e $J/done/935b_roman_v3c_errmodel_1211.end ] || { echo "935b not done; satres not run"; exit 3; }
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh
CG=/sys/fs/cgroup/system.slice/jupyter-kmckinnon.service
gate(){ local need=$1; while true; do
  local an=$(awk '/^anon /{print int($2/1073741824)}' $CG/memory.stat); local a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  [ $((an+need)) -le 58 ] && [ $a -ge $((need+30)) ] && break
  echo "[$(date '+%m-%d %H:%M:%S')] gate: jupyter anon $an GB + need $need > 58 or host avail $a GB < need+30; waiting"; sleep 120; done; }
step(){ local lab=$1; local need=$2; shift 2; gate $need; echo "$(date '+%F %T') START $lab"
  ( ulimit -v $(( (need*2+10) * 1048576 )); OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 nice "$@" > logs/$lab.log 2>&1 ); local rc=$?
  echo "$(date '+%F %T') $lab rc=$rc"; return $rc; }
EM=gates/errmodel_1211c_p2.json
step satres_extract 10 env NPROC=8 $PY -u scripts/j27a_satres_extract.py L,M,Qv; rc=$?; [ $rc -ne 0 ] && exit $rc
for S in L M Qv; do step satres_match_$S 14 env NPROC=6 $PY -u scripts/j27b_satres_match.py $S; rc=$?; [ $rc -ne 0 ] && exit $rc; done
for S in L M Qv; do step satres_resid_$S 22 $PY -u scripts/j27c_satres_resid.py $S full_1211c --errmodel $EM --cell_target 2000; rc=$?; [ $rc -ne 0 ] && exit $rc; done
step satres_onsets 4 $PY -u scripts/j27d_satres_onsets.py L,M,Qv; rc=$?; [ $rc -ne 0 ] && exit $rc
echo "$(date '+%F %T') satres chain end rc=0"; exit 0
