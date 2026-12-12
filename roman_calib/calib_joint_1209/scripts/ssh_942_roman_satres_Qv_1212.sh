#!/bin/bash
# MEM_GB=48
# calib_joint_1209 (Roman agent), 12-12: satres_1211 Qv residuals + onsets on ssh.  satres_resid_Qv was OOM-killed twice on the Jupyter cgroup
#  (64 GB cap; 12-12 12:50 rc=137 right after the 5 hold-out folds, with ~29 GB of other Jupyter anon).  Identical command to
#  scripts/run_satres_1211c.sh (j27c_satres_resid.py Qv full_1211c --errmodel gates/errmodel_1211c_p2.json --cell_target 2000), then
#  j27d onsets for L,M,Qv.  Peak unknown (>~30 GB) -> MEM_GB=48, ulimit 60 GB, VmHWM recorded.  rc after each step; new outputs only
#  (logs *_d); no --skip flags.  Read-only diagnostic, no model change.
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh
export BP3M_GAIA_RELEASE=dr4 BP3M_GAIA_D4K_PACKAGE=/home/jupyter-kmckinnon/data_bootes/bp3m/pop_fit_review/freeze_d4k_0.9_provisional GAIA_DR4_ROOT=/bootes_raid6/users/kmckinnon/gaia_dr4
SL=/sys/fs/cgroup/user.slice/user-22155.slice
gate(){ local need=$1; while true; do
  local a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  local mx=$(cat $SL/memory.max); local an=$(awk '/^anon /{print $2}' $SL/memory.stat)
  local h=$(( (mx - an) / 1073741824 ))
  [ $a -ge $((36+need)) ] && [ $h -ge $((need+6)) ] && break
  echo "[$(date '+%m-%d %H:%M:%S')] gate: host $a GB (need 36+$need), ssh slice headroom $h GB (need $need+6), waiting"; sleep 120; done; }
step(){ local lab=$1; local need=$2; local vm=$3; shift 3; gate $need
  echo "$(date '+%F %T') START $lab"
  ( ulimit -v $(( vm * 1048576 )); OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 nice $PY -u "$@" > logs/$lab.log 2>&1 ) & local pid=$!; local peak=0
  while kill -0 $pid 2>/dev/null; do for p in $(pgrep -P $pid); do r=$(awk '/VmHWM/{print $2}' /proc/$p/status 2>/dev/null); [ -n "$r" ] && [ "$r" -gt "$peak" ] && peak=$r; done; sleep 20; done
  wait $pid; local rc=$?
  echo "$(date '+%F %T') $lab rc=$rc peak_VmHWM_GB=$(awk "BEGIN{printf \"%.2f\", $peak/1048576}")"; return $rc; }
step satres_resid_Qv_d 44 60 scripts/j27c_satres_resid.py Qv full_1211c --errmodel gates/errmodel_1211c_p2.json --cell_target 2000; rc=$?; [ $rc -ne 0 ] && exit $rc
step satres_onsets_d 4 18 scripts/j27d_satres_onsets.py L,M,Qv; rc=$?; [ $rc -ne 0 ] && exit $rc
echo "$(date '+%F %T') 942 satres chain end rc=0"; exit 0
