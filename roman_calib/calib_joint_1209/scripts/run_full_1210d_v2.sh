#!/bin/bash
# 12-10 (user-approved): production FULL build WITHOUT magb (test5_L form: aff,cam,fdel,ph,mag,e1), after a 1-iteration dry run to
# measure peak RAM (stop if > 20 GB). Then TEST gates (ladder, per-SCA x filter error model) on L,M. RAM-gated on the Jupyter cgroup.
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209
source ../scripts/env.sh; source scripts/gate_cg_roman.sh
TERMS="aff,cam,fdel,ph,mag,e1"; COMMON="--sets L,M,P,Q --cell_target 2000 --terms $TERMS --cam_nint 4 --e1_sigma 0.1"
peakrun(){ # $1 tag, rest: command; prints peak GB to logs/peak_$1.txt
  local tag=$1; shift; ( "$@" ) & local pid=$!; local peak=0
  while kill -0 $pid 2>/dev/null; do p=$(pgrep -f "^[^ ]*python -u scripts/j0[89]b_[a-z]+[.]py $tag" | head -1)
    [ -n "$p" ] && r=$(awk '/VmHWM/{print $2}' /proc/$p/status 2>/dev/null) && [ -n "$r" ] && [ "$r" -gt "$peak" ] && peak=$r; sleep 20; done
  wait $pid; local rc=$?; awk "BEGIN{print $peak/1048576}" > logs/peak_$tag.txt; return $rc; }
gate 18
peakrun dry_full_1210d bash -c "ulimit -v 40000000; OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 nice $PY -u scripts/j08b_build.py dry_full_1210d $COMMON --iters 1 > logs/j08_dry_full_1210d.log 2>&1"; rc=$?
pk=$(cat logs/peak_dry_full_1210d.txt); echo "$(date '+%F %T') dry_full_1210d rc=$rc peak_VmHWM_GB=$pk"; [ $rc -ne 0 ] && exit $rc
awk "BEGIN{exit !($pk <= 20)}" || { echo "$(date '+%F %T') peak $pk GB > 20: STOP (no full build)"; exit 3; }
gate 20
peakrun full_1210d bash -c "ulimit -v 40000000; OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 nice $PY -u scripts/j08b_build.py full_1210d $COMMON --iters 4 > logs/j08_full_1210d.log 2>&1"; rc=$?
echo "$(date '+%F %T') full_1210d rc=$rc peak_VmHWM_GB=$(cat logs/peak_full_1210d.txt)"; [ $rc -ne 0 ] && exit $rc
gate 18
peakrun gfull_1210d bash -c "ulimit -v 40000000; OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 nice $PY -u scripts/j09b_gates.py gfull_1210d full_1210d --test_sets L,M --cell_target 2000 --ladder 'aff;aff,scaoff;aff,scaoff,scalin' --compare_old v0_1208g_cap > logs/j09_gfull_1210d.log 2>&1"; rc=$?
echo "$(date '+%F %T') gfull_1210d rc=$rc peak_VmHWM_GB=$(cat logs/peak_gfull_1210d.txt)"; exit $rc
