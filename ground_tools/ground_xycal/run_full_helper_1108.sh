#!/bin/bash
# kmckinnon-specific, reference only: dated orchestration of kmckinnon's runs (his cgroup memory gates, BP3M_HOME, frozen
# src_c0c1eb7 snapshot / live checkout, ssh_jobs runner, live MegaCam lanes); paths are NOT made configurable.  Run the gxy
# steps directly instead (see ground_tools/HANDOFF_CODE_NOTES.md).
[ "$(id -un)" = jupyter-kmckinnon ] || { echo "$0: kmckinnon-specific, reference only (see header)" >&2; exit 1; }
# 11-08 helper lanes for run_full_1108.sh phase 1: the SAME steps / markers (logs/full_1108/), but taking the largest unstarted fields
# first (the main lanes go smallest-first), so the dense bulge fields' Gaia builds overlap the main lanes instead of trailing them.
# A field counts as started when its <F>.gaia_base.log or <F>.gaia_r4c.log exists; the helper keeps a buffer: it never takes one of the
# next 3 unfinished fields of either main lane (parity order of rubin_fields_by_gaia_size_1108.txt) and exits when <= 6 fields are
# unstarted.  Usage: run_full_helper_1108.sh <n_lanes>
G=/home/jupyter-kmckinnon/data_bootes/bp3m/ground_xycal; PY=/home/jupyter-kmckinnon/.conda/envs/bp3m-test/bin/python
cd $G; L=$G/logs/full_1108; LOG=$G/logs/full_1108.log; echo $$ > logs/run_full_helper_1108.pid
export BP3M_HOME=/bootes_raid6/users/kmckinnon/.bp3m PYTHONPATH=/bootes_raid6/users/kmckinnon/claude/bp3m BP3M_GAIA_SYNC=1 MPLBACKEND=Agg
MEMGATE=${MEMGATE:-46}; CG=/sys/fs/cgroup/user.slice/user-$(id -u).slice/memory.current
say(){ echo "[$(date '+%m-%d %H:%M:%S')] [helper] $*" >> $LOG; }
memgate(){ while [ $(( $(cat $CG) / 1073741824 )) -ge ${1:-$MEMGATE} ]; do sleep 120; done; }
step(){ local f=$1 n=$2; shift 2; [ -e $L/$f.$n.ok ] && return 0; local t0=$(date +%s); "$@" > $L/$f.$n.log 2>&1 < /dev/null; local rc=$?
        if [ $rc -eq 0 ]; then touch $L/$f.$n.ok; say "$f $n ok ($(( $(date +%s)-t0 )) s)"; else say "$f $n FAILED rc=$rc ($(( $(date +%s)-t0 )) s)"; fi; return $rc; }
ps1_complete(){ $PY - "$1" <<'PY' 2>/dev/null | tail -1
import sys; sys.path.insert(0, '/home/jupyter-kmckinnon/data_bootes/bp3m/ground_xycal'); import pandas as pd
from gxy import common as CM
f = sys.argv[1]; TF = pd.read_csv(CM.GS / 'tiles_fields.csv'); t = TF[(TF.field == f) & (TF.survey == 'ps1')]
if len(t) != 1: print('no'); sys.exit()
ra, de, r = CM.field_query(f); T = float(t['T'].iloc[0]); EXT = CM.GS / 'external' / 'ps1_dr2'
print('yes' if all((EXT / f'tile_{a0:08.3f}_{d0:+07.3f}_T{T:g}.parquet').exists() for a0, d0 in CM.tiles_for(ra, de, r, T)) else 'no')
PY
}
mapfile -t ALL < <(awk '{print $1}' $G/rubin_fields_by_gaia_size_1108.txt)
pick(){  # largest unstarted field outside the main lanes' buffers; empty = none
  local -a unf0=() unf1=(); local i f
  for i in "${!ALL[@]}"; do f=${ALL[$i]}; [ -e $L/$f.phase1.ok ] && continue; if [ $((i % 2)) -eq 0 ]; then unf0+=($f); else unf1+=($f); fi; done
  local buf=" ${unf0[@]:0:3} ${unf1[@]:0:3} "; local nun=0; local cand=""
  for ((i=${#ALL[@]}-1; i>=0; i--)); do f=${ALL[$i]}; [ -e $L/$f.phase1.ok ] && continue; [ -e $L/$f.gaia_base.log ] || [ -e $L/$f.gaia_r4c.log ] && continue
    nun=$((nun+1)); [[ "$buf" == *" $f "* ]] && continue; [ -z "$cand" ] && cand=$f; done
  [ $nun -le 6 ] && { echo ""; return; }; echo "$cand"; }
work(){ local f=$1; memgate
  if [ ! -e gaia_big/$f/gaia_v3real4c.parquet ]; then
    [ -e gaia_big/$f/meta.json ] || step $f gaia_base $PY -u gxy/gaia_big.py $f || return 1
    step $f gaia_r4c $PY -u gxy/gaia_big.py --model v3real4c $f || return 1
  else touch $L/$f.gaia_r4c.ok; fi
  step $f rematch $PY -u gxy/rematch_rubin.py $f || return 1
  [ "$(ps1_complete $f)" = yes ] && step $f adapt_ps1 $PY -u gxy/adapt_ps1.py $f
  touch $L/$f.phase1.ok; }
helper_lane(){ while true; do f=$(pick); [ -z "$f" ] && { say "lane $1: nothing left outside the buffers; exit"; return; }; say "lane $1 takes $f"; work $f; sleep 5; done; }
say "START helper: $1 lanes, largest-first"
for ((k=0; k<$1; k++)); do helper_lane $k & sleep 20; done; wait; say "HELPER DONE"
