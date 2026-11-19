#!/bin/bash
# kmckinnon-specific, reference only: dated orchestration of kmckinnon's runs (his cgroup memory gates, BP3M_HOME, frozen
# src_c0c1eb7 snapshot / live checkout, ssh_jobs runner, live MegaCam lanes); paths are NOT made configurable.  Run the gxy
# steps directly instead (see ground_tools/HANDOFF_CODE_NOTES.md).
[ "$(id -un)" = jupyter-kmckinnon ] || { echo "$0: kmckinnon-specific, reference only (see header)" >&2; exit 1; }
# 11-08 PS1 watcher (user: "PS1 could start with the on-disk data and then incorporate the new images as they come in").
# Every 30 min: a PS1 field whose tiles are now all on disk and whose big Gaia table exists gets the adapter (fields/ps1/<F>) and,
# once $G/KPOS_FROZEN exists, its stage A (same arm as run_full_1108.sh).  When no PS1 fetcher runs any more and every complete field
# has its stage A, the FINAL pooled PS1 stage B runs (marker ALL.stageB_ps1_final.ok) and the watcher exits.  Markers / logs shared
# with run_full_1108.sh (logs/full_1108/).  Usage: run_ps1_watch_1108.sh
G=/home/jupyter-kmckinnon/data_bootes/bp3m/ground_xycal; PY=/home/jupyter-kmckinnon/.conda/envs/bp3m-test/bin/python
cd $G; L=$G/logs/full_1108; mkdir -p $L; LOG=$G/logs/full_1108.log; echo $$ > logs/run_ps1_watch_1108.pid
export BP3M_HOME=/bootes_raid6/users/kmckinnon/.bp3m PYTHONPATH=/bootes_raid6/users/kmckinnon/claude/bp3m BP3M_GAIA_SYNC=1 MPLBACKEND=Agg
MEMGATE=${MEMGATE:-46}; TAG=${TAG:-N}; CG=/sys/fs/cgroup/user.slice/user-$(id -u).slice/memory.current
say(){ echo "[$(date '+%m-%d %H:%M:%S')] [ps1 watch] $*" >> $LOG; }
memgate(){ while [ $(( $(cat $CG) / 1073741824 )) -ge ${1:-$MEMGATE} ]; do sleep 120; done; }
step(){ local f=$1 n=$2; shift 2; [ -e $L/$f.$n.ok ] && return 0; local t0=$(date +%s); "$@" > $L/$f.$n.log 2>&1 < /dev/null; local rc=$?
        if [ $rc -eq 0 ]; then touch $L/$f.$n.ok; say "$f $n ok ($(( $(date +%s)-t0 )) s)"; else say "$f $n FAILED rc=$rc ($(( $(date +%s)-t0 )) s)"; fi; return $rc; }
complete_fields(){ $PY - <<'PY' 2>/dev/null
import sys; sys.path.insert(0, '/home/jupyter-kmckinnon/data_bootes/bp3m/ground_xycal'); import pandas as pd
from gxy import common as CM
TF = pd.read_csv(CM.GS / 'tiles_fields.csv'); EXT = CM.GS / 'external' / 'ps1_dr2'
for _, t in TF[TF.survey == 'ps1'].iterrows():
    try:
        ra, de, r = CM.field_query(t.field); T = float(t['T'])
        if all((EXT / f'tile_{a0:08.3f}_{d0:+07.3f}_T{T:g}.parquet').exists() for a0, d0 in CM.tiles_for(ra, de, r, T)): print(t.field)
    except SystemExit: pass
PY
}
fetcher_running(){ pgrep -u $USER -f "fetch_ps1_rest" > /dev/null; }
say "START (tag $TAG)"
while true; do
  CF=$(complete_fields); pend=0
  for f in $CF; do
    [ -e $L/$f.adapt_ps1.ok ] || { [ -e gaia_big/$f/gaia_v3real4c.parquet ] || { pend=1; continue; }; memgate; step $f adapt_ps1 $PY -u gxy/adapt_ps1.py $f || continue; }
    if [ -e $G/KPOS_FROZEN ] && [ ! -e $L/$f.stageA_ps1.ok ]; then
      if [ gaia_big/$f/gaia_v3real4c.parquet -ot $G/KPOS_FROZEN ]; then pend=1; continue; fi      # run_full rebuilds the variant first
      memgate; GXY_GAIA_MODEL=v3real4c GXY_GAIA_TAG=$TAG GXY_GAIA_MODES=1 GXY_ERRSCALE=$G/errscale/ps1_es1.json OMP_NUM_THREADS=4 step $f stageA_ps1 $PY -u gxy/stage_a.py ps1 $f || pend=1
    fi
    [ -e $L/$f.stageA_ps1.ok ] || pend=1
  done
  if ! fetcher_running && [ $pend -eq 0 ] && [ -e $G/KPOS_FROZEN ] && [ -e $L/ALL.stageB_ps1.ok ]; then
    say "fetcher finished, $(echo $CF | wc -w) complete PS1 fields all with stage A: FINAL pooled stage B"
    memgate 30; GXY_GAIA_MODEL=v3real4c GXY_GAIA_TAG=$TAG GXY_GAIA_MODES=1 GXY_ERRSCALE=$G/errscale/ps1_es1.json OMP_NUM_THREADS=12 step ALL stageB_ps1_final /usr/bin/time -f 'peak_rss_kb %M' $PY -u gxy/stage_b.py ps1 3 2
    say "PS1 WATCH DONE"; exit 0
  fi
  sleep 1800
done
