#!/bin/bash
# kmckinnon-specific, reference only: dated orchestration of kmckinnon's runs (his cgroup memory gates, BP3M_HOME, frozen
# src_c0c1eb7 snapshot / live checkout, ssh_jobs runner, live MegaCam lanes); paths are NOT made configurable.  Run the gxy
# steps directly instead (see ground_tools/HANDOFF_CODE_NOTES.md).
[ "$(id -un)" = jupyter-kmckinnon ] || { echo "$0: kmckinnon-specific, reference only (see header)" >&2; exit 1; }
# 11-08 (user: "we have enough for a detailed calibration of Rubin to run (use the real4c work and the HST-measured position
# correlation / systematics when finalized). PS1 can start with the on-disk data and incorporate new images as they come in").
# Phase 1 (now, model-independent): every Rubin full_xy field (138; OC_Collinder_394 has no extraction) gets its big Gaia table
#   (gaia_big.py base + --model v3real4c variant), the Rubin re-match (fields/rubin/<F>) and, where every PS1 tile is on disk, the
#   PS1 adapter (fields/ps1/<F>).  Two lanes over the fields in Gaia-size order; a memory gate (cgroup < MEMGATE GB) before each field.
# Phase 2 (gated on the flag file $G/KPOS_FROZEN: the n10-class k_pos table frozen + variants rebuilt): stage A per field
#   (rubin_g, ps1; two lanes, memory gate), then the pooled stage B per survey (kI 3, kE 2; arm g4c<TAG>fm = real4c + field modes).
#   Arms: GXY_GAIA_MODEL=v3real4c GXY_GAIA_TAG=$TAG GXY_GAIA_MODES=1; PS1 adds GXY_ERRSCALE=errscale/ps1_es1.json.  Mag term OFF.
# PS1 watcher: every 30 min, newly complete fields (tiles_fields.csv vs external/ps1_dr2) are adapted (+ stage A once phase 2 is open);
#   the final PS1 stage B runs when the PS1 fetcher has finished and every complete field has its stage A.
# Logs: logs/full_1108/<F>.<step>.log; markers logs/full_1108/<F>.<step>.ok; state line in logs/full_1108.log.  Usage: run_full_1108.sh
G=/home/jupyter-kmckinnon/data_bootes/bp3m/ground_xycal; PY=/home/jupyter-kmckinnon/.conda/envs/bp3m-test/bin/python
cd $G; L=$G/logs/full_1108; mkdir -p $L; LOG=$G/logs/full_1108.log; echo $$ > logs/run_full_1108.pid
export BP3M_HOME=/bootes_raid6/users/kmckinnon/.bp3m PYTHONPATH=/bootes_raid6/users/kmckinnon/claude/bp3m BP3M_GAIA_SYNC=1 MPLBACKEND=Agg
MEMGATE=${MEMGATE:-46}; TAG=${TAG:-N}; CG=/sys/fs/cgroup/user.slice/user-$(id -u).slice/memory.current
say(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $LOG; }
memgate(){ while [ $(( $(cat $CG) / 1073741824 )) -ge ${1:-$MEMGATE} ]; do sleep 120; done; }
step(){ local f=$1 n=$2; shift 2; [ -e $L/$f.$n.ok ] && return 0; local t0=$(date +%s); "$@" > $L/$f.$n.log 2>&1 < /dev/null; local rc=$?
        if [ $rc -eq 0 ]; then touch $L/$f.$n.ok; say "$f $n ok ($(( $(date +%s)-t0 )) s)"; else say "$f $n FAILED rc=$rc ($(( $(date +%s)-t0 )) s)"; fi; return $rc; }
FIELDS=$(awk '{print $1}' $G/rubin_fields_by_gaia_size_1108.txt)
ps1_complete(){ $PY - "$1" <<'PY' 2>/dev/null | tail -1
import sys; sys.path.insert(0, '/home/jupyter-kmckinnon/data_bootes/bp3m/ground_xycal'); import pandas as pd
from gxy import common as CM
f = sys.argv[1]; TF = pd.read_csv(CM.GS / 'tiles_fields.csv'); t = TF[(TF.field == f) & (TF.survey == 'ps1')]
if len(t) != 1: print('no'); sys.exit()
ra, de, r = CM.field_query(f); T = float(t['T'].iloc[0]); EXT = CM.GS / 'external' / 'ps1_dr2'
print('yes' if all((EXT / f'tile_{a0:08.3f}_{d0:+07.3f}_T{T:g}.parquet').exists() for a0, d0 in CM.tiles_for(ra, de, r, T)) else 'no')
PY
}
phase1_field(){ local f=$1
  memgate
  if [ ! -e gaia_big/$f/gaia_v3real4c.parquet ]; then
    [ -e gaia_big/$f/meta.json ] || step $f gaia_base $PY -u gxy/gaia_big.py $f || return 1
    step $f gaia_r4c $PY -u gxy/gaia_big.py --model v3real4c $f || return 1
  else touch $L/$f.gaia_r4c.ok; fi
  step $f rematch $PY -u gxy/rematch_rubin.py $f || return 1
  if [ "$(ps1_complete $f)" = yes ]; then step $f adapt_ps1 $PY -u gxy/adapt_ps1.py $f; fi
  touch $L/$f.phase1.ok
}
lane(){ local lane=$1 n=$2; local i=0; for f in $FIELDS; do i=$((i+1)); [ $((i % n)) -eq $lane ] || continue; [ -e $L/$f.phase1.ok ] && continue; phase1_field $f; done; say "phase 1 lane $lane done"; }
say "START phase 1: $(echo $FIELDS | wc -w) fields, 2 lanes, memgate $MEMGATE GB, tag $TAG"
lane 0 2 & lane 1 2 & wait; say "PHASE 1 DONE"
# ---- phase 2: wait for the frozen table ----------------------------------------------------------------------------------------
until [ -e $G/KPOS_FROZEN ]; do sleep 300; done; say "KPOS_FROZEN seen ($(cat $G/KPOS_FROZEN | head -1)); rebuilding variants older than the flag"
for f in $FIELDS; do [ gaia_big/$f/gaia_v3real4c.parquet -ot $G/KPOS_FROZEN ] && { rm -f $L/$f.gaia_r4c.ok; memgate; step $f gaia_r4c $PY -u gxy/gaia_big.py --model v3real4c $f; }; done
say "variants current; stage A"
export GXY_GAIA_MODEL=v3real4c GXY_GAIA_TAG=$TAG GXY_GAIA_MODES=1
stage_a_field(){ local f=$1
  memgate; [ -e fields/rubin/$f/meta.json ] && OMP_NUM_THREADS=4 step $f stageA_rubin $PY -u gxy/stage_a.py rubin_g $f
  if [ -e fields/ps1/$f/meta.json ]; then memgate; GXY_ERRSCALE=$G/errscale/ps1_es1.json OMP_NUM_THREADS=4 step $f stageA_ps1 $PY -u gxy/stage_a.py ps1 $f; fi; }
lane2(){ local lane=$1 n=$2; local i=0; for f in $FIELDS; do i=$((i+1)); [ $((i % n)) -eq $lane ] || continue; stage_a_field $f; done; say "stage A lane $lane done"; }
lane2 0 2 & lane2 1 2 & wait; say "STAGE A DONE"
memgate 30; OMP_NUM_THREADS=12 step ALL stageB_rubin /usr/bin/time -f 'peak_rss_kb %M' $PY -u gxy/stage_b.py rubin_g 3 2; say "STAGE B rubin done"
memgate 30; GXY_ERRSCALE=$G/errscale/ps1_es1.json OMP_NUM_THREADS=12 step ALL stageB_ps1 /usr/bin/time -f 'peak_rss_kb %M' $PY -u gxy/stage_b.py ps1 3 2; say "STAGE B ps1 done (on-disk fields)"
say "FULL 1108 DONE (PS1 watcher continues: run_ps1_watch_1108.sh)"
