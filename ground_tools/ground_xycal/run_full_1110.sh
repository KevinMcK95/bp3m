#!/bin/bash
# kmckinnon-specific, reference only: dated orchestration of kmckinnon's runs (his cgroup memory gates, BP3M_HOME, frozen
# src_c0c1eb7 snapshot / live checkout, ssh_jobs runner, live MegaCam lanes); paths are NOT made configurable.  Run the gxy
# steps directly instead (see ground_tools/HANDOFF_CODE_NOTES.md).
[ "$(id -un)" = jupyter-kmckinnon ] || { echo "$0: kmckinnon-specific, reference only (see header)" >&2; exit 1; }
# 11-10 restart of run_full_1108.sh after the server restart (its lanes died 11-09 ~19:40).  User 11-10: "yes, keep running the
# ground-based data" (plan: phase 1 + stage A + the model-independent census now; the pooled stage B waits for the k_pos refit on
# corrected Gaia, which will replace the position table).
# Differences from 1108:
#   - code from the FROZEN snapshot src_c0c1eb7 (git archive of gaia-model c0c1eb7 = the installed hst_1109_real4c_geom table, sha
#     92c1b60d...), so installing the refit table in the editable checkout cannot change these jobs mid-run;
#   - one driver: 3 phase-1 lanes (2 smallest-first + 1 largest-first, per-field claim dirs) replace lanes + helper; the two fields that
#     ran out of memory in gaia_base (OC_OC_0470, OC_Ruprecht_145) run last, alone (memgate SOLO_GATE);
#   - PS1 catch-up (fetch finished 11-08: 41 of 565 tiles failed twice -> those fields stay incomplete, listed) replaces the watcher;
#     adapt_ps1 drops schema-less zero-row tiles south of the 3pi limit (11-10 fix; VVV_CL003);
#   - stage A writes per-row variance columns (11-10) and gxy/census.py runs per survey after stage A (rubin_g, ps1, sdss_k1);
#   - NO stage B (held for the refit table; a later driver rebuilds variants + stage A under the new table, then stage B).
# Markers shared with 1108 (logs/full_1108/<F>.<step>.ok); log logs/full_1110.log.  Usage: run_full_1110.sh
G=/home/jupyter-kmckinnon/data_bootes/bp3m/ground_xycal; PY=/home/jupyter-kmckinnon/.conda/envs/bp3m-test/bin/python
cd $G; L=$G/logs/full_1108; mkdir -p $L; LOG=$G/logs/full_1110.log; echo $$ > logs/run_full_1110.pid
export BP3M_HOME=/bootes_raid6/users/kmckinnon/.bp3m PYTHONPATH=$G/src_c0c1eb7 BP3M_GAIA_SYNC=1 MPLBACKEND=Agg
MEMGATE=${MEMGATE:-40}; SOLO_GATE=${SOLO_GATE:-16}; TAG=${TAG:-N}
# 11-10: gate on the ANONYMOUS memory of THIS job's own cgroup (Jupyter side: system.slice/jupyter-kmckinnon.service, 64 GB cap).  The
# 1108 gate read user.slice/user-<uid>.slice/memory.current = the ssh side's cgroup, mostly page cache -- the wrong cgroup and the
# wrong quantity (page cache is reclaimed; the cap's OOM kills come from anon).
CG=/sys/fs/cgroup$(cut -d: -f3 /proc/$$/cgroup)/memory.stat
SOLO=" OC_OC_0470 OC_Ruprecht_145 "
say(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $LOG; }
memgate(){ while [ $(( $(awk '$1=="anon"{print $2}' $CG) / 1073741824 )) -ge ${1:-$MEMGATE} ]; do sleep 120; done; }
step(){ local f=$1 n=$2; shift 2; [ -e $L/$f.$n.ok ] && return 0; local t0=$(date +%s); "$@" > $L/$f.$n.log 2>&1 < /dev/null; local rc=$?
        if [ $rc -eq 0 ]; then touch $L/$f.$n.ok; say "$f $n ok ($(( $(date +%s)-t0 )) s)"; else say "$f $n FAILED rc=$rc ($(( $(date +%s)-t0 )) s)"; fi; return $rc; }
claim(){ mkdir $L/$1.claim_$2.d 2>/dev/null; }          # atomic: one lane per (field, phase)
ps1_complete(){ $PY - "$1" <<'PY' 2>/dev/null | tail -1
import sys; sys.path.insert(0, '/home/jupyter-kmckinnon/data_bootes/bp3m/ground_xycal'); import pandas as pd
from gxy import common as CM
f = sys.argv[1]; TF = pd.read_csv(CM.GS / 'tiles_fields.csv'); t = TF[(TF.field == f) & (TF.survey == 'ps1')]
if len(t) != 1: print('no'); sys.exit()
ra, de, r = CM.field_query(f); T = float(t['T'].iloc[0]); EXT = CM.GS / 'external' / 'ps1_dr2'
print('yes' if all((EXT / f'tile_{a0:08.3f}_{d0:+07.3f}_T{T:g}.parquet').exists() for a0, d0 in CM.tiles_for(ra, de, r, T)) else 'no')
PY
}
FIELDS=$(awk '{print $1}' $G/rubin_fields_by_gaia_size_1108.txt); RFIELDS=$(echo $FIELDS | tr ' ' '\n' | tac)
rm -rf $L/*.claim_p1.d $L/*.claim_sa.d
# ---- phase 1 (model-independent inputs: big Gaia table + real4c variant, Rubin re-match, PS1 adapter) --------------------------------
phase1_field(){ local f=$1 gate=${2:-$MEMGATE}
  memgate $gate
  if [ ! -e gaia_big/$f/gaia_v3real4c.parquet ]; then
    [ -e gaia_big/$f/meta.json ] || step $f gaia_base $PY -u gxy/gaia_big.py $f || return 1
    step $f gaia_r4c $PY -u gxy/gaia_big.py --model v3real4c $f || return 1
  else touch $L/$f.gaia_r4c.ok; fi
  step $f rematch $PY -u gxy/rematch_rubin.py $f || return 1
  if [ "$(ps1_complete $f)" = yes ]; then step $f adapt_ps1 $PY -u gxy/adapt_ps1.py $f; fi
  touch $L/$f.phase1.ok
}
lane1(){ local name=$1; shift; for f in "$@"; do [[ "$SOLO" == *" $f "* ]] && continue; [ -e $L/$f.phase1.ok ] && continue; claim $f p1 || continue; phase1_field $f; done; say "phase 1 lane $name done"; }
say "START 1110: $(echo $FIELDS | wc -w) fields ($(ls $L/*.phase1.ok 2>/dev/null | wc -l) phase-1 complete), snapshot $PYTHONPATH, memgate $MEMGATE GB, tag $TAG"
A=($FIELDS); E=(); O=(); for i in "${!A[@]}"; do [ $((i % 2)) -eq 0 ] && E+=(${A[$i]}) || O+=(${A[$i]}); done
lane1 even "${E[@]}" & lane1 odd "${O[@]}" & sleep 30; lane1 largest $RFIELDS & wait
for f in $SOLO; do [ -e $L/$f.phase1.ok ] || { say "solo $f (memgate $SOLO_GATE GB)"; phase1_field $f $SOLO_GATE; }; done
say "PHASE 1 DONE: $(ls $L/*.phase1.ok | wc -l) of $(echo $FIELDS | wc -w) fields; failed: $(for f in $FIELDS; do [ -e $L/$f.phase1.ok ] || echo -n "$f "; done)"
# ---- PS1 catch-up (fields whose tiles completed after their phase 1) ---------------------------------------------------------------
for f in $FIELDS; do [ -e $L/$f.adapt_ps1.ok ] && continue; [ -e gaia_big/$f/gaia_v3real4c.parquet ] || continue
  [ "$(ps1_complete $f)" = yes ] && { memgate; step $f adapt_ps1 $PY -u gxy/adapt_ps1.py $f; }; done
say "PS1 adapters: $(ls $L/*.adapt_ps1.ok | wc -l)"
# ---- NO variant rebuild now: 85 of 96 real4c variants predate the 11-09 table, and the k_pos refit on corrected Gaia replaces that
# table within ~a day -> every variant is rebuilt ONCE under the refit table (later driver).  Stage A / census run on the existing
# variants; census.py records each field's position-table sha / version (kpos_sha) so the census can be split by it.
say "stage A on the existing variants ($(for f in $FIELDS; do [ -e gaia_big/$f/gaia_v3real4c.parquet ] && [ gaia_big/$f/gaia_v3real4c.parquet -ot $G/KPOS_FROZEN ] && echo x; done | wc -l) predate KPOS_FROZEN)"
for m in $L/*.stageA_rubin.ok $L/*.stageA_ps1.ok; do [ -e "$m" ] && mv "$m" "$m.pre1110"; done      # pre-11-10 stage A rows lack the variance columns
# ---- stage A (+ variance columns) ------------------------------------------------------------------------------------------------
export GXY_GAIA_MODEL=v3real4c GXY_GAIA_TAG=$TAG GXY_GAIA_MODES=1
stage_a_field(){ local f=$1
  [ -e gaia_big/$f/gaia_v3real4c.parquet ] || { say "$f: no real4c variant (phase 1 failed), no stage A"; return; }
  memgate; [ -e fields/rubin/$f/meta.json ] && OMP_NUM_THREADS=4 step $f stageA_rubin $PY -u gxy/stage_a.py rubin_g $f
  if [ -e fields/ps1/$f/meta.json ]; then memgate; GXY_ERRSCALE=$G/errscale/ps1_es1.json OMP_NUM_THREADS=4 step $f stageA_ps1 $PY -u gxy/stage_a.py ps1 $f; fi; }
lane2(){ local name=$1; shift; for f in "$@"; do claim $f sa || continue; stage_a_field $f; done; say "stage A lane $name done"; }
lane2 even "${E[@]}" & lane2 odd "${O[@]}" & sleep 30; lane2 largest $RFIELDS & wait
for f in $(ls -d fields/sdss_k1/*/ | xargs -n1 basename); do [ -e fields/sdss_k1/$f/meta.json ] || continue
  [ -e gaia_big/$f/gaia_v3real4c.parquet ] || continue; memgate; OMP_NUM_THREADS=4 step $f stageA_sdss_k1_1110 $PY -u gxy/stage_a.py sdss_k1 $f; done
say "STAGE A DONE: rubin $(ls $L/*.stageA_rubin.ok 2>/dev/null | wc -l), ps1 $(ls $L/*.stageA_ps1.ok 2>/dev/null | wc -l), sdss_k1 $(ls $L/*.stageA_sdss_k1_1110.ok 2>/dev/null | wc -l)"
# ---- model-independent census ------------------------------------------------------------------------------------------------------
for sv in rubin_g ps1 sdss_k1; do memgate 30; OMP_NUM_THREADS=8 step ALL census_${sv}_1110 $PY -u gxy/census.py $sv full1110; done
say "CENSUS DONE; stage B HELD for the k_pos refit table (KPOS_FROZEN still $(head -1 $G/KPOS_FROZEN | cut -d' ' -f1))"
