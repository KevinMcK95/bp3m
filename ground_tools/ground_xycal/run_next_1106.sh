#!/bin/bash
# kmckinnon-specific, reference only: dated orchestration of kmckinnon's runs (his cgroup memory gates, BP3M_HOME, frozen
# src_c0c1eb7 snapshot / live checkout, ssh_jobs runner, live MegaCam lanes); paths are NOT made configurable.  Run the gxy
# steps directly instead (see ground_tools/HANDOFF_CODE_NOTES.md).
[ "$(id -un)" = jupyter-kmckinnon ] || { echo "$0: kmckinnon-specific, reference only (see header)" >&2; exit 1; }
# 11-06 15:30 (user: go ahead with the next steps): (1) relink Aquarius II / IV with the raised iteration cap + cycle detection;
# (2) stage A per field on the big-table products (old outputs kept in p2a_pre_big).  Lightweight; links ~2 min / iteration.
cd ~/data_bootes/bp3m/ground_xycal; export PYTHONPATH=/bootes_raid6/users/kmckinnon/claude/bp3m; PY=~/.conda/envs/bp3m-test/bin/python
say(){ echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
( for f in Aquarius_II Aquarius_IV; do $PY -u gxy/link_xs.py $f > logs/link_it15_$f.log 2>&1; say "link $f rc=$?"; done ) &
for f in Aquarius_II Aquarius_IV NGC_6981 COSMOS_field; do $PY -u gxy/stage_a.py sdss_k1 $f > logs/stage_a_sdss_k1_${f}_big.log 2>&1; say "stage A sdss_k1 $f rc=$?"; done
for f in Aquarius_II Aquarius_IV NGC_7099; do $PY -u gxy/stage_a.py ps1 $f > logs/stage_a_ps1_${f}_big.log 2>&1; say "stage A ps1 $f rc=$?"; done
wait; say "NEXT 1106 DONE"
