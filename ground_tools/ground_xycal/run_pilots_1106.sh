#!/bin/bash
# kmckinnon-specific, reference only: dated orchestration of kmckinnon's runs (his cgroup memory gates, BP3M_HOME, frozen
# src_c0c1eb7 snapshot / live checkout, ssh_jobs runner, live MegaCam lanes); paths are NOT made configurable.  Run the gxy
# steps directly instead (see ground_tools/HANDOFF_CODE_NOTES.md).
[ "$(id -un)" = jupyter-kmckinnon ] || { echo "$0: kmckinnon-specific, reference only (see header)" >&2; exit 1; }
# 11-06: stage A on the PS1 / SDSS (K=1) pilots on disk, then stage B pooled per survey (kI 3, kE 2 = the Rubin dev setting).
cd ~/data_bootes/bp3m/ground_xycal; echo $$ > logs/run_pilots_1106.pid
export BP3M_HOME=/bootes_raid6/users/kmckinnon/.bp3m PYTHONPATH=/bootes_raid6/users/kmckinnon/claude/bp3m; PY=~/.conda/envs/bp3m-test/bin/python
say(){ echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
for f in Aquarius_IV NGC_6981 COSMOS_field; do say "stage A sdss_k1 $f"; $PY -u gxy/stage_a.py sdss_k1 $f > logs/stage_a_sdss_k1_$f.log 2>&1; say "rc=$?"; done
for f in Aquarius_IV Rubin_GC1; do say "stage A ps1 $f"; /usr/bin/time -f "peak_rss_kb %M" $PY -u gxy/stage_a.py ps1 $f > logs/stage_a_ps1_$f.log 2>&1; say "rc=$? $(tail -n1 logs/stage_a_ps1_$f.log)"; done
say "stage B sdss_k1"; $PY -u gxy/stage_b.py sdss_k1 3 2 Aquarius_II Aquarius_IV NGC_6981 COSMOS_field > logs/stage_b_sdss_k1_I3E2.log 2>&1; say "rc=$?"
say "stage B ps1"; /usr/bin/time -f "peak_rss_kb %M" $PY -u gxy/stage_b.py ps1 3 2 Aquarius_II Aquarius_IV > logs/stage_b_ps1_I3E2.log 2>&1; say "rc=$? $(tail -n1 logs/stage_b_ps1_I3E2.log)"
say "PILOTS DONE"
