#!/bin/bash
# kmckinnon-specific, reference only: dated orchestration of kmckinnon's runs (his cgroup memory gates, BP3M_HOME, frozen
# src_c0c1eb7 snapshot / live checkout, ssh_jobs runner, live MegaCam lanes); paths are NOT made configurable.  Run the gxy
# steps directly instead (see ground_tools/HANDOFF_CODE_NOTES.md).
[ "$(id -un)" = jupyter-kmckinnon ] || { echo "$0: kmckinnon-specific, reference only (see header)" >&2; exit 1; }
# 11-06: rebuild the pilot tables with the Gaia-box cut, then the stage B apply (v0 calibrated positions for every detection).
cd ~/data_bootes/bp3m/ground_xycal; echo $$ > logs/run_apply_1106.pid
export BP3M_HOME=/bootes_raid6/users/kmckinnon/.bp3m PYTHONPATH=/bootes_raid6/users/kmckinnon/claude/bp3m; PY=~/.conda/envs/bp3m-test/bin/python
say(){ echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
for f in Aquarius_II Aquarius_IV NGC_6981 COSMOS_field; do GXY_SDSS_K=1 $PY -u gxy/adapt_sdss.py $f; done
for f in Aquarius_II Aquarius_IV; do $PY -u gxy/adapt_ps1.py $f; done
say "apply sdss_k1"; $PY -u gxy/apply_b.py sdss_k1 3 2 Aquarius_II Aquarius_IV NGC_6981 COSMOS_field | grep -v 'GN it'
say "apply ps1"; $PY -u gxy/apply_b.py ps1 3 2 Aquarius_II Aquarius_IV | grep -v 'GN it'
say "APPLY DONE"
