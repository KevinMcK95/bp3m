#!/bin/bash
# kmckinnon-specific, reference only: dated orchestration of kmckinnon's runs (his cgroup memory gates, BP3M_HOME, frozen
# src_c0c1eb7 snapshot / live checkout, ssh_jobs runner, live MegaCam lanes); paths are NOT made configurable.  Run the gxy
# steps directly instead (see ground_tools/HANDOFF_CODE_NOTES.md).
[ "$(id -un)" = jupyter-kmckinnon ] || { echo "$0: kmckinnon-specific, reference only (see header)" >&2; exit 1; }
# 11-06 13:00: link step of run_big_pilots_1106.sh failed (NameError in link_xs.objects, fixed); rerun the links on the big-table products.
cd ~/data_bootes/bp3m/ground_xycal; export PYTHONPATH=/bootes_raid6/users/kmckinnon/claude/bp3m; PY=~/.conda/envs/bp3m-test/bin/python
for f in Aquarius_II Aquarius_IV NGC_6981 COSMOS_field NGC_7099; do $PY -u gxy/link_xs.py $f > logs/link_big_$f.log 2>&1; echo "[$(date '+%m-%d %H:%M:%S')] $f rc=$?"; done
echo "[$(date '+%m-%d %H:%M:%S')] LINKS DONE"
