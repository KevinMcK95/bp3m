#!/bin/bash
# kmckinnon-specific, reference only: dated orchestration of kmckinnon's runs (his cgroup memory gates, BP3M_HOME, frozen
# src_c0c1eb7 snapshot / live checkout, ssh_jobs runner, live MegaCam lanes); paths are NOT made configurable.  Run the gxy
# steps directly instead (see ground_tools/HANDOFF_CODE_NOTES.md).
[ "$(id -un)" = jupyter-kmckinnon ] || { echo "$0: kmckinnon-specific, reference only (see header)" >&2; exit 1; }
# 11-07: v3real4c big Gaia tables (gaia_big.variant: bp3m.gaia_corrected real4c port + real4c field modes) for every gaia_big field.
cd /home/jupyter-kmckinnon/data_bootes/bp3m/ground_xycal
export BP3M_HOME=/bootes_raid6/users/kmckinnon/.bp3m PYTHONPATH=/bootes_raid6/users/kmckinnon/claude/bp3m BP3M_GAIA_SYNC=1
/home/jupyter-kmckinnon/.conda/envs/bp3m-test/bin/python -u gxy/gaia_big.py --model v3real4c Aquarius_II Aquarius_IV NGC_7099 NGC_6981 Rubin_GC1 NGC_6121 Virgo_III
echo "GAIA REAL4C DONE $(date '+%m-%d %H:%M:%S')"
