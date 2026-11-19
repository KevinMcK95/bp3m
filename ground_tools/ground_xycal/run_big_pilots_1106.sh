#!/bin/bash
# kmckinnon-specific, reference only: dated orchestration of kmckinnon's runs (his cgroup memory gates, BP3M_HOME, frozen
# src_c0c1eb7 snapshot / live checkout, ssh_jobs runner, live MegaCam lanes); paths are NOT made configurable.  Run the gxy
# steps directly instead (see ground_tools/HANDOFF_CODE_NOTES.md).
[ "$(id -un)" = jupyter-kmckinnon ] || { echo "$0: kmckinnon-specific, reference only (see header)" >&2; exit 1; }
# 11-06: after the pilot big-Gaia chain (logs/gaia_big_pilots.pid) exits: rebuild Aquarius II's big table (first build used the
# stopped launch's box), re-match Rubin, rebuild PS1 / SDSS on the big tables, pooled stage B CV (own colours), apply, link.
# Virgo III joins when its Rubin extraction exists (big-field worker, ~10 h).
cd ~/data_bootes/bp3m/ground_xycal; echo $$ > logs/run_big_pilots_1106.pid
export BP3M_HOME=/bootes_raid6/users/kmckinnon/.bp3m PYTHONPATH=/bootes_raid6/users/kmckinnon/claude/bp3m BP3M_GAIA_SYNC=1; PY=~/.conda/envs/bp3m-test/bin/python
say(){ echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
p=$(cat logs/gaia_big_pilots.pid); while kill -0 "$p" 2>/dev/null; do sleep 60; done
say "big Gaia (rebuild check)"; $PY -u gxy/gaia_big.py Aquarius_II Aquarius_IV NGC_6981 COSMOS_field NGC_7099 Rubin_GC1 NGC_6121
RUB="Aquarius_II Aquarius_IV NGC_6981 COSMOS_field NGC_7099 Rubin_GC1 NGC_6121"
say "rematch Rubin"; $PY -u gxy/rematch_rubin.py $RUB
say "adapters"; for f in Aquarius_II Aquarius_IV NGC_7099 Rubin_GC1 NGC_6121; do $PY -u gxy/adapt_ps1.py $f; done
for f in Aquarius_II Aquarius_IV NGC_6981 COSMOS_field; do GXY_SDSS_K=1 $PY -u gxy/adapt_sdss.py $f; done
say "stage B CV"; $PY -u gxy/stage_b.py sdss_k1 3 2 Aquarius_II Aquarius_IV NGC_6981 COSMOS_field > logs/stage_b_sdss_k1_I3E2_big.log 2>&1; say "rc=$?"
$PY -u gxy/stage_b.py ps1 3 2 Aquarius_II Aquarius_IV NGC_7099 > logs/stage_b_ps1_I3E2_big.log 2>&1; say "rc=$?"
say "apply"; $PY -u gxy/apply_b.py sdss_k1 3 2 Aquarius_II Aquarius_IV NGC_6981 COSMOS_field | grep -v 'GN it'
$PY -u gxy/apply_b.py ps1 3 2 Aquarius_II Aquarius_IV NGC_7099 | grep -v 'GN it'
say "link"; for f in Aquarius_II Aquarius_IV NGC_6981 COSMOS_field NGC_7099; do $PY -u gxy/link_xs.py $f 2>&1 | grep -v -i 'warning\|result = '; done
say "BIG PILOTS DONE"
