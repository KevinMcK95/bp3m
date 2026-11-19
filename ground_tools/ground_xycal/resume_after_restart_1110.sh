#!/bin/bash
# kmckinnon-specific, reference only: dated orchestration of kmckinnon's runs (his cgroup memory gates, BP3M_HOME, frozen
# src_c0c1eb7 snapshot / live checkout, ssh_jobs runner, live MegaCam lanes); paths are NOT made configurable.  Run the gxy
# steps directly instead (see ground_tools/HANDOFF_CODE_NOTES.md).
[ "$(id -un)" = jupyter-kmckinnon ] || { echo "$0: kmckinnon-specific, reference only (see header)" >&2; exit 1; }
# 11-10: resume the Jupyter-side ground jobs after a server / Jupyter-service restart, in the order that keeps the claim dirs right
# (memory project_ground_xycal "Restart recipe").  Each driver is started only if its pid file does not point at a live process.
#   1 run_full_1110.sh            (rm -rf's claim_p1 / claim_sa at its start -> must come first)
#   2 stale claim_p_rubin / p_mc / p_ps1 dirs removed (fields without a stage-A ok / failed_final marker), then
#     run_stageA_priority_1110.sh (re-creates the 138 claim_sa dirs before run_full_1110 reaches its stage A)
#   3 run_vdcoeffs_1110.sh
#   4 MegaCam SExtractor lanes (dp2 4 x 8, gd1 wide-4 2 x 8; both skip finished catalogues; work/ dirs are rewritten per frame)
# The axis tests run on the ssh runner (ssh job 203; rerun ssh_jobs/done|failed/203_axt_corr_1110.sh after a full reboot -- resumable).
# Usage: bash resume_after_restart_1110.sh   (log logs/resume_1110.log)
G=/home/jupyter-kmckinnon/data_bootes/bp3m/ground_xycal; L=$G/logs/full_1108; C=/home/jupyter-kmckinnon/data_bootes/bp3m/cfht_sextractor
LOG=$G/logs/resume_1110.log; say(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
alive(){ [ -s "$1" ] && kill -0 $(cat "$1") 2>/dev/null; }
cd $G
if alive logs/run_full_1110.pid; then say "run_full_1110 alive ($(cat logs/run_full_1110.pid)): not restarted"
else nohup setsid bash ./run_full_1110.sh > logs/full_1110.out 2>&1 < /dev/null & sleep 20; say "run_full_1110 started ($(cat logs/run_full_1110.pid))"; fi
if alive logs/stageA_prio_1110.pid; then say "priority driver alive: not restarted"
else
  n=0
  for d in $L/*.claim_p_rubin.d $L/*.claim_p_mc.d $L/*.claim_p_ps1.d; do [ -e "$d" ] || continue
    f=$(basename $d); f=${f%%.claim_*}; k=${d##*.claim_}; k=${k%.d}
    case $k in p_rubin) m=stageA_rubin_p;; p_mc) m=stageA_megacam;; p_ps1) m=stageA_ps1_p;; esac
    if [ ! -e $L/$f.$m.ok ] && [ ! -e $L/$f.$m.failed_final ]; then rmdir $d; n=$((n+1)); say "  stale claim $f $k removed"; fi
  done
  nohup setsid bash ./run_stageA_priority_1110.sh > logs/stageA_prio_1110.out 2>&1 < /dev/null & sleep 15
  say "priority driver started ($(cat logs/stageA_prio_1110.pid)); $n stale claims removed; claim_sa dirs $(ls -d $L/*.claim_sa.d | wc -l)"
fi
if alive logs/vdcoeffs_1110.pid; then say "vdcoeffs alive: not restarted"
else nohup setsid bash ./run_vdcoeffs_1110.sh > logs/vdcoeffs_1110.out 2>&1 < /dev/null & sleep 3; say "vdcoeffs started ($(cat logs/vdcoeffs_1110.pid))"; fi
if alive $C/dp2/lanes.pid; then say "dp2 SExtractor lanes alive: not restarted"
else (cd $C/dp2 && nohup setsid bash ./run_lanes_dp2.sh 4 8 >> lanes.log 2>&1 < /dev/null &); sleep 3; say "dp2 lanes started ($(cat $C/dp2/lanes.pid))"; fi
if alive $C/gd1/coverage_wide4/w4_lanes.pid; then say "w4 SExtractor lanes alive: not restarted"
else (cd $C/gd1 && nohup setsid bash ./scripts/run_lanes_w4.sh 2 8 >> coverage_wide4/w4_lanes.log 2>&1 < /dev/null &); sleep 3; say "w4 lanes started ($(cat $C/gd1/coverage_wide4/w4_lanes.pid))"; fi
S=/home/jupyter-kmckinnon/data_bootes/bp3m/ssh_jobs
say "ssh runner: heartbeat $(cat $S/runner.heartbeat 2>/dev/null), running: $(ls $S/running | grep '\.sh$' | tr '\n' ' ')"
