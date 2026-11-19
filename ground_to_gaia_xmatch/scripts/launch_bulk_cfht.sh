#!/bin/bash
# Launch N detached bulk workers over the CFHT/UNIONS archive.
#
#   FIELD_ROOT=<your field root> bash launch_bulk_cfht.sh [n_workers]      # default 4
#
# Notes on the launch mechanism, learned the hard way:
#   * `conda run` CAPTURES stdout by default and only emits it on exit, so a
#     long-running worker's log stays empty.  --no-capture-output is required.
#   * PYTHONPATH rather than `cd`: a `cd` here was silently killing the script.
#   * setsid + </dev/null fully detaches, so the workers outlive the shell (and
#     any agent-tool timeout) and keep running until the archive is done.
#
# Partitioning is deterministic (index %% n_workers), so workers never collide.
# Resume is automatic via .complete sentinels — safe to re-run this script at
# any time to restart dead workers.
set -u

# REPO: the checkout this script lives in (override with env REPO).  FIELD_ROOT: REQUIRED env var, the CFHT field root
# that every worker WRITES into (xmatch/, align/, bulk_logs/); e.g. $GROUND_WORK_ROOT/UNIONS_g2g with read-only links to
# the UNIONS inputs.  BP3M_ENV: conda env name (default bp3m-test).
REPO=${REPO:-$(readlink -f "$(dirname "$(readlink -f "$0")")/../..")}
FIELD_ROOT=${FIELD_ROOT:?set FIELD_ROOT to your own CFHT field root (it is written to)}
. "$REPO/ground_tools/common/paths.sh"
gt_guard_output "$FIELD_ROOT"
BP3M_ENV=${BP3M_ENV:-bp3m-test}
LOGDIR="$FIELD_ROOT/bulk_logs"
NW=${1:-4}

mkdir -p "$LOGDIR"

for i in $(seq 0 $((NW - 1))); do
    LOG="$LOGDIR/worker_$(printf '%03d' "$i").log"
    PYTHONPATH="$REPO" setsid nohup conda run --no-capture-output -n "$BP3M_ENV" \
        python -u -m ground_to_gaia_xmatch.scripts.run_bulk \
        --instrument cfht --field-root "$FIELD_ROOT" \
        --n-workers "$NW" --worker-id "$i" --no-plots \
        >> "$LOG" 2>&1 < /dev/null &
    disown
    echo "worker $i -> $LOG"
done
