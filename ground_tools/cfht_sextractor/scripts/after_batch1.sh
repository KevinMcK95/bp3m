#!/bin/bash
# wait for batch 1 to finish, then process the W3 frames
S=$(cd "$(dirname "$0")" && pwd); . "$S/../../common/paths.sh"   # S = this scripts/ dir (code)
WD=$(gt_work_root cfht_sextractor) || exit $?; mkdir -p "$WD"; cd "$WD" || exit 1   # data/, out/ under $GROUND_WORK_ROOT/cfht_sextractor
until grep -q DONE batch1.log; do sleep 30; done
"$S/run_batch.sh" batch2.txt 12
