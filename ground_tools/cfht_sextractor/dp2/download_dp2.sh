#!/bin/bash
# 11-06 (user: "download and process the MegaCam in the DP2 fields"): DP2 MegaCam frames (select_dp2_megacam.py -> dp2_dl_order.txt,
# 4,879 frames, priority order: broad bands, pilots, OCs, rest) -> data/<field>/<productID>.fits.fz.  Stream $1 of $2 (lines
# interleaved so every stream follows the priority order), niced; downloader = cfht_sextractor/scripts/download_cadc2.sh (resumable).
H=$(cd "$(dirname "$0")" && pwd); . "$H/../../common/paths.sh"   # H = this script's dir (code)
WD=$(gt_work_root cfht_sextractor/dp2) || exit $?; mkdir -p "$WD"; cd "$WD" || exit 1   # work dir $GROUND_WORK_ROOT/cfht_sextractor/dp2
S=${1:-0}; N=${2:-2}; D=$H/../scripts/download_cadc2.sh; echo $$ > dl_stream$S.pid
awk -v S="$S" -v N="$N" '(NR-1)%N==S' dp2_dl_order.txt | while read -r g e; do nice -n 10 $D data/$g $e; done
echo "DP2 MEGACAM STREAM $S DONE"
