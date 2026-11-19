#!/bin/bash
# Download the GD-1 test frames (frames_list.txt: "<group> <productID>") in 4 parallel streams.
SD=$(cd "$(dirname "$0")" && pwd); . "$SD/../../../common/paths.sh"   # SD = gd1/scripts of this checkout (code)
GW=$(gt_work_root cfht_sextractor/gd1) || exit $?; mkdir -p "$GW"; cd "$GW" || exit 1   # GD-1 work dir $GROUND_WORK_ROOT/cfht_sextractor/gd1
D=$SD/../../scripts/download_cadc.sh
split -n r/4 frames_list.txt coverage/dl_part_
for p in coverage/dl_part_*; do
  ( while read -r g e; do $D data/$g $e; done < "$p" ) &
done
wait
echo "DOWNLOAD DONE"
