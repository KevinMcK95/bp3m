#!/bin/bash
# Download the GD-1 test frames (frames_list.txt: "<group> <productID>") in 4 parallel streams.
cd "$(dirname "$0")/.."
D=../scripts/download_cadc.sh
split -n r/4 frames_list.txt /home/jupyter-kmckinnon/data_bootes/bp3m/cfht_sextractor/gd1/coverage/dl_part_
for p in coverage/dl_part_*; do
  ( while read -r g e; do $D data/$g $e; done < "$p" ) &
done
wait
echo "DOWNLOAD DONE"
