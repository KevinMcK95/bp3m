#!/bin/bash
# 11-05: COSMOS MegaCam validation subset (coverage/cosmos_frames.csv: 888 frames, 2 per night x band, ~260 GB) -> data/<role>/.
# One stream (the GD-1 w4 download runs 3), niced.  Downloader = cfht_sextractor/scripts/download_cadc2.sh.
cd "$(dirname "$0")/.."; D=../scripts/download_cadc2.sh; echo $$ > coverage/cosmos_download.pid
while read -r g e; do nice -n 10 $D data/$g $e; done < coverage/cosmos_dl_order.txt
echo "COSMOS DOWNLOAD DONE"
