#!/bin/bash
# GD-1 expansion (10-23): all public on-stream (|phi2|<0.9, phi1 -68..8) MegaCam r/i/g frames >= 30 s not yet on disk:
# legacy 2003-11, de Boer 2015-17 (16AC03), CFIS 2018-25; r/i first, g last.  4 streams, niced.  ~1746 frames, ~520 GB.
cd "$(dirname "$0")/.."; D=../scripts/download_cadc2.sh
split -n r/3 coverage/expansion_dl_order.txt coverage/exp_dl_part_
for p in coverage/exp_dl_part_*; do ( while read -r g e; do nice -n 10 $D data/$g $e; done < "$p" ) & done
wait; echo "EXPANSION DOWNLOAD DONE"
