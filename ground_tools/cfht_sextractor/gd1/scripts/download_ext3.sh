#!/bin/bash
# GD-1 +-3 deg extension (user 10-24): every public g/r/i MegaCam frame >= 30 s with centre |phi2| < 3 over -38.5 < phi1 < 2.5
# (spur + cocoon incl. its possible extension) not already on disk: CFIS r 2018-25, legacy 2003-10, other programmes
# (07AC23 2007 r, 13AF05 2013 r, ...).  Spur-region frames first, then r/i, g last.  3 streams, niced.
SD=$(cd "$(dirname "$0")" && pwd); . "$SD/../../../common/paths.sh"   # SD = gd1/scripts of this checkout (code)
GW=$(gt_work_root cfht_sextractor/gd1) || exit $?; mkdir -p "$GW"; cd "$GW" || exit 1   # GD-1 work dir $GROUND_WORK_ROOT/cfht_sextractor/gd1
D=$SD/../../scripts/download_cadc2.sh
split -n r/3 coverage/ext3_dl_order.txt coverage/ext3_dl_part_
for p in coverage/ext3_dl_part_*; do ( while read -r g e; do nice -n 10 $D data/$g $e; done < "$p" ) & done
wait; echo "EXT3 DOWNLOAD DONE"
