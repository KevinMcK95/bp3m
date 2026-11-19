#!/bin/bash
# GD-1 +-4 deg / ends extension (user 11-05: "+/-4 degrees around the stream track for the entirety of its length with CFHT data"
# + "~5 degrees past the ends of the track in either direction"): every public g/r/i MegaCam frame >= 30 s not on disk with centre
# |phi2| < 4 over -70 < phi1 < 10 or |phi2| < 5 over -105 < phi1 <= -70 and 10 <= phi1 < 25 (coverage_wide4/w4_frames.csv:
# 4,916 frames, ~1.4 TB; v2 11-05: |phi2 - track| < 4 deg about the Jarvis+2026 track, 5 deg past its end nodes: 4,920 frames).  Kept apart in data_w4/<role>/ (roles by epoch: legacy < 2012 <= deboer < 2017 <= cfis) so nothing reading
# data/ changes.  Core r, i first, then the ends, g last.  3 streams, niced.
SD=$(cd "$(dirname "$0")" && pwd); . "$SD/../../../common/paths.sh"   # SD = gd1/scripts of this checkout (code)
GW=$(gt_work_root cfht_sextractor/gd1) || exit $?; mkdir -p "$GW"; cd "$GW" || exit 1   # GD-1 work dir $GROUND_WORK_ROOT/cfht_sextractor/gd1
D=$SD/../../scripts/download_cadc2.sh; echo $$ > coverage_wide4/w4_download.pid
split -n r/3 coverage_wide4/w4_dl_order.txt coverage_wide4/w4_dl_part_
for p in coverage_wide4/w4_dl_part_*; do ( while read -r g e; do nice -n 10 $D data_w4/$g $e; done < "$p" ) & done
wait; echo "W4 DOWNLOAD DONE"
