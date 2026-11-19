#!/bin/bash
# Poll CADC argus TAP every 15 min (up to 12 h); when a trivial query succeeds, run query_gd1_allfilt.py (per-strip cache).
SD=$(cd "$(dirname "$0")" && pwd); . "$SD/../../../common/paths.sh"   # SD = gd1/scripts of this checkout (code)
GW=$(gt_work_root cfht_sextractor/gd1) || exit $?; mkdir -p "$GW"; cd "$GW" || exit 1   # GD-1 work dir $GROUND_WORK_ROOT/cfht_sextractor/gd1
PY=${BP3M_PY:-python}
for i in $(seq 1 48); do
  if timeout 120 $PY -c "import pyvo; pyvo.dal.TAPService('https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus').search(\"SELECT TOP 1 o.observationID FROM caom2.Observation o WHERE o.collection='CFHT'\")" > /dev/null 2>&1; then
    echo "$(date '+%H:%M:%S') argus up -> running the all-filter query"; $PY $SD/query_gd1_allfilt.py; echo "$(date '+%H:%M:%S') ALLFILT QUERY rc=$?"; exit 0; fi
  echo "$(date '+%H:%M:%S') argus still unavailable (try $i)"; sleep 900
done; echo "ALLFILT QUERY GAVE UP after 12 h"
