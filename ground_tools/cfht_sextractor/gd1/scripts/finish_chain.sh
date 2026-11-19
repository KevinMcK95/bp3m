#!/bin/bash
# After all lanes and the Gaia fetch finish: (re)calibrate every frame, build the master catalogue, validate PMs,
# run the GD-1 test for three distance moduli. Log to coverage/chain.log.
cd "$(dirname "$0")/.."
PY=/home/jupyter-kmckinnon/.conda/envs/sextr_cfht/bin/python
until grep -q "ALL LANES DONE" coverage/process.log && grep -aq "GAIA DONE" coverage/gaia_fetch.log; do sleep 60; done
scripts/fetch_all_gaia.sh >> coverage/gaia_fetch.log 2>&1      # fill any box that failed
echo "$(date '+%F %T') chain start; gaia boxes: $(ls gaia | wc -l)"
find astrom -name "*.fits" -delete; find astrom -name "*.qa.csv" -delete
scripts/calib_all.sh 4
echo "$(date '+%F %T') calibrated $(ls astrom/*.fits | wc -l) frames"
nice $PY scripts/build_catalog.py 2>&1 | grep -v libtinfo
nice $PY scripts/validate_pm.py 2>&1 | grep -v libtinfo
for dm in 14.5 14.3 14.7; do nice $PY scripts/gd1_test.py $dm 2>&1 | grep -v libtinfo; done
echo "$(date '+%F %T') CHAIN DONE"
