#!/bin/bash
# After all lanes and the Gaia fetch finish: (re)calibrate every frame, build the master catalogue, validate PMs,
# run the GD-1 test for three distance moduli. Log to coverage/chain.log.
SD=$(cd "$(dirname "$0")" && pwd); . "$SD/../../../common/paths.sh"   # SD = gd1/scripts of this checkout (code)
GW=$(gt_work_root cfht_sextractor/gd1) || exit $?; mkdir -p "$GW"; cd "$GW" || exit 1   # GD-1 work dir $GROUND_WORK_ROOT/cfht_sextractor/gd1
gt_sextr_path                      # sex / psfex / python of the SExtractor env from $SEXTR_BIN (default $CONDA_PREFIX/bin)
PY=${SEXTR_PY:-python}
until grep -q "ALL LANES DONE" coverage/process.log && grep -aq "GAIA DONE" coverage/gaia_fetch.log; do sleep 60; done
$SD/fetch_all_gaia.sh >> coverage/gaia_fetch.log 2>&1      # fill any box that failed
echo "$(date '+%F %T') chain start; gaia boxes: $(ls gaia | wc -l)"
find astrom -name "*.fits" -delete; find astrom -name "*.qa.csv" -delete
$SD/calib_all.sh 4
echo "$(date '+%F %T') calibrated $(ls astrom/*.fits | wc -l) frames"
nice $PY $SD/build_catalog.py 2>&1 | grep -v libtinfo
nice $PY $SD/validate_pm.py 2>&1 | grep -v libtinfo
for dm in 14.5 14.3 14.7; do nice $PY $SD/gd1_test.py $dm 2>&1 | grep -v libtinfo; done
echo "$(date '+%F %T') CHAIN DONE"
