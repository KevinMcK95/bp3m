#!/bin/bash
# A/B test: PSFEx auto (super-resolved) sampling instead of native pixels, on the And XIV i pair (0.44" seeing).
cd "$(dirname "$0")/.."
export PATH=/home/jupyter-kmckinnon/.conda/envs/sextr_cfht/bin:$PATH
for e in 1235325p 1235326p; do
  PSF_SAMPLING=0 nice -n 10 scripts/run_frame.sh data/AndXIV_PAndAS2010/$e.fits.fz out_samp0/AndXIV_PAndAS2010 6 > /dev/null 2>&1
  echo "$(date '+%F %T') $e $(grep TIMING out_samp0/AndXIV_PAndAS2010/$e.log)"
done
