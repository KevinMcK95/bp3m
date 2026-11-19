#!/bin/bash
# Calibrate every finished catalogue that has no astrom/<exp>.fits yet (NP parallel python processes).
cd "$(dirname "$0")/.."
NP=${1:-3}
ls out/*/*.cat.ldac 2>/dev/null | while read c; do e=$(basename $c .cat.ldac); [ -s astrom/$e.fits ] || echo "$c astrom/$e.fits"; done \
  | xargs -r -n 2 -P "$NP" nice -n 10 /home/jupyter-kmckinnon/.conda/envs/sextr_cfht/bin/python scripts/calib_frame.py 2>&1 | grep -v libtinfo
