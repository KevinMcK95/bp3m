#!/bin/bash
# Gaia DR3 boxes (half-width 1.1 deg) around every legacy pointing of the GD-1 test region (3 tries each).
cd "$(dirname "$0")/.."
tail -n +2 coverage/legacy_pointings_region.csv | while IFS=, read -r key ra dec rest; do
  for t in 1 2 3; do
    [ -s "gaia/p$key.csv" ] && break
    /home/jupyter-kmckinnon/.conda/envs/sextr_cfht/bin/python -I scripts/fetch_gaia.py "p$key" "$ra" "$dec" 1.1 2>&1 | grep -vE "libtinfo|INFO|archive|release|^$" | tail -1
    sleep 5
  done
done
echo GAIA DONE
