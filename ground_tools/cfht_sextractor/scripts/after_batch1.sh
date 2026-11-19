#!/bin/bash
# wait for batch 1 to finish, then process the W3 frames
cd "$(dirname "$0")/.."
until grep -q DONE batch1.log; do sleep 30; done
scripts/run_batch.sh batch2.txt 12
