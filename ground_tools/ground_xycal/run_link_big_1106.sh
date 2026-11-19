#!/bin/bash
# 11-06 13:00: link step of run_big_pilots_1106.sh failed (NameError in link_xs.objects, fixed); rerun the links on the big-table products.
cd ~/data_bootes/bp3m/ground_xycal; export PYTHONPATH=/bootes_raid6/users/kmckinnon/claude/bp3m; PY=~/.conda/envs/bp3m-test/bin/python
for f in Aquarius_II Aquarius_IV NGC_6981 COSMOS_field NGC_7099; do $PY -u gxy/link_xs.py $f > logs/link_big_$f.log 2>&1; echo "[$(date '+%m-%d %H:%M:%S')] $f rc=$?"; done
echo "[$(date '+%m-%d %H:%M:%S')] LINKS DONE"
