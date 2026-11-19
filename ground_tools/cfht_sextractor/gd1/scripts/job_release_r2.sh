#!/bin/bash
# MEM_GB=16
# 11-17 (user) GD-1 release r2: PM-only catalogue from the joint solve B1r3 + CFHT g/i photometry + production selection (make_release_r2.py)
G=/home/jupyter-kmckinnon/data_bootes/bp3m/cfht_sextractor/gd1; PY=/home/jupyter-kmckinnon/.conda/envs/bp3m-test/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd $G/scripts && /usr/bin/time -v $PY -u make_release_r2.py r2 > $G/release/make_release_r2.log 2> $G/release/make_release_r2.time; rc=$?
echo "[$(date '+%m-%d %H:%M:%S')] GD-1 release r2 rc=$rc peak $(grep 'Maximum resident' $G/release/make_release_r2.time | awk '{print $6/1e6" GB"}')"; exit $rc
