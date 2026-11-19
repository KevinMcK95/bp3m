#!/bin/bash
# kmckinnon-specific, reference only: dated orchestration of kmckinnon's runs (his cgroup memory gates, BP3M_HOME, frozen
# src_c0c1eb7 snapshot / live checkout, ssh_jobs runner, live MegaCam lanes); paths are NOT made configurable.  Run the gxy
# steps directly instead (see ground_tools/HANDOFF_CODE_NOTES.md).
[ "$(id -un)" = jupyter-kmckinnon ] || { echo "$0: kmckinnon-specific, reference only (see header)" >&2; exit 1; }
# 11-06 15:45: PS1 pixel-error model es1 (repeat pairs: xErr, yErr *= exp(a_b + b_b ln seeing), errscale/ps1_es1.json).  Waits until the
# Jupyter cgroup's anon memory < 38 GB (pooled PS1 stage B), then: stage B CV + apply with es1 (arm suffix _ps1_es1), repeat pairs, and the
# seeing-model refit on the es1 covariances (residual k should be ~1 / b ~0 if es1 is self-consistent with the refitted floors).
cd ~/data_bootes/bp3m/ground_xycal; export PYTHONPATH=/bootes_raid6/users/kmckinnon/claude/bp3m; PY=~/.conda/envs/bp3m-test/bin/python
say(){ echo "[$(date '+%m-%d %H:%M:%S')] $*"; }; S=/sys/fs/cgroup/system.slice/jupyter-kmckinnon.service
while [ $(( $(grep '^anon ' $S/memory.stat | cut -d' ' -f2) / 1073741824 )) -ge 38 ]; do sleep 300; done
say "memory gate passed (anon $(( $(grep '^anon ' $S/memory.stat | cut -d' ' -f2) / 1073741824 )) GB)"
export GXY_ERRSCALE=$PWD/errscale/ps1_es1.json; F="Aquarius_II Aquarius_IV NGC_7099"
$PY -u gxy/stage_b.py ps1 3 2 $F > logs/stage_b_ps1_I3E2_es1.log 2>&1; say "stage B rc=$?"
$PY -u gxy/apply_b.py ps1 3 2 $F 2>&1 | grep -v 'GN it' > logs/apply_ps1_es1.log; say "apply rc=${PIPESTATUS[0]}"
unset GXY_ERRSCALE; A=I3E2_A10_S300_ps1_es1
$PY -u gxy/repeat_pairs.py ps1 $A $F > logs/repeat_pairs_ps1_es1.log 2>&1; say "repeat pairs rc=$?"
FL=$($PY -c "
import numpy as np, json; p='fields/ps1/_pool/apply_$A'
print(json.dumps({b: float(np.sqrt(np.load(f'{p}/model_{b}.npz', allow_pickle=True)['floor2'])) for b in 'grizy'}))")
say "floors es1 $FL"
$PY -u gxy/errscale_explore.py ps1 $A "$FL" $F 2>&1 | grep -v -i 'warning' > logs/errscale_explore_ps1_es1.log; say "explore rc=$?"
$PY -u gxy/errscale_seeing.py ps1 $A "$FL" 2>&1 > logs/errscale_seeing_ps1_es1.log; say "seeing refit rc=$?"
say "ES1 DONE"
