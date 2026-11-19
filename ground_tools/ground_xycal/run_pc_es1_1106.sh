#!/bin/bash
# kmckinnon-specific, reference only: dated orchestration of kmckinnon's runs (his cgroup memory gates, BP3M_HOME, frozen
# src_c0c1eb7 snapshot / live checkout, ssh_jobs runner, live MegaCam lanes); paths are NOT made configurable.  Run the gxy
# steps directly instead (see ground_tools/HANDOFF_CODE_NOTES.md).
[ "$(id -un)" = jupyter-kmckinnon ] || { echo "$0: kmckinnon-specific, reference only (see header)" >&2; exit 1; }
# 11-06 16:35 (user: keep making progress): parameter posterior in the covariance (_pc) + PS1 seeing error model es1.  Gated on the Jupyter
# cgroup's anon memory < 30 GB (now 60 GB: Rubin extraction children 24 + 18 GB).  Steps: (1) held-out covariance validation PS1, without and
# with es1 (2 x 2 with the param term); (2) PS1 stage B CV with es1; (3) apply PS1 es1 + pc, SDSS pc; (4) repeat pairs on both, PS1 seeing
# refit on the es1_pc covariances (refitted floors); (5) relink the 5 pilot fields on the new arms.
cd ~/data_bootes/bp3m/ground_xycal; export PYTHONPATH=/bootes_raid6/users/kmckinnon/claude/bp3m; PY=~/.conda/envs/bp3m-test/bin/python
say(){ echo "[$(date '+%m-%d %H:%M:%S')] $*"; }; S=/sys/fs/cgroup/system.slice/jupyter-kmckinnon.service
gate(){ while [ $(( $(grep '^anon ' $S/memory.stat | cut -d' ' -f2) / 1073741824 )) -ge 30 ]; do sleep 300; done; say "gate passed (anon $(( $(grep '^anon ' $S/memory.stat | cut -d' ' -f2) / 1073741824 )) GB)"; }
F="Aquarius_II Aquarius_IV NGC_7099"; ES=$PWD/errscale/ps1_es1.json
gate; $PY -u gxy/validate_cov.py ps1 3 2 0 $F 2>&1 | grep -v 'GN it' > logs/validate_cov_ps1_h0.log; say "validate ps1 rc=${PIPESTATUS[0]}"
gate; GXY_ERRSCALE=$ES $PY -u gxy/validate_cov.py ps1 3 2 0 $F 2>&1 | grep -v 'GN it' > logs/validate_cov_ps1_es1_h0.log; say "validate ps1 es1 rc=${PIPESTATUS[0]}"
gate; GXY_ERRSCALE=$ES $PY -u gxy/stage_b.py ps1 3 2 $F > logs/stage_b_ps1_I3E2_es1.log 2>&1; say "stage B ps1 es1 rc=$?"
gate; GXY_ERRSCALE=$ES $PY -u gxy/apply_b.py ps1 3 2 $F 2>&1 | grep -v 'GN it' > logs/apply_ps1_es1_pc.log; say "apply ps1 es1 pc rc=${PIPESTATUS[0]}"
$PY -u gxy/apply_b.py sdss_k1 3 2 Aquarius_II Aquarius_IV NGC_6981 COSMOS_field 2>&1 | grep -v 'GN it' > logs/apply_sdss_k1_pc.log; say "apply sdss pc rc=${PIPESTATUS[0]}"
AP=I3E2_A10_S300_ps1_es1_pc; AS=I3E2_A10_S300_pc
$PY -u gxy/repeat_pairs.py ps1 $AP $F > logs/repeat_pairs_ps1_es1_pc.log 2>&1; $PY -u gxy/repeat_pairs.py sdss_k1 $AS Aquarius_IV > logs/repeat_pairs_sdss_pc.log 2>&1; say "repeat pairs done"
FL=$($PY -c "
import numpy as np, json; p='fields/ps1/_pool/apply_$AP'
print(json.dumps({b: float(np.sqrt(np.load(f'{p}/model_{b}.npz', allow_pickle=True)['floor2'])) for b in 'grizy'}))"); say "floors ps1 es1_pc $FL"
$PY -u gxy/errscale_explore.py ps1 $AP "$FL" $F 2>&1 | grep -v -i warning > logs/errscale_explore_ps1_es1_pc.log; $PY -u gxy/errscale_seeing.py ps1 $AP "$FL" > logs/errscale_seeing_ps1_es1_pc.log 2>&1; say "seeing refit done"
for f in Aquarius_II Aquarius_IV NGC_6981 COSMOS_field NGC_7099; do GXY_LINK_ARMS=ps1=$AP,sdss_k1=$AS $PY -u gxy/link_xs.py $f > logs/link_pc_$f.log 2>&1; say "link $f rc=$?"; done
say "PC ES1 DONE"
