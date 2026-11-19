"""11-02 late: resumable driver of the v4 (5D Gaia propagation) full-area PS1 calibration for the ssh chain 187_gd1_v4_chain.sh.
Same stages / code as run_ps1_full.py (whose chunk scheduler is imported) + calib_ps1_full.py; every stage skips completed outputs:
index (universe.json; all 2,546 tiles now on disk -> 0132.00_+14.50 and 0147.00_+31.50 included), plan (plan.parquet, -2 = 2-deg
grid), cv chunks (cv_chunkNN.parquet), cvagg ONE model per process, sequentially (part files cvagg_parts/<model>_scores.csv; peak ~10.5
GB each), cvmerge, apply chunks (apply_chunkNN.json), errors (validation.csv + heldout_residuals.parquet), write (marker write.done;
a partial OUT from an interrupted write is removed first -- it is this run's own output), season (season_model.json).
Env PS1F_RUN / PS1F_OUT (must be v4 dirs), PS1F_BUDGET_GB / PS1F_MAXJ (scheduler).  Usage: run_ps1_full_v4.py"""
import os, sys, json, shutil, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import run_ps1_full as R
F = R.F; RUN, OUT = F.RUN, F.OUT; log = F.log
if '_v4' not in RUN.name or '_v4' not in OUT.name: raise SystemExit(f'run_ps1_full_v4: RUN {RUN} / OUT {OUT} are not v4 dirs')
if not (RUN / 'universe.json').exists(): R.run1(['index']); log('index done')
u = json.load(open(RUN / 'universe.json')); log(f"universe: {u['tiles']} tiles, missing {u['missing']}")
if u['missing']: raise SystemExit(f"PS1 tiles missing: {u['missing']} (no fallback)")
if not (RUN / 'plan.parquet').exists(): R.run1(['plan', '-2'])
P = pd.read_parquet(RUN / 'plan.parquet')
loads = {int(k): len(F.load_set(set(P[P.chunk == k].frameID))[0]) for k in sorted(P.chunk.unique())}
json.dump(loads, open(RUN / 'chunk_loads.json', 'w'))
log(f'{len(loads)} chunks; tiles loaded median {int(np.median(list(loads.values())))} max {max(loads.values())}; budget {R.BUDGET_GB} GB, {R.GB_PER_TILE} GB/tile, <= {R.MAXJ} jobs')
R.chunked('cv', loads)
import calib_ps1 as CP
for k in CP.MODELS:
    if not (RUN / 'cvagg_parts' / f'{k}_scores.csv').exists(): R.run1(['cvagg', k]); log(f'cvagg {k} done')
if not (RUN / 'weights.json').exists(): raise SystemExit('weights.json missing after cvagg')
R.run1(['cvmerge']); log('cvmerge done')
R.chunked('apply', loads)
if not ((RUN / 'validation.csv').exists() and (RUN / 'heldout_residuals.parquet').exists() and (RUN / 'apply_summary.csv').exists()):
    R.run1(['errors']); log('errors done')
if not (RUN / 'write.done').exists():
    if OUT.exists(): shutil.rmtree(OUT); log(f'removed partial {OUT}')
    R.run1(['write']); (RUN / 'write.done').write_text('ok\n'); log('write done')
if not (RUN / 'season_model.json').exists(): R.run1(['season']); log('season done')
log('PS1 FULL V4 CHAIN DONE')
