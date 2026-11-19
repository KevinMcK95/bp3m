"""11-02: full-area PS1 calibration chain (calib_ps1_full.py): plan -> cv chunks -> cvagg -> apply chunks -> errors -> write -> season.
Chunk stages run in parallel under a memory budget (estimate GB_PER_TILE x tiles loaded; budget BUDGET_GB, at most MAXJ at once),
largest chunks first.  A failed chunk is a hard failure of the stage (no partial outputs are used: cvagg / errors refuse to run).
Usage: run_ps1_full.py STEP_DEG  (env PS1F_RUN / PS1F_OUT as calib_ps1_full.py).  Logs: RUN/logs/<stage>_<chunk>.log."""
import os, sys, time, json, subprocess, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import calib_ps1_full as F
PY = sys.executable; HERE = Path(__file__).parent; RUN = F.RUN; LOG = RUN / 'logs'; LOG.mkdir(exist_ok=True)
GB_PER_TILE = float(os.environ.get('PS1F_GB_PER_TILE', '0.085')); BUDGET_GB = float(os.environ.get('PS1F_BUDGET_GB', '20')); MAXJ = int(os.environ.get('PS1F_MAXJ', '3'))
log = F.log

def run1(args):
    r = subprocess.run([PY, '-u', str(HERE / 'calib_ps1_full.py')] + args, stdout=open(LOG / f'{"_".join(args)}.log', 'w'), stderr=subprocess.STDOUT)
    if r.returncode: raise SystemExit(f'stage {args} failed rc={r.returncode}; see {LOG}')

def chunked(stage, loads):
    mark = {'cv': lambda k: RUN / f'cv_chunk{k:02d}.parquet', 'apply': lambda k: RUN / f'apply_chunk{k:02d}.json'}[stage]   # written last by the stage
    todo = sorted((k for k in loads if not mark(k).exists()), key=lambda k: -loads[k]); run = {}; done = len(loads) - len(todo); t0 = time.time()
    if done: log(f'{stage}: resuming, {done} chunks already done')
    while todo or run:
        for k, (p, gb) in list(run.items()):
            rc = p.poll()
            if rc is None: continue
            del run[k]; done += 1
            if rc: raise SystemExit(f'{stage} chunk {k} failed rc={rc}; see {LOG}/{stage}_{k}.log')
            log(f'{stage} {done}/{len(loads)} chunks done (chunk {k}, {loads[k]} tiles; {time.time() - t0:.0f}s)')
        used = sum(gb for _, gb in run.values())
        for k in list(todo):
            gb = loads[k] * GB_PER_TILE
            if len(run) < MAXJ and (used + gb <= BUDGET_GB or not run):
                p = subprocess.Popen([PY, '-u', str(HERE / 'calib_ps1_full.py'), stage, str(k)], stdout=open(LOG / f'{stage}_{k}.log', 'w'), stderr=subprocess.STDOUT)
                run[k] = (p, gb); used += gb; todo.remove(k)
        time.sleep(5)

if __name__ == '__main__':
    step = float(sys.argv[1])
    run1(['plan', str(-int(step))])
    P = pd.read_parquet(RUN / 'plan.parquet')
    loads = {int(k): len(F.load_set(set(P[P.chunk == k].frameID))[0]) for k in sorted(P.chunk.unique())}
    json.dump(loads, open(RUN / 'chunk_loads.json', 'w'))
    log(f'{len(loads)} chunks; tiles loaded median {int(np.median(list(loads.values())))} max {max(loads.values())}; budget {BUDGET_GB} GB, '
        f'{GB_PER_TILE} GB/tile, <= {MAXJ} jobs')
    if not (RUN / 'weights.json').exists():
        chunked('cv', loads); run1(['cvagg']); log('cvagg done')
    chunked('apply', loads); run1(['errors']); log('errors done'); run1(['write']); log('write done'); run1(['season']); log('season done')
    log('PS1 FULL CHAIN DONE')
