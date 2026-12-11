"""j22b (12-11): e1var-style L TEST check for a camera built with e1_mode sixp (v3_1211b), against v3_1211a and OLD.
Rows: L TEST (bright cut), cells split L_E1 (BAM 0009) / L_E2 (BAM 0012); ladder aff+scaoff+scalin, fixed 0.01 px floor, Gaia 5-fold held out
(G.evaluate of j09g).  Models (fixed corrections):
  BEFORE6p  e1ref per-SCA 6p only (BAM 0009 rows)            BEFOREfull  full e1ref
  new       <tag> camera + e1ref 6p                          prev        <prev tag> camera + full e1ref (as built)
  prevA     <prev tag> camera + e1ref 6p (= j22 variant A)
  OLD       v0_1208g_cap, no e1ref (as gates)    OLDfull  + full e1ref (as j17d maps)    OLD6p  + e1ref 6p (BAM diff applied as in <tag>)
Error models: each joint camera its own CAL error model; OLD its own (as j09g).
usage: j22b_e1_check.py <out> <tag> <prev tag> [--bright_cut f] [--cell_target 2000]; writes gates/<out>_cells.csv; never overwrites."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jprep_v4 as jprep
import j09g_gates as G
from j08g_build import arg, log
RUN = Path(__file__).resolve().parent.parent
LAD = ['aff', 'scaoff', 'scalin']


def main():
    A = sys.argv; out, tag, ptag = A[1], A[2], A[3]
    G.FLOOR_PX = 0.01
    o = RUN / 'gates' / f'{out}_cells.csv'
    if o.exists(): raise SystemExit(f'{o} exists')
    cam = json.load(open(RUN / 'out' / f'{tag}.json')); pc = json.load(open(RUN / 'out' / f'{ptag}.json'))
    if cam['cfg'].get('e1_mode') != 'sixp': raise SystemExit(f'{tag}: e1_mode is not sixp')
    BC = json.load(open(arg(A, '--bright_cut')))['adopted'] if '--bright_cut' in A else None
    P = jprep.load(['L'], ['TEST'], cell_target=int(arg(A, '--cell_target', 2000)), log=log, bright_cut=BC, e1_mode='sixp')
    e1 = P['D']['is_e1']; P['X'] = P['X'].copy(); P['X']['set'] = np.where(e1, 'L_E1', 'L_E2')
    e6, ef = P['e1fix'], P['e1fix_full']
    cn, cp = G.camera_pred(cam, P), G.camera_pred(pc, P)
    vp = (P['Cd'][:, 0, 0] + P['Cd'][:, 1, 1]) / 2; det = P['X'].det.to_numpy(); mag = P['X'].mag.to_numpy()
    vn = G.model_var(G.errmodel(pd.read_parquet(RUN / 'out' / f'{tag}_rows.parquet')), det, P['filt'], mag, vp)
    vpv = G.model_var(G.errmodel(pd.read_parquet(RUN / 'out' / f'{ptag}_rows.parquet')), det, P['filt'], mag, vp)
    op, ok, kk, fl, _ = G.old_pred(P, 'v0_1208g_cap'); vo = np.where(ok, kk ** 2 * vp + fl ** 2, np.nan); okc = ok[:, None]
    runs = [('BEFORE6p', e6, vn, cam), ('BEFOREfull', ef, vn, cam), ('new', cn + e6, vn, cam), ('prev', cp + ef, vpv, pc), ('prevA', cp + e6, vpv, pc),
            ('OLD', np.where(okc, op, np.nan), vo, cam), ('OLDfull', np.where(okc, op + ef, np.nan), vo, cam), ('OLD6p', np.where(okc, op + e6, np.nan), vo, cam)]
    cells = []
    for k, fx, v, c in runs:
        G.evaluate(P, fx, LAD, v, k, cells, c['cfg']); log(f'gated {k}')
    pd.DataFrame(cells).to_csv(o, index=False); log(f'wrote {o}')


if __name__ == '__main__':
    main()
