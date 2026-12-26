"""j37b (12-13, coordinator follow-ups on j37): from gates/g5_<gtag>_g1.csv and the error model:
 (1) held-out G1 pulls for L F062 per SCA x class x half x axis (training z^2 was 1.74), with each cell's flag / pool level;
 (2) held-out G1 pulls for exactly the 'pooled_empty' cells (no CAL rows; hierarchical centre), separately, vs all other cells by flag.
usage: j37b_cells.py <gtag> <errmodel version>   writes gates/g5_<gtag>_cellflags.csv (never overwrites)."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

RUN = Path(__file__).resolve().parent.parent


def main():
    gtag, ever = sys.argv[1], sys.argv[2]
    out = RUN / 'gates' / f'g5_{gtag}_cellflags.csv'
    if out.exists(): raise SystemExit(f'{out} exists (never overwrite)')
    em = json.load(open(RUN / 'gates' / f'errmodel_{ever}.json'))
    G = pd.read_csv(RUN / 'gates' / f'g5_{gtag}_g1.csv'); G = G[G.half != 'bin'].copy()
    G['key'] = 'WFI' + G.det.map('{:02d}'.format) + '|' + G.filt + '|' + G.set + '|' + G.rcls
    G['flag'] = [em['cells'][k][a]['flag'] for k, a in zip(G.key, G.axis)]
    G['pool'] = [em['cells'][k][a]['pool_level'] for k, a in zip(G.key, G.axis)]
    G['n_train'] = [em['cells'][k][a]['n'] for k, a in zip(G.key, G.axis)]
    G.to_csv(out, index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
    agg = dict(cells=('n', 'size'), rows=('n', 'sum'), mu=('mu', 'median'), sd=('sd', 'median'), rsd=('rsd', 'median'), z2=('z2', 'median'),
               z2_max=('z2', 'max'), frac_z2_gt_1p44=('z2', lambda v: float(np.mean(v > 1.44))))
    print('(2) held-out G1 by cell flag (all sets in this run), x and y together:')
    print(G.groupby(['set', 'flag']).agg(**agg).round(3).to_string())
    pe = G[G.flag == 'pooled_empty']
    print(f'\n(2) pooled_empty cells with held-out rows: {pe.key.nunique()} of {sum(1 for c in em["cells"].values() if c["x"]["flag"] == "pooled_empty")}; per cell:')
    if len(pe): print(pe.sort_values(['set', 'filt', 'det', 'rcls', 'half', 'axis'])[['set', 'filt', 'det', 'rcls', 'half', 'axis', 'pool', 'n', 'mu', 'sd', 'rsd', 'z2']].round(3).to_string(index=False))
    L = G[(G.set == 'L') & (G.filt == 'F062')]
    if len(L):
        print('\n(1) L F062 held-out per SCA x class x half x axis:')
        print(L.sort_values(['det', 'rcls', 'half', 'axis'])[['det', 'rcls', 'half', 'axis', 'flag', 'pool', 'n_train', 'n', 'mu', 'sd', 'rsd', 'z2']].round(3).to_string(index=False))
        print('\n(1) L F062 median per class x half:'); print(L.groupby(['rcls', 'half']).agg(**agg).round(3).to_string())


if __name__ == '__main__':
    main()
