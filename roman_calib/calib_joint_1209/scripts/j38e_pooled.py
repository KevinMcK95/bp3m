"""j38e (12-13, coordinator follow-up (3); read-only): held-out (TEST) G1 pulls by error-model cell flag for the j38 dump (model with the
hierarchical predictive variance for 'pooled' / 'pooled_empty' cells, j36c), per set x flag and per pooled cell (>= 20 rows) x half x axis.
z = e / sqrt(V (1 - lev)).  usage: j38e_pooled.py <dump tag> <errmodel> <out tag>   writes gates/g38_<out>_pooled.csv."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

RUN = Path(__file__).resolve().parent.parent


def main():
    dt, ever, ot = sys.argv[1:4]
    out = RUN / 'gates' / f'g38_{ot}_pooled.csv'
    if out.exists(): raise SystemExit(f'{out} exists (never overwrite)')
    em = json.load(open(RUN / 'gates' / f'errmodel_{ever}.json'))
    rows = []
    for S in ('L', 'M', 'Qv'):
        T = pd.read_parquet(RUN / 'gates' / f'rows38_{dt}_{S}_TEST.parquet'); T = T[T.use]
        lev = np.clip(np.nan_to_num(T.lev.to_numpy()), 0, 0.95)
        T['zx'] = T.ex / np.sqrt(T.Vx * (1 - lev)); T['zy'] = T.ey / np.sqrt(T.Vy * (1 - lev)); T['half'] = np.where(T.faint, 'faint', 'bright')
        for (f, d, c, hf), t in T.groupby(['filt', 'det', 'rcls', 'half']):
            if len(t) < 20: continue
            key = f'WFI{int(d):02d}|{f}|{S}|{c}'
            for ax in 'xy':
                v = t[f'z{ax}'].to_numpy(); md = np.median(v); fl = em['cells'][key][ax]
                rows.append(dict(set=S, filt=f, det=int(d), rcls=c, half=hf, axis=ax, flag=fl['flag'], pool=fl['pool_level'], n=len(t), mu=float(v.mean()), sd=float(v.std()),
                                 rsd=float(1.4826 * np.median(np.abs(v - md))), z2=float(np.median(v * v) / 0.45494)))
    R = pd.DataFrame(rows); R.to_csv(out, index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)
    print('held-out G1 by flag, per set (median over cells x halves x axes):')
    print(R.groupby(['set', 'flag']).agg(cells=('n', 'size'), rows=('n', 'sum'), mu=('mu', 'median'), sd=('sd', 'median'), rsd=('rsd', 'median'), z2=('z2', 'median')).round(3).to_string())
    print('\nper pool level (pooled / pooled_empty):'); P = R[R.flag.str.startswith('pooled')]
    print(P.groupby(['set', 'flag', 'pool', 'half']).agg(cells=('n', 'size'), rows=('n', 'sum'), rsd=('rsd', 'median'), z2=('z2', 'median')).round(3).to_string())


if __name__ == '__main__':
    main()
