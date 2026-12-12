"""j26 (12-11, read-only): per-SCA x filter summary of gate cells (gates/<gtag>_cells.csv): Gaia-class RSD per axis at 16 <= mag < 20
(n-weighted quadrature over 1-mag bins) for new / prev / OLD at the full ladder, and pulls per SCA x filter x mag bin x axis.
usage: j26_gate_summary.py <gtag> [<gtag> ...]  -> gates/summary_<gtag>_sca.csv, gates/summary_<gtag>_pulls.csv (never overwrite)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
RUN = Path(__file__).resolve().parent.parent
for g in sys.argv[1:]:
    o1, o2 = RUN / 'gates' / f'summary_{g}_sca.csv', RUN / 'gates' / f'summary_{g}_pulls.csv'
    if o1.exists() or o2.exists(): raise SystemExit(f'{o1} exists')
    T = pd.read_csv(RUN / 'gates' / f'{g}_cells.csv')
    lad = [m for m in T.model.unique() if m.endswith('[aff,scaoff,scalin]')]
    G = T[T.model.isin(lad) & (T.cls == 'gaia') & (T.mbin >= 16) & (T.mbin < 20)].copy()
    keys = ['model', 'det', 'filt'] + (['ccls'] if 'ccls' in T else [])
    agg = G.assign(wx=G.n * G.rsd_x ** 2, wy=G.n * G.rsd_y ** 2).groupby(keys)[['n', 'wx', 'wy']].sum()
    agg['rsd_x'] = np.sqrt(agg.wx / agg.n); agg['rsd_y'] = np.sqrt(agg.wy / agg.n)
    W = agg[['n', 'rsd_x', 'rsd_y']].reset_index()
    W['model'] = W.model.str.replace(r'\[.*', '', regex=True).str.replace(r'_.*', '', regex=True)   # new / prev / old
    P = W.pivot_table(index=[k for k in keys if k != 'model'], columns='model', values=['rsd_x', 'rsd_y', 'n'])
    P.columns = [f'{a}_{b}' for a, b in P.columns]; P = P.reset_index(); P.to_csv(o1, index=False)
    Q = T[T.model == 'new[aff,scaoff,scalin]'][[c for c in ['cls', 'ccls', 'det', 'filt', 'mbin', 'n', 'pull_mu_x', 'pull_sd_x', 'pull_mu_y', 'pull_sd_y', 'pull_rsd_x', 'pull_rsd_y'] if c in T]]
    Q.to_csv(o2, index=False)
    print(f'== {g}: Gaia 16<=m<20, ladder aff,scaoff,scalin; per filter median over SCAs [mas], n SCAs new<prev / new<old')
    for f, S in P.groupby('filt'):
        line = [f'{f} nSCA {len(S):2d}']
        for ax in 'xy':
            line.append(f'{ax}: new {S[f"rsd_{ax}_new"].median():.3f} prev {S[f"rsd_{ax}_prev"].median():.3f} old {S[f"rsd_{ax}_old"].median():.3f} '
                        f'(new<prev {(S[f"rsd_{ax}_new"] < S[f"rsd_{ax}_prev"]).sum()}, new<old {(S[f"rsd_{ax}_new"] < S[f"rsd_{ax}_old"]).sum()})')
        print('  ' + ' | '.join(line))
    qs = Q[Q.cls == 'self']
    print(f'  pulls (new, self, all SCA x filter x mbin cells; distribution over cells): mu_x med {qs.pull_mu_x.median():+.3f} sd_x med {qs.pull_sd_x.median():.3f} '
          f'(5-95% {qs.pull_sd_x.quantile(.05):.2f}..{qs.pull_sd_x.quantile(.95):.2f}); mu_y med {qs.pull_mu_y.median():+.3f} sd_y med {qs.pull_sd_y.median():.3f} '
          f'(5-95% {qs.pull_sd_y.quantile(.05):.2f}..{qs.pull_sd_y.quantile(.95):.2f})')
