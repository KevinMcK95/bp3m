"""j35e (12-12, read-only; was run inline, saved as a file 12-12): magnitude profile h(m) of the exposure-coherent offset.  Direction u_e and
amplitude a_e = |faint - bright| per exposure from ODD SCAs; residuals of EVEN SCAs projected on u_e, minus the per exposure x SCA mean, binned
in m_read1 (0.25 mag) and AB mag (0.5 mag); averaged over exposures with weights a_e -> h(m) per mas of held-out faint-bright offset (no
sign-selection bias); and the reverse split.  usage: j35e_loading.py [suffix] -> gates/faintoff_1212_loading<suffix>.csv, figs/faintoff_1212_loading<suffix>.png"""
import sys
from pathlib import Path
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
RUN = Path(__file__).resolve().parent.parent; suf = sys.argv[1] if len(sys.argv) > 1 else ''
oc, of = RUN / 'gates' / f'faintoff_1212_loading{suf}.csv', RUN / 'figs' / f'faintoff_1212_loading{suf}.png'
for p in (oc, of):
    if p.exists(): raise SystemExit(f'{p} exists')
R = pd.read_parquet(RUN / 'gates' / 'errstats_1212_rows.parquet', columns=['set', 'det', 'filt', 'dataset', 'mag', 'm_read1', 'rpx', 'rpy'])
R = R[R.set.isin(['Qv', 'M'])].copy(); R['expo'] = R.dataset.str.replace(r'_wfi\d\d', '', regex=True)
R['rx'], R['ry'] = R.rpx * 110, R.rpy * 110; R['faint'] = R.mag > R.groupby(['set', 'filt', 'det']).mag.transform('median')
res = []
for par in (0, 1):
    tr = R[R.det % 2 == par]; te = R[R.det % 2 != par].copy()
    D = tr.groupby(['set', 'filt', 'expo', 'faint'])[['rx', 'ry']].mean().unstack('faint')
    dx = D[('rx', True)] - D[('rx', False)]; dy = D[('ry', True)] - D[('ry', False)]; a = np.hypot(dx, dy)
    U = pd.DataFrame({'ux': dx / a, 'uy': dy / a, 'a': a}).reset_index()
    te = te.merge(U, on=['set', 'filt', 'expo'], how='inner')
    te['p'] = te.rx * te.ux + te.ry * te.uy
    te['p'] -= te.groupby(['set', 'filt', 'expo', 'det']).p.transform('mean')
    te['mb'] = np.floor(te.m_read1 * 4) / 4 + 0.125; te['ab'] = np.floor(te.mag * 2) / 2 + 0.25
    for col in ('mb', 'ab'):
        g = te.groupby(['set', 'filt', col]).apply(lambda h: pd.Series({'h': np.sum(h.p * h.a) / np.sum(h.a * h.a), 'n': len(h)}), include_groups=False).reset_index()
        g['split'] = par; g['bin'] = col; g = g.rename(columns={col: 'm'}); res.append(g)
H = pd.concat(res); H = H[H.n >= 200]
H.to_csv(oc, index=False)
fig, axs = plt.subplots(2, 2, figsize=(14, 9))
for i, S in enumerate(['Qv', 'M']):
    for j, col in enumerate(['mb', 'ab']):
        a = axs[i, j]
        for (f, sp), h in H[(H.set == S) & (H.bin == col)].groupby(['filt', 'split']):
            h = h.sort_values('m'); a.plot(h.m, h.h, '-' if sp == 0 else '--', lw=0.9, label=f if sp == 0 else None, color=f'C{sorted(H.filt.unique()).index(f)}')
        a.axhline(0, color='k', lw=0.5); a.set_xlabel('first-read inst mag m_read1' if col == 'mb' else 'AB mag'); a.set_ylabel('h(m): projected residual per mas of held-out faint-bright offset')
        a.set_title(f'{S}: exposure-coherent offset profile (solid: direction from odd SCAs, dashed: even)', fontsize=9); a.legend(fontsize=7)
fig.tight_layout(); fig.savefig(of, dpi=80)
print(H[(H.bin == 'ab')].pivot_table(index=['set', 'filt'], columns='m', values='h').round(2).to_string())
