"""j34h (12-12, coordinator): per-SCA version of the G5 bulk-mean figure (never pool detectors). From gates/gates5_<ver>_bulk.csv (j34c3):
one figure per set; rows = filter, columns = half (faint, bright, all); one line per SCA (x and y axes summed per SCA), compact groups;
solid = sqrt(empirical / B), dashed = sqrt(empirical / CC kernel).  Old pooled figure kept.  usage: j34h_bulkfig_persca.py <ver>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
RUN = Path(__file__).resolve().parent.parent
ver = sys.argv[1]
B = pd.read_csv(RUN / 'gates' / f'gates5_{ver}_bulk.csv'); B = B[B['mode'] == 'compact']
g = B.groupby(['set', 'filt', 'det', 'half', 'N']).agg(m2=('m2', 'sum'), pB=('predB', 'sum'), pK=('predK', 'sum'), n=('m2', 'size')).reset_index()
g = g[g.n >= 6]; g['rB'] = np.sqrt(g.m2 / g.pB); g['rK'] = np.sqrt(g.m2 / g.pK); g['Nx'] = np.where(g.N < 0, 2000, g.N)
cm = plt.get_cmap('tab20')
for S in ['L', 'M', 'Qv', 'P']:
    fo = RUN / 'figs' / f'gates5_{ver}_bulk_perSCA_{S}.png'
    if fo.exists(): raise SystemExit(f'{fo} exists')
    fl = sorted(g[g.set == S].filt.unique())
    fig, ax = plt.subplots(len(fl), 3, figsize=(15, 2.9 * len(fl) + 0.6), sharex=True, sharey=True, squeeze=False)
    for i, f in enumerate(fl):
        for j, half in enumerate(['faint', 'bright', 'all']):
            a = ax[i, j]
            for d, h in g[(g.set == S) & (g.filt == f) & (g.half == half)].groupby('det'):
                h = h.sort_values('Nx'); c = cm((d - 1) % 20)
                a.plot(h.Nx, h.rB, '-', color=c, lw=0.9, label=f'WFI{d:02d}' if (i == 0 and j == 0) else None)
                a.plot(h.Nx, h.rK, '--', color=c, lw=0.7)
            a.set_xscale('log'); a.set_yscale('log'); a.axhline(1, color='k', lw=0.6); a.axhline(1.2, color='r', lw=0.8, ls=':')
            a.set_title(f'{S} {f} {half} half', fontsize=9)
            if j == 0: a.set_ylabel('sqrt(emp / pred)')
            if i == len(fl) - 1: a.set_xlabel('N stars in one image (2000 = all)')
    ax[0, 0].legend(fontsize=6, ncol=3)
    fig.suptitle(f'G5 bulk means per SCA, set {S}, model {ver}: solid = empirical / option B (diag), dashed = empirical / CC kernel; compact groups; '
                 'x+y axes summed per SCA; red dotted = +20%', fontsize=10)
    fig.tight_layout(); fig.savefig(fo, dpi=72); plt.close(fig); print(fo)
