"""j35d (12-12, read-only; was run inline, saved as a file 12-12): is the exposure-coherent faint-bright offset magnitude-dependent within the
same row class, or a Gaia-row vs Roman-only-row offset?  Per exposure: per class x half mean residual [mas] over all SCAs of the exposure (j35c:
per-SCA coherence ~0.97); noise-subtracted rms over exposures (per set x filter) of the contrasts self_f - self_b, gaia_b - self_b, gaia_f - self_f,
gaia_b - gaia_f (classes need >= 20 rows per exposure).  usage: j35d_gaia_vs_self.py [suffix] -> gates/faintoff_1212_gaia_vs_self<suffix>.csv"""
import sys
from pathlib import Path
import pandas as pd, numpy as np
RUN = Path(__file__).resolve().parent.parent; suf = sys.argv[1] if len(sys.argv) > 1 else ''
oc = RUN / 'gates' / f'faintoff_1212_gaia_vs_self{suf}.csv'
if oc.exists(): raise SystemExit(f'{oc} exists')
R = pd.read_parquet(RUN / 'gates' / 'errstats_1212_rows.parquet', columns=['set', 'det', 'filt', 'rcls', 'dataset', 'mag', 'rpx', 'rpy'])
R = R[R.set.isin(['Qv', 'M', 'P'])]
R['expo'] = R.dataset.str.replace(r'_wfi\d\d', '', regex=True); R['g'] = R.rcls.str.startswith('gaia')
R['faint'] = R.mag > R.groupby(['set', 'filt', 'det']).mag.transform('median')
R['rx'], R['ry'] = R.rpx * 110, R.rpy * 110
R['cls'] = np.where(R.g, 'gaia', 'self') + '_' + np.where(R.faint, 'f', 'b')
A = R.groupby(['set', 'filt', 'expo', 'cls']).agg(mx=('rx', 'mean'), my=('ry', 'mean'), n=('rx', 'size'), vx=('rx', 'var'), vy=('ry', 'var'))
out = []
for (S, f), h in A.groupby(level=['set', 'filt']):
    h = h.droplevel(['set', 'filt'])
    for c1, c0 in (('self_f', 'self_b'), ('gaia_b', 'self_b'), ('gaia_f', 'self_f'), ('gaia_b', 'gaia_f')):
        try: a = h.xs(c1, level='cls'); b = h.xs(c0, level='cls')
        except KeyError: continue
        J = a.join(b, lsuffix='1', rsuffix='0', how='inner'); J = J[(J.n1 >= 20) & (J.n0 >= 20)]
        if len(J) < 6: continue
        for ax in 'xy':
            d = J[f'm{ax}1'] - J[f'm{ax}0']; nz = (J[f'v{ax}1'] / J.n1 + J[f'v{ax}0'] / J.n0).mean()
            out.append(dict(set=S, filt=f, contrast=f'{c1}-{c0}', axis=ax, n_exp=len(J), mean=d.mean(), rms_ex=np.sqrt(max(d.var() - nz, 0)), noise_rms=np.sqrt(nz)))
O = pd.DataFrame(out); pd.set_option('display.width', 220)
print('noise-subtracted rms over exposures of exposure-level contrasts [mas] (columns contrast x axis):')
print(O.pivot_table(index=['set', 'filt'], columns=['contrast', 'axis'], values='rms_ex').round(2).to_string())
print('\nnoise rms of the contrast [mas]:'); print(O.pivot_table(index=['set', 'filt'], columns=['contrast', 'axis'], values='noise_rms').round(2).to_string())
print('\nmean over exposures [mas]:'); print(O.pivot_table(index=['set', 'filt'], columns=['contrast', 'axis'], values='mean').round(2).to_string())
O.to_csv(oc, index=False)
