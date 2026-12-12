"""j35b (12-12, read-only): hypothesis for the faint-only per-image offset: Roman-only (self) keys carry NO proper motion (jprep_v4: reference =
key mean position, pm pinned), so a mean motion of the faint population relative to the Gaia-anchored frame appears as an image-level faint-half
offset proportional to (image epoch - star mean epoch).  Per image: epoch (exposure start, yr), faint-half and bright-half mean residual and the
mean of (t_img - t_star_mean) over the faint-half self rows.  Per set x filter x SCA x axis: Spearman rho and slope of mf (and d = mf - mb)
vs dt_mean; fraction of the faint-half image-mean variance explained.  usage: j35b_epoch.py -> gates/faintoff_1212_epoch.csv, figs/faintoff_1212_epoch_*.png"""
import sys, datetime
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.stats import spearmanr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, '/home/jupyter-kmckinnon/data_bootes/bp3m/roman/scripts')
from roman_provenance import check_catalog
RUN = Path(__file__).resolve().parent.parent; PXMAS = 110.0
CAL = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/roman/cal'); CATDIR = {'L': 'M13_L', 'M': 'LMC_M_timeseries', 'Qv': 'LMC_Q_astrom', 'P': 'stdstars_P'}
oc = RUN / 'gates' / 'faintoff_1212_epoch.csv'
if oc.exists(): raise SystemExit('exists')
R = pd.read_parquet(RUN / 'gates' / 'errstats_1212_rows.parquet', columns=['set', 'det', 'filt', 'rcls', 'key', 'dataset', 'mag', 'rpx', 'rpy'])
R = R[R.set.isin(['M', 'Qv', 'L', 'P'])]
ep = {}
for S, ds in R[['set', 'dataset']].drop_duplicates().itertuples(index=False):
    p = CAL / CATDIR[S] / 'mastDownload' / 'Roman' / ds / f'{ds}_cat.parquet'; check_catalog(p)
    md = pq.ParquetFile(p).schema_arrow.metadata
    t = datetime.datetime.fromisoformat(md[b'roman.meta.exposure.start_time'].decode())
    ep[ds] = 2000 + (t - datetime.datetime(2000, 1, 1)).total_seconds() / (365.25 * 86400)
R['t'] = R.dataset.map(ep); R['rx'], R['ry'] = R.rpx * PXMAS, R.rpy * PXMAS
R['dt'] = R.t - R.groupby('key').t.transform('mean')                       # self reference = mean over ALL the key's rows (all filters)
R['faint'] = R.mag > R.groupby(['set', 'filt', 'det']).mag.transform('median')
print('epoch span per set [yr]:', R.groupby('set').t.agg(lambda v: round(v.max() - v.min(), 3)).to_dict())
print('|dt| of self rows, median per set x half [yr]:'); print(R[R.rcls.str.startswith('self')].groupby(['set', 'faint']).dt.apply(lambda v: v.abs().median()).round(3).unstack().to_string())
print('Gaia-row fraction per set x half:'); print(R.groupby(['set', 'faint']).rcls.apply(lambda v: v.str.startswith('gaia').mean()).round(3).unstack().to_string())
A = R.groupby(['set', 'filt', 'det', 'dataset', 'faint']).agg(n=('rx', 'size'), mx=('rx', 'mean'), my=('ry', 'mean'), dt=('dt', 'mean')).unstack('faint')
A = A[(A['n'][False] >= 15) & (A['n'][True] >= 15)]
I = pd.DataFrame({'mf_x': A['mx'][True], 'mf_y': A['my'][True], 'd_x': A['mx'][True] - A['mx'][False], 'd_y': A['my'][True] - A['my'][False],
                  'dt_f': A['dt'][True], 'dt_b': A['dt'][False]}).reset_index()
rows = []
for (S, f, d), h in I.groupby(['set', 'filt', 'det']):
    if len(h) < 8 or h.dt_f.std() < 1e-3: continue
    for ax in 'xy':
        for tg in ('mf', 'd'):
            y = h[f'{tg}_{ax}'].to_numpy(); x = h.dt_f.to_numpy()
            rr, pp = spearmanr(x, y); b = np.polyfit(x, y, 1); res = y - np.polyval(b, x)
            rows.append(dict(set=S, filt=f, det=int(d), axis=ax, target=tg, n=len(h), rho=rr, p=pp, slope_mas_yr=b[0], var=float(np.var(y)), var_res=float(np.var(res)),
                             frac_expl=1 - np.var(res) / np.var(y), dt_sd=float(x.std())))
Q = pd.DataFrame(rows); Q.to_csv(oc, index=False)
pd.set_option('display.width', 220)
print('\nper set x target x axis, median over filter x SCA: rho, frac p<0.01, slope [mas/yr], fraction of image-mean variance explained, dt sd [yr]:')
print(Q.groupby(['set', 'target', 'axis']).agg(rho=('rho', 'median'), f01=('p', lambda v: np.mean(v < 0.01)), slope=('slope_mas_yr', 'median'),
                                                 frac_expl=('frac_expl', 'median'), dt_sd=('dt_sd', 'median'), cells=('rho', 'size')).round(3).to_string())
print('\nper set x filter (target mf): median slope x / y [mas/yr] and frac explained:')
print(Q[Q.target == 'mf'].groupby(['set', 'filt', 'axis'])[['slope_mas_yr', 'frac_expl', 'rho']].median().round(2).unstack('axis').to_string())
for S in ['M', 'Qv']:
    h0 = I[I.set == S]; fl = sorted(h0.filt.unique())
    fig, axs = plt.subplots(2, len(fl), figsize=(3.2 * len(fl), 6.4), squeeze=False)
    for j, f in enumerate(fl):
        for i, ax in enumerate('xy'):
            a = axs[i, j]
            for d, h in h0[h0.filt == f].groupby('det'):
                a.scatter(h.dt_f, h[f'mf_{ax}'], s=5, color=plt.get_cmap('tab20')((d - 1) % 20))
            a.axhline(0, color='k', lw=0.5); a.set_title(f'{S} {f} {ax}', fontsize=9); a.set_xlabel('mean (t_img - t_star) of faint-half rows [yr]', fontsize=7)
            if j == 0: a.set_ylabel('faint-half image mean residual [mas]')
    fig.suptitle(f'j35b {S}: faint-half per-image mean residual vs epoch offset (self keys carry no PM); colour = SCA', fontsize=10)
    fig.tight_layout(); fo = RUN / 'figs' / f'faintoff_1212_epoch_{S}.png'; fig.savefig(fo, dpi=75); plt.close(fig); print(fo)
