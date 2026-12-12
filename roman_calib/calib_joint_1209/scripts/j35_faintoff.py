"""j35 (12-12, coordinator; read-only): what drives the FAINT-ONLY per-image (exposure x SCA) astrometric offset (j34f: var_f ~ 1-2 mas^2 in
Qv/M, no common image constant)?  Per image (= one catalogue) of the pass-1 used rows (gates/errstats_1212_rows.parquet, residual = reference -
Roman, mas), split at the cell (set x filter x SCA) median mag: faint-half mean mf, bright-half mean mb (per axis), d = mf - mb, and the
noise-subtracted excess e2 = d^2 - var_noise(d).  Candidate per-image regressors:
  sky       median aper_bkg_flux of all catalogue sources (background in the aperture, catalogue units)
  psf_gof   median psf_gof of all catalogue sources; fwhm median fwhm; nsrc number of catalogue sources (crowding)
  expo      roman.meta.observation.exposure (position in the visit), dt_visit = exposure start - visit start [s], nresultants
  dphot     image mean photometric offset faint - bright: dmag = mag - mean mag of the star (key x filter, self rows with >= 2 rows), faint-half mean
            minus bright-half mean;  dphot_f = faint-half mean dmag alone
Spearman rho per set x filter x SCA x axis between each regressor and (signed d), (signed mf), and (e2); images with >= 15 rows in each half.
Catalogues read only after roman_provenance.check_catalog.  usage: j35_faintoff.py   writes gates/faintoff_1212_{img,rho}.csv, figs/faintoff_1212_*.png"""
import sys, time, datetime
from pathlib import Path
import numpy as np, pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, '/home/jupyter-kmckinnon/data_bootes/bp3m/roman/scripts')
from roman_provenance import check_catalog

RUN = Path(__file__).resolve().parent.parent; PXMAS = 110.0; NMIN = 15
CAL = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/roman/cal')
CATDIR = {'L': 'M13_L', 'M': 'LMC_M_timeseries', 'Qv': 'LMC_Q_astrom', 'P': 'stdstars_P'}
REG = ['sky', 'psf_gof', 'fwhm', 'nsrc', 'expo', 'dt_visit', 'nresultants', 'dphot', 'dphot_f']
log = lambda s: print(time.strftime('%m-%d %H:%M:%S'), s, flush=True)
ts = lambda s: datetime.datetime.fromisoformat(s).timestamp()


def catinfo(S, ds):
    p = CAL / CATDIR[S] / 'mastDownload' / 'Roman' / ds / f'{ds}_cat.parquet'; check_catalog(p)
    f = pq.ParquetFile(p); md = {a.decode(): b.decode() for a, b in f.schema_arrow.metadata.items() if a.startswith(b'roman.meta.')}
    T = f.read(columns=['aper_bkg_flux', 'psf_gof', 'fwhm']).to_pandas()
    return dict(dataset=ds, sky=float(np.nanmedian(T.aper_bkg_flux)), psf_gof=float(np.nanmedian(T.psf_gof)), fwhm=float(np.nanmedian(T.fwhm)), nsrc=len(T),
                expo=int(md['roman.meta.observation.exposure']), nresultants=int(md['roman.meta.exposure.nresultants']),
                dt_visit=ts(md['roman.meta.exposure.start_time']) - ts(md['roman.meta.visit.start_time']))


def main():
    oi, orh = RUN / 'gates' / 'faintoff_1212_img.csv', RUN / 'gates' / 'faintoff_1212_rho.csv'
    for p in (oi, orh):
        if p.exists(): raise SystemExit(f'{p} exists')
    R = pd.read_parquet(RUN / 'gates' / 'errstats_1212_rows.parquet', columns=['set', 'det', 'filt', 'rcls', 'key', 'expkey', 'dataset', 'mag', 'rpx', 'rpy'])
    R['rx'], R['ry'] = R.rpx * PXMAS, R.rpy * PXMAS
    s = R.rcls.str.startswith('self'); grp = R[s].groupby(['key', 'filt']).mag
    R['dmag'] = np.where(s & (grp.transform('size').reindex(R.index).fillna(0).to_numpy() >= 2), R.mag - grp.transform('mean').reindex(R.index), np.nan)
    R['faint'] = R.mag > R.groupby(['set', 'filt', 'det']).mag.transform('median')
    A = R.groupby(['set', 'filt', 'det', 'dataset', 'faint']).agg(n=('rx', 'size'), mx=('rx', 'mean'), my=('ry', 'mean'), vx=('rx', 'var'), vy=('ry', 'var'),
                                                                   dm=('dmag', 'mean')).unstack('faint')
    A = A[(A['n'][False] >= NMIN) & (A['n'][True] >= NMIN)]
    I = pd.DataFrame({'n_b': A['n'][False], 'n_f': A['n'][True]})
    for ax in 'xy':
        I[f'd_{ax}'] = A[f'm{ax}'][True] - A[f'm{ax}'][False]; I[f'mf_{ax}'] = A[f'm{ax}'][True]
        I[f'e2_{ax}'] = I[f'd_{ax}'] ** 2 - (A[f'v{ax}'][True] / A['n'][True] + A[f'v{ax}'][False] / A['n'][False])
    I['dphot'] = A['dm'][True] - A['dm'][False]; I['dphot_f'] = A['dm'][True]
    I = I.reset_index(); log(f'{len(I):,} images with >= {NMIN} rows per half: {I.groupby("set").size().to_dict()}')
    info = []
    for (S, ds) in I[['set', 'dataset']].drop_duplicates().itertuples(index=False):
        info.append(dict(set=S, **catinfo(S, ds)))
    I = I.merge(pd.DataFrame(info), on=['set', 'dataset'], how='left', validate='one_to_one')
    I.to_csv(oi, index=False); log(f'wrote {oi.name}')
    rho = []
    for (S, f, d), h in I.groupby(['set', 'filt', 'det']):
        if len(h) < 8: continue
        for ax in 'xy':
            for tgt in (f'd_{ax}', f'mf_{ax}', f'e2_{ax}'):
                for r in REG:
                    x = h[r].to_numpy(float); y = h[tgt].to_numpy(float); ok = np.isfinite(x) & np.isfinite(y)
                    if ok.sum() < 8 or np.nanstd(x[ok]) == 0: continue
                    rr, pp = spearmanr(x[ok], y[ok])
                    rho.append(dict(set=S, filt=f, det=int(d), axis=ax, target=tgt.split('_')[0], reg=r, n=int(ok.sum()), rho=rr, p=pp))
    Q = pd.DataFrame(rho); Q.to_csv(orh, index=False)
    pd.set_option('display.width', 250)
    print('\nmedian Spearman rho over filter x SCA x axis (and fraction of cells with p < 0.01), per set x target x regressor:')
    T = Q.groupby(['set', 'target', 'reg']).agg(rho_med=('rho', 'median'), absrho_med=('rho', lambda v: np.median(np.abs(v))), frac_p01=('p', lambda v: np.mean(v < 0.01)),
                                                 cells=('rho', 'size')).round(3)
    print(T.unstack('target').to_string())
    print('\nper set x filter: median rho of e2 (excess faint-bright offset^2) with each regressor:')
    print(Q[Q.target == 'e2'].groupby(['set', 'filt', 'reg']).rho.median().round(2).unstack('reg').to_string())
    print('\nimage-level summaries (median over images) per set x filter:')
    print(I.groupby(['set', 'filt'])[['n_f', 'n_b', 'sky', 'psf_gof', 'nsrc', 'expo', 'dphot']].median().round(3).to_string())
    # figures: per set, rho per filter x SCA (one dot per SCA x axis) for each regressor, rows = target
    for S in ['Qv', 'M', 'P', 'L']:
        q = Q[Q.set == S]
        if not len(q): continue
        fl = sorted(q.filt.unique())
        fig, axs = plt.subplots(3, len(REG), figsize=(2.6 * len(REG), 8), sharey=True)
        for i, tg in enumerate(['e2', 'd', 'mf']):
            for j, r in enumerate(REG):
                a = axs[i, j]; h = q[(q.target == tg) & (q.reg == r)]
                xs = h.filt.map({f: k for k, f in enumerate(fl)}) + np.where(h.axis == 'x', -0.15, 0.15)
                a.scatter(xs, h.rho, s=6, c=np.where(h.p < 0.01, 'C3', '0.5'))
                a.axhline(0, color='k', lw=0.5); a.set_xticks(range(len(fl))); a.set_xticklabels(fl, rotation=90, fontsize=7); a.set_ylim(-1, 1)
                if i == 0: a.set_title(r, fontsize=9)
                if j == 0: a.set_ylabel(f'Spearman rho vs {tg}')
        fig.suptitle(f'j35 set {S}: per-image faint-only astrometric offset vs image regressors; one dot per SCA x axis (left x, right y), red p < 0.01; '
                     'e2 = (faint - bright mean)^2 - noise, d = signed faint - bright, mf = faint mean', fontsize=9)
        fig.tight_layout(); fo = RUN / 'figs' / f'faintoff_1212_rho_{S}.png'; fig.savefig(fo, dpi=75); plt.close(fig); print(fo)
    # image-level scatter for Qv/M: e2 vs each regressor, one colour per SCA, per filter
    for S in ['Qv', 'M']:
        h0 = I[I.set == S]; fl = sorted(h0.filt.unique())
        fig, axs = plt.subplots(len(fl), len(REG), figsize=(2.6 * len(REG), 2.2 * len(fl) + 0.6), squeeze=False)
        for i, f in enumerate(fl):
            for j, r in enumerate(REG):
                a = axs[i, j]
                for d, h in h0[h0.filt == f].groupby('det'):
                    a.scatter(h[r], 0.5 * (h.e2_x + h.e2_y), s=4, color=plt.get_cmap('tab20')((d - 1) % 20))
                a.set_yscale('symlog', linthresh=0.5); a.axhline(0, color='k', lw=0.5); a.tick_params(labelsize=6)
                if i == 0: a.set_title(r, fontsize=9)
                if j == 0: a.set_ylabel(f'{f}: mean e2 [mas^2]', fontsize=8)
        fig.suptitle(f'j35 set {S}: per-image excess (faint - bright offset)^2 vs regressors; one dot per image, colour = SCA', fontsize=10)
        fig.tight_layout(); fo = RUN / 'figs' / f'faintoff_1212_scatter_{S}.png'; fig.savefig(fo, dpi=72); plt.close(fig); print(fo)


if __name__ == '__main__':
    main()
