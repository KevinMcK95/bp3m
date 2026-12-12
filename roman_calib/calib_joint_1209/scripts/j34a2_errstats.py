"""j34a2 (12-12): j34a with the output tag as argv[2] (usage: j34a2_errstats.py <rows tag> <stats tag>).  j34a (12-12, v3_1211d error model, user decision 12-12; stage A = statistics only, no fit): per-row table and binned statistics for the
v3_1211d error model  V = k(m)^2 C + f^2 + b^2 g(m_read1; m_b)  [per SCA x filter x row class x axis]  +  within-image kernel  +  f(m) test.
Rows: out/<rows tag>_rows.parquet USED rows only (pass-1 residuals, camera fit with raw errors + 0.001 px floor), leverage-corrected detector-px
residual rp; Gaia rows and Roman-only (self) rows are SEPARATE row classes (Euclid lesson): row class = <gaia|self>_<col|nocol>.
m_read1 = first-read instrumental magnitude -2.5 log10(rate [DN/s] * frame_time * first-resultant read count) per detection, from the
row AB mag + a per-catalogue offset computed from the catalogue metadata (conversion_megajanskys, pixel_area, frame_time, read_pattern[0];
roman_provenance.check_catalog first); the metadata offset is verified against j31's per-row m_read1 (gates/brightinst_1212_rows.parquet).
Outputs (never overwrite):
  gates/errstats_1212_rows.parquet  per used row: set, det, filt, rcls, key, expkey, dataset, visit, x, y, mag, m_read1, col, rpx, rpy, x_err, y_err
  gates/errstats_1212_pairs.parquet same-image pair products per set x filter x SCA x axis x separation bin x magnitude-pair class
                                    (sum, n_pairs, per-image sums for errors); <= NIMG images x NSUB rows sampled per set x filter x SCA
  gates/errstats_1212_visit.parquet same-star same-visit different-exposure residual products (self rows of stars with >= 2 visits) by star mag
usage: j34a_errstats.py <rows tag>"""
import sys, time, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, '/home/jupyter-kmckinnon/data_bootes/bp3m/roman/scripts')
from roman_provenance import check_catalog

RUN = Path(__file__).resolve().parent.parent
CAL = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/roman/cal')
CATDIR = {'L': 'M13_L', 'M': 'LMC_M_timeseries', 'Qv': 'LMC_Q_astrom', 'P': 'stdstars_P'}
TAG = 'errstats_1212'
RB = np.array([0, 12.5, 25, 50, 100, 200, 400, 800, 1600, 4200])
NIMG, NSUB = 50, 500
log = lambda s: print(time.strftime('%m-%d %H:%M:%S'), s, flush=True)
rng = np.random.default_rng(1212)


def meta_offset(p):
    import pyarrow.parquet as pq
    md = {k.decode(): v.decode() for k, v in pq.ParquetFile(p).schema_arrow.metadata.items() if k.startswith(b'roman.meta.')}
    r0 = [int(v) for k, v in md.items() if k.startswith('roman.meta.exposure.read_pattern.0.')]
    conv, pixar, tf = float(md['roman.meta.photometry.conversion_megajanskys']), float(md['roman.meta.photometry.pixel_area']), float(md['roman.meta.exposure.frame_time'])
    # AB mag = -2.5 log10(flux_nJy) + 31.4;  rate = flux_nJy 1e-9 / (conv 1e6 pixar);  m_read1 = -2.5 log10(rate tf r0)
    return -31.4 - 2.5 * np.log10(1e-9 * tf * max(r0) / (conv * 1e6 * pixar)) if r0 else np.nan


def main():
    tag = sys.argv[1]; TAG = sys.argv[2]                       # j34a2: output tag (e.g. errstats_1212p3 for the pass-3 stability refit)
    outs = {k: RUN / 'gates' / f'{TAG}_{k}.parquet' for k in ('rows', 'pairs', 'visit')}
    for p in outs.values():
        if p.exists(): raise SystemExit(f'{p} exists (never overwrite)')
    R = pd.read_parquet(RUN / 'out' / f'{tag}_rows.parquet', columns=['key', 'expkey', 'set', 'det', 'filt', 'x', 'y', 'mag', 'col', 'is_gaia', 'used', 'rpx', 'rpy', 'x_err', 'y_err'])
    R = R[R.used].drop(columns='used').reset_index(drop=True)
    R['rcls'] = np.where(R.is_gaia, 'gaia', 'self') + '_' + np.where(np.isfinite(R.col), 'col', 'nocol')
    log(f'{tag}: {len(R):,} used rows; row classes {R.rcls.value_counts().to_dict()}')
    parts = []
    for S, g in R.groupby('set'):
        M = pd.read_parquet(RUN / 'match' / f'{S}_rows.parquet', columns=['key', 'expkey', 'dataset'])
        X = g.merge(M, on=['key', 'expkey'], how='left', validate='one_to_one')
        if X.dataset.isna().any(): raise SystemExit(f'{S}: {int(X.dataset.isna().sum())} rows without match (no fallback)')
        off = {}
        for ds in X.dataset.unique():
            p = CAL / CATDIR[S] / 'mastDownload' / 'Roman' / ds / f'{ds}_cat.parquet'; check_catalog(p); off[ds] = meta_offset(p)
        X['m_read1'] = X.mag + X.dataset.map(off)
        if X.m_read1.isna().any(): raise SystemExit(f'{S}: catalogues without read_pattern (no fallback)')
        parts.append(X); log(f'{S}: {len(X):,} rows, {len(off)} catalogues')
    R = pd.concat(parts, ignore_index=True); del parts
    R['visit'] = R.dataset.str.slice(1, 20)
    # verify the metadata offset against j31's catalogue-flux m_read1
    B = pd.read_parquet(RUN / 'gates' / 'brightinst_1212_rows.parquet', columns=['key', 'expkey', 'm_read1']).rename(columns={'m_read1': 'm31'})
    V = R[['key', 'expkey', 'm_read1']].merge(B, on=['key', 'expkey'], how='inner'); d = (V.m_read1 - V.m31).abs()
    log(f'm_read1 check vs j31 on {len(V):,} rows: |diff| median {d.median():.2e}, max {d.max():.2e} mag')
    if d.max() > 0.01: raise SystemExit('m_read1 metadata offset disagrees with j31 (> 0.01 mag): no fallback')
    R.to_parquet(outs['rows'], index=False); log(f'wrote {outs["rows"].name}')
    # ---- same-image pair products (raw residuals, mas), by separation and magnitude-pair class (both brighter / both fainter than the cell median / mixed)
    acc = []
    for (S, f, d), h in R.groupby(['set', 'filt', 'det']):
        mmed = float(h.mag.median()); imgs = [g for _, g in h.groupby('expkey') if len(g) >= 20]
        if not imgs: continue
        if len(imgs) > NIMG: imgs = [imgs[i] for i in rng.choice(len(imgs), NIMG, replace=False)]
        nb = len(RB) - 1; S1 = np.zeros((3, 2, nb)); N1 = np.zeros((3, 2, nb)); SI = np.zeros((3, 2, nb)); SI2 = np.zeros((3, 2, nb)); NI = np.zeros((3, 2, nb))
        for g in imgs:
            if len(g) > NSUB: g = g.iloc[rng.choice(len(g), NSUB, replace=False)]
            xy = g[['x', 'y']].to_numpy(float); iu = np.triu_indices(len(g), 1)
            sep = np.hypot(*(xy[iu[0]] - xy[iu[1]]).T); b = np.digitize(sep, RB) - 1
            br = (g.mag.to_numpy() < mmed); mc = np.where(br[iu[0]] & br[iu[1]], 0, np.where(~br[iu[0]] & ~br[iu[1]], 1, 2))
            for a, col in enumerate(('rpx', 'rpy')):
                v = g[col].to_numpy() * 110.0; p = v[iu[0]] * v[iu[1]]
                for c in range(3):
                    s = (mc == c) & (b >= 0) & (b < nb)
                    ss = np.bincount(b[s], weights=p[s], minlength=nb); nn = np.bincount(b[s], minlength=nb)
                    S1[c, a] += ss; N1[c, a] += nn; ok = nn > 0; mi = np.where(ok, ss / np.maximum(nn, 1), 0)
                    SI[c, a] += mi; SI2[c, a] += mi ** 2; NI[c, a] += ok
        for c, cn in enumerate(('bright', 'faint', 'mixed')):
            for a, ax in enumerate('xy'):
                for k in range(nb):
                    if N1[c, a, k] == 0: continue
                    acc.append(dict(set=S, filt=f, det=int(d), mcls=cn, axis=ax, r_lo=RB[k], r_hi=RB[k + 1], n_pairs=int(N1[c, a, k]), sum=float(S1[c, a, k]),
                                    n_img=int(NI[c, a, k]), img_mean_sum=float(SI[c, a, k]), img_mean_sum2=float(SI2[c, a, k]), mag_median=mmed))
    P = pd.DataFrame(acc); P.to_parquet(outs['pairs'], index=False); log(f'wrote {outs["pairs"].name}: {len(P):,} bins')
    # ---- same-star same-visit different-exposure products (self rows; stars with >= 2 visits in the filter)
    Sf = R[R.rcls.str.startswith('self')][['set', 'filt', 'det', 'key', 'visit', 'expkey', 'mag', 'rpx', 'rpy']]
    nv = Sf.groupby(['key', 'filt']).visit.transform('nunique'); Sf = Sf[nv >= 2]
    vacc = []
    for (S, f), h in Sf.groupby(['set', 'filt']):
        h = h.sort_values(['key', 'visit']); g = h.groupby(['key', 'visit'])
        idx = [ii for ii in g.indices.values() if len(ii) >= 2]
        if not idx: continue
        if len(idx) > 200000: idx = [idx[i] for i in rng.choice(len(idx), 200000, replace=False)]
        vx, vy, mg, dd = h.rpx.to_numpy() * 110.0, h.rpy.to_numpy() * 110.0, h.mag.to_numpy(), h.det.to_numpy()
        I, J = [], []
        for ii in idx:
            a_, b_ = np.triu_indices(len(ii), 1); I.append(ii[a_]); J.append(ii[b_])
        I, J = np.concatenate(I), np.concatenate(J)
        mb = np.floor(0.5 * (mg[I] + mg[J]) * 2) / 2
        T = pd.DataFrame(dict(det=dd[I], mb=mb, px=vx[I] * vx[J], py=vy[I] * vy[J]))
        for (d, m), t in T.groupby(['det', 'mb']):
            vacc.append(dict(set=S, filt=f, det=int(d), mb=float(m), n_pairs=len(t), sum_x=float(t.px.sum()), sum_y=float(t.py.sum()),
                             sd_x=float(t.px.std()), sd_y=float(t.py.std())))
    VV = pd.DataFrame(vacc); VV.to_parquet(outs['visit'], index=False); log(f'wrote {outs["visit"].name}: {len(VV):,} bins')


if __name__ == '__main__':
    main()
