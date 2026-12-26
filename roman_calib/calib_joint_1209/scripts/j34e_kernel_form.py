"""j34e (12-12, v3_1211d pass 2): magnitude dependence f(m) of the within-image kernel.  j34b found that same-image pairs of FAINT stars
(below the cell median mag) carry ~5x the covariance of BRIGHT pairs at fixed kernel shape, so a magnitude-independent absolute kernel
s^2 rho(d) exceeds the fitted floor^2 for bright rows (708 of 1148 cells).  Test two separable forms on the pass-1 used rows:
  ABS : Cov_ij = s^2 rho(d)                         (Euclid euclid_corr_noise form, no f(m))
  CC  : Cov_ij = sqrt(V_i V_j) c(d)                  (correlation-coefficient form: f(m) = sqrt(V(m)) from the diagonal model)
Per set x filter x SCA x axis: <= NIMG images x <= NSUB rows each; same-image pairs binned by separation and by magnitude-tercile pair class
(terciles of the calibrated mag per filter, used only to define the classes).  Aggregates: n, sum r_i r_j, sum sqrt(V_i V_j), sum z_i z_j
(z = r / sqrt(V)), sum (r_i r_j)^2.  CC predicts c_hat = sum rr / sum sqrt(VV) independent of the class; ABS predicts sum rr / n independent.
usage: j34e_kernel_form.py <errmodel version>      writes gates/kform_<ver>_pairs.parquet, gates/kform_<ver>.csv, figs/kform_<ver>.png"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jerr_v4

RUN = Path(__file__).resolve().parent.parent
PXMAS = 110.0; NIMG, NSUB = 15, 400
RB = np.array([0, 12.5, 25, 50, 100, 200, 400, 800, 1600, 4200])
log = lambda s: print(time.strftime('%m-%d %H:%M:%S'), s, flush=True)
rng = np.random.default_rng(20261213)


def main():
    ver = sys.argv[1]
    op, oc, of = RUN / 'gates' / f'kform_{ver}_pairs.parquet', RUN / 'gates' / f'kform_{ver}.csv', RUN / 'figs' / f'kform_{ver}.png'
    for p in (op, oc, of):
        if p.exists(): raise SystemExit(f'{p} exists (never overwrite)')
    em = jerr_v4.load(RUN / 'gates' / f'errmodel_{ver}.json')
    R = pd.read_parquet(RUN / 'gates' / 'errstats_1212_rows.parquet', columns=['set', 'det', 'filt', 'rcls', 'expkey', 'x', 'y', 'mag', 'm_read1', 'rpx', 'rpy', 'x_err', 'y_err'])
    log(f'{len(R):,} rows')
    keep = []
    for (S, f, d), g in R.groupby(['set', 'filt', 'det']):
        ex = g.expkey.unique(); ex = rng.choice(ex, min(NIMG, len(ex)), replace=False)
        for e in ex:
            h = g[g.expkey == e]
            if len(h) > NSUB: h = h.iloc[np.sort(rng.choice(len(h), NSUB, replace=False))]
            if len(h) >= 5: keep.append(h)
    R = pd.concat(keep, ignore_index=True); del keep
    V = jerr_v4.var_pix(em, R.det.to_numpy(), R.filt.to_numpy(), R.rcls.to_numpy(), R.mag.to_numpy(), R.m_read1.to_numpy(), R.x_err.to_numpy(), R.y_err.to_numpy())
    R['Vx'], R['Vy'] = V[:, 0] * PXMAS ** 2, V[:, 1] * PXMAS ** 2
    tq = R.groupby('filt').mag.quantile([1 / 3, 2 / 3]).unstack()
    R['t'] = (R.mag.to_numpy() > R.filt.map(tq[1 / 3]).to_numpy()).astype(int) + (R.mag.to_numpy() > R.filt.map(tq[2 / 3]).to_numpy()).astype(int)
    log(f'sampled {len(R):,} rows in {R.expkey.nunique():,} images; mag terciles per filter {tq.round(2).to_dict("index")}')
    acc = {}
    for (S, f, d, e), h in R.groupby(['set', 'filt', 'det', 'expkey']):
        n = len(h); I, J = np.triu_indices(n, 1)
        x, y, t = h.x.to_numpy(), h.y.to_numpy(), h.t.to_numpy()
        sb = np.digitize(np.hypot(x[I] - x[J], y[I] - y[J]), RB) - 1
        pc = np.minimum(t[I], t[J]) * 3 + np.maximum(t[I], t[J])
        for ax in ('x', 'y'):
            r = h[f'rp{ax}'].to_numpy() * PXMAS; v = h[f'V{ax}'].to_numpy()
            rr = r[I] * r[J]; sv = np.sqrt(v[I] * v[J]); zz = rr / sv
            ok = (sb >= 0) & (sb < len(RB) - 1); key = (sb * 9 + pc)[ok]          # separations > 4200 px (SCA diagonal) dropped
            for nm, w in (('n', None), ('rr', rr[ok]), ('sv', sv[ok]), ('zz', zz[ok]), ('rr2', (rr * rr)[ok])):
                b = np.bincount(key, weights=w, minlength=(len(RB) - 1) * 9)
                k_ = (S, f, int(d), ax, nm); acc[k_] = acc.get(k_, 0) + b
    rows = []
    for (S, f, d, ax, nm), b in acc.items():
        for kk in range(len(b)):
            rows.append((S, f, d, ax, nm, kk // 9, kk % 9, b[kk]))  # sb = kk // 9 in 0..8
    T = pd.DataFrame(rows, columns=['set', 'filt', 'det', 'axis', 'q', 'sb', 'pc', 'val']).pivot_table(index=['set', 'filt', 'det', 'axis', 'sb', 'pc'], columns='q', values='val').reset_index()
    T = T[T.n > 0]; T.to_parquet(op, index=False); log(f'wrote {op.name}: {len(T):,} bins')
    # ---- test per set x filter x axis x separation group, pooled over SCAs (classes 00 = both bright tercile, 11, 22 = both faint)
    T['sg'] = pd.cut(RB[T.sb], [-1, 40, 180, 700, 5000], labels=['<50', '50-200', '200-800', '>800'])
    out = []
    for (S, f, ax, sg, pc), t in T.groupby(['set', 'filt', 'axis', 'sg', 'pc'], observed=True):
        if pc not in (0, 4, 8): continue
        n = t.n.sum()
        if n < 200: continue
        e_rr = np.sqrt(max(t.rr2.sum() / n - (t.rr.sum() / n) ** 2, 0) / n)
        out.append(dict(set=S, filt=f, axis=ax, sep=sg, cls={0: 'bright', 4: 'mid', 8: 'faint'}[pc], n=int(n), cov_mas2=t.rr.sum() / n, cov_err=e_rr,
                        c_hat=t.rr.sum() / t.sv.sum(), c_err=e_rr * n / t.sv.sum(), sqrtVV_mas2=t.sv.sum() / n))
    O = pd.DataFrame(out); O.to_csv(oc, index=False)
    # chi2 of class-independence under each form (per set x filter x axis x sep group with all 3 classes)
    res = []
    for (S, f, ax, sg), o in O.groupby(['set', 'filt', 'axis', 'sep'], observed=True):
        if len(o) < 3: continue
        for form, v, e in (('ABS', o.cov_mas2, o.cov_err), ('CC', o.c_hat, o.c_err)):
            w = 1 / np.maximum(e, 1e-12) ** 2; mu = np.sum(w * v) / np.sum(w)
            res.append(dict(set=S, filt=f, axis=ax, sep=sg, form=form, chi2=float(np.sum(w * (v - mu) ** 2)), ratio_faint_bright=float(v.iloc[-1] / v.iloc[0]) if v.iloc[0] != 0 else np.nan))
    Q = pd.DataFrame(res)
    pd.set_option('display.width', 250)
    print('\nclass-independence chi2 (2 dof) summed over set x filter x axis, per separation group, and the median faint/bright ratio:')
    print(Q.groupby(['sep', 'form'], observed=True).agg(chi2_sum=('chi2', 'sum'), n_tests=('chi2', 'size'), med_ratio=('ratio_faint_bright', 'median')).round(2).to_string())
    print('\nper set x form (all seps):'); print(Q.groupby(['set', 'form']).agg(chi2_sum=('chi2', 'sum'), n=('chi2', 'size'), med_ratio=('ratio_faint_bright', 'median')).round(2).to_string())
    print('\nc_hat (CC form) per set x filter x axis x class at sep < 50 and 200-800 px:')
    print(O[O.sep.isin(['<50', '200-800'])].pivot_table(index=['set', 'filt', 'axis'], columns=['sep', 'cls'], values='c_hat', observed=True).round(3).to_string())
    fig, axs = plt.subplots(2, 4, figsize=(20, 9), sharex=True)
    for i, S in enumerate(['L', 'M', 'Qv', 'P']):
        for j, (form, col) in enumerate((('ABS', 'cov_mas2'), ('CC', 'c_hat'))):
            a = axs[j, i]; o = O[O.set == S]
            for c, cc in (('bright', 'C0'), ('mid', 'C2'), ('faint', 'C3')):
                oo = o[o.cls == c]
                a.scatter(oo.sep.cat.codes + {'bright': -0.15, 'mid': 0, 'faint': 0.15}[c] + rng.uniform(-0.05, 0.05, len(oo)), oo[col], s=8, color=cc, label=c, alpha=0.7)
            a.axhline(0, color='k', lw=0.6); a.set_xticks(range(4)); a.set_xticklabels(['<50', '50-200', '200-800', '>800'])
            a.set_title(f'{S}: {"cov [mas^2] (ABS)" if form == "ABS" else "corr coef c_hat (CC)"}; dot = filter x axis (SCAs pooled)', fontsize=9)
            if form == 'ABS': a.set_yscale('symlog', linthresh=0.1)
            a.legend(fontsize=7)
    axs[1, 0].set_xlabel('separation [px]'); fig.tight_layout(); fig.savefig(of, dpi=110); log(f'wrote {oc.name}, {of.name}')


if __name__ == '__main__':
    main()
