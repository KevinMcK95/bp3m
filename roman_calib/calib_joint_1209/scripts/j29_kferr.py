"""j29 (12-12, user decision): fit the v3_1211d Roman error model with jerr_v3 (robust binned WLSQ, 3-knot piecewise-linear k(m) clamped,
constant floor, per SCA x filter x colour class x axis; nocol hierarchical prior toward the coloured-class SCA median, width jerr_v3.HSK)
on the Roman-only used rows of a camera fit, and write the per-bin adequacy diagnostics in the kfdiag design.
usage: j29_kferr.py <camera tag> <errmodel version> [--compare gates/errmodel_<prev>.json] [--kfdiag kfdiag_1211c] [--figs]
Writes (never overwrites): gates/errmodel_<ver>.json (schema roman_wfi_errmodel/5), gates/kferr_<ver>_{fit,pulls}.csv,
[gates/errmodel_<ver>_vs_<prev>.csv], [figs/kferr_<ver>_{rz2_<filt>,maps,fits_WFI01,fits_WFI10}.png]."""
import sys, json, time, hashlib
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jerr_v3 as jerr
RUN = Path(__file__).resolve().parent.parent
PXMAS = 110.0
log = lambda *a: print(time.strftime('%m-%d %H:%M:%S'), *a, flush=True)


def main():
    A = sys.argv; tag, ver = A[1], A[2]
    out = RUN / 'gates' / f'errmodel_{ver}.json'; oF = RUN / 'gates' / f'kferr_{ver}_fit.csv'; oP = RUN / 'gates' / f'kferr_{ver}_pulls.csv'
    for o in (out, oF, oP):
        if o.exists(): raise SystemExit(f'{o} exists')
    cutj = json.load(open(RUN / 'gates' / 'bright_cut_1211.json')); cut = {k: float(v) for k, v in cutj['adopted'].items()}
    R = pd.read_parquet(RUN / 'out' / f'{tag}_rows.parquet', columns=['det', 'filt', 'mag', 'col', 'is_gaia', 'used', 'rpx', 'rpy', 'x_err', 'y_err'])
    R = R[R.used & ~R.is_gaia].reset_index(drop=True)
    log(f'{tag}: {len(R):,} Roman-only used rows; no-colour fraction {R.col.isna().mean():.3f}; bright cut {cut}; nocol prior sd {jerr.HSK}')
    cells, tabs, prior = jerr.fit_cells(R.det.to_numpy(), R.filt.to_numpy(), R.mag.to_numpy(), R.col.to_numpy(), R.rpx.to_numpy(), R.rpy.to_numpy(),
                                        R.x_err.to_numpy(), R.y_err.to_numpy(), cut, log=log)
    cam = json.load(open(RUN / 'out' / f'{tag}.json'))
    em = dict(schema=jerr.SCHEMA, version=ver, camera_fit=tag, camera_weights=cam.get('floors', {}).get('weights'),
              form='var_axis = k_axis(m)^2 err_axis^2 + f_axis^2 [detector px^2]; cov_xy = 0; per SCA x filter x colour class (col / nocol), x and y separate',
              k_interp=jerr.K_INTERP,
              k_of_m='k(m) = np.interp(m, knots, k): 3 knots [bright cut of the filter, 21.0, faint data limit of the cell x axis (centre of its faintest 0.5-mag bin with n >= 40)]; '
                     'linear between knots, constant beyond the end knots; floor constant in mag',
              fit=jerr.FIT, nocol_prior=dict(centre='median over SCAs of the coloured-class knot values, same filter x axis', sd_k=jerr.HSK, centres=prior),
              bright_cut=cut, supersedes='v3_1211c error model (jerr_v2 Gaussian ML; SUPERSEDED, not adopted)', cells=cells)
    json.dump(em, open(out, 'w'), indent=1); log(f'wrote {out} ({len(cells)} cells); sha256 {hashlib.sha256(open(out, "rb").read()).hexdigest()[:16]}')
    # fit table
    F = []
    for k, c in cells.items():
        d, f, q = k.split('|')
        for a in ('x', 'y'):
            x = c[a]; F.append(dict(det=int(d[3:]), filt=f, cls=q, axis=a, n=x['n'], n_bins=x['n_bins'], floor_px=x['floor_px'], floor_mas=x['floor_px'] * PXMAS,
                                    kn1=x['knots'][0], kn2=x['knots'][1], kn3=x['knots'][2], k1=x['k'][0], k2=x['k'][1], k3=x['k'][2], k20=float(jerr.k_of_m(20.0, x['knots'], x['k'])),
                                    chi2_bins=x['chi2_bins'], floor0=x['at_bound']['floor0'], k_at_bound=bool(any(x['at_bound']['k_lo']) or any(x['at_bound']['k_hi'])),
                                    prior=x['prior'] is not None, converged=x['converged']))
    F = pd.DataFrame(F)
    # per-bin pulls with the new model
    R['cls'] = jerr.cls_of(R.col); vp = jerr.var_pix(em, R.det.to_numpy(), R.filt.to_numpy(), R.mag.to_numpy(), R.col.to_numpy(), R.x_err.to_numpy(), R.y_err.to_numpy())
    R['mb'] = np.floor(R.mag * 2) / 2; P = []
    for a, i in (('x', 0), ('y', 1)):
        R['z'] = R[f'rp{a}'] / np.sqrt(vp[:, i])
        g = R.groupby(['det', 'filt', 'cls', 'mb']).z
        T = pd.DataFrame(dict(n=g.size(), rz2=g.apply(lambda x: np.median(x * x) / jerr.MAD), tail=g.apply(lambda x: np.mean(np.abs(x) > 5)), mu=g.mean(), sd=g.std(),
                              rsd=g.apply(lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))))).reset_index()
        T['axis'] = a; P.append(T)
        F.loc[F.axis == a, 'rz2_all'] = F[F.axis == a].apply(lambda r_: np.median(R.z[(R.det == r_.det) & (R.filt == r_.filt) & (R.cls == r_.cls)] ** 2) / jerr.MAD, axis=1)
    P = pd.concat(P, ignore_index=True); P['mc'] = P.mb + 0.25; P['near_cut'] = P.mc < P.filt.map(cut) + 1.0
    # binned data (s2, C) + model variance for the figures
    Bt = []
    for k, tb in tabs.items():
        d, f, q = k.split('|');
        for a in ('x', 'y'):
            c = cells[k][a]
            for b, mc, n, s2, C in tb[a]:
                Bt.append(dict(det=int(d[3:]), filt=f, cls=q, axis=a, mb=b, mc=mc, n=int(n), s2_rob=s2, C=C, V_new=float(jerr.k_of_m(mc, c['knots'], c['k']) ** 2 * C + c['floor_px'] ** 2)))
    Bt = pd.DataFrame(Bt)
    kd = A[A.index('--kfdiag') + 1] if '--kfdiag' in A else None
    if kd:
        KP = pd.read_csv(RUN / 'gates' / f'{kd}_pulls.csv'); KP = KP[KP.variant == 'A'][['det', 'filt', 'cls', 'axis', 'mb', 'rz2', 'mu', 'rsd']]
        P = P.merge(KP.rename(columns={'rz2': 'rz2_kfA', 'mu': 'mu_kfA', 'rsd': 'rsd_kfA'}), on=['det', 'filt', 'cls', 'axis', 'mb'], how='left')
        KB = pd.read_csv(RUN / 'gates' / f'{kd}_bins.csv')[['det', 'filt', 'cls', 'axis', 'mb', 'V_A', 'V_p2', 'rz2_p2', 's2_gclip']]
        Bt = Bt.merge(KB, on=['det', 'filt', 'cls', 'axis', 'mb'], how='left')
        KF = pd.read_csv(RUN / 'gates' / f'{kd}_fit.csv'); KF = KF[KF.variant == 'A'][['det', 'filt', 'cls', 'axis', 'floor_mas', 'k20']]
        F = F.merge(KF.rename(columns={'floor_mas': 'floor_mas_kfA', 'k20': 'k20_kfA'}), on=['det', 'filt', 'cls', 'axis'], how='left')
    F.to_csv(oF, index=False); P.to_csv(oP, index=False); Bt.to_csv(RUN / 'gates' / f'kferr_{ver}_bins.csv', index=False)
    log(f'wrote {oF}, {oP}')
    pd.set_option('display.width', 250)
    log(f'floors < 1e-4 px: {int(F.floor0.sum())}; k at a bound: {int(F.k_at_bound.sum())}; not converged: {int((~F.converged).sum())}')
    print(F.groupby(['filt', 'cls', 'axis']).agg(floor_p10=('floor_mas', lambda x: x.quantile(.1)), floor_med=('floor_mas', 'median'), floor_p90=('floor_mas', lambda x: x.quantile(.9)),
          k1_med=('k1', 'median'), k2_med=('k2', 'median'), k3_med=('k3', 'median'), kn3_med=('kn3', 'median'), chi2=('chi2_bins', 'median'), rz2=('rz2_all', 'median')).round(3).to_string(), flush=True)
    Pn = P[P.n >= jerr.NMIN]
    log(f'per-bin rz2 (n >= {jerr.NMIN}): median {Pn.rz2.median():.3f}, 5-95% {Pn.rz2.quantile(.05):.2f}..{Pn.rz2.quantile(.95):.2f}; faint (mc > 23.5): median {Pn[Pn.mc > 23.5].rz2.median():.3f}, '
        f'5-95% {Pn[Pn.mc > 23.5].rz2.quantile(.05):.2f}..{Pn[Pn.mc > 23.5].rz2.quantile(.95):.2f}; near cut: {Pn[Pn.near_cut].rz2.median():.3f}')
    # bright bins (coordinator 12-12, Euclid finding: bright excess is ADDITIVE): per cell x axis x bin within 1.5 mag of the bright cut:
    # rz2, raw C, robust s2, excess over raw (s2 - C) and over the model (s2 - V_new), all in mas^2; no model change here
    Bb = Bt[Bt.mc < Bt.filt.map(cut) + 1.5].merge(P[['det', 'filt', 'cls', 'axis', 'mb', 'rz2']], on=['det', 'filt', 'cls', 'axis', 'mb'], how='left')
    for c_ in ('s2_rob', 'C', 'V_new'): Bb[f'{c_}_mas2'] = Bb[c_] * PXMAS ** 2
    Bb['excess_raw_mas2'] = Bb.s2_rob_mas2 - Bb.C_mas2; Bb['excess_model_mas2'] = Bb.s2_rob_mas2 - Bb.V_new_mas2; Bb['s2_over_C'] = Bb.s2_rob / Bb.C
    Bb.to_csv(RUN / 'gates' / f'kferr_{ver}_bright.csv', index=False)
    print('bright bins (centre < cut + 1.5): medians over SCAs per filter x class x axis x bin [mas^2]', flush=True)
    print(Bb.groupby(['filt', 'cls', 'axis', 'mc']).agg(nsca=('det', 'size'), rz2=('rz2', 'median'), C=('C_mas2', 'median'), s2=('s2_rob_mas2', 'median'), V=('V_new_mas2', 'median'),
          exc_raw=('excess_raw_mas2', 'median'), exc_model=('excess_model_mas2', 'median'), s2_over_C=('s2_over_C', 'median')).round(3).to_string(), flush=True)
    if '--compare' in A:
        p = A[A.index('--compare') + 1]; T = pd.DataFrame(jerr.compare(jerr.load(RUN / p), em))
        o = RUN / 'gates' / f'errmodel_{ver}_vs_{Path(p).stem.replace("errmodel_", "")}.csv'; T.to_csv(o, index=False)
        log(f'stability vs {p}: median k ratio {T.k_ratio_med.median():.4f} (5-95% {T.k_ratio_med.quantile(0.05):.4f}..{T.k_ratio_med.quantile(0.95):.4f}), '
            f'median floor diff {T.floor_diff_mas.median():.4f} mas (5-95% {T.floor_diff_mas.quantile(0.05):.3f}..{T.floor_diff_mas.quantile(0.95):.3f}) -> {o}')
    if '--figs' in A:
        figs(ver, Bt, F, P, cut, kd)


def figs(ver, Bt, F, P, cut, kd):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fd = RUN / 'figs'; TAG = f'kferr_{ver}'; NM = jerr.NMIN
    for f in sorted(Bt.filt.unique()):
        fo = fd / f'{TAG}_rz2_{f}.png'
        if fo.exists(): continue
        fig, ax = plt.subplots(3, 6, figsize=(30, 13), sharex=True, sharey=True); ax = ax.ravel()
        for d in range(1, 19):
            a = ax[d - 1]; a.set_title(f'WFI{d:02d}'); a.axhline(1, color='0.7'); a.axvspan(cut[f] - 0.3, cut[f] + 1.0, color='orange', alpha=0.12); a.axvspan(23.5, 26, color='0.5', alpha=0.08)
            for (q, axn), col in zip([('col', 'x'), ('col', 'y'), ('nocol', 'x'), ('nocol', 'y')], ['C0', 'C1', 'C2', 'C3']):
                p = P[(P.det == d) & (P.filt == f) & (P.cls == q) & (P.axis == axn) & (P.n >= NM)].sort_values('mb')
                if len(p): a.plot(p.mc, p.rz2, '-', color=col, lw=1.4, label=f'{q} {axn}: {ver} (3-knot robust)')
                if kd and len(p) and 'rz2_kfA' in p: a.plot(p.mc, p.rz2_kfA, ':', color=col, lw=1, label=f'{q} {axn}: {kd} linear-k (A)')
            a.set_ylim(0, 2.5); a.set_xlim(cut[f] - 0.3, 26)
            if d == 1: a.legend(fontsize=7)
        for a in ax[12:]: a.set_xlabel('Roman mag (AB)')
        for a in ax[::6]: a.set_ylabel('robust z^2 = median(r^2/V)/0.455')
        fig.suptitle(f'{TAG} {f}: per-bin robust z^2 (target 1) per SCA; solid = {ver} 3-knot piecewise-linear k (robust binned WLSQ), dotted = {kd} linear k (variant A); '
                     f'orange = within 1 mag of the bright cut {cut[f]}; grey = m > 23.5', fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(fo, dpi=75); plt.close(fig); print(fo)
    fo = fd / f'{TAG}_maps.png'
    if not fo.exists():
        fl = sorted(F.filt.unique()); fig, ax = plt.subplots(4, 4, figsize=(24, 21))
        for j, (q, axn) in enumerate([('col', 'x'), ('col', 'y'), ('nocol', 'x'), ('nocol', 'y')]):
            for i, (val, vmax, lab) in enumerate((('floor_mas', 2.0, 'floor [mas]'), ('k1', 3.0, 'k at knot 1 (bright cut)'), ('k2', 3.0, 'k at knot 2 (21.0)'), ('k3', 3.0, 'k at knot 3 (faint limit)'))):
                M = F[(F.cls == q) & (F.axis == axn)].pivot_table(index='det', columns='filt', values=val).reindex(index=range(1, 19), columns=fl)
                im = ax[i, j].imshow(M.to_numpy(), aspect='auto', vmin=0, vmax=vmax, cmap='viridis')
                for (y_, x_), v in np.ndenumerate(M.to_numpy()):
                    if np.isfinite(v): ax[i, j].text(x_, y_, f'{v:.2f}', ha='center', va='center', fontsize=6, color='w' if v < vmax * 0.6 else 'k')
                ax[i, j].set_xticks(range(len(fl))); ax[i, j].set_xticklabels(fl); ax[i, j].set_yticks(range(18)); ax[i, j].set_yticklabels([f'WFI{d:02d}' for d in range(1, 19)], fontsize=7)
                ax[i, j].set_title(f'{lab}: {q} {axn}'); plt.colorbar(im, ax=ax[i, j])
        fig.suptitle(f'{TAG}: per SCA x filter floor [mas, 110 mas/px] and k at the 3 knots (detector frame cells)', fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(fo, dpi=75); plt.close(fig); print(fo)
    for d in (1, 10):
        fo = fd / f'{TAG}_fits_WFI{d:02d}.png'
        if fo.exists(): continue
        fl = sorted(Bt.filt.unique()); fig, ax = plt.subplots(4, len(fl), figsize=(4 * len(fl), 15), sharex='col')
        for j, f in enumerate(fl):
            for i, (q, axn) in enumerate([('col', 'x'), ('col', 'y'), ('nocol', 'x'), ('nocol', 'y')]):
                a = ax[i, j]; b = Bt[(Bt.det == d) & (Bt.filt == f) & (Bt.cls == q) & (Bt.axis == axn)].sort_values('mc')
                if b.empty: a.set_visible(False); continue
                a.axvspan(cut[f] - 0.3, cut[f] + 1.0, color='orange', alpha=0.12)
                a.errorbar(b.mc, b.s2_rob * PXMAS ** 2, yerr=b.s2_rob * PXMAS ** 2 * 1.66 / np.sqrt(b.n), fmt='o', ms=3, color='k', label='robust s2 (median r^2/0.455)')
                a.plot(b.mc, b.V_new * PXMAS ** 2, '-', color='C0', lw=1.5, label=f'{ver} 3-knot robust')
                if 'V_A' in b: a.plot(b.mc, b.V_A * PXMAS ** 2, '--', color='C2', label=f'{kd} linear-k (A)')
                if 'V_p2' in b: a.plot(b.mc, b.V_p2 * PXMAS ** 2, '-', color='C3', lw=0.8, label='1211c p2 jerr_v2 (SUPERSEDED)')
                a.plot(b.mc, b.C * PXMAS ** 2, ':', color='0.6', label='raw variance C (median)')
                r = F[(F.det == d) & (F.filt == f) & (F.cls == q) & (F.axis == axn)]
                if len(r):
                    for kn in (r.kn1.iloc[0], r.kn2.iloc[0], r.kn3.iloc[0]): a.axvline(kn, color='C0', lw=0.5, ls='--')
                a.set_yscale('log'); a.set_title(f'{f} {q} {axn}', fontsize=9); a.set_xlim(cut[f] - 0.3, 26)
                if i == 3: a.set_xlabel('Roman mag')
                if j == 0: a.set_ylabel('variance [mas^2]')
                if i == 0 and j == 0: a.legend(fontsize=6)
        fig.suptitle(f'{TAG} WFI{d:02d}: binned robust residual variance vs error models (detector axes; dashed verticals = knots; orange = within 1 mag of the cut)', fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(fo, dpi=70); plt.close(fig); print(fo)


if __name__ == '__main__':
    main()
