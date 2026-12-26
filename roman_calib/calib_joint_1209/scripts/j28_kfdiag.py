"""j28 (12-11, kfdiag_1211c, read-only diagnostic): is the bright-end k of the jerr_v2 pass-2 model (gates/errmodel_1211c_p2.json, Gaussian ML
with 5-sigma self-clip) a TAIL artefact or a real excess?  And the Euclid cam16 kf_fit2 robust binned form on the same rows.
Rows: out/<tag>_rows.parquet (pass-1 camera fit full_1211c1), Roman-only, used (the rows j23b fitted); leverage-corrected detector-pixel
residuals rpx, rpy; raw variances x_err^2, y_err^2.  Per SCA x filter x colour class (col / nocol) x detector axis, never pooled.
(1) per 0.5-mag bin: n; robust variance s2_rob = median(r^2) / 0.45494 (Gaussian-equivalent, tail-insensitive); the clipped second moment
    s2_gclip = mean(r^2 | r^2 < 25 V_p2) (what a Gaussian ML with 5-sigma self-clip fits); the p2 model variance V_p2 (bin mean);
    tail fractions |r| > 5 sqrt(s2_rob) and |r| > 5 sqrt(V_p2); per-bin k-equivalents.
(2) kf_fit2 form: weighted LSQ of s2_rob = k(m)^2 C + f^2 over bins with n >= 40, C = median raw variance of the bin, error s2 1.66 / sqrt(n),
    k(m) = k0 + k1 (m - 20) clamped to the fitted bin-centre range, k >= 0.05, f >= 0 (px); colourless class: weak Gaussian prior on (k0, k1)
    toward the SAME SCA x filter x axis coloured-class fit (widths 0.3, 0.1 / mag).  Two variants: A = all bins, B = bins with centre
    >= bright cut + 1 mag only (the saturation-onset regime, centre < cut + 1, is a systematic, not noise: always flagged near_cut).
    Adequacy per bin: robust z^2 = median(r^2 / V) / 0.45494 (target 1), tail |z| > 5; pulls r / sqrt(V): mean, sd, robust sd per bin.
usage: j28_kfdiag.py <rows tag> <errmodel json>      writes gates/kfdiag_1211c_{bins,fit,pulls}.csv, figs/kfdiag_1211c_*.png (never overwrites)."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jerr_v2 as jerr

RUN = Path(__file__).resolve().parent.parent
TAG = 'kfdiag_1211c'; MAD = 0.45494; NMIN = 40; HS0, HS1 = 0.3, 0.1; PXMAS = 110.0


def kfun(p, m, lo, hi):
    return np.maximum(p[0] + p[1] * (np.clip(m, lo, hi) - 20.0), 0.05)


def fit(B, prior=None):
    mc = B.mc.values; lo, hi = mc.min(), mc.max(); sig = B.s2_rob.values * 1.66 / np.sqrt(B.n.values)
    def res(p):
        r = (kfun(p, mc, lo, hi) ** 2 * B.C.values + p[2] ** 2 - B.s2_rob.values) / sig
        return r if prior is None else np.r_[r, (p[0] - prior[0]) / HS0, (p[1] - prior[1]) / HS1]
    s = least_squares(res, x0=[1.2, 0.0, 0.01], bounds=([0.05, -2, 0], [50, 2, 1.0]))
    return s.x, lo, hi, float(np.mean(s.fun[:len(B)] ** 2))


def main():
    tag, emp = sys.argv[1], sys.argv[2]
    outs = [RUN / 'gates' / f'{TAG}_{t}.csv' for t in ('bins', 'fit', 'pulls')]
    if any(o.exists() for o in outs): raise SystemExit('kfdiag outputs exist')
    EM = jerr.load(RUN / emp); cut = json.load(open(RUN / 'gates' / 'bright_cut_1211.json'))['adopted']
    R = pd.read_parquet(RUN / 'out' / f'{tag}_rows.parquet', columns=['det', 'filt', 'mag', 'col', 'is_gaia', 'used', 'rpx', 'rpy', 'x_err', 'y_err'])
    n_all = len(R[~R.is_gaia]); n_clip = int((~R.used & ~R.is_gaia).sum())
    R = R[R.used & ~R.is_gaia].reset_index(drop=True)
    R['cls'] = jerr.cls_of(R.col)
    vp = jerr.var_pix(EM, R.det.to_numpy(), R.filt.to_numpy(), R.mag.to_numpy(), R.col.to_numpy(), R.x_err.to_numpy(), R.y_err.to_numpy())
    R['vpx'], R['vpy'] = vp[:, 0], vp[:, 1]
    R['mb'] = np.floor(R.mag * 2) / 2; R['cut'] = R.filt.map(cut).astype(float)
    print(f'{tag}: Roman-only rows {n_all:,}; clipped by the camera fit {n_clip:,} ({n_clip / n_all:.2%}, never seen by the error fit); used {len(R):,}', flush=True)
    bins, fits, pulls = [], [], []
    G = R.groupby(['det', 'filt', 'cls']).indices
    order = sorted(G, key=lambda k: (k[0], k[1], k[2] != 'col'))          # col before nocol (prior)
    colfit = {}
    for (d, f, q) in order:
        S = R.iloc[G[(d, f, q)]]; c0 = float(S.cut.iloc[0])
        for a in ('x', 'y'):
            r = S[f'rp{a}'].to_numpy(); C = S[f'{a}_err'].to_numpy() ** 2; V2 = S[f'vp{a}'].to_numpy()
            Bd = pd.DataFrame(dict(mb=S.mb.to_numpy(), r2=r * r, C=C, V2=V2))
            Bd['in5'] = Bd.r2 < 25 * Bd.V2
            B = Bd.groupby('mb').agg(n=('r2', 'size'), s2_rob=('r2', lambda x: np.median(x) / MAD), s2_mean=('r2', 'mean'), C=('C', 'median'), V_p2=('V2', 'mean')).reset_index()
            B['s2_gclip'] = Bd[Bd.in5].groupby('mb').r2.mean().reindex(B.mb).to_numpy()
            B['tail_p2'] = Bd.groupby('mb').in5.apply(lambda x: 1 - x.mean()).reindex(B.mb).to_numpy()
            rob = B.set_index('mb').s2_rob
            B['tail_rob'] = Bd.assign(s=Bd.mb.map(rob)).groupby('mb').apply(lambda h: float(np.mean(h.r2 > 25 * h.s))).reindex(B.mb).to_numpy()
            B['mc'] = B.mb + 0.25; B['near_cut'] = B.mc < c0 + 1.0
            Bf = B[B.n >= NMIN]
            for var, Bv in (('A', Bf), ('B', Bf[~Bf.near_cut])):
                if len(Bv) < 3:
                    fits.append(dict(det=d, filt=f, cls=q, axis=a, variant=var, n_bins=len(Bv), ok=False)); continue
                pr = colfit.get((d, f, a, var)) if q == 'nocol' else None
                p, lo, hi, chi2 = fit(Bv, pr)
                if q == 'col': colfit[(d, f, a, var)] = (p[0], p[1])
                V = kfun(p, S.mag.to_numpy(), lo, hi) ** 2 * C + p[2] ** 2; z = r / np.sqrt(V)
                Z = pd.DataFrame(dict(mb=S.mb.to_numpy(), z=z)).groupby('mb').agg(rz2=('z', lambda x: np.median(x * x) / MAD), tail=('z', lambda x: np.mean(np.abs(x) > 5)),
                                                                                   mu=('z', 'mean'), sd=('z', 'std'), rsd=('z', lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))))
                B[f'V_{var}'] = kfun(p, B.mc.to_numpy(), lo, hi) ** 2 * B.C + p[2] ** 2
                for mb_, zz in Z.iterrows():
                    pulls.append(dict(det=d, filt=f, cls=q, axis=a, variant=var, mb=mb_, n=int((S.mb == mb_).sum()), near_cut=bool(mb_ + 0.25 < c0 + 1.0), **zz.to_dict()))
                fits.append(dict(det=d, filt=f, cls=q, axis=a, variant=var, ok=True, n=len(S), n_bins=len(Bv), k0=p[0], k1=p[1], floor_px=p[2], floor_mas=p[2] * PXMAS,
                                 m_lo=lo, m_hi=hi, k_lo=float(kfun(p, lo, lo, hi)), k_hi=float(kfun(p, hi, lo, hi)), k20=float(kfun(p, 20.0, lo, hi)), chi2_bins=chi2,
                                 prior=pr is not None, floor_at0=bool(p[2] < 1e-3), k_at_bound=bool(kfun(p, lo, lo, hi) <= 0.0501 or kfun(p, hi, lo, hi) <= 0.0501 or abs(p[1]) > 1.99),
                                 rz2_all=float(np.median(z * z) / MAD), tail_all=float(np.mean(np.abs(z) > 5))))
            # p2 robust z2 per bin
            z2p = r * r / V2
            Zp = pd.DataFrame(dict(mb=S.mb.to_numpy(), z2=z2p)).groupby('mb').z2.apply(lambda x: np.median(x) / MAD)
            B['rz2_p2'] = Zp.reindex(B.mb).to_numpy()
            # per-bin k equivalents (floor from variant A of this cell if available)
            fa = [x for x in fits if (x['det'], x['filt'], x['cls'], x['axis'], x['variant']) == (d, f, q, a, 'A') and x.get('ok')]
            f2 = fa[0]['floor_px'] ** 2 if fa else 0.0
            B['k_rob_bin'] = np.sqrt(np.clip(B.s2_rob - f2, 0, None) / B.C); B['k_gclip_bin'] = np.sqrt(np.clip(B.s2_gclip - f2, 0, None) / B.C)
            kd = {int(t): float(v) for t, v in EM['cells'].get(f'WFI{d:02d}|{f}|{q}', {}).get(a, {}).get('k', {}).items()}
            B['k_p2'] = jerr.k_of_m(B.mc, sorted(kd), [kd[t] for t in sorted(kd)]) if kd else np.nan
            for rr in B.itertuples(index=False):
                bins.append(dict(det=d, filt=f, cls=q, axis=a, cut=c0, **rr._asdict()))
    Bt, Ft, Pt = pd.DataFrame(bins), pd.DataFrame(fits), pd.DataFrame(pulls)
    Bt.to_csv(outs[0], index=False); Ft.to_csv(outs[1], index=False); Pt.to_csv(outs[2], index=False)
    figs(Bt, Ft, Pt, cut)


def figs(Bt, Ft, Pt, cut):
    fd = RUN / 'figs'
    for f in sorted(Bt.filt.unique()):
        fo = fd / f'{TAG}_rz2_{f}.png'
        if fo.exists(): continue
        fig, ax = plt.subplots(3, 6, figsize=(30, 13), sharex=True, sharey=True); ax = ax.ravel()
        for d in range(1, 19):
            a = ax[d - 1]; a.set_title(f'WFI{d:02d}'); a.axhline(1, color='0.7'); a.axvspan(0, cut[f] + 1.0, color='orange', alpha=0.12)
            for (q, axn), col in zip([('col', 'x'), ('col', 'y'), ('nocol', 'x'), ('nocol', 'y')], ['C0', 'C1', 'C2', 'C3']):
                b = Bt[(Bt.det == d) & (Bt.filt == f) & (Bt.cls == q) & (Bt.axis == axn) & (Bt.n >= NMIN)]
                p = Pt[(Pt.det == d) & (Pt.filt == f) & (Pt.cls == q) & (Pt.axis == axn) & (Pt.variant == 'A') & (Pt.n >= NMIN)]
                if len(b): a.plot(b.mc, b.rz2_p2, '--', color=col, lw=1, label=f'{q} {axn}: p2 (jerr_v2 Gaussian ML)')
                if len(p): a.plot(p.mb + 0.25, p.rz2, '-', color=col, lw=1.3, label=f'{q} {axn}: kf_fit2 robust (A)')
            a.set_ylim(0, 2.5); a.set_xlim(cut[f] - 0.3, 26)
            if d == 1: a.legend(fontsize=7)
        for a in ax[12:]: a.set_xlabel('Roman mag (AB)')
        for a in ax[::6]: a.set_ylabel('robust z^2 = median(r^2/V)/0.455')
        fig.suptitle(f'{TAG} {f}: per-bin robust z^2 (target 1) per SCA, pass-1 CAL residuals (full_1211c1, Roman-only used rows); dashed = p2 jerr_v2 model, '
                     f'solid = kf_fit2 robust linear-k fit; orange = within 1 mag of the bright cut {cut[f]} (saturation onset, systematic)', fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(fo, dpi=75); plt.close(fig); print(fo)
    # floor / k maps
    fo = fd / f'{TAG}_maps.png'
    if not fo.exists():
        FA = Ft[(Ft.variant == 'A') & Ft.ok]; fl = sorted(FA.filt.unique())
        fig, ax = plt.subplots(2, 4, figsize=(24, 11))
        for j, (q, axn) in enumerate([('col', 'x'), ('col', 'y'), ('nocol', 'x'), ('nocol', 'y')]):
            for i, (val, vmax, lab) in enumerate((('floor_mas', 2.0, 'floor [mas]'), ('k20', 2.0, 'k at m = 20'))):
                M = FA[(FA.cls == q) & (FA.axis == axn)].pivot_table(index='det', columns='filt', values=val).reindex(index=range(1, 19), columns=fl)
                im = ax[i, j].imshow(M.to_numpy(), aspect='auto', vmin=0, vmax=vmax, cmap='viridis')
                for (y_, x_), v in np.ndenumerate(M.to_numpy()):
                    if np.isfinite(v): ax[i, j].text(x_, y_, f'{v:.2f}', ha='center', va='center', fontsize=6, color='w' if v < vmax * 0.6 else 'k')
                ax[i, j].set_xticks(range(len(fl))); ax[i, j].set_xticklabels(fl); ax[i, j].set_yticks(range(18)); ax[i, j].set_yticklabels([f'WFI{d:02d}' for d in range(1, 19)], fontsize=7)
                ax[i, j].set_title(f'{lab}: {q} {axn}'); plt.colorbar(im, ax=ax[i, j])
        fig.suptitle(f'{TAG}: kf_fit2 robust fit (variant A, all bins) per SCA x filter: floor [mas, 110 mas/px] and k(20)', fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(fo, dpi=80); plt.close(fig); print(fo)
    # data vs both fits for 2 SCAs
    for d in (1, 10):
        fo = fd / f'{TAG}_fits_WFI{d:02d}.png'
        if fo.exists(): continue
        fl = sorted(Bt.filt.unique()); fig, ax = plt.subplots(4, len(fl), figsize=(4 * len(fl), 15), sharex='col')
        for j, f in enumerate(fl):
            for i, (q, axn) in enumerate([('col', 'x'), ('col', 'y'), ('nocol', 'x'), ('nocol', 'y')]):
                a = ax[i, j]; b = Bt[(Bt.det == d) & (Bt.filt == f) & (Bt.cls == q) & (Bt.axis == axn) & (Bt.n >= 10)]
                if b.empty: a.set_visible(False); continue
                a.axvspan(0, cut[f] + 1.0, color='orange', alpha=0.12)
                a.errorbar(b.mc, b.s2_rob * PXMAS ** 2, yerr=b.s2_rob * PXMAS ** 2 * 1.66 / np.sqrt(b.n), fmt='o', ms=3, color='k', label='robust s2 (median r^2/0.455)')
                a.plot(b.mc, b.s2_gclip * PXMAS ** 2, 's', ms=3, mfc='none', color='0.5', label='clipped mean r^2 (Gaussian ML target)')
                a.plot(b.mc, b.V_p2 * PXMAS ** 2, '-', color='C3', label='p2 jerr_v2 model')
                if 'V_A' in b: a.plot(b.mc, b.V_A * PXMAS ** 2, '-', color='C0', label='kf_fit2 robust (A)')
                if 'V_B' in b: a.plot(b.mc, b.V_B * PXMAS ** 2, '--', color='C2', label='kf_fit2 robust (B, no near-cut bins)')
                a.plot(b.mc, b.C * PXMAS ** 2, ':', color='0.6', label='raw variance C (median)')
                a.set_yscale('log'); a.set_title(f'{f} {q} {axn}', fontsize=9)
                if i == 3: a.set_xlabel('Roman mag')
                if j == 0: a.set_ylabel('variance [mas^2]')
                if i == 0 and j == 0: a.legend(fontsize=6)
        fig.suptitle(f'{TAG} WFI{d:02d}: binned residual variance vs both error-model fits (pass-1 CAL rows; detector axes; orange = within 1 mag of the cut)', fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(fo, dpi=70); plt.close(fig); print(fo)


if __name__ == '__main__':
    main()
