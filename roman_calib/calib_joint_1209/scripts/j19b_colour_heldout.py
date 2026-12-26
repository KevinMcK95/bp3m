"""j19b (12-10): HELD-OUT colour vs magnitude diagnostic from j17c BEFORE/MODEL/AFTER rows (Gaia held-out detections on TEST images,
detector-frame mas).  For two cameras on the same rows (e.g. test9_Q vs test9c_Q on Qv TEST): per SCA x filter x 1-mag bin x axis, the
slope of the AFTER residual vs native colour (F087 - F146) [mas/mag] with its error, and colour-quintile means.  Rows without colour are
counted (fraction reported per SCA x filter x mag bin) but cannot enter a slope.  Read-only; never overwrites.
usage: j19b_colour_heldout.py <rows A.parquet> <rows B.parquet> <label A> <label B> <out stem>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

RUN = Path(__file__).resolve().parent.parent
MB = [(17, 18), (18, 19), (19, 20), (20, 21)]


def slopes(T, lab):
    out = []
    for (f, d), h in T.groupby(['filt', 'det']):
        for lo, hi in MB:
            g0 = h[(h.mag >= lo) & (h.mag < hi)]; g = g0[np.isfinite(g0.col)]
            rec = dict(cam=lab, filt=f, det=d, mbin=f'{lo}-{hi}', n_all=len(g0), frac_no_colour=1 - len(g) / max(len(g0), 1))
            if len(g) < 40:
                out.append(rec); continue
            q = np.quantile(g.col, [0.2, 0.4, 0.6, 0.8]); ib = np.digitize(g.col, q)
            for ax, v in (('x', g.nx.to_numpy()), ('y', g.ny.to_numpy())):
                A = np.c_[np.ones(len(g)), g.col - g.col.median()]; co, *_ = np.linalg.lstsq(A, v, rcond=None)
                cov = np.linalg.inv(A.T @ A) * np.var(v - A @ co)
                rec.update({f'slope_{ax}': co[1], f'err_{ax}': np.sqrt(cov[1, 1]), f'mean_{ax}': v.mean(),
                            **{f'q{i}_{ax}': v[ib == i].mean() for i in range(5)}})
            rec.update({f'colq{i}': np.median(g.col[ib == i]) for i in range(5)}, n=len(g))
            out.append(rec)
    return out


def main():
    pa, pb, la, lb, stem = sys.argv[1:6]
    out = RUN / 'gates' / f'colheld_{stem}.csv'
    if out.exists(): raise SystemExit(f'{out} exists')
    R = pd.DataFrame(slopes(pd.read_parquet(pa), la) + slopes(pd.read_parquet(pb), lb)); R.to_csv(out, index=False); print(out)
    for f in ('F146', 'F087'):
        po = RUN / 'figs' / f'colheld_{stem}_{f}.png'
        h = R[(R.filt == f) & R.n.notna()]
        if po.exists() or not len(h): continue
        fig, axs = plt.subplots(3, 6, figsize=(26, 12), sharex=True, sharey=True); axs = axs.ravel(); cm = plt.get_cmap('viridis')
        for d in range(1, 19):
            ax = axs[d - 1]; g = h[h.det == d]
            for j, (lo, hi) in enumerate(MB):
                for lab, al, lw in ((la, 0.35, 1.0), (lb, 1.0, 1.7)):
                    r = g[(g.mbin == f'{lo}-{hi}') & (g.cam == lab)]
                    if not len(r): continue
                    r = r.iloc[0]
                    for axn, ls in (('x', '-'), ('y', '--')):
                        ax.plot([r[f'colq{i}'] for i in range(5)], [r[f'q{i}_{axn}'] for i in range(5)], ls, color=cm(j / (len(MB) - 1)), alpha=al, lw=lw,
                                label=f'{lab} {lo}-{hi} {axn}' if d == 1 else None)
            ax.axhline(0, color='0.5', lw=0.5); ax.grid(alpha=0.3)
            ax.set_title(f'WFI{d:02d}  n={int(g[g.cam == lb].n.sum()) if len(g) else 0}', fontsize=9)
        for ax in axs[12:]: ax.set_xlabel('F087-F146 (colour-quintile medians)')
        for ax in axs[::6]: ax.set_ylabel('mean signed AFTER residual [mas], detector frame')
        axs[0].legend(fontsize=5.5, ncol=2); axs[0].set_ylim(-4, 4)
        fig.suptitle(f'{f}: HELD-OUT Gaia AFTER residual vs colour at fixed magnitude ({stem}); colour = mag bin; solid x, dashed y; faint = {la}, bold = {lb}', fontsize=11)
        fig.tight_layout(); fig.savefig(po, dpi=90); plt.close(fig); print(po)


if __name__ == '__main__':
    main()
