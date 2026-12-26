"""j19 (12-10, coordinator: colour diagnostic): SIGNED residual vs native Roman colour (F087 - F146) at FIXED magnitude, per SCA x filter,
for one or more CAL fits on the same rows (e.g. test7_L and test8_L).  Read-only; never overwrites.
Rows: out/<tag>_rows.parquet (CAL rows in jprep order, used, Roman-only, leverage-corrected residuals, own keys) -- in-sample for the
camera, but test7_L has no colour term, so a colour trend at fixed magnitude there is a missing-term signature; Gaia rows also shown
(class 'gaia').  Residuals mapped to the detector frame (mas along the SCA pixel axes) with the row Jacobian M from jprep.
Per SCA x filter x 1-mag bin x axis: weighted LS slope d(res)/d(colour) [mas/mag] with its error, and binned means in colour quintiles.
Outputs gates/coldiag_<tags>.csv, figs/coldiag_<tags>_<F>_<cls>.png.
usage: j19_colour_diag.py <set> <tag1> [<tag2> ...]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jprep, roman_wfi as RW

RUN = Path(__file__).resolve().parent.parent
MB = [(18, 19), (19, 20), (20, 21), (21, 22), (22, 23)]


def main():
    S, tags = sys.argv[1], sys.argv[2:]; nm = '_'.join(tags)
    out = RUN / 'gates' / f'coldiag_{nm}.csv'
    if out.exists(): raise SystemExit(f'{out} exists')
    P = jprep.load([S], ['CAL'], cell_target=None, log=print)
    D = P['D']; Minv = np.linalg.inv(D['M']); s = np.sqrt(np.abs(np.linalg.det(D['M']))); col = D['col']
    rows, B = [], {}
    for t in tags:
        R = pd.read_parquet(RUN / 'out' / f'{t}_rows.parquet', columns=['key', 'used', 'is_gaia', 'ex', 'ey', 'lev', 'mag', 'filt', 'det'])
        if len(R) != len(P['X']) or not (R.key.to_numpy() == P['X'].key.to_numpy()).all():
            raise SystemExit(f'{t}: rows not in jprep order')
        c = np.where(R.is_gaia, 1.0, np.sqrt(np.clip(1 - R.lev / 2, 0.05, 1)))
        e = np.c_[R.ex, R.ey] / np.asarray(c)[:, None]; ed = np.einsum('nij,nj->ni', Minv, e) * s[:, None]
        T = pd.DataFrame(dict(det=R.det, filt=R.filt, mag=R.mag, col=col, cls=np.where(R.is_gaia, 'gaia', 'self'), rx=ed[:, 0], ry=ed[:, 1]))
        T = T[R.used.to_numpy() & np.isfinite(T.col)]
        for (f, d, cl), h in T.groupby(['filt', 'det', 'cls']):
            for lo, hi in MB:
                g = h[(h.mag >= lo) & (h.mag < hi)]
                if len(g) < 30: continue
                q = np.quantile(g.col, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]); ib = np.clip(np.digitize(g.col, q[1:-1]), 0, 4)
                for ax, v in (('x', g.rx), ('y', g.ry)):
                    A = np.c_[np.ones(len(g)), g.col - g.col.median()]; co, *_ = np.linalg.lstsq(A, v, rcond=None)
                    r = v - A @ co; cov = np.linalg.inv(A.T @ A) * np.var(r); bm = pd.Series(v.to_numpy()).groupby(ib).mean()
                    rows.append(dict(tag=t, cls=cl, filt=f, det=d, mbin=f'{lo}-{hi}', axis=ax, n=len(g), slope=co[1], slope_err=np.sqrt(cov[1, 1]),
                                     col_span=q[-2] - q[1], **{f'mean_q{i}': bm.get(i, np.nan) for i in range(5)}, **{f'col_q{i}': np.median(g.col[ib == i]) for i in range(5)}))
    Rr = pd.DataFrame(rows); Rr.to_csv(out, index=False); print(out)
    for f in ('F146', 'F087'):
        for cl in ('self', 'gaia'):
            h = Rr[(Rr.filt == f) & (Rr.cls == cl)]
            if not len(h): continue
            po = RUN / 'figs' / f'coldiag_{nm}_{f}_{cl}.png'
            if po.exists(): continue
            fig, axs = plt.subplots(3, 6, figsize=(26, 12), sharex=True, sharey=True); axs = axs.ravel()
            cmap = plt.get_cmap('viridis')
            for d in range(1, 19):
                ax = axs[d - 1]; g = h[h.det == d]
                for j, (lo, hi) in enumerate(MB):
                    for ti, t in enumerate(tags):
                        for axis, ls in (('x', '-'), ('y', '--')):
                            r = g[(g.mbin == f'{lo}-{hi}') & (g.tag == t) & (g.axis == axis)]
                            if not len(r): continue
                            r = r.iloc[0]
                            ax.plot([r[f'col_q{i}'] for i in range(5)], [r[f'mean_q{i}'] for i in range(5)], ls, color=cmap(j / (len(MB) - 1)),
                                    alpha=1.0 if ti == len(tags) - 1 else 0.35, lw=1.6 if ti == len(tags) - 1 else 1.0,
                                    label=f'{t} {lo}-{hi} {axis}' if d == 1 else None)
                ax.axhline(0, color='0.5', lw=0.5); ax.set_title(f'WFI{d:02d}  n={int(g[(g.tag == tags[-1]) & (g.axis == "x")].n.sum())}', fontsize=9)
                ax.grid(alpha=0.3)
            for ax in axs[12:]: ax.set_xlabel(f'{RW.COLOUR["name"]} (colour-quintile medians)')
            for ax in axs[::6]: ax.set_ylabel('mean signed residual [mas], detector frame')
            axs[0].legend(fontsize=5.5, ncol=2); axs[0].set_ylim(-4, 4)
            fig.suptitle(f'{f} {cl} rows ({S} CAL, used; Roman-only = own keys, leverage-corrected): signed residual vs colour at fixed magnitude '
                         f'(colour = mag bin; solid x, dashed y; faint = {", ".join(tags[:-1])}, bold = {tags[-1]})', fontsize=11)
            fig.tight_layout(); fig.savefig(po, dpi=90); plt.close(fig); print(po)


if __name__ == '__main__':
    main()
