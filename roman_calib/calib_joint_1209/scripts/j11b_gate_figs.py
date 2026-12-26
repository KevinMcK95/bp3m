"""j11b (12-11): j11 split by colour class (j09h cells column ccls: col / nocol); file names carry the class.  j11 text:
j11: gate summary figures from gates/<gtag>_cells.csv, per detector (never pooled) x magnitude bin, one figure per
(class, set, filter): rows = models, columns = (pull mu, pull sigma, RSD mas); each panel a SCA x mag-bin map with cell counts >= 10.
usage: j11_gate_figs.py <gtag>; writes figs/<gtag>_<cls>_<set>_<filt>.png (never overwrites)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

RUN = Path(__file__).resolve().parent.parent


def main():
    g = sys.argv[1]; C = pd.read_csv(RUN / 'gates' / f'{g}_cells.csv'); od = RUN / 'figs'; od.mkdir(exist_ok=True)
    C['rsd'] = np.hypot(C.rsd_x, C.rsd_y) / np.sqrt(2)
    models = sorted(C.model.unique())
    if 'ccls' not in C: C['ccls'] = 'all'
    for (cls, st, f, q), h in C.groupby(['cls', 'set', 'filt', 'ccls']):
        out = od / f'{g}_{cls}_{st}_{f}_{q}.png'
        if out.exists():
            raise SystemExit(f'{out} exists')
        mb = np.arange(h.mbin.min(), h.mbin.max() + 1)
        fig, ax = plt.subplots(len(models), 5, figsize=(22, 2.6 + 3.2 * len(models)), squeeze=False)
        for i, m in enumerate(models):
            hm = h[h.model == m]
            for j, (col, cm, lim, lab) in enumerate((('pull_mu_x', 'RdBu_r', (-1, 1), 'pull mean x (signed)'), ('pull_mu_y', 'RdBu_r', (-1, 1), 'pull mean y (signed)'),
                                                      ('pull_sd', 'RdBu_r', (0, 2), 'pull sigma'),
                                                      ('rsd', 'viridis', (0, np.nanpercentile(h.rsd, 95)), 'RSD per axis [mas]'), ('n', 'Greys', (0, np.nanpercentile(h.n, 95)), 'n detections'))):
                A = np.full((18, len(mb)), np.nan)
                for _, r in hm.iterrows():
                    A[int(r.det) - 1, int(r.mbin - mb[0])] = r[col]
                im = ax[i, j].imshow(A, origin='lower', aspect='auto', cmap=cm, vmin=lim[0], vmax=lim[1],
                                     extent=(mb[0] - 0.5, mb[-1] + 0.5, 0.5, 18.5))
                for (d, k), v in np.ndenumerate(A):
                    if np.isfinite(v):
                        ax[i, j].text(mb[k], d + 1, f'{v:.2f}' if j < 3 else (f'{v:.1f}' if j == 3 else f'{v:.0f}'), ha='center', va='center', fontsize=6)
                ax[i, j].set_title(f'{m}\n{lab}', fontsize=8); ax[i, j].set_xlabel('Roman mag bin (AB)'); ax[i, j].set_ylabel('SCA (WFI)')
                plt.colorbar(im, ax=ax[i, j], fraction=0.046)
        fig.suptitle(f'{g}: TEST {cls} residuals, set {st}, {f}, colour class {q} (per SCA x magnitude bin; cells with n >= 10; pulls in detector x / y)', fontsize=10)
        fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)
        print(out)


if __name__ == '__main__':
    main()
