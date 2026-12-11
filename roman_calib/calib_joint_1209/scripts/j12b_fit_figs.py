"""j12: summary figures of a CAL fit out/<tag>: (1) camera map (shared map + REF filter: camera_dpix on a grid, per SCA, in focal-plane
layout, arrows x 1000); (2) per filter: SCA x magnitude-bin maps of in-sample (CAL) RSD [mas] and pull sigma, Roman-only and Gaia rows
separately (never pooled over detectors).  usage: j12_fit_figs.py <tag>; writes figs/<tag>_*.png (never overwrites)."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jsolve_v2 as jsolve, roman_wfi as RW

RUN = Path(__file__).resolve().parent.parent
rs = lambda a: float(1.4826 * np.median(np.abs(a - np.median(a)))) if len(a) else np.nan


def main():
    tag = sys.argv[1]; od = RUN / 'figs'; od.mkdir(exist_ok=True)
    cam = json.load(open(RUN / 'out' / f'{tag}.json')); T = np.asarray(cam['theta'])
    tb = {b: T[s0:s0 + n].tolist() for b, s0, n in cam['blocks']}
    out = od / f'{tag}_camera_map.png'
    if out.exists(): raise SystemExit(f'{out} exists')
    R = pd.read_parquet(RUN / 'out' / f'{tag}_rows.parquet')
    cen = R.groupby('det')[['fx', 'fy']].median()
    g = np.linspace(100, 3988, 9); xx, yy = np.meshgrid(g, g); xx, yy = xx.ravel(), yy.ravel(); n = len(xx)
    JP = RW.jpix_sca()
    fig, axs = plt.subplots(1, 3, figsize=(21, 6.5))
    for ax, (lab, mode) in zip(axs, (('F146, mag 19, shared camera (no e1)', 'base'), ('e1 total = reference-file (BAM 0009 - 0012) + fitted residual', 'e1tot'), ('e1 fitted residual only', 'e1'))):
        P_, V_, L_ = [], [], []
        for d in range(1, 19):
            if d not in cen.index: continue
            args = (xx, yy, np.full(n, d - 1), np.full(n, RW.FILTERS.index('F146')), np.zeros(n), np.zeros(n), np.full(n, 19.0), np.full(n, np.nan))
            dx = jsolve.camera_dpix(cam['cfg'], tb, *args, np.full(n, mode != 'base'))
            if mode != 'base': dx = dx - jsolve.camera_dpix(cam['cfg'], tb, *args, np.zeros(n, bool))
            if mode == 'e1tot': dx = dx + RW.e1ref_dpix(np.full(n, d), xx, yy)
            P_.append(RW.focal(d, xx, yy)); V_.append(np.einsum('nij,nj->ni', RW.jpix_rows(np.full(n, d), xx, yy), dx) * 1000.0); L_ += [d] * n       # mas in the focal plane
        P_, V_, L_ = np.vstack(P_), np.vstack(V_), np.array(L_)
        A = np.c_[np.ones(len(P_)), P_]; V_ = V_ - A @ np.linalg.lstsq(A, V_, rcond=None)[0]   # remove the focal-plane-wide 6p (gauge of aff)
        sc = np.percentile(np.hypot(*V_.T), 90) / 150.0
        ax.quiver(P_[:, 0], P_[:, 1], V_[:, 0], V_[:, 1], angles='xy', scale_units='xy', scale=sc, width=0.002)
        for d in np.unique(L_):
            c = cen.loc[d]; m = L_ == d
            ax.text(c.fx, c.fy + 230, f'WFI{d:02d}', ha='center', fontsize=7)
            ax.text(c.fx, c.fy - 260, f'rms {np.sqrt(np.mean(np.sum(V_[m] ** 2, 1) / 2)):.1f} mas', ha='center', fontsize=6, color='C3')
        ax.set_title(f'{tag}: {lab}\ntrue baseline focal-plane positions, focal-plane-wide 6p removed (aff gauge); 150 arcsec arrow = {sc * 150:.1f} mas', fontsize=9)
        ax.set_xlabel('focal plane fx [arcsec]'); ax.set_ylabel('fy [arcsec]'); ax.set_aspect('equal')
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig); print(out)
    R = R[R.used].copy()
    R['c'] = np.sqrt(np.clip(1 - R.lev / 2, 0.05, 1)); R['rx'] = R.ex / R.c; R['ry'] = R.ey / R.c
    # per-axis approximate pull with the fit weights
    R['px'] = R.rx * np.sqrt(R.w_xx); R['py'] = R.ry * np.sqrt(R.w_yy)
    R['mb'] = np.clip(np.floor(R.mag), 14, 25).astype(int)
    for f, h in R.groupby('filt'):
        out = od / f'{tag}_cal_{f}.png'
        if out.exists(): continue
        mb = np.arange(h.mb.min(), h.mb.max() + 1)
        fig, ax = plt.subplots(2, 2, figsize=(12, 9), squeeze=False)
        for i, (cls, m) in enumerate((('Roman-only', ~h.is_gaia), ('Gaia', h.is_gaia))):
            hh = h[m]
            for j, (lab, fn, cm, lim) in enumerate((('RSD per axis [mas]', lambda z: (rs(z.rx) + rs(z.ry)) / 2, 'viridis', None),
                                                     ('pull sigma (in-sample, fit weights)', lambda z: np.std(np.r_[z.px, z.py]), 'RdBu_r', (0, 2)))):
                A = np.full((18, len(mb)), np.nan)
                for (d, b), z in hh.groupby(['det', 'mb']):
                    if len(z) >= 10: A[int(d) - 1, int(b - mb[0])] = fn(z)
                vlim = lim or (0, np.nanpercentile(A, 95) if np.isfinite(A).any() else 1)
                im = ax[i, j].imshow(A, origin='lower', aspect='auto', cmap=cm, vmin=vlim[0], vmax=vlim[1], extent=(mb[0] - .5, mb[-1] + .5, .5, 18.5))
                for (d, k), v in np.ndenumerate(A):
                    if np.isfinite(v): ax[i, j].text(mb[k], d + 1, f'{v:.1f}' if j == 0 else f'{v:.2f}', ha='center', va='center', fontsize=6)
                ax[i, j].set_title(f'{cls}: {lab}', fontsize=9); ax[i, j].set_xlabel('Roman mag bin (AB)'); ax[i, j].set_ylabel('SCA')
                plt.colorbar(im, ax=ax[i, j], fraction=0.046)
        fig.suptitle(f'{tag}: CAL in-sample residuals, {f} (per SCA x magnitude bin, n >= 10)', fontsize=10)
        fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig); print(out)


if __name__ == '__main__':
    main()
