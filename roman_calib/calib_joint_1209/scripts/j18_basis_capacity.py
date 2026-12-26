"""j18 (12-10 user request B): can the camera basis describe the BEFORE field (whorls)?  Read-only; never overwrites.

Input: gates/bma_<cam>_<set>[_lad-...]_rows.parquet from j17/j17b (Gaia held-out rows; BEFORE residual bx, by in detector-frame mas).
Per SCA x filter (never pooled): fit the BEFORE residuals with a tensor cubic B-spline in (x, y) with nint intervals per axis
(nint = 3 is the production 'cam' basis: knot spacing 4088/3 = 1363 px, 6 x 6 x 2 = 72 parameters per SCA; 'fdel' Legendre degree <= 2
per SCA x filter (12 parameters) lies inside that spline space; 'mag' / 'ph' are not spatial).  nint = 3, 6, 12, 24 -> 72, 162, 450, 1458
parameters per SCA x filter.  Ridge: Gaussian prior 5 mas per spline coefficient (lam = per-detection variance / 25 mas^2), so sparse SCAs do not overfit.
SPLIT-HALF scoring (no in-sample numbers): keys split by crc32(key) % 2; fit on half A, score on half B and vice versa (memory rule:
held-out map scoring, each half binned separately).  On the scoring half, per cell (8x8 and 16x16 per SCA, cells n >= 10):
  rms_cell  = rms over cells of the cell-mean vector (per axis)          noise = sqrt(mean_cells(var / n)) (per axis)
  signal    = sqrt(max(rms_cell^2 - noise^2, 0))
  explained = 1 - signal_after^2 / signal_before^2   (fraction of the BEFORE cell-mean SIGNAL variance removed by the basis)
Also: production NEW camera AFTER (nx, ny) on the same cells for reference.
Outputs gates/capacity_<input stem>.csv and figs/capacity_<input stem>.png."""
import sys, zlib
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from jsolve_v3 import bspline_basis
import roman_wfi as RW

RUN = Path(__file__).resolve().parent.parent
NP = RW.NPIX
NINTS = (3, 6, 12, 24)
PRIOR_MAS = 5.0                # prior sigma per spline coefficient (mas), ridge = detection variance / PRIOR_MAS^2


def design(x, y, nint):
    Bx, By = bspline_basis(x / NP, nint), bspline_basis(y / NP, nint)
    return (Bx[:, :, None] * By[:, None, :]).reshape(len(x), -1)


def cellstats(x, y, vx, vy, nb):
    e = np.linspace(0, NP, nb + 1); ix = np.clip(np.digitize(x, e) - 1, 0, nb - 1); iy = np.clip(np.digitize(y, e) - 1, 0, nb - 1)
    q = pd.DataFrame(dict(c=ix * nb + iy, vx=vx, vy=vy)).groupby('c').agg(n=('vx', 'size'), mx=('vx', 'mean'), my=('vy', 'mean'), sx=('vx', 'var'), sy=('vy', 'var'))
    q = q[q.n >= 10]
    if len(q) < 4: return np.nan, np.nan, np.nan
    rms = np.sqrt(np.mean((q.mx ** 2 + q.my ** 2) / 2)); noise = np.sqrt(np.mean((q.sx + q.sy) / 2 / q.n))
    return rms, noise, np.sqrt(max(rms ** 2 - noise ** 2, 0.0))


def main():
    src = Path(sys.argv[1]); stem = src.stem.replace('_rows', '')
    out = RUN / 'gates' / f'capacity_{stem}.csv'
    if out.exists(): raise SystemExit(f'{out} exists')
    T = pd.read_parquet(src).dropna(subset=['bx', 'by'])
    T['half'] = np.array([zlib.crc32(str(k).encode()) % 2 for k in T.key])
    rows = []
    for (f, d), h in T.groupby(['filt', 'det']):
        if len(h) < 400: continue
        for nb in (8, 16):
            res = {}
            for hv in (0, 1):
                tr, te = h[h.half != hv], h[h.half == hv]
                r0 = cellstats(te.x.to_numpy(), te.y.to_numpy(), te.bx.to_numpy(), te.by.to_numpy(), nb)
                rn = cellstats(te.x.to_numpy(), te.y.to_numpy(), te.nx.to_numpy(), te.ny.to_numpy(), nb)
                res.setdefault('before', []).append(r0); res.setdefault('new_cam', []).append(rn)
                for nint in NINTS:
                    A = design(tr.x.to_numpy(), tr.y.to_numpy(), nint); At = design(te.x.to_numpy(), te.y.to_numpy(), nint)
                    G = A.T @ A; lam = 0.5 * (tr.bx.var() + tr.by.var()) / PRIOR_MAS ** 2      # Gaussian prior PRIOR_MAS per coefficient
                    cx = np.linalg.solve(G + lam * np.eye(len(G)), A.T @ tr.bx.to_numpy()); cy = np.linalg.solve(G + lam * np.eye(len(G)), A.T @ tr.by.to_numpy())
                    res.setdefault(f'spline{nint}', []).append(cellstats(te.x.to_numpy(), te.y.to_numpy(), te.bx.to_numpy() - At @ cx, te.by.to_numpy() - At @ cy, nb))
            sb = np.nanmean([r[2] for r in res['before']])
            for k, v in res.items():
                v = np.array(v, float); rms, noise, sig = np.nanmean(v, 0)
                npar = {'before': 0, 'new_cam': np.nan}.get(k, 2 * (int(k[6:]) + 3) ** 2 if k.startswith('spline') else np.nan)
                rows.append(dict(filt=f, det=d, n=len(h), cells=f'{nb}x{nb}', model=k, n_par=npar, rms_cell=rms, noise=noise, signal=sig,
                                 explained=1 - sig ** 2 / sb ** 2 if sb > 0 else np.nan))
    R = pd.DataFrame(rows); R.to_csv(out, index=False); print(out)
    fig, axs = plt.subplots(2, 2, figsize=(16, 10))
    for i, f in enumerate([f for f in ('F146', 'F087') if f in set(R.filt)]):
        for j, nb in enumerate(('8x8', '16x16')):
            ax = axs[j, i]; h = R[(R.filt == f) & (R.cells == nb)]
            for k, mk in (('before', 'o'), ('new_cam', 's'), ('spline3', '^'), ('spline6', 'v'), ('spline12', 'D'), ('spline24', 'x')):
                g = h[h.model == k].sort_values('det'); ax.plot(g.det, g.signal, mk + '-', label=f'{k} signal' + (f' ({int(g.n_par.iloc[0])} par)' if k.startswith('spline') and len(g) else ''), ms=5, lw=0.8)
            g = h[h.model == 'before'].sort_values('det'); ax.plot(g.det, g.noise, 'k:', label='cell-mean noise')
            ax.set_xticks(range(1, 19)); ax.set_xlabel('SCA (WFI)'); ax.set_ylabel('cell-mean signal rms per axis [mas] (split-half, noise removed)')
            ax.set_title(f'{f}, {nb} cells per SCA: BEFORE signal and what remains after each basis (held-out half)', fontsize=9); ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
    fig.suptitle(f'Camera-basis capacity on the BEFORE field vs Gaia ({stem}); per SCA, never pooled; production cam = spline3', fontsize=11)
    fig.tight_layout(); po = RUN / 'figs' / f'capacity_{stem}.png'
    if not po.exists(): fig.savefig(po, dpi=100); print(po)


if __name__ == '__main__':
    main()
