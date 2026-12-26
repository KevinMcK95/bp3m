"""j25 (12-11, read-only): k-floor degeneracy diagnostic of a jerr_v2 error model fitted by j23b on a camera fit's rows.
Per SCA x filter x colour class x axis: floor at its lower bound (1e-5 px), any k at a bound (0.05 / 50), and the Fisher-matrix
correlation between log f and each log k_b at the fitted optimum (theta = log k_b..., log f; I = 1/2 sum dv_i dv_j / v^2 over the
rows the fit keeps: bins with n >= NMIN, 5-sigma clip under the fitted model).  Reported per cell: corr with each bin, the most negative,
and the k-weighted mean.  usage: j25_kfloor_diag.py <camera tag> <errmodel json>   -> gates/kfloor_<errmodel stem>.csv (never overwrites)."""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jerr_v2 as jerr
RUN = Path(__file__).resolve().parent.parent
log = lambda *a: print(time.strftime('%m-%d %H:%M:%S'), *a, flush=True)
F_LO, K_LO, K_HI = 1e-5, 0.05, 50.0


def fisher_corr(m, s, bins, kv, f):
    b = np.asarray(bins, float); nb = len(b)
    W = np.stack([np.interp(m, b + 0.5, np.eye(nb)[j]) for j in range(nb)], 1)        # hat weights, k(m) = W @ kv
    k = W @ kv; v = k * k * s * s + f * f
    D = np.c_[2 * k[:, None] * s[:, None] ** 2 * W * kv[None, :], np.full(len(m), 2 * f * f)]   # dv / dtheta
    I = 0.5 * (D / v[:, None]).T @ (D / v[:, None])
    try:
        C = np.linalg.inv(I)
    except np.linalg.LinAlgError:
        return np.full(nb, np.nan), np.nan
    sd = np.sqrt(np.diag(C)); R = C / np.outer(sd, sd)
    return R[-1, :-1], sd[-1]


def main():
    tag, emp = sys.argv[1], sys.argv[2]
    out = RUN / 'gates' / f'kfloor_{Path(emp).stem}.csv'
    if out.exists(): raise SystemExit(f'{out} exists')
    em = jerr.load(RUN / emp)
    R = pd.read_parquet(RUN / 'out' / f'{tag}_rows.parquet', columns=['det', 'filt', 'mag', 'col', 'is_gaia', 'used', 'rpx', 'rpy', 'x_err', 'y_err'])
    R = R[R.used & ~R.is_gaia]
    key = np.array([f'WFI{int(d):02d}|{f}|{c}' for d, f, c in zip(R.det, R.filt, jerr.cls_of(R.col))], dtype=object)
    mag = R.mag.to_numpy(float); mb = np.clip(np.floor(mag), jerr.MB_LO, jerr.MB_HI).astype(int)
    rows = []
    for ck, cell in em['cells'].items():
        sel = key == ck
        for ax, rc, sc in (('x', 'rpx', 'x_err'), ('y', 'rpy', 'y_err')):
            c = cell[ax]; kd = {int(t): float(v) for t, v in c['k'].items()}; bins = sorted(kd); kv = np.array([kd[t] for t in bins]); f = float(c['floor_px'])
            r = R[rc].to_numpy(float)[sel]; s = R[sc].to_numpy(float)[sel]; m = mag[sel]
            v = jerr.k_of_m(m, bins, kv) ** 2 * s * s + f * f
            keep = np.isfinite(r) & np.isfinite(s) & (s > 0) & np.isin(mb[sel], bins) & (r * r < 25 * v)
            rho, sdlf = fisher_corr(m[keep], s[keep], bins, kv, f)
            wk = np.array([(keep & (mb[sel] == t)).sum() for t in bins], float)
            rows.append(dict(cell=ck, sca=ck.split('|')[0], filt=ck.split('|')[1], ccls=ck.split('|')[2], axis=ax, n=int(keep.sum()), n_bins=len(bins),
                             floor_px=f, floor_at_bound=bool(f <= F_LO * 1.001), k_at_bound=bool((kv <= K_LO * 1.001).any() or (kv >= K_HI / 1.001).any()),
                             k_min=float(kv.min()), k_max=float(kv.max()), sd_logf=float(sdlf),
                             corr_min=float(np.nanmin(rho)), corr_wmean=float(np.nansum(rho * wk) / wk.sum()),
                             corr_by_bin=json.dumps({int(t): round(float(x), 3) for t, x in zip(bins, rho)})))
    T = pd.DataFrame(rows); T.to_csv(out, index=False)
    log(f'{emp}: {len(T)} cell x axis; floor at bound {T.floor_at_bound.sum()} ({T.floor_at_bound.mean():.1%}), k at bound {T.k_at_bound.sum()}; '
        f'corr(log f, log k_b) most-negative median {T.corr_min.median():.3f}, weighted-mean median {T.corr_wmean.median():.3f} -> {out}')


if __name__ == '__main__':
    main()
