"""j23b (12-11): j23 with jerr_v2 (continuous k(m), fit and evaluation identical) and k_interp recorded in the model.  j23 (12-11): fit the Roman error model new_cov = k^2 raw_cov + floor_cov (jerr; detector px, per SCA x filter x colour class, x and y
separate) on the converged residuals of a CAL camera fit (j08h rows: Roman-only used rows, leverage-corrected pixel residuals rpx, rpy).
usage: j23_errfit.py <camera tag> <errmodel version> [--compare gates/errmodel_<prev>.json]
Writes gates/errmodel_<version>.json (schema roman_wfi_errmodel/4) [+ gates/errmodel_<version>_vs_<prev>.csv]; never overwrites."""
import sys, json, time, hashlib
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jerr_v2 as jerr
RUN = Path(__file__).resolve().parent.parent
log = lambda *a: print(time.strftime('%m-%d %H:%M:%S'), *a, flush=True)


def main():
    A = sys.argv; tag, ver = A[1], A[2]
    out = RUN / 'gates' / f'errmodel_{ver}.json'
    if out.exists(): raise SystemExit(f'{out} exists')
    R = pd.read_parquet(RUN / 'out' / f'{tag}_rows.parquet', columns=['det', 'filt', 'mag', 'col', 'is_gaia', 'used', 'rpx', 'rpy', 'x_err', 'y_err'])
    R = R[R.used & ~R.is_gaia]
    log(f'{tag}: {len(R):,} Roman-only used rows; no-colour fraction {R.col.isna().mean():.3f}')
    cells = jerr.fit_cells(R.det.to_numpy(), R.filt.to_numpy(), R.mag.to_numpy(), R.col.to_numpy(), R.rpx.to_numpy(), R.rpy.to_numpy(),
                           R.x_err.to_numpy(), R.y_err.to_numpy(), log=log)
    cam = json.load(open(RUN / 'out' / f'{tag}.json'))
    em = dict(schema=jerr.SCHEMA, version=ver, camera_fit=tag, camera_weights=cam.get('floors', {}).get('weights'),
              form='var_axis = k_axis(m)^2 err_axis^2 + f_axis^2 [detector px^2]; cov_xy = 0; per SCA x filter x colour class (col / nocol), x and y separate',
              k_interp=jerr.K_INTERP,
              k_of_m="k values at 1-mag bins b = clip(floor(mag), 14, 25) with n >= 30; k(m) = np.interp(m, b + 0.5, k_b) at the star's own magnitude (continuous in m), clamped to the end values beyond the calibrated centres; floor constant in mag",
              fit='Roman-only CAL rows used in the converged camera fit, leverage-corrected residual in detector px; ML per cell x axis, 5-sigma clips',
              cells=cells)
    json.dump(em, open(out, 'w'), indent=1); log(f'wrote {out} ({len(cells)} cells)')
    if '--compare' in A:
        p = A[A.index('--compare') + 1]; T = pd.DataFrame(jerr.compare(jerr.load(p), em))
        o = RUN / 'gates' / f'errmodel_{ver}_vs_{Path(p).stem.replace("errmodel_", "")}.csv'; T.to_csv(o, index=False)
        log(f'stability vs {p}: median k ratio {T.k_ratio_med.median():.4f} (5-95% {T.k_ratio_med.quantile(0.05):.4f}..{T.k_ratio_med.quantile(0.95):.4f}), '
            f'median floor ratio {T.floor_ratio.median():.4f} (5-95% {T.floor_ratio.quantile(0.05):.4f}..{T.floor_ratio.quantile(0.95):.4f}) -> {o}')


if __name__ == '__main__':
    main()
