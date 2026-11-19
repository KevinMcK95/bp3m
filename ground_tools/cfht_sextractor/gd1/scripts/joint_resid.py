"""GD-1 joint solve: within-star residual covariance by time separation (2026-10-30; LAB §6bn).
Question: is the remaining held-out PM pull excess (B1 sd 1.05-1.25) due to errors shared by a star's detections taken close in time
(same night / same queue run / same season), as found for PS1?  Such a term is invisible to the per-detection floors and makes the PM
error too small when the epochs cluster in time.
Method: rebuild the arm's problem (joint_run.load/build), restore its final floors and clip mask, hold the frames at the saved phi and
re-solve the stars (identical theta; checked against <ARM>/stars.parquet).  For every pair (i, k) of USED MegaCam detections of an active
star in different exposures: excess covariance  e_ik = r_i r_k^T + A_i N^-1 A_k^T  (the second term is the model's expected cross
covariance of the residuals after the star fit, i.e. minus the projection), per axis.  Under the model E[e_ik] = 0; a correlated
term with variance tau^2 within a time class gives E[e_ik] ~ +tau^2.  Normalised version rho_ik = e_ik / sqrt(V_i V_k) with
V = C - A N^-1 A^T (the residual variance).  Diagonal: e_ii = r_i^2 - V_i (variance excess).
Classes by |dt|: same night (< 0.3 d), 0.3-5 d, 5-60 d, 60 d - 1 yr, > 1 yr; star r-mag bins.  Frame-estimation terms are ignored (they
couple different stars within an exposure, not one star's detections in different exposures).
Output gd1/joint/<TAG>/<ARM>/resid.npz (per detection, float32), resid_pairs.csv, fig_resid_pairs.png.
Usage: joint_resid.py <TAG> <ARM>   (JOINT_CODE = the arm's code snapshot)"""
import sys, os, time, importlib.util, json
from pathlib import Path
TAG, ARM = sys.argv[1], sys.argv[2]
_here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('joint_run', _here / 'joint_run.py'); R = importlib.util.module_from_spec(spec)
sys.argv = [sys.argv[0], TAG, ARM]; spec.loader.exec_module(R)        # strips scripts/ from sys.path (coverage.py vs numba)
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from numba import njit
J, log, D, OUT = R.J, R.log, R.D, R.OUT
DT = np.array([0.3, 5.0, 60.0, 365.25]) / 365.25                      # class edges in years
CLS = ['same night (<0.3 d)', '0.3-5 d', '5-60 d', '60 d-1 yr', '>1 yr']
MB = np.array([16, 18, 19, 20, 21, 22, 23, 24.5])


@njit(cache=True)
def _pairs(ptr, ok, tau, e, r, A, Ninv, V, sbin, DT, nmb):
    """Sums over pairs per (mag bin, dt class, axis): n, sum e, sum rho, sum e^2 (for the error of the mean); and diagonal terms."""
    nc = len(DT) + 1
    S = np.zeros((nmb, nc, 2, 4)); Dg = np.zeros((nmb, 2, 4))
    for j in range(len(ptr) - 1):
        b = sbin[j]
        if b < 0:
            continue
        for i in range(ptr[j], ptr[j + 1]):
            if not ok[i]:
                continue
            for ax in range(2):
                ex = r[i, ax] * r[i, ax] - V[i, ax]
                Dg[b, ax, 0] += 1; Dg[b, ax, 1] += ex; Dg[b, ax, 2] += ex / V[i, ax]; Dg[b, ax, 3] += ex * ex
            for k in range(i + 1, ptr[j + 1]):
                if not ok[k] or e[k] == e[i]:
                    continue
                dt = abs(tau[k] - tau[i]); c = 0
                while c < len(DT) and dt >= DT[c]:
                    c += 1
                for ax in range(2):
                    m = 0.0
                    for a in range(A.shape[2]):
                        for q in range(A.shape[2]):
                            m += A[i, ax, a] * Ninv[j, a, q] * A[k, ax, q]
                    ex = r[i, ax] * r[k, ax] + m
                    S[b, c, ax, 0] += 1; S[b, c, ax, 1] += ex; S[b, c, ax, 2] += ex / np.sqrt(V[i, ax] * V[k, ax]); S[b, c, ax, 3] += ex * ex
    return S, Dg


def main():
    t0 = time.time()
    d, S, E, B, nf, nr = R.load(ARM.startswith('B'))
    prob, gp, act, _ = R.build(d, S, E, B, ARM, nf, nr)
    fz = np.load(OUT / 'frames.npz')
    prob.set_cov(R.cov_of(d, fz['floor2'], True)); prob.used = fz['used'].astype(bool)
    th, phi = prob.solve(fixed_phi=fz['phi'])
    X = pd.read_parquet(OUT / 'stars.parquet', columns=['pmra', 'pmdec', 'plx', 'dc'])
    g = np.isfinite(X.pmra.to_numpy())
    chk = dict(max_dpm=float(np.nanmax(np.abs(th[g, 2] - X.pmra.to_numpy()[g]))), max_dplx=float(np.max(np.abs(th[:, 4] - X.plx.to_numpy()))))
    log('theta reproduction vs saved stars.parquet:', chk)
    if chk['max_dpm'] > 1e-4 or chk['max_dplx'] > 1e-4:
        raise RuntimeError(f'star solution not reproduced: {chk}')
    r, chi2, M, lev = prob.residuals()
    C = prob.C
    V = np.c_[C[:, 0] - M[:, 0], C[:, 1] - M[:, 1]]
    np.savez(OUT / 'resid.npz', r=r.astype(np.float32), C=C.astype(np.float32), M=M.astype(np.float32), lev=lev.astype(np.float32),
             used=prob.used, is_sdss=d['is_sdss'], fb=d['fb'].astype(np.int32), sb=d['sb'].astype(np.int32), tau=d['tau'],
             mag=d['mag'].astype(np.float32), snr=d['snr'].astype(np.float32), ptr=d['ptr'])
    ns = len(S)
    ok = prob.used & ~d['is_sdss'] & (V.min(1) > 0)
    smag = S.mag.to_numpy(float)
    sbin = np.where(act & ~gp & S.core.to_numpy(), np.searchsorted(MB, smag, side='right') - 1, -1)
    sbin = np.where((sbin >= 0) & (sbin < len(MB) - 1), sbin, -1).astype(np.int64)
    Sx, Dg = _pairs(d['ptr'], ok, d['tau'], d['fb'].astype(np.int64), r, prob.A, prob.Ninv, V, sbin, DT, len(MB) - 1)
    rows = []
    for b in range(len(MB) - 1):
        for ax, an in enumerate(('x', 'y')):
            n, s1, sr, s2 = Dg[b, ax]
            if n > 0:
                rows.append(dict(mag_lo=MB[b], mag_hi=MB[b + 1], cls='diag', axis=an, n=int(n), excess_mas2=s1 / n,
                                 err_mas2=np.sqrt(max(s2 / n - (s1 / n) ** 2, 0) / n), rho=sr / n))
            for c in range(len(CLS)):
                n, s1, sr, s2 = Sx[b, c, ax]
                if n > 0:
                    rows.append(dict(mag_lo=MB[b], mag_hi=MB[b + 1], cls=CLS[c], axis=an, n=int(n), excess_mas2=s1 / n,
                                     err_mas2=np.sqrt(max(s2 / n - (s1 / n) ** 2, 0) / n), rho=sr / n))
    T = pd.DataFrame(rows); T.to_csv(OUT / 'resid_pairs.csv', index=False)
    pd.set_option('display.width', 200)
    print(T.round(4).to_string(index=False))
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    xm = 0.5 * (MB[:-1] + MB[1:])
    for c, name in enumerate(CLS):
        for k, an in enumerate(('x', 'y')):
            w = T[(T.cls == name) & (T.axis == an)].set_index('mag_lo').reindex(MB[:-1])
            ax[0].errorbar(xm + 0.04 * c, w.excess_mas2, w.err_mas2, fmt='o-' if an == 'x' else 's--', c=f'C{c}', ms=4,
                           label=name if an == 'x' else None, alpha=1 if an == 'x' else 0.5)
            ax[1].plot(xm + 0.04 * c, w.rho, 'o-' if an == 'x' else 's--', c=f'C{c}', ms=4, alpha=1 if an == 'x' else 0.5)
    for k, an in enumerate(('x', 'y')):
        w = T[(T.cls == 'diag') & (T.axis == an)].set_index('mag_lo').reindex(MB[:-1])
        ax[1].plot(xm, w.rho, 'k' + ('-' if an == 'x' else '--'), label='diagonal (r^2 - V)/V' if an == 'x' else None)
    for a in ax:
        a.axhline(0, c='gray', lw=0.5); a.set_xlabel('star r (MegaCam)'); a.legend(fontsize=8)
    ax[0].set_ylabel('excess pair covariance  <r_i r_k + A_i N^-1 A_k^T>  (mas^2)'); ax[0].set_yscale('symlog', linthresh=0.5)
    ax[1].set_ylabel('normalised excess  <e_ik / sqrt(V_i V_k)>')
    fig.suptitle(f'GD-1 joint {TAG}/{ARM}: within-star residual covariance by time separation (active, non-prior core stars; '
                 f'MegaCam pairs in different exposures; RA solid, Dec dashed)', fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / 'fig_resid_pairs.png', dpi=110)
    json.dump(dict(chk=chk, wall_s=round(time.time() - t0)), open(OUT / 'resid.json', 'w'), indent=1)
    log(f'done ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()
