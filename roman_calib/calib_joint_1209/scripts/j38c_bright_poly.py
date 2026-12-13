"""j38c (12-13, coordinator follow-up (2); read-only): BRIGHT-half G5 shape and the size of option (b) (per image x SCA low-order polynomial).
Rows: j38 dumps, bright half (faint == False), used.  Residual b = per-exposure affine fitted on bright rows only (j37 G5 residual, detector px).
Per image (exposure x SCA), groups of N bright rows (compact = N nearest to a random bright row; random = N random), N = 1..200 and all:
  order 'none' : the j37 G5 bright statistic: m = sum w b / sum w (w = 1/V), pred = sum w^2 f V / (sum w)^2 + t_e + latent term
  order o = 0..3: LEAVE-GROUP-OUT: a polynomial of total degree o in the SCA's (x, y) is fitted (GLS, w = 1/V) to the image x SCA's bright rows
                 EXCLUDING the group, then subtracted; pred = sum w^2 f V / (sum w)^2 + a^T (X^T W X)^-1 a  (a = sum w X_g / sum w).
sqrt(sum m^2 / sum pred) per set x role x order x mode x N; per SCA too.  Parameters per image x SCA: 2 (o+1)(o+2)/2.  CAL (training) images
choose the order (smallest with all N <= 200 within 20%); TEST images are the held-out check.
usage: j38c_bright_poly.py <dump tag> <out tag> [--sets L,M,Qv]   writes gates/g38_<out>_bright.csv, figs/g38_<out>_bright_*.png."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from numpy.polynomial import legendre as Lg

RUN = Path(__file__).resolve().parent.parent
log = lambda s: print(time.strftime('%m-%d %H:%M:%S'), s, flush=True)
arg = lambda A, k, d=None: A[A.index(k) + 1] if k in A else d
rng = np.random.default_rng(20261213)
NS = [1, 2, 5, 10, 20, 50, 100, 200, 100000]; ORD = [0, 1, 2, 3]; NI = 10


def polyX(u, v, o):
    return np.c_[tuple(Lg.legval(u, np.eye(o + 1)[i]) * Lg.legval(v, np.eye(o + 1)[j]) for i in range(o + 1) for j in range(o + 1 - i))]


def main():
    A = sys.argv; dt, ot = A[1], A[2]; sets = arg(A, '--sets', 'L,M,Qv').split(',')
    out = RUN / 'gates' / f'g38_{ot}_bright.csv'
    if out.exists(): raise SystemExit(f'{out} exists (never overwrite)')
    R = []
    for S in sets:
        for role in ('CAL', 'TEST'):
            T = pd.read_parquet(RUN / 'gates' / f'rows38_{dt}_{S}_{role}.parquet'); T = T[T.use].reset_index(drop=True)
            lev = np.clip(np.nan_to_num(T.lev.to_numpy()), 0, 0.95); fk = np.clip(1 - lev, 0.05, 1)
            V = T[['Vx', 'Vy']].to_numpy(); W = 1 / V; B = T[['bx', 'by']].to_numpy(); h = T.h.to_numpy(); se = T.sig_e.to_numpy()
            br = ~T.faint.to_numpy(); ie = T.ie.to_numpy(); ne = ie.max() + 1
            tb, hb = {}, {}
            for a in (0, 1):
                sw = np.bincount(ie[br], weights=W[br, a], minlength=ne); tb[a] = 1 / np.maximum(sw, 1e-30)
                hb[a] = np.bincount(ie[br], weights=(W[:, a] * h)[br], minlength=ne) / np.maximum(sw, 1e-30)
            x, y = T.x.to_numpy(), T.y.to_numpy()
            for (f, d), grp in T[br].groupby(['filt', 'det']).groups.items():
                ims = [np.asarray(ii) for _, ii in T.loc[grp].groupby('expkey').groups.items() if len(ii) >= 30]
                if len(ims) > NI: ims = [ims[i] for i in rng.choice(len(ims), NI, replace=False)]
                for ii in ims:
                    nh = len(ii); u, v = x[ii] / 2044.0 - 1, y[ii] / 2044.0 - 1
                    XP = {o: polyX(u, v, o) for o in ORD}
                    NA = {(o, a): (XP[o] * W[ii, a][:, None]).T @ XP[o] for o in ORD for a in (0, 1)}
                    NB = {(o, a): (XP[o] * W[ii, a][:, None]).T @ B[ii, a] for o in ORD for a in (0, 1)}
                    e_ = ie[ii[0]]
                    for N in NS:
                        NN = min(N, nh)
                        if N > nh and N != 100000: continue
                        for mode in ('compact', 'random'):
                            for rep in range(3 if NN < nh else 1):
                                if mode == 'compact':
                                    c0 = rng.integers(nh); gi = np.argsort((x[ii] - x[ii][c0]) ** 2 + (y[ii] - y[ii][c0]) ** 2)[:NN]
                                else: gi = rng.choice(nh, NN, replace=False)
                                sel = ii[gi]
                                for a in (0, 1):
                                    w = W[sel, a]; sw = w.sum(); base = float(np.sum(w * w * fk[sel] * V[sel, a])) / sw ** 2
                                    m = float(np.sum(w * B[sel, a]) / sw)
                                    lat = se[sel[0]] ** 2 * float(np.sum(w * np.sqrt(fk[sel]) * (h[sel] - hb[a][e_]))) ** 2 / sw ** 2
                                    R.append(dict(set=S, role=role, filt=f, det=int(d), axis='xy'[a], mode=mode, N=NN if N != 100000 else -1, order='none', m2=m * m, pred=base + tb[a][e_] + lat))
                                    if NN == nh: continue                       # leave-group-out impossible for the whole image
                                    for o in ORD:
                                        Xg = XP[o][gi]; Ao = NA[(o, a)] - (Xg * w[:, None]).T @ Xg; bo = NB[(o, a)] - (Xg * w[:, None]).T @ B[sel, a]
                                        if nh - NN < 3 * Xg.shape[1]: continue
                                        try: Ai = np.linalg.inv(Ao)
                                        except np.linalg.LinAlgError: continue
                                        beta = Ai @ bo; mm = float(np.sum(w * (B[sel, a] - Xg @ beta)) / sw); av = (w @ Xg) / sw
                                        R.append(dict(set=S, role=role, filt=f, det=int(d), axis='xy'[a], mode=mode, N=NN, order=str(o), m2=mm * mm, pred=base + float(av @ Ai @ av)))
                                if NN == nh: break
            log(f'{S} {role}: done ({len(R):,} records)')
    R = pd.DataFrame(R); R.to_csv(out, index=False)
    g = R.groupby(['set', 'role', 'order', 'mode', 'N']).agg(m2=('m2', 'sum'), p=('pred', 'sum'), n=('m2', 'size')).reset_index(); g['ratio'] = np.sqrt(g.m2 / g.p)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)
    print('\nbright-half G5 sqrt(emp/pred) per set x role x order x mode, by N (-1 = all; poly orders leave-group-out):')
    print(g.pivot_table(index=['set', 'role', 'mode', 'order'], columns='N', values='ratio').round(2).to_string())
    gd = R[R['mode'] == 'compact'].groupby(['set', 'role', 'order', 'filt', 'det', 'N']).agg(m2=('m2', 'sum'), p=('pred', 'sum'), n=('m2', 'size')).reset_index()
    gd = gd[gd.n >= 6]; gd['ratio'] = np.sqrt(gd.m2 / gd.p)
    print('\nper SCA x filter (compact): median ratio and fraction in [0.8, 1.2] for N = 10, 50, 200:')
    q = gd[gd.N.isin([10, 50, 200])].groupby(['set', 'role', 'order', 'N']).ratio.agg(med='median', inband=lambda v: float(np.mean((v > 0.8) & (v < 1.2))), n='size').round(2)
    print(q.unstack('N').to_string())
    print('\ncompact vs random per SCA (TEST, order none, median over filters), N = 50 / 200:')
    gr = R[(R.role == 'TEST') & (R.order == 'none') & R.N.isin([50, 200])].groupby(['set', 'det', 'filt', 'mode', 'N']).agg(m2=('m2', 'sum'), p=('pred', 'sum')).reset_index()
    gr['ratio'] = np.sqrt(gr.m2 / gr.p); print(gr.groupby(['set', 'det', 'mode', 'N']).ratio.median().unstack(['mode', 'N']).round(2).to_string())
    nexp = {'CAL': 342}
    print('\nparameters per image x SCA (x and y): ' + ', '.join(f'order {o}: {2 * (o + 1) * (o + 2) // 2}' for o in ORD) +
          '; pass-3 CAL (342 exposures x 18 SCAs = 6156 images): ' + ', '.join(f'order {o}: {6156 * (o + 1) * (o + 2):,}' for o in ORD))
    for S in sorted(R.set.unique()):
        fig, ax = plt.subplots(2, 2, figsize=(13, 9), sharex=True, sharey=True)
        for i, role in enumerate(('CAL', 'TEST')):
            for j, mode in enumerate(('compact', 'random')):
                a = ax[i, j]
                for k, o in enumerate(['none'] + [str(o) for o in ORD]):
                    t = gd[(gd.set == S) & (gd.role == role) & (gd.order == o)] if mode == 'compact' else None
                    t2 = g[(g.set == S) & (g.role == role) & (g.order == o) & (g['mode'] == mode)].copy(); t2['Nx'] = np.where(t2.N < 0, 2000, t2.N); t2 = t2.sort_values('Nx')
                    a.plot(t2.Nx, t2.ratio, '-o', ms=3, color=f'C{k}', lw=1.6, label=f'order {o}')
                    if t is not None:
                        for d, u in t.groupby('det'):
                            u = u.groupby('N').agg(m2=('m2', 'sum'), p=('p', 'sum')).reset_index(); u['Nx'] = np.where(u.N < 0, 2000, u.N)
                            a.plot(u.Nx, np.sqrt(u.m2 / u.p), '-', color=f'C{k}', lw=0.3, alpha=0.5)
                a.axhspan(0.8, 1.2, color='g', alpha=0.08); a.axhline(1, color='k', lw=0.6); a.set_xscale('log'); a.set_yscale('log')
                a.set_title(f'{S} {role} bright half, {mode} groups (thick: all SCAs; thin: per SCA, compact only)', fontsize=8)
        ax[0, 0].legend(fontsize=7); [a.set_xlabel('N (2000 = all)') for a in ax[-1]]
        fig.suptitle(f'j38c {S}: bright-half G5 sqrt(emp/pred) with a per image x SCA polynomial (leave-group-out) of order 0-3 vs none', fontsize=9)
        fig.tight_layout(); fo = RUN / 'figs' / f'g38_{ot}_bright_{S}.png'; fig.savefig(fo, dpi=70); plt.close(fig); print(fo)


if __name__ == '__main__':
    main()
