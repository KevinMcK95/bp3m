"""j38b (12-13, coordinator follow-up (1) = option (c); read-only): ROBUST within-image residual correlation and G4 from the j38 row dumps (TEST).
z = e / sqrt(V (1 - lev)) per axis (A' residual).  Per set x filter x SCA x half (pairs with both rows in the half; bright / faint / all) x axis,
per separation bin:
  raw     xi = mean(z_i z_j)                                   (as j37 G2)
  clip    xi = mean(z_i z_j) over pairs with |z_i|, |z_j| <= 5
  huber   xi = mean(psi_i psi_j) / mean(psi^2),  psi = clip(z, -2.5, 2.5)   (robust correlation coefficient)
G4 (as j37): C_m = diag V + sigma_e^2 h h^T, truth C_t = C_m + sqrt(V_i V_j) c(d), c(d) = this SCA x filter's 'all'-half xi (clipped >= 0),
for c from raw / clip / huber; ladder (1, u, v) per axis and camera proxy (Legendre degree 2-3, ladder profiled).
usage: j38b_robust_xi.py <dump tag> <out tag> [--sets L,M,Qv]
writes gates/g38_<out>_{xi,g4}.csv, figs/g38_<out>_xi_<set>.png, figs/g38_<out>_g4.png (never overwrites)."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from j37_gates_v5 import leg_cam, RB

RUN = Path(__file__).resolve().parent.parent
log = lambda s: print(time.strftime('%m-%d %H:%M:%S'), s, flush=True)
arg = lambda A, k, d=None: A[A.index(k) + 1] if k in A else d
rng = np.random.default_rng(20261213)
NI, NR = 15, 600
KINDS = ('raw', 'clip', 'huber')


def main():
    A = sys.argv; dt, ot = A[1], A[2]; sets = arg(A, '--sets', 'L,M,Qv').split(',')
    o1, o2 = RUN / 'gates' / f'g38_{ot}_xi.csv', RUN / 'gates' / f'g38_{ot}_g4.csv'
    for o in (o1, o2):
        if o.exists(): raise SystemExit(f'{o} exists (never overwrite)')
    XI, G4 = [], []
    nb = len(RB) - 1; dm = np.r_[6.0, np.sqrt(RB[1:-1] * RB[2:])]
    for S in sets:
        T = pd.read_parquet(RUN / 'gates' / f'rows38_{dt}_{S}_TEST.parquet'); T = T[T.use].reset_index(drop=True)
        lev = np.clip(np.nan_to_num(T.lev.to_numpy()), 0, 0.95)
        Z = np.c_[T.ex / np.sqrt(T.Vx * (1 - lev)), T.ey / np.sqrt(T.Vy * (1 - lev))]
        x, y, fa = T.x.to_numpy(), T.y.to_numpy(), T.faint.to_numpy()
        V = T[['Vx', 'Vy']].to_numpy(); h = T.h.to_numpy(); se = T.sig_e.to_numpy()
        for (f, d), grp in T.groupby(['filt', 'det']).groups.items():
            ims = [np.asarray(ii) for _, ii in T.loc[grp].groupby('expkey').groups.items() if len(ii) >= 30]
            if len(ims) > NI: ims = [ims[i] for i in rng.choice(len(ims), NI, replace=False)]
            acc = {}
            sub = []
            for ii in ims:
                if len(ii) > NR: ii = rng.choice(ii, NR, replace=False)
                sub.append(ii)
                I, J = np.triu_indices(len(ii), 1); dd = np.hypot(x[ii][I] - x[ii][J], y[ii][I] - y[ii][J]); b = np.digitize(dd, RB) - 1
                hf = {'all': np.ones(len(I), bool), 'bright': ~fa[ii][I] & ~fa[ii][J], 'faint': fa[ii][I] & fa[ii][J]}
                for a in (0, 1):
                    z = Z[ii, a]; zi, zj = z[I], z[J]; ps = np.clip(z, -2.5, 2.5); ok5 = (np.abs(zi) <= 5) & (np.abs(zj) <= 5)
                    for hn, hm in hf.items():
                        m = hm & (b >= 0) & (b < nb)
                        for kind, p, mm in (('raw', zi * zj, m), ('clip', zi * zj, m & ok5), ('huber', ps[I] * ps[J], m)):
                            k = (hn, a, kind); s_, n_ = acc.get(k, (np.zeros(nb), np.zeros(nb)))
                            acc[k] = (s_ + np.bincount(b[mm], weights=p[mm], minlength=nb), n_ + np.bincount(b[mm], minlength=nb))
                    for hn in hf:
                        sel = np.ones(len(ii), bool) if hn == 'all' else (~fa[ii] if hn == 'bright' else fa[ii])
                        k = (hn, a, 'psi2'); s_, n_ = acc.get(k, (0.0, 0))
                        acc[k] = (s_ + float(np.sum(np.clip(z[sel], -2.5, 2.5) ** 2)), n_ + int(sel.sum()))
            cfun = {}
            for (hn, a, kind), (s_, n_) in acc.items():
                if kind == 'psi2': continue
                xi = np.where(n_ > 0, s_ / np.maximum(n_, 1), np.nan)
                if kind == 'huber':
                    p2 = acc[(hn, a, 'psi2')]; xi = xi / (p2[0] / max(p2[1], 1))
                for kb in range(nb):
                    if n_[kb]: XI.append(dict(set=S, filt=f, det=int(d), half=hn, axis='xy'[a], kind=kind, r_lo=RB[kb], n_pairs=int(n_[kb]), xi=float(xi[kb])))
                if hn == 'all': cfun[(a, kind)] = np.clip(np.nan_to_num(xi), 0, 0.95)
            # G4 per SCA x filter with this SCA's own xi
            for kind in KINDS:
                Acam = {a: [np.zeros((7, 7)), np.zeros((7, 7))] for a in (0, 1)}; lad = {a: [] for a in (0, 1)}
                for ii in sub:
                    u, v = x[ii] / 2044.0 - 1, y[ii] / 2044.0 - 1; XL = np.c_[np.ones(len(ii)), u, v]; XC = leg_cam(u, v)
                    dd = np.hypot(np.subtract.outer(x[ii], x[ii]), np.subtract.outer(y[ii], y[ii]))
                    for a in (0, 1):
                        cc = np.interp(np.log(np.maximum(dd, 1.0)), np.log(dm), cfun[(a, kind)]); np.fill_diagonal(cc, 0)
                        Vt = V[ii, a]; Cm = np.diag(Vt) + se[ii[0]] ** 2 * np.outer(h[ii], h[ii]); Ct = Cm + np.sqrt(np.outer(Vt, Vt)) * cc
                        Ci = np.linalg.inv(Cm); Ai = np.linalg.inv(XL.T @ Ci @ XL); Bm = XL.T @ Ci @ Ct @ Ci @ XL
                        lad[a].append(np.sqrt(np.diag(Ai @ Bm @ Ai) / np.diag(Ai)))
                        Pg = XL @ Ai @ XL.T @ Ci; Xg = XC - Pg @ XC; Acam[a][0] += Xg.T @ Ci @ Xg; Acam[a][1] += Xg.T @ Ci @ Ct @ Ci @ Xg
                for a in (0, 1):
                    if not lad[a]: continue
                    L_ = np.array(lad[a]); row = dict(set=S, filt=f, det=int(d), axis='xy'[a], kind=kind, n_img=len(sub), ladder=float(np.median(L_)), ladder_offset=float(np.median(L_[:, 0])))
                    a_, b_ = Acam[a]
                    row['camera_proxy'] = float(np.median(np.sqrt(np.diag(np.linalg.inv(a_) @ b_ @ np.linalg.inv(a_)) / np.diag(np.linalg.inv(a_))))) if np.linalg.matrix_rank(a_) == 7 else np.nan
                    G4.append(row)
        log(f'{S}: xi + G4 done')
    XI = pd.DataFrame(XI); G4 = pd.DataFrame(G4); XI.to_csv(o1, index=False); G4.to_csv(o2, index=False)
    pd.set_option('display.width', 250)
    print('\nxi median over SCA x filter, per set x half x kind x axis, by separation [px]:')
    print(XI.groupby(['set', 'half', 'kind', 'axis', 'r_lo']).xi.median().round(3).unstack('r_lo').to_string())
    print('\nG4 median over SCA x filter x axis per set x kind (ladder, ladder offset, camera proxy); and max over SCAs of the per-SCA median:')
    t = G4.groupby(['set', 'kind'])[['ladder', 'ladder_offset', 'camera_proxy']].median().round(3)
    t['ladder_SCAmax'] = G4.groupby(['set', 'kind', 'det']).ladder.median().groupby(['set', 'kind']).max().round(3); print(t.to_string())
    print('\nG4 ladder per set x filter x kind (median over SCA x axis):'); print(G4.groupby(['set', 'filt', 'kind']).ladder.median().unstack('kind').round(3).to_string())
    print('\nG4 ladder per SCA (median over filters x axes), huber:'); print(G4[G4.kind == 'huber'].groupby(['set', 'det']).ladder.median().unstack('set').round(2).to_string())
    # figures
    for S in sorted(XI.set.unique()):
        t = XI[XI.set == S]; fl = sorted(t.filt.unique())
        fig, ax = plt.subplots(len(fl), 3, figsize=(15, 2.6 * len(fl) + 0.6), sharex=True, sharey=True, squeeze=False)
        cm = plt.get_cmap('tab20')
        for i, f in enumerate(fl):
            for j, hn in enumerate(('all', 'bright', 'faint')):
                a = ax[i, j]
                for (d, kind), u in t[(t.filt == f) & (t.half == hn) & (t.kind.isin(['raw', 'huber'])) & (t.axis == 'x')].groupby(['det', 'kind']):
                    u = u.sort_values('r_lo'); a.plot(np.maximum(u.r_lo, 6), u.xi, '-' if kind == 'huber' else ':', color=cm((d - 1) % 20), lw=0.8 if kind == 'huber' else 0.5)
                a.axhline(0, color='k', lw=0.6); a.set_xscale('log'); a.set_ylim(-0.15, 0.5); a.set_title(f'{S} {f} {hn} pairs (x axis)', fontsize=8)
        [a.set_xlabel('separation [px]') for a in ax[-1]]
        fig.suptitle(f'j38b {S}: within-image residual correlation per SCA (colour); solid = Huber robust, dotted = raw (j37 G2)', fontsize=9)
        fig.tight_layout(); fo = RUN / 'figs' / f'g38_{ot}_xi_{S}.png'; fig.savefig(fo, dpi=65); plt.close(fig); print(fo)
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.5)); fl = sorted(G4.filt.unique()); sets_ = sorted(G4.set.unique())
    for k, blk in enumerate(('ladder', 'camera_proxy')):
        a = ax[k]
        for j, S in enumerate(sets_):
            for m_, kind in zip(('o', 'x', 's'), KINDS):
                t = G4[(G4.set == S) & (G4.kind == kind)]
                a.scatter(t.filt.map({f: i for i, f in enumerate(fl)}) + (j - 1) * 0.25 + (KINDS.index(kind) - 1) * 0.07, t[blk], s=6, marker=m_,
                          color={'L': 'C2', 'M': 'C1', 'Qv': 'C0'}[S], label=f'{S} {kind}' if True else None, alpha=0.6)
        a.axhline(1, color='k', lw=0.6); a.axhline(1.2, color='r', ls='--', lw=0.6); a.set_xticks(range(len(fl))); a.set_xticklabels(fl); a.set_yscale('log')
        a.set_title(f'G4 {blk}: one marker per set x filter x SCA x axis; o raw, x clip, square huber', fontsize=8)
    ax[0].legend(fontsize=6, ncol=3); fig.tight_layout(); fo = RUN / 'figs' / f'g38_{ot}_g4.png'; fig.savefig(fo, dpi=70); plt.close(fig); print(fo)


if __name__ == '__main__':
    main()
