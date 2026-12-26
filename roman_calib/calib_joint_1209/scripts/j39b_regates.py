"""j39b (12-13, coordinator, read-only): xi, G4 and G5 recomputed on HELD-OUT (TEST) rows of the j38 dumps with
  removal  'none' : residual b (per-exposure affine on bright rows; faint latent NOT fitted, its covariance in the prediction, as j37 G5)
           'sca1' : + per image x SCA order-1 polynomial on bright rows (2 x 3 parameters per image x SCA), leave-group-out   [comparison]
           'cohK' : + per-EXPOSURE coherent gradient latent: gradient field over the focal plane of model K (C1 = common per-SCA gradient,
                    2 x 2 parameters per exposure; C2 = linear in SCA centre, 2 x 6; C3 quadratic, 2 x 12) times the bright loading h_b(m)
                    (j39a, CAL, C1 SCA-split loading per filter vs mag, clipped to [0, 1.5]); fitted on bright rows, leave-group-out
  weights  'gauss': w = 1/V;  'studt': w = 1/V x (nu+1)/(nu+z^2), nu = 4, z = pull of the residual (robust IRLS weight, fixed in the
           prediction);  'cut05': gauss, rows within 0.5 mag of the bright cut dropped.
G5: compact / random groups N = 1..200 per image, bright and faint halves; pred = sum w^2 f V / (sum w)^2 + removal-fit variance (a^T N^-1 a,
    leave-group-out) + faint-latent term (sigma_e^2 (sum w sqrt(f)(h - <h>_bright))^2 / (sum w)^2) + (none only) bright-affine translation term.
xi (Huber) and G4 (as j38b, per SCA x filter own xi) on the residual after the in-sample removal; G4 model covariance = diag V + latent
    + (cohK) sigma_g^2 per gradient component (signal variance of the fitted coherent gradients).
usage: j39b_regates.py <dump tag> <j39a tag> <out tag> --coh C1[,C2]   writes gates/g39b_<out>_{g5,xi,g4}.csv, figs/g39b_<out>_*.png"""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from j37_gates_v5 import leg_cam, RB
from j39a_gradcoh import SC, coh_design

RUN = Path(__file__).resolve().parent.parent
log = lambda s: print(time.strftime('%m-%d %H:%M:%S'), s, flush=True)
arg = lambda A, k, d=None: A[A.index(k) + 1] if k in A else d
rng = np.random.default_rng(20261213)
NS = [1, 2, 5, 10, 20, 50, 100, 200]; NI = 10; NU = 4.0; NR = 600


def coh_X(det, u, v, hb, K):
    """per-row design of the coherent gradient latent for ONE axis: [phi_k(X_s, Y_s) * h_b * u, phi_k * h_b * v]."""
    P = coh_design(det, K); return np.c_[P * (hb * u)[:, None], P * (hb * v)[:, None]]


def main():
    A = sys.argv; dt, at, ot = A[1], A[2], A[3]; cohs = arg(A, '--coh', 'C1').split(',')
    XIE = '--xi_on_e' in A   # 12-13 fix: xi / G4 on the A' residual e (latent fitted) instead of b (b carries the unfitted faint-latent shift,
                             # whose image-wide correlation then double counts the latent already in C_m); G5 skipped in this mode
    outs = {k: RUN / 'gates' / f'g39b_{ot}_{k}.csv' for k in ('g5', 'xi', 'g4')}
    for p in outs.values():
        if p.exists(): raise SystemExit(f'{p} exists (never overwrite)')
    cut = {k: float(v) for k, v in json.load(open(RUN / 'gates' / 'bright_cut_1211.json'))['adopted'].items()}
    Lo = pd.read_csv(RUN / 'gates' / f'g39_{at}_load.csv')
    Lo = Lo[(Lo.kind == 'C1_scasplit') & (Lo.role == 'CAL') & (Lo.mb > 0) & (Lo.den > 0)]
    G5, XI, G4 = [], [], []
    rem = ['none', 'sca1'] + [f'coh{K}' for K in cohs]
    for S in ('L', 'M', 'Qv'):
        T = pd.read_parquet(RUN / 'gates' / f'rows38_{dt}_{S}_TEST.parquet'); T = T[T.use].reset_index(drop=True)
        n = len(T); u = T.x.to_numpy() / 2044.0 - 1; v = T.y.to_numpy() / 2044.0 - 1; det = T.det.to_numpy(); mag = T.mag.to_numpy(); filt = T.filt.to_numpy()
        br = ~T.faint.to_numpy(); ie = T.ie.to_numpy(); ne = ie.max() + 1; h = T.h.to_numpy(); se = T.sig_e.to_numpy()
        V = T[['Vx', 'Vy']].to_numpy(); B = T[['ex', 'ey']].to_numpy() if XIE else T[['bx', 'by']].to_numpy(); fk = np.clip(1 - np.clip(np.nan_to_num(T.lev.to_numpy()), 0, 0.95), 0.05, 1)
        hb = np.ones(n)
        for f in np.unique(filt):
            t = Lo[(Lo.set == S) & (Lo.filt == f)].groupby('mb').beta_norm.median()
            if len(t) < 2: t = Lo[Lo.filt == f].groupby('mb').beta_norm.median()
            m = filt == f; hb[m] = np.clip(np.interp(mag[m], t.index.to_numpy(), t.to_numpy()), 0, 1.5)
        nearcut = mag < np.array([cut[f] for f in filt]) + 0.5
        W0 = 1 / V
        tb = {a: 1 / np.maximum(np.bincount(ie[br], weights=W0[br, a], minlength=ne), 1e-30) for a in (0, 1)}
        hbar = {a: np.bincount(ie[br], weights=(W0[:, a] * h)[br], minlength=ne) * tb[a] for a in (0, 1)}
        # in-sample removals (for xi / G4) and per-exposure normal equations (for leave-group-out)
        Rin = {'none': B.copy()}; NE = {}; sig_g = {}
        Rin['sca1'] = B.copy()
        for (ek, d), ii in pd.Series(np.arange(n)).groupby([ie, det]).groups.items():
            ii = np.asarray(ii); bb = ii[br[ii]]
            if len(bb) < 10: continue
            X = np.c_[np.ones(len(ii)), u[ii], v[ii]]; Xb = X[br[ii]]
            for a in (0, 1):
                w = W0[bb, a]; c = np.linalg.solve((Xb * w[:, None]).T @ Xb + 1e-9 * np.eye(3), (Xb * w[:, None]).T @ B[bb, a]); Rin['sca1'][ii, a] = B[ii, a] - X @ c
        for K in cohs:
            R_ = B.copy(); betas = []
            for e_, ii in pd.Series(np.arange(n)).groupby(ie).groups.items():
                ii = np.asarray(ii); bb = ii[br[ii]]
                if len(bb) < 30: continue
                for a in (0, 1):
                    Xb = coh_X(det[bb], u[bb], v[bb], hb[bb], K); w = W0[bb, a]
                    N_ = (Xb * w[:, None]).T @ Xb + 1e-9 * np.eye(Xb.shape[1]); b_ = (Xb * w[:, None]).T @ B[bb, a]
                    NE[(K, e_, a)] = (N_, b_); c = np.linalg.solve(N_, b_); betas.append((c, np.diag(np.linalg.inv(N_))))
                    R_[ii, a] = B[ii, a] - coh_X(det[ii], u[ii], v[ii], hb[ii], K) @ c
            Rin[f'coh{K}'] = R_
            cs = np.array([c for c, _ in betas]); ns = np.array([q for _, q in betas])
            sig_g[K] = np.sqrt(np.clip(np.mean(cs ** 2, 0) - np.mean(ns, 0), 0, None))     # per-coefficient signal sd [px]
        log(f'{S}: removals done; coherent gradient signal sd [mas] ' + ', '.join(f'{K}: {np.round(110 * sig_g[K][:4], 3).tolist()}' for K in cohs))
        # z for Student-t weights from the in-sample residual of each removal
        Zr = {r: Rin[r] / np.sqrt(V * fk[:, None]) for r in rem}
        imgs = [np.asarray(ii) for _, ii in pd.Series(np.arange(n)).groupby([filt, det, ie]).groups.items()]
        bykey = {}
        for ii in imgs:
            bykey.setdefault((filt[ii[0]], det[ii[0]]), []).append(ii)
        for (f, d), ims in (bykey.items() if not XIE else []):
            ims = [ii for ii in ims if br[ii].sum() >= 30]
            if len(ims) > NI: ims = [ims[i] for i in rng.choice(len(ims), NI, replace=False)]
            for ii0 in ims:
                e_ = ie[ii0[0]]; s2 = se[ii0[0]] ** 2
                Xs = np.c_[np.ones(len(ii0)), u[ii0], v[ii0]]
                for half, hs in (('bright', br[ii0]), ('faint', ~br[ii0])):
                    for wmode in ('gauss', 'studt', 'cut05'):
                        pool_m = hs & (~nearcut[ii0] if wmode == 'cut05' else True)
                        pool = np.where(pool_m)[0]; nh = len(pool)
                        if nh < 5: continue
                        for N in NS:
                            if N > nh: continue
                            for mode in ('compact', 'random'):
                                for rep in range(3):
                                    if mode == 'compact':
                                        c0 = pool[rng.integers(nh)]; gl = pool[np.argsort((u[ii0][pool] - u[ii0][c0]) ** 2 + (v[ii0][pool] - v[ii0][c0]) ** 2)[:N]]
                                    else: gl = rng.choice(pool, N, replace=False)
                                    sel = ii0[gl]
                                    for a in (0, 1):
                                        for r in rem:
                                            w = W0[sel, a] * ((NU + 1) / (NU + Zr[r][sel, a] ** 2) if wmode == 'studt' else 1.0); sw = w.sum()
                                            base = float(np.sum(w * w * fk[sel] * V[sel, a])) / sw ** 2
                                            lat = s2 * float(np.sum(w * np.sqrt(fk[sel]) * (h[sel] - hbar[a][e_]))) ** 2 / sw ** 2
                                            if r == 'none':
                                                m = float(np.sum(w * B[sel, a]) / sw); pred = base + lat + tb[a][e_]
                                            elif r == 'sca1':
                                                ib = ii0[br[ii0]]; keep = np.setdiff1d(ib, sel)
                                                if len(keep) < 10: continue
                                                Xk = np.c_[np.ones(len(keep)), u[keep], v[keep]]; wk = W0[keep, a]
                                                Ai = np.linalg.inv((Xk * wk[:, None]).T @ Xk); c = Ai @ ((Xk * wk[:, None]).T @ B[keep, a])
                                                Xg = np.c_[np.ones(len(sel)), u[sel], v[sel]]; m = float(np.sum(w * (B[sel, a] - Xg @ c)) / sw)
                                                av = (w @ Xg) / sw; pred = base + float(av @ Ai @ av) + (lat if half == 'faint' else 0.0)
                                            else:
                                                K = r[3:]
                                                if (K, e_, a) not in NE: continue
                                                N_, b_ = NE[(K, e_, a)]; Xg = coh_X(det[sel], u[sel], v[sel], hb[sel], K); gb = br[sel]
                                                Ng = N_ - (Xg[gb] * W0[sel[gb], a][:, None]).T @ Xg[gb]; bg = b_ - (Xg[gb] * W0[sel[gb], a][:, None]).T @ B[sel[gb], a]
                                                Ai = np.linalg.inv(Ng); c = Ai @ bg; m = float(np.sum(w * (B[sel, a] - Xg @ c)) / sw)
                                                av = (w @ Xg) / sw; pred = base + float(av @ Ai @ av) + lat + tb[a][e_]
                                            G5.append(dict(set=S, filt=f, det=int(d), half=half, weights=wmode, removal=r, mode=mode, N=N, axis='xy'[a], m2=m * m, pred=pred))
                                    if N == nh: break
        log(f'{S}: G5 done')
        # Huber xi and G4 per SCA x filter on the in-sample removal residuals
        dm = np.r_[6.0, np.sqrt(RB[1:-1] * RB[2:])]; nb = len(RB) - 1
        for (f, d), ims in bykey.items():
            ims = [ii for ii in ims if len(ii) >= 30]
            if len(ims) > 15: ims = [ims[i] for i in rng.choice(len(ims), 15, replace=False)]
            sub = [ii if len(ii) <= NR else rng.choice(ii, NR, replace=False) for ii in ims]
            for r in rem:
                cf = {}
                for a in (0, 1):
                    s_, n_, p2, q2 = np.zeros(nb), np.zeros(nb), 0.0, 0
                    for ii in sub:
                        z = np.clip(Zr[r][ii, a], -2.5, 2.5); I, J = np.triu_indices(len(ii), 1)
                        dd = np.hypot(np.subtract(u[ii][I], u[ii][J]), np.subtract(v[ii][I], v[ii][J])) * 2044.0; b = np.digitize(dd, RB) - 1; ok = (b >= 0) & (b < nb)
                        s_ += np.bincount(b[ok], weights=(z[I] * z[J])[ok], minlength=nb); n_ += np.bincount(b[ok], minlength=nb); p2 += float(np.sum(z * z)); q2 += len(z)
                    xi = np.where(n_ > 0, s_ / np.maximum(n_, 1), 0) / (p2 / max(q2, 1)); cf[a] = np.clip(xi, 0, 0.95)
                    for kb in range(nb):
                        if n_[kb]: XI.append(dict(set=S, filt=f, det=int(d), removal=r, axis='xy'[a], r_lo=RB[kb], n_pairs=int(n_[kb]), xi=float(xi[kb])))
                lad = {0: [], 1: []}; Acam = {a: [np.zeros((7, 7)), np.zeros((7, 7))] for a in (0, 1)}
                for ii in sub:
                    XL = np.c_[np.ones(len(ii)), u[ii], v[ii]]; XC = leg_cam(u[ii], v[ii])
                    dd = np.hypot(np.subtract.outer(u[ii], u[ii]), np.subtract.outer(v[ii], v[ii])) * 2044.0
                    for a in (0, 1):
                        cc = np.interp(np.log(np.maximum(dd, 1.0)), np.log(dm), cf[a]); np.fill_diagonal(cc, 0)
                        Vt = V[ii, a]; Cm = np.diag(Vt) + se[ii[0]] ** 2 * np.outer(h[ii], h[ii])
                        if r.startswith('coh'):
                            K = r[3:]; Xg = coh_X(det[ii], u[ii], v[ii], hb[ii], K); Cm = Cm + (Xg * sig_g[K][None, :] ** 2) @ Xg.T
                        Ct = Cm + np.sqrt(np.outer(Vt, Vt)) * cc
                        Ci = np.linalg.inv(Cm); Ai = np.linalg.inv(XL.T @ Ci @ XL); Bm = XL.T @ Ci @ Ct @ Ci @ XL
                        lad[a].append(np.sqrt(np.diag(Ai @ Bm @ Ai) / np.diag(Ai)))
                        Pg = XL @ Ai @ XL.T @ Ci; Xq = XC - Pg @ XC; Acam[a][0] += Xq.T @ Ci @ Xq; Acam[a][1] += Xq.T @ Ci @ Ct @ Ci @ Xq
                for a in (0, 1):
                    if not lad[a]: continue
                    L_ = np.array(lad[a]); a_, b_ = Acam[a]
                    cp = float(np.median(np.sqrt(np.diag(np.linalg.inv(a_) @ b_ @ np.linalg.inv(a_)) / np.diag(np.linalg.inv(a_))))) if np.linalg.matrix_rank(a_) == 7 else np.nan
                    G4.append(dict(set=S, filt=f, det=int(d), removal=r, axis='xy'[a], ladder=float(np.median(L_)), ladder_offset=float(np.median(L_[:, 0])), camera_proxy=cp))
        log(f'{S}: xi + G4 done')
    if XIE: G5 = [dict(set='none', filt='', det=0, half='', weights='', removal='', mode='', N=0, axis='', m2=np.nan, pred=np.nan)]
    G5 = pd.DataFrame(G5); XI = pd.DataFrame(XI); G4 = pd.DataFrame(G4)
    G5.to_csv(outs['g5'], index=False); XI.to_csv(outs['xi'], index=False); G4.to_csv(outs['g4'], index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
    if not XIE:
        g = G5.groupby(['set', 'half', 'weights', 'removal', 'mode', 'N']).agg(m2=('m2', 'sum'), p=('pred', 'sum')).reset_index(); g['r'] = np.sqrt(g.m2 / g.p)
        print('\nG5 sqrt(emp/pred) held-out, per set x half x weights x removal x mode, by N:')
        print(g.pivot_table(index=['set', 'half', 'mode', 'weights', 'removal'], columns='N', values='r').round(2).to_string())
        gd = G5[G5['mode'] == 'compact'].groupby(['set', 'half', 'weights', 'removal', 'filt', 'det', 'N']).agg(m2=('m2', 'sum'), p=('pred', 'sum'), n=('m2', 'size')).reset_index()
        gd = gd[gd.n >= 6]; gd['r'] = np.sqrt(gd.m2 / gd.p)
        print('\nper SCA x filter (compact): fraction within [0.8, 1.2] at N = 10 / 50 / 200:')
        print(gd[gd.N.isin([10, 50, 200])].groupby(['set', 'half', 'weights', 'removal', 'N']).r.apply(lambda q: np.mean((q > 0.8) & (q < 1.2))).unstack('N').round(2).to_string())
    print('\nHuber xi median over SCA x filter x axis, per set x removal, by separation:'); print(XI.groupby(['set', 'removal', 'r_lo']).xi.median().unstack('r_lo').round(3).to_string())
    print('\nG4 median over SCA x filter x axis (ladder, offset, camera proxy) + worst SCA:')
    t = G4.groupby(['set', 'removal'])[['ladder', 'ladder_offset', 'camera_proxy']].median().round(3)
    t['ladder_SCAmax'] = G4.groupby(['set', 'removal', 'det']).ladder.median().groupby(['set', 'removal']).max().round(3); print(t.to_string())
    for S in (('L', 'M', 'Qv') if not XIE else ()):
        fig, ax = plt.subplots(2, 3, figsize=(18, 9), sharex=True, sharey=True)
        for i, half in enumerate(('bright', 'faint')):
            for j, wm in enumerate(('gauss', 'studt', 'cut05')):
                a = ax[i, j]
                for k, r in enumerate(rem):
                    for mode, ls in (('compact', '-'), ('random', ':')):
                        t = g[(g.set == S) & (g.half == half) & (g.weights == wm) & (g.removal == r) & (g['mode'] == mode)].sort_values('N')
                        a.plot(t.N, t.r, ls, marker='o', ms=2.5, color=f'C{k}', label=f'{r} {mode}' if (i == 0 and j == 0) else None)
                    t2 = gd[(gd.set == S) & (gd.half == half) & (gd.weights == wm) & (gd.removal == r)]
                    for d_, q in t2.groupby('det'):
                        q = q.groupby('N').agg(m2=('m2', 'sum'), p=('p', 'sum')).reset_index(); a.plot(q.N, np.sqrt(q.m2 / q.p), '-', color=f'C{k}', lw=0.25, alpha=0.4)
                a.axhspan(0.8, 1.2, color='g', alpha=0.08); a.axhline(1, color='k', lw=0.6); a.set_xscale('log'); a.set_yscale('log'); a.set_title(f'{S} TEST {half} half, weights {wm}', fontsize=8)
        ax[0, 0].legend(fontsize=6, ncol=2); [a.set_xlabel('N') for a in ax[-1]]
        fig.suptitle(f'j39b {S}: G5 sqrt(emp/pred), held-out; thick = all SCAs (solid compact, dotted random); thin = per SCA (compact)', fontsize=9)
        fig.tight_layout(); fo = RUN / 'figs' / f'g39b_{ot}_g5_{S}.png'; fig.savefig(fo, dpi=70); plt.close(fig); print(fo)
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.5)); fl = sorted(G4.filt.unique())
    for k, blk in enumerate(('ladder', 'camera_proxy')):
        a = ax[k]
        for j, S in enumerate(('L', 'M', 'Qv')):
            for q, r in enumerate(rem):
                t = G4[(G4.set == S) & (G4.removal == r)]
                a.scatter(t.filt.map({f: i for i, f in enumerate(fl)}) + (j - 1) * 0.28 + (q - 1.5) * 0.06, t[blk], s=5, color=f'C{q}', marker='os^'[j], label=f'{S} {r}', alpha=0.6)
        a.axhline(1, color='k', lw=0.6); a.axhline(1.2, color='r', ls='--', lw=0.6); a.set_xticks(range(len(fl))); a.set_xticklabels(fl); a.set_yscale('log')
        a.set_title(f'G4 {blk} with Huber xi after each removal (colour = removal; marker = set o L, s M, ^ Qv); per SCA x filter x axis', fontsize=8)
    ax[0].legend(fontsize=5.5, ncol=3); fig.tight_layout(); fo = RUN / 'figs' / f'g39b_{ot}_g4.png'; fig.savefig(fo, dpi=70); plt.close(fig); print(fo)


if __name__ == '__main__':
    main()
