"""j34c3 (12-12, coordinator): j34c2 + G4 ladder and G5 bulk means separately for the bright and faint half (cell-median mag split) and all; outputs gates5_*.  j34c2 (12-12): j34c with the total covariance from jerr_v4.full_cov (diag = total V; kernel form abs or corrcoef; j34c clipped V - K(0) at 1e-10, wrong where K(0) > V).  j34c (12-12, v3_1211d pass 2 gates; user decision 12-12, option B): gates of a jerr_v4 error model (schema /6) on the pass-1 used rows
(gates/errstats_1212_rows.parquet).  Everything per set x filter x SCA (never pooled across SCAs; summaries are medians over SCAs).
 G1 robust z^2 = median((r/sqrt(V))^2)/0.45494 and pulls (mu, robust sigma) per SCA x filter x row class x axis x 0.5-mag bin.
 G2 within-image correlation xi(d) of (a) r/sqrt(V) and (b) whitened residuals L^-1 r with Cov = diag(V - K(0)) + K(d) (Cholesky per image and
    axis); (b) should be ~0 at d > 0.
 G3 per-exposure near-cut (cut..cut+1) mean offsets: chi2/dof of the exposure means about their weighted mean, BEFORE (1211d_p2, independent
    errors) and AFTER (this model, mean error from the full covariance w' Cov w / (sum w)^2).
 G4 information ratio (mandatory, user 12-12): per image the ladder (scaoff + scalin: 1, dx, dy per axis) and a camera proxy (2-d Legendre
    degree 2-3 terms, accumulated over the sampled images of a filter x SCA with each image's ladder profiled out): sigma of the option-B
    (diagonal-weighted) estimator under the full covariance (sandwich) / its nominal diagonal sigma, and sigma_GLS / nominal.
 G5 bulk-mean gate (mandatory): variance of the weighted mean residual of N stars of one image, compact groups (N nearest neighbours of a random
    star) and random groups, N = 1 .. all; empirical / predicted under B (1 / sum w) and under the full kernel (w' Cov w / (sum w)^2).
    Caveat: residuals are post-ladder (the image affine is removed with all stars), which suppresses the empirical variance of large groups.
usage: j34c_gates_v4.py <errmodel version> [--before 1211d_p2]
Writes gates/gates5_<version>_{z2,xi,expo,info,bulk}.csv and figs/gates5_<version>_{z2,xi,expo,info,bulk}.png (never overwrites)."""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jerr_v3, jerr_v4
from numpy.polynomial import legendre as Lg

RUN = Path(__file__).resolve().parent.parent
MAD = 0.45494; PXMAS = 110.0; SETS = ('L', 'M', 'Qv', 'P'); SETC = {'L': 'C2', 'M': 'C1', 'Qv': 'C0', 'P': 'C4'}
RB = np.array([0, 12.5, 25, 50, 100, 200, 400, 800, 1600, 4200]); NS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 100000]
log = lambda s: print(time.strftime('%m-%d %H:%M:%S'), s, flush=True)
rng = np.random.default_rng(20261212)


def leg_cam(u, v):
    """2-d Legendre terms of total degree 2..3 (7 terms) at u, v in [-1, 1]."""
    cols = []
    for i in range(4):
        for j in range(4 - i):
            if 2 <= i + j <= 3: cols.append(Lg.legval(u, np.eye(4)[i]) * Lg.legval(v, np.eye(4)[j]))
    return np.c_[tuple(cols)]


def main():
    ver = sys.argv[1]; A = sys.argv; before = A[A.index('--before') + 1] if '--before' in A else '1211d_p2'
    outs = {k: RUN / 'gates' / f'gates5_{ver}_{k}.csv' for k in ('z2', 'xi', 'expo', 'info', 'bulk')}
    for p in outs.values():
        if p.exists(): raise SystemExit(f'{p} exists (never overwrite)')
    EM = jerr_v4.load(RUN / 'gates' / f'errmodel_{ver}.json'); E0 = jerr_v3.load(RUN / 'gates' / f'errmodel_{before}.json')
    cut = {k: float(v) for k, v in json.load(open(RUN / 'gates' / 'bright_cut_1211.json'))['adopted'].items()}
    R = pd.read_parquet(RUN / 'gates' / 'errstats_1212_rows.parquet', columns=['set', 'det', 'filt', 'rcls', 'expkey', 'x', 'y', 'mag', 'm_read1', 'rpx', 'rpy', 'x_err', 'y_err'])
    V = jerr_v4.var_pix(EM, R.det.to_numpy(), R.filt.to_numpy(), R.rcls.to_numpy(), R.mag.to_numpy(), R.m_read1.to_numpy(), R.x_err.to_numpy(), R.y_err.to_numpy())
    col0 = np.where(R.rcls.str.endswith('_col'), 0.0, np.nan)
    V0 = jerr_v3.var_pix(E0, R.det.to_numpy(), R.filt.to_numpy(), R.mag.to_numpy(), col0, R.x_err.to_numpy(), R.y_err.to_numpy())
    R['Vx'], R['Vy'], R['V0x'], R['V0y'] = V[:, 0], V[:, 1], V0[:, 0], V0[:, 1]
    R['zx'], R['zy'] = R.rpx / np.sqrt(R.Vx), R.rpy / np.sqrt(R.Vy)
    log(f'{len(R):,} rows; model {ver} (/6), before {before}')
    # ---- G1
    R['mb'] = np.floor(R.mag * 2) / 2 + 0.25; z = []
    for (S, f, d, c, mb), h in R.groupby(['set', 'filt', 'det', 'rcls', 'mb']):
        if len(h) < 30: continue
        for ax in ('x', 'y'):
            v = h[f'z{ax}'].to_numpy(); med = np.median(v)
            z.append(dict(set=S, filt=f, det=d, rcls=c, mb=mb, axis=ax, n=len(h), rz2=float(np.median(v * v) / MAD), mu=float(med), sig=float(1.4826 * np.median(np.abs(v - med)))))
    Z = pd.DataFrame(z); Z.to_csv(outs['z2'], index=False)
    print('\nG1 robust z^2, median over SCAs, per set x filter x row-class prefix (x / y); per mag bin in the csv:')
    Z['pre'] = Z.rcls.str.split('_').str[0]
    print(Z.groupby(['set', 'filt', 'pre', 'axis']).rz2.median().round(3).unstack(['pre', 'axis']).to_string())
    print('G1 pulls mu / sigma, median over all cells, per set x prefix x axis:')
    print(Z.groupby(['set', 'pre', 'axis'])[['mu', 'sig', 'rz2']].median().round(3).to_string())
    # ---- per image sample loop: G2, G4, G5
    xi, info, bulk = [], [], []
    for (S, f, d), h in R.groupby(['set', 'filt', 'det']):
        imgs = [g for _, g in h.groupby('expkey') if len(g) >= 30]
        mcell = float(h.mag.median())
        if not imgs: continue
        if len(imgs) > 15: imgs = [imgs[i] for i in rng.choice(len(imgs), 15, replace=False)]
        Acam = {a: [np.zeros((7, 7)), np.zeros((7, 7)), np.zeros((7, 7))] for a in 'xy'}
        for g in imgs:
            if len(g) > 600: g = g.iloc[rng.choice(len(g), 600, replace=False)]
            x, y = g.x.to_numpy(float), g.y.to_numpy(float); n = len(g); iu = np.triu_indices(n, 1)
            sep = np.hypot(x[iu[0]] - x[iu[1]], y[iu[0]] - y[iu[1]]); b = np.digitize(sep, RB) - 1; okb = (b >= 0) & (b < len(RB) - 1)
            u, v = x / 2044.0 - 1, y / 2044.0 - 1
            XL = np.c_[np.ones(n), u, v]; XC = leg_cam(u, v)
            mg = g.mag.to_numpy(float); halves = {'all': np.ones(n, bool), 'bright': mg <= mcell, 'faint': mg > mcell}   # j34c3: cell-median split
            for ax in 'xy':
                r = g[f'rp{ax}'].to_numpy(); Vt = g[f'V{ax}'].to_numpy(); C = jerr_v4.full_cov(EM, int(d), f, ax, x, y, Vt)   # j34c2: diag = total V (no double count), kform abs or corrcoef
                try: L = np.linalg.cholesky(C)
                except np.linalg.LinAlgError: continue
                wv = np.linalg.solve(L, r); zz = r / np.sqrt(Vt)
                for nm, vec in (('diag', zz), ('white', wv)):
                    p = vec[iu[0]] * vec[iu[1]]
                    s_ = np.bincount(b[okb], weights=p[okb], minlength=len(RB) - 1); n_ = np.bincount(b[okb], minlength=len(RB) - 1)
                    for k in range(len(RB) - 1):
                        if n_[k]: xi.append(dict(set=S, filt=f, det=d, axis=ax, kind=nm, r_lo=RB[k], n_pairs=int(n_[k]), s=float(s_[k])))
                # G4 ladder (per image) and camera proxy (accumulated, ladder profiled out)
                W = 1.0 / Vt; Ci = np.linalg.inv(C)
                for half, hs in halves.items():                      # j34c3: ladder information per magnitude half (bright / faint) and all
                    if hs.sum() < 10: continue
                    XLh, Wh, Ch = XL[hs], W[hs], C[np.ix_(hs, hs)]
                    A_ = XLh.T @ (Wh[:, None] * XLh); Ai = np.linalg.inv(A_); B_ = (XLh * Wh[:, None]).T @ Ch @ (XLh * Wh[:, None])
                    sand = np.sqrt(np.diag(Ai @ B_ @ Ai) / np.diag(Ai)); gls = np.sqrt(np.diag(np.linalg.inv(XLh.T @ np.linalg.inv(Ch) @ XLh)) / np.diag(Ai))
                    info.append(dict(set=S, filt=f, det=d, axis=ax, block='ladder', half=half, n=int(hs.sum()), ratio_B_true=float(np.median(sand)), ratio_gls=float(np.median(gls)),
                                     ratio_B_true_offset=float(sand[0]), ratio_B_true_lin=float(np.median(sand[1:]))))
                P_ = XL @ Ai @ (XL * W[:, None]).T; Xt = XC - P_ @ XC
                Pg = XL @ np.linalg.inv(XL.T @ Ci @ XL) @ XL.T @ Ci; Xg = XC - Pg @ XC
                Acam[ax][0] += Xt.T @ (W[:, None] * Xt); Acam[ax][1] += (Xt * W[:, None]).T @ C @ (Xt * W[:, None]); Acam[ax][2] += Xg.T @ Ci @ Xg
                # G5 bulk means
                for half, hs in halves.items():                      # j34c3: bulk means within a magnitude half (faint = dwarf-member-like)
                    pool = np.flatnonzero(hs); nh = len(pool)
                    if nh < 5: continue
                    for N in NS:
                        NN = min(N, nh)
                        if N > nh and N != 100000: continue
                        for mode in ('compact', 'random'):
                            for rep in range(3 if NN < nh else 1):
                                if mode == 'compact':
                                    c0 = pool[rng.integers(nh)]; sel = pool[np.argsort((x[pool] - x[c0]) ** 2 + (y[pool] - y[c0]) ** 2)[:NN]]
                                else: sel = rng.choice(pool, NN, replace=False)
                                w = W[sel]; m = float(np.sum(w * r[sel]) / w.sum())
                                pB = 1.0 / w.sum(); pK = float(w @ C[np.ix_(sel, sel)] @ w) / w.sum() ** 2
                                bulk.append(dict(set=S, filt=f, det=d, axis=ax, half=half, mode=mode, N=NN if N != 100000 else -1, n_img=nh, m2=m * m, predB=pB, predK=pK))
                                if NN == nh: break
        for ax in 'xy':
            a, bm, ag = Acam[ax]
            if np.linalg.matrix_rank(a) < 7: continue
            ai = np.linalg.inv(a); sand = np.sqrt(np.diag(ai @ bm @ ai) / np.diag(ai)); gls = np.sqrt(np.diag(np.linalg.inv(ag)) / np.diag(ai))
            info.append(dict(set=S, filt=f, det=d, axis=ax, block='camera_proxy', half='all', n=len(imgs), ratio_B_true=float(np.median(sand)), ratio_gls=float(np.median(gls)),
                             ratio_B_true_offset=np.nan, ratio_B_true_lin=float(np.max(sand))))
    XI = pd.DataFrame(xi).groupby(['set', 'filt', 'det', 'axis', 'kind', 'r_lo']).agg(n_pairs=('n_pairs', 'sum'), s=('s', 'sum')).reset_index()
    XI['xi'] = XI.s / XI.n_pairs; XI.to_csv(outs['xi'], index=False)
    IN = pd.DataFrame(info); IN.to_csv(outs['info'], index=False); BU = pd.DataFrame(bulk); BU.to_csv(outs['bulk'], index=False)
    print('\nG2 within-image xi of normalised residuals, median over SCAs x filters, per set x kind x axis by separation [px] (diag r/sqrt(V); white L^-1 r):')
    print(XI.groupby(['set', 'kind', 'axis', 'r_lo']).xi.median().round(3).unstack('r_lo').to_string())
    print('\nG4 information ratio (median over images / SCAs): sigma(option-B estimator, true cov) / nominal, and sigma_GLS / nominal, per set x block x axis:')
    print(IN.groupby(['set', 'block', 'half', 'axis'])[['ratio_B_true', 'ratio_B_true_offset', 'ratio_B_true_lin', 'ratio_gls']].median().round(3).to_string())
    print('   per filter (ladder, x):'); print(IN[(IN.block == 'ladder') & (IN.axis == 'x') & (IN.half == 'all')].groupby(['set', 'filt'])[['ratio_B_true', 'ratio_gls']].median().round(3).unstack('set').to_string())
    g = BU.groupby(['set', 'half', 'mode', 'N']).agg(m2=('m2', 'sum'), pB=('predB', 'sum'), pK=('predK', 'sum'), n=('m2', 'size')).reset_index()
    g['sd_ratio_B'] = np.sqrt(g.m2 / g.pB); g['sd_ratio_K'] = np.sqrt(g.m2 / g.pK); g['sd_K_over_B'] = np.sqrt(g.pK / g.pB)
    print('\nG5 bulk mean of N stars in one image: sqrt(empirical / predicted) under B and under the kernel, and predicted sd K / B, per set x mode x N (N=-1: all):')
    print(g.round(3).to_string())
    gf = BU[BU['mode'] == 'compact'].groupby(['set', 'half', 'filt', 'N']).agg(m2=('m2', 'sum'), pB=('predB', 'sum'), pK=('predK', 'sum')).reset_index()
    gf['B'] = np.sqrt(gf.m2 / gf.pB); gf['K'] = np.sqrt(gf.m2 / gf.pK)
    print('G5 per set x filter (compact groups): sqrt(empirical/pred) under B | under kernel, at N = 10, 50, 100, 200:')
    print(gf[gf.N.isin([10, 50, 100, 200])].pivot_table(index=['set', 'half', 'filt'], columns='N', values=['B', 'K']).round(2).to_string())
    # ---- G3 per-exposure near-cut chi2/dof
    ex = []
    nz = R[(R.mag >= R.filt.map(cut)) & (R.mag < R.filt.map(cut) + 1.0)]
    for (S, f, d, pre), h in nz.groupby(['set', 'filt', 'det', nz.rcls.str.split('_').str[0]]):
        ms = {a: [] for a in ('x0', 'y0', 'x1', 'y1')}
        for ek, g in h.groupby('expkey'):
            if len(g) < 10: continue
            x, y = g.x.to_numpy(float), g.y.to_numpy(float)
            for ax in 'xy':
                r = g[f'rp{ax}'].to_numpy()
                w0 = 1 / g[f'V0{ax}'].to_numpy(); ms[ax + '0'].append((np.sum(w0 * r) / w0.sum(), 1 / w0.sum()))
                Vt = g[f'V{ax}'].to_numpy(); C = jerr_v4.full_cov(EM, int(d), f, ax, x, y, Vt); w = 1 / Vt
                ms[ax + '1'].append((np.sum(w * r) / w.sum(), float(w @ C @ w) / w.sum() ** 2))
        for k, L_ in ms.items():
            if len(L_) < 3: continue
            m, v = np.array(L_).T; mu = np.sum(m / v) / np.sum(1 / v)
            ex.append(dict(set=S, filt=f, det=d, pre=pre, axis=k[0], when='before' if k[1] == '0' else 'after', n_exp=len(L_), chi2_dof=float(np.sum((m - mu) ** 2 / v) / (len(L_) - 1))))
    EX = pd.DataFrame(ex); EX.to_csv(outs['expo'], index=False)
    print('\nG3 per-exposure near-cut chi2/dof, median over SCAs, per set x filter (before -> after), x / y, Gaia and self rows:')
    print(EX.groupby(['set', 'filt', 'pre', 'axis', 'when']).chi2_dof.median().round(2).unstack(['when']).unstack(['pre', 'axis']).to_string())
    figs(ver, Z, XI, EX, IN, g)


def figs(ver, Z, XI, EX, IN, g):
    fo = RUN / 'figs' / f'gates5_{ver}_z2.png'
    fl = sorted(Z.filt.unique()); cl = sorted(Z.rcls.unique())
    fig, ax = plt.subplots(len(fl), len(cl), figsize=(5 * len(cl), 2.6 * len(fl)), sharex=True, sharey=True)
    for i, f in enumerate(fl):
        for j, c in enumerate(cl):
            a = ax[i, j]
            for (S, d, axn), h in Z[(Z.filt == f) & (Z.rcls == c)].groupby(['set', 'det', 'axis']):
                h = h.sort_values('mb'); a.plot(h.mb, h.rz2, '-' if axn == 'x' else ':', color=SETC[S], lw=0.6, alpha=0.6)
            a.axhline(1, color='k', lw=0.6); a.set_ylim(0.4, 2.0); a.set_title(f'{f} {c}', fontsize=8)
            if i == len(fl) - 1: a.set_xlabel('mag')
    fig.suptitle(f'G1 robust z^2 vs mag, one line per set x SCA x axis (solid x, dotted y; L green, M orange, Qv blue, P purple), model {ver}', fontsize=11)
    fig.tight_layout(); fig.savefig(fo, dpi=70); plt.close(fig); print(fo)
    fo = RUN / 'figs' / f'gates5_{ver}_xi.png'
    fig, ax = plt.subplots(2, 4, figsize=(22, 8), sharey=True)
    for j, S in enumerate(SETS):
        for i, axn in enumerate('xy'):
            a = ax[i, j]
            for (f, d), h in XI[(XI.set == S) & (XI.axis == axn) & (XI.kind == 'white')].groupby(['filt', 'det']):
                h = h[h.r_lo > 0]; a.plot(h.r_lo, h.xi, '-', color='C0', lw=0.4, alpha=0.4)
            for (f, d), h in XI[(XI.set == S) & (XI.axis == axn) & (XI.kind == 'diag')].groupby(['filt', 'det']):
                h = h[h.r_lo > 0]; a.plot(h.r_lo, h.xi, '-', color='C3', lw=0.4, alpha=0.3)
            a.set_xscale('log'); a.axhline(0, color='k', lw=0.6); a.set_ylim(-0.2, 0.6); a.set_title(f'{S} {axn}: red r/sqrt(V), blue whitened (one line per filter x SCA)')
            a.set_xlabel('separation lower edge [px]')
    fig.suptitle(f'G2 within-image correlation of normalised residuals, model {ver}', fontsize=11); fig.tight_layout(); fig.savefig(fo, dpi=70); plt.close(fig); print(fo)
    fo = RUN / 'figs' / f'gates5_{ver}_expo.png'
    fig, ax = plt.subplots(1, 2, figsize=(18, 6))
    for i, pre in enumerate(('gaia', 'self')):
        a = ax[i]; P = EX[EX.pre == pre].pivot_table(index=['set', 'filt', 'det', 'axis'], columns='when', values='chi2_dof').reset_index()
        for S in SETS:
            h = P[P.set == S]; a.scatter(h.before, h.after, s=6, color=SETC[S], label=S)
        a.plot([0.1, 100], [0.1, 100], 'k-', lw=0.5); a.axhline(1, color='0.5', lw=0.5); a.set_xscale('log'); a.set_yscale('log'); a.set_xlabel('chi2/dof before (1211d_p2, independent)')
        a.set_ylabel('chi2/dof after (kernel)'); a.set_title(f'G3 {pre} rows: per-exposure near-cut mean offsets (one dot per set x filter x SCA x axis)'); a.legend()
    fig.tight_layout(); fig.savefig(fo, dpi=70); plt.close(fig); print(fo)
    fo = RUN / 'figs' / f'gates5_{ver}_info.png'
    fig, ax = plt.subplots(1, 2, figsize=(18, 6), sharey=True)
    fl = sorted(IN.filt.unique())
    for i, blk in enumerate(('ladder', 'camera_proxy')):
        a = ax[i]
        for j, S in enumerate(SETS):
            h = IN[(IN.block == blk) & (IN.set == S) & (IN.half == 'all')].groupby(['filt', 'det', 'axis']).ratio_B_true.median().reset_index()
            xs = h.filt.map({f: k for k, f in enumerate(fl)}) + (j - 1.5) * 0.18
            a.scatter(xs, h.ratio_B_true, s=6, color=SETC[S], label=S)
        a.axhline(1, color='k', lw=0.6); a.axhline(1.2, color='r', lw=0.6, ls='--'); a.set_xticks(range(len(fl))); a.set_xticklabels(fl)
        a.set_title(f'G4 {blk}: sigma(option B, true cov) / nominal (one dot per set x filter x SCA x axis; red = 20%)'); a.legend()
    fig.tight_layout(); fig.savefig(fo, dpi=70); plt.close(fig); print(fo)
    fo = RUN / 'figs' / f'gates5_{ver}_bulk.png'
    fig, ax = plt.subplots(3, 4, figsize=(24, 15), sharey=True)
    for i, half in enumerate(('all', 'bright', 'faint')):
      for j, S in enumerate(SETS):
        a = ax[i, j]
        for mode, ls in (('compact', '-'), ('random', '--')):
            h = g[(g.set == S) & (g['mode'] == mode) & (g.half == half)].copy(); h['Nx'] = np.where(h.N < 0, 2000, h.N); h = h.sort_values('Nx')
            a.plot(h.Nx, h.sd_ratio_B, ls, color='C3', marker='o', ms=3, label=f'{mode}: empirical / B')
            a.plot(h.Nx, h.sd_ratio_K, ls, color='C0', marker='o', ms=3, label=f'{mode}: empirical / kernel')
            a.plot(h.Nx, h.sd_K_over_B, ls, color='0.4', marker='x', ms=3, label=f'{mode}: predicted kernel / B')
        a.set_xscale('log'); a.axhline(1, color='k', lw=0.6); a.axhline(1.2, color='r', lw=0.6, ls=':'); a.set_title(f'G5 {S} {half} half: sd ratio of the mean of N stars in one image (N=2000: all)', fontsize=9)
        a.set_xlabel('N'); a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(fo, dpi=70); plt.close(fig); print(fo)


if __name__ == '__main__':
    main()
