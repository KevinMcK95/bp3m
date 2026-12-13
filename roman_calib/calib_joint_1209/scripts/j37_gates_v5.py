"""j37 (12-13, option A' approved): HELD-OUT gates of the jerr_v5 error model (schema /7: per-set diagonal V given the latent + per-exposure
2-D latent with loading h_f and prior sigma per set x filter, marginalised by jsolve_v5 'lat') on TEST images only (sets L, M, Qv; P has no
TEST images).  Camera = pass-1 CAL camera (out/<cam>.json, fixed, incl. the reference-file e1); per set one jsolve_v5 solve on the TEST rows:
  A' : terms aff + lat (latent marginalised; weights inv(M diag(V) M^T))       B : terms aff only, same V (reference: latent ignored)
Gates (per set x filter x SCA; never pooled over SCAs; summaries = medians over SCAs):
 G1 pulls z = r_px / sqrt(V (1 - lev)) of the A' residual (leverage from the key / Gaia-prior elimination): mu, sd, robust sd, z^2 per SCA x
    filter x row class x half (cell-median mag split) x axis; per 0.5-mag bin in the csv.
 G2 within-image xi(d) of z (A' and B residuals); its A' median over SCAs per set x filter (clipped >= 0) = the empirical residual
    correlation coefficient c(d) used as K_extra = sqrt(V_i V_j) c(d) in G4 / G5 ('kernel still needed?').
 G3 per-exposure near-cut (cut..cut+1) weighted mean offsets: chi2/dof about their weighted mean, B (before) vs A' (after), per SCA x filter x prefix.
 G4 information ratio per image (<= 15 images x <= 600 rows per SCA x filter): model C_m = diag V + sigma_e^2 h h^T (the image's marginal
    covariance under A'), truth C_t = C_m + K_extra; ladder (1, u, v) per axis, GLS with C_m: sigma_true / sigma_nominal (sandwich); camera
    proxy (Legendre degree 2-3, ladder profiled out) accumulated per SCA x filter.
 G5 bulk means with the per-exposure affine fitted from BRIGHT stars only (no latent fit; key deltas from the A' solve): faint rows (and
    bright rows) of one image, compact / random groups N = 1..200, all; empirical mean^2 vs predicted
      A' : [sum w^2 f V + sigma_e^2 (sum w sqrt(f) (h - <h>_bright,e))^2] / (sum w)^2 + 1 / sum_bright,e w     (f = 1 - lev: key absorption)
      A'+K: + sum_{i != j} w_i w_j sqrt(f_i f_j V_i V_j) c(d_ij) / (sum w)^2
      B  : first and last terms only (latent ignored).
usage: j37_gates_v5.py <gtag> <cam tag> <errmodel version> [--sets L,M,Qv] [--cell_target 2000]
Writes gates/g5_<gtag>_{g1,g2,g3,g4,g5}.csv and figs/g5_<gtag>_*.png (never overwrites)."""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from numpy.polynomial import legendre as Lg
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jprep_v4 as jprep, jsolve_v5 as JS, roman_wfi as RW, jerr_v5, jw4
import j09j_gates as G9
from j15_detframe import layout, frame, finish, NP, H

RUN = Path(__file__).resolve().parent.parent; MAD = 0.45494
RB = np.array([0, 12.5, 25, 50, 100, 200, 400, 800, 1600, 4200]); NS = [1, 2, 5, 10, 20, 50, 100, 200, 100000]
SETC = {'L': 'C2', 'M': 'C1', 'Qv': 'C0', 'P': 'C4'}
log = lambda s: print(time.strftime('%m-%d %H:%M:%S'), s, flush=True)
rng = np.random.default_rng(20261213)
arg = lambda A, k, d=None: A[A.index(k) + 1] if k in A else d


def leg_cam(u, v):
    cols = []
    for i in range(4):
        for j in range(4 - i):
            if 2 <= i + j <= 3: cols.append(Lg.legval(u, np.eye(4)[i]) * Lg.legval(v, np.eye(4)[j]))
    return np.c_[tuple(cols)]


def cov_r(M, vp):
    return np.einsum('nij,nj,nkj->nik', M, vp, M)


def cfun(XIs, S, f):
    """empirical residual correlation coefficient c(d) (A', median over SCAs, clipped >= 0) as a function of separation [px]."""
    t = XIs.get((S, f))
    if t is None: return lambda d: np.zeros_like(d)
    dm = np.r_[6.0, np.sqrt(RB[1:-1] * RB[2:])]; v = np.clip(np.nan_to_num(t), 0, 0.95)
    return lambda d: np.interp(np.log(np.maximum(d, 1.0)), np.log(dm), v)


def solve_set(S, cam, em, BC, ct):
    P = jprep.load([S], ['TEST'], cell_target=ct, log=log, bright_cut=BC, e1_mode=cam['cfg'].get('e1_mode', 'full'))
    fixed = G9.camera_pred(cam, P) + P['e1fix']
    X = P['X']; filt = P['filt']; g = P['D']['is_gaia']; rc = jerr_v5.cls_of(g, P['D']['col'])
    mr1 = jw4.m_read1(X)
    V = jerr_v5.var_pix(em, X.det.to_numpy(), filt, X.set.to_numpy(), rc, X.mag.to_numpy(), mr1, X.x_err.to_numpy(), X.y_err.to_numpy())
    h = jerr_v5.h_lat(em, filt, X.mag.to_numpy())
    E = P['E']; ls = np.array([jerr_v5.lat_sigma(em, s_, f_) for s_, f_ in zip(E.set, E.filt)])
    D = dict(P['D'], hlat=h); M = D['M']; W = np.linalg.inv(cov_r(M, V)); r = P['r'] - fixed
    use = np.isfinite(V).all(1) & np.isfinite(r).all(1)
    out = {}
    for lab, terms in (('A', ['aff', 'lat']), ('B', ['aff'])):
        cfg = dict(cam['cfg']); cfg['terms'] = terms; cfg['lat_sigma_px'] = ls.tolist()
        des = JS.Design(cfg, len(E), RW.N_SCA, RW.FILTERS, False); wp = des.prior()
        sol = JS.solve(dict(D=D, design=des), r, W, P['Jt'], P['kidx'], P['Pk'], wp, use, KZ=P['KZ'], gkey_fn=P['gkey_fn'], log=log)
        pred = JS.predict(des, D, sol['theta']); e = r - pred - sol['dl']
        out[lab] = dict(e=e, lev=sol['lev'], dl=sol['dl'], theta=sol['theta'], des=des)
        log(f'{S}: solve {lab} done ({des.P} params)')
    return P, X, filt, rc, mr1, V, h, ls, D, M, W, r, use, out


def bright_aff_resid(P, D, M, W, r, dl, bright, use, cfg0):
    """per exposure: focal-plane affine (aff block) fitted on BRIGHT rows only, applied to all rows; returns sky residual and per-exposure
    translation variance (px^2, per axis, approx via the bright weights)."""
    cfg = dict(cfg0); cfg['terms'] = ['aff']; da = JS.Design(cfg, len(P['E']), RW.N_SCA, RW.FILTERS, False)
    rb = r - dl; n = len(rb); Xa = da.rows(D)
    wb = (bright & use).astype(float)
    Wb = JS.bdiag(np.nan_to_num(W) * wb[:, None, None])
    N = (Xa.T @ Wb @ Xa).toarray() + np.eye(da.P) * 1e-9; b = Xa.T @ (Wb @ np.nan_to_num(rb).ravel())
    th = np.linalg.solve(N, b)
    return rb - (Xa @ th).reshape(n, 2)


def main():
    A = sys.argv; gtag, ctag, ever = A[1], A[2], A[3]
    sets = arg(A, '--sets', 'L,M,Qv').split(','); ct = int(arg(A, '--cell_target', 2000))
    outs = {k: RUN / 'gates' / f'g5_{gtag}_{k}.csv' for k in ('g1', 'g2', 'g3', 'g4', 'g5')}
    for p in outs.values():
        if p.exists(): raise SystemExit(f'{p} exists (never overwrite)')
    cam = json.load(open(RUN / 'out' / f'{ctag}.json')); em = jerr_v5.load(RUN / 'gates' / f'errmodel_{ever}.json')
    BC = json.load(open(RUN / 'gates' / 'bright_cut_1211.json'))['adopted']
    cut = {k: float(v) for k, v in BC.items()}
    g1, g2, g3, g4, g5 = [], [], [], [], []
    for S in sets:
        P, X, filt, rc, mr1, V, h, ls, D, M, W, r, use, sol = solve_set(S, cam, em, BC, ct)
        Mi = np.linalg.inv(M); det = X.det.to_numpy(); mag = X.mag.to_numpy(); ek = X.expkey.to_numpy(); ie = D['ie']
        x, y = X.x.to_numpy(float), X.y.to_numpy(float); pre = np.where(P['D']['is_gaia'], 'gaia', 'self')
        cm = pd.Series(mag).groupby([filt, det]).transform('median').to_numpy(); faint = mag > cm
        sig_e = ls[ie]
        Z = {}
        for lab in ('A', 'B'):
            e = sol[lab]['e']; lev = np.clip(np.nan_to_num(sol[lab]['lev']), 0, 0.95)
            rp = np.einsum('nij,nj->ni', Mi, e); Z[lab] = rp / np.sqrt(V * (1 - lev)[:, None])
        f_k = np.clip(1 - np.nan_to_num(sol['A']['lev']), 0.05, 1)
        # ---- G1
        mb = np.floor(mag * 2) / 2 + 0.25
        T = pd.DataFrame(dict(det=det, filt=filt, rc=rc, half=np.where(faint, 'faint', 'bright'), mb=mb, zx=Z['A'][:, 0], zy=Z['A'][:, 1]))[use]
        for (f, d, c, hf), t in T.groupby(['filt', 'det', 'rc', 'half']):
            if len(t) < 20: continue
            for ax in 'xy':
                v = t[f'z{ax}'].to_numpy(); med = np.median(v)
                g1.append(dict(set=S, filt=f, det=int(d), rcls=c, half=hf, axis=ax, mb=-1, n=len(t), mu=float(v.mean()), sd=float(v.std()),
                               rsd=float(1.4826 * np.median(np.abs(v - med))), z2=float(np.median(v * v) / MAD)))
        for (f, d, c, m_), t in T.groupby(['filt', 'det', 'rc', 'mb']):
            if len(t) < 30: continue
            for ax in 'xy':
                v = t[f'z{ax}'].to_numpy(); med = np.median(v)
                g1.append(dict(set=S, filt=f, det=int(d), rcls=c, half='bin', axis=ax, mb=float(m_), n=len(t), mu=float(v.mean()), sd=float(v.std()),
                               rsd=float(1.4826 * np.median(np.abs(v - med))), z2=float(np.median(v * v) / MAD)))
        log(f'{S}: G1 done')
        # ---- image sampling (exposure x SCA)
        img = pd.Series(np.arange(len(X)))[use].groupby([filt[use], det[use], ek[use]]).apply(lambda s_: s_.to_numpy())
        # ---- G2 xi
        xi = {}
        for (f, d), grp in img.groupby(level=[0, 1]):
            ims = [ii for ii in grp.values if len(ii) >= 30]
            if len(ims) > 15: ims = [ims[i] for i in rng.choice(len(ims), 15, replace=False)]
            for ii in ims:
                if len(ii) > 600: ii = rng.choice(ii, 600, replace=False)
                I, J_ = np.triu_indices(len(ii), 1); dd = np.hypot(x[ii][I] - x[ii][J_], y[ii][I] - y[ii][J_]); b = np.digitize(dd, RB) - 1; ok = (b >= 0) & (b < len(RB) - 1)
                for lab in ('A', 'B'):
                    for a, ax in enumerate('xy'):
                        z = Z[lab][ii, a]; p = (z[I] * z[J_])[ok]
                        s_ = np.bincount(b[ok], weights=p, minlength=len(RB) - 1); n_ = np.bincount(b[ok], minlength=len(RB) - 1)
                        k_ = (f, int(d), lab, ax); xi[k_] = (xi.get(k_, (0, 0))[0] + s_, xi.get(k_, (0, 0))[1] + n_)
        XIs = {}
        for (f, d, lab, ax), (s_, n_) in xi.items():
            for k in range(len(RB) - 1):
                if n_[k]: g2.append(dict(set=S, filt=f, det=d, model=lab, axis=ax, r_lo=RB[k], n_pairs=int(n_[k]), xi=float(s_[k] / n_[k])))
        G2 = pd.DataFrame([q for q in g2 if q['set'] == S])
        for f, t in G2[G2.model == 'A'].groupby('filt'):
            XIs[(S, f)] = t.groupby('r_lo').xi.median().reindex(RB[:-1]).to_numpy()
        log(f'{S}: G2 done')
        # ---- G3 per-exposure near-cut means
        nz = use & (mag >= np.array([cut[f] for f in filt])) & (mag < np.array([cut[f] for f in filt]) + 1)
        for lab in ('B', 'A'):
            e = sol[lab]['e']; rp = np.einsum('nij,nj->ni', Mi, e)
            T3 = pd.DataFrame(dict(filt=filt, det=det, pre=pre, ek=ek, rx=rp[:, 0], ry=rp[:, 1], wx=1 / V[:, 0], wy=1 / V[:, 1]))[nz]
            for (f, d, q), t in T3.groupby(['filt', 'det', 'pre']):
                for ax in 'xy':
                    G_ = t.groupby('ek').apply(lambda u: pd.Series(dict(m=np.sum(u[f'w{ax}'] * u[f'r{ax}']) / u[f'w{ax}'].sum(), v=1 / u[f'w{ax}'].sum(), n=len(u))), include_groups=False)
                    G_ = G_[G_.n >= 10]
                    if len(G_) < 3: continue
                    mu = np.sum(G_.m / G_.v) / np.sum(1 / G_.v)
                    g3.append(dict(set=S, filt=f, det=int(d), pre=q, axis=ax, model=lab, n_exp=len(G_), chi2_dof=float(np.sum((G_.m - mu) ** 2 / G_.v) / (len(G_) - 1))))
        log(f'{S}: G3 done')
        # ---- G4 information ratio
        for (f, d), grp in img.groupby(level=[0, 1]):
            ims = [ii for ii in grp.values if len(ii) >= 30]
            if len(ims) > 15: ims = [ims[i] for i in rng.choice(len(ims), 15, replace=False)]
            cf = cfun(XIs, S, f); Acam = {a: [np.zeros((7, 7)), np.zeros((7, 7))] for a in 'xy'}
            for ii in ims:
                if len(ii) > 600: ii = rng.choice(ii, 600, replace=False)
                u, v = x[ii] / 2044.0 - 1, y[ii] / 2044.0 - 1; XL = np.c_[np.ones(len(ii)), u, v]; XC = leg_cam(u, v)
                dd = np.hypot(np.subtract.outer(x[ii], x[ii]), np.subtract.outer(y[ii], y[ii])); cc = cf(dd); np.fill_diagonal(cc, 0)
                for a, ax in enumerate('xy'):
                    Vt = V[ii, a]; hh = h[ii]; s2 = sig_e[ii[0]] ** 2
                    Cm = np.diag(Vt) + s2 * np.outer(hh, hh); Ct = Cm + np.sqrt(np.outer(Vt, Vt)) * cc
                    Ci = np.linalg.inv(Cm); Am = XL.T @ Ci @ XL; Ai = np.linalg.inv(Am); Bm = XL.T @ Ci @ Ct @ Ci @ XL
                    sand = np.sqrt(np.diag(Ai @ Bm @ Ai) / np.diag(Ai))
                    Wd = 1 / Vt; Ad = XL.T @ (Wd[:, None] * XL); Adi = np.linalg.inv(Ad); Bd = (XL * Wd[:, None]).T @ Ct @ (XL * Wd[:, None])
                    sandB = np.sqrt(np.diag(Adi @ Bd @ Adi) / np.diag(Adi))
                    g4.append(dict(set=S, filt=f, det=int(d), axis=ax, block='ladder', n=len(ii), ratio_A=float(np.median(sand)), ratio_A_offset=float(sand[0]),
                                   ratio_Bdiag=float(np.median(sandB))))
                    Pg = XL @ Ai @ XL.T @ Ci; Xg = XC - Pg @ XC
                    Acam[ax][0] += Xg.T @ Ci @ Xg; Acam[ax][1] += Xg.T @ Ci @ Ct @ Ci @ Xg
            for ax in 'xy':
                a_, b_ = Acam[ax]
                if np.linalg.matrix_rank(a_) < 7: continue
                ai = np.linalg.inv(a_); sand = np.sqrt(np.diag(ai @ b_ @ ai) / np.diag(ai))
                g4.append(dict(set=S, filt=f, det=int(d), axis=ax, block='camera_proxy', n=len(ims), ratio_A=float(np.median(sand)), ratio_A_offset=np.nan, ratio_Bdiag=np.nan))
        log(f'{S}: G4 done')
        # ---- G5 bulk means, affine from bright stars only
        rres = bright_aff_resid(P, D, M, W, r, sol['A']['dl'], ~faint, use, cam['cfg'])
        rp5 = np.einsum('nij,nj->ni', Mi, rres)
        wB = 1 / V
        hb = {}; tb = {}
        for a in (0, 1):
            m_ = use & ~faint
            sw = np.bincount(ie[m_], weights=wB[m_, a], minlength=len(P['E'])); hb[a] = np.bincount(ie[m_], weights=(wB[:, a] * h)[m_], minlength=len(P['E'])) / np.maximum(sw, 1e-30)
            tb[a] = 1 / np.maximum(sw, 1e-30)
        for (f, d), grp in img.groupby(level=[0, 1]):
            cf = cfun(XIs, S, f)
            for ii0 in grp.values:
                for half, hs in (('faint', faint[ii0]), ('bright', ~faint[ii0])):
                    pool = ii0[hs]; nh = len(pool)
                    if nh < 5: continue
                    for N in NS:
                        NN = min(N, nh)
                        if N > nh and N != 100000: continue
                        for mode in ('compact', 'random'):
                            for rep in range(3 if NN < nh else 1):
                                if mode == 'compact':
                                    c0 = pool[rng.integers(nh)]; sel = pool[np.argsort((x[pool] - x[c0]) ** 2 + (y[pool] - y[c0]) ** 2)[:NN]]
                                else: sel = rng.choice(pool, NN, replace=False)
                                e_ = ie[sel[0]]; s2 = sig_e[sel[0]] ** 2
                                dd = np.hypot(np.subtract.outer(x[sel], x[sel]), np.subtract.outer(y[sel], y[sel])); cc = cf(dd); np.fill_diagonal(cc, 0)
                                for a, ax in enumerate('xy'):
                                    w = wB[sel, a]; sw = w.sum(); m = float(np.sum(w * rp5[sel, a]) / sw); fk = f_k[sel]
                                    base = float(np.sum(w * w * fk * V[sel, a])) / sw ** 2 + tb[a][e_]
                                    lat = s2 * float(np.sum(w * np.sqrt(fk) * (h[sel] - hb[a][e_]))) ** 2 / sw ** 2
                                    sv = np.sqrt(fk * V[sel, a]) * w; kx = float(sv @ cc @ sv) / sw ** 2
                                    g5.append(dict(set=S, filt=f, det=int(d), half=half, axis=ax, mode=mode, N=NN if N != 100000 else -1, n_img=nh, m2=m * m,
                                                   predB=base, predA=base + lat, predAK=base + lat + kx))
                                if NN == nh: break
        log(f'{S}: G5 done')
        del P, X, D, M, W, r, sol
    for k, L_ in (('g1', g1), ('g2', g2), ('g3', g3), ('g4', g4), ('g5', g5)):
        pd.DataFrame(L_).to_csv(outs[k], index=False)
    report(gtag, pd.DataFrame(g1), pd.DataFrame(g2), pd.DataFrame(g3), pd.DataFrame(g4), pd.DataFrame(g5))


def report(gtag, G1, G2, G3, G4, G5):
    pd.set_option('display.width', 250)
    h1 = G1[G1.half != 'bin'].copy(); h1['pre'] = h1.rcls.str.split('_').str[0]
    print('\nG1 pulls (A\', held-out TEST), median over SCAs, per set x filter x prefix x half x axis: mu / sd / rsd / z2')
    print(h1.groupby(['set', 'filt', 'pre', 'half', 'axis'])[['mu', 'sd', 'rsd', 'z2']].median().round(3).unstack('axis').to_string())
    print('\nG1 per set x prefix x half (median over filter x SCA x class):'); print(h1.groupby(['set', 'pre', 'half'])[['mu', 'sd', 'rsd', 'z2']].median().round(3).to_string())
    print('\nG2 xi median over SCAs x filters, per set x model x axis by separation:'); print(G2.groupby(['set', 'model', 'axis', 'r_lo']).xi.median().round(3).unstack('r_lo').to_string())
    print('\nG3 per-exposure near-cut chi2/dof, median over SCAs (B -> A\'):'); print(G3.groupby(['set', 'filt', 'pre', 'axis', 'model']).chi2_dof.median().round(2).unstack('model').unstack('axis').to_string())
    print('\nG4 information ratio (median over images / SCAs): A\' (GLS with latent) and diag-B, vs truth with the empirical residual kernel:')
    print(G4.groupby(['set', 'block', 'axis'])[['ratio_A', 'ratio_A_offset', 'ratio_Bdiag']].median().round(3).to_string())
    print('   per SCA max over filters x axes (ladder ratio_A):'); print(G4[G4.block == 'ladder'].groupby(['set', 'det']).ratio_A.median().groupby('set').max().round(3).to_string())
    g = G5.groupby(['set', 'half', 'mode', 'N']).agg(m2=('m2', 'sum'), pB=('predB', 'sum'), pA=('predA', 'sum'), pK=('predAK', 'sum')).reset_index()
    for c in ('B', 'A', 'K'): g[c] = np.sqrt(g.m2 / g[f'p{c}'])
    print('\nG5 sqrt(empirical / predicted), bright-star affine, per set x half x mode x N (A = A\', K = A\' + empirical kernel, B = latent ignored):')
    print(g[g.N.isin([1, 10, 50, 100, 200, -1])].pivot_table(index=['set', 'half', 'mode'], columns='N', values=['A', 'K', 'B']).round(2).to_string())
    gd = G5[G5['mode'] == 'compact'].groupby(['set', 'half', 'filt', 'det', 'N']).agg(m2=('m2', 'sum'), pA=('predA', 'sum'), n=('m2', 'size')).reset_index()
    gd = gd[gd.n >= 6]; gd['A'] = np.sqrt(gd.m2 / gd.pA)
    print('\nG5 A\' per SCA (compact, faint): fraction of SCA x filter cells within [0.8, 1.2] at N = 10, 50, 200, and median:')
    for N in (10, 50, 200):
        t = gd[(gd.half == 'faint') & (gd.N == N)]
        print(f'  N={N}: ' + ', '.join(f'{S}: med {t[t.set == S].A.median():.2f}, in-band {np.mean((t[t.set == S].A > 0.8) & (t[t.set == S].A < 1.2)):.2f} (n {len(t[t.set == S])})' for S in sorted(t.set.unique())))
    figs(gtag, G1, G2, G3, G4, G5, g)


def figs(gtag, G1, G2, G3, G4, G5, g):
    sets = sorted(G1.set.unique()); cmap = plt.get_cmap('tab20')
    # G5 per SCA, faint first
    for S in sets:
        fl = sorted(G5[G5.set == S].filt.unique())
        fig, ax = plt.subplots(len(fl), 2, figsize=(11, 2.8 * len(fl) + 0.6), sharex=True, sharey=True, squeeze=False)
        gd = G5[(G5.set == S) & (G5['mode'] == 'compact')].groupby(['filt', 'det', 'half', 'N']).agg(m2=('m2', 'sum'), pA=('predA', 'sum'), pB=('predB', 'sum'), n=('m2', 'size')).reset_index()
        gd = gd[gd.n >= 6]; gd['A'] = np.sqrt(gd.m2 / gd.pA); gd['B'] = np.sqrt(gd.m2 / gd.pB); gd['Nx'] = np.where(gd.N < 0, 2000, gd.N)
        for i, f in enumerate(fl):
            for j, half in enumerate(('faint', 'bright')):
                a = ax[i, j]
                for d, t in gd[(gd.filt == f) & (gd.half == half)].groupby('det'):
                    t = t.sort_values('Nx'); a.plot(t.Nx, t.A, '-', color=cmap((d - 1) % 20), lw=0.9, label=f'WFI{d:02d}' if i == 0 and j == 0 else None)
                    a.plot(t.Nx, t.B, ':', color=cmap((d - 1) % 20), lw=0.6)
                a.axhspan(0.8, 1.2, color='g', alpha=0.08); a.axhline(1, color='k', lw=0.6); a.set_xscale('log'); a.set_yscale('log')
                a.set_title(f'{S} {f} {half} half', fontsize=9)
        ax[0, 0].legend(fontsize=5.5, ncol=3); [a.set_xlabel('N (2000 = all)') for a in ax[-1]]
        fig.suptitle(f'G5 held-out {S}: sqrt(emp / pred) per SCA, bright-star affine; solid = A\' (latent), dotted = latent ignored; green = +-20%', fontsize=9)
        fig.tight_layout(); fo = RUN / 'figs' / f'g5_{gtag}_bulk_{S}.png'; fig.savefig(fo, dpi=72); plt.close(fig); print(fo)
    # G1 pulls vs mag per SCA
    for S in sets:
        t0 = G1[(G1.set == S) & (G1.half == 'bin')]; fl = sorted(t0.filt.unique()); cl = sorted(t0.rcls.unique())
        fig, ax = plt.subplots(len(fl), len(cl), figsize=(4.2 * len(cl), 2.4 * len(fl) + 0.6), sharex=True, sharey=True, squeeze=False)
        for i, f in enumerate(fl):
            for j, c in enumerate(cl):
                a = ax[i, j]
                for (d, axn), t in t0[(t0.filt == f) & (t0.rcls == c)].groupby(['det', 'axis']):
                    t = t.sort_values('mb'); a.plot(t.mb, t.sd, '-' if axn == 'x' else ':', color=cmap((d - 1) % 20), lw=0.7)
                a.axhline(1, color='k', lw=0.6); a.axhspan(0.9, 1.1, color='g', alpha=0.08); a.set_ylim(0.4, 2.5); a.set_title(f'{S} {f} {c}', fontsize=8)
        fig.suptitle(f'G1 held-out {S}: pull sd vs mag per SCA (solid x, dotted y), A\' model', fontsize=9)
        fig.tight_layout(); fo = RUN / 'figs' / f'g5_{gtag}_pulls_{S}.png'; fig.savefig(fo, dpi=70); plt.close(fig); print(fo)
    # G2 xi per SCA
    fig, ax = plt.subplots(2, len(sets), figsize=(6 * len(sets), 8), sharey=True, squeeze=False)
    for j, S in enumerate(sets):
        for i, axn in enumerate('xy'):
            a = ax[i, j]
            for (f, d, lab), t in G2[(G2.set == S) & (G2.axis == axn)].groupby(['filt', 'det', 'model']):
                t = t.sort_values('r_lo'); a.plot(np.maximum(t.r_lo, 6), t.xi, color='C3' if lab == 'B' else 'C0', lw=0.4, alpha=0.5)
            a.set_xscale('log'); a.axhline(0, color='k', lw=0.6); a.set_ylim(-0.2, 0.6); a.set_title(f'{S} {axn}: red latent ignored, blue A\' (one line per filter x SCA)', fontsize=9)
    fig.tight_layout(); fo = RUN / 'figs' / f'g5_{gtag}_xi.png'; fig.savefig(fo, dpi=70); plt.close(fig); print(fo)
    # G3 / G4
    fig, ax = plt.subplots(1, 3, figsize=(20, 6))
    p3 = G3.pivot_table(index=['set', 'filt', 'det', 'pre', 'axis'], columns='model', values='chi2_dof').reset_index()
    for S in sets:
        t = p3[p3.set == S]; ax[0].scatter(t.B, t.A, s=6, color=SETC[S], label=S)
    ax[0].plot([0.1, 100], [0.1, 100], 'k-', lw=0.5); ax[0].axhline(1, color='0.5', lw=0.5); ax[0].set_xscale('log'); ax[0].set_yscale('log')
    ax[0].set_xlabel('chi2/dof latent ignored'); ax[0].set_ylabel('chi2/dof A\''); ax[0].set_title('G3 per-exposure near-cut means (one dot per set x filter x SCA x prefix x axis)', fontsize=8); ax[0].legend()
    fl = sorted(G4.filt.unique())
    for k, blk in enumerate(('ladder', 'camera_proxy')):
        a = ax[k + 1]
        for j, S in enumerate(sets):
            t = G4[(G4.block == blk) & (G4.set == S)].groupby(['filt', 'det', 'axis']).ratio_A.median().reset_index()
            a.scatter(t.filt.map({f: i for i, f in enumerate(fl)}) + (j - 1) * 0.2, t.ratio_A, s=6, color=SETC[S], label=S)
        a.axhline(1, color='k', lw=0.6); a.axhline(1.2, color='r', lw=0.6, ls='--'); a.set_xticks(range(len(fl))); a.set_xticklabels(fl); a.legend()
        a.set_title(f'G4 {blk}: sigma(A\', true incl. empirical residual kernel) / nominal; one dot per set x filter x SCA x axis', fontsize=8)
    fig.tight_layout(); fo = RUN / 'figs' / f'g5_{gtag}_g3g4.png'; fig.savefig(fo, dpi=72); plt.close(fig); print(fo)
    # detector-frame summary: per SCA in the WFI layout, faint-half G5 A' at N=50 and G1 pull sd (self, x/y)
    C = layout()
    for S in sets:
        fig, ax = plt.subplots(1, 2, figsize=(16, 7.5))
        gd = G5[(G5.set == S) & (G5['mode'] == 'compact') & (G5.half == 'faint') & (G5.N.isin([50]))].groupby('det').agg(m2=('m2', 'sum'), pA=('predA', 'sum'))
        gd['A'] = np.sqrt(gd.m2 / gd.pA)
        p1 = G1[(G1.set == S) & (G1.half != 'bin') & G1.rcls.str.startswith('self')].groupby(['det', 'axis']).sd.median().unstack('axis')
        for k, (title, val, fmt, lo, hi) in enumerate((('G5 faint-half bulk mean N=50: sqrt(emp/pred A\')', gd.A, '{:.2f}', 0.8, 1.2),
                                                        ('G1 pull sd, self rows (x / y), median over filters', None, None, 0.9, 1.1))):
            a = ax[k]
            for d in range(1, 19):
                c = C[d]
                if k == 0:
                    v = val.get(d, np.nan); txt = 'n/a' if not np.isfinite(v) else fmt.format(v); col = '0.6' if not np.isfinite(v) else ('g' if lo <= v <= hi else 'r')
                else:
                    vx, vy = (p1.loc[d, 'x'], p1.loc[d, 'y']) if d in p1.index else (np.nan, np.nan); txt = f'{vx:.2f} / {vy:.2f}'
                    col = 'g' if (lo <= vx <= hi and lo <= vy <= hi) else 'r'
                a.add_patch(plt.Rectangle((c[0] - H, c[1] - H), NP, NP, color=col, alpha=0.15)); frame(a, C, d, f'WFI{d:02d}')
                a.text(c[0], c[1], txt, ha='center', va='center', fontsize=9)
            finish(a, C, f'{S}: {title} (green within band)')
        fig.tight_layout(); fo = RUN / 'figs' / f'g5_{gtag}_detframe_{S}.png'; fig.savefig(fo, dpi=75); plt.close(fig); print(fo)


if __name__ == '__main__':
    main()
