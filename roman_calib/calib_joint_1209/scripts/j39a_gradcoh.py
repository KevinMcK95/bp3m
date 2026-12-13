"""j39a (12-13, coordinator, read-only, j35c style): is the bright-star per image x SCA GRADIENT (j38c order-1) coherent, and how does it load on mag?
Input: j38 row dumps (gates/rows38_<tag>_<set>_<role>.parquet), residual b = after the per-exposure affine fitted on BRIGHT rows only (detector px).
(1) Per exposure x SCA (>= 30 bright rows): GLS (w = 1/V) order-1 Legendre fit (1, u, v) per axis on bright rows -> gradient vector
    g = (dx/du, dx/dv, dy/du, dy/dv) [mas per half-SCA] with its noise covariance.  Coherence models, HELD-OUT by SCA parity (fit on odd SCAs,
    predict even, and reverse), per exposure, per component:
      C1 common gradient over the 18 SCAs (4 parameters / exposure; = a per-exposure focal-plane linear map applied to bright stars only)
      C2 C1 + linear in SCA centre (X_s, Y_s) (12 / exposure)        C3 C2 + quadratic (24 / exposure)
    and STATIC (camera-like): per SCA x filter mean gradient over the OTHER exposures (leave-one-exposure-out), and STATIC + C1.
    Signal-variance fraction explained = (sum g^2 - sum (g - pred)^2) / (sum g^2 - sum noise var).  Per set x role x filter.
(2) Magnitude loading: per exposure x SCA, template t = gradient part (u, v terms only; no constant, so the faint latent shift does not enter) of
    the order-1 fit on bright rows of row-half A (row parity); loading beta(m) = sum w b t / sum w t^2 on rows of half B per 0.5-mag bin, and
    reverse; normalised by the bright-half value.  Also with the C1 template (fit on odd SCAs, measured on even SCAs, and reverse).
    Abscissae: AB mag and -2.5 log10 S/N (median catalogue S/N per filter x 0.25-mag bin from match/<set>_rows, as the dumps carry no key).
(3) Tails: A' pulls z = e / sqrt(V (1 - lev)) per set x half x filter: fraction |z| > 3, 4, 5 (Gaussian 2.7e-3, 6.3e-5, 5.7e-7), robust sd,
    and by mag distance above the bright cut (0-0.5, 0.5-1, 1-2, > 2 mag).
usage: j39a_gradcoh.py <dump tag> <out tag>   writes gates/g39_<out>_{grad,coh,load,tails}.csv, figs/g39_<out>_{coh,load,tails}.png"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from j15_detframe import layout

RUN = Path(__file__).resolve().parent.parent; PX = 110.0
C = layout(); SC = np.array([C[d] for d in range(1, 19)]); SC = (SC - SC.mean(0)) / np.abs(SC - SC.mean(0)).max()


def fit1(u, v, r, w):
    X = np.c_[np.ones(len(u)), u, v]; A = (X * w[:, None]).T @ X; Ai = np.linalg.inv(A); return Ai @ ((X * w[:, None]).T @ r), Ai


def coh_design(det, kind):
    X_, Y_ = SC[det - 1, 0], SC[det - 1, 1]; one = np.ones(len(det))
    if kind == 'C1': return one[:, None]
    if kind == 'C2': return np.c_[one, X_, Y_]
    return np.c_[one, X_, Y_, X_ * X_, X_ * Y_, Y_ * Y_]


def main():
    dt, ot = sys.argv[1], sys.argv[2]
    outs = {k: RUN / 'gates' / f'g39_{ot}_{k}.csv' for k in ('grad', 'coh', 'load', 'tails')}
    for p in outs.values():
        if p.exists(): raise SystemExit(f'{p} exists (never overwrite)')
    cut = {k: float(v) for k, v in json.load(open(RUN / 'gates' / 'bright_cut_1211.json'))['adopted'].items()}
    GR, LO, TA = [], [], []; SNd = {}
    for S in ('L', 'M', 'Qv'):
        mp = {'L': 'L', 'M': 'M', 'Qv': 'Qv'}[S]
        Mr = pd.read_parquet(RUN / 'match' / f'{mp}_rows.parquet', columns=['expkey', 'mag', 'snr'])
        Ex = pd.read_parquet(RUN / 'match' / f'{mp}_exp.parquet', columns=['expkey', 'filt']); Mr = Mr.merge(Ex, on='expkey'); Mr = Mr[Mr.snr > 0]
        Mr['mb'] = np.floor(Mr.mag * 2) / 2 + 0.25; SN = Mr.groupby(['filt', 'mb']).snr.median(); del Mr; SNd[S] = SN
        for role in ('CAL', 'TEST'):
            T = pd.read_parquet(RUN / 'gates' / f'rows38_{dt}_{S}_{role}.parquet'); T = T[T.use].reset_index(drop=True)
            T['u'] = T.x / 2044.0 - 1; T['v'] = T.y / 2044.0 - 1; T['br'] = ~T.faint; T['par'] = np.arange(len(T)) % 2
            lev = np.clip(np.nan_to_num(T.lev.to_numpy()), 0, 0.95)
            T['zx'] = T.ex / np.sqrt(T.Vx * (1 - lev)); T['zy'] = T.ey / np.sqrt(T.Vy * (1 - lev))
            # (3) tails
            T['dcut'] = T.mag - T.filt.map(cut)
            for (f, hf), t in T.groupby(['filt', 'faint']):
                z = np.r_[t.zx, t.zy]; md = np.median(z)
                TA.append(dict(set=S, role=role, filt=f, half='faint' if hf else 'bright', dbin='all', n=len(t), rsd=1.4826 * np.median(np.abs(z - md)), sd=float(np.std(z)),
                               f3=float(np.mean(np.abs(z) > 3)), f4=float(np.mean(np.abs(z) > 4)), f5=float(np.mean(np.abs(z) > 5))))
            T['dbin'] = pd.cut(T.dcut, [-1, 0.5, 1, 2, 99], labels=['0-0.5', '0.5-1', '1-2', '>2'])
            for (f, db), t in T.groupby(['filt', 'dbin'], observed=True):
                z = np.r_[t.zx, t.zy]; md = np.median(z)
                TA.append(dict(set=S, role=role, filt=f, half='bycut', dbin=str(db), n=len(t), rsd=1.4826 * np.median(np.abs(z - md)), sd=float(np.std(z)),
                               f3=float(np.mean(np.abs(z) > 3)), f4=float(np.mean(np.abs(z) > 4)), f5=float(np.mean(np.abs(z) > 5))))
            # (1) per exposure x SCA gradients from bright rows
            IX = T.groupby(['expkey', 'det']).indices
            for (ek, d), t in T[T.br].groupby(['expkey', 'det']):
                if len(t) < 30: continue
                tall = T.iloc[IX[(ek, d)]]
                row = dict(set=S, role=role, filt=t.filt.iloc[0], expkey=ek, det=int(d), n=len(t))
                for ax in 'xy':
                    c, Ai = fit1(t.u.to_numpy(), t.v.to_numpy(), t[f'b{ax}'].to_numpy() * PX, 1 / (t[f'V{ax}'].to_numpy() * PX * PX))
                    row[f'g{ax}u'], row[f'g{ax}v'] = c[1], c[2]; row[f'n{ax}u'], row[f'n{ax}v'] = Ai[1, 1], Ai[2, 2]
                    # (2) row-half template -> loading on the other half (all mags)
                for p in (0, 1):
                    ta = t[t.par == p]; tb = tall[tall.par != p]
                    if len(ta) < 20 or len(tb) < 20: continue
                    for ax in 'xy':
                        c, _ = fit1(ta.u.to_numpy(), ta.v.to_numpy(), ta[f'b{ax}'].to_numpy() * PX, 1 / (ta[f'V{ax}'].to_numpy() * PX * PX))
                        tt = c[1] * tb.u.to_numpy() + c[2] * tb.v.to_numpy(); w = 1 / (tb[f'V{ax}'].to_numpy() * PX * PX)
                        tt = tt - np.average(tt, weights=w)
                        B = pd.DataFrame(dict(mb=np.floor(tb.mag.to_numpy() * 2) / 2 + 0.25, num=w * tb[f'b{ax}'].to_numpy() * PX * tt, den=w * tt * tt,
                                              br=~tb.faint.to_numpy()))
                        LO.append(B.groupby('mb')[['num', 'den']].sum().assign(set=S, role=role, filt=row['filt'], kind='sca_rowhalf', axis=ax).reset_index())
                        LO.append(B.groupby('br')[['num', 'den']].sum().rename(index={True: -1.0, False: -2.0}).rename_axis('mb')
                                  .assign(set=S, role=role, filt=row['filt'], kind='sca_rowhalf', axis=ax).reset_index())
                GR.append(row)
            print(f'{S} {role}: gradients done', flush=True)
    G = pd.DataFrame(GR); G.to_csv(outs['grad'], index=False)
    comps = ['gxu', 'gxv', 'gyu', 'gyv']; noise = {'gxu': 'nxu', 'gxv': 'nxv', 'gyu': 'nyu', 'gyv': 'nyv'}
    # (1) coherence models, held-out by SCA parity
    CO = []
    for (S, role, f), g in G.groupby(['set', 'role', 'filt']):
        pred = {k: np.full((len(g), 4), np.nan) for k in ('C1', 'C2', 'C3', 'static', 'static+C1')}
        gi = g.reset_index(drop=True); Gm = gi[comps].to_numpy(); Nv = gi[[noise[c] for c in comps]].to_numpy(); det = gi.det.to_numpy()
        # static: leave-one-exposure-out per SCA mean
        st = np.full((len(gi), 4), np.nan)
        for d, ii in gi.groupby('det').indices.items():
            if len(ii) < 2: continue
            s_ = Gm[ii].sum(0); st[ii] = (s_[None, :] - Gm[ii]) / (len(ii) - 1)
        pred['static'] = st
        for ek, ii in gi.groupby('expkey').indices.items():
            for p in (0, 1):
                tr = ii[det[ii] % 2 == p]; te = ii[det[ii] % 2 != p]
                if len(te) == 0: continue
                for k in ('C1', 'C2', 'C3'):
                    Xtr = coh_design(det[tr], k)
                    if len(tr) < Xtr.shape[1] + 1: continue
                    beta = np.linalg.lstsq(Xtr, Gm[tr], rcond=None)[0]; pred[k][te] = coh_design(det[te], k) @ beta
                if len(tr) >= 2 and np.isfinite(st[tr]).all():
                    b_ = (Gm[tr] - st[tr]).mean(0); pred['static+C1'][te] = st[te] + b_
        for k, P_ in pred.items():
            ok = np.isfinite(P_).all(1)
            if ok.sum() < 10: continue
            tot = np.sum(Gm[ok] ** 2); res = np.sum((Gm[ok] - P_[ok]) ** 2); nv = np.sum(Nv[ok])
            CO.append(dict(set=S, role=role, filt=f, model=k, n=int(ok.sum()), n_exp=gi.expkey.nunique(), rms_grad_mas=float(np.sqrt(tot / ok.sum() / 4)),
                           rms_noise_mas=float(np.sqrt(nv / ok.sum() / 4)), frac_signal=float((tot - res) / max(tot - nv, 1e-12)), frac_total=float(1 - res / tot)))
    CO = pd.DataFrame(CO); CO.to_csv(outs['coh'], index=False)
    # (2) loading with the C1 template: fit C1 on odd SCAs (bright), measure on even SCAs (all mags), and reverse
    for S in ('L', 'M', 'Qv'):
        for role in ('CAL', 'TEST'):
            T = pd.read_parquet(RUN / 'gates' / f'rows38_{dt}_{S}_{role}.parquet'); T = T[T.use].reset_index(drop=True)
            T['u'] = T.x / 2044.0 - 1; T['v'] = T.y / 2044.0 - 1
            g = G[(G.set == S) & (G.role == role)]
            for p in (0, 1):
                C1 = g[g.det % 2 == p].groupby('expkey')[comps].mean()
                te = T[(T.det % 2 != p)].join(C1, on='expkey', how='inner')
                for ax in 'xy':
                    tt = te[f'g{ax}u'].to_numpy() * te.u.to_numpy() + te[f'g{ax}v'].to_numpy() * te.v.to_numpy(); w = 1 / (te[f'V{ax}'].to_numpy() * PX * PX)
                    # centre the template per exposure x SCA (constant absorbed by the per-SCA mean; the latent shift does not enter)
                    k_ = te.expkey + '|' + te.det.astype(str); tc = tt - pd.Series(w * tt).groupby(k_.to_numpy()).transform('sum').to_numpy() / pd.Series(w).groupby(k_.to_numpy()).transform('sum').to_numpy()
                    B = pd.DataFrame(dict(filt=te.filt.to_numpy(), mb=np.floor(te.mag.to_numpy() * 2) / 2 + 0.25, num=w * te[f'b{ax}'].to_numpy() * PX * tc, den=w * tc * tc,
                                          br=~te.faint.to_numpy()))
                    LO.append(B.groupby(['filt', 'mb'])[['num', 'den']].sum().reset_index().assign(set=S, role=role, kind='C1_scasplit', axis=ax))
                    LO.append(B.groupby(['filt', 'br'])[['num', 'den']].sum().reset_index().assign(mb=lambda q: np.where(q.br, -1.0, -2.0)).drop(columns='br')
                              .assign(set=S, role=role, kind='C1_scasplit', axis=ax))
    L_ = pd.concat(LO, ignore_index=True).groupby(['set', 'role', 'kind', 'filt', 'mb'])[['num', 'den']].sum().reset_index()
    L_['beta'] = L_.num / L_.den
    ref = L_[L_.mb == -1.0].set_index(['set', 'role', 'kind', 'filt']).beta
    L_['beta_norm'] = L_.beta / L_.set_index(['set', 'role', 'kind', 'filt']).index.map(ref).to_numpy()
    L_['lsn'] = [(-2.5 * np.log10(SNd[s_].get((f_, m_), np.nan))) if m_ > 0 else np.nan for s_, f_, m_ in zip(L_.set, L_.filt, L_.mb)]   # median catalogue S/N at (filter, 0.5-mag bin)
    L_.to_csv(outs['load'], index=False)
    TA = pd.DataFrame(TA); TA.to_csv(outs['tails'], index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 400)
    print('\n(1) per-SCA bright gradient: rms signal vs noise [mas per half-SCA] and HELD-OUT signal fraction explained, per set x role x filter:')
    print(CO.pivot_table(index=['set', 'role', 'filt'], columns='model', values='frac_signal').round(2).join(
        CO[CO.model == 'C1'].set_index(['set', 'role', 'filt'])[['rms_grad_mas', 'rms_noise_mas', 'n', 'n_exp']].round(3)).to_string())
    print('\nmedian over filters:'); print(CO.groupby(['set', 'role', 'model']).frac_signal.median().unstack('model').round(2).to_string())
    print('\n(2) loading beta_norm (bright half = 1; faint half = mb -2) per set x role x kind, median over filters, by 0.5-mag bin:')
    t = L_[(L_.mb > 0) & (L_.den > 0)]; print(t.groupby(['set', 'role', 'kind', 'mb']).beta_norm.median().unstack('mb').round(2).to_string())
    print('\nfaint-half / bright-half loading per set x role x kind x filter:'); print(L_[L_.mb == -2.0].pivot_table(index=['set', 'role', 'filt'], columns='kind', values='beta_norm').round(2).to_string())
    print('\n(3) tails of the A\' pulls (TEST and CAL): per set x role x half, median over filters:')
    print(TA[TA.half != 'bycut'].groupby(['set', 'role', 'half'])[['rsd', 'sd', 'f3', 'f4', 'f5']].median().round(4).to_string())
    print('   by mag distance above the bright cut:'); print(TA[TA.half == 'bycut'].groupby(['set', 'role', 'dbin'])[['n', 'rsd', 'sd', 'f3', 'f4', 'f5']].median().round(4).to_string())
    figs(ot, CO, L_, TA)


def figs(ot, CO, L_, TA):
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    for i, S in enumerate(('L', 'M', 'Qv')):
        a = ax[i]; t = CO[CO.set == S]
        for j, (role, mk) in enumerate((('CAL', 'o'), ('TEST', 's'))):
            for k, m in enumerate(('C1', 'C2', 'C3', 'static', 'static+C1')):
                u = t[(t.role == role) & (t.model == m)]
                a.scatter(np.arange(len(u)) + 0.12 * k + 0.6 * j / 2, u.frac_signal, marker=mk, s=18, color=f'C{k}', label=f'{m} {role}' if i == 0 else None)
            a.set_xticks(range(len(u))); a.set_xticklabels(u.filt, fontsize=7)
        a.axhline(0, color='k', lw=0.6); a.axhline(1, color='k', lw=0.6, ls=':'); a.set_ylim(-0.6, 1.1)
        a.set_title(f'{S}: held-out (SCA parity) signal fraction of per-SCA bright gradients explained', fontsize=8)
    ax[0].legend(fontsize=6, ncol=2); fig.tight_layout(); fo = RUN / 'figs' / f'g39_{ot}_coh.png'; fig.savefig(fo, dpi=75); plt.close(fig); print(fo)
    fig, ax = plt.subplots(4, 3, figsize=(18, 17))
    for i, S in enumerate(('L', 'M', 'Qv')):
        for j, (kind, xc) in enumerate((('sca_rowhalf', 'mb'), ('C1_scasplit', 'mb'), ('sca_rowhalf', 'lsn'), ('C1_scasplit', 'lsn'))):
            a = ax[j, i]; t = L_[(L_.set == S) & (L_.kind == kind) & (L_.mb > 0) & (L_.den > 0) & (L_.role == 'TEST')]
            for k, (f, u) in enumerate(t.groupby('filt')):
                u = u.sort_values('mb'); a.plot(u[xc], u.beta_norm, '-o', ms=2.5, color=f'C{k}', lw=0.9, label=f)
            a.axhline(0, color='k', lw=0.6); a.axhline(1, color='k', lw=0.4, ls=':'); a.set_ylim(-1, 2.5); a.set_xlabel('AB mag' if xc == 'mb' else '-2.5 log10 S/N (median at mag)')
            a.set_title(f'{S} TEST {kind}: gradient loading (bright half = 1)', fontsize=8); a.legend(fontsize=6)
    fig.tight_layout(); fo = RUN / 'figs' / f'g39_{ot}_load.png'; fig.savefig(fo, dpi=75); plt.close(fig); print(fo)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    t = TA[TA.half == 'bycut']
    for k, S in enumerate(('L', 'M', 'Qv')):
        u = t[(t.set == S) & (t.role == 'TEST')].groupby('dbin')[['f4', 'sd']].median().reindex(['0-0.5', '0.5-1', '1-2', '>2'])
        ax[0].plot(range(4), u.f4, '-o', label=S); ax[1].plot(range(4), u.sd, '-o', label=S)
    for a, yl in zip(ax, ('fraction |z| > 4 (Gaussian 6.3e-5)', 'pull sd (robust sd ~ 1)')):
        a.set_xticks(range(4)); a.set_xticklabels(['0-0.5', '0.5-1', '1-2', '>2']); a.set_xlabel('mag above the bright cut'); a.set_ylabel(yl); a.legend()
    ax[0].set_yscale('log'); fig.suptitle('j39a tails of the held-out A\' pulls (median over filters)', fontsize=9)
    fig.tight_layout(); fo = RUN / 'figs' / f'g39_{ot}_tails.png'; fig.savefig(fo, dpi=75); plt.close(fig); print(fo)


if __name__ == '__main__':
    main()
