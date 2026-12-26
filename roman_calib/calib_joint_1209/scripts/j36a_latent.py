"""j36a (12-13, option A' approved by the user): per-exposure 2-D latent shift with a magnitude / S/N loading h_f, estimated on TRAINING
(CAL) images only: the pass-1 used CAL rows (gates/errstats_1212_rows.parquet = full_1211c1 used rows) + per-row S/N (match/<S>_rows 'snr' =
psf_flux / psf_flux_err).  Residuals rp (detector px; the latent is common to all 18 SCAs in the detector frame, j35c) are post focal-plane
affine, so the loading enters CENTRED per exposure: h~_i = h_i - <h>_e (1/V-weighted), V = diag model 1211d5_p2 (weights only).
Model per exposure e, axis a:  rp_ia = h~_f(i) eta_ea + noise.
Loading forms (per filter, shared by sets; normalised to zero weighted mean and unit rms over the filter's training rows):
  T  tabulated in AB mag, 0.5-mag nodes, linear interpolation, clamped at the end nodes (nodes with < 300 rows merged into neighbours)
  S  smooth: h = tanh((l - l0) / w) + c (mb - m)_+ (c signed),  l = -2.5 log10(S/N), m = AB mag  (params l0, w, c, mb per filter)
Estimation: alternating least squares (eta from the centred loading; h from the eta-projected residuals with the per-exposure mean removed).
HELD-OUT EVIDENCE for the form: CAL exposures split in two halves (crc32 of expkey parity); h fitted on half A only; on half B each exposure's
eta is fitted on odd SCAs and predicts even SCAs (and vice versa); gain = sum w (r^2 - (r - h~ eta)^2) / sum w r^2 on the predicted rows;
then A <-> B.  Prior sigma per set x filter from all CAL exposures with the chosen form: sigma^2 = mean(eta^2) - mean(var eta) (x, y pooled).
usage: j36a_latent.py <tag>   writes gates/latent_<tag>.json, gates/latent_<tag>_{evidence,eta,profile}.csv, figs/latent_<tag>.png"""
import sys, json, time, zlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jerr_v4

RUN = Path(__file__).resolve().parent.parent
log = lambda s: print(time.strftime('%m-%d %H:%M:%S'), s, flush=True)
NODE_W = 0.5; NODE_MIN = 300; NIT = 4


def nodes_for(m):
    lo, hi = np.floor(np.quantile(m, 0.002) / NODE_W) * NODE_W, np.ceil(np.quantile(m, 0.998) / NODE_W) * NODE_W
    c = np.arange(lo, hi + 1e-9, NODE_W)
    n = np.histogram(m, np.r_[c - NODE_W / 2, c[-1] + NODE_W / 2])[0]
    while len(c) > 3 and n[0] < NODE_MIN: c, n = c[1:], np.r_[n[0] + n[1], n[2:]]
    while len(c) > 3 and n[-1] < NODE_MIN: c, n = c[:-1], np.r_[n[:-2], n[-2] + n[-1]]
    return c


def h_T(par, m, l):
    return np.interp(m, par['nodes'], par['vals'])


def h_S(par, m, l):
    return np.tanh((l - par['l0']) / par['w']) + par['c'] * np.clip(par['mb'] - m, 0, None)


HF = {'T': h_T, 'S': h_S}


def normalise(par, form, m, l, w):
    h = HF[form](par, m, l); mu = np.sum(w * h) / np.sum(w); sd = np.sqrt(np.sum(w * (h - mu) ** 2) / np.sum(w))
    par = dict(par); par['norm_mu'] = float(mu); par['norm_sd'] = float(sd); return par


def h_eval(par, form, m, l):
    return (HF[form](par, m, l) - par['norm_mu']) / par['norm_sd']


def centred(h, ex, w):
    """h - per-exposure weighted mean (ex = integer exposure index)."""
    s = np.bincount(ex, weights=w * h) / np.maximum(np.bincount(ex, weights=w), 1e-30)
    return h - s[ex]


def eta_fit(hc, ex, r, w, nex):
    """per exposure, per axis: eta = sum w h r / sum w h^2 ; var = 1 / sum w h^2.  r, w: (n, 2)."""
    eta = np.zeros((nex, 2)); var = np.zeros((nex, 2))
    for a in (0, 1):
        den = np.bincount(ex, weights=w[:, a] * hc * hc, minlength=nex); num = np.bincount(ex, weights=w[:, a] * hc * r[:, a], minlength=nex)
        eta[:, a] = num / np.maximum(den, 1e-30); var[:, a] = 1.0 / np.maximum(den, 1e-30)
    return eta, var


def fit_profile(form, m, l, r, w, ex, nex, eta, nodes=None, par0=None):
    """h given eta: target t = (r - <r>_e) . eta / |eta|^2 per row (weight w |eta|^2), fitted with the exposure means removed (centring)."""
    ww = np.sum(w * eta[ex] ** 2, 1); rc = np.c_[centred(r[:, 0], ex, w[:, 0]), centred(r[:, 1], ex, w[:, 1])]
    t = np.sum(w * rc * eta[ex], 1) / np.maximum(ww, 1e-30); ok = ww > 0
    if form == 'T':
        idx = np.clip(np.round((m - nodes[0]) / NODE_W).astype(int), 0, len(nodes) - 1)
        vals = np.bincount(idx[ok], weights=(ww * t)[ok], minlength=len(nodes)) / np.maximum(np.bincount(idx[ok], weights=ww[ok], minlength=len(nodes)), 1e-30)
        return dict(nodes=[float(v) for v in nodes], vals=[float(v) for v in vals])
    # S: binned 2-D (l 0.25, m 0.5) weighted means, fit params; per-exposure centring is approximated by fitting an additive constant
    lb, mb_ = np.floor(l / 0.25), np.floor(m / 0.5)
    G = pd.DataFrame(dict(lb=lb[ok], mb=mb_[ok], l=l[ok], m=m[ok], t=t[ok], w=ww[ok])).groupby(['lb', 'mb']).apply(
        lambda g: pd.Series(dict(l=np.average(g.l, weights=g.w), m=np.average(g.m, weights=g.w), t=np.average(g.t, weights=g.w), w=g.w.sum(), n=len(g))), include_groups=False)
    G = G[G.n >= 30]
    def res(p):
        par = dict(l0=p[0], w=p[1], c=p[2], mb=p[3]); return np.sqrt(G.w.values) * (p[4] * h_S(par, G.m.values, G.l.values) + p[5] - G.t.values)
    p0 = par0 if par0 is not None else [np.median(l), 0.7, 0.1, np.quantile(m, 0.05), 0.8, 0.0]
    s = least_squares(res, p0, bounds=([l.min() - 2, 0.05, -5.0, m.min() - 1, 0.01, -5], [l.max() + 2, 5.0, 5.0, m.max() + 1, 10, 5]))
    p = s.x
    return dict(l0=float(p[0]), w=float(p[1]), c=float(p[2]), mb=float(p[3]), _amp=float(p[4]), _off=float(p[5]))


def run_als(form, F, ex, nex, eta0, nodes):
    m, l, r, w, wh = F['m'], F['l'], F['r'], F['w'], F['wh']
    eta = eta0.copy(); par = None
    for it in range(NIT):
        par = fit_profile(form, m, l, r, w, ex, nex, eta, nodes=nodes, par0=None if par is None or form == 'T' else [par['l0'], par['w'], par['c'], par['mb'], par['_amp'], par['_off']])
        par = normalise(par, form, m, l, wh)
        hc = centred(h_eval(par, form, m, l), ex, wh)
        eta, var = eta_fit(hc, ex, r, w, nex)
    return par, eta, var


def main():
    tag = sys.argv[1]
    outs = {k: RUN / 'gates' / f'latent_{tag}{k}' for k in ('.json', '_evidence.csv', '_eta.csv', '_profile.csv')}; of = RUN / 'figs' / f'latent_{tag}.png'
    for p in list(outs.values()) + [of]:
        if p.exists(): raise SystemExit(f'{p} exists (never overwrite)')
    em = jerr_v4.load(RUN / 'gates' / 'errmodel_1211d5_p2.json')
    R = pd.read_parquet(RUN / 'gates' / 'errstats_1212_rows.parquet', columns=['set', 'det', 'filt', 'rcls', 'key', 'expkey', 'mag', 'm_read1', 'rpx', 'rpy', 'x_err', 'y_err'])
    parts = []
    for S, g in R.groupby('set'):
        M = pd.read_parquet(RUN / 'match' / f'{S}_rows.parquet', columns=['key', 'expkey', 'snr'])
        X = g.merge(M, on=['key', 'expkey'], how='left', validate='one_to_one')
        if X.snr.isna().any() or (X.snr <= 0).any(): raise SystemExit(f'{S}: rows without a positive snr (no fallback)')
        parts.append(X)
    R = pd.concat(parts, ignore_index=True); del parts
    V = jerr_v4.var_pix(em, R.det.to_numpy(), R.filt.to_numpy(), R.rcls.to_numpy(), R.mag.to_numpy(), R.m_read1.to_numpy(), R.x_err.to_numpy(), R.y_err.to_numpy())
    R['wx'], R['wy'] = 1 / V[:, 0], 1 / V[:, 1]; R['l'] = -2.5 * np.log10(R.snr)
    R['half'] = R.expkey.map(lambda e: zlib.crc32(e.encode()) % 2)
    log(f'{len(R):,} CAL used rows (training); exposures per set {R.groupby("set").expkey.nunique().to_dict()}')
    filts = sorted(R.filt.unique()); ev, models, etas, prof = [], {}, [], []
    def pack(h):
        ek, ex = np.unique(h.expkey.to_numpy(), return_inverse=True); w = np.c_[h.wx.to_numpy(), h.wy.to_numpy()]
        return ek, ex, dict(m=h.mag.to_numpy(float), l=h.l.to_numpy(float), r=np.c_[h.rpx.to_numpy(), h.rpy.to_numpy()], w=w, wh=w.mean(1))
    def init_eta(h, ex, nex):
        fa = h.mag.to_numpy() > h.groupby('expkey').mag.transform('median').to_numpy()
        e = np.zeros((nex, 2))
        for a, c in enumerate(('rpx', 'rpy')):
            v = h[c].to_numpy(); e[:, a] = np.bincount(ex[fa], v[fa], nex) / np.maximum(np.bincount(ex[fa], minlength=nex), 1) - np.bincount(ex[~fa], v[~fa], nex) / np.maximum(np.bincount(ex[~fa], minlength=nex), 1)
        return e
    for f in filts:
        h0 = R[R.filt == f]; nodes = nodes_for(h0.mag.to_numpy())
        # ---- held-out evidence
        for A_ in (0, 1):
            tr, te = h0[h0.half == A_], h0[h0.half != A_]
            if tr.expkey.nunique() < 4 or te.expkey.nunique() < 2: continue
            ek, ex, F = pack(tr); fitted = {}
            for form in ('T', 'S'):
                fitted[form] = run_als(form, F, ex, len(ek), init_eta(tr, ex, len(ek)), nodes)[0]
            for par_det in (0, 1):
                fit_rows, prd_rows = te[te.det % 2 == par_det], te[te.det % 2 != par_det]
                ekf, exf, Ff = pack(fit_rows); ekp, exp_, Fp = pack(prd_rows)
                common = np.intersect1d(ekf, ekp)
                for form in ('T', 'S', 'none'):
                    if form == 'none':
                        gain = np.zeros(len(prd_rows))
                        base = np.sum(Fp['w'] * Fp['r'] ** 2, 1)
                    else:
                        par = fitted[form]
                        hcf = centred(h_eval(par, form, Ff['m'], Ff['l']), exf, Ff['wh']); eta, _ = eta_fit(hcf, exf, Ff['r'], Ff['w'], len(ekf))
                        etap = pd.DataFrame(eta, index=ekf).reindex(ekp).fillna(0).to_numpy()
                        hcp = centred(h_eval(par, form, Fp['m'], Fp['l']), exp_, Fp['wh'])
                        pred = hcp[:, None] * etap[exp_]
                        base = np.sum(Fp['w'] * Fp['r'] ** 2, 1); gain = base - np.sum(Fp['w'] * (Fp['r'] - pred) ** 2, 1)
                    for S, ii in prd_rows.groupby('set').indices.items():
                        ev.append(dict(filt=f, set=S, train_half=A_, fit_det_parity=par_det, form=form, n=len(ii), base=float(base[ii].sum()), gain=float(gain[ii].sum())))
        log(f'{f}: evidence done')
    EV = pd.DataFrame(ev); EV.to_csv(outs['_evidence.csv'], index=False)
    T = EV.groupby(['filt', 'form']).agg(base=('base', 'sum'), gain=('gain', 'sum')).reset_index(); T['frac'] = T.gain / T.base
    pd.set_option('display.width', 220)
    print('\nHELD-OUT evidence: fraction of weighted residual chi2 removed on held-out exposures x SCA halves, per filter x form (all sets):')
    print(T.pivot_table(index='filt', columns='form', values='frac').round(4).to_string())
    TS = EV.groupby(['set', 'filt', 'form']).agg(base=('base', 'sum'), gain=('gain', 'sum')).reset_index(); TS['frac'] = TS.gain / TS.base
    print('\nper set x filter:'); print(TS.pivot_table(index=['set', 'filt'], columns='form', values='frac').round(4).to_string())
    tot = T.groupby('form').gain.sum(); best = 'T' if tot.get('T', -np.inf) >= tot.get('S', -np.inf) else 'S'
    print(f'\ntotal held-out chi2 gain: T {tot.get("T", np.nan):.0f}, S {tot.get("S", np.nan):.0f} -> adopted form {best} (per filter winners: '
          f'{T[T.form != "none"].loc[T[T.form != "none"].groupby("filt").gain.idxmax()][["filt", "form"]].values.tolist()})')
    # ---- final: chosen form on ALL CAL exposures; sigma per set x filter
    sig = {}
    for f in filts:
        h0 = R[R.filt == f]; ek, ex, F = pack(h0)
        par, eta, var = run_als(best, F, ex, len(ek), init_eta(h0, ex, len(ek)), nodes_for(h0.mag.to_numpy()))
        models[f] = par
        E = pd.DataFrame(dict(expkey=ek, eta_x=eta[:, 0], eta_y=eta[:, 1], var_x=var[:, 0], var_y=var[:, 1]))
        E['set'] = E.expkey.map(h0.drop_duplicates('expkey').set_index('expkey').set); E['filt'] = f; etas.append(E)   # set from the rows (Qv, not the expkey prefix Q)
        for S, e in E.groupby('set'):
            s2 = float(np.mean(np.r_[e.eta_x ** 2 - e.var_x, e.eta_y ** 2 - e.var_y])); n = len(e)
            sig.setdefault(S, {})[f] = dict(sigma_px=float(np.sqrt(max(s2, 0.0))), s2_px2=s2, n_exp=n, s2_err=float(np.std(np.r_[e.eta_x ** 2, e.eta_y ** 2]) / np.sqrt(2 * n)))
        mm = np.linspace(h0.mag.quantile(0.002), h0.mag.quantile(0.998), 60); ll = np.interp(mm, h0.groupby(np.round(h0.mag * 2) / 2).mag.median(), h0.groupby(np.round(h0.mag * 2) / 2).l.median())
        prof.append(pd.DataFrame(dict(filt=f, mag=mm, l_median=ll, h=h_eval(par, best, mm, ll))))
    EE = pd.concat(etas); EE.to_csv(outs['_eta.csv'], index=False); PR = pd.concat(prof); PR.to_csv(outs['_profile.csv'], index=False)
    print('\nprior sigma per set x filter [mas] (h normalised to unit rms over the filter\'s training rows):')
    print(pd.DataFrame({S: {f: round(110 * v['sigma_px'], 3) for f, v in d.items()} for S, d in sig.items()}).to_string())
    out = dict(tag=tag, form=best, loading=models, sigma=sig, frame='detector px, shared by all SCAs of an exposure (j35c coherence 0.95-0.99)',
               training='CAL used rows of full_1211c1 only (gates/errstats_1212_rows.parquet); TEST images never used',
               normalisation='h = (raw - norm_mu) / norm_sd, zero weighted mean and unit rms over the filter\'s training rows; S/N l = -2.5 log10(psf_flux / psf_flux_err)',
               evidence=dict(total_gain={k: float(v) for k, v in tot.items()}, file=outs['_evidence.csv'].name),
               weights='1/V of errmodel_1211d5_p2 (diag; estimation weights only)')
    json.dump(out, open(outs['.json'], 'w'), indent=1)
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    for f in filts:
        p = PR[PR.filt == f]; axs[0].plot(p.mag, p.h, label=f); axs[1].plot(p.l_median, p.h, label=f)
    axs[0].set_xlabel('AB mag'); axs[1].set_xlabel('-2.5 log10 S/N (median at mag)'); axs[0].set_ylabel(f'loading h (form {best}, normalised)')
    for a in axs[:2]: a.axhline(0, color='k', lw=0.5); a.legend(fontsize=7)
    a = axs[2]
    for i, S in enumerate(['L', 'M', 'Qv', 'P']):
        if S in sig: a.scatter(np.arange(len(filts)) + 0.15 * (i - 1.5), [110 * sig[S].get(f, {}).get('sigma_px', np.nan) for f in filts], label=S)
    a.set_xticks(range(len(filts))); a.set_xticklabels(filts); a.set_ylabel('prior sigma [mas]'); a.legend()
    fig.suptitle(f'j36a latent {tag}: loading per filter (training CAL images only) and prior sigma per set x filter', fontsize=10)
    fig.tight_layout(); fig.savefig(of, dpi=80); log(f'wrote {outs[".json"].name}, {of.name}')


if __name__ == '__main__':
    main()
