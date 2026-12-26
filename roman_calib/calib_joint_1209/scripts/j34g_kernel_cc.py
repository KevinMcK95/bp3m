"""j34g (12-12, v3_1211d pass 2): fit the CORRELATION-COEFFICIENT within-image kernel (kform 'corrcoef', jerr_v4.full_cov) from the j34e pair
aggregates (gates/kform_<ver>_pairs.parquet): per filter x axis (sets pooled), c(d) = c1 exp(-(d/l1)^2) [+ c2 exp(-(d/l2)^2)], with per-SCA
log-amplitude offsets eta1_d, eta2_d ~ N(0, TAU^2) (hierarchical over SCAs).  Data per (SCA, separation bin): c_hat = sum r_i r_j / sum sqrt(V_i V_j),
error from the scatter of r_i r_j.  1 vs 2 scales by delta chi2 (> 2 x 2 + 18 extra params -> 2 scales); per-set fits reported only.
Writes gates/errmodel_<ver>cc.json (= errmodel_<ver> with the kernel replaced; diag part unchanged, so V is still the TOTAL variance) and
gates/kcc_<ver>.csv, figs/kcc_<ver>.png.  usage: j34g_kernel_cc.py <ver>"""
import sys, json, time, copy
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

RUN = Path(__file__).resolve().parent.parent; TAU = 0.5
RB = np.array([0, 12.5, 25, 50, 100, 200, 400, 800, 1600, 4200]); DMID = np.r_[8.0, np.sqrt(RB[1:-1] * RB[2:])]
log = lambda s: print(time.strftime('%m-%d %H:%M:%S'), s, flush=True)


def bins(T):
    G = T.groupby(['det', 'sb']).agg(n=('n', 'sum'), rr=('rr', 'sum'), sv=('sv', 'sum'), rr2=('rr2', 'sum')).reset_index()
    G = G[(G.n >= 100) & (G.sb >= 0) & (G.sb < len(RB) - 1)]
    G['c'] = G.rr / G.sv; G['err'] = np.sqrt(np.clip(G.rr2 / G.n - (G.rr / G.n) ** 2, 1e-12, None) / G.n) * G.n / G.sv
    G['d'] = DMID[G.sb.astype(int)]
    return G


def fit(G, two, dets):
    di = {d: i for i, d in enumerate(dets)}; ix = G.det.map(di).to_numpy(); nd = len(dets)
    def model(p):
        c1, l1 = np.exp(p[0]), np.exp(p[1]); e1 = p[2 + (2 if two else 0):][:nd]
        m = c1 * np.exp(e1[ix]) * np.exp(-(G.d.values / l1) ** 2)
        if two:
            c2, l2 = np.exp(p[2]), np.exp(p[3]); e2 = p[4 + nd:4 + 2 * nd]; m = m + c2 * np.exp(e2[ix]) * np.exp(-(G.d.values / l2) ** 2)
        return m
    def res(p):
        e = p[(4 if two else 2):]
        return np.r_[(G.c.values - model(p)) / G.err.values, e / TAU]
    best = None
    for l1s in ((20.0, 3000.0), (200.0, 3000.0), (50.0, 1500.0)) if two else ((20.0,), (300.0,), (3000.0,)):
        x0 = np.r_[np.log(0.05), np.log(l1s[0])] if not two else np.r_[np.log(0.05), np.log(l1s[0]), np.log(0.05), np.log(l1s[1])]
        x0 = np.r_[x0, np.zeros(nd * (2 if two else 1))]
        lo = np.r_[np.log(1e-5), np.log(3.0)] if not two else np.r_[np.log(1e-5), np.log(3.0), np.log(1e-5), np.log(3.0)]
        hi = np.r_[np.log(0.95), np.log(6000.0)] if not two else np.r_[np.log(0.95), np.log(6000.0), np.log(0.95), np.log(6000.0)]
        lo = np.r_[lo, -3 * np.ones(nd * (2 if two else 1))]; hi = np.r_[hi, 3 * np.ones(nd * (2 if two else 1))]
        s = least_squares(res, x0, bounds=(lo, hi))
        chi = float(np.sum(((G.c.values - model(s.x)) / G.err.values) ** 2))
        if best is None or chi < best[1]: best = (s.x, chi)
    p = best[0]
    if two and np.exp(p[1]) > np.exp(p[3]):                         # order: short scale first
        p = np.r_[p[2], p[3], p[0], p[1], p[4 + nd:4 + 2 * nd], p[4:4 + nd]]
    out = dict(c1=float(np.exp(p[0])), l1=float(np.exp(p[1])), chi2=best[1], nbins=len(G))
    e1 = p[(4 if two else 2):][:nd]; out['eta1'] = {f'WFI{d:02d}': float(e) for d, e in zip(dets, e1)}
    if two:
        out.update(c2=float(np.exp(p[2])), l2=float(np.exp(p[3])), eta2={f'WFI{d:02d}': float(e) for d, e in zip(dets, p[4 + nd:4 + 2 * nd])})
    out['model'] = model(p)
    return out


def main():
    ver = sys.argv[1]
    oj, oc, of = RUN / 'gates' / f'errmodel_{ver}cc.json', RUN / 'gates' / f'kcc_{ver}.csv', RUN / 'figs' / f'kcc_{ver}.png'
    for p in (oj, oc, of):
        if p.exists(): raise SystemExit(f'{p} exists (never overwrite)')
    em = json.load(open(RUN / 'gates' / f'errmodel_{ver}.json'))
    T = pd.read_parquet(RUN / 'gates' / f'kform_{ver}_pairs.parquet')
    rows, kf, curves = [], {}, {}
    for (f, ax), t in T.groupby(['filt', 'axis']):
        G = bins(t); dets = sorted(G.det.unique())
        k1, k2 = fit(G, False, dets), fit(G, True, dets); d12 = k1['chi2'] - k2['chi2']
        best = k2 if d12 > 2 * (2 + len(dets)) else k1
        per = {}
        for S, ts in t.groupby('set'):
            Gs = bins(ts)
            if len(Gs) >= 10:
                ks = fit(Gs, False, sorted(Gs.det.unique())); per[S] = (round(ks['c1'], 4), round(ks['l1'], 1))
        rows.append(dict(filt=f, axis=ax, n_scales=2 if best is k2 else 1, c1=best['c1'], l1=best['l1'], c2=best.get('c2', 0.0), l2=best.get('l2', np.nan),
                         c0_total=best['c1'] + best.get('c2', 0.0), chi2_1=k1['chi2'], chi2_2=k2['chi2'], dchi2_2v1=d12, nbins=k1['nbins'],
                         per_set_1scale=json.dumps(per)))
        kf.setdefault(f, {})[ax] = dict(s1_px=float(np.sqrt(best['c1'])), l1_px=best['l1'], eta1=best['eta1'],
                                        s2_px=float(np.sqrt(best['c2'])) if best is k2 else None, l2_px=best.get('l2') if best is k2 else None,
                                        eta2=best.get('eta2', {}) if best is k2 else {}, n_scales=2 if best is k2 else 1, dchi2_2v1=d12)
        curves[(f, ax)] = (G, best)
    O = pd.DataFrame(rows); O.to_csv(oc, index=False)
    pd.set_option('display.width', 250)
    print('corrcoef kernel per filter x axis (c dimensionless, l px; c0_total = zero-lag correlated fraction of V; per-set 1-scale (c1, l1)):')
    print(O.round(4).to_string())
    for f, d in kf.items():
        for ax, k in d.items():
            c0 = k['s1_px'] ** 2 * np.exp(max(k['eta1'].values())) + ((k['s2_px'] or 0) ** 2 * np.exp(max(k['eta2'].values())) if k['eta2'] else 0)
            if c0 >= 0.95: raise SystemExit(f'{f} {ax}: zero-lag correlated fraction {c0:.3f} >= 0.95 on some SCA')
    em2 = copy.deepcopy(em); em2['version'] = ver + 'cc'
    em2['kernel'] = dict(kform='corrcoef', form='Cov_ij = sqrt(V_i V_j) [c1 e^(-(d/l1)^2) + c2 e^(-(d/l2)^2)], i != j in one exposure x SCA; c = s^2 exp(eta_SCA) '
                         '(s*_px fields hold sqrt(c), dimensionless); f(m) = sqrt(V(m)) (j34e: correlation coefficient ~ magnitude-independent)',
                         weights='option B (user 12-12): solve weights = diag(V) with V the TOTAL variance; the zero-lag correlated part c(0) V is inside V '
                                 '(not added); white part (1 - c(0)) V', tau_eta=TAU, source=f'gates/kform_{ver}_pairs.parquet (j34e) fitted by j34g', filters=kf,
                         abs_kernel_superseded=em['kernel'])
    json.dump(em2, open(oj, 'w'), indent=1)
    fl = sorted(kf)
    fig, axs = plt.subplots(2, len(fl), figsize=(3.2 * len(fl), 6.5), sharex=True)
    for j, f in enumerate(fl):
        for i, ax in enumerate('xy'):
            a = axs[i, j]; G, best = curves[(f, ax)]
            for d_, g in G.groupby('det'):
                a.plot(g.d, g.c, '-', lw=0.5, alpha=0.5)
            dd = np.geomspace(5, 4000, 100)
            a.plot(dd, best['c1'] * np.exp(-(dd / best['l1']) ** 2) + best.get('c2', 0) * np.exp(-(dd / best.get('l2', 1)) ** 2), 'k-', lw=2)
            a.set_xscale('log'); a.axhline(0, color='k', lw=0.5); a.set_title(f'{f} {ax}', fontsize=9)
            if j == 0: a.set_ylabel('c_hat = sum r r / sum sqrt(VV)')
    for a in axs[1]: a.set_xlabel('separation [px]')
    fig.suptitle(f'j34g: within-image correlation coefficient, one thin line per SCA (sets pooled), black = fit; model {ver}cc', fontsize=10)
    fig.tight_layout(); fig.savefig(of, dpi=90); log(f'wrote {oj.name}, {oc.name}, {of.name}')


if __name__ == '__main__':
    main()
