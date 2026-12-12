"""j34b2 (12-12): cells without any bin are written as pooled (j34b dropped them: WFI13/16 F146 gaia_nocol missing); j34b with --stats <errstats tag> (default errstats_1212 = pass 1 full_1211c1 used rows).  j34b (12-12, v3_1211d pass 2 error model, user decision 12-12): fit jerr_v4 ('pw3b + kernel', schema roman_wfi_errmodel/6) from j34a statistics.
 1. Diagonal part per SCA x filter x row class x axis (robust binned WLSQ, Euclid kf_bright style): bins = 0.5-mag CALIBRATED-mag bins (n >= 40)
    where m_read1 >= FE, 0.25-mag m_read1 bins (n >= 20) brighter (bright-term region); s2 = median(r^2)/0.45494, sigma = 1.66 s2/sqrt(n),
    C = bin-median raw variance; V = k(m)^2 C + f^2 + b^2 g(m_read1; m_b).  Knots per cell x axis as jerr_v3 (bright cut, 21, faint limit).
    Hierarchy: *_nocol cells: Gaussian prior on the knot values (HSK) and on b (HSB) centred on the median over SCAs of the *_col cells of the
    same prefix x filter x axis; SPARSE cells (< NSP bins) additionally get the prior on k, f and b centred on the median over SCAs of the same
    class (partial pooling); cells with < 3 bins take the pooled centre (flagged 'pooled').
    Break m_b profiled on a grid per filter (sum of cell chi2 over all row classes); shared-across-filters vs per-filter delta chi2 reported
    (scaled by chi2/dof).
 2. Kernel per filter x axis: same-image pair products xi(d) = s1^2 exp(-(d/l1)^2) [+ s2^2 exp(-(d/l2)^2)], shapes shared over SCAs, per-SCA
    log-amplitude offsets eta ~ N(0, TAU^2) (hierarchical).  1 vs 2 scales (delta chi2); sets pooled vs per set (delta chi2, reported only);
    magnitude dependence = fitted amplitude ratio bright-pair / faint-pair at fixed shape.
 3. Same-star same-visit term f_sv(m): (same-visit) - (different-visit) residual product of the same star (removes the star-mean bias), self rows,
    per filter x 0.5-mag bin.
usage: j34b_errfit_v4.py <version> [--grid lo,hi,step]
Writes gates/errmodel_<version>.json and gates/errfit_<version>_{cells,bins,profile,kernel,kernel_bins,starvisit}.csv (never overwrites)."""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jerr_v3, jerr_v4

RUN = Path(__file__).resolve().parent.parent
MAD = 0.45494; NMIN = 40; NMIN_B = 20; FE = -7.75; NSP = 6
HSK, HSF, HSB = 0.15, 0.005, 0.01          # prior widths: k (absolute), floor [px], b [px]
TAU = 0.5
log = lambda s: print(time.strftime('%m-%d %H:%M:%S'), s, flush=True)


def bins_of(mk, mi, e2, C):
    lo = np.where(mi < FE, np.floor(mi * 4) / 4, 100 + np.floor(mk * 2) / 2)
    B = pd.DataFrame(dict(lo=lo, e2=e2, C=C, mk=mk, mi=mi)).groupby('lo').agg(n=('e2', 'size'), s2=('e2', lambda x: np.median(x) / MAD), C=('C', 'median'),
                                                                            mk=('mk', 'median'), mi=('mi', 'median')).reset_index()
    B = B[np.where(B.lo >= 100, B.n >= NMIN, B.n >= NMIN_B)].reset_index(drop=True); B['sig'] = B.s2 * 1.66 / np.sqrt(B.n)
    return B


def fit_cell(B, kn, m_b, prior=None, sparse_prior=None):
    """p = [k1, k2, k3, f, b] (px).  prior: (k3 centres, b centre) for nocol; sparse_prior: (k3, f, b) centres for sparse cells."""
    def res(p):
        V = jerr_v4.k_of_m(B.mk.values, kn, p[:3]) ** 2 * B.C.values + p[3] ** 2 + p[4] ** 2 * jerr_v4.g_bright(B.mi.values, m_b)
        r = (V - B.s2.values) / B.sig.values
        if prior is not None: r = np.r_[r, (p[:3] - prior[0]) / HSK, (p[4] - prior[1]) / HSB]
        if sparse_prior is not None: r = np.r_[r, (p[:3] - sparse_prior[0]) / HSK, (p[3] - sparse_prior[1]) / HSF, (p[4] - sparse_prior[2]) / HSB]
        return r
    hasb = bool((B.mi < m_b).any())
    lo_ = [0.05, 0.05, 0.05, 0.0, 0.0]; hi_ = [50, 50, 50, 1.0, 1.0 if hasb else 1e-9]
    x0 = np.clip([1.2, 1.2, 1.0, 0.01, 0.01 if hasb else 0.0], lo_, np.array(hi_) - 1e-12)
    s = least_squares(res, x0=x0, bounds=(lo_, hi_)); p = s.x.copy()
    return p, float(np.sum(s.fun[:len(B)] ** 2)), len(B)


def fit_filter(BG, KN, filt, m_b):
    """all cells of one filter.  BG[(det, filt, rcls, ax)] = bins.  Returns {key: (p, chi2, nb, flag)}."""
    keys = [k for k in BG if k[1] == filt]; out = {}
    pre = lambda c: c.split('_')[0]
    def pooled(cls_sel, ax):
        P = [out[k][0] for k in out if cls_sel(k[2]) and k[3] == ax and out[k][3] == 'fit']
        return None if not P else np.median(np.array(P), axis=0)
    for stage in ('col', 'nocol'):
        ks = [k for k in keys if k[2].endswith('_' + stage)]
        dense = [k for k in ks if len(BG[k]) >= NSP]; sparse = [k for k in ks if k not in dense]
        for k in dense:
            pr = None
            if stage == 'nocol':
                c = pooled(lambda c_: c_ == pre(k[2]) + '_col', k[3])
                if c is not None: pr = (c[:3], c[4])
            p, chi, nb = fit_cell(BG[k], KN[k], m_b, pr); out[k] = (p, chi, nb, 'fit')
        for k in sparse:
            c = pooled(lambda c_: c_ == k[2], k[3])
            if c is None: c = pooled(lambda c_: c_ == pre(k[2]) + '_col', k[3])
            if c is None: raise SystemExit(f'cell {k}: sparse and no pooled centre (no fallback)')
            if len(BG[k]) < 3: out[k] = (c.copy(), np.nan, len(BG[k]), 'pooled'); continue
            p, chi, nb = fit_cell(BG[k], KN[k], m_b, None, (c[:3], c[3], c[4])); out[k] = (p, chi, nb, 'partial')
    return out


def kernel_bins(P):
    G = P.groupby(['set', 'filt', 'det', 'axis', 'r_lo', 'r_hi']).agg(n=('n_pairs', 'sum'), s=('sum', 'sum'), ni=('n_img', 'sum'),
                                                                     si=('img_mean_sum', 'sum'), si2=('img_mean_sum2', 'sum')).reset_index()
    G['xi'] = G.s / G.n; m = G.si / G.ni; G['err'] = np.sqrt(np.clip(G.si2 / G.ni - m * m, 1e-12, None) / G.ni)
    G['d'] = np.where(G.r_lo > 0, np.sqrt(G.r_lo * G.r_hi), 8.0)
    return G[G.ni >= 5]


def fit_kernel(K, two):
    """K: bins of one filter x axis (all SCAs; pooled sets or one set).  params: ln s1^2, ln l1, [ln s2^2, ln l2], eta1_d, [eta2_d]."""
    dets = sorted(K.det.unique()); di = K.det.map({d: i for i, d in enumerate(dets)}).to_numpy(); nd = len(dets)
    d, xi, er = K.d.to_numpy(), K.xi.to_numpy() * (1 / 110.0) ** 2, K.err.to_numpy() * (1 / 110.0) ** 2      # px^2
    def mdl(p):
        a1 = np.exp(p[0] + p[2 + (2 if two else 0) + di]); v = a1 * np.exp(-(d / np.exp(p[1])) ** 2)
        if two: a2 = np.exp(p[2] + p[4 + nd + di]); v = v + a2 * np.exp(-(d / np.exp(p[3])) ** 2)
        return v
    def res(p):
        eta = p[(4 if two else 2):]
        return np.r_[(mdl(p) - xi) / er, eta / TAU]
    x0 = [np.log(max(np.median(xi[d < 60]), 1e-6)), np.log(150.0)] + ([np.log(max(np.median(xi[(d > 300) & (d < 900)]), 1e-7)), np.log(900.0)] if two else []) + [0.0] * (nd * (2 if two else 1))
    lb = [-30, np.log(5.0)] + ([-30, np.log(200.0)] if two else []) + [-5] * (nd * (2 if two else 1))
    ub = [0, np.log(3000.0)] + ([0, np.log(6000.0)] if two else []) + [5] * (nd * (2 if two else 1))
    if two: ub[1] = np.log(600.0)                                    # short scale below the long one
    x0 = np.clip(x0, np.array(lb) + 1e-6, np.array(ub) - 1e-6)
    s = least_squares(res, x0=x0, bounds=(lb, ub)); p = s.x
    chi = float(np.sum(((mdl(p) - xi) / er) ** 2))
    out = dict(s1_px=float(np.exp(0.5 * p[0])), l1_px=float(np.exp(p[1])), eta1={f'WFI{dd:02d}': float(p[(4 if two else 2) + i]) for i, dd in enumerate(dets)},
               chi2=chi, n_bins=int(len(K)), n_par=int(len(p)))
    if two: out.update(s2_px=float(np.exp(0.5 * p[2])), l2_px=float(np.exp(p[3])), eta2={f'WFI{dd:02d}': float(p[4 + nd + i]) for i, dd in enumerate(dets)})
    else: out.update(s2_px=None, l2_px=None, eta2={})
    return out


def amp_at_shape(K, sh):
    """best amplitude scale factor (single scalar) of a fixed kernel shape sh (dict) for bins K (px^2 units)."""
    d = K.d.to_numpy(); xi = K.xi.to_numpy() / 110.0 ** 2; er = K.err.to_numpy() / 110.0 ** 2
    t = sh['s1_px'] ** 2 * np.exp(-(d / sh['l1_px']) ** 2) + ((sh['s2_px'] ** 2) * np.exp(-(d / sh['l2_px']) ** 2) if sh.get('s2_px') else 0)
    w = 1 / er ** 2; a = float(np.sum(w * t * xi) / np.sum(w * t * t)); return a, float(1 / np.sqrt(np.sum(w * t * t)))


def main():
    ver = sys.argv[1]; A = sys.argv; ST = A[A.index('--stats') + 1] if '--stats' in A else 'errstats_1212'   # j34b2
    grid = np.arange(*[float(x) for x in (A[A.index('--grid') + 1].split(',') if '--grid' in A else ['-11.5', '-7.6', '0.125'])])
    outs = [RUN / 'gates' / f'errmodel_{ver}.json'] + [RUN / 'gates' / f'errfit_{ver}_{k}.csv' for k in ('cells', 'bins', 'profile', 'kernel', 'kernel_bins', 'starvisit')]
    for o in outs:
        if o.exists(): raise SystemExit(f'{o} exists (never overwrite)')
    cut = {k: float(v) for k, v in json.load(open(RUN / 'gates' / 'bright_cut_1211.json'))['adopted'].items()}
    R = pd.read_parquet(RUN / 'gates' / f'{ST}_rows.parquet', columns=['set', 'det', 'filt', 'rcls', 'key', 'visit', 'expkey', 'mag', 'm_read1', 'rpx', 'rpy', 'x_err', 'y_err'])
    log(f'{len(R):,} used rows')
    BG, KN = {}, {}
    for (d, f, c), ii in R.groupby(['det', 'filt', 'rcls']).indices.items():
        h = R.iloc[ii]
        for ax in ('x', 'y'):
            B = bins_of(h.mag.to_numpy(), h.m_read1.to_numpy(), h[f'rp{ax}'].to_numpy() ** 2, h[f'{ax}_err'].to_numpy() ** 2)
            # j34b2: a cell with no bin (all bins below NMIN) is kept and takes the pooled centre (flag 'pooled'); j34b dropped it -> missing cells
            BG[(int(d), f, c, ax)] = B
            cb = B[B.lo >= 100]
            bt = np.c_[np.zeros(len(cb)), cb.lo.values - 100 + 0.25] if len(cb) else np.array([[0, cut[f] + 0.25]])
            KN[(int(d), f, c, ax)] = jerr_v3.knots_for(cut[f], bt)
    log(f'{len(BG)} cell x axis bin tables; bins per table median {np.median([len(b) for b in BG.values()]):.0f}')
    # ---- profile the break per filter
    filts = sorted({k[1] for k in BG}); prof = []
    for f in filts:
        for mb in grid:
            o = fit_filter(BG, KN, f, float(mb))
            prof.append(dict(filt=f, m_b=float(mb), chi2=float(np.nansum([v[1] for v in o.values()])), nbins=int(sum(v[2] for v in o.values())), npar=5 * len(o)))
        log(f'profile {f}: done')
    PR = pd.DataFrame(prof); PR.to_csv(outs[3], index=False)
    T = PR.pivot(index='m_b', columns='filt', values='chi2'); nb = PR.groupby('filt').nbins.first(); npar = PR.groupby('filt').npar.first()
    scale = float(T.min().sum() / (nb.sum() - npar.sum() - len(filts)))
    per = {f: float(T[f].idxmin()) for f in filts}; tot = T.sum(axis=1); shared = float(tot.idxmin())
    dchi = float((tot.min() - T.min().sum()) / scale)
    ci = {f: [float(T.index[((T[f] - T[f].min()) / scale) <= 1].min()), float(T.index[((T[f] - T[f].min()) / scale) <= 1].max())] for f in filts}
    print(f'\nbreak m_b (first-read inst mag) per filter [68% range], chi2/dof scale {scale:.2f}: ' + ', '.join(f'{f} {per[f]:.3f} {ci[f]}' for f in filts))
    print(f'shared m_b {shared:.3f}; shared vs per-filter: delta chi2 (scaled) = {dchi:.1f} for {len(filts) - 1} extra parameters')
    use_per = dchi > 2 * (len(filts) - 1)
    MB = per if use_per else shared
    print(f'adopted: {"per-filter" if use_per else "shared"} m_b (rule: per-filter if delta chi2 > 2 x extra parameters)')
    # ---- final diagonal fit
    cells, rows, brow = {}, [], []
    for f in filts:
        o = fit_filter(BG, KN, f, MB[f] if isinstance(MB, dict) else MB)
        for k, (p, chi, nbb, flag) in o.items():
            d, _, c, ax = k; key = f'WFI{d:02d}|{f}|{c}'
            cells.setdefault(key, {})[ax] = dict(knots=[float(v) for v in KN[k]], k=[float(v) for v in p[:3]], floor_px=float(p[3]), b_px=float(p[4]), chi2_bins=chi,
                                                 n_bins=int(nbb), flag=flag, n=int(BG[k].n.sum()))
            rows.append(dict(det=d, filt=f, rcls=c, axis=ax, k1=p[0], k2=p[1], k3=p[2], floor_mas=110 * p[3], b_mas=110 * p[4], chi2=chi, nbins=nbb, flag=flag))
            B = BG[k]; mb_ = MB[f] if isinstance(MB, dict) else MB
            Vm = jerr_v4.k_of_m(B.mk.values, KN[k], p[:3]) ** 2 * B.C.values + p[3] ** 2 + p[4] ** 2 * jerr_v4.g_bright(B.mi.values, mb_)
            for r_, v_ in zip(B.itertuples(), Vm): brow.append(dict(det=d, filt=f, rcls=c, axis=ax, lo=r_.lo, mk=r_.mk, mi=r_.mi, n=r_.n, s2=r_.s2, C=r_.C, V=v_, z2=r_.s2 / v_))
    for k in list(cells):
        if set(cells[k]) != {'x', 'y'}: raise SystemExit(f'cell {k}: one axis missing (no fallback)')
    CT = pd.DataFrame(rows); CT.to_csv(outs[1], index=False); BB = pd.DataFrame(brow); BB.to_csv(outs[2], index=False)
    print('\ndiagonal fit, median over SCAs [mas] per filter x row class x axis (flags: fit / partial / pooled counts):')
    print(CT.groupby(['filt', 'rcls', 'axis']).agg(k1=('k1', 'median'), k2=('k2', 'median'), k3=('k3', 'median'), floor=('floor_mas', 'median'), b=('b_mas', 'median'),
                                                   n=('det', 'size'), partial=('flag', lambda v: int((v == 'partial').sum())), pooled=('flag', lambda v: int((v == 'pooled').sum()))).round(3).to_string())
    # ---- kernel
    P = pd.read_parquet(RUN / 'gates' / f'{ST}_pairs.parquet')
    KB = kernel_bins(P); KB.to_csv(outs[5], index=False)
    KBp = kernel_bins(P.assign(set='all'))
    kres, kfil = [], {}
    for (f, ax), K in KBp.groupby(['filt', 'axis']):
        k1, k2 = fit_kernel(K, False), fit_kernel(K, True)
        d12 = (k1['chi2'] - k2['chi2']); best = k2 if d12 > 2 * (k2['n_par'] - k1['n_par']) else k1
        # per-set fits at the chosen number of scales (set dependence, reported only)
        chis = 0.0; nps = 0; setv = {}
        for S, Ks in KB[(KB.filt == f) & (KB.axis == ax)].groupby('set'):
            if Ks.det.nunique() < 2: continue
            ks = fit_kernel(Ks, best is k2); chis += ks['chi2']; nps += ks['n_par']; setv[S] = (ks['s1_px'] * 110, ks['l1_px'], (ks['s2_px'] or 0) * 110, ks['l2_px'])
        # magnitude dependence: amplitude scale for bright-pair vs faint-pair bins at the fixed shape
        Pm = {c: kernel_bins(P[(P.filt == f) & (P.axis == ax) & (P.mcls == c)].assign(set='all')) for c in ('bright', 'faint')}
        ab, eb = amp_at_shape(Pm['bright'], best) if len(Pm['bright']) else (np.nan, np.nan); af, ef = amp_at_shape(Pm['faint'], best) if len(Pm['faint']) else (np.nan, np.nan)
        kfil.setdefault(f, {})[ax] = {**best, 'n_scales': 2 if best is k2 else 1, 'dchi2_2v1': d12, 'amp_bright': ab, 'amp_bright_err': eb, 'amp_faint': af, 'amp_faint_err': ef}
        kres.append(dict(filt=f, axis=ax, n_scales=2 if best is k2 else 1, s1_mas=best['s1_px'] * 110, l1_px=best['l1_px'], s2_mas=(best['s2_px'] or 0) * 110, l2_px=best['l2_px'],
                         chi2_1=k1['chi2'], chi2_2=k2['chi2'], nbins=k1['n_bins'], dchi2_2v1=d12, chi2_sets=chis, npar_sets=nps, dchi2_sets_vs_pooled=best['chi2'] - chis,
                         amp_bright=ab, amp_bright_err=eb, amp_faint=af, amp_faint_err=ef, per_set=json.dumps({s: [round(x, 3) if x is not None else None for x in v] for s, v in setv.items()})))
    KR = pd.DataFrame(kres); KR.to_csv(outs[4], index=False)
    print('\nkernel per filter x axis (sets pooled; s in mas, l in px; amplitude scale for bright / faint pairs at the fixed shape):')
    print(KR.drop(columns=['per_set']).round(3).to_string())
    print('per-set kernels (s1 mas, l1 px, s2 mas, l2 px):'); [print(f'  {r.filt} {r.axis}: {r.per_set}') for r in KR.itertuples()]
    # floor vs kernel zero-lag consistency
    bad = []
    for key, c in cells.items():
        d, f = int(key[3:5]), key.split('|')[1]
        for ax in ('x', 'y'):
            em_ = dict(kernel=dict(filters=kfil)); k0 = jerr_v4.kernel_k0(em_, d, f, ax)
            if k0 > c[ax]['floor_px'] ** 2: bad.append((key, ax, round(110 * c[ax]['floor_px'], 3), round(110 * np.sqrt(k0), 3)))
    print(f'\ncells with kernel K(0) > floor^2 (floor would be < kernel zero-lag): {len(bad)} of {2 * len(cells)}; first: {bad[:12]}')
    # ---- same-star same-visit term
    Sf = R[R.rcls.str.startswith('self')]
    sv = []
    rng = np.random.default_rng(7)
    for (S, f), h in Sf.groupby(['set', 'filt']):
        h = h[h.groupby('key').visit.transform('nunique') >= 2]
        if len(h) == 0: continue
        keys_ = h.key.unique()
        if len(keys_) > 60000: h = h[h.key.isin(rng.choice(keys_, 60000, replace=False))]
        h = h.sort_values('key'); kk = h.key.to_numpy(); vv = h.visit.to_numpy(); mm = h.mag.to_numpy(); rx = h.rpx.to_numpy() * 110; ry = h.rpy.to_numpy() * 110
        I, J = [], []
        for ii in pd.Series(np.arange(len(h))).groupby(kk).indices.values():
            if len(ii) < 2 or len(ii) > 60: continue
            a_, b_ = np.triu_indices(len(ii), 1); I.append(ii[a_]); J.append(ii[b_])
        if not I: continue
        I, J = np.concatenate(I), np.concatenate(J); same = vv[I] == vv[J]; mb = np.floor(0.5 * (mm[I] + mm[J]) * 2) / 2
        T = pd.DataFrame(dict(mb=mb, same=same, px=rx[I] * rx[J], py=ry[I] * ry[J]))
        for m_, t in T.groupby('mb'):
            a, b = t[t.same], t[~t.same]
            if len(a) < 30 or len(b) < 30: continue
            for ax in ('x', 'y'):
                sv.append(dict(set=S, filt=f, mb=m_ + 0.25, axis=ax, n_same=len(a), n_diff=len(b), f2_mas2=float(a[f'p{ax}'].mean() - b[f'p{ax}'].mean()),
                               err=float(np.hypot(a[f'p{ax}'].std() / np.sqrt(len(a)), b[f'p{ax}'].std() / np.sqrt(len(b))))))
    SV = pd.DataFrame(sv); SV.to_csv(outs[6], index=False)
    print('\nsame-star same-visit minus different-visit residual product f_sv^2 [mas^2] (self rows), per set x filter, by mag (x axis; y in csv):')
    if len(SV): print(SV[SV.axis == 'x'].pivot_table(index=['set', 'filt'], columns='mb', values='f2_mas2').round(2).to_string())
    em = dict(schema=jerr_v4.SCHEMA, version=ver, k_interp=jerr_v4.K_INTERP, rows=f'gates/{ST}_rows.parquet',
              form='V_axis = k(m)^2 C + f^2 + b^2 g(m_read1; m_b) per SCA x filter x row class x axis (detector px); within-image kernel per filter; f^2 includes K(0)',
              row_classes=['gaia_col', 'gaia_nocol', 'self_col', 'self_nocol'],
              bright=dict(g=jerr_v4.G_FORM, m_b=MB, shared=not use_per, m_inst='m_read1 = -2.5 log10(rate[DN/s] * frame_time * reads in resultant 0)',
                          dchi2_shared_vs_per_filter=dchi, profile_scale=scale, per_filter=per, per_filter_68=ci),
              hier=dict(HSK=HSK, HSF_px=HSF, HSB_px=HSB, NSP=NSP, nocol='prior on knots and b centred on the same-prefix col median over SCAs',
                        sparse='prior on k, f, b centred on the same-class median over SCAs; < 3 bins = pooled values'),
              fit=f'robust binned WLSQ (kf_bright style): 0.5-mag cal bins n >= {NMIN} where m_read1 >= {FE}, 0.25-mag m_read1 bins n >= {NMIN_B} brighter',
              kernel=dict(form='s1^2 exp(-(d/l1)^2) + s2^2 exp(-(d/l2)^2), i != j in the same exposure x SCA, d in detector px (Euclid euclid_corr_noise form)',
                          weights='option B (user 12-12): solve weights = diag(V) (kernel only at zero lag, inside f^2); cross-star structure not in the weights',
                          tau_eta=TAU, filters=kfil),
              star_visit=dict(note='same-star same-visit term estimated (csv); not included unless significant', table=str(outs[6].name)),
              cells=cells)
    json.dump(em, open(outs[0], 'w'), indent=1); log(f'wrote {outs[0].name}')


if __name__ == '__main__':
    main()
