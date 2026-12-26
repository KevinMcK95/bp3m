"""j09k (12-12, v3_1211d): j09j with the jerr_v4 (/6) error model for weights and pulls.  j09i (12-11): j09h with jerr_v3 (continuous k(m)) and j08i_build.  j09h (12-11): j09g with the jerr error model (--errmodel gates/errmodel_<ver>.json, k^2 raw + floor, detector px): ladder weights and
pulls for EVERY model (new, --compare_cam, OLD + the same e1 term), held-out pulls per SCA x filter x mag bin x colour class in DETECTOR axes
(pull_mu_x/y, pull_sd_x/y, pull_rsd_x/y).  j09g (12-11): j09f + jprep_v4: TEST rows use the camera's own cfg.e1_mode; --compare_cam uses ITS own e1_mode (full_1211: full e1ref).  OLD unchanged (no e1ref, as j09f).  j09f (12-11): j09e + jprep_v3 bright-end safety cut (--bright_cut gates/bright_cut_1211.json, key adopted).  j09e (12-10): j09d with jprep_v2 (set Qv) via j08e.  j09d (12-10): j09c with jsolve_v3 / j08d (colour blocks coll, colg; mag_pin_filters).  j09c: as j09b, but with --floor_px f the per-exposure ladder at TEST is fitted with the SAME fixed weights as the camera fit
(W = inv(Cd + M f^2 M^T)); the CAL error model is used only for pulls (never for fit weights).  Earlier text:
j09 (calib_joint_1209): error model from CAL repeats + held-out gates on TEST images, per SCA x filter x magnitude bin (detectors are
NEVER pooled), always with pull mu and sigma.

usage: j09b_gates.py <gtag> <camera tag (out/<tag>.json)> --test_sets L,M --ladder aff | aff,aff2 | aff,scaoff | aff,scaoff,scalin ...
                    [--compare_old v0_1208g_cap] [--compare_cam <earlier camera tag>]
1. Error model (CAL only, from out/<tag>_rows.parquet, Roman-only rows, leverage-corrected residuals): per SCA x filter
     floor f (mas, bright bins) and a(m) per 1-mag bin:  var(m) = a(m)^2 <sigma_pipe^2>(m) + f^2;  correlated-noise term s_c (mas) =
     variance of per-(exposure, SCA) mean residuals beyond the white expectation.  Written to gates/<gtag>_errmodel.json.
2. TEST: rows of TEST images (jprep, role TEST), camera FIXED at the CAL fit; per-exposure ladder blocks fitted on TEST data together
     with the TEST Roman-only keys and Gaia keys (5 Gaia folds: a fold's Gaia rows are left out of the fit and predicted with delta = 0,
     covariance Jt C_gaia Jt^T + model).  Pulls use the CAL error model.  Roman-only TEST residuals: leverage-corrected, own keys.
3. Optional comparison: the v0_1208g_cap pixel correction (apply_roman_rough_cal formulas, read-only import) + per-(exposure, SCA) 6p
     (blocks aff,scaoff,scalin) with its own k / floor error model, on the same TEST rows.
Outputs gates/<gtag>_cells.csv (one row per model x class x set x SCA x filter x mag bin), gates/<gtag>.json; never overwrites."""
import sys, json, time, zlib
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jprep_v4 as jprep, jsolve_v3 as jsolve, roman_wfi as RW, jerr_v3 as jerr, jerr_v4, jw4
from j08k_build import iterate, arg, log

RUN = Path(__file__).resolve().parent.parent
OLD = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_dev/LMC_Q_dr4_xmatch_1208/product')
MBINS = np.arange(14, 26)
NF = 5


def rs(a):
    a = np.asarray(a); return float(1.4826 * np.median(np.abs(a - np.median(a)))) if len(a) else np.nan


def errmodel(R):
    """per SCA x filter error model from CAL Roman-only rows (used, leverage-corrected)."""
    S = R[R.used & ~R.is_gaia].copy()
    c = np.clip(1 - S.lev / 2, 0.05, 1)
    S['v'] = (S.ex ** 2 + S.ey ** 2) / c / 2                                  # per-axis variance estimate
    S['vp'] = (S.cd_xx + S.cd_yy) / 2                                          # pipeline variance (mas^2)
    S['mb'] = np.clip(np.floor(S.mag), MBINS[0], MBINS[-1]).astype(int)
    out = {}
    for (d, f), g in S.groupby(['det', 'filt']):
        B = g.groupby('mb').agg(n=('v', 'size'), v=('v', 'mean'), vp=('vp', 'mean'))
        B = B[B.n >= 20]
        if not len(B):
            continue
        br = B.head(2)                                                         # floor from the two brightest populated bins
        f2 = float(max((br.v - br.vp).min(), 0.0))
        a = np.sqrt(np.clip((B.v - f2) / B.vp, 0.25, None))
        # correlated noise: per (exposure) mean residual of this SCA x filter
        G = g.groupby('expkey').agg(mx=('ex', 'mean'), my=('ey', 'mean'), n=('ex', 'size'), w=('v', 'mean'))
        G = G[G.n >= 10]
        sc2 = float(max(np.mean((G.mx ** 2 + G.my ** 2) / 2 - G.w / G.n), 0.0)) if len(G) >= 3 else np.nan
        out[f'WFI{d:02d}|{f}'] = dict(floor_mas=float(np.sqrt(f2)), a_m={int(k): float(v) for k, v in a.items()},
                                      n_m={int(k): int(v) for k, v in B.n.items()}, corr_mas=float(np.sqrt(sc2)) if np.isfinite(sc2) else None,
                                      n_exp_corr=int(len(G)))
    return out


def model_var(EM, det, filt, mag, vp, with_corr=True):
    v = np.full(len(det), np.nan)
    for i, (d, f) in enumerate(zip(det, filt)):
        pass
    key = np.array([f'WFI{d:02d}|{f}' for d, f in zip(det, filt)]); mb = np.clip(np.floor(mag), MBINS[0], MBINS[-1]).astype(int)
    for k in np.unique(key):
        m = key == k; e = EM.get(k)
        if e is None:
            continue
        am = e['a_m']; ks = np.array(sorted(am)); av = np.array([am[x] for x in ks])
        a = np.interp(mb[m], ks, av)                                            # flat beyond the calibrated bins
        v[m] = a ** 2 * vp[m] + e['floor_mas'] ** 2 + ((e['corr_mas'] or 0.0) ** 2 if with_corr else 0.0)
    return v


def camera_pred(cam, P):
    """camera-block prediction on the rows of P with the CAL theta (exposure blocks excluded)."""
    cfg = dict(cam['cfg']); cfg['terms'] = [t for t in cam['cfg']['terms'] if t not in ('aff', 'aff2', 'scaoff', 'scalin')]
    has_e1 = 'e1' in cfg['terms']
    des = jsolve.Design(cfg, len(P['E']), RW.N_SCA, RW.FILTERS, has_e1)
    th = np.zeros(des.P); full = {b: (s0, n) for b, s0, n in cam['blocks']}; T = np.asarray(cam['theta'])
    for b, s0, n in des.blocks:
        if full[b][1] != n:
            raise SystemExit(f'block {b} size mismatch')
        th[s0:s0 + n] = T[full[b][0]:full[b][0] + n]
    return jsolve.predict(des, P['D'], th)


def old_pred(P, ver):
    """v0_1208g_cap pixel correction dx, dy (apply_roman_rough_cal formulas) -> r-space M @ dpix."""
    cal = json.load(open(OLD / f'roman_rough_cal_{ver}.json'))
    D = P['D']; x, y, mag = D['x'], D['y'], D['mag']; det = D['sca'] + 1; filt = P['filt']
    dx = np.zeros(len(x)); dy = np.zeros(len(x)); ok = np.ones(len(x), bool)
    u, v = (x - 2043.5) / 2044.0, (y - 2043.5) / 2044.0
    for (d, f), ii in pd.DataFrame(dict(d=det, f=filt)).groupby(['d', 'f']).indices.items():
        g = cal['gdc'].get(f'WFI{d:02d}', {}).get(f)
        if g is None:
            ok[ii] = False; continue
        for (i, j), a, b in zip([tuple(t) for t in g['terms']], g['cx'], g['cy']):
            dx[ii] += a * u[ii] ** i * v[ii] ** j; dy[ii] += b * u[ii] ** i * v[ii] ** j
        if g.get('lut_grid'):
            G_ = int(g['lut_grid']); e_ = np.linspace(-0.5, 4087.5, G_ + 1)
            ix = np.clip(np.digitize(x[ii], e_) - 1, 0, G_ - 1); iy = np.clip(np.digitize(y[ii], e_) - 1, 0, G_ - 1)
            dx[ii] += np.asarray(g['lut_dx'])[ix, iy]; dy[ii] += np.asarray(g['lut_dy'])[ix, iy]
        cap = cal.get('capacity', {}).get(f'WFI{d:02d}')
        if cap and cap.get('kind'):
            co = cap['coef'][f]
            for ax_, ph, which in (('x', x[ii] - np.round(x[ii]), 0), ('y', y[ii] - np.round(y[ii]), 1)):
                Fs = [np.sin(2 * np.pi * ph), np.cos(2 * np.pi * ph), np.sin(4 * np.pi * ph), np.cos(4 * np.pi * ph)]
                if cap['kind'] >= 2:
                    h = np.clip(cap['mag_hinge'] - mag[ii], 0.0, cap.get('h_max', 3.5)); Fs += [h, h * h]
                corr = np.nan_to_num(np.c_[tuple(Fs)] @ np.asarray(co[ax_]))
                if which == 0: dx[ii] += corr
                else: dy[ii] += corr
            if cap.get('lut_grid'):
                G2 = int(cap['lut_grid']); e2 = np.linspace(-0.5, 4087.5, G2 + 1)
                ix = np.clip(np.digitize(x[ii], e2) - 1, 0, G2 - 1); iy = np.clip(np.digitize(y[ii], e2) - 1, 0, G2 - 1)
                dx[ii] += np.asarray(cap['lut_dx'])[ix, iy]; dy[ii] += np.asarray(cap['lut_dy'])[ix, iy]
    pred = np.einsum('nij,nj->ni', D['M'], np.c_[dx, dy])
    # known s04 bug: in v0_1208g / g_cap the per-detector error_model dict was overwritten by its description string; the numbers are
    # in product/error_model_<base>.csv (floor_mas := floor_total_mas, as s04 writes it).  Missing cell = hard error.
    em = cal['error_model'] if isinstance(cal['error_model'], dict) else None
    if em is None:
        base = Path(cal['base_product']).name.replace('roman_rough_cal_', '').replace('.json', '')
        E_ = pd.read_csv(OLD / f'error_model_{base}.csv')
        em = {}
        for _, r_ in E_.iterrows():
            em.setdefault(f'WFI{int(r_.det):02d}', {})[r_.filt] = dict(k=float(r_.k), floor_mas=float(r_.floor_total_mas))
    k = np.ones(len(x)); fl = np.zeros(len(x))
    for (d, f), ii in pd.DataFrame(dict(d=det, f=filt)).groupby(['d', 'f']).indices.items():
        if not ok[ii].any():
            continue
        e = em[f'WFI{d:02d}'][f]
        k[ii] = e['k']; fl[ii] = e['floor_mas']
    return pred, ok, k, fl, cal


FLOOR_PX = None


def evaluate(P, fixed, ladder, vmodel, label, cells, cfg_base, gaia_cov=True):
    """j09h: ladder weights W = inv(M diag(vp) M^T) from the jerr error model (vmodel = vp, (n, 2) px^2, the same for every model);
    Gaia 5-fold held out; pulls in DETECTOR axes: r_pix = M^{-1} res, sigma_axis^2 = vp_axis (+ Gaia covariance mapped to px)."""
    cfg = dict(cfg_base); cfg['terms'] = ladder
    des = jsolve.Design(cfg, len(P['E']), RW.N_SCA, RW.FILTERS, False); wp = des.prior()
    n = len(P['r']); g = P['D']['is_gaia']; vp = vmodel; M = P['D']['M']
    use0 = np.isfinite(vp).all(1) & np.isfinite(fixed).all(1)
    Wm = np.linalg.inv(jerr.cov_r(M, np.where(np.isfinite(vp), vp, 1.0)))
    r = P['r'] - fixed
    fold = np.array([zlib.crc32(str(k).encode()) % NF for k in P['keys']])[P['kidx']]
    ho = np.full((n, 2), np.nan); sol_all = None
    for fo in ['all'] + list(range(NF)):
        use = use0 & ((~g) | (fold != fo)) if fo != 'all' else use0.copy()
        sol = jsolve.solve(dict(D=P['D'], design=des), r, Wm, P['Jt'], P['kidx'], P['Pk'], wp, use, KZ=P['KZ'], gkey_fn=P['gkey_fn'], log=log)
        pred = jsolve.predict(des, P['D'], sol['theta'])
        if fo == 'all':
            sol_all = sol; e_all = r - pred - sol['dl']
        else:
            te = g & (fold == fo); ho[te] = (r - pred)[te]
    Cg = np.zeros((n, 2, 2))
    if g.any():
        Ck = np.linalg.inv(P['Pk'][P['kidx'][g]])
        Cgg = np.einsum('nij,njk,nlk->nil', P['Jt'][g], Ck, P['Jt'][g])
        if P['KZ']:
            Jg = P['Jt'][g]
            for gi, off, Wf in P['gkey_fn'](P['kidx'][g]):
                JG = np.einsum('nij,njk->nik', Jg[gi], Wf); Cgg[gi] += np.einsum('nik,njk->nij', JG, JG)
        Cg[g] = Cgg
    Mi = np.linalg.inv(M); Cgp = np.einsum('nij,njk,nlk->nil', Mi, Cg, Mi)
    lev = sol_all['lev']; c = np.sqrt(np.clip(1 - lev / 2, 0.05, 1))
    X = P['X']; mb = np.clip(np.floor(X.mag.to_numpy()), MBINS[0], MBINS[-1]).astype(int)
    det = X.det.to_numpy(); filt = P['filt']; st = X.set.to_numpy(); cc = jerr.cls_of(P['D']['col'])
    for cls in ('self', 'gaia'):
        if cls == 'self':
            m = use0 & ~g & np.isfinite(lev); res = e_all / c[:, None]; var = vp
        else:
            m = use0 & g & np.isfinite(ho).all(1); res = ho; var = vp + np.stack([Cgp[:, 0, 0], Cgp[:, 1, 1]], 1)
        rp = np.einsum('nij,nj->ni', Mi, np.nan_to_num(res)); px = rp[:, 0] / np.sqrt(var[:, 0]); py = rp[:, 1] / np.sqrt(var[:, 1])
        df = pd.DataFrame(dict(set=st[m], det=det[m], filt=filt[m], mb=mb[m], cc=cc[m], rx=res[m, 0], ry=res[m, 1], px=px[m], py=py[m]))
        for (s_, d, f, b, q), h in df.groupby(['set', 'det', 'filt', 'mb', 'cc']):
            if len(h) < 10:
                continue
            p = np.r_[h.px, h.py]
            cells.append(dict(model=label, cls=cls, ccls=q, set=s_, det=int(d), filt=f, mbin=int(b), n=len(h), rsd_x=rs(h.rx), rsd_y=rs(h.ry),
                              pull_mu=float(np.mean(p)), pull_sd=float(np.std(p)), pull_rsd=rs(p),
                              pull_mu_x=float(np.mean(h.px)), pull_mu_y=float(np.mean(h.py)), pull_sd_x=float(np.std(h.px)), pull_sd_y=float(np.std(h.py)),
                              pull_rsd_x=rs(h.px), pull_rsd_y=rs(h.py), mean_res_x=float(np.mean(h.rx)), mean_res_y=float(np.mean(h.ry)),
                              frac_out5=float(np.mean(np.abs(p) > 5))))
    return dict(n_rows=int(n), n_used=int(use0.sum()))


def main():
    A = sys.argv; gtag, ctag = A[1], A[2]
    global FLOOR_PX
    FLOOR_PX = float(arg(A, '--floor_px')) if '--floor_px' in A else None
    od = RUN / 'gates'; od.mkdir(exist_ok=True)
    if (od / f'{gtag}.json').exists():
        raise SystemExit('exists')
    cam = json.load(open(RUN / 'out' / f'{ctag}.json'))
    EMP = arg(A, '--errmodel'); EM = jerr_v4.load(EMP)                       # j09h: the k^2 raw + floor error model (weights AND pulls)
    sets = arg(A, '--test_sets', 'L,M').split(',')
    BC = json.load(open(arg(A, '--bright_cut')))['adopted'] if '--bright_cut' in A else None
    P = jprep.load(sets, ['TEST'], cell_target=(int(arg(A, '--cell_target')) if '--cell_target' in A else None), log=log, bright_cut=BC, e1_mode=cam['cfg'].get('e1_mode', 'full'))
    fixed = camera_pred(cam, P) + P['e1fix']                                  # camera incl. the reference-file e1
    vmod = jw4.var_rows(EM, P['X'], P['filt'], P['D']['col'], P['D']['is_gaia'])
    cells = []; info = {}
    for lad in arg(A, '--ladder', 'aff').split(';'):
        L = lad.split(',')
        info[f'new[{lad}]'] = evaluate(P, fixed, L, vmod, f'new[{lad}]', cells, cam['cfg'])
        log(f'evaluated new[{lad}]')
    if '--compare_cam' in A:                                                   # a previous joint camera, its own CAL error model, full ladder
        pt = arg(A, '--compare_cam'); pc = json.load(open(RUN / 'out' / f'{pt}.json'))
        pv = vmod; lad = 'aff,scaoff,scalin'                                   # j09h: the SAME error model for every model
        info[f'prev_{pt}[{lad}]'] = evaluate(P, camera_pred(pc, P) + (P['e1fix_full'] if pc['cfg'].get('e1_mode', 'full') == 'full' else P['e1fix']), lad.split(','), pv, f'prev_{pt}[{lad}]', cells, pc['cfg'])
        log(f'evaluated previous camera {pt}')
    if '--compare_old' in A:
        ver = arg(A, '--compare_old'); op, ok, k, fl, cal = old_pred(P, ver)
        vo = np.where(ok[:, None], vmod, np.nan)                               # j09h: same error model; OLD + the same e1 term as new
        lad = 'aff,scaoff,scalin'
        info[f'old_{ver}[{lad}]'] = evaluate(P, np.where(ok[:, None], op + P['e1fix'], np.nan), lad.split(','), vo, f'old_{ver}[{lad}]', cells, cam['cfg'])
        log(f'evaluated old {ver}')
    C = pd.DataFrame(cells); C.to_csv(od / f'{gtag}_cells.csv', index=False)
    json.dump(dict(gtag=gtag, camera=ctag, ladder_weights=f'jerr error model {EMP} ({EM["version"]}) for all models; pulls in detector axes', errmodel=EMP, test_sets=sets, info=info, n_cells=len(C), sampling_test=P['sampling'], sampling_cal=cam.get('sampling'), extract_thinning=cam.get('extract_thinning')), open(od / f'{gtag}.json', 'w'), indent=1)
    log(f'{gtag}: {len(C)} cells')


if __name__ == '__main__':
    main()
