"""j15 (calib_joint_1209, 12-10 user rule): Roman maps in the INTERNAL DETECTOR FRAME.  Read-only; never overwrites.

Layout: every SCA is drawn in its own pixel coordinates (x right, y up, 0..4088), placed at its WFI physical position: SCA centres from
the pinned baseline, mapped by the ONE orthogonal transform R that best aligns all 18 SCA pixel axes with the page axes (Procrustes on the
summed baseline Jacobians).  All 18 SCAs then have R J = s I to <= 3% (no SCA is flipped or rotated), so no sky / V2V3 / roll
orientation enters.  Vectors are in the detector frame: dx, dy along the SCA's own pixel axes, in mas (pixels x the local pixel scale).

usage:
  j15_detframe.py models <new tag> [--filters F146,F087] [--old v0_1208g_cap]
      figs/detframe_models_<tag>_vs_<old>_<F>[_sca6p].png: A OLD, B NEW, C NEW - OLD at mag 19, phase 0, no colour, no e1, no
      per-exposure 6p, no magb; focal-plane-wide 6p removed (aff gauge; done in the focal plane, then mapped to the detector frame);
      _sca6p: a 6p per SCA also removed (in detector pixels).  A and B share one scale; C own scale.
  j15_detframe.py resid <new tag> [--filters F146,F087] [--test_sets L] [--old v0_1208g_cap]
      HELD-OUT residual-vector maps on TEST detections, full per-exposure ladder (aff,scaoff,scalin) fitted on TEST rows (Roman-only
      own keys; Gaia 5 held-out folds, as j09 gates): mean residual (data - model) in 8 x 8 cells per SCA; (a) uncorrected camera
      (per-exposure ladder + reference-file e1 only), (b) OLD, (c) NEW, one shared arrow scale; (d) per-SCA table.  Separate figures
      for Roman-only mag 19-22 and Gaia held-out: figs/detframe_resid_<tag>_<cls>_<F>.png.  Cells n < 10 grey."""
import sys, json, zlib, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jsolve_v2 as jsolve, roman_wfi as RW
from j13_before_after_maps import old_dpix, OLDDIR

RUN = Path(__file__).resolve().parent.parent
NP = RW.NPIX; H = NP / 2; MAG = 19.0; NB = 8
T0 = time.time()


def log(*a):
    print(time.strftime('%m-%d %H:%M:%S'), f'+{time.time() - T0:6.0f}s', *a, flush=True)


def arg(A, k, d=None):
    return A[A.index(k) + 1] if k in A else d


def layout():
    J = RW.jpix_sca(); U, s, Vt = np.linalg.svd(J.sum(0)); R = Vt.T @ U.T
    sc = np.sqrt(np.abs(np.linalg.det(J))).mean()
    C = {d: R @ RW.focal(d, RW.CEN, RW.CEN)[0] / sc for d in range(1, 19)}           # page position of each SCA centre [px]
    return C


def frame(ax, C, d, lab):
    c = C[d]; ax.add_patch(Rectangle((c[0] - H, c[1] - H), NP, NP, fill=False, lw=0.6, color='0.4'))
    ax.text(c[0], c[1] + H + 120, lab, ha='center', va='bottom', fontsize=6.5)


def finish(ax, C, title):
    xs = np.array([c[0] for c in C.values()]); ys = np.array([c[1] for c in C.values()])
    ax.set_xlim(xs.min() - H - 600, xs.max() + H + 600); ax.set_ylim(ys.min() - H - 600, ys.max() + H + 900)
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=8.5)
    ax.set_xlabel('each SCA in its own detector pixels (x right, y up), WFI physical layout; no sky / V2V3 rotation', fontsize=7.5)


def gauge(P_, V_):
    A = np.c_[np.ones(len(P_)), P_]
    return V_ - A @ np.linalg.lstsq(A, V_, rcond=None)[0]


def to_det(d, x, y, Vf):
    """focal-plane vectors (mas) -> detector-frame vectors (mas along the SCA pixel axes): J^-1 V x local scale."""
    Jm = RW.jpix_rows(np.full(len(x), d), x, y); s = np.sqrt(np.abs(np.linalg.det(Jm)))
    return np.linalg.solve(Jm, Vf[:, :, None])[:, :, 0] * s[:, None]


def models(tag, old, filters, od):
    cam = json.load(open(RUN / 'out' / f'{tag}.json')); T = np.asarray(cam['theta'])
    tb = {b: T[s0:s0 + n].tolist() for b, s0, n in cam['blocks'] if b not in ('aff', 'aff2', 'scaoff', 'scalin')}
    cal = json.load(open(OLDDIR / f'roman_rough_cal_{old}.json')); C = layout()
    g = np.linspace(100, 3988, 9); xx, yy = np.meshgrid(g, g); xx, yy = xx.ravel(), yy.ravel(); n = len(xx)
    for f in filters:
        fi = RW.FILTERS.index(f); P_, VO, VN, L_ = [], [], [], []
        for d in range(1, 19):
            o = old_dpix(cal, d, f, xx, yy, np.full(n, MAG))
            if o is None: continue
            nw = jsolve.camera_dpix(cam['cfg'], tb, xx, yy, np.full(n, d - 1), np.full(n, fi), np.zeros(n), np.zeros(n), np.full(n, MAG),
                                    np.full(n, np.nan), np.zeros(n, bool))
            Jm = RW.jpix_rows(np.full(n, d), xx, yy) * 1000.0
            P_.append(RW.focal(d, xx, yy)); VO.append(np.einsum('nij,nj->ni', Jm, o)); VN.append(np.einsum('nij,nj->ni', Jm, nw)); L_ += [d] * n
        P_, L_ = np.vstack(P_), np.array(L_)
        VO, VN = gauge(P_, np.vstack(VO)), gauge(P_, np.vstack(VN)); VD = gauge(P_, VN - VO)       # aff gauge in the focal plane
        DO, DN, DD = (np.vstack([to_det(d, xx, yy, V[L_ == d]) for d in np.unique(L_)]) for V in (VO, VN, VD))
        for sca6p in (False, True):
            out = od / f'detframe_models_{tag}_vs_{old}_{f}{"_sca6p" if sca6p else ""}.png'
            if out.exists(): print(f'{out} exists; skipped'); continue
            Q = [D.copy() for D in (DO, DN, DD)]
            if sca6p:
                Pd = np.c_[np.tile(xx, len(np.unique(L_))), np.tile(yy, len(np.unique(L_)))]
                for q in Q:
                    for d in np.unique(L_):
                        m = L_ == d; q[m] = gauge(Pd[m], q[m])
            sAB = np.percentile(np.hypot(*np.r_[Q[0], Q[1]].T), 90) / 400.0; sC = np.percentile(np.hypot(*Q[2].T), 90) / 400.0
            rem = 'focal-plane-wide 6p AND a 6p per SCA removed' if sca6p else 'focal-plane-wide 6p removed (aff gauge)'
            common = f'{f}, mag {MAG:g}, pixel phase 0, no colour, no e1, no per-exposure 6p, magb none'
            fig, axs = plt.subplots(1, 3, figsize=(24, 8))
            for ax, q, sc, ttl in ((axs[0], Q[0], sAB, f'A  OLD {old} (poly + LUT + capacity)\n{common}\n{rem}; SAME scale as B: 400 px arrow = {sAB * 400:.1f} mas'),
                                   (axs[1], Q[1], sAB, f'B  NEW {tag} (cam + fdel + ph + mag(u,v))\n{common}\n{rem}; SAME scale as A: 400 px arrow = {sAB * 400:.1f} mas'),
                                   (axs[2], Q[2], sC, f'C  NEW - OLD\n{common}\n{rem}; OWN scale: 400 px arrow = {sC * 400:.1f} mas')):
                for d in np.unique(L_):
                    m = L_ == d; c = C[d]
                    frame(ax, C, d, f'WFI{d:02d}  rms {np.sqrt(np.mean(np.sum(q[m] ** 2, 1) / 2)):.1f} mas')
                    ax.quiver(c[0] - H + xx, c[1] - H + yy, q[m, 0], q[m, 1], angles='xy', scale_units='xy', scale=sc, width=0.0018)
                finish(ax, C, ttl)
            fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig); print(out)


FLOOR_PX = None


def ladder_residuals(P, fixed, vmodel, cfg):
    """per-row TEST residuals with the full per-exposure ladder (same algebra as j09b_gates.evaluate): Roman-only = leverage-corrected
    residuals with own keys; Gaia = 5-fold held-out residuals.  Returns res (n, 2) r-space mas, cls array ('self' / 'gaia' / '')."""
    import j09b_gates as G
    c = dict(cfg); c['terms'] = ['aff', 'scaoff', 'scalin']
    des = jsolve.Design(c, len(P['E']), RW.N_SCA, RW.FILTERS, False); wp = des.prior()
    n = len(P['r']); g = P['D']['is_gaia']; use0 = np.isfinite(vmodel) & np.isfinite(fixed).all(1)
    Wm = np.zeros((n, 2, 2)); Wm[:, 0, 0] = Wm[:, 1, 1] = 1.0 / np.where(np.isfinite(vmodel), vmodel, 1e9)
    if FLOOR_PX is not None:                       # 12-10 fixed-floor rule: ladder weights = Cd + M f^2 M^T for every model
        M = P['D']['M']; Wm = np.linalg.inv(P['Cd'] + FLOOR_PX ** 2 * np.einsum('nij,nkj->nik', M, M))
    r = P['r'] - fixed; fold = np.array([zlib.crc32(str(k).encode()) % G.NF for k in P['keys']])[P['kidx']]
    res = np.full((n, 2), np.nan); cls = np.full(n, '', dtype=object)
    for fo in ['all'] + list(range(G.NF)):
        use = use0 & ((~g) | (fold != fo)) if fo != 'all' else use0.copy()
        sol = jsolve.solve(dict(D=P['D'], design=des), r, Wm, P['Jt'], P['kidx'], P['Pk'], wp, use, KZ=P['KZ'], gkey_fn=P['gkey_fn'], log=lambda *a: None)
        pred = jsolve.predict(des, P['D'], sol['theta'])
        if fo == 'all':
            cc = np.sqrt(np.clip(1 - sol['lev'] / 2, 0.05, 1)); m = use0 & ~g & np.isfinite(sol['lev'])
            res[m] = ((r - pred - sol['dl']) / cc[:, None])[m]; cls[m] = 'self'
        else:
            te = use0 & g & (fold == fo); res[te] = (r - pred)[te]; cls[te] = 'gaia'
    return res, cls


def resid(tag, old, filters, sets, od):
    import jprep, j09b_gates as G
    cam = json.load(open(RUN / 'out' / f'{tag}.json'))
    P = jprep.load(sets, ['TEST'], cell_target=None, log=log)
    vp = (P['Cd'][:, 0, 0] + P['Cd'][:, 1, 1]) / 2
    EM = G.errmodel(pd.read_parquet(RUN / 'out' / f'{tag}_rows.parquet'))
    vn = G.model_var(EM, P['X'].det.to_numpy(), P['filt'], P['X'].mag.to_numpy(), vp)
    op, ok, k, fl, _ = G.old_pred(P, old); vo = np.where(ok, k ** 2 * vp + fl ** 2, np.nan)
    e1 = P['e1fix']
    runs = {'a': (e1, vn, 'UNCORRECTED camera: per-exposure ladder + reference-file e1 only (no cam / fdel / ph / mag)'),
            'b': (np.where(ok[:, None], op, np.nan), vo, f'OLD {old} (+ its error model)'),
            'c': (G.camera_pred(cam, P) + e1, vn, f'NEW {tag} (+ reference-file e1; magb none)')}
    R = {}
    for key, (fx, vm, lab) in runs.items():
        R[key] = ladder_residuals(P, fx, vm, cam['cfg']); log(f'ladder residuals {key}: {lab}')
    D = P['D']; det = D['sca'] + 1; x, y = D['x'], D['y']; mag = D['mag']; filt = P['filt']
    Minv = np.linalg.inv(D['M']); s = np.sqrt(np.abs(np.linalg.det(D['M'])))                 # r-space mas -> detector frame mas
    C = layout(); edges = np.linspace(0, NP, NB + 1); cen = (edges[:-1] + edges[1:]) / 2
    for f in filters:
        for cls, sel_lab, msel in (('self', 'Roman-only TEST stars, mag 19-22 (own keys, leverage-corrected)', (mag >= 19) & (mag < 22)),
                                   ('gaia', 'Gaia held-out TEST stars (5 folds; predicted from the d4k prior), all mags', np.ones(len(mag), bool))):
            out = od / f'detframe_resid_{tag}_{cls}_{f}{"_ff" if FLOOR_PX is not None else ""}.png'
            if out.exists(): print(f'{out} exists; skipped'); continue
            maps = {}
            for key in 'abc':
                res, cl = R[key]; m = (filt == f) & (cl == cls) & msel & np.isfinite(res).all(1)
                rd = np.einsum('nij,nj->ni', Minv[m], res[m]) * s[m, None]
                ix = np.clip(np.digitize(x[m], edges) - 1, 0, NB - 1); iy = np.clip(np.digitize(y[m], edges) - 1, 0, NB - 1)
                df = pd.DataFrame(dict(d=det[m], ix=ix, iy=iy, rx=rd[:, 0], ry=rd[:, 1]))
                maps[key] = df.groupby(['d', 'ix', 'iy']).agg(n=('rx', 'size'), mx=('rx', 'mean'), my=('ry', 'mean')).reset_index()
            allv = np.concatenate([np.hypot(M_.mx, M_.my)[M_.n >= 10] for M_ in maps.values()])
            if not len(allv):
                print(f'{f} {cls}: no cells'); continue
            sc = np.percentile(allv, 90) / 400.0
            fig = plt.figure(figsize=(30, 9.5)); gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.55])
            tab = {}
            for j, key in enumerate('abc'):
                ax = fig.add_subplot(gs[0, j]); M_ = maps[key]
                for d in range(1, 19):
                    h = M_[M_.d == d]; c = C[d]; good = h[h.n >= 10]
                    rms = float(np.sqrt(np.mean((good.mx ** 2 + good.my ** 2) / 2))) if len(good) else np.nan
                    ntot = int(h.n.sum()); tab.setdefault(d, {})[key] = (rms, ntot)
                    frame(ax, C, d, f'WFI{d:02d}  rms {rms:.2f} mas  n {ntot}')
                    for _, row in h[h.n < 10].iterrows():
                        ax.add_patch(Rectangle((c[0] - H + edges[int(row.ix)], c[1] - H + edges[int(row.iy)]), NP / NB, NP / NB, color='0.85', lw=0))
                    ax.quiver(c[0] - H + cen[good.ix.astype(int)], c[1] - H + cen[good.iy.astype(int)], good.mx, good.my,
                              angles='xy', scale_units='xy', scale=sc, width=0.0022)
                finish(ax, C, f'({key}) {runs[key][2]}\nmean residual (data - model) per 8x8 cell, detector frame; ONE scale for a-c: 400 px arrow = {sc * 400:.2f} mas\n'
                              f'per SCA: rms of cell means (n >= 10 cells) and n detections; grey = cell n < 10')
            ax = fig.add_subplot(gs[0, 3]); ax.axis('off')
            lines = ['SCA    n      rms(a)  rms(b)  rms(c)  [mas]', '-' * 44]
            for d in range(1, 19):
                if d not in tab: continue
                lines.append(f'WFI{d:02d} {tab[d]["c"][1]:6d}  ' + '  '.join(f'{tab[d][k_][0]:6.2f}' for k_ in 'abc'))
            ax.text(0, 1, '\n'.join(lines), family='monospace', fontsize=9, va='top')
            ax.set_title(f'(d) per-SCA rms of cell-mean residual vectors\n(a) uncorrected  (b) OLD  (c) NEW; never pooled', fontsize=9)
            fig.suptitle(f'{f}: HELD-OUT residual-vector maps' + (f' [ladder weights Cd + ({FLOOR_PX} px)^2, all models]' if FLOOR_PX is not None else ' [ladder weights: each model error model]') + ', M13 TEST ({",".join(sets)}), full per-exposure ladder aff+scaoff+scalin; {sel_lab}', fontsize=11)
            fig.tight_layout(); fig.savefig(out, dpi=100); plt.close(fig); print(out)
            pd.DataFrame([dict(det=d, **{f'rms_{k_}': tab[d][k_][0] for k_ in 'abc'}, n=tab[d]['c'][1]) for d in tab]).to_csv(
                od / f'detframe_resid_{tag}_{cls}_{f}{"_ff" if FLOOR_PX is not None else ""}.csv', index=False)


def main():
    global FLOOR_PX
    A = sys.argv; mode, tag = A[1], A[2]; FLOOR_PX = float(arg(A, '--floor_px')) if '--floor_px' in A else None; old = arg(A, '--old', 'v0_1208g_cap'); filters = arg(A, '--filters', 'F146,F087').split(',')
    od = RUN / 'figs'; od.mkdir(exist_ok=True)
    if mode == 'models':
        models(tag, old, filters, od)
    elif mode == 'resid':
        resid(tag, old, filters, arg(A, '--test_sets', 'L').split(','), od)
    else:
        raise SystemExit('mode: models | resid')


if __name__ == '__main__':
    main()
