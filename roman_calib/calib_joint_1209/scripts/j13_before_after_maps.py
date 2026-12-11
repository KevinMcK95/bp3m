"""j13 (calib_joint_1209, 12-10 user request): before-vs-after Roman WFI detector distortion maps, read-only.

usage: j13_before_after_maps.py <new camera tag (out/<tag>.json)> [--filters F146,F087] [--gates <gtag>] [--old v0_1208g_cap] [--sca6p]
   --sca6p: additionally remove a 6p per SCA from every panel (files *_sca6p.png)

1. figs/beforeafter_<tag>_vs_<old>_<F>.png, one per filter, three panels in the focal plane (convention of j12 <tag>_camera_map):
   A OLD camera (roman_rough_cal_<old>.json: polynomial + LUT + capacity terms, apply_roman_rough_cal formulas as in j09_gates.old_pred),
   B NEW camera (jsolve.camera_dpix with the CAL theta; exposure blocks excluded), C = NEW - OLD.
   Both at Roman mag 19, pixel phase 0, no colour (neither model has a colour term in use), non-BAM-0009 detection (no e1), without any
   per-exposure 6p, no magb.  Grid 9x9 per SCA at true baseline focal-plane positions; one focal-plane-wide 6p removed per panel (aff
   gauge).  A and B share one arrow scale; C has its own (stated in its title).  Each SCA labelled with its rms (mas, per axis).
2. figs/resid_<gtag>_old_vs_new_<F>.png: TEST residual RSD per SCA x magnitude bin from gates/<gtag>_cells.csv, old vs new (full
   ladder aff,scaoff,scalin on both), NEW - OLD; rows Roman-only and Gaia (held-out) separately; detectors never pooled.
Never overwrites."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jsolve_v2 as jsolve, roman_wfi as RW

RUN = Path(__file__).resolve().parent.parent
OLDDIR = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_dev/LMC_Q_dr4_xmatch_1208/product')
MAG = 19.0


def arg(A, k, d=None):
    return A[A.index(k) + 1] if k in A else d


def old_dpix(cal, d, f, x, y, mag):
    """v0_1208g_cap pixel correction (dx, dy) for one SCA x filter; same formulas as j09_gates.old_pred (apply_roman_rough_cal)."""
    dx = np.zeros(len(x)); dy = np.zeros(len(x))
    u, v = (x - 2043.5) / 2044.0, (y - 2043.5) / 2044.0
    g = cal['gdc'].get(f'WFI{d:02d}', {}).get(f)
    if g is None:
        return None
    for (i, j), a, b in zip([tuple(t) for t in g['terms']], g['cx'], g['cy']):
        dx += a * u ** i * v ** j; dy += b * u ** i * v ** j
    if g.get('lut_grid'):
        G_ = int(g['lut_grid']); e_ = np.linspace(-0.5, 4087.5, G_ + 1)
        ix = np.clip(np.digitize(x, e_) - 1, 0, G_ - 1); iy = np.clip(np.digitize(y, e_) - 1, 0, G_ - 1)
        dx += np.asarray(g['lut_dx'])[ix, iy]; dy += np.asarray(g['lut_dy'])[ix, iy]
    cap = cal.get('capacity', {}).get(f'WFI{d:02d}')
    if cap and cap.get('kind'):
        co = cap['coef'][f]
        for ax_, ph, which in (('x', x - np.round(x), 0), ('y', y - np.round(y), 1)):
            Fs = [np.sin(2 * np.pi * ph), np.cos(2 * np.pi * ph), np.sin(4 * np.pi * ph), np.cos(4 * np.pi * ph)]
            if cap['kind'] >= 2:
                h = np.clip(cap['mag_hinge'] - mag, 0.0, cap.get('h_max', 3.5)); Fs += [h, h * h]
            corr = np.nan_to_num(np.c_[tuple(Fs)] @ np.asarray(co[ax_]))
            if which == 0: dx += corr
            else: dy += corr
        if cap.get('lut_grid'):
            G2 = int(cap['lut_grid']); e2 = np.linspace(-0.5, 4087.5, G2 + 1)
            ix = np.clip(np.digitize(x, e2) - 1, 0, G2 - 1); iy = np.clip(np.digitize(y, e2) - 1, 0, G2 - 1)
            dx += np.asarray(cap['lut_dx'])[ix, iy]; dy += np.asarray(cap['lut_dy'])[ix, iy]
    return np.c_[dx, dy]


def gauge(P_, V_):
    A = np.c_[np.ones(len(P_)), P_]
    return V_ - A @ np.linalg.lstsq(A, V_, rcond=None)[0]


def panel(ax, P_, V_, L_, sc, title):
    ax.quiver(P_[:, 0], P_[:, 1], V_[:, 0], V_[:, 1], angles='xy', scale_units='xy', scale=sc, width=0.002)
    for d in np.unique(L_):
        m = L_ == d; c = P_[m].mean(0)
        ax.text(c[0], c[1] + 230, f'WFI{d:02d}', ha='center', fontsize=7)
        ax.text(c[0], c[1] - 260, f'rms {np.sqrt(np.mean(np.sum(V_[m] ** 2, 1) / 2)):.1f} mas', ha='center', fontsize=6, color='C3')
    ax.set_title(title, fontsize=8.5); ax.set_xlabel('focal plane fx [arcsec]'); ax.set_ylabel('fy [arcsec]'); ax.set_aspect('equal')


def maps(tag, old, filters, od, sca6p=False):
    cam = json.load(open(RUN / 'out' / f'{tag}.json')); T = np.asarray(cam['theta'])
    tb = {b: T[s0:s0 + n].tolist() for b, s0, n in cam['blocks'] if b not in ('aff', 'aff2', 'scaoff', 'scalin')}
    cal = json.load(open(OLDDIR / f'roman_rough_cal_{old}.json'))
    has_magb = 'magb' in cam['cfg']['terms']
    g = np.linspace(100, 3988, 9); xx, yy = np.meshgrid(g, g); xx, yy = xx.ravel(), yy.ravel(); n = len(xx)
    for f in filters:
        out = od / f'beforeafter_{tag}_vs_{old}_{f}{"_sca6p" if sca6p else ""}.png'
        if out.exists():
            print(f'{out} exists; skipped'); continue
        fi = RW.FILTERS.index(f); P_, VO, VN, L_, miss = [], [], [], [], []
        for d in range(1, 19):
            o = old_dpix(cal, d, f, xx, yy, np.full(n, MAG))
            if o is None:
                miss.append(d); continue
            nw = jsolve.camera_dpix(cam['cfg'], tb, xx, yy, np.full(n, d - 1), np.full(n, fi), np.zeros(n), np.zeros(n), np.full(n, MAG),
                                    np.full(n, np.nan), np.zeros(n, bool))
            J = RW.jpix_rows(np.full(n, d), xx, yy) * 1000.0                      # mas per px in the focal plane
            P_.append(RW.focal(d, xx, yy)); VO.append(np.einsum('nij,nj->ni', J, o)); VN.append(np.einsum('nij,nj->ni', J, nw)); L_ += [d] * n
        P_, L_ = np.vstack(P_), np.array(L_)
        VO, VN = gauge(P_, np.vstack(VO)), gauge(P_, np.vstack(VN)); VD = gauge(P_, VN - VO)
        if sca6p:                                                              # also remove a 6p PER SCA from every panel
            for d in np.unique(L_):
                m = L_ == d; VO[m] = gauge(P_[m], VO[m]); VN[m] = gauge(P_[m], VN[m]); VD[m] = gauge(P_[m], VD[m])
        sAB = np.percentile(np.hypot(*np.r_[VO, VN].T), 90) / 150.0; sC = np.percentile(np.hypot(*VD.T), 90) / 150.0
        common = f'{f}, mag {MAG:g}, pixel phase 0, no colour, no e1 (non-BAM-0009), no per-exposure 6p'
        rem = 'focal-plane-wide 6p AND a 6p per SCA removed' if sca6p else 'focal-plane-wide 6p removed'
        fig, axs = plt.subplots(1, 3, figsize=(22, 7.2))
        panel(axs[0], P_, VO, L_, sAB, f'A  OLD {old} camera (poly + LUT + capacity phase/hinge terms)\n{common}; magb: none (old hinge = 0 at mag 19)\n'
                                          f'{rem}; SAME scale as B: 150 arcsec arrow = {sAB * 150:.1f} mas')
        panel(axs[1], P_, VN, L_, sAB, f'B  NEW {tag} camera (cam + fdel + ph + mag(u,v)' + (' + magb' if has_magb else '') + ')\n'
                                          f'{common}; magb: {"included" if has_magb else "none"}\n'
                                          f'{rem}; SAME scale as A: 150 arcsec arrow = {sAB * 150:.1f} mas')
        panel(axs[2], P_, VD, L_, sC, f'C  NEW - OLD ({f}, mag {MAG:g})\n{rem} (of the difference)\n'
                                        f'OWN scale: 150 arcsec arrow = {sC * 150:.1f} mas')
        if miss:
            fig.text(0.5, 0.01, f'old calibration has no {f} model for WFI' + ','.join(f'{d:02d}' for d in miss) + ' (not drawn)', ha='center', fontsize=8)
        fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig); print(out)


def resid(gtag, filters, od):
    C = pd.read_csv(RUN / 'gates' / f'{gtag}_cells.csv'); C['rsd'] = np.hypot(C.rsd_x, C.rsd_y) / np.sqrt(2)
    mn = [m for m in C.model.unique() if m.startswith('new[') and 'scalin' in m][0]
    mo = [m for m in C.model.unique() if m.startswith('old_')][0]
    for f in filters:
        out = od / f'resid_{gtag}_old_vs_new_{f}.png'
        if out.exists():
            print(f'{out} exists; skipped'); continue
        h = C[C.filt == f]
        if h.empty:
            print(f'{gtag}: no {f} cells'); continue
        mb = np.arange(h.mbin.min(), h.mbin.max() + 1); dets = np.arange(1, 19)
        fig, ax = plt.subplots(2, 3, figsize=(17, 11), squeeze=False)
        for i, cls in enumerate(('self', 'gaia')):
            G = {}
            for m in (mo, mn):
                hh = h[(h.cls == cls) & (h.model == m)]
                G[m] = hh.pivot_table(index='det', columns='mbin', values='rsd', aggfunc='mean').reindex(index=dets, columns=mb)
            N = h[(h.cls == cls) & (h.model == mn)].pivot_table(index='det', columns='mbin', values='n', aggfunc='sum').reindex(index=dets, columns=mb)
            vmax = np.nanpercentile(np.r_[G[mo].values.ravel(), G[mn].values.ravel()], 98) if np.isfinite(G[mn].values).any() else 1
            D = G[mn] - G[mo]; dl = np.nanmax(np.abs(D.values)) if np.isfinite(D.values).any() else 1
            for j, (Z, lab, cm, lim) in enumerate(((G[mo], f'OLD {mo}', 'viridis', (0, vmax)), (G[mn], f'NEW {mn}', 'viridis', (0, vmax)),
                                                    (D, 'NEW - OLD (negative = new better)', 'RdBu_r', (-dl, dl)))):
                a = ax[i, j]
                im = a.imshow(Z.values, origin='lower', aspect='auto', cmap=cm, vmin=lim[0], vmax=lim[1],
                              extent=(mb[0] - 0.5, mb[-1] + 0.5, 0.5, 18.5))
                for (r, c), val in np.ndenumerate(Z.values):
                    if np.isfinite(val): a.text(mb[c], dets[r], f'{val:.1f}', ha='center', va='center', fontsize=6)
                plt.colorbar(im, ax=a, label='RSD per axis [mas]' if j < 2 else 'delta RSD [mas]')
                a.set_title(f'{"Roman-only (own keys)" if cls == "self" else "Gaia (held-out folds)"}: {lab}', fontsize=9)
                a.set_xlabel('Roman mag bin (AB)'); a.set_ylabel('SCA (WFI)'); a.set_yticks(dets)
        fig.suptitle(f'{gtag}: TEST residual RSD per SCA x magnitude bin, {f}; cells n >= 10; per-exposure ladder aff,scaoff,scalin on both', fontsize=11)
        fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig); print(out)


def main():
    A = sys.argv; tag = A[1]; old = arg(A, '--old', 'v0_1208g_cap')
    filters = arg(A, '--filters', 'F146,F087').split(',')
    od = RUN / 'figs'; od.mkdir(exist_ok=True)
    maps(tag, old, filters, od, sca6p='--sca6p' in A)
    if '--gates' in A:
        resid(arg(A, '--gates'), filters, od)


if __name__ == '__main__':
    main()
