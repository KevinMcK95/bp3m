"""j22 (12-11, DIAGNOSTIC ONLY; no refit, no product): e1ref double-counting test on L TEST for camera <tag> (full_1211).
BAM 0009 (M13 E1) rows only exist in L (M, Qv, P are all BAM 0012, so every variant equals 'new' there by construction).
Models (fixed corrections in r-space; per-exposure ladder aff+scaoff+scalin refit per model with fixed 0.01 px floor weights, Gaia 5-fold held out):
  BEFORE   e1fix only (baseline + reference-file e1ref on BAM 0009 rows)
  new      camera (cam, fdel, ph, mag, coll, colg, fitted e1 residual block) + e1fix           [= gates gfull_1211_L]
  A        new - M @ nonsix(e1ref) on BAM 0009 rows, nonsix = e1ref minus its per-SCA 6p (least squares on a 33x33 pixel grid)
  B        BAM 0009 rows: e1fix only (their own reference file, no camera); other rows: new
  Bplus    BAM 0009 rows: e1fix + non-geometric camera terms (ph, mag, coll, colg; no cam / fdel / e1 block); other rows: new
  OLD      v0_1208g_cap (as gates j09f, without e1ref)
  OLDe1    v0_1208g_cap + e1fix (as maps j17d)
Cells: set label L_E1 (BAM 0009) / L_E2 (BAM 0012) x det x filt x mag bin; same cell statistics as j09f.
Map: E1 Gaia held-out cell means, detector frame, BEFORE / MODEL(new) / e1ref non-6p / AFTER-A, one scale.
usage: j22_e1_variants.py <out tag> <camera tag> [--cell_target 2000] [--bright_cut gates/bright_cut_1211.json]
Writes gates/<out>_cells.csv, gates/<out>_rows.parquet, figs/<out>_<F>.png; never overwrites."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jsolve_v3 as jsolve, roman_wfi as RW, jprep_v3 as jprep
import j09f_gates as G
from j17d_bma import gaia_heldout
from j15_detframe import layout, frame, finish, NP, H
from j08f_build import arg, log

RUN = Path(__file__).resolve().parent.parent
LAD = ['aff', 'scaoff', 'scalin']


def e1_sixp_parts(det, x, y):
    """per SCA: e1ref (px) = sixp + nonsix; sixp = least-squares (1, x, y) per axis on a 33 x 33 grid over the SCA."""
    g = np.linspace(4, 4083, 33); gx, gy = [a.ravel() for a in np.meshgrid(g, g)]
    nonsix = np.zeros((len(det), 2)); coef = {}
    for d in np.unique(det):
        V = RW.e1ref_dpix(np.full(len(gx), d), gx, gy); A = np.c_[np.ones(len(gx)), (gx - 2043.5) / 2044, (gy - 2043.5) / 2044]
        c = np.linalg.lstsq(A, V, rcond=None)[0]; coef[int(d)] = c
        m = det == d; Ar = np.c_[np.ones(m.sum()), (x[m] - 2043.5) / 2044, (y[m] - 2043.5) / 2044]
        nonsix[m] = RW.e1ref_dpix(det[m], x[m], y[m]) - Ar @ c
    return nonsix, coef


def main():
    A = sys.argv; out, ctag = A[1], A[2]
    G.FLOOR_PX = 0.01
    if (RUN / 'gates' / f'{out}_cells.csv').exists(): raise SystemExit('exists')
    cam = json.load(open(RUN / 'out' / f'{ctag}.json'))
    BC = json.load(open(arg(A, '--bright_cut')))['adopted'] if '--bright_cut' in A else None
    P = jprep.load(['L'], ['TEST'], cell_target=int(arg(A, '--cell_target', 2000)), log=log, bright_cut=BC)
    D = P['D']; e1 = D['is_e1']; M = D['M']; det = D['sca'] + 1
    P['X'] = P['X'].copy(); P['X']['set'] = np.where(e1, 'L_E1', 'L_E2')
    log(f'L TEST rows {len(e1):,}; BAM 0009 (E1) {int(e1.sum()):,}; Gaia {int(D["is_gaia"].sum()):,}')
    ns_px = np.zeros((len(e1), 2)); ns, coef = e1_sixp_parts(det[e1], D['x'][e1], D['y'][e1]); ns_px[e1] = ns
    ns_r = np.einsum('nij,nj->ni', M, ns_px)
    log('e1ref per-SCA rms (mas, det-frame approx): total vs non-6p on E1 rows: ' + ', '.join(
        f'WFI{d:02d} {np.sqrt(np.mean(np.sum(P["e1fix"][e1 & (det == d)] ** 2, 1) / 2)):.1f}/{np.sqrt(np.mean(np.sum(ns_r[e1 & (det == d)] ** 2, 1) / 2)):.2f}'
        for d in np.unique(det[e1])))
    camp = G.camera_pred(cam, P)
    cng = dict(cam); cng['cfg'] = dict(cam['cfg']); cng['cfg']['terms'] = [t for t in cam['cfg']['terms'] if t in ('ph', 'mag', 'coll', 'colg')]
    camng = G.camera_pred(cng, P)
    e1f = P['e1fix']; E = e1[:, None]
    fixes = dict(BEFORE=e1f, new=camp + e1f, A=camp + e1f - ns_r, B=np.where(E, e1f, camp + e1f), Bplus=np.where(E, e1f + camng, camp + e1f))
    R = pd.read_parquet(RUN / 'out' / f'{ctag}_rows.parquet'); EM = G.errmodel(R); del R
    vp = (P['Cd'][:, 0, 0] + P['Cd'][:, 1, 1]) / 2
    vmod = G.model_var(EM, P['X'].det.to_numpy(), P['filt'], P['X'].mag.to_numpy(), vp)
    cells = []
    for k, fx in fixes.items():
        G.evaluate(P, fx, LAD, vmod, k, cells, cam['cfg']); log(f'gated {k}')
    op, ok, kk, fl, _ = G.old_pred(P, 'v0_1208g_cap'); vo = np.where(ok, kk ** 2 * vp + fl ** 2, np.nan)
    G.evaluate(P, np.where(ok[:, None], op, np.nan), LAD, vo, 'OLD', cells, cam['cfg']); log('gated OLD')
    G.evaluate(P, np.where(ok[:, None], op + e1f, np.nan), LAD, vo, 'OLDe1', cells, cam['cfg']); log('gated OLDe1')
    pd.DataFrame(cells).to_csv(RUN / 'gates' / f'{out}_cells.csv', index=False)
    # map: E1 Gaia held-out residuals (same full ladder), detector frame
    Rh = {k: gaia_heldout(P, fixes[k], cam['cfg'], 0.01, LAD) for k in ('BEFORE', 'new', 'A')}
    g = D['is_gaia'] & e1 & np.isfinite(Rh['BEFORE']).all(1)
    Minv = np.linalg.inv(M[g]); s = np.sqrt(np.abs(np.linalg.det(M[g])))
    dt = lambda V: np.einsum('nij,nj->ni', Minv, V[g]) * s[:, None]
    B_, N_, A_, S_ = dt(Rh['BEFORE']), dt(Rh['new']), dt(Rh['A']), dt(ns_r)
    T = pd.DataFrame(dict(key=P['X'].key.to_numpy()[g], expkey=P['X'].expkey.to_numpy()[g], det=det[g], filt=P['filt'][g], x=D['x'][g], y=D['y'][g],
                          mag=D['mag'][g], bx=B_[:, 0], by=B_[:, 1], nx=N_[:, 0], ny=N_[:, 1], ax=A_[:, 0], ay=A_[:, 1], sx=S_[:, 0], sy=S_[:, 1]))
    T['mx'] = T.bx - T.nx; T['my'] = T.by - T.ny
    T.to_parquet(RUN / 'gates' / f'{out}_rows.parquet', index=False)
    C = layout()
    panels = [('B', 'bx', 'by', '1  BEFORE: baseline + reference-file e1ref only (no camera)'),
              ('M', 'mx', 'my', f'2  MODEL(new): {ctag} correction net of the ladder refit (= BEFORE - AFTER-new)'),
              ('S', 'sx', 'sy', '3  e1ref non-6p: reference-file e1ref (BAM 0009 - 0012) minus its per-SCA 6p'),
              ('A', 'ax', 'ay', '4  AFTER-A: new minus e1ref non-6p on BAM 0009 rows')]
    for f in ('F146', 'F087'):
        h = T[(T.filt == f) & T.mag.between(16, 21)]
        if not len(h): continue
        cl = {}
        for k, cx, cy, _ in panels:
            parts = []
            for d, hd in h.groupby('det'):
                e = np.linspace(0, NP, 5); ix = np.clip(np.digitize(hd.x, e) - 1, 0, 3); iy = np.clip(np.digitize(hd.y, e) - 1, 0, 3)
                q = pd.DataFrame(dict(d=d, ix=ix, iy=iy, vx=hd[cx].to_numpy(), vy=hd[cy].to_numpy()))
                parts.append(q.groupby(['d', 'ix', 'iy']).agg(n=('vx', 'size'), mx=('vx', 'mean'), my=('vy', 'mean'), sx=('vx', 'var'), sy=('vy', 'var')).reset_index())
            cl[k] = pd.concat(parts)
        sc = np.percentile(np.concatenate([np.hypot(c.mx, c.my)[c.n >= 10] for c in cl.values()]), 90) / 400.0
        fig = plt.figure(figsize=(40, 9.5)); gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1, 0.62]); tab = {}
        for j, (k, _, _, ttl) in enumerate(panels):
            ax = fig.add_subplot(gs[0, j]); M_ = cl[k]; e = np.linspace(0, NP, 5); cen = (e[:-1] + e[1:]) / 2
            for d in range(1, 19):
                hh = M_[M_.d == d]; c = C[d]; good = hh[hh.n >= 10]
                rms = float(np.sqrt(np.mean((good.mx ** 2 + good.my ** 2) / 2))) if len(good) else np.nan
                tab.setdefault(d, dict(n=int(hh.n.sum())))[k] = rms
                if k == 'A': tab[d]['noise'] = float(np.sqrt(np.mean((good.sx + good.sy) / 2 / good.n))) if len(good) else np.nan
                frame(ax, C, d, f'WFI{d:02d}  rms {rms:.2f}  n {int(hh.n.sum())}')
                for _, row in hh[hh.n < 10].iterrows():
                    ax.add_patch(Rectangle((c[0] - H + e[int(row.ix)], c[1] - H + e[int(row.iy)]), NP / 4, NP / 4, color='0.85', lw=0))
                ax.quiver(c[0] - H + cen[good.ix.astype(int)], c[1] - H + cen[good.iy.astype(int)], good.mx, good.my,
                          angles='xy', scale_units='xy', scale=sc, width=0.0022)
            finish(ax, C, f'{ttl}\nL TEST M13 E1 (BAM 0009), Gaia held-out (5 folds), mag 16-21, ladder aff+scaoff+scalin, 4x4 cell means, detector frame\n'
                          f'ONE scale for 1-4: 400 px arrow = {sc * 400:.2f} mas; per SCA rms of cell means [mas] (cells n >= 10); grey = n < 10')
        ax = fig.add_subplot(gs[0, 4]); ax.axis('off')
        lines = ['SCA     n  BEFORE MODEL e1ns  AFTER-A noise', '-' * 46]
        for d in sorted(tab):
            t = tab[d]; lines.append(f'WFI{d:02d} {t["n"]:5d}  ' + ' '.join(f'{t[k]:6.2f}' for k in 'BMSA') + f' {t.get("noise", np.nan):5.2f}')
        ax.text(0, 1, '\n'.join(lines), family='monospace', fontsize=9, va='top')
        ax.set_title(f'{f}: DIAGNOSTIC (no refit). Hypothesis: MODEL(new) ~ e1ref non-6p on E1\n(double counting) -> AFTER-A ~ BEFORE', fontsize=9)
        o = RUN / 'figs' / f'{out}_{f}.png'
        if o.exists(): raise SystemExit(f'{o} exists')
        fig.tight_layout(); fig.savefig(o, dpi=90); plt.close(fig); log(f'wrote {o}')


if __name__ == '__main__':
    main()
