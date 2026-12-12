"""j17i (12-12, v3_1211d): j17h with the jerr_v4 (/6) error model.  j17g (12-11): j17f with j09i_gates and jerr_v3 (continuous k(m)).  j17f (12-11): j17e + --errmodel (jerr k^2 raw + floor model) as the ladder weights of every panel; output names carry the camera tag.  j17e (12-11): j17d + jprep_v4: the camera's own cfg.e1_mode (v3_1211b: e1ref per-SCA 6p only) for BEFORE, AFTER and OLD (OLD + the same e1 term).  j17d (12-11): j17c + jprep_v3 --bright_cut (same rows as the fit / gates).  j17c (12-10): j17b with jsolve_v3 / jprep_v2 (set Qv, colour blocks) and --old_note (e.g. OLD trained on all of Q -> IN-SAMPLE on Qv TEST),
written into the panel-4 title and the per-SCA table.  j17b: j17 with --ladder <terms> (e.g. aff,scaoff,scalin = per-exposure 6p AND per-(exposure, SCA) 6p removed in every panel,
so chip placement does not dominate BEFORE); outputs carry the suffix _lad-<terms>.  j17 text:
j17 (calib_joint_1209, 12-10 user request A): BEFORE / MODEL / AFTER camera maps against GAIA, in the INTERNAL DETECTOR FRAME.
Read-only; never overwrites (refuses existing outputs).

Rows: the images of --set / --roles (held-out from the camera: the camera JSON's own 'sets' must not contain --set unless --allow_trained).
Ladder: per-exposure 6p ('aff', focal-plane-wide) ONLY, fitted on these rows (Roman-only own keys + Gaia of the other folds), weights
W = inv(Cd + M f^2 M^T) with the fixed floor f (default 0.01 px) for every panel.  Gaia rows: 5-fold held-out residuals (key crc32 % 5;
each fold predicted from its d4k prior only) -> absolute residuals against Gaia.
  1 BEFORE    no camera correction (reference-file e1 only)                       res_b
  2 MODEL     the NEW camera correction actually applied, net of the same per-exposure 6p refit: res_b - res_n per detection
  3 AFTER     NEW camera (cam + fdel + ph + mag(u,v) [+ e1 delta])               res_n      (= BEFORE - MODEL exactly)
  4 AFTER-OLD OLD v0_1208g_cap correction                                         res_o
Cell means per SCA on 8x8 cells (4x4 when the SCA has < --min8 Gaia detections, or always with --nb 4); cells n < 10 grey; ONE arrow
scale for all four panels; per SCA: rms of cell means and the noise rms of cell means sqrt(mean_cells(var/n)).
Outputs: figs/bma_<cam>_<set>_<F>.png, gates/bma_<cam>_<set>_<F>.csv, gates/bma_<cam>_<set>_rows.parquet (Gaia rows, detector-frame mas).

usage: j17_bma.py <cam tag> --set Q --roles CAL [--filters F146,F087] [--old v0_1208g_cap] [--floor_px 0.01] [--cell_target N] [--nb 4]"""
import sys, json, zlib, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jsolve_v3 as jsolve, roman_wfi as RW, jprep_v4 as jprep
import j09k_gates as G, jerr_v3 as jerr, jerr_v4, jw4
from j15_detframe import layout, frame, finish, NP, H

RUN = Path(__file__).resolve().parent.parent
LAD, SUF = ['aff'], ''
OLDNOTE = ''
T0 = time.time()


def log(*a):
    print(time.strftime('%m-%d %H:%M:%S'), f'+{time.time() - T0:6.0f}s', *a, flush=True)


def arg(A, k, d=None):
    return A[A.index(k) + 1] if k in A else d


WEM = None
WTXT = None


def gaia_heldout(P, fixed, cfg, floor_px, terms=('aff',)):
    """aff-only ladder; 5-fold held-out Gaia residuals (r-space mas).  NaN where fixed is NaN or the row is not Gaia."""
    c = dict(cfg); c['terms'] = list(terms)
    des = jsolve.Design(c, len(P['E']), RW.N_SCA, RW.FILTERS, False); wp = des.prior()
    n = len(P['r']); g = P['D']['is_gaia']; use0 = np.isfinite(fixed).all(1)
    M = P['D']['M']; Wm = WEM if WEM is not None else np.linalg.inv(P['Cd'] + floor_px ** 2 * np.einsum('nij,nkj->nik', M, M))
    r = P['r'] - np.nan_to_num(fixed); fold = np.array([zlib.crc32(str(k).encode()) % G.NF for k in P['keys']])[P['kidx']]
    res = np.full((n, 2), np.nan)
    for fo in range(G.NF):
        use = use0 & ((~g) | (fold != fo))
        sol = jsolve.solve(dict(D=P['D'], design=des), r, Wm, P['Jt'], P['kidx'], P['Pk'], wp, use, KZ=P['KZ'], gkey_fn=P['gkey_fn'], log=lambda *a: None)
        pred = jsolve.predict(des, P['D'], sol['theta'])
        te = use0 & g & (fold == fo); res[te] = (r - pred)[te]
    return res


def main():
    A = sys.argv; tag = A[1]; S = arg(A, '--set'); roles = arg(A, '--roles', 'TEST').split(','); old = arg(A, '--old', 'v0_1208g_cap')
    filters = arg(A, '--filters', 'F146,F087').split(','); fl = float(arg(A, '--floor_px', 0.01)); nbf = int(arg(A, '--nb', 0)); min8 = int(arg(A, '--min8', 1600))
    global LAD, SUF
    global OLDNOTE
    OLDNOTE = arg(A, '--old_note', '')
    LAD = arg(A, '--ladder', 'aff').split(','); SUF = '' if LAD == ['aff'] else '_lad-' + '-'.join(LAD)
    cam = json.load(open(RUN / 'out' / f'{tag}.json'))
    if S in cam['sets'] and 'CAL' in roles and '--allow_trained' not in A:
        raise SystemExit(f'{tag} was trained on {S} CAL; refusing (held-out maps only)')
    rowsout = RUN / 'gates' / f'bma_{tag}_{S}{SUF}_rows.parquet'
    if rowsout.exists():
        raise SystemExit(f'{rowsout} exists')
    P = jprep.load([S], roles, cell_target=(int(arg(A, '--cell_target')) if '--cell_target' in A else None), log=log, filters=filters, bright_cut=(json.load(open(arg(A, '--bright_cut')))['adopted'] if '--bright_cut' in A else None), e1_mode=cam['cfg'].get('e1_mode', 'full'))
    global WEM, WTXT
    if '--errmodel' in A:                                    # j17f: ladder weights from the jerr error model (all panels)
        EM = jerr_v4.load(arg(A, '--errmodel')); X_ = P['X']
        WEM = np.linalg.inv(jerr.cov_r(P['D']['M'], jw4.var_rows(EM, X_, P['filt'], P['D']['col'], P['D']['is_gaia'])))
        WTXT = f'error model {EM["version"]} (jerr_v4 /6, option B)'
    e1 = P['e1fix']; op, ok, _, _, _ = G.old_pred(P, old)
    fixes = {'b': e1, 'n': G.camera_pred(cam, P) + e1, 'o': np.where(ok[:, None], op + e1, np.nan)}
    R = {}
    for k, fx in fixes.items():
        R[k] = gaia_heldout(P, fx, cam['cfg'], fl, LAD); log(f'aff-only Gaia held-out residuals {k}: {int(np.isfinite(R[k][:, 0]).sum()):,} rows')
    D = P['D']; g = D['is_gaia'] & np.isfinite(R['b']).all(1)
    Minv = np.linalg.inv(D['M'][g]); s = np.sqrt(np.abs(np.linalg.det(D['M'][g])))
    det = lambda k: np.einsum('nij,nj->ni', Minv, R[k][g]) * s[:, None]
    B, Nw, O = det('b'), det('n'), det('o')
    T = pd.DataFrame(dict(key=P['X'].key.to_numpy()[g], expkey=P['X'].expkey.to_numpy()[g], det=D['sca'][g] + 1, filt=P['filt'][g],
                          x=D['x'][g], y=D['y'][g], mag=D['mag'][g], col=D['col'][g], bx=B[:, 0], by=B[:, 1], nx=Nw[:, 0], ny=Nw[:, 1], ox=O[:, 0], oy=O[:, 1]))
    T['mx'] = T.bx - T.nx; T['my'] = T.by - T.ny
    T.to_parquet(rowsout, index=False); log(f'wrote {rowsout} ({len(T):,} Gaia rows)')
    C = layout()
    panels = [('B', 'bx', 'by', f'1  BEFORE: no camera correction (ladder {"+".join(LAD)} + reference-file e1' + (' per-SCA 6p part' if P['e1_mode'] == 'sixp' else '') + ' only)'),
              ('M', 'mx', 'my', f'2  MODEL: NEW {tag} correction applied, net of the same ladder refit (= BEFORE - AFTER per detection)'),
              ('N', 'nx', 'ny', f'3  AFTER: NEW {tag} (cam + fdel + ph + mag(u,v)); ' + (WTXT if WTXT else f'fixed floor {fl} px')),
              ('O', 'ox', 'oy', f'4  AFTER-OLD: {old} (poly + LUT + capacity) + the same e1ref term as panel 1' + (f' [{OLDNOTE}]' if OLDNOTE else ''))]
    for f in filters:
        out = RUN / 'figs' / f'bma_{tag}_{S}_{f}{SUF}.png'
        if out.exists(): print(f'{out} exists; skipped'); continue
        h = T[T.filt == f]
        if not len(h): print(f'{f}: no Gaia rows'); continue
        nbd = {d: (nbf if nbf else (8 if (h.det == d).sum() >= min8 else 4)) for d in range(1, 19)}
        cells = {}
        for k, cx, cy, _ in panels:
            parts = []
            for d, hd in h.groupby('det'):
                nb = nbd[d]; e = np.linspace(0, NP, nb + 1)
                ix = np.clip(np.digitize(hd.x, e) - 1, 0, nb - 1); iy = np.clip(np.digitize(hd.y, e) - 1, 0, nb - 1)
                q = pd.DataFrame(dict(d=d, ix=ix, iy=iy, vx=hd[cx].to_numpy(), vy=hd[cy].to_numpy())).dropna()
                parts.append(q.groupby(['d', 'ix', 'iy']).agg(n=('vx', 'size'), mx=('vx', 'mean'), my=('vy', 'mean'),
                                                              sx=('vx', 'var'), sy=('vy', 'var')).reset_index())
            cells[k] = pd.concat(parts)
        allv = np.concatenate([np.hypot(c.mx, c.my)[c.n >= 10] for c in cells.values()])
        sc = np.percentile(allv, 90) / 400.0
        fig = plt.figure(figsize=(40, 9.5)); gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1, 0.62]); tab = {}
        for j, (k, _, _, ttl) in enumerate(panels):
            ax = fig.add_subplot(gs[0, j]); M_ = cells[k]
            for d in range(1, 19):
                hh = M_[M_.d == d]; c = C[d]; nb = nbd[d]; e = np.linspace(0, NP, nb + 1); cen = (e[:-1] + e[1:]) / 2; good = hh[hh.n >= 10]
                rms = float(np.sqrt(np.mean((good.mx ** 2 + good.my ** 2) / 2))) if len(good) else np.nan
                noise = float(np.sqrt(np.mean((good.sx + good.sy) / 2 / good.n))) if len(good) else np.nan
                tab.setdefault(d, dict(n=int(hh.n.sum()), nb=nb))[k] = rms; tab[d]['noise_' + k] = noise
                frame(ax, C, d, f'WFI{d:02d}  rms {rms:.2f}  n {int(hh.n.sum())}')
                for _, row in hh[hh.n < 10].iterrows():
                    ax.add_patch(Rectangle((c[0] - H + e[int(row.ix)], c[1] - H + e[int(row.iy)]), NP / nb, NP / nb, color='0.85', lw=0))
                ax.quiver(c[0] - H + cen[good.ix.astype(int)], c[1] - H + cen[good.iy.astype(int)], good.mx, good.my,
                          angles='xy', scale_units='xy', scale=sc, width=0.0022)
            finish(ax, C, f'{ttl}\nGaia held-out (5 folds, d4k prior), cell means, detector frame; ONE scale for 1-4: 400 px arrow = {sc * 400:.2f} mas\n'
                          f'per SCA: rms of cell means [mas] (cells n >= 10) and n; grey = cell n < 10')
        ax = fig.add_subplot(gs[0, 4]); ax.axis('off')
        lines = ['SCA   n      cells BEFORE MODEL AFTER OLD   noise', '-' * 52]
        for d in sorted(tab):
            t = tab[d]; lines.append(f'WFI{d:02d} {t["n"]:6d}  {t["nb"]}x{t["nb"]}  ' + ' '.join(f'{t[k]:6.2f}' for k in 'BMNO') + f'  {t["noise_N"]:5.2f}')
        ax.text(0, 1, '\n'.join(lines), family='monospace', fontsize=9, va='top')
        ax.set_title((f'OLD column: {OLDNOTE}\n' if OLDNOTE else '') + 'per-SCA rms of cell-mean vectors [mas], never pooled\nnoise = sqrt(mean over cells of var/n), AFTER-NEW rows', fontsize=9)
        fig.suptitle(f'{f}: BEFORE / MODEL / AFTER against Gaia; set {S} ({",".join(roles)} images; camera {tag} trained on {",".join(cam["sets"])} CAL only); '
                     f'ladder {"+".join(LAD)} (refit per panel); ladder weights ' + (WTXT if WTXT else f'Cd + ({fl} px)^2') + ' for every panel', fontsize=12)
        fig.tight_layout(); fig.savefig(out, dpi=90); plt.close(fig); print(out)
        pd.DataFrame([dict(det=d, n=t['n'], cells=f'{t["nb"]}x{t["nb"]}', before=t['B'], model=t['M'], after_new=t['N'], after_old=t['O'],
                           noise=t['noise_N'], old_note=OLDNOTE) for d, t in sorted(tab.items())]).to_csv(RUN / 'gates' / f'bma_{tag}_{S}_{f}{SUF}.csv', index=False)
    log('DONE')


if __name__ == '__main__':
    main()
