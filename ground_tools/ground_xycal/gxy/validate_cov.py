#!/usr/bin/env python3
"""Held-out test of the apply_b covariance with the parameter posterior (11-06).  Stage B fit_band (want_post) on the calibrators
NOT in fold h (spec min_train_visit applies), apply_b.predict on the held-out fold-h calibrators; residual r = model - Gaia (5D at the
epoch, gnomonic about the boresight), total covariance C_model + C_Gaia.  Reports per band, with and without the parameter term:
  chi2 / 2 per row (mean; 1 = calibrated), robust sd of the whitened components, by Gaia G and by the parameter share of the variance.
Plus a finite-difference check of the Jacobians used by param_var (XE, XA, XI, Gd) on random held-out rows.
The held-out stars never enter the fit; fold h = crc32(source_id) % NF (stage_a.load), as in the stage B CV.
Usage: validate_cov.py <survey> kI kE h <field> ...   (env GXY_ERRSCALE as for apply_b)"""
import sys, os, json, time, numpy as np, pandas as pd
from pathlib import Path
sv = sys.argv[1]; os.environ['GXY_SURVEY'] = sv
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gxy import common as CM
from gxy import stage_b as SB
from gxy import stage_a as SA
from gxy import apply_b as AB
A = SB.A


def jac_check(Rb, info, knots, c0, cs, rng):
    """finite differences of predict's P against the analytic Jacobian blocks on 5 random fitted rows (max relative error per block)."""
    P0, _, _, o = AB.predict(Rb, info, knots, c0, cs); ok = np.where(o['fitted'] & o['has_vd'])[0]
    if len(ok) < 5: return {}
    rows = rng.choice(ok, 5, replace=False); R5 = Rb.iloc[rows].reset_index(drop=True); P5 = P0[rows]
    I2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in info.items() if k != 'post'}
    kI, kE = int(info['kI']), int(info['kE']); xt = (R5.x.values - R5.xSize.values / 2) / SB.NORM; yt = (R5.y.values - R5.ySize.values / 2) / SB.NORM
    dpos = {int(k): i for i, k in enumerate(info['keys'])}; det = np.array([dpos[int(k)] for k in R5.detector.values.astype(np.int64)])
    vpos = {int(k): i for i, k in enumerate(info['vis_keys'])}; vis = np.array([vpos[int(k)] for k in R5.visit.values])
    mI = SB.INST(xt, yt, kI); u = np.einsum('nij,nj->ni', info['Theta'][det], mI); ut = u / SB.U0
    XE = A.design2(A.mono(ut[:, 0], ut[:, 1], kE)); nE = XE.shape[2] // 2; gu, gv = SB.mono_grad(ut[:, 0], ut[:, 1], kE); Ev = info['Ev'][vis]
    L = np.zeros((5, 2, 2)); L[:, 0, 0] = np.sum(gu * Ev[:, :nE], 1) / SB.U0; L[:, 0, 1] = np.sum(gv * Ev[:, :nE], 1) / SB.U0
    L[:, 1, 0] = np.sum(gu * Ev[:, nE:], 1) / SB.U0; L[:, 1, 1] = np.sum(gv * Ev[:, nE:], 1) / SB.U0
    XI = np.concatenate([L[:, :, 0:1] * mI[:, None, :], L[:, :, 1:2] * mI[:, None, :]], 2)
    cc = np.where(np.isfinite(R5.c.values), R5.c.values, c0); zhat = np.c_[np.sin(R5.q.values), np.cos(R5.q.values)]
    Gd = A.hats(cc, knots, c0)[:, None, :] * (R5.tanz.values[:, None] * zhat)[:, :, None]
    cpos = {int(k): i for i, k in enumerate(info['vd_codes'])}; vdi = np.array([cpos[int(v) * 100000 + int(d)] for v, d in zip(vis, det)])   # 11-07: + the VD block
    XA = SB.vd_design(xt, yt, R5.mag.values if SB.MAGT else None)
    err = {}
    for name, key, J, idx in (('E', 'Ev', XE, lambda r, j: (vis[r], j)), ('Theta', 'Theta', XI, lambda r, j: (det[r], j // (XI.shape[2] // 2), j % (XI.shape[2] // 2))),
                              ('beta', 'beta', Gd, lambda r, j: (j,)), ('a_vd', 'a', XA, lambda r, j: (vdi[r], j))):
        e = []
        for r in range(5):
            for j in range(J.shape[2]):
                h = 1e-3 * max(1.0, abs(float(info[key][idx(r, j)])))
                I2[key] = info[key].copy(); I2[key][idx(r, j)] += h; Pp = AB.predict(R5.iloc[[r]], I2, knots, c0, cs)[0][0]
                I2[key] = info[key].copy(); I2[key][idx(r, j)] -= h; Pm = AB.predict(R5.iloc[[r]], I2, knots, c0, cs)[0][0]
                fd = (Pp - Pm) / (2 * h); e.append(np.max(np.abs(fd - J[r, :, j])) / max(np.max(np.abs(J[r])), 1e-12))
        err[name] = float(np.max(e)); I2[key] = info[key]
    return err


def main():
    kI, kE, h = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); fields = sys.argv[5:]; rng = np.random.default_rng(1106)
    parts = []
    for f in fields:
        D, Cg, _ = SA.load(sv, f); D['field'] = f; D['Cg00'], D['Cg01'], D['Cg11'] = Cg[:, 0, 0], Cg[:, 0, 1], Cg[:, 1, 1]; parts.append(D)
    D = pd.concat(parts, ignore_index=True).drop_duplicates('sourceId', keep='first').reset_index(drop=True); cs = D.drop_duplicates('source_id').c.values
    knots = np.unique(np.round(np.quantile(cs, [0.01, 0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95, 0.99]), 3)); c0 = float(np.median(cs))
    out = CM.ROOT / 'errscale'; rows = []
    for b in sorted(D.band.unique()):
        if os.environ.get('GXY_BANDS') and b not in os.environ['GXY_BANDS'].split(','): continue   # 11-07: optional band subset
        Db = D[D.band.values == b].reset_index(drop=True); tr = Db.fold.values != h
        if SB.MINV: nt = pd.Series(tr).groupby(Db.visit.values).transform('sum').values; tr &= nt >= SB.MINV
        t1 = time.time(); _, _, f2, info = SB.fit_band(Db, kI, kE, knots, c0, tr, want_post=True)
        te = Db[Db.fold.values == h].reset_index(drop=True)
        jc = jac_check(te, info, knots, c0, cs, rng)
        CM.log(f'{sv} {b}: fit on {tr.sum():,} (floor {np.sqrt(f2):.2f} mas, {time.time() - t1:.0f} s); held out {len(te):,}; Jacobian FD max rel err {jc}')
        res = {}
        for lab, inf in (('no_param', {k: v for k, v in info.items() if k != 'post'}), ('param', info)):
            P, C, _, o = AB.predict(te, inf, knots, c0, cs); g = o['fitted'] & np.all(np.isfinite(P), 1)
            r = P[g] - te[['xi_g', 'eta_g']].values[g]; Cg = np.zeros((g.sum(), 2, 2)); Cg[:, 0, 0] = te.Cg00.values[g]; Cg[:, 0, 1] = Cg[:, 1, 0] = te.Cg01.values[g]; Cg[:, 1, 1] = te.Cg11.values[g]
            Ct = C[g] + Cg; Lc = np.linalg.cholesky(Ct); w = np.linalg.solve(Lc, r[:, :, None])[:, :, 0]; chi = np.sum(w ** 2, 1)
            res[lab] = (g, w, chi, o.get('var_param'), C)
        g, w, chi, vp, Cm = res['param']; gm = te.gmag.values[g]; share = vp[g] / (0.5 * np.trace(Cm[g], axis1=1, axis2=2) + 0.5 * (te.Cg00.values[g] + te.Cg11.values[g]))
        rsd = lambda v: float(1.4826 * np.median(np.abs(v - np.median(v)))) if len(v) > 30 else np.nan
        for lab, (gg, ww, cc_, _, _) in res.items():
            row = dict(survey=sv, band=b, fold=h, arm=lab, n=int(gg.sum()), chi2_half=float(np.mean(cc_) / 2), rsd_w=rsd(ww.ravel()))
            for lo, hi in ((0, 17), (17, 18), (18, 19), (19, 20), (20, 21)):
                s = (gm >= lo) & (gm < hi); row[f'chi2_half_G{lo}_{hi}'] = float(np.mean(cc_[s]) / 2) if s.sum() > 30 else np.nan
            for lo, hi in ((0, .05), (.05, .15), (.15, .3), (.3, 1.01)):
                s = (share >= lo) & (share < hi); row[f'chi2_half_ps{lo}_{hi}'] = float(np.mean(cc_[s]) / 2) if s.sum() > 30 else np.nan
            rows.append(row)
        CM.log(f'   median param share of variance {np.median(share):.3f} (p90 {np.quantile(share, 0.9):.3f}); median sqrt(var_param) {np.sqrt(np.nanmedian(vp[g])):.2f} mas')
        R = pd.DataFrame(rows[-2:]); print(R.round(3).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(out / (f'validate_cov_{sv}_I{kI}E{kE}{CM.err_scale_tag()}{SB.MAG_TAG}{CM.gaia_tag()}_h{h}' + (f"_{os.environ['GXY_BANDS'].replace(',', '')}" if os.environ.get('GXY_BANDS') else '') + '.csv'), index=False)   # 11-07: Path / (str) -- the 05:00-05:45 runs crashed at this write (rows in the logs; recover_validate_csv.py)


if __name__ == '__main__':
    main()
