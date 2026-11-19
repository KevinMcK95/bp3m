#!/usr/bin/env python3
"""Step (b) measurement (11-07; user: "try b first and then figure out if a is necessary").  stage B treats each calibrator detection's
Gaia error as independent; in truth a star's Gaia 5D error is ONE draw shared by all of its detections.  This measures how much that
matters, exactly in the linear regime of the fitted model:
  fit_band(want_post) on all calibrators of one band (as apply_b); per row i of star s: J5_i (2 x 5) = d position / d (ra, dec, plx, pmra,
  pmdec) at its epoch (extract_xy.propagate), C5_s the Gaia 5 x 5 of the run's model table.  Draws (N, vectorised):
     shared       delta_s ~ N(0, C5_s), dt_i = J5_i delta_s(i)          (the truth)
     independent  delta_i ~ N(0, C5_s(i)) per row                       (what the likelihood assumes)
  response: bb_v = sum_{i in v} X_{i,b}^T W_i dt_i, bR = sum_i X_{i,x}^T W_i dt_i, r = bR - sum_v M_v^T bb_v, dx = Cx r,
            db_v = Ni_v bb_v - M_v dx[cols_v]   (the stored undamped posterior = the exact linear response of the GN solution)
  readout: model-induced position error dP_i = X_i dtheta of every calibrator row -> variance (shared) / variance (independent) for
           single detections and for per-star means over all detections (the multi-epoch average), and the instrument coefficients;
           plus the size of the extra variance relative to the row's total predicted variance (var_param + pixel + floor).
Usage: gaia_corr_mc.py <survey> <band> <N draws> <field> ...   (env as for apply_b: GXY_GAIA_MODEL, GXY_ERRSCALE, ...)"""
import sys, os, numpy as np, pandas as pd
from pathlib import Path
sv = sys.argv[1]; os.environ['GXY_SURVEY'] = sv
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gxy import common as CM, stage_b as SB, stage_a as SA
A = SB.A; band, ND, fields = sys.argv[2], int(sys.argv[3]), sys.argv[4:]; rng = np.random.default_rng(1107)
D = SB.load_all(fields); D = D[D.band.values == band].reset_index(drop=True)
cs = D.drop_duplicates('source_id').c.values
knots = np.unique(np.round(np.quantile(cs, [0.01, 0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95, 0.99]), 3)); c0 = float(np.median(cs))
tr = np.ones(len(D), bool)
if SB.MINV: tr &= pd.Series(tr).groupby(D.visit.values).transform('sum').values >= SB.MINV
_, Cb, f2, info = SB.fit_band(D, 3, 2, knots, c0, tr, want_post=True)
use = info['use']; W = np.linalg.inv(Cb + f2 * np.eye(2)); W[~use] = 0.0; n = len(D)
# --- Gaia 5x5 per star and J5 per row (same tables / propagation as stage_a.load)
J5 = np.zeros((n, 2, 5)); C5 = np.zeros((n, 5, 5))
for f in fields:
    rows = np.where(D.field.values == f)[0]
    if not len(rows): continue
    from gxy.specs import SPECS
    Gt = CM.survey_gaia(SPECS[sv]['root'] / f, f); I = pd.read_parquet(SPECS[sv]['root'] / f / 'img.parquet')
    sid = pd.Series(np.arange(len(Gt)), index=Gt.source_id.values.astype(np.int64)); gr = sid.loc[D.source_id.values[rows].astype(np.int64)].values
    Cs = np.nan_to_num(CM.EX.c5(Gt.iloc[gr]))
    M_ = D.iloc[rows][['visit', 'detector']].merge(I[['visit', 'detector', 'mjd', 'earth_x', 'earth_y', 'earth_z']].drop_duplicates(['visit', 'detector']), on=['visit', 'detector'], how='left')
    T = Gt.iloc[gr]; a_, d_ = np.radians(T.ra.values), np.radians(T.dec.values); X, Y, Z = M_.earth_x.values, M_.earth_y.values, M_.earth_z.values
    dt = (M_.mjd.values - CM.EX.T2016) / 365.25; five = T.sol.values == 5
    J = np.zeros((len(rows), 2, 5)); J[:, 0, 0] = J[:, 1, 1] = 1
    J[:, 0, 2] = np.where(five, X * np.sin(a_) - Y * np.cos(a_), 0); J[:, 1, 2] = np.where(five, X * np.cos(a_) * np.sin(d_) + Y * np.sin(a_) * np.sin(d_) - Z * np.cos(d_), 0)
    J[:, 0, 3] = np.where(five, dt, 0); J[:, 1, 4] = np.where(five, dt, 0); J5[rows] = J; C5[rows] = Cs
chk = np.einsum('nij,njk,nlk->nil', J5, C5, J5); print(f'Gaia epoch covariance check vs stage_a Cg00: median ratio {np.median(chk[:, 0, 0] / np.maximum(D.Cg00.values, 1e-12)):.4f} '
                                                       f'(1 unless field modes added R); median sqrt {np.sqrt(np.median(chk[:, 0, 0])):.2f} mas', flush=True)
# --- design Jacobians at the fitted parameters (as apply_b.predict / param_var)
kI, kE = int(info['kI']), int(info['kE']); post = info['post']; pE, pI, nK, nR = post['pE'], post['pI'], post['nK'], post['nR']; nE = pE // 2
xt = (D.x.values - D.xSize.values / 2) / SB.NORM; yt = (D.y.values - D.ySize.values / 2) / SB.NORM; mI = SB.INST(xt, yt, kI)
dpos = {int(k): i for i, k in enumerate(info['keys'])}; det = np.array([dpos[int(k)] for k in (D.detector.values.astype(np.int64) + (1000 * SB.ERA(D) if SB.RUNS else 0))])
vpos = {int(k): i for i, k in enumerate(info['vis_keys'])}; vis = np.array([vpos[int(k)] for k in D.visit.values])
cpos = {int(k): i for i, k in enumerate(info['vd_codes'])}; vdi = np.array([cpos[int(v) * 100000 + int(d_)] for v, d_ in zip(vis, det)])
u = np.einsum('nij,nj->ni', info['Theta'][det], mI); ut = u / SB.U0; XE = A.design2(A.mono(ut[:, 0], ut[:, 1], kE))
XA = SB.vd_design(xt, yt, D.mag.values if SB.MAGT else None); gu, gv = SB.mono_grad(ut[:, 0], ut[:, 1], kE); Evr = info['Ev'][vis]
L = np.zeros((n, 2, 2)); L[:, 0, 0] = np.sum(gu * Evr[:, :nE], 1) / SB.U0; L[:, 0, 1] = np.sum(gv * Evr[:, :nE], 1) / SB.U0
L[:, 1, 0] = np.sum(gu * Evr[:, nE:], 1) / SB.U0; L[:, 1, 1] = np.sum(gv * Evr[:, nE:], 1) / SB.U0
XI = np.concatenate([L[:, :, 0:1] * mI[:, None, :], L[:, :, 1:2] * mI[:, None, :]], 2)
Hc = A.hats(D.c.values, knots, c0); zhat = np.c_[np.sin(D.q.values), np.cos(D.q.values)]; Gd = Hc[:, None, :] * (D.tanz.values[:, None] * zhat)[:, :, None]
kb = np.arange(nR - nK, nR); Cx = post['Cx']
# --- draws: dt (n, 2, N)
Ls = np.linalg.cholesky(C5 + 1e-12 * np.eye(5))
us_, inv = np.unique(D.source_id.values.astype(np.int64), return_inverse=True); first = np.zeros(len(us_), int); first[inv[::-1]] = np.arange(n)[::-1]
def response(dt):
    WD = np.einsum('nij,njk->nik', W, dt)                       # W_i dt_i (n, 2, N)
    bR = np.zeros((nR, dt.shape[2]))
    for d_ in np.unique(det):
        r_ = np.where(det == d_)[0]; bR[d_ * pI:(d_ + 1) * pI] += np.einsum('nji,njk->ik', XI[r_], WD[r_])
    bR[kb] += np.einsum('nji,njk->ik', Gd, WD)
    bb = {}; red = bR.copy()
    vis_rows = pd.Series(np.arange(n)).groupby(vis).indices
    for v, pv in post['visits'].items():
        rr = vis_rows[v]; pb = pv['Ni'].shape[0]; b = np.zeros((pb, dt.shape[2]))
        b[:pE] = np.einsum('nji,njk->ik', XE[rr], WD[rr])
        for q, j in enumerate(pv['vids']):
            r_ = rr[vdi[rr] == j]; b[pE + SB.PA * q: pE + SB.PA * (q + 1)] = np.einsum('nji,njk->ik', XA[r_], WD[r_])
        bb[v] = b; red[pv['cols']] -= pv['M'].T @ b
    dx = Cx @ red
    dP = np.einsum('nij,jk->nik', Gd, dx[kb])                    # beta part
    for d_ in np.unique(det):
        r_ = np.where(det == d_)[0]; dP[r_] += np.einsum('nij,jk->nik', XI[r_], dx[d_ * pI:(d_ + 1) * pI])
    for v, pv in post['visits'].items():
        rr = vis_rows[v]; db = pv['Ni'] @ bb[v] - pv['M'] @ dx[pv['cols']]
        dP[rr] += np.einsum('nij,jk->nik', XE[rr], db[:pE])
        for q, j in enumerate(pv['vids']):
            r_ = rr[vdi[rr] == j]; dP[r_] += np.einsum('nij,jk->nik', XA[r_], db[pE + SB.PA * q: pE + SB.PA * (q + 1)])
    return dP, dx
if os.environ.get('GCMC_DENSE'):                                       # exact dense reference (small problems only): full J over every parameter
    vis_rows = pd.Series(np.arange(n)).groupby(vis).indices; off = {}; o = 0
    for v, pv in post['visits'].items(): off[v] = o; o += pv['Ni'].shape[0]
    g0 = o; P_ = g0 + nR; Jf = np.zeros((n, 2, P_)); prior = np.zeros(P_)
    nEh = pE // 2; rE = np.zeros(pE)
    for h in (0, nEh): rE[h + 3:h + nEh] = 1 / SB.SIGMA_Q ** 2
    for v, pv in post['visits'].items():
        rr = vis_rows[v]; Jf[rr, :, off[v]:off[v] + pE] = XE[rr]; prior[off[v]:off[v] + pE] = rE
        for q, j in enumerate(pv['vids']):
            r_ = rr[vdi[rr] == j]; Jf[r_, :, off[v] + pE + SB.PA * q: off[v] + pE + SB.PA * (q + 1)] = XA[r_]; prior[off[v] + pE + SB.PA * q: off[v] + pE + SB.PA * (q + 1)] = SB.PREC_A
    nIh = pI // 2; pr_I = np.zeros((2, nIh)); pr_I[:, [j for j in range(nIh) if j >= 3]] = 1 / SB.SIGMA_I ** 2
    for d_ in np.unique(det):
        r_ = np.where(det == d_)[0]; Jf[r_, :, g0 + d_ * pI: g0 + (d_ + 1) * pI] = XI[r_]; prior[g0 + d_ * pI: g0 + (d_ + 1) * pI] = pr_I.ravel()
    Jf[:, :, g0 + nR - nK:] = Gd
    H = np.einsum('nia,nij,njb->ab', Jf, W, Jf) + np.diag(prior); dH = np.sqrt(np.clip(np.diag(H), 1e-300, None)); Hs = H / dH[:, None] / dH[None, :]
    lam_, V_ = np.linalg.eigh(0.5 * (Hs + Hs.T)); kp = lam_ > 1e-10 * lam_[-1]; Hp = (V_[:, kp] / lam_[kp]) @ V_[:, kp].T / dH[:, None] / dH[None, :]
    print(f'  dense H: {int((~kp).sum())} directions dropped (gauge), lowest kept {lam_[kp][:3] / lam_[-1]}')
    ps = info['post_spectrum']; print(f"  reduced S_post: dropped {ps['n_dropped']} ({np.round(ps['dropped'], 16).tolist()[:14]}), lowest kept {ps['lowest_kept']}")
    Lr = np.linalg.cholesky(Cb + f2 * np.eye(2) + 1e-9 * np.eye(2)); eps = np.einsum('nij,njk->nik', Lr, rng.standard_normal((n, 2, 3))); eps[~use] = 0
    th_d = Hp @ np.einsum('nia,nij,njk->ak', Jf, W, eps); dP_d = np.einsum('nia,ak->nik', Jf, th_d); dP_b = response(eps)[0]
    print(f'DENSE {sv} {band}: params {P_}, rows {n}; |dP block - dP dense| max {np.abs(dP_b - dP_d)[use].max():.3e} vs |dP dense| rms {np.sqrt(np.mean(dP_d[use] ** 2)):.3e}')
    hi = np.array([g0 + d_ * pI + j for d_ in np.unique(det) for j in range(pI) if (j % (pI // 2)) >= 3]); bi = np.arange(g0 + nR - nK, g0 + nR)
    print(f'  gauge-free globals: var(beta) block/dense median {np.median(np.diag(Cx)[bi - g0] / np.diag(Hp)[bi]):.4f}; var(Theta orders>=2) block/dense median {np.median(np.diag(Cx)[hi - g0] / np.diag(Hp)[hi]):.4f}')
    v0 = list(post['visits'])[len(post['visits']) // 2]; pv = post['visits'][v0]; cv = np.arange(off[v0], off[v0] + pv['Ni'].shape[0])
    Cbb_blk = pv['Ni'] + pv['M'] @ Cx[np.ix_(pv['cols'], pv['cols'])] @ pv['M'].T; Cbb_den = Hp[np.ix_(cv, cv)]
    print(f'  one visit block (E, a): diag block/dense: {np.round(np.diag(Cbb_blk) / np.diag(Cbb_den), 3).tolist()}')
    print(f'  Ni alone / dense diag: {np.round(np.diag(pv["Ni"]) / np.diag(Cbb_den), 3).tolist()}; cols of the visit {len(pv["cols"])}, Nbx norm {np.abs(pv["M"]).max():.3e}')
    Vd = np.einsum('nia,ab,njb->nij', Jf, Hp, Jf); Vp = __import__('gxy.apply_b', fromlist=['x']).param_var(post, vis, det, vdi, XE, XA, XI, Gd)
    print(f'  posterior: param_var / dense J H+ J^T: median {np.median(Vp[use, 0, 0] / Vd[use, 0, 0]):.4f} (max {np.max(Vp[use, 0, 0] / Vd[use, 0, 0]):.3f})'); sys.exit(0)
if os.environ.get('GCMC_SELFTEST'):                                     # response check: draws from the fit's own row noise -> var(dP) must
    from gxy import apply_b as AB                                        # equal the posterior J H^-1 J^T up to the (small) prior part
    Lr = np.linalg.cholesky(Cb + f2 * np.eye(2) + 1e-9 * np.eye(2)); acc = []
    for c in range(0, ND, 50):
        m = min(50, ND - c); dt = np.einsum('nij,njk->nik', Lr, rng.standard_normal((n, 2, m))); dt[~use] = 0.0; acc.append(response(dt)[0])
    vr = np.concatenate(acc, 2).var(2).mean(1); Vp = AB.param_var(post, vis, det, vdi, XE, XA, XI, Gd); vp = 0.5 * (Vp[:, 0, 0] + Vp[:, 1, 1])
    ok = use & np.isfinite(vp)
    print(f'SELFTEST {sv} {band}: var(dP | row-noise draws) / posterior param_var: median {np.median(vr[ok] / vp[ok]):.3f} (p16 {np.quantile(vr[ok] / vp[ok], .16):.3f}, '
          f'p84 {np.quantile(vr[ok] / vp[ok], .84):.3f}); sqrt medians {np.sqrt(np.median(vr[ok])):.2f} / {np.sqrt(np.median(vp[ok])):.2f} mas'); sys.exit(0)
out = {}
for kind in ('shared', 'independent'):
    acc = []; accx = []
    for c in range(0, ND, 50):
        m = min(50, ND - c); z5 = rng.standard_normal((n if kind == 'independent' else len(us_), 5, m))
        dl = np.einsum('nij,njk->nik', Ls, z5) if kind == 'independent' else np.einsum('nij,njk->nik', Ls[first], z5)[inv]
        dt = np.einsum('nij,njk->nik', J5, dl); dP, dx = response(dt); acc.append(dP); accx.append(dx)
    out[kind] = (np.concatenate(acc, 2), np.concatenate(accx, 1))
vs = out['shared'][0].var(2).mean(1); vi = out['independent'][0].var(2).mean(1)
def star_mean(P):
    S = np.zeros((len(us_), P.shape[2])); np.add.at(S, inv, P.mean(1)); return S / np.bincount(inv)[:, None]
ms_, mi_ = star_mean(out['shared'][0]).var(1), star_mean(out['independent'][0]).var(1)
nobs = np.bincount(inv); tot = 0.5 * (Cb[:, 0, 0] + Cb[:, 1, 1]) + f2
vxs, vxi = out['shared'][1].var(1), out['independent'][1].var(1)
print(f'{sv} {band}: {n:,} calibrator rows, {len(us_):,} stars (median {np.median(nobs):.0f} detections / star), {ND} draws')
print(f'  single detection: model-induced Gaia variance shared / independent: median {np.median(vs / vi):.2f} (p16 {np.quantile(vs / vi, .16):.2f}, p84 {np.quantile(vs / vi, .84):.2f}); '
      f'sqrt median shared {np.sqrt(np.median(vs)):.3f} mas vs indep {np.sqrt(np.median(vi)):.3f} mas; extra / total row variance median {np.median((vs - vi) / tot):.4f}')
for lo, hi in ((1, 3), (3, 10), (10, 30), (30, 10 ** 6)):
    k = (nobs >= lo) & (nobs < hi)
    if k.sum() > 20: print(f'  per-star mean over {lo}-{hi} detections ({k.sum()} stars): variance ratio median {np.median(ms_[k] / mi_[k]):.2f}; sqrt shared {np.sqrt(np.median(ms_[k])):.3f} mas')
print(f'  instrument coefficients (Theta, {len(np.unique(det)) * pI}): variance ratio median {np.median(vxs[:len(np.unique(det)) * pI] / vxi[:len(np.unique(det)) * pI]):.2f}; '
      f'beta: {np.median(vxs[kb] / vxi[kb]):.2f}')
pd.DataFrame(dict(source_id=us_, nobs=nobs, var_star_shared=ms_, var_star_indep=mi_)).to_csv(CM.ROOT / 'errscale' / f'gaia_corr_mc_{sv}_{band}{CM.gaia_tag()}.csv', index=False)
