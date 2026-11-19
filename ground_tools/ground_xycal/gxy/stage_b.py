#!/usr/bin/env python3
"""Stage B for any survey (DESIGN.md section 5): instrument per (detector, band[, era]) POOLED over all fields of one survey +
per-visit exposure model + per-VD affine random effect + global per-band DCR, LM Gauss-Newton -- GENERATED from the Rubin
p2b_pool.py (11-06) by six asserted line substitutions (+ 11-06 a 7th: fit_band's info also returns the exposure / VD terms for
apply_b.py), everything else verbatim (+ 11-07 a 9th, opt-in: the per-VD magnitude term, P2B_MAG_TERM; + 11-07 a 10th, opt-in: Gaia field modes, GXY_GAIA_MODES):
  pixel normalisation 2000 -> spec norm (and the matching pixel Jacobian), instrument basis mono -> spec inst (SDSS: column
  polynomial + linear scan term), run split -> spec era (env GXY_ERAS=1 or P2B_RUNS=1), focal-plane scale U0 -> spec U0,
  loader -> stage_a.load for the survey.  For Rubin the result equals p2b_pool.py's (test_regress_rubin.py).
Output fields/<survey>/_pool/p2b_<arm>/ (Rubin: full_xy/_pool/gxy_<arm>/, never p2b's own directories).
Usage: stage_b.py <survey> kI kE [field ...]   (no fields = every fields/<survey>/<F>/meta.json)"""
import sys, os, json, time, zlib, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gxy import common as CM
from gxy import stage_a as SA
from gxy.specs import SPECS
import p2a_vd_cv as A
SV = sys.argv[1] if __name__ == '__main__' else os.environ.get('GXY_SURVEY', 'rubin'); SP = SPECS[SV]
NORM, INST, ERA, U0 = SP['norm'], SP['inst'], SP['era'], SP['U0']; MINV = int(SP.get('min_train_visit', 0))   # Rubin 0 = p2b_pool
NF = A.NF; CLIP = 5.0; SIGMA_Q = 500.0; N_ITER = 15
GAUGE_REL, GAUGE_GAP = 1e-7, 1e3                                    # 11-07: posterior gauge cut (relative eigenvalue) and required gap
RUNS = os.environ.get('GXY_ERAS', os.environ.get('P2B_RUNS', '0')) == '1'
SIGMA_A = float(os.environ.get('P2B_SIGMA_A', 10.0)); SIGMA_I = float(os.environ.get('P2B_SIGMA_I', 300.0))
log = A.log
# gxy 11-07 (9th change, opt-in): per-VD MAGNITUDE term appended to the a_vd random effect.  PS1 (11-07, bright_diag.py): within a
# (visit, detector) the calibrators' mean offset from Gaia depends on magnitude -- faint stars (16.5-21) share an offset growing with
# magnitude, bright ones (<= 15.5) a smaller one; it changes from exposure to exposure (detector-persistent part small).  Model: per VD
# and axis, gamma_f max(0, m - M_F) + gamma_b max(0, M_B - m), gamma ~ N(0, SIGMA_M^2) [mas / mag], same block as a_vd (eliminated per
# visit, in the posterior).  Env P2B_MAG_TERM="SIGMA_M,M_F,M_B" (e.g. "4,16,15"); unset = the 6-parameter a_vd exactly as before.
MAGT = os.environ.get('P2B_MAG_TERM', '')
if MAGT:
    SIGMA_M, M_F, M_B = map(float, MAGT.split(',')); PA = 10; MAG_TAG = f'_M{SIGMA_M:g}h{M_F:g}-{M_B:g}'
    PREC_A = np.r_[np.full(6, 1.0 / SIGMA_A ** 2), np.full(4, 1.0 / SIGMA_M ** 2)]
else:
    PA = 6; MAG_TAG = ''; PREC_A = np.full(6, 1.0 / SIGMA_A ** 2)


def vd_design(xt, yt, mag=None):
    """(n, 2, PA) design of the per-VD random effect: affine (offset + x~, y~ per axis) [+ the two magnitude hinges per axis]."""
    X = A.design2(A.mono(xt, yt, 1))
    if not MAGT: return X
    mag = np.asarray(mag, float)
    if not np.all(np.isfinite(mag)): raise ValueError(f'P2B_MAG_TERM: {int((~np.isfinite(mag)).sum())} rows without a magnitude')
    return np.concatenate([X, A.design2(np.c_[np.maximum(0.0, mag - M_F), np.maximum(0.0, M_B - mag)])], 2)


def vd_prior_var(xt, yt, mag=None):
    """prior variance per axis of the VD term for a row whose VD has no calibrator (a = prior mean 0)."""
    v = SIGMA_A ** 2 * (1 + xt ** 2 + yt ** 2)
    if MAGT: v = v + SIGMA_M ** 2 * (np.maximum(0.0, mag - M_F) ** 2 + np.maximum(0.0, M_B - mag) ** 2)
    return v


def _exact_inv(N):
    """11-07: inverse of a symmetric visit block for the posterior.  Exact (Jacobi-scaled eigendecomposition) when the block is regular;
    directions with no information at all (eigenvalue < 1e-13 of the largest, scaled: e.g. a visit without used rows has unconstrained
    affine E terms) get a pseudo-inverse -- they carry no data (Nbx = 0 there), so this never touches S_post."""
    d = np.sqrt(np.clip(np.diag(N), 1e-300, None)); Ns = 0.5 * (N / d[:, None] / d[None, :] + (N / d[:, None] / d[None, :]).T)
    lam, V = np.linalg.eigh(Ns); k = lam > 1e-13 * lam[-1]
    return (V[:, k] / lam[k]) @ V[:, k].T / d[:, None] / d[None, :]


def mono_grad(u, v, k):
    """d/du and d/dv of mono(u, v, k) columns."""
    du, dv = [], []
    for i in range(k + 1):
        for j in range(i + 1):
            a, b = i - j, j
            du.append(a * u ** max(a - 1, 0) * v ** b if a else np.zeros_like(u))
            dv.append(b * u ** a * v ** max(b - 1, 0) if b else np.zeros_like(u))
    return np.stack(du, 1), np.stack(dv, 1)


def load_all(fields):
    parts = []
    for f in fields:
        D, Cg, Cd = SA.load(SV, f); D['field'] = f                                                          # gxy: any survey
        D['Cg00'], D['Cg01'], D['Cg11'] = Cg[:, 0, 0], Cg[:, 0, 1], Cg[:, 1, 1]
        parts.append(D[['field', 'visit', 'detector', 'band', 'sourceId', 'source_id', 'gmag', 'x', 'y', 'xErr', 'yErr', 'xSize', 'ySize', 'c', 'c_src',
                        'tanz', 'q', 'sky_rot', 'fold', 'xi_g', 'eta_g', 'Cg00', 'Cg01', 'Cg11'] + (['mag'] if MAGT else [])
                       + (['mstar', 'A_dt', 'A_pa', 'A_pd'] if CM.gaia_modes_on() else [])])
        log(f'  loaded {f}: {len(D):,} calibrator detections')
    D = pd.concat(parts, ignore_index=True); n0 = len(D)
    D = D.drop_duplicates('sourceId', keep='first').reset_index(drop=True)
    log(f'pooled {n0:,} rows -> {len(D):,} after sourceId dedup ({n0 - len(D):,} duplicates across fields)')
    return D


def fit_band(D, kI, kE, knots, c0, train, want_cov=False, want_post=False):
    """ALS fit on rows `train` of one band; returns predictions for all rows (n, 2), the row noise cov without floor, floor^2."""
    n = len(D); t = D[['xi_g', 'eta_g']].values
    xt = (D.x.values - D.xSize.values / 2) / NORM; yt = (D.y.values - D.ySize.values / 2) / NORM                      # gxy: spec norm
    mI = INST(xt, yt, kI); nI = mI.shape[1]                                                                        # gxy: spec instrument basis
    dkey = D.detector.values.astype(np.int64) + (1000 * ERA(D) if RUNS else 0)                                    # gxy: spec era
    det = pd.factorize(dkey)[0]; vis = pd.factorize(D.visit.values)[0]
    Hc = A.hats(D.c.values, knots, c0); zhat = np.c_[np.sin(D.q.values), np.cos(D.q.values)]
    Gd = Hc[:, None, :] * (D.tanz.values[:, None] * zhat)[:, :, None]; nK = Gd.shape[2]
    Cg = np.zeros((n, 2, 2)); Cg[:, 0, 0] = D.Cg00; Cg[:, 0, 1] = Cg[:, 1, 0] = D.Cg01; Cg[:, 1, 1] = D.Cg11
    det_ix = pd.Series(np.arange(n)).groupby(det).indices; vis_ix = pd.Series(np.arange(n)).groupby(vis).indices
    # gxy 11-07 (10th change, opt-in GXY_GAIA_MODES=1): Gaia field modes.  Per field K shared coefficients z ~ N(0, I) (bp3m FieldModes,
    # the gaia_big npz of the run's Gaia model); a calibrator row's Gaia target moves by A_i W_s z (A_i = d position / d (pmra, pmdec, plx)
    # at its epoch, W_s the star's loadings; stage_a.load already applied the mean M and the remainder R).  z is GLOBAL (all visits of a
    # field share it): global vector = (Theta, z, beta) -- beta stays last (apply_b.param_var).  Built at star level: no (n, 2, K) array.
    FMODE = CM.gaia_modes_on()
    if FMODE:
        A3 = np.zeros((n, 2, 3)); A3[:, 0, 0] = A3[:, 1, 1] = D.A_dt.values; A3[:, 0, 2] = D.A_pa.values; A3[:, 1, 2] = D.A_pd.values
        ms = D.mstar.values.astype(np.int64); flds = sorted(D.field.unique()); fid = pd.Categorical(D.field.values, categories=flds).codes
        WF = [SA.MODES[(SV, f_)]['W'] for f_ in flds]; KF = [w_.shape[2] for w_ in WF]; zoff = np.r_[0, np.cumsum(KF)].astype(int); nZ = int(zoff[-1])
        f_ix = {q: np.where(fid == q)[0] for q in range(len(flds))}
    else:
        nZ = 0
    z = np.zeros(nZ)

    def gz(z):
        g = np.zeros((n, 2))
        for q, ix in f_ix.items():
            V = WF[q] @ z[zoff[q]:zoff[q + 1]]
            g[ix] = np.einsum('nij,nj->ni', A3[ix], V[ms[ix]])
        return g

    def xz(X, rows, q, WA3):
        """sum over rows of X_i^T W_i A_i W_s(i) -> (p, K_q), chunked (never an (n, 3, K) array of all rows)."""
        Kq = KF[q]; out = np.zeros((X.shape[2], Kq))
        for c0 in range(0, len(rows), 4000):
            rr = rows[c0:c0 + 4000]; P = np.einsum('nji,njk->nik', X[rr], WA3[rr])
            out += P.transpose(1, 0, 2).reshape(X.shape[2], -1) @ WF[q][ms[rr]].reshape(-1, Kq)
        return out
    # --- init: per-VD affine (x~, y~) -> xi, rotated into the instrument frame, averaged per detector over visits (training rows)
    th = np.radians(D.sky_rot.values); Rr = np.stack([np.c_[np.cos(th), -np.sin(th)], np.c_[np.sin(th), np.cos(th)]], 1)   # R(+rot)
    Theta = np.zeros((det.max() + 1, 2, nI)); acc = {}
    for (v, d), ix in pd.DataFrame(dict(v=vis, d=det)).groupby(['v', 'd']).indices.items():
        ix = ix[train[ix]]
        # full order kI where the VD has >= 3 nI training rows (carries the optical distortion into the seed), else affine
        if len(ix) < 6: continue
        k_ = kI if len(ix) >= 3 * nI else 1; M_ = INST(xt[ix], yt[ix], k_)                                        # gxy: spec basis
        c = np.linalg.lstsq(M_, t[ix], rcond=None)[0]                                           # (nk, 2)
        Lr = np.zeros((2, nI)); Lr[:, :M_.shape[1]] = Rr[ix[0]] @ c.T                           # in the instrument frame
        acc.setdefault(d, []).append((Lr, k_ == kI, v))
    # the constant column carries a per-VISIT shift (boresight != rotation centre, ~40"): solve o_vd = c_d + s_v (two-way additive,
    # alternating means) before averaging, else detectors seen in different visit sets get inconsistent offsets (1.5" seed residual)
    sv = {}
    for _ in range(20):
        cd = {d: np.mean([l[:, 0] - sv.get(v, 0.0) for l, _, v in L], 0) for d, L in acc.items()}
        tmp = {}
        for d, L in acc.items():
            for l, _, v in L: tmp.setdefault(v, []).append(l[:, 0] - cd[d])
        sv = {v: np.mean(x, 0) for v, x in tmp.items()}
    for d, L in acc.items():
        full = [l for l, f_, _ in L if f_] or [l for l, _, _ in L]
        Theta[d] = np.mean(full, 0); Theta[d][:, 0] = cd[d]
    # per-row pixel -> sky Jacobian for the measurement covariance (constant: from the init linear part; |J| ~ 200 mas / px)
    Jp = np.zeros((n, 2, 2))
    for d, ix in det_ix.items():
        Ji = Theta[d][:, 1:3] / NORM                                                           # du / d(x, y) [mas / px]  (gxy: spec norm)
        Jp[ix] = np.einsum('nij,jk->nik', np.transpose(Rr[ix], (0, 2, 1)), Ji)                 # xi ~ R(-rot) u
    Cp = np.zeros((n, 2, 2)); Cp[:, 0, 0] = D.xErr.values ** 2; Cp[:, 1, 1] = D.yErr.values ** 2
    Cbase = np.einsum('nij,njk,nlk->nil', Jp, Cp, Jp) + Cg
    bands = sorted(set(D.band)); assert len(bands) == 1
    nE = (kE + 1) * (kE + 2) // 2; pE = 2 * nE; pI = 2 * nI; nD = det.max() + 1; nV = vis.max() + 1
    ridgeE = np.zeros(pE)
    for half in (0, nE): ridgeE[half + 3:half + nE] = 1.0 / SIGMA_Q ** 2                    # orders >= 2 of E only
    vd_ix = pd.DataFrame(dict(v=vis, d=det)).groupby(['v', 'd']).indices
    by_v = {}
    for (v, d), ix in vd_ix.items(): by_v.setdefault(v, []).append((d, ix))

    # per-VD affine random effect a_vd ~ N(0, SIGMA_A^2) (6 p: offset + linear in x~, y~ per axis): the visit-specific
    # detector-level term (turbulence / per-exposure detector shifts) that stage A's per-VD affine absorbs; nested in its visit
    vdid = pd.factorize(pd.Series(vis).astype(np.int64) * 100000 + det)[0]; nVD = vdid.max() + 1
    XA = vd_design(xt, yt, D.mag.values if MAGT else None); precA = PREC_A                    # gxy 11-07: + magnitude hinges (P2B_MAG_TERM)
    # instrument prior: orders >= 2 of Theta ~ N(0, SIGMA_I^2) (a detector with few stars cannot run away)
    hiI = np.array([j for j in range(nI) if j >= 3]); precI = np.zeros((2, nI)); precI[:, hiI] = 1.0 / SIGMA_I ** 2

    def model(Theta, Ev, a, beta, z=None):
        u = np.einsum('nij,nj->ni', Theta[det], mI); ut = u / U0
        XE = A.design2(A.mono(ut[:, 0], ut[:, 1], kE))
        pred = np.einsum('nij,nj->ni', XE, Ev[vis]) + np.einsum('nij,nj->ni', XA, a[vdid]) + Gd @ beta
        if FMODE and z is not None: pred = pred + gz(z)                                     # the Gaia-side field-mode offset of the targets
        return u, ut, XE, pred

    def prior_cost(Theta, Ev, a, z=None):
        return float(np.sum(Ev ** 2 * ridgeE) + np.sum(a ** 2 * precA) + np.sum(Theta ** 2 * precI) + (np.sum(z ** 2) if z is not None else 0.0))

    def fit_E_given_I(Theta, beta, W, use):
        """exact per-visit LSQ for the exposure parameters at fixed instrument / DCR (the seed step)."""
        u, ut, XE, _ = model(Theta, np.zeros((nV, pE)), np.zeros((nVD, PA)), beta); y = t - Gd @ beta; Ev = np.zeros((nV, pE))
        XtW = np.einsum('nij,nik->njk', XE, W)
        for v, ix in vis_ix.items():
            ix = ix[use[ix]]
            if len(ix) < 4: continue
            Ev[v] = np.linalg.solve(np.einsum('njk,nkl->jl', XtW[ix], XE[ix]) + np.diag(ridgeE), np.einsum('njk,nk->j', XtW[ix], y[ix]))
        return Ev

    def ml_floor(r, C, s):
        g = lambda f2: np.mean(np.einsum('ni,nij,nj->n', r[s], np.linalg.inv(C[s] + f2 * np.eye(2)), r[s])) - 2.0
        if g(0.0) <= 0: return 0.0
        lo, hi = -4.0, 8.0
        for _ in range(50):
            mid = (lo + hi) / 2
            if g(10 ** mid) > 0: lo = mid
            else: hi = mid
        return 10 ** hi

    def _visit_qr(v, lst, ixv, k, pb, nzv, zq, cols, Lw_all, XE, XA, XI, Gd, S_post):
        """11-07: per-visit posterior pieces by QR (see the call).  Returns Ni (pb, pb) and M = Ni Nbx (pb, |cols|); adds R22^T R22 to S_post."""
        from scipy.linalg import solve_triangular
        ur = ixv[use[ixv]]; m = len(ur); nc = len(cols)
        Xb = np.zeros((m, 2, pb)); Xx = np.zeros((m, 2, nc)); pos = {int(i): j for j, i in enumerate(ur)}
        Xb[:, :, :pE] = XE[ur]; Xx[:, :, k * pI + nzv:] = Gd[ur]
        for q, (d, ix) in enumerate(lst):
            iu = np.array([pos[int(i)] for i in ix if int(i) in pos], int)
            if not len(iu): continue
            Xb[iu, :, pE + PA * q: pE + PA * (q + 1)] = XA[ur[iu]]; Xx[iu, :, q * pI:(q + 1) * pI] = XI[ur[iu]]
        o_ = k * pI
        for q in zq:                                                     # field-mode columns of this visit's rows (per field block)
            iu = np.where(fid[ur] == q)[0]
            if len(iu): Xx[iu, :, o_:o_ + KF[q]] = np.einsum('nij,njk->nik', A3[ur[iu]], WF[q][ms[ur[iu]]])
            o_ += KF[q]
        Lt = np.transpose(Lw_all[ur], (0, 2, 1))                          # whitening: r^T W r = |L^T r|^2
        Xbw = np.einsum('nij,njp->nip', Lt, Xb).reshape(2 * m, pb); Xxw = np.einsum('nij,njp->nip', Lt, Xx).reshape(2 * m, nc)
        pr = np.r_[ridgeE, np.tile(precA, k)]; pk = pr > 0
        Pb = np.diag(np.sqrt(pr))[pk]
        Aug = np.vstack([np.hstack([Xbw, Xxw]), np.hstack([Pb, np.zeros((pk.sum(), nc))])])
        R = np.linalg.qr(Aug, mode='r'); R11 = R[:pb, :pb]; R12 = R[:pb, pb:]; R22 = R[pb:, pb:]
        S_post[np.ix_(cols, cols)] += R22.T @ R22
        dR = np.abs(np.diag(R11)) if R11.shape[0] == pb else np.zeros(pb)
        if R11.shape[0] == pb and dR.min() > 1e-10 * dR.max():
            Ri = solve_triangular(R11, np.eye(pb)); return Ri @ Ri.T, Ri @ R12
        Nbb_ = R11.T @ R11; Ni = _exact_inv(Nbb_); return Ni, Ni @ (R11.T @ R12)   # no-data directions (e.g. a visit without used rows)

    beta = np.zeros(nK); use = train.copy(); floor2 = 100.0; a = np.zeros((nVD, PA))
    W = np.linalg.inv(Cbase + floor2 * np.eye(2))
    Ev = fit_E_given_I(Theta, beta, W, use)
    lam = 1e-3
    for it in range(N_ITER):
        u, ut, XE, pred = model(Theta, Ev, a, beta, z); r = t - pred
        chi = np.einsum('ni,nij,nj->n', r, W, r); s = use & np.isfinite(chi)
        floor2 = max(ml_floor(r, Cbase, s), 1.0)
        if it >= 3: use = train & np.isfinite(chi) & (np.einsum('ni,nij,nj->n', r, np.linalg.inv(Cbase + floor2 * np.eye(2)), r) < CLIP ** 2 * 2)
        W = np.linalg.inv(Cbase + floor2 * np.eye(2)); W[~use] = 0.0
        cost0 = float(np.einsum('ni,nij,nj->', r, W, r)) + prior_cost(Theta, Ev, a, z)
        gu, gv = mono_grad(ut[:, 0], ut[:, 1], kE); ax_, ay_ = Ev[vis][:, :nE], Ev[vis][:, nE:]
        L = np.zeros((n, 2, 2))
        L[:, 0, 0] = np.sum(gu * ax_, 1) / U0; L[:, 0, 1] = np.sum(gv * ax_, 1) / U0; L[:, 1, 0] = np.sum(gu * ay_, 1) / U0; L[:, 1, 1] = np.sum(gv * ay_, 1) / U0
        XI = np.concatenate([L[:, :, 0:1] * mI[:, None, :], L[:, :, 1:2] * mI[:, None, :]], 2)          # (n, 2, pI)
        WE = np.einsum('nij,nik->njk', XE, W); WI = np.einsum('nij,nik->njk', XI, W); WG = np.einsum('nij,nik->njk', Gd, W)
        WA = np.einsum('nij,nik->njk', XA, W)
        nR = nD * pI + nZ + nK; S = np.zeros((nR, nR)); bR = np.zeros(nR); kb = slice(nD * pI + nZ, nR); zb0 = nD * pI
        for d, ix in det_ix.items():
            sl = slice(d * pI, (d + 1) * pI)
            S[sl, sl] += np.einsum('njk,nkl->jl', WI[ix], XI[ix]) + np.diag(precI.ravel())
            bR[sl] += np.einsum('njk,nk->j', WI[ix], r[ix]) - (precI * Theta[d]).ravel()
            S[sl, kb] += np.einsum('njk,nkl->jl', WI[ix], Gd[ix])
        S[kb, kb] += np.einsum('njk,nkl->jl', WG, Gd); bR[kb] += np.einsum('njk,nk->j', WG, r)
        S[kb, :nD * pI] = S[:nD * pI, kb].T
        if FMODE:                                                                                 # field-mode block and its cross terms
            WA3 = np.einsum('nij,njk->nik', W, A3)
            for q, ix in f_ix.items():
                Wq = WF[q]; Kq = KF[q]; zs = slice(zb0 + zoff[q], zb0 + zoff[q + 1]); ns = len(Wq)
                Q = np.zeros((ns, 3, 3)); np.add.at(Q, ms[ix], np.einsum('nai,naj->nij', A3[ix], WA3[ix]))
                gs = np.zeros((ns, 3)); np.add.at(gs, ms[ix], np.einsum('nai,na->ni', WA3[ix], r[ix]))
                S[zs, zs] += Wq.reshape(-1, Kq).T @ np.einsum('sab,sbk->sak', Q, Wq).reshape(-1, Kq) + np.eye(Kq)
                bR[zs] += Wq.reshape(-1, Kq).T @ gs.reshape(-1) - z[zoff[q]:zoff[q + 1]]
                dq = det[ix]
                for d in np.unique(dq):
                    sl = slice(d * pI, (d + 1) * pI); S[sl, zs] += xz(XI, ix[dq == d], q, WA3); S[zs, sl] = S[sl, zs].T
                S[kb, zs] += xz(Gd, ix, q, WA3); S[zs, kb] = S[kb, zs].T
        back = {}
        post_on = want_post and it == N_ITER - 1                                                  # gxy 11-06 (8th change): exact posterior for apply_b
        if post_on:                                                                               # 11-07: S_post = global priors + per-visit QR
            S_post = np.zeros((nR, nR)); post_v = {}; Lw_all = np.zeros((n, 2, 2)); Lw_all[use] = np.linalg.cholesky(W[use])
            for d in det_ix: S_post[d * pI:(d + 1) * pI, d * pI:(d + 1) * pI] += np.diag(precI.ravel())
            if FMODE: S_post[zb0:zb0 + nZ, zb0:zb0 + nZ] += np.eye(nZ)
        for v, lst in by_v.items():
            ixv = vis_ix[v]; k = len(lst); pb = pE + PA * k
            Nbb = np.zeros((pb, pb)); bb = np.zeros(pb)
            Nbb[:pE, :pE] = np.einsum('njk,nkl->jl', WE[ixv], XE[ixv]) + np.diag(ridgeE)
            bb[:pE] = np.einsum('njk,nk->j', WE[ixv], r[ixv]) - ridgeE * Ev[v]
            zq = sorted(set(fid[ixv].tolist())) if FMODE else []                               # field-mode blocks of this visit's fields
            zc = [np.arange(zb0 + zoff[q], zb0 + zoff[q + 1]) for q in zq]; nzv = int(sum(len(c_) for c_ in zc))
            cols = np.concatenate([np.arange(d * pI, (d + 1) * pI) for d, _ in lst] + zc + [np.arange(kb.start, nR)])
            Nbx = np.zeros((pb, len(cols)))
            Nbx[:pE, :] = np.concatenate([np.einsum('njk,nkl->jl', WE[ix], XI[ix]) for _, ix in lst]
                                         + [xz(XE, ixv[fid[ixv] == q], q, WA3) for q in zq] + [np.einsum('njk,nkl->jl', WE[ixv], Gd[ixv])], 1)
            vids = []
            for q, (d, ix) in enumerate(lst):
                sa = slice(pE + PA * q, pE + PA * q + PA); j = vdid[ix[0]]; vids.append(j)
                Nbb[sa, sa] = np.einsum('njk,nkl->jl', WA[ix], XA[ix]) + np.diag(precA)
                Nbb[:pE, sa] = np.einsum('njk,nkl->jl', WE[ix], XA[ix]); Nbb[sa, :pE] = Nbb[:pE, sa].T
                bb[sa] = np.einsum('njk,nk->j', WA[ix], r[ix]) - precA * a[j]
                Nbx[sa, q * pI:(q + 1) * pI] = np.einsum('njk,nkl->jl', WA[ix], XI[ix])
                Nbx[sa, k * pI + nzv:] = np.einsum('njk,nkl->jl', WA[ix], Gd[ix])
                if zq:
                    Nbx[sa, k * pI:k * pI + nzv] = np.concatenate([xz(XA, ix[fid[ix] == q], q, WA3) for q in zq], 1)
            if post_on:                                                                          # UNDAMPED visit block (priors included)
                # 11-07: QR elimination (no normal-equation subtraction).  Each detector's affine instrument terms are pinned only by the
                # a_vd prior (the data fix instrument + chip-exposure), i.e. ~1e-9 of the data precision: S - Nbx^T Nbb^-1 Nbx loses ~9 digits
                # there (Rubin g fold 0: S_post diagonal -5e-9, eigenvalues -1e15 / -162 after scaling).  Householder QR of the whitened
                # augmented design [[Xb, Xx], [sqrt(P_b), 0]] gives Nbb = R11^T R11, Nbx = R11^T R12 and the Schur complement R22^T R22 as a sum of
                # positive terms (square-root form: the small directions keep their accuracy).
                Ni_u, M_u = _visit_qr(v, lst, ixv, k, pb, nzv, zq, cols, Lw_all, XE, XA, XI, Gd, S_post)
                post_v[v] = (Ni_u, M_u, cols, np.array([d for d, _ in lst]), np.array(vids))
            Nbb[np.diag_indices(pb)] *= (1 + lam)
            Nbb_i = np.linalg.inv(Nbb + 1e-9 * np.trace(Nbb) / pb * np.eye(pb))
            S[np.ix_(cols, cols)] -= Nbx.T @ Nbb_i @ Nbx; bR[cols] -= Nbx.T @ Nbb_i @ bb
            back[v] = (Nbb_i, bb, Nbx, cols, vids)
        if it == N_ITER - 1: S_und = S.copy()                                                    # 11-05: undamped reduced system (for the saved covariance)
        dg = np.diag(S).copy(); S[np.diag_indices(nR)] += lam * dg + 1e-9 * np.mean(dg)          # LM damping + gauge ridge
        dx = np.linalg.solve(S, bR)
        dTh = dx[:nD * pI].reshape(nD, 2, nI); dbeta = dx[kb]; dz = dx[zb0:zb0 + nZ]
        dEv = np.zeros_like(Ev); da = np.zeros_like(a)
        for v, (Nbb_i, bb, Nbx, cols, vids) in back.items():
            db = Nbb_i @ (bb - Nbx @ dx[cols]); dEv[v] = db[:pE]; da[vids] = db[pE:].reshape(-1, PA)
        Th_n, Ev_n, a_n, be_n, z_n = Theta + dTh, Ev + dEv, a + da, beta + dbeta, z + dz
        _, _, _, pn = model(Th_n, Ev_n, a_n, be_n, z_n); rn = t - pn
        cost1 = float(np.einsum('ni,nij,nj->', rn, W, rn)) + prior_cost(Th_n, Ev_n, a_n, z_n)
        if cost1 < cost0:
            Theta, Ev, a, beta, z = Th_n, Ev_n, a_n, be_n, z_n; lam = max(lam / 3, 1e-6); acc_ = 'accept'
        else:
            lam *= 10; acc_ = 'reject'
        log(f'      GN it {it}: cost {cost0:.4e} -> {cost1:.4e} ({acc_}, lambda {lam:.0e}), chi2/dof {cost0 / max(2 * use.sum(), 1):.3f}, '
            f'floor {np.sqrt(floor2):.2f} mas, clipped {(train & ~use).sum() / max(train.sum(), 1):.4f}, rms a_vd {np.sqrt(np.mean(a[:, [0, 3]] ** 2)):.2f} mas' + (f', rms gamma_f/b {np.sqrt(np.mean(a[:, [6, 8]] ** 2)):.2f}/{np.sqrt(np.mean(a[:, [7, 9]] ** 2)):.2f} mas/mag' if MAGT else '')
            + (f', field modes: {nZ} z, rms {np.sqrt(np.mean(z ** 2)):.3f}' if FMODE else ''))
    _, _, _, pred = model(Theta, Ev, a, beta, z)
    pred[~np.isin(vis, [v for v in range(nV) if np.any(use[vis_ix[v]])])] = np.nan
    # 11-05 (user: learn what a good shrinkage prior for the run-to-run instrument change looks like from the well-constrained
    # detectors): the instrument coefficients, their detector keys and row counts, and (when want_cov) the marginal covariance of
    # Theta from the undamped reduced system of the last GN step (visit / VD blocks already eliminated): per-detector blocks and, with
    # P2B_RUNS, the cross block of the two run copies of each detector (keys d and d + 1000).
    keys = pd.unique(dkey); nrow = np.bincount(det[use], minlength=nD)
    info = dict(Theta=Theta.copy(), keys=np.asarray(keys), nrow=nrow, nI=nI, kI=kI, beta=beta.copy())
    # gxy (11-06, 7th change; for apply_b.py): the exposure / VD terms with their keys, the floor and the fitted-visit mask
    vfit = np.array([np.any(use[vis_ix[v]]) for v in range(nV)])
    info.update(Ev=Ev.copy(), a=a.copy(), vis_keys=np.asarray(pd.factorize(D.visit.values)[1]), vd_codes=np.asarray(pd.factorize(pd.Series(vis).astype(np.int64) * 100000 + det)[1]),
                floor2=float(floor2), vis_fitted=vfit, kE=kE, PA=PA, mag_term=MAGT, nZ=nZ, use=use.copy())
    if FMODE: info.update(z=z.copy(), z_fields=np.asarray(flds), z_off=zoff, z_files=np.asarray([SA.MODES[(SV, f_)]['path'] for f_ in flds]))
    if want_cov:
        Cv = np.linalg.inv(S_und + 1e-9 * np.mean(np.diag(S_und)) * np.eye(nR))
        info['cov_blocks'] = np.stack([Cv[d * pI:(d + 1) * pI, d * pI:(d + 1) * pI] for d in range(nD)])
        pos = {int(k): i for i, k in enumerate(keys)}; pairs = [(pos[k], pos[k + 1000]) for k in keys if k < 1000 and (k + 1000) in pos]
        info['pairs'] = np.array(pairs, int).reshape(-1, 2)
        info['cov_cross'] = np.stack([Cv[i * pI:(i + 1) * pI, j * pI:(j + 1) * pI] for i, j in pairs]) if pairs else np.zeros((0, pI, pI))
    if want_post:
        # gxy 11-06: joint Gaussian posterior of all parameters at the last GN linearisation: global x = (Theta, beta) with covariance Cx
        # (visit / VD blocks eliminated, undamped); per visit b_v = (E_v, a_vd of its detectors): Cov(b_v, b_w) = delta_vw Ni_v + M_v Cx[c_v, c_w] M_w^T,
        # Cov(b_v, x) = -M_v Cx[c_v, :], M_v = Ni_v Nbx_v.  Every cross-covariance between detections follows (apply_b.param_cov).
        # The instrument <-> exposure gauge (an affine map of u absorbed by every E_v) leaves S_post singular; predictions are gauge-invariant,
        # so any generalized inverse gives their exact covariance.  Jacobi-scaled symmetric eigendecomposition; directions below 1e-10 of the
        # largest eigenvalue (the gauge + float noise, incl. tiny negatives) are dropped; the gap is recorded so a real near-null direction
        # cannot be dropped silently.
        dg_ = np.diag(S_post)
        info['post_diag'] = dict(n_nonpos=int((dg_ <= 0).sum()), idx_nonpos=np.where(dg_ <= 0)[0][:50], min=float(dg_.min()), max=float(dg_.max()))
        # 11-07: Jacobi scale floored at sqrt(1e-12 max diag).  A detector seen in ONE training exposure has its constant instrument term
        # fully absorbed by that chip-exposure's a_vd (only the a prior separates them): the Schur subtraction then leaves its S_post
        # diagonal at rounding level (Rubin g fold 0: -5e-9 vs max 8.7); clipping it to 1e-300 blew those rows up to eigenvalues -1e15.
        # Predictions depend only on the data-fixed sum, so the direction is prediction-invariant: with the floor it lands at ~0 and is
        # dropped with the gauge.  Guard: an eigenvalue below -1e-6 of the largest = a truly indefinite S_post -> hard error.
        dS = np.sqrt(np.clip(dg_, 1e-12 * dg_.max(), None)); St = S_post / dS[:, None] / dS[None, :]; St = 0.5 * (St + St.T)
        lam_, V_ = np.linalg.eigh(St); keep = lam_ > GAUGE_REL * lam_[-1]
        if lam_[0] < -1e-6 * lam_[-1]:
            raise SystemExit(f'posterior: S_post indefinite (lowest eigenvalue {lam_[0] / lam_[-1]:.2e} of the largest)')
        # 11-07: the instrument <-> exposure gauge is broken only by the weak order >= 2 priors, so its eigenvalues sit at 1e-13..1e-9 of
        # the largest (SDSS COSMOS: 6 of them, then 1e-3); the old 1e-10 cut kept 3 and their 1/lambda inflated param_var (x60 vs the dense
        # J H+ J^T, gaia_corr_mc GCMC_DENSE).  Cut at GAUGE_REL with a REQUIRED spectral gap (hard error otherwise: never a silent cut).
        if (~keep).any() and keep.any() and lam_[keep][0] < GAUGE_GAP * max(np.abs(lam_[~keep]).max(), 1e-300):
            raise SystemExit(f'posterior: no spectral gap at the gauge cut (largest |dropped| {np.abs(lam_[~keep]).max() / lam_[-1]:.2e}, smallest kept {lam_[keep][0] / lam_[-1]:.2e})')
        Cx = (V_[:, keep] / lam_[keep]) @ V_[:, keep].T / dS[:, None] / dS[None, :]
        info['post_spectrum'] = dict(n_dropped=int((~keep).sum()), dropped=lam_[~keep] / lam_[-1], lowest_kept=lam_[keep][:4] / lam_[-1], cut=GAUGE_REL, gap=GAUGE_GAP)
        info['post'] = dict(Cx=Cx, nI=nI, pI=pI, pE=pE, nK=nK, nR=nR,
                            visits={v: dict(Ni=Ni, M=M_, cols=cols, dets=dts, vids=vds) for v, (Ni, M_, cols, dts, vds) in post_v.items()})
    return pred, Cbase, floor2, info


def run(kI, kE, fields):
    t0 = time.time(); arm = f'I{kI}E{kE}_A{SIGMA_A:g}_S{SIGMA_I:g}' + ('_R' if RUNS else '') + ('_cxs' if os.environ.get('GXY_COLOUR') == 'xs' else '') + os.environ.get('P2B_SUFFIX', '') + CM.err_scale_tag() + MAG_TAG + CM.gaia_tag()
    od = SP['root'] / '_pool' / (('gxy_' if SV == 'rubin' else 'p2b_') + arm); od.mkdir(parents=True, exist_ok=True)
    D = load_all(fields)
    cs = D.drop_duplicates('source_id').c.values
    knots = np.unique(np.round(np.quantile(cs, [0.01, 0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95, 0.99]), 3)); c0 = float(np.median(cs))
    log(f'{SV} {arm}: {len(D):,} rows, {D.source_id.nunique():,} stars, {D.visit.nunique()} visits, {D.groupby(["detector", "band"]).ngroups} (d, b); '
        f'colour {D.c_src.value_counts().to_dict()}; knots {knots.tolist()}')
    R = np.full((len(D), 2), np.nan); C = np.full((len(D), 2, 2), np.nan)
    for b in sorted(D.band.unique()):
        ib = np.where(D.band.values == b)[0]; Db = D.iloc[ib].reset_index(drop=True)
        for fo in range(NF):
            t1 = time.time(); tr = Db.fold.values != fo
            if MINV:                                                      # spec min_train_visit: an exposure with fewer training calibrators
                nt = pd.Series(tr).groupby(Db.visit.values).transform('sum').values   # is neither fitted nor scored in this fold (11-06: SDSS one-field
                low = nt < MINV; tr = tr & ~low                           # exposures with < 10 gave 400" held-out residuals); coverage reported
                if low.any(): log(f'  band {b} fold {fo}: {int(low.sum()):,} rows in {len(set(Db.visit.values[low]))} exposures with < {MINV} training calibrators -> not fitted / scored')
            log(f'  band {b} fold {fo}: {tr.sum():,} train / {(~tr).sum():,} held out')
            pred, Cb, f2, info = fit_band(Db, kI, kE, knots, c0, tr, want_cov=(fo == 0))
            np.savez(od / f'instrument_{b}_fold{fo}.npz', **{k_: v_ for k_, v_ in info.items()})
            te = ib[~tr]; R[te] = (Db[['xi_g', 'eta_g']].values - pred)[~tr]; C[te] = Cb[~tr]
            log(f'  band {b} fold {fo}: floor {np.sqrt(f2):.2f} mas ({time.time() - t1:.0f} s)')
    rows = []
    for f in sorted(D.field.unique()):
        for b in sorted(D.band.unique()):
            for lab, extra in (('all', None), ('G<18', 18)):
                s = (D.field.values == f) & (D.band.values == b) & ((D.gmag.values < extra) if extra else True)
                rows.append(dict(survey=SV, field=f, arm=arm, band=b, sel=lab, **A.metrics(D, R, C, s)))
    S = pd.DataFrame(rows); S.to_csv(od / 'cv_summary.csv', index=False)
    P = D[['field', 'visit', 'detector', 'band', 'sourceId', 'source_id', 'gmag', 'fold']].copy(); P['r0'] = R[:, 0].astype(np.float32); P['r1'] = R[:, 1].astype(np.float32)
    P.to_parquet(od / 'cv_rows.parquet', index=False)
    json.dump(dict(survey=SV, arm=arm, kI=kI, kE=kE, min_train_visit=MINV, norm=NORM, U0=U0, inst=INST.__name__, sigma_q=SIGMA_Q, sigma_a=SIGMA_A, sigma_i=SIGMA_I, eras=RUNS, mag_term=MAGT,
                   n_iter=N_ITER, fields=sorted(D.field.unique()), knots=knots.tolist(), c0=c0, n=len(D), created=time.strftime('%F %T')), open(od / 'meta.json', 'w'), indent=1)
    a = S[S.sel == 'all']
    for f in sorted(a.field.unique()):
        log(f'  {f:14s} ML excess z/p ' + ' '.join(f'{r.band}:{r.exml_z:.1f}/{r.exml_p:.1f}' for r in a[a.field == f].itertuples()))
    log(f'{SV} {arm}: done ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    kI, kE = int(sys.argv[2]), int(sys.argv[3])
    fields = sys.argv[4:] or sorted(p.parent.name for p in SP['root'].glob('*/meta.json'))
    run(kI, kE, fields)
