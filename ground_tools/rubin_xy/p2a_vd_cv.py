#!/usr/bin/env python3
"""P2 stage A of XY_CALIB_DESIGN.md (11-04): per visit-detector (VD) models from pixel x, y against Gaia, star-fold cross-validated,
compared with DP2's published ra / dec.  Exploratory model selection only (NOT the production likelihood, which is P4).

Why per VD first: in the three development fields each (detector, band) appears in a MEDIAN OF ONE visit, so the static instrument
model I_{d,b} of the design must be pooled across all DP2 fields (stage B, after extract_all).  Stage A asks how good x, y gets with
no shared instrument at all, and how DP2's WCS compares on the same held-out stars.

Data per field (full_xy/<F>/): Gaia calibrators (gaia.cal: 5p, RUWE < 1.4, excess-noise sig < 2), point sources, with a Rubin colour.
Gaia v3real3 positions propagated in full 5D to each exposure midpoint (extract_xy.propagate; 5x5 -> 2x2 at the epoch).
Target: Gaia (alpha*, delta) at the epoch -> gnomonic (xi, eta) [mas] about the VISIT boresight.
Models (each fitted per VD, 2-D weighted LSQ with a 2x2 covariance per row):
  dp2        DP2 ra / dec -> (xi, eta), no fit.  NB DP2's WCS was fitted to Gaia DR3 using these stars (calib_astrometry_used is
             False for every row in DP2 Source, i.e. not populated), so its residuals here are training residuals; ours are held out.
  dp2aff     DP2 (xi, eta) + per-VD affine (6 p) fitted to Gaia = the current cal1102 pipeline's image model
  xy1..xy5   pixel (x, y) -> (xi, eta) polynomial of order k per VD (2 x (k+1)(k+2)/2 p)
  +D         the same plus a global DCR term per band: spline (hat basis, knots at training-colour quantiles; f(c0 = median) = 0,
             the constant belongs to the VD offset) x tan z along the zenith direction (sin q, cos q), eliminated exactly by a Schur
             complement over the VD blocks.
Noise: C_i = J diag(xErr^2, yErr^2) J^T (J = the VD's fitted linear part; DP2 arms use raErr / decErr / ra_dec_Cov) + C_gaia,i + f^2 I;
f per band from the training excess (two passes); 5 sigma clipping on training rows (two passes).
CV: star folds crc32(source_id) % 5; every held-out residual comes from a fit that never saw that star.
Metrics per band (held-out): n, chi2/dof with C_meas + C_gaia (no floor), excess sigma = sqrt(max(0, <r^2 - C>)) per axis
[mas], along / across zenith, robust MAD versions, and the same for bright stars (G < 18).
Output full_xy/<F>/p2a/{cv_rows.parquet, cv_summary.csv}.  Usage: p2a_vd_cv.py <field> ..."""
import sys, json, time, zlib, numpy as np, pandas as pd
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
import extract_xy as EX
import rubin_resid as RR
OUT = EX.OUT; NF = 5; CLIP = 5.0
log = lambda *a: print(time.strftime('%m-%d %H:%M:%S'), *a, flush=True)


def mono(u, v, k):
    return np.stack([u ** (i - j) * v ** j for i in range(k + 1) for j in range(i + 1)], 1)


def hats(c, K, c0):
    c = np.clip(c, K[0], K[-1]); Hm = np.zeros((len(c), len(K)))
    for k in range(len(K)):
        if k > 0:
            m = (c >= K[k - 1]) & (c <= K[k]); Hm[m, k] = (c[m] - K[k - 1]) / (K[k] - K[k - 1])
        if k < len(K) - 1:
            m = (c >= K[k]) & (c < K[k + 1]); Hm[m, k] = (K[k + 1] - c[m]) / (K[k + 1] - K[k])
    # f(c0) = 0: subtract the hat values at c0 (keeps the basis linear and makes the constant the VD's)
    h0 = np.zeros(len(K))
    for k in range(len(K)):
        if k > 0 and K[k - 1] <= c0 <= K[k]: h0[k] = (c0 - K[k - 1]) / (K[k] - K[k - 1])
        if k < len(K) - 1 and K[k] <= c0 < K[k + 1]: h0[k] = (K[k + 1] - c0) / (K[k + 1] - K[k])
    return (Hm - h0)[:, 1:]                                         # drop one column: sum of hats = 1 is the constant (gauge)


def design2(M):
    """per-row (n, p) monomials -> (n, 2, 2p) block design for (xi, eta)."""
    n, p = M.shape; X = np.zeros((n, 2, 2 * p)); X[:, 0, :p] = M; X[:, 1, p:] = M; return X


def load(f):
    d = OUT / f
    D = pd.read_parquet(d / 'det.parquet'); I = pd.read_parquet(d / 'img.parquet'); G = pd.read_parquet(d / 'gaia.parquet')
    O = pd.read_parquet(d / 'obj.parquet', columns=['obj', 'c', 'c_err', 'c_src'])
    m = (D.gaia_row >= 0).to_numpy().copy(); m[m] = G.cal.values[D.gaia_row.values[m]]
    D = D[m & D.point.values & (D.obj.values >= 0)].reset_index(drop=True)
    D = D.merge(O, on='obj', how='left'); D = D[np.isfinite(D.c) & (D.c_err < 0.1)].reset_index(drop=True)
    D = D.merge(I, on=['visit', 'detector', 'band'], how='left', validate='many_to_one')
    D['source_id'] = G.source_id.values[D.gaia_row.values]; D['gmag'] = G.gmag.values[D.gaia_row.values]
    D['fold'] = [zlib.crc32(str(s).encode()) % NF for s in D.source_id.values]
    # Gaia at the epoch (full 5D), per visit (one Earth position per visit)
    xg = np.zeros((len(D), 2)); Cg = np.zeros((len(D), 2, 2)); xd = np.zeros((len(D), 2)); Cd = np.zeros((len(D), 2, 2))
    for vis, ix in D.groupby('visit').indices.items():
        r = D.iloc[ix[0]]; Gs = G.iloc[D.gaia_row.values[ix]]
        ra, de, C = EX.propagate(Gs, r.mjd, (r.earth_x, r.earth_y, r.earth_z))
        xg[ix] = np.c_[RR.gnom(ra, de, r.bore_ra, r.bore_dec)]; Cg[ix] = C
        xd[ix] = np.c_[RR.gnom(D.ra.values[ix], D.dec.values[ix], r.bore_ra, r.bore_dec)]
    # DP2 covariance: raErr / decErr [deg] and ra_dec_Cov [deg^2] (raErr along alpha* as in Rubin's schema)
    s2 = EX.MAS ** 2
    Cd[:, 0, 0] = D.raErr.values ** 2 * s2; Cd[:, 1, 1] = D.decErr.values ** 2 * s2; Cd[:, 0, 1] = Cd[:, 1, 0] = np.nan_to_num(D.ra_dec_Cov.values) * s2
    D[['xi_g', 'eta_g']] = xg; D[['xi_d', 'eta_d']] = xd
    return D, Cg, Cd


def fit_field(D, Cg, Cd, model, dcr, knots, c0):
    """returns held-out residuals (n, 2) [mas] and the model measurement cov (n, 2, 2) for every row (each from its fold's fit)."""
    n = len(D); R = np.full((n, 2), np.nan); Cm_all = np.full((n, 2, 2), np.nan)
    t = D[['xi_g', 'eta_g']].values
    if model == 'dp2':
        R[:] = D[['xi_d', 'eta_d']].values - t; Cm_all[:] = Cd + Cg; return R, Cm_all, np.zeros(n, bool)
    vd = pd.factorize(D.visit.astype(str) + ':' + D.detector.astype(str))[0]; nvd = vd.max() + 1
    if model == 'dp2aff':
        # per-VD affine on DP2 (xi, eta) relative to the VD median position
        k = 1; src = D[['xi_d', 'eta_d']].values
        u0 = pd.Series(src[:, 0]).groupby(vd).transform('median').values; v0 = pd.Series(src[:, 1]).groupby(vd).transform('median').values
        U, V = (src[:, 0] - u0) / 4e5, (src[:, 1] - v0) / 4e5
    else:
        k = int(model[2:]); U = (D.x.values - D.xSize.values / 2) / 2000; V = (D.y.values - D.ySize.values / 2) / 2000
    M = mono(U, V, k); X = design2(M); p2 = X.shape[2]
    Hc = hats(D.c.values, knots, c0) if dcr else np.zeros((n, 0))
    zhat = np.c_[np.sin(D.q.values), np.cos(D.q.values)]
    Gd = (Hc[:, None, :] * (D.tanz.values[:, None] * zhat)[:, :, None]) if dcr else np.zeros((n, 2, 0))   # (n, 2, K)
    bands = D.band.values; ub = sorted(set(bands)); bidx = np.array([ub.index(b) for b in bands]); nK = Gd.shape[2]
    # measurement covariance in (xi, eta): pixel errors through the VD's linear Jacobian (from a first unweighted order-1 fit)
    if model == 'dp2aff':
        Cmeas = Cd.copy()
    else:
        J = np.zeros((nvd, 2, 2))
        for j, ix in pd.Series(np.arange(n)).groupby(vd).indices.items():
            A = np.c_[np.ones(len(ix)), D.x.values[ix], D.y.values[ix]]
            J[j] = np.linalg.lstsq(A, t[ix], rcond=None)[0][1:].T          # d(xi, eta) / d(x, y)  [mas / px]
        Jr = J[vd]; Cp = np.zeros((n, 2, 2)); Cp[:, 0, 0] = D.xErr.values ** 2; Cp[:, 1, 1] = D.yErr.values ** 2
        Cmeas = np.einsum('nij,njk,nlk->nil', Jr, Cp, Jr)
    Cbase = Cmeas + Cg; Cm_all[:] = Cbase
    clipped = np.zeros(n, bool)
    for fo in range(NF):
        tr = (D.fold.values != fo); te = ~tr
        floor2 = np.full(len(ub), 25.0); use = tr.copy()
        for it in range(3):
            C = Cbase + floor2[bidx][:, None, None] * np.eye(2); W = np.linalg.inv(C)
            # per-VD normal blocks, Schur-eliminated onto the global DCR block (per band)
            A_loc = {}; Sg = np.zeros((len(ub), nK, nK)); bg = np.zeros((len(ub), nK)); ok_vd = np.zeros(nvd, bool)
            XtW = np.einsum('nij,nik->njk', X, W)                              # (n, 2p, 2)
            GtW = np.einsum('nij,nik->njk', Gd, W) if nK else None
            for j, ix in pd.Series(np.arange(n)).groupby(vd).indices.items():
                ixt = ix[use[ix]]
                if len(ixt) < 1.5 * p2 / 2 + 3: continue
                Naa = np.einsum('njk,nkl->jl', XtW[ixt], X[ixt]); ba = np.einsum('njk,nk->j', XtW[ixt], t[ixt])
                Naa += 1e-9 * np.trace(Naa) / p2 * np.eye(p2)
                Li = np.linalg.inv(Naa); ok_vd[j] = True
                if nK:
                    Nag = np.einsum('njk,nkl->jl', XtW[ixt], Gd[ixt]); Ngg = np.einsum('njk,nkl->jl', GtW[ixt], Gd[ixt]); bgj = np.einsum('njk,nk->j', GtW[ixt], t[ixt])
                    b_ = bidx[ix[0]]; Sg[b_] += Ngg - Nag.T @ Li @ Nag; bg[b_] += bgj - Nag.T @ Li @ ba
                    A_loc[j] = (Li, Nag, ba)
                else:
                    A_loc[j] = (Li, None, ba)
            beta = np.zeros((len(ub), nK))
            if nK:
                for b_ in range(len(ub)):
                    if np.any(Sg[b_]): beta[b_] = np.linalg.solve(Sg[b_] + 1e-9 * np.eye(nK), bg[b_])
            pred = np.full((n, 2), np.nan)
            for j, (Li, Nag, ba) in A_loc.items():
                ix = np.where(vd == j)[0]; b_ = bidx[ix[0]]
                gb = Gd[ix] @ beta[b_] if nK else 0.0
                a = Li @ (ba - (Nag @ beta[b_] if nK else 0.0))
                pred[ix] = X[ix] @ a + gb
            r = t - pred
            chi = np.einsum('ni,nij,nj->n', r, W, r)
            for b_ in range(len(ub)):
                s = use & (bidx == b_) & np.isfinite(chi)
                ex = np.mean(r[s] ** 2, 0) - np.mean(np.diagonal(Cbase[s], axis1=1, axis2=2), 0)
                floor2[b_] = max(float(np.mean(ex)), 1.0)
            if it < 2: use = tr & np.isfinite(chi) & (chi < CLIP ** 2 * 2)       # 2-D chi2 (2 dof) ~ 5 sigma per axis
        R[te] = r[te]; clipped[tr] |= ~use[tr] & np.isfinite(chi[tr])
    return R, Cm_all, clipped


def metrics(D, R, C, sel):
    zhat = np.c_[np.sin(D.q.values), np.cos(D.q.values)]; phat = np.c_[np.cos(D.q.values), -np.sin(D.q.values)]
    ok = sel & np.all(np.isfinite(R), 1)
    r = R[ok]; c = C[ok]; out = dict(n=int(ok.sum()))
    if not ok.sum(): return out
    W = np.linalg.inv(c); out['chi2dof'] = float(np.mean(np.einsum('ni,nij,nj->n', r, W, r)) / 2)
    for nm, e in (('z', zhat[ok]), ('p', phat[ok])):
        rr = np.einsum('ni,ni->n', r, e); cc = np.einsum('ni,nij,nj->n', e, c, e)
        out[f'ex_{nm}'] = float(np.sqrt(max(0.0, np.mean(rr ** 2) - np.mean(cc))))
        mad = 1.4826 * np.median(np.abs(rr - np.median(rr)))
        out[f'exrob_{nm}'] = float(np.sqrt(max(0.0, mad ** 2 - np.median(cc))))
        out[f'rms_{nm}'] = float(np.sqrt(np.mean(rr ** 2)))
        # ML excess: the s >= 0 with <r^2 / (c + s^2)> = 1 (bisection on log s^2; 0 if the quoted errors already suffice)
        g = lambda s2: np.mean(rr ** 2 / (cc + s2)) - 1
        if g(0.0) <= 0: out[f'exml_{nm}'] = 0.0
        else:
            lo, hi = -6.0, 8.0
            for _ in range(60):
                mid = (lo + hi) / 2
                if g(10 ** mid) > 0: lo = mid
                else: hi = mid
            out[f'exml_{nm}'] = float(np.sqrt(10 ** hi))
    return out


def run(f):
    t0 = time.time(); od = EX.guard_output(OUT / f / 'p2a'); od.mkdir(exist_ok=True)
    D, Cg, Cd = load(f)
    if len(D) < 1000:                                                     # 11-04: too few calibrators for per-VD CV (bulge: DP2 Source ~empty)
        log(f'{f}: SKIPPED, {len(D)} calibrator detections (< 1000)'); json.dump(dict(field=f, skipped=f'{len(D)} calibrator detections'), open(od / 'meta.json', 'w')); return
    tr_c = D.drop_duplicates('source_id').c.values
    knots = np.unique(np.round(np.quantile(tr_c, [0.01, 0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95, 0.99]), 3)); c0 = float(np.median(tr_c))
    log(f'{f}: {len(D):,} calibrator detections, {D.source_id.nunique():,} stars, {D.groupby(["visit", "detector"]).ngroups} VDs, '
        f'bands {D.band.value_counts().to_dict()}; colour {D.c_src.value_counts().to_dict()}; knots {knots.tolist()} c0 {c0:.3f}')
    rows = []; keep = {}
    for model in ('dp2', 'dp2aff', 'xy1', 'xy2', 'xy3', 'xy4', 'xy5'):
        for dcr in ((False,) if model == 'dp2' else (False, True)):
            t1 = time.time(); R, C, clip = fit_field(D, Cg, Cd, model, dcr, knots, c0); arm = model + ('+D' if dcr else '')
            keep[arm] = R
            for b in sorted(D.band.unique()):
                for lab, s in (('all', D.band.values == b), ('G<18', (D.band.values == b) & (D.gmag.values < 18))):
                    m = metrics(D, R, C, s); rows.append(dict(field=f, arm=arm, band=b, sel=lab, clip_frac=float(clip[D.band.values == b].mean()), **m))
            a = pd.DataFrame([r for r in rows if r['arm'] == arm and r['sel'] == 'all'])
            a = a[a.n > 0] if 'exml_z' in a else a.iloc[:0]                # 11-04: bulge fields (DP2 Source ~empty) leave bands with no rows
            log(f'  {arm:9s} ML excess z/p (mas) ' + ' '.join(f'{r.band}:{r.exml_z:.1f}/{r.exml_p:.1f}' for r in a.itertuples()) + f'  ({time.time() - t1:.0f} s)')
    S = pd.DataFrame(rows); S.to_csv(od / 'cv_summary.csv', index=False)
    P = D[['visit', 'detector', 'band', 'source_id', 'gmag', 'c', 'tanz', 'q', 'x', 'y', 'fold']].copy()
    for arm, R in keep.items(): P[f'{arm}_r0'] = R[:, 0].astype(np.float32); P[f'{arm}_r1'] = R[:, 1].astype(np.float32)
    P.to_parquet(od / 'cv_rows.parquet', index=False)
    json.dump(dict(field=f, knots=knots.tolist(), c0=c0, created=time.strftime('%F %T'), n=len(D)), open(od / 'meta.json', 'w'))
    log(f'{f}: done ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    for f in sys.argv[1:]: run(f)
