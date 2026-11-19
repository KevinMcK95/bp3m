#!/usr/bin/env python3
"""11-10 DESIGN.md section 7 step (2): decompose the per-VD polynomial coefficients (vd_coeffs.py) into a static instrument part, an
exposure part, a sibling-group part and a VD-specific part, per survey -- the measured widths for the sibling / detector priors.

Coefficients theta_{v,d} (2 x P: xi row, eta row; p2a monomials of the normalised detector pixels) map a detector's pixels to the
visit's gnomonic (xi, eta) about the boresight.  Model (pooled over every field of the survey; the instrument is the same):
    theta_{v,d} = A_v I_{d,b} + t_v e_0^T + Delta_{v,d}
  I_{d,b}  static map of detector d in band b, instrument frame (2 x P)
  A_v, t_v exposure-level focal-plane affine: 2 x 2 (sky rotation, plate scale, differential refraction, shear) + shift; acting on the
           output side it is exactly an affine of the focal-plane coordinates I_{d,b}(U, V), so it changes every monomial consistently
  Delta    deviation; reported in the instrument frame, A_v^-1 Delta, so exposures with different sky rotations are comparable.
Fit: alternating weighted least squares on WELL-SUPPORTED VDs only (coverage >= COV_MIN, n_used >= N_MIN; weights = 1 / measurement
variance of each coefficient, from vd_coeffs' cov), A_v initialised as a rotation by +-sky_rot; the sign kept is the one whose fitted A_v rotations track sgn * sky_rot (chi2 is
the same for both once A_v is free).
A detector-band needs >= 3 exposures, an exposure >= 4 well-supported detectors.  Gauge (I -> G I, A -> A G^-1) does not change Delta
but does rescale Delta' = A^-1 Delta: pinned each iteration by mean_e R0_e^T A_e = 1 (R0 = nominal sky rotation).  ALS runs to
convergence (relative chi2 change < PC_RTOL); unsupported exposures are kept out of every sum (11-11 fixes).
Variance components per (band, coefficient), method of moments on Delta' = A_v^-1 Delta minus the measurement variance (rotated):
    tau2_total = <Delta'^2 - s2_meas>,  sibling cell = (field, band, night) x detector: tau2_sib = between-cell excess (one-way ANOVA with
    unequal group sizes), tau2_vd = tau2_total - tau2_sib.  Night = floor(mjd - site longitude / 360 - 0.5).
Leave-field-out: the instrument maps are refit without each field only in step (3) (prior USE); this census describes the pooled data.
Output census/<survey>/prior_census_<arm>.{csv,json} (components per band x coefficient; exposure-affine summary) and
prior_census_<arm>_delta.parquet (per-VD deviations).  Usage: prior_census.py <survey> [arm=xy3pD]"""
import os, sys, json, time, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gxy import common as CM
from gxy.specs import SPECS

COV_MIN, N_MIN, NEXP_MIN, NDET_MIN = 0.8, 300, 3, 4
NIT_MAX, RTOL = int(os.environ.get('PC_NIT_MAX', 300)), float(os.environ.get('PC_RTOL', 1e-7))   # 11-11: ALS to convergence (was a fixed 15)
log = lambda *a: print(time.strftime('%m-%d %H:%M:%S'), *a, flush=True)


def monos(k):
    return [f'u{i - j}v{j}' for i in range(k + 1) for j in range(i + 1)]


def load(sv, arm):
    sp = SPECS[sv]; T, A_, C_ = [], [], []
    for d in sorted(sp['root'].iterdir()):
        sub = d / ('gxy_p2a' if sv == 'rubin' else 'p2a')
        if not (sub / f'vd_coeffs_{arm}.npz').exists(): continue
        z = np.load(sub / f'vd_coeffs_{arm}.npz'); t = pd.read_parquet(sub / f'vd_coeffs_{arm}.parquet')
        if len(t) != len(z['a']): raise SystemExit(f'{d.name}: vd_coeffs table / npz length differ')
        T.append(t); A_.append(z['a']); C_.append(z['cov']); k = int(z['k'])
    if not T: raise SystemExit(f'{sv}: no vd_coeffs_{arm} files')
    T = pd.concat(T, ignore_index=True); a = np.concatenate(A_); c = np.concatenate(C_)
    log(f'{sv} {arm}: {T.field.nunique()} fields, {len(T):,} VDs ({int(T.fitted.sum()):,} fitted)')
    return T, a, c, k


def gauge(A, I, phi, gfit):
    """Pin the (I -> G I, A -> A G^-1) gauge on the fit-set exposures gfit: mean polar stretch of A_e = 1, then circular-mean offset
    of the rotation part from phi_e = 0.  Returns (A, I, concentration of the rotation offsets)."""
    for _ in range(3):                                                  # stretch normalisation changes the polar factors slightly
        W, _s, Vt = np.linalg.svd(A[gfit]); U = W @ Vt
        G = np.einsum('eji,ejk->ik', U, A[gfit]) / len(gfit); G = 0.5 * (G + G.T)
        A = np.einsum('eij,jk->eik', A, np.linalg.inv(G)); I = np.einsum('ij,njp->nip', G, I)
    W, _s, Vt = np.linalg.svd(A[gfit]); U = W @ Vt
    z = np.exp(1j * (np.arctan2(U[:, 1, 0], U[:, 0, 0]) - phi)); zm = z.mean(); d = np.angle(zm)
    Rm = np.array([[np.cos(d), np.sin(d)], [-np.sin(d), np.cos(d)]])   # R(-d)
    A = np.einsum('eij,jk->eik', A, Rm); I = np.einsum('ij,njp->nip', Rm.T, I)
    return A, I, float(abs(zm))


def gn_refine(th, w, good, E, DB, A, I, t, phi, gfit, P, maxit=None, rtol=None):
    """11-11: joint Gauss-Newton on (A_v, t_v, I_db) from the ALS state (ALS alone crawls on the real data: chi2 still falling after
    3000 iterations).  Sparse normal equations over the fit-set exposures / detector-bands, a tiny Levenberg damping for the gauge
    null space (re-pinned by gauge() after every step); step halving if chi2 rises.  Returns (A, I, t, chi2, converged)."""
    import scipy.sparse as sps, scipy.sparse.linalg as spl
    maxit = maxit or int(os.environ.get('PC_GN_MAX', 50)); rtol = rtol or float(os.environ.get('PC_GN_RTOL', 1e-10))
    g = np.where(good)[0]; eu = np.unique(E[g]); du = np.unique(DB[g])
    ei = np.full(E.max() + 1, -1); ei[eu] = np.arange(len(eu)); di = np.full(DB.max() + 1, -1); di[du] = np.arange(len(du))
    nA = 4 * len(eu); nI = 2 * P * len(du); nt = 2 * len(eu); npar = nA + nI + nt
    n_, r_, p_ = np.meshgrid(np.arange(len(g)), np.arange(2), np.arange(P), indexing='ij'); n_, r_, p_ = n_.ravel(), r_.ravel(), p_.ravel()
    rows_n = g[n_]; e_ = ei[E[rows_n]]; d_ = di[DB[rows_n]]; sw = np.sqrt(w[rows_n, r_, p_]); nr = len(n_)
    def chi2(A, I, t):
        pr = np.einsum('nij,njp->nip', A[E[g]], I[DB[g]]); pr[:, :, 0] += t[E[g]]
        return float(np.sum((th[g] - pr) ** 2 * w[g]))
    def jac(A, I):
        ridx, cidx, val = [], [], []
        for i in range(2):                                              # d/dA[e, r, i] = I[db, i, p]
            ridx.append(np.arange(nr)); cidx.append(4 * e_ + 2 * r_ + i); val.append(I[DB[rows_n], i, p_])
            ridx.append(np.arange(nr)); cidx.append(nA + d_ * 2 * P + i * P + p_); val.append(A[E[rows_n], r_, i])   # d/dI[db, i, p] = A[e, r, i]
        m0 = p_ == 0; ridx.append(np.where(m0)[0]); cidx.append(nA + nI + 2 * e_[m0] + r_[m0]); val.append(np.ones(int(m0.sum())))
        ri = np.concatenate(ridx); ci = np.concatenate(cidx); v = np.concatenate(val) * sw[ri]
        return sps.csr_matrix((v, (ri, ci)), shape=(nr, npar))
    c0 = chi2(A, I, t); conv = False
    for it in range(maxit):
        pr = np.einsum('nij,njp->nip', A[E[rows_n]][np.arange(nr), r_][:, None, :], I[DB[rows_n]][np.arange(nr), :, p_][:, :, None])[:, 0, 0]
        res = (th[rows_n, r_, p_] - pr - np.where(p_ == 0, t[E[rows_n], r_], 0.0)) * sw
        J = jac(A, I); N = (J.T @ J).tocsc(); b = J.T @ res
        dg = N.diagonal(); N = N + sps.diags(1e-9 * np.where(dg > 0, dg, 1.0))
        dx = spl.spsolve(N, b)
        step = 1.0
        while True:
            A2 = A.copy(); I2 = I.copy(); t2 = t.copy()
            A2[eu] += step * dx[:nA].reshape(len(eu), 2, 2); I2[du] += step * dx[nA:nA + nI].reshape(len(du), 2, P); t2[eu] += step * dx[nA + nI:].reshape(len(eu), 2)
            c1 = chi2(A2, I2, t2)
            if c1 <= c0 or step < 1e-4: break
            step /= 2
        A2, I2, conc = gauge(A2, I2, phi, gfit)
        log(f'    GN it {it}: chi2 {c1:.10g} (step {step:g})')
        dc = c0 - c1; A, I, t = A2, I2, t2; c0 = c1
        if 0 <= dc < rtol * c1: conv = True; break
    return A, I, t, c0, conv


def fit(T, a, c, k, site_lon):
    P = len(monos(k)); n = len(T)
    th = a.reshape(n, 2, P); s2 = np.diagonal(c, axis1=1, axis2=2).reshape(n, 2, P)
    good = T.fitted.values & (T.coverage.values >= COV_MIN) & (T.n_used.values >= N_MIN) & np.isfinite(th).all((1, 2)) & (s2 > 0).all((1, 2))
    T = T.copy(); T['exp'] = pd.factorize(T.field + ':' + T.visit.astype(str))[0]; T['db'] = pd.factorize(T.detector.astype(str) + ':' + T.band)[0]
    for _ in range(3):                                                  # prune to exposures / detector-bands with enough support
        ne = pd.Series(good).groupby(T.exp).transform('sum').values; nd = pd.Series(good).groupby(T.db).transform('sum').values
        good &= (ne >= NDET_MIN); nd = pd.Series(good).groupby(T.db).transform('sum').values; good &= (nd >= NEXP_MIN)
    log(f'fit set: {int(good.sum()):,} well-supported VDs, {T.exp[good].nunique()} exposures, {T.db[good].nunique()} detector-bands')
    w = np.where(good[:, None, None], 1.0 / np.where(s2 > 0, s2, np.inf), 0.0)
    th_all = th; th = np.where(good[:, None, None], th, 0.0)                # NaN * 0 = NaN in the normal sums: zero the unused rows
    E = T.exp.values; DB = T.db.values; nE = E.max() + 1; nDB = DB.max() + 1
    best = None
    for sgn in (+1.0, -1.0):
        phi = np.radians(T.groupby('exp').sky_rot.first().reindex(range(nE)).values) * sgn
        A = np.stack([np.stack([np.cos(phi), -np.sin(phi)], -1), np.stack([np.sin(phi), np.cos(phi)], -1)], -2)   # (nE, 2, 2)
        gfit = np.unique(E[good])                                       # 11-11 gauge pinned on the fit-set exposures (gauge())
        t = np.zeros((nE, 2)); I = np.zeros((nDB, 2, P))
        chi_prev = np.inf; conv = False
        for it in range(NIT_MAX):
            # I given (A, t): per detector-band, weighted LS of theta - t e0 = A I  (per monomial j, 2 unknowns)
            R = th.copy(); R[:, :, 0] -= t[E]
            R = np.where(good[:, None, None], R, 0.0)                    # 11-11 fix: unsupported exposures (t = NaN) must not reach the sums
            Ae = A[E]                                                   # (n, 2, 2)
            # normal equations: sum_v A^T W_j A I_j = sum_v A^T W_j R_j  with W_j = diag(w[:, :, j])
            N = np.einsum('nri,nrj,nrc->ncij', Ae, Ae, w)               # (n, P, 2, 2)
            b = np.einsum('nri,nrc,nrc->nci', Ae, w, R)                # (n, P, 2)
            Ns = np.zeros((nDB, P, 2, 2)); bs = np.zeros((nDB, P, 2)); np.add.at(Ns, DB, N); np.add.at(bs, DB, b)
            ok = np.linalg.det(Ns) > 0
            I = np.where(ok[..., None], np.linalg.solve(np.where(ok[..., None, None], Ns, np.eye(2)), bs[..., None])[..., 0], 0.0).transpose(0, 2, 1)
            # (A, t) given I: per exposure and output row r, weighted LS over (d, j) of theta_r = A_r1 I_1 + A_r2 I_2 + t_r [j == 0]
            Id = I[DB]                                                  # (n, 2, P)
            X = np.zeros((n, P, 3)); X[:, :, 0] = Id[:, 0, :]; X[:, :, 1] = Id[:, 1, :]; X[:, 0, 2] = 1.0
            for r in range(2):
                Nx = np.einsum('npi,np,npj->nij', X, w[:, r, :], X); bx = np.einsum('npi,np,np->ni', X, w[:, r, :], th[:, r, :])
                Ne = np.zeros((nE, 3, 3)); be = np.zeros((nE, 3)); np.add.at(Ne, E, Nx); np.add.at(be, E, bx)
                oke = np.linalg.det(Ne) > 0
                sol = np.where(oke[:, None], np.linalg.solve(np.where(oke[:, None, None], Ne, np.eye(3)), be[..., None])[..., 0], np.nan)
                A[:, r, :] = np.where(oke[:, None], sol[:, :2], A[:, r, :]); t[:, r] = np.where(oke, sol[:, 2], 0.0)
                if r == 0: exp_ok = oke.copy()
                else: exp_ok &= oke
            # 11-11 gauge fix: I -> G I, A -> A G^-1 leaves A I (the fit) unchanged but rescales the instrument-frame Delta' = A^-1 Delta;
            # without pinning it the ALS drifts (synthetic test: Delta' and its noise shrank 30x).  Pin the mean exposure affine relative
            # to the nominal rotation to the identity (polar stretch mean = 1; circular-mean rotation offset from sgn * sky_rot = 0).
            A, I, conc = gauge(A, I, phi[gfit], gfit)
            pr = np.einsum('nij,njp->nip', A[E], I[DB]); pr[:, :, 0] += t[E]
            chi_it = float(np.sum(np.where(good[:, None, None], (th - pr) ** 2 * w, 0.0)))
            if it in (0, 1, 2) or (it + 1) % 100 == 0: log(f'    sign {sgn:+.0f} it {it}: weighted chi2 {chi_it:.8g}')
            if chi_prev - chi_it < RTOL * chi_it: conv = True; break
            chi_prev = chi_it
        log(f'    sign {sgn:+.0f}: {"converged" if conv else "NOT CONVERGED"} after {it + 1} iterations, chi2 {chi_it:.8g}')
        if conc > 0.5:                                                  # 11-11: finish the physical-sign solution with joint Gauss-Newton
            A, I, t, chi_gn, conv = gn_refine(th, w, good, E, DB, A, I, t, phi[gfit], gfit, P)
            log(f'    sign {sgn:+.0f}: Gauss-Newton {"converged" if conv else "NOT CONVERGED"}, chi2 {chi_gn:.10g}')
            if not conv: raise SystemExit('prior_census: Gauss-Newton did not converge')
        ge = np.unique(E[good])
        if not (exp_ok[ge].all() and np.isfinite(A[ge]).all() and np.isfinite(t[ge]).all() and np.isfinite(I[np.unique(DB[good])]).all()):
            raise SystemExit('prior_census: non-finite / unsolved exposure affine or instrument map on the fit set')
        pred = np.einsum('nij,njp->nip', A[E], I[DB]); pred[:, :, 0] += t[E]
        pred[~exp_ok[E]] = np.nan                                       # exposures without support: no prediction
        pred[~np.isin(DB, np.unique(DB[good]))] = np.nan               # 11-11: detector-bands outside the fit set (I unfitted = 0): no prediction
        D = th_all - pred; chi = float(np.nansum(np.where(good[:, None, None], D ** 2 * w, 0.0)))
        log(f'  sky_rot sign {sgn:+.0f}: weighted chi2 {chi:.4g}')
        log(f'  sky_rot sign {sgn:+.0f}: rotation-offset concentration {conc:.4f} (1 = A_v rotation tracks sgn * sky_rot exactly)')
        # the fit (chi2) does not depend on the initial sign once A_v is free; the sign whose A_v rotations track sgn * sky_rot is the
        # physical instrument frame (11-11)
        if best is None or conc > best[0]: best = (conc, sgn, A.copy(), t.copy(), I.copy(), D.copy())
    chi, sgn, A, t, I, D = best
    Ainv = np.linalg.inv(np.where(np.isfinite(A).all((1, 2))[:, None, None], A, np.eye(2)))[E]
    Dp = np.einsum('nij,njp->nip', Ainv, D)                             # instrument frame
    # measurement variance in the instrument frame (rotate the 2 x 2 output block per monomial; cross-monomial terms not needed)
    c4 = c.reshape(n, 2, P, 2, P); cj = np.stack([c4[:, :, j, :, j] for j in range(P)], 1)   # (n, P, 2, 2)
    s2p = np.einsum('nij,npjk,nlk->npil', Ainv, cj, Ainv); s2p = np.diagonal(s2p, axis1=2, axis2=3).transpose(0, 2, 1)   # (n, 2, P)
    T['night'] = np.floor(T.mjd.values + site_lon / 360.0 - 0.5).astype(int)
    T['sib'] = pd.factorize(T.field + ':' + T.band + ':' + T.night.astype(str))[0]
    return T, good, sgn, A, t, I, D, Dp, s2p


def components(T, good, Dp, s2p, k):
    names = monos(k); rows = []
    for b in sorted(T.band.unique()):
        m = good & (T.band.values == b)
        if m.sum() < 30: continue
        sib = (T.sib.astype(str) + ':' + T.detector.astype(str)).values[m]      # S_{s(v), d}: one sibling deviation per (group, detector)
        for r, ax in enumerate(('xi', 'eta')):
            for j, nm in enumerate(names):
                x = Dp[m, r, j]; v = s2p[m, r, j]
                tot = float(np.mean(x ** 2 - v))
                # one-way random effects (unequal sizes), on the measurement-noise-corrected scale: group means vs within
                g = pd.DataFrame(dict(s=sib, x=x, v=v)); gs = g.groupby('s').agg(n=('x', 'size'), mx=('x', 'mean'), mv=('v', 'mean'))
                gs = gs[gs.n >= 2]
                if len(gs) >= 5:
                    wv = g[g.s.isin(gs.index)]
                    within = float(((wv.x - wv.s.map(gs.mx)) ** 2).sum() / (len(wv) - len(gs)) - wv.v.mean())   # tau2_vd (excess, within group)
                    between = float(np.average(gs.mx ** 2 - gs.mv / gs.n - max(within, 0.0) / gs.n, weights=gs.n))  # tau2_sib
                else:
                    within = between = np.nan
                rows.append(dict(band=b, axis=ax, mono=nm, j=j, n_vd=int(m.sum()), n_sib=int(len(gs)), rms=float(np.sqrt(np.mean(x ** 2))),
                                 med_meas_sig=float(np.sqrt(np.median(v))), tau_total=float(np.sqrt(max(tot, 0.0))),
                                 tau_sib=float(np.sqrt(max(between, 0.0))) if np.isfinite(between) else np.nan,
                                 tau_vd=float(np.sqrt(max(within, 0.0))) if np.isfinite(within) else np.nan))
    return pd.DataFrame(rows)


def main(sv, arm='xy3pD'):
    T, a, c, k = load(sv, arm)
    site_lon = SPECS[sv].get('site', (0, 0))[1] if 'site' in SPECS[sv] else 0.0
    T, good, sgn, A, t, I, D, Dp, s2p = fit(T, a, c, k, float(site_lon))
    S = components(T, good, Dp, s2p, k)
    od = CM.ROOT / 'census' / sv; od.mkdir(parents=True, exist_ok=True)
    S.to_csv(od / f'prior_census_{arm}.csv', index=False)
    P = len(monos(k)); cols = {}
    for r, ax in enumerate(('xi', 'eta')):
        for j, nm in enumerate(monos(k)): cols[f'd_{ax}_{nm}'] = Dp[:, r, j].astype(np.float32); cols[f's_{ax}_{nm}'] = np.sqrt(s2p[:, r, j]).astype(np.float32)
    out = pd.concat([T[['survey', 'field', 'visit', 'detector', 'band', 'mjd', 'tanz', 'q', 'sky_rot', 'n_used', 'coverage', 'fitted', 'exp', 'sib', 'night']].reset_index(drop=True),
                     pd.DataFrame(cols)], axis=1); out['fit_set'] = good
    out.to_parquet(od / f'prior_census_{arm}_delta.parquet', index=False)
    sc = np.sqrt(np.abs(np.linalg.det(A))); ok = np.isfinite(sc)
    J = dict(survey=sv, arm=arm, k=k, n_vd=int(len(T)), n_fit=int(good.sum()), n_exp=int(T.exp[good].nunique()), n_detband=int(T.db[good].nunique()),
             sky_rot_sign=sgn, exposure_scale_rel_sd=float(np.std(sc[ok]) / np.mean(sc[ok])),
             cuts=dict(coverage=COV_MIN, n_used=N_MIN, exp_per_detband=NEXP_MIN, det_per_exp=NDET_MIN), created=time.strftime('%F %T'))
    json.dump(J, open(od / f'prior_census_{arm}.json', 'w'), indent=1)
    log(json.dumps(J))
    with pd.option_context('display.width', 200, 'display.max_rows', 200):
        print(S.round(2).to_string(index=False), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
