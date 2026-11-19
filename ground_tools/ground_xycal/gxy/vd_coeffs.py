#!/usr/bin/env python3
"""11-10 DESIGN.md section 7 step (1): per-VD polynomial COEFFICIENTS + covariances for the hierarchical sibling / detector priors.

Stage A (p2a_vd_cv.fit_field, imported unchanged there) returns only held-out residuals.  The priors need the fitted per-VD
coefficients themselves, so this script repeats fit_field's model on ALL calibrator rows of the field (no CV fold held out: the
coefficients are a description of each VD, and their scatter across VDs is what prior_census.py decomposes; no held-out score is
computed here, so nothing is scored on rows it was trained on).  Same loader (stage_a.load: 5D-propagated Gaia, field modes, error
scale, colour cut), same stage-A cap (same star hash), same pixel normalisation, same noise (pixel errors through the VD's linear
Jacobian + Gaia + per-band floor, 3 iterations, 5 sigma clipping), same global per-band DCR block Schur-eliminated per VD.
Polynomial basis: p2a mono(U, V, k), U = (x - xSize/2) / 2000 on the stage-A normalised pixels, i.e. (x - xSize/2) / norm; the target
is the 5D-propagated Gaia (xi, eta) [mas] in the visit's gnomonic frame about the boresight (bore_ra, bore_dec): so the constant /
linear terms carry the detector's focal-plane position and the sky rotation (prior_census.py removes an exposure-level affine first).
Per VD: coefficients a (2p: xi block then eta block), cov = (X^T W X)^-1 conditional on the DCR beta, n rows / stars used, the
calibrators' coverage of the detector (fraction of 4 x 4 cells with >= 3 used stars), and the VD's visit / detector / band / mjd /
tanz / q / sky_rot / bore / size.  Output <stage-A dir>/vd_coeffs_<arm>.npz (a, cov, beta, bands, knots, c0) + vd_coeffs_<arm>.parquet.
Usage: vd_coeffs.py <survey> <arm: xy2 | xy3 | xy3+D | ...> <field> ..."""
import sys, os, json, time, zlib, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gxy import common as CM
from gxy.specs import SPECS
from gxy import stage_a as SA
import p2a_vd_cv as A

NCELL = 4


def coeffs(D, Cg, Cd, k, dcr, knots, c0, train=None):
    """train: rows used for the fit (default all; the self-test passes stage A's fold mask)."""
    n = len(D); tr = np.ones(n, bool) if train is None else train; t = D[['xi_g', 'eta_g']].values
    vd, vd_lab = pd.factorize(D.visit.astype(str) + ':' + D.detector.astype(str) + ':' + D.band.astype(str)); nvd = len(vd_lab)
    U = (D.x.values - D.xSize.values / 2) / 2000; V = (D.y.values - D.ySize.values / 2) / 2000
    M = A.mono(U, V, k); X = A.design2(M); p2 = X.shape[2]
    Hc = A.hats(D.c.values, knots, c0) if dcr else np.zeros((n, 0))
    zhat = np.c_[np.sin(D.q.values), np.cos(D.q.values)]
    Gd = (Hc[:, None, :] * (D.tanz.values[:, None] * zhat)[:, :, None]) if dcr else np.zeros((n, 2, 0))
    bands = D.band.values; ub = sorted(set(bands)); bidx = np.array([ub.index(b) for b in bands]); nK = Gd.shape[2]
    groups = pd.Series(np.arange(n)).groupby(vd).indices
    J = np.zeros((nvd, 2, 2))
    for j, ix in groups.items():
        Am = np.c_[np.ones(len(ix)), D.x.values[ix], D.y.values[ix]]
        J[j] = np.linalg.lstsq(Am, t[ix], rcond=None)[0][1:].T
    Jr = J[vd]; Cp = np.zeros((n, 2, 2)); Cp[:, 0, 0] = D.xErr.values ** 2; Cp[:, 1, 1] = D.yErr.values ** 2
    Cbase = np.einsum('nij,njk,nlk->nil', Jr, Cp, Jr) + Cg
    floor2 = np.full(len(ub), 25.0); use = tr.copy()
    a_out = np.full((nvd, p2), np.nan); cov_out = np.full((nvd, p2, p2), np.nan)
    for it in range(3):
        W = np.linalg.inv(Cbase + floor2[bidx][:, None, None] * np.eye(2))
        XtW = np.einsum('nij,nik->njk', X, W); GtW = np.einsum('nij,nik->njk', Gd, W) if nK else None
        A_loc = {}; Sg = np.zeros((len(ub), nK, nK)); bg = np.zeros((len(ub), nK))
        for j, ix in groups.items():
            ixt = ix[use[ix]]
            if len(ixt) < 1.5 * p2 / 2 + 3: continue
            Naa = np.einsum('njk,nkl->jl', XtW[ixt], X[ixt]); ba = np.einsum('njk,nk->j', XtW[ixt], t[ixt])
            Naa += 1e-9 * np.trace(Naa) / p2 * np.eye(p2); Li = np.linalg.inv(Naa)
            if nK:
                Nag = np.einsum('njk,nkl->jl', XtW[ixt], Gd[ixt]); Ngg = np.einsum('njk,nkl->jl', GtW[ixt], Gd[ixt]); bgj = np.einsum('njk,nk->j', GtW[ixt], t[ixt])
                b_ = bidx[ix[0]]; Sg[b_] += Ngg - Nag.T @ Li @ Nag; bg[b_] += bgj - Nag.T @ Li @ ba; A_loc[j] = (Li, Nag, ba)
            else:
                A_loc[j] = (Li, None, ba)
        beta = np.zeros((len(ub), nK))
        if nK:
            for b_ in range(len(ub)):
                if np.any(Sg[b_]): beta[b_] = np.linalg.solve(Sg[b_] + 1e-9 * np.eye(nK), bg[b_])
        pred = np.full((n, 2), np.nan)
        for j, (Li, Nag, ba) in A_loc.items():
            ix = groups[j]; b_ = bidx[ix[0]]
            a = Li @ (ba - (Nag @ beta[b_] if nK else 0.0)); a_out[j] = a; cov_out[j] = Li
            pred[ix] = X[ix] @ a + (Gd[ix] @ beta[b_] if nK else 0.0)
        r = t - pred; chi = np.einsum('ni,nij,nj->n', r, W, r)
        for b_ in range(len(ub)):
            s = use & (bidx == b_) & np.isfinite(chi)
            ex = np.mean(r[s] ** 2, 0) - np.mean(np.diagonal(Cbase[s], axis1=1, axis2=2), 0); floor2[b_] = max(float(np.mean(ex)), 1.0)
        if it < 2: use = tr & np.isfinite(chi) & (chi < A.CLIP ** 2 * 2)
    if train is not None: return r
    fitted = np.isfinite(a_out[:, 0])
    a_out[~fitted] = np.nan; cov_out[~fitted] = np.nan
    rows = []
    for j, ix in groups.items():
        r0 = D.iloc[ix[0]]; iu = ix[use[ix]]
        cx = np.clip((D.x.values[iu] / D.xSize.values[iu] * NCELL).astype(int), 0, NCELL - 1)
        cy = np.clip((D.y.values[iu] / D.ySize.values[iu] * NCELL).astype(int), 0, NCELL - 1)
        cnt = np.bincount(cx * NCELL + cy, minlength=NCELL * NCELL)
        rows.append(dict(vd=j, visit=r0.visit, detector=r0.detector, band=r0.band, mjd=r0.mjd, tanz=r0.tanz, q=r0.q, sky_rot=r0.sky_rot,
                         bore_ra=r0.bore_ra, bore_dec=r0.bore_dec, xSize=r0.xSize, ySize=r0.ySize, n_rows=len(ix), n_used=len(iu),
                         n_star=int(D.source_id.values[iu].size and np.unique(D.source_id.values[iu]).size), coverage=float((cnt >= 3).mean()),
                         fitted=bool(fitted[j]), floor_mas=float(np.sqrt(floor2[bidx[ix[0]]]))))
    return a_out, cov_out, beta, ub, pd.DataFrame(rows).sort_values('vd').reset_index(drop=True)


def run(sv, arm, f):
    t0 = time.time(); sp = SPECS[sv]; od = sp['root'] / f / ('gxy_p2a' if sv == 'rubin' else 'p2a')
    if not (od / 'meta.json').exists(): raise SystemExit(f'{sv} {f}: no stage A output in {od}')
    mA = json.load(open(od / 'meta.json'))
    if 'skipped' in mA: CM.log(f'{sv} {f}: stage A skipped ({mA["skipped"]}); no coefficients'); return
    D, Cg, Cd = SA.load(sv, f)
    cap = int(mA.get('cap', 0) or 0); n_all = len(D)
    if n_all != mA['n_before_cap']: raise SystemExit(f'{sv} {f}: {n_all} calibrator rows now, stage A had {mA["n_before_cap"]} (inputs changed)')
    if cap and n_all > cap:                                              # stage A's cap, same star hash
        us = np.unique(D.source_id.values.astype(np.int64)); h = np.array([zlib.crc32(f'cap{s_}'.encode()) % 100000 for s_ in us]) / 1e5
        keep = np.isin(D.source_id.values.astype(np.int64), us[h < cap / n_all]); D = D[keep].reset_index(drop=True); Cg = Cg[keep]; Cd = Cd[keep]
    if len(D) != mA['n']: raise SystemExit(f'{sv} {f}: {len(D)} rows after the cap, stage A used {mA["n"]}')
    dcr = arm.endswith('+D'); k = int(arm.replace('+D', '')[2:]); assert arm.startswith('xy') and 1 <= k <= 5, arm
    Dp = SA.to_p2a_pixels(D, sp['norm'], sp.get('norm_axes'))
    if os.environ.get('VDC_SELFTEST') == '1':      # same code with stage A's fold-0 mask: held-out residuals must equal cv_rows' fold-0 rows
        te = D.fold.values == 0; r = coeffs(Dp, Cg, Cd, k, dcr, np.asarray(mA['knots']), float(mA['c0']), train=~te)
        P = pd.read_parquet(od / 'cv_rows.parquet', columns=['source_id', f'{arm}_r0', f'{arm}_r1'])
        if not (P.source_id.values == D.source_id.values).all(): raise SystemExit('row order differs from cv_rows')
        d = np.abs(r[te] - P[[f'{arm}_r0', f'{arm}_r1']].values[te]); ok = np.isfinite(d)
        CM.log(f'SELFTEST {sv} {f} {arm}: fold 0 {int(te.sum())} rows; max |diff| {np.nanmax(d):.3e} mas (cv_rows float32), '
               f'99.9% {np.nanpercentile(d, 99.9):.3e}; NaN pattern equal {bool((np.isfinite(r[te]) == np.isfinite(P[[f"{arm}_r0", f"{arm}_r1"]].values[te])).all())}')
        return
    a, cov, beta, ub, T = coeffs(Dp, Cg, Cd, k, dcr, np.asarray(mA['knots']), float(mA['c0']))
    T.insert(0, 'field', f); T.insert(0, 'survey', sv)
    tag = arm.replace('+', 'p')
    np.savez_compressed(od / f'vd_coeffs_{tag}.npz', a=a, cov=cov, beta=beta, bands=np.array(ub), knots=np.asarray(mA['knots']), c0=mA['c0'],
                        k=k, dcr=dcr, norm=sp['norm'], norm_axes=str(sp.get('norm_axes')), created=time.strftime('%F %T'))
    T.to_parquet(od / f'vd_coeffs_{tag}.parquet', index=False)
    CM.log(f'{sv} {f} {arm}: {int(T.fitted.sum())} of {len(T)} VDs fitted; coverage >= 0.8 and >= 300 used: '
           f'{int(((T.coverage >= 0.8) & (T.n_used >= 300)).sum())}; median n_used {int(T.n_used.median())}  ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    sv, arm = sys.argv[1], sys.argv[2]
    for f in sys.argv[3:]: run(sv, arm, f)
