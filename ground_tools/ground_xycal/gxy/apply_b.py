#!/usr/bin/env python3
"""Apply the pooled stage B model to EVERY detection of a survey's fields (11-06; user: calibrated positions for all detections,
then cross-survey linking).  Provisional product "v0" for linking and diagnostics -- NOT the science likelihood (P4 refits the
model jointly with free 5D stars, Gaia entering once).

Fit: stage_b.fit_band per band on ALL calibrators of the fields (no CV fold; spec min_train_visit applies), the same kI / kE / priors
as the CV runs.  Evaluate per detection (stage_b's model, extended to non-calibrator rows):
  xi = E_v(Theta_d m_I(x~, y~)) + a_vd . m_1(x~, y~) + DCR_b(c) tan z zhat      [mas, gnomonic about the visit boresight]
  - a_vd = 0 for a (visit, detector) with no calibrator (its prior mean), variance SIGMA_A^2 (1 + x~^2 + y~^2) per axis added;
  - visits not fitted (too few calibrators) -> no calibrated position (flag fitted = False);
  - colour: the survey-native object colour; no colour -> DCR at c0 (zero) and the variance of the DCR spline over the
    calibrators' colour distribution x tan^2 z along the zenith; colour error -> (dDCR/dc)^2 sigma_c^2 tan^2 z along the zenith.
Covariance [mas^2, (alpha*, delta) at the detection]: J_pix diag(xErr^2, yErr^2) J_pix^T (stage B's linear pixel Jacobian) + floor^2 I
(per band, ML on the calibrators) + the DCR / VD terms above, rotated from the tangent-plane axes to local E / N.  NOT included in
v0: the uncertainty of the fitted instrument / exposure parameters (shared within an exposure: correlated errors), turbulence.
11-06 (arm suffix _pc): + the parameter posterior (param_var; per-row marginal in cxx..; column var_param; the full posterior is saved in
the band's model npz ('post') so cross-covariances between detections of one exposure can be built downstream).
Columns flag the calibrators used in the fit (cal_train): their calibrated positions are pulled to Gaia and must never be scored
against Gaia as independent.
Output fields/<survey>/<F>/apply_<arm>/cal.parquet + meta.json; model npz per band in fields/<survey>/_pool/apply_<arm>/.
Usage: apply_b.py <survey> kI kE <field> ...  (Rubin: not before its production stage B over all fields)"""
import sys, os, json, time, numpy as np, pandas as pd
from pathlib import Path
sv = sys.argv[1]; os.environ['GXY_SURVEY'] = sv
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gxy import common as CM
from gxy import stage_b as SB
from gxy import stage_a as SA
A = SB.A; SP = SB.SP


def inv_gnom(xi, eta, ra0, dec0):
    """(xi, eta) [mas] about (ra0, dec0) -> (ra, dec) [deg]; exact inverse of common.gnom."""
    x, y = np.radians(xi / CM.MAS), np.radians(eta / CM.MAS); d0 = np.radians(dec0)
    ra = np.degrees(np.radians(ra0) + np.arctan2(x, np.cos(d0) - y * np.sin(d0)))
    dec = np.degrees(np.arctan2(np.sin(d0) + y * np.cos(d0), np.hypot(x, np.cos(d0) - y * np.sin(d0))))
    return ra % 360, dec


def dcr_f(c, knots, c0, beta):
    return A.hats(c, knots, c0) @ beta


def predict(R, info, knots, c0, cal_colours):
    """model position + covariance for rows R (one band; det + img + colour columns)."""
    n = len(R); kI, kE = int(info['kI']), int(info['kE']); Theta, Ev, a, beta = info['Theta'], info['Ev'], info['a'], info['beta']
    xt = (R.x.values - R.xSize.values / 2) / SB.NORM; yt = (R.y.values - R.ySize.values / 2) / SB.NORM
    mI = SB.INST(xt, yt, kI)
    dkey = R.detector.values.astype(np.int64) + (1000 * SB.ERA(R) if SB.RUNS else 0)
    dpos = {int(k): i for i, k in enumerate(info['keys'])}; det = np.array([dpos.get(int(k), -1) for k in dkey])
    vpos = {int(k): i for i, k in enumerate(info['vis_keys'])}; vis = np.array([vpos.get(int(k), -1) for k in R.visit.values])
    fitted = (det >= 0) & (vis >= 0); fitted[fitted] = info['vis_fitted'][vis[fitted]]
    cpos = {int(k): i for i, k in enumerate(info['vd_codes'])}
    vdi = np.array([cpos.get(int(v) * 100000 + int(d), -1) if f else -1 for v, d, f in zip(vis, det, fitted)])
    out = dict(fitted=fitted, has_vd=vdi >= 0)
    g = np.where(fitted)[0]; P = np.full((n, 2), np.nan); C = np.full((n, 2, 2), np.nan); dcr = np.full(n, np.nan)
    if not len(g): return P, C, dcr, out
    u = np.einsum('nij,nj->ni', Theta[det[g]], mI[g]); ut = u / SB.U0
    XE = A.design2(A.mono(ut[:, 0], ut[:, 1], kE)); XA = SB.vd_design(xt[g], yt[g], R.mag.values[g] if SB.MAGT else None)
    aa = np.where((vdi[g] >= 0)[:, None], a[np.clip(vdi[g], 0, None)], 0.0)
    zhat = np.c_[np.sin(R.q.values[g]), np.cos(R.q.values[g])]; tz = R.tanz.values[g]
    c = R.c.values[g]; has_c = np.isfinite(c); cc = np.where(has_c, c, c0)
    f = dcr_f(cc, knots, c0, beta); fs = dcr_f(cal_colours, knots, c0, beta); var_noc = float(np.var(fs))
    h = 0.01; dfdc = (dcr_f(cc + h, knots, c0, beta) - dcr_f(cc - h, knots, c0, beta)) / (2 * h)
    ce = np.where(has_c, np.nan_to_num(R.c_err.values[g]), 0.0)
    var_z = tz ** 2 * np.where(has_c, dfdc ** 2 * ce ** 2, var_noc)
    P[g] = np.einsum('nij,nj->ni', XE, Ev[vis[g]]) + np.einsum('nij,nj->ni', XA, aa) + (f * tz)[:, None] * zhat; dcr[g] = f * tz
    th = np.radians(R.sky_rot.values[g]); Rt = np.stack([np.c_[np.cos(th), np.sin(th)], np.c_[-np.sin(th), np.cos(th)]], 1)   # R(-rot)
    Jp = np.einsum('nij,njk->nik', Rt, Theta[det[g]][:, :, 1:3] / SB.NORM)
    Cp = np.zeros((len(g), 2, 2)); Cp[:, 0, 0] = R.xErr.values[g] ** 2; Cp[:, 1, 1] = R.yErr.values[g] ** 2
    Cg = np.einsum('nij,njk,nlk->nil', Jp, Cp, Jp) + info['floor2'] * np.eye(2) + var_z[:, None, None] * np.einsum('ni,nj->nij', zhat, zhat)
    novd = vdi[g] < 0; Cg[novd] += SB.vd_prior_var(xt[g][novd], yt[g][novd], R.mag.values[g][novd] if SB.MAGT else None)[:, None, None] * np.eye(2)
    if 'post' in info:                                                                     # 11-06: + parameter posterior (correlated within exposures)
        post = info['post']; nE = post['pE'] // 2; gu, gv = SB.mono_grad(ut[:, 0], ut[:, 1], kE); Evr = Ev[vis[g]]
        Lj = np.zeros((len(g), 2, 2)); ax_, ay_ = Evr[:, :nE], Evr[:, nE:]
        Lj[:, 0, 0] = np.sum(gu * ax_, 1) / SB.U0; Lj[:, 0, 1] = np.sum(gv * ax_, 1) / SB.U0; Lj[:, 1, 0] = np.sum(gu * ay_, 1) / SB.U0; Lj[:, 1, 1] = np.sum(gv * ay_, 1) / SB.U0
        XI = np.concatenate([Lj[:, :, 0:1] * mI[g][:, None, :], Lj[:, :, 1:2] * mI[g][:, None, :]], 2)
        Gd = A.hats(cc, knots, c0)[:, None, :] * (tz[:, None] * zhat)[:, :, None]
        Vp = param_var(post, vis[g], det[g], vdi[g], XE, XA, XI, Gd); Cg = Cg + Vp
        out['var_param'] = np.full(n, np.nan); out['var_param'][g] = 0.5 * (Vp[:, 0, 0] + Vp[:, 1, 1])
    C[g] = Cg; out.update(c_used=np.where(np.isfinite(R.c.values), R.c.values, np.nan)); return P, C, dcr, out


def param_var(post, vis, det, vdi, XE, XA, XI, Gd):
    """11-06: variance of the model prediction from the posterior of the fitted parameters (stage_b fit_band want_post), per row (m, 2, 2).
    Per (visit, detector) group the joint covariance of z = (E_v, a_vd [if the VD was fitted], Theta_d, beta) is assembled from
    Cov(b_v) = Ni_v + M_v Cx[c_v, c_v] M_v^T, Cov(b_v, x) = -M_v Cx[c_v, :], Cov(x) = Cx and contracted with J_z = (XE, XA, XI, Gd):
    exact at the GN linearisation, gauge directions cancel because every cross block is included.  A VD with no calibrator
    (a = prior mean, independent of the fit) gets its prior variance elsewhere (predict)."""
    Cx, pI, pE, nK, nR = post['Cx'], post['pI'], post['pE'], post['nK'], post['nR']; kb = np.arange(nR - nK, nR)
    V = np.full((len(vis), 2, 2), np.nan)
    for (v, d), ix in pd.DataFrame(dict(v=vis, d=det)).groupby(['v', 'd']).indices.items():
        pv = post['visits'].get(int(v))
        if pv is None: continue
        Ni, M, cols = pv['Ni'], pv['M'], pv['cols']; Cxc = Cx[np.ix_(cols, cols)]
        ixx = np.r_[np.arange(d * pI, (d + 1) * pI), kb]                                       # global params of this row
        q = np.where(pv['vids'] == vdi[ix[0]])[0] if vdi[ix[0]] >= 0 else np.zeros(0, int)
        ib = np.r_[np.arange(pE), (pE + SB.PA * q[0] + np.arange(SB.PA)) if len(q) else np.zeros(0, int)]
        Mb = M[ib]; Cbb = Ni[np.ix_(ib, ib)] + Mb @ Cxc @ Mb.T; Cbx = -Mb @ Cx[np.ix_(cols, ixx)]; Cxx = Cx[np.ix_(ixx, ixx)]
        Cz = np.block([[Cbb, Cbx], [Cbx.T, Cxx]])
        Jz = np.concatenate([XE[ix]] + ([XA[ix]] if len(q) else []) + [XI[ix], Gd[ix]], 2)
        V[ix] = np.einsum('nij,jk,nlk->nil', Jz, Cz, Jz)
    return V


def sky(P, C, R):
    """tangent-plane (xi, eta) + cov -> (ra, dec) + cov in local (alpha*, delta) [mas^2] by a numerical Jacobian."""
    ra0, de0 = R.bore_ra.values, R.bore_dec.values; ra, de = inv_gnom(P[:, 0], P[:, 1], ra0, de0); h = 100.0
    J = np.zeros((len(P), 2, 2))
    for k in range(2):
        d = np.zeros(2); d[k] = h; r1, e1 = inv_gnom(P[:, 0] + d[0], P[:, 1] + d[1], ra0, de0)
        J[:, 0, k] = ((r1 - ra + 180) % 360 - 180) * np.cos(np.radians(de)) * CM.MAS / h; J[:, 1, k] = (e1 - de) * CM.MAS / h
    return ra, de, np.einsum('nij,njk,nlk->nil', J, C, J)


def main():
    kI, kE = int(sys.argv[2]), int(sys.argv[3]); fields = sys.argv[4:]; t0 = time.time()
    arm = f'I{kI}E{kE}_A{SB.SIGMA_A:g}_S{SB.SIGMA_I:g}' + ('_R' if SB.RUNS else '') + CM.err_scale_tag() + SB.MAG_TAG + CM.gaia_tag() + '_pc'; pool = SP['root'] / '_pool' / f'apply_{arm}'; pool.mkdir(parents=True, exist_ok=True)
    D = SB.load_all(fields); cs = D.drop_duplicates('source_id').c.values
    knots = np.unique(np.round(np.quantile(cs, [0.01, 0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95, 0.99]), 3)); c0 = float(np.median(cs))
    models = {}
    for b in sorted(D.band.unique()):
        Db = D[D.band.values == b].reset_index(drop=True); tr = np.ones(len(Db), bool)
        if SB.MINV:
            nt = pd.Series(tr).groupby(Db.visit.values).transform('sum').values; tr &= nt >= SB.MINV
        t1 = time.time(); pred, Cb, f2, info = SB.fit_band(Db, kI, kE, knots, c0, tr, want_cov=False, want_post=True)
        info['train_sourceId'] = Db.sourceId.values[tr]; models[b] = info
        np.savez(pool / f'model_{b}.npz', **{k: v for k, v in info.items()})
        CM.log(f'{sv} fit band {b}: {tr.sum():,} calibrators, floor {np.sqrt(f2):.2f} mas ({time.time() - t1:.0f} s)')
    json.dump(dict(survey=sv, arm=arm, kI=kI, kE=kE, fields=fields, knots=knots.tolist(), c0=c0, min_train_visit=SB.MINV, created=time.strftime('%F %T')),
              open(pool / 'meta.json', 'w'), indent=1)
    for f in fields:
        d = SP['root'] / f; od = d / f'apply_{arm}'; od.mkdir(exist_ok=True)
        R = pd.read_parquet(d / 'det.parquet'); I = pd.read_parquet(d / 'img.parquet'); R = CM.err_scale(sv, R, I); O = pd.read_parquet(d / 'obj.parquet', columns=['obj', 'c', 'c_err', 'c_src'])
        Ic = ['visit', 'detector', 'band', 'mjd', 'tanz', 'q', 'bore_ra', 'bore_dec', 'sky_rot', 'xSize', 'ySize']
        R = R.drop(columns=[c for c in Ic[3:] if c in R.columns]).merge(I[Ic], on=['visit', 'detector', 'band'], how='left', validate='many_to_one')
        R = R.merge(O, on='obj', how='left')
        parts = []
        for b, ix in R.groupby('band').indices.items():
            Rb = R.iloc[ix].reset_index(drop=True)
            if b not in models: continue
            P, C, dcr, o = predict(Rb, models[b], knots, c0, cs)
            ra, de, Cs = sky(P, C, Rb)
            parts.append(pd.DataFrame(dict(sourceId=Rb.sourceId, visit=Rb.visit, detector=Rb.detector, band=b, obj=Rb.obj, mjd=Rb.mjd, ra_cal=ra, dec_cal=de,
                                           cxx=Cs[:, 0, 0], cxy=Cs[:, 0, 1], cyy=Cs[:, 1, 1], dcr_mas=dcr, c_used=Rb.c, c_src=Rb.c_src, fitted=o['fitted'], has_vd=o['has_vd'], var_param=o['var_param'],
                                           cal_train=np.isin(Rb.sourceId.values, models[b]['train_sourceId']), gaia_row=Rb.gaia_row, sol=Rb.sol, point=Rb.point,
                                           mag=Rb.mag, magerr=Rb.magerr, ra_srv=Rb.ra, dec_srv=Rb.dec)))
        Q = pd.concat(parts, ignore_index=True); Q.to_parquet(od / 'cal.parquet', index=False)
        ok = Q.fitted.values; dsep = np.hypot(((Q.ra_cal - Q.ra_srv + 180) % 360 - 180) * np.cos(np.radians(Q.dec_srv)), Q.dec_cal - Q.dec_srv) * CM.MAS
        meta = dict(survey=sv, field=f, arm=arm, n=len(Q), n_fitted=int(ok.sum()), n_colour=int(np.isfinite(Q.c_used[ok]).sum()), n_cal_train=int(Q.cal_train.sum()),
                    median_sig_mas=float(np.nanmedian(np.sqrt(0.5 * (Q.cxx + Q.cyy)[ok]))), median_offset_from_survey_wcs_mas=float(np.nanmedian(dsep[ok])), created=time.strftime('%F %T'),
                    note='v0 provisional: no parameter uncertainty / turbulence in the covariance; cal_train rows were fitted to Gaia')
        json.dump(meta, open(od / 'meta.json', 'w'), indent=1)
        CM.log(f'{sv} {f}: {meta["n_fitted"]:,} / {len(Q):,} detections calibrated ({meta["n_colour"]:,} with colour); median sigma {meta["median_sig_mas"]:.1f} mas; '
               f'median |ours - survey WCS| {meta["median_offset_from_survey_wcs_mas"]:.0f} mas')
    CM.log(f'{sv} apply done ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()
