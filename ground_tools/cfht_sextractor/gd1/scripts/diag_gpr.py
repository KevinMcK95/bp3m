"""Feasibility test of per-exposure GPR turbulence removal (Gomes, Bernstein & Hebert 2025, arXiv:2508.20208) on our
residuals after the deterministic calibrations (10-27).  Held-out scoring only:
  CFHT: per frame and CCD, references = fit_half Gaia stars (used by the cubic map), targets = held-out Gaia stars (never used).
  SDSS: per field, model M3c fitted on one fold (references, in-sample residuals) predicts the other fold (targets).
Kernel per axis: K(d) = A exp(-d^2 / (2 l^2)), (A, l) from a weighted fit to the pooled pair correlations of the TARGET-free
reference residuals (pairs of references only).  White noise on references = robust per-star variance - A (floored at the
quoted variance).  Prediction mu* = k*^T (K + N)^-1 r_ref.  Metric: target residual variance before/after (robust: 1.4826 MAD;
plain: 5-sigma-clipped variance), per magnitude, and the reference density (per arcmin^2).
Output calib_sdss/gpr_feasibility.csv.  Usage: diag_gpr.py [n_cfht_frames]"""
import sys, glob, numpy as np, pandas as pd
from pathlib import Path
from astropy.table import Table
from astropy.io import fits
from scipy.spatial import cKDTree
from scipy.optimize import curve_fit
sys.path.insert(0, str(Path(__file__).parent))
from calib_frame import fit_half
from diag_turbulence import gaia_near
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; Q = G / 'calib_sdss'; MAS = 3.6e6
mad = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))

def clipvar(x):
    s = mad(x); return np.var(x[np.abs(x - np.median(x)) < 5 * s])

def cfht_table(n):
    fs = [f for f in sorted(glob.glob(str(G / 'astrom_full/*.fits'))) if not f.endswith('.tmp.fits')]
    fs = list(np.random.default_rng(1027).choice(fs, min(n, len(fs)), replace=False)); parts = []
    for f in fs:
        h = fits.getheader(f, 1)
        if h['BAND'] not in ('r', 'i'): continue
        t = Table.read(f).to_pandas(); t = t[(t.gaia_id > 0) & (t['flags'] == 0) & (t.mag_psf < 21)]
        if len(t) < 30: continue
        g = gaia_near(h['RA0'], h['DEC0']).set_index('source_id').reindex(t.gaia_id.values)
        ok = np.isfinite(g.pmra.values) & g.astrometric_params_solved.isin([31, 95]).values & (g.ruwe.values < 1.4)
        t, g = t[ok], g[ok]
        dt = h['YEAR'] - g.ref_epoch.values; cosd = np.cos(np.radians(g.dec.values))
        c = np.clip(np.nan_to_num(g.bp_rp.values, nan=1.0), 0, 3.5) - 1.0
        rx = (t.ra.values - g.ra.values - g.pmra.values * dt / MAS / cosd) * cosd * MAS + h['DCR_KX'] * c
        ry = (t.dec.values - g.dec.values - g.pmdec.values * dt / MAS) * MAS + h['DCR_KY'] * c
        parts.append(pd.DataFrame(dict(grp=h['EXP'] + '_' + t.ccd.astype(str).values, x=(t.ra.values - h['RA0']) * np.cos(np.radians(h['DEC0'])) * 60,
                                       y=(t.dec.values - h['DEC0']) * 60, rx=rx, ry=ry, mag=t.mag_psf.values,
                                       qv=0.5 * (t.cxx.values + t.cyy.values) + 0.5 * ((dt * g.pmra_error.values) ** 2 + (dt * g.pmdec_error.values) ** 2),
                                       ref=fit_half(t.gaia_id.values))))
    D = pd.concat(parts, ignore_index=True); D = D[(np.abs(D.rx) < 300) & (np.abs(D.ry) < 300)]
    return D

def sdss_tables():
    """For each fold k: model M3c fitted on fold != k (calib_sdss.fit_model, weights floor 8 mas); references = the fitted stars with
    IN-SAMPLE residuals, targets = fold-k stars with residuals from the SAME model (as in the paper: deterministic model and GPR
    references share one fit)."""
    import os; os.environ.setdefault('SDSS_DEV', '1')
    import calib_sdss as cs
    S = cs.calibrators(cs.tiles()); T = S[S.fit].reset_index(drop=True); out = []
    for k in (0, 1):
        M = cs.fit_model(T[T.fold != k].reset_index(drop=True), 'M3c', 8.0); px, py, vp = cs.predict(M, T)
        x = (T.ra.values - T.ra.mean()) * np.cos(np.radians(T.dec.values)) * 60; y = T.dec.values * 60
        out.append(pd.DataFrame(dict(grp=T.fieldID.astype(str).values, x=x, y=y, rx=T.dx.values - px, ry=T.dy.values - py, mag=T.psfMag_r.values,
                                     qv=T.sig_c.values ** 2 + 0.5 * (T.gxx.values + T.gyy.values), ref=(T.fold != k).values)).dropna())
    return out

def kernel_fit(D, comp):
    """Pooled pair correlations of reference residuals (bright: mag < 20) in 0.25' bins to 6'; fit A exp(-d^2/2l^2)."""
    R = D[D.ref & (D.mag < 20)]; ed = np.arange(0, 6.01, 0.25); num = np.zeros(len(ed) - 1); cnt = np.zeros(len(ed) - 1)
    for _, s in R.groupby('grp'):
        if len(s) < 2: continue
        v = s[comp].values - s[comp].median(); pr = cKDTree(s[['x', 'y']].values).query_pairs(6.0, output_type='ndarray')
        if not len(pr): continue
        d = np.hypot(*(s[['x', 'y']].values[pr[:, 0]] - s[['x', 'y']].values[pr[:, 1]]).T); b = np.digitize(d, ed) - 1
        p = v[pr[:, 0]] * v[pr[:, 1]]; k = np.abs(p) < 25 * mad(v) ** 2
        num += np.bincount(b[k], p[k], len(ed) - 1); cnt += np.bincount(b[k], minlength=len(ed) - 1)
    xc = 0.5 * (ed[1:] + ed[:-1]); xi = num / np.maximum(cnt, 1); w = np.sqrt(cnt)
    (A, l), _ = curve_fit(lambda d, A, l: A * np.exp(-d ** 2 / (2 * l ** 2)), xc, xi, p0=[50, 1.5], sigma=1 / np.maximum(w, 1e-9))
    return A, abs(l), pd.DataFrame(dict(sep=xc, xi=xi, n=cnt))

def gpr_predict(D, Ax, lx, Ay, ly, wx, wy, refmask, tgtmask):
    out = np.full((len(D), 2), np.nan)
    for _, ii in D.groupby('grp').indices.items():
        r = ii[refmask[ii]]; t = ii[tgtmask[ii]]
        if len(r) < 3 or not len(t): continue
        Xr = D[['x', 'y']].values[r]; Xt = D[['x', 'y']].values[t]
        d2r = ((Xr[:, None, :] - Xr[None, :, :]) ** 2).sum(-1); d2t = ((Xt[:, None, :] - Xr[None, :, :]) ** 2).sum(-1)
        for k, (A, l, wn, comp) in enumerate(((Ax, lx, wx, 'rx'), (Ay, ly, wy, 'ry'))):
            K = A * np.exp(-d2r / (2 * l * l)) + np.diag(np.maximum(wn, D.qv.values[r]) + 0 * r)
            v = D[comp].values[r]; m0 = np.median(v)
            out[t, k] = A * np.exp(-d2t / (2 * l * l)) @ np.linalg.solve(K, v - m0) + m0 * 0
    return out

def score(D, P, tgt, label, dens):
    rows = []
    for lo, hi in ((14, 18), (18, 19), (19, 20), (20, 21)):
        s = tgt & (D.mag.values >= lo) & (D.mag.values < hi) & np.isfinite(P[:, 0])
        if s.sum() < 50: continue
        for k, comp in enumerate(('rx', 'ry')):
            a = D[comp].values[s]; b = a - P[s, k]
            rows.append(dict(src=label, mag_lo=lo, mag_hi=hi, comp=comp, n=int(s.sum()), mad_before=mad(a), mad_after=mad(b),
                             var_before=clipvar(a), var_after=clipvar(b), var_reduction=1 - clipvar(b) / clipvar(a),
                             median_quoted=np.sqrt(np.median(D.qv.values[s])), ref_density_arcmin2=dens))
    return rows

if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300; rows = []; kern = []
    D = cfht_table(n); D['ref'] = D.ref.astype(bool)
    Ax, lx, kx_ = kernel_fit(D, 'rx'); Ay, ly, ky_ = kernel_fit(D, 'ry')
    R = D[D.ref & (D.mag < 20)]; wx = max(clipvar(R.rx - R.groupby('grp').rx.transform('median')) - Ax, 0); wy = max(clipvar(R.ry - R.groupby('grp').ry.transform('median')) - Ay, 0)
    area = D.groupby('grp').apply(lambda s: np.ptp(s.x) * np.ptp(s.y)).sum(); dens = D.ref.sum() / area
    print(f'CFHT {D.grp.str.split("_").str[0].nunique()} frames: kernel x A {Ax:.1f} mas^2 l {lx:.2f}\', y A {Ay:.1f} l {ly:.2f}\'; white x {wx:.1f} y {wy:.1f}; '
          f'reference density {dens:.3f} /arcmin^2', flush=True)
    P = gpr_predict(D, Ax, lx, Ay, ly, wx, wy, D.ref.values, ~D.ref.values)
    rows += score(D, P, ~D.ref.values, 'cfht', dens); kern.append(dict(src='cfht', Ax=Ax, lx=lx, Ay=Ay, ly=ly, wx=wx, wy=wy, dens=dens))
    for k, S in enumerate(sdss_tables()):
        Ax, lx, _ = kernel_fit(S, 'rx'); Ay, ly, _ = kernel_fit(S, 'ry')
        R = S[S.ref & (S.mag < 20)]; wx = max(clipvar(R.rx) - Ax, 0); wy = max(clipvar(R.ry) - Ay, 0)
        dens = S.ref.sum() / S.groupby('grp').apply(lambda s: np.ptp(s.x) * np.ptp(s.y)).sum()
        print(f'SDSS fold {k}: {S.grp.nunique()} fields: kernel (in-sample refs) x A {Ax:.1f} l {lx:.2f}\', y A {Ay:.1f} l {ly:.2f}\'; white x {wx:.1f} y {wy:.1f}; '
              f'reference density {dens:.3f} /arcmin^2', flush=True)
        kern.append(dict(src=f'sdss_fold{k}', Ax=Ax, lx=lx, Ay=Ay, ly=ly, wx=wx, wy=wy, dens=dens))
        P = gpr_predict(S, Ax, lx, Ay, ly, wx, wy, S.ref.values, ~S.ref.values)
        rows += score(S, P, ~S.ref.values, f'sdss_fold{k}', dens)
    O = pd.DataFrame(rows); O.to_csv(Q / 'gpr_feasibility.csv', index=False); pd.DataFrame(kern).to_csv(Q / 'gpr_kernels.csv', index=False)
    pd.set_option('display.width', 200); print(O.round(3).to_string(index=False))

def sdss_kriging(A_l=((83.7, 1.28), (109.8, 1.30)), floor=8.0):
    """Joint test (universal kriging): per field, quadratic mean + GP with the kernel measured from CROSS-FITTED pair correlations
    (A, l per axis; 10-27 diag: x 83.7 mas^2 / 1.28', y 109.8 / 1.30'), fitted on fold != k and predicting fold k.  Compared with the
    M3c prediction for the same targets.  Run colour slopes from the M3c fit are removed first (same for both)."""
    import os; os.environ.setdefault('SDSS_DEV', '1')
    import calib_sdss as cs
    S = cs.calibrators(cs.tiles()); T = S[S.fit].reset_index(drop=True); rows = []
    x = (T.ra.values - T.ra.mean()) * np.cos(np.radians(T.dec.values)) * 60; y = T.dec.values * 60
    for k in (0, 1):
        tr = (T.fold != k).values; M = cs.fit_model(T[tr].reset_index(drop=True), 'M3c', floor); px, py, _ = cs.predict(M, T)
        kc = np.array([M['runk'].get(r_, (np.nan, np.nan)) for r_ in T.run.values]).reshape(-1, 2)
        dx = T.dx.values - kc[:, 0] * T.col.values; dy = T.dy.values - kc[:, 1] * T.col.values
        nv = 1.046 ** 2 * T.sig_c.values ** 2 + 0.5 * (T.gxx.values + T.gyy.values)
        gx = np.full(len(T), np.nan); gy = np.full(len(T), np.nan)
        for fid, ii in T.groupby('fieldID').indices.items():
            r = ii[tr[ii]]; t = ii[~tr[ii]]
            if len(r) < 9 or not len(t): continue
            Ar = cs.design(T.u.values[r], T.v.values[r], 'M3'); At = cs.design(T.u.values[t], T.v.values[t], 'M3')
            d2r = (x[r, None] - x[None, r]) ** 2 + (y[r, None] - y[None, r]) ** 2; d2t = (x[t, None] - x[None, r]) ** 2 + (y[t, None] - y[None, r]) ** 2
            for (A, l), v, out in zip(A_l, (dx, dy), (gx, gy)):
                Sg = A * np.exp(-d2r / (2 * l * l)) + np.diag(nv[r] + floor ** 2 * 0 + max(0.0, 0.0))
                Si = np.linalg.inv(Sg); B = np.linalg.solve(Ar.T @ Si @ Ar, Ar.T @ Si @ v[r]); res = v[r] - Ar @ B
                out[t] = At @ B + A * np.exp(-d2t / (2 * l * l)) @ (Si @ res)
        tg = ~tr & np.isfinite(gx) & np.isfinite(px)
        for lo, hi in ((14, 18), (18, 19), (19, 20), (20, 20.5)):
            s = tg & (T.psfMag_r.values >= lo) & (T.psfMag_r.values < hi)
            for comp, v, p_, g_ in (('x', dx, px - kc[:, 0] * T.col.values, gx), ('y', dy, py - kc[:, 1] * T.col.values, gy)):
                a = v[s] - p_[s]; b = v[s] - g_[s]
                rows.append(dict(fold=k, mag_lo=lo, mag_hi=hi, comp=comp, n=int(s.sum()), mad_M3c=mad(a), mad_krig=mad(b),
                                 var_M3c=clipvar(a), var_krig=clipvar(b), var_reduction=1 - clipvar(b) / clipvar(a)))
    O = pd.DataFrame(rows); O.to_csv(Q / 'gpr_sdss_kriging.csv', index=False); pd.set_option('display.width', 200); print(O.round(3).to_string(index=False))
