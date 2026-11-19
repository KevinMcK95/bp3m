"""Residual turbulence diagnostic (10-27; Gomes, Bernstein & Hebert 2025, arXiv:2508.20208): how much of the residual
astrometric error left by our deterministic calibrations is spatially correlated within one exposure?

Pairs of stars in the SAME exposure whose residuals were NOT fitted:
  CFHT: astrom_full/<exp>.fits, Gaia held-out stars (calib_frame.fit_half False: never used by the per-CCD cubic maps), residual
        = calibrated position (+ the build's DCR term k (BP-RP - 1)) - Gaia propagated to the frame epoch.
  SDSS: calib_sdss/cv_residuals*.parquet, model M3c, cross-fitted residuals (fold k predicted from the other fold), pairs within
        one field and one fold.
Correlation per separation bin: xi_xx = <rx_i rx_j>, xi_yy, xi_xy, and C0 = xi_xx(<1') + xi_yy(<1') (the paper's metric) vs the
per-star variance; bright stars only (CFHT mag_psf < 20, SDSS r < 19).  Pairs on different CFHT CCDs are kept separately (the
per-CCD maps are independent).  Output calib_sdss/turbulence_{cfht,sdss}.csv, fig_turbulence.png.
Usage: diag_turbulence.py [n_cfht_frames]"""
import sys, glob, numpy as np, pandas as pd
from pathlib import Path
from astropy.table import Table
from astropy.io import fits
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).parent))
from calib_frame import fit_half
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; Q = G / 'calib_sdss'; MAS = 3.6e6

def gaia_near(ra0, dec0, r=1.3):
    """Gaia tiles around a frame (copy of calib_full.gaia_near; calib_full runs its loop at import)."""
    hw = r / np.cos(np.radians(dec0)); parts = []
    for ra in range(int(np.floor(ra0 - hw)), int(np.floor(ra0 + hw)) + 1):
        for de in range(int(np.floor(dec0 - r)), int(np.floor(dec0 + r)) + 1):
            f = G / f'gaia_tiles/tile_{ra % 360:03d}_{de:+03d}.parquet'
            if not f.exists(): raise FileNotFoundError(f'Gaia tile missing: {f}')
            parts.append(pd.read_parquet(f))
    return pd.concat(parts, ignore_index=True).drop_duplicates('source_id').reset_index(drop=True)
BINS = np.array([0, 0.5, 1, 2, 4, 8, 16]) / 60.0   # deg

def pair_stats(x, y, rx, ry, grp, extra=None):
    """Pairs within one group, binned in separation; returns per-bin sums."""
    rows = []
    for g, ii in pd.Series(np.arange(len(x))).groupby(grp).groups.items():
        ii = np.asarray(ii)
        if len(ii) < 2: continue
        t = cKDTree(np.c_[x[ii], y[ii]]); pr = t.query_pairs(BINS[-1], output_type='ndarray')
        if not len(pr): continue
        a, b = ii[pr[:, 0]], ii[pr[:, 1]]; d = np.hypot(x[a] - x[b], y[a] - y[b])
        rows.append(pd.DataFrame(dict(sep=d, xx=rx[a] * rx[b], yy=ry[a] * ry[b], xy=0.5 * (rx[a] * ry[b] + ry[a] * rx[b]),
                                      same=(extra[a] == extra[b]) if extra is not None else True)))
    return pd.concat(rows, ignore_index=True)

def summarise(P, var_x, var_y, label):
    P['bin'] = pd.cut(P.sep, BINS, labels=[f'{60 * BINS[i]:g}-{60 * BINS[i + 1]:g}' for i in range(len(BINS) - 1)])
    S = P.groupby(['same', 'bin'], observed=True).agg(n=('xx', 'size'), xi_xx=('xx', 'mean'), xi_yy=('yy', 'mean'), xi_xy=('xy', 'mean'),
                                                      e_xx=('xx', lambda v: v.std() / np.sqrt(len(v))), e_yy=('yy', lambda v: v.std() / np.sqrt(len(v)))).reset_index()
    S['var_x'], S['var_y'], S['src'] = var_x, var_y, label
    return S

def cfht(nmax):
    fs = sorted(glob.glob(str(G / 'astrom_full/*.fits'))); fs = [f for f in fs if not f.endswith('.tmp.fits')]
    rng = np.random.default_rng(1027); fs = list(rng.choice(fs, min(nmax, len(fs)), replace=False))
    parts = []
    for f in fs:
        h = fits.getheader(f, 1)
        if h['BAND'] not in ('r', 'i'): continue
        t = Table.read(f).to_pandas(); t = t[(t.gaia_id > 0) & (t.mag_psf < 20) & (t['flags'] == 0)]
        if len(t) < 20: continue
        g = gaia_near(h['RA0'], h['DEC0']).set_index('source_id').reindex(t.gaia_id.values)
        ok = (np.isfinite(g.pmra.values) & g.astrometric_params_solved.isin([31, 95]).values & (g.ruwe.values < 1.4)
              & ~fit_half(t.gaia_id.values))
        t, g = t[ok], g[ok]
        if len(t) < 10: continue
        dt = h['YEAR'] - g.ref_epoch.values; cosd = np.cos(np.radians(g.dec.values))
        rag = g.ra.values + g.pmra.values * dt / MAS / cosd; deg = g.dec.values + g.pmdec.values * dt / MAS
        c = np.clip(np.nan_to_num(g.bp_rp.values, nan=1.0), 0, 3.5) - 1.0
        rx = (t.ra.values - rag) * cosd * MAS + h['DCR_KX'] * c; ry = (t.dec.values - deg) * MAS + h['DCR_KY'] * c
        x = (t.ra.values - h['RA0']) * np.cos(np.radians(h['DEC0'])); y = t.dec.values - h['DEC0']
        parts.append(pd.DataFrame(dict(exp=h['EXP'], year=h['YEAR'], airmass=h.get('AIRMASS', np.nan), x=x, y=y, rx=rx, ry=ry, ccd=t.ccd.values,
                                       sxx=t.cxx.values, syy=t.cyy.values, gxx=g.ra_error.values ** 2 + (dt * g.pmra_error.values) ** 2,
                                       gyy=g.dec_error.values ** 2 + (dt * g.pmdec_error.values) ** 2)))
    D = pd.concat(parts, ignore_index=True)
    k = (np.abs(D.rx) < 200) & (np.abs(D.ry) < 200); D = D[k].reset_index(drop=True)
    D[['rx', 'ry']] -= D.groupby('exp')[['rx', 'ry']].transform('mean')
    P = pair_stats(D.x.values, D.y.values, D.rx.values, D.ry.values, D.exp.values, D.ccd.values)
    S = summarise(P, D.rx.var(), D.ry.var(), 'cfht')
    S['quoted_var'] = np.median(0.5 * (D.sxx + D.syy + D.gxx + D.gyy))
    print(f'CFHT: {D.exp.nunique()} frames, {len(D)} held-out Gaia stars (mag_psf < 20); rms rx {D.rx.std():.1f} ry {D.ry.std():.1f} mas; '
          f'median quoted sqrt(var) {np.sqrt(S.quoted_var.iloc[0]):.1f} mas', flush=True)
    # per-frame C0 (same CCD + different CCD, < 1')
    P['exp'] = None
    return S, D

def sdss():
    fs = sorted(Q.glob('cv_residuals*_s08.parquet'))
    C = pd.read_parquet(fs[0]); C = C[(C.kind == 'M3c') & (C.psfMag_r < 19)].reset_index(drop=True)
    x = (C.ra.values - C.ra.mean()) * np.cos(np.radians(C.dec.values)); y = C.dec.values
    grp = C.fieldID.astype(str).values + '_' + C.fold.astype(str).values
    P = pair_stats(x, y, C.rx.values, C.ry.values, grp)
    S = summarise(P, C.rx.var(), C.ry.var(), 'sdss')
    S['quoted_var'] = np.median(C.sig_c ** 2 + 0.5 * (C.gxx + C.gyy) + C.vp)
    print(f'SDSS ({fs[0].name}): {C.fieldID.nunique()} fields, {len(C)} cross-fitted residuals (r < 19); rms rx {C.rx.std():.1f} ry {C.ry.std():.1f} mas', flush=True)
    return S

if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    Sc, D = cfht(n); Ss = sdss()
    for S, nm in ((Sc, 'cfht'), (Ss, 'sdss')):
        S.to_csv(Q / f'turbulence_{nm}.csv', index=False)
        pd.set_option('display.width', 200); print(S.round(2).to_string(index=False))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for a, S, nm in ((ax[0], Sc, 'CFHT held-out Gaia, mag_psf < 20'), (ax[1], Ss, 'SDSS cross-fitted M3c, r < 19')):
        for same, mk in ((True, 'o-'), (False, 's--')):
            s = S[S.same == same]
            if not len(s): continue
            xc = np.arange(len(s))
            a.errorbar(xc, s.xi_xx, s.e_xx, fmt=mk, c='C0', label=f'xi_xx ({"same CCD" if same and nm.startswith("CFHT") else "pairs"}{"" if same else ", different CCD"})')
            a.errorbar(xc + 0.1, s.xi_yy, s.e_yy, fmt=mk, c='C1', label='xi_yy')
            a.set_xticks(xc); a.set_xticklabels(s.bin.astype(str), fontsize=8)
        a.axhline(0, c='k', lw=0.6); a.set_xlabel("pair separation (arcmin)"); a.set_ylabel('residual correlation (mas^2)')
        a.set_title(f'{nm}\nper-star var x {S.var_x.iloc[0]:.0f}, y {S.var_y.iloc[0]:.0f}; quoted {S.quoted_var.iloc[0]:.0f} mas^2', fontsize=9); a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(Q / 'fig_turbulence.png', dpi=120); print('written')
