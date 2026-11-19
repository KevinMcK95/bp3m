"""Held-out comparison calib_frame (v1, astrom_full) vs calib_frame_v2 on a frame sample (10-27): residual of the 30 % held-out
Gaia stars after each version's colour correction (v1: k (BP-RP - 1); v2: dcr_corr(LS g-z)), along / perpendicular to the
parallactic direction; robust scatter (S/N > 50 and G > 19.5) and median residual in LS g-z bins.  v2 outputs in
calib_sdss/v2test/ (production astrom_v2/ untouched).  Usage: test_calib_v2.py N_PER_BAND"""
import sys, glob, os, numpy as np, pandas as pd
from pathlib import Path
from astropy.table import Table
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).parent))
import calib_frame_v2 as C2, calib_full_v2 as F2
from calib_frame import fit_half
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; OD = G / 'calib_sdss/v2test'; MAS = 3.6e6
mad = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))
n = int(sys.argv[1]); F = pd.read_csv(G / 'full/frames.csv'); rng = np.random.default_rng(1027)
F = pd.concat([g.sample(min(n, len(g)), random_state=int(rng.integers(1 << 31))) for _, g in F.groupby('band')])
rows = []
for r in F.itertuples():
    cats = glob.glob(str(G / f'out/*/{r.exp}.cat.ldac')); v1 = G / f'astrom_full/{r.exp}.fits'
    if not cats or not v1.exists(): continue
    out = OD / f'{r.exp}.fits'
    if not out.exists():
        from ldac import read_ldac
        D = read_ldac(cats[0]); ra0, dec0 = np.median(D.ALPHAWIN_J2000), np.median(D.DELTAWIN_J2000)
        gaia = F2.gaia_near(ra0, dec0); C2.calibrate(cats[0], str(out), gaia, F2.ls_gz(gaia, ra0, dec0))
    h2 = fits.getheader(out, 1); h1 = fits.getheader(v1, 1); q, b, kp = C2.header_dcr(h2)
    gaia = F2.gaia_near(h2['RA0'], h2['DEC0']).set_index('source_id'); gz_of = F2.ls_gz(gaia.reset_index(), h2['RA0'], h2['DEC0'])
    for ver, path in (('v1', v1), ('v2', out)):
        t = Table.read(path).to_pandas(); t = t[(t.gaia_id > 0) & (t['flags'] == 0) & (t.mag_psf < 20.5)]; t = t[~fit_half(t.gaia_id.values)]
        g = gaia.reindex(t.gaia_id.values); ok = np.isfinite(g.pmra.values) & g.astrometric_params_solved.isin([31, 95]).values & (g.ruwe.values < 1.4) & np.isfinite(g.bp_rp.values)
        gz = gz_of(t.gaia_id.values); ok &= np.isfinite(gz); t, g, gz = t[ok], g[ok], gz[ok]
        dt = h2['YEAR'] - g.ref_epoch.values; cosd = np.cos(np.radians(g.dec.values))
        if ver == 'v1':
            cc = np.clip(g.bp_rp.values, 0, 3.5) - 1.0; cx, cy = h1['DCR_KX'] * cc, h1['DCR_KY'] * cc
        else: cx, cy = C2.dcr_corr(gz, q, b, kp)
        rx = (t.ra.values - g.ra.values - g.pmra.values * dt / MAS / cosd) * cosd * MAS + cx; ry = (t.dec.values - g.dec.values - g.pmdec.values * dt / MAS) * MAS + cy
        rows.append(pd.DataFrame(dict(exp=r.exp, band=r.band, ver=ver, par=rx * np.sin(q) + ry * np.cos(q), perp=rx * np.cos(q) - ry * np.sin(q), gz=gz,
                                      G=g.phot_g_mean_mag.values, snr=t.snr_win.values)))
    print(r.exp, r.band, 'ncal', h2['DCR_NCAL'], 'iter', h2['DCR_ITER'], flush=True)
S = pd.concat(rows, ignore_index=True); S = S[(S.par.abs() < 300) & (S.perp.abs() < 300)]
S[['par', 'perp']] = S[['par', 'perp']] - S.groupby(['exp', 'ver'])[['par', 'perp']].transform('median')
out = []
for (b_, v), s in S.groupby(['band', 'ver']):
    out.append(dict(band=b_, ver=v, n=len(s), mad_par_bright=mad(s.par[s.snr > 50]), mad_par_G195=mad(s.par[s.G > 19.5]), mad_perp=mad(s.perp),
                    **{f'par_gz{lo}-{hi}': np.median(s.par[(s.gz >= lo) & (s.gz < hi)]) for lo, hi in ((0, 0.8), (0.8, 1.2), (1.2, 1.8), (1.8, 2.6), (2.6, 4.5))}))
O = pd.DataFrame(out); O.to_csv(OD / 'v1_vs_v2.csv', index=False); pd.set_option('display.width', 250); print(O.round(2).to_string(index=False))
