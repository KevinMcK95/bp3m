#!/usr/bin/env python3
"""CFHT per-DETECTION error diagnostic (user 11-02: calibrate CFHT errors per detection as for SDSS, not only at the PM level).
Production frames astrom_v2/ (calib_frame_v2; quoted covariance = SExtractor centroid covariance mapped through the per-CCD map
+ per-CCD floor^2 + fit variance, the floor measured from IN-SAMPLE residuals of the calibrators).  For a frame sample per
(band, era) the 30 % HELD-OUT Gaia stars (calib_frame.fit_half False; never in any frame map) give
  r = CFHT position (+ the frame's DCR correction at the star's LS g-z) - Gaia position at the frame epoch (5p/6p, RUWE < 1.4)
  pull z = r / sqrt(C_quoted + C_gaia) per sky axis, C_gaia = position + PM covariance propagated to the epoch (parallax ignored:
  < 1 mas at these magnitudes, vs 5-20 mas detection errors).
No per-frame median is subtracted (a frame/CCD offset is part of the calibration error the covariance must describe).
Outputs calib_sdss/errdiag/: det_resid.parquet (per detection), errdiag_bins.csv (robust pull sd per band x era x mag bin, and
the excess variance median(r^2 - C_quoted - C_gaia) split into centroid / floor / fit terms).  Usage: cfht_err_diag.py N_PER_GROUP
11-02 late (v4; HARD RULE full 5D): with GD1_GAIA_PROP=5d (default) the held-out Gaia stars are propagated with gaia5d (PM + L21-corrected
parallax at the frame's GAIA_MJD header epoch (v4: mid-exposure; else MJD), covariance J C5 J^T); pm_legacy = the pre-v4 lines.
GD1_ERRDIAG_BASE (default calib_sdss) = parent of the output dir; GD1_NPROC (default 8) = worker processes."""
import sys, glob, os, numpy as np, pandas as pd
from pathlib import Path
from astropy.io import fits
from astropy.table import Table
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, str(Path(__file__).parent))
import calib_frame_v2 as C2, calib_full_v2 as F2, gaia5d
from calib_frame import fit_half
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; MAS = 3.6e6
AST = Path(os.environ.get('GD1_ASTROM_DIR', G / 'astrom_v2'))          # 11-02: v3 test = calib_sdss/v3test
OD = G / os.environ.get('GD1_ERRDIAG_BASE', 'calib_sdss') / ('errdiag' + os.environ.get('GD1_ERRDIAG_SFX', '')); OD.mkdir(parents=True, exist_ok=True)
if gaia5d.mode() == '5d' and OD.resolve().parent == (G / 'calib_sdss').resolve(): raise SystemExit('cfht_err_diag 5D into calib_sdss/ (PM-only v3): set GD1_ERRDIAG_BASE')
NPROC = int(os.environ.get('GD1_NPROC', '8'))
ERAS = [(2000, 2014, 'early'), (2014, 2017.5, 'mid'), (2017.5, 2030, 'cfis')]

def one(exp):
    p = AST / f'{exp}.fits'; h = fits.getheader(p, 1); q, b, kp = C2.header_dcr(h)
    t = Table.read(p).to_pandas(); t = t[(t.gaia_id > 0) & (t['flags'] == 0)]; t = t[~fit_half(t.gaia_id.values)]
    if not len(t): return None
    five = gaia5d.mode() == '5d'
    if five: import calib_full_v4 as F4
    gaia = (F4 if five else F2).gaia_near(h['RA0'], h['DEC0']).set_index('source_id'); gz_of = F2.ls_gz(gaia.reset_index(), h['RA0'], h['DEC0'])
    g = gaia.reindex(t.gaia_id.values)
    ok = np.isfinite(g.pmra.values) & g.astrometric_params_solved.isin([31, 95]).values & (g.ruwe.values < 1.4)
    gz = gz_of(t.gaia_id.values); ok &= np.isfinite(gz); t, g, gz = t[ok], g[ok], gz[ok]
    dt = h['YEAR'] - g.ref_epoch.values; cosd = np.cos(np.radians(g.dec.values)); cx, cy = C2.dcr_corr(gz, q, b, kp)
    e = lambda c: g[c].values
    if five:                                                               # v4: full 5D prediction at the frame's Gaia epoch
        P5 = gaia5d.propagate(g, float(h.get('GAIA_MJD', h['MJD'])))
        rx = (t.ra.values - P5['ra']) * np.cos(np.radians(P5['dec'])) * MAS + cx; ry = (t.dec.values - P5['dec']) * MAS + cy
        gxx, gyy = P5['cxx'], P5['cyy']
    else:
        rx = (t.ra.values - g.ra.values - g.pmra.values * dt / MAS / cosd) * cosd * MAS + cx
        ry = (t.dec.values - g.dec.values - g.pmdec.values * dt / MAS) * MAS + cy
        gxx = e('ra_error') ** 2 + dt ** 2 * e('pmra_error') ** 2 + 2 * dt * e('ra_pmra_corr') * e('ra_error') * e('pmra_error')
        gyy = e('dec_error') ** 2 + dt ** 2 * e('pmdec_error') ** 2 + 2 * dt * e('dec_pmdec_corr') * e('dec_error') * e('pmdec_error')
    if 'floor2_x' in t:                                                    # v3 components (per axis; reported as the axis mean)
        fl, fs = np.sqrt((t.floor2_x.values + t.floor2_y.values) / 2), np.sqrt((t.vpred_x.values + t.vpred_y.values) / 2)
    else:
        Q = pd.read_csv(AST / f'{exp}.qa.csv').set_index('ccd'); fl = Q.floor_mas.reindex(t.ccd.values).values; fs = Q.fit_sigma_mas.reindex(t.ccd.values).values
    return pd.DataFrame(dict(exp=exp, band=h['BAND'], year=h['YEAR'], airmass=h.get('AIRMASS', np.nan), ccd=t.ccd.values, rx=rx, ry=ry,
                             cxx=t.cxx.values, cyy=t.cyy.values, gxx=gxx, gyy=gyy, floor2=fl ** 2, fit2=fs ** 2, G=e('phot_g_mean_mag'),
                             mag=t.mag_psf.values, snr=t.snr_win.values, gz=gz))

if __name__ == '__main__':
    n = int(sys.argv[1]); rng = np.random.default_rng(1102)
    fr = []
    for p in sorted(glob.glob(str(G / 'astrom_v2/*.qa.csv'))):           # frame list from production v2 (sample selection)
        exp = os.path.basename(p)[:-7]
        if os.path.getsize(p) < 200: continue
        q = pd.read_csv(p, nrows=1)
        if not len(q): continue
        fr.append(dict(exp=exp, band=q.band[0], year=q.year[0]))
    F = pd.DataFrame(fr); F['era'] = pd.cut(F.year, [e[0] for e in ERAS] + [ERAS[-1][1]], labels=[e[2] for e in ERAS])
    print(len(F), 'frames;', F.groupby(['band', 'era'], observed=True).size().to_dict(), flush=True)
    S = pd.concat([g.sample(min(n, len(g)), random_state=int(rng.integers(1 << 31))) for _, g in F.groupby(['band', 'era'], observed=True)])
    if os.environ.get('GD1_ERRDIAG_EXPS'): S = pd.DataFrame(dict(exp=open(os.environ['GD1_ERRDIAG_EXPS']).read().split()))   # same sample as a previous run
    with ProcessPoolExecutor(NPROC) as ex:
        D = pd.concat([d for d in ex.map(one, S.exp, chunksize=2) if d is not None], ignore_index=True)
    D['era'] = pd.cut(D.year, [e[0] for e in ERAS] + [ERAS[-1][1]], labels=[e[2] for e in ERAS])
    D.to_parquet(OD / 'det_resid.parquet', index=False)
    rs = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))
    D['zx'] = D.rx / np.sqrt(D.cxx + D.gxx); D['zy'] = D.ry / np.sqrt(D.cyy + D.gyy)
    D['cen'] = (D.cxx + D.cyy) / 2 - D.floor2 - D.fit2           # centroid part of the quoted variance (per axis)
    D['ex'] = (D.rx ** 2 + D.ry ** 2) / 2 - (D.cxx + D.cyy) / 2 - (D.gxx + D.gyy) / 2
    MB = [16, 18, 19, 20, 21, 22, 23, 24.5]
    rows = []
    for (b_, er), d in D.groupby(['band', 'era'], observed=True):
        for lo, hi in zip(MB[:-1], MB[1:]):
            s = d[(d.mag >= lo) & (d.mag < hi)]
            if len(s) < 50: continue
            rows.append(dict(band=b_, era=er, mag=f'{lo}-{hi}', n=len(s), n_frames=s.exp.nunique(), pull_sd_x=rs(s.zx), pull_sd_y=rs(s.zy),
                             pull_mu_x=s.zx.median(), pull_mu_y=s.zy.median(), rms_resid_mas=np.sqrt(rs(s.rx) ** 2 / 2 + rs(s.ry) ** 2 / 2),
                             quoted_mas=np.sqrt(np.median((s.cxx + s.cyy) / 2)), centroid_mas=np.sqrt(np.median(s.cen.clip(0))),
                             floor_mas=np.sqrt(np.median(s.floor2)), fit_mas=np.sqrt(np.median(s.fit2)), gaia_mas=np.sqrt(np.median((s.gxx + s.gyy) / 2)),
                             excess_var_mas2=np.median(s.ex), frac_floor0=float((s.floor2 == 0).mean())))
    B = pd.DataFrame(rows); B.to_csv(OD / 'errdiag_bins.csv', index=False); pd.set_option('display.width', 250); print(B.round(2).to_string(index=False))
