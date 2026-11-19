"""Colour-dependent astrometric residuals (10-27; user: explore colour-based corrections).  Held-out Gaia stars only
(calib_frame.fit_half False), residual = calibrated position + the frame's current linear DCR term k (BP-RP - 1) (CFHT; the
correction the build applies) - Gaia at the frame epoch.  Residuals are rotated into the parallactic frame (par = toward the
zenith, perp), using the frame's airmass and the hour angle from MJD (CFHT at Mauna Kea).
Questions:
  1. after the current per-frame LINEAR term, is any colour dependence left (binned residual vs BP-RP, per band)?
  2. does the DCR slope follow physics: per-frame fitted slope along par ~ kappa_band tan z, perp ~ 0?
  3. lateral colour: does the colour slope depend on the distance from the field centre?
  4. g frames (not used for astrometry): residual vs colour before any DCR term.
Outputs calib_sdss/colour_cfht_{bins,frames}.csv and fig_colour_cfht.png.  Usage: diag_colour.py [n_frames_per_band]"""
import sys, glob, numpy as np, pandas as pd
from pathlib import Path
from astropy.table import Table
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).parent))
from calib_frame import fit_half
from diag_turbulence import gaia_near
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; Q = G / 'calib_sdss'; MAS = 3.6e6
LAT, LON = np.radians(19.8255), -155.4690      # CFHT
mad = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))

def par_angle(mjd, ra, dec):
    gmst = (280.46061837 + 360.98564736629 * (mjd - 51544.5)) % 360
    ha = np.radians(((gmst + LON - ra) + 180) % 360 - 180); d = np.radians(dec)
    q = np.arctan2(np.sin(ha), np.tan(LAT) * np.cos(d) - np.sin(d) * np.cos(ha))
    cz = np.sin(LAT) * np.sin(d) + np.cos(LAT) * np.cos(d) * np.cos(ha)
    return q, np.degrees(ha), np.tan(np.arccos(np.clip(cz, -1, 1)))

def frames(nper):
    fs = [f for f in sorted(glob.glob(str(G / 'astrom_full/*.fits'))) if not f.endswith('.tmp.fits')]
    H = pd.DataFrame([dict(f=f, **{k: fits.getheader(f, 1)[k] for k in ('EXP', 'MJD', 'YEAR', 'BAND', 'RA0', 'DEC0', 'DCR_KX', 'DCR_KY', 'AIRMASS')}) for f in fs])
    rng = np.random.default_rng(1027)
    return pd.concat([g.sample(min(nper, len(g)), random_state=rng.integers(1 << 31)) for _, g in H.groupby('BAND')])

def load(H):
    parts = []
    for h in H.itertuples():
        t = Table.read(h.f).to_pandas(); t = t[(t.gaia_id > 0) & (t['flags'] == 0) & (t.mag_psf < 20.5)]
        t = t[~fit_half(t.gaia_id.values)]
        if len(t) < 20: continue
        g = gaia_near(h.RA0, h.DEC0).set_index('source_id').reindex(t.gaia_id.values)
        ok = (np.isfinite(g.pmra.values) & np.isfinite(g.bp_rp.values) & g.astrometric_params_solved.isin([31, 95]).values & (g.ruwe.values < 1.4))
        t, g = t[ok], g[ok]
        dt = h.YEAR - g.ref_epoch.values; cosd = np.cos(np.radians(g.dec.values)); c = g.bp_rp.values
        cc = np.clip(c, 0, 3.5) - 1.0
        rx = (t.ra.values - g.ra.values - g.pmra.values * dt / MAS / cosd) * cosd * MAS + h.DCR_KX * cc
        ry = (t.dec.values - g.dec.values - g.pmdec.values * dt / MAS) * MAS + h.DCR_KY * cc
        q, ha, tz = par_angle(h.MJD, h.RA0, h.DEC0)
        # par = toward zenith: on the sky, the zenith direction at parallactic angle q (east of north) -> (x=E, y=N) = (sin q, cos q)
        par = rx * np.sin(q) + ry * np.cos(q); perp = rx * np.cos(q) - ry * np.sin(q)
        rad = np.hypot((t.ra.values - h.RA0) * np.cos(np.radians(h.DEC0)), t.dec.values - h.DEC0)
        parts.append(pd.DataFrame(dict(exp=h.EXP, band=h.BAND, era='new' if h.YEAR >= 2015 else 'old', airmass=h.AIRMASS, tanz=tz, q=np.degrees(q),
                                       kx=h.DCR_KX, ky=h.DCR_KY, c=c, mag=t.mag_psf.values, rx=rx, ry=ry, par=par, perp=perp, rad=rad,
                                       rx_raw=rx - h.DCR_KX * cc, ry_raw=ry - h.DCR_KY * cc)))
    D = pd.concat(parts, ignore_index=True)
    D = D[(np.abs(D.rx) < 300) & (np.abs(D.ry) < 300)].copy()
    for a in ('rx', 'ry', 'par', 'perp', 'rx_raw', 'ry_raw'): D[a] -= D.groupby('exp')[a].transform('median')
    q = np.radians(D.q); D['par_raw'] = D.rx_raw * np.sin(q) + D.ry_raw * np.cos(q); D['perp_raw'] = D.rx_raw * np.cos(q) - D.ry_raw * np.sin(q)
    return D

if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    H = frames(n); D = load(H)
    print(f'{D.exp.nunique()} frames ({D.groupby("band").exp.nunique().to_dict()}), {len(D)} held-out Gaia stars', flush=True)
    cb = [0.3, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.5]; D['cbin'] = pd.cut(D.c, cb)
    B = D.groupby(['band', 'cbin'], observed=True).agg(n=('par', 'size'), par=('par', 'median'), perp=('perp', 'median'), par_raw=('par_raw', 'median'),
                                                       perp_raw=('perp_raw', 'median'), mad_par=('par', mad), mad_perp=('perp', mad)).reset_index()
    B['e'] = 1.2533 * B.mad_par / np.sqrt(B.n); B.to_csv(Q / 'colour_cfht_bins.csv', index=False)
    pd.set_option('display.width', 220); print(B.round(2).to_string(index=False))
    # per-frame slopes (raw: no DCR term) along par / perp vs tan z, and the residual slope after the current term vs radius
    rows = []
    for e, s in D.groupby('exp'):
        cc = np.clip(s.c, 0, 3.5) - 1
        if cc.std() < 0.2: continue
        fit = lambda y: np.polyfit(cc, y, 1)[0]
        rows.append(dict(exp=e, band=s.band.iloc[0], era=s.era.iloc[0], tanz=s.tanz.iloc[0], airmass=s.airmass.iloc[0], q=s.q.iloc[0], n=len(s),
                         k_par_raw=fit(s.par_raw), k_perp_raw=fit(s.perp_raw), k_par_res=fit(s.par), k_perp_res=fit(s.perp),
                         k_par_res_inner=np.polyfit(cc[s.rad < 0.4], s.par[s.rad < 0.4], 1)[0] if (s.rad < 0.4).sum() > 10 else np.nan,
                         k_par_res_outer=np.polyfit(cc[s.rad >= 0.4], s.par[s.rad >= 0.4], 1)[0] if (s.rad >= 0.4).sum() > 10 else np.nan))
    F = pd.DataFrame(rows); F.to_csv(Q / 'colour_cfht_frames.csv', index=False)
    for (b, era), s in F.groupby(['band', 'era']):
        A = np.polyfit(s.tanz, s.k_par_raw, 1)
        print(f'{b} {era}: {len(s)} frames; raw slope along par = {A[0]:.1f} tan z + {A[1]:.1f} mas/mag (scatter {mad(s.k_par_raw - np.polyval(A, s.tanz)):.1f}); '
              f'perp median {s.k_perp_raw.median():.1f} (mad {mad(s.k_perp_raw):.1f}); residual after current term: par {s.k_par_res.median():.2f}, perp {s.k_perp_res.median():.2f}; '
              f'inner-outer {np.nanmedian(s.k_par_res_inner - s.k_par_res_outer):.2f}', flush=True)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    bands = sorted(D.band.unique()); fig, ax = plt.subplots(2, len(bands), figsize=(5 * len(bands), 9), squeeze=False)
    for j, b in enumerate(bands):
        s = B[B.band == b]; x = [iv.mid for iv in s.cbin]
        ax[0, j].errorbar(x, s.par_raw, s.e, fmt='o-', label='no DCR term (par)'); ax[0, j].errorbar(x, s.perp_raw, s.e, fmt='s--', label='no DCR term (perp)')
        ax[0, j].errorbar(x, s.par, s.e, fmt='o-', label='current linear term (par)'); ax[0, j].errorbar(x, s.perp, s.e, fmt='s--', label='current linear term (perp)')
        ax[0, j].axhline(0, c='k', lw=0.6); ax[0, j].set_xlabel('Gaia BP-RP'); ax[0, j].set_ylabel('median held-out residual (mas)'); ax[0, j].set_title(f'CFHT {b}', fontsize=10); ax[0, j].legend(fontsize=7)
        f = F[F.band == b]
        for era, mk in (('new', 'o'), ('old', 's')):
            g = f[f.era == era]; ax[1, j].plot(g.tanz, g.k_par_raw, mk, ms=3, label=f'{era}: along par'); ax[1, j].plot(g.tanz, g.k_perp_raw, mk, ms=3, mfc='none', label=f'{era}: perp')
        ax[1, j].axhline(0, c='k', lw=0.6); ax[1, j].set_xlabel('tan z'); ax[1, j].set_ylabel('per-frame colour slope, no DCR term (mas/mag)'); ax[1, j].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(Q / 'fig_colour_cfht.png', dpi=110); print('written')
