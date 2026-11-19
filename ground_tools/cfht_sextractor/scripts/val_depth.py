"""(i) Depth. For every processed frame: 5-sigma limiting magnitudes (median mag at MAGERR 0.19-0.24) for MAG_AUTO,
MAG_PSF and MAG_APER(2.06"), number of clean sources, and the turnover of the counts.
For the CFIS-r frames that also exist in the UNIONS photcal catalogues we use (CFHT/UNIONS/cat_files/<exp>.photcal.cat,
read by ground_to_gaia_xmatch/instruments/cfht.py): same-exposure comparison of counts and depth. Our zero point is
tied to MAG_PHOT with bright unsaturated point sources (median offset)."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from val_common import *

def lim5(mag, err, lo=0.19, hi=0.24):
    s = (err > lo) & (err < hi) & (mag < 90)
    return float(np.median(mag[s])) if s.sum() > 10 else np.nan

def turnover(mag, lo=14, hi=30, w=0.25):
    h, e = np.histogram(mag[(mag > lo) & (mag < hi)], np.arange(lo, hi + w, w))
    return float(e[np.argmax(h)] + w / 2)

F = frames()
rows = []
cfis = []
for exp, f in F.iterrows():
    try:
        d = load_cat(exp, f.group)
    except FileNotFoundError:
        continue
    clean = d[(d.FLAGS < 4) & (d.IMAFLAGS_ISO == 0)]
    r = dict(exp=exp, group=f.group, band=f.band, exptime=f.exptime, n_all=len(d), n_clean=len(clean),
             lim5_auto=lim5(clean.MAG_AUTO.values, clean.MAGERR_AUTO.values),
             lim5_psf=lim5(clean.MAG_PSF.values, clean.MAGERR_PSF.values),
             lim5_aper2=lim5(clean.MAG_APER_2.values, clean.MAGERR_APER_2.values),
             lim10_auto=lim5(clean.MAG_AUTO.values, clean.MAGERR_AUTO.values, 0.09, 0.11),
             turnover_auto=turnover(clean.MAG_AUTO.values))
    pc = f'{data_root("CFHT/UNIONS/cat_files")}/{exp}.photcal.cat'       # read-only input (data_root from val_common)
    if os.path.exists(pc):
        u = read_photcal(exp)
        i, j, _ = match(clean.ALPHAWIN_J2000.values, clean.DELTAWIN_J2000.values, u.ra.values, u.dec.values, 0.7)
        c = clean.iloc[i]; uu = u.iloc[j]
        b = (c.FLAGS.values == 0) & (np.abs(c.SPREAD_MODEL.values) < 0.003) & (uu.mag.values > 17.5) & (uu.mag.values < 21) & (uu['flags'].values == 0)
        off = float(np.median(uu.mag.values[b] - c.MAG_AUTO.values[b]))
        off_psf = float(np.median(uu.mag.values[b] - c.MAG_PSF.values[b]))
        um = u[(u['flags'] < 4)]
        r.update(zp_offset_to_unions=off, n_unions=len(u), n_unions_clean=len(um),
                 lim5_unions=lim5(um.mag.values, um.magerr.values), turnover_unions=turnover(um.mag.values),
                 mag99_unions=float(np.percentile(um.mag.values, 99)), maxerr_unions=float(um.magerr.max()),
                 lim10_auto_cal=r['lim10_auto'] + off,
                 mag99_auto_cal=float(np.percentile(clean.MAG_AUTO.values[clean.MAG_AUTO.values < 90], 99)) + off,
                 n_ratio=len(clean) / len(um),
                 lim5_auto_cal=r['lim5_auto'] + off, lim5_psf_cal=r['lim5_psf'] + off_psf,
                 turnover_auto_cal=r['turnover_auto'] + off,
                 frac_unions_recovered=len(match(u.ra.values, u.dec.values, d.ALPHAWIN_J2000.values, d.DELTAWIN_J2000.values, 1.0)[0]) / len(u))
        cfis.append((exp, clean.MAG_AUTO.values + off, clean.MAGERR_AUTO.values, clean.MAG_PSF.values + off_psf,
                     clean.MAGERR_PSF.values, um.mag.values, um.magerr.values, r))
    rows.append(r)
    print(exp, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
R = pd.DataFrame(rows); R.to_csv(f'{VAL}/depth.csv', index=False)

if cfis:
    fig, ax = plt.subplots(2, len(cfis), figsize=(4.6 * len(cfis), 7.5), squeeze=False)
    bins = np.arange(16, 28, 0.25)
    for k, (exp, ma, ea, mp, ep, mu, eu, r) in enumerate(cfis):
        a = ax[0, k]
        a.hist(ma, bins, histtype='step', lw=1.5, label=f'this recipe MAG_AUTO (N={len(ma)})')
        a.hist(mu, bins, histtype='step', lw=1.5, label=f'UNIONS photcal MAG_PHOT (N={len(mu)})')
        a.axvline(r['lim5_auto_cal'], c='C0', ls=':'); a.axvline(r['mag99_unions'], c='C1', ls=':')
        a.set_yscale('log'); a.set_xlabel('r (UNIONS photcal scale)'); a.set_ylabel('N / 0.25 mag'); a.set_title(exp)
        a.legend(fontsize=7)
        a = ax[1, k]
        a.scatter(ma[::5], ea[::5], s=1, alpha=0.3, label='MAG_AUTO'); a.scatter(mu[::5], eu[::5], s=1, alpha=0.3, label='UNIONS MAG_PHOT')
        a.axhline(0.217, c='k', lw=0.6); a.set_ylim(0, 0.5); a.set_xlim(16, 27.5); a.set_xlabel('r'); a.set_ylabel('mag error')
        a.text(0.03, 0.95, f"this recipe 5$\\sigma$: AUTO {r['lim5_auto_cal']:.2f}, PSF {r['lim5_psf_cal']:.2f}; 10$\\sigma$ AUTO {r['lim10_auto_cal']:.2f}\n"
               f"UNIONS photcal: S/N>~10 only, 99th pct mag {r['mag99_unions']:.2f}\n"
               f"count turnover: {r['turnover_auto_cal']:.2f} vs {r['turnover_unions']:.2f}; N ratio {r['n_ratio']:.2f}",
               transform=a.transAxes, va='top', fontsize=7)
    fig.tight_layout(); fig.savefig(f'{VAL}/fig_depth_vs_unions.png', dpi=110); plt.close(fig)
print(R.to_string())
