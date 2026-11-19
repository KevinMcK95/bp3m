"""(iv) PSFEx FWHM per CCD across the focal plane, and within-CCD range; (v) runtime and output size per frame."""
import glob, re, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from val_common import *

F = frames()
rows, maps = [], []
for exp, f in F.iterrows():
    p = f'{ROOT}/out/{f.group}/{exp}.psfex.csv'
    if not os.path.exists(p):
        continue
    t = pd.read_csv(p)
    d = load_cat(exp, f.group)
    pos = d.groupby('EXT_NUMBER')[['ALPHAWIN_J2000', 'DELTAWIN_J2000']].median()
    t = t.merge(pos, left_on='ccd', right_index=True, how='left')
    pix = t.fwhm_arcsec_mean / t.fwhm_px_mean
    t['range_arcsec'] = (t.fwhm_px_max - t.fwhm_px_min) * pix
    log = open(f'{ROOT}/out/{f.group}/{exp}.log').read()
    m = re.search(r'TIMING \S+ prep=([\d.]+)s ccds=([\d.]+)s merge=([\d.]+)s total=([\d.]+)s .* size_MB=([\d.]+)', log)
    ccd_cpu = np.nan
    rows.append(dict(exp=exp, group=f.group, band=f.band, exptime=f.exptime, n_ccd=len(t), n_obj=len(d),
                     seeing_med=np.median(t.fwhm_arcsec_mean), seeing_min_ccd=t.fwhm_arcsec_mean.min(),
                     seeing_max_ccd=t.fwhm_arcsec_mean.max(), across_fp_rel=(t.fwhm_arcsec_mean.max() - t.fwhm_arcsec_mean.min()) / np.median(t.fwhm_arcsec_mean),
                     within_ccd_range_med=np.median(t.range_arcsec), n_psf_stars_med=np.median(t.n_psf_stars),
                     chi2_med=np.median(t.chi2), ellip_med=np.median(t.ellip_mean),
                     t_prep=float(m.group(1)) if m else np.nan, t_ccds=float(m.group(2)) if m else np.nan,
                     t_total=float(m.group(4)) if m else np.nan, size_MB=float(m.group(5)) if m else np.nan,
                     psf_MB=os.path.getsize(f'{ROOT}/out/{f.group}/{exp}.psf') / 1e6))
    maps.append((exp, f, t))
R = pd.DataFrame(rows); R.to_csv(f'{VAL}/psf_runtime.csv', index=False)
pd.set_option('display.width', 250); print(R.round(3).to_string())
n = len(maps); nc = 6; nr = int(np.ceil(n / nc))
fig, ax = plt.subplots(nr, nc, figsize=(3.3 * nc, 3.3 * nr), squeeze=False)
for a, (exp, f, t) in zip(ax.flat, maps):
    x = (t.ALPHAWIN_J2000 - f.ra) * np.cos(np.radians(f.dec)); y = t.DELTAWIN_J2000 - f.dec
    sc = a.scatter(x, y, c=t.fwhm_arcsec_mean, s=260 * (1 + t.range_arcsec / t.fwhm_arcsec_mean.median()), marker='s', cmap='viridis')
    plt.colorbar(sc, ax=a, fraction=0.046, label='PSFEx FWHM (")')
    a.invert_xaxis(); a.set_aspect('equal'); a.set_title(f'{exp} {f.band} {f.group}', fontsize=8); a.tick_params(labelsize=6)
for a in ax.flat[n:]:
    a.axis('off')
fig.suptitle('PSFEx FWHM per CCD (marker size grows with within-CCD FWHM range)', fontsize=10)
fig.tight_layout(); fig.savefig(f'{VAL}/fig_psf_fwhm.png', dpi=110); plt.close(fig)
