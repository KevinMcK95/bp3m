"""Merge per-CCD FITS_LDAC catalogues, PSF models and PSFEx diagnostics of one frame.
Usage: python -I merge_ldac.py <workdir> <expnum> <outdir>
Writes <outdir>/<expnum>.cat.ldac (EXT_NUMBER set to the CCD's MEF extension), <expnum>.psf, <expnum>.psfex.csv"""
import sys, glob, os, numpy as np
from astropy.io import fits
from astropy.io.votable import parse
W, exp, out = sys.argv[1:4]
cats = sorted(glob.glob(f'{W}/{exp}_??.cat.ldac'))
hl, hp, rows = [fits.PrimaryHDU()], [fits.PrimaryHDU()], []
nobj = 0
for c in cats:
    k = int(os.path.basename(c).split('_')[1][:2])
    with fits.open(c) as h:
        for hdu in h[1:]:
            hdu = hdu.copy()
            if hdu.name == 'LDAC_OBJECTS':
                hdu.data['EXT_NUMBER'] = k; nobj += len(hdu.data)
            hl.append(hdu)
    pf = c.replace('.cat.ldac', '.pass1.psf')
    if os.path.exists(pf):
        with fits.open(pf) as h:
            x = h[1].copy(); x.header['CCDEXT'] = k; x.header['EXTNAME'] = f'PSF_CCD{k:02d}'; hp.append(x)
    xf = c.replace('.cat.ldac', '.psfex.xml')
    try:
        t = parse(xf).get_table_by_id('PSF_Extensions').to_table()
        r = t[0]
        rows.append((k, int(r['NStars_Accepted_Total']), float(r['FWHM_Mean']), float(r['FWHM_Min']), float(r['FWHM_Max']),
                     float(r['FWHM_WCS_Mean']), float(r['Ellipticity_Mean']), float(r['Chi2_Mean']), float(r['Residuals_Mean'])))
    except Exception as e:
        rows.append((k, -1) + (np.nan,) * 7)
fits.HDUList(hl).writeto(f'{out}/{exp}.cat.ldac', overwrite=True)
fits.HDUList(hp).writeto(f'{out}/{exp}.psf', overwrite=True)
with open(f'{out}/{exp}.psfex.csv', 'w') as f:
    f.write('ccd,n_psf_stars,fwhm_px_mean,fwhm_px_min,fwhm_px_max,fwhm_arcsec_mean,ellip_mean,chi2,residuals\n')
    for r in rows:
        f.write(','.join(str(v) for v in r) + '\n')
print(f'MERGED {exp}: {len(cats)} CCDs, {nobj} objects')
