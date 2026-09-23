#!/usr/bin/env python3
"""Independent flux reference for the sky-prior A/B: large-aperture photometry of bright isolated
stars on the raw image (r <= R_AP, sky from a far annulus), corrected for the PSF's encircled
energy inside R_AP taken from the STDPSF itself.  Tells which arm's PSF fluxes are closer to the
total flux, and how the encircled-energy of the data compares with the model."""
import argparse
import numpy as np
from astropy.io import fits
from scipy.spatial import cKDTree

R_AP, SK_IN, SK_OUT = 8.0, 11.0, 16.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='/home/jupyter-kmckinnon/data_bootes/hst_dist_corr/psf_field/skyprior_test')
    ap.add_argument('--image', required=True); ap.add_argument('--arms', nargs='+', default=['baseline', 'prior'])
    ap.add_argument('--psf', default='/home/jupyter-kmckinnon/data_bootes/bp3m_lib/STDPSFs/ACSWFC/STDPSF_ACSWFC_F814W_SM3.fits')
    a = ap.parse_args()
    nm = a.image
    cats = {arm: fits.getdata(f'{a.root}/{arm}/{nm}/{nm}_flc_catalog.fits', 1) for arm in a.arms}
    ref = cats[a.arms[0]]
    raw = fits.open(f'{a.root}/{a.arms[0]}/{nm}/{nm}_flc.fits')
    # encircled energy of the model inside R_AP (central STDPSF, per-detector-pixel sampling)
    cube = fits.getdata(a.psf); P = cube[len(cube) // 2]; h = P.shape[0] // 2; s = 4
    yy, xx = np.mgrid[-12:13, -12:13]; Pd = P[h + yy * s, h + xx * s]; rr = np.hypot(xx, yy)
    ee = Pd[rr <= R_AP].sum() / Pd.sum()
    print(f'{nm}: model encircled energy inside r<={R_AP:.0f} px (of the +-12 px total): {ee:.4f}; annulus {SK_IN}-{SK_OUT} model mean/px {Pd[(rr>=SK_IN)&(rr<=SK_OUT)].mean():.2e}')
    Y, X = np.mgrid[-17:18, -17:18]; RR = np.hypot(X, Y); inap = RR <= R_AP; inan = (RR >= SK_IN) & (RR <= SK_OUT)
    rows = []
    for ext in (1, 4):
        sci = raw[ext].data; yoff = 2048.0 if ext == 4 else 0.0
        sel = ((ref['chip_ext'] == ext) & (ref['flux'] > 5e3) & (ref['flux'] < 8e4) & (ref['dist_nearest'] > 18)
               & (ref['qfit'] < 0.3) & (ref['n_sat'] == 0) & (ref['converged'] != 0))
        idx = {}
        for arm in a.arms[1:]:
            c = cats[arm]; sb = c['chip_ext'] == ext
            t = cKDTree(np.column_stack([c['x'][sb], c['y'][sb]])); d, j = t.query(np.column_stack([ref['x'][sel], ref['y'][sel]]))
            idx[arm] = np.where(d < 0.7, np.flatnonzero(sb)[j], -1)
        for k, r in enumerate(ref[sel]):
            ix, iy = int(round(r['x'])), int(round(r['y'] - yoff))
            if not (17 <= ix < sci.shape[1] - 17 and 17 <= iy < sci.shape[0] - 17):
                continue
            st = sci[iy - 17:iy + 18, ix - 17:ix + 18].astype(float)
            skyv = st[inan]; med = np.median(skyv); mad = 1.4826 * np.median(np.abs(skyv - med)); skyv = skyv[np.abs(skyv - med) < 3 * mad + 1e-9]
            sky = np.median(skyv)
            fap = (st[inap] - sky).sum() / ee
            row = dict(ext=ext, flux_ref=r['flux'], sky_ref=r['sky'], sky_ap=sky, f_ap=fap)
            for arm in a.arms[1:]:
                jj = idx[arm][k]; row[f'flux_{arm}'] = cats[arm]['flux'][jj] if jj >= 0 else np.nan
            rows.append(row)
    import pandas as pd
    d = pd.DataFrame(rows)
    print(f'{len(d)} bright isolated stars (5e3<F<8e4, dist_nearest>18); aperture sky median {d.sky_ap.median():.1f} e-, '
          f'{a.arms[0]} fitted sky median {d.sky_ref.median():.1f}')
    for lo, hi in [(5e3, 1e4), (1e4, 2e4), (2e4, 4e4), (4e4, 8e4)]:
        m = (d.flux_ref >= lo) & (d.flux_ref < hi)
        if m.sum() < 5: continue
        line = f'  F {lo:>6.0f}-{hi:<6.0f} n={m.sum():4d}: {a.arms[0]}/aperture median {np.median(d.flux_ref[m]/d.f_ap[m]):.4f} (MAD {1.4826*np.median(np.abs(d.flux_ref[m]/d.f_ap[m]-np.median(d.flux_ref[m]/d.f_ap[m]))):.4f})'
        for arm in a.arms[1:]:
            q = d[f'flux_{arm}'][m] / d.f_ap[m]; q = q[np.isfinite(q)]
            line += f' | {arm}/aperture {np.median(q):.4f} (MAD {1.4826*np.median(np.abs(q-np.median(q))):.4f})'
        print(line)


if __name__ == '__main__':
    main()
