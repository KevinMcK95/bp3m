#!/usr/bin/env python3
"""Forward-model PSF perturbation from one image's fit products (catalog + residual FITS).

Writes <out>/<image>_psf_delta_fm.npy (sample-domain, same shape as the library PSF; moments
pinned) plus a text summary: the radial profile of the correction next to the data/model excess
measured directly on the raw image, and the nuisance statistics.  Feed the .npy back through
`sky_prior_ab.py --psf-delta` for the second pass."""
import argparse, json, os
import numpy as np
from astropy.io import fits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm-dir', required=True, help='<root>/<arm>/<image> directory with catalog + residual')
    ap.add_argument('--image', required=True)
    ap.add_argument('--lib', default='/home/jupyter-kmckinnon/data_bootes/bp3m_lib')
    ap.add_argument('--out', required=True)
    ap.add_argument('--hw-pert', type=int, default=5); ap.add_argument('--eps', type=float, default=0.02)
    ap.add_argument('--lam-smooth', type=float, default=1.0); ap.add_argument('--lam-ridge', type=float, default=0.02)
    ap.add_argument('--flux-min', type=float, default=300.0); ap.add_argument('--max-stars', type=int, default=12000)
    ap.add_argument('--isolation', type=float, default=8.0)
    a = ap.parse_args()
    from pypass.io import load_stdpsf, find_psf, _DETECTOR_PREFIX
    from pypass.perturbation import stars_from_products, fit_perturbation
    nm = a.image; d = a.arm_dir
    hdr = fits.getheader(f'{d}/{nm}_flc.fits', 0)
    det = _DETECTOR_PREFIX[(hdr['INSTRUME'].strip().upper(), hdr['DETECTOR'].strip().upper())]
    psf_path = find_psf(os.path.join(a.lib, 'STDPSFs', det), hdr)
    psf_cube, xs, ys, psf_scale, _ = load_stdpsf(psf_path)
    prev = f'{d}/psf_delta_applied.npy'
    if os.path.exists(prev):                       # second pass: the fit used P + previous delta
        psf_cube = psf_cube + np.load(prev)[None]
    cat = fits.getdata(f'{d}/{nm}_flc_catalog.fits', 1)
    with fits.open(f'{d}/{nm}_flc_residual.fits', memmap=True) as h:
        stars = stars_from_products(cat, h, psf_cube, xs, ys, psf_scale, hw_pert=a.hw_pert, flux_min=a.flux_min,
                                    isolation=a.isolation, max_stars=a.max_stars, chi2_max=5.0)
    print(f'{nm}: {len(stars)} stars, PSF {os.path.basename(psf_path)}, scale {psf_scale}', flush=True)
    P = psf_cube[len(psf_cube) // 2]
    dP, info = fit_perturbation(stars, P, psf_scale, hw_pert=a.hw_pert, eps=a.eps, lam_smooth=a.lam_smooth,
                                lam_ridge=a.lam_ridge, verbose=True)
    total = dP + (np.load(prev) if os.path.exists(prev) else 0.0)
    os.makedirs(a.out, exist_ok=True)
    np.save(f'{a.out}/{nm}_psf_delta_fm.npy', total)
    n = P.shape[0]; half = n // 2; s = int(psf_scale)
    yy, xx = np.mgrid[-8:9, -8:9]; rr = np.hypot(xx, yy); Pd = lambda A: A[half + yy * s, half + xx * s]
    bins = [(0, .5), (.5, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 4.5), (4.5, 5.5), (5.5, 6.5), (6.5, 8.5)]
    prof = lambda A: [np.mean(Pd(A)[(rr >= p) & (rr < q)]) for p, q in bins]
    lines = [f'{nm}: {info["n_stars"]} stars, {info["n_pix"]:,} pixels; eps {a.eps}, lam_smooth {a.lam_smooth}, lam_ridge {a.lam_ridge}, hw_pert {a.hw_pert}',
             'r bins (px):        ' + ' '.join(f'{p:.0f}-{q:.0f}'.rjust(7) for p, q in bins),
             'model P /px (1e-4): ' + ' '.join(f'{v*1e4:7.1f}' for v in prof(P)),
             'dP (this pass)      ' + ' '.join(f'{v*1e4:7.1f}' for v in prof(dP)),
             'dP / P              ' + ' '.join(f'{v/w:7.2f}' for v, w in zip(prof(dP), prof(P))),
             f'pinned (a, bx, by): {np.round(info["pinned"], 5).tolist()}']
    nu = info['nuisance']; fl = np.array([st['flux'] for st in stars])
    lines.append(f'nuisances: df/f median {np.median(nu[:,0]/fl):+.4f} (MAD {1.4826*np.median(np.abs(nu[:,0]/fl - np.median(nu[:,0]/fl))):.4f}), '
                 f'ddx {np.median(nu[:,1])*1e3:+.2f} mpx (MAD {1.4826*np.median(np.abs(nu[:,1]))*1e3:.1f}), ddy {np.median(nu[:,2])*1e3:+.2f} mpx, '
                 f'pedestal median {np.median(nu[:,3]):+.2f} e- (MAD {1.4826*np.median(np.abs(nu[:,3]-np.median(nu[:,3]))):.2f}); '
                 f'Huber-downweighted pixels {np.mean(info["wr"] < 1)*100:.1f}%')
    txt = '\n'.join(lines); print(txt); open(f'{a.out}/{nm}_psf_delta_fm.txt', 'w').write(txt + '\n')


if __name__ == '__main__':
    main()
