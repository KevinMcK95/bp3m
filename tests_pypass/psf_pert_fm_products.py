#!/usr/bin/env python3
"""Run the wrapper's forward-model perturbation step on an arm directory's products (catalog +
residual + variance), exactly as _fit_one_image does but without refitting; writes the figure and
npz next to the products with a suffix."""
import argparse, os, json, numpy as np
from astropy.io import fits
from astropy.table import Table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm-dir', required=True); ap.add_argument('--image', required=True)
    ap.add_argument('--lib', default='/home/jupyter-kmckinnon/data_bootes/bp3m_lib'); ap.add_argument('--suffix', default='_check')
    ap.add_argument('--max-stars', type=int, default=8000); ap.add_argument('--eps', type=float, default=0.02)
    ap.add_argument('--phase-gauge', action='store_true'); ap.add_argument('--save-delta', default=None, help='write delta_psf to this .npy')
    ap.add_argument('--catalog-sky', action='store_true', help='use the catalog sky instead of the residual-annulus sky')
    a = ap.parse_args()
    from pypass.io import load_stdpsf, find_psf, _DETECTOR_PREFIX, load_image, get_chip_config_from_fits
    from pypass.perturbation import measure_perturbation_fm, plot_perturbation_fm
    from bp3m.pipeline.psf_fitting import _records_from_fits_table
    nm, d = a.image, a.arm_dir
    hdr = fits.getheader(f'{d}/{nm}_flc.fits', 0); det = _DETECTOR_PREFIX[(hdr['INSTRUME'].strip().upper(), hdr['DETECTOR'].strip().upper())]
    psf_cube, xs, ys, psf_scale, _ = load_stdpsf(find_psf(os.path.join(a.lib, 'STDPSFs', det), hdr))
    prev = f'{d}/psf_delta_applied.npy'
    if os.path.exists(prev):
        psf_cube = psf_cube + np.load(prev)[None]
    recs, *_ = _records_from_fits_table(Table.read(f'{d}/{nm}_flc_catalog.fits'))
    chips = get_chip_config_from_fits(f'{d}/{nm}_flc.fits', hdr['INSTRUME'].strip().upper(), hdr['DETECTOR'].strip().upper())
    res = fits.open(f'{d}/{nm}_flc_residual.fits', memmap=True)
    residuals, variances, masks = {}, {}, {}
    for sci_ext, dq_ext, _ in chips:
        _, _, _, dq_mask, x_off, y_off = load_image(f'{d}/{nm}_flc.fits', sci_ext=sci_ext, dq_ext=dq_ext)
        for r in recs:
            if getattr(r, '_chip_ext', sci_ext) == sci_ext:
                r.x = r.x - x_off; r.y = r.y - y_off; r._x_offset = x_off; r._y_offset = y_off
        residuals[sci_ext] = res[f'SCI{sci_ext}'].data.astype(np.float64)
        variances[sci_ext] = res[f'VAR{sci_ext}'].data.astype(np.float64)
        masks[sci_ext] = (res[f'MASK{sci_ext}'].data != 3) | (dq_mask if dq_mask is not None else False)
    pert = measure_perturbation_fm(recs, residuals, variances, masks, psf_cube, xs, ys, psf_scale, hw_pert=5, eps=a.eps,
                                   max_stars=a.max_stars, phase_gauge=a.phase_gauge, annulus_sky=not a.catalog_sky, verbose=True)
    if a.save_delta:
        np.save(a.save_delta, pert['delta_psf'])
    out = f'{d}/psf_perturbation{a.suffix}.png'
    plot_perturbation_fm(pert, pert['delta_psf'], psf_scale, out, title=nm)
    pr = pert['profile_dP'] / pert['profile_P']
    print(f"{nm}: {pert['n_stars']} stars; dP/P r=0..8: " + ' '.join(f'{v:+.2f}' for v in pr)
          + f"; |dP| max per px {np.abs(pert['delta_psf']).max()*1e4:.1f}e-4; map rms {np.sqrt(np.nanmean(pert['map_before']**2))*1e4:.1f} -> {np.sqrt(np.nanmean(pert['map_after']**2))*1e4:.1f}; std resid {pert['std_resid_rms']:.2f}")
    print('->', out)


if __name__ == '__main__':
    main()
