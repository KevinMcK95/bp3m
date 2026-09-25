"""Compare phase-gauged solutions at different gauge weights / tolerances: time, iterations, delta agreement, phase-bin mean shifts."""
import sys, time, os, numpy as np
from astropy.io import fits
from astropy.table import Table
from pypass.io import load_stdpsf, find_psf, _DETECTOR_PREFIX, load_image, get_chip_config_from_fits
from pypass.perturbation import measure_perturbation_fm
from bp3m.pipeline.psf_fitting import _records_from_fits_table
d = sys.argv[1]; nm = sys.argv[2]
hdr = fits.getheader(f'{d}/{nm}_flc.fits', 0); det = _DETECTOR_PREFIX[(hdr['INSTRUME'].strip().upper(), hdr['DETECTOR'].strip().upper())]
psf_cube, xs, ys, psf_scale, _ = load_stdpsf(find_psf(os.path.join('/home/jupyter-kmckinnon/data_bootes/bp3m_lib/STDPSFs', det), hdr))
recs0, *_ = _records_from_fits_table(Table.read(f'{d}/{nm}_flc_catalog.fits'))
chips = get_chip_config_from_fits(f'{d}/{nm}_flc.fits', hdr['INSTRUME'].strip().upper(), hdr['DETECTOR'].strip().upper())
res = fits.open(f'{d}/{nm}_flc_residual.fits', memmap=True); R, V, M = {}, {}, {}
import copy
for sci_ext, dq_ext, _ in chips:
    _, _, _, dq, xo, yo = load_image(f'{d}/{nm}_flc.fits', sci_ext=sci_ext, dq_ext=dq_ext)
    for r in recs0:
        if getattr(r, '_chip_ext', sci_ext) == sci_ext: r.x -= xo; r.y -= yo; r._x_offset = xo; r._y_offset = yo
    R[sci_ext] = res[f'SCI{sci_ext}'].data.astype(np.float64); V[sci_ext] = res[f'VAR{sci_ext}'].data.astype(np.float64); M[sci_ext] = (res[f'MASK{sci_ext}'].data != 3) | (dq if dq is not None else False)
out = {}
for tag, kw in (('w1e3_tol1e-10', dict(gauge_weight=1e3, atol=1e-10)), ('w30_tol1e-8', dict(gauge_weight=30.0, atol=1e-8)), ('w10_tol1e-7', dict(gauge_weight=10.0, atol=1e-7))):
    t0 = time.time()
    p = measure_perturbation_fm(copy.deepcopy(recs0), R, V, M, psf_cube, xs, ys, psf_scale, hw_pert=5, eps=0.02, max_stars=8000, phase_gauge=True, rng_seed=0, **kw)
    out[tag] = p
    print(f'{tag:14s}: {time.time()-t0:6.0f}s, lsqr iters {p["lsqr_iters"]}, |dP| rms {np.sqrt(np.mean(p["delta_psf"]**2))*1e4:.3f}e-4, map {np.sqrt(np.nanmean(p["map_before"]**2))*1e4:.1f}->{np.sqrt(np.nanmean(p["map_after"]**2))*1e4:.1f}, nuis ddx MAD {p["nuisance"]["ddx_mad"]*1e3:.1f} mpx', flush=True)
ref = out['w1e3_tol1e-10']['delta_psf']
for tag in ('w30_tol1e-8', 'w10_tol1e-7'):
    dd = out[tag]['delta_psf'] - ref; print(f'{tag}: rms(delta - ref) = {np.sqrt(np.mean(dd**2))*1e4:.3f}e-4  (ref rms {np.sqrt(np.mean(ref**2))*1e4:.3f}e-4)')
