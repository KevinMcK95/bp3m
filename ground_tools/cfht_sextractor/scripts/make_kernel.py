"""Seeing-matched detection kernel (10-28 A/B): Gaussian with FWHM = this CCD's PSFEx FWHM in pixels (PSF_Fields.FWHM_Mean
of the XML), size 2*ceil(FWHM)+1 (gauss_3.0_7x7 convention), normalised.  Usage: make_kernel.py <psfex.xml> <out.conv>"""
import sys, numpy as np
from astropy.io.votable import parse
fw = float(parse(sys.argv[1]).get_table_by_id('PSF_Fields').to_table()['FWHM_Mean'][0])
if not (np.isfinite(fw) and fw > 0): raise SystemExit(f'make_kernel: no FWHM in {sys.argv[1]}')
n = 2 * int(np.ceil(fw)) + 1; s = fw / 2.3548; r = np.arange(n) - n // 2; k = np.exp(-(r[:, None] ** 2 + r[None, :] ** 2) / (2 * s * s))
with open(sys.argv[2], 'w') as o:
    o.write(f'CONV NORM\n# {n}x{n} Gaussian, FWHM = {fw:.2f} pixels (PSFEx)\n')
    for row in k / k.max(): o.write(' '.join(f'{v:.6f}' for v in row) + '\n')
print(f'KERNEL fwhm={fw:.2f}px size={n}')
