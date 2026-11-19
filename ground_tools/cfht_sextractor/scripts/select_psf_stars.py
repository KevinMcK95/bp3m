"""PSF iteration step (10-28 A/B): choose clean PSF stars from a pass-2 catalogue made with the pass-1 PSF (v0) and keep
only those rows (with their VIGNETs) in the pass-1 LDAC, for a second PSFEx run (v1).
Star = FLAGS 0, IMAFLAGS_ISO 0, FLAGS_WIN 0, FLAGS_MODEL 0, SNR_WIN >= 20, |SPREAD_MODEL| < max(0.003, 3 SPREADERR_MODEL)
(point-like against the v0 PSF), isolated: no other pass-2 detection within 17 px (half the 35-px VIGNET) with
FLUX_AUTO > 2 % of the star's.  Pass-1 rows matched to the stars within 1 px (XWIN).  Fewer than NMIN stars -> the
output is NOT written and the driver keeps the v0 PSF (counted in the log line 'PSFSEL ... fallback v0').
Usage: select_psf_stars.py <v0.ldac> <pass1.ldac> <out.ldac>"""
import sys, numpy as np
from astropy.io import fits
from scipy.spatial import cKDTree
NMIN = 30
v0, p1, out = sys.argv[1:4]
A = fits.open(v0)[2].data
ok = ((A['FLAGS'] == 0) & (A['IMAFLAGS_ISO'] == 0) & (A['FLAGS_WIN'] == 0) & (A['FLAGS_MODEL'] == 0) & (A['SNR_WIN'] >= 20)
      & (np.abs(A['SPREAD_MODEL']) < np.maximum(0.003, 3 * A['SPREADERR_MODEL'])))
xy = np.c_[A['XWIN_IMAGE'], A['YWIN_IMAGE']]; T = cKDTree(xy); f = A['FLUX_AUTO']
iso = np.ones(len(A), bool)
for i in np.flatnonzero(ok):
    nb = [j for j in T.query_ball_point(xy[i], 17.0) if j != i]
    iso[i] = not any(f[j] > 0.02 * f[i] for j in nb)
star = ok & iso
H = fits.open(p1); B = H[2].data
d, j = cKDTree(xy[star]).query(np.c_[B['XWIN_IMAGE'], B['YWIN_IMAGE']], distance_upper_bound=1.0) if star.sum() else (np.full(len(B), np.inf), None)
keep = np.isfinite(d)
if keep.sum() < NMIN:
    print(f'PSFSEL {v0}: {ok.sum()} point-like, {star.sum()} isolated, {keep.sum()} in pass 1 -> fallback v0'); sys.exit(0)
H[2] = fits.BinTableHDU(B[keep], header=H[2].header, name='LDAC_OBJECTS'); H.writeto(out, overwrite=True)
print(f'PSFSEL {v0}: {ok.sum()} point-like, {star.sum()} isolated, {keep.sum()} of {len(B)} pass-1 rows kept')
