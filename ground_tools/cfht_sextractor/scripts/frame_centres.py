"""Print '<group> <expnum> <ra> <dec> <filter> <exptime> <mjd>' for every downloaded frame (primary header RA_DEG/DEC_DEG)."""
import glob, os
from astropy.io import fits
for f in sorted(glob.glob('data/*/*.fits.fz')):
    h = fits.getheader(f, 0)
    print(os.path.basename(os.path.dirname(f)), os.path.basename(f).split('.')[0], h.get('RA_DEG'), h.get('DEC_DEG'),
          h.get('FILTER'), h.get('EXPTIME'), h.get('MJD-OBS'))
