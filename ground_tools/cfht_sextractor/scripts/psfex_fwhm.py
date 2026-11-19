"""Print the mean PSFEx FWHM over all CCDs in arcsec (PSF_Fields.FWHM_WCS_Mean) from a PSFEx XML file; 0.8 if unavailable."""
import sys, numpy as np
from astropy.io.votable import parse
try:
    f = float(parse(sys.argv[1]).get_table_by_id('PSF_Fields').to_table()['FWHM_WCS_Mean'][0])
    print(f'{f:.3f}' if np.isfinite(f) and f > 0 else '0.8')
except Exception:
    print('0.8')
