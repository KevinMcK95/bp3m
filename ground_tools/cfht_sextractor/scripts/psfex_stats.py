"""One-line PSFEx quality summary from an XML (10-28 A/B): stars loaded/accepted, chi2, residuals, FWHM (px), ellipticity,
asymmetry.  Usage: psfex_stats.py <psfex.xml> <label>"""
import sys
from astropy.io.votable import parse
t = parse(sys.argv[1]).get_table_by_id('PSF_Fields').to_table()
g = lambda c: float(t[c][0])
print(f"PSFSTAT {sys.argv[2]} loaded={g('NStars_Loaded_Total'):.0f} accepted={g('NStars_Accepted_Total'):.0f} chi2={g('Chi2_Mean'):.3f} "
      f"resid={g('Residuals_Mean'):.4f} fwhm_px={g('FWHM_Mean'):.3f} ellip={g('Ellipticity_Mean'):.4f} asym={g('Asymmetry_Mean'):.4f}")
