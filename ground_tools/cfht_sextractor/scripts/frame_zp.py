"""Print the Elixir photometric zero point for a MegaPrime 'p' frame (AB mag for counts in ADU over EXPTIME):
   ZP = PHOT_C + 2.5 log10(EXPTIME) + PHOT_K * (AIRMASS - 1)
Falls back to 30.0 (uncalibrated) when PHOT_C is missing or flagged (<= 0)."""
import sys, math
from astropy.io import fits
h = fits.getheader(sys.argv[1], 0)
c, k, t, a = h.get('PHOT_C'), h.get('PHOT_K', 0.0), h.get('EXPTIME'), h.get('AIRMASS', 1.0)
try:
    zp = float(c) + 2.5 * math.log10(float(t)) + float(k) * (float(a) - 1.0) if c and float(c) > 0 else 30.0
except (TypeError, ValueError):
    zp = 30.0
print(f'{zp:.4f}')
