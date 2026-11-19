"""Prepare one Elixir-processed MegaPrime 'p' MEF for SExtractor, one CCD at a time.

For every image extension (CCD) k = 1..N writes three single-HDU FITS files in <outdir>:
  <expnum>_<kk>.sci.fits   science pixels, float32 (non-finite -> 0); header = primary + extension cards
  <expnum>_<kk>.wht.fits   relative weight, uint8: 1 good, 0 bad (non-finite, exactly 0, outside DATASEC,
                           or < median - 10 sigma: dead columns / traps)
  <expnum>_<kk>.flg.fits   int16 flag map, OR-ed into IMAFLAGS_ISO:
        1 = saturated pixel (>= 0.98 x SATURATE from that extension's header)
        2 = within 3 px of a saturated pixel, or in its bleed column (+-40 px along y)
        4 = bad pixel (weight 0)
        8 = within 8 px of the DATASEC boundary
Prints one line per CCD ("<kk> <path-prefix>") so the driver can loop over CCDs.
Usage: python -I prep_frame.py <frame.fits[.fz]> <outdir> [nproc]
"""
import sys, os, numpy as np
from multiprocessing import Pool
from astropy.io import fits
from scipy import ndimage

DROP = ('XTENSION', 'SIMPLE', 'EXTEND', 'NEXTEND', 'ZIMAGE', 'ZBITPIX', 'ZNAXIS', 'ZNAXIS1', 'ZNAXIS2', 'ZTILE1', 'ZTILE2',
        'ZCMPTYPE', 'ZQUANTIZ', 'ZDITHER0', 'ZSIMPLE', 'ZEXTEND', 'ZPCOUNT', 'ZGCOUNT', 'ZTENSION', 'BZERO', 'BSCALE',
        'BITPIX', 'NAXIS', 'NAXIS1', 'NAXIS2', 'PCOUNT', 'GCOUNT', 'CHECKSUM', 'DATASUM', 'ZHECKSUM', 'ZDATASUM')

def one(args):
    src, k, out, base = args
    with fits.open(src, memmap=False) as h:
        ph, ext = h[0].header, h[k]
        hd = fits.Header()
        for c in ph.cards:                      # primary cards first (EXPTIME, AIRMASS, PHOT_C, MJD-OBS, ...)
            if c.keyword not in DROP and c.keyword not in ('COMMENT', 'HISTORY', ''):
                hd[c.keyword] = (c.value, c.comment)
        for c in ext.header.cards:              # extension cards override (GAIN, SATURATE, WCS, DATASEC, ...)
            if c.keyword not in DROP and c.keyword not in ('COMMENT', 'HISTORY', ''):
                hd[c.keyword] = (c.value, c.comment)
        d = np.asarray(ext.data, dtype=np.float32)
    good = np.isfinite(d)
    d = np.where(good, d, 0).astype(np.float32)
    bad = (~good) | (d == 0)
    insec = np.ones_like(bad)
    ds = hd.get('DATASEC')
    if ds:
        (x1, x2), (y1, y2) = [tuple(int(v) for v in r.split(':')) for r in ds.strip('[]').split(',')]
        insec[:] = False; insec[y1 - 1:y2, x1 - 1:x2] = True
        bad |= ~insec
    s = d[~bad][::37]
    med = np.median(s); mad = 1.4826 * np.median(np.abs(s - med))
    bad |= d < med - 10 * mad
    sat_level = float(hd.get('SATURATE', 65535.0))
    sat = d >= 0.98 * sat_level
    near = ndimage.binary_dilation(sat, iterations=3)
    bleed = ndimage.binary_dilation(sat, structure=np.ones((81, 1), bool))
    edge = insec & ~ndimage.binary_erosion(insec, iterations=8, border_value=0)
    f = (sat * 1 | ((near | bleed) & ~sat) * 2 | bad * 4 | edge * 8).astype(np.int16)
    hd['PREP_SAT'] = (0.98 * sat_level, 'flag bit 1 threshold (0.98 x SATURATE)')
    hd['PREP_NBD'] = (int(bad.sum()), 'pixels with weight 0')
    hd['CCDEXT'] = (k, 'extension index in the original MEF')
    p = os.path.join(out, f'{base}_{k:02d}')
    fits.PrimaryHDU(d, hd).writeto(p + '.sci.fits', overwrite=True)
    fits.PrimaryHDU((~bad).astype(np.uint8), hd).writeto(p + '.wht.fits', overwrite=True)
    fits.PrimaryHDU(f, hd).writeto(p + '.flg.fits', overwrite=True)
    return k, p

if __name__ == '__main__':
    src, out = sys.argv[1], sys.argv[2]
    nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    os.makedirs(out, exist_ok=True)
    base = os.path.basename(src).split('.')[0]
    with fits.open(src, memmap=False) as h:
        ks = [k for k in range(1, len(h)) if h[k].header.get('NAXIS', 0) == 2 or h[k].header.get('ZNAXIS', 0) == 2]
    with Pool(nproc) as pool:
        for k, p in pool.imap(one, [(src, k, out, base) for k in ks]):
            print(f'{k:02d} {p}', flush=True)
