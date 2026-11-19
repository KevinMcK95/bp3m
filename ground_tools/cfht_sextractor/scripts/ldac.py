"""Read a multi-CCD FITS_LDAC catalogue (one LDAC_OBJECTS table per CCD) into one pandas DataFrame.
Vector columns (MAG_APER(5) etc.) are split into MAG_APER_0..4. Adds 'ccd' (0-based extension index)."""
import numpy as np, pandas as pd
from astropy.io import fits

def read_ldac(path, columns=None):
    out = []
    with fits.open(path, memmap=False) as h:
        k = 0
        for hdu in h[1:]:
            if hdu.name != 'LDAC_OBJECTS':
                continue
            d = hdu.data
            cols = {}
            for c in d.columns.names:
                if columns is not None and c not in columns:
                    continue
                v = np.asarray(d[c])
                if v.ndim == 1:
                    cols[c] = v.astype(v.dtype.newbyteorder('=')) if v.dtype.byteorder not in ('=', '|') else v
                elif v.ndim == 2 and v.shape[1] <= 10:
                    for j in range(v.shape[1]):
                        cols[f'{c}_{j}'] = v[:, j].astype(float)
            df = pd.DataFrame(cols); df['ccd'] = k
            out.append(df); k += 1
    return pd.concat(out, ignore_index=True)

def ccd_headers(path):
    """Return the image headers stored in the LDAC_IMHEAD tables (one per CCD)."""
    hs = []
    with fits.open(path, memmap=False) as h:
        for hdu in h[1:]:
            if hdu.name == 'LDAC_IMHEAD':
                cards = hdu.data['Field Header Card'][0]
                cards = [cards] if isinstance(cards, str) else list(cards)
                txt = ''.join((c.decode() if isinstance(c, bytes) else c).ljust(80)[:80] for c in cards)
                hs.append(fits.Header.fromstring(txt))
    return hs
