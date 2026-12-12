"""jw4 (12-12, v3_1211d pass 3): per-row variances of a jerr_v4 error model (schema /6) for the jprep row table X (needs dataset, det, mag,
x_err, y_err): row class from is_gaia + colour, m_read1 = AB mag + per-catalogue first-read offset from the catalogue metadata
(roman_provenance.check_catalog first; same formula as j34a, verified there against catalogue-flux m_read1 to < 1e-5 mag).
Option B (user 12-12): the solve weights are diag(V) with V the TOTAL per-row variance (kernel zero lag inside the floor)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, '/home/jupyter-kmckinnon/data_bootes/bp3m/roman/scripts')
import jerr_v4
from roman_provenance import check_catalog

CAL = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/roman/cal')
CATDIR = {'L': 'M13_L', 'M': 'LMC_M_timeseries', 'Qv': 'LMC_Q_astrom', 'Q': 'LMC_Q_astrom', 'P': 'stdstars_P'}
_OFF = {}


def read1_offset(set_, ds):
    k = (set_, ds)
    if k not in _OFF:
        import pyarrow.parquet as pq
        p = CAL / CATDIR[set_] / 'mastDownload' / 'Roman' / ds / f'{ds}_cat.parquet'; check_catalog(p)
        md = {a.decode(): b.decode() for a, b in pq.ParquetFile(p).schema_arrow.metadata.items() if a.startswith(b'roman.meta.')}
        r0 = [int(v) for kk, v in md.items() if kk.startswith('roman.meta.exposure.read_pattern.0.')]
        if not r0: raise SystemExit(f'{p}: no read_pattern (no fallback)')
        conv, pixar, tf = float(md['roman.meta.photometry.conversion_megajanskys']), float(md['roman.meta.photometry.pixel_area']), float(md['roman.meta.exposure.frame_time'])
        _OFF[k] = -31.4 - 2.5 * np.log10(1e-9 * tf * max(r0) / (conv * 1e6 * pixar))
    return _OFF[k]


def m_read1(X):
    off = {k: read1_offset(*k) for k in set(zip(X.set.to_numpy(), X.dataset.to_numpy()))}
    return X.mag.to_numpy(float) + np.array([off[k] for k in zip(X.set.to_numpy(), X.dataset.to_numpy())])


def var_rows(em, X, filt, col, is_gaia):
    """(n, 2) total per-axis variance [px^2] for the rows of X."""
    rc = jerr_v4.cls_of(is_gaia, col)
    return jerr_v4.var_pix(em, X.det.to_numpy(), filt, rc, X.mag.to_numpy(), m_read1(X), X.x_err.to_numpy(), X.y_err.to_numpy())
