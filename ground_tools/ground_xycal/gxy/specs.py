"""Per-telescope numbers (DESIGN.md section 3): the ONLY survey-specific inputs of stage A / B besides the adapters' tables."""
import numpy as np
from .common import FIELDS, FULL_XY


def _mono(u, v, k):
    return np.stack([u ** (i - j) * v ** j for i in range(k + 1) for j in range(i + 1)], 1)


def inst_2d(u, v, k):
    """full 2D polynomial of order k (columns [1, u, v, ...]: the seed / Jacobian code needs the first three = mono(1))."""
    return _mono(u, v, k)


def inst_col(u, v, k):
    """drift scan (SDSS): order-k polynomial in the column coordinate u + linear in the scan coordinate v (TDI averages static
    distortion along the scan); columns [1, u, v, u^2, ..., u^k]."""
    return np.stack([np.ones_like(u), u, v] + [u ** p for p in range(2, k + 1)], 1)


def era_none(D):
    return np.zeros(len(D), np.int64)


def era_rubin(D):
    """runs split at 2025-08 (DP2 visit ids encode YYYYMMDD in visit // 1e5 -> visit // 1e7 = YYYYMM; as p2b_pool RUN_SPLIT)."""
    return (D.visit.values // 10_000_000 >= 202508).astype(np.int64)


SPECS = {
    'rubin': dict(root=FULL_XY, site=(-30.2446, -70.7494), norm=2000.0, U0=6.3e6, inst=inst_2d, era=era_rubin, srv='dp2'),
    # 11-06: Rubin on the big per-field Gaia table (rematch_rubin.py); 'rubin' (full_xy) stays the regression reference
    'rubin_g': dict(root=FIELDS / 'rubin', site=(-30.2446, -70.7494), norm=2000.0, U0=6.3e6, inst=inst_2d, era=era_rubin, srv='dp2'),
    'ps1': dict(root=FIELDS / 'ps1', site=(20.7083, -156.2571), norm=2423.0, U0=5.8e6, inst=inst_2d, era=era_none, srv='ps1', min_train_visit=10,
                stageA_max_det=3_000_000),   # 11-10: Gran_2 stage A OOM (7.6M calibrator detections); see stage_a.run
}
# 11-10 CFHT MegaCam (adapt_megacam.py): 2112 x 4644 px CCDs (raw incl. overscan) -> each axis by half its size ('half', as SDSS);
# U0 = the 1 x 1 deg mosaic's half-diagonal (0.72 deg); site Maunakea (CFHT).  Bands = filter incl. generation (r.MP9601 / r.MP9602).
SPECS['megacam'] = dict(root=FIELDS / 'megacam', site=(19.8253, -155.4689), norm=1024.0, norm_axes='half', U0=2.6e6, inst=inst_2d, era=era_none,
                        srv='megacam', min_train_visit=10, stageA_max_det=3_000_000)
# SDSS drift scan: one spec per pseudo-exposure length K (fields per visit; adapt_sdss.py GXY_SDSS_K) -- K is a model choice tested by CV
# (11-06 Aquarius II, K = 8: per-VD affine worse than SDSS's own per-field astrometry + affine, 59 vs 38 mas along z)
for _k in (1, 2, 4, 8):
    SPECS[f'sdss_k{_k}'] = dict(root=FIELDS / f'sdss_k{_k}', site=(32.7803, -105.8203), norm=1024.0, norm_axes='half', U0=4.5e6, inst=inst_col, era=era_none, srv='sdss', K=_k, min_train_visit=10)
