"""Supplement to compare_builds_v2 (10-28): (a) DCR/calibration attribution = strips_sdss (v1 calibration + SDSS epochs, 10-27
test build) vs strips_v2 (v2 calibration + SDSS) on the test strips; (b) v2 vs v2g restricted to stars with >= 1 g astrometric
detection.  Same held-out cuts as compare_builds_v2."""
import sys, glob, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.argv = ['x']
import importlib.util as iu
src = open(Path(__file__).parent / 'compare_builds_v2.py').read().split('v1, v2 = load(')[0]; exec(src)
ts = {Path(f).name for f in glob.glob(str(O / 'strips_sdss/strip_*.parquet'))}; print('test strips', sorted(ts))
A, B = load('strips_sdss', ts), load('strips_v2', ts); J, R = pair(A, B, 'v1sdss', 'v2', 'sdss_vs_v2'); pd.set_option('display.width', 250)
print(R.round(3).to_string(index=False))
for s0, s1 in ((0.5, 3), (3, 10), (10, 25)):
    s = J[J.span_a.between(s0, s1, inclusive='left') & (J.rmag_a < 21)]
    print(f'v1+sdss vs v2 span {s0}-{s1} r<21: n={len(s)} rms {(rs(s.da_a)+rs(s.dd_a))/2:.3f} / {(rs(s.da_b)+rs(s.dd_b))/2:.3f}; pull sd {(rs(s.za_a)+rs(s.zd_a))/2:.3f} / {(rs(s.za_b)+rs(s.zd_b))/2:.3f}')
gs = {Path(f).name for f in glob.glob(str(O / 'strips_v2g/strip_*.parquet'))}
A, B = load('strips_v2', gs), load('strips_v2g', gs); J = A.join(B, how='inner', lsuffix='_a', rsuffix='_b'); J = J[J.n_det_g_astrom_b > 0]
for r0, r1 in ((15, 18), (18, 20), (20, 21), (21, 22)):
    s = J[J.rmag_a.between(r0, r1, inclusive='left')]
    if len(s) < 10: continue
    print(f'g-det stars r {r0}-{r1}: n={len(s)} rms v2 {(rs(s.da_a)+rs(s.dd_a))/2:.3f} v2g {(rs(s.da_b)+rs(s.dd_b))/2:.3f}; pull sd {(rs(s.za_a)+rs(s.zd_a))/2:.3f} / {(rs(s.za_b)+rs(s.zd_b))/2:.3f}; '
          f'sig {np.median(np.sqrt((s.pm_cxx_a+s.pm_cyy_a)/2)):.3f} / {np.median(np.sqrt((s.pm_cxx_b+s.pm_cyy_b)/2)):.3f}; median n_g {s.n_det_g_astrom_b.median():.0f}')
