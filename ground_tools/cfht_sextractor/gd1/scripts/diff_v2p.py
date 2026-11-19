"""10-29: strips_v2p (v2 recipe + provenance + per-CCD photometric calibration) against strips_v2: same sources (mid order) in every
strip (hard stop otherwise); per column, the number of changed values; PM changes split by whether the DCR colour source is CFHT
(src 1, the expected channel: CFHT g - r now calibrated); |delta PM| / sigma percentiles.  Writes full/diff_v2p.csv, prints a summary."""
import sys, numpy as np, pandas as pd
from pathlib import Path
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
F = GD1_DIR / 'full'; rows = []; dz = []
for fa in sorted((F / 'strips_v2').glob('strip_*.parquet')):
    fb = F / 'strips_v2p' / fa.name
    if not fb.exists(): sys.exit(f'{fb.name} missing')
    a = pd.read_parquet(fa); b = pd.read_parquet(fb)
    if len(a) != len(b) or not np.array_equal(a.mid.values, b.mid.values): sys.exit(f'{fa.name}: different sources ({len(a)} vs {len(b)})')
    src1 = ((a.dcr_colour_src == 1) | (b.dcr_colour_src == 1)).values
    for c in a.columns:
        x, y = a[c].values, b[c].values
        same = np.array_equal(x, y, equal_nan=True) if a[c].dtype.kind == 'f' else a[c].equals(b[c])
        if same: continue
        ne = ~np.isclose(x, y, rtol=0, atol=0, equal_nan=True) if a[c].dtype.kind == 'f' else (a[c] != b[c]).values
        rows.append(dict(strip=fa.name, col=c, n_changed=int(ne.sum()), n_changed_src1=int((ne & src1).sum()), n=len(a)))
    ok = np.isfinite(a.pmra) & np.isfinite(b.pmra)
    dz.append(np.hypot((b.pmra - a.pmra)[ok] / np.sqrt(a.pm_cxx[ok]), (b.pmdec - a.pmdec)[ok] / np.sqrt(a.pm_cyy[ok])).values)
R = pd.DataFrame(rows); R.to_csv(F / 'diff_v2p.csv', index=False)
T = R.groupby('col')[['n_changed', 'n_changed_src1']].sum().sort_values('n_changed', ascending=False)
dz = np.concatenate(dz)
print(T.to_string()); print('|dPM|/sigma over sources with PM: ' + ', '.join(f'p{q} {np.percentile(dz, q):.3f}' for q in (50, 90, 99, 99.9)) + f'; > 1 sigma {np.mean(dz > 1):.5f}')
