"""Diagnostic (10-27): is the on-stream PM-measured source density higher than off-stream (depth / coverage), independent
of the PM selection?  Runs the gd1_full_splithalf.py preamble (no passes) on strips GD1_SMOKE (lo:hi) or all."""
import os, sys, numpy as np, pandas as pd, glob
from pathlib import Path
src = open(Path(__file__).parent / 'gd1_full_splithalf.py').read(); src = src[:src.index('# ---------- pass 1')]
sys.argv = [str(Path(__file__).parent / 'gd1_full_splithalf.py')]; __file__ = sys.argv[0]; exec(src)
strips = sorted(glob.glob(str(O / 'strips/strip_*.parquet')))
if os.environ.get('GD1_SMOKE'): lo, hi = map(int, os.environ['GD1_SMOKE'].split(':')); strips = strips[lo:hi]
rows = []
for f in strips:
    d = prep(f); d['reg'] = np.where(np.abs(d.d2) < ON, 'on', np.where((np.abs(d.d2) > OFF[0]) & (np.abs(d.d2) < OFF[1]) & ~(d.phi1.between(-36, -24) & d.d2.between(0.4, 2.0)), 'off', 'x'))
    d = d[d.reg != 'x']
    d['cl'] = np.where(d.ls_gr >= 0.7, 'red', np.where(np.isfinite(d.ls_gr), 'blue', 'nocol'))
    d['pmq'] = np.where(d.sig < SIGMAX, 'pm<2.5', np.where(d.pmra.notna() | d.sig.notna(), 'pm>=2.5', 'nopm'))
    d['inbox'] = d.pm_tbox; d['mb'] = pd.cut(d.rr, [16, 19, 20, 21, 22, 24.5]).astype(str)
    rows.append(d.groupby(['b5', 'reg', 'cl', 'pmq', 'inbox', 'mb'], observed=True).size().rename('n').reset_index())
X = pd.concat(rows).groupby(['b5', 'reg', 'cl', 'pmq', 'inbox', 'mb']).n.sum().reset_index()
X.to_csv(O / 'select_splithalf_smoke' / 'diag_depth_onoff.csv' if os.environ.get('GD1_SMOKE') else O / 'select_splithalf' / 'diag_depth_onoff.csv', index=False)
pd.set_option('display.width', 200)
for b5 in sorted(X.b5.unique()):
    s = X[X.b5 == b5]
    t = s.pivot_table(index=['cl', 'pmq', 'inbox'], columns='reg', values='n', aggfunc='sum').fillna(0); t['on/off'] = t.on / t.off
    print(f'phi1 bin {b5}'); print(t.round(3).to_string())
