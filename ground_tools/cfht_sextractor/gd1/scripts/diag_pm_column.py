"""Diagnostic (10-27, §6ah): is the faint excess at phi1 ~ -40 in the select_final map a PM systematic of one CFHT column?
Per 0.5-deg phi1 bin, field point sources away from the stream (0.5 < |dphi2| < 3) with sigma_mu < 2.5: median dmu (best single PM
minus the observed track), fraction inside the PWB18 track box (tbox, PM only) and inside the control region (|dmu| > 5),
median CFHT baseline and sigma, split bright / faint.  Runs the gd1_full_splithalf.py preamble (no passes)."""
import os, sys, numpy as np, pandas as pd, glob
from pathlib import Path
src = open(Path(__file__).parent / 'gd1_full_splithalf.py').read(); src = src[:src.index('# ---------- pass 1')]
sys.argv = [str(Path(__file__).parent / 'gd1_full_splithalf.py')]; __file__ = sys.argv[0]; exec(src)
rows = []
for f in sorted(glob.glob(str(O / 'strips/strip_*.parquet'))):
    d = prep(f); d = d[d.phi1.between(-50, -30) & (np.abs(d.d2) > 0.5) & (np.abs(d.d2) < 3) & (d.sig < SIGMAX)]
    if not len(d): continue
    d['p1b'] = np.floor(d.phi1 / 0.5) * 0.5; d['faint'] = d.rr >= 21; d['usec'] = d.gaia_id.isna() | (d.sig > 0)   # placeholder column
    d['inbox'] = (np.abs(d.dmu1) < HW_PM[0]) & (np.abs(d.dmu2) < HW_PM[1]); d['ctl'] = (np.abs(d.dmu1) > CTRL_DMU) | (np.abs(d.dmu2) > CTRL_DMU)
    rows.append(d[['p1b', 'faint', 'dmu1', 'dmu2', 'inbox', 'ctl', 'span', 'sig', 'd2']])
D = pd.concat(rows, ignore_index=True)
T = D.groupby(['faint', 'p1b']).agg(n=('dmu1', 'size'), med_dmu1=('dmu1', 'median'), med_dmu2=('dmu2', 'median'), f_box=('inbox', 'mean'),
                                     n_box=('inbox', 'sum'), n_ctl=('ctl', 'sum'), span=('span', 'median'), sig=('sig', 'median')).reset_index()
T['box_per_ctl'] = T.n_box / T.n_ctl.clip(1)
T.to_csv(O / 'select_final' / 'diag_pm_column.csv', index=False); pd.set_option('display.width', 200); pd.set_option('display.max_rows', 200)
print(T.round(3).to_string(index=False))
