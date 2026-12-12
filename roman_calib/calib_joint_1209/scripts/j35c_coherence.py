"""j35c (12-12, read-only; was run inline, saved as a file 12-12): is the faint-only offset coherent across SCAs within one exposure?
per set x filter: correlation over exposures of d (faint - bright image mean, gates/faintoff_1212_img.csv from j35) between SCA pairs, per axis
and cross-axis; summary = median |corr| of SCA pairs vs a shuffled-exposure null (rng seed 3).
usage: j35c_coherence.py [suffix]  -> gates/faintoff_1212_coherence<suffix>.csv (never overwrites)"""
import sys
from pathlib import Path
import pandas as pd, numpy as np
RUN = Path(__file__).resolve().parent.parent; suf = sys.argv[1] if len(sys.argv) > 1 else ''
oc = RUN / 'gates' / f'faintoff_1212_coherence{suf}.csv'
if oc.exists(): raise SystemExit(f'{oc} exists')
I = pd.read_csv(RUN / 'gates' / 'faintoff_1212_img.csv')
I['expo_id'] = I.dataset.str.replace(r'_wfi\d\d', '', regex=True)
rng = np.random.default_rng(3); out = []
for (S, f), h in I.groupby(['set', 'filt']):
    for a, b in (('d_x', 'd_x'), ('d_y', 'd_y'), ('d_x', 'd_y')):
        Pa = h.pivot_table(index='expo_id', columns='det', values=a); Pb = h.pivot_table(index='expo_id', columns='det', values=b)
        if len(Pa) < 8: continue
        def offd(Pa, Pb):
            vals = []
            for i in Pa.columns:
                for j in Pb.columns:
                    if i >= j and a == b: continue
                    if i == j: continue
                    m = Pa[i].notna() & Pb[j].notna()
                    if m.sum() >= 8: vals.append(np.corrcoef(Pa[i][m], Pb[j][m])[0, 1])
            return np.array(vals)
        v = offd(Pa, Pb); Pn = Pb.copy(); Pn = Pn.apply(lambda c: pd.Series(rng.permutation(c.values), index=c.index)); vn = offd(Pa, Pn)
        out.append(dict(set=S, filt=f, pair=f'{a}|{b}', n_exp=len(Pa), med_corr=np.median(v), med_abs=np.median(np.abs(v)), null_med_abs=np.median(np.abs(vn)), frac_pos=np.mean(v > 0)))
O = pd.DataFrame(out); pd.set_option('display.width', 200); print(O.round(3).to_string())
O.to_csv(oc, index=False)
