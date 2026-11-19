#!/usr/bin/env python3
"""11-02 detection completeness of the template parent (gd1_faint_track_inject.py): the strips are CFHT detections (99.7-99.9 % of
point sources have a CFHT r), so in shallow CFHT coverage faint stars are missing from the parent itself and S_template alone
overestimates the selection probability of a TRUE member.  D(cell, mb) = N(LS DR10 type-PSF objects that are footprint point
sources of the build with an LS-PSF match) / N(LS DR10 type-PSF objects), both binned in LS r0 (22.5 - 2.5 log10(flux_r /
mw_transmission_r), flux_r S/N >= 5) and 0.05-deg GD-1 cells.  S_total = D x S_template (arm script).
Inputs external/ls_dr10/tile_*.parquet (every fetched tile; tiles.csv count must match), diag stars/ + strips_v3ps1 (ls_type).
Output full/diag_faint_track_1102/ls_detection.parquet (cell1, cell2, mb, n_ls, n_parent)."""
import sys, glob, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import gd1_faint_track_lib as L
G = L.G; D = L.DIAG; CELL = 0.05
tiles = sorted(glob.glob(str(G['G'] / 'external/ls_dr10/tile_*.parquet'))); nt = len(pd.read_csv(G['G'] / 'external/ls_dr10/tiles.csv'))
if len(tiles) != nt: raise RuntimeError(f'LS DR10 tiles {len(tiles)} on disk vs {nt} in tiles.csv')
FPK = np.fromiter((int(a) * 100000 + int(b) for a, b in L.FP), np.int64)
A = []
for k, f in enumerate(tiles):
    t = pd.read_parquet(f, columns=['ra', 'dec', 'type', 'flux_r', 'flux_ivar_r', 'mw_transmission_r'])
    t = t[(t.type == 'PSF') & (t.flux_r > 0) & (t.flux_r * np.sqrt(t.flux_ivar_r.clip(0)) >= 5)]
    if not len(t): continue
    r0 = 22.5 - 2.5 * np.log10(t.flux_r.values / t.mw_transmission_r.values); p1, p2 = L.G['to_gd1'](t.ra.values, t.dec.values)
    c1 = np.floor(p1 / CELL).astype(np.int64); c2 = np.floor(p2 / CELL).astype(np.int64)
    m = (r0 >= 16) & (r0 < 23) & np.isin(c1 * 100000 + c2, FPK)
    if m.any(): A.append(pd.DataFrame(dict(cell1=c1[m], cell2=c2[m], mb=L.mbin(r0[m]))).groupby(['cell1', 'cell2', 'mb']).size())
    if k % 300 == 0: print(f'LS tile {k + 1}/{len(tiles)}', flush=True)
NLS = pd.concat(A).groupby(level=[0, 1, 2]).sum().rename('n_ls')
P = []
for f in sorted(glob.glob(str(D / 'stars/strip_*.parquet'))):
    s = pd.read_parquet(f, columns=['ra', 'dec', 'cell1', 'cell2', 'ls_r0'])
    if not len(s): continue
    s = s[L.in_fp(s.cell1.values, s.cell2.values) & (s.ls_r0 >= 16) & (s.ls_r0 < 23)]
    lt = pd.read_parquet(G['O'] / L.STRIPS / Path(f).name, columns=['ra', 'dec', 'ls_type'])
    s = s.merge(lt, on=['ra', 'dec'], how='left', validate='many_to_one'); s = s[s.ls_type == 'PSF']
    P.append(s.assign(mb=L.mbin(s.ls_r0.values)).groupby(['cell1', 'cell2', 'mb']).size())
NP = pd.concat(P).groupby(level=[0, 1, 2]).sum().rename('n_parent')
T = pd.concat([NLS, NP], axis=1).fillna(0).reset_index(); T.columns = ['cell1', 'cell2', 'mb', 'n_ls', 'n_parent']
T.to_parquet(D / 'ls_detection.parquet', index=False)
g = T.groupby('mb')[['n_ls', 'n_parent']].sum(); g['D'] = g.n_parent / g.n_ls; print(g.to_string())
print('note: the stars tables hold |dphi2| < 3 only, LS counts are restricted to the same footprint cells; cells at the band edge are partial in both', flush=True)
