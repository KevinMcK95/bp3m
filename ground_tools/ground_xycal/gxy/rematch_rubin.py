#!/usr/bin/env python3
"""Rubin tables on the field's BIG Gaia table (11-06; one Gaia table per field for every survey).  full_xy/<F>/{det, img, obj}.parquet
are copied to fields/rubin/<F>/ with gaia_row / sol re-matched to gaia_big/<F>/gaia.parquet (the same per-image rule as
extract_xy: Gaia propagated in full 5D to the image epoch, nearest one-to-one within 0.25" on DP2 ra / dec = bookkeeping);
gaia.parquet = the big table.  full_xy/ is never modified (it stays the reference of test_regress_rubin.py).
Usage: rematch_rubin.py <field> ..."""
import sys, json, time, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gxy import common as CM


def run(f):
    t0 = time.time(); src = CM.FULL_XY / f; od = CM.FIELDS / 'rubin' / f; od.mkdir(parents=True, exist_ok=True)
    G = CM.field_gaia(f, big=True)
    D = pd.read_parquet(src / 'det.parquet'); I = pd.read_parquet(src / 'img.parquet'); O = pd.read_parquet(src / 'obj.parquet')
    key = pd.Series(list(zip(D.visit, D.detector))); ik = pd.factorize(key)[0]; ikey = key.drop_duplicates()
    pos = {k: i for i, k in enumerate(zip(I.visit, I.detector))}; order = np.array([pos[k] for k in ikey.values])
    xyz = np.c_[I.earth_x, I.earth_y, I.earth_z]
    old = D.gaia_row.values.copy(); D['gaia_row'] = CM.match_gaia(G, D.ra.values, D.dec.values, ik, I.mjd.values[order], xyz[order])
    D['sol'] = np.where(D.gaia_row >= 0, G.sol.values[np.clip(D.gaia_row, 0, None)], 0)
    D.to_parquet(od / 'det.parquet', index=False); I.to_parquet(od / 'img.parquet', index=False); O.to_parquet(od / 'obj.parquet', index=False)
    G.to_parquet(od / 'gaia.parquet', index=False)
    Gr = pd.read_parquet(src / 'gaia.parquet', columns=['source_id']).source_id.values
    s_old = np.where(old >= 0, Gr[np.clip(old, 0, None)], -1); s_new = np.where(D.gaia_row.values >= 0, G.source_id.values[np.clip(D.gaia_row.values, 0, None)], -1)
    both = (s_old >= 0) & (s_new >= 0)
    meta = dict(survey='rubin', field=f, created=time.strftime('%F %T'), n=len(D), n_gaia_old=int((old >= 0).sum()), n_gaia_new=int((s_new >= 0).sum()),
                n_same_source=int((both & (s_old == s_new)).sum()), n_changed_source=int((both & (s_old != s_new)).sum()),
                gaia='gaia_big', note='copy of full_xy with gaia_row re-matched to the big Gaia table; DP2 ra / dec only for matching')
    json.dump(meta, open(od / 'meta.json', 'w'), indent=1)
    CM.log(f'rubin {f}: Gaia matches {meta["n_gaia_old"]:,} -> {meta["n_gaia_new"]:,} (same source {meta["n_same_source"]:,}, changed {meta["n_changed_source"]:,}) '
           f'({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    for f in sys.argv[1:]: run(f)
