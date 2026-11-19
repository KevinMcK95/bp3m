#!/usr/bin/env python3
"""MegaCam frames for the DP2 fields (11-06; user: "download and process the MegaCam in the DP2 fields").
From science_census/oc_megacam_1105/megaprime_planes.parquet (CADC CFHT MegaPrime planes): single Elixir exposures (productID 'p'),
public now (dataRelease <= today), exposure >= 30 s, frame footprint (centre +- 0.5 deg) overlapping the field's region = the big
Gaia box of ground_xycal/gxy/gaia_big.box (Rubin box + PS1 / SDSS tiles; RA-coordinate widths).
Each frame once (a frame on several fields lists them all; stored under its first field in priority order); frames already on disk
anywhere under cfht_sextractor/*/data* are skipped (COSMOS: the 888-frame validation subset already downloaded is kept as the COSMOS
set -- its other 2.7k frames are NOT added here, see note in the output).
Priority: broad bands (u g r i z gri) before narrow (CaHK, Ha, OIII, ...); within, pilot fields, then OCs, then the rest; oldest
first within a field (longest baselines first).
Outputs dp2_megacam_frames.csv, dp2_dl_order.txt ("<field> <productID>" per line, for scripts/download_cadc2.sh)."""
import sys, glob, json, time, numpy as np, pandas as pd
from pathlib import Path
from gt_paths import data_root, work_root
H = work_root('cfht_sextractor', 'dp2'); H.mkdir(parents=True, exist_ok=True); C = H.parent      # outputs (was the script dir in kmckinnon's cfht_sextractor/dp2)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'ground_xycal'))   # ground_tools/ground_xycal (gxy)
from gxy import gaia_big as GB, common as CM
PILOT = ['Virgo_III', 'NGC_6981', 'Aquarius_II', 'Aquarius_IV', 'NGC_7099', 'NGC_6121', 'Rubin_GC1', 'COSMOS_field']
BROAD = {'u', 'g', 'r', 'i', 'z', 'gri'}


def main():
    P = pd.read_parquet(data_root('science_census/oc_megacam_1105/megaprime_planes.parquet'))   # read-only input
    now = pd.Timestamp(time.strftime('%Y-%m-%d'))
    P = P[P.productID.str.endswith('p') & (P.time_exposure >= 30) & np.isfinite(P.ra_c) & np.isfinite(P.dec_c)
          & (pd.to_datetime(P.dataRelease, errors='coerce') <= now)].reset_index(drop=True)
    have = {Path(p).name.split('.')[0] for p in glob.glob(str(C / '*' / 'data*' / '**' / '*.fits*'), recursive=True) if not p.endswith('.part')}
    fields = sorted(Path(q).parent.name for q in glob.glob(str(CM.FULL_DET / '*' / 'query.json')))
    pri = lambda f: (0, PILOT.index(f)) if f in PILOT else (1, f) if f.startswith('OC_') else (2, f)
    rows = []
    for f in sorted(fields, key=pri):
        try: ra0, de0, w, h = GB.box(f)
        except SystemExit: continue
        dra = np.abs((P.ra_c.values - ra0 + 180) % 360 - 180); cpol = np.cos(np.radians(np.minimum(np.abs(de0) + h / 2 + 0.5, 89)))
        m = (dra < w / 2 + 0.5 / cpol) & (np.abs(P.dec_c.values - de0) < h / 2 + 0.5)
        for i in np.where(m)[0]: rows.append(dict(field=f, i=i))
    R = pd.DataFrame(rows); n_pairs = len(R)
    allf = R.groupby('i').field.agg(lambda s: ';'.join(s)); first = R.drop_duplicates('i').set_index('i').field
    S = P.loc[first.index].copy(); S['field'] = first.values; S['fields'] = allf.reindex(first.index).values
    S['broad'] = S.band.isin(BROAD); S['on_disk'] = S.productID.isin(have)
    cos_extra = (S.field == 'COSMOS_field') & ~S.on_disk
    S['selected'] = ~S.on_disk & ~cos_extra
    S['pri'] = [pri(f) for f in S.field]; S = S.sort_values(['broad', 'pri', 'year'], ascending=[False, True, True])
    S.drop(columns=['pri', 'position_bounds'], errors='ignore').to_csv(H / 'dp2_megacam_frames.csv', index=False)
    D = S[S.selected]
    with open(H / 'dp2_dl_order.txt', 'w') as fh:
        for r in D.itertuples(): fh.write(f'{r.field} {r.productID}\n')
    print(f'{n_pairs:,} (field, frame) pairs -> {len(S):,} distinct frames; on disk {int(S.on_disk.sum()):,}; COSMOS frames beyond the 888 subset not added '
          f'{int(cos_extra.sum()):,}; to download {len(D):,} ({int(D.broad.sum()):,} broad-band); est. {len(D) * 0.35:.0f} GB')
    g = D.groupby('field').agg(n=('productID', 'size'), broad=('broad', 'sum'), y0=('year', 'min'), y1=('year', 'max'), bands=('band', lambda s: ''.join(sorted(set(map(str, s))))))
    pd.set_option('display.width', 200); print(g.sort_values('n', ascending=False).head(40).to_string())


if __name__ == '__main__':
    main()
