"""j24 (12-11, read-only): fitted colour terms of a camera (out/<tag>.json) per filter x SCA x axis vs filter bandwidth.
coll: (c - c0) -> dx, dy [px per mag of F087-F146], column (sca * nf + fi) * 2 + axis; colg: (c - c0) * (u, v), column ((sca*nf+fi)*2+axis)*2+j.
mas = px x 110 (WFI nominal 0.11"/px).  Bandwidths: WFI filter band edges (um) as published in the Roman WFI technical documentation
(nominal, approximate; no throughput files available locally) -- width = red - blue edge, fractional = width / centre.
Writes gates/colour_slope_<tag>.csv (per filter x SCA x axis) and gates/colour_slope_<tag>_by_filter.csv; never overwrites."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
RUN = Path(__file__).resolve().parent.parent
BAND = {'F062': (0.48, 0.76), 'F087': (0.76, 0.977), 'F106': (0.927, 1.192), 'F129': (1.131, 1.454), 'F146': (0.927, 2.000),
        'F158': (1.380, 1.774), 'F184': (1.683, 2.000), 'F213': (1.950, 2.300)}
PXMAS = 110.0


def main():
    tag = sys.argv[1]; o = RUN / 'gates' / f'colour_slope_{tag}.csv'
    if o.exists(): raise SystemExit(f'{o} exists')
    c = json.load(open(RUN / 'out' / f'{tag}.json')); th = np.asarray(c['theta']); b = {n: (s, k) for n, s, k in c['blocks']}
    F = c['cfg']['filters']; nf = len(F); rows = []
    for sca in range(18):
        for fi, f in enumerate(F):
            for ax, an in ((0, 'x'), (1, 'y')):
                cl = th[b['coll'][0] + (sca * nf + fi) * 2 + ax] if 'coll' in b else np.nan
                g0 = b['colg'][0] + ((sca * nf + fi) * 2 + ax) * 2 if 'colg' in b else None
                gu, gv = (th[g0], th[g0 + 1]) if g0 is not None else (np.nan, np.nan)
                lo, hi = BAND[f]
                rows.append(dict(filt=f, det=sca + 1, axis=an, coll_mas_per_mag=cl * PXMAS, colg_u_mas_per_mag=gu * PXMAS, colg_v_mas_per_mag=gv * PXMAS,
                                 colg_amp_mas_per_mag=np.hypot(gu, gv) * PXMAS, band_lo_um=lo, band_hi_um=hi, width_um=hi - lo, frac_width=(hi - lo) / ((hi + lo) / 2)))
    T = pd.DataFrame(rows); T.to_csv(o, index=False)
    S = T.groupby('filt').agg(width_um=('width_um', 'first'), frac_width=('frac_width', 'first'),
                              coll_rms=('coll_mas_per_mag', lambda v: float(np.sqrt(np.mean(v ** 2)))),
                              coll_maxabs=('coll_mas_per_mag', lambda v: float(np.max(np.abs(v)))),
                              colg_rms=('colg_amp_mas_per_mag', lambda v: float(np.sqrt(np.mean(v ** 2)))),
                              colg_maxabs=('colg_amp_mas_per_mag', 'max')).sort_values('width_um')
    S['total_rms'] = np.sqrt(S.coll_rms ** 2 + S.colg_rms ** 2)
    S.round(4).to_csv(RUN / 'gates' / f'colour_slope_{tag}_by_filter.csv')
    print(f'{tag}: colour terms [mas per mag of F087-F146] per filter (over 18 SCAs x 2 axes; coll zero-sum over SCAs):')
    print(S.round(3).to_string())
    print('Spearman rank corr (width_um vs total_rms):', round(float(S[['width_um', 'total_rms']].corr(method='spearman').iloc[0, 1]), 3))


if __name__ == '__main__':
    main()
