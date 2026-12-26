"""j20 (12-11, user-approved bright-end safety cut): per filter, the magnitude bright cut = (SATURATED-flag onset) + 0.3 mag.
Onset per filter x SCA: the magnitude at which the fraction of PSF-fitted point sources carrying the SATURATED DQ bit (image_flags & 2)
first reaches 50 % going from faint to bright (0.1-mag bins, >= 10 sources per bin); per filter the cut uses the FAINTEST onset over the
18 SCAs (conservative: every SCA is below its onset by >= 0.3 mag) + 0.3, rounded to 0.1 mag.  Reference values approved by the user:
F146 18.3, F087 17.3 (from the M13 L satdiag); this script derives all 8 filters the same way from LMC Qv CAL catalogues (2 visits per
filter, all SCAs; flag statistics only, no astrometry) and from M13 L CAL (6 filters), and reports both.  Read-only; never overwrites.
Outputs: gates/bright_cut_1211.csv (per filter x SCA onsets) and gates/bright_cut_1211.json (adopted cuts)."""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, '/home/jupyter-kmckinnon/data_bootes/bp3m/roman/scripts')
from roman_provenance import check_catalog
RUN = Path(__file__).resolve().parent.parent
CALD = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/roman/cal')
SRC = {'Qv': CALD / 'LMC_Q_astrom' / 'mastDownload' / 'Roman', 'L': CALD / 'M13_L' / 'mastDownload' / 'Roman'}
COLS = ['psf_flux', 'image_flags', 'psf_flags', 'is_extended', 'x_psf']


def onset50(m, sat):
    e = np.arange(13.0, 23.0, 0.1); i = np.digitize(m, e) - 1
    for k in range(len(e) - 2, -1, -1):              # faint -> bright
        s = i == k
        if s.sum() >= 10 and sat[s].mean() >= 0.5:
            return float(e[k] + 0.05)
    return np.nan


def main():
    out = RUN / 'gates' / 'bright_cut_1211.csv'
    if out.exists(): raise SystemExit(f'{out} exists')
    rows = []
    for S in ('Qv', 'L'):
        E = pd.read_parquet(RUN / 'match' / f'{S}_exp.parquet'); E = E[E.role == 'CAL']
        X = pd.read_parquet(RUN / 'match' / f'{S}_rows.parquet', columns=['dataset', 'expkey']).drop_duplicates('dataset')
        X = X[X.expkey.isin(E.expkey)]; X['filt'] = X.expkey.map(E.set_index('expkey').filt); X['visit'] = X.expkey.map(E.set_index('expkey').visit_id)
        for f, h in X.groupby('filt'):
            vis = sorted(h.visit.unique())[:2]
            for ds in h[h.visit.isin(vis)].dataset:
                p = SRC[S] / ds / f'{ds}_cat.parquet'; check_catalog(str(p))
                R = pd.read_parquet(p, columns=COLS)
                R = R[(R.psf_flux > 0) & np.isfinite(R.x_psf) & (R.psf_flags == 0) & ~R.is_extended.astype(bool)]
                rows.append(pd.DataFrame(dict(set=S, filt=f, det=int(ds.split('_wfi')[1][:2]), mag=-2.5 * np.log10(R.psf_flux.to_numpy()) + 31.4,
                                              sat=(R.image_flags.to_numpy().astype(np.int64) & 2) > 0)))
            print(time.strftime('%H:%M:%S'), S, f, 'read', flush=True)
    A = pd.concat(rows, ignore_index=True)
    O = A.groupby(['set', 'filt', 'det']).apply(lambda q: onset50(q.mag.to_numpy(), q.sat.to_numpy())).rename('onset50').reset_index()
    O.to_csv(out, index=False)
    cut = {}
    for (S, f), q in O.groupby(['set', 'filt']):
        cut.setdefault(f, {})[S] = dict(faintest_onset=float(np.nanmax(q.onset50)), median_onset=float(np.nanmedian(q.onset50)),
                                        n_sca=int(q.onset50.notna().sum()), cut=float(np.round(np.nanmax(q.onset50) + 0.3, 1)))
    adopted = {}
    for f, d in cut.items():
        adopted[f] = {'F146': 18.3, 'F087': 17.3}.get(f, max(v['cut'] for v in d.values()))
    json.dump(dict(rule='cut = faintest per-SCA 50%-SATURATED onset + 0.3 mag (rounded 0.1); F146 18.3 and F087 17.3 as approved; others derived',
                   per_set=cut, adopted=adopted), open(RUN / 'gates' / 'bright_cut_1211.json', 'w'), indent=1)
    print(json.dumps(dict(per_set=cut, adopted=adopted), indent=1))


if __name__ == '__main__':
    main()
