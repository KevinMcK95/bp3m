"""Candidate frames in the GD-1 test region phi1 in [-46, -33], |phi2| < 5.5."""
import numpy as np, pandas as pd
from gd1_common import G1; B = f'{G1}/coverage'   # $GROUND_WORK_ROOT/cfht_sextractor/gd1/coverage
d = pd.read_csv(f'{B}/gd1_wide_planes_flagged.csv')
R = d[d.phi1.between(-46, -33) & (np.abs(d.phi2) < 5.5)].copy()
R['prog'] = R.proposal_id
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)
leg = R[R.legacy]
print('legacy frames', len(leg)); print(leg.groupby('prog').agg(pi=('proposal_pi', 'first'), n=('productID', 'size'), bands=('band', lambda x: ''.join(sorted(set(x)))),
      y=('year', 'median'), texp=('time_exposure', 'median'), p1=('phi1', lambda x: f'{x.min():.1f}..{x.max():.1f}'), p2=('phi2', lambda x: f'{x.min():.1f}..{x.max():.1f}')).sort_values('n', ascending=False).to_string())
cf = R[R.cfis & R.year.between(2017, 2023)]
print('CFIS-r 2017-22 frames', len(cf))
db = R[R.proposal_id.isin(['16AC03', '15AC13'])]
print('de Boer frames', len(db), db.band.value_counts().to_dict(), 'phi2 range', db.phi2.min(), db.phi2.max())
# pointings of legacy: group by rounded centre
leg = leg.assign(key=(leg.ra_c * 4).round().astype(int).astype(str) + '_' + (leg.dec_c * 4).round().astype(int).astype(str))
P = leg.groupby('key').agg(ra=('ra_c', 'mean'), dec=('dec_c', 'mean'), phi1=('phi1', 'mean'), phi2=('phi2', 'mean'), n=('productID', 'size'),
                           progs=('prog', lambda x: ','.join(sorted(set(x)))), bands=('band', lambda x: ''.join(sorted(set(x)))),
                           texp=('time_exposure', 'max'), y=('year', 'min'))
def ncfis(r):
    s = np.hypot((cf.ra_c - r.ra) * np.cos(np.radians(r.dec)), cf.dec_c - r.dec); return int((s < 0.5).sum())
P['n_cfis_0.5deg'] = [ncfis(r) for _, r in P.iterrows()]
print(P.sort_values('phi1').round(2).to_string())
P.to_csv(f'{B}/legacy_pointings_region.csv')

# ---------------- final selection ----------------
sel = []
for key, g in leg.groupby('key'):
    for b, gb in g.groupby('band'):
        if b not in ('g', 'r', 'i'):
            continue
        gb = gb.sort_values(['time_exposure', 'year'], ascending=[False, True]).head(2)
        sel.append(gb.assign(role='legacy_' + b, pointing=key))
S = pd.concat(sel)
for key, r in P.iterrows():
    s = np.hypot((cf.ra_c - r.ra) * np.cos(np.radians(r.dec)), cf.dec_c - r.dec)
    sel.append(cf.assign(sep=s)[s < 0.6].sort_values('sep').head(3).assign(role='cfis_r', pointing=key))
    if abs(r.phi2) < 1.5:
        dg = db[db.band == 'g']
        s2 = np.hypot((dg.ra_c - r.ra) * np.cos(np.radians(r.dec)), dg.dec_c - r.dec)
        sel.append(dg.assign(sep=s2)[s2 < 0.6].sort_values('sep').head(3).assign(role='deboer_g', pointing=key))
S = pd.concat(sel).drop_duplicates('productID')
print('selected', len(S), S.role.value_counts().to_dict())
S[['productID', 'proposal_id', 'proposal_pi', 'band', 'time_exposure', 'year', 'ra_c', 'dec_c', 'phi1', 'phi2', 'role', 'pointing', 'dataRelease']].to_csv(f'{B}/selected_frames.csv', index=False)
