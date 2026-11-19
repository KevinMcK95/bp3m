import pandas as pd, numpy as np
d = pd.read_csv('gd1_megaprime_planes.csv')
d['band'] = d.energy_bandpassName.astype(str).str.split('.').str[0]
d['year'] = 2000 + (d.time_bounds_lower - 51544.5) / 365.25
d['rel'] = pd.to_datetime(d.dataRelease.astype(str).str[:10], errors='coerce')
d['public'] = d.rel <= pd.Timestamp('2026-10-13')
d = d[np.abs(d.phi2) < 1.5]
print(len(d), d.band.value_counts().to_dict())
g = d[d.band.isin(['g', 'r', 'i'])]
s = g.groupby(['proposal_id']).agg(pi=('proposal_pi', 'first'), title=('proposal_title', lambda x: str(x.iloc[0])[:45]), n=('productID', 'size'),
    bands=('band', lambda x: ''.join(sorted(set(x)))), y0=('year', 'min'), y1=('year', 'max'), texp=('time_exposure', 'median'),
    phi1min=('phi1', 'min'), phi1max=('phi1', 'max'), frac_public=('public', 'mean')).sort_values('n', ascending=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)
print(s.round(2).to_string())
s.round(3).to_csv('gd1_programmes.csv')
