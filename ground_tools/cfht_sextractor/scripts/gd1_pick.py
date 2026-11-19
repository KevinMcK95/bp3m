import pandas as pd, numpy as np
d = pd.read_csv('gd1_megaprime_planes.csv')
d['band'] = d.energy_bandpassName.astype(str).str.split('.').str[0]
d['year'] = 2000 + (d.time_bounds_lower - 51544.5) / 365.25
w = d[d.proposal_id == '06BO04']
print(w[['productID','band','time_exposure','year','ra_c','dec_c','phi1','phi2','target_name']].to_string())
ra0, dec0 = w.ra_c.median(), w.dec_c.median()
sep = np.hypot((d.ra_c - ra0) * np.cos(np.radians(dec0)), d.dec_c - dec0)
n = d[(sep < 0.35) & d.band.isin(['g', 'r', 'i'])].copy(); n['sep'] = sep[n.index]
print(n.sort_values('year')[['productID','proposal_id','band','time_exposure','year','ra_c','dec_c','sep','dataRelease']].to_string())
