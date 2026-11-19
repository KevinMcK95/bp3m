import pandas as pd, numpy as np
t = pd.read_csv('w3_planes.csv')
w = t[t.proposal_id.str.match(r'0[3-8][AB]L0[25]') | t.proposal_id.isin(['03ALP2', '06AL99', '08AL99'])].copy()
w['tgt'] = w.target_name.astype(str)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
print('W3-Wide planes', len(w), 'phi2 range', round(w.phi2.min(), 2), round(w.phi2.max(), 2), 'phi1 range', round(w.phi1.min(), 2), round(w.phi1.max(), 2))
# pointing table: target name -> centre, bands, epochs
P = w.groupby('tgt').agg(ra=('ra', 'median'), dec=('dec', 'median'), phi1=('phi1', 'median'), phi2=('phi2', 'median'),
                         bands=('band', lambda x: ''.join(sorted(set(x)))), n=('productID', 'size'), y0=('year', 'min'), y1=('year', 'max'),
                         rel=('dataRelease', 'max')).sort_values('phi2', ascending=False)
print(P.head(12).round(3).to_string())
P.round(4).to_csv('w3_pointings.csv')
top = P.index[0]
print(w[w.tgt == top].sort_values('year')[['productID', 'proposal_id', 'band', 'time_exposure', 'year', 'ra', 'dec', 'dataRelease']].to_string())
ra0, dec0 = P.loc[top, 'ra'], P.loc[top, 'dec']
sep = np.hypot((t.ra - ra0) * np.cos(np.radians(dec0)), t.dec - dec0)
n = t[(sep < 0.3) & (t.year > 2009)].copy(); n['sep'] = sep[n.index]
print(n.sort_values('year')[['productID', 'proposal_id', 'band', 'time_exposure', 'year', 'sep', 'dataRelease']].to_string())
