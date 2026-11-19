"""MegaPrime g/r/i planes in the box RA 205-225, Dec 50-62 (CFHTLS-Wide W3 and the GD-1 track north of it), with
GD-1 (Koposov+10) coordinates of each plane centre and public status."""
import numpy as np, pandas as pd, pyvo
from gt_paths import work_root
R = np.array([[-0.4776303088, -0.1738432154, 0.8611897727], [0.510844589, -0.8524449229, 0.111245042],
              [0.7147776536, 0.4930681392, 0.4959603976]])
def to_gd1(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    v = R @ np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    return np.degrees(np.arctan2(v[1], v[0])), np.degrees(np.arcsin(v[2]))
s = pyvo.dal.TAPService('https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus')
q = """SELECT o.proposal_id, o.proposal_title, o.target_name, p.productID, p.energy_bandpassName, p.time_exposure,
 p.time_bounds_lower, p.dataRelease, p.position_bounds
 FROM caom2.Observation o JOIN caom2.Plane p ON o.obsID=p.obsID
 WHERE o.collection='CFHT' AND o.instrument_name='MegaPrime' AND p.calibrationLevel=2 AND o.intent='science'
 AND INTERSECTS(p.position_bounds, POLYGON('ICRS', 205,50, 225,50, 225,62, 205,62))=1"""
t = s.search(q, maxrec=100000).to_table().to_pandas()
for c in t.columns:
    if t[c].dtype == object:
        t[c] = t[c].apply(lambda v: v.decode() if isinstance(v, bytes) else v)
def cen(pb):
    v = np.array(str(pb).lower().replace('polygon', ' ').replace('union', ' ').replace('icrs', ' ').split(), float)
    try: v = v.reshape(-1, 2)
    except ValueError: return np.nan, np.nan
    return v[:, 0].mean(), v[:, 1].mean()
c = np.array([cen(p) for p in t.position_bounds]); t['ra'], t['dec'] = c[:, 0], c[:, 1]
t = t.drop(columns='position_bounds')
t['band'] = t.energy_bandpassName.astype(str).str.split('.').str[0]
t = t[t.band.isin(['g', 'r', 'i'])]
t['phi1'], t['phi2'] = to_gd1(t.ra.values, t.dec.values)
t['year'] = 2000 + (t.time_bounds_lower - 51544.5) / 365.25
work_root('cfht_sextractor').mkdir(parents=True, exist_ok=True); t.to_csv(work_root('cfht_sextractor') / 'w3_planes.csv', index=False)
pd.set_option('display.width', 250); print(len(t)); print(t.groupby('proposal_id').agg(title=('proposal_title', lambda x: str(x.iloc[0])[:30]), n=('productID', 'size'), bands=('band', lambda x: ''.join(sorted(set(x)))), dmax=('dec', 'max'), p2min=('phi2', 'min'), p2max=('phi2', 'max'), y0=('year', 'min'), y1=('year', 'max')).to_string())
print('max Dec', t.dec.max(), 'max phi2', t.phi2.max())
print(t.sort_values('phi2', ascending=False).head(15)[['target_name', 'productID', 'energy_bandpassName', 'year', 'ra', 'dec', 'phi1', 'phi2', 'dataRelease']].to_string())
