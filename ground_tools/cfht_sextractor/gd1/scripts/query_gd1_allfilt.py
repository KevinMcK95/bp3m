"""(10-24: ALL MegaPrime filters, + metaRelease) Find public/proprietary CFHT MegaPrime calibrated (p) planes intersecting the GD-1 stream (|phi2|<1.5 deg, -65<phi1<5)
in the Koposov+2010 frame (rotation matrix hard-coded, as in gala GD1Koposov10)."""
import numpy as np, pandas as pd, pyvo
R = np.array([[-0.4776303088, -0.1738432154, 0.8611897727],
              [0.510844589, -0.8524449229, 0.111245042],
              [0.7147776536, 0.4930681392, 0.4959603976]])
def to_icrs(p1, p2):
    p1, p2 = np.radians(p1), np.radians(p2)
    v = R.T @ np.array([np.cos(p2)*np.cos(p1), np.cos(p2)*np.sin(p1), np.sin(p2)])
    return np.degrees(np.arctan2(v[1], v[0])) % 360, np.degrees(np.arcsin(v[2]))
def to_gd1(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    v = R @ np.array([np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)])
    return np.degrees(np.arctan2(v[1], v[0])), np.degrees(np.arcsin(v[2]))
s = pyvo.dal.TAPService('https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus')
rows = []
W = 6.0
for a in np.arange(-70, 10, 5.0):
    corners = [(a, -W), (a + 5, -W), (a + 5, W), (a, W)]
    pts = [to_icrs(*c) for c in corners]
    poly = ','.join(f'{r:.4f},{d:.4f}' for r, d in pts)
    q = f"""SELECT o.observationID, o.proposal_id, o.proposal_pi, o.proposal_title, o.target_name, p.productID,
      p.energy_bandpassName, p.time_exposure, p.time_bounds_lower, p.dataRelease, p.metaRelease, o.metaRelease AS obs_metaRelease, p.position_bounds
      FROM caom2.Observation o JOIN caom2.Plane p ON o.obsID=p.obsID
      WHERE o.collection='CFHT' AND o.instrument_name='MegaPrime' AND p.calibrationLevel=2 AND o.intent='science'
      AND INTERSECTS(p.position_bounds, POLYGON('ICRS',{poly}))=1"""
    import os, time
    part = f'/home/jupyter-kmckinnon/data_bootes/bp3m/cfht_sextractor/gd1/coverage/allfilt_parts/strip_{a:+05.0f}.pkl'; os.makedirs(os.path.dirname(part), exist_ok=True)
    if os.path.exists(part): t = pd.read_pickle(part)
    else:
        for tr in range(8):                       # CADC argus answers 'temporarily unavailable' at times: retry with backoff
            try: t = s.search(q, maxrec=200000).to_table().to_pandas(); break
            except Exception as ex: print(a, 'retry', tr, str(ex)[:80], flush=True); time.sleep(60 * (tr + 1))
        else: raise RuntimeError(f'strip {a}: CADC query failed 8 times')   # no fallback: a missing strip is a hard error
        t.to_pickle(part)
    print(a, len(t), flush=True)
    rows.append(t)
df = pd.concat(rows).drop_duplicates('productID')
for c in df.columns:
    if df[c].dtype == object:
        df[c] = df[c].apply(lambda v: v.decode() if isinstance(v, bytes) else v)
# centre of the polygon -> phi1, phi2
def cen(pb):
    v = np.array(str(pb).lower().replace('polygon', ' ').replace('union', ' ').replace('icrs', ' ').split(), float)
    try: v = v.reshape(-1, 2)
    except ValueError: return np.nan, np.nan
    return v[:, 0].mean(), v[:, 1].mean()
c = np.array([cen(p) for p in df.position_bounds])
df['ra_c'], df['dec_c'] = c[:, 0], c[:, 1]
df['phi1'], df['phi2'] = to_gd1(df.ra_c.values, df.dec_c.values)
df = df.drop(columns='position_bounds')
df.to_csv('/home/jupyter-kmckinnon/data_bootes/bp3m/cfht_sextractor/gd1/coverage/gd1_wide_planes_allfilt.csv', index=False)
print(len(df))
