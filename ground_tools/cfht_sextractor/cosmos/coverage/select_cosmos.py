"""11-05 (user: "Sure, let's add cosmos" -- noting COSMOS is sparse in Gaia, so it is a faint-end VALIDATION field rather than a primary
Gaia calibrator): CFHT MegaPrime frames over the DP2 COSMOS_field footprint (centre 150.092, 2.206; Rubin download radius 0.4 deg):
public g/r/i/z calibrated (p) planes >= 30 s intersecting that circle (almost all CFHTLS D2, 2004-2008).  Subset: per (night, band)
the 2 longest exposures (the D2 cadence stacks many dithers per night; two per night keeps the epoch / airmass / seeing spread at a
fraction of the volume).  Outputs cosmos_planes.csv (all), cosmos_frames.csv + cosmos_dl_order.txt (subset; roles by epoch as GD-1)."""
import pyvo, numpy as np, pandas as pd
s = pyvo.dal.TAPService('https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus')
q = """SELECT o.observationID, o.proposal_id, o.target_name, p.productID, p.energy_bandpassName, p.time_exposure, p.time_bounds_lower, p.dataRelease
FROM caom2.Observation o JOIN caom2.Plane p ON o.obsID=p.obsID
WHERE o.collection='CFHT' AND o.instrument_name='MegaPrime' AND p.calibrationLevel=2 AND o.intent='science' AND p.time_exposure >= 30
AND p.energy_bandpassName IN ('g.MP9401','g.MP9402','r.MP9601','r.MP9602','i.MP9701','i.MP9702','i.MP9703','z.MP9801')
AND INTERSECTS(p.position_bounds, CIRCLE('ICRS', 150.092, 2.206, 0.4))=1"""
P = s.search(q, maxrec=100000).to_table().to_pandas().drop_duplicates('productID'); P.to_csv('cosmos_planes.csv', index=False)
P['public'] = pd.to_datetime(P.dataRelease, errors='coerce', utc=True) <= pd.Timestamp('2026-11-05', tz='UTC'); P = P[P.public].copy()
P['band'] = P.energy_bandpassName.str[0]; P['year'] = 2000 + (P.time_bounds_lower - 51544.5) / 365.25
P['night'] = np.floor(P.time_bounds_lower - 0.5).astype(int)          # MJD night (Hawaii)
S = P.sort_values('time_exposure', ascending=False).groupby(['night', 'band']).head(2).copy()
S['cls'] = np.select([S.year < 2012, S.year < 2017], ['legacy', 'deboer'], 'cfis'); S['role'] = S.cls + '_' + S.band
S = S.sort_values(['band', 'time_bounds_lower']); S.to_csv('cosmos_frames.csv', index=False)
S[['role', 'productID']].to_csv('cosmos_dl_order.txt', sep=' ', header=False, index=False)
print(f'{len(P)} public frames; subset {len(S)} ({S.night.nunique()} nights): by band {S.band.value_counts().to_dict()}; years {S.year.min():.1f}-{S.year.max():.1f}; ~{len(S) * 0.29:.0f} GB')
