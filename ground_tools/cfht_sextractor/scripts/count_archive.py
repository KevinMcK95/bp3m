"""Count CFHT MegaPrime calibrated ('p', calibrationLevel 2) science planes at CADC by band, and the UNIONS/CFIS share."""
import pyvo
s = pyvo.dal.TAPService('https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus')
q = """SELECT p.energy_bandpassName AS band, COUNT(*) AS n, SUM(p.time_exposure) AS texp
 FROM caom2.Observation o JOIN caom2.Plane p ON o.obsID=p.obsID
 WHERE o.collection='CFHT' AND o.instrument_name='MegaPrime' AND p.calibrationLevel=2 AND o.intent='science'
 GROUP BY p.energy_bandpassName"""
t = s.search(q, maxrec=1000).to_table(); t.sort('n', reverse=True); t.pprint(max_lines=-1)
q2 = """SELECT COUNT(*) AS n FROM caom2.Observation o JOIN caom2.Plane p ON o.obsID=p.obsID
 WHERE o.collection='CFHT' AND o.instrument_name='MegaPrime' AND p.calibrationLevel=2 AND o.intent='science'
 AND (o.proposal_title LIKE '%CFIS%' OR o.proposal_title LIKE '%UNIONS%')"""
print('CFIS/UNIONS planes:', s.search(q2).to_table()['n'][0])
