"""List CADC artifacts (uri, size) for given CFHT product IDs, with dataRelease."""
import sys, pyvo
s = pyvo.dal.TAPService('https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus')
ids = sys.argv[1:]
q = f"""SELECT o.observationID, o.proposal_id, p.productID, p.energy_bandpassName, p.time_exposure, p.time_bounds_lower,
 p.dataRelease, a.uri, a.contentLength, a.contentType
 FROM caom2.Observation o JOIN caom2.Plane p ON o.obsID=p.obsID JOIN caom2.Artifact a ON a.planeID=p.planeID
 WHERE o.collection='CFHT' AND p.productID IN ({','.join("'%s'"%i for i in ids)})"""
t = s.search(q).to_table()
t.pprint(max_lines=-1, max_width=-1)
