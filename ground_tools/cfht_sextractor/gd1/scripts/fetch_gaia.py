"""Fetch Gaia DR3 sources (with the 5p covariance terms) in a box around a pointing, as 3x3 sub-boxes with retries
(large async jobs returned HTTP 500 from the ESA archive on 2026-10-14). Usage: python -I fetch_gaia.py <name> <ra> <dec> <hw>"""
import sys, os, math, time
sys.path.append(os.path.dirname(os.path.abspath(__file__)))   # run with python -I: script dir is not on sys.path
from gd1_common import G1
import pandas as pd
from astroquery.gaia import Gaia
name, ra, dec, hw = sys.argv[1], *map(float, sys.argv[2:5])
out = f'{G1}/gaia/{name}.csv'; os.makedirs(os.path.dirname(out), exist_ok=True)
if os.path.exists(out):
    sys.exit(0)
Gaia.ROW_LIMIT = -1
cols = """source_id, ra, dec, ra_error, dec_error, parallax, parallax_error, pmra, pmra_error, pmdec, pmdec_error,
 ra_dec_corr, ra_parallax_corr, ra_pmra_corr, ra_pmdec_corr, dec_parallax_corr, dec_pmra_corr, dec_pmdec_corr,
 parallax_pmra_corr, parallax_pmdec_corr, pmra_pmdec_corr, phot_g_mean_mag, bp_rp, ruwe, astrometric_params_solved,
 astrometric_excess_noise, astrometric_excess_noise_sig, ref_epoch"""
hr = hw / max(0.1, math.cos(math.radians(dec)))
parts = []
for i in range(3):
    for j in range(3):
        r1, r2 = ra - hr + 2 * hr * i / 3, ra - hr + 2 * hr * (i + 1) / 3
        d1, d2 = dec - hw + 2 * hw * j / 3, dec - hw + 2 * hw * (j + 1) / 3
        q = f"SELECT {cols} FROM gaiadr3.gaia_source WHERE ra >= {r1} AND ra < {r2} AND dec >= {d1} AND dec < {d2}"
        W = f"WHERE ra >= {r1} AND ra < {r2} AND dec >= {d1} AND dec < {d2}"
        groups = [c.strip() for c in cols.replace('\n', ' ').split(',')]
        groups = [groups[:11], groups[11:21], groups[21:]]
        for t in range(6):
            try:
                if t % 2 == 0:
                    parts.append(Gaia.launch_job_async(q).get_results().to_pandas())
                else:   # sync (2000-row cap!), 2x2 split of the sub-box, column groups merged on source_id
                    for a in range(2):
                        for b in range(2):
                            rr1, rr2 = r1 + (r2 - r1) * a / 2, r1 + (r2 - r1) * (a + 1) / 2
                            dd1, dd2 = d1 + (d2 - d1) * b / 2, d1 + (d2 - d1) * (b + 1) / 2
                            WW = f"WHERE ra >= {rr1} AND ra < {rr2} AND dec >= {dd1} AND dec < {dd2}"
                            sub = [Gaia.launch_job("SELECT " + ", ".join(['source_id'] + [c for c in gc if c != 'source_id']) + f" FROM gaiadr3.gaia_source {WW}").get_results().to_pandas() for gc in groups]
                            if any(len(x) >= 2000 for x in sub):
                                raise RuntimeError('sync row cap reached')
                            m = sub[0]
                            for x in sub[1:]:
                                m = m.merge(x, on='source_id')
                            parts.append(m)
                break
            except Exception as e:
                print('retry', name, i, j, t, repr(e)[:80], flush=True); time.sleep(5 * (t + 1))
        else:
            sys.exit(f'FAILED {name}')
g = pd.concat(parts); g['source_id'] = g['source_id'].astype('int64')
g.to_csv(out, index=False)
print(name, len(g))
