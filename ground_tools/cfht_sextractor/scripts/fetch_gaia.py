"""Fetch Gaia DR3 sources (with full 5p covariance terms) in a box around a frame centre; cache as CSV.
Usage: python -I fetch_gaia.py <name> <ra> <dec> <half_width_deg>"""
import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))   # run with python -I: script dir is not on sys.path
from gt_paths import work_root
from astroquery.gaia import Gaia
name, ra, dec, hw = sys.argv[1], *map(float, sys.argv[2:5])
out = f'{work_root("cfht_sextractor", "validation", "gaia")}/{name}.csv'
os.makedirs(os.path.dirname(out), exist_ok=True)
if os.path.exists(out):
    sys.exit(0)
Gaia.ROW_LIMIT = -1
q = f"""SELECT source_id, ra, dec, ra_error, dec_error, parallax, parallax_error, pmra, pmra_error, pmdec, pmdec_error,
 ra_dec_corr, ra_parallax_corr, ra_pmra_corr, ra_pmdec_corr, dec_parallax_corr, dec_pmra_corr, dec_pmdec_corr,
 parallax_pmra_corr, parallax_pmdec_corr, pmra_pmdec_corr, phot_g_mean_mag, bp_rp, ruwe, astrometric_params_solved,
 astrometric_excess_noise, astrometric_excess_noise_sig, ipd_frac_multi_peak, phot_bp_rp_excess_factor, ref_epoch
 FROM gaiadr3.gaia_source WHERE ra BETWEEN {ra - hw / max(0.1, __import__('math').cos(__import__('math').radians(dec)))} AND {ra + hw / max(0.1, __import__('math').cos(__import__('math').radians(dec)))}
 AND dec BETWEEN {dec - hw} AND {dec + hw}"""
t = Gaia.launch_job_async(q).get_results().to_pandas()
t['source_id'] = t['source_id'].astype('int64')
t.to_csv(out, index=False)
print(name, len(t))
