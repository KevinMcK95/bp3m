"""j01 (calib_joint_1209): inventory of the local Roman calibration catalogues (sets L, M, Q, P).

Per _cat.parquet: provenance check (roman_provenance.check_catalog, hard pin v1_1209; a failure is listed, never read), header
fields from <SET>_obs.csv (visit, exposure, detector, filter, mjd), reference files (BAM, distortion, ePSF), row counts and a
'clean point-source' count (finite PSF position + error, psf_flux > 0 and S/N > 10, psf_flags == 0, not is_extended,
image_flags & IMG_BAD == 0 with the s02 v2 rule: JUMP_DET and WARM allowed), the 12-08 science hold-out flag (CORE,
HOLDOUT_lmc_hst_test_1208_wcs_confirmed.csv column holdout) and, for P, the sky field (subsample_selection.csv note).
Writes inventory/inventory_1209.parquet (+ .csv); never overwrites."""
import os, re, sys, json, time
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq

sys.path.insert(0, '/home/jupyter-kmckinnon/data_bootes/bp3m/roman/scripts')
from roman_provenance import check_catalog, provenance, RomanProvenanceError

CAL = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/roman/cal')
OUT = Path(__file__).resolve().parent.parent / 'inventory'
SETS = {'L': 'M13_L', 'M': 'LMC_M_timeseries', 'Q': 'LMC_Q_astrom', 'P': 'stdstars_P'}
IMG_BAD = 0xFFFFFFFF & ~(4 | 4096)
HOLD = CAL / 'HOLDOUT_lmc_hst_test_1208_wcs_confirmed.csv'


def one(a):
    s, ds, path = a
    r = dict(set=s, dataset=ds, path=path)
    try:
        r.update(check_catalog(path)); r['prov_ok'] = True
    except RomanProvenanceError as e:
        r.update(provenance(path)); r['prov_ok'] = False; r['prov_err'] = str(e)[:300]
        return r
    T = pq.read_table(path, columns=['x_psf', 'y_psf', 'x_psf_err', 'psf_flux', 'psf_flux_err', 'psf_flags', 'is_extended', 'image_flags']).to_pandas()
    r['n_rows'] = len(T)
    sn = T.psf_flux / T.psf_flux_err
    ok = np.isfinite(T.x_psf) & np.isfinite(T.y_psf) & np.isfinite(T.x_psf_err) & (T.psf_flux > 0) & (sn > 10) \
        & (T.psf_flags == 0) & ~T.is_extended.astype(bool) & ((T.image_flags.astype(np.int64) & IMG_BAD) == 0)
    r['n_clean'] = int(ok.sum())
    m = -2.5 * np.log10(T.psf_flux[ok]) + 31.4
    r['mag_q05'], r['mag_q50'], r['mag_q95'] = (float(np.quantile(m, q)) if ok.sum() else np.nan for q in (0.05, 0.5, 0.95))
    return r


def main():
    out = OUT / 'inventory_1209.parquet'
    if out.exists():
        raise SystemExit(f'{out} exists (never overwrite)')
    jobs, obs = [], []
    for s, d in SETS.items():
        o = pd.read_csv(CAL / d / f'{d}_obs.csv', dtype={'visit_id': str})
        o['set'] = s; obs.append(o)
        for ds in o.dataset[o.has_cat.astype(bool)]:
            p = CAL / d / 'mastDownload' / 'Roman' / ds / f'{ds}_cat.parquet'
            if not p.exists():
                raise SystemExit(f'{p} listed has_cat but missing (hard error)')
            jobs.append((s, ds, str(p)))
    O = pd.concat(obs, ignore_index=True)
    print(f'{time.strftime("%F %T")} {len(jobs)} catalogues', flush=True)
    import multiprocessing as mp
    res = []
    with mp.get_context('fork').Pool(int(os.environ.get('NPROC', 8))) as pool:
        for k, r in enumerate(pool.imap_unordered(one, jobs, chunksize=8), 1):
            res.append(r)
            if k % 500 == 0 or k == len(jobs):
                print(f'{time.strftime("%F %T")} [{k}/{len(jobs)}] prov_fail {sum(not x["prov_ok"] for x in res)}', flush=True)
    R = pd.DataFrame(res)
    R = R.merge(O[['dataset', 'visit_id', 'exposure', 'detector', 'filter', 'mjd', 'exposure_time', 'ra_ref', 'dec_ref', 'roll_ref']],
                on='dataset', how='left', validate='one_to_one')
    H = pd.read_csv(HOLD, dtype={'visit': str})
    hv = H.holdout.astype(str).str.lower().map({'true': True, 'false': False})
    if hv.isna().any():
        raise SystemExit('hold-out column unparseable')
    hold = set(H.dataset_name[hv])
    R['holdout_1208'] = R.dataset.isin(hold)
    # P sky field from the selection note (per visit)
    S = pd.read_csv(CAL / 'stdstars_P' / 'subsample_selection.csv', dtype={'visit_id': str})
    S['pfield'] = S.note.str.extract(r'field (\S+)')[0]
    S['visit_id'] = S.visit_id.str.zfill(19)
    pf = S.drop_duplicates('visit_id').set_index('visit_id').pfield
    R['pfield'] = np.where(R.set == 'P', R.visit_id.map(pf), '')
    if ((R.set == 'P') & R.pfield.isna()).any():
        print('WARNING: P catalogues without a field in subsample_selection:', int(((R.set == 'P') & R.pfield.isna()).sum()))
    R = R.sort_values(['set', 'mjd', 'visit_id', 'exposure', 'detector']).reset_index(drop=True)
    R.to_parquet(out, index=False); R.drop(columns=['path']).to_csv(str(out).replace('.parquet', '.csv'), index=False)
    print(json.dumps(dict(n=len(R), prov_fail=int((~R.prov_ok).sum()), by_set=R.groupby('set').size().to_dict(),
                          bam=R.groupby(['set', 'bam']).size().astype(int).to_dict().__repr__()), default=str))


if __name__ == '__main__':
    main()
