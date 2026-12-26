"""j02 (calib_joint_1209): image-level CAL / TEST split of the Roman calibration sets (user decision 12-09), written BEFORE any fitting.

Roles (one per detector-exposure = one _cat.parquet):
  CAL           may enter calibration likelihoods only (camera model, error model, floors, priors).
  TEST          held-out half: gates now, science later (e.g. M13 internal motions).  Never enters a calibration likelihood.
  HOLDOUT_1208  12-08 science hold-out (CORE, HOLDOUT_lmc_hst_test_1208_wcs_confirmed.csv holdout == True): out of ALL fitting;
                used at most as a final separate check.  Overrides CAL / TEST.
Rules
  M (LMC_M_timeseries, 40 single-exposure visits, F146, two bursts): whole visits, interleaved in time inside each burst
     (time rank even -> CAL, odd -> TEST), so both halves span both bursts and all 18 SCAs.
  L (M13_L, 12 visits x 2 dithers): the default whole-visit split cannot cover every SCA x filter in both halves with the local
     subsample (one visit per filter and epoch; F062/F106/F129/F184 have one visit in total).  FALLBACK (documented): split the two
     dithers of each visit, alternating in time (visit time rank even: first dither -> CAL, middle dither -> TEST; odd: reversed).
     Caveat: the two dithers of a visit share visit-level conditions; residual visit-correlated noise can leak between halves.
  Q (LMC_Q_astrom) and P (stdstars_P): CAL only (Q detector-exposures in the 12-08 hold-out -> HOLDOUT_1208).
Writes roman/cal/SPLIT_{L,M,Q,P}_1209.csv, SPLIT_1209_README.txt and calib_joint_1209/inventory/split_counts_1209.csv; never overwrites."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

CAL = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/roman/cal')
RUN = Path(__file__).resolve().parent.parent
INV = RUN / 'inventory' / 'inventory_1209.parquet'
NAMES = {'L': 'M13_L', 'M': 'LMC_M_timeseries', 'Q': 'LMC_Q_astrom', 'P': 'stdstars_P'}


def main():
    outs = [CAL / f'SPLIT_{s}_1209.csv' for s in NAMES] + [CAL / 'SPLIT_1209_README.txt', RUN / 'inventory' / 'split_counts_1209.csv']
    ex = [str(p) for p in outs if p.exists()]
    if ex:
        raise SystemExit(f'exists (never overwrite): {ex}')
    R = pd.read_parquet(INV)
    if not R.prov_ok.all():
        raise SystemExit('provenance failures in inventory (hard error)')
    R['expkey'] = R.visit_id + '_' + R.exposure.astype(int).map('{:04d}'.format)
    R['role'] = 'CAL'; R['rule'] = ''
    # M: whole visits interleaved per burst
    m = R.set == 'M'
    V = R[m].groupby('visit_id').mjd.min().sort_values().reset_index()
    V['burst'] = np.where(V.mjd < V.mjd.min() + 5, 1, 2)
    V['rank'] = V.groupby('burst').cumcount()
    V['role'] = np.where(V['rank'] % 2 == 0, 'CAL', 'TEST')
    R.loc[m, 'role'] = R.loc[m, 'visit_id'].map(V.set_index('visit_id').role).to_numpy()
    R.loc[m, 'rule'] = 'M: whole visit, time rank within burst even=CAL odd=TEST'
    R.loc[m, 'burst'] = R.loc[m, 'visit_id'].map(V.set_index('visit_id').burst).to_numpy()
    # L: dither split inside each visit (fallback)
    l = R.set == 'L'
    VL = R[l].groupby('visit_id').mjd.min().sort_values().reset_index(); VL['rank'] = np.arange(len(VL))
    rk = R.loc[l, 'visit_id'].map(VL.set_index('visit_id')['rank']).to_numpy()
    e = R.loc[l, 'exposure'].astype(int).to_numpy()
    first = np.array([e_ == R.loc[l].exposure[R.loc[l].visit_id == v].astype(int).min() for e_, v in zip(e, R.loc[l, 'visit_id'])])
    nexp = R[l].groupby('visit_id').exposure.nunique()
    if not (nexp == 2).all():
        raise SystemExit(f'L: visits without exactly 2 exposures: {nexp[nexp != 2].to_dict()}')
    R.loc[l, 'role'] = np.where(first ^ (rk % 2 == 1), 'CAL', 'TEST')
    R.loc[l, 'rule'] = 'L: dither split within visit (whole-visit split impossible: 1 visit per filter x epoch), alternating by visit time rank'
    R.loc[R.set == 'Q', 'rule'] = 'Q: calibration only'
    R.loc[R.set == 'P', 'rule'] = 'P: calibration only'
    h = R.holdout_1208.astype(bool)
    R.loc[h, 'role'] = 'HOLDOUT_1208'; R.loc[h, 'rule'] = R.loc[h, 'rule'] + '; 12-08 science hold-out (CORE) overrides'
    if (h & R.set.isin(['L', 'P'])).any():
        raise SystemExit('unexpected hold-out rows in L / P')
    # consistency: an exposure's detectors share the role unless HOLDOUT_1208
    nh = R[~h].groupby(['set', 'expkey']).role.nunique()
    if (nh > 1).any():
        raise SystemExit(f'exposure with mixed roles: {nh[nh > 1].index.tolist()[:5]}')
    cols = ['dataset', 'set', 'visit_id', 'exposure', 'detector', 'filter', 'mjd', 'role', 'rule', 'pfield', 'bam', 'distortion', 'epsf',
            'holdout_1208', 'n_rows', 'n_clean']
    for s in NAMES:
        R.loc[R.set == s, cols].to_csv(CAL / f'SPLIT_{s}_1209.csv', index=False)
    C = R.groupby(['set', 'detector', 'filter', 'role']).agg(n_exp=('expkey', 'nunique'), n_clean_det=('n_clean', 'sum'),
                                                              med_clean_per_exp=('n_clean', 'median')).reset_index()
    C.to_csv(RUN / 'inventory' / 'split_counts_1209.csv', index=False)
    # per-set summary
    S = R.groupby(['set', 'role']).agg(n_detexp=('dataset', 'size'), n_exp=('expkey', 'nunique'), n_clean=('n_clean', 'sum')).reset_index()
    # coverage check for L and M: every SCA x filter present in both halves
    cov = {}
    for s in ('L', 'M'):
        P = C[(C.set == s) & C.role.isin(['CAL', 'TEST'])].pivot_table(index=['detector', 'filter'], columns='role', values='n_exp', fill_value=0)
        cov[s] = dict(n_cells=int(len(P)), cells_missing_cal=int((P.get('CAL', 0) == 0).sum()), cells_missing_test=int((P.get('TEST', 0) == 0).sum()))
    readme = f"""SPLIT_*_1209  --  Roman calibration CAL / TEST image split (user decision 12-09; written before any fitting)
Script: {Path(__file__).resolve()}
Inventory: {INV} (provenance pin v1_1209 checked on every catalogue: 0 failures)
Files: SPLIT_L_1209.csv (M13_L), SPLIT_M_1209.csv (LMC_M_timeseries), SPLIT_Q_1209.csv (LMC_Q_astrom), SPLIT_P_1209.csv (stdstars_P)
One row per detector-exposure (_cat.parquet). Column role:
  CAL           calibration likelihoods only
  TEST          held-out half: gates, later science (e.g. M13 internal motions). Never in a calibration likelihood.
  HOLDOUT_1208  12-08 science hold-out (CORE; HOLDOUT_lmc_hst_test_1208_wcs_confirmed.csv holdout==True): no fitting at all;
                at most a final separate check. Overrides CAL/TEST.
Rules (column rule):
  M: whole visits (1 exposure each), interleaved in time inside each burst (rank even=CAL, odd=TEST): both halves span both bursts.
  L: the default whole-visit split is impossible with the local subsample (one visit per filter and epoch; F062, F106, F129,
     F184 have a single visit), so each visit's two dithers are split, alternating by visit time rank. Caveat: the dithers of a
     visit share visit-level conditions (focus / wavefront, thermal state); visit-correlated noise can leak between the halves.
     Downloading a second visit per filter and epoch (catalogues only) would allow a whole-visit split.
  Q, P: calibration only (no TEST half). Q detector-exposures in the 12-08 hold-out are HOLDOUT_1208.
  NGC 300 is a science field and never trains (not listed here). P3 has no F184 catalogues at MAST (proceed without).
  No detection may enter both a calibration and a science likelihood.
M13 reference files: epoch 1 (CAR-912, 2026-10-02) = BAM 0009 + its own distortion files; epoch 2 (CAR-912.2) = BAM 0012 (as M, Q, P).
Coverage (SCA x filter cells with both halves): {json.dumps(cov)}
Summary:
{S.to_string(index=False)}
"""
    (CAL / 'SPLIT_1209_README.txt').write_text(readme)
    print(readme)


if __name__ == '__main__':
    main()
