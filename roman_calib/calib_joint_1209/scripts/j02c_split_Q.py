"""j02c (calib_joint_1209, user approval 12-10): WHOLE-VISIT CAL / TEST split of LMC Q (LMC_Q_astrom, 201 single-exposure visits).
Why: the 12-09 split kept Q CAL-only; a Q-trained camera needs Q images held out from it (dense Gaia, colour and magnitude decorrelated)
to score the static distortion and the colour term.  Rule (deterministic, stratified, no randomness):
  per filter, visits ordered by mjd; time rank % 7 in {1, 4} -> TEST (7 of 24 visits per filter = 29 %; F213 9 of 33), else CAL.
  Whole visits only (Q visits are single exposures, so never per dither).  Every Q visit covers all 18 SCAs (roll range < 1.1 deg),
  so TEST spans every filter x SCA and the full time range in each filter; the dither pointings are interleaved in time.
  HOLDOUT_1208 detector-exposures keep their role (out of all fitting).
Writes roman/cal/SPLIT_Q_1210.csv + SPLIT_1210_README.txt (never overwrites SPLIT_Q_1209.csv) and the new set 'Qv' in match/:
Qv_exp.parquet (= Q_exp with the new roles; set 'Qv', group Qv_<role>) and Qv_rows.parquet (symlink to the unchanged Q_rows input).
Checks: no visit has both roles; TEST covers every filter x SCA; counts written to inventory/split_counts_Q_1210.csv."""
import sys, os
from pathlib import Path
import numpy as np, pandas as pd

CAL = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/roman/cal')
RUN = Path(__file__).resolve().parent.parent


def main():
    outs = [CAL / 'SPLIT_Q_1210.csv', CAL / 'SPLIT_1210_README.txt', RUN / 'match' / 'Qv_exp.parquet', RUN / 'match' / 'Qv_rows.parquet',
            RUN / 'inventory' / 'split_counts_Q_1210.csv']
    ex = [str(p) for p in outs if p.exists() or p.is_symlink()]
    if ex: raise SystemExit(f'exists: {ex}')
    S = pd.read_csv(CAL / 'SPLIT_Q_1209.csv', dtype={'visit_id': str})
    E = pd.read_parquet(RUN / 'match' / 'Q_exp.parquet')
    V = E[['visit_id', 'filt', 'mjd_mid']].drop_duplicates('visit_id').sort_values(['filt', 'mjd_mid']).copy()
    V['rank'] = V.groupby('filt').cumcount(); V['role_new'] = np.where(V['rank'] % 7 == 1, 'TEST', np.where(V['rank'] % 7 == 4, 'TEST', 'CAL'))
    rv = V.set_index('visit_id').role_new
    S2 = S.copy(); m = S2.role != 'HOLDOUT_1208'
    S2.loc[m, 'role'] = S2.loc[m, 'visit_id'].map(rv).to_numpy()
    S2.loc[m, 'rule'] = 'Q 12-10: whole visit; per filter mjd rank % 7 in {1,4} -> TEST'
    if S2.loc[m, 'role'].isna().any(): raise SystemExit('visit without role')
    if (S2[m].groupby('visit_id').role.nunique() > 1).any(): raise SystemExit('visit with two roles')
    cov = S2[m & (S2.role == 'TEST')].groupby(['filter', 'detector']).size().unstack(fill_value=0)
    if cov.shape != (8, 18) or (cov == 0).any().any(): raise SystemExit(f'TEST does not cover every filter x SCA:\n{cov}')
    S2.to_csv(CAL / 'SPLIT_Q_1210.csv', index=False)
    open(CAL / 'SPLIT_1210_README.txt', 'w').write(
        'SPLIT_Q_1210.csv (12-10, user approved): LMC Q split by WHOLE VISIT into CAL / TEST so that a Q-trained camera (and its colour term) can be '
        'scored on held-out Q images with dense Gaia; per filter, visits ordered by mjd, time rank % 7 in {1,4} -> TEST (~29 %), else CAL; '
        'HOLDOUT_1208 detector-exposures unchanged.  SPLIT_Q_1209.csv (all CAL) is kept unchanged.  Written by calib_joint_1209/scripts/j02c_split_Q.py.\n')
    E2 = E.copy(); E2['set'] = 'Qv'; E2['role'] = E2.visit_id.map(rv).to_numpy(); E2['group'] = 'Qv_' + E2.role
    E2['expkey'] = E2.expkey.to_numpy()                      # expkeys unchanged (rows link by expkey)
    E2.to_parquet(RUN / 'match' / 'Qv_exp.parquet', index=False)
    os.symlink(RUN / 'match' / 'Q_rows.parquet', RUN / 'match' / 'Qv_rows.parquet')
    C = V.groupby(['filt', 'role_new']).agg(n_visits=('visit_id', 'size'), t0=('mjd_mid', 'min'), t1=('mjd_mid', 'max')).reset_index()
    C.to_csv(RUN / 'inventory' / 'split_counts_Q_1210.csv', index=False); print(C.to_string(index=False))
    print('TEST detector-exposures per filter x SCA: min', int(cov.values.min()), 'max', int(cov.values.max()))


if __name__ == '__main__':
    main()
