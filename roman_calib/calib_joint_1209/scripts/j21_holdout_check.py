"""j21 (12-11): 12-08 science hold-out gate for a CAL build: (1) no dataset with holdout == True in
roman/cal/HOLDOUT_lmc_hst_test_1208_wcs_confirmed.csv is in the build's training (CAL) datasets or in any gate (TEST) dataset;
(2) CAL and TEST datasets of every set are disjoint; (3) every row of the build's out/<tag>_rows.parquet maps to a CAL exposure.
The hold-out is never scored (scoring would use it).  usage: j21_holdout_check.py <tag> <gtag> [<gtag> ...]; writes gates/holdout_<tag>.json;
exit 1 on any failure; never overwrites."""
import sys, json
from pathlib import Path
import pandas as pd
RUN = Path(__file__).resolve().parent.parent
CALD = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/roman/cal')


def main():
    tag, gtags = sys.argv[1], sys.argv[2:]
    out = RUN / 'gates' / f'holdout_{tag}.json'
    if out.exists(): raise SystemExit(f'{out} exists')
    H = pd.read_csv(CALD / 'HOLDOUT_lmc_hst_test_1208_wcs_confirmed.csv')
    hold = set(H.dataset_name[H.holdout.astype(str) == 'True'])
    c = json.load(open(RUN / 'out' / f'{tag}.json'))
    res = dict(build=tag, n_holdout_datasets=len(hold), sets={})
    ok = True
    for s in c['sets']:
        X = pd.read_parquet(RUN / 'match' / f'{s}_rows.parquet', columns=['dataset', 'expkey']).drop_duplicates('dataset')
        E = pd.read_parquet(RUN / 'match' / f'{s}_exp.parquet')
        role = X.expkey.map(E.set_index('expkey').role)
        cal, test = set(X.dataset[role == 'CAL']), set(X.dataset[role == 'TEST'])
        r = dict(n_cal=len(cal), n_test=len(test), cal_in_holdout=len(cal & hold), test_in_holdout=len(test & hold),
                 cal_test_overlap=len(cal & test), roles=sorted(E.role.unique().tolist()))
        ok &= r['cal_in_holdout'] == 0 and r['test_in_holdout'] == 0 and r['cal_test_overlap'] == 0
        res['sets'][s] = r
    R = pd.read_parquet(RUN / 'out' / f'{tag}_rows.parquet', columns=['expkey'])
    calk = set()
    for s in c['sets']:
        E = pd.read_parquet(RUN / 'match' / f'{s}_exp.parquet'); calk |= set(E.expkey[E.role == 'CAL'])
    res['fit_rows_not_cal'] = int((~R.expkey.isin(calk)).sum()); ok &= res['fit_rows_not_cal'] == 0
    res['gates'] = gtags; res['pass'] = bool(ok)
    json.dump(res, open(out, 'w'), indent=1); print(json.dumps(res, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
