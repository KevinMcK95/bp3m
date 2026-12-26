"""j04a: 6p source_ids of the Roman DR4 cones (cone CSV + q02pf rows with astrometric_params 95) that no spurious_signal request covers yet
(rollout spur_index, spur_fetch_lmcq, spur_fetch_all_1209a, spur_fetch_all_1209b request ids; read only).
usage: j04a_spur_census.py OUT_IDS.npy FIELD [FIELD ...]   (FIELD = gaia/<roman_X>); never overwrites."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

RUN = Path(__file__).resolve().parent.parent
B = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/dr4_bp3m/d4kin_1208')
HAVE = [B / 'spur_index/requested_ids.npy', B / 'spur_fetch_lmcq/request_ids.npy', B / 'spur_fetch_all_1209a/request_ids.npy',
        B / 'spur_fetch_all_1209b/request_ids.npy']


def main():
    out = Path(sys.argv[1])
    if out.exists():
        raise SystemExit(f'{out} exists')
    ids, rec = [], {}
    for f in sys.argv[2:]:
        d = RUN / 'gaia' / f / 'Gaia_dr4'; c = sorted(d.glob('*_G0.0_gaia.csv')); q = sorted(d.glob('*_G0.0_gaia_q02pf.parquet'))
        if len(c) != 1:
            raise SystemExit(f'{f}: cone missing')
        C = pd.read_csv(c[0], usecols=['source_id', 'astrometric_params'], dtype={'source_id': np.int64})
        six = C.source_id[C.astrometric_params == 95].to_numpy(np.int64)
        if q:
            Q = pd.read_parquet(q[0], columns=['source_id', 'astrometric_params'])
            six = np.r_[six, Q.source_id[Q.astrometric_params == 95].to_numpy(np.int64)]
        rec[f] = int(len(np.unique(six))); ids.append(six)
    ids = np.unique(np.concatenate(ids))
    if not (ids % 128 == 0).all():
        raise SystemExit('id integrity')
    miss = np.ones(len(ids), bool)
    for h in HAVE:
        a = np.load(h, mmap_mode='r')
        if not (np.diff(a[:100000]) > 0).all():
            a = np.sort(np.asarray(a))
        k = np.minimum(np.searchsorted(a, ids), len(a) - 1); miss &= ~(np.asarray(a[k]) == ids)
    np.save(out, ids[miss])
    print(json.dumps(dict(n6p_per_field=rec, n6p=int(len(ids)), n_to_request=int(miss.sum()))))


if __name__ == '__main__':
    main()
