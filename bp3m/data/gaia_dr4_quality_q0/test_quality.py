"""python test_quality.py  -- recomputes every exp_* column of test_table_q0.parquet with gaia_dr4_quality.py; exits non-zero on a mismatch."""
import os, sys, numpy as np, pandas as pd
sys.dont_write_bytecode = True
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D)
import gaia_dr4_quality as Q
T = pd.read_parquet(os.path.join(D, 'test_table_q0.parquet'))
assert T.source_id.dtype == np.int64 and (T.source_id % 128 == 0).all()
o = Q.quality_dr4(T, is_qso=T.is_qso.to_numpy()); bad = 0
for k, v in o.items():
    e = T['exp_' + k].to_numpy()
    ok = np.isclose(v, e, rtol=1e-9, atol=1e-9, equal_nan=True) if k == 'z_cstar' else (np.asarray(v).astype(str) == e.astype(str))
    print(f'{k:11s} mismatches {int((~ok).sum()):6d} / {len(T)}'); bad += int((~ok).sum())
print(Q.VERSION, 'PASS' if not bad else 'FAIL'); sys.exit(1 if bad else 0)
