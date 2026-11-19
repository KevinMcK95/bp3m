#!/usr/bin/env python3
"""11-07: rebuild validate_cov CSVs from validate.log files of spot runs whose CSV write crashed (Path + str, fixed 05:50): the per-band
tables are printed verbatim (to_string, every column).  Usage: recover_validate_csv.py <log> <csv> [...pairs]; an existing csv is kept
as <csv>.pre_qpost (the 02:20 base runs used the inflated posterior)."""
import sys, shutil, io, pandas as pd
from pathlib import Path
for lg, out in zip(sys.argv[1::2], sys.argv[2::2]):
    lines = open(lg).read().splitlines(); parts = []
    for i, l in enumerate(lines):
        if l.strip().startswith('survey ') and 'chi2_half' in l:
            blk = [l]; j = i + 1
            while j < len(lines) and lines[j].strip() and not lines[j][:2].isdigit() and not lines[j].startswith('Traceback'): blk.append(lines[j]); j += 1
            parts.append(pd.read_csv(io.StringIO('\n'.join(blk)), sep=r'\s+'))
    if not parts: print(f'{lg}: no tables'); continue
    T = pd.concat(parts, ignore_index=True); out = Path(out)
    if out.exists(): shutil.copy2(out, str(out) + '.pre_qpost')
    T.to_csv(out, index=False); print(f'{out.name}: {len(T)} rows from {lg.split("/")[-2]}')
