"""
run_cfht_unions_xmatch_all.py

Run cfht_unions_gaia_xmatch for every CFHT/UNIONS image in the detectors
catalogue, skipping any that already have a completed analysis.

Completion is defined as the presence of xmatch/all_matched_gaia.csv, which
is only written after all detectors finish successfully.
"""

import sys
import time
import argparse
import pandas as pd
from pathlib import Path
from datetime import datetime
from multiprocessing import Pool

sys.path.insert(0, str(Path(__file__).parent))
from cfht_unions_gaia_xmatch import (
    process_image, GAIA_XMATCH_ROOT, DET_CSV, CAT_DIR, GAIA_SERVERS,
)


def _ts():
    return datetime.now().strftime('%H:%M:%S')


def _is_complete(expnum):
    return (GAIA_XMATCH_ROOT / f"cfht_{expnum}" / "xmatch" / "all_matched_gaia.csv").exists()


def _run_one(args):
    expnum, cat_path, gaia_processes, gaia_timeout, gaia_server, idx, n_total = args

    print(f"[{_ts()}] cfht_{expnum}  {idx}/{n_total}  Start", flush=True)
    t0 = time.time()

    import os
    with open(os.devnull, 'w') as _null:
        _orig_stdout, _orig_stderr = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = _null
        try:
            process_image((expnum, cat_path, None, gaia_processes, gaia_timeout, gaia_server))
        finally:
            sys.stdout, sys.stderr = _orig_stdout, _orig_stderr

    xmatch_dir = GAIA_XMATCH_ROOT / f"cfht_{expnum}" / "xmatch"
    n_stars, n_ok, n_det = 0, 0, 0
    summary_path = xmatch_dir / 'xmatch_summary.csv'
    matched_path = xmatch_dir / 'all_matched_gaia.csv'
    if summary_path.exists():
        s = pd.read_csv(summary_path)
        n_ok  = int((s['status'] == 'ok').sum())
        n_det = len(s)
    if matched_path.exists():
        n_stars = sum(1 for _ in matched_path.open()) - 1  # fast line count

    elapsed = time.time() - t0
    print(f"[{_ts()}] cfht_{expnum}  {idx}/{n_total}  "
          f"Finished in {elapsed:.2f}s  {n_stars} stars  {n_ok}/{n_det} detectors",
          flush=True)


def main():
    parser = argparse.ArgumentParser(
        description='Run CFHT/UNIONS Gaia cross-match for all images')
    parser.add_argument('--n_workers', type=int, default=1,
                        help='Images to process in parallel (default: 1)')
    parser.add_argument('--gaia_processes', type=int, default=1,
                        help='Parallel Gaia TAP workers per image (default: 1)')
    parser.add_argument('--gaia_timeout', type=int, default=600,
                        help='Gaia TAP query timeout in seconds (default: 600)')
    parser.add_argument('--gaia_server', type=str, default='heidelberg',
                        choices=list(GAIA_SERVERS.keys()),
                        help='Gaia TAP server (default: heidelberg)')
    args = parser.parse_args()

    det       = pd.read_csv(DET_CSV)
    all_expnums = sorted(det['expnum'].unique())

    has_cat   = [(e, CAT_DIR / f"{e}p.photcal.cat")
                 for e in all_expnums
                 if (CAT_DIR / f"{e}p.photcal.cat").exists()]
    work      = [(e, p) for e, p in has_cat if not _is_complete(e)]
    n_skip    = len(has_cat) - len(work)
    n_no_cat  = len(all_expnums) - len(has_cat)

    print(f"Total images in catalogue: {len(all_expnums)}")
    print(f"  Missing cat file:  {n_no_cat}")
    print(f"  Already complete:  {n_skip}")
    print(f"  To process:        {len(work)}")
    if not work:
        print("Nothing to do.")
        return

    gaia_server_url = GAIA_SERVERS[args.gaia_server]
    worker_args = [
        (expnum, cat_path,
         args.gaia_processes, args.gaia_timeout, gaia_server_url,
         i + 1, len(work))
        for i, (expnum, cat_path) in enumerate(work)
    ]

    if args.n_workers > 1 and len(work) > 1:
        with Pool(processes=args.n_workers) as pool:
            pool.map(_run_one, worker_args)
    else:
        for wa in worker_args:
            _run_one(wa)


if __name__ == '__main__':
    main()
