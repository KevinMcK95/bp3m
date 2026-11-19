#!/usr/bin/env python
"""
Batch alignment fitter for all CFHT/UNIONS exposures.

Auto-discovers all cfht_EXPNUM folders in Gaia_xmatch/, with optional filtering.
Uses .DONE marker files for resumption. Parallelizes over images via multiprocessing.

Usage
-----
    # Process all exposures
    conda run -n bp3m-test python run_all_alignment.py

    # Process specific exposures
    conda run -n bp3m-test python run_all_alignment.py --expnums 2496941 3141304

    # Use 8 worker processes
    conda run -n bp3m-test python run_all_alignment.py --nproc 8

    # Force re-process even if .DONE exists
    conda run -n bp3m-test python run_all_alignment.py --force

    # Combine flags
    conda run -n bp3m-test python run_all_alignment.py --expnums 2496941 3141304 --nproc 4 --force
"""

import argparse
import os
import logging
import subprocess
import sys
from pathlib import Path
from multiprocessing import Pool
from datetime import datetime
import pandas as pd

# ── Paths ────────────────────────────────────────────────────────────────────
from gt_paths import data_root, work_root   # ground_tools/common/paths.py: raw inputs $GROUND_DATA_ROOT, products $GROUND_WORK_ROOT
XMATCH_ROOT  = work_root('CFHT', 'UNIONS') / 'Gaia_xmatch'
RESULTS_ROOT = work_root('CFHT', 'UNIONS') / 'bp3m_results'
SCRIPT_DIR   = Path(__file__).resolve().parent   # this code dir (cwd of the cfht_align_detectors.py subprocesses)

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def discover_expnums(xmatch_root=XMATCH_ROOT):
    """Find all cfht_EXPNUM folders in xmatch_root."""
    expnums = []
    for d in sorted(xmatch_root.iterdir()):
        if d.is_dir() and d.name.startswith('cfht_'):
            try:
                expnum = int(d.name.replace('cfht_', ''))
                expnums.append(expnum)
            except ValueError:
                pass
    return expnums


def is_done(expnum, results_root=RESULTS_ROOT):
    """Check if expnum has a .DONE marker."""
    done_file = results_root / f'cfht_{expnum}' / '.DONE'
    return done_file.exists()


def mark_done(expnum, results_root=RESULTS_ROOT):
    """Create .DONE marker for expnum."""
    done_file = results_root / f'cfht_{expnum}' / '.DONE'
    done_file.parent.mkdir(parents=True, exist_ok=True)
    done_file.write_text(f'Completed at {datetime.now().isoformat()}\n')


def process_expnum(expnum, script_dir=SCRIPT_DIR, results_root=RESULTS_ROOT,
                   idx=None, n_total=None):
    """Run alignment for a single exposure (all detectors)."""
    try:
        t0 = datetime.now()
        ts = t0.strftime('%H:%M:%S')
        prog = f"  {idx}/{n_total}" if (idx is not None and n_total is not None) else ""
        print(f"[{ts}] cfht_{expnum}{prog}  Start", flush=True)

        # Run solver (output to log file, not stdout to avoid parallel-process garbage)
        log_file = results_root / f'cfht_{expnum}' / 'solver.log'
        log_file.parent.mkdir(parents=True, exist_ok=True)

        with open(log_file, 'w') as logf:
            result = subprocess.run(
                ['conda', 'run', '-n', os.environ.get('BP3M_ENV', 'bp3m-test'),
                 'python', 'cfht_align_detectors.py', '--expnum', str(expnum)],
                cwd=script_dir,
                stdout=logf,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=3600
            )

        if result.returncode != 0:
            # Read last few lines of log for error message
            log_lines = log_file.read_text().split('\n')
            err_msg = next((l for l in reversed(log_lines) if 'ERROR' in l or 'error' in l), 'Unknown error')
            elapsed = (datetime.now() - t0).total_seconds()
            ts_end = datetime.now().strftime('%H:%M:%S')
            print(f"[{ts_end}] cfht_{expnum}{prog}  Failed in {elapsed:.2f}s", flush=True)
            return (expnum, 'failed', err_msg)

        # Parse results for summary stats from solver log
        exp_dir = results_root / f'cfht_{expnum}'
        n_stars_used = 0
        n_stars_total = 0
        det_stats = {}  # ext -> (used, total)

        log_file = exp_dir / 'solver.log'
        if log_file.exists():
            # Parse log for lines like: "cfht_EXPNUM_extXX: 57/58  α=1.000  α_raw=0.419"
            # Take the LAST occurrence per detector (final state after all iterations)
            log_text = log_file.read_text()
            for line in log_text.split('\n'):
                if f'cfht_{expnum}_ext' in line and '/' in line:
                    # Extract extension number
                    try:
                        ext_str = line.split(f'cfht_{expnum}_ext')[1].split(':')[0]
                        ext = int(ext_str)
                        # Extract X/Y stats
                        parts = line.split()
                        for part in parts:
                            if '/' in part and part[0].isdigit():
                                used, total = map(int, part.split('/'))
                                det_stats[ext] = (used, total)  # Overwrite with latest
                                break
                    except:
                        pass

        # Aggregate stats
        for used, total in det_stats.values():
            n_stars_used += used
            n_stars_total += total

        n_ok_detectors = len(det_stats)

        # Count all detector directories
        n_all_detectors = 0
        for det_dir in sorted(exp_dir.iterdir()):
            if not det_dir.is_dir():
                continue
            if det_dir.name not in ('solver.log', 'plots.log', '.DONE'):
                try:
                    int(det_dir.name)  # Check if directory name is numeric (detector number)
                    n_all_detectors += 1
                except ValueError:
                    pass

        elapsed = (datetime.now() - t0).total_seconds()
        ts_end = datetime.now().strftime('%H:%M:%S')
        print(f"[{ts_end}] cfht_{expnum}{prog}  Finished in {elapsed:.2f}s  "
              f"{n_stars_used}/{n_stars_total} stars  {n_ok_detectors}/{n_all_detectors} detectors",
              flush=True)
        mark_done(expnum)
        return (expnum, 'success', None)

    except subprocess.TimeoutExpired:
        elapsed = (datetime.now() - t0).total_seconds()
        ts_end = datetime.now().strftime('%H:%M:%S')
        print(f"[{ts_end}] cfht_{expnum}{prog}  Timeout after {elapsed:.2f}s", flush=True)
        return (expnum, 'timeout', 'Timeout after 1h')
    except Exception as e:
        elapsed = (datetime.now() - t0).total_seconds()
        ts_end = datetime.now().strftime('%H:%M:%S')
        print(f"[{ts_end}] cfht_{expnum}{prog}  Error: {e}", flush=True)
        return (expnum, 'error', str(e))


def main():
    parser = argparse.ArgumentParser(
        description='Batch alignment fitter for CFHT/UNIONS',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    parser.add_argument('--expnums', type=int, nargs='+',
                        help='Process only these exposure numbers (default: all)')
    parser.add_argument('--nproc', type=int, default=4,
                        help='Number of worker processes (default: 4)')
    parser.add_argument('--force', action='store_true',
                        help='Re-process even if .DONE marker exists')
    args = parser.parse_args()

    # ── Discover exposures ───────────────────────────────────────────────────
    all_expnums = discover_expnums()
    print(f"Total images in catalogue: {len(all_expnums)}")

    if args.expnums:
        to_process = sorted(set(args.expnums) & set(all_expnums))
        n_filtered = len(all_expnums) - len(to_process)
        print(f"  Not in request list: {n_filtered}")
    else:
        to_process = sorted(all_expnums)

    # ── Filter by completion status ──────────────────────────────────────────
    if not args.force:
        incomplete = [e for e in to_process if not is_done(e)]
        n_skip = len(to_process) - len(incomplete)
        if n_skip > 0:
            print(f"  Already complete:  {n_skip}")
        to_process = incomplete
    else:
        print(f"  Force-processing (--force)")

    print(f"  To process:        {len(to_process)}")
    if not to_process:
        print("Nothing to do.")
        return 0

    print(f"\n", flush=True)

    # ── Parallel processing ──────────────────────────────────────────────────
    start_time = datetime.now()
    if args.nproc > 1 and len(to_process) > 1:
        with Pool(args.nproc) as pool:
            results = pool.starmap(process_expnum,
                                  [(e, SCRIPT_DIR, RESULTS_ROOT, i+1, len(to_process))
                                   for i, e in enumerate(to_process)])
    else:
        results = [process_expnum(e, SCRIPT_DIR, RESULTS_ROOT, i+1, len(to_process))
                   for i, e in enumerate(to_process)]

    # ── Summary ──────────────────────────────────────────────────────────────
    elapsed = datetime.now() - start_time

    success = [r for r in results if r[1] == 'success']
    failed  = [r for r in results if r[1] == 'failed']
    timeout = [r for r in results if r[1] == 'timeout']
    error   = [r for r in results if r[1] == 'error']

    elapsed_min = elapsed.total_seconds() / 60
    rate = len(success) / max(elapsed.total_seconds(), 1) if elapsed.total_seconds() > 0 else 0

    print()
    print(f"Completed: {len(success)}/{len(to_process)}  Time: {elapsed_min:.1f} min  "
          f"Rate: {rate:.2f} images/sec")

    if failed or timeout or error:
        print(f"\nFailed/missing exposures (showing first 20):")
        for exp, status, msg in (failed + timeout + error)[:20]:
            msg_short = msg.split('\n')[0][:70] if msg else status
            print(f"  {exp}: {msg_short}")
        return 1

    return 0


if __name__ == '__main__':
    sys.exit(main())
