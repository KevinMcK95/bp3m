#!/usr/bin/env python
"""
Regenerate diagnostic plots from saved BP3M results, or run analysis if missing.

Usage
-----
    # Regenerate plots for all processed exposures
    conda run -n bp3m-test python cfht_create_plots.py

    # Regenerate for specific exposures
    conda run -n bp3m-test python cfht_create_plots.py --expnums 2496941 3141304

    # Run analysis (if not done) then create plots
    conda run -n bp3m-test python cfht_create_plots.py --run-if-missing --nproc 4
"""

import argparse
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from multiprocessing import Pool
import logging

from gt_paths import data_root, work_root   # ground_tools/common/paths.py: raw inputs $GROUND_DATA_ROOT, products $GROUND_WORK_ROOT
XMATCH_ROOT  = work_root('CFHT', 'UNIONS') / 'Gaia_xmatch'
RESULTS_ROOT = work_root('CFHT', 'UNIONS') / 'bp3m_results'
SCRIPT_DIR   = Path(__file__).resolve().parent   # this code dir (cwd of the cfht_align_detectors.py subprocesses)

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(message)s', datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)


def discover_expnums():
    """Find all cfht_EXPNUM folders with results."""
    expnums = []
    for d in sorted(RESULTS_ROOT.iterdir()):
        if d.is_dir() and d.name.startswith('cfht_'):
            try:
                expnum = int(d.name.replace('cfht_', ''))
                expnums.append(expnum)
            except ValueError:
                pass
    return expnums


def has_results(expnum):
    """Check if expnum has any detector results."""
    exp_dir = RESULTS_ROOT / f'cfht_{expnum}'
    if not exp_dir.exists():
        return False
    return any((exp_dir / d).is_dir() for d in exp_dir.iterdir()
               if (exp_dir / d / 'stellar_astrometry.csv').exists())


def create_plots_for_expnum(expnum, run_if_missing=False):
    """
    Create plots for one exposure.

    If run_if_missing=True, run analysis (without plots) first if no results exist.
    """
    import subprocess
    from datetime import datetime

    has_res = has_results(expnum)

    if not has_res:
        if not run_if_missing:
            logger.warning(f"[expnum {expnum:7d}] No results found (use --run-if-missing to analyze)")
            return (expnum, 'skipped', 'No results')
        else:
            logger.info(f"[expnum {expnum:7d}] Running analysis...")
            try:
                log_file = RESULTS_ROOT / f'cfht_{expnum}' / 'solver.log'
                log_file.parent.mkdir(parents=True, exist_ok=True)
                with open(log_file, 'w') as logf:
                    result = subprocess.run(
                        ['conda', 'run', '-n', os.environ.get('BP3M_ENV', 'bp3m-test'), 'python', 'cfht_align_detectors.py',
                         '--expnum', str(expnum)],
                        cwd=SCRIPT_DIR,
                        stdout=logf,
                        stderr=subprocess.STDOUT,
                        text=True,
                        timeout=1800
                    )
                if result.returncode != 0:
                    log_lines = log_file.read_text().split('\n')
                    err = next((l for l in reversed(log_lines) if 'ERROR' in l), 'Unknown error')
                    logger.error(f"[expnum {expnum:7d}] Analysis failed: {err}")
                    return (expnum, 'failed_analysis', err)
            except subprocess.TimeoutExpired:
                logger.error(f"[expnum {expnum:7d}] Analysis timeout")
                return (expnum, 'timeout', 'Analysis timeout')
            except Exception as e:
                logger.error(f"[expnum {expnum:7d}] Analysis error: {e}")
                return (expnum, 'error', str(e))

    # Now create plots for all detectors in this expnum
    try:
        log_file = RESULTS_ROOT / f'cfht_{expnum}' / 'plots.log'
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, 'w') as logf:
            result = subprocess.run(
                ['conda', 'run', '-n', os.environ.get('BP3M_ENV', 'bp3m-test'), 'python', 'cfht_align_detectors.py',
                 '--expnum', str(expnum), '--plot'],
                cwd=SCRIPT_DIR,
                stdout=logf,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=1800
            )
        if result.returncode == 0:
            logger.info(f"[expnum {expnum:7d}] ✓ Plots created")
            return (expnum, 'success', None)
        else:
            log_lines = log_file.read_text().split('\n')
            err = next((l for l in reversed(log_lines) if 'ERROR' in l), 'Unknown error')
            logger.error(f"[expnum {expnum:7d}] Plot creation failed: {err}")
            return (expnum, 'failed', err)
    except subprocess.TimeoutExpired:
        logger.error(f"[expnum {expnum:7d}] Plot timeout")
        return (expnum, 'timeout', 'Plot timeout')
    except Exception as e:
        logger.error(f"[expnum {expnum:7d}] Plot error: {e}")
        return (expnum, 'error', str(e))


def main():
    parser = argparse.ArgumentParser(description='Regenerate CFHT alignment plots',
                                    formatter_class=argparse.RawDescriptionHelpFormatter,
                                    epilog=__doc__)
    parser.add_argument('--expnums', type=int, nargs='+',
                       help='Specific exposure numbers (default: all with results)')
    parser.add_argument('--run-if-missing', action='store_true',
                       help='Run analysis if results don\'t exist (default: skip)')
    parser.add_argument('--nproc', type=int, default=4,
                       help='Number of workers (default: 4)')
    args = parser.parse_args()

    # Discover exposures
    if args.expnums:
        to_process = sorted(args.expnums)
    else:
        to_process = discover_expnums()

    logger.info(f"Creating plots for {len(to_process)} exposures with {args.nproc} workers")
    logger.info("─" * 60)

    with Pool(args.nproc) as pool:
        results = pool.starmap(create_plots_for_expnum,
                              [(e, args.run_if_missing) for e in to_process])

    logger.info("─" * 60)

    success = [r for r in results if r[1] == 'success']
    failed  = [r for r in results if r[1] == 'failed' or r[1] == 'failed_analysis']
    skipped = [r for r in results if r[1] == 'skipped']

    logger.info(f"SUMMARY: {len(success)} created, {len(failed)} failed, {len(skipped)} skipped")

    if failed:
        logger.warning("Failed exposures:")
        for exp, status, msg in failed:
            logger.warning(f"  {exp}: {status}")
        return 1

    return 0


if __name__ == '__main__':
    sys.exit(main())
