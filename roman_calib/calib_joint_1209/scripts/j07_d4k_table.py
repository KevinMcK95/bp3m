"""j07: the d4k 0.9.0-provisional Gaia table of a Roman cone, built by the Euclid d4k09 builder ground_xycal/gxy/gaia_big_d4k.py (imported
read-only, by path; NOT edited) with its root redirected to calib_joint_1209/gaia (the cone layout gaia/<field>/Gaia_dr4/ matches).
So: bp3m.gaia_d4k.build_copy (d4k rows: tpb + d4k mean plx + zp_star, pm - mean_pm, glide kept; 5x5 = catalogue position block + d4k
(pm, plx) block + cross x k; excluded_* rows RAW, never calibrators), q0 annotation, cal = q0 calibrator AND d4k_status == 'd4k', field
modes (bp3m.gaia_d4k.build_field_modes, spacing D4K_MODES_SPACING_DEG).  No inflation anywhere.  Output gaia/<field>/gaia_d4k09.parquet +
meta_d4k09.json; never overwrites.
Env: BP3M_GAIA_RELEASE=dr4, BP3M_GAIA_D4K_PACKAGE=<freeze dir>, GAIA_DR4_ROOT.  usage: j07_d4k_table.py <field> [--no_modes]"""
import sys, os, importlib.util
from pathlib import Path

RUN = Path(__file__).resolve().parent.parent
SRC = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/ground_xycal/gxy/gaia_big_d4k.py')
spec = importlib.util.spec_from_file_location('gaia_big_d4k_ro', SRC); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
M.BIG = RUN / 'gaia'
if __name__ == '__main__':
    a = sys.argv[1:]
    M.main(a[0], 'd4k09', modes='--no_modes' not in a)
