"""j27b (12-11, satres_1211): j06 cross-match (imported, its own code: IN PROJECTION, full 5D d4k propagation at DR4 epoch 2017.5) of the
relaxed TEST extraction satres_1211/extract/<set> into satres_1211/match/<set>_{rows,exp}.parquet.  Gaia tables are read through the
input link satres_1211/gaia -> ../gaia.  Set 'Qv' uses the Q field and the Q thinning of non-calibrator rows.  Never overwrites.
usage: NPROC=8 j27b_satres_match.py <set>"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import j06_match as M

SAT = M.RUN / 'satres_1211'


def main():
    if not (SAT / 'gaia').exists():
        (SAT / 'gaia').symlink_to(M.RUN / 'gaia')       # input link only
    M.RUN = SAT
    M.FIELD['Qv'] = M.FIELD['Q']; M.THIN['Qv'] = M.THIN['Q']
    M.main()


if __name__ == '__main__':
    main()
