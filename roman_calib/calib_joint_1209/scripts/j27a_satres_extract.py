"""j27a (12-11, satres_1211, user-approved read-only diagnostic): RELAXED extraction of the held-out TEST detector-exposures of sets
L (SPLIT_L_1209b), M (SPLIT_M_1209) and Qv (SPLIT_Q_1210 TEST visits) into a NEW tree satres_1211/extract/<set>/ -- identical to j05
(imported, its own code) EXCEPT that the SATURATED DQ bit (image_flags & 2) is ALLOWED (IMG_BAD minus bit 2; JUMP_DET and WARM were
already allowed).  No bright cut exists at this stage (it is applied in jprep).  Nothing existing is read for writing or changed;
catalogues are provenance-checked (j05 calls roman_provenance.check_catalog per catalogue).
usage: NPROC=8 j27a_satres_extract.py L,M,Qv     -> satres_1211/extract/<set>/<dataset>.parquet + satres_1211/extract/<set>_hdr.parquet"""
import os, sys, time
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import j05_extract as J

SAT = J.RUN / 'satres_1211'
SPLIT = {'L': ('L', 'SPLIT_L_1209b.csv'), 'M': ('M', 'SPLIT_M_1209.csv'), 'Qv': ('Q', 'SPLIT_Q_1210.csv')}


def main():
    sets = sys.argv[1].split(','); nproc = int(os.environ.get('NPROC', 8))
    SAT.mkdir(exist_ok=True)
    if not (SAT / 'gaia').exists():
        (SAT / 'gaia').symlink_to(J.RUN / 'gaia')       # input link only (Gaia cones / tables)
    J.RUN = SAT                                         # j05.process writes RUN/extract/<s>/<ds>.parquet (never overwrites)
    J.IMG_BAD = J.IMG_BAD & ~2                          # SATURATED allowed (the only change)
    J.DIRS['Qv'] = J.DIRS['Q']; J.FRAC['Qv'] = J.FRAC['Q']
    J.BAD07 = J.wfi07_bad(); J.V0 = J.vframe_centre()
    print(f'{time.strftime("%F %T")} satres extract: IMG_BAD {J.IMG_BAD:#x}; V0 {J.V0}', flush=True)
    import multiprocessing as mp
    for s in sets:
        base, sp = SPLIT[s]
        hp = SAT / 'extract' / f'{s}_hdr.parquet'
        if hp.exists():
            raise SystemExit(f'{hp} exists (never overwrite)')
        S = pd.read_csv(J.CAL / sp, dtype={'visit_id': str}); S['pfield'] = S.pfield.astype(object).where(S.pfield.notna(), '')
        S = S[S.role == 'TEST']
        J.GAIA.clear(); J.GAIA[s] = J.gaia_tree(J.cone_of(base, ''))
        hd = J.run([(s, r) for r in S.to_dict('records')], nproc, mp)
        H = pd.DataFrame(hd); H.to_parquet(hp, index=False)
        print(f'{time.strftime("%F %T")} {s}: {len(H)} TEST detector-exposures, kept {H.n_kept.sum():,} of {H.n_clean.sum():,} clean (SATURATED allowed)', flush=True)


if __name__ == '__main__':
    main()
