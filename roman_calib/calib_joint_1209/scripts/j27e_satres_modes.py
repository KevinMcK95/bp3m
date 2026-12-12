"""j27e (12-12, satres_1211): d4k Gaia field modes for roman_LMC_QM covering the satres TEST Gaia keys (incl. the SATURATED-only stars that
the production subset mode file gaia/roman_LMC_QM/modes_roman.npz lacks: satres_resid_M failed on 71 such sources).  j07b_modes_subset
VERBATIM with RUN = satres_1211 (writes satres_1211/gaia/roman_LMC_QM/modes_roman.npz; the production file is untouched); sources = union of
the satres match keys (M, Qv) and the production match keys (M, Q: given as ../../match/<set>, i.e. <calib>/match/<set>_rows.parquet), so
every production source stays represented.  The truncated basis depends on the source set (j07b docstring): a diagnostic-only mode file."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import j07b_modes_subset as B
B.RUN = Path(__file__).resolve().parent.parent / 'satres_1211'
sys.argv = [sys.argv[0], 'roman_LMC_QM', '0.03', 'M', 'Qv', '../../match/M', '../../match/Q']
B.main()
