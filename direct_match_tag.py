"""11-17 (src_1117_eanchor): direct HST x Euclid match of a MAIN field against a calibrated store, tagged label (new files
matched_euclid_<TAG>* only) -- runs_1115/ufd_t11/direct_match_tag.py plus an optional image list.  With BP3M_EUCLID_ANCHOR=1 in the
environment the Euclid anchor stage runs first (bp3m.pipeline.euclid_anchor; README_eanchor.txt).
Usage: PYTHONPATH=<snapshot> python direct_match_tag.py FIELD STORE_ROOT TAG [IMAGE ...]"""
import sys
from pathlib import Path
from bp3m.pipeline.euclid_store import EuclidStore
from bp3m.pipeline.cross_match_direct import run_direct_match
F, root, tag = sys.argv[1], sys.argv[2], sys.argv[3]; GH = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/GaiaHub_results')
imgs = set(sys.argv[4:]) or None
assert '_fs_' not in F and tag
st = EuclidStore(root, tag=tag); print('label', st.label, 'floor', st.pos_floor_mas, 'images', sorted(imgs) if imgs else 'all')
run_direct_match(st, GH, F, images=imgs)
