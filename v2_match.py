"""11-18 (src_1118_ev2): the Euclid + HST v2 matching pass of one field (bp3m.pipeline.euclid_v2.v2_match).
Usage: PYTHONPATH=<snapshot> python v2_match.py FIELD V1_RESULTS_DIR STORE_ROOT V1_TAG OUT_TAG MODE [POS_CORR_MODEL]
MODE: write (products into the field, new files only) | dry (nothing written; summary to stdout) | blind (Gaia stars hidden; nothing written)"""
import sys, json, pickle
from pathlib import Path
from bp3m.pipeline.euclid_store import EuclidStore
from bp3m.pipeline import euclid_v2 as ev2
F, V1, root, tag1, tag2, mode = sys.argv[1:7]; pcm = sys.argv[7] if len(sys.argv) > 7 else None
GH = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/GaiaHub_results')
st = EuclidStore(root, tag=tag1)
if mode == 'write':
    hst = GH / F / 'HST' / 'mastDownload' / 'HST'
    assert not list(hst.glob(f'*/matched_euclid_{tag2}.csv')), f'euclid_{tag2} products exist (new files only)'
r = ev2.v2_match(GH / F, GH / F / V1, st, tag2, pos_corr_model=pcm, pos_err_floor=0.01, blind_gaia=(mode == 'blind'), write=(mode == 'write'))
out = Path(sys.argv[8]) if len(sys.argv) > 8 else None
if out is not None:
    out.mkdir(parents=True, exist_ok=True)
    pickle.dump({k: v for k, v in r.items() if k in ('summary', 'links', 'truth_h', 'truth_e', 'ES', 'H_c', 'IMG', 'P', 'PE', 'RE', 'sid', 'HDk')}, open(out / f'v2_{mode}.pkl', 'wb'))
print('SUMMARY', json.dumps({k: v for k, v in r['summary'].items() if k not in ('images', 'chance', 'hst2_reach', 'hst3_reach')}, default=str))
