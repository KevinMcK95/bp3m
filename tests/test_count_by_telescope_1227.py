"""12-27 (audit review 235 item 3): in a joint run with a ground / Euclid store the per-star detection counts are per
telescope.  Before: a store unit has no meta['telescope'], so _count_used counted it as HST; run_alignment then saw only
'HST', wrote no n_images_used, and n_hst_used held Euclid detections.  The unit's name is its meta['ground_survey'].
Readers that mean 'has any detection used' take n_images_used when the table has it (bp3m.star_flags.n_detections_used)."""
import inspect
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from bp3m.solver import BP3MSolver


def _stub(images, n=5):
    return SimpleNamespace(images=images, gaia_n_hst_used=np.zeros(n, dtype=int), gaia_n_used_by_tel={})


def test_store_unit_is_counted_under_its_survey_not_hst():
    s = _stub({'h1': {}, 'euclid_1_3': {'ground_survey': 'euclid'}, 'cfht_9_2': {'ground_survey': 'cfht'}})
    BP3MSolver._count_used(s, 'h1', np.array([0, 1]))
    BP3MSolver._count_used(s, 'euclid_1_3', np.array([1, 2]))
    BP3MSolver._count_used(s, 'euclid_1_3', np.array([2]))
    BP3MSolver._count_used(s, 'cfht_9_2', np.array([4]))
    assert set(s.gaia_n_used_by_tel) == {'HST', 'EUCLID', 'CFHT'}
    assert s.gaia_n_used_by_tel['HST'].tolist() == [1, 1, 0, 0, 0]          # the Euclid-only star 2 has NO HST detection
    assert s.gaia_n_used_by_tel['EUCLID'].tolist() == [0, 1, 2, 0, 0]
    assert s.gaia_n_used_by_tel['CFHT'].tolist() == [0, 0, 0, 0, 1]
    assert s.gaia_n_hst_used.tolist() == [1, 2, 2, 0, 1]                    # the total (historical name) is unchanged


def test_hst_only_and_jwst_unchanged():
    s = _stub({'h1': {}, 'h2': {'telescope': 'HST'}})
    BP3MSolver._count_used(s, 'h1', np.array([0])); BP3MSolver._count_used(s, 'h2', np.array([0, 3]))
    assert set(s.gaia_n_used_by_tel) == {'HST'} and s.gaia_n_used_by_tel['HST'].tolist() == s.gaia_n_hst_used.tolist()
    s = _stub({'h1': {}, 'j1': {'telescope': 'JWST'}})
    BP3MSolver._count_used(s, 'h1', np.array([0])); BP3MSolver._count_used(s, 'j1', np.array([0, 1]))
    assert s.gaia_n_used_by_tel['JWST'].tolist() == [1, 1, 0, 0, 0] and s.gaia_n_used_by_tel['HST'].tolist() == [1, 0, 0, 0, 0]


def test_reader_helper_takes_all_telescopes_when_the_table_has_them():
    from bp3m.star_flags import n_detections_used
    new = pd.DataFrame({'n_hst_used': [0, 2, 0], 'n_euclid_used': [3, 0, 0], 'n_images_used': [3, 2, 0]})
    assert n_detections_used(new).tolist() == [3, 2, 0]                     # the Euclid-only star is NOT dropped
    old = pd.DataFrame({'n_hst_used': [3, 2, 0]})                           # HST-only tables and tables of older joint runs
    assert n_detections_used(old).tolist() == [3, 2, 0]
    with pytest.raises(KeyError):
        n_detections_used(pd.DataFrame({'x': [1]}))


@pytest.mark.parametrize('mod, fn', [('bp3m.pipeline.run_pop_fit', None), ('bp3m.pipeline.run_pop_fit_rotation', None),
                                     ('bp3m.pipeline.hst_catalog_crossmatch', None), ('bp3m.pipeline.synthetic', None)])
def test_readers_do_not_use_the_hst_count_as_any_detection(mod, fn):
    import importlib, re
    src = inspect.getsource(importlib.import_module(mod))
    bad = [l.strip()[:120] for l in src.splitlines() if re.search(r"n_hst_used['\"]?\]?\s*>\s*0", l) and 'solver.gaia_n_hst_used' not in l]
    assert not bad, bad
