"""12-27 (audit reviews 242 item 4, 238 item 3): the v2 step skips an image whose files are missing with, at most, a printed line; v2's
run_config now names the v1 images it did not load, as the pop fit's does."""
import inspect


def test_images_of_v1_not_loaded():
    from bp3m.pipeline.run_alignment import v1_images_not_loaded as f
    v1 = ['jx01abq_hi', 'jx01abq_lo', 'jx02abq', 'jx03abq_hi', 'jw01305003001_02101_00001_nrca1', 'euclid_1_2']
    assert f(v1, ['jx01abq_lo', 'jx03abq']) == ['jw01305003001_02101_00001_nrca1', 'jx02abq']     # by exposure; store units are not images
    assert f(v1, [n for n in v1]) == [] and f(None, ['a']) is None                                 # None: v1 has no list = not known


def test_v2_is_given_the_v1_list_and_writes_it():
    # weak test (source reading): the two ends of the wire
    from bp3m.pipeline import run_alignment_v2 as V, run_iterate_v2 as I
    assert 'v1_image_names' in inspect.signature(V.run_alignment_v2).parameters
    s = inspect.getsource(V); assert '"v1_images_not_loaded"' in s and '"n_v1_images_not_loaded"' in s
    assert "v1_image_names=_v1_cfg.get('image_names')" in inspect.getsource(I)


def test_hst_detections_guard():
    # audit reviews 235, 236: joint tables written before 12-27 count every telescope in n_hst_used and have no n_images_used
    import pandas as pd, pytest
    from bp3m.star_flags import n_hst_detections as f
    assert f(pd.DataFrame({'n_hst_used': [2, 0]})).tolist() == [2, 0]                                                # HST only
    assert f(pd.DataFrame({'n_hst_used': [2, 0], 'n_images_used': [5, 3], 'euclid_tier': ['a', 'b']})).tolist() == [2, 0]     # new joint table
    for c in ('euclid_tier', 'cfht_tier', 'lsst_tier', 'delve_tier'):
        with pytest.raises(ValueError, match=c):
            f(pd.DataFrame({'n_hst_used': [2, 0], c: ['a', 'b']}))


def test_the_readme_states_what_the_columns_count():
    from pathlib import Path
    s = (Path(__file__).resolve().parents[1] / 'README.md').read_text()
    for c in ('n_hst_used', 'n_images_used', 'n_hst_alignment', 'n_det_chi2', 'chi2_hst_red'):
        assert f'| `{c}`' in s, c
