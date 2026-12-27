"""12-27 (audit review 236 item 2, JWST part): a joint run asked for with a second image telescope (JWST) whose images are
not among the loaded ones stops; before, the solve went on with HST alone under the joint name."""
import pytest
from bp3m.pipeline.run_alignment import require_image_telescopes


def test_missing_requested_telescope_is_an_error():
    imgs = {'h1': {}, 'h2': {'telescope': 'HST'}}
    with pytest.raises(RuntimeError, match='JWST'):
        require_image_telescopes(imgs, ['HST', 'JWST'])


def test_present_or_not_requested_passes():
    require_image_telescopes({'h1': {}, 'j1': {'telescope': 'JWST'}}, ['HST', 'JWST'])
    require_image_telescopes({'h1': {}}, ['HST'])
    require_image_telescopes({'h1': {}}, None)          # callers that do not say (single-image fits): unchanged


def test_hst_requested_and_absent_is_an_error_too():
    with pytest.raises(RuntimeError, match='HST'):
        require_image_telescopes({'j1': {'telescope': 'JWST'}}, ['HST', 'JWST'])


def test_v1_image_names_give_the_telescopes_a_v2_must_load():
    from bp3m.pipeline.run_alignment import telescopes_of_image_names
    assert telescopes_of_image_names(['j8c051t9q_hi', 'icdc03m8q', 'jw01334001001_02101_00001_nrca1']) == ['HST', 'JWST']
    assert telescopes_of_image_names(['j8c051t9q', 'euclid_2424_3']) == ['HST']          # store units are not image telescopes
    assert telescopes_of_image_names(['jw01334001001_02101_00001__expo']) == ['JWST']
    assert telescopes_of_image_names([]) == []


def test_pop_fit_calls_the_check_on_the_v1_image_set():
    import inspect
    from bp3m.pipeline import run_pop_fit
    src = inspect.getsource(run_pop_fit)
    assert 'require_image_telescopes(imgs, telescopes_of_image_names(v1_image_names))' in src


def test_pop_fit_records_the_v1_images_not_loaded():
    import inspect
    from bp3m.pipeline import run_pop_fit
    src = inspect.getsource(run_pop_fit)
    assert "'v1_images_not_loaded': list(locals().get('_v1_gone') or [])" in src and "'n_v1_images_not_loaded'" in src


def test_v2_alignment_requires_the_v1_image_telescopes():
    """12-27 (audit review 241; found while preparing the HST + JWST test): the v2 alignment (bp3m-v2: run_iterate_v2 ->
    run_alignment_v2, images from the master catalogue) had no check against its v1's images at all."""
    import inspect
    from bp3m.pipeline import run_alignment_v2 as v2, run_iterate_v2 as it
    sig = inspect.signature(v2.run_alignment_v2)
    assert 'require_telescopes' in sig.parameters and sig.parameters['require_telescopes'].default is None
    assert 'require_image_telescopes(imgs, require_telescopes)' in inspect.getsource(v2.run_alignment_v2)
    assert "require_telescopes=telescopes_of_image_names(_v1_cfg.get('image_names'))" in inspect.getsource(it)
