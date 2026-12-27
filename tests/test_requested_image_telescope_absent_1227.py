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
