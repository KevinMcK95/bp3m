"""11-27 bp3m.hst_prior: per-detector prior widths measured with the GDC correction (v13c priorC)."""
import json, os, tempfile
import pytest
from bp3m import hst_prior as P
from bp3m.instrument_config import get_instrument_config

F = '/home/jupyter-kmckinnon/data_bootes/hst_dist_corr/ml/v13a/v13cA/priorC/bp3m_prior_widths_v13c_8p.json'
V13 = '/home/jupyter-kmckinnon/data_bootes/hst_dist_corr/ml/v13a/v13cA/models_v13a_pinned_dmclamp:v13a'
REF = 'prior:/home/jupyter-kmckinnon/data_bootes/hst_dist_corr/ml/v13a/v13cA/priorC/rows8f_prior_model_v13c_g8.json'
OLDREF = 'prior:/home/jupyter-kmckinnon/data_bootes/hst_dist_corr/ml/v5oct/optionC/prior_model.json'


def test_off_unchanged():
    P.set_model(None)
    a = get_instrument_config('ACS', 'WFC'); assert a['sigma_skew'] == 1e-4 and a['sigma_rot_deg'] == 0.03


def test_overlay_per_detector():
    P.set_model(F)
    a = get_instrument_config('ACS', 'WFC'); u = get_instrument_config('WFC3', 'UVIS'); ir = get_instrument_config('WFC3', 'IR')
    assert (a['sigma_skew'], a['sigma_scale'], a['sigma_chip_px'], a['sigma_rot_deg']) == (1e-5, 1e-5, 0.022, 0.03)
    assert (u['sigma_skew'], u['sigma_scale'], u['sigma_chip_px'], u['sigma_rot_deg']) == (2e-5, 2e-5, 0.020, 0.03)
    assert a['sigma_skew_corrected'] == 1e-5
    P.set_model(None); assert get_instrument_config('WFC3', 'IR') == ir   # uncovered detector untouched
    P.set_model(None)


def test_consistency_check():
    P.set_model(F)
    P.check_consistent(f'{V13}#gauge=affine8,gauge_ref={REF}')
    for bad in (None, V13, f'{V13}#gauge=affine8,gauge_ref={OLDREF}',
                f'/home/jupyter-kmckinnon/data_bootes/hst_dist_corr/ml/v12j2b/v7dJ2c/models_v7dJ2c_pinned_dmclamp:v7dJ2c#gauge=affine8,gauge_ref={REF}'):
        with pytest.raises(ValueError):
            P.check_consistent(bad)
    P.set_model(None)


def test_bad_file():
    d = tempfile.mkdtemp(dir='/tmp/claude-22155/-bootes-raid6-users-kmckinnon-claude-bp3m/5aa187c6-5099-4e12-bb94-f0f6c4167d22/scratchpad')
    p = os.path.join(d, 'b.json'); s = json.load(open(F)); del s['per_det']['ACS/WFC']['sigma_chip_px']; json.dump(s, open(p, 'w'))
    with pytest.raises(ValueError):
        P.set_model(p)
    P.set_model(None)
