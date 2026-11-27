"""11-27 (user): fail loudly on an unparsed '#' suffix; v7+ learned corrections require the gauge wrapper with a reference."""
import pytest
from bp3m.pos_corr_gauge import split_spec
from bp3m.pos_corr_basis import requires_gauge, make_pos_corr, PosCorrBasis

ML = '/home/jupyter-kmckinnon/data_bootes/hst_dist_corr/ml'
V13 = f'{ML}/v13a/v13cA/models_v13a_pinned_dmclamp:v13a'
PRIOR = f'{ML}/v5oct/optionC/prior_model.json'


def test_split_spec_strict():
    assert split_spec('D:T') == ('D:T', None)
    assert split_spec('D:T#gauge=affine8') == ('D:T', 'affine8')
    assert split_spec('D:T#gauge=affine8,gauge_ref=prior:P', with_ref=True) == ('D:T', 'affine8', 'prior:P')
    assert split_spec('D:T#gauge=none') == ('D:T', None)
    for bad in ('D:T#', 'D:T#gauge', 'D:T#gauge=affine8,', 'D:T#gauge=affine8,gauge_rf=prior:P', 'D:T#foo=1',
                'D:T#gauge=affine7', 'D:T#gauge_ref=prior:P'):
        with pytest.raises(ValueError):
            split_spec(bad, with_ref=True)


def test_requires_gauge_family():
    for d in ('v7d/models_v7d', 'v7x/models_v7dX_pinned', 'v7r3b/models_v7dR_pinned', 'v12j2b/v7dJ2c/models_v7dJ2c_pinned',
              'v13a/v13cA/models_v13a_pinned_dmclamp', 'v10/e1/models_star'):
        assert requires_gauge(f'{ML}/{d}:tag'), d
        assert requires_gauge(f'{ML}/{d}:tag+mlp:/x/y'), d
    for d in ('v6/basis_v6/models_C_r2', 'v4/basis3e/models_C_r2', 'v5oct/models'):
        assert not requires_gauge(f'{ML}/{d}:tag'), d


def test_basis_rejects_suffix():
    with pytest.raises(ValueError):
        PosCorrBasis(V13 + '#gauge=affine8')


def test_v13_requires_gauge_and_ref():
    for bad in (V13, V13 + '#gauge=affine8'):
        with pytest.raises(ValueError):
            make_pos_corr(bad)
    m = make_pos_corr(V13 + f'#gauge=affine8,gauge_ref=prior:{PRIOR}')
    assert type(m).__name__ == 'GaugeFixedPosCorr'
    m0 = make_pos_corr(V13 + '#gauge=none')          # explicit opt-out: the bare model, with a warning
    assert type(m0).__name__ == 'PosCorrBasis'


def test_old_model_unchanged():
    m = make_pos_corr(f'{ML}/v6/basis_v6/models_C_r2')
    assert type(m).__name__ == 'PosCorrBasis'
