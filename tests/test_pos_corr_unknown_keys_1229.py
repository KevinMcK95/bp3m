"""12-29 (audit review 467 item 3): a distortion model with a key this bp3m does not know, or with coefficients that do not fit the
column layout, is refused at load; known keys load as before."""
import inspect
import json
import re

import numpy as np
import pytest

from bp3m import pos_corr_basis as P

SPEC = dict(key='ACS/WFC', filter='F814W', h=1024.0, hm=2048.0, spans=[[2002.0, 2026.0]], knot_yr=8.0, cte=[[0.5], [0.0], 1], phase_K=0,
            n_train=5, note='a record')


def _write(d, spec, extra=0):
    n = P._Model(spec).ncol + extra
    (d / 'basis_ACS_WFC_F814W_t.json').write_text(json.dumps(spec))
    np.savez(d / 'basis_ACS_WFC_F814W_t.npz', bx=np.zeros(n), by=np.zeros(n))
    (d / 'normalization.json').write_text(json.dumps({'keys': {'ACS/WFC/F814W': {'inst_mag0': -10.0}}}))
    return f'{d}:t'


def test_known_keys_load(tmp_path):
    assert list(P.PosCorrBasis(_write(tmp_path, SPEC)).models) == [('ACS/WFC', 'F814W')]


def test_an_unknown_key_is_refused_and_named(tmp_path):
    with pytest.raises(ValueError, match=r'basis_ACS_WFC_F814W_t\.json: unknown key\(s\) cte_new'):
        P.PosCorrBasis(_write(tmp_path, dict(SPEC, cte_new=True)))


@pytest.mark.parametrize('extra', [-1, 1])
def test_coefficients_that_do_not_fit_the_layout_are_refused(tmp_path, extra):
    with pytest.raises(ValueError, match='coefficients, the layout has'):
        P.PosCorrBasis(_write(tmp_path, SPEC, extra))


def test_a_model_per_amplifier_does_not_load_as_a_shared_one(tmp_path):
    four, shared = P._Model(dict(SPEC, cte_amp=True)).ncol, P._Model(SPEC).ncol
    assert four > shared
    with pytest.raises(ValueError, match='coefficients, the layout has'):
        P.PosCorrBasis(_write(tmp_path, SPEC, four - shared))


def test_every_key_the_code_reads_is_listed_as_applied():
    src = inspect.getsource(P._Model) + inspect.getsource(P.PosCorrBasis)
    read = set(re.findall(r"\bspec(?:\.get\(|\[)'(\w+)'", src))
    assert {'cte_amp', 'dm_clamp_hi', 'h'} <= read
    assert read <= P.SPEC_APPLIED and not P.SPEC_APPLIED & P.SPEC_RECORD


def test_an_unknown_key_inside_era_delta_is_refused(tmp_path):
    era = dict(bounds=[2009.0], h=1024.0, w=0.01)
    assert P.PosCorrBasis(_write(tmp_path, dict(SPEC, era_delta=era))).models
    with pytest.raises(ValueError, match=r'unknown key\(s\) in era_delta: slope'):
        P.PosCorrBasis(_write(tmp_path, dict(SPEC, era_delta=dict(era, slope=1.0))))
