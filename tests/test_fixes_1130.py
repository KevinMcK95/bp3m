"""11-30 (user): Gaia field modes are a REQUIREMENT for every Gaia model with a correlated field term (v3 model copies, the v3j2cand
package: its per-star covariance excludes the mid / large field GP).  Hard error unless explicitly opted out (recorded)."""
import contextlib
import io
from pathlib import Path

import pytest

from bp3m import gaia_model as GM

ROOT = Path(__file__).resolve().parents[1]


def _run(f):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            out = f()
        except SystemExit as e:
            out = e
    return out, buf.getvalue()


@pytest.fixture
def v3copy(monkeypatch):
    from bp3m import gaia_package as GP
    monkeypatch.setattr(GP, 'active', lambda: False)
    monkeypatch.setattr(GM, 'model_copy', lambda: 'v3real4c')
    monkeypatch.delenv(GM.ENV_NO_MODES, raising=False)
    monkeypatch.setenv(GM.ENV, 'cov=as_given;floor=none;zp=l21')
    return monkeypatch


def test_missing_modes_is_a_hard_error(v3copy):
    assert GM.has_field_term() and GM.field_modes_status() == 'MISSING'
    out, _ = _run(lambda: GM.require_field_modes('bp3m-pop-fit'))
    assert isinstance(out, SystemExit) and '--gaia_field_modes' in str(out) and '--no_gaia_field_modes' in str(out)


def test_opt_out_is_explicit_and_loud(v3copy):
    v3copy.setenv(GM.ENV_NO_MODES, '1')
    out, log = _run(lambda: GM.require_field_modes('s'))
    assert out.startswith('opted out') and 'WARNING' in log and 'not for science' in log


def test_modes_set_meets_the_requirement(v3copy, tmp_path):
    v3copy.setenv(GM.ENV, f'cov=as_given;floor=none;zp=l21;modes={tmp_path / "m.npz"}')
    assert GM.require_field_modes('s') == 'met'


def test_legacy_models_have_no_field_term(monkeypatch):
    from bp3m import gaia_package as GP
    monkeypatch.setattr(GP, 'active', lambda: False)
    monkeypatch.setattr(GM, 'model_copy', lambda: None)
    monkeypatch.delenv(GM.ENV_NO_MODES, raising=False)
    assert not GM.has_field_term() and GM.require_field_modes('s').startswith('n/a')


def test_package_terms_decide(monkeypatch):
    from bp3m import gaia_package as GP

    class P:
        def __init__(self, terms):
            self.manifest = {'terms': terms}
    monkeypatch.setattr(GP, 'active', lambda: True)
    monkeypatch.setattr(GP, 'load', lambda: P(['k_law.real4c6', 'kernel.short', 'kernel.mid', 'kernel.large']))
    assert GM.has_field_term()
    monkeypatch.setattr(GP, 'load', lambda: P(['k_law.real4c6', 'kernel.short']))
    assert not GM.has_field_term()


def test_real_v3j2cand_manifest_has_the_field_term():
    import json
    man = Path('/bootes_raid6/users/kmckinnon/bp3m/pop_fit_review/freeze_v3j2cand_1.1/manifest.json')
    if not man.exists():
        pytest.skip('package not on this host')
    M = json.loads(man.read_text())
    assert {'kernel.mid', 'kernel.large'} <= set(M['terms']) and 'excludes the mid / large field GP' in M['outputs']['cov']


def test_resolve_inherited_enforces_it():
    import inspect
    src = inspect.getsource(GM.resolve_inherited)
    assert 'require_field_modes(stage)' in src


def test_provenance_records_the_status(v3copy):
    v3copy.setattr(GM, 'override_files', lambda: ['x.csv'])
    v3copy.setattr(GM, 'files_md5', lambda f: 'md5')
    v3copy.setattr(GM, 'package_provenance', lambda: None)
    assert GM.provenance()['gaia_field_modes_required'] == 'MISSING'
    v3copy.setenv(GM.ENV_NO_MODES, '1')
    assert GM.provenance()['gaia_field_modes_required'].startswith('opted out')


def test_opt_out_env_is_classified():
    from bp3m.run_provenance import MANAGED_ENV
    assert 'BP3M_NO_GAIA_FIELD_MODES' in MANAGED_ENV


def test_entry_points_carry_the_switch():
    run = (ROOT / 'bp3m_run.py').read_text()
    assert "'--no_gaia_field_modes'" in run and "_gm_require_modes(\"bp3m_run\")" in run
    assert "--gaia_field_modes is required (user 11-30)" in run
    # Gaia + Euclid (no HST): field modes allowed, built on the full field table
    refusal = run[run.index("for _k in ('fit_indv_images_only'"):].split('\n', 1)[0]
    assert 'gaia_field_modes' not in refusal and '_imgs = None' in run
    for f in ('bp3m/pipeline/run_pop_fit.py', 'bp3m/pipeline/run_iterate_v2.py'):
        s = (ROOT / f).read_text()
        assert "'--no_gaia_field_modes'" in s and "environ['BP3M_NO_GAIA_FIELD_MODES'] = '1'" in s, f
