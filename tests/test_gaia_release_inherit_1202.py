"""12-02 (user): downstream stages (bp3m-v2, pop fits v1 / v2 / rotation, CTE, egsf, standalone cross-match) run on the Gaia
release their upstream alignment recorded in run_config.json, unless the user explicitly asks for one (then it must agree);
with no upstream named they pick the release's own chain (BP3M_results_dr4 -> BP3M_v2_results_dr4 / hst_xmatch_dr4)."""
import json

import pytest


def _env(monkeypatch, rel=None):
    for k in ('BP3M_GAIA_RELEASE', 'BP3M_GAIA_MODEL', 'BP3M_GAIA_FILES'):
        monkeypatch.delenv(k, raising=False)
    if rel:
        monkeypatch.setenv('BP3M_GAIA_RELEASE', rel)


def test_adopt_upstream(monkeypatch):
    from bp3m import gaia_release as GR
    _env(monkeypatch)
    assert GR.adopt_upstream({'gaia_release': 'dr4'}, 's', 'up').name == 'dr4' and GR.current().name == 'dr4'
    _env(monkeypatch)
    assert GR.adopt_upstream({'image_names': []}, 's', 'up').name == 'dr3'          # pre-12-02 run_config = DR3
    assert GR.current().name == 'dr3'
    _env(monkeypatch, 'dr3')
    with pytest.raises(SystemExit):
        GR.adopt_upstream({'gaia_release': 'dr4'}, 's', 'up')                        # explicit request must agree
    _env(monkeypatch, 'dr4')
    assert GR.adopt_upstream({'gaia_release': 'dr4'}, 's', 'up').name == 'dr4'
    _env(monkeypatch, 'dr3')
    assert GR.adopt_upstream(None, 's', 'up').name == 'dr3'                          # no upstream: unchanged


def test_default_upstream(monkeypatch, tmp_path):
    from bp3m import gaia_release as GR
    (tmp_path / 'BP3M_results').mkdir()
    _env(monkeypatch)
    assert GR.default_upstream(tmp_path) == 'BP3M_results'                           # only DR3 exists
    (tmp_path / 'BP3M_results_dr4').mkdir()
    assert GR.default_upstream(tmp_path) == 'BP3M_results_dr4'                       # both: the default release (DR4)
    _env(monkeypatch, 'dr3')
    assert GR.default_upstream(tmp_path) == 'BP3M_results'                           # explicit release picks its own
    assert GR.default_upstream(tmp_path, 'BP3M_indv_results') == 'BP3M_indv_results'
    _env(monkeypatch, 'dr4')
    assert GR.default_upstream(tmp_path, 'BP3M_indv_results') == 'BP3M_indv_results_dr4'


def test_result_dirs_chain(monkeypatch, tmp_path):
    from bp3m.pipeline import result_dirs as RD
    _env(monkeypatch)
    try:
        d = RD.set_from_v1('BP3M_results_dr4')
        assert (d['v1'], d['v2'], d['xmatch']) == ('BP3M_results_dr4', 'BP3M_v2_results_dr4', 'hst_xmatch_dr4')
        RD.reset(); (tmp_path / 'BP3M_results_dr4').mkdir()
        assert RD.ensure_for_field(tmp_path)['v2'] == 'BP3M_v2_results_dr4'          # standalone CTE: the release's chain
        RD.set_from_v1('BP3M_results')
        assert RD.ensure_for_field(tmp_path)['v2'] == 'BP3M_v2_results'              # an explicitly set chain is kept
    finally:
        RD.reset()


def test_inherited_files_adopt_release(monkeypatch):
    from bp3m import gaia_release as GR
    from bp3m.gaia_model import resolve_inherited_files
    _env(monkeypatch)
    resolve_inherited_files(None, {'gaia_release': 'dr4'}, 'bp3m-pop-fit', 'BP3M_results_dr4')
    assert GR.current().name == 'dr4'
    _env(monkeypatch, 'dr4')
    with pytest.raises(SystemExit):
        resolve_inherited_files(None, {}, 'bp3m-pop-fit', 'BP3M_results')            # DR3 v1 with DR4 requested


def test_popfit_v2_names(monkeypatch, tmp_path):
    from bp3m.pipeline.run_pop_fit_v2 import _v2_names
    from bp3m.pipeline import result_dirs as RD
    _env(monkeypatch)
    try:
        (tmp_path / 'BP3M_results_dr4').mkdir()
        n = _v2_names(tmp_path)
        assert (n['v2'], n['xmatch'], n['sfx']) == ('BP3M_v2_results_dr4', 'hst_xmatch_dr4', '_dr4')
        n = _v2_names(tmp_path, 'BP3M_results')
        assert (n['v2'], n['xmatch'], n['sfx']) == ('BP3M_v2_results', 'hst_xmatch', '')
    finally:
        RD.reset()


def test_indv_fallback_refuses_other_release(monkeypatch, tmp_path):
    """An indv fit made on another Gaia release is never used (v2 demoted-image fallback)."""
    import bp3m.pipeline.hst_catalog_crossmatch as HX
    _env(monkeypatch, 'dr4')
    d = tmp_path / 'BP3M_indv_results_dr4' / 'img1'; d.mkdir(parents=True)
    (d / 'run_config.json').write_text(json.dumps({'gaia_release': 'dr3'}))
    fn = [getattr(HX, n) for n in dir(HX) if n.startswith('_load_indv') or n.startswith('_indv_')]
    fn = [f for f in fn if callable(f) and 'sub_name' in f.__code__.co_varnames[:f.__code__.co_argcount]]
    assert fn, 'indv loader not found'
    f = fn[0]
    kw = {a: None for a in f.__code__.co_varnames[:f.__code__.co_argcount]}
    kw.update(field_dir=tmp_path, sub_name='img1', hst_root=tmp_path / 'HST')
    kw = {k: v for k, v in kw.items() if k in f.__code__.co_varnames[:f.__code__.co_argcount]}
    assert f(**kw) is None
