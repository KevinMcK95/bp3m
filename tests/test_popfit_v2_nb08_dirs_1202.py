"""12-02: the pop-fit v2 member plot (plot_members_nb08) of a suffixed / DR4 chain must read and write ONLY that chain's
directories (job 824: the Leo I DR4 pop-fit v2 re-drew -- overwrote -- the bare DR3 BP3M_pop_fit_v2_results plot)."""
import os
from pathlib import Path


def test_default_popfit_dir_follows_v1_name(tmp_path, monkeypatch):
    import bp3m.pipeline.plot_members_nb08 as P
    F = tmp_path / 'Fld'
    for d in ('BP3M_results', 'BP3M_results_x_dr4', 'BP3M_pop_fit_v2_results', 'BP3M_pop_fit_v2_results_x_dr4'):
        (F / d).mkdir(parents=True)
    seen = {}

    def fake_read_csv(path, **k):
        seen['popfit'] = Path(path).parent.name
        raise RuntimeError('stop')
    monkeypatch.setattr(P.pd, 'read_csv', fake_read_csv)
    try:
        P.plot_popfit_members(tmp_path, 'Fld', v1_name='BP3M_results_x_dr4')
    except RuntimeError:
        pass
    assert seen['popfit'] == 'BP3M_pop_fit_v2_results_x_dr4'


def test_build_master_uses_named_chain(tmp_path, monkeypatch):
    import bp3m.pipeline.plot_members_nb08 as P
    import bp3m.pipeline.run_pop_fit_v2 as V
    F = tmp_path / 'Fld'; (F / 'BP3M_results_x_dr4').mkdir(parents=True)
    got = {}

    def fake_load(field_dir, gaia_source='v2', v2_name=None, xmatch_name=None):
        got.update(v2=v2_name, xmatch=xmatch_name); raise RuntimeError('stop')
    monkeypatch.setattr(V, '_load_catalog', fake_load)
    try:
        P.build_master(F, 'BP3M_results_x_dr4')
    except RuntimeError:
        pass
    assert got == {'v2': 'BP3M_v2_results_x_dr4', 'xmatch': 'hst_xmatch_x_dr4'}


def test_popfit_v2_main_passes_v1_name():
    src = (Path(__file__).parents[1] / 'bp3m' / 'pipeline' / 'run_pop_fit_v2.py').read_text()
    assert "plot_popfit_members(_arg('--output_dir', '.'), _arg('--name'), v1_name=_arg('--bp3m_results_name'))" in src
