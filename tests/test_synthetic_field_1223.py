"""Audit YS-02 (12-23): synthetic field folders are marked, need consent, and are refused next to real results."""
import json
import pytest
from bp3m import synthetic_field as SF


def _field(tmp_path, marker=True):
    f = tmp_path / 'root' / 'synth_A'; f.mkdir(parents=True)
    if marker:
        (f / SF.MARKER).write_text(json.dumps({'synthetic': True, 'generator': 'test', 'seed': 3}))
    return f


def test_normal_field_normal_run(tmp_path):
    f = _field(tmp_path, marker=False)
    assert SF.guard(f, 's', environ={}) is None and SF.record(f) == {}
    assert SF.record_for_output(f / 'BP3M_results_dr4', environ={}) == {}


def test_marker_without_consent_stops(tmp_path):
    with pytest.raises(SystemExit, match='SYNTHETIC field'):
        SF.guard(_field(tmp_path), 's', environ={})


def test_consent_without_marker_stops(tmp_path):
    with pytest.raises(SystemExit, match='never'):
        SF.guard(_field(tmp_path, marker=False), 's', environ={SF.ENV: '1'})


def test_permitted_run_and_record(tmp_path):
    f = _field(tmp_path); env = {SF.ENV: '1'}
    assert SF.guard(f, 's', environ=env)['seed'] == 3
    for out in (f / 'BP3M_results_x_dr4', f / 'BP3M_indv_results_x_dr4' / 'img1'):
        out.mkdir(parents=True)
        rec = SF.record_for_output(out, environ=env)
        assert rec['synthetic'] is True and rec['synthetic_marker']['generator'] == 'test'
    with pytest.raises(SystemExit):
        SF.record_for_output(f / 'BP3M_results_x_dr4', environ={})          # marker above, no consent


def test_refused_next_to_real_results(tmp_path):
    f = _field(tmp_path); env = {SF.ENV: '1'}
    (f / 'BP3M_results_dr4').mkdir(); (f / 'BP3M_results_dr4' / 'run_config.json').write_text('{"poly_order": 1}')
    with pytest.raises(SystemExit, match='not marked synthetic'):
        SF.guard(f, 's', environ=env)
    (f / 'BP3M_results_dr4' / 'run_config.json').write_text('{"poly_order": 1, "synthetic": true}')
    assert SF.guard(f, 's', environ=env) is not None
    d = f / 'BP3M_indv_results_dr4' / 'img1'; d.mkdir(parents=True); (d / 'run_config.json').write_text('{}')
    with pytest.raises(SystemExit, match='not marked synthetic'):
        SF.guard(f, 's', environ=env)


def test_refused_under_a_production_root(tmp_path):
    f = _field(tmp_path)
    with pytest.raises(SystemExit, match='production root'):
        SF.guard(f, 's', environ={SF.ENV: '1', SF.ROOTS_ENV: str(tmp_path / 'root')})
    assert SF.guard(f, 's', environ={SF.ENV: '1', SF.ROOTS_ENV: str(tmp_path / 'elsewhere')}) is not None


def test_bad_marker_is_an_error(tmp_path):
    f = _field(tmp_path, marker=False); (f / SF.MARKER).write_text('{"synthetic": "yes"}')
    with pytest.raises(SystemExit, match='must be a JSON object'):
        SF.guard(f, 's', environ={})


def test_later_stage_record_check():
    SF.check_record({'synthetic': True}, 's', 'up', environ={SF.ENV: '1'})
    SF.check_record({}, 's', 'up', environ={})
    SF.check_record(None, 's', 'up', environ={})
    with pytest.raises(SystemExit, match='SYNTHETIC'):
        SF.check_record({'synthetic': True}, 's', 'up', environ={})
    with pytest.raises(SystemExit, match='not marked synthetic'):
        SF.check_record({}, 's', 'up', environ={SF.ENV: '1'})


def test_conditional_solve_call_matches_its_signature():
    """Audit YS-02: bp3m_run passed 8 keywords run_conditional_solve never accepted (TypeError at the end of --test_synthetic)."""
    import ast, inspect, pathlib
    from bp3m.pipeline.synthetic import run_conditional_solve
    src = (pathlib.Path(__file__).resolve().parents[1] / 'bp3m_run.py').read_text()
    calls = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call) and getattr(n.func, 'id', None) == 'run_conditional_solve']
    assert calls
    accepted = set(inspect.signature(run_conditional_solve).parameters)
    for c in calls:
        assert {k.arg for k in c.keywords} <= accepted, {k.arg for k in c.keywords} - accepted
