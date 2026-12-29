"""BP3M_INDV_ALLOWED (audit review 373 item 4): a refit of named images stops before the first fit when another image would be fitted."""
from pathlib import Path

import pytest

from bp3m import run_provenance as rp

ROOT = Path(__file__).resolve().parents[1]


def _env(tmp_path, text):
    p = tmp_path / 'allowed.txt'
    p.write_text(text)
    return {'BP3M_INDV_ALLOWED': str(p)}


def test_unset_or_empty_value_checks_nothing():
    rp.check_indv_allowed(['a', 'b'], {})
    rp.check_indv_allowed(['a', 'b'], {'BP3M_INDV_ALLOWED': ' '})


def test_named_images_pass_also_when_fewer(tmp_path):
    env = _env(tmp_path, 'a\nb\n\n')
    rp.check_indv_allowed(['a', 'b'], env)
    rp.check_indv_allowed(['b'], env)
    rp.check_indv_allowed([], env)


def test_right_number_but_wrong_image_stops(tmp_path):
    with pytest.raises(SystemExit, match='1 of the 2 image.*: c; no fit was started'):
        rp.check_indv_allowed(['a', 'c'], _env(tmp_path, 'a\nb\n'))


def test_missing_or_empty_file_stops(tmp_path):
    with pytest.raises(SystemExit, match='cannot be read'):
        rp.check_indv_allowed(['a'], {'BP3M_INDV_ALLOWED': str(tmp_path / 'none.txt')})
    with pytest.raises(SystemExit, match='holds no image name'):
        rp.check_indv_allowed([], _env(tmp_path, '\n'))


def test_name_is_classified():
    rec = rp.env_record({'BP3M_INDV_ALLOWED': '/x'})
    assert rec['other'] == {'BP3M_INDV_ALLOWED': '/x'} and not rec['unknown']


def test_the_run_checks_before_any_export_or_fit():
    """Once, after the cached fits are known and before the first thing the single-image step writes."""
    s = (ROOT / 'bp3m_run.py').read_text()
    assert s.count(').check_indv_allowed(') == 1
    i = s.index(').check_indv_allowed(')
    assert s.index('_indv_cached(_indv_names, _indv_root, _run_of)') < i < s.index('_export_field(field, output_dir, images=_cached')
    assert i < s.index('images to fit, none loaded in advance')


# ── the matching step of such a run only reads (audit review 384 item 1) ──────────────────────────────────────────
from bp3m import match_files as MF  # noqa: E402
from bp3m.pipeline import cross_match as CM  # noqa: E402
from tests.test_fixes3_1129 import V4, _image, _match, _params, _q, clean  # noqa: E402,F401


def _tree(root):
    return {str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns) for p in sorted(Path(root).rglob('*')) if p.is_file()}


def _run(tmp_path, monkeypatch, calls, **kw):
    import gaia_cross_match.cross_match as GCM
    import gaia_cross_match.validator as GV
    import pandas as pd
    from bp3m.pipeline import trust_table as TT, xmatch_groups as XG
    monkeypatch.setattr(GV, 'validate_target', lambda *a, **k: calls.append('validate'))
    monkeypatch.setattr(GCM, 'load_gaia_data', lambda *a, **k: pd.DataFrame({'source_id': [1], 'ra': [0.0], 'dec': [0.0]}))
    monkeypatch.setattr(XG, 'run_group_pass', lambda *a, **k: (calls.append('group'), 0)[1])
    monkeypatch.setattr(TT, 'refresh', lambda *a, **k: (calls.append('trust'), 'kept')[1])
    return _q(lambda: CM.run_cross_match(tmp_path, 'F', n_processes=1, pos_corr_model=V4, **kw))


def test_refit_run_reads_matches_and_changes_no_file(tmp_path, monkeypatch, clean):
    d = _image(tmp_path, 'jh'); _match(d, _params(V4), 'v4', monkeypatch); MF._CREATED.clear()
    before = _tree(tmp_path); calls = []
    monkeypatch.setenv('BP3M_INDV_ALLOWED', str(tmp_path / 'x'))
    out = _run(tmp_path, monkeypatch, calls)
    assert not isinstance(out, BaseException), out
    assert calls == ['validate'] and _tree(tmp_path) == before
    MF._CREATED.clear(); calls.clear()                      # the control: the same run without the lock does all of it
    monkeypatch.delenv('BP3M_INDV_ALLOWED'); _run(tmp_path, monkeypatch, calls)
    assert calls == ['group', 'trust', 'validate'] and _tree(tmp_path) != before


@pytest.mark.parametrize('kw', [{}, {'force_rematch': True}])
def test_refit_run_stops_when_an_image_would_be_matched(tmp_path, monkeypatch, clean, kw):
    d = _image(tmp_path, 'jh')
    if kw:
        _match(d, _params(V4), 'v4', monkeypatch); MF._CREATED.clear()
    before = _tree(tmp_path); calls = []
    monkeypatch.setenv('BP3M_INDV_ALLOWED', str(tmp_path / 'x'))
    out = _run(tmp_path, monkeypatch, calls, **kw)
    assert isinstance(out, SystemExit) and 'nothing was matched' in str(out) and calls == [] and _tree(tmp_path) == before
