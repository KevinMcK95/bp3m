"""ensure_model_copy with a RELATIVE raw path (bp3m_run hands the aligner '--data-root .'): the d4k builder answers with an absolute
path, model_copy_path with a relative one.  The check compared them as written and stopped every Gaia + Euclid run on d4k (hand trial 4 of
T2-GE, 12-27).  Same file = pass, another file = stop."""
import os
from pathlib import Path

import pytest

from bp3m import gaia_d4k, gaia_release as GR, gaia_zp

TAGS = {'d4k': 'd4k_0.9.0-provisional_exclude', 'tpb': 'tpb'}


def _setup(monkeypatch, tmp_path, kind, answer):
    monkeypatch.setenv('BP3M_GAIA_RELEASE', 'dr4')
    monkeypatch.chdir(tmp_path)
    raw = Path('F') / 'Gaia_dr4' / 'F_box_G0.0_gaia.csv'
    (tmp_path / raw).parent.mkdir(parents=True)
    (tmp_path / raw).write_text('source_id\n1\n')
    tag = TAGS[kind]
    where = lambda p: Path(p).parent / 'corrected' / f'F_box_G0.0_gaiacorr_{tag}.csv'
    if kind == 'd4k':
        monkeypatch.setattr(gaia_d4k, 'copy_path', lambda p, *a, **k: where(p))
        monkeypatch.setattr(gaia_d4k, 'build_copy', lambda p, **k: answer(where(p)))
    else:
        monkeypatch.setattr(gaia_zp, 'copy_path_tpb', lambda p: where(p))
        monkeypatch.setattr(gaia_zp, 'build_copy_tpb', lambda p: answer(where(p)))
    return raw, tag, where(raw)


@pytest.mark.parametrize('kind', ['d4k', 'tpb'])
@pytest.mark.parametrize('absolute_input', [False, True])
def test_same_file_passes(monkeypatch, tmp_path, kind, absolute_input):
    raw, tag, want = _setup(monkeypatch, tmp_path, kind, lambda c: Path(os.path.abspath(c)))
    if absolute_input:
        raw, want = tmp_path / raw, tmp_path / want
    assert GR.ensure_model_copy(raw, tag, 'dr4') == want       # returned as the caller wrote it


@pytest.mark.parametrize('kind', ['d4k', 'tpb'])
def test_another_file_still_stops(monkeypatch, tmp_path, kind):
    raw, tag, _ = _setup(monkeypatch, tmp_path, kind, lambda c: Path(os.path.abspath(c)).with_name('other.csv'))
    with pytest.raises(AssertionError):
        GR.ensure_model_copy(raw, tag, 'dr4')
