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
    assert s.index('def _indv_cached(') < i < s.index('_export_field(field, output_dir, images=_cached')
    assert i < s.index('images to fit, none loaded in advance')
