"""12-28: find_processed_images returns the images of EVERY telescope in name order.

The order in which a file system lists folders is not defined.  HST has been
walked in name order since 12-23; the JWST walk was left as listed at the merge
(audit reviews 238, 268 item 5)."""
import os

import pytest

import gaia_cross_match.validator as V

NAMES = {'HST': ['ja0001aaq', 'ja0002bbq', 'jb0001ccq'],
         'JWST': ['jw01_00001_nrca1', 'jw01_00001_nrcb2', 'jw01_00002_nis']}


def _walk_reversed(top, **kw):
    """os.walk (top-down, in-place changes of `dirs` honoured) on a file system
    that lists its entries in REVERSE name order."""
    entries = sorted(os.listdir(top), reverse=True)
    dirs = [e for e in entries if os.path.isdir(os.path.join(top, e))]
    yield top, dirs, [e for e in entries if e not in dirs]
    for d in dirs:
        yield from _walk_reversed(os.path.join(top, d))


@pytest.fixture
def field(tmp_path, monkeypatch):
    for tel, names in NAMES.items():
        sfx = '_cal' if tel == 'JWST' else '_flc'
        for n in names:
            d = tmp_path / 'F' / tel / 'mastDownload' / n
            d.mkdir(parents=True)
            (d / f'{n}{sfx}_catalog.fits').touch()
            (d / 'matched.csv').touch()
    monkeypatch.setattr(V, '_img_file', lambda root, kind: os.path.join(root, 'matched.csv'))
    monkeypatch.setattr(V, 'load_image_data', lambda root, name: {'image_name': name})
    monkeypatch.setattr(V.os, 'walk', _walk_reversed)
    return tmp_path


@pytest.mark.parametrize('tel', ['HST', 'JWST'])
def test_one_telescope_in_name_order(field, tel):
    assert list(V.find_processed_images('F', str(field), telescopes=(tel,))) == NAMES[tel]


def test_both_telescopes_hst_first_each_in_name_order(field):
    assert list(V.find_processed_images('F', str(field))) == NAMES['HST'] + NAMES['JWST']
