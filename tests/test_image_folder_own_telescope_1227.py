"""12-27 (audit review 250 item 3): places that looked for every image under HST/mastDownload/HST, so a JWST image was not found.
The marked-image guards, the lazy Gaia path of the single-image fits, the Gaia epoch download and the Euclid class table."""
import json
import os
import sys
import types

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bp3m import data_loader_flc as DL                               # noqa: E402
from bp3m import match_files as MF                                   # noqa: E402

EXPO = dict(status='failed', n_matched=0, reason='trailed', marked_by='mark_action_tr2.py', trailed_stars={'m_major_px': 3.0})
IMGS = {'HST': 'jaaa01aaq', 'JWST': 'jw01_nrca1'}


@pytest.fixture
def field(tmp_path, monkeypatch):
    monkeypatch.setenv('BP3M_GAIA_RELEASE', 'dr4'); monkeypatch.delenv('BP3M_ALLOW_MARKED_IN_RECORD', raising=False); MF.clear()
    f = tmp_path / 'fld'
    for i, (t, n) in enumerate(IMGS.items()):
        d = f / t / 'mastDownload' / t / n; d.mkdir(parents=True)
        pd.DataFrame({'gaia_source_id': [1280 * (i + 1), 12800]}).to_csv(d / 'matched_gaia.csv', index=False)
        h = fits.PrimaryHDU(); h.header['INSTRUME'] = {'HST': 'ACS', 'JWST': 'NIRCAM'}[t]
        h.header['DETECTOR'] = {'HST': 'WFC', 'JWST': 'NRCA1'}[t]
        h.header.update({'FILTER1': 'F814W', 'FILTER2': 'CLEAR2L'} if t == 'HST' else {'FILTER': 'F200W', 'PUPIL': 'CLEAR'})
        h.writeto(d / f"{n}{'_flc' if t == 'HST' else '_cal'}.fits")
    yield f
    MF.clear()


@pytest.mark.parametrize('tel', ['HST', 'JWST'])
def test_marked_since_the_alignment_stops_for_both_telescopes(field, tel):
    n = IMGS[tel]
    (field / tel / 'mastDownload' / tel / n / 'xmatch_status_9999000011112222.json').write_text(json.dumps(EXPO))
    assert list(MF.marked_in_alignment({'image_names': list(IMGS.values())}, field)) == [n]


@pytest.mark.parametrize('tel', ['HST', 'JWST'])
def test_marked_left_out_is_recorded_for_both_telescopes(field, tel):
    n = IMGS[tel]
    (field / tel / 'mastDownload' / tel / n / 'xmatch_status_9999000011112222.json').write_text(json.dumps(EXPO)); MF.invalidate()
    assert list(MF.marked_left_out(list(IMGS.values()), field / 'HST' / 'mastDownload' / 'HST')) == [n]


@pytest.mark.parametrize('tel,filt,det', [('HST', 'F814W', 'WFC'), ('JWST', 'F200W', 'NRCA1')])
def test_lazy_gaia_ids_and_log_tag(field, monkeypatch, tel, filt, det):
    monkeypatch.setattr(MF, 'path', lambda d, w='matched': d / 'matched_gaia.csv')
    ids = DL.matched_ids_of_image(field, IMGS[tel])
    assert ids.dtype == np.int64 and ids.tolist() == [1280 if tel == 'HST' else 2560, 12800]
    tag = DL.image_log_tag(field, IMGS[tel])
    assert (tag['filter'], tag['detector']) == (filt, det)


def test_epoch_download_takes_the_matches_of_every_telescope(field, monkeypatch):
    from bp3m.pipeline import download_gaia_epoch as DE
    monkeypatch.setattr(MF, 'path', lambda d, w='matched': d / 'matched_gaia.csv')
    fn = DE.collect_matched_source_ids
    assert sorted(int(x) for x in fn(field)) == [1280, 2560, 12800]


def test_euclid_class_table_has_hst_rows_only(field):
    from bp3m.pipeline import euclid_anchor as EA
    t = EA.run_class_table(field, ['jaaa01aaq_hi', 'jaaa01aaq_lo', 'jw01_nrca1'], {})
    assert t.image.tolist() == ['jaaa01aaq']
