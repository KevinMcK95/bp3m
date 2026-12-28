"""Polariser images are not processed (Kevin 2026-12-28; audit reviews 316, 317).

By the primary header alone: left out of the selection, a failed observation when on disk, refused by the fit's loader.  An
ordinary filter + CLEAR pair, a WFC3 image and a JWST image are untouched."""
import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from bp3m import image_lists as il
from bp3m.pipeline import download_hst as dl


def _h(**kw):
    h = fits.Header()
    for k, v in dict(INSTRUME='ACS', DETECTOR='WFC', EXPTIME=300., EXPFLAG='NORMAL', IMAGETYP='EXT', **kw).items():
        h[k] = v
    return h


POL = [('F606W', 'POL0V'), ('F658N', 'POL120V'), ('POL60UV', 'F435W'), ('F775W', 'pol0uv ')]
PLAIN = [('F606W', 'CLEAR2L'), ('CLEAR1L', 'F814W'), ('F475W', '')]


@pytest.mark.parametrize('f1,f2', POL)
def test_header_rule_names_the_polariser_in_either_wheel(f1, f2):
    r = il.polariser_reason(_h(FILTER1=f1, FILTER2=f2))
    assert r.startswith('polariser: no distortion table') and f1.strip() in r and f2.strip() in r
    assert dl._failed_reason_hst(_h(FILTER1=f1, FILTER2=f2)) == r


@pytest.mark.parametrize('f1,f2', PLAIN)
def test_an_ordinary_pair_is_untouched(f1, f2):
    assert il.polariser_reason(_h(FILTER1=f1, FILTER2=f2)) is None
    assert dl._failed_reason_hst(_h(FILTER1=f1, FILTER2=f2)) is None


def test_wfc3_and_jwst_are_untouched():
    h = fits.Header(); h['INSTRUME'] = 'WFC3'; h['FILTER'] = 'F606W'; h['EXPTIME'] = 10.
    assert dl._failed_reason_hst(h) is None
    j = fits.Header(); j['INSTRUME'] = 'NIRCAM'; j['FILTER'] = 'F150W'; j['PUPIL'] = 'CLEAR'; j['EXP_TYPE'] = 'NRC_IMAGE'
    assert dl._failed_reason(j, 'JWST') is None


def test_an_older_reason_comes_first():
    h = _h(FILTER1='F606W', FILTER2='POL0V'); h['EXPFLAG'] = 'INTERRUPTED'
    assert dl._failed_reason_hst(h) == "EXPFLAG='INTERRUPTED'"


def test_selection_leaves_the_polariser_out_and_says_so(capsys):
    d = pd.DataFrame({'obs_id': list('abcd'), 'filters': ['F606W;POL0V', 'F606W;CLEAR2L', 'POL60V;F475W', 'F814W']})
    o = dl._drop_polariser_obs(d)
    assert list(o.obs_id) == ['b', 'd']
    t = capsys.readouterr().out
    assert '2 observation(s) left out' in t and 'F606W;POL0V' in t and 'POL60V;F475W' in t


def test_selection_without_a_polariser_is_the_same_table_and_silent(capsys):
    d = pd.DataFrame({'obs_id': ['a', 'b'], 'filters': ['F606W;CLEAR2L', 'F814W']})
    pd.testing.assert_frame_equal(dl._drop_polariser_obs(d), d)
    assert capsys.readouterr().out == ''


def test_the_filter_is_applied_before_the_name_is_cleaned():
    import inspect
    s = inspect.getsource(dl)
    assert dl._clean_mast_filter('F606W;POL0V') == 'F606W'            # the reason for the order
    assert s.index('obs_df = _drop_polariser_obs(obs_df)') < s.index("obs_df['filters'].apply(_clean_mast_filter)")


def _flc(d, name, f1, f2):
    d = d / name; d.mkdir(parents=True)
    p = fits.PrimaryHDU(header=_h(FILTER1=f1, FILTER2=f2, EXPSTART=53000., EXPEND=53000.01))
    s = fits.ImageHDU(np.zeros((4, 4), 'f4'), name='SCI')
    fits.HDUList([p, s]).writeto(d / f'{name}_flc.fits')
    (d / 'transformation.csv').write_text('A,B,C,D\n1,0,0,1\n')
    return d


def test_file_check_on_disk(tmp_path):
    a = _flc(tmp_path, 'jaaaaaaaq', 'F606W', 'POL0V'); b = _flc(tmp_path, 'jbbbbbbbq', 'F606W', 'CLEAR2L')
    assert 'polariser' in dl._check_exptime(a / 'jaaaaaaaq_flc.fits') and 'polariser' in dl._polariser_check(a / 'jaaaaaaaq_flc.fits')
    assert dl._check_exptime(b / 'jbbbbbbbq_flc.fits') is None and dl._polariser_check(b / 'jbbbbbbbq_flc.fits') is None
    with pytest.raises(Exception):
        dl._polariser_check(tmp_path / 'missing.fits')


def test_the_fit_refuses_it_and_says_so(tmp_path, capsys, monkeypatch):
    from bp3m import data_loader_flc as L
    a = _flc(tmp_path, 'jaaaaaaaq', 'F606W', 'POL0V')
    assert L._read_image_meta(a, 'jaaaaaaaq') is None
    t = capsys.readouterr().out
    assert 'jaaaaaaaq: NOT LOADED, polariser' in t and 'POL0V' in t
    # the ordinary image gets past the rule: the reader goes on to the next thing it needs
    b = _flc(tmp_path, 'jbbbbbbbq', 'F606W', 'CLEAR2L'); seen = []
    monkeypatch.setattr(L, '_get_filter', lambda h: seen.append(h['FILTER2']) or 'F606W')
    try:
        L._read_image_meta(b, 'jbbbbbbbq')
    except Exception:
        pass
    assert seen == ['CLEAR2L'] and 'NOT LOADED' not in capsys.readouterr().out


def test_rules_version_is_raised_so_that_stored_verdicts_are_judged_again():
    assert dl._VERIFY_RULES == 3
