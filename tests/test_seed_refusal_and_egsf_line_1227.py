"""12-27: (1) a seeded retry refused by a gate of the matcher records WHICH gate ('rejected by the production gates (see the log)' said
nothing; the ordinary search has recorded it since audit review 93).  (2) eGSF uses HST exposures only: it prints how many JWST
images of the alignment it leaves out (audit reviews 250, 251)."""
import types

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

import gaia_cross_match.cross_match as GCM
from bp3m.pipeline import xmatch_seed_retry as SR

WHY = 'residual sigma 8.05 px > 1.0 px - wrong solution rejected.'


@pytest.mark.parametrize('refused', [True, False])
def test_seeded_refusal_names_the_gate(tmp_path, monkeypatch, refused):
    hst = {'flc': str(tmp_path / 'jx01abq_flc.fits'), 'catalog': 'c'}
    GCM.LAST_REFUSAL[GCM.refusal_key(hst['flc'])] = {'search_px': 1, 'reason': 'OLD, of an earlier search'}
    def psi(h, g, **kw):                                       # the matcher clears its record at the start and writes it on a refusal
        GCM.LAST_REFUSAL.pop(GCM.refusal_key(h['flc']), None)
        if refused:
            GCM.LAST_REFUSAL[GCM.refusal_key(h['flc'])] = {'search_px': 10, 'reason': WHY}
    monkeypatch.setattr(GCM, 'process_single_image', psi); monkeypatch.setattr(GCM, 'get_hst_params', lambda *a, **k: {})
    monkeypatch.setattr(SR, 'seed_list', lambda: {'jx01abq': 's.csv'}); monkeypatch.setattr(SR, 'catalogue_extent', lambda c: ((0, 1), (0, 1)))
    monkeypatch.setattr(SR, 'guess_from_seed', lambda *a: ((np.eye(2), np.zeros(2)), dict(seed_zp=0.0)))
    ok, note = SR.run_seeded(hst, None, {}, tmp_path, 'jx01abq')
    assert not ok and note['result'].startswith('rejected by the production gates')
    assert (WHY in note['result']) == refused and 'OLD' not in note['result']
    assert GCM.refusal_key(hst['flc']) not in GCM.LAST_REFUSAL                    # not left for a later image or search


def test_egsf_says_how_many_jwst_images_it_leaves_out(tmp_path, capsys):
    from bp3m.pipeline import egsf
    d = tmp_path / 'HST/mastDownload/HST/jx01abq'; d.mkdir(parents=True); (tmp_path / 'BP3M_results').mkdir()
    h = fits.PrimaryHDU(); h.header.update(EXPTIME=900.0, INSTRUME='ACS', DETECTOR='WFC', FILTER1='F814W', FILTER2='CLEAR2L'); h.writeto(d / 'jx01abq_flc.fits')
    f = tmp_path / 'BP3M_results/image_transformations.csv'
    pd.DataFrame({'image_name': ['jx01abq_hi', 'jx01abq_lo', 'jw01305003001_02101_00001_nrca1', 'jw01305003001_02101_00001_nrcb1']}).to_csv(f, index=False)
    assert egsf._get_image_metadata(tmp_path).obs_id.tolist() == ['jx01abq']
    out = capsys.readouterr().out
    assert '2 JWST image(s)' in out and 'left out' in out
    pd.DataFrame({'image_name': ['jx01abq_hi']}).to_csv(f, index=False); egsf._get_image_metadata(tmp_path)
    assert 'JWST' not in capsys.readouterr().out
