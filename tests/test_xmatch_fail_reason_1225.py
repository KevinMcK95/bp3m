"""Audit review 93 item 4 (12-25, NGC_6541 j92105lgq).
(1) A failed image whose candidates were refused by a gate of the matcher (here the residual-sigma gate) must say so in its
    status reason, per search; before, the reason was 'no matches found'.
(2) Test tool BP3M_TEST_VWIDE_GAIA_HEADER=1: the +-1000 px attempt is also made when the header says it is aligned to Gaia
    (WCSNAME holds 'GAIA'); unset = as before (skipped); other values refused; a WARNING line is printed."""
import json, importlib.util, pathlib
import numpy as np, pandas as pd, pytest
from astropy.io import fits

_sp = importlib.util.spec_from_file_location('_t3_helpers', pathlib.Path(__file__).with_name('test_fixes3_1129.py'))
T3 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(T3)
import gaia_cross_match.cross_match as GCM
from bp3m.pipeline import cross_match as CM
from bp3m import match_files as MF

WHY = 'residual sigma 1.54 px > 1.0 px — wrong solution rejected.'


def _run(tmp_path, monkeypatch, refuse, wcsname=None, name='jfail'):
    MF.clear(); calls = []
    def psi(hst, gaia_df, discovery_max_offset=50, **kw):
        nm = GCM.refusal_key(hst['flc'])
        GCM.LAST_REFUSAL.pop(nm, None); calls.append(discovery_max_offset)
        if refuse:
            GCM.LAST_REFUSAL[nm] = {'search_px': discovery_max_offset, 'reason': WHY}
    monkeypatch.setattr(GCM, 'process_single_image', psi)
    d = T3._image(tmp_path, name); p = T3._params(T3.V4)
    if wcsname is not None:
        h = fits.Header(); h['WCSNAME'] = wcsname
        fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.zeros((2, 2)), header=h)]).writeto(d / f'{name}_flc.fits', overwrite=True)
    hst = {'root': str(d), 'flc': str(d / f'{name}_flc.fits'), 'catalog': str(d / f'{name}_flc_catalog.fits')}
    pm = dict(p, gdc_id=CM.catalog_gdc_id(hst['catalog']))
    nm, n, err = CM._match_one((hst, pd.DataFrame({'source_id': [1]}), {'params_meta': pm}))
    st = json.loads((d / f'xmatch_status_{MF.key_for(pm)}.json').read_text()); MF.clear()
    return calls, n, err, st


def test_reason_names_the_gate_that_refused(tmp_path, monkeypatch):
    monkeypatch.delenv('BP3M_TEST_VWIDE_GAIA_HEADER', raising=False)
    calls, n, err, st = _run(tmp_path, monkeypatch, refuse=True)
    assert err is None and n == 0 and st['status'] == 'failed'
    assert 'no matches found' not in st['reason'] and 'residual sigma 1.54 px' in st['reason'], st['reason']
    assert [r['search_px'] for r in st['search_refusals']] == calls and all(r['reason'] == WHY for r in st['search_refusals'])
    for px in calls:
        assert f'+-{px} px search' in st['reason'], st['reason']


def test_reason_unchanged_when_nothing_was_refused(tmp_path, monkeypatch):
    monkeypatch.delenv('BP3M_TEST_VWIDE_GAIA_HEADER', raising=False)
    calls, n, err, st = _run(tmp_path, monkeypatch, refuse=False)
    assert st['status'] == 'failed' and st['reason'] == 'no matches found (gaia_cross_match produced no output)'
    assert 'search_refusals' not in st


def test_matcher_records_its_refusal():
    # weak test (source reading): the real matcher writes LAST_REFUSAL where it prints the refusal, and clears it at the start
    import inspect
    src = inspect.getsource(GCM.process_single_image)
    assert src.count("LAST_REFUSAL.pop(refusal_key(hst['flc']), None)") == 1 and src.count("LAST_REFUSAL[refusal_key(hst['flc'])] = ") == 1
    assert isinstance(GCM.LAST_REFUSAL, dict)


def test_matcher_and_caller_use_one_key_also_for_flt_files():
    # audit review 95: the caller used the folder name and the matcher the file name without '_flc.fits'; for an FLT
    # exposure ('x_flt.fits') the two differed and the refusal was never found
    import inspect
    assert GCM.refusal_key('/a/b/ibxy01abq/ibxy01abq_flt.fits') == 'ibxy01abq' == GCM.refusal_key('/a/b/ibxy01abq/ibxy01abq_flc.fits')
    assert "LAST_REFUSAL', {}).pop(_gcm.refusal_key(hst_dict['flc']), None)" in inspect.getsource(CM._match_one)


def test_gaia_header_skips_the_very_wide_search_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv('BP3M_TEST_VWIDE_GAIA_HEADER', raising=False)
    calls, *_ = _run(tmp_path, monkeypatch, refuse=False, wcsname='IDC_X-FIT_IMG_GAIAeDR3')
    assert CM.VERY_WIDE_DISCOVERY_OFFSET not in calls and len(calls) >= 1
    calls2, *_ = _run(tmp_path, monkeypatch, refuse=False, wcsname='IDC_X-GSC240', name='jother')
    assert CM.VERY_WIDE_DISCOVERY_OFFSET in calls2            # control: a non-Gaia header gets the attempt


def test_switch_lets_the_very_wide_search_run_and_says_so(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('BP3M_TEST_VWIDE_GAIA_HEADER', '1')
    calls, n, err, st = _run(tmp_path, monkeypatch, refuse=False, wcsname='IDC_X-FIT_IMG_GAIAeDR3')
    assert calls[-1] == CM.VERY_WIDE_DISCOVERY_OFFSET
    assert 'WARNING: test switch BP3M_TEST_VWIDE_GAIA_HEADER=1' in capsys.readouterr().out
    assert st.get('bp3m_env_all', {}).get('BP3M_TEST_VWIDE_GAIA_HEADER') == '1'


def test_switch_refuses_other_values(tmp_path, monkeypatch):
    monkeypatch.setenv('BP3M_TEST_VWIDE_GAIA_HEADER', 'yes')
    calls, n, err, st = _run(tmp_path, monkeypatch, refuse=False, wcsname='IDC_X-FIT_IMG_GAIAeDR3')
    assert err is not None and 'BP3M_TEST_VWIDE_GAIA_HEADER' in err and st['status'] == 'error'
