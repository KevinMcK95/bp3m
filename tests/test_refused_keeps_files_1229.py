"""12-29 (R825, audit review 442): the file check of Step 2 judged 27 polariser exposures of two production fields a failed observation
for the first time and DELETED their star catalogues, match files and status files.  A verdict deletes nothing; the image stays out
through the lists.  Through the real download_hst_images, offline (cached MAST tables, files on disk)."""
import json, shutil
import numpy as np, pandas as pd, pytest
from astropy.io import fits
from bp3m.pipeline import download_hst as dl

KEY = 'ead9d17876869954'
FILES = ('{i}_flc_catalog.fits', 'psf_params.json', 'matched_gaia.csv', 'xmatch_params.json', f'matched_gaia_{KEY}.csv',
         f'transformation_{KEY}.csv', f'xmatch_status_{KEY}.json', f'source_quality_{KEY}.csv')


def _field(tmp_path, images, rules=2):
    h = tmp_path / 'fld' / 'HST'; root = h / 'mastDownload' / 'HST'; obs, prod, vc = [], [], {}
    for i, (f2, flag) in images.items():
        d = root / i; d.mkdir(parents=True); p = d / f'{i}_flc.fits'
        ph = fits.PrimaryHDU(); ph.header.update(dict(TELESCOP='HST', INSTRUME='ACS', DETECTOR='WFC', FILTER1='F606W', FILTER2=f2, EXPTIME=500., EXPFLAG=flag, IMAGETYP='EXT', TARGNAME='X'))
        fits.HDUList([ph, fits.ImageHDU(np.zeros((4, 4), 'f4'), name='SCI')]).writeto(p)
        for f in FILES:
            (d / f.format(i=i)).write_text(f'content of {f} {i}')
        st = p.stat(); vc[f'{i}/{p.name}'] = [st.st_size, st.st_mtime_ns, None, rules]
        obs.append(dict(obs_id=i, obsid=len(obs) + 1, obs_collection='HST', instrument_name='ACS/WFC', filters='F606W', t_exptime=500., t_min=55000., t_max=55000.01,
                        s_ra=10., s_dec=10., s_region='POLYGON 9.9 9.9 10.1 9.9 10.1 10.1 9.9 10.1', proposal_id='1', n_exp=1, i_exptime=500., obs_time='2009-06-18', t_baseline=1.))
        prod.append(dict(obs_id=i, parent_obsid=len(obs), obsID=len(obs), productSubGroupDescription='FLC', dataURI=f'mast:HST/product/{p.name}', productFilename=p.name, size=st.st_size))
    pd.DataFrame(obs).to_csv(h / 'fld_obs.csv', index=False); pd.DataFrame(prod).to_csv(h / 'fld_data_products.csv', index=False)
    (h / '.verify_cache.json').write_text(json.dumps(vc)); return h, root


def _run(tmp_path):
    return dl.download_hst_images(10., 10., .2, .2, tmp_path, 'fld', force_redownload=False, skip_mast_download=True, quiet=True, n_processes=2)


def _state(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob('*')) if p.is_file()}


@pytest.mark.parametrize('rules', [1, 2])
def test_a_refused_exposure_keeps_every_file_and_is_left_out(tmp_path, rules, monkeypatch):
    monkeypatch.delenv('BP3M_INDV_ALLOWED', raising=False)
    im = {'jaaaaaaaq': ('POL0V', 'NORMAL'), 'jbbbbbbbq': ('CLEAR2L', 'NORMAL')}
    if rules == 1:
        im['jcccccccq'] = ('CLEAR2L', 'TDF-DOWN AT EXPSTART')
    h, root = _field(tmp_path, im, rules); a = _state(root); _run(tmp_path); b = _state(root)
    assert b == a and len(a) == len(im) * (1 + len(FILES))
    failed = json.loads((h / 'fld_failed_obsids.json').read_text())
    assert set(failed) == set(im) - {'jbbbbbbbq'} and 'polariser' in failed['jaaaaaaaq']      # the check did speak
    assert json.loads((h / 'fld_selected_obsids.json').read_text()) == ['jbbbbbbbq']


def test_the_same_in_a_run_limited_to_named_images(tmp_path, monkeypatch):
    f = tmp_path / 'allowed.txt'; f.write_text('jbbbbbbbq\n'); monkeypatch.setenv('BP3M_INDV_ALLOWED', str(f))
    h, root = _field(tmp_path, {'jaaaaaaaq': ('POL0V', 'NORMAL'), 'jbbbbbbbq': ('CLEAR2L', 'NORMAL')}); a = _state(root); _run(tmp_path)
    assert _state(root) == a and 'jaaaaaaaq' in json.loads((h / 'fld_failed_obsids.json').read_text())


def test_a_corrupt_file_stops_a_limited_run_and_nothing_is_deleted(tmp_path, monkeypatch):
    f = tmp_path / 'allowed.txt'; f.write_text('jbbbbbbbq\n'); monkeypatch.setenv('BP3M_INDV_ALLOWED', str(f))
    h, root = _field(tmp_path, {'jbbbbbbbq': ('CLEAR2L', 'NORMAL')}); p = root / 'jbbbbbbbq' / 'jbbbbbbbq_flc.fits'; p.write_bytes(p.read_bytes()[:-2880]); a = _state(root)
    with pytest.raises(RuntimeError, match='BP3M_INDV_ALLOWED.*jbbbbbbbq.*Nothing was deleted'):
        _run(tmp_path)
    assert _state(root) == a


def test_clearing_still_works_for_a_replaced_file(tmp_path, monkeypatch):
    monkeypatch.delenv('BP3M_INDV_ALLOWED', raising=False)
    h, root = _field(tmp_path, {'jbbbbbbbq': ('CLEAR2L', 'NORMAL')}); dl._invalidate_psf_cache(root / 'jbbbbbbbq' / 'jbbbbbbbq_flc.fits')
    # known, older than this change: match_files.drop_keyed_products leaves transformation_<key>.csv (its name has one underscore only)
    assert set(_state(root)) == {'jbbbbbbbq/jbbbbbbbq_flc.fits', f'jbbbbbbbq/transformation_{KEY}.csv'}


def test_a_marked_image_that_is_also_refused_keeps_its_mark(tmp_path, monkeypatch):
    from bp3m import marked
    monkeypatch.delenv('BP3M_INDV_ALLOWED', raising=False)
    h, root = _field(tmp_path, {'jaaaaaaaq': ('POL0V', 'NORMAL'), 'jbbbbbbbq': ('CLEAR2L', 'NORMAL')}); p = root / 'jaaaaaaaq' / f'xmatch_status_{KEY}.json'
    p.write_text(json.dumps({'status': 'failed', 'mark_kind': 'exposure', 'marked_by': 'test', 'reason': 'polariser', 'shift': 0.7})); a = p.read_bytes(); m = marked.exposure_mark(root / 'jaaaaaaaq')
    _run(tmp_path); marked._MARK_CACHE.clear() if hasattr(marked, '_MARK_CACHE') else None
    assert m and p.read_bytes() == a and marked.exposure_mark(root / 'jaaaaaaaq') == m and marked.exposure_mark(root / 'jbbbbbbbq') is None
