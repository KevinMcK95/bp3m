"""Audit reviews 169 item 6 / author reply R381 (12-26): the stage-1 label export found the catalogue row of each fitted detection
again BY POSITION, comparing the fit's CORRECTED position with the catalogue's UNCORRECTED x_gdc / y_gdc inside 0.75 px, and
left out every detection without a neighbour, silently.  Where the learned position correction exceeds 0.75 px (ACS from
about 2016 on, the outer parts of the detector) the rows were lost: 59 % kept in 2025.
The export must compare with x_gdc - bias inside 0.01 px, and a detection without a partner is an ERROR, not a loss.
Tests (the audit's three): a correction of 2 px (all rows back, each with its own catalogue row), no model, and a detection
that has no partner."""
import numpy as np, pandas as pd, pytest
from astropy.io import fits
from bp3m.pipeline import residual_export as RE

N = 400


class _PCM:
    """a smooth correction of up to 2 px across the detector; corrected = x_gdc - bias (pos_corr_basis convention)"""
    dir = 'fake'

    def read_header(self, flc):
        return {'INSTRUME': 'ACS', 'DETECTOR': 'WFC'}

    def bias(self, tbl, hdr, orbit=None):
        x = np.asarray(tbl['x_gdc'], float); y = np.asarray(tbl['y_gdc'], float)
        return 2.0 * (x - 2048.0) / 2048.0, 1.5 * (y - 2048.0) / 2048.0


def _make(tmp_path, with_model, stray=False):
    rng = np.random.default_rng(3); out = tmp_path / 'fit'; out.mkdir(); name = 'jtest01aaq'
    xg = rng.uniform(50, 4040, N); yg = rng.uniform(50, 4040, N)
    cat = np.zeros(N, dtype=[(c, 'f8') for c in ('x', 'y', 'x_gdc', 'y_gdc', 'flux', 'sky', 'qfit', 'chi2', 'mag')] + [('chip_ext', 'i4')])
    cat['x'], cat['y'], cat['x_gdc'], cat['y_gdc'] = xg, yg, xg, yg                 # y on the stacked frame, as the catalogues have it
    cat['chip_ext'] = np.where(yg >= 2048, 4, 1); cat['flux'] = 1000.0; cat['mag'] = np.arange(N)          # mag = row number, to check identity
    cat_p = tmp_path / f'{name}_flc_catalog.fits'; fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(cat)]).writeto(cat_p)
    ph = fits.PrimaryHDU(); ph.header.update(dict(INSTRUME='ACS', DETECTOR='WFC', FILTER1='F606W', FILTER2='CLEAR2L', EXPSTART=58000.0))
    s1 = fits.ImageHDU(np.zeros((4, 4), 'f4'), name='SCI'); s1.header['MDRIZSKY'] = 1.0
    s1.header.update(dict(CRPIX1=2048.0, CRPIX2=1024.0, CRVAL1=10.0, CRVAL2=-20.0, CD1_1=-1.39e-5, CD1_2=0.0, CD2_1=0.0, CD2_2=1.39e-5, CTYPE1='RA---TAN', CTYPE2='DEC--TAN',
                          ORIENTAT=0.0, NAXIS1=4096, NAXIS2=2048))
    flc = tmp_path / f'{name}_flc.fits'; fits.HDUList([ph, s1]).writeto(flc)
    sel = np.sort(rng.choice(N, 300, replace=False))                                                    # the detections of the fit
    bx, by = _PCM().bias(cat, None) if with_model else (np.zeros(N), np.zeros(N))
    X = xg[sel] - bx[sel]; Y = yg[sel] - by[sel]
    if stray: X = X.copy(); X[7] += 0.4                                                                 # a detection that is no catalogue row
    piv = (2000.0, 2100.0); n = len(sel); C = np.tile(np.eye(2) * 0.01, (n, 1, 1))
    np.savez(out / 'detections.npz', **{f'{name}_sidx': np.arange(n), f'{name}_X_c': X - piv[0], f'{name}_Y_c': Y - piv[1], f'{name}_dx_gdc': np.zeros(n),
                                        f'{name}_dy_gdc': np.zeros(n), f'{name}_C_hst': C, f'{name}_C_gdc_total': C, f'{name}_use_for_fit': np.ones(n, bool)})
    pd.DataFrame(dict(Gaia_id=np.arange(n, dtype=np.int64) * 128, pmra=1.0, pmdec=1.0, parallax=0.1, pmra_error=0.1, pmdec_error=0.1, parallax_error=0.1,
                      gmag=18.0, bp_rp=1.0, ruwe=1.0, Gaia_time=2017.5)).to_csv(out / 'stellar_astrometry.csv', index=False)
    pd.DataFrame([dict(image_name=name, n_stars_alignment=n, a=1.0, b=0.0, c=0.0, d=1.0, Xo_pivot=piv[0], Yo_pivot=piv[1], alpha=1.0)]).to_csv(out / 'image_transformations.csv', index=False)
    return out, name, flc, cat_p, sel, (bx, by)


def _run(tmp_path, monkeypatch, with_model, stray=False):
    out, name, flc, cat_p, sel, b = _make(tmp_path, with_model, stray)
    monkeypatch.setattr(RE, '_pos_corr', lambda spec: _PCM())
    n = RE._export_stage1(out, 'F', name, tmp_path, flc, cat_p, 'fake:model' if with_model else None, None)
    return n, pd.read_csv(out / RE.LABEL_FILE), sel, b


def test_a_correction_of_two_px_loses_no_row_and_each_row_is_its_own(tmp_path, monkeypatch):
    n, df, sel, (bx, by) = _run(tmp_path, monkeypatch, True)
    assert n == 300 == len(df), f'{n} of 300 detections exported'
    assert (df.mag_inst.to_numpy().astype(int) == sel).all()                       # the catalogue row of each detection, not a neighbour
    assert np.abs(bx[sel]).max() > 1.5 and (np.hypot(bx[sel], by[sel]) > 0.75).mean() > 0.4   # the case is real: these were lost before
    assert df.match_dist.max() < 0.01
    assert np.allclose(df.gdc_corr_bx, bx[sel]) and np.allclose(df.gdc_corr_by, by[sel])


def test_without_a_model_all_rows_as_before(tmp_path, monkeypatch):
    n, df, sel, _ = _run(tmp_path, monkeypatch, False)
    assert n == 300 and (df.mag_inst.to_numpy().astype(int) == sel).all() and (df.gdc_corr_bx == 0).all()


def test_a_detection_without_a_partner_is_an_error_not_a_loss(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match='no catalogue row'):
        _run(tmp_path, monkeypatch, True, stray=True)


# ---- audit review 171 items 2 and 3: the error of the inner function must not vanish in the callers -----------------------
def _field(tmp_path, with_model=True, stray=False):
    """the same synthetic image laid out as a field: <data>/F/HST/mastDownload/HST/<image>/ and <data>/F/BP3M_indv_results/<image>/"""
    import shutil
    out, name, flc, cat_p, sel, b = _make(tmp_path, with_model, stray)
    data = tmp_path / 'data'; img = data / 'F' / 'HST' / 'mastDownload' / 'HST' / name; img.mkdir(parents=True)
    shutil.move(str(flc), img / flc.name); shutil.move(str(cat_p), img / cat_p.name)
    fit = data / 'F' / 'BP3M_indv_results' / name; fit.parent.mkdir(parents=True); shutil.move(str(out), fit)
    return data, fit, name


def test_through_the_caller_a_stray_detection_gives_no_label_file_a_warning_and_a_record(tmp_path, monkeypatch, capsys):
    import json
    monkeypatch.setattr(RE, '_pos_corr', lambda spec: _PCM())
    data, fit, name = _field(tmp_path, stray=True)
    (fit / RE.LABEL_FILE).write_text('left over from an earlier export')
    n = RE.export_gdc_labels(fit, 'F', data, name, pos_corr_model='fake:model')
    o = capsys.readouterr().out
    assert n == 0 and not (fit / RE.LABEL_FILE).exists()
    assert 'WARNING' in o and name in o and 'no catalogue row' in o
    rec = json.loads((fit / RE.IMAGE_FILE).read_text())
    assert 'no catalogue row' in rec['stage1_error'] and rec['n_stage1_rows'] == 0
    assert 'no catalogue row' in RE.stage1_error(fit)
    log = []; man = RE.consolidate_field('F', data, log=log.append)
    assert list(man['stage1_error']) == [name] and 'no catalogue row' in man['stage1_error'][name]
    assert any('stage-1 error' in l and name in l for l in log), log


def test_through_the_caller_a_good_image_has_no_error_anywhere(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(RE, '_pos_corr', lambda spec: _PCM())
    data, fit, name = _field(tmp_path)
    n = RE.export_gdc_labels(fit, 'F', data, name, pos_corr_model='fake:model')
    assert n == 300 and RE.stage1_error(fit) is None and 'WARNING' not in capsys.readouterr().out
    log = []; man = RE.consolidate_field('F', data, log=log.append)
    assert man['stage1_error'] == {} and man['n_rows']['stage1'] == 300 and not any('stage-1 error' in l for l in log)


def test_the_error_names_a_position_table_the_export_does_not_subtract(tmp_path, monkeypatch):
    monkeypatch.setattr(RE, '_pos_corr', lambda spec: _PCM())
    out, name, flc, cat_p, sel, b = _make(tmp_path, True, stray=True)
    with pytest.raises(RuntimeError, match='pos_corr_table'):
        RE._export_stage1(out, 'F', name, tmp_path, flc, cat_p, 'fake:model', '/some/table.npz')


def test_bp3m_run_does_not_say_saved_when_the_export_failed():
    import re, pathlib
    s = (pathlib.Path(RE.__file__).parents[2] / 'bp3m_run.py').read_text()
    i = s.index('_n = export_gdc_labels('); blk = s[i: i + 900]
    assert 'stage1_error(' in blk and re.search(r"if _e.*\n\s+print\(f?\"  WARNING", blk), blk
