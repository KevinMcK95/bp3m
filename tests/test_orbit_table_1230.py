"""12-30 (audit reviews 485, 499): a model directory with orbit_table.csv: the orbit values of an exposure come from there and nowhere else; an
exposure that is not in it is an error (never a zero); a new exposure is added with its whole visit; the values used are recorded and the label
export refuses other ones."""
import json
import types

import numpy as np
import pytest

from bp3m import orbit_table as T
from bp3m import pos_corr_basis as P
from bp3m import pos_corr_prior as R
from tests.test_pos_corr_unknown_keys_1229 import SPEC, _write

HDR = dict(INSTRUME='ACS', DETECTOR='WFC', FILTER1='F814W', FILTER2='CLEAR2L', EXPSTART=55000.0, EXPEND=55000.01, _flc_path='/none/jaaa01aaq_flc.fits',
           ROOTNAME='jaaa01aaq')


def _row(image, t0, filt='F814W', track=1, **kw):
    r = dict(image=image, visit=image[:6], filt=filt, expstart=t0, has_jitter=track, **{f: 0.0 for f in P.ORBIT_FEATURES})
    if track: r.update(cos_th=0.6, sin_th=0.8, shadow=1.0, va_tot_ppm=50.0)
    return dict(r, **kw)


VISIT = [_row('jaaa01aaq', 55000.0), _row('jaaa01abq', 55000.25), _row('jaaa01acq', 55000.5, filt='F606W'), _row('jaaa01adq', 55000.75, track=0)]


def _model(tmp_path, rows=VISIT, orbit=True):
    spec = _write(tmp_path, dict(SPEC, orbit_features=True) if orbit else SPEC)
    if rows is not None: T.write(tmp_path / T.NAME, T.place_in_visit([dict(r) for r in rows]))
    return spec


def _hdr(root): return dict(HDR, ROOTNAME=root, _flc_path=f'/none/{root}_flc.fits')


def _tbl(): return np.rec.fromarrays([np.array([100.0, 3000.0]), np.array([50.0, 3000.0]), np.array([1, 4]), np.array([-12.0, -11.0])], names=['x', 'y', 'chip_ext', 'mag'])


def test_place_in_visit_counts_every_exposure_and_gives_zero_without_a_track():
    r = {x['image']: x for x in T.place_in_visit([dict(x) for x in VISIT])}
    assert [r[i]['first_vf'] for i in ('jaaa01aaq', 'jaaa01abq', 'jaaa01acq', 'jaaa01adq')] == [1, 0, 1, 0]
    assert [r[i]['t_in_visit_h'] for i in ('jaaa01aaq', 'jaaa01abq', 'jaaa01acq', 'jaaa01adq')] == pytest.approx([0, 6, 12, 0])
    # the first exposure has no track: it still is the first, and the visit began with it
    r = {x['image']: x for x in T.place_in_visit([_row('jaaa01aaq', 55000.0, track=0), _row('jaaa01abq', 55000.25)])}
    assert r['jaaa01abq']['first_vf'] == 0 and r['jaaa01abq']['t_in_visit_h'] == pytest.approx(6)


def test_the_values_come_from_the_table_scaled(tmp_path):
    m = P.PosCorrBasis(_model(tmp_path)); z, ok = m.orbit_row(_hdr('jaaa01abq'))
    assert ok and dict(zip(P.ORBIT_FEATURES, z)) == pytest.approx(dict(cos_th=.6, sin_th=.8, cos_2th=0, sin_2th=0, shadow=1, first_vf=0, t_in_visit_h=2, va_tot_ppm=.5, va_drift_ppm=0))
    assert m.last_orbit['source'].startswith('table ') and m.last_orbit['track'] is True
    z, ok = m.orbit_row(_hdr('jaaa01adq')); assert not ok and not z.any()


def test_the_table_changes_the_correction_and_the_field_is_not_read(tmp_path, monkeypatch):
    spec = _model(tmp_path); m = P._Model(json.loads((tmp_path / 'basis_ACS_WFC_F814W_t.json').read_text())); bx = np.zeros(m.ncol)
    one = lambda v: m.design(np.array([3000.0]), np.array([1024.0]), np.array([1]), np.zeros(1), np.zeros(1), lsky=np.zeros(1), phx=np.zeros(1), phy=np.zeros(1),
                             z=np.array([[v if f == 't_in_visit_h' else 0.0 for f in P.ORBIT_FEATURES]])).toarray()[0]
    bx[np.argmax(np.abs(one(1.0) - one(0.0)))] = 1.0
    np.savez(tmp_path / 'basis_ACS_WFC_F814W_t.npz', bx=bx, by=bx)
    for f in ('visit_orbit_context', 'find_jit', 'orbit_features'): monkeypatch.setattr(P, f, lambda *a, **k: pytest.fail('the field folder was read'))
    a = P.PosCorrBasis(spec); first, later = a.bias(_tbl(), _hdr('jaaa01aaq'))[0], a.bias(_tbl(), _hdr('jaaa01abq'))[0]
    assert np.abs(later - first).max() > 0.1


@pytest.mark.parametrize('how', ['row', 'bias'])
def test_an_exposure_that_is_not_in_the_table_is_an_error_that_names_the_way_out(tmp_path, how):
    m = P.PosCorrBasis(_model(tmp_path)); h = _hdr('jaaa02aaq')
    with pytest.raises(T.OrbitTableError, match=r'jaaa02aaq is not in the orbit table .* add .* jaaa02'):
        m.orbit_row(h) if how == 'row' else m.bias(_tbl(), h)


def test_the_prior_does_not_pass_over_a_missing_exposure(tmp_path):
    ref = R.PriorCentreRef.__new__(R.PriorCentreRef); ref._cache = {}
    with pytest.raises(T.OrbitTableError): ref.coef(_hdr('jaaa02aaq'), base=P.PosCorrBasis(_model(tmp_path)))


def test_a_model_without_a_table_is_as_before(tmp_path):
    m = P.PosCorrBasis(_model(tmp_path, rows=None)); assert m.orbit_table is None
    z, ok = m.orbit_row(_hdr('jaaa02aaq')); assert not ok and not z.any() and m.last_orbit['source'] == 'field'


@pytest.mark.parametrize('bad,msg', [('twice', 'in it twice'), ('nan', 'not finite'), ('track', 'no jitter track but values'), ('column', 'missing: va_drift_ppm'), ('empty', 'no rows')])
def test_a_table_that_is_not_usable_is_refused_at_load(tmp_path, bad, msg):
    spec = _model(tmp_path); p = tmp_path / T.NAME; L = p.read_text().splitlines()
    if bad == 'twice': L.append(L[1])
    if bad == 'nan': L[1] = L[1].rsplit(',', 1)[0] + ',nan'
    if bad == 'track': L[4] = L[4].rsplit(',', 1)[0] + ',3.0'
    if bad == 'column': L = [x.rsplit(',', 1)[0] for x in L]
    if bad == 'empty': L = L[:1]
    p.write_text('\n'.join(L) + '\n')
    with pytest.raises(T.OrbitTableError, match=msg): P.PosCorrBasis(spec)


def _disk(root, rows, tracks):
    """FLC headers and one jitter file as they lie in a field (real FITS files, read by scan_visit)."""
    from astropy.io import fits
    for i, t0, f in rows:
        d = root / i; d.mkdir(parents=True); h = fits.PrimaryHDU()
        for k, v in dict(ROOTNAME=i, INSTRUME='ACS', DETECTOR='WFC', FILTER1=f, FILTER2='CLEAR2L', EXPSTART=t0, EXPEND=t0 + 0.005, EXPTIME=432.0, RA_TARG=10.0, DEC_TARG=-30.0).items(): h.header[k] = v
        s = fits.ImageHDU(np.zeros((4, 4), 'f4'), name='SCI'); s.header['CRVAL1'] = 10.0; s.header['CRVAL2'] = -30.0; fits.HDUList([h, s]).writeto(d / f'{i}_flc.fits')
    if tracks:
        H = [fits.PrimaryHDU()]
        for i in tracks:
            b = fits.BinTableHDU.from_columns([fits.Column('Latitude', 'D', array=np.linspace(-20, 20, 9)), fits.Column('Longitude', 'D', array=np.linspace(30, 60, 9))]); b.header['EXPNAME'] = i[:8] + 'j'; H.append(b)
        (root / rows[0][0][:6].ljust(9, '0')).mkdir(exist_ok=True); fits.HDUList(H).writeto(root / rows[0][0][:6].ljust(9, '0') / 'x_jit.fits')


def test_scan_and_the_field_give_the_same_values_when_the_folder_holds_the_whole_visit(tmp_path):
    mast = tmp_path / 'F/HST/mastDownload/HST'; _disk(mast, [('jbbb01aaq', 55000.0, 'F814W'), ('jbbb01abq', 55000.125, 'F814W')], ['jbbb01aaq', 'jbbb01abq'])
    (tmp_path / 'm').mkdir(); old = P.PosCorrBasis(_model(tmp_path / 'm', rows=None)); rows = T.scan_visit(mast, 'jbbb01'); assert [r['has_jitter'] for r in rows] == [1, 1]
    (tmp_path / 'n').mkdir(); spec = _model(tmp_path / 'n'); T.write(tmp_path / 'n' / T.NAME, rows); new = P.PosCorrBasis(spec)
    for i in ('jbbb01aaq', 'jbbb01abq'):
        h = old.read_header(mast / i / f'{i}_flc.fits'); a, oka = old.orbit_row(h); b, okb = new.orbit_row(h)
        assert oka and okb and np.allclose(a, b, rtol=0, atol=1e-12) and a.any()


def test_add_a_visit_keeps_the_table_before_and_names_the_values_that_changed(tmp_path):
    p = tmp_path / T.NAME; T.write(p, T.place_in_visit([_row('jbbb01abq', 55000.125)]) + T.place_in_visit([dict(r) for r in VISIT])); before = p.read_bytes()
    mast = tmp_path / 'HST'; _disk(mast, [('jbbb01aaq', 55000.0, 'F814W')], ['jbbb01aaq'])
    added, changed = T.add_visit(p, mast, 'jbbb01'); t = T.OrbitTable(p)
    assert added == ['jbbb01aaq'] and changed == ['jbbb01abq'] and t.rows['jbbb01abq']['t_in_visit_h'] == pytest.approx(3) and t.rows['jbbb01abq']['first_vf'] == 0
    assert t.rows['jaaa01abq']['t_in_visit_h'] == pytest.approx(6)
    kept = [q for q in tmp_path.glob('orbit_table.*.csv')]; assert len(kept) == 1 and kept[0].read_bytes() == before
    now = p.read_bytes(); assert T.add_visit(p, mast, 'jbbb01') == ([], []) and p.read_bytes() == now
    with pytest.raises(T.OrbitTableError, match='no exposure of visit jzzz01'): T.add_visit(p, mast, 'jzzz01')


def test_a_start_that_differs_from_the_table_is_an_error(tmp_path):
    p = tmp_path / T.NAME; T.write(p, T.place_in_visit([_row('jbbb01aaq', 55000.5)])); mast = tmp_path / 'HST'; _disk(mast, [('jbbb01aaq', 55000.0, 'F814W')], [])
    with pytest.raises(T.OrbitTableError, match='EXPSTART 55000.0 on disk, 55000.5 in the table'): T.add_visit(p, mast, 'jbbb01')


def test_the_values_used_are_recorded_and_the_export_refuses_others(tmp_path):
    m = P.PosCorrBasis(_model(tmp_path)); meta = {}; h = _hdr('jaaa01abq'); P.record_status(meta, m, m.bias(_tbl(), h))
    rec = json.loads(json.dumps(P.orbit_summary({'jaaa01abq': meta, 'none': None})))['jaaa01abq']
    P.check_recorded_orbit(rec, m, 'jaaa01abq')
    with pytest.raises(ValueError, match='did not record its orbit values'): P.check_recorded_orbit(None, m, 'jaaa01abq')
    T.write(tmp_path / T.NAME, T.place_in_visit([_row('jaaa01zzq', 54999.0)] + [dict(r) for r in VISIT])); n = P.PosCorrBasis(f'{tmp_path}:t'); n.bias(_tbl(), h)
    with pytest.raises(ValueError, match='orbit values of the fit .* are not those of the model now'): P.check_recorded_orbit(rec, n, 'jaaa01abq')
    P.check_recorded_orbit(None, types.SimpleNamespace(), 'x')          # a correction without orbit terms
    (tmp_path / 'o').mkdir(); o = P.PosCorrBasis(_model(tmp_path / 'o', rows=None)); o.bias(_tbl(), h); P.check_recorded_orbit(None, o, 'jaaa01abq')   # no table: as before
