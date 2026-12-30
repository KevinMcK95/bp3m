"""12-30 (audit reviews 485, 499): a model directory with orbit_table.csv: the orbit values of an exposure come from there and nowhere else; an
exposure that is not in it is an error (never a zero); a new exposure is added with its whole visit; the values used are recorded and the label
export refuses other ones."""
import json
import types

import numpy as np
import pytest
from astropy.io import fits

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
    with pytest.raises(T.OrbitTableError, match=r'jaaa02aaq is not in the orbit table .* add .* jaaa02 '):
        m.orbit_row(h) if how == 'row' else m.bias(_tbl(), h)


def test_the_prior_does_not_pass_over_a_missing_exposure(tmp_path):
    ref = R.PriorCentreRef.__new__(R.PriorCentreRef); ref._cache = {}
    with pytest.raises(T.OrbitTableError): ref.coef(_hdr('jaaa02aaq'), base=P.PosCorrBasis(_model(tmp_path)))


def test_the_prior_passes_over_no_failure_of_the_orbit_values_but_takes_an_exposure_without_a_track(tmp_path, monkeypatch):
    m = P.PosCorrBasis(_model(tmp_path)); ref = R.PriorCentreRef.__new__(R.PriorCentreRef); ref._cache = {}; seen = []
    monkeypatch.setattr(R.PriorCentreRef, 'predict', lambda self, hdr, z=None, t=None: seen.append(z)); ref.coef(_hdr('jaaa01adq'), base=m); assert seen == [None]
    monkeypatch.setattr(m, 'orbit_row', lambda h: 1 / 0)
    with pytest.raises(ZeroDivisionError): ref.coef(_hdr('jaaa01abq'), base=m)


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
    """FLC headers and one jitter file as they lie in a field (real FITS files, read by scan_visit); the track is one on an orbit, the table asks for that."""
    for i, t0, f in rows:
        d = root / i; d.mkdir(parents=True); h = fits.PrimaryHDU()
        for k, v in dict(ROOTNAME=i, INSTRUME='ACS', DETECTOR='WFC', FILTER1=f, FILTER2='CLEAR2L', EXPSTART=t0, EXPEND=t0 + 0.005, EXPTIME=432.0, RA_TARG=10.0, DEC_TARG=-30.0).items(): h.header[k] = v
        s = fits.ImageHDU(np.zeros((4, 4), 'f4'), name='SCI'); s.header['CRVAL1'] = 10.0; s.header['CRVAL2'] = -30.0; fits.HDUList([h, s]).writeto(d / f'{i}_flc.fits')
    if tracks:
        H = [fits.PrimaryHDU()]
        for i in tracks:
            b = fits.BinTableHDU.from_columns([fits.Column(k, 'D', array=x) for k, x in zip(('Seconds', 'Latitude', 'Longitude'), _track(145))]); b.header['EXPNAME'] = i[:8] + 'j'; H.append(b)
        (root / rows[0][0][:6].ljust(9, '0')).mkdir(exist_ok=True); fits.HDUList(H).writeto(root / rows[0][0][:6].ljust(9, '0') / 'x_jit.fits')


def test_scan_and_the_field_give_the_same_values_when_the_folder_holds_the_whole_visit(tmp_path):
    mast = tmp_path / 'F/HST/mastDownload/HST'; _disk(mast, [('jbbb01aaq', 55000.0, 'F814W'), ('jbbb01abq', 55000.125, 'F814W')], ['jbbb01aaq', 'jbbb01abq'])
    (tmp_path / 'm').mkdir(); old = P.PosCorrBasis(_model(tmp_path / 'm', rows=None)); rows = T.scan_visit(mast, 'jbbb01'); assert [r['has_jitter'] for r in rows] == [1, 1]
    (tmp_path / 'n').mkdir(); spec = _model(tmp_path / 'n'); T.write(tmp_path / 'n' / T.NAME, rows); new = P.PosCorrBasis(spec)
    for i in ('jbbb01aaq', 'jbbb01abq'):
        h = old.read_header(mast / i / f'{i}_flc.fits'); a, oka = old.orbit_row(h); b, okb = new.orbit_row(h)
        assert oka and okb and np.allclose(a, b, rtol=0, atol=0.005) and a.any()      # the velocity in the table is that of the orbit: 0.5 ppm


def test_add_a_visit_keeps_the_table_before_and_names_the_values_that_changed(tmp_path):
    p = tmp_path / T.NAME; T.write(p, T.place_in_visit([_row('jbbb01abq', 55000.125)]) + T.place_in_visit([dict(r) for r in VISIT])); before = p.read_bytes()
    mast = tmp_path / 'HST'; _disk(mast, [('jbbb01aaq', 55000.0, 'F814W')], ['jbbb01aaq'])
    added, changed = T.add_visit(p, 'jbbb01', mast); t = T.OrbitTable(p)
    assert added == ['jbbb01aaq'] and changed == ['jbbb01abq'] and t.rows['jbbb01abq']['t_in_visit_h'] == pytest.approx(3) and t.rows['jbbb01abq']['first_vf'] == 0
    assert t.rows['jaaa01abq']['t_in_visit_h'] == pytest.approx(6)
    kept = [q for q in tmp_path.glob('orbit_table.*.csv')]; assert len(kept) == 1 and kept[0].read_bytes() == before
    now = p.read_bytes(); assert T.add_visit(p, 'jbbb01', mast) == ([], []) and p.read_bytes() == now
    with pytest.raises(T.OrbitTableError, match='no exposure of visit jzzz01'): T.add_visit(p, 'jzzz01', mast)


def test_a_start_that_differs_from_the_table_is_an_error(tmp_path):
    p = tmp_path / T.NAME; T.write(p, T.place_in_visit([_row('jbbb01aaq', 55000.5)])); mast = tmp_path / 'HST'; _disk(mast, [('jbbb01aaq', 55000.0, 'F814W')], [])
    with pytest.raises(T.OrbitTableError, match='EXPSTART 55000.0 on disk, 55000.5 known before'): T.add_visit(p, 'jbbb01', mast)


def test_the_values_used_are_recorded_and_the_export_refuses_others(tmp_path):
    m = P.PosCorrBasis(_model(tmp_path)); meta = {}; h = _hdr('jaaa01abq'); P.record_status(meta, m, m.bias(_tbl(), h))
    rec = json.loads(json.dumps(P.orbit_summary({'jaaa01abq': meta, 'none': None})))['jaaa01abq']
    P.check_recorded_orbit(rec, m, 'jaaa01abq')
    with pytest.raises(ValueError, match='did not record its orbit values'): P.check_recorded_orbit(None, m, 'jaaa01abq')
    T.write(tmp_path / T.NAME, T.place_in_visit([_row('jaaa01zzq', 54999.0)] + [dict(r) for r in VISIT])); n = P.PosCorrBasis(f'{tmp_path}:t'); n.bias(_tbl(), h)
    with pytest.raises(ValueError, match='orbit values of the fit .* are not those of the model now'): P.check_recorded_orbit(rec, n, 'jaaa01abq')
    P.check_recorded_orbit(None, types.SimpleNamespace(), 'x')          # a correction without orbit terms
    (tmp_path / 'o').mkdir(); o = P.PosCorrBasis(_model(tmp_path / 'o', rows=None)); o.bias(_tbl(), h); P.check_recorded_orbit(None, o, 'jaaa01abq')   # no table: as before


# ---- audit review 500 ----------------------------------------------------------------------------------------------------------------
def test_an_image_without_a_model_does_not_get_the_values_of_the_image_before(tmp_path):
    m = P.PosCorrBasis(_model(tmp_path)); a, b = {}, {}
    P.record_status(a, m, m.bias(_tbl(), _hdr('jaaa01abq'))); P.record_status(b, m, m.bias(_tbl(), dict(_hdr('jaaa01aaq'), FILTER1='F555W')))
    assert a['pos_corr_orbit']['track'] and b == {'pos_corr_status': 'unmapped'}


def _three(tmp_path, table):
    """main model + prior + base model of the prior, all with orbit terms; an exposure with a catalogue.  Returns (spec, flc)."""
    from tests.test_pos_corr_gauge import _catalog
    for d in ('main', 'base', 'exp'): (tmp_path / d).mkdir()
    main, base = _model(tmp_path / 'main', rows=None), _model(tmp_path / 'base', rows=None); flc, _ = _catalog(str(tmp_path / 'exp'))
    z = np.load(tmp_path / 'base/basis_ACS_WFC_F814W_t.npz'); bx = z['bx'].copy(); bx[-3 * len(P.ORBIT_FEATURES):] = 0.5; np.savez(tmp_path / 'base/basis_ACS_WFC_F814W_t.npz', bx=bx, by=bx)
    seg = dict(spans=[2002.0, 2009.4, 2024.45, 2027.0], knots=[[], [], []], filters=[], use_filter=False, use_orbit=True)
    n = len(R.design_row(seg, 2009.5, 'F814W', np.zeros(9), P.ORBIT_FEATURES))
    pr = dict(version='test', orbit_features=P.ORBIT_FEATURES, base_ref=base, targets=list(R.TARGETS),
              detectors={'ACS/WFC': dict(spec=seg, targets={k: dict(beta=[0.0] * (n - 1) + [1e-6], tau=1e-5, base='P') for k in R.TARGETS})})
    (tmp_path / 'prior.json').write_text(json.dumps(pr))
    if table: T.write(tmp_path / 'main' / T.NAME, T.place_in_visit([_row('jtest01aaq'[:9], 55000.0), _row('jtest01ab', 55000.25)]))
    return f'{main}#gauge=affine6,gauge_ref=prior:{tmp_path}/prior.json', flc


def test_main_model_prior_and_the_base_of_the_prior_read_one_table_and_never_the_field(tmp_path, monkeypatch):
    from astropy.io import fits
    spec, flc = _three(tmp_path, table=True); cat = fits.getdata(flc.replace('_flc.fits', '_flc_catalog.fits')); used = []
    for f in ('visit_orbit_context', '_scan_orbit_context', 'find_jit', 'orbit_features'): monkeypatch.setattr(P, f, lambda *a, _f=f, **k: pytest.fail(f'the field folder was read: {_f}'))
    get = T.OrbitTable.get; monkeypatch.setattr(T.OrbitTable, 'get', lambda self, i: (used.append(self.path), get(self, i))[1])
    m = P.make_pos_corr(spec); h = dict(_hdr('jtest01ab'), _flc_path=flc); b = m.bias(cat, h); assert m.last_status == 'applied' and np.isfinite(b[0]).all()
    base = m.ref._base.base; assert base.dir.endswith('base') and base.last_orbit == m.last_orbit and base.last_orbit['source'].startswith('table') and len(used) >= 3
    # the same without handing down: the base goes to the field's folder (the test can fail)
    monkeypatch.setattr(T, 'hand_down', lambda *a: None)
    with pytest.raises(pytest.fail.Exception, match='the field folder was read'): P.make_pos_corr(spec).bias(cat, h)


def test_without_a_table_the_three_are_as_before(tmp_path):
    from astropy.io import fits
    spec, flc = _three(tmp_path, table=False); m = P.make_pos_corr(spec); m.bias(fits.getdata(flc.replace('_flc.fits', '_flc_catalog.fits')), dict(_hdr('jtest01ab'), _flc_path=flc))
    assert m.last_orbit['source'] == 'field' and m.ref._base.base.orbit_table is None


def _fit(tmp_path):
    m = P.PosCorrBasis(_model(tmp_path)); meta = {}; P.record_status(meta, m, m.bias(_tbl(), _hdr('jaaa01abq'))); spec = f'{tmp_path}:t'
    return dict(pos_corr_model=spec, pos_corr_orbit=P.orbit_summary({'jaaa01abq': meta}), pos_corr_orbit_table=T.record(spec), model_file_sha256={}), spec


@pytest.mark.parametrize('new,why', [('jaaa01zzq', 'orbit values of 1 image'), ('jccc01aaq', '')])
def test_a_stored_alignment_is_judged_by_the_values_of_its_images_not_by_the_hash_of_the_table(tmp_path, new, why):
    from bp3m import run_provenance as V
    cfg, spec = _fit(tmp_path); cfg = json.loads(json.dumps(cfg)); assert T.recorded_reason(cfg, spec) == '' and not any('orbit_table' in f for f in V.gdc_model_files(spec))
    V.check_files(cfg, 'v2', 'v1')
    rows = [r for v in ('jaaa01', 'jccc01') for r in T.place_in_visit([dict(x) for x in VISIT + [_row(new, 54999.0)] if x['image'][:6] == v])]; T.write(tmp_path / T.NAME, rows)
    assert T.record(spec)['sha256'] != cfg['pos_corr_orbit_table']['sha256'] and T.recorded_reason(cfg, spec).startswith(why) and bool(T.recorded_reason(cfg, spec)) == bool(why)
    if why:
        with pytest.raises(SystemExit, match='orbit values of 1 image'): V.check_files(cfg, 'v2', 'v1')
    else: V.check_files(cfg, 'v2', 'v1')
    assert 'recorded no orbit values' in T.recorded_reason(dict(cfg, pos_corr_orbit=None), spec)


def test_the_stored_single_fits_ask_the_same_question(tmp_path):
    from bp3m import indv_cache as IC
    from tests.test_indv_cache_1229 import _pair
    (tmp_path / 'm').mkdir(); rec, spec = _fit(tmp_path / 'm'); cfg, d, run = _pair(tmp_path, tmp_path / 'modes_x.npz', [128, 256], image='jaaa01abq'); cfg.update(rec); assert IC.stale(cfg, d, run) == ''
    T.write(tmp_path / 'm' / T.NAME, T.place_in_visit([dict(r) for r in VISIT + [_row('jaaa01zzq', 54999.0)]])); assert IC.stale(cfg, d, run) == 'orbit values of the distortion model'


def test_two_folders_with_parts_of_the_visit_and_the_count_that_is_printed(tmp_path):
    p = tmp_path / T.NAME; T.write(p, T.place_in_visit([dict(r) for r in VISIT])); a, b, out = tmp_path / 'A', tmp_path / 'B', []
    _disk(a, [('jbbb01aaq', 55000.0, 'F814W')], []); _disk(b, [('jbbb01abq', 55000.125, 'F814W')], ['jbbb01abq'])
    assert T.add_visit(p, 'jbbb01', [a, b], log=out.append) == (['jbbb01aaq', 'jbbb01abq'], []); r = T.OrbitTable(p).rows
    assert r['jbbb01abq']['t_in_visit_h'] == pytest.approx(3) and '2 exposure(s) found, 0 in the table before, 2 now' in out[-1] and 'not seen' in out[-1]


def _add(a): return T.add_visit(*a)


def test_visits_added_at_the_same_time_are_all_kept(tmp_path):
    from multiprocessing import get_context
    p = tmp_path / T.NAME; T.write(p, T.place_in_visit([dict(r) for r in VISIT])); V = [f'jbb{c}01' for c in 'abcdef']
    for v in V: _disk(tmp_path / v, [(v + 'aaq', 55000.0, 'F814W')], [])
    with get_context('spawn').Pool(6) as q: q.map(_add, [(str(p), v, str(tmp_path / v)) for v in V])
    assert {v + 'aaq' for v in V} <= set(T.OrbitTable(p).rows)


def _match_a_made_image(tmp_path, monkeypatch, known, rows=60):
    """The real matcher on a small made image; rows=0: a catalogue without a detection.  Returns status, number, error, log, folder."""
    import pandas as pd
    from astropy.io import fits
    from bp3m import match_files as MF
    from bp3m.pipeline import cross_match as CM
    from tests import test_fixes3_1129 as T3
    from gaia_cross_match import cross_match as C
    monkeypatch.setenv('BP3M_GAIA_RELEASE', 'dr3'); MF.clear(); C._PCM_CACHE.clear(); (tmp_path / 'm').mkdir(); spec = _model(tmp_path / 'm'); name = 'jaaa01abq' if known else 'jaaa02aaq'
    d = tmp_path / name; d.mkdir(); rng = np.random.default_rng(3); n = 60; x, y = rng.uniform(100, 3900, n), rng.uniform(100, 1900, n)
    h = fits.PrimaryHDU(); s = fits.ImageHDU(np.zeros((4, 4), 'f4'), name='SCI')
    for k, v in dict(ROOTNAME=name, INSTRUME='ACS', DETECTOR='WFC', FILTER1='F814W', FILTER2='CLEAR2L', EXPSTART=55000.25, EXPEND=55000.26, EXPTIME=500.0).items(): h.header[k] = v
    for k, v in dict(CRVAL1=10.0, CRVAL2=-30.0, CRPIX1=2048.0, CRPIX2=1024.0, ORIENTAT=0.0, EXTVER=1, CCDCHIP=2).items(): s.header[k] = v
    fits.HDUList([h, s]).writeto(d / f'{name}_flc.fits')
    c = dict(x=x, y=y, x_gdc=x, y_gdc=y, mag=rng.uniform(-13, -9, n), mag_gdc=rng.uniform(-13, -9, n), mag_st_gdc=rng.uniform(18, 21, n), mag_err_gdc=np.full(n, .01), sky=np.full(n, 10.),
             cov_xx_gdc=np.full(n, 1e-4), cov_yy_gdc=np.full(n, 1e-4), cov_xy_gdc=np.zeros(n), **{k: np.full(n, .05) for k in ('qfit', 'chi2', 'concentration', 'psf_frac', 'n_sat', 'n_neighbors', 'dist_nearest', 'dist_nearest_brighter', 'flux')})
    mag_st = c['mag_st_gdc']
    c = {q_: v[:rows] for q_, v in c.items()}
    fits.BinTableHDU.from_columns([fits.Column(k, 'D', array=v) for k, v in c.items()] + [fits.Column('chip_ext', 'J', array=np.ones(rows, int)), fits.Column('is_star_candidate', 'L', array=np.ones(rows, bool))]).writeto(d / f'{name}_flc_catalog.fits')
    g = dict(source_id=np.arange(1, n + 1) * 128, ra=10 + (2048 - x) * 0.05 / 3600 / np.cos(np.radians(30)), dec=-30 + (y - 1024) * 0.05 / 3600, gmag=mag_st, ruwe=np.ones(n), pmra=np.zeros(n), pmdec=np.zeros(n), parallax=np.zeros(n))
    g.update({k: np.full(n, .1) for k in ('ra_error', 'dec_error', 'pmra_error', 'pmdec_error', 'parallax_error')}); g.update({k: np.ones(n) for k in ('bp_rp', 'nu_eff_used_in_astrometry')}, pseudocolour=np.full(n, np.nan), ecl_lat=np.full(n, -20.0), astrometric_params_solved=np.full(n, 31), clean_label=np.ones(n, bool))
    g.update({f'{a}_{b}_corr': np.zeros(n) for a, b in (('ra', 'dec'), ('ra', 'parallax'), ('ra', 'pmra'), ('ra', 'pmdec'), ('dec', 'parallax'), ('dec', 'pmra'), ('dec', 'pmdec'), ('parallax', 'pmra'), ('parallax', 'pmdec'), ('pmra', 'pmdec'))})
    hst = dict(root=str(d), flc=str(d / f'{name}_flc.fits'), catalog=str(d / f'{name}_flc_catalog.fits')); pm = dict(T3._params(spec), gdc_id=CM.catalog_gdc_id(hst['catalog']))
    nm, k, err = CM._match_one((hst, pd.DataFrame(g), {'params_meta': pm, 'pos_corr_model': spec})); st = json.loads((d / f'xmatch_status_{MF.key_for(pm)}.json').read_text()); MF.clear(); C._PCM_CACHE.clear()
    log = ''.join(p.read_text() for p in d.glob('processing_log*'))
    return st, k, err, log, d


@pytest.mark.parametrize('known', [True, False])
def test_the_match_of_an_image_whose_correction_fails_is_an_error_and_not_a_match_without_it(tmp_path, monkeypatch, known):
    """With the exposure in the table the correction is applied; without, status 'error', no match stored."""
    st, k, err, log, d = _match_a_made_image(tmp_path, monkeypatch, known)
    if known: assert err is None and st['status'] != 'error' and 'Learned GDC correction applied' in log
    else: assert st['status'] == 'error' and k == 0 and 'jaaa02aaq is not in the orbit table' in err and not list(d.glob('matched_gaia*'))


@pytest.mark.parametrize('known', [True, False])
def test_an_image_without_a_detection_is_failed_and_no_error_of_the_correction(tmp_path, monkeypatch, known):
    """12-30: 27 images of two fields have catalogues of 0 rows.  There is nothing to correct: 'failed' as before, never 'error' (the field would stop at every run)."""
    st, k, err, log, d = _match_a_made_image(tmp_path, monkeypatch, known, rows=0)
    assert err is None and st['status'] == 'failed' and k == 0 and not list(d.glob('matched_gaia*')), (err, st)
    assert 'no detection in the catalogue' in log and 'PHOTFLAM' not in log


def _track(n=61, step=3.0, inc=28.5):
    """a circular orbit as a jitter file gives it: seconds, latitude, longitude of the ground point"""
    s = np.arange(n) * step; u = np.radians(40 + 0.0629 * s); i = np.radians(inc)
    return s, np.degrees(np.arcsin(np.sin(i) * np.sin(u))), (np.degrees(np.arctan2(np.cos(i) * np.sin(u), np.cos(u))) - 360.98564736629 * s / 86400 + 25) % 360


@pytest.mark.parametrize('bad,want', [((), (0, 30, 60)), ((0,), (1, 30, 60)), ((30,), (0, 29, 60)), ((60,), (0, 30, 59)), ((0, 1, 30, 29), (2, 31, 60)), ((17,), (0, 30, 60))])
def test_a_sample_off_the_orbit_is_replaced_by_the_nearest_good_one(bad, want):
    s, la, lo = _track(); la = la.copy()
    for k in bad: la[k] = -la[k] + 3
    assert T.good_samples(s, la, lo) == want


@pytest.mark.parametrize('n,bad,want', [(3, (), (0, 1, 2)), (3, (1,), None), (4, (0,), (1, 2, 3)), (61, tuple(range(61)), None)])
def test_a_track_without_three_good_samples_is_no_track(n, bad, want):
    s, la, lo = _track(n); lo = lo.copy(); rng = np.random.default_rng(3)
    for k in bad: lo[k] = rng.uniform(0, 360)
    assert T.good_samples(s, la, lo) == want


def test_a_sample_that_is_not_a_number_is_not_used():
    s, la, lo = _track(); la = la.copy(); la[30] = np.nan
    assert T.good_samples(s, la, lo) == (0, 29, 60)


def _jit(p, root, s, la, lo):
    h = fits.BinTableHDU.from_columns([fits.Column(k, 'D', array=x) for k, x in (('Seconds', s), ('Latitude', la), ('Longitude', lo))]); h.header['EXPNAME'] = root[:8] + 'j'; fits.HDUList([fits.PrimaryHDU(), h]).writeto(p, overwrite=True); return str(p)


def test_the_phase_with_a_bad_sample_is_that_of_the_whole_track_and_a_good_track_is_untouched(tmp_path):
    s, la, lo = _track(); h = dict(HDR, ROOTNAME='jbbb01aaq', EXPSTART=56000.0, EXPEND=56000.0 + 180 / 86400, CRVAL1=10.0, CRVAL2=-30.0)
    old, ok = P.orbit_features(h, _jit(tmp_path / 'a_jit.fits', 'jbbb01aaq', s, la, lo)); new, ok2 = P.orbit_features(h, str(tmp_path / 'a_jit.fits'), pick=T.good_samples)
    assert ok and ok2 and np.allclose(old, new, rtol=0, atol=0.005)          # samples at start, middle and end: the same (0.5 ppm; phase far better)
    for k in (0, 30, 60):
        b = la.copy(); b[k] = -60.0; j = _jit(tmp_path / f'b{k}_jit.fits', 'jbbb01aaq', s, b, lo)
        was, _ = P.orbit_features(h, j); now, ok3 = P.orbit_features(h, j, pick=T.good_samples)
        assert ok3 and np.abs(now - new).max() < 0.02, (k, now - new)
        assert np.abs(was - old).max() > 0.05                               # seen without the repair (at least the velocity, set to 0: it was 0.08)
    j = _jit(tmp_path / 'c_jit.fits', 'jbbb01aaq', s[:3], np.array([la[0], -50.0, la[2]]), lo[:3]); z, ok4 = P.orbit_features(h, j, pick=T.good_samples); assert not ok4 and not np.any(z)


def test_an_error_while_the_table_is_made_is_not_an_exposure_without_a_track(tmp_path):
    s, la, lo = _track(); j = _jit(tmp_path / 'a_jit.fits', 'jbbb01aaq', s, la, lo); h = dict(HDR, ROOTNAME='jbbb01aaq')      # no pointing
    assert P.orbit_features(h, j)[1] is False                   # as before for a model without a table
    with pytest.raises(TypeError): P.orbit_features(h, j, pick=T.good_samples)


def test_a_track_of_which_half_is_off_the_orbit_is_no_track():
    s, la, lo = _track(); a, b = la.copy(), la.copy(); a[:31] += 40; b[:20] += 40
    assert T.good_samples(s, a, lo) is None and T.good_samples(s, b, lo) == (20, 30, 60)


@pytest.mark.parametrize('first,n', [(0.0, 4), (1.95, 4), (2.0, 3)])
def test_a_short_exposure_has_the_velocity_of_the_long_one_around_it(tmp_path, first, n):
    """samples of 3 s that do not begin with the exposure: with start / middle / end as their times the velocity is off by several ppm"""
    s, la, lo = _track(121, 1.0); h = dict(HDR, ROOTNAME='jbbb01aaq', EXPSTART=56000.0, EXPEND=56000.0 + 120 / 86400, CRVAL1=100.0, CRVAL2=20.0); f = P.ORBIT_FEATURES.index
    long, _ = P.orbit_features(h, _jit(tmp_path / 'l_jit.fits', 'jbbb01aaq', s, la, lo), pick=T.good_samples)
    k = np.arange(50, 50 + 3 * n, 3); t0 = 56000.0 + (50 - first) / 86400; hs = dict(h, EXPSTART=t0, EXPEND=t0 + 12 / 86400); j = _jit(tmp_path / 's_jit.fits', 'jbbb01aaq', s[k] - 50 + first, la[k], lo[k])
    short, ok = P.orbit_features(hs, j, pick=T.good_samples); was, _ = P.orbit_features(hs, j); i, d = f('va_tot_ppm'), f('va_drift_ppm')
    assert ok and abs(short[i] - long[i]) < 0.005 and abs(short[d]) < 0.02          # 0.5 ppm, 0.2 ppm
    assert max(abs(was[i] - long[i]), abs(was[d])) > 0.02


def test_a_track_without_motion_has_the_velocity_of_the_earth_alone_and_no_drift(tmp_path):
    v, d = T.hst_velocity(56000.0, [6900., 0., 0.], [6900., 0., 0.], [6900., 0., 0.], 0.5); assert not v.any() and not d.any()
    v, d = T.hst_velocity(56000.0, [6900., 0., 0.], [6900., 7., 0.], [6900., 14., 0.], 2.0); assert 7.5 < v[1] < 7.7 and abs(v[0]) < 0.01 and d[0] == pytest.approx(-0.0042, abs=2e-4)


def test_the_spread_of_an_ordinary_early_track_is_no_glitch_and_a_track_that_stands_still_is_none():
    s, la, lo = _track(); rng = np.random.default_rng(1)
    assert T.good_samples(s, la + rng.normal(0, 0.7, 61), lo) == (0, 30, 60)
    assert T.good_samples(s, np.full(61, la[0]), lo[0] + 0.004 * s) is None


@pytest.mark.parametrize('span', [5, 600, 2400, 2800, 2880, 2900, 3200, 4000])
def test_the_velocity_is_right_beyond_half_an_orbit(span):
    """audit review 526: from r0 x r1 it had the wrong sign from 2,880 s on (15 km/s off)"""
    w = np.radians(0.0631); i = np.radians(28.5); R = 6940.0
    p = lambda t: R * np.array([np.cos(w * t), np.sin(w * t) * np.cos(i), np.sin(w * t) * np.sin(i)]); v = lambda t: w * R * np.array([-np.sin(w * t), np.cos(w * t) * np.cos(i), np.cos(w * t) * np.sin(i)])
    got, half = T.hst_velocity(59000.0, p(0), p(span / 2), p(span), span)
    assert np.linalg.norm(got - v(span / 2)) < 0.1 and np.linalg.norm(half + w ** 2 * p(span / 2) * span / 4) < 0.01 * w ** 2 * R * span / 4


def test_a_header_position_far_from_the_target_is_not_used_and_said(tmp_path, capsys):
    i = 'jccc01aaq'; f = P.ORBIT_FEATURES.index('va_tot_ppm'); rows = [(i, 56000.0, 'F814W')]
    for n, ra, dec in (('good', 10.0, -30.0), ('near', 10.9, -30.0), ('bad', 0.58, 0.08), ('turn', 370.0, -30.0)):
        _disk(tmp_path / n, rows, [i])
        with fits.open(tmp_path / n / i / f'{i}_flc.fits', mode='update') as h: h[1].header['CRVAL1'] = ra; h[1].header['CRVAL2'] = dec
    capsys.readouterr(); v = {}; said = {}
    for n in ('good', 'near', 'bad', 'turn'): v[n] = T.scan_visit(tmp_path / n, 'jccc01')[0]['va_tot_ppm']; said[n] = capsys.readouterr().out
    assert v['good'] != 0 and v['bad'] == v['good'] and v['turn'] == pytest.approx(v['good'], abs=1e-6) and v['near'] != v['good']
    assert i in said['bad'] and 'the target is used' in said['bad'] and not (said['good'] + said['near'] + said['turn']).strip()
