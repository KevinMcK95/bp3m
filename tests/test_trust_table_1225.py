"""12-25 (trust wiring step 2, audit review 58): the per-field trust table.  Written whole, no time stamp, sorted keys;
staleness by content; record mode only."""
import inspect, json, random
import numpy as np, pytest
from astropy.io import fits
from bp3m.pipeline import trust_table as TT
from bp3m import match_files as MF, match_trust as MT

PM = {'a': 1}                                    # common params (no gdc_id)


def _image(tmp, name, status='success', sx=0.0, sy=0.0, n=30, verdict='pass', origin=('own_search', 50), wcs='IDC_x', extra=None):
    d = tmp / name; d.mkdir()
    h = fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.zeros((2, 2), 'f4'))]); h[0].header['EXPSTART'] = 55000.0 + len(name) + sx
    h[1].header['WCSNAME'] = wcs; flc = d / f'{name}_flc.fits'; h.writeto(flc)
    f = {'root': str(d), 'flc': str(flc), 'catalog': str(d / 'none_catalog.fits')}
    k = MF.resolve(d, PM)['key']; nm = MF.names(k)
    st = {'status': status, 'n_matched': n if status == 'success' else 0, 'params': MF.image_params(d, PM)}
    if status == 'success':
        st['abs_brightness'] = {'verdict': verdict, 'n_gaia_pm': n, 'diff': 0.2}
        if origin is not None:
            st['origin'] = MT.make_origin(origin[0], search_px=origin[1]) if origin[0] == 'own_search' else MT.make_origin(origin[0], guess_from=['x'])
        (d / nm['transformation']).write_text('parameter,value\nA,1\nB,0\nC,0\nD,1\nxs_o,100\nys_o,100\n'
                                              f'xt_o,{100 + sx}\nyt_o,{100 + sy}\nx_cen,2048\ny_cen,1024\n')
        (d / nm['matched']).write_text('hst_mag_ab,gaia_gmag,has_gaia_pms\n20,19,True\n')
    st.update(extra or {})
    (d / nm['status']).write_text(json.dumps(st)); MF.invalidate()
    return f


def _field(tmp):
    return [_image(tmp, 'iabc01a1q', sx=10.0, sy=-4.0), _image(tmp, 'iabc01a2q', sx=10.3, sy=-4.2), _image(tmp, 'iabc01a3q', sx=10.1, sy=-3.9),
            _image(tmp, 'iabc01a4q', sx=10.2, sy=-4.1, n=4, origin=('group_pass', None)),        # placed, agrees
            _image(tmp, 'iabc01a5q', sx=300.0, sy=80.0, n=6, verdict='reject'),                   # brightness
            _image(tmp, 'iabc01a6q', status='failed'),
            _image(tmp, 'iabc02b1q', sx=1.0, sy=1.0)]                                             # alone in its visit


def test_shift_and_placed():
    assert TT.placed_of({'origin': {'how': 'own_search', 'search_px': 50}}) == (False, 'origin')
    assert TT.placed_of({'origin': {'how': 'drift_search'}}) == (True, 'origin')
    assert TT.placed_of({'group_pass': {'result': 'accepted'}}) == (True, 'derived')
    assert TT.placed_of({'group_pass': {'result': 'complete (no recoverable master stars)'}}) == (False, 'derived')
    assert TT.placed_of({'group_pass': {'result': 'x'}, 'seed_retry': {'result': 'ok'}}) == (True, 'derived')
    assert TT.placed_of({}) == (None, 'unknown')
    assert all(np.isnan(v) for v in TT.shift_of('/nonexistent/file.csv'))


def test_table_states_and_bit_identity(tmp_path):
    F = _field(tmp_path); a = TT.write(tmp_path, F, PM, 'rk1').read_bytes()
    tab = json.loads(a); im = tab['images']
    assert set(im) == {'iabc01a1q', 'iabc01a2q', 'iabc01a3q', 'iabc01a4q', 'iabc01a5q', 'iabc02b1q'}           # the failed one has no row
    assert abs(im['iabc01a1q']['sx'] - 10.0) < 1e-9 and abs(im['iabc01a1q']['sy'] + 4.0) < 1e-9
    assert im['iabc01a1q']['state'] == 'trusted' and im['iabc01a1q']['basis'] == 'siblings' and im['iabc01a1q']['usable']['gdc_labels']
    assert im['iabc01a4q']['state'] == 'trusted' and im['iabc01a4q']['label'] == 'placed from sibling' and not im['iabc01a4q']['usable']['reference_or_guess']
    assert im['iabc01a5q']['state'] == 'not_trusted' and im['iabc02b1q']['state'] == 'unchecked'
    assert tab['meta']['n_status'] == 7 and tab['meta']['n_accepted'] == 6 and 'timestamp' not in json.dumps(tab)
    for seed in (1, 2, 3):                                                   # any order of the folders: the same bytes
        G = list(F); random.Random(seed).shuffle(G)
        assert TT.write(tmp_path, G, PM, 'rk1').read_bytes() == a
    assert not list(tmp_path.glob('*.tmp'))


def test_stale_by_content(tmp_path):
    F = _field(tmp_path); TT.write(tmp_path, F, PM, 'rk1')
    assert TT.read_table(tmp_path, F, PM, 'rk1')['meta']['run_key'] == 'rk1'
    with pytest.raises(RuntimeError, match='missing'):
        TT.read_table(tmp_path, F, PM, 'other')
    (tmp_path / 'match_trust_other.json').write_text((tmp_path / 'match_trust_rk1.json').read_text())
    with pytest.raises(RuntimeError, match='run key'):
        TT.read_table(tmp_path, F, PM, 'other')
    with pytest.raises(RuntimeError, match='STALE'):                         # one image removed
        TT.read_table(tmp_path, F[:-1], PM, 'rk1')
    G = F + [_image(tmp_path, 'iabc02b2q', sx=1.1, sy=1.0)]
    with pytest.raises(RuntimeError, match='STALE'):                         # one image added
        TT.read_table(tmp_path, G, PM, 'rk1')
    sp = next((tmp_path / 'iabc01a6q').glob('xmatch_status_*.json')); st = json.loads(sp.read_text()); st['reason'] = 'changed'
    sp.write_text(json.dumps(st)); MF.invalidate()
    with pytest.raises(RuntimeError, match='STALE'):                         # one status file changed (a failed one counts)
        TT.read_table(tmp_path, F, PM, 'rk1')
    import os, time
    TT.write(tmp_path, F, PM, 'rk1'); os.utime(sp, (time.time() + 5000, time.time() + 5000))
    TT.read_table(tmp_path, F, PM, 'rk1')                                    # a newer file TIME alone is not stale


def test_old_status_without_brightness_or_origin(tmp_path):
    f = _image(tmp_path, 'iabc03c1q', sx=2.0, sy=2.0, origin=None); sp = next((tmp_path / 'iabc03c1q').glob('xmatch_status_*.json'))
    st = json.loads(sp.read_text()); del st['abs_brightness']; sp.write_text(json.dumps(st)); MF.invalidate()
    r = json.loads(TT.write(tmp_path, [f], PM, 'rk').read_text())
    row = r['images']['iabc03c1q']
    assert row['placed'] is None and row['placed_source'] == 'unknown' and row['brightness_source'] == 'judged now'


def test_mode_and_hook(monkeypatch):
    monkeypatch.delenv(TT.ENV, raising=False); assert TT.mode() == 'record'
    monkeypatch.setenv(TT.ENV, 'on')
    with pytest.raises(NotImplementedError):
        TT.mode()
    monkeypatch.setenv(TT.ENV, 'yes')
    with pytest.raises(ValueError):
        TT.mode()
    from bp3m.pipeline import cross_match as CM
    src = inspect.getsource(CM.run_cross_match)
    assert src.index('_finalize()\n    if _xm_errors') < src.index('_tt.write(') < src.index('Running cross-image validation')
    assert src.count('_tt.write(') == 1
