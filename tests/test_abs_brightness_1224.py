"""12-24 (Kevin's decision 3; audit reviews 31-36): the absolute brightness check of a match.  Rule and numbers frozen with the
audit: reject beyond 5 mag only with fewer than 20 Gaia-motion stars; label at 20 or more; 'not judged' is never a pass."""
import numpy as np
import pytest
from bp3m import abs_brightness as AB


@pytest.fixture
def ref(tmp_path):
    p = tmp_path / 'ref.csv'
    p.write_text('# test table\ncamera,filter,reference,n_images\nACS/WFC,F814W,-0.40,900\nWFC3/UVIS,F336W,1.80,121\n'
                 'WFC3/UVIS,F467M,0.90,3\n')
    AB._load.cache_clear()
    return str(p)


def _m(n, off, n_nopm=0):
    g = np.linspace(17, 20, n + n_nopm); h = g + off; pm = np.r_[np.ones(n, bool), np.zeros(n_nopm, bool)]
    return h, g, pm


def test_true_match_passes(ref):
    r = AB.judge(*_m(8, -0.35), 'ACS/WFC', 'F814W', ref)
    assert r['verdict'] == 'pass' and r['n_gaia_pm'] == 8 and abs(r['diff'] - 0.05) < 1e-9 and r['reason'] == ''


def test_spike_match_is_rejected_and_boundary(ref):
    r = AB.judge(*_m(4, -0.40 + 8.7), 'ACS/WFC', 'F814W', ref)            # a 9th-magnitude star "matched" at 18th
    assert r['verdict'] == 'reject' and 'spike' in r['reason'] and abs(r['diff'] - 8.7) < 1e-9
    assert AB.judge(*_m(4, -0.40 - 5.01), 'ACS/WFC', 'F814W', ref)['verdict'] == 'reject'      # both signs
    assert AB.judge(*_m(4, -0.40 + 4.99), 'ACS/WFC', 'F814W', ref)['verdict'] == 'pass'        # just inside the limit
    assert AB.judge(*_m(19, -0.40 + 5.5), 'ACS/WFC', 'F814W', ref)['verdict'] == 'reject'      # 19 stars: still rejected


def test_many_stars_are_labelled_not_rejected(ref):
    r = AB.judge(*_m(20, 1.80 + 5.5), 'WFC3/UVIS', 'F336W', ref)          # e.g. a strongly reddened bulge field in the blue
    assert r['verdict'] == 'label' and 'labelled only' in r['reason']


def test_not_judged_is_said_and_is_not_a_pass(ref):
    r = AB.judge(*_m(0, 9.0, n_nopm=5), 'ACS/WFC', 'F814W', ref)          # only stars without Gaia motions
    assert r['verdict'] == 'not_judged' and r['value'] is None and 'no matched star' in r['reason']
    r = AB.judge(*_m(6, 9.0), 'WFC3/IR', 'F160W', ref)                    # no reference for this camera / filter
    assert r['verdict'] == 'not_judged' and 'no reference' in r['reason']
    r = AB.judge(*_m(6, 9.0), 'WFC3/UVIS', 'F467M', ref)                  # reference from 3 images only (< 5): not used
    assert r['verdict'] == 'not_judged'
    r = AB.judge(*_m(6, 9.0), 'WFC3/UVIS', 'F814W', ref)                  # the filter exists for ANOTHER camera only
    assert r['verdict'] == 'not_judged'


def test_only_gaia_motion_rows_count_and_nan_is_ignored(ref):
    h, g, pm = _m(5, -0.40, n_nopm=30); h[5:] += 9.0                      # 30 rows without motions far off: ignored
    assert AB.judge(h, g, pm, 'ACS/WFC', 'F814W', ref)['verdict'] == 'pass'
    h[0] = np.nan
    r = AB.judge(h, g, pm, 'ACS/WFC', 'F814W', ref)
    assert r['n_gaia_pm'] == 4 and r['verdict'] == 'pass'


def test_missing_table_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        AB.judge(*_m(5, 0.0), 'ACS/WFC', 'F814W', str(tmp_path / 'none.csv'))
    p = tmp_path / 'empty.csv'; p.write_text('camera,filter,reference,n_images\n'); AB._load.cache_clear()
    with pytest.raises(ValueError):
        AB.judge(*_m(5, 0.0), 'ACS/WFC', 'F814W', str(p))


# ---- the frozen table and the wiring (12-24) ----
def test_frozen_table_is_packaged_and_complete():
    AB._load.cache_clear()
    assert AB.REF_FILE.is_file()
    import re, pathlib
    assert 'data/abs_brightness_reference.csv' in (pathlib.Path(AB.__file__).resolve().parents[1] / 'pyproject.toml').read_text()
    for cam, f in (('ACS/WFC', 'F606W'), ('ACS/WFC', 'F814W'), ('WFC3/UVIS', 'F606W'), ('WFC3/UVIS', 'F814W'), ('WFC3/UVIS', 'F275W')):
        assert AB.reference(cam, f) is not None, (cam, f)
    assert abs(AB.reference('ACS/WFC', 'F814W') - (-0.294)) < 0.01 and abs(AB.reference('WFC3/UVIS', 'F606W') - 0.401) < 0.01
    assert AB.reference('WFC3/IR', 'F160W') is None


def _files(tmp_path, off, n=4, cols=True, cam=('ACS', 'WFC'), filt='F814W'):
    import pandas as pd
    from astropy.io import fits
    g = np.linspace(17, 19, n)
    d = {'gaia_source_id': np.arange(n), 'gaia_gmag': g, 'has_gaia_pms': np.ones(n, bool)}
    if cols:
        d['hst_mag_ab'] = g + off
    m = tmp_path / 'matched_gaia.csv'; pd.DataFrame(d).to_csv(m, index=False)
    h = fits.Header(); h['INSTRUME'], h['DETECTOR'], h['FILTER1'], h['FILTER2'] = cam[0], cam[1], 'CLEAR1L', filt
    flc = tmp_path / 'x_flc.fits'; fits.PrimaryHDU(header=h).writeto(flc)
    return m, flc


def test_judge_files_reads_camera_filter_and_columns(tmp_path, ref):
    m, flc = _files(tmp_path, -0.40 + 8.3)
    r = AB.judge_files(m, flc, ref)
    assert r['verdict'] == 'reject' and r['camera'] == 'ACS/WFC' and r['filter'] == 'F814W' and r['n_gaia_pm'] == 4


def test_judge_files_without_the_columns_is_not_judged(tmp_path, ref):
    m, flc = _files(tmp_path, 0.0, cols=False)
    r = AB.judge_files(m, flc, ref)
    assert r['verdict'] == 'not_judged' and 'hst_mag_ab' in r['reason']
    with pytest.raises(FileNotFoundError):                       # ... but a missing table is still an error
        AB.judge_files(m, flc, str(tmp_path / 'none.csv'))


def test_status_writer_refuses_a_success_without_a_verdict(tmp_path):
    from bp3m.pipeline import cross_match as CM
    p = {'gdc_id': 'g'}
    for bad in (None, {}, {'verdict': 'reject'}, {'verdict': 'reject', 'gate': 'on'}):
        with pytest.raises(RuntimeError, match='abs_brightness'):
            CM._write_xmatch_status(tmp_path, 'success', p, n_matched=5, abs_brightness=bad)
    assert not list(tmp_path.glob('xmatch_status_*.json'))       # nothing was written
    CM._write_xmatch_status(tmp_path, 'success', p, n_matched=5, abs_brightness={'verdict': 'pass', 'diff': 0.1},
                            origin={'how': 'own_search', 'search_px': 50})      # 12-25: a success also needs its origin
    import json
    st = json.loads(next(tmp_path.glob('xmatch_status_*.json')).read_text())
    assert st['status'] == 'success' and st['abs_brightness']['verdict'] == 'pass'


def test_group_install_refuses_without_a_verdict(tmp_path):
    from types import SimpleNamespace
    from bp3m.pipeline import xmatch_groups as XG
    mem = SimpleNamespace(root=tmp_path, name='img')
    for bad in (None, {'verdict': 'reject'}, {'verdict': 'reject', 'gate': 'on'}):
        with pytest.raises(RuntimeError, match='abs_brightness'):
            XG._accept(mem, tmp_path, 5, {}, {}, True, None, abs_brightness=bad)


def test_every_place_that_records_a_success_passes_the_verdict():
    """A new place that writes status 'success' for a match must go through the gate.  This scans the cross-match
    code for such writes; add the gate (abs_brightness.judge_files) there, do not add the place to a list here."""
    import inspect, re
    from bp3m.pipeline import cross_match as CM, xmatch_groups as XG, xmatch_drift as XD, xmatch_seed_retry as SR
    import gaia_cross_match.cross_match as GC
    n_sites = 0
    for mod in (CM, XG, XD, SR, GC):
        src = inspect.getsource(mod)
        for mm in re.finditer(r"_write_xmatch_status\([^\n]*'success'[^\n]*", src):
            n_sites += 1
            assert 'abs_brightness=_abr' in mm.group(0), (mod.__name__, mm.group(0))
        for mm in re.finditer(r"'status': 'success'[^\n]*\n[^\n]*", src):                 # a status dict written directly
            n_sites += 1
            assert "'abs_brightness': abs_brightness" in mm.group(0), (mod.__name__, mm.group(0))
        for mm in re.finditer(r"(?<!def )_accept\([^\n]*", src):
            if mm.group(0).startswith('_accept(i['):                  # xmatch_drift's own numeric accept(n_old, n_new, resid)
                continue
            n_sites += 1
            assert 'abs_brightness=_abr' in mm.group(0), (mod.__name__, mm.group(0))
        assert "['status'] = 'success'" not in src.replace("i['status'], i['n'] = 'success', int(n)", '')
    assert n_sites == 5, n_sites          # 2 in cross_match (main, seeded retry), 1 dict in xmatch_groups, 2 _accept calls


# ---- gate mode and the frozen table's hash (audit review 47) ----
def test_gate_record_only_records_and_default_on_enforces(tmp_path, ref, monkeypatch):
    m, flc = _files(tmp_path, -0.40 + 8.3)
    monkeypatch.setenv(AB.GATE_ENV, 'record')                   # 12-25: 'record' is no longer the default (Kevin: default 'on'); by name it still only records
    r = AB.judge_files(m, flc, ref)
    assert AB.gate_mode() == 'record' and r['verdict'] == 'reject' and r['gate'] == 'record' and not AB.enforced(r)
    assert AB.require_kept(r, 'x') is r                         # written with the status, the match is kept
    monkeypatch.delenv(AB.GATE_ENV, raising=False)              # unset = 'on' since 12-25
    r = AB.judge_files(m, flc, ref)
    assert AB.gate_mode() == 'on' and r['gate'] == 'on' and AB.enforced(r)
    with pytest.raises(RuntimeError):
        AB.require_kept(r, 'x')
    monkeypatch.setenv(AB.GATE_ENV, 'yes')
    with pytest.raises(ValueError):
        AB.gate_mode()


def test_frozen_table_hash_is_checked(tmp_path, monkeypatch):
    import hashlib
    assert hashlib.sha256(AB.REF_FILE.read_bytes()).hexdigest() == AB.TABLE_SHA256
    bad = tmp_path / 'abs_brightness_reference.csv'; bad.write_text(AB.REF_FILE.read_text().replace('-0.29', '-0.39'))
    monkeypatch.setattr(AB, 'REF_FILE', bad); AB._check_frozen.cache_clear(); AB._load.cache_clear()
    with pytest.raises(RuntimeError, match='not the frozen table'):
        AB.reference('ACS/WFC', 'F814W')
    AB._check_frozen.cache_clear(); AB._load.cache_clear()


# ---- end to end through the main match (stubbed matcher, real writer) ----
def _spike_psi(hst, gaia_df, **kw):
    import pandas as pd
    from pathlib import Path
    r = Path(hst['root']); g = np.array([9.0, 9.5, 10.0, 10.5])
    pd.DataFrame({'hst_index': range(4), 'gaia_source_id': [128, 256, 384, 512], 'gaia_gmag': g, 'hst_mag_ab': g + 8.5,
                  'has_gaia_pms': True}).to_csv(r / 'matched_gaia.csv', index=False)
    pd.DataFrame({'parameter': ['ra_cen', 'chance_fa_prob'], 'value': [1.0, 0.0]}).to_csv(r / 'transformation.csv', index=False)
    (r / 'processing_log.txt').write_text('fake spike match\n')


@pytest.mark.parametrize('mode,status,n_out', [('record', 'success', 4), ('on', 'failed', 0)])
def test_main_match_records_or_rejects_a_spike_match(tmp_path, monkeypatch, mode, status, n_out):
    import json
    import pandas as pd
    import importlib.util, pathlib
    _sp = importlib.util.spec_from_file_location('_t3_helpers', pathlib.Path(__file__).with_name('test_fixes3_1129.py'))
    T3 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(T3)          # its _image / _params helpers
    import gaia_cross_match.cross_match as GCM
    from bp3m.pipeline import cross_match as CM
    from bp3m import match_files as MF
    MF.clear(); AB._load.cache_clear()
    monkeypatch.setenv(AB.GATE_ENV, mode); monkeypatch.setattr(GCM, 'process_single_image', _spike_psi)
    d = T3._image(tmp_path, 'jspike'); p = T3._params(T3.V4)
    hst = {'root': str(d), 'flc': str(d / 'jspike_flc.fits'), 'catalog': str(d / 'jspike_flc_catalog.fits')}
    pm = dict(p, gdc_id=CM.catalog_gdc_id(hst['catalog']))
    name, n, err = CM._match_one((hst, pd.DataFrame({'source_id': [1]}), {'params_meta': pm}))
    k = MF.key_for(pm); st = json.loads((d / f'xmatch_status_{k}.json').read_text())
    assert err is None and n == n_out and st['status'] == status
    assert st['abs_brightness']['verdict'] == 'reject' and st['abs_brightness']['gate'] == mode and st['abs_brightness']['table'] == AB.TABLE_VERSION
    assert (d / f'matched_gaia_{k}.csv').exists() == (mode == 'record')          # 'on': the candidate is not installed
    if mode == 'on':
        assert 'absolute brightness' in st['reason']
    MF.clear()


# ---- the limit follows the scatter in the ultraviolet (audit review 48) ----
def test_limits_of_the_frozen_table():
    AB._load.cache_clear()
    assert abs(AB.limit('WFC3/UVIS', 'F225W') - 7.65) < 0.01 and abs(AB.limit('WFC3/UVIS', 'F275W') - 6.15) < 0.01
    for cam, f in (('WFC3/UVIS', 'F336W'), ('WFC3/UVIS', 'F390W'), ('ACS/WFC', 'F435W'), ('ACS/WFC', 'F814W'), ('WFC3/UVIS', 'F606W')):
        assert AB.limit(cam, f) == 5.0, (cam, f)
    assert AB.limit('WFC3/IR', 'F160W') is None


def test_red_star_ultraviolet_match_is_kept(monkeypatch):
    """idxf02lqq: F275W, 5 Gaia-motion stars, 5.09 mag from the reference, a TRUE match (its visit agrees to 0.3 px)."""
    AB._load.cache_clear(); monkeypatch.delenv('BP3M_ABS_BRIGHTNESS_REF', raising=False)
    ref = AB.reference('WFC3/UVIS', 'F275W')
    r = AB.judge(*_m(5, ref + 5.09), 'WFC3/UVIS', 'F275W')
    assert r['verdict'] == 'pass' and abs(r['limit_mag'] - 6.15) < 0.01
    assert AB.judge(*_m(4, ref + 6.3), 'WFC3/UVIS', 'F275W')['verdict'] == 'reject'            # beyond 5 x scatter: still rejected
    assert AB.judge(*_m(4, AB.reference('WFC3/UVIS', 'F225W') + 4.9), 'WFC3/UVIS', 'F225W')['verdict'] == 'pass'   # ib6o26geq / gvq
    assert AB.judge(*_m(4, AB.reference('ACS/WFC', 'F814W') + 5.84), 'ACS/WFC', 'F814W')['verdict'] == 'reject'    # red filters: 5 mag


def test_table_without_scatter_uses_the_fixed_limit(ref):
    assert AB.limit('ACS/WFC', 'F814W', ref) == AB.LIMIT_MAG


# ---- mark D-5 (audit review 49): a rejected match is never trusted and never seeds a sibling, in 'record' mode too ----
def test_rejected_match_is_never_trusted_in_the_group_pass(monkeypatch):
    from types import SimpleNamespace
    from bp3m.pipeline import xmatch_groups as XG
    monkeypatch.delenv(AB.GATE_ENV, raising=False)                  # 'record'
    F = ('ACS', 'WFC', 'F814W')
    def mem(name, verdict, n=6):
        return SimpleNamespace(name=name, ok=True, zp=25.0, n=n, E=None, affine=None, filt=F, rms=0.1,
                               ids={{'good1': 1, 'good2': 2, 'spike': 999, 'nj': 4}[name], 7}, abs={'verdict': verdict, 'gate': 'record'})
    g = [mem('good1', 'pass'), mem('good2', 'pass'), mem('spike', 'reject'), mem('nj', 'not_judged')]
    info = XG.classify(g, {F: 25.0})
    assert info['spike']['cls'] == 'suspect' and info['spike']['abs_bad'] and not info['spike']['zp_bad'] and not info['spike']['rms_bad']
    assert info['good1']['cls'] in ('trusted', 'weak') and not info['good1']['abs_bad'] and info['nj']['cls'] in ('trusted', 'weak')
    ids = XG.master_ids(g, info)
    assert 999 not in ids and {1, 2, 4, 7} <= ids                   # its own star is out; the others' stars are in
    old = SimpleNamespace(name='old', ok=True, zp=25.0, n=6, E=None, affine=None, filt=F, rms=0.1, ids=set())       # a member built before 12-24
    assert XG.classify([old, mem('good1', 'pass')], {F: 25.0})['old']['cls'] in ('trusted', 'weak')
