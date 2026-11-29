"""11-27 bp3m.hst_noise: v13c round-1 starH noise applied per detection (k^2 (C + 1e-6) + c_floor + extra floor^2)."""
import json, os
import numpy as np
import pytest
from bp3m import hst_noise as H

V13 = '/home/jupyter-kmckinnon/data_bootes/hst_dist_corr/ml/v13a/v13cA/noise_starH_r1.json'
META = dict(instrument='ACS', detector='WFC', filter='F814W')


def test_off_is_old_floor():
    H.set_model(None)
    cxx, cyy, cxy = H.covariance(META, [-14, -10], [1e-4, -1e-6], [2e-4, 3e-4], [1e-5, 0], 0.05)
    assert np.allclose(cxx, [1e-4 + 0.0025, 0.0025]) and np.allclose(cyy, [2e-4 + 0.0025, 3e-4 + 0.0025]) and np.allclose(cxy, [1e-5, 0])


def test_v13_bins_and_extra_floor():
    H.set_model(V13); e = json.load(open(V13))['per_key']['ACS/WFC/F814W']
    mags = np.array([-14.0, -12.5, -10.0]); C = np.array([1e-4, 2e-4, 4e-4])
    for fl in (0.0, 0.01):
        cxx, cyy, cxy = H.covariance(META, mags, C, C, 0.5 * C, fl)
        k2 = np.asarray(e['s_meas'])
        exp = k2 * (C + 1e-6) + e['floor_px2'] + fl ** 2
        assert np.allclose(cxx, exp) and np.allclose(cyy, exp) and np.allclose(cxy, k2 * 0.5 * C)
    assert os.environ[H.ENV] == os.path.realpath(V13)
    H.set_model('none'); assert H.ENV not in os.environ


def test_uncovered_key_keeps_scalar_floor():
    H.set_model(V13)
    cxx, _, _ = H.covariance(dict(instrument='WFC3', detector='IR', filter='F160W'), [-12], [1e-4], [1e-4], [0], 0.05)
    assert np.allclose(cxx, 1e-4 + 0.0025)
    H.set_model(None)


def test_nan_mag_is_error():
    H.set_model(V13)
    with pytest.raises(ValueError):
        H.covariance(META, [np.nan], [1e-4], [1e-4], [0], 0.0)
    H.set_model(None)


def test_bad_model_rejected():
    import tempfile
    d = tempfile.mkdtemp(dir='/tmp/claude-22155/-bootes-raid6-users-kmckinnon-claude-bp3m/5aa187c6-5099-4e12-bb94-f0f6c4167d22/scratchpad')
    p = os.path.join(d, 'bad.json'); json.dump({'model': 'starH', 'per_key': {'A/B/C': {'mag_edges': [1], 's_meas': [1], 'floor_px2': 0}}}, open(p, 'w'))
    with pytest.raises(ValueError):
        H.set_model(p)
    with pytest.raises(FileNotFoundError):
        H.set_model(p + '.missing')
    H.set_model(None)


# ── 11-29 starHF3: parallel readout-distance term (noise_starHF3/BP3M_CHANGE_SPEC.md) ───────────────────────────────────
import glob, subprocess, sys, types
from astropy.io import fits

HF3 = '/home/jupyter-kmckinnon/data_bootes/hst_dist_corr/ml/v13a/v13cA/noise_starHF3'
OLD_MODELS = ['/home/jupyter-kmckinnon/data_bootes/hst_dist_corr/ml/v13a/v13cA/noise_starH_r1.json',
              '/home/jupyter-kmckinnon/data_bootes/hst_dist_corr/ml/v13a/v13cA/noise_starHF/noise_starHF.json',
              '/home/jupyter-kmckinnon/data_bootes/hst_dist_corr/ml/v13a/v13cA/noise_starHF2/noise_starHF2.json']
ROWS = '/home/jupyter-kmckinnon/data_bootes/hst_dist_corr/ml/v13a/v13cA/noise_starHF/selfcal_rows'   # same builder format (starHF3 rows not built yet)
GROWS = '/home/jupyter-kmckinnon/data_bootes/hst_dist_corr/ml/v13a/v13cA/noise_starHF/gaia'
GH = '/home/jupyter-kmckinnon/data_bootes/bp3m/GaiaHub_results'
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCR = '/tmp/claude-22155/-bootes-raid6-users-kmckinnon-claude-bp3m/5aa187c6-5099-4e12-bb94-f0f6c4167d22/scratchpad'


def _training():
    if f'{HF3}/src' not in sys.path:
        sys.path.insert(0, f'{HF3}/src')
    import fit_noise_hf3
    return fit_noise_hf3


def _spec(tmp, per_key, readout=True, **top):
    p = os.path.join(tmp, f'spec_{len(os.listdir(tmp))}.json')
    s = dict(model='starH', per_key=per_key, **top)
    if readout:
        s['readout_model'] = 'parallel_linear_v1'
    json.dump(s, open(p, 'w'))
    return p


def _key(beta=None, amp=None, half=2048.0, **kw):
    e = dict(mag_edges=[-12.0], s_meas=[1.5, 2.5], floor_px2=1e-5, **kw)
    if beta is not None:
        e['beta_par'] = beta
    if amp is not None:
        e['beta_par'] = None; e['beta_par_amp'] = amp
    if half is not None:
        e['readout_half_px'] = half
    return e


def test_readout_formula(tmp_path):
    """spec 4.1: ACS ext 4 y 4000 -> 96, ext 1 y 1500 -> 1500, UVIS ext 4 y 2100 -> 1999; g = 1 + beta d / 2048."""
    assert np.array_equal(H.readout_distance('ACS/WFC/F814W', [100.0, 100.0], [4000.0, 1500.0], [4, 1]), [96.0, 1500.0])
    assert np.array_equal(H.readout_distance('WFC3/UVIS/F606W', [100.0], [2100.0], [4]), [1999.0])
    assert np.array_equal(H.readout_distance('ACS/WFC/F814W', [1.0, 1.0], [-3.0, 4095.9], [1, 4]), [0.0, 2048.0 - (4095.9 - 2048.0)])
    p = _spec(str(tmp_path), {'ACS/WFC/F814W': _key(0.4)})
    try:
        H.set_model(p)
        C = np.array([1e-4, 2e-4]); mag = np.array([-13.0, -11.0])
        cxx, cyy, cxy = H.covariance(META, mag, C, C, 0.3 * C, 0.0, x=[100.0, 3000.0], y=[4000.0, 1500.0], chip=[4, 1])
        g = 1 + 0.4 * np.array([96.0, 1500.0]) / 2048
        k2 = np.array([1.5, 2.5])
        assert np.allclose(cxx, k2 * g * (C + 1e-6) + 1e-5, rtol=1e-14, atol=0)
        assert np.allclose(cxy, k2 * g * 0.3 * C, rtol=1e-14, atol=0)
    finally:
        H.set_model(None)


def test_readout_missing_coordinates_is_error(tmp_path):
    p = _spec(str(tmp_path), {'ACS/WFC/F814W': _key(0.4)})
    try:
        H.set_model(p)
        for kw in (dict(), dict(x=None, y=[1.0], chip=[1]), dict(x=[1.0], y=[1.0], chip=None), dict(x=[1.0], y=[np.nan], chip=[1])):
            with pytest.raises(ValueError):
                H.covariance(META, [-13.0], [1e-4], [1e-4], [0.0], 0.0, **kw)
        with pytest.raises(ValueError):                                     # wrong length
            H.covariance(META, [-13.0, -12.0], [1e-4] * 2, [1e-4] * 2, [0.0] * 2, 0.0, x=[1.0], y=[1.0], chip=[1])
    finally:
        H.set_model(None)


def test_readout_geometry_not_covered_is_error():
    """chip_ext other than 1/4, detectors without the geometry, an AMBIGUOUS UVIS row (chip_ext 1, 2048 <= y < 2051, no catalogue
    offsets) and a y that contradicts its chip raise instead of guessing.  11-29 (decision 10): an ext-1 row above the bottom chip
    is a single-extension subarray of the TOP chip and gets the top chip's distance (no longer an error)."""
    for det, x, y, c, off in (('ACS/WFC/F814W', 1.0, 100.0, 2, None), ('WFC3/IR/F160W', 1.0, 100.0, 1, None),
                              ('ACS/HRC/F606W', 1.0, 100.0, 1, None), ('WFC3/UVIS/F606W', 1.0, 2050.5, 1, None),
                              ('ACS/WFC/F814W', 1.0, 1000.0, 4, {1: 0.0, 4: 2048.0}), ('ACS/WFC/F814W', 1.0, 3000.0, 1, {1: 0.0})):
        with pytest.raises(ValueError):
            H.readout_distance(det, [x], [y], [c], off)
    # the bottom chip of UVIS has 2051 rows: with the catalogue offsets ext-1 rows at y in [2048, 2051) are bottom-chip rows
    assert np.array_equal(H.readout_distance('WFC3/UVIS/F606W', [1.0], [2050.5], [1], {1: 0.0, 4: 2048.0}), [2048.0])
    # top-chip single-extension subarrays: CHIP1_Y_OFFSET >= 2048, or (no header) ext 1 above the bottom chip
    assert np.array_equal(H.readout_distance('ACS/WFC/F814W', [1.0, 1.0], [3000.0, 3000.0], [1, 1], {1: 2049.0}), [1096.0, 1096.0])
    assert np.array_equal(H.readout_distance('ACS/WFC/F814W', [1.0], [3000.0], [1]), [1096.0])
    assert np.array_equal(H.readout_distance('WFC3/UVIS/F606W', [1.0], [3000.0], [1], {1: 2048.0}), [1099.0])


def test_readout_per_amplifier(tmp_path):
    amp = [0.1, 0.2, 0.3, 0.4]
    p = _spec(str(tmp_path), {'ACS/WFC/F814W': _key(amp=amp)})
    try:
        H.set_model(p)
        x = np.array([100.0, 3000.0, 100.0, 3000.0, 2048.0]); y = np.array([3000.0, 3000.0, 1000.0, 1000.0, 1000.0])
        chip = np.array([4, 4, 1, 1, 1]); C = np.full(5, 1e-4)
        cxx, _, _ = H.covariance(META, np.full(5, -13.0), C, C, 0 * C, 0.0, x=x, y=y, chip=chip)
        d = np.array([1096.0, 1096.0, 1000.0, 1000.0, 1000.0]); b = np.array([0.1, 0.2, 0.3, 0.4, 0.4])     # A B C D, x = 2048 -> D
        assert np.allclose(cxx, 1.5 * (1 + b * d / 2048) * (C + 1e-6) + 1e-5, rtol=1e-14, atol=0)
        assert np.array_equal(H.amplifier(x, chip), [0, 1, 2, 3, 3])
    finally:
        H.set_model(None)


def _old_module():
    src = subprocess.run(['git', '-C', ROOT, 'show', 'ab93301:bp3m/hst_noise.py'], capture_output=True, text=True, check=True).stdout
    m = types.ModuleType('hst_noise_ab93301'); exec(compile(src, 'hst_noise_ab93301.py', 'exec'), m.__dict__)
    return m


def test_models_without_beta_are_unchanged():
    """starH r1 / starHF / starHF2 (no readout term): byte-identical covariance to the pre-11-29 code, with or without x, y, chip."""
    old = _old_module(); rng = np.random.default_rng(3); n = 2000
    mag = rng.uniform(-16, -6, n); cxx = rng.uniform(-1e-6, 5e-4, n); cyy = rng.uniform(0, 5e-4, n); cxy = rng.uniform(-1e-4, 1e-4, n)
    x = rng.uniform(0, 4096, n); chip = rng.choice([1, 4], n); y = np.where(chip == 4, rng.uniform(2048, 4096, n), rng.uniform(0, 2048, n))
    try:
        for p in OLD_MODELS:
            s = json.load(open(p)); assert s.get('readout_model') is None
            assert not any(H._beta(e) for e in s['per_key'].values())
            for k in s['per_key']:
                inst, det, flt = k.split('/'); meta = dict(instrument=inst, detector=det, filter=flt)
                for fl in (0.0, 0.01):
                    old.set_model(p); want = old.covariance(meta, mag, cxx, cyy, cxy, fl)
                    H.set_model(p)
                    for kw in (dict(), dict(x=x, y=y, chip=chip), dict(x=None, y=None, chip=None)):
                        got = H.covariance(meta, mag, cxx, cyy, cxy, fl, **kw)
                        assert all(a.tobytes() == b.tobytes() for a, b in zip(got, want)), (p, k, kw)
            assert H.readout_record() == dict(uses_readout_distance=False, readout_model=None, keys_beta_par=[], keys_beta_par_amp=[],
                                              visit_scale_not_applied=[], coordinates=None)
    finally:
        H.set_model(None); old.set_model(None)


def test_readout_spec_validation(tmp_path):
    t = str(tmp_path)
    bad = [_spec(t, {'ACS/WFC/F814W': _key(0.4)}, readout=False),                        # beta without readout_model
           _spec(t, {'ACS/WFC/F814W': _key(0.4)}, readout=False, readout_model='parallel_quadratic'),
           _spec(t, {'ACS/WFC/F814W': _key(-1.0)}), _spec(t, {'ACS/WFC/F814W': _key(float('nan'))}),
           _spec(t, {'ACS/WFC/F814W': _key(amp=[0.1, 0.2, 0.3])}), _spec(t, {'ACS/WFC/F814W': _key(amp=[0.1, 0.2, -1.5, 0.1])}),
           _spec(t, {'ACS/WFC/F814W': _key(0.4, half=2051.0)}), _spec(t, {'WFC3/UVIS/F606W': _key(0.4, half=2048.0)}),
           _spec(t, {'ACS/WFC/F814W': _key(0.4, half=None)}), _spec(t, {'WFC3/IR/F160W': _key(0.4, half=2048.0)}),
           _spec(t, {'ACS/WFC/F814W': _key('0.4')}),
           _spec(t, {'ACS/WFC/F814W': _key(0.4, visit_scale=dict(tau=0.1, keep=True, fold4_gain_marginal=5.0,
                                                                  fold4_gain_mean_inflation=2.0))})]
    for p in bad:
        with pytest.raises(ValueError):
            H.set_model(p)
    H.set_model(None)
    ok = _spec(t, {'ACS/WFC/F814W': _key(0.4), 'WFC3/UVIS/F606W': _key(amp=[0.1, 0.2, 0.3, 0.4], half=None),
                   'WFC3/IR/F160W': _key(None, half=None),
                   'ACS/WFC/F606W': _key(0.2, visit_scale=dict(tau=0.1, keep=True, fold4_gain_marginal=5.0, fold4_gain_mean_inflation=-1.0))},
               readout_half_px=2051.0)                                          # per-det file: top-level half (UVIS key)
    try:
        H.set_model(ok)
        r = H.readout_record()
        assert r['uses_readout_distance'] and r['readout_model'] == 'parallel_linear_v1'
        assert r['keys_beta_par'] == ['ACS/WFC/F606W', 'ACS/WFC/F814W'] and r['keys_beta_par_amp'] == ['WFC3/UVIS/F606W']
        assert r['visit_scale_not_applied'] == ['ACS/WFC/F606W']
        # a covered key without beta ignores the coordinates (even absent)
        a = H.covariance(dict(instrument='WFC3', detector='IR', filter='F160W'), [-13.0], [1e-4], [1e-4], [0.0], 0.0)
        assert np.allclose(a[0], 1.5 * (1e-4 + 1e-6) + 1e-5)
    finally:
        H.set_model(None)
    assert H.readout_record() is None


def _rows(det, n_files=6, rng=None):
    fs = sorted(glob.glob(f'{ROWS}/visit_{det}_F814W_*.npz'))
    fs = [fs[i] for i in np.linspace(0, len(fs) - 1, n_files).astype(int)]
    out = {k: [] for k in ('x', 'y', 'chip', 'cm', 'mag')}
    for f in fs:
        z = np.load(f)
        for k in out:
            out[k].append(np.asarray(z[k]))
    return {k: np.concatenate(v) for k, v in out.items()}


def test_readout_distance_bit_identical_to_training():
    """Same raw (x, y, chip_ext) -> bit-identical d and amplifier as fit_noise_hf3.dpar / amp_of: training self-cal and Gaia rows
    (ACS/WFC, WFC3/UVIS), a synthetic grid over both chips and the gap, and real catalogues (two-chip ACS / UVIS full frames as
    their _hi / _lo halves, a bottom-chip subarray); rows of a top-chip single-extension subarray raise here, while the
    training's dpar clips them to d = 2048 (reported to the coordinator)."""
    T = _training()
    assert T.HALF == {'ACS/WFC': H.READOUT_HALF_PX['ACS/WFC'], 'WFC3/UVIS': H.READOUT_HALF_PX['WFC3/UVIS']}
    for det, dk in (('ACS_WFC', 'ACS/WFC'), ('WFC3_UVIS', 'WFC3/UVIS')):
        r = _rows(det); x, y, c = r['x'].astype(float), r['y'].astype(float), r['chip'].astype(int)
        ok = ~((c == 1) & (y >= 2048.0))           # training rows carry no offsets: top-chip subarray / ambiguous rows apart
        assert ok.sum() > 1000
        assert np.array_equal(H.readout_distance(dk + '/F814W', x[ok], y[ok], c[ok]), T.dpar(dk, x[ok], y[ok], c[ok]))
        assert np.array_equal(H.amplifier(x[ok], c[ok]), T.amp_of(x[ok], c[ok]))
        z = np.load(f'{GROWS}/gaia_star_{det}.npz', allow_pickle=True)
        sl = slice(None, None, 97); gx, gy, gc = z['x'][sl].astype(float), z['y'][sl].astype(float), z['chip'][sl].astype(int)
        assert np.array_equal(H.readout_distance(dk + '/F814W', gx, gy, gc), T.dpar(dk, gx, gy, gc))
        assert np.array_equal(H.amplifier(gx, gc), T.amp_of(gx, gc))
        gy_ = np.r_[np.linspace(-5, 2047.999, 3001), np.linspace(2048, 4100, 3001)]; gc_ = np.r_[np.ones(3001, int), np.full(3001, 4)]
        gx_ = np.linspace(0, 4096, 6002)
        if dk == 'WFC3/UVIS':
            gy_ = np.r_[gy_, np.linspace(2048, 2050.999, 50)]; gc_ = np.r_[gc_, np.ones(50, int)]; gx_ = np.r_[gx_, np.full(50, 7.0)]
        assert np.array_equal(H.readout_distance(dk + '/F814W', gx_, gy_, gc_, {1: 0.0, 4: 2048.0}), T.dpar(dk, gx_, gy_, gc_))
    # real catalogues: full-frame two-chip images as split halves, and the project's chip-geometry facts
    from bp3m.pipeline.run_alignment_cte import _HI_Y_READOUT_RAW, _LO_Y_READOUT_RAW
    for im, field, dk, ytop in (('j8fw01aoq', '47Tuc', 'ACS/WFC', 4096.0), ('iby401pnq', '47Tuc', 'WFC3/UVIS', 4099.0)):
        with fits.open(f'{GH}/{field}/HST/mastDownload/HST/{im}/{im}_flc_catalog.fits') as h:
            d = h[1].data; hdr = h[1].header
            x, y, c = np.asarray(d['x'], float), np.asarray(d['y'], float), np.asarray(d['chip_ext'], int)
        assert hdr.get('CHIP4_Y_OFFSET', 2048.0) == 2048.0                       # pypass: top chip at y_chip + 2048 (ACS and UVIS)
        from bp3m.chip_geometry import offsets_from_header
        off = offsets_from_header(hdr)
        for half, m in (('_hi', y > 2048.0), ('_lo', y <= 2048.0)):              # data_loader_flc.split_images_by_ccd (ACS y_split)
            dd = H.readout_distance(dk + '/F814W', x[m], y[m], c[m], off)
            assert np.array_equal(dd, H.readout_distance(dk + '/F814W', x[m], y[m], c[m]))   # full frame: offsets change nothing
            assert np.array_equal(dd, T.dpar(dk, x[m], y[m], c[m]))
            assert set(np.unique(c[m])) == ({4} if half == '_hi' else {1})
            if dk == 'ACS/WFC':                                                   # memory: _hi y in [2057, 4087] reads at 4096, _lo at 0
                ro = _HI_Y_READOUT_RAW if half == '_hi' else _LO_Y_READOUT_RAW
                assert np.allclose(dd, np.abs(y[m] - ro), atol=1e-9, rtol=0)
            else:                                                                 # UVIS1 (2051 rows) reads at its top edge 2048 + 2051
                assert np.allclose(dd, np.clip(ytop - y[m], 0, 2048) if half == '_hi' else np.clip(y[m], 0, 2048), atol=1e-9, rtol=0)
    # bottom-chip subarray (UVIS2-2K2C-SUB, CCDCHIP 2, LTV2 = -1: y = y_sub + 1 after the LTV fix 7868235): covered, d = y
    with fits.open(f'{GH}/47Tuc/HST/mastDownload/HST/icc201n8q/icc201n8q_flc_catalog.fits') as h:
        d = h[1].data; x, y, c = np.asarray(d['x'], float), np.asarray(d['y'], float), np.asarray(d['chip_ext'], int)
    assert (c == 1).all() and (y < 2051).all() and len(y) > 100
    dd = H.readout_distance('WFC3/UVIS/F814W', x, y, c)
    assert np.array_equal(dd, T.dpar('WFC3/UVIS', x, y, c)) and np.array_equal(dd, np.clip(y, 0, 2048))
    # 11-29 (decision 10): top-chip single-extension subarrays get the TOP chip's distance and amplifiers A / B (the starHF3
    # training's dpar, which sees chip_ext 1, now refuses them and the fit excludes these images; GDC_NEXT_ROUND_CHIP.md)
    from bp3m.chip_geometry import offsets_from_header
    for im, field, dk, ytop in (('ibcw01acq', 'Terzan_9', 'WFC3/UVIS', 4099.0), ('j8uq80jvq', '47Tuc', 'ACS/WFC', 4096.0)):
        with fits.open(f'{GH}/{field}/HST/mastDownload/HST/{im}/{im}_flc_catalog.fits') as h:
            d = h[1].data; off = offsets_from_header(h[1].header)
            x, y, c = np.asarray(d['x'], float), np.asarray(d['y'], float), np.asarray(d['chip_ext'], int)
        assert (c == 1).all() and (y > 2048).all() and off[1] >= 2048
        dd, amp = H.readout_geometry(dk + '/F814W', x, y, c, off)
        assert np.allclose(dd, np.clip(ytop - y, 0, 2048), atol=1e-9, rtol=0) and set(np.unique(amp)) <= {0, 1}
        assert np.array_equal(dd, T.dpar(dk, x, y, np.full(len(c), 4)))             # = the training formula on the physical chip
        with pytest.raises(ValueError):                                           # the training (11-29) excludes these images
            T.dpar(dk, x, y, c)


def test_covariance_reproduces_training_sc_var(tmp_path):
    """spec 4.5: covariance() equals fit_noise_hf3.sc_var (LL = 1) to 1e-12 on 1,000 self-cal rows per detector, single beta
    (UVIS: the starHF3 smoke fit's spec) and per-amplifier beta (ACS: starHF2 k^2 with a test beta_par_amp)."""
    T = _training()
    smoke = json.load(open(f'{HF3}/smoke/uvis/noise_WFC3_UVIS.json'))
    hf2 = json.load(open(OLD_MODELS[2]))['per_key']
    cases = {'WFC3_UVIS': ('WFC3/UVIS/F814W', dict(smoke['per_key']['WFC3/UVIS/F814W'], readout_half_px=2051.0)),
             'ACS_WFC': ('ACS/WFC/F814W', dict(hf2['ACS/WFC/F814W'], beta_par=None, beta_par_amp=[0.31, 0.12, 0.45, 0.27],
                                              readout_half_px=2048.0))}
    p = _spec(str(tmp_path), {k: e for k, e in cases.values()})
    try:
        H.set_model(p)
        for det, (key, e) in cases.items():
            r = _rows(det); dk = key.rsplit('/', 1)[0]
            ok = ~((r['chip'] == 1) & (r['y'] >= H.READOUT_HALF_PX[dk])) & (r['cm'][:, 0] > 2e-6) & (r['cm'][:, 1] > 2e-6)
            sel = np.where(ok)[0][np.linspace(0, ok.sum() - 1, 1000).astype(int)]
            x, y, c, cm, mag = (r['x'][sel].astype(float), r['y'][sel].astype(float), r['chip'][sel].astype(int),
                                r['cm'][sel].astype(float), r['mag'][sel].astype(float))
            ns = len(e['s_meas']); amp = e.get('beta_par_amp') is not None
            th = np.r_[np.log(e['s_meas']), np.log(e['floor_px2']), (e['beta_par_amp'] if amp else [e['beta_par']])]
            sidx = np.searchsorted(np.asarray(e['mag_edges'], float), mag, side='right'); fidx = np.full(1000, ns)
            bidx = ns + 1 + (T.amp_of(x, c) if amp else 0)
            SC = types.SimpleNamespace(dn=T.dpar(dk, x, y, c) / 2048.0, cm=cm[:, :2], LL=np.ones((1000, 2)))
            v = T.sc_var(SC, th, sidx, fidx, np.broadcast_to(bidx, (1000,)).copy())[0]
            meta = dict(zip(('instrument', 'detector', 'filter'), key.split('/')))
            cxx, cyy, _ = H.covariance(meta, mag, cm[:, 0] - 1e-6, cm[:, 1] - 1e-6, cm[:, 2], 0.0, x=x, y=y, chip=c)
            assert np.allclose(cxx, v[:, 0], rtol=1e-12, atol=0) and np.allclose(cyy, v[:, 1], rtol=1e-12, atol=0), det
            assert np.abs(H.readout_distance(key, x, y, c) - SC.dn * 2048).max() == 0
    finally:
        H.set_model(None)


def _write_cat(d, name, n=6, chip=True):
    from astropy.table import Table
    rng = np.random.default_rng(5); os.makedirs(d, exist_ok=True)
    t = Table(dict(x=rng.uniform(10, 4000, n), y=np.r_[rng.uniform(10, 2000, n // 2), rng.uniform(2100, 4000, n - n // 2)],
                   flux=np.full(n, 1e4), mag=rng.uniform(-14, -10, n), mag_gdc=np.zeros(n), qfit=np.full(n, 0.01), n_sat=np.zeros(n, int),
                   cov_xx_gdc=np.full(n, 1e-4), cov_yy_gdc=np.full(n, 1e-4), cov_xy_gdc=np.zeros(n)))
    t['x_gdc'] = t['x'] + 0.5; t['y_gdc'] = t['y'] - 0.5
    if chip:
        t['chip_ext'] = np.where(t['y'] > 2048, 4, 1)
    t.write(os.path.join(d, f'{name}_flc_catalog.fits'), overwrite=True)
    return t


class _Captured(Exception):
    pass


def test_loaders_pass_raw_catalogue_coordinates(tmp_path, monkeypatch):
    """The v1 loader (_build_stars_df), the master loader's catalogue and the v2 HST cross-match hand hst_noise.covariance the
    RAW catalogue x, y, chip_ext of the same rows (not x_gdc / y_gdc); a catalogue without chip_ext gives chip=None (-> error
    for a readout model, never an inferred chip)."""
    import pandas as pd
    from bp3m import data_loader_flc as DL
    from bp3m.pipeline import data_loader_master as DM, hst_catalog_crossmatch as HCX
    got = {}

    def cap(meta, mag, cxx, cyy, cxy, fl, x=None, y=None, chip=None, offsets=None):
        got.update(x=None if x is None else np.asarray(x), y=None if y is None else np.asarray(y), chip=None if chip is None else np.asarray(chip),
                   offsets=offsets)
        raise _Captured()
    monkeypatch.setattr(H, 'covariance', cap)
    for with_chip in (True, False):
        d = tmp_path / f'img{int(with_chip)}'; t = _write_cat(str(d), 'jtest01aaq', chip=with_chip)
        idx = np.array([4, 0, 2]); pd.DataFrame(dict(hst_index=idx, gaia_source_id=[128, 256, 384])).to_csv(d / 'matched_gaia.csv', index=False)
        with pytest.raises(_Captured):
            DL._build_stars_df(d, 'jtest01aaq', meta=META)
        assert np.array_equal(got['x'], np.asarray(t['x'])[idx]) and np.array_equal(got['y'], np.asarray(t['y'])[idx])
        assert (np.array_equal(got['chip'], np.asarray(t['chip_ext'])[idx]) if with_chip else got['chip'] is None)
        assert got['offsets'] == {}                                    # the synthetic catalogue records no CHIPn_Y_OFFSET
        fd = DM._load_fits_catalog(d / 'jtest01aaq_flc_catalog.fits')
        assert fd['_chip_ext_in_catalog'] is with_chip
        with pytest.raises(_Captured):
            HCX.noise_covariances(META, t['mag'], t['cov_xx_gdc'], t['cov_yy_gdc'], t['cov_xy_gdc'], idx, 0.0,
                                  x_all=np.asarray(t['x']), y_all=np.asarray(t['y']), chip_all=(np.asarray(t['chip_ext']) if with_chip else None))
        assert np.array_equal(got['x'], np.asarray(t['x'])[idx]) and (got['chip'] is None) is (not with_chip)
    src = open(os.path.join(ROOT, 'bp3m', 'pipeline', 'data_loader_master.py')).read()
    assert 'x=fits_data["x"][_ci], y=fits_data["y"][_ci]' in src and 'fits_data["chip_ext"][_ci] if fits_data.get("_chip_ext_in_catalog")' in src
    src = open(os.path.join(ROOT, 'bp3m', 'pipeline', 'hst_catalog_crossmatch.py')).read()
    assert "x_all=np.asarray(tbl['x'], float), y_all=cat_y_raw" in src
    assert "'hst_noise_readout': _hn.readout_record()" in open(os.path.join(ROOT, 'bp3m', 'pipeline', 'run_alignment.py')).read()
