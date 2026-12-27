"""12-09 (Roman-in-BP3M step 0): the store-capability refactor (Euclid name / prefix gates -> store capabilities) is BIT-IDENTICAL.

test_bit_identical_euclid_lsst_and_solver: tests/ground_caps_regress_1209.py runs on the pre-refactor tree (git BASE, extracted with
git archive into the basetemp) and on this tree, on REAL stores (Euclid horologium_1 dr4q0 store, LSST Sculptor_dSph DP2 store):
build_ground_images in telescope mode / HST-match / ALLQUADS / ALLUNITS / QUAD_LIST / CORRNOISE (scalar f and f(m)) configurations,
the error paths, join_ground_only, and a short BP3MSolver fit with Euclid exposure groups and test 3 on.  Every array, table, meta
value and fit output must be equal exactly (NaN positions included); only the new capability meta keys are extra.
Skipped when the stores or the git history are not on disk.  Slow (~2 x 3 min)."""
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = '702541b'              # d4k-1209 head WITHOUT the refactor (12-27: was b2f84d6; moved past the coupling unit fix e6928fc / 702541b, which changes the Euclid meta and group prior on purpose)
DRIVER = HERE / 'ground_caps_regress_1209.py'
sys.path.insert(0, str(HERE))
import ground_caps_regress_1209 as D           # noqa: E402

NEED = [D.EU_ROOT / 'units.csv', D.LSST_ROOT, Path(D.EU_GAIA_LIST)] + list(D.EU_GAIA_COPIES[:1])


def _same(a, b, path=''):
    """exact recursive equality; returns a list of differences."""
    out = []
    if isinstance(a, pd.DataFrame) or isinstance(b, pd.DataFrame):
        if not (isinstance(a, pd.DataFrame) and isinstance(b, pd.DataFrame)):
            return [f'{path}: type {type(a)} vs {type(b)}']
        if list(a.columns) != list(b.columns) or len(a) != len(b):
            return [f'{path}: columns / length {list(a.columns)} {len(a)} vs {list(b.columns)} {len(b)}']
        for c in a.columns:
            out += _same(a[c].to_numpy(), b[c].to_numpy(), f'{path}[{c}]')
        return out
    if isinstance(a, dict):
        if not isinstance(b, dict) or list(a) != list(b):
            return [f'{path}: keys {list(a)[:8]} vs {list(b)[:8] if isinstance(b, dict) else type(b)}']
        for k in a:
            out += _same(a[k], b[k], f'{path}.{k}')
        return out
    if isinstance(a, (list, tuple)) and not isinstance(a, str):
        if type(a) is not type(b) or len(a) != len(b):
            return [f'{path}: {type(a)} len {len(a)} vs {type(b)}']
        for i, (x, y) in enumerate(zip(a, b)):
            out += _same(x, y, f'{path}[{i}]')
        return out
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape or a.dtype != b.dtype:
            return [f'{path}: shape / dtype {a.shape} {a.dtype} vs {b.shape} {b.dtype}']
        if a.dtype.kind in 'fc':
            ok = np.array_equal(a.view(np.uint8), b.view(np.uint8)) or np.array_equal(a, b, equal_nan=True)
            if ok and a.size:
                ok = np.array_equal(np.signbit(a.real), np.signbit(b.real))
        else:
            ok = all(_same(x, y) == [] for x, y in zip(a.ravel().tolist(), b.ravel().tolist()))
        return [] if ok else [f'{path}: values differ (max |d| {np.nanmax(np.abs(a - b)) if a.dtype.kind in "fc" else "n/a"})']
    if isinstance(a, float) and isinstance(b, float):
        return [] if (a == b or (np.isnan(a) and np.isnan(b))) else [f'{path}: {a!r} vs {b!r}']
    return [] if (type(a) is type(b) and a == b) else [f'{path}: {a!r} vs {b!r}']


def _strip_caps(R):
    R = dict(R)
    caps = {}
    for k, v in R.items():
        if isinstance(v, dict) and 'caps' in v:
            caps[k] = v['caps']; R[k] = {kk: vv for kk, vv in v.items() if kk != 'caps'}
    return R, caps


@pytest.mark.skipif(not all(p.exists() for p in NEED), reason='real Euclid / LSST stores not on disk')
def test_bit_identical_euclid_lsst_and_solver(tmp_path):
    old = tmp_path / 'base'
    old.mkdir()
    a = subprocess.run(['git', '-C', str(ROOT), 'archive', BASE, 'bp3m', 'ground_to_gaia_xmatch'], capture_output=True)
    if a.returncode != 0:
        pytest.skip(f'git archive {BASE} failed: {a.stderr[:200]!r}')
    subprocess.run(['tar', '-x', '-C', str(old)], input=a.stdout, check=True)
    res = {}
    for tag, tree in (('old', old), ('new', ROOT)):
        env = dict(os.environ, PYTHONPATH=str(tree))
        p = subprocess.run([sys.executable, str(DRIVER), str(tmp_path / f'{tag}.pkl'), str(tmp_path / f'work_{tag}')],
                           env=env, cwd=tmp_path, capture_output=True, text=True)
        (tmp_path / f'{tag}.log').write_text(p.stdout + p.stderr)
        assert p.returncode == 0, f'{tag} driver failed:\n{p.stderr[-3000:]}'
        res[tag] = pickle.load(open(tmp_path / f'{tag}.pkl', 'rb'))
    O, oc = _strip_caps(res['old']); N, nc = _strip_caps(res['new'])
    assert all(c == {} for v in oc.values() for c in v.values()), 'the old tree cannot have capability keys'
    # error paths: the bad quadrant list message names the generic 'detector list' now (same SystemExit)
    assert O['X3_bad_quad_list'].startswith('SystemExit: BP3M_EUCLID_QUAD_LIST') and N['X3_bad_quad_list'].startswith('SystemExit:') \
        and 'not in the store' in N['X3_bad_quad_list']
    for R in (O, N):
        R.pop('X3_bad_quad_list')
    diffs = _same(O, N)
    assert not diffs, f'{len(diffs)} differences, first: {diffs[:10]}'
    # the new capability keys: every Euclid image carries its exposure group and test-3 flag, LSST images none
    for k, caps in nc.items():
        for n, c in caps.items():
            if n.startswith('euclid'):
                assert c['exposure_group'] == ('euclid', int(n.split('_')[-2])) and c['exposure_group_sigma_env'] == 'BP3M_EUCLID_GROUP_SIGMA'
                assert c['test3_astrom_only'] is True
            else:
                assert c == {}, (k, n, c)
    assert len(N['S1_groups']) == 2 and N['S1_test3'], 'exposure groups and test 3 must be active in the solver part'


# ── new capability paths (synthetic, fast) ─────────────────────────────────────────────────────────────────────────────────
class _FPStore:
    """Minimal focal-plane store (frame='focal_plane'): 2 exposures x 3 detectors, Gaia matches only, exposure groups."""
    label = 'fp'
    pscale_mas = 110.0
    pos_floor_mas = 0.5

    def __init__(self, n=12, seed=0):
        rng = np.random.default_rng(seed)
        self.units = pd.DataFrame({'unit': [10, 11], 'mjd': [61000.0, 61001.0]}).set_index('unit')
        self.D = {}
        for u in self.units.index:
            for d in range(3):
                k = rng.integers(1, 10**6, n)
                cxx, cyy = rng.uniform(1, 4, n), rng.uniform(1, 4, n)
                self.D[(u, d)] = pd.DataFrame({'src_index': np.arange(n), 'X': rng.uniform(-2000, 2000, n), 'Y': rng.uniform(-2000, 2000, n),
                                               'cov_xx': cxx, 'cov_yy': cyy, 'cov_xy': 0.3 * np.sqrt(cxx * cyy), 'mag': rng.uniform(18, 22, n),
                                               'magerr': 0.01, 'x': rng.uniform(0, 4088, n), 'y': rng.uniform(0, 4088, n),
                                               'err_scale': 1.0, 'gaia': (np.arange(n) + 1) * 4096 + d})
        self.frame = 'focal_plane'
        self.exposure_group_family = 'fp'
        self.group_sigma_env = 'BP3M_FP_GROUP_SIGMA'
        self._cn = None

    def detectors(self, unit):
        return range(3)

    def expand_detectors(self, all_units=False):
        return bool(all_units), bool(all_units)

    def exposure_frame(self):
        return True

    def corr_noise(self):
        return self._cn

    def corr_noise_groups(self, unit, det):
        return f'sca{det}', int(unit)

    def corr_noise_param_key(self, unit, det):
        return f'sca{det}|F146'

    def gaia_only_join_error(self):
        return None

    def bulk_posterior(self, unit, det):
        return dict(abcd=(0.5, 0.86, -0.86, 0.5), sigma_abcd=(1e-6,) * 4, sigma_pointing_mas=(1.0, 1.0), ra0=10.0 + unit * 1e-3,
                    dec0=-20.0, mjd=float(self.units.loc[unit].mjd), n_stars=12, rot_deg=60.0, scale_ratio=1.0, Xo=0.0, Yo=0.0)

    def load_detector(self, unit, det):
        s = self.D[(unit, det)]
        return s.drop(columns='gaia'), pd.DataFrame({'src_index': s.src_index, 'gaia_source_id': s.gaia.astype(str)}), {}

    def image_name(self, unit, det):
        return f'fp_{unit}_{det}'

    def image_meta(self, unit, det):
        return dict(instrument='WFI', detector=f'WFI{det + 1:02d}', filter='F146')


def _empty(L):
    return pd.DataFrame({f'{L}_expnum': pd.Series(dtype='int64'), f'{L}_ext': pd.Series(dtype='int64'),
                         f'{L}_src_index': pd.Series(dtype='int64'), 'star_id': pd.Series(dtype='int64'),
                         'is_gaia': pd.Series(dtype=bool), 'link_ok': pd.Series(dtype=bool), 'gaia_source_id': pd.Series(dtype=str)})


def test_focal_plane_frame_takes_store_xy_and_covariance():
    from bp3m.data_loader_ground import build_ground_images
    st = _FPStore()
    im, spi, faint = build_ground_images('.', st, _empty('fp'), prior_inflate=10.0, all_units=True)
    assert len(im) == 6 and len(faint) == 0
    for (u, d), s in st.D.items():
        n = f'fp_{u}_{d}'; df = spi[n]; m = im[n]
        assert np.array_equal(df.X.to_numpy(), s.X.to_numpy()) and np.array_equal(df.Y.to_numpy(), s.Y.to_numpy())   # no projection / flip
        sx = np.sqrt(s.cov_xx + 0.25); sy = np.sqrt(s.cov_yy + 0.25)
        assert np.allclose(df.x_hst_err, sx / 110.0, rtol=0, atol=1e-15) and np.allclose(df.xy_hst_corr, s.cov_xy / (sx * sy))  # sign kept
        assert m['ra0'] == 10.0 + u * 1e-3 and m['fcm_abcd'].tolist() == [0.5, 0.86, -0.86, 0.5, 0.0, 0.0] and m['orig_rot_deg'] == 60.0
        assert m['exposure_group'] == ('fp', u) and m['exposure_group_sigma_env'] == 'BP3M_FP_GROUP_SIGMA'
        assert 'test3_astrom_only' not in m


def test_focal_plane_store_missing_initial_transform_refused():
    from bp3m.data_loader_ground import build_ground_images
    st = _FPStore()
    bp = st.bulk_posterior
    st.bulk_posterior = lambda u, d: {k: v for k, v in bp(u, d).items() if k != 'rot_deg'}
    with pytest.raises(SystemExit, match='rot_deg'):
        build_ground_images('.', st, _empty('fp'), all_units=True)


def test_solver_exposure_groups_from_meta(monkeypatch):
    from bp3m.solver import _image_exposure_group, _image_test3_astrom_only
    assert _image_exposure_group({'exposure_group': ('fp', 3), 'exposure_group_sigma_env': 'E'}) == (('fp', 3), 'E')
    assert _image_exposure_group({'ground_survey': 'euclid_t1', 'expnum': 7}) == (('euclid', 7), 'BP3M_EUCLID_GROUP_SIGMA')   # legacy meta
    assert _image_exposure_group({'ground_survey': 'lsst', 'expnum': 7}) == (None, None)
    assert _image_test3_astrom_only({'ground_survey': 'euclid'}) and not _image_test3_astrom_only({'ground_survey': 'cfht'})
    assert not _image_test3_astrom_only({'ground_survey': 'euclid', 'test3_astrom_only': False})


def test_per_detection_corr_noise_equals_scalar_for_constant_parameters():
    from bp3m.pipeline.euclid_corr_noise import star_mean_variance, star_mean_variance_per_det
    rng = np.random.default_rng(5)
    for _ in range(20):
        n = rng.integers(2, 9)
        v = rng.uniform(0.5, 3, n); fx, fy = rng.uniform(0, 100, n), rng.uniform(0, 100, n)
        q, o = rng.integers(0, 3, n), rng.integers(0, 2, n)
        a = star_mean_variance(v, fx, fy, q, o, 0.4, 0.3, 40.0)
        b = star_mean_variance_per_det(v, fx, fy, q, o, np.full(n, 0.4), np.full(n, 0.3), np.full(n, 40.0))
        assert abs(a - b) <= 1e-14 * a
    with pytest.raises(ValueError, match='different s'):
        star_mean_variance_per_det([1, 1], [0, 1], [0, 1], [0, 0], [0, 1], [0.4, 0.5], [0, 0], [40, 40])


def test_per_group_corr_noise_through_the_loader():
    from bp3m.data_loader_ground import build_ground_images
    st = _FPStore()
    st._cn = dict(pix_arcsec=0.11, id='synthetic groups', path='-',
                  groups={f'sca{d}|F146': dict(s_x_mas=0.3 + 0.1 * d, s_y_mas=0.2, f_mas=0.25, ell_arcsec=30.0) for d in range(3)})
    im, spi, _ = build_ground_images('.', st, _empty('fp'), prior_inflate=10.0, all_units=True)
    df = spi['fp_10_1']
    assert 'corrnoise_fac_x' in df and (df.corrnoise_fac_x >= 1).all() and not any(c.startswith('_cn_') for c in df.columns)
    st._cn['groups'].pop('sca2|F146')
    with pytest.raises(SystemExit, match='sca2'):
        build_ground_images('.', st, _empty('fp'), prior_inflate=10.0, all_units=True)
