"""11-29 (decision 10) bp3m.chip_geometry: the PHYSICAL chip of a pypass detection (single-extension top-chip subarrays have
chip_ext 1).  Real catalogues: j8uq80jvq (WFC1-2K), ibcw01acq (UVIS1-2K4-SUB), iaax3cziq / iaax68o9q (UVIS C512A),
icc201n8q (UVIS2-2K2C bottom subarray), full frames j8fw01aoq / jf7918p2q (ACS), iby401pnq / if7917tjq (UVIS).
Full-frame GDC / gauge outputs must be BIT-IDENTICAL to gaia-model 488e61c (old code run from a git-archive snapshot)."""
import os, subprocess, sys
import numpy as np
import pytest
from astropy.io import fits

from bp3m import chip_geometry as CG

GH = '/home/jupyter-kmckinnon/data_bootes/bp3m/GaiaHub_results'
ML = '/home/jupyter-kmckinnon/data_bootes/hst_dist_corr/ml'
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = '488e61c'


def _cat(field, im):
    p = f'{GH}/{field}/HST/mastDownload/HST/{im}/{im}_flc_catalog.fits'
    with fits.open(p) as h:
        d = h[1].data
        return (np.asarray(d['x'], float), np.asarray(d['y'], float), np.asarray(d['chip_ext'], int),
                CG.offsets_from_header(h[1].header))


def _old_ychip(chip, y, inst):
    return np.where(chip == 4, y - (2051.0 if inst == 'WFC3' else 2048.0), y)


def test_full_frames_unchanged():
    for field, im, dk in (('47Tuc', 'j8fw01aoq', 'ACS/WFC'), ('NGC_7492', 'jf7918p2q', 'ACS/WFC'), ('47Tuc', 'iby401pnq', 'WFC3/UVIS'),
                          ('NGC_7492', 'if7917tjq', 'WFC3/UVIS')):
        x, y, c, off = _cat(field, im)
        assert off == {1: 0.0, 4: 2048.0} and set(np.unique(c)) == {1, 4}
        for o in (off, None, {}):
            chip, ych = CG.physical_chip(dk, c, y, o)
            assert np.array_equal(chip, c)
            assert ych.tobytes() == _old_ychip(c, y, dk.split('/')[0]).tobytes()
        assert np.array_equal(CG.amplifier(x, chip), np.where(c == 4, 0, 2) + (x >= 2048))


def test_top_chip_subarrays_get_the_top_chip():
    for field, im, dk, off_exp in (('47Tuc', 'j8uq80jvq', 'ACS/WFC', 2049.0), ('Terzan_9', 'ibcw01acq', 'WFC3/UVIS', 2048.0),
                                   ('IC_4499', 'iaax3cziq', 'WFC3/UVIS', 3586.0), ('NGC_7492', 'iaax68o9q', 'WFC3/UVIS', 3586.0)):
        x, y, c, off = _cat(field, im)
        assert (c == 1).all() and off == {1: off_exp}
        chip, ych = CG.physical_chip(dk, c, y, off)
        half = CG.HALF[dk]
        assert (chip == 4).all() and np.array_equal(ych, y - half)
        assert ych.min() > -half + 2048 - 8 and ych.max() < 2048 + 8          # inside the top chip
        assert set(np.unique(CG.amplifier(x, chip))) <= {0, 1}                # amplifiers A / B
        chip2, ych2 = CG.physical_chip(dk, c, y, None)                       # header-less fallback (y >= HALF) agrees
        assert np.array_equal(chip2, chip) and np.array_equal(ych2, ych)


def test_bottom_chip_subarray_and_errors():
    x, y, c, off = _cat('47Tuc', 'icc201n8q')                                 # UVIS2-2K2C-SUB: CHIP1_Y_OFFSET = -LTV2 = 1
    assert off == {1: 1.0} and (c == 1).all()
    chip, ych = CG.physical_chip('WFC3/UVIS', c, y, off)
    assert (chip == 1).all() and np.array_equal(ych, y) and set(np.unique(CG.amplifier(x, chip))) <= {2, 3}
    with pytest.raises(ValueError, match='ambiguous'):                       # UVIS ext 1 at 2048 <= y < 2051 without offsets
        CG.physical_chip('WFC3/UVIS', [1], [2049.0], None)
    assert CG.physical_chip('WFC3/UVIS', [1], [2049.0], {1: 0.0, 4: 2048.0})[0][0] == 1
    assert CG.physical_chip('WFC3/UVIS', [1], [2049.0], {1: 2048.0})[0][0] == 4
    with pytest.raises(ValueError):
        CG.physical_chip('ACS/WFC', [2], [100.0], None)                        # chip_ext 2
    with pytest.raises(ValueError):
        CG.physical_chip('ACS/WFC', [1], [3000.0], {1: 0.0})                   # y contradicts the bottom chip
    with pytest.raises(ValueError):
        CG.physical_chip('ACS/WFC', [4], [100.0], {4: 2048.0})                 # y contradicts the top chip
    # single-chip detectors pass through; no chip_ext column -> the old y >= 2048 rule
    ch, yc = CG.physical_chip('WFC3/IR', [1, 1], [100.0, 900.0], None)
    assert np.array_equal(ch, [1, 1]) and np.array_equal(yc, [100.0, 900.0])
    ch, yc = CG.physical_chip('ACS/WFC', None, np.array([10.0, 3000.0]), None)
    assert np.array_equal(ch, [1, 4]) and np.array_equal(yc, [10.0, 952.0])
    assert CG.det_key('ACS/WFC/F814W') == 'ACS/WFC' == CG.det_key('ACS', 'WFC') == CG.det_key(('ACS', 'WFC'))


def test_offsets_reach_the_consumers():
    from bp3m.pos_corr_basis import PosCorrBasis
    from bp3m.pipeline import data_loader_master as DM
    from bp3m.pos_corr_gauge import _chip_of
    flc = f'{GH}/47Tuc/HST/mastDownload/HST/j8uq80jvq/j8uq80jvq_flc.fits'
    h = PosCorrBasis.read_header(flc)
    assert h['CHIP_Y_OFFSETS'] == {1: 2049.0}
    fd = DM._load_fits_catalog(__import__('pathlib').Path(CG.catalog_path_of(flc)))
    assert fd['_chip_y_offsets'] == {1: 2049.0}
    t = np.zeros(3, dtype=[('x', float), ('y', float), ('chip_ext', int)]); t['y'] = [2100.0, 3000.0, 4000.0]; t['chip_ext'] = 1
    assert np.array_equal(_chip_of(t, t['y'], h), [4, 4, 4])
    assert np.array_equal(_chip_of(t, t['y'], {'INSTRUME': 'ACS', 'DETECTOR': 'WFC'}), [4, 4, 4])    # no offsets: y fallback
    src = {f: open(os.path.join(ROOT, f)).read() for f in ('bp3m/pipeline/residual_export.py', 'bp3m/pipeline/header_frame.py',
                                                           'bp3m/pipeline/cte_popfit_v2.py', 'bp3m/pipeline/photometric_zp.py',
                                                           'bp3m/pipeline/data_loader_master.py', 'bp3m/data_loader_flc.py',
                                                           'bp3m/pipeline/hst_catalog_crossmatch.py', 'bp3m/pipeline/run_alignment_cte.py')}
    # 12-26 (integration; audit review 163 item 3): VALUES of the label export's y_chip, not its source text
    from bp3m.pipeline.residual_export import y_on_chip
    yy, cc = np.array([100.0, 2100.0, 3000.0, 4000.0]), np.array([1, 4, 4, 2])
    assert np.array_equal(y_on_chip(yy, cc, 'WFC3'), [100.0, 49.0, 949.0, 4000.0])
    assert np.array_equal(y_on_chip(yy, cc, 'ACS'), [100.0, 52.0, 952.0, 4000.0])
    assert np.array_equal(y_on_chip(yy, cc, 'NIRCAM', jwst=True), yy)
    assert "df['y_chip'] = y_on_chip(df['y'], df['chip'], inst, jw)" in src['bp3m/pipeline/residual_export.py']
    assert "df['chip'] = physical_chip(" in src['bp3m/pipeline/header_frame.py']
    assert "'chip_phys' if 'chip_phys' in df.columns" in src['bp3m/pipeline/cte_popfit_v2.py']
    assert '"chip_phys":               _chip_phys' in src['bp3m/pipeline/data_loader_master.py']
    assert src['bp3m/data_loader_flc.py'].count('offsets=cat_chip_offsets') == 2
    assert 'offsets=_cat_offsets' in src['bp3m/pipeline/hst_catalog_crossmatch.py']
    for f in ('bp3m/pipeline/photometric_zp.py', 'bp3m/pipeline/run_alignment_cte.py'):
        assert 'physical_chip' in src[f]


_SCRIPT = r'''
import sys, numpy as np
from astropy.io import fits
from bp3m.pos_corr_basis import make_pos_corr
GH = sys.argv[1]; out = {}
specs = sys.argv[3].split(';'); ims = [s.split(':') for s in sys.argv[4].split(',')]
for si, spec in enumerate(specs):
    pc = make_pos_corr(spec)
    for fld, im, force4 in ims:
        if force4 == '1' and '#gauge=affine' in spec:
            continue
        p = f'{GH}/{fld}/HST/mastDownload/HST/{im}/{im}'
        t = np.array(fits.getdata(p + '_flc_catalog.fits', 1))
        t = t[np.isfinite(t['x']) & np.isfinite(t['y']) & np.isfinite(t['mag'])]
        if force4 == '1':
            t['chip_ext'] = 4
        b = pc.bias(t, pc.read_header(p + '_flc.fits'))
        out[f'{si}|{im}|{force4}'] = np.zeros((2, 0)) if b is None else np.vstack([np.asarray(b[0], float), np.asarray(b[1], float)])
np.savez(sys.argv[2], **out)
'''


def test_gdc_full_frame_bit_identical_and_subarrays_on_the_top_chip(tmp_path):
    """New pos_corr (v13c basis without gauge, v13c + affine8 gauge with the prior reference, v4 C_r2) vs gaia-model 488e61c:
    full frames bit-identical; a top-chip subarray now equals the OLD code given chip_ext = 4 (the physical chip)."""
    old = tmp_path / 'old'; old.mkdir()
    subprocess.run(f'git -C {ROOT} archive {BASE} bp3m | tar -x -C {old}', shell=True, check=True)
    spt = tmp_path / 'cmp.py'; spt.write_text(_SCRIPT)
    specs = ';'.join([f'{ML}/v13a/v13cA/models_v13a_pinned_dmclamp:v13a#gauge=none',
                      f'{ML}/v13a/v13cA/models_v13a_pinned_dmclamp:v13a#gauge=affine8,gauge_ref=prior:{ML}/v5oct/optionC/prior_model.json',
                      f'{ML}/v4/gdc_basis_v2:C_r2'])
    ims_new = 'NGC_7492:jf7918p2q:0,NGC_7492:if7917tjq:0,NGC_7492:iaax68o9q:0,Terzan_9:jcx315uoq:0,Terzan_9:ibcw01acq:0'
    ims_old = ims_new + ',NGC_7492:iaax68o9q:1,Terzan_9:ibcw01acq:1'
    env = dict(os.environ, BP3M_HOME='/bootes_raid6/users/kmckinnon/.bp3m')
    procs = [subprocess.Popen([sys.executable, str(spt), GH, str(tmp_path / f'{n}.npz'), specs, ims],
                              env=dict(env, PYTHONPATH=pp), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
             for n, pp, ims in (('old', str(old), ims_old), ('new', ROOT, ims_new))]
    for p in procs:
        _, err = p.communicate(timeout=3000)
        assert p.returncode == 0, err.decode()[-3000:]
    O, N = np.load(tmp_path / 'old.npz'), np.load(tmp_path / 'new.npz')
    for si in range(3):
        for im in ('jf7918p2q', 'if7917tjq', 'jcx315uoq'):                    # full frames: bit-identical
            k = f'{si}|{im}|0'
            assert O[k].shape == N[k].shape and O[k].size > 0 and O[k].tobytes() == N[k].tobytes(), k
        for im in ('iaax68o9q', 'ibcw01acq'):                                  # top-chip subarrays: changed
            k = f'{si}|{im}|0'
            assert N[k].size > 0 and not np.array_equal(O[k], N[k]), k
            if f'{si}|{im}|1' in O.files:                                      # = the old code on the physical chip
                assert np.array_equal(N[k], O[f'{si}|{im}|1']), k
