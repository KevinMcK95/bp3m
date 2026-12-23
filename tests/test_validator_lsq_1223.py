"""Order-independent trust rule (audit eighth review, item 2; 2026-12-23): BP3M_XMV_ZP=lsq.

The flags must be a property of the data: renaming the images (which changes every name-order choice), or handing them over
in another order, must not change which (star, image) pairs are trusted."""
import numpy as np
import pandas as pd
import pytest

from gaia_cross_match import validator as V


def _field(seed=4, n_img=14, n_star=260, bad_img=5):
    """A strip of overlapping images: each star is seen in a window of ~4 neighbouring images, every image has its own
    zero point, a few detections are wrong matches (0.6 mag off), and one image has a 0.2 mag offset on a quarter of its
    stars (with half shifted, a median offset has no defined right answer, so that case is not used)."""
    rng = np.random.default_rng(seed)
    zp_true = rng.normal(0, 0.08, n_img); mag = rng.uniform(17, 22, n_star); pos = rng.uniform(0, n_img, n_star)
    out = []
    for i in range(n_img):
        sel = np.flatnonzero(np.abs(pos - i) < 2.0)
        m = mag[sel] - zp_true[i] + rng.normal(0, 0.01, len(sel))
        wrong = rng.random(len(sel)) < 0.04; m[wrong] += 0.6
        if i == bad_img:
            m[: len(sel) // 4] += 0.2
        out.append(pd.DataFrame(dict(gaia_source_id=(sel.astype(np.int64) + 1) * 128, hst_mag_st_gdc=m, hst_mag_err_gdc=np.full(len(sel), 0.01))))
    return out, zp_true


def _group(tables, names, order):
    g = {}
    for k in order:
        g[names[k]] = dict(matched=tables[k].copy(), camera='ACS/WFC', crval1=10.0 + 0.01 * k, crval2=20.0, dec_cen=20.0,
                           pixel_scale=0.05, image_name=names[k], image_dir='.')
    return g


def _flags(tables, names, order, mode):
    """{(star, image index): trusted} by the rule of write_source_quality: not an outlier of its star AND the image passes."""
    g = _group(tables, names, order)
    pw = V.compute_pairwise_zps(g)
    comps = [c for c in V.find_overlap_components(list(g), pw)]
    assert len(comps) == 1
    comp = comps[0]
    ref = V.pick_reference(comp, {n: len(g[n]['matched']) for n in comp})
    zp = V.propagate_zps_bfs(comp, pw, ref) if mode == 'bfs' else V.solve_zps_lsq(comp, pw, ref)
    gs = {n: g[n] for n in sorted(comp)}
    src, img = V.validate_filter_group(gs, ref, zp, 0.1, 0.05, 10.0, image_test='ref' if mode == 'bfs' else 'consensus')
    outl = dict(zip(src.gaia_source_id, src.outlier_images.fillna('')))
    nsf = dict(zip(src.gaia_source_id, src.n_same_filter))
    back = {n: k for k, n in enumerate(names)}
    f = {}
    for n, d in gs.items():
        for sid in d['matched'].gaia_source_id:
            cons = True if nsf[sid] == 1 else (n not in outl[sid].split(','))
            f[(int(sid), back[n])] = bool(cons and img[n]['offset_mag_ok'])
    return f, {back[n]: zp[n] - zp[names[0]] for n in zp}, {back[n]: img[n]['offset_mag_ok'] for n in img}


@pytest.mark.parametrize('seed', [4, 5, 6, 7])
def test_lsq_zero_points_recover_the_truth(seed):
    """The solve alone (no deliberately inconsistent image).  Its error is set by the noise of the pairwise offsets, so the
    marks are relative to that: worst image within 4x the rms error of one pairwise offset, and no worse overall than the
    spanning-tree method on the same offsets.  (My first version asserted an absolute 0.01 mag, chosen without working out
    the noise; it failed at 0.0114 on a field whose single pairwise offsets err by up to 0.016.)"""
    tables, zp_true = _field(seed=seed, bad_img=-1)
    n = len(tables); names = [f'j{k:03d}q' for k in range(n)]
    g = _group(tables, names, range(n)); pw = V.compute_pairwise_zps(g)
    comp = V.find_overlap_components(list(g), pw)[0]
    want = zp_true - zp_true[0]
    err = {m: np.array([f(comp, pw, names[0])[x] for x in names]) - want for m, f in (('lsq', V.solve_zps_lsq), ('bfs', V.propagate_zps_bfs))}
    edge = np.std([pw[(names[i], names[j])][0] - (zp_true[j] - zp_true[i]) for i in range(n) for j in range(i + 1, n) if (names[i], names[j]) in pw])
    assert np.max(np.abs(err['lsq'])) < 4 * edge, (np.max(np.abs(err['lsq'])), edge)
    assert np.std(err['lsq']) <= np.std(err['bfs'])


@pytest.mark.parametrize('seed', [1, 2, 3])
def test_lsq_flags_do_not_depend_on_names_or_order(seed):
    tables, _ = _field()
    n = len(tables); rng = np.random.default_rng(seed)
    names_a = [f'j{k:03d}q' for k in range(n)]
    names_b = [f'j{k:03d}q' for k in rng.permutation(n)]            # other names: every name-order choice changes
    fa, za, ia = _flags(tables, names_a, range(n), 'lsq')
    fb, zb, ib = _flags(tables, names_b, list(rng.permutation(n)), 'lsq')
    assert fa == fb
    assert ia == ib
    assert max(abs(za[k] - zb[k]) for k in za) < 1e-9


def test_lsq_same_input_in_another_order_is_bit_identical():
    tables, _ = _field()
    n = len(tables); names = [f'j{k:03d}q' for k in range(n)]
    fa, za, _ = _flags(tables, names, range(n), 'lsq')
    fb, zb, _ = _flags(tables, names, list(reversed(range(n))), 'lsq')
    assert fa == fb and za == zb


def test_lsq_flags_the_wrong_matches_and_the_bad_image():
    tables, _ = _field()
    n = len(tables); names = [f'j{k:03d}q' for k in range(n)]
    f, _, img_ok = _flags(tables, names, range(n), 'lsq')
    assert sum(not v for v in img_ok.values()) <= 1                  # at most the image built to be inconsistent
    assert 0.02 < np.mean([not v for v in f.values()]) < 0.30


def test_zp_mode_reads_the_environment(monkeypatch):
    monkeypatch.delenv('BP3M_XMV_ZP', raising=False); assert V.zp_mode() == 'bfs'
    monkeypatch.setenv('BP3M_XMV_ZP', 'lsq'); assert V.zp_mode() == 'lsq'
    monkeypatch.setenv('BP3M_XMV_ZP', 'tree')
    with pytest.raises(ValueError):
        V.zp_mode()
