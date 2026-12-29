"""Order-independent trust rule (audit eighth review, item 2; 2026-12-23): BP3M_XMV_ZP=robust
(12-29: replaces lsq of 12-23, whose plain least squares and image verdict refused healthy images; audit reviews 379 to 388).

The flags must be a property of the data: renaming the images (which changes every name-order choice), or handing them over
in another order, must not change which (star, image) pairs are trusted."""
import numpy as np
import pandas as pd
import pytest

from gaia_cross_match import validator as V


WRONG = set()                                                # (star number, image index) of the planted wrong matches


def _field(seed=4, n_img=14, n_star=260, bad_img=5):
    """A strip of overlapping images: each star is seen in a window of ~4 neighbouring images, every image has its own
    zero point, a few detections are wrong matches (0.6 mag off), and one image has a 0.2 mag offset on a quarter of its
    stars (with half shifted, a median offset has no defined right answer, so that case is not used)."""
    rng = np.random.default_rng(seed)
    zp_true = rng.normal(0, 0.08, n_img); mag = rng.uniform(17, 22, n_star); pos = rng.uniform(0, n_img, n_star)
    out = []; WRONG.clear()
    for i in range(n_img):
        sel = np.flatnonzero(np.abs(pos - i) < 2.0)
        m = mag[sel] - zp_true[i] + rng.normal(0, 0.01, len(sel))
        wrong = rng.random(len(sel)) < 0.04; m[wrong] += 0.6; WRONG.update((int(k) + 1, i) for k in sel[wrong])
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
    zp = V.propagate_zps_bfs(comp, pw, ref) if mode == 'bfs' else V.solve_zps_robust(comp, pw, ref)
    gs = {n: g[n] for n in sorted(comp)}
    src, img = V.validate_filter_group(gs, ref, zp, 0.1, 0.05, 10.0, image_test='ref' if mode == 'bfs' else 'none',
                                    misfits=None if mode == 'bfs' else V.link_misfits(comp, pw, zp))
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
    err = {m: np.array([f(comp, pw, names[0])[x] for x in names]) - want for m, f in (('lsq', V.solve_zps_lsq), ('robust', V.solve_zps_robust), ('bfs', V.propagate_zps_bfs))}
    edge = np.std([pw[(names[i], names[j])][0] - (zp_true[j] - zp_true[i]) for i in range(n) for j in range(i + 1, n) if (names[i], names[j]) in pw])
    assert np.max(np.abs(err['lsq'])) < 4 * edge, (np.max(np.abs(err['lsq'])), edge)
    assert np.max(np.abs(err['robust'])) < 4 * edge
    assert np.std(err['lsq']) <= np.std(err['bfs']) and np.std(err['robust']) <= np.std(err['bfs'])


@pytest.mark.parametrize('seed', [1, 2, 3])
def test_robust_flags_do_not_depend_on_names_or_order(seed):
    tables, _ = _field()
    n = len(tables); rng = np.random.default_rng(seed)
    names_a = [f'j{k:03d}q' for k in range(n)]
    names_b = [f'j{k:03d}q' for k in rng.permutation(n)]            # other names: every name-order choice changes
    fa, za, ia = _flags(tables, names_a, range(n), 'robust')
    fb, zb, ib = _flags(tables, names_b, list(rng.permutation(n)), 'robust')
    assert fa == fb
    assert ia == ib
    assert max(abs(za[k] - zb[k]) for k in za) < 1e-9


def test_robust_same_input_in_another_order_is_bit_identical():
    tables, _ = _field()
    n = len(tables); names = [f'j{k:03d}q' for k in range(n)]
    fa, za, _ = _flags(tables, names, range(n), 'robust')
    fb, zb, _ = _flags(tables, names, list(reversed(range(n))), 'robust')
    assert fa == fb and za == zb


def test_robust_flags_the_wrong_matches_and_the_bad_image():
    tables, _ = _field()
    n = len(tables); names = [f'j{k:03d}q' for k in range(n)]
    f, _, img_ok = _flags(tables, names, range(n), 'robust')
    assert all(img_ok.values())                                      # no verdict on whole images
    assert 0.02 < np.mean([not v for v in f.values()]) < 0.30
    seen = {}
    for (sid, _k) in f:
        seen[sid] = seen.get(sid, 0) + 1
    planted = [(sid * 128, k) for sid, k in WRONG if k != 5 and seen[sid * 128] > 1]      # a star seen once cannot be judged; image 5 is the bad one
    assert len(planted) > 15 and not any(f[w] for w in planted)


def test_zp_mode_reads_the_environment(monkeypatch):
    monkeypatch.delenv('BP3M_XMV_ZP', raising=False); assert V.zp_mode() == 'bfs'
    monkeypatch.setenv('BP3M_XMV_ZP', 'robust'); assert V.zp_mode() == 'robust'
    for bad, why in (('tree', 'expected'), ('lsq', 'withdrawn')):
        monkeypatch.setenv('BP3M_XMV_ZP', bad)
        with pytest.raises(ValueError, match=why):
            V.zp_mode()


def _kept(tables, names, order=None, mode='robust'):
    f, zp, ok = _flags(tables, names, order or range(len(tables)), mode)
    return {k: np.mean([v for (s, i), v in f.items() if i == k]) for k in range(len(tables))}, zp, ok


def _deep(n_img=12, n_star=300, sigma=0.01, seed=11):
    rng = np.random.default_rng(seed); mag = rng.uniform(17, 21, n_star); T = []
    for i in range(n_img):
        T.append(pd.DataFrame(dict(gaia_source_id=(np.arange(n_star, dtype=np.int64) + 1) * 128, hst_mag_st_gdc=mag + rng.normal(0, sigma, n_star), hst_mag_err_gdc=np.full(n_star, sigma))))
    return T, rng


def test_planted_false_links_do_not_drag_a_good_image():
    """Six images that share only a few stars, all wrongly matched (2.5 mag off), with ONE good image: the 47 Tuc case
    j8c051tjq.  Plain least squares moves the good image by more than the noise; the robust solution does not."""
    T, _ = _deep(); X = T[0]; n = len(T)
    own = X.iloc[:0]
    extra = []
    for k in range(6):                                       # stars only image 0 and one false partner have; the partner's other stars link it well
        ids = (np.arange(25, dtype=np.int64) + 5000 + 100 * k) * 128
        own = pd.concat([own, pd.DataFrame(dict(gaia_source_id=ids, hst_mag_st_gdc=19.0, hst_mag_err_gdc=.01))])
        extra.append(pd.concat([T[k + 1].iloc[50:].copy(), pd.DataFrame(dict(gaia_source_id=ids, hst_mag_st_gdc=21.5, hst_mag_err_gdc=.01))]))
    X = pd.concat([X.iloc[:50], own], ignore_index=True)     # image 0 and its false partners share only the wrong stars
    T = [X] + [e.reset_index(drop=True) for e in extra] + T[7:]
    names = [f'j{k:03d}q' for k in range(n)]; g = _group(T, names, range(n)); pw = V.compute_pairwise_zps(g)
    assert sum(abs(z) > 2 for (a, b), (z, _) in pw.items() if a == names[0]) == 6
    comp = V.find_overlap_components(list(g), pw)[0]
    off = lambda z: abs(z[names[0]] - np.median([z[x] for x in names[7:]]))
    assert off(V.solve_zps_lsq(comp, pw, names[8])) > 0.3 and off(V.solve_zps_robust(comp, pw, names[8])) < 0.02
    f, _, _ = _flags(T, names, range(n), 'robust')
    assert np.mean([f[(int(s), 0)] for s in T[0].gaia_source_id[:50]]) > 0.95


def test_a_constant_offset_of_one_image_is_taken_up_by_its_zero_point():
    T, _ = _deep(); T[4]['hst_mag_st_gdc'] += 0.7; names = [f'j{k:03d}q' for k in range(len(T))]
    kept, zp, ok = _kept(T, names)
    assert all(ok.values()) and min(kept.values()) > 0.95
    assert abs((zp[4] - np.median([zp[k] for k in zp if k != 4])) + 0.7) < 0.01


def test_faint_images_are_not_refused_as_a_whole():
    """Errors measured from the flux itself (a star measured too bright gets the smaller error): the M81 F658N group."""
    rng = np.random.default_rng(3); n_star = 80; flux = rng.uniform(2.5, 8, n_star); T = []
    for i in range(10):
        f = np.clip(flux + rng.normal(0, 1, n_star), .8, None)
        T.append(pd.DataFrame(dict(gaia_source_id=(np.arange(n_star, dtype=np.int64) + 1) * 128, hst_mag_st_gdc=25 - 2.5 * np.log10(f), hst_mag_err_gdc=1.0857 / f)))
    kept, _, ok = _kept(T, [f'j{k:03d}q' for k in range(10)])
    assert all(ok.values()) and min(kept.values()) > 0.85


def test_misfit_is_recorded_with_the_sign_of_residual_after_zp():
    pw = {}
    for a, b, z, n in (('a', 'b', 0., 90), ('b', 'c', 0., 90), ('a', 'c', .3, 10)):
        pw[(a, b)] = (z, n); pw[(b, a)] = (-z, n)
    m = V.link_misfits({'a', 'b', 'c'}, pw, dict(a=0., b=0., c=0.))
    assert m['a'] == (0., 2, 100) and m['c'][1:] == (2, 100)
    m = V.link_misfits({'a', 'b'}, {('a', 'b'): (.2, 5), ('b', 'a'): (-.2, 5)}, dict(a=0., b=0.))
    assert m['a'][0] == pytest.approx(-.2) and m['b'][0] == pytest.approx(.2)


def test_whole_quality_step_writes_the_robust_flags(tmp_path, monkeypatch):
    (tmp_path / 'F').mkdir(); T, _ = _deep(n_img=5, n_star=60); names = [f'j{k:03d}q' for k in range(5)]; T[2].loc[:3, 'hst_mag_st_gdc'] += 1.0
    g = _group(T, names, range(5))
    for d in g.values():
        d['filter'] = 'F606W'; d['image_dir'] = str(tmp_path)
    monkeypatch.setenv('BP3M_XMV_ZP', 'robust')
    monkeypatch.setattr(V, 'find_processed_images', lambda *a, **k: g)
    out = {}
    monkeypatch.setattr(V, 'write_source_quality', lambda d, *a, _w=V.write_source_quality: out.setdefault(d['image_name'], _w(d, *a)))
    monkeypatch.setattr(V, '_img_file', lambda d, what, write=False, _i=iter(range(99)): str(tmp_path / f'{what}_{next(_i)}.csv'))
    class Stop(Exception): pass
    def stop(*a, **k): raise Stop
    monkeypatch.setattr(V, 'build_global_catalog', stop)
    try:
        V.validate_target('F', str(tmp_path))
    except Stop:
        pass
    q = {n: pd.read_csv(p) for n, p in out.items()}
    assert sorted(q) == names and all((x.mag_scale == 'mag_st_gdc+RobustZP').all() and x.offset_mag_ok.all() for x in q.values())
    assert not q['j002q'].is_trustworthy[:4].any() and q['j002q'].is_trustworthy[4:].mean() > .9


def test_unfinished_solution_is_reported(capsys):
    pw = {}                                                  # a and b hang together well; one false link of 2 mag from c
    for a, b, z, n in (('a', 'b', 0., 90), ('b', 'c', 0., 90), ('a', 'c', 2., 30)):
        pw[(a, b)] = (z, n); pw[(b, a)] = (-z, n)
    z = V.solve_zps_robust({'a', 'b', 'c'}, pw, 'a'); assert 'WARNING' not in capsys.readouterr().out
    assert max(abs(v) for v in z.values()) < 0.03
    V.solve_zps_robust({'a', 'b', 'c'}, pw, 'a', max_iter=1); assert 'WARNING' in capsys.readouterr().out
