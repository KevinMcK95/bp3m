"""12-23 (audit YA-07 / PX-07; found while undoing installs): the cross-image validation must give the same reference image,
zero points and image order in every process.  Before the fix the reference tie-break and the BFS path iterated a set of
image names, so they followed Python's per-process string hashing: six processes gave six different zero-point sets."""
import os, subprocess, sys, textwrap

CODE = textwrap.dedent('''
    import hashlib, numpy as np
    from gaia_cross_match import validator as V
    rng = np.random.default_rng(5); names = [f'j{rng.integers(36**7):07x}q' for _ in range(80)]; true = rng.normal(0, 0.05, 80); pw = {}
    for i in range(80):
        for j in rng.choice(80, 6, replace=False):
            if i != j and (names[i], names[j]) not in pw:
                z = float(true[j] - true[i] + rng.normal(0, 0.02)); pw[(names[i], names[j])] = (z, 10); pw[(names[j], names[i])] = (-z, 10)
    nm = {n: int(k) for n, k in zip(names, rng.integers(50, 500, 80))}; nm[names[3]] = nm[names[41]] = 999
    comp = [c for c in V.find_overlap_components(names, pw) if len(c) > 1][0]
    ref = V.pick_reference(comp, nm); zp = V.propagate_zps_bfs(comp, pw, ref)
    assert ref == min(names[3], names[41]) and zp[ref] == 0.0 and len(zp) == len(comp)
    print(ref, hashlib.md5(repr(sorted(zp.items())).encode()).hexdigest())
''')


def _run(seed):
    env = dict(os.environ, PYTHONHASHSEED=str(seed))
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env['PYTHONPATH'] = root + os.pathsep + env.get('PYTHONPATH', '')
    r = subprocess.run([sys.executable, '-c', CODE], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout.strip()


def test_reference_and_zero_points_do_not_depend_on_the_hash_seed():
    outs = {_run(s) for s in (0, 1, 2, 3, 4, 5, 77, 1234)}
    assert len(outs) == 1, outs


def test_images_are_found_in_name_order(tmp_path, monkeypatch):
    from gaia_cross_match import validator as V
    root = tmp_path / 'F' / 'HST' / 'mastDownload' / 'HST'
    for n in ('jzz', 'jaa', 'jmm'):
        (root / n).mkdir(parents=True); (root / n / f'{n}_flc_catalog.fits').write_text('x')
    monkeypatch.setattr(V, '_img_file', lambda d, what, write=False: os.path.join(d, 'x_flc_catalog.fits').replace('x_', os.path.basename(d) + '_'))
    monkeypatch.setattr(V, 'load_image_data', lambda d, n: {'name': n})
    assert list(V.find_processed_images('F', str(tmp_path))) == ['jaa', 'jmm', 'jzz']
