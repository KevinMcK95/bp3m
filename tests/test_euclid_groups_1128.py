"""11-28 user decision 7: the Euclid exposure-group coupling (BP3M_EUCLID_GROUP_SIGMA) is HIERARCHICAL, built by the same
solver builder as the same-visit sibling prior and the hi/lo chip pair (BP3MSolver._sibling_group_precision; linear +
pointing terms, chip / poly columns uncoupled):  theta_q = m_E + delta_q, delta_q ~ N(0, Sigma), m_E ~ N(c, tau^2 - Sigma).

  * prior-only marginals: every quadrant exactly N(c, tau^2); the exposure mean tau^2 - Sigma + Sigma / N (N = 16, 144);
  * brute force: the dense / sparse v1 step and the pop-fit step equal a dense solve of the full (r, v, mu) normal equations
    with the hierarchical priors built HERE from the definition -- with the sibling prior (HST visits) and the Euclid groups
    both on in one solve;
  * coupling off: the dense step is bit-identical to the pre-change solver (a4d8d6d);
  * near-flat own priors (EXPFRAME-like): the hierarchical step stays close to the old flat-mean form (size reported).
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bp3m.solver import BP3MSolver, DEG2RAD, _make_pair_coupling_inv   # noqa: E402
import test_sibling_paths as TSP                                        # noqa: E402

EG = dict(rot_deg=0.05, scale=1e-3, skew=1e-3, pointing_mas=5.0)        # Sigma (one quadrant about its exposure mean)
ENV = 'BP3M_EUCLID_GROUP_SIGMA'


def _env(on):
    if on:
        os.environ[ENV] = f"{EG['rot_deg']},{EG['scale']},{EG['skew']},{EG['pointing_mas']}"
    else:
        os.environ.pop(ENV, None)


def _add_euclid(s, rng, n_exp=(4, 3), tau_abcd=1e-2, tau_pt=50.0, sig=0.5):
    """Append Euclid quadrant images (meta ground_survey 'euclid', expnum) observing the same stars."""
    nr = s.N_R; n_chip = s.N_CHIP
    for e, nq in enumerate(n_exp):
        rot = 20.0 + 30.0 * e
        th = rot * DEG2RAD; cr, sn = np.cos(th), np.sin(th)
        dt = 3.0 + e
        m_dev = np.r_[rng.normal(0, 2e-4, 4), rng.normal(0, 2, 2)]
        for q in range(nq):
            name = f'euclid_{1000 + e}_{q}'
            meta = dict(dec0=0.0, orig_rot_deg=rot, initial_scale_ratio=1.0, hst_time_mjd=TSP.MJD0 + 365.25 * dt, instrument='EUCLID',
                        detector='VIS', filter='VIS', ground_survey='euclid', expnum=1000 + e)
            rp = np.r_[cr, sn, -sn, cr, 0.0, 0.0, np.zeros(n_chip)]
            rt = rp + np.r_[m_dev + np.r_[rng.normal(0, 1e-5, 4), rng.normal(0, 0.5, 2)], np.zeros(n_chip)]
            sel = np.sort(rng.choice(s.n_stars, int(0.6 * s.n_stars), replace=False)); n = len(sel)
            xy = rng.uniform(-1000, 1000, (n, 2))
            X = np.zeros((n, 2, nr)); X[:, 0, 0] = xy[:, 0]; X[:, 0, 1] = xy[:, 1]; X[:, 0, 4] = 1
            X[:, 1, 2] = xy[:, 0]; X[:, 1, 3] = xy[:, 1]; X[:, 1, 5] = 1
            JU = np.zeros((n, 2, 5)); JU[:, 0, 0] = JU[:, 1, 1] = 1; JU[:, 0, 2] = JU[:, 1, 3] = dt
            v = np.zeros((n, 5))
            xys = np.einsum('nij,j->ni', X, rt) - np.einsum('nij,nj->ni', JU, v) + sig * rng.standard_normal((n, 2))
            P = np.diag(np.r_[np.full(4, tau_abcd ** -2), np.full(2, tau_pt ** -2), np.ones(n_chip)])
            s.image_names.append(name); s.images[name] = meta
            s._img_data[name] = dict(n=n, sidx=sel, use_for_fit=np.ones(n, bool), JU=JU, X_mat=X, xys=xys,
                                     Cs=np.tile(sig ** 2 * np.eye(2), (n, 1, 1)), r_prior=rp, C_r_prior_inv=P,
                                     X_c=xy[:, 0], Y_c=xy[:, 1], chip_hi=np.zeros(n))
    return s


def _eg_s2():
    return np.r_[(EG['rot_deg'] * DEG2RAD) ** 2, EG['scale'] ** 2, EG['skew'] ** 2, EG['skew'] ** 2,
                 EG['pointing_mas'] ** 2, EG['pointing_mas'] ** 2]


def _hier(s, idx, s2, K):
    """Hierarchical joint precision from the definition (independent of the solver builder) on parameters K."""
    k = len(K); n = len(idx)
    Gs = [TSP._G(s.images[s.image_names[j]], 0)[:k, :k] if k == 6 else TSP._G(s.images[s.image_names[j]], s.N_CHIP) for j in idx]
    Ps = [s._img_data[s.image_names[j]]['C_r_prior_inv'][np.ix_(K, K)] for j in idx]
    T0 = np.linalg.inv(Gs[0]) @ np.linalg.inv(Ps[0]) @ np.linalg.inv(Gs[0]).T
    Am = T0 - np.diag(s2)
    Sig = np.zeros((n * k, n * k)); P = np.zeros((n * k, n * k))
    for a in range(n):
        P[a*k:(a+1)*k, a*k:(a+1)*k] = Ps[a]
        for c in range(n):
            Sig[a*k:(a+1)*k, c*k:(c+1)*k] = np.linalg.inv(Ps[a]) if a == c else Gs[a] @ Am @ Gs[c].T
    dd = 1 / np.sqrt(np.diag(Sig))
    Q = dd[:, None] * np.linalg.inv(dd[:, None] * Sig * dd[None, :]) * dd[None, :]
    return Q, np.concatenate([j * s.N_R + K for j in idx]), P


def _brute(s, kind, groups, old_flat=None):
    """TSP._brute with arbitrary groups [(idx, s2, K)]; old_flat = list of (idx, C_g): the pre-11-28 flat-mean form."""
    P = TSP.POP
    nr, ni, ns = s.N_R, len(s.image_names), s.n_stars
    R, V = nr * ni, 5 * ns; N = R + V + 2
    A = np.zeros((N, N)); b = np.zeros(N)
    for j, img in enumerate(s.image_names):
        d = s._img_data[img]; W = np.linalg.inv(d['Cs'])
        for k in range(d['n']):
            D = np.zeros((2, N)); D[:, j * nr:(j + 1) * nr] = -d['X_mat'][k]
            st = R + 5 * d['sidx'][k]; D[:, st:st + 5] = d['JU'][k]
            A += D.T @ W[k] @ D; b -= D.T @ W[k] @ d['xys'][k]
        A[j * nr:(j + 1) * nr, j * nr:(j + 1) * nr] += d['C_r_prior_inv']
        b[j * nr:(j + 1) * nr] += d['C_r_prior_inv'] @ d['r_prior']
    for i in range(ns):
        st = R + 5 * i
        A[st:st + 5, st:st + 5] += s.C_survey_inv[i]; b[st:st + 5] += s.C_survey_inv_dot_v[i]
        if kind == 'v1':
            continue
        for k in (0, 1):
            D = np.zeros(N); D[st + 2 + k] = 1; D[R + V + k] = -1
            A += P['sigma_pm'] ** -2 * np.outer(D, D)
        A[st + 4, st + 4] += P['sigma_plx'] ** -2; b[st + 4] += P['sigma_plx'] ** -2 * P['plx_pop']
    A[R + V:, R + V:] += P['Cpop']; b[R + V:] += P['Cpop'] @ P['mu_prior']
    for idx, s2, K in groups:
        Q, pos, Pb = _hier(s, idx, s2, K)
        rp = np.concatenate([s._img_data[s.image_names[j]]['r_prior'][K] for j in idx])
        A[np.ix_(pos, pos)] += Q - Pb; b[pos] += (Q - Pb) @ rp
    for idx, C in (old_flat or []):
        cols = np.concatenate([np.arange(j * nr, (j + 1) * nr) for j in idx]); n = len(idx)
        A[np.ix_(cols, cols)] += np.kron(np.eye(n) - 1.0 / n, C)              # flat mean; pull toward the group mean
    dg = 1.0 / np.sqrt(np.diag(A))
    z = dg * np.linalg.solve(dg[:, None] * A * dg[None, :], dg * b)
    return z[:R], z[R + V:]


def _problem(seed, n_exp=(4, 3), tau_abcd=1e-2, tau_pt=50.0):
    s = TSP._prep_v1(_add_euclid(TSP._problem(seed), np.random.default_rng(seed + 100), n_exp, tau_abcd, tau_pt))
    s.n_images = len(s.image_names)
    return s


def _build(s, sib_on, eg_on):
    _env(eg_on)
    try:
        s._pair_groups = []
        TSP._with_sibling(sib_on, lambda: s._build_sibling_couplings())
    finally:
        _env(False)
    return s


def _groups_def(s, sib_on, eg_on):
    out = []
    K6 = np.arange(6)
    if sib_on:
        for grp in s.groups:
            idx = [s.image_names.index(n) for n in grp]
            sb = TSP.SIB
            s2 = np.r_[(sb['sigma_rot_deg'] * DEG2RAD) ** 2, sb['sigma_scale'] ** 2, sb['sigma_skew'] ** 2,
                       sb['sigma_skew'] ** 2, sb['sigma_pointing_mas'] ** 2, sb['sigma_pointing_mas'] ** 2]
            out.append((idx, s2, K6))
    if eg_on:
        exps = {}
        for j, n in enumerate(s.image_names):
            if s.images[n].get('ground_survey') == 'euclid':
                exps.setdefault(s.images[n]['expnum'], []).append(j)
        out += [(idx, _eg_s2(), K6) for _e, idx in sorted(exps.items())]
    return out


# ── prior-only marginals ─────────────────────────────────────────────────────────────────────────────────────────────
def test_prior_only_marginals_euclid_hierarchical():
    for N in (16, 144):
        s = TSP._Fake(); s.N_R = 6; s.N_CHIP = 0; s.poly_order = 1
        s.image_names, s.images, s._img_data = [], {}, {}
        rng = np.random.default_rng(N)
        for e, nq in ((7, N), (8, 1)):                                  # one exposure of N quadrants + a lone quadrant
            for q in range(nq):
                nm = f'euclid_{e}_{q}'; rot = 10.0 + rng.uniform(-0.01, 0.01)
                th = rot * DEG2RAD
                s.image_names.append(nm)
                s.images[nm] = dict(dec0=0.0, orig_rot_deg=rot, initial_scale_ratio=1.0, ground_survey='euclid', expnum=e,
                                    instrument='EUCLID', detector='VIS')
                s._img_data[nm] = dict(r_prior=np.r_[np.cos(th), np.sin(th), -np.sin(th), np.cos(th), 0, 0],
                                       C_r_prior_inv=np.diag(np.r_[np.full(4, 1e-2 ** -2), np.full(2, 50.0 ** -2)]))
        _build(s, False, True)
        assert [len(g[0]) for g in s._sib_groups] == [N]
        nr = 6; M = len(s.image_names)
        H = np.zeros((M * nr, M * nr))
        for j, nm in enumerate(s.image_names):
            H[j*nr:(j+1)*nr, j*nr:(j+1)*nr] += s._img_data[nm]['C_r_prior_inv']
        s._sib_add_H(H, nr)
        dd = 1 / np.sqrt(np.diag(H)); C = dd[:, None] * np.linalg.inv(dd[:, None] * H * dd[None, :]) * dd[None, :]
        for j, nm in enumerate(s.image_names):                          # every quadrant: exactly its own prior
            T = np.linalg.inv(s._img_data[nm]['C_r_prior_inv']); Cj = C[j*nr:(j+1)*nr, j*nr:(j+1)*nr]
            sc = np.sqrt(np.outer(np.diag(T), np.diag(T)))
            assert np.allclose(Cj / sc, T / sc, atol=1e-7), (N, nm)
        s2 = _eg_s2()
        V = np.zeros((6, M * nr))
        for j in range(N):
            V[:, j * nr:(j + 1) * nr] += np.linalg.inv(s._sibling_param_map(s.images[s.image_names[j]], chip=False)) / N
        var_mean = np.diag(V @ C @ V.T)
        G0 = s._sibling_param_map(s.images[s.image_names[0]], chip=False)
        tau2 = np.diag(np.linalg.inv(G0) @ np.linalg.inv(s._img_data[s.image_names[0]]['C_r_prior_inv']) @ np.linalg.inv(G0).T)
        want = tau2 - s2 + s2 / N
        assert np.allclose(var_mean, want, rtol=1e-4), (N, var_mean / want)


def test_euclid_sigma_not_below_prior_raises():
    s = _problem(3, tau_pt=1.0)                                         # own pointing prior 1 mas < Sigma 5 mas
    try:
        _build(s, False, True); raise AssertionError('Sigma >= tau must raise')
    except ValueError as e:
        assert 'Euclid exposure-group' in str(e) and 'pointing' in str(e), e


# ── brute force, sibling + Euclid groups in ONE solve (HST + Euclid images) ─────────────────────────────────────────
def test_dense_sparse_popfit_match_brute_force_sibling_and_euclid():
    from bp3m.solver_sparse import BP3MSolverSparse
    from bp3m.pipeline.run_pop_fit import _joint_solve_pop
    P = TSP.POP
    for sib_on, eg_on in ((True, True), (False, True), (True, False)):
        s = _build(_problem(12), sib_on, eg_on)
        n_g = len(s._sib_groups)
        assert n_g == (2 if sib_on else 0) + (2 if eg_on else 0), n_g
        r0, mu0 = TSP._r0(s), np.array([0.1, -0.2])
        grp = _groups_def(s, sib_on, eg_on)
        rb, _ = _brute(s, 'v1', grp)
        r_d, C_d = BP3MSolver._solve_one_pass(s, r0)[:2]
        sd = np.sqrt(np.diag(C_d))
        assert np.max(np.abs(r_d - rb) / sd) < 1e-6, ('dense', sib_on, eg_on, np.max(np.abs(r_d - rb) / sd))
        r_s = BP3MSolverSparse._solve_one_pass(s, r0)[0]
        assert np.max(np.abs(r_s - rb) / sd) < 1e-6, ('sparse', sib_on, eg_on)
        o = _joint_solve_pop(s, s.image_names, np.arange(s.n_stars), mu0, P['sigma_pm'], P['plx_pop'], P['sigma_plx'],
                             P['Cpop'], P['mu_prior'], r0)
        rbp, mbp = _brute(s, 'pop', grp)
        nR = len(r0); sdp = np.sqrt(np.diag(o[2])[:nR]); sdm = np.sqrt(np.diag(o[2])[nR:nR + 2])
        assert np.max(np.abs(o[0] - rbp) / sdp) < 1e-6 and np.max(np.abs(o[1] - mbp) / sdm) < 1e-6, ('pop', sib_on, eg_on)


# ── coupling off: the dense step is the pre-change solver's, bit for bit ────────────────────────────────────────────
def test_coupling_off_bitwise_old_solver():
    old = TSP._load_old.__wrapped__ if hasattr(TSP._load_old, '__wrapped__') else None
    import subprocess, tempfile, importlib.util
    src = subprocess.run(['git', '-C', ROOT, 'show', 'a4d8d6d:bp3m/solver.py'], check=True, capture_output=True, text=True).stdout
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:      # 12-27 (audit review 223 item 3): the import below leaves a __pycache__ beside the old source; on this disk its removal failed once in a full suite (Errno 39) before any assertion
        p = os.path.join(tmp, '_old_solver_a4d8d6d.py'); open(p, 'w').write(src)
        spec = importlib.util.spec_from_file_location('bp3m._old_solver_a4d8d6d', p)
        m = importlib.util.module_from_spec(spec); m.__package__ = 'bp3m'
        sys.modules[spec.name] = m; spec.loader.exec_module(m)
    s = _build(_problem(5), False, False)
    assert s._sib_groups == [] and s._euclid_groups == []
    r0 = TSP._r0(s)
    new = BP3MSolver._solve_one_pass(s, r0)
    s._euclid_groups = []                                               # the old code reads the attribute (empty: off)
    oldr = m.BP3MSolver._solve_one_pass(s, r0)
    for a, b in zip(new[:2], oldr[:2]):
        assert np.array_equal(np.asarray(a), np.asarray(b))


# ── near-flat own priors (EXPFRAME-like): close to the old flat-mean form ──────────────────────────────────────────
def test_near_flat_priors_close_to_old_flat_mean():
    s = _build(_problem(21, tau_abcd=1.0, tau_pt=1e5), False, True)    # own priors ~flat against Sigma
    r0 = TSP._r0(s)
    r_new, C_new = BP3MSolver._solve_one_pass(s, r0)[:2]
    flat = []
    for idx, _s2, _K in _groups_def(s, False, True):
        meta = s.images[s.image_names[idx[0]]]
        flat.append((idx, _make_pair_coupling_inv(meta, 1, sigma_pair_rot_deg=EG['rot_deg'], sigma_pair_scale=EG['scale'],
                                                  sigma_pair_skew=EG['skew'], sigma_pair_pointing=EG['pointing_mas'], n_chip=0)))
    r_old, _ = _brute(s, 'v1', [], old_flat=flat)
    sd = np.sqrt(np.diag(C_new))
    eu = np.concatenate([np.arange(j * s.N_R, (j + 1) * s.N_R) for j, n in enumerate(s.image_names) if n.startswith('euclid')])
    dev = np.abs(r_new - r_old) / sd
    print(f'  near-flat own priors: max |r_hier - r_flatmean| / sd = {dev.max():.2e} (Euclid images {dev[eu].max():.2e})')
    assert dev.max() < 0.05
    # with the tight production-like own priors (tau 1e-2 / 50 mas) the two forms differ (the old one counted the own prior N x)
    s2 = _build(_problem(21), False, True)
    r_new2, C2 = BP3MSolver._solve_one_pass(s2, TSP._r0(s2))[:2]
    r_old2, _ = _brute(s2, 'v1', [], old_flat=flat)
    print(f'  tight own priors: max |r_hier - r_flatmean| / sd = {np.max(np.abs(r_new2 - r_old2) / np.sqrt(np.diag(C2))):.2e}')
