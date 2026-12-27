"""11-28 calib_priors: the same-visit sibling coupling prior in the CTE joint solve (run_alignment_cte._joint_solve_cte), the
rotation pop fit (run_pop_fit_rotation._joint_solve_pop_rot) and the CTE v2 frozen-frame response
(cte_popfit_v2._NewtonCTE._frame_response); default-on / opt-out resolution (bp3m.hst_prior.resolve_sibling, bp3m_run).

  * off: each path reproduces the b4440b4 code (sibling prior not implemented there) bit for bit;
  * on: the r / mu Newton step equals a brute-force dense solve of the full (r, v, mu) normal equations with the
    hierarchical sibling prior built in the test from its definition (independent of the solver's builder and of the
    Schur bookkeeping); the prior-only marginals are each image's own prior and tau^2 - s^2 + s^2/n for the visit mean
    (11-28 H11 fix: the per-image prior is no longer counted once per member); siblings sharing a true
    rotation / pointing are shrunk together, and with the CTE block on the system equals the off system plus exactly the
    dense solver's own sibling H / rhs (BP3MSolver._sib_add_H / _sib_add_rhs).
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bp3m import hst_prior as HP                                   # noqa: E402
from bp3m.solver import BP3MSolver, DEG2RAD                        # noqa: E402
from bp3m.pipeline import run_alignment_cte as RAC                 # noqa: E402
from bp3m.pipeline import run_pop_fit_rotation as RPR              # noqa: E402
from bp3m.pipeline import cte_popfit_v2 as CV2                     # noqa: E402

OLD = 'b4440b4'                      # last commit with the NotImplementedError guards (= the pre-change solve paths)
MJD0 = 51544.5 + 15.0 * 365.25
SIB = dict(sigma_rot_deg=1e-3, sigma_scale=2e-6, sigma_skew=2e-6, sigma_pointing_mas=0.02, sigma_chip_px=[0.01, 0.02],
           max_gap_min=40.0)
WID = dict(sigma_rot_deg=0.03, sigma_scale=2e-5, sigma_skew=1e-5, sigma_chip_px=0.01)


def _load_old(relpath, tag):
    """The module as of OLD (git), imported inside the bp3m.pipeline package so its relative imports resolve."""
    src = subprocess.run(['git', '-C', ROOT, 'show', f'{OLD}:{relpath}'], check=True, capture_output=True, text=True).stdout
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, f'_old_{tag}.py')
        with open(path, 'w') as f:
            f.write(src)
        spec = importlib.util.spec_from_file_location(f'bp3m.pipeline._old_{tag}', path)
        m = importlib.util.module_from_spec(spec); m.__package__ = 'bp3m.pipeline'
        sys.modules[spec.name] = m                # dataclasses resolve their module through sys.modules
        _dwb = sys.dont_write_bytecode            # 12-24 (audit review 40): no __pycache__ in tmp -- its removal failed at times
        sys.dont_write_bytecode = True            # ("Directory not empty: '__pycache__'", suites 1379j and 1379l)
        try:
            spec.loader.exec_module(m)
        finally:
            sys.dont_write_bytecode = _dwb
    return m


def _write_model(tmp, per_det_sib):
    """hst_prior_widths file; per_det_sib: {det: sibling block or None}."""
    per = {}
    for det, b in per_det_sib.items():
        per[det] = dict(WID)
        if b is not None:
            per[det]['sibling'] = b
    p = os.path.join(tmp, 'prior.json')
    json.dump(dict(model='hst_prior_widths', pos_corr_model_base=tmp, gauge_ref='prior:' + p, per_det=per), open(p, 'w'))
    return p


class _Fake(BP3MSolver):
    """The attributes the three solve paths read; the sibling machinery is the real BP3MSolver one."""

    def __init__(self):
        pass

    def _compute_Cs(self, img, r_j=None):
        return self._img_data[img]['Cs']


def _problem(seed, n_chip=0, cte=False, n_star=25, sig=0.5):
    """Two visits x 4 exposures (one orbit each; siblings share the TRUE r, deviating from the common prior centre) +
    one lone exposure of a third visit.  Linear model: xys = X r - JU v + noise."""
    rng = np.random.default_rng(seed)
    s = _Fake(); nr = 6 + n_chip; s.N_R = nr; s.N_CHIP = n_chip; s.poly_order = 1; s.fit_chip_offset = bool(n_chip)
    s.n_stars = n_star
    v_true = np.c_[rng.normal(0, 1, (n_star, 2)), rng.normal(0, 0.5, (n_star, 2)), rng.normal(0.1, 0.1, n_star)]
    sig_g = np.array([0.3, 0.3, 0.3, 0.3, 0.3])
    C = np.zeros((n_star, 5, 5)); C[:, range(5), range(5)] = sig_g ** -2
    s.C_survey_inv = C
    s.C_survey_inv_dot_v = np.einsum('nij,nj->ni', C, v_true + sig_g * rng.standard_normal((n_star, 5)))
    s._C_VG_inv_per_star = np.zeros((n_star, 5))
    xy = rng.uniform(-2000, 2000, (n_star, 2))
    mag = rng.uniform(18, 23, n_star)
    sfx = '_hi' if cte else ''
    spec = [('jabc01', 30.0, -6.0, k) for k in range(4)] + [('jabc02', 75.0, 6.0, k) for k in range(4)] + [('jabc03', 50.0, 1.0, 0)]
    s.image_names, s.images, s._img_data = [], {}, {}
    s.r_true = {}
    shared = {}
    for vis, rot, dt, k in spec:
        name = f'{vis}a{k}q{sfx}'
        th = rot * DEG2RAD; cr, sn = np.cos(th), np.sin(th)
        meta = dict(dec0=0.0, orig_rot_deg=rot, initial_scale_ratio=1.0, hst_time_mjd=MJD0 + 365.25 * dt + k * 8.0 / 1440,
                    instrument='ACS', detector='WFC', filter='F606W')
        rp = np.r_[cr, sn, -sn, cr, 0.0, 0.0, np.zeros(n_chip)]
        if vis not in shared:                                 # shared true deviation of the visit: rotation + pointing
            dth = rng.normal(0, 3e-4)
            shared[vis] = np.r_[-sn * dth, cr * dth, -cr * dth, -sn * dth, rng.normal(0, 3, 2), rng.normal(0, 0.05, n_chip)]
        rt = rp + shared[vis]
        sel = np.sort(rng.choice(n_star, int(0.8 * n_star), replace=False)); n = len(sel)
        Xc, Yc = xy[sel, 0] + rng.normal(0, 1, n), xy[sel, 1] + rng.normal(0, 1, n)
        X = np.zeros((n, 2, nr)); X[:, 0, 0] = Xc; X[:, 0, 1] = Yc; X[:, 0, 4] = 1; X[:, 1, 2] = Xc; X[:, 1, 3] = Yc; X[:, 1, 5] = 1
        hi = (Yc > 0).astype(float)
        if n_chip:
            X[:, 0, 6] = hi; X[:, 1, 7] = hi
        pf = rng.normal(0, 0.6, 2)
        JU = np.zeros((n, 2, 5)); JU[:, 0, 0] = JU[:, 1, 1] = 1; JU[:, 0, 2] = JU[:, 1, 3] = dt; JU[:, 0, 4] = pf[0]; JU[:, 1, 4] = pf[1]
        xys = np.einsum('nij,j->ni', X, rt) - np.einsum('nij,nj->ni', JU, v_true[sel]) + sig * rng.standard_normal((n, 2))
        P = np.diag(np.r_[np.full(4, 1e-2 ** -2), np.full(2, 50.0 ** -2), np.full(n_chip, 1.0)])
        d = dict(n=n, sidx=sel, use_for_fit=np.ones(n, bool), JU=JU, X_mat=X, xys=xys, Cs=np.tile(sig ** 2 * np.eye(2), (n, 1, 1)),
                 r_prior=rp, C_r_prior_inv=P, X_c=Xc, Y_c=Yc, chip_hi=hi)
        if cte:
            d['mag_inst'] = mag[sel]
        s.image_names.append(name); s.images[name] = meta; s._img_data[name] = d; s.r_true[name] = rt
    s.groups = [[n for n in s.image_names if n.startswith(v)] for v in ('jabc01', 'jabc02')]
    return s


def _r0(s, seed=7):
    rng = np.random.default_rng(seed)
    return np.concatenate([s._img_data[n]['r_prior'] + np.r_[1e-4 * rng.standard_normal(4), rng.standard_normal(2),
                                                             np.zeros(s.N_CHIP)] for n in s.image_names])


def _with_sibling(on, fn):
    with tempfile.TemporaryDirectory() as tmp:
        HP.set_model(_write_model(tmp, {'ACS/WFC': SIB}))
        try:
            HP.set_sibling(on)
            return fn()
        finally:
            HP.set_sibling(False); HP.set_model(None)


def _couple(s, on):
    def f():
        s._build_sibling_couplings(); return list(s._sib_groups)
    return _with_sibling(on, f)


# ── brute-force dense reference: the full (r, v, mu) quadratic, no Schur complements ─────────────────────────────────────
def _G(meta, n_chip):
    """(rot rad, scale, skew on/off, pointing x/y[, chip x/y detector px]) -> r deviations (the header Jacobians)."""
    th = meta['orig_rot_deg'] * DEG2RAD; sc = meta.get('initial_scale_ratio', 1.0); c, sn = np.cos(th), np.sin(th)
    G = np.zeros((6 + n_chip, 6 + n_chip))
    G[:4, :4] = [[-sc * sn, c, 1, 0], [sc * c, sn, 0, 1], [-sc * c, -sn, 0, 1], [-sc * sn, c, -1, 0]]
    G[4, 4] = G[5, 5] = 1
    if n_chip:
        G[6:, 6:] = [[sc * c, sc * sn], [-sc * sn, sc * c]]
    return G


def _K(s):
    return np.r_[np.arange(6), np.arange(s.N_R - s.N_CHIP, s.N_R)]


def pos_local(idx, s):
    return np.concatenate([k * s.N_R + _K(s) for k in range(len(idx))])


def _hier_precision(s, idx, sib=None):
    """Definition (H11 fix): theta_i = m + e_i, m ~ N(c, tau^2 - sigma_sib^2), e_i ~ N(0, sigma_sib^2) on the coupled
    parameters; tau^2 = each image's own prior.  Returns (Q, global positions, blockdiag of the per-image priors there)."""
    sib = sib or SIB; K = _K(s); k = len(K); n = len(idx)
    s2 = np.r_[(sib['sigma_rot_deg'] * DEG2RAD) ** 2, sib['sigma_scale'] ** 2, sib['sigma_skew'] ** 2, sib['sigma_skew'] ** 2,
               sib['sigma_pointing_mas'] ** 2, sib['sigma_pointing_mas'] ** 2, np.asarray(sib['sigma_chip_px'][:s.N_CHIP]) ** 2]
    Gs = [_G(s.images[s.image_names[j]], s.N_CHIP) for j in idx]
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
    pos = np.concatenate([j * s.N_R + K for j in idx])
    return Q, pos, P


def _brute(s, kind, sigma_pm, plx_pop, sigma_plx, Cpop, mu_prior, rot=None):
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
    for i in range(ns):                                     # Gaia prior + population PM / parallax prior (all members)
        st = R + 5 * i
        A[st:st + 5, st:st + 5] += s.C_survey_inv[i]; b[st:st + 5] += s.C_survey_inv_dot_v[i]
        if kind == 'v1':                                    # the v1 alignment (dense / sparse solver): no population prior
            continue
        c = np.zeros(2) if rot is None else rot[i]
        for k in (0, 1):
            D = np.zeros(N); D[st + 2 + k] = 1; D[R + V + k] = -1
            A += sigma_pm ** -2 * np.outer(D, D); b += sigma_pm ** -2 * D * c[k]
        A[st + 4, st + 4] += sigma_plx ** -2; b[st + 4] += sigma_plx ** -2 * plx_pop
        if kind == 'cte':                                   # flat (1e6)^-2 position prior of the CTE solve
            A[st, st] += 1e-12; A[st + 1, st + 1] += 1e-12
    A[R + V:, R + V:] += Cpop; b[R + V:] += Cpop @ mu_prior     # (v1: mu is decoupled; this keeps A invertible)
    for idx, _D in getattr(s, '_sib_groups', ()):           # sibling: the hierarchical prior built HERE from its definition
        Q, pos, P = _hier_precision(s, idx)                 # (independent of the solver's D): replaces the per-image priors
        rp = np.concatenate([s._img_data[s.image_names[j]]['r_prior'] for j in idx])[pos_local(idx, s)]
        A[np.ix_(pos, pos)] += Q - P; b[pos] += (Q - P) @ rp
    dg = 1.0 / np.sqrt(np.diag(A))                          # Jacobi scaling: the sibling widths make A stiff
    z = dg * np.linalg.solve(dg[:, None] * A * dg[None, :], dg * b)
    return z[:R], z[R + V:]


POP = dict(sigma_pm=0.5, plx_pop=0.1, sigma_plx=0.3, Cpop=np.eye(2) * 1e-2, mu_prior=np.zeros(2))


def _run_cte(mod, s, r0, mu0, cte_params=None, reg=1e-2):
    cp = cte_params or RAC.default_cte_params(spatial_order=1)
    return mod._joint_solve_cte(s, s.image_names, cp, 2002.16, None, np.arange(s.n_stars), POP['sigma_pm'], POP['plx_pop'],
                                POP['sigma_plx'], mu0, POP['mu_prior'], POP['Cpop'], r0, regularize_gamma=reg)


def _run_rot(mod, s, r0, mu0, rot, fix_r=False):
    return mod._joint_solve_pop_rot(s, s.image_names, np.arange(s.n_stars), mu0, POP['sigma_pm'], POP['plx_pop'],
                                    POP['sigma_plx'], POP['Cpop'], POP['mu_prior'], r0, fix_r=fix_r,
                                    rot_ra=rot[:, 0], rot_dec=rot[:, 1])


def _eq(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            _eq(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _eq(x, y)
    elif a is None:
        assert b is None
    else:
        assert np.array_equal(np.asarray(a), np.asarray(b)), 'off result differs from the pre-change code'


# ── 1. off = the pre-change code, bit for bit ──────────────────────────────────────────────────────────────────────────
def test_cte_off_bitwise_old():
    old = _load_old('bp3m/pipeline/run_alignment_cte.py', 'rac')
    for cte in (False, True):
        s = _problem(1, n_chip=2, cte=cte); s._sib_groups = []
        r0, mu0 = _r0(s), np.array([0.1, -0.2])
        _eq(_run_cte(RAC, s, r0, mu0), _run_cte(old, s, r0, mu0))


def test_rotation_off_bitwise_old():
    old = _load_old('bp3m/pipeline/run_pop_fit_rotation.py', 'rpr')
    s = _problem(2, n_chip=2); s._sib_groups = []
    rot = np.random.default_rng(3).normal(0, 0.05, (s.n_stars, 2)); r0, mu0 = _r0(s), np.array([0.1, -0.2])
    for fix_r in (False, True):
        _eq(_run_rot(RPR, s, r0, mu0, rot, fix_r), _run_rot(old, s, r0, mu0, rot, fix_r))


# ── 2. on: the Newton step = brute-force dense solve with the hierarchical sibling prior (built from its definition) ───────────────────────────────────────
def test_cte_on_matches_brute_force_and_shrinks():
    s = _problem(4, n_chip=2)
    s._sib_groups = _couple(s, True)
    assert [list(g[0]) for g in s._sib_groups] == [[0, 1, 2, 3], [4, 5, 6, 7]]       # the lone exposure (8) is not grouped
    r0, mu0 = _r0(s), np.array([0.1, -0.2])
    r_on, C_r_on, g_on, mu_on, C_sh = _run_cte(RAC, s, r0, mu0)[:5]
    rb, mub = _brute(s, 'cte', POP['sigma_pm'], POP['plx_pop'], POP['sigma_plx'], POP['Cpop'], POP['mu_prior'])
    sd = np.sqrt(np.diag(C_r_on)); sdm = np.sqrt(np.diag(C_sh)[-2:])
    assert np.max(np.abs(r_on - rb) / sd) < 1e-6 and np.max(np.abs(mu_on - mub) / sdm) < 1e-6
    assert np.allclose(g_on, 0, atol=1e-12)
    sib_on = s._sib_groups
    s._sib_groups = []
    r_off, C_r_off = _run_cte(RAC, s, r0, mu0)[:2]
    rbo, _ = _brute(s, 'cte', POP['sigma_pm'], POP['plx_pop'], POP['sigma_plx'], POP['Cpop'], POP['mu_prior'])
    assert np.max(np.abs(r_off - rbo) / np.sqrt(np.diag(C_r_off))) < 1e-6
    s._sib_groups = sib_on
    _assert_shrinkage(s, r_on, r_off, C_r_off)


def test_rotation_on_matches_brute_force_and_shrinks():
    s = _problem(5, n_chip=2)
    s._sib_groups = _couple(s, True)
    rot = np.random.default_rng(6).normal(0, 0.05, (s.n_stars, 2)); r0, mu0 = _r0(s), np.array([0.1, -0.2])
    out = _run_rot(RPR, s, r0, mu0, rot)
    r_on, mu_on, C_sh = out[0], out[1], out[4]
    rb, mub = _brute(s, 'rot', POP['sigma_pm'], POP['plx_pop'], POP['sigma_plx'], POP['Cpop'], POP['mu_prior'], rot)
    nR = len(r_on); sd = np.sqrt(np.diag(C_sh)[:nR]); sdm = np.sqrt(np.diag(C_sh)[nR:])
    assert np.max(np.abs(r_on - rb) / sd) < 1e-6 and np.max(np.abs(mu_on - mub) / sdm) < 1e-6
    sib_on = s._sib_groups; s._sib_groups = []
    o_off = _run_rot(RPR, s, r0, mu0, rot); r_off = o_off[0]
    s._sib_groups = sib_on
    _assert_shrinkage(s, r_on, r_off, o_off[4][:nR, :nR])
    # fix_r: r is not solved, so the prior does not enter (as in run_pop_fit): identical to off
    a = _run_rot(RPR, s, r0, mu0, rot, fix_r=True); s._sib_groups = []
    _eq(a, _run_rot(RPR, s, r0, mu0, rot, fix_r=True)); s._sib_groups = sib_on


def _assert_shrinkage(s, r_on, r_off, C_off):
    """Siblings share their true r: with the coupling their estimates collapse toward the visit mean (pointing, rotation)
    and their errors drop; the visit-mean estimate moves by less than its own (off) posterior uncertainty x 3 (the
    sibling scatter is far smaller than the common visit error, which the Gaia frame sets)."""
    nr = s.N_R; idx = {n: k for k, n in enumerate(s.image_names)}
    for grp in s.groups:
        E = {}
        for tag, r in (('on', r_on), ('off', r_off)):
            E[tag] = np.array([r[idx[n] * nr:(idx[n] + 1) * nr] - s.r_true[n] for n in grp])
        th0 = np.deg2rad(s.images[grp[0]]['orig_rot_deg'])
        comps = ((lambda e: e[:, 4], {4: 1.0}), (lambda e: e[:, 5], {5: 1.0}),
                 (lambda e: e[:, 1] * np.cos(th0) - e[:, 0] * np.sin(th0), {1: np.cos(th0), 0: -np.sin(th0)}))
        for comp, wts in comps:
            on, off = comp(E['on']), comp(E['off'])
            assert np.std(on) < 0.3 * np.std(off), (np.std(on), np.std(off))       # sibling scatter shrinks
            v = np.zeros(C_off.shape[0])
            for n in grp:
                for q, wq in wts.items():
                    v[idx[n] * nr + q] += wq / len(grp)
            assert abs(np.mean(on) - np.mean(off)) < 3 * np.sqrt(v @ C_off @ v)  # the visit mean within its uncertainty
        assert np.sqrt(np.mean(E['on'][:, 4:6] ** 2)) < np.sqrt(np.mean(E['off'][:, 4:6] ** 2))


# ── 3. on, with the CTE gamma block: system = off system + exactly the dense solver's sibling H / rhs ────────────────────
def test_cte_on_equals_off_plus_dense_sibling_terms():
    s = _problem(8, n_chip=2, cte=True)
    sib = _couple(s, True)
    r0, mu0 = _r0(s), np.array([0.1, -0.2])
    s._sib_groups = []
    off = _run_cte(RAC, s, r0, mu0)
    s._sib_groups = sib
    on = _run_cte(RAC, s, r0, mu0)
    nr = s.N_R; R = nr * len(s.image_names)
    C_off, C_on = off[4], on[4]
    d_off = np.r_[off[0] - r0, off[2], off[3] - mu0]; d_on = np.r_[on[0] - r0, on[2], on[3] - mu0]
    assert np.any(off[2] != 0)                                  # the CTE block is live in this test
    H = np.zeros((R, R)); s._sib_add_H(H, nr); g = np.zeros(R); s._sib_add_rhs(g, r0, nr)
    # (Lambda_off + E H E^T)^-1 (rhs_off + E g)  with  Lambda_off^-1 = C_off  ->  M^-1 (d_off + C_off E g),  M = I + C_off E H E^T
    M = np.eye(len(d_off)); M[:, :R] += C_off[:, :R] @ H
    d_pred = np.linalg.solve(M, d_off + C_off[:, :R] @ g)
    C_pred = np.linalg.solve(M, C_off)
    sd = np.sqrt(np.diag(C_on))
    assert np.max(np.abs(d_on - d_pred) / sd) < 1e-6
    assert np.max(np.abs(C_on - C_pred) / np.outer(sd, sd)) < 1e-6


# ── 4. CTE v2 frozen-frame response ───────────────────────────────────────────────────────────────────────────────────
def _newton(mod, s, per, nf, ngrp):
    o = mod._NewtonCTE.__new__(mod._NewtonCTE)
    o.s, o.per, o.nr, o.nf, o.ngrp, o.ngam = s, per, s.N_R, nf, ngrp, ngrp * 2 * nf
    o.r_base = np.concatenate([s._img_data[n]['r_prior'] for n in s.image_names])
    return o


def _per(s, nf=3, ngrp=2, seed=11, skip=(), no_rows=()):
    rng = np.random.default_rng(seed); per = {}
    for n in s.image_names:
        if n in skip:
            continue
        d = s._img_data[n]; m = d['n']
        shift = np.zeros(m, bool) if n in no_rows else rng.random(m) < 0.9
        per[n] = dict(W=np.linalg.inv(d['Cs']), shift=shift, Jg=np.tile(np.eye(2), (m, 1, 1)) + 1e-3 * rng.standard_normal((m, 2, 2)),
                      F=rng.standard_normal((m, nf)), mask=np.ones((m, nf)), gi=rng.integers(0, ngrp, m))
    return per


def test_cte_v2_frame_response_off_bitwise_and_on_joint():
    old = _load_old('bp3m/pipeline/cte_popfit_v2.py', 'cv2')
    s = _problem(9, n_chip=2)
    lone_partner = s.groups[1][3]                              # a sibling with no CTE geometry: fixed in the frame
    no_rows = s.groups[0][2]                                   # a sibling with no gamma rows: moves only through its siblings
    per = _per(s, skip=(lone_partner,), no_rows=(no_rows,))
    s._sib_groups = []
    B_new = _newton(CV2, s, per, 3, 2)._frame_response()
    B_old = _newton(old, s, per, 3, 2)._frame_response()
    _eq(B_new, B_old)
    assert not B_new[no_rows].any()
    # on: [blockdiag(H_j) + H_sib] B = Q restricted to the moving images (fixed partner -> its diagonal L only)
    s._sib_groups = _couple(s, True)
    B_on = _newton(CV2, s, per, 3, 2)._frame_response()
    nr = s.N_R; names = s.image_names; mov = [n for n in names if n in per]
    Hf = np.zeros((nr * len(names), nr * len(names))); s._sib_add_H(Hf, nr)
    rows = np.concatenate([np.arange(names.index(n) * nr, (names.index(n) + 1) * nr) for n in mov])
    Hm = Hf[np.ix_(rows, rows)]; Qm = np.zeros((len(rows), 2 * 3 * 2))
    for k, n in enumerate(mov):
        d = s._img_data[n]; X, W = d['X_mat'], per[n]['W']
        Hj = np.einsum('nia,nij,njb->ab', X, W, X) + d['C_r_prior_inv']
        Hm[k * nr:(k + 1) * nr, k * nr:(k + 1) * nr] += Hj
        Qm[k * nr:(k + 1) * nr] = Hj @ B_new[n]                # Q_j = H_j B_j(off)
    Bref = np.linalg.solve(Hm, Qm)
    for k, n in enumerate(mov):
        ref = Bref[k * nr:(k + 1) * nr]
        assert np.allclose(B_on[n], ref, rtol=1e-8, atol=1e-10 * np.abs(Bref).max()), n
    assert B_on[no_rows].any()                                 # moved through its siblings
    lone = s.groups[0][0].replace('jabc01', 'jabc03')
    assert np.array_equal(B_on[lone], B_new[lone])             # an image without siblings is unchanged
    assert lone_partner not in B_on


# ── 5. default-on / opt-out resolution ─────────────────────────────────────────────────────────────────────────────────
def test_resolve_sibling_default_and_opt_out():
    with tempfile.TemporaryDirectory() as tmp:
        try:
            HP.set_model(None)
            assert HP.resolve_sibling(None) is False and not HP.sibling_on()           # no model: unchanged (off)
            try:
                HP.resolve_sibling(True); raise AssertionError('explicit on without a model must fail')
            except ValueError:
                pass
            HP.set_model(_write_model(tmp, {'ACS/WFC': SIB, 'WFC3/UVIS': SIB}))
            assert HP.resolve_sibling(None) is True and HP.sibling_on()                # default ON with sibling widths
            assert os.environ.get(HP.SIB_ENV) == '1'
            assert HP.resolve_sibling(True) is True
            assert HP.resolve_sibling(False) is False and not HP.sibling_on()          # explicit opt-out (warns)
            os.remove(os.path.join(tmp, 'prior.json'))
            HP.set_model(_write_model(tmp, {'ACS/WFC': None, 'WFC3/UVIS': None}))       # model without sibling widths
            assert HP.resolve_sibling(None) is False and not HP.sibling_on()
            try:
                HP.resolve_sibling(True); raise AssertionError('explicit on with a model lacking sibling widths must fail')
            except ValueError:
                pass
            os.remove(os.path.join(tmp, 'prior.json'))
            HP.set_model(_write_model(tmp, {'ACS/WFC': SIB, 'WFC3/UVIS': None}))        # partial: on, UVIS lacks widths
            assert HP.resolve_sibling(None) is True
            assert HP.sibling_widths('ACS', 'WFC')['sigma_pointing_mas'] == SIB['sigma_pointing_mas']
            assert HP.sibling_widths('WFC3', 'IR') is None                              # not calibrated at all: no coupling
            try:
                HP.sibling_widths('WFC3', 'UVIS'); raise AssertionError('calibrated detector without sibling widths must fail')
            except ValueError:
                pass
        finally:
            HP.set_sibling(False); HP.set_model(None)


def test_bp3m_run_flags():
    import bp3m_run
    argv = sys.argv
    try:
        out = {}
        for tag, extra in (('default', []), ('on', ['--hst_sibling_prior']), ('off', ['--no_hst_sibling_prior'])):
            sys.argv = ['bp3m', '--name', 'X'] + extra
            out[tag] = bp3m_run._parse_args().hst_sibling_prior
        assert out == {'default': None, 'on': True, 'off': False}, out
        sys.argv = ['bp3m', '--name', 'X', '--hst_sibling_prior', '--no_hst_sibling_prior']
        try:
            bp3m_run._parse_args(); raise AssertionError('both flags must be refused')
        except SystemExit:
            pass
    finally:
        sys.argv = argv


# ── 6. prior-only marginals of the hierarchical form (11-28, audit finding H11) ───────────────────────────────────────
SIB_REAL = dict(sigma_rot_deg=5.17e-4, sigma_scale=1.89e-6, sigma_skew=1.53e-6, sigma_pointing_mas=1.62,
                sigma_chip_px=[0.0034, 0.0081], max_gap_min=40.0)          # ~ the v13c ACS/WFC calibration


def _visit(n, n_chip=2, pt=50.0):
    from bp3m.solver import _make_image_prior
    s = _Fake(); s.N_CHIP = n_chip; s.N_R = 6 + n_chip; s.poly_order = 1
    names = [f'jabc01a{k}q' for k in range(n)] + ['jabc09a0q']
    metas = [dict(dec0=0.0, orig_rot_deg=30.0 + 1e-4 * k, initial_scale_ratio=1.0 + 1e-6 * k, hst_time_mjd=MJD0 + k * 4.0 / 1440,
                  instrument='ACS', detector='WFC', filter='F606W', sigma_rot_deg=0.03, sigma_scale=2e-5, sigma_skew=1e-5,
                  sigma_pointing=pt, sigma_chip_px=0.08) for k in range(n + 1)]
    s.image_names = names; s.images = dict(zip(names, metas)); s._img_data = {}
    for nm, m in zip(names, metas):
        rp, P = _make_image_prior(m, n_chip=n_chip); s._img_data[nm] = dict(r_prior=rp, C_r_prior_inv=P)
    return s


def _build(s, sib):
    with tempfile.TemporaryDirectory() as tmp:
        HP.set_model(_write_model(tmp, {'ACS/WFC': sib}))
        try:
            HP.set_sibling(True); s._build_sibling_couplings()
        finally:
            HP.set_sibling(False); HP.set_model(None)


def test_prior_only_marginals_hierarchical():
    for n in (2, 8):
        s = _visit(n); _build(s, SIB_REAL); nr = s.N_R; N = len(s.image_names)
        assert [list(g[0]) for g in s._sib_groups] == [list(range(n))]          # the other visit's exposure stays single
        H = np.zeros((N * nr, N * nr))
        for j, nm in enumerate(s.image_names):
            H[j*nr:(j+1)*nr, j*nr:(j+1)*nr] += s._img_data[nm]['C_r_prior_inv']
        s._sib_add_H(H, nr)
        dd = 1 / np.sqrt(np.diag(H)); C = dd[:, None] * np.linalg.inv(dd[:, None] * H * dd[None, :]) * dd[None, :]
        for j, nm in enumerate(s.image_names):                                 # every image: exactly its own prior N(c, tau^2)
            T = np.linalg.inv(s._img_data[nm]['C_r_prior_inv']); Cj = C[j*nr:(j+1)*nr, j*nr:(j+1)*nr]
            sc = np.sqrt(np.outer(np.diag(T), np.diag(T)))
            assert np.allclose(Cj / sc, T / sc, atol=1e-8), nm
        # visit mean of each coupled parameter: tau^2 - sigma_sib^2 + sigma_sib^2 / n
        K = _K(s); s2 = s._sibling_param_var(SIB_REAL)
        V = np.zeros((len(K), N * nr))
        for j in range(n):
            V[:, j * nr + K] += np.linalg.inv(s._sibling_param_map(s.images[s.image_names[j]])) / n
        var_mean = np.diag(V @ C @ V.T)
        G0 = s._sibling_param_map(s.images[s.image_names[0]])
        tau2 = np.diag(np.linalg.inv(G0) @ np.linalg.inv(s._img_data[s.image_names[0]]['C_r_prior_inv'][np.ix_(K, K)]) @ np.linalg.inv(G0).T)
        want = tau2 - s2 + s2 / n
        assert np.allclose(var_mean, want, rtol=1e-5), (var_mean / want)
        # the 11-27 form gave ~tau^2 / n: the fix widens the visit mean by ~sqrt(n) when sigma_sib << tau
        assert np.all(var_mean > 0.9 * tau2)


def test_sibling_width_not_below_prior_raises():
    s = _visit(3, pt=1.0)                                 # per-image pointing prior 1 mas < sibling 1.62 mas
    try:
        _build(s, SIB_REAL); raise AssertionError('sigma_sib >= tau must raise')
    except ValueError as e:
        assert 'pointing_x' in str(e), e


# ── 7. the dense / sparse v1 solves and the pop-fit solve with the same prior agree with the brute-force solve ───────────
def _prep_v1(s):
    import pandas as pd
    ns = s.n_stars
    s.n_images = len(s.image_names); s.n_ed = 0; s.ED_K = 0; s.ed_groups = []; s._ed_gidx = {}; s._ed_enabled = False
    s.exclude_2p_from_alignment = False; s.gaia_2p = np.zeros(ns, bool); s.gaia_5p = np.ones(ns, bool); s.gaia_6p = np.zeros(ns, bool)
    s.gaia_g = np.full(ns, 18.0); s.gaia_cat = pd.DataFrame({'Gaia_id': np.arange(ns) + 10})
    s.star_id_to_idx = {i + 10: i for i in range(ns)}; s.gaia_n_hst_used = np.ones(ns, int)
    s._gaia_epoch_contrib = None; s._chip_pairs = []; s._chip_pair_couplings = {}
    return s


def test_dense_sparse_popfit_on_match_brute_force():
    from bp3m.solver_sparse import BP3MSolverSparse
    from bp3m.pipeline.run_pop_fit import _joint_solve_pop
    for on in (True, False):
        s = _prep_v1(_problem(12, n_chip=2)); s._sib_groups = _couple(s, True) if on else []
        r0, mu0 = _r0(s), np.array([0.1, -0.2])
        rb, _ = _brute(s, 'v1', POP['sigma_pm'], POP['plx_pop'], POP['sigma_plx'], POP['Cpop'], POP['mu_prior'])
        r_d, C_d = BP3MSolver._solve_one_pass(s, r0)[:2]
        sd = np.sqrt(np.diag(C_d))
        assert np.max(np.abs(r_d - rb) / sd) < 1e-6, ('dense', on, np.max(np.abs(r_d - rb) / sd))
        r_s = BP3MSolverSparse._solve_one_pass(s, r0)[0]
        assert np.max(np.abs(r_s - rb) / sd) < 1e-6, ('sparse', on, np.max(np.abs(r_s - rb) / sd))
        o = _joint_solve_pop(s, s.image_names, np.arange(s.n_stars), mu0, POP['sigma_pm'], POP['plx_pop'], POP['sigma_plx'],
                             POP['Cpop'], POP['mu_prior'], r0)
        rbp, mbp = _brute(s, 'rot', POP['sigma_pm'], POP['plx_pop'], POP['sigma_plx'], POP['Cpop'], POP['mu_prior'])
        nR = len(r0); sdp = np.sqrt(np.diag(o[2])[:nR]); sdm = np.sqrt(np.diag(o[2])[nR:nR + 2])
        assert np.max(np.abs(o[0] - rbp) / sdp) < 1e-6 and np.max(np.abs(o[1] - mbp) / sdm) < 1e-6, ('pop', on)
