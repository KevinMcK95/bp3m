"""Unit tests + synthetic gate for jsolve_v5 (option A' per-exposure latent).  Run: python -m pytest -q test_jsolve_v5.py
 1. Design: block layout, per-exposure prior, rows = M h in the right columns, camera_dpix excludes 'lat'.
 2. Exact marginalisation: solve() with the 'lat' block == dense GLS with Cov = blockdiag(W^-1) + sigma^2 (M h)(M h)^T (latent integrated out).
 3. Synthetic gate (Monte Carlo): inject eta_e ~ N(0, sigma^2) with loading h(m); recover sigma from the posterior; pulls of the exposure
    affine translation ~ N(0, 1) with the latent, inflated without it."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jsolve_v5 as J

FILT = ['F146']


def h_of(m):
    h = np.tanh((m - 20.5) / 1.2); return h


def synth(rng, n_exp=6, n_sca=3, n_key=120, sig_lat=0.012, sig_n=0.01, sig_g=0.3, pmiss=0.1):
    """rows: every key observed in every exposure (minus random misses); detector px noise sig_n; M = 110 mas/px x small per-SCA rotation."""
    rows = []
    kx = rng.uniform(-800, 800, n_key); ky = rng.uniform(-800, 800, n_key); km = rng.uniform(16.5, 24, n_key); ks = rng.integers(0, n_sca, n_key)
    for e in range(n_exp):
        for k in range(n_key):
            if rng.random() < pmiss: continue
            rows.append((k, e, ks[k], kx[k] + rng.normal(0, 30), ky[k] + rng.normal(0, 30), km[k]))
    A = np.array(rows); order = np.argsort(A[:, 0], kind='stable'); A = A[order]
    kidx = A[:, 0].astype(int); ie = A[:, 1].astype(int); sca = A[:, 2].astype(int); n = len(A)
    rot = {s: rng.normal(0, 0.01) for s in range(n_sca)}
    M = np.array([110.0 * np.array([[np.cos(rot[s]), -np.sin(rot[s])], [np.sin(rot[s]), np.cos(rot[s])]]) for s in sca])
    D = dict(ie=ie, sca=sca, fi=np.zeros(n, int), fx=A[:, 3], fy=A[:, 4], x=np.full(n, 2044.0), y=np.full(n, 2044.0), phx=np.zeros(n), phy=np.zeros(n),
             mag=A[:, 5], col=np.full(n, np.nan), is_e1=np.zeros(n, bool), M=M, hlat=h_of(A[:, 5]))
    Jt = np.zeros((n, 2, 5)); Jt[:, 0, 0] = 1; Jt[:, 1, 1] = 1
    Pk = np.zeros((n_key, 5, 5)); Pk[:, 0, 0] = Pk[:, 1, 1] = 1 / sig_g ** 2; Pk[:, 2, 2] = Pk[:, 3, 3] = Pk[:, 4, 4] = 1e10
    Vpx = np.full((n, 2), sig_n ** 2)
    return D, kidx, Jt, Pk, Vpx, n_key


def cov_r(M, vp):
    return np.einsum('nij,nj,nkj->nik', M, vp, M)


def test_design_layout_and_prior():
    rng = np.random.default_rng(1); D, kidx, Jt, Pk, Vpx, nk = synth(rng, n_exp=4)
    cfg = dict(terms=['aff', 'lat'], lat_sigma_px=[0.01, 0.02, 0.0, 0.03])
    des = J.Design(cfg, 4, 3, FILT, False)
    assert dict((b, n) for b, _, n in des.blocks) == {'aff': 24, 'lat': 8}
    w = des.prior(); s0, _ = des.off['lat']
    assert np.allclose(w[s0:s0 + 2], 1 / 0.01 ** 2) and np.allclose(w[s0 + 6:s0 + 8], 1 / 0.03 ** 2) and np.all(w[s0 + 4:s0 + 6] == J.BIG)
    X = des.rows(J.take(D, np.arange(5))).toarray()
    for i in range(5):
        e = D['ie'][i]
        for ax in (0, 1):
            col = X[2 * i:2 * i + 2, s0 + 2 * e + ax]
            assert np.allclose(col, D['M'][i][:, ax] * D['hlat'][i])
    with np.testing.assert_raises(ValueError):
        J.Design(dict(terms=['aff', 'lat'], lat_sigma_px=[0.01]), 4, 3, FILT, False).prior()
    # camera_dpix ignores lat (and needs no hlat)
    out = J.camera_dpix(dict(terms=['aff', 'lat'], filters=FILT, lat_sigma_px=[0.01]), {'lat': [1.0, 1.0]}, [10.0], [10.0], [0], [0], [0.0], [0.0], [20.0], [np.nan], [False])
    assert np.allclose(out, 0.0)


def test_exact_marginalisation():
    rng = np.random.default_rng(2); D, kidx, Jt, Pk, Vpx, nk = synth(rng, n_exp=3, n_key=25, pmiss=0.2)
    n = len(kidx); sig = [0.012, 0.02, 0.008]
    W = np.linalg.inv(cov_r(D['M'], Vpx)); r = rng.normal(0, 2.0, (n, 2))
    cfg = dict(terms=['aff', 'lat'], lat_sigma_px=sig); des = J.Design(cfg, 3, 3, FILT, False)
    wp = des.prior(); wp[des.off['aff'][0]:des.off['aff'][0] + 18] = 1e-6
    sol = J.solve(dict(D=D, design=des), r, W, Jt, kidx, Pk, wp, np.ones(n, bool), chunk_rows=40)
    # dense GLS with the latent integrated out: params = aff (18) + key deltas (5 nk)
    da = J.Design(dict(terms=['aff']), 3, 3, FILT, False); Xa = da.rows(D).toarray()
    Xk = np.zeros((2 * n, 5 * nk))
    for i in range(n): Xk[2 * i:2 * i + 2, 5 * kidx[i]:5 * kidx[i] + 5] = Jt[i]
    X = np.c_[Xa, Xk]
    C = np.zeros((2 * n, 2 * n))
    for i in range(n): C[2 * i:2 * i + 2, 2 * i:2 * i + 2] = np.linalg.inv(W[i])
    L = np.zeros((2 * n, 6))
    for i in range(n):
        for ax in (0, 1): L[2 * i:2 * i + 2, 2 * D['ie'][i] + ax] = D['M'][i][:, ax] * D['hlat'][i]
    C += L @ np.diag(np.repeat(np.square(sig), 2)) @ L.T
    Pr = np.zeros((X.shape[1], X.shape[1])); Pr[:18, :18] = np.eye(18) * 1e-6
    for k in range(nk): Pr[18 + 5 * k:23 + 5 * k, 18 + 5 * k:23 + 5 * k] = Pk[k]
    Ci = np.linalg.inv(C); N = X.T @ Ci @ X + Pr; th = np.linalg.solve(N, X.T @ Ci @ r.ravel()); Cv = np.linalg.inv(N)
    a0 = des.off['aff'][0]
    assert np.allclose(sol['theta'][a0:a0 + 18], th[:18], rtol=1e-6, atol=1e-8)
    assert np.allclose(sol['cov'][a0:a0 + 18, a0:a0 + 18], Cv[:18, :18], rtol=1e-6, atol=1e-12)


def run_gate(nrep=40, sig_lat=0.012, seed=5):
    rng = np.random.default_rng(seed); pulls = {'lat': [], 'nolat': []}; s2 = []
    for rep in range(nrep):
        D, kidx, Jt, Pk, Vpx, nk = synth(rng, n_exp=8, n_key=150, sig_lat=sig_lat)
        n = len(kidx); ne = 8
        aff = rng.normal(0, 5.0, (ne, 6)); eta = rng.normal(0, sig_lat, (ne, 2)); dk = rng.normal(0, 0.3, (nk, 2))
        da = J.Design(dict(terms=['aff']), ne, 3, FILT, False); Xa = da.rows(D).toarray()
        y = (Xa @ aff.ravel()).reshape(n, 2) + np.einsum('nij,nj->ni', D['M'], eta[D['ie']] * D['hlat'][:, None]) + dk[kidx] \
            + np.einsum('nij,nj->ni', D['M'], rng.normal(0, 1, (n, 2)) * np.sqrt(Vpx))
        W = np.linalg.inv(cov_r(D['M'], Vpx))
        for nm, terms in (('lat', ['aff', 'lat']), ('nolat', ['aff'])):
            des = J.Design(dict(terms=terms, lat_sigma_px=[sig_lat] * ne), ne, 3, FILT, False); wp = des.prior()
            wp[des.off['aff'][0]:des.off['aff'][0] + 6 * ne] = 1e-8
            sol = J.solve(dict(D=D, design=des), y, W, Jt, kidx, Pk, wp, np.ones(n, bool), chunk_rows=400)
            a0 = des.off['aff'][0]; th = sol['theta'][a0:a0 + 6 * ne].reshape(ne, 6); sd = np.sqrt(np.diag(sol['cov'])[a0:a0 + 6 * ne]).reshape(ne, 6)
            pulls[nm].append(((th - aff) / sd)[:, [0, 3]].ravel())             # translation terms
            if nm == 'lat':
                l0 = des.off['lat'][0]; et = sol['theta'][l0:l0 + 2 * ne]; ev = np.diag(sol['cov'])[l0:l0 + 2 * ne]
                s2.append(np.mean(et ** 2 + ev))                                    # E[eta^2 | data] -> sigma^2 under the true prior
    return {k: np.concatenate(v) for k, v in pulls.items()}, float(np.sqrt(np.mean(s2)))


def test_synthetic_gate():
    pulls, srec = run_gate()
    pl, pn = pulls['lat'], pulls['nolat']
    print(f'pulls with latent: mu {pl.mean():.3f} sd {pl.std():.3f}; without: mu {pn.mean():.3f} sd {pn.std():.3f}; sigma recovered {srec:.4f} (true 0.012)')
    assert abs(pl.mean()) < 0.15 and 0.85 < pl.std() < 1.15
    assert pn.std() > 1.3
    assert abs(srec / 0.012 - 1) < 0.15


if __name__ == '__main__':
    p, s = run_gate()
    for k, v in p.items(): print(k, 'pull mu %.3f sd %.3f n %d' % (v.mean(), v.std(), len(v)))
    print('sigma recovered', s)
