"""jsolve_v5 (12-13, option A' approved by the user): jsolve_v3 + block 'lat' = per-exposure 2-D latent shift in DETECTOR px, common to all
SCAs of the exposure, loading h_i = D['hlat'] (per-row, from the j36a loading model; enters the sky row as M_i h_i), Gaussian prior
N(0, sigma_e^2 I) with sigma_e = cfg['lat_sigma_px'][e] (per exposure, from set x filter).  For this linear-Gaussian model, solving
jointly with the prior is EXACTLY the marginalisation of the latent: theta's posterior mean and covariance (inverse normal matrix, Schur
complement over lat) equal those of the likelihood with Cov_e = diag(V) + sigma_e^2 (M h)(M h)^T integrated over eta.  The latent is not
part of the camera (camera_dpix excludes it, like aff).  jsolve_v3 text:
jsolve (calib_joint_1209): the JOINT Roman WFI camera solver -- library.  Port of the Euclid d4k joint likelihood
(ground_xycal/dev_euclid/euclid_calib4m_d4k.py solve(): per-key 5-d delta eliminated by Schur complement, Gaia keys with the d4k 5x5
prior + field-mode remainder R and the shared field-mode coefficients z ~ N(0, I); Roman-only keys = free 2-d position) restructured
to run in CHUNKS OF KEYS (rows sorted by key; every key inside one chunk), so the dense normal matrix is accumulated without holding
the full sparse design.  Algebra per chunk identical to euclid_calib4m.solve (U_c = [BB_c, -Q_c] blocks for the modes).

Row model (mas, exposure tangent T_e):  r_i = t_i - A0_e(b_i) = X_i theta + Jt_i delta_k + e_i,
  b_i = baseline focal-plane (fx, fy) [arcsec]; A0_e = the exposure's match affine; t_i = Gaia (propagated d4k, own epoch) or the
  Roman-only key's reference position, both projected on T_e; Jt_i = d t_i / d(5 params) (Gaia: projection Jacobian x 5D Jacobian;
  Roman-only: projection Jacobian on the 2 position dims, other dims pinned).
Camera terms are in DETECTOR PIXELS and enter through M_i = Lin(A0_e) @ Jpix_sca (mas / px).
Blocks (names; the caller picks a subset):
  aff     per exposure 6p (1, u, v) x (xi, eta), u, v = (fx, fy) / U0
  aff2    per exposure quadratic (u^2, uv, v^2) x 2                                         [ladder]
  scaoff  per exposure x SCA offset x 2                                                     [ladder]
  scalin  per exposure x SCA linear (dx, dy about the SCA centre) x 2                       [ladder]
  cam     static per SCA tensor cubic B-spline in (x, y) -> (dx, dy) px, SHARED by filters
  fdel    per SCA x filter (filter != REF_FILT) Legendre total degree <= FDEG -> (dx, dy) px
  ph      per filter pixel phase sin / cos(2 pi h phase), h = 1..NH, phase x -> dx, phase y -> dy
  magb    per SCA x filter x axis BRIGHT-END SHIFT b(m) = sum_k c_k (p_k - m)_+  (hinges at magb_knots, all <= pivot; zero for m >= pivot,
          no constant); ROMAN-ONLY ROWS in the fit (dither-crossing stars constrain it); zero-sum over SCAs per filter x axis x hinge (gauge:
          a focal-plane-common b(m) moves every detection of a star equally and is absorbed by its key)
  mag     per SCA x filter hat basis in Roman mag (anchored 0 at M0) -> (dx, dy); ROMAN-ONLY ROWS ONLY (Gaia rows carry 0)
  col     per filter hat basis in native Roman colour (anchored 0 at C0) -> (dx, dy); rows without a colour carry 0
  coll    [v3] per SCA x filter x axis LINEAR colour term (c - C0) -> (dx, dy) px, c clipped to [col_lo, col_hi]; rows without colour
          carry 0 (kept, never dropped); fitted on ALL rows (Gaia rows anchor the per-SCA chromatic shift); zero-sum over SCAs per
          filter x axis (gauge: a focal-plane-common chromatic shift is degenerate with Gaia's own chromaticity / the key positions)
  colg    [v3] per SCA x filter x axis colour x within-SCA gradient (c - C0) * (u, v) -> (dx, dy) px; same rows / clipping as coll
  mag_pin_filters [v3 cfg] filters whose 'mag' columns are pinned to 0 (prior BIG): the mag(u,v) term dropped for those filters
  e1      M13 epoch-1 reference-file delta (BAM 0009 group): per SCA (1, u, v) -> (dx, dy) px
"""
import time, numpy as np, pandas as pd, scipy.sparse as sp

U0 = 1000.0
BIG = 1e10
NPIX = 4088.0


def bspline_basis(t, nint):
    """cubic B-spline basis on [0, 1] with nint uniform intervals: (n, nint + 3)."""
    k = 3; kn = np.r_[np.zeros(k), np.linspace(0, 1, nint + 1), np.ones(k)]
    t = np.clip(t, 0, 1 - 1e-12); nb = len(kn) - k - 1
    B = np.zeros((len(t), len(kn) - 1))
    for i in range(len(kn) - 1):
        B[:, i] = (t >= kn[i]) & (t < kn[i + 1])
    for d in range(1, k + 1):
        Bn = np.zeros((len(t), len(kn) - 1 - d))
        for i in range(len(kn) - 1 - d):
            a = kn[i + d] - kn[i]; b = kn[i + d + 1] - kn[i + 1]
            if a > 0: Bn[:, i] += (t - kn[i]) / a * B[:, i]
            if b > 0: Bn[:, i] += (kn[i + d + 1] - t) / b * B[:, i + 1]
        B = Bn
    return B[:, :nb]


def hat_basis(c, knots):
    K = len(knots); H = np.zeros((len(c), K)); c = np.clip(c, knots[0], knots[-1])
    for k in range(K):
        if k > 0:
            s = (c >= knots[k - 1]) & (c <= knots[k]); H[s, k] = (c[s] - knots[k - 1]) / (knots[k] - knots[k - 1])
        if k < K - 1:
            s = (c >= knots[k]) & (c <= knots[k + 1]); H[s, k] = np.maximum(H[s, k], (knots[k + 1] - c[s]) / (knots[k + 1] - knots[k]))
    return H


def legendre2d(u, v, deg):
    P = [np.ones_like(u), u, 1.5 * u * u - 0.5, 2.5 * u ** 3 - 1.5 * u]
    Q = [np.ones_like(v), v, 1.5 * v * v - 0.5, 2.5 * v ** 3 - 1.5 * v]
    return np.stack([P[i] * Q[j] for i in range(deg + 1) for j in range(deg + 1 - i)], 1)


class Design:
    """column layout + row design for a chosen set of blocks; cfg: dict of options; lev: dict of level arrays (exposure index ...)."""

    def __init__(self, cfg, n_exp, n_sca, filters, has_e1):
        self.cfg = cfg; self.blocks = []; self.filters = list(filters); self.nf = len(filters)
        self.fidx = {f: i for i, f in enumerate(filters)}
        T = cfg['terms']; NB = cfg.get('cam_nint', 4) + 3; self.NB = NB
        nfd = len(legendre2d(np.zeros(1), np.zeros(1), cfg.get('fdeg', 2))[0])
        self.nfd = nfd; self.NH = cfg.get('nh', 2)
        self.mk = np.asarray(cfg.get('mag_knots', [16, 18, 20, 22, 24])); self.m0 = cfg.get('m0', 20.0)
        self.bk = np.asarray(cfg.get('magb_knots', [20.0, 18.0]), float)
        self.ck = np.asarray(cfg.get('col_knots', [-0.5, 0, 0.5, 1.0])); self.c0 = cfg.get('c0', 0.0)
        sizes = dict(aff=6 * n_exp, aff2=6 * n_exp, lat=2 * n_exp, scaoff=2 * n_exp * n_sca, scalin=4 * n_exp * n_sca, cam=2 * n_sca * NB * NB,
                     fdel=2 * n_sca * self.nf * nfd, ph=4 * self.NH * self.nf, mag=4 * n_sca * self.nf * len(self.mk), magb=2 * n_sca * self.nf * len(self.bk),
                     col=4 * n_sca * self.nf * len(self.ck), coll=2 * n_sca * self.nf, colg=4 * n_sca * self.nf, e1=6 * n_sca if has_e1 else 0)
        self.clo, self.chi = cfg.get('col_lo', -9.0), cfg.get('col_hi', 9.0)
        s = 0
        for b in ['aff', 'aff2', 'lat', 'scaoff', 'scalin', 'cam', 'fdel', 'ph', 'mag', 'magb', 'col', 'coll', 'colg', 'e1']:
            if b in T and sizes[b]:
                self.blocks.append((b, s, sizes[b])); s += sizes[b]
        self.P = s; self.n_exp = n_exp; self.n_sca = n_sca
        self.off = {b: (s0, n) for b, s0, n in self.blocks}

    def prior(self):
        sig = dict(aff=1e6, aff2=1e4, scaoff=50.0, scalin=50.0, cam=5.0, fdel=2.0, ph=0.5, mag=0.05, magb=0.02, col=0.05, coll=0.03, colg=0.03, e1=0.1)   # px (magb: px per mag); e1 = residual on the reference-file e1
        sig.update(self.cfg.get('prior_sigma', {}))                    # per-block overrides (recorded in cfg)
        w = np.zeros(self.P)
        for b, s0, n in self.blocks:
            if b == 'lat': continue
            w[s0:s0 + n] = 1.0 / sig[b] ** 2
        if 'lat' in self.off:                                          # v5: per-exposure prior sigma (px); sigma 0 -> pinned (no latent)
            s0, n = self.off['lat']; ls = np.asarray(self.cfg['lat_sigma_px'], float)
            if len(ls) != self.n_exp: raise ValueError(f'lat_sigma_px has {len(ls)} entries, {self.n_exp} exposures')
            w[s0:s0 + n] = np.repeat(np.where(ls > 0, 1.0 / np.maximum(ls, 1e-12) ** 2, BIG), 2)
        if 'fdel' in self.off and self.cfg.get('ref_filt'):           # REF filter delta pinned (gauge: shared map = REF filter)
            s0, n = self.off['fdel']; fi = self.fidx.get(self.cfg['ref_filt'])
            if fi is not None:
                for sca in range(self.n_sca):
                    for ax in (0, 1):
                        a = s0 + ((sca * self.nf + fi) * 2 + ax) * self.nfd; w[a:a + self.nfd] = BIG
        if 'mag' in self.off and self.cfg.get('mag_pin_filters'):    # v3: mag(u,v) dropped for these filters (columns pinned to 0)
            s0, _ = self.off['mag']; K = len(self.mk)
            for f in self.cfg['mag_pin_filters']:
                fi = self.fidx[f]
                for sca in range(self.n_sca):
                    a = s0 + ((sca * self.nf + fi) * 2) * K * 2; w[a:a + 4 * K] = BIG
        return w

    def rows(self, D):
        """sparse (2n x P) design for the rows of dict-of-arrays D."""
        n = len(D['ie']); R, C, V = [], [], []
        def put(col, sky2):
            col = np.broadcast_to(col, (n,))
            for a in (0, 1):
                R.append(2 * np.arange(n) + a); C.append(col); V.append(sky2[:, a])
        o = self.off; ie, sca, fi = D['ie'], D['sca'], D['fi']
        u, v = D['fx'] / U0, D['fy'] / U0
        M = D['M']                                    # (n, 2, 2) mas per px
        if 'aff' in o:
            s0 = o['aff'][0]
            for k in (0, 1):
                for j, f in enumerate((np.ones(n), u, v)):
                    sky = np.zeros((n, 2)); sky[:, k] = f; put(s0 + ie * 6 + k * 3 + j, sky)
        if 'aff2' in o:
            s0 = o['aff2'][0]
            for k in (0, 1):
                for j, f in enumerate((u * u, u * v, v * v)):
                    sky = np.zeros((n, 2)); sky[:, k] = f * 1e3; put(s0 + ie * 6 + k * 3 + j, sky)
        if 'lat' in o:                                 # v5: per-exposure latent shift in detector px with loading h (rows without 'hlat': 0)
            s0 = o['lat'][0]; hl = np.asarray(D['hlat'], float) if 'hlat' in D else np.zeros(n)
            for ax in (0, 1):
                put(s0 + ie * 2 + ax, M[:, :, ax] * hl[:, None])
        xs, ys = D['x'] / NPIX, D['y'] / NPIX
        xu, yu = 2 * xs - 1, 2 * ys - 1
        if 'scaoff' in o:
            s0 = o['scaoff'][0]
            for k in (0, 1):
                sky = np.zeros((n, 2)); sky[:, k] = 1.0; put(s0 + (ie * self.n_sca + sca) * 2 + k, sky)
        if 'scalin' in o:
            s0 = o['scalin'][0]
            for k in (0, 1):
                for j, f in enumerate((xu, yu)):
                    sky = np.zeros((n, 2)); sky[:, k] = f * 100.0; put(s0 + ((ie * self.n_sca + sca) * 2 + k) * 2 + j, sky)
        if 'cam' in o:
            s0 = o['cam'][0]; NB = self.NB; nint = NB - 3
            Bx, By = bspline_basis(xs, nint), bspline_basis(ys, nint)
            for ax in (0, 1):
                for i in range(NB):
                    for j in range(NB):
                        put(s0 + ((sca * 2 + ax) * NB + i) * NB + j, M[:, :, ax] * (Bx[:, i] * By[:, j])[:, None])
        if 'fdel' in o:
            s0 = o['fdel'][0]; L = legendre2d(xu, yu, self.cfg.get('fdeg', 2))
            for ax in (0, 1):
                for j in range(self.nfd):
                    put(s0 + ((sca * self.nf + fi) * 2 + ax) * self.nfd + j, M[:, :, ax] * L[:, j][:, None])
        if 'ph' in o:
            s0 = o['ph'][0]; NH = self.NH
            for pa, ph in ((0, D['phx']), (1, D['phy'])):
                for j, f in enumerate([g(2 * np.pi * h * ph) for h in range(1, NH + 1) for g in (np.sin, np.cos)]):
                    put(s0 + (fi * 2 + pa) * 2 * NH + j, M[:, :, pa] * f[:, None])
        if 'mag' in o:
            s0 = o['mag'][0]; K = len(self.mk)
            H = hat_basis(D['mag'], self.mk) - hat_basis(np.array([self.m0]), self.mk)
            if 'mag_on' in D:                              # FIT only: rows whose mag columns are switched off (Gaia rows) so that the
                H[~D['mag_on']] = 0.0                      # term is constrained by Roman-internal matches only; the MODEL (predict /
                                                           # camera_dpix, no 'mag_on') evaluates it identically on every detection
            # magnitude x within-SCA gradient (u, v): a per-SCA x filter CONSTANT offset vs magnitude is common to all exposures of a
            # star and is exactly absorbed by the Roman-only key positions (stars stay on their SCA), so it is not in the model (gauge 0)
            for ax in (0, 1):
                for k in range(K):
                    for j, f in enumerate((xu, yu)):
                        put(s0 + (((sca * self.nf + fi) * 2 + ax) * K + k) * 2 + j, M[:, :, ax] * (H[:, k] * f)[:, None])
        if 'magb' in o:
            s0 = o['magb'][0]; K = len(self.bk)
            H = np.clip(self.bk[None, :] - D['mag'][:, None], 0.0, None)          # hinges (p_k - m)_+, 0 at m >= max knot (the pivot)
            if 'mag_on' in D:
                H[~D['mag_on']] = 0.0                      # FIT: Roman-internal matches only; MODEL: every detection, identically
            for ax in (0, 1):
                for k in range(K):
                    put(s0 + ((sca * self.nf + fi) * 2 + ax) * K + k, M[:, :, ax] * H[:, k][:, None])
        if 'col' in o:
            s0 = o['col'][0]; K = len(self.ck); c = D['col']; nc = ~np.isfinite(c)
            H = hat_basis(np.nan_to_num(c, nan=self.c0), self.ck) - hat_basis(np.array([self.c0]), self.ck); H[nc] = 0.0
            for ax in (0, 1):                              # colour x within-SCA gradient, same reasoning as the magnitude term
                for k in range(K):
                    for j, f in enumerate((xu, yu)):
                        put(s0 + (((sca * self.nf + fi) * 2 + ax) * K + k) * 2 + j, M[:, :, ax] * (H[:, k] * f)[:, None])
        if 'coll' in o or 'colg' in o:
            cc = D['col']; dc = np.where(np.isfinite(cc), np.clip(np.nan_to_num(cc, nan=self.c0), self.clo, self.chi) - self.c0, 0.0)
            for ax in (0, 1):
                if 'coll' in o:
                    put(o['coll'][0] + (sca * self.nf + fi) * 2 + ax, M[:, :, ax] * dc[:, None])
                if 'colg' in o:
                    for j, f in enumerate((xu, yu)):
                        put(o['colg'][0] + ((sca * self.nf + fi) * 2 + ax) * 2 + j, M[:, :, ax] * (dc * f)[:, None])
        if 'e1' in o:
            s0 = o['e1'][0]; e1 = D['is_e1'].astype(float)
            for ax in (0, 1):
                for j, f in enumerate((np.ones(n), xu, yu)):
                    put(s0 + (sca * 2 + ax) * 3 + j, M[:, :, ax] * (f * e1)[:, None])
        if not R:
            return sp.csr_matrix((2 * n, self.P))
        return sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(2 * n, self.P))


def camera_dpix(cfg, theta_blocks, x, y, sca, fi, phx, phy, mag, col, is_e1):
    """THE camera correction in detector pixels (dx, dy) for any detection: the camera blocks of Design.rows evaluated with M = identity
    (so the fit design X = M @ basis and this function are the same code).  theta_blocks: {block name: theta slice} from the product JSON.
    Exposure-level blocks are not part of the camera.  Corrected pixel = (x + dx, y + dy) -> baseline focal plane."""
    n = len(x); c = dict(cfg); c['terms'] = [b for b in cfg['terms'] if b in theta_blocks and b not in ('aff', 'aff2', 'lat', 'scaoff', 'scalin')]
    des = Design(c, 1, 18, cfg['filters'], 'e1' in c['terms'])
    th = np.zeros(des.P)
    for b, s0, nb in des.blocks:
        tb = np.asarray(theta_blocks[b], float)
        if len(tb) != nb: raise ValueError(f'block {b}: {len(tb)} != {nb}')
        th[s0:s0 + nb] = tb
    D = dict(ie=np.zeros(n, int), sca=np.asarray(sca), fi=np.asarray(fi), x=np.asarray(x, float), y=np.asarray(y, float), phx=np.asarray(phx, float),
             phy=np.asarray(phy, float), fx=np.zeros(n), fy=np.zeros(n), mag=np.asarray(mag, float), col=np.asarray(col, float),
             is_e1=np.asarray(is_e1, bool), M=np.broadcast_to(np.eye(2), (n, 2, 2)).copy())
    return predict(des, D, th)


def gauge_prior(des, grid, w=1e6):
    """Gauge fix for camera blocks against the per-exposure affine 'aff': any focal-plane-wide 6p pattern of the shared map (REF filter),
    of each filter delta, or of the e1 delta is exactly degenerate with aff.  Returns a (P x P) penalty  w * sum_g C_g^T C_g  where C_g
    (6 x P) maps theta to the least-squares focal-plane-wide 6p of the block's pattern on 'grid' (telescope-supplied dict-of-arrays
    as for Design.rows: grid points on every detector, fx, fy, M = sky Jacobian).  Telescope-agnostic."""
    P = des.P; Q = np.zeros((P, P)); n = len(grid['x'])
    A = np.zeros((2 * n, 6)); fx, fy = grid['fx'] / U0, grid['fy'] / U0
    A[0::2, 0] = 1; A[0::2, 1] = fx; A[0::2, 2] = fy; A[1::2, 3] = 1; A[1::2, 4] = fx; A[1::2, 5] = fy
    Pi = np.linalg.pinv(A)
    def add(Dg, cols, sub=None):
        X = des.rows(Dg).toarray()[:, cols]
        if sub is not None: X = X - des.rows(sub).toarray()[:, cols]
        C = Pi @ X; Q[np.ix_(cols, cols)] += w * C.T @ C
    base = dict(grid, ie=np.zeros(n, int), is_e1=np.zeros(n, bool), mag=np.full(n, des.cfg.get('m0', 19.0)), col=np.full(n, np.nan))
    if 'cam' in des.off:
        s0, nb = des.off['cam']; add(dict(base, fi=np.full(n, des.fidx[des.cfg['ref_filt']])), np.arange(s0, s0 + nb))
    if 'fdel' in des.off:
        s0, nb = des.off['fdel']
        for f, i in des.fidx.items():
            if f != des.cfg['ref_filt']: add(dict(base, fi=np.full(n, i)), np.arange(s0, s0 + nb))
    if 'magb' in des.off:                                  # zero-sum over detectors per filter x axis x hinge (unconstrained common mode)
        s0, nb = des.off['magb']; K = len(des.bk)
        for fi in range(des.nf):
            for ax in (0, 1):
                for k in range(K):
                    c = np.array([s0 + ((sca * des.nf + fi) * 2 + ax) * K + k for sca in range(des.n_sca)])
                    Q[np.ix_(c, c)] += w * np.ones((len(c), len(c))) / len(c) ** 2
    if 'coll' in des.off:                                  # v3: zero-sum over detectors per filter x axis (focal-plane-common chromatic shift)
        s0, nb = des.off['coll']
        for fi in range(des.nf):
            for ax in (0, 1):
                c = np.array([s0 + (sca * des.nf + fi) * 2 + ax for sca in range(des.n_sca)])
                Q[np.ix_(c, c)] += w * np.ones((len(c), len(c))) / len(c) ** 2
    if 'e1' in des.off:
        s0, nb = des.off['e1']; b1 = dict(base, fi=np.full(n, des.fidx[des.cfg['ref_filt']]))
        add(dict(b1, is_e1=np.ones(n, bool)), np.arange(s0, s0 + nb))
    return Q


def bdiag(M):
    m = len(M); i = np.arange(m)
    r = np.c_[2 * i, 2 * i, 2 * i + 1, 2 * i + 1].ravel(); c = np.c_[2 * i, 2 * i + 1, 2 * i, 2 * i + 1].ravel()
    return sp.csr_matrix((M.reshape(m, 4).ravel(), (r, c)), shape=(2 * m, 2 * m))


def take(D, ii):
    return {k: (v[ii] if isinstance(v, np.ndarray) and v.shape[:1] == (len(D['ie']),) else v) for k, v in D.items()}


def solve(Dsg, r, W, Jt, kidx, Pk, wprior, use, KZ=0, gkey_fn=None, chunk_rows=200000, log=print, fixed_pred=None):
    """Chunked Schur solve.  Rows must be SORTED by kidx.  Pk: (nK, 5, 5) per-key prior precision.  gkey_fn(keys) -> (len, 5, KZ) loadings
    (zeros for non-Gaia keys) or None.  Returns theta (P), Cov (P x P), z, Cz, and a function to compute per-row delta contributions."""
    Dg = Dsg['D']; des = Dsg['design']; P = des.P; Pt = P + KZ
    N = np.zeros((Pt, Pt)); bvec = np.zeros(Pt)
    N[:P, :P] += (wprior if np.ndim(wprior) == 2 else np.diag(wprior)); N[P:, P:] += np.eye(KZ)   # 2-d: prior incl. gauge penalty
    idx_all = np.where(use)[0]
    # chunk boundaries at key changes
    ks = kidx[idx_all]; starts = [0]
    while starts[-1] < len(idx_all):
        e = min(starts[-1] + chunk_rows, len(idx_all))
        while e < len(idx_all) and ks[e] == ks[e - 1]: e += 1
        starts.append(e)
    def chunk_blocks(idx):
        m = len(idx); Xu = des.rows(take(Dg, idx)); Wu = W[idx]; Ju = Jt[idx]
        uk, si = np.unique(kidx[idx], return_inverse=True); nK = len(uk)
        JW = np.einsum('nai,nab->nib', Ju, Wu)
        Dk = np.zeros((nK, 5, 5)); np.add.at(Dk, si, np.einsum('nib,nbj->nij', JW, Ju)); Dk += Pk[uk]
        bk = np.zeros((nK, 5)); np.add.at(bk, si, np.einsum('nib,nb->ni', JW, r[idx]))
        Xe, Xo = Xu[0::2], Xu[1::2]
        Z = sp.csr_matrix((np.ones(m), (si, np.arange(m))), shape=(nK, m))
        Bs = [(Z @ (sp.diags(JW[:, a, 0]) @ Xe + sp.diags(JW[:, a, 1]) @ Xo)).tocsr() for a in range(5)]
        Dinv = np.linalg.inv(Dk)
        PG = []                                             # per field: (gi, off, W, Pk W) -- keys belong to one field
        if KZ:
            for gi, off, Wf in gkey_fn(uk):
                PG.append((gi, off, Wf, np.einsum('kab,kbj->kaj', Pk[uk[gi]], Wf)))
        return Xu, uk, si, Bs, Dinv, bk, PG
    bounds = list(zip(starts[:-1], starts[1:]))         # streamed: the second pass recomputes the chunk blocks (no per-chunk storage)
    for c0, c1 in bounds:
        idx = idx_all[c0:c1]; m = len(idx)
        Xu, uk, si, Bs, Dinv, bk, PG = chunk_blocks(idx)
        ru = r[idx].ravel(); Wb = bdiag(W[idx]); WX = (Wb @ Xu).tocsr(); Wr = (Wb @ ru).reshape(m, 2)
        L = np.linalg.cholesky(Dinv)
        BB = [sum(sp.diags(L[:, a, c]) @ Bs[a] for a in range(5)).tocsr() for c in range(5)]
        N[:P, :P] += (Xu.T @ WX).toarray()
        for c in range(5): N[:P, :P] -= (BB[c].T @ BB[c]).toarray()
        t1 = np.einsum('kac,ka->kc', L, bk)
        bvec[:P] += Xu.T @ Wr.ravel() - sum(BB[c].T @ t1[:, c] for c in range(5))
        for gi, off, Wf, PGf in PG:
            sl = slice(P + off, P + off + Wf.shape[2])
            Q = np.einsum('kac,kaj->kcj', L[gi], PGf)
            N[sl, sl] += Wf.reshape(-1, Wf.shape[2]).T @ PGf.reshape(-1, Wf.shape[2])
            for c in range(5):
                BQ = BB[c][gi].T @ Q[:, c, :]; N[:P, sl] += BQ; N[sl, :P] += BQ.T; N[sl, sl] -= Q[:, c, :].T @ Q[:, c, :]
                bvec[sl] += Q[:, c, :].T @ t1[gi, c]
        del Xu, Bs, BB, WX, Wb
    Cov = np.linalg.inv(N); th = Cov @ bvec
    # per-key deltas and per-row model / residual pieces
    nrow = len(r); dl = np.full((nrow, 2), np.nan); lev = np.full(nrow, np.nan)
    for c0, c1 in bounds:
        idx = idx_all[c0:c1]; _, uk, si, Bs, Dinv, bk, PG = chunk_blocks(idx)
        Bth = np.stack([Bs[a] @ th[:P] for a in range(5)], 1)
        for gi, off, Wf, PGf in PG:
            Bth[gi] -= np.einsum('kaj,j->ka', PGf, th[P + off:P + off + Wf.shape[2]])
        delta = np.einsum('kij,kj->ki', Dinv, bk - Bth)
        dl[idx] = np.einsum('nij,nj->ni', Jt[idx], delta[si])
        lev[idx] = np.einsum('nai,nij,nbj,nab->n', Jt[idx], Dinv[si], Jt[idx], W[idx])
    return dict(theta=th[:P], cov=Cov[:P, :P], z=th[P:], cz=Cov[P:, P:], dl=dl, lev=lev)


def predict(des, D, th, chunk=500000):
    n = len(D['ie']); out = np.zeros((n, 2))
    for s in range(0, n, chunk):
        ii = np.arange(s, min(s + chunk, n)); out[ii] = (des.rows(take(D, ii)) @ th).reshape(-1, 2)
    return out


def delta_for_rows(r, W, Jt, kidx, Pk, rows):
    """per-key delta from fixed residuals (no camera refit), for rows (used for held-out evaluation of keys)."""
    uk, si = np.unique(kidx[rows], return_inverse=True)
    JW = np.einsum('nai,nab->nib', Jt[rows], W[rows])
    Dk = np.zeros((len(uk), 5, 5)); np.add.at(Dk, si, np.einsum('nib,nbj->nij', JW, Jt[rows])); Dk += Pk[uk]
    bk = np.zeros((len(uk), 5)); np.add.at(bk, si, np.einsum('nib,nb->ni', JW, r[rows]))
    Dinv = np.linalg.inv(Dk); d = np.einsum('kij,kj->ki', Dinv, bk)
    return np.einsum('nij,nj->ni', Jt[rows], d[si]), np.einsum('nai,nij,nbj,nab->n', Jt[rows], Dinv[si], Jt[rows], W[rows])
