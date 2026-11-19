"""GD-1 joint astrometric solve, stage A arms (2026-10-30; design gd1/JOINT_SOLVE_DESIGN.md).  Environment bp3m-test; the solver
(bp3m.ground.joint) is imported from the code snapshot in $JOINT_CODE (job script copies it) so a running job never sees edits.

Arms (input gd1/joint/<TAG>/ from joint_prep.py):
  A0   two-step reproduction: frames fixed at the v2 per-frame calibration, v2 covariances (C_meas + floor_qa^2 + fitvar_qa), no Gaia
       in any star fit, parallax fixed at 0 (= build_full_v2 MegaCam-only PMs).
  A1   joint: Delta cubic per CCD-exposure + Delta DCR per exposure; C = C_meas + f_k^2 (f_k re-estimated from the joint residuals,
       leverage-corrected; start = qa floor); Gaia DR3 5p prior on fit-half calibrators (catalogue covariance); parallax free with
       prior N(0, PLX_SIG^2) for non-Gaia stars; frames constrained by ACTIVE stars (point-like: |spread| < SPREAD_MAX, >= 2 detections).
  A1np as A1 with parallax fixed at 0 (isolates the parallax nuisance).
  B0 / B1  as A0 / A1 + SDSS DR17 single-epoch r detections (joint_prep_sdss.py): two-step = calibrated SDSS positions with their
       calib_sdss covariance (incl. the field fit's prediction variance) = build_full_v2 (v2p); joint = per-field Delta quadratic +
       per-run Delta colour slopes, C = (a sig_c)^2 + f^2 (calib_sdss error model; no floor refit for SDSS).
  C1 / C1s (11-02)  = B1r3 / B1r3s + PS1 DR2 point-source epochs (joint_prep_ps1.py: per-image Delta quadratic, per-exposure Delta
       colour slopes, nested night / season / object random effects from calib_ps1_full/season_model.json).
  B1r3 / B1r3s (11-02)  as B1 with the Gaia prior = the kernel-v3 real3 corrected table (joint_gaia_r3.py: L21, 6p conditioning,
       qso_sys, star zp, real3 noise_cov PM/plx block with all-source n10, k_pos(G) + c_pos positions; full 5x5) on the SAME calibrator set
       (fitstar & fit_half), entered as a coupled measurement m_c = theta_c + G_c z + e_c (bp3m.ground.joint coupling).  B1r3: + the
       real3 field modes (gaia_r3/<TAG>_gaia_field_modes_v3real3.npz): m -= M, C_pm/plx += R, G = W, z ~ N(0, I) one global block (the
       correlated Gaia term enters ONCE, shared); B1r3s: no field term (per-star part only; the correlated term is omitted, not inflated).
       Both: vetted QSO anchors among the calibrators (anchors_v3real3 is_qso_anchor, inside v3_domain; none in the modes' conditioning:
       checked against qso_excluded) get the bp3m physical prior mu = secular aberration +- 0.35 uas/yr, plx = 0 +- 1 uas (as
       run_alignment), on top of their Gaia measurement.  Held-out stars never get any prior.
Outputs include the (mu, plx) covariance so a PM conditional on any assumed parallax is exact: mu | plx0 = mu + C_mu,plx / C_plx,plx
(plx0 - plx), C = C_mu,mu - C_mu,plx C_plx,mu / C_plx,plx (the parallax prior drops out of the conditional).
Rounds (A1): solve -> clip (chi2_2 > 28.7, stars with >= 3 detections spanning >= 0.5 yr; recomputed from the current solution each
round) -> floors -> solve, N_ROUNDS times; then K_SAMP perturb-and-solve frame samples -> frame part of every star's covariance.
Star parameters theta = (x0, y0, mu_x, mu_y, plx, dc) at t = 2016.0, (x0, y0) mas relative to the seed position.
Output gd1/joint/<TAG>/<ARM>/: stars.parquet, frames.npz, blocks.parquet (floors), run.json.
Usage: joint_run.py <TAG> <ARM> [K_SAMP]"""
import os, sys, json, time, importlib.util, numpy as np, pandas as pd
from pathlib import Path

TAG, ARM = sys.argv[1], sys.argv[2]
K_SAMP = int(sys.argv[3]) if len(sys.argv) > 3 else 64
_here = Path(__file__).resolve().parent                         # gd1/scripts holds a coverage.py that shadows the package numba imports
sys.path = [q for q in sys.path if q and Path(q).resolve() != _here]
code = os.environ.get('JOINT_CODE')
if code:
    spec = importlib.util.spec_from_file_location('joint', Path(code) / 'joint.py'); J = importlib.util.module_from_spec(spec)
    sys.modules['joint'] = J; spec.loader.exec_module(J)                       # registered: numba's cache unpickles by module name
else:
    from bp3m.ground import joint as J
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; D = G / 'joint' / TAG; OUT = D / ARM; OUT.mkdir(parents=True, exist_ok=True)
MAS = 3.6e6
SIG_CUBIC, SIG_DCR_RIDGE, SIG_D2 = 50.0, 50.0, 3.0
PLX_SIG, MU_SIG = 1.0, 1000.0
SPREAD_MAX, CHI2_CLIP, N_ROUNDS = 0.005, 28.7, 3
P = 6
BATCH = int(os.environ.get('JOINT_BATCH', 16))                  # frame samples per PCG batch (memory ~ batch)
log = lambda *a: print(time.strftime('%F %T'), *a, flush=True)


def load(sdss, ps1=False):
    """MegaCam detections (+ SDSS when sdss, + PS1 when ps1), merged and sorted by star; global block ids: sep = [MegaCam CCD-exposures |
    SDSS fields | PS1 images], full = [MegaCam exposures | SDSS runs | PS1 exposures].  is_sdss marks every external (non-MegaCam)
    detection (no floor refit, quadratic sep basis); is_ps1 the PS1 ones; grp / lam = PS1 nested random effects (-1 / 0 elsewhere)."""
    z = np.load(D / 'dets.npz'); d = {k: z[k] for k in z.files}
    S = pd.read_parquet(D / 'stars.parquet'); E = pd.read_parquet(D / 'exposures.parquet'); B = pd.read_parquet(D / 'blocks.parquet')
    nb, ne, ns = len(B), len(E), len(S)
    star = np.repeat(np.arange(ns), np.diff(d['ptr'])); d.pop('ptr')
    n0 = len(star)
    d['is_sdss'] = np.zeros(n0, bool); d['is_ps1'] = np.zeros(n0, bool); d['sb'] = d['blk'].astype(np.int64); d['fb_e'] = d['e'].astype(np.int64)
    d['grp'] = np.full((n0, 3), -1, np.int64); d['lam'] = np.zeros((n0, 3, 2))
    nf = nr = ni = nx = 0; parts = [(d, star)]
    if sdss:
        z = np.load(D / 'dets_sdss.npz'); q = {k: z[k] for k in z.files}; n1 = len(q['y'])
        nf = len(pd.read_parquet(D / 'sdss_fields.parquet')); nr = len(pd.read_parquet(D / 'sdss_runs.parquet'))
        q['is_sdss'] = np.ones(n1, bool); q['is_ps1'] = np.zeros(n1, bool); q['sb'] = nb + q['blk'].astype(np.int64); q['fb_e'] = ne + q['e'].astype(np.int64)
        q['blk'] = np.full(n1, -1, np.int32); q['e'] = np.full(n1, -1, np.int32)
        q['grp'] = np.full((n1, 3), -1, np.int64); q['lam'] = np.zeros((n1, 3, 2)); parts.append((q, q.pop('star')))
    if ps1:
        z = np.load(D / 'dets_ps1.npz'); q = {k: z[k] for k in z.files if k != 'filt'}; n1 = len(q['y'])
        ni = len(pd.read_parquet(D / 'ps1_images.parquet')); nx = len(pd.read_parquet(D / 'ps1_frames.parquet'))
        q['is_sdss'] = np.ones(n1, bool); q['is_ps1'] = np.ones(n1, bool)
        q['sb'] = nb + nf + q['blk'].astype(np.int64); q['fb_e'] = ne + nr + q['e'].astype(np.int64)
        q['blk'] = np.full(n1, -1, np.int32); q['e'] = np.full(n1, -1, np.int32); parts.append((q, q.pop('star')))
    if len(parts) > 1:
        allstar = np.concatenate([p_[1] for p_ in parts]); o = np.argsort(allstar, kind='stable')
        d = {k: np.concatenate([p_[0][k] for p_ in parts])[o] for k in d if k != 'star'}
        star = allstar
    d['ptr'] = np.r_[0, np.cumsum(np.bincount(star, minlength=ns))]
    d['fb'] = nb + nf + ni + d.pop('fb_e')                                     # full blocks follow all sep blocks
    return d, S, E, B, (nf, nr, ni, nx)


def dcr_prior(E):
    """Per exposure: precision and mean for Delta (7 free knots + perpendicular slope): second-difference penalty on the TOTAL spline
    b0 + Delta (sigma SIG_D2 per knot, as calib_frame_v2.fit_colour) + ridge SIG_DCR_RIDGE."""
    sys.path.append(str(G / 'scripts')); import calib_frame_v2 as C2
    KN, I0 = C2.KN, C2.I0; nk = len(KN)
    D2 = np.zeros((nk - 2, nk))
    for i in range(nk - 2):
        h1, h2 = KN[i + 1] - KN[i], KN[i + 2] - KN[i + 1]; D2[i, i:i + 3] = [1 / h1, -(1 / h1 + 1 / h2), 1 / h2]
    D2f = np.delete(D2, I0, axis=1) / SIG_D2
    m = nk                                                       # 7 free knots + kp
    Pk = np.zeros((m, m)); Pk[:nk - 1, :nk - 1] = D2f.T @ D2f; Pk += np.eye(m) / SIG_DCR_RIDGE ** 2
    b0 = E[[f'dcr_b{i}' for i in range(nk)]].to_numpy()
    lin = np.zeros((len(E), m)); lin[:, :nk - 1] = -(D2f.T @ (D2 / SIG_D2 @ b0.T)).T   # RHS term  -D2f^T D2 b0 / sig^2
    mean = np.linalg.solve(Pk, lin.T).T
    return np.broadcast_to(Pk, (len(E), m, m)).copy(), mean


def build(d, S, E, B, arm, ext):
    nf, nr, ni, nx = ext
    n, ns = len(d['y']), len(S)
    joint = arm not in ('A0', 'B0'); use_plx = arm in ('A1', 'B1') or arm.startswith(('B1r3', 'A1r3', 'C1'))
    A = np.zeros((n, 2, P)); A[:, 0, 0] = 1; A[:, 1, 1] = 1; A[:, 0, 2] = d['tau']; A[:, 1, 3] = d['tau']
    if use_plx:
        A[:, 0, 4] = d['plx'][:, 0]; A[:, 1, 4] = d['plx'][:, 1]
    A[:, 0, 5] = d['j'][:, 0]; A[:, 1, 5] = d['j'][:, 1]
    sig_c = S.dcr_colour_err.to_numpy(float)
    Ps = np.zeros((ns, P, P)); ms = np.zeros((ns, P))
    Ps[:, 0, 0] = Ps[:, 1, 1] = 1e-10; Ps[:, 2, 2] = Ps[:, 3, 3] = 1 / MU_SIG ** 2; Ps[:, 4, 4] = 1 / PLX_SIG ** 2; Ps[:, 5, 5] = 1 / sig_c ** 2
    gp = (S.g_fitstar & S.g_fit_half).to_numpy() if joint else np.zeros(ns, bool)
    if gp.any():
        g = S[gp]
        sig = np.c_[g.g_ra_error, g.g_dec_error, g.g_pmra_error, g.g_pmdec_error, g.g_parallax_error]
        names = ['ra', 'dec', 'pmra', 'pmdec', 'parallax']; R = np.tile(np.eye(5), (len(g), 1, 1))
        for a in range(5):
            for b in range(a + 1, 5):
                c = f'g_{names[a]}_{names[b]}_corr'
                c = c if c in g else f'g_{names[b]}_{names[a]}_corr'
                R[:, a, b] = R[:, b, a] = g[c].to_numpy(float)
        Cg = R * sig[:, :, None] * sig[:, None, :]
        Pg = np.linalg.inv(Cg)
        if not use_plx:                                           # parallax fixed at 0: the Gaia prior marginalised over parallax
            Pg = np.linalg.inv(Cg[:, :4, :4]); Pg = np.concatenate([np.concatenate([Pg, np.zeros((len(g), 4, 1))], 2), np.zeros((len(g), 1, 5))], 1)
            Pg[:, 4, 4] = 1 / PLX_SIG ** 2
        Ps[gp, :5, :5] = Pg
        ms[gp, :5] = np.c_[g.g_x0, g.g_y0, g.g_pmra, g.g_pmdec, g.g_parallax if use_plx else np.zeros(len(g))]
    nb = len(B); ne = len(E)
    r3 = gaia_r3(S, gp, arm) if arm.startswith(('B1r3', 'A1r3', 'C1')) else None
    nz = 0 if r3 is None or r3['G'] is None else r3['G'].shape[2]
    sz = np.r_[np.full(nb, 20), np.full(nf, 12), np.full(ni, 12), np.full(ne, 8), np.full(nr, 4), np.full(nx, 4),
               np.full(1 if nz else 0, nz)].astype(np.int64)
    off = np.r_[0, np.cumsum(sz)[:-1]]
    kind = np.r_[np.zeros(nb + nf + ni), np.ones(ne + nr + nx + (1 if nz else 0))]
    Pf = J.BlockDiag(off, sz)
    Pf.set_blocks(20, np.tile(np.eye(20) / SIG_CUBIC ** 2, (nb, 1, 1)))
    for b in range(nb, nb + nf + ni): Pf.set_block(b, np.eye(12) / SIG_CUBIC ** 2)                    # SDSS fields, PS1 images
    for b in range(nb + nf + ni + ne, nb + nf + ni + ne + nr + nx): Pf.set_block(b, np.eye(4) / SIG_DCR_RIDGE ** 2)   # runs / PS1 exposures
    eb = np.arange(nb + nf + ni, nb + nf + ni + ne)                        # DCR blocks (set by index: K_z may equal another size)
    Pk, mk = dcr_prior(E)
    for q, b in enumerate(eb): Pf.set_block(b, Pk[q])
    mf = np.zeros(int(sz.sum())); mf[(off[eb, None] + np.arange(8)[None, :]).ravel()] = mk.ravel()
    coupling = None
    if r3 is not None:
        cs = np.where(gp)[0]
        Ps[cs, :5, :5] = np.diag([1e-10, 1e-10, 1 / MU_SIG ** 2, 1 / MU_SIG ** 2, 1e-10]); ms[cs, :5] = 0.0     # Gaia moves to the coupling
        q = r3['qso']                                                       # physical prior of the vetted QSO anchors (bp3m run_alignment)
        Ps[q, 2, 2] += 1 / 3.5e-4 ** 2; Ps[q, 3, 3] += 1 / 3.5e-4 ** 2; Ps[q, 4, 4] += 1 / 1e-3 ** 2
        ms[q, 2], ms[q, 3] = r3['ab'][:, 0], r3['ab'][:, 1]                 # Ps diagonal on (mu, plx): ms enters as Ps ms
        Pc = np.zeros((len(cs), P, P)); Pc[:, :5, :5] = np.linalg.inv(r3['C']); Pc[:, 5, 5] = 1e-12     # dc not measured by Gaia (1e-12: PD for the noise draws)
        mc = np.zeros((len(cs), P)); mc[:, :5] = r3['m']
        if nz:
            zb = len(sz) - 1; Pf.set_block(zb, np.eye(nz))
            coupling = dict(star=cs, P=Pc, m=mc, G=r3['G'], rows=np.array([2, 3, 4]), block=zb)
        else:
            coupling = dict(star=cs, P=Pc, m=mc, G=np.zeros((len(cs), 3, 0)), rows=np.array([2, 3, 4]), block=-1)
    u, v = d['u'].astype(float), d['v'].astype(float)
    Bs = -np.stack([np.ones_like(u), u, v, u * u, u * v, v * v, u ** 3, u * u * v, u * v * v, v ** 3], 1)
    Bs[d['is_sdss'], 6:] = 0.0                                            # SDSS fields: quadratic
    floor2 = B.floor_qa2.to_numpy(float).copy()
    if coupling is not None and coupling['block'] < 0:                    # B1r3s: per-star real3 prior only -> plain star prior
        cs_ = coupling['star']; rhs_ = np.einsum('cij,cj->ci', Ps[cs_], ms[cs_]) + np.einsum('cij,cj->ci', coupling['P'], coupling['m'])
        Ps[cs_] += coupling['P']; ms[cs_] = np.linalg.solve(Ps[cs_], rhs_[:, :, None])[:, :, 0]
        coupling = None
    re = dict(re_grp=d['grp'], re_lam=d['lam']) if (ni and joint) else {}
    prob = J.JointProblem(d['ptr'], A, d['y'], cov_of(d, floor2, joint), d['sb'], Bs, d['fb'], d['D'].astype(float),
                          off, sz, kind, Ps, ms, Pf, mf, act=active_of(S, joint), log=log, coupling=coupling, **re)
    prob.r3_info = None if r3 is None else r3['info']
    return prob, gp, prob.act.copy(), floor2


def gaia_r3(S, gp, arm):
    """real3 corrected Gaia values / 5x5 covariance for the calibrators gp (order of np.where(gp)), field-mode M / R / W (B1r3), QSO
    anchors (index into stars) and their aberration PM.  Hard errors on any missing row (no fallback)."""
    from bp3m.pipeline.secular_aberration import secular_aberration_pm
    R3 = D / 'gaia_r3'; T = pd.read_csv(R3 / 'corrected_bp3m' / f'{TAG}_field_gaia_gaiacorr_v3real3.csv', dtype={'source_id': 'int64'})
    meta = json.loads((R3 / 'corrected_bp3m' / f'{TAG}_field_gaia_gaiacorr_v3real3.csv.json').read_text())
    if meta['model'] != 'v3real3' or meta['kernel'] != 'real3': raise SystemExit('gaia_r3: not a v3real3 table')
    T = T.set_index('source_id'); ids = S.gaia_id.to_numpy(np.int64)[gp]
    if not np.isin(ids, T.index).all(): raise SystemExit('gaia_r3: calibrators missing from the real3 table')
    t = T.loc[ids]
    if (t.value_source == 'none').any() or t.pmra.isna().any(): raise SystemExit('gaia_r3: calibrator without a 5p/6p model row')
    names = ['ra', 'dec', 'pmra', 'pmdec', 'parallax']; sig = t[[f'{c}_error' for c in names]].to_numpy(float)
    Rm = np.tile(np.eye(5), (len(t), 1, 1))
    for a in range(5):
        for b in range(a + 1, 5):
            c = f'{names[a]}_{names[b]}_corr'; c = c if c in t else f'{names[b]}_{names[a]}_corr'
            Rm[:, a, b] = Rm[:, b, a] = t[c].to_numpy(float)
    C = Rm * sig[:, :, None] * sig[:, None, :]
    g = S[gp]; cosd = np.cos(np.radians(g.dec_seed.to_numpy()))
    m = np.c_[(t.ra.to_numpy() - g.ra_seed.to_numpy()) * cosd * MAS, (t.dec.to_numpy() - g.dec_seed.to_numpy()) * MAS,
              t.pmra.to_numpy(), t.pmdec.to_numpy(), t.parallax.to_numpy()]
    info = dict(table=meta['source_csv'], sha256_table_source=meta['sha256_source_csv'], n10=meta['n10_convention'], counts=meta['counts'])
    Gm = None
    A = pd.read_csv(R3 / 'corrected_bp3m' / f'{TAG}_qso_anchors_v3real3.csv', dtype={'source_id': 'int64'})
    anc = set(A.source_id[A.is_qso_anchor.astype(bool)]) & set(T.index[T.v3_domain.astype(bool)])
    qa = np.isin(ids, list(anc))
    if arm in ('B1r3', 'A1r3', 'C1'):              # C1 = B1r3 + PS1 (C1s: no field modes)
        z = np.load(R3 / f'{TAG}_gaia_field_modes_v3real3.npz', allow_pickle=False)
        if str(z['model']) != 'v3real3': raise SystemExit('gaia_r3: modes not v3real3')
        pos = pd.Series(np.arange(len(z['source_id'])), index=z['source_id'].astype(np.int64))
        if not np.isin(ids, pos.index).all(): raise SystemExit('gaia_r3: calibrators missing from the mode file')
        k = pos.loc[ids].to_numpy()
        m[:, 2:5] -= z['M'][k]; C[:, 2:5, 2:5] += z['R'][k]; Gm = np.ascontiguousarray(z['W'][k])
        bad = set(ids[qa]) - set(z['qso_excluded'].astype(np.int64))
        if bad: raise SystemExit(f'gaia_r3: {len(bad)} QSO anchors are in the mode conditioning (would count twice)')
        info.update(modes=json.loads(str(z['meta'])), K=int(Gm.shape[2]))
    if not (np.linalg.eigvalsh(C).min(1) > 0).all(): raise SystemExit('gaia_r3: non-PD calibrator covariance')
    ab = np.column_stack(secular_aberration_pm(g.ra_seed.to_numpy()[qa], g.dec_seed.to_numpy()[qa])) / 1e3 if qa.any() else np.zeros((0, 2))
    info.update(n_cal=int(gp.sum()), n_qso_anchor=int(qa.sum()))
    log(f'gaia_r3 ({arm}): {gp.sum()} calibrators from {meta["source_csv"]} (v3real3), QSO anchors {int(qa.sum())}, modes K '
        f'{0 if Gm is None else Gm.shape[2]}')
    return dict(C=C, m=m, G=Gm, qso=np.where(gp)[0][qa], ab=ab, info=info)


def cov_of(d, floor2, joint):
    """Two-step: the calibrated covariances (MegaCam C_meas + qa floor + fitvar; SDSS incl. var_pred).  Joint: C_meas + MegaCam block floor."""
    n = len(d['y'])
    if not joint:
        return d['cm'] + np.c_[d['fl2'] + d['fv2'], d['fl2'] + d['fv2'], np.zeros(n)]
    f = np.where(d['is_sdss'], 0.0, floor2[np.clip(d['blk'], 0, None)])
    return d['cm'] + np.c_[f, f, np.zeros(n)]


def active_of(S, joint):
    return ((np.abs(S.spread.to_numpy(float)) < SPREAD_MAX) & (S.n_det.to_numpy() >= 2)) if joint else np.zeros(len(S), bool)


def span_used(ptr, tau, used):
    t = np.where(used, tau, np.nan); s = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))
    lo = pd.Series(t).groupby(s).min().to_numpy(); hi = pd.Series(t).groupby(s).max().to_numpy()
    return np.nan_to_num(hi - lo, nan=0.0), np.bincount(s, used.astype(float), minlength=len(ptr) - 1).astype(int)


def main():
    t0 = time.time()
    d, S, E, B, ext = load(ARM.startswith(('B', 'C')), ARM.startswith('C')); n, ns = len(d['y']), len(S)
    log(f'{TAG}/{ARM}: {n} detections ({int((d["is_sdss"] & ~d["is_ps1"]).sum())} SDSS, {int(d["is_ps1"].sum())} PS1), {ns} stars, {len(B)} '
        f'CCD-exposure blocks, {len(E)} exposures, SDSS {ext[0]} fields / {ext[1]} runs, PS1 {ext[2]} images / {ext[3]} exposures')
    prob, gp, act, floor2 = build(d, S, E, B, ARM, ext)
    for k in ('D', 'u', 'v', 'plx', 'j', 'mag', 'spread', 'e', 'grp', 'lam', 'sb', 'fb', 'star'):   # 11-02 memory: held by prob or unused
        d.pop(k, None)
    joint = ARM not in ('A0', 'B0')
    sidx = np.repeat(np.arange(ns), np.diff(d['ptr']))
    span_all, ndet_all = span_used(d['ptr'], d['tau'], np.ones(n, bool))
    hist = []; phi = None
    for rnd in range(N_ROUNDS if joint else 2):
        th, phi = prob.solve(phi0=phi, fixed_phi=None if joint else np.zeros(prob.nphi))
        r, chi2, M, lev = prob.residuals()
        clip = (chi2 > CHI2_CLIP) & (ndet_all[sidx] >= 3) & (span_all[sidx] >= 0.5)
        used_old = prob.used.copy()
        rec = dict(round=rnd, pcg_iters=int(prob.pcg_iters), n_clip=int(clip.sum()), n_changed=int((used_old != ~clip).sum()),
                   chi2_used_per_det=float(chi2[prob.used].mean()), t=round(time.time() - t0))
        if rnd == (N_ROUNDS if joint else 2) - 1:
            hist.append(rec); log(rec); break
        prob.used = ~clip
        if joint:                                                   # per-block floors from bright detections of well-measured active stars
            nu = np.bincount(sidx, prob.used.astype(float), minlength=ns)
            sel = prob.used & (d['snr'] > 50) & (nu[sidx] >= 3) & act[sidx] & ~d['is_sdss']
            f2, cnt = J.block_floor(np.clip(d['blk'], 0, None), r, d['cm'], lev, sel, len(B))
            ok = np.isfinite(f2); floor2 = np.where(ok, f2, floor2)
            rec.update(n_blk_floor=int(ok.sum()), floor_med=float(np.sqrt(np.median(floor2))), floor_qa_med=float(np.sqrt(np.median(B.floor_qa2))))
            prob.set_cov(cov_of(d, floor2, True))
        hist.append(rec); log(rec)
    th, phi = prob.theta, prob.phi[:, 0]
    r, chi2, M, lev = prob.residuals()
    sp, nu = span_used(d['ptr'], d['tau'], prob.used)
    Nc = prob.Ninv
    fc = np.zeros_like(Nc)
    if joint and K_SAMP > 0:
        Phi = prob.frame_samples(K=K_SAMP, batch=BATCH, seed=1, tol=1e-6)
        fc = prob.frame_cov(Phi); np.save(OUT / 'frame_samples.npy', Phi.astype(np.float32))
    Ct = Nc + fc
    cosd = np.cos(np.radians(S.dec_seed.to_numpy()))
    good = sp >= 0.5
    out = pd.DataFrame(dict(mid=S.mid, core=S.core, active=act, gaia_prior=gp, n_det=ndet_all, n_used=nu, span=sp,
                            ra2016=S.ra_seed + th[:, 0] / MAS / cosd, dec2016=S.dec_seed + th[:, 1] / MAS,
                            pmra=np.where(good, th[:, 2], np.nan), pmdec=np.where(good, th[:, 3], np.nan), plx=th[:, 4], dc=th[:, 5],
                            pm_cxx=Ct[:, 2, 2], pm_cyy=Ct[:, 3, 3], pm_cxy=Ct[:, 2, 3],
                            pm_cxx_cond=Nc[:, 2, 2], pm_cyy_cond=Nc[:, 3, 3], pm_cxy_cond=Nc[:, 2, 3],
                            pos_cxx=Ct[:, 0, 0], pos_cyy=Ct[:, 1, 1], pos_cxy=Ct[:, 0, 1], plx_var=Ct[:, 4, 4],
                            cov_x0mux=Ct[:, 0, 2], cov_x0muy=Ct[:, 0, 3], cov_y0mux=Ct[:, 1, 2], cov_y0muy=Ct[:, 1, 3],
                            cov_x0plx=Ct[:, 0, 4], cov_y0plx=Ct[:, 1, 4],
                            pmra_plx_cov=Ct[:, 2, 4], pmdec_plx_cov=Ct[:, 3, 4], pmra_plx_cov_cond=Nc[:, 2, 4], pmdec_plx_cov_cond=Nc[:, 3, 4],
                            plx_var_cond=Nc[:, 4, 4], n_used_sdss=np.bincount(sidx, (prob.used & d['is_sdss'] & ~d['is_ps1']).astype(float), minlength=ns).astype(int),
                            n_used_ps1=np.bincount(sidx, (prob.used & d['is_ps1']).astype(float), minlength=ns).astype(int),
                            chi2=np.bincount(sidx, np.where(prob.used, chi2, 0.0), minlength=ns), dof=2 * nu - np.where(good, 4, 2)))
    out.to_parquet(OUT / 'stars.parquet', index=False)
    np.savez(OUT / 'frames.npz', phi=phi, off=prob.off, sz=prob.sz, floor2=floor2, used=prob.used)
    Bo = B.assign(floor2=floor2, floor=np.sqrt(floor2)); Bo.to_parquet(OUT / 'blocks.parquet', index=False)
    json.dump(dict(tag=TAG, arm=ARM, k_samp=K_SAMP if joint else 0, rounds=hist, n_active=int(act.sum()), n_gaia_prior=int(gp.sum()),
                   settings=dict(SIG_CUBIC=SIG_CUBIC, SIG_DCR_RIDGE=SIG_DCR_RIDGE, SIG_D2=SIG_D2, PLX_SIG=PLX_SIG, MU_SIG=MU_SIG,
                                 SPREAD_MAX=SPREAD_MAX, CHI2_CLIP=CHI2_CLIP, N_ROUNDS=N_ROUNDS), code=code, wall_s=round(time.time() - t0),
                   gaia_r3=getattr(prob, 'r3_info', None), batch=BATCH),
              open(OUT / 'run.json', 'w'), indent=1)
    log(f'{TAG}/{ARM} done: {int(good.sum())} stars with PM, frame-part median PM variance fraction (core, PM) '
        f'{np.nanmedian((fc[:, 2, 2] / Ct[:, 2, 2])[S.core.to_numpy() & good]):.3f} ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()
