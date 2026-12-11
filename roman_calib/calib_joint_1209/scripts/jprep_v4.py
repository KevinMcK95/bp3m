"""jprep_v4 (12-11): jprep_v3 + e1_mode ('full' = e1ref_dpix as before; 'sixp' = per-SCA 6p part only, roman_wfi.e1ref_sixp_dpix); returns e1fix (by mode) and e1fix_full.  jprep_v3 (12-11): jprep_v2 + bright_cut={filter: mag} (rows with Roman mag < cut dropped before anything else).  jprep_v2 (12-10): jprep + set Qv (Q split by whole visit, SPLIT_Q_1210) mapped to field roman_LMC_QM.  jprep text:
jprep (calib_joint_1209): assemble solver rows from match/<set>_rows.parquet + match/<set>_exp.parquet + the d4k09 Gaia tables.

Per row: exposure index, SCA, filter, pixel x / y / phase, Roman mag, baseline (fx, fy), r = t - A0_e(b) [mas], Jt (2 x 5, bp3m order
ra*, dec, pmra, pmdec, parallax), data covariance Cd [mas^2] = M diag(x_err^2, y_err^2) M^T with M = Lin(A0_e) Jpix_sca, key index.
Gaia rows: d4k09 table (cal rows only -> key 'g<id>'), full 5D propagation by bp3m.gaia_d4k.propagate (DR4 own epoch, observer = the
exposure's barycentric position, mid-exposure TCB); 5D Jacobian [[1,0,dt,0,fa],[0,1,0,dt,fd]].  Per-key prior precision
Pk = inv(C5_d4k + R_modes) (field-mode remainder in the pm / plx block); 2p never calibrators.  Roman-only rows: reference position =
key mean of the aligned sky positions; Jt = projection Jacobian on the two position dims; other dims pinned.
No Gaia error inflation anywhere."""
import sys, json, zlib
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, '/bootes_raid6/users/kmckinnon/claude/bp3m')
sys.path.insert(0, str(Path(__file__).resolve().parent))
import roman_wfi as RW
from j06_match import gnom, ungnom

RUN = Path(__file__).resolve().parent.parent
MAS = 3.6e6
BIG = 1e10


def proj_jac(ra, dec, ta, td):
    """d(xi, eta)/d(ra* mas, dec mas) per row (finite difference, 1 mas)."""
    x0, y0 = gnom(ra, dec, ta, td); cd = np.cos(np.radians(dec))
    x1, y1 = gnom(ra + 1 / MAS / cd, dec, ta, td); x2, y2 = gnom(ra, dec + 1 / MAS, ta, td)
    T = np.zeros((len(ra), 2, 2)); T[:, 0, 0] = x1 - x0; T[:, 1, 0] = y1 - y0; T[:, 0, 1] = x2 - x0; T[:, 1, 1] = y2 - y0
    return x0, y0, T


def colour(X, filt):
    """RW.COLOUR: per key mean(mag blue) - mean(mag red); NaN when either filter is missing."""
    c = RW.COLOUR; T = pd.DataFrame(dict(key=X.key.to_numpy(), f=filt, m=X.mag.to_numpy()))
    mb = T[T.f == c['blue']].groupby('key').m.mean(); mr = T[T.f == c['red']].groupby('key').m.mean()
    cc = (mb - mr).dropna()
    return X.key.map(cc).to_numpy(float)


ROWCOLS = ['key', 'expkey', 'dataset', 'det', 'x', 'y', 'x_err', 'y_err', 'mag', 'snr', 'phx', 'phy', 'fx', 'fy', 'source_id', 'ra_a', 'dec_a']
GCOLS5 = ('ra', 'dec', 'parallax', 'pmra', 'pmdec')


def stratified(X, cell_target):
    """stratified Roman-only key sampling within one set (cells include the set, so per-set = global); returns (X kept, {cell: [kept, total]})."""
    isg = X.key.str.startswith('g').to_numpy()
    mb = np.clip(np.floor(X.mag.to_numpy()), 13, 26).astype(int)
    cell = (X.set.astype(str) + '|' + X.role.astype(str) + '|WFI' + X.det.astype(int).map('{:02d}'.format) + '|' + X.filt.astype(str) + '|'
            + pd.Series(mb, index=X.index).astype(str))
    tot = cell[~isg].value_counts(); rate = np.minimum(1.0, cell_target / tot)
    kr = pd.Series(np.where(isg, 1.0, cell.map(rate).fillna(1.0).to_numpy())).groupby(X.key.to_numpy()).max()
    h = np.array([zlib.crc32(k.encode()) / 2 ** 32 for k in kr.index])
    keepk = kr.index[h < kr.to_numpy()]
    keep = X.key.isin(keepk).to_numpy() | isg
    allc = cell.value_counts(); kept = cell[keep].value_counts()
    return X[keep].reset_index(drop=True), {c: [int(kept.get(c, 0)), int(n)] for c, n in allc.items()}


def load(sets, roles, cell_target=None, gaia_frac=None, log=print, filters=None, bright_cut=None, e1_mode='full'):
    from bp3m import gaia_d4k as D4
    from bp3m.astro_utils import get_parallax_factors
    from bp3m.gaia_model import FieldModes
    Xs, Es = [], []; samp_cells = {}
    for s in sets:
        X = pd.read_parquet(RUN / 'match' / f'{s}_rows.parquet', columns=ROWCOLS); E = pd.read_parquet(RUN / 'match' / f'{s}_exp.parquet')
        X = X[X.expkey.map(E.set_index('expkey').role).isin(roles)]
        if filters:                                # optional filter subset (maps / diagnostics only; default None = unchanged)
            E = E[E.filt.isin(filters)]; X = X[X.expkey.isin(E.expkey)]
        if bright_cut:                             # v3 (12-11 user-approved bright-end safety cut): drop detections brighter than the
            fl_ = X.expkey.map(E.set_index('expkey').filt)       # per-filter cut (Roman mag), Gaia and Roman-only alike, fit AND gates
            cm_ = fl_.map(bright_cut).astype(float).fillna(-99.0).to_numpy()
            keep_ = X.mag.to_numpy() >= cm_
            log(f'jprep: bright cut {s}: dropped {int((~keep_).sum()):,} of {len(X):,} rows ({bright_cut})')
            X = X[keep_]
        Es_ = E.set_index('expkey'); X = X.assign(set=s, role=X.expkey.map(Es_.role).to_numpy(), filt=X.expkey.map(Es_.filt).to_numpy())
        if cell_target:
            X, smp = stratified(X, cell_target); samp_cells.update(smp)
        Xs.append(X); Es.append(E[E.role.isin(roles)])
    X = pd.concat(Xs, ignore_index=True); E = pd.concat(Es, ignore_index=True).reset_index(drop=True)
    isg = X.key.str.startswith('g').to_numpy()
    sampling = None
    if cell_target:
        sampling = dict(rule=f'stratified Roman-only key sampling per set, cell_target={cell_target} rows per set x role x SCA x filter x 1-mag cell; '
                             'key kept iff crc32(key)/2^32 < max over its rows of min(1, target/n_cell); Gaia keys always kept; images never dropped',
                        cells=samp_cells)
        kt = np.array([v for v in samp_cells.values()]); big = kt[:, 1] >= cell_target
        log(f'jprep: stratified sampling kept {kt[:, 0].sum() / kt[:, 1].sum():.3f} of rows; min kept over cells with total >= {cell_target}: {kt[big, 0].min() if big.any() else 0}')
    if gaia_frac:
        raise SystemExit('gaia_frac is not allowed (Gaia keys are never subsampled)')
    X = X.sort_values('key', kind='stable').reset_index(drop=True); isg = X.key.str.startswith('g').to_numpy()
    n = len(X)
    ie = pd.Index(E.expkey).get_indexer(X.expkey)
    if (ie < 0).any():
        raise SystemExit('rows without exposure')
    A0 = np.stack([np.stack([np.asarray(r_, float) for r_ in a]) for a in E.aff])                                # (ne, 3, 2)
    fx, fy = X.fx.to_numpy(), X.fy.to_numpy()
    b0 = np.einsum('ni,nij->nj', np.c_[np.ones(n), fx, fy], A0[ie])
    Lin = np.transpose(A0[:, 1:, :], (0, 2, 1))                                  # (ne, 2, 2) mas per arcsec
    sca = X.det.to_numpy() - 1
    M = np.einsum('nij,njk->nik', Lin[ie], RW.jpix_rows(X.det.to_numpy(), X.x.to_numpy(), X.y.to_numpy()))   # mas per px, row's own pixel
    ta, td = E.tan_ra.to_numpy()[ie], E.tan_dec.to_numpy()[ie]
    t = np.zeros((n, 2)); Jt = np.zeros((n, 2, 5))
    # Roman-only rows
    s_ = ~isg
    ref = X[s_].groupby('key')[['ra_a', 'dec_a']].transform('mean')
    x0, y0, T = proj_jac(ref.ra_a.to_numpy(), ref.dec_a.to_numpy(), ta[s_], td[s_])
    t[s_] = np.c_[x0, y0]; Jt[s_, :, :2] = T
    # Gaia rows
    fields = sorted(set(X.set.map({'L': 'roman_M13', 'M': 'roman_LMC_QM', 'Q': 'roman_LMC_QM', 'Qv': 'roman_LMC_QM'}).fillna('')) - {''})
    Pfields = sorted({f'roman_{p.split("_")[0]}' for p in E.pfield.dropna() if p})
    gtabs, modes = {}, {}
    for f in fields + Pfields:
        import pyarrow.parquet as pq
        gp = RUN / 'gaia' / f / 'gaia_d4k09.parquet'; have = pq.read_schema(gp).names
        gc = ['source_id', 'ra', 'dec', 'pmra', 'pmdec', 'parallax', 'ref_epoch', 'd4k_status', 'cal'] + \
             [c for c in have if c.endswith('_error') and c[:-6] in GCOLS5] + [c for c in have if c.endswith('_corr') and all(t in GCOLS5 for t in c[:-5].split('_'))]
        gt = pd.read_parquet(gp, columns=gc)
        gtabs[f] = gt[gt.source_id.isin(X.source_id.to_numpy()[isg])].reset_index(drop=True); del gt
        meta = json.load(open(RUN / 'gaia' / f / 'meta_d4k09.json'))
        if meta.get('inflate') != 'none':
            raise SystemExit(f'{f}: inflate {meta.get("inflate")}')
        mp = meta.get('field_modes') or (RUN / 'gaia' / f / 'modes_roman.npz').as_posix()
        if not Path(mp).exists():
            raise SystemExit(f'{f}: Gaia field modes missing ({mp}); required (no fallback)')
        modes[f] = FieldModes(mp)
    efield = np.where(E.set.to_numpy() == 'P', 'roman_' + E.pfield.astype(str).str.split('_').str[0],
                      E.set.map({'L': 'roman_M13', 'M': 'roman_LMC_QM', 'Q': 'roman_LMC_QM', 'Qv': 'roman_LMC_QM'}).fillna('').to_numpy())
    X['field'] = efield[ie]
    gi = np.where(isg)[0]
    sid = X.source_id.to_numpy(np.int64)
    C5key = {}; fkey = {}
    for f in sorted(set(X.field[isg])):
        rows_f = gi[X.field.to_numpy()[gi] == f]
        G = gtabs[f].set_index('source_id')
        u = np.unique(sid[rows_f])
        Gu = G.loc[u]
        if not (Gu.cal.astype(bool).all() and (Gu.d4k_status.astype(str) == 'd4k').all()):
            raise SystemExit(f'{f}: Gaia key rows that are not d4k calibrators')
        if (np.abs(Gu.ref_epoch.to_numpy(float) - 2017.5) > 1e-9).any():
            raise SystemExit('DR4 ref_epoch')
        C5 = D4.cov5(Gu.reset_index())                                           # (ra*, dec, pmra, pmdec, plx)
        Ms, Ws, Rs = modes[f].align(u, np.ones(len(u), bool))
        if np.abs(Ms).max() > 0:
            raise SystemExit('d4k modes with M != 0 (unexpected)')
        C5[:, 2:, 2:] += Rs                                                      # mode order (pmra, pmdec, plx) = bp3m slots 2, 3, 4
        for k_, s0 in enumerate(u):
            C5key[(f, int(s0))] = C5[k_]; fkey[(f, int(s0))] = (f, k_)
        for ek, pos_ in pd.Series(np.arange(len(rows_f))).groupby(ie[rows_f]).indices.items():
            jj = rows_f[pos_]
            e = E.iloc[ek]; obs = np.array([e.obs_x_au, e.obs_y_au, e.obs_z_au])
            Gr = Gu.loc[sid[jj]].reset_index()
            gra, gde, _ = D4.propagate(Gr, float(e.t_tcb_jyear), obs)
            xg, yg, T = proj_jac(gra, gde, e.tan_ra, e.tan_dec)
            dt = float(e.t_tcb_jyear) - 2017.5
            fa, fd = get_parallax_factors(Gr.ra.to_numpy(float), Gr.dec.to_numpy(float), obs)
            J5 = np.zeros((len(jj), 2, 5)); J5[:, 0, 0] = 1; J5[:, 1, 1] = 1; J5[:, 0, 2] = dt; J5[:, 1, 3] = dt; J5[:, 0, 4] = fa; J5[:, 1, 4] = fd
            t[jj] = np.c_[xg, yg]; Jt[jj] = np.einsum('nij,njk->nik', T, J5)
    r = t - b0
    sx, sy = X.x_err.to_numpy(), X.y_err.to_numpy()
    Cpx = np.zeros((n, 2, 2)); Cpx[:, 0, 0] = sx ** 2; Cpx[:, 1, 1] = sy ** 2
    Cd = np.einsum('nij,njk,nlk->nil', M, Cpx, M)
    keys, kidx = np.unique(X.key.to_numpy(), return_inverse=True)
    nK = len(keys); Pk = np.zeros((nK, 5, 5)); kf = X.groupby(kidx).field.first().to_numpy()
    KZ_off, KZ = {}, 0
    for f in sorted(set(X.field[isg])):
        KZ_off[f] = (KZ, modes[f].K); KZ += modes[f].K
    gk_f = np.full(nK, '', object); gk_sid = np.full(nK, -1, np.int64)
    for k in range(nK):
        kk = keys[k]
        if kk[0] == 'g':
            s0 = int(kk[1:]); f = kf[k]; Pk[k] = np.linalg.inv(C5key[(f, s0)] + 1e-9 * np.eye(5)); gk_f[k] = f; gk_sid[k] = s0
        else:
            Pk[k] = np.diag([1e-10, 1e-10, BIG, BIG, BIG])
    WK = {}
    for f in KZ_off:
        m_ = gk_f == f
        if m_.any():
            _, W_, _ = modes[f].align(gk_sid[m_], np.ones(m_.sum(), bool)); WK[f] = (np.where(m_)[0], W_)
    kpos = {}
    for f, (kk_, W_) in WK.items():
        for j, k in enumerate(kk_): kpos[k] = (f, j)

    def gkey_fn(uk):
        """per-field sparse loadings for keys uk: list of (gi, off, W) with gi = positions in uk of that field's Gaia keys,
        off = the field's offset in z, W = (len(gi), 5, K_f) (non-zero in the pmra, pmdec, plx slots).  Keys of other kinds: none."""
        byf = {}
        for i, k in enumerate(uk):
            p = kpos.get(int(k))
            if p is None: continue
            byf.setdefault(p[0], ([], []))[0].append(i); byf[p[0]][1].append(p[1])
        out = []
        for f, (gi, jj) in byf.items():
            o, K = KZ_off[f]; Wf = np.zeros((len(gi), 5, K)); Wf[:, 2:5, :] = WK[f][1][np.asarray(jj)]
            out.append((np.asarray(gi), o, Wf))
        return out
    filt = X.expkey.map(E.set_index('expkey').filt).to_numpy()
    bam = X.expkey.map(E.set_index('expkey').bam).to_numpy()
    D = dict(ie=ie, sca=sca, fi=pd.Index(RW.FILTERS).get_indexer(filt), x=X.x.to_numpy(), y=X.y.to_numpy(), phx=X.phx.to_numpy(),
             phy=X.phy.to_numpy(), fx=fx, fy=fy, mag=X.mag.to_numpy(), M=M, is_gaia=isg, is_e1=np.array([RW.BAM_DELTA.get(b) == 'e1' for b in bam]),
             col=colour(X, filt))
    if (D['fi'] < 0).any():
        raise SystemExit('unknown filter')
    log(f'jprep: {n:,} rows ({int(isg.sum()):,} Gaia, {int((~isg).sum()):,} Roman-only), {nK:,} keys ({int((gk_sid >= 0).sum()):,} Gaia), '
        f'{len(E)} exposures, field modes K = {KZ} ({ {f: v[1] for f, v in KZ_off.items()} })')
    # reference-file e1 (BAM 0009 rows): fixed offset in the tangent plane, M @ e1ref_dpix
    e1fix = np.zeros((n, 2)); ee = D['is_e1']
    if ee.any():
        e1fix[ee] = np.einsum('nij,nj->ni', M[ee], RW.e1ref_dpix(X.det.to_numpy()[ee], X.x.to_numpy()[ee], X.y.to_numpy()[ee]))
    e1fix_full = e1fix.copy()
    if e1_mode == 'sixp':                          # v4 (12-11, v3_1211b): BAM 0009 rows keep only the per-SCA 6p part of e1ref
        e1fix = np.zeros((n, 2))
        if ee.any():
            e1fix[ee] = np.einsum('nij,nj->ni', M[ee], RW.e1ref_sixp_dpix(X.det.to_numpy()[ee], X.x.to_numpy()[ee], X.y.to_numpy()[ee]))
        log(f'jprep: e1_mode sixp on {int(ee.sum()):,} BAM 0009 rows')
    elif e1_mode != 'full':
        raise SystemExit(f'unknown e1_mode {e1_mode}')
    return dict(e1fix=e1fix, e1fix_full=e1fix_full, e1_mode=e1_mode, X=X, E=E, D=D, r=r, Jt=Jt, Cd=Cd, kidx=kidx, keys=keys, Pk=Pk, KZ=KZ, gkey_fn=gkey_fn, filt=filt, sampling=sampling)
