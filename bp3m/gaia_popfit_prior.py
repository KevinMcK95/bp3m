"""Gaia-only pop_fit posterior -> BP3M field-modes file (2026-11-07, user: "pull in more of the Gaia pop fit results in a local field").

The Gaia-only fit (pop_fit_review, kernel v3 real4c) measures, per field, everything BP3M treats as a Gaia PM systematic of the
local sources: the smooth field at the inducing points (gp_sys_z, with the same kernel / conditioning code BP3M uses), a free 6p PM
offset (delta_pm_6p), a magnitude trend (mag_trend_gamma, about G = 20) and a colour trend (colour_trend_eta about the member
reference colour, with nocolour_offset for sources without a usable colour).  BP3M's own modes file carries only the QSO-conditioned
field (bp3m.gaia_modes.build_modes: per-source mean shift M, loadings W on K shared N(0, 1) coefficients z, independent remainder R;
the solver subtracts M from the Gaia PM prior and fits z).  Here the SAME file format is built from the pop_fit posterior, so no solver
change is needed:

    c_i(theta) = W3_i (m_Z + L_Z z)  +  [6p_i] d6  +  gamma (G_i - 20)  +  eta (clip(c_i) - c_ref)  +  [no colour_i] dnc       (PM rows)
               = M0_i + B_i theta,    theta = (z, d6, gamma, eta, dnc) ~ posterior samples (mean tb, covariance St)
    M_i = M0_i + B_i tb,   cov(c_i, c_j) = B_i St B_j^T = (B U sqrt(L))(B U sqrt(L))^T   (St = U L U^T) -> W = B U sqrt(L)[:, :K],
    R_i = FITC remainder (prior GP variance the inducing points miss, as in build_modes) + dropped modes.

The parallax row of the field keeps the GP only (the member zp(G) is already in the corrected table).  All three member-only pop_fit
terms (d6, gamma, eta / dnc) are applied to EVERY Gaia source with a PM, as Gaia systematics (the kernel's own terms are applied to all
sources as well); choose the terms with `terms`.  `inflate` multiplies the posterior covariance (W by sqrt, the dropped-mode part of R):
the same Gaia stars entered the pop_fit and enter BP3M (double counting) until the pop_fit can mask the HST footprints.

Exactness: the GP is rebuilt with pop_fit's dumped inputs (`fit.py --dump-gp-inputs`, which exits before sampling: centre, extent,
conditioning QSOs, n_rings, calibration) through the vendored gaia_v3.build_gp_v3; the stored gp_sys_center draws must be reproduced
from the gp_sys_z draws to 1e-6 mas/yr (hard error otherwise: the z coefficients would then not mean what the file assumes).
"""
from __future__ import annotations

import datetime
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .gaia_sys import gaia_v3 as GV3

G_TREND_REF = 20.0                     # pop_fit joint.py: dG20 = G - 20
COLOUR_CLIP = (-0.5, 3.0)              # pop_fit joint.py: clip(c, -0.5, 3.0) - c_ref
CSTAR_NSIGMA = 3.0                     # pop_fit config.QUALITY_CSTAR_NSIGMA
TRACE_FRAC = 0.9999                    # modes kept (the posterior is low-rank: ~ n3 + 8 directions)
VERIFY_TOL = 1e-6                      # mas/yr, gp_sys_center reproduction
ALL_TERMS = ('gp', '6p', 'trends')


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def corrected_bp_rp_excess(excess, bp_rp):
    """C* of Riello et al. (2021), eq. 6 / Table 2 (as pop_fit data.corrected_bp_rp_excess)."""
    x = np.asarray(bp_rp, dtype=float); c = np.full_like(x, np.nan)
    lo = x < 0.5; mid = (x >= 0.5) & (x < 4.0); hi = x >= 4.0
    c[lo] = 1.154360 + 0.033772 * x[lo] + 0.032277 * x[lo] ** 2
    c[mid] = 1.162004 + 0.011464 * x[mid] + 0.049255 * x[mid] ** 2 - 0.005879 * x[mid] ** 3
    c[hi] = 1.057572 + 0.140537 * x[hi]
    return np.asarray(excess, dtype=float) - c


def usable_colour(df, cstar_as_missing=True):
    """BP-RP of each source, NaN where pop_fit would mask it (no colour; |C*| > 3 sigma_C*(G) when --cstar-as-missing-colour)."""
    c = df['bp_rp'].to_numpy(float) if 'bp_rp' in df.columns else np.full(len(df), np.nan)
    if cstar_as_missing and 'phot_bp_rp_excess_factor' in df.columns:
        cs = corrected_bp_rp_excess(df['phot_bp_rp_excess_factor'].to_numpy(float), c)
        g = df['gmag'].to_numpy(float); sig = 0.0059898 + 8.817481e-12 * g ** 7.618399
        c = np.where(np.isfinite(cs) & (np.abs(cs) > CSTAR_NSIGMA * sig), np.nan, c)
    return c


def read_popfit_posterior(run_dir, key):
    """Posterior draws (flattened over chains) of the pop_fit terms + the colour reference parsed from the run log."""
    import xarray as xr
    run_dir = Path(run_dir); res = run_dir / 'gal_fitting_results' / key
    nc = res / f'{key}_trace.nc'
    if not nc.exists():
        raise SystemExit(f'pop_fit prior: no trace {nc}')
    t = xr.open_dataset(nc, group='posterior')
    out = {}
    for v in ('gp_sys_z', 'gp_sys_center', 'delta_pm_6p', 'mag_trend_gamma', 'colour_trend_eta', 'nocolour_offset', 'mu_dwarf'):
        if v in t:
            a = t[v].values; out[v] = a.reshape(-1, *a.shape[2:])
    if 'gp_sys_z' not in out or 'gp_sys_center' not in out:
        raise SystemExit(f'pop_fit prior: {nc.name} has no gp_sys_z / gp_sys_center (run without --gp-systematics?)')
    log = run_dir / 'run.log'
    txt = log.read_text(errors='replace') if log.exists() else ''
    m = re.search(r'reference BP.RP ([-0-9.]+)', txt)
    out['c_ref'] = float(m.group(1)) if m else None
    out['cstar_as_missing'] = 'kept with colour masked' in txt
    out['trace'] = nc; out['sha256_trace'] = _sha(nc); out['n_draws'] = int(out['gp_sys_z'].shape[0])
    return out


def _model_cal(model, bmeta, what):
    """(cal, pkg) for the kernel of `model`: the real4c-era kernel JSON (sha-checked against the base modes file), or (11-23) the model
    PACKAGE's kernel (bp3m.gaia_modes.package_cal: package kernel + identity noise law) whose params file sha256 must be the base file's."""
    from .gaia_corrected import load_kernel, kernel_name, PACKAGE_KERNELS, _package, table_tag
    if kernel_name(model) in PACKAGE_KERNELS:
        from .gaia_modes import package_cal
        pkg = _package(kernel_name(model)); cal = package_cal(pkg)
        if bmeta['model'] != table_tag(model):
            raise SystemExit(f'{what}: base modes are for {bmeta["model"]}, not {table_tag(model)}')
        pf = pkg.manifest['params_file']
        if bmeta['calibration'] != pf or bmeta['sha256_calibration'] != pkg.manifest['files'][pf]:
            raise SystemExit(f'{what}: base modes calibration {bmeta["calibration"]} is not the package params {pf}')
        return cal, pkg
    if bmeta['model'] != model:
        raise SystemExit(f'{what}: base modes are for {bmeta["model"]}, not {model}')
    cal = load_kernel(kernel_name(model))
    if Path(cal['path']).name != bmeta['calibration']:
        raise SystemExit(f'{what}: model {model} kernel {Path(cal["path"]).name} != base modes calibration {bmeta["calibration"]}')
    return cal, None


def build_popfit_modes(base_npz, field_csvs, run_dir, key, gp_inputs_npz, out_npz, model, inflate=1.0, terms=ALL_TERMS, verbose=True):
    """Field-modes npz (build_modes format) for the sources of `base_npz` from the pop_fit posterior of `run_dir`/`key`."""
    import time
    t0 = time.time(); terms = tuple(terms); inflate = float(inflate)
    if inflate < 1.0:
        raise SystemExit(f'pop_fit prior: inflate {inflate} < 1 would shrink the posterior')
    bad = set(terms) - set(ALL_TERMS)
    if bad or not terms:
        raise SystemExit(f'pop_fit prior: terms {terms}: choose from {ALL_TERMS}')
    base = np.load(base_npz, allow_pickle=True); bmeta = json.loads(str(base['meta']))
    cal, pkg = _model_cal(model, bmeta, f'pop_fit prior ({Path(base_npz).name})')     # sha-checked; the base file's calibration
    gi = np.load(gp_inputs_npz, allow_pickle=True)
    gi_cal = Path(str(gi['calib']))                                # pop_fit's copy of the kernel file: same content required (sha256)
    if not gi_cal.exists():
        raise SystemExit(f'pop_fit prior: the dumped GP inputs name the calibration {gi_cal}, which does not exist')
    if _sha(gi_cal) != bmeta['sha256_calibration']:
        raise SystemExit(f'pop_fit prior: the dumped GP inputs were made with {gi_cal.name} (sha {_sha(gi_cal)[:12]}), the field modes with '
                         f'{bmeta["calibration"]} (sha {bmeta["sha256_calibration"][:12]})')
    post = read_popfit_posterior(run_dir, key)
    # ── the field's Gaia sources (the base file's selection: PM sources inside the image footprints) ─────────────────────
    cols = ['source_id', 'ra', 'dec', 'gmag', 'pmra', 'astrometric_params_solved', 'bp_rp', 'phot_bp_rp_excess_factor']
    G = pd.concat([pd.read_csv(f, dtype={'source_id': 'int64'}, usecols=lambda c: c in cols) for f in field_csvs]).drop_duplicates('source_id')
    G = G.set_index('source_id').reindex(base['source_id'].astype(np.int64))
    if G.ra.isna().any():
        raise SystemExit(f'pop_fit prior: {int(G.ra.isna().sum())} base-mode sources are not in the field csv(s)')
    N = len(G); ra, dec = G.ra.to_numpy(float), G.dec.to_numpy(float); Gm = G.gmag.to_numpy(float)
    sol = G.astrometric_params_solved.to_numpy(); six = sol == 95
    # ── rebuild pop_fit's GP (same code, same inputs) with the projection onto THESE sources ───────────────────────────────
    q_S = gi['q_S']; qnote = None
    if pkg is not None:
        # 11-23 (package): pop_fit's conditioning noise = the package quasar noise on ITS conditioning QSOs (prod_v3j2cand11: every
        # MILLIQUAS-vetted conditioning QSO is a quasar row, pending S32; real ipd_frac_multi_peak) -> the dump must carry q_mp
        if 'q_mp' not in gi.files:
            raise SystemExit('pop_fit prior (model package): the GP-input dump has no q_mp (ipd_frac_multi_peak of the conditioning QSOs); '
                             're-dump with a fit.py that saves it (no fallback: mp = 0 would change the quasar noise)')
        from .gaia_modes import package_qso_noise, _check_identity_noise
        q_S = package_qso_noise(pkg, np.asarray(gi['q_ra'], float), np.asarray(gi['q_dec'], float), np.asarray(gi['q_G'], float),
                                np.asarray(gi['q_sol']), np.asarray(gi['q_mp'], float), np.asarray(gi['q_S'], float))
        _check_identity_noise(cal, q_S, np.asarray(gi['q_G'], float), np.asarray(gi['q_sol']))
        qnote = ('package quasar noise on every dumped conditioning QSO (pop_fit convention: MILLIQUAS-vetted QSOs are quasar rows, '
                 'pending S32; BP3M field modes condition on CRF3 members only)')
    gp = GV3.build_gp_v3(cal, np.asarray(gi['center'], float), float(gi['extent']), ra, dec, Gm, sol,
                         gi['q_ra'], gi['q_dec'], gi['q_resid'], q_S, gi['q_G'], gi['q_sol'], n_rings=int(gi['n_rings']))
    # max_qso: build_gp_v3's default (the nearest 1500 QSOs), exactly as pop_fit calls it; the dump holds the QSOs before that cut
    m_Z, L_Z, W3, Wc = gp['m_Z'], gp['L_Z'], gp['W3'], gp['Wc']; n3 = len(m_Z)
    from .gaia_sys.qso_prep import inducing_points
    zra, zde = inducing_points(float(gi['center'][0]), float(gi['center'][1]), float(gi['extent']), n_rings=int(gi['n_rings']))
    if 3 * len(zra) != n3:
        raise SystemExit('pop_fit prior: inducing-point count mismatch')
    z = post['gp_sys_z']
    if z.shape[1] != n3:
        raise SystemExit(f'pop_fit prior: gp_sys_z has {z.shape[1]} coefficients, the rebuilt GP {n3} (inducing points differ)')
    cen = (m_Z[None, :] + z @ L_Z.T) @ Wc.T                      # (S, 3): gp_sys_center recomputed from the draws
    dev = np.abs(cen - post['gp_sys_center']).max()
    if not np.allclose(np.asarray(gp['post_mean_center']), np.asarray(gi['post_mean_center']), atol=1e-9):
        raise SystemExit(f'pop_fit prior: the rebuilt GP conditioning differs from the dump: post_mean_center {np.asarray(gp["post_mean_center"])} '
                         f'vs dumped {np.asarray(gi["post_mean_center"])}')
    if dev > VERIFY_TOL:
        raise SystemExit(f'pop_fit prior: gp_sys_center draws not reproduced (max |diff| {dev:.2e} mas/yr): the GP inputs do not match the trace')
    # ── the linear map c = M0 + B theta over the chosen terms ──────────────────────────────────────────────────────────────
    S = z.shape[0]; blocks = []; names = []; theta = []
    M0 = np.zeros((N, 3))
    if 'gp' in terms:
        M0 += W3 @ m_Z                                          # (N, 3)
        blocks.append(W3 @ L_Z); names += [f'z{j}' for j in range(n3)]; theta.append(z)      # (N, 3, n3)
    else:
        M0 += W3 @ m_Z                                          # the QSO-conditioned mean field stays (no pop_fit update of it)
    if '6p' in terms:
        if 'delta_pm_6p' not in post:
            raise SystemExit('pop_fit prior: the trace has no delta_pm_6p (run without --pm6p-offset)')
        B6 = np.zeros((N, 3, 2)); B6[six, 0, 0] = 1.0; B6[six, 1, 1] = 1.0
        blocks.append(B6); names += ['d6_ra', 'd6_dec']; theta.append(post['delta_pm_6p'])
    ncol = 0
    if 'trends' in terms:
        for v in ('mag_trend_gamma', 'colour_trend_eta'):
            if v not in post:
                raise SystemExit(f'pop_fit prior: the trace has no {v}')
        if post['c_ref'] is None:
            raise SystemExit('pop_fit prior: the colour reference (run.log "reference BP-RP x.xx") was not found')
        dG = np.where(np.isfinite(Gm), Gm, G_TREND_REF) - G_TREND_REF
        Bg = np.zeros((N, 3, 2)); Bg[:, 0, 0] = dG; Bg[:, 1, 1] = dG
        blocks.append(Bg); names += ['gamma_ra', 'gamma_dec']; theta.append(post['mag_trend_gamma'])
        c = usable_colour(G, post['cstar_as_missing']); has = np.isfinite(c); ncol = int((~has).sum())
        dc = np.where(has, np.clip(c, *COLOUR_CLIP) - post['c_ref'], 0.0)
        Be = np.zeros((N, 3, 2)); Be[:, 0, 0] = dc; Be[:, 1, 1] = dc
        blocks.append(Be); names += ['eta_ra', 'eta_dec']; theta.append(post['colour_trend_eta'])
        if ncol and 'nocolour_offset' in post:
            Bn = np.zeros((N, 3, 2)); Bn[~has, 0, 0] = 1.0; Bn[~has, 1, 1] = 1.0
            blocks.append(Bn); names += ['dnc_ra', 'dnc_dec']; theta.append(post['nocolour_offset'])
    B = np.concatenate(blocks, axis=2) if blocks else np.zeros((N, 3, 0))           # (N, 3, P)
    th = np.concatenate(theta, axis=1) if theta else np.zeros((S, 0))               # (S, P)
    tb = th.mean(0); St = np.cov(th, rowvar=False) if th.shape[1] > 1 else np.atleast_2d(np.var(th, axis=0))
    St = np.atleast_2d(St)
    M = M0 + B @ tb
    # ── low-rank modes: W = B U sqrt(L), truncated; remainder = FITC + dropped modes (x inflate) ───────────────────────────
    w, U = np.linalg.eigh(St) if St.size else (np.zeros(0), np.zeros((0, 0)))
    o = np.argsort(w)[::-1]; w, U = np.clip(w[o], 0, None), U[:, o]
    K = int(np.searchsorted(np.cumsum(w) / max(w.sum(), 1e-300), TRACE_FRAC) + 1) if w.size else 0
    K = max(K, 1) if w.size else 0
    Wf = (B @ U) * np.sqrt(w * inflate)[None, None, :]                                # (N, 3, P)
    W = Wf[:, :, :K]
    R = gp['fitc'] + np.einsum('nik,njk->nij', Wf[:, :, K:], Wf[:, :, K:])
    R = 0.5 * (R + np.transpose(R, (0, 2, 1)))
    out_npz = Path(out_npz); out_npz.parent.mkdir(parents=True, exist_ok=True)
    m6 = M[six].mean(0) if six.any() else np.full(3, np.nan); m5 = M[~six].mean(0) if (~six).any() else np.full(3, np.nan)
    meta = dict(model=bmeta['model'], modes_version=bmeta['modes_version'], popfit_prior=True, calibration=bmeta['calibration'],
                sha256_calibration=bmeta['sha256_calibration'], base_modes=Path(base_npz).name, sha256_base_modes=_sha(base_npz),
                popfit_run=str(Path(run_dir).resolve()), popfit_key=key, popfit_trace=post['trace'].name, sha256_trace=post['sha256_trace'],
                gp_inputs=str(Path(gp_inputs_npz).resolve()), sha256_gp_inputs=_sha(gp_inputs_npz), n_draws=post['n_draws'],
                terms=list(terms), inflate=inflate, n_inducing=int(gp['n_z']), n_qso=int(gp['n_qso']), K=K, n_params=int(B.shape[2]),
                trace_fraction=float(np.cumsum(w)[K - 1] / w.sum()) if K else 1.0, n_sources=N, n_6p=int(six.sum()), n_no_colour=ncol,
                c_ref=post['c_ref'], G_trend_ref=G_TREND_REF, cstar_as_missing=post['cstar_as_missing'],
                verify_gp_center_max_abs_dev=float(dev), param_names=names, theta_mean=[float(x) for x in tb],
                theta_sd=[float(x) for x in np.sqrt(np.diag(St))] if St.size else [],
                M_mean_6p=[float(x) for x in m6], M_mean_5p=[float(x) for x in m5],
                post_mean_center=[float(x) for x in np.asarray(gp['post_mean_center'])], gp_center_draws_mean=[float(x) for x in cen.mean(0)],
                field_csvs=[Path(f).name for f in field_csvs], sha256_field_csvs=[_sha(f) for f in field_csvs],
                code=_code(pkg), seconds_total=round(time.time() - t0, 1),
                created=datetime.datetime.now().isoformat(timespec='seconds'))
    if pkg is not None:
        meta.update(gaia_package=pkg.provenance(), gaia_package_key=pkg.key(), qso_noise=qnote)
    np.savez(out_npz, source_id=base['source_id'], M=M, W=W, R=R, qso_excluded=base['qso_excluded'], model=np.array(bmeta['model']),
             z_ra=np.asarray(zra, float), z_dec=np.asarray(zde, float),
             calibration=np.array(bmeta['calibration']), sha256_calibration=np.array(bmeta['sha256_calibration']),
             created=np.array(meta['created']), meta=np.array(json.dumps(meta)))
    Path(str(out_npz) + '.json').write_text(json.dumps(meta, indent=1))
    if verbose:
        print(f'  pop_fit prior modes {out_npz.name}: N {N:,} ({int(six.sum())} 6p, {ncol} without colour); terms {terms}; inflate {inflate:g}; '
              f'{post["n_draws"]} draws; K = {K} of {B.shape[2]} ({meta["trace_fraction"]:.5f}); gp_sys_center reproduced to {dev:.1e}; '
              f'mean shift 6p ({m6[0]:+.4f}, {m6[1]:+.4f}) 5p ({m5[0]:+.4f}, {m5[1]:+.4f}) mas/yr; {meta["seconds_total"]} s', flush=True)
    return out_npz


def _code(pkg=None) -> dict:
    files = [Path(__file__), Path(GV3.__file__)]
    if pkg is not None:                     # 11-23: + the package wrapper and the vendored package module
        from . import gaia_package as GP
        files += [Path(GP.__file__), Path(pkg.V.__file__)]
    return {p.name: _sha(p) for p in files}


def _base_model(base_npz):
    return json.loads(str(np.load(base_npz, allow_pickle=True)['meta']))['model']


def _pkg_key(model):
    pk = _pkg_of(model)
    return None if pk is None else pk.key()


def _pkg_of(model):
    from .gaia_corrected import kernel_name, PACKAGE_KERNELS, _package
    return _package(kernel_name(model)) if kernel_name(model) in PACKAGE_KERNELS else None


def popfit_modes_path(base_npz, key, inflate, terms):
    tag = ''.join(t[0] for t in ALL_TERMS if t in terms)          # g / g6 / g6t
    return Path(base_npz).with_name(Path(base_npz).stem + f'_popfit_{key}_{tag}_x{float(inflate):g}.npz')


def ensure_popfit_modes(base_npz, field_csvs, run_dir, key, gp_inputs_npz, model, inflate=1.0, terms=ALL_TERMS, verbose=True):
    """Build (or reuse: same base file, trace, GP inputs, terms and inflation by sha256 / value) the pop_fit-prior modes file."""
    out = popfit_modes_path(base_npz, key, inflate, terms); side = Path(str(out) + '.json')
    if out.exists() and side.exists():
        m = json.loads(side.read_text()); nc = Path(run_dir) / 'gal_fitting_results' / key / f'{key}_trace.nc'
        if (m.get('sha256_base_modes') == _sha(base_npz) and nc.exists() and m.get('sha256_trace') == _sha(nc)
                and m.get('sha256_gp_inputs') == _sha(gp_inputs_npz) and m.get('terms') == list(terms) and float(m.get('inflate', -1)) == float(inflate)
                and m.get('model') == _base_model(base_npz) and m.get('gaia_package_key') == _pkg_key(model)):
            if verbose:
                print(f'  pop_fit prior modes: reusing {out.name} (K = {m["K"]}, mean shift 6p {np.round(m["M_mean_6p"][:2], 4)} mas/yr)', flush=True)
            return out
    return build_popfit_modes(base_npz, field_csvs, run_dir, key, gp_inputs_npz, out, model, inflate=inflate, terms=terms, verbose=verbose)


# ── 2026-11-07 (handoff GAIA_MASKED_POPFIT_BP3M_HANDOFF.md M1-M6): the MASKED Gaia-only fit's export as the modes file ──────────────────
# The masked fit used none of the Gaia astrometry of the sources on BP3M's mask list; its export carries the v3 field at ITS inducing
# points (draws_gp_sys_Z, pop order plx, pmra, pmdec per point, unit amplitude G = 19 5p), the trend terms, the 6p offset and mu_dwarf,
# all as posterior draws.  Here: field at BP3M's sources = amplitude(G, sol) x K_xZ K_ZZ^-1 f_Z (M3), + d6 [6p] + gamma (G - 20) +
# eta (clip(c) - colour_ref) [+ dnc without colour] (M4.6), from the draws -> M, W, R as above (R = FITC remainder of this inducing set +
# dropped modes).  No QSO-conditioned term of BP3M's own enters (M4.2: one owner of the QSOs).  The joint (mu_dwarf, field) posterior
# (M4.3) is kept: popfit_mu_mean / popfit_mu_cov / popfit_mu_z_cov (mu_dwarf PM vs the whitened mode coefficients) are stored for the
# pop-fit stage (--mu_pop_prior_from_modes), inflated with the same factor.


def _fitc_remainder(cal, zra, zde, ra, dec, G, sol):
    """prior field variance at the sources not represented by the inducing points (as gaia_v3.build_gp_v3's fitc)."""
    uZ = GV3._unit(zra, zde); us = GV3._unit(ra, dec); N = len(us); nz = len(uZ)
    a = GV3.amplitude(cal, G, sol)
    KZZ = GV3.smooth_cov(cal, uZ, uZ).reshape(3 * nz, 3 * nz) + 1e-12 * np.eye(3 * nz); LZZ = np.linalg.cholesky(KZZ)
    KxZ = GV3.smooth_cov(cal, us, uZ).reshape(3 * N, 3 * nz)
    Wu = np.linalg.solve(LZZ.T, np.linalg.solve(LZZ, KxZ.T)).T
    Kxx = np.repeat((cal['B_mid_pop'] + cal['B_large_pop'])[None], N, 0)
    Q = np.einsum('nia,nja->nij', KxZ.reshape(N, 3, 3 * nz), Wu.reshape(N, 3, 3 * nz))
    return Wu.reshape(N, 3, 3 * nz) * a[:, :, None], (Kxx - Q) * a[:, :, None] * a[:, None, :]


def build_masked_export_modes(base_npz, field_csvs, export_npz, out_npz, model, inflate=1.0, terms=ALL_TERMS, verbose=True):
    """Field-modes npz (build_modes format + popfit_mu_* arrays) for the sources of `base_npz` from a masked_astrometry_export.npz."""
    import time
    t0 = time.time(); terms = tuple(terms); inflate = float(inflate)
    if inflate < 1.0:
        raise SystemExit(f'masked export: inflate {inflate} < 1 would shrink the posterior')
    bad = set(terms) - set(ALL_TERMS)
    if bad or 'gp' not in terms:
        raise SystemExit(f"masked export: terms {terms}: choose from {ALL_TERMS}; 'gp' is required (one owner of the QSOs, M4.2)")
    base = np.load(base_npz, allow_pickle=True); bmeta = json.loads(str(base['meta']))
    cal, pkg = _model_cal(model, bmeta, f'masked export ({Path(base_npz).name})')     # kernel only: no QSO conditioning here (M4.2)
    ex = np.load(export_npz, allow_pickle=True); meta_ex = json.loads(str(ex['meta_json']))
    if meta_ex.get('calib_sha256') != bmeta['sha256_calibration']:
        raise SystemExit(f'masked export: calibration sha {meta_ex.get("calib_sha256", "?")[:12]} != the field modes\' {bmeta["sha256_calibration"][:12]}')
    zra = np.asarray(meta_ex['inducing_ra'], float); zde = np.asarray(meta_ex['inducing_dec'], float); nz = len(zra)
    fZ = np.asarray(ex['draws_gp_sys_Z'], float)                                   # (S, 3 nz) pop order (plx, pmra, pmdec) per point
    if fZ.shape[1] != 3 * nz:
        raise SystemExit(f'masked export: draws_gp_sys_Z has {fZ.shape[1]} values per draw, {3 * nz} expected')
    S = fZ.shape[0]
    # ── the field's Gaia sources (the base file's selection) ───────────────────────────────────────────────────────────────
    cols = ['source_id', 'ra', 'dec', 'gmag', 'pmra', 'astrometric_params_solved', 'bp_rp', 'phot_bp_rp_excess_factor']
    G = pd.concat([pd.read_csv(f, dtype={'source_id': 'int64'}, usecols=lambda c: c in cols) for f in field_csvs]).drop_duplicates('source_id')
    G = G.set_index('source_id').reindex(base['source_id'].astype(np.int64))
    if G.ra.isna().any():
        raise SystemExit(f'masked export: {int(G.ra.isna().sum())} base-mode sources are not in the field csv(s)')
    N = len(G); ra, dec = G.ra.to_numpy(float), G.dec.to_numpy(float); Gm = G.gmag.to_numpy(float)
    sol = G.astrometric_params_solved.to_numpy(); six = sol == 95
    masked = set(np.asarray(ex['masked_source_id']).astype(np.int64).tolist()); n_on_mask = int(sum(int(i) in masked for i in base['source_id']))
    # ── projection of the inducing-point field to the sources (M3: amplitude x K_xZ K_ZZ^-1 f_Z); pop order (plx, pmra, pmdec) ──
    W3, fitc = _fitc_remainder(cal, zra, zde, ra, dec, Gm, sol)                   # (N, 3, 3nz): amplitude x K_xZ K_ZZ^-1, gaia_v3 order
    # Component order: gaia_v3 works per point in (pmra, pmdec, plx) = the solver's v[2:5] order; the export's draws_gp_sys_Z are in the
    # same order (verified below: the exported centroid draws must be reproduced from draws_gp_sys_Z with the kernel; the handoff's M3
    # wording "plx, pmra, pmdec" is not what the file holds, 2026-11-07).
    cen = np.asarray(meta_ex['mask_centroid_radec'], float)
    uZ = GV3._unit(zra, zde); KZZ = GV3.smooth_cov(cal, uZ, uZ).reshape(3 * nz, 3 * nz) + 1e-12 * np.eye(3 * nz); LZZ = np.linalg.cholesky(KZZ)
    Kc = GV3.smooth_cov(cal, GV3._unit([cen[0]], [cen[1]]), uZ).reshape(3, 3 * nz); Wc = np.linalg.solve(LZZ.T, np.linalg.solve(LZZ, Kc.T)).T
    dev = float(np.abs(fZ @ Wc.T - np.asarray(ex['draws_gp_sys_mask_centroid'], float)).max())
    if dev > 1e-9:
        raise SystemExit(f'masked export: the centroid field draws are not reproduced from draws_gp_sys_Z (max |diff| {dev:.2e}): component order / kernel mismatch')
    blocks = []; names = []; theta = []
    B_gp = W3; blocks.append(B_gp); names += [f'fZ{j}' for j in range(3 * nz)]; theta.append(fZ)
    if '6p' in terms:
        B6 = np.zeros((N, 3, 2)); B6[six, 0, 0] = 1.0; B6[six, 1, 1] = 1.0
        blocks.append(B6); names += ['d6_ra', 'd6_dec']; theta.append(np.asarray(ex['draws_delta_pm_6p'], float))
    ncol = 0
    if 'trends' in terms:
        gref = float(meta_ex.get('mag_trend_ref_G', G_TREND_REF)); cref = float(meta_ex['colour_ref'])
        dG = np.where(np.isfinite(Gm), Gm, gref) - gref
        Bg = np.zeros((N, 3, 2)); Bg[:, 0, 0] = dG; Bg[:, 1, 1] = dG
        blocks.append(Bg); names += ['gamma_ra', 'gamma_dec']; theta.append(np.asarray(ex['draws_mag_trend_gamma'], float))
        c = usable_colour(G, True); has = np.isfinite(c); ncol = int((~has).sum())
        dc = np.where(has, np.clip(c, *COLOUR_CLIP) - cref, 0.0)
        Be = np.zeros((N, 3, 2)); Be[:, 0, 0] = dc; Be[:, 1, 1] = dc
        blocks.append(Be); names += ['eta_ra', 'eta_dec']; theta.append(np.asarray(ex['draws_colour_trend_eta'], float))
        if ncol and 'draws_nocolour_offset' in ex.files:
            Bn = np.zeros((N, 3, 2)); Bn[~has, 0, 0] = 1.0; Bn[~has, 1, 1] = 1.0
            blocks.append(Bn); names += ['dnc_ra', 'dnc_dec']; theta.append(np.asarray(ex['draws_nocolour_offset'], float))
    B = np.concatenate(blocks, axis=2); th = np.concatenate(theta, axis=1)
    tb = th.mean(0); St = np.atleast_2d(np.cov(th, rowvar=False))
    M = B @ tb
    w, U = np.linalg.eigh(St); o = np.argsort(w)[::-1]; w, U = np.clip(w[o], 0, None), U[:, o]
    K = max(int(np.searchsorted(np.cumsum(w) / max(w.sum(), 1e-300), TRACE_FRAC) + 1), 1)
    Wf = (B @ U) * np.sqrt(w * inflate)[None, None, :]
    W = Wf[:, :, :K]
    R = fitc + np.einsum('nik,njk->nij', Wf[:, :, K:], Wf[:, :, K:]); R = 0.5 * (R + np.transpose(R, (0, 2, 1)))
    # ── the joint (mu_dwarf, field) posterior for the pop-fit stage (M4.3): mu vs the whitened kept modes ─────────────────────
    mu = np.asarray(ex['draws_mu_dwarf'], float)[:, :2]                            # (S, 2) pmra, pmdec at the centre / G 20 / colour_ref
    zw = ((th - tb) @ U[:, :K]) / np.sqrt(np.maximum(w[:K], 1e-300) * inflate)     # whitened coefficients of the kept modes (S, K)
    C_mu = np.atleast_2d(np.cov(mu, rowvar=False)) * inflate
    C_muz = np.einsum('si,sk->ik', mu - mu.mean(0), zw) / (S - 1)                   # (2, K): cov(mu, z) with z ~ N(0, I)
    out_npz = Path(out_npz); out_npz.parent.mkdir(parents=True, exist_ok=True)
    m6 = M[six].mean(0) if six.any() else np.full(3, np.nan); m5 = M[~six].mean(0) if (~six).any() else np.full(3, np.nan)
    meta = dict(model=bmeta['model'], modes_version=bmeta['modes_version'], popfit_prior=True, masked_export=True, calibration=bmeta['calibration'],
                sha256_calibration=bmeta['sha256_calibration'], base_modes=Path(base_npz).name, sha256_base_modes=_sha(base_npz),
                export=str(Path(export_npz).resolve()), sha256_export=_sha(export_npz), export_meta=meta_ex,
                n_draws=S, terms=list(terms), inflate=inflate, n_inducing=int(nz), K=K, n_params=int(B.shape[2]),
                trace_fraction=float(np.cumsum(w)[K - 1] / w.sum()), n_sources=N, n_6p=int(six.sum()), n_no_colour=ncol,
                n_sources_on_mask=n_on_mask, verify_centroid_max_abs_dev=dev, param_names=names[-8:], theta_mean_tail=[float(x) for x in tb[-8:]],
                theta_sd_tail=[float(x) for x in np.sqrt(np.diag(St))[-8:]], M_mean_6p=[float(x) for x in m6], M_mean_5p=[float(x) for x in m5],
                popfit_mu_mean=[float(x) for x in mu.mean(0)], popfit_mu_sd=[float(x) for x in np.sqrt(np.diag(C_mu))],
                field_csvs=[Path(f).name for f in field_csvs], sha256_field_csvs=[_sha(f) for f in field_csvs],
                code=_code(pkg), seconds_total=round(time.time() - t0, 1),
                created=datetime.datetime.now().isoformat(timespec='seconds'),
                **({} if pkg is None else dict(gaia_package=pkg.provenance(), gaia_package_key=pkg.key())),
                note='one owner of the QSOs (M4.2): no QSO-conditioned term of BP3M in this file; the pop-fit stage takes the joint (mu, z) prior '
                     'from popfit_mu_* with --mu_pop_prior_from_modes (M4.3)')
    np.savez(out_npz, source_id=base['source_id'], M=M, W=W, R=R, qso_excluded=base['qso_excluded'], model=np.array(bmeta['model']),
             z_ra=zra, z_dec=zde, calibration=np.array(bmeta['calibration']), sha256_calibration=np.array(bmeta['sha256_calibration']),
             created=np.array(meta['created']), meta=np.array(json.dumps(meta)),
             popfit_mu_mean=mu.mean(0), popfit_mu_cov=C_mu, popfit_mu_z_cov=C_muz)
    Path(str(out_npz) + '.json').write_text(json.dumps(meta, indent=1))
    if verbose:
        print(f'  masked-export modes {out_npz.name}: N {N:,} ({int(six.sum())} 6p, {ncol} without colour, {n_on_mask} on the mask list); terms {terms}; '
              f'inflate {inflate:g}; {S} draws; K = {K} of {B.shape[2]} ({meta["trace_fraction"]:.5f}); mean shift 6p ({m6[0]:+.4f}, {m6[1]:+.4f}) '
              f'5p ({m5[0]:+.4f}, {m5[1]:+.4f}) mas/yr; mu_dwarf ({mu.mean(0)[0]:+.4f} +- {np.sqrt(C_mu[0, 0]):.4f}, {mu.mean(0)[1]:+.4f} +- '
              f'{np.sqrt(C_mu[1, 1]):.4f}); |corr(mu, z)| max {np.abs(C_muz / np.sqrt(np.diag(C_mu))[:, None]).max():.2f}; {meta["seconds_total"]} s', flush=True)
    return out_npz


def masked_modes_path(base_npz, inflate, terms):
    tag = ''.join(t[0] for t in ALL_TERMS if t in terms)
    return Path(base_npz).with_name(Path(base_npz).stem + f'_maskedpf_{tag}_x{float(inflate):g}.npz')


def ensure_masked_export_modes(base_npz, field_csvs, export_npz, model, inflate=1.0, terms=ALL_TERMS, verbose=True):
    out = masked_modes_path(base_npz, inflate, terms); side = Path(str(out) + '.json')
    if out.exists() and side.exists():
        m = json.loads(side.read_text())
        if (m.get('sha256_base_modes') == _sha(base_npz) and m.get('sha256_export') == _sha(export_npz) and m.get('terms') == list(terms)
                and float(m.get('inflate', -1)) == float(inflate) and m.get('model') == _base_model(base_npz) and m.get('gaia_package_key') == _pkg_key(model)):
            if verbose:
                print(f'  masked-export modes: reusing {out.name} (K = {m["K"]}, mean shift 6p {np.round(m["M_mean_6p"][:2], 4)} mas/yr)', flush=True)
            return out
    return build_masked_export_modes(base_npz, field_csvs, export_npz, out, model, inflate=inflate, terms=terms, verbose=verbose)
