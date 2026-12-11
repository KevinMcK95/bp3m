"""roman_wfi -- THE Roman-specific pieces of the calib_joint_1209 build (coordinator 12-09 (b): keep the solver telescope-agnostic,
isolate the Roman pieces in one place).  Everything Roman-WFI-specific that the generic solver (jsolve.py) needs lives here:
  * SCA layout: 18 SCAs WFI01..18, 4088 x 4088 px, 0-based x_psf / y_psf;
  * the static BASELINE pixel -> focal plane map: the pinned detector -> v2v3 distortion of the BAM-0012 group (one fixed reference
    _wcs.asdf per SCA, j05_extract.REF_DS) + gnomonic about the WFI V-frame centre V0 (j05_extract.vframe_centre);
  * reference-file groups: BAM 0009 (M13 epoch 1, CAR-912, own distortion files) -> fitted delta block 'e1'; BAM 0012 = baseline;
  * the WFI07 central bad-pixel hole mask (applied at extraction, j05_extract.wfi07_bad);
  * the clean-source rule (j05_extract docstring) and the provenance pin (roman/scripts/roman_provenance.py, pin v1_1209).
Extraction (j05_extract.py) predates this module and keeps its own definitions; this module imports them (no second copy)."""
import numpy as np
from pathlib import Path
import j05_extract as J

N_SCA = 18
NPIX = 4088
FILTERS = ['F062', 'F087', 'F106', 'F129', 'F146', 'F158', 'F184', 'F213']
REF_FILT = 'F146'                     # 'F146 first': the shared camera map is the F146 map; other filters carry deltas
BAM_BASE = 'roman_wfi_bam_0012.asdf'
BAM_DELTA = {'roman_wfi_bam_0009.asdf': 'e1'}       # reference-file groups that get their own fitted delta terms
PROVENANCE_PIN = 'v1_1209'
# Native Roman colour (no Gaia colour / magnitude is ever a model input).  Exact definition (written into the product JSON):
COLOUR = dict(name='F087-F146', blue='F087', red='F146',
              definition='c = mean(mag_F087) - mean(mag_F146) over the star\'s detections (mag = -2.5 log10(psf_flux / nJy) + 31.4, AB, '
                         'clean rows only) in the same star key; star key = Gaia DR4 source_id (all sets) or the Roman-only key of one '
                         'calibration group (set, role, epoch window); unweighted means; the same value is used for every detection of the star',
              default='no colour (either filter missing): colour term = 0 (hat basis anchored at C0, rows without colour carry 0)')
CEN = J.CEN


def jpix_sca():
    """(18, 2, 2) d(fx, fy)/d(x, y) [arcsec / px] at each SCA centre under the baseline (central differences, 1 px)."""
    V0 = J.vframe_centre(); out = np.zeros((N_SCA, 2, 2))
    for d in range(1, N_SCA + 1):
        t, _ = J.baseline(d)
        def f(x, y):
            a, b = t(np.atleast_1d(x), np.atleast_1d(y)); u, v = J.gnom(a / 3600.0, b / 3600.0, V0[0] / 3600.0, V0[1] / 3600.0)
            return np.r_[u, v] * 3600.0
        out[d - 1, :, 0] = (f(CEN + 1, CEN) - f(CEN - 1, CEN)) / 2; out[d - 1, :, 1] = (f(CEN, CEN + 1) - f(CEN, CEN - 1)) / 2
    return out


def jpix_rows(det, x, y):
    """(n, 2, 2) d(fx, fy)/d(x, y) [arcsec / px] at each row's own pixel (central differences, 0.5 px) under the baseline."""
    V0 = J.vframe_centre(); out = np.zeros((len(x), 2, 2)); det = np.asarray(det)
    for d in np.unique(det):
        m = det == d; t, _ = J.baseline(int(d)); xx, yy = np.asarray(x)[m], np.asarray(y)[m]
        def f(a, b):
            v2, v3 = t(a, b); u, v = J.gnom(v2 / 3600.0, v3 / 3600.0, V0[0] / 3600.0, V0[1] / 3600.0)
            return np.c_[u, v] * 3600.0
        out[m, :, 0] = (f(xx + 0.5, yy) - f(xx - 0.5, yy)); out[m, :, 1] = (f(xx, yy + 0.5) - f(xx, yy - 0.5))
    return out


def focal(det, x, y):
    """baseline focal-plane (fx, fy) [arcsec] of detector pixels (same transform as j05 extract / jpix_rows)."""
    V0 = J.vframe_centre(); t, _ = J.baseline(int(det)); v2, v3 = t(np.asarray(x, float), np.asarray(y, float))
    u, v = J.gnom(v2 / 3600.0, v3 / 3600.0, V0[0] / 3600.0, V0[1] / 3600.0)
    return np.c_[u, v] * 3600.0


def gauge_grid(ng=9):
    """grid for jsolve.gauge_prior: ng x ng points on every SCA, baseline focal plane, M = d(fx,fy)/d(x,y) in mas per px."""
    g = np.linspace(100, NPIX - 100, ng); xx, yy = np.meshgrid(g, g); xx, yy = xx.ravel(), yy.ravel(); k = len(xx)
    det = np.repeat(np.arange(1, N_SCA + 1), k); x = np.tile(xx, N_SCA); y = np.tile(yy, N_SCA)
    F = np.vstack([focal(d, xx, yy) for d in range(1, N_SCA + 1)])
    return dict(sca=det - 1, x=x, y=y, phx=np.zeros(len(x)), phy=np.zeros(len(x)), fx=F[:, 0], fy=F[:, 1], M=jpix_rows(det, x, y) * 1000.0)


E1REF = 'e1ref_1209a'           # j13: pinned BAM 0009 (M13 E1, F146 WCS files) minus BAM 0012 detector->v2v3, focal-plane 6p removed
_E1 = {}


def e1ref_dpix(det, x, y):
    """reference-file e1 pattern in detector pixels (dx, dy) to ADD to (x, y) of BAM-0009 detections so that the BAM-0012 baseline maps
    them like their own reference files do (up to a focal-plane-wide 6p, which the per-exposure affine carries).  Cubic interpolation
    on the j13 17 x 17 grid per SCA (grid spans x, y in [4, 4083]; clamped outside)."""
    from scipy.interpolate import RegularGridInterpolator
    if not _E1:
        z = np.load(Path(__file__).resolve().parent.parent / 'e1ref' / f'{E1REF}.npz')
        gx = np.unique(z['x']); ng = len(gx); dF = z['e1_minus_base_dF']; D = z['e1_minus_base_det']
        for d in range(1, N_SCA + 1):
            m = D == d; X = z['x']; Y = z['y']
            Jp = jpix_rows(np.full(m.sum(), d), X, Y)                          # arcsec / px
            dp = np.linalg.solve(Jp, (dF[m] / 1000.0)[:, :, None])[:, :, 0]     # px
            _E1[d] = [RegularGridInterpolator((gx, gx), dp[:, a].reshape(ng, ng), method='cubic') for a in (0, 1)]   # (y, x) order
    det = np.asarray(det); out = np.zeros((len(det), 2))
    for d in np.unique(det):
        m = det == d; pts = np.c_[np.clip(np.asarray(y)[m], 4, 4083), np.clip(np.asarray(x)[m], 4, 4083)]
        out[m, 0] = _E1[int(d)][0](pts); out[m, 1] = _E1[int(d)][1](pts)
    return out


def baseline_record():
    """per-SCA reference file names of the baseline (for the product JSON)."""
    V0 = J.vframe_centre()
    return dict(vframe_centre_v2v3_arcsec=list(V0), reference_wcs=[J.REF_DS.format(d) for d in range(1, N_SCA + 1)],
                distortion=[J.baseline(d)[1] for d in range(1, N_SCA + 1)], bam=BAM_BASE)


# 12-11 (v3_1211b): e1ref reduced to its per-SCA 6p part.  The non-6p part (3-5 mas per SCA) of the BAM 0009 - BAM 0012 reference-file
# difference duplicates the static distortion that cam / fdel learn against BAM 0012 (diagnostic j22, gates/e1var_full_1211_cells.csv).
# sixp(det) = least-squares (1, u, v) per axis of e1ref_dpix on a 33 x 33 grid x, y in [4, 4083], u = (x - 2043.5) / 2044, v likewise.
_E1S = {}


def e1ref_sixp_coef(det):
    d = int(det)
    if d not in _E1S:
        g = np.linspace(4, 4083, 33); gx, gy = [a.ravel() for a in np.meshgrid(g, g)]
        V = e1ref_dpix(np.full(len(gx), d), gx, gy); A = np.c_[np.ones(len(gx)), (gx - 2043.5) / 2044, (gy - 2043.5) / 2044]
        _E1S[d] = np.linalg.lstsq(A, V, rcond=None)[0]                       # (3, 2): rows 1, u, v; columns dx, dy [px]
    return _E1S[d]


def e1ref_sixp_dpix(det, x, y):
    """per-SCA 6p part of e1ref_dpix (px): the e1 reference-file term of products with e1_reference.mode == 'sixp'."""
    det = np.asarray(det); x = np.asarray(x, float); y = np.asarray(y, float); out = np.zeros((len(det), 2))
    for d in np.unique(det):
        m = det == d; out[m] = np.c_[np.ones(m.sum()), (x[m] - 2043.5) / 2044, (y[m] - 2043.5) / 2044] @ e1ref_sixp_coef(d)
    return out
