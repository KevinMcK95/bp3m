"""Deterministic basis GDC correction (hst_dist_corr/ml/basis_fit.py, chain basis3e) evaluated per detection at
catalog-load time -- the basis sibling of pos_corr_model.PosCorrModel, same hook: corrected = x_gdc - f.

A model directory holds, per instrument/detector/filter, basis_<INST>_<DET>_<FILTER>_<tag>.json (spec) and .npz
(coefficients) written by hst_dist_corr/ml/basis_train.py, plus normalization.json (inst_mag0 per key/filter).
f includes EVERYTHING the model learned (user 2026-09-30): static surfaces, magnitude surface, the mean linear
terms vs time, CTE, pixel phase, era corrections and the orbit-conditioned per-image linear terms -- nothing is
left for the per-image alignment to rediscover, so BP3M's per-image priors can be as tight as the residual widths.

Inputs, all HST-side: raw x, y (pypass catalog), chip (ext 1/4), instrumental mag, local sky, epoch (header),
and the exposure's orbit geometry from its JIT file (Latitude/Longitude track + Sun; zero if absent).
Re-implements the trainer's design matrices in numpy/scipy (no dependence on the research repo).
"""
from __future__ import annotations
import glob
import re, json, os
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.interpolate import BSpline

AX, AY = 2048.0, 1024.0
ORBIT_FEATURES = ['cos_th', 'sin_th', 'cos_2th', 'sin_2th', 'shadow', 'first_vf', 't_in_visit_h', 'va_tot_ppm', 'va_drift_ppm']
ORBIT_SCALE = {'t_in_visit_h': 1 / 3.0, 'va_tot_ppm': 1 / 100.0, 'va_drift_ppm': 1 / 10.0}
INSTALL = {'ACS/WFC': 2002.2, 'WFC3/UVIS': 2009.4}
HDR_KEYS0 = ('EXPSTART', 'EXPEND', 'EXPTIME', 'INSTRUME', 'DETECTOR', 'FILTER', 'FILTER1', 'FILTER2', 'ASN_ID', 'RA_TARG', 'DEC_TARG', 'ROOTNAME')
HDR_KEYS1 = ('CRVAL1', 'CRVAL2')


# ---------------------------------------------------------------- design (port of basis_fit) ----
def _bspl_1d(u, lo, hi, h, k=3):
    nint = max(1, int(round((hi - lo) / h))); t = np.linspace(lo, hi, nint + 1); t = np.r_[[lo] * k, t, [hi] * k]
    D = BSpline.design_matrix(np.clip(u, lo, hi - 1e-9), t, k).tocsr()
    return D.indices.reshape(-1, k + 1), D.data.reshape(-1, k + 1), len(t) - k - 1


class _Surface:
    def __init__(self, h):
        self.h = h; _, _, self.nx = _bspl_1d(np.array([0.0]), 0, 4096, h); _, _, self.ny = _bspl_1d(np.array([0.0]), 0, 2048, h); self.n = self.nx * self.ny
    def rows(self, x, y):
        ix, vx, _ = _bspl_1d(x, 0, 4096, self.h); iy, vy, _ = _bspl_1d(y, 0, 2048, self.h)
        return (ix[:, :, None] * self.ny + iy[:, None, :]).reshape(len(x), -1), (vx[:, :, None] * vy[:, None, :]).reshape(len(x), -1)


class _TimeLin:
    def __init__(self, spans, knot_yr, fit_ranges):
        self.bounds = [tuple(s) for s in spans]; spans = [tuple(r) for r in fit_ranges] if fit_ranges else self.bounds
        self.sets = [(lo, hi, _bspl_1d(np.array([lo]), lo, hi, knot_yr)[2]) for lo, hi in spans]
        self.knot_yr = knot_yr; self.nt = sum(nb for _, _, nb in self.sets); self.terms = [(1, 'x'), (1, 'y'), (4, 'x'), (4, 'y'), (4, '1')]; self.n = len(self.terms) * self.nt
    def rows(self, x, y, chip, yr):
        n = len(x); I, J, V = [], [], []; base = 0
        cut = [b[1] for b in self.bounds[:-1]]; span_of = np.searchsorted(np.asarray(cut), yr, side='right') if len(self.sets) > 1 else np.zeros(n, int)
        for isp, (lo, hi, nb) in enumerate(self.sets):
            m = span_of == isp
            if m.any():
                r = np.where(m)[0]; idx, val, _ = _bspl_1d(np.clip(yr[m], lo, hi), lo, hi, self.knot_yr)
                for k, (c, term) in enumerate(self.terms):
                    mc = chip[r] == c
                    if not mc.any(): continue
                    rr = r[mc]; u = {'x': (x[rr] - 2048) / 2048, 'y': (y[rr] - 1024) / 1024, '1': np.ones(len(rr))}[term]
                    I.append(np.repeat(rr, idx.shape[1])); J.append((idx[mc] + base + k * self.nt).ravel()); V.append((val[mc] * u[:, None]).ravel())
            base += nb
        if not I: return sp.csr_matrix((n, self.n))
        return sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(n, self.n))


def _readout(x, y, chip):
    return ((np.where(chip == 1, y, 2048 - y) / 2048, np.where(chip == 1, 1.0, -1.0)), (np.minimum(x, 4096 - x) / 2048, np.where(x < 2048, 1.0, -1.0)))


class _CTEPar:
    def __init__(self, alpha, gamma, time_order, t_install, dm_ref=4.0, sky_ref=10.0, serial=True):
        # gamma may be a list (one coefficient set per sky exponent; GDC v7c, 2026-10-19); serial=False: parallel term only.
        # Scalar gamma + serial=True reproduces the original column layout exactly (ml/basis_fit.CTEPar mirrors this).
        self.alphas = list(alpha) if np.ndim(alpha) else [alpha]; self.gammas = list(gamma) if np.ndim(gamma) else [gamma]
        self.gamma, self.dm_ref, self.sky_ref, self.serial = gamma, dm_ref, sky_ref, bool(serial)
        self.time_order, self.t_install = time_order, t_install; self.nt = 1 if time_order < 0 else time_order + 1
        self.n = (2 if self.serial else 1) * self.nt * len(self.alphas) * len(self.gammas)
    def rows(self, c):
        x, y, chip, t, dm = c['x'], c['y'], c['chip'], c['t'], c['dm']; n = len(x)
        sky = np.full(n, self.sky_ref) if c.get('lsky') is None else 10 ** np.nan_to_num(c['lsky'], nan=1.0)
        skr = np.clip(sky, 0.1, None) / self.sky_ref; dmc = np.clip(dm, -3, 8) - self.dm_ref
        tf = [np.clip((t * 10.0 + 2016.0 - self.t_install) / 10.0, 0, None)] if self.time_order < 0 else [t ** i for i in range(self.nt)]
        dirs = _readout(x, y, chip) if self.serial else _readout(x, y, chip)[:1]
        return sp.csr_matrix(np.column_stack([sg * d * 10 ** (0.4 * al * dmc) * skr ** (-gm) * f for d, sg in dirs for al in self.alphas for gm in self.gammas for f in tf]))


def _amp(x, chip):
    """amplifier index 0..3 = A, B, C, D: ext 4 (top chip, reads at y_chip 2048) x < 2048 -> A, >= 2048 -> B; ext 1 -> C, D."""
    return np.where(chip == 4, 0, 2) + (x >= 2048)


class _CTEParAmp(_CTEPar):
    """2026-11-26 (user: per amplifier, by effect properties): _CTEPar with one coefficient set PER AMPLIFIER (A, B, C, D) instead of
    one set shared by the four amplifiers with only the readout sign flipped (FLC residual CTE differs by amplifier, short-vs-long
    edge test explen_test/amp_distance_fit.py).  Same column function (sign x distance x flux power x sky power x time), masked to
    the row's amplifier; layout [amp][direction][alpha][gamma][time].  No per-amplifier offsets (no physical offset between amps)."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.n_amp1 = self.n; self.n = 4 * self.n_amp1
    def rows(self, c):
        R = super().rows(c).toarray(); a = _amp(c['x'], c['chip']); out = np.zeros((len(a), self.n))
        for k in range(4):
            m = a == k; out[m, k * self.n_amp1:(k + 1) * self.n_amp1] = R[m]
        return sp.csr_matrix(out)


class _DmUniform:
    """2026-11-26 OPTIONAL (spec 'dm_uniform': list of alpha; off unless set): per-chip uniform flux-dependent shift
    f(dm) = 10^(0.4 alpha (dm - dm_ref)) - 10^(0.4 alpha (0 - dm_ref)) (zero at dm = 0), no spatial or readout dependence.
    CAUTION: a uniform magnitude term is the one most able to absorb a Gaia magnitude-dependent position systematic."""
    def __init__(self, alphas, dm_ref=4.0): self.alphas = list(alphas); self.dm_ref = dm_ref; self.n = 2 * len(self.alphas)
    def rows(self, c):
        dmc = np.clip(c['dm'], -3, 8) - self.dm_ref; c4 = c['chip'] == 4; out = np.zeros((len(dmc), self.n)); na = len(self.alphas)
        for i, al in enumerate(self.alphas):
            f = 10 ** (0.4 * al * dmc) - 10 ** (0.4 * al * (-self.dm_ref)); out[~c4, i] = f[~c4]; out[c4, na + i] = f[c4]
        return sp.csr_matrix(out)


class _Phase:
    def __init__(self, K): self.K = K; self.nf = (2 * K + 1) ** 2 - 1; self.n = 2 * self.nf
    def rows(self, c):
        n = len(c['x'])
        if c.get('phx') is None: return sp.csr_matrix((n, self.n))
        px = 2 * np.pi * c['phx']; py = 2 * np.pi * c['phy']
        fx = [np.ones(n)] + [f(k * px) for k in range(1, self.K + 1) for f in (np.cos, np.sin)]; fy = [np.ones(n)] + [f(k * py) for k in range(1, self.K + 1) for f in (np.cos, np.sin)]
        F = np.column_stack([a * b for i, a in enumerate(fx) for j, b in enumerate(fy) if i or j]); out = np.zeros((n, self.n)); c4 = c['chip'] == 4
        out[~c4, :self.nf] = F[~c4]; out[c4, self.nf:] = F[c4]; return sp.csr_matrix(out)


class _OrbitLin:
    def __init__(self, features): self.features = list(features); self.n = 3 * len(self.features)
    def rows(self, c):
        n = len(c['x'])
        if c.get('z') is None: return sp.csr_matrix((n, self.n))
        xp = (c['x'] - 2048) / 2048; yp = (c['y'] - 1024) / 1024; c4 = (c['chip'] == 4).astype(float); Z = c['z']
        return sp.csr_matrix(np.column_stack([b * Z[:, k] for k in range(Z.shape[1]) for b in (xp, yp, c4)]))


class _EraDelta:
    def __init__(self, bounds, h): self.bounds = list(bounds); self.S = _Surface(h); self.ne = len(self.bounds) + 1; self.n = self.ne * 2 * self.S.n
    def rows(self, c):
        x, y, chip, t = c['x'], c['y'], c['chip'], c['t']; n = len(x); yr = t * 10.0 + 2016.0
        era = np.searchsorted(np.asarray(self.bounds), yr, side='right'); idx, val = self.S.rows(x, y); col0 = (era * 2 + (chip == 4)) * self.S.n
        return sp.csr_matrix((val.ravel(), (np.repeat(np.arange(n), idx.shape[1]), (idx + col0[:, None]).ravel())), shape=(n, self.n))


class _Model:
    """column layout identical to basis_fit.Model: [S1|S4|M1|M4|TimeLin|extras...]"""
    def __init__(self, spec):
        self.S, self.M = _Surface(spec['h']), _Surface(spec['hm']); self.blocks = []; off = 0
        for name, s in (('S', self.S), ('M', self.M)):
            for c in (1, 4): self.blocks.append((name, c, off, s)); off += s.n
        self.timelin = _TimeLin(spec['spans'], spec['knot_yr'], spec.get('fit_ranges')); self.tl_off = off; off += self.timelin.n
        self.extras = []
        if spec.get('cte'):     # 11-26: spec 'cte_amp' = one CTE coefficient set per amplifier (absent/False = the shared set, unchanged)
            a_, g_, to_ = (list(spec['cte']) + [2])[:3]
            self.extras.append((_CTEParAmp if spec.get('cte_amp') else _CTEPar)(a_, g_, to_, INSTALL.get(spec.get('key')), serial=spec.get('cte_serial', True)))
        if spec.get('phase_K'): self.extras.append(_Phase(spec['phase_K']))
        if spec.get('orbit_features'): self.extras.append(_OrbitLin(spec.get('orbit_feature_list', ORBIT_FEATURES)))
        if spec.get('era_delta'): self.extras.append(_EraDelta(spec['era_delta']['bounds'], spec['era_delta'].get('h', 512.0)))
        if spec.get('dm_uniform'): self.extras.append(_DmUniform(spec['dm_uniform']))      # 11-26 optional, appended last (off by default)
        self.extra_off = []
        for b in self.extras: self.extra_off.append(off); off += b.n
        self.ncol = off
    def design(self, x, y, chip, t, dm, lsky=None, phx=None, phy=None, z=None, pin=True):
        n = len(x); I, J, V = [], [], []
        for name, c, off, s in self.blocks:
            m = chip == c
            if not m.any(): continue
            r = np.where(m)[0]; idx, val = s.rows(x[m], y[m]); w = 1.0 if name == 'S' else dm[m][:, None]
            I.append(np.repeat(r, idx.shape[1])); J.append((idx + off).ravel()); V.append((val * w).ravel())
        A = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(n, self.ncol))
        TL = self.timelin.rows(x, y, chip, t * 10.0 + 2016.0)
        A = A + sp.hstack([sp.csr_matrix((n, self.tl_off)), TL, sp.csr_matrix((n, self.ncol - self.tl_off - TL.shape[1]))]).tocsr()
        ctx = dict(x=x, y=y, chip=chip, t=t, dm=dm, lsky=lsky, phx=phx, phy=phy, z=z)
        for b, o in zip(self.extras, self.extra_off):
            R = b.rows(ctx); A = A + sp.hstack([sp.csr_matrix((n, o)), R, sp.csr_matrix((n, self.ncol - o - b.n))]).tocsr()
        if pin: A = A - self.design(np.full(n, AX), np.full(n, AY), np.ones(n, int), t, np.zeros(n), pin=False)
        return A.tocsr()


# ---------------------------------------------------------------- orbit features from the JIT file ----
def orbit_features(hdr, jit_path, first_vf=1.0, t_in_visit_h=0.0, pick=None):
    """9 scaled features for this exposure (zeros if the JIT track is unavailable). first_vf / t_in_visit_h
    need the visit context; the loader passes them when it has all exposures of the visit, else the defaults.
    pick(seconds, lat, lon) -> the three samples to use (None: no track); without it the first, middle and last one, good or not
    (bp3m.orbit_table passes orbit_table.good_samples; the velocity then comes from orbit_table.hst_velocity)."""
    z = np.zeros(len(ORBIT_FEATURES))
    try:
        from astropy.io import fits
        import astropy.units as u
        from astropy.time import Time
        from astropy.coordinates import EarthLocation, get_sun, get_body_barycentric_posvel
        root = str(hdr.get('ROOTNAME', ''))[:8].lower()
        with fits.open(jit_path, memmap=True) as hd:
            ext = None
            for i in range(1, len(hd)):
                if str(hd[i].header.get('EXPNAME', '')).lower()[:8] == root: ext = i; break
            if ext is None: return z, False
            d = hd[ext].data
            if d is None or len(d) < 3: return z, False
            lat = np.asarray(d['Latitude'], float); lon = np.asarray(d['Longitude'], float)
            if pick is not None: sec = np.asarray(d['Seconds'], float)
        t0 = float(hdr['EXPSTART']); t1 = float(hdr['EXPEND']); tm = 0.5 * (t0 + t1); m = len(lat) // 2; a, e = 0, len(lat) - 1; T = (t1 - t0) * 86400
        if pick is not None:
            k = pick(sec, lat, lon)
            if k is None: return z, False
            a, m, e = k; t0, tm, t1 = [t0 + sec[i] / 86400 for i in k]      # the samples' own times (seconds since EXPSTART): start, middle and end of a 10 s exposure can be seconds away from them
        def eci(la, lo, mjd):
            g = EarthLocation.from_geodetic(lo * u.deg, la * u.deg, 530.0 * u.km).get_gcrs(Time(mjd, format='mjd'))
            return np.array([g.cartesian.x.to_value(u.km), g.cartesian.y.to_value(u.km), g.cartesian.z.to_value(u.km)])
        r0, rm, r1 = eci(lat[a], lon[a], t0), eci(lat[m], lon[m], tm), eci(lat[e], lon[e], t1)
        s = get_sun(Time(tm, format='mjd')).cartesian; s = np.array([s.x.value, s.y.value, s.z.value]); s /= np.linalg.norm(s)
        psi = lambda r: np.degrees(np.arccos(np.clip(np.dot(r / np.linalg.norm(r), s), -1, 1)))
        th = np.deg2rad(psi(rm) if psi(r1) > psi(r0) else 360 - psi(rm))
        along = np.dot(rm, s); perp = np.linalg.norm(rm - along * s); shadow = float((along < 0) and (perp < 6378.137))
        ra = np.deg2rad(float(hdr.get('CRVAL1', hdr.get('RA_TARG')))); de = np.deg2rad(float(hdr.get('CRVAL2', hdr.get('DEC_TARG'))))
        p = np.array([np.cos(de) * np.cos(ra), np.cos(de) * np.sin(ra), np.sin(de)])
        vr0 = (rm - r0) / max((tm - t0) * 86400, 0.5); vr1 = (r1 - rm) / max((t1 - tm) * 86400, 0.5); vh = 0.5 * (vr0 + vr1); dv = 0.5 * (vr1 - vr0)
        if pick is not None:
            from bp3m.orbit_table import hst_velocity
            vh, dv = hst_velocity(tm, r0, rm, r1, T)
        ve = get_body_barycentric_posvel('earth', Time(tm, format='mjd'))[1]; ve = np.array([ve.x.to_value('km/s'), ve.y.to_value('km/s'), ve.z.to_value('km/s')])
        c = 299792.458; va_tot = np.dot(ve + vh, p) / c * 1e6; va_drift = np.dot(dv, p) / c * 1e6 if pick is not None else (np.dot(vr1, p) - np.dot(vr0, p)) / 2 / c * 1e6
        if abs(va_tot) > 130 or abs(va_drift) > 30: va_tot = va_drift = 0.0
        vals = dict(cos_th=np.cos(th), sin_th=np.sin(th), cos_2th=np.cos(2 * th), sin_2th=np.sin(2 * th), shadow=shadow,
                    first_vf=float(first_vf), t_in_visit_h=float(t_in_visit_h), va_tot_ppm=va_tot, va_drift_ppm=va_drift)
        z = np.array([vals[f] * ORBIT_SCALE.get(f, 1.0) for f in ORBIT_FEATURES]); return z, True
    except Exception:
        if pick is not None: raise      # the orbit table: an error is not an exposure without a track
        return z, False


def find_jit(flc_path, hdr):
    """The exposure's JIT file under <field>/HST/mastDownload/HST/: <asn_id>/<asn_id>_jit.fits for associated
    exposures, <rootname>/<rootname[:8]>j_jit.fits for unassociated ones (ASN_ID = NONE), else any *_jit.fits in a
    directory starting with the visit id (the caller matches the extension by EXPNAME)."""
    root = str(hdr.get('ROOTNAME', '') or Path(flc_path).name[:9]).lower(); asn = str(hdr.get('ASN_ID', '') or '').lower()
    p = Path(flc_path).resolve(); mast = None
    for parent in p.parents:
        if (parent / 'mastDownload' / 'HST').is_dir(): mast = parent / 'mastDownload' / 'HST'; break
    if mast is None: return None
    cands = []
    if asn and asn != 'none': cands.append(mast / asn / f'{asn}_jit.fits')
    cands.append(mast / root / f'{root[:8]}j_jit.fits')
    for c in cands:
        if c.exists(): return c
    hits = sorted(glob.glob(str(mast / f'{root[:6]}*' / '*_jit.fits')))
    return Path(hits[0]) if hits else None


_CTX = {}   # mast root -> field orbit context (built once per process)


def visit_orbit_context(mast, visit):
    """12-22: field_orbit_context restricted to ONE visit (rootname[:6]): the same scan over the folders named <visit>* only.  An
    exposure's entries depend on its own visit alone (JIT tables sit in folders of their visit; first_vf / t_in_visit_h are per
    visit), so its values are those of the whole-field scan, which opened every JIT and FLC of the field in every process."""
    key = (str(mast), str(visit).lower())
    if key not in _CTX:
        _CTX[key] = _scan_orbit_context(str(mast), key[1] + '*', quiet=True)
    return _CTX[key]


def field_orbit_context(mast):
    """Per-field context for the orbit features, mirroring hst_dist_corr/ml/orbit_features.py:
    an index EXPNAME[:8] -> (jit_path, ext) over EVERY *_jit.fits under <mast> (an exposure's ASN_ID often names a
    product association whose JIT holds only part of the visit, so the header ASN alone misses ~20% of exposures), and
    the visit context first_vf (first exposure by EXPSTART of its visit x filter, only if it has a jitter track) and
    t_in_visit_h (hours since the visit's first exposure; 0 without a track).  Cached per process."""
    mast = str(mast)
    if mast not in _CTX: _CTX[mast] = _scan_orbit_context(mast, '*')
    return _CTX[mast]


def _scan_orbit_context(mast, pat, quiet=False):
    from astropy.io import fits
    jit_idx = {}
    for jp in sorted(glob.glob(os.path.join(mast, pat, '*_jit.fits'))):
        try:
            with fits.open(jp, memmap=True) as hd:
                for i in range(1, len(hd)):
                    nm = str(hd[i].header.get('EXPNAME', '')).lower()[:8]
                    if nm and nm not in jit_idx and hd[i].data is not None and len(hd[i].data) >= 3: jit_idx[nm] = (jp, i)
        except Exception:
            continue
    rows = []
    for fp in sorted(glob.glob(os.path.join(mast, pat, '*_flc.fits'))):
        try:
            h = fits.getheader(fp, 0)
        except Exception:
            continue
        root = str(h.get('ROOTNAME', os.path.basename(fp)[:9])).lower()
        f = h.get('FILTER')
        if not f:
            f1, f2 = str(h.get('FILTER1', '')), str(h.get('FILTER2', ''))
            f = f1 if (f1.startswith('F') and 'CLEAR' not in f1) else f2
        rows.append((root, root[:6], str(f), float(h.get('EXPSTART') or np.inf), root[:8] in jit_idx))
    rows.sort(key=lambda r: r[3])
    seen_vf, vmin, ctx = set(), {}, {}
    for root, visit, filt, t0, has in rows:
        vmin.setdefault(visit, t0)
        first = (visit, filt) not in seen_vf; seen_vf.add((visit, filt))
        ctx[root] = dict(first_vf=float(first and has), t_in_visit_h=((t0 - vmin[visit]) * 24.0 if has and np.isfinite(t0) else 0.0))
    n_has = sum(r[4] for r in rows)
    if not quiet: print(f"  pos_corr orbit context [{os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(mast))))}]: {len(rows)} FLCs, "
          f"{len(jit_idx)} exposures indexed from {len(set(v[0] for v in jit_idx.values()))} JIT files, "
          f"{n_has} FLCs with a jitter track ({len(rows) - n_has} without -> orbit terms at 0)", flush=True)
    return jit_idx, ctx


# ---------------------------------------------------------------- the applier ----
# 12-29 (audit review 467 item 3): the keys of a model json.  APPLIED change the correction; RECORD only document the fit (all keys of
# the 2,092 model files stored on 12-29).  A key in neither set stops the load: an older bp3m would otherwise leave a term out silently.
SPEC_APPLIED = frozenset("""key filter h hm spans knot_yr fit_ranges cte cte_amp cte_serial phase_K orbit_features orbit_feature_list
    era_delta dm_uniform dm_clamp_hi""".split())
SPEC_RECORD = frozenset("""chip_dc_pin copied_from copied_from_file dm_clamp_source gaia_inflation heldout_chi2_after heldout_chi2_before
    images_train jump_w lam n_train note orbit_sigma physical_prior_from physical_prior_note pool tau_x tau_y v10_mode v13cp_arm
    v13cp_decided_on v13cp_source""".split())


def _checked_model(spec, bx, by, where):
    """_Model(spec), after the checks that no key is unknown and that the coefficients fit the column layout."""
    unknown = sorted(set(spec) - SPEC_APPLIED - SPEC_RECORD)
    if unknown:
        raise ValueError(f'pos_corr_basis: {where}: unknown key(s) {", ".join(unknown)}: this bp3m does not know what they do to the '
                         f'correction (add them to SPEC_APPLIED or SPEC_RECORD)')
    unknown = sorted(set(spec.get('era_delta') or {}) - {'bounds', 'h', 'w'})     # w = the weight of its prior in the fit, not applied
    if unknown:
        raise ValueError(f'pos_corr_basis: {where}: unknown key(s) in era_delta: {", ".join(unknown)}')
    m = _Model(spec)
    if len(bx) != m.ncol or len(by) != m.ncol:
        raise ValueError(f'pos_corr_basis: {where}: {len(bx)} and {len(by)} coefficients, the layout has {m.ncol} columns')
    return m


class PosCorrBasis:
    def __init__(self, spec: str):
        """spec = 'DIR' (all basis_*.json in DIR), 'DIR:TAG', or 'DIR:TAG:noorbit' (orbit-conditioned terms left out;
        for tests of the rest of the correction while the orbit block is being validated)."""
        if '#' in str(spec):     # 11-27 (user): never drop a '#' suffix silently; the gauge wrapper is applied by make_pos_corr only
            raise ValueError(f'PosCorrBasis: spec {spec!r} carries a "#" suffix; load it through make_pos_corr (gauge wrapper)')
        spec, _, mlp_dir = str(spec).partition('+mlp:')   # 10-21 (GDC v8): 'DIR:TAG+mlp:RUN_DIR' adds the MLP residual g of ml/v8
        parts = str(spec).split(':'); d = parts[0]; tag = parts[1] if len(parts) > 1 else ''; self.use_orbit = not (len(parts) > 2 and parts[2] == 'noorbit')
        self.mlp = {}
        if mlp_dir:
            for jf in sorted(glob.glob(os.path.join(mlp_dir, 'mlp_*.json'))):
                if '_epoch' in os.path.basename(jf): continue
                jm = json.load(open(jf)); zm = np.load(jf[:-5] + '.npz'); nl = len([k for k in zm.files if k.startswith('W')])
                fv = int(jm.get('feat_version', 1))
                if fv not in _MLP_NF: raise ValueError(f'pos_corr_basis: {jf}: unknown MLP feature version {fv}')
                if int(jm.get('nf', _MLP_NF[fv])) != _MLP_NF[fv] or zm['W0'].shape[0] != _MLP_NF[fv] + len(jm['filters']):
                    raise ValueError(f'pos_corr_basis: {jf}: feature version {fv} expects {_MLP_NF[fv]} inputs + {len(jm["filters"])} filters, '
                                     f'the network has {zm["W0"].shape[0]}')
                if fv >= 2:     # 11-27 (v13 MLP): must be applied on the basis it was trained on (dir + tag)
                    bd, _, bt = str(jm['basis']).rpartition(':')
                    if os.path.realpath(bd) != os.path.realpath(d) or bt != tag:
                        raise ValueError(f'pos_corr_basis: MLP {jf} was trained on {jm["basis"]}, not on this basis {d}:{tag}')
                self.mlp[jm['det']] = (jm, [(zm[f'W{i}'], zm[f'b{i}']) for i in range(nl)])
            if not self.mlp: raise FileNotFoundError(f'pos_corr_basis: no mlp_*.json in {mlp_dir}')
        files = sorted(glob.glob(os.path.join(d, f'basis_*_{tag or "*"}.json')))
        if not files: raise FileNotFoundError(f'pos_corr_basis: no basis_*.json in {spec}')
        self.models = {}
        for f in files:
            s = json.load(open(f)); z = np.load(f[:-5] + '.npz')
            self.models[(s['key'], s['filter'])] = (_checked_model(s, z['bx'], z['by'], f), z['bx'], z['by'], s)
        normf = os.path.join(d, 'normalization.json')
        # 11-28 (audit H9): no normalization.json = no inst_mag0 -> dm = NaN -> a NaN correction on every row (silently, before).
        # Hard error: a basis model dir without it is incomplete (no legitimate run can use it).
        if not os.path.exists(normf):
            raise FileNotFoundError(f'pos_corr_basis: {d} has no normalization.json (inst_mag0 per key/filter); the correction '
                                    f'would be NaN for every row')
        self.mag0 = {k: v['inst_mag0'] for k, v in json.load(open(normf))['keys'].items()}
        self.dir = d
        self.last_status = None
        # 12-30 (audit reviews 485, 499): a model directory with orbit_table.csv carries the orbit values of every exposure, the ones it was
        # trained with; then they come from there and nowhere else (an exposure that is not in it is an error)
        from bp3m.orbit_table import NAME, load
        self.last_orbit = None
        self.orbit_table = load(os.path.join(d, NAME)) if os.path.exists(os.path.join(d, NAME)) else None

    @property
    def summary(self):
        return f'{len(self.models)} basis models from {self.dir}' + ('' if self.use_orbit else ' (orbit terms OFF)') + (f' + MLP residual for {sorted(self.mlp)}' if self.mlp else '') + ': ' + ', '.join(f'{k[0]}/{k[1]}' for k in sorted(self.models))

    @staticmethod
    def read_header(flc_path) -> dict:
        from astropy.io import fits
        with fits.open(flc_path, memmap=True) as hd:
            h0 = hd[0].header; h1 = hd[1].header if len(hd) > 1 else {}
        out = {k: h0.get(k) for k in HDR_KEYS0}
        for k in HDR_KEYS1:
            if h1.get(k) is not None: out[k] = h1.get(k)
        # 11-29 (decision 10): the catalogue's per-extension detector offsets decide the PHYSICAL chip (bp3m.chip_geometry)
        from bp3m.chip_geometry import read_offsets, catalog_path_of
        out['CHIP_Y_OFFSETS'] = read_offsets(catalog_path_of(flc_path))
        out['_flc_path'] = str(flc_path); return out

    def _filter(self, hdr):
        f = hdr.get('FILTER')
        if not f:
            f1, f2 = str(hdr.get('FILTER1', '')), str(hdr.get('FILTER2', ''))
            f = f1 if (f1.startswith('F') and 'CLEAR' not in f1) else f2
        return str(f)

    def orbit_row(self, hdr, orbit=None):
        """(9 scaled orbit features, ok) for one exposure: JIT track found through the field index (fallback: the
        header's ASN), visit context from the field unless `orbit` (dict first_vf, t_in_visit_h) overrides it.  With an orbit table in the
        model directory: the exposure's row of it.  What was used is kept in `last_orbit` (recorded per image in run_config.json)."""
        z, ok, src = self._orbit_row(hdr, orbit)
        self.last_orbit = dict(source=src, track=bool(ok), z=[float(v) for v in z]); return z, ok

    def _orbit_row(self, hdr, orbit=None):
        flc = str(hdr.get('_flc_path', '')); root = str(hdr.get('ROOTNAME', '') or os.path.basename(flc)[:9]).lower()
        if self.orbit_table is not None:
            row = dict(self.orbit_table.get(root)); row.update(orbit or {})
            return np.array([row[f] * ORBIT_SCALE.get(f, 1.0) for f in ORBIT_FEATURES]), bool(row['has_jitter']), f'table {self.orbit_table.sha256[:16]}'
        p = Path(flc).resolve(); mast = None
        for parent in p.parents:
            if (parent / 'mastDownload' / 'HST').is_dir(): mast = parent / 'mastDownload' / 'HST'; break
        jit, vctx = None, {}
        if mast is not None:
            jit_idx, ctx = visit_orbit_context(mast, root[:6])          # 12-22: this visit's files only
            hit = jit_idx.get(root[:8]); jit = hit[0] if hit else None; vctx = ctx.get(root, {})
        if jit is None: jit = find_jit(flc, hdr)
        kw = dict(vctx); kw.update(orbit or {})
        if jit is None: return np.zeros(len(ORBIT_FEATURES)), False, 'field'
        return (*orbit_features(hdr, jit, **{k: kw[k] for k in ('first_vf', 't_in_visit_h') if k in kw}), 'field')

    def bias(self, tbl, hdr, orbit=None):
        """(bias_x, bias_y) in GDC px per catalog row; corrected = x_gdc - bias.  orbit: optional dict(first_vf, t_in_visit_h)."""
        self.last_orbit = None         # 12-30 (audit review 500 item 2): never the values of the image before
        inst, det = str(hdr.get('INSTRUME')), str(hdr.get('DETECTOR')); key = f'{inst}/{det}'; filt = self._filter(hdr)
        mdl = self.models.get((key, filt))
        if mdl is None:
            # 11-28 (audit H9): unmapped key / filter -> image left uncorrected.  Not an error (mixed fields legitimately hold
            # filters / detectors without a model: ACS/WFC F555W, WFC3/IR, WFPC2); the loaders record it per image
            # (meta 'pos_corr_status') and run_config counts it ('pos_corr_status').
            self.last_status = 'unmapped'
            return None
        self.last_status = 'applied'
        if not np.isfinite(self.mag0.get(f'{key}/{filt}', np.nan)):
            raise ValueError(f'pos_corr_basis: {self.dir}/normalization.json has no inst_mag0 for {key}/{filt} although a model '
                             f'exists for it (the correction would be NaN)')
        model, bx, by, spec = mdl; n = len(tbl)
        if n == 0:                     # 12-30: a catalogue without a detection (27 images of two fields) has nothing to correct; no error
            return np.zeros(0), np.zeros(0)
        x = np.asarray(tbl['x'], float); y = np.asarray(tbl['y'], float)
        # 11-29 (decision 10): PHYSICAL chip and y_chip (a single-extension top-chip subarray has chip_ext 1); full frames unchanged
        from bp3m.chip_geometry import physical_chip
        chip, y_chip = physical_chip(key, tbl['chip_ext'] if 'chip_ext' in tbl.dtype.names else None, y, hdr.get('CHIP_Y_OFFSETS'))
        # 2026-11-26 (user): per-model faint clamp dm <= spec['dm_clamp_hi'] (the key's training-data limit; absent = the old cap 8);
        # the clamped dm also feeds the MLP residual, as in the training builder (hst_dist_corr/ml/v12j2b/src_l6/mlp_data_star_j2c.py).
        m0 = self.mag0.get(f'{key}/{filt}', np.nan); dm = np.clip(np.asarray(tbl['mag'], float) - m0, -3, min(8.0, float(spec.get('dm_clamp_hi', 8.0))))
        mjd = 0.5 * (float(hdr['EXPSTART']) + float(hdr.get('EXPEND') or hdr['EXPSTART'])); year = 2000.0 + (mjd - 51544.5) / 365.25
        t = np.full(n, (year - 2016.0) / 10.0)
        lsky = np.log10(np.clip(np.nan_to_num(np.asarray(tbl['sky'], float), nan=1.0), 0.1, None)) if 'sky' in tbl.dtype.names else None
        phx, phy = np.mod(x, 1.0), np.mod(y, 1.0)                                                   # as extract_header_frame
        z = None
        if spec.get('orbit_features') and self.use_orbit:
            zrow, ok = self.orbit_row(hdr, orbit)
            feats = spec.get('orbit_feature_list') or ORBIT_FEATURES; zrow = np.array([zrow[ORBIT_FEATURES.index(f)] for f in feats])
            z = np.tile(zrow, (n, 1))
        A = model.design(x, y_chip, chip, t, dm, lsky=lsky, phx=phx, phy=phy, z=z)
        fx, fy = A @ bx, A @ by
        mm = self.mlp.get(key)
        if mm is not None and filt in mm[0]['filters']:
            g = _mlp_residual(mm, filt, x, y_chip, chip, year, dm, lsky if lsky is not None else np.ones(n), z if z is not None else np.zeros((n, len(ORBIT_FEATURES))))
            fx = fx + g[:, 0]; fy = fy + g[:, 1]
        return fx, fy

    def area_mag(self, tbl, hdr, orbit=None, h=4.0):
        """magnitude term of this correction's pixel-area change (add to calibrated mags); see area_mag()."""
        return area_mag(lambda t: self.bias(t, hdr, orbit=orbit), tbl, h=h)


_MLP_NF = {1: 19, 2: 25}      # MLP input features per feature version (+ the filter one-hot)


def _mlp_amp_features(x, y_chip, chip):
    """Feature version 2 (v13 MLP, hst_dist_corr/ml/v13a/src_mlp/feat_v13.py): amplifier one-hot A-D (_amp), parallel readout
    distance (ext 1: y_chip, ext 4: 2048 - y_chip) / 2048 and serial readout distance min(x, 4096 - x) / 2048 (= _readout)."""
    n = len(x); a = _amp(x, chip); oh = np.zeros((n, 4)); oh[np.arange(n), a] = 1.0
    return np.column_stack([oh, np.where(chip == 1, y_chip, 2048.0 - y_chip) / 2048.0, np.minimum(x, 4096.0 - x) / 2048.0])


def _mlp_residual(mm, filt, x, y_chip, chip, year, dm, lsky, oz):
    """GDC v8 residual g (px, raw frame) of the ml/v8 MLP on top of a basis: features exactly as ml/v8/mlp_data.features
    (x/4096, y_chip/2048, c4, (yr-2016)/10, dm/8, lsky, sin/cos 2pi phase x/y, 9 scaled orbit features) + filter one-hot;
    g = MLP(z) - MLP(z_anchor) with the anchor at x 2048, y_chip 1024, chip 1, dm 0, phase 0 (t, sky, orbit kept).
    Feature version 2 (11-27, v13 MLP): + amplifier one-hot and parallel / serial readout distance (_mlp_amp_features), the anchor
    (from the run's json) sets them consistently (amp D, 0.5, 1.0)."""
    jm, params = mm; n = len(x); phx = np.mod(x, 1.0); phy = np.mod(y_chip, 1.0)
    Z = np.column_stack([x / 4096.0, y_chip / 2048.0, (chip == 4).astype(float), np.full(n, (year - 2016.0) / 10.0), dm / 8.0, lsky,
                         np.sin(2 * np.pi * phx), np.cos(2 * np.pi * phx), np.sin(2 * np.pi * phy), np.cos(2 * np.pi * phy), oz]).astype(float)
    if int(jm.get('feat_version', 1)) >= 2:
        Z = np.c_[Z, _mlp_amp_features(x, y_chip, chip)]
    oh = np.zeros((n, len(jm['filters']))); oh[:, jm['filters'].index(filt)] = 1.0; Z = np.c_[Z, oh]
    Za = Z.copy()
    for c, v in jm['anchor'].items(): Za[:, int(c)] = v
    def fwd(h):
        for W, b in params[:-1]:
            h = h @ W + b; h = 0.5 * h * (1 + np.tanh(np.sqrt(2 / np.pi) * (h + 0.044715 * h ** 3)))     # jax.nn.gelu (approximate)
        W, b = params[-1]; return h @ W + b
    return fwd(Z) - fwd(Za)


def area_mag(bias_fn, tbl, h=4.0):
    """Pixel-area magnitude term of a learned GDC correction, to ADD to a magnitude (same convention as the STDGDC MGC
    term in mag_gdc / mag_st_gdc: dm = -2.5 log10(relative area)).  corrected = x_gdc - b(x_raw), so the correction's
    local area factor is det(I - db/dx), from central differences of bias_fn at x +- h, y +- h (integer h keeps the
    pixel phase, so phase terms do not leak into the area).  User 2026-10-03: whenever the learned positions are
    applied, apply this term to calibrated magnitudes too (tiny: rms 0.05-0.10 mmag, |dm| < 0.5 mmag).
    Returns None when the model has no entry for this exposure."""
    x0 = np.asarray(tbl['x'], float)
    # the correction jumps at the amplifier boundary x = 2048 (readout direction flips in the CTE term) -- a real
    # step in the measurement bias, not a pixel-area change -- so x-differences never straddle it (one-sided there)
    side = np.where(x0 < AX, -1.0, 1.0)
    cross = (x0 + h >= AX) & (x0 - h < AX)
    sx = np.where(cross, side * h, 0.0)                  # shift the stencil centre away from the boundary
    def shifted(dx, dy):
        t = tbl.copy(); t['x'] = x0 + sx + dx; t['y'] = np.asarray(tbl['y'], float) + dy
        return bias_fn(t)
    out = [shifted(*d) for d in ((h, 0.0), (-h, 0.0), (0.0, h), (0.0, -h))]
    if any(o is None for o in out): return None
    (bxp, byp), (bxm, bym), (bxq, byq), (bxr, byr) = out
    jxx, jyx = (bxp - bxm) / (2 * h), (byp - bym) / (2 * h)
    jxy, jyy = (bxq - bxr) / (2 * h), (byq - byr) / (2 * h)
    det = (1.0 - jxx) * (1.0 - jyy) - jxy * jyx
    return -2.5 * np.log10(np.clip(det, 1e-6, None))


# 11-27 (user): learned corrections trained in the v7+ self-calibration (v7*, v8, v10+, v12*, v13*: the per-image affine part is
# not pinned to the header, e.g. no ACS TDD skew) MUST be applied with the gauge wrapper and a gauge reference; without it the
# zero-centred per-image skew/scale priors bias multi-epoch PMs (Leo I J2c, 11-27: member-PM error field 250-460 uas/yr; v7dX+MLP
# at r4c priors ~(-10,+8) uas/yr).  '#gauge=none' is the explicit, logged opt-out (diagnostics / reproducing old runs only).
_GAUGE_REQUIRED_RE = re.compile(r'/ml/(v7[^/]*|v8[^/]*|v9[^/]*|v1[0-9][^/]*)/')


POS_CORR_STATUSES = ('applied', 'unmapped', 'ungauged_projection', 'ungauged_reference', 'ungauged_prior_ref')


def record_status(meta, applier, bias_result):
    """11-28 (audit H9): store the correction outcome of one image in its meta ('pos_corr_status'), for status_summary."""
    if meta is None or applier is None:
        return
    meta['pos_corr_status'] = getattr(applier, 'last_status', None) or ('applied' if bias_result is not None else 'unmapped')
    if getattr(applier, 'last_orbit', None): meta['pos_corr_orbit'] = dict(applier.last_orbit)      # 12-30: the orbit values used


def orbit_summary(images) -> dict:
    """{image: orbit values used (source, track, z)} from the images' meta, for run_config.json ('pos_corr_orbit')."""
    return {str(n): m['pos_corr_orbit'] for n, m in (images or {}).items() if m is not None and m.get('pos_corr_orbit')}


def check_recorded_orbit(recorded, applier, image):
    """12-30 (audit review 485): the export evaluates the correction again; with an orbit table the values must be those of the fit
    (`recorded` = run_config.json 'pos_corr_orbit' of the image).  Nothing recorded with a table in use is an error too."""
    now = getattr(applier, 'last_orbit', None)
    if not now or getattr(applier, 'orbit_table', None) is None: return
    if not recorded: raise ValueError(f'{image}: the fit did not record its orbit values, the distortion model has an orbit table: fit the image again')
    if recorded['track'] != now['track'] or not np.allclose(recorded['z'], now['z'], rtol=0, atol=1e-9):
        raise ValueError(f'{image}: orbit values of the fit ({recorded["source"]}) are not those of the model now ({now["source"]}): fit the image again')


def status_summary(images) -> dict:
    """{status: {INST/DET/FILT: n_images}} over the images' meta 'pos_corr_status' (HST images only); WARNING for every
    image the correction did not fully apply to.  Images without a status (not loaded through a corrected loader) are
    counted under 'unknown'."""
    out = {}
    for name, meta in (images or {}).items():
        if meta is None or meta.get('ground_survey'):
            continue
        st = meta.get('pos_corr_status', 'unknown')
        key = f'{meta.get("instrument", "")}/{meta.get("detector", "")}/{meta.get("filter", "")}'
        out.setdefault(st, {}); out[st][key] = out[st].get(key, 0) + 1
    bad = {k: v for k, v in out.items() if k != 'applied'}
    if bad:
        print('  WARNING pos_corr_model: images NOT fully corrected (recorded in run_config pos_corr_status): '
              + '; '.join(f"{st}: " + ', '.join(f'{k} ({n})' for k, n in sorted(v.items())) for st, v in sorted(bad.items())))
    return out


def requires_gauge(base_spec: str) -> bool:
    d = os.path.realpath(str(base_spec).partition('+mlp:')[0].partition(':')[0]) + '/'
    return bool(_GAUGE_REQUIRED_RE.search(d))


def make_pos_corr(spec: str):
    """factory used by the loaders: a basis model dir (basis_*.json) or an MLP model dir (*_shared_*.json).
    A '#gauge=affine6|affine8[,gauge_ref=SPEC]' suffix wraps it in pos_corr_gauge.GaugeFixedPosCorr (per-image affine
    part removed, or replaced by the reference model's)."""
    from bp3m.pos_corr_gauge import split_spec, GaugeFixedPosCorr
    base_spec, gauge, ref = split_spec(spec, with_ref=True)
    if requires_gauge(base_spec):
        explicit_none = re.search(r'#(.*,)?\s*gauge\s*=\s*none\s*(,|$)', str(spec), re.I) is not None
        if explicit_none:
            print(f'  WARNING pos_corr: {base_spec} is a v7+ learned correction applied WITHOUT the gauge (#gauge=none, explicit opt-out)', flush=True)
        elif not gauge or not ref:
            raise ValueError(f'pos_corr spec {spec!r}: v7+ learned corrections require the gauge wrapper with a reference, e.g. '
                             f'#gauge=affine8,gauge_ref=prior:<hst_dist_corr>/ml/v5oct/optionC/prior_model.json (or #gauge=none to opt out explicitly)')

    def _load(sp):
        d = sp.partition(':')[0]
        if glob.glob(os.path.join(d, 'basis_*.json')):
            return PosCorrBasis(sp)
        from bp3m.pos_corr_model import PosCorrModel
        return PosCorrModel(sp)
    m = _load(base_spec)
    if ref and ref.startswith('prior:'):                 # option C: learned per-image affine prior centres
        from bp3m.pos_corr_prior import PriorCentreRef
        return GaugeFixedPosCorr(m, gauge, spec=str(spec), ref=PriorCentreRef(ref[len('prior:'):])) if gauge else m
    return GaugeFixedPosCorr(m, gauge, spec=str(spec), ref=_load(ref) if ref else None) if gauge else m
