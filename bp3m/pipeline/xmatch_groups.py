"""Visit-group completion of the Gaia cross-match (user 2026-10-01).

Exposures that share one guide-star acquisition (bp3m.visit_groups; split further by primary
WCSNAME, because a visit can mix a-priori and Gaia-aligned header solutions) share the error of
their header WCS.  Measured on 2026-10-01: within a visit the header pointing error agrees to
~1 mas and the rotation error to ~1", independent of the dither separation (to 60") and of the
ORIENTAT difference (to 36"), whereas it scatters by 3-9 mas (and up to ~1" on GSC-era headers)
between visits.  Each image keeps its OWN header (dither, roll); only the shared error is
transferred (gaia_cross_match.sibling_seed).

This module provides the group bookkeeping: members, trusted siblings, consensus prediction,
suspect solutions (own fit disagrees with the siblings), the group master list of matched Gaia
sources and, per member, the master sources expected in its footprint but not matched.
"""
from __future__ import annotations

from bp3m.gaia_release import subdir as _gaia_subdir   # 12-02: <field>/Gaia (DR3) or <field>/Gaia_dr4 (DR4)
import hashlib
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd
from bp3m import match_trust as _mt   # 12-25: origin record of an accepted match (pure module)

GROUP_PASS_VERSION = 1
MIN_SIB_MATCHES = 5      # a member needs >= this many matches to define the shared header error
SUSPECT_PX = 3.0         # own solution vs sibling consensus (max over footprint) -> suspect
CONSENSUS_SPREAD_PX = 1.0  # siblings must agree among themselves this well to overrule a member
FOOTPRINT_MARGIN_PX = 10.0
ZP_TOL_MAG = 2.5         # zero point (Gaia G - calibrated STMAG) within this of the filter reference
ZP_FLOOR_MAG = -6.0      # no reference for the filter: spurious matches to faint junk sit at ~ -10
ZP_REF_MIN_MATCHES = 10
GROUP_RMS_FACTOR = 5.0   # 12-05 fix 6 (DR4): counted-residual sigma > this x the visit group's median -> suspect (re-solve or demote)
GROUP_RMS_MIN_OTHERS = 2  # ... needs >= this many other successful members to define the median
ZP_GATE_MAX_N = 20       # chance (spurious) solutions only happen at low N; >= this the zero point is not used
JWST_MAX_HEADER_OFFSET_MAS = 300.0   # JWST headers are Gaia-tied (FGS, GSC 2.4.2+): a solution this far off is spurious
PREALIGN_MAX_SPREAD_PX = 3.0         # sibling consensus must agree this well to pre-align an unmatched JWST frame


def filter_key(flc) -> tuple:
    from astropy.io import fits
    h = fits.getheader(flc, 0)
    f = h.get('FILTER')
    if not f:
        fs = [str(h.get(k, '')).strip() for k in ('FILTER1', 'FILTER2')]
        fs = [x for x in fs if x and not x.upper().startswith('CLEAR')]
        f = '+'.join(fs) if fs else 'CLEAR'
    return (str(h.get('INSTRUME', '')).strip(), str(h.get('DETECTOR', '')).strip(), str(f).strip())


def matched_zp(path) -> float:
    try:
        m = pd.read_csv(path, usecols=lambda c: c in ('gaia_gmag', 'hst_mag_st_gdc', 'q0_sol'))
        if 'q0_sol' in m.columns and (m['q0_sol'].astype(str) != '2p_flagged').any():   # 12-04: zp from counted (non-2p_flagged) rows
            m = m[m['q0_sol'].astype(str) != '2p_flagged']
        return float(np.median(m['gaia_gmag'] - m['hst_mag_st_gdc']))
    except Exception:
        return float('nan')


def _member_threads() -> int:
    """12-18 ps3z2: threads that read the headers / files of the check ahead of it (BP3M_XMG_MEMBER_THREADS; <= 1: serial, as before)."""
    return int(os.environ.get('BP3M_XMG_MEMBER_THREADS', '8'))


def _zp_one(f):
    r = Path(f['root']); st = _status(r)
    if st.get('status') != 'success' or int(st.get('n_matched', 0) or 0) < ZP_REF_MIN_MATCHES:
        return None
    z = matched_zp(_mf().path(r, 'matched'))
    if np.isfinite(z) and z > ZP_FLOOR_MAG:      # a deep field's majority can itself be spurious
        return filter_key(f['flc']), z
    return None


def field_zp_reference(folders: list) -> dict:
    """(instrume, detector, filter) -> median zero point over the field's matches with >= ZP_REF_MIN_MATCHES."""
    acc = {}
    nt = _member_threads()
    if nt > 1:                                   # 12-18 ps3z2: per-image reads in threads, results in folder order
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=nt, thread_name_prefix='xmg_zp') as ex:
            res = list(ex.map(_zp_one, folders))
    else:
        res = [_zp_one(f) for f in folders]
    for kz in res:
        if kz is not None:
            acc.setdefault(kz[0], []).append(kz[1])
    return {k: float(np.median(v)) for k, v in acc.items()}


def _member_groups(active: list, nt: int, window: int = 64):
    """12-18 ps3z2: [Member(f) for f in fs] for each group of `active`, in order; with nt > 1 built by nt threads up to `window`
    groups ahead of the consumer (each Member is the same computation on its own files)."""
    if nt <= 1:
        for fs in active:
            yield [Member(f) for f in fs]
        return
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    ex = ThreadPoolExecutor(max_workers=nt, thread_name_prefix='xmg_member')
    it = iter(active); q = deque()

    def _more():
        fs = next(it, None)
        if fs is None:
            return False
        q.append([ex.submit(Member, f) for f in fs])
        return True
    try:
        for _ in range(window):
            if not _more():
                break
        while q:
            fl = q.popleft(); _more()
            yield [fu.result() for fu in fl]
    finally:
        for fl in q:
            for fu in fl:
                fu.cancel()
        ex.shutdown(wait=True, cancel_futures=True)


ZP_DECIDES = False   # 2026-10-01: zp ~ -10 is often a REAL match to saturated stars (wing-fit flux);
                     # the main-pass chance-coincidence test rejects spurious solutions instead.


def zp_sane(zp: float, ref, n: int = 0) -> bool:
    if not ZP_DECIDES or n >= ZP_GATE_MAX_N:
        return True
    if not np.isfinite(zp):
        return False
    return abs(zp - ref) < ZP_TOL_MAG if ref is not None and np.isfinite(ref) else zp > ZP_FLOOR_MAG


def _mf():
    """bp3m.match_files (11-29, decision 9): the group pass reads the files of the run's key (keyed, or the adopted
    legacy ones) and writes keyed files only (legacy files are materialized to keyed copies first, never rewritten)."""
    from bp3m import match_files
    return match_files


def _status(root: Path) -> dict:
    try:
        return json.loads(_mf().path(root, 'status').read_text())
    except Exception:
        return {}


def _keyed_for_write(root: Path) -> dict:
    """Keyed paths of this image for the run's key, after copying adopted legacy files to them (never written)."""
    m = _mf()
    r = m.materialize(root)
    return {w: Path(root) / m.names(r['key'])[w] for w in m.WHAT} | {'key': r['key']}


def file_md5(p: Path) -> str:
    try:
        return hashlib.md5(Path(p).read_bytes()).hexdigest()[:12]
    except Exception:
        return ''


class Member:
    def __init__(self, folder: dict):
        from astropy.io import fits
        from gaia_cross_match.cross_match import get_hst_params
        from gaia_cross_match import sibling_seed as ss
        self.root = Path(folder['root']); self.name = self.root.name
        self.flc, self.catalog = folder['flc'], folder['catalog']
        self.status = _status(self.root)
        self.ok = (self.status.get('status') == 'success' and _mf().path(self.root, 'matched').exists()
                   and _mf().path(self.root, 'transformation').exists())
        self.n = int(self.status.get('n_matched', 0) or 0) if self.ok else 0
        self.params = get_hst_params(self.flc, catalog_file=self.catalog)
        self.c = np.array([self.params['x_cen'], self.params['y_cen']])
        cat = __import__("gaia_cross_match.catcache", fromlist=["table"]).table(self.catalog)   # 12-18 ps3z: Step 4c cache (else getdata)
        x = np.asarray(cat['x_gdc'], float); y = np.asarray(cat['y_gdc'], float); okp = np.isfinite(x) & np.isfinite(y)
        self.empty = int(okp.sum()) < 3          # no usable catalogue: never a sibling, never rematched
        if self.empty:
            self.xr, self.yr = (0.0, 1.0), (0.0, 1.0)
        else:
            self.xr = (float(np.percentile(x[okp], 1)), float(np.percentile(x[okp], 99)))
            self.yr = (float(np.percentile(y[okp], 1)), float(np.percentile(y[okp], 99)))
        self.wcsname = str(fits.getheader(self.flc, 1).get('WCSNAME', ''))
        self.telescope = str(fits.getheader(self.flc, 0).get('TELESCOP', 'HST')).strip().upper() or 'HST'
        self.ids, self.trans, self.affine, self.E = set(), None, None, None
        self.filt = filter_key(self.flc); self.zp = float('nan'); self.rms = float('nan'); self.abs = None
        if self.ok:
            self.abs = brightness_gate_file(_mf().path(self.root, 'matched'), self.flc)     # 12-24: verdict of the accepted match
            self.zp = matched_zp(_mf().path(self.root, 'matched'))
            m = pd.read_csv(_mf().path(self.root, 'matched'), dtype={'gaia_source_id': np.int64})
            if {'residual_x', 'residual_y'} <= set(m.columns):   # 12-05 fix 6: counted-residual sigma (2p_flagged rows excluded)
                from gaia_cross_match.cross_match import counted_resid_sigma
                _c = (m['q0_sol'].astype(str) != '2p_flagged').to_numpy() if 'q0_sol' in m.columns else np.ones(len(m), bool)
                _hp = m['has_gaia_pms'].astype(bool).to_numpy() if 'has_gaia_pms' in m.columns else np.ones(len(m), bool)
                _ro = (m['q0_ref_ok'].astype(str).str.lower().isin(['true', '1']).to_numpy() if 'q0_ref_ok' in m.columns else None)
                self.rms = counted_resid_sigma(m['residual_x'].to_numpy(float)[_c], m['residual_y'].to_numpy(float)[_c], _hp[_c],
                                               ref_ok=None if _ro is None else _ro[_c])
            self.ids = set(m['gaia_source_id'].astype(np.int64))
            self.trans = ss.read_transformation(_mf().path(self.root, 'transformation'))
            self.affine = affine_from_trans(self.trans, self.c)
            if self.n >= MIN_SIB_MATCHES:
                self.E = ss.measure_header_error(self.params, self.trans, self.xr, self.yr)

    def grid(self, n=7):
        from gaia_cross_match.sibling_seed import _grid
        return _grid(self.xr, self.yr, n)


GAIA_TIED_WCS = ('GAIA', 'GSC242', 'GSC243')   # a-posteriori WCSNAMEs tied to the Gaia frame (GSC 2.4.2+ is Gaia-calibrated)
LOW_N_MAX = 4                                  # a 6p solution from <= 4 stars is (nearly) exactly determined: chance pairs fit
LOW_N_MAX_OFFSET_MAS = 300.0


def low_n_suspect(member, max_n: int = LOW_N_MAX, max_offset_mas: float = LOW_N_MAX_OFFSET_MAS):
    """(suspect, E) -- a 'successful' Gaia cross-match on <= max_n stars whose solution disagrees with a Gaia-tied
    header WCS by more than max_offset_mas (2026-10-02, Leo_P 2024 epoch: 3-4 matches each, solutions off by
    0.1-3.7 arcsec while the FIT_REL_GSC242 headers agree with an HST-star solution to ~50 mas).  E is the
    header-error similarity (sibling_seed.measure_header_error) or None when not evaluated."""
    from gaia_cross_match import sibling_seed as ss
    if not getattr(member, 'ok', False) or member.n > max_n or member.trans is None:
        return False, None
    # JWST headers are always Gaia-tied (FGS guide stars from GSC 2.4.2+; no WCSNAME keyword)
    if getattr(member, 'telescope', 'HST') != 'JWST' and not any(k in str(member.wcsname).upper() for k in GAIA_TIED_WCS):
        return False, None
    try:
        E = member.E or ss.measure_header_error(member.params, member.trans, member.xr, member.yr)
    except Exception:
        return False, None
    return bool(E['offset_mas'] > max_offset_mas), E


JWST_HDR_STRONG_N = 20          # a far-from-header solution this well matched is real (M92 ERS 2022-06: 2" offsets, 40-94 matches)
JWST_HDR_STRONG_FA = 1e-15
JWST_HDR_AGREE_MAS = 150.0      # far-from-header solutions that agree with a sibling this well share a real header error


def _jwst_header_E(member):
    if getattr(member, 'telescope', 'HST') != 'JWST' or not getattr(member, 'ok', False) or member.trans is None:
        return None
    from gaia_cross_match import sibling_seed as ss
    try:
        return member.E or ss.measure_header_error(member.params, member.trans, member.xr, member.yr)
    except Exception:
        return None


def jwst_header_bad(member, group=None) -> bool:
    """JWST member whose Gaia solution sits > JWST_MAX_HEADER_OFFSET_MAS from its (Gaia-tied) header AND is not
    corroborated: spurious solutions (Draco program 4513 module B: 0.3-1.5" offsets from diffraction-spike
    detections of saturated Gaia stars, 6-11 'matches', inconsistent between dithers) are demoted, while a
    genuine large header error (M92 ERS 1334, 2022-06-20: all frames of the visit off by (-1846, -696) mas with
    40-94 matches, FA 1e-62..1e-267) is kept because it is strongly matched and shared by the siblings."""
    E = _jwst_header_E(member)
    if E is None or E['offset_mas'] <= JWST_MAX_HEADER_OFFSET_MAS:
        return False
    fa = float(member.trans.get('chance_fa_prob', 1.0)) if isinstance(member.trans, dict) else 1.0
    if member.n >= JWST_HDR_STRONG_N and fa < JWST_HDR_STRONG_FA:
        return False
    for s in (group or []):
        if s is member:
            continue
        Es = _jwst_header_E(s)
        if Es is not None and np.hypot(Es['tx'] - E['tx'], Es['ty'] - E['ty']) < JWST_HDR_AGREE_MAS:
            return False
    return True


def affine_from_trans(tr: dict, c) -> tuple:
    """transformation.csv (g = M (h - s_o) + t_o) -> (M, t) with g = M (h - c) + t."""
    M = np.array([[tr['A'], tr['B']], [tr['C'], tr['D']]])
    t = M @ (np.asarray(c, float) - np.array([tr['xs_o'], tr['ys_o']])) + np.array([tr['xt_o'], tr['yt_o']])
    return M, t


def eval_affine(aff, c, hx, hy):
    M, t = aff
    return np.column_stack([hx - c[0], hy - c[1]]) @ M.T + t


def disagreement_px(member: Member, aff1, aff2) -> float:
    hx, hy = member.grid()
    return float(np.max(np.hypot(*(eval_affine(aff1, member.c, hx, hy) - eval_affine(aff2, member.c, hx, hy)).T)))


def consensus(target: Member, sibs: list):
    """Median-of-siblings predicted affine for target; returns (aff, spread_px, n_sibs) or None."""
    from gaia_cross_match import sibling_seed as ss
    sibs = [s for s in sibs if s.E is not None and s is not target]
    if not sibs:
        return None
    hx, hy = target.grid()
    G = []
    for s in sibs:
        M, t, _ = ss.predicted_affine(target.params, s.E, target.xr, target.yr)
        G.append(eval_affine((M, t), target.c, hx, hy))
    G = np.array(G)                                  # (n_sib, n_grid, 2)
    med = np.median(G, axis=0)
    spread = float(np.max(np.median(np.hypot(*(G - med).transpose(2, 0, 1)), axis=0))) if len(G) > 1 else 0.0
    X = np.column_stack([hx - target.c[0], hy - target.c[1], np.ones_like(hx)])
    px, *_ = np.linalg.lstsq(X, med[:, 0], rcond=None); py, *_ = np.linalg.lstsq(X, med[:, 1], rcond=None)
    return (np.array([[px[0], px[1]], [py[0], py[1]]]), np.array([px[2], py[2]])), spread, len(sibs)


def build_groups(folders: list) -> list:
    """[[Member, ...], ...]: visit groups (guide-star acquisition) x primary WCSNAME, >= 2 members."""
    from bp3m.visit_groups import visit_groups
    g = visit_groups([f['flc'] for f in folders])
    by = {}
    for f in folders:
        by.setdefault(g[Path(f['root']).name.lower()], []).append(f)
    out = []
    for fs in by.values():
        if len(fs) < 2:
            continue
        ms = [Member(f) for f in fs]
        for wn in sorted({m.wcsname for m in ms}):
            sub = [m for m in ms if m.wcsname == wn]
            if len(sub) >= 2:
                out.append(sub)
    return out


def classify(group: list, zp_ref: dict | None = None) -> dict:
    """Per member: 'trusted' | 'suspect' | 'weak' (success, < MIN_SIB_MATCHES) | 'failed',
    with the consensus prediction from the OTHER zero-point-sane members that define E.
    A success whose zero point (Gaia G - STMAG) is inconsistent with its filter is a suspect
    whatever its siblings say: spurious solutions match faint junk and sit ~10 mag off."""
    zp_ref = zp_ref or {}
    # 12-24 (audit review 49, mark D-5): a match the absolute-brightness gate rejects is never 'trusted' or 'weak', so it is
    # never part of a consensus, never a position guess for a visit-mate and never adds to the group's master list -- in
    # 'record' mode too (the gate's mode only decides whether such a match may be INSTALLED; 100 of the 296 spike matches of
    # the archive carried the class 'trusted').  Nothing is demoted here: the image keeps its status.
    abs_bad = {m.name: bool(m.ok and isinstance(getattr(m, 'abs', None), dict) and m.abs.get('verdict') == 'reject') for m in group}
    hdr_bad = {m.name: jwst_header_bad(m, group) for m in group}   # d4k-jwst merge: always False for HST members
    sane = {m.name: (m.ok and zp_sane(m.zp, zp_ref.get(m.filt), m.n) and not abs_bad[m.name] and not hdr_bad[m.name]) for m in group}
    # 12-05 fix 6 (DR4): a solution whose counted-residual sigma is > GROUP_RMS_FACTOR x the median of its successful siblings
    rms_bad = {}
    from gaia_cross_match.cross_match import audit_fixes_on
    if audit_fixes_on():
        # 12-25 (audit test TW-2, GD1_stream visit ie2r06): every member is compared with the median of ALL its
        # zero-point-sane siblings, as that set stood BEFORE this rule.  Before, a member that failed was taken out inside
        # the loop, so the members judged after it saw another median than those judged before it: the class depended on
        # the order of the group.
        sane0 = dict(sane)
        for m in group:
            o = [s.rms for s in group if s is not m and s.ok and sane0[s.name] and np.isfinite(getattr(s, 'rms', np.nan))]
            r = getattr(m, 'rms', np.nan)
            rms_bad[m.name] = bool(m.ok and len(o) >= GROUP_RMS_MIN_OTHERS and np.isfinite(r)
                                   and r > GROUP_RMS_FACTOR * float(np.median(o)))
        for m in group:
            if rms_bad[m.name]:
                sane[m.name] = False   # never a consensus member / seed for its siblings
    info = {}
    for m in group:
        others = [s for s in group if s is not m and s.E is not None and sane[s.name]]
        cons = consensus(m, others)
        d = disagreement_px(m, m.affine, cons[0]) if (cons and m.affine is not None) else None
        if not m.ok:
            cls = 'failed'
        elif not sane[m.name]:
            cls = 'suspect'          # zero point off for its filter, or (JWST) too far from the Gaia-tied header
        elif m.E is None:
            cls = 'weak'
        else:
            cls = 'trusted'
            if d is not None and d > SUSPECT_PX and cons[1] < CONSENSUS_SPREAD_PX:
                big_other = max((s.n for s in others), default=0)
                if cons[2] >= 2 or big_other >= max(10, 2 * m.n):
                    cls = 'suspect'
        _rb = rms_bad.get(m.name, False)
        info[m.name] = dict(cls=cls, cons=cons, disagree_px=d, zp=m.zp, zp_ref=zp_ref.get(m.filt),
                            zp_bad=bool(m.ok and not sane[m.name] and not _rb and not abs_bad[m.name] and not hdr_bad[m.name]), rms_bad=_rb,
                            abs_bad=abs_bad[m.name],
                            rms=(None if not np.isfinite(getattr(m, 'rms', np.nan)) else round(float(m.rms), 4)),
                            **({'hdr_bad': True} if hdr_bad[m.name] else {}))   # d4k-jwst merge: JWST only (never true for HST)
    # a 'weak' member is also suspect when it disagrees with a consistent consensus
    for m in group:
        i = info[m.name]
        if i['cls'] == 'weak' and i['disagree_px'] is not None and i['disagree_px'] > SUSPECT_PX \
                and i['cons'][1] < CONSENSUS_SPREAD_PX:
            i['cls'] = 'suspect'
    return info


def master_ids(group: list, info: dict) -> set:
    ids = set()
    for m in group:
        if info[m.name]['cls'] in ('trusted', 'weak'):
            ids |= m.ids
    return ids


def project_to_member(member: Member, aff, gaia_rows: pd.DataFrame):
    """Approximate HST pixel positions (x_gdc frame) of Gaia rows in a member (PM-propagated)."""
    from gaia_cross_match import sibling_seed as ss
    yr = 2000.0 + (member.params['obs_epoch_mjd'] - 51544.5) / 365.25
    _rel_ep = __import__('bp3m.gaia_release', fromlist=['current']).current().ref_epoch     # 12-03: release epoch, not 2016.0
    ref = gaia_rows['ref_epoch'].fillna(_rel_ep).to_numpy() if 'ref_epoch' in gaia_rows else _rel_ep
    dt = yr - ref
    dec = gaia_rows['dec'].to_numpy(); ra = gaia_rows['ra'].to_numpy()
    ra = ra + np.nan_to_num(gaia_rows['pmra'].to_numpy()) * dt / 3.6e6 / np.cos(np.radians(dec))
    dec = dec + np.nan_to_num(gaia_rows['pmdec'].to_numpy()) * dt / 3.6e6
    fr = {k: member.params[k] for k in ('ra_cen', 'dec_cen', 'x_cen', 'y_cen', 'pixel_scale', 'orientat')}
    gx, gy = ss.sky_to_frame(ra, dec, fr)
    M, t = aff
    h = np.einsum('ij,nj->ni', np.linalg.inv(M), np.column_stack([gx, gy]) - t) + member.c
    return h[:, 0], h[:, 1]


def expected_missing(member: Member, aff, master: set, gaia_df: pd.DataFrame) -> pd.DataFrame:
    """Master sources predicted inside member's footprint that it has not matched."""
    miss = sorted(master - member.ids)
    if not miss:
        return pd.DataFrame(columns=['source_id', 'x', 'y'])
    rows = gaia_df[gaia_df['source_id'].isin(miss)]
    x, y = project_to_member(member, aff, rows)
    mg = FOOTPRINT_MARGIN_PX
    inside = (x > member.xr[0] - mg) & (x < member.xr[1] + mg) & (y > member.yr[0] - mg) & (y < member.yr[1] + mg)
    out = rows[inside][['source_id']].copy(); out['x'] = x[inside]; out['y'] = y[inside]
    if 'gmag' in rows:
        out['gmag'] = rows['gmag'].to_numpy()[inside]
    return out


def group_signature(group: list, params_key: dict) -> str:
    items = sorted((m.name, m.status.get('status', ''), m.n, file_md5(_mf().path(m.root, 'matched'))) for m in group)
    blob = json.dumps({'v': GROUP_PASS_VERSION, 'members': items, 'params': params_key}, sort_keys=True, default=str)
    return hashlib.md5(blob.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Driver: Step 4c visit-group completion
# ---------------------------------------------------------------------------

RECOVER_PX = 1.5          # trusted member: rerun only if a missing master star has a detection this close
ACCEPT_PX = 2.0           # a new solution must agree with the guess it was seeded from
GUESS_MAX_OFFSET = 10.0   # px half-width of the narrowed 4P offset search
MAX_ROUNDS = 3
_SKIP_STATUS = ('skipped',)


def _ts():
    import datetime
    return datetime.datetime.now().strftime('%m-%d %H:%M:%S')


def light_groups(folders: list, cache_path: Path | None = None) -> list:
    """Visit groups x WCSNAME (>= 2 members) from headers only, cached per (image, flc mtime)."""
    from astropy.io import fits
    from bp3m.visit_groups import exposure_meta, group_key, GAP_DAYS
    cache = {}
    if cache_path is not None and cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text())
        except Exception:
            cache = {}
    metas, changed = {}, False
    for f in folders:
        name = Path(f['root']).name; mt = Path(f['flc']).stat().st_mtime
        c = cache.get(name)
        if c is None or c.get('mtime') != mt:
            m = exposure_meta(f['flc'])
            try:
                m['WCSNAME'] = str(fits.getheader(f['flc'], 1).get('WCSNAME', ''))
            except Exception:
                m['WCSNAME'] = ''
            c = {'mtime': mt, 'meta': {k: (v if isinstance(v, (int, float, str)) or v is None else str(v)) for k, v in m.items()}}
            cache[name] = c; changed = True
        metas[name] = c['meta']
    if cache_path is not None and changed:
        try:
            cache_path.write_text(json.dumps(cache))
        except Exception:
            pass
    by = {}
    for f in folders:
        m = metas[Path(f['root']).name]; k = group_key(m)
        if k is None:
            continue
        by.setdefault((k, m.get('WCSNAME', '')), []).append((float(m.get('EXPSTART') or 0.0), f))
    out = []
    for k, lst in by.items():
        lst.sort(key=lambda t: t[0]); cur, last = [], None
        for t, f in lst:
            if cur and last is not None and t - last > GAP_DAYS:
                if len(cur) >= 2:
                    out.append(cur)
                cur = []
            cur.append(f); last = t
        if len(cur) >= 2:
            out.append(cur)
    return out


def light_signature(fs: list, params_key: dict) -> str:
    items = []
    for f in fs:
        r = Path(f['root']); st = _status(r)
        items.append((r.name, st.get('status', ''), int(st.get('n_matched', 0) or 0), file_md5(_mf().path(r, 'matched'))))
    blob = json.dumps({'v': GROUP_PASS_VERSION, 'members': sorted(items), 'params': params_key}, sort_keys=True, default=str)
    return hashlib.md5(blob.encode()).hexdigest()[:16]


def _group_task(args):
    """Worker: rematch one image into a scratch dir with a guess transform."""
    hst, kw, guess, tmp, gaia_df = args
    import shutil
    from gaia_cross_match.cross_match import process_single_image
    if gaia_df is None or len(gaia_df) == 0:
        from bp3m.pipeline.cross_match import _get_worker_gaia
        gaia_df = _get_worker_gaia()
    import os, time as _time
    # unique per attempt: on NFS a directory whose files are still open elsewhere cannot be removed
    tmp = Path(f"{tmp}_{os.getpid()}_{int(_time.time() * 1000)}")
    tmp.mkdir(parents=True, exist_ok=True)
    err = None
    try:
        process_single_image({'root': str(tmp), 'flc': hst['flc'], 'catalog': hst['catalog']}, gaia_df,
                             hst_pix_floor=kw.get('hst_pix_floor', 0.5), min_matches=kw.get('min_matches', 3),
                             zero_pm=kw.get('zero_pm', False), max_mag_diff=kw.get('max_mag_diff', 3.0),
                             scale_sweep=kw.get('scale_sweep', False),
                             discovery_max_offset=kw.get('discovery_max_offset', 50),
                             use_resid_floor=kw.get('use_resid_floor', True),
                             sigma_rot_deg=kw.get('prior_sigma_rot_deg'), sigma_scale=kw.get('prior_sigma_scale'),
                             sigma_skew=kw.get('prior_sigma_skew'), init_resid_max=kw.get('init_resid_max', 5.0),
                             pos_corr_model=kw.get('pos_corr_model'), field_fill=kw.get('field_fill'),
                             guess_affine=guess, guess_max_offset=GUESS_MAX_OFFSET)
    except Exception as e:
        err = f'{type(e).__name__}: {e}'
    n = 0
    if (tmp / 'matched_gaia.csv').exists():
        try:
            n = len(pd.read_csv(tmp / 'matched_gaia.csv'))
        except Exception:
            n = 0
    return hst['root'], str(tmp), n, err


def _recoverable(member, aff, master, gaia_df) -> int:
    """How many missing master stars have an HST detection within RECOVER_PX of their prediction."""
    from astropy.io import fits
    ms = expected_missing(member, aff, master, gaia_df)
    if not len(ms):
        return 0
    cat = __import__("gaia_cross_match.catcache", fromlist=["table"]).table(member.catalog)   # 12-18 ps3z: Step 4c cache (else getdata)
    from scipy.spatial import cKDTree
    xy = np.column_stack([np.asarray(cat['x_gdc'], float), np.asarray(cat['y_gdc'], float)])
    xy = xy[np.all(np.isfinite(xy), axis=1)]
    d, _ = cKDTree(xy).query(np.column_stack([ms.x, ms.y]))
    return int((d < RECOVER_PX).sum())


def _clean(o):
    """NaN/inf -> None so the status files stay strict JSON."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _write_status(root: Path, base: dict, path: "Path | None" = None) -> None:
    import datetime
    base = dict(base); base['timestamp'] = datetime.datetime.now().isoformat(timespec='seconds')
    try:                                                   # 12-23 (audit T1): the code and switches of THIS writer
        from bp3m.pipeline.cross_match import _code_and_env
        base.update(_code_and_env())
    except Exception as _e:
        base['code'] = {'errors': [f'{type(_e).__name__}: {_e}']}
    p = path if path is not None else root / 'xmatch_status.json'
    from bp3m import marked as _mkw                        # 12-25 (audit review 97): a 'match' mark of this key
    _mm = _mkw.match_mark_of_status(p)
    if _mm is not None and base.get('status') != 'success' and _mkw.status_is_match_mark(p):
        return                                             # a failed / bookkeeping write does not erase the mark
    if _mm is not None:                                    # kept through later successes AND failures (review 98)
        base['superseded_mark'] = _mm
    _mf().guard_write(p, 'cross-match status'); _mf().mark_created(p)
    p.write_text(json.dumps(_clean(base), indent=2, default=str)); _mf().invalidate()


def brightness_gate_file(matched_csv, flc) -> dict:
    """The absolute-brightness verdict of an installed match (used by Member; classify() reads it)."""
    from bp3m import abs_brightness as _ab
    return _ab.judge_files(matched_csv, flc)


def brightness_gate(tmp: Path, flc) -> dict:
    """12-24 (Kevin's decision 3): the absolute-brightness verdict of a scratch result, asked BEFORE _accept."""
    from bp3m import abs_brightness as _ab
    return _ab.judge_files(Path(tmp) / 'matched_gaia.csv', flc)


def gate_rejects(rec) -> bool:
    from bp3m import abs_brightness as _ab
    return _ab.enforced(rec)


def _accept(member, tmp: Path, n_new: int, params_meta: dict, note: dict, apply: bool, out_root: Path | None,
            abs_brightness: "dict | None" = None, origin: "dict | None" = None):
    """Install the scratch result (in place, or under out_root/<image>/ for a dry run).  Refuses without a brightness
    verdict that allows a success (the caller asks brightness_gate first and does not call this on 'reject')."""
    import shutil
    from bp3m import abs_brightness as _ab
    if apply:                                            # 12-25 (audit review 95 item 1): never for a marked image
        from bp3m import marked as _mk
        _mk.refuse_success(member.root, 'visit-group / drift install')
    _ab.require_kept(abs_brightness, f'{member.name} visit-group / drift install')
    dest = member.root if apply else (out_root / member.name)
    dest.mkdir(parents=True, exist_ok=True)
    if apply:            # 11-29: keyed files of the run's key (legacy files materialized, never rewritten)
        from bp3m import match_trust as _mt              # 12-25 (trust wiring step 1): no success without its origin
        _mt.check_origin(origin, f'{member.name} group-pass status')
        kf = _keyed_for_write(dest)
        targets = {'matched_gaia.csv': kf['matched'], 'transformation.csv': kf['transformation'],
                   'diagnostic_plots.png': dest / f"diagnostic_plots_{kf['key']}.png",
                   'offset_histogram.png': dest / f"offset_histogram_{kf['key']}.png"}
    else:
        targets = {fn: dest / fn for fn in ('matched_gaia.csv', 'transformation.csv', 'diagnostic_plots.png', 'offset_histogram.png')}
    for fn, dst in targets.items():
        if (tmp / fn).exists():
            if apply:
                _mf().guard_write(dst); _mf().mark_created(dst)
            shutil.copy2(tmp / fn, dst)
    log = tmp / 'processing_log.txt'
    if log.exists():
        with open(dest / (f"processing_log_xmatch_{kf['key']}.txt" if apply else 'processing_log.txt'), 'a') as f:
            f.write(f"\n\n===== visit-group completion {_ts()} ({note.get('reason')}) =====\n")
            f.write(log.read_text())
    if apply:
        _write_status(dest, {'status': 'success', 'reason': '', 'n_matched': int(n_new), 'params': params_meta,
                             'abs_brightness': abs_brightness, 'origin': origin, 'group_pass': note,
                             **__import__('gaia_cross_match.match_rules', fromlist=['record']).record(params_meta, tmp)}, path=kf['status'])      # 12-28: the motion and rules this match used


def run_group_pass(folders: list, gaia_df: pd.DataFrame, match_kwargs: dict, params_meta_for,
                   params_key: dict, n_processes: int = 4, force: bool = False, apply: bool = True,
                   out_root: Path | None = None, cache_path: Path | None = None, log=print) -> int:
    """Step 4c.  Returns the number of images whose cross-match changed (caller re-validates)."""
    import shutil
    # 12-25 (audit review 95 item 1): images MARKED failed (any key) never enter the group pass: not rematched, no seed, not
    # in a master list.  (Their status change alone would otherwise make the visit 'changed' and get them placed again.)
    from bp3m import marked as _mk
    _marked = [Path(f['root']).name for f in folders if _mk.is_marked(f['root'])]
    if _marked:
        log(f"  visit-group completion: {len(_marked)} image(s) marked failed are left out (not rematched, no seed): {' '.join(_marked)}")
        folders = [f for f in folders if Path(f['root']).name not in set(_marked)]
    import shutil
    groups = light_groups(folders, cache_path)
    if os.environ.get('BP3M_TEST_XMATCH_ORDER'):       # test tool (audit TW-2): order of the groups and of the images inside each
        from bp3m.pipeline.cross_match import _test_order
        groups = _test_order(groups, 'groups', lambda fs: min(str(f['root']) for f in fs))
        groups = [_test_order(fs, f'group {k}', lambda f: f['root'], salt=k + 1, quiet=k > 2) for k, fs in enumerate(groups)]
    if not groups:
        log('  visit-group completion: no visit groups with >= 2 cross-matchable images')
        return 0
    todo = []
    for fs in groups:
        sig = light_signature(fs, params_key)
        if not force and all(_status(Path(f['root'])).get('group_pass', {}).get('sig') == sig for f in fs):
            continue
        todo.append(fs)
    log(f"  [{_ts()}] visit-group completion: {len(groups)} groups ({sum(len(g) for g in groups)} images); "
        f"{len(groups) - len(todo)} unchanged since their last pass (skipped), {len(todo)} to check")
    if not todo:
        return 0
    if callable(gaia_df):    # lazily loaded field Gaia table (run_cross_match): only now is it needed
        gaia_df = gaia_df()
    for fs in todo:          # stale scratch dirs from an interrupted pass
        for f in fs:
            for d in Path(f['root']).glob('.xmatch_group_tmp*'):
                shutil.rmtree(d, ignore_errors=True)
    zp_ref = field_zp_reference(folders)
    log(f"  [{_ts()}] zero-point references (Gaia G - STMAG, fields matches with >= {ZP_REF_MIN_MATCHES} stars): "
        + ", ".join(f"{k[2]}={v:+.2f}" for k, v in sorted(zp_ref.items())))
    results = {}            # image -> note
    n_changed = 0
    n_demoted = 0
    active = todo
    # 12-18 ps3z: each catalogue read once per round (thread-prefetched in check order, COLS only); BP3M_XMG_CATCACHE=0: off
    from gaia_cross_match import catcache as _cc
    _cache = _cc.CatCache() if _cc.env_enabled() else None
    _cc.activate(_cache)
    for rnd in range(1, MAX_ROUNDS + 1):
        tasks, ctx = [], {}
        if _cache is not None:
            _cache.plan([f['catalog'] for fs in active for f in fs])
        _mg = _member_groups(active, _member_threads())          # 12-18 ps3z2: Members built ahead by threads, in order
        for gi, fs in enumerate(active):
            grp = [m for m in next(_mg) if not m.empty]
            if len(grp) < 2:
                continue
            if all(_status(m.root).get('status') in _SKIP_STATUS for m in grp):
                continue
            info = classify(grp, zp_ref); master = master_ids(grp, info)
            trusted = [s for s in grp if info[s.name]['cls'] == 'trusted']
            if not trusted:     # fall back to zero-point-sane low-N members (3-4 matches) as seeds
                from gaia_cross_match import sibling_seed as _ss
                for s in grp:
                    if info[s.name]['cls'] == 'weak' and s.n >= 3 and s.trans is not None:
                        s.E = _ss.measure_header_error(s.params, s.trans, s.xr, s.yr); trusted.append(s)
            for m in grp:
                if m.status.get('status') in _SKIP_STATUS:
                    continue
                i = info[m.name]
                # seeds come from TRUSTED siblings only (a suspect never seeds another image)
                cons = consensus(m, [s for s in trusted if s is not m]); i['cons'] = cons
                if i['cls'] in ('failed', 'suspect'):
                    if cons is None:
                        results.setdefault(m.name, dict(cls=i['cls'], result='no trusted sibling', n_before=m.n, n_after=m.n,
                                                        zp_bad=i.get('zp_bad', False), abs_bad=i.get('abs_bad', False), zp=i.get('zp'), zp_ref=i.get('zp_ref'),
                                                        rms_bad=i.get('rms_bad', False), rms=i.get('rms'), **({'hdr_bad': True} if i.get('hdr_bad') else {})))
                        continue
                    guess, reason = cons[0], f"{i['cls']}: seeded from {cons[2]} sibling(s)"
                    i['guess_from'] = [s.name for s in trusted if s is not m and s.E is not None]     # consensus()'s own list
                else:
                    guess = m.affine if (i['cls'] == 'trusted' or cons is None) else cons[0]
                    i['guess_from'] = None if guess is m.affine else [s.name for s in trusted if s is not m and s.E is not None]
                    k = _recoverable(m, guess, master, gaia_df)
                    if k == 0:
                        results.setdefault(m.name, dict(cls=i['cls'], result='complete (no recoverable master stars)', n_before=m.n, n_after=m.n,
                                                        **({'hdr_bad': True} if i.get('hdr_bad') else {})))
                        continue
                    reason = f"{i['cls']}: {k} missing master star(s) with a detection <{RECOVER_PX} px"
                hst = {'root': str(m.root), 'flc': m.flc, 'catalog': m.catalog}
                tmp = m.root / '.xmatch_group_tmp'
                tasks.append((hst, match_kwargs, guess, str(tmp)))
                ctx[str(m.root)] = (m, i, guess, reason, gi, master)
        _mg.close()
        if _cache is not None:
            log(f"  [{_ts()}] round {rnd} check: catalogue cache {_cache.n_loads} read(s), {_cache.n_hits} reuse(s), "
                f"{_cache.n_sync} unplanned ({_cache.threads} reader threads)")
            _cache.clear()                  # nothing held during the rematch
        if not tasks:
            break
        log(f"  [{_ts()}] round {rnd}: {len(tasks)} image(s) to rematch")
        outs = []
        if n_processes > 1 and len(tasks) > 1:
            import multiprocessing as _mp
            from concurrent.futures import ProcessPoolExecutor, as_completed
            from bp3m.pipeline.cross_match import _pool_init
            cache = Path(folders[0]['root']).parents[3] / _gaia_subdir() / '.xmatch_group_worker_cache.pkl'
            gaia_df.to_pickle(cache)
            try:
                with ProcessPoolExecutor(max_workers=min(n_processes, len(tasks)), mp_context=_mp.get_context('forkserver'),
                                         initializer=_pool_init, initargs=(str(cache),)) as ex:
                    from bp3m.pipeline.cross_match import _gaia_subset_for_image, gaia_unit_tree
                    _tree = gaia_unit_tree(gaia_df)
                    if os.environ.get('BP3M_RAMFIX') == '1':      # 12-16 ramfix2 (fix 4c): subsets built at submission, bounded
                        from bp3m.pipeline.cross_match import bounded_as_completed
                        for _t, fu in bounded_as_completed(
                                ex, tasks, lambda e, t: e.submit(_group_task, t + (_gaia_subset_for_image(t[0]['flc'], gaia_df, tree=_tree),)),
                                2 * min(n_processes, len(tasks))):
                            outs.append(fu.result())
                    else:
                        futs = [ex.submit(_group_task, t + (_gaia_subset_for_image(t[0]['flc'], gaia_df, tree=_tree),)) for t in tasks]
                        for fu in as_completed(futs):
                            outs.append(fu.result())
            finally:
                try:
                    cache.unlink()
                except OSError:
                    pass
        else:
            outs = [_group_task(t + (gaia_df,)) for t in tasks]
        changed_groups = set()
        for k, (root, tmp, n_new, err) in enumerate(sorted(outs), 1):
            m, i, guess, reason, gi, master = ctx[root]; tmp = Path(tmp)
            note = dict(version=GROUP_PASS_VERSION, round=rnd, cls=i['cls'], reason=reason, n_before=m.n, n_after=m.n,
                        zp_bad=i.get('zp_bad', False), abs_bad=i.get('abs_bad', False), zp=i.get('zp'), zp_ref=i.get('zp_ref'),
                        rms_bad=i.get('rms_bad', False), rms=i.get('rms'), **({'hdr_bad': True} if i.get('hdr_bad') else {}))
            res = 'rejected'
            if err:
                note['result'] = f'error: {err}'
            elif n_new == 0:
                note['result'] = 'no matches'
            else:
                from gaia_cross_match import sibling_seed as ss
                new_aff = affine_from_trans(ss.read_transformation(tmp / 'transformation.csv'), m.c)
                d = disagreement_px(m, new_aff, guess); note['agree_px'] = round(d, 3)
                new_ids = set(pd.read_csv(tmp / 'matched_gaia.csv', dtype={'gaia_source_id': np.int64})['gaia_source_id'])
                note['n_from_master'] = len((new_ids - m.ids) & master)
                note['n_new_ids'] = len(new_ids - m.ids)
                zn = matched_zp(tmp / 'matched_gaia.csv'); note['zp_new'] = round(zn, 3)
                if d > ACCEPT_PX:
                    note['result'] = f'disagrees with its guess by {d:.2f} px'
                elif not zp_sane(zn, zp_ref.get(m.filt), n_new):
                    note['result'] = f'zero point {zn:+.2f} inconsistent with {m.filt[2]}'
                elif i['cls'] in ('failed', 'suspect') and n_new >= int(match_kwargs.get('min_matches', 3)):
                    res = 'accepted'
                elif i['cls'] in ('trusted', 'weak') and n_new > m.n:
                    res = 'accepted'
                else:
                    note['result'] = f'no gain ({n_new} vs {m.n})'
                _abr = brightness_gate(tmp, m.flc) if res == 'accepted' else None
                if gate_rejects(_abr):
                    res = ''; note['result'] = f"absolute brightness: {_abr['reason']}"; note['abs_brightness'] = _abr
                if res == 'accepted' and apply:          # 12-25 (audit review 97): not at the shift a 'match' mark stores
                    from bp3m import marked as _mkg
                    _nm = _mkg.refuse_new_solution(_keyed_for_write(m.root)['status'], tmp / 'transformation.csv')
                    if _nm:
                        res = ''; note['result'] = _nm
                if res == 'accepted':
                    note['result'] = 'accepted'; note['n_after'] = int(n_new)
                    _og = (_mt.refined_origin(m.status, 'group_pass') if i.get('guess_from') is None else _mt.make_origin('group_pass', guess_from=i['guess_from']))
                    _accept(m, tmp, n_new, params_meta_for(m), note, apply, out_root, abs_brightness=_abr, origin=_og)
                    n_changed += 1; changed_groups.add(gi)
            log(f"    [{_ts()}] {k}/{len(outs)} {m.name} [{i['cls']}] {m.n} -> {note['n_after']} matches "
                f"(+{note.get('n_new_ids', 0)} new, {note.get('n_from_master', 0)} from the group master list"
                f"{', agree %.2f px' % note['agree_px'] if 'agree_px' in note else ''}): {note['result']}")
            results[m.name] = note
            shutil.rmtree(tmp, ignore_errors=True)
        if not apply:
            break           # dry run: one round (results are not installed, so the next round would repeat)
        active = [active[g] for g in sorted(changed_groups)]
        if not active:
            break
    if _cache is not None:
        _cache.close()
    _cc.activate(None)
    # zero-point-inconsistent solutions that could not be re-solved are demoted (files renamed, not deleted)
    for fs in todo:
        for f in fs:
            r = Path(f['root']); nm = r.name; note = results.get(nm)
            if not note or not (note.get('zp_bad') or note.get('rms_bad') or note.get('hdr_bad')) or note.get('result') == 'accepted':
                continue
            note['demoted'] = True; n_demoted += 1
            _why = (f"solution > {JWST_MAX_HEADER_OFFSET_MAS:.0f} mas from its Gaia-tied JWST header (spurious)" if note.get('hdr_bad') else
                    f"zero point {note.get('zp'):+.2f} vs {note.get('zp_ref')} for its filter" if note.get('zp_bad') else
                    f"residual sigma {note.get('rms')} px > {GROUP_RMS_FACTOR:g} x its visit group's median")   # 12-05 fix 6
            log(f"    [{_ts()}] {nm}: {_why} and no sibling-consistent re-solution -> demoted to failed")
            if apply:
                st = _status(r)
                kf = _keyed_for_write(r)
                _suf = '_rejected_zp.csv' if note.get('zp_bad') else '_rejected_rms.csv'
                for w in ('matched', 'transformation'):
                    if kf[w].exists():
                        _mf().guard_write(kf[w])
                        kf[w].rename(kf[w].with_name(kf[w].name.replace('.csv', _suf)))
                _write_status(r, {'status': 'failed', 'n_matched': 0, 'params': st.get('params'),
                                  **{k: st[k] for k in ('match_motion', 'match_motion_discs', 'match_rules') if st.get(k)},
                                  'reason': f"{_why} (spurious solution); visit-group completion could not re-solve it",
                                  'group_pass': note}, path=kf['status'])
                n_changed += 1
    # record the final per-group signature in every member, so an unchanged group is skipped next time
    if apply:
        for fs in todo:
            sig = light_signature(fs, params_key)
            for f in fs:
                r = Path(f['root']); st = _status(r)
                if not st:
                    continue
                gp = dict(st.get('group_pass', {})); gp.update(results.get(r.name, {})); gp['sig'] = sig
                gp.setdefault('version', GROUP_PASS_VERSION)
                st['group_pass'] = gp
                if st.get('group_pass') == _status(r).get('group_pass'):
                    continue                     # nothing new to record
                # 12-19 ps3g (user-approved sculptor_26 fix): this write only RECORDS the group signature / notes (no
                # match changed: accepted results were already installed by _accept).  Under BP3M_REQUIRE_CACHED=1 a
                # finalized key that this run did not create stays untouched -- skip the bookkeeping instead of failing.
                # Cost: the group is re-checked on a later run (its signature is not recorded).
                _sp = _keyed_for_write(r)['status']
                if (os.environ.get('BP3M_REQUIRE_CACHED') == '1' and _sp.exists()
                        and str(_sp.resolve()) not in _mf()._CREATED and _mf().finalized(r, _mf()._key_of(_sp))):
                    log(f"    BP3M_REQUIRE_CACHED: group-pass signature not recorded for {r.name} (finalized key, "
                        f"{_sp.name} left unchanged)")
                    continue
                _write_status(r, {k: v for k, v in st.items() if k != 'timestamp'},
                              path=_keyed_for_write(r)['status'])          # 11-29: keyed status (legacy never rewritten)
    acc = sum(1 for v in results.values() if v.get('result') == 'accepted')
    rec_fail = sum(1 for v in results.values() if v.get('result') == 'accepted' and v.get('cls') == 'failed')
    rec_sus = sum(1 for v in results.values() if v.get('result') == 'accepted' and v.get('cls') == 'suspect')
    gain = sum(v.get('n_after', 0) - v.get('n_before', 0) for v in results.values() if v.get('result') == 'accepted')
    log(f"  [{_ts()}] visit-group completion done: {acc} image(s) improved ({rec_fail} failed recovered, "
        f"{rec_sus} suspect re-solved), {n_demoted} spurious solution(s) demoted, {gain:+d} matched stars in total")
    return n_changed


# ---------------------------------------------------------------------------
# JWST: sibling-predicted transformations for frames without a Gaia solution (2026-10-07)
# ---------------------------------------------------------------------------

PREALIGN_CACHE_VERSION = 1   # bump on any change to write_jwst_sibling_prealign / classify / consensus logic


def _prealign_member_sig(f: dict) -> list:
    """Everything a Member (and the prealign file it may own) is built from: status, match, transformation,
    catalogue and image (size + mtime), and the current transformation_prealign.csv."""
    r = Path(f['root'])

    def _st(p):
        try:
            st = Path(p).stat()
            return [st.st_size, st.st_mtime_ns]
        except OSError:
            return None
    m = _mf()      # d4k-jwst: the files of the run's key (keyed status / match / transformation / prealign)
    return [r.name, file_md5(m.path(r, 'status')), file_md5(m.path(r, 'matched')),
            file_md5(m.path(r, 'transformation')), _st(f['catalog']), _st(f['flc']),
            file_md5(m.prealign_path(r))]


def _prealign_group_sig(fs: list) -> str:
    blob = json.dumps({'v': PREALIGN_CACHE_VERSION, 'gp': GROUP_PASS_VERSION, 'min_sib': MIN_SIB_MATCHES,
                       'spread': PREALIGN_MAX_SPREAD_PX, 'low_n': [LOW_N_MAX, LOW_N_MAX_OFFSET_MAS],
                       'members': sorted(_prealign_member_sig(f) for f in fs)}, sort_keys=True, default=str)
    return hashlib.md5(blob.encode()).hexdigest()[:16]


def _jwst_tel_dir(folders: list) -> "Path | None":
    """{field}/JWST for folders laid out as {field}/JWST/mastDownload/JWST/<image>, else None."""
    try:
        r = Path(folders[0]['root'])
        return r.parents[2] if r.parents[1].name == 'mastDownload' else None
    except (IndexError, KeyError):
        return None


def write_jwst_sibling_prealign(folders: list, log=print) -> int:
    """For every JWST frame of a visit group WITHOUT a usable Gaia solution (cross-match failed, or demoted as
    spurious) write <image>/transformation_prealign.csv: the transformation.csv-schema affine predicted from the
    trusted siblings' consensus header error (the frame's own header + the visit's shared error).  The v1 loader
    admits such frames with zero stars and the solver's link prior (bp3m.jwst_links) ties their transformation to
    the matched detectors of the visit; v2 then couples them through the faint HST/JWST-common stars.  In the
    sparse M31-satellite fields (And XIV: 125/154 frames unmatched) the G < 19 Gaia stars are saturated in the
    300 s NIRCam frames, so this is the only way the SW detectors enter the solve.  Returns the number written;
    stale files of frames that have their own good solution are removed."""
    # Groups whose members' inputs and prealign files are unchanged since the last call are skipped
    # (2026-10-12: building Member() for all 2833 47Tuc_JWST_dev frames took 23 min although every group was
    # unchanged).  The header-only grouping shares the group pass's visit_groups_cache.json.
    _tel = _jwst_tel_dir(folders) if folders else None
    groups = light_groups(folders, (_tel / 'visit_groups_cache.json') if _tel is not None else None)
    _cpath = (_tel / 'jwst_prealign_cache.json') if _tel is not None else None
    if _cpath is not None and _mf().mode() == 'params':      # d4k-jwst: one cache per field-level key
        _cpath = _tel / f"jwst_prealign_cache_{_mf().run_key(_mf().params_common())}.json"
    try:
        _cache = json.loads(_cpath.read_text()) if _cpath is not None and _cpath.exists() else {}
    except Exception:
        _cache = {}
    _new_cache = {}
    n_written = n_removed = n_nocons = n_skipped = 0
    for fs in groups:
        _gkey = ','.join(sorted(Path(f['root']).name for f in fs))
        _sig = _prealign_group_sig(fs)
        _c = _cache.get(_gkey)
        if _c is not None and _c.get('sig') == _sig:
            n_written += int(_c.get('n_written', 0)); n_nocons += int(_c.get('n_nocons', 0))
            n_skipped += 1; _new_cache[_gkey] = _c
            continue
        _counts = _process_prealign_group(fs)
        n_written += _counts[0]; n_removed += _counts[1]; n_nocons += _counts[2]
        _new_cache[_gkey] = {'sig': _prealign_group_sig(fs), 'n_written': _counts[0], 'n_nocons': _counts[2]}
    if _cpath is not None:
        try:
            _tmp = _cpath.with_name(_cpath.name + '.tmp')
            _tmp.write_text(json.dumps(_new_cache)); _tmp.replace(_cpath)
        except Exception:
            pass
    log(f"  [{_ts()}] JWST sibling pre-alignment: {n_written} unmatched frame(s) given a sibling-predicted "
        f"transformation_prealign.csv ({n_nocons} without a consistent sibling consensus, {n_removed} stale file(s) removed; "
        f"{n_skipped}/{len(groups)} group(s) unchanged, skipped)")
    return n_written


def _process_prealign_group(fs: list) -> tuple:
    """One visit group of write_jwst_sibling_prealign -> (n_written, n_removed, n_nocons)."""
    n_written = n_removed = n_nocons = 0
    ms = [m for m in (Member(f) for f in fs) if not m.empty and getattr(m, 'telescope', 'HST') == 'JWST']
    if not ms:
        return 0, 0, 0
    info = classify(ms, {})
    trusted = [m for m in ms if info[m.name]['cls'] == 'trusted']
    for m in ms:
        pre = _mf().prealign_path(m.root)          # d4k-jwst: transformation_prealign_<key>.csv (legacy file never touched)
        if m.ok and info[m.name]['cls'] != 'suspect':
            if pre.exists():
                _mf().guard_write(pre, 'prealign file'); pre.unlink(); n_removed += 1
            continue
        cons = consensus(m, [s for s in trusted if s is not m])
        if cons is None or cons[1] > PREALIGN_MAX_SPREAD_PX:
            n_nocons += 1
            if pre.exists():
                _mf().guard_write(pre, 'prealign file'); pre.unlink(); n_removed += 1
            continue
        (M, t), spread, n_sib = cons
        A_, B_, C_, D_ = M[0, 0], M[0, 1], M[1, 0], M[1, 1]
        fr = m.params
        vals = dict(A=A_, B=B_, C=C_, D=D_, xs_o=m.c[0], ys_o=m.c[1], xt_o=t[0], yt_o=t[1],
                    ratio=float(np.sqrt(abs(A_ * D_ - B_ * C_))), rot_deg=float(np.degrees(np.arctan2(B_ - C_, A_ + D_))),
                    on_skew=0.5 * (A_ - D_), off_skew=0.5 * (B_ + C_), zp=np.nan,
                    ra_cen=fr['ra_cen'], dec_cen=fr['dec_cen'], x_cen=fr['x_cen'], y_cen=fr['y_cen'],
                    pixel_scale=fr['pixel_scale'], orientat=fr['orientat'], prealign_anchor=np.nan,
                    initial_scale=fr.get('initial_scale', np.nan), initial_scale_header=fr.get('initial_scale_header', np.nan),
                    n_match=0, rms_px=float(spread), n_siblings=int(n_sib), prealign_source='jwst_visit_siblings')
        _mf().guard_write(pre, 'prealign file'); _mf().mark_created(pre)
        pd.DataFrame({'parameter': list(vals), 'value': list(vals.values())}).to_csv(pre, index=False)
        n_written += 1
    return n_written, n_removed, n_nocons
