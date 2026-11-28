"""
Photometric-consistency gate for HST x Euclid pairs (user 2026-11-18, as the CFHT / HST matchers' ANCHOR-tier magnitude gate).
A GATE ONLY: it decides which pairs are accepted; it never enters the likelihood (no magnitude term, no weights).

OPT-IN: BP3M_EUCLID_MAGGATE=1.  Off: nothing here runs (the class-aware v1 match and the v2 pass are unchanged).

Per HST image x Euclid (VIS):
  dm = VIS - HST_AB
  model dm = ZP_g + c_g * colour_g, with colour group g:
      'nisp' : the NISP colour of the Euclid detection from the store (cal_c_nisp) -- the only colour used (user 11-18);
      'none' : else no colour (ZP only; the gate is wider because its sigma is that group's own scatter).
      ('hst' : an HST two-filter colour, only with BP3M_EUCLID_MAGGATE_HSTCOLOUR=1, kept for the assessment comparison.)
  ZP / colour slope fitted per image and group on REFERENCE pairs (Gaia stars + n>=3 point-like Euclid sources, HST point-like),
  iteratively 3-sigma clipped; a group with < MIN_REF references uses the image's ZP-only fit (colour slope 0).
  No Gaia colours or magnitudes are used anywhere (user rule: native photometry only).
Gate: |res| < max(k * sigma(filter, class, HST-mag bin, colour group), floor), sigma = robust sd of the n>=3 reference residuals after
  the colour term (fallbacks: drop the colour group, then the filter); point-like k = K_PT, floor FLOOR_PT; extended (galaxies:
  aperture vs PSF magnitudes differ) k = K_EXT, floor FLOOR_EXT.
Eddington-aware: where the PREDICTED VIS (HST + ZP + colour term) is within EDD_MARGIN mag of the store's VIS limit (turnover of the
  detection counts) the gate is widened by EDD_WIDEN mag, so real faint matches -- which bend bright at the VIS limit -- are not cut.
  Pairs without a usable residual (no references in the image) are never rejected (gate_mag = inf).
Audit columns: dm_res, gate_mag, rejected_by_mag (+ colour_group).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

ENV = 'BP3M_EUCLID_MAGGATE'
K_PT, FLOOR_PT = 5.0, 0.3
K_EXT, FLOOR_EXT = 5.0, 0.75
EDD_MARGIN = 1.0
EDD_WIDEN = 2.0
MIN_REF = 15
MIN_SIG = 20
# user 11-18: the colour term uses the EUCLID (NISP) colour only -- HST often lacks a second band and the rule must be general; set
# USE_HST_COLOUR = True only for the comparison of the assessment (the HST two-filter colour group 'hst')
USE_HST_COLOUR = os.environ.get('BP3M_EUCLID_MAGGATE_HSTCOLOUR', '') == '1'
MBINS = (-99.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 99.0)


def enabled() -> bool:
    return os.environ.get(ENV, '') == '1'


def rsd(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else np.nan


def vis_limit(vis):
    """Store VIS limit = turnover (peak) of the differential detection counts, 0.1 mag bins, smoothed over 3 bins."""
    v = np.asarray(vis, float); v = v[np.isfinite(v) & (v > 10) & (v < 32)]
    h, e = np.histogram(v, bins=np.arange(14.0, 32.0, 0.1))
    hs = np.convolve(h, np.ones(3) / 3, mode='same')
    return float(0.5 * (e[np.argmax(hs)] + e[np.argmax(hs) + 1]))


def _fit(dm, c=None):
    """Robust ZP (+ slope) fit, iterative 3-sigma clip; returns (zp, slope, n_used, rsd_before, rsd_after)."""
    dm = np.asarray(dm, float)
    ok = np.isfinite(dm) & (np.isfinite(c) if c is not None else True)
    if ok.sum() < 3:
        return np.nan, 0.0, 0, np.nan, np.nan
    zp, b = float(np.median(dm[ok])), 0.0
    s0 = rsd(dm[ok])
    keep = ok.copy()
    for _ in range(5):
        if c is not None and keep.sum() >= MIN_REF:
            A = np.c_[np.ones(keep.sum()), c[keep]]
            zp, b = np.linalg.lstsq(A, dm[keep], rcond=None)[0]
            r = dm - zp - b * np.where(np.isfinite(c), c, 0.0)
        else:
            zp = float(np.median(dm[keep])); b = 0.0; r = dm - zp
        s = rsd(r[keep]); new = ok & (np.abs(r - np.median(r[keep])) < 3 * max(s, 0.02))
        if (new == keep).all():
            break
        keep = new
    return float(zp), float(b), int(keep.sum()), s0, rsd(r[keep])


def assess(D, vis_lim):
    """D: one row per HST x Euclid PAIR with columns image, filt, cls ('pt' / 'ext' / 'gaia'), ref (bool: reference pair),
    hmag (HST AB), vis (Euclid VIS), col_h (HST colour or NaN), col_n (NISP colour or NaN).
    Returns (D + colour_group, dm_res, vis_pred, gate_mag, rejected_by_mag; fits per image / group; sigma table)."""
    D = D.copy()
    D['dm'] = D.vis - D.hmag
    if not USE_HST_COLOUR:
        D['col_h'] = np.nan
    D['colour_group'] = np.where(np.isfinite(D.col_h), 'hst', np.where(np.isfinite(D.col_n), 'nisp', 'none'))
    D['dm_res'] = np.nan; D['vis_pred'] = np.nan
    fits = []
    for im, g in D.groupby('image'):
        r = g[g.ref]
        zp0, _, n0, s0, s0a = _fit(r.dm.to_numpy())
        if not np.isfinite(zp0):
            fits.append(dict(image=im, group='none', zp=np.nan, slope=0.0, n_ref=int(len(r)), rsd_before=np.nan, rsd_after=np.nan))
            continue
        for grp, col in (('hst', 'col_h'), ('nisp', 'col_n'), ('none', None)):
            m = g.colour_group == grp
            if not m.any():
                continue
            if col is None:
                zp, b, n, sb, sa = zp0, 0.0, n0, s0, s0a; c = np.zeros(m.sum())
            else:
                rr = r[r.colour_group == grp]
                if len(rr) >= MIN_REF:
                    zp, b, n, sb, sa = _fit(rr.dm.to_numpy(), rr[col].to_numpy())
                    # the colour gain is reported against the SAME references' ZP-only scatter
                    sb = rsd(rr.dm.to_numpy() - np.median(rr.dm.to_numpy()))
                else:
                    zp, b, n, sb, sa = zp0, 0.0, len(rr), np.nan, np.nan
                c = g.loc[m, col].to_numpy()
            pred = zp + b * c
            D.loc[g.index[m], 'dm_res'] = g.dm[m].to_numpy() - pred
            D.loc[g.index[m], 'vis_pred'] = g.hmag[m].to_numpy() + pred
            fits.append(dict(image=im, filt=g.filt.iloc[0], group=grp, zp=zp, slope=b, n_ref=n, rsd_before=sb, rsd_after=sa))
    F = pd.DataFrame(fits)
    D['mbin'] = pd.cut(D.hmag, MBINS, labels=False)
    # galaxies: Euclid extended, or HST not point-like (aperture vs PSF magnitudes differ) -> the loose 'ext' gate
    D['cls_g'] = np.where((D.cls == 'ext') | ((D.cls != 'gaia') & ~D.star.astype(bool)), 'ext', 'pt') if 'star' in D else np.where(D.cls == 'ext', 'ext', 'pt')
    R = D[D.n3 & np.isfinite(D.dm_res)]                                                # sigma from the n>=3 pairs (all classes)
    keys = [['filt', 'cls_g', 'mbin', 'colour_group'], ['filt', 'cls_g', 'mbin'], ['cls_g', 'mbin']]
    # sigma AND centre per bin: galaxies' VIS (aperture) vs HST (PSF) magnitudes are offset from the point-source ZP, so the gate is
    # centred on the bin's median residual of the n>=3 pairs (dm_res = residual about that centre; dm_off = before centring)
    D['sigma'] = np.nan; D['centre'] = np.nan; D['sigma_level'] = -1
    tabs = []
    for lev, k in enumerate(keys):
        t = R.groupby(k).dm_res.agg([('sig', rsd), ('cen', 'median'), ('n', 'size')]).reset_index()
        t = t[t.n >= MIN_SIG]; tabs.append(t.assign(level=lev))
        need = ~np.isfinite(D.sigma)
        if not need.any():
            break
        j = D.loc[need, k].merge(t, on=k, how='left')
        D.loc[need, 'sigma'] = j.sig.to_numpy(); D.loc[need, 'centre'] = j.cen.to_numpy()
        D.loc[need & np.isfinite(D.sigma), 'sigma_level'] = lev
    S = pd.concat(tabs, ignore_index=True)
    D['dm_off'] = D.dm_res
    D['dm_res'] = D.dm_off - D.centre.fillna(0.0)
    k_ = np.where(D.cls_g == 'ext', K_EXT, K_PT); fl = np.where(D.cls_g == 'ext', FLOOR_EXT, FLOOR_PT)
    gate = np.maximum(k_ * D.sigma.to_numpy(), fl)
    gate = np.where(np.isfinite(gate), gate, np.inf)                                   # no sigma -> no gate
    # Eddington zone = the PREDICTED VIS (HST + ZP + colour term) within EDD_MARGIN of the limit: a real match there is detected only on
    # an upward fluctuation (bends bright), so the gate is widened by EDD_WIDEN.  The OBSERVED VIS is not used for the zone: a bright
    # HST source paired with a VIS-limit noise / cosmic-ray detection is exactly the chance pair the gate must catch.
    edd = D.vis_pred.to_numpy() > vis_lim - EDD_MARGIN
    D['eddington_zone'] = edd
    D['gate_mag'] = np.where(~np.isfinite(D.dm_res.to_numpy()), np.inf, np.where(edd, gate + EDD_WIDEN, gate))
    D['rejected_by_mag'] = np.abs(D.dm_res.fillna(0.0)) > D.gate_mag
    D['vis_lim'] = vis_lim
    return D, F, S


def report(D, label=''):
    """Per HST-mag bin: fraction of chance-like (n=1) / n=2 / n>=3 pairs removed, by class."""
    D = D.copy()
    D['ncls'] = np.where(D.n3, 'n>=3', np.where(D.ndet == 2, 'n=2', 'n=1')) if 'ndet' in D else np.where(D.n3, 'n>=3', 'n<3')
    T = D.groupby(['cls_g', 'ncls', 'mbin']).agg(n=('rejected_by_mag', 'size'), rejected=('rejected_by_mag', 'mean'),
                                                 gate_on=('eddington_zone', lambda g: float((~g).mean()))).reset_index()
    T['hst_mag'] = T.mbin.map(lambda b: f'{MBINS[int(b)]:g}-{MBINS[int(b) + 1]:g}' if np.isfinite(b) else '?')
    return T




# ── match tables (class-aware v1 match): pair table, post-pass ────────────────
def image_filter(img_dir):
    from astropy.io import fits
    from pathlib import Path
    img_dir = Path(img_dir)
    h0 = fits.getheader(img_dir / f'{img_dir.name}_flc.fits', 0)
    for k in ('FILTER', 'FILTER1', 'FILTER2'):
        v = str(h0.get(k, ''))
        if v.startswith('F'):
            return v
    return '?'


def build_pairs(hst_root, L, store_root, images, ndet_lookup=None, ext_spread=0.005):
    """One row per (image, HST detection) pair from matched_<L>.csv: VIS = median over the pair's Euclid exposure rows, NISP colour
    (store cal_c_nisp, median), Euclid SPREAD_MODEL (median), class, n_det (src_ndet column, else ndet_lookup[(image, hst_index)]),
    HST AB + point-like flag; HST colour from other-filter HST images matched to the SAME Euclid detections (partner filter = the most
    common other filter of the image's pairs).  Returns (pairs, rows) -- rows = the raw match rows (for rewriting)."""
    from pathlib import Path
    hst_root, store_root = Path(hst_root), Path(store_root)
    parts = []
    for im in images:
        p = hst_root / im / f'matched_{L}.csv'
        if not p.exists():
            continue
        M = pd.read_csv(p, dtype={'gaia_source_id': str})
        M['image'] = im; M['filt'] = image_filter(hst_root / im)
        parts.append(M)
    A = pd.concat(parts, ignore_index=True)
    A['gid'] = A.gaia_source_id.fillna('').astype(str).replace({'nan': ''})
    u, d, s = f'{L}_expnum', f'{L}_ext', f'{L}_src_index'
    Q = []
    for unit in np.unique(A[u].astype(np.int64)):
        q = pd.read_parquet(store_root / 'quads' / f'{int(unit)}.parquet', columns=['det', 'src_index', 'cal_c_nisp', 'spread_model'])
        Q.append(q.assign(**{u: int(unit)}).rename(columns={'det': d, 'src_index': s}))
    Q = pd.concat(Q, ignore_index=True)
    A = A.merge(Q, on=[u, d, s], how='left')
    agg = dict(vis=(f'{L}_rmag', 'median'), hmag=('hst_mag_ab', 'first'), star=('hst_is_star', 'first'), filt=('filt', 'first'),
               cnisp=('cal_c_nisp', 'median'), spread=('spread_model', 'median'), gid=('gid', 'max'), n_rows=(u, 'size'))
    if 'src_class' in A:
        agg.update(src_class=('src_class', 'first'), ndet=('src_ndet', 'max'))
    P = A.groupby(['image', 'hst_index']).agg(**agg).reset_index()
    if 'ndet' not in P:
        P['ndet'] = [ndet_lookup.get((a, int(b)), -1) for a, b in zip(P.image, P.hst_index)] if ndet_lookup else -1
    isg = P.gid.str.len() > 3
    if 'src_class' in P:
        P['cls'] = np.where(isg & (P.src_class == 'gaia'), 'gaia', np.where(P.src_class == 'ext', 'ext', 'pt'))
    else:
        P['cls'] = np.where(isg, 'gaia', np.where(P.spread > ext_spread, 'ext', 'pt'))
    P['n3'] = (P.ndet >= 3) | (P.cls == 'gaia')
    P['ref'] = (P.cls == 'gaia') | ((P.cls == 'pt') & P.n3 & P.star.astype(bool))
    # HST colour through shared Euclid detections
    key = A[['image', 'hst_index', f'{L}_source_id', 'filt', 'hst_mag_ab']].rename(columns={f'{L}_source_id': 'sid'})
    per = key.groupby(['sid', 'filt']).hst_mag_ab.median().rename('m').reset_index()
    X = key[['image', 'hst_index', 'sid', 'filt']].merge(per.rename(columns={'filt': 'f2'}), on='sid')
    X = X[X.f2 != X.filt]
    P['col_h'] = np.nan; P['partner'] = ''
    if len(X):
        Xm = X.groupby(['image', 'hst_index', 'f2']).m.median().rename('m2').reset_index()
        part = Xm.groupby(['image', 'f2']).size().rename('n').reset_index().sort_values('n', ascending=False).drop_duplicates('image')
        Xm = Xm.merge(part[['image', 'f2']], on=['image', 'f2'])
        P = P.merge(Xm.rename(columns={'f2': 'partner_', 'm2': 'm_partner'}), on=['image', 'hst_index'], how='left')
        P['col_h'] = P.m_partner - P.hmag; P['partner'] = P.partner_.fillna('')
        P = P.drop(columns=['partner_', 'm_partner'])
    P['col_n'] = P.cnisp
    return P, A


def gate_v1_tables(hst_root, L, store_root, images, log=print):
    """Post-pass of the class-aware v1 match (BP3M_EUCLID_MAGGATE=1): gate every (image, HST detection) pair; rejected pairs' rows move
    from matched_<L>.csv to magrej_<L>.csv (rejected_by_mag True); kept rows get dm_res / gate_mag / rejected_by_mag False.  Gaia-class
    pairs (Euclid calibrator with Gaia astrometry, conflicts already removed) are never rejected.  Returns per-image counts."""
    from pathlib import Path
    import json
    hst_root, store_root = Path(hst_root), Path(store_root)
    P, A = build_pairs(hst_root, L, store_root, images)
    vl = vis_limit(pd.concat([pd.read_parquet(store_root / 'quads' / f'{int(x)}.parquet', columns=['mag']).mag
                              for x in np.unique(A[f'{L}_expnum'].astype(np.int64))[:50]]))
    D, F, S = assess(P, vl)
    D.loc[D.cls == 'gaia', 'rejected_by_mag'] = False
    out = {}
    for im, g in D.groupby('image'):
        p = hst_root / im / f'matched_{L}.csv'
        M = pd.read_csv(p, dtype={'gaia_source_id': str})
        M = M.merge(g[['hst_index', 'dm_res', 'gate_mag', 'rejected_by_mag', 'colour_group']], on='hst_index', how='left')
        M['rejected_by_mag'] = M.rejected_by_mag.fillna(False).astype(bool)
        rej = M[M.rejected_by_mag]; keep = M[~M.rejected_by_mag]
        keep.to_csv(p, index=False)
        if len(rej):
            rej.to_csv(hst_root / im / f'magrej_{L}.csv', index=False)
        sp = hst_root / im / f'xmatch_{L}_status.json'
        if sp.exists():
            js = json.loads(sp.read_text()); js.setdefault('keys', {})['mag_gate'] = dict(
                n_pairs=int(len(g)), n_pairs_rejected=int(g.rejected_by_mag.sum()), n_rows_rejected=int(len(rej)), vis_lim=vl)
            if not len(keep):
                js['status'] = 'failed'; js['reason'] = (js.get('reason') or '') + ' all pairs rejected by the magnitude gate'
            js['n_matched'] = int(len(keep)); sp.write_text(json.dumps(js, indent=2))
        out[im] = (int(len(g)), int(g.rejected_by_mag.sum()))
    log(f'  magnitude gate (BP3M_EUCLID_MAGGATE=1): VIS limit {vl:.2f}; {sum(v[1] for v in out.values())} of {sum(v[0] for v in out.values())} '
        f'pairs rejected over {len(out)} images (rows -> magrej_{L}.csv)')
    return out, D, F, S


__all__ = ['enabled', 'vis_limit', 'assess', 'report', 'rsd', 'image_filter', 'build_pairs', 'gate_v1_tables']
