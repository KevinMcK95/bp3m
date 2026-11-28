"""
Photometric gate on the GaiaHub HST x Gaia cross-match pairs (matched_gaia.csv) -- coordinator / user 2026-11-18 audit
(runs_1118/gaiahub_audit): the cross-match accepted G 16-17 <-> HST AB 24.6-27 pairs (COSMOS j8pu5bn*: four wholly false frames; Draco,
Fornax, Pic I, Ret II: 1-9 false pairs per image), which the internal frame check cannot see.

OPT-IN: BP3M_GAIA_MAGGATE=1 (default off; off = nothing here runs, every caller reads matched_gaia.csv exactly as before).
A GATE ONLY: rows are kept or dropped; no magnitude ever enters a likelihood.  matched_gaia.csv on disk is never modified.

Per pair: r = HST AB (catalogue mag_ab of the image's native filter) - Gaia G - relation(filter, BP-RP): a robust quadratic in Gaia BP-RP
per filter (user 11-18: BP-RP may set the expected offset; gaia_pair_gate_relation_1118.json, fitted on the 13 audited fields), the
colour-free per-filter median for stars without BP-RP.  Flag:
  r > R_RED (filters F475W and redder), blue filters (F225W / F275W / F336W / F435W / F438W) r > R_BLUE_COL with BP-RP, r > R_BLUE
  without (real very red stars reach r ~ 4.9 colour-free), r < R_NEG;
  saturated HST detections (n_sat > 0) are never flagged; a filter without a relation is never flagged (logged as 'no_relation').
Image: >= MIN_CONSISTENT consistent (unflagged) pairs, else the image has NO usable Gaia frame (its Gaia path is dropped; with the
Euclid anchor on, it is anchored like a Gaia-failed image).
Audit (gate()): gaia_dmag_res, gaia_mag_flag, rejected_by_gaia_mag per row; image summary dict.

POSITIONAL CHECK, OPT-IN BP3M_GAIA_POSGATE=1 (default off; needs BP3M_GAIA_POSGATE_LABEL=euclid_<tag>, threshold BP3M_GAIA_POSGATE_N,
default POS_N = 20): a matching aid only (nothing from Euclid enters the HST x Gaia likelihood).  For images with a Euclid anchor
(<label>_anchor.json written by euclid_anchor.anchor_field): z = |Gaia position - HST detection| / sigma through the anchor frame, Gaia
fully 5D-propagated with its 5x5 covariance for 5p/6p stars, GaiaHub's position with POSGATE_PM_2P = 5 mas/yr x |t - 2016| for 2p stars,
the HST detection at its catalogue x_gdc (euclid_anchor.own_pair_posgate); pairs with z > N are dropped (audit: gaia_pos_z,
rejected_by_gaia_pos).  Images without an anchor are not checked.  It is never applied inside the anchor stage itself.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

ENV = 'BP3M_GAIA_MAGGATE'
ENV_POS, ENV_POS_LABEL, ENV_POS_N = 'BP3M_GAIA_POSGATE', 'BP3M_GAIA_POSGATE_LABEL', 'BP3M_GAIA_POSGATE_N'
POS_N = 20.0
MIN_CONSISTENT = 3
# TELESCOPE-AGNOSTIC table (user 11-18: the gate may become general for every Gaia cross-match, HST / JWST / ground): one entry per
# '<telescope>:<band>' with the relation (native AB - G) = robust quadratic in Gaia BP-RP (clamped to the fitted colour range; the
# colour-free median for stars without BP-RP or entries without 'poly') and the entry's thresholds r_hi_col / r_hi_nocol / r_lo.
# 11-18 HST values: F475W and redder 2.5 / 2.5 / -3; F225W-F438W 4.0 (with BP-RP) / 5.0 (without) / -3.  Nothing telescope-specific
# lives outside the table except the catalogue adapters below (ADAPTERS).
import json as _json
TABLE = _json.loads((Path(__file__).with_name('gaia_pair_gate_table_1118.json')).read_text())['entries']
REL = TABLE                                            # (back-compat name)


def expected_offset(key, bp_rp):
    e = TABLE.get(key)
    if e is None:
        return np.nan, False
    if 'poly' in e and np.isfinite(bp_rp):
        lo, hi = e['bp_rp_range']
        return float(np.polyval(e['poly'], min(max(bp_rp, lo), hi))), True
    return float(e['median']), False


_bprp_cache: dict = {}


def _bp_rp(img_dir):
    """source_id -> BP-RP of the field's Gaia tables (cached per field)."""
    fd = Path(img_dir).parents[3]
    if fd not in _bprp_cache:
        from bp3m.data_loader_flc import resolve_gaia_csvs
        gl = pd.concat([pd.read_csv(p, usecols=lambda c: c in ('source_id', 'SOURCE_ID', 'bp_rp')).rename(columns={'SOURCE_ID': 'source_id'})
                        for p in resolve_gaia_csvs(fd)[0]]).drop_duplicates('source_id')
        _bprp_cache[fd] = dict(zip(gl.source_id.astype(np.int64), gl.bp_rp.astype(float))) if 'bp_rp' in gl else {}
    return _bprp_cache[fd]


def enabled() -> bool:
    return os.environ.get(ENV, '') == '1'


def pos_enabled() -> bool:
    return os.environ.get(ENV_POS, '') == '1'


def any_enabled() -> bool:
    return enabled() or pos_enabled()


def _pos_z(img_dir, hst_index):
    """z of each pair from the Euclid anchor JSON (<label>_anchor.json, euclid_anchor.own_pair_posgate); NaN where unavailable."""
    import json
    lab = os.environ.get(ENV_POS_LABEL, '')
    if not lab:
        raise RuntimeError(f'{ENV_POS}=1 needs {ENV_POS_LABEL}=euclid_<tag> (the anchor JSONs to read; no fallback)')
    f = Path(img_dir) / f'{lab}_anchor.json'
    z = np.full(len(hst_index), np.nan)
    if not f.exists():
        return z, 'no_anchor_json'
    j = json.loads(f.read_text())
    if not j.get('anchor_ok') or 'own_gaia_pairs_posgate_z' not in j:
        return z, 'no_anchor'
    mp = {int(h): (np.nan if v is None else float(v)) for h, v in zip(j['own_gaia_pairs_hst_index'], j['own_gaia_pairs_posgate_z'])}
    return np.array([mp.get(int(h), np.nan) for h in hst_index]), 'ok'


_filt_cache: dict = {}


def _hst_adapter(img_dir, idx):
    """HST catalogue adapter: (band key, native AB magnitudes, saturated flags) for catalogue rows idx."""
    from astropy.io import fits
    img_dir = Path(img_dir)
    with fits.open(img_dir / f'{img_dir.name}_flc_catalog.fits', memmap=False) as h:
        c = h[1].data; mab = np.asarray(c['mag_ab'], float); nsat = np.asarray(c['n_sat'], int)
    return f'HST:{image_filter(img_dir)}', mab[idx], nsat[idx] > 0


ADAPTERS = {'HST': _hst_adapter}


def image_filter(img_dir) -> str:
    img_dir = Path(img_dir)
    if img_dir not in _filt_cache:
        from astropy.io import fits
        h0 = fits.getheader(img_dir / f'{img_dir.name}_flc.fits', 0)
        _filt_cache[img_dir] = next((str(h0.get(k)) for k in ('FILTER', 'FILTER1', 'FILTER2') if str(h0.get(k, '')).startswith('F')), '?')
    return _filt_cache[img_dir]


def gate(img_dir, match: pd.DataFrame, pos=True, telescope='HST'):
    """Returns (match with audit columns, kept mask, image summary).  match = the Gaia cross-match rows (needs hst_index, gaia_gmag;
    the native AB magnitude hst_mag_ab is read from the catalogue through the telescope's adapter when missing)."""
    img_dir = Path(img_dir)
    m = match.copy()
    hi = m.hst_index.to_numpy(int)
    key, cab, sat = ADAPTERS[telescope](img_dir, hi)
    f = key.split(':', 1)[1]
    hab = m.hst_mag_ab.to_numpy(float) if 'hst_mag_ab' in m else cab
    G = m.gaia_gmag.to_numpy(float) if 'gaia_gmag' in m else np.full(len(m), np.nan)
    bm = _bp_rp(img_dir)
    sid = pd.to_numeric(m.gaia_source_id, errors='coerce')
    col = np.array([bm.get(int(v), np.nan) if pd.notna(v) else np.nan for v in sid])
    ex = [expected_offset(key, c) for c in col]
    rel = np.array([e[0] for e in ex]); hc = np.array([e[1] for e in ex], bool)
    r = hab - G - rel
    e_ = TABLE.get(key, {})
    lim = np.where(hc, e_.get('r_hi_col', np.inf), e_.get('r_hi_nocol', np.inf))
    R_NEG = e_.get('r_lo', -np.inf)
    m['gaia_bp_rp_used'] = np.where(hc, col, np.nan)
    flag = np.where(sat, 'saturated', np.where(~np.isfinite(rel), 'no_relation', np.where(~np.isfinite(r), 'no_mag',
                    np.where(r > lim, 'hst_too_faint', np.where(r < R_NEG, 'hst_too_bright', 'ok')))))
    rej = np.isin(flag, ('hst_too_faint', 'hst_too_bright')) if enabled() else np.zeros(len(m), bool)
    m['gaia_dmag_res'] = r; m['gaia_mag_flag'] = flag; m['rejected_by_gaia_mag'] = rej
    # positional check (BP3M_GAIA_POSGATE=1; a matching aid: the Euclid anchor frame only decides which pairs are kept)
    rejp = np.zeros(len(m), bool); pstat = 'off'
    if pos and pos_enabled():
        zz, pstat = _pos_z(img_dir, hi)
        N = float(os.environ.get(ENV_POS_N, POS_N))
        rejp = np.isfinite(zz) & (zz > N)
        m['gaia_pos_z'] = zz; m['rejected_by_gaia_pos'] = rejp
    allrej = rej | rejp
    n_cons = int((~allrej).sum())
    summ = dict(image=img_dir.name, filt=f, n_pairs=int(len(m)), n_rejected=int(rej.sum()), n_rejected_pos=int(rejp.sum()), pos_status=pstat,
                n_consistent=n_cons, image_ok=bool(n_cons >= MIN_CONSISTENT or not allrej.any()))   # an image the gate leaves untouched keeps its frame
    rej = allrej
    return m, ~rej, summ


def gated_match(img_dir, match: pd.DataFrame, pos=True):
    """(kept rows, image_ok) -- the form the loaders use; image_ok False = no usable Gaia frame."""
    m, keep, s = gate(img_dir, match, pos=pos)
    return m[keep].reset_index(drop=True), s['image_ok']


__all__ = ['enabled', 'pos_enabled', 'any_enabled', 'gate', 'gated_match', 'image_filter', 'TABLE', 'ADAPTERS', 'expected_offset', 'MIN_CONSISTENT']
