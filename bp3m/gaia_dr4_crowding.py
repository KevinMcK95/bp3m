"""Gaia DR4 crowding inputs of the pop_fit input manifest q0 (gaia_inputs_q0.json "derived"; pop_fit session 12-03).

  n10     number of OTHER sources within 10.0 arcsec (great circle) over ALL GaiaSource rows (any solution type, no magnitude
          limit); the target itself removed by source_id (a target absent from GaiaSource is not subtracted)
  n10_56  the same count over AllSourceAstrometry rows with astro_pipeline 3 & astrometric_params 95 & quality_flag 0
Positions as catalogued (ref_epoch 2017.5), no epoch propagation, no AllSourceMatch dedup.  Complete counts: every mirror region
touched by any target's 15" disc is read (level-12 HEALPix pixels are ~52" wide, so a target's pixel + its 8 neighbours cover the
disc), then cut to the targets' bounding box + 15".  Re-implementation of pop_fit_review/dr4_online/systematics_dr4/count_n10_dr4.py
(same definitions; tests compare the two on a cone).  Known: a few sources have n10 < n10_56 (main-AGIS rows absent from GaiaSource),
kept as is and counted in the log.

Also returns the GaiaSource MARGIN NEIGHBOURS: every GaiaSource row within 15" of any target (source_id, ra, dec, G mag, G / BP / RP
fluxes), so a later smaller-radius (3.5") or flux-weighted count needs no new download."""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd

R_COUNT_ARCSEC = 10.0
R_MARGIN_ARCSEC = 15.0
NS12 = 2 ** 12
NBR_COLS = ['source_id', 'ra', 'dec', 'phot_g_mean_mag', 'phot_g_mean_flux', 'phot_bp_mean_flux', 'phot_rp_mean_flux']


def _chord(r_arcsec):
    return 2 * np.sin(np.radians(r_arcsec / 3600.0) / 2)


def uvec(ra, dec):
    ra, dec = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float))
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def touched_regions(ra, dec, regs) -> list:
    """Mirror regions holding any level-12 pixel within R_MARGIN of a target (own pixel + its 8 neighbours)."""
    import healpy as hp
    from .gaia_dr4_local import gaia_dr4_local as G4
    pix = hp.ang2pix(NS12, np.asarray(ra, float), np.asarray(dec, float), nest=True, lonlat=True).astype(np.int64)
    pix = np.unique(pix)
    nb = hp.get_all_neighbours(NS12, pix, nest=True).ravel()
    allp = np.unique(np.concatenate([pix, nb[nb >= 0]])).astype(np.int64)
    return sorted(set(G4.region_of_ids(allp << 35, regs)))


def _bbox_mask(ra, dec, lo_ra, hi_ra, lo_dec, hi_dec, wrap):
    m = (dec >= lo_dec) & (dec <= hi_dec)
    if wrap:
        return m
    return m & (ra >= lo_ra) & (ra <= hi_ra)


def _load(table, regs, bbox, cols, filt=None):
    import pyarrow.parquet as pq
    import pyarrow.compute as pc
    from .gaia_dr4_local import gaia_dr4_local as G4
    out = []
    for f in G4.files_in_regions(table, regs):
        t = pq.read_table(f, columns=cols)
        if filt is not None:
            t = t.filter(filt(t, pc))
        d = t.to_pandas()
        out.append(d[_bbox_mask(d['ra'].to_numpy(float), d['dec'].to_numpy(float), *bbox)])
    d = pd.concat(out, ignore_index=True) if out else pd.DataFrame({c: [] for c in cols})
    d['source_id'] = d['source_id'].astype(np.int64)
    if d['source_id'].duplicated().any():
        raise RuntimeError(f'{table}: duplicate source_id among the touched regions')
    return d


def counts(source_id, ra, dec) -> "tuple[pd.DataFrame, pd.DataFrame, dict]":
    """(per-target DataFrame source_id, n10, n10_56 in input order; GaiaSource margin neighbours; log dict)."""
    from scipy.spatial import cKDTree
    from .gaia_dr4_local import gaia_dr4_local as G4
    sid = np.asarray(source_id, np.int64); ra = np.asarray(ra, float); dec = np.asarray(dec, float)
    if len(np.unique(sid)) != len(sid):
        raise RuntimeError('crowding counts: duplicate target source_id')
    if not (np.isfinite(ra) & np.isfinite(dec)).all():
        raise RuntimeError('crowding counts: target without a position')
    regs_all = G4.same_regions(['gaia_source', 'all_source_astrometry'])
    regs = touched_regions(ra, dec, regs_all)
    m = R_MARGIN_ARCSEC / 3600.0 * 1.01
    cosd = max(np.cos(np.radians(min(89.0, np.max(np.abs(dec)) + m))), 1e-3)
    wrap = (np.ptp(ra) > 180) or np.max(np.abs(dec)) + m > 89.0
    # 12-16 store2: RA-wrap handling.  A window crossing RA 0 / 360 gets no RA cut (dec band only), as d4kin v2c does.  Every
    # production cone within 15" of RA 0 crosses it (ptp > 180 -> already wrapped), so this equals production there (census 1038:
    # 0 differences in n10 / n10_56 over all 10 near-RA-0 campaign cones).  Only a ONE-SIDED target set (all targets on one side,
    # within 15" of RA 0 / 360 -- e.g. a store tile ending at 360) differs: the old code cut the neighbours across RA 0.
    # BP3M_STORE_CROWD_ONESIDED=1 reproduces that old behaviour; a store build (BP3M_GAIA_STORE_BUILDING=1) refuses it.
    onesided = (not wrap) and ((ra.min() - m / cosd < 0.0) or (ra.max() + m / cosd > 360.0))
    if onesided and os.environ.get('BP3M_STORE_CROWD_ONESIDED') == '1':
        if os.environ.get('BP3M_GAIA_STORE_BUILDING') == '1':
            raise RuntimeError('crowding counts: one-sided RA-0 target set under BP3M_STORE_CROWD_ONESIDED=1 in a store build '
                               '(truncated n10 / n10_56 must never enter the store)')
        warnings.warn('crowding counts: BP3M_STORE_CROWD_ONESIDED=1 -- one-sided RA-0 target set counted WITHOUT the neighbours '
                      'across RA 0 (old behaviour)')
    else:
        wrap = wrap or onesided
    bbox = (ra.min() - m / cosd, ra.max() + m / cosd, dec.min() - m, dec.max() + m, wrap)
    gs = _load('gaia_source', regs, bbox, NBR_COLS)
    asa = _load('all_source_astrometry', regs, bbox, ['source_id', 'ra', 'dec', 'astro_pipeline', 'astrometric_params', 'quality_flag'],
                filt=lambda t, pc: pc.and_(pc.and_(pc.equal(t['astro_pipeline'], 3), pc.equal(t['astrometric_params'], 95)),
                                           pc.equal(t['quality_flag'], 0)))
    Y = uvec(ra, dec)
    res = {}
    for col, d in (('n10', gs), ('n10_56', asa)):
        X = uvec(d['ra'], d['dec'])
        n = cKDTree(X).query_ball_point(Y, _chord(R_COUNT_ARCSEC), return_length=True).astype(np.int64) if len(X) \
            else np.zeros(len(Y), np.int64)
        n -= np.isin(sid, d['source_id'].to_numpy(np.int64)).astype(np.int64)
        res[col] = n
    # margin neighbours: GaiaSource rows within 15" of ANY target
    if len(gs):
        dist, _ = cKDTree(Y).query(uvec(gs['ra'], gs['dec']), k=1, distance_upper_bound=_chord(R_MARGIN_ARCSEC))
        nbr = gs[np.isfinite(dist)].sort_values('source_id', kind='mergesort').reset_index(drop=True)
    else:
        nbr = gs
    out = pd.DataFrame({'source_id': sid, 'n10': res['n10'], 'n10_56': res['n10_56']})
    log = {'n_targets': int(len(sid)), 'n_regions_read': len(regs), 'n_gaia_source_loaded': int(len(gs)),
           'n_asa_full_loaded': int(len(asa)), 'n_margin_neighbours': int(len(nbr)),
           'n10_lt_n10_56': int((out.n10 < out.n10_56).sum()), 'n10_median': float(np.median(out.n10)) if len(out) else None,
           'n10_56_median': float(np.median(out.n10_56)) if len(out) else None,
           'radius_count_arcsec': R_COUNT_ARCSEC, 'radius_margin_arcsec': R_MARGIN_ARCSEC}
    return out, nbr, log
