"""
Step 4d: Cross-match HST PSF catalogs against CFHT/UNIONS detector catalogs.

Since 2026-10-05 the matching itself lives in bp3m.pipeline.cross_match_ground (shared with
LSST, Step 4e); this module keeps the CFHT/UNIONS store access and thin wrappers with the
original names.  The description below still applies to both surveys.

Unlike the DELVE step, both sides are already Gaia-aligned (HST via
transformation.csv from the Gaia cross-match; CFHT via the per-detector
UNIONS alignment), so no affine discovery is needed. The match runs in the
shared Gaia tangent frame in three tiers per (HST image, CFHT detector)
pair:

  1. ANCHOR — Gaia stars matched independently on both sides (5p and 2p)
     are trusted as correct. They calibrate a per-pair magnitude zeropoint
     (with a linear colour term when enough stars) and a residual relative
     offset (dxi, deta) after propagating each star from the CFHT epoch to
     the HST epoch with its own Gaia PM/parallax (field-typical fill for
     2p stars).
  2. FAINT — HST detections without a Gaia match vs CFHT sources without a
     Gaia match (G >~ 21.5). CFHT positions are propagated to the HST epoch
     with the field-typical PM/parallax (parallax factors evaluated at BOTH
     epochs), the anchor offset applied, and pairs accepted within a k-sigma
     positional gate plus a magnitude gate through the anchor zeropoint.
  3. Output per HST image: matched_cfht.csv (anchor + faint rows),
     diagnostic_plots_cfht.png, processing_log_cfht.txt — mirroring the
     DELVE outputs. A xmatch_cfht_status.json sidecar caches success and failure,
     keyed on the catalogue's GDC_ID and the matched_gaia.csv md5.

The HST side uses the GDC-corrected pixel frame; whether the flc_catalog
x/y are already GDC-corrected is VERIFIED at runtime against the known
matched_gaia pairs rather than assumed.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ground_to_gaia_xmatch.geometry import gnomonic, inverse_gnomonic
from ground_to_gaia_xmatch.match_table import read_transformation
from bp3m.astro_utils import (get_tele_position, get_parallax_factors,
                              field_typical_astrometry)

MAS_PER_DEG = 3.6e6
CFHT_DET_HALF_DEG = 0.06     # ~200" square MegaCam detector half-diagonal
HST_HALF_DEG = 0.035         # generous HST FOV half-diagonal
SIGMA_CFHT_MAS = 30.0        # per-source CFHT centroid floor (seeing-limited)
SIGMA_HST_MAS = 5.0          # HST faint-detection floor in the Gaia frame
SIGMA_FILL_PM = 5.0          # mas/yr — unknown-PM scatter for faint sources
K_SIGMA_GATE = 4.0
MAG_GATE = 1.5               # |dmag - zp| acceptance after zeropoint


# ── CFHT store access ────────────────────────────────────────────────────────

MEGACAM_HALF_DEG = 0.75      # MegaCam mosaic half-size (exposure-level gate)


def cfht_exposure_inventory(cfht_dir: Path, ra: float, dec: float,
                            radius_deg: float) -> pd.DataFrame:
    """UNIONS EXPOSURES whose mosaic could overlap (ra, dec)+radius.

    NOTE: ra0/dec0 in the roll-up are EXPOSURE-level (one tangent point for
    all 40 detectors), so this is only the coarse gate — per-detector
    coverage comes from the catalog footprints (detector_footprints).
    """
    comb = pd.read_csv(Path(cfht_dir) / 'all_transformations_combined.csv',
                       usecols=['expnum', 'ra0', 'dec0', 'mjd'])
    comb = comb.drop_duplicates('expnum')
    cosd = np.cos(np.radians(dec))
    sep = np.hypot((comb.ra0 - ra) * cosd, comb.dec0 - dec)
    out = comb[sep < radius_deg + MEGACAM_HALF_DEG].copy()
    out['sep_deg'] = sep[sep < radius_deg + MEGACAM_HALF_DEG]
    return out.sort_values('sep_deg').reset_index(drop=True)


def detector_footprints(cfht_dir: Path, expnum: int,
                        cat: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-detector sky bounding boxes for one exposure, from its catalog."""
    if cat is None:
        cat = _read_cat(cfht_dir, expnum)
    g = cat.groupby('ext').agg(ra_min=('ra', 'min'), ra_max=('ra', 'max'),
                               dec_min=('dec', 'min'), dec_max=('dec', 'max'),
                               n_src=('ra', 'size')).reset_index()
    g['expnum'] = expnum
    return g


def _is_num(v) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def _read_cat(cfht_dir: Path, expnum: int) -> pd.DataFrame:
    cols = ['ra', 'dec', 'x', 'y', 'ext', 'mag', 'magerr',
            'flux_radius', 'flags_ext', 'flags_phot']
    df = pd.read_csv(Path(cfht_dir) / 'cat_files' / f'{expnum}p.photcal.cat',
                     comment='#', sep=r'\s+', names=cols, usecols=range(10))
    return df


def load_cfht_detector(cfht_dir: Path, expnum: int, ext: int):
    """(sources_df, matched_gaia_df, transform_dict) for one detector.

    sources_df gains ra_al/dec_al — positions through the fitted alignment
    (i.e. in the Gaia frame at the CFHT epoch).
    """
    cfht_dir = Path(cfht_dir)
    det_dir = cfht_dir / 'xmatch' / f'cfht_{expnum}' / f'det_{ext:02d}'
    t = {k: (float(v) if _is_num(v) else v) for k, v in
         read_transformation(det_dir / 'transformation.csv').items()}
    src = _read_cat(cfht_dir, expnum)
    src = src[src.ext == ext].reset_index(drop=True)
    # QUALITY FILTER — must replicate CFHTInstrument.load_catalog exactly:
    # the xmatch's src_index is the POSITIONAL index into this filtered
    # frame, and the match tables are joined on it.
    pf = src['flags_phot'].astype(int)
    src = src[(src['flags_ext'] == 0) & ((pf & 2) == 0)
              & ((pf & 4) == 0)].reset_index(drop=True)
    src['src_index'] = src.index

    # Conventions read from the g2g source (align/solver.py geometry build,
    # match_table.build_match_table, instruments/cfht.load_catalog):
    #   src_xi_mas = gnomonic(RAW cat ra/dec, exposure tangent ra0/dec0)
    #   ALIGN model: gaia_at_epoch(xi at ra0_current) = M_align @ src_xi
    #   -> source sky in the Gaia frame at the CFHT epoch is
    #      inverse_gnomonic(M_align @ src_xi, ra0_final, dec0_final).
    # The xmatch transformation (pivoted affine) is only the initial fit and
    # is used solely as the fallback when align outputs are absent.
    xi, eta = gnomonic(src.ra.to_numpy(), src.dec.to_numpy(),
                       t['ra0'], t['dec0'])
    al_csv = (cfht_dir / 'align' / f'cfht_{expnum}' / f'det_{ext:02d}'
              / 'image_transformations.csv')
    if al_csv.exists():
        ar = pd.read_csv(al_csv).iloc[0]
        Ma = np.array([[ar.A, ar.B], [ar.C, ar.D]])
        v2 = Ma @ np.vstack([xi, eta])
        xi_al, eta_al = v2[0], v2[1]
        ra_t, de_t = float(ar.ra0_final), float(ar.dec0_final)
        t['mjd'] = float(ar.mjd)
        t['posterior_align'] = True
    else:
        M = np.array([[t['A'], t['B']], [t['C'], t['D']]])
        al = M @ np.vstack([xi - t['xs_o'], eta - t['ys_o']])
        xi_al, eta_al = al[0] + t['xt_o'], al[1] + t['yt_o']
        ra_t, de_t = t['ra0'], t['dec0']
        t['posterior_align'] = False
    src['xi_al'], src['eta_al'] = xi_al, eta_al
    src['ra_al'], src['dec_al'] = inverse_gnomonic(xi_al, eta_al, ra_t, de_t)
    mg_path = det_dir / 'matched_gaia.csv'
    mg = (pd.read_csv(mg_path, dtype={'gaia_source_id': str})
          if mg_path.exists() else pd.DataFrame())
    return src, mg, t


# ── Matching: shared implementation (cross_match_ground) ────────────────────

from bp3m.pipeline.cross_match_ground import load_hst_image, _hst_frame_check  # noqa: F401,E402

SIGMA_CFHT_POS_MAS = 20.0   # per-source CFHT centroid floor (ra/dec_error)


def run_cross_match_cfht(output_dir, field_name, cfht_dir,
                         ra=None, dec=None, radius_deg=None, gaia_csv=None,
                         make_plots=True, force=False, pointings=None):
    """Step 4d driver: HST x CFHT/UNIONS cross-match (cross_match_ground with the CFHT
    store; outputs and cache files keep their original cfht names).  pointings: list of
    (ra, dec, search_width, search_height) -- the exposure inventory is the union over all of
    them (multi-pointing fields, e.g. streams); default the single (ra, dec, radius_deg)."""
    from bp3m.pipeline.ground_stores import CFHTStore
    from bp3m.pipeline.cross_match_ground import run_cross_match_ground
    return run_cross_match_ground(CFHTStore(cfht_dir), output_dir, field_name,
                                  ra, dec, radius_deg, gaia_csv=gaia_csv,
                                  make_plots=make_plots, force=force, pointings=pointings)


def make_cfht_validation_plots(output_dir, field_name):
    from bp3m.pipeline.cross_match_ground import make_validation_plots
    return make_validation_plots('cfht', output_dir, field_name)
