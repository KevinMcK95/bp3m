"""
CFHT/UNIONS ingestion for the bp3m joint alignment (--use_cfht).

Since 2026-10-05 the implementation is survey-free in bp3m.data_loader_ground (shared with
--use_lsst); the functions below keep their original names and behaviour.

CFHT detectors become IMAGES in the joint solve — their alignments are
solved simultaneously with the HST images and the stellar astrometry.
The bulk CFHT+Gaia posteriors provide ONLY the initialization and a
deliberately weak prior (widths = cfht_prior_inflate x the posterior
sigmas; default 10x, i.e. covariance x100 — the posterior widths would
double-count the Gaia stars that are in this solve again). The Gaia+CFHT
astrometric solutions are NOT used as priors on the stars: only the
measured positions enter, exactly as for HST images.

Star identities:
  * Gaia rows: the Gaia source id (joins the existing star list).
  * Faint (non-Gaia) rows: connected components of the bipartite match
    graph {(HST image, hst_index)} <-> {(expnum, ext, src_index)} from the
    matched_cfht tables — a CFHT source matched to HST detections in
    several HST images IS one star. Ids are deterministic negatives:
    -(component_rank + 1), stable for fixed inputs.

Frames:
  CFHT "detector coordinates" are pseudo-pixels: raw gnomonic offsets at
  the exposure tangent divided by CFHT_PSCALE_MAS. The bulk alignment
  model (gaia_at_epoch = M @ raw_xi, tangent ra0_final) then maps onto
  bp3m's convention directly: init (A,B,C,D) = bulk M, dRA0 = dDec0 = 0,
  tangent point = ra0_final/dec0_final.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

CFHT_PSCALE_MAS = 187.0     # MegaCam plate scale [mas/px] for pseudo-pixels
SIGMA_CFHT_POS_MAS = 20.0   # per-detection centroid floor (matches Step 4d)


from bp3m.data_loader_ground import _union_find  # noqa: E402,F401


def collect_cfht_matches(field_dir: Path, images=None) -> pd.DataFrame:
    """All matched_cfht rows across the field's HST images, one table (images: see collect_ground_matches)."""
    from bp3m.data_loader_ground import collect_ground_matches
    return collect_ground_matches(field_dir, 'cfht', images=images)


def assign_faint_star_ids(matches: pd.DataFrame) -> pd.DataFrame:
    """Deterministic negative star ids for the faint (non-Gaia) CFHT matches."""
    from bp3m.data_loader_ground import assign_faint_star_ids as _a
    return _a({'cfht': matches})['cfht']


def load_cfht_bulk_posterior(cfht_dir: Path, expnum: int, ext: int):
    """(r_init dict, sigma dict, tangent, mjd) from the bulk align outputs."""
    al_csv = (Path(cfht_dir) / 'align' / f'cfht_{expnum}'
              / f'det_{ext:02d}' / 'image_transformations.csv')
    if not al_csv.exists():
        return None
    ar = pd.read_csv(al_csv).iloc[0]
    return dict(
        abcd=(float(ar.A), float(ar.B), float(ar.C), float(ar.D)),
        sigma_abcd=(float(ar.sigma_A), float(ar.sigma_B),
                    float(ar.sigma_C), float(ar.sigma_D)),
        sigma_pointing_mas=(float(ar.get('sigma_dx', 10.0)),
                            float(ar.get('sigma_dy', 10.0))),
        ra0=float(ar.ra0_final), dec0=float(ar.dec0_final),
        mjd=float(ar.mjd),
        n_stars=int(ar.get('n_stars_alignment', 0)),
    )


def build_cfht_images(field_dir, cfht_dir, matches: pd.DataFrame,
                      cfht_prior_inflate: float = 10.0,
                      min_stars: int = 5):
    """CFHT detector entries for the joint solve (data_loader_ground with the CFHT store)."""
    from bp3m.pipeline.ground_stores import CFHTStore
    from bp3m.data_loader_ground import build_ground_images
    return build_ground_images(field_dir, CFHTStore(cfht_dir), matches,
                               prior_inflate=cfht_prior_inflate, min_stars=min_stars)


def build_fallback_hst_images(field_dir, matches: pd.DataFrame,
                              pos_err_floor: float = 0.05,
                              pos_corr_table=None, pos_corr_model=None):
    """HST images with CFHT matches but no Gaia cross-match (data_loader_ground)."""
    from bp3m.data_loader_ground import build_fallback_hst_images as _b
    return _b(field_dir, matches, label='cfht', pos_err_floor=pos_err_floor,
              pos_corr_table=pos_corr_table, pos_corr_model=pos_corr_model)
