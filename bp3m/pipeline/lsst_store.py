"""
LSST store for a bp3m field (--use_lsst, user design 2026-10-05, option b).

Only LSST data near the field's HST images are fetched, and every LSST detector that is
fetched is fetched WHOLE:

  1. Small cones (radius HST_HALF_DEG, about one HST field of view) around every HST
     image centre are used only to FIND the (visit, detector) pairs that touch an HST
     image: dp2.VisitDetector rows are indexed by detector centre, so a detector touches
     an HST image when its centre lies within HST_HALF_DEG + DETECTOR_HALF_DIAG_DEG of
     the image centre.
  2. Each such detector's full dp2.Source list is downloaded, so its own Gaia
     cross-match and alignment run at full strength (a 4' cone would hold only a
     fraction of an LSST detector's ~14' x 14' of Gaia stars).
  3. Downloads are cached per (visit, detector) under <lsst_dir>/detcache/, so fields
     that overlap (M31/M32, adjacent pointings) never fetch a detector twice.
  4. The field's store is an ordinary ground_to_gaia_xmatch LSST field root,
     <lsst_dir>/fields/<field>/: table_dp2.<field>-data.fits + -VisitDetector.tbl
     assembled from the cache, Gaia over the detector footprint, then the standard
     LSST x Gaia cross-match and per-detector alignment (xmatch/ and align/ trees,
     exactly as for a stand-alone LSST field).  The bp3m cross-match (Step 4e) and the
     joint solve read those per-detector products, as the CFHT path reads UNIONS.

The RSP token comes from RSP_TOKEN or ~/.rsp_token and is never logged.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_LSST_DIR = Path('/bootes_raid6/users/kmckinnon/bp3m/Rubin/LSST/bp3m_store')
HST_HALF_DEG = 0.035            # generous HST FOV half-diagonal (as Step 4d)
CLUSTER_LINK_DEG = 0.25         # HST centres closer than this share one metadata query
PAIRS_PER_QUERY = 40            # (visit, detector) pairs per dp2.Source query


def _sep_deg(ra1, dec1, ra2, dec2):
    """Angular separation [deg] (haversine), broadcasting."""
    r1, d1, r2, d2 = map(np.radians, (ra1, dec1, ra2, dec2))
    a = (np.sin((d2 - d1) / 2) ** 2
         + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2) ** 2)
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(a, 0, 1))))


def hst_image_centres(field_dir: Path) -> pd.DataFrame:
    """(image, ra, dec) for every HST image of the field: the Gaia-aligned centre from
    transformation.csv where the Gaia cross-match succeeded, else the FLC's SCI CRVAL."""
    from astropy.io import fits
    from ground_to_gaia_xmatch.match_table import read_transformation
    hst_root = Path(field_dir) / 'HST' / 'mastDownload' / 'HST'
    rows = []
    for d in sorted(p for p in hst_root.iterdir() if p.is_dir()):
        tf = __import__('bp3m.match_files', fromlist=['path']).path(d, 'transformation')
        ra = dec = None
        if tf.exists():
            try:
                t = read_transformation(tf)
                ra, dec = float(t['ra_cen']), float(t['dec_cen'])
            except Exception:
                ra = dec = None
        if ra is None:
            flc = d / f'{d.name}_flc.fits'
            if not flc.exists():
                continue
            try:
                h = fits.getheader(flc, 1)
                ra, dec = float(h['CRVAL1']), float(h['CRVAL2'])
            except Exception:
                continue
        rows.append(dict(image=d.name, ra=ra, dec=dec))
    return pd.DataFrame(rows)


def _clusters(c: pd.DataFrame, link: float = CLUSTER_LINK_DEG):
    """Greedy single-linkage groups of HST centres -> list of index arrays."""
    left = list(range(len(c)))
    out = []
    ra, dec = c.ra.to_numpy(), c.dec.to_numpy()
    while left:
        grp = [left.pop(0)]
        changed = True
        while changed:
            changed = False
            for i in list(left):
                if np.any(_sep_deg(ra[i], dec[i], ra[grp], dec[grp]) < link):
                    grp.append(i); left.remove(i); changed = True
        out.append(np.array(grp))
    return out


def find_detectors(svc, centres: pd.DataFrame, bands=None, quiet=False) -> pd.DataFrame:
    """dp2.VisitDetector rows of every LSST detector touching an HST image."""
    from ground_to_gaia_xmatch.download_lsst import (visit_detector_adql, run_async,
                                                     DETECTOR_HALF_DIAG_DEG)
    reach = HST_HALF_DEG + DETECTOR_HALF_DIAG_DEG
    frames = []
    for k, idx in enumerate(_clusters(centres), 1):
        sub = centres.iloc[idx]
        ra0, dec0 = float(sub.ra.mean()), float(sub.dec.mean())
        r = float(_sep_deg(ra0, dec0, sub.ra.to_numpy(), sub.dec.to_numpy()).max()) + reach + 0.01
        if not quiet:
            print(f'    metadata cone {k}: ({ra0:.4f}, {dec0:+.4f}) r={r:.3f} deg '
                  f'for {len(sub)} HST image(s)', flush=True)
        vd = run_async(svc, visit_detector_adql(ra0, dec0, r), quiet=True).to_pandas()
        if not len(vd):
            continue
        d = _sep_deg(vd.ra.to_numpy()[:, None], vd.dec.to_numpy()[:, None],
                     sub.ra.to_numpy()[None, :], sub.dec.to_numpy()[None, :])
        vd = vd[(d < reach).any(axis=1)]
        frames.append(vd)
    if not frames:
        return pd.DataFrame()
    vd = pd.concat(frames, ignore_index=True)
    for c in vd.columns:
        if vd[c].dtype == object and len(vd) and isinstance(vd[c].iloc[0], (bytes, bytearray)):
            vd[c] = vd[c].str.decode('utf-8')
    vd = vd.drop_duplicates(['visitId', 'detector']).reset_index(drop=True)
    if bands:
        vd = vd[vd.band.astype(str).isin(list(bands))].reset_index(drop=True)
    return vd


def _cache_path(cache_root: Path, visit: int, det: int) -> Path:
    return Path(cache_root) / f'visit_{int(visit)}' / f'det_{int(det):03d}.fits'


def fetch_detectors(svc, pairs, cache_root: Path, quiet=False) -> int:
    """Download dp2.Source for every (visit, detector) not yet cached; returns the
    number downloaded.  A detector with no sources is cached as an empty table."""
    from astropy.table import Table
    from ground_to_gaia_xmatch.download_lsst import (SOURCE_COLUMNS, SOURCE_TABLE,
                                                     run_async)
    todo = [(int(v), int(d)) for v, d in pairs if not _cache_path(cache_root, v, d).exists()]
    if not quiet:
        print(f'    {len(pairs)} detectors needed, {len(pairs) - len(todo)} cached, '
              f'{len(todo)} to download', flush=True)
    cols = ', '.join(SOURCE_COLUMNS)
    for k in range(0, len(todo), PAIRS_PER_QUERY):
        chunk = todo[k:k + PAIRS_PER_QUERY]
        by_visit: dict = {}
        for v, d in chunk:
            by_visit.setdefault(v, []).append(d)
        where = ' OR '.join(f'(visit = {v} AND detector IN ({", ".join(map(str, ds))}))'
                            for v, ds in by_visit.items())
        t0 = time.time()
        t = run_async(svc, f'SELECT {cols}\nFROM {SOURCE_TABLE}\nWHERE {where}', quiet=True)
        vv, dd = np.asarray(t['visit']).astype(np.int64), np.asarray(t['detector']).astype(int)
        for v, d in chunk:
            p = _cache_path(cache_root, v, d)
            p.parent.mkdir(parents=True, exist_ok=True)
            sel = (vv == v) & (dd == d)
            tmp = p.with_suffix('.tmp.fits')
            t[sel].write(tmp, format='fits', overwrite=True)
            tmp.replace(p)                      # atomic: a cached file is always complete
        if not quiet:
            print(f'    downloaded {min(k + PAIRS_PER_QUERY, len(todo))}/{len(todo)} '
                  f'detectors ({len(t)} sources, {time.time() - t0:.0f}s)', flush=True)
    return len(todo)


def assemble_field(field_root: Path, field_name: str, vd: pd.DataFrame, cache_root: Path,
                   quiet=False) -> Path:
    """Write the g2g LSST field tables from the cached detectors.  Returns the data path."""
    from astropy.table import Table, vstack
    field_root = Path(field_root); field_root.mkdir(parents=True, exist_ok=True)
    parts = []
    for v, d in zip(vd.visitId, vd.detector):
        t = Table.read(_cache_path(cache_root, v, d))
        if len(t):
            parts.append(t)
    data = vstack(parts, metadata_conflicts='silent') if parts else Table()
    for old in field_root.glob(f'table_dp2.{field_name}-data.*'):
        old.unlink()
    dp = field_root / f'table_dp2.{field_name}-data.fits'
    data.write(dp, format='fits', overwrite=True)
    Table.from_pandas(vd).write(field_root / f'table_dp2.{field_name}-VisitDetector.tbl',
                                format='ipac', overwrite=True)
    if not quiet:
        print(f'    store tables: {len(data)} sources over {len(vd)} detectors, '
              f'{vd.visitId.nunique()} visits, bands {sorted(vd.band.astype(str).unique())}',
              flush=True)
    return dp


def build_lsst_store(output_dir, field_name, lsst_dir=DEFAULT_LSST_DIR, bands=None,
                     token_file=None, make_plots=True, force=False, gaia_timeout=600,
                     quiet=False):
    """Steps 1-4 of the module docstring for one bp3m field; returns the store field
    root, or None when no LSST detector touches the field's HST images."""
    from ground_to_gaia_xmatch.download_lsst import tap_service, read_token
    t0 = time.time()
    lsst_dir = Path(lsst_dir)
    field_dir = Path(output_dir) / field_name
    root = lsst_dir / 'fields' / field_name
    cache = lsst_dir / 'detcache'
    print(f'\nStep 4e-a: LSST store for {field_name}  (store: {root})')
    centres = hst_image_centres(field_dir)
    if not len(centres):
        print('  no HST images — skipping'); return None
    sel_json = root / 'lsst_selection.json'
    want = dict(images=sorted(centres.image), bands=sorted(bands) if bands else None)
    vd_path = root / f'table_dp2.{field_name}-VisitDetector.tbl'
    reuse = (not force and sel_json.exists() and vd_path.exists()
             and json.loads(sel_json.read_text()).get('request') == want)
    if reuse:
        from astropy.io import ascii as _ascii
        vd = _ascii.read(vd_path, format='ipac').to_pandas()
        print(f'  detector selection unchanged ({len(vd)} detectors) — reusing')
    else:
        svc = tap_service(read_token(token_file))
        print(f'  {len(centres)} HST images -> finding LSST detectors within '
              f'{HST_HALF_DEG} deg (+ detector half-diagonal)', flush=True)
        vd = find_detectors(svc, centres, bands=bands, quiet=quiet)
        if not len(vd):
            print('  no LSST detector touches this field (outside the DP2 footprint?)')
            return None
        fetch_detectors(svc, list(zip(vd.visitId, vd.detector)), cache, quiet=quiet)
        assemble_field(root, field_name, vd, cache, quiet=quiet)
        sel_json.write_text(json.dumps(dict(
            request=want, n_detectors=int(len(vd)), n_visits=int(vd.visitId.nunique()),
            hst_half_deg=HST_HALF_DEG, built=time.strftime('%Y-%m-%d %H:%M:%S')), indent=2))
    from ground_to_gaia_xmatch.scripts.new_field import fetch_gaia
    fetch_gaia(root, field_name, query_timeout=gaia_timeout, force=False)
    from ground_to_gaia_xmatch import xmatch
    from ground_to_gaia_xmatch.align import driver
    from ground_to_gaia_xmatch.discovery import magnitude_tiers
    from ground_to_gaia_xmatch.instruments.lsst import LSSTInstrument
    inst = LSSTInstrument(root)
    print('  LSST x Gaia cross-match (per detector; complete detectors are skipped)', flush=True)
    xmatch.run(inst, root, source_tiers=magnitude_tiers, make_plots=make_plots, force=force)
    print('  LSST per-detector alignment', flush=True)
    driver.run_per_image(inst, root, make_plots=make_plots, verbose=False, force=force)
    print(f'  Step 4e-a done ({time.time() - t0:.0f}s)')
    return root


__all__ = ['build_lsst_store', 'hst_image_centres', 'find_detectors', 'fetch_detectors',
           'assemble_field', 'DEFAULT_LSST_DIR', 'HST_HALF_DEG']
