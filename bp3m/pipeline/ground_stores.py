"""
Ground-survey stores for the HST x ground cross-match (Steps 4d/4e) and the joint solve.

A store hides where a survey's per-detector products live and how they are read; every
layer above it (cross_match_ground, data_loader_ground, run_alignment) is survey-free.
Both surveys are pre-aligned to Gaia per detector by ground_to_gaia_xmatch, with the
same alignment model: gaia_at_epoch(xi at the final tangent) = M_align @ xi_raw, where
xi_raw is the gnomonic projection of the raw catalogue position at the xmatch tangent.

Interface (duck-typed):
  label                          'cfht' | 'lsst' — prefixes every file and column
  title                          banner text for the cross-match step
  pscale_mas                     pseudo-pixel scale for the joint solve
  inventory(ra, dec, radius)     DataFrame with 'unit' (exposure / visit) and 'mjd'
  footprints(unit)               DataFrame: det, ra_min, ra_max, dec_min, dec_max
  load_detector(unit, det)       (sources, matched_gaia, transform); sources carry
                                 src_index, ra_al, dec_al, mag, magerr, sig_mas
  bulk_posterior(unit, det)      alignment posterior dict (or None)
  encode(unit, det, src) / decode(source_id) -> (unit, det, src)
  lam_nm(unit)                   effective wavelength of the detector's band [nm]
  image_meta(unit, det)          instrument / detector / filter strings for the image
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


class CFHTStore:
    """CFHT/UNIONS store (disk-only, never re-downloaded).  Behaviour is the original
    Step 4d code, moved behind the store interface unchanged."""
    label = 'cfht'
    title = 'HST x CFHT/UNIONS cross-match'
    step = '4d'
    pscale_mas = 187.0            # MegaCam plate scale [mas/px] for pseudo-pixels
    pos_floor_mas = 20.0          # per-source centroid floor (seeing-limited)
    half_deg = 0.75               # MegaCam mosaic half-size: per-HST-image exposure gate (gaia-model MEGACAM_HALF_DEG)

    def __init__(self, cfht_dir):
        _refuse_dr3_ground_on_dr4('cfht', cfht_dir)
        self.root = Path(cfht_dir)

    def inventory(self, ra, dec, radius_deg):
        from bp3m.pipeline.cross_match_cfht import cfht_exposure_inventory
        inv = cfht_exposure_inventory(self.root, ra, dec, radius_deg)
        return inv.rename(columns={'expnum': 'unit'})

    def footprints(self, unit):
        from bp3m.pipeline.cross_match_cfht import detector_footprints
        return detector_footprints(self.root, int(unit)).rename(columns={'ext': 'det'})

    def load_detector(self, unit, det):
        from bp3m.pipeline.cross_match_cfht import load_cfht_detector
        src, mg, t = load_cfht_detector(self.root, int(unit), int(det))
        src = src.copy()
        src['sig_mas'] = self.pos_floor_mas
        return src, mg, t

    def bulk_posterior(self, unit, det):
        from bp3m.data_loader_cfht import load_cfht_bulk_posterior
        return load_cfht_bulk_posterior(self.root, int(unit), int(det))

    @staticmethod
    def encode(unit, det, src):
        return int(unit) * 10**8 + int(det) * 10**6 + np.asarray(src, dtype=np.int64)

    @staticmethod
    def decode(sid):
        sid = np.asarray(sid, dtype=np.int64)
        return sid // 10**8, (sid // 10**6) % 100, sid % 10**6

    def lam_nm(self, unit):
        return 640.0                  # band not stored in the UNIONS products: r assumed

    def band(self, unit):
        return 'r'

    def image_name(self, unit, det):
        return f'cfht_{int(unit)}_{int(det):02d}'

    def image_meta(self, unit, det):
        return dict(instrument='CFHT', detector='MEGACAM', filter='r')


LSST_LAM_NM = {'u': 367.0, 'g': 483.0, 'r': 622.0, 'i': 755.0, 'z': 869.0, 'y': 971.0}


class LSSTStore:
    """LSST store: one ground_to_gaia_xmatch LSST field root per bp3m field, built by
    bp3m.pipeline.lsst_store from detector-complete downloads around the HST images.

    unit = visit, det = detector (one band per visit).  Sources are read through the
    LSST adapter itself, so src_index is exactly the index the g2g cross-match and
    alignment used (positional index into the adapter's (visit, detector, band) frame)."""
    label = 'lsst'
    title = 'HST x LSST cross-match'
    step = '4e'
    pscale_mas = 200.0            # LSSTCam ~0.2"/px for pseudo-pixels
    pos_floor_mas = 5.0           # added in quadrature to the catalogue covariance

    def __init__(self, field_root):
        _refuse_dr3_ground_on_dr4('lsst', field_root)
        from ground_to_gaia_xmatch.instruments.lsst import LSSTInstrument
        self.root = Path(field_root)
        self.inst = LSSTInstrument(self.root)
        self._metas = None
        self._fp = None
        self._visits = None

    # -- lookup tables -------------------------------------------------------
    @property
    def metas(self):
        if self._metas is None:
            self._metas = {(m.exposure, m.detector): m for m in self.inst.iter_images()}
        return self._metas

    def _dirs(self, unit, det):
        from ground_to_gaia_xmatch import layout
        m = self.metas[(int(unit), int(det))]
        return (layout.xmatch_root(self.root) / m.rel_dir(),
                layout.align_root(self.root) / m.rel_dir())

    @property
    def visits(self):
        if self._visits is None:
            self._visits = np.array(sorted({v for v, _ in self.metas}), dtype=np.int64)
        return self._visits

    # -- interface -----------------------------------------------------------
    def inventory(self, ra, dec, radius_deg):
        """Visits with at least one Gaia-aligned detector (the store is already limited
        to detectors touching the field's HST images, so no further gate is applied)."""
        rows = {}
        for (v, d), m in self.metas.items():
            xd, ad = self._dirs(v, d)
            if (xd / 'transformation.csv').exists():
                rows.setdefault(v, m.mjd)
        inv = pd.DataFrame({'unit': list(rows), 'mjd': list(rows.values())})
        return inv.sort_values('unit').reset_index(drop=True)

    def footprints(self, unit):
        if self._fp is None:
            s = self.inst.sources
            self._fp = (s.groupby(['visit', 'detector'])
                        .agg(ra_min=('ra', 'min'), ra_max=('ra', 'max'),
                             dec_min=('dec', 'min'), dec_max=('dec', 'max'),
                             n_src=('ra', 'size')).reset_index())
        f = self._fp[self._fp.visit == int(unit)].rename(columns={'detector': 'det'})
        return f[[(int(unit), int(d)) in self.metas for d in f.det]].reset_index(drop=True)

    def load_detector(self, unit, det):
        from ground_to_gaia_xmatch.geometry import gnomonic, inverse_gnomonic
        from ground_to_gaia_xmatch.match_table import read_transformation
        meta = self.metas[(int(unit), int(det))]
        xd, ad = self._dirs(unit, det)
        t = {k: (float(v) if _is_num(v) else v)
             for k, v in read_transformation(xd / 'transformation.csv').items()}
        cat = self.inst.load_catalog(meta)
        src = pd.DataFrame({'ra': cat.ra, 'dec': cat.dec, 'mag': cat.mag,
                            'magerr': cat.magerr, 'is_star': cat.is_star})
        src['src_index'] = src.index
        C = np.asarray(cat.C_src, float)
        src['cov_xx'], src['cov_yy'], src['cov_xy'] = C[:, 0, 0], C[:, 1, 1], C[:, 0, 1]
        src['sig_mas'] = np.sqrt(0.5 * (C[:, 0, 0] + C[:, 1, 1]) + self.pos_floor_mas ** 2)
        # same alignment model and convention as the CFHT store (shared g2g solver)
        xi, eta = gnomonic(src.ra.to_numpy(), src.dec.to_numpy(), t['ra0'], t['dec0'])
        al = ad / 'image_transformations.csv'
        if al.exists():
            ar = pd.read_csv(al).iloc[0]
            Ma = np.array([[ar.A, ar.B], [ar.C, ar.D]])
            v2 = Ma @ np.vstack([xi, eta])
            xi_al, eta_al = v2[0], v2[1]
            ra_t, de_t = float(ar.ra0_final), float(ar.dec0_final)
            t['mjd'] = float(ar.mjd); t['posterior_align'] = True
        else:
            M = np.array([[t['A'], t['B']], [t['C'], t['D']]])
            a2 = M @ np.vstack([xi - t['xs_o'], eta - t['ys_o']])
            xi_al, eta_al = a2[0] + t['xt_o'], a2[1] + t['yt_o']
            ra_t, de_t = t['ra0'], t['dec0']; t['posterior_align'] = False
        src['xi_al'], src['eta_al'] = xi_al, eta_al
        src['ra_al'], src['dec_al'] = inverse_gnomonic(xi_al, eta_al, ra_t, de_t)
        mgp = xd / 'matched_gaia.csv'
        mg = (pd.read_csv(mgp, dtype={'gaia_source_id': str}) if mgp.exists()
              else pd.DataFrame())
        return src, mg, t

    def bulk_posterior(self, unit, det):
        xd, ad = self._dirs(unit, det)
        al = ad / 'image_transformations.csv'
        if not al.exists():
            return None
        ar = pd.read_csv(al).iloc[0]
        return dict(
            abcd=(float(ar.A), float(ar.B), float(ar.C), float(ar.D)),
            sigma_abcd=(float(ar.sigma_A), float(ar.sigma_B),
                        float(ar.sigma_C), float(ar.sigma_D)),
            sigma_pointing_mas=(float(ar.get('sigma_dx', 10.0)),
                                float(ar.get('sigma_dy', 10.0))),
            ra0=float(ar.ra0_final), dec0=float(ar.dec0_final),
            mjd=float(ar.mjd), n_stars=int(ar.get('n_stars_alignment', 0)))

    def encode(self, unit, det, src):
        k = int(np.searchsorted(self.visits, int(unit)))
        return k * 10**9 + int(det) * 10**6 + np.asarray(src, dtype=np.int64)

    def decode(self, sid):
        sid = np.asarray(sid, dtype=np.int64)
        return self.visits[sid // 10**9], (sid // 10**6) % 1000, sid % 10**6

    def band(self, unit):
        m = next(m for (v, d), m in self.metas.items() if v == int(unit))
        return str(m.band)

    def lam_nm(self, unit):
        return LSST_LAM_NM.get(self.band(unit), 700.0)

    def image_name(self, unit, det):
        return f'lsst_{int(unit)}_{int(det):03d}'

    def image_meta(self, unit, det):
        return dict(instrument='LSST', detector='LSSTCAM', filter=self.band(unit))


def _refuse_dr3_ground_on_dr4(label, root):
    """12-02 (user: no DR3 systematics on DR4): the CFHT / LSST stores hold ground_to_gaia_xmatch alignments made on <field>/Gaia
    (DR3) with the DR3 Fabricius + VB21 error model; their bulk posteriors are image priors in the joint solve.  A DR4 run refuses
    them until the ground cross-match is rerun on DR4 (the ground matching itself is left alone, user 10-01)."""
    from bp3m.gaia_release import is_dr4
    if is_dr4():
        raise SystemExit(f'{label} store {root}: aligned on Gaia DR3 (ground_to_gaia_xmatch reads <field>/Gaia); a Gaia DR4 run '
                         f'cannot use it -- run without --use_{label} or set BP3M_GAIA_RELEASE=dr3')


def _is_num(v) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


__all__ = ['CFHTStore', 'LSSTStore', 'LSST_LAM_NM']
