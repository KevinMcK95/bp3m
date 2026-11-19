"""GD-1 frame (Koposov+10 rotation, as gala's GD1Koposov10), PM rotation, reddening, isochrone mask helpers."""
import glob, numpy as np, pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from gt_paths import work_root     # ground_tools/common/paths.py


def _g1():
    return work_root('cfht_sextractor', 'gd1')


def __getattr__(name):
    """G1 (str) / GD1_DIR (Path) = $GROUND_WORK_ROOT/cfht_sextractor/gd1, the GD-1 work dir (was kmckinnon's cfht_sextractor/gd1).
    Lazy, so importing the frame / isochrone helpers alone does not need GROUND_WORK_ROOT."""
    if name == 'G1':
        return str(_g1())
    if name == 'GD1_DIR':
        return _g1()
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


R = np.array([[-0.4776303088, -0.1738432154, 0.8611897727],
              [0.510844589, -0.8524449229, 0.111245042],
              [0.7147776536, 0.4930681392, 0.4959603976]])

def to_gd1(ra, dec, pmra=None, pmdec=None, cov=None):
    """(ra, dec[, pmra*, pmdec, cov 2x2]) -> phi1, phi2[, mu_phi1*, mu_phi2, cov']"""
    a, d = np.radians(ra), np.radians(dec)
    r = np.array([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])
    rp = R @ r
    p1, p2 = np.arctan2(rp[1], rp[0]), np.arcsin(np.clip(rp[2], -1, 1))
    if pmra is None:
        return np.degrees(p1), np.degrees(p2)
    ea = np.array([-np.sin(a), np.cos(a), np.zeros_like(a)])
    ed = np.array([-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)])
    e1 = np.array([-np.sin(p1), np.cos(p1), np.zeros_like(p1)])
    e2 = np.array([-np.sin(p2) * np.cos(p1), -np.sin(p2) * np.sin(p1), np.cos(p2)])
    Rea, Red = R @ ea, R @ ed
    M = np.array([[np.sum(e1 * Rea, 0), np.sum(e1 * Red, 0)], [np.sum(e2 * Rea, 0), np.sum(e2 * Red, 0)]])  # 2x2xN
    mu1 = M[0, 0] * pmra + M[0, 1] * pmdec
    mu2 = M[1, 0] * pmra + M[1, 1] * pmdec
    if cov is None:
        return np.degrees(p1), np.degrees(p2), mu1, mu2
    Mn = np.moveaxis(M, -1, 0)
    C2 = Mn @ cov @ np.swapaxes(Mn, -1, -2)
    return np.degrees(p1), np.degrees(p2), mu1, mu2, C2

_sfd = None
def ebv_sfd(ra, dec):
    """SFD98 E(B-V) from the NGP ZEA map (northern Galactic hemisphere only; NaN for b < 0)."""
    global _sfd
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    if _sfd is None:
        h = fits.open(f'{_g1()}/dust/SFD_dust_4096_ngp.fits')
        _sfd = (h[0].data, WCS(h[0].header))
    data, w = _sfd
    c = SkyCoord(ra * u.deg, dec * u.deg).galactic
    x, y = w.wcs_world2pix(c.l.deg, c.b.deg, 0)
    xi, yi = np.clip(np.round(x).astype(int), 0, data.shape[1] - 1), np.clip(np.round(y).astype(int), 0, data.shape[0] - 1)
    e = data[yi, xi].astype(float)
    return np.where(c.b.deg > 0, e, np.nan)

# A_band / E(B-V)_SFD (Schlafly & Finkbeiner 2011, R_V = 3.1; SDSS-like values used for MegaCam g, r, i)
RCOEF = dict(g=3.303, r=2.285, i=1.698, G=2.27, BPRP=1.339)

def load_iso(age_log=10.10, fehs=('m2.00', 'm2.50')):
    """MIST v1.2 CFHT isochrones (abs mags) at log age, both metallicities, MS->RGB tip (phase <= 2)."""
    out = []
    for fe in fehs:
        f = glob.glob(f'{_g1()}/isochrones/MIST_v1.2_vvcrit0.4_CFHTugriz/MIST_v1.2_feh_{fe}_*.iso.cmd')[0]
        names = None; rows = []
        for line in open(f):
            if line.startswith('# EEP'):
                names = line[1:].split()
            elif line.startswith('#') or not line.strip():
                continue
            else:
                rows.append(line.split())
        d = pd.DataFrame(np.array(rows, float), columns=names)
        a = d.log10_isochrone_age_yr.values
        sel = np.isclose(a, a[np.argmin(np.abs(a - age_log))]) & (d.phase <= 2)
        out.append(d[sel].assign(feh=fe))
    return out

def iso_colour(isos, dm, mag, cname=('CFHT_g', 'CFHT_r'), mname='CFHT_r'):
    """Main-sequence/turnoff colour of the first isochrone at apparent magnitude mag (MS branch, below the turnoff)."""
    d = isos[0]; c = (d[cname[0]] - d[cname[1]]).values; m = d[mname].values + dm
    k = np.argmin(c)  # bluest point = turnoff
    ms_c, ms_m = c[:k + 1], m[:k + 1]
    o = np.argsort(ms_m)
    return np.interp(mag, ms_m[o], ms_c[o], left=np.nan, right=np.nan)

def iso_mask(color, mag, isos, dm, cname=('CFHT_g', 'CFHT_r'), mname='CFHT_r', color_err=None, w0=0.06, dmag=0.15, cshift=0.0, nsig=2.0):
    """True where (color, mag) lies within max(w0, 2*color_err) in colour of any isochrone (shifted by dm in magnitude
    and cshift in colour), using isochrone points within +-dmag in magnitude (densely resampled)."""
    ok = np.zeros(len(mag), bool)
    ce = np.zeros(len(mag)) if color_err is None else np.nan_to_num(color_err, nan=9)
    tol = np.maximum(w0, nsig * ce)
    for d in isos:
        c = (d[cname[0]] - d[cname[1]]).values + cshift; m = d[mname].values + dm
        # resample polyline
        n = 30
        cc = np.concatenate([np.linspace(c[k], c[k + 1], n, endpoint=False) for k in range(len(c) - 1)])
        mm = np.concatenate([np.linspace(m[k], m[k + 1], n, endpoint=False) for k in range(len(m) - 1)])
        order = np.argsort(mm); cc, mm = cc[order], mm[order]
        lo = np.searchsorted(mm, mag - dmag); hi = np.searchsorted(mm, mag + dmag)
        best = np.full(len(mag), np.inf)
        for i in np.where(hi > lo)[0]:
            best[i] = np.min(np.abs(color[i] - cc[lo[i]:hi[i]]))
        ok |= best < tol
    return ok
