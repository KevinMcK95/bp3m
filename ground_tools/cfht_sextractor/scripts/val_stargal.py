"""(iii) Star/galaxy separation: SPREAD_MODEL and CLASS_STAR vs MAG_AUTO for
  - Gaia DR3 stars: 5p/6p, RUWE < 1.4, excess-noise significance < 2 (matched within 0.5");
  - probable galaxies: clean sources brighter than the Gaia limit (MAG_AUTO < 20.5) with no Gaia source within 1.5";
  - dwarf RGB (And XIV, And XII): g/i matched sources within 2 r_h in an RGB colour-magnitude box, background-subtracted
    with an outer annulus of the same CMD box.
Point-like rule tested: SPREAD_MODEL + 2 SPREADERR_MODEL < 0.005 (and |SPREAD_MODEL| < 0.003 for reference); CLASS_STAR > 0.5.
Writes validation/stargal.csv and fig_stargal.png."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from val_common import *

SETS = [('1235325p', 'AndXIV', '1235141p', (12.89583, 29.68972, 1.5)),
        ('810410p', 'AndXII', '810404p', (11.86792, 34.37722, 1.8)),
        ('2161592p', 'AndXII', None, None), ('2489254p', 'Draco', None, None), ('884944p', 'GD1', None, None),
        ('845491p', 'W3', None, None)]
F = frames()

def point_rule(d):
    """strict (galaxy-rejecting, DES-like): SPREAD_MODEL + 2 SPREADERR_MODEL < 0.005"""
    return (d.SPREAD_MODEL + 2 * d.SPREADERR_MODEL < 0.005)

def point_rule_loose(d):
    """star-retaining: SPREAD_MODEL consistent (2 sigma) with < 0.003"""
    return (d.SPREAD_MODEL - 2 * d.SPREADERR_MODEL < 0.003)

rows = []
fig, ax = plt.subplots(2, len(SETS), figsize=(4.4 * len(SETS), 7.6), squeeze=False)
for k, (exp, gname, gexp, dw) in enumerate(SETS):
    f = F.loc[exp]
    try:
        d = load_cat(exp, f.group)
    except FileNotFoundError:
        continue
    d = d[(d.FLAGS < 4) & (d.IMAFLAGS_ISO == 0) & (d.MAG_PSF < 90)].reset_index(drop=True)
    g = gaia_at_epoch(gname, f.mjd, f.ra, f.dec)
    gall = pd.read_csv(f'{VAL}/gaia/{gname}.csv')
    gs = g[(g.ruwe < 1.4) & (g.astrometric_excess_noise_sig < 2)]
    xi, eta = tangent(d.ALPHAWIN_J2000.values, d.DELTAWIN_J2000.values, f.ra, f.dec)
    # robust per-CCD map onto the Gaia frame (all Gaia sources), then: star = matched to a clean 5p/6p Gaia star
    gx, gy = tangent(gall.ra.values, gall.dec.values, f.ra, f.dec)
    jj, ok, px, py = gaia_match(d.ccd.values, xi, eta, d.SNR_WIN.values, gx, gy, r_final=0.5)
    clean_ids = set(gs.source_id.values)
    star = ok & np.isin(gall.source_id.values[np.clip(jj, 0, None)], list(clean_ids))
    mapped = np.isfinite(px)
    d2, _ = cKDTree(np.c_[gx, gy]).query(np.c_[np.where(mapped, px, 0), np.where(mapped, py, 0)], distance_upper_bound=1.5 / 3600)
    gal = mapped & ~np.isfinite(d2) & (d.MAG_AUTO.values < 20.5) & (d.MAG_AUTO.values > 16) & (d.FLAGS.values == 0)
    rgb = np.zeros(len(d), bool); bkg = np.zeros(len(d), bool); area_ratio = np.nan
    if dw is not None and gexp is not None:
        gcat = load_cat(gexp)
        gcat = gcat[(gcat.FLAGS < 4) & (gcat.MAG_PSF < 90)]
        gcat = gcat.reset_index(drop=True)
        gxi, geta = tangent(gcat.ALPHAWIN_J2000.values, gcat.DELTAWIN_J2000.values, f.ra, f.dec)
        _, _, gpx, gpy = gaia_match(gcat.ccd.values, gxi, geta, gcat.SNR_WIN.values, gx, gy)
        okg = np.isfinite(gpx)
        dm, jm = cKDTree(np.c_[gpx[okg], gpy[okg]]).query(np.c_[np.where(mapped, px, 1e3), np.where(mapped, py, 1e3)], distance_upper_bound=0.5 / 3600)
        i = np.where(np.isfinite(dm))[0]; j = np.where(okg)[0][jm[i]]
        col = np.full(len(d), np.nan); col[i] = gcat.MAG_PSF.values[j] - d.MAG_PSF.values[i]
        r = np.hypot((d.ALPHAWIN_J2000 - dw[0]) * np.cos(np.radians(dw[1])), d.DELTAWIN_J2000 - dw[1]).values * 60
        box = (d.MAG_PSF.values > 21.0) & (d.MAG_PSF.values < 24.0) & (col > 0.6) & (col < 2.0)
        rgb = box & (r < 2 * dw[2]); bkg = box & (r > 6 * dw[2]) & (r < 12 * dw[2])
        area_ratio = (2 * dw[2]) ** 2 / ((12 * dw[2]) ** 2 - (6 * dw[2]) ** 2)
    pt = point_rule(d).values
    ptl = point_rule_loose(d).values
    for lo in np.arange(16, 26, 1.0):
        b = (d.MAG_AUTO.values >= lo) & (d.MAG_AUTO.values < lo + 1)
        row = dict(exp=exp, band=f.band, mag_lo=lo, n_all=int(b.sum()),
                   n_gaia_star=int((b & star).sum()), star_point_frac=np.mean(pt[b & star]) if (b & star).sum() > 5 else np.nan,
                   star_classstar_frac=np.mean(d.CLASS_STAR.values[b & star] > 0.5) if (b & star).sum() > 5 else np.nan,
                   n_prob_gal=int((b & gal).sum()), gal_point_frac=np.mean(pt[b & gal]) if (b & gal).sum() > 5 else np.nan,
                   gal_classstar_frac=np.mean(d.CLASS_STAR.values[b & gal] > 0.5) if (b & gal).sum() > 5 else np.nan,
                   star_loose_frac=np.mean(ptl[b & star]) if (b & star).sum() > 5 else np.nan,
                   gal_loose_frac=np.mean(ptl[b & gal]) if (b & gal).sum() > 5 else np.nan,
                   all_point_frac=np.mean(pt[b]) if b.sum() > 5 else np.nan, all_loose_frac=np.mean(ptl[b]) if b.sum() > 5 else np.nan)
        if dw is not None:
            nr, nb = (b & rgb).sum(), (b & bkg).sum() * area_ratio
            pr, pb = (pt & b & rgb).sum(), (pt & b & bkg).sum() * area_ratio
            prl, pbl = (ptl & b & rgb).sum(), (ptl & b & bkg).sum() * area_ratio
            row.update(n_rgb_in=int(nr), n_rgb_bkg_scaled=nb, rgb_point_frac_bkgsub=(pr - pb) / (nr - nb) if nr - nb > 5 else np.nan,
                       rgb_loose_frac_bkgsub=(prl - pbl) / (nr - nb) if nr - nb > 5 else np.nan)
        rows.append(row)
    m = d.MAG_AUTO.values
    for a, col_, ylim, lab in ((ax[0, k], 'SPREAD_MODEL', (-0.02, 0.05), 'SPREAD_MODEL'), (ax[1, k], 'CLASS_STAR', (-0.05, 1.05), 'CLASS_STAR')):
        v = d[col_].values
        a.hexbin(m, v, gridsize=(80, 60), extent=(16, 27, *ylim), bins='log', cmap='Greys', mincnt=1)
        a.scatter(m[star], v[star], s=3, c='C0', label='Gaia DR3 stars')
        a.scatter(m[gal], v[gal], s=3, c='C1', label='no Gaia match (prob. galaxies)')
        if rgb.any():
            a.scatter(m[rgb], v[rgb], s=5, c='C2', label='dwarf RGB box, r<2 r_h')
        a.set_ylim(*ylim); a.set_xlim(16, 27); a.set_xlabel(f'MAG_AUTO ({f.band})'); a.set_ylabel(lab)
        if col_ == 'SPREAD_MODEL':
            a.axhline(0.005, c='r', lw=0.6); a.axhline(0.0, c='k', lw=0.4)
    ax[0, k].set_title(f'{exp} {f.group}', fontsize=9)
ax[0, 0].legend(fontsize=7, loc='upper left', markerscale=3)
fig.tight_layout(); fig.savefig(f'{VAL}/fig_stargal.png', dpi=110); plt.close(fig)
R = pd.DataFrame(rows); R.to_csv(f'{VAL}/stargal.csv', index=False)
pd.set_option('display.width', 250); print(R.round(3).to_string())
