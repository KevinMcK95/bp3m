"""MegaCam photometric calibration per frame and CCD against Legacy Surveys DR10 (10-29).  Found while preparing the release:
103 of 2,778 frames (2003 legacy r, 2023 CFIS r, ...) carry no Elixir PHOT_C, so SExtractor ran with the 30.0 fallback zero point
of frame_zp.py (~3.4 mag off) and their MAG_PSF entered the mean magnitudes.  No fallback data: every frame/CCD gets its zero
point from LS DR10 here, Elixir only as a cross-check; a CCD without enough calibrators gets NO photometry (counted, not filled).

Reference: LS DR10 observed (not dereddened) PSF-type sources, maskbits == 0, fracflux_r < 0.05, 17 < r < 21, matched within 0.5"
to SExtractor flags == 0, magerr_psf < 0.05 detections.  Reference band + colour per MegaCam band: g -> LS g, colour g - r;
r -> LS r, g - r; i -> LS r, r - z (LS-North has no i).  Colour pivot 0.6 (g - r) / 0.3 (r - z), clipped to [-0.5, 2.5].
Model per detection:  mag_psf - m_ref = zp(exp, ccd) + c1 x + c2 x^2,  x = colour - pivot, (c1, c2) per (band, filter
generation (year >= 2015 'new' as the build), LS region (release 9011 north / 10000 south)); fitted by alternating per-CCD
medians and the global colour polynomial (3 passes, 4-sigma MAD clip).  zp is then re-centred per (band, generation, region)
so its median over CCDs of Elixir-calibrated frames is 0 (the i band is referenced to LS r): corrected magnitude =
mag_psf - zp(exp, ccd) is the Elixir MegaCam AB system on average, with LS DR10 fixing every frame's / CCD's zero point
relative to it (and the 30.0-fallback frames, which are excluded from the anchor).  A CCD needs >= NMIN calibrators of ONE LS region (the region with
more stars; mixed-region CCDs use that region's colour terms).
Stages:  match  [workers]  -> photcal/match/<exp>.parquet          (calibrator rows per frame)
         fit               -> photcal/zp_ccd.csv, colour_terms.csv, summary.json, fig_photcal.png
Env sextr_cfht.  Usage: photcal_frames.py match 8 | fit"""
import sys, glob, json, time, numpy as np, pandas as pd
from pathlib import Path
from astropy.table import Table
from astropy.io import fits
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; O = G / 'photcal'; MO = O / 'match'; MO.mkdir(parents=True, exist_ok=True)
NMIN = 10; PIV = {'g': 0.6, 'r': 0.6, 'i': 0.3}; REF = {'g': ('g', 'g', 'r'), 'r': ('r', 'g', 'r'), 'i': ('r', 'r', 'z')}

def unit(ra, dec):
    a, d = np.radians(ra), np.radians(dec); return np.c_[np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]
chord = lambda arcsec: 2 * np.sin(np.radians(arcsec / 3600) / 2)

def ls_tiles(ra_lo, ra_hi, de_lo, de_hi):
    fs = [f for f in glob.glob(str(G / 'external/ls_dr10/tile_*.parquet'))
          if ra_lo - 0.5 <= float(Path(f).stem.split('_')[1]) <= ra_hi and de_lo - 0.5 <= float(Path(f).stem.split('_')[2]) <= de_hi]
    cols = ['ra', 'dec', 'type', 'release', 'maskbits', 'fracflux_r'] + [f'flux_{b}' for b in 'grz']
    return pd.concat([pd.read_parquet(f, columns=cols) for f in fs], ignore_index=True) if fs else None

def match_one(path):
    h = fits.getheader(path, 1); exp, band, year = h['EXP'], h['BAND'], float(h['YEAR'])
    out = MO / f'{exp}.parquet'
    if out.exists(): return exp, 'skip'
    t = Table.read(path).to_pandas()
    t = t[(t['flags'] == 0) & (t.magerr_psf > 0) & (t.magerr_psf < 0.05) & (t.mag_psf < 90)]
    L = ls_tiles(t.ra.min(), t.ra.max(), t.dec.min(), t.dec.max()) if len(t) else None
    if L is None or not len(t):
        pd.DataFrame(columns=['exp']).to_parquet(out); return exp, 'no LS coverage'
    with np.errstate(divide='ignore', invalid='ignore'):
        for b in 'grz': L[b] = np.where(L[f'flux_{b}'] > 0, 22.5 - 2.5 * np.log10(L[f'flux_{b}']), np.nan)
    L = L[(L.type.astype(str) == 'PSF') & (L.maskbits == 0) & (L.fracflux_r < 0.05) & L.r.between(17, 21)]
    d, j = cKDTree(unit(L.ra.values, L.dec.values)).query(unit(t.ra.values, t.dec.values), distance_upper_bound=chord(0.5))
    ok = np.isfinite(d); j = j[ok]; t = t[ok]
    rb, c1, c2 = REF[band]
    o = pd.DataFrame(dict(exp=exp, band=band, gen='new' if year >= 2015.0 else 'old', year=year, ccd=t.ccd.values,
                          mag_psf=t.mag_psf.values, magerr=t.magerr_psf.values, m_ref=L[rb].values[j],
                          col=L[c1].values[j] - L[c2].values[j], region=L.release.values[j].astype(int), ra=t.ra.values, dec=t.dec.values))
    o = o[np.isfinite(o.m_ref) & np.isfinite(o.col)]
    o.to_parquet(out, index=False); return exp, f'{len(o)} calibrators'

def design(x):
    return np.c_[x, x * x]

def fit():
    t0 = time.time()
    fs = sorted(MO.glob('*.parquet')); frames = sorted(glob.glob(str(G / 'astrom_v2/*.fits')))
    frames = [f for f in frames if not f.endswith('.tmp.fits')]
    if len(fs) != len(frames): raise RuntimeError(f'match incomplete: {len(fs)} of {len(frames)} frames')
    D = pd.concat([pd.read_parquet(f) for f in fs if pd.read_parquet(f, columns=['exp']).shape[0]], ignore_index=True)
    D['x'] = D.col.clip(-0.5, 2.5) - D.band.map(PIV); D['dm'] = D.mag_psf - D.m_ref
    # one LS region per CCD: the one with more calibrators
    reg = D.groupby(['exp', 'ccd', 'region']).size().rename('n').reset_index().sort_values('n').drop_duplicates(['exp', 'ccd'], keep='last')
    D = D.merge(reg[['exp', 'ccd', 'region']], on=['exp', 'ccd', 'region'])
    D['key'] = D.band + '_' + D.gen + '_' + D.region.astype(str)
    keep = np.ones(len(D), bool); col = np.zeros(len(D)); CT = {}
    for it in range(3):
        zp = (D.dm - col)[keep].groupby([D.exp[keep], D.ccd[keep]]).median()
        z = zp.reindex(pd.MultiIndex.from_arrays([D.exp, D.ccd])).values
        for k, ix in D.groupby('key').indices.items():
            ii = ix[keep[ix]]; A = design(D.x.values[ii]); c, *_ = np.linalg.lstsq(A, D.dm.values[ii] - z[ii], rcond=None)
            CT[k] = c; col[ix] = design(D.x.values[ix]) @ c
        res = D.dm.values - z - col
        mad = pd.Series(np.abs(res)).groupby([D.exp.values, D.ccd.values]).transform('median').values * 1.4826
        keep = np.abs(res) < 4 * np.maximum(mad, 0.01)
    g = pd.DataFrame(dict(exp=D.exp, ccd=D.ccd, r=res, keep=keep))[keep]
    Z = g.groupby(['exp', 'ccd']).agg(n=('r', 'size'), rms=('r', lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))))
    Z['zp'] = zp.reindex(Z.index); Z['zp_err'] = 1.2533 * Z.rms / np.sqrt(Z.n)
    Z = Z.reset_index().merge(D.drop_duplicates(['exp', 'ccd'])[['exp', 'ccd', 'band', 'gen', 'year', 'region']], on=['exp', 'ccd'])
    Z['ok'] = Z.n >= NMIN
    # every (exp, ccd) of every frame: CCDs absent from the calibrator table get ok = False (no photometry)
    allc = []
    for f in frames:
        h = fits.getheader(f, 1); cc = np.unique(fits.getdata(f, 1)['ccd'])
        allc.append(pd.DataFrame(dict(exp=h['EXP'], ccd=cc)))
    allc = pd.concat(allc, ignore_index=True)
    Z = allc.merge(Z, on=['exp', 'ccd'], how='left'); Z['ok'] = Z.ok.fillna(False).astype(bool); Z['n'] = Z.n.fillna(0).astype(int)
    # Elixir cross-check: was the frame run with the 30.0 fallback?
    zp30 = set()
    for f in frames:
        e = fits.getheader(f, 1)['EXP']; lg = next(iter(glob.glob(str(G / 'out' / '*' / f'{e}.log'))), None)
        if lg and 'zp=30.0000' in open(lg).read(): zp30.add(e)
    Z['elixir_fallback'] = Z.exp.isin(zp30)
    Z['key'] = Z.band + '_' + Z.gen + '_' + Z.region.astype('Int64').astype(str)
    anchor = Z[Z.ok & ~Z.elixir_fallback].groupby('key').zp.median()
    if not set(Z.key[Z.ok]) <= set(anchor.index): raise RuntimeError(f'no Elixir anchor for {set(Z.key[Z.ok]) - set(anchor.index)}')
    Z['zp_ls'] = Z.zp; Z['zp'] = Z.zp - Z.key.map(anchor)
    fit.anchor = {k: round(float(v), 4) for k, v in anchor.items()}
    Z.to_csv(O / 'zp_ccd.csv', index=False)
    pd.DataFrame([dict(key=k, c1=v[0], c2=v[1], n=int((D.key == k).sum())) for k, v in CT.items()]).to_csv(O / 'colour_terms.csv', index=False)
    E = Z[Z.ok]
    S = dict(frames=len(frames), ccds=len(Z), ccds_ok=int(Z.ok.sum()), frames_with_no_ok_ccd=int((~Z.groupby('exp').ok.any()).sum()),
             calibrator_rows=int(keep.sum()), clipped=int((~keep).sum()),
             zp_median_by_band={b: float(np.median(E.zp[(E.band == b) & ~E.elixir_fallback])) for b in 'gri' if ((E.band == b) & ~E.elixir_fallback).any()},
             zp_spread_elixir_frames_mad={b: float(1.4826 * np.median(np.abs(E.zp[(E.band == b) & ~E.elixir_fallback] - np.median(E.zp[(E.band == b) & ~E.elixir_fallback]))))
                                          for b in 'gri' if ((E.band == b) & ~E.elixir_fallback).any()},
             elixir_anchor_offsets=fit.anchor, zp_median_fallback_frames=float(np.median(E.zp[E.elixir_fallback])) if E.elixir_fallback.any() else None,
             rms_per_ccd_median=float(E.rms.median()), colour_terms={k: [round(float(x), 4) for x in v] for k, v in CT.items()},
             seconds=round(time.time() - t0))
    json.dump(S, open(O / 'summary.json', 'w'), indent=1); print(json.dumps(S, indent=1), flush=True)
    figure(D, keep, res, Z, CT)

def figure(D, keep, res, Z, CT):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(22, 5)); E = Z[Z.ok]
    for i, b in enumerate('gri'):
        e = E[(E.band == b) & ~E.elixir_fallback]; f_ = E[(E.band == b) & E.elixir_fallback]
        ax[0].hist(e.zp, bins=np.linspace(-0.4, 0.4, 81), histtype='step', color=f'C{i}', label=f'{b}: Elixir frames (n CCD {len(e)})')
        if len(f_): ax[0].hist(f_.zp, bins=np.linspace(-4, 0.4, 89), histtype='stepfilled', alpha=0.3, color=f'C{i}', label=f'{b}: 30.0-fallback frames ({len(f_)})')
    ax[0].set_xlabel('zp(exp, ccd) = MAG_PSF - LS (pivot colour), mag'); ax[0].set_yscale('log'); ax[0].legend(fontsize=7)
    ax[0].set_title('per-CCD zero-point corrections', fontsize=9)
    for i, (k, c) in enumerate(sorted(CT.items())):
        x = np.linspace(-0.8, 1.9, 50); ax[1].plot(x, design(x) @ c, color=f'C{i % 10}', ls='-' if k.endswith('10000') else '--', label=k)
    ax[1].set_xlabel('colour - pivot'); ax[1].set_ylabel('colour term (mag)'); ax[1].legend(fontsize=6, ncol=2); ax[1].set_title('colour terms (solid: LS-South, dashed: LS-North)', fontsize=9)
    ax[2].hist(E.rms, bins=np.linspace(0, 0.1, 51)); ax[2].set_xlabel('robust rms of calibrator residuals per CCD (mag)'); ax[2].set_title(f'median {E.rms.median():.3f} mag', fontsize=9)
    F = E.groupby('exp').agg(year=('year', 'first'), zp=('zp', 'median'), band=('band', 'first'))
    for i, b in enumerate('gri'):
        f_ = F[F.band == b]; ax[3].plot(f_.year, f_.zp, '.', ms=3, color=f'C{i}', label=b)
    ax[3].set_xlabel('epoch'); ax[3].set_ylabel('frame median zp (mag)'); ax[3].set_ylim(-0.5, 0.5); ax[3].legend(fontsize=7)
    ax[3].set_title('frame zero points vs epoch (fallback frames off-scale)', fontsize=9)
    fig.tight_layout(); fig.savefig(O / 'fig_photcal.png', dpi=110)

if __name__ == '__main__':
    if sys.argv[1] == 'match':
        fs = [f for f in sorted(glob.glob(str(G / 'astrom_v2/*.fits'))) if not f.endswith('.tmp.fits')]; W = int(sys.argv[2]) if len(sys.argv) > 2 else 8
        with ProcessPoolExecutor(W) as ex:
            for i, (e, msg) in enumerate(ex.map(match_one, fs, chunksize=4)):
                if (i + 1) % 100 == 0 or 'calibrators' not in msg and msg != 'skip':
                    print(f'{time.strftime("%T")} [{i + 1}/{len(fs)}] {e}: {msg}', flush=True)
        print('MATCH DONE', flush=True)
    elif sys.argv[1] == 'fit':
        fit()
