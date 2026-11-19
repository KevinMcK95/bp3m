"""(ii) Error calibration.
 A) Repeat pairs (same pointing/night or consecutive nights): per (CCD_A, CCD_B) a 2nd-order polynomial maps B pixel
    positions onto A pixels (fit on bright point sources, clipped); residuals are whitened with C_A + J C_B J^T
    using the quoted pixel covariances (ERRX2/ERRY2/ERRXY, WIN and PSF).
 B) Gaia DR3 (5p/6p, propagated to the frame epoch): per CCD affine (and cubic) map from the CFHT tangent plane
    (from ALPHA/DELTA WIN or PSF) to Gaia; residuals whitened with C_CFHT(world, deg^2 -> mas^2) + C_Gaia.
Writes validation/pulls_pairs.csv, pulls_gaia.csv and figures."""
import sys, numpy as np, pandas as pd
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from val_common import *

PAIRS = [('810410p', '810411p'), ('810404p', '810405p'), ('1235325p', '1235326p'), ('1235141p', '1235142p'),
         ('884944p', '884945p'), ('2161592p', '2161757p'), ('845491p', '845492p')]
GAIA_FIELD = {'AndXII_Ibata2005': 'AndXII', 'AndXII_CFIS': 'AndXII', 'AndXIV_PAndAS2010': 'AndXIV',
              'Draco_CFIS': 'Draco', 'GD1': 'GD1', 'W3': 'W3'}
BINS = np.arange(16, 27, 1.0)
METH = {'WIN': ('XWIN_IMAGE', 'YWIN_IMAGE', 'ERRX2WIN_IMAGE', 'ERRY2WIN_IMAGE', 'ERRXYWIN_IMAGE',
                'ALPHAWIN_J2000', 'DELTAWIN_J2000', 'ERRX2WIN_WORLD', 'ERRY2WIN_WORLD', 'ERRXYWIN_WORLD'),
        'PSF': ('XPSF_IMAGE', 'YPSF_IMAGE', 'ERRX2PSF_IMAGE', 'ERRY2PSF_IMAGE', 'ERRXYPSF_IMAGE',
                'ALPHAPSF_J2000', 'DELTAPSF_J2000', 'ERRX2PSF_WORLD', 'ERRY2PSF_WORLD', 'ERRXYPSF_WORLD')}

def good(d, m):
    x, y, cxx, cyy, cxy = METH[m][:5]
    ok = (d.FLAGS == 0) & (d.IMAFLAGS_ISO == 0) & (d[cxx] > 0) & (d[cyy] > 0) & (d[cxx] * d[cyy] > d[cxy] ** 2)
    ok &= (d.FLAGS_WIN == 0) if m == 'WIN' else (d.MAG_PSF < 90) & (d.FLAGS_MODEL == 0)
    return ok

def binstats(rows, key, mag, z1, z2, res_mas, err_mas, ptlike):
    for samp, sel in (('point', ptlike), ('all', np.ones(len(mag), bool))):
        for lo in BINS[:-1]:
            b = sel & (mag >= lo) & (mag < lo + 1)
            if b.sum() < 20:
                continue
            m1, s1, c1, n = robust(z1[b]); m2, s2, c2, _ = robust(z2[b])
            rows.append(dict(**key, sample=samp, mag_lo=lo, n=n, mu_z1=m1, sig_z1=s1, std_z1=c1, mu_z2=m2, sig_z2=s2,
                             std_z2=c2, chi2_med=np.median((z1[b] ** 2 + z2[b] ** 2)) / 1.386,
                             res_rms_mas=1.4826 * np.median(np.abs(res_mas[b])), err_med_mas=np.median(err_mas[b])))

def pairs(F):
    rows = []
    for a, b in PAIRS:
        if a not in F.index or b not in F.index:
            continue
        try:
            A, B = load_cat(a), load_cat(b)
        except FileNotFoundError:
            print('missing', a, b); continue
        for m in ('WIN', 'PSF'):
            x, y, cxx, cyy, cxy, ra, de = METH[m][:7]
            Ag, Bg = A[good(A, m)].reset_index(drop=True), B[good(B, m)].reset_index(drop=True)
            # step 1: 2" sky match with the (crude) Elixir WCS to find CCD pairs and seed the maps
            i, j, _ = match(Ag[ra].values, Ag[de].values, Bg[ra].values, Bg[de].values, 2.0)
            seed = pd.DataFrame({'i': i, 'j': j, 'ccdA': Ag.ccd.values[i], 'ccdB': Bg.ccd.values[j]})
            seed = seed[(Ag.SNR_WIN.values[i] > 30) & (np.abs(Ag.SPREAD_MODEL.values[i]) < 0.005)]
            out = []
            for (ka, kb), sd in seed.groupby(['ccdA', 'ccdB']):
                if len(sd) < 30:
                    continue
                ia, jb = sd.i.values, sd.j.values
                pred, jac, keep = fit_poly(Bg[x].values[jb], Bg[y].values[jb], Ag[x].values[ia], Ag[y].values[ia], order=2)
                # step 2: map every B source of CCD kb into A pixels and re-match within 1.5 px on CCD ka
                sa = np.where(Ag.ccd.values == ka)[0]; sb = np.where(Bg.ccd.values == kb)[0]
                px, py = pred(Bg[x].values[sb], Bg[y].values[sb])
                dd, kk = cKDTree(np.c_[Ag[x].values[sa], Ag[y].values[sa]]).query(np.c_[px, py], distance_upper_bound=1.5)
                ok = np.isfinite(dd)
                ia, jb, px, py = sa[kk[ok]], sb[ok], px[ok], py[ok]
                J = jac(Bg[x].values[jb], Bg[y].values[jb])
                Cb = np.stack([np.stack([Bg[cxx].values[jb], Bg[cxy].values[jb]], -1), np.stack([Bg[cxy].values[jb], Bg[cyy].values[jb]], -1)], -2)
                Cbt = J @ Cb @ np.swapaxes(J, -1, -2)
                out.append(pd.DataFrame({'dx': Ag[x].values[ia] - px, 'dy': Ag[y].values[ia] - py,
                                         'cxx': Ag[cxx].values[ia] + Cbt[:, 0, 0], 'cyy': Ag[cyy].values[ia] + Cbt[:, 1, 1],
                                         'cxy': Ag[cxy].values[ia] + Cbt[:, 0, 1], 'mag': Ag.MAG_AUTO.values[ia],
                                         'pt': (np.abs(Ag.SPREAD_MODEL.values[ia]) < 0.005) & (np.abs(Bg.SPREAD_MODEL.values[jb]) < 0.005)}))
            if not out:
                continue
            G = pd.concat(out)
            z1, z2, _, _ = whiten(G.dx.values, G.dy.values, G.cxx.values, G.cyy.values, G.cxy.values)
            pix = 187.0  # mas per pixel (MegaCam 0.187"/px)
            res = G.dx.values * pix  # x-component of the difference (robust sigma -> per-axis scatter)
            err = np.sqrt((G.cxx + G.cyy).values / 2) * pix
            binstats(rows, dict(test='pair', frames=f'{a}-{b}', band=F.loc[a, 'band'], method=m),
                     G.mag.values, z1, z2, res, err, G.pt.values)
            print(f'pair {a}-{b} {m}: {len(G)} matches', flush=True)
    return pd.DataFrame(rows)

def gaia(F):
    rows = []
    for exp, f in F.iterrows():
        try:
            D = load_cat(exp, f.group)
        except FileNotFoundError:
            continue
        g = gaia_at_epoch(GAIA_FIELD[f.group], f.mjd, f.ra, f.dec)
        g = g[(g.ruwe < 1.4) & (g.astrometric_excess_noise_sig < 2)]
        for m in ('WIN', 'PSF'):
            x, y, cxx, cyy, cxy, ra, de, wxx, wyy, wxy = METH[m]
            Dg = D[good(D, m) & (D[wxx] > 0)].reset_index(drop=True)
            xi, eta = tangent(Dg[ra].values, Dg[de].values, f.ra, f.dec)
            # The Elixir header WCS is a crude linear TAN: robust per-CCD offset search + cubic, then 0.4" match
            jj, ok, _, _ = gaia_match(Dg.ccd.values, xi, eta, Dg.SNR_WIN.values, g.xi.values, g.eta.values)
            for order, lab in ((1, 'affine'), (3, 'cubic')):
                out = []
                for k in np.unique(Dg.ccd.values[ok]):
                    s = np.where(ok & (Dg.ccd.values == k))[0]
                    if len(s) < 25:
                        continue
                    gs = g.iloc[jj[s]]
                    pred, jac, keep = fit_poly(xi[s], eta[s], gs.xi.values, gs.eta.values, order=order)
                    px, py = pred(xi[s], eta[s]); J = jac(xi[s], eta[s])
                    C = np.stack([np.stack([Dg[wxx].values[s], Dg[wxy].values[s]], -1),
                                  np.stack([Dg[wxy].values[s], Dg[wyy].values[s]], -1)], -2) * DEG2MAS2
                    Ct = J @ C @ np.swapaxes(J, -1, -2)
                    out.append(pd.DataFrame({'dx': (gs.xi.values - px) * 3.6e6, 'dy': (gs.eta.values - py) * 3.6e6,
                                             'cxx': Ct[:, 0, 0] + gs.cxx.values, 'cyy': Ct[:, 1, 1] + gs.cyy.values,
                                             'cxy': Ct[:, 0, 1] + gs.cxy.values, 'mag': Dg.MAG_AUTO.values[s],
                                             'ecf': np.sqrt((Ct[:, 0, 0] + Ct[:, 1, 1]) / 2),
                                             'eg': np.sqrt((gs.cxx.values + gs.cyy.values) / 2),
                                             'pt': np.abs(Dg.SPREAD_MODEL.values[s]) < 0.005, 'G': gs.phot_g_mean_mag.values}))
                if not out:
                    continue
                G = pd.concat(out)
                z1, z2, _, _ = whiten(G.dx.values, G.dy.values, G.cxx.values, G.cyy.values, G.cxy.values)
                res = G.dx.values
                binstats(rows, dict(test=f'gaia_{lab}', frames=exp, band=f.band, method=m), G.mag.values, z1, z2,
                         res, G.ecf.values, G.pt.values)
                rows[-1]['median_gaia_err_mas'] = float(np.median(G.eg))
            print(f'gaia {exp} {m}: {ok.sum()} matches', flush=True)
    return pd.DataFrame(rows)

def plot(df, path, title):
    tests = df[['test', 'frames']].drop_duplicates().values.tolist()
    n = len(tests); nc = 3; nr = int(np.ceil(n / nc))
    fig, ax = plt.subplots(nr, nc, figsize=(5 * nc, 3.4 * nr), squeeze=False)
    for a, (t, fr) in zip(ax.flat, tests):
        for m, c in (('WIN', 'C0'), ('PSF', 'C3')):
            s = df[(df.test == t) & (df.frames == fr) & (df.method == m) & (df['sample'] == 'point')]
            a.plot(s.mag_lo + 0.5, s.sig_z1, 'o-', c=c, label=f'{m} sigma(z1)')
            a.plot(s.mag_lo + 0.5, s.sig_z2, 's--', c=c, mfc='none', label=f'{m} sigma(z2)')
            a.plot(s.mag_lo + 0.5, s.mu_z1, 'x:', c=c, alpha=0.6)
        a.axhline(1, c='k', lw=0.8); a.axhline(0, c='grey', lw=0.5)
        a.set_ylim(-0.5, 4); a.set_title(f'{t} {fr}', fontsize=9); a.set_xlabel('MAG_AUTO'); a.set_ylabel('pull sigma (robust)')
    ax.flat[0].legend(fontsize=7)
    for a in ax.flat[n:]:
        a.axis('off')
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)

if __name__ == '__main__':
    F = frames()
    which = sys.argv[1] if len(sys.argv) > 1 else 'both'
    TAG = os.environ.get('TAG', '')
    if os.environ.get('PAIRS_ONLY'):
        PAIRS[:] = [tuple(p.split('-')) for p in os.environ['PAIRS_ONLY'].split(',')]
    if which in ('pairs', 'both'):
        P = pairs(F); P.to_csv(f'{VAL}/pulls_pairs{TAG}.csv', index=False)
        plot(P, f'{VAL}/fig_pulls_pairs{TAG}.png', 'Repeat-pair pulls (point sources): robust sigma of whitened residuals; x = mean')
    if which in ('gaia', 'both'):
        Gd = gaia(F); Gd.to_csv(f'{VAL}/pulls_gaia{TAG}.csv', index=False)
        for lab in ('affine', 'cubic'):
            plot(Gd[Gd.test == f'gaia_{lab}'], f'{VAL}/fig_pulls_gaia_{lab}{TAG}.png',
                 f'CFHT vs Gaia DR3 at epoch, per-CCD {lab} map: pull sigma (point sources)')
