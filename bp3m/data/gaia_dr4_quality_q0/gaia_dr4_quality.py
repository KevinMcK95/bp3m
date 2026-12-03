"""gaia_dr4_quality.py -- PRELIMINARY Gaia DR4 quality selection for BP3M (pop_fit session, 2026-12-03, version q0).

Standalone: numpy + the JSON next to this file (cstar_recentred_v4.json).  No RUWE anywhere.  2p rows are always kept.

    out = quality_dr4(cols, is_qso=None, cstar_nsigma=5.0)

cols: dict / DataFrame of equal-length arrays (DR4 column names; table in brackets)
  [AllSourceAstrometry]  astro_pipeline, astrometric_params, quality_flag, visibility_periods_used,
                         astrometric_sigma5d_max, astrometric_gof_al, ipd_frac_multi_peak, ipd_gof_harmonic_amplitude
  [AllSourcePhotometry]  phot_g_mean_mag, bp_rp, phot_g_mean_flux, phot_bp_mean_flux, phot_rp_mean_flux
  [GaiaSource]           phot_proc_flag, classprob_dsc_combmod_galaxy   (photometry + flags only; NEVER GaiaSource astrometry)
  [AllSourceFlags]       non_single_star
Missing values = NaN (a source absent from a joined table).  A NaN never fails a cut, except that the Eq. 44 acceptance needs
finite G, visibility_periods_used and astrometric_sigma5d_max.
is_qso: optional bool array, True for sources used AS QUASARS (Gaia-CRF4 / vetted lists): they get the quasar rule.

Returned dict of arrays:
  sol         'full' = main-AGIS full solution (astro_pipeline 3, astrometric_params 95, quality_flag 0)
              '2p'   = main-AGIS position-only (astro_pipeline 3, astrometric_params 3, quality_flag 0)
              '2p_flagged' = main-AGIS position-only with quality_flag != 0 (in the test cones: G ~ 21-22, median 1 visibility
                     period, almost never in GaiaSource).  NOT in ref_ok by default -- open decision for the user.
              'none' = anything else (other pipelines, full solutions with quality_flag != 0 = duplicate losers): NOT a usable
                     Gaia row, never use its astrometry
  phot_class  'P' primaries (phot_proc_flag bit 1 set: 6, 7), 'S' secondaries (4), 'O' other / missing
  z_cstar     recentred C* pull for the source's class; NaN = not evaluated (missing flux / colour, cell with < 300 fit stars)
  colour_ok   Gaia colour / flux usable: z_cstar finite and |z_cstar| <= cstar_nsigma.  False does NOT remove the astrometry.
  astrom_ok   sol == 'full' and Eq. 44 acceptance and gof_al <= 3 and ipd_frac_multi_peak <= 10 and no non_single_star
              bit 1|2|4 and P_galaxy <= 0.5          (stars);
              sol == 'full' and ipd_gof_harmonic_amplitude < 0.2 and gof_al < 3   (is_qso)
  ref_ok      eligible as a Gaia reference:  sol == '2p'  or  astrom_ok          (replaces every "RUWE <= 1.4 trust" rule)
  clean       calibration grade (replaces clean_label / calibrator selections):
              astrom_ok and not is_qso and phot_class == 'P' and not (z_cstar finite and |z_cstar| > cstar_nsigma)
  reason      first failed step for rows with ref_ok False ('' otherwise)
"""
import json, os, numpy as np
VERSION = 'q0-prelim-2026-12-03'
_CAL = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cstar_recentred_v4.json')))
GOF_AL_MAX, IPD_MULTI_MAX, PGAL_MAX, NSS_BITS, QSO_IPD_GOF_MAX, QSO_GOF_AL_MAX, NVPU_MIN, S5D_FAC = 3.0, 10.0, 0.5, 7, 0.2, 3.0, 9, 1.2


def f_dr4(x):
    x = np.asarray(x, float)
    return np.select([x < -0.5, x < 3.5, x < 6.0],
                     [1.228154161 + 0 * x, -0.00159616*x**4 + 0.00228685*x**3 + 0.04358127*x**2 + 0.03050176*x + 1.23289534,
                      -0.01520942983*x**2 + 0.2732168445*x + 0.9621034757], 2.053865068)


def phot_class(phot_proc_flag):
    f = np.asarray(phot_proc_flag, float); ok = np.isfinite(f); fl = np.where(ok, f, 0).astype(np.int64)
    return np.where(ok & ((fl & 2) > 0), 'P', np.where(ok & (fl == 4), 'S', 'O'))


def z_cstar(G, bp_rp, flux_g, flux_bp, flux_rp, cls):
    G, x = np.asarray(G, float), np.asarray(bp_rp, float)
    with np.errstate(all='ignore'):
        C = (np.asarray(flux_bp, float) + np.asarray(flux_rp, float)) / np.asarray(flux_g, float)
    xc, gc = np.array(_CAL['bp_rp_nodes']), np.array(_CAL['G_nodes'])
    ge, xe = np.array(_CAL['cell']['G_edges']), np.array(_CAL['cell']['bp_rp_edges'])
    z = np.full(len(G), np.nan)
    ok = np.isfinite(G) & np.isfinite(x) & np.isfinite(C) & (x >= xe[0]) & (x <= xe[-1]) & (G >= ge[0]) & (G <= ge[-1])
    gi = np.clip(np.digitize(G, ge) - 1, 0, len(ge) - 2); xi = np.clip(np.digitize(x, xe) - 1, 0, len(xe) - 2)
    for k in 'PSO':
        q = ok & (cls == k)
        if not q.any(): continue
        c, ce = _CAL['classes'][k], _CAL['cell']['classes'][k]
        z0 = (C[q] - f_dr4(x[q]) - np.interp(x[q], xc, c['delta']) - np.interp(G[q], gc, c['gamma'])) / np.interp(G[q], gc, c['sigma'])
        t = (z0 - np.array(ce['mu'])[gi[q], xi[q]]) / np.array(ce['sd'])[gi[q], xi[q]]
        t[~np.array(ce['valid'])[gi[q], xi[q]]] = np.nan
        z[q] = t
    return z


def quality_dr4(cols, is_qso=None, cstar_nsigma=5.0):
    g = lambda c: np.asarray(cols[c], float)
    n = len(g('astro_pipeline'))
    qso = np.zeros(n, bool) if is_qso is None else np.asarray(is_qso, bool)
    main = (g('astro_pipeline') == 3) & (g('quality_flag') == 0)
    ap = g('astrometric_params')
    sol = np.where(main & (ap == 95), 'full', np.where(main & (ap == 3), '2p', 'none'))
    sol = np.where((g('astro_pipeline') == 3) & (ap == 3) & (g('quality_flag') != 0), '2p_flagged', sol)
    full = sol == 'full'
    G = g('phot_g_mean_mag')
    cls = phot_class(cols['phot_proc_flag'])
    z = z_cstar(G, g('bp_rp'), g('phot_g_mean_flux'), g('phot_bp_mean_flux'), g('phot_rp_mean_flux'), cls)
    with np.errstate(all='ignore'):
        gam4 = np.minimum(10 ** (0.2 * np.maximum(np.maximum(6 - G, 0), G - 18)), 10)
        acc = (g('visibility_periods_used') >= NVPU_MIN) & (g('astrometric_sigma5d_max') < S5D_FAC * gam4)   # NaN -> False
        gof, ipd, hamp, pgal = g('astrometric_gof_al'), g('ipd_frac_multi_peak'), g('ipd_gof_harmonic_amplitude'), g('classprob_dsc_combmod_galaxy')
        nssv = g('non_single_star'); nss = (np.where(np.isfinite(nssv), nssv, 0).astype(np.int64) & NSS_BITS) > 0
        steps_star = [('eq44', ~acc), ('gof_al', gof > GOF_AL_MAX), ('ipd_frac_multi_peak', ipd > IPD_MULTI_MAX),
                      ('non_single_star', nss), ('galaxy', pgal > PGAL_MAX)]
        steps_qso = [('qso_ipd_gof_harmonic_amplitude', hamp >= QSO_IPD_GOF_MAX), ('qso_gof_al', gof >= QSO_GOF_AL_MAX)]
    reason = np.where(sol == 'none', 'not_main_agis', np.where(sol == '2p_flagged', '2p_quality_flag', '')).astype(object)
    for steps, who in ((steps_star, ~qso), (steps_qso, qso)):
        for lab, bad in steps:
            m = full & who & bad & (reason == '')
            reason[m] = lab
    astrom_ok = full & (reason == '')
    ref_ok = (sol == '2p') | astrom_ok
    cfail = np.isfinite(z) & (np.abs(z) > cstar_nsigma)
    return dict(sol=sol, phot_class=cls, z_cstar=z, colour_ok=np.isfinite(z) & ~cfail, astrom_ok=astrom_ok, ref_ok=ref_ok,
                clean=astrom_ok & ~qso & (cls == 'P') & ~cfail, reason=reason.astype(str))
