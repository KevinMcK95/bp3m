"""
Synthetic population-proper-motion tests for the bp3m pop fit (bp3m-synthetic-pop).

Purpose
-------
Quantify how well a comoving group's bulk proper motion mu_pop can be measured from combined HST + Gaia astrometry,
and how badly the usual two-step estimate (per-star PMs from an alignment, then a weighted mean that treats the stars
as independent) misstates its uncertainty.  The per-image alignment r_j (in particular the pointing Delta(alpha0,
delta0)) is degenerate with a common motion of every star in the image: an image placed slightly to the right at
epoch t_j looks exactly like every star moving by (shift / (t_j - t_Gaia)).  Only stars whose motion is known
independently of mu_pop (Gaia PMs of non-members, zero-motion anchors) can break it.

Design
------
1. Template (`build_template`): the REAL field inputs exactly as the v2 pop fit loads them (load_master_v2: Gaia
   stars + HST-only stars, every real detection with its PSF-fit covariance, image epochs / geometry / filters, Gaia
   magnitudes, errors and all ten Gaia correlations).  Positions and Gaia values are replaced later; everything that
   sets the error budget is kept, so "realistic errors vs magnitude" is inherited rather than modelled.
2. Scenario (`Scenario`): which template stars exist, which are members, which images are used, the true kinematics,
   the HST position-error floor, optional Gaia error scaling (DR4-like forecasts).
3. Realisation (`ScenarioModel.realize`): truths drawn from the scenario; Gaia measurements = truth + N(0, C_survey)
   with C_survey the solver's own (inflated) 5x5 Gaia covariance; true alignment r_j drawn from the solver prior
   (pointing from N(0, sigma_pointing_true)); HST detector positions generated from the solver's own observation model
       X(x_c, y_c) r_j = xys_i + J U_ij v_i + eps,     eps ~ N(0, C_hst)
   by inverting the linear plate model, so the estimator sees data drawn from exactly the model it fits: any bias or
   miscalibration in the results is the estimator's, not a forward-model mismatch.
4. Estimators, all on the same realisation:
     joint_cond  : the joint estimate with the covariance CONDITIONAL on the fitted alignment (as if r were exact)
     joint       : the production pop fit, bp3m.pipeline.run_pop_fit._joint_solve_pop iterated with the geometry
                   updates of its Phase 2 (r and mu_pop jointly, stars marginalised; membership known and frozen)
     oracle      : the same with r fixed at the truth (what you would get with a perfect alignment)
     gaia_pop    : the same estimator with every HST detection switched off (Gaia + member priors only)
     gaia_wmean  : weighted mean of member Gaia PMs (2x2 Gaia covariance + sigma_int^2)
     naive_cond  : two-step: alignment from ALL stars without the population prior (prior-free), then weighted mean of member PMs with their r-CONDITIONAL errors
     naive_marg  : two-step with each star's r-MARGINALISED error, stars treated as independent (the usual practice)
     naive_gls   : two-step with the full cross-star covariance  C_vT,i d_ik + G_i C_r G_k^T  (G_i = C_vT,i K_i)
   The MC scatter of each estimator around the truth, against its quoted sigma, is the result (pull mean / sigma).

Outputs go under ~/data_bootes/bp3m/synthetic_pop/<field>/<run>/ (never /tmp or ~).

Usage
-----
    python -m bp3m.pipeline.synthetic_pop template --field Leo_I
    python -m bp3m.pipeline.synthetic_pop run --field Leo_I --run pilot --scenarios paper --n_real 50 --n_proc 4
    python -m bp3m.pipeline.synthetic_pop summarize --field Leo_I --run pilot
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DATA_ROOT = Path('~/data_bootes/bp3m/GaiaHub_results').expanduser()
DEFAULT_OUT_ROOT = Path('~/data_bootes/bp3m/synthetic_pop').expanduser()
DEFAULT_LVD_DIR = Path('~/data_bootes/bp3m/local_volume_database/data').expanduser()
GAIA_EPOCH = 2016.0
N_V = 5
ESTIMATORS = ('joint', 'joint_cond', 'oracle', 'gaia_pop', 'gaia_wmean', 'naive_cond', 'naive_marg', 'naive_gls')


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Template
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _template_path(out_root: Path, field_name: str) -> Path:
    return Path(out_root) / field_name / 'template.pkl'


def _field_sample(field_dir: Path, ra_c: float, dec_c: float, r_min_deg: float = 0.25,
                  g_range: tuple = (18.5, 21.5)) -> dict:
    """Empirical field-star kinematics: real Gaia 5p/6p stars of the field's widest Gaia query, farther than
    r_min_deg from the system centre and in the magnitude range of the HST-matched stars.

    Non-member truths are drawn by resampling these stars.  PMs are used as measured (the field spread, ~10 mas/yr,
    dwarfs their 0.3-1 mas/yr errors); parallaxes are shrunk toward the sample mean by sqrt(1 - <err^2>/var) to remove
    the measurement noise, keeping the empirical PM-parallax correlation (nearby stars move fast), and floored at
    0.02 mas.  In the linear model the true non-member PMs do not change any estimator's precision; this is realism."""
    fs = sorted(Path(field_dir).glob('*_gaia.csv'), key=lambda p: p.stat().st_size)
    if not fs:
        raise FileNotFoundError(f'no *_gaia.csv in {field_dir}')
    g = pd.read_csv(fs[-1])
    gm = g['gmag'] if 'gmag' in g else g['phot_g_mean_mag']
    r = np.hypot((g['ra'] - ra_c) * np.cos(np.radians(dec_c)), g['dec'] - dec_c)
    ok = (r > r_min_deg) & g['pmra'].notna() & g['pmdec'].notna() & g['parallax'].notna() & gm.between(*g_range)
    s = g[ok]
    plx, eplx = s['parallax'].to_numpy(float), s['parallax_error'].to_numpy(float)
    m = float(np.median(plx))
    v = float(np.var(plx))
    shrink = float(np.sqrt(max(v - np.mean(eplx ** 2), 0.0) / v)) if v > 0 else 0.0
    plx_t = np.maximum(m + (plx - m) * shrink, 0.02)
    pm = np.column_stack([s['pmra'].to_numpy(float), s['pmdec'].to_numpy(float)])
    return dict(pmra=pm[:, 0], pmdec=pm[:, 1], plx=plx_t, n=int(len(s)), source=str(fs[-1]), r_min_deg=r_min_deg,
                g_range=list(g_range), centre=[ra_c, dec_c], plx_shrink=shrink,
                pm_median=np.median(pm, axis=0).tolist(),
                pm_p16_p84=np.percentile(pm, [16, 84], axis=0).tolist(),
                plx_median=float(np.median(plx_t)))


def field_defaults(member_table: Path, lvd_dir: Path = DEFAULT_LVD_DIR) -> dict:
    """Per-field Scenario defaults.

    Physical truths come from the local Local Volume Database copy (bp3m.pipeline.run_pop_fit._lookup_lvd), keyed by
    the --lvd_key of the field's production pop-fit command (bp3m_pop_fit_command.txt next to member_table):
    mu_pop = LVD literature PM (mu_pop_init), plx_pop / sigma_plx from the LVD distance, sigma_int = LVD sigma_pm.
    The plate model and its prior hyper-parameters mirror the production run_config.  The HST position-error floor
    is NOT inherited (Scenario default 0.05 px, the floor validated on Leo I)."""
    from bp3m.pipeline.run_pop_fit import _lookup_lvd
    import re
    member_table = Path(member_table)
    cmd = member_table.parent / 'bp3m_pop_fit_command.txt'
    m = re.search(r'--lvd_key\s+(\S+)', cmd.read_text()) if cmd.exists() else None
    if m is None:
        raise SystemExit(f'field_defaults: no --lvd_key in {cmd}; cannot take truths from the LVD')
    key = m.group(1)
    lvd = _lookup_lvd(Path(lvd_dir), key)
    rc = member_table.parent / 'run_config.json'
    c = json.loads(rc.read_text()) if rc.exists() else {}
    # LVD first; a quantity the LVD lacks (e.g. no measured dispersion -> no sigma_pm) is taken from the production
    # pop fit's run_config (which resolved it the same way); the source of every truth is recorded
    src, d = {}, {}
    for name, lk, ck in (('plx_pop', 'plx_pop', 'plx_pop'), ('sigma_plx', 'sigma_plx_tot', 'sigma_plx_tot'),
                         ('sigma_int', 'sigma_pm', 'sigma_pm')):
        if lvd.get(lk) is not None:
            d[name], src[name] = float(lvd[lk]), 'LVD'
        elif c.get(ck) is not None:
            d[name], src[name] = float(c[ck]), 'production run_config'
        else:
            raise SystemExit(f'field_defaults: no {name} in LVD {key} or {rc}')
    if lvd.get('mu_pop_init') is not None:
        d['mu_pop'], src['mu_pop'] = tuple(float(x) for x in lvd['mu_pop_init']), 'LVD'
    elif c.get('mu_pop_ra') is not None:
        d['mu_pop'], src['mu_pop'] = (float(c['mu_pop_ra']), float(c['mu_pop_dec'])), 'production run_config'
    else:
        raise SystemExit(f'field_defaults: no literature PM for {key}')
    d['_sources'] = src
    if c:
        hp = c.get('prior_hyperparams', {})
        d.update({k: v for k, v in dict(
            fit_chip_offset=c.get('fit_chip_offset'), poly_order=c.get('poly_order'),
            prior_sigma_rot_deg=hp.get('sigma_rot_deg'), prior_sigma_scale=hp.get('sigma_scale'),
            prior_sigma_skew=hp.get('sigma_skew'), prior_sigma_pointing=hp.get('sigma_pointing_mas'),
            prior_sigma_chip_px=hp.get('sigma_chip_px')).items() if v is not None})
    mc = Path(f'~/data_bootes/bp3m/pop_fit_review/prod_r5/main/runs/{key}/gal_fitting_results/{key}/'
              'membership.csv').expanduser()
    if mc.exists():
        d['member_catalog'] = str(mc)                       # production Gaia-only pop fit (prod_r5) of this field
    d['_lvd_key'] = key
    d['_lvd'] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in lvd.items()}
    return d


def refresh_template_defaults(field_name: str, out_root: Path = DEFAULT_OUT_ROOT) -> dict:
    """Recompute the defaults of an existing template in place (no reload of the field data)."""
    p = _template_path(out_root, field_name)
    with open(p, 'rb') as f:
        tpl = pickle.load(f)
    tpl['defaults'] = field_defaults(Path(tpl['member_table']))
    with open(p, 'wb') as f:
        pickle.dump(tpl, f, protocol=pickle.HIGHEST_PROTOCOL)
    return tpl['defaults']


def build_template(field_name: str = 'Leo_I', data_root: Path = DEFAULT_DATA_ROOT, out_root: Path = DEFAULT_OUT_ROOT,
                   hst_max_per_image: int = 1000, member_table: "Path | None" = None, force: bool = False,
                   centre: "tuple | None" = None, field_r_min_deg: float = 0.25,
                   member_seed: "Path | str | None" = None, galaxy_seed: "Path | str | None" = None,
                   position_overrides: "Path | str | None" = None) -> Path:
    """Load the real field once (v2 loader: Gaia + HST-only stars) and pickle it as the synthetic template.

    pos_err_floor = 0 at load: the scenario applies its own floor in quadrature, exactly as the loader would.
    member_table: a pop-fit stellar_astrometry.csv with Gaia_id / is_member (default: the field's
    BP3M_pop_fit_v2_results); it supplies the 'real' membership labels and the non-member field kinematics."""
    out = _template_path(out_root, field_name)
    if out.exists() and not force:
        print(f'  template exists: {out}')
        return out
    from bp3m.pipeline.data_loader_master import load_master_v2
    t0 = time.time()
    # member_seed mirrors production --use_member_seed: seed rows bypass the loader's sigma_PM cut and per-image cap
    # (without it the cap keeps only the ~1000 best-measured, i.e. brightest, HST-only stars per image)
    prio = None
    if member_seed is not None and str(member_seed).lower() != 'none':
        from bp3m.pipeline.run_pop_fit import _read_member_seed
        _, prio = _read_member_seed(member_seed)
        print(f'  member seed {member_seed}: {len(prio)} master rows exempt from the HST-only cuts')
    gal_si = set()
    if galaxy_seed is not None:      # real background galaxies (e.g. a literature anchor list): cap-exempt like seeds
        from bp3m.pipeline.run_pop_fit import _read_member_seed
        _, gal_si = _read_member_seed(galaxy_seed)
        prio = set(prio or ()) | gal_si
        print(f'  galaxy seed {galaxy_seed}: {len(gal_si)} master rows')
    if position_overrides is not None:   # production --position_overrides (EGSF galaxy positions + covariances)
        from bp3m.pipeline.data_loader_master import set_position_overrides
        set_position_overrides(position_overrides)
        print(f'  position overrides {position_overrides}')
    imgs, spi, cat, hst_only = load_master_v2(data_root, field_name, pos_err_floor=0.0,
                                              hst_max_per_image=hst_max_per_image,
                                              priority_source_indices=(prio or None))
    cat = cat.reset_index(drop=True)
    cat['Gaia_id'] = cat['Gaia_id'].astype(np.int64)
    if member_table is None:
        member_table = Path(data_root) / field_name / 'BP3M_pop_fit_v2_results' / 'stellar_astrometry.csv'
    member_table = Path(member_table)
    if not member_table.exists():
        raise FileNotFoundError(f'member table {member_table} not found (pass --member_table)')
    mt = pd.read_csv(member_table, usecols=['Gaia_id', 'is_member'], dtype={'Gaia_id': np.int64})
    lab = dict(zip(mt['Gaia_id'].to_numpy(np.int64), mt['is_member'].astype(bool).to_numpy()))
    real_member = np.array([bool(lab.get(int(g), False)) for g in cat['Gaia_id']])
    in_table = np.array([int(g) in lab for g in cat['Gaia_id']])
    has_pm = np.isfinite(cat['pmra'].to_numpy(float))
    from astropy.time import Time
    img_epoch = {k: float(Time(m['hst_time_mjd'], format='mjd').jyear) for k, m in imgs.items()}
    if centre is None:
        centre = (float(np.median([m['ra0'] for m in imgs.values()])), float(np.median([m['dec0'] for m in imgs.values()])))
    kin = _field_sample(Path(data_root) / field_name / 'Gaia', centre[0], centre[1], field_r_min_deg)
    # HST magnitude per source (master catalogue, via source_index): F814W, else F606W, else F555W/F475W/F435W
    mpath = Path(data_root) / field_name / 'hst_xmatch' / 'master_combined_v2.csv'
    mag_cols = [c for c in ('mag_wmean_F814W', 'mag_wmean_F606W', 'mag_wmean_F555W', 'mag_wmean_F475W',
                            'mag_wmean_F435W') if c in pd.read_csv(mpath, nrows=0).columns]
    mm = pd.read_csv(mpath, usecols=mag_cols)
    hmag = np.full(len(mm), np.nan)
    for c in mag_cols:
        hmag = np.where(np.isfinite(hmag), hmag, mm[c].to_numpy(float))
    si = cat['source_index'].fillna(-1).to_numpy(np.int64) if 'source_index' in cat else np.full(len(cat), -1)
    cat['hst_mag'] = np.where(si >= 0, hmag[np.clip(si, 0, len(hmag) - 1)], np.nan)
    defaults = field_defaults(member_table)
    si_all = cat['source_index'].fillna(-1).to_numpy(np.int64) if 'source_index' in cat else np.full(len(cat), -1)
    galaxy_mask = np.asarray(hst_only, bool) & np.isin(si_all, np.fromiter(gal_si, np.int64) if gal_si else [])
    if gal_si:
        print(f'  galaxy seed rows in the template: {int(galaxy_mask.sum())}/{len(gal_si)}')
    tpl = dict(field=field_name, imgs=imgs, spi=spi, cat=cat, hst_only=np.asarray(hst_only, bool), defaults=defaults,
               galaxy_mask=galaxy_mask, galaxy_seed=(str(galaxy_seed) if galaxy_seed else None),
               position_overrides=(str(position_overrides) if position_overrides else None),
               real_member=real_member, in_member_table=in_table, member_table=str(member_table),
               field_kinematics=kin, img_epoch=img_epoch, created=time.strftime('%Y-%m-%d %H:%M:%S'),
               hst_max_per_image=hst_max_per_image, member_seed=(str(member_seed) if member_seed else None))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'wb') as f:
        pickle.dump(tpl, f, protocol=pickle.HIGHEST_PROTOCOL)
    n_g = int((~tpl['hst_only']).sum())
    print(f'  template: {len(imgs)} images, {n_g} Gaia ({int(has_pm.sum())} with PM) + {int(hst_only.sum())} HST-only; '
          f'real members {int(real_member.sum())} ({int((real_member & ~hst_only).sum())} Gaia); '
          f'field sample n={kin["n"]} (r > {field_r_min_deg} deg): PM median {np.round(kin["pm_median"], 2).tolist()} '
          f'mas/yr, 16-84% {np.round(kin["pm_p16_p84"], 1).tolist()}, plx median {kin["plx_median"]:.3f} mas '
          f'(shrink {kin["plx_shrink"]:.2f})  [{time.time() - t0:.0f} s] -> {out}')
    return out


_ASTRO_COLS = ('ra', 'dec', 'ra_error', 'dec_error', 'parallax', 'parallax_error', 'pmra', 'pmra_error', 'pmdec',
               'pmdec_error', 'ra_dec_corr', 'ra_parallax_corr', 'ra_pmra_corr', 'ra_pmdec_corr', 'dec_parallax_corr',
               'dec_pmra_corr', 'dec_pmdec_corr', 'parallax_pmra_corr', 'parallax_pmdec_corr', 'pmra_pmdec_corr')
DR4_EPOCH = 2017.5


def build_template_dr4(field_name: str, data_root: Path = DEFAULT_DATA_ROOT, out_root: Path = DEFAULT_OUT_ROOT,
                       match_radius_arcsec: float = 0.5, force: bool = False) -> Path:
    """DR4 twin of a DR3 template (user 12-18: 'Gaia-side swap').  The HST side (images, every detection and its covariance,
    the source list) is the DR3 template's; every source is re-matched to the field's d4k-corrected DR4 copy
    (<field>/Gaia_dr4/corrected/*_gaiacorr_d4k_*_exclude.csv, epoch 2017.5, d4k covariances in *_error / *_corr):
      d4k row          -> Gaia 6p row with DR4 values / covariance (id = DR4 source_id, d4k_status 'd4k')
      2p row           -> Gaia 2p row (DR4 position errors, d4k_status '2p')
      excluded / none  -> HST-only row (a DR3 Gaia row needs >= 2 detections to stay, as the loader's HST-only cut)
    Matching: nearest template source within match_radius_arcsec of the DR4 position propagated to 2016.0, one-to-one;
    template galaxies are never matched.  The d4k field modes of the copy (d4kmodes_*.npz) must cover every d4k row kept;
    a d4k row they do not cover is demoted to HST-only (counted).
    The template keeps each row's DR3 view (Gaia_id_dr3, hst_only_dr3, gaia2p_dr3), so scenario labels and truth models
    refer to the same physical stars in both releases.  Output: <out_root>/<field>_dr4/template.pkl."""
    import glob
    out = _template_path(out_root, f'{field_name}_dr4')
    if out.exists() and not force:
        print(f'  {out} exists (--force to rebuild)')
        return out
    t0 = time.time()
    t3 = load_template(field_name, out_root)
    if t3.get('gaia_release', 'dr3') != 'dr3':
        raise SystemExit(f'{field_name}: not a DR3 template')
    cdir = Path(data_root) / field_name / 'Gaia_dr4' / 'corrected'
    cps = sorted(glob.glob(str(cdir / '*_gaiacorr_d4k_*_exclude.csv')))
    mds = sorted(glob.glob(str(cdir / 'd4kmodes_*.npz')), key=os.path.getmtime)
    if len(cps) != 1 or not mds:
        raise SystemExit(f'{cdir}: need exactly one d4k copy (found {len(cps)}) and a d4kmodes npz (found {len(mds)})')
    modes_path = mds[-1]
    D = pd.read_csv(cps[0], low_memory=False, dtype={'source_id': np.int64})
    if (np.abs(D['ref_epoch'].to_numpy(float) - DR4_EPOCH) > 1e-9).any():
        raise SystemExit(f'{cps[0]}: ref_epoch is not {DR4_EPOCH}')
    zmod = np.load(modes_path)
    in_modes = np.isin(D['source_id'].to_numpy(np.int64), zmod['source_id'].astype(np.int64))
    cat3 = t3['cat'].reset_index(drop=True)
    h3 = np.asarray(t3['hst_only'], bool)
    gal = np.asarray(t3.get('galaxy_mask', np.zeros(len(h3), bool)), bool)
    full3 = ~h3 & np.isfinite(cat3['pmra'].to_numpy(float))
    # DR4 positions at 2016.0 (template positions: Gaia rows DR3 2016.0, HST-only rows the master's reference positions)
    dt = 2016.0 - DR4_EPOCH
    cosd = np.cos(np.radians(D['dec'].to_numpy(float)))
    pmra = np.nan_to_num(D['pmra'].to_numpy(float)); pmdec = np.nan_to_num(D['pmdec'].to_numpy(float))
    ra4 = D['ra'].to_numpy(float) + pmra * dt / 3.6e6 / cosd
    de4 = D['dec'].to_numpy(float) + pmdec * dt / 3.6e6
    ra_c, de_c = float(np.median(cat3['ra'])), float(np.median(cat3['dec']))
    def _xy(ra, de):
        return np.column_stack([(ra - ra_c) * np.cos(np.radians(de_c)) * 3600.0, (de - de_c) * 3600.0])
    from scipy.spatial import cKDTree
    cand = np.where(~gal)[0]
    tree = cKDTree(_xy(cat3['ra'].to_numpy(float)[cand], cat3['dec'].to_numpy(float)[cand]))
    dist, ii = tree.query(_xy(ra4, de4), distance_upper_bound=match_radius_arcsec)
    ok = np.isfinite(dist)
    # one-to-one: each template row keeps its nearest DR4 row
    pairs = pd.DataFrame({'d': np.where(ok)[0], 't': cand[ii[ok]], 'r': dist[ok]}).sort_values('r')
    pairs = pairs.drop_duplicates('t').drop_duplicates('d')
    match = -np.ones(len(cat3), int)
    match[pairs['t'].to_numpy()] = pairs['d'].to_numpy()
    st = np.full(len(cat3), 'none', object)
    st[match >= 0] = D['d4k_status'].to_numpy(object)[match[match >= 0]]
    demoted = (st == 'd4k') & ~np.where(match >= 0, in_modes[np.clip(match, 0, None)], False)
    st[demoted] = 'not_in_modes'
    # detections per source (all images)
    ndet = pd.concat([d['Gaia_id'] for d in t3['spi'].values()]).value_counts()
    nd = ndet.reindex(cat3['Gaia_id'].to_numpy(np.int64)).fillna(0).to_numpy(int)
    cat = cat3.copy()
    cat['Gaia_id_dr3'] = np.where(h3, 0, cat3['Gaia_id'].to_numpy(np.int64))
    cat['d4k_status'] = None
    is6 = st == 'd4k'
    is2 = st == '2p'
    to_h = ~h3 & ~is6 & ~is2                                   # DR3 Gaia rows without DR4 reference astrometry
    drop = to_h & (nd < 2)
    newid = cat3['Gaia_id'].to_numpy(np.int64).copy()
    nxt = int(min(-1, cat3.loc[h3, 'Gaia_id'].min() if h3.any() else 0)) - 1
    for k in np.where(to_h & ~drop)[0]:
        newid[k] = nxt; nxt -= 1
    rows4 = match[is6 | is2]
    for c in _ASTRO_COLS:
        v = cat[c].to_numpy(float).copy()
        v[is6 | is2] = D[c].to_numpy(float)[rows4]
        cat[c] = v
    for c in ('pmra', 'pmra_error', 'pmdec', 'pmdec_error', 'parallax', 'parallax_error', 'ra_parallax_corr',
              'ra_pmra_corr', 'ra_pmdec_corr', 'dec_parallax_corr', 'dec_pmra_corr', 'dec_pmdec_corr',
              'parallax_pmra_corr', 'parallax_pmdec_corr', 'pmra_pmdec_corr'):
        cat.loc[is2 | to_h, c] = np.nan
    newid[is6 | is2] = D['source_id'].to_numpy(np.int64)[rows4]
    cat.loc[to_h, ['ra_error', 'dec_error']] = 1e6
    cat.loc[to_h, 'ra_dec_corr'] = 0.0
    for c in ('gmag', 'bpmag', 'rpmag', 'bp_rp', 'ruwe', 'pseudocolour'):
        if c in cat and c in D:
            v = cat[c].to_numpy(float).copy()
            v[is6 | is2] = D[c].to_numpy(float)[rows4]
            cat[c] = v
    cat['d4k_status'] = np.where(is6, 'd4k', np.where(is2, '2p', None))
    cat['Gaia_id'] = newid
    cat['Gaia_time'] = DR4_EPOCH
    # DR4 tables carry no DR3 trust columns; the reference-domain cut is already applied (excluded rows are HST-only here)
    cat = cat.drop(columns=[c for c in ('astrometric_excess_noise_sig', 'pmra_xmatch', 'pmdec_xmatch', 'parallax_xmatch')
                            if c in cat])
    cat['gaia_astrometry_dropped'] = False
    hst_only = ~(is6 | is2)
    keep = ~drop
    remap = dict(zip(cat3['Gaia_id'].to_numpy(np.int64)[keep].tolist(), newid[keep].tolist()))
    spi = {}
    for n, d in t3['spi'].items():
        d = d[d['Gaia_id'].isin(remap)].copy()
        d['Gaia_id'] = d['Gaia_id'].map(remap).astype(np.int64)
        spi[n] = d.reset_index(drop=True)
    sel = np.where(keep)[0]
    cat = cat.iloc[sel].reset_index(drop=True)
    if cat['Gaia_id'].duplicated().any():
        raise SystemExit(f'{field_name}: duplicate ids after the DR4 swap')
    tpl = dict(t3)
    tpl.update(field=f'{field_name}_dr4', cat=cat, spi=spi, hst_only=hst_only[sel],
               real_member=np.asarray(t3['real_member'], bool)[sel],
               in_member_table=np.asarray(t3['in_member_table'], bool)[sel],
               galaxy_mask=gal[sel], hst_only_dr3=h3[sel], gaia2p_dr3=(~h3 & ~full3)[sel],
               gaia_release='dr4', gaia_epoch=DR4_EPOCH, d4k_copy=cps[0], d4k_modes=modes_path,
               dr3_template=str(_template_path(out_root, field_name)), created=time.strftime('%Y-%m-%d %H:%M:%S'))
    counts = {k: int(v) for k, v in pd.Series(st[~h3]).value_counts().items()}
    swap = dict(n_rows_dr3=len(cat3), n_rows_dr4=len(cat), dr3_gaia_status_in_dr4=counts,
                dr3_hst_only_now_d4k=int((h3 & is6).sum()), dr3_hst_only_now_2p=int((h3 & is2).sum()),
                dr3_gaia_to_hst_only=int((to_h & ~drop).sum()), dropped_lt2_detections=int(drop.sum()),
                demoted_not_in_modes=int(demoted.sum()), match_radius_arcsec=match_radius_arcsec,
                n_d4k=int(is6[sel].sum()), n_2p=int(is2[sel].sum()),
                n_members_d4k=int((is6 & np.asarray(t3['real_member'], bool))[sel].sum()),
                n_members_gaia_pm_dr3=int((full3 & np.asarray(t3['real_member'], bool)).sum()))
    tpl['dr4_swap'] = swap
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'wb') as f:
        pickle.dump(tpl, f, protocol=pickle.HIGHEST_PROTOCOL)
    (out.parent / 'dr4_swap.json').write_text(json.dumps(swap, indent=1))
    print(f'  DR4 template {field_name}: {json.dumps(swap)}  [{time.time() - t0:.0f} s] -> {out}')
    return out


def _gaia_env(tpl: dict) -> dict:
    """Process-wide Gaia release / model for a template (the solver reads them from the environment): DR3 templates =
    release dr3 + the DR3 default model (what every DR3 run used); DR4 = d4k with the template's field modes."""
    if tpl.get('gaia_release', 'dr3') == 'dr4':
        return {'BP3M_GAIA_RELEASE': 'dr4', 'BP3M_GAIA_MODEL': f"release=dr4;floor=modes;modes={tpl['d4k_modes']}"}
    return {'BP3M_GAIA_RELEASE': 'dr3', 'BP3M_GAIA_MODEL': ''}


def load_template(field_name: str = 'Leo_I', out_root: Path = DEFAULT_OUT_ROOT) -> dict:
    p = _template_path(out_root, field_name)
    if not p.exists():
        raise FileNotFoundError(f'{p} not found: run `python -m bp3m.pipeline.synthetic_pop template --field {field_name}`')
    with open(p, 'rb') as f:
        return pickle.load(f)


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Scenario
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════

@dataclass
class Scenario:
    """One synthetic configuration.  Labels are fixed per scenario (seeded); everything else is redrawn per realisation.

    labels:
      'real'          : the real pop-fit membership of every template star
      'all_members'   : every kept star is a member
      'fraction'      : Gaia stars are non-members with probability f_nonmem_gaia; HST-only stars with f_nonmem_hst
      'hst_members'   : every Gaia star is a non-member, every HST-only star a member (members invisible to Gaia)
      'catalog'       : Gaia stars are members iff member_catalog[member_p_col] > member_p_min (keyed on source_id;
                        absent stars are non-members, i.e. free reference stars); HST-only stars keep the real labels
    keep: 'all' | 'members' (drop every non-member star from the field)
    include_hst_only: keep the template's HST-only stars
    images: None (all), a 'YYYY-YYYY' epoch range, 'INST/DET' (e.g. 'WFC3/UVIS'), or a path to a list of names
    """
    name: str
    labels: str = 'real'
    f_nonmem_gaia: float = 0.0
    f_nonmem_hst: float = 0.0
    keep: str = 'all'
    include_hst_only: bool = True
    images: "str | None" = None
    mu_pop: tuple = (-0.03, -0.13)          # mas/yr, Leo I-like
    sigma_int: float = 0.0075               # mas/yr; Leo I (LVD sigma_pm)
    plx_pop: float = 0.003873               # mas; Leo I at 258 kpc
    sigma_plx: float = 0.0001425            # mas
    field_pm_mean: "tuple | None" = None    # None -> resample the template's empirical field sample;
    field_pm_cov: "list | None" = None      # else Gaussian N(mean, cov) PMs and N(plx_mean, plx_sd) (> 0.01) parallaxes
    field_plx_mean: float = 0.3
    field_plx_sd: float = 0.2
    pos_err_floor: float = 0.05             # px, added in quadrature (Leo I validated floor)
    gaia_pos_scale: float = 1.0             # Gaia error scale factors (e.g. DR4: pos/plx 0.72, pm 0.37)
    gaia_pm_scale: float = 1.0
    sigma_pointing_true: float = 100.0      # mas (on sky), spread of the true pointing offsets
    poly_order: int = 1
    fit_chip_offset: bool = True            # production 8p, no chip split
    prior_sigma_rot_deg: float = 0.03       # Leo I v2 prior hyper-parameters
    prior_sigma_scale: float = 1e-4
    prior_sigma_skew: float = 5e-5
    prior_sigma_pointing: float = 5000.0
    prior_sigma_chip_px: float = 0.015
    mu_prior_sigma: float = 0.5             # weak mu_pop prior as in production
    mu_prior_centre: str = 'truth_draw'     # 'truth_draw': centre ~ N(truth, mu_prior_sigma^2), a data-independent,
                                            # calibrated prior; 'data': the Gaia weighted mean of the same members
                                            # (as production does with the v1 members) -- uses the Gaia PMs twice
    hst_only_fit: bool = True               # HST-only detections constrain r (production v2: --hst_all_fit)
    max_hst_members: "int | None" = None    # keep only this many HST-only members (others dropped) ...
    hst_member_select: str = 'random'       # ... chosen 'random'ly or the 'brightest' (template hst_mag)
    member_catalog: "str | None" = None     # labels='catalog': membership CSV with source_id + member_p_col
    member_p_col: str = 'P_dwarf'
    member_p_min: float = 0.5
    drop_hst_nonmembers: bool = False       # remove every HST-only non-member (diagnostic)
    hst_nonmember_model: str = 'population' # true kinematics of HST-only non-members: 'field' = resampled Gaia
                                            # foreground stars; 'population' = a distant population at the system's
                                            # distance: PM ~ N(hst_nonmember_pm, hst_nonmember_pm_sd^2), plx = plx_pop
    hst_nonmember_pm: tuple = (0.0, 0.0)    # mas/yr
    hst_nonmember_pm_sd: float = 0.03       # mas/yr (~100 km/s at 760 kpc: M31-halo-like)
    hst_nonmember_plx_scale: float = 1.0    # scale the TRUE parallax of HST-only non-members (0 = matches the
                                            # zero-mean diffuse prior exactly; diagnostic)
    use_template_galaxies: bool = False     # the template's real galaxy-seed sources become zero-motion anchors
                                            # (False: they are dropped from the field)
    n_galaxies: int = 0                     # zero-motion background galaxies (anchors, external to Gaia), uniform
    galaxy_pos_err_px: float = 0.1          # on the sky over the HST footprint; total per-axis position error
    hst_mag_range: "list | None" = None     # keep only HST-only stars with hst_mag in [lo, hi) (members and not)
    n_members: "int | None" = None          # labels='count': exactly this many members, drawn from the stars with a
                                            # measurable PM (Gaia, or HST-only spanning >= 1 yr), nested in n ...
    f_member: float = 1.0                   # ... plus round(n_members (1 - f) / f) non-members from all other stars
    sigma_bins: "tuple | None" = None       # true PM dispersion per radial bin (mas/yr; equal-number bins in member
                                            # radius); None = sigma_int everywhere
    fit_dispersion: bool = False            # run the internal-dispersion estimators (_dispersion_block)
    centre: "tuple | None" = None           # (ra, dec) deg for radii; None = the LVD centre, else the member median
    fixed: tuple = ()                       # fields apply_field_defaults must not overwrite (e.g. ('sigma_int',))
    rel_split: "tuple | None" = None        # relative mean motions of the members (mas/yr), all fitted jointly by
                                            # _relative_block: B - A for a random 50/50 split (mixed populations)
    rel_inout: "tuple | None" = None        # outer - inner half (split at the member median radius)
    rel_omega: float = 0.0                  # solid-body rotation (mas/yr/arcmin): + omega (-eta, xi)
    rel_kappa: float = 0.0                  # radial expansion (mas/yr/arcmin): + kappa (xi, eta)
    fit_relative: bool = False
    select_images: "str | None" = None      # image spec (as `images`) defining the star pool: only stars detected
                                            # in these images are kept, and labels='count' measurability (HST-only
                                            # epoch span) is judged on them; None = `images`.  Lets an all-epoch run
                                            # use exactly the stars of a single-epoch run
    count_pool: str = 'eligible'            # labels='count' non-members: 'eligible' (any star) or 'measurable'
                                            # (PM-measurable stars only, like the members)
    catalog_2p: str = 'nonmember'           # labels='catalog': Gaia 2p stars (absent from a Gaia-only pop fit) are
                                            # 'nonmember' or take the template's 'real' (v2 HST+Gaia) labels
    seed: int = 1

    def to_json(self):
        return asdict(self)


def paper_scenarios() -> list[Scenario]:
    """The scenario set for the paper's synthetic section (all Leo I geometry, all 56 v2 images)."""
    s = [
        Scenario('leo_real', labels='real'),
        Scenario('members_only', labels='all_members', keep='members', include_hst_only=False),
        Scenario('members_only_hst', labels='all_members', keep='members', include_hst_only=True),
        Scenario('hst_members', labels='hst_members', include_hst_only=True),
    ]
    for f in (0.25, 0.5, 0.75, 0.9):
        s.append(Scenario(f'fnm{int(round(f * 100)):02d}', labels='fraction', f_nonmem_gaia=f, include_hst_only=False))
    return s


def faint_scenarios() -> list[Scenario]:
    """And_VII-like: no Gaia-detected members; the members are the N brightest HST-only stars labelled members by
    the field's v2 pop fit (cross-matched with the initial alignment).  Every Gaia star is a non-member, so mu_pop
    is measurable only relative to the Gaia non-member frame; Gaia alone cannot measure it at all."""
    kw = dict(labels='real', hst_member_select='brightest', hst_nonmember_model='population')
    s = [Scenario(f'faint_b{n}', max_hst_members=n, **kw) for n in (100, 300, 1000)]
    s.append(Scenario('faint_b1000_dr4', max_hst_members=1000, gaia_pos_scale=0.72, gaia_pm_scale=0.37, **kw))
    return s


def galaxy_scenarios() -> list[Scenario]:
    """faint_b1000 plus N zero-motion background galaxies (0.1 px positions): external-to-Gaia frame information."""
    return [Scenario(f'faint_b1000_g{n}', labels='real', max_hst_members=1000, hst_member_select='brightest',
                     hst_nonmember_model='population', n_galaxies=n) for n in (10, 50, 100, 300)]


def member_sweep_scenarios() -> list[Scenario]:
    """Member fraction of the Gaia stars 1 .. 99 % (labels random, Gaia stars only), plus all-member (100 %)."""
    s = [Scenario(f'mf{p:02d}', labels='fraction', f_nonmem_gaia=1 - p / 100, include_hst_only=False)
         for p in (1, 10, 25, 50, 75, 90, 99)]
    s.append(Scenario('mf100', labels='all_members', keep='members', include_hst_only=False))
    return s


LEO_I_GAIA_POPFIT = ('~/data_bootes/bp3m/pop_fit_review/prod_r5/main/runs/leo_1/gal_fitting_results/leo_1/'
                     'membership.csv')


def catalog_scenarios() -> list[Scenario]:
    """Leo I with the production Gaia-only pop-fit membership (prod_r5, P_dwarf > 0.5): the most realistic member /
    reference split for an HST + Gaia analysis."""
    return [Scenario('leo_cat', labels='catalog', member_catalog=LEO_I_GAIA_POPFIT, include_hst_only=False),
            Scenario('leo_cat_hst', labels='catalog', member_catalog=LEO_I_GAIA_POPFIT, include_hst_only=True)]


def draco2_scenarios() -> list[Scenario]:
    """Draco II-like: few stars to align with, a handful of Gaia members (prod_r5 Gaia pop fit, P > 0.5), most
    members HST-only (v2 labels), every loaded xmatch source kept.  With / without Warfield's background galaxies
    (the real sources, EGSF positions) as zero-motion anchors, and with DR4-like Gaia errors.  HST-only non-members:
    halo-like, PM ~ N(0, 1 mas/yr), plx = plx_pop."""
    kw = dict(labels='catalog', hst_nonmember_model='population', hst_nonmember_pm_sd=1.0)
    dr4 = dict(gaia_pos_scale=0.72, gaia_pm_scale=0.37)
    return [Scenario('d2_gaia', **kw), Scenario('d2_warfield', use_template_galaxies=True, **kw),
            Scenario('d2_gaia_dr4', **kw, **dr4), Scenario('d2_warfield_dr4', use_template_galaxies=True, **kw, **dr4)]


def dispersion_scenarios() -> list[Scenario]:
    """Internal dynamics in the Leo I geometry: exactly N members (measurable PMs) at member fraction f.  The bulk
    motion is frame-limited and depends on f; the dispersion should depend on N only.  The injected dispersion is
    raised to 100 uas/yr (Leo I's own 7.6 uas/yr is far below the ~160 uas/yr per-star errors), i.e. a system
    ~10x closer at the same astrometric precision.  Plus a null test (sigma = 0) and radial-profile cases
    (3 equal-number bins, 140 / 100 / 60 uas/yr)."""
    kw = dict(labels='count', fit_dispersion=True, sigma_int=0.1, fixed=('sigma_int',))
    s = []
    for f, ns in ((0.1, (25, 50, 100, 200)), (0.5, (25, 50, 100, 200, 400, 800)),
                  (1.0, (25, 50, 100, 200, 400, 800, 1600))):
        for n in ns:
            s.append(Scenario(f'dsp_f{int(round(f * 100)):03d}_n{n:04d}', n_members=n, f_member=f, **kw))
    # null test: 0.1 uas/yr (the member prior N(mu_pop, sigma_int^2) needs sigma_int > 0; << 170 uas/yr errors)
    s.append(Scenario('dsp_null_f050_n0400', n_members=400, f_member=0.5, **{**kw, 'sigma_int': 1e-4}))
    prof = dict(kw, sigma_int=float(np.sqrt(np.mean(np.square((0.14, 0.10, 0.06))))), sigma_bins=(0.14, 0.10, 0.06))
    for f, n in ((0.25, 400), (0.5, 400), (1.0, 400), (1.0, 1600)):
        s.append(Scenario(f'dsp_prof_f{int(round(f * 100)):03d}_n{n:04d}', n_members=n, f_member=f, **prof))
    return s


def relative_scenarios() -> list[Scenario]:
    """Relative mean motions in the Leo I geometry (Leo I's own dispersion): exactly N members at member fraction
    f, with a random-split subpopulation offset, an inner/outer offset and a solid-body rotation, all fitted jointly
    (with an expansion term, truth 0).  Bulk motion is frame-limited; the relative motions are not."""
    kw = dict(labels='count', fit_relative=True, rel_split=(0.03, -0.02), rel_inout=(-0.02, 0.02),
              rel_omega=0.005, rel_kappa=0.0)
    s = []
    for f, ns in ((0.1, (50, 100, 200)), (0.5, (50, 100, 200, 400, 800)), (1.0, (50, 100, 200, 400, 800, 1600))):
        for n in ns:
            s.append(Scenario(f'rel_f{int(round(f * 100)):03d}_n{n:04d}', n_members=n, f_member=f, **kw))
    return s


LEO_I_FIRST_EPOCH = '2006-2006'          # Leo I's earliest HST epoch: 16 ACS/WFC images (F435W + F814W), 2006.1


def _single_epoch_grid(prefix: str, kw: dict, prof: "dict | None" = None, null: "dict | None" = None) -> list:
    """Single HST epoch (se_) vs every epoch (ae_) on IDENTICAL stars: the pool is the PM-measurable stars of the
    first epoch (Gaia 5p + 2p detected in it; one-epoch HST-only stars carry no PM), members and non-members both
    drawn from it."""
    s = []
    arms = (('se', dict(images=LEO_I_FIRST_EPOCH)), ('ae', dict(images=None, select_images=LEO_I_FIRST_EPOCH)))
    for arm, akw in arms:
        base = dict(kw, labels='count', count_pool='measurable', **akw)
        for f, ns in ((0.1, (25, 50)), (0.5, (50, 100, 200, 300)), (1.0, (50, 100, 200, 400, 600))):
            for n in ns:
                s.append(Scenario(f'{arm}_{prefix}_f{int(round(f * 100)):03d}_n{n:04d}', n_members=n, f_member=f,
                                  **base))
        if prof is not None:
            s.append(Scenario(f'{arm}_{prefix}_prof_f100_n0600', n_members=600, f_member=1.0, **dict(base, **prof)))
        if null is not None and arm == 'se':
            s.append(Scenario(f'{arm}_{prefix}_null_f050_n0300', n_members=300, f_member=0.5, **dict(base, **null)))
    return s


def single_epoch_scenarios() -> list[Scenario]:
    """One HST epoch (Leo I 2006 ACS/WFC) + Gaia vs Gaia alone vs every HST epoch.
      bulk: the real Leo I membership (prod_r5 Gaia pop fit for 5p stars, v2 labels for Gaia 2p and HST-only
            stars), first epoch only vs all epochs;
      dispersion / relative motions: the count grid of dispersion_scenarios / relative_scenarios on the stars of
            the first epoch (se_ = that epoch's images, ae_ = all images, same stars)."""
    cat = dict(labels='catalog', member_catalog=LEO_I_GAIA_POPFIT, catalog_2p='real')
    s = [Scenario('se_cat', images=LEO_I_FIRST_EPOCH, **cat), Scenario('ae_cat', **cat),
         Scenario('ae_cat_pool', select_images=LEO_I_FIRST_EPOCH, include_hst_only=False, **cat),
         Scenario('se_cat_pool', images=LEO_I_FIRST_EPOCH, include_hst_only=False, **cat)]
    dkw = dict(fit_dispersion=True, sigma_int=0.1, fixed=('sigma_int',))
    prof = dict(sigma_int=float(np.sqrt(np.mean(np.square((0.14, 0.10, 0.06))))), sigma_bins=(0.14, 0.10, 0.06))
    s += _single_epoch_grid('dsp', dkw, prof=prof, null=dict(sigma_int=1e-4))
    rkw = dict(fit_relative=True, rel_split=(0.03, -0.02), rel_inout=(-0.02, 0.02), rel_omega=0.005, rel_kappa=0.0)
    s += _single_epoch_grid('rel', rkw)
    return s


SCENARIO_SETS = {'single_epoch': single_epoch_scenarios, 'relative': relative_scenarios, 'dispersion': dispersion_scenarios, 'paper': paper_scenarios, 'catalog': catalog_scenarios, 'draco2': draco2_scenarios, 'galaxies': galaxy_scenarios, 'faint': faint_scenarios, 'member_sweep': member_sweep_scenarios}


def scenarios_from_run(run_dir: Path, skip_gaia_scaled: bool = True) -> list[Scenario]:
    """The scenarios of an earlier run, exactly as run (scenario.json holds every field after the field defaults)."""
    from dataclasses import fields as _fields
    ftype = {f.name: str(f.type) for f in _fields(Scenario)}
    out = []
    for sj in sorted(Path(run_dir).glob('*/scenario.json')):
        d = json.loads(sj.read_text())['scenario']
        d = {k: (tuple(v) if isinstance(v, list) and 'tuple' in ftype[k] else v) for k, v in d.items() if k in ftype}
        sc = Scenario(**d)
        if skip_gaia_scaled and (sc.gaia_pos_scale != 1.0 or sc.gaia_pm_scale != 1.0):
            print(f'  {sc.name}: Gaia error scaling (pre-DR4 forecast) -> skipped')
            continue
        out.append(sc)
    if not out:
        raise SystemExit(f'{run_dir}: no scenario.json')
    return out


def apply_field_defaults(scs: list[Scenario], tpl: dict) -> list[Scenario]:
    """Set every scenario's field-level settings from the template's production v2 pop-fit config (templates built
    before 2026-11-12 carry none and keep the Scenario defaults, i.e. the Leo I values)."""
    for sc in scs:
        for k, v in tpl.get('defaults', {}).items():
            if not k.startswith('_') and k not in sc.fixed:
                setattr(sc, k, tuple(v) if k == 'mu_pop' else v)
    return scs


def _select_images(tpl: dict, spec) -> list[str]:
    names = sorted(tpl['imgs'])
    if spec is None or spec == 'all':
        return names
    spec = str(spec)
    if Path(spec).exists():
        want = {ln.strip().split()[0] for ln in Path(spec).read_text().splitlines() if ln.strip() and not ln.startswith('#')}
        return [n for n in names if n in want or n[:-3] in want]
    if '/' in spec:
        inst, det = spec.upper().split('/')
        return [n for n in names if str(tpl['imgs'][n].get('instrument', '')).upper() == inst
                and str(tpl['imgs'][n].get('detector', '')).upper() == det]
    if '-' in spec:
        lo, hi = (float(x) for x in spec.split('-'))
        return [n for n in names if lo <= tpl['img_epoch'][n] <= hi + 0.999]
    raise ValueError(f'image spec {spec!r} not understood')


def _assign_labels(tpl: dict, sc: Scenario) -> np.ndarray:
    rng = np.random.default_rng([sc.seed, 7_19])
    h = tpl['hst_only']
    if sc.labels == 'real':
        return tpl['real_member'].copy()
    if sc.labels == 'all_members':
        return np.ones(len(h), bool)
    if sc.labels == 'hst_members':
        return h.copy()
    if sc.labels == 'catalog':
        # DR4 templates: the DR3 view of every row (same physical members in both releases; catalogue = DR3 ids)
        h_lab = np.asarray(tpl.get('hst_only_dr3', h), bool)
        ids = tpl['cat']['Gaia_id_dr3' if 'Gaia_id_dr3' in tpl['cat'] else 'Gaia_id'].to_numpy(np.int64)
        mc = pd.read_csv(Path(sc.member_catalog).expanduser(), usecols=['source_id', sc.member_p_col],
                         dtype={'source_id': np.int64})
        pm = dict(zip(mc['source_id'].to_numpy(np.int64), mc[sc.member_p_col].to_numpy(float)))
        P = np.array([pm.get(int(g), np.nan) for g in ids])
        lab = np.where(h_lab, tpl['real_member'], np.nan_to_num(P, nan=0.0) > sc.member_p_min)
        if sc.catalog_2p == 'real':
            two_p = (np.asarray(tpl['gaia2p_dr3'], bool) if 'gaia2p_dr3' in tpl
                     else ~h & ~np.isfinite(tpl['cat']['pmra'].to_numpy(float)))
            lab = np.where(two_p, tpl['real_member'], lab)
        elif sc.catalog_2p != 'nonmember':
            raise ValueError(f'catalog_2p {sc.catalog_2p!r}')
        return lab
    if sc.labels == 'count':
        return np.zeros(len(h), bool)                   # set in ScenarioModel (needs the image selection)
    if sc.labels == 'fraction':
        u = rng.random(len(h))
        return np.where(h, u >= sc.f_nonmem_hst, u >= sc.f_nonmem_gaia)
    raise ValueError(f'labels {sc.labels!r}')


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Scenario model: one pristine solver per scenario, realisations injected into it
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _count_selection(tpl: dict, sc: Scenario, names: list, eligible: np.ndarray):
    """labels='count': (member rows, non-member rows) of the template.  Members are the first n_members of a fixed
    random permutation of the PM-measurable eligible stars (nested in n, identical across f); non-members are drawn
    from every other eligible star."""
    ep = tpl['img_epoch']
    d = pd.concat([pd.DataFrame({'g': tpl['spi'][n]['Gaia_id'].to_numpy(np.int64), 'e': ep[n]}) for n in names])
    ag = d.groupby('g')['e'].agg(['min', 'max'])
    span = (ag['max'] - ag['min']).reindex(tpl['cat']['Gaia_id'].to_numpy(np.int64)).fillna(0.0).to_numpy(float)
    measurable = eligible & (~tpl['hst_only'] | (span >= 1.0))
    cand = np.where(measurable)[0]
    pool = {'eligible': eligible, 'measurable': measurable}[sc.count_pool]
    if sc.n_members > len(cand):
        raise ValueError(f'{sc.name}: n_members {sc.n_members} > {len(cand)} PM-measurable stars')
    m = np.random.default_rng([sc.seed, 43]).permutation(cand)[:sc.n_members]
    n_nm = int(round(sc.n_members * (1.0 - sc.f_member) / sc.f_member))
    rest = np.setdiff1d(np.where(pool)[0], m)
    if n_nm > len(rest):
        raise ValueError(f'{sc.name}: {n_nm} non-members needed, {len(rest)} stars available')
    nm = np.random.default_rng([sc.seed, 47, sc.n_members]).permutation(rest)[:n_nm]
    return np.sort(m), np.sort(nm)


def _make_galaxies(tpl: dict, spi: dict, names: list, n_gal: int, err_px: float, seed: int,
                   min_det: int = 2, near_px: float = 50.0):
    """n_gal background galaxies placed uniformly on the sky over the union HST footprint.

    Footprint per (sub-)image: a per-image affine map tangent plane -> detector (X, Y) fitted to that image's template
    detections, and "on the detector" = a template detection within near_px (handles chip gaps and edges).  Galaxies
    detected fewer than min_det times are redrawn.  Returns (catalogue rows, {image: detection rows})."""
    from scipy.spatial import cKDTree
    from bp3m.astro_utils import plane_project
    rng = np.random.default_rng([seed, 4242])
    cat = tpl['cat'].set_index('Gaia_id')
    ra_c = float(np.median(cat['ra'])); dec_c = float(np.median(cat['dec']))
    geo = {}
    for n in names:
        df = spi[n]
        meta = tpl['imgs'][n]
        ps = float(meta['orig_pixel_scale'])
        rr = cat.loc[df['Gaia_id'].to_numpy(np.int64), ['ra', 'dec']].to_numpy(float)
        xs, ys = plane_project(rr[:, 0], rr[:, 1], meta['ra0'], meta['dec0'], ps)
        A = np.column_stack([xs, ys, np.ones(len(xs))])
        coef, *_ = np.linalg.lstsq(A, df[['X', 'Y']].to_numpy(float), rcond=None)
        yo = df['Y_orig'].to_numpy(float) if 'Y_orig' in df else df['Y'].to_numpy(float)
        geo[n] = (meta, ps, coef, cKDTree(df[['X', 'Y']].to_numpy(float)), df['Y'].to_numpy(float) - yo)
    # sampling box: all template stars in tangent-plane arcsec around the field centre
    xs_all, ys_all = plane_project(cat['ra'].to_numpy(float), cat['dec'].to_numpy(float), ra_c, dec_c, 1000.0)
    lo = np.array([xs_all.min(), ys_all.min()]); hi = np.array([xs_all.max(), ys_all.max()])
    rows, dets = [], {n: [] for n in names}
    cosd = np.cos(np.radians(dec_c))
    n_try = 0
    while len(rows) < n_gal and n_try < 200 * n_gal:
        n_try += 1
        u = lo + (hi - lo) * rng.random(2)                  # arcsec offsets (east, north) from the centre
        ra = ra_c + u[0] / 3600.0 / cosd; dec = dec_c + u[1] / 3600.0
        hit = []
        for n, (meta, ps, coef, tree, dy) in geo.items():
            xs, ys = plane_project(np.array([ra]), np.array([dec]), meta['ra0'], meta['dec0'], ps)
            XY = np.array([xs[0], ys[0], 1.0]) @ coef
            d, k = tree.query(XY)
            if d <= near_px:
                hit.append((n, XY, float(dy[k])))
        if len(hit) < min_det:
            continue
        gid = -(9_000_000_000 + len(rows))
        rows.append(dict(Gaia_id=np.int64(gid), ra=ra, dec=dec, ra_error=1e6, dec_error=1e6,
                         Gaia_time=float(tpl.get('gaia_epoch', GAIA_EPOCH)),
                         gmag=23.0, ruwe=np.nan, pseudocolour=np.nan, pmra=np.nan, pmdec=np.nan, parallax=np.nan,
                         hst_mag=np.nan))
        for n, XY, dy in hit:
            dets[n].append(dict(Gaia_id=np.int64(gid), X=XY[0], Y=XY[1], X_orig=XY[0], Y_orig=XY[1] - dy,
                                x_hst_err=err_px, y_hst_err=err_px, xy_hst_corr=0.0, q_hst=1.0, mag=np.nan,
                                use_for_alignment=True, use_for_align_init_flag=True, use_for_fit=True,
                                det_quality_ok=True))
    if len(rows) < n_gal:
        raise RuntimeError(f'could place only {len(rows)}/{n_gal} galaxies with >= {min_det} detections')
    return pd.DataFrame(rows), {n: pd.DataFrame(v) for n, v in dets.items() if v}


class ScenarioModel:
    """Builds the BP3MSolver for one scenario and caches every realisation-independent quantity."""

    def __init__(self, tpl: dict, sc: Scenario, verbose: bool = True):
        from bp3m.solver import BP3MSolver, _make_image_prior
        from bp3m.gaia_model import current as _gm_current
        self.sc = sc
        cat0 = tpl['cat']
        member0 = _assign_labels(tpl, sc)
        keep = np.ones(len(cat0), bool)
        if not sc.include_hst_only:
            keep &= ~tpl['hst_only']
        if sc.keep == 'members':
            keep &= member0
        h0 = tpl['hst_only']
        tgal = tpl.get('galaxy_mask', np.zeros(len(h0), bool))
        member0 = member0 & ~tgal
        if not sc.use_template_galaxies:
            keep &= ~tgal
        if sc.drop_hst_nonmembers:
            keep &= ~(h0 & ~member0)
        if sc.hst_mag_range is not None:
            hm = tpl['cat']['hst_mag'].to_numpy(float) if 'hst_mag' in tpl['cat'] else np.full(len(h0), np.nan)
            lo, hi = sc.hst_mag_range
            keep &= ~h0 | ((hm >= lo) & (hm < hi))
        if sc.max_hst_members is not None:
            cand = np.where(keep & h0 & member0)[0]
            if len(cand) > sc.max_hst_members:
                if sc.hst_member_select == 'brightest':
                    hm = tpl['cat']['hst_mag'].to_numpy(float)[cand]
                    drop = cand[np.argsort(np.where(np.isfinite(hm), hm, np.inf), kind='stable')[sc.max_hst_members:]]
                else:
                    drop = np.random.default_rng([sc.seed, 31]).choice(cand, len(cand) - sc.max_hst_members,
                                                                       replace=False)
                keep[drop] = False
        names = _select_images(tpl, sc.images)
        pool_names = names if sc.select_images is None else _select_images(tpl, sc.select_images)
        # stars must be detected in a selected image (and in a pool image)
        for nn in ({tuple(names), tuple(pool_names)}):
            det_ids = set()
            for n in nn:
                det_ids.update(tpl['spi'][n]['Gaia_id'].to_numpy(np.int64).tolist())
            keep &= np.isin(cat0['Gaia_id'].to_numpy(np.int64), np.fromiter(det_ids, np.int64))
        if sc.labels == 'count':
            sel_m, sel_n = _count_selection(tpl, sc, pool_names, keep & ~tgal)
            member0 = np.zeros(len(cat0), bool)
            member0[sel_m] = True
            chosen = np.zeros(len(cat0), bool)
            chosen[sel_m] = chosen[sel_n] = True
            keep &= chosen
        cat = cat0[keep].reset_index(drop=True).copy()
        self.member = member0[keep]
        self.hst_only = tpl['hst_only'][keep]
        self.hst_only_truth = np.asarray(tpl.get('hst_only_dr3', tpl['hst_only']), bool)[keep]   # DR3 view (DR4 templates)
        self.tgal = (tgal[keep] if sc.use_template_galaxies else np.zeros(int(keep.sum()), bool))
        # Gaia error scaling (DR4-like forecasts)
        for c in ('ra_error', 'dec_error', 'parallax_error'):
            cat.loc[~self.hst_only, c] = cat.loc[~self.hst_only, c].astype(float) * sc.gaia_pos_scale
        for c in ('pmra_error', 'pmdec_error'):
            cat.loc[~self.hst_only, c] = cat.loc[~self.hst_only, c].astype(float) * sc.gaia_pm_scale
        ids = set(cat['Gaia_id'].to_numpy(np.int64).tolist())
        spi, imgs = {}, {}
        for n in names:
            df = tpl['spi'][n]
            df = df[df['Gaia_id'].isin(ids)].copy().reset_index(drop=True)
            if len(df) == 0:
                continue
            df['x_hst_err'] = np.sqrt(df['x_hst_err'].to_numpy(float) ** 2 + sc.pos_err_floor ** 2)
            df['y_hst_err'] = np.sqrt(df['y_hst_err'].to_numpy(float) ** 2 + sc.pos_err_floor ** 2)
            # synthetic data obey their error model: every detection is a good fit detection
            df['use_for_alignment'] = True
            df['use_for_fit'] = True
            df['q_hst'] = np.maximum(df['q_hst'].to_numpy(float), 1e-3)
            df['det_quality_ok'] = True
            spi[n] = df
            imgs[n] = copy.deepcopy(tpl['imgs'][n])
        self.galaxy = self.tgal.copy()
        if sc.n_galaxies:
            grows, gdets = _make_galaxies(tpl, spi, sorted(spi), sc.n_galaxies, sc.galaxy_pos_err_px, sc.seed)
            cat = pd.concat([cat, grows], ignore_index=True)
            self.member = np.concatenate([self.member, np.zeros(len(grows), bool)])
            self.hst_only = np.concatenate([self.hst_only, np.ones(len(grows), bool)])
            self.hst_only_truth = np.concatenate([self.hst_only_truth, np.ones(len(grows), bool)])
            self.galaxy = np.concatenate([self.galaxy, np.ones(len(grows), bool)])
            self.tgal = np.concatenate([self.tgal, np.zeros(len(grows), bool)])
            for n, gd in gdets.items():
                spi[n] = pd.concat([spi[n], gd], ignore_index=True)
            if verbose:
                nd = np.array([sum(int((gd['Gaia_id'] == g).sum()) for gd in gdets.values()) for g in grows['Gaia_id']])
                print(f"  [{sc.name}] {len(grows)} background galaxies (sigma_pos {sc.galaxy_pos_err_px} px, "
                      f"detections per galaxy median {np.median(nd):.0f}, min {nd.min()})")
        self.image_names = sorted(spi)
        sid = {int(g): i for i, g in enumerate(cat['Gaia_id'].to_numpy(np.int64))}
        if verbose and self.tgal.any():
            print(f"  [{sc.name}] {int(self.tgal.sum())} real template galaxies as zero-motion anchors")
        if verbose:
            print(f"  [{sc.name}] building solver: {len(self.image_names)} images, {len(cat)} stars "
                  f"({int(self.member.sum())} members: {int((self.member & ~self.hst_only).sum())} Gaia + "
                  f"{int((self.member & self.hst_only).sum())} HST-only; non-members "
                  f"{int((~self.member & ~self.hst_only).sum())} Gaia + {int((~self.member & self.hst_only).sum())} HST-only)")
        self.gaia_env = _gaia_env(tpl)                     # the solver reads the Gaia release / model from the environment
        os.environ.update(self.gaia_env)
        self.gaia_epoch = float(tpl.get('gaia_epoch', GAIA_EPOCH))
        self.solver = BP3MSolver(imgs, spi, cat, sid, self.image_names, None, poly_order=sc.poly_order,
                                 prior_sigma_rot_deg=sc.prior_sigma_rot_deg, prior_sigma_scale=sc.prior_sigma_scale,
                                 prior_sigma_skew=sc.prior_sigma_skew, prior_sigma_pointing=sc.prior_sigma_pointing,
                                 fit_chip_offset=sc.fit_chip_offset, prior_sigma_chip_px=sc.prior_sigma_chip_px)
        S = self.solver
        # Gaia field modes (DR4 d4k): v_meas = v_true + M + W z + e, z ~ N(0, I) shared, e ~ N(0, C_survey) (C_survey already
        # holds the remainder R); the solver fits z with its own modes (production behaviour)
        self.n_gz = int(getattr(S, 'n_gz', 0))
        if (self.n_gz > 0) != (tpl.get('gaia_release', 'dr3') == 'dr4'):
            raise RuntimeError(f'synthetic_pop: field modes K={self.n_gz} for a {tpl.get("gaia_release", "dr3")} template')
        if getattr(S, 'n_ed', 0) or getattr(S, 'n_em', 0):
            raise RuntimeError('synthetic_pop: epoch-distortion / Euclid modes are not supported')
        if self.n_gz:
            gid = cat['Gaia_id'].to_numpy(np.int64)
            self.gz_M, self.gz_W, _ = S.gaia_modes.align(gid, np.asarray(S.full_gaia_astrometry, bool) & ~self.hst_only)
        self.gaia_model = str(getattr(_gm_current(), 'name', _gm_current()))
        self.cat = cat
        self.n_stars = S.n_stars
        self.nr = S.N_R
        self.n_r = self.nr * len(self.image_names)
        self.full = np.asarray(S.full_gaia_astrometry, bool) & ~self.hst_only
        self.gaia2p = ~self.full & ~self.hst_only
        self.member_sidx = np.where(self.member)[0]
        self.anchor_sidx = np.where(self.galaxy)[0] if self.galaxy.any() else None
        self.member_gaia5p = np.where(self.member & self.full)[0]
        # Gaia covariance actually assumed by the solver (after the error-model inflation)
        C = S.C_survey.copy()
        self.L5 = np.zeros_like(C)
        if self.full.any():
            self.L5[self.full] = np.linalg.cholesky(C[self.full])
        self.L2 = np.zeros((self.n_stars, 2, 2))
        if self.gaia2p.any():
            self.L2[self.gaia2p] = np.linalg.cholesky(C[self.gaia2p][:, :2, :2])
        self.C_survey = C
        # per-image pristine geometry + priors
        self.geo = {}
        cos_dec0 = []
        for j, img in enumerate(self.image_names):
            d = S._img_data.get(img)
            if d is None:
                continue
            meta = S.images[img]
            Lh = np.linalg.cholesky(d['C_hst'] + 1e-14 * np.eye(2))
            r_prior, Cpi = d['r_prior'], d['C_r_prior_inv']
            C_abcd = np.linalg.inv(Cpi[:4, :4])
            self.geo[img] = dict(j=j, sidx=d['sidx'].copy(), xys=d['xys'].copy(), JU=d['JU'].copy(),
                                 T=d['X_mat'][:, :, 4:6].copy(), chip_hi=(None if d.get('chip_hi') is None
                                                                          else np.asarray(d['chip_hi'], float)),
                                 L_hst=Lh, ra0=float(meta['ra0']), dec0=float(meta['dec0']),
                                 r_prior=r_prior.copy(), L_abcd=np.linalg.cholesky(0.5 * (C_abcd + C_abcd.T)),
                                 sigma_chip=(float(Cpi[-1, -1]) ** -0.5 if sc.fit_chip_offset else 0.0),
                                 epoch=float(tpl['img_epoch'][img]))
            cos_dec0.append(np.cos(np.radians(meta['dec0'])))
        self.R0 = {k: v.copy() for k, v in S.R.items()}
        self.r_prior_all = np.concatenate([S._img_data[i]['r_prior'] if S._img_data.get(i) is not None
                                           else np.zeros(self.nr) for i in self.image_names])
        self.field = tpl['field_kinematics']
        self.field_gauss = sc.field_pm_mean is not None
        if self.field_gauss:
            self.field_pm_mean = np.asarray(sc.field_pm_mean, float)
            self.field_pm_L = np.linalg.cholesky(np.asarray(sc.field_pm_cov, float))
        self.n_det = {img: len(g['sidx']) for img, g in self.geo.items()}
        # radii from the system centre and the per-star true dispersion (radial bins for sigma_bins)
        if sc.centre is not None:
            ra_c, dec_c = sc.centre
        elif tpl.get('defaults', {}).get('_lvd', {}).get('ra0') is not None:
            ra_c, dec_c = tpl['defaults']['_lvd']['ra0'], tpl['defaults']['_lvd']['dec0']
        else:
            ra_c, dec_c = float(np.median(cat['ra'][self.member])), float(np.median(cat['dec'][self.member]))
        self.radius = 60.0 * np.hypot((cat['ra'].to_numpy(float) - ra_c) * np.cos(np.radians(dec_c)),
                                      cat['dec'].to_numpy(float) - dec_c)            # arcmin
        self.n_bins = 1 if sc.sigma_bins is None else len(sc.sigma_bins)
        self.bin = -np.ones(self.n_stars, int)
        rm = self.radius[self.member]
        self.bin_edges = np.quantile(rm, np.linspace(0, 1, self.n_bins + 1)) if len(rm) else np.zeros(2)
        self.bin[self.member] = np.clip(np.searchsorted(self.bin_edges, rm, side='right') - 1, 0, self.n_bins - 1)
        self.sigma_true = np.zeros(self.n_stars)
        self.sigma_true[self.member] = (sc.sigma_int if sc.sigma_bins is None
                                        else np.asarray(sc.sigma_bins, float)[self.bin[self.member]])
        # relative-motion design: PM_i = X_i theta, theta = (mu_a, mu_d, split_a, split_d, inout_a, inout_d, omega,
        # kappa); xi/eta in arcmin about the centre; split / inout indicators are -1/2 or +1/2
        xi = 60.0 * (cat['ra'].to_numpy(float) - ra_c) * np.cos(np.radians(dec_c))
        eta = 60.0 * (cat['dec'].to_numpy(float) - dec_c)
        sp_ = np.zeros(self.n_stars)
        io_ = np.zeros(self.n_stars)
        if self.member.any():
            sp_[self.member] = np.where(np.random.default_rng([sc.seed, 53]).random(int(self.member.sum())) < 0.5,
                                        -0.5, 0.5)
            io_[self.member] = np.where(rm > np.median(rm), 0.5, -0.5)
        X = np.zeros((self.n_stars, 2, 8))
        X[:, 0, 0] = X[:, 1, 1] = 1.0
        X[:, 0, 2] = X[:, 1, 3] = sp_
        X[:, 0, 4] = X[:, 1, 5] = io_
        X[:, 0, 6], X[:, 1, 6] = -eta, xi
        X[:, 0, 7], X[:, 1, 7] = xi, eta
        self.X_rel = X
        self.theta_rel = np.array([0.0, 0.0, *(sc.rel_split or (0.0, 0.0)), *(sc.rel_inout or (0.0, 0.0)),
                                   sc.rel_omega, sc.rel_kappa])

    # ── summary for metadata ────────────────────────────────────────────────────────────────────────────────────
    def describe(self) -> dict:
        ep = sorted({round(g['epoch'], 1) for g in self.geo.values()})
        return dict(scenario=self.sc.to_json(), n_images=len(self.image_names), epochs=ep,
                    n_stars=int(self.n_stars), n_r=int(self.n_r), gaia_model=self.gaia_model,
                    gaia_release=self.gaia_env['BP3M_GAIA_RELEASE'], gaia_epoch=self.gaia_epoch, n_gaia_field_modes=self.n_gz,
                    n_members=int(self.member.sum()), n_members_gaia5p=int((self.member & self.full).sum()),
                    n_members_gaia2p=int((self.member & self.gaia2p).sum()),
                    n_members_hst_only=int((self.member & self.hst_only).sum()),
                    n_nonmem_gaia5p=int((~self.member & self.full).sum()),
                    n_nonmem_gaia2p=int((~self.member & self.gaia2p).sum()),
                    n_nonmem_hst_only=int((~self.member & self.hst_only).sum()),
                    n_detections=int(sum(self.n_det.values())), n_galaxies=int(self.galaxy.sum()),
                    radius_arcmin=[float(x) for x in np.percentile(self.radius[self.member], [0, 50, 100])]
                    if self.member.any() else None, bin_edges_arcmin=[float(x) for x in self.bin_edges],
                    field_model=('gauss' if self.field_gauss else
                                 {k: v for k, v in self.field.items() if k not in ('pmra', 'pmdec', 'plx')}))

    # ── realisation ─────────────────────────────────────────────────────────────────────────────────────────────
    def realize(self, rng: np.random.Generator) -> dict:
        sc, n = self.sc, self.n_stars
        v_true = np.zeros((n, N_V))
        m = self.member
        nm = ~m
        v_true[m, 2:4] = np.asarray(sc.mu_pop, float) + self.sigma_true[m][:, None] * rng.standard_normal((int(m.sum()), 2))
        if self.theta_rel[2:].any():
            v_true[m, 2:4] += np.einsum('nij,j->ni', self.X_rel[m], self.theta_rel)
        v_true[m, 4] = sc.plx_pop + sc.sigma_plx * rng.standard_normal(int(m.sum()))
        k = int(nm.sum())
        if self.field_gauss:
            v_true[nm, 2:4] = self.field_pm_mean + rng.standard_normal((k, 2)) @ self.field_pm_L.T
            plx = sc.field_plx_mean + sc.field_plx_sd * rng.standard_normal(k)
            while (bad := plx < 0.01).any():                # truncated: field stars have positive parallax
                plx[bad] = sc.field_plx_mean + sc.field_plx_sd * rng.standard_normal(int(bad.sum()))
            v_true[nm, 4] = plx
        else:                                               # resample the empirical field sample
            ii = rng.integers(0, self.field['n'], k)
            v_true[nm, 2] = self.field['pmra'][ii]
            v_true[nm, 3] = self.field['pmdec'][ii]
            v_true[nm, 4] = self.field['plx'][ii]
        if sc.hst_nonmember_model == 'population':
            sel = nm & self.hst_only_truth & ~self.galaxy
            k2 = int(sel.sum())
            v_true[sel, 2:4] = np.asarray(sc.hst_nonmember_pm, float) + sc.hst_nonmember_pm_sd * rng.standard_normal((k2, 2))
            v_true[sel, 4] = sc.plx_pop + sc.sigma_plx * rng.standard_normal(k2)
        elif sc.hst_nonmember_model != 'field':
            raise ValueError(f'hst_nonmember_model {sc.hst_nonmember_model!r}')
        if sc.hst_nonmember_plx_scale != 1.0:
            v_true[nm & self.hst_only_truth & ~self.galaxy, 4] *= sc.hst_nonmember_plx_scale
        v_true[self.galaxy, 2:5] = 0.0                      # background galaxies: no motion, no parallax
        # Gaia measurement noise: catalogue = truth + e; catalogue positions are the template's, so the true
        # position offset from the catalogue is -e_pos (the solver's v[0:2] convention)
        gaia_obs = np.zeros((n, N_V))
        e = np.zeros((n, N_V))
        if self.full.any():
            e[self.full] = np.einsum('nij,nj->ni', self.L5[self.full], rng.standard_normal((int(self.full.sum()), 5)))
        if self.gaia2p.any():
            e[self.gaia2p, :2] = np.einsum('nij,nj->ni', self.L2[self.gaia2p],
                                           rng.standard_normal((int(self.gaia2p.sum()), 2)))
        v_true[:, 0:2] = -e[:, 0:2]
        gaia_obs[self.full, 2:5] = v_true[self.full, 2:5] + e[self.full, 2:5]
        # true alignment
        r_true = np.zeros(self.n_r)
        det = {}
        for img, g in self.geo.items():
            j, nr = g['j'], self.nr
            rj = np.zeros(nr)
            rj[:4] = g['r_prior'][:4] + g['L_abcd'] @ rng.standard_normal(4)
            cosd = np.cos(np.radians(g['dec0']))
            rj[4] = sc.sigma_pointing_true * rng.standard_normal() / cosd     # raw-RA mas (solver convention)
            rj[5] = sc.sigma_pointing_true * rng.standard_normal()
            if sc.fit_chip_offset:
                rj[nr - 2:] = g['sigma_chip'] * rng.standard_normal(2)
            r_true[j * nr:(j + 1) * nr] = rj
            # observation model  X(xc) r = xys + JU v + eps  ->  xc = M^-1 (xys + JU v - T d0 - chip) + delta
            sidx = g['sidx']
            p = g['xys'] + np.einsum('nik,nk->ni', g['JU'], v_true[sidx])
            q = p - np.einsum('nik,k->ni', g['T'], rj[4:6])
            if sc.fit_chip_offset and g['chip_hi'] is not None:
                q = q - g['chip_hi'][:, None] * rj[nr - 2:][None, :]
            M = np.array([[rj[0], rj[1]], [rj[2], rj[3]]])
            xc = np.linalg.solve(M, q.T).T
            xc = xc + np.einsum('nij,nj->ni', g['L_hst'], rng.standard_normal((len(sidx), 2)))
            det[img] = xc
        z_true = None
        if self.n_gz:                                       # shared Gaia field term (drawn last: DR3 streams unchanged)
            z_true = rng.standard_normal(self.n_gz)
            gaia_obs[self.full, 2:5] += self.gz_M[self.full] + np.einsum('nik,k->ni', self.gz_W[self.full], z_true)
        return dict(v_true=v_true, gaia_obs=gaia_obs, r_true=r_true, det=det, z_true=z_true)

    # ── inject a realisation into the solver (also a full reset of every piece of mutable geometry) ───────────────
    def inject(self, R: dict, use_hst: bool = True):
        from bp3m.astro_utils import build_X_matrices
        S, sc = self.solver, self.sc
        S.v_survey[:] = 0.0
        S.v_survey[self.full, 2:5] = R['gaia_obs'][self.full, 2:5]
        if self.n_gz:                                       # the solver works with v_s - M; its z term starts at zero
            S.v_survey[self.full, 2:5] -= self.gz_M[self.full]
            S.gaia_bz = -np.einsum('nik,ni->k', S.gaia_Kz, S.v_survey)
            S.gaia_z = np.zeros(self.n_gz)
        S.C_survey_inv_dot_v = np.einsum('nij,nj->ni', S.C_survey_inv, S.v_survey)
        for img, g in self.geo.items():
            d = S._img_data[img]
            xc = R['det'][img]
            T = g['T']
            X = build_X_matrices(xc[:, 0], xc[:, 1], T[:, 0, 0], T[:, 0, 1], T[:, 1, 0], T[:, 1, 1],
                                 poly_order=sc.poly_order)
            if sc.fit_chip_offset:
                X = S._append_chip_cols(X, g['chip_hi'])
            d['X_c'], d['Y_c'], d['X_mat'] = xc[:, 0].copy(), xc[:, 1].copy(), X
            d['xys'], d['JU'] = g['xys'].copy(), g['JU'].copy()
            on = np.full(len(g['sidx']), bool(use_hst))
            if use_hst and not sc.hst_only_fit:
                d['use_for_fit'] = on & ~self.hst_only[g['sidx']]
            else:
                d['use_for_fit'] = on.copy()
            d['use_for_astrom'] = on.copy()
            meta = S.images[img]
            meta['ra0_current'], meta['dec0_current'] = g['ra0'], g['dec0']
            meta['ra0_final'], meta['dec0_final'] = g['ra0'], g['dec0']
        S.R = {k: v.copy() for k, v in self.R0.items()}

    def pointing_estimate(self, r: np.ndarray) -> np.ndarray:
        """(n_img, 2) total pointing estimate (raw-RA mas, Dec mas) = accumulated tangent-point moves + residual r."""
        out = np.zeros((len(self.image_names), 2))
        for img, g in self.geo.items():
            meta = self.solver.images[img]
            j = g['j']
            out[j, 0] = (g['ra0'] - meta['ra0_current']) * 3.6e6 + r[j * self.nr + 4]
            out[j, 1] = (g['dec0'] - meta['dec0_current']) * 3.6e6 + r[j * self.nr + 5]
        return out


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Estimators
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _solve_loop(model: ScenarioModel, member_sidx, mu0, mu_prior, r0, fix_r: bool, max_iter: int = 8,
                tol_mu: float = 1e-8, tol_pt: float = 1e-5):
    """Iterate the production Newton step (_joint_solve_pop) exactly as pop-fit Phase 2 does (solve -> update R ->
    update geometry), with frozen membership.  Returns (r, mu, C_shared, C_vT, a, K_img, n_iter)."""
    from bp3m.pipeline.run_pop_fit import _joint_solve_pop
    sc, S = model.sc, model.solver
    C_pop_prior_inv = np.eye(2) / sc.mu_prior_sigma ** 2
    anc = model.anchor_sidx
    qkw = {} if anc is None else dict(qso_sidx=anc, qso_pmra=np.zeros(len(anc)), qso_pmdec=np.zeros(len(anc)))
    r, mu = r0.copy(), np.asarray(mu0, float).copy()
    out = None
    for it in range(1, max_iter + 1):
        r_new, mu_new, C_shared, C_vT, a, _, K_img = _joint_solve_pop(
            S, model.image_names, np.asarray(member_sidx, int), mu, sc.sigma_int, sc.plx_pop, sc.sigma_plx,
            C_pop_prior_inv, np.asarray(mu_prior, float), r, fix_r=fix_r, **qkw)
        dmu = float(np.max(np.abs(mu_new - mu)))
        dpt = 0.0 if fix_r else float(np.max(np.abs(np.concatenate([r_new[j * model.nr + 4:j * model.nr + 6]
                                                                     for j in range(len(model.image_names))]))))
        r, mu = r_new, mu_new
        if not fix_r:
            S._update_R(r)
            S._update_geometry(r, a)    # folds the pointing into the tangent point and zeroes r[4:6] IN PLACE
        # r returned AFTER the geometry update, so pointing_estimate() = tangent-point moves + (zero) residual
        out = (r.copy(), mu.copy(), C_shared, C_vT, a, K_img, it)
        if dmu < tol_mu and dpt < tol_pt:
            break
    return out


def _wmean(y: np.ndarray, C: np.ndarray, extra: float):
    """Weighted mean of (N, 2) values with (N, 2, 2) covariances (+ extra^2 I), stars independent."""
    W = np.linalg.inv(C + extra ** 2 * np.eye(2))
    Ft = W.sum(axis=0)
    Cm = np.linalg.inv(Ft)
    return Cm @ np.einsum('nij,nj->i', W, y), Cm


def _cov_sqrt(C: np.ndarray, rtol: float = 1e-12) -> np.ndarray:
    """L with C = L L^T for a PSD covariance in MIXED units (dimensionless A-D terms ~1e-12, pointing in mas up to
    ~1e7 mas^2): eigen-decompose the correlation matrix, so the rank cut is scale-free.  (A cut on the raw
    eigenvalues, used until 2026-11-12, dropped every rotation/scale mode whenever one image's pointing was
    prior-dominated.)"""
    d = np.sqrt(np.clip(np.diag(C), 0.0, None))
    ok = d > 0
    L = np.zeros((len(d), 0))
    if ok.any():
        Rm = C[np.ix_(ok, ok)] / np.outer(d[ok], d[ok])
        w, V = np.linalg.eigh(0.5 * (Rm + Rm.T))
        keep = w > w.max() * rtol
        L = np.zeros((len(d), int(keep.sum())))
        L[ok] = d[ok, None] * V[:, keep] * np.sqrt(w[keep])
    return L


def _shared_K(model: "ScenarioModel", K_img: dict, ids: np.ndarray, n_s: int) -> np.ndarray:
    """(n, 5, n_s) coupling of the stars ids to the shared vector s = [alignment r (n_r), Gaia field modes z (n_gz)]:
    per-image K blocks summed over a star's detections, plus the solver's K_z for Gaia sources (same sign convention:
    a_i(s) = a_i + C_vT,i K_i (s - s0))."""
    S, nr = model.solver, model.nr
    if n_s != model.n_r + model.n_gz:
        raise ValueError(f'shared covariance size {n_s} != n_r {model.n_r} + n_gz {model.n_gz}')
    pos = -np.ones(model.n_stars, int)
    pos[ids] = np.arange(len(ids))
    K_all = np.zeros((len(ids), N_V, n_s))
    for img, g in model.geo.items():
        K = K_img.get(img)
        if K is None:
            continue
        d = S._img_data[img]
        pp = pos[g['sidx']]
        sel = (d['use_for_fit'] | d['use_for_astrom']) & (pp >= 0)
        if sel.any():
            j = g['j']
            np.add.at(K_all[:, :, j * nr:(j + 1) * nr], pp[sel], K[sel])
    if model.n_gz:
        K_all[:, :, model.n_r:] = S.gaia_Kz[ids]
    return K_all


def _shared_cov(model: "ScenarioModel", C_shared: np.ndarray) -> np.ndarray:
    """Covariance of s = [r, z] after a free-r solve: C_shared (z marginalised, legacy layout [r, mu]) without modes; with modes
    the full solve covariance the production solver keeps on solver._gaia_last (layout [r, mu, z])."""
    n_r = model.n_r
    if not model.n_gz:
        return C_shared[:n_r, :n_r]
    last = model.solver._gaia_last
    if last['fix_r'] or last['C'].shape[0] != n_r + 2 + model.n_gz:
        raise RuntimeError('field-mode covariance of the last solve is not a free-r [r, mu, z] solve')
    idx = np.r_[0:n_r, n_r + 2:n_r + 2 + model.n_gz]
    return last['C'][np.ix_(idx, idx)]


def _two_step(model: "ScenarioModel", C_vT: np.ndarray, K_img: dict, a: np.ndarray, C_r: np.ndarray,
              usable: np.ndarray, sigma_int: float, chunk: int = 2000) -> dict:
    """Two-step estimates of mu_pop from the prior-free posteriors (all stars align, members included; no population
    prior), accumulated over chunks of stars so that
    N_members x n_r never has to be held at once (And_VII: 31k members x 1068 alignment parameters).

    G_i = d(a_i)/dr = C_vT,i K_i (bp3m compute_analytic_posteriors); with C_r = L L^T and H_i = G_i L (PM rows):
      cond : weights (C_vT,i + s^2)^-1                    stars independent, alignment ignored
      marg : weights (C_vT,i + H_i H_i^T + s^2)^-1         stars independent, own alignment error (usual practice)
      gls  : full covariance blockdiag(C_vT,i + s^2) + H H^T, by Woodbury (exact cross-star correlations)"""
    L = _cov_sqrt(C_r)                                                    # (n_s, m), C_r = L L^T
    m_ = L.shape[1]
    s2 = sigma_int ** 2 * np.eye(2)
    acc = dict(Fc=np.zeros((2, 2)), bc=np.zeros(2), Fm=np.zeros((2, 2)), bm=np.zeros(2), Fd=np.zeros((2, 2)),
               by=np.zeros(2), P=np.zeros((2, m_)), Mw=np.eye(m_), q=np.zeros(m_))
    for c0 in range(0, len(usable), chunk):
        ids = usable[c0:c0 + chunk]
        K_all = _shared_K(model, K_img, ids, C_r.shape[0])
        H = np.einsum('nik,nkr,rl->nil', C_vT[ids][:, 2:4, :], K_all, L, optimize=True)   # (n, 2, m)
        del K_all
        y = a[ids, 2:4]
        Cc = C_vT[ids][:, 2:4, 2:4]
        Wc = np.linalg.inv(Cc + s2)
        Wm = np.linalg.inv(Cc + np.einsum('nik,njk->nij', H, H) + s2)
        acc['Fc'] += Wc.sum(0); acc['bc'] += np.einsum('nij,nj->i', Wc, y)
        acc['Fm'] += Wm.sum(0); acc['bm'] += np.einsum('nij,nj->i', Wm, y)
        DH = np.einsum('nij,njk->nik', Wc, H)                            # Wc = D^-1 with D = C_vT + s^2
        Dy = np.einsum('nij,nj->ni', Wc, y)
        acc['Fd'] += Wc.sum(0); acc['by'] += Dy.sum(0); acc['P'] += DH.sum(0)
        acc['Mw'] += np.einsum('nik,nil->kl', H, DH); acc['q'] += np.einsum('nik,ni->k', H, Dy)
    out = {}
    for key, F, b in (('cond', acc['Fc'], acc['bc']), ('marg', acc['Fm'], acc['bm'])):
        C = np.linalg.inv(F)
        out[key] = (C @ b, C)
    F = acc['Fd'] - acc['P'] @ np.linalg.solve(acc['Mw'], acc['P'].T)
    b = acc['by'] - acc['P'] @ np.linalg.solve(acc['Mw'], acc['q'])
    C = np.linalg.inv(F)
    out['gls'] = (C @ b, C)
    return out


# ── internal dynamics: dispersion from the prior-free per-star PMs ───────────────────────────────────────────────────

def _member_H(model: "ScenarioModel", C_vT: np.ndarray, K_img: dict, C_r: np.ndarray, ids: np.ndarray,
              tol: float = 1e-6) -> np.ndarray:
    """H (n, 2, k) with Cov(PM_i, PM_j) from the alignment = H_i H_j^T (H_i = G_i L, G_i = C_vT,i K_i, C_r = L L^T),
    compressed by an SVD of the stacked (2n, n_r) matrix: modes with singular value < tol mas/yr are dropped."""
    L = _cov_sqrt(C_r)                                                    # (n_s, m), C_r = L L^T
    K_all = _shared_K(model, K_img, ids, C_r.shape[0])
    H = np.einsum('nik,nkr,rl->nil', C_vT[ids][:, 2:4, :], K_all, L, optimize=True)
    del K_all
    U, s, _ = np.linalg.svd(H.reshape(2 * len(ids), -1), full_matrices=False)
    k = int((s > tol).sum())
    return (U[:, :k] * s[:k]).reshape(len(ids), 2, k)


def _reml_nll(sig: np.ndarray, y: np.ndarray, C: np.ndarray, H, b_idx: np.ndarray) -> float:
    """REML negative log-likelihood (common mean mu marginalised with a flat prior) of member PMs y (n, 2):
         y_i = mu + e_i,  Cov = blockdiag(C_i + sig_{b(i)}^2 I) + H H^T   (H None: stars independent)
    via Woodbury on the k alignment modes."""
    s2 = np.asarray(sig, float)[b_idx] ** 2
    D = C + s2[:, None, None] * np.eye(2)
    det = D[:, 0, 0] * D[:, 1, 1] - D[:, 0, 1] * D[:, 1, 0]
    W = np.empty_like(D)
    W[:, 0, 0], W[:, 1, 1] = D[:, 1, 1] / det, D[:, 0, 0] / det
    W[:, 0, 1], W[:, 1, 0] = -D[:, 0, 1] / det, -D[:, 1, 0] / det
    Wy = np.einsum('nij,nj->ni', W, y)
    F, b, quad, ld = W.sum(0), Wy.sum(0), float(np.sum(y * Wy)), float(np.sum(np.log(det)))
    if H is not None and H.shape[2]:
        from scipy.linalg import cho_factor, cho_solve
        n, _, k = H.shape
        WH = np.einsum('nij,njk->nik', W, H)
        M = np.eye(k) + H.reshape(2 * n, k).T @ WH.reshape(2 * n, k)
        cf = cho_factor(M)
        ld += 2.0 * float(np.sum(np.log(np.diag(cf[0]))))
        P = WH.sum(0)
        q = np.einsum('nik,ni->k', H, Wy)
        F = F - P @ cho_solve(cf, P.T)
        b = b - P @ cho_solve(cf, q)
        quad -= float(q @ cho_solve(cf, q))
    sF, ldF = np.linalg.slogdet(F)
    quad -= float(b @ np.linalg.solve(F, b))
    return 0.5 * (ld + ldF + quad)


def _fit_dispersion(y, C, H, b_idx, n_bins, s_max: float = 0.5) -> dict:
    """ML (REML) dispersion: one common sigma (estimate, curvature error, 68 % profile interval, detection TS vs
    sigma = 0) and, for n_bins > 1, a sigma per radial bin (estimates, curvature errors, TS vs one common sigma)."""
    from scipy.optimize import minimize_scalar, brentq, minimize
    one = np.zeros(len(y), int)
    f1 = lambda s: _reml_nll(np.array([s]), y, C, H, one)
    r = minimize_scalar(f1, bounds=(0.0, s_max), method='bounded', options=dict(xatol=1e-6))
    s_hat, n_hat = float(r.x), float(r.fun)
    n0 = f1(0.0)
    if n0 < n_hat:
        s_hat, n_hat = 0.0, n0
    out = dict(s=s_hat, ts=max(2.0 * (n0 - n_hat), 0.0))
    h = max(1e-3, 0.02 * s_hat)
    if s_hat > 2 * h:
        curv = (f1(s_hat + h) - 2 * n_hat + f1(s_hat - h)) / h ** 2
        out['e'] = float(curv ** -0.5) if curv > 0 else np.nan
    else:
        out['e'] = np.nan
    g = lambda s: f1(s) - n_hat - 0.5
    out['lo'] = float(brentq(g, 0.0, s_hat, xtol=1e-6)) if (s_hat > 0 and g(0.0) > 0) else 0.0
    out['hi'] = float(brentq(g, s_hat, s_max, xtol=1e-6)) if g(s_max) > 0 else np.nan
    if n_bins > 1:
        fk = lambda s: _reml_nll(s, y, C, H, b_idx)
        rk = minimize(fk, np.full(n_bins, max(s_hat, 0.01)), method='L-BFGS-B', bounds=[(0.0, s_max)] * n_bins,
                      options=dict(ftol=1e-12, gtol=1e-8))
        sk = rk.x
        out['ts_prof'] = max(2.0 * (n_hat - float(rk.fun)), 0.0)
        hk = np.maximum(1e-3, 0.02 * sk)
        Hs = np.zeros((n_bins, n_bins))
        f0 = float(rk.fun)
        for a in range(n_bins):
            for c in range(a, n_bins):
                ea, ec = np.eye(n_bins)[a] * hk[a], np.eye(n_bins)[c] * hk[c]
                if a == c:
                    Hs[a, a] = (fk(sk + ea) - 2 * f0 + fk(np.maximum(sk - ea, 0.0))) / hk[a] ** 2
                else:
                    Hs[a, c] = Hs[c, a] = (fk(sk + ea + ec) - fk(sk + ea - ec) - fk(sk - ea + ec)
                                           + fk(sk - ea - ec)) / (4 * hk[a] * hk[c])
        try:
            ek = np.sqrt(np.diag(np.linalg.inv(Hs)))
        except np.linalg.LinAlgError:
            ek = np.full(n_bins, np.nan)
        for kk in range(n_bins):
            out[f'b{kk}_s'], out[f'b{kk}_e'] = float(sk[kk]), float(ek[kk])
    return out


def _dispersion_block(model: "ScenarioModel", C_vT, K_img, a, C_r, usable, R=None) -> dict:
    """Dispersion of the members from their prior-free PMs (alignment from ALL stars, members included; no population prior), with
    three treatments of the shared alignment error:
      cond : stars independent, alignment ignored (C_vT only; production _posthoc_sigma_int)
      marg : stars independent, each star's own alignment variance added (C_vT + H_i H_i^T)
      gls  : full covariance with the cross-star alignment correlations (C_vT + H H^T)
    plus 'gaia': the same fit to the Gaia 5p members' Gaia PMs alone (independent stars)."""
    t0 = time.time()
    ids = np.asarray(usable, int)
    y = a[ids, 2:4]
    C = C_vT[ids][:, 2:4, 2:4]
    H = _member_H(model, C_vT, K_img, C_r, ids)
    b_idx = model.bin[ids]
    row = dict(disp_n=int(len(ids)), disp_k_modes=int(H.shape[2]),
               disp_med_err=float(np.median(np.sqrt(0.5 * (C[:, 0, 0] + C[:, 1, 1])))),
               disp_med_align=float(np.median(np.sqrt(0.5 * np.einsum('nik,nik->n', H, H)))),
               true_sigma=float(model.sc.sigma_int))
    for kk in range(model.n_bins):
        row[f'true_b{kk}'] = float(model.sigma_true[ids][b_idx == kk][0]) if (b_idx == kk).any() else np.nan
        row[f'n_b{kk}'] = int((b_idx == kk).sum())
    for mode, Cm, Hm in (('cond', C, None), ('marg', C + np.einsum('nik,njk->nij', H, H), None), ('gls', C, H)):
        r = _fit_dispersion(y, Cm, Hm, b_idx, model.n_bins)
        row.update({f'disp_{mode}_{k}': v for k, v in r.items()})
    g = model.member_gaia5p
    if R is not None and len(g) >= 5:
        Cg = model.C_survey[g][:, 2:4, 2:4]
        r = _fit_dispersion(R['gaia_obs'][g, 2:4], Cg, None, model.bin[g], model.n_bins)
        row.update({f'disp_gaia_{k}': v for k, v in r.items()})
        row['disp_gaia_n'] = int(len(g))
        row['disp_gaia_med_err'] = float(np.median(np.sqrt(0.5 * (Cg[:, 0, 0] + Cg[:, 1, 1]))))
    row['disp_seconds'] = time.time() - t0
    return row


REL_PARS = ('mu_ra', 'mu_dec', 'split_ra', 'split_dec', 'inout_ra', 'inout_dec', 'omega', 'kappa')


def _gls_linear(y, X, D, H):
    """GLS of y_i = X_i theta + e_i with Cov = blockdiag(D_i) + H H^T (Woodbury; H None = independent stars)."""
    W = np.linalg.inv(D)
    XtW = np.einsum('nji,njk->nik', X, W)                                   # (n, p, 2)
    F = np.einsum('nik,nkj->ij', XtW, X)
    b = np.einsum('nik,nk->i', XtW, y)
    if H is not None and H.shape[2]:
        from scipy.linalg import cho_factor, cho_solve
        n, _, k = H.shape
        WH = np.einsum('nij,njk->nik', W, H)
        cf = cho_factor(np.eye(k) + H.reshape(2 * n, k).T @ WH.reshape(2 * n, k))
        P = np.einsum('nji,njk->ik', X, WH)                                  # X^T W H  (p, k)
        q = np.einsum('nik,ni->k', WH, y)                                    # H^T W y
        F = F - P @ cho_solve(cf, P.T)
        b = b - P @ cho_solve(cf, q)
    C = np.linalg.inv(F)
    return C @ b, C


def _relative_block(model: "ScenarioModel", C_vT, K_img, a, C_r, usable, R) -> dict:
    """Joint linear fit of the members' mean-motion field (REL_PARS) from the prior-free PMs (all stars align), sigma_int at its
    true value, with the three alignment treatments of _dispersion_block, plus Gaia alone (members' Gaia PMs)."""
    ids = np.asarray(usable, int)
    s2 = model.sigma_true[ids] ** 2
    y, X = a[ids, 2:4], model.X_rel[ids]
    C = C_vT[ids][:, 2:4, 2:4] + s2[:, None, None] * np.eye(2)
    H = _member_H(model, C_vT, K_img, C_r, ids)
    row = {f'true_{p}': float(v) for p, v in zip(REL_PARS, model.theta_rel)}
    row['true_mu_ra'], row['true_mu_dec'] = model.sc.mu_pop
    fits = {'cond': _gls_linear(y, X, C, None), 'marg': _gls_linear(y, X, C + np.einsum('nik,njk->nij', H, H), None),
            'gls': _gls_linear(y, X, C, H)}
    g = model.member_gaia5p
    if len(g) > len(REL_PARS):
        Cg = model.C_survey[g][:, 2:4, 2:4] + (model.sigma_true[g] ** 2)[:, None, None] * np.eye(2)
        fits['gaia'] = _gls_linear(R['gaia_obs'][g, 2:4], model.X_rel[g], Cg, None)
    for mode, (th, Ct) in fits.items():
        e = np.sqrt(np.diag(Ct))
        for k, p in enumerate(REL_PARS):
            row[f'rel_{mode}_{p}'], row[f'rel_{mode}_{p}_sig'] = float(th[k]), float(e[k])
    return row


def _pack(mu, C):
    s = np.sqrt(np.diag(C))
    return dict(mu_ra=float(mu[0]), mu_dec=float(mu[1]), sig_ra=float(s[0]), sig_dec=float(s[1]),
                corr=float(C[0, 1] / (s[0] * s[1])))


def run_realization(model: ScenarioModel, k: int, base_seed: int) -> dict:
    """Draw realisation k and apply every estimator to it."""
    sc = model.sc
    rng = np.random.default_rng([base_seed, sc.seed, k])
    t0 = time.time()
    R = model.realize(rng)
    row = dict(real=k, scenario=sc.name, true_mu_ra=sc.mu_pop[0], true_mu_dec=sc.mu_pop[1])
    nr, n_img = model.nr, len(model.image_names)
    mem, m5 = model.member_sidx, model.member_gaia5p

    # Gaia-only weighted mean; the mu_pop prior centre of every bp3m solve
    prior_draw = np.asarray(sc.mu_pop, float) + sc.mu_prior_sigma * rng.standard_normal(2)   # drawn unconditionally
    g_mu = None
    if len(m5) >= 1:
        g_mu, g_C = _wmean(R['gaia_obs'][m5, 2:4], model.C_survey[m5][:, 2:4, 2:4], sc.sigma_int)
        row.update({f'gaia_wmean_{k_}': v for k_, v in _pack(g_mu, g_C).items()})
    if sc.mu_prior_centre == 'truth_draw':
        mu_prior = prior_draw
    elif sc.mu_prior_centre == 'data':
        mu_prior = g_mu.copy() if g_mu is not None else np.zeros(2)
    else:
        raise ValueError(f'mu_prior_centre {sc.mu_prior_centre!r}')
    mu0 = mu_prior.copy()

    # oracle: r fixed at the truth
    model.inject(R)
    o = _solve_loop(model, mem, mu0, mu_prior, R['r_true'], fix_r=True)
    row.update({f'oracle_{k_}': v for k_, v in _pack(o[1], o[2][:2, :2]).items()})

    # joint pop fit (production estimator), starting from the header prior r
    model.inject(R)
    jr, jmu, jC, jCvT, ja, jK, jit = _solve_loop(model, mem, mu0, mu_prior, model.r_prior_all.copy(), fix_r=False)
    Cmu = jC[model.n_r:model.n_r + 2, model.n_r:model.n_r + 2]
    row.update({f'joint_{k_}': v for k_, v in _pack(jmu, Cmu).items()})
    row['joint_n_iter'] = jit
    # same estimate, quoted as if the alignment were exact: conditional covariance = inverse of the precision block
    dsc = np.sqrt(np.diag(jC))
    Pjj = np.linalg.inv(jC / np.outer(dsc, dsc)) / np.outer(dsc, dsc)
    row.update({f'joint_cond_{k_}': v for k_, v in
                _pack(jmu, np.linalg.inv(Pjj[model.n_r:model.n_r + 2, model.n_r:model.n_r + 2])).items()})
    # pointing errors and the alignment drift rate (the degeneracy direction)
    pe = model.pointing_estimate(jr)
    dt = np.array([g['epoch'] - model.gaia_epoch for g in sorted(model.geo.values(), key=lambda g: g['j'])])
    cosd = np.array([np.cos(np.radians(g['dec0'])) for g in sorted(model.geo.values(), key=lambda g: g['j'])])
    err = np.zeros((n_img, 2))
    for img, g in model.geo.items():
        j = g['j']
        err[j] = (pe[j] - R['r_true'][j * nr + 4:j * nr + 6]) * np.array([cosd[j], 1.0])
    rate = err / dt[:, None]
    w = np.array([model.n_det[i] for i in model.image_names], float)
    row['drift_ra'] = float(np.average(rate[:, 0], weights=w))
    row['drift_dec'] = float(np.average(rate[:, 1], weights=w))
    row['pointing_err_rms'] = float(np.sqrt(np.mean(err ** 2)))
    # posterior correlation of mu with the per-image pointing (how strongly the solve couples them)
    sd = np.sqrt(np.diag(jC))
    cr = jC[model.n_r, :model.n_r] / (sd[model.n_r] * sd[:model.n_r])
    row['corr_mu_pointing_med'] = float(np.median(np.abs(cr[4::nr])))

    # Gaia-only with the same estimator (every HST detection off; Gaia + member priors only)
    if len(m5) >= 1:
        model.inject(R, use_hst=False)
        q = _solve_loop(model, m5, mu0, mu_prior, model.r_prior_all.copy(), fix_r=True)
        row.update({f'gaia_pop_{k_}': v for k_, v in _pack(q[1], q[2][:2, :2]).items()})

    # two-step: alignment from ALL stars (members included) without the population prior, then averages of the member PMs
    model.inject(R)
    nr_, _, nC, nCvT, na, nK, _ = _solve_loop(model, np.zeros(0, int), mu0, mu_prior, model.r_prior_all.copy(),
                                              fix_r=False)
    C_r = _shared_cov(model, nC)                         # [r, z] (z only with Gaia field modes)
    # members whose PM is measured at all (diffuse-prior HST-only stars with one epoch carry no PM information)
    sig_free = np.sqrt(nCvT[mem, 2, 2])
    usable = mem[sig_free < 10.0]
    if len(usable) >= 1:
        ts = _two_step(model, nCvT, nK, na, C_r, usable, sc.sigma_int)
        for key in ('cond', 'marg', 'gls'):
            row.update({f'naive_{key}_{k_}': v for k_, v in _pack(*ts[key]).items()})
        row['naive_n_used'] = int(len(usable))
        # per-star PM precision (prior-free HST+Gaia; alignment-conditional) vs the members' Gaia PMs
        e_free = np.sqrt(0.5 * (nCvT[usable, 2, 2] + nCvT[usable, 3, 3]))
        u5 = model.full[usable]
        row['naive_n_5p'], row['naive_n_2p'] = int(u5.sum()), int(model.gaia2p[usable].sum())
        row['naive_n_hst'] = int(model.hst_only[usable].sum())
        row['pm_med_err_all'] = float(np.median(e_free))
        row['pm_med_err_5p'] = float(np.median(e_free[u5])) if u5.any() else np.nan
        row['pm_med_err_2p'] = (float(np.median(e_free[model.gaia2p[usable]])) if model.gaia2p[usable].any()
                                else np.nan)
        if len(m5):
            Cg5 = model.C_survey[m5][:, 2:4, 2:4]
            row['pm_med_err_gaia5p'] = float(np.median(np.sqrt(0.5 * (Cg5[:, 0, 0] + Cg5[:, 1, 1]))))
        if sc.fit_dispersion:
            row.update(_dispersion_block(model, nCvT, nK, na, C_r, usable, R))
        if sc.fit_relative:
            row.update(_relative_block(model, nCvT, nK, na, C_r, usable, R))
    row['seconds'] = time.time() - t0
    return row


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# Driver
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════

_WORKER_MODEL: "ScenarioModel | None" = None


def _worker(args):
    k, base_seed = args
    try:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=int(os.environ.get('SYNPOP_THREADS', '2'))):
            return run_realization(_WORKER_MODEL, k, base_seed)
    except Exception as exc:          # never lose a whole scenario to one realisation; recorded and reported
        import traceback
        return dict(real=k, scenario=_WORKER_MODEL.sc.name, error=f'{type(exc).__name__}: {exc}',
                    traceback=traceback.format_exc())


def run_scenarios(field_name: str, run_name: str, scenarios: list[Scenario], n_real: int, n_proc: int = 4,
                  base_seed: int = 20261112, out_root: Path = DEFAULT_OUT_ROOT, overwrite: bool = False) -> Path:
    import multiprocessing as mp
    global _WORKER_MODEL
    os.environ.setdefault('TQDM_DISABLE', '1')
    tpl = load_template(field_name, out_root)
    run_dir = Path(out_root) / field_name / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    for sc in scenarios:
        sdir = run_dir / sc.name
        res = sdir / 'realizations.csv'
        if res.exists() and not overwrite:
            print(f'  [{sc.name}] exists ({res}); skipping (--overwrite to redo)')
            continue
        sdir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        model = ScenarioModel(tpl, sc)
        desc = model.describe()
        (sdir / 'scenario.json').write_text(json.dumps(desc, indent=1))
        _WORKER_MODEL = model
        jobs = [(k, base_seed) for k in range(n_real)]
        rows = []
        ctx = mp.get_context('fork')
        done = 0
        with ctx.Pool(processes=max(1, n_proc)) as pool:
            for row in pool.imap_unordered(_worker, jobs):
                rows.append(row)
                done += 1
                if done % max(1, n_real // 10) == 0 or done == n_real:
                    n_err = sum('error' in r for r in rows)
                    print(f'    {time.strftime("%H:%M:%S")} [{sc.name}] {done}/{n_real} realisations '
                          f'({n_err} failed, {time.time() - t0:.0f} s)', flush=True)
        df = pd.DataFrame(rows).sort_values('real')
        df.to_csv(res, index=False)
        errs = df[df['error'].notna()] if 'error' in df else df.iloc[:0]
        if len(errs):
            print(f'  [{sc.name}] {len(errs)} realisations FAILED; first: {errs.iloc[0]["error"]}')
            print(errs.iloc[0]['traceback'])
        summ = summarize_scenario(df)
        summ.to_csv(sdir / 'summary.csv', index=False)
        print(f'  [{sc.name}] done in {time.time() - t0:.0f} s; {desc["n_members"]} members')
        print(summ.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    return run_dir


def summarize_scenario(df: pd.DataFrame) -> pd.DataFrame:
    """Per estimator and axis: MC rms error, median quoted sigma, their ratio, pull mean and sigma, mean 2-D chi2."""
    if 'error' in df:
        df = df[df['error'].isna()]
    out = []
    for e in ESTIMATORS:
        if f'{e}_mu_ra' not in df:
            continue
        d = df[np.isfinite(df[f'{e}_mu_ra'])]
        if len(d) == 0:
            continue
        rec = dict(estimator=e, n=len(d))
        dra = d[f'{e}_mu_ra'] - d['true_mu_ra']
        dde = d[f'{e}_mu_dec'] - d['true_mu_dec']
        sra, sde, rho = d[f'{e}_sig_ra'], d[f'{e}_sig_dec'], d[f'{e}_corr']
        for ax, dd, ss in (('ra', dra, sra), ('dec', dde, sde)):
            p = dd / ss
            rec[f'bias_{ax}'] = float(dd.mean())
            rec[f'rms_{ax}'] = float(np.sqrt(np.mean(dd ** 2)))
            rec[f'sig_{ax}'] = float(np.median(ss))
            rec[f'rms_over_sig_{ax}'] = rec[f'rms_{ax}'] / rec[f'sig_{ax}']
            rec[f'pull_mu_{ax}'] = float(p.mean())
            rec[f'pull_sd_{ax}'] = float(p.std(ddof=1)) if len(p) > 1 else np.nan
        det = (sra * sde) ** 2 * (1 - rho ** 2)
        chi2 = (dra ** 2 * sde ** 2 - 2 * rho * sra * sde * dra * dde + dde ** 2 * sra ** 2) / det
        rec['chi2_mean'] = float(chi2.mean())
        out.append(rec)
    return pd.DataFrame(out)


def summarize_run(field_name: str, run_name: str, out_root: Path = DEFAULT_OUT_ROOT) -> pd.DataFrame:
    run_dir = Path(out_root) / field_name / run_name
    rows = []
    for sdir in sorted(p for p in run_dir.iterdir() if (p / 'realizations.csv').exists()):
        df = pd.read_csv(sdir / 'realizations.csv')
        s = summarize_scenario(df)
        desc = json.loads((sdir / 'scenario.json').read_text())
        s.insert(0, 'scenario', sdir.name)
        for k in ('n_members', 'n_members_gaia5p', 'n_members_hst_only', 'n_nonmem_gaia5p', 'n_images'):
            s[k] = desc.get(k)
        rows.append(s)
    allr = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    allr.to_csv(run_dir / 'summary_all.csv', index=False)
    return allr


# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════

def main(argv=None):
    ap = argparse.ArgumentParser(prog='bp3m-synthetic-pop', description=__doc__.split('\n\n')[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('template', help='load the real field once and pickle the synthetic template')
    a.add_argument('--field', default='Leo_I')
    a.add_argument('--data_root', default=str(DEFAULT_DATA_ROOT))
    a.add_argument('--out_root', default=str(DEFAULT_OUT_ROOT))
    a.add_argument('--hst_max_per_image', type=int, default=1000)
    a.add_argument('--member_table', default=None)
    a.add_argument('--force', action='store_true')
    a.add_argument('--member_seed', default='auto',
                   help="seed CSV whose rows bypass the loader's HST-only cuts (production --use_member_seed); "
                        "'auto' = <field>/member_seed_v2.csv when present, 'none' = no seed")
    a.add_argument('--galaxy_seed', default=None, help='CSV (source_index) of real background galaxies')
    a.add_argument('--position_overrides', default=None, help='production --position_overrides parquet')
    a.add_argument('--field_r_min_deg', type=float, default=0.25,
                   help='field-star sample: Gaia stars farther than this from the system centre')
    b = sub.add_parser('run', help='run Monte-Carlo realisations of one or more scenarios')
    b.add_argument('--field', default='Leo_I')
    b.add_argument('--out_root', default=str(DEFAULT_OUT_ROOT))
    b.add_argument('--run', required=True, help='run name (sub-directory)')
    b.add_argument('--scenarios', default='paper', help='scenario set name, or comma list of names within the paper set')
    b.add_argument('--n_real', type=int, default=100)
    b.add_argument('--n_proc', type=int, default=4)
    b.add_argument('--threads', type=int, default=2, help='BLAS threads per worker')
    b.add_argument('--seed', type=int, default=20261112)
    b.add_argument('--overwrite', action='store_true')
    b.add_argument('--from_run', default=None,
                   help='FIELD/RUN of an earlier run: replicate its scenarios exactly (each scenario.json, field defaults '
                        'included; seeds default); scenarios with Gaia error scaling (pre-DR4 forecasts) are skipped')
    b.add_argument('--override', action='append', default=[],
                   help='scenario field override applied to every scenario, KEY=VALUE (JSON value), repeatable; '
                        'e.g. --override pos_err_floor=0.02 --override images=\'"2011-2011"\'')
    a4 = sub.add_parser('template_dr4', help='DR4 twin of a DR3 template (Gaia-side swap onto the d4k DR4 copy)')
    a4.add_argument('--field', default='Leo_I')
    a4.add_argument('--data_root', default=str(DEFAULT_DATA_ROOT))
    a4.add_argument('--out_root', default=str(DEFAULT_OUT_ROOT))
    a4.add_argument('--match_radius_arcsec', type=float, default=0.5)
    a4.add_argument('--force', action='store_true')
    dd = sub.add_parser('defaults', help="recompute a template's LVD / run_config scenario defaults in place")
    dd.add_argument('--field', default='Leo_I')
    dd.add_argument('--out_root', default=str(DEFAULT_OUT_ROOT))
    c = sub.add_parser('summarize', help='collect summary.csv of every scenario of a run')
    c.add_argument('--field', default='Leo_I')
    c.add_argument('--out_root', default=str(DEFAULT_OUT_ROOT))
    c.add_argument('--run', required=True)
    args = ap.parse_args(argv)
    if args.cmd == 'template':
        seed = args.member_seed
        if seed == 'auto':
            cand = Path(args.data_root) / args.field / 'member_seed_v2.csv'
            seed = cand if cand.exists() else None
        build_template(args.field, Path(args.data_root), Path(args.out_root), args.hst_max_per_image,
                       args.member_table, args.force, field_r_min_deg=args.field_r_min_deg,
                       member_seed=seed, galaxy_seed=args.galaxy_seed, position_overrides=args.position_overrides)
    elif args.cmd == 'template_dr4':
        build_template_dr4(args.field, Path(args.data_root), Path(args.out_root), args.match_radius_arcsec, args.force)
    elif args.cmd == 'run' and args.from_run:
        scs = scenarios_from_run(Path(args.out_root) / args.from_run)
        os.environ['SYNPOP_THREADS'] = str(args.threads)
        run_scenarios(args.field, args.run, scs, args.n_real, args.n_proc, args.seed, Path(args.out_root),
                      args.overwrite)
        print(summarize_run(args.field, args.run, Path(args.out_root)).to_string(index=False,
                                                                                  float_format=lambda x: f'{x:.4f}'))
    elif args.cmd == 'run':
        if args.scenarios in SCENARIO_SETS:
            scs = SCENARIO_SETS[args.scenarios]()
        else:
            want = [s.strip() for s in args.scenarios.split(',')]
            pool = {s.name: s for f in SCENARIO_SETS.values() for s in f()}
            missing = [w for w in want if w not in pool]
            if missing:
                raise SystemExit(f'unknown scenarios {missing}; known: {sorted(pool)}')
            scs = [pool[w] for w in want]
        scs = apply_field_defaults(scs, load_template(args.field, Path(args.out_root)))
        for ov in args.override:
            key, val = ov.split('=', 1)
            for s in scs:
                if not hasattr(s, key):
                    raise SystemExit(f'--override: Scenario has no field {key!r}')
                setattr(s, key, json.loads(val))
        os.environ['SYNPOP_THREADS'] = str(args.threads)
        run_scenarios(args.field, args.run, scs, args.n_real, args.n_proc, args.seed, Path(args.out_root),
                      args.overwrite)
        print(summarize_run(args.field, args.run, Path(args.out_root)).to_string(index=False,
                                                                                  float_format=lambda x: f'{x:.4f}'))
    elif args.cmd == 'defaults':
        print(json.dumps(refresh_template_defaults(args.field, Path(args.out_root)), indent=1, default=str))
    elif args.cmd == 'summarize':
        print(summarize_run(args.field, args.run, Path(args.out_root)).to_string(index=False,
                                                                                  float_format=lambda x: f'{x:.4f}'))


if __name__ == '__main__':
    main()
