"""GD-1 joint solve -> per-strip PM catalogues in the strips_v3ps1 convention (11-02; user: "produce PM catalogues per tile that the
selection can consume ... so the spur/stream selection can be rerun on the joint PMs").

For every 1-deg strip (strip_<floor(phi1)>) whose phi1 range lies in the tile's CORE [CORE_LO, CORE_HI) the strips_v3ps1 rows are kept
(photometry, colours, LS / SDSS / PS1 / Gaia cross-matches, coverage columns unchanged) and the astrometric columns are replaced by the
joint solution of the matched joint-solve star (each star is output by exactly one tile: the one whose core holds its strip):
  pmra, pmdec, pm_cxx / pm_cyy / pm_cxy (total = conditional + frame part incl. the Gaia field modes), t_ref = 2016.0, ra / dec (2016.0),
  pos_cxx, cov_x0x0 / y0y0 / x0y0, cov_x0mux / x0muy / y0mux / y0muy (2016.0), span, chi2, dof, pm_src = 'joint_<ARM>'
  + new: plx, plx_var, pmra_plx_cov, pmdec_plx_cov (the PM is MARGINAL over parallax with prior N(0, 1 mas^2) for non-Gaia stars;
    a PM conditional on an assumed parallax w0 is pm + C_pm,plx / C_plx (w0 - plx), cov C_pm - C_pm,plx C_plx,pm / C_plx),
    pm_cxx_cond / pm_cyy_cond (no frame part), j_gaia_prior (calibrator: the PM COMBINES Gaia and ground), j_active, j_n_used,
    j_mid, j_tag, j_arm, j_match (2 = same seed, 1 = position at the seed epoch < 0.3", 0 = unmatched -> astrometric columns NaN).
Old v3ps1 PM columns are kept as v3_pmra, v3_pmdec, v3_pm_cxx, v3_pm_cyy, v3_pm_cxy for comparison.
Matching: v3ps1 seed (ra_seed, dec_seed) to the joint seed within 0.02" (same master), else the joint 2016 position propagated to the
v3ps1 seed epoch within 0.3".  Output full/strips_joint_<ARM>/strip_<+NNN>.parquet (+ export_<TAG>.json).
Usage: joint_export.py <TAG> <ARM> [OUTNAME]   (default OUTNAME strips_joint_r3)"""
import sys, json, time, numpy as np, pandas as pd
from pathlib import Path
from scipy.spatial import cKDTree

from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR
TAG, ARM = sys.argv[1], sys.argv[2]; OUTN = sys.argv[3] if len(sys.argv) > 3 else 'strips_joint_r3'
D = G / 'joint' / TAG; OUT = G / 'full' / OUTN; OUT.mkdir(parents=True, exist_ok=True)
MAS = 3.6e6
log = lambda *a: print(time.strftime('%F %T'), *a, flush=True)
unit = lambda ra, dec: np.c_[np.cos(np.radians(dec)) * np.cos(np.radians(ra)), np.cos(np.radians(dec)) * np.sin(np.radians(ra)), np.sin(np.radians(dec))]
chord = lambda arcsec: 2 * np.sin(np.radians(arcsec / 3600) / 2)
ASTRO = ['pmra', 'pmdec', 'pm_cxx', 'pm_cyy', 'pm_cxy']


def main():
    pj = json.loads((D / 'prep.json').read_text()); lo, hi = pj['core']
    S = pd.read_parquet(D / 'stars.parquet', columns=['mid', 'ra_seed', 'dec_seed', 't_seed', 'core', 'phi1'])
    X = pd.read_parquet(D / ARM / 'stars.parquet')
    if not (X.mid.to_numpy() == S.mid.to_numpy()).all(): raise SystemExit('stars / arm row order differ')
    run = json.loads((D / ARM / 'run.json').read_text())
    strips = [p for p in range(int(np.floor(lo)), int(np.ceil(hi))) if lo <= p and p + 1 <= hi]
    tj = cKDTree(unit(S.ra_seed.to_numpy(), S.dec_seed.to_numpy()))
    rec = []
    for p in strips:
        f = G / f'full/strips_v3ps1/strip_{p:+04d}.parquet'
        if not f.exists():          # 11-10: a core strip beyond the processed footprint (no v3ps1 strip) is skipped only if the tile has no star there
            n_in = int(((S.phi1 >= p) & (S.phi1 < p + 1)).sum())
            if n_in: raise SystemExit(f'{f.name} missing but {n_in} tile stars lie in [{p}, {p + 1})')
            rec.append(dict(strip=p, skipped='no v3ps1 strip, no tile stars')); log(rec[-1]); continue
        V = pd.read_parquet(f)
        d1, j1 = tj.query(unit(V.ra_seed.to_numpy(), V.dec_seed.to_numpy()), distance_upper_bound=chord(0.02))
        jm = np.where(np.isfinite(d1), j1, -1); how = np.where(jm >= 0, 2, 0)
        # unmatched: joint 2016 position propagated to the v3ps1 seed epoch
        miss = np.where(jm < 0)[0]
        if len(miss):
            ok = np.isfinite(X.pmra.to_numpy()); cosd = np.cos(np.radians(X.dec2016.to_numpy()))
            tt = V.t_seed.to_numpy()[miss]
            d2, j2 = tj.query(unit(V.ra_seed.to_numpy()[miss], V.dec_seed.to_numpy()[miss]), k=4, distance_upper_bound=chord(2.0))
            for k in range(4):
                jj = np.clip(j2[:, k], 0, len(X) - 1); free = (jm[miss] < 0) & np.isfinite(d2[:, k])
                dt = tt - 2016.0; pmx = np.where(ok[jj], X.pmra.to_numpy()[jj], 0.0); pmy = np.where(ok[jj], X.pmdec.to_numpy()[jj], 0.0)
                ra_t = X.ra2016.to_numpy()[jj] + pmx * dt / MAS / cosd[jj]; de_t = X.dec2016.to_numpy()[jj] + pmy * dt / MAS
                sep = np.hypot((ra_t - V.ra_seed.to_numpy()[miss]) * np.cos(np.radians(de_t)), de_t - V.dec_seed.to_numpy()[miss]) * 3600
                hit = free & (sep < 0.3); jm[miss[hit]] = jj[hit]; how[miss[hit]] = 1
        dup = pd.Series(jm[jm >= 0]).duplicated(keep=False).to_numpy()
        if dup.any():                                             # one joint star claimed by two v3ps1 rows: drop both matches
            bad = np.unique(jm[jm >= 0][dup]); kill = np.isin(jm, bad); jm[kill] = -1; how[kill] = 0
        m = jm >= 0; j = np.clip(jm, 0, None)
        out = V.copy()
        for c in ASTRO:
            out[f'v3_{c}'] = V[c]
        g = lambda c: np.where(m, X[c].to_numpy()[j], np.nan)
        out['pmra'], out['pmdec'] = g('pmra'), g('pmdec')
        out['pm_cxx'], out['pm_cyy'], out['pm_cxy'] = g('pm_cxx'), g('pm_cyy'), g('pm_cxy')
        out['t_ref'] = np.where(m, 2016.0, np.nan); out['ra'], out['dec'] = g('ra2016'), g('dec2016')
        out['pos_cxx'] = g('pos_cxx'); out['cov_x0x0'], out['cov_y0y0'], out['cov_x0y0'] = g('pos_cxx'), g('pos_cyy'), g('pos_cxy')
        for c in ('cov_x0mux', 'cov_x0muy', 'cov_y0mux', 'cov_y0muy'):
            out[c] = g(c)
        out['span'], out['chi2'], out['dof'] = g('span'), g('chi2'), g('dof')
        out['pm_src'] = np.where(m & np.isfinite(out.pmra), f'joint_{ARM}', 'none')
        out['plx'], out['plx_var'], out['pmra_plx_cov'], out['pmdec_plx_cov'] = g('plx'), g('plx_var'), g('pmra_plx_cov'), g('pmdec_plx_cov')
        out['pm_cxx_cond'], out['pm_cyy_cond'] = g('pm_cxx_cond'), g('pm_cyy_cond')
        out['j_gaia_prior'] = np.where(m, X.gaia_prior.to_numpy()[j], False); out['j_active'] = np.where(m, X.active.to_numpy()[j], False)
        out['j_n_used'] = np.where(m, X.n_used.to_numpy()[j], 0); out['j_mid'] = np.where(m, X.mid.to_numpy()[j], -1)
        out['j_tag'] = TAG; out['j_arm'] = ARM; out['j_match'] = how
        tmp = OUT / f'.strip_{p:+04d}.parquet.tmp'; out.to_parquet(tmp, index=False); tmp.replace(OUT / f'strip_{p:+04d}.parquet')
        r = dict(strip=p, n=len(V), matched_seed=int((how == 2).sum()), matched_pos=int((how == 1).sum()), unmatched=int((how == 0).sum()),
                 with_pm_v3=int(np.isfinite(V.pmra).sum()), with_pm_joint=int(np.isfinite(out.pmra).sum()))
        rec.append(r); log(r)
    json.dump(dict(tag=TAG, arm=ARM, core=[lo, hi], strips=rec, run=dict(code=run.get('code'), gaia_r3=run.get('gaia_r3') is not None),
                   created=time.strftime('%F %T')), open(OUT / f'export_{TAG}_{ARM}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
