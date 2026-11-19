"""GD-1 MegaCam release catalogue (10-29; user: every source we detect and measure, astrometry + photometry in ONE catalogue, with
the likely members flagged and the provenance of each PM (telescopes, MegaCam eras), to share with a collaborator whose stream
finder models complicated selection effects).
Input: full/strips_v2p/ (build_full_v2.py with GD1_SDIR=strips_v2p: the v2 recipe + provenance columns + per-CCD photometric
calibration (photcal_frames.py; 10-29 fallback-zero-point fix); diff_v2p.py reports every change against strips_v2),
full/select_final_v2p/pm_rows.parquet (production selection rerun on v2p),
full/frames_v2.csv.  Streams one strip at a time (41.8M rows; never the whole table in memory).
Output release/<TAG>/: gd1_megacam_<TAG>.parquet (one row per source, unified schema), members_<TAG>.csv (on-stream members),
exposures_<TAG>.csv (every MegaCam exposure: epoch, band, pointing, airmass -> the coverage of each era), summary_<TAG>.json,
COLUMNS_<TAG>.md (column dictionary).  Usage: make_release.py [TAG]   (default r1)"""
import sys, json, glob, time, numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from gd1_common import to_gd1, RCOEF
RCOEF_R = RCOEF['r']
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; F = G / 'full'; TAG = sys.argv[1] if len(sys.argv) > 1 else 'r1'
SRC = F / 'strips_v2p'; SEL = F / 'select_final_v2p'; OUT = G / 'release' / TAG; OUT.mkdir(parents=True, exist_ok=True)
PHOT = [f'{b}_{g}{s}' for b in 'gri' for g in ('new', 'old') for s in ('', '_err')] + [f'n_{b}_{g}' for b in 'gri' for g in ('new', 'old')]
COUNTS = ['n_det_ri', 'n_det_sdss', 'n_det_ps1', 'n_det_early', 'n_det_mid', 'n_det_cfis', 'n_det_r', 'n_det_i', 'n_det_g_astrom', 'n_season',
          'n_season_cfht', 'n_clipped', 'pm_src'] + [f'n_{b}_{g}' for b in 'gri' for g in ('new', 'old')]
SELC = dict(d2='sel_dphi2', rr='sel_r0', Mr='sel_Mr', dmu1='sel_dmu_phi1', dmu2='sel_dmu_phi2', sig='sel_pm_sig', pm_box='sel_pm_box',
            pm_tbox='sel_pm_tbox', pm_tboxe='sel_pm_tboxe', p_all_all='sel_phot_all', p_tol1u_all='sel_phot_tol1u',
            p_tol1u_held='sel_phot_tol1u_heldout_loci', on='sel_onstream_region', off='sel_offstream_region', sky='sel_sky_region')

SC = pd.read_csv(F / 'pm_scale_v2p.csv')                 # validate_full.py on v2p: held-out-Gaia pull sd per (class, span, r) cell

def pm_scale(d):
    """PM error scale per source, exactly as the production selection applies it (gd1_full_splithalf.py, GD1_BUILD=v2p): class
    cfht / cfht+sdss / sdss+1season, span bin, r_0 bin (CFHT r_new, else r_old, dereddened; else LS r_0); a missing cell -> the
    class median."""
    r_cf = np.where(np.isfinite(d.r_new), d.r_new, d.r_old); rr = np.where(np.isfinite(r_cf), r_cf - RCOEF_R * d.ebv_sfd, d.ls_r0)
    src = np.where(d.n_det_sdss == 0, 'cfht', np.where(d.span_cfht.fillna(0) >= 0.5, 'cfht+sdss', 'sdss+1season'))
    sc = np.full(len(d), np.nan); rc = np.clip(rr, 15, 22.99)
    for r in SC.itertuples():
        m = (d.span.values >= r.span_lo) & (d.span.values < r.span_hi) & (rc >= r.r_lo) & (rc < r.r_lo + 1) & (src == r.src); sc[m] = r.scale
    for k_ in np.unique(src):
        f_ = np.isnan(sc) & (src == k_); sc[f_] = SC.scale[SC.src == k_].median()
    return np.where(np.isfinite(d.pmra), src, ''), np.where(np.isfinite(d.pmra), sc, np.nan)

def selection():
    R = pd.read_parquet(SEL / 'pm_rows.parquet', columns=['ra', 'dec'] + list(SELC))
    if R.duplicated(['ra', 'dec']).any(): raise RuntimeError('pm_rows: duplicate (ra, dec) keys')
    R = R.rename(columns=SELC)
    R['sel_candidate'] = R.sel_pm_tboxe & R.sel_phot_tol1u & R.sel_sky_region        # production arm (tboxe + tol1u), |dphi2| < 3
    R['sel_member'] = R.sel_candidate & R.sel_onstream_region                          # = members.csv (|dphi2| < 0.25)
    return R

def main():
    t0 = time.time(); fs = sorted(SRC.glob('strip_*.parquet'))
    n_exp = len(open(F / 'strips_v2.txt').read().split())
    if len(fs) != len(sorted((F / 'strips_v2').glob('strip_*.parquet'))) or not fs:
        raise RuntimeError(f'{SRC}: {len(fs)} strips, strips_v2 has {len(list((F / "strips_v2").glob("strip_*.parquet")))} (of {n_exp} listed)')
    R = selection(); n_sel = 0
    names = []
    for f in fs:
        for c in pq.read_schema(f).names:
            if c not in names: names.append(c)
    names = [c for c in names if c not in PHOT] + PHOT
    # a column that is floating in any strip (NaN-filled ints) is float64 everywhere, so every strip casts to one schema
    flt = {c for f in fs for fld in pq.read_schema(f) for c in [fld.name] if pa.types.is_floating(fld.type)} | set(PHOT) - set(COUNTS)
    out = OUT / f'gd1_megacam_{TAG}.parquet'; tmp = out.with_suffix('.parquet.tmp'); W = None; tot = {}; mem = []
    for i, f in enumerate(fs):
        d = pd.read_parquet(f)
        miss = [c for c in names if c not in d]
        if miss: d = pd.concat([d, pd.DataFrame(np.nan, index=d.index, columns=miss)], axis=1)
        for c in COUNTS:
            d[c] = d[c].fillna(0).astype(np.int32)
        for c in flt - set(COUNTS):
            d[c] = d[c].astype(np.float64)
        if (d.mid >= 10 ** 8).any(): raise RuntimeError(f'{f.name}: mid >= 1e8')
        d.insert(0, 'gd1_id', ((d.strip.astype(np.int64) + 1000) * 10 ** 8 + d.mid.astype(np.int64)))
        d = d[['gd1_id'] + names].copy()
        d['has_pm'] = np.isfinite(d.pmra)
        d['pm_err_class'], d['pm_err_scale'] = pm_scale(d)
        # PM in the GD-1 frame (Koposov+10 rotation; NOT corrected for solar reflex), covariance rotated with it
        cov = np.stack([np.stack([d.pm_cxx, d.pm_cxy], -1), np.stack([d.pm_cxy, d.pm_cyy], -1)], -2)
        _, _, d['pm_phi1'], d['pm_phi2'], C = to_gd1(d.ra.values, d.dec.values, d.pmra.values, d.pmdec.values, cov)
        d['pm_phi1_var'], d['pm_phi2_var'], d['pm_phi1_phi2_cov'] = C[:, 0, 0], C[:, 1, 1], C[:, 0, 1]
        d['megacam_multi_era'] = ((d.n_det_early > 0).astype(int) + (d.n_det_mid > 0) + (d.n_det_cfis > 0)) >= 2
        d = d.merge(R, on=['ra', 'dec'], how='left', validate='one_to_one')
        for c in [c for c in R.columns if c.startswith('sel_') and R[c].dtype == bool]:
            d[c] = d[c].fillna(False).astype(bool)
        n_sel += int(d.sel_dphi2.notna().sum())
        t = pa.Table.from_pandas(d, preserve_index=False)
        if W is None: W = pq.ParquetWriter(tmp, t.schema, compression='zstd'); schema = t.schema
        W.write_table(t.cast(schema))
        mem.append(d[d.sel_member])
        for k, v in dict(rows=len(d), has_pm=int(d.has_pm.sum()), sdss=int((d.n_det_sdss > 0).sum()), multi_era=int(d.megacam_multi_era.sum()),
                         gaia=int((d.gaia_id > 0).sum()), candidates=int(d.sel_candidate.sum()), members=int(d.sel_member.sum())).items():
            tot[k] = tot.get(k, 0) + v
        if (i + 1) % 10 == 0 or i + 1 == len(fs):
            print(f'{time.strftime("%T")} [{i + 1}/{len(fs)}] {f.name}: {tot["rows"]:,} rows so far ({tot["has_pm"]:,} with PM, {tot["members"]} members)', flush=True)
    W.close(); tmp.replace(out)
    if n_sel != len(R): raise RuntimeError(f'selection rows matched {n_sel} of {len(R)} (ra/dec keys)')
    M = pd.concat(mem, ignore_index=True); M.to_csv(OUT / f'members_{TAG}.csv', index=False)
    ref = pd.read_csv(SEL / 'members.csv')
    if len(M) != len(ref) or not np.allclose(np.sort(M.ra.values), np.sort(ref.ra.values), rtol=0, atol=1e-9):   # members.csv: text round trip
        raise RuntimeError(f'members: {len(M)} vs members.csv {len(ref)}')
    E = pd.read_csv(F / 'frames_v2.csv')[['exp', 'year', 'band', 'ra0', 'dec0', 'phi1', 'phi2', 'airmass']]
    E['era'] = np.where(E.year >= 2017.5, 'cfis', np.where(E.year >= 2014, 'mid', 'early')); E.to_csv(OUT / f'exposures_{TAG}.csv', index=False)
    summarize(); print(f'{time.time() - t0:.0f}s', flush=True)

def summarize():
    """summary_<TAG>.json from the written release files (also runs alone: make_release.py TAG summary)."""
    out = OUT / f'gd1_megacam_{TAG}.parquet'
    T = pq.read_table(out, columns=['has_pm', 'n_det_sdss', 'n_det_ps1', 'megacam_multi_era', 'gaia_id', 'sel_candidate', 'sel_member', 'pm_src', 'pm_err_class'])
    c = lambda n: T.column(n).to_numpy(zero_copy_only=False)
    E = pd.read_csv(OUT / f'exposures_{TAG}.csv')
    S = dict(tag=TAG, created=time.strftime('%F %T'), build='v2p (v2 recipe + provenance + per-CCD photometric calibration vs LS DR10, Elixir-anchored)',
             rows=T.num_rows, has_pm=int(c('has_pm').sum()), with_sdss=int((c('n_det_sdss') > 0).sum()), with_ps1=int((c('n_det_ps1') > 0).sum()),
             megacam_multi_era=int(c('megacam_multi_era').sum()), gaia_matched=int((c('gaia_id') > 0).sum()),
             candidates=int(c('sel_candidate').sum()), members=int(c('sel_member').sum()),
             pm_src_counts={int(k): int(v) for k, v in pd.Series(c('pm_src')).value_counts().sort_index().items()},
             pm_err_class_counts={str(k): int(v) for k, v in pd.Series(c('pm_err_class')).value_counts().items() if k},
             exposures={f'{a}_{b}': int(v) for (a, b), v in E.groupby(['era', 'band']).size().items()}, file_bytes=out.stat().st_size)
    json.dump(S, open(OUT / f'summary_{TAG}.json', 'w'), indent=1); print(json.dumps(S, indent=1), flush=True)

if __name__ == '__main__':
    summarize() if sys.argv[2:3] == ['summary'] else main()
