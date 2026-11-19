"""GD-1 MegaCam release r2 (11-17; user: "a file that only includes sources with proper motions", current results: new astrometry, Gaia match,
sky positions, photometry in all detected filters, uncertainties for everything; membership probabilities if we have them).
COPY of make_release.py (r1) adapted to the JOINT solve (production selection arm since 11-10):
  astrometry  full/strips_joint_r3/ (joint_export.py: rows of strips_v3ps1 with the joint astrometry) (joint frames + stars solve B1r3: CFHT MegaCam + SDSS DR17 + corrected Gaia real3 with field modes;
              per-star parallax and PM-parallax covariances; unit PM error scale, errors calibrated per detection)
  photometry  CFHT g / i (both filter generations) joined from full/strips_v2p/ by the source id `mid` (identical source lists and seeds;
              CFHT r is identical in both builds: checked per strip); LS DR10 / SDSS DR17 / PS1 DR2 / Gaia columns as in the joint strips
  selection   full/select_final_joint_r3/pm_rows.parquet (production arm tboxe + tol1u on the joint strips), joined on (ra, dec)
ONLY sources with a proper motion are written: a joint PM (has_joint_pm) or, for Gaia stars without one, the Gaia PM (gaia_pmra / gaia_pmdec).  There are NO membership probabilities: the production selection is a cut
(sel_candidate / sel_member) with a statistical background from control cells (select_final_joint_r3/background_k.csv).
Streams one strip at a time.  Output release/<TAG>/ (default r2): gd1_megacam_pm_<TAG>.parquet, members_<TAG>.csv, exposures_<TAG>.csv,
summary_<TAG>.json.  Usage: make_release_r2.py [TAG]"""
import sys, json, time, numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from gd1_common import to_gd1
from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR; F = G / 'full'; TAG = sys.argv[1] if len(sys.argv) > 1 else 'r2'
SRC = F / 'strips_joint_r3'; PH = F / 'strips_v2p'; SEL = F / 'select_final_joint_r3'; OUT = G / 'release' / TAG
if (OUT / f'gd1_megacam_pm_{TAG}.parquet').exists(): raise SystemExit(f'{OUT} already has the catalogue (not overwritten)')
OUT.mkdir(parents=True, exist_ok=True)
GI = [f'{b}_{g}{s}' for b in 'gi' for g in ('new', 'old') for s in ('', '_err')] + [f'n_{b}_{g}' for b in 'gi' for g in ('new', 'old')]
COUNTS = ['n_det_ri', 'n_det_sdss', 'n_det_ps1', 'n_det_early', 'n_det_mid', 'n_det_cfis', 'n_det_r', 'n_det_i', 'n_det_g_astrom', 'n_season',
          'n_season_cfht', 'n_clipped', 'n_r_new', 'n_r_old'] + [f'n_{b}_{g}' for b in 'gi' for g in ('new', 'old')]
SELC = dict(d2='sel_dphi2', rr='sel_r0', Mr='sel_Mr', dmu1='sel_dmu_phi1', dmu2='sel_dmu_phi2', sig='sel_pm_sig', pm_box='sel_pm_box',
            pm_tbox='sel_pm_tbox', pm_tboxe='sel_pm_tboxe', p_all_all='sel_phot_all', p_tol1u_all='sel_phot_tol1u',
            p_tol1u_held='sel_phot_tol1u_heldout_loci', on='sel_onstream_region', off='sel_offstream_region', sky='sel_sky_region')
DROP = ['j_tag', 'j_arm']                                  # constant run labels (recorded in the summary instead)


def selection():
    R = pd.read_parquet(SEL / 'pm_rows.parquet', columns=['ra', 'dec'] + list(SELC))
    if R.duplicated(['ra', 'dec']).any(): raise RuntimeError('pm_rows: duplicate (ra, dec) keys')
    R = R.rename(columns=SELC)
    R['sel_candidate'] = R.sel_pm_tboxe & R.sel_phot_tol1u & R.sel_sky_region
    R['sel_member'] = R.sel_candidate & R.sel_onstream_region
    return R


def main():
    t0 = time.time(); fs = sorted(SRC.glob('strip_*.parquet'))
    if not fs: raise RuntimeError(f'no strips in {SRC}')
    R = selection(); n_sel = 0
    names = []
    for f in fs:
        for c in pq.read_schema(f).names:
            if c not in names and c not in DROP and c not in GI: names.append(c)
    tags = sorted({'/'.join(map(str, r)) for f in fs if {'j_tag', 'j_arm'} <= set(pq.read_schema(f).names)
            for r in pd.read_parquet(f, columns=['j_tag', 'j_arm']).drop_duplicates().itertuples(index=False)})
    out = OUT / f'gd1_megacam_pm_{TAG}.parquet'; tmp = out.with_suffix('.parquet.tmp'); W = None; schema = None; tot = {}; mem = []
    for i, f in enumerate(fs):
        d = pd.read_parquet(f)
        for c in names:
            if c not in d: d[c] = np.nan
        d = d[names]
        # ONLY sources with a proper motion: the joint PM, or (Gaia stars the joint solve left inactive) the Gaia PM -- the production
        # selection uses those Gaia PMs (147 rows, 10 members, 11-17 check), so they must be in the release
        n_all = len(d); jp = np.isfinite(d.pmra) & np.isfinite(d.pmdec); gp = np.isfinite(d.gaia_pmra) & np.isfinite(d.gaia_pmdec)
        d = d[jp | gp].copy(); d['has_joint_pm'] = (np.isfinite(d.pmra) & np.isfinite(d.pmdec)).values
        ph = PH / f.name
        if not ph.exists(): raise RuntimeError(f'no v2p strip {ph.name} for the CFHT g / i photometry (no fallback)')
        pnames = pq.read_schema(ph).names
        rcol = [c for c in ('r_new', 'r_old') if c in pnames and c in d and np.isfinite(d[c]).any()]      # identity check on CFHT r
        if not rcol: raise RuntimeError(f'{f.name}: no CFHT r column in common to check the source ids')
        P = pd.read_parquet(ph, columns=['mid'] + rcol + [c for c in GI if c in pnames])
        if P.mid.duplicated().any() or d.mid.duplicated().any(): raise RuntimeError(f'{f.name}: duplicate mid')
        d = d.drop(columns=[c for c in GI if c in d])       # placeholder / partial g, i columns of some joint strips: g, i come from v2p only
        d = d.merge(P.rename(columns={c: '_' + c + '_v2p' for c in rcol}), on='mid', how='left', validate='one_to_one')
        if any(c[:-2] + s_ in d.columns for c in d.columns for s_ in ('_x', '_y') if c.endswith(('_x', '_y')) and c[:-2] + ('_y' if c.endswith('_x') else '_x') in d.columns):
            raise RuntimeError(f'{f.name}: column collision in the photometry join')
        for c in rcol:
            if not np.allclose(d[c], d['_' + c + '_v2p'], equal_nan=True, rtol=0, atol=1e-9):
                raise RuntimeError(f'{f.name}: CFHT {c} differs between the joint and v2p strips -> source ids do not correspond')
        d = d.drop(columns=['_' + c + '_v2p' for c in rcol])
        for c in GI:
            if c not in d: d[c] = np.nan
        for c in COUNTS:
            if c in d: d[c] = d[c].fillna(0).astype(np.int32)
        # joint strips: pm_src is the fit label ('joint_B1r3' / 'none') -> kept as pm_fit; the r1 provenance BITMASK is rebuilt from the
        # per-era detection counts (1 MegaCam early < 2014, 2 mid 2014-2017.5, 4 CFIS >= 2017.5, 8 SDSS DR17, 16 PS1)
        d = d.rename(columns={'pm_src': 'pm_fit'})
        d['pm_src'] = ((d.n_det_early > 0) * 1 + (d.n_det_mid > 0) * 2 + (d.n_det_cfis > 0) * 4 + (d.n_det_sdss > 0) * 8 + (d.n_det_ps1 > 0) * 16).astype(np.int32)
        if (d.mid >= 10 ** 8).any(): raise RuntimeError(f'{f.name}: mid >= 1e8')
        d.insert(0, 'gd1_id', ((d.strip.astype(np.int64) + 1000) * 10 ** 8 + d.mid.astype(np.int64)))      # same id as release r1
        src = np.where(d.n_det_sdss == 0, 'cfht', np.where(d.span_cfht.fillna(0) >= 0.5, 'cfht+sdss', 'sdss+1season'))
        d['pm_err_class'] = src; d['pm_err_scale'] = 1.0                    # joint build: errors calibrated per detection, unit PM scale
        cov = np.stack([np.stack([d.pm_cxx, d.pm_cxy], -1), np.stack([d.pm_cxy, d.pm_cyy], -1)], -2)
        _, _, d['pm_phi1'], d['pm_phi2'], C = to_gd1(d.ra.values, d.dec.values, d.pmra.values, d.pmdec.values, cov)
        d['pm_phi1_var'], d['pm_phi2_var'], d['pm_phi1_phi2_cov'] = C[:, 0, 0], C[:, 1, 1], C[:, 0, 1]
        # PM covariance conditional on a FIXED parallax (the variance does not depend on the value; the conditional MEAN does:
        # pm + (cov(pm, plx) / plx_var) * (plx_fixed - plx), e.g. plx_fixed = 1 / d_GD-1)
        okp = np.isfinite(d.plx_var) & (d.plx_var > 0); pv = np.where(okp, d.plx_var, 1.0)
        cxx = d.pm_cxx - np.where(okp, d.pmra_plx_cov ** 2 / pv, 0); cyy = d.pm_cyy - np.where(okp, d.pmdec_plx_cov ** 2 / pv, 0)
        cxy = d.pm_cxy - np.where(okp, d.pmra_plx_cov * d.pmdec_plx_cov / pv, 0)
        # (pm_cxx_cond / pm_cyy_cond of the joint export are the PM variances WITHOUT the frame part -- a different quantity, kept as is)
        d['pm_cxx_plxfix'] = np.where(okp, cxx, np.nan); d['pm_cyy_plxfix'] = np.where(okp, cyy, np.nan); d['pm_cxy_plxfix'] = np.where(okp, cxy, np.nan)
        Cc = np.stack([np.stack([cxx, cxy], -1), np.stack([cxy, cyy], -1)], -2)
        _, _, _, _, C2 = to_gd1(d.ra.values, d.dec.values, d.pmra.values, d.pmdec.values, Cc)
        d['pm_phi1_var_plxfix'] = np.where(okp, C2[:, 0, 0], np.nan); d['pm_phi2_var_plxfix'] = np.where(okp, C2[:, 1, 1], np.nan)
        d['pm_phi1_phi2_cov_plxfix'] = np.where(okp, C2[:, 0, 1], np.nan)
        d['megacam_multi_era'] = ((d.n_det_early > 0).astype(int) + (d.n_det_mid > 0) + (d.n_det_cfis > 0)) >= 2
        # selection rows are keyed on the joint (ra, dec); rows without a joint position (j_match 0: NaN) cannot be selected -> no sel_* values
        okpos = np.isfinite(d.ra) & np.isfinite(d.dec)
        d = pd.concat([d[okpos].merge(R, on=['ra', 'dec'], how='left', validate='one_to_one'), d[~okpos]], ignore_index=True)
        for c in [c for c in R.columns if c.startswith('sel_') and R[c].dtype == bool]:
            d[c] = d[c].fillna(False).astype(bool)
        n_sel += int(d.sel_dphi2.notna().sum())
        t = pa.Table.from_pandas(d, preserve_index=False)
        if W is None: schema = t.schema; W = pq.ParquetWriter(tmp, schema, compression='zstd')
        W.write_table(t.select(schema.names).cast(schema))
        mem.append(d[d.sel_member])
        for k, v in dict(rows_all=n_all, rows=len(d), joint_pm=int(d.has_joint_pm.sum()), gaia_pm_only=int((~d.has_joint_pm).sum()), sdss=int((d.n_det_sdss > 0).sum()), multi_era=int(d.megacam_multi_era.sum()),
                         gaia=int((d.gaia_id > 0).sum()), g_phot=int((np.isfinite(d.g_new) | np.isfinite(d.g_old)).sum()),
                         i_phot=int((np.isfinite(d.i_new) | np.isfinite(d.i_old)).sum()), candidates=int(d.sel_candidate.sum()),
                         members=int(d.sel_member.sum())).items():
            tot[k] = tot.get(k, 0) + v
        if (i + 1) % 10 == 0 or i + 1 == len(fs):
            print(f'{time.strftime("%T")} [{i + 1}/{len(fs)}] {f.name}: {tot["rows"]:,} PM rows so far of {tot["rows_all"]:,} sources '
                  f'({tot["members"]} members)', flush=True)
    W.close(); tmp.replace(out)
    if n_sel != len(R): raise RuntimeError(f'selection rows matched {n_sel} of {len(R)} (ra/dec keys)')
    M = pd.concat(mem, ignore_index=True); M.to_csv(OUT / f'members_{TAG}.csv', index=False)
    ref = SEL / 'members.csv'
    if ref.exists():
        rm = pd.read_csv(ref)
        if len(M) != len(rm): raise RuntimeError(f'members: {len(M)} vs {ref.name} {len(rm)}')
    E = pd.read_csv(F / 'frames_v2.csv')[['exp', 'year', 'band', 'ra0', 'dec0', 'phi1', 'phi2', 'airmass']]
    E['era'] = np.where(E.year >= 2017.5, 'cfis', np.where(E.year >= 2014, 'mid', 'early')); E.to_csv(OUT / f'exposures_{TAG}.csv', index=False)
    S = dict(tag=TAG, created=time.strftime('%F %T'), astrometry='joint solve B1r3 (CFHT MegaCam + SDSS DR17 + corrected Gaia real3, field modes)',
             joint_runs=tags, photometry_gi='strips_v2p (per-CCD LS DR10 zero points, Elixir-anchored)', selection=str(SEL.name),
             only_sources_with_pm=True, membership_probabilities=False, **tot, file_bytes=out.stat().st_size, seconds=round(time.time() - t0))
    json.dump(S, open(OUT / f'summary_{TAG}.json', 'w'), indent=1); print(json.dumps(S, indent=1), flush=True)


if __name__ == '__main__':
    main()
