"""GD-1 joint solve: kernel-v3 real3 Gaia inputs for one joint-solve domain (11-02; user: "the kernel-v3 real3 Gaia model as the
prior"; design gd1/JOINT_SOLVE_DESIGN.md, LAB draft LAB_drafts/gd1_joint_r3_1102.md).  Env bp3m-test; every model step is the
bp3m implementation (bp3m.gaia_corrected / gaia_n10 / gaia_modes / pipeline.qso_vetting), run on a domain instead of an HST field:

  field table   = the Gaia DR3 5p/6p sources matched to the domain's stars that pass fitstar (5p/6p, RUWE < 1.4, excess-noise sig
                  < 2), BOTH hash halves (fit_half = calibrators, the rest = held out; one table so the held-out stars get the same
                  model for the validation), values and columns from the conditioning sample (identical DR3 rows, checked by build)
  conditioning  = bp3m.gaia_corrected.download_conditioning_sample: 5p/6p, all G, cone around the domain centre with radius
  sample          1.1 x the largest centre distance of a field source (>= 0.5 deg; the field rule sample_radius_deg)
  QSO rows      = gaiadr3.qso_candidates in the cone (gaia_crf_source), restricted to field sources; Quaia (source_id) and
                  MILLIQUAS (1.5", 0.75" for Gaia-position entries) matches and the 3-sigma astrometric test with bp3m's own
                  qso_vetting helpers -> <TAG>_qso_anchors.csv (catalog_match = Quaia OR MILLIQUAS OR CRF3)
  n10           = all-source counts (bp3m.gaia_n10 via gaia_corrected.ensure_n10_counts: Heidelberg / GAVO / ESA, cross-mirror check)
  table         = gaia_corrected.build(..., models=['v3real3']): L21, 6p conditioning, quality cuts, qso_sys, star zp, real3
                  noise_cov PM/parallax block with the all-source n10, positions k_pos(G, 5p/6p) + c_pos floor (kpos_hst_real3)
  field modes   = gaia_modes.build_modes on the same field table (no footprints: every field source is a joint-solve star),
                  QSO conditioning sample = local cone selection from the verified all-sky table (bp3m.qso_allsky), radius
                  max(5, far + 5.05) deg; every QSO candidate of the anchors file and every QSO that is a field source is
                  excluded from the conditioning (qso_excluded) -> the joint solve may use them as calibrators / anchors.
Outputs gd1/joint/<TAG>/gaia_r3/: <TAG>_condsample_r*.csv(+json), <TAG>_field_gaia.csv, <TAG>_qso_candidates.csv,
<TAG>_qso_anchors.csv, corrected_bp3m/<TAG>_field_gaia_gaiacorr_v3real3.csv(+json), corrected_bp3m/<TAG>_qso_anchors_v3real3.csv,
corrected_bp3m/n10all/, <TAG>_qsocond_*.csv, <TAG>_gaia_field_modes_v3real3.npz(+json), gaia_r3.json.
No fallback: a failed query / missing input stops the script.  Usage: joint_gaia_r3.py <TAG> [steps...]"""
import sys, os, json, time, datetime
from pathlib import Path
import numpy as np, pandas as pd

_here = Path(__file__).resolve().parent                  # gd1/scripts/coverage.py shadows the coverage package (numba imports)
sys.path = [q for q in sys.path if q and Path(q).resolve() != _here]
from bp3m import gaia_corrected as GC, gaia_modes as GM
from bp3m.pipeline import qso_vetting as QV
from bp3m.pipeline.secular_aberration import secular_aberration_pm

from gd1_common import GD1_DIR   # $GROUND_WORK_ROOT/cfht_sextractor/gd1 (was the script's parent dir)
G = GD1_DIR
TAG = sys.argv[1]
STEPS = sys.argv[2:] or ['sample', 'field', 'qso', 'n10', 'build', 'modes']
D = G / 'joint' / TAG; OUT = D / 'gaia_r3'; OUT.mkdir(parents=True, exist_ok=True)
MODEL = 'v3real3'
from gt_paths import lib_dir; LIB = lib_dir()   # $BP3M_HOME/config.toml lib_dir, else $GROUND_DATA_ROOT/../bp3m_lib (read only)
log = lambda *a: print(time.strftime('%F %T'), *a, flush=True)


def unit(ra, dec):
    r, d = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float))
    return np.column_stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)])


def geometry():
    S = pd.read_parquet(D / 'stars.parquet', columns=['ra_seed', 'dec_seed', 'gaia_id', 'g_fitstar'])
    f = S[S.g_fitstar.to_numpy(bool)]
    u = unit(f.ra_seed, f.dec_seed); c = u.mean(0); c /= np.linalg.norm(c)
    ra_c = float(np.degrees(np.arctan2(c[1], c[0])) % 360); dec_c = float(np.degrees(np.arcsin(c[2])))
    far = float(np.degrees(np.arccos(np.clip(u @ c, -1, 1))).max())
    ids = np.unique(f.gaia_id.to_numpy(np.int64))
    if not ((ids > 0).all() and (ids % 128 == 0).all()):
        raise SystemExit('fitstar gaia_id integrity (int64, %128)')
    return ra_c, dec_c, far, ids


def paths():
    ra_c, dec_c, far, ids = geometry()
    r = round(GC.sample_radius_deg(2 * far / np.sqrt(2), 2 * far / np.sqrt(2)), 4)     # = max(0.5, 1.1 far)
    return dict(ra=ra_c, dec=dec_c, far=far, ids=ids, r=r, sample=GC.sample_path(OUT, TAG, r), field=OUT / f'{TAG}_field_gaia.csv',
                cand=OUT / f'{TAG}_qso_candidates.csv', anchors=OUT / f'{TAG}_qso_anchors.csv',
                table=OUT / GC.OUT_DIR / f'{TAG}_field_gaia_gaiacorr_{MODEL}.csv',
                anchors_m=OUT / GC.OUT_DIR / f'{TAG}_qso_anchors_{MODEL}.csv', modes=OUT / f'{TAG}_gaia_field_modes_{MODEL}.npz')


def step_sample(P):
    log(f'conditioning sample: cone ({P["ra"]:.4f}, {P["dec"]:+.4f}) r {P["r"]} deg (field sources out to {P["far"]:.3f} deg)')
    p = GC.download_conditioning_sample(OUT, TAG, P['ra'], P['dec'], P['r'])
    log(f'  {p.name}: {json.loads(Path(str(p) + ".json").read_text())["n_rows"]:,} rows (COUNT verified)')


def step_field(P):
    S0 = GC._read_big_csv(P['sample'])
    miss = ~np.isin(P['ids'], S0.source_id.to_numpy(np.int64))
    if miss.any():
        raise SystemExit(f'{int(miss.sum())} fitstar Gaia sources not in the conditioning sample (first {P["ids"][miss][:5]})')
    F = S0[S0.source_id.isin(P['ids'])].reset_index(drop=True)
    tmp = Path(str(P['field']) + '.tmp'); F.to_csv(tmp, index=False); tmp.replace(P['field'])
    log(f'field table {P["field"].name}: {len(F):,} rows (= fitstar sources {len(P["ids"]):,})')


def step_qso(P):
    """QSO candidates in the cone (sync Heidelberg, COUNT-verified), field sources only; bp3m qso_vetting matches + astrometric test."""
    where = (f"CONTAINS(POINT('ICRS', g.ra, g.dec), CIRCLE('ICRS', {P['ra']:.6f}, {P['dec']:.6f}, {P['r']:.6f})) = 1")
    frm = 'FROM gaiadr3.qso_candidates AS q JOIN gaiadr3.gaia_source AS g ON q.source_id = g.source_id'
    C = GC._sync_query(f'SELECT q.source_id, q.gaia_crf_source, g.ra, g.dec {frm} WHERE {where}')
    n = int(GC._sync_query(f'SELECT COUNT(*) AS n {frm} WHERE {where}').iloc[0, 0])
    if len(C) != n or C.source_id.duplicated().any():
        raise SystemExit(f'qso_candidates: {len(C)} rows vs COUNT {n}')
    C['source_id'] = C.source_id.astype(np.int64)
    C.to_csv(P['cand'], index=False)
    F = pd.read_csv(P['field'], dtype={'source_id': 'int64'})
    q = C[C.source_id.isin(F.source_id)].reset_index(drop=True)
    ab = secular_aberration_pm(q.ra.to_numpy(float), q.dec.to_numpy(float))
    q['pmra_aberr_uas'], q['pmdec_aberr_uas'] = np.asarray(ab[0], float), np.asarray(ab[1], float)
    lib = QV._resolve_lib_dir(LIB)
    q = QV._match_quaia(q, lib / 'qso_catalogs' / 'quaia_G20.5.fits')
    q = QV._match_milliquas(q, lib / 'qso_catalogs' / 'milliquas.fits', 1.5)
    q['catalog_match'] = q.quaia_match.astype(bool) | q.milliquas_match.astype(bool) | q.gaia_crf_source.fillna(0).astype(bool)
    q = QV._astrometric_cut(q, F, 3.0)
    q['is_qso_anchor'] = q.catalog_match & q.astrometric_pass
    q.to_csv(P['anchors'], index=False)
    log(f'QSO candidates: cone {n:,}, field sources {len(q):,}; Quaia {int(q.quaia_match.sum())}, MILLIQUAS {int(q.milliquas_match.sum())}, '
        f'CRF3 {int(q.gaia_crf_source.fillna(0).astype(bool).sum())}, catalog_match {int(q.catalog_match.sum())}, published-value anchors '
        f'{int(q.is_qso_anchor.sum())}')


def step_n10(P):
    n, f = GC.ensure_n10_counts(P['field'], P['sample'])
    log(f'n10 all-source: {len(n):,} counts ({f.name}); median {np.median(n):.0f}, p99 {np.percentile(n, 99):.0f}')


def step_build(P):
    n10, n10f = GC.ensure_n10_counts(P['field'], P['sample'], verbose=False)
    meta = json.loads(Path(str(P['sample']) + '.json').read_text())
    w = GC.build(P['field'], P['anchors'], P['sample'], out_dir=OUT / GC.OUT_DIR, models=[MODEL],
                 sample_meta={k: meta[k] for k in ('ra', 'dec', 'radius_deg', 'n_rows')}, n10_all=n10, n10_file=n10f)
    log(f'built {w[MODEL][0].name}, {w[MODEL][1].name}')


def step_modes(P):
    from bp3m.qso_allsky import ensure_table
    from bp3m.pipeline.download_gaia import find_qso_catalogs
    # inducing lattice: bp3m production spacing 0.13 deg (GM.SPACING_DEG) kept over the whole domain; the production grid cap (MAX_3NZ
    # 9000, sized for HST fields) would widen the spacing past theta_mid (real3 0.157 deg) on a ~55 deg^2 domain, moving more of the
    # mid-scale term into the per-source FITC remainder R -> cap raised here (GD1_MODES_MAX_3NZ, default 14000)
    GM.MAX_3NZ = int(os.environ.get('GD1_MODES_MAX_3NZ', 14000))
    rq = max(GM.QSO_RADIUS_DEG, round(P['far'] + GM.QSO_NEAR_DEG + 0.05, 1))
    qp = GM.download_qso_sample(OUT, TAG, P['ra'], P['dec'], radius_deg=rq, qso_table=ensure_table(LIB))
    mq = find_qso_catalogs(LIB)['milliquas']
    o = GM.build_modes([P['field']], [P['anchors_m']], qp, mq, np.array([P['ra'], P['dec']]), P['far'], P['modes'], model=MODEL)
    m = json.loads(Path(str(o) + '.json').read_text())
    z = np.load(o); W, R = z['W'], z['R']
    wv = np.einsum('nik,nik->ni', W, W); rv = np.einsum('nii->ni', R)
    m['remainder_fraction_median'] = np.median(rv / (wv + rv), 0).tolist(); m['max_3nz'] = GM.MAX_3NZ
    Path(str(o) + '.json').write_text(json.dumps(m, indent=1))
    log(f'modes {o.name}: K {m["K"]}, N {m["n_sources"]:,}, inducing {m["n_inducing"]} (spacing {m["inducing_spacing_deg"]}), QSOs {m["qso"]}; '
        f'per-source remainder R / (WW^T + R) median (pmra, pmdec, plx) {np.round(m["remainder_fraction_median"], 3)}')


def main():
    P = paths()
    for s in STEPS:
        t0 = time.time(); globals()[f'step_{s}'](P); log(f'step {s}: {time.time() - t0:.0f} s')
    rec = {k: (str(v) if isinstance(v, Path) else v) for k, v in P.items() if k != 'ids'}
    rec.update(n_field=int(len(P['ids'])), model=MODEL, steps=STEPS, updated=datetime.datetime.now().isoformat(timespec='seconds'))
    js = OUT / 'gaia_r3.json'; old = json.loads(js.read_text()) if js.exists() else {}
    old.update(rec); js.write_text(json.dumps(old, indent=1))


if __name__ == '__main__':
    main()
