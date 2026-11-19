#!/usr/bin/env python3
"""One Gaia table per field for EVERY survey (11-06; user: "get the larger Gaia tables per field").  The Rubin extraction's box
(2 (r + 0.35) deg) is smaller than the ground tiles (PS1 / SDSS tiles overhang it; 49-80 % of their rows were cut), so per field:
  box: centred on the field, half-sizes covering every PS1 and SDSS tile of the field (tile corners, RA-coordinate widths as the ADQL
       BOX) + 0.02 deg, and never smaller than the Rubin box; MegaCam detections are cut to the same box (no separate Gaia for CFHT);
  download: bp3m.pipeline.download_gaia exactly as dl_1104/dl_chain.gaia (G >= 0, no faint limit, 0.3-deg patches x 3 queries, the
       QSO / galaxy candidate tables), BP3M_GAIA_SYNC=1 (11-06: Heidelberg async unusable) -> gaia_big/<F>/Gaia/;
  model: v3real3 corrected 5D + 5x5, QSO anchors (legacy_anchors), field modes (gaia_modes.build_modes) -- extract_xy.gaia_model's
       recipe with the base directory gaia_big/ instead of full_det/ (bulge fields without a conditioning QSO: modes recorded as
       not built, as in the extraction);
  -> gaia_big/<F>/gaia.parquet (same columns as full_xy/<F>/gaia.parquet: sol, cal) + meta.json with a consistency check against the
     Rubin extraction's table on the common sources (the corrected values depend slightly on the box through the conditioning sample).
After this, common.field_gaia() returns this table for every survey (Rubin is re-matched to it by rematch_rubin.py).
Usage: gaia_big.py <field> ...   |   gaia_big.py --model v3real4c <field> ... (variant(); 11-07)   (env BP3M_HOME, PYTHONPATH = bp3m checkout)"""
import sys, os, json, math, glob, shutil, time, numpy as np, pandas as pd
from pathlib import Path
os.environ.setdefault('BP3M_GAIA_SYNC', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gxy import common as CM
BIG = CM.ROOT / 'gaia_big'; LIB = CM.lib_dir(); PAD = 0.02   # LIB = bp3m lib_dir ($BP3M_HOME/config.toml, else $GROUND_DATA_ROOT/../bp3m_lib), read only


def box(f):
    """(ra0, dec0, w, h) in the ADQL BOX convention: w = RA-COORDINATE width (11-06 check: Reticulum II's sources span w in RA), h =
    Dec height; half-sizes cover the Rubin box and every PS1 / SDSS tile corner (coordinate offsets) + PAD (angular, as RA at the
    box's most polar edge)."""
    ra0, de0, r = CM.field_query(f); rb = CM.gaia_box(f, big=False)
    TF = pd.read_csv(CM.GS / 'tiles_fields.csv'); hx, hy = rb[2] / 2, rb[3] / 2
    for sv in ('ps1', 'sdss'):
        t = TF[(TF.field == f) & (TF.survey == sv)]
        if not len(t): continue
        T = float(t['T'].iloc[0])
        for a0, d0 in CM.tiles_for(ra0, de0, r, T):
            for a, d in ((a0, d0), (a0 + T, d0), (a0, d0 + T), (a0 + T, d0 + T)):
                hx = max(hx, abs((a - ra0 + 180) % 360 - 180)); hy = max(hy, abs(d - de0))
    if not len(TF[TF.field == f]):                                      # 11-08: no ground tile to cover -> exactly the Rubin box (no pad):
        return ra0, de0, rb[2], rb[3]                                    # the extraction's download (full_det/<F>/Gaia) is then reusable
    cpol = np.cos(np.radians(min(abs(de0) + hy + PAD, 89.0)))
    return ra0, de0, 2 * (hx + PAD / cpol), 2 * (hy + PAD)


def download(f):
    from bp3m.pipeline.download_gaia import download_gaia
    gdir = BIG / f / 'Gaia'; gdir.mkdir(parents=True, exist_ok=True)
    ra0, de0, w, h = box(f)
    if (gdir / '.done').exists():
        dn = json.load(open(gdir / '.done'))
        if dn['width_deg'] >= w - 1e-3 and dn['height_deg'] >= h - 1e-3: return dn      # 11-08: a stored box that COVERS the current one is reused
        CM.log(f'{f}: stored download box {dn["width_deg"]:.4f} x {dn["height_deg"]:.4f} smaller than current {w:.4f} x {h:.4f} -> redone')
        (gdir / '.done').unlink()
    for p in gdir.glob('*'):                                             # a stale partial download (no .done) is redone
        if p.is_file(): p.unlink()
        else: shutil.rmtree(p)
    download_gaia(ra=ra0, dec=de0, search_width=w, search_height=h, output_dir=str(gdir), field_name=f, min_gmag=0.0, max_gmag=None,
                  n_processes=3, query_timeout=3600, quiet=True, max_spatial_strip_deg=0.3)
    for p in sorted(gdir.rglob('*')):
        if p.is_file() and p.parent != gdir and not (gdir / p.name).exists(): shutil.move(str(p), str(gdir / p.name))
    for d in sorted((d for d in gdir.rglob('*') if d.is_dir()), key=lambda x: -len(x.parts)):
        try: d.rmdir()
        except OSError: pass
    got = list(gdir.glob('*_G0.0_gaia.csv'))
    if len(got) != 1: raise SystemExit(f'{f}: expected one *_G0.0_gaia.csv in {gdir}, found {got}')
    meta = dict(ra=ra0, dec=de0, width_deg=w, height_deg=h, file=got[0].name, created=time.strftime('%F %T'), sync=os.environ.get('BP3M_GAIA_SYNC'))
    json.dump(meta, open(gdir / '.done', 'w')); return meta


def model(f):
    """extract_xy.gaia_model with base directory BIG (same calls, same checks)."""
    from bp3m import gaia_corrected as GC, gaia_modes as GM
    from bp3m.qso_allsky import ensure_table
    from bp3m.pipeline.download_gaia import find_qso_catalogs
    from bp3m.gaia_model import _sidecar
    g0 = Path(sorted(glob.glob(str(BIG / f / 'Gaia' / '*_G0.0_gaia.csv')))[0])
    m = CM.EX.PAT.search(g0.name); ra, dec, w, h = (float(m[x]) for x in ('ra', 'dec', 'w', 'h'))
    an = GC.legacy_anchors(BIG, f, ra, dec, w, h, lib_dir=LIB)
    cp = Path(GC.ensure_field(g0, an, ra, dec, w, h, 'v3real3'))
    stem = g0.name[:-len('_G0.0_gaia.csv')]; npz = cp.parent / f'{stem}_gaia_field_modes_v3real3.npz'; err = None
    if not npz.exists():
        anc = [a for a in sorted(cp.parent.glob('*_qso_anchors_v3real3.csv')) if _sidecar(a).get('source_csv') == _sidecar(cp).get('source_csv')]
        if len(anc) != 1: raise SystemExit(f'{f}: expected one v3real3 anchors file, found {anc}')
        hw, hh = w / 2, h / 2                                            # 11-06: w is RA-coordinate (extract_xy divides by cos(dec) again: too wide)
        poly = np.array([[ra - hw, dec - hh], [ra + hw, dec - hh], [ra + hw, dec + hh], [ra - hw, dec + hh]])
        half_diag = 0.5 * math.hypot(w * math.cos(math.radians(dec)), h); r_q = round(half_diag + GM.QSO_NEAR_DEG + 0.05, 1)
        qp = GM.download_qso_sample(g0.parent, stem, ra, dec, None, radius_deg=r_q, qso_table=ensure_table(LIB))
        try:
            GM.build_modes([g0], anc, qp, find_qso_catalogs(LIB).get('milliquas'), np.array([ra, dec]), half_diag, npz,
                           model='v3real3', footprints=[poly], pad_arcsec=60.0)
        except SystemExit as e:
            if 'no conditioning QSO' not in str(e): raise
            CM.log(f'{f}: FIELD MODES NOT BUILT: {e}'); npz = None; err = str(e)
    meta = json.loads(Path(str(cp) + '.json').read_text())
    if meta.get('model') != 'v3real3': raise SystemExit(f'{cp.name}: sidecar model {meta.get("model")}')
    T = pd.read_csv(cp, dtype={'source_id': np.int64}, low_memory=False)
    T['sol'] = np.where(np.isfinite(T.pmra) & np.isfinite(T.parallax), 5, 2)
    T['cal'] = (T.ruwe < 1.4) & (T.astrometric_excess_noise_sig < 2) & (T.sol == 5)
    return T, cp, npz, err


def run(f):
    t0 = time.time(); od = BIG / f
    if (od / 'meta.json').exists():
        dl = json.load(open(od / 'meta.json'))['download']; _, _, w, h = box(f)
        if dl['width_deg'] >= w - 1e-3 and dl['height_deg'] >= h - 1e-3: CM.log(f'{f}: done before'); return   # 11-08: covering box = done
        CM.log(f'{f}: built on box {dl["width_deg"]:.4f} x {dl["height_deg"]:.4f}, smaller than current {w:.4f} x {h:.4f} -> rebuilt'); (od / 'meta.json').unlink()
    dl = download(f); T, cp, npz, err = model(f)
    T.to_parquet(od / 'gaia.parquet', index=False)
    # consistency with the Rubin extraction's table on the common sources
    chk = {}
    if (CM.FULL_XY / f / 'gaia.parquet').exists():
        R = pd.read_parquet(CM.FULL_XY / f / 'gaia.parquet'); J = R.merge(T, on='source_id', suffixes=('_r', '_b'))
        chk['n_rubin'] = len(R); chk['n_common'] = len(J); chk['rubin_missing_in_big'] = int(len(R) - len(J))
        for c in ('ra', 'dec', 'parallax', 'pmra', 'pmdec'):
            d = (J[f'{c}_b'] - J[f'{c}_r']) * (3.6e6 if c in ('ra', 'dec') else 1.0)
            if c == 'ra': d = d * np.cos(np.radians(J.dec_r))
            e = J[f'{c}_error_r'] if f'{c}_error_r' in J else J[f'{c}_error'] if f'{c}_error' in J else np.nan
            chk[c] = dict(median=float(np.nanmedian(d)), max_abs=float(np.nanmax(np.abs(d))), median_over_err=float(np.nanmedian(np.abs(d) / e)) if np.ndim(e) else None)
    meta = dict(field=f, created=time.strftime('%F %T'), download=dl, n=len(T), n_5p=int((T.sol == 5).sum()), n_cal=int(T.cal.sum()), gaia_table=str(cp),
                field_modes=str(npz) if npz else None, field_modes_error=err, rubin_consistency=chk)
    json.dump(meta, open(od / 'meta.json', 'w'), indent=1, default=str)
    CM.log(f'{f}: {len(T):,} Gaia ({meta["n_cal"]:,} cal) in {dl["width_deg"]:.2f} x {dl["height_deg"]:.2f} deg; '
           f'vs Rubin table: common {chk.get("n_common")}, missing {chk.get("rubin_missing_in_big")}, '
           f'|d pmra| max {chk.get("pmra", {}).get("max_abs", np.nan):.2e} mas/yr, |d ra| max {chk.get("ra", {}).get("max_abs", np.nan):.2e} mas ({time.time() - t0:.0f} s)')



def variant(f, gm):
    """11-07: the big table of field f under another Gaia model gm (e.g. v3real4c, the FINAL DR3 model ported into bp3m.gaia_corrected):
    same download, anchors and box as gaia.parquet (v3real3), bp3m's own build (ensure_field + build_modes with model gm, the model()
    recipe with the model name as the only change) -> gaia_big/<F>/gaia_<gm>.parquet with the SAME rows in the SAME order (asserted:
    det.gaia_row of every survey stays valid) + meta_<gm>.json.  sol / cal recomputed from the gm table by the same rule (asserted equal)."""
    from bp3m import gaia_corrected as GC, gaia_modes as GM
    from bp3m.qso_allsky import ensure_table
    from bp3m.pipeline.download_gaia import find_qso_catalogs
    from bp3m.gaia_model import _sidecar
    t0 = time.time(); od = BIG / f
    if not (od / 'meta.json').exists(): raise SystemExit(f'{f}: base table (gaia.parquet, v3real3) not built')
    g0 = Path(sorted(glob.glob(str(od / 'Gaia' / '*_G0.0_gaia.csv')))[0])
    m = CM.EX.PAT.search(g0.name); ra, dec, w, h = (float(m[x]) for x in ('ra', 'dec', 'w', 'h'))
    an = GC.legacy_anchors(BIG, f, ra, dec, w, h, lib_dir=LIB)
    cp = Path(GC.ensure_field(g0, an, ra, dec, w, h, gm))
    stem = g0.name[:-len('_G0.0_gaia.csv')]; npz = cp.parent / f'{stem}_gaia_field_modes_{gm}.npz'; err = None
    if not npz.exists():
        anc = [a for a in sorted(cp.parent.glob(f'*_qso_anchors_{gm}.csv')) if _sidecar(a).get('source_csv') == _sidecar(cp).get('source_csv')]
        if len(anc) != 1: raise SystemExit(f'{f}: expected one {gm} anchors file, found {anc}')
        hw, hh = w / 2, h / 2
        poly = np.array([[ra - hw, dec - hh], [ra + hw, dec - hh], [ra + hw, dec + hh], [ra - hw, dec + hh]])
        half_diag = 0.5 * math.hypot(w * math.cos(math.radians(dec)), h); r_q = round(half_diag + GM.QSO_NEAR_DEG + 0.05, 1)
        qp = GM.download_qso_sample(g0.parent, stem, ra, dec, None, radius_deg=r_q, qso_table=ensure_table(LIB))
        try:
            GM.build_modes([g0], anc, qp, find_qso_catalogs(LIB).get('milliquas'), np.array([ra, dec]), half_diag, npz,
                           model=gm, footprints=[poly], pad_arcsec=60.0)
        except SystemExit as e:
            if 'no conditioning QSO' not in str(e): raise
            CM.log(f'{f}: FIELD MODES NOT BUILT ({gm}): {e}'); npz = None; err = str(e)
    meta_cp = json.loads(Path(str(cp) + '.json').read_text())
    if meta_cp.get('model') != gm: raise SystemExit(f'{cp.name}: sidecar model {meta_cp.get("model")}')
    T = pd.read_csv(cp, dtype={'source_id': np.int64}, low_memory=False)
    T['sol'] = np.where(np.isfinite(T.pmra) & np.isfinite(T.parallax), 5, 2)
    T['cal'] = (T.ruwe < 1.4) & (T.astrometric_excess_noise_sig < 2) & (T.sol == 5)
    B = pd.read_parquet(od / 'gaia.parquet')
    if len(T) != len(B) or not np.array_equal(T.source_id.to_numpy(np.int64), B.source_id.to_numpy(np.int64)):
        raise SystemExit(f'{f}: {gm} table rows differ from gaia.parquet')
    if not (np.array_equal(T.sol.to_numpy(), B.sol.to_numpy()) and np.array_equal(T.cal.to_numpy(), B.cal.to_numpy())):
        raise SystemExit(f'{f}: {gm} sol / cal differ from gaia.parquet')
    T.to_parquet(od / f'gaia_{gm}.parquet', index=False)
    dpm = np.hypot(T.pmra - B.pmra, T.pmdec - B.pmdec).to_numpy(); bright = (T.gmag < 13).to_numpy()
    meta = dict(field=f, model=gm, created=time.strftime('%F %T'), base='gaia.parquet (v3real3)', n=len(T), n_cal=int(T.cal.sum()), gaia_table=str(cp),
                sidecar={k: meta_cp.get(k) for k in ('corrections', 'kernel', 'sha256_calibration', 'kernel_terms', 'n_bright_frame_corrected', 'position_table')},
                field_modes=str(npz) if npz else None, field_modes_error=err,
                diff_vs_base=dict(max_dpm_G_lt_13_uas=float(1e3 * np.nanmax(dpm[bright])) if bright.any() else 0.0,
                                  max_dpm_G_ge_13_uas=float(1e3 * np.nanmax(dpm[~bright])),
                                  median_dplx_uas=float(1e3 * np.nanmedian(T.parallax - B.parallax))))
    json.dump(meta, open(od / f'meta_{gm}.json', 'w'), indent=1, default=str)
    CM.log(f'{f}: {gm} table {len(T):,} rows (cal {meta["n_cal"]:,}); bright-frame rows {meta_cp.get("n_bright_frame_corrected")}; '
           f'|dpm| vs v3real3 G<13 max {meta["diff_vs_base"]["max_dpm_G_lt_13_uas"]:.1f}, G>=13 max {meta["diff_vs_base"]["max_dpm_G_ge_13_uas"]:.2g} uas/yr; '
           f'modes {"ok" if npz else "NOT BUILT"} ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    if sys.argv[1] == '--model':                                         # 11-07: gaia_big.py --model v3real4c <field> ...
        gm = sys.argv[2]
        for f in sys.argv[3:]:
            try: variant(f, gm)
            except Exception as e: CM.log(f'{f}: {gm} FAILED {type(e).__name__}: {str(e)[:300]}')
        sys.exit(0)
    for f in sys.argv[1:]:
        try: run(f)
        except Exception as e:                                           # logged; the next field runs; rerun retries (no fallback)
            CM.log(f'{f}: FAILED {type(e).__name__}: {str(e)[:300]}')
