"""11-24 (src_1124_ev16, user: "a general mode that we want BP3M to be able to run in.  It should work independent of whether HST or JWST or
Euclid data is present (though one telescope must be there)"; Gaia is ALWAYS combined): telescope-agnostic run mode.

--telescopes T1[,T2...] (or BP3M_TELESCOPES) names the non-Gaia telescopes of the run: any non-empty subset of {hst, euclid, jwst}.
Unset = the legacy behaviour (HST + whatever --use_euclid / --use_cfht / --use_lsst add), unchanged.
Without 'hst' the HST stages (download, PSF, Gaia cross-match, individual fits, HST x ground matches) are not run, and:
  * the star catalogue is seeded from the Gaia tables (the field's own corrected tables + the Euclid focal-plane list, as the same kind of
    table), with the reference-domain cut on EVERY row (seed_gaia_catalog);
  * Euclid images come straight from the store (join_ground_only): every store exposure, every quadrant, the store's Gaia matches
    (+ BP3M_EUCLID_GAIA2P astrometry-only extras), i.e. the ALLQUADS / ALLUNITS path of data_loader_ground.build_ground_images with no HST
    match table; exposure frame + exposure groups required (BP3M_EUCLID_EXPFRAME=1, BP3M_EUCLID_GROUP_SIGMA);
  * only Gaia stars carry ground data (user 11-24: Gaia+Euclid goes to the Gaia limit; no faint Euclid x Euclid linking, no baseline).
JWST: this snapshot has no JWST loader (placeholders only) -> 'jwst' is a hard error until one exists.  CFHT / LSST without HST: their
stores link through HST matches only -> hard error."""
from bp3m.gaia_release import subdir as _gaia_subdir   # 12-02: <field>/Gaia (DR3) or <field>/Gaia_dr4 (DR4)
import os, json, re
from pathlib import Path
import numpy as np
import pandas as pd

VALID = ('hst', 'euclid', 'jwst')


def parse_telescopes(arg=None):
    """frozenset of the run's non-Gaia telescopes, or None (legacy mode).  arg: CLI string; falls back to BP3M_TELESCOPES."""
    s = arg if arg not in (None, '') else os.environ.get('BP3M_TELESCOPES', '')
    if not s:
        return None
    t = frozenset(x.strip().lower() for x in str(s).split(',') if x.strip())
    bad = t - set(VALID)
    if bad:
        raise SystemExit(f'--telescopes: unknown {sorted(bad)} (valid: {", ".join(VALID)}; Gaia is always included)')
    if not t:
        raise SystemExit('--telescopes: at least one telescope besides Gaia is required')
    if 'jwst' in t:
        raise SystemExit('--telescopes jwst: this snapshot has no JWST loader yet (bp3m.data_loader_jwst missing) -- not run')
    return t


def uses_hst(tel):
    return tel is None or 'hst' in tel


_GAIA_USECOLS = {
    "SOURCE_ID", "source_id", "ra", "dec", "ra_error", "dec_error", "ra_dec_corr", "ra_parallax_corr", "ra_pmra_corr", "ra_pmdec_corr",
    "dec_parallax_corr", "dec_pmra_corr", "dec_pmdec_corr", "parallax", "parallax_error", "parallax_pmra_corr", "parallax_pmdec_corr",
    "pmra", "pmra_error", "pmra_pmdec_corr", "pmdec", "pmdec_error", "ref_epoch", "ruwe", "pseudocolour", "gmag", "gmag_error",
    "bpmag", "bpmag_error", "rpmag", "rpmag_error", "bp_rp", "bp_rp_error", "astrometric_excess_noise_sig", "v3_domain",
    "q0_sol", "q0_astrom_ok", "q0_ref_ok", "q0_clean", "q0_colour_ok", "q0_reason", "phot_class", "z_cstar", "n10", "n10_56", "d4k_status", "d4k_flags", "d4k_n10_low_conf", "d4k_k_pmra", "d4k_k_pmdec", "d4k_k_plx"}   # 12-03: DR4 quality q0
_GAIA_COLS = [
    "source_id", "ra", "dec", "ra_error", "dec_error", "ra_dec_corr", "ra_parallax_corr", "ra_pmra_corr", "ra_pmdec_corr",
    "dec_parallax_corr", "dec_pmra_corr", "dec_pmdec_corr", "parallax", "parallax_error", "parallax_pmra_corr", "parallax_pmdec_corr",
    "pmra", "pmra_error", "pmra_pmdec_corr", "pmdec", "pmdec_error", "ref_epoch", "ruwe", "pseudocolour", "gmag", "gmag_error",
    "bpmag", "bpmag_error", "rpmag", "rpmag_error", "bp_rp", "bp_rp_error", "astrometric_excess_noise_sig", "v3_domain",
    "q0_sol", "q0_astrom_ok", "q0_ref_ok", "q0_clean", "q0_colour_ok", "q0_reason", "phot_class", "z_cstar", "n10", "n10_56", "d4k_status", "d4k_flags", "d4k_n10_low_conf", "d4k_k_pmra", "d4k_k_pmdec", "d4k_k_plx"]


GAIA_LIST_LABELS = ('euclid',)          # 12-09: stores with a focal-plane Gaia list read by default (step 3 adds 'roman' via the run)


def gaia_list_path(data_root, field_name, label, env=None):
    """12-09: the Gaia focal-plane list of one store label: $<env> when set (Euclid: BP3M_EUCLID_GAIA_LIST), else
    <field>/<Gaia dir>/<field>_gaia_files_<label>.json (may not exist)."""
    env = env if env is not None else f'BP3M_{label.upper()}_GAIA_LIST'
    if os.environ.get(env):
        return Path(os.environ[env])
    return Path(data_root) / field_name / _gaia_subdir() / f'{field_name}_gaia_files_{label}.json'


def gaia_tables(data_root, field_name, gaia_csv=None, list_labels=GAIA_LIST_LABELS):
    """the run's Gaia tables: gaia_csv (the corrected tables bp3m_run resolved) or the field's sidecar list, + every entry of each store's
    focal-plane list (12-09: one list per store label, gaia_list_path; default the Euclid list BP3M_EUCLID_GAIA_LIST, else
    Gaia/<F>_gaia_files_euclid.json) as the SAME kind of table (the _gaiacorr_<model> copy when the field's tables are model copies) --
    the rule of ground_join's ground-only re-admission (11-16 src_1116_g2p)."""
    from bp3m.data_loader_flc import resolve_gaia_csvs
    data_root = Path(data_root)
    if gaia_csv is not None:
        files = [Path(p) for p in (gaia_csv if isinstance(gaia_csv, (list, tuple)) else [gaia_csv])]
    else:
        files, _ = resolve_gaia_csvs(data_root / field_name)
        files = [Path(p) for p in files]
    if not files:
        raise FileNotFoundError(f'{field_name}: no Gaia tables')
    for lab in list_labels:
        eul = gaia_list_path(data_root, field_name, lab)
        if not eul.exists():
            continue
        from bp3m.gaia_release import ensure_model_copy as _gr_copy, check_stamp as _gr_chk

        def _gr_raw(e, _lab=lab):
            _gr_chk(e, f'{_lab.capitalize()} Gaia list table')       # 12-03: a raw list table must be of the run's release
            return e
        mm = [re.search(r'_gaiacorr_(.+)\.csv$', str(g)) for g in files]
        model = mm[0].group(1) if mm and mm[0] else None
        if model and not all(m and m.group(1) == model for m in mm):
            raise SystemExit(f'{field_name}: the run\'s Gaia tables mix models: {[f.name for f in files]}')
        have = {f.name for f in files}
        for e in json.loads(eul.read_text()):
            e = Path(e) if Path(e).is_absolute() else data_root / e
            # 12-03: release-aware copy (DR4: Gaia_dr4/corrected/<stem>_gaiacorr_tpb.csv, built if missing; DR3 unchanged)
            c = (_gr_copy(e, model) if model else _gr_raw(e))
            if c.name in have:
                continue
            if not c.exists():
                raise FileNotFoundError(f'{lab.capitalize()} Gaia list entry without its table: {c}')
            files.append(c); have.add(c.name)
    missing = [f for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f'Gaia table(s) not found: {missing}')
    return files


def gaia_mode_tables(data_root, field_name, model_copies):
    """12-01 (field-mode smoke test, Horologium I): the (raw tables, model copies) the Gaia field modes of a run without HST must be built
    on = EXACTLY the tables seed_gaia_catalog reads (gaia_tables: the run's copies + the Euclid focal-plane list).  Modes built on the
    pointing table alone missed 884 of the 2,224 observed Gaia stars (FieldModes.align hard error).  Raw table = the copy's sidecar
    source_csv next to corrected_bp3m/ (sha256 checked); no fallback."""
    from bp3m.gaia_model import _sidecar, _sha256
    copies = gaia_tables(data_root, field_name, [Path(p) for p in model_copies])
    raw = []
    for c in copies:
        s = _sidecar(c)
        if not s.get('source_csv'):
            raise SystemExit(f'{c.name}: no source_csv in the model-copy sidecar (field modes need the raw Gaia table)')
        r = c.parent.parent / s['source_csv']
        if not r.exists():
            raise FileNotFoundError(f'{c.name}: raw Gaia table {r} not found')
        if s.get('sha256_source_csv') and _sha256(r) != s['sha256_source_csv']:
            raise SystemExit(f'{c.name}: raw Gaia table {r.name} changed since the model copy was built (sha256)')
        raw.append(r)
    return raw, copies


def seed_gaia_catalog(data_root, field_name, gaia_csv=None):
    """Gaia star catalogue of a run without HST: every row of the run's Gaia tables (gaia_tables), the same columns / conventions as
    data_loader_flc.load_image_data_flc (Gaia_id int64, Gaia_time), the reference-domain cut on every row (11-11 rule).  The solve
    later keeps the stars observed by an image."""
    files = gaia_tables(data_root, field_name, gaia_csv)
    from bp3m.gaia_quality import read_gaia_csv as _rgc      # 12-03: one DR4 reader (sidecar + q0); DR3 = pd.read_csv
    raw = pd.concat([_rgc(p, usecols=lambda c: c in _GAIA_USECOLS, dtype={'source_id': np.int64, 'SOURCE_ID': np.int64}, what='Gaia table')
                     .rename(columns={'SOURCE_ID': 'source_id'}) for p in files], ignore_index=True)
    cat = (raw[__import__('bp3m.gaia_quality', fromlist=['keep_cols']).keep_cols(_GAIA_COLS, raw.columns)].dropna(subset=['ra', 'dec']).sort_values('source_id')
           .drop_duplicates('source_id', keep='first').reset_index(drop=True)
           .rename(columns={'source_id': 'Gaia_id', 'ref_epoch': 'Gaia_time'}))
    assert cat.Gaia_id.dtype == np.int64
    from bp3m.gaia_model import apply_reference_domain
    cat = apply_reference_domain(cat, f'{field_name} Gaia catalogue (telescope mode, seeded from {len(files)} Gaia tables)')
    print(f'  telescope mode: Gaia catalogue seeded from {len(files)} table(s): {len(cat):,} stars')
    return cat, [str(f) for f in files]


def join_ground_only(data_root, field_name, gaia_catalog, stores):
    """Ground images of a run without HST: (imgs, stars_per_image, gaia_catalog, maps).  Every store exposure and quadrant with its
    Gaia-matched stars (data_loader_ground.build_ground_images, all_units=True, no HST match table); detections with non-finite
    covariance dropped (logged, never floored); the catalogue trimmed to the stars observed by an image; images without a catalogue star
    dropped (logged)."""
    from bp3m.data_loader_ground import build_ground_images
    from bp3m.data_loader_flc import build_index_maps
    imgs, spi = {}, {}
    for st, inflate in stores:
        L = st.label
        # 12-09 (Roman step 0): store capability (was: label 'euclid*' + BP3M_EUCLID_EXPFRAME gates; same messages for Euclid / CFHT / LSST)
        from bp3m.pipeline.ground_stores import cap
        _why = cap(st, 'gaia_only_join_error')()
        if _why:
            raise SystemExit(f'telescope mode without HST: {_why}')
        empty = pd.DataFrame({f'{L}_expnum': pd.Series(dtype='int64'), f'{L}_ext': pd.Series(dtype='int64'),
                              f'{L}_src_index': pd.Series(dtype='int64'), 'star_id': pd.Series(dtype='int64'),
                              'is_gaia': pd.Series(dtype=bool), 'link_ok': pd.Series(dtype=bool), 'gaia_source_id': pd.Series(dtype=str)})
        gi, gs, faint = build_ground_images(Path(data_root) / field_name, st, empty, prior_inflate=inflate, all_units=True)
        assert len(faint) == 0, 'telescope mode without HST: no faint ground stars expected'
        nbad = 0
        for n, df in gs.items():
            ok = np.isfinite(df.x_hst_err.to_numpy(float)) & np.isfinite(df.y_hst_err.to_numpy(float)) & np.isfinite(df.X.to_numpy(float)) & np.isfinite(df.Y.to_numpy(float))
            if not ok.all():
                nbad += int((~ok).sum()); gs[n] = df[ok].reset_index(drop=True)
        print(f'  telescope mode: {L}: {len(gi)} detector images from {len(st.units)} store exposures; {nbad} detections with non-finite '
              f'position / covariance dropped')
        imgs.update(gi); spi.update(gs)
    ids = set()
    for df in spi.values():
        ids.update(df.Gaia_id[df.Gaia_id > 0].tolist())
    n0 = len(gaia_catalog)
    missing = ids - set(gaia_catalog.Gaia_id.tolist())
    if missing:
        print(f'  telescope mode: {len(missing)} ground-detected Gaia ids are not in the Gaia tables (or were cut by the domain rule): '
              f'their detections cannot enter (e.g. {sorted(missing)[:5]})')
    gaia_catalog = gaia_catalog[gaia_catalog.Gaia_id.isin(ids)].reset_index(drop=True)
    cat = set(gaia_catalog.Gaia_id.tolist()); empty_imgs = []
    for n in list(spi):
        df = spi[n]; k = df.Gaia_id.isin(cat).to_numpy()
        if not k.any():
            empty_imgs.append(n); spi.pop(n); imgs.pop(n, None)
        elif not k.all():
            spi[n] = df[k].reset_index(drop=True)
    if empty_imgs:
        print(f'  telescope mode: {len(empty_imgs)} image(s) without a catalogue star dropped: {empty_imgs[:8]}{" ..." if len(empty_imgs) > 8 else ""}')
    if not spi:
        raise RuntimeError(f'{field_name}: telescope mode: no ground image with a catalogue star')
    print(f'  telescope mode: {len(spi)} images, {len(gaia_catalog):,} Gaia stars observed (of {n0:,} in the tables)')
    return imgs, spi, gaia_catalog, build_index_maps(spi, gaia_catalog)
