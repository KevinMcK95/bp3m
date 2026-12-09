"""
QSO anchor vetting: cross-match Gaia qso_candidates against Quaia and MILLIQUAS,
then apply a 3-sigma astrometric consistency cut using scaled Gaia covariance.

Pipeline
--------
1. Load per-field qso_candidates CSV (from download_gaia_qso_candidates).
2. Load main Gaia CSV filtered to in_qso_candidates=True for astrometry.
3. Quaia cross-match by int64 source_id.
4. MILLIQUAS cross-match by RA/Dec (SkyCoord KD-tree, default radius 1.5 arcsec).
5. 3-sigma Mahalanobis cut on (pmra, pmdec, parallax) vs secular aberration
   prediction + zero parallax, using BP3M-scaled Gaia covariance.
6. Save {field_dir}/Gaia/{field}_qso_anchors.csv and print step-by-step counts.

Output CSV columns (superset of qso_candidates + new flags):
    quaia_match          bool   — matched in Quaia by source_id
    quaia_z              float  — Quaia photometric redshift (NaN if no match)
    milliquas_match      bool   — matched in MILLIQUAS by position
    milliquas_sep_arcsec float  — separation to nearest MILLIQUAS source (arcsec)
    milliquas_z          float  — MILLIQUAS redshift (NaN if no match)
    milliquas_type       str    — MILLIQUAS TYPE code (e.g. 'Q')
    milliquas_gaia_pos   bool   — MILLIQUAS position from Gaia EDR3 ('G' in COMMENT)
    catalog_match        bool   — quaia OR milliquas OR gaia_crf_source
    has_5p_solution      bool   — Gaia 5/6p solution (pmra/pmdec/parallax finite)
    chi2_astrometric     float  — Mahalanobis distance sqrt(chi2) vs aberration+0-plx
    astrometric_pass     bool   — chi2_astrometric < sigma_cut (or False if no 5p)
    is_qso_anchor        bool   — catalog_match AND astrometric_pass

Note on MILLIQUAS-only sources (too faint for Gaia):
    MILLIQUAS contains QSOs with no Gaia source_id.  These may be visible in
    HST images as unmatched detections.  They are NOT handled here (this module
    only vets Gaia-detected sources); future work should match MILLIQUAS directly
    to HST source catalogs for additional Gaia-free anchors.
"""

from __future__ import annotations

from bp3m.gaia_release import subdir as _gaia_subdir   # 12-02: <field>/Gaia (DR3) or <field>/Gaia_dr4 (DR4)
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from ..astro_utils import GAIA_SYS_DICT
from .secular_aberration import secular_aberration_pm

# Astrometric solution type flags (mirrors solver.py logic)
_MULT = {'5p': GAIA_SYS_DICT['mult_5p'], '6p': GAIA_SYS_DICT['mult_6p']}
_PM_SYS   = GAIA_SYS_DICT['pm_sys_err']    # mas/yr
_PLX_SYS  = GAIA_SYS_DICT['parallax_sys_err']  # mas


# ── Public entry point ────────────────────────────────────────────────────────

def qso_anchors_path(
    gaia_dir: "Path | str",
    field_name: str,
    ra: float,
    dec: float,
    search_width: float,
    search_height: float,
) -> Path:
    """Return the canonical parameterised path for a qso_anchors CSV (suffix _zpl21 when the Gaia model applies the
    Lindegren+21 parallax zero point: anchors vetted on corrected parallaxes are kept apart from legacy ones)."""
    return (Path(gaia_dir) /
            f"{field_name}_ra{ra:.4f}_dec{dec:+.4f}"
            f"_w{search_width:.4f}_h{search_height:.4f}_qso_anchors{anchors_tag()}.csv")


def anchors_tag() -> str:
    from ..gaia_model import current
    return '_zpl21' if current().zp == 'l21' else ''


def find_qso_anchors(gaia_dir: "Path | str", field_name: str,
                     ra: float | None = None, dec: float | None = None,
                     search_width: float | None = None,
                     search_height: float | None = None) -> "Path | None":
    """Return the best qso_anchors CSV path for a field.

    When ra/dec/search_width/search_height are given, returns the exact
    parameterised path (whether or not it exists yet).  Otherwise globs
    for all matching files and returns the most recently modified one.
    """
    gaia_dir = Path(gaia_dir)
    if all(v is not None for v in [ra, dec, search_width, search_height]):
        return qso_anchors_path(gaia_dir, field_name, ra, dec,
                                search_width, search_height)
    matches = sorted(gaia_dir.glob(f"{field_name}_*_qso_anchors{anchors_tag()}.csv"),
                     key=lambda p: p.stat().st_mtime)
    if matches:
        return matches[-1]
    # Legacy flat name fallback
    legacy = gaia_dir / f"{field_name}_qso_anchors{anchors_tag()}.csv"
    return legacy if legacy.exists() else None


def vet_qso_candidates(
    field_name: str,
    output_dir: "Path | str",
    ra: float | None = None,
    dec: float | None = None,
    search_width: float | None = None,
    search_height: float | None = None,
    lib_dir: "Path | None" = None,
    search_radius_arcsec: float = 1.5,
    sigma_cut: float = 3.0,
    force_rerun: bool = False,
) -> "pd.DataFrame | None":
    """Vet Gaia qso_candidates for use as astrometric anchors.

    Reads qso_candidates CSV and the main Gaia CSV from the field's Gaia/
    directory.  Requires Quaia and/or MILLIQUAS in lib_dir/qso_catalogs/;
    sources with no external catalog match are excluded.

    Parameters
    ----------
    field_name, output_dir
        Same as used for download_gaia / run_cross_match.
    ra, dec, search_width, search_height
        Search-box parameters used to construct the parameterised output
        filename ``{field}_ra{ra}_dec{dec}_w{sw}_h{sh}_qso_anchors.csv``.
        When not provided (backward-compatibility), the legacy flat name
        ``{field}_qso_anchors.csv`` is used instead.
    lib_dir
        BP3M library directory (from bp3m-setup); None = lib_dir of
        $BP3M_HOME/config.toml.  Quaia and MILLIQUAS must both be there
        (FileNotFoundError otherwise; 11-02: vetting without them silently
        dropped the catalog match to CRF3 only).
    search_radius_arcsec
        MILLIQUAS positional match radius.  Sources flagged as having Gaia
        EDR3 positions ('G' in MILLIQUAS COMMENT) use half this radius.
    sigma_cut
        Mahalanobis distance threshold for (pmra, pmdec, parallax) vs the
        secular aberration + zero-parallax expectation.
    force_rerun
        Re-run even if qso_anchors.csv already exists.

    Returns
    -------
    DataFrame or None
        The vetted QSO anchor catalog with is_qso_anchor column, or None if
        the qso_candidates CSV has no rows.  A missing candidates CSV for the
        box (or, without box parameters, not exactly one candidates CSV) is a
        FileNotFoundError: never another box's candidates (11-02: the old
        most-recent-file fallback saved foreign anchors under the box's name).
    """
    output_dir = Path(output_dir)
    gaia_dir   = output_dir / field_name / _gaia_subdir()
    from bp3m import gaia_release as _gr
    if _gr.current().name == 'dr4':
        # 12-03 (user): the DR4 quasar rule (bp3m.gaia_quality.qso_mask_dr4, spec q0 §4) -- Gaia-CRF4 ids, no RUWE.
        return _vet_qso_dr4(field_name, output_dir, gaia_dir, ra, dec, search_width, search_height, lib_dir,
                            search_radius_arcsec, sigma_cut, force_rerun)
    if _gr.current().name != 'dr3':
        raise SystemExit(f"QSO vetting on Gaia {_gr.current().name.upper()} is not implemented")

    _have_coords = all(v is not None for v in [ra, dec, search_width, search_height])
    if _have_coords:
        out_path = qso_anchors_path(gaia_dir, field_name, ra, dec,
                                    search_width, search_height)
    else:
        out_path = gaia_dir / f"{field_name}_qso_anchors{anchors_tag()}.csv"

    if not force_rerun and out_path.exists():
        print(f"[QSO vetting] Loading cached: {out_path.name}")
        return pd.read_csv(out_path, dtype={'source_id': 'int64'})

    lib_dir = _resolve_lib_dir(lib_dir)

    # ── Load qso_candidates CSV ───────────────────────────────────────────────
    if _have_coords:
        _cand_name = (f"{field_name}_ra{ra:.4f}_dec{dec:+.4f}"
                      f"_w{search_width:.4f}_h{search_height:.4f}_qso_candidates.csv")
        _cand_path = gaia_dir / _cand_name
        if not _cand_path.exists():
            raise FileNotFoundError(f"[QSO vetting] no qso_candidates for this box: {_cand_path} "
                                    f"(download it; another box's candidates are never used)")
    else:
        _cands = sorted(gaia_dir.glob("*_qso_candidates.csv"))
        if len(_cands) != 1:
            raise FileNotFoundError(f"[QSO vetting] {len(_cands)} qso_candidates CSVs in {gaia_dir}: without the box "
                                    f"parameters exactly one is required")
        _cand_path = _cands[0]
    qso_df = pd.read_csv(_cand_path, dtype={'source_id': 'int64'})
    print(f"\n[QSO vetting] Starting with {len(qso_df)} Gaia qso_candidates")
    if len(qso_df) == 0:
        # SkyCoord.match_to_catalog_sky on an empty source list raises
        # "index 0 is out of bounds"; nothing to vet, so stop here.
        print("[QSO vetting] No qso_candidates in the field — skipping.")
        return None

    # ── Load main Gaia CSV for astrometry ─────────────────────────────────────
    gaia_astro = _load_gaia_astrometry(gaia_dir)

    # ── Quaia cross-match ─────────────────────────────────────────────────────
    qso_df = _match_quaia(qso_df, lib_dir / 'qso_catalogs' / 'quaia_G20.5.fits')

    n_quaia = qso_df['quaia_match'].sum()
    print(f"  After Quaia match (by source_id):       {n_quaia} / {len(qso_df)}")

    # ── MILLIQUAS cross-match ─────────────────────────────────────────────────
    qso_df = _match_milliquas(qso_df, lib_dir / 'qso_catalogs' / 'milliquas.fits', search_radius_arcsec)

    n_mq = qso_df['milliquas_match'].sum()
    print(f"  After MILLIQUAS match (RA/Dec ≤{search_radius_arcsec:.1f}\"): "
          f"{n_mq} / {len(qso_df)}")

    # ── Catalog match flag ────────────────────────────────────────────────────
    crf = qso_df.get('gaia_crf_source', pd.Series(False, index=qso_df.index))
    qso_df['catalog_match'] = (
        qso_df['quaia_match'].astype(bool) | qso_df['milliquas_match'].astype(bool)
        | crf.fillna(False).astype(bool)
    )
    n_cat = qso_df['catalog_match'].sum()
    print(f"  Catalog match (Quaia OR MILLIQUAS OR CRF3): {n_cat} / {len(qso_df)}")

    # ── Astrometric consistency cut ───────────────────────────────────────────
    qso_df = _astrometric_cut(qso_df, gaia_astro, sigma_cut)
    n_5p   = qso_df['has_5p_solution'].sum()
    n_pass = qso_df['astrometric_pass'].sum()
    print(f"  5/6p Gaia solutions:                    {n_5p} / {len(qso_df)}")
    print(f"  Astrometric pass (Mahal < {sigma_cut}σ):        "
          f"{n_pass} / {n_5p} (of 5/6p sources)")

    # ── Final flag ────────────────────────────────────────────────────────────
    qso_df['is_qso_anchor'] = qso_df['catalog_match'] & qso_df['astrometric_pass']
    n_anchor = qso_df['is_qso_anchor'].sum()
    print(f"  QSO anchors (catalog match AND astrom pass): {n_anchor} / {len(qso_df)}")

    qso_df.to_csv(out_path, index=False)
    print(f"  Saved: {out_path.name}  ({n_anchor} anchors)")

    return qso_df


# ── Internal helpers ──────────────────────────────────────────────────────────

def _vet_qso_dr4(field_name, output_dir, gaia_dir, ra, dec, search_width, search_height, lib_dir, search_radius_arcsec,
                 sigma_cut, force_rerun):
    """Gaia DR4 QSO anchors (user 12-03: "If we have a DR4 quasar rule, then we should use it").
    Quasars = the Gaia-CRF4 sources of the field's DR4 cone (QsoCandidates.gaia_crf_source = true, DR4 sidecar), read through the
    one DR4 reader (bp3m.gaia_quality.read_gaia_csv: q0 annotation with is_qso).  catalog_match = CRF4 membership (spec q0 §4:
    is_qso = Gaia-CRF4 ids; Quaia is keyed by DR3 source_id and is NOT used on DR4 -- quaia_match False; MILLIQUAS is matched by
    position for information only).  Anchor = q0 quasar rule (qso_mask_dr4: full row, ipd_gof_harmonic_amplitude < 0.2,
    astrometric_gof_al < 3; no RUWE, no Eq. 44, no stellar C*) AND the same 3-sigma astrometric consistency cut as DR3 (secular
    aberration, zero parallax on the release's corrected parallax, BP3M Gaia error model of the run).  Hard errors: no DR4 cone /
    sidecar for the box."""
    from bp3m import gaia_quality as GQ
    from ..gaia_model import override_files as _gaia_override
    if all(v is not None for v in [ra, dec, search_width, search_height]):
        out_path = qso_anchors_path(gaia_dir, field_name, ra, dec, search_width, search_height)
        stem = f"{field_name}_ra{ra:.4f}_dec{dec:+.4f}_w{search_width:.4f}_h{search_height:.4f}_G"
    else:
        out_path = gaia_dir / f"{field_name}_qso_anchors{anchors_tag()}.csv"; stem = None
    if not force_rerun and out_path.exists():
        print(f"[QSO vetting DR4] Loading cached: {out_path.name}")
        return pd.read_csv(out_path, dtype={'source_id': 'int64'})
    if _gaia_override():           # the run's Gaia-model copies (e.g. the DR4 tpb parallax copy): vet on the values every stage uses
        paths = [Path(p) for p in _gaia_override()]
    else:
        paths = [p for p in sorted(gaia_dir.glob("*_G*_gaia.csv")) if 'qso' not in p.name and 'galaxy' not in p.name
                 and (stem is None or p.name.startswith(stem))]
    if not paths:
        raise FileNotFoundError(f"[QSO vetting DR4] no DR4 Gaia cone for {field_name} in {gaia_dir}" + (f" (box {stem}*)" if stem else ''))
    G = pd.concat([GQ.read_gaia_csv(p, dtype={'source_id': np.int64}, what='QSO vetting DR4') for p in paths], ignore_index=True)
    G = G.drop_duplicates('source_id').reset_index(drop=True)
    if 'zp_tpb' not in G.columns:       # raw cone: the DR4 interim parallax correction (parallax - tentative_parallax_bias), as the
        plx = G['parallax'].to_numpy(float); z = G['tentative_parallax_bias'].to_numpy(float)   # cross-match / alignment
        if (np.isfinite(plx) & ~np.isfinite(z)).any():
            raise SystemExit(f"[QSO vetting DR4] {int((np.isfinite(plx) & ~np.isfinite(z)).sum())} rows with a parallax but no "
                             f"tentative_parallax_bias")
        G['parallax'] = plx - np.where(np.isfinite(z), z, 0.0)
    crf = GQ.is_qso_dr4(G, 'QSO vetting DR4')
    q = G[crf].reset_index(drop=True)
    print(f"\n[QSO vetting DR4] {len(q)} Gaia-CRF4 quasars in {', '.join(p.name for p in paths)}")
    if len(q) == 0:
        print("[QSO vetting DR4] No CRF4 quasars in the field -- skipping.")
        return None
    rule = GQ.qso_mask_dr4(q, 'QSO vetting DR4')
    print(f"  q0 quasar rule (full row, ipd_gof < 0.2, gof_al < 3): {int(rule.sum())} / {len(q)}"
          + (f"  (fails: {q.loc[~rule, 'q0_reason'].value_counts().to_dict()})" if (~rule).any() else ''))
    keep = ['source_id', 'ra', 'dec', 'gmag', 'bp_rp', 'ref_epoch', 'gaia_crf_source', 'q0_sol', 'q0_astrom_ok', 'q0_reason',
            'phot_class', 'z_cstar', 'q0_phot_class', 'q0_z_cstar', 'n10', 'n10_56', 'beta', 'ipd_gof_harmonic_amplitude',
            'astrometric_gof_al', 'classprob_dsc_combmod_quasar']
    qso_df = q[[c for c in keep if c in q.columns]].copy()
    qso_df['gaia_crf_source'] = True
    qso_df['q0_qso_rule'] = rule
    qso_df['quaia_match'] = False                 # Quaia is keyed by DR3 source_id: not used on DR4
    qso_df['quaia_z'] = np.nan
    lib = _resolve_lib_dir(lib_dir)
    qso_df = _match_milliquas(qso_df, lib / 'qso_catalogs' / 'milliquas.fits', search_radius_arcsec)
    print(f"  MILLIQUAS (information only) <= {search_radius_arcsec:.1f}\": {int(qso_df['milliquas_match'].sum())} / {len(qso_df)}")
    qso_df['catalog_match'] = True                # spec q0 §4: is_qso = Gaia-CRF4
    astro = q[rule].copy()
    astro['astrometric_params_solved'] = 95       # every q0 'full' DR4 row is a 6p-type solution (the DR4 error model branch)
    qso_df = _astrometric_cut(qso_df, astro, sigma_cut)
    qso_df['has_5p_solution'] = qso_df['has_5p_solution'].astype(bool) & qso_df['q0_qso_rule'].astype(bool)
    qso_df['astrometric_pass'] = qso_df['astrometric_pass'].astype(bool) & qso_df['has_5p_solution']
    qso_df['is_qso_anchor'] = qso_df['q0_qso_rule'] & qso_df['astrometric_pass']
    qso_df['gaia_release'] = 'dr4'
    qso_df['gaia_quality_rule'] = GQ.RULE_ID
    print(f"  Astrometric pass (Mahal < {sigma_cut} sigma): {int(qso_df['astrometric_pass'].sum())} / {int(qso_df['has_5p_solution'].sum())}")
    print(f"  QSO anchors (CRF4 & q0 quasar rule & astrom pass): {int(qso_df['is_qso_anchor'].sum())} / {len(qso_df)}")
    qso_df.to_csv(out_path, index=False)
    print(f"  Saved: {out_path.name}")
    return qso_df


def _resolve_lib_dir(lib_dir: "Path | str | None") -> Path:
    """lib_dir, else the lib_dir of $BP3M_HOME/config.toml; Quaia and MILLIQUAS must both be in its qso_catalogs/."""
    if lib_dir is None:
        import re
        from ..setup import _bp3m_home
        cfg = _bp3m_home() / "config.toml"
        m = re.search(r'^lib_dir\s*=\s*["\']([^"\']+)["\']', cfg.read_text(), re.MULTILINE) if cfg.exists() else None
        if m is None:
            raise FileNotFoundError(f"[QSO vetting] no lib_dir given and none in {cfg}: Quaia / MILLIQUAS required")
        lib_dir = m.group(1)
    lib_dir = Path(lib_dir)
    missing = [f for f in ('quaia_G20.5.fits', 'milliquas.fits') if not (lib_dir / 'qso_catalogs' / f).exists()]
    if missing:
        raise FileNotFoundError(f"[QSO vetting] {', '.join(missing)} missing from {lib_dir / 'qso_catalogs'}")
    return lib_dir


def _load_gaia_astrometry(gaia_dir: Path) -> "pd.DataFrame | None":
    """Load the main Gaia CSV (non-qso/galaxy files) filtered to in_qso_candidates."""
    from ..gaia_model import override_files as _gaia_override
    if _gaia_override():           # a Gaia-model arm (e.g. the L21 zero-point copy): vet on the values every stage uses
        paths = [Path(p) for p in _gaia_override()]
    else:
        paths = [p for p in sorted(gaia_dir.glob("*_G*.csv"))
                 if 'qso' not in p.name and 'galaxy' not in p.name]
    if not paths:
        return None
    dfs = [pd.read_csv(p, dtype={'source_id': 'int64'}) for p in paths]
    df  = pd.concat(dfs, ignore_index=True)
    # Keep only potential QSOs to save memory during chi2 computation.
    # Older Gaia CSVs store this flag as 0/1 ints and newer ones as bools;
    # concatenating them gives a non-bool Series, which pandas would use as
    # COLUMN LABELS rather than a row mask ("None of [Index([0, 0, ...])]
    # are in the [columns]"), so coerce to a plain boolean array first.
    if 'in_qso_candidates' in df.columns:
        mask = df['in_qso_candidates'].fillna(False).astype(bool).to_numpy()
        df = df[mask]
    return df


def _match_quaia(qso_df: pd.DataFrame, quaia_path: Path) -> pd.DataFrame:
    """Cross-match by int64 source_id.  Always preserves int64 precision."""
    from astropy.io import fits
    with fits.open(quaia_path) as h:
        q_ids  = h[1].data['source_id'].astype(np.int64)
        q_z    = h[1].data['redshift_quaia'].astype(float)

    q_id_set = dict(zip(q_ids, q_z))   # source_id → redshift

    qso_df = qso_df.copy()
    qso_df['quaia_match'] = qso_df['source_id'].isin(q_id_set)
    qso_df['quaia_z']     = qso_df['source_id'].map(q_id_set)
    return qso_df


def _match_milliquas(
    qso_df: pd.DataFrame,
    mq_path: Path,
    search_radius_arcsec: float,
) -> pd.DataFrame:
    """Cross-match by RA/Dec using astropy SkyCoord (builds KD-tree internally)."""
    from astropy.io import fits
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    with fits.open(mq_path) as h:
        mq_ra      = h[1].data['RA'].astype(float)
        mq_dec     = h[1].data['DEC'].astype(float)
        mq_z       = h[1].data['Z'].astype(float)
        mq_type    = np.array([s.strip() for s in h[1].data['TYPE']])
        mq_comment = np.array([s.strip() for s in h[1].data['COMMENT']])

    mq_gaia_pos = np.array(['G' in c for c in mq_comment])

    cat_sc = SkyCoord(ra=mq_ra * u.deg, dec=mq_dec * u.deg)
    src_sc = SkyCoord(ra=qso_df['ra'].values * u.deg,
                      dec=qso_df['dec'].values * u.deg)

    idx, sep, _ = src_sc.match_to_catalog_sky(cat_sc)
    sep_arcsec  = sep.arcsec

    # Use half radius for sources with Gaia EDR3 positions (sub-arcsec accuracy)
    max_sep = np.where(mq_gaia_pos[idx],
                       search_radius_arcsec * 0.5,
                       search_radius_arcsec)
    matched = sep_arcsec <= max_sep

    qso_df = qso_df.copy()
    qso_df['milliquas_match']      = matched
    qso_df['milliquas_sep_arcsec'] = sep_arcsec
    qso_df['milliquas_z']          = np.where(matched, mq_z[idx].astype(float), np.nan)
    qso_df['milliquas_type']       = np.where(matched, mq_type[idx], '')
    qso_df['milliquas_gaia_pos']   = np.where(matched, mq_gaia_pos[idx], False)
    return qso_df


def _astrometric_cut(
    qso_df: pd.DataFrame,
    gaia_astro: "pd.DataFrame | None",
    sigma_cut: float,
) -> pd.DataFrame:
    """Add has_5p_solution, chi2_astrometric, astrometric_pass columns.

    The expected (pmra, pmdec, parallax) = (secular_aberration, 0).
    Covariance is scaled as in BP3M's solver (GAIA_SYS_DICT).
    For sources without a 5p/6p solution, astrometric_pass = False.
    """
    qso_df = qso_df.reset_index(drop=True).copy()
    qso_df['has_5p_solution']    = False
    qso_df['chi2_astrometric']   = np.nan
    qso_df['astrometric_pass']   = False

    if gaia_astro is None or len(gaia_astro) == 0:
        print("  WARNING: no Gaia astrometry loaded — astrometric cut skipped")
        return qso_df

    # Merge astrometry into qso_df
    astro_cols = ['source_id', 'pmra', 'pmdec', 'parallax',
                  'pmra_error', 'pmdec_error', 'parallax_error',
                  'pmra_pmdec_corr', 'parallax_pmra_corr', 'parallax_pmdec_corr',
                  'astrometric_params_solved']
    astro_cols = [c for c in astro_cols if c in gaia_astro.columns]
    astro_sub = (gaia_astro[astro_cols]
                 .drop_duplicates(subset=['source_id'])
                 .reset_index(drop=True))
    merged = qso_df.reset_index(drop=True).merge(
        astro_sub.rename(columns={'source_id': '_sid'}),
        left_on='source_id', right_on='_sid', how='left'
    ).drop(columns=['_sid'], errors='ignore')

    # 5p/6p: astrometric_params_solved ∈ {31 (5p), 95 (6p)} → both have PM+plx
    aps   = merged.get('astrometric_params_solved', pd.Series(np.nan, index=merged.index))
    is_5p = aps.isin([31])
    is_6p = aps.isin([95])
    has_5p = (is_5p | is_6p) & merged['pmra'].notna() & merged['parallax'].notna()

    merged_5p = merged[has_5p].copy()

    if len(merged_5p) == 0:
        qso_df['has_5p_solution'] = False
        return qso_df

    # Secular aberration prediction (mas/yr) for each source
    pmra_aberr_mas, pmdec_aberr_mas = secular_aberration_pm(
        merged_5p['ra'].values, merged_5p['dec'].values
    )
    pmra_aberr_mas  /= 1000.0   # µas/yr → mas/yr
    pmdec_aberr_mas /= 1000.0

    # Build per-source 3×3 scaled covariance for (pmra, pmdec, parallax)
    pmra_e = merged_5p['pmra_error'].values
    pdec_e = merged_5p['pmdec_error'].values
    plx_e  = merged_5p['parallax_error'].values

    corr_pp  = merged_5p.get('pmra_pmdec_corr',   pd.Series(0.0, index=merged_5p.index)).fillna(0).values
    corr_rp  = merged_5p.get('parallax_pmra_corr', pd.Series(0.0, index=merged_5p.index)).fillna(0).values
    corr_dp  = merged_5p.get('parallax_pmdec_corr',pd.Series(0.0, index=merged_5p.index)).fillna(0).values

    # C_raw[i] = 3×3 covariance (pmra, pmdec, parallax)
    n = len(merged_5p)
    C = np.zeros((n, 3, 3))
    C[:, 0, 0] = pmra_e ** 2
    C[:, 1, 1] = pdec_e ** 2
    C[:, 2, 2] = plx_e  ** 2
    C[:, 0, 1] = C[:, 1, 0] = corr_pp * pmra_e * pdec_e
    C[:, 0, 2] = C[:, 2, 0] = corr_rp * pmra_e * plx_e
    C[:, 1, 2] = C[:, 2, 1] = corr_dp * pdec_e * plx_e

    # Gaia error model (multipliers + floor) from the shared implementation (bp3m.gaia_model), as the solver.
    from ..gaia_model import inflate
    _six = is_6p[has_5p].values
    _g = merged_5p['phot_g_mean_mag'].to_numpy(float) if 'phot_g_mean_mag' in merged_5p.columns else (
         merged_5p['gmag'].to_numpy(float) if 'gmag' in merged_5p.columns else None)
    from ..gaia_model import d4k_status_of as _d4s
    inflate(C, _six, ~_six, gmag=_g, idx=(None, None, 0, 1, 2), d4k_status=_d4s(merged_5p))

    # Mahalanobis distance
    delta = np.column_stack([
        merged_5p['pmra'].values  - pmra_aberr_mas,
        merged_5p['pmdec'].values - pmdec_aberr_mas,
        merged_5p['parallax'].values,    # expected = 0
    ])
    try:
        C_inv = np.linalg.inv(C)
    except np.linalg.LinAlgError:
        C_inv = np.array([np.linalg.pinv(C[i]) for i in range(n)])

    chi2_3d  = np.einsum('ni,nij,nj->n', delta, C_inv, delta)
    mahal    = np.sqrt(np.maximum(chi2_3d, 0.0))

    # Write results back to qso_df using the matched index
    idx_5p = merged_5p.index  # labels in merged (which has same index as qso_df after merge)
    qso_df.loc[idx_5p, 'has_5p_solution']  = True
    qso_df.loc[idx_5p, 'chi2_astrometric'] = mahal
    qso_df.loc[idx_5p, 'astrometric_pass'] = mahal < sigma_cut

    return qso_df
