"""j10i (12-12, v3_1211d): j10h for the jerr_v4 error model (roman_wfi_errmodel/6) -> camera schema roman_wfi_camera/6.  j10h (12-12): j10g with the jerr_v3 error model (roman_wfi_errmodel/5: robust binned fit, 3-knot piecewise-linear k(m) clamped; per-cell knots) -> camera schema roman_wfi_camera/5 (PRODUCT_SCHEMA_v5.md).  j10g (12-11): j10f + the error model loaded with jerr_v2.load (k_interp must be the continuous rule) and errmodel.k_interp in the product.  j10f (12-11): schema v4 (PRODUCT_SCHEMA_v4.md): j10d with weights from the jerr error model (--errmodel gates/errmodel_<v>.json,
must be the model the camera was fitted with; --errmodel_stability <pass-3 refit csv>), error-model product = that model (roman_wfi_errmodel/4).
usage: j10f_product.py <ver> <tag> <gtag1,..> --errmodel gates/errmodel_<v>.json [--errmodel_stability gates/<csv>] [--ladder aff].  j10d (12-11): j10c + e1_reference.mode (cfg.e1_mode; sixp = per-SCA 6p part of e1ref, coefficients shipped) and the check file evaluated with the same e1 term.  j10c (12-11): schema v3 (PRODUCT_SCHEMA_v3.md): jsolve_v3 evaluator (coll, colg, mag_pin_filters), bright_cut, fixed weight floor,
error model per TEST set for REPORTING ONLY, gates from several TEST sets (<gtag> = comma list) + the 12-08 hold-out gate gates/holdout_<tag>.json.
usage: j10c_product.py <ver> <tag> <gtag1,gtag2,..> [--ladder aff].  j10b text: write the versioned product (PRODUCT_SCHEMA_v2.md) from a CAL build out/<tag>.json and a gate run gates/<gtag>:
product/roman_wfi_camera_<ver>.json, product/roman_wfi_errmodel_<ver>.json, product/jsolve_<ver>.py, product/roman_wfi_<ver>.py,
product/e1ref_<ver>.npz, product/check_<ver>.parquet (random inputs + expected dx, dy from camera_dpix incl. e1ref).
usage: j10_product.py <ver> <tag> <gtag> [--ladder aff]; never overwrites; provisional = true."""
import sys, json, hashlib, shutil, datetime
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jsolve_v3 as jsolve, roman_wfi as RW

RUN = Path(__file__).resolve().parent.parent
CALD = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/roman/cal')
EXPO = ('aff', 'aff2', 'scaoff', 'scalin')
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    A = sys.argv; ver, tag, gtags = A[1], A[2], A[3].split(',')
    lad = A[A.index('--ladder') + 1] if '--ladder' in A else 'aff'
    od = RUN / 'product'; od.mkdir(exist_ok=True)
    cj = od / f'roman_wfi_camera_{ver}.json'
    if cj.exists(): raise SystemExit(f'{cj} exists')
    c = json.load(open(RUN / 'out' / f'{tag}.json')); T = np.asarray(c['theta'])
    blocks, theta = [], []
    for b, s0, n in c['blocks']:
        if b in EXPO: continue
        blocks.append([b, len(theta), n]); theta += T[s0:s0 + n].tolist()
    # frozen evaluator + Roman module + e1 reference
    for src, dst in ((Path(jsolve.__file__), od / f'jsolve_{ver}.py'), (Path(RW.__file__), od / f'roman_wfi_{ver}.py'),
                     (RUN / 'e1ref' / f'{RW.E1REF}.npz', od / f'e1ref_{ver}.npz')):
        shutil.copy2(src, dst)
    # training datasets + split files
    tr = []
    for s in c['sets']:
        X = pd.read_parquet(RUN / 'match' / f'{s}_rows.parquet', columns=['dataset', 'expkey'])
        E = pd.read_parquet(RUN / 'match' / f'{s}_exp.parquet'); cal = set(E.expkey[E.role == 'CAL'])
        tr += sorted(X.dataset[X.expkey.isin(cal)].unique().tolist())
    splits = sorted([p for p in CALD.glob('SPLIT_*_1209*.csv')] + [p for p in CALD.glob('SPLIT_1209*README*.txt')] + [CALD / 'SPLIT_Q_1210.csv', CALD / 'SPLIT_1210_README.txt'])
    hold = sorted(CALD.glob('HOLDOUT_lmc_hst_test_1208_wcs_confirmed*.csv'))
    # per-SCA references from the training catalogues' exposure tables
    refs = {}
    inv = pd.concat([pd.read_parquet(RUN / 'inventory' / 'inventory_1209.parquet'), pd.read_parquet(RUN / 'inventory' / 'inventory_1209b_M13extra.parquet')], ignore_index=True)
    inv = inv[inv.dataset.isin(tr)] if 'dataset' in inv else inv
    for d in range(1, RW.N_SCA + 1):
        sub = inv[inv.det.astype(str) == f'WFI{d:02d}'] if 'det' in inv else inv.iloc[:0]   # 12-11 fix: inventory det is 'WFIxx' (j10b/j10c compared to int -> all unsupported)
        refs[f'WFI{d:02d}'] = dict(bam={RW.BAM_BASE: 'base', **{k: v for k, v in RW.BAM_DELTA.items()}},
                                   reference_files={col: sorted(sub[col].dropna().astype(str).unique().tolist()) for col in sub.columns
                                                    if any(t in col.lower() for t in ('distortion', 'epsf', 'psf', 'bam'))},
                                   supported=bool(len(sub)))
    EMP = A[A.index('--errmodel') + 1]; EMS = A[A.index('--errmodel_stability') + 1] if '--errmodel_stability' in A else None
    import jerr_v4; em = jerr_v4.load(RUN / EMP)                       # j10i: refuses anything but roman_wfi_errmodel/6 (jerr_v4.SCHEMA, K_INTERP)
    if em.get('schema') != 'roman_wfi_errmodel/6': raise SystemExit(f'{EMP}: not a roman_wfi_errmodel/6 model')
    if c['cfg'].get('errmodel', {}).get('sha256') != sha(RUN / EMP): raise SystemExit(f'{EMP} is not the error model the camera {tag} was fitted with')
    gs = {gt: json.load(open(RUN / 'gates' / f'{gt}.json')) for gt in gtags}
    hj = RUN / 'gates' / f'holdout_{tag}.json'; hg = json.load(open(hj))
    if not hg['pass']: raise SystemExit(f'{hj}: hold-out gate failed')
    cf = c['cfg']; E1M = cf.get('e1_mode', 'full')
    prod = dict(schema='roman_wfi_camera/6', version=ver, provisional=True, created=datetime.datetime.now().isoformat(timespec='seconds'),
                provenance_pin=c['provenance_pin'], gaia_model=dict(text=c['gaia_model'], epoch=2017.5, reference_domain_cut=True,
                                                                     calibrators="d4k_status=='d4k' & q0 cal"),
                training=dict(sets=c['sets'], role='CAL', datasets=tr, n_rows=c['n_rows'], n_used=c['n_used'], build=tag,
                              sampling=c.get('sampling'), extract_thinning=c.get('extract_thinning')),
                split_files=[dict(path=str(p), sha256=sha(p)) for p in splits], holdout=[dict(path=str(p), sha256=sha(p)) for p in hold],
                references=refs, baseline=c['baseline'], cfg=c['cfg'], blocks=blocks, theta=theta,
                magb=dict(included='magb' in c['cfg']['terms'], knots=c['cfg'].get('magb_knots') if 'magb' in c['cfg']['terms'] else None,
                          note='per SCA x filter bright-end magnitude shift (schema v2 section 2); absent from blocks/theta when included=false'),
                colour_terms=dict(included=[t for t in ('coll', 'colg') if t in cf['terms']], colour=cf.get('colour'), c0=cf.get('c0'),
                                  clip=[cf.get('col_lo'), cf.get('col_hi')], prior_sigma_px_per_mag={t: cf.get('prior_sigma', {}).get(t, 0.03) for t in ('coll', 'colg')},
                                  gauge='coll: sum over the 18 SCAs = 0 per filter x axis', rule='rows without a colour (F087 or F146 missing) carry colour term 0; '
                                  'colour = per-star-key mean F087 - F146 over the loaded rows; fitted on all rows (Gaia and Roman-only)'),
                mag_pin=dict(filters=cf.get('mag_pin_filters', []), meaning='mag(u,v) columns of these filters pinned to 0 (term dropped)'),
                bright_cut=cf.get('bright_cut'),
                weights=dict(mode='errmodel', errmodel_file=f'roman_wfi_errmodel_{ver}.json', errmodel_version=em['version'],
                             rule='camera fit weights W = inv(M diag(V_x, V_y) M^T) (option B, user 12-12), V_axis = k_axis(m)^2 err_axis^2 + f_axis^2 + b_axis^2 g(m_read1) [px^2] per SCA x filter x '
                                  'row class (gaia/self x col/nocol); f^2 is the TOTAL zero-lag excess and contains the within-image kernel K(0) = s1^2 + s2^2; cross-star kernel NOT in the weights (see errmodel.kernel)',
                             stability=(dict(file=EMS, sha256=sha(RUN / EMS)) if EMS else None)),
                holdout_gate=dict(path=str(hj.relative_to(RUN)), sha256=sha(hj), json=hg),
                e1_reference=dict(c.get('e1_reference', {}), mode=E1M, file=f'e1ref_{ver}.npz', sha256=sha(od / f'e1ref_{ver}.npz'),
                                  sixp_coef_px=({f'WFI{d:02d}': RW.e1ref_sixp_coef(d).tolist() for d in range(1, RW.N_SCA + 1)} if E1M == 'sixp' else None),
                                  sixp_rule='per-SCA least squares (1, u, v) per axis of e1ref_dpix on a 33 x 33 grid x, y in [4, 4083]; u = (x - 2043.5) / 2044; rows 1, u, v; columns dx, dy px'),
                gauge='camera blocks carry no focal-plane-wide 6p (cam at ref_filt, each fdel, e1 residual); the per-exposure affine is always fitted',
                per_exposure_model=dict(terms=lad.split(','), meaning='per-exposure ladder level adopted by the gates'),
                evaluator=dict(module=f'jsolve_{ver}.py', function='camera_dpix', sha256=sha(od / f'jsolve_{ver}.py'),
                               roman_module=f'roman_wfi_{ver}.py', sha256_roman=sha(od / f'roman_wfi_{ver}.py'),
                               e1=('dx += roman_wfi.e1ref_sixp_dpix(det, x, y) (per-SCA 6p part only) for BAM-0009 detections' if E1M == 'sixp' else 'dx += roman_wfi.e1ref_dpix(det, x, y) for BAM-0009 detections')),
                known_issues=['WFI07 hole (diag_wfi07_1209) masked in training', 'LMC M has no WFI16 data (all WFI16 M in the 12-08 hold-out)',
                              'M13 cells other than F146 split by dithers (one visit per filter/epoch at MAST)',
                              'camera spline edge behaviour (cam_nint) not separately gated', 'NGC 300 WFI13/14 PM offset (quick-look) not re-examined',
                              'old v0_1208g/g_cap: error_model dict overwritten by its description string (s04 bug); numbers from error_model_v0_1208g.csv',
                              'magnitude/colour terms carry no per-SCA constant offset (unobservable from Roman-internal matches)'],
                gates={gt: dict(path=f'gates/{gt}_cells.csv', sha256=sha(RUN / 'gates' / f'{gt}_cells.csv'), json=gs[gt]) for gt in gtags})
    # check file
    rng = np.random.default_rng(1); n = 2000
    det = rng.integers(1, RW.N_SCA + 1, n); x = rng.uniform(0, 4087, n); y = rng.uniform(0, 4087, n)
    fi = rng.integers(0, len(RW.FILTERS), n); mag = rng.uniform(14, 26, n); e1 = rng.random(n) < 0.3
    col = np.where(rng.random(n) < 0.5, rng.uniform(-0.5, 1.5, n), np.nan)
    phx, phy = x - np.round(x), y - np.round(y)
    tb = {b: theta[s0:s0 + nn] for b, s0, nn in blocks}
    dp = jsolve.camera_dpix(c['cfg'], tb, x, y, det - 1, fi, phx, phy, mag, col, e1)
    if e1.any(): dp[e1] += (RW.e1ref_sixp_dpix if E1M == 'sixp' else RW.e1ref_dpix)(det[e1], x[e1], y[e1])
    pd.DataFrame(dict(det=det, x=x, y=y, filt=np.array(RW.FILTERS)[fi], mag=mag, col=col, is_e1=e1, dx=dp[:, 0], dy=dp[:, 1])).to_parquet(od / f'check_{ver}.parquet', index=False)
    prod['check'] = dict(file=f'check_{ver}.parquet', sha256=sha(od / f'check_{ver}.parquet'), tolerance='1 µas')
    json.dump(prod, open(cj, 'w'), indent=1)
    emj = dict(em, version=ver, provisional=True, camera_version=ver, source=dict(file=EMP, version=em['version'], sha256=sha(RUN / EMP)),
               use='WEIGHTS of the camera fit and gates; BP3M: per-row V = k^2 raw_cov + floor^2 + b^2 g(m_read1) (detector px, x and y separate); within-image kernel (exposure x SCA) given separately; white part = V - K(0)')
    json.dump(emj, open(od / f'roman_wfi_errmodel_{ver}.json', 'w'), indent=1)
    print(cj)


if __name__ == '__main__':
    main()
