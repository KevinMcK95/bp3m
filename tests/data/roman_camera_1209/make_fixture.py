"""12-09: build the synthetic Roman camera product fixture for tests/test_roman_camera.py (run once; never overwrites).

Until the calibration ships product/check_<ver>.parquet, the reference values come from the CURRENT calibration evaluator
(calib_joint_1209/scripts/jsolve.py, imported read-only, no bytecode written) on a SYNTHETIC theta with the layout of the
development fit test1_L (cfg / blocks only; its numbers are superseded and not used) plus a colour block.  Files:
  camera_synth.json, errmodel_synth.json   product-schema v1 files (synthetic metadata)
  check_synth.parquet                      inputs + expected dx, dy [px] from jsolve.camera_dpix
usage: python make_fixture.py"""
import hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SRC = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209')
SPLIT_TEXT = 'dataset,role\nr_synth_wfi01_f146,CAL\n'          # test-time split file content (sha below)
HOLD_TEXT = 'dataset,role\nr_synth_hold_wfi01_f146,HOLDOUT\n'
ROMAN_STUB = '# synthetic frozen Roman module (test fixture)\n'


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    outs = [HERE / f for f in ('camera_synth.json', 'errmodel_synth.json', 'check_synth.parquet')]
    if any(o.exists() for o in outs):
        raise SystemExit(f'fixture exists: {[o.name for o in outs if o.exists()]}')
    js = SRC / 'scripts' / 'jsolve.py'
    spec = importlib.util.spec_from_file_location('jsolve_ref', js); J = importlib.util.module_from_spec(spec); spec.loader.exec_module(J)
    dev = json.loads((SRC / 'superseded' / 'test1_L.json').read_text())
    cfg = dict(dev['cfg']); cfg['terms'] = ['aff', 'cam', 'fdel', 'ph', 'mag', 'col', 'e1']
    cfg['col_knots'] = [-0.2, 0.15, 0.4, 0.7, 1.3]; cfg['c0'] = 0.4
    names = [t for t in cfg['terms'] if t != 'aff']
    c2 = dict(cfg, terms=names)
    des = J.Design(c2, 1, 18, cfg['filters'], True)
    rng = np.random.default_rng(20261209)
    scale = dict(cam=0.03, fdel=0.01, ph=0.005, mag=0.004, col=0.003, e1=0.02)
    theta, blocks = [], []
    for b, s0, n in des.blocks:
        blocks.append([b, s0, n]); theta.append(rng.normal(0, scale[b], n))
    theta = np.concatenate(theta)
    for b, s0, n in blocks:                                  # the ref-filter delta is pinned to 0 in the fit: keep the product honest
        if b == 'fdel':
            fi = cfg['filters'].index(cfg['ref_filt']); nfd = des.nfd
            for s in range(18):
                for ax in (0, 1):
                    a = s0 + ((s * len(cfg['filters']) + fi) * 2 + ax) * nfd; theta[a:a + nfd] = 0.0
    tb = {b: theta[s0:s0 + n] for b, s0, n in blocks}
    N = 4000
    sca = rng.integers(0, 18, N); fi = rng.integers(0, len(cfg['filters']), N)
    x = np.r_[rng.uniform(0, 4087.999, N - 8), [0, 4087.9, 0.5, 4087.4, 2043.5, 1.49, 3000.51, 100.0]]
    y = np.r_[rng.uniform(0, 4087.999, N - 8), [0, 4087.9, 4087.4, 0.5, 2043.5, 2.51, 1.5, 4000.0]]
    mag = rng.uniform(13.0, 26.0, N); col = rng.uniform(-0.6, 1.8, N); col[rng.random(N) < 0.2] = np.nan
    e1 = rng.random(N) < 0.3
    d = J.camera_dpix(cfg, tb, x, y, sca, fi, x - np.round(x), y - np.round(y), mag, col, e1)
    vend = Path('/bootes_raid6/users/kmckinnon/claude/bp3m_wt_roman_1209/bp3m/pipeline/roman_jsolve_v1209.py')
    refs = {f'WFI{s:02d}': dict(bam={'roman_wfi_bam_0012.asdf': 'base', 'roman_wfi_bam_0009.asdf': 'e1'},
                                distortion={'base': f'synth_dist_{s:02d}_0012.asdf', 'e1': f'synth_dist_{s:02d}_0009.asdf'},
                                epsf={'base': 'synth_epsf'}, supported=True) for s in range(1, 19)}
    cam = dict(schema='roman_wfi_camera/1', version='synth_1209', provisional=True, created='2026-12-09T23:00:00',
               provenance_pin='v1_1209',
               gaia_model=dict(name='d4k', version='0.9.0-provisional', package='synthetic', manifest_sha256='0' * 64,
                               spec='release=dr4;cov=as_given;floor=none;zp=d4k;inflate=none', epoch=2017.5, reference_domain_cut=True,
                               calibrators="d4k_status=='d4k' & q0 cal"),
               training=dict(sets=['L'], role='CAL', datasets=['r_synth_wfi01_f146'], n_exposures=1, n_rows=1, n_keys_gaia=1, n_keys_roman=1),
               split_files=[dict(path='split_synth.csv', sha256=sha(SPLIT_TEXT.encode()))],
               holdout=dict(path='holdout_synth.csv', sha256=sha(HOLD_TEXT.encode())),
               references=refs,
               baseline=dict(vframe_centre_v2v3_arcsec=[0.0, 0.0], reference_wcs=['synth'] * 18, distortion=['synth'] * 18,
                             bam='roman_wfi_bam_0012.asdf', frame='gnomonic about V0, arcsec'),
               cfg=cfg, blocks=blocks, theta=theta.tolist(), gauge='synthetic (no gauge fix)',
               per_exposure_model=dict(terms=['aff'], meaning='6p affine'),
               evaluator=dict(module='jsolve_synth_1209.py', function='camera_dpix', sha256=sha(vend.read_bytes()),
                              roman_module='roman_wfi_synth_1209.py', sha256_roman=sha(ROMAN_STUB.encode())),
               known_issues=['synthetic test product'], gates=dict(path='none', sha256='0' * 64, summary='synthetic'),
               fixture=dict(reference_evaluator=str(js), reference_sha256=sha(js.read_bytes()), note='theta synthetic; layout of test1_L'))
    cells = {}
    for s in range(1, 19):
        for f in cfg['filters']:
            if (s, f) == (16, 'F062'):
                continue                                     # an uncalibrated SCA x filter
            cells[f'WFI{s:02d}|{f}'] = dict(floor_mas=float(np.round(rng.uniform(0.5, 3.0), 4)),
                                            a_m={'18': 1.8, '19': 1.3, '20': 1.0, '22': 1.1, '23': 0.9, '24': 5.0},
                                            n_m={'18': 40, '19': 120, '20': 400, '22': 300, '23': 100, '24': 12},
                                            corr_mas=None if s % 3 else 0.7, n_exp_corr=2)
    err = dict(schema='roman_wfi_errmodel/1', version='synth_1209', provisional=True, camera_version='synth_1209',
               rule='var = a(m)^2 J C_pipe J^T + floor^2 I; corr_mas common per (exposure, SCA)', mag='Roman AB -2.5 log10(psf_flux/nJy) + 31.4',
               cells=cells)
    (HERE / 'camera_synth.json').write_text(json.dumps(cam))
    (HERE / 'errmodel_synth.json').write_text(json.dumps(err, indent=1))
    pd.DataFrame(dict(sca=sca + 1, filt=np.array(cfg['filters'])[fi], x=x, y=y, mag=mag, col=col,
                      bam=np.where(e1, 'roman_wfi_bam_0009.asdf', 'roman_wfi_bam_0012.asdf'), dx=d[:, 0], dy=d[:, 1])).to_parquet(HERE / 'check_synth.parquet', index=False)
    print('fixture written; |d| median', np.median(np.abs(d)), 'max', np.abs(d).max(), 'ref sha', sha(js.read_bytes())[:12])


if __name__ == '__main__':
    main()
