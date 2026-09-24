#!/usr/bin/env python3
"""A/B harness for the pypass sky prior on Leo_I images, without touching the saved products.

For each image, links ONLY the FLC input into <out>/<arm>/<image>/ and runs bp3m's per-image
fit wrapper (_fit_one_image) there with the production parameters read from the image's own
psf_params.json; the 'prior' arm adds sky_prior=True.  Catalog, residual FITS and diagnostic
plots land in the arm directory.  Run from the pypass-sky-prior worktree with PYTHONPATH set
to it so the patched pypass/bp3m are imported (never reinstall while jobs run).
"""
import argparse, json, os, sys, time
from pathlib import Path

GH = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/GaiaHub_results/Leo_I/HST/mastDownload/HST')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', nargs='+', required=True)
    ap.add_argument('--arms', nargs='+', default=['baseline', 'prior'])
    ap.add_argument('--out', default='/home/jupyter-kmckinnon/data_bootes/hst_dist_corr/psf_field/skyprior_test')
    ap.add_argument('--n-jobs', type=int, default=4)
    ap.add_argument('--rel', type=float, default=0.10); ap.add_argument('--floor', type=float, default=0.3)
    ap.add_argument('--eps', type=float, default=0.02, help='psf_model_err for the *eps arms')
    ap.add_argument('--set', nargs='*', default=[], help='extra run_photometry_fits overrides, key=value (e.g. half_width=2)')
    ap.add_argument('--arm-suffix', default='', help='suffix for the arm directory names (e.g. _hw2)')
    ap.add_argument('--psf-delta', default=None, help='psf_delta .npy to add to the library PSF (forward-model perturbation loop); '
                    'a path with {image} is formatted per image')
    a = ap.parse_args()
    import ast as _ast
    overrides = {k: _ast.literal_eval(v) for k, v in (kv.split('=', 1) for kv in a.set)}
    import pypass, bp3m
    print(f'pypass from {pypass.__file__}\nbp3m from {bp3m.__file__}', flush=True)
    from bp3m.pipeline.psf_fitting import _fit_one_image
    for nm in a.images:
        src = GH / nm
        params = json.load(open(src / 'psf_params.json'))
        lib_dir = Path(params.pop('lib_dir'))
        params.pop('image_fingerprint', None)
        params['n_jobs'] = a.n_jobs
        for arm in a.arms:
            d = Path(a.out) / (arm + a.arm_suffix) / nm
            d.mkdir(parents=True, exist_ok=True)
            link = d / f'{nm}_flc.fits'
            if not link.exists():
                os.symlink(src / f'{nm}_flc.fits', link)
            p = dict(params); p.update(overrides)
            if arm.startswith('prior') or arm.startswith('full'):
                p.update(sky_prior=True, sky_prior_rel=a.rel, sky_prior_floor=a.floor)
            if arm.endswith('eps') or arm.startswith('full'):
                p.update(psf_model_err=a.eps)
            if 'rf' in arm.split('_'):          # e.g. prior_rf: second, flux-only robust estimate
                p.update(robust_flux=True, robust_flux_hw=5, robust_flux_eps=a.eps)
            # 'full' = prior + eps + the kernel/driver fixes of 2026-09-23 (failed flag, two-stage
            # iteration, wider tile, model-based numpy variance, sky-map variance base, continuous
            # chi2 rule); those are code-level and apply to every arm run from this branch state,
            # so compare 'full' against the earlier 'prior_eps' outputs for their effect.
            meta = dict(p); meta['lib_dir'] = str(lib_dir); meta['arm'] = arm
            t0 = time.time()
            print(f'[{time.strftime("%m-%d %H:%M")}] {nm} {arm}: fitting ...', flush=True)
            pdelta = None
            if a.psf_delta:
                import numpy as _np
                pdelta = _np.load(a.psf_delta.format(image=nm)); meta['psf_delta'] = a.psf_delta.format(image=nm)
                _np.save(d / 'psf_delta_applied.npy', pdelta)     # psf_pert_fm.py reads this for the next pass
            _fit_one_image((str(link), str(d / f'{nm}_flc_catalog.fits'), lib_dir, p, meta, True, pdelta))
            print(f'[{time.strftime("%m-%d %H:%M")}] {nm} {arm}: done in {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
