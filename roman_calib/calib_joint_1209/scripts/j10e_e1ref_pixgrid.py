"""j10e (12-11): e1ref PIXEL-grid sidecar for a product with e1_reference.mode 'full' (e.g. v3_1211a), so that BP3M (no baseline WCS
at run time) evaluates roman_wfi.e1ref_dpix exactly: per SCA the 17 x 17 grid of e1ref in detector pixels (dF / baseline Jacobian, as
e1ref_dpix builds it), interpolated by the consumer with scipy RegularGridInterpolator((g, g), grid, method='cubic') at (clip(y, 4, 4083),
clip(x, 4, 4083)).  Writes product/e1ref_pix_<ver>.npz (g, dx[18,17,17], dy[18,17,17]) and product/e1ref_pix_<ver>.json (source npz sha256
= camera e1_reference.sha256, own sha256, rule).  New files only; the camera JSON is not modified.  usage: j10e_e1ref_pixgrid.py <ver>"""
import sys, json, hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import roman_wfi as RW
RUN = Path(__file__).resolve().parent.parent
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ver = sys.argv[1]; od = RUN / 'product'
    out, oj = od / f'e1ref_pix_{ver}.npz', od / f'e1ref_pix_{ver}.json'
    if out.exists() or oj.exists(): raise SystemExit('exists')
    c = json.load(open(od / f'roman_wfi_camera_{ver}.json')); er = c['e1_reference']
    src = od / er['file']
    if sha(src) != er['sha256'] or sha(RUN / 'e1ref' / f'{RW.E1REF}.npz') != er['sha256']:
        raise SystemExit('e1ref npz sha256 mismatch (product vs roman_wfi.E1REF)')
    z = np.load(src); gx = np.unique(z['x']); ng = len(gx); dF = z['e1_minus_base_dF']; D = z['e1_minus_base_det']
    G = np.zeros((2, RW.N_SCA, ng, ng))
    for d in range(1, RW.N_SCA + 1):                     # identical arithmetic to roman_wfi.e1ref_dpix
        m = D == d; Jp = RW.jpix_rows(np.full(m.sum(), d), z['x'], z['y'])
        dp = np.linalg.solve(Jp, (dF[m] / 1000.0)[:, :, None])[:, :, 0]
        G[0, d - 1] = dp[:, 0].reshape(ng, ng); G[1, d - 1] = dp[:, 1].reshape(ng, ng)
    np.savez(out, g=gx, dx=G[0], dy=G[1])
    # self-check against roman_wfi.e1ref_dpix on random pixels
    from scipy.interpolate import RegularGridInterpolator as RGI
    rng = np.random.default_rng(3); n = 3000; det = rng.integers(1, 19, n); x = rng.uniform(-5, 4095, n); y = rng.uniform(-5, 4095, n)
    ref = RW.e1ref_dpix(det, x, y); got = np.zeros((n, 2))
    for d in np.unique(det):
        m = det == d; pts = np.c_[np.clip(y[m], 4, 4083), np.clip(x[m], 4, 4083)]
        for a, k in ((0, 'dx'), (1, 'dy')): got[m, a] = RGI((gx, gx), np.load(out)[k][d - 1], method='cubic')(pts)
    mx = float(np.abs(got - ref).max())
    if mx > 1e-12: raise SystemExit(f'self-check failed: max |d| {mx} px')
    json.dump(dict(version=ver, file=out.name, sha256=sha(out), source=dict(file=er['file'], sha256=er['sha256']), self_check_max_abs_px=mx,
                   rule='per SCA dx, dy [px] on the g x g grid (index [sca-1, iy, ix]); consumer: RegularGridInterpolator((g, g), grid, cubic) '
                        'at (clip(y, 4, 4083), clip(x, 4, 4083)); equals roman_wfi.e1ref_dpix'), open(oj, 'w'), indent=1)
    print(oj, mx)


if __name__ == '__main__':
    main()
