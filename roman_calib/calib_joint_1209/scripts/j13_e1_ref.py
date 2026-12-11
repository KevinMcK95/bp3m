"""j13: reference-file e1 = difference of the pinned detector -> v2v3 transforms of the M13 epoch-1 group (BAM 0009, its own distortion
files) and the BAM 0012 group, per SCA, same filter (F146), evaluated directly from the _wcs.asdf files (catalogue-only data: these
are the WCS files shipped with the catalogues).  Both mapped to the focal plane (gnomonic about V0); a focal-plane-wide 6p (the gauge
of the per-exposure affine) is removed jointly over all SCAs.  Output: per SCA the pattern in mas, its per-SCA 6p part (the part the
current e1 block can carry) and the higher-order remainder; plus a control (two BAM 0012 F146 files: Q vs M13 E2) that must be ~0.
usage: j13_e1_ref.py <tag>; writes e1ref/<tag>.npz + .json (never overwrites)."""
import sys, json
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import j05_extract as J

RUN = Path(__file__).resolve().parent.parent
CAL = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/roman/cal')
PAIRS = {'e1_minus_base': (('M13_L', 'r0105501001001003001_0001_wfi{:02d}_f146'), ('LMC_Q_astrom', 'r0100601001001007001_0001_wfi{:02d}_f146')),
         'control_M13E2_minus_Q': (('M13_L', 'r0105502001001008001_0001_wfi{:02d}_f146'), ('LMC_Q_astrom', 'r0100601001001007001_0001_wfi{:02d}_f146'))}
NG = 17


def tf(group, ds):
    import asdf
    p = CAL / group / 'mastDownload' / 'Roman' / ds / f'{ds}_wcs.asdf'
    with asdf.open(str(p), lazy_load=False) as af:
        m = af['roman']['meta']; rf = m.get('ref_file', {})
        return af['roman']['wcs_l2'].get_transform('detector', 'v2v3'), dict(distortion=str(rf.get('distortion')), bam=str(rf.get('bam', rf.get('wfi_bam', ''))), file=p.name)


def main():
    tag = sys.argv[1]; od = RUN / 'e1ref'; od.mkdir(exist_ok=True)
    if (od / f'{tag}.json').exists(): raise SystemExit('exists')
    V0 = J.vframe_centre(); g = np.linspace(4, 4083, NG); xx, yy = np.meshgrid(g, g); xx, yy = xx.ravel(), yy.ravel()
    foc = lambda t: (lambda v: np.c_[J.gnom(v[0] / 3600.0, v[1] / 3600.0, V0[0] / 3600.0, V0[1] / 3600.0)] * 3600.0)(t(xx, yy))
    out = {}; arrs = {}
    for name, (a, b) in PAIRS.items():
        FA, FB, D, refs = [], [], [], {}
        for d in range(1, 19):
            ta, ra = tf(a[0], a[1].format(d)); tb, rb = tf(b[0], b[1].format(d)); refs[f'WFI{d:02d}'] = dict(a=ra, b=rb)
            FA.append(foc(ta)); FB.append(foc(tb)); D.append(np.full(len(xx), d))
        FA, FB, D = np.vstack(FA), np.vstack(FB), np.concatenate(D)
        A = np.c_[np.ones(len(FB)), FB / 1000.0]; dF = (FA - FB) * 1000.0                    # mas
        dF = dF - A @ np.linalg.lstsq(A, dF, rcond=None)[0]                                  # remove focal-plane-wide 6p
        per = {}
        for d in range(1, 19):
            m = D == d; Ad = np.c_[np.ones(m.sum()), FB[m] / 1000.0]; c = np.linalg.lstsq(Ad, dF[m], rcond=None)[0]; rem = dF[m] - Ad @ c
            per[f'WFI{d:02d}'] = dict(rms_mas=float(np.sqrt(np.mean(dF[m] ** 2) )), offset_mas=np.round(c[0], 2).tolist(),
                                      sca6p_rms_mas=float(np.sqrt(np.mean((Ad @ c) ** 2))), higher_order_rms_mas=float(np.sqrt(np.mean(rem ** 2))),
                                      max_mas=float(np.abs(dF[m]).max()))
        out[name] = dict(per_sca=per, refs=refs, total_rms_mas=float(np.sqrt(np.mean(dF ** 2))))
        arrs[name + '_dF'] = dF; arrs[name + '_F'] = FB; arrs[name + '_det'] = D
        print(name, 'total rms %.2f mas' % out[name]['total_rms_mas'], {k: round(v['rms_mas'], 1) for k, v in per.items()})
    np.savez(od / f'{tag}.npz', x=xx, y=yy, **arrs)
    json.dump(dict(tag=tag, rule=__doc__, grid=NG, results=out), open(od / f'{tag}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
