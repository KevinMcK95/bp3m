"""j03 (calib_joint_1209): Gaia DR4 cones (BP3M format, local mirror) covering the Roman calibration footprints + padding.
Boxes = bounding box of every local detector s_region of the set / P field (obs CSVs), + PAD_DEG on sky.  download_gaia (DR4, local
Parquet mirror; never TAP) writes <field>/Gaia_dr4/<stem>_gaia.csv and its input sidecars (dr4extra, q02pf, nbr).  Then the q0 sidecar
(bp3m.gaia_quality.ensure_sidecar).  Never overwrites (download_gaia reuses a verified cache).
usage: j03_gaia_cones.py FIELD [FIELD ...]      FIELD in LMC_QM, M13, P1..P7"""
import os, re, sys, json, time
from pathlib import Path
import numpy as np, pandas as pd

os.environ.setdefault('BP3M_GAIA_RELEASE', 'dr4')
os.environ.setdefault('GAIA_DR4_ROOT', '/bootes_raid6/users/kmckinnon/gaia_dr4')
CAL = Path('/home/jupyter-kmckinnon/data_bootes/bp3m/roman/cal')
OUT = Path(__file__).resolve().parent.parent / 'gaia'
PAD_DEG = 0.06


def regions(field):
    if field == 'LMC_QM':
        o = pd.concat([pd.read_csv(CAL / s / f'{s}_obs.csv') for s in ('LMC_Q_astrom', 'LMC_M_timeseries')])
    elif field == 'M13':
        o = pd.read_csv(CAL / 'M13_L' / 'M13_L_obs.csv')
    elif field.startswith('P'):
        o = pd.read_csv(CAL / 'stdstars_P' / 'stdstars_P_obs.csv', dtype={'visit_id': str})
        s = pd.read_csv(CAL / 'stdstars_P' / 'subsample_selection.csv', dtype={'visit_id': str})
        s['pf'] = s.note.str.extract(r'field (P\d)_')[0]; s['visit_id'] = s.visit_id.str.zfill(19)
        o['pf'] = o.dataset.str[1:20].map(s.drop_duplicates('visit_id').set_index('visit_id').pf)
        o = o[o.pf == field]
    else:
        raise SystemExit(f'unknown field {field}')
    o = o[o.has_cat.astype(bool)]           # rows with a local catalogue only (P3 F184 listed without one)
    if not len(o) or o.s_region.isna().any():
        raise SystemExit(f'{field}: no rows / missing s_region (hard error)')
    v = np.concatenate([np.array(re.findall(r'[-\d.]+', s.replace('POLYGON ICRS', '')), float).reshape(-1, 2) for s in o.s_region])
    return v[:, 0], v[:, 1]


def main():
    from bp3m.pipeline.download_gaia import download_gaia
    from bp3m import gaia_quality as GQ
    for f in sys.argv[1:]:
        ra, de = regions(f)
        dec0 = float((de.min() + de.max()) / 2); ra0 = float((ra.min() + ra.max()) / 2)
        if ra.max() - ra.min() > 180:
            raise SystemExit(f'{f}: RA wrap not handled')
        cd = np.cos(np.radians(max(abs(de.min() - PAD_DEG), abs(de.max() + PAD_DEG))))
        w = float(ra.max() - ra.min() + 2 * PAD_DEG / cd); h = float(de.max() - de.min() + 2 * PAD_DEG)
        w, h, ra0, dec0 = round(w, 4), round(h, 4), round(ra0, 4), round(dec0, 4)
        t0 = time.time()
        print(f'{time.strftime("%F %T")} {f}: box ra0 {ra0} dec0 {dec0} w {w} (RA deg) h {h}', flush=True)
        G = download_gaia(ra0, dec0, w, h, OUT, f'roman_{f}', min_gmag=0.0, max_gmag=None, gaia_release='dr4', n_processes=4, quiet=True)
        cones = sorted((OUT / f'roman_{f}' / 'Gaia_dr4').glob('*_G0.0_gaia.csv'))
        if len(cones) != 1:
            raise SystemExit(f'{f}: expected one cone, got {cones}')
        GQ.ensure_sidecar(cones[0])
        print(f'{time.strftime("%F %T")} {f}: {len(G):,} rows -> {cones[0]} ({time.time() - t0:.0f} s)', flush=True)


if __name__ == '__main__':
    main()
