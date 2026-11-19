#!/usr/bin/env python3
"""Tiles for the PS1 / SDSS per-detection downloads over the DP2 fields (11-05).  Footprint per field = the Rubin download circle
(full_det/<F>/query.json query_radius_deg: complete detectors).  PS1: a global grid of side T per field, T the largest of 0.5 /
0.25 / 0.125 / 0.0625 deg with (census density in the central 2' cone) x T^2 cos(dec) <= 1.2 M detections (the dense centre makes
this conservative), so a tile's MyDB tables stay well inside the quota.  SDSS: 0.5-deg grid (the GD-1 fetcher), fields with SDSS
stars in the census.  A tile is kept when its nearest point lies within the circle.  Pilots first (PILOTS), then the rest by
increasing PS1 load.  Outputs ../tiles_ps1_pilot.txt, ../tiles_ps1_rest.txt, ../tiles_sdss.txt ("ra0 dec0 [T]"), ../tiles_fields.csv."""
import json, numpy as np, pandas as pd
from pathlib import Path
import sys; sys.path.insert(0, str(Path(__file__).resolve().parent)); from gt_paths import data_root, guard_output
H = data_root('Rubin', 'LSST', 'ground_surveys'); FD = data_root('Rubin', 'LSST', 'full_det'); C = H.parent / 'ground_census_1105'   # read only
PILOTS = ['Aquarius_II', 'Virgo_III', 'Aquarius_IV', 'NGC_7099', 'NGC_6121', 'Rubin_GC1']   # Rubin_GC1 added 11-05 (user: more faint members)


def last(sv):
    d = {}
    for l in open(C / f'rows_{sv}.jsonl'): x = json.loads(l); d[x['field']] = x
    return d


def tiles_for(ra, de, r, T):
    out = []; c = np.cos(np.radians(de)); w = r / max(c, 0.05)
    for d0 in np.arange(np.floor((de - r) / T) * T, de + r, T):
        for a0 in np.arange(np.floor((ra - w) / T) * T, ra + w, T):
            # nearest point of the tile [a0, a0+T] x [d0, d0+T] to the centre (planar, RA scaled by cos dec)
            na = np.clip(ra, a0, a0 + T); nd = np.clip(de, d0, d0 + T)
            if np.hypot((na - ra) * c, nd - de) <= r: out.append((round(a0 % 360, 4), round(d0, 4)))
    return out


def main():
    guard_output(H)                     # main() writes ../tiles_*.txt next to the (read-only) ground_surveys scripts
    P = last('ps1_dr2'); S = last('sdss_dr17'); rows = []; ps1, sd = {}, {}
    for q in sorted(FD.glob('*/query.json')):
        j = json.load(open(q)); f = j['field']; ra, de, r = float(j['ra']), float(j['dec']), float(j['query_radius_deg'])
        p = P.get(f, {}); n2 = sum(x['n'] for x in p.get('rows', []))                  # detections in the 2' cone
        if n2 > 0:
            dens = n2 / (np.pi * (2 / 60) ** 2)
            T = next((t for t in (0.5, 0.25, 0.125, 0.0625) if dens * t * t * np.cos(np.radians(de)) <= 1.2e6), 0.0625)
            for t in tiles_for(ra, de, r, T): ps1.setdefault((t[0], t[1], T), set()).add(f)
            rows.append(dict(field=f, survey='ps1', T=T, density_deg2=round(dens), n_tiles=len(tiles_for(ra, de, r, T)), r_deg=r))
        s = S.get(f, {}); ns = sum(x['n'] for x in s.get('rows', []))
        if ns > 0:
            for t in tiles_for(ra, de, r, 0.5): sd.setdefault((t[0], t[1], 0.5), set()).add(f)
            rows.append(dict(field=f, survey='sdss', T=0.5, n_tiles=len(tiles_for(ra, de, r, 0.5)), r_deg=r))
    R = pd.DataFrame(rows); R.to_csv(H / 'tiles_fields.csv', index=False)
    load = R[R.survey == 'ps1'].set_index('field').eval('density_deg2 * r_deg ** 2')
    def key(t): fs = ps1[t]; return (0 if fs & set(PILOTS) else 1, min(load.get(f, 0) for f in fs))
    order = sorted(ps1, key=key)
    with open(H / 'tiles_ps1_pilot.txt', 'w') as a, open(H / 'tiles_ps1_rest.txt', 'w') as b:
        for t in order: (a if ps1[t] & set(PILOTS) else b).write(f'{t[0]} {t[1]} {t[2]}\n')
    with open(H / 'tiles_sdss.txt', 'w') as a:
        for t in sorted(sd, key=lambda t: (0 if sd[t] & set(PILOTS) else 1, t)): a.write(f'{t[0]} {t[1]}\n')
    pt = [t for t in ps1 if ps1[t] & set(PILOTS)]
    print(f'PS1: {R[R.survey == "ps1"].field.nunique()} fields, {len(ps1)} tiles ({len(pt)} pilot); T counts {R[R.survey == "ps1"]["T"].value_counts().to_dict()}')
    print(f'SDSS: {R[R.survey == "sdss"].field.nunique()} fields, {len(sd)} tiles')
    print(R[R.field.isin(PILOTS)].to_string(index=False))


if __name__ == '__main__':
    main()
