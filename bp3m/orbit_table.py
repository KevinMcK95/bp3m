"""12-30 (audit reviews 485, 499): the table of orbit features of the learned HST distortion model.

The orbit terms of a model need the jitter track of an exposure and its place in its visit (first exposure of the filter, hours since
the visit began).  bp3m took both from the exposures that lie in the FIELD's folder, the training from the images of its own table; the
two differ (12-30: 5,406 of 82,191 images, 2,745 of the 45,765 of the last training).  A model directory that holds `orbit_table.csv`
carries the values it was trained with: PosCorrBasis then reads them there and nowhere else, and an exposure that is not in the table is an
ERROR.  Directories without the file behave as before.

One row per exposure (rootname): visit (rootname[:6]), filt, expstart (MJD), has_jitter and the 9 UNSCALED features of
pos_corr_basis.ORBIT_FEATURES; without a jitter track all 9 are 0.  The table knows exposures on disk only: a visit whose first exposures
were never downloaded, or were taken with another camera, has t_in_visit_h too small for all its images, in training and here alike.

A new exposure is added with its WHOLE visit:   python -m bp3m.orbit_table add TABLE MAST_ROOT VISIT
(MAST_ROOT = <field>/HST/mastDownload/HST).  The table before is kept beside it as orbit_table.<first 8 of its sha256>.csv.  If the new
exposure changes the values of others of the visit, their fits were made with the old ones: the label export refuses those until refitted."""
from __future__ import annotations
import csv
import glob
import hashlib
import io
import math
import os
import shutil
import sys

NAME = 'orbit_table.csv'


class OrbitTableError(ValueError):
    """An exposure is missing from the model's orbit table, or the table is not usable.  Never to be caught and passed over."""


def _features():
    from bp3m.pos_corr_basis import ORBIT_FEATURES
    return list(ORBIT_FEATURES)


def columns():
    return ['image', 'visit', 'filt', 'expstart', 'has_jitter'] + _features()


def filter_of(h):
    """FILTER, or the one of FILTER1 / FILTER2 that is a filter (the rule of the model's own look-up)."""
    f = h.get('FILTER')
    if not f:
        f1, f2 = str(h.get('FILTER1', '')), str(h.get('FILTER2', ''))
        f = f1 if (f1.startswith('F') and 'CLEAR' not in f1) else f2
    return str(f)


class OrbitTable:
    def __init__(self, path):
        self.path = str(path)
        raw = open(self.path, 'rb').read(); self.sha256 = hashlib.sha256(raw).hexdigest()
        r = csv.DictReader(io.StringIO(raw.decode())); miss = [c for c in columns() if c not in (r.fieldnames or [])]
        if miss: raise OrbitTableError(f'{self.path}: column(s) missing: {", ".join(miss)}')
        self.rows = {}
        for d in r:
            i = d['image'].lower()
            if i in self.rows: raise OrbitTableError(f'{self.path}: {i} is in it twice')
            try:
                row = dict(visit=d['visit'], filt=d['filt'], expstart=float(d['expstart']), has_jitter=int(float(d['has_jitter'])),
                           **{f: float(d[f]) for f in _features()})
            except (TypeError, ValueError) as e:
                raise OrbitTableError(f'{self.path}: row of {i} cannot be read ({e})') from None
            if not all(math.isfinite(row[f]) for f in _features() + ['expstart']): raise OrbitTableError(f'{self.path}: {i} has a value that is not finite')
            if not row['has_jitter'] and any(row[f] for f in _features()): raise OrbitTableError(f'{self.path}: {i} has no jitter track but values that are not 0')
            self.rows[i] = row
        if not self.rows: raise OrbitTableError(f'{self.path}: no rows')

    def get(self, image):
        i = str(image).lower()
        if i not in self.rows:
            raise OrbitTableError(f'{i} is not in the orbit table of the distortion model ({self.path}).  Add its whole visit: '
                                  f'python -m bp3m.orbit_table add {self.path} <field>/HST/mastDownload/HST {i[:6]}')
        return self.rows[i]


def place_in_visit(rows):
    """first_vf and t_in_visit_h of all rows (dicts) of ONE visit, set in place: over all exposures, with a track or not; 0 for those
    without a track (hst_dist_corr/ml/orbit_features.py)."""
    rows = sorted(rows, key=lambda r: (r['expstart'], r['image'])); seen = set()
    for r in rows:
        first = r['filt'] not in seen; seen.add(r['filt'])
        r['first_vf'] = float(first and bool(r['has_jitter']))
        r['t_in_visit_h'] = (r['expstart'] - rows[0]['expstart']) * 24.0 if r['has_jitter'] else 0.0
    return rows


def scan_visit(mast, visit):
    """Rows of all exposures of `visit` below `mast` (one folder per exposure: its FLC, else its FLT)."""
    from astropy.io import fits
    from bp3m.pos_corr_basis import ORBIT_FEATURES, ORBIT_SCALE, HDR_KEYS0, HDR_KEYS1, orbit_features
    visit = str(visit).lower(); jit = {}
    for p in sorted(glob.glob(os.path.join(str(mast), visit + '*', '*_jit.fits'))):
        with fits.open(p, memmap=False) as hd:          # an unreadable file is an error here, not an exposure without a track
            for h in hd[1:]:
                n = str(h.header.get('EXPNAME', '')).lower()[:8]
                if n and n not in jit and h.data is not None and len(h.data) >= 3: jit[n] = p
    out = []
    for d in sorted(glob.glob(os.path.join(str(mast), visit + '*'))):
        root = os.path.basename(d).lower(); f = next((x for x in (f'{d}/{root}_flc.fits', f'{d}/{root}_flt.fits') if os.path.exists(x)), None)
        if f is None: continue
        with fits.open(f, memmap=True) as hd:
            h = {k: hd[0].header.get(k) for k in HDR_KEYS0}; h.update({k: hd[1].header[k] for k in HDR_KEYS1 if hd[1].header.get(k) is not None})
        z, ok = orbit_features(h, jit[root[:8]]) if root[:8] in jit else ([0.0] * len(ORBIT_FEATURES), False)
        out.append(dict(image=root, visit=visit, filt=filter_of(h), expstart=float(h['EXPSTART']), has_jitter=int(ok),
                        **{k: (float(v) / ORBIT_SCALE.get(k, 1.0) if ok else 0.0) for k, v in zip(ORBIT_FEATURES, z)}))
    return place_in_visit(out)


def write(path, rows):
    """All rows (dicts) as a table; written beside and moved into place, then read back."""
    tmp = f'{path}.tmp{os.getpid()}'
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, columns(), extrasaction='ignore', lineterminator='\n'); w.writeheader()
        for r in sorted(rows, key=lambda r: r['image']): w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
    try:
        OrbitTable(tmp)
    except OrbitTableError:
        os.remove(tmp); raise
    os.replace(tmp, path)


def add_visit(path, mast, visit):
    """Add the exposures of `visit` found below `mast`; those of the visit already in the table stay in it and keep their track.  Returns
    (images added, images of the visit whose values changed)."""
    t = OrbitTable(path); visit = str(visit).lower(); new = scan_visit(mast, visit)
    if not new: raise OrbitTableError(f'no exposure of visit {visit} below {mast}')
    old = {i: dict(r, image=i) for i, r in t.rows.items() if r['visit'] == visit}; both = {i: dict(r) for i, r in old.items()}
    for r in new:
        o = both.get(r['image'])
        if o is not None and abs(o['expstart'] - r['expstart']) > 1e-6:
            raise OrbitTableError(f"{r['image']}: EXPSTART {r['expstart']} on disk, {o['expstart']} in the table")
        if o is None or (r['has_jitter'] and not o['has_jitter']): both[r['image']] = dict(r)
    place_in_visit(list(both.values()))
    added = sorted(set(both) - set(old)); changed = sorted(i for i in old if any(both[i][c] != old[i][c] for c in ['has_jitter'] + _features()))
    if added or changed:
        shutil.copy2(path, f'{os.path.splitext(str(path))[0]}.{t.sha256[:8]}.csv')
        write(path, [dict(r, image=i) for i, r in t.rows.items() if r['visit'] != visit] + list(both.values()))
    return added, changed


def main(a=None):
    a = sys.argv[1:] if a is None else a
    if len(a) != 4 or a[0] != 'add': print(__doc__); return 2
    added, changed = add_visit(a[1], a[2], a[3])
    print(f'{a[3]}: added {len(added)} {added}; values changed for {len(changed)} already in the table {changed}'
          + ('  -> fits of these images were made with the old values' if changed else '')); return 0


if __name__ == '__main__':
    sys.exit(main())
