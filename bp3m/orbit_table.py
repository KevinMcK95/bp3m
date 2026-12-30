"""12-30 (audit reviews 485, 499): the table of orbit features of the learned HST distortion model.

The orbit terms of a model need the jitter track of an exposure and its place in its visit (first exposure of the filter, hours since
the visit began).  bp3m took both from the exposures that lie in the FIELD's folder, the training from the images of its own table; the
two differ (12-30: 5,406 of 82,191 images, 2,745 of the 45,765 of the last training).  A model directory that holds `orbit_table.csv`
carries the values it was trained with: PosCorrBasis then reads them there and nowhere else, and an exposure that is not in the table is an
ERROR.  Directories without the file behave as before.

One row per exposure (rootname): visit (rootname[:6]), filt, expstart (MJD), has_jitter and the 9 UNSCALED features of
pos_corr_basis.ORBIT_FEATURES; without a jitter track (or with fewer than three samples on the orbit, good_samples) all 9 are 0.  The table knows exposures on disk only: a visit whose first exposures
were never downloaded, or were taken with another camera, has t_in_visit_h too small for all its images, in training and here alike.

A new exposure is added with its WHOLE visit:   python -m bp3m.orbit_table add TABLE VISIT MAST_ROOT [MAST_ROOT ..]
(MAST_ROOT = <field>/HST/mastDownload/HST; name every field that holds a part of the visit: exposures elsewhere are not seen).  The table before is kept beside it as orbit_table.<first 8 of its sha256>.csv.  If the new
exposure changes the values of others of the visit, their fits were made with the old ones: the label export refuses those until refitted."""
from __future__ import annotations
import csv
import fcntl
import glob
import hashlib
import io
import math
import os
import shutil
import sys
from functools import lru_cache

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
                                  f'python -m bp3m.orbit_table add {self.path} {i[:6]} <field>/HST/mastDownload/HST [..]')
        return self.rows[i]


@lru_cache(maxsize=4)
def _loaded(path, mtime_ns, size):
    return OrbitTable(path)


def load(path):
    """The table at `path`, read once per process as long as the file does not change."""
    s = os.stat(path); return _loaded(str(path), s.st_mtime_ns, s.st_size)


def for_spec(spec):
    """The orbit table of a correction spec ('DIR[:TAG..][+mlp:..][#gauge=..]'): the one in its model directory, or None."""
    if not spec or str(spec).strip().lower() == 'none': return None
    from bp3m.pos_corr_gauge import split_spec
    p = os.path.join(str(split_spec(str(spec), with_ref=True)[0]).partition('+mlp:')[0].partition(':')[0], NAME)
    return load(p) if os.path.exists(p) else None


def record(spec):
    t = for_spec(spec); return dict(path=t.path, sha256=t.sha256) if t is not None else None


def scaled(row):
    from bp3m.pos_corr_basis import ORBIT_FEATURES, ORBIT_SCALE
    return [row[f] * ORBIT_SCALE.get(f, 1.0) for f in ORBIT_FEATURES]


def recorded_reason(cfg, spec):
    """'' when the orbit values a fit recorded (run_config.json 'pos_corr_orbit') are those of the model's table now, or the model has no
    table; else what differs.  For everything that uses a stored alignment again (stored single fits, v2, pop fit, ..)."""
    t = for_spec(spec)
    if t is None: return ''
    rec = (cfg or {}).get('pos_corr_orbit')
    if rec is None: return 'the distortion model has an orbit table, the fit recorded no orbit values'
    bad = []
    for n, r in rec.items():
        row = t.rows.get(str(n)[:9].lower())
        if row is None or bool(row['has_jitter']) != bool(r['track']) or any(abs(a - b) > 1e-9 for a, b in zip(scaled(row), r['z'])): bad.append(str(n))
    return f'orbit values of {len(bad)} image(s) are not those of the orbit table now ({", ".join(sorted(bad)[:5])})' if bad else ''


def hand_down(table, applier):
    """One table for the model, its reference and the base of its prior: `applier` (or what it wraps) reads its orbit values from `table`."""
    while table is not None and applier is not None:
        if 'orbit_table' in vars(applier): applier.orbit_table = table
        applier = vars(applier).get('base')


def place_in_visit(rows):
    """first_vf and t_in_visit_h of all rows (dicts) of ONE visit, set in place: over all exposures, with a track or not; 0 for those
    without a track (hst_dist_corr/ml/orbit_features.py)."""
    rows = sorted(rows, key=lambda r: (r['expstart'], r['image'])); seen = set()
    for r in rows:
        first = r['filt'] not in seen; seen.add(r['filt'])
        r['first_vf'] = float(first and bool(r['has_jitter']))
        r['t_in_visit_h'] = (r['expstart'] - rows[0]['expstart']) * 24.0 if r['has_jitter'] else 0.0
    return rows


OFF_ORBIT_DEG = 3.0      # set by the spread of all 78,712 tracks (12-30, audit review 525), not by a fit: ordinary ones, most of 2002 and 2003, scatter by up to 1 to 2 deg, broken samples are off by 5 to 180
RATE_RANGE = (0.055, 0.075)      # deg/s; a track of more than 30 s with another rate stands still or jumps: no track (shorter ones lag by up to 0.6 deg and are kept)
# HST's orbital rate in deg/s, the median of all jitter tracks longer than 300 s of that year (12-30, 78,712 tracks)
ORBIT_RATE = ((2002.5, .06244), (2005.5, .06256), (2010.5, .06261), (2013.5, .06273), (2015.5, .06288), (2020.5, .06298), (2023.5, .06313), (2024.5, .06334), (2025.5, .06360), (2026.5, .06384))


def hst_velocity(mjd, r0, rm, r1, seconds):
    """HST's velocity at mid-exposure and half its change over the exposure, km/s: on a circular orbit through the track, with the
    known rate.  Position differences over the exposure time are noise in short exposures (12-30: the samples stand up to seconds
    away from start, middle and end, and lag; va_drift of 6 to 12 s exposures came out up to 100 times the possible value)."""
    import numpy as np
    w = np.radians(np.interp((mjd - 51544.5) / 365.25 + 2000, *zip(*ORBIT_RATE))); R = (398600.4418 / w ** 2) ** (1 / 3)
    u = lambda x: np.asarray(x) / np.linalg.norm(x); n = np.cross(u(r0), u(rm)) + np.cross(u(rm), u(r1)); g = np.linalg.norm(n)      # over the middle sample: r0 x r1 turns over beyond half an orbit (2,880 s; audit review 526)
    if g < 1e-5: return np.zeros(3), np.zeros(3)      # no motion between the samples: the orbit's plane is not known, the Earth's velocity alone
    return w * R * np.cross(n / g, u(rm)), -w ** 2 * R * u(rm) * seconds / 4


def good_samples(sec, lat, lon):
    """The first, middle and last sample of a jitter track, each replaced by the nearest one that lies on the orbit; None when
    three such samples in this order do not exist or half of the track is off.  (12-30, audit review 522: one bad sample in 22 tracks gave an impossible
    velocity and, not noticed, a sun phase wrong by up to 169 deg.)  A sample is on the orbit when its angle to the other samples
    is the orbital rate (the median of the track itself) times the time between them, to OFF_ORBIT_DEG in the median."""
    import numpy as np
    n = len(sec); L = np.radians(lon + 360.98564736629 * (sec - sec[0]) / 86400); B = np.radians(lat)
    v = np.c_[np.cos(B) * np.cos(L), np.cos(B) * np.sin(L), np.sin(B)]; m = np.unique(np.linspace(0, n - 1, min(n, 61)).astype(int))
    ang = lambda i: np.degrees(np.arccos(np.clip(v[m] @ v[i], -1, 1))); dt = lambda i: np.abs(sec[m] - sec[i])
    R = np.concatenate([(ang(i)[u] / dt(i)[u]) for i in m for u in [(dt(i) > 0) & (dt(i) < 2400)]]); R = R[np.isfinite(R)]
    if not len(R) or (sec[-1] - sec[0] > 30 and not RATE_RANGE[0] <= np.median(R) <= RATE_RANGE[1]): return None
    rate = float(np.clip(np.median(R), 0.0615, 0.0640))      # deg/s, HST at 510 to 630 km; a short track with a bad sample gives none of its own
    def good(i):
        o = m != i; x = (rate * dt(i)[o]) % 360
        q = np.abs(ang(i)[o] - np.minimum(x, 360 - x)); q = q[np.isfinite(q)]
        return bool(len(q) and np.median(q) <= OFF_ORBIT_DEG)
    if 2 * sum(good(i) for i in m) <= len(m): return None      # the median of the track is the judge: most of it must be on the orbit
    k = [next((i for i in sorted(range(n), key=lambda i: abs(i - w)) if good(i)), None) for w in (0, n // 2, n - 1)]
    return tuple(k) if None not in k and k[0] < k[1] < k[2] else None


MAX_OFF_TARGET_DEG = 1.0


def pointing(h, image, log=print):
    """Header values `h` with CRVAL1/2 replaced by RA_TARG/DEC_TARG when the two are more than 1 deg apart (audit review 526: the active
    header solution of visit idio02 stands at 0.58, 0.08 deg, the field at 17.07, -72.89).  Said for every such exposure."""
    v = [h.get(k) for k in ('CRVAL1', 'CRVAL2', 'RA_TARG', 'DEC_TARG')]
    if any(x is None for x in v): return h
    a, d, at, dt = [math.radians(float(x)) for x in v]
    q = math.degrees(math.acos(max(-1.0, min(1.0, math.sin(d) * math.sin(dt) + math.cos(d) * math.cos(dt) * math.cos(a - at)))))
    if not q > MAX_OFF_TARGET_DEG: return h
    log(f'  {image}: header position {v[0]:.4f} {v[1]:.4f} is {q:.1f} deg from the target {v[2]:.4f} {v[3]:.4f}: the target is used')
    return dict(h, CRVAL1=v[2], CRVAL2=v[3])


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
        h = pointing(h, root)
        z, ok = orbit_features(h, jit[root[:8]], pick=good_samples) if root[:8] in jit else ([0.0] * len(ORBIT_FEATURES), False)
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


def add_visit(path, visit, masts, log=print):
    """Add the exposures of `visit` found below the folders `masts`; those of the visit already in the table stay in it and keep their
    track.  One at a time (lock beside the table).  Returns (images added, images already in it whose values changed)."""
    visit = str(visit).lower(); masts = [masts] if isinstance(masts, (str, os.PathLike)) else list(masts)
    with open(f'{path}.lock', 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        t = OrbitTable(path); old = {i: dict(r, image=i) for i, r in t.rows.items() if r['visit'] == visit}; both = {i: dict(r) for i, r in old.items()}; found = set()
        for m in masts:
            new = scan_visit(m, visit); found |= {r['image'] for r in new}; log(f'  {visit}: {len(new)} exposure(s) below {m}, {sum(r["has_jitter"] for r in new)} with a jitter track')
            for r in new:
                o = both.get(r['image'])
                if o is not None and abs(o['expstart'] - r['expstart']) > 1e-6:
                    raise OrbitTableError(f"{r['image']}: EXPSTART {r['expstart']} on disk, {o['expstart']} known before")
                if o is None or (r['has_jitter'] and not o['has_jitter']): both[r['image']] = dict(r)
        if not found: raise OrbitTableError(f'no exposure of visit {visit} below {", ".join(map(str, masts))}')
        log(f'  {visit}: {len(found)} exposure(s) found, {len(old)} in the table before, {len(both)} now; exposures of the visit in other folders are not seen')
        place_in_visit(list(both.values()))
        added = sorted(set(both) - set(old)); changed = sorted(i for i in old if any(both[i][c] != old[i][c] for c in ['has_jitter'] + _features()))
        if added or changed:
            shutil.copy2(path, f'{os.path.splitext(str(path))[0]}.{t.sha256[:8]}.csv')
            write(path, [dict(r, image=i) for i, r in t.rows.items() if r['visit'] != visit] + list(both.values()))
        return added, changed


def main(a=None):
    a = sys.argv[1:] if a is None else a
    if len(a) < 4 or a[0] != 'add': print(__doc__); return 2
    added, changed = add_visit(a[1], a[2], a[3:])
    print(f'{a[2]}: added {len(added)} {added}; values changed for {len(changed)} already in the table {changed}'
          + ('  -> fits of these images were made with the old values' if changed else '')); return 0


if __name__ == '__main__':
    sys.exit(main())
