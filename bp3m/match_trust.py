"""Trust of an accepted HST-Gaia match: three vetoes in order (12-24; Kevin's decision 7 of 12-24; audit reviews 39 and 43).

A match is judged from quantities of the image and of its visit-mates only, never from the order in which images are
processed (mark D-4).  Nothing here changes a match: the result is a label.

  1. BRIGHTNESS.  The absolute-brightness verdict (bp3m.abs_brightness) 'reject'           -> 'not_trusted'
  2. POSITION.
     a. Header aligned to Gaia (WCSNAME contains 'GAIA'): the match's shift from the header WCS
          <= GAIA_HEADER_PX                                                                -> 'trusted'  (basis 'header')
          beyond, fewer than MANY_STARS stars with Gaia motions                            -> 'not_trusted'
          beyond, MANY_STARS or more                                                       -> 'trusted', label 'position differs'
     b. Older header: REFERENCES = images of the same visit, camera and WCSNAME that pass brightness with at least
        REF_MIN_PM stars with Gaia motions AND were found by their OWN search (a property of each image alone; the image
        itself excluded).  An image that was PLACED from a guess (installed by the visit-group pass, the seeded retry, the
        drift search or the sibling way back: input 'placed') was searched for at a sibling's position and must agree with
        it by construction, so it is never a reference (audit review 50, marks D-6 / D-7).
          no reference                                                                     -> 'unchecked'
          nearest reference within SIBLING_PX, image found by its own search               -> 'trusted'  (basis 'siblings')
          nearest reference within SIBLING_PX, image itself placed                         -> 'trusted', label 'placed from sibling'
          MANY_MATCHES or more matches                                                     -> 'trusted', label 'differs from siblings'
          the visit's pointing moves along one line and the image lies on it (line_test)   -> 'trusted', label 'moving pointing'
          otherwise                                                                        -> 'check'    (never a veto)
  3. 'unchecked' and 'check' are LABELS: allowed in a joint fit with the label; not used for GDC labels, not a reference
     for other images, not a position guess for other images.  'not_trusted' is used for nothing.

line_test (audit review 43: the shifts of a moving visit lie on one line and move in STEPS, so a fit against time is the
wrong test).  With at least LINE_MIN_REF references whose shifts span at least LINE_MIN_SPAN px: principal axis through the
references' shifts; their rms distance from it must be <= LINE_PERP_PX; the image passes if it lies within LINE_PERP_PX of
the line and, along it, inside the references' range extended by LINE_STEP_FACTOR times the largest step between
time-adjacent references.  The references are put in a fixed order first, so the result is the same bit for bit
whatever order the caller used (the first form failed its own order test at the end of a visit's range)."""
from __future__ import annotations

import numpy as np

GAIA_HEADER_PX = 3.0      # D1
MANY_STARS = 20           # D1: stars with Gaia motions
SIBLING_PX = 1.5          # D2
REF_MIN_PM = 5            # D2: a reference needs this many stars with Gaia motions (and a brightness 'pass')
MANY_MATCHES = 20         # D2 (review 43): images with this many matches do not need the line test
LINE_MIN_REF = 3
LINE_MIN_SPAN = 3.0       # px: below this the visit is not moving and SIBLING_PX has already decided
LINE_PERP_PX = 1.5
LINE_STEP_FACTOR = 1.5    # along the line: inside the references' range extended by this many times their largest step
REL_BRIGHT_MAG = 4.0      # 'check' branch: more than this from the visit's references' median brightness offset -> not_trusted
REL_BRIGHT_MIN_REF = 2    # ... with at least this many references that have an offset
STATES = ('trusted', 'not_trusted', 'check', 'unchecked')
USABLE_AS_REFERENCE = ('trusted',)      # and only without the labels below
WEAK_LABELS = ('position differs', 'differs from siblings', 'moving pointing', 'placed from sibling')


ORIGIN_HOW = ('own_search', 'second_round', 'group_pass', 'seeded_retry', 'drift_search', 'way_back', 'unknown')


def make_origin(how, search_px=None, guess_from=None, refined_by=None, seed_px=None) -> dict:
    """The 'origin' record of an accepted match (12-25, trust wiring step 1).  how = 'own_search' (search_px = the width
    of the search that found it; required) or a placement from a guess ('group_pass', 'seeded_retry', 'drift_search',
    'way_back'; guess_from = the image(s) that gave the guess, sorted) or 'unknown'.  refined_by: a later pass that
    rematched the image around its OWN solution (the origin stays what it was)."""
    if how not in ORIGIN_HOW:
        raise ValueError(f'match origin: unknown how {how!r}')
    o = {'how': how}
    if how == 'own_search':
        if search_px is None:
            raise ValueError('match origin: an own search must give its search width')
        o['search_px'] = int(search_px)
    if how == 'second_round':     # 12-27 (audit review 189 item 3c): the second round of the widest search (BP3M_XMATCH_PEAK_SEED);
        # one more look at the same window, so it counts as PLACED: it needs an independent check like a guess does
        if search_px is None or seed_px is None:
            raise ValueError('match origin: a second round must give its search width and its seed radius')
        o['search_px'] = int(search_px); o['seed_px'] = float(seed_px)
    if guess_from is not None:
        o['guess_from'] = sorted(str(g) for g in guess_from)
    if refined_by is not None:
        o['refined_by'] = str(refined_by)
    return o


def check_origin(origin, what: str) -> dict:
    """Raise unless origin is a record make_origin could have written (a success without it is a code error)."""
    if not isinstance(origin, dict) or origin.get('how') not in ORIGIN_HOW or (origin['how'] == 'own_search' and 'search_px' not in origin):
        raise ValueError(f'{what}: a success needs an origin record (bp3m.match_trust.make_origin), got {origin!r}')
    return origin


def origin_placed(origin) -> bool:
    """True unless the record says the image was found by its own search.  Missing / not understood = placed."""
    return not (isinstance(origin, dict) and origin.get('how') == 'own_search' and 'search_px' in origin)


def refined_origin(previous_status, by: str) -> dict:
    """Origin of an image that a pass rematched around its OWN earlier solution: the earlier origin, marked refined.
    An earlier status without an origin record (older files) gives 'unknown', which counts as placed."""
    o = (previous_status or {}).get('origin') if isinstance(previous_status, dict) else None
    if not isinstance(o, dict) or o.get('how') not in ORIGIN_HOW:
        return make_origin('unknown', refined_by=by)
    return dict(o, refined_by=str(by))


def gaia_header(wcsname) -> bool:
    return 'GAIA' in str(wcsname or '').upper()


def _placed(r) -> bool:
    """Was the image placed from a guess?  The key is REQUIRED (audit review 51): a caller that forgot it would silently
    reopen the 'agreement by construction' hole, so a missing key is an error.  True / False are taken as given; anything
    else (None, NaN, 'unknown', '') means the origin is not known and counts as PLACED."""
    if 'placed' not in r:
        raise KeyError(f"match_trust: the row of {r.get('image')!r} has no 'placed' key (True: found at a position guessed "
                       f"from another image; False: found by its own search; None: unknown, treated as placed)")
    v = r['placed']
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    return True


def _is_reference(r) -> bool:
    if r.get('header_error'):                  # 12-25 (audit review 59): no WCSNAME could be read: never a reference
        return False
    return (r.get('brightness') == 'pass' and int(r.get('n_gaia_pm') or 0) >= REF_MIN_PM and not _placed(r)
            and np.isfinite(r.get('sx', np.nan)) and np.isfinite(r.get('sy', np.nan)))


def line_test(sx, sy, refs) -> dict:
    """refs: [(sx, sy, t)] of the references (t = exposure start, any unit; NaN allowed).  See the module text."""
    out = {'applies': False, 'on_line': False}
    if len(refs) < LINE_MIN_REF:
        return dict(out, why=f'{len(refs)} reference(s), {LINE_MIN_REF} needed')
    refs = sorted(refs, key=lambda q: (q[0], q[1], q[2] if np.isfinite(q[2]) else 0.0))   # fixed order: the same floating-point
    p = np.array([(a, b) for a, b, _ in refs], float); c = p.mean(axis=0)                 # result whatever order the caller used
    w, v = np.linalg.eigh(np.cov((p - c).T))
    ax = v[:, 1]; along = (p - c) @ ax; perp = (p - c) @ v[:, 0]
    span = float(along.max() - along.min()); rms = float(np.sqrt(np.mean(perp ** 2)))
    out.update(span=span, ref_perp_rms=rms, angle_deg=float(np.degrees(np.arctan2(ax[1], ax[0])) % 180.0))
    if span < LINE_MIN_SPAN:
        return dict(out, why=f'references span {span:.1f} px: the pointing does not move')
    if rms > LINE_PERP_PX:
        return dict(out, why=f'references are not on one line (rms {rms:.1f} px)')
    t = np.array([q for _, _, q in refs], float)
    o = np.argsort(t) if np.isfinite(t).all() else np.argsort(along)
    step = float(np.abs(np.diff(along[o])).max()) if len(o) > 1 else 0.0
    d = np.array([sx, sy], float) - c; a0 = float(d @ ax); p0 = float(abs(d @ v[:, 0]))
    inside = (along.min() - LINE_STEP_FACTOR * step) <= a0 <= (along.max() + LINE_STEP_FACTOR * step)
    return dict(out, applies=True, perp=p0, along=a0, step=step, on_line=bool(p0 <= LINE_PERP_PX and inside),
                why='' if (p0 <= LINE_PERP_PX and inside) else (f'{p0:.1f} px from the line' if p0 > LINE_PERP_PX
                                                              else 'beyond the range the pointing covers'))


def judge_image(r: dict, mates: list) -> dict:
    """r and each mate: dict(image, visit, camera, wcs, sx, sy, n, n_gaia_pm, brightness, t, placed, br_offset).
    br_offset (optional) = the image's brightness value minus its camera+filter reference, mag.  mates = the other accepted
    images of the visit (any order; only those that qualify as references are used)."""
    res = {'image': r.get('image'), 'state': None, 'basis': '', 'label': '', 'why': '', 'n_ref': 0, 'd_ref': None, 'shift': None}
    if r.get('brightness') == 'reject':
        return dict(res, state='not_trusted', basis='brightness', why='absolute brightness')
    if r.get('header_error'):                  # two images with the same read error must not vouch for each other
        return dict(res, state='unchecked', why=f"header not readable ({r.get('header_error')})")
    sx, sy = float(r.get('sx', np.nan)), float(r.get('sy', np.nan))
    if not (np.isfinite(sx) and np.isfinite(sy)):
        return dict(res, state='unchecked', why='no shift recorded')
    if gaia_header(r.get('wcs')):
        sh = float(np.hypot(sx, sy)); res['shift'] = sh
        if sh <= GAIA_HEADER_PX:
            return dict(res, state='trusted', basis='header')
        if int(r.get('n_gaia_pm') or 0) >= MANY_STARS:
            return dict(res, state='trusted', basis='header', label='position differs', why=f'{sh:.1f} px from a Gaia-aligned header')
        return dict(res, state='not_trusted', basis='header', why=f'{sh:.1f} px from a Gaia-aligned header with {int(r.get("n_gaia_pm") or 0)} star(s)')
    refs = [m for m in mates if m.get('image') != r.get('image') and m.get('visit') == r.get('visit')
            and m.get('camera') == r.get('camera') and str(m.get('wcs')) == str(r.get('wcs')) and _is_reference(m)]
    res['n_ref'] = len(refs)
    if not refs:
        return dict(res, state='unchecked', why='no reference image in the visit')
    d = min(float(np.hypot(m['sx'] - sx, m['sy'] - sy)) for m in refs); res['d_ref'] = d
    if d <= SIBLING_PX:
        if _placed(r):
            return dict(res, state='trusted', basis='siblings', label='placed from sibling',
                        why='found at a position guessed from a visit-mate; agrees with an image found by its own search')
        return dict(res, state='trusted', basis='siblings')
    if int(r.get('n') or 0) >= MANY_MATCHES:
        return dict(res, state='trusted', basis='matches', label='differs from siblings', why=f'{d:.1f} px from the nearest reference')
    lt = line_test(sx, sy, [(m['sx'], m['sy'], m.get('t', np.nan)) for m in refs])
    if lt['on_line']:
        return dict(res, state='trusted', basis='line', label='moving pointing', why=f"{lt['perp']:.1f} px from the visit's line")
    # Visit-relative brightness (audit review 52, marks D-8 / D-9), ONLY here in the 'check' branch: the image's offset from
    # its filter's reference against the median offset of the visit's references.  The limit REL_BRIGHT_MAG was chosen by
    # the audit AFTER seeing the data (9,872 position-confirmed images with fewer than 20 Gaia-motion stars: largest 3.6).
    off = r.get('br_offset', np.nan); off = float(off) if off is not None else np.nan
    ro = [float(m['br_offset']) for m in refs if m.get('br_offset') is not None and np.isfinite(float(m['br_offset']))]
    if int(r.get('n_gaia_pm') or 0) < MANY_STARS and np.isfinite(off) and len(ro) >= REL_BRIGHT_MIN_REF:
        rel = off - float(np.median(ro))
        if abs(rel) > REL_BRIGHT_MAG:
            return dict(res, state='not_trusted', basis='relative brightness',
                        why=f"{d:.1f} px from the nearest reference and {rel:+.1f} mag from the visit's {len(ro)} reference(s)")
    return dict(res, state='check', why=f"{d:.1f} px from the nearest reference; line test: {lt.get('why')}")


def judge_field(rows: list) -> dict:
    """{image: result} for the accepted images of one field.  Order independent by construction (D-4)."""
    by = {}
    for r in rows:
        by.setdefault((r.get('visit'), r.get('camera')), []).append(r)
    return {r['image']: judge_image(r, by[(r.get('visit'), r.get('camera'))]) for r in rows}


def usable(res: dict) -> dict:
    """What a result may be used for."""
    s, weak = res['state'], bool(res.get('label'))
    return {'joint_fit': s in ('trusted', 'check', 'unchecked'), 'gdc_labels': s == 'trusted' and not weak,
            'reference_or_guess': s == 'trusted' and not weak}
