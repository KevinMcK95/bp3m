"""Sibling "way back" for a candidate match that the look-elsewhere chance test rejected in the +-1000 px search
(Kevin 12-24 via the audit; design AUTHOR_RESPONSE R165, audit reviews 44, 49).  PURE: no files, no pipeline state.

Why: the chance test over the whole search rightly rejects a candidate of few stars, but true visits of sparse fields
(GD-1) are lost with it.  Agreement with visit-mates is evidence the search did not have, PROVIDED the mates are
independent of the candidate and of each other's guesses, and everybody has normal brightness (the spike matches of a
visit agree with each other too; they are ~7 mag off).

A VOUCHER is a visit-mate (same visit, camera and WCSNAME = the same header type, so that a shift from the header means
the same thing) that
  (a) is an accepted match,                                (b) was found by its OWN search (key 'placed' REQUIRED:
  (c) has the brightness verdict 'pass' and is within          True / False as given, anything else = unknown = placed),
      VOUCH_MAG of its filter reference,                   (d) has at least VOUCH_MIN_MATCHES matches.
The candidate returns if its own brightness verdict is 'pass' and it is within VOUCH_MAG of its reference, and at
least VOUCH_MIN vouchers have a shift within VOUCH_PX of the candidate's.  It can never vouch for itself.
A candidate that the BRIGHTNESS gate rejected never returns this way (only reason 'chance' is admitted).

A returned match is installed with accepted_by = 'siblings'; it counts as PLACED for every later decision
(match_trust: never a reference, never a GDC label; never a voucher here).  Visits whose pointing moves cannot pass a
VOUCH_PX test and are not helped; they stay with the drift search."""
import numpy as np

VOUCH_PX = 1.5            # voucher's shift within this of the candidate's
VOUCH_MIN = 3             # at least this many vouchers must agree
VOUCH_MAG = 1.0           # candidate and vouchers: within this of the filter's normal brightness
VOUCH_MIN_MATCHES = 5     # a voucher with fewer matches does not count
ADMITTED_REASONS = ('chance',)


def _placed(r) -> bool:
    if 'placed' not in r:
        raise KeyError(f"sibling_way_back: the row of {r.get('image')!r} has no 'placed' key")
    v = r['placed']
    return bool(v) if isinstance(v, (bool, np.bool_)) else True


def _normal_brightness(r) -> bool:
    o = r.get('br_offset')
    return r.get('brightness') == 'pass' and o is not None and np.isfinite(float(o)) and abs(float(o)) <= VOUCH_MAG


def is_voucher(m: dict, cand: dict) -> bool:
    return (m.get('image') != cand.get('image') and bool(m.get('accepted'))
            and m.get('visit') == cand.get('visit') and m.get('camera') == cand.get('camera')
            and str(m.get('wcs')) == str(cand.get('wcs'))
            and not _placed(m) and _normal_brightness(m) and int(m.get('n') or 0) >= VOUCH_MIN_MATCHES
            and np.isfinite(float(m.get('sx', np.nan))) and np.isfinite(float(m.get('sy', np.nan))))


def decide(cand: dict, mates: list) -> dict:
    """cand: dict(image, visit, camera, wcs, sx, sy, n, brightness, br_offset, rejected_by).
    mates: dicts with the same keys plus accepted (bool) and placed (required).
    Returns dict(accept, why, vouchers=[(image, distance px)], n_vouchers, n_agree)."""
    res = {'image': cand.get('image'), 'accept': False, 'why': '', 'vouchers': [], 'n_vouchers': 0, 'n_agree': 0}
    if cand.get('rejected_by') not in ADMITTED_REASONS:
        return dict(res, why=f"rejected by {cand.get('rejected_by')!r}: no way back")
    if not _normal_brightness(cand):
        return dict(res, why=f"candidate brightness: verdict {cand.get('brightness')!r}, offset {cand.get('br_offset')}")
    sx, sy = float(cand.get('sx', np.nan)), float(cand.get('sy', np.nan))
    if not (np.isfinite(sx) and np.isfinite(sy)):
        return dict(res, why='candidate has no shift')
    v = sorted((m for m in mates if is_voucher(m, cand)), key=lambda m: str(m.get('image')))
    d = [(str(m['image']), float(np.hypot(float(m['sx']) - sx, float(m['sy']) - sy))) for m in v]
    agree = [(i, round(x, 3)) for i, x in d if x <= VOUCH_PX]
    res.update(n_vouchers=len(v), n_agree=len(agree), vouchers=agree)
    if len(agree) >= VOUCH_MIN:
        return dict(res, accept=True, why=f'{len(agree)} of {len(v)} voucher(s) within {VOUCH_PX} px')
    return dict(res, why=f'{len(agree)} of {len(v)} voucher(s) within {VOUCH_PX} px; {VOUCH_MIN} needed')
