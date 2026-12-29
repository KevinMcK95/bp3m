"""Three opt-in rules of the HST-Gaia matcher (12-28; audit reviews 247-353; tested as E, G3 and F of ROUND2/egz).  HST ONLY: a
JWST image ignores them (its matcher has its own limit on position errors, anchors and gates).  All off = nothing changes.

  BP3M_XMATCH_HST_ERR_MAX  off | px    (E; tested: 1.0)  detections whose stated position error is above this take no part
  BP3M_XMATCH_TIGHT_GATE   off | on    (G3)  the width gate looks at the well-measured stars only (own motion, predicted place good to
                                             < 0.5 px) when there are >= 4 of them; its limit is the width random pairs reach once in
                                             1,000 for that number of stars, 1.0 px from 25 on.  Fewer than 4: the ordinary gate
  BP3M_XMATCH_NEXT_TIER    off | on    (F)   when every candidate of a discovery tier is refused, the next tier is tried (before: only when a
                                             tier gave no candidate at all); the false-alarm probability is multiplied by the
                                             number of tiers judged

They are NOT part of the match key.  A match made with any of them carries 'match_rules' in its status file."""
from __future__ import annotations

import os

import numpy as np

ERR_ENV, GATE_ENV, TIER_ENV = 'BP3M_XMATCH_HST_ERR_MAX', 'BP3M_XMATCH_TIGHT_GATE', 'BP3M_XMATCH_NEXT_TIER'
GATE_MIN_ROWS = 4
GATE_ERR_PX = 0.5
# width that random pairs (uniform in a disc of 5 x 0.55 px) reach once in 1,000 trials, by number of rows (ROUND2/egz/g3_fit_sim.py)
GATE_N = (4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 20, 25)
GATE_PX = (0.333, 0.447, 0.501, 0.504, 0.588, 0.665, 0.730, 0.777, 0.804, 0.882, 0.971, 1.0)


def _env(env):
    return os.environ if env is None else env


def hst_err_max(env=None) -> float:
    """Limit in px; 0 = off."""
    v = str(_env(env).get(ERR_ENV, '') or '').strip().lower()
    if v in ('', 'off'):
        return 0.0
    try:
        r = float(v)
    except ValueError:
        r = float('nan')
    if not (np.isfinite(r) and r > 0):
        raise ValueError(f"{ERR_ENV}={v!r}: 'off' or a limit in px (> 0)")
    return r


def _switch(name, env) -> bool:
    v = str(_env(env).get(name, '') or '').strip().lower() or 'off'
    if v not in ('on', 'off'):
        raise ValueError(f"{name}={v!r}: 'on' or 'off'")
    return v == 'on'


def tight_gate(env=None) -> bool:
    return _switch(GATE_ENV, env)


def next_tier(env=None) -> bool:
    return _switch(TIER_ENV, env)


def gate_limit(n: int) -> float:
    return float(np.interp(n, GATE_N, GATE_PX))


def effective(name):
    """Reader of one switch for the run's record (bp3m.run_provenance)."""
    if name == ERR_ENV:
        return lambda env: 'off' if not hst_err_max(env) else format(hst_err_max(env), 'g')
    return lambda env: 'on' if _switch(name, env) else 'off'


def record(params_meta: "dict | None", work=None) -> dict:
    """What a status file of a match attempt made NOW must carry: the rules and the motion used ({} with all switches off).
    params_meta = the image's match params: a JWST set ('jwst_xmatch_version') ignores the three rules, so none is recorded."""
    from gaia_cross_match import local_fill
    if 'jwst_xmatch_version' in (params_meta or {}):
        return local_fill.record(work)
    r = {k: effective(k)(os.environ) for k in (ERR_ENV, GATE_ENV, TIER_ENV)}
    return {**local_fill.record(work), **({'match_rules': r} if any(v != 'off' for v in r.values()) else {})}
