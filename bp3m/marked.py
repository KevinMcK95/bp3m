"""Images MARKED failed (12-25, audit reviews 95 to 97).

A mark is a keyed cross-match status file of the image (xmatch_status_<key>.json) with status 'failed' and a 'marked_by'
entry, written by a marking tool after a decision.  There are TWO KINDS (review 97):

 'exposure'  the exposure itself is unusable (moving target, trailed stars).  The image is not matched, not rematched,
             never a seed, gets no label and is read by no stage, under ANY key, until the restore tool puts its old
             status file back.  A run with another key writes a 'failed' status that COPIES the mark
             ('mark_copied_from'); a copy counts only while the file it names still carries the mark.
 'match'     the MATCH of one key was false (the spike matches of the brightness gate); the exposure may be good.  The
             verdict holds for that key's file only: that key is 'failed' (no reader, no label takes it).  The image MAY
             be matched again by its own search, a retry or the group pass.  A new solution within NEAR_PX of the
             marked shift (when the mark stores one: 'marked_shift') is refused; a failed new attempt does not erase
             the mark; an accepted new solution keeps the old mark inside its status ('superseded_mark').

An EXPOSURE that is in several fields has a folder in each, and a mark lives in one of them.  So every exposure mark is also
written into ONE list, data/unusable_exposures.csv (12-28, audit review 356 item 2): an exposure of that list counts as
marked in every field, whatever its own status files say.  Lifting a mark = the restore tool AND the line of the list.

The kind is explicit ('mark_kind') or derived from the record the marking tool wrote; an unknown kind is an ERROR."""
import csv
import json
from pathlib import Path

KINDS = ('exposure', 'match')
NEAR_PX = 5.0
LIST = Path(__file__).resolve().parent / 'data' / 'unusable_exposures.csv'
_LISTED = {}          # path of the list -> {image: record}


def _read(p):
    try:
        st = json.loads(Path(p).read_text())
        return st if isinstance(st, dict) else None
    except Exception:
        return None


def _is_mark(st) -> bool:
    return bool(isinstance(st, dict) and st.get('status') == 'failed' and st.get('marked_by') and not st.get('mark_copied_from'))


def kind_of(st: dict) -> str:
    """'exposure' or 'match' of a mark; ValueError when it cannot be told (never guessed)."""
    k = st.get('mark_kind')
    if k is not None:
        if k not in KINDS:
            raise ValueError(f"mark kind {k!r}: must be one of {KINDS}")
        return k
    if isinstance(st.get('moving_target'), dict) or isinstance(st.get('trailed_stars'), dict) or isinstance(st.get('polariser'), dict):
        return 'exposure'                      # mark_action_mt*.py / mark_action_tr*.py / mark_action_pol.py
    if str(st.get('marked_by', '')).startswith('mark_action.py') and isinstance(st.get('abs_brightness'), dict):
        return 'match'                         # the spike matches of the brightness gate (GATE296/mark_action.py)
    raise ValueError(f"mark by {st.get('marked_by')!r}: its kind (exposure / match) is neither stated ('mark_kind') nor "
                     f"told by a moving_target / trailed_stars / polariser / abs_brightness record; refusing to guess")


def _rec(p: Path, st: dict) -> dict:
    sh = st.get('marked_shift')
    return {'status_file': p.name, 'kind': kind_of(st), 'marked_by': str(st['marked_by']), 'reason': str(st.get('reason', '')),
            'shift': [float(sh[0]), float(sh[1])] if isinstance(sh, (list, tuple)) and len(sh) == 2 else None}


def marks(img_dir) -> tuple:
    """([records of every mark of the image], [names of unreadable status files])."""
    d = Path(img_dir); out, unread = [], []
    for p in sorted(d.glob('xmatch_status_*.json')):
        st = _read(p)
        if st is None:
            unread.append(p.name); continue
        if _is_mark(st):
            out.append(_rec(p, st))
    return out, unread


def listed(image: str) -> "dict | None":
    """The record of an exposure on the list of unusable exposures, or None.  A missing list or one without its columns is an error."""
    k = str(LIST)
    if k not in _LISTED:
        with open(LIST, newline='') as f:
            _LISTED[k] = {r['image']: {'status_file': LIST.name, 'kind': 'exposure', 'marked_by': r['marked_by'],
                                       'reason': f"{r['reason']} (marked in {r['marked_in']})", 'shift': None} for r in csv.DictReader(f)}
    return _LISTED[k].get(str(image))


def copies(data_root, image: str, telescope: str = 'HST') -> list:
    """[(field, image folder, its own exposure mark or None)] of every field folder that holds the exposure: what a marking
    tool must show before it marks one of them."""
    out = []
    for f in sorted(p for p in Path(data_root).iterdir() if p.is_dir()):
        d = f / telescope / 'mastDownload' / telescope / str(image)
        if d.is_dir():
            out.append((f.name, d, next((r for r in marks(d)[0] if r['kind'] == 'exposure'), None)))
    return out


def exposure_mark(img_dir):
    return marked_record(img_dir)[0]


def marked_record(img_dir) -> tuple:
    """(the EXPOSURE mark of the image or None, [unreadable status files]): the mark that blocks the image under any key."""
    m, unread = marks(img_dir)
    return next((r for r in m if r['kind'] == 'exposure'), None) or listed(Path(img_dir).name), unread


def is_marked(img_dir) -> bool:
    """True for an exposure mark (the image is unusable under any key)."""
    return exposure_mark(img_dir) is not None


def match_marks(img_dir) -> list:
    return [r for r in marks(img_dir)[0] if r['kind'] == 'match']


def match_mark_of_status(status_path):
    """The 'match' mark that belongs to THIS key's status file: the file is the mark itself, or a later success that
    keeps it ('superseded_mark').  None otherwise."""
    p = Path(status_path); st = _read(p) if p.exists() else None
    if st is None:
        return None
    if _is_mark(st) and kind_of(st) == 'match':
        return _rec(p, st)
    sm = st.get('superseded_mark')
    return dict(sm) if isinstance(sm, dict) and sm.get('kind') == 'match' else None


def status_is_match_mark(status_path) -> bool:
    p = Path(status_path); st = _read(p) if p.exists() else None
    return bool(st is not None and _is_mark(st) and kind_of(st) == 'match')


def marked_shifts(img_dir) -> list:
    """Every shift a 'match' mark of the image stores, under ANY key: marks that stand, and marks kept inside a later
    success ('superseded_mark').  [{'shift': [sx, sy], 'status_file': ..., 'marked_by': ...}]"""
    out = []
    for p in sorted(Path(img_dir).glob('xmatch_status_*.json')):
        m = match_mark_of_status(p)
        if m is not None and m.get('shift'):
            out.append({'shift': [float(m['shift'][0]), float(m['shift'][1])], 'status_file': m.get('status_file', p.name), 'marked_by': m.get('marked_by', '')})
    return out


def refuse_new_solution(status_path, transformation_csv):
    """Reason (text) when a new solution lies within NEAR_PX of a shift that ANY 'match' mark of the image stores, under
    any key (audit review 98: a false place on the sky does not become true with another key).  <status_path> is the
    status file of the key being written; only its folder matters.  None when no mark of the image stores a shift, or
    the new shift is elsewhere / cannot be read."""
    ms = marked_shifts(Path(status_path).parent)
    if not ms:
        return None
    from bp3m.pipeline.trust_table import shift_of
    sx, sy = shift_of(transformation_csv)
    for m in ms:
        d = ((sx - m['shift'][0]) ** 2 + (sy - m['shift'][1]) ** 2) ** 0.5
        if d == d and d <= NEAR_PX:
            return (f"new solution at shift ({sx:.1f}, {sy:.1f}) px lies {d:.1f} px from the marked shift "
                    f"({m['shift'][0]:.1f}, {m['shift'][1]:.1f}) of {m['status_file']} ({m['marked_by']}): refused")
    return None


def copy_fields(rec: dict) -> dict:
    """Fields of the 'failed' status a run with another key writes for an EXPOSURE-marked image."""
    return {'reason': f"marked failed ({rec['marked_by']}): {rec['reason']}", 'marked_by': rec['marked_by'],
            'mark_copied_from': rec['status_file']}


def refuse_success(img_dir, what: str) -> None:
    rec = exposure_mark(img_dir)
    if rec is not None:
        raise RuntimeError(f"{what}: {Path(img_dir).name} is marked failed ({rec['marked_by']}; {rec['status_file']}); "
                           f"no success may be recorded for it. Only the restore tool lifts a mark.")


def lifted_copy(img_dir, status: dict) -> bool:
    """True when <status> is the COPY of a mark ('mark_copied_from') whose source no longer carries the mark (the restore
    tool put the old status back, or the file is gone).  Such a status is no verdict on the image: it is matched again
    (audit review 96 item 1: before, it was read as 'previously failed' and the image stayed failed under that key)."""
    src = (status or {}).get('mark_copied_from')
    if not src:
        return False
    if listed(Path(img_dir).name) is not None:
        return False
    return not _is_mark(_read(Path(img_dir) / str(src)))
