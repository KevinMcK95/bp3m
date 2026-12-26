"""Images MARKED failed (12-25, audit review 95 item 1).

A mark is a keyed cross-match status file of the image (xmatch_status_<key>.json) with status 'failed' and a 'marked_by'
entry, written by a marking tool after a decision (the spike matches of the brightness gate, moving-target exposures,
exposures with trailed stars).  A marked image is not matched, not rematched, never a seed and gets no label, under ANY
key, until the restore tool puts its old status file back.

A run with another key writes a 'failed' status that COPIES the mark ('mark_copied_from' names the file it came from).
A copy is not a mark by itself: it counts only while the file it names still carries the mark, so a restore lifts the
copies too."""
import json
from pathlib import Path


def _read(p):
    try:
        st = json.loads(Path(p).read_text())
        return st if isinstance(st, dict) else None
    except Exception:
        return None


def marked_record(img_dir) -> tuple:
    """(record or None, [names of unreadable status files]).  record: status_file, marked_by, reason of the mark itself."""
    d = Path(img_dir); unread = []; own = None
    for p in sorted(d.glob('xmatch_status_*.json')):
        st = _read(p)
        if st is None:
            unread.append(p.name); continue
        if st.get('status') == 'failed' and st.get('marked_by') and not st.get('mark_copied_from') and own is None:
            own = {'status_file': p.name, 'marked_by': str(st['marked_by']), 'reason': str(st.get('reason', ''))}
    return own, unread


def is_marked(img_dir) -> bool:
    return marked_record(img_dir)[0] is not None


def copy_fields(rec: dict) -> dict:
    """Fields of the 'failed' status a run with another key writes for a marked image."""
    return {'reason': f"marked failed ({rec['marked_by']}): {rec['reason']}", 'marked_by': rec['marked_by'],
            'mark_copied_from': rec['status_file']}


def refuse_success(img_dir, what: str) -> None:
    rec = marked_record(img_dir)[0]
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
    st = _read(Path(img_dir) / str(src))
    return not (st is not None and st.get('status') == 'failed' and st.get('marked_by') and not st.get('mark_copied_from'))
