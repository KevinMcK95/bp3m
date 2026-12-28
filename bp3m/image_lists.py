"""The per-telescope image lists of a field that Step 2 (download) writes:
    <field>/<TEL>/<field>_selected_obsids.json   (the run's selection)      <field>/<TEL>/<field>_failed_obsids.json
12-27 (merge points INT-A, C, G; audit reviews 153, 163, 164): one reader.  A missing list is None / empty; a list that EXISTS and
cannot be read raises an error naming the file (it was swallowed: the failed observations came back, or every image was taken)."""
import json
from pathlib import Path


def path(field_dir, telescope, what):
    field_dir = Path(field_dir)
    return field_dir / str(telescope).upper() / f'{field_dir.name}_{what}_obsids.json'


def _read(p, kinds):
    if not p.exists():
        return None
    try:
        v = json.loads(p.read_text())
    except Exception as e:
        raise RuntimeError(f'image list {p} exists but cannot be read ({type(e).__name__}: {e}); run Step 2 again or restore it '
                           f'(no fallback)') from e
    if not isinstance(v, kinds):
        raise RuntimeError(f'image list {p} exists but holds a {type(v).__name__}, not a list of images (no fallback)')
    return v


def selected(field_dir, telescope):
    """The selected observations of an image telescope (list), or None when there is no list."""
    return _read(path(field_dir, telescope, 'selected'), list)


def failed(field_dir, telescopes):
    """{observation: reason} of the failed observations of the telescopes; {} without a list."""
    out = {}
    for t in telescopes:
        v = _read(path(field_dir, t, 'failed'), (list, dict)) or {}
        out.update(v if isinstance(v, dict) else {o: 'failed' for o in v})
    return out
