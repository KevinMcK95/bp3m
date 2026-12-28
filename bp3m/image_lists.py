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


def has_polariser(filters) -> bool:
    """True when a MAST filter string ('F606W;POL0V') or a sequence of filter names holds a polariser element (POL...)."""
    parts = filters.split(';') if isinstance(filters, str) else list(filters)
    return any(str(p or '').strip().upper().startswith('POL') for p in parts)


def polariser_reason(h0) -> str | None:
    """Why an HST exposure taken through a polariser is not processed, else None (Kevin 2026-12-28; audit reviews 316, 317).

    Rule on the primary header alone: FILTER1 or FILTER2 (ACS; FILTER for completeness) starts with POL.  The distortion
    table, the PSF and the zero point are chosen by the science filter only, and none exists for the pair: the plate scale
    of the 18 exposures of visit j8gh08 is 0.7 to 0.8 per cent off, their fits 3 to 5 px.
    """
    names = [str(h0.get(k, '') or '').strip() for k in ('FILTER', 'FILTER1', 'FILTER2')]
    if not has_polariser(names):
        return None
    return f"polariser: no distortion table ({'+'.join(n for n in names if n)})"
