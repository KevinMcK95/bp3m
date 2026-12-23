"""Synthetic field folders (audit YS-02, 12-23).

A field folder whose inputs (Gaia table, field-mode file, HST catalogues, match files) were GENERATED carries the marker file
SYNTHETIC_FIELD.json in its top level: a JSON object with "synthetic": true plus whatever the generator records (generator,
seed, truth file, date).  Rules, the same for every stage:

  marker present, consent absent   -> stop   (a normal command cannot process a synthetic folder by accident)
  consent given, marker absent     -> stop   (real data cannot be labelled synthetic)
  marker present, but the folder holds a result folder whose run_config.json is NOT marked synthetic,
  or the folder lies under a root listed in BP3M_PRODUCTION_ROOTS (os.pathsep-separated)
                                   -> stop   (no synthetic run inside a production folder)

Consent is the environment variable BP3M_SYNTHETIC_OK=1; `bp3m --synthetic_field` sets it for the run and its workers.
Every run_config.json written in such a run carries "synthetic": true and the marker's content ("synthetic_marker").
Later stages that start from an alignment check its record with check_record().

Nothing in the solver, the loader's cuts or the priors looks at any of this: a synthetic run takes the production path."""
import json
import os
from pathlib import Path

MARKER = 'SYNTHETIC_FIELD.json'
ENV = 'BP3M_SYNTHETIC_OK'
ROOTS_ENV = 'BP3M_PRODUCTION_ROOTS'


def allowed(environ=None) -> bool:
    return (os.environ if environ is None else environ).get(ENV, '') == '1'


def read_marker(field_dir):
    """The marker's content (dict) or None if the folder has no marker.  A marker that is not a JSON object with
    "synthetic": true is an error, not 'no marker'."""
    p = Path(field_dir) / MARKER
    if not p.is_file():
        return None
    try:
        m = json.load(open(p))
    except Exception as e:
        raise SystemExit(f'synthetic field: unreadable {p}: {e}')
    if not isinstance(m, dict) or m.get('synthetic') is not True:
        raise SystemExit(f'synthetic field: {p} must be a JSON object with "synthetic": true')
    return m


def _real_results(field_dir):
    out = []
    for cfg in sorted(Path(field_dir).glob('*/run_config.json')) + sorted(Path(field_dir).glob('*/*/run_config.json')):
        try:
            c = json.load(open(cfg))
        except Exception:
            out.append(cfg); continue
        if not (isinstance(c, dict) and c.get('synthetic') is True):
            out.append(cfg)
    return out


def guard(field_dir, stage: str, environ=None):
    """Apply the rules to field_dir.  Returns the marker's content for a permitted synthetic run, None for a normal run."""
    field_dir = Path(field_dir)
    m = read_marker(field_dir)
    ok = allowed(environ)
    if m is None:
        if ok:
            raise SystemExit(f'{stage}: {ENV}=1 / --synthetic_field given, but {field_dir} has no {MARKER}: real data is never '
                             f'labelled synthetic.')
        return None
    if not ok:
        raise SystemExit(f'{stage}: {field_dir} is a SYNTHETIC field ({MARKER}).  Give --synthetic_field (or {ENV}=1) to run it.')
    real_dir = os.path.realpath(field_dir)
    for root in filter(None, (os.environ if environ is None else environ).get(ROOTS_ENV, '').split(os.pathsep)):
        r = os.path.realpath(root)
        if real_dir == r or real_dir.startswith(r.rstrip(os.sep) + os.sep):
            raise SystemExit(f'{stage}: synthetic field {field_dir} lies under the production root {root}: refused.')
    real = _real_results(field_dir)
    if real:
        raise SystemExit(f'{stage}: {field_dir} carries {MARKER} but holds {len(real)} result folder(s) not marked synthetic '
                         f'(first: {real[0]}): refused.')
    return m


def record(field_dir) -> dict:
    """Keys every run_config.json of a synthetic run carries ({} for a normal run).  Calls no guard: the caller has."""
    m = read_marker(field_dir)
    return {} if m is None else {'synthetic': True, 'synthetic_marker': m}


def record_for_output(output_dir, environ=None) -> dict:
    """record() for a RESULT folder: the marker is looked for in output_dir's parents (a joint result folder is one level
    below the field folder, an individual fit two).  Consent without any marker above is an error (guard() should have stopped
    the run); a marker without consent likewise."""
    p = Path(output_dir).resolve()
    for d in list(p.parents)[:3]:
        if (d / MARKER).is_file():
            if not allowed(environ):
                raise SystemExit(f'synthetic field: {d} is synthetic but {ENV} is not set; refusing to write {p}')
            return record(d)
    if allowed(environ):
        raise SystemExit(f'synthetic field: {ENV}=1 but no {MARKER} above {p}; refusing to write a result marked synthetic')
    return {}


def check_record(cfg, stage: str, upstream: str, environ=None) -> None:
    """A later stage starting from an alignment: its 'synthetic' record and the consent must agree."""
    syn = bool((cfg or {}).get('synthetic'))
    ok = allowed(environ)
    if syn and not ok:
        raise SystemExit(f'{stage}: the {upstream} alignment is SYNTHETIC.  Set {ENV}=1 to use it.')
    if ok and not syn:
        raise SystemExit(f'{stage}: {ENV}=1 is set, but the {upstream} alignment is not marked synthetic: refused.')
