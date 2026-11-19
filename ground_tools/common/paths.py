"""Input / output roots for the ground calibration tools (ground_tools/).

Environment variables
---------------------
GROUND_DATA_ROOT  read-only input root (UNIONS store, cfht_sextractor frames / catalogues, gd1 raw inputs, DELVE, Rubin,
                  LVD, ...).  Default: /bootes_raid6/users/kmckinnon/bp3m (kmckinnon's data tree, read only).
GROUND_WORK_ROOT  output root.  REQUIRED by every script that writes; there is no default.  Every output dir hangs off it
                  (e.g. $GROUND_WORK_ROOT/ground_xycal, $GROUND_WORK_ROOT/cfht_sextractor/gd1).
SEXTR_BIN         directory holding the SExtractor (sex) and PSFEx (psfex) binaries.  Default: $CONDA_PREFIX/bin.

lib_dir (PSF/GDC/QSO library) is not a ground_tools variable: it comes from $BP3M_HOME/config.toml as in bp3m.

guard_output(path) refuses any output path that resolves into kmckinnon's trees unless the current user is
jupyter-kmckinnon.  It is called wherever an output root is resolved (work_root() calls it).
"""
import os
import pwd
from pathlib import Path

DEFAULT_DATA_ROOT = '/bootes_raid6/users/kmckinnon/bp3m'                      # read-only default input root
PROTECTED_OWNER = 'jupyter-kmckinnon'                                          # guard constant
PROTECTED_ROOTS = ('/bootes_raid6/users/kmckinnon', '/home/jupyter-kmckinnon')  # guard constants

_WORK_HELP = ('GROUND_WORK_ROOT is not set.  It is the output root of the ground tools and has no default; set it to a '
              'directory of your own, e.g.  export GROUND_WORK_ROOT=/bootes_raid6/users/$USER/cfht_work')


def current_user():
    """login name of the real uid (not $USER, which can be stale under sudo / su)."""
    try:
        return pwd.getpwuid(os.getuid()).pw_name
    except KeyError:
        return os.environ.get('USER', str(os.getuid()))


def _candidates(path):
    p = Path(path).expanduser()
    out = {Path(os.path.abspath(p))}
    try:
        out.add(p.resolve())            # follows symlinks (e.g. ~/data_kevin, /home/jupyter-kmckinnon/data_bootes)
    except (OSError, RuntimeError):
        pass
    return out


def _protected_roots():
    roots = set()
    for r in PROTECTED_ROOTS:
        roots |= _candidates(r)
    return roots


def is_protected(path):
    """True if path (as given, or after resolving symlinks) lies inside one of kmckinnon's trees."""
    roots = _protected_roots()
    return any(c == r or r in c.parents for c in _candidates(path) for r in roots)


def guard_output(path, user=None):
    """Return Path(path); raise PermissionError if it lies in kmckinnon's trees and the user is not jupyter-kmckinnon.

    user: override of the current user (tests only)."""
    user = user or current_user()
    if user != PROTECTED_OWNER and is_protected(path):
        res = sorted(str(c) for c in _candidates(path))
        raise PermissionError(f'refusing to write to {path} (resolves to {", ".join(res)}): it is inside kmckinnon\'s tree '
                              f'({", ".join(PROTECTED_ROOTS)}).  Use an output dir of your own (GROUND_WORK_ROOT, '
                              f'--output_dir, --field-root).')
    return Path(path)


def data_root(*parts):
    """read-only input root ($GROUND_DATA_ROOT, default kmckinnon's bp3m data tree), joined with parts."""
    return Path(os.environ.get('GROUND_DATA_ROOT') or DEFAULT_DATA_ROOT).joinpath(*parts)


def work_root(*parts, user=None):
    """output root $GROUND_WORK_ROOT joined with parts; SystemExit if unset, PermissionError via guard_output."""
    w = os.environ.get('GROUND_WORK_ROOT')
    if not w:
        raise SystemExit(_WORK_HELP)
    p = Path(w).expanduser().joinpath(*parts)
    guard_output(p, user=user)
    return p


def sextr_bin():
    """dir with sex / psfex: $SEXTR_BIN, else $CONDA_PREFIX/bin, else None (then PATH decides)."""
    b = os.environ.get('SEXTR_BIN')
    if b:
        return Path(b)
    c = os.environ.get('CONDA_PREFIX')
    return Path(c) / 'bin' if c else None


def lib_dir():
    """bp3m lib_dir: lib_dir of $BP3M_HOME/config.toml (bp3m.pipeline.qso_vetting._resolve_lib_dir, which also checks that the
    QSO catalogues are there), else $GROUND_DATA_ROOT/../bp3m_lib (= /bootes_raid6/users/kmckinnon/bp3m_lib by default).
    Read only."""
    try:
        from bp3m.pipeline.qso_vetting import _resolve_lib_dir
        return Path(_resolve_lib_dir(None))
    except Exception:
        return data_root().parent / 'bp3m_lib'
