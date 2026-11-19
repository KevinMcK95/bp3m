"""Shim for the plain-file scripts of ground_tools: puts the checkout this file lives in on sys.path (appended, so PYTHONPATH
and earlier entries keep priority) and re-exports ground_tools.common.paths.  Identical copies sit next to the scripts."""
import sys
from pathlib import Path

for _p in Path(__file__).resolve().parents:
    if (_p / 'ground_tools' / 'common' / 'paths.py').is_file():
        if str(_p) not in sys.path:
            sys.path.append(str(_p))
        break
from ground_tools.common.paths import (data_root, work_root, guard_output, sextr_bin, lib_dir,  # noqa: E402,F401
                                       current_user, is_protected)
