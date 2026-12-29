"""12-28: every global name a function of the matching modules reads must exist.  No unit test runs the matcher from end to end,
so a wrong variable name there was seen only by a real match (local motion note, 'root' for hst['root'])."""
import builtins, dis, importlib, types

import pytest

MODULES = ['gaia_cross_match.cross_match', 'gaia_cross_match.local_fill', 'gaia_cross_match.match_rules', 'gaia_cross_match.validator', 'bp3m.pipeline.cross_match', 'bp3m.pipeline.xmatch_groups', 'bp3m.pipeline.xmatch_drift', 'bp3m.marked', 'bp3m.match_files']


def unknown_names(source: str, namespace: dict, filename='x') -> set:
    out, todo = set(), [compile(source, filename, 'exec')]; stored = set()
    while todo:
        c = todo.pop(); todo += [k for k in c.co_consts if isinstance(k, types.CodeType)]
        for i in dis.get_instructions(c):
            if i.opname in ('STORE_GLOBAL', 'STORE_NAME'): stored.add(i.argval)
            if i.opname == 'LOAD_GLOBAL' and i.argval not in namespace and not hasattr(builtins, i.argval): out.add(i.argval)
    return out - stored


def test_the_check_sees_the_fault():
    s = "def f(hst):\n    note(root)\n    return hst\n"
    assert unknown_names(s, {'note': 1}) == {'root'} and unknown_names(s.replace('root', "hst['root']"), {'note': 1}) == set()


@pytest.mark.parametrize('name', MODULES)
def test_names_exist(name):
    m = importlib.import_module(name)
    assert unknown_names(open(m.__file__).read(), vars(m), m.__file__) == set()
