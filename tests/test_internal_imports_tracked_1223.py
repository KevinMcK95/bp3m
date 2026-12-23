"""12-23 (audit T1-A): every module of this repository that a tracked file imports must itself be tracked in git.
Three tracked files imported untracked plotting modules, and Step 4c imported an untracked cache module (XM-01): both worked
in the author's checkout and failed in a clean clone."""
import ast, os, subprocess
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKGS = ('bp3m', 'gaia_cross_match', 'ground_to_gaia_xmatch', 'pypass')


def _tracked():
    try:
        out = subprocess.run(['git', '-C', ROOT, 'ls-files'], capture_output=True, text=True, check=True).stdout.split('\n')
    except Exception:
        pytest.skip('not a git checkout')
    return {p for p in out if p}


def _resolves(mod, tracked):
    p = mod.replace('.', '/')
    return (p + '.py') in tracked or (p + '/__init__.py') in tracked


def test_internal_imports_resolve_to_tracked_files():
    tracked = _tracked()
    missing = []
    for path in sorted(p for p in tracked if p.endswith('.py') and (p.split('/')[0] in PKGS or '/' not in p)):
        pkg = os.path.dirname(path).replace('/', '.')
        try:
            tree = ast.parse(open(os.path.join(ROOT, path)).read())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ''
                if node.level:
                    parts = pkg.split('.') if pkg else []
                    parts = parts[:len(parts) - (node.level - 1)] if node.level > 1 else parts
                    base = '.'.join(parts + ([node.module] if node.module else []))
                mods = [base] + [f'{base}.{a.name}' for a in node.names]
            for m in mods:
                if m.split('.')[0] not in PKGS:
                    continue
                if isinstance(node, ast.ImportFrom) and m != mods[0]:
                    if _resolves(m, tracked):
                        continue                                  # `from pkg import submodule`
                    if _resolves(mods[0], tracked):
                        continue                                  # a name defined inside the module
                    missing.append((path, node.lineno, m)); continue
                if not _resolves(m, tracked):
                    # `import a.b.c` where c is an attribute is not valid Python, so every component must be a module
                    missing.append((path, node.lineno, m))
    assert not missing, missing[:20]


def test_dunder_import_strings_resolve():
    """The Step 4c hooks use __import__("gaia_cross_match.catcache", ...): check string module names too."""
    import re
    tracked = _tracked()
    bad = []
    for path in sorted(p for p in tracked if p.endswith('.py') and p.split('/')[0] in PKGS):
        for m in re.findall(r'__import__\(\s*["\']([\w.]+)["\']', open(os.path.join(ROOT, path)).read()):
            if m.split('.')[0] in PKGS and not _resolves(m, tracked):
                bad.append((path, m))
    assert not bad, bad
