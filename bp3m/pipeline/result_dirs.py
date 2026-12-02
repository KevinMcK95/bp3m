"""Result-directory names of the v2 chain (11-28 audit A12: bp3m-v2 could not read a suffixed v1).

bp3m-v2 --bp3m_results_name BP3M_results_<sfx> reads that v1 alignment and writes BP3M_v2_results_<sfx> with its own
cross-match directory hst_xmatch_<sfx>, so a suffixed v1 (A/B arm) never overwrites the field's default v2 products.
Every v2-chain reader (run_alignment_v2, data_loader_master, visit_prealign, hst_catalog_crossmatch defaults) takes the
names from here; unset = the historical names (behaviour unchanged).  Process-level state, set once by the bp3m-v2 CLI.
"""
from __future__ import annotations

V1_DEFAULT, V2_DEFAULT, XMATCH_DEFAULT = 'BP3M_results', 'BP3M_v2_results', 'hst_xmatch'
_STATE = {'v1': V1_DEFAULT, 'v2': V2_DEFAULT, 'xmatch': XMATCH_DEFAULT, 'set': False}


def suffix_of(v1_name) -> str:
    """'' for BP3M_results (or None), '_<sfx>' for BP3M_results_<sfx>; anything else is an error."""
    if not v1_name or v1_name == V1_DEFAULT:
        return ''
    if not str(v1_name).startswith(V1_DEFAULT + '_') or len(str(v1_name)) <= len(V1_DEFAULT) + 1 or '/' in str(v1_name):
        raise SystemExit(f'--bp3m_results_name {v1_name!r}: expected BP3M_results or BP3M_results_<suffix>')
    return str(v1_name)[len(V1_DEFAULT):]


def set_from_v1(v1_name, out_suffix=None) -> dict:
    """out_suffix (bp3m-v2 --v2_suffix, 11-28 fixes2): write BP3M_v2_results_<out_suffix> / hst_xmatch_<out_suffix> whatever
    the v1 directory is (e.g. a check run of the default BP3M_results into new v2 directories)."""
    sfx = suffix_of(v1_name)
    osfx = sfx
    if out_suffix:
        import re
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_]*', str(out_suffix)):
            raise SystemExit(f'--v2_suffix {out_suffix!r}: letters, digits and _ only')
        osfx = '_' + str(out_suffix)
    _STATE.update(v1=V1_DEFAULT + sfx, v2=V2_DEFAULT + osfx, xmatch=XMATCH_DEFAULT + osfx, set=True)
    return _names()


def ensure_for_field(field_dir) -> dict:
    """12-02: a stage that did not set the chain (standalone CTE tools) gets the chain of the release's v1 alignment
    (gaia_release.default_upstream: BP3M_results_dr4 -> BP3M_v2_results_dr4 / hst_xmatch_dr4; DR3 names unchanged)."""
    if not _STATE['set']:
        from bp3m import gaia_release as _gr
        set_from_v1(_gr.default_upstream(field_dir, V1_DEFAULT))
    return _names()


def _names() -> dict:
    return {k: _STATE[k] for k in ('v1', 'v2', 'xmatch')}


def reset():
    _STATE.update(v1=V1_DEFAULT, v2=V2_DEFAULT, xmatch=XMATCH_DEFAULT, set=False)


def v1() -> str:
    return _STATE['v1']


def v2() -> str:
    return _STATE['v2']


def xmatch() -> str:
    return _STATE['xmatch']
