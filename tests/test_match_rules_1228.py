"""12-28: the three opt-in matcher rules (gaia_cross_match.match_rules; E, G3 and F of the audit tests): switches, limits, record.
That their results equal the tested export's is shown on real images (job 1389zzd), not here."""
import inspect
import numpy as np, pytest
from gaia_cross_match import match_rules as MR, cross_match as CM


def test_switches():
    assert MR.hst_err_max({}) == 0 and MR.hst_err_max({MR.ERR_ENV: 'off'}) == 0 and MR.hst_err_max({MR.ERR_ENV: '1.0'}) == 1.0
    assert not MR.tight_gate({}) and MR.tight_gate({MR.GATE_ENV: 'on'}) and not MR.next_tier({}) and MR.next_tier({MR.TIER_ENV: 'ON'})
    for f, k, v in ((MR.hst_err_max, MR.ERR_ENV, '0'), (MR.hst_err_max, MR.ERR_ENV, '-1'), (MR.hst_err_max, MR.ERR_ENV, 'on'), (MR.hst_err_max, MR.ERR_ENV, 'nan'),
                    (MR.tight_gate, MR.GATE_ENV, '1'), (MR.next_tier, MR.TIER_ENV, 'yes')):
        with pytest.raises(ValueError):
            f({k: v})


def test_gate_limit_is_what_random_pairs_reach_once_in_a_thousand():
    assert MR.gate_limit(4) == 0.333 and MR.gate_limit(25) == MR.gate_limit(3000) == 1.0
    r = np.random.default_rng(5)
    for n in (4, 8, 15):
        q = 2.75 * np.sqrt(r.uniform(0, 1, (20000, n))); p = r.uniform(0, 2 * np.pi, (20000, n)); x, y = q * np.cos(p), q * np.sin(p)
        w = np.maximum(np.diff(np.percentile(x, [16, 84], axis=1), axis=0)[0], np.diff(np.percentile(y, [16, 84], axis=1), axis=0)[0]) / 2
        assert (w <= MR.gate_limit(n)).mean() < 0.003, n


def test_record_only_when_used(monkeypatch):
    for k in (MR.ERR_ENV, MR.GATE_ENV, MR.TIER_ENV, 'BP3M_XMATCH_LOCAL_FILL'):
        monkeypatch.delenv(k, raising=False)
    assert MR.record({}) == {}
    monkeypatch.setenv(MR.GATE_ENV, 'on'); monkeypatch.setenv('BP3M_XMATCH_LOCAL_FILL', 'on')
    assert MR.record({'min_matches': 3}) == {'match_motion': 'local', 'match_rules': {MR.ERR_ENV: 'off', MR.GATE_ENV: 'on', MR.TIER_ENV: 'off'}}


def test_a_jwst_status_file_does_not_claim_rules_it_ignored(monkeypatch, tmp_path):
    """Audit review 355 item 2, through the real writer and the real params sets of both telescopes."""
    import json
    from bp3m.pipeline import cross_match as PC
    monkeypatch.setenv(MR.ERR_ENV, '1.0'); monkeypatch.setenv(MR.GATE_ENV, 'on'); monkeypatch.setenv(MR.TIER_ENV, 'on')
    got = {}
    for tel in ('HST', 'JWST'):
        d = tmp_path / tel; d.mkdir(); p = PC.telescope_params(tel, verbose=False)[0]
        PC._write_xmatch_status(d, 'failed', p, reason='x')
        got[tel] = json.loads(next(d.glob('xmatch_status_*.json')).read_text())
    assert got['HST']['match_rules'] == {MR.ERR_ENV: '1', MR.GATE_ENV: 'on', MR.TIER_ENV: 'on'} and 'match_rules' not in got['JWST']


def test_hst_only_in_the_matcher():
    s = inspect.getsource(CM.process_single_image)
    for x in ('_mr_err = 0.0 if _is_jwst_img', '_mr_gate = not _is_jwst_img', '_mr_tier = not _is_jwst_img'):
        assert x in s
