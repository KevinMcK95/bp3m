"""Audit review 67, point 2: every stage that calls BP3MSolver.fit writes how the fit ended ('fit_stop') to its
run_config.json, for each call.  v1 did (run_alignment.py); v2 and the CTE loop did not, so a fit that ended UNSETTLED
was seen only in the log.

What this file tests: the helper, and (by reading the source) that the v2 and CTE writers use it after each fit call.
What it does not test: a real v2 or CTE run; that is a scratch run (mark W1, job log), not a unit test."""
import inspect
import re


class _S:
    def __init__(self, fs):
        self.fit_stop = fs


def test_note_fit_stop_records_each_call_in_order():
    from bp3m.run_provenance import note_fit_stop
    stages = []
    a = {'rule': 'Tests 1-4 stable', 'param_settle': 0.05, 'settled': True, 'last_move_sigma': 0.02, 'outer': 7}
    b = {'rule': 'iteration budget', 'param_settle': 0.05, 'settled': False, 'last_move_sigma': 0.3, 'outer': 10}
    e1 = note_fit_stop(stages, _S(a), 'call 1')
    assert e1 == {'fit_stop': a, 'fit_stop_stages': [{'stage': 'call 1', 'fit_stop': a}]}
    e2 = note_fit_stop(stages, _S(b), 'call 2')
    assert e2['fit_stop'] == b                                   # the last call is the one the saved results come from
    assert [s['stage'] for s in e2['fit_stop_stages']] == ['call 1', 'call 2']
    assert e2['fit_stop_stages'][1]['fit_stop']['settled'] is False      # an unsettled stage stays visible
    assert e1['fit_stop_stages'] == [{'stage': 'call 1', 'fit_stop': a}]  # an earlier record is not changed later


def test_note_fit_stop_without_the_rule_says_none_not_nothing():
    from bp3m.run_provenance import note_fit_stop
    stages = []
    e = note_fit_stop(stages, _S(None), 'call 1')                # rule off: fit_stop is None, the stage is still listed
    assert e == {'fit_stop': None, 'fit_stop_stages': [{'stage': 'call 1', 'fit_stop': None}]}
    assert note_fit_stop([], object(), 'x')['fit_stop'] is None  # a solver without the attribute


def _calls_after_each_fit(src):
    fits = [m.start() for m in re.finditer(r'= solver\.fit\(', src)]
    notes = [m.start() for m in re.finditer(r'note_fit_stop\(', src)]
    return fits, notes


def test_v2_writer_notes_its_fit_and_writes_it():
    import bp3m.pipeline.run_alignment_v2 as m
    src = inspect.getsource(m.run_alignment_v2)
    fits, notes = _calls_after_each_fit(src)
    assert len(fits) == 1 and len(notes) == 1 and notes[0] > fits[0]
    assert '**_fit_stop_cfg' in src[src.index('run_config={'):]


def test_cte_loop_notes_every_fit_and_writes_it():
    import bp3m.pipeline.run_alignment_cte as m
    src = inspect.getsource(m.run_alignment_cte)
    fits, notes = _calls_after_each_fit(src)
    assert len(fits) == 2 and len(notes) == 2 and all(n > f for f, n in zip(fits, notes))
    assert '**_fit_stop_cfg' in src[src.index('run_config={'):]


def test_stages_without_a_fit_call_are_named():
    """Pop fit, rotation and the joint CTE solve build a BP3MSolver but never call .fit: nothing to record there.  If one
    of them starts calling .fit, this test fails and the record must be added."""
    import bp3m.pipeline.run_pop_fit as pf, bp3m.pipeline.run_pop_fit_rotation as rot, bp3m.pipeline.run_alignment_cte as cte
    for src in (inspect.getsource(pf), inspect.getsource(rot), inspect.getsource(cte.run_alignment_joint_cte),
                inspect.getsource(cte._run_joint_cte_loop), inspect.getsource(cte.run_cte_phase_after_popfit)):
        assert not re.search(r'solver\.fit\(\s*$|= solver\.fit\(', src, re.M)
