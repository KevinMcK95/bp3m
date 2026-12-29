"""12-28 (audit review 349 item 4, R673): an older match that a visit mate placed keeps its origin although a later round of the
group pass only confirmed it.  The status file then reads 'trusted'; the match log still says 'failed: seeded from N sibling(s)'."""
import json
from bp3m.pipeline import trust_table as TT
from bp3m import match_files as MF
from tests.test_trust_table_1225 import _image, _field, PM

LATER = {'group_pass': {'version': 1, 'round': 2, 'cls': 'trusted', 'result': 'no gain (1414 vs 1414)',
                        'reason': 'trusted: 2 missing master star(s) with a detection <1.5 px'}}
HEAD = '===== visit-group completion 12-18 17:55:47 ({}) =====\n'


def _log(tmp, name, text):
    d = tmp / name; k = MF.resolve(d, PM)['key']
    (d / f'processing_log_xmatch_{k}.txt').write_text(text)


def test_placed_of_reads_the_log(tmp_path):
    p = tmp_path / 'log.txt'
    for cls in ('failed', 'suspect'):
        p.write_text('4P Discovery\n' + HEAD.format(f'{cls}: seeded from 5 sibling(s)'))
        assert TT.placed_of(LATER, p) == (True, 'log')
    p.write_text('4P Discovery\n' + HEAD.format('trusted: 2 missing master star(s) with a detection <1.5 px'))
    assert TT.placed_of(LATER, p) == (False, 'derived')
    p.unlink()
    assert TT.placed_of(LATER, p) == (None, 'unknown')                       # no log: not known, never 'found by its own search'
    p.write_text(HEAD.format('failed: seeded from 5 sibling(s)'))
    assert TT.placed_of({'origin': {'how': 'own_search', 'search_px': 50}}, p) == (False, 'origin')      # the record of the match decides
    assert TT.placed_of({}, p) == (True, 'log')


def test_table_labels_the_image_and_takes_it_as_no_reference(tmp_path):
    F = _field(tmp_path) + [_image(tmp_path, n, sx=10.2, sy=-4.1, origin=None, extra=LATER) for n in ('iabc01a7q', 'iabc01a8q')]
    _log(tmp_path, 'iabc01a7q', HEAD.format('failed: seeded from 2 sibling(s)')); _log(tmp_path, 'iabc01a8q', 'found by its own search\n')
    im = json.loads(TT.write(tmp_path, F, PM, 'rk1').read_bytes())['images']
    assert im['iabc01a7q']['placed'] is True and im['iabc01a7q']['placed_source'] == 'log'
    assert im['iabc01a7q']['label'] == 'placed from sibling' and not im['iabc01a7q']['usable']['reference_or_guess']
    assert im['iabc01a8q']['placed'] is False and im['iabc01a8q']['usable']['reference_or_guess']
