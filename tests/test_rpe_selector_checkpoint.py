import sqlite3
from copy import deepcopy
from fractions import Fraction
from threading import Event
from types import SimpleNamespace

import pytest

from trottertracks import rpe_scaled_shots as scaled
from trottertracks.rpe_q3_store import JobStore
from trottertracks.rpe_selector_checkpoint import SelectorCheckpoint, ledger_fence
from trottertracks.rpe_selector_replay_index import SelectorReplayIndex


METHOD = 'PR_DF'
IDENTITY = ('request', 'completion', 'attempt', 'FAIL')


def attach(index, fence):
    checkpoint = SelectorCheckpoint(index.directory.parent, context={'replay': index.context},
                                    ledger_fence=fence)
    index.checkpoint = checkpoint
    return checkpoint


def test_resume_matches_exact_replay_and_registers_the_existing_audit(tmp_path, monkeypatch):
    entry = dict(job='job', identity=list(IDENTITY), key=['candidate', [7, 7]],
                 route='route', validation='validation',
                 answer={'MSE_lower': ['0x1', '0xff'], 'MSE_upper': ['0x1', '0x7f']})
    original = SelectorReplayIndex(tmp_path, 'plan', 'validator', lambda *_: pytest.fail('unexpected STOP'))
    cp = attach(original, lambda: [1, 'accept'])
    original.remember(METHOD, entry)
    expected, reference = original.lookup(METHOD, 'job', IDENTITY)
    original.close()
    cp._publish(cp.refs, {})

    successor = SelectorReplayIndex(tmp_path, 'plan', 'validator', lambda *_: pytest.fail('unexpected STOP'))
    attach(successor, lambda: [2, 'later accept'])
    monkeypatch.setattr(successor, '_method', lambda *_: pytest.fail('warm checkpoint scanned the whole method'))
    seen = []
    try:
        actual, located = successor.lookup(METHOD, 'job', IDENTITY)
        assert (actual, located) == (expected, reference)
        assert successor.verify_later(located, lambda method, answer: seen.append((method, answer)) or True)
        successor.verify_all()
        assert seen == [(METHOD, entry)]
    finally:
        successor.close()

    successor = SelectorReplayIndex(tmp_path, 'plan', 'validator', lambda *_: pytest.fail('unexpected STOP'))
    attach(successor, lambda: [3, 'replacement'])
    try:
        replacement = ('request', 'different completion', 'new attempt', 'FAIL')
        assert successor.lookup(METHOD, 'job', replacement) is None
    finally:
        successor.close()


def test_lost_torn_and_corrupt_locator_fall_back(tmp_path):
    entry = dict(job='job', identity=list(IDENTITY), answer={'synthetic': True})
    index = SelectorReplayIndex(tmp_path, 'plan', 'validator', lambda *_: pytest.fail('unexpected STOP'))
    cp = attach(index, lambda: [1, 'accept'])
    index.remember(METHOD, entry)
    index.close()
    # An ACCEPT and its replay bytes may outlive an interrupted successor
    # checkpoint transaction. SQLite must leave its older rows readable.
    cp._publish(cp.refs, {METHOD: ([1, 'accept'], {'points': [[0, 2]], 'scope_counts': {}})})
    with sqlite3.connect(cp.path) as db:
        db.execute('UPDATE answer SET offset=999999')
    successor = SelectorReplayIndex(tmp_path, 'plan', 'validator', lambda *_: pytest.fail('unexpected STOP'))
    attach(successor, lambda: [1, 'accept'])
    try:
        assert successor.lookup(METHOD, 'job', IDENTITY)[0] == entry
        assert METHOD in successor.entries
    finally:
        successor.close()

    cp.path.unlink()
    cp.path.write_bytes(b'early exit before the checkpoint was committed')
    successor = SelectorReplayIndex(tmp_path, 'plan', 'validator', lambda *_: pytest.fail('unexpected STOP'))
    cp = attach(successor, lambda: [1, 'accept'])
    try:
        assert cp.frontier(METHOD) is None
        assert successor.lookup(METHOD, 'job', IDENTITY)[0] == entry
    finally:
        successor.close()


def test_flush_publishes_while_running_and_separates_formats(tmp_path, monkeypatch):
    from trottertracks import rpe_selector_checkpoint as continuation

    monkeypatch.setattr(continuation, 'FLUSH_SECONDS', 0)
    checkpoint = SelectorCheckpoint(tmp_path, context={'plan': 'fixed'}, ledger_fence=lambda: [0, None])
    finished = Event()
    original_publish = checkpoint._publish

    def publish(refs, frontiers):
        original_publish(refs, frontiers)
        finished.set()

    monkeypatch.setattr(checkpoint, '_publish', publish)
    envelope_hash = 'a' * 64
    checkpoint.remember(dict(method=METHOD, job='accepted', offset=7, sha256=envelope_hash), IDENTITY)
    checkpoint.flush()
    assert finished.wait(5)
    params = {'replay_context': 'fixture', 'replay_version': 2}
    assert checkpoint.reference(METHOD, 'accepted', IDENTITY, **params)['sha256'] == envelope_hash
    monkeypatch.setattr(continuation, 'VERSION', continuation.VERSION + 1)
    incompatible = SelectorCheckpoint(tmp_path, context={'plan': 'fixed'}, ledger_fence=lambda: [0, None])
    try:
        assert incompatible.reference(METHOD, 'accepted', IDENTITY, **params) is None
    finally:
        incompatible.close()
        checkpoint.close()


@pytest.mark.parametrize('local_ledger', [False, True])
def test_frontier_is_advisory_and_survives_reopening_the_ledger(tmp_path, local_ledger):
    part = tmp_path/'shared'/'run'/'independent-search'/'parts'/'part'/'distributed'
    ledger = (tmp_path/'scratch' if local_ledger else part)/'fixture.sqlite3'
    store = JobStore(ledger)
    cp = SelectorCheckpoint(part, context={'plan': 'fixed'}, ledger_fence=lambda: ledger_fence(store))
    summary = {'points': [[-1, 9], [-1, 10]], 'scope_counts': {'settled': 1},
               'candidates_by_horizon': {'9': {'candidate': ['not_started', True]}}}
    assert cp.frontier(METHOD) is None
    fence = ledger_fence(store)
    cp._publish({}, {METHOD: (fence, summary)})
    assert cp.frontier(METHOD) == summary
    if local_ledger:
        relocated = tmp_path/'replacement-node'/'fixture.sqlite3'
        relocated.parent.mkdir()
        with sqlite3.connect(ledger) as before, sqlite3.connect(relocated) as after:
            before.backup(after)
        store = JobStore(relocated)
    successor = SelectorCheckpoint(part, context={'plan': 'fixed'}, ledger_fence=lambda: ledger_fence(store))
    assert successor.frontier(METHOD) == summary

    unrelated = SelectorCheckpoint(part, context={'plan': 'different'}, ledger_fence=lambda: ledger_fence(store))
    assert unrelated.frontier(METHOD) is None
    with sqlite3.connect(cp.path) as db:
        db.execute('BEGIN IMMEDIATE')
        db.execute('UPDATE frontier SET value=?', (b'interrupted write',))
        db.rollback()
    assert successor.frontier(METHOD) == summary
    with store._connection(write=True) as db:
        db.execute('INSERT INTO events (job_id,event,epoch,detail) VALUES (?,?,?,?)',
                   ('late-job', 'ACCEPT', 1, '{}'))
    assert successor.frontier(METHOD) is None
    assert cp.path.parent == part


def test_observing_progress_preserves_order_and_standby(monkeypatch):
    monkeypatch.setattr(scaled, 'SEARCH_PROGRESS_SECONDS', 0)
    search = dict(exploratory_cost=True, finish_small_scaled_points=True,
                  scaled_shots=dict(M=[0, 1], grid=dict(min_k=-1, max_k=0, divisor=1), compare_paper=False))
    candidates = [dict(method=METHOD, name=f'candidate-{i}', configuration_id=f'candidate-{i}',
                       M=i % 2, ready=i != 5, prices=[Fraction(1)] * (2 if i % 2 == 0 else 4),
                       key={}, needs=[]) for i in range(6)]
    tau = Fraction(scaled.EPSILON)**2

    def run(observer=None):
        selected, offered = [], []

        def selection(row):
            return row['smallest_grid_k'], row['M'], row['configuration_id'], row['vector'], row['cost']

        def answer(row):
            selected.append(selection(row))
            bound = tau * 2 if row['smallest_grid_k'] < 0 else tau / 2
            return dict(status='FAIL' if bound > tau else 'PASS', MSE_lower=bound, MSE_upper=bound,
                        calls=1, source='ARTIFICIAL')

        def standby(_, rows):
            offered.append(tuple(selection(row) for row in rows))

        report = scaled.run(METHOD, deepcopy(candidates), {}, SimpleNamespace(answer=answer),
                            search, tau, None, await_ready=lambda: False,
                            submit_standby=standby, on_checkpoint=observer)
        return report, selected, offered

    observed = []
    assert run(observed.append) == run()
    assert observed
    assert all(len(row['points']) <= 2 for row in observed)
