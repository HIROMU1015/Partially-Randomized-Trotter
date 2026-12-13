"""Synthetic preparation watcher transitions against an isolated JobStore."""
from threading import Condition
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from trottertracks.rpe_optimizer_concurrent import DistributedExecutor, TaskIndex
from trottertracks.rpe_q3_store import JobStore


METHOD = 'PREPARATION:signal'


@pytest.fixture
def watcher(tmp_path):
    ex = object.__new__(DistributedExecutor)
    ex.run_dir = tmp_path
    ex.distributed = dict(execution_hosts=['local'], independent_local_search=True)
    ex.state = SimpleNamespace(tasks=TaskIndex(), closed=False, failure=None, approved=True, cv=Condition())
    ex.preparation_pending = {}
    ex.preparation_holds = {}
    ex.log = Mock()
    ex._user_stop_requested = ex.scaled_completion_pending = lambda: False
    ex.store = JobStore(tmp_path/'queue.sqlite')
    request = dict(route=dict(kind='preparation'), preparation=dict(stage='signal', artificial=True))
    try:
        assert ex.store.reserve(METHOD, 'a', request, 8, True)
        yield ex
    finally:
        ex.store.close_connections()


def publish(ex, owner):
    ex.store.complete_hashed('local', 'a', owner['attempt_id'], owner['request_sha256'], 'a'*64)
    outcome = ex.run_dir/'jobs'/METHOD/'a'/'OUTCOME.json'
    outcome.parent.mkdir(parents=True)
    outcome.write_text('{}')


@pytest.mark.parametrize('transition', ['assigned', 'published', 'cancelled'])
def test_wait_rechecks_a_job_changed_after_listing(watcher, monkeypatch, transition):
    ex = watcher
    row = ex.store.row

    def change_before_read(job):
        if transition == 'cancelled':
            ex.store.cancel(METHOD, job)
            ex.preparation_holds[job] = dict(status='PREPARATION_BUDGET_OR_PERMISSION_HOLD')
        else:
            owner, = ex.store.claim('local', 1)
            if transition == 'published':
                publish(ex, owner)
        return row(job)

    def wake(timeout):
        assert wait.call_count == 1
        if transition == 'assigned':
            assert row('a')['state'] == 'ASSIGNED'
            publish(ex, row('a'))

    monkeypatch.setattr(ex.store, 'row', change_before_read)
    wait = Mock(side_effect=wake)
    monkeypatch.setattr(ex.state.cv, 'wait', wait)
    if transition == 'assigned':
        assert ex._await_dispatch([dict(reason='CANDIDATE_PREPARATION_RUNNING', job_id='a')])
        wait.assert_called_once()
    else:
        assert ex.ready_preparations({'a'}, wait=True, stop_requested=lambda: False) == ['a']
    assert row('a')['state'] == ('CANCELLED' if transition == 'cancelled' else 'ACCEPTED')
