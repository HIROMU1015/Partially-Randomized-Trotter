"""Synthetic preparation watcher transitions against an isolated JobStore."""
import errno
from pathlib import Path
import sqlite3
from threading import Condition
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from trottertracks.rpe_optimizer_concurrent import DistributedExecutor, TaskIndex
from trottertracks.rpe_q3_store import JobStore, QueueConnectionBusy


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


def watch(ex, pending, *, wait=False):
    return ex.ready_preparations(pending, wait=wait, stop_requested=lambda: False)


def sqlite_error(code):
    error = sqlite3.OperationalError('artificial read error')
    error.sqlite_errorcode = code
    return error


@pytest.mark.parametrize('site', ['list', 'queued', 'retry'])
@pytest.mark.parametrize('error', [
    QueueConnectionBusy('busy'), sqlite_error(sqlite3.SQLITE_IOERR_READ), OSError(errno.ESTALE, 'stale'),
], ids=['busy', 'ioerr_read', 'estale'])
def test_transient_preparation_read_retries_entire_watch(watcher, monkeypatch, site, error):
    ex = watcher
    pending = {'a'}
    assert not watch(ex, pending)
    indexed = hasattr(ex.store, 'preparation_state_view')
    if site == 'retry':
        owner, = ex.store.claim('local', 1)
        ex.store.update('local', 'a', owner['attempt_id'], 'UNKNOWN',
                        dict(resource_released=True, pbs_attempt_exit=dict(session_ended=True, operator_stop=False)))
        assert ex.store.preparation_states(pending, with_retry_candidates=True)['a'][1] == 'TECHNICAL_RETRY_CANDIDATE'
    listing = 'preparation_state_view' if indexed else 'preparation_states'
    with monkeypatch.context() as mp:
        mp.setattr(ex.store, listing if site == 'list' else 'row', Mock(side_effect=error))
        assert watch(ex, pending) == []
    assert getattr(ex, '_watch_view', None) is None and pending == {'a'}
    ex.log.assert_called_once_with(event='PREPARATION_WATCH_RETRY', reason=str(error))
    if site == 'retry':
        publish(ex, owner)
    else:
        ex.store.cancel(METHOD, 'a')
        ex.preparation_holds['a'] = dict(status='PREPARATION_BUDGET_OR_PERMISSION_HOLD')
    assert watch(ex, pending) == ['a']


@pytest.mark.parametrize('fast_path', [False, True])
def test_transient_outcome_stat_keeps_publication_pending(watcher, monkeypatch, fast_path):
    ex = watcher
    pending = {'a'}
    if fast_path:
        ex.independent_hchain_preparations = pending
    owner, = ex.store.claim('local', 1)
    publish(ex, owner)
    stat = Path.stat

    def stale(path, *args, **kwargs):
        if path.name == 'OUTCOME.json':
            raise OSError(errno.ESTALE, 'stale')
        return stat(path, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(Path, 'stat', stale)
        assert watch(ex, pending) == []
    assert getattr(ex, '_watch_view', None) is None and pending == {'a'}
    assert watch(ex, pending) == ['a']


@pytest.mark.parametrize('error', [
    sqlite_error(sqlite3.SQLITE_CORRUPT), sqlite_error(sqlite3.SQLITE_IOERR_CORRUPTFS),
    PermissionError(errno.EACCES, 'denied'), ValueError('identity mismatch'),
])
def test_permanent_preparation_read_errors_propagate(watcher, monkeypatch, error):
    monkeypatch.setattr(watcher.store, 'row', Mock(side_effect=error))
    with pytest.raises(type(error)):
        watch(watcher, {'a'})


@pytest.mark.parametrize('wait', [False, True])
def test_transient_deferral_only_for_independent_nonblocking_watch(watcher, monkeypatch, wait):
    if not wait:
        watcher.distributed = {}
    monkeypatch.setattr(watcher.store, 'row', Mock(side_effect=QueueConnectionBusy('busy')))
    with pytest.raises(QueueConnectionBusy):
        watch(watcher, {'a'}, wait=wait)
