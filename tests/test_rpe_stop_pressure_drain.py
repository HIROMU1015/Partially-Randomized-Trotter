"""A user STOP must not wait forever for attempts the memory pilot already ended."""
from pathlib import Path
from threading import Condition, Event, Thread
from types import SimpleNamespace

import pytest

from trottertracks import rpe_local_audit_pilot as pressure
from trottertracks.rpe_optimizer_concurrent import ConcurrentExecutor, DistributedExecutor
from trottertracks.rpe_preparation_queue import normalize_preparation_request
from trottertracks.rpe_q3_recovery import ended_pressure_attempt
from trottertracks.rpe_q3_store import JobStore


def _ended_attempt(tmp_path, *, drained=True, stage='audit', report=True):
    part = tmp_path/'independent-search/parts/fixture'
    queue = JobStore(part/'distributed/QUEUE.sqlite3')
    request = normalize_preparation_request(dict(method='HCHAIN', route={'kind': 'preparation'},
        original_contract={'scope_owner': 'fixture'}, preparation=dict(provider='HCHAIN_SCOPED', stage=stage,
            source={'commit': 'a'*40, 'files': {}}, artificial=True, outputs=['leaf.json'])))
    job_id, method = request['request_id'], 'PREPARATION:'+stage
    assert queue.reserve(method, job_id, request, 'UNLIMITED', True)
    fields = {pressure.ASSIGNED: True, pressure.UNIFIED: True,
              pressure.LIVE_LAUNCH: dict(free_bytes=512, occupied=12)}
    row, = queue.claim('local', 1, allowed_jobs=[job_id], assignment_detail=fields)
    queue.update('local', job_id, row['attempt_id'], 'RUNNING')
    identity = {key: row[key] for key in pressure.IDENTITY}
    proof = dict(identity, drained=drained, pbs_job_id='0.fixture', live_headroom=True)
    detail = dict(reason='LOCAL_AUDIT_MEMORY_PRESSURE', resource_released=True, automatic_retry=False,
                  **{pressure.ENDED: proof})
    if report:
        queue.report_worker_state('local', dict(identity, host_id='local', state='UNKNOWN', detail=detail))
    return part, queue, job_id, method, row['attempt_id']


def _executor(part, queue, job, *, stop=True, failure=None):
    ex = object.__new__(DistributedExecutor)
    ex.store, ex.run_dir, ex.method = queue, part, None
    task = SimpleNamespace(status='RUNNING', view=SimpleNamespace(method=job.parent.name))
    ex.state = SimpleNamespace(cv=Condition(), tasks={job: task}, external={}, pids={job: 1234}, active=1,
                               failure=failure, closed=False, monitor_stop=Event())
    ex._user_stop_requested = lambda: stop
    ex.events = []
    ex.log = lambda **kw: ex.events.append(kw)
    return ex


def test_stop_detaches_an_ended_pressure_attempt_and_keeps_the_ledger_owner(tmp_path):
    part, queue, job_id, method, attempt = _ended_attempt(tmp_path)
    row = queue.row(job_id)
    assert ended_pressure_attempt(row)
    job = part/'jobs'/method/job_id
    ex = _executor(part, queue, job)
    with ex.state.cv:
        assert ex._detach_ended_pressure_tasks() == 1
    assert job not in ex.state.tasks and job not in ex.state.pids and ex.state.active == 0
    event, = ex.events
    assert event['event'] == 'ENDED_PRESSURE_ATTEMPT_DETACHED' and event['owner_preserved'] is True
    after = queue.row(job_id)
    assert (after['state'], after['attempt_id'], after['request_sha256']) == ('UNKNOWN', attempt, row['request_sha256'])
    assert after['detail'] == row['detail']


@pytest.mark.parametrize('case', ['no_stop', 'not_drained', 'running_row'])
def test_detach_keeps_waiting_without_proof_or_stop(tmp_path, case):
    part, queue, job_id, method, _ = _ended_attempt(tmp_path, drained=case != 'not_drained',
                                                     report=case != 'running_row')
    job = part/'jobs'/method/job_id
    ex = _executor(part, queue, job, stop=case != 'no_stop')
    with ex.state.cv:
        assert ex._detach_ended_pressure_tasks() == 0
    assert ex.state.tasks[job].status == 'RUNNING' and ex.state.active == 1


def test_failure_also_detaches_because_no_requeue_follows(tmp_path):
    part, queue, job_id, method, _ = _ended_attempt(tmp_path, stage='compile')
    job = part/'jobs'/method/job_id
    ex = _executor(part, queue, job, stop=False, failure=RuntimeError('fixture'))
    with ex.state.cv:
        assert ex._detach_ended_pressure_tasks() == 1


def test_finish_returns_under_stop_with_an_ended_pressure_attempt(tmp_path):
    part, queue, job_id, method, _ = _ended_attempt(tmp_path)
    job = part/'jobs'/method/job_id
    ex = _executor(part, queue, job)
    ex.wait_for_running = False
    ex._controller_rollover_requested = lambda: False
    ex.dispatcher = ex.monitor = SimpleNamespace(join=lambda: None)
    ex.waiters = []
    ex.prior_history_inventory = SimpleNamespace(close=lambda: None)
    ex._finish_preparation_publication = ex._finish_preparation_observations = lambda: None
    ex.state.driver = (tmp_path/'driver.lock').open('w+b')
    done = Event()

    errors = []

    def run():
        try:
            ConcurrentExecutor.finish(ex)
        except BaseException as error:  # surfaced below
            errors.append(error)
        done.set()

    thread = Thread(target=run, daemon=True)
    thread.start()
    assert done.wait(10), 'the drain still waits for an attempt that already ended'
    assert not errors, errors
    assert ex.state.closed and ex.state.active == 0
    assert queue.row(job_id)['state'] == 'UNKNOWN'
    assert any(e['event'] == 'ENDED_PRESSURE_ATTEMPT_DETACHED' for e in ex.events)
