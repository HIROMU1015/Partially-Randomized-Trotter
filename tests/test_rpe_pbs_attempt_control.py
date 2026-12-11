"""Attempt stop with real local processes and an artificial PBS reservation."""
from copy import deepcopy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
import time
from unittest.mock import patch

import pytest

from test_rpe_q3_worker import fixture, ROOT

sys.path.insert(0, str(ROOT/'scripts'))
import rpe_pbs_gateway as gateway
from trottertracks import rpe_q3_worker as worker
from trottertracks import rpe_pbs_attempt_control as control
from trottertracks.rpe_q3_store import JobStore


PBS_JOB = '123.prism'


def until(predicate, tick=lambda: None, timeout=10):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        tick()
        if predicate():
            return
        time.sleep(.02)
    raise AssertionError('Artificial PBS attempt did not reach the expected state')


def test_readiness_probe_reads_metadata_in_subprocess_without_allocating_work():
    reply = control.run_readiness_probe({}, [], threading.Event(), batch=True)
    assert reply == dict(host_fingerprints={}, readiness_errors={})


def test_running_readiness_probe_stops_on_shutdown(tmp_path, monkeypatch):
    fake = tmp_path/'scripts/run_rpe_q3_worker.py'
    fake.parent.mkdir()
    ready = tmp_path/'child'
    fake.write_text('import os, pathlib, time\n'
                    f'pathlib.Path({str(ready)!r}).write_text(str(os.getpid()))\n'
                    'time.sleep(30)\n')
    monkeypatch.setattr(control, '__file__', str(tmp_path/'src/trottertracks/rpe_pbs_attempt_control.py'))
    stop = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(control.run_readiness_probe, {}, [], stop)
        try:
            until(ready.is_file)
            pid = int(ready.read_text())
        finally:
            stop.set()
        control.wait_readiness_shutdown(None, pool, {'candidate': (future,)})
        with pytest.raises(subprocess.TimeoutExpired):
            future.result(timeout=1)
        assert not Path(f'/proc/{pid}').exists()


def test_shutdown_diagnostic_keeps_last_progress_and_owned_process(capsys, monkeypatch):
    monkeypatch.setenv('PBS_JOBID', PBS_JOB)
    progress = control.ShutdownProgress()
    progress.mark('storage-sample', 'measuring')
    progress.next_report = 0
    waiting = [dict(role='storage-command', pid=100, state='D')]
    progress.report(lambda: waiting)
    progress.report(lambda: pytest.fail('repeated shutdown report was not rate limited'))
    row = json.loads(capsys.readouterr().err)
    assert row['pbs_job_id'] == PBS_JOB
    assert row['event'] == 'PBS_SHUTDOWN_WAIT'
    assert row['waiting'] == waiting
    assert row['stages']['storage-sample']['stage'] == 'measuring'
    assert row['stages']['storage-sample']['last_progress_epoch'] <= row['epoch']


def test_readiness_stop_remains_pending_until_owned_group_disappears(monkeypatch):
    group_checked, ended = threading.Event(), threading.Event()

    def pending():
        group_checked.set()
        return set() if ended.is_set() else {12345}

    with ThreadPoolExecutor(max_workers=1) as waiter:
        shut_down = waiter.submit(control.wait_optional_shutdown, 'readiness', None, None, {},
                                  pending_groups=pending)
        try:
            assert group_checked.wait(1)
            assert not shut_down.done()
        finally:
            ended.set()
        shut_down.result(timeout=2)


def test_stop_one_attempt_and_adopt_another_on_the_same_reservation(tmp_path, monkeypatch):
    profile, first = fixture(tmp_path)
    root = tmp_path/'pbs-run'
    directory = root/'allocations'/'session1'
    directory.mkdir(parents=True)
    profile['work_dir'] = str(root/'workers'/profile['host_id'])
    profile['route_profiles'] = [dict(route_kind='artificial', profile=dict(profile))]
    profile['pbs'] = dict(allocation_dir=str(directory))
    gateway.atomic(directory/'PROFILE.json', profile)
    gateway.atomic(directory/'ALLOCATION.json', dict(job_id=PBS_JOB))
    gateway.atomic(directory/'STATE.json', dict(worker.stamp(), state='READY'))
    monkeypatch.setenv('PBS_JOBID', PBS_JOB)
    first['request']['route']['artificial']['sleep_seconds'] = 45
    first['request_sha256'] = worker.digest(first['request'])
    second = deepcopy(first)
    second['job_id'] = second['request']['request_id'] = 'independent'
    second['request']['route']['artificial']['sleep_seconds'] = .02
    second['request_sha256'] = worker.digest(second['request'])
    assignments = {item['job_id']: item for item in (first, second)}
    store = JobStore(tmp_path/'queue.sqlite3')
    assert store.reserve(first['method'], first['job_id'], first['request'], 4, True)

    def rpc(endpoint, value):
        if endpoint == '/v1/poll':
            rows = store.claim(profile['host_id'], value['slots'])
            return dict(stop=False, assignments=[dict(assignments[row['job_id']], attempt_id=row['attempt_id'])
                                                  for row in rows])
        if endpoint == '/v1/state':
            store.update(profile['host_id'], value['job_id'], value['attempt_id'], value['state'], value['detail'])
        elif endpoint == '/v1/complete':
            store.complete(profile['host_id'], value['job_id'], value['attempt_id'], value['request_sha256'], value['files'])
            store.adopt(value['job_id'])
        return dict(ok=True)

    instance = worker.Worker(profile, 'http://127.0.0.1:1', transport=rpc)
    unrelated = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True)
    try:
        instance.tick()
        row = store.row(first['job_id'])
        attempt = instance.work/first['job_id']/row['attempt_id']
        until(lambda: (attempt/'WORKER_LAUNCH.json').is_file(), lambda: instance.tick(acquire=False))
        (attempt/'partial.txt').write_text('artificial partial evidence')
        request = dict(action='attempt_stop', token=directory.name, pbs_job_id=PBS_JOB,
                       **{k: row[k] for k in control.IDENTITY})
        with patch.object(gateway, 'qstat', return_value={PBS_JOB:dict(job_state='R')}):
            with pytest.raises(ValueError, match='selected request'):
                gateway.handle(root, dict(request, request_sha256='wrong'))
            assert gateway.handle(root, request)['stop_requested']
            assert gateway.handle(root, request)['stop_requested']
        assert store.reserve(second['method'], second['job_id'], second['request'], 4, True)
        until(lambda: store.row(second['job_id'])['adopted_epoch'] is not None, instance.tick)
        stopped = gateway.handle(root, dict(request, action='attempt_status'))
        assert stopped['worker_state']['detail']['pbs_attempt_exit']['operator_stop'] is True
        assert worker.read(attempt/'PROCESS_RETURN.json')['signal'] == signal.SIGTERM
        assert (attempt/'partial.txt').read_text() == 'artificial partial evidence'
        assert store.row(first['job_id'])['state'] == 'UNKNOWN'
        assert store.row(first['job_id'])['attempt_id'] == row['attempt_id']
        assert store.row(first['job_id'])['adopted_epoch'] is None
        assert store.row(first['job_id'])['detail']['resource_released'] is True
        assert [e['event'] for e in store.events()].count('ASSIGN') == 2
        assert [e['event'] for e in store.events()].count('ADOPT') == 1
        assert worker.read(directory/'ALLOCATION.json')['job_id'] == PBS_JOB
        assert unrelated.poll() is None and not (directory/'CONTROL.json').exists()
    finally:
        for process in instance.processes.values():
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=5)
        instance.close()
        unrelated.terminate()
        unrelated.wait(timeout=5)


def test_missing_receipt_releases_only_after_verified_session_exit(tmp_path, monkeypatch):
    attempt = tmp_path/'attempt'
    attempt.mkdir()
    profile = dict(host_id='worker-test', work_dir=str(tmp_path),
                   pbs=dict(allocation_dir=str(tmp_path/'allocation')))
    assignment = dict(job_id='j', attempt_id='a', request_sha256='fixed')
    monkeypatch.setenv('PBS_JOBID', PBS_JOB)
    process = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(20)'], start_new_session=True)
    instance = object.__new__(worker.Worker)
    instance.profile, instance.processes = profile, {attempt: process}
    owner = dict(assignment, token='allocation', allocation_dir=profile['pbs']['allocation_dir'], pbs_job_id=PBS_JOB,
                 supervisor_pid=process.pid, clock_id=worker.stamp()['clock_id'])
    detached = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(20)'], start_new_session=True,
                                env=control.adapter_environment(owner))
    try:
        worker.atomic(attempt/control.OWNER, owner)
        for name in ('SUPERVISOR_STARTED.json', 'SUPERVISOR_LAUNCH.json'):
            worker.atomic(attempt/name, dict(pid=process.pid, session_id=process.pid))
        (attempt/'TRANSPORT_TIMING.jsonl').write_text(json.dumps(worker.stamp())+'\n')
        (attempt/'WORKER_PROCESS.lock').touch()
        worker.save_state(attempt, 'RUNNING')
        assert instance._reconcile(attempt, assignment)['state'] == 'RUNNING'
        process.terminate()
        process.wait(timeout=5)
        state = instance._reconcile(attempt, assignment)
        assert state['state'] == 'UNKNOWN' and not state['detail'].get('resource_released')
    finally:
        for child in (process, detached):
            if child.poll() is None:
                child.terminate()
            child.wait(timeout=5)
    until(lambda: instance._reconcile(attempt, assignment)['detail'].get('resource_released'))
    state = instance._reconcile(attempt, assignment)
    assert state['state'] == 'UNKNOWN' and state['detail']['resource_released'] is True
    assert state['detail']['pbs_attempt_exit']['operator_stop'] is False
    assert not (attempt/'PROCESS_RETURN.json').exists()


def test_stop_read_error_keeps_waiting_for_same_adapter(tmp_path, monkeypatch):
    polls = iter([OSError('temporary STOP read failure'), False])
    def read_stop(attempt, owner):
        value = next(polls)
        if isinstance(value, OSError):
            raise value
        return value

    class Adapter:
        calls = 0
        def wait(self, timeout):
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired('artificial adapter', timeout)
            return 0

    adapter = Adapter()
    monkeypatch.setattr(control, 'stop_requested', read_stop)
    assert control.wait_adapter(adapter, tmp_path, {'token':'test'}, None) == (0, False)
    assert adapter.calls == 2


def test_expired_allocation_after_dry_check_retains_prelaunch_receipt(tmp_path, monkeypatch):
    attempt = tmp_path/'job/attempt'
    attempt.mkdir(parents=True)
    assignment = dict(job_id='job', attempt_id='attempt', request_sha256='fixed',
                      request=dict(route={'kind':'artificial'}))
    worker.atomic(attempt/'ASSIGNMENT.json',assignment)
    worker.atomic(attempt/'WORKER_PROFILE.json',{})
    worker.save_state(attempt,'STARTING')
    horizon = dict(deadline=time.monotonic()+200, rules={'task_seconds':{'q3':60},'drain_seconds':10},
                   host='pbs-a', minimum_task_seconds=60)
    monkeypatch.setenv('RPE_PBS_LOCAL_HORIZON', json.dumps(horizon))
    monkeypatch.setattr(worker,'validate_assignment',lambda *args, **kwargs: assignment['request'])
    monkeypatch.setattr(worker,'event',lambda *args, **kwargs: None)
    monkeypatch.setattr(worker.PBSAttempt,'register',lambda *args: None)
    modes = []
    def run_adapter(profile, path, mode, output):
        modes.append(mode)
        worker.atomic(output/'DRY_CHECK.json',{'status':'DRY_CHECK_PASS'})
        monkeypatch.setattr(time,'monotonic',lambda: horizon['deadline']-5)
        return 0
    monkeypatch.setattr(worker,'_run_adapter',run_adapter)
    assert worker.supervise(attempt) == 2 and modes == ['dry-check']
    receipt = worker.read(attempt/'SUPERVISOR_PRELAUNCH_FAILURE.json')
    assert receipt['attempt_id']=='attempt' and receipt['scientific_execution_started'] is False
    assert 'remaining time' in receipt['reason'] and not (attempt/'SCIENTIFIC_STARTING.json').exists()


@pytest.mark.parametrize('mode', ['ended', 'expired', 'corrupt', 'unexpired', 'fixed', 'locked'])
def test_release_retires_exact_resultless_preparation_once(tmp_path, monkeypatch, mode):
    import fcntl
    from rpe_pbs_release_interruption import RESULTLESS_WAIT_SECONDS, retry_resultless_release
    from trottertracks.rpe_preparation_queue import normalize_preparation_request
    from trottertracks.rpe_q3_timing import stamp

    root = tmp_path/'run'
    part = root/'independent-search/parts/fixture'
    allocation = root/'allocations'/('a'*32)
    store = JobStore(part/'distributed/QUEUE.sqlite3')
    request = normalize_preparation_request(dict(method='HCHAIN', route={'kind':'preparation'},
        original_contract=dict(one_shot=mode=='fixed'), preparation=dict(stage='compile',
        provider='HCHAIN_SCOPED',source=dict(commit='a'*40,files={}),artificial=True)))
    method, job = 'PREPARATION:compile', request['request_id']
    assert store.reserve(method,job,request,'UNLIMITED',True)
    assignment, = store.claim('local',1,allowed_jobs=[job])
    attempt = assignment['attempt_id']
    assert store.update('local',job,attempt,'RUNNING',{})
    if mode == 'corrupt':
        assert store.update('local',job,attempt,'COMPLETED_PENDING_TRANSFER',{})
    row = store.row(job)
    spool = part/'worker'/job/attempt
    destination = part/'jobs'/method/job
    for path in (spool, allocation, destination):
        path.mkdir(parents=True)
    def write(path, data):
        path.write_text(json.dumps(data))
    write(destination/'REQUEST.json',request)
    write(spool/'ASSIGNMENT.json',assignment)
    write(spool/'SUPERVISOR_STARTED.json',{'pid':734})
    write(spool/control.OWNER,dict({k:row[k] for k in control.IDENTITY},
          allocation_dir=str(allocation),token=allocation.name,clock_id=stamp()['clock_id'],
          pbs_job_id=PBS_JOB,supervisor_pid=734))
    lock = spool/'WORKER_PROCESS.lock'
    lock.touch()
    write(allocation/'SESSION_START.json',dict(job_id=PBS_JOB,epoch=1))
    write(allocation/'ALLOCATION.json',dict(job_id=PBS_JOB))
    if mode not in ('expired','unexpired'):
        write(allocation/'SESSION_END.json',dict(reason='WORKER_EXIT',returncode=0,epoch=2))
    if mode == 'expired':
        monkeypatch.setattr('trottertracks.rpe_q3_timing.stamp',
            lambda original=stamp(): dict(original, epoch=row['started_epoch']+RESULTLESS_WAIT_SECONDS['compile']))
        monkeypatch.setattr(worker,'session_has_live_members',lambda pid: False)
        monkeypatch.setattr(control,'detached_child_remains',lambda *a,**kw: False)
    corruption = None
    if mode == 'corrupt':
        write(spool/'OUTCOME.json',{'status':'PREPARATION_COMPLETE','artifacts':{}})
        corruption = {'reason':'Pending handoff result hash differs'}
    spec = dict(executor=dict(distributed=dict(preparation=dict(budgets=dict(compile='UNLIMITED')))))
    args = store,part,row,root,{'pbs':allocation.name},spec,corruption
    if mode == 'locked':
        with lock.open('rb') as stream:
            fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with pytest.raises(BlockingIOError):
                retry_resultless_release(*args)
    elif mode in ('fixed','unexpired'):
        assert not retry_resultless_release(*args)
    else:
        assert retry_resultless_release(*args)
        assert not retry_resultless_release(*args)
        assert store.row(job)['request'] == request
        with pytest.raises(ValueError, match='different execution host/attempt'):
            store.complete_hashed('local',job,attempt,row['request_sha256'],'a'*64)
        new, = store.claim('local',1,allowed_jobs=[job])
        assert new['attempt_id'] != attempt and new['request_sha256'] == row['request_sha256']
        store.complete_hashed('local',job,new['attempt_id'],row['request_sha256'],'b'*64)
        assert store.row(job)['completion_sha256'] == 'b'*64
        assert store.adopt(job) and not store.adopt(job)
        proofs = [event['detail']['retry'] for event in store.events() if event['event']=='PREPARATION_RELEASE_REQUEUED']
        assert len(proofs) == 1 and proofs[0]['terminal_status'] == 'RESULTLESS'
        if mode == 'corrupt':
            assert (spool/'OUTCOME.json').is_file()
        assert store.retired_attempt(job,'local',attempt,row['request_sha256'])
