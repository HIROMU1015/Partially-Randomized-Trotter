"""Existing receipt settlement with synthetic owned attempts."""
import json
from pathlib import Path
import sys

from contextlib import nullcontext

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import rpe_pbs_settle_preparations as settle
from trottertracks import rpe_local_audit_pilot as pressure
from trottertracks.rpe_preparation_artifacts import ArtifactCache
from trottertracks.rpe_q3_store import JobStore, digest


def write(path, value):
    path.write_text(json.dumps(value))


@pytest.fixture
def attempt(tmp_path):
    store = JobStore(tmp_path/'QUEUE.sqlite3')
    name = 'prep-'+'1'*24
    token = '2'*32
    request = dict(request_id=name, route=dict(kind='preparation'), preparation=dict(
        provider='HCHAIN_SCOPED', stage='compile', source=dict(commit='fixed')))
    sha = digest(request)
    worker = tmp_path/'worker'/name/token
    job = tmp_path/'jobs'/name
    stage = tmp_path/'transfer'/name/token
    worker.mkdir(parents=True)
    job.mkdir(parents=True)
    write(job/'REQUEST.json', request)
    with store._connection(write=True) as db:
        db.execute("""INSERT INTO jobs(job_id,method,request,request_sha256,contract,state,host_id,
                   attempt_id,enqueued_epoch,updated_epoch)
                   VALUES(?,'PREPARATION:compile',?,?,'{}','ASSIGNED','local',?,1,1)""",
                   (name, json.dumps(request), sha, token))
    return store, name, token, sha, request, worker, job, stage


def test_settle_preparation_exactly_once(attempt, tmp_path):
    store, name, token, sha, request, worker, job, stage = attempt
    store.update('local', name, token, 'STARTING')
    store.update('local', name, token, 'RUNNING')
    store.update('local', name, token, 'COMPLETED_PENDING_TRANSFER')
    write(worker/'ASSIGNMENT.json', dict(request=request))
    write(worker/'WORKER_STATE.json', dict(state='COMPLETED_PENDING_TRANSFER'))
    write(worker/'PROCESS_RETURN.json', dict(returncode=0, signal=None))
    write(worker/'PREPARATION_RECEIPT.json', dict(returncode=0, signal=None, source=request['preparation']['source']))
    write(worker/'ARTIFACT_MANIFEST.json', {})
    write(worker/'OUTCOME.json', dict(request_id=name, request_sha256=sha, stage='compile',
                                      source_manifest=request['preparation']['source'],
                                      status='PREPARATION_COMPLETE', artifacts={}))
    options = dict(execute=True, recheck=lambda: None)
    cache = ArtifactCache(tmp_path/'artifacts')
    assert settle.complete_preparation(store, store.row(name), job, worker, stage, {}, cache,
                                       **options) == 'ACCEPTED'
    accepted = store.row(name)
    assert accepted['request_sha256'] == sha and accepted['request'] == request
    assert accepted['adopted_epoch'] is None
    assert (worker/'OUTCOME.json').read_bytes() == (job/'OUTCOME.json').read_bytes()
    assert settle.accepted_result(accepted, stage, job, worker, execute=True, store=store) == 'ALREADY_ACCEPTED'
    assert store.adopt(name)
    assert not store.adopt(name)
    with store._connection() as db:
        assert db.execute("SELECT count(*) FROM events WHERE event='ACCEPT'").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM events WHERE event='ADOPT'").fetchone()[0] == 1
    (stage/'PREPARATION_RECEIPT.json').unlink()
    write(stage/'PREPARATION_RECEIPT.json', {'changed': True})
    with pytest.raises(ValueError, match='hash'):
        settle.accepted_result(store.row(name), stage, job, worker, execute=True, store=store)


def test_released_memory_attempt_preserves_original_and_requeues(attempt):
    store, name, token, sha, request, worker, job, stage = attempt
    identity = dict(job_id=name, attempt_id=token, request_sha256=sha)
    owner = dict(identity, allocation_dir='/fixed/allocation', pbs_job_id='fixed.job')
    assignment = dict(identity, request=request, **{pressure.ASSIGNED: True, pressure.UNIFIED: True})
    profile = dict(host_id='local', **{pressure.UNIFIED: True, pressure.PBS_POLICY: dict(
        allocation_dir=owner['allocation_dir'], job_id=owner['pbs_job_id'], memory_bytes=1024)})
    proof = dict(identity, drained=True, pbs_job_id=owner['pbs_job_id'], live_headroom=True)
    detail = dict(resource_released=True, **{pressure.ENDED: proof, pressure.ASSIGNED: True,
        pressure.UNIFIED: True, pressure.LIVE_LAUNCH: dict(free_bytes=400, occupied=2)})
    store.update('local', name, token, 'STARTING')
    store.update('local', name, token, 'RUNNING', detail)
    store.update('local', name, token, 'UNKNOWN', detail)
    with store._connection(write=True) as db:
        db.execute("UPDATE jobs SET detail=? WHERE job_id=?", (json.dumps(detail), name))
    write(worker/'PBS_ATTEMPT_OWNER.json', owner)
    write(worker/'ASSIGNMENT.json', assignment)
    write(worker/'WORKER_STATE.json', dict(state='UNKNOWN', detail=detail))
    write(worker/'PROCESS_RETURN.json', dict(signal=15, automatic_retry=False, **{pressure.ENDED: proof}))
    with pytest.raises(ValueError, match='result or receipt'):
        (worker/'PREPARATION_RECEIPT.json').touch()
        settle.release_pressure_attempt(store, store.row(name), job, worker, stage, assignment, profile,
            owner, 'UNLIMITED', execute=True, recheck=lambda: None)
    (worker/'PREPARATION_RECEIPT.json').unlink()
    assert settle.release_pressure_attempt(store, store.row(name), job, worker, stage, assignment, profile,
        owner, 'UNLIMITED', execute=True, recheck=lambda: None) == 'RELEASED_WITHOUT_RESULT'
    assert store.row(name)['state'] == 'QUEUED'
    assert store.row(name)['request'] == request and store.row(name)['adopted_epoch'] is None
    assert (worker/'PROCESS_RETURN.json').exists()
    assert store.retired_attempt(name, 'local', token, sha)['event'] == 'PREPARATION_RELEASE_REQUEUED'


@pytest.mark.parametrize('stale', ['ASSIGNED', 'STARTING', 'RUNNING'])
def test_restore_completed_preparation_with_stale_assigned_state(attempt, tmp_path, monkeypatch, stale):
    store, name, token, sha, request, _, _, _ = attempt
    for state in ('STARTING', 'RUNNING')[:('ASSIGNED', 'STARTING', 'RUNNING').index(stale)]:
        store.update('local', name, token, state)
    part, allocation = tmp_path/'part', tmp_path/'session'
    worker = part/'worker'/name/token
    job = part/'jobs'/'PREPARATION:compile'/name
    worker.mkdir(parents=True)
    job.mkdir(parents=True)
    (worker/'WORKER_PROCESS.lock').touch()
    identity = dict(job_id=name, attempt_id=token, request_sha256=sha)
    monkeypatch.setenv('PBS_JOBID', 'fixed.job')
    monkeypatch.setattr(settle.pbs, 'stamp', lambda: {'clock_id': 'local-clock'})
    monkeypatch.setattr(settle, 'supervisor_session_ended', lambda _: True)
    write(job/'REQUEST.json', request)
    write(worker/'ASSIGNMENT.json', dict(identity, request=request))
    write(worker/'PBS_ATTEMPT_OWNER.json', dict(identity, token=allocation.name,
          allocation_dir=str(allocation), pbs_job_id='fixed.job', clock_id='local-clock'))
    write(worker/'WORKER_STATE.json', dict(state='COMPLETED_PENDING_TRANSFER'))
    write(worker/'PROCESS_RETURN.json', dict(returncode=0))
    write(worker/'PREPARATION_RECEIPT.json', dict(returncode=0, source=request['preparation']['source']))
    write(worker/'ARTIFACT_MANIFEST.json', {})
    write(worker/'OUTCOME.json', dict(request_id=name, request_sha256=sha, stage='compile',
                                      source_manifest=request['preparation']['source'],
                                      status='PREPARATION_COMPLETE', artifacts={}))
    args = (part, allocation, (name,token,sha), {}, ArtifactCache(tmp_path/'artifacts'), 'UNLIMITED')
    opts = dict(execute=True, recheck=lambda: None)
    with pytest.raises(ValueError, match='not a complete owned result'):
        settle.settle_one(store, store.row(name), *args, **opts)
    write(worker/'PREPARATION_RECEIPT.json', dict(returncode=1, source=request['preparation']['source']))
    with pytest.raises(ValueError, match='terminal preparation receipt'):
        settle.settle_one(store, store.row(name), *args, ended=True, **opts)
    assert store.row(name)['state'] == stale
    write(worker/'PREPARATION_RECEIPT.json', dict(returncode=0, source=request['preparation']['source']))
    assert settle.settle_one(store, store.row(name), *args, ended=True, **opts) == 'ACCEPTED'
    row = store.row(name)
    assert row['state'] == 'ACCEPTED' and row['attempt_id'] == token and row['adopted_epoch'] is None
    assert settle.settle_one(store, row, *args, ended=True, **opts) == 'ALREADY_ACCEPTED'


def test_ended_release_selects_only_finished_owned_preparations(tmp_path, monkeypatch):
    """H4/H6 2026-12-12: finished spools left ASSIGNED/STARTING/RUNNING after WORKER_EXIT."""
    root = tmp_path/'run'
    package = '1'*20
    part = root/'independent-search/parts'/package
    token, other = 'a'*32, 'b'*32
    rows, owners = [], []
    cases = [('prep-'+'1'*24, 'ASSIGNED', 'PREPARATION:compile', 'COMPLETED_PENDING_TRANSFER', token),
             ('prep-'+'2'*24, 'STARTING', 'PREPARATION:audit', 'COMPLETED_PENDING_TRANSFER', token),
             ('prep-'+'3'*24, 'RUNNING', 'PREPARATION:compile', 'COMPLETED_PENDING_TRANSFER', token),
             ('prep-'+'4'*24, 'RUNNING', 'PREPARATION:compile', 'UNKNOWN', token),
             ('prep-'+'5'*24, 'ASSIGNED', 'PREPARATION:compile', 'COMPLETED_PENDING_TRANSFER', other),
             ('job-q3', 'RUNNING', 'PR_DF', 'COMPLETED_PENDING_TRANSFER', token)]
    for index, (job, state, method, spool, owner) in enumerate(cases):
        attempt = f'{index:032x}'
        worker = part/'worker'/job/attempt
        worker.mkdir(parents=True)
        write(worker/'WORKER_STATE.json', dict(state=spool))
        rows.append(dict(job_id=job, attempt_id=attempt, request_sha256=f'{index:064x}', state=state, method=method))
        owners.append(owner)
    inventory = dict(packages={package: dict(unresolved=rows, unresolved_owner_sessions=owners)})
    calls = []

    def fake_settle(part_path, allocation, targets, *, execute, ended):
        calls.append((part_path, allocation, targets, execute, ended))
        return iter([dict(job=t[0], attempt=t[1], status='ACCEPTED') for t in targets])

    monkeypatch.setattr(settle, 'settle', fake_settle)
    result = settle.settle_finished_after_release(root, dict(packages=[dict(id=package)]), {'pbs': token}, inventory)
    (part_path, allocation, targets, execute, ended), = calls
    assert part_path == part and allocation == root/'allocations'/token and execute and ended
    assert [t[0] for t in targets] == ['prep-'+'1'*24, 'prep-'+'2'*24, 'prep-'+'3'*24]
    assert all(r['status'] == 'ACCEPTED' and r['package'] == package for r in result)
    inventory['packages'][package]['unresolved_owner_sessions'] = owners[:-1]
    calls.clear()
    assert settle.settle_finished_after_release(root, dict(packages=[dict(id=package)]), {'pbs': token}, inventory) == []
    assert not calls


@pytest.mark.parametrize('named', [True, False])
def test_ended_settlement_allows_only_named_active_rows(attempt, tmp_path, monkeypatch, named):
    store, name, token, sha, request, _, _, _ = attempt
    store.update('local', name, token, 'STARTING')
    part = tmp_path/'part'
    (part/'distributed').mkdir(parents=True)
    (part/'distributed/QUEUE.sqlite3').write_bytes((tmp_path/'QUEUE.sqlite3').read_bytes())
    write(part/'ROUND.json', dict(executor=dict(distributed=dict(local_worker=dict(host_id='local'),
                                                                  preparation=dict(budgets=dict(compile='UNLIMITED'))))))
    write(part/'distributed/LOCAL_WORKER.json', dict(work_dir=str(part/'worker'), host_id='local',
                                                    central_artifact_cache_directory=str(part/'distributed/artifacts')))
    monkeypatch.setattr(settle, 'drain_scope', lambda *a, **k: ('job', 'clock', 'source'))
    monkeypatch.setattr(settle, 'settle_one', lambda *a, **k: 'ACCEPTED')
    targets = [(name, token, sha)] if named else [('prep-'+'9'*24, '9'*32, '9'*64)]
    with pytest.raises(ValueError, match='still has active attempts') if not named else nullcontext():
        result = list(settle.settle_owned(part, tmp_path/'session', targets, execute=False, ended=True))
    if named:
        assert [r['status'] for r in result] == ['ACCEPTED']
    with pytest.raises(ValueError, match='still has active attempts'):
        list(settle.settle_owned(part, tmp_path/'session', targets, execute=False, ended=False))


def test_late_audit_release_during_drain(attempt, monkeypatch):
    from trottertracks import rpe_q3_worker as worker_module
    store, name, token, sha, request, worker, job, stage = attempt
    prep = request['preparation']
    prep.update(stage='audit', outputs=['price.json'])
    sha = digest(request)
    identity = dict(job_id=name, attempt_id=token, request_sha256=sha)
    owner = dict(identity, allocation_dir='/fixed/allocation', token='allocation', pbs_job_id='fixed.job',
                 supervisor_pid=41, clock_id=settle.pbs.stamp()['clock_id'])
    assignment = dict(identity, request=request, **{pressure.ASSIGNED: True, pressure.UNIFIED: True})
    profile = dict(host_id='local', **{pressure.UNIFIED: True, pressure.PBS_POLICY: dict(
        allocation_dir=owner['allocation_dir'], job_id=owner['pbs_job_id'], memory_bytes=1024)})
    proof = dict(owner, drained=False, live_headroom=True, reason='MEMORY_EMERGENCY_BOUNDARY')
    detail = dict(resource_released=False, reason='LOCAL_AUDIT_MEMORY_PRESSURE',
                  **{pressure.ENDED: proof, pressure.ASSIGNED: True, pressure.UNIFIED: True,
                     pressure.LIVE_LAUNCH: dict(free_bytes=400, occupied=2)})
    with store._connection(write=True) as db:
        db.execute("UPDATE jobs SET method=?,request=?,request_sha256=?,state='UNKNOWN',detail=? WHERE job_id=?",
                   (pressure.AUDIT, json.dumps(request), sha, json.dumps(detail), name))
    write(job/'REQUEST.json', request)
    write(worker/settle.pbs.OWNER, owner)
    write(worker/'ASSIGNMENT.json', assignment)
    write(worker/'WORKER_LAUNCH.json', dict(supervisor_pid=41, pid=43))
    write(worker/'WORKER_STATE.json', dict(state='UNKNOWN', detail=detail))
    write(worker/'PROCESS_RETURN.json', dict(signal=15, automatic_retry=False, **{pressure.ENDED: proof}))
    monkeypatch.setenv('PBS_JOBID', 'fixed.job')
    probes = [(worker_module, 'session_has_live_members'), (settle.pbs, 'group_has_live_members'),
              (settle.pbs, 'detached_child_remains'), (pressure, 'tagged_child_remains')]
    for module, key in probes:
        monkeypatch.setattr(module, key, lambda _: False)
    def release(execute=True):
        return settle.release_pressure_attempt(store, store.row(name), job, worker, stage, assignment, profile,
                                               owner, 'UNLIMITED', execute=execute, recheck=lambda: None)
    for module, key in probes:
        with monkeypatch.context() as patch:
            patch.setattr(module, key, lambda _: True)
            with pytest.raises(ValueError):
                release()
    for filename in ('price.json', 'STOP.json'):
        (worker/filename).touch()
        with pytest.raises(ValueError):
            release()
        (worker/filename).unlink()
    assert release(False) == 'RELEASE_VERIFIED'
    assert store.row(name)['state'] == 'UNKNOWN'
    assert release() == 'RELEASED_WITHOUT_RESULT'
    assert store.row(name)['state'] == 'QUEUED'
    assert json.loads((worker/'PROCESS_RETURN.json').read_bytes())[pressure.ENDED]['drained'] is False
    with store._connection() as db:
        event, = db.execute("SELECT detail FROM events WHERE event='PREPARATION_RELEASE_REQUEUED'").fetchall()
        record = json.loads(event[0])
        assert record['charged'] == 1 and record['retry']['release_recheck']['adapter_group'] == 43
        assert not record['original']['detail']['resource_released']
