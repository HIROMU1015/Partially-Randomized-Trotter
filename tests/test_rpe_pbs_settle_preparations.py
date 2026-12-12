"""Existing receipt settlement with synthetic owned attempts."""
import json
from pathlib import Path
import sys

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
    assert settle.accepted_result(accepted, stage, job, worker, execute=True) == 'ALREADY_ACCEPTED'
    assert store.adopt(name)
    assert not store.adopt(name)
    with store._connection() as db:
        assert db.execute("SELECT count(*) FROM events WHERE event='ACCEPT'").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM events WHERE event='ADOPT'").fetchone()[0] == 1
    (stage/'PREPARATION_RECEIPT.json').unlink()
    write(stage/'PREPARATION_RECEIPT.json', {'changed': True})
    with pytest.raises(ValueError, match='hash'):
        settle.accepted_result(store.row(name), stage, job, worker, execute=True)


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


def test_restore_completed_preparation_with_stale_assigned_state(attempt, tmp_path, monkeypatch):
    store, name, token, sha, request, _, _, _ = attempt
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
    assert store.row(name)['state'] == 'ASSIGNED'
    write(worker/'PREPARATION_RECEIPT.json', dict(returncode=0, source=request['preparation']['source']))
    assert settle.settle_one(store, store.row(name), *args, ended=True, **opts) == 'ACCEPTED'
    row = store.row(name)
    assert row['state'] == 'ACCEPTED' and row['attempt_id'] == token and row['adopted_epoch'] is None
    assert settle.settle_one(store, row, *args, ended=True, **opts) == 'ALREADY_ACCEPTED'
