"""A user-stopped resume requeues preparations the memory pilot ended, with the controller's own checks."""
import hashlib
import json

import pytest

import rpe_pbs_release_interruption as release
from rpe_pbs_file_assignment import encode
from trottertracks import rpe_local_audit_pilot as pressure
from trottertracks.rpe_preparation_queue import normalize_preparation_request
from trottertracks.rpe_q3_recovery import released_memory_preparation_evidence
from trottertracks.rpe_q3_store import JobStore

HOST, TOKEN, JOB_ID = 'pbs', 'a'*32, '1.fixture'


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode(value))


def stopped_run(tmp_path, monkeypatch, *, stage='audit', budget='UNLIMITED', end=None):
    monkeypatch.setattr(release, 'on_compute_node', lambda: None)
    root = tmp_path/'run'
    sessions = {HOST: TOKEN}
    package = '1'*20
    plan = dict(round=dict(executor=dict(distributed=dict(pbs=dict(workers=[dict(host_id=HOST)])))),
                packages=[dict(id=package)])
    path = root/'offline-plans'/(hashlib.sha256(encode(plan)).hexdigest()+'.json')
    put(path, plan)
    allocation = root/'allocations'/TOKEN
    put(allocation/'CONTROL.json', dict(stop=True, release_when_idle=True))
    put(allocation/'SESSION_START.json', dict(job_id=JOB_ID))
    put(allocation/'SESSION_END.json', end or dict(reason='WORKER_EXIT', returncode=0))
    part = root/'independent-search/parts'/package
    put(part/'STOP_REQUESTED.json', dict(reason='PBS_BLOCK_HANDOFF'))
    put(part/'ROUND.json', dict(max_new_q3_per_method={},
        executor=dict(distributed=dict(preparation=dict(budgets={s: budget for s in ('signal', 'compile', 'audit')})))))
    (part/'OWNER.lock').touch()
    store = JobStore(part/'distributed/QUEUE.sqlite3')
    request = normalize_preparation_request(dict(method='HCHAIN', route={'kind': 'preparation'},
        original_contract={'scope_owner': 'fixture'}, preparation=dict(provider='HCHAIN_SCOPED', stage=stage,
            source={'commit': 'a'*40, 'files': {}}, artificial=True, outputs=['leaf.json'])))
    job_id, method = request['request_id'], 'PREPARATION:'+stage
    assert store.reserve(method, job_id, request, budget, True)
    fields = {pressure.ASSIGNED: True, pressure.UNIFIED: True,
              pressure.LIVE_LAUNCH: dict(free_bytes=512, occupied=12)}
    row, = store.claim('local', 1, allowed_jobs=[job_id], assignment_detail=fields)
    attempt = row['attempt_id']
    store.update('local', job_id, attempt, 'RUNNING')
    identity = {key: row[key] for key in pressure.IDENTITY}
    owner = dict(identity, pbs_job_id=JOB_ID, allocation_dir=str(allocation), token=TOKEN,
                 clock_id='fixture', supervisor_pid=999999)
    proof = dict(identity, drained=True, pbs_job_id=JOB_ID, live_headroom=True)
    detail = dict(reason='LOCAL_AUDIT_MEMORY_PRESSURE', resource_released=True, automatic_retry=False,
                  **{pressure.ENDED: proof})
    profile = dict(host_id='local', work_dir=str(part/'worker'), **{pressure.UNIFIED: True,
        pressure.PBS_POLICY: dict(job_id=JOB_ID, allocation_dir=str(allocation), memory_bytes=1024)})
    worker = part/'worker'/job_id/attempt
    job = part/'jobs'/method/job_id
    put(job/'REQUEST.json', request)
    put(worker/'ASSIGNMENT.json', dict(identity, method=method, request=request, **fields))
    put(worker/'WORKER_PROFILE.json', profile)
    put(worker/'WORKER_STATE.json', dict(state='UNKNOWN', detail=detail))
    put(worker/'PROCESS_RETURN.json', dict(returncode=None, signal=15, automatic_retry=False, **{pressure.ENDED: proof}))
    put(worker/release.attempt_control.OWNER, owner)
    put(worker/'SUPERVISOR_STARTED.json', {'pid': 999999})
    (worker/'WORKER_PROCESS.lock').touch()
    store.report_worker_state('local', dict(identity, host_id='local', state='UNKNOWN', detail=detail))
    row = store.row(job_id)
    assert row['state'] == 'UNKNOWN'
    inventory = dict(status='HOLD', namespace=root.name, plan_sha256=path.stem,
        sessions={HOST: dict(session=TOKEN, session_start=release.read(allocation/'SESSION_START.json'),
                             session_end=release.read(allocation/'SESSION_END.json'))},
        packages={part.name: dict(unresolved=[{k: row[k] for k in ('method', 'state', *pressure.IDENTITY)}])})
    return path, sessions, inventory, store, job_id, attempt, worker, job


@pytest.mark.parametrize('stage', ['audit', 'compile', 'signal'])
def test_user_resume_requeues_a_memory_released_preparation(tmp_path, monkeypatch, stage):
    path, sessions, inventory, store, job_id, attempt, worker, _ = stopped_run(tmp_path, monkeypatch, stage=stage)
    restored = release.reconcile_stopped_attempts(path, sessions, inventory)
    assert [(r['job_id'], r['attempt_id']) for r in restored] == [(job_id, attempt)]
    row = store.row(job_id)
    assert row['state'] == 'QUEUED' and row['attempt_id'] is None
    event, = [e for e in store.events() if e['event'] == 'PREPARATION_RELEASE_REQUEUED']
    assert event['detail']['retry']['terminal_status'] == 'RESULTLESS'
    assert (worker/'PROCESS_RETURN.json').is_file()   # the stopped attempt's evidence is kept
    assert not release.reconcile_stopped_attempts(path, sessions, inventory)


@pytest.mark.parametrize('fault', ['worker_error_end', 'boolean_exit_code', 'other_session', 'other_job',
                                   'other_allocation', 'malformed_owner', 'fixed_budget', 'saved_outcome',
                                   'not_drained'])
def test_user_resume_keeps_unproved_memory_attempts(tmp_path, monkeypatch, fault):
    end = dict(reason='WORKER_ERROR', returncode=1) if fault == 'worker_error_end' else None
    if fault == 'boolean_exit_code':
        end = dict(reason='WORKER_EXIT', returncode=False)
    budget = 3 if fault == 'fixed_budget' else 'UNLIMITED'
    path, sessions, inventory, store, job_id, attempt, worker, job = stopped_run(
        tmp_path, monkeypatch, end=end, budget=budget)
    if fault == 'worker_error_end':
        inventory['sessions'][HOST]['session_end'] = dict(end)
        with pytest.raises(ValueError, match='live session'):
            release.reconcile_stopped_attempts(path, sessions, inventory)
        assert store.row(job_id)['state'] == 'UNKNOWN'
        return
    if fault in ('other_session', 'other_job', 'other_allocation'):
        owner = json.loads((worker/release.attempt_control.OWNER).read_bytes())
        field, value = {
            'other_session': ('token', 'b'*32),
            'other_job': ('pbs_job_id', '2.fixture'),
            'other_allocation': ('allocation_dir', str(tmp_path/'other'/TOKEN)),
        }[fault]
        put(worker/release.attempt_control.OWNER, dict(owner, **{field: value}))
    if fault == 'malformed_owner':
        put(worker/release.attempt_control.OWNER, ['invalid'])
    if fault == 'saved_outcome':
        put(job/'OUTCOME.json', dict(status='PREPARATION_COMPLETE'))
    if fault == 'not_drained':
        row = store.row(job_id)
        detail = dict(row['detail'])
        detail[pressure.ENDED] = dict(detail[pressure.ENDED], drained=False)
        with store._connection(write=True) as db:
            db.execute('UPDATE jobs SET detail=? WHERE job_id=?', (encode(detail).decode(), job_id))
    assert not release.reconcile_stopped_attempts(path, sessions, inventory)
    row = store.row(job_id)
    assert row['state'] == 'UNKNOWN' and row['attempt_id'] == attempt


@pytest.mark.parametrize('stopped_resume', [False, True], ids=['live', 'stopped-resume'])
@pytest.mark.parametrize('field', ['job_id', 'allocation_dir'])
def test_memory_evidence_requires_matching_allocation(tmp_path, monkeypatch, stopped_resume, field):
    _, _, _, store, job_id, attempt, worker, job = stopped_run(tmp_path, monkeypatch)
    transfer = worker.parents[2]/'distributed/transfers'/job_id/attempt
    row = store.row(job_id)
    profile = release.read(worker/'WORKER_PROFILE.json')
    owner_binding = profile[pressure.PBS_POLICY]
    other_value = {'job_id': '2.fixture', 'allocation_dir': str(tmp_path/'other'/TOKEN)}[field]
    other_binding = dict(owner_binding, **{field: other_value})

    def verify(current):
        # A successor runs in a different PBS environment from its predecessor.
        live = other_binding if stopped_resume else current
        monkeypatch.setenv('PBS_JOBID', live['job_id'])
        monkeypatch.setenv('RPE_PBS_Q3_ALLOCATION_DIR', live['allocation_dir'])
        live_profile = dict(profile, **{pressure.PBS_POLICY: live})
        kwargs = {'binding': current} if stopped_resume else {}
        return released_memory_preparation_evidence(row, worker, job, transfer, live_profile, **kwargs)

    assert verify(owner_binding) is not None
    assert verify(other_binding) is None


@pytest.mark.parametrize('handoff,completed', [(True, False), (False, False), (True, True)])
def test_release_recovers_memory_exit_after_drain(tmp_path, monkeypatch, handoff, completed):
    path, sessions, inventory, store, job_id, attempt, worker, job = stopped_run(tmp_path, monkeypatch)
    update = dict(worker_source='b'*40, worker_root='/release', handoff_completed_q3=True)
    if handoff:
        update['handoff_completed_preparations'] = True
    put(path.parents[1]/'allocations'/TOKEN/'CONTROL.json', dict(stop=True, transport_release_update=update))
    if completed:
        put(job/'OUTCOME.json', dict(status='PREPARATION_COMPLETE'))
    restored = release.reconcile_interruptions(path, sessions, update, inventory)
    assert bool(restored) == (handoff and not completed)
    assert store.row(job_id)['state'] == ('QUEUED' if restored else 'UNKNOWN')
    assert (worker/'PROCESS_RETURN.json').is_file()
