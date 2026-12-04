"""Artificial attempt-only release interruption; no scientific adapters."""
import hashlib
from pathlib import Path
import pytest
import rpe_pbs_release_interruption as release
from rpe_pbs_file_assignment import encode
from trottertracks.rpe_q3_store import JobStore
from trottertracks import rpe_pbs_release_interruption as local_release

def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(encode(value))

def fixture(tmp_path,monkeypatch,budget='UNLIMITED',compile=False):
    monkeypatch.setattr(release,'on_compute_node',lambda:None)
    monkeypatch.setattr(local_release,'live_supervisor',lambda *a:True)
    root=tmp_path/'run';token='a'*32;host='pbs'
    sessions={host:token}
    update=dict(worker_source='b'*40,worker_root='/release/new')
    package='1'*20
    plan=dict(round=dict(executor=dict(distributed=dict(pbs=dict(workers=[dict(host_id=host)])))),
              packages=[dict(id=package)])
    path=root/'offline-plans'/(hashlib.sha256(encode(plan)).hexdigest()+'.json')
    put(path,plan)
    allocation=root/'allocations'/token
    put(allocation/'CONTROL.json',dict(stop=True,transport_release_update=update))
    put(allocation/'SESSION_START.json',dict(job_id='1.fixture'))
    part=root/'independent-search/parts'/package
    put(part/'STOP_REQUESTED.json',dict(reason='PBS_BLOCK_HANDOFF'))
    put(part/'ROUND.json',dict(max_new_q3_per_method=dict(PR_DF=budget),
        executor=dict(distributed=dict(preparation=dict(budgets=dict(compile=budget))))))
    (part/'OWNER.lock').touch()
    store=JobStore(part/'distributed/QUEUE.sqlite3')
    method='PREPARATION:compile' if compile else 'PR_DF'
    request=(dict(request_id='job',method='HCHAIN',route=dict(kind='preparation'),
                  preparation=dict(provider='HCHAIN_SCOPED',stage='compile',artificial=True,outputs=['compile-output.json']))
             if compile else dict(request_id='job',method='PR_DF',route=dict(kind='artificial')))
    assert store.reserve(method,'job',request,budget,True)
    row,=store.claim('local',1)
    store.update('local','job',row['attempt_id'],'RUNNING')
    row=store.row('job')
    worker,job,_=release.locations(part,row)
    owner=dict({k:row[k] for k in release.attempt_control.IDENTITY},
               token=token,allocation_dir=str(allocation),pbs_job_id='1.fixture',
               supervisor_pid=123,clock_id='fixture')
    put(worker/'PBS_ATTEMPT_OWNER.json',owner)
    put(worker/'ASSIGNMENT.json',dict({k:row[k] for k in release.attempt_control.IDENTITY},request=request,method=method))
    put(worker/'SUPERVISOR_STARTED.json',dict(pid=123))
    put(worker/'WORKER_STATE.json',dict(state='RUNNING',detail={}))
    put(job/'REQUEST.json',request)
    (worker/'WORKER_PROCESS.lock').touch()
    return path,sessions,update,root,allocation,part,store,worker,job,owner

def ended(f):
    path,sessions,update,root,allocation,part,store,worker,job,owner=f
    put(worker/'PBS_ATTEMPT_INTERRUPTED.json',dict(owner,action='SIGNAL_ADAPTER_GROUP'))
    put(worker/'PROCESS_RETURN.json',dict(returncode=None,signal=15,automatic_retry=False))
    proof=dict(owner,session_ended=True,operator_stop=True)
    detail=dict(reason='OPERATOR_PBS_ATTEMPT_STOP',resource_released=True,pbs_attempt_exit=proof,automatic_retry=False)
    put(worker/'WORKER_STATE.json',dict(state='UNKNOWN',detail=detail))
    store.update('local','job',owner['attempt_id'],'UNKNOWN',detail)
    put(allocation/'SESSION_END.json',dict(reason='WORKER_EXIT',returncode=0))
    row=store.row('job')
    inventory=dict(status='HOLD',namespace=root.name,plan_sha256=path.stem,
        sessions={h:dict(session=t,session_start=release.read(allocation/'SESSION_START.json'),
                         session_end=release.read(allocation/'SESSION_END.json')) for h,t in sessions.items()},
        packages={part.name:dict(unresolved=[{k:row[k] for k in ('method','state',*release.attempt_control.IDENTITY)}])})
    return inventory

@pytest.mark.parametrize('shell_status', [False, True])
def test_release_only_stop_requeues_exact_charged_attempt(tmp_path,monkeypatch,shell_status):
    f=fixture(tmp_path,monkeypatch)
    path,sessions,update,root,allocation,part,store,worker,job,owner=f
    requested=release.request_interruptions(path,sessions,update)
    assert len(requested)==1
    assert release.read(worker/'PBS_ATTEMPT_STOP_REQUEST.json')==owner
    assert release.read(worker/release.RELEASE_RETRY)==dict(owner=owner,release_update=update)
    inventory=ended(f)
    if shell_status:
        put(worker/'PROCESS_RETURN.json',dict(returncode=143,signal=None,automatic_retry=False))
    assert release.reconcile_interruptions(path,sessions,update,inventory)==requested
    assert store.row('job')['state']=='QUEUED'
    assert store.row('job')['attempt_id'] is None
    assert store.technical_retry_charges('PR_DF')==1
    assert release.read(worker/'PBS_ATTEMPT_INTERRUPTED.json')['action']=='SIGNAL_ADAPTER_GROUP'
    assert store.events()[-1]['detail']['original']['attempt_id']==owner['attempt_id']
    assert not release.reconcile_interruptions(path,sessions,update,inventory)

@pytest.mark.parametrize('fault',['permanent','result','science_stop','bad_exit','shell_without_marker','live_owner','no_budget','run_stop'])
def test_release_interruption_never_replays_ambiguous_or_scientific_stop(tmp_path,monkeypatch,fault):
    f=fixture(tmp_path,monkeypatch,budget=1 if fault=='no_budget' else 'UNLIMITED')
    path,sessions,update,root,allocation,part,store,worker,job,owner=f
    if fault=='permanent':
        put(worker/'PBS_ATTEMPT_STOP_REQUEST.json',owner)
    requested=release.request_interruptions(path,sessions,update)
    if fault in ('permanent','no_budget'):
        assert not requested
        return
    assert len(requested)==1
    inventory=ended(f)
    if fault=='result':put(worker/'HCHAIN_RESULT.json',dict(result=True))
    if fault=='science_stop':put(job/'STOP.json',dict(reason='SCIENTIFIC_STOP'))
    if fault=='bad_exit':put(worker/'PROCESS_RETURN.json',dict(returncode=0,signal=None,automatic_retry=False))
    if fault=='shell_without_marker':
        put(worker/'PROCESS_RETURN.json',dict(returncode=143,signal=None,automatic_retry=False))
        (worker/'PBS_ATTEMPT_INTERRUPTED.json').unlink()
    if fault=='run_stop':
        put(root/'independent-search/STOP_REQUESTED.json',dict(reason='USER_REQUESTED_STOP'))
        with pytest.raises(ValueError,match='permanent STOP'):
            release.reconcile_interruptions(path,sessions,update,inventory)
        return
    if fault=='live_owner':
        import fcntl
        with (worker/'WORKER_PROCESS.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert not release.reconcile_interruptions(path,sessions,update,inventory)
    else:
        assert not release.reconcile_interruptions(path,sessions,update,inventory)
    assert store.row('job')['state']=='UNKNOWN'
    assert store.technical_retry_charges('PR_DF')==0


def test_repeated_interruption_counts_already_stopped_unretired_attempt(tmp_path, monkeypatch):
    f=fixture(tmp_path,monkeypatch,budget=3)
    path,sessions,update,root,allocation,part,store,worker,job,owner=f
    request=dict(request_id='job2',method='PR_DF',route=dict(kind='artificial'))
    assert store.reserve('PR_DF','job2',request,3,True)
    row,=store.claim('local',1)
    store.update('local','job2',row['attempt_id'],'RUNNING')
    row=store.row('job2')
    worker2,job2,_=release.locations(part,row)
    owner2=dict({k:row[k] for k in release.attempt_control.IDENTITY},
               token=allocation.name,allocation_dir=str(allocation),pbs_job_id='1.fixture',
               supervisor_pid=456,clock_id='fixture')
    put(worker2/'PBS_ATTEMPT_OWNER.json',owner2)
    put(worker2/'ASSIGNMENT.json',dict({k:row[k] for k in release.attempt_control.IDENTITY},request=request))
    put(worker2/'SUPERVISOR_STARTED.json',dict(pid=456))
    put(worker2/'WORKER_STATE.json',dict(state='RUNNING',detail={}))
    put(job2/'REQUEST.json',request)
    (worker2/'WORKER_PROCESS.lock').touch()
    requested=release.request_interruptions(path,sessions,update)
    assert len(requested)==1
    first=requested[0]['job_id']
    first_row=store.row(first)
    first_owner=owner if first=='job' else owner2
    first_dir=worker if first=='job' else worker2
    proof=dict(first_owner,session_ended=True,operator_stop=True)
    detail=dict(reason='OPERATOR_PBS_ATTEMPT_STOP',resource_released=True,pbs_attempt_exit=proof)
    store.update('local',first,first_row['attempt_id'],'UNKNOWN',detail)
    put(first_dir/'WORKER_STATE.json',dict(state='UNKNOWN',detail=detail))
    # Even after the first request changes to UNKNOWN, its future replay
    # charge occupies the only available extra budget.
    assert release.request_interruptions(path,sessions,update)==[]
    remaining=worker2 if first=='job' else worker
    assert not (remaining/'PBS_ATTEMPT_STOP_REQUEST.json').exists()

@pytest.mark.parametrize('fault',[None,'no_opt_in','no_budget','existing_output','later_output','permanent','missing_marker'])
def test_compile_release_requeues_only_proved_same_run_attempt(tmp_path,monkeypatch,fault):
    f=fixture(tmp_path,monkeypatch,budget=1 if fault=='no_budget' else 'UNLIMITED',compile=True)
    path,sessions,update,root,allocation,part,store,worker,job,owner=f
    original=store.row('job')
    if fault=='existing_output':
        (worker/'compile-output.json').write_text('already has result')
    if fault=='permanent':
        put(worker/'PBS_ATTEMPT_STOP_REQUEST.json',owner)
    requested=release.request_interruptions(path,sessions,update,include_compile=fault!='no_opt_in')
    if fault in ('no_opt_in','no_budget','existing_output','permanent'):
        assert not requested and store.row('job')['state']=='RUNNING'
        return
    assert len(requested)==1
    inventory=ended(f)
    if fault=='later_output':
        (worker/'compile-output.json').write_text('collected result')
    if fault=='missing_marker':
        (worker/release.RELEASE_RETRY).unlink()
    restored=release.reconcile_interruptions(path,sessions,update,inventory)
    if fault:
        assert not restored and store.row('job')['state']=='UNKNOWN'
        return
    assert restored==requested
    row=store.row('job')
    assert row['state']=='QUEUED' and row['attempt_id'] is None
    assert row['request']==original['request'] and row['contract']==original['contract']
    assert store.technical_retry_charges('PREPARATION:compile')==1
    assert store.preparation_reservations()=={'compile':2}
    assert store.events()[-1]['event']=='PREPARATION_RELEASE_REQUEUED'
    assert (worker/'PROCESS_RETURN.json').exists()
    assert not release.reconcile_interruptions(path,sessions,update,inventory)


@pytest.mark.parametrize('compile',[False,True])
@pytest.mark.parametrize('fault',[None,'budget','result','science_stop','wrong_stop'])
def test_user_resume_retires_only_ended_selected_operator_attempt(tmp_path,monkeypatch,compile,fault):
    f=fixture(tmp_path,monkeypatch,budget=1 if fault=='budget' else 'UNLIMITED',compile=compile)
    path,sessions,update,root,allocation,part,store,worker,job,owner=f
    put(allocation/'CONTROL.json',dict(stop=True,release_when_idle=True))
    put(root/'independent-search/STOP_REQUESTED.json',dict(reason='USER_REQUESTED_STOP',sessions=sessions))
    put(worker/'PBS_ATTEMPT_STOP_REQUEST.json',owner)
    inventory=ended(f)
    if fault=='result':
        (worker/('compile-output.json' if compile else 'RESULT.json')).write_text('existing result')
    elif fault=='science_stop':put(worker/'STOP.json',dict(reason='scientific'))
    elif fault=='wrong_stop':
        put(root/'independent-search/STOP_REQUESTED.json',dict(reason='SCIENTIFIC_STOP'))
        with pytest.raises(ValueError,match='scientific STOP'):
            release.reconcile_stopped_attempts(path,sessions,inventory)
        return
    restored=release.reconcile_stopped_attempts(path,sessions,inventory)
    if fault:
        assert not restored and store.row('job')['state']=='UNKNOWN'
    else:
        assert len(restored)==1 and store.row('job')['state']=='QUEUED'
        assert store.technical_retry_charges(store.row('job')['method'])==1
        assert store.events()[-1]['detail']['retry']['reason'].startswith('USER_RESUME_')
        assert not release.reconcile_stopped_attempts(path,sessions,inventory)
    assert (worker/'PROCESS_RETURN.json').exists()
    assert (root/'independent-search/STOP_REQUESTED.json').exists()
