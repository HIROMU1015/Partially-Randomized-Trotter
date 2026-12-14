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

def fixture(tmp_path,monkeypatch,budget='UNLIMITED',compile=False,preparation=None,outputs=None,starting=False):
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
        executor=dict(distributed=dict(preparation=dict(budgets=dict(compile=budget,signal=budget,audit=budget))))))
    (part/'OWNER.lock').touch()
    store=JobStore(part/'distributed/QUEUE.sqlite3')
    stage,provider=preparation or (('compile','HCHAIN_SCOPED') if compile else (None,None))
    method='PREPARATION:'+stage if stage else 'PR_DF'
    request=(dict(request_id='job',method='HCHAIN' if provider=='HCHAIN_SCOPED' else 'FULL_PF',route=dict(kind='preparation'),
                  preparation=dict(provider=provider,stage=stage,artificial=True,
                                   outputs=outputs or ['compile-output.json']))
             if stage else dict(request_id='job',method='PR_DF',route=dict(kind='artificial')))
    assert store.reserve(method,'job',request,budget,True)
    row,=store.claim('local',1)
    state = 'STARTING' if starting else 'RUNNING'
    store.update('local','job',row['attempt_id'],state)
    row=store.row('job')
    worker,job,_=(release.preparation_interruption_paths(part,row) if stage else release.locations(part,row))
    owner=dict({k:row[k] for k in release.attempt_control.IDENTITY},
               token=token,allocation_dir=str(allocation),pbs_job_id='1.fixture',
               supervisor_pid=123,clock_id='fixture')
    put(worker/'PBS_ATTEMPT_OWNER.json',owner)
    put(worker/'ASSIGNMENT.json',dict({k:row[k] for k in release.attempt_control.IDENTITY},request=request,method=method))
    put(worker/'SUPERVISOR_STARTED.json',dict(pid=123))
    put(worker/'WORKER_STATE.json',dict(state=state,detail={}))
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

@pytest.mark.parametrize('fault', [None, 'scientific_start', 'running_event', 'attempt_stop', 'saved_result'])
def test_release_drain_requeues_only_unstarted_q3_without_charge(tmp_path,monkeypatch,fault):
    f = fixture(tmp_path,monkeypatch,budget=1,starting=fault != 'running_event')
    path,sessions,update,root,allocation,part,store,worker,job,owner = f
    inventory = ended(f)
    put(worker/'PBS_ATTEMPT_INTERRUPTED.json',dict(owner,action='BEFORE_ADAPTER_LAUNCH',
        reason='RUN_STOP_REQUESTED',stopped_epoch=1))
    (worker/'PROCESS_RETURN.json').unlink()
    if fault == 'scientific_start':
        put(worker/'SCIENTIFIC_STARTING.json',dict(epoch=1))
    if fault == 'attempt_stop':
        put(worker/'PBS_ATTEMPT_STOP_REQUEST.json',owner)
    if fault == 'saved_result':
        put(job/'OUTCOME.json',dict(status='MODEL_BOUND_MEETS_ADOPTED_THRESHOLD'))

    restored = release.reconcile_interruptions(path,sessions,update,inventory)
    assert bool(restored) == (fault is None)
    row = store.row('job')
    assert store.technical_retry_charges('PR_DF') == 0
    if fault is None:
        assert row['state'] == 'QUEUED' and row['attempt_id'] is None
        assert store.events()[-1]['detail']['retry']['scientific_execution_started'] is False
        assert release.read(worker/'PBS_ATTEMPT_INTERRUPTED.json')['action'] == 'BEFORE_ADAPTER_LAUNCH'
        assert not release.reconcile_interruptions(path,sessions,update,inventory)
    else:
        assert row['state'] == 'UNKNOWN' and row['attempt_id'] == owner['attempt_id']


@pytest.mark.parametrize('fault', [None, 'scientific_start', 'running_event', 'attempt_stop', 'saved_result',
                                   'release_control'])
def test_user_stop_requeues_only_unstarted_q3_without_charge(tmp_path,monkeypatch,fault):
    f = fixture(tmp_path,monkeypatch,budget=1,starting=fault != 'running_event')
    path,sessions,update,root,allocation,part,store,worker,job,owner = f
    put(allocation/'CONTROL.json',dict(stop=True,release_when_idle=True))
    inventory = ended(f)
    put(worker/'PBS_ATTEMPT_INTERRUPTED.json',dict(owner,action='BEFORE_ADAPTER_LAUNCH',
        reason='RUN_STOP_REQUESTED',stopped_epoch=1))
    (worker/'PROCESS_RETURN.json').unlink()
    if fault == 'scientific_start':
        put(worker/'SCIENTIFIC_STARTING.json',dict(epoch=1))
    if fault == 'attempt_stop':
        put(worker/'PBS_ATTEMPT_STOP_REQUEST.json',owner)
    if fault == 'saved_result':
        put(job/'OUTCOME.json',dict(status='MODEL_BOUND_MEETS_ADOPTED_THRESHOLD'))
    if fault == 'release_control':
        put(allocation/'CONTROL.json',dict(stop=True,transport_release_update=update))
        with pytest.raises(ValueError,match='user-stopped'):
            release.reconcile_stopped_attempts(path,sessions,inventory)
        return

    restored = release.reconcile_stopped_attempts(path,sessions,inventory)
    assert bool(restored) == (fault is None)
    row = store.row('job')
    assert store.technical_retry_charges('PR_DF') == 0
    if fault is None:
        assert row['state'] == 'QUEUED' and row['attempt_id'] is None
        retry = store.events()[-1]['detail']['retry']
        assert retry['reason'] == 'USER_RESUME_STOP_BEFORE_Q3_LAUNCH'
        assert retry['scientific_execution_started'] is False
        assert release.read(worker/'PBS_ATTEMPT_INTERRUPTED.json')['action'] == 'BEFORE_ADAPTER_LAUNCH'
        assert not release.reconcile_stopped_attempts(path,sessions,inventory)
    else:
        assert row['state'] == 'UNKNOWN' and row['attempt_id'] == owner['attempt_id']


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



@pytest.mark.parametrize('fault', [None, 'no_outcome', 'unknown_outcome', 'collected', 'transferred', 'job_stop'])
def test_release_recomputes_a_q3_signalled_just_after_its_verdict(tmp_path,monkeypatch,fault):
    # 2026-12-10 H8: a PR_DF wrote OUTCOME and HCHAIN_RESULT, then the 30 s
    # release grace signalled it before exit. The exact verdict is retained
    # in the old attempt; the job is recomputed rather than holding the RUN.
    f=fixture(tmp_path,monkeypatch)
    path,sessions,update,root,allocation,part,store,worker,job,owner=f
    assert len(release.request_interruptions(path,sessions,update))==1
    inventory=ended(f)
    put(worker/'HCHAIN_RESULT.json.gz',dict(result=True))
    status='UNKNOWN' if fault=='unknown_outcome' else 'MODEL_BOUND_EXCEEDS_ADOPTED_THRESHOLD'
    if fault!='no_outcome':
        put(worker/'OUTCOME.json',dict(status=status,MSE_upper=10**5000))
    if fault=='collected':
        put(worker/'COLLECTED_OUTCOME.json',dict(status=status))
    if fault=='transferred':
        transfer=part/'distributed/transfers'/owner['job_id']/owner['attempt_id']
        put(transfer/'OUTCOME.json',dict(status=status))
    if fault=='job_stop':
        put(job/'STOP.json',dict(reason='SCIENTIFIC_STOP'))
    restored=release.reconcile_interruptions(path,sessions,update,inventory)
    assert bool(restored)==(fault is None)
    if fault is None:
        assert store.row('job')['state']=='QUEUED' and store.technical_retry_charges('PR_DF')==1
        retry=store.events()[-1]['detail']['retry']
        assert retry['signalled_after_verdict']==dict(status=status,attempt_dir=str(worker))
        # The old attempt and its verdict are kept.
        assert (worker/'OUTCOME.json').is_file() and (worker/'HCHAIN_RESULT.json.gz').is_file()
    else:
        assert store.row('job')['state']=='UNKNOWN' and store.technical_retry_charges('PR_DF')==0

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
@pytest.mark.parametrize('stage',['compile','audit'])
def test_price_release_requeues_only_proved_same_run_attempt(tmp_path,monkeypatch,fault,stage):
    f=fixture(tmp_path,monkeypatch,budget=1 if fault=='no_budget' else 'UNLIMITED',preparation=(stage,'HCHAIN_SCOPED'))
    path,sessions,update,root,allocation,part,store,worker,job,owner=f
    original=store.row('job')
    if fault=='existing_output':
        (worker/'compile-output.json').write_text('already has result')
    if fault=='permanent':
        put(worker/'PBS_ATTEMPT_STOP_REQUEST.json',owner)
    requested=release.request_interruptions(path,sessions,update,include_compile=stage=='compile' and fault!='no_opt_in',
                                            include_audit=stage=='audit' and fault!='no_opt_in')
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
    assert store.technical_retry_charges('PREPARATION:'+stage)==1
    assert store.preparation_reservations()=={stage:2}
    assert store.events()[-1]['event']=='PREPARATION_RELEASE_REQUEUED'
    assert (worker/'PROCESS_RETURN.json').exists()
    assert not release.reconcile_interruptions(path,sessions,update,inventory)


@pytest.mark.parametrize('fault',[None,'no_lock','wrong_peer','collector_exited','no_budget','saved_leaf','late_leaf','missing_marker'])
def test_release_signal_requires_verified_owner_and_replays_exact_request(tmp_path,monkeypatch,fault):
    import fcntl

    f=fixture(tmp_path,monkeypatch,budget=1 if fault=='no_budget' else 'UNLIMITED',
              preparation=('signal','HCHAIN_SCOPED'))
    path,sessions,update,root,allocation,part,store,worker,job,owner=f
    original=store.row('job')
    put(allocation/'STATE.json',dict(state='EXITED' if fault=='collector_exited' else 'DRAINING',
                       independent_active=fault!='collector_exited',job_id=owner['pbs_job_id'],clock_id=owner['clock_id']))
    monkeypatch.setattr(local_release,'live_supervisor',lambda *_:False)
    monkeypatch.setattr(release,'active_signal_peers',lambda *_:{
        owner['token']:(owner['pbs_job_id'],'wrong' if fault=='wrong_peer' else owner['clock_id'])})
    if fault=='saved_leaf':
        put(worker/'compile-output.json',dict(result=True))
    with (worker/'WORKER_PROCESS.lock').open('rb') as lock:
        if fault!='no_lock':
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not release.request_interruptions(path,sessions,update)
        preview=release.request_interruptions(path,sessions,update,include_q3=False,include_signal=True,preview=True)
        assert not (worker/release.attempt_control.REQUEST).exists()
        requested=release.request_interruptions(path,sessions,update,include_q3=False,include_signal=True)
        assert requested==preview
    if fault in ('no_lock','wrong_peer','collector_exited','no_budget','saved_leaf'):
        assert not requested and store.row('job')['state']=='RUNNING'
        return
    assert len(requested)==1
    inventory=ended(f)
    if fault=='late_leaf':
        put(worker/'compile-output.json',dict(result=True))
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
    assert store.technical_retry_charges('PREPARATION:signal')==1
    assert (worker/'PROCESS_RETURN.json').is_file()
    assert not release.reconcile_interruptions(path,sessions,update,inventory)


@pytest.mark.parametrize('fault',[None,'complete','missing_lock','later_outcome','missing_exit'])
def test_explicit_release_of_detached_incomplete_signal_preserves_leaves(tmp_path,monkeypatch,fault):
    import fcntl
    from contextlib import nullcontext

    f=fixture(tmp_path,monkeypatch,preparation=('signal','HCHAIN_SCOPED'),
              outputs=['saved.json','remaining.json'])
    path,sessions,update,root,allocation,part,store,worker,job,owner=f
    monkeypatch.delenv('PBS_JOBID',raising=False)
    monkeypatch.setattr(local_release,'live_supervisor',lambda *_:False)
    monkeypatch.setattr(release.time,'sleep',lambda _:None)
    put(allocation/'STATE.json',dict(state='EXITED',exit_reason='CONTROLLER_STOP_DRAIN',
                                    job_id=owner['pbs_job_id'],clock_id=owner['clock_id']))
    put(allocation/'ALLOCATION.json',dict(job_id=owner['pbs_job_id']))
    put(allocation/'SESSION_START.json',dict(job_id=owner['pbs_job_id'],epoch=10))
    put(worker/'WORKER_PROFILE.json',dict(pbs=dict(allocation_dir=str(allocation))))
    put(worker/'saved.json',dict(saved_leaf=True))
    if fault=='complete':
        put(worker/'remaining.json',dict(saved_leaf=True))
    with ((worker/'WORKER_PROCESS.lock').open('rb') if fault!='missing_lock' else nullcontext()) as lock:
        if lock is not None:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not release.request_interruptions(path,sessions,update,include_q3=False,include_signal=True)
        requested=release.request_interruptions(path,sessions,update,include_q3=False,include_signal=True,
                                                preserve_signal_leaves=True)
    if fault in ('complete','missing_lock'):
        assert not requested
        assert not (worker/release.attempt_control.REQUEST).exists()
        return
    assert len(requested)==1
    put(worker/'PBS_ATTEMPT_INTERRUPTED.json',dict(owner,action='SIGNAL_ADAPTER_GROUP'))
    put(worker/'PROCESS_RETURN.json',dict(returncode=None,signal=15,automatic_retry=False))
    put(worker/'WORKER_STATE.json',dict(state='UNKNOWN',detail=dict(reason='OPERATOR_PBS_ATTEMPT_STOP')))
    if fault=='later_outcome':
        put(worker/'OUTCOME.json',dict(status='PREPARATION_COMPLETE'))
    if fault!='missing_exit':
        put(allocation/'SESSION_END.json',dict(reason='WORKER_EXIT',returncode=0,epoch=20))
    inventory=dict(status='HOLD',namespace=root.name,plan_sha256=path.stem,
        sessions={h:dict(session=t,session_start=release.read(allocation/'SESSION_START.json'),
                         session_end=release.optional(allocation/'SESSION_END.json')) for h,t in sessions.items()},
        packages={part.name:dict(unresolved=[dict(requested[0],method='PREPARATION:signal',state='RUNNING')])})
    if fault=='missing_exit':
        with pytest.raises(ValueError,match='still has a live session'):
            release.reconcile_interruptions(path,sessions,update,inventory)
        return
    restored=release.reconcile_interruptions(path,sessions,update,inventory)
    if fault=='later_outcome':
        assert not restored and store.row('job')['state']=='RUNNING'
        return
    assert restored==requested and store.row('job')['state']=='QUEUED'
    assert store.technical_retry_charges('PREPARATION:signal')==1
    assert release.read(worker/'saved.json')==dict(saved_leaf=True)


@pytest.mark.parametrize('fault',[None,'later_outcome','not_released','missing_exit'])
@pytest.mark.parametrize('stage',['compile','audit'])
def test_price_released_after_its_keeper_ended_is_recorded_and_requeued(tmp_path,monkeypatch,fault,stage):
    """H6 2026-12-12: the keeper ended right after the compile stop; the row stayed RUNNING."""
    f=fixture(tmp_path,monkeypatch,preparation=(stage,'HCHAIN_SCOPED'))
    path,sessions,update,root,allocation,part,store,worker,job,owner=f
    original=store.row('job')
    monkeypatch.delenv('PBS_JOBID',raising=False)
    put(allocation/'STATE.json',dict(state='EXITED',exit_reason='CONTROLLER_STOP_DRAIN',
                                    job_id=owner['pbs_job_id'],clock_id=owner['clock_id']))
    put(allocation/'ALLOCATION.json',dict(job_id=owner['pbs_job_id']))
    put(allocation/'SESSION_START.json',dict(job_id=owner['pbs_job_id'],epoch=10))
    put(worker/'WORKER_PROFILE.json',dict(pbs=dict(allocation_dir=str(allocation))))
    requested=release.request_interruptions(path,sessions,update,include_compile=stage=='compile',include_audit=stage=='audit')
    assert len(requested)==1
    monkeypatch.setattr(local_release,'live_supervisor',lambda *_:False)
    put(worker/'PBS_ATTEMPT_INTERRUPTED.json',dict(owner,action='SIGNAL_ADAPTER_GROUP'))
    put(worker/'PROCESS_RETURN.json',dict(returncode=None,signal=15,automatic_retry=False))
    put(worker/'WORKER_STATE.json',dict(state='UNKNOWN',detail=dict(reason='OPERATOR_PBS_ATTEMPT_STOP')))
    if fault=='later_outcome':
        put(worker/'OUTCOME.json',dict(status='PREPARATION_COMPLETE'))
    if fault=='not_released':
        (worker/release.RELEASE_RETRY).unlink()
    if fault!='missing_exit':
        put(allocation/'SESSION_END.json',dict(reason='WORKER_EXIT',returncode=0,epoch=20))
    assert store.row('job')['state']=='RUNNING'
    inventory=dict(status='HOLD',namespace=root.name,plan_sha256=path.stem,
        sessions={h:dict(session=t,session_start=release.read(allocation/'SESSION_START.json'),
                         session_end=release.optional(allocation/'SESSION_END.json')) for h,t in sessions.items()},
        packages={part.name:dict(unresolved=[dict(requested[0],method='PREPARATION:'+stage,state='RUNNING')])})
    if fault=='missing_exit':
        with pytest.raises(ValueError,match='still has a live session'):
            release.reconcile_interruptions(path,sessions,update,inventory)
        return
    restored=release.reconcile_interruptions(path,sessions,update,inventory)
    if fault:
        assert not restored and store.row('job')['state']=='RUNNING'
        return
    assert restored==requested
    row=store.row('job')
    assert row['state']=='QUEUED' and row['attempt_id'] is None
    assert row['request']==original['request'] and row['contract']==original['contract']
    assert store.technical_retry_charges('PREPARATION:'+stage)==1
    assert release.read(worker/'WORKER_STATE.json')['state']=='UNKNOWN'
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


@pytest.mark.parametrize('compile',[False,True])
@pytest.mark.parametrize('successor',['new_update','user_resume','older_session'])
def test_original_release_marker_survives_reissued_update_or_stopped_resume(tmp_path,monkeypatch,compile,successor):
    f=fixture(tmp_path,monkeypatch,compile=compile)
    path,sessions,update,root,allocation,part,store,worker,job,owner=f
    assert release.request_interruptions(path,sessions,update,include_compile=compile)
    inventory=ended(f)
    revised=dict(update,worker_source='c'*40,worker_root='/release/later')
    if successor=='user_resume':
        put(allocation/'CONTROL.json',dict(stop=True,release_when_idle=True))
        put(root/'independent-search/STOP_REQUESTED.json',dict(reason='USER_REQUESTED_STOP',sessions=sessions))
        restored=release.reconcile_stopped_attempts(path,sessions,inventory)
    else:
        if successor=='older_session':
            token='d'*32
            sessions={'pbs':token}
            newer=root/'allocations'/token
            put(newer/'SESSION_START.json',dict(job_id='2.fixture'))
            put(newer/'SESSION_END.json',dict(reason='WORKER_EXIT',returncode=0))
            inventory['sessions']={'pbs':dict(session=token,session_start=release.read(newer/'SESSION_START.json'),
                session_end=release.read(newer/'SESSION_END.json'))}
            allocation=newer
        put(allocation/'CONTROL.json',dict(stop=True,transport_release_update=revised))
        restored=release.reconcile_interruptions(path,sessions,revised,inventory)
    assert len(restored)==1 and store.row('job')['state']=='QUEUED'
    assert store.technical_retry_charges(store.row('job')['method'])==1
    assert store.events()[-1]['detail']['retry']['release_update']==update


@pytest.mark.parametrize('stage,provider',[('compile','HCHAIN_SCOPED'),('signal','HCHAIN_SCOPED'),
    ('audit','HCHAIN_SCOPED'),('signal','PF_SIGNALS')])
@pytest.mark.parametrize('fault',[None,'output','stop','budget','unproved'])
def test_ended_technical_preparation_retries_in_same_run(tmp_path,monkeypatch,stage,provider,fault):
    f=fixture(tmp_path,monkeypatch,budget=1 if fault=='budget' else 'UNLIMITED',preparation=(stage,provider))
    path,sessions,update,root,allocation,part,store,worker,job,owner=f
    inventory=ended(f)
    (worker/'PBS_ATTEMPT_INTERRUPTED.json').unlink()
    put(worker/'PROCESS_RETURN.json',dict(returncode=None,signal=9,automatic_retry=False))
    proof=dict(owner,session_ended=True,operator_stop=False)
    detail=dict(reason='WORKER_ABNORMAL_SIGNAL_9',resource_released=True,pbs_attempt_exit=proof,automatic_retry=False)
    put(worker/'WORKER_STATE.json',dict(state='UNKNOWN',detail=detail))
    store.update('local','job',owner['attempt_id'],'UNKNOWN',detail)
    record=inventory['packages'][part.name]
    if provider=='HCHAIN_SCOPED':
        # A technical preparation hold had been omitted from unresolved
        # inventory for consumption by a different RUN.
        record['technical_preparation_holds']=record['unresolved']
        record['unresolved']=[]
        inventory['status']='PASS'
    assert release.reconciliation_needed(inventory)
    if fault=='output': (worker/'compile-output.json').write_text('existing')
    if fault=='stop': put(job/'STOP.json',dict(reason='SCIENTIFIC_STOP'))
    if fault=='unproved': (worker/'SUPERVISOR_STARTED.json').unlink()
    restored=release.reconcile_interruptions(path,sessions,update,inventory)
    if fault:
        assert not restored and store.row('job')['state']=='UNKNOWN'
        return
    assert len(restored)==1 and store.row('job')['state']=='QUEUED'
    assert store.technical_retry_charges('PREPARATION:'+stage)==1
    assert store.events()[-1]['detail']['reason']=='PBS_SAME_RUN_PREPARATION_INTERRUPTED'
    assert not release.reconcile_interruptions(path,sessions,update,inventory)



@pytest.mark.parametrize('end,accepted',[(dict(reason='WORKER_ERROR',returncode=1),True),
    (dict(reason='WORKER_ERROR',returncode=0),False),(dict(reason='SIGNALLED',returncode=1),False)])
def test_release_reconciles_beside_a_peer_session_ended_by_worker_error(tmp_path,monkeypatch,end,accepted):
    """2026-12-10 H8: one session worker exited on an NFS stale handle.

    The drained session's release-stopped Q3 is requeued as before. The
    crashed peer received no drain STOP and has only its exact end proof.
    """
    f=fixture(tmp_path,monkeypatch)
    path,sessions,update,root,allocation,part,store,worker,job,owner=f
    assert len(release.request_interruptions(path,sessions,update))==1
    inventory=ended(f)
    plan=release.read(path)
    plan['round']['executor']['distributed']['pbs']['workers'].append(dict(host_id='peer'))
    path.unlink()
    path=root/'offline-plans'/(hashlib.sha256(encode(plan)).hexdigest()+'.json')
    put(path,plan)
    peer='c'*32
    put(root/'allocations'/peer/'CONTROL.json',dict(controller_release_update=dict(update,keep_running_attempts=True)))
    put(root/'allocations'/peer/'SESSION_START.json',dict(job_id='2.fixture'))
    put(root/'allocations'/peer/'SESSION_END.json',end)
    sessions=dict(sessions,peer=peer)
    inventory=dict(inventory,plan_sha256=path.stem,sessions=dict(inventory['sessions'],peer=dict(
        session=peer,session_start=dict(job_id='2.fixture'),session_end=end)))
    if not accepted:
        with pytest.raises(ValueError,match='explicit current version drain'):
            release.reconcile_interruptions(path,sessions,update,inventory)
        assert store.row('job')['state']=='UNKNOWN'
        return
    restored=release.reconcile_interruptions(path,sessions,update,inventory)
    assert len(restored)==1 and store.row('job')['state']=='QUEUED'
    put(root/'allocations'/peer/'CONTROL.json',dict(stop=True))
    with pytest.raises(ValueError,match='explicit current version drain'):
        release.reconcile_interruptions(path,sessions,update,inventory)

def timed(f,*,before,waited,kind='q3:A',slot=None):
    """Same-node drain and attempt evidence, in epoch seconds of this clock."""
    from trottertracks.rpe_q3_timing import stamp
    path,sessions,update,root,allocation,part,store,worker,job,owner=f
    clock=stamp()
    requested=clock['epoch']-waited
    put(part/'STOP_REQUESTED.json',dict(reason='PBS_BLOCK_HANDOFF',requested_epoch=requested,clock_id=clock['clock_id']))
    put(part/'worker/SLOT_STATE.json',dict(decision_clock=dict(clock_id=clock['clock_id']),**(slot or {})))
    put(worker/'SCIENTIFIC_STARTING.json',dict(epoch=requested-before,automatic_retry=False))
    put(worker/'OWNED_RESOURCES.json',dict(resource_class=kind))
    return clock

def log_rows(part):
    import json
    return [json.loads(line) for line in (part/local_release.RELEASE_LOG).read_text().splitlines()]

@pytest.mark.parametrize('compile',[False,True])
def test_release_keeps_isolated_unmeasured_trial_only_while_bounded(tmp_path,monkeypatch,compile):
    f=fixture(tmp_path,monkeypatch,compile=compile)
    path,sessions,update,root,allocation,part,store,worker,job,owner=f
    timed(f,before=2700,waited=20,slot=dict(isolated_resource_class='q3:A'))
    assert release.request_interruptions(path,sessions,update,include_compile=compile)==[]
    assert not (worker/'PBS_ATTEMPT_STOP_REQUEST.json').exists()
    first,=log_rows(part)
    assert first['interrupted_count']==0 and first['kept_count']==1 and first['handed_over_count']==0
    assert first['kept'][0]['reason']=='ISOLATED_UNMEASURED_CLASS'
    # An unchanged kept set is not logged again.
    assert release.request_interruptions(path,sessions,update,include_compile=compile)==[]
    assert len(log_rows(part))==1
    # Never wait longer than the rollout's drain window (nor than the
    # attempt had run before the drain).
    timed(f,before=2700,waited=local_release.RELEASE_PROTECTION_LIMIT_SECONDS,
          slot=dict(isolated_resource_class='q3:A'))
    requested=release.request_interruptions(path,sessions,update,include_compile=compile)
    assert len(requested)==1
    assert release.read(worker/'PBS_ATTEMPT_STOP_REQUEST.json')==owner
    last=log_rows(part)[-1]
    assert last['interrupted_count']==1 and last['kept_count']==0
    assert last['interrupted_elapsed_seconds']>=2700+local_release.RELEASE_PROTECTION_LIMIT_SECONDS

@pytest.mark.parametrize('case',['half','short','beyond_window','measured_isolated','other_clock','no_class'])
def test_release_keeps_measured_attempt_past_half_of_class_wall(tmp_path,monkeypatch,case):
    f=fixture(tmp_path,monkeypatch)
    path,sessions,update,root,allocation,part,store,worker,job,owner=f
    peaks={'q3:A':dict(peak_rss_bytes=1,max_wall_seconds=3000)}
    # 'beyond_window' ran over half of the class maximum but cannot end
    # within the drain window, so waiting would only add to the loss.
    before=dict(short=1000,beyond_window=1600).get(case,2600)
    clock=timed(f,before=before,waited=20,slot=dict(task_resource_peaks=peaks,
        isolated_resource_class='q3:A' if case=='measured_isolated' else None))
    if case=='other_clock':
        put(part/'STOP_REQUESTED.json',dict(reason='PBS_BLOCK_HANDOFF',requested_epoch=clock['epoch']-20,clock_id='other'))
    if case=='no_class':
        (worker/'OWNED_RESOURCES.json').unlink()
    requested=release.request_interruptions(path,sessions,update)
    kept=case in ('half','measured_isolated')
    assert len(requested)==(0 if kept else 1)
    assert (worker/'PBS_ATTEMPT_STOP_REQUEST.json').exists()!=kept
    if kept:
        value,=log_rows(part)[-1]['kept']
        assert value['reason']=='MEASURED_WALL_HALF_ELAPSED'
        assert 350<=value['remaining_bound_seconds']<=400

@pytest.mark.parametrize('others,kept',[(1,True),(8,False)])
def test_release_keeps_long_attempt_only_if_discarded_work_exceeds_idle_wait(tmp_path,monkeypatch,others,kept):
    f=fixture(tmp_path,monkeypatch)
    path,sessions,update,root,allocation,part,store,worker,job,owner=f
    peaks={'q3:A':dict(peak_rss_bytes=1,max_wall_seconds=3000),'q3:B':dict(peak_rss_bytes=1,max_wall_seconds=3000)}
    clock=timed(f,before=2600,waited=20,slot=dict(task_resource_peaks=peaks))
    extra=[]
    for index in range(others):
        name='short%d'%index
        request=dict(request_id=name,method='PR_DF',route=dict(kind='artificial'))
        assert store.reserve('PR_DF',name,request,'UNLIMITED',True)
        row,=store.claim('local',1)
        store.update('local',name,row['attempt_id'],'RUNNING')
        row=store.row(name)
        other,other_job,_=release.locations(part,row)
        other_owner=dict({k:row[k] for k in release.attempt_control.IDENTITY},token=allocation.name,
            allocation_dir=str(allocation),pbs_job_id='1.fixture',supervisor_pid=500+index,clock_id='fixture')
        put(other/'PBS_ATTEMPT_OWNER.json',other_owner)
        put(other/'ASSIGNMENT.json',dict({k:row[k] for k in release.attempt_control.IDENTITY},request=request))
        put(other/'SUPERVISOR_STARTED.json',dict(pid=500+index))
        put(other/'WORKER_STATE.json',dict(state='RUNNING',detail={}))
        put(other_job/'REQUEST.json',request)
        put(other/'SCIENTIFIC_STARTING.json',dict(epoch=clock['epoch']-120))
        put(other/'OWNED_RESOURCES.json',dict(resource_class='q3:B'))
        extra.append(name)
    requested={r['job_id'] for r in release.request_interruptions(path,sessions,update)}
    # 2620 s already run vs. about 380 s of each freed slot left idle.
    assert requested==(set(extra) if kept else {'job',*extra})
    record=log_rows(part)[-1]
    assert record['interrupted_count']==len(requested) and record['kept_count']==(1 if kept else 0)


@pytest.mark.parametrize('fault', [None, 'live', 'busy', 'pid', 'controller', 'token', 'unreleased', 'result'])
def test_release_after_interrupted_poller_uses_missing_receipt_only_under_lock(tmp_path, monkeypatch, fault):
    import os
    from trottertracks.rpe_q3_timing import stamp
    f = fixture(tmp_path, monkeypatch, starting=True)
    path,sessions,update,root,allocation,part,store,worker,job,owner = f
    update['handoff_completed_q3'] = True
    put(allocation/'CONTROL.json', dict(stop=True, transport_release_update=update))
    put(part/'STOP_REQUESTED.json', dict(reason='PBS_BLOCK_HANDOFF',release_update=dict(source=update['worker_source'])))
    owner.update(clock_id=stamp()['clock_id'], supervisor_pid=99999999)
    put(worker/'PBS_ATTEMPT_OWNER.json', owner)
    put(worker/'SUPERVISOR_STARTED.json', dict(pid=owner['supervisor_pid']))
    inventory = ended(f)
    put(worker/'PBS_ATTEMPT_INTERRUPTED.json', dict(owner,action='BEFORE_ADAPTER_LAUNCH',reason='RUN_STOP_REQUESTED'))
    (worker/'PROCESS_RETURN.json').unlink()
    with store._connection(write=True) as db:
        db.execute("UPDATE jobs SET detail=json_remove(detail,'$.resource_released','$.pbs_attempt_exit')")
    directory = part/'distributed'
    pid = os.getpid() if fault == 'live' else 99999998
    put(directory/'LOCAL_DAEMON.json', dict(pid=pid))
    put(directory/'ENDPOINT.json', dict(pid=45))
    put(directory/'LOCAL_WORKER_EXIT.json', dict(reason='RELEASE_PENDING_Q3_HANDOFF',returncode=-9,
        pid=pid+int(fault=='pid'),controller_pid=45+int(fault=='controller')))
    (part/'FAST_DRIVER.lock').touch()
    lock = part/'worker/WORKER.lock'
    put(lock,dict(allocation='wrong' if fault=='token' else owner['token'],pbs_job_id='1.fixture',clock_id=owner['clock_id']))
    if fault == 'unreleased':
        put(worker/'WORKER_STATE.json',dict(state='UNKNOWN',detail={}))
    if fault == 'result':
        put(worker/'OUTCOME.json',dict(status='MODEL_BOUND_MEETS_ADOPTED_THRESHOLD'))
    with lock.open('rb') as held:
        if fault == 'busy':
            release.fcntl.flock(held,release.fcntl.LOCK_EX)
        if fault in (None, 'result'):
            restored = release.reconcile_interruptions(path,sessions,update,inventory)
            assert bool(restored) == (fault is None)
        else:
            with pytest.raises(BlockingIOError if fault == 'busy' else ValueError):
                release.reconcile_interruptions(path,sessions,update,inventory)
    row = store.row('job')
    assert row['state'] == ('QUEUED' if fault is None else 'UNKNOWN')
    assert row['request_sha256'] == owner['request_sha256']
    if fault is None:
        assert store.events()[-1]['detail']['original']['attempt_id'] == owner['attempt_id']
        assert not release.reconcile_interruptions(path,sessions,update,inventory)
