"""Synthetic terminal failure recovery. No scientific provider is executed."""
import hashlib
import json
from pathlib import Path
import sys
import time
from fractions import Fraction

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
from trottertracks import rpe_method_optimizer as O, rpe_scaled_shots as S
from trottertracks.rpe_q3_store import JobStore
from trottertracks.rpe_q3_recovery import worker_exit, proven_technical_exit, prior_terminal_failure
from trottertracks.rpe_pbs_attempt_control import exit_evidence


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def assignment(tmp_path, *, started=True):
    directory = tmp_path/'jobs'/'FULL_PF'/'job'
    store = JobStore(tmp_path/'distributed/QUEUE.sqlite3')
    request = dict(request_id='job', method='FULL_PF', configuration_id='cid', N_X=[5], N_Y=[7],
                   route=dict(kind='artificial'))
    assert store.reserve('FULL_PF','job',request,3,True)
    row, = store.claim('host',1)
    write(directory/'REQUEST.json',request)
    write(directory/'LAUNCH.json', {k:row[k] for k in ('host_id','attempt_id')})
    if started:
        store.update('host','job',row['attempt_id'],'RUNNING')
        write(directory/'SCIENTIFIC_STARTING.json',{})
    return store, row, directory


def proof(row, *, started=True, reason='TECHNICAL_MEMORY_ERROR'):
    return dict({k:row[k] for k in ('job_id','attempt_id','request_sha256')}, reason=reason,
                session_ended=True, operator_stop=False, scientific_execution_started=started)


def age(store):
    with store._connection(write=True) as db:
        db.execute('UPDATE jobs SET updated_epoch=?',(time.time()-4000,))
        db.execute("UPDATE events SET epoch=? WHERE event='Q3_TECHNICAL_REQUEUED'",(time.time()-4000,))


def test_unknown_ownership_and_budget_and_backoff(tmp_path):
    store,row,directory=assignment(tmp_path)
    original=directory/'LAUNCH.json'
    saved=original.read_bytes()
    bad=dict(proof(row),attempt_id='different')
    store.update('host','job',row['attempt_id'],'UNKNOWN',dict(automatic_retry=False,resource_released=True,technical_q3_exit=bad))
    age(store)
    from trottertracks.rpe_q3_recovery import retry_proof
    # Mismatched exit evidence is not trusted, but UNKNOWN is now retryable.
    decision=retry_proof(store.row('job'),directory)
    assert decision['reason']=='Q3_FAILED_OR_UNCONFIRMED' and decision['session_ended'] is None
    store.update('host','job',row['attempt_id'],'UNKNOWN',dict(automatic_retry=False,resource_released=True,technical_q3_exit=proof(row)))
    assert not store.requeue_technical_q3('job',row['attempt_id'],3,directory)  # cooldown
    age(store)
    assert not store.requeue_technical_q3('job',row['attempt_id'],1,directory)  # old attempt already spent
    assert store.requeue_technical_q3('job',row['attempt_id'],2,directory)
    assert (directory/'attempt-history'/row['attempt_id']/'LAUNCH.json').read_bytes()==saved
    assert (directory/'REQUEST.json').is_file() and not original.exists()
    reopened=JobStore(store.path)
    assert reopened.counts('FULL_PF')==2 and reopened.counts('FULL_PF',started_only=True)==1
    assert not reopened.reserve('FULL_PF','other',dict(artificial=True),2,True)
    new,=reopened.claim('other-host',1)
    assert new['attempt_id'] != row['attempt_id'] and new['request_sha256']==row['request_sha256']
    with pytest.raises(ValueError):
        reopened.update('host','job',row['attempt_id'],'UNKNOWN')
    reopened.complete_hashed('other-host','job',new['attempt_id'],new['request_sha256'],'0'*64,outcome_status=O.PASS)
    assert not reopened.technical_q3_candidates()
    assert reopened.counts('FULL_PF',started_only=True)==2


def test_proven_pre_science_exit_preserves_reservation_and_new_attempt(tmp_path):
    store,row,directory=assignment(tmp_path,started=False)
    store.update('host','job',row['attempt_id'],'UNKNOWN',dict(resource_released=True,technical_q3_exit=proof(row,started=False)))
    age(store)
    assert store.requeue_technical_q3('job',row['attempt_id'],1,directory)
    assert store.counts('FULL_PF')==1 and store.technical_retry_charges('FULL_PF')==0


def test_worker_recovery_reuses_ended_sessions_and_never_infers_oom(tmp_path):
    _,row,directory=assignment(tmp_path)
    receipt=directory/'PROCESS_RETURN.json'
    write(receipt,dict(returncode=None,signal=9,automatic_retry=False))
    assert worker_exit(directory,row,ended=True)['reason']=='WORKER_ABNORMAL_SIGNAL_9'  # not OOM proof
    write(receipt,dict(returncode=1,signal=None,automatic_retry=False))
    for diagnostic,reason in [('MemoryError: allocation failed','TECHNICAL_MEMORY_ERROR'),
                              ('OSError: [Errno 28] No space left on device','TECHNICAL_ERRNO_28'),
                              ('ConnectionResetError: [Errno 104] Connection reset','TECHNICAL_ERRNO_104')]:
        (directory/'WORKER_EXECUTE.log').write_text(diagnostic+'\n')
        assert worker_exit(directory,row,ended=False) is None
        assert worker_exit(directory,row,ended=True)['reason']==reason
    for name in ('STOP.json','HCHAIN_RESULT.json.gz','HCHAIN_RESULT.json.zst','HCHAIN_RESULT.json.hexz',
                 'RESULT.json','COLLECTED_OUTCOME.json'):
        marker=directory/name; marker.touch()
        assert worker_exit(directory,row,ended=True) is None
        marker.unlink()
    receipt.unlink()
    pbs=dict(proof(row),scheduler_allocation_end={'job_state':'F'})
    assert worker_exit(directory,row,ended=True,pbs_proof=pbs)['reason']=='PBS_PHYSICAL_ALLOCATION_ENDED'
    assert worker_exit(directory,row,ended=True,pbs_proof=dict(pbs,operator_stop=True)) is None
    write(directory/'SUPERVISOR_PRELAUNCH_FAILURE.json',dict(reason='ValueError: Existing adapter dry-check failed'))
    assert worker_exit(directory,row,ended=True,pbs_proof=pbs) is None


def test_accepted_unknown_typed_only_and_archived(tmp_path):
    store,row,directory=assignment(tmp_path)
    write(directory/'PROCESS_RETURN.json',dict(returncode=2,signal=None,automatic_retry=False))
    write(directory/'OUTCOME.json',dict(request_id='job',status='UNKNOWN',reason='COUNT_ONLY_SCOPE_EXCEEDED'))
    store.complete_hashed('host','job',row['attempt_id'],row['request_sha256'],'1'*64,outcome_status='UNKNOWN')
    age(store)
    assert not store.requeue_technical_q3('job',row['attempt_id'],3,directory)
    write(directory/'OUTCOME.json',dict(request_id='job',status='UNKNOWN',reason='MemoryError: synthetic'))
    assert store.requeue_technical_q3('job',row['attempt_id'],3,directory)
    assert store.technical_retry_charges('FULL_PF')==1
    assert (directory/'attempt-history'/row['attempt_id']/'OUTCOME.json').is_file()


def test_prior_run_termination_must_still_match(tmp_path):
    store,row,directory=assignment(tmp_path)
    store.update('host','job',row['attempt_id'],'UNKNOWN',dict(resource_released=True,technical_q3_exit=proof(row)))
    write(tmp_path/'LAUNCH.json',dict(invocation_id='first'))
    assert prior_terminal_failure(directory) is None
    write(tmp_path/'EXIT.json',dict(invocation_id='first'))
    assert prior_terminal_failure(directory)['technical_recovery']
    write(tmp_path/'LAUNCH.json',dict(invocation_id='resumed'))
    assert prior_terminal_failure(directory) is None  # predecessor now owns its run again


def test_independent_child_recovers_old_pbs_session_without_transport_profile(tmp_path,monkeypatch):
    _,row,directory=assignment(tmp_path)
    prior=tmp_path/'allocations'/'old'
    current=tmp_path/'allocations'/'new'
    write(prior/'ALLOCATION.json',dict(job_id='1.fixture'))
    write(prior/'ALLOCATION_END.json',dict(token='old',job_id='1.fixture',job_state='F'))
    write(directory/'SUPERVISOR_STARTED.json',dict(pid=42))
    write(directory/'PBS_ATTEMPT_OWNER.json',dict({k:row[k] for k in ('job_id','attempt_id','request_sha256')},
            supervisor_pid=42,allocation_dir=str(prior),token='old',pbs_job_id='1.fixture',clock_id='old'))
    monkeypatch.setenv('RPE_PBS_Q3_ALLOCATION_DIR',str(current))
    monkeypatch.setenv('PBS_JOBID','2.fixture')
    ended=exit_evidence(directory,row,{},lambda _:False)
    assert ended and ended['scheduler_allocation_end']['job_state']=='F'
    assert worker_exit(directory,row,ended=True,pbs_proof=ended)['reason']=='PBS_PHYSICAL_ALLOCATION_ENDED'


@pytest.mark.parametrize("adaptive",[False,True])
def test_verified_legacy_holds_recover_exact_off_grid_vector(tmp_path,adaptive):
    import rpe_hchain_legacy as legacy
    hold=dict(configuration_id='c',method='PR_PAULI',job_id='old',parent_directory='/old',
              N_X=[5],N_Y=[7],reason='PBS_WALLTIME_TERMINATION_WITHOUT_Q3_OUTCOME')
    keep=dict(hold,job_id='other',N_X=[4],N_Y=[4],reason='SCIENTIFIC_STOP')
    plan=dict(owner='fixture',cases=[dict(id='c')])
    manifest=dict(schema='RPE_HCHAIN_LEGACY_V1',owner='fixture',plan_sha256='plan',
                  files={},cases={},jobs=[],records=[],holds=[hold,keep],spent={'PR_PAULI':2})
    write(tmp_path/'LEGACY.json',manifest)
    fixed=dict(legacy=dict(directory=str(tmp_path),sha256=hashlib.sha256((tmp_path/'LEGACY.json').read_bytes()).hexdigest()),plan=dict(sha256='plan'))
    _,verified=legacy.checked(fixed,plan,verify_files=True)
    assert verified['holds'][0]['technical_recovery'] is True and 'technical_recovery' not in verified['holds'][1]
    assert verified['spent']=={'PR_PAULI':2}
    from trottertracks.rpe_q3_recovery import legacy_retryable
    assert legacy_retryable({'reason':'TECHNICAL_MEMORY_ERROR'})
    assert not legacy_retryable({'reason':'SCIENTIFIC_STOP'})
    assert legacy_retryable({'reason':'LAUNCH_STATE_UNCERTAIN_NO_ADAPTER_EXIT_RECEIPT'})
    candidate=dict(configuration_id='c',name='c',method='PR_PAULI',key={},M=0,kappa_value='4',
                   ready=True,needs=[],labels=[],prices=[1,1])
    calls=[]
    class Backend:
        def answer(self,row):
            calls.append(tuple(row['vector']))
            return dict(status=O.PASS,MSE_lower=0,MSE_upper=0,calls=1,source='ARTIFICIAL')
    policy=dict(M=[0],grid=dict(min_k=-2,max_k=-1,divisor=2),compare_paper=False,adaptive_boundaries=adaptive)
    result=S.run('PR_PAULI',[candidate],{},Backend(),dict(scaled_shots=policy),Fraction(S.EPSILON)**2,None,held=verified['holds'])
    assert (5,7) in calls and (4,4) not in calls
    assert any(r['N_X']==[5] and r['N_Y']==[7] and r['status']==O.PASS for r in result['by_configuration'][0]['allocations'])


def test_terminal_independent_coverage_distinguishes_owned_from_ended(tmp_path):
    from trottertracks.rpe_q3_recovery import coverage_holds, unsettled_coverage
    store,row,directory=assignment(tmp_path)
    store.update('host','job',row['attempt_id'],'UNKNOWN',{})
    with store._connection() as db:
        assert list(coverage_holds(tmp_path,db)) == []
    store.update('host','job',row['attempt_id'],'UNKNOWN',dict(resource_released=True,technical_q3_exit=proof(row)))
    with store._connection() as db:
        holds=list(coverage_holds(tmp_path,db))
    assert len(holds)==1 and holds[0]['N_X']==[5] and holds[0]['N_Y']==[7]
    coverage=dict(counts={'FULL_PF':{'UNKNOWN':1}},technical_q3_holds=holds,termination=None)
    assert unsettled_coverage(coverage)
    coverage['termination']={'reason':'Q3_BUDGET_EXHAUSTED'}
    assert not unsettled_coverage(coverage)
    coverage['counts']['FULL_PF']['RUNNING']=1
    assert unsettled_coverage(coverage)
    coverage['counts']['FULL_PF']['RUNNING']=0
    holds[0]['reason']='SCIENTIFIC_STOP'
    assert unsettled_coverage(coverage)


def test_collect_only_retries_after_technical_failure(tmp_path):
    import os
    from trottertracks.rpe_q3_recovery import prepare_collection_retry
    _,row,directory=assignment(tmp_path)
    write(directory/'PROCESS_RETURN.json',dict(returncode=0,signal=None,automatic_retry=False))
    write(directory/'WORKER_COLLECT_RETURN.json',dict(returncode=3,signal=None,automatic_retry=False))
    write(directory/'HCHAIN_RESULT.json',dict(artificial=True))
    log=directory/'WORKER_COLLECT.log';log.write_text('OSError: [Errno 28] No space left on device\n')
    marker=directory/'WORKER_COLLECT_RETURN.json'
    os.utime(marker,(time.time()-60,time.time()-60))
    assert not prepare_collection_retry(directory,ended=False)
    assert prepare_collection_retry(directory,ended=True)
    assert not marker.exists() and (directory/'HCHAIN_RESULT.json').is_file() and (directory/'PROCESS_RETURN.json').is_file()
    assert len(list((directory/'collection-history').glob('*/WORKER_COLLECT_RETURN.json')))==1
    assert worker_exit(directory,row,ended=True) is None


def test_collect_retry_cooldown_uses_filesystem_not_node_clock(tmp_path,monkeypatch):
    from trottertracks.rpe_q3_recovery import prepare_collection_retry
    from trottertracks import rpe_worker_storage as storage
    _,row,directory=assignment(tmp_path)
    write(directory/'PROCESS_RETURN.json',dict(returncode=0,signal=None,automatic_retry=False))
    marker=directory/'WORKER_COLLECT_RETURN.json'
    write(marker,dict(returncode=3,signal=None,automatic_retry=False))
    write(directory/'HCHAIN_RESULT.json',dict(artificial=True))
    (directory/'WORKER_COLLECT.log').write_text('OSError: [Errno 28] No space left on device\n')
    st=marker.stat()
    monkeypatch.setattr(time,'time',lambda:st.st_mtime+3600)
    monkeypatch.setattr(storage,'filesystem_clock',lambda _: (st.st_dev,st.st_mtime_ns+10*10**9))
    assert not prepare_collection_retry(directory,ended=True) and marker.exists()
    monkeypatch.setattr(storage,'filesystem_clock',lambda _:None)
    assert not prepare_collection_retry(directory,ended=True) and marker.exists()
    monkeypatch.setattr(time,'time',lambda:st.st_mtime-3600)
    monkeypatch.setattr(storage,'filesystem_clock',lambda _: (st.st_dev,st.st_mtime_ns+60*10**9))
    assert prepare_collection_retry(directory,ended=True) and not marker.exists()


def test_priority_selector_continues_independent_point_during_recovery():
    from trottertracks.rpe_priority_search import run_priority
    candidates=[dict(method='PR_PAULI',family='PR',configuration_id=cid,name=cid,ready=True,
                     key=dict(L_D=i+1,formula='S2',delta_over_h='1'),prices=[i+1]*26,caps=[4]*13)
                for i,cid in enumerate(('retry','sibling'))]
    asked=[]
    class Backend:
        def answer(self,row):
            cid=row['configuration_id'];asked.append(cid)
            if asked==['retry']:
                return dict(status='DISPATCH_PENDING',reason='Q3_TECHNICAL_RECOVERY_PENDING',job_id='retry',calls=1)
            return dict(status=O.PASS,MSE_upper=Fraction(1,2),source='ARTIFICIAL',calls=1)
    report=run_priority('PR_PAULI',candidates,{},Backend(),
        dict(seed_rules=[],decrement_steps=[1],large_step_headroom='1/2',max_steps_per_method=2,
             explore_every=1,kappa_neighbourhood=True),Fraction(1),lambda *args:None,None,
        recovery_pending=lambda _: 'sibling' not in asked,await_recovery=lambda _: True)
    assert asked[:3]==['retry','sibling','retry']
    assert report['new_calls']==3


def test_gateway_terminal_harvest_supplies_exact_q3_end_proof(tmp_path):
    import rpe_pbs_gateway as gateway
    store,row,directory=assignment(tmp_path)
    allocation=tmp_path/'allocations'/'token'
    worker=tmp_path/'work'
    attempt=worker/row['job_id']/row['attempt_id'];attempt.mkdir(parents=True)
    write(allocation/'SPEC.json',dict(profile=dict(host_id='host')))
    write(allocation/'PROFILE.json',dict(work_dir=str(worker)))
    write(allocation/'ALLOCATION.json',dict(job_id='3.fixture'))
    write(allocation/'ALLOCATION_END.json',dict(token='token',job_id='3.fixture',job_state='F'))
    write(attempt/'ASSIGNMENT.json',row)
    write(attempt/'WORKER_STATE.json',dict(state='RUNNING',detail={}))
    write(attempt/'SUPERVISOR_STARTED.json',dict(pid=6))
    write(attempt/'SCIENTIFIC_STARTING.json',{})
    write(attempt/'PBS_ATTEMPT_OWNER.json',dict({k:row[k] for k in ('job_id','attempt_id','request_sha256')},
          supervisor_pid=6,allocation_dir=str(allocation),token='token',pbs_job_id='3.fixture'))
    data=gateway.harvest(allocation,owners=[{k:row[k] for k in ('job_id','attempt_id')}])
    failure,=data['incomplete']
    assert failure['state']['detail']['technical_q3_exit']['reason']=='PBS_PHYSICAL_ALLOCATION_ENDED'
    (attempt/'HCHAIN_RESULT.json.gz').touch()
    failure,=gateway.harvest(allocation,owners=[{k:row[k] for k in ('job_id','attempt_id')}])['incomplete']
    assert 'technical_q3_exit' not in failure['state']['detail']


def test_later_pbs_end_does_not_reclassify_nonzero_scientific_exit(tmp_path):
    _,row,directory=assignment(tmp_path)
    pbs=dict(proof(row),scheduler_allocation_end={'job_state':'F'})
    write(directory/'PROCESS_RETURN.json',dict(returncode=2,signal=None,automatic_retry=False))
    (directory/'WORKER_EXECUTE.log').write_text('ValueError: scientific scope rejected\n')
    assert worker_exit(directory,row,ended=True,pbs_proof=pbs) is None
    (directory/'WORKER_EXECUTE.log').write_text('OSError: [Errno 28] No space left on device\n')
    assert worker_exit(directory,row,ended=True,pbs_proof=pbs)['reason']=='TECHNICAL_ERRNO_28'
    write(directory/'PROCESS_RETURN.json',dict(returncode=None,signal=15,automatic_retry=False))
    (directory/'WORKER_EXECUTE.log').unlink()
    assert worker_exit(directory,row,ended=True,pbs_proof=pbs)['reason']=='PBS_PHYSICAL_ALLOCATION_ENDED'


def test_partial_transfer_is_retained_when_unresolved_q3_is_retried(tmp_path):
    from types import SimpleNamespace
    from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
    from trottertracks.rpe_q3_recovery import coverage_holds
    store,row,directory=assignment(tmp_path)
    store.update('host','job',row['attempt_id'],'UNKNOWN',dict(resource_released=True,technical_q3_exit=proof(row)))
    transfer=tmp_path/'distributed/transfers/job'/row['attempt_id']
    write(transfer/'HCHAIN_RESULT.json',dict(artificial=True))
    age(store)
    ex=SimpleNamespace(state=SimpleNamespace(budgets={'FULL_PF':3}),store=store,run_dir=tmp_path)
    assert DistributedExecutor._technical_q3_waiting(ex,store.row('job'),directory)
    with store._connection() as db:
        assert list(coverage_holds(tmp_path,db))
    assert store.requeue_technical_q3('job',row['attempt_id'],3,directory)
    assert (transfer/'HCHAIN_RESULT.json').is_file()


def test_accepted_conflicting_copies_hold_and_split_archive_recovers(tmp_path):
    from types import SimpleNamespace
    from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
    store,row,directory=assignment(tmp_path)
    outcome=dict(request_id='job',status='UNKNOWN',reason='MemoryError: synthetic')
    receipt=dict(returncode=1,signal=None,automatic_retry=False)
    write(directory/'OUTCOME.json',outcome)
    write(directory/'PROCESS_RETURN.json',receipt)
    store.complete_hashed('host','job',row['attempt_id'],row['request_sha256'],'1'*64,outcome_status='UNKNOWN')
    age(store)
    ex=SimpleNamespace(state=SimpleNamespace(budgets={'FULL_PF':3}),store=store,run_dir=tmp_path)
    transfer=tmp_path/'distributed/transfers/job'/row['attempt_id']
    write(transfer/'OUTCOME.json',dict(outcome,reason='COUNT_ONLY_SCOPE_EXCEEDED'))
    write(transfer/'PROCESS_RETURN.json',receipt)
    assert not DistributedExecutor._technical_q3_waiting(ex,store.row('job'),directory)
    assert not store.requeue_technical_q3('job',row['attempt_id'],3,directory)
    assert (directory/'OUTCOME.json').is_file() and (transfer/'OUTCOME.json').is_file()
    # Simulate a stopped archive after the old outcome was moved, but not its
    # process receipt. With consistent saved copies, resume that same archive.
    write(transfer/'OUTCOME.json',outcome)
    archive=directory/'attempt-history'/row['attempt_id'];archive.mkdir(parents=True)
    (directory/'OUTCOME.json').rename(archive/'OUTCOME.json')
    assert DistributedExecutor._technical_q3_waiting(ex,store.row('job'),directory)
    assert store.requeue_technical_q3('job',row['attempt_id'],3,directory)
    assert (archive/'OUTCOME.json').is_file() and (archive/'PROCESS_RETURN.json').is_file()


def test_previous_independent_block_prelaunch_failure_does_not_charge_new_run(tmp_path):
    import rpe_hchain_legacy as legacy
    from trottertracks.rpe_q3_recovery import coverage_holds
    store,row,directory=assignment(tmp_path,started=False)
    store.update('host','job',row['attempt_id'],'UNKNOWN',dict(resource_released=True,
                 technical_q3_exit=proof(row,started=False)))
    with store._connection() as db:
        holds=list(coverage_holds(tmp_path,db))
    assert holds[0]['technical_attempt_charge']==0
    coverage=dict(counts={'FULL_PF':{'UNKNOWN':1}},technical_q3_holds=holds,
                  termination={'reason':'Q3_BUDGET_EXHAUSTED'})
    parent=tmp_path/'parent';write(parent/'PBS_PARTITION_STATUS.json',dict(
        parts=[dict(id='part',case_ids=['cid'])],packages=[dict(id='pkg',members=['part'])],
        coverage={'pkg':coverage}))
    result=legacy.recovered_summary_holds(dict(legacy=dict(predecessor_run_dirs=[str(parent)])),
        dict(holds=[],spent={}),dict(cid=dict(method='FULL_PF',M=0)))
    assert len(result['holds'])==1 and result['holds'][0]['technical_recovery']
    assert result['spent'].get('FULL_PF',0)==0


def test_unknown_without_exit_receipt_preserves_owner_until_worker_releases(tmp_path,monkeypatch):
    from trottertracks import rpe_q3_store as ledger
    monkeypatch.setattr(ledger,'stamp',lambda:dict(clock_id='original:boot',monotonic=10,epoch=100))
    store,row,directory=assignment(tmp_path)
    detail=dict(automatic_retry=False,reason='LAUNCH_STATE_UNCERTAIN_NO_ADAPTER_EXIT_RECEIPT')
    store.update('host','job',row['attempt_id'],'UNKNOWN',detail)
    age(store)
    assert not store.requeue_technical_q3('job',row['attempt_id'],3,directory)
    assert store.row('job')['attempt_id'] == row['attempt_id'] and not store.claim('host',1)
    detail = dict(detail, resource_released=True)
    store.update('host','job',row['attempt_id'],'UNKNOWN',detail)
    age(store)
    monkeypatch.setattr(ledger,'stamp',lambda:dict(clock_id='reconciler:boot',monotonic=500,epoch=10000))
    assert store.requeue_technical_q3('job',row['attempt_id'],3,directory)
    event=next(e for e in store.events() if e['event']=='Q3_TECHNICAL_REQUEUED')
    assert event['detail']['retry']['session_ended'] is None
    assert event['detail']['original']['detail']==detail
    assert event['detail']['original']['start_observation']['clock_id']=='original:boot'
    assert event['detail']['clock_id']=='reconciler:boot'
    new,=store.claim('host',1)
    assert new['attempt_id']!=row['attempt_id']
    assert store.counts('FULL_PF')==2


def test_q3_capacity_no_longer_counts_unknown_without_observed_live_process(tmp_path,monkeypatch):
    from trottertracks import rpe_q3_worker as W
    _,row,directory=assignment(tmp_path)
    assert W.resource_state(directory,'UNKNOWN')=='UNKNOWN'
    assert W.q3_resource_state(directory,'UNKNOWN',row)=='EXITED'
    write(directory/'WORKER_LAUNCH.json',dict(pid=123))
    monkeypatch.setattr(W,'process_alive',lambda pid,path:pid==123)
    assert W.q3_resource_state(directory,'UNKNOWN',row)=='UNKNOWN'
    assert W.q3_resource_state(directory,'RUNNING',row)=='RUNNING'


def test_explicit_stop_and_usable_result_still_prevent_retry(tmp_path):
    store,row,directory=assignment(tmp_path)
    store.update('host','job',row['attempt_id'],'UNKNOWN',dict(automatic_retry=False,reason='OPERATOR_PBS_ATTEMPT_STOP'))
    age(store)
    assert not store.requeue_technical_q3('job',row['attempt_id'],3,directory)
    store.update('host','job',row['attempt_id'],'UNKNOWN',dict(automatic_retry=False,reason='unclassified'))
    age(store)
    (directory/'STOP.json').touch()
    assert not store.requeue_technical_q3('job',row['attempt_id'],3,directory)
    (directory/'STOP.json').unlink()
    write(directory/'OUTCOME.json',dict(request_id='job',status=O.PASS))
    assert not store.requeue_technical_q3('job',row['attempt_id'],3,directory)


def test_new_explicit_stop_overrides_previous_exit_and_survives_stale_poll(tmp_path):
    store,row,directory=assignment(tmp_path)
    previous=dict(automatic_retry=False,resource_released=True,technical_q3_exit=proof(row))
    store.update('host','job',row['attempt_id'],'UNKNOWN',previous)
    stop=dict(reason='OPERATOR_PBS_ATTEMPT_STOP',automatic_retry=False,resource_released=True,
              pbs_attempt_exit=dict(proof(row),operator_stop=True))
    store.update('host','job',row['attempt_id'],'UNKNOWN',dict(reason='OPERATOR_PBS_ATTEMPT_STOP',automatic_retry=False))
    store.update('host','job',row['attempt_id'],'UNKNOWN',stop)
    assert store.row('job')['detail']['pbs_attempt_exit']['operator_stop'] is True
    assert store.row('job')['detail']['resource_released'] is True
    store.update('host','job',row['attempt_id'],'UNKNOWN',previous)
    assert store.row('job')['detail']['reason']=='OPERATOR_PBS_ATTEMPT_STOP'
    age(store)
    assert not store.requeue_technical_q3('job',row['attempt_id'],3,directory)


def test_large_exact_mse_verdict_is_not_retried(tmp_path):
    store,row,directory=assignment(tmp_path)
    store.update('host','job',row['attempt_id'],'UNKNOWN',dict(reason='unclassified'))
    (directory/'OUTCOME.json').write_text('{"request_id":"job","status":"'+O.PASS+'","MSE_upper":{"numerator":'+('9'*5000)+',"denominator":1}}')
    age(store)
    assert not store.requeue_technical_q3('job',row['attempt_id'],3,directory)


def test_observed_live_q3_still_occupies_slot_despite_stale_release_flag(tmp_path,monkeypatch):
    from trottertracks import rpe_q3_worker as W
    _,row,directory=assignment(tmp_path)
    write(directory/'PBS_ATTEMPT_OWNER.json',dict(token='token',attempt_id=row['attempt_id']))
    write(directory/'WORKER_STATE.json',dict(state='UNKNOWN',detail=dict(resource_released=True)))
    write(directory/'WORKER_LAUNCH.json',dict(pid=123))
    monkeypatch.setattr(W,'process_alive',lambda pid,path:pid==123)
    assert W.resource_state(directory,'UNKNOWN')=='EXITED'
    assert W.q3_resource_state(directory,'UNKNOWN',row)=='UNKNOWN'
    from types import SimpleNamespace
    assert W.Worker.pending(SimpleNamespace(records={directory:row},_terminal_resources={}))


@pytest.mark.parametrize('remaining', [False, True])
def test_ending_worker_checks_all_ended_q3_descendants_in_one_scan(tmp_path, monkeypatch, remaining):
    from types import SimpleNamespace
    from trottertracks import rpe_pbs_attempt_control as control
    from trottertracks import rpe_q3_worker as W

    records = {}
    for index in range(40):
        attempt = tmp_path/'worker'/f'job-{index}'/'attempt'
        write(attempt/'PBS_ATTEMPT_OWNER.json', dict(token='token', attempt_id=f'attempt-{index}'))
        write(attempt/'WORKER_STATE.json', dict(state='UNKNOWN', detail=dict(resource_released=True)))
        write(attempt/'SUPERVISOR_STARTED.json', dict(pid=1000+index))
        records[attempt] = dict(method='PR_DF', job_id=f'job-{index}', attempt_id='attempt')
    monkeypatch.setattr(W, 'process_alive', lambda pid, path: False)
    monkeypatch.setattr(control, 'detached_child_remains',
                        lambda *_a, **_k: pytest.fail('the exit decision used the per-tag observation'))
    scans = []
    monkeypatch.setattr(control, 'process_tags_remain',
                        lambda targets: scans.append(sorted(targets)) or remaining)
    worker = SimpleNamespace(records=records, _terminal_resources={})

    assert W.Worker.pending(worker) is remaining
    scan, = scans
    assert scan == sorted(f'{control.ATTEMPT_ENV}=token:attempt-{index}' for index in range(40))
    # A recorded supervisor that is still alive is pending without a scan.
    monkeypatch.setattr(W, 'process_alive', lambda pid, path: pid == 1039)
    assert W.Worker.pending(worker) and len(scans) == 1


def test_exit_tag_scan_is_bounded_and_never_overlaps_an_unreaped_probe(monkeypatch):
    import subprocess
    from types import SimpleNamespace
    from trottertracks import rpe_process_tags as tags

    launched = []

    class Probe:
        def __init__(self, args):
            self.args, self.status, self.code = args, None, None

        def poll(self):
            return self.status

        def kill(self):
            pass

        def wait(self, timeout):
            if self.code is None:
                raise subprocess.TimeoutExpired('proc-tag-inspection', timeout)
            return self.code

    def start(args, **options):
        launched.append(Probe(args))
        return launched[-1]

    monkeypatch.setattr(tags, '_exit_probe', None)
    monkeypatch.setattr(tags, 'subprocess', SimpleNamespace(Popen=start, DEVNULL=subprocess.DEVNULL,
                                                          TimeoutExpired=subprocess.TimeoutExpired))
    assert tags.any_remains([]) is False and not launched
    assert tags.any_remains(['TAG=b', 'TAG=a', 'TAG=b'])  # timed out: ambiguous
    assert launched[0].args[-2:] == ['TAG=a', 'TAG=b']
    assert tags.any_remains(['TAG=a']) and len(launched) == 1  # killed probe not yet reaped
    launched[0].status = -9
    launched_code = []
    def finished(args, **options):
        probe = Probe(args)
        probe.code = launched_code.pop()
        launched.append(probe)
        return probe
    tags.subprocess.Popen = finished
    launched_code.append(1)
    assert tags.any_remains(['TAG=a']) is False
    launched_code.append(0)
    assert tags.any_remains(['TAG=a']) is True


def test_tag_scan_program_matches_any_of_several_tags(tmp_path):
    import os
    import subprocess
    from trottertracks import rpe_process_tags as tags

    tag = 'RPE_TEST_SCAN_TAG='+os.urandom(6).hex()
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'],
                             env=dict(os.environ, RPE_TEST_SCAN_TAG=tag.split('=', 1)[1]))
    try:
        # Keep the real tagged process, but exclude unrelated D-state tasks
        # which legitimately make a machine-wide negative scan ambiguous.
        (tmp_path/str(child.pid)).symlink_to(f'/proc/{child.pid}')
        program = tags._SCAN.replace("Path('/proc')", f"Path({str(tmp_path)!r})")
        found = subprocess.run([sys.executable, '-B', '-c', program, 'RPE_TEST_SCAN_TAG=absent', tag])
        missing = subprocess.run([sys.executable, '-B', '-c', program, 'RPE_TEST_SCAN_TAG=absent'])
    finally:
        child.kill()
        child.wait()
    assert found.returncode == 0 and missing.returncode == 1


def test_retry_plan_skips_cooldown_and_rechecks_owner_before_commit(tmp_path, monkeypatch):
    from trottertracks import rpe_q3_recovery as recovery
    store, row, job = assignment(tmp_path)
    attempt = row['attempt_id']
    store.update('host', 'job', attempt, 'UNKNOWN', {'reason':'unconfirmed','resource_released':True})
    with monkeypatch.context() as scoped:
        scoped.setattr(recovery, 'retry_proof', lambda *_: pytest.fail('scanned before cooldown expired'))
        assert store.plan_technical_q3_retry('job', attempt, job) is None
    age(store)
    plan = store.plan_technical_q3_retry('job', attempt, job)
    assert plan is not None
    write(job/'STOP.json', {'reason':'SCIENTIFIC_STOP'})
    assert not store.commit_technical_q3_retry(plan, 3, job)
    (job/'STOP.json').unlink()
    plan = store.plan_technical_q3_retry('job', attempt, job)
    assert plan is not None
    store.update('host', 'job', attempt, 'UNKNOWN', {'reason':'USER_REQUESTED_STOP'})
    assert not store.commit_technical_q3_retry(plan, 3, job)
    assert (job/'LAUNCH.json').is_file() and store.technical_retry_charges('FULL_PF') == 0


def test_replaced_completed_attempt_drains_with_result_retained(tmp_path):
    from types import SimpleNamespace
    from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
    from trottertracks.rpe_q3_worker import Worker, read, save_state

    store, row, directory = assignment(tmp_path)
    controller = DistributedExecutor.__new__(DistributedExecutor)
    controller.store, controller.state = store, SimpleNamespace()
    store.update('host','job',row['attempt_id'],'UNKNOWN',
                 dict(resource_released=True, technical_q3_exit=proof(row)))
    age(store)
    assert store.requeue_technical_q3('job',row['attempt_id'],3,directory)
    replacement, = store.claim('other', 1)
    old = {k:row[k] for k in ('job_id','attempt_id','request_sha256')}
    for change in (dict(host_id='other'), dict(attempt_id='foreign'), dict(request_sha256='changed')):
        response = controller.rpc('/v1/attempt', {**old, 'host_id':'host', **change})
        assert response == dict(ok=True, disposition='STATE_OUTSIDE_CURRENT_RUN')
    worker = Worker.__new__(Worker)
    worker.work, worker.host_id = tmp_path/'worker', 'host'
    worker.processes, worker.reported, worker._terminal_resources = {}, {}, {}
    attempt = worker.work/'job'/row['attempt_id']
    write(attempt/'ASSIGNMENT.json', old)
    write(attempt/'OUTCOME.json', {'fixture':'retained'})
    save_state(attempt, 'COMPLETED_PENDING_TRANSFER')
    worker.records, worker.outside_current_run = {attempt:old}, {attempt:0}
    worker.transport = controller.rpc
    profile = tmp_path/'profile.json'
    write(profile, dict(host_id='host',work_dir=str(worker.work)))
    assert worker.pending() and not controller._local_attempts_settled(profile)
    worker._service_attempt(attempt, old)
    assert not worker.pending() and controller._local_attempts_settled(profile)
    assert read(attempt/'WORKER_STATE.json')['state'] == 'SUPERSEDED'
    assert read(attempt/'OUTCOME.json') == {'fixture':'retained'}
    assert store.row('job')['attempt_id'] == replacement['attempt_id']


@pytest.mark.parametrize('code', ['OUTSIDE_DECLARED_TRANSITION_VERIFICATION_SCOPE',
                                  'GOOD_SET_NOT_CLOSED_UNDER_ORIGINAL_DECODER'])
def test_repaired_predecessor_releases_only_its_named_validation_hold(tmp_path, code):
    from rpe_hchain_pbs_history import recover
    from trottertracks.rpe_q3_coordinator import staged_result_digest
    from trottertracks.rpe_q3_recovery import released_prior_owner
    from types import SimpleNamespace

    store, row, directory = assignment(tmp_path)
    stage = tmp_path/'distributed/transfers/job'/row['attempt_id']
    outcome = dict(request_id='job', status='UNKNOWN', reason='ValueError: Worker reported UNKNOWN: '+code)
    for name, data in [('PROCESS_RETURN.json', dict(returncode=0, signal=None, automatic_retry=False)),
                       ('OUTCOME.json', outcome)]:
        write(stage/name, data)
        write(directory/name, data)
    completion = staged_result_digest({p.name:p for p in stage.iterdir()})
    store.complete_hashed('host','job',row['attempt_id'],row['request_sha256'],completion,outcome_status='UNKNOWN')
    age(store)
    assert not store.requeue_technical_q3('job',row['attempt_id'],3,directory)
    seed = dict(id='cid',method='FULL_PF',formula='fixture',prefix=1,width_over_h=1)
    def successor(repairs):
        ref = dict(q3_charges={'cid':1}, repaired_validation_attempts=repairs)
        records, holds, spent = recover({},[(ref,tmp_path,[seed],None)],{'cid':{}},{},{},[])
        assert not records and spent == {'FULL_PF':1} and len(holds) == 1
        return holds[0]
    assert not successor({})['technical_recovery']
    repaired = dict(attempt_id=row['attempt_id'],request_sha256=row['request_sha256'],reason=code)
    for field in repaired:
        with pytest.raises(ValueError,match='does not match'):
            successor({'job':dict(repaired, **{field:'different'})})
    held = successor({'job':repaired})
    executor = SimpleNamespace(method='FULL_PF', prior_q3_holds=[held])
    proposal = dict(configuration_id='cid',vector=(5,7))
    assert held['technical_recovery'] and released_prior_owner(executor,directory,proposal)
    assert store.row('job')['state'] == 'ACCEPTED' and store.counts('FULL_PF') == 1
    write(directory/'STOP.json',{})
    assert not released_prior_owner(executor,directory,proposal)
    with pytest.raises(ValueError,match='does not match'):
        successor({'job':repaired})


def test_partition_hold_requires_the_exact_ended_owner_and_request(tmp_path):
    from trottertracks.rpe_q3_recovery import partition_recovery
    store,row,job = assignment(tmp_path)
    hold = dict(method='FULL_PF',job_id='job',attempt_id=row['attempt_id'],host_id='host',
                configuration_id='cid',N_X=[5],N_Y=[7],request_sha256=row['request_sha256'],
                parent_directory=str(tmp_path),reason='LAUNCH_STATE_UNCERTAIN_NO_ADAPTER_EXIT_RECEIPT')
    write(tmp_path/'LAUNCH.json', {'invocation_id':'original'})
    write(tmp_path/'EXIT.json', {'invocation_id':'original'})
    store.update('host','job',row['attempt_id'],'UNKNOWN',dict(reason=hold['reason'],automatic_retry=False))
    assert partition_recovery(hold)['technical_recovery']
    assert partition_recovery(dict(hold,parent_directory=str(tmp_path/'absent')))['technical_recovery']
    assert not partition_recovery(dict(hold,parent_directory=str(tmp_path/'absent'),request_sha256=None))['technical_recovery']
    assert partition_recovery(dict(hold,reason='Q3_FAILED_OR_UNCONFIRMED',parent_directory=str(tmp_path/'absent')))['technical_recovery']
    assert not partition_recovery(dict(hold,reason='USER_REQUESTED_STOP',parent_directory=str(tmp_path/'absent')))['technical_recovery']
    assert not partition_recovery(dict(hold,attempt_id='foreign'))['technical_recovery']
    store.update('host','job',row['attempt_id'],'UNKNOWN',dict(reason=hold['reason'],collection_retry_pending=True))
    assert not partition_recovery(hold)['technical_recovery']
    store.update('host','job',row['attempt_id'],'UNKNOWN',dict(reason=hold['reason'],resource_released=True))
    assert partition_recovery(hold)['technical_recovery']
    assert not partition_recovery(dict(hold,attempt_id='different'))['technical_recovery']
    assert not partition_recovery(dict(hold,N_X=[6]))['technical_recovery']
    (job/'STOP').touch()
    assert partition_recovery(hold)['recovery_blocker']=='PREDECESSOR_RESULT_OR_STOP'


@pytest.mark.parametrize('adaptive',[False,True])
def test_recovery_keeps_the_inflight_head_and_obeys_the_budget(adaptive):
    from types import SimpleNamespace
    method='FULL_PF'
    policy=dict(M=[0],grid=dict(min_k=13,max_k=14,divisor=4),compare_paper=False,
                adaptive_boundaries=adaptive)
    menu=S.allocation_menu(0,S.settings(policy))
    vectors=[next(v for v,aliases in menu.items() if any(a.get('k')==k for a in aliases)) for k in (13,14)]
    holds=[dict(method=method,configuration_id='c',job_id='old-'+str(i),N_X=[v[0]],N_Y=[v[1]],
                technical_recovery=True) for i,v in enumerate(vectors)]
    c=dict(configuration_id='c',name='c',method=method,key={},M=0,ready=True,needs=[],prices=[1,1])
    attempts=[]
    def answer(r):
        attempts.append(r['vector'])
        return dict(status='DISPATCH_PENDING',reason='Q3_PREFLIGHT_OR_RESULT_PENDING',job_id='current-13')
    search=dict(scaled_shots=policy)
    result=S.run(method,[c],{},None,search,Fraction(S.EPSILON)**2,0,held=holds,
                 free=lambda r:r['vector']==vectors[0],answer_now=answer)
    assert attempts==[vectors[0]]
    def row(job_id):
        if job_id=='current-13':
            return dict(state='QUEUED',request=dict(configuration_id='c',N_X=[vectors[0][0]],N_Y=[vectors[0][1]]))
    ex=SimpleNamespace(store=SimpleNamespace(row=row),
                       job_dir=lambda r:Path('current-13' if r['vector']==vectors[0] else 'current-14'))
    report=S.recovery_report(holds,result,[],ex)
    assert [r['status'] for r in report]==['QUEUED','SELECTION_WAIT']
    assert [r['current_job_id'] for r in report]==['current-13',None]


def test_recovery_report_keeps_missing_configurations_preparation_and_pruning():
    held=[dict(configuration_id=cid,job_id=str(i),N_X=[1],N_Y=[1],technical_recovery=True)
          for i,cid in enumerate(('missing','inputs','pruned','excluded','ambiguous','done'))]
    held[4].update(technical_recovery=False,recovery_blocker='PREDECESSOR_OWNER_UNCONFIRMED')
    result=dict(stop_reason='UNRESOLVED_SCALED_SCOPE',by_configuration=[
        dict(configuration_id=cid,needs=needs,allocations=[dict(vector=(1,1),status=status,reason=reason)])
        for cid,needs,status,reason in [('inputs',['SIGNAL','PRICE','ROUTE'],'INPUT_WAITING',None),
                                        ('pruned',[],'COST_PRUNED','OWN_GRID_PASS_COST_OR_TIE'),
                                        ('done',[],O.PASS,None)]])
    rows=S.recovery_report(held,result,[dict(configuration_id='excluded',reason='OUTSIDE_REQUESTED_PR_WIDTHS')])
    assert [(r['status'],r['reason']) for r in rows]==[
        ('SCOPE_WAIT','CONFIGURATION_NOT_REGISTERED_IN_CURRENT_SCOPE'),('PREPARATION_WAIT',['SIGNAL','PRICE','ROUTE']),
        ('COST_PRUNED','OWN_GRID_PASS_COST_OR_TIE'),('SCOPE_EXCLUDED','OUTSIDE_REQUESTED_PR_WIDTHS'),
        ('HELD','PREDECESSOR_OWNER_UNCONFIRMED'),(O.PASS,None)]
    conflicting=dict(held[4],job_id='second',technical_recovery=True)
    assert not S.indexed_holds([held[4],conflicting])['ambiguous',(1,1)]['technical_recovery']


def test_recovery_preparation_restores_scoped_exact_packet_and_isolates_missing_packet():
    from run_rpe_schedule_search import restore_recovery_configurations
    from types import SimpleNamespace
    method='PR_DF'
    targets={(method,cid) for cid in ('missing','ready','outside','duplicate')}
    entries={cid:dict(method=method, configuration_id=cid,status='READY_FOR_SEARCH') for _,cid in sorted(targets)}
    attempts=[]
    def install(context,problem,keys):
        cid,=keys
        attempts.append(cid)
        context['candidates'].append(dict(method=method,configuration_id=cid,L_D=2 if cid=='outside' else 1,
                                          kappa_value='2',key={}))
        if cid=='missing':
            raise FileNotFoundError(cid)
        return dict(problem['execution_routes'], **{cid:['bound']}),[entries[cid]]
    problem={'methods':{method:dict(absolute_kappa_values=[2],L_D_values=[1])}}
    comp=SimpleNamespace(state={'records':entries},install_snapshot=install)
    context,routes,restored=restore_recovery_configurations(comp,{'candidates':[],'catalog':{'candidates':[]}},
                                                           problem,{},targets,{'duplicate'})
    assert restored=={'ready'} and routes=={'ready':['bound']}
    assert [c['configuration_id'] for c in context['candidates']]==['ready']
    reasons={r['configuration_id']:r['reason'] for r in context['scope_excluded']}
    assert reasons['outside']=='OUTSIDE_REQUESTED_L_D_VALUES'
    assert reasons['missing'].startswith('RECOVERY_INPUTS_UNAVAILABLE')
    assert 'duplicate' not in attempts


def test_late_saved_result_is_validated_by_history_without_rerunning(tmp_path):
    from trottertracks.rpe_q3_recovery import partition_recovery, prior_history_holds
    _,row,job=assignment(tmp_path)
    hold=dict(method='FULL_PF',job_id='job',configuration_id='cid',N_X=[5],N_Y=[7],
              request_sha256=row['request_sha256'],parent_directory=str(tmp_path),reason='TECHNICAL_MEMORY_ERROR')
    write(job/'OUTCOME.json',dict(request_id='job',status=O.PASS))
    write(job/'PROCESS_RETURN.json',dict(returncode=0))
    retained=partition_recovery(hold)
    assert retained['recovery_blocker']=='PREDECESSOR_RESULT_TO_VALIDATE'
    assert not retained['technical_recovery'] and not prior_history_holds([retained])
    (job/'STOP').touch()
    assert prior_history_holds([partition_recovery(hold)])=={job.resolve()}


@pytest.mark.parametrize('adaptive',[False,True])
def test_exact_recovery_runs_with_one_free_budget_slot_and_reuses_saved_answer(adaptive):
    from types import SimpleNamespace
    method='FULL_PF'
    policy=dict(M=[0],grid=dict(min_k=0,max_k=2,divisor=4),adaptive_boundaries=adaptive,compare_paper=False)
    hold=dict(method=method,job_id='old',configuration_id='c',N_X=[4],N_Y=[7],technical_recovery=True)
    candidate=dict(method=method,name='c',configuration_id='c',key={},M=0,prices=[1,1],ready=True,needs=[])
    calls=[]
    def answer(row):
        calls.append(row['vector'])
        return dict(status=O.PASS,MSE_lower=0,MSE_upper=0,calls=1,source='ARTIFICIAL')
    args=(method,[candidate])
    saved={}
    S.run(*args,saved,SimpleNamespace(answer=answer),dict(scaled_shots=policy),Fraction(S.EPSILON)**2,1,held=[hold])
    assert calls==[(4,7)]
    S.run(*args,saved,SimpleNamespace(answer=answer),dict(scaled_shots=policy),Fraction(S.EPSILON)**2,1,spent=1,held=[hold])
    assert calls==[(4,7)]


@pytest.mark.parametrize('adaptive', [True, False])
def test_late_unknown_predecessor_compared_with_retry_even_after_drain(tmp_path, adaptive):
    from types import SimpleNamespace
    from trottertracks.rpe_q3_recovery import UNCERTAIN_LAUNCH, partition_recovery, recovery_result_check
    store, old, job = assignment(tmp_path/'old')
    detail = dict(automatic_retry=False, reason=UNCERTAIN_LAUNCH)
    store.update('host', 'job', old['attempt_id'], 'UNKNOWN', detail)
    hold = partition_recovery(dict(method='FULL_PF', configuration_id='cid', job_id='job', N_X=[5], N_Y=[7],
        host_id='host', attempt_id=old['attempt_id'], request_sha256=old['request_sha256'], reason=UNCERTAIN_LAUNCH,
        parent_directory=str(tmp_path/'old')))
    assert hold['technical_recovery'] and not hold.get('legacy_terminal')
    current = tmp_path/'next/jobs/FULL_PF/job'
    def answer(path):
        outcome = json.loads((path/'OUTCOME.json').read_text())
        return dict(outcome, calls=1, job=str(path), source='ARTIFICIAL')
    write(current/'OUTCOME.json', dict(request_id='job', status=O.PASS, MSE_lower=0, MSE_upper=0))
    write(current/'PROCESS_RETURN.json', dict(returncode=0))
    write(current/'REQUEST.json', old['request'])
    ex = SimpleNamespace(root=tmp_path, method='FULL_PF', job_dir=lambda _:current, prior_run_dirs=[tmp_path/'old'],
                         prior_same_route=lambda path,cid,request: request['route']==old['request']['route'],
                         ingest_prior=lambda path,proposal:answer(path))
    check = recovery_result_check(ex,[hold])
    policy = dict(M=[0],grid=dict(min_k=0,max_k=0,divisor=4),adaptive_boundaries=adaptive,compare_paper=False)
    candidate = dict(method='FULL_PF',name='c',configuration_id='cid',key={},M=0,prices=[1,1],ready=True,needs=[])
    row = dict(configuration_id='cid',vector=(5,7))
    finals, known = [], {}
    S.run('FULL_PF',[candidate],known,SimpleNamespace(answer=lambda _:answer(current)),dict(scaled_shots=policy),
          Fraction(S.EPSILON)**2,1,held=[hold],reconcile=check,after_drain=finals.append)
    assert known['cid',(5,7)]['status'] == O.PASS
    write(job/'PROCESS_RETURN.json', dict(returncode=0))
    write(job/'OUTCOME.json', dict(request_id='job', status=O.PASS, MSE_lower=0, MSE_upper=0))
    assert not check(row, answer(current)) and not check(row, answer(job))
    write(job/'OUTCOME.json', dict(request_id='job', status=O.PASS, MSE_lower=0, MSE_upper=5e-17))
    assert not check(row, answer(current)) and not check(row, answer(job))
    write(job/'OUTCOME.json', dict(request_id='job', status=O.PASS, MSE_lower=0, MSE_upper=1e-15))
    assert len(check(row, answer(current))) == 2
    write(job/'OUTCOME.json', dict(request_id='job', status=O.FAIL, MSE_lower=1, MSE_upper=1))
    assert len(check(row, answer(job))) == 2
    result = finals[0]()
    report, = S.recovery_report([hold],result,[])
    assert report['reason'] == 'CONFLICTING_Q3_RESULTS'
    assert {r['job'] for r in report['conflicting_results']} == {str(current),str(job)}
    assert result['stop_reason'] == 'UNRESOLVED_SCALED_SCOPE'
    assert ('cid',(5,7)) not in known
    assert (job/'OUTCOME.json').is_file() and (current/'OUTCOME.json').is_file()
    # A new RUN can see both receipts before registration, including an off-grid vector.
    retained = partition_recovery(hold)
    assert retained['recovery_blocker'] == 'PREDECESSOR_RESULT_TO_VALIDATE'
    resumed = S.run('FULL_PF',[candidate],{('cid',(5,7)):answer(job)},None,dict(scaled_shots=policy),
                    Fraction(S.EPSILON)**2,0,held=[retained],reconcile=recovery_result_check(ex,[retained]))
    assert S.recovery_report([retained],resumed,[])[0]['reason'] == 'CONFLICTING_Q3_RESULTS'


def test_recovery_reporting_preserves_selector_pruning_after_queue_cancellation(tmp_path):
    from types import SimpleNamespace
    from trottertracks.rpe_q3_store import JobStore
    hold=dict(configuration_id='c',job_id='old',N_X=[1],N_Y=[2],technical_recovery=True)
    proposal=dict(configuration_id='c',N_X=[1],N_Y=[2],route=dict(kind='artificial'))
    store=JobStore(tmp_path/'queue.sqlite3')
    assert store.reserve('FULL_PF','current',proposal,1,True)
    decision=dict(status='COST_PRUNED',reason=S.METHOD_COST_LIMIT,method_cost_cutoff=6)
    assert store.cancel('FULL_PF','current',cancellation=decision)
    assert store.row('current')['detail']['cancellation']==decision
    executor=SimpleNamespace(store=store,job_dir=lambda p:Path('current'))
    result=dict(stop_reason='UNRESOLVED_SCALED_SCOPE',by_configuration=[
        dict(configuration_id='c',allocations=[dict(vector=(1,2),**decision)])])
    report,=S.recovery_report([hold],result,[],executor)
    assert report['status']=='COST_PRUNED'
    assert report['queue_state']=='CANCELLED'
    assert report['reason']==S.METHOD_COST_LIMIT
    assert report['method_cost_cutoff']==6
    import sqlite3
    with sqlite3.connect(store.path) as db:
        event=db.execute("SELECT detail FROM events WHERE event='CANCEL_QUEUED'").fetchone()[0]
    assert json.loads(event)['cancellation']==decision
    assert store.reserve('FULL_PF','current',proposal,1,True)
    assert 'cancellation' not in store.row('current')['detail']


def test_only_exact_recovery_can_reenter_adaptive_selection_within_fixed_domain():
    from trottertracks.rpe_q3_recovery import recovery_candidate_ids
    from trottertracks.rpe_schedule_search import width_family_key
    method = 'PR_DF'
    def point(cid, ld=1, width='1/2', kappa='2', formula='2nd'):
        return dict(configuration_id=cid, L_D=ld, delta_pf=width, kappa=kappa, formula=formula, finite_K=2)
    saved = [point('retry'), point('other'), point('wrong-width', width='1'),
             point('wrong-ld', ld=2), point('wrong-kappa', kappa='9'), point('wrong-formula', formula='4th'),
             point('blocked')]
    holds = [dict(method=method, configuration_id=p['configuration_id'], N_X=[1], N_Y=[1],
                  job_id=p['configuration_id'], technical_recovery=True) for p in saved if p['configuration_id'] != 'other']
    holds.append(dict(holds[-1], technical_recovery=False))
    ctx = dict(catalog={'candidates': saved}, candidates=[dict(method=method, configuration_id=p['configuration_id']) for p in saved])
    scope = dict(L_D_values=[1], absolute_kappa_bounds=['1','4'], requested_delta_pf_values=['1/2'],
                 generation={'formulas':['2nd']}, adaptive_kappa_selected={width_family_key(method,1,'2nd','1/2'):['1']})
    O.scope_absolute_kappa(ctx, {'methods': {method: scope}}, recovery_ids=recovery_candidate_ids(holds))
    assert [(c['configuration_id'], c.get('technical_recovery_only')) for c in ctx['candidates']] == [('retry', True)]
    reasons = {r['configuration_id']:r['reason'] for r in ctx['scope_excluded']}
    assert reasons == {'other':'ADAPTIVE_KAPPA_NOT_SELECTED', 'wrong-width':'OUTSIDE_REQUESTED_PR_WIDTHS',
                       'wrong-ld':'OUTSIDE_REQUESTED_L_D_VALUES', 'wrong-kappa':'OUTSIDE_INCLUSIVE_ABSOLUTE_KAPPA_BOUNDS',
                       'wrong-formula':'OUTSIDE_REQUESTED_PR_FORMULAS','blocked':'ADAPTIVE_KAPPA_NOT_SELECTED'}


@pytest.mark.parametrize('adaptive', [False, True])
@pytest.mark.parametrize('vector', [(9,8),(11,11)])
def test_recovery_only_candidate_does_not_launch_new_grid_or_horizon_work(adaptive, vector):
    from types import SimpleNamespace
    method = 'PR_DF'
    policy = dict(M=[0],grid=dict(min_k=0,max_k=3,divisor=4),compare_paper=False,
                  **({'adaptive_boundaries':True} if adaptive else {'adaptive_bounds':True}))
    hold = dict(method=method,job_id='old',configuration_id='cid',N_X=[vector[0]],N_Y=[vector[1]],technical_recovery=True)
    candidate = dict(method=method,name='c',configuration_id='cid',key={},M=0,prices=[1,1],
                     ready=True,needs=[],technical_recovery_only=True)
    calls=[]
    def answer(row):
        calls.append(row['vector'])
        return dict(status=O.PASS,MSE_lower=0,MSE_upper=0,calls=1,source='ARTIFICIAL')
    result = S.run(method,[candidate],{},SimpleNamespace(answer=answer),
                   dict(scaled_shots=policy,progressive_scaled_q3=True),Fraction(S.EPSILON)**2,5,held=[hold])
    assert calls == [vector]
    assert result['by_configuration'][0]['technical_recovery_only'] is True
    assert S.recovery_report([hold],result,[])[0]['status'] == O.PASS


def test_recovery_catalog_restores_only_exact_saved_candidates(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from run_rpe_schedule_search import restore_recovery_catalog
    method='PR_DF'
    points=[dict(method=method,configuration_id=cid,L_D=1,kappa='2',delta_pf='1/2',formula='2nd')
            for cid in ('retry','other')]
    context=dict(candidates=[],catalog={'candidates':points},reader=None,
                 facts={'fragment_count':2},expected={})
    def enumerate_ready(reader, problem, facts, catalog):
        assert [p['configuration_id'] for p in catalog['candidates']]==['retry']
        return [dict(method=method,configuration_id='retry',ready=True,needs=[],prices=[1,1],signal_source='saved')]
    monkeypatch.setattr(O,'enumerate_candidates',enumerate_ready)
    def install(snapshot,routes):
        assert [c['configuration_id'] for c in snapshot['candidates']]==['retry']
        return {method:['verified-original']}
    comp=SimpleNamespace(install_saved_routes=install)
    problem=dict(methods={method:dict(L_D_values=[1],adaptive_kappa_selected={},
                                      absolute_kappa_bounds=['1','4'],requested_delta_pf_values=['1/2'])},
                 search={'exploratory_cost':True})
    updated,routes=restore_recovery_catalog(tmp_path,tmp_path,comp,context,problem,{}, {(method,'retry')},{})
    assert updated['candidates'][0]['technical_recovery_only'] is True
    assert routes=={method:['verified-original']} and not context['candidates']


def test_recovery_pf_registry_reuses_only_the_held_candidate(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from run_rpe_schedule_search import restore_recovery_catalog
    from trottertracks import pf_candidate_selection as PF, pf_optimizer_connection as Connection
    method='TRUNCATED_PF'
    def entry(cid):
        return dict(method=method, configuration=cid, signal_packet='fixed-signal', q3_inputs='fixed-template')
    waves={cid:{'configurations':{cid:entry(cid)}} for cid in ('recover','ordinary','broken')}
    write(tmp_path/'pf_auto/WAVES.json',waves)
    context=dict(candidates=[dict(method=method,configuration_id=cid) for cid in waves],
                 catalog={'candidates':[]},pf_evidence_registry={'configurations':{}})
    calls=[]
    def refresh(root, problem, context, methods, registry, artificial):
        new = set(registry['configurations'])-set(context['pf_evidence_registry']['configurations'])
        calls.extend(new)
        if 'broken' in new:
            raise ValueError('invalid saved packet')
        return dict(context,pf_evidence_registry=registry)
    monkeypatch.setattr(PF,'_refresh',refresh)
    monkeypatch.setattr(Connection,'registry_routes',lambda routes, registry: dict(routes, **registry['configurations']))
    updated, routes = restore_recovery_catalog(tmp_path,tmp_path,SimpleNamespace(),context,
        dict(methods={method:{}},search={}),{}, {(method,'recover'),(method,'broken')},{})
    assert set(calls)=={'recover','broken'}
    assert set(updated['pf_evidence_registry']['configurations'])=={'recover'}
    assert set(routes)=={'recover'}
    assert updated['scope_excluded'][0]['reason'].startswith('RECOVERY_INPUTS_UNAVAILABLE')


def test_recovery_only_candidate_does_not_submit_registered_horizon_preparation(monkeypatch):
    from types import SimpleNamespace
    from trottertracks import rpe_preparation_queue as queue
    candidates = [
        dict(configuration_id='retry',M=12,technical_recovery_only=True),
        dict(configuration_id='ordinary',M=12)]
    bindings = {c['configuration_id']:dict(source_M=12,rounds={'13':{}}) for c in candidates}
    runtime = SimpleNamespace(settings=dict(horizon_extensions=dict(bindings=bindings)))
    monkeypatch.setattr(queue,'submit_horizon_preparation',
                        lambda runtime, requests, **kw:requests)
    rows = queue.submit_registered_horizons(runtime,candidates,{'M':[12,13]},12)
    assert [row['source_configuration_id'] for row in rows]==['ordinary']


def test_recovery_only_pr_df_candidate_does_not_start_native_horizon(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from trottertracks import pr_df_horizon_preparation as df, pr_price_rules
    def forbidden(*args,**kw):
        raise AssertionError('A recovery-only parent must not open the native horizon preparation path')
    monkeypatch.setattr(pr_price_rules,'GitReader',forbidden)
    candidate = dict(method='PR_DF',configuration_id='retry',M=12,configuration_source='saved',
                     signal_source='saved-signal',technical_recovery_only=True)
    assert df.prepare(tmp_path,SimpleNamespace(settings={}),None,[candidate],[12,13],(),lambda:False)==[]


def test_recovery_catalog_ignores_holds_from_unselected_methods(tmp_path):
    from types import SimpleNamespace
    from run_rpe_schedule_search import restore_recovery_catalog
    context = dict(candidates=[],catalog={'candidates':[dict(method='PR_DF',configuration_id='old')]})
    problem = dict(methods={'PR_PAULI':{}},search={})
    result,routes = restore_recovery_catalog(tmp_path,tmp_path,SimpleNamespace(),context,problem,{},
                                               {('PR_DF','old')},{})
    assert result is context and not routes


def test_recovery_pf_catalog_falls_back_only_when_local_wave_is_absent(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from run_rpe_schedule_search import restore_recovery_catalog
    from trottertracks import pf_candidate_selection as PF, pf_optimizer_connection as Connection
    method='TRUNCATED_PF'
    def entry(cid):
        return dict(method=method,configuration=cid,signal_packet='fixed-signal',q3_inputs='fixed-template')
    prior={cid:dict(configurations={cid:entry(cid)}) for cid in ('missing','locally-held')}
    write(tmp_path/'pf_auto/WAVES.json',{'locally-held':dict(status='PRIOR_OWNER_HOLD',configurations={})})
    ctx=dict(candidates=[],catalog={'candidates':[]},reader=None,pf_evidence_registry={'configurations':{}})
    monkeypatch.setattr(Connection,'read_source',lambda *a:prior)
    monkeypatch.setattr(PF,'_refresh',lambda root,problem,context,methods,registry,artificial:
                         dict(context,pf_evidence_registry=registry))
    monkeypatch.setattr(Connection,'registry_routes',lambda routes,registry:dict(routes,**registry['configurations']))
    updated,routes=restore_recovery_catalog(tmp_path,tmp_path,SimpleNamespace(),ctx,
        dict(methods={method:{}},search={}),{}, {(method,'missing'),(method,'locally-held')},
        {'prior_waves_from':'prior'})
    assert set(updated['pf_evidence_registry']['configurations'])=={'missing'}
    assert set(routes)=={'missing'}


@pytest.mark.parametrize('module',['rpe_scaled_shots','rpe_scaled_shots_h4'])
def test_recovery_only_candidate_has_no_other_horizon_projection(module):
    from importlib import import_module
    scaled=import_module('trottertracks.'+module)
    candidate=dict(method='PR_DF',name='old',configuration_id='retry',M=1,key={},
                   prices=[1]*4,ready=True,needs=[],technical_recovery_only=True)
    rows=scaled.horizon_candidates([candidate],{'rpe':{'M':1},'problem':{'system':'fixture'}},
                                  {'M':[0,1,2]})
    assert [(c['configuration_id'],c['M']) for c in rows]==[('retry',1)]


def test_recovery_catalog_isolates_one_unavailable_pr_candidate(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from run_rpe_schedule_search import restore_recovery_catalog
    method='PR_DF'
    points=[dict(method=method,configuration_id=cid,L_D=1,kappa='2',delta_pf='1/2',formula='2nd')
            for cid in ('retry','broken')]
    context=dict(candidates=[],catalog={'candidates':points},reader=None,
                 facts={'fragment_count':2},expected={})
    def enumerate_ready(reader, problem, facts, catalog):
        ids={p['configuration_id'] for p in catalog['candidates']}
        if 'broken' in ids:
            raise FileNotFoundError('missing saved price source')
        return [dict(method=method,configuration_id='retry',ready=True,needs=[],prices=[1,1],signal_source='saved')]
    monkeypatch.setattr(O,'enumerate_candidates',enumerate_ready)
    comp=SimpleNamespace(install_saved_routes=lambda snapshot,routes:{method:['verified-original']})
    problem=dict(methods={method:dict(L_D_values=[1],adaptive_kappa_selected={},
                absolute_kappa_bounds=['1','4'],requested_delta_pf_values=['1/2'])},
                search={'exploratory_cost':True})
    result,routes=restore_recovery_catalog(tmp_path,tmp_path,comp,context,problem,{},
                    {(method,cid) for cid in ('retry','broken')},{})
    assert [c['configuration_id'] for c in result['candidates']]==['retry']
    assert routes=={method:['verified-original']}
    assert [r['configuration_id'] for r in result['scope_excluded']]==['broken']


def test_recovery_only_result_does_not_mark_complete_scope_or_adaptive_point():
    from types import SimpleNamespace
    from trottertracks import rpe_scope_map
    from run_rpe_schedule_search import WidthDriver
    method='PR_DF'
    row=dict(configuration_id='retry',M=0,configuration={},technical_recovery_only=True,
             best=dict(cost=2,vector=(1,1),MSE_upper=0),promising=0,
             allocations=[dict(status=O.PASS,smallest_grid_k=0)],minimum_status='EVALUATED_MINIMUM')
    results={method:dict(by_configuration=[row])}
    mapping=rpe_scope_map.build_scope_map({method:{'configuration_ids':['retry']}},[0],results=results)
    scope=mapping['methods'][method]
    assert scope['resolved']==0 and not scope['rows'][0].get('configuration_id')
    point=dict(method=method,status='REGISTERED',configuration_id='retry',family='old')
    driver=SimpleNamespace(state={'points':[point]},scaled_shots=True,
                           wide_for=lambda name:dict(adaptive_absolute_kappa=True))
    WidthDriver.update_evaluated_points(driver,{'candidates':[]},{},results)
    assert point['status']=='REGISTERED' and 'adaptive_grid_status' not in point


def test_exact_retry_still_respects_fixed_pr_domain_without_kappa_selection():
    method='PR_DF'
    rows=[dict(method=method,configuration_id=cid,key={'L_D':ld,'formula':'2nd'})
          for cid,ld in [('allowed',1),('outside-id',1),('outside-split',5)]]
    context=dict(candidates=rows,catalog={'candidates':[]},facts={'fragment_count':2})
    settings=dict(configuration_ids=['allowed','outside-split'],
                  L_D_range=dict(min=1,max_offset_from_fragment_count=0))
    scoped=O.scope_absolute_kappa(context,{'methods':{method:settings}},
                                  recovery_ids={(method,c['configuration_id']) for c in rows})
    assert [c['configuration_id'] for c in scoped['candidates']]==['allowed']
    assert {r['reason'] for r in scoped['scope_excluded']}=={
        'OUTSIDE_REQUESTED_CONFIGURATION_IDS','OUTSIDE_REQUESTED_L_D_VALUES'}


@pytest.mark.parametrize('failure,signal,expected,extra',[
    ('MemoryError: fixture',None,'TECHNICAL_MEMORY_ERROR',None),
    ('OSError: [Errno 11] temporarily unavailable',None,'TECHNICAL_ERRNO_11',None),
    ('Provider returned without diagnostic output',9,'WORKER_ABNORMAL_SIGNAL_9',None),
    ('ValueError: invalid scientific input',None,None,None),
    ('SCIENTIFIC_STOP',9,None,None),
    ('MemoryError: fixture',None,'TECHNICAL_MEMORY_ERROR','optional'),
    ('MemoryError: fixture',None,'TECHNICAL_MEMORY_ERROR','receipt'),
    ('MemoryError: fixture',None,'TECHNICAL_MEMORY_ERROR','race'),
])
def test_prep_failure_retry_classification_and_exact_live_requeue(tmp_path,monkeypatch,failure,signal,expected,extra):
    import threading
    from types import SimpleNamespace
    from trottertracks.rpe_q3_recovery import preparation_failure_retry_reason
    from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
    from trottertracks import rpe_worker_storage as storage
    part=tmp_path/'independent-search/parts/fixture';part.mkdir(parents=True)
    store=JobStore(part/'distributed/QUEUE.sqlite3');method='PREPARATION:compile';job_id='prep-test'
    source={'commit':'a'*40};spec=dict(stage='compile',provider='HCHAIN_SCOPED',source=source,outputs=['scientific/output.json'],
                                     optional_outputs=['scientific/optional.json'])
    request=dict(request_id=job_id,method='HCHAIN',route=dict(kind='preparation'),preparation=spec)
    from trottertracks.rpe_q3_store import digest
    fingerprint=dict(fixture=True)
    eligibility=dict(request_sha256=digest(request),eligible_host_ids=['local'],
                     host_fingerprints={'local':digest(fingerprint)},execution_profiles={})
    assert store.reserve(method,job_id,request,'UNLIMITED',True,eligibility=eligibility)
    owner,=store.claim('local',1,host_fingerprints={job_id:fingerprint});attempt=owner['attempt_id'];job=part/'jobs'/method/job_id
    worker=part/'worker'/job_id/attempt
    diagnostic=dict(phase='PROVIDER_RETURN',provider=spec['provider'],scientific_body_started=True,
                    returned_artifacts=0,returncode=None if signal else 1,signal=signal)
    outcome=dict(status='PREPARATION_FAILED',request_id=job_id,request_sha256=owner['request_sha256'],stage='compile',
                 source_manifest=source,artifacts={},git_bundles=[],failure_diagnostic=diagnostic,failure_summary=failure)
    write(job/'REQUEST.json',request);write(job/'OUTCOME.json',outcome)
    provider=dict(source=source,automatic_retry=False,provider_session_drained=True,
                  returncode=diagnostic['returncode'],signal=signal)
    write(job/'PREPARATION_RECEIPT.json',provider)
    write(job/'PROCESS_RETURN.json',dict(returncode=0,signal=None,automatic_retry=False))
    assert preparation_failure_retry_reason(owner,job)==expected
    write(job/'PREPARATION_RECEIPT.json',dict(provider,provider_session_drained=False))
    assert preparation_failure_retry_reason(owner,job) is None
    write(job/'PREPARATION_RECEIPT.json',provider)
    (job/'STOP.json').touch();assert preparation_failure_retry_reason(owner,job) is None;(job/'STOP.json').unlink()
    if expected is None:return
    write(worker/'OUTCOME.json',outcome);write(worker/'WORKER_STATE.json',dict(state='TRANSFERRED'))
    write(worker/'PREPARATION_RECEIPT.json',provider)
    write(worker/'PROCESS_RETURN.json',dict(returncode=0,signal=None,automatic_retry=False))
    write(worker/'ASSIGNMENT.json',dict({k:owner[k] for k in ('job_id','attempt_id','request_sha256','host_id')},request=request))
    (worker/'WORKER_PROCESS.lock').touch()
    write(part/'ROUND.json',dict(executor=dict(distributed=dict(preparation=dict(budgets=dict(compile='UNLIMITED'))))))
    # A late valid transfer supersedes an earlier UNKNOWN hold without
    # losing its diagnostic event or blocking a new retry decision.
    store.update('local',job_id,attempt,'UNKNOWN',dict(resource_released=True))
    assert store.hold_preparation_failure_retry(job_id,attempt,'ORIGINAL_UNKNOWN_HOLD')
    store.complete_hashed('local',job_id,attempt,owner['request_sha256'],'b'*64,
                          outcome_status='PREPARATION_FAILED',preparation_retry_reason=expected)
    assert 'preparation_retry_hold' not in store.row(job_id)['detail']
    with pytest.raises(ValueError,match='pending technical retry'):store.adopt(job_id)
    ctl=DistributedExecutor.__new__(DistributedExecutor);ctl.run_dir=part;ctl.store=store
    ctl.state=SimpleNamespace(approved=True,closed=False,failure=None,cv=threading.Condition(),tasks={})
    ctl.transfer_locks=[threading.Lock()];ctl.uncounted=set();ctl.preparation_holds={}
    ctl.independent_hchain_preparations={job_id}
    ctl._user_stop_requested=lambda:False;ctl.log=lambda **kw:None;restored=[];ctl._restore_task=lambda row,**kw:restored.append(row)
    assert ctl.preparation_result(job_id,materialize=False) is None
    assert not ctl.ready_preparations([job_id],wait=False,stop_requested=lambda:False)
    assert store.unsettled_hchain_preparation_ids()==[job_id]
    revision=store.preparation_completion_revision()
    assert not store.commit_preparation_failure_retry((store.row(job_id),dict(reason=expected),0,{}),1,job)
    monkeypatch.setattr(storage,'filesystem_clock',lambda p:(p.stat().st_dev,(job/'OUTCOME.json').stat().st_mtime_ns+31*10**9))
    # Active or unacknowledged worker must not be redispatched.
    write(worker/'WORKER_STATE.json',dict(state='COMPLETED_PENDING_TRANSFER'))
    ctl._recover_preparation_failures();assert store.row(job_id)['state']=='ACCEPTED'
    write(worker/'WORKER_STATE.json',dict(state='TRANSFERRED'))
    import fcntl
    with (worker/'WORKER_PROCESS.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ctl._recover_preparation_failures();assert store.row(job_id)['state']=='ACCEPTED'
    if extra=='optional':write(worker/'scientific/optional.json',dict(saved=True))
    if extra=='receipt':write(worker/'PREPARATION_RECEIPT.json',dict(provider,wall_seconds=10))
    if extra=='race':
        commit=store.commit_preparation_failure_retry
        def late_stop(*args,**kw):
            write(worker/'STOP.json',dict(outcome='late evidence'))
            return commit(*args,**kw)
        monkeypatch.setattr(store,'commit_preparation_failure_retry',late_stop)
    ctl._recover_preparation_failures()
    if extra:
        assert store.row(job_id)['state']=='ACCEPTED' and not restored
        if extra=='race':ctl._recover_preparation_failures()  # now observe the late STOP
        assert store.row(job_id)['detail']['preparation_retry_hold']
        assert ctl.ready_preparations([job_id],wait=False,stop_requested=lambda:False)==[job_id]
        assert store.preparation_completion_revision()>revision
        assert (job/'OUTCOME.json').is_file()
        return
    assert store.row(job_id)['state']=='QUEUED' and len(restored)==1
    assert store.technical_retry_charges(method)==1
    assert json.loads((job/'attempt-history'/attempt/'OUTCOME.json').read_bytes())==outcome
    assert (worker/'OUTCOME.json').is_file()
    new,=store.claim('local',1,host_fingerprints={job_id:fingerprint})
    assert new['attempt_id']!=attempt and new['request_sha256']==owner['request_sha256']


@pytest.mark.parametrize('evidence',[None,'STOP.json','OUTCOME.json','scientific/result.json','scientific/optional.json'])
def test_live_preparation_adapter_signal_retry_requires_no_saved_evidence(tmp_path,monkeypatch,evidence):
    import threading
    from types import SimpleNamespace
    from trottertracks.rpe_q3_store import digest
    from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
    from trottertracks import rpe_worker_storage as storage
    part=tmp_path/'independent-search/parts/fixture';part.mkdir(parents=True)
    store=JobStore(part/'distributed/QUEUE.sqlite3');method='PREPARATION:compile';job_id='prep-interrupted'
    spec=dict(stage='compile',provider='HCHAIN_SCOPED',source={'commit':'a'*40},outputs=['scientific/result.json'],
              optional_outputs=['scientific/optional.json'])
    request=dict(request_id=job_id,method='HCHAIN',route=dict(kind='preparation'),preparation=spec)
    fp=dict(fixture=True);eligibility=dict(request_sha256=digest(request),eligible_host_ids=['local'],
                        host_fingerprints={'local':digest(fp)},execution_profiles={})
    assert store.reserve(method,job_id,request,'UNLIMITED',True,eligibility=eligibility)
    row,=store.claim('local',1,host_fingerprints={job_id:fp});attempt=row['attempt_id']
    job=part/'jobs'/method/job_id;worker=part/'worker'/job_id/attempt
    owner=dict({k:row[k] for k in ('job_id','attempt_id','request_sha256')},allocation_dir='/fixed/token',token='token',
               pbs_job_id='fixture',clock_id='node:boot',supervisor_pid=123)
    detail=dict(resource_released=True,pbs_attempt_exit=dict(owner,session_ended=True,operator_stop=False))
    store.update('local',job_id,attempt,'UNKNOWN',detail)
    write(job/'REQUEST.json',request);write(worker/'ASSIGNMENT.json',dict(owner,request=request,host_id='local'))
    write(worker/'PBS_ATTEMPT_OWNER.json',owner);write(worker/'SUPERVISOR_STARTED.json',dict(pid=123))
    write(worker/'WORKER_STATE.json',dict(state='UNKNOWN',detail=detail))
    write(worker/'PROCESS_RETURN.json',dict(returncode=None,signal=9,automatic_retry=False))
    (worker/'WORKER_PROCESS.lock').touch()
    if evidence:write(worker/evidence,dict(scientific=True))
    write(part/'ROUND.json',dict(executor=dict(distributed=dict(preparation=dict(budgets=dict(compile='UNLIMITED'))))))
    ctl=DistributedExecutor.__new__(DistributedExecutor);ctl.run_dir=part;ctl.store=store
    ctl.state=SimpleNamespace(approved=True,closed=False,failure=None,cv=threading.Condition(),tasks={})
    ctl.transfer_locks=[threading.Lock()];ctl.uncounted=set();ctl.preparation_holds={}
    ctl._user_stop_requested=lambda:False;ctl.log=lambda **kw:None;ctl._restore_task=lambda *a,**kw:None
    assert not ctl.ready_preparations([job_id],wait=False,stop_requested=lambda:False)
    assert store.unsettled_hchain_preparation_ids()==[job_id]
    monkeypatch.setattr(storage,'filesystem_clock',lambda p:(p.stat().st_dev,(worker/'WORKER_STATE.json').stat().st_mtime_ns+31*10**9))
    ctl._recover_preparation_failures()
    if evidence:
        assert store.row(job_id)['state']=='UNKNOWN' and store.row(job_id)['detail']['preparation_retry_hold']
        store.update('local',job_id,attempt,'UNKNOWN',detail)  # late poll must not revive the held failure
        assert not store.pending_preparation_failure_retries() and (worker/evidence).is_file()
    else:
        assert store.row(job_id)['state']=='QUEUED' and store.technical_retry_charges(method)==1
        assert (worker/'PROCESS_RETURN.json').is_file()
        new,=store.claim('local',1,host_fingerprints={job_id:fp});assert new['attempt_id']!=attempt


def test_unknown_ownership_scan_does_not_block_other_receipts(tmp_path, monkeypatch):
    from trottertracks import rpe_q3_worker as worker

    _, row, directory = assignment(tmp_path)
    write(directory/'PBS_ATTEMPT_OWNER.json', dict(token='owner', attempt_id=row['attempt_id']))
    seen = []

    def child_remains(owner, *, wait):
        seen.append((owner['attempt_id'], wait))
        return True

    monkeypatch.setattr(worker.PBSAttempt, 'detached_child_remains', child_remains)
    assert worker.q3_resource_state(directory, 'UNKNOWN', row) == 'UNKNOWN'
    assert worker.q3_resource_state(directory, 'COMPLETED_PENDING_TRANSFER', row) == 'COMPLETED_PENDING_TRANSFER'
    assert seen == [(row['attempt_id'], False)]


@pytest.mark.parametrize('proof_matches', [True, False])
def test_saved_attempt_exit_proof_releases_the_slot_without_another_scan(tmp_path, monkeypatch, proof_matches):
    from types import SimpleNamespace
    from trottertracks import rpe_q3_worker as worker

    _, row, directory = assignment(tmp_path)
    owner = dict(token='owner', attempt_id=row['attempt_id'])
    write(directory/'PBS_ATTEMPT_OWNER.json', owner)
    exit_proof = dict({k: row[k] for k in worker.PBSAttempt.IDENTITY}, session_ended=True, operator_stop=True)
    if not proof_matches:
        exit_proof['attempt_id'] = 'another-attempt'
    detail = dict(reason='OPERATOR_PBS_ATTEMPT_STOP', automatic_retry=False, resource_released=True,
                  pbs_attempt_exit=exit_proof)
    write(directory/'WORKER_STATE.json', dict(state='UNKNOWN', detail=detail))
    scans = []

    def child_remains(owner, *, wait):
        scans.append(wait)
        return True

    def children_remain(owners):
        scans.append(len(owners))
        return True

    monkeypatch.setattr(worker.PBSAttempt, 'detached_child_remains', child_remains)
    monkeypatch.setattr(worker.PBSAttempt, 'detached_children_remain', children_remain)
    expected = 'EXITED' if proof_matches else 'UNKNOWN'
    assert worker.q3_resource_state(directory, 'UNKNOWN', row) == expected
    assert worker.q3_resource_state(directory, 'UNKNOWN', row, detail) == expected
    pending = worker.Worker.pending(SimpleNamespace(records={directory: row}, _terminal_resources={}))
    assert pending is (not proof_matches)
    assert scans == ([] if proof_matches else [False, False, 1])
    # An observed live supervisor still occupies the slot.
    write(directory/'WORKER_LAUNCH.json', dict(pid=123))
    monkeypatch.setattr(worker, 'process_alive', lambda pid, path: pid == 123)
    assert worker.q3_resource_state(directory, 'UNKNOWN', row, detail) == 'UNKNOWN'


def test_full_technical_q3_scan_keeps_to_about_a_tenth_of_the_time(monkeypatch):
    import time
    from types import SimpleNamespace
    from trottertracks.rpe_optimizer_concurrent import DistributedExecutor as ConcurrentExecutor
    clock = [1000.]
    monkeypatch.setattr(time, 'monotonic', lambda: clock[0])
    owner = SimpleNamespace(state=SimpleNamespace())
    ConcurrentExecutor._technical_q3_scan_done(owner, 999.9)  # a fast scan keeps the 5 s cadence
    assert owner.state.technical_q3_scan_after == 1005.
    ConcurrentExecutor._technical_q3_scan_done(owner, 994.)  # a 6 s scan waits 54 s
    assert owner.state.technical_q3_scan_after == 1054.
    ConcurrentExecutor._technical_q3_scan_done(owner, 0.)  # never more than 5 minutes
    assert owner.state.technical_q3_scan_after == 1300.
