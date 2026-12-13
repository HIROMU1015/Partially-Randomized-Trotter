"""Technical regressions for independent candidate and controller lifecycles."""
from collections import Counter, deque
from copy import deepcopy
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
from trottertracks import rpe_optimizer_concurrent as C
from trottertracks import pr_candidate_completion as P
from trottertracks import rpe_preparation_bridge as B
from trottertracks.rpe_plan_history_cache import _validation_digest_bytes
from trottertracks.rpe_width_checkpoint import PointJournal, replay
from trottertracks.rpe_scope_progress import scope_progress
from trottertracks.rpe_preparation_queue import normalize_preparation_request
from trottertracks.rpe_q3_coordinator import digest
import run_rpe_schedule_search as S


def test_preparation_price_poll_survives_sqlite_lock_and_reads_revision(tmp_path):
    from contextlib import closing
    import sqlite3
    import pytest
    from trottertracks.rpe_q3_store import JobStore

    store = JobStore(tmp_path/'queue.sqlite3')
    finished = threading.Event()
    observations = []
    with closing(sqlite3.connect(store.path, isolation_level=None)) as writer:
        writer.execute('PRAGMA journal_mode=DELETE')
        writer.execute('BEGIN EXCLUSIVE')
        writer.execute("""INSERT INTO events(job_id,event,epoch,detail)
                          VALUES ('prep-fixture','ACCEPT',0,'{}')""")

        def selector():
            assert finished.wait(3)
            return 'continued'

        def service():
            observations.append(S.preparation_price_revision(store))
            if len(observations) == 1:
                writer.commit()
            if observations[-1] == 1:
                finished.set()

        assert S.run_selector_with_service(selector, service, Mock()) == 'continued'
        assert observations[:2] == [None, 1]
        writer.execute('ALTER TABLE events RENAME TO broken_fixture')
        with pytest.raises(sqlite3.OperationalError, match='no such table'):
            S.preparation_price_revision(store)


def test_background_receipts_follow_exact_owner_even_outside_selected_wave(tmp_path):
    root=tmp_path/'run';root.mkdir();rows={}
    for job,owner in [('accepted-a','accepted-a'),('accepted-b','accepted-b'),('old-alias','other-owner')]:
        d=root/job;d.mkdir();(d/'DF_SIGNALS.DISTRIBUTED.json').write_text(json.dumps({'job_id':owner}))
        rows[job]={'request':{'preparation':dict(provider='DF_SIGNALS',controller_root=str(tmp_path),outputs=['workspace/run/'+job])}}
    bridge=B.DistributedPreparationBridge.__new__(B.DistributedPreparationBridge);bridge.root=tmp_path
    bridge.accepted_revision=0;bridge.import_received_stage=Mock(return_value=True)
    bridge.executor=SimpleNamespace(run_dir=root,store=SimpleNamespace(unadopted_preparation_successes=lambda:list(rows),row=rows.get),
        state=SimpleNamespace(cv=threading.Condition()),log=Mock())
    assert bridge.recover_accepted_stages(object())==['accepted-a','accepted-b']
    assert bridge.accepted_revision==2 and bridge.import_received_stage.call_count==2


def test_same_split_shortlist_lanes_do_not_wait_for_other_candidates(tmp_path,monkeypatch):
    from trottertracks import rpe_q3_resources
    monkeypatch.setattr(rpe_q3_resources,'controller_metadata_workers',lambda **_:2)
    comp=P.Completion.__new__(P.Completion);comp.settings={'exploratory_cost':True};comp.directory=tmp_path
    comp.stage_executor=SimpleNamespace(executor=SimpleNamespace(store=SimpleNamespace(row=lambda _:None)))
    comp.state={'records':{}};comp.lock=threading.RLock();comp.state_path=tmp_path/'STATE.json'
    barrier=threading.Barrier(2);calls=[]
    for j in ('a','b'):
        folder=tmp_path/j;folder.mkdir();comp.state['records'][j]=dict(key=j,method='PR_DF',status='READY_FOR_SEARCH',prices=None,
            configuration_id=j,configuration={'fixture':j},design={'L_D':2},request={'design':{'L_D':2}},directory=str(folder))
    comp.price_registry_digest=lambda:'same';comp.df_price_evidence_snapshot=lambda record:record['configuration_id']
    comp.initial_quote=lambda *a:{'complete':False};comp.save=lambda:None
    def price(cref,*a,**kw):
        calls.append(cref['fixture']);barrier.wait(timeout=5);raise P.PreparationWait('queued',job_id=cref['fixture'])
    comp.df_price=price;monkeypatch.setattr(P,'value',lambda x:x)
    comp.prepare_shortlist_prices({'a','b'},stop_requested=lambda:False)
    assert set(calls)=={'a','b'} and all(r['shortlist_price_attempt']['reason']=='queued' for r in comp.state['records'].values())


def test_validator_ignores_only_unreferenced_stdlib_imports():
    filename = 'rpe_optimizer_concurrent.py'
    source = (ROOT/'src/trottertracks'/filename).read_bytes()
    original = _validation_digest_bytes(filename, source)
    assert original == _validation_digest_bytes(filename, b'import csv\n'+source)
    template = b'import hashlib\nclass DistributedExecutor:\n def ingest(self):\n  return hashlib.sha256(b"input").hexdigest()\n'
    assert _validation_digest_bytes(filename, template) != _validation_digest_bytes(filename, template.replace(b'input',b'other'))
    assert _validation_digest_bytes(filename, template) != _validation_digest_bytes(filename, template.replace(b'import hashlib\n',b'import hashlib as unused\n'))


def test_independent_queue_survives_rank_change_and_explicit_prune():
    executor = C.ConcurrentExecutor.__new__(C.ConcurrentExecutor)
    executor.method = 'ARTIFICIAL'
    executor.state = SimpleNamespace(cv=threading.Condition(), tasks={})
    executor.job_dir = lambda p: Path(p['configuration_id'])
    executor._fill_standby = Mock()
    executor._enqueue_demand = Mock(return_value=True)
    executor._cancel = Mock(side_effect=lambda task, *, cancellation=None: setattr(task, 'status', 'CANCELLED'))
    def task(cid, origin='INDEPENDENT_GRID'):
        p = dict(configuration_id=cid, vector=(1,2), origin=dict(kind=origin))
        t = SimpleNamespace(view=executor, job=Path(cid), owner=(executor.method,cid), demand=False,
                            status='QUEUED', rule={'kind':'artificial'}, proposal=p)
        executor.state.tasks[t.job] = t
        return t
    first = task('previous')
    conditional = task('conditional', 'CHAIN_LOOKAHEAD_IF_PREVIOUS_PASSES')
    running = task('running');running.status='RUNNING'
    next_p = dict(configuration_id='next', vector=(2,3))
    executor.prefetch_standby(next_p, [], retain_independent=True)
    assert first.status == 'QUEUED'
    assert conditional.status == 'CANCELLED'
    executor.retire_queued_allocations({('previous',(1,2)), ('running',(1,2))})
    assert first.status == 'CANCELLED'
    assert running.status == 'RUNNING'


def test_shared_descriptor_only_serializes_unsatisfied_prerequisite():
    comp=P.Completion.__new__(P.Completion)
    comp.saved_df_descriptor=lambda request: request.get('descriptor')
    comp.parallel_pauli_preparation=lambda: True
    base=dict(method='PR_DF',design={'L_D':4})
    assert comp.preparation_dependency_key(base)==('descriptor',4)
    assert comp.preparation_dependency_key(dict(base,descriptor='fixed')) is None
    assert comp.preparation_dependency_key(dict(method='PR_PAULI')) is None


def test_persistent_cycle_keeps_owner_and_updates_batch_budget(tmp_path):
    driver=S.WidthDriver.__new__(S.WidthDriver)
    driver.work_conserving_search=True;driver.run=tmp_path;driver.log=Mock()
    executor=SimpleNamespace(state=SimpleNamespace(cv=threading.Condition(),closed=False,failure=None,
        budgets={'A':10},by_method={'A':Counter(launched=7,adopted=6)}),
        _user_stop_requested=lambda:False,finish=Mock())
    optimize=Mock()
    driver.waiting_executor=executor;driver.waiting_optimize=optimize
    cap={'A':12}; routes={'A':['new']}; expected={'a':'fixed'}
    with patch.object(S.K.CLI, 'make_executor') as factory:
        selected, selector=driver.cycle_executor(routes, expected, {}, {'executor':{'distributed':{'port':0}}},cap)
    factory.assert_not_called();executor.finish.assert_not_called()
    assert selected is executor and selector is optimize
    assert executor.routes == routes and executor.expected == expected
    assert executor.state.budgets is cap and executor.state.retain_between_cycles
    assert executor.state.cycle_metric_baseline=={'A':dict(launched=7,adopted=6)}
    assert driver.waiting_executor is None


def test_point_journal_replays_newer_state_and_ignores_incomplete_append(tmp_path):
    path=tmp_path/'POINT_PROGRESS.jsonl'
    original=dict(method='PR_DF',family='F',kappa='1',status='COMPLETION')
    state=dict(points=[deepcopy(original)])
    j=PointJournal(path,state)
    state['points'][0].update(status='REGISTERED',configuration_id='C',
                              completion=dict(key='K',status='READY_FOR_SEARCH'))
    j.record(state['points'][0])
    old=dict(points=[deepcopy(original)])
    assert replay(old,path)==1 and old['points'][0]['configuration_id']=='C'
    with path.open('ab') as f:f.write(b'{"seq":2')
    restart=PointJournal(path,old)
    old['points'][0]['evaluation_configuration_id']='CARRIER'
    restart.record(old['points'][0])
    assert replay(state,path)==2
    assert state['points'][0]['evaluation_configuration_id']=='CARRIER'
    saved={}
    restart.checkpoint(old,lambda:saved.update(deepcopy(old)))
    assert replay(saved,path)==2 and saved['points'][0]['status']=='REGISTERED'


def test_accepted_legacy_preparation_receipt_can_resume_without_retry(tmp_path):
    stage='DF_SIGNALS'
    request=normalize_preparation_request(dict(route=dict(kind='preparation'), original_contract={},
        preparation=dict(stage='signal',provider=stage,source=dict(commit='fixed',files={}),
                         command=['python','signal'],controller_root=str(tmp_path),input_hashes=[],inputs={})))
    job=request['request_id']
    row=dict(job_id=job,method='PREPARATION:signal',request=request,request_sha256=digest(request),
             state='ACCEPTED',attempt_id='ATTEMPT',completion_sha256='accepted',detail={})
    def put(path,value):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
    marker=dict(job_id=job,request=request,source='fixed')
    put(tmp_path/(stage+'.DISTRIBUTED.json'),marker)
    output=tmp_path/'jobs'/row['method']/job
    put(output/'OUTCOME.json',dict(status='PREPARATION_COMPLETE',request_id=job,request_sha256=row['request_sha256']))
    put(output/'PROCESS_RETURN.json',dict(returncode=0,signal=None))
    bridge=B.DistributedPreparationBridge(SimpleNamespace(run_dir=tmp_path,store=SimpleNamespace(row=lambda _:row)),tmp_path)
    reason=f"DISTRIBUTED_PREPARATION_OPERATIONAL_HOLD:{stage}:"+str(dict(status='HISTORICAL_INPUT_WAIT',job_id=job))
    assert bridge.recovery_evidence(tmp_path,stage,job)['action']=='IMPORT_SUCCESSFUL_STAGE'
    assert bridge.recoverable_transport(tmp_path,reason)
    (tmp_path/'STOP.json').write_text('{}')
    assert not bridge.recoverable_transport(tmp_path,reason)


def test_live_adopted_allocation_is_not_reported_as_completed_grid():
    document=dict(methods={'A':dict(rows=[dict(coordinates={'M':12},status='EVALUATION_WAITING',
                    evaluation_configuration_id='cfg')])})
    obs={'cfg':dict(q3_horizons={12:{'EVALUATION_COMPLETED':1}})}
    summary=scope_progress(document,observations=obs)
    assert summary['A']['live_counts']=={'EVALUATION_PARTIAL':1}


def make_width_fixture(names, completion):
    driver=S.WidthDriver.__new__(S.WidthDriver)
    driver.work_conserving_search=True;driver.methods=['PR_DF']
    driver.wide=dict(per_decision=4);driver.a=SimpleNamespace(plan_only=False)
    driver.spec=dict(science_approved=True,candidate_completion=dict(parallel=2))
    driver.log=Mock();driver.check_completed_configuration=lambda *args:None
    driver.state=dict(cycle=1, families={name:dict(L_D=4,requested_delta_pf={'numerator':1,'denominator':1})
                       for name in names}, points=[dict(method='PR_DF',family=name,kappa='1',
                           status='COMPLETION',completion_request=dict(family=name)) for name in names])
    driver.completion_api=lambda:completion
    return driver


def test_same_split_independent_candidates_run_concurrently():
    barrier=threading.Barrier(2)
    class Completion:
        def preparation_dependency_key(self, request):return None
        def complete(self, request):
            barrier.wait(timeout=5)
            name=request['family']
            return dict(status='READY_FOR_SEARCH',key=name,configuration_id=name)
    driver=make_width_fixture(['a','b'],Completion())
    seen=[]
    driver.complete_points(announce_ready=lambda _,record:seen.append(record['key']),continuous=True)
    assert set(seen)=={'a','b'}


def test_late_preparation_enters_the_current_wave_with_an_active_peer():
    peer_started = threading.Event()
    late_finished = threading.Event()

    class Completion:
        def preparation_dependency_key(self, request):
            return None

        def complete(self, request):
            name = request['family']
            if name == 'peer':
                peer_started.set()
                assert late_finished.wait(5), 'Late candidate did not enter the open wave'
            else:
                late_finished.set()
            return dict(status='READY_FOR_SEARCH', key=name, configuration_id=name)

    driver = make_width_fixture(['peer','late'], Completion())
    late = driver.state['points'].pop()
    seen = []

    def refresh():
        if not peer_started.is_set():
            return [], True
        driver.state['points'].append(late)
        return [late], False

    driver.complete_points(announce_ready=lambda _, record:seen.append(record['key']),
                           continuous=True, refresh_candidates=refresh)
    assert set(seen) == {'peer','late'}
    assert driver.state['preparation_wave']['dispatched'] == {'PR_DF':2}


def test_late_width_plan_uses_remaining_allowance_and_saves_before_publication():
    driver = make_width_fixture([], object())
    driver.wide.update(adaptive_absolute_kappa=True, per_decision=2)
    driver.widths = {'PR_DF':[]}
    driver.spec['science_approved'] = True
    driver.problem = {'methods':{'PR_DF':{}}, 'search':{}}
    driver.state['history'] = []
    driver.scaled_shots = True
    for name in ('original','ready','next'):
        driver.state['families'][name] = dict(method='PR_DF', L_D=4, formula='2nd', K=2,
            requested_delta_pf='1', status='FAMILY_PREPARATION_PENDING' if name == 'next' else 'READY_METADATA')
    problem = driver.batch_problem()
    def checkpoint():
        assert len(driver.state['points']) == 1
        assert 'ready' not in problem['methods']['PR_DF']['adaptive_kappa_selected']

    driver.save = Mock(side_effect=checkpoint)
    previously_ready = {'original'}
    selected = [dict(family='original', kappa=1)]
    late = driver.prepare_late_families(problem, previously_ready, selected)
    assert [(p['family'],p['kappa']) for p in late] == [('ready','1')]
    assert problem['methods']['PR_DF']['adaptive_kappa_selected'] == {'ready':['1']}
    assert len(selected) == 2
    driver.state['families']['next']['status'] = 'READY_METADATA'
    assert driver.prepare_late_families(problem, previously_ready, selected) == []
    driver.save.assert_called_once()


def test_independent_adaptive_plan_streams_initial_points_without_expanding_refinement(monkeypatch):
    monkeypatch.setenv('RPE_PBS_INDEPENDENT_PREPARATION', '1')
    driver = make_width_fixture([], object())
    driver.rule_stop = driver.live_ready_refill = True
    driver.wide = dict(adaptive_absolute_kappa=True, per_decision=2)
    driver.spec.update(executor=dict(distributed=dict(preparation={'enabled': True})),
                       max_new_q3_per_method={'PR_DF': 'UNLIMITED'})
    driver.state.update(history=[], families={
        name: dict(method='PR_DF', L_D=ld, formula='2nd', K=2, requested_delta_pf='1',
                   status='READY_METADATA') for name, ld in [('a', 1), ('b', 2), ('c', 3)]})
    driver.state['points'] = [
        dict(method='PR_DF', family='b', kappa='2', status='HELD', reason='FIXED_HOLD'),
        *(dict(method='PR_DF', family='c', kappa=str(k), status='EVALUATED',
               adaptive_grid_status='FEASIBLE', best=10-k) for k in (1, 2, 4)),
    ]
    original = deepcopy(driver.state)

    driver.spec['max_new_q3_per_method']['PR_DF'] = 3
    bounded, _ = driver.plan()
    assert [(p['family'], p['kappa']) for p in bounded] == [('a', 1), ('b', 1)]

    driver.state = original
    driver.spec['max_new_q3_per_method']['PR_DF'] = 'UNLIMITED'
    proposals, _ = driver.plan()
    assert proposals[:2] == bounded
    assert [(p['family'], p['kappa']) for p in proposals] == [
        ('a', 1), ('b', 1), ('a', 2), ('b', 4), ('a', 4),
    ]
    assert {p['reason'] for p in proposals} == {'INITIAL_ABSOLUTE_KAPPA'}
    assert driver.state['points'][0]['reason'] == 'FIXED_HOLD'
    assert driver.wide['per_decision'] == 2
    resumed, _ = driver.plan()
    assert not any(p['reason'] == 'INITIAL_ABSOLUTE_KAPPA' for p in resumed)


def test_accepted_return_reenters_same_wave_while_peer_is_still_running():
    from contextlib import nullcontext
    peer=threading.Event()
    job='prep-'+'a'*24
    store=SimpleNamespace(_connection=lambda:nullcontext(SimpleNamespace(execute=lambda _:SimpleNamespace(fetchone=lambda:(1,)))),
        row=lambda _:dict(state='ACCEPTED',attempt_id='attempt',completion_sha256='receipt'))
    class Completion:
        stage_executor=SimpleNamespace(executor=SimpleNamespace(store=store))
        state={'records':{}}
        calls=Counter()
        def preparation_dependency_key(self, request):return None
        def recoverable_transport(self, record):return True
        def complete(self, request):
            name=request['family'];self.calls[name]+=1
            if name=='peer':
                assert peer.wait(5), 'Recovered receipt did not reenter while peer ran'
            elif self.calls[name]==1:
                record=dict(status='WAITING_DISTRIBUTED_PREPARATION',key=name,
                            preparation_recovery=dict(job_id=job),reason='old wait')
                self.state['records'][name]=record
                return record
            else:
                peer.set()
            return dict(status='READY_FOR_SEARCH',key=name,configuration_id=name)
    comp=Completion()
    driver=make_width_fixture(['recovered','peer'],comp)
    seen=[]
    driver.complete_points(announce_ready=lambda _,record:seen.append(record['key']),continuous=True)
    assert set(seen)=={'recovered','peer'}
    assert comp.calls=={'recovered':2,'peer':1}


def test_real_queue_can_dispatch_while_planner_advances_cycle(tmp_path):
    import subprocess
    from fractions import Fraction
    source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    run=tmp_path/'run'
    route=dict(kind='artificial',interpreter=sys.executable,configuration_ids='*',
               artificial=dict(weights=[1,1],scale='1/1000',tau='1'))
    routes={'PR_PAULI':[route]}
    problem=dict(accuracy=dict(e=1),target=dict(energy_ha=0),rpe=dict(M=1))
    ex=C.DistributedExecutor(ROOT,run,routes,{},problem,optimizer_source=source,
        max_concurrent=2,budgets={'PR_PAULI':4},distributed=dict(port=0,affinity_wait_seconds=0,
        work_conserving_search=True))
    def proposal(name):
        return dict(configuration_id=name,vector=(1,1,1,1),cost=Fraction(4),origin=dict(kind='ARTIFICIAL'))
    try:
        first=ex.for_method('PR_PAULI')._enqueue(proposal('first'),demand=True)
        second=ex.for_method('PR_PAULI')._enqueue(proposal('second'),demand=True)
        poll=dict(host_id='worker',slots=1,cached_prefixes=[],source_sha=source)
        assigned,=ex.rpc('/v1/poll',poll)['assignments']
        assert assigned['job_id']==first.job.name
        driver=S.WidthDriver.__new__(S.WidthDriver)
        driver.work_conserving_search=True;driver.run=run;driver.log=Mock()
        driver.waiting_executor=ex;driver.waiting_optimize=Mock()
        choose,_=driver.cycle_executor(routes,{},problem,{'executor':{'distributed':{'port':0}}},{'PR_PAULI':6})
        assert choose is ex
        assert ex.store.row(first.job.name)['attempt_id']==assigned['attempt_id']
        assert ex.store.row(second.job.name)['state']=='QUEUED'
        third=ex.for_method('PR_PAULI')._enqueue(proposal('third'),demand=True)
        next_poll=dict(poll,host_id='other')
        another,=ex.rpc('/v1/poll',next_poll)['assignments']
        assert another['job_id'] in (second.job.name,third.job.name)
        assert another['job_id']!=assigned['job_id']
        # Repeated cycles release obsolete in-memory views, not durable jobs.
        disposable=ex.for_method('PR_PAULI')._enqueue(proposal('disposable'),demand=True)
        with ex.state.cv:
            ex._cancel(disposable)
        ex.advance_cycle()
        assert disposable.job not in ex.state.tasks
        assert ex.store.row(disposable.job.name)['state']=='CANCELLED'
        assert ex.store.row(first.job.name)['attempt_id']==assigned['attempt_id']
    finally:
        # The fixture deliberately owns no actual scientific child.
        with ex.state.cv:
            for task in ex.state.tasks.values():
                if task.status=='RUNNING':
                    task.status='DONE';task.event.set()
            ex.state.active=0
            ex.state.cv.notify_all()
        ex.finish()


def test_verified_pre_body_failure_retries_once_for_any_provider(tmp_path):
    stage='PF_AUDIT'
    request=normalize_preparation_request(dict(route=dict(kind='preparation'), original_contract={},
        preparation=dict(stage='audit',provider=stage,source=dict(commit='fixed',files={}),
                         command=['python','audit'],controller_root=str(tmp_path),input_hashes=[],inputs={})))
    job=request['request_id']
    row=dict(job_id=job,method='PREPARATION:audit',request=request,request_sha256=digest(request),
             state='ACCEPTED',attempt_id='ATTEMPT',completion_sha256='accepted',detail={'outcome_status':'PREPARATION_FAILED'})
    def put(path,value):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
    marker=dict(job_id=job,request=request,source='fixed')
    put(tmp_path/(stage+'.DISTRIBUTED.json'),marker)
    output=tmp_path/'jobs'/row['method']/job
    put(output/'OUTCOME.json',dict(status='PREPARATION_FAILED',request_id=job,request_sha256=row['request_sha256'],
        artifacts={},workspace_error=dict(step='fixed workspace load',scientific_body_started=False)))
    put(output/'PROCESS_RETURN.json',dict(returncode=2,signal=None))
    bridge=B.DistributedPreparationBridge(SimpleNamespace(run_dir=tmp_path,store=SimpleNamespace(row=lambda _:row),
        _user_stop_requested=lambda:False),tmp_path,approved=True)
    replacement=bridge._transport_repair(tmp_path,stage,marker)
    assert replacement['request']['preparation']['supersedes_preparation']['job_id']==job
    assert replacement['request']['preparation']['source']==request['preparation']['source']
    assert replacement['request']['preparation']['command']==request['preparation']['command']
    (tmp_path/'STOP.json').write_text('{}')
    assert bridge._transport_repair(tmp_path,stage,marker) is None


def test_legacy_validator_cache_reuses_only_verified_original_source(tmp_path):
    from trottertracks.rpe_plan_history_cache import _same_validator
    name='rpe_optimizer_concurrent.py'
    old=tmp_path/'old'/'trottertracks'/name
    new=tmp_path/'new'/'trottertracks'/name
    old.parent.mkdir(parents=True);new.parent.mkdir(parents=True)
    source=b"import hashlib\nclass DistributedExecutor:\n def ingest(self):\n  return 1\n"
    old.write_bytes(source)
    updated=source.replace(b"import hashlib\n",b"import threading\n")
    new.write_bytes(updated)
    previous={str(old):_validation_digest_bytes(name,source,prune_imports=False)}
    current={str(new):_validation_digest_bytes(name,updated)}
    assert _same_validator(previous,current)
    new.write_bytes(updated.replace(b"return 1", b"return 2"))
    changed={str(new):_validation_digest_bytes(name,new.read_bytes())}
    assert not _same_validator(previous,changed)
    old.write_bytes(source.replace(b"return 1",b"return 3"))
    assert not _same_validator(previous,current)


def test_only_relocated_host_proof_becomes_stale():
    from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
    ex=object.__new__(DistributedExecutor)
    ex.distributed={'host_transport_paths':{'wsl':{'/old/source':'/flat/source'}}}
    old={'execution_profiles':{'wsl':{'route_views':{'commit':'/old/source'}},'local':{'root':'/old/source'}}}
    new={'execution_profiles':{'wsl':{'route_views':{'commit':'/flat/source'}}}}
    assert ex._relocated_host_profile('wsl',old)
    assert not ex._relocated_host_profile('local',old)
    assert not ex._relocated_host_profile('wsl',new)
    assert not ex._relocated_host_profile('wsl',None)


def test_resume_reuses_current_durable_live_eligibility_but_not_changed_policy():
    from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
    from trottertracks.rpe_q3_coordinator import digest
    from trottertracks.rpe_q3_store import JobStore
    from unittest.mock import Mock
    ex=object.__new__(DistributedExecutor);ex.source_manifest={'commit':'fixed'};ex.store=JobStore.__new__(JobStore)
    ex._eligibility_for=Mock(return_value={'rechecked':True})
    req={'route':{'kind':'real'}};sha=digest(req)
    decision={'request_sha256':sha,'source_manifest_sha256':digest(ex.source_manifest),'input_hashes':[],
              'eligible_host_ids':['host'],'host_fingerprints':{'host':'fixed'},'decision_sha256':'old'}
    row={'request':req,'request_sha256':sha,'eligibility':decision,'job_id':'q','detail':{}}
    policy={'schema':'RPE_Q3_HOST_ELIGIBILITY_V1','jobs':{}}
    assert ex._restore_queued_eligibility(row,policy) is decision
    ex._eligibility_for.assert_not_called()
    policy['jobs']['q']={'decision_sha256':'new'}
    assert ex._restore_queued_eligibility(row,policy)=={'rechecked':True}
    ex._eligibility_for.assert_called_once()


@pytest.mark.parametrize('kind,method,profile_key',[
    ('hchain_scoped_q3','PR_DF','prefix_cache_directory'),
    ('pf_b_pf6','TRUNCATED_PF','adapter_root'),
])
def test_resume_profile_change_keeps_reservation_and_refreshes_without_slots(tmp_path,kind,method,profile_key):
    from threading import Condition
    from types import SimpleNamespace
    from unittest.mock import patch, Mock
    from trottertracks import rpe_host_profiles
    from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
    from trottertracks.rpe_q3_store import JobStore, digest
    ex=object.__new__(DistributedExecutor);ex.source_manifest={'commit':'fixed'}
    ex.store=JobStore(tmp_path/'QUEUE.sqlite3');ex.run_dir=tmp_path
    ex.resume_q3_rechecks={};ex.eligibility_holds={}
    request={'request_id':'q','method':method,'route':{'kind':kind}}
    old_profile={'host_id':'local',profile_key:'/old'}
    new_profile={'host_id':'local',profile_key:'/new'}
    old_facts={'old':True};new_facts={'new':True}
    prior={'request_sha256':digest(request),'source_manifest_sha256':digest(ex.source_manifest),
        'input_hashes':[],'eligible_host_ids':['local'],'host_fingerprints':{'local':digest(old_facts)},
        'execution_profiles':{'local':old_profile},'decision_sha256':'prior'}
    assert ex.store.reserve(method,'q',request,1,True,eligibility=prior)
    policy={'schema':'RPE_Q3_HOST_ELIGIBILITY_V1','jobs':{}}
    if kind == 'pf_b_pf6':
        # A stale request-specific policy must not replace the empty proof.
        policy['jobs']['q']={'decision_sha256':'prior'}
    ex.distributed={'host_eligibility':policy,'local_worker':new_profile,'live_q3_readiness':True,
                    'independent_local_search':True,'execution_hosts':['local']}
    def not_yet_checked(request,job,result,**kwargs):
        assert kwargs['previous'] is None and kwargs['blocking'] is False
        return result
    with patch.object(rpe_host_profiles,'select_host_profile',return_value=new_profile), \
         patch.object(ex,'_live_eligibility',side_effect=not_yet_checked):
        row=ex._restore_queued_row(ex.store.row('q'),policy)
    assert row['state']=='QUEUED' and row['attempt_id'] is None
    assert ex.store.counts(method)==1 and list(ex.resume_q3_rechecks)==['q']
    assert not ex.store.claim('local',1,host_fingerprints={'q':old_facts})
    task=SimpleNamespace(status='QUEUED',supply_hosts=frozenset())
    ex.state=SimpleNamespace(cv=Condition(),closed=False,tasks={tmp_path/'jobs'/method/'q':task})
    ex._user_stop_requested=Mock(return_value=False)
    ex._host_readiness_limit=Mock(return_value=1)
    ex._live_readiness_has_room=Mock(return_value=True)
    ex._fits_host_walltime=Mock(return_value=True)
    ready=dict(prior,execution_profiles={'local':new_profile},host_fingerprints={'local':digest(new_facts)})
    ex._live_eligibility=Mock(side_effect=[row['eligibility'],ready])
    # Refresh does not depend on free scientific slots or stale host proof.
    ex._refresh_resume_q3_rechecks('local')
    assert ex.store.row('q')['state']=='QUEUED' and 'q' in ex.resume_q3_rechecks
    ex._refresh_resume_q3_rechecks('local')
    assert ex._live_eligibility.call_args.kwargs==dict(blocking=False,previous=None,host='local',prefetch=True)
    assert not ex.resume_q3_rechecks and task.supply_hosts==frozenset({'local'})
    assert not ex.store.claim('local',1,host_fingerprints={'q':old_facts})
    assert ex.store.claim('local',1,host_fingerprints={'q':new_facts})[0]['job_id']=='q'


def test_fixed_git_locator_reuse_does_not_share_mutable_values(monkeypatch):
    from trottertracks import pr_candidate_completion as P
    from unittest.mock import Mock
    P._fixed_json_locator.cache_clear()
    git=Mock(return_value=b'{"nested":{"x":1}}')
    monkeypatch.setattr(P.subprocess,'check_output',git)
    locator={'commit':'a'*40,'path':'fixed.json','selector':['nested']}
    P.value(locator)['x']=2
    assert P.value(locator)=={'x':1} and git.call_count==1
    P.value(dict(locator,commit='HEAD'));P.value(dict(locator,commit='HEAD'))
    assert git.call_count==3
    P._fixed_json_locator.cache_clear()


def test_resume_publication_skips_only_intact_hardlinks(tmp_path, monkeypatch):
    from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
    from trottertracks import rpe_q3_coordinator as Q
    from unittest.mock import Mock
    ex=object.__new__(DistributedExecutor);ex.run_dir=tmp_path
    row={'job_id':'q','method':'METHOD','attempt_id':'a','state':'ACCEPTED'}
    stage=tmp_path/'distributed/transfers/q/a';stage.mkdir(parents=True)
    for name in ('OUTCOME.json','PROCESS_RETURN.json','raw.json'):(stage/name).write_text('{}')
    job=tmp_path/'jobs/METHOD/q';Q.publish_staged_files(stage,job)
    repair=Mock(wraps=Q.publish_staged_files);monkeypatch.setattr(Q,'publish_staged_files',repair)
    ex._publish_transfer(row,startup=True);repair.assert_not_called()
    (job/'raw.json').unlink();ex._publish_transfer(row,startup=True);repair.assert_called_once()
    assert (job/'raw.json').samefile(stage/'raw.json')


def test_exact_checkpoint_encoding_reuses_the_previous_snapshot(monkeypatch):
    from fractions import Fraction
    from trottertracks import rpe_method_optimizer as optimizer

    ordinary = Fraction(10**1000 - 1)
    long = Fraction(-1, 10**1000)
    other = Fraction(1, 10**1000 + 1)
    cache = {}
    display = Mock(wraps=optimizer.display)
    monkeypatch.setattr(optimizer, 'display', display)
    first = optimizer.jsonable([ordinary, long, long], fraction_cache=cache)
    assert first[0]['numerator'] == ordinary.numerator
    assert first[1] == first[2] == dict(numerator='-1', denominator=str(long.denominator), display='-0.00')
    assert display.call_count == 2

    first[1]['display'] = 'changed by caller'
    second = optimizer.jsonable([long, other], fraction_cache=cache)
    assert second[0]['display'] == '-0.00'
    assert display.call_count == 3
    optimizer.jsonable([other], fraction_cache=cache)
    assert set(cache) == {(other.numerator, other.denominator)}


def test_replayable_scope_wait_does_not_block_width_planning(tmp_path, monkeypatch):
    import os
    from trottertracks import rpe_pbs_attempt_control

    driver = S.WidthDriver.__new__(S.WidthDriver)
    driver.run, driver.spec, driver.scaled_shots = tmp_path, {}, True
    driver.start_report = Mock(side_effect=lambda snapshot: snapshot.close())
    driver.finish_report = Mock()
    driver.report_cli = Mock()
    (tmp_path/'distributed').mkdir()
    (tmp_path/'distributed/ENDPOINT.json').write_text(json.dumps(dict(pid=os.getpid())))
    monkeypatch.setattr(rpe_pbs_attempt_control, 'controller_rollover_part', lambda: tmp_path)
    monkeypatch.setattr(S.K.CLI, 'head', lambda: 'synthetic')
    writer = Mock()
    monkeypatch.setattr(S, 'write_width_report', writer)
    methods = {'A': dict(stop_reason='UNRESOLVED_SCALED_SCOPE', new_calls=0, execution_holds=[],
                         scaled_shots=dict(scope_wait_is_replayable=True))}
    (tmp_path/'ROUND_RESULT.json').write_text(json.dumps(dict(methods=methods)))
    driver.report(methods)
    driver.start_report.assert_called_once()
    writer.assert_not_called()

    methods['A']['scaled_shots']['technical_recovery'] = ['held attempt']
    driver.report(methods)
    writer.assert_called_once()


def test_history_journal_compacts_snapshot_and_preserves_interrupted_branch(tmp_path):
    import pytest
    from trottertracks.rpe_width_checkpoint import HistoryJournal
    from copy import deepcopy
    path=tmp_path/'KAPPA_HISTORY.jsonl'
    state={'history':[{'cycle':i,'decisions':[i]} for i in range(100)]}
    expected=deepcopy(state['history'])
    saves=[]
    js=HistoryJournal(path,state)
    js.checkpoint(state,lambda v:saves.append(deepcopy(v)))
    assert state['history']==expected[-1:] and state['history_archive']['count']==100
    assert js.full_history(state)==expected
    old=deepcopy(state)
    state['history'].append({'cycle':100,'interrupted':True})
    def interrupted(data): raise OSError('artificial snapshot interruption')
    with pytest.raises(OSError):js.checkpoint(state,interrupted)
    reopened=HistoryJournal(path,old)
    assert reopened.full_history(old)==expected
    old['history'].append({'cycle':100,'recovered':True})
    reopened.checkpoint(old,lambda v:saves.append(deepcopy(v)))
    assert reopened.full_history(old)==expected+[{'cycle':100,'recovered':True}]
    assert len(path.read_text().splitlines())==102


def test_completion_save_reuses_identical_encoding_and_detects_external_replacement(tmp_path):
    comp=P.Completion.__new__(P.Completion)
    comp.lock=threading.RLock();comp.state_path=tmp_path/'STATE.json';comp.state={'records':{'a':{'status':'READY'}}}
    comp.save();first=comp.state_path.stat().st_ino
    comp.save();assert comp.state_path.stat().st_ino==first
    comp.state_path.write_text('{}')
    comp.save();assert json.loads(comp.state_path.read_text())==comp.state
    comp.state['records']['a']['status']='HELD';comp.save()
    assert json.loads(comp.state_path.read_text())==comp.state


def test_fixed_locator_cache_keeps_small_history_beyond_old_lru_count(monkeypatch):
    calls=[];P._fixed_json_locator.cache_clear()
    try:
        monkeypatch.setattr(P.subprocess,'check_output',lambda command,**kw:calls.append(command) or b'{"fixture":1}')
        commit='a'*40
        for i in range(600):P._fixed_json_locator('/fixture',commit,str(i))
        for i in range(600):P._fixed_json_locator('/fixture',commit,str(i))
        assert len(calls)==600
    finally:P._fixed_json_locator.cache_clear()


def test_externalized_family_metadata_checkpoint_restores_exact_values(tmp_path):
    from trottertracks.rpe_width_checkpoint import externalize_family_metadata,hydrate_family_metadata
    import pytest
    state={'families':{'a':{'status':'READY_METADATA','configuration':{'payload':'x'*1000},'template':[1,2]},
                       'b':{'status':'HELD','configuration':{'payload':'hold'}}},'cycle':1}
    compact=externalize_family_metadata(state,tmp_path)
    assert compact['families']['a']['configuration']!=state['families']['a']['configuration']
    assert hydrate_family_metadata(compact,tmp_path)==state
    key=compact['families']['a']['configuration']['family_metadata_sha256']
    (tmp_path/'FAMILY_STATIC'/f'{key}.json').write_text('{}')
    with pytest.raises(ValueError,match='digest differs'):hydrate_family_metadata(compact,tmp_path)


def test_new_compact_checkpoint_schema_is_explicit_and_old_format_readable(tmp_path):
    from trottertracks.rpe_width_checkpoint import externalize_family_metadata,hydrate_family_metadata
    import pytest
    state={'schema':'RPE_REQUESTED_WIDTH_SCHEDULE_STATE_V1','families':{'a':{'status':'READY_METADATA','configuration':{'fixed':1}}}}
    old=externalize_family_metadata(state,tmp_path,new_schema=False)
    new=externalize_family_metadata(state,tmp_path)
    assert new['schema']=='RPE_REQUESTED_WIDTH_SCHEDULE_STATE_V2'
    assert old['schema']==state['schema']
    assert hydrate_family_metadata(new,tmp_path)==hydrate_family_metadata(old,tmp_path)==state
    new.pop('family_metadata_storage')
    with pytest.raises(ValueError,match='V2 family metadata layout'):hydrate_family_metadata(new,tmp_path)


def test_repeated_preparation_failure_refreshes_timer_without_rewriting_request(tmp_path):
    from trottertracks.rpe_q3_store import JobStore
    from trottertracks.rpe_preparation_artifacts import read_preparation_readiness
    ex=C.DistributedExecutor.__new__(C.DistributedExecutor);ex.state=SimpleNamespace(cv=threading.Condition())
    ex.store=JobStore(tmp_path/'QUEUE.sqlite3');ex.hosts={'worker':{'poll_started':1}}
    ex._preparation_probe_targets=lambda:['worker'];ex._user_stop_requested=lambda:False
    ex._preparation_probe_hold=lambda _:None;ex.preparation_holds={};ex.log=Mock()
    record={'request':{'preparation':{'stage':'fixture','payload':'x'*50000}},'failures':{},
            'decision':{'eligible_host_ids':[],'host_fingerprints':{},'execution_profiles':{},'reasons':[]}}
    ex.preparation_pending={'job':record}
    with patch.object(ex.store,'save_preparation_readiness',wraps=ex.store.save_preparation_readiness) as save:
        ex._refresh_pending_preparation('worker',{'job':(record,None,'same error')},poll_started=1)
        assert save.call_count==1
        before=read_preparation_readiness(tmp_path)['job']
        record['failure_epochs']['worker']-=61
        ex._refresh_pending_preparation('worker',{'job':(record,None,'same error')},poll_started=1)
        assert save.call_count==1 and record['failure_epochs']['worker']>=before['failure_epochs']['worker']
        assert read_preparation_readiness(tmp_path)['job']==before
        ex._refresh_pending_preparation('worker',{'job':(record,None,'changed error')},poll_started=1)
        assert save.call_count==2
        assert read_preparation_readiness(tmp_path)['job']['failures']=={'worker':'changed error'}


def test_startup_publications_are_checked_concurrently_and_only_intact_ones_skip(tmp_path, monkeypatch):
    from trottertracks.rpe_optimizer_concurrent import DistributedExecutor, STARTUP_PUBLICATION_WORKERS
    from trottertracks import rpe_q3_coordinator as Q
    from unittest.mock import Mock
    ex=object.__new__(DistributedExecutor);ex.run_dir=tmp_path
    rows=[]
    for index in range(2*STARTUP_PUBLICATION_WORKERS+3):
        row={'job_id':f'q{index:03d}','method':'METHOD','attempt_id':'a','state':'ACCEPTED'}
        stage=tmp_path/'distributed/transfers'/row['job_id']/'a';stage.mkdir(parents=True)
        for name in ('OUTCOME.json','PROCESS_RETURN.json','raw.json'):(stage/name).write_text('{}')
        Q.publish_staged_files(stage,tmp_path/'jobs/METHOD'/row['job_id'])
        rows.append(row)
    broken=rows[5];(tmp_path/'jobs/METHOD'/broken['job_id']/'raw.json').unlink()
    missing=rows[7];(tmp_path/'jobs/METHOD'/missing['job_id']/'OUTCOME.json').unlink()
    repair=Mock(wraps=Q.publish_staged_files);monkeypatch.setattr(Q,'publish_staged_files',repair)
    settled=ex._settled_startup_publications(rows)
    assert settled=={(r['job_id'],'a') for r in rows if r not in (broken,missing)}
    repair.assert_not_called()
    assert ex._settled_startup_publications(rows[:STARTUP_PUBLICATION_WORKERS])==set()  # small: serial path
    ex._publish_transfer(broken,startup=True);repair.assert_called_once()
    assert (tmp_path/'jobs/METHOD'/broken['job_id']/'raw.json').samefile(tmp_path/'distributed/transfers'/broken['job_id']/'a/raw.json')
