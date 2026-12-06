"""Synthetic tests: no numerical science or circuit compilation."""
from contextlib import nullcontext
from fractions import Fraction
from types import SimpleNamespace
import json
import pytest


import run_rpe_hchain_round as runner
from trottertracks import rpe_scaled_shots as scaled
from trottertracks import rpe_method_optimizer as optimizer


def request(stage, *targets, **fields):
    return {'preparation': dict(stage=stage, command=['--targets', json.dumps(targets)],
                                outputs=[f'prices/{cid}-{i}.json' for cid,i in targets], **fields)}


def test_only_wholly_obsolete_unowned_batches_retire_and_reopen(tmp_path):
    requests = {
        'obsolete': request('audit', ('old', 0)),
        'mixed': request('audit', ('old', 1), ('needed', 0)),
        'readiness': request('compile', ('old', 2)),
        'restored': request('compile', ('old', 3)),
        'running': request('audit', ('old', 4)),
        'owned': request('audit', ('old', 5)),
        'held': request('audit', ('old', 6)),
        'retry': request('audit', ('old', 7), supersedes_preparation={'job_id':'original'}),
        'race': request('audit', ('old', 8)),
        'accepted': request('audit', ('old', 9)),
        'duplicate': request('audit', ('old', 0), ('needed', 1)),
        'signal': request('signal', ('old', 10)),
        'cancelled': request('audit', ('old', 11)),
    }
    states = {job:dict(state='QUEUED',method='PREPARATION:'+r['preparation']['stage'],
                       attempt_id=None,detail={}) for job,r in requests.items() if job!='readiness'}
    states['running'].update(state='RUNNING',attempt_id='attempt')
    states['owned'].update(attempt_id='attempt')
    states['held']['detail']['prelaunch_recovery']=True
    states['accepted'].update(state='ACCEPTED',attempt_id='attempt')
    states['cancelled'].update(state='CANCELLED')
    tasks = {tmp_path/'jobs'/v['method']/job:SimpleNamespace(job=job,status=v['state'])
             for job,v in states.items() if job not in ('restored','race')}
    cancelled=[];discarded=[];logs=[]
    def cancel(method, job, *, cancellation):
        assert method==states[job]['method']
        if job=='race':return False  # the durable row did not confirm retirement
        states[job].update(state='CANCELLED')
        cancelled.append((job,cancellation['reason']))
        return True
    def task_cancel(task,*,cancellation):
        cancel(states[task.job]['method'],task.job,cancellation=cancellation)
        task.status='CANCELLED'
    executor=SimpleNamespace(state=SimpleNamespace(cv=nullcontext(),tasks=tasks),run_dir=tmp_path,
        store=SimpleNamespace(row=states.get,cancel=cancel),
        discard_pending_preparation=discarded.append,_cancel=task_cancel,
        log=lambda **event:logs.append(event))
    pending=set(requests)
    seen=set().union(*(runner.price_probe_keys(r) for r in requests.values()))
    retired=runner.retire_pruned_batches(executor,pending,requests,{'old'},seen=seen,
                                        reason='H2_MATCHED_PRICE_COST_FLOOR')
    assert retired=={'obsolete','readiness','restored','cancelled'}
    assert set(discarded)==retired and all(v['event']=='HCHAIN_PRICE_PRUNED' for v in logs)
    assert dict(cancelled)=={'obsolete':'H2_MATCHED_PRICE_COST_FLOOR',
                             'restored':'H2_MATCHED_PRICE_COST_FLOOR'}
    assert pending==set(requests)-retired
    assert ('audit','old',0) in seen  # still watched by mixed duplicate
    assert ('compile','old',2) not in seen and ('compile','old',3) not in seen
    assert ('audit','old',11) not in seen
    assert ('audit','old',5) in seen and ('audit','old',7) in seen and ('audit','old',8) in seen


def test_method_cost_limit_reports_verified_change_and_invalidation():
    calls=[]
    cutoff=scaled.MethodCostCutoff('PR_DF',dict(scaled_shots={'h2_mk_expansion':True}),True,
        {'cost':Fraction(100),'retain_adaptive_frontier':True},
        on_method_cost_limit=lambda method,limit:calls.append((method,limit)))
    candidate=dict(method='PR_DF',M=1,prices=[1]*4,price_status='SOURCE_BOUND_HCHAIN_PRICES')
    row=dict(status=optimizer.PASS,smallest_grid_k=0,cost=Fraction(50))
    groups={'g':dict(candidate=candidate,rows=[row])}
    cutoff.refresh(groups)
    assert calls==[('PR_DF',Fraction(50))]
    cutoff.refresh(groups)
    assert len(calls)==1
    row['conflicting_results']=True
    cutoff.invalidate()
    cutoff.refresh(groups)
    assert calls[-1]==('PR_DF',Fraction(100))


def test_restored_readiness_and_durable_reservation_reopen_same_identity(tmp_path):
    from trottertracks.rpe_q3_store import JobStore
    store = JobStore(tmp_path / 'queue.sqlite3')
    req = request('audit', ('old', 0))
    req.update(request_id='durable', artificial=True, original_contract={'scope_owner':'run'})
    waiting_req = request('compile', ('old', 1))
    waiting_req.update(request_id='waiting', original_contract={'scope_owner':'run'})
    other = request('compile', ('old', 2))
    other.update(request_id='other', original_contract={'scope_owner':'another-run'})
    bundle = request('audit', ('old', 3), ('old', 4))
    bundle.update(request_id='bundle', original_contract={'scope_owner':'run'})
    readiness = {'waiting':{'request':waiting_req}, 'other':{'request':other},
                 'bundle':{'request':bundle}}
    method='PREPARATION:audit'
    assert store.reserve(method,'durable',req,1,True,contract='fixed')
    executor=SimpleNamespace(store=store,run_dir=tmp_path,state=SimpleNamespace(cv=nullcontext(),tasks={}),
        preparation_pending=readiness,discard_pending_preparation=lambda job:readiness.pop(job,None),
        log=lambda **_:None)
    pending={'durable'}
    requests={'durable':req}
    withheld={'waiting':{'status':'HOST_ELIGIBILITY_HOLD'}}
    seen={('audit','old',0),('compile','old',1),('compile','old',2),
          ('audit','old',3),('audit','old',4)}
    assert runner.retire_pruned_batches(executor,pending,requests,{'old'},seen=seen,
        readiness_owner='run',withheld=withheld)=={'durable','waiting'}
    assert not pending and not withheld
    assert set(readiness)=={'other','bundle'}
    assert store.row('durable')['state']=='CANCELLED'
    assert store.counts(method)==0
    # A later adaptive case needs the exact same scientific request.
    assert store.reserve(method,'durable',req,1,True,contract='fixed')
    assert store.row('durable')['state']=='QUEUED'
    assert store.row('durable')['request']==req
    assert store.row('durable')['attempt_id'] is None
    assert ('audit','old',0) not in seen and ('compile','old',1) not in seen
    assert ('compile','old',2) in seen and ('audit','old',3) in seen


def test_verified_fixed_pf_floor_excludes_only_unowned_consumers(tmp_path):
    from trottertracks.rpe_q3_store import JobStore
    worker = SimpleNamespace(group_key=lambda c:c['id'], design_key=lambda d:d['anchors'][0]['id'])
    def cell(cid):
        return dict(id=cid,m=0)
    measured, obsolete, shared, old, adaptive, ready, cheap = map(cell,
        ('measured','obsolete','shared','old','adaptive','ready','cheap'))
    cases=[
        dict(id='dominated',method='FULL_PF',rounds=[measured,obsolete,shared]),
        dict(id='prior',method='FULL_PF',rounds=[measured,old]),
        dict(id='pr',method='PR_DF',rounds=[measured,adaptive]),
        dict(id='ready',method='FULL_PF',rounds=[measured,ready]),
        dict(id='competitive',method='TRUNCATED_PF',rounds=[cheap,shared]),
    ]
    plan=dict(scope={'M':12},cases=cases,designs=[
        dict(mode='DIRECT',anchors=[c],holdout=None)
        for c in (measured,obsolete,shared,old,adaptive,ready,cheap)])
    rows={c['id']:dict(ready=c['id']=='ready') for c in cases}
    ordering=SimpleNamespace(partial_prices={'measured':Fraction(101),'cheap':Fraction(4)})
    ceilings={('FULL_PF',12):Fraction(100),('PR_DF',12):Fraction(1),('TRUNCATED_PF',12):Fraction(4)}
    store=JobStore(tmp_path/'QUEUE.sqlite3')
    prior=dict(request_id='job',configuration_id='prior',artificial=True)
    assert store.reserve('FULL_PF','job',prior,'UNLIMITED',True)
    protected=store.registered_q3_configurations({'prior','dominated'})
    assert protected=={'prior'}
    proofs=runner.fixed_pf_price_pruning(plan,worker,ordering,ceilings,rows,protected)
    assert set(proofs)=={'dominated'}
    assert proofs['dominated']['lower_bound_RZ']==101
    assert proofs['dominated']['minimum_shots_per_axis']==1
    assert proofs['dominated']['direct_price_contributions']==[dict(cell_id='measured',lower_bound_RZ=Fraction(101))]
    assert runner.exclusively_pruned_price_cells(plan,worker,proofs)=={'obsolete'}
    ceilings['FULL_PF',12]=101
    assert runner.fixed_pf_price_pruning(plan,worker,ordering,ceilings,rows,protected)=={}


def test_fixed_pf_price_pruning_reopens_exact_original_graph_request(tmp_path):
    from trottertracks.rpe_q3_store import JobStore
    store=JobStore(tmp_path/'QUEUE.sqlite3')
    requests={job:request('compile',*targets) for job,targets in {
        'only': [('old',0)], 'mixed':[('old',1),('needed',0)], 'dynamic':[('old',2)],
        'held':[('old',3)],'readiness':[('old',4)]}.items()}
    for job,req in requests.items():
        req.update(request_id=job, artificial=True, original_contract={'scope_owner':'owner'})
        assert store.reserve('PREPARATION:compile',job,req,'UNLIMITED',True,contract='fixed')
    graph={job:dict(name=job,request=requests[job],budget='UNLIMITED',approved=True,contract='fixed')
           for job in ('only','mixed','held','readiness')}
    def submit(req,*,budget,approved,contract,eligibility):
        assert store.reserve('PREPARATION:compile',req['request_id'],req,budget,approved,contract=contract)
        return req['request_id']
    readiness={'readiness':{'request':requests['readiness']}}
    executor=SimpleNamespace(store=store,run_dir=tmp_path,state=SimpleNamespace(cv=nullcontext(),tasks={}),
        preparation_pending=readiness,discard_pending_preparation=lambda job:readiness.pop(job,None),
        log=lambda **_:None,submit_preparation=submit)
    pending=set(requests)-{'held','readiness'};retired=set()
    withheld={'held':{'status':'HOST_ELIGIBILITY_HOLD'}}
    cancelled,reopened=runner.reconcile_fixed_price_pruning(
        executor,graph,retired,pending,requests,withheld,{'old'})
    assert cancelled==retired=={'only','held','readiness'} and not reopened
    assert not withheld and not readiness
    assert pending=={'mixed','dynamic'}
    assert store.row('only')['state']=='CANCELLED'
    cancelled,reopened=runner.reconcile_fixed_price_pruning(
        executor,graph,retired,pending,requests,withheld,set())
    assert reopened=={'only','held','readiness'} and not cancelled and not retired
    assert pending==set(requests)
    assert store.row('only')['state']=='QUEUED' and store.row('only')['request']==requests['only']


def test_receipt_price_cutoff_accepts_only_feasible_same_horizon():
    plan=dict(scope={'M':12})
    def best(cost,m=12,lo=Fraction(1,10),hi=Fraction(1,5)):
        return dict(scaled_shots=dict(all_M_best=dict(M=m,cost=cost,MSE_lower=lo,MSE_upper=hi)))
    result=runner.accepted_price_ceilings(plan,{'FULL_PF':dict(cost=10,M=12)},
        {'FULL_PF':best(5), 'TRUNCATED_PF':best(3,m=11), 'PR_DF':best(2,hi=Fraction(3,10))},
        Fraction(1,4))
    assert result=={('FULL_PF',12):Fraction(5)}


def test_multi_horizon_pruning_uses_each_adopted_price_and_keeps_shared_leaves():
    from trottertracks.rpe_method_optimizer import PASS

    method = 'FULL_PF'
    shared, small, large = (dict(id=name, m=0) for name in ('shared', 'small', 'large'))
    cases = [dict(id='short', method=method, M=8, rounds=[shared, small]),
             dict(id='long', method=method, rounds=[shared, large])]
    plan = dict(scope=dict(M=12, horizons=[8, 12]), cases=cases,
                designs=[dict(mode='DIRECT', anchors=[leaf], holdout=None) for leaf in (shared, small, large)])
    worker = SimpleNamespace(group_key=lambda c: c['id'], design_key=lambda d: d['anchors'][0]['id'])
    rows = {case['id']: dict(ready=False) for case in cases}
    ordering = SimpleNamespace(partial_prices={'shared': 50, 'small': 51, 'large': 55})

    def best(cost, **options):
        return dict(status=PASS, cost=cost, MSE_lower=0, MSE_upper=options.get('MSE_upper', 0))

    result = {method: dict(scaled_shots=dict(all_M_best=dict(best(100), M=8)), by_configuration=[
        dict(M=8, best=best(100)), dict(M=12, best=best(150)),
        dict(M=12, best=best(10, MSE_upper=1))])}
    ceilings = runner.accepted_price_ceilings(plan, {}, result, Fraction(1, 4))
    assert ceilings == {(method, 8): 100, (method, 12): 150}
    proofs = runner.fixed_pf_price_pruning(plan, worker, ordering, ceilings, rows)
    assert {cid: proof['M'] for cid, proof in proofs.items()} == {'short': 8}
    assert runner.exclusively_pruned_price_cells(plan, worker, proofs) == {'small'}

    # A provisional price at M=12 cannot rule out its remaining compilations.
    result[method]['scaled_shots']['cost_stage'] = 'EXPLORATORY_SHORTLIST'
    assert runner.accepted_price_ceilings(plan, {}, result, Fraction(1, 4)) == {}


def test_pruning_history_census_is_bounded_and_connection_recovers(tmp_path, monkeypatch):
    import sqlite3
    from trottertracks import rpe_q3_store as store_module
    store=store_module.JobStore(tmp_path/'QUEUE.sqlite3',reuse_connections=True)
    requests=[dict(method='FULL_PF',job_id=str(i),
        request=dict(request_id=str(i),configuration_id='old'+str(i),artificial=True),
        budget='UNLIMITED',approved=True) for i in range(200)]
    assert all(row is not None for row in store.reserve_many(requests))
    ticks=iter((0.,2.))
    with monkeypatch.context() as patch:
        patch.setattr(store_module.time,'monotonic',lambda:next(ticks,2.))
        with pytest.raises(sqlite3.OperationalError,match='interrupted'):
            store.registered_q3_configurations({'unknown'})
    # The timed-out advisory query must not affect subsequent owner reads.
    assert store.registered_q3_configurations({'old0','unknown'})=={'old0'}
    assert store.row('0')['state']=='QUEUED'
