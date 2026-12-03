"""Synthetic tests: no numerical science or circuit compilation."""
from contextlib import nullcontext
from fractions import Fraction
from types import SimpleNamespace
import json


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


def test_pruned_matched_price_requires_exact_floor_and_all_consumers(tmp_path):
    (tmp_path/'signals').mkdir()
    def cell(cid, key):
        return dict(id=cid,key=key,R_outer=5)
    shared=dict(id='shared')
    plan=dict(scope={'M':1,'scaled_shots':{'h2_mk_expansion':True,'grid':{'divisor':4}}},
              designs=[dict(key='dead',anchors=[shared,dict(id='dead-anchor')],
                            holdout=dict(id='dead-audit'),adaptive_holdouts=[dict(id='dead-later')]),
                       dict(key='live',anchors=[shared],holdout=dict(id='live-audit')),
                       dict(key='unknown',anchors=[dict(id='unknown-anchor')],holdout=dict(id='unknown-audit'))],
              cases=[dict(method='PR_DF',rounds=[cell('s-dead','dead')]),
                     dict(method='PR_DF',rounds=[cell('s-live','live')]),
                     dict(method='PR_DF',rounds=[cell('s-unknown','unknown')])])
    for name in ('s-dead','s-live'):
        (tmp_path/'signals'/f'{name}.json').touch()
    stopping=SimpleNamespace(price_key=lambda _,c:c['key'], design_key=lambda d:d['key'],
                             minimum_cost=lambda M,d,b:b)
    assert runner.h2_cost_pruned_price_cells(stopping,plan,plan,tmp_path,100,
        {'s-dead':100,'s-live':99,'s-unknown':300},{'live'})=={'dead-anchor','dead-audit','dead-later'}
    # A not-yet-signalled consumer of the same physical model keeps the price.
    plan['cases'].append(dict(method='PR_DF',rounds=[cell('new','dead')]))
    assert runner.h2_cost_pruned_price_cells(stopping,plan,plan,tmp_path,100,
        {'s-dead':100,'s-live':99},{'live'})==set()
    assert runner.h2_cost_pruned_price_cells(stopping,plan,plan,tmp_path,None,{},set())==set()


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
