"""Artificial scheduling tests; no chemistry, numerical Q3 or compile."""
from fractions import Fraction
import pytest
from types import SimpleNamespace

from trottertracks import rpe_q3_timing as timing
from trottertracks import rpe_scaled_shots as scaled
from trottertracks import rpe_method_optimizer as optimizer


def row(cid, cost, k=0, m=1, status='PENDING', mse=None, upper=None, method='FULL_PF'):
    alias = dict(kind='GRID', divisor=4, k=k)
    return dict(configuration_id=cid, vector=(2, 2) * (m+1), cost=cost,
                method=method, M=m, smallest_grid_k=k, aliases=[alias],
                status=status, MSE_lower=mse, MSE_upper=upper,
                origin=dict(kind=scaled.RULE, M=m, aliases=[alias], balance_horizon_q3=True))


def fact(method='FULL_PF', limit=100, supported=False):
    return dict(method=method, limit=limit, mse_supported=supported,
                mse_reason='NEAR_AND_DECREASING' if supported else 'MISSING_OR_CONFLICTING_PREVIOUS_FAILURE')


def test_savings_count_inclusive_only_comparable_unassigned_rows():
    choice = row('choice', 40)
    equal = row('equal',40)
    expensive = row('expensive',60)
    cheaper = row('cheaper',30)
    other = row('other',50,method='PR_DF')
    old = row('old',100)
    recovery = row('recovery',90)
    items=[choice,equal,expensive,cheaper,other,old,recovery]
    seconds={id(x):t for x,t in zip(items,[10,11,39,100,200,500,1000])}
    evidence={id(choice):fact(supported=True),id(equal):fact(),id(expensive):fact(),id(cheaper):fact(),
              id(other):fact('PR_DF'),id(old):fact()}
    adjusted,metrics=timing.q3_incumbent_leverage_scores(items,lambda x:x,seconds,lambda x:evidence.get(id(x)))
    result=metrics[id(choice)]
    assert result['competitors']==2
    assert result['saved_seconds']==50
    assert result['score']==5.
    assert result['priority_factor']==pytest.approx(1+5/6)
    assert adjusted[id(choice)]==pytest.approx(10/(1+5/6))
    assert all(adjusted[id(x)]==seconds[id(x)] for x in items[1:])


def test_boost_reorders_only_available_grid_heads_and_does_not_change_requests():
    fast = row('fast',90,k=1,m=1)
    candidate = row('candidate',20,k=1,m=1)
    later = row('later',10,k=2,m=1)
    others=[row('long%d'%i,80,k=1,m=2) for i in range(5)]
    items=[fast,candidate,later,*others]
    times={'fast':10,'candidate':12,'later':1,**{x['configuration_id']:20 for x in others}}
    facts={x['configuration_id']:fact(supported=x is candidate or x is later) for x in items}
    original=list(timing.balance_q3_horizons(items,lambda x:x,estimate=lambda x:times[x['configuration_id']]))
    new=list(timing.balance_q3_horizons(items,lambda x:x,estimate=lambda x:times[x['configuration_id']],
                                      leverage=lambda x:facts[x['configuration_id']]))
    assert original[0] is fast and new[0] is candidate
    assert new.index(later)>new.index(fast)  # preserve k lane even with a huge bonus
    assert set(map(id,new))==set(map(id,items))
    assert all(x['origin']['aliases']==x['aliases'] for x in items)


def test_evidence_requires_adjacent_near_decreasing_saved_bounds_and_excludes_recovery():
    older=row('A',15,k=2,status=optimizer.FAIL,mse=Fraction(13,10),upper=Fraction(3,2))
    prior=row('A',20,k=3,status=optimizer.FAIL,mse=Fraction(11,10),upper=Fraction(6,5))
    head=row('A',25,k=4)
    deeper=row('A',30,k=5); deeper['vector']=(3,3,3,3)
    older['vector']=(1,1,1,1); prior['vector']=(1,2,1,2)
    unknown=row('B',60,k=4)
    recovery=row('C',70,k=4);recovery['recovery_job_id']='existing'
    wrong=row('D',50,k=4)
    far=row('D',10,k=2,status=optimizer.FAIL,mse=Fraction(3),upper=Fraction(4))
    candidate=dict(method='FULL_PF', M=1, price_status='SOURCE_BOUND_HCHAIN_PRICES',prices=[1]*4)
    groups={'A':dict(candidate=candidate,rows=[older,prior,head,deeper],pending_cache=[head,deeper]),
            'B':dict(candidate=candidate,rows=[unknown],pending_cache=[unknown]),
            'C':dict(candidate=candidate,rows=[recovery],pending_cache=[recovery]),
            'D':dict(candidate=candidate,rows=[wrong,far],pending_cache=[wrong])}
    # Exercise the real common helper; previously tests mocked a method
    # that existed in H2 but was missing in the common branch.
    cutoff=scaled.MethodCostCutoff('FULL_PF',{},False,external_incumbent={'cost':100})
    cutoff.limits[cutoff.shared_key]=100
    def evaluate():return scaled.incumbent_leverage_evidence('FULL_PF',groups,cutoff,Fraction(1))
    facts=evaluate(); key=('A',head['vector'])
    assert facts[key]['mse_supported']
    assert facts[key]['previous_k']==3 and facts[key]['trend_from_k']==2
    assert facts[key]['mse_ratio']==1.2
    assert facts['A',deeper['vector']]['mse_reason']=='NOT_SERIES_HEAD'
    assert not facts['B',unknown['vector']]['mse_supported']
    assert ('C',recovery['vector']) not in facts
    assert not facts['D',wrong['vector']]['mse_supported']
    prior['MSE_upper']=Fraction(121,100)
    assert evaluate()[key]['mse_reason']=='PREVIOUS_MSE_UPPER_TOO_FAR'
    prior['MSE_upper']=Fraction(6,5); older['MSE_upper']=Fraction(6,5); older['MSE_lower']=Fraction(11,10)
    assert evaluate()[key]['mse_reason']=='MSE_BOUNDS_NOT_DECREASING'
    older['MSE_upper']=Fraction(3,2); older['MSE_lower']=Fraction(13,10);older['conflicting_results']=True
    assert evaluate()[key]['mse_reason']=='MISSING_OR_CONFLICTING_TREND'
    older.pop('conflicting_results');prior['MSE_upper']=None
    assert evaluate()[key]['mse_reason']=='MISSING_OR_CONFLICTING_PREVIOUS_FAILURE'
    prior['MSE_upper']=Fraction(6,5)
    cutoff.limits[cutoff.shared_key]=23
    assert key not in evaluate()


def test_three_times_saving_gate_and_cap_and_missing_time():
    x=row('candidate',20); y=row('expensive',60); z=row('unknown',70)
    items=[x,y,z]; seconds={id(x):10.,id(y):29.99,id(z):100000.}
    facts={id(x):fact(supported=True),id(y):fact(),id(z):fact()}
    def score(known):
        return timing.q3_incumbent_leverage_scores(items,lambda x:x,seconds,lambda x:facts[id(x)],
                                                  estimated_ids=known)
    adjusted,diag=score({id(x),id(y)})
    assert adjusted[id(x)]==10 and diag[id(x)]['decision']=='SAVINGS_BELOW_THREE_TIMES'
    seconds[id(y)]=30.
    adjusted,diag=score({id(x),id(y)})
    assert adjusted[id(x)]==pytest.approx(10/1.5)
    seconds[id(y)]=1000.
    adjusted,diag=score({id(x),id(y)})
    assert adjusted[id(x)]==5 and diag[id(x)]['priority_factor']==2
    adjusted,diag=score({id(y)})
    assert adjusted[id(x)]==10 and diag[id(x)]['decision']=='UNMEASURED_OWN_TIME'
    adjusted,diag=score(set())
    assert adjusted==seconds and diag[id(x)]['time_basis']=='COUNT_TABLE_PROXY'


def test_no_mse_evidence_never_boosts_heavy_candidate():
    short=row('short',90,k=1,m=1); heavy=row('heavy',20,k=1,m=2)
    others=[row('long'+str(i),95,k=1,m=3) for i in range(10)]
    items=[short,heavy,*others]
    t=lambda x:10 if x is short else 100
    scores={id(x):t(x) for x in items}
    adjusted,diag=timing.q3_incumbent_leverage_scores(items,lambda x:x,scores,lambda _:fact())
    assert adjusted==scores and diag[id(heavy)]['score']>=3
    assert list(timing.balance_q3_horizons(items,lambda x:x,estimate=t,leverage=lambda _:fact()))[0] is short


@pytest.mark.parametrize('single_horizon',[False,True])
def test_distributed_queue_applies_bonus_without_changing_preparation_positions_or_requests(single_horizon):
    from types import MethodType
    from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
    fast=row('fast',90,k=1,m=1)
    candidate=row('candidate',20,k=1,m=1)
    others=[row('long%d'%i,80,k=1,m=1 if single_horizon else 2) for i in range(5)]
    if single_horizon:
        for proposal in [fast,candidate,*others]:
            proposal['origin'].pop('balance_horizon_q3')
    def task(x, i):
        return SimpleNamespace(job=SimpleNamespace(name=x['configuration_id']), proposal=x, rule=dict(kind='q3'),
                               demand=True,status='QUEUED',owner=x['configuration_id'],enqueue=i,
                               view=SimpleNamespace(method='FULL_PF'))
    prep=SimpleNamespace(job=SimpleNamespace(name='prep'),proposal={},rule=dict(kind='preparation'),
                         demand=True,status='QUEUED',owner='prep',enqueue=1,
                         view=SimpleNamespace(method='PREPARATION:audit'))
    queue=[task(fast,0),prep,task(candidate,2),*(task(x,i+3) for i,x in enumerate(others))]
    logs=[]
    times={'fast':10,'candidate':12,**{x['configuration_id']:20 for x in others}}
    facts={(x['configuration_id'],x['vector']):fact(supported=x is candidate)
           for x in [fast,candidate,*others]}
    state=SimpleNamespace(owner_clock={},q3_incumbent_leverage_evidence={'FULL_PF':facts})
    def estimate(request, profile):
        return times[request['configuration_id']]

    ex=SimpleNamespace(distributed=dict(independent_local_search=True,execution_hosts=['local'],
                                      q3_incumbent_leverage_methods=['FULL_PF']),
        local_pbs_horizon=False,state=state,pbs_held_methods=set(),q3_time_priority=True,
        q3_priority_single_horizon=single_horizon,
        q3_priority_timings=SimpleNamespace(refresh=lambda **_:None,
            snapshot_estimator=lambda:estimate),
        _fits_host_walltime=lambda *_:True,_task_ready=lambda *_,**__:True,log=lambda **event:logs.append(event))
    ex._independent_local_host=MethodType(DistributedExecutor._independent_local_host,ex)
    rows={t.job.name:dict(request=t.proposal,eligibility={}) for t in queue}
    ordered=DistributedExecutor._ready_queue(ex,tasks=queue,rows=rows,readiness={'prep':True})
    assert [t.job.name for t in ordered][:3]==['candidate','prep','fast']
    assert logs and logs[-1]['event']=='Q3_INCUMBENT_LEVERAGE_PRIORITY'
    assert logs[-1]['promoted'] and logs[-1]['candidate_method']=='FULL_PF'
    assert logs[-1]['time_basis']=='SECONDS_ESTIMATE'
    assert candidate['cost']==20 and candidate['origin']['aliases'][0]['k']==1
    assert logs[-1]['boosted_candidates']==1
    state.q3_incumbent_leverage_evidence={'FULL_PF':{}}
    state.q3_incumbent_leverage_log=(None,float('-inf'))
    ordered=DistributedExecutor._ready_queue(ex,tasks=queue,rows=rows,readiness={'prep':True})
    assert [t.job.name for t in ordered][:3]==['fast','prep','candidate']
    assert logs[-1]['decision']=='NO_COMPARABLE_CUTOFF_OR_GRID' and not logs[-1]['promoted']
    state.q3_incumbent_leverage_evidence={'FULL_PF':{key:fact() for key in facts}}
    state.q3_incumbent_leverage_log=(None,float('-inf'))
    ordered=DistributedExecutor._ready_queue(ex,tasks=queue,rows=rows,readiness={'prep':True})
    assert [t.job.name for t in ordered][:3]==['fast','prep','candidate']
    assert logs[-1]['decision']=='MISSING_OR_CONFLICTING_PREVIOUS_FAILURE' and not logs[-1]['promoted']


def test_priority_readiness_grace_and_isolated_offer_are_bounded(monkeypatch):
    from trottertracks import rpe_optimizer_concurrent as concurrent
    from types import MethodType
    light=row('light',40,m=3,k=0)
    heavy=row('heavy',20,m=1,k=19);heavy['vector']=(100,100)*2
    ex=SimpleNamespace(q3_time_priority=True,state=SimpleNamespace(),
                       pbs_held_methods=set(),_host_supports_stage=lambda *_:True,
                       _fits_host_walltime=lambda *_:True,
                       _task_resource_class=lambda r,h:r['class'],
                       store=SimpleNamespace(eligible=lambda *_,**__:True))
    fn=MethodType(concurrent.DistributedExecutor._standby_priority_deadline,ex)
    assert fn(heavy,[light],10)==30
    assert fn(heavy,[light],29)==30
    assert fn(heavy,[light],31) is None
    assert fn(heavy,[],10) is None
    tasks=[SimpleNamespace(proposal=r,job=SimpleNamespace(name=r['configuration_id'])) for r in [light,heavy]]
    rows={r['configuration_id']:dict(state='QUEUED',method='FULL_PF',request={},request_sha256='fixture',
          eligibility=dict(host_fingerprints={'local':1},eligible_host_ids=['local']),class_=r['configuration_id'])
          for r in [light,heavy]}
    for k,v in rows.items():v['class']=k
    poll=dict(resource_report=dict(isolated_resource_class='heavy'))
    predecessor=MethodType(concurrent.DistributedExecutor._cold_q3_predecessors,ex)
    monkeypatch.setattr(concurrent.time,'monotonic',lambda:100.)
    assert predecessor('local',tasks,rows,set(),set(),poll)=={'heavy':{'light'}}
    monkeypatch.setattr(concurrent.time,'monotonic',lambda:121.)
    assert predecessor('local',tasks,rows,set(),set(),poll)=={}
    # An unavailable/rejected smaller task must not block the large owner.
    monkeypatch.setattr(concurrent.time,'monotonic',lambda:122.)
    poll['readiness_errors']={'light':'unavailable'}
    assert predecessor('local',tasks,rows,set(),set(),poll)=={}


def test_standby_refill_does_not_reserve_very_large_job_while_short_check_is_pending(monkeypatch):
    from collections import deque
    from types import MethodType
    import threading
    from trottertracks import rpe_optimizer_concurrent as concurrent
    light=row('light',20,m=3,k=1)
    heavy=row('heavy',10,m=1,k=19);heavy['vector']=(100,100)*2
    another=row('other',20,m=3,k=1)
    attempts=[]
    def enqueue(p,**_):
        attempts.append(p['configuration_id'])
        return concurrent._CHECK_PENDING if p is light else True
    ex=SimpleNamespace(q3_time_priority=True,live_readiness_pool=True,controller_parallel=True,
        standby=deque([light,heavy,another]),state=SimpleNamespace(cv=threading.Condition(),metrics={'submitted':0}),
        _enqueue=enqueue,_standby_has_task=lambda _:False,_budget_reserved=lambda:False,_user_stop_requested=lambda:False,
        _live_readiness_window=lambda:4,log=lambda **_:None)
    ex._standby_can_fill=lambda:bool(ex.standby)
    ex._standby_priority_deadline=MethodType(concurrent.DistributedExecutor._standby_priority_deadline,ex)
    now=[100.];monkeypatch.setattr(concurrent.time,'monotonic',lambda:now[0])
    refill=MethodType(concurrent.DistributedExecutor._fill_standby,ex)
    refill()
    assert attempts==['light','other']
    assert list(ex.standby)==[light,heavy]
    assert ex._standby_probe_retry_at==120.
    now[0]=121.
    refill()
    assert attempts==['light','other','light','heavy']
    assert list(ex.standby)==[light]
