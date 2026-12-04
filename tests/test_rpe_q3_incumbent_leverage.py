"""Artificial scheduling tests; no chemistry, numerical Q3 or compile."""
from fractions import Fraction
from types import SimpleNamespace

from trottertracks import rpe_q3_timing as timing
from trottertracks import rpe_scaled_shots as scaled
from trottertracks import rpe_method_optimizer as optimizer


def row(cid, cost, k=0, m=1, status='PENDING', mse=None, method='FULL_PF'):
    alias = dict(kind='GRID', divisor=4, k=k)
    return dict(configuration_id=cid, vector=(2, 2) * (m+1), cost=cost,
                method=method, M=m, smallest_grid_k=k, aliases=[alias],
                status=status, MSE_lower=mse,
                origin=dict(kind=scaled.RULE, M=m, aliases=[alias], balance_horizon_q3=True))


def fact(method='FULL_PF', limit=100, weight=0.):
    return dict(method=method, limit=limit, weight=weight)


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
    evidence={id(choice):fact(weight=.5),id(equal):fact(),id(expensive):fact(),id(cheaper):fact(),
              id(other):fact('PR_DF'),id(old):fact()}
    adjusted,metrics=timing.q3_incumbent_leverage_scores(items,lambda x:x,seconds,lambda x:evidence.get(id(x)))
    result=metrics[id(choice)]
    assert result['competitors']==2
    assert result['saved_seconds']==50
    assert result['score']==2.5
    assert adjusted[id(choice)]==10/3
    assert all(adjusted[id(x)]==seconds[id(x)] for x in items[1:])


def test_boost_reorders_only_available_grid_heads_and_does_not_change_requests():
    fast = row('fast',90,k=1,m=1)
    candidate = row('candidate',20,k=1,m=1)
    later = row('later',10,k=2,m=1)
    others=[row('long%d'%i,80,k=1,m=2) for i in range(5)]
    items=[fast,candidate,later,*others]
    times={'fast':10,'candidate':12,'later':1,**{x['configuration_id']:20 for x in others}}
    facts={x['configuration_id']:fact(weight=.5 if x is candidate or x is later else 0.) for x in items}
    original=list(timing.balance_q3_horizons(items,lambda x:x,estimate=lambda x:times[x['configuration_id']]))
    new=list(timing.balance_q3_horizons(items,lambda x:x,estimate=lambda x:times[x['configuration_id']],
                                      leverage=lambda x:facts[x['configuration_id']]))
    assert original[0] is fast and new[0] is candidate
    assert new.index(later)>new.index(fast)  # preserve k lane even with a huge bonus
    assert set(map(id,new))==set(map(id,items))
    assert all(x['origin']['aliases']==x['aliases'] for x in items)


def test_evidence_requires_immediate_same_series_saved_failure_and_excludes_recovery():
    prior=row('A',20,k=3,status=optimizer.FAIL,mse=Fraction(10))
    head=row('A',25,k=4)
    deeper=row('A',30,k=5)
    deeper['vector']=(3,3,3,3)
    prior['vector']=(1,1,1,1)
    unknown=row('B',60,k=4)
    recovery=row('C',70,k=4);recovery['recovery_job_id']='existing'
    wrong=row('D',50,k=4)
    far=row('D',10,k=2,status=optimizer.FAIL,mse=Fraction(3))
    groups={'A':dict(candidate={},rows=[prior,head,deeper],pending_cache=[head,deeper]),
            'B':dict(candidate={},rows=[unknown],pending_cache=[unknown]),
            'C':dict(candidate={},rows=[recovery],pending_cache=[recovery]),
            'D':dict(candidate={},rows=[wrong,far],pending_cache=[wrong])}
    cutoff=SimpleNamespace(shared_limit=lambda group:100)
    facts=scaled.incumbent_leverage_evidence('FULL_PF',groups,cutoff,Fraction(1))
    assert facts['A',head['vector']]['weight']==.1
    assert facts['A',head['vector']]['previous_k']==3
    assert facts['A',deeper['vector']]['weight']==0
    assert facts['B',unknown['vector']]['weight']==0
    assert ('C',recovery['vector']) not in facts
    assert facts['D',wrong['vector']]['weight']==0
    prior['conflicting_results']=True
    assert scaled.incumbent_leverage_evidence('FULL_PF',groups,cutoff,Fraction(1))['A',head['vector']]['weight']==0
    # An updated incumbent removes the old bonus/saving population.
    cutoff.shared_limit=lambda group:23
    assert ('A',head['vector']) not in scaled.incumbent_leverage_evidence('FULL_PF',groups,cutoff,Fraction(1))


def test_distributed_queue_applies_bonus_without_changing_preparation_positions_or_requests():
    from types import MethodType
    from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
    fast=row('fast',90,k=1,m=1)
    candidate=row('candidate',20,k=1,m=1)
    others=[row('long%d'%i,80,k=1,m=2) for i in range(5)]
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
    facts={(x['configuration_id'],x['vector']):fact(weight=.5 if x is candidate else 0.)
           for x in [fast,candidate,*others]}
    state=SimpleNamespace(owner_clock={},q3_incumbent_leverage_evidence={'FULL_PF':facts})
    ex=SimpleNamespace(distributed=dict(independent_local_search=True,execution_hosts=['local']),
        local_pbs_horizon=False,state=state,pbs_held_methods=set(),q3_time_priority=True,
        q3_priority_timings=SimpleNamespace(refresh=lambda:None,
            estimate=lambda request,profile:times[request['configuration_id']]),
        _fits_host_walltime=lambda *_:True,_task_ready=lambda *_,**__:True,log=lambda **event:logs.append(event))
    ex._independent_local_host=MethodType(DistributedExecutor._independent_local_host,ex)
    rows={t.job.name:dict(request=t.proposal,eligibility={}) for t in queue}
    ordered=DistributedExecutor._ready_queue(ex,tasks=queue,rows=rows,readiness={'prep':True})
    assert [t.job.name for t in ordered][:3]==['candidate','prep','fast']
    assert logs and logs[-1]['event']=='Q3_INCUMBENT_LEVERAGE_PRIORITY'
    assert logs[-1]['promoted'] and logs[-1]['candidate_method']=='FULL_PF'
    assert logs[-1]['time_basis']=='SECONDS_ESTIMATE'
    assert candidate['cost']==20 and candidate['origin']['aliases'][0]['k']==1
