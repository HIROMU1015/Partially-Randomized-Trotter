from collections import Counter, defaultdict
from fractions import Fraction
from types import SimpleNamespace as Obj

import pytest

from trottertracks import rpe_minimal_precision as m
from trottertracks.rpe_minimal_samer import SameR
from trottertracks.rpe_minimal_worker import ordering


def test_intersection():
    t = m.LIMIT
    assert m.verdict([(0,3*t),(0,t)]) == (0,t,m.PASS)
    assert m.verdict([(0,3*t),(2*t,4*t)]) == (2*t,3*t,m.FAIL)
    assert m.verdict([(0,3*t),(t,4*t)]) == (t,3*t,'INCONCLUSIVE')
    with pytest.raises(ValueError):
        m.verdict([(0,t),(2*t,4*t)])


def setup():
    case = dict(id='c',method='PR_DF',formula='2nd',prefix=1,rounds=[dict(id='cell')])
    jobs, proofs, alloc = {}, {}, []
    for i in (1,2):
        job = jobs[str(i)] = dict(kind='PR_DF',configuration_id='c',N_X=[i],N_Y=[i],
                                   outcome_status='INCONCLUSIVE',MSE_lower=0,MSE_upper=1)
        a = dict(job,job=str(i),status='INCONCLUSIVE',smallest_grid_k=i)
        alloc.append(a)
        aid = m.allocation_id(a)
        proofs[aid] = dict(request_id=m.check_action(dict(job,allocation=aid),'TERMINAL',
            terminal_version=m.TERMINAL)['id'],evaluator=m.SCREEN,terminal_version=m.TERMINAL,
            allocation=aid,source=dict(configuration_id='c'),lower=0)
    l = Obj(answers=Obj(rows=jobs,dirty=set()),search=Obj(allocations={'c':dict(allocations=alloc)}),
            terminal_allfail=Obj(proofs=proofs),samer=Obj(active={'c'}),plan=dict(target=0),
            root='run',planner=Obj(run=dict(fixed_plan_sha256='plan')),cases={'c':case},
            state={'prices':{}},upper=lambda k:Fraction(1),terminal_bounds={})
    p = m.Precision(l,dict(allocations=[]))
    p.refresh(set(),[])
    a = p.action('1',p.heads['c'][1])
    d = dict(precision=a['binding'],evaluator=m.VERSION,request_id=a['id'],allocation=a['allocation'],
             status=m.PASS,MSE_lower='0',MSE_upper=str(m.LIMIT),pilot=True)
    return l,p,d


def test_same_run_inputs_version_and_return_to_price():
    l,p,d = setup()
    for wrong in (dict(evaluator='V1'),dict(precision=dict(d['precision'],run='other')),
                  dict(precision=dict(d['precision'],rounds=['x'])),dict(MSE_lower='1')):
        with pytest.raises(ValueError):
            p.accept(dict(d,**wrong))
    assert not p.overrides
    p.accept(d)
    assert p.returned == {'c'} and p.overrides == {'1':m.PASS}
    assert l.answers.rows['1']['outcome_status']=='INCONCLUSIVE'
    assert l.answers.dirty == {('PR_DF','c')} and l.samer.reprice


def test_next_and_no_escalation():
    l,p,d = setup()
    p.accept(dict(d,status=m.FAIL,MSE_lower='1',MSE_upper='1'))
    l.search.allocations['c']['allocations'][0]['status']=m.FAIL
    p.refresh(l.answers.dirty,[])
    assert p.heads['c'][0]['job']=='2'
    l,p,d = setup()
    p.accept(dict(d,status='INCONCLUSIVE',MSE_upper='1'))
    p.refresh({('PR_DF','c')},[])
    assert not p.heads and not p.overrides and p.report()['undecided']==1


def test_bad_request_only_holds_that_job():
    l,p,d = setup()
    l.answers.pending={'good':{}}
    p.ordered=lambda:iter([('bad',{}),('1',p.heads['c'][1])])
    l.decision=lambda *args:'good'
    l.planner.exhausted=lambda k:False
    offered=set()
    p.offer(2,offered)
    assert offered=={'good'} and set(p.holds)=={'bad'}


def test_memory_boundary_shared_return_allfail_and_priority():
    g=2**30
    market=SameR.__new__(SameR)
    market.released=set()
    market.jobs,market.needed,market.backlog,market.status={}, {},defaultdict(list),{}
    market.promoted,market.passed_m,market.bands={}, {('pass',0):9},Counter()
    market.loop=Obj(answers=Obj(pending={},rows={}),planner=Obj(assigned={}),precision=True)
    sizes={'small':16,'big':17,'pass':17,'dead':17}
    for k,n in sizes.items():
        cell=dict(id=k,method='PR',formula='mock',prefix=0,q=1,R_outer=n-1)
        market.needed[k,0]=dict(rounds=[{}]*10),k,cell,0
        if k!='dead':
            market.enqueue((k,0))
    market.deferred=market.allfail_paths={('dead',0)}
    def sized(item):
        return dict(item,cpu=1,memory=item.get('price_units',1)*g,seconds=10)
    def offer(case,key,probe,i):
        market.loop.answers.pending[key]=dict(key=key,kind='PREPARATION:compile',priority=[1 if (key,0) in market.passed_m else 9],
            seconds=10,price_units=sizes[key],compile_shape='x',samer_adapter=True)
        return key
    market.offer=offer
    def fill():
        market.fill(sized,100,{'node':dict(cpu=10,memory=340*g)}, {})
    fill()
    assert set(market.jobs)=={('pass',0),('small',0)}
    assert market.status['precision_wait']==1
    tasks=[*market.loop.answers.pending.values(),dict(priority=[2,1],key='mse',seconds=10)]
    assert [t['key'] for t in sorted(tasks,key=ordering)]==['pass','mse','small']
    market.passed_m['big',0]=9
    market.backlog.clear()
    market.enqueue(('big',0))
    fill()
    assert ('big',0) in market.jobs and market.status['precision_wait']==0


def test_only_missing_direct_leader_prices():
    from trottertracks.rpe_minimal_leaders import GROUPS, plan_prices
    from trottertracks.rpe_price_policy import model_interval
    assert len(GROUPS)==8 and not any(k.startswith('RTE') or k=='PR_DF/2nd' for k in GROUPS)
    cells = [dict(id=k) for k in 'abc']
    win = dict(N_X=[2,3,4],N_Y=[2,3,4])
    spec = dict(validation_version='v',sha256='s')
    market = Obj(spec=spec,current={})
    lo,hi=model_interval(20,'1/10')
    for axis in 'XY':
        market.current['a',axis]=dict(stage='P4',state='ADMITTED',basis=dict(paths=8),lo=9,hi=11)
        market.current['b',axis]=dict(stage='P3',state='ADMITTED',point=20,lo=lo,hi=hi,
                                      basis=dict(spec,delta='1/10',validated_q=2))
        market.current['c',axis]=dict(stage='P3',state='UNRESOLVED',hi=None)
    case = dict(method='PR_DF',rounds=cells)
    need,u=plan_prices(case,win,{},market)
    assert set(need)=={'c'} and u is None
    for axis in 'XY':
        market.current['c',axis]=market.current['a',axis]
    assert plan_prices(case,win,{},market)==({},2*(6*11+3*hi))
    market.spec=dict(spec,validation_version='different')
    assert set(plan_prices(case,win,{},market)[0])=={'b'}
    direct={(pid,axis):dict(kind='DIRECT_COMPILED_RZ',unit_price_RZ=10) for pid in 'abc' for axis in 'XY'}
    case.update(method='FULL_PF')
    assert plan_prices(case,win,direct,market)==({},180)
    direct['b','Y']['kind']='CONDITIONAL_COMPILED_PRICE_MODEL'
    assert set(plan_prices(case,win,direct,market)[0])=={'b'}


def test_direct_winner_replaced_and_closure_required():
    from trottertracks.rpe_minimal_leaders import LeaderPrices
    case=dict(method='TRUNCATED_PF',formula='4th',rounds=[dict(id='pid')])
    winners={'TRUNCATED_PF/4th':dict(configuration_id='a')}
    result=dict(N_X=[3],N_Y=[3],cost=36)
    search=Obj(leaders=winners,results={('TRUNCATED_PF',k):result for k in 'ab'})
    axes=[dict(physical_id='pid',axis=a,unit_price_RZ=6,kind='CONDITIONAL_COMPILED_PRICE_MODEL') for a in 'XY']
    record=dict(methods={'B0I':dict(axes=axes)})
    loop=Obj(state=dict(prices=dict(a=record,b=record),decisions=[]),cases={k:dict(case,id=k)for k in 'ab'},
             search=search,paid=set(),planner=Obj(issues={},assigned={}),answers=Obj(pending={}),
             samer=Obj(p4_paths={},offer=lambda *args,**kw:'job'))
    l=LeaderPrices(loop,{})
    l.update()
    assert not l.pending
    l.closed['pid']='WITHIN_STRICT_TOLERANCE'
    l.update()
    assert l.pending=={('pid',0):'job'}
    l.values['pid']=dict(X=7,Y=8)
    loop.paid.add(('pid',0))
    winners['TRUNCATED_PF/4th']['configuration_id']='b'
    l.update()
    assert not l.pending and l.status['TRUNCATED_PF/4th']['upper']=='45'
    assert l.changes['TRUNCATED_PF/4th']==1


def test_promote_only_sharing_consumers():
    from trottertracks.rpe_minimal_memory import shape
    import run_rpe_hchain_round as rnd
    market=SameR.__new__(SameR)
    market.jobs,market.needed,market.backlog,market.status={}, {},defaultdict(list),{}
    market.deferred,market.slots,market.promoted,market.passed_m=set(),{}, {},{}
    market.released=set()
    case=dict(rounds=[dict(id='x')]*10)
    market.loop=Obj(cases={'winner':case})
    market.missing={'x':[('probe',0)]}
    for pid in ('probe','unrelated'):
        cell=dict(id=pid,method='PR',formula='mock',prefix=0,q=2,R_outer=9)
        market.needed[pid,0]=case,'x',cell,0
        market.enqueue((pid,0))
    g=shape(cell),rnd.circuit_size(cell)[0],False
    market.wait_shapes={g}
    market.promote(['winner'])
    assert market.released=={('probe',0)}
    assert market.backlog[(*g,True)][0][0][:2]==[1,9]
    assert market.backlog[(*g,False)][0][1]==('unrelated',0)


def test_only_undecided_goes_to_upper_and_no_third_step():
    l,p,d=setup()
    proof=p.heads['c'][1]
    p.accept(dict(d,status='INCONCLUSIVE',MSE_upper='1'))
    a=p.action('1',proof,True)
    assert a['id']!=d['request_id'] and a['binding']['frontier']==65536
    with pytest.raises(ValueError):
        m.binding(l.root,'plan','1',l.cases['c'],l.answers.rows['1'],proof,0,524288)
    upper=dict(d,precision=a['binding'],request_id=a['id'],pilot=False)
    p.accept(upper)
    assert p.upper_done=={'1':m.PASS} and p.overrides=={'1':m.PASS}
    assert p.first['1']['status']=='INCONCLUSIVE'
    assert p.report()['accepted']==1


def test_upper_memory_and_seconds_use_first_ten_and_update_peak():
    assert m.upper_estimate([])[0]==10*2**30
    data=[(80,i) for i in range(1,11)]
    assert m.upper_estimate(data)==(100,6)
    assert m.upper_estimate(data+[(100,50)])==(125,6)


def test_closure_uses_only_accepted_precision_for_this_source_and_allocation():
    from trottertracks.rpe_minimal_loop import Round
    loop, precision, result = setup()
    loop.precision = precision
    row = loop.answers.rows['1']
    action = dict(kind='STRICT_CLOSURE', allocation=result['allocation'])
    assert Round.decision_status(loop, action, '1', row) == 'INCONCLUSIVE'
    precision.accept(result)
    assert Round.decision_status(loop, action, '1', row) == m.PASS
    assert row['outcome_status'] == 'INCONCLUSIVE'
    for kind in ('MSE', 'TERMINAL', 'PRICE'):
        assert Round.decision_status(loop, dict(action, kind=kind), '1', row) == 'INCONCLUSIVE'
    other = loop.answers.rows['2']
    assert Round.decision_status(loop, action, '2', other) == 'INCONCLUSIVE'
    with pytest.raises(ValueError, match='Different refined closure'):
        Round.decision_status(loop, action, '1', other)
    with pytest.raises(ValueError, match='Different refined closure'):
        Round.decision_status(loop, dict(action, allocation=m.allocation_id(other)), '1', other)


def test_h4_deterministic_model_band_uses_exact_direct_prices():
    from trottertracks.rpe_minimal_leaders import plan_prices
    from trottertracks.rpe_minimal_closing import bounds, price_axes
    market = Obj(data={'deterministic_delta':'1/20'})
    axes = [dict(physical_id=pid,axis=a,unit_price_RZ=101,
                 kind='DIRECT_COMPILED_RZ' if pid=='a' else 'CONDITIONAL_COMPILED_PRICE_MODEL')
            for pid in ('a','b') for a in 'XY']
    costs = {(q['physical_id'],q['axis']):q for q in axes}
    loop = Obj(leader_prices=Obj(axes=lambda x:x),samer=market,search=Obj(price_screen=None),
               state=dict(prices={'test':dict(methods={'PF':dict(axes=axes)})}))
    for method in ('FULL_PF','TRUNCATED_PF'):
        for formula in ('2nd','4th','4th(m5_best)'):
            case = dict(id='test',method=method,formula=formula,rounds=[dict(id='a',q=1),dict(id='b',q=99999)])
            assert plan_prices(case,dict(N_X=[2,0],N_Y=[0,1]),costs,market)==({},202+Fraction(2121,20))
            lo,real,missing,gain = bounds(case,dict(vector=[2,0,0,1]),price_axes(loop,case))
            assert not missing and lo==real==202+Fraction(1919,20)
            assert gain=={1:Fraction(101,20)}


def test_neighbor_dp_job_preserves_inputs(monkeypatch):
    import rpe_hchain_q3 as q3
    monkeypatch.setattr(q3, 'request_inputs', lambda req, expected_compiler:
                        ('h4', ['rows'], [3], 'h', 'target', 'source', 'identity'))
    monkeypatch.setattr(m, 'diagnostic', lambda packet, view, output, job, identity: job)
    case = dict(method='TRUNCATED_PF', formula='2nd', rounds=[dict(system='H4')])
    packet = dict(case=case, request=dict(route={}), plan=dict(compiler='old'), outcome={},
                  action=dict(binding={}, diagnostic=True))
    for formula, workers in [('2nd', 8), ('4th', 1)]:
        case['formula'] = formula
        assert m.execute(packet, 'view', None) == (
            'h4', ['rows'], [3], 'source', workers, 'h', 'target')
