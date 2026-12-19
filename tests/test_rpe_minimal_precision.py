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


def test_h6_v2_peak_bands_do_not_mix_pure_rte_and_active_precision():
    from types import SimpleNamespace
    from trottertracks.rpe_minimal_planner import precision_band, precision_memory
    cases = dict(f=dict(method='FULL_PF'), b=dict(method='TRUNCATED_PF'),
                 p=dict(method='PR_DF', prefix=2), r=dict(method='PR_DF', prefix=0))
    loop = SimpleNamespace(cases=cases, answers=SimpleNamespace(
        rows={k: dict(configuration_id=k) for k in cases}))
    gib = 2**30
    from trottertracks.rpe_phase2_memory import V2Memory
    peaks = V2Memory('H6')
    peaks.observe(cases['r'], 12*gib)
    peaks.observe(cases['p'], 3*gib)
    def size(k):
        return precision_memory(loop, k, peaks, 1.25, 14*gib)
    assert precision_band(loop, 'r') == 'RTE'
    assert size('f') == size('b') == 2_437_191_680
    assert size('r') == size('unknown') == 14*gib
    assert size('p') == 3.75*gib
    peaks.observe(cases['b'], 4*gib + 1)
    assert size('b') == 5*gib + 2


def test_h6_neighbor_dp_packet(monkeypatch):
    import rpe_hchain_q3 as q3
    monkeypatch.setattr(q3, 'request_inputs', lambda req, expected_compiler:
                        ('h6', ['rows'], [3], 'h', 'target', 'source', 'identity'))
    monkeypatch.setattr(m, 'diagnostic', lambda packet, view, output, job, identity: job)
    case = dict(method='TRUNCATED_PF', formula='2nd', rounds=[dict(system='H6')])
    packet = dict(case=case, request=dict(route={}), plan=dict(compiler='old'), outcome={},
                  action=dict(binding={}, diagnostic=True,terminal={}))
    for formula, workers in [('2nd',8), ('4th',1)]:
        case['formula'] = formula
        assert m.execute(packet, 'view', None) == ('h6',['rows'],[3],'source',workers,'h','target')


def test_failed_v2_supersedes_only_named_failure_once():
    from trottertracks.rpe_minimal_loop import Round
    l, p, _ = setup()
    l.precision = p
    p.grid_only = True
    l.stage1 = True
    l.plan.update(binding={}, compiler={}, owner='owner', provider_contract={})
    l.planner.run['inputs'] = 'inputs'
    l.answers.rows['1'].update(directory='original', ended=1)
    l.dispatch_check = lambda packet, source, rank: packet
    old = dict(key='failed', kind='PREPARATION:determination', precision='1',
               outcome_status='PREPARATION_FAILED', failure_phase='PROVIDER_RETURN')
    l.answers.rows['failed'] = old
    action = p.action('1', None)
    original = Round.decision(l, action, '1', 7)
    assert 'retry_of' not in original
    p.config['retry_failed_v2'] = {'1':'failed'}
    retry = Round.decision(l, action, '1', 7)
    assert retry == dict(original, retry_of='failed')
    assert p.retry_of('2') is None
    for mismatch in (dict(precision='2'), dict(outcome_status='PREPARATION_COMPLETE'),
                     dict(failure_phase='other'), dict(diagnostic='1')):
        l.answers.rows['failed'] = dict(old, **mismatch)
        assert p.retry_of('1') is None
    l.answers.rows['failed'] = old
    l.answers.rows['retry'] = dict(old, key='retry')
    assert Round.decision(l, action, '1', 7) == retry
    p.ordered = lambda: iter([('1', None)])
    l.decision = lambda a, k, rank: 'retry'
    offered = set()
    p.offer(1, offered)
    assert not offered and '1' in p.holds and l.answers.rows['failed'] == old


def test_issued_v2_keeps_adapter_and_key_after_restore():
    l,p,d = setup()
    p.available = p.grid_only = True
    l.answers.pending = {}
    l.planner.assigned = {'issued': ('node',dict(precision_adapter='old',dependencies=['1']))}
    l.planner.exhausted = lambda k: False
    l.checks = set()
    p.ordered = lambda: iter([('1', None)])
    p.dispatch(5)
    assert not p.holds and l.checks == {'issued'}
    assert l.answers.pending['issued']['precision_adapter']=='old'
    a = p.action('1',None)
    d.update(precision=a['binding'],request_id=a['id'],pilot=False)
    p.accept(dict(d,early_stop=True,stop_round=1),restored=True)
    assert p.done=={'1':m.PASS}


def test_price_filter_keeps_original_head_promotions_and_materialized_work():
    l,p,_=setup()
    g='FULL_PF/2nd'
    l.cases['c'].update(method='FULL_PF')
    l.search.results={}
    l.search.price_screen=None
    l.planner.monitor=Obj(done={},raised_groups=set())
    l.planner.issues={}
    l.planner.assigned={}
    l.planner.exhausted=lambda k:False
    l.stage1=Obj(upper={g:(100,True,'leader')},retry=False,cohorts={g:{'c'}})
    l.paid=set()
    l.all_failed=set()
    a=p.heads['c'][0]
    a.update(vector=(1,1))
    p.heads={'c':(a,None)}
    p.grid_only=p.available=True
    p.config['skip_overpriced_heads']=True
    pr=dict(cid='leader',upper='100',classification='ordinary',group_close_ready=True)
    l.closing=Obj(active={g},dirty=set(),market=l.stage1,prices=Obj(status={g:pr}),
                  errors={},groups={g:{'c':[(a,(0,101,{0},{}))]}})
    l.answers.pending={'old':dict(priority=[-0.5,7])}
    l.checks={'old'}
    p.cached={'1':'old'}
    p.dispatch(2)
    assert list(p.ordered())==[] and 'old' in p.deferred
    assert 'old' in l.answers.pending and p.heads['c'][0] is a and not p.holds
    p.dispatch(2,{'raise':dict(kind='raise',target=dict(key='old'))})
    assert not p.deferred
    p.protected.clear()
    p.pilot_jobs.add('1')
    assert list(p.ordered())==[('1',None)]
    p.pilot_jobs.clear()
    l.planner.monitor.raised_groups.add(g)
    assert list(p.ordered())==[('1',None)]
    l.planner.monitor.raised_groups.clear()
    assert not list(p.ordered())
    l.closing.groups[g]['c']=[(a,(0,100,set(),{}))]
    p.dispatch(2)
    assert not p.deferred and l.checks=={'old'}
    assert list(p.ordered())==[('1',None)]


def staged():
    l, _, _ = setup()
    l.stage1 = True
    l.planner.run['molecule'] = 'H8'
    l.planner.assigned = {}
    l.planner.exhausted = lambda k:False
    l.adaptive = Obj(aliases=set())
    l.state.update(decisions=[],intermediate=[])
    l.answers.pending = {}
    l.checks = set()
    p = m.Precision(l,dict(allocations=[]))
    p.refresh(set(),[])
    return l,p


def receipt(a, status):
    b = a['binding']
    return dict(precision=b,evaluator=m.VERSION,request_id=a['id'],allocation=b['allocation'],
                status=status,MSE_lower='0',MSE_upper='1' if status=='INCONCLUSIVE' else str(m.LIMIT),
                pilot=False)


def test_small_first_final_once_and_legacy_pilot():
    l,p = staged()
    a = p.action('1',None)
    assert a['binding']['frontier']==2048
    p.config.update(allocations=[a['allocation']],pilot='old')
    assert p.action('1',None)['binding']['frontier']==8192
    p.config['allocations'].clear()
    d = receipt(a,m.PASS)
    p.accept(d)
    p.accept(d)
    assert p.done=={'1':m.PASS} and p.counts[m.PASS]==1 and not p.intermediate
    assert not p.heads and p.overrides=={'1':m.PASS}


def test_intermediate_recovery_single_second_and_rollback(tmp_path):
    import json
    from trottertracks.rpe_minimal_planner import Planner
    l,p = staged()
    l.answers.rows['1'].update(N_X=[2,3],N_Y=[2,3])
    a = p.action('1',None)
    assert a['binding']['pairs']==9+2048*16
    d = receipt(a,'INCONCLUSIVE')
    (tmp_path/'DECISION_RESULT.json').write_text(json.dumps(d))
    d['certificate'] = str(tmp_path/'MSE_PROOF.json.gz')
    p.accept(d)
    assert not p.done and not p.report()['undecided'] and 'c' in p.heads
    Planner.apply(l,dict(new_intermediate=[d]))
    restored = m.Precision(l,p.config)
    restored.initial_frontier = lambda:8192
    restored.restore()
    assert restored.intermediate==p.intermediate and not restored.done
    second = restored.action('1',None)
    b = second['binding']
    assert b['frontier']==8192 and b['pairs']==9+8192*16
    assert second==p.action('1',None) and b['previous']['request_id']==a['id']
    assert m.previous_interval(b['previous'],a['binding'],(0,1))==(0,1)
    with pytest.raises(ValueError):
        m.previous_interval(b['previous'],dict(a['binding'],plan='other'),(0,1))
    assert second['id']!=m.digest({k:v for k,v in b.items() if k!='previous'})
    assert restored.action('2',None)['binding']['frontier']==8192
    calls = []
    def decision(action,source,rank):
        calls.append(action)
        l.answers.pending['second'] = {}
        return 'second'
    l.decision = decision
    restored.ordered = lambda:iter([('1',None)])
    restored.available = True
    restored.dispatch(1)
    restored.dispatch(1)
    assert calls==[second]
    final = receipt(second,'INCONCLUSIVE')
    restored.accept(final)
    assert not restored.intermediate and restored.report()['undecided']==1
    Planner.apply(l,dict(new_decisions=[final]))
    again = m.Precision(l,p.config)
    again.restore()
    assert again.done==restored.done and not again.intermediate and not again.holds


@pytest.mark.parametrize('frontier',[2048,8192])
def test_rollback_keeps_issued_packet_and_receipt(frontier):
    l,p = staged()
    a = p.action('1',None,frontier=frontier)
    p.initial_frontier = lambda:8192
    p.available = True
    p.ordered = lambda:iter([('1',None)])
    l.planner.assigned['assigned'] = 'node',dict(precision_adapter='issued',dependencies=['1'])
    p.dispatch(2)
    assert l.checks=={'assigned'} and not p.holds
    p.accept(receipt(a,m.PASS))
    assert p.done=={'1':m.PASS}


def test_shared_profile_survives_keeper_local_copy(tmp_path,monkeypatch):
    import json
    from trottertracks import rpe_minimal_loop as loop
    monkeypatch.setattr(loop,'__file__',str(tmp_path/'scratch/src/trottertracks/loop.py'))
    target = tmp_path/'shared/rev-f6453accdf4/transport'
    target.mkdir(parents=True)
    profile = dict(preparation_adapter_root=str(target))
    (target/'v2_adapter.json').write_text(json.dumps(profile))
    assert loop.staged_profile(tmp_path/'shared/run')==profile
