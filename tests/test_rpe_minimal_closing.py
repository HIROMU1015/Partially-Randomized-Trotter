from fractions import Fraction as F
from types import SimpleNamespace as Obj
import json

from trottertracks.rpe_minimal_closing import remaining, thresholds, bounds, paths_per_cell, measurement_value, Closing, PASS, FAIL
from trottertracks.rpe_minimal_memory import CompileMemory
from trottertracks.rpe_minimal_monitor import Monitor


def test_limits_and_order():
    leader=dict(cid='a',upper=105,isolated=['a'],ordinary=dict(cid='b',upper=210))
    assert dict(thresholds(leader,'c',dict(status=PASS),1,2))==dict(main=100,ordinary=200)
    assert dict(thresholds(leader,'a',dict(job=1,status=PASS),1,2))=={}
    assert dict(thresholds(leader,'a',dict(job=3,status='INCONCLUSIVE'),1,2))['ordinary']==200
    for formula in ('2nd','4th','4th(m5_best)'):
        assert paths_per_cell('FULL_PF/'+formula)==paths_per_cell('TRUNCATED_PF/'+formula)==1
        assert paths_per_cell('PR_DF/'+formula)==8
        assert paths_per_cell('RTE/'+formula)==0


def test_closing_shared_fourth_measurement_stops_at_the_same_cut():
    group='PR_DF/4th'
    cell={'id':'shared'}
    market=Obj(p4_paths={('shared',2):'old'},jobs={})
    live=Obj(planner=None, paid={('shared',1)}, samer=market,
             cases={cid:{'rounds':[cell]} for cid in ('a','b')},
             search=Obj(leaders={}), precision=Obj(first={}))
    cl=Closing(live)
    cl.capacity=100
    cl.family_open={group:0}
    cl.budgets=lambda case,c:(50,10)
    info=dict(cid='winner',upper='105')
    for cid in live.cases:
        cl.groups[group][cid]=[(dict(job=cid,status=PASS),(98,98,set(),{0:4}))]
    cl.scan(group,info)
    assert set(cl.wanted[group])=={('shared',i) for i in (0,3,4,5,6,7)}
    assert cl.values[group]['shared',0]==2*measurement_value(4,2,60)
    assert measurement_value(4,2,60)>measurement_value(4,2,120)>measurement_value(1,2,120)
    cl.scan(group,dict(info,upper='100'))
    assert not cl.wanted[group] and not cl.values[group]


def test_componentwise_and_intervals():
    a=dict(vector=[1,4],status=PASS)
    b=dict(vector=[2,3],status='COST_PRUNED')
    row=dict(allocations=[a,b,dict(vector=[2,5],status='COST_PRUNED'),dict(status=FAIL)])
    assert list(remaining('c',row,{}))==[a,b]
    assert bounds({},a,[(2,0,4,False),(0,3,None,False)])==(2,14,{0},{0:2})


def test_band_floor_never_borrows_from_another_shape_or_axis():
    m=CompileMemory([])
    f=('test','2nd',1)
    m.observe(f,7,80)
    assert m.floor(f,4,False,500,1.25)==100
    assert m.floor(f,8,False,500,1.25)==500
    assert m.floor(f,7,True,500,1.25)==500
    assert m.reservation(f,5,500,500,1.25,10000,bands=True)==(100,False)
    assert m.reservation(f,5,500,500,1.25,10000)==(500,False)


def test_request_only_touches_eligible_queue(tmp_path):
    task=dict(key='k',priority=[8],kind='PREPARATION:compile',memory=100)
    l=Obj(planner=Obj(root=tmp_path,exhausted=lambda k:False),answers=Obj(pending={'k':task}),cases={})
    monitor=Monitor(Obj(l=l,capacity=200))
    (tmp_path/'ops').mkdir()
    p=tmp_path/'ops/requests.json'
    r=dict(kind='raise',id='r',target=dict(key='k'),reason='test',time=1)
    p.write_text(json.dumps([r]))
    monitor.requests({'n':dict(running=['k'])},dict)
    assert task['priority']==[8] and monitor.handled['r']['state']=='拒否'
    p.write_text(json.dumps([dict(r,id='r2')]))
    monitor.requests({},dict)
    assert task['priority']==[-1] and monitor.handled['r2']['state']=='適用中'


def test_raise_follows_new_work_until_removed_or_closed(tmp_path):
    group='FULL_PF/2nd'
    pending={}
    l=Obj(planner=Obj(root=tmp_path,exhausted=lambda k:False),answers=Obj(pending=pending))
    report={group:dict(state='範囲')}
    monitor=Monitor(Obj(l=l,capacity=200,report=report))
    (tmp_path/'ops').mkdir()
    p=tmp_path/'ops/requests.json'
    req=dict(kind='raise',id='r',target=dict(group=group),reason='dependency',time=1)
    p.write_text(json.dumps([req]))
    monitor.requests({},dict)
    assert monitor.handled['r']['count']==0
    for key in ('a','b'):
        monitor.restore()
        pending[key]=dict(key=key,priority=[7],contender=group,memory=100)
        monitor.requests({},dict)
        assert all(t['priority']==[-1] for t in pending.values())
    monitor.restore()
    p.write_text('[]')
    monitor.requests({},dict)
    assert not monitor.handled and pending['b']['priority']==[7]
    p.write_text(json.dumps([req]))
    monitor.requests({},dict)
    monitor.restore()
    report[group]['state']='許容幅の中'
    monitor.requests({},dict)
    assert monitor.handled['r']['state']=='済み' and pending['b']['priority']==[7]


def test_intervals_end_at_recovery():
    monitor=Monitor(Obj(l=Obj(planner=None)))
    def update(t,cpu=79.9,reason='dependency',waiting=None):
        row=dict(state='範囲',waiting=waiting or {},running={},next=dict(reason=reason))
        nodes={'n':dict(min_wait_bytes=2**30)}
        beat=dict(actual_cpu=cpu,actual_cpu_30m=cpu,mem_available=100*2**30,sampled_at=t)
        monitor.intervals({'g':row},nodes,{'n':beat},t)
        return row,nodes['n']
    update(1)
    row,node=update(2001)
    assert row['stalled_since']==node['idle_since']==1
    row,node=update(2002,cpu=88,waiting={'compile':1})
    assert 'stalled_since' not in row and 'idle_since' not in node
    assert update(2003,reason='判断待ち')[0]['flow_since']==2002
    assert update(2004)[0]['stalled_since']==2004
    assert 'stalled_since' not in update(2005,reason='規則上なし')[0]


def test_worker_actual_cpu_delta(monkeypatch,tmp_path):
    from trottertracks import rpe_minimal_worker as worker
    p=tmp_path/'stat'
    p.write_text('cpu 100 30 40 500 200 0 1 0 12 4\n')
    monkeypatch.setattr(worker.time,'monotonic',lambda:2.)
    monkeypatch.setattr(worker.os,'sysconf',lambda _:100)
    sample,actual=worker.cpu_sample(None,p)
    assert sample==(2.,171) and actual is None
    assert worker.cpu_sample((1.,21),p)[1]==1.5


def test_closing_same_priority_for_shared_work_across_orders():
    market=Obj(p4_paths={},jobs={})
    live=Obj(planner=Obj(assigned={},exhausted=lambda k:False), paid=set(), samer=market,
             answers=Obj(pending={}), leader_prices=Obj(pending={},adapter=True),
             cases={},search=Obj(leaders={}),precision=Obj(first={}))
    def offer(case,pid,cell,i,leader):
        assert leader
        live.answers.pending[pid,i]=dict(priority=[0,-1])
        return pid,i
    market.offer=offer
    cl=Closing(live)
    cl.capacity=100
    cl.family_open={}
    cl.budgets=lambda case,c:(50,c['seconds'])
    for formula,cost in [('2nd',20),('4th',10),('4th(m5_best)',10)]:
        group='PR_DF/'+formula
        cell=dict(id=formula,seconds=cost)
        live.cases[formula]=dict(rounds=[cell])
        cl.groups[group][formula]=[(dict(job=formula,status=PASS),(98,98,set(),{0:4}))]
        cl.scan(group,dict(cid='winner',upper='105'))
    # The slow second-order packet is outside the first construction window.
    inherited=('2nd',7)
    live.planner.assigned[inherited]=('worker',dict(leader_price=list(inherited),
        contender='PR_DF/2nd',priority=[0,4],number=23))
    cl.issue()
    assert live.answers.pending[inherited]['number']==23
    for _ in range(2):
        cl.issue()
        cl.priorities()
    tasks=live.answers.pending
    assert len(tasks)==24
    assert all(tasks[f,i]['contender']=='PR_DF/'+f for f,i in tasks)
    assert tasks['4th',0]['priority'][:3]==tasks['4th(m5_best)',0]['priority'][:3]
    assert [0,-1]<[0,0,0]<[0,3,1]<tasks['4th',7]['priority']<tasks['2nd',0]['priority']
    cl.scan('PR_DF/4th',dict(cid='winner',upper='100'))
    cl.issue()
    assert len(tasks)==16 and all(f!='4th' for f,i in tasks)
    pair=('4th(m5_best)',0)
    live.leader_prices.pending[pair]=pair
    tasks[pair]['priority']=[0,-1]
    cl.issue()
    cl.priorities()
    assert tasks[pair]==dict(priority=[0,-1]) and pair not in cl.pending


def test_cheap_terminal_gets_the_last_slot_before_precision():
    from trottertracks.rpe_minimal_loop import Round
    loop=Round.__new__(Round)
    loop.closing=True
    loop.planner=Obj(run=dict(screen_files={}),ops=dict(nodes={'here':dict(cpu=1)}),
                     assigned={},issues={},exhausted=lambda k:False)
    loop.answers=Obj(rows={},pending={})
    loop.state=dict(policy={})
    loop.checks=set()
    loop.actions=[('a',dict(kind='PRICE')),('b',dict(kind='TERMINAL'))]
    calls=[]
    loop.precision=Obj(available=True,seconds=0,
        offer=lambda slots,offered:calls.append('precision'),
        offer_upper=lambda slots,offered:calls.append('upper'))
    def decision(action,source,rank):
        calls.append((action['kind'],rank))
        loop.answers.pending[source]=dict(dependencies=[])
        return source
    loop.decision=decision
    loop.fill_checks(cpu_wait=False)
    assert loop.checks=={'b'} and calls==[('TERMINAL',1)]
    loop.actions.pop()
    loop.fill_checks(cpu_wait=False)
    assert calls[1:]==['precision','upper',('PRICE',0)]


def test_rte_reference_keeps_last_numbers_without_measurement_or_stall(tmp_path):
    group='RTE/2nd'
    prior=dict(state='上限なし',leader='old',upper=None,lower='123',competitors=9,undecided=5)
    (tmp_path/'status.json').write_text(json.dumps(dict(closing={group:prior})))
    cl=Closing(Obj(reference_ids={'ref'},planner=Obj(root=tmp_path)))
    cl.scan(group,dict(cid='changed'))
    row=cl.report[group]
    assert row['state']=='対象外（参考）' and group not in cl.targets and group not in cl.wanted
    assert all(row[k]==prior[k] for k in ('leader','upper','lower','competitors','undecided'))
    row.update(running={},waiting={},next=dict(reason='dependency'))
    cl.monitor.intervals(cl.report,{},{},1000)
    assert 'stalled_since' not in row


def test_reference_precision_not_offered_in_band_without_a_pass():
    from trottertracks.rpe_minimal_precision import Precision
    p=Precision.__new__(Precision)
    p.holds={}
    p.heads={'ref':(dict(job='ref-job'),{})}
    p.loop=Obj(reference_ids={'ref'},search=Obj(results={},price_screen=None),all_failed=set())
    assert not list(p.ordered())


def test_pr_open_minimum_uses_same_price_rule_in_kappa(monkeypatch):
    for formula in ('2nd', '4th', '4th(m5_best)'):
        check_pr_price_deferral(monkeypatch, formula)


def check_pr_price_deferral(monkeypatch, formula):
    import test_rpe_kappa_price_screen as fake
    from trottertracks.rpe_minimal_screen import WaveScreen
    from trottertracks.rpe_hchain_adaptive_scope import kappa_frontier
    monkeypatch.setattr(fake, 'FORM', formula)
    s = fake.scenario('H4')
    screen = WaveScreen(s.plan, s.cases, [s.winner], s.current, layers=[s.layer])
    group = 'PR_DF/' + formula
    screen.leaders[group] = (1, False, 'other')
    c = s.seed[0]
    row = dict(configuration_id=c['id'], minimum_status='NO_CONFIRMED_GRID_POINT',
               unresolved_competitors=1, allocations=[dict(status='INCONCLUSIVE')])
    original = dict(PR_DF=dict(by_configuration=[row]))
    aliases = {v['id']: c['id'] for v in s.seed[1:]}
    def frontier():
        result = screen.exploratory_results(original)
        return kappa_frontier(s.seed, result, aliases, relative_percent=5)[0]
    for status in ('NO_CONFIRMED_GRID_POINT', 'MSE_PASS_COST_UNAVAILABLE',
                   'PROVISIONAL_EVALUATED_MINIMUM'):
        row['minimum_status'] = status
        assert frontier()['status'] == 'CLOSED_BY_PRICE_RULE'
        assert 'determination_kappa' not in row
    if formula == '2nd':
        row['minimum_status'] = 'ESTIMATED_PRICE_DEFERRED'
        assert frontier()['status'] == 'CLOSED_BY_PRICE_RULE'
    assert screen._exploratory_row(dict(row,execution_hold=True)).get('determination_kappa') is None
    screen.leaders[group] = (1, False, c['id'])
    assert frontier()['status'] == 'WAITING_FOR_POINT'
    lower = sum(x*y for x,y in zip(screen._grid(0)[0], screen._prices(c,c)))
    screen.leaders[group] = (lower, False, 'other')
    assert frontier()['status'] == 'WAITING_FOR_POINT'


def test_explicit_p4_add_for_closed_pr_group():
    import pytest
    group='PR_DF/4th'
    cell=dict(id='pid')
    case=dict(method='PR_DF',formula='4th',prefix=7,rounds=[cell])
    pending={}
    def offer(c,pid,r,i,leader):
        assert (c,pid,r,i,leader)==(case,'pid',cell,7,'direct')
        pending['key']=dict(leader_price=[pid,i])
        return 'key'
    market=Obj(deferred=set(),p4_paths={},jobs={},offer=offer,
               current={('pid',a):dict(stage='P3') for a in 'XY'})
    loop=Obj(planner=Obj(assigned={}),answers=Obj(pending=pending),paid=set(),
             cases={'cid':case},samer=market,leader_prices=Obj(adapter='direct',pending={}))
    closing=Obj(l=loop,pending={},wanted={},groups={group:{'cid':[(dict(status=PASS),None)]}},
                capacity=48,budgets=lambda c,r:(21,2400))
    monitor=Monitor(closing)
    t=dict(kind='P4',physical_id='pid',path=7)
    target=dict(t,configuration_id='cid')
    for invalid in (t,dict(target,path=8),dict(target,physical_id='elsewhere'),dict(target,kind='compile')):
        with pytest.raises(ValueError):
            monitor.resolve(invalid,None)
    cpu,build=monitor.resolve(target,None)
    assert cpu==2400 and build()=='key' and not closing.pending
    assert pending['key']['priority']>[0,-.5] and list(monitor.groups(pending['key']))==[group]
    with pytest.raises(ValueError,match='already active'):
        monitor.resolve(target,None)
    pending.clear()
    closing.capacity=20
    with pytest.raises(ValueError,match='node memory'):
        monitor.resolve(target,None)
    loop.paid.add(('pid',7))
    with pytest.raises(ValueError,match='accepted'):
        monitor.resolve(target,None)


def test_excluded_b0i_series_keeps_receipts_out_of_selection(monkeypatch):
    from trottertracks import rpe_minimal_selector as sel
    method = 'TRUNCATED_PF'
    cases = {cid: dict(id=cid, method=method, formula='2nd', prefix=p, rounds=[{}]*12)
             for cid, p in [('cheap', 5), ('ordinary', 7)]}
    search = sel.IncrementalSearch()
    search.loop = Obj(cases=cases, b0i_excluded={'cheap'}, closing=None)
    rows = {cid: dict(configuration_id=cid, kind=method, key=cid, N_X=[1]*12)
            for cid in cases}
    for row in rows.values():
        search.changed(row)
    planner = Obj(answers=Obj(rows=rows, dirty=set(search.series)), issues={},
                  state=dict(problem=dict(search={}), cases=list(cases.values())))
    def select(method, candidates, accepted, policy):
        cid = candidates[0]['configuration_id']
        win = dict(configuration_id=cid, cost=1 if cid=='cheap' else 2, M=11, evidence=cid)
        return dict(scaled_shots=dict(all_M_best=win), by_configuration=[{}], pending_request=None)
    monkeypatch.setattr(sel, 'select', select)
    planner.record = lambda **kw: planner.state.update(kw)
    search.refresh(planner)
    assert not planner.issues
    assert search.leaders[method+'/2nd']['configuration_id'] == 'ordinary'
    assert list(search.allocations) == ['ordinary']
    assert search.series[method, 'cheap']['cheap'] is rows['cheap']
    search.loop.b0i_excluded.clear()
    search.refresh(planner)
    assert search.leaders[method+'/2nd']['configuration_id'] == 'cheap'
