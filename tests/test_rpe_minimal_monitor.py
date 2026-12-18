"""Synthetic requests only. No providers, simulating the planner dispatch boundary."""
from collections import defaultdict
from types import SimpleNamespace as NS
import json

import pytest
from trottertracks.rpe_minimal_monitor import Monitor, work
from trottertracks.rpe_minimal_planner import Answers

GIB = 2**30
AXES = dict(N_X=[2,4],N_Y=[2,4])
CASE = dict(id='c',method='FULL_PF',formula='2nd')
TARGET = dict(kind='q3',configuration_id='c',**AXES)


@pytest.fixture
def mon(tmp_path):
    p = NS(root=tmp_path, run={}, state={'dependencies':{'c':['sig']}}, answers=Answers(),
           assigned={}, ops=dict(nodes={'n':dict(cpu=96,memory=340*GIB)}),exhausted=lambda k:False)
    s = NS(cohorts={'FULL_PF/2nd':{'c'}},status={'leaders':{}},seed={'c'}, waiting=set(), unresolved=set(), consumers={},memory=NS(cells={}),
           floor_excluded=set(),wanted={},ordinary={},paths={},widths=NS(blocked=set()))
    template = dict(method='FULL_PF',configuration_id='c',route=dict(kind='fixed',plan='fixed'))
    search = NS(ready={('FULL_PF','c'):(None,template)},heads={'c':dict(AXES,origin='fixed')},
                offered=defaultdict(set))
    l = NS(planner=p, cases={'c':CASE}, answers=p.answers, stage1=s, search=search, excluded=set(),
           adaptive=NS(aliases={},retired_ids=set()),all_failed=set(),paid=set(),outputs={},checks=set())
    return Monitor(l)


def add(mon, target=TARGET, rid='x', memory=GIB, seconds=1, ready=True):
    mon.add({rid:dict(kind='add',target=target)},lambda t:dict(t,cpu=1,memory=memory,seconds=seconds),
            lambda t:ready,340*GIB)
    return mon.done[rid]


def test_contender_reclassified_without_changing_physical_key(mon):
    group = 'TRUNCATED_PF/2nd'
    task = dict(key='k', kind='PREPARATION:compile', compile_shape=('B0I','2nd',10),
                request=dict(preparation=dict(stage='compile', outputs=['prices/x-0.json'])))
    mon.p.answers.pending['k'] = task
    mon.loop.closing = NS(promote={})
    def check(state, kind):
        mon.account({'k':task}, {'n':dict(running=['k'] if state=='running' else [])}, set())
        assert [(s,g,k,n) for s,c in mon.summary.items() for (g,k),n in c.items() if n] == [
            (state,group,kind,1)]
    check('waiting','compile')
    mon.loop.closing.promote['k'] = group,1
    task['contender'] = group
    check('waiting','contender')
    mon.loop.closing.promote.clear()
    del task['contender']
    mon.p.assigned['k'] = 'n', task.copy()
    check('queued','compile')
    task['contender'] = group
    mon.loop.closing.promote['k'] = group,1
    check('running','compile')
    mon.p.assigned.clear()
    check('waiting','contender')
    mon.p.answers.pending.clear()
    mon.loop.closing.promote.clear()
    mon.account({}, {}, set())
    assert not mon.contenders and not mon.tags and not any(map(any, (c.values() for c in mon.summary.values())))


def test_closing_offers_are_not_assignments(mon):
    g = 'FULL_PF/2nd'
    report = dict(issued=5, accepted=1, state='範囲', competitors=3)
    mon.loop.closing = NS(promote={}, prices=NS(status={}), report={g:report}, errors={})
    mon.refresh = lambda: None
    mon.counts[g]['eligible'] = 1
    mon.loop.stage1.withdrawn = defaultdict(int)
    p = mon.p
    p.run['monitor_version'] = 1
    p.by_minute, p.monitor_counts, p.last_q3, p.repeated = {}, {}, {}, {}
    p.answers.rows['done'] = {}
    p.assigned = {k:('n',dict(key=k, contender=g, request={})) for k in ('done','active')}
    mon.report({}, {'n':dict(cpu=1,memory=GIB,version=1,running=['done','active'],queued=[])},
               [],set(),{},dict(issue_count=0,stalled=[],differences=[],preparation_failures=[]))
    data = json.loads((p.root/'monitor.json').read_text())['groups'][g]['closing']
    assert (data['issued'],data['offered'],data['accepted']) == (2,5,1)
    assert report['issued'] == 5


def test_read_once_and_cleanup(mon):
    assert mon.requests()=={}
    path=mon.p.root/'ops/requests.json'
    path.parent.mkdir()
    path.write_text(json.dumps([dict(id='bad'),dict(id='ok',reason='dependency',time=1,
                                                    target=TARGET,kind='add')]))
    rows=mon.requests()
    mon.add(rows,lambda t:dict(t,cpu=1,memory=1,seconds=1),lambda t:True,GIB)
    assert mon.done['bad']['state']=='refused'
    assert mon.done['ok']['state']=='waiting'
    path.write_text('[]')
    assert not mon.requests() and not mon.done


@pytest.mark.parametrize('target',[dict(TARGET,N_X=[2,3]),dict(TARGET,N_Y=[2,4.0]),
                                    dict(TARGET,configuration_id='unknown'),dict(TARGET,kind='neighbor_q3'),
                                    dict(kind='new_stage')])
def test_reject_non_frontier(mon,target):
    assert add(mon,target)['state']=='refused'
    assert not mon.p.answers.pending


def test_native_add_deduplicates_and_keeps_identity(mon):
    k=add(mon)['key']
    t=mon.p.answers.pending[k]
    assert t['dependencies']==['sig'] and t['request']['route']['plan']=='fixed'
    assert add(mon,rid='again')['state']=='refused'
    assert mon.p.answers.pending[k]==t
    mon.p.assigned[k]='n',t
    assert mon.results({'x':{}})['x']['state']=='issued'
    mon.p.answers.rows[k]={}
    mon.p.answers.pending.clear()
    assert add(mon,rid='accepted')['state']=='refused'


@pytest.mark.parametrize('args',[dict(memory=341*GIB),dict(seconds=96*7200+1),dict(ready=False)])
def test_no_dispatch(mon,args):
    assert add(mon,**args)['state']=='refused'
    assert not mon.p.answers.pending


def test_raise_waiting_only(mon):
    k=add(mon)['key']
    t=dict(mon.p.answers.pending[k],memory=GIB,cpu=1,seconds=5)
    tasks={k:t}
    req={'p':dict(kind='raise',target=dict(group='FULL_PF/2nd'))}
    assert mon.promote(req,tasks,{},2*GIB)=={k}
    assert t['priority'][0]==-4 and mon.p.answers.pending[k]['priority']==[0]
    mon.p.assigned[k]='n',t
    assert mon.results(req)['p']['state']=='active'
    assert not mon.promote(req,tasks,{'n':dict(running=[k])},2*GIB)
    assert mon.results(req)['p']['raised']==0
    mon.loop.stage1.waiting.add(k)
    assert not mon.promote({'held':dict(kind='raise',target=dict(key=k))},tasks,{},2*GIB)
    assert mon.results({'held':{}})['held']['state']=='held'


@pytest.mark.parametrize('level,kind,pr',[(-3,'compile',False),(-3,'P4',True),(-2,'calibration',True)])
def test_price_paths(mon,level,kind,pr):
    s=mon.loop.stage1
    c=dict(CASE,method='PR_DF',prefix=2) if pr else CASE
    target=dict(kind=kind,physical_id='id',path=2)
    s.wanted['id',2]=level,c,'id' if level==-2 else None,dict(id='id')
    s.spec=dict(adapter='fixed')
    def offer(case,cell,probe,i,leader):
        assert case==c and probe['id']=='id' and i==2
        mon.loop.answers.pending['k']=dict(key='k',priority=[0],samer_adapter='fixed',
            request=dict(preparation=dict(stage='compile',outputs=['prices/id-2.json'])))
        return 'k'
    s.offer=offer
    assert add(mon,dict(target,path=3),rid='unknown')['state']=='refused'
    mon.p.run['held_compile']={'held':dict(output='prices/id-2.json')}
    assert add(mon,target,rid='manual')['state']=='refused'
    mon.p.run.clear()
    assert add(mon,target)['state']=='waiting'
    assert mon.p.answers.pending['k']['priority']==[level]
    assert add(mon,target,rid='duplicate')['state']=='refused'


def test_held_leader_does_not_mask_open_precision(mon):
    l=mon.loop
    l.search.heads.clear()
    l.precision=NS(heads={'c':(dict(AXES,job='job'),None)},available=True,holds={},cached={})
    s=l.stage1
    s.wanted['x',0]=-3,CASE,None,dict(id='x')
    target=dict(kind='compile',physical_id='x',path=0)
    s.widths.blocked.add('x')
    assert mon.missing('FULL_PF/2nd') == dict(TARGET,kind='precision')
    assert add(mon,target)['reason']=='leader price deferred by width'
    assert not l.answers.pending
    l.closing=NS(suppressed=lambda t: True)
    l.answers.pending['a']=dict(key='a',kind='PREPARATION:compile',compile_shape=('FULL','2nd',0),
                                request=dict(preparation=dict(stage='compile',outputs=['prices/x-0.json'])))
    mon.account({}, {}, set())
    assert mon.bucket['price_deferred']=={'a'} and not mon.bucket['dependency']
    l.answers.pending.clear()
    s.widths.blocked.clear()
    assert mon.missing('FULL_PF/2nd') == target


def test_precision_current_stage_only(mon):
    l=mon.loop
    l.precision=NS(heads={'c':(dict(AXES,job='job'),None)},available=True,holds={},done=set(),
                   cached={},ordered=lambda:[('job',None)],action=lambda key,proof:None)
    def decision(packet,source,rank):
        l.answers.pending['v2']=dict(key='v2',priority=[2],dependencies=[source],precision_adapter='v2')
        return 'v2'
    l.decision=decision
    target=dict(TARGET,kind='precision')
    assert add(mon,target)['key']=='v2'
    assert l.checks=={'v2'} and l.answers.pending['v2']['priority']==[-0.5,0]
    assert add(mon,target,rid='again')['state']=='refused'


def test_shared_signal(mon):
    l=mon.loop
    l.cases['b']=dict(CASE,id='b',method='TRUNCATED_PF')
    l.stage1.consumers['sig']={'b','c'}
    task=dict(request=dict(preparation=dict(stage='signal',outputs=['signals/sig.json'])))
    assert work(l,task)==('signal',('FULL_PF/2nd','TRUNCATED_PF/2nd'))


def test_stale_running_signal_before_assignment(mon):
    mon.loop.cases['b'] = dict(CASE, id='b', method='TRUNCATED_PF')
    mon.loop.stage1.consumers['sig'] = {'b', 'c'}
    task = dict(key='s', request=dict(preparation=dict(stage='signal', outputs=['signals/sig.json'])))
    beat = {'n': dict(running=['s'])}
    assert mon.account({}, beat, set()) == {'s'}
    # The selector can cache ownership before the next worker heartbeat.
    mon.describe('s', task)
    mon.p.assigned['s'] = 'n', task
    mon.account({'s': task}, beat, set())
    live = mon.summary['running'].copy()
    mon.p.assigned.clear()
    mon.account({}, {}, set())
    assert not any(mon.summary['running'].values()), mon.summary['running']
    assert live == {('FULL_PF/2nd', 'signal'): 1, ('TRUNCATED_PF/2nd', 'signal'): 1}


def test_continuous_group_raise(mon):
    k=add(mon)['key']
    task=mon.p.answers.pending[k]
    req={'p':dict(kind='raise',target={'group':'FULL_PF/2nd'})}
    for key in (k,'new'):
        tasks={key:dict(task,key=key,memory=1)}
        assert mon.promote(req,tasks,{},GIB)=={key}
        assert tasks[key]['priority']==[-4,0]
    assert mon.results(req)['p']['raised']==1
    mon.loop.stage1.status['leaders']['FULL_PF/2nd']=dict(closed_eta_5=True)
    assert not mon.promote(req,{k:dict(task,memory=1)}, {},GIB)
    assert mon.results(req)['p']['state']=='done'


def test_duration_transitions(mon):
    mon.p.clock=lambda:5
    mon.p.beats={'n':(1,0,{})}
    group=dict(work={},state='range',next={'reason':'reservation'})
    node=dict(actual_cpu=79,mem_available=100*GIB)
    for stamp in (12,2500):
        g,n=group.copy(),node.copy()
        mon.durations({'g':g},{'n':n},stamp)
        assert g['inactive_since']==n['idle_since']==12
    g=dict(group,work=dict(queued=dict(compile=1)))
    n=dict(node,actual_cpu=80)
    mon.durations({'g':g},{'n':n},2600)
    assert 'inactive_since' not in g and 'idle_since' not in n
    assert g['moving_since']==2600
    mon.durations({'g':group},{'n':node},2700)
    assert group['inactive_since']==node['idle_since']==2700
    for reason in ('no_rule_work','user_decision'):
        g=dict(work={},state='range',next=dict(reason=reason))
        mon.durations({'g':g},{},2800)
        assert g['inactive_since']==2700


def test_heartbeat_delta():
    from trottertracks.rpe_minimal_worker import Worker
    worker=Worker.__new__(Worker)
    worker.cpu_ticks=iter([(120,400),(150,460)]).__next__
    worker.clock=iter([0,12,15]).__next__
    assert worker.heartbeat_usage(96,GIB)['actual_cpu'] is None
    assert worker.heartbeat_usage(96,GIB)['actual_cpu']==48
    assert worker.heartbeat_usage(96,2*GIB)==dict(actual_cpu=48,mem_available=2*GIB)


def test_new_pr_wave_visible_before_pricing_observes_its_first_q3(mon):
    from trottertracks.rpe_minimal_pr_width import PRWidths
    l, p = mon.loop, mon.p
    l.closing = NS(promote={}, prices=NS(status={}), report={}, errors={})
    l.cases.clear()
    l.search.allocations = {}
    s = l.stage1
    s.monitor_dirty, s.monitor_bounds, s.upper = set(), set(), {}
    s.withdrawn = defaultdict(int)
    s.pr_widths = PRWidths('H8')
    p.run['monitor_version'] = 1
    p.by_minute, p.monitor_counts, p.last_q3, p.repeated = {}, {}, {}, {}
    def report():
        mon.report({}, {}, [], set(), {}, dict(issue_count=0,stalled=[],differences=[],preparation_failures=[]))
        return json.loads((p.root/'monitor.json').read_text())['groups']
    assert not report()
    cell = dict(id='unseen', method='PR', formula='2nd', system='H8', prefix=9, K=2, R_outer=10)
    for cid in ('a','b'):
        l.cases[cid] = dict(id=cid,method='PR_DF',prefix=9,formula='2nd',rounds=[cell])
        s.monitor_dirty.add(cid)
    assert report()['PR_DF/2nd']['pr_cells']['competitor']['outside']==1
    assert not s.pr_widths.cells
    l.all_failed.add('a')
    s.monitor_dirty.add('a')
    assert report()['PR_DF/2nd']['pr_cells']['competitor']['outside']==1
    l.paid.update(('unseen',i) for i in range(8))
    assert report()['PR_DF/2nd']['pr_cells']['competitor']['outside']==0


def test_raise_applies_before_precision_window(mon):
    from trottertracks.rpe_minimal_precision import Precision
    l=mon.loop
    mon.p.monitor=mon
    prec=Precision(l,{})
    prec.heads={'c':(dict(job='last'),None)}
    jobs=['pilot','first','last']
    prec.pilot_jobs={'pilot'}
    prec.ordered=lambda: ((k,None) for k in jobs)
    prec.cached={k:k for k in jobs}
    l.planner.exhausted=lambda k:False
    path=mon.p.root/'ops/requests.json'
    path.parent.mkdir()
    group='FULL_PF/2nd'
    def window():
        mon.requests()
        l.answers.pending.update({k:dict(priority=[]) for k in jobs})
        offered=set()
        prec.offer(2,offered)
        return offered
    assert window()=={'pilot','first'}
    path.write_text(json.dumps([dict(id='r',target=dict(group=group),kind='raise',reason='inactive',time=1)]))
    assert window()=={'pilot','last'}
    jobs.append('new')
    prec.cached['new']='new'
    prec.heads['c']=(dict(job='new'),None)
    assert window()=={'pilot','new'}
    l.stage1.status['leaders'][group]=dict(closed_eta_5=True)
    assert window()=={'pilot','first'}
    l.stage1.status['leaders'].clear()
    path.unlink()
    assert window()=={'pilot','first'}


def test_progress_counts_both_competitors_and_names_waits():
    from trottertracks.rpe_minimal_monitor import progress_values, waiting_for
    data = dict(state='range', upper=42, competitors=10, undecided=4, closing=dict(ordinary=7),
                pr_cells=dict(competitor=dict(outside=2)))
    assert progress_values(data) == progress_values(dict(data,work={'queued':2}))
    assert progress_values(data) != progress_values(dict(data,closing=dict(ordinary=0)))
    assert waiting_for('H6','PR_DF/4th',data,set())=='2次・吉田の層の外の幅'
    assert not waiting_for('H8','PR_DF/4th',data,set())
    g='FULL_PF/4th(m5_best)'
    assert waiting_for('H8',g,dict(data,upper=None),{g})=='008 H8 '+g+' 決定論の幅'
    assert not waiting_for('H8',g,dict(data,upper=None),set())


def test_h6_b0i_lower_bounds_need_individual_keys(mon):
    from trottertracks.rpe_minimal_monitor import H6_B0I_CLOSING_KEYS
    from trottertracks.rpe_minimal_worker import backfill_size, ordering, reserve_compile_head
    group = 'TRUNCATED_PF/2nd'
    mon.p.run['molecule'] = 'H6'
    mon.counts[group] = {'eligible': 2}
    a,b = sorted(H6_B0I_CLOSING_KEYS)
    tasks = {k:dict(key=k, kind='PREPARATION:compile', contender=group, price_units=12,
                    request={}, priority=[2**60, 4, 12, k], memory=12083379200, seconds=140)
             for k in (a,b,'other')}
    tasks[a].update(memory=35898280960, seconds=558)
    req = {'group':dict(kind='raise', target=dict(group=group))}
    assert not mon.promote(req, tasks, {}, 340*GIB)
    req.update({k:dict(kind='raise',target=dict(key=k)) for k in tasks})
    mon.loop.stage1.waiting.add(a)
    assert not mon.promote(req, tasks, {'n':dict(running=[b])}, 340*GIB)
    mon.loop.stage1.waiting.clear()
    mon.p.run['molecule'] = 'H8'
    assert not mon.promote(req, tasks, {}, 340*GIB)
    mon.p.run['molecule'] = 'H6'
    assert mon.promote(req, tasks, {}, 340*GIB) == {a,b}
    assert mon.promotions['group']['raised'] == 0 and tasks['other']['priority'][0] == 2**60
    for k in (a,b):
        assert reserve_compile_head(tasks[k]) and not backfill_size(tasks[k], h6=True)
        assert ordering(tasks[k]) < ordering(dict(priority=[-3], key='leader', seconds=99))
