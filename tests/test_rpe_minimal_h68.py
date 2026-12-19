"""Artificial fixed-grid and price packets. No provider, compiler or Q3 calls."""
from fractions import Fraction
from types import SimpleNamespace as NS
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
from trottertracks import rpe_minimal_h68 as h
from trottertracks.rpe_minimal_wave import allocation_menu
from trottertracks.rpe_hchain_determination import FAIL
from run_rpe_hchain_preparation import leaves


def case(cid, r, q=16, prefix=2, method='PR_DF'):
    cell = dict(id=cid, q=q, system='H8', formula='2nd', prefix=prefix,
                method='PR' if method == 'PR_DF' else 'FULL', K=2, R_outer=r,
                actual_step=dict(numerator=1,denominator=2), m=0)
    return dict(id=cid, rounds=[cell], formula='2nd', prefix=prefix, K=2,
                width_over_h='1', M=0, method=method)


def setup(*cases):
    policy = dict(grid=dict(min_k=0,max_k=1,divisor=1),compare_paper=False)
    state = dict(adaptive=dict(seed_ids=[]), problem=dict(search=dict(scaled_shots=policy)),
                 prices={},terminal_minima={},entries={})
    loop = NS(state=state, cases={c['id']:c for c in cases}, paid=set(), worker=None,
              search=NS(results={}, allocations={}), answers=NS(rows={},pending={}),
              planner=NS(issues={},run=dict(molecule='H8'),ops={},assigned={}))
    for c in cases:
        cid = c['id']
        loop.search.results[c['method'],cid] = dict(M=0, N_X=[1], N_Y=[2],cost=100)
    return h.StageOne(loop, {})


def test_known_grid_requires_matching_history_and_floor():
    stage = setup(case('a',1))
    loop = stage.loop
    rows = []
    for i,v in enumerate(allocation_menu(0,stage.shots)):
        shots = dict(N_X=list(v[::2]),N_Y=list(v[1::2]))
        loop.answers.rows[i] = dict(shots,configuration_id='a',kind='PR_DF',outcome_status=FAIL)
        rows.append(dict(shots,job=i,smallest_grid_k=i,vector=v,status=FAIL))
    loop.search.allocations['a'] = dict(configuration_id='a',minimum_status='NO_GRID_POINT_MEETS_LIMIT',
                                         allocations=rows)
    stage.classify({'a'})
    assert loop.all_failed == {'a'}
    loop.answers.rows[0]['N_Y'] = [999]
    stage.classify({'a'})
    assert not loop.all_failed
    floor = rows[0]['N_Y'][0]+1
    rows[0].update(job=None,reason='TERMINAL_SHOT_FLOOR',minimum_terminal_shots=floor)
    loop.state['terminal_minima']['a'] = floor
    stage.classify({'a'})
    assert loop.all_failed
    rows[-1]['status'] = 'INCONCLUSIVE'
    stage.classify({'a'})
    assert not loop.all_failed


def test_same_r_then_winner_only_and_switch(monkeypatch):
    a,b,z,rte = case('a',1),case('b',2),case('z',5,prefix=3),case('rte',999,prefix=0)
    stage = setup(a,b,z,rte)
    stage.loop.search.results['PR_DF','z']['cost'] = 121
    def probes(cases, pid, worker):
        cell = cases[0]['rounds'][0]
        return [dict(anchors=[dict(cell,id=f'{pid}-{q}',q=q) for q in (1,2,4)])]
    monkeypatch.setattr(h,'samer_designs',probes)
    def pay(pid, n, v):
        for i in range(n):
            stage.loop.paid.add((pid,i))
            stage.samples[pid,i] = dict(X=v,Y=2*v)
    stage.refresh(set())
    assert len(stage.wanted) == 80
    assert {p[0] for p in stage.wanted} == {f'{x}-{q}' for x in 'ab' for q in (1,2,4)}
    for x in 'ab':
        for q,n in [(1,8),(2,8),(4,24)]:
            pay(f'{x}-{q}',n,q+(x=='b'))
    stage.refresh(set())
    assert stage.costs == {'a':80,'b':85} and not stage.upper
    assert set(stage.wanted) == {('a',i) for i in range(8)}
    raw = dict(configuration_id='a',best=dict(cost=100))
    assert stage.project([raw])[0]['best']['cost'] == 80 and raw['best']['cost'] == 100
    pay('a',8,19)
    assert stage.refresh(set()) == {'a'}
    assert set(stage.wanted) == {('b',i) for i in range(8)}
    pay('b',8,17)
    stage.refresh(set())
    assert stage.upper == {'PR_DF/2nd':(85,False,'b')}
    assert stage.changes['PR_DF/2nd'] == 1
    assert not stage.strict(b)
    leader = stage.status['leaders']['PR_DF/2nd']
    assert leader['upper'] == leader['price_upper'] == '85'
    assert leader['closure']['unmeasured'] == 1
    stage.closure['b'] = 'WITHIN_STRICT_TOLERANCE'
    stage.refresh({('PR_DF','b')})
    assert stage.strict(b) and stage.upper == {'PR_DF/2nd':(85,False,'b')}
    assert stage.status['leaders']['PR_DF/2nd']['closure']['strict'] == 1


def test_pr_closure_summary_keeps_strict_threshold_separate():
    from trottertracks.rpe_minimal_h68_closing import Frontier
    c = case('a',1)
    c['rounds'] += [case(pid,1)['rounds'][0] for pid in 'bcd']
    stage = setup(c)
    stage.loop.state['entries']['a'] = dict(signal_closure={'0':dict(status='WITHIN_STRICT_TOLERANCE')})
    stage.closure.update(b='WITHIN_EXPLORATORY_TOLERANCE',c='OUTSIDE_TOLERANCE')
    assert stage.closure_summary(c)==dict(cid='a',rounds=4,strict=1,unmeasured=1,exploratory=1,outside=1)
    assert not stage.strict(c)
    assert Frontier.ready(None,c)
    assert not Frontier.ready(None,case('pure',1,prefix=0))
    stage.closure.update({pid:'WITHIN_STRICT_TOLERANCE' for pid in 'bcd'})
    assert stage.strict(c)


def test_only_short_q_and_worker_path_numbers():
    c = case('b',7,3)
    stage = setup(c)
    stage.refresh(set())
    assert len(stage.wanted) == 8 and all(x[2] is None for x in stage.wanted.values())
    for system in ('H6','H8'):
        probe = dict(c['rounds'][0],q=4,system=system)
        plan = dict(scope=dict(price_paths=8),binding=dict(system=system),cases=[],
                    designs=[dict(anchors=[probe],holdout=None)],samer_calibration='b')
        assert next(leaves(plan,'compile',[('b',23)]))[1] == 23
        with pytest.raises(ValueError):
            list(leaves(plan,'compile',[('b',24)]))
        probe['prefix'] = 0
        with pytest.raises(ValueError):
            list(leaves(plan,'compile',[('b',0)]))


def test_deterministic_replaces_only_direct_axes_and_uses_strict_lower():
    c = case('a',None,method='FULL_PF')
    stage = setup(c)
    stage.loop.state['prices']['a'] = dict(methods=dict(p=dict(axes=[
        dict(physical_id='a',axis=axis,kind='MODEL',unit_price_RZ=500) for axis in 'XY'])))
    stage.refresh(set())
    assert set(stage.wanted) == {('a',0)} and not stage.upper
    assert stage.lower(c,(1,2)) == 0
    stage.loop.paid.add(('a',0))
    stage.samples['a',0] = dict(X=8,Y=9)
    stage.refresh(set())
    assert stage.upper['FULL_PF/2nd'][0] == 26
    assert stage.allocation('a',(1,2)) is None
    assert stage.allocation('a',(2,2))['lower'] == '34'
    assert h.fit(8,[dict(X=q,Y=q) for q in (1,2,4)])['Y'] == Fraction(8)


def test_signal_mapper_keeps_exact_same_source():
    from rpe_minimal_preparation import include_mapper
    name = 'src/trottertracks/rpe_hchain_mapper.py'
    profiles = [dict(stage=stage,profile=dict(preparation_adapter_root='root',
        preparation_adapter_manifest=dict(commit='fixed',files=files)))
        for stage,files in [('signal',{}), ('compile',{name:'fixed-mapper'})]]
    profile = dict(preparation_profiles=profiles)
    dst = profiles[0]['profile']['preparation_adapter_manifest']['files']
    include_mapper(profile,dict(required_adapter_files={name:'changed'}))
    assert not dst
    include_mapper(profile,dict(required_adapter_files={name:'fixed-mapper'}))
    assert dst == {name:'fixed-mapper'}


def test_old_compile_and_audit_hold_on_actual_admission_and_release():
    stage = setup(case('x',1))
    stage.classified = True
    stage.unresolved = {'edge','large','audit','owned'}
    def item(n,kind='compile',level=8):
        return dict(kind='PREPARATION:'+kind, priority=[level], memory=n, seconds=360, cpu=2)
    edge = 16 * 2**30
    pending = dict(edge=item(edge), large=item(edge+1), audit=item(edge+2,'audit'),
                   owned=item(edge+1), direct=item(edge+1,level=-3), shared=item(edge+1,level=-1))
    tasks = pending.copy()
    stage.defer(tasks, {'owned'})
    assert set(pending)-tasks.keys() == {'large','audit'}
    assert stage.status['hold']['cpu_hours'] == .4 and stage.status['hold']['small'] == 1
    stage.pass_cells.add('cell')
    pending['audit']['request'] = dict(preparation=dict(outputs=['prices/cell-0.json']))
    stage.rank('audit',pending['audit'])
    tasks = pending.copy()
    stage.defer(tasks, {'owned'})
    assert 'audit' in tasks and stage.status['hold']['returned'] == 1
    stage.classified = False
    tasks = pending.copy()
    stage.defer(tasks, {'owned'})
    assert tasks == pending and not stage.status['hold']['available']


def test_v2_only_next_allocation_all_failed_and_restore():
    from trottertracks import rpe_minimal_precision as m
    stage = setup(case('x',1))
    loop = stage.loop
    loop.root,loop.plan,loop.stage1,loop.adaptive = 'run',dict(target=0),stage,NS(aliases=set())
    loop.upper = lambda k: Fraction(1)
    loop.answers.dirty = set()
    loop.planner.run.update(fixed_plan_sha256='plan')
    row = dict(configuration_id='x',allocations=[],minimum_status='NO_CONFIRMED_GRID_POINT')
    loop.search.allocations['x'] = row
    for i,v in enumerate(allocation_menu(0,stage.shots)):
        shots = dict(N_X=list(v[::2]),N_Y=list(v[1::2]))
        loop.answers.rows[i] = dict(shots,configuration_id='x',kind='PR_DF',outcome_status='INCONCLUSIVE',
                                    MSE_lower=0,MSE_upper=1)
        row['allocations'].append(dict(shots,job=i,smallest_grid_k=i,vector=v,status='INCONCLUSIVE'))
    config = dict(allocations=[])
    p = loop.precision = m.Precision(loop,config)
    loop.state['decisions'] = []
    for i,x in enumerate(row['allocations']):
        p.refresh({('PR_DF','x')},[])
        a,proof = p.heads['x']
        assert a['job']==i and proof is None
        action = p.action(i,proof)
        b = action['binding']
        assert b['terminal'] is None and b['frontier']==2048 and b['version']==m.VERSION
        d = dict(precision=b,evaluator=m.VERSION,request_id=action['id'],allocation=b['allocation'],
                 status=m.FAIL,MSE_lower='1',MSE_upper='1',pilot=False)
        with pytest.raises(ValueError):
            p.accept(dict(d,precision=dict(b,frontier=65536)))
        p.accept(d)
        loop.state['decisions'].append(d)
        x['status'] = FAIL
    row['minimum_status'] = 'NO_GRID_POINT_MEETS_LIMIT'
    stage.classify({'x'})
    assert loop.all_failed == {'x'}
    restored = m.Precision(loop,config)
    restored.restore()
    assert restored.overrides == p.overrides
    assert all(x['outcome_status']=='INCONCLUSIVE' for x in loop.answers.rows.values())


def test_cached_v2_uses_original_q3_and_shared_or_published_cas(tmp_path, monkeypatch):
    import json
    import rpe_hchain_q3 as q3
    import run_rpe_phase2_resolution as res
    from trottertracks import rpe_minimal_precision as m
    from trottertracks.rpe_minimal_import import scientific_key
    c = case('x', 1)
    binding = dict(system='H8')
    plan = dict(binding=binding, target=0, compiler='compiler',owner='owner')
    cache = tmp_path/'inputs'
    (cache/'aa').mkdir(parents=True)
    (cache/'aa'/'aa').write_text('shared')
    published = tmp_path/'results/inputs'
    published.mkdir(parents=True)
    (published/'bb').write_text('new')
    req = dict(request_id='original',configuration_id='x',method=c['method'],N_X=[1],N_Y=[1],
               route=dict(binding=binding,input_storage='HCHAIN_Q3_CAS_V1',
                          configurations=dict(x=dict(configuration=dict(sha256='aa'),
                                                     signal_packet=dict(sha256='bb')))))
    (tmp_path/'REQUEST.json').write_text(json.dumps(req))
    ident = dict(M=0,allocation=[dict(m=0,N_X=1,N_Y=1)])
    prior = dict(request_id='original',identity=ident,status='INCONCLUSIVE',MSE_lower=0,MSE_upper=1)
    (tmp_path/'OUTCOME.json').write_text(json.dumps(prior))
    b = m.binding(tmp_path,'plan',scientific_key(req),c,req,None,0)
    action = dict(kind="MSE",terminal=None,allocation=b['allocation'],binding=b,evaluator=m.VERSION,
                  id=m.digest(b),pilot=str(tmp_path))
    packet = dict(plan=plan,case=c,action=action,original=str(tmp_path),inputs=str(cache))
    source = dict(source_job='owner',configuration_id='x')
    def restore(request,expected_compiler):
        assert expected_compiler == 'compiler'
        data = request['route']['configurations']['x']
        assert [data[k]['json'] for k in ('configuration','signal_packet')] == ['shared','new']
        return 'pr',[dict(candidate=c['rounds'][0])],[1],.1,0,source,ident
    monkeypatch.setattr(q3,'request_inputs',restore)
    cert = dict(source=source,horizon=0,raw_bounds=['0',str(m.LIMIT)])
    z = dict(certificate=cert,version=m.VERSION,frontier=8192,pairs=1,MSE_lower='0',
             MSE_upper=str(m.LIMIT),status=m.PASS)
    pilot = tmp_path/(b['allocation']+'.json.gz')
    res.write(pilot,dict(binding=b,result=z))
    from run_rpe_phase1_screen_worker import execute
    receipt = execute(packet, None, None, tmp_path, tmp_path/'out')
    assert receipt['pilot'] and receipt['status']==m.PASS
    from contextlib import nullcontext
    from trottertracks import rpe_phase2_early_stop as early
    monkeypatch.setattr(res,'fixed',lambda req:nullcontext((None,None)))
    first = m.binding(tmp_path,'plan',b['job'],c,req,None,0,frontier=2048)
    ref = dict(request_id=m.digest(first),certificate=str(tmp_path/'MSE_PROOF.json.gz'))
    (tmp_path/'DECISION_RESULT.json').write_text(json.dumps(dict(precision=first,request_id=ref['request_id'],
        pilot=False,status='INCONCLUSIVE',MSE_lower='0',MSE_upper='1/3')))
    second = dict(b,previous=ref)
    def fake_compute(job,**kw):
        assert kw['frontier']==8192 and kw['previous_bounds']==[(0,1),(0,Fraction(1,3))]
        return z,{}
    monkeypatch.setattr(early,'compute',fake_compute)
    a2 = dict(action,id=m.digest(second),binding=second,pilot=None)
    assert m.execute(dict(packet,action=a2),tmp_path,tmp_path/'second')['status']==m.PASS
    cert.update(raw_bounds=['2','3'])
    res.write(pilot,dict(binding=b,result=z))
    with pytest.raises(ValueError,match='Disagreeing'):
        m.execute(packet,tmp_path,tmp_path/'other')
    req['N_Y']=[2]
    (tmp_path/'REQUEST.json').write_text(json.dumps(req))
    with pytest.raises(ValueError,match='original Q3'):
        m.execute(packet,tmp_path,tmp_path/'other')


def test_frozen_three_stage_runner_is_preserved_except_for_v2(monkeypatch,tmp_path):
    import json
    import rpe_minimal_preparation as entry
    from trottertracks import rpe_preparation_worker as worker
    seen = []
    def inspect(assignment,profile,work):
        seen.append((sys.path[0],profile['preparation_profiles'][-1]))
    monkeypatch.setattr(worker,'execute',inspect)
    monkeypatch.setattr(sys,'path',sys.path.copy())
    run = dict(molecule='H6',preparation_root='legacy',views={'Q3':'view'},
               preparation_profile=dict(preparation_profiles=[
                   dict(stage='signal',profile=dict(preparation_sources={'source':'provider'})),
                   dict(stage='compile',profile={})]))
    config = tmp_path/'RUN.json'
    config.write_text(json.dumps(run))
    for stage in ('determination','compile'):
        req = dict(request_id=stage,preparation=dict(stage=stage,source={}))
        (tmp_path/'REQUEST.json').write_text(json.dumps(req))
        entry.main(tmp_path,config,dict(preparation_adapter_root='new'))
    root,rule = seen[0]
    assert root==str(ROOT/'src') and rule['stage']=='determination'
    assert rule['profile']['task_cpu_count']==1
    assert rule['profile']['preparation_sources']=={'Q3':'view','source':'provider'}
    assert seen[1][0]=='legacy/src' and seen[1][1]['stage']=='compile'


def test_legacy_peak_curve_keeps_large_parallel_samples_and_failed_physical_floor():
    stage = setup()
    gib = 2**30
    family = ('PR', '4th(m5_best)', 2)
    stage.memory.cells.update(dict(large=family, next=family, small=family))
    def row(pid, units, peak, status='PREPARATION_COMPLETE'):
        return dict(price_units=units, peak_tree_bytes=peak*gib,
                    outputs=[f'prices/{pid}-2.json'], outcome_status=status)
    def reserve(pid, units, old=1):
        spec = dict(outputs=[f'prices/{pid}-1.json'])
        item = dict(request=dict(preparation=spec), price_units=units, memory=old)
        stage.reserve_tree(item, 1.25)
        return item['memory']
    assert not stage.memory.peaks
    stage.observe([row('large', 20000, 32)])
    assert reserve('next', 40000) == 80*gib
    stage.observe([row('small', 30, 1)]*4100)
    assert reserve('small', 30) == h.math.ceil(4.08*gib)
    assert reserve('next', 40000) == 80*gib
    assert reserve('unknown', 40000) == 80*gib
    stage.observe([row('next', 40000, 100, 'PREPARATION_FAILED')])
    assert reserve('next', 40000) == 125*gib
    assert reserve('unknown', 40000) == 80*gib
    stage.observe([row('next', 40000, 88)])
    assert reserve('unknown', 40000) == 110*gib
    assert reserve('next', 40000, 140*gib) == 140*gib


def test_legacy_mapping_once_and_tagged_peak(monkeypatch):
    from trottertracks import rpe_hchain_adaptive_price as ap
    a = case('a', 30)
    stage = setup(a)
    stage.loop.search.allocations['a'] = {}
    calls = []
    def designs(cases, worker):
        calls.append(cases)
        return [dict(anchors=[dict(a['rounds'][0], id='old')], adaptive_holdouts=[])]
    monkeypatch.setattr(ap, 'designs', designs)
    monkeypatch.setattr(ap, 'matched_designs', lambda *args, **kw: {})
    stage.map_prices(set())
    stage.map_prices({('PR_DF', 'a')})
    assert calls == [[a]]
    stage.observe([dict(compile_shape=['PR','2nd',2],price_units=30,peak_tree_bytes=12*2**30)])
    task = dict(request=dict(preparation=dict(outputs=['prices/old-7.json'])),
                memory=1, price_units=30)
    stage.reserve_tree(task, 1.25)
    assert task['memory'] == 15*2**30


def test_oversized_manual_hold_blocks_other_packet_until_explicit_pass():
    stage = setup()
    stage.classified = True
    stage.loop.all_failed = set()
    stage.unresolved = {'old'}
    spec = dict(outputs=['prices/cell-1.json'], source=dict(commit='fixed'))
    task = dict(kind='PREPARATION:compile', priority=[8], memory=20*2**30, price_units=1000,
                number=2, request=dict(preparation=spec))
    planner = stage.loop.planner
    planner.assigned['old'] = ('a', task)
    record = dict(output=spec['outputs'][0], number=2, memory=30*2**30, units=1000, source='fixed')
    planner.run['held_compile'] = {'old':record}
    def submit():
        tasks = dict(old=task.copy(), alias=task.copy())
        stage.manual_prices(tasks)
        return tasks
    assert not submit()
    assert stage.status['oversized_old']['old']['number'] == 2
    stage.unresolved.clear()
    stage.consumers['cell'].add('x')
    assert not submit() and stage.status['oversized_old']
    stage.loop.all_failed.add('x')
    assert not submit() and not stage.status['oversized_old']
    stage.loop.all_failed.clear()
    stage.passed.add('x')
    assert not submit() and not stage.status['oversized_old']
    stage.passed.clear()
    stage.wanted['cell', 3] = {}
    assert not submit() and not stage.status['oversized_old']
    planner.assigned.clear()
    stage.pass_cells.add('cell')
    assert not submit()
    record['release'] = True
    stage.pass_cells.clear()
    assert not submit()
    stage.pass_cells.add('cell')
    assert submit() == {'old':dict(task, memory=30*2**30)}
    record['source'] = 'different'
    assert not submit()


def test_compile_bands_preserve_rare_peaks_and_unknown_sizes():
    gb = 2**30
    model = h.CompileBands({'base':[16]})
    row = dict(memory=20*gb,price_units=22,peak_tree_bytes=3*gb,
               outcome_status='PREPARATION_COMPLETE')
    for _ in range(19):
        model.observe(row)
    assert model.reservation(row,0,1.25)==20*gb
    model.observe(row)
    assert model.reservation(row,0,1.25)==h.math.ceil(4.08*gb)
    assert model.reservation(row,8*gb,1.1)==10*gb
    for fields in (dict(leader_price=True),dict(compile_shape=['PR','2nd',1]),dict(price_units=23)):
        assert model.reservation(dict(row,**fields),0,1.25)==20*gb
    model.observe(dict(row,price_units=20,peak_tree_bytes=10*gb,outcome_status='PREPARATION_FAILED'))
    for _ in range(300):
        model.observe(row)
    assert model.reservation(row,0,1.5)==15*gb


def width_fixture(q=64):
    from trottertracks.rpe_minimal_h68_closing import H68Closing
    c = case('x',None,q=q,method='FULL_PF')
    c.update(kappa=None)
    s = setup(c)
    l = s.loop
    l.stage1 = s
    l.plan = dict(compiler='compiler',binding=dict(compiler='compiler',system='H8'))
    l.worker = NS(__name__='h6_scope_worker',price=NS(__name__='price'))
    l.planner.run.update(fixed_plan_sha256='plan')
    l.state['problem']['accuracy'] = dict(epsilon_E_decimal='0.00159360010199040')
    l.state.update(cases=[c],prices=dict(x=dict(compiler='compiler',methods=dict(p=dict(axes=[
        dict(physical_id='x',axis=a,unit_price_RZ=100,kind='CONDITIONAL_COMPILED_PRICE_MODEL')
        for a in 'XY'])))))
    l.search.results['FULL_PF','x'].update(evidence='j')
    l.samer = l.leader_prices = None
    l.closing = H68Closing(l)
    t = dict(version='1',sha256='digest',compiler='compiler',price_function='h6_scope_worker.price',
             lowering='symmetric_directional',sections=[dict(molecule='H8',method='FULL_PF',formula='2nd',
             fixed_plan_sha256='plan',q_min=3,q_max=64,delta='1/100',verdict='合格')])
    return s,c,t


@pytest.mark.parametrize('method',['FULL_PF','TRUNCATED_PF'])
def test_h8_reference_width_followed_by_publication(method):
    s,c,t = width_fixture()
    l = s.loop
    formula = '4th(m5_best)'
    group = method+'/'+formula
    c.update(formula=formula,method=method)
    row, = t['sections']
    row.update(method=method,formula=formula,status='pending',verdict='幅なし',
               delta=None,q_min=None,q_max=None,reference_width='1/20')
    l.planner.ops['det_width'] = t
    w = s.widths
    assert w.configure(l)
    w.index(s,c)
    assert w.bounds(group,'x','X',100)==(95,105)
    assert w.endpoint(c,[(('x','X'),1),(('paid','Y'),2)],
                      {('x','X'):100,('paid','Y'):50},{'x'})==205
    assert w.summary()['reference_widths']=={group:'1/20'} and not w.pending
    for verdict,delta,ref,expected in [('幅なし',None,'7/100',(93,107)),
                                        ('合格','1/100','7/100',(99,101))]:
        updated = dict(row,status='complete',verdict=verdict,delta=delta,reference_width=ref,
                       q_min=3,q_max=64)
        l.planner.ops['det_width'] = dict(t,sections=[updated])
        assert w.configure(l)
        w.index(s,c)
        assert w.bounds(group,'x','Y',100)==expected
    assert 'reference_widths' not in w.summary()


def test_det_width_both_winners_and_reversible_defer():
    s,c,t = width_fixture()
    l = s.loop
    win = l.search.results['FULL_PF','x']
    assert not s.widths.configure(l)
    assert s.deterministic(c,win,{},True)==(300,{'x'}) and not s.widths.provisional
    l.planner.ops['det_width'] = t
    assert s.widths.configure(l)
    s.widths.index(s,c)
    g = 'FULL_PF/2nd'
    for ordinary in (False,True):
        wanted,high,info = {},{},{}
        if ordinary:
            l.closing.prices.price(g,c,win,info,wanted)
        else:
            info = s.select(g,[(c,win)],wanted,{},{},high)
        assert info['upper']=='303' and not wanted
    assert s.lower(c,(1,2))==297
    s.upper[g] = 303,True,'x'
    assert s.allocation('x',(1,2)) is None  # inside the old 5% gap
    s.upper[g] = 297,True,'x'
    assert s.allocation('x',(1,2)) is None  # L == U
    s.upper[g] = 296,True,'x'
    assert s.allocation('x',(1,2))['model_upper']
    l.planner.ops.clear()
    assert s.widths.configure(l)
    assert s.lower(c,(1,2))==0


@pytest.mark.parametrize('key',['compiler','lowering','price_function','molecule','fixed_plan_sha256',
                                'method','formula','verdict','delta','q_min'])
def test_det_width_rejects_mismatch(key):
    s,c,t = width_fixture()
    (t if key in t else t['sections'][0])[key]='wrong'
    s.loop.planner.ops['det_width']=t
    s.widths.configure(s.loop)
    assert not s.widths.rows


@pytest.mark.parametrize('value,broken',[(98,True),(99,False),(101,False),(102,True)])
def test_det_width_first_direct_checks_both_sides_once(value,broken):
    s,c,t = width_fixture()
    s.loop.planner.ops['det_width']=t
    w = s.widths
    w.configure(s.loop)
    w.index(s,c)
    s.loop.paid.add(('x',0))
    samples = iter([dict(X=100,Y=value)])
    s.sample=lambda *_:next(samples)
    w.receive(s,'x')
    w.receive(s,'x')
    assert bool(w.invalid)==broken and bool(w.rows)!=broken
    if broken:
        assert w.invalid['FULL_PF/2nd']['axis']=='Y'


def test_no_direct_compile_even_after_closing():
    s,c,t = width_fixture()
    l = s.loop
    l.planner.ops['det_width']=t
    w = s.widths
    w.configure(l)
    w.index(s,c)
    g='FULL_PF/2nd'
    s.status=dict(leaders={g:{}})
    h68=l.closing
    h68.capacity=340*2**30
    h68.prices.status[g]=dict(cid='x',provisional=True)
    w.provisional['x']=303,{'x'}
    h68.report[g]=dict(state='範囲')
    w.blocked = {'x'}
    h68.budgets=lambda *_:(51*2**30,60)
    for state in ('範囲','許容幅の中'):
        h68.report[g]['state']=state
        h68.reports()
        assert s.status['leaders'][g]['delayed_leaders']==1 and not l.answers.pending
        assert h68.suppressed(dict(request=dict(preparation=dict(outputs=['prices/x-0.json']))))


def test_width_reload_with_mixed_direct_and_model():
    s,c,t = width_fixture()
    l = s.loop
    c['rounds'].append(dict(c['rounds'][0],id='y',q=2))
    axes = l.state['prices']['x']['methods']['p']['axes']
    axes.extend([dict(physical_id='y',axis=a,unit_price_RZ=10,
                      kind='CONDITIONAL_COMPILED_PRICE_MODEL') for a in 'XY'])
    win = dict(N_X=[1,3],N_Y=[2,4])
    l.planner.ops['det_width'] = t
    s.widths.configure(l)
    s.widths.index(s,c)
    wanted = {}
    s.deterministic(c,win,wanted,True)
    assert not wanted and s.widths.provisional['x'][0]==Fraction(3737,10)
    l.paid.add(('y',0))
    s.samples['y',0] = dict(X=12,Y=16)
    s.deterministic(c,win,{},True)
    assert s.widths.provisional['x']==(403,{'x'})
    section = dict(t['sections'][0],lowering='wrong')
    l.planner.ops['det_width']=dict(t,version='2',sections=[section])
    assert s.widths.configure(l) and not s.widths.rows and not s.widths.provisional
    l.planner.ops['det_width']={'version':'3'}
    assert s.widths.configure(l) and s.widths.errors and not s.widths.rows


def test_width_refresh_violation_restores_direct_and_revokes_lower():
    s,c,t = width_fixture()
    l = s.loop
    l.planner.ops['det_width']=t
    l.closing.neighbors.assess=lambda *_:dict(classification='ordinary')
    l.planner.issue=lambda *args:pytest.fail(str(args))
    s.widths.configure(l)
    s.refresh(set())
    g='FULL_PF/2nd'
    assert s.upper[g]==(303,True,'x') and not s.wanted
    assert s.lower(c,(1,2))==297
    l.paid.add(('x',0))
    s.samples['x',0]=dict(X=103,Y=101)
    l.answers.rows['direct']=dict(outputs=['prices/x-0.json'])
    s.refresh({('PREPARATION:compile','direct')})
    assert s.upper[g]==(305,False,'x')
    assert s.widths.invalid[g]['version']=='1' and not s.widths.rows
    assert s.lower(c,(1,2))==305 and not s.widths.provisional
    l.planner.ops['det_width']=dict(t,version='2')
    s.widths.configure(l)
    assert g not in s.widths.rows


def test_existing_receipt_checked_when_table_arrives():
    s,c,t = width_fixture()
    s.loop.paid.add(('x',0))
    s.loop.planner.ops['det_width'] = t
    samples = iter([dict(X=100,Y=103)])
    s.sample = lambda *_: next(samples)
    w = s.widths
    w.configure(s.loop)
    w.index(s,c)
    w.receive(s,'x')
    assert w.invalid['FULL_PF/2nd']['axis'] == 'Y' and not w.rows


@pytest.mark.parametrize('state', ['unpublished','rejected','violated'])
def test_det_leader_dispatch_unpublished_and_fallback(state):
    s,c,t = width_fixture()
    l = s.loop
    if state != 'unpublished':
        if state == 'rejected':
            t['sections'][0]['verdict'] = '幅なし'
        else:
            s.widths.invalid['FULL_PF/2nd'] = dict(axis='X')
        l.planner.ops['det_width'] = t
        s.widths.configure(l)
    s.deterministic(c,l.search.results['FULL_PF','x'],s.wanted,True)
    s.wanted['pr',0] = -3,dict(method='PR_DF'),None,{}
    l.closing.protect_leaders()
    assert ('x',0) in s.wanted and not s.widths.provisional
    assert s.widths.blocked == ({'x'} if state == 'unpublished' else set())


def test_partial_publication_pending_is_not_a_failed_width():
    s,c,t = width_fixture()
    l = s.loop
    w = s.widths
    row = t['sections'][0]
    s.deterministic(c,l.search.results['FULL_PF','x'],s.wanted,True)
    for state,blocked in [('pending',{'x'}),('complete',set())]:
        entry = dict(row,verdict='幅なし',status=state,delta=None,q_min=None,q_max=None)
        l.planner.ops['det_width'] = dict(t,sections=[entry])
        w.configure(l)
        l.closing.protect_leaders()
        assert not w.rows and w.blocked == blocked
    l.paid.add(('x',0))
    samples = iter([dict(X=100,Y=100)])
    s.sample = lambda *_: next(samples)
    for v in ('3','4'):
        l.planner.ops['det_width'] = dict(t,version=v)
        w.configure(l)
        w.index(s,c)
        assert w.rows and not w.errors and not w.pending and len(w.checked)==1


def pr_fixture():
    from trottertracks.rpe_minimal_pr_width import PRWidths
    c = case('winner',3)
    cell, = c['rounds']
    c['formula'] = cell['formula'] = '4th'
    cell['system'] = 'H6'
    s = setup(c)
    s.pr_widths = PRWidths('H6')
    l = s.loop
    l.planner.run.update(molecule='H6',fixed_plan_sha256='plan')
    l.worker = NS(__name__='h6_scope_worker',price=NS(__name__='price'))
    l.plan = dict(compiler='c',binding=dict(system='H6',compiler='c'),
                  pr_df_price_lowering='CONTROLLED_ZZ_CX_CRZ_CX_V1')
    route = dict(compiler='c',control='symmetric_directional',price_function='h6_scope_worker.price',
                 lowering=l.plan['pr_df_price_lowering'])
    row = dict(route,molecule='H6',method='PR_DF',K=2,formula='4th',band='minimum',r_min=3,r_max=3,
               calibration_paths=[8,8,24],calibration_q=[1,2,4],fixed_plan_sha256='plan',
               status='complete',verdict='合格',delta='1/100',q_max=64)
    l.planner.ops['pr_width'] = dict(route,version='v001',sha256='published',sections=[row])
    s.probes[h.target_key(c,cell)] = [dict(cell,id='p'+str(q),q=q) for q in (1,2,4)]
    for q,n in zip((1,2,4),(8,8,24)):
        for i in range(n):
            l.paid.add(('p'+str(q),i))
            s.samples['p'+str(q),i] = dict(X=100,Y=200)
    return s,c,row


@pytest.mark.parametrize('key,value', [('fixed_plan_sha256','other'),('compiler','other'),
    ('price_function','other'),('lowering','other'),('control','other'),('calibration_paths',[32,32,96]),
    ('status','pending'),('verdict','幅なし'),('molecule','H8')])
def test_pr_table_replaces_initial_rows_and_requires_same_route(key,value):
    s,c,row = pr_fixture()
    assert s.pr_widths.width(c['rounds'][0])
    row[key] = value
    assert s.pr_widths.configure(s.loop)
    assert not s.pr_widths.width(c['rounds'][0])
    wanted = {}
    assert s.pr_upper(c,s.loop.search.results['PR_DF','winner'],wanted,{})[0] is None
    assert len(wanted)==8 and all(v[0]==-3 for v in wanted.values())


def test_pr_direct_and_provisional_mix_then_invalidate_one_layer():
    s,c,row = pr_fixture()
    l,w = s.loop,s.pr_widths
    l.planner.ops['pr_width']['sections'].append(dict(row,formula='2nd',r_min=1,r_max=1,delta='9/100'))
    w.configure(l)
    paid = dict(c['rounds'][0],id='direct')
    c['rounds'].append(paid)
    for i in range(8):
        l.paid.add(('direct',i))
        s.samples['direct',i]=dict(X=100,Y=200)
    best = dict(N_X=[1,3],N_Y=[2,4])
    wanted = {}
    assert s.pr_upper(c,best,wanted,{})==(1605,{'winner'})
    assert not wanted
    assert list(w.lower(c,[0]*4,l.paid))==[99,198,0,0]
    w.observe(s,{'winner'},set())
    assert len(w.checked)==1 and not w.invalid
    for i in range(8):
        l.paid.add(('winner',i))
        s.samples['winner',i]=dict(X=100,Y=210)
    assert w.observe(s,set(),{'winner'})=={'PR_DF/4th'}
    assert w.invalid['4th/minimum']['axis']=='Y'
    assert w.summary()['active']==['2nd/minimum']
    assert s.pr_upper(c,best,wanted,{})==(1620,set())
    assert not wanted


def test_queued_direct_only_with_matching_row():
    s,c,t = width_fixture()
    l = s.loop
    l.planner.ops.update(det_width=t,defer_compile_keys=['rte'])
    s.widths.configure(l)
    item = dict(key='x',priority=[-3],compile_shape=('FULL','2nd',28),
                request=dict(preparation=dict(outputs=['prices/x-0.json'])))
    assert l.closing.defer_queued(item)
    assert not l.closing.defer_queued(dict(item,priority=[-2]))
    assert l.closing.defer_queued(dict(item,key='rte',priority=[8]))
    s.widths.rows.clear()
    assert not l.closing.defer_queued(item)


def test_pending_pr_queue_uses_only_matched_layer_and_releases_without_width():
    from trottertracks.rpe_minimal_h68_closing import H68Closing
    s,c,row = pr_fixture()
    l,w = s.loop,s.pr_widths
    close = H68Closing.__new__(H68Closing)
    close.l,close.market = l,s
    w.cells['winner'] = c,c['rounds'][0]
    item = dict(key='x',priority=[-3],request=dict(preparation=dict(outputs=['prices/winner-0.json'])))
    for verdict,held in [('pending',True),('幅なし',False),('合格',True)]:
        cfg = l.planner.ops['pr_width']
        cfg = dict(cfg,sections=[dict(row,status='pending' if verdict=='pending' else 'complete',
                                      verdict=verdict)])
        l.planner.ops['pr_width'] = cfg
        assert w.configure(l)
        assert close.defer_queued(item) is held
        assert not close.defer_queued(dict(item,priority=[-2]))
        assert bool(w.width(c['rounds'][0])) == (verdict=='合格')


def test_provisional_pr_upper_is_independent_of_unmeasured_closure():
    s,c,_ = pr_fixture()
    s.pr_widths.configure(s.loop)
    s.refresh(set())
    assert s.upper == {'PR_DF/4th':(505,True,'winner')}
    v = s.status['leaders']['PR_DF/4th']
    assert v['price_upper'] == v['upper'] == '505'
    assert v['closure']['unmeasured'] == 1 and not s.strict(c)
    assert not s.wanted


def test_initial_grid_restores_gc_settings_on_failure():
    import gc
    from trottertracks.rpe_minimal_selector import IncrementalSearch
    grid = IncrementalSearch()
    thresholds = gc.get_threshold()
    def fail(planner):
        assert gc.get_threshold()[:2] == thresholds[:2]
        raise OSError('unavailable index')
    grid._select = fail
    with pytest.raises(OSError):
        grid(NS(run=dict(h68_hold=True),answers=NS(rows=range(100000))))
    assert gc.get_threshold() == thresholds


@pytest.mark.parametrize('molecule,band',[('H6',2), ('H8',0)])
def test_price_ceiling_preserves_each_molecules_precision_order(molecule,band):
    from trottertracks.rpe_minimal_precision import Precision
    c = case('winner',1)
    stage = setup(c)
    loop = stage.loop
    loop.stage1 = stage
    loop.all_failed = set()
    loop.planner.run['molecule'] = molecule
    screen = loop.search.price_screen = NS(leaders={},intervals={('winner','X'):(1,2)})
    precision = Precision(loop,{})
    precision.heads['winner']=(dict(job='j',cost=200,N_X=[1],N_Y=[2]),None)
    assert list(precision.ordered()) == [('j',None)]
    assert precision.bands == {2:1}
    screen.leaders['PR_DF/2nd']=(150,True,'winner')
    assert list(precision.ordered()) == [('j',None)]
    assert precision.bands == {band:1}


def m5_widths(system='H6'):
    from trottertracks.rpe_minimal_pr_width import PRWidths
    stage,c,row = pr_fixture()
    loop = stage.loop
    loop.planner.run['molecule'] = loop.plan['binding']['system'] = system
    ops = loop.planner.ops
    ops['pr_width_fallback'] = {'H6': {'4th(m5_best)': '3/50'}}
    ops['pr_width']['sections'] = [
        dict(row, molecule=system, formula='4th(m5_best)', band=band, r_min=low, r_max=high, delta=d)
        for band,low,high,d in [('minimum',11,11,'1/20'), ('mid',60,180,'3/50'), ('large',600,1397,'1/50')]]
    widths = PRWidths(system)
    widths.configure(loop)
    return widths, dict(c['rounds'][0], system=system, formula='4th(m5_best)')


def test_h6_m5_outside_width():
    widths,cell = m5_widths()
    cells = {r:dict(cell,id=r,R_outer=r) for r in (24,400,10**12)}
    assert all(widths.width(c) == Fraction(3,50) for c in cells.values())
    assert widths.counts(cells,set(),cells) == dict(covered=0,fallback=3,no_width=0,outside=0)


def test_h6_m5_measured_widths():
    widths,cell = m5_widths()
    assert [widths.width(dict(cell,id=r,R_outer=r)) for r in (11,100,1000)] == [
        Fraction(1,20), Fraction(3,50), Fraction(1,50)]


def test_m5_fallback_excludes_other_formulas_and_h8():
    widths,cell = m5_widths()
    for formula in ('2nd','4th'):
        assert widths.width(dict(cell,id=formula,formula=formula,R_outer=24)) is None
    widths,cell = m5_widths('H8')
    assert widths.width(dict(cell,R_outer=24)) is None


def test_h8_m5_fallback_covers_layers_without_width():
    from trottertracks.rpe_minimal_pr_width import PRWidths
    def build(system, fallback):
        stage,c,row = pr_fixture()
        loop = stage.loop
        loop.planner.run['molecule'] = loop.plan['binding']['system'] = system
        ops = loop.planner.ops
        ops['pr_width_fallback'] = fallback
        ops['pr_width']['sections'] = [
            dict(row, molecule=system, formula='4th(m5_best)', band=band, r_min=low, r_max=high,
                 delta=None, verdict=verdict, status=status)
            for band,low,high,verdict,status in [('minimum',11,11,'幅なし','pending'),
                                                 ('mid',60,180,'打ち切り','complete'),
                                                 ('large',600,1397,'打ち切り','complete')]]
        widths = PRWidths(system)
        widths.configure(loop)
        return widths, dict(c['rounds'][0], system=system, formula='4th(m5_best)')
    widths,cell = build('H8', {'H8': {'4th(m5_best)': '1/10'}})
    assert [widths.width(dict(cell,id=r,R_outer=r)) for r in (11,24,100,1000,10**6)] == [Fraction(1,10)]*5
    widths,cell = build('H8', {'H8': {'2nd': '1/10', '4th': '1/10'}})
    assert all(widths.width(dict(cell,id=r,R_outer=r)) is None for r in (11,24,100))
    widths,cell = build('H6', {'H6': {'4th(m5_best)': '3/50'}})
    assert [widths.width(dict(cell,id=r,R_outer=r)) for r in (11,24,100)] == [None,Fraction(3,50),None]


def test_pr_formula_width_for_unvalidated_layer_and_gaps():
    stage,case,row = pr_fixture()
    w,loop = stage.pr_widths,stage.loop
    ops = loop.planner.ops
    ops['pr_width']['sections'].extend([
        dict(row,formula='2nd',r_min=1,r_max=1,delta='9/100'),
        dict(row,formula='2nd',band='mid',r_min=60,r_max=180,verdict='幅なし',delta=None),
        dict(row,band='mid',r_min=60,r_max=180,verdict='幅なし',delta=None),
        dict(row,band='large',r_min=600,r_max=1397,delta='3/100')])
    ops['pr_width_fallback'] = {'H6': {'2nd':'3/25','4th':'1/10'}}
    assert w.configure(loop)
    cell, = case['rounds']
    for formula,r,percent in [('2nd',1,9),('2nd',100,12),('2nd',512,12),
                              ('4th',3,1),('4th',100,10),('4th',600,3),('4th',2000,10)]:
        x = dict(cell,id=(formula,r),formula=formula,R_outer=r,q=4096,prefix=1)
        assert w.width(x)==Fraction(percent,100)
    assert not w.width(dict(cell,id='pure',prefix=0))
    ops['pr_width_fallback']['H6'].pop('4th')
    assert w.configure(loop) and w.width(x) is None


def test_formula_endpoints_keep_direct_and_measure_no_leader_paths():
    stage,case,row = pr_fixture()
    w,loop = stage.pr_widths,stage.loop
    loop.planner.ops['pr_width_fallback'] = {'H6': {'4th':'1/10'}}
    row.update(verdict='幅なし',delta=None)
    w.configure(loop)
    case['rounds'].append(dict(case['rounds'][0],id='paid'))
    for i in range(8):
        loop.paid.add(('paid',i))
        stage.samples['paid',i] = dict(X=100,Y=200)
    wanted = {}
    assert stage.pr_upper(case,dict(N_X=[1,3],N_Y=[2,4]),wanted,{}) == (1650,{'winner'})
    assert not wanted
    assert list(w.lower(case,[0]*4,loop.paid))==[90,180,0,0]
    w.invalid['4th/fallback'] = {}
    assert w.width(case['rounds'][0]) is None


def test_h6_spare_precision_continues_rank_and_skips_closed_or_pr():
    from trottertracks.rpe_minimal_precision import Precision
    cases = [dict(id=str(i),method=method,formula=fmt,prefix=2) for i,(method,fmt) in
             enumerate([('PR_DF','4th'),('PR_DF','2nd'),('FULL_PF','2nd'),('TRUNCATED_PF','4th')])]
    rows = {c['id']:dict(configuration_id=c['id']) for c in cases}
    l = NS(cases={c['id']:c for c in cases}, stage1=NS(), checks=set(),
           answers=NS(rows=rows,pending={'t'+k:{} for k in rows}),
           planner=NS(run={'molecule':'H6'},assigned={},exhausted=lambda k:False,
                      monitor=NS(closed=lambda g:g=='FULL_PF/2nd',raised_groups=())))
    p=Precision(l,{})
    p.available=True
    p.cached={k:'t'+k for k in rows}
    p.ordered=lambda:((key,None)for key in rows)
    normal=set()
    p.offer(1,normal)
    assert normal=={'t0'} and p.spare_pf(1)=={'t3'}
    assert l.answers.pending['t3']['priority']==[-.5,3]
    l.planner.monitor.closed=lambda g:True
    assert not p.open_pf('3')
    l.planner.run['molecule']='H8'
    l.planner.monitor.closed=lambda g:False
    assert not p.open_pf('3')


def test_standard_path_refinement_is_per_configuration_and_only_after_comparison():
    from trottertracks.rpe_minimal_h68_closing import H68Closing
    stage, winner, row = pr_fixture()
    w, loop = stage.pr_widths, stage.loop
    ops = loop.planner.ops
    ops['pr_width_fallback'] = {'H6': {'4th':'1/10'}}
    ops['pr_width_standard'] = {'H6': {'4th':'3/100'}}
    w.configure(loop)
    layer = winner['rounds'][0]
    shared = dict(layer, id='shared', R_outer=60)
    w.quotes['shared'] = dict(X=100, Y=200)
    group = 'PR_DF/4th'
    rows = {}
    for cid, low, missing in [('rank', 99, set()), ('five', 95, set()),
                              ('settled', 101, set()), ('partial', 92, {0})]:
        loop.cases[cid] = dict(winner, id=cid, rounds=[shared])
        rows[cid] = [({}, (low, low, missing, {0:10}))]
    seen = set()
    close = NS(l=loop, market=stage, groups={group:rows}, refresh=seen.add)
    assert w.width(shared, 'rank') == Fraction(1,10)
    for _ in range(2):
        H68Closing.refine_standard(close, group, dict(cid='winner', upper='100'))
    assert seen == w.refined == {'rank','five'}
    assert w.width(layer, 'five') == Fraction(1,100)
    assert w.width(shared, 'settled') == Fraction(1,10)
    assert list(w.lower(loop.cases['rank'],[0,0],loop.paid)) == [97,194]
    assert list(w.lower(loop.cases['settled'],[0,0],loop.paid)) == [90,180]
    assert not stage.wanted and not loop.answers.pending
    for j in range(8):
        loop.paid.add(('shared', j))
    assert list(w.lower(loop.cases['rank'],[101,200],loop.paid)) == [101,200]
    ops.pop('pr_width_standard')
    assert w.configure(loop) and not w.refined and w.width(shared,'rank') == Fraction(1,10)


def test_extended_pr_same_r_only_uses_missing_calibration_indices():
    s, winner, row = pr_fixture()
    w, loop = s.pr_widths, s.loop
    cell, = winner['rounds']
    cell['system'] = loop.planner.run['molecule'] = loop.plan['binding']['system'] = 'H8'
    row.update(molecule='H8', delta='1/20')
    w.system = 'H8'
    ids = ['p1', 'p2', 'p4']
    spec = dict(cases=[['winner', {cell['id']:ids}]], delta='1/50')
    loop.planner.ops.update(pr_width_expansion={'H8':{'4th':spec}},
                            pr_width_standard={'H8':{'4th':'1/25'}})
    loop.closing = NS(dirty=set(), signatures={})
    assert w.configure(loop) and not w.errors
    s.probes[h.target_key(winner, cell)] = [dict(cell,id='p'+str(q),q=q) for q in (1,2,4)]
    w.refined.add('winner')
    w.quotes[cell['id']] = dict(X=100, Y=200)
    wanted = {}
    s.extend_calibration('4th', wanted)
    assert set(wanted) == {(p,i) for p,start,n in zip(ids,(8,8,24),(32,32,96)) for i in range(start,n)}
    assert all(level == -2 and target == cell['id'] for level,_,target,_ in wanted.values())
    assert w.width(cell, 'winner') == Fraction(1,25)
    for k in wanted:
        s.samples[k] = dict(X=140, Y=240)
    loop.paid.update(wanted)
    loop.paid.remove(('p4',95))
    last = {}
    s.extend_calibration('4th', last)
    assert list(last) == [('p4',95)] and not w.extended
    loop.paid.update(last)
    s.extend_calibration('4th', {})
    assert w.width(cell, 'winner') == Fraction(1,50)
    assert w.extended['winner', cell['id']] == dict(X=130, Y=230)
    assert s.pr_upper(winner, dict(N_X=[1],N_Y=[2]), {}, {})[0] == 590*Fraction(51,50)
    assert s.prediction(winner, cell) == dict(X=100, Y=200)
    assert s.prediction(dict(winner,id='other'), cell) == dict(X=100, Y=200)
    assert w.width(cell,'other') == Fraction(1,20)
    assert list(w.lower(winner, [0,0],loop.paid)) == [Fraction(49,50)*v for v in (130,230)]
    assert loop.closing.dirty == {'winner'}


@pytest.mark.parametrize('q,n', [(1,32),(2,32),(4,96)])
def test_extended_pr_packet_preserves_original_limits(q,n):
    c = case('a',3,q=q)['rounds'][0]
    c['formula'] = '4th'
    plan = dict(designs=[dict(anchors=[c])],scope=dict(price_paths=8),
                binding=dict(system='H8'),samer_calibration='target')
    with pytest.raises(ValueError):
        list(leaves(plan, 'compile', [('a',n//4)]))
    plan.update(samer_paths=[32,32,96])
    assert list(leaves(plan,'compile',[('a',n-1)]))[0][1] == n-1
    with pytest.raises(ValueError):
        list(leaves(plan,'compile',[('a',n)]))
    c['formula'] = '2nd'
    with pytest.raises(ValueError):
        list(leaves(plan,'compile',[('a',n-1)]))


def test_only_dropped_b0i_consumers_park_the_batch():
    stage = setup(case('cut',1,method='TRUNCATED_PF'),case('keep',1,method='TRUNCATED_PF',prefix=15))
    stage.b0i,stage.cut_ids = range(15),{'cut'}
    stage.loop.answers.rows['q'] = dict(configuration_id='cut')
    assert stage.cut_task(dict(request=dict(configuration_id='cut')))
    assert stage.cut_task(dict(request={},diagnostic='q'))
    assert stage.cut_task(dict(request={},precision_adapter=True,dependencies=['q']))
    assert not stage.cut_task(dict(request=dict(configuration_id='keep')))
    stage.memory.cells['a'] = ('B0I','2nd',14)
    stage.memory.cells['b'] = ('B0I','2nd',15)
    batch = dict(request=dict(preparation=dict(outputs=['signals/a.json'])))
    assert stage.cut_task(batch)
    batch['request']['preparation']['outputs'].append('prices/b-0.json')
    assert not stage.cut_task(batch)
    stage.consumers['a'].add('keep')
    assert not stage.cut_task(dict(request=dict(preparation=dict(outputs=['prices/a-0.json']))))
