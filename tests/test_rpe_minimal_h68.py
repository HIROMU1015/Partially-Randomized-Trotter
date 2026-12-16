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
    stage.strict = lambda c: True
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
    stage.strict = lambda c: False
    stage.refresh({('PR_DF','b')})
    assert not stage.upper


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
        assert b['terminal'] is None and b['frontier']==8192 and b['version']==m.VERSION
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
