"""Artificial fixed-provider expansion through the actual normal controller."""
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys
from threading import Condition, Event
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
import run_rpe_hchain_round as driver
import run_rpe_hchain_preparation as worker_entry
from trottertracks import rpe_hchain_scope as scope
from trottertracks.rpe_hchain_adaptive_scope import AdaptiveCases
from trottertracks.rpe_hchain_mapper import mapped_case, encode, _frac
from trottertracks.rpe_local0_search import write, load
from trottertracks.rpe_preparation_artifacts import ArtifactCache
from trottertracks.rpe_q3_store import JobStore


def fixture(system):
    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:20]

    def rounds(scope, case, lam):
        for m in range(scope['M']+1):
            r = math.ceil(_frac(case['kappa'])*lam*10)
            cell = dict(system=system, method='PR', formula=case['formula'], prefix=case['prefix'],
                        m=m, q=2**m, R_outer=r, T=float(Fraction(1,10)*2**m), delta=.1,
                        actual_step=encode(Fraction(1,10)), K=case['K'])
            yield dict(cell,id=digest(cell))

    mapper = SimpleNamespace(rounds=rounds,digest=digest,
                             h8_preparation_priority=lambda *_: lambda job:(0,1))
    plan = dict(owner='fixture-owner', binding={'system':system,'rank':9}, target=-1., compiler='fixture',
                scope=dict(system=system, M=0, h='0.1', price_paths=1,
                           methods={'PR_DF':dict(kappas=['1','2','4'],width_over_h=[1],prefixes=[1],formulas=['2nd'])},
                           scaled_shots={}), designs=[], adaptive_kappa_mapper={'1':encode(1)})
    seed = dict(method='PR_DF',formula='2nd',prefix=1,width_over_h=encode(1),K=2)
    plan['cases'] = [mapped_case(plan,seed,k,mapper,plan['adaptive_kappa_mapper']) for k in (1,2,4)]
    mapper.startup = lambda *_: SimpleNamespace(cases=plan['cases'], binding=plan['binding'], target=plan['target'],
        compiler=plan['compiler'], lambdas={1:1})
    return plan, mapper


@pytest.mark.parametrize('system', ['H4','H6','H8'])
@pytest.mark.parametrize('percent', [None, 5])
def test_ordinary_controller_advances_and_resumes_same_family(system,tmp_path,monkeypatch,percent):
    plan, mapper = fixture(system)
    plan_path=tmp_path/'PLAN.json';write(plan_path,plan)
    settings=dict(plan=dict(path=str(plan_path),sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest()),
                  adaptive_kappa=True, adaptive_kappa_planning=True, adaptive_price_calibration=True,
                  provider_source=dict(commit='fixture',files={}), assets={'controller_path':'fixture'}, batch_sizes={'signal':2}, pbs_nodes=0)
    spec=dict(hchain=settings,science_approved=True,methods=['PR_DF'],max_new_q3_per_method={'PR_DF':'UNLIMITED'},
              executor=dict(distributed=dict(preparation=dict(budgets=dict(signal='UNLIMITED',compile=0,audit=0)))))
    problem=dict(problem={'system':system,'binding':plan['binding']},target={'energy_ha':-1.},rpe={'M':0},
                 accuracy={'epsilon_E_decimal':'0.00159360010199040'}, methods={'PR_DF':{'family':'PR'}})
    run=tmp_path/'run';run.mkdir()
    if percent:
        settings['adaptive_kappa_rule'] = dict(version=1, relative_percent=percent)
    calls=[];queued={};dynamic=[]
    registered_while_selecting = Event()
    cache=ArtifactCache(run/'cas')
    executor=SimpleNamespace(_user_stop_requested=lambda:False,state=SimpleNamespace(cv=Condition(),failure=None),
        artifact_cache=cache,source_manifest={'commit':'fixture','files':{}},
        store=JobStore(run/'distributed'/'QUEUE.sqlite3'),finish=lambda:None,log=lambda **_:None)

    def submit(request, **_):
        job=mapper.digest(request);queued[job]=request
        packet=load(cache.path(request['preparation']['inputs']['PLAN.json']))
        if packet.get('adaptive_cases'):
            assert request['original_contract']['fixed_plan_sha256']==settings['plan']['sha256']
            targets=json.loads(request['preparation']['command'][-1])
            assert worker_entry.run(packet,'signal',targets,None,None,mapper,check_startup=True)['leaf_calls']==0
            dynamic.append(job)
            registered_while_selecting.set()
        return job

    def register(graph,**_):
        write(run/'distributed'/'PREPARATION_GRAPH.json',graph)
        return {task['name']:submit(task['request']) for task in graph['tasks']}

    def receive(ex,job,run):
        for output in queued[job]['preparation']['outputs']:
            write(run/output,{'artificial':True})
        return {'status':'PREPARATION_COMPLETE'}

    def optimize(root, problem, *, context, on_preparation_progress, **_):
        points=[]
        for c in context['candidates']:
            if not c['ready']:continue
            k=_frac(c['kappa_value'])
            points.append(dict(configuration_id=c['configuration_id'],best=dict(cost=1+abs(k-4)),
                minimum_status='GRID_MINIMUM_CONFIRMED',unresolved_competitors=0))
        if not calls:
            for point in points:
                on_preparation_progress('PR_DF', point)
            # The controller must register the next signal before this
            # selector returns its ordinary wave summary.
            assert registered_while_selecting.wait(3)
        calls.append([_frac(c['kappa_value']) for c in context['candidates'] if c['ready']])
        return {'PR_DF':dict(stop_reason='SCALED_SHOT_GRID_COMPLETE',by_configuration=points)}

    executor.invocation = "fixture-1"
    executor.submit_preparation=submit
    executor.configure_preparation_graph=register
    executor.ready_preparations=lambda jobs,**_:sorted(jobs)
    provider=SimpleNamespace(select_cases=lambda p,cs:dict(p,cases=cs),price_models=lambda *a,**k:({},{}),
        ready_batch=lambda p,run,methods,installed,**kw:dict(p,cases=[c for c in p['cases'] if c['id'] not in installed
            and all((run/'signals'/f"{r['id']}.json").is_file() for r in c['rounds'])]))
    monkeypatch.setattr(scope,'provider_root',lambda _:ROOT)
    monkeypatch.setattr(driver,'load_provider',lambda *a:(provider,mapper))
    monkeypatch.setattr(driver,'prepared_case',lambda p,run,plan,c,m,**kw:([{'unit_price_RZ':1}]*2,
        {'signal_packet':c['id']},{'kind':'fixture'}))
    monkeypatch.setattr(driver,'publish_preparation',receive)
    monkeypatch.setattr(driver,'publish_search_view',lambda *_,**__:None)
    # Price model integration is covered independently; here isolate the real
    # adaptive controller/queue and worker schedule identity behavior.
    import trottertracks.rpe_hchain_adaptive_price as prices
    monkeypatch.setattr(prices,'designs',lambda *_:[])
    driver.run_round(ROOT,run,problem,spec,[],make_executor=lambda *a:(executor,optimize))
    report=load(run/'ROUND_RESULT.json')
    family, = report['adaptive_kappa_frontier']
    if percent:
        assert family['status'] == 'REFINED_TO_RELATIVE_TOLERANCE'
        assert family['relative_percent'] == percent
        assert report['adaptive_kappa_rule'] == settings['adaptive_kappa_rule']
        assert report['adaptive_kappa_activation']['invocation'] == 'fixture-1'
        assert report['adaptive_kappa_activation']['prior_waves'] == 0
        assert report['adaptive_kappa_activation']['utc']
    else:
        assert family['status'] == 'REFINED_TO_TENTHS'
        assert 'adaptive_kappa_rule' not in report and 'relative_percent' not in family
    executor.invocation = "fixture-2"
    assert any(Fraction(8) in wave for wave in calls)
    assert len(dynamic)==len(set(dynamic))>0
    assert load(run/'SEARCH_TERMINATION.json')['reason']=='HCHAIN_SCOPE_COMPLETE'
    ledger=load(run/'ADAPTIVE_CASES.json')
    previous_jobs=list(dynamic)
    driver.run_round(ROOT,run,problem,spec,[],make_executor=lambda *a:(executor,optimize))
    assert load(run/'ADAPTIVE_CASES.json')==ledger
    assert dynamic==previous_jobs
    (run/'distributed'/'PREPARATION_GRAPH.json').unlink()
    with pytest.raises(ValueError,match='original preparation graph'):
        driver.run_round(ROOT,run,problem,spec,[],make_executor=lambda *a:(executor,optimize))


def test_restore_worker_rejects_foreign_family_and_replays_exact_ids(tmp_path):
    plan, mapper=fixture('H6')
    cases=AdaptiveCases(plan,plan['cases'],mapper,tmp_path/'ADAPTIVE_CASES.json','fixed')
    results={'PR_DF':{'by_configuration':[dict(configuration_id=c['id'],best=dict(cost=5-_frac(c['kappa'])),
        minimum_status='GRID_MINIMUM_CONFIRMED',unresolved_competitors=0) for c in plan['cases']]}}
    [added]=cases.advance(results)
    assert _frac(added['kappa'])==8
    packet=dict(plan,adaptive_cases=[added],cases=[dict(rounds=added['rounds'])])
    targets=[[added['rounds'][0]['id'],0]]
    assert worker_entry.run(packet,'signal',targets,None,None,mapper,check_startup=True)['leaf_calls']==0
    packet['adaptive_cases']=[dict(added,prefix=99)]
    with pytest.raises(worker_entry.StartupMismatch):worker_entry.run(packet,'signal',targets,None,None,mapper,check_startup=True)
    restored=AdaptiveCases(plan,plan['cases'],mapper,tmp_path/'ADAPTIVE_CASES.json','fixed')
    assert restored.physical_cases==cases.physical_cases


def test_live_kappa_reuses_independent_prior_grid_with_current_signal_and_prices(tmp_path):
    from trottertracks.rpe_method_optimizer import PASS

    plan, mapper = fixture('H6')
    adaptive = AdaptiveCases(plan, plan['cases'], mapper, tmp_path/'ADAPTIVE_CASES.json', 'fixed')
    earlier = {case['id']: dict(configuration_id=case['id'], minimum_status='GRID_MINIMUM_CONFIRMED',
        best={'cost': cost}, allocations=[dict(status=PASS, smallest_grid_k=0)],
        signal_source='verified-'+case['id'], prices=[1, 1])
        for case, cost in zip(plan['cases'][:2], (12, 8), strict=True)}
    configs = {cid: dict(ready=True, signal_source=row['signal_source'], prices=[1, 1])
               for cid, row in earlier.items()}
    first = plan['cases'][0]['id']
    current = plan['cases'][2]['id']
    fresh = {current:dict(configuration_id=current, minimum_status='GRID_MINIMUM_CONFIRMED', best={'cost':5})}

    def outcomes(**changes):
        return adaptive.live_outcomes(changes.get('earlier', earlier), fresh,
                                      changes.get('configs', configs), {current}, changes.get('excluded', set()))

    for stale in (dict(configs=dict(configs, **{first:dict(configs[first], prices=[2, 2])})),
                  dict(configs=dict(configs, **{first:dict(configs[first], signal_source='other')})),
                  dict(earlier=dict(earlier, **{first:dict(earlier[first], allocations=[
                      dict(status='COST_PRUNED', smallest_grid_k=0, reason='METHOD_INCUMBENT_COST')])})),
                  dict(excluded={first})):
        assert adaptive.frontier(outcomes(**stale))[0]['status'] == 'WAITING_FOR_POINT'
    [added] = adaptive.advance(outcomes(), updated_ids={current})
    assert _frac(added['kappa']) == 8


def test_fixed_provider_aliases_do_not_reserve_new_signal_or_q3(tmp_path):
    plan,mapper=fixture('H6')
    plan['adaptive_kappa_mapper']={'1':encode(Fraction(1,100))}
    plan['cases']=[mapped_case(plan,c,c['kappa'],mapper,plan['adaptive_kappa_mapper']) for c in plan['cases']]
    adaptive=AdaptiveCases(plan,plan['cases'],mapper,tmp_path/'ADAPTIVE_CASES.json','fixed')
    assert len(adaptive.physical_cases)==1
    representative=adaptive.physical_cases[0]['id']
    result={'PR_DF':{'by_configuration':[dict(configuration_id=representative,best={'cost':1},
        minimum_status='GRID_MINIMUM_CONFIRMED',unresolved_competitors=0)]}}
    added=adaptive.advance(result)
    assert added and len(adaptive.physical_cases)==1
    assert all(adaptive.aliases[c['id']]==representative for c in added)
    assert list(driver.adaptive_signal_batches(plan,adaptive,mapper,2))==[]
    assert adaptive.frontier(result)[0]['status']=='REFINED_TO_TENTHS'


def test_mapper_export_and_normal_start_requires_matching_adapter(tmp_path):
    from trottertracks.rpe_hchain_mapper import adapter_capability_files
    from trottertracks.rpe_local0_search import RequestError
    plan,mapper=fixture('H8')
    plan.pop('adaptive_kappa_mapper')
    mapper.calibration_design=lambda *_:{}
    mapper.write=write
    receipt=worker_entry.run(plan,None,None,None,tmp_path,mapper,check_startup=True,check_full_startup=True,
                             export_adaptive_plan=True)
    assert receipt['leaf_calls']==0 and receipt['full_plan']
    path=tmp_path/'ADAPTIVE_PLAN.json'
    assert load(path)['adaptive_kappa_mapper']=={'1':encode(1)}
    settings=dict(plan=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
        provider_source={'commit':'fixture'},pbs_nodes=0,batch_sizes={'signal':1,'compile':1,'audit':1})
    manifest={'files':dict(adapter_capability_files(ROOT,mapper=True,price=True))}
    local={'host_id':'local','slots':1,'preparation_profiles':[
        {'provider':'HCHAIN_SCOPED','stage':s,'source_commit':'fixture','profile':{'preparation_adapter_manifest':manifest}}
        for s in ('signal','compile','audit')]}
    round_path=tmp_path/'ROUND.json'
    template=dict(methods=['PR_DF'],max_new_q3_per_method={'PR_DF':'UNLIMITED'},executor=dict(scheduler='concurrent',
        distributed=dict(local_worker=local,preparation_profiles={'local':local},
                         preparation=dict(budgets={s:'UNLIMITED' for s in ('signal','compile','audit')}))))
    write(round_path,template)
    request=dict(action='preview',scope=dict(system='H8',adaptive_kappa=True,adaptive_shots=True))
    _,spec,canonical=scope.resolve(dict(hchain=settings,round=str(round_path)),request)
    assert spec['hchain']['adaptive_price_calibration'] and canonical['adaptive_kappa']
    manifest['files'].pop('src/trottertracks/rpe_hchain_mapper.py')
    write(round_path,template)
    with pytest.raises(RequestError,match='adapter lacks'):
        scope.resolve(dict(hchain=settings,round=str(round_path)),request)


def test_legacy_and_fixed_provider_use_same_request_flags_and_bounded_validation(tmp_path):
    from trottertracks.rpe_local0_search import resolve, request_service
    from trottertracks.rpe_price_validation import representative
    p,r=tmp_path/'P.json',tmp_path/'R.json'
    write(p,dict(problem=dict(system='H4',hamiltonian_data=dict(expected=dict(fragment_count=10))),rpe=dict(M=0),
        accuracy={'epsilon_E_decimal':'0.00159360010199040'},
        methods={'PR_DF':dict(family='PR',L_D_range=dict(min=1,max_offset_from_fragment_count=-1))},
        search=dict(max_steps_per_method=10)))
    write(r,dict(methods=['PR_DF'],max_new_q3_per_method={'PR_DF':0}))
    config=dict(problem=str(p),round=str(r),entry='method',absolute_kappa_route=dict(entry='schedule'),
                absolute_kappa_defaults=dict(h=encode(Fraction(1,10))))
    req=dict(action='planonly',scope=dict(methods=['PR_DF'],adaptive_kappa=True,widths_to_two=1,adaptive_shots=True,
        adaptive_price_validation=True,per_method={'PR_DF':{'L_D':{'min':4,'max':7}}}))
    _,spec,canonical=resolve(request_service(config,req),req)
    assert canonical['adaptive_kappa'] and spec['search_overrides']['schedule_wide_by_method']['PR_DF']['adaptive_kappa']
    assert canonical['scaled_shots']['M']==[0] and canonical['scaled_shots']['adaptive_bounds']
    assert spec['price_validation']['bounded_q_validation'] is True
    points=[dict(m=m,q=q,R=1,predicted_RZ={'X':10,'Y':10}) for m,q in enumerate((2,4,64))]
    desc=dict(points=points,calibration_points=[dict(m=0,q=2,R=1)])
    assert representative(desc,[1,1,1,1,100,100],bounded_q=True)['q']==4
    assert representative(desc,[1,1,1,1,100,100],bounded_q=False)['q']==64


def test_unsettled_nonseed_kappa_is_not_disjoint_from_adaptive_successor(tmp_path):
    from trottertracks.rpe_search_continuation import reconciled_prior_runs
    from trottertracks.rpe_release_registry import fingerprint
    from trottertracks.rpe_q3_store import JobStore
    plan,mapper=fixture('H6')
    unknown=mapped_case(plan,plan['cases'][0],8,mapper,plan['adaptive_kappa_mapper'])
    prior=dict(plan,cases=[*plan['cases'],unknown])
    def options(value,name):
        path=tmp_path/name;write(path,value)
        return dict(plan=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    successor=options(plan,'SEED.json');successor['adaptive_kappa']=True
    parent=tmp_path/'parent';launch=dict(pid=2147483647,invocation_id='fixture');stop=dict(reason='USER_REQUESTED_STOP')
    write(parent/'LAUNCH.json',launch);write(parent/'NORMAL_DRIVER.json',launch);write(parent/'STOP_REQUESTED.json',stop)
    write(parent/'ROUND.json',dict(hchain=options(prior,'PREVIOUS.json')))
    write(parent/'PBS_PARTITION_PLAN.json',dict(packages=[dict(id='package',members=['block'])],
        parts=[dict(id='block',method='PR_DF',case_ids=[c['id'] for c in prior['cases']])]))
    (parent/'FAST_DRIVER.lock').touch();JobStore(parent/'distributed'/'QUEUE.sqlite3')
    write(parent/'distributed/pbs/SETTINGS.json',{'remote_root':'/pbs/namespace'})
    write(parent/'distributed/pbs/STATE.json',dict(allocations={'session':dict(observed={'job_id':'123.prism'},
        spec={'profile':{'pbs':{'independent_root':'/pbs/namespace/independent-search'}}})}))
    unresolved=dict(job_id='old',method='PR_DF',state='RUNNING',attempt_id='fixture',request_sha256='digest',configuration_id=unknown['id'])
    inv=tmp_path/'inventory.json';write(inv,dict(scheduler={'123.prism':{'state':'F'}},parents={'parent':dict(
        namespace='namespace',package='package',counts={'PR_DF':{'RUNNING':1}},unresolved=[unresolved])}))
    evidence=dict(mode='HCHAIN_TERMINAL_PBS',parent_directory=str(parent),invocation_id='fixture',stop_sha256=fingerprint(stop),
                  inventory=str(inv),inventory_sha256=hashlib.sha256(inv.read_bytes()).hexdigest())
    spec=dict(hchain=successor,executor=dict(prior_run_dirs=[str(parent)]),
              max_new_q3_per_method={'PR_DF':'UNLIMITED'},reconciled_prior_runs=[evidence])
    with pytest.raises(ValueError, match='Adaptive successor family'):
        reconciled_prior_runs(spec)


def test_legacy_seed_deduplication_pins_evidence_and_replays_old_checkpoints(tmp_path):
    from rpe_hchain_pbs_history import protected_seed_ids
    plan,mapper = fixture('H6')
    plan['adaptive_kappa_mapper'] = {'1':encode(Fraction(1,100))}
    seeds = plan['cases'] = [mapped_case(plan,c,c['kappa'],mapper,plan['adaptive_kappa_mapper'])
                             for c in plan['cases']]
    first, duplicate, charged = [case['id'] for case in seeds]
    write(tmp_path/'LEGACY.json', dict(schema='RPE_HCHAIN_LEGACY_V1',owner=plan['owner'],plan_sha256='fixed',
                                       records=[],cases={},holds=[dict(configuration_id=charged)]))
    settings = dict(legacy=dict(directory=str(tmp_path),
                    sha256=hashlib.sha256((tmp_path/'LEGACY.json').read_bytes()).hexdigest()),plan={'sha256':'fixed'})
    protected = protected_seed_ids(settings,plan,seeds,[],[],{})
    assert protected == [charged]
    checkpoint = tmp_path/'ADAPTIVE_CASES.json'
    args = plan, seeds, mapper, checkpoint, 'fixed'
    new = AdaptiveCases(*args,preserve_seed=True,protected_seeds=protected)
    assert new.aliases == {duplicate:charged, first:charged}
    assert [c['id'] for c in new.physical_cases] == [charged]
    both = AdaptiveCases(*args,preserve_seed=True,protected_seeds=[first,charged])
    assert both.aliases == {duplicate:first} and [c['id'] for c in both.physical_cases] == [first,charged]
    new.save()
    assert AdaptiveCases(*args,preserve_seed=True).aliases == new.aliases
    write(checkpoint, dict(fixed_plan_sha256='fixed',seed_ids=new.seed_ids,waves=[]))
    assert AdaptiveCases(*args,preserve_seed=True,protected_seeds=protected).aliases == {}


def test_switch_preserves_evidence_and_owners_and_retires_only_exclusive_work(tmp_path):
    from trottertracks.rpe_hchain_decision_replay import replay_decisions, wave_choices
    from trottertracks.rpe_hchain_determination import apply_frontier
    plan, worker = fixture('H8')
    path = tmp_path/'ADAPTIVE_CASES.json'
    state = AdaptiveCases(plan, plan['cases'], worker, path, 'fixed')
    def add(k):
        c = mapped_case(plan, plan['cases'][0], k, worker, plan['adaptive_kappa_mapper'])
        state._add(c)
        state.waves.append([c])
        return c
    for k in (8, '3.9', '4.2'):
        add(k)
    case = add('4.1')
    state.save()
    cid, cell = case['id'], case['rounds'][0]['id']
    rows = [dict(configuration_id=c['id'], M=0, best=dict(cost=1+abs(_frac(c['kappa'])-4)),
                 minimum_status='GRID_MINIMUM_CONFIRMED') for c in state.cases if c != case]
    results = {'PR_DF':dict(by_configuration=rows)}
    assert state.frontier(results)[0]['status'] == 'WAITING_FOR_POINT'
    assert state.redundant_midpoints(5) == {cid}
    store = JobStore(tmp_path/'QUEUE.sqlite3')
    def reserve(job, stage=None, targets=()):
        req = dict(request_id=job, artificial=True)
        if stage:
            req.update(original_contract=dict(scope_owner=plan['owner']),
                       preparation=dict(provider='HCHAIN_SCOPED', stage=stage,
                            outputs=[f'signals/{x}.json' if stage=='signal' else f'prices/{x}-0.json'
                                     for x in targets or [cell]]))
        else:
            req['configuration_id'] = cid
        assert store.reserve('PREPARATION:'+stage if stage else 'PR_DF',job,req,20,True)
        return req
    for name in ('done','owned','queued'):
        reserve(name)
    for name in ('signal', 'compile', 'audit'):
        reserve(name, name)
    reserve('mixed','signal',[cell,plan['cases'][0]['rounds'][0]['id']])
    owned = {r['job_id']: r for r in store.claim('worker',2,allowed_jobs=['done','owned'])}
    store.complete_hashed('worker','done',owned['done']['attempt_id'],owned['done']['request_sha256'],'a'*64)
    old = store.row('done')
    store.update('worker','owned',owned['owned']['attempt_id'],'RUNNING',{'pid':10})
    executor = SimpleNamespace(store=store, run_dir=tmp_path, invocation='first', state=SimpleNamespace(
        cv=Condition(),tasks={}), preparation_pending={}, discard_pending_preparation=lambda _:None,
        _user_stop_requested=lambda:False, kappa_resume_rows=store.resume_rows()[0])
    rule = dict(version=1,relative_percent=5)
    assert driver.activate_kappa_rule(state, executor, rule, {cid}, {}) == {cell}
    assert store.row('done') == old and store.row('mixed')['state']=='QUEUED'
    for job in ('queued','compile','signal','audit'):
        assert store.row(job)['state']=='CANCELLED'
    assert not store.claim('other',1,allowed_jobs=['owned','queued'])
    assert store.row('owned')['state']=='RUNNING'
    store.complete_hashed('worker','owned',owned['owned']['attempt_id'],owned['owned']['request_sha256'],'b'*64)
    assert store.row('owned')['state']=='ACCEPTED'
    assert store.row('owned')['completion_sha256']=='b'*64
    restored = AdaptiveCases(plan,plan['cases'],worker,path,'fixed')
    assert restored.retired_ids == {cid} and restored.waves == state.waves
    assert restored.advance(results) == []
    assert restored.progress()['closed']==1 and restored.progress()['kappa_points_remaining_estimate']==0
    family, = restored.frontier(results)
    assert family['status']=='REFINED_TO_RELATIVE_TOLERANCE'
    assert replay_decisions(restored.cases,{},rows,relative_percent=5,extra_ids={cid})[1] == [family]
    groups = {'PR_DF/0':dict(phase1_complete=True)}
    apply_frontier(groups,[dict(family,M=0)])
    assert groups['PR_DF/0']['open_kappa_families']==0
    assert groups['PR_DF/0']['adaptive_kappa_rule']==rule
    waves = [[cid]]
    assert wave_choices(state.cases,waves,{},rows,relative_percent=5,prior_waves=1)[0]['proposed']
    assert not wave_choices(state.cases,waves,{},rows,relative_percent=5)[0]['proposed']
    with pytest.raises(ValueError,match='reopen'):
        restored.activate(dict(rule,relative_percent=10),'later',set())


def test_relative_update_validation_and_persistence():
    import rpe_pbs_file_assignment as assignment
    from trottertracks.rpe_pbs_paths import adaptive_kappa_percent
    plan = dict(round=dict(hchain=dict(adaptive_kappa=True)))
    old = dict(profile=dict(pbs=dict(offline_common_controller=True)))
    for value in (None,True,0,1,'5',5.0,15,5,10,20):
        u = dict(worker_source='f'*40,worker_root='/fixed',
                 adaptive_kappa_rule=dict(version=1,relative_percent=value))
        if type(value) is not int or value not in (5,10,20):
            with pytest.raises(ValueError):
                assignment.validate_release_update(u)
            continue
        new = assignment.updated_worker_spec(old,'token',u,plan=plan)
        assert adaptive_kappa_percent(new['profile']['pbs'])==value
        with pytest.raises(ValueError,match='live controller'):
            assignment.validate_release_update(dict(u,keep_running_attempts=True))
        del u['adaptive_kappa_rule']
        later = assignment.updated_worker_spec(new,'next',u,plan=plan)
        assert adaptive_kappa_percent(later['profile']['pbs'])==value
    assert adaptive_kappa_percent(old['profile']['pbs']) is None


@pytest.mark.parametrize('lo,hi', [('1.7','1.9'), ('2','2.2'), ('4','4.2'), ('10','10.5'), ('10','10.6')])
def test_relative_selection_is_subset_of_existing_tenths(lo,hi):
    from trottertracks.rpe_schedule_search import adaptive_kappa_points
    lo, hi = Fraction(lo), Fraction(hi)
    points = [dict(status='FEASIBLE',kappa=k,best=1+abs(k-lo)) for k in sorted({1,2,4,lo,hi})]
    old, _ = adaptive_kappa_points(points)
    new, _ = adaptive_kappa_points(points,relative_percent=5)
    assert set(new) <= set(old)
    if lo < 2:
        assert new == old
    assert any(lo < k < hi for k, _ in new) == (100*(hi-lo) > 5*lo)


def test_retired_midpoint_is_history_only_in_part_replay(tmp_path):
    from trottertracks import rpe_hchain_decision_replay as replay
    from trottertracks import rpe_method_optimizer as opt
    plan, worker = fixture('H8')
    state = AdaptiveCases(plan, plan['cases'], worker, tmp_path/'adaptive.json', 'fixed')
    def winner(c):
        cost = 2 + abs(_frac(c['kappa']) - 4)
        allocation = dict(N_X=[1], N_Y=[1], status=opt.PASS, smallest_grid_k=1, cost=cost)
        return dict(configuration_id=c['id'], M=0, allocations=[allocation], best=allocation,
                    minimum_status='PROVISIONAL_GRID_MINIMUM', unresolved_competitors=0)
    for _ in range(6):
        state.advance({'PR_DF':dict(by_configuration=[winner(c) for c in state.cases])})
    retired, = state.redundant_midpoints(5)
    rule = dict(version=1, relative_percent=5)
    state.activate(rule, 'fixture', {retired})
    rows = [winner(c) for c in state.cases if c['id'] != retired]
    order, frontier = replay.replay_decisions(state.cases, state.aliases, rows, relative_percent=5,
                                               extra_ids={retired})
    prices = {r['configuration_id']:[('cell',axis,str(r['best']['cost']/2)) for axis in 'XY'] for r in rows}
    snapshot = dict(cases=state.cases, aliases=state.aliases, rows=rows, old_prices=prices, revised_prices=prices,
                    waves=[[c['id'] for c in wave] for wave in state.waves],
                    order=[dict(r,cost=str(r['cost'])) for r in order], frontier=frontier,
                    adaptive_kappa_rule=rule, adaptive_kappa_activation=state.activation)
    baseline = replay.replay_snapshot(snapshot)
    rows.append(winner(next(c for c in state.cases if c['id'] == retired)))
    prices[retired] = [('cell',axis,str(rows[-1]['best']['cost']/2)) for axis in 'XY']
    assert replay.replay_snapshot(snapshot) == baseline
    assert replay.replay_decisions(state.cases, state.aliases, rows, relative_percent=5,
                                   extra_ids={retired}) == (order, frontier)
    del snapshot['adaptive_kappa_rule'], snapshot['adaptive_kappa_activation']
    snapshot.update(partition_owner='e9', adaptive_kappa_rules={'e9':rule, 'ee':None},
                    adaptive_kappa_activations={'e9':state.activation})
    assert replay.replay_snapshot(snapshot) == baseline
    snapshot.pop('partition_owner')
    with pytest.raises(ValueError, match='partition'):
        replay.replay_kappa_settings(snapshot)
