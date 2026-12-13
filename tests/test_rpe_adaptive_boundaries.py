from fractions import Fraction

from trottertracks import rpe_method_optimizer as optimizer
from trottertracks import rpe_scaled_shots as shots
from trottertracks import rpe_schedule_search as schedule


THRESHOLD = Fraction(shots.EPSILON)**2


def make_points(values):
    return [dict(family='series', kappa=Fraction(k), best=cost,
                 status='FEASIBLE' if cost is not None else 'PENDING') for k, cost in values]


def test_kappa_doubles_a_resolved_upper_winner_and_reuses_the_bracket():
    policy = {'adaptive_absolute_kappa': True}
    families = {'series': object()}

    def chosen(points):
        proposals, _, _ = schedule.plan_wide(families, make_points(points), policy)
        return [proposal['kappa'] for proposal in proposals]

    assert chosen([]) == [1, 2, 4]
    assert chosen([(1, 12), (2, 10), (4, None)]) == []
    assert chosen([(1, 12), (2, 10), (4, 8)]) == [8]
    assert chosen([(1, 12), (2, 10), (4, 8), (8, 9)]) == [3, 6]
    assert chosen([('1', 12), ('2', 10), ('3.9', 9), ('4', 8), ('4.1', 10), ('8', 9)]) == []
    assert schedule.kappa_seed_allowed(policy, 4)
    assert not schedule.kappa_seed_allowed(policy, 8)
    assert schedule.kappa_allowed(policy, 8)
    _, _, report = schedule.plan_wide(families, make_points([(1, 12), (2, 10), (4, None)]), policy)
    assert report['families']['series']['evaluated_kappa_values'] == [1, 2]


def test_saved_candidate_selection_is_per_family_not_global():
    def meta(cid, ld, kappa):
        return dict(configuration_id=cid, L_D=ld, formula='2nd', delta_pf='1/2', finite_K=2,
                    kappa=str(kappa))
    saved = [meta('a', 1, 8), meta('b', 2, 8), meta('c', 2, 4)]
    ctx = dict(catalog={'candidates': saved}, candidates=[dict(configuration_id=p['configuration_id'],
               method='PR_DF') for p in saved])
    chosen = {schedule.width_family_key('PR_DF', 1, '2nd', '1/2'): ['8'],
              schedule.width_family_key('PR_DF', 2, '2nd', '1/2'): ['4']}
    optimizer.scope_absolute_kappa(ctx, {'methods': {'PR_DF': dict(adaptive_kappa_selected=chosen)}})
    assert [c['configuration_id'] for c in ctx['candidates']] == ['a', 'c']
    assert ctx['scope_excluded'][0]['reason'] == 'ADAPTIVE_KAPPA_NOT_SELECTED'


def candidate(name, price):
    return dict(configuration_id=name, M=0, name=name, method='FULL_PF',
                key={}, ready=True, needs=[], prices=[Fraction(price)]*2)


def selection(candidates, predicate, knowledge=None):
    policy = shots.settings(dict(M=[0], grid=dict(min_k=0, max_k=2, divisor=4),
                                 compare_paper=False, adaptive_boundaries=True))
    queried = []
    def answer(row):
        queried.append((row['configuration_id'], row['vector']))
        verdict = predicate(row)
        bounds = (0, THRESHOLD) if verdict == optimizer.PASS else (
            (2*THRESHOLD, 2*THRESHOLD) if verdict == optimizer.FAIL else (0, 2*THRESHOLD))
        return dict(status=verdict, MSE_lower=bounds[0], MSE_upper=bounds[1], calls=1, source='ARTIFICIAL')
    known = {} if knowledge is None else knowledge
    return shots.run('FULL_PF', candidates, known, None, dict(scaled_shots=policy),
                     THRESHOLD, None, answer_now=answer), queried


def test_shots_walk_below_a_pass_until_first_failure_and_reuse_vector():
    costs = {}
    data = [candidate('a', 1)]
    def verdict(row):
        return optimizer.PASS if row['vector'][0] >= 8 else optimizer.FAIL
    first, queries = selection(data, verdict, costs)
    counts = [v[0] for _, v in queries]
    assert min(counts) < 8 and counts.count(8) == 1
    assert len(counts) == len(set(counts))
    assert first['by_configuration'][0]['best']['vector'] == (8, 8)
    second, repeated = selection(data, verdict, costs)
    assert not repeated
    assert second['by_configuration'][0]['best']['vector'] == (8, 8)


def test_shots_use_priced_incumbent_for_upper_extension_and_hold_uncertain_grid():
    baseline = candidate('baseline', 10)
    challenger = candidate('b', 1)
    uncertain = candidate('unknown', 1)
    result, queries = selection([baseline, challenger, uncertain], lambda row:
        ('INCONCLUSIVE' if row['configuration_id'] == 'unknown' else
         optimizer.PASS if row['configuration_id'] == 'baseline' and row['vector'][0] >= 12
         or row['configuration_id'] == 'b' and row['vector'][0] >= 17 else optimizer.FAIL))
    best = result['scaled_shots']['all_M_best']
    assert best['configuration_id'] == 'b' and best['N_X'] == [shots.dyadic_count(11, 3, 4)]
    by_id = dict((group['configuration_id'], group) for group in result['by_configuration'])
    assert max(r['smallest_grid_k'] for r in by_id['unknown']['allocations']) <= 2
    assert len(queries) == len(set(queries))


def test_shots_do_not_extend_without_comparable_incumbent():
    a, b = candidate('a', 1), candidate('b', 10)
    a['price_quote'], b['price_quote'] = {'policy': 'A'}, {'policy': 'B'}
    result, _ = selection([a, b], lambda row: optimizer.FAIL if row['configuration_id'] == 'a' else optimizer.PASS)
    group = next(c for c in result['by_configuration'] if c['configuration_id'] == 'a')
    assert group['adaptive_boundary_status'] == 'BOUNDARY_INCUMBENT_PENDING'
    assert group['minimum_status'] == 'NO_CONFIRMED_GRID_POINT'
    assert max(r['smallest_grid_k'] for r in group['allocations']) == 2


def test_pf_caps_binary64_endpoint_at_exact_requested_time(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from trottertracks import pf_candidate_space as pf

    monkeypatch.setattr(pf, 'base_configuration',
                        lambda *a: {'h': 0.1, 'M': 0, 'binding': {'rank': 10}})
    builder = SimpleNamespace(full_pf_spec=lambda base, **settings: settings)
    monkeypatch.setattr(pf.C, 'published_api', lambda *a: SimpleNamespace(D=builder))
    monkeypatch.setattr(pf.C, 'configure', lambda root, spec, api: spec)
    old = pf.configure(tmp_path, 'FULL_PF', 10, '2nd', '20')
    new = pf.configure(tmp_path, 'FULL_PF', 10, '2nd', '20', requested_step_cap='2')
    assert pf.exact(old['delta_pf']) > 2
    assert pf.exact(new['delta_pf']) == 2


def test_memory_waiting_adapter_is_routed_only_to_a_host_that_fits(monkeypatch):
    from trottertracks import rpe_q3_resources as resources
    from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
    from types import SimpleNamespace

    gib = 1024**3
    monkeypatch.setattr(resources, 'preparation_workload', lambda request:
                        dict(family='PF_STEP_COUNT_V1', peak_units=6147))
    request = dict(preparation=dict(provider='PF_COMPILE', inputs={
        'private/pf-transport/scripts/run_pf_preparation_stage.py':
        '8defe58d81bc2125e2999e8ccf5c1b16083583014a254362b3b4b93b2750efb6'}))
    assert resources.fixed_pf_compile_memory_floor(request) == 25*gib
    profiles = {host: dict(resource_report=dict(resources=dict(allowed_memory_bytes=size*gib,
                    machine_mem_available_bytes=size*gib))) for host, size in [('local', 30), ('local0-wsl', 15)]}
    executor = SimpleNamespace(hosts=profiles, distributed={}, _preparation_forecast=lambda *a: {},
                               _fits_preparation_storage=lambda *a: True)
    fit = DistributedExecutor._fits_host_preparation_forecast
    job = dict(method='PREPARATION:compile', request=request)
    assert fit(executor, 'local', job, live=True)
    assert not fit(executor, 'local0-wsl', job, live=True)
    assert not fit(executor, 'local0-wsl', job, live=False)
    request['preparation']['inputs'].clear()
    assert resources.fixed_pf_compile_memory_floor(request) is None
    assert fit(executor, 'local0-wsl', job, live=True)


def test_price_refresh_only_requotes_selected_and_installed_candidates():
    from trottertracks.pr_candidate_completion import Completion
    from types import SimpleNamespace
    from threading import RLock
    records = {k: dict(key=k, status='READY_FOR_SEARCH', prices=None, configuration_id=k)
               for k in ('selected-key', 'selected-id', 'alias', 'outside')}
    records['alias']['installed_configuration_id'] = 'installed'
    seen=[]
    comp=SimpleNamespace(settings={'exploratory_cost':True},state={'records':records},
                         ingest_price_results=lambda:None,lock=RLock(),
                         _refresh_held_candidate=lambda r, **kw:seen.append(r['key']))
    Completion.refresh_exploratory_prices(comp,selected_keys={'selected-key'},
                                          configuration_ids={'selected-id','installed'})
    assert seen==['selected-key','selected-id','alias']
    seen.clear()
    Completion.refresh_exploratory_prices(comp)
    assert seen==list(records)


def test_local_run_spool_reuses_verified_worker_profile_and_retains_owned_attempts(tmp_path):
    import json, sqlite3
    import pytest
    from run_rpe_schedule_search import bind_local_run_spool
    from trottertracks.rpe_preparation_worker import preparation_profile_core, select_preparation_profile

    run=tmp_path/'search-example'; directory=run/'distributed';directory.mkdir(parents=True)
    old=tmp_path/'spool';old.mkdir();target=old/'runs'/run.name
    selected=dict(host_id='local',work_dir=str(old),interpreter='/fixed/python',task_cpu_count=3)
    profile=dict(host_id='local',work_dir=str(old),storage_limit={'roots':[str(old)]},
                 preparation_profiles=[dict(stage='signal',provider='PF_SIGNALS',source_commit='fixed',profile=selected)])
    other=dict(profile,preparation_profiles=[dict(stage='signal',provider='PF_SIGNALS',source_commit='fixed',profile=dict(selected,task_cpu_count=1))])
    distributed=dict(local_worker=profile,preparation_profiles={'local':other})
    binding=dict(run_directory=str(run),previous_work_dir=str(old),work_dir=str(target))
    (directory/'LOCAL_WORKER.json').write_text(json.dumps(profile))
    queue=directory/'QUEUE.sqlite3'
    with sqlite3.connect(queue) as db:db.execute('create table jobs(host_id text, attempt_id text)')
    bind_local_run_spool(distributed,run,binding)
    assert profile['work_dir']==str(target)
    assert profile['storage_limit']['roots']==[str(old)]
    request={'preparation':dict(stage='signal',provider='PF_SIGNALS',source={'commit':'fixed'})}
    assert preparation_profile_core(select_preparation_profile(profile,request))==preparation_profile_core(
        select_preparation_profile(distributed['preparation_profiles']['local'],request))
    with sqlite3.connect(queue) as db:db.execute("insert into jobs values('local','owned')")
    with pytest.raises(ValueError,match='owned attempt'):
        bind_local_run_spool(distributed,run,binding)
