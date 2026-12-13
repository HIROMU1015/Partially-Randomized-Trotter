"""Use the ordinary H-chain entry and two synthetic PBS transports."""
import base64
from collections import Counter
from fractions import Fraction
import hashlib
from pathlib import Path
import sys
from threading import Condition, Event
from types import SimpleNamespace
from unittest.mock import Mock
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import run_rpe_method_optimizer as cli
import run_rpe_hchain_round as hchain
import run_rpe_pbs_storage_worker as launcher
import rpe_pbs_gateway as gateway_wire
from trottertracks import rpe_hchain_scope as scope
from trottertracks import rpe_local0_search as central
from trottertracks import rpe_method_optimizer as optimizer
from trottertracks import rpe_pbs as pbs
from trottertracks import rpe_q3_coordinator as coordinator
from trottertracks import rpe_worker_storage as storage
from trottertracks.rpe_optimizer_concurrent import ConcurrentExecutor, DistributedExecutor
from trottertracks.rpe_preparation_artifacts import ArtifactCache
from test_rpe_hchain_q3_route import prepared


HOSTS = ("pbs-a", "pbs-b")
GIB = 1024 ** 3


def test_waited_signals_prefer_the_candidate_with_fewest_pending_batches():
    ranks = dict(other=(0, 0, 0), first=(0, 0, 3), second=(0, 0, 2),
                 close=(0, 0, 4), costly=(1, 0, 1), audit=(0, 2, 0))
    cases = [
        dict(id='two-left', rounds=[dict(id=cell) for cell in ('first', 'second')]),
        dict(id='one-left', rounds=[dict(id=cell) for cell in ('saved', 'close')]),
        dict(id='higher-M', rounds=[dict(id='costly')]),
    ]
    requests = {job: dict(preparation=dict(stage='signal', outputs=[f'signals/{job}.json']))
                for job in ranks if job != 'audit'}
    pending = set(ranks)
    waiting = {'two-left', 'one-left', 'higher-M'}

    focused = hchain.rank_waited_signal_inputs(ranks, waiting, cases, pending, requests)
    assert sorted(pending, key=focused.__getitem__) == ['close', 'second', 'first', 'other', 'audit', 'costly']
    pending.remove('first')
    focused = hchain.rank_waited_signal_inputs(ranks, waiting, cases, pending, requests)
    assert sorted(pending, key=focused.__getitem__)[0] == 'second'
    assert hchain.rank_waited_signal_inputs(ranks, set(), cases, pending, requests) is ranks
    assert hchain.rank_waited_signal_inputs(ranks, waiting, cases, {'other'}, requests) is ranks


def test_waited_signal_batch_prefers_releasing_more_candidates_at_the_same_point():
    ranks = dict(one=(0, 0, 1), shared=(0, 0, 2), high=(1, 0, 1))
    cases = [dict(id=str(index), rounds=[dict(id=job)]) for index, job in
             enumerate(('one', 'shared', 'shared', 'high', 'high'))]
    pending = set(ranks)
    requests = {job: dict(preparation=dict(stage='signal', outputs=[f'signals/{job}.json'])) for job in ranks}
    focused = hchain.rank_waited_signal_inputs(ranks, {case['id'] for case in cases}, cases, pending, requests)
    assert sorted(pending, key=focused.__getitem__) == ['shared', 'one', 'high']


def test_kappa_work_prioritizes_completion_within_existing_preparation_and_q3_tiers():
    from trottertracks.rpe_hchain_adaptive_scope import AdaptiveCases
    from trottertracks.rpe_scaled_shots import RULE

    cases = {cid: dict(id=cid, rounds=[dict(id=cid)]) for cid in
             ('short', 'cheap', 'slow', 'other', 'unstarted')}
    adaptive = object.__new__(AdaptiveCases)
    adaptive.cases_by_family = {
        'short': [{'id': 's1'}, {'id': 's2'}, cases['short'], {'id': 'alias'}],
        'cheap': [{'id': 'c1'}, {'id': 'c2'}, cases['cheap']],
        'slow': [{'id': 'l1'}, cases['slow'], cases['other']],
        'unstarted': [cases['unstarted']],
    }
    adaptive.family_by_id = {case['id']: family for family, members in adaptive.cases_by_family.items()
                             for case in members}
    adaptive.aliases = {'alias': 'short'}
    outcomes = {cid: dict(minimum_status='PROVISIONAL_GRID_MINIMUM', best={'cost': cost})
                for cid, cost in [('s1', 10), ('s2', 20), ('c1', 3), ('l1', 1)]}
    outcomes['c2'] = dict(minimum_status='NO_GRID_POINT_MEETS_LIMIT')
    ranks = adaptive.work_priorities(outcomes, set())
    assert ranks['cheap'] < ranks['short'] < ranks['slow'] == ranks['other']
    assert ranks['short'][0] == 1 and ranks['slow'][0] == 2
    assert 'unstarted' not in ranks and 'alias' not in ranks
    assert {'slow', 'other'}.isdisjoint(adaptive.work_priorities(outcomes, {'other'}))
    for status in ('UNKNOWN', 'TECHNICAL_HOLD', 'INCONCLUSIVE', 'IN_PROGRESS'):
        result = dict(outcomes, other=dict(allocations=[dict(status=status, smallest_grid_k=0)]))
        ranked = adaptive.work_priorities(result, set())
        assert ('slow' in ranked) is (status == 'IN_PROGRESS')
        assert 'short' in ranked
    assert 'slow' not in adaptive.work_priorities(outcomes, set(),
        configurations={'other': {'preparation_hold': 'fixed signal unavailable'}})

    worker = SimpleNamespace(design_key=lambda design: 'cheap', group_key=lambda cell: cell['id'])
    plan = dict(cases=list(cases.values()), designs=[
        dict(mode='FIT', anchors=[{'id':'price'}], holdout={'id':'probe'})])
    rows = {cid: dict(ready=cid=='cheap', prices=None) for cid in cases}
    requests = {job: dict(preparation=dict(stage=stage, outputs=[path])) for job, stage, path in (
        ('s', 'signal', 'signals/short.json'), ('l', 'signal', 'signals/slow.json'),
        ('c', 'compile', 'prices/price-0.json'), ('a', 'audit', 'prices/probe-0.json'),
        ('deferred', 'audit', 'prices/probe-1.json'),
        ('unrelated', 'audit', 'prices/other-0.json'))}
    preparation = hchain.kappa_preparation_priorities(plan, worker, rows, set(requests), requests, ranks)
    assert set(preparation) == {'s', 'l', 'c', 'a', 'deferred'}
    assert preparation['c'] == preparation['a']
    assert preparation['s'] < preparation['l']

    executor = object.__new__(DistributedExecutor)
    executor.state = SimpleNamespace(cv=Condition(), owner_clock={})
    executor.distributed = {'finish_small_scaled_points': True}
    executor._independent_local_host = lambda host: host == 'local'
    executor.pbs_manager = None
    base_ranks = {'s': (12, 0, 50), 'l': (12, 0, 1), 'earlier': (11, 0, 50),
                  'c': (12, 1, 10), 'a': (12, 2, 0, 50), 'small-cost': (12, 1, 1),
                  'deferred': (12, 3, 2, 0, 50)}
    view = executor.for_method('PR_DF')
    executor.set_hchain_preparation_priority(base_ranks, kappa=(ranks, preparation))
    assert view.state.hchain_kappa_priorities == (ranks, preparation)

    def task(name, stage, *, M=12, k=0, demand=True, enqueue=0, configuration_id=None):
        proposal = {} if stage == 'preparation' else dict(configuration_id=configuration_id or name, cost=enqueue,
            vector=(2, 2) * (M + 1), origin=dict(kind=RULE, M=M, aliases=[dict(kind='GRID', k=k, divisor=4)]))
        return SimpleNamespace(job=Path(name), owner='PR_DF', view=SimpleNamespace(method='PR_DF'),
            demand=demand, enqueue=enqueue, rule={'kind':stage}, status='QUEUED', proposal=proposal)

    tasks = [task(name, 'preparation') for name in base_ranks] + [
        task('slow', 'q3', enqueue=0), task('cheap', 'q3', enqueue=1),
        task('short', 'q3', enqueue=2), task('small-k', 'q3', k=-1, enqueue=3),
        task('standby', 'q3', demand=False, configuration_id='cheap', enqueue=4),
    ]
    queue = executor._ready_queue(tasks=tasks, readiness=dict.fromkeys(base_ranks, True))
    prep_order = [item.job.name for item in queue if item.rule['kind'] == 'preparation']
    q3_order = [item.job.name for item in queue if item.rule['kind'] != 'preparation']
    assert prep_order == ['earlier', 's', 'c', 'a', 'l', 'small-cost', 'deferred']
    # In the strict order an unselected standby Q3 ranks with selected Q3 of
    # the same point; adaptive κ ranks it with its own configuration.
    assert q3_order == ['small-k', 'cheap', 'standby', 'short', 'slow']


def pool(tmp_path, **extra):
    limit = dict(limit_bytes=50 * GIB, roots=[str(tmp_path)], sample_path=str(tmp_path / "storage.json"))
    return dict(ssh_alias="ARTIFICIAL_ONLY", remote_root=str(tmp_path / "pbs"), transport_source="transport",
                transport_root=str(ROOT), python=sys.executable,
                workers=[dict(host_id=host, profile=dict(host_id=host, root=str(ROOT), interpreter=sys.executable,
                         dp_workers=1, slots=1, slot_policy=dict(max_slots=1), storage_limit=limit,
                         route_views={"cbc471c913072de45c25a0ed22d51dff8a9b7034": str(ROOT)})) for host in HOSTS],
                resources=dict(ncpus=96, mem="350gb", walltime="72:00:00", queue="workq"),
                allocation_sizing=dict(per_task_resources=True, q3_startup_memory_bytes_per_task=GIB),
                **extra)


def transport(settings):
    return dict(pbs=settings, pbs_dispatch_gateway=dict(path="/fixed/gateway", sha256="bound",
                split_exchange=True, compute_storage_sampling=True, bounded_results=True, defer_q3_evidence=True,
                selective_harvest=True), pbs_gateway_storage_launcher=dict(path="/fixed/worker", sha256="bound"),
                pbs_gateway_completion_workers=2, port=0)


def fixed_scope(tmp_path):
    plan = dict(owner="fixture", binding=dict(system="H8", rank=28, hamiltonian="artificial"), target=-1.0, compiler="fixed",
                scope=dict(system="H8", M=0, methods=dict(FULL_PF={}), scaled_shots={}, price_paths=1),
                cases=[dict(id=host, method="FULL_PF", width_over_h=1, formula="2nd", prefix=28, rounds=[dict(
                    id=host+"-physical", method="FULL", formula="2nd", q=1, prefix=28, R_outer=None)]) for host in HOSTS],
                designs=[])
    path = tmp_path / "PLAN.json"
    central.write(path, plan)
    return plan, dict(plan=dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
                      pbs_nodes=2, batch_sizes={"signal": 1},
                      provider_source=dict(commit="fixture", files={}), assets={"controller_path": "fixture"})


@pytest.mark.parametrize('system', ['H2', 'H4', 'H6', 'H8'])
def test_scoped_coarse_order_does_not_depend_on_the_molecule(tmp_path, monkeypatch, system):
    monkeypatch.setenv('RPE_HCHAIN_RESOURCE_ALLOCATION', str(tmp_path))
    plan, _ = fixed_scope(tmp_path)
    plan['scope']['system'] = system
    plan['cases'] = [dict(id=str(width), method='FULL_PF', prefix=1, width_over_h=width)
                     for width in (1, 2, 3, 4)]
    ordered = hchain.prioritize_scoped_cases(plan, {}, unlimited=True)
    assert ordered['exploration_priority'] == {'1': 0, '2': 1, '3': 0, '4': 0}
    assert plan == {k:v for k,v in ordered.items() if k != 'exploration_priority'}
    assert hchain.prioritize_scoped_cases(ordered, {}, unlimited=False) is ordered
    assert hchain.prioritize_scoped_cases(plan, {}, unlimited=False) is plan
    monkeypatch.delenv('RPE_HCHAIN_RESOURCE_ALLOCATION')
    assert hchain.prioritize_scoped_cases(plan, {}, unlimited=True) is plan


@pytest.mark.parametrize('system', ['H6', 'H8'])
def test_finite_scoped_round_retains_frozen_provider_order(tmp_path, monkeypatch, system):
    from trottertracks.rpe_pbs_offline import FIXED_H68_PROVIDER

    monkeypatch.delenv('RPE_HCHAIN_RESOURCE_ALLOCATION', raising=False)
    plan, settings = fixed_scope(tmp_path)
    plan['scope']['system'] = system
    plan['cases'] = [dict(id=str(width), method='FULL_PF', prefix=1, width_over_h=width)
                     for width in (1, 2, 3, 4)]
    settings['provider_source']['commit'] = FIXED_H68_PROVIDER
    ordered = hchain.prioritize_scoped_cases(plan, settings, unlimited=False)
    assert ordered['exploration_priority'] == {'1': 0, '2': 1, '3': 0, '4': 0}


def test_older_hchain_run_cannot_resume_over_later_unresolved_owner(tmp_path, monkeypatch):
    _, options = fixed_scope(tmp_path)
    options['pbs_nodes']=0
    template=tmp_path/'template.json'
    profile=dict(host_id='local',slots=1)
    central.write(template,dict(max_new_q3_per_method={'FULL_PF':0},
        executor=dict(scheduler='concurrent', distributed=dict(local_worker=profile,port=0))))
    config=dict(hchain_profiles={'H8':dict(hchain=options,entry='method',round=str(template))},
                readiness_metadata={'H8':{}},state_directory=str(tmp_path/'central'),code_root=str(ROOT),
                code_source='fixed',computation_source='fixed',python=sys.executable)
    monkeypatch.setattr(central,'fixed_implementation',lambda *_:{'source':'fixed'})
    monkeypatch.setattr(scope,'provider_root',lambda *_:ROOT)
    launched=[]
    def launch(run, *_):
        launched.append(run)
        mark=dict(invocation_id='first',pid=0)
        central.write(run/'LAUNCH.json',mark)
        central.write(run/'EXIT.json',dict(mark,returncode=0))
    gateway=central.Gateway(config,launch=launch)
    request=dict(scope=dict(system='H8'),instruction='Artificial only')
    first=gateway.handle(dict(request, action='start'))
    original=Path(first['run_directory'])
    # A different operating template creates a later related run.
    profile['slots']=2
    central.write(template,dict(max_new_q3_per_method={'FULL_PF':0},
        executor=dict(scheduler='concurrent', distributed=dict(local_worker=profile,port=0))))
    later=gateway.handle(dict(request,action='prepare'))
    peer=Path(later['run_directory'])
    assert peer != original
    central.write(peer/'LAUNCH.json',dict(invocation_id='later',pid=0))
    before=central.load(original/'ROUND.requested.json')
    with pytest.raises(central.RequestError,match='10.5'):
        gateway.handle(dict(action='resume',run_id=original.name,instruction='Artificial only'))
    report=central.load(original/'DUPLICATE_PREFLIGHT.json')
    assert report['owned_unresolved_prior_jobs']==[str(peer.resolve())]
    assert central.load(original/'ROUND.requested.json')==before
    assert launched==[original]
    central.write(peer/'EXIT.json',dict(invocation_id='later',returncode=0))
    assert gateway.handle(dict(action='resume',run_id=original.name,instruction='Artificial only'))['status']=='STARTED'


@pytest.mark.parametrize('named', [False, 'one', 'two'])
def test_normal_start_resume_pin_the_same_two_worker_round(tmp_path, monkeypatch, named):
    _, hchain_options = fixed_scope(tmp_path)
    round_path = tmp_path / "template.json"
    central.write(round_path, dict(max_new_q3_per_method={"FULL_PF": 0}, executor=dict(scheduler="concurrent",
        distributed=transport(pool(tmp_path, task_seconds=dict(q3=60)))) ))
    config = dict(hchain_profiles={"H8": dict(hchain=hchain_options, entry="method", round=str(round_path))},
                  readiness_metadata={"H8": {}}, state_directory=str(tmp_path / "central"),
                  code_root=str(ROOT), code_source="fixed", computation_source="fixed", python=sys.executable)
    monkeypatch.setattr(central, "fixed_implementation", lambda config: {"source": "fixed"})
    monkeypatch.setattr(scope, "provider_root", lambda settings: ROOT)
    calls = []

    def round_call(root, run, problem, spec, extra, **kwargs):
        calls.append((run, problem, spec))

    monkeypatch.setattr(hchain, "run_round", round_call)

    def launch(run, problem, spec):
        cli.round_mode(SimpleNamespace(round=run/"ROUND.json", run_dir=run), problem, [])
        marker = dict(invocation_id=str(len(calls)), pid=0)
        central.write(run / "LAUNCH.json", marker)
        central.write(run / "EXIT.json", dict(marker, returncode=0))

    gateway = central.Gateway(config, launch=launch)
    request = dict(scope=dict(system="H8"), instruction="Synthetic H8 only")
    chosen = list(HOSTS)
    if named:
        # The legacy shared-pilot hold setting must not restrict named slots.
        template = central.load(round_path)
        template['executor']['distributed']['pbs_hold_node'] = True
        central.write(round_path, template)
        config['release_worker_policy'] = {'pbs_hold_node':True}
    if named == 'one':
        chosen = [HOSTS[1]]
        request['scope']['pbs_reservations'] = {HOSTS[1]:'standby-1'}
    elif named == 'two':
        request['scope']['pbs_reservations'] = dict(zip(HOSTS,['standby-0','standby-1']))
    preview = gateway.handle(dict(request, action="preview"))
    assert preview["applied"]["execution_hosts"] == chosen
    if named:
        assert preview['applied']['pbs_reservations'] == request['scope']['pbs_reservations']
    started = gateway.handle(dict(request, action="start"))
    assert started["status"] == "STARTED"
    assert started["preflight"]["status"] == "PASS"
    run = Path(started["run_directory"])
    gateway.handle(dict(action="stop", run_id=started["run_id"]))
    central.write(round_path, {"new_template": "belongs to a different future Start"})
    resumed = gateway.handle(dict(action="resume", run_id=started["run_id"], instruction=request["instruction"]))
    assert resumed["status"] == "STARTED"
    assert calls[0] == calls[1]
    assert calls[1][0] == run
    assert calls[1][2]["executor"]["distributed"]["pbs"]["allocation_sizing"]["fixed_node_resources"]
    if named:
        pbs = calls[1][2]['executor']['distributed']['pbs']
        assert pbs['managed_reservations'] == request['scope']['pbs_reservations']
        assert [worker['host_id'] for worker in pbs['workers']] == chosen
        assert not calls[1][2]['executor']['distributed'].get('pbs_hold_node')
    assert len(list((run / "stop-history").glob("*.json"))) == 1


@pytest.mark.parametrize(('screened','held'),[(False,False),(True,False),(True,True)])
def test_new_round_feeds_collected_inputs_back_to_the_common_optimizer(tmp_path, monkeypatch,screened,held, report_case=None):
    import rpe_hchain_preparation_reuse as reuse
    from trottertracks.rpe_q3_store import QueueConnectionBusy
    predecessor = {'session_directory':'/prior/allocations/token','pbs_job':'12.pbs','package':'part'}
    monkeypatch.setenv('RPE_HCHAIN_RESOURCE_ALLOCATION','/next/allocations/token')
    discover = Mock(return_value=[predecessor])
    seed = Mock(return_value=0)
    monkeypatch.setattr(reuse,'keeper_resource_predecessors',discover)
    monkeypatch.setattr(reuse,'seed_prior_worker_resources',seed)
    plan, options = fixed_scope(tmp_path)
    if screened:options['screened_ready_streaming']=True
    run = tmp_path / "run"
    run.mkdir()
    if report_case:
        monkeypatch.setenv('RPE_PBS_INDEPENDENT_PREPARATION', '1')
        monkeypatch.setenv('RPE_PBS_CONTROLLER_ROLLOVER_PART', str(run))
    cfg = run / "round.json"
    distributed = transport(pool(tmp_path, task_seconds=dict(signal=60, q3=60)))
    central.write(cfg, dict(executor=dict(scheduler="concurrent", distributed=distributed),
                           max_new_q3_per_method={"FULL_PF": "UNLIMITED"}))
    problem, spec, _ = scope.resolve(dict(hchain=options, round=str(cfg)), dict(action="start",
        scope=dict(system="H8", preparation_budgets=dict(signal="UNLIMITED"))))
    central.write(run / "APPLIED_SCOPE.json", dict(run_id=run.name, applied=dict(requested=dict(
        hchain_scope=dict(system="H8", methods={"FULL_PF": {"width_over_h": [1]}})))))
    central.write(run / "PROBLEM.json", problem)
    if report_case:
        spec['hchain'].update(case_ids=list(HOSTS), compact_intermediate_reports=True)
    calls = []
    executor = SimpleNamespace(
        _user_stop_requested=lambda: False, state=SimpleNamespace(cv=Condition(), failure=None),
        artifact_cache=ArtifactCache(run/"cas"), source_manifest={"commit":"fixture","files":{}},
        store=SimpleNamespace(failed_preparation_imports=lambda **_: [], rows_for=lambda jobs: {}),
        finish=lambda: None)
    provider = SimpleNamespace(
        select_cases=lambda plan, cases: dict(plan, cases=cases), price_models=lambda *args, **kwargs: ({}, []),
        ready_batch=lambda plan, run, methods, installed, **kwargs: dict(cases=[
            case for case in plan["cases"] if case["id"] not in installed
            and (run / "signals" / (case["rounds"][0]["id"] + ".json")).is_file()]))
    worker = SimpleNamespace(h8_preparation_priority=lambda *args: lambda job: (0, 1))
    from threading import Event
    import time
    active=Event();received=[];screen_updates=[];deferred=[]
    executor.log = lambda **event: deferred.append(event['job']) if event['event'] == 'PREPARATION_ADOPTION_QUEUE_BUSY' else None
    if report_case:
        executor._user_stop_requested = lambda: (run/'STOP_REQUESTED.json').exists()
        executor.store.report_ledger_sequence = lambda: 17
        executor.execution_holds = {}
        executor.prior_q3_holds = []
    if screened:
        executor.supports_nonblocking_prefetch=True
        def update(*_):
            assert not active.is_set(), 'screen must not change during active selector'
            screen_updates.append(1)
            return set()
        screen=SimpleNamespace(update=update,state={'skip_price_cells':set()})
        monkeypatch.setattr(hchain,'price_screen',lambda *_a,**_k:screen)
    monkeypatch.setattr(scope, "provider_root", lambda settings: ROOT)
    monkeypatch.setattr(hchain, "load_provider", lambda path: (provider, worker))
    monkeypatch.setattr(hchain, "prepared_case", lambda provider, run, plan, case, models, **kwargs: (
        [dict(unit_price_RZ=1)] * 2, dict(signal_packet=case["id"]), dict(kind="hchain_scoped_q3")))

    def register(graph,**kwargs):
        assert len(graph["tasks"]) == 2
        assert len(executor.hchain_preparation_priority) == 2
        assert set(kwargs['registration_order']) == {task['name'] for task in graph['tasks']}
        mapping = {}
        for task in graph["tasks"]:
            prep = task["request"]["preparation"]
            packet = executor.artifact_cache.path(prep["inputs"]["PLAN.json"])
            assert central.load(packet)["scope"] == plan["scope"]
            mapping[task["name"]] = prep["outputs"][0]
        return mapping

    executor.configure_preparation_graph = register
    executor.ready_preparations = lambda jobs, **kwargs: (
        sorted(jobs)[:1] if not screened or not received or active.is_set() else [])

    def receive(ex, job, run):
        if screened and not deferred:
            raise QueueConnectionBusy('fixture: adoption connection was busy')
        received.append(job)
        central.write(run / job, {"status": "synthetic"})
        return {"status": "PREPARATION_COMPLETE"}

    def optimize(root, problem, *, context, **kwargs):
        if held:
            assert kwargs['methods'] == ['FULL_PF']
        ready = tuple(row["configuration_id"] for row in context["candidates"] if row["ready"])
        calls.append(ready)
        if screened:
            source=kwargs['ready_source']
            active.set()
            try:
                deadline=time.monotonic()+5
                view=Mock();trial=Mock()
                view.for_method.return_value=trial
                view.routes={'FULL_PF':[]};view.expected={}
                trial.route.return_value={'kind':'fixture'}
                trial.refresh_execution_hold.return_value=None
                trial.expected_for.return_value={}
                pending,take=source.subscribe('FULL_PF',{},[],view)
                while not pending():
                    if time.monotonic()>deadline:pytest.fail('late READY never reached active selector')
                    with executor.state.cv:executor.state.cv.wait(.02)
                late,_=take()
                assert [row['configuration_id'] for row in late]==[HOSTS[1]]
                if report_case in ('handoff', 'user_stop'):
                    hold = dict(configuration_id=HOSTS[0], status='UNKNOWN', job='fixture')
                    executor.execution_holds = {'FULL_PF': {HOSTS[0]: hold}}
                    marker = (dict(reason='PBS_BLOCK_HANDOFF', release_update={'fixture':True})
                              if report_case == 'handoff' else dict(reason='USER_REQUESTED_STOP'))
                    central.write(run/'STOP_REQUESTED.json', marker)
                    return {'FULL_PF': dict(stop_reason='UNRESOLVED_SCALED_SCOPE', execution_holds=[hold],
                                            by_configuration=[dict(configuration_id=HOSTS[0], allocations=[
                                                dict(status='TECHNICAL_HOLD',vector=[1,2])])])}
                return {'FULL_PF':{'stop_reason':'SCALED_SHOT_GRID_COMPLETE'}}
            finally:active.clear()
        evaluator = ConcurrentExecutor(root, run / "toy-optimizer", {"FULL_PF": []}, {}, problem,
                                       budgets={"FULL_PF": 0}, science_approved=False)
        try:
            return optimizer.optimize(root, problem, context=context, executor=evaluator,
                                      max_new=0, science_approved=False)
        finally:
            evaluator.finish()

    monkeypatch.setattr(hchain, "publish_preparation", receive)
    saved = dict(stop_reason='UNKNOWN_RESULT', resume_records=[dict(configuration_id='held')])
    if held:
        spec['hchain'].update(case_ids=list(HOSTS),compact_intermediate_reports=True)
        spec['methods'] = [*spec['methods'], 'PR_DF']
        spec['max_new_q3_per_method']['PR_DF'] = 3
        central.write(run/'ROUND_RESULT.json', dict(methods={'PR_DF':saved}))
    def factory(*args):
        if held:
            assert args[-1]['executor']['distributed']['pbs_held_methods'] == ['PR_DF']
        return executor,optimize
    children = []
    if report_case:
        from rpe_hchain_async_report import AsyncReport
        real_start = AsyncReport._start
        def started(self, *args):
            real_start(self, *args)
            children.append(self.active[1])
        monkeypatch.setattr(AsyncReport, '_start', started)
    hchain.run_round(ROOT, run, problem, spec, [], make_executor=factory,pbs_held_methods=['PR_DF'] if held else [])
    if report_case in ('handoff', 'user_stop'):
        import os
        from trottertracks.rpe_saved_report import resume_checkpoint
        checkpoint = resume_checkpoint(run/'ROUND_RESULT.json')
        assert checkpoint['phase'] == 'STOPPED'
        assert checkpoint['stop_kind'] == ('HANDOFF' if report_case == 'handoff' else 'USER_STOP')
        assert checkpoint['ledger_sequence'] == 17
        assert checkpoint['methods']['FULL_PF']['execution_holds'][0]['status'] == 'UNKNOWN'
        assert not (run/'ROUND_RESULT.json').exists()
        assert children
        assert os.waitpid(children[-1], 0)[1] == 0
        assert (run/'ROUND_REPORT_GENERATIONS'/checkpoint['generation']/'ROUND_RESULT.json').is_file()
        return
    if report_case == 'terminal':
        from trottertracks.rpe_saved_report import resume_checkpoint
        assert resume_checkpoint(run/'ROUND_RESULT.json') is None
        assert central.load(run/'ROUND_RESULT.json')['report_policy']['hex_integers'] is True
    if held:
        assert central.load(run/'ROUND_RESULT.json')['methods']['PR_DF'] == saved
        assert not (run/'SEARCH_TERMINATION.json').exists()
    discover.assert_called_once_with({'pbs':{'allocation_dir':'/next/allocations/token'}})
    assert seed.call_args.args[1]['pbs_preparation_predecessors'] == [predecessor]
    assert 'pbs_preparation_predecessors' not in spec['hchain']
    assert calls == ([(HOSTS[0],)] if screened else [(HOSTS[0],), HOSTS])
    if screened:
        assert len(screen_updates)>=2
        assert deferred == received[:1]
    assert set(central.load(run/"ROUND_RESULT.json")["ready"]) == set(HOSTS)
    view = central.load(run/"SEARCH_MAP_SUMMARY.json")
    assert view["system"] == "H8" and view["methods"][0]["scope"] == {"Δ/h": "1"}


@pytest.mark.parametrize('report_case', ['handoff', 'user_stop', 'terminal'])
def test_independent_report_driver_uses_checkpoint_or_full_final(tmp_path, monkeypatch, report_case):
    test_new_round_feeds_collected_inputs_back_to_the_common_optimizer(
        tmp_path, monkeypatch, screened=True, held=False, report_case=report_case)


def test_two_allocations_sample_and_recover_their_own_artifacts(tmp_path, monkeypatch):
    settings = pool(tmp_path, task_seconds=dict(q3=60))
    profile = transport(settings)
    assert scope.pbs_profiles(profile, 2) == list(HOSTS)
    server = SimpleNamespace(server_address=("127.0.0.1", 1), shutdown=lambda: None, server_close=lambda: None)
    monkeypatch.setattr(coordinator, "serve", lambda *args: (server, SimpleNamespace(join=lambda: None)))
    monkeypatch.setattr(pbs.PbsManager, "start", lambda self: None)
    routes = {"PR_DF": [prepared(tmp_path, host) for host in HOSTS]}
    method_problem = dict(accuracy=dict(epsilon_E_decimal="0.00159360010199040"), target=dict(energy_ha=-1.0),
                          rpe=dict(M=0))
    source = cli.head()
    executor = DistributedExecutor(ROOT, tmp_path / "run", routes, {host: dict(M=0) for host in HOSTS},
                                   method_problem, optimizer_source=source, max_concurrent=2, budgets={"PR_DF": 2},
                                   distributed=profile)
    manager = executor.pbs_manager
    # Stub only the cluster transport. The state, chunk reader and ownership checks are real.
    remote = Mock()
    remote.storage_report.side_effect = AssertionError("login-node scan")
    manager.gateway = remote
    manager.evidence_gateway = remote
    observed = Counter()

    def rpc(message):
        if message["action"] == "exchange":
            return dict(allocations=[], requests={})
        if message["action"] == "read_bulk_chunk":
            observed[message["token"]] += 1
            return gateway_wire.read_bulk_chunk(tmp_path / message["token"], message)
        return {}

    remote.call.side_effect = rpc
    try:
        method = executor.for_method("PR_DF")
        proposals = [dict(configuration_id=host, vector=(1, 1), cost=Fraction(20), origin=dict(kind="fixture"))
                     for host in HOSTS]
        policy = {}
        for host, proposal in zip(HOSTS, proposals, strict=True):
            job = method.job_dir(proposal)
            request = method.request(proposal, job, method.route(host))
            fingerprint = dict(host_id=host, fixture=True)
            row = dict(method="PR_DF", request_sha256=coordinator.digest(request), input_hashes=[],
                       source_manifest=executor.source_manifest, source_manifest_sha256=coordinator.digest(executor.source_manifest),
                       eligible_host_ids=[host], hosts={host: dict(status="PASS",
                           current_host_fingerprint_sha256=coordinator.digest(fingerprint))})
            row["decision_sha256"] = coordinator.digest(row)
            policy[job.name] = row
        executor.distributed["host_eligibility"] = dict(schema="RPE_Q3_HOST_ELIGIBILITY_V1", jobs=policy)
        tasks = [method._enqueue(proposal, demand=True) for proposal in proposals]
        manager.cycle()
        allocations = {record["spec"]["profile"]["host_id"]: record["spec"]
                       for record in manager.state["allocations"].values()}
        assert list(allocations) == list(HOSTS)
        tokens = []
        for host, task, proposal in zip(HOSTS, tasks, proposals, strict=True):
            allocation = allocations[host]
            token = allocation["token"]
            tokens.append(token)
            assert allocation["resources"] == settings["resources"]
            assert allocation["profile"]["pbs"]["compute_storage_sampling"] is True
            assert allocation["profile"]["pbs"]["defer_q3_evidence"] is True
            sample_root = tmp_path / token
            sample_root.mkdir()
            sample = sample_root / "STORAGE_USAGE_GATEWAY.json"
            limit = dict(allocation["profile"]["storage_limit"], sample_path=str(sample))
            measured = storage.report(limit, spools=(), refresh=True)
            assert measured["accepting_new_jobs"] is True
            assert launcher.GatewayStorage(sample, max_age=60, local_clock=True).report(limit) == measured
            resources = dict(cpu_count=96, memory_bytes=350 * GIB)
            offer = dict(accepting=True, remaining_seconds=72 * 3600, resources=resources, job_id=token + ".fixture")
            manager.allocations.append(dict(token=token, host_id=host, status="R", job_id=offer["job_id"], worker=offer))
            polled = manager._dispatch(token, dict(request_id=token + "-poll", endpoint="/v1/poll",
                payload=dict(host_id=host, slots=1, source_sha=source,
                    resource_report=dict(pbs=dict(offer, resource_pool=resources), storage=measured),
                    host_fingerprints={task.job.name: dict(host_id=host, fixture=True)})))
            assert polled["ok"], polled
            assignment, = polled["result"]["assignments"]
            identity = dict(configuration_id=host, M=0, contract_matches=True, allocation=[dict(m=0, N_X=1, N_Y=1)])
            root = tmp_path / (host + "-result")
            root.mkdir()
            central.write(root / "OUTCOME.json", dict(request_id=assignment["job_id"],
                route="hchain_scoped_q3", status=optimizer.PASS, identity=identity, MSE_lower=0, MSE_upper=0))
            central.write(root / "PROCESS_RETURN.json", dict(returncode=0, signal=None))
            owner = {key: assignment[key] for key in ("job_id", "attempt_id", "request_sha256")}
            data = (host.encode() + b"x" * 1024**2)
            central.write(sample_root / "PROFILE.json", allocation["profile"])
            attempt = Path(allocation["profile"]["work_dir"]) / owner["job_id"] / owner["attempt_id"]
            central.write(attempt / "ASSIGNMENT.json", assignment)
            (attempt / "HCHAIN_RESULT.json").write_bytes(data)
            files = {path.name: base64.b64encode(path.read_bytes()).decode() for path in root.iterdir()}
            response = manager._complete_with_deferred_evidence(token, dict(request_id=token, payload=dict(
                owner, host_id=host, files=files, pbs_evidence={"HCHAIN_RESULT.json": len(data)})))
            assert response["result"]["evidence_pending"] is True
            marker = manager.evidence_directory / owner["job_id"] / (owner["attempt_id"] + ".json")
            manager._archive_evidence(marker, pbs.read(marker))
            assert method.answer(proposal)["status"] == optimizer.PASS
            assert (task.job / "HCHAIN_RESULT.json").read_bytes() == data
        assert len(set(tokens)) == 2
        # Both independently owned artifacts fit the upgraded bounded chunk.
        assert list(observed.values()) == [1, 1]
        remote.storage_report.assert_not_called()
    finally:
        manager.close = lambda **kwargs: manager.lock.close()
        with executor.state.cv:
            for task in executor.state.tasks.values():
                if task.status == "RUNNING":
                    task.status = "DONE"
                    task.event.set()
            executor.state.active = 0
            executor.state.cv.notify_all()
        executor.finish()


import pytest


@pytest.mark.parametrize("system", ["H6", "H8"])
def test_hchain_independent_parent_and_child_use_exact_cases(tmp_path, monkeypatch, system):
    from trottertracks import rpe_pbs_offline as offline

    plan, options = fixed_scope(tmp_path)
    plan["cases"][1]["width_over_h"] = 2
    plan["scope"]["system"] = plan["binding"]["system"] = system
    central.write(Path(options["plan"]["path"]), plan)
    options["plan"]["sha256"] = hashlib.sha256(Path(options["plan"]["path"]).read_bytes()).hexdigest()
    options["pbs_offline_search"] = dict(mode="independent", source="a"*40,
        code_root=str(ROOT), interpreter=sys.executable, pbs_share=1,
        memory_bytes_per_task=GIB)
    run = tmp_path/"run"; run.mkdir()
    cfg = run/"template.json"
    distributed = transport(pool(tmp_path, task_seconds=dict(signal=60, q3=60)))
    central.write(cfg, dict(round_id="fixed", executor=dict(scheduler="concurrent", distributed=distributed),
                            max_new_q3_per_method={"FULL_PF": 3}))
    policy = {"pbs_offline_search": options.pop("pbs_offline_search")}
    problem, spec, canonical = scope.resolve(dict(hchain=options, round=str(cfg), release_worker_policy=policy),
        dict(action="start", scope=dict(system=system, preparation_budgets=dict(signal=5, compile=0, audit=0))))
    for name, data in (("ROUND.json", spec), ("PROBLEM.json", problem),
                       ("APPLIED_SCOPE.json", dict(run_id="search-test", scope=canonical))):
        central.write(run/name, data)
    monkeypatch.setattr(scope,'provider_root',lambda _:ROOT)
    monkeypatch.setattr(hchain,'load_provider',lambda *_:(
        SimpleNamespace(select_cases=lambda p,c:dict(p,cases=c)),
        SimpleNamespace(h8_preparation_priority=lambda *args:lambda job:(0,1))))
    partition = hchain.partition_for_run(run, spec)
    assert hchain.partition_for_run(run, spec) == partition
    assert len(partition["parts"]) == len(offline.pbs_units(partition)) == 2
    assert all(block["owner"] == "pbs" for block in partition["parts"])
    assert sum(block["q3_budget"] for block in partition["parts"]) == 3
    assert sum(block["preparation_budgets"]["signal"] for block in partition["parts"]) == 5
    profile = distributed["pbs"]["workers"][0]["profile"]
    children = []
    for part in offline.pbs_units(partition):
        child_problem, child = offline.part_documents(partition, part, profile, tmp_path/part["id"])
        assert child["executor"]["distributed"]["execution_hosts"] == ["local"]
        assert "pbs" not in child["executor"]["distributed"]
        assert "pbs_offline_search" not in child["hchain"]
        second_profile = dict(profile, host_id="pbs-b", storage_limit=dict(profile["storage_limit"],
            sample_path=str(tmp_path/"replacement-sampler.json")))
        assert offline.part_documents(partition, part, second_profile, tmp_path/part["id"]) == (child_problem, child)
        _, cases = hchain.selected_plan(child["hchain"], child_problem, child["methods"])
        children.extend(case["id"] for case in cases)
    assert Counter(children) == Counter(HOSTS)
    manager = SimpleNamespace(independent_finished=lambda: True, detached=False,
        independent_coverage=lambda: {part['id']: {'termination': {'reason': 'HCHAIN_SCOPE_COMPLETE'}} for part in offline.pbs_units(partition)})
    executor = SimpleNamespace(pbs_manager=manager, _user_stop_requested=lambda: False, finish=Mock())
    factory = Mock(return_value=(executor, None))
    hchain.run_round(ROOT, run, problem, spec, [], make_executor=factory)
    assert factory.call_args.args[-1]["executor"]["distributed"]["pbs_offline_plan"] == partition
    assert not (run/"distributed/PREPARATION_GRAPH.json").exists()
    assert central.load(run/"SEARCH_TERMINATION.json")["reason"] == "HCHAIN_SCOPE_COMPLETE"
    executor.finish.assert_called_once()


def test_hchain_partition_completion_never_marks_unknown_or_missing_methods(tmp_path):
    for results in ({}, {"FULL_PF": {"stop_reason": "UNKNOWN_RESULT"}},
                    {"FULL_PF": {"stop_reason": "WAITING_FOR_INPUTS"}}):
        hchain.finish_block(tmp_path, results, ["FULL_PF"])
        assert not (tmp_path/"SEARCH_TERMINATION.json").exists()
    hchain.finish_block(tmp_path, {"FULL_PF": {"stop_reason": "SCALED_SHOT_GRID_COMPLETE"}}, ["FULL_PF"])
    assert central.load(tmp_path/"SEARCH_TERMINATION.json")["reason"] == "HCHAIN_SCOPE_COMPLETE"


def test_hchain_partition_charges_legacy_attempts_only_once(tmp_path):
    from trottertracks.rpe_pbs_offline import prepare_plan, restrict_round

    plan, opts = fixed_scope(tmp_path)
    plan["cases"][1]["width_over_h"] = 2
    central.write(Path(opts["plan"]["path"]), plan)
    opts["plan"]["sha256"] = hashlib.sha256(Path(opts["plan"]["path"]).read_bytes()).hexdigest()
    legacy = tmp_path/"legacy"; legacy.mkdir()
    central.write(legacy/"LEGACY.json", dict(schema="RPE_HCHAIN_LEGACY_V1", owner=plan["owner"],
        plan_sha256=opts["plan"]["sha256"], records=[{"configuration_id":HOSTS[0]}],
        holds=[{"configuration_id":HOSTS[1]}], spent={"FULL_PF":2}))
    opts["legacy"] = dict(directory=str(legacy), sha256=hashlib.sha256((legacy/"LEGACY.json").read_bytes()).hexdigest())
    run = tmp_path/"run"; run.mkdir()
    spec = dict(methods=["FULL_PF"], hchain=opts, science_approved=True, round_id="fixed",
                max_new_q3_per_method={"FULL_PF":5},
                executor=dict(distributed=transport(pool(tmp_path))))
    for name,value in (("ROUND.json",spec),("PROBLEM.json",{}),("APPLIED_SCOPE.json",dict(run_id="test"))):
        central.write(run/name,value)
    partition=prepare_plan(run,dict(mode="independent",source="a"*40,code_root=str(ROOT),interpreter=sys.executable))
    assert sum(p["q3_budget"]-1 for p in partition["parts"]) == 3
    assert sum(restrict_round(partition,[p])["max_new_q3_per_method"]["FULL_PF"] for p in partition["parts"]) == 5


def test_hchain_partition_keeps_only_source_bound_rte_estimates(tmp_path):
    original = {"cases":[{"id":"a"},{"id":"b"}]}
    part = {"cases":[{"id":"b"}]}
    path = tmp_path/"provider.py"; path.touch()
    forecast_path = tmp_path/"forecast.json"; forecast_path.touch()
    forecast = {"comparison_id":"a,b","estimates":[{"configuration_id":"b","estimated_total_RZ":123}],
                "incumbent":{"configuration_id":"a","total_RZ":456}}
    provider=SimpleNamespace(__file__=str(path),read=lambda path:forecast,
        pure_rte=SimpleNamespace(FORECAST=forecast_path.name,
            comparison_id=lambda plan:','.join(case["id"] for case in plan["cases"])),
        build_price_pruning=lambda plan,run,forecast:forecast)
    observed=hchain.price_screen(provider,part,tmp_path,{"saved_price_screen":True},full_plan=original)
    assert observed["comparison_id"]=="b" and observed["original_comparison_id"]=="a,b"
    assert observed["estimates"]==forecast["estimates"] and observed["incumbent"] is None
    assert hchain.price_screen(provider,part,tmp_path,{"saved_price_screen":True},full_plan=part) is None


def test_pbs_only_metadata_preflight_keeps_raw_inputs_on_compute_site(tmp_path):
    import rpe_hchain_legacy as legacy
    plan, options = fixed_scope(tmp_path)
    root=tmp_path/"legacy-local";root.mkdir()
    raw=b'fixed plan metadata'
    (root/"PLAN.json").write_bytes(raw)
    checksum=hashlib.sha256(raw).hexdigest()
    record=dict(schema="RPE_HCHAIN_LEGACY_V1",owner=plan["owner"],plan_sha256=options["plan"]["sha256"],
                records=[],holds=[],spent={},cases={},jobs=[],
                files={"PLAN.json":checksum,"prices/not-local.json":"d"*64})
    central.write(root/"LEGACY.json",record)
    options["legacy"]=dict(directory=str(root),sha256=hashlib.sha256((root/"LEGACY.json").read_bytes()).hexdigest())
    assert legacy.checked(options,plan,verify_files=True,metadata_only=True)[1]==record
    with pytest.raises((ValueError,OSError)):
        legacy.checked(options,plan,verify_files=True)


def test_legacy_q3_rss_seed_matches_runtime_and_preserves_larger_live_peak(tmp_path):
    import rpe_hchain_legacy as legacy
    from rpe_hchain_q3 import RISK_COMMIT
    from trottertracks import rpe_q3_resources as resources

    runtime={"interpreter":"/fixed/python","dp_workers":7,"task_cpu_count":8}
    request=dict(method="FULL_PF",configuration_id="a",N_X=[8,4],N_Y=[8,4],
                 route=dict(kind="h6_df19_scoped_q3",view_commit=RISK_COMMIT,
                            interpreter=runtime["interpreter"],allocated_cpus=8))
    folder="jobs/FULL_PF/a";path=tmp_path/folder;path.mkdir(parents=True)
    sample=dict(method="FULL_PF",shots=[8,8,4,4],status="FINISHED",usable=True,
                returncode=0,outcome_status="PASS",sampled_peak_rss_bytes=1024**3)
    central.write(path/"REQUEST.json",request);central.write(path/"Q3_MEMORY.json",sample)
    history=dict(source_job="test",records=[dict(configuration_id="a",N_X=[8,4],N_Y=[8,4],status="PASS")],
                 jobs=[folder],files={f"{folder}/{name}":legacy.digest(path/name) for name in ("REQUEST.json","Q3_MEMORY.json")})
    seed=legacy.resource_peaks((tmp_path,history),runtime)
    kind=resources.measured_resource_class(request,runtime=runtime,preparation_detail=True)
    assert seed["counts"]=={kind:1}
    assert seed["task_resource_peaks"][kind]["dp_workers"]==8
    old=dict(task_resource_peaks={kind:dict(peak_rss_bytes=2*1024**3)},isolated_resource_class=kind)
    merged=legacy.seed_resource_state(old,seed)
    assert merged["task_resource_peaks"][kind]["peak_rss_bytes"]==2*1024**3
    assert "isolated_resource_class" not in merged and old["isolated_resource_class"]==kind
    assert not legacy.resource_peaks((tmp_path,history),dict(runtime,dp_workers=3))["counts"]


def test_compile_pair_priority_prefers_small_circuit_even_if_other_candidate_nearer():
    small=dict(q=1,prefix=5,R_outer=3)
    large=dict(q=25,prefix=10,R_outer=100)
    assert hchain.preparation_order("price",small,(1,99)) < hchain.preparation_order("price",large,(0,1))
    assert hchain.preparation_order("signal",large,(0,1)) < hchain.preparation_order("signal",small,(1,99))


def test_dispatch_priorities_use_saved_cost_only_after_small_compile():
    from fractions import Fraction
    small = dict(q=1, prefix=5, R_outer=3)
    large = dict(q=25, prefix=10, R_outer=100)
    huge = dict(q=50, prefix=10, R_outer=100)
    order = hchain.dispatch_preparation_order
    assert order("price", small, (1,99)) < order("price", huge, (0,1), Fraction(1))
    assert order("price", huge, (0,1), Fraction(1)) < order("price", large, (0,1), Fraction(2))
    assert order("price", large, (0,1)) < order("price", huge, (0,1))


def test_distinct_molecules_can_start_independently_and_shared_host_waits(tmp_path, monkeypatch):
    import json, sqlite3
    plan, h8 = fixed_scope(tmp_path)
    h8['pbs_nodes'] = 0
    h6plan = dict(plan, scope=dict(plan['scope'], system='H6'), binding=dict(plan['binding'], system='H6'))
    h6path = tmp_path/'H6.json'
    central.write(h6path, h6plan)
    h6 = dict(h8, plan=dict(path=str(h6path), sha256=hashlib.sha256(h6path.read_bytes()).hexdigest()))
    state = tmp_path/'central'
    config = dict(hchain_profiles={}, state_directory=str(state), code_root=str(ROOT),
                  code_source='fixed', computation_source='fixed', python=sys.executable)
    for system, opts in [('H6',h6), ('H8',h8)]:
        path = tmp_path/(system+'-template.json')
        local = dict(host_id='local',slots=1,work_dir=str(tmp_path/system/'local'))
        remote = dict(host_id='local0-wsl',slots=1,work_dir='/fixture/'+system)
        d = dict(local_worker=local, port=0, relay={'workers':[{'host_id':'local0-wsl','transport':'ssh-wsl'}]},
                 preparation_profiles={'local':local,'local0-wsl':remote})
        central.write(path,dict(max_new_q3_per_method={'FULL_PF':0},executor=dict(scheduler='concurrent',distributed=d)))
        config['hchain_profiles'][system] = dict(hchain=opts,entry='method',round=str(path))
    monkeypatch.setattr(central,'fixed_implementation',lambda *_:{'source':'fixed'})
    monkeypatch.setattr(scope,'provider_root',lambda *_:ROOT)
    launched=[]
    def launch(run, *_):
        launched.append(run)
        central.write(run/'LAUNCH.json', dict(invocation_id=run.name, pid=0))
    gateway=central.Gateway(config, preflight=lambda *_:dict(status='PASS'), launch=launch)
    def start(system, hosts):
        return gateway.handle(dict(action='start',instruction='Artificial only',scope=dict(system=system,execution_hosts=hosts)))
    a=start('H8',['local'])
    first=Path(a['run_directory'])
    with pytest.raises(central.RequestError,match='HOST_NOT_DRAINED'):
        start('H6',['local'])
    b=start('H6',['local0-wsl'])
    assert a['run_id']!=b['run_id'] and len(launched)==2
    assert central.load(state/'CURRENT_TARGET.json')['run_id']==a['run_id']
    # Target changes do not alter the first run's fixed scope or ownership.
    assert central.load(first/'ROUND.requested.json')['executor']['distributed']['execution_hosts']==['local']
    assert central.load(first/'LAUNCH.json')['invocation_id']==first.name
    # An active peer can release a host only when explicitly paused and drained.
    central.write(first/'HOST_ADMISSION.json',{'hosts':{'local':{'accepting':False}}})
    db=first/'distributed/QUEUE.sqlite3'; db.parent.mkdir(exist_ok=True)
    with sqlite3.connect(db) as c:
        c.execute('CREATE TABLE jobs (host_id TEXT, state TEXT, detail TEXT)')
        c.execute('INSERT INTO jobs VALUES (?,?,?)',('local','RUNNING','{}'))
    with pytest.raises(central.RequestError,match='HOST_NOT_DRAINED'):
        start('H6',['local'])
    with sqlite3.connect(db) as c:
        c.execute('UPDATE jobs SET state=?,detail=?',('UNKNOWN',json.dumps({'resource_released':True})))
    # This is an operational host-partition check, not a new launch of the same H6 evaluation.
    from trottertracks.rpe_run_hosts import conflicting_hosts
    d={'local_worker':{'host_id':'local','slots':1,'work_dir':str(tmp_path/'H6'/'local')},'exclusive_non_pbs_hosts':True}
    assert conflicting_hosts(state,Path(b['run_directory']),d)==[]
    d['local_worker']['work_dir']=str(tmp_path/'H8'/'local')
    assert conflicting_hosts(state,Path(b['run_directory']),d)[0]['reason']=='SHARED_WORK_DIR'


def test_active_overlay_relay_is_a_host_owner_even_if_not_in_saved_round(tmp_path):
    from trottertracks.rpe_run_hosts import conflicting_hosts
    peer=tmp_path/'old'; target=tmp_path/'new'; peer.mkdir()
    central.write(tmp_path/'RUNS.json',{'old':dict(run_directory=str(peer))})
    central.write(peer/'LAUNCH.json',{'invocation_id':'active'})
    central.write(peer/'ROUND.requested.json',{'executor':{'distributed':{'local_worker':{'host_id':'local','slots':1}}}})
    central.write(peer/'distributed/relay/CONFIG.json',{'workers':[{'host_id':'local0-wsl','profile':'/old/PROFILE.json'}]})
    new={'exclusive_non_pbs_hosts':True,'execution_hosts':['local0-wsl'],
         'relay':{'workers':[{'host_id':'local0-wsl','profile':'/new/PROFILE.json'}]}}
    assert conflicting_hosts(tmp_path,target,new)==[dict(run_id='old',host_id='local0-wsl',reason='HOST_NOT_DRAINED')]


def test_staged_parallel_profiles_use_distinct_remote_paths_and_ephemeral_ports(tmp_path):
    from prepare_rpe_parallel_host_profiles import prepare
    for system in ('H6','H8'):
        local={'host_id':'local','slots':1,'work_dir':'/local/spool'}
        remote={'host_id':'local0-wsl','slots':1,'work_dir':'/remote/spool'}
        spec={'executor':{'distributed':{'port':8763,'local_worker':local,'preparation_profiles':{'local':local,'local0-wsl':remote},
              'relay':{'workers':[{'host_id':'local0-wsl','profile':'/remote/PROFILE.json'}]}}}}
        target=tmp_path/system
        places=prepare(spec,system,target)
        d=central.load(target/'ROUND.json')['executor']['distributed']
        assert d['port']==0 and d['local_worker']['work_dir']=='/local/molecules/'+system+'/spool'
        assert d['preparation_profiles']['local0-wsl']['work_dir']=='/remote/molecules/'+system+'/spool'
        assert places['local0-wsl']['destination']=='/remote/PROFILE.parallel-'+system+'.json'
        assert d['relay']['workers'][0]['profile']==places['local0-wsl']['destination']
        assert central.load(target/'local0-wsl.PROFILE.json')==d['preparation_profiles']['local0-wsl']


def test_two_molecular_worker_locks_can_coexist_without_launching_science(tmp_path):
    from trottertracks.rpe_run_hosts import isolated_profile
    from trottertracks.rpe_q3_worker import Worker
    profile={'host_id':'local','root':str(ROOT),'interpreter':sys.executable,'slots':1,
             'work_dir':str(tmp_path/'spool')}
    a=Worker(isolated_profile(profile,'H6'),'http://127.0.0.1:1')
    try:
        b=Worker(isolated_profile(profile,'H8'),'http://127.0.0.1:1')
        try:
            assert a.work!=b.work and not a.records and not b.records
            with pytest.raises(ValueError,match='Another polling worker'):
                Worker(isolated_profile(profile,'H6'),'http://127.0.0.1:1')
        finally:b.close()
    finally:a.close()


def test_independent_hchain_readiness_can_fill_startup_window():
    from trottertracks.rpe_q3_worker import Worker
    from concurrent.futures import Future
    worker = object.__new__(Worker)
    worker.profile = {'parallel_hchain_readiness': True, 'task_cpu_count': 8,
                      'slot_policy': {'initial_slots': 12, 'resource_limits': {'cpu_count': 96}}}
    worker.eligibility_challenges = [dict(job_id=str(i), request={'route':{'kind':'preparation'},
        'preparation':{'provider':'HCHAIN_SCOPED','stage':'signal'}}) for i in range(16)]
    worker._native_readiness = SimpleNamespace(submit=lambda *args: Future())
    worker._native_probes, worker._native_proofs = {}, {}
    worker._poll_readiness({'slots':1,'occupied':0}, True)
    assert len(worker._native_probes) == 12
    worker.profile['parallel_hchain_readiness'] = False
    worker._native_probes.clear()
    worker._poll_readiness({'slots':12,'occupied':0}, True)
    assert len(worker._native_probes) == 1


def test_independent_readiness_expands_beyond_startup_with_cpu_and_memory_headroom():
    from trottertracks.rpe_q3_worker import Worker
    from trottertracks.rpe_q3_resources import preparation_readiness_limit
    from concurrent.futures import Future
    worker = object.__new__(Worker)
    worker.profile = {'parallel_hchain_readiness': True, 'task_cpu_count': 1,
                      'slot_policy': {'initial_slots': 12, 'max_slots': 96,
                                      'resource_limits': {'cpu_count': 96}}}
    worker.eligibility_challenges = [dict(job_id=str(i), request={'route':{'kind':'preparation'}})
                                     for i in range(100)]
    worker._native_readiness = SimpleNamespace(submit=lambda *args: Future())
    gib = 1024**3
    offer = dict(slots=1, occupied=16, peak_job_cpu_cores=2,
                 resources=dict(allowed_cpu_count=96,machine_mem_available_bytes=256*gib))
    for headroom,occupied,expected in ((256,16,64),(8,16,4),(256,48,1)):
        worker._native_probes, worker._native_proofs = {}, {}
        offer['resources']['machine_mem_available_bytes']=headroom*gib
        offer['occupied']=occupied
        assert preparation_readiness_limit(worker.profile,offer)==expected
        worker._poll_readiness(offer,True)
        assert len(worker._native_probes)==expected
    worker._native_probes, worker._native_proofs = {}, {}
    offer['occupied']=0
    offer['resources'].update(allowed_cpu_count=24,remaining_group_memory_bytes=16*gib)
    worker._poll_readiness(offer,True)
    assert len(worker._native_probes)==8
    offer['resources'] = {'allowed_cpu_count':96}
    assert preparation_readiness_limit(worker.profile,offer)==12
    offer['resources'].update(machine_mem_available_bytes=256*gib, allocation_bounds_complete=False)
    assert preparation_readiness_limit(worker.profile,offer)==12


def test_independent_q3_probe_is_not_blocked_by_full_preparation_metadata_window():
    from trottertracks.rpe_q3_worker import Worker
    from concurrent.futures import Future
    worker=object.__new__(Worker)
    worker.profile={'parallel_hchain_readiness':True,'task_cpu_count':8,
                    'slot_policy':{'initial_slots':2,'max_slots':96,'resource_limits':{'cpu_count':96}}}
    prep=[dict(job_id='prep'+str(i),request={'route':{'kind':'preparation'}}) for i in range(4)]
    worker.eligibility_challenges=prep
    worker._native_readiness=SimpleNamespace(submit=lambda *args:Future())
    worker._native_probes,worker._native_proofs={},{}
    report={'slots':0,'occupied':96}
    worker._poll_readiness(report,True)
    assert len(worker._native_probes)==1
    q3=[dict(job_id='q3'+str(i),request={'route':{'kind':'hchain_scoped_q3'}}) for i in range(2)]
    worker.eligibility_challenges=prep+q3
    worker._poll_readiness(report,True)
    assert set(worker._native_probes)=={'prep0','q30'}
    worker._poll_readiness(report,True)
    assert len(worker._native_probes)==2
    # With available capacity, the Q3 metadata head need not prevent the
    # other preparation checks from using their usual window.
    worker._native_probes.clear()
    worker._poll_readiness({'slots':3,'occupied':0},True)
    assert set(worker._native_probes)=={'q30','prep0','prep1'}


def test_independent_preparation_window_reads_only_needed_state_rows_and_skips_current_proof():
    from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
    ex=object.__new__(DistributedExecutor)
    ex.distributed={}
    ex.hosts={}
    ex.preparation_pending={str(i): {'request': {'id':str(i)},
        'decision':{'eligible_host_ids':['local']},'reports':{'local':{'id':str(i)}}}
        for i in range(1000)}
    chunks=[]
    ex.store=SimpleNamespace(preparation_states=lambda ids: chunks.append(list(ids)) or
        {job:('PREPARATION:signal','QUEUED') for job in ids})
    ex.preparation_probe_offsets={}
    ex._preparation_probe_targets=lambda:{'local'}
    ex._host_supports_stage=lambda *args:True
    ex._pending_preparation_assignment=lambda record,host:record['request']
    observed=ex._pending_preparation_challenges('local',3,fingerprints={'0':{'id':'0'}})
    assert [r['id'] for r in observed]==['1','2','3']
    assert sum(map(len,chunks))==32
    assert ex._pending_preparation_challenges('local',1)==[{'id':'4'}]

def test_controller_local_preparation_challenges_use_same_resource_window():
    from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
    ex = object.__new__(DistributedExecutor)
    ex.distributed = {'local_worker': {'parallel_hchain_readiness': True,
        'task_cpu_count': 1, 'slot_policy': {'initial_slots': 12, 'max_slots': 96,
                                            'resource_limits': {'cpu_count': 96}}}}
    offer = dict(occupied=16, peak_job_cpu_cores=2,
                 resources=dict(allowed_cpu_count=96,machine_mem_available_bytes=64*1024**3))
    ex.hosts = {'local': {'resource_report': offer}}
    ex.preparation_pending = {str(i): {'request': {'id': str(i)}} for i in range(100)}
    ex.preparation_probe_offsets = {}
    ex.store = SimpleNamespace(preparation_states=lambda pending: {})
    ex._preparation_probe_targets = lambda: {'local'}
    ex._host_supports_stage = lambda *args: True
    ex._pending_preparation_assignment = lambda record, host: record['request']
    assert len(ex._pending_preparation_challenges('local',1))==32
    offer['resources']['machine_mem_available_bytes']=8*1024**3
    assert len(ex._pending_preparation_challenges('local',1))==4
    assert len(ex._pending_preparation_challenges('local',80))==4


def test_terminal_pbs_preparation_reuse_requires_actual_session_end(tmp_path):
    import hashlib
    from rpe_hchain_preparation_reuse import ended_pbs_preparation_part
    root = tmp_path/'run'
    session = root/'allocations'/'token'
    session.mkdir(parents=True)
    plan = root/'PLAN.json'
    central.write(plan, {'packages':[{'id':'part'}]})
    spec = {'token':'token','profile':{'pbs':{'independent_root':str(root/'independent-search'),
        'offline_plan':{'path':str(plan),'sha256':hashlib.sha256(plan.read_bytes()).hexdigest()}}}}
    central.write(session/'SPEC.json', spec)
    central.write(session/'SESSION_START.json', {'job_id':'12.pbs'})
    ref = {'session_directory':str(session),'pbs_job':'12.pbs','package':'part'}
    with pytest.raises(FileNotFoundError):
        ended_pbs_preparation_part(ref)
    central.write(session/'SESSION_END.json', {'reason':'WORKER_ERROR','returncode':1})
    assert ended_pbs_preparation_part(ref) == root/'independent-search/parts/part'


def test_successor_seeds_only_compatible_terminal_slot_measurements(tmp_path):
    from copy import deepcopy
    from rpe_hchain_preparation_reuse import seed_prior_worker_resources
    from trottertracks.rpe_q3_timing import stamp
    from trottertracks.rpe_q3_worker import read
    prior = tmp_path/'old'; run = tmp_path/'new'
    old_work = prior/'worker'; new_work = run/'worker'
    old_work.mkdir(parents=True); new_work.mkdir(parents=True)
    commit = 'a'*40
    signal, compile = (f'preparation:{stage}:HCHAIN_SCOPED:{commit}:1::' for stage in ('signal','compile'))
    q3 = 'q3:count_dp:FULL_PF:fixed::7:26:4'
    settings = dict(plan={'sha256':'fixed'}, provider_source={'commit':commit}, assets={'fixed':'asset'},
                    openblas_coretype='HASWELL', spectral_signals=True)
    profile = dict(host_id='local', work_dir=str(old_work), slot_policy={'separate_task_resources':True},
                   interpreter='/fixed/python', root='/fixed/provider', dp_workers=7,
                   preparation_profiles=[dict(stage=stage,source_commit=commit,provider='HCHAIN_SCOPED',
                     profile=dict(host_id='local', task_cpu_count=1, interpreter='/fixed/python',
                       preparation_adapter_root='/old/transport', preparation_adapter_manifest={'commit':'old','files':{'adapter':'sha'}}))
                       for stage in ('signal','compile')])
    current = deepcopy(profile); current['work_dir'] = str(new_work)
    for rule in current['preparation_profiles']:
        rule['profile']['preparation_adapter_root'] = '/new/transport'
        rule['profile']['preparation_adapter_manifest']['commit'] = 'new'
    # A genuine change to the compile runtime prevents reuse of that stage.
    current['preparation_profiles'][1]['profile']['task_cpu_count'] = 2
    old_state = dict(task_resource_peak_scope='SUCCESSFUL_TERMINAL_ONLY', decision_clock=stamp(),
                     target_slots=48, isolated_resource_class=compile, rate_anchor={'old':True},
                     task_resource_peaks={signal:{'peak_rss_bytes':100,'dp_workers':1,'observed_cpu_cores':1.005},
                       compile:{'peak_rss_bytes':200,'dp_workers':1}, q3:{'peak_rss_bytes':300,'dp_workers':8}})
    central.write(prior/'ROUND.json', {'hchain':settings,'executor':{'distributed':{'local_worker':profile}}})
    central.write(old_work/'SLOT_STATE.json', old_state)
    central.write(prior/'LAUNCH.json', {'invocation_id':'ended'})
    args = (run, settings, {'local_worker':current}, [prior])
    assert seed_prior_worker_resources(*args) == 0  # not yet ended
    central.write(prior/'EXIT.json', {'invocation_id':'ended'})
    assert seed_prior_worker_resources(*args) == 2
    seeded = read(new_work/'SLOT_STATE.json')
    assert set(seeded['task_resource_peaks']) == {signal,q3}
    assert seeded['task_resource_peaks'][signal]['observed_cpu_cores'] == 1.005
    assert not {'target_slots','rate_anchor','isolated_resource_class'} & seeded.keys()
    assert read(old_work/'SLOT_STATE.json') == old_state
    assert seed_prior_worker_resources(*args) == 0
    # A larger current sample is never reduced by the historical sample.
    seeded['task_resource_peaks'][signal]['peak_rss_bytes'] = 500
    central.write(new_work/'SLOT_STATE.json', seeded)
    assert seed_prior_worker_resources(*args) == 0
    assert read(new_work/'SLOT_STATE.json')['task_resource_peaks'][signal]['peak_rss_bytes'] == 500
    assert seed_prior_worker_resources(run,dict(settings,plan={'sha256':'different'}),{'local_worker':current},[prior]) == 0
    # A different node or nonterminal/legacy resource scope is not a local
    # measured peak. Existing same-run state is never replaced.
    (new_work/'SLOT_STATE.json').unlink()
    central.write(old_work/'SLOT_STATE.json', dict(old_state,decision_clock={'clock_id':'other:boot'}))
    assert seed_prior_worker_resources(*args) == 0
    central.write(old_work/'SLOT_STATE.json', dict(old_state,task_resource_peak_scope='RUNNING_OR_UNKNOWN'))
    assert seed_prior_worker_resources(*args) == 0
    central.write(old_work/'SLOT_STATE.json', old_state)
    (run/'distributed').mkdir(); (run/'distributed/QUEUE.sqlite3').touch()
    assert seed_prior_worker_resources(*args) == 0
    # Explicit independent Resume under the normal owner startup may fill
    # the missing classes without making/replacing the existing graph.
    from unittest.mock import patch
    with patch('rpe_hchain_preparation_reuse._recover_inconclusive_resource_classes',
               side_effect=AssertionError('same-RUN resource supplement reopened old Q3 history')):
        assert seed_prior_worker_resources(*args,resume_existing=True)==2
    assert (run/'distributed/QUEUE.sqlite3').read_bytes()==b''


def test_resource_seed_reads_ended_independent_pbs_package(tmp_path):
    from rpe_hchain_preparation_reuse import seed_prior_worker_resources
    from trottertracks.rpe_q3_timing import stamp
    from trottertracks.rpe_q3_worker import read
    root = tmp_path/'namespace'; session=root/'allocations'/'token'
    prior=root/'independent-search/parts/part'; run=tmp_path/'successor'
    (prior/'worker').mkdir(parents=True); session.mkdir(parents=True)
    plan=root/'PLAN.json'; central.write(plan, {'packages':[{'id':'part'}]})
    central.write(session/'SPEC.json', {'token':'token','profile':{'pbs':{'independent_root':str(root/'independent-search'),
        'offline_plan':{'path':str(plan),'sha256':hashlib.sha256(plan.read_bytes()).hexdigest()}}}})
    central.write(session/'SESSION_START.json', {'job_id':'12.pbs'})
    commit='a'*40; kind=f'preparation:signal:HCHAIN_SCOPED:{commit}:1::'
    profile=dict(host_id='local',work_dir=str(prior/'worker'),slot_policy={'separate_task_resources':True},
                 preparation_profiles=[dict(stage='signal',source_commit=commit,provider='HCHAIN_SCOPED',profile={'task_cpu_count':1})])
    settings=dict(plan={'sha256':'fixed'},provider_source={'commit':commit},openblas_coretype='HASWELL',
                  pbs_preparation_predecessors=[{'session_directory':str(session),'pbs_job':'12.pbs','package':'part'}])
    central.write(prior/'ROUND.json', {'hchain':settings,'executor':{'distributed':{'local_worker':profile}}})
    central.write(prior/'worker/SLOT_STATE.json', {'task_resource_peak_scope':'SUCCESSFUL_TERMINAL_ONLY',
        'decision_clock':stamp(),'task_resource_peaks':{kind:{'peak_rss_bytes':123,'dp_workers':1}}})
    current=dict(profile,work_dir=str(run/'worker'))
    assert seed_prior_worker_resources(run,settings,{'local_worker':current}) == 0
    central.write(session/'SESSION_END.json', {'reason':'WORKER_EXIT','returncode':0})
    assert seed_prior_worker_resources(run,settings,{'local_worker':current}) == 1
    assert read(run/'worker/SLOT_STATE.json')['task_resource_peaks'][kind]['peak_rss_bytes'] == 123


def test_keeper_automatically_finds_earlier_ended_independent_sessions(tmp_path):
    from rpe_hchain_preparation_reuse import keeper_resource_predecessors
    from rpe_pbs_pilot import session_pool
    root=tmp_path/'new'; current=root/'allocations'/'current'; current.mkdir(parents=True)
    binding=dict(token='pilot',managed_host='pbs0',managed_origin='reserved-nodes',managed_origin_host='slot')
    central.write(current/'PILOT.json',binding)
    central.write(current/'SESSION_START.json',{'job_id':'12.pbs','epoch':10})
    generation=session_pool(root,binding)/'allocations'/'pilot'
    (generation/'sessions').mkdir(parents=True)
    for name, job, end in (('old','12.pbs',5),('earlier-job','11.pbs',5),('active','12.pbs',None),('later','12.pbs',20)):
        old=tmp_path/name/'allocations'/name; old.mkdir(parents=True)
        plan=old.parents[1]/'PLAN.json'; central.write(plan,{'packages':[{'id':'part'}]})
        central.write(old/'SPEC.json',{'profile':{'pbs':{'offline_plan':{'path':str(plan),'sha256':hashlib.sha256(plan.read_bytes()).hexdigest()}}}})
        central.write(old/'SESSION_START.json',{'job_id':job,'epoch':1})
        if end is not None:
            central.write(old/'SESSION_END.json',{'reason':'WORKER_EXIT','returncode':0,'epoch':end})
        central.write(generation/'sessions'/f'{name}.json',{'directory':str(old)})
    central.write(generation/'sessions/current.json',{'directory':str(current)})
    # An earlier PBS job of the same keeper allocation is also a candidate;
    # node binding is checked by the seeding node-type rule, not the job ID.
    assert keeper_resource_predecessors({'pbs':{'allocation_dir':str(current)}})==[
        {'session_directory':str(tmp_path/'earlier-job/allocations/earlier-job'),'pbs_job':'11.pbs','package':'part'},
        {'session_directory':str(tmp_path/'old/allocations/old'),'pbs_job':'12.pbs','package':'part'}]


def test_molecule_profile_separation_preserves_shared_physical_storage_limit():
    from trottertracks.rpe_run_hosts import isolated_profile
    base={'work_dir':'/worker/spool','artifact_cache_directory':'/worker/artifacts',
          'preparation_metadata_cache_directory':'/worker/metadata','storage_limit':{
              'roots':['/old/spool','/worker/spool','/worker/artifacts','/worker/metadata'],
              'limit_bytes':50*GIB,'sample_path':'/worker/STORAGE.json'}}
    base['preparation_profiles']=[{'profile':dict(base)}]
    first=isolated_profile(base,'H6'); second=isolated_profile(base,'H8')
    assert base['work_dir']=='/worker/spool'
    for key in ('work_dir','artifact_cache_directory','preparation_metadata_cache_directory'):
        assert first[key]!=second[key]
        assert first['preparation_profiles'][0]['profile'][key]==first[key]
    assert first['storage_limit']['roots']==second['storage_limit']['roots']==['/old/spool','/worker/spool','/worker/artifacts','/worker/metadata','/worker/molecules']
    assert first['preparation_profiles'][0]['profile']['storage_limit']==first['storage_limit']
    assert first['storage_limit']['limit_bytes']==second['storage_limit']['limit_bytes']==50*GIB
    assert first['storage_limit']['sample_path']!=second['storage_limit']['sample_path']


def test_saved_approximate_cost_ranks_direct_and_shared_price_dependencies():
    from fractions import Fraction
    worker = SimpleNamespace(group_key=lambda c:c['group'], design_key=lambda d:d['group'])
    a=dict(id='a',group='direct');b=dict(id='b',group='direct');shared=dict(id='probe',group='fit');hold=dict(id='audit',group='fit')
    plan=dict(cases=[dict(id='chosen',rounds=[a,dict(id='round',group='fit')]),dict(id='excluded',rounds=[b])],
              designs=[dict(group='direct',mode='DIRECT',anchors=[a,b]),dict(group='fit',mode='FIT',anchors=[shared],holdout=hold)])
    screen=SimpleNamespace(approximation=SimpleNamespace(estimates={'chosen':{'estimated_total_RZ':{'numerator':7,'denominator':2}},'excluded':{'estimated_total_RZ':1}}),state={'excluded':{'excluded':{}}})
    assert hchain.approximate_price_priorities(plan,worker,screen)=={k:Fraction(7,2) for k in ('a','probe','audit')}
    assert hchain.approximate_price_priorities(plan,worker,None)=={}


def test_compile_order_defers_only_prices_proven_above_the_method_ceiling(tmp_path):
    from fractions import Fraction
    worker = SimpleNamespace(group_key=lambda c:c['id'], design_key=lambda d:d['anchors'][0]['id'],
                             h8_preparation_priority=lambda *args: lambda job: (0, 1))
    def cell(name, m):
        return dict(id=name, m=m, q=30, prefix=10, R_outer=100, method='PR')
    measured, open_, shared, beyond, other = (cell(n, m) for n, m in
        (('measured', 0), ('open', 1), ('shared', 1), ('beyond', 1), ('other', 1)))
    plan = dict(owner='fixed', scope=dict(M=1, price_paths=1),
                cases=[dict(id='costly', method='PR_DF', rounds=[measured, beyond, shared]),
                       dict(id='cheap', method='PR_DF', rounds=[open_, shared]),
                       dict(id='unlimited', method='FULL_PF', rounds=[measured, other])],
                designs=[dict(mode='DIRECT', anchors=[c], holdout=None)
                         for c in (measured, open_, shared, beyond, other)])
    screen = SimpleNamespace(partial_prices={'measured': Fraction(7)}, minimum_shots=(2, 3),
                             state={'excluded': {}})
    ceilings = {'PR_DF': Fraction(10)}
    # costly: 7*2=14 > 10, so only its exclusive leaf moves; shared stays needed by cheap.
    assert hchain.cost_floor_deferred_prices(plan, worker, screen, ceilings) == {'beyond'}
    assert hchain.cost_floor_deferred_prices(plan, worker, screen, {'PR_DF': Fraction(14)}) == set()
    assert hchain.cost_floor_deferred_prices(plan, worker, SimpleNamespace(state={}), ceilings) == set()
    screen.state['excluded']['cheap'] = {}
    assert hchain.cost_floor_deferred_prices(plan, worker, screen, ceilings) == {'beyond', 'shared'}
    screen.state['excluded'].clear()
    descriptors = [(name, 'compile', [[name, 0]]) for name in ('beyond', 'open', 'shared', 'other')]
    before = hchain.preparation_priorities(None, None, plan, tmp_path, worker, screen, descriptors=descriptors)
    after = hchain.preparation_priorities(None, None, plan, tmp_path, worker, screen, descriptors=descriptors,
                                          ceilings=ceilings)
    assert set(before) == set(after)
    assert {job: rank for job, rank in after.items() if job != 'beyond'} == {
        job: rank for job, rank in before.items() if job != 'beyond'}
    assert after['beyond'] == (3, *before['beyond'])
    assert sorted(after, key=after.get)[-1] == 'beyond'
    # Ceilings: lowest adopted PASS cost at the fixed horizon only.
    assert hchain.method_cost_ceilings(plan, {'PR_DF': dict(cost=Fraction(12), M=1)},
        {'PR_DF': {'scaled_shots': {'all_M_best': dict(cost={'numerator': 21, 'denominator': 2}, M=1)}},
         'FULL_PF': {'scaled_shots': {'all_M_best': dict(cost=5, M=2)}},
         'PR_PAULI': {'scaled_shots': {}}}) == {'PR_DF': Fraction(21, 2)}


def test_saved_price_ordering_without_legacy_screen_retains_all_leaves(tmp_path):
    from fractions import Fraction
    from copy import deepcopy
    def cell(name, m):
        return dict(id=name, m=m, q=100, prefix=10, R_outer=100, method='PR')
    observed, missing, cheap, shared = (cell(name, m) for name, m in (
        ('observed', 0), ('missing', 1), ('cheap', 0), ('shared', 1)))
    plan = dict(owner='fixed', scope=dict(M=1, price_paths=2),
                cases=[dict(id='costly', method='PR_DF', rounds=[observed, missing, shared]),
                       dict(id='cheap', method='PR_DF', rounds=[cheap, shared])],
                designs=[dict(mode='DIRECT', anchors=[c], holdout=None)
                         for c in (observed, missing, cheap, shared)])
    provider = SimpleNamespace(path_count=lambda *_:2)
    worker = SimpleNamespace(group_key=lambda c:c['id'], design_key=lambda d:d['anchors'][0]['id'],
                             h8_preparation_priority=lambda *args: lambda job: (0, 1))
    def receipt_counts(p, c, path, index):
        assert p['owner']=='fixed'
        if c['id']=='observed' and index==0:
            return {'X':20,'Y':20}
        if c['id'] in ('cheap','shared') and index==0:
            return {'X':2,'Y':4}
        raise ValueError('wrong owner')
    provider.receipt_counts=receipt_counts
    (tmp_path/'prices').mkdir()
    for name in ('observed-0','observed-1','wrong-0'):
        (tmp_path/'prices'/f'{name}.json').write_text('{}')
    assert hchain.saved_price_ordering(provider,plan,tmp_path,{}) is None
    before=deepcopy(plan)
    screen=hchain.saved_price_ordering(provider,plan,tmp_path,{'saved_price_ordering':True})
    assert screen.minimum_shots==(1,1)
    assert screen.refresh(limit=1)
    while screen.refresh(limit=1):
        pass
    assert screen.partial_prices=={'observed':Fraction(20)}
    assert screen.refresh() is False
    assert screen.partial_prices=={'observed':Fraction(20)}
    assert screen.state=={'excluded':{}}
    descriptors=[(c['id'],'compile',[(c['id'],0)]) for c in (missing,cheap,shared)]
    ranks=hchain.preparation_priorities(None,None,plan,tmp_path,worker,screen,descriptors=descriptors,
                                        ceilings={'PR_DF':Fraction(15)})
    assert set(ranks)=={'missing','cheap','shared'}
    assert ranks['missing'][0]==3 and ranks['shared'][0]!=3
    assert not (tmp_path/'PRICE_PRUNING.json').exists()
    assert plan==before
    assert screen.approximation.estimates=={}  # partial total is not a full cost estimate
    for name in ('cheap-0','shared-0'):
        (tmp_path/'prices'/f'{name}.json').write_text('{}')
    assert screen.refresh() is False
    assert screen.approximation.estimates=={'cheap':{'estimated_total_RZ':Fraction(12)}}
    assert screen.partial_prices['cheap']==3  # half of the two-path mean is a floor


def test_new_local_only_scope_needs_no_pbs_gateway(tmp_path):
    _, options = fixed_scope(tmp_path)
    options['pbs_nodes'] = 0
    options['pbs_offline_search'] = {'mode': 'independent'}
    round_path = tmp_path / 'template.json'
    central.write(round_path, dict(max_new_q3_per_method={'FULL_PF': 0}, executor=dict(
        scheduler='concurrent', distributed=dict(local_worker=dict(host_id='local', slots=1)))))
    _, spec, canonical = scope.resolve(dict(hchain=options, round=str(round_path)),
                                      dict(scope=dict(system='H8'), action='preview'))
    assert canonical['execution_hosts'] == ['local']
    assert spec['executor']['distributed']['execution_hosts'] == ['local']
    assert 'pbs_offline_search' not in spec['hchain']


def test_q3_evaluation_policy_is_fixed_on_the_normal_scope(tmp_path):
    from trottertracks.rpe_q3_evaluation import ADAPTIVE

    _, options = fixed_scope(tmp_path)
    options['pbs_nodes'] = 0
    round_path = tmp_path/'template.json'
    central.write(round_path, dict(max_new_q3_per_method={'FULL_PF': 0}, executor=dict(
        scheduler='concurrent', distributed=dict(local_worker=dict(host_id='local', slots=1)))))
    config = dict(hchain=options, round=str(round_path))
    _, spec, canonical = scope.resolve(config, dict(action='preview',
        scope=dict(system='H8', q3_evaluation_policy=ADAPTIVE)))
    assert canonical['q3_evaluation_policy'] == spec['executor']['q3_evaluation_policy'] == ADAPTIVE
    assert 'q3_evaluation_policy' not in scope.resolve(config, dict(action='preview',
        scope=dict(system='H8')))[1]['executor']


@pytest.mark.parametrize('system', ['H2', 'H4', 'H6', 'H8'])
def test_independent_scope_owns_science_and_uses_common_procedure(tmp_path, system):
    from trottertracks.rpe_q3_evaluation import ADAPTIVE, BOUNDED

    plan, settings = fixed_scope(tmp_path)
    plan['scope'].update(system=system, scaled_shots={'adaptive_bounds': True})
    plan['binding']['system'] = system
    path = Path(settings['plan']['path'])
    central.write(path, plan)
    settings['plan']['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    settings.update(exploratory_cost=False, adaptive_price_calibration=False, matched_pr_price=False,
                    reuse_preparation_leaves=False, compact_intermediate_reports=False)
    template = tmp_path/'round.json'
    central.write(template, dict(max_new_q3_per_method={'FULL_PF': 3}, executor=dict(
        scheduler='concurrent', distributed=transport(pool(tmp_path)))))
    config = scope.new_scoped_pbs_profile(template, settings, {'mode': 'independent'})
    requested = dict(system=system, methods=['FULL_PF'], preparation_budgets={'signal': 2},
                     stop={'max_new_q3_per_method': 5, 'max_steps_per_method': 17})
    request = dict(action='preview', scope=requested, placement={'pbs_reservations': {HOSTS[0]: 'slot'}})
    problem, spec, applied = scope.resolve(config, request)
    assert applied['hchain_scope'] == plan['scope']
    assert applied['pbs_reservations'] == request['placement']['pbs_reservations']
    assert applied['execution_hosts'] == [HOSTS[0]]
    assert spec['max_new_q3_per_method'] == {'FULL_PF': 5}
    assert spec['max_steps_per_method'] == 17
    assert spec['executor']['distributed']['preparation']['budgets'] == {'signal': 2}
    assert spec['executor']['q3_evaluation_policy'] == BOUNDED
    assert problem['search']['scaled_shots']['adaptive_bounds'] is True
    for key in ('exploratory_cost', 'adaptive_price_calibration', 'matched_pr_price',
                'reuse_preparation_leaves', 'compact_intermediate_reports'):
        assert spec['hchain'][key] is True
    assert scope.resolve(config, dict(request, scope=dict(requested,
        exploratory_cost=True, adaptive_shots=True, q3_evaluation_policy=BOUNDED))) == (problem, spec, applied)
    for key, value in dict(q3_evaluation_policy=ADAPTIVE, adaptive_shots=False,
                           adaptive_price_calibration=False, matched_pr_price=False).items():
        with pytest.raises(central.RequestError, match='scope\\.' + key):
            scope.resolve(config, dict(request, scope=dict(requested, **{key: value})))
    with pytest.raises(central.RequestError, match='Conflicts'):
        scope.resolve(config, dict(request, scope=dict(requested, pbs_reservations={HOSTS[0]: 'other'})))
    assert central.load(path) == plan


def test_exploratory_cost_pins_the_q3_first_policy(tmp_path):
    from trottertracks.rpe_q3_evaluation import BOUNDED

    _, options = fixed_scope(tmp_path)
    options['pbs_nodes'] = 0
    path = tmp_path/'template.json'
    central.write(path, dict(max_new_q3_per_method={'FULL_PF': 0}, executor=dict(
        scheduler='concurrent', distributed=dict(local_worker=dict(host_id='local', slots=1)))))
    config = dict(hchain=options, round=str(path))
    request = dict(action='preview', scope=dict(system='H8', exploratory_cost=True))
    problem, spec, canonical = scope.resolve(config, request)
    assert problem['search']['exploratory_cost'] is True
    assert canonical['q3_evaluation_policy'] == spec['executor']['q3_evaluation_policy'] == BOUNDED
    for declaration in (spec['hchain'], canonical):
        assert declaration['exploratory_cost'] is True and declaration['adaptive_price_calibration'] is True
    with pytest.raises(central.RequestError, match='without a legacy price screen'):
        scope.resolve(dict(config, hchain=dict(options, saved_price_screen=True)), request)

    from trottertracks.rpe_hchain_price_lowering import exploratory_plan
    fixed = Path(options['plan']['path'])
    central.write(fixed, exploratory_plan(central.load(fixed)))
    options['plan']['sha256'] = hashlib.sha256(fixed.read_bytes()).hexdigest()
    with pytest.raises(central.RequestError, match='legacy price screen cannot use'):
        scope.resolve(dict(config, hchain=dict(options, saved_price_screen=True)),
                      dict(action='preview', scope=dict(system='H8', exploratory_cost=False)))


def test_historical_h4_pins_the_same_exploratory_price_defaults(tmp_path):
    template = tmp_path/'ROUND.json'
    methods = ['FULL_PF', 'TRUNCATED_PF', 'PR_DF']
    central.write(template, dict(methods=methods, max_new_q3_per_method=dict.fromkeys(methods, 0),
                                 executor=dict(scheduler='concurrent')))
    config = dict(entry='schedule', problem=str(ROOT/'configs/rpe_method_optimizer/h4_df10_problem.json'),
                  round=str(template), code_source='fixture', code_root=str(ROOT), scaled_shots_default=True)
    request = dict(action='preview', scope=dict(system='H4', exploratory_cost=True, methods=methods))
    _, spec, canonical = central.resolve(config, request)
    assert canonical['adaptive_price_calibration'] is True and canonical['matched_pr_price'] is True
    assert spec['candidate_completion']['adaptive_price_calibration'] is True
    assert spec['candidate_completion']['matched_pr_price'] is True
    assert spec['pf_completion']['adaptive_price_calibration'] is True
    with pytest.raises(central.RequestError, match='requires adaptive price calibration'):
        central.resolve(config, dict(request, scope=dict(request['scope'], adaptive_price_calibration=False)))


@pytest.mark.parametrize(('q3_budget', 'signal_state', 'independent'),
                         [('UNLIMITED', 'ready', True), ('UNLIMITED', 'ready', False),
                          (2, 'ready', False), (2, 'missing', False), (2, 'invalid', False)])
def test_exploratory_round_requests_only_relevant_prices_after_q3(tmp_path, monkeypatch,
                                                                 q3_budget, signal_state, independent):
    from trottertracks import rpe_hchain_adaptive_price as calibration
    import rpe_hchain_preparation_reuse as reuse

    plan, options = fixed_scope(tmp_path)
    plan['scope']['h'] = '1/8'
    cells = {case['rounds'][0]['id']: case['rounds'][0] for case in plan['cases']}
    for cell in cells.values():
        cell.update(m=0, actual_step=optimizer.enc(Fraction(1, 8)))
    options.update(exploratory_cost=True, adaptive_price_calibration=True, pbs_nodes=0,
                   batch_sizes=dict(signal=1, compile=1))
    problem = dict(accuracy=dict(epsilon_E_decimal='0.00159360010199040'),
                   search=dict(exploratory_cost=True, scaled_shots={}))
    spec = dict(hchain=options, methods=['FULL_PF'], science_approved=True,
                max_new_q3_per_method={'FULL_PF': q3_budget}, executor=dict(
                    distributed=dict(preparation={'budgets': {'signal': 'UNLIMITED', 'compile': 1}})))
    if independent:
        monkeypatch.setenv('RPE_PBS_INDEPENDENT_PREPARATION', '1')
        spec['executor']['distributed']['finish_small_scaled_points'] = True
    run = tmp_path/'run'
    run.mkdir()
    monkeypatch.setattr(hchain, 'selected_plan', lambda *_: (plan, plan['cases']))
    monkeypatch.setattr(scope, 'provider_root', lambda *_: ROOT)
    monkeypatch.setattr(reuse, 'seed_prior_worker_resources', lambda *_a, **_k: None)
    monkeypatch.setattr(hchain, 'publish_search_view', lambda *_a, **_k: None)
    monkeypatch.setattr(hchain, 'finish_block', lambda *_a, **_k: None)

    def select(p, cases):
        required = {cell['id'] for case in cases for cell in case['rounds']}
        return dict(p, cases=cases, designs=[d for d in p['designs'] if d['anchors'][0]['id'] in required])

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def candidate_inputs(run, plan, case, models):
        cid = case['id']
        assert (run/'prices'/f"{case['rounds'][0]['id']}-0.json").is_file()
        folder = run/'cases'/cid
        config, signal = folder/'CONFIGURATION.json', folder/'SIGNALS.json'
        entry = dict(configuration_id=cid, configuration=str(config), configuration_sha256=sha(config),
                     signal_packet=str(signal), signal_packet_sha256=sha(signal))
        axes = [dict(m=0, axis=axis, kind='DIRECT_COMPILED_RZ', price_evidence={'fixture': True},
                     status='ADMITTED', unit_price_RZ=7) for axis in ('X', 'Y')]
        price = folder/'REGISTERED_PRICES.json'
        central.write(price, dict(compiler=plan['compiler'], signal_packet_sha256=sha(signal),
                                  methods={'Full PF': dict(entry, axes=axes)}))
        return axes, entry, price

    provider = SimpleNamespace(select_cases=select, read=central.load, sha=sha, retain=central.write,
        price_models=lambda *_a, **_k: ({}, {}), path_count=lambda *_: 1, candidate_inputs=candidate_inputs,
        ready_batch=lambda p, *_a, **_k: select(p, [case for case in p['cases']
            if (run/'prices'/f"{case['rounds'][0]['id']}-0.json").is_file()]))
    worker = SimpleNamespace(h8_preparation_priority=lambda *_: lambda __: (0, 1))
    monkeypatch.setattr(hchain, 'load_provider', lambda *_: (provider, worker))
    monkeypatch.setattr(calibration, 'designs', lambda cases, _: [
        dict(mode='DIRECT', anchors=case['rounds'], holdout=None, adaptive_holdouts=[]) for case in cases])

    submitted, science_routes, priced, settled_signals = [], {}, [], set()
    first_ready = Event()

    def register(graph, **_):
        initial = {task['name']: task['request']['preparation']['outputs'][0] for task in graph['tasks']}
        assert len(initial) == 2 and all(name.startswith('signals/') for name in initial.values())
        return initial

    def submit(request, *, budget, **_):
        name, = request['preparation']['outputs']
        assert budget == 1 and HOSTS[0] in science_routes
        submitted.append(name)
        return name

    def receive(executor, job, run):
        if job.startswith('signals/'):
            second = Path(job).stem == HOSTS[1] + '-physical'
            if second and independent:
                assert first_ready.wait(5), 'The first candidate was not published before the second receipt'
            settled_signals.add(job)
            if second and signal_state == 'missing':
                return {'status': 'PREPARATION_BUDGET_OR_PERMISSION_HOLD'}
            real = 1.1 if second and signal_state == 'invalid' else 0.9
            central.write(run/job, dict(owner=plan['owner'], candidate=cells[Path(job).stem],
                                       signal=dict(raw=dict(real=real, imag=0.1))))
        else:
            central.write(run/job, {'fixture': True})
        return {'status': 'PREPARATION_COMPLETE'}

    executor = SimpleNamespace(_user_stop_requested=lambda: False, state=SimpleNamespace(cv=Condition(), failure=None),
        supports_nonblocking_prefetch=independent, log=lambda **_: None,
        artifact_cache=ArtifactCache(run/'cas'), source_manifest=dict(commit='fixture', files={}),
        store=SimpleNamespace(failed_preparation_imports=lambda **_: [], rows_for=lambda _: {}),
        configure_preparation_graph=register, submit_preparation=submit,
        ready_preparations=lambda jobs, **_: sorted(jobs)[:1], finish=lambda: None)
    monkeypatch.setattr(hchain, 'publish_preparation', receive)

    def optimize(root, problem, *, context, ready_source=None, **_):
        outcomes = []
        def evaluate(row, routes):
            cid = row['configuration_id']
            if not row['ready']:
                return
            if q3_budget != 'UNLIMITED':
                assert len(settled_signals) == 2
            rule = next(rule for rule in routes['FULL_PF'] if cid in rule['configuration_ids'])
            assert rule['price_independent'] is True
            science_routes.setdefault(cid, rule)
            assert rule is science_routes[cid]
            if row['prices'] is not None:
                priced.append(cid)
                assert row['prices'] == [7, 7]
            status = optimizer.PASS if cid == HOSTS[0] else optimizer.FAIL
            outcomes.append(dict(configuration_id=cid, M=row['M'], prices=row['prices'],
                                 allocations=[dict(status=status, smallest_grid_k=0)]))
        for row in context['candidates']:
            evaluate(row, executor.routes)
        if ready_source is not None and not first_ready.is_set():
            assert not outcomes
            while ready_source.registrations_pending() or ready_source.has_new('FULL_PF'):
                with executor.state.cv:
                    assert executor.state.cv.wait_for(lambda: ready_source.has_new('FULL_PF')
                        or not ready_source.registrations_pending(), timeout=5)
                with ready_source.lock:
                    added = ready_source.pending.pop('FULL_PF', {})
                    routes = ready_source.routes.copy()
                for row in added.values():
                    evaluate(row, routes)
                if len(outcomes) == 1:
                    assert len(settled_signals) == 1
                    first_ready.set()
        return {'FULL_PF': dict(by_configuration=outcomes, stop_reason='EXPLORATORY_GRID_COMPLETE')}

    def factory(root, run, routes, expected, problem, spec):
        executor.routes, executor.expected = routes, expected
        return executor, optimize

    hchain.run_round(ROOT, run, problem, spec, [], make_executor=factory)
    assert set(science_routes) == (set(HOSTS) if signal_state == 'ready' else {HOSTS[0]})
    assert submitted == [f'prices/{HOSTS[0]}-physical-0.json']
    assert priced == [HOSTS[0]]


def test_new_non_pbs_scope_selects_only_explicit_relay_hosts(tmp_path):
    _, options = fixed_scope(tmp_path)
    options['pbs_nodes'] = 0
    round_path = tmp_path / 'template.json'
    selected = dict(local_worker=dict(host_id='local', slots=1), execution_hosts=['local', 'local0-wsl'],
                    relay={'workers': [{'host_id':'local0-wsl', 'transport':'ssh-wsl'},
                                       {'host_id':'unselected-fixture', 'transport':'ssh'},
                                       {'host_id':'disabled-fixture', 'enabled':False}]})
    def preview(distributed):
        central.write(round_path, dict(max_new_q3_per_method={'FULL_PF':0}, executor=dict(
            scheduler='concurrent', distributed=distributed)))
        return scope.resolve(dict(hchain=options, round=str(round_path)),
                             dict(scope=dict(system='H8'), action='preview'))
    _, spec, canonical = preview(selected)
    assert canonical['execution_hosts'] == ['local', 'local0-wsl']
    assert [w['host_id'] for w in spec['executor']['distributed']['relay']['workers']] == ['local0-wsl']
    _, spec, canonical = preview(dict(selected, execution_hosts=['local0-wsl']))
    assert canonical['execution_hosts'] == ['local0-wsl']
    assert 'local_worker' not in spec['executor']['distributed']
    assert [w['host_id'] for w in spec['executor']['distributed']['relay']['workers']] == ['local0-wsl']
    for invalid in (['local','disabled-fixture'], ['local','absent'], ['local','local']):
        with pytest.raises(central.RequestError, match='Non-PBS H-chain hosts'):
            preview(dict(selected, execution_hosts=invalid))
    _, spec, canonical = preview({k:v for k,v in selected.items() if k != 'execution_hosts'})
    assert canonical['execution_hosts'] == ['local']
    assert 'relay' not in spec['executor']['distributed']


def test_hchain_disposition_applies_shared_queue_policy(tmp_path):
    _, options = fixed_scope(tmp_path)
    round_path = tmp_path/'template.json'
    central.write(round_path, dict(max_new_q3_per_method={'FULL_PF':0}, executor=dict(
        scheduler='concurrent', distributed=transport(pool(tmp_path)))))
    policy = dict(controller_parallel=True, ready_queue_waves=3, controller_queue_first=True,
                  pbs_collection_workers=2, calibration_workers=5, pbs_hold_node=True,
                  pbs_ready_buffer=True,pbs_q3_memory_backfill=True,pbs_standby_waves=2)
    _, spec, _ = scope.resolve(dict(hchain=options, round=str(round_path), release_worker_policy=policy),
                               dict(scope=dict(system='H8'), action='preview'))
    assert spec['search_overrides']['controller_parallel'] is True
    assert spec['executor']['distributed']['ready_queue_waves'] == 3
    assert spec['executor']['distributed']['controller_queue_first'] is True
    assert spec['executor']['distributed']['pbs_hold_node'] is True
    assert spec['executor']['distributed']['pbs_ready_buffer'] is True
    assert spec['executor']['distributed']['pbs_q3_memory_backfill'] is True
    assert spec['executor']['distributed']['pbs_standby_waves']==2
    assert spec['hchain']['worker_policy_disposition']['not_applied'] == ['calibration_workers']


def test_accepted_legacy_summary_reuses_available_cases_and_preserves_charges_without_raw(tmp_path):
    import rpe_hchain_legacy as legacy
    plan,options=fixed_scope(tmp_path)
    root=tmp_path/'summary';root.mkdir()
    files={};cases={};jobs=[]
    for i,case in enumerate(plan['cases']):
        cid=case['id'];pieces={}
        for role in ('configuration','signal_packet','registered_prices'):
            name=f'cases/{cid}/{role}.json';pieces[role]=name;files[name]=hashlib.sha256(b'fixture').hexdigest()
            if i==0:
                path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'fixture')
        cases[cid]=pieces
        folder=f'ancestors/0/jobs/FULL_PF/{cid}';jobs.append(folder)
        files[folder+'/OUTCOME.json']='e'*64
        files[folder+'/REQUEST.json']='f'*64
    # One available preparation leaf and one missing old receipt.
    signal='signals/available.json';path=root/signal;path.parent.mkdir();path.write_bytes(b'fixture')
    files[signal]=hashlib.sha256(b'fixture').hexdigest();files['signals/missing.json']='a'*64
    records=[dict(configuration_id=c['id'],N_X=[1],N_Y=[1],status=optimizer.PASS,
                  MSE_lower=1,MSE_upper=1,source='RECONCILED',job=c['id']) for c in plan['cases']]
    m=dict(schema='RPE_HCHAIN_LEGACY_V1',owner=plan['owner'],plan_sha256=options['plan']['sha256'],
           records=records,holds=[],spent={'FULL_PF':2},cases=cases,jobs=jobs,files=files,source_job='fixture')
    central.write(root/'LEGACY.json',m)
    options['legacy']=dict(directory=str(root),sha256=hashlib.sha256((root/'LEGACY.json').read_bytes()).hexdigest())
    with pytest.raises(OSError):legacy.checked(options,plan,verify_files=True)
    options['legacy']['reuse_accepted_summary']=True
    directory,history=legacy.checked(options,plan,verify_files=True)
    assert history['accepted_summary_continuation'] and len(history['records'])==2
    assert history['summary_unavailable_cases']==[plan['cases'][1]['id']]
    assert list(history['cases'])==[plan['cases'][0]['id']]
    assert legacy.remaining({'FULL_PF':3},history)=={'FULL_PF':1}
    run=tmp_path/'run';run.mkdir();legacy.restore_receipts(run,(directory,history),available_only=True)
    assert (run/signal).read_bytes()==b'fixture' and not (run/'signals/missing.json').exists()
    # A present but changed prepared input cannot be recovered as accepted.
    (root/cases[plan['cases'][0]['id']]['configuration']).write_text('tampered')
    with pytest.raises(ValueError,match='evidence changed'):legacy.checked(options,plan,verify_files=True)


def test_imported_summary_uses_existing_inline_input_and_counts_attempt_once(tmp_path):
    import rpe_hchain_legacy as legacy
    from rpe_hchain_q3 import request_inputs
    cid='prepared';route=prepared(tmp_path,cid);parent=tmp_path/'parent'
    history={'records':[],'holds':[],'spent':{}}
    plan={'binding':route['binding'],'target':route['target_energy']}
    settings={'legacy':{'reuse_accepted_summary':True,'predecessor_run_dirs':[str(parent)]}}
    central.write(parent/'PBS_PARTITION_STATUS.json',{'parts':[{'id':'part','case_ids':[cid]}],
        'packages':[{'id':'package','members':['part']}]})
    central.write(parent/'distributed/pbs/STATE.json',{'allocations':{'token':{'status':'F','harvested':True}}})
    job=parent/'distributed/pbs/offline-history/jobs/PR_DF/job'
    request=dict(request_id='job',method='PR_DF',configuration_id=cid,N_X=[1],N_Y=[1],cost=20,
                 expected={'configuration_id':cid,'M':0},route=route)
    identity=request_inputs(request)[-1]
    central.write(job/'REQUEST.json',request);central.write(job/'PROCESS_RETURN.json',{'returncode':0})
    central.write(job/'OUTCOME.json',dict(request_id='job',route=route['kind'],identity=identity,status=optimizer.PASS,MSE_lower=1,MSE_upper=1))
    central.write(job/'IMPORTED.json',{'part':'package','token':'token'})
    rows={cid:{'method':'PR_DF','M':0,'ready':False}};routes={'PR_DF':[]};expected={}
    records,charges,rejected=legacy.recovered_summary_records(settings,plan,history,rows,routes,expected)
    assert len(records)==1 and charges=={'PR_DF':1} and rejected==0
    assert rows[cid]['ready'] and routes['PR_DF'][0]['configurations']==route['configurations']
    again,charges,rejected=legacy.recovered_summary_records(settings,plan,dict(history,records=records),rows,routes,expected)
    assert again==[] and charges=={} and rejected==0
    # A verified execution is still charged to its case when its bundle
    # cannot be reused. Parent planning and child execution need the same charge.
    central.write(job/'IMPORTED.json',{'part':'package','token':'token','technical_retry_charges':2})
    mismatched = dict(route,configurations={cid:{'different':{'sha256':'changed'}}},
                      configuration_ids=[cid])
    for by_case, key in [(True, cid), (False, 'PR_DF')]:
        result = legacy.recovered_summary_records(settings,plan,history,rows,{'PR_DF':[mismatched]},expected,by_case=by_case)
        assert result == ([], {key:3}, 1)
    # An imported result with a mismatching evaluated identity is not trusted.
    bad=dict(identity,configuration_id='different')
    central.write(job/'OUTCOME.json',dict(request_id='job',route=route['kind'],identity=bad,status=optimizer.PASS,MSE_lower=1,MSE_upper=1))
    assert legacy.recovered_summary_records(settings,plan,history,rows,routes,expected)==([],{},1)


def test_summary_continuation_does_not_take_unsettled_independent_package(tmp_path):
    import rpe_hchain_legacy as legacy
    plan,options=fixed_scope(tmp_path)
    peer=tmp_path/'old';options['legacy']={'reuse_accepted_summary':True,'predecessor_run_dirs':[str(peer)]}
    central.write(peer/'LAUNCH.json',{'invocation_id':'old'});central.write(peer/'EXIT.json',{'invocation_id':'old'})
    partition={'parts':[{'id':'block','case_ids':[plan['cases'][0]['id']]}],
               'packages':[{'id':'package','members':['block']}],
               'coverage':{'package':{'counts':{'FULL_PF':{'ACCEPTED':1,'QUEUED':1}}}}}
    central.write(peer/'PBS_PARTITION_STATUS.json',partition)
    state=peer/'distributed/pbs/STATE.json'
    central.write(state,{'allocations':{'old':{'status':'R','harvested':False}}})
    with pytest.raises(ValueError,match='ownership not settled'):legacy.verify_summary_predecessors(options,plan['cases'])
    legacy.verify_summary_predecessors(options,plan['cases'][1:])
    central.write(state,{'allocations':{'old':{'status':'F','harvested':True}}})
    legacy.verify_summary_predecessors(options,plan['cases'])
    partition['coverage']['package']['counts']['FULL_PF']['UNKNOWN']=1
    central.write(peer/'PBS_PARTITION_STATUS.json',partition)
    with pytest.raises(ValueError,match='unresolved attempts'):legacy.verify_summary_predecessors(options,plan['cases'])


def test_terminal_pbs_hchain_reconciliation_without_relay_is_candidate_local(tmp_path):
    from trottertracks.rpe_q3_store import JobStore
    from trottertracks.rpe_release_registry import fingerprint
    from trottertracks.rpe_search_continuation import reconciled_prior_runs

    _, options = fixed_scope(tmp_path)
    options['case_ids'] = ['pbs-b']
    parent = tmp_path/'search-ended'
    launch = dict(pid=2147483647, invocation_id='actual-launch')
    stop = dict(reason='USER_REQUESTED_STOP')
    central.write(parent/'LAUNCH.json', launch)
    central.write(parent/'NORMAL_DRIVER.json', launch)
    central.write(parent/'STOP_REQUESTED.json', stop)
    central.write(parent/'PBS_PARTITION_PLAN.json', dict(
        packages=[dict(id='package', members=['block'])],
        parts=[dict(id='block', method='FULL_PF', case_ids=['pbs-a', 'pbs-b'])]))
    (parent/'FAST_DRIVER.lock').touch()
    JobStore(parent/'distributed/QUEUE.sqlite3')
    pbs = parent/'distributed/pbs'
    central.write(pbs/'SETTINGS.json', {'remote_root': '/pbs/namespace'})
    central.write(pbs/'STATE.json', {'allocations': {'session': dict(
        observed=dict(job_id='123.prism'), spec=dict(profile=dict(pbs=dict(
            independent_root='/pbs/namespace/independent-search'))))}})
    unresolved = dict(job_id='old', method='FULL_PF', state='RUNNING', attempt_id='attempt',
                      request_sha256='digest', configuration_id='pbs-a')
    inventory = tmp_path/'inventory.json'
    report = dict(scheduler={'123.prism': {'state': 'F'}}, parents={'search-ended': dict(
        namespace='namespace', package='package', counts={'FULL_PF': {'RUNNING': 1, 'ACCEPTED': 1}},
        unresolved=[unresolved])})
    central.write(inventory, report)
    evidence = dict(mode='HCHAIN_TERMINAL_PBS', parent_directory=str(parent),
                    invocation_id=launch['invocation_id'], stop_sha256=fingerprint(stop),
                    inventory=str(inventory), inventory_sha256=hashlib.sha256(inventory.read_bytes()).hexdigest())
    spec = dict(hchain=options, executor=dict(prior_run_dirs=[str(parent)]),
                max_new_q3_per_method={'FULL_PF': 'UNLIMITED'}, reconciled_prior_runs=[evidence])
    assert reconciled_prior_runs(spec) == {parent: [unresolved]}
    options['case_ids'].append('pbs-a')
    with pytest.raises(ValueError, match='unsettled PBS trial'):
        reconciled_prior_runs(spec)
    options['case_ids'].remove('pbs-a')
    report['scheduler']['123.prism']['state'] = 'R'
    central.write(inventory, report)
    with pytest.raises(ValueError, match='inventory changed'):
        reconciled_prior_runs(spec)
    evidence['inventory_sha256'] = hashlib.sha256(inventory.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='terminal evidence'):
        reconciled_prior_runs(spec)


def test_legacy_digest_remains_content_bound_on_file_change(tmp_path):
    import rpe_hchain_legacy as legacy
    path = tmp_path/'legacy.json'
    path.write_bytes(b'first')
    assert legacy.digest(path) == hashlib.sha256(b'first').hexdigest()
    path.write_bytes(b'other')
    assert legacy.digest(path) == hashlib.sha256(b'other').hexdigest()


def test_hchain_ready_source_delivers_only_new_candidate_and_its_route():
    from threading import Condition
    from unittest.mock import Mock
    executor = SimpleNamespace(state=SimpleNamespace(cv=Condition()))
    rows = {'first':{'configuration_id':'first','method':'FULL_PF','ready':True},
            'late':{'configuration_id':'late','method':'FULL_PF','ready':False}}
    source = hchain.HChainReadySource(executor, rows)
    view = Mock()
    trial = Mock()
    view.for_method.return_value = trial
    view.routes = {'FULL_PF':[{'configuration_ids':['first']}]}
    view.expected = {'first':{'binding':'fixed'}}
    trial.route.return_value = {'kind':'fixture','configuration_ids':['late']}
    trial.refresh_execution_hold.return_value = None
    trial.expected_for.return_value = {'binding':'late-fixed'}
    pending, take = source.subscribe('FULL_PF', {}, [], view)
    assert not pending()
    rows['late']['ready'] = True
    source.publish(rows, {'FULL_PF':[trial.route.return_value]}, {'late':trial.expected_for.return_value}, set())
    assert pending()
    added, saved = take()
    assert [row['configuration_id'] for row in added] == ['late']
    assert saved is None
    assert view.expected == {'first':{'binding':'fixed'}, 'late':{'binding':'late-fixed'}}
    assert not pending()
    assert take() == ([],None)


def test_selected_legacy_receipt_closure_skips_only_unselected_large_receipts(tmp_path):
    import rpe_hchain_legacy as legacy
    import hashlib
    plan,options=fixed_scope(tmp_path)
    root=tmp_path/'legacy-closure';root.mkdir()
    selected=dict(plan,cases=plan['cases'][:1],designs=[])
    receipt=next(name for name in legacy.receipt_names(selected) if name.startswith('signals/'))
    path=root/receipt;path.parent.mkdir();path.write_bytes(b'fixture')
    record=dict(schema='RPE_HCHAIN_LEGACY_V1',owner=plan['owner'],plan_sha256=options['plan']['sha256'],
                records=[],holds=[],spent={},cases={},jobs=[],files={receipt:hashlib.sha256(b'fixture').hexdigest(),
                'prices/not-selected.events.json.xz':'d'*64})
    central.write(root/'LEGACY.json',record)
    options['legacy']=dict(directory=str(root),sha256=hashlib.sha256((root/'LEGACY.json').read_bytes()).hexdigest())
    assert legacy.checked(options,plan,verify_files=True,receipt_plan=selected)[1]==record
    with pytest.raises((ValueError,OSError)):
        legacy.checked(options,plan,verify_files=True)
    path.write_bytes(b'changed')
    with pytest.raises(ValueError,match='evidence changed'):
        legacy.checked(options,plan,verify_files=True,receipt_plan=selected)


def test_candidate_local_io_hold_does_not_abort_independent_hchain_ready(tmp_path,monkeypatch):
    cases=[{'id':'bad','method':'FULL_PF'},{'id':'good','method':'FULL_PF'}]
    plan={'cases':cases}
    def select(plan,cases):return dict(plan,cases=list(cases))
    def ready_batch(plan,*args,**kwargs):
        if any(case['id']=='bad' for case in plan['cases']):raise OSError('fixture missing input')
        return plan
    provider=SimpleNamespace(select_cases=select,ready_batch=ready_batch,price_models=lambda *_a,**_kw:({},{}))
    monkeypatch.setattr(hchain,'prepared_case',lambda *_a,**_kw:([{'unit_price_RZ':1}],{'signal_packet':'fixture'},{'fixture':True}))
    rows={case['id']:{'ready':False,'method':case['method'],'M':1} for case in cases}
    routes={'FULL_PF':[]};expected={};spec={'methods':['FULL_PF'],'max_new_q3_per_method':{'FULL_PF':'UNLIMITED'}}
    assert hchain.install_ready(provider,plan,tmp_path,rows,routes,expected,spec,final=False)=={'FULL_PF'}
    assert rows['good']['ready'] and not rows['bad']['ready']
    assert 'missing input' in rows['bad']['preparation_hold']
    # A finite method must not bypass its all-ready gate by narrowing to one case.
    rows={case['id']:{'ready':False,'method':case['method'],'M':1} for case in cases}
    spec['max_new_q3_per_method']['FULL_PF']=2
    assert not hchain.install_ready(provider,plan,tmp_path,rows,{'FULL_PF':[]},{},spec,final=False)
    assert not rows['good']['ready']


def test_selected_legacy_jobs_bind_small_requests_and_skip_other_raw(tmp_path):
    import rpe_hchain_legacy as legacy
    plan,options=fixed_scope(tmp_path)
    assert len(plan['cases']) >= 2
    selected=dict(plan,cases=plan['cases'][:1],designs=[])
    root=tmp_path/'legacy-jobs';root.mkdir()
    files={}
    jobs=[]
    for i,case in enumerate(plan['cases'][:2]):
        folder='jobs/method/job-'+str(i)
        jobs.append(folder)
        path=root/folder/'REQUEST.json'
        path.parent.mkdir(parents=True)
        central.write(path,dict(configuration_id=case['id']))
        files[folder+'/REQUEST.json']=hashlib.sha256(path.read_bytes()).hexdigest()
        path=root/folder/'OUTCOME.json'
        if i==0:
            path.write_bytes(b'fixture')
            files[folder+'/OUTCOME.json']=hashlib.sha256(path.read_bytes()).hexdigest()
        else:
            files[folder+'/OUTCOME.json']='e'*64
    record=dict(schema='RPE_HCHAIN_LEGACY_V1',owner=plan['owner'],plan_sha256=options['plan']['sha256'],
                records=[],holds=[],spent={},cases={},jobs=jobs,files=files)
    central.write(root/'LEGACY.json',record)
    options['legacy']=dict(directory=str(root),sha256=hashlib.sha256((root/'LEGACY.json').read_bytes()).hexdigest())
    assert legacy.checked(options,plan,verify_files=True,receipt_plan=selected)[1]['jobs']==jobs[:1]
    with pytest.raises((ValueError,OSError)):
        legacy.checked(options,plan,verify_files=True)
    (root/jobs[1]/'REQUEST.json').write_text('{}')
    with pytest.raises(ValueError,match='evidence changed'):
        legacy.checked(options,plan,verify_files=True,receipt_plan=selected)


def test_legacy_run_cache_reuses_only_stable_content_bound_identity(tmp_path,monkeypatch):
    import rpe_hchain_legacy as legacy
    plan,options=fixed_scope(tmp_path)
    root=tmp_path/'legacy-cache';root.mkdir()
    path=root/'fixture.json';path.write_bytes(b'fixed')
    record=dict(schema='RPE_HCHAIN_LEGACY_V1',owner=plan['owner'],plan_sha256=options['plan']['sha256'],
                records=[],holds=[],spent={},cases={},jobs=[],
                files={'fixture.json':hashlib.sha256(path.read_bytes()).hexdigest()})
    central.write(root/'LEGACY.json',record)
    options['legacy']=dict(directory=str(root),sha256=hashlib.sha256((root/'LEGACY.json').read_bytes()).hexdigest())
    cache=tmp_path/'LEGACY_HASH_CACHE.json'
    import time
    real=time.time_ns
    monkeypatch.setattr(legacy.time,'time_ns',lambda:real()+2_000_000_000)
    assert legacy.checked(options,plan,verify_files=True,cache_path=cache)[1]==record
    assert cache.is_file()
    legacy._verified_digest.cache_clear()
    with monkeypatch.context() as m:
        m.setattr(legacy,'digest',lambda path:pytest.fail('stable cache should avoid reading'))
        assert legacy.checked(options,plan,verify_files=True,cache_path=cache)[1]==record
    path.write_bytes(b'other')
    with pytest.raises(ValueError,match='evidence changed'):
        legacy.checked(options,plan,verify_files=True,cache_path=cache)


def test_screened_ready_streaming_preserves_default_and_finite_wave_order():
    executor=SimpleNamespace(supports_nonblocking_prefetch=True)
    spec=dict(methods=['FULL_PF'],max_new_q3_per_method={'FULL_PF':'UNLIMITED'})
    assert hchain.stream_ready_in_wave(None,{},spec,executor)
    assert not hchain.stream_ready_in_wave(object(),{},spec,executor)
    settings={'screened_ready_streaming':True}
    assert hchain.stream_ready_in_wave(object(),settings,spec,executor)
    spec['max_new_q3_per_method']['FULL_PF']=2
    assert not hchain.stream_ready_in_wave(object(),settings,spec,executor)


def test_signal_batch_policy_reuses_fixed_h8_and_accepts_explicit_provider_policy():
    assert hchain.signal_batch_policy({'scope':{'system':'H8'}},SimpleNamespace())==(
        {'2nd':1,'4th':2,'4th(m5_best)':6},32)
    provider=SimpleNamespace(SIGNAL_BATCH_POLICY={'phase_keys':{'synthetic-formula':2},'phase_key_limit':8})
    assert hchain.signal_batch_policy({'scope':{'system':'Hsynthetic'}},provider)==({'synthetic-formula':2},8)
    provider.SIGNAL_BATCH_POLICY['phase_key_limit']=1
    with pytest.raises(ValueError,match='Invalid provider'):
        hchain.signal_batch_policy({'scope':{'system':'Hsynthetic'}},provider)


def test_fixed_and_adaptive_signals_share_phase_and_count_limits(tmp_path):
    plan = dict(owner='fixture', scope=dict(system='H6', price_paths=1), designs=[],
                signal_phase_cache_policy=dict(phase_keys={'2nd': 1, '4th': 3}, phase_key_limit=4))
    cells = [dict(id=f'c{index}', method='PR', formula=formula, q=1, prefix=1, R_outer=1)
             for index, formula in enumerate(('4th', '4th', '2nd', '2nd', '2nd'))]
    plan['cases'] = [dict(rounds=cells)]
    provider = SimpleNamespace(h8_preparation_priority=lambda *_: lambda _: 0)
    fixed = list(hchain.batches(plan, tmp_path, provider, {'signal': 2}, {'signal': 5}))
    adaptive = SimpleNamespace(seed=[], aliases={}, waves=[[dict(id='adaptive', rounds=cells)]])
    appended = [batch for _, batch in hchain.adaptive_signal_batches(plan, adaptive, provider, 2)]
    assert fixed == appended
    assert [[cell['id'] for _, cell, _ in batch] for batch in fixed] == [['c0'], ['c1','c2'], ['c3','c4']]


def test_exhausted_inputs_are_operational_terminal_not_scientific_completion(tmp_path):
    from trottertracks.rpe_q3_worker import read
    import run_rpe_hchain_round as hchain
    hchain.finish_block(tmp_path,{'FULL_PF':{'stop_reason':'WAITING_FOR_INPUTS'}},['FULL_PF'],
                        exhausted={'PREPARATION_FAILED':1})
    saved=read(tmp_path/'SEARCH_TERMINATION.json')
    assert saved['reason']=='HCHAIN_INPUTS_EXHAUSTED' and not saved['scientific_scope_complete']


def test_fixed_startup_declaration_checks_profile_and_manifest_without_provider(tmp_path):
    from trottertracks.rpe_hchain_scope import verify_startup_contract
    import pytest
    settings=dict(openblas_coretype='HASWELL',provider_source={'files':{'worker.py':'sha'}},assets={'files':{'input':'sha'}})
    plan={'scope':{'system':'H8'},'verified_saved_preparations':{'p':'sha'},
          'provider_contract':{'openblas_coretype':'HASWELL','startup_source_files':['worker.py'],'startup_asset_files':['input']}}
    profiles={'local':{'preparation_profiles':[{'provider':'HCHAIN_SCOPED','profile':{'openblas_coretype':'HASWELL'}}]}}
    verify_startup_contract(settings,plan,{'preparation_profiles':profiles})
    with pytest.raises(ValueError,match='OpenBLAS'):
        verify_startup_contract(dict(settings,openblas_coretype='NEHALEM'),plan,{'preparation_profiles':profiles})
    with pytest.raises(ValueError,match='file declaration'):
        verify_startup_contract(dict(settings,assets={'files':{}}),plan,{'preparation_profiles':profiles})


def test_late_ready_held_route_can_be_reannounced_without_new_input(monkeypatch):
    from threading import Condition
    from unittest.mock import Mock
    clock=[10.]
    monkeypatch.setattr(hchain.time,'monotonic',lambda:clock[0])
    executor=SimpleNamespace(state=SimpleNamespace(cv=Condition()))
    rows={'late':{'configuration_id':'late','method':'FULL_PF','ready':False}}
    source=hchain.HChainReadySource(executor,rows)
    view=Mock();trial=Mock();view.for_method.return_value=trial
    view.expected={};view.routes={'FULL_PF':[]}
    trial.route.return_value={'kind':'fixture'};trial.refresh_execution_hold.return_value={'hold':True}
    trial.expected_for.return_value={}
    rows['late']['ready']=True
    source.publish(rows,{}, {}, set())
    pending,take=source.subscribe('FULL_PF',{},[],view)
    assert pending() and take()==([],None)
    assert not source.retry_due()
    clock[0]+=1.1;trial.refresh_execution_hold.return_value=None
    assert source.retry_due()
    source.publish(rows,{}, {},set())
    assert [r['configuration_id'] for r in take()[0]]==['late']
    assert not source.retry_due()


def test_fixed_startup_checks_saved_export_at_controller_without_provider(tmp_path):
    from trottertracks.rpe_hchain_scope import verify_startup_contract
    import hashlib,json
    path=tmp_path/'export.json';path.write_text(json.dumps({'p:2':{'hash':'fixture'}}))
    settings={'assets':{'controller_path':str(tmp_path),'files':{'export.json':hashlib.sha256(path.read_bytes()).hexdigest()}}}
    plan={'scope':{'system':'FAKE'},'verified_saved_preparations':{'2':{'saved':'fixture'}},
          'provider_contract':{'saved_preparation_export':{'path':'export.json','key_prefix':'p:','hash_field':'hash'}}}
    verify_startup_contract(settings,plan,{})
    path.write_text('{}')
    with pytest.raises(ValueError,match='export hash differs'):verify_startup_contract(settings,plan,{})


def test_parent_partition_reports_exhausted_child(tmp_path):
    from types import SimpleNamespace
    import run_rpe_hchain_round as hchain
    plan={'parts':[{'id':'a','owner':'pbs'},{'id':'b','owner':'pbs'}]}
    coverage={'a':{'termination':{'reason':'HCHAIN_SCOPE_COMPLETE'}},
              'b':{'termination':{'reason':'HCHAIN_INPUTS_EXHAUSTED','scientific_scope_complete':False}}}
    hchain.finish_parent_partition(tmp_path,SimpleNamespace(independent_coverage=lambda:coverage),plan)
    saved=central.load(tmp_path/'SEARCH_TERMINATION.json')
    assert saved['reason']=='HCHAIN_INPUTS_EXHAUSTED' and saved['scientific_scope_complete'] is False
    assert saved['partitions']['b']=='HCHAIN_INPUTS_EXHAUSTED'


def test_exhaustion_only_excludes_exact_single_host_prelaunch_exit():
    from types import SimpleNamespace
    from copy import deepcopy
    import run_rpe_hchain_round as hchain
    row=dict(job_id='j',attempt_id='attempt',request_sha256='fixed',host_id='local',state='UNKNOWN',
             request={'preparation':{'provider':'HCHAIN_SCOPED'}},
             detail=dict(reason='ValueError: Existing adapter dry-check failed',automatic_retry=False,resource_released=True,
                         prelaunch_rejection=dict(kind='FAILED_DRY_CHECK_BEFORE_EXECUTION',job_id='j',attempt_id='attempt',request_sha256='fixed',returncode=2,signal=None)))
    store=SimpleNamespace(idle_revision=lambda:None,resume_rows=lambda:([row],[]),
        preparation_states=lambda jobs:{'j':('PREPARATION:signal',row['state'])})
    withheld={'j':{'status':'UNKNOWN'}}
    assert hchain.exhausted_preparation_counts(store,withheld,{},set(),['local'])=={'PRELAUNCH_HELD':1}
    assert hchain.exhausted_preparation_counts(store,withheld,{},set(),['local','pbs']) is None
    row['detail']['prelaunch_rejection']['attempt_id']='wrong'
    assert hchain.exhausted_preparation_counts(store,withheld,{},set(),['local']) is None
    assert row['state']=='UNKNOWN'


@pytest.mark.parametrize('method_stop, reason', [
    ('STEP_LIMIT', 'EXPLICIT_STEP_LIMIT'),
    ('Q3_BUDGET_EXHAUSTED', 'Q3_BUDGET_EXHAUSTED'),
    ('SCALED_SHOT_GRID_COMPLETE_WITH_INCONCLUSIVE', 'HCHAIN_SCOPE_COMPLETE'),
])
def test_hchain_terminal_records_distinguish_limited_and_complete(tmp_path, method_stop, reason):
    method = 'FULL_PF'
    results = {method: {'stop_reason': method_stop}}
    hchain.finish_block(tmp_path, results, [method])
    saved = central.load(tmp_path / 'SEARCH_TERMINATION.json')
    assert saved == {
        'reason': reason, 'methods': {method: method_stop},
        'scientific_scope_complete': reason == 'HCHAIN_SCOPE_COMPLETE',
    }


def test_hchain_parent_reads_old_budget_limited_coverage(tmp_path):
    plan = {'parts': [{'id': 'child', 'owner': 'pbs'}]}
    coverage = {'child': {'termination': {
        'reason': 'HCHAIN_SCOPE_COMPLETE', 'methods': {'FULL_PF': 'Q3_BUDGET_EXHAUSTED'},
    }}}
    manager = SimpleNamespace(independent_coverage=lambda: coverage)
    hchain.finish_parent_partition(tmp_path, manager, plan, {'FULL_PF': {'stop_reason': 'WAITING_FOR_INPUTS'}})
    assert not (tmp_path / 'SEARCH_TERMINATION.json').exists()
    hchain.finish_parent_partition(tmp_path, manager, plan)
    saved = central.load(tmp_path / 'SEARCH_TERMINATION.json')
    assert saved['partitions'] == {'child': 'Q3_BUDGET_EXHAUSTED'}
    assert saved['reason'] == 'Q3_BUDGET_EXHAUSTED'
    assert saved['scientific_scope_complete'] is False

    marker = tmp_path / 'SEARCH_TERMINATION.json'
    marker.unlink()
    coverage['child']['termination']['methods']['FULL_PF'] = 'UNKNOWN_RESULT'
    hchain.finish_parent_partition(tmp_path, manager, plan)
    assert not marker.exists()


def test_non_pbs_round_reuses_adopted_h6_price_screen(tmp_path, monkeypatch):
    legacy = tmp_path / 'legacy'
    legacy.mkdir()
    screen = dict(scope_owner='fixed', input_sha256='fixed-screen', excluded=['excluded'],
                  skip_price_cells=['skipped'])
    central.write(legacy / 'PURE_RTE_COST_SCREEN.json', screen)
    full = dict(owner='fixed', scope={'system': 'H6'}, cases=[{'id': 'excluded'}, {'id': 'requested'}],
                designs=[], pure_rte_screen_sha256='fixed-screen')
    provider = SimpleNamespace(select_cases=lambda plan, cases: dict(plan, cases=cases))
    monkeypatch.setattr(hchain, 'selected_plan', lambda *_: (full, full['cases']))
    monkeypatch.setattr(hchain, 'candidate', lambda *_: {})
    monkeypatch.setattr(hchain.scope, 'provider_root', lambda *_: tmp_path)
    monkeypatch.setattr(hchain, 'load_provider', lambda *_: (provider, None))
    monkeypatch.setattr(hchain.legacy_io, 'checked', lambda *_, **__: None)
    run = tmp_path / 'run'
    run.mkdir()
    spec = dict(science_approved=True, methods=['FULL_PF'],
                hchain={'legacy': {'directory': str(legacy)}, 'saved_price_screen': True},
                executor={'distributed': {}})

    class BeforeExecutorCreation(Exception):
        pass

    def make_executor(*_):
        evidence = central.load(run / 'PURE_RTE_COST_SCREEN_INHERITED.json')
        assert evidence['excluded'] == ['excluded']
        assert evidence['skip_price_cells'] == ['skipped']
        raise BeforeExecutorCreation

    with pytest.raises(BeforeExecutorCreation):
        hchain.run_round(ROOT, run, {}, spec, [], make_executor=make_executor)


def test_accepted_prelaunch_redispatch_is_published_by_preparation_watcher(tmp_path):
    from trottertracks.rpe_q3_store import JobStore, digest
    from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
    run = tmp_path / 'run'
    store = JobStore(run / 'QUEUE.sqlite3')
    cache = ArtifactCache(run / 'cas')
    job, method = 'prep-fixture', 'PREPARATION:signal'
    name = 'signals/fixture.json'
    request = dict(request_id=job, route={'kind': 'preparation'},
                   preparation={'provider': 'HCHAIN_SCOPED', 'outputs': [name], 'artificial': True})
    assert store.reserve(method, job, request, 1, True)
    original = store.claim('first', 1)[0]
    proof = {key: original[key] for key in ('job_id', 'attempt_id', 'request_sha256')}
    store.update('first', job, original['attempt_id'], 'UNKNOWN', dict(
        reason='ValueError: Existing adapter dry-check failed', automatic_retry=False, resource_released=True,
        prelaunch_rejection=dict(proof, kind='FAILED_DRY_CHECK_BEFORE_EXECUTION', returncode=2, signal=None),
    ))
    pending, withheld = set(), {job: {'status': 'UNKNOWN'}}
    assert not hchain.rewatch_preparations(store, withheld, pending)

    facts = {'fixture': 'second host'}
    decision = dict(request_sha256=digest(request), eligible_host_ids=['replacement'],
                    host_fingerprints={'replacement': digest(facts)})
    assert store.requeue_prelaunch(job, original['attempt_id'], 'replacement', decision, facts)
    replacement = store.claim('replacement', 1, host_fingerprints={job: facts})[0]
    result_bytes = b'{"fixture":"accepted"}'
    raw = tmp_path / 'signal.json'
    raw.write_bytes(result_bytes)
    sha = cache.put_file(raw)
    store.complete('replacement', job, replacement['attempt_id'], digest(request), {'fixture': 'validated'})
    outcome = run / 'jobs' / method / job / 'OUTCOME.json'
    outcome.parent.mkdir(parents=True)
    central.write(outcome, dict(status='PREPARATION_COMPLETE', artifacts={name: sha}))

    assert hchain.exhausted_preparation_counts(store, withheld, {}, set(), ['local']) is None
    assert hchain.rewatch_preparations(store, withheld, pending)
    assert pending == {job} and not withheld
    executor = SimpleNamespace(store=store, run_dir=run, artifact_cache=cache,
                               state=SimpleNamespace(closed=False, failure=None, tasks={}),
                               _preparation_request=lambda req: req['preparation'],
                               adopt_preparation=store.adopt)
    executor.preparation_result = lambda job, **kw: DistributedExecutor.preparation_result(executor, job, **kw)
    ready = DistributedExecutor.ready_preparations(executor, pending, wait=False, stop_requested=lambda: False)
    for item in ready:
        assert hchain.publish_preparation(executor, item, run)['status'] == 'PREPARATION_COMPLETE'
        pending.remove(item)
    assert not pending and (run / name).read_bytes() == result_bytes
    assert store.row(job)['adopted_epoch'] is not None and store.counts(method) == 1


@pytest.mark.parametrize('reason', ['STORAGE_MEASUREMENT_PENDING', 'STORAGE_USAGE_UNAVAILABLE', None])
def test_storage_pause_keeps_watching_and_publishes_the_same_preparation(tmp_path, reason):
    from trottertracks.rpe_q3_store import JobStore, digest

    ex = object.__new__(DistributedExecutor)
    ex.run_dir = tmp_path
    ex.store = JobStore(tmp_path/'QUEUE.sqlite3')
    ex.artifact_cache = ArtifactCache(tmp_path/'cas')
    ex.state = SimpleNamespace(closed=False, failure=None, tasks={})
    ex.distributed = {'execution_hosts': ['local'], 'preparation_profiles': {'local': {}}}
    ex.pbs_manager = None
    job, method, name = 'prep-storage', 'PREPARATION:signal', 'signals/fixture.json'
    request = dict(request_id=job, route={'kind': 'preparation'}, preparation=dict(
        stage='signal', provider='HCHAIN_SCOPED', outputs=[name], artificial=True))
    ex.preparation_pending = {job: {'request': request, 'decision': {'eligible_host_ids': []}}}
    ex.preparation_holds = {}
    ex.independent_hchain_preparations = {job}
    ex.adopt_preparation = ex.store.adopt
    storage = {'reason': reason}
    ex.hosts = {'local': {'accepting_new_jobs': False, 'resource_report': {'storage': storage}}}
    pending = {job}

    def ready():
        return ex.ready_preparations(pending, wait=False, stop_requested=lambda: False)

    assert not ready() and ex.preparation_result(job) is None
    assert ex.store.row(job) is None
    ex.distributed['host_admission'] = {'hosts': {'local': {'accepting': False}}}
    assert ex.preparation_result(job)['host_reasons'] == {'local': 'HOST_ADMISSION_HOLD'}
    del ex.distributed['host_admission']
    storage['reason'] = 'STORAGE_LIMIT_REACHED'
    assert ready() == [job]
    receipt = ex.preparation_result(job)
    assert receipt['host_reasons'] == {'local': 'STORAGE_LIMIT_REACHED'}
    pending.remove(job)
    withheld = {job: receipt}
    assert not hchain.rewatch_preparations(ex.store, withheld, pending)

    ex.hosts['local']['accepting_new_jobs'] = True
    storage['reason'] = None
    assert ex.store.reserve(method, job, request, 1, True)
    owner = ex.store.claim('local', 1)[0]
    raw = tmp_path/'worker-result'
    raw.write_bytes(b'fixture')
    sha = ex.artifact_cache.put_file(raw)
    ex.store.complete('local', job, owner['attempt_id'], digest(request), {})
    assert hchain.exhausted_preparation_counts(ex.store, withheld, {}, set(), ['local']) is None
    assert hchain.rewatch_preparations(ex.store, withheld, pending)
    assert not withheld and not ready()  # ACCEPTED can precede the result file.
    outcome = tmp_path/'jobs'/method/job/'OUTCOME.json'
    outcome.parent.mkdir(parents=True)
    central.write(outcome, dict(status='PREPARATION_COMPLETE', artifacts={name: sha}))
    assert ready() == [job]
    assert hchain.publish_preparation(ex, job, tmp_path)['status'] == 'PREPARATION_COMPLETE'
    assert (tmp_path/name).read_bytes() == b'fixture'
    assert ex.store.row(job)['attempt_id'] == owner['attempt_id']
    assert [e['event'] for e in ex.store.events()].count('ADOPT') == 1


def relay_resume_fixture(tmp_path, returncode, **distributed_overrides):
    from trottertracks.rpe_q3_store import JobStore

    state = tmp_path / 'state'
    run = state / 'runs/fixture'
    distributed = dict(port=0, relay={'workers': [{'host_id': 'relay-fixture'}]},
                       execution_hosts=['relay-fixture'])
    distributed.update(distributed_overrides)
    if distributed.get('local_worker') and distributed['local_worker']['host_id'] not in distributed['execution_hosts']:
        distributed['execution_hosts'].append(distributed['local_worker']['host_id'])
    host = distributed['execution_hosts'][0]
    spec = dict(hchain={'plan': 'artificial'}, science_approved=True, methods=['FULL_PF'],
                round_id=run.name, max_new_q3_per_method={'FULL_PF': 2},
                executor={'scheduler': 'concurrent', 'distributed': distributed})
    problem = dict(problem={'system': 'ARTIFICIAL_HCHAIN_RECOVERY'}, accuracy={'e': 1},
                   target={'energy_ha': 0}, rpe={'M': 0})
    invocation = 'd' * 32
    launch = dict(pid=2147483647, invocation_id=invocation)
    driver = dict(pid=2147483646, invocation_id=invocation)
    end = dict(returncode=returncode, invocation_id=invocation)
    history = run / 'invocations' / invocation
    authorization = dict(kind='EXPLICIT_USER_START', instruction='artificial',
                         scope_signature='synthetic', authorized_utc=1)
    central.write(state / 'RUNS.json', {run.name: {'run_directory': str(run)}})
    central.write(state / 'CURRENT_TARGET.json', {'run_id': run.name, 'run_directory': str(run)})
    for name, value in {
        'ROUND.requested.json': spec, 'ROUND.json': spec, 'PROBLEM.json': problem,
        'APPLIED_SCOPE.json': dict(entry='method', code_source='fixture', signature='synthetic',
                                  problem_sha256=central.digest(problem), round_requested_sha256=central.digest(spec)),
        'AUTHORIZATION.json': authorization, 'LAUNCH.json': launch, 'NORMAL_DRIVER.json': driver,
        'distributed/ENDPOINT.json': dict(pid=driver['pid'], url='http://127.0.0.1:39077'),
        'distributed/LOCAL_DAEMON.json': dict(pid=2147483644),
    }.items():
        central.write(run / name, value)
    central.write(history / 'LAUNCH.json', launch)
    if returncode is not None:
        central.write(history / 'EXIT.json', end)
        central.write(run / 'EXIT.json', end)
    (run / 'FAST_DRIVER.lock').touch()
    if distributed.get('relay'):
        central.write(run / 'distributed/relay/STATUS.json', dict(pid=2147483645))
        (run / 'distributed/relay/RELAY.lock').touch()
    queue = JobStore(run / 'distributed/QUEUE.sqlite3')
    for name in ('held', 'running'):
        req = dict(request_id=name, route={'kind': 'artificial'}, method='FULL_PF',
                   configuration_id=name, N_X=[2], N_Y=[2], cost=None, origin={})
        assert queue.reserve('FULL_PF', name, req, 2, True)
        owner = queue.claim(host, 1)[0]
        status = 'UNKNOWN' if name == 'held' else 'RUNNING'
        queue.update(host, name, owner['attempt_id'], status, {'automatic_retry': False})
        job = run / 'jobs/FULL_PF' / name
        central.write(job / 'REQUEST.json', req)
        central.write(job / 'LAUNCH.json', {'host_id': owner['host_id'], 'attempt_id': owner['attempt_id']})
    calls = []
    config = dict(state_directory=str(state), code_source='fixture', computation_source='fixture', code_root=str(ROOT))
    gateway = central.Gateway(config, preflight=lambda *_: {'status': 'PASS'},
                              launch=lambda *args: calls.append(args))
    gateway.result = lambda run, status: status
    return SimpleNamespace(gateway=gateway, run=run, history=history, invocation=invocation,
                           queue=queue, calls=calls, distributed=distributed, spec=spec,
                           problem=problem, resume=dict(action='resume', run_id=run.name,
                                                        instruction='Resume artificial fixture'))


@pytest.mark.parametrize('code', [-9, -15, 1, None], ids=['killed', 'terminated', 'exception', 'absent-exit'])
def test_normal_resume_reattaches_relay_hchain_without_checkpoint(tmp_path, code):
    fixture = relay_resume_fixture(tmp_path, code)
    before, events = fixture.queue.rows(), fixture.queue.events()
    assert fixture.gateway.handle(fixture.resume) == 'STARTED'
    assert fixture.calls == [(fixture.run, fixture.problem, fixture.spec)]
    assert fixture.queue.rows() == before and fixture.queue.events() == events
    assert fixture.queue.counts('FULL_PF') == 2
    assert fixture.queue.row('held')['state'] == 'UNKNOWN'
    evidence = central.load(fixture.run / 'stop-history' / ('hchain_relay_interruption-' + fixture.invocation + '.json'))
    assert evidence['returncode'] == code and evidence['reason'] == 'HCHAIN_RELAY_INTERRUPTED_REATTACHED'
    assert [row['attempt_id'] for row in evidence['held_attempts']] == [fixture.queue.row('held')['attempt_id']]
    assert [row['attempt_id'] for row in evidence['reattached_attempts']] == [fixture.queue.row('running')['attempt_id']]
    assert (fixture.history / 'EXIT.json').is_file() == (code is not None)


@pytest.mark.parametrize('marker', ['STOP_REQUESTED.json', 'SEARCH_TERMINATION.json'])
def test_hchain_relay_resume_preserves_stop_markers(tmp_path, marker):
    fixture = relay_resume_fixture(tmp_path, -9)
    path = fixture.run / marker
    central.write(path, {'reason': 'fixed fixture'})
    before = path.read_bytes()
    with pytest.raises(central.RequestError, match='STOP_OR_SEARCH_TERMINATION'):
        fixture.gateway.handle(fixture.resume)
    assert path.read_bytes() == before and not fixture.calls


def test_hchain_relay_resume_checks_lock_pid_archive_and_fixed_request(tmp_path):
    import fcntl
    import os

    fixture = relay_resume_fixture(tmp_path, -15)
    run = fixture.run
    for relative in ('FAST_DRIVER.lock', 'distributed/pbs/MANAGER.lock', 'distributed/relay/RELAY.lock'):
        path = run / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a') as locked:
            fcntl.flock(locked, fcntl.LOCK_EX)
            with pytest.raises(central.RequestError):
                fixture.gateway.handle(fixture.resume)
    central.write(run / 'distributed/LOCAL_DAEMON.json', {'pid': os.getpid()})
    with pytest.raises(central.RequestError):
        fixture.gateway.handle(fixture.resume)
    (run / 'distributed/LOCAL_DAEMON.json').unlink()
    saved = central.load(fixture.history / 'EXIT.json')
    central.write(fixture.history / 'EXIT.json', dict(saved, returncode=-9))
    with pytest.raises(central.RequestError, match='archived receipts differ'):
        fixture.gateway.handle(fixture.resume)
    central.write(fixture.history / 'EXIT.json', saved)
    central.write(run / 'jobs/FULL_PF/running/REQUEST.json', {'changed': True})
    with pytest.raises(central.RequestError, match='saved request differs from the queue'):
        fixture.gateway.handle(fixture.resume)
    assert not fixture.calls


def test_hchain_relay_resume_reads_archive_when_current_exit_was_not_published(tmp_path):
    fixture = relay_resume_fixture(tmp_path, -15)
    (fixture.run / 'EXIT.json').unlink()
    assert fixture.gateway.handle(fixture.resume) == 'STARTED'
    record = central.load(fixture.run / 'stop-history' / ('hchain_relay_interruption-' + fixture.invocation + '.json'))
    assert record['returncode'] == -15
    assert not (fixture.run / 'EXIT.json').exists()


def test_hchain_relay_unattended_resume_retains_existing_one_shot(tmp_path):
    fixture = relay_resume_fixture(tmp_path, -9)
    auth = (fixture.run / 'AUTHORIZATION.json').read_bytes()
    assert fixture.gateway.resume_interrupted(fixture.run, fixture.invocation) == 'STARTED'
    assert (fixture.run / 'AUTHORIZATION.json').read_bytes() == auth
    with pytest.raises(central.RequestError, match='one unattended resume'):
        fixture.gateway.resume_interrupted(fixture.run, fixture.invocation)
    assert len(fixture.calls) == 1



def test_matched_price_work_can_queue_before_selector_finishes(tmp_path, monkeypatch):
    from copy import deepcopy
    from run_rpe_hchain_round import matched_price_wave
    from trottertracks import rpe_hchain_adaptive_price as pricing, rpe_hchain_matched_price as matched

    cell = dict(id='target', m=0, R_outer=4, actual_step='1')
    compile_cell = dict(cell, id='compile')
    audit_cell = dict(cell, id='audit')
    case = dict(id='candidate', rounds=[cell])
    plan = dict(cases=[case])
    axis = dict(kind='MODEL', m=0, axis='X', unit_price_RZ=6)
    rows = {'candidate': dict(M=0, price_axes=[axis], prices=[6])}
    results = {'PR_DF': {'scaled_shots': {'estimated_order': [
        dict(M=0, configuration_id='candidate', leads_horizon=True)]}}}
    monkeypatch.setattr(pricing, 'matched_designs', lambda *a, **k: {('circuit', 4):
                        dict(holdout=audit_cell, matched_R=4)})
    monkeypatch.setattr(matched, 'progress', lambda *a, **k: (
        dict(status='WAITING_FOR_VALIDATION'), [('compile', compile_cell, 0), ('audit', audit_cell, 0)]))
    import run_rpe_hchain_round as round_runner
    monkeypatch.setattr(round_runner, 'batch_definition', lambda _ex, _plan, batch, _settings, budget:
                        dict(request={'stage': batch[0][0]}, budget=budget[batch[0][0]], contract={}))
    executor = SimpleNamespace(_user_stop_requested=lambda: False,
                               submit_preparation=lambda request, **_: request['stage'])
    worker = SimpleNamespace(group_key=lambda _: 'circuit')
    before = deepcopy(rows)
    seen, pending, requests = set(), set(), {}
    assert matched_price_wave(executor, plan, plan, tmp_path, None, worker, {},
                              {'compile': 'UNLIMITED', 'audit': 'UNLIMITED'}, results, rows,
                              seen, pending, requests, {}, prepare_only=True) is False
    assert pending == {'compile', 'audit'}
    assert rows == before


@pytest.mark.parametrize('domain_hold', [False, True], ids=['nonpositive', 'outside-R'])
def test_price_hold_enters_matched_validation(tmp_path, monkeypatch, domain_hold):
    import run_rpe_hchain_round as runner
    from trottertracks import rpe_hchain_adaptive_price as pricing, rpe_hchain_matched_price as matched
    from trottertracks import rpe_hchain_prices as prices

    cell = dict(id='target', m=0, q=64, R_outer=4, actual_step='1')
    audit = dict(cell, id='audit')
    case = dict(id='candidate', rounds=[cell])
    plan = dict(cases=[case], exploratory_price_cases={'candidate'}, matched_pr_all_formulas=True)
    row = dict(M=0, prices=None)
    rows = {'candidate': row}
    estimate = dict(features=['one'], coefficients={'one': dict(numerator=2 if domain_hold else -1, denominator=1)},
                    domain=dict(route=dict(actual_step='1')))
    models = prices.PriceModels({('circuit', axis): dict(estimate=estimate, direct={}) for axis in ('X', 'Y')}, {})
    if domain_hold:
        models.r_bounds['circuit'] = (1, 2)
    nonpositive = {}
    recovery = {}
    monkeypatch.setattr(pricing, 'matched_designs', lambda *a, **k: {('circuit', 4):
                        dict(holdout=audit, matched_R=4)})
    proof = dict(status='VALIDATED', models={axis: dict(features=['one'], coefficients={
        'one': dict(numerator=10, denominator=1)}) for axis in ('X', 'Y')},
        path='matched.json', sha256='checked')
    decisions = iter([(dict(status='WAITING_FOR_VALIDATION'), [('audit', audit, 0)]), (proof, [])])
    monkeypatch.setattr(matched, 'progress', lambda *a, **k: next(decisions))
    monkeypatch.setattr(runner, 'batch_definition', lambda _ex, _plan, batch, _settings, budget:
                        dict(request={'stage': batch[0][0]}, budget=budget[batch[0][0]], contract={}))
    executor = SimpleNamespace(_user_stop_requested=lambda: False,
                               submit_preparation=lambda request, **_: request['stage'])
    provider = SimpleNamespace(group_key=lambda _: 'circuit', features=prices.features, enc=str)
    with pytest.raises(ValueError) as held:
        prices.price_axes(provider, tmp_path, case, models, plan=plan, nonpositive=nonpositive)
    row['preparation_hold'] = str(held.value)
    assert runner.price_hold_kind(held.value) == ('OUTSIDE_CALIBRATED_R' if domain_hold else 'NONPOSITIVE_PRICE')
    seen, pending, requests, cache = set(), set(), {}, {}
    for expected in (False, True, False):
        assert runner.matched_price_wave(executor, plan, plan, tmp_path, provider, provider, {},
            {'audit': 'UNLIMITED'}, {}, rows, seen, pending, requests, cache,
            prepare_only=True, nonpositive=nonpositive, matched_recovery=recovery) is expected
    assert pending == {'audit'} and recovery == {'target': proof}
    axes = prices.price_axes(provider, tmp_path, case, models, plan=plan,
                             nonpositive=nonpositive, matched_recovery=recovery)
    assert [axis['unit_price_RZ'] for axis in axes] == ['10', '10']
    assert all(axis['price_evidence']['sha256'] == 'checked' for axis in axes)


@pytest.mark.parametrize('with_relay', [True, False], ids=['relay', 'native-only'])
def test_hchain_resume_reuses_live_relay_and_worker_on_original_dynamic_port(tmp_path, with_relay):
    import fcntl
    import socket
    import subprocess
    import time
    from hashlib import sha256

    relay_script = tmp_path / 'run_rpe_q3_relay.py'
    relay_script.write_text(
        'import fcntl, sys, time\n'
        'from pathlib import Path\n'
        'directory = Path(sys.argv[2]).parent\n'
        'with (directory / "RELAY.lock").open("a") as lock:\n'
        '    fcntl.flock(lock, fcntl.LOCK_EX)\n'
        '    while not (directory / "STOP").exists():\n'
        '        time.sleep(0.05)\n'
    )
    worker_script = tmp_path / 'run_rpe_q3_worker.py'
    worker_script.write_text('import time\ntime.sleep(30)\n')
    options = {} if with_relay else dict(relay=None, execution_hosts=['fixture-local'])
    fixture = relay_resume_fixture(tmp_path, -9, relay_script=str(relay_script),
                                   worker_script=str(worker_script),
                                   local_worker={'host_id': 'fixture-local', 'slots': 1}, **options)
    run = fixture.run
    relay = run / 'distributed/relay'
    with socket.socket() as previous_listener:
        previous_listener.bind(('127.0.0.1', 0))
        port = previous_listener.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    endpoint = run / 'distributed/ENDPOINT.json'
    central.write(endpoint, dict(central.load(endpoint), url=url))
    relay_config = relay / 'CONFIG.json'
    if with_relay:
        central.write(relay_config, coordinator.controller_relay_configuration(run, fixture.distributed['relay'], port))
    profile = run / 'distributed/LOCAL_WORKER.json'
    coordinator.atomic_json(profile, dict(fixture.distributed['local_worker'], root=str(ROOT),
        work_dir=str(run / 'distributed/server2-worker'),
        central_artifact_cache_directory=str(run / 'distributed/artifacts')))
    command = [sys.executable, '-B', str(relay_script), '--config', str(relay_config), '--run']
    daemon = subprocess.Popen(command) if with_relay else None
    worker = subprocess.Popen([sys.executable, '-B', str(worker_script), '--profile', str(profile),
                               '--controller', url, '--poll-seconds', '.1'])
    executor = None
    try:
        if daemon is not None:
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                with (relay / 'RELAY.lock').open('rb') as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        break
                time.sleep(.01)
            else:
                pytest.fail('artificial relay never took its local lock')
            central.write(relay / 'LAUNCH.json', dict(pid=daemon.pid, command=command))
            central.write(relay / 'STATUS.json', dict(pid=daemon.pid))
        central.write(run / 'distributed/LOCAL_DAEMON.json', dict(pid=worker.pid, profile=str(profile),
            worker_script=str(worker_script), profile_sha256=sha256(profile.read_bytes()).hexdigest()))
        if daemon is not None:
            original_config = relay_config.read_bytes()
            central.write(relay_config, dict(central.load(relay_config), controller={'local_port': port + 1}))
            with pytest.raises(central.RequestError, match='relay configuration differs'):
                fixture.gateway.handle(fixture.resume)
            relay_config.write_bytes(original_config)
        before = fixture.queue.rows()
        assert fixture.gateway.handle(fixture.resume) == 'STARTED'
        executor = DistributedExecutor(ROOT, run, {}, {}, fixture.problem, optimizer_source=cli.head(),
            max_concurrent=2, budgets=fixture.spec['max_new_q3_per_method'],
            distributed=dict(fixture.distributed, hchain_initialize_priority=True))
        assert executor.controller_url == url
        assert executor.local_worker_pid == worker.pid and worker.poll() is None
        if daemon is not None:
            assert central.load(relay / 'LAUNCH.json')['pid'] == daemon.pid and daemon.poll() is None
        assert fixture.queue.rows() == before
    finally:
        if executor is not None:
            with executor.state.cv:
                for task in executor.state.tasks.values():
                    if task.status == 'RUNNING':
                        task.status = 'DONE'
                        task.event.set()
                executor.state.active = 0
                executor.state.cv.notify_all()
            executor.finish()
        for process in (daemon, worker):
            if process is None:
                continue
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=5)


@pytest.mark.parametrize('reason', ['HOST_ELIGIBILITY_HOLD', 'NO_ROUTE_ADAPTER', 'STALE_JOB_NEEDS_REVIEW', 'UNKNOWN_RESULT'])
def test_hchain_method_resume_keeps_candidate_holds_local(tmp_path, reason):
    fixture = relay_resume_fixture(tmp_path, 0)
    fixture.spec['methods'].append('PR_PAULI')
    fixture.spec['max_new_q3_per_method']['PR_PAULI'] = 2
    for name in ('ROUND.requested.json', 'ROUND.json'):
        central.write(fixture.run / name, fixture.spec)
    applied = central.load(fixture.run / 'APPLIED_SCOPE.json')
    central.write(fixture.run / 'APPLIED_SCOPE.json', dict(applied, round_requested_sha256=central.digest(fixture.spec)))
    central.write(fixture.run / 'ROUND_RESULT.json', {'methods': {
        'FULL_PF': {'stop_reason': reason}, 'PR_PAULI': {'stop_reason': 'JOB_IN_PROGRESS'}}})
    before, events = fixture.queue.rows(), fixture.queue.events()
    if reason == 'UNKNOWN_RESULT':
        with pytest.raises(central.RequestError, match='UNKNOWN_RESULT'):
            fixture.gateway.handle(fixture.resume)
        assert not fixture.calls
    else:
        assert fixture.gateway.handle(fixture.resume) == 'STARTED'
        assert fixture.calls == [(fixture.run, fixture.problem, fixture.spec)]
    assert fixture.queue.rows() == before and fixture.queue.events() == events
    assert fixture.queue.counts('FULL_PF') == 2


def test_hchain_method_resume_preserves_terminal_marker(tmp_path):
    fixture = relay_resume_fixture(tmp_path, 0)
    central.write(fixture.run / 'ROUND_RESULT.json', {'methods': {
        'FULL_PF': {'stop_reason': 'HOST_ELIGIBILITY_HOLD'}}})
    marker = fixture.run / 'SEARCH_TERMINATION.json'
    central.write(marker, {'reason': 'HCHAIN_SCOPE_COMPLETE'})
    before = marker.read_bytes()
    assert fixture.gateway.handle(fixture.resume) == 'REUSED_COMPLETED'
    assert marker.read_bytes() == before and not fixture.calls


@pytest.mark.parametrize("independent", [False, True])
def test_successor_rebuilds_accepted_inconclusive_peaks_from_legacy_slot_cache(tmp_path,monkeypatch,independent):
    import json
    from rpe_hchain_preparation_reuse import seed_prior_worker_resources
    from trottertracks.rpe_q3_store import JobStore
    from trottertracks.rpe_q3_timing import stamp
    from trottertracks.rpe_q3_worker import digest, read
    from trottertracks.rpe_q3_resources import measured_resource_class, physical_resource_host
    monkeypatch.setenv('RPE_PBS_INDEPENDENT_PREPARATION','1' if independent else '0')
    prior, run = tmp_path/'old', tmp_path/'new'
    old_work = prior/'worker'
    old_work.mkdir(parents=True)
    settings = dict(plan={'sha256':'fixed'}, provider_source={'commit':'a'*40})
    profile = dict(host_id='local', work_dir=str(old_work), slot_policy={'separate_task_resources':True},
                   interpreter='/fixed/python', root='/fixed/provider', dp_workers=2,
                   q3_measurement_host_id='pbs-0', task_cpu_count=2)
    current = dict(profile,work_dir=str(run/'worker'))
    central.write(prior/'ROUND.json',{'hchain':settings,'executor':{'distributed':{'local_worker':profile}}})
    central.write(prior/'LAUNCH.json',{'invocation_id':'ended'})
    central.write(prior/'EXIT.json',{'invocation_id':'ended'})
    central.write(old_work/'SLOT_STATE.json',dict(task_resource_peak_scope='SUCCESSFUL_TERMINAL_ONLY',
        decision_clock=stamp(),task_resource_peaks={},target_slots=1))
    store = JobStore(prior/'distributed/QUEUE.sqlite3')
    kind = None
    for n in range(13):
        job='job'+str(n)
        request=dict(request_id=job,method='PR_DF',route={'kind':'hchain_scoped_q3','view_commit':'b'*40},
                     N_X=[512]*13,N_Y=[512]*13)
        facts={'fixture':job}
        eligibility=dict(request_sha256=digest(request),eligible_host_ids=['local'],host_fingerprints={'local':digest(facts)})
        assert store.reserve('PR_DF',job,request,20,True,eligibility=eligibility)
        owner,=store.claim('local',1,allowed_jobs=[job],host_fingerprints={job:facts})
        attempt=old_work/job/owner['attempt_id']
        attempt.mkdir(parents=True)
        if n!=12: # the last result is not accepted by the prior controller
            store.complete_hashed('local',job,owner['attempt_id'],digest(request),'fixture',outcome_status='INCONCLUSIVE')
        assignment=dict(job_id=job,attempt_id=owner['attempt_id'],host_id='local',request=request,
                        request_sha256=digest(request),q3_evaluator='RPE_FINITE_SUPPORT_MSE_V1')
        kind=measured_resource_class(request,assignment['q3_evaluator'],profile)
        sample=dict(schema='RPE_Q3_EXECUTION_RESOURCES_V1',key='c'*64,policy_host_id='pbs-0',host_id='local',
            job_id=job,attempt_id=owner['attempt_id'] if n!=11 else 'foreign',
            request_sha256=digest(request),method='PR_DF',route_kind='hchain_scoped_q3',
            dp_workers=2,task_cpu_count=2,wall_seconds=2.,samples=4,peak_rss_bytes=95_141_878+n if n<11 else 900_000_000)
        for name,value in [('ASSIGNMENT.json',assignment),('WORKER_PROFILE.json',profile),
            ('PROCESS_RETURN.json',dict(returncode=0,signal=None,wall_seconds=2.)),
            ('OUTCOME.json',dict(request_id=job,status='INCONCLUSIVE')),('Q3_EXECUTION_RESOURCES.json',sample)]:
            central.write(attempt/name,value)
        # In the independent case, the two largest valid legacy samples
        # have respectively an unknown and a different physical host.
        if n!=10:
            clock=(physical_resource_host() if n!=9 else 'other-node')+':boot'
            timing=[dict(event='WORKER_ASSIGNMENT_DURABLE',job_id=job,attempt_id=owner['attempt_id']),
                    dict(event='ADAPTER_PROCESS_START',mode='execute',clock_id=clock),
                    dict(event='ADAPTER_PROCESS_END',mode='execute',clock_id=clock,returncode=0)]
            (attempt/'TRANSPORT_TIMING.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in timing))
    args=(run,settings,{'local_worker':current},[prior])
    assert seed_prior_worker_resources(*args)==1
    assert read(run/'worker/SLOT_STATE.json')['task_resource_peaks'][kind]=={
        'peak_rss_bytes':95_141_886 if independent else 95_141_888,'dp_workers':2,'observed_cpu_cores':0}
    assert read(old_work/'SLOT_STATE.json')['task_resource_peaks']=={}
    assert seed_prior_worker_resources(*args)==0
    # Changed execution runtime does not inherit the receipt even on the same node.
    other=tmp_path/'different'
    assert seed_prior_worker_resources(other,settings,{'local_worker':dict(current,work_dir=str(other/'worker'),dp_workers=4)},[prior])==0


@pytest.mark.parametrize('summary', [False, True])
def test_partition_legacy_budget_counts_charges_including_prelaunch_and_retries(tmp_path, monkeypatch, summary):
    from rpe_hchain_legacy import selected_history, remaining
    from test_rpe_pbs_file_assignment import prepared
    from trottertracks.rpe_pbs_offline import prepare_plan, restrict_round
    run, _, _ = prepared(tmp_path,monkeypatch)
    spec = central.load(run/'ROUND.requested.json')
    spec['hchain']['legacy'] = {'reuse_accepted_summary':summary}
    history = dict(records=[dict(configuration_id='case-1',technical_retry_charges=2),
                            dict(configuration_id='case-2')],
                   holds=[dict(configuration_id='case-3',technical_attempt_charge=0)],
                   spent={'PR_DF':4})
    monkeypatch.setattr(hchain.legacy_io,'checked',lambda *args: (tmp_path,history))
    if summary:
        monkeypatch.setattr(hchain, 'preflight_context', lambda *args, **kwargs:
            {'legacy': {'q3_charges_by_case': {'case-1': 3, 'case-2': 1, 'case-3': 0}}})
    fixed = prepare_plan(run,spec['hchain']['pbs_offline_search'],round_spec=spec)
    unused = 0
    for part in fixed['parts']:
        child = restrict_round(fixed,[part])
        candidates = {cid:{'method':'PR_DF'} for cid in child['hchain']['case_ids']}
        prior = selected_history(history, candidates)
        charge = {'case-1':3,'case-2':1,'case-3':0,'case-4':0}[part['case_ids'][0]]
        assert prior['spent'].get('PR_DF',0) == charge
        unused += remaining(child['max_new_q3_per_method'], prior)['PR_DF']
    assert unused == spec['max_new_q3_per_method']['PR_DF'] - history['spent']['PR_DF']

def test_asynchronously_restored_preparation_is_rewatched_and_published(tmp_path):
    from trottertracks.rpe_q3_store import JobStore, digest
    from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
    run = tmp_path/'run'
    store = JobStore(run/'QUEUE.sqlite3')
    cache = ArtifactCache(run/'cas')
    job, method, name = 'prep-restored', 'PREPARATION:audit', 'prices/fixture-6.json'
    request = dict(request_id=job, route={'kind':'preparation'},
                   original_contract={'scope_owner':'fixed-owner'},
                   preparation={'provider':'HCHAIN_SCOPED','stage':'audit','artificial':True,
                                'command':['--targets','[["fixture",6]]'],'outputs':[name]})
    assert store.reserve(method, job, request, 1, True)
    store.cancel(method, job, cancellation={'reason':'USER_STOP_REQUESTED'})
    pending, requests, audits, signals, withheld = set(), {}, set(), set(), {}
    assert not hchain.rewatch_owned_preparations(store,'fixed-owner',pending,requests,audits,signals,withheld)
    # The readiness worker restores the original reservation after the
    # selector has built its initial pending set.
    assert store.reserve(method, job, request, 1, True)
    owned, = store.claim('local',1)
    store.update('local',job,owned['attempt_id'],'RUNNING',{'pid':1})
    store.update('local',job,owned['attempt_id'],'COMPLETED_PENDING_TRANSFER',
                 {'outcome_status':'PREPARATION_COMPLETE'})
    store.complete('local',job,owned['attempt_id'],digest(request),{'fixture':'validated'})
    raw=tmp_path/'price.json';raw.write_bytes(b'{"fixture":"accepted"}')
    sha=cache.put_file(raw)
    outcome=run/'jobs'/method/job/'OUTCOME.json';outcome.parent.mkdir(parents=True)
    central.write(outcome,dict(status='PREPARATION_COMPLETE',artifacts={name:sha}))
    assert not hchain.rewatch_owned_preparations(store,'foreign-owner',pending,requests,audits,signals,withheld)
    assert hchain.rewatch_owned_preparations(store,'fixed-owner',pending,requests,audits,signals,withheld)
    assert pending=={job} and requests[job]==request and audits=={('audit','fixture',6)}
    assert not hchain.rewatch_owned_preparations(store,'fixed-owner',pending,requests,audits,signals,withheld)
    executor=SimpleNamespace(store=store,run_dir=run,artifact_cache=cache,
        state=SimpleNamespace(closed=False,failure=None,tasks={}),_preparation_request=lambda req:req['preparation'],
        adopt_preparation=store.adopt)
    executor.preparation_result=lambda job,**kw:DistributedExecutor.preparation_result(executor,job,**kw)
    assert hchain.publish_preparation(executor,job,run)['status']=='PREPARATION_COMPLETE'
    pending.remove(job)
    assert (run/name).read_bytes()==raw.read_bytes() and store.row(job)['adopted_epoch'] is not None
    assert not hchain.rewatch_owned_preparations(store,'fixed-owner',pending,requests,audits,signals,withheld)
    assert [e['event'] for e in store.events()].count('ASSIGN')==1


def test_same_run_legacy_receipt_restore_reuses_unchanged_digest_not_changed_bytes(tmp_path,monkeypatch):
    import hashlib,os,time
    import rpe_hchain_legacy as legacy
    root=tmp_path/'prior';run=tmp_path/'current'
    name='signals/test.json';src=root/name
    src.parent.mkdir(parents=True);src.write_bytes(b'fixed')
    run.mkdir();target=run/name;target.parent.mkdir()
    os.link(src,target)
    old=time.time()-5
    os.utime(src,(old,old))
    # ctime may reflect the hardlink, so simulate passing the existing
    # one-second freshness window without changing file identity.
    actual=time.time_ns
    monkeypatch.setattr(legacy.time,'time_ns',lambda:actual()+10**10)
    history=dict(files={name:hashlib.sha256(b'fixed').hexdigest()})
    cache=run/'receipt-cache.json'
    legacy.restore_receipts(run,(root,history),available_only=True,cache_path=cache)
    digest=legacy.digest;calls=[]
    def measured(path):
        calls.append(path);return digest(path)
    monkeypatch.setattr(legacy,'digest',measured)
    legacy.restore_receipts(run,(root,history),available_only=True,cache_path=cache)
    assert not calls
    src.write_bytes(b'changed')
    with pytest.raises(ValueError,match='receipt differs'):
        legacy.restore_receipts(run,(root,history),available_only=True,cache_path=cache)
    assert calls==[src]


def test_legacy_link_ctime_race_rechecks_exact_bytes(tmp_path,monkeypatch):
    import rpe_hchain_legacy as legacy
    import os,time
    path=tmp_path/'raw';path.write_bytes(b'fixed')
    expected=hashlib.sha256(b'fixed').hexdigest()
    actual=legacy._read_digest
    calls=[]
    def link_once(p, identity):
        calls.append(identity)
        if len(calls)==1:
            time.sleep(.01)
            os.link(p,tmp_path/'new-link')
        return actual(p,identity)
    monkeypatch.setattr(legacy,'_read_digest',link_once)
    assert legacy._checked_legacy_file(path,expected)['sha256']==expected
    assert len(calls)>=2
    assert legacy._checked_legacy_file(path,hashlib.sha256(b'wrong').hexdigest()) is None
    # A true write during the digest, even with restored mtime, cannot pass.
    def change(p,identity):
        if p.read_bytes()==b'fixed':
            p.write_bytes(b'other')
            os.utime(p,ns=(identity[3],identity[3]))
        return actual(p,identity)
    monkeypatch.setattr(legacy,'_read_digest',change)
    assert legacy._checked_legacy_file(path,expected) is None


def test_ended_preparation_telemetry_restores_missing_exact_resource_class(tmp_path):
    import json,sqlite3
    from copy import deepcopy
    from rpe_hchain_preparation_reuse import _recover_completed_preparation_classes
    from trottertracks.rpe_preparation_worker import digest as profile_digest, select_preparation_profile, preparation_profile_core
    from trottertracks.rpe_q3_resources import measured_resource_class
    source='a'*40
    runtime=dict(host_id='local',task_cpu_count=1,interpreter='/fixed/python')
    profile=dict(host_id='local',preparation_profiles=[dict(provider='HCHAIN_SCOPED',stage='compile',
                                                             source_commit=source,profile=runtime)])
    from trottertracks.rpe_preparation_artifacts import ArtifactCache
    from trottertracks.rpe_q3_resources import hchain_price_workload_from_cells
    from trottertracks.rpe_q3_coordinator import digest
    cell=dict(id='cell',method='B0I',formula='fixture',q=4,prefix=0,R_outer=0)
    plan=dict(scope={'system':'fixture'},designs=[{'anchors':[cell]}])
    raw=json.dumps(plan).encode();packet=hashlib.sha256(raw).hexdigest()
    cache=ArtifactCache(tmp_path/'distributed/artifacts')
    cache.path(packet).parent.mkdir(parents=True)
    cache.path(packet).write_bytes(raw)
    request=dict(preparation=dict(stage='compile',provider='HCHAIN_SCOPED',source={'commit':source},
        inputs={'PLAN.json':packet},command=['fixture','--targets',json.dumps([['cell',0]])]))
    workload=hchain_price_workload_from_cells(plan,'compile',source,[cell])
    runtime=preparation_profile_core(select_preparation_profile(profile,request))
    timing=tmp_path/'distributed/transfers/job/attempt/TRANSPORT_TIMING.jsonl'
    timing.parent.mkdir(parents=True)
    def write_timing(path,job,attempt,host):
        path.parent.mkdir(parents=True,exist_ok=True)
        rows=[dict(event='WORKER_ASSIGNMENT_DURABLE',job_id=job,attempt_id=attempt),
              dict(event='ADAPTER_PROCESS_START',mode='execute',clock_id=host+':boot'),
              dict(event='ADAPTER_PROCESS_END',mode='execute',clock_id=host+':boot',returncode=0)]
        path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    write_timing(timing,'job','attempt','node-a')
    sample=dict(job_id='job',attempt_id='attempt',host='local',cpu_count=1,workload=workload,
                peak_rss_bytes=2*1024**3,completed=True,request_sha256=digest(request),
                runtime_profile_sha256=profile_digest(runtime))
    path=tmp_path/'distributed/PREPARATION_RESOURCE_OBSERVATIONS.json'
    central.write(path,[sample])
    queue=path.with_name('QUEUE.sqlite3')
    with sqlite3.connect(queue) as db:
        db.execute('CREATE TABLE jobs(job_id,attempt_id,host_id,request_sha256,eligibility,method,request,state,completion_sha256)')
        db.execute('INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?,?)',('job','attempt','local',digest(request),
            json.dumps({'execution_profiles':{'local':runtime}}),'PREPARATION:compile',
            json.dumps(request),'ACCEPTED','receipt'))
    kind=measured_resource_class(request,runtime=runtime,preparation_detail=True,workload=workload)
    assert _recover_completed_preparation_classes(tmp_path,profile,profile,{},physical_host='node-a')=={
        kind:dict(peak_rss_bytes=sample['peak_rss_bytes'],dp_workers=1,observed_cpu_cores=0)}
    assert not _recover_completed_preparation_classes(tmp_path,profile,profile,{kind:{'peak_rss_bytes':3*1024**3}},physical_host='node-a')
    changed=deepcopy(profile);changed['preparation_profiles'][0]['profile']['task_cpu_count']=2
    assert not _recover_completed_preparation_classes(tmp_path,profile,changed,{},physical_host='node-a')
    for change in (dict(attempt_id='other'),dict(completed=False),dict(runtime_profile_sha256='wrong')):
        central.write(path,[dict(sample,**change)])
        assert not _recover_completed_preparation_classes(tmp_path,profile,profile,{},physical_host='node-a')
    # A prior RUN could have moved between physical machines while retaining
    # its logical "local" host and final SLOT_STATE. Do not inherit those
    # measurements just because the last slot state belongs to node-a.
    central.write(path,[sample])
    assert not _recover_completed_preparation_classes(tmp_path,profile,profile,{},physical_host='node-b')
    # A verified but different bound runtime within the same resource class
    # must not be used, even if the declared old/current base profiles match.
    bad_runtime=dict(runtime,interpreter='/different/python')
    with sqlite3.connect(queue) as db:
        db.execute('INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?,?)',('bad-job','bad-attempt','local',digest(request),
            json.dumps({'execution_profiles':{'local':bad_runtime}}),'PREPARATION:compile',
            json.dumps(request),'ACCEPTED','receipt'))
        db.execute('INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?,?)',('other-job','other-attempt','local',digest(request),
            json.dumps({'execution_profiles':{'local':runtime}}),'PREPARATION:compile',
            json.dumps(request),'ACCEPTED','receipt'))
    write_timing(tmp_path/'distributed/transfers/bad-job/bad-attempt/TRANSPORT_TIMING.jsonl','bad-job','bad-attempt','node-a')
    write_timing(tmp_path/'distributed/transfers/other-job/other-attempt/TRANSPORT_TIMING.jsonl','other-job','other-attempt','node-b')
    bad=dict(sample,job_id='bad-job',attempt_id='bad-attempt',peak_rss_bytes=9*1024**3,
             runtime_profile_sha256=profile_digest(bad_runtime))
    other=dict(sample,job_id='other-job',attempt_id='other-attempt',peak_rss_bytes=8*1024**3)
    central.write(path,[bad,other])
    assert not _recover_completed_preparation_classes(tmp_path,profile,profile,{},physical_host='node-a')
    central.write(path,[bad,other,sample])
    result=_recover_completed_preparation_classes(tmp_path,profile,profile,{},physical_host='node-a')
    assert result[kind]['peak_rss_bytes']==sample['peak_rss_bytes']
    # Transfer diagnostics may have been retained at the published job path.
    published=tmp_path/'jobs/PREPARATION:compile/job/TRANSPORT_TIMING.jsonl'
    published.parent.mkdir(parents=True)
    timing.rename(published)
    assert _recover_completed_preparation_classes(tmp_path,profile,profile,{},physical_host='node-a')==result


def test_missing_saved_commit_is_candidate_local_and_retried(monkeypatch,tmp_path):
    from trottertracks import saved_rpe_cost_catalog as catalog
    import subprocess
    clock=[0]
    calls=[]
    def git(*args,**kwargs):
        calls.append(args)
        if clock[0]<30:
            raise subprocess.CalledProcessError(128,args[0],stderr='missing historical object')
        return 'fixed-commit\n'
    monkeypatch.setattr(catalog.time,'monotonic',lambda:clock[0])
    monkeypatch.setattr(catalog.subprocess,'check_output',git)
    reader=catalog.Reader(tmp_path)
    for _ in range(3):
        with pytest.raises(subprocess.CalledProcessError,match='returned non-zero'):
            reader.commit('missing')
    assert len(calls)==1
    clock[0]=31
    assert reader.commit('missing')=='fixed-commit'
    assert len(calls)==2


def test_same_independent_run_restores_missing_resource_classes_without_changing_queue(tmp_path,monkeypatch):
    import fcntl
    from rpe_hchain_preparation_reuse import seed_prior_worker_resources
    from trottertracks import rpe_q3_resources as resources
    from trottertracks.rpe_q3_worker import read
    import rpe_hchain_preparation_reuse as reuse
    run=tmp_path/'run';work=run/'worker';work.mkdir(parents=True)
    queue=run/'distributed/QUEUE.sqlite3';queue.parent.mkdir();queue.write_bytes(b'fixed fixture ledger')
    lock=work/'WORKER.lock';lock.touch()
    settings={'provider_source':{'commit':'a'*40}}
    profile=dict(host_id='local',work_dir=str(work),slot_policy={'separate_task_resources':True})
    prior=dict(resource_host='node-a',task_resource_peak_scope='SUCCESSFUL_TERMINAL_ONLY',
               task_resource_peaks={'existing':{'peak_rss_bytes':300,'dp_workers':1}},target_slots=5)
    central.write(work/'SLOT_STATE.json',prior)
    monkeypatch.setattr(resources,'physical_resource_host',lambda clock=None:'node-a')
    calls=[]
    def recover(run_path,old,new,known,*,physical_host):
        calls.append((run_path,physical_host))
        if known.get('new',{}).get('peak_rss_bytes',0)>=400:return {}
        return {'new':dict(peak_rss_bytes=400,dp_workers=1,observed_cpu_cores=0)}
    monkeypatch.setattr(reuse,'_recover_completed_preparation_classes',recover)
    args=(run,settings,{'local_worker':profile})
    assert seed_prior_worker_resources(*args)==0 and not calls
    with lock.open('rb') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert seed_prior_worker_resources(*args,resume_existing=True)==0 and not calls
    assert seed_prior_worker_resources(*args,resume_existing=True)==1
    state=read(work/'SLOT_STATE.json')
    assert state['task_resource_peaks']['existing']['peak_rss_bytes']==300
    assert state['task_resource_peaks']['new']['peak_rss_bytes']==400
    assert state['target_slots']==5 and state['resource_host']=='node-a'
    assert queue.read_bytes()==b'fixed fixture ledger'
    assert seed_prior_worker_resources(*args,resume_existing=True)==0
    monkeypatch.setattr(resources,'physical_resource_host',lambda clock=None:'node-b')
    assert seed_prior_worker_resources(*args,resume_existing=True)==1
    state=read(work/'SLOT_STATE.json')
    assert set(state['task_resource_peaks'])=={'new'} and state['resource_host']=='node-b'
    assert 'target_slots' not in state and queue.read_bytes()==b'fixed fixture ledger'


def test_new_independent_run_checks_inconclusive_resources_of_every_compatible_predecessor(tmp_path,monkeypatch):
    import rpe_hchain_preparation_reuse as reuse
    from trottertracks.rpe_q3_resources import physical_resource_host
    from trottertracks.rpe_q3_worker import read
    monkeypatch.setenv('RPE_PBS_INDEPENDENT_PREPARATION','1')
    settings=dict(plan={'sha256':'fixed'},provider_source={'commit':'a'*40})
    run=tmp_path/'new'
    profile=dict(host_id='local',work_dir=str(run/'worker'),slot_policy={'separate_task_resources':True},
                 interpreter='/fixed/python',root='/fixed/provider',dp_workers=2)
    kind='q3:count_dp:FULL_PF:fixed::7:26:4'
    prior=[tmp_path/'first',tmp_path/'second']
    for old in prior:
        previous=dict(profile,work_dir=str(old/'worker'))
        central.write(old/'ROUND.json',{'hchain':settings,'executor':{'distributed':{'local_worker':previous}}})
        central.write(old/'LAUNCH.json',{'invocation_id':'ended'})
        central.write(old/'EXIT.json',{'invocation_id':'ended'})
        central.write(old/'worker/SLOT_STATE.json',dict(resource_host=physical_resource_host(),
            task_resource_peak_scope='SUCCESSFUL_TERMINAL_ONLY',task_resource_peaks={}))
    calls=[]
    def recover(old,work,previous,*,physical_host):
        assert physical_host is not None
        calls.append(old)
        return {kind:dict(peak_rss_bytes=100 if old==prior[0] else 200,dp_workers=2,observed_cpu_cores=0)}
    monkeypatch.setattr(reuse,'_recover_inconclusive_resource_classes',recover)
    assert reuse.seed_prior_worker_resources(run,settings,{'local_worker':profile},prior)==1
    assert calls==prior
    assert read(run/'worker/SLOT_STATE.json')['task_resource_peaks'][kind]['peak_rss_bytes']==200


def test_successor_seeds_same_node_type_peaks_of_another_host_only_as_provisional_bounds(tmp_path,monkeypatch):
    # A recreated reservation lands on another node of the same type (H8).
    from rpe_hchain_preparation_reuse import seed_prior_worker_resources
    from trottertracks import rpe_q3_resources as resources
    from trottertracks.rpe_q3_worker import read
    monkeypatch.setenv('RPE_PBS_INDEPENDENT_PREPARATION','1')
    node=dict(cpu_count=96,affinity_cpu_count=96,mem_total_bytes=377*10**9,cpu_model='Fixture CPU')
    monkeypatch.setattr(resources,'physical_resource_host',lambda clock=None:'node-new')
    monkeypatch.setattr(resources,'current_node_type',lambda:dict(node))
    commit='a'*40
    compile=f'preparation:compile:HCHAIN_SCOPED:{commit}:1::'
    q3='q3:count_dp:FULL_PF:fixed::7:26:4'
    settings=dict(plan={'sha256':'fixed'},provider_source={'commit':commit})
    prior=tmp_path/'old'; run=tmp_path/'new'
    profile=dict(host_id='local',work_dir=str(prior/'worker'),slot_policy={'separate_task_resources':True},
                 interpreter='/fixed/python',dp_workers=7,
                 preparation_profiles=[dict(stage='compile',source_commit=commit,provider='HCHAIN_SCOPED',
                     profile=dict(host_id='local',task_cpu_count=1,interpreter='/fixed/python'))])
    current=dict(profile,work_dir=str(run/'worker'))
    central.write(prior/'ROUND.json',{'hchain':settings,'executor':{'distributed':{'local_worker':profile}}})
    central.write(prior/'LAUNCH.json',{'invocation_id':'ended'})
    central.write(prior/'EXIT.json',{'invocation_id':'ended'})
    state=dict(task_resource_peak_scope='SUCCESSFUL_TERMINAL_ONLY',resource_host='node-old',resource_node_type=node,
               task_resource_peaks={compile:dict(peak_rss_bytes=200,dp_workers=1),q3:dict(peak_rss_bytes=300,dp_workers=8)})
    central.write(prior/'worker/SLOT_STATE.json',state)
    args=(run,settings,{'local_worker':current},[prior])
    assert seed_prior_worker_resources(*args)==2
    seeded=read(run/'worker/SLOT_STATE.json')
    assert seeded['task_resource_peaks']=={}
    assert seeded['inherited_resource_peaks']=={
        compile:dict(peak_rss_bytes=200,dp_workers=1,observed_cpu_cores=0),
        q3:dict(peak_rss_bytes=300,dp_workers=8,observed_cpu_cores=0)}
    assert seeded['resource_host']=='node-new' and seeded['resource_node_type']==node
    # The new worker's first offer packs the compile class at once instead
    # of an isolated first measurement (100 MB at 1.5 x 1.25 x 200 B each).
    policy=dict(mode='auto',initial_slots=1,separate_task_resources=True,pack_measured_task_classes=True)
    snapshot=dict(allowed_cpu_count=96,allowed_memory_bytes=10**8,remaining_group_memory_bytes=10**8,
                  machine_mem_available_bytes=10**8,machine_cpu_count=96,machine_affinity_cpu_count=96,
                  machine_mem_total_bytes=node['mem_total_bytes'],machine_cpu_model=node['cpu_model'])
    feedback=dict(ready_task_classes=[compile],ready_task_class_order=[compile]*60,mixed_task_class_quotas=True)
    _,offer=resources.decide_slots(dict(current,slot_policy=policy),seeded,snapshot,[],feedback,now=1)
    assert offer['stage']!='ISOLATED_RESOURCE_CLASS_TRIAL' and offer['admitted_task_class_slots']=={compile:60}
    _,offer=resources.decide_slots(dict(current,slot_policy=policy),{},snapshot,[],feedback,now=1)
    assert offer['stage']=='ISOLATED_RESOURCE_CLASS_TRIAL' and offer['slots']==1
    # This host's own measurement is never replaced by a provisional bound.
    central.write(run/'worker/SLOT_STATE.json',dict(task_resource_peak_scope='SUCCESSFUL_TERMINAL_ONLY',
        resource_host='node-new',resource_node_type=node,task_resource_peaks={compile:dict(peak_rss_bytes=150,dp_workers=1)}))
    assert seed_prior_worker_resources(*args)==1
    seeded=read(run/'worker/SLOT_STATE.json')
    assert seeded['task_resource_peaks']=={compile:dict(peak_rss_bytes=150,dp_workers=1)}
    assert set(seeded['inherited_resource_peaks'])=={q3}
    # Another hardware type, or an unrecorded one, supplies nothing.
    for other in (dict(state,resource_node_type=dict(node,cpu_model='Other CPU')),
                  {k:v for k,v in state.items() if k!='resource_node_type'}):
        (run/'worker/SLOT_STATE.json').unlink(missing_ok=True)
        central.write(prior/'worker/SLOT_STATE.json',other)
        assert seed_prior_worker_resources(*args)==0
        assert not (run/'worker/SLOT_STATE.json').exists()


@pytest.mark.parametrize('shadow_fault',[None,'initialize','register'])
def test_receipt_pruning_reconciles_before_price_plan_and_reopens_candidate(tmp_path, monkeypatch, shadow_fault):
    """Exercise an actual runner wave transition using only artificial metadata."""
    import rpe_hchain_preparation_reuse as reuse
    from trottertracks import rpe_hchain_adaptive_price as adaptive_price
    from copy import deepcopy
    plan, options = fixed_scope(tmp_path)
    a,b=HOSTS
    c='third'
    third=deepcopy(plan['cases'][1]);third['id']=c;third['rounds'][0]['id']='third-physical'
    plan['cases'].append(third)
    for case in plan['cases']:case['rounds'][0]['m']=0
    options.update(adaptive_price_calibration=True,pbs_nodes=0)
    problem=dict(accuracy=dict(epsilon_E_decimal='0.00159360010199040'))
    spec=dict(hchain=options,methods=['FULL_PF'],science_approved=True,
        max_new_q3_per_method={'FULL_PF':'UNLIMITED'},
        executor=dict(distributed=dict(preparation={'budgets':{'signal':'UNLIMITED','compile':'UNLIMITED','audit':'UNLIMITED'}},
            saved_price_ordering=True,fixed_pf_receipt_pruning=True)))
    run=tmp_path/'run';run.mkdir()
    if shadow_fault:
        from trottertracks import rpe_hchain_price_wave as price_wave
        plan['price_policy'] = dict(revision_mode='SHADOW')
        plan['phase2_policy'] = dict(mode='SHADOW')
        def fail(*_a, **_k):
            raise ValueError('fixture SHADOW receipt error')
        if shadow_fault == 'initialize':
            monkeypatch.setattr(price_wave.RevisionWave,'__init__',fail)
        else:
            monkeypatch.setattr(price_wave.RevisionWave,'register',fail)
    monkeypatch.setattr(hchain,'selected_plan',lambda *_:(plan,plan['cases']))
    monkeypatch.setattr(scope,'provider_root',lambda *_:ROOT)
    provider=SimpleNamespace(select_cases=lambda p,cs:dict(p,cases=list(cs)))
    worker=SimpleNamespace(group_key=lambda d:d['id'],design_key=lambda d:d['anchors'][0]['id'])
    monkeypatch.setattr(hchain,'load_provider',lambda *_:(provider,worker))
    monkeypatch.setattr(reuse,'seed_prior_worker_resources',lambda *_a,**_k:None)
    monkeypatch.setattr(adaptive_price,'designs',lambda cs,*_: [
        dict(mode='DIRECT',anchors=case['rounds'],holdout=None) for case in cs])
    progress_calls=[]
    def progress(provider,p,run,**kw):
        progress_calls.append(set(case['id'] for case in p['cases']))
        return p
    monkeypatch.setattr(adaptive_price,'progress',progress)
    monkeypatch.setattr(hchain,'adaptive_price_audits',lambda *_a,**_k:None)
    ordering=SimpleNamespace(partial_prices={a+'-physical':Fraction(101)},observed_paths={},
                             approximation=SimpleNamespace(estimates={}),refresh=lambda:False)
    monkeypatch.setattr(hchain,'saved_price_ordering',lambda *_:ordering)
    req={'preparation':dict(stage='compile',outputs=[f'prices/{a}-physical-0.json'])}
    graph={'tasks':[dict(name='fixed-leaf',request=req,budget='UNLIMITED',approved=True,contract='fixed')]}
    monkeypatch.setattr(hchain,'task_graph',lambda *_:graph)
    monkeypatch.setattr(hchain,'preparation_priority_descriptors',lambda *_: [('leaf','compile',[(a+'-physical',0)])])
    monkeypatch.setattr(hchain,'preparation_priorities',lambda *_a,**_k:{'leaf':(1,)})
    monkeypatch.setattr(hchain,'publish_search_view',lambda *_a,**_k:None)
    monkeypatch.setattr(hchain,'finish_block',lambda *_a,**_k:None)
    reopened=[];discarded=[]
    executor=SimpleNamespace(_user_stop_requested=lambda:False,state=SimpleNamespace(cv=Condition(),failure=None),
        store=SimpleNamespace(row=lambda *_:None,failed_preparation_imports=lambda **_:[],rows_for=lambda *_:{},
                              registered_q3_configurations=lambda _:set()),
        configure_preparation_graph=lambda *_a,**_k:{'fixed-leaf':'leaf'},
        discard_pending_preparation=lambda job:discarded.append(job),
        submit_preparation=lambda *_a,**_k:reopened.append('leaf') or 'leaf',
        ready_preparations=lambda jobs,**kw:sorted(jobs) if reopened else [],
        log=lambda **_:None,finish=lambda:None)
    monkeypatch.setattr(hchain,'publish_preparation',lambda *_a,**_k:{'status':'PREPARATION_COMPLETE'})
    calls=[]
    def install(provider,p,run,rows,*args,excluded,**kw):
        target=next((cid for cid in (b,c,a) if not rows[cid]['ready'] and cid not in excluded),None)
        if target is None: return set()
        assert target in {case['id'] for case in p['cases']}, 'restored candidate must be in current price plan'
        rows[target].update(ready=True,prices=[1,1],needs=[])
        return {'FULL_PF'}
    monkeypatch.setattr(hchain,'install_ready',install)
    def optimize(root,problem,*,context,**kw):
        calls.append(set(row['configuration_id'] for row in context['candidates']))
        # The initially selected PASS cost is invalidated/replaced at the
        # next wave. It is not a real MSE or cost evaluation.
        cost=100 if len(calls)==1 else 200
        return {'FULL_PF':dict(stop_reason='SCALED_SHOT_GRID_COMPLETE',
             scaled_shots=dict(all_M_best=dict(M=0,cost=cost,MSE_lower=0,MSE_upper=0)))}
    hchain.run_round(ROOT,run,problem,spec,[],make_executor=lambda *_:(executor,optimize))
    assert calls==[{a,b,c},{b,c},{a,b,c}]
    assert progress_calls[0]=={a,b,c}
    assert progress_calls[1]=={c}  # the cost proof has already removed a
    assert progress_calls[2]=={a}  # the restored case is admitted before READY installation
    assert discarded==['leaf'] and reopened==['leaf']
    if shadow_fault:
        failure=central.load(run/'SHADOW_DISABLED.json')
        assert failure['stage']=={'initialize':'initialize','register':'update_determination'}[shadow_fault]
        assert not (run/'STOP_REQUESTED.json').exists()


def test_incremental_hchain_graph_matches_rebuild_and_rebinds_calibration(tmp_path):
    def cell(cid, group, q):
        return dict(id=cid, group=group, q=q, prefix=1, R_outer=2)
    a, b, c = cell('a', 'fit', 1), cell('b', 'fit', 8), cell('c', 'direct', 2)
    cases = [dict(id='early', M=0, rounds=[a]), dict(id='late', M=1, rounds=[a,b]),
             dict(id='other', M=1, rounds=[b,c])]
    designs = [dict(group='fit', mode='AFFINE_QR', anchors=[a], holdout={'id':'probe'}),
               dict(group='direct', mode='DIRECT', anchors=[c], holdout=None)]
    plan = dict(owner='fixture', cases=cases, designs=designs, scope=dict(M=1),
                exploration_priority={'early': 0, 'late': 1, 'other': 1})
    worker = SimpleNamespace(group_key=lambda c:c['group'], design_key=lambda d:d['group'])
    ex = SimpleNamespace(distributed=dict(common_preparation_priority=True, finish_small_scaled_points=True))
    desc = [('one','signal',[('a',0),('b',0)]), ('two','signal',[('c',0)])]
    graph = hchain.PreparationGraph(plan, desc)
    folder = tmp_path/'signals'
    folder.mkdir()
    for signals in (set(), {'c'}, {'b','c'}, {'a','b','c'}, {'a'}, set()):
        for key in 'abc':
            path = folder/f'{key}.json'
            if key in signals:
                path.touch()
            else:
                path.unlink(missing_ok=True)
        expected = hchain.preparation_priorities({}, ex, plan, tmp_path, worker, descriptors=desc, q3_first=True)
        assert graph.refresh(signals) == expected
        assert graph.refresh(signals) == expected
    graph.bind_prices(plan, worker, {'early':(-12,0), 'late':(-11,1)})
    assert graph.price_leaves == {'a':(-12,0), 'probe':(-12,0)}
    assert graph.price_horizons == {key:v for key,v in hchain.preparation_horizons(plan,worker).items()
                                    if key[0]=='price'}
    designs[0]['holdout'] = {'id':'next'}
    graph.bind_prices(plan, worker, {'other':(-10,1)})
    assert graph.price_leaves == dict(a=(-10,1), next=(-10,1), c=(-10,1))
    requests = {job: dict(preparation=dict(stage=stage, outputs=outputs)) for job, stage, outputs in [
        ('one','signal',['signals/a.json','signals/b.json']), ('new','signal',['signals/a.json']),
        ('two','signal',['signals/c.json']), ('next','audit',['prices/next-0.json'])]}
    graph.sync_jobs({'one','two','next'}, requests)
    assert graph.jobs_for([cases[0]], plan, worker) == {'one','next'}
    graph.sync_jobs({'new','two','next'}, requests)
    assert graph.jobs_for([cases[0]], plan, worker) == {'new','next'}


def test_point_delivery_leaves_receipt_overflow_in_producer(monkeypatch):
    method = 'FULL_PF'
    source = hchain.HChainReadySource(SimpleNamespace(state=SimpleNamespace(cv=Condition())), {})
    monkeypatch.setattr(hchain, 'install_ready_candidates', lambda _,m,rows,*args:(rows,[]))
    pending, take = source.subscribe_by_point(method, object(), order=lambda row:row['point'], limit=512,
                                              history_sizes=lambda ids:dict.fromkeys(ids, 70))
    def publish(cid, point):
        source.publish({cid:dict(configuration_id=cid,method=method,ready=True,point=point)}, {}, {}, set())
    for cid in 'abcd':
        publish(cid,(1,1))
    for expected in ('a','b'):
        assert [r['configuration_id'] for r in take(None)[0]] == [expected]
    assert set(source.pending[method]) == {'c','d'}
    publish('low',(0,0))
    assert [take(None)[0][0]['configuration_id'] for _ in range(3)] == ['low','c','d']
    assert not pending()


def test_front_price_hold_is_serviced_before_unrelated_registration(tmp_path, monkeypatch):
    cases = [dict(id=cid,method='PR_DF') for cid in ['later','front']]
    rows = {c['id']:dict(ready=True, prices=None, M=1) for c in cases}
    plan = dict(cases=cases, exploratory_price_cases=set(rows))
    provider = SimpleNamespace(select_cases=lambda p,cases: dict(p,cases=cases),
                               ready_batch=lambda p,*a,**k:p, price_models=lambda *a,**k:({},{}))
    spec = dict(methods=['PR_DF'], max_new_q3_per_method={'PR_DF':'UNLIMITED'})
    events=[]
    def check(provider,run,bound,case,*a,**k):
        events.append(case['id'])
        raise ValueError('Nonpositive H-chain price prediction at 0/X')
    monkeypatch.setattr(hchain,'install_signal_ready',lambda *a,**k:set())
    monkeypatch.setattr(hchain,'prepared_case',check)
    result = hchain.install_ready(provider,plan,tmp_path,rows,{}, {},spec,final=False,
        price_points={'front':(-12,1),'later':(-10,1)}, on_front_hold=lambda cid:events.append(('hold',cid)))
    assert events == ['front',('hold','front'),'later']
    assert not result and all(r.get('preparation_hold') and r['prices'] is None for r in rows.values())
