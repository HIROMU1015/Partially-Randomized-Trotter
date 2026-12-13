"""Artificial workers only; do not import/execute any H4 scientific Q3 leaf."""
from copy import deepcopy
from fractions import Fraction
import pytest
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import ast
import hashlib
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from trottertracks import rpe_method_optimizer as O
from trottertracks import rpe_optimizer_concurrent as C
from trottertracks import rpe_q3_coordinator as Q
from trottertracks import rpe_scaled_shots as S

METHODS=['FULL_PF','TRUNCATED_PF','PR_PAULI','PR_DF']


def test_selection_route_index_keeps_route_precedence_and_tracks_new_lists():
    view = C.ConcurrentExecutor.__new__(C.ConcurrentExecutor)
    view.method = 'FULL_PF'
    view.pf_template_reader = None
    first = dict(kind='hchain_scoped_q3', configuration_ids=['first'])
    later = dict(kind='hchain_scoped_q3', configuration_ids=['later'])
    view.routes = {view.method: [first]}
    lookup = view.selection_routes()
    assert lookup('later') is None
    view.routes[view.method].append(later)
    assert lookup('later') is later
    view.routes[view.method].append(dict(first))
    assert lookup('first') is first
    fallback = dict(kind='artificial', configuration_ids='*')
    view.routes[view.method] = [fallback, first, later]
    assert lookup('first') is fallback
    assert lookup('unknown') is fallback


def test_selection_allocation_owners_preserve_queue_files_and_prior_attempts(tmp_path):
    view = C.DistributedExecutor.__new__(C.DistributedExecutor)
    view.method, view.contract, view.run_dir = 'FULL_PF', 'artificial', tmp_path
    view.distributed = dict(local_result_manifest=True)
    view.prior_run_dirs = [tmp_path/'prior']
    view.state = types.SimpleNamespace(cv=threading.Condition(), tasks={})
    vectors = [(n, n) for n in range(1, 6)]
    cid, route = 'case', dict(kind='hchain_scoped_q3')
    jobs = [view._allocation_job_dir(cid, vector, route) for vector in vectors]
    jobs[2].mkdir(parents=True)
    (jobs[2]/'OUTCOME.json').touch()
    queries, prior_checks = [], []

    def owners(ids):
        queries.append(list(ids))
        return {jobs[0].name: {'state':'QUEUED'}, jobs[1].name: {'state':'CANCELLED'}}

    def prior(proposal, *, advisory, job_name):
        assert advisory and job_name == view._allocation_job_dir(cid, proposal['vector'], route).name
        prior_checks.append(proposal['vector'])
        return jobs[3] if proposal['vector'] == vectors[3] else None

    view.store = types.SimpleNamespace(attempt_owners=owners)
    view.prior_job = prior
    from trottertracks.rpe_scaled_shots import SelectionIOProfile
    profile = view.selection_io_profile = SelectionIOProfile(len(view.prior_run_dirs))
    profile.begin_round()
    assert view.selection_allocation_owners(cid, vectors, route=route) == {vectors[0], vectors[2], vectors[3]}
    assert queries == [[job.name for job in jobs]]
    assert prior_checks == [vectors[1], vectors[3], vectors[4]]
    profile.begin_round()
    assert profile.last['owner_batch_allocations'] == 5
    assert profile.last['current_marker_checks'] == 4
    assert profile.last['prior_owner_checks'] == 3
    # Ended prior RUNs are read once per process; current owners every time.
    (jobs[4]/'LAUNCH.json').parent.mkdir(parents=True)
    (jobs[4]/'LAUNCH.json').touch()
    assert view.selection_allocation_owners(cid, vectors, route=route) == {
        vectors[0], vectors[2], vectors[3], vectors[4]}
    assert len(queries) == 2
    assert prior_checks == [vectors[1], vectors[3], vectors[4]]


@pytest.mark.parametrize('changed', ['neither', 'current', 'prior', 'absent', 'appears'])
def test_registration_batches_reuse_directory_checks_and_recheck_mutation(tmp_path, changed):
    from trottertracks.rpe_plan_history_cache import HistoryCache, HistoryInventory, _directory_version
    from trottertracks.rpe_scaled_shots import SelectionIOProfile

    view = C.DistributedExecutor.__new__(C.DistributedExecutor)
    view.method, view.contract, view.run_dir = 'FULL_PF', 'artificial', tmp_path/'current'
    view.distributed = dict(local_result_manifest=True)
    view.prior_run_dirs = [tmp_path/'prior']
    view.state = types.SimpleNamespace(cv=threading.Condition(), tasks={})
    view.store = types.SimpleNamespace(attempt_owners=lambda ids, **_: {})
    view.prior_history_inventory = inventory = HistoryInventory()
    vectors = [(1, 1), (2, 2), (3, 3)]
    cid, route = 'case', dict(kind='hchain_scoped_q3')
    jobs = [view._allocation_job_dir(cid, vector, route) for vector in vectors]
    current = jobs[0].parent
    historical = view.prior_run_dirs[0]/'jobs'/view.method
    current.mkdir(parents=True)
    (jobs[0]).mkdir()
    (jobs[0]/'OUTCOME.json').touch()
    if changed in ('absent', 'appears'):
        historical.parent.parent.mkdir()
    else:
        (historical/'seed').mkdir(parents=True)
        (historical/'seed'/'REQUEST.json').write_text('{"configuration_id":"seed"}')
    with HistoryCache(tmp_path/'history.sqlite3') as cache:
        inventory.index(historical, cache)
    view.state.selection_marker_directories = {view.method: (current, _directory_version(current), {jobs[0].name})}
    profile = view.selection_io_profile = SelectionIOProfile(1)
    profile.begin_round()
    changed_once = False

    def prior(proposal, *, advisory, job_name, directory_versions=None):
        nonlocal changed_once
        locations = list(inventory.prior_paths([historical], job_name, profile=profile,
                                               directory_versions=directory_versions))
        if changed in ('absent', 'appears') and directory_versions is not None:
            assert not locations
        if changed not in ('neither', 'absent') and not changed_once and directory_versions is not None:
            changed_once = True
            destination = jobs[1] if changed == 'current' else historical/jobs[1].name
            destination.mkdir(parents=True)
            (destination/'OUTCOME.json').touch()
        return next((path for path in locations if (path/'OUTCOME.json').is_file()), None)

    view.prior_job = prior
    wanted = {vectors[0]} if changed in ('neither', 'absent') else {vectors[0], vectors[1]}
    assert view.selection_allocation_owner_batch([(cid, vectors, route)], for_registration=True) == {cid: wanted}
    if changed in ('neither', 'absent'):
        assert profile.counters['prior_directory_stats'] == 1
        assert profile.counters['prior_directory_verifications'] == 1
        assert profile.counters['current_marker_checks'] == 1
    else:
        assert profile.counters['current_marker_checks'] >= 3


def test_absent_prior_shortcut_only_for_registration_with_reachable_root(tmp_path):
    from trottertracks.rpe_plan_history_cache import HistoryInventory
    inventory = HistoryInventory()
    root = tmp_path/'prior'
    directory = root/'jobs'/'PR_DF'
    def paths(versions):
        return list(inventory.prior_paths([directory], 'job', directory_versions=versions))
    assert paths({}) == [directory/'job']
    root.mkdir()
    assert paths(None) == [directory/'job']
    with patch('trottertracks.rpe_plan_history_cache._directory_version', side_effect=OSError('stale')):
        assert paths({}) == [directory/'job']
    assert paths({}) == []
    directory.mkdir(parents=True)
    assert paths({}) == [directory/'job']


def baseline():
    module=types.ModuleType('trottertracks._throughput_baseline');module.__package__='trottertracks'
    text=subprocess.check_output(['git','show','1e88cd85cc8d2739a4dce43d138b94b153309333:src/trottertracks/rpe_method_optimizer.py'],cwd=ROOT)
    exec(compile(text,'fixed:1e88cd85c','exec'),module.__dict__)
    return module


def fixture(methods=METHODS,configurations=2,lookahead=3,steps=100):
    search=dict(decrement_steps=[1],large_step_headroom='9/10',seed_rules=[],max_steps_per_method=steps,
                max_new_q3_per_method=0,incumbent_scope='CONFIGURATION',lookahead=lookahead)
    problem=dict(accuracy=dict(fixture='ARTIFICIAL'),target=dict(energy_ha=0),rpe=dict(fixture=True),search=search,
                 methods={m:{}for m in methods},q3_routes={})
    saved=O.SavedBackend([],{});candidates=[]
    for m in methods:
        for k in range(configurations):
            cid='ARTIFICIAL_'+m+'_'+str(k);prices=[Fraction((13+i)*(k+1))for i in range(13)for _ in O.AXES]
            c=dict(method=m,family='PR',key=dict(L_D=k+1),configuration_id=cid,name=m+':'+cid,prices=prices,
                caps=[2]*13,ready=True,needs=[],labels=[],price_status='ARTIFICIAL',signal_source=None,saved_points=[])
            candidates.append(c);saved.table[cid,tuple([2]*26)]=dict(status=O.PASS,MSE_lower=Fraction(13,2),MSE_upper=Fraction(13,2),source='SAVED',label='ARTIFICIAL_V0')
    context=dict(candidates=candidates,saved=saved,tau=Fraction(7),expected={},generate=lambda *a:None,generation={})
    route=dict(kind='artificial',interpreter=sys.executable,configuration_ids='*',view_commit=None,
               artificial=dict(weights=[1]*13,scale='1',tau='7',sleep_seconds=.025))
    return problem,context,{m:[deepcopy(route)]for m in methods}


def canonical(result):
    return {m:dict(best=None if r['best']is None else(r['best']['configuration_id'],r['best']['N_X'],r['best']['N_Y'],r['best']['cost']),
        stop=r['stop_reason'],trace=[(t['configuration_id'],t['vector'],t['status'])for t in r['trace']],
        by=[(x['configuration_id'],x['stop_reason'])for x in r.get('by_configuration')or[]])for m,r in result.items()}


def run_fixture(directory,fast,*,methods=METHODS,configurations=2,budget=None,steps=100,unknown=False,dp_workers=None,scope='CONFIGURATION'):
    problem,context,routes=fixture(methods,configurations,steps=steps)
    problem['search']['incumbent_scope']=scope
    if unknown:
        for rules in routes.values():rules[0]['artificial']['force_unknown']=True
    budgets={m:budget for m in methods}
    if fast:
        ex=C.ConcurrentExecutor(ROOT,directory,routes,{},problem,max_concurrent=6,budgets=budgets,science_approved=True,dp_workers=dp_workers)
        result=C.optimize(ROOT,problem,context=context,executor=ex,methods=methods,max_new=budgets)
        metrics=ex.metrics()
    else:
        B=baseline();ex=B.Executor(ROOT,directory,routes,{},problem,max_concurrent=6)
        result=B.optimize(ROOT,problem,context=context,executor=ex,methods=methods,max_new=budgets)
        metrics=dict(launched=sum(ex.launched(m)for m in methods))
    return result,metrics


class SchedulerTests(unittest.TestCase):
    def test_prdf_relocation_checks_numeric_source_payload(self):
        old, new = ({'commit': tag, 'path': 'raw.json'} for tag in ('old', 'new'))
        raw = dict(status='LOCAL_FINITE_MEAN_NOT_RMSE_QUALIFIED', B_identity='physical',
                   B_law_binding='law', signal={'corrected': 0.5}, numerical={'pass': True})
        items = {'old': dict(raw, reuse={'kind': 'SAME_PHYSICS_IDENTITY_REBOUND'}),
                 'new': dict(raw, normalizer_revision='new-source')}
        reader = types.SimpleNamespace(read=lambda loc: items[loc['commit']])
        same = C.ConcurrentExecutor._same_fixed_data
        self.assertTrue(same(old, new, reader, set(), df_signal=True))
        items['new']['signal'] = {'corrected': 0.5000001}
        self.assertFalse(same(old, new, reader, set(), df_signal=True))

    def test_independent_export_releases_old_incompatible_q3_with_proof_only(self):
        from contextlib import closing
        from trottertracks.rpe_pbs_offline import open_delta_export
        from trottertracks.rpe_plan_history_cache import HistoryCache, HistoryInventory

        for delta in (False, True):
            with self.subTest(delta=delta), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                old_run = root/'old'/'independent-search'
                ex = C.ConcurrentExecutor.__new__(C.ConcurrentExecutor)
                ex.root = root
                ex.run_dir = root/'new'
                ex.prior_run_dirs = [old_run]
                ex.method = 'PR_DF'
                ex.contract = 'fixed'
                ex.optimizer_source = 'science'
                ex.exploratory_cost = True
                ex.prior_history_inventory = HistoryInventory()
                ex.prior_request_configurations = {}
                ex.prior_q3_holds = []
                ex.log = lambda **kw: None
                cid = 'case'
                old_locator = {'commit': 'old', 'path': 'signal.json'}
                new_locator = {'commit': 'new', 'path': 'signal.json'}
                old_entry = {'binding_id': 'old', 'total_configuration_id': 'total', 'signal_packet': old_locator}
                new_entry = dict(old_entry, binding_id='now', signal_packet=new_locator)
                old = {'kind': 'prdf_d2_common_entry', 'configurations': {cid: old_entry}}
                now = dict(old, configurations={cid: new_entry})
                ex.route = lambda _: now
                ex.expected = {}
                proposal = dict(configuration_id=cid, vector=(1, 1))
                job = old_run/'jobs'/ex.method/ex.job_dir(proposal).name
                job.mkdir(parents=True)
                request = dict(request_id=job.name, method=ex.method, configuration_id=cid, N_X=[1], N_Y=[1],
                               optimizer_source=ex.optimizer_source, route=old, expected=ex.expected_for(cid, old))
                outcome = dict(request_id=job.name, status=O.PASS, route=old['kind'], MSE_lower=0, MSE_upper=1,
                               identity=dict(request['expected'], signal_packet=old_locator, contract_matches=True,
                                             allocation=[{'m': 0, 'N_X': 1, 'N_Y': 1}]))
                records = {'REQUEST.json': request, 'PROCESS_RETURN.json': {'returncode': 0},
                           'OUTCOME.json': outcome}
                for name, data in records.items():
                    (job/name).write_text(json.dumps(data))
                key = f'{ex.method}/{job.name}'
                evidence = {'accepted_owner': {'attempt_id': 'old-attempt', 'completion_sha256': 'a'*64},
                            'receipt_sha256': {n: hashlib.sha256((job/n).read_bytes()).hexdigest() for n in records}}
                self.assertEqual(ex.prior_job(proposal), job)
                def publish(record):
                    if delta:
                        with closing(open_delta_export(old_run)) as db, db:
                            db.execute('INSERT OR REPLACE INTO results(key,record) VALUES (?,?)', (key, json.dumps(record)))
                    else:
                        (old_run/'RESULTS.json').write_text(json.dumps({key: record}))

                publish(evidence)
                with patch.object(O.Reader, 'read', return_value={'signal': 1}):
                    self.assertTrue(ex.prior_same_route(job, cid))
                    self.assertEqual(ex.prior_job(proposal), job)
                    with HistoryCache(root/'history.sqlite3') as history:
                        candidates = [dict(configuration_id=cid, ready=True, prices=None)]
                        self.assertTrue(history.prior_records(ex, candidates)[0])
                        self.assertEqual(history.prior_records(ex, candidates)[2]['cache_hits'], 1)
                        publish(dict(evidence, receipt_sha256=dict(evidence['receipt_sha256'], **{'OUTCOME.json': '0'*64})))
                        self.assertFalse(ex.prior_same_route(job, cid))
                        self.assertFalse(history.prior_records(ex, candidates)[0])
                        publish(evidence)
                new_entry['signal_packet'] = dict(new_locator, path='different.json')
                reader = types.SimpleNamespace(read=lambda loc: {'signal': loc['commit']})
                with patch.object(O, 'Reader', return_value=reader):
                    with patch.object(O, 'load_json', wraps=O.load_json) as read:
                        self.assertFalse(ex.prior_same_route(job, cid))
                        self.assertFalse(ex.prior_same_route(job, cid))
                        self.assertNotIn(job/'PROCESS_RETURN.json', [call.args[0] for call in read.call_args_list])
                    self.assertIsNone(ex.prior_job(proposal))
                    # A previously positive owner proof must not survive a
                    # changed export record, even if same-size and same tick.
                    publish(dict(evidence, receipt_sha256=dict(evidence['receipt_sha256'], **{'OUTCOME.json':'0'*64})))
                    self.assertEqual(ex.prior_job(proposal),job)
                    publish(evidence)
                    self.assertIsNone(ex.prior_job(proposal))
                    (job/'STOP.json').touch()
                    self.assertEqual(ex.prior_job(proposal), job)
                    (job/'STOP.json').unlink()
                    ex.prior_q3_holds = [dict(method=ex.method, job_id=job.name, parent_directory=str(job))]
                    self.assertEqual(ex.prior_job(proposal), job)
                    ex.prior_q3_holds = []
                    (job/'OUTCOME.json').write_text(json.dumps(dict(records['OUTCOME.json'], extra=True)))
                    self.assertEqual(ex.prior_job(proposal), job)

    def test_native_pf_template_request_accepts_a_partial_registry(self):
        executor = C.ConcurrentExecutor.__new__(C.ConcurrentExecutor)
        executor.method = 'TRUNCATED_PF'
        executor.optimizer_source = 'synthetic-test'
        executor.expected = {}
        executor.dp_workers = 1
        executor.prefix_cache_directory = None
        executor.compact_q3_evidence = False
        executor.large_shot_bounds = False
        locator = dict(commit='a'*40, path='saved-cases.json', inputs_selector=['inputs'])
        registry = {'another-case': dict(configuration=dict(commit='b'*40, path='other.json'))}
        route = dict(kind='pf_b_pf6', configurations=registry, templates=[locator])
        proposal = dict(configuration_id='saved-case', vector=(1,)*26, cost=Fraction(1), origin={'M': 12})

        request = executor.request(proposal, Path('native-q3'), route)

        self.assertNotIn('configurations', request['route'])
        self.assertEqual(route['configurations'], registry)
        self.assertEqual(request['route']['templates'], [locator])
        with patch.object(Q, 'fixed_git_blob_sha', return_value='f'*64) as show:
            Q.input_hashes(ROOT, request)
        show.assert_called_once_with(ROOT, locator['commit'], locator['path'])

        proposal['configuration_id'] = 'another-case'
        registered = executor.request(proposal, Path('registered-q3'), route)
        self.assertEqual(registered['route'], route)

    def test_projected_q3_request_keeps_the_fixed_source_inputs_addressable(self):
        problem, context, routes = fixture(['PR_DF'], 1)
        problem['rpe']['M'] = 12
        candidate = context['candidates'][0]
        source_id = candidate['configuration_id']
        locator = dict(commit='a'*40, path='signals.json')
        binding = dict(configuration=locator, signal_packet=locator, binding_id='fixed-binding',
                       total_configuration_id='fixed-total')
        route = dict(routes['PR_DF'][0], kind='prdf_d2_common_entry',
                     configurations={source_id: binding}, contract_template=locator)
        with tempfile.TemporaryDirectory() as tmp:
            root = C.ConcurrentExecutor(ROOT, tmp, {'PR_DF': [route]}, {}, problem)
            try:
                ex = root.for_method('PR_DF')
                original = ex.request(dict(configuration_id=source_id, vector=(1,)*26,
                                           cost=Fraction(1), origin={}), Path('source'), route)
                projected = S.horizon_candidates([candidate], problem, {'M': [11]}, ex)[0]
                projected_id = projected['configuration_id']
                projected_rule = ex.route(projected_id)
                request = ex.request(dict(configuration_id=projected_id, vector=(1,)*24,
                                          cost=Fraction(1), origin={'M': 11}), Path('prefix'), projected_rule)
                self.assertEqual(request['configuration_id'], projected_id)
                self.assertEqual(request['expected']['M'], 11)
                self.assertEqual(request['expected']['binding_id'], 'fixed-binding')
                self.assertEqual(projected_rule['configurations'], {source_id: binding})
                self.assertEqual(request['route']['configurations'], {source_id: binding, projected_id: binding})
                with patch.object(Q, 'fixed_git_blob_sha', return_value='e'*64) as show:
                    self.assertEqual(Q.input_hashes(ROOT, request), Q.input_hashes(ROOT, original))
                    show.assert_called_with(ROOT, locator['commit'], locator['path'])
                template_route = dict(projected_rule, kind='pf_b_pf6', configurations={}, templates=[locator])
                template_request = ex.request(dict(configuration_id=projected_id, vector=(1,)*24,
                                                   cost=Fraction(1), origin={'M': 11}),
                                              Path('template-prefix'), template_route)
                self.assertNotIn('configurations', template_request['route'])
                self.assertEqual(template_route['configurations'], {})
                with patch.object(Q, 'fixed_git_blob_sha', return_value='f'*64):
                    inputs = Q.input_hashes(ROOT, template_request)
                self.assertEqual([(item['commit'], item['path']) for item in inputs],
                                 [(locator['commit'], locator['path'])])
                missing_source = dict(projected_rule, configurations={})
                request = ex.request(dict(configuration_id=projected_id, vector=(1,)*24,
                                          cost=Fraction(1), origin={'M': 11}), Path('missing'), missing_source)
                self.assertEqual(request['route']['configurations'], {})
            finally:
                root.finish()

    def test_prior_job_prefers_matching_completed_result_over_first_foreign_route(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            ex=O.Executor.__new__(O.Executor)
            ex.method='PR_PAULI'
            ex.prior_run_dirs=[root/'old',root/'same']
            proposal=dict(configuration_id='fixed',vector=(1,2))
            jobs=[p/'jobs/PR_PAULI/job' for p in ex.prior_run_dirs]
            for job in jobs:
                job.mkdir(parents=True)
                (job/'OUTCOME.json').touch()
            with patch.object(ex,'job_dir',return_value=root/'job'), patch.object(
                    ex,'same_route',side_effect=lambda job,cid:job==jobs[1]):
                self.assertEqual(ex.prior_job(proposal),jobs[1])
                self.assertEqual(ex.prior_job(proposal,exclude=[jobs[1]]),jobs[0])

    def test_four_methods_same_adoption_order_best_and_stop(self):
        with tempfile.TemporaryDirectory()as tmp:
            old,_=run_fixture(Path(tmp)/'old',False)
            new,metrics=run_fixture(Path(tmp)/'new',True)
            self.assertEqual(canonical(old),canonical(new))
            self.assertLessEqual(metrics['peak_active'],6)
            self.assertEqual(metrics['new_real_route_launches'],0)
            self.assertGreaterEqual(metrics['speculative_launched'],0)

    def test_finite_budget_reserved_before_launch(self):
        with tempfile.TemporaryDirectory()as tmp:
            old,_=run_fixture(Path(tmp)/'old',False,budget=2)
            new,metrics=run_fixture(Path(tmp)/'new',True,budget=2)
            self.assertEqual(canonical(old),canonical(new))
            self.assertEqual(metrics['launched'],8)
            for m,r in new.items():self.assertEqual(r['new_calls'],2)

    def test_queued_prefetch_budget_includes_every_reservation(self):
        p,c,r=fixture(['PR_DF'],1)
        with tempfile.TemporaryDirectory()as tmp:
            root=C.ConcurrentExecutor(ROOT,tmp,r,{},p,max_concurrent=1,budgets={'PR_DF':2})
            ex=root.for_method('PR_DF');cfg=c['candidates'][0]
            props=[dict(configuration_id=cfg['configuration_id'],vector=tuple([n]*26),cost=Fraction(n),origin={})for n in (2,1,3)]
            ex.prefetch(props)
            self.assertLessEqual(root.state.reserved['PR_DF'],2)
            self.assertEqual(ex.answer(props[2])['status'],'BUDGET_EXHAUSTED')
            root.finish();self.assertLessEqual(root.metrics()['launched'],2)

    def test_price_retirement_leaves_running_and_other_method_work(self):
        problem, context, routes=fixture(['PR_PAULI','PR_DF'],configurations=3)
        with tempfile.TemporaryDirectory() as tmp:
            root=C.ConcurrentExecutor(ROOT,tmp,routes,{},problem,max_concurrent=1)
            try:
                ex=root.for_method('PR_PAULI')
                # Hold the dispatcher while arranging two outcomes of the queue race.
                with ex.state.cv:
                    proposals=[dict(configuration_id=c['configuration_id'],vector=(1,)*26,
                                    cost=Fraction(1),origin={}) for c in context['candidates']]
                    assigned=ex._enqueue(proposals[0])
                    assigned.status='RUNNING'
                    queued=ex._enqueue(proposals[1])
                    untouched=ex._enqueue(proposals[2])
                    other=root.for_method('PR_DF')._enqueue(proposals[3])
                    ex.standby=C.deque(proposals[:3])
                    ex.retire_priced_out({p['configuration_id'] for p in proposals[:2]+proposals[3:4]})
                    self.assertEqual([t.status for t in (assigned,queued,untouched,other)],
                                     ['RUNNING','CANCELLED','QUEUED','QUEUED'])
                    self.assertEqual(list(ex.standby),[proposals[2]])
                    assigned.status='QUEUED'
                    ex._cancel(assigned)
                    ex._cancel(untouched)
                    other.view._cancel(other)
            finally:
                root.finish()
            self.assertEqual(root.metrics()['launched'],0)

    def test_standby_replenishes_after_worker_exit_even_while_demand_is_blocked(self):
        problem, context, routes = fixture(['PR_DF'], configurations=4)
        proposals = [dict(configuration_id=c['configuration_id'], vector=(1,) * 26,
                          cost=Fraction(1), origin={}) for c in context['candidates']]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            root = C.ConcurrentExecutor(ROOT, directory, routes, {}, problem,
                                        max_concurrent=2, budgets={'PR_DF': 4})
            ex = root.for_method('PR_DF')
            demand, last = ex.job_dir(proposals[0]), ex.job_dir(proposals[-1])
            run_adapter = O.Executor.run_adapter

            def gated(view, job, rule, mode):
                if job != demand or mode != 'execute':
                    return run_adapter(view, job, rule, mode)
                # Even the last standby job must launch before demand completes.
                gate = (
                    "from pathlib import Path; import os,sys,time\n"
                    "end=time.monotonic()+8\n"
                    "while not Path(sys.argv[1]).exists():\n"
                    "    if time.monotonic()>end: sys.exit(71)\n"
                    "    time.sleep(.01)\n"
                    "os.execv(sys.executable,[sys.executable,'-B',*sys.argv[2:]])\n"
                )
                with (job / 'EXECUTE.log').open('a') as log:
                    return subprocess.Popen([sys.executable, '-B', '-c', gate, str(last / 'LAUNCH.json'),
                          str(view.adapter), '--request', str(job / 'REQUEST.json'), '--output', str(job), '--mode', mode],
                          cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)

            try:
                with patch.object(O.Executor, 'run_adapter', gated):
                    ex.prefetch_standby(proposals[0], proposals[1:])
                    response = ex.answer(proposals[0])
            finally:
                root.finish()
            self.assertIn(response['status'], (O.PASS, O.FAIL))
            events = [json.loads(l) for l in (directory / 'PROGRESS.jsonl').read_text().splitlines()]
            launched = {e['job']: e['monotonic'] for e in events if e['event'] == 'LAUNCH'}
            exits = {e['job']: e['monotonic'] for e in events if e['event'] == 'EXIT'}
            self.assertEqual(len(launched), 4)
            self.assertLess(launched[last.name], exits[demand.name])
            self.assertGreater(launched[last.name], min(exits.values()))
            self.assertEqual(root.metrics()['peak_active'], 2)
            self.assertGreaterEqual(sum(e['event'] == 'Q3_STANDBY_REFILL' for e in events), 2)
            self.assertEqual(set(launched), set(exits))

            resume = C.ConcurrentExecutor(ROOT, directory, routes, {}, problem,
                                          max_concurrent=2, budgets={'PR_DF': 4})
            try:
                view = resume.for_method('PR_DF')
                view.prefetch_standby(proposals[0], proposals[1:])
                self.assertEqual(view.answer(proposals[0])['MSE_upper'], response['MSE_upper'])
            finally:
                resume.finish()
            self.assertEqual(resume.metrics()['launched'], 0)

    def test_ready_configuration_order_uses_measured_q3_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            for enabled in (False, True):
                problem, context, routes = fixture(['PR_DF'], configurations=2, steps=1)
                problem['search'].update(rule='METHOD_MINIMUM_PRIORITY_V2', work_conserving_search=enabled)
                slow, fast = context['candidates']
                slow['prices'] = [Fraction(3)] * 26
                fast['prices'] = [Fraction(4)] * 2 + [Fraction(3)] * 24
                root = C.ConcurrentExecutor(ROOT, Path(tmp) / str(enabled), routes, {}, problem,
                                            max_concurrent=1, budgets={'PR_DF': 1})
                view = root.for_method('PR_DF')
                root.state.observations['PR_DF'].extend(
                    dict(id='receipt-' + c['configuration_id'], method='PR_DF', configuration_id=c['configuration_id'],
                         kind='SHOT_Q3', profile=view.search_profile(c['configuration_id']), status=O.PASS,
                         finished_at=time.monotonic() - 10, seconds=seconds)
                    for c, seconds in ((slow, 100), (fast, 10)))
                r = C.optimize(ROOT, problem, context=context, executor=root, max_new={'PR_DF': 1})
                first = r['PR_DF']['trace'][0]
                self.assertEqual(first['configuration_id'], (fast if enabled else slow)['configuration_id'])
                self.assertEqual('order_reason' in first, enabled)
                self.assertEqual(root.metrics()['launched'], 1)

    def test_distributed_order_uses_real_artificial_worker_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            problem, context, routes = fixture(['PR_DF'], configurations=2, steps=1)
            problem['search'].update(rule='METHOD_MINIMUM_PRIORITY_V2', work_conserving_search=True)
            slow, fast = context['candidates']
            slow['prices'] = [Fraction(3)] * 26
            fast['prices'] = [Fraction(4)] * 2 + [Fraction(3)] * 24
            template = routes['PR_DF'][0]
            routes['PR_DF'] = [dict(template, configuration_ids=[c['configuration_id']],
                artificial=dict(template['artificial'], sleep_seconds=seconds))
                for c, seconds in ((slow, 1), (fast, .02))]
            profile = dict(host_id='fixture-observed', root=str(ROOT), interpreter=sys.executable,
                           slots=1, route_views={}, work_dir=str(Path(tmp)/'worker'))
            root = C.DistributedExecutor(ROOT, tmp, routes, {}, problem, max_concurrent='auto', budgets={'PR_DF': 3},
                optimizer_source=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                distributed=dict(port=0, work_conserving_search=True, local_worker=profile))
            view = root.for_method('PR_DF')
            try:
                for candidate in (slow, fast):
                    vector = (2,) * 26
                    seed = dict(configuration_id=candidate['configuration_id'], vector=vector,
                                cost=O.cost(vector, candidate['prices']), origin=dict(kind='ARTIFICIAL_SEED'))
                    self.assertEqual(view.answer(seed)['status'], O.PASS)
                self.assertEqual(len(view.search_observations()), 2)
                result = C.optimize(ROOT, problem, context=context, executor=root, max_new={'PR_DF': 3})['PR_DF']
                first = result['trace'][0]
                self.assertEqual(first['configuration_id'], fast['configuration_id'])
                self.assertEqual(first['order_baseline'], slow['configuration_id'])
                self.assertEqual(first['order_reason'], 'IMMEDIATE_SAVING_X_EMPIRICAL_PASS_PER_ESTIMATED_TIME')
                self.assertEqual(root.store.counts('PR_DF', started_only=True), 3)
            finally:
                root.finish()

    def test_completed_resume_no_duplicate_launch(self):
        with tempfile.TemporaryDirectory()as tmp:
            path=Path(tmp);first,_=run_fixture(path,True,methods=['PR_DF'],budget=2)
            markers={str(p):p.read_bytes()for p in path.glob('jobs/*/*/LAUNCH.json')}
            second,metrics=run_fixture(path,True,methods=['PR_DF'],budget=2)
            self.assertEqual(canonical(first),canonical(second));self.assertEqual(metrics.get('launched',0),0)
            self.assertEqual(markers,{str(p):p.read_bytes()for p in path.glob('jobs/*/*/LAUNCH.json')})

    def test_stop_releases_preparation_waiting_for_reservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            executor = object.__new__(C.DistributedExecutor)
            executor.run_dir = Path(tmp)
            executor.state = types.SimpleNamespace(cv=threading.Condition(), closed=False,
                                                   failure=None, tasks={})
            executor.store = types.SimpleNamespace(row=lambda job: None)
            executor.preparation_pending = {'prep-artificial': {'decision': {'eligible_host_ids': []}}}
            executor.preparation_holds = {}
            executor._preparation_probe_hold = lambda pending: None
            executor.log = lambda **event: None
            (executor.run_dir/'STOP_REQUESTED.json').touch()
            with patch.object(executor.state.cv, 'wait', side_effect=AssertionError('waited after Stop')):
                result = executor.await_preparation('prep-artificial')
            self.assertEqual(result['status'], 'PREPARATION_STOPPED_BEFORE_RESERVATION')
            self.assertEqual(result['preparation_calls'], 0)

    def test_pending_and_crash_claim_not_retried(self):
        p,c,r=fixture(['PR_DF'],1)
        with tempfile.TemporaryDirectory()as tmp:
            root=C.ConcurrentExecutor(ROOT,tmp,r,{},p,max_concurrent=1,budgets={'PR_DF':1});ex=root.for_method('PR_DF')
            cfg=c['candidates'][0];prop=dict(configuration_id=cfg['configuration_id'],vector=tuple([2]*26),cost=Fraction(1),origin={})
            job=ex.job_dir(prop);job.mkdir(parents=True);(job/'STARTING.json').write_text('{}')
            self.assertEqual(ex.answer(prop)['status'],'STALE_JOB');root.finish()
            self.assertFalse((job/'LAUNCH.json').exists())

    def test_duplicate_demands_share_one_job(self):
        p,c,r=fixture(['PR_DF'],1)
        with tempfile.TemporaryDirectory()as tmp:
            root=C.ConcurrentExecutor(ROOT,tmp,r,{},p,max_concurrent=2,budgets={'PR_DF':1});ex=root.for_method('PR_DF')
            cfg=c['candidates'][0];prop=dict(configuration_id=cfg['configuration_id'],vector=tuple([2]*26),cost=Fraction(1),origin={})
            answers=[];threads=[threading.Thread(target=lambda:answers.append(ex.answer(prop)))for _ in range(3)]
            for t in threads:t.start()
            for t in threads:t.join()
            root.finish();self.assertEqual(root.metrics()['launched'],1);self.assertEqual(len(answers),3)
            self.assertEqual(root.metrics()['adopted'],1)

    def test_speculation_is_recorded_and_adopted_in_demand_order(self):
        p,c,r=fixture(['PR_DF'],1)
        r['PR_DF'][0]['artificial']['sleep_by_first_shot']={'2':.15}
        with tempfile.TemporaryDirectory()as tmp:
            root=C.ConcurrentExecutor(ROOT,tmp,r,{},p,max_concurrent=2,budgets={'PR_DF':2});ex=root.for_method('PR_DF')
            cfg=c['candidates'][0]
            props=[dict(configuration_id=cfg['configuration_id'],vector=tuple([n]*26),cost=Fraction(n),origin={})for n in (2,1)]
            ex.prefetch(props)
            for _ in range(200):
                if root.state.metrics['launched']==2:break
                time.sleep(.005)
            answers=[ex.answer(p)for p in props];root.finish()
            self.assertEqual(len(answers),2)
            self.assertEqual(root.metrics()['speculative_launched'],1)
            self.assertEqual(root.metrics()['speculative_adopted'],1)
            events=[json.loads(l)for l in(Path(tmp)/'PROGRESS.jsonl').read_text().splitlines()]
            self.assertEqual([e['job']for e in events if e['event']=='EXIT'],[ex.job_dir(props[1]).name,ex.job_dir(props[0]).name])
            self.assertEqual([e['job']for e in events if e['event']=='ADOPT'],[ex.job_dir(p).name for p in props])

    def test_unknown_keeps_same_stop_as_legacy(self):
        with tempfile.TemporaryDirectory()as tmp:
            old,_=run_fixture(Path(tmp)/'old',False,methods=['PR_PAULI'],unknown=True)
            new,_=run_fixture(Path(tmp)/'new',True,methods=['PR_PAULI'],unknown=True)
            self.assertEqual(canonical(old),canonical(new))
            self.assertEqual(new['PR_PAULI']['stop_reason'],'UNKNOWN_RESULT')

    def test_execution_profile_changes_only_acceleration(self):
        spec=importlib.util.spec_from_file_location('_profile_adapter',ROOT/'scripts/run_rpe_optimizer_q3_job.py')
        adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)
        inputs=dict(statistical_contract={'fixed':1},options={'fixed':2},adopted_evaluation={'fixed':3},
                    acceleration={'workers_per_configuration':8,'outcome_batch':8,'source':'FROZEN'})
        changed=adapter.execution_profile(inputs,dict(execution_profile=dict(dp_workers=2)))
        for key in adapter.CONTRACT:self.assertEqual(inputs[key],changed[key])
        self.assertEqual(inputs['acceleration']['workers_per_configuration'],8)
        self.assertEqual(changed['acceleration']['workers_per_configuration'],2)

    def test_two_drivers_cannot_own_same_directory(self):
        p,c,r=fixture(['PR_DF'],1)
        with tempfile.TemporaryDirectory()as tmp:
            root=C.ConcurrentExecutor(ROOT,tmp,r,{},p)
            try:
                with self.assertRaisesRegex(ValueError,'already owns'):C.ConcurrentExecutor(ROOT,tmp,r,{},p)
            finally:root.finish()

    def test_method_scope_trajectory_is_unchanged(self):
        with tempfile.TemporaryDirectory()as tmp:
            old,_=run_fixture(Path(tmp)/'old',False,scope='METHOD')
            new,_=run_fixture(Path(tmp)/'new',True,scope='METHOD')
            self.assertEqual(canonical(old),canonical(new))

    def test_resumed_live_jobs_occupy_capacity_without_relaunch(self):
        p,c,r=fixture(['PR_DF'],1);r['PR_DF'][0]['artificial']['sleep_seconds']=.25
        with tempfile.TemporaryDirectory()as tmp:
            old=baseline().Executor(ROOT,tmp,r,{},p,max_concurrent=1).for_method('PR_DF')
            cid=c['candidates'][0]['configuration_id']
            first=dict(configuration_id=cid,vector=tuple([2]*26),cost=Fraction(2),origin={})
            second=dict(configuration_id=cid,vector=tuple([1]*26),cost=Fraction(1),origin={})
            processes = []
            launch_old = old.run_adapter
            def capture_old(*args):
                child = launch_old(*args)
                processes.append(child)
                return child
            with patch.object(old, 'run_adapter', side_effect=capture_old):
                old.launch(first,r['PR_DF'][0])
            root=C.ConcurrentExecutor(ROOT,tmp,r,{},p,max_concurrent=1,budgets={'PR_DF':2},wait_for_running=True)
            ex=root.for_method('PR_DF')
            launch_new = C.ConcurrentExecutor.run_adapter
            previous_return_codes = []
            def capture_new(view, job, rule, mode):
                if mode == 'execute':
                    previous_return_codes.append(processes[0].poll())
                return launch_new(view, job, rule, mode)
            with patch.object(C.ConcurrentExecutor, 'run_adapter', capture_new):
                ex.answer(second);root.finish();old.finish()
            self.assertEqual(root.metrics()['peak_active'],1)
            self.assertEqual(len(list(Path(tmp).glob('jobs/*/*/LAUNCH.json'))),2)
            # The previous process may exit before its waiter timestamps the receipt.
            self.assertEqual(previous_return_codes, [0])

    def test_actual_cli_round_path_with_artificial_context(self):
        spec=importlib.util.spec_from_file_location('_throughput_cli',ROOT/'scripts/run_rpe_method_optimizer.py')
        cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(cli)
        problem,context,routes=fixture(configurations=1);problem['execution_routes']=routes
        with tempfile.TemporaryDirectory()as tmp:
            tmp=Path(tmp);pf=tmp/'problem.json';rf=tmp/'round.json';run=tmp/'run'
            pf.write_text(json.dumps(problem));rf.write_text(json.dumps(dict(round_id='ARTIFICIAL_CLI',methods=METHODS,
                science_approved=True,max_new_q3_per_method={m:1 for m in METHODS},initial='all',
                executor=dict(scheduler='concurrent',max_concurrent_jobs=2,dp_workers=1,
                    prefix_cache_directory=str(tmp/'prefix'),prefix_checkpoint_rounds=[11],prefix_cache_max_bytes=32000,compact_q3_evidence=True,parallel_dp_residual=True))))
            with patch.object(O,'prepare',return_value=context),patch.object(sys,'argv',
                ['run_rpe_method_optimizer.py','--problem',str(pf),'--round',str(rf),'--run-dir',str(run)]):cli.main()
            data=json.loads((run/'ROUND_RESULT.json').read_text())
            self.assertEqual(len(list(run.glob('jobs/*/*/LAUNCH.json'))),4)
            self.assertEqual(set(data['methods']),set(METHODS))
            for request in run.glob('jobs/*/*/REQUEST.json'):
                profile=json.loads(request.read_text())['execution_profile']
                self.assertEqual(profile['prefix_cache_directory'],str(tmp/'prefix'))
                self.assertEqual(profile['prefix_checkpoint_rounds'],[11])
                self.assertEqual(profile['prefix_cache_max_bytes'],32000)
                self.assertIs(profile['compact_q3_evidence'],True)
                self.assertIs(profile['parallel_dp_residual'],True)
            self.assertTrue(all(r['executor_metrics']['new_real_route_launches']==0 for r in data['methods'].values()))

    def test_host_only_prefix_cache_can_receive_the_budget(self):
        problem, context, routes = fixture(['PR_DF'], 1)
        with tempfile.TemporaryDirectory() as tmp:
            root = C.ConcurrentExecutor(ROOT, tmp, routes, {}, problem, prefix_cache_max_bytes=32000)
            try:
                ex = root.for_method('PR_DF')
                candidate = context['candidates'][0]
                proposal = dict(configuration_id=candidate['configuration_id'], vector=(1,) * 26,
                                cost=Fraction(1), origin={})
                request = ex.request(proposal, ex.job_dir(proposal), routes['PR_DF'][0])
                self.assertNotIn('prefix_cache_directory', request['execution_profile'])
                self.assertEqual(request['execution_profile']['prefix_cache_max_bytes'], 32000)
            finally:
                root.finish()

    def test_launch_persistence_failure_stops_queue_and_waits_started_child(self):
        p,c,r=fixture(['PR_DF'],1);r['PR_DF'][0]['artificial']['sleep_seconds']=.15
        with tempfile.TemporaryDirectory()as tmp:
            root=C.ConcurrentExecutor(ROOT,tmp,r,{},p,max_concurrent=1,budgets={'PR_DF':2})
            ex=root.for_method('PR_DF');cid=c['candidates'][0]['configuration_id']
            props=[dict(configuration_id=cid,vector=tuple([n]*26),cost=Fraction(n),origin={})for n in (2,1)]
            original=C._write
            def fail_launch(path,value):
                if Path(path).name=='LAUNCH.json':raise OSError('ARTIFICIAL_DISK_FAILURE_AFTER_POPEN')
                return original(path,value)
            with patch.object(C,'_write',side_effect=fail_launch):
                with root.state.cv:ex.prefetch(props)
                answer=ex.answer(props[0]);root.finish()
            self.assertEqual(answer['status'],'UNKNOWN')
            self.assertEqual(root.metrics()['launched'],1)
            self.assertEqual(root.metrics()['peak_active'],1)
            self.assertEqual(len(list(Path(tmp).glob('jobs/*/*/ARTIFICIAL_RESULT.json'))),1)
            self.assertTrue((ex.job_dir(props[0])/'PROCESS_RETURN.json').exists())
            self.assertFalse((ex.job_dir(props[1])/'REQUEST.json').exists())
            with self.assertRaisesRegex(RuntimeError,'no new launches'):ex.answer(props[1])

    def test_fixed_selection_except_explicit_execution_readiness_guard(self):
        # Include variable round counts and the approved guard that keeps
        # screening-only closure results out of the incumbent.
        old=ast.parse(subprocess.check_output(['git','show','ae15999277be3e9c4b6055e240f2ec374a2ee7cf:src/trottertracks/rpe_method_optimizer.py'],cwd=ROOT))
        new=ast.parse((ROOT/'src/trottertracks/rpe_method_optimizer.py').read_bytes())
        for name in ('proposals','method_state','run_method','run_by_configuration'):
            a=next(n for n in old.body if isinstance(n,ast.FunctionDef) and n.name==name)
            b=next(n for n in new.body if isinstance(n,ast.FunctionDef) and n.name==name)
            self.assertEqual(ast.dump(a),ast.dump(b),name)


if __name__=='__main__':unittest.main(verbosity=2)


def test_advisory_wait_does_not_recompute_on_every_telemetry_notification():
    cv=C.RevisionCondition();task=types.SimpleNamespace(job=Path('artificial'),event=threading.Event())
    calls=[]
    executor=types.SimpleNamespace(state=types.SimpleNamespace(cv=cv),log=lambda **_:None,
        ready_pending=lambda:(calls.append(time.monotonic()),False)[1],completion_pending=None,
        standby=None,_can_take_ready_candidates=lambda:False,_standby_can_fill=lambda:False,
        _controller_rollover_requested=lambda:False)
    def telemetry():
        end=time.monotonic()+.35
        while time.monotonic()<end:
            with cv:cv.notify_all()
            time.sleep(.005)
        with cv:task.event.set();cv.notify_all()
    thread=threading.Thread(target=telemetry);thread.start()
    try:assert C.ConcurrentExecutor._wait_for_task(executor,task)
    finally:thread.join()
    assert 1<=len(calls)<=3


def test_answer_now_checks_old_ownership_only_when_the_queue_is_full():
    queued = []
    owner_checks = []
    queue_has_room = True
    def has_job(proposal):
        owner_checks.append(proposal)
        return False
    def enqueue(proposal):
        queued.append(proposal)
        return C._CHECK_PENDING
    ex = types.SimpleNamespace(
        state=types.SimpleNamespace(cv=threading.Condition()),
        store=types.SimpleNamespace(row=lambda job_id: None),
        _user_stop_requested=lambda: False,
        _wait_candidate_preparation=lambda *_, **__: None,
        route=lambda cid: {},
        job_dir=lambda proposal: Path('job'),
        _budget_reserved=lambda: False,
        _demand_has_queue_room=lambda: queue_has_room,
        has_job=has_job,
        _enqueue_demand=enqueue,
    )
    proposal = dict(configuration_id='fixture')
    assert C.DistributedExecutor.answer_now(ex, proposal)['reason'] == 'Q3_PREFLIGHT_OR_RESULT_PENDING'
    assert queued == [proposal]
    assert owner_checks == []
    queue_has_room = False
    assert C.DistributedExecutor.answer_now(ex, proposal)['reason'] == 'Q3_QUEUE_WINDOW_FULL'
    assert queued == [proposal]
    assert owner_checks == [proposal]


def test_answer_now_marks_only_an_already_adopted_completion_as_replay():
    row = dict(state='ACCEPTED', adopted_epoch=1)
    answer = dict(status=O.PASS, calls=0)
    ex = types.SimpleNamespace(
        state=types.SimpleNamespace(cv=threading.Condition()),
        store=types.SimpleNamespace(row=lambda job_id: row),
        _user_stop_requested=lambda: False,
        _wait_candidate_preparation=lambda *_, **__: None,
        route=lambda cid: {},
        job_dir=lambda proposal: Path('job'),
        _technical_q3_waiting=lambda row, job: False,
        _enqueue_demand=lambda proposal: None,
        answer=lambda proposal, allow_new: answer,
    )
    proposal = dict(configuration_id='fixture')
    assert C.DistributedExecutor.answer_now(ex, proposal)['same_run_adopted_history']
    assert 'same_run_adopted_history' not in answer
    row['adopted_epoch'] = None
    assert C.DistributedExecutor.answer_now(ex, proposal) == answer


def test_finished_prior_owner_memo_revalidates_changed_receipts_and_respects_new_holds(tmp_path):
    from trottertracks.rpe_plan_history_cache import HistoryInventory
    from types import SimpleNamespace
    job=tmp_path/'old/jobs/FULL_PF/job'
    job.mkdir(parents=True)
    request=dict(method='FULL_PF',request_id='job',configuration_id='fixed',N_X=[1],N_Y=[2])
    (job/'REQUEST.json').write_text(json.dumps(request))
    (job/'PROCESS_RETURN.json').write_text('{"returncode":0,"signal":null}')
    (job/'OUTCOME.json').write_text(json.dumps(dict(request_id='job',status=O.PASS)))
    (job/'LAUNCH.json').write_text('{}')
    view=C.ConcurrentExecutor.__new__(C.ConcurrentExecutor)
    view.method='FULL_PF';view.exploratory_cost=True;view.prior_history_inventory=HistoryInventory()
    view.route=lambda cid:{'kind':'fixture'}
    view.log=lambda **row:None
    prop=dict(configuration_id='fixed',vector=(1,2))
    with patch.object(O,'job_outcome',wraps=O.job_outcome) as outcome:
        assert view._ended_incompatible_prior(job,prop)
        assert view._ended_incompatible_prior(job,prop)
        assert outcome.call_count==1
        (job/'STOP.json').write_text('{}')
        assert not view._ended_incompatible_prior(job,prop)
        (job/'STOP.json').unlink()
        view.prior_q3_holds=[dict(method='FULL_PF',job_id='job',configuration_id='fixed',
            parent_directory=str(job))]
        assert not view._ended_incompatible_prior(job,prop)
        view.prior_q3_holds=[]
        assert view._ended_incompatible_prior(job,prop)
        (job/'OUTCOME.json').write_text(json.dumps(dict(request_id='job',status='UNKNOWN')))
        assert not view._ended_incompatible_prior(job,prop)
        assert outcome.call_count==2
        assert not view._ended_incompatible_prior(job,dict(prop,vector=(1,3)))


def test_finished_prior_owner_checks_export_record_and_route_each_time(tmp_path):
    from trottertracks.rpe_plan_history_cache import HistoryInventory
    root=tmp_path/'old';job=root/'jobs/FULL_PF/job';job.mkdir(parents=True)
    (job/'REQUEST.json').write_text(json.dumps(dict(method='FULL_PF',request_id='job',
        configuration_id='fixed',N_X=[1],N_Y=[2])))
    (job/'OUTCOME.json').write_text(json.dumps(dict(request_id='job',status=O.PASS)))
    (job/'PROCESS_RETURN.json').write_text('{"returncode":0,"signal":null}')
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in job.iterdir()}
    manifest=root/'RESULTS.json'
    manifest.write_text(json.dumps({'FULL_PF/job':dict(accepted_owner=dict(attempt_id='attempt',
        completion_sha256='a'*64),receipt_sha256=hashes)}))
    view=C.ConcurrentExecutor.__new__(C.ConcurrentExecutor)
    view.method='FULL_PF';view.exploratory_cost=True;view.prior_history_inventory=HistoryInventory()
    view.route=lambda cid:{'kind':'fixture'}
    view.log=lambda **row:None
    view.prior_run_dirs=[root];view.job_dir=lambda proposal:tmp_path/'new/jobs/FULL_PF/job'
    view.distributed={'local_result_manifest':True}
    view.state=types.SimpleNamespace(budgets={'FULL_PF':'UNLIMITED'},cv=threading.Condition(),tasks={})
    selection_has_job=view.selection_has_job()
    prop=dict(configuration_id='fixed',vector=(1,2))
    with patch.object(view,'prior_same_route',return_value=False) as route, \
         patch.object(view,'_prior_completed_receipt',wraps=view._prior_completed_receipt) as proof:
        assert selection_has_job(prop)  # a cold result is a possible owner for ranking
        proof.assert_not_called()
        route.assert_not_called()
        assert view.prior_job(prop) is None
        assert view.prior_job(prop) is None
        assert proof.call_count==2 and route.call_count==2
        # A missing Git object was restored; the exact route now matches.
        route.return_value=True
        assert view.prior_job(prop)==job
        assert proof.call_count==2
        route.return_value=False
        for _ in range(5):
            assert not selection_has_job(prop)
        assert proof.call_count==2
        (job/'STOP.json').write_text('{}')
        assert view.prior_job(prop,advisory=True)==job
        (job/'STOP.json').unlink()
        original=manifest.read_text()
        manifest.write_text(original.replace(hashes['REQUEST.json'], '0'*64))
        assert view.prior_job(prop)==job  # same size, but a changed receipt hash
        assert proof.call_count==3
        assert view.prior_job(prop,advisory=True)==job  # authoritative failure invalidated the advice
        assert proof.call_count==3
        manifest.write_text('{}')
        assert view.prior_job(prop)==job  # not proven ended any more
        assert proof.call_count==4


def test_finished_prior_owner_rechecks_sqlite_wal_export_changes(tmp_path):
    import sqlite3
    from contextlib import closing
    from trottertracks.rpe_plan_history_cache import HistoryInventory
    root=tmp_path/'old';job=root/'jobs/FULL_PF/job';job.mkdir(parents=True)
    (job/'REQUEST.json').write_text(json.dumps(dict(method='FULL_PF',request_id='job',
        configuration_id='fixed',N_X=[1],N_Y=[2])))
    (job/'OUTCOME.json').write_text(json.dumps(dict(request_id='job',status=O.PASS)))
    (job/'PROCESS_RETURN.json').write_text('{"returncode":0,"signal":null}')
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in job.iterdir()}
    view=C.ConcurrentExecutor.__new__(C.ConcurrentExecutor)
    view.method='FULL_PF';view.exploratory_cost=True;view.prior_history_inventory=HistoryInventory()
    view.route=lambda cid:{'kind':'fixture'};view.log=lambda **row:None
    prop=dict(configuration_id='fixed',vector=(1,2))
    with closing(sqlite3.connect(root/'RESULTS.sqlite3')) as db:
        assert db.execute('PRAGMA journal_mode=WAL').fetchone()[0]=='wal'
        db.execute('CREATE TABLE results (key TEXT PRIMARY KEY,record TEXT NOT NULL)')
        db.execute('INSERT INTO results VALUES (?,?)',('FULL_PF/job',json.dumps(dict(
            accepted_owner=dict(attempt_id='attempt',completion_sha256='a'*64),
            receipt_sha256=hashes))))
        db.commit()
        with patch.object(view,'_prior_completed_receipt',wraps=view._prior_completed_receipt) as proof:
            assert view._ended_incompatible_prior(job,prop)
            assert view._ended_incompatible_prior(job,prop)
            assert proof.call_count==2
            # Only the authoritative export index is altered; the job's
            # REQUEST, outcome and exit receipt stay byte-identical.
            db.execute('UPDATE results SET record=? WHERE key=?',('{}','FULL_PF/job'));db.commit()
            assert not view._ended_incompatible_prior(job,prop)
            assert proof.call_count==3


def test_selection_owner_lookup_batches_the_live_lock_and_missing_markers(tmp_path):
    view = C.DistributedExecutor.__new__(C.DistributedExecutor)
    view.method, view.contract, view.run_dir = 'FULL_PF', 'artificial', tmp_path
    view.distributed = {}
    view.prior_run_dirs = []

    class CountingCondition(threading.Condition):
        count = 0
        def __enter__(self):
            self.count += 1
            return super().__enter__()

    view.state = types.SimpleNamespace(cv=CountingCondition(), tasks={})
    vectors = [(n, n) for n in range(1, 101)]
    route = dict(kind='hchain_scoped_q3')
    jobs = [view._allocation_job_dir('case', vector, route) for vector in vectors]
    view.store = types.SimpleNamespace(attempt_owners=lambda _: {
        jobs[0].name: {'state': 'QUEUED'}, jobs[1].name: {'state': 'CANCELLED'},
        jobs[2].name: {'state': 'CANCELLED'}})
    view.state.tasks[jobs[1]] = types.SimpleNamespace(status='QUEUED')
    view.state.tasks[jobs[3]] = types.SimpleNamespace(status='CANCELLED')
    for job, marker in ((jobs[2], 'STARTING.json'), (jobs[4], 'OUTCOME.json'), (jobs[5], 'LAUNCH.json')):
        job.mkdir(parents=True)
        (job/marker).touch()
    with patch.object(view, '_has_job_markers', wraps=view._has_job_markers) as markers:
        assert view.selection_allocation_owners('case', vectors, route=route) == {
            vectors[i] for i in (0, 1, 2, 4, 5)}
        assert view.state.cv.count == 1
        assert markers.call_count == 3
    assert view.selection_allocation_owners('case', [], route=route) == set()
