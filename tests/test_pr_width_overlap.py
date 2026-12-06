"""Explicit multi-width preparation/Q3 overlap; artificial providers/workers only."""
from contextlib import redirect_stdout
from fractions import Fraction
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'tests')]
import check_pr_width_search as F
import run_rpe_schedule_search as E


def classes(overlap,fatal=False):
    observations=dict(threads=[],waited=[],installed=[])
    class Completion(F.ArtificialCompletion):
        def complete(self,request):
            observations['threads'].append(threading.get_ident())
            step=F.KS._frac(request['design']['delta_pf'])
            if step!=Fraction(.1):
                if overlap:
                    deadline=time.monotonic()+8
                    while not list((self.root/'jobs').glob('*/*/OUTCOME.json')):
                        if time.monotonic()>deadline:raise AssertionError('Initial READY Q3 never advanced during preparation')
                        time.sleep(.005)
                    observations['waited'].append(request['method'])
                self.state['price_received']=True
            return super().complete(request)

        def install(self,context,problem,records):
            routes=super().install(context,problem,records)
            observations['installed'].append([r['configuration_id']for r in records])
            if fatal:
                for rules in routes.values():
                    for rule in rules:rule['artificial']['force_unknown']=True
            return routes

    class Driver(F.ArtificialDriver):
        def __init__(self,args):
            super().__init__(args)
            if self.state.get('overlap_fixture_seeded'):return
            self.plan()
            comp=self.completion_api()
            # Saved READY records are fixture inputs before the normal loop;
            # the changed-width records remain selected preparation requests.
            for point in self.state['points']:
                if F.KS._frac(point['requested_delta_pf'])!=Fraction(.1):continue
                record=comp.complete(point['completion_request'])
                point.update(status='REGISTERED',configuration_id=record['configuration_id'],
                    completion=dict(key=record['key'],status=record['status']))
            self.state['overlap_fixture_seeded']=True;self.save()

        def completion_api(self):
            if self.completion is None:self.completion=Completion(self.run)
            return self.completion
    return Driver,observations


def setup(root,overlap,fatal=False):
    root=Path(root);args=F.WidthSearchTests().files(root)
    spec=json.loads((root/'ROUND.json').read_text())
    spec['search_overrides']['requested_widths']={'PR_PAULI':[.1,.2],'PR_DF':[.1,.05]}
    spec['search_overrides']['lookahead']=0
    spec['executor']=dict(scheduler='concurrent',max_concurrent_jobs=2,dp_workers=1)
    spec['max_new_q3_per_method']={'PR_PAULI':2,'PR_DF':2}
    if overlap:spec['overlap_ready_batch']=True
    F.write(root/'ROUND.json',spec)
    Driver,observations=classes(overlap,fatal)
    return args,Driver,observations


def call(args,Driver):
    with redirect_stdout(io.StringIO()):return E.main(args,driver_factory=Driver)


def records(path):
    return [json.loads(line)for line in Path(path).read_text().splitlines()]


class WidthOverlap(unittest.TestCase):
    def test_storage_gate_allows_metadata_before_executor(self):
        with tempfile.TemporaryDirectory(prefix='pr-width-storage-start-') as tmp:
            args, Driver, _ = setup(tmp, True)
            args[args.index('--max-cycles')+1] = '1'
            spec_path = Path(tmp)/'ROUND.json'
            spec = json.loads(spec_path.read_bytes())
            sample = Path(tmp)/'STORAGE_USAGE_GATEWAY.json'
            spec['search_to_rule_stop'] = True
            spec['executor']['distributed'] = {'local_worker': {'storage_limit':{'parent_compute_sample':str(sample)}}}
            F.write(spec_path, spec)
            operations = []

            class StorageDriver(Driver):
                def context(self, *args, **kwargs):
                    operations.append('context')
                    return super().context(*args, **kwargs)

                def cycle_executor(self, routes, expected, problem, active_spec, budgets):
                    assert operations.index('context') < operations.index('wait') < operations.index('accepted')
                    operations.append('executor')
                    executor_spec = dict(active_spec, executor={k:v for k,v in active_spec['executor'].items()
                                                               if k != 'distributed'})
                    return super().cycle_executor(routes, expected, problem, executor_spec, budgets)

            def storage(policy):
                self.assertEqual(policy['parent_compute_sample'], str(sample))
                operations.append('accepted' if 'wait' in operations else 'wait')
                return {'accepting_new_jobs': operations[-1] == 'accepted'}

            with (patch.dict(os.environ, {'RPE_PBS_INDEPENDENT_PREPARATION':'1'}),
                  patch('trottertracks.rpe_worker_storage.parent_compute_storage_report', side_effect=storage)):
                call([*args,'--pbs-width-startup-storage-sample',str(sample)], StorageDriver)
            self.assertEqual(operations.count('executor'), 1)

    def test_width_price_refresh_releases_the_previous_wave_stop(self):
        from trottertracks.pr_candidate_completion import PreparationYield

        for request_stop in (False, True):
            with (self.subTest(request_stop=request_stop),
                  tempfile.TemporaryDirectory(prefix='pr-width-price-stop-') as tmp):
                args, Driver, _ = setup(tmp, True)
                spec_path = Path(tmp)/'ROUND.json'
                spec = json.loads(spec_path.read_bytes())
                spec['search_overrides']['exploratory_cost'] = True
                F.write(spec_path, spec)
                observed = []

                class PriceDriver(Driver):
                    def batch(self, prepare_during=False):
                        comp = self.completion_api()
                        retired_wave = threading.Event()
                        retired_wave.set()
                        comp.stop_requested = comp.metadata_stop_requested = retired_wave.is_set
                        marker = self.run/'STOP_REQUESTED.json'

                        def refresh(**_):
                            if request_stop:
                                F.write(marker, dict(reason='USER_REQUESTED_STOP'))
                            observed.append((comp.stop_requested(), comp.metadata_stop_requested()))
                            if comp.stop_requested():
                                raise PreparationYield('AVAILABLE_EVIDENCE_QUOTE')
                            # Stop after the first successful quote, before any
                            # candidate can be sent to the artificial executor.
                            F.write(marker, dict(reason='USER_REQUESTED_STOP'))

                        comp.refresh_exploratory_prices = refresh
                        return super().batch(prepare_during)

                driver = call(args, PriceDriver)
                self.assertEqual(observed, [(request_stop, request_stop)])
                self.assertEqual(driver.state['stop']['reason'], 'USER_REQUESTED_STOP')
                self.assertFalse((driver.run/'RUNTIME_ERRORS.jsonl').exists())
                self.assertFalse(list(driver.run.glob('jobs/*/*/LAUNCH.json')))

    def test_independent_pbs_width_checkpoint_preserves_exact_state(self):
        with tempfile.TemporaryDirectory(prefix='pr-width-compact-state-') as tmp:
            driver = E.WidthDriver.__new__(E.WidthDriver)
            driver.state_file = Path(tmp)/'KAPPA_STATE.json'
            driver.state = dict(points=[dict(kappa=Fraction(7, 13), status='EVALUATED')],
                                q3_launched={'PR_DF': 3}, stop=dict(reason='USER_REQUESTED_STOP'))
            driver.save()
            ordinary = driver.state_file.read_bytes()
            events = []
            driver.log = lambda **event: events.append(event)
            with (patch.dict(os.environ, {'RPE_PBS_INDEPENDENT_PREPARATION': '1'}),
                  patch.object(E, 'COMMON_CONTROLLER_SOURCE', 'controller-release')):
                driver.save_cycle_checkpoint('post_plan')
            compact = driver.state_file.read_bytes()
            self.assertLess(len(compact), len(ordinary))
            self.assertEqual(json.loads(compact), json.loads(ordinary))
            (event,) = events
            self.assertEqual((event['event'], event['stage']), ('WIDTH_STATE_CHECKPOINT_TIMING', 'post_plan'))
            self.assertAlmostEqual(event['seconds'], sum(event[k] for k in (
                'encode_seconds', 'family_metadata_seconds', 'write_seconds', 'journal_and_lock_seconds')))

    def test_independent_width_startup_keeps_preparing_and_publishes_to_the_first_selector(self):
        from contextlib import closing
        from copy import deepcopy
        import sqlite3

        with tempfile.TemporaryDirectory(prefix='pr-width-start-ready-') as tmp:
            args, Driver, _ = setup(tmp, True)
            args[args.index('--max-cycles')+1] = '1'
            spec_path = Path(tmp)/'ROUND.json'
            spec = json.loads(spec_path.read_text())
            spec['search_overrides'].update(controller_parallel=True, work_conserving_search=True)
            spec['live_ready_refill'] = True
            spec['executor']['distributed'] = {'ready_queue_waves': 2}
            spec['max_new_q3_per_method'] = dict.fromkeys(spec['methods'], 'UNLIMITED')
            F.write(spec_path, spec)
            remaining_installed = threading.Event()
            prepared = threading.Event()
            startup_launched = threading.Event()
            prepared_during_startup = threading.Event()
            late_offered_while_installing = threading.Event()
            first_selector_arrivals = []

            class StartupDriver(Driver):
                def __init__(self, args):
                    super().__init__(args)
                    owned = next(record for record in self.completion_api().state['records'].values()
                                 if record['request']['method'] == 'PR_DF')
                    cid = owned['configuration_id']
                    self.owned_request = dict(method='PR_DF', configuration_id=cid, route={},
                        expected=dict(binding_id='ARTIFICIAL_BINDING', total_configuration_id='ARTIFICIAL_TOTAL_'+cid))
                    queue = self.run/'distributed'/'QUEUE.sqlite3'
                    queue.parent.mkdir()
                    with closing(sqlite3.connect(queue)) as db, db:
                        db.execute('CREATE TABLE jobs (method TEXT, request TEXT, state TEXT, detail TEXT)')
                        db.executemany('INSERT INTO jobs VALUES (?,?,?,?)', [
                            ('PR_DF', json.dumps(self.owned_request), 'RUNNING', '{}'),
                            ('PR_DF', '{}', 'ACCEPTED', '{}'),
                            ('PREPARATION:signal', '{}', 'RUNNING', '{}'),
                        ])

                def cycle_executor(self, routes, expected, problem, active_spec, budgets):
                    if not E.startup_q3_routes_bound({'expected': expected}, routes, [self.owned_request]):
                        raise AssertionError('The inherited attempt could not be checked when opening the executor')
                    # Use the actual selector and an artificial local Q3 leaf.
                    options = {k: v for k,v in active_spec['executor'].items() if k != 'distributed'}
                    executor, optimize = super().cycle_executor(
                        routes, expected, problem, dict(active_spec,executor=options), budgets)
                    finish = executor._finished

                    def finish_first_q3(task, code, started):
                        if task.proposal['configuration_id'] == self.owned_request['configuration_id']:
                            if prepared.wait(5):
                                prepared_during_startup.set()
                        finish(task, code, started)

                    executor._finished = finish_first_q3

                    def observed(*args, **kwargs):
                        if not startup_launched.is_set():
                            startup_launched.set()
                            source = kwargs['ready_source']
                            subscribe = source.subscribe

                            def track_arrivals(*args):
                                pending, take = subscribe(*args)

                                def observed_take():
                                    arrivals, saved = take()
                                    first_selector_arrivals.extend(row['configuration_id'] for row in arrivals)
                                    if any(row['configuration_id'] == getattr(self, 'late_configuration_id', None)
                                           for row in arrivals):
                                        late_offered_while_installing.set()
                                    return arrivals, saved

                                return pending, observed_take

                            source.subscribe = track_arrivals
                        return optimize(*args, **kwargs)

                    return executor, observed

                def complete_points(self, stop_requested=None, announce_ready=None, **options):
                    def observe(method, record):
                        if method == 'PR_PAULI':
                            self.ordinary_configuration_id = record['configuration_id']
                            announce_ready(method, record)
                            prepared.set()
                        else:
                            announce_ready(method, record)

                    return super().complete_points(stop_requested=stop_requested, announce_ready=observe, **options)

                def batch(self, prepare_during=False):
                    comp = self.completion_api()
                    comp.prefetch_install_inputs = lambda *_: None
                    comp.installation_base = lambda *_: {}
                    comp.restore_cycle_installation = lambda *_: None
                    comp.capture_cycle_installation = lambda *_: {}
                    comp.install_saved_routes = lambda context, routes, **_: routes

                    def install(context, problem, candidates, previous, *, selected_routes_only=False, on_route=None):
                        if not selected_routes_only and not remaining_installed.is_set():
                            deadline = time.monotonic()+8
                            while not list(self.run.glob('jobs/PR_DF/*/LAUNCH.json')):
                                if time.monotonic() >= deadline:
                                    raise AssertionError('Initial Q3 was blocked by remaining route installation')
                                time.sleep(.01)
                            request = deepcopy(next(record['request'] for record in candidates
                                                    if record['request']['method'] == 'PR_DF'))
                            request['design']['delta_pf'] = E.O.enc(F.KS._frac(.05))
                            request['design']['kappa'] = '2'
                            comp.state['price_received'] = True
                            late = comp.complete(request)
                            self.late_configuration_id = late['configuration_id']
                            candidates = [*candidates, late]
                            routes = comp.install(context, problem, candidates)
                            cid = self.late_configuration_id
                            candidate = next(c for c in context['candidates'] if c['configuration_id'] == cid)
                            route = next(rule for rule in routes['PR_DF'] if cid in rule['configuration_ids'])
                            on_route(candidate, route, context['expected'][cid])
                            if not late_offered_while_installing.wait(5):
                                raise AssertionError('Validated route was held until the full installation returned')
                            remaining_installed.set()
                            return routes
                        return comp.install(context, problem, candidates)

                    comp.install_persisted_delta = install
                    return super().batch(prepare_during)

            with patch.dict(os.environ, {'RPE_PBS_INDEPENDENT_PREPARATION': '1'}):
                driver = call(args, StartupDriver)
            self.assertTrue(remaining_installed.is_set())
            self.assertTrue(prepared_during_startup.is_set())
            self.assertTrue(late_offered_while_installing.is_set())
            self.assertEqual(first_selector_arrivals.count(driver.late_configuration_id), 1)
            self.assertEqual(first_selector_arrivals.count(driver.ordinary_configuration_id), 1)
            requests = [json.loads(path.read_text())['configuration_id']
                        for path in driver.run.glob('jobs/*/*/REQUEST.json')]
            self.assertEqual(requests.count(driver.late_configuration_id), 1)
            self.assertEqual(requests.count(driver.ordinary_configuration_id), 1)
            self.assertEqual(sum(row['event'] == 'EXECUTOR_START'
                                 for row in records(driver.run/'PROGRESS.jsonl')), 1)
            phases = records(driver.run/'DRIVER_PROGRESS.jsonl')
            stages = [r['stage'] for r in phases if r['event'] == 'PBS_WIDTH_STARTUP_TIMING']
            self.assertLess(stages.index('ready_route_seed'), stages.index('executor'))
            self.assertLess(stages.index('executor'), stages.index('ready_route_installation'))

    def test_startup_seed_prefers_unfinished_series_without_reordering_method_routes(self):
        records = [dict(key=key, method=method, status='READY_FOR_SEARCH') for method, key in
                   [('FULL_PF', 'done-1'), ('FULL_PF', 'done-2'), ('PR_DF', 'parent'),
                    ('PR_DF', 'new'), ('TRUNCATED_PF', 'unknown')]]
        points = [
            dict(method=method, completion={'key': key}, status='EVALUATED',
                 adaptive_grid_status='FEASIBLE', promising=0, best=10, best_MSE_upper='1/4')
            for method, key in (('FULL_PF', 'done-1'), ('FULL_PF', 'done-2'), ('PR_DF', 'parent'))]
        # The PR-DF predecessor must precede its possible physical alias. An
        # unresolved or unverified series stays eligible for the early wave.
        self.assertEqual([row['key'] for row in E.startup_ready_records(records, points, Fraction(1, 2), limit=3)],
                         ['parent', 'new', 'unknown'])
        self.assertEqual(E.startup_ready_records(records, [], Fraction(1, 2), limit=3), records[:3])
        points.append(dict(points[0], best_MSE_upper='not a bound'))
        self.assertEqual(E.startup_ready_records(records, points, Fraction(1, 2), limit=1), records[:1])

    def test_initial_routes_require_the_existing_attempts_result_bindings(self):
        method, cid = 'PR_DF', 'already-owned'
        binding = dict(binding_id='saved-binding', total_configuration_id='saved-total', M=13)
        risk = {'commit': 'saved-risk-source'}
        request = dict(method=method, configuration_id=cid, expected=binding,
                       route={'horizon_risk_source': risk})
        context = {'expected': {cid: binding}}
        rule = dict(kind='artificial', configuration_ids=[cid], horizon_risk_source=risk)
        self.assertFalse(E.startup_q3_routes_bound(context, {}, [request]))
        self.assertFalse(E.startup_q3_routes_bound({'expected': {}}, {method: [rule]}, [request]))
        self.assertFalse(E.startup_q3_routes_bound(context, {method: [dict(rule, horizon_risk_source=None)]}, [request]))
        self.assertTrue(E.startup_q3_routes_bound(context, {method: [rule]}, [request]))

    def test_independent_width_startup_warms_preparation_history_during_installation(self):
        with tempfile.TemporaryDirectory(prefix='pr-width-warm-history-') as tmp:
            args, Driver, _ = setup(tmp, True)
            spec_path = Path(tmp)/'ROUND.json'
            spec = json.loads(spec_path.read_text())
            spec['search_overrides']['controller_parallel'] = True
            F.write(spec_path, spec)
            warming, installing, stopped = (threading.Event() for _ in range(3))

            class WarmDriver(Driver):
                def batch(self, prepare_during=False):
                    comp = self.completion_api()
                    if not hasattr(comp, 'prefetch_preparation_history'):
                        original_install = comp.install
                        comp.prefetch_install_inputs = lambda *_: None
                        comp.installation_base = lambda *_: {}
                        comp.restore_cycle_installation = lambda *_: None
                        comp.capture_cycle_installation = lambda *_: {}

                        def warm(*, stop_requested):
                            if warming.is_set():
                                return
                            warming.set()
                            self.assert_event(installing)
                            deadline = time.monotonic() + 5
                            while not stop_requested() and time.monotonic() < deadline:
                                time.sleep(.01)
                            if stop_requested():
                                stopped.set()

                        def install(*args):
                            if not installing.is_set():
                                self.assert_event(warming)
                                installing.set()
                            return original_install(*args)

                        comp.prefetch_preparation_history = warm
                        comp.install = install
                    return super().batch(prepare_during=prepare_during)

                @staticmethod
                def assert_event(event):
                    if not event.wait(5):
                        raise AssertionError('Preparation-history warming and route installation did not overlap')

            with patch.dict('os.environ', {'RPE_PBS_INDEPENDENT_PREPARATION': '1'}):
                call(args, WarmDriver)
            self.assertTrue(stopped.is_set())

    def test_rollover_after_ready_selector_skips_the_next_width_pass(self):
        from trottertracks.rpe_pbs_attempt_control import CONTROLLER_ROLLOVER_ENV, CONTROLLER_ROLLOVER_PROTOCOL

        with tempfile.TemporaryDirectory(prefix='pr-width-rollover-') as tmp:
            args, Driver, _ = setup(tmp, True)
            run = Path(tmp)/'run'
            original = E.K.CLI.make_executor
            selections = []

            def make_executor(*a, **kw):
                executor, optimize = original(*a, **kw)

                def select(*args, **kwargs):
                    selections.append(True)
                    result = optimize(*args, **kwargs)
                    result['PR_DF'].update(stop_reason='WORK_SLICE_YIELDED', new_calls=0)
                    result['PR_PAULI'].update(stop_reason='UNRESOLVED_SCALED_SCOPE', new_calls=0,
                                              scaled_shots=dict(scope_wait_is_replayable=True))
                    F.write(run/'STOP_REQUESTED.json',
                            dict(reason='PBS_BLOCK_HANDOFF', controller_rollover=dict(protocol=CONTROLLER_ROLLOVER_PROTOCOL)))
                    return result

                return executor, select

            with (patch.dict('os.environ', {CONTROLLER_ROLLOVER_ENV: str(run)}),
                  patch.object(E.K.CLI, 'make_executor', side_effect=make_executor)):
                driver = call(args, Driver)
            self.assertEqual(len(selections), 1)
            self.assertEqual(driver.state['stop']['reason'], 'USER_REQUESTED_STOP')
            self.assertTrue(any(row['event'] == 'WIDTH_BATCH_ROLLOVER_DEFERRED'
                                for row in records(run/'DRIVER_PROGRESS.jsonl')))
            phases = records(run/'ROUND_STAGES.jsonl')
            self.assertFalse(any(row['phase'] in ('WIDTH_SEARCH_AND_Q3', 'WIDTH_RESULT_BOUNDS') for row in phases))
            self.assertTrue(list(run.glob('jobs/*/*/OUTCOME.json')))

    def test_rollover_checkpoints_new_q3_before_deferring_the_width_report(self):
        from trottertracks.rpe_pbs_attempt_control import CONTROLLER_ROLLOVER_ENV, CONTROLLER_ROLLOVER_PROTOCOL

        with tempfile.TemporaryDirectory(prefix='pr-width-rollover-new-calls-') as tmp:
            args, Driver, _ = setup(tmp, True)
            run = Path(tmp)/'run'
            path = Path(tmp)/'ROUND.json'
            spec = json.loads(path.read_text())
            spec['max_new_q3_per_method']['PR_DF'] = 20
            F.write(path, spec)
            marker = run/'STOP_REQUESTED.json'
            pending = run/E.ROLLOVER_WIDTH_REPORT
            original = E.K.CLI.make_executor
            checkpoints = []

            class RolloverDriver(Driver):
                def save(self):
                    super().save()
                    if 'q3_launched' in self.state:
                        checkpoints.append(json.loads(self.state_file.read_bytes()))

                def save_deferred_width_report(self, result):
                    self.asserted_saved_stop = E.O.load_json(self.state_file)['stop']['reason']
                    super().save_deferred_width_report(result)

            def make_executor(*args, **kwargs):
                executor, optimize = original(*args, **kwargs)

                def select(*args, **kwargs):
                    result = optimize(*args, **kwargs)
                    result['PR_DF'].update(stop_reason='WORK_SLICE_YIELDED')
                    result['PR_PAULI'].update(stop_reason='USER_REQUESTED_STOP')
                    self.assertGreater(result['PR_DF']['new_calls'], 0)
                    F.write(marker, dict(reason='PBS_BLOCK_HANDOFF',
                                        controller_rollover=dict(protocol=CONTROLLER_ROLLOVER_PROTOCOL)))
                    return result

                return executor, select

            with (patch.dict(os.environ, {CONTROLLER_ROLLOVER_ENV: str(run)}),
                  patch.object(E.K.CLI, 'make_executor', side_effect=make_executor)):
                predecessor = call(args, RolloverDriver)
            self.assertTrue(pending.is_file())
            self.assertFalse((run/'ROUND_RESULT.json').exists())
            phases = records(run/'ROUND_STAGES.jsonl')
            self.assertTrue(any(row['phase'] == 'WIDTH_UPDATE_CANDIDATE_STATE' for row in phases))
            self.assertFalse(any(row['phase'] == 'WIDTH_RESULT_BOUNDS' for row in phases))
            state = json.loads(predecessor.state_file.read_text())
            launched = state['q3_launched']['PR_DF']
            self.assertGreater(launched, 0)
            self.assertEqual(predecessor.asserted_saved_stop, 'USER_REQUESTED_STOP')
            self.assertEqual(checkpoints, [state])
            outcomes = {path: path.read_bytes() for path in run.glob('jobs/*/*/OUTCOME.json')}
            self.assertTrue(outcomes)

            marker.unlink()
            endpoint = run/'distributed/ENDPOINT.json'
            endpoint.parent.mkdir(exist_ok=True)
            F.write(endpoint, dict(pid=os.getpid()))
            successor = E.WidthDriver.__new__(E.WidthDriver)
            successor.run, successor.spec = run, predecessor.spec
            with patch.dict(os.environ, {CONTROLLER_ROLLOVER_ENV: str(run)}):
                successor.resume_rollover_report()
                successor.finish_report()
            self.assertFalse(pending.exists())
            report = json.loads((run/'ROUND_RESULT.json').read_text())
            self.assertEqual(report['methods']['PR_DF']['stop_reason'], 'WORK_SLICE_YIELDED')
            self.assertGreater(report['methods']['PR_DF']['new_calls'], 0)
            self.assertEqual(json.loads(predecessor.state_file.read_text())['q3_launched']['PR_DF'], launched)
            self.assertEqual({path: path.read_bytes() for path in outcomes}, outcomes)

    def test_explicit_overlap_advances_ready_queue_and_keeps_late_work_same_invocation_and_budget(self):
        with tempfile.TemporaryDirectory(prefix='pr-width-overlap-')as tmp:
            args,Driver,observations=setup(tmp,True)
            checkpoints = []
            original_log = Driver.log
            original_save = Driver.save
            completed_batch_saves = []

            def save(driver):
                if 'q3_launched' in driver.state and 'stop' not in driver.state:
                    completed_batch_saves.append(driver.state['cycle'])
                return original_save(driver)

            def observe(driver, **row):
                if row['event'] in ('INPUTS_START', 'INPUTS_END'):
                    info = driver.state_file.stat()
                    checkpoints.append((row['event'], info.st_ino, info.st_mtime_ns))
                return original_log(driver, **row)
            with patch.object(Driver, 'log', observe), patch.object(Driver, 'save', save):
                d=call(args,Driver)
            self.assertTrue(checkpoints)
            self.assertEqual(checkpoints[1::2], [('INPUTS_END', inode, mtime)
                for _, inode, mtime in checkpoints[::2]])
            self.assertEqual(completed_batch_saves, [1])
            self.assertCountEqual(observations['waited'],['PR_PAULI','PR_DF'])
            self.assertTrue(any(t!=threading.get_ident()for t in observations['threads']))
            queue=records(d.run/'PROGRESS.jsonl')
            self.assertEqual(sum(e['event']=='EXECUTOR_START'for e in queue),1)
            launched=[e for e in queue if e['event']=='LAUNCH']
            self.assertEqual(len(launched),4)
            self.assertEqual(len({e['invocation']for e in launched}),1)
            for method in ('PR_PAULI','PR_DF'):
                jobs=list((d.run/'jobs'/method).glob('*/REQUEST.json'))
                self.assertEqual(len(jobs),2)
                self.assertEqual(len({json.loads(p.read_text())['configuration_id']for p in jobs}),2)
            phases=records(d.run/'ROUND_STAGES.jsonl')
            self.assertTrue(any(e['phase']=='WIDTH_READY_DURING_PREPARATION'for e in phases))
            self.assertTrue(any(e['phase']=='WIDTH_SEARCH_AND_Q3'for e in phases))
            baseline={str(p):p.read_bytes()for p in d.run.glob('jobs/*/*/LAUNCH.json')}
            calls=len(observations['threads']);call(args,Driver)
            self.assertEqual(baseline,{str(p):p.read_bytes()for p in d.run.glob('jobs/*/*/LAUNCH.json')})
            self.assertEqual(len(observations['threads']),calls)

    def test_default_off_uses_synchronous_preparation_and_no_interim_phase(self):
        with tempfile.TemporaryDirectory(prefix='pr-width-no-overlap-')as tmp:
            args,Driver,observations=setup(tmp,False);d=call(args,Driver)
            self.assertEqual(observations['waited'],[])
            self.assertTrue(all(t==threading.get_ident()for t in observations['threads']))
            self.assertFalse(any(e['phase']=='WIDTH_READY_DURING_PREPARATION'for e in records(d.run/'ROUND_STAGES.jsonl')))
            self.assertEqual(len(list(d.run.glob('jobs/*/*/LAUNCH.json'))),4)

    def test_fatal_ready_result_prevents_late_q3_and_preserves_stop_on_resume(self):
        with tempfile.TemporaryDirectory(prefix='pr-width-overlap-fatal-')as tmp:
            args,Driver,observations=setup(tmp,True,True)
            from trottertracks import pr_candidate_completion as C
            original=E.K.CLI.make_executor
            def executor(*args,**kwargs):
                ex,optimize=original(*args,**kwargs)
                def result(*a,**k):
                    value=optimize(*a,**k)
                    # V2 can retain missing-input requests even when a READY
                    # candidate returns UNKNOWN. They must not reopen work.
                    for row in value.values():
                        if row['stop_reason']=='UNKNOWN_RESULT':
                            row['input_requests']=[dict(kind='CONFIGURATION_INPUTS_MISSING',configuration_id='ARTIFICIAL_MISSING')]
                    return value
                return ex,result
            with patch.object(E.K.CLI,'make_executor',side_effect=executor),patch.object(C,'continue_selected_preparation',
                    side_effect=AssertionError('Fatal ready result must not continue preparation')):
                d=call(args,Driver)
            self.assertEqual(d.state['stop']['reason'],'V2_RESULT_REQUIRES_REVIEW')
            self.assertEqual(len(list(d.run.glob('jobs/*/*/LAUNCH.json'))),2)
            self.assertFalse(any(e['phase']=='WIDTH_SEARCH_AND_Q3'for e in records(d.run/'ROUND_STAGES.jsonl')))
            before=len(observations['threads']);call(args,Driver)
            self.assertEqual(before,len(observations['threads']))
            self.assertEqual(len(list(d.run.glob('jobs/*/*/LAUNCH.json'))),2)


if __name__=='__main__':unittest.main(verbosity=2)


def test_width_plan_reconstructs_base_context_in_background_without_second_selection():
    from types import SimpleNamespace
    from threading import Event
    started=Event();planned=Event()
    fixture=SimpleNamespace(widths={}, batch_problem=lambda:{'fixed':'problem'},saved_catalog=lambda p:None)
    def context(problem):
        started.set();assert planned.wait(2);return {'context':problem}
    def plan():
        assert started.wait(2);planned.set();return ['one'],{'report':1}
    fixture.context=context;fixture.plan=plan
    assert E.WidthDriver.plan_with_base_context(fixture)==(['one'],{'report':1})
    assert fixture._prepared_base_context==({'fixed':'problem'},{'context':{'fixed':'problem'}})


def test_adaptive_plan_overlaps_only_fixed_metadata_and_finishes_after_selection():
    from copy import deepcopy
    from types import SimpleNamespace
    from threading import Event
    started=Event();planned=Event()
    problem={'methods':{'FULL_PF':{'adaptive_kappa_selected':{}}}}
    base={'fixed':'context'}
    fixture=SimpleNamespace(widths={'FULL_PF':[]},methods=['FULL_PF'],
                            wide_for=lambda m:{'adaptive_absolute_kappa':True},
                            batch_problem=lambda:deepcopy(problem),saved_catalog=lambda p:'catalog')
    def prepare(root, before, methods, *, saved_catalog):
        assert before['methods']['FULL_PF']['adaptive_kappa_selected']=={}
        assert methods==['FULL_PF'] and saved_catalog=='catalog'
        started.set();assert planned.wait(5)
        return base
    def plan():
        assert started.wait(5)
        problem['methods']['FULL_PF']['adaptive_kappa_selected']={'new':['1']}
        planned.set()
        return ['one'],{'report':1}
    def context(after, *, pre_scope):
        assert after==problem and pre_scope is base and planned.is_set()
        return {'context':after}
    fixture.context=context;fixture.plan=plan
    with patch.object(E.O,'prepare_base_context',side_effect=prepare) as build:
        assert E.WidthDriver.plan_with_base_context(fixture)==(['one'],{'report':1})
        assert build.call_count==1
    assert fixture._prepared_base_context==(problem,{'context':problem})
    assert fixture.plan_timing['base_context_overlapped']
