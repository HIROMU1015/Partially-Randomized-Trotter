"""Operational clocks and joins only; no molecular data, circuits or real Q3."""
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from trottertracks import rpe_q3_timing as T


class TimingTests(unittest.TestCase):
    def test_priority_refresh_retries_after_thread_start_failure(self):
        index = T.Q3PriorityTimings(Path('unused'), Path('unused'), class_only=True)
        old, updated = {'old': {1: 2}}, {'new': {1: 3}}
        index.observations = old
        with patch.object(T.time, 'monotonic', return_value=100), \
                patch.object(T.Thread, 'start', side_effect=RuntimeError("can't start new thread")) as start:
            index.refresh(background=True)
            index.refresh(background=True)
            self.assertEqual(start.call_count, 1)
        self.assertIs(index.observations, old)
        self.assertFalse(index.refreshing)
        with patch.object(T.time, 'monotonic', return_value=131), \
                patch('trottertracks.rpe_host_profiles.q3_timing_seconds', return_value=updated):
            index.refresh()
        self.assertIs(index.observations, updated)

    def test_background_priority_refresh_keeps_previous_advice_available(self):
        from trottertracks.rpe_host_profiles import q3_cpu_measurement_key

        profile = dict(host_id='local', root='/worker', interpreter='/python', dp_workers=3, task_cpu_count=4)
        request = dict(method='FULL_PF', route=dict(kind='hchain_scoped_q3', view_commit='view',
                       binding=dict(system='H6')), optimizer_source='source', N_X=[2, 2], N_Y=[2, 2])
        larger = dict(request, N_X=[2, 2, 2], N_Y=[2, 2, 2])
        family = q3_cpu_measurement_key(request, profile, timing_family=True)
        cells = T._count_table_workload(request)['count_table_cells']
        entered, release, finished = (threading.Event() for _ in range(3))
        old = {(family, 4): [(cells, 12., 1.)]}
        updated = {(family, 4): [(cells, 40., 1.)]}

        def load(_db, _history):
            entered.set()
            self.assertTrue(release.wait(3))
            return updated

        with tempfile.TemporaryDirectory() as d:
            index = T.Q3PriorityTimings(d, Path(d) / 'history.sqlite3')
            index.queue.parent.mkdir()
            index.queue.touch()
            index.observations = old
            refresh = index._refresh

            def observe_refresh():
                try:
                    refresh()
                finally:
                    finished.set()

            with patch.object(index, '_refresh', side_effect=observe_refresh) as refresh_call, \
                    patch.object(T._ForecastObservationIndex, 'update', side_effect=load):
                index.refresh(background=True)
                try:
                    self.assertTrue(entered.wait(2))
                    index.refresh(background=True)
                    self.assertEqual(refresh_call.call_count, 1)
                    previous = index.snapshot_estimator()
                    self.assertEqual(previous(request, profile), 12.)
                    self.assertIs(index.snapshot_estimator(), previous)
                finally:
                    release.set()
                    self.assertTrue(finished.wait(3))

            current = index.snapshot_estimator()
            self.assertIsNot(current, previous)
            self.assertEqual(current(request, profile), 40.)
            self.assertEqual(previous(request, profile), 12.)
            self.assertEqual(previous(larger, profile), 18.)
            self.assertEqual(current(larger, profile), 60.)

    def test_balanced_horizons_keep_k_order_and_prefer_smaller_k_for_close_times(self):
        def candidate(M, k, shots, seconds):
            return dict(cost=shots, vector=(shots, shots) * (M + 1), seconds=seconds,
                        origin=dict(kind='RPE_SCALED_SHOTS_V1', balance_horizon_q3=True, M=M,
                                    aliases=[dict(kind='GRID', k=k, divisor=4)]))

        heavy = candidate(8, 19, 100, 9000)
        short = candidate(9, 11, 20, 480)
        shorter_k = candidate(9, 10, 18, 520)
        similar_smaller_M = candidate(7, 16, 21, 550)
        candidates = [heavy, short, shorter_k, similar_smaller_M]
        order = list(T.balance_q3_horizons(candidates, lambda row: row, estimate=lambda row: row['seconds']))
        self.assertEqual(order, [shorter_k, short, similar_smaller_M, heavy])

        unseen = candidate(6, 3, 10, None)
        order = list(T.balance_q3_horizons([heavy, unseen], lambda row: row,
                                           estimate=lambda row: row['seconds']))
        self.assertEqual(order, [unseen, heavy])

    def test_forecast_uses_compatible_timing_before_assignment_across_horizons(self):
        from contextlib import closing
        from trottertracks.rpe_host_profiles import (
            initialize_q3_cpu_history, q3_cpu_measurement_key, record_q3_cpu_samples,
        )

        profile = dict(host_id='local', root='/worker', interpreter='/python', dp_workers=3, task_cpu_count=4)
        route = dict(kind='hchain_scoped_q3', view_commit='view', binding=dict(system='H2'))

        def request(rounds):
            return dict(method='FULL_PF', route=route, optimizer_source='source',
                        N_X=[2]*rounds, N_Y=[2]*rounds, origin=dict(M=rounds-1))

        with tempfile.TemporaryDirectory() as d:
            directory = Path(d) / 'distributed'
            directory.mkdir()
            history = directory / 'Q3_CPU.node.sqlite3'
            initialize_q3_cpu_history(history)
            cases = [
                ('reference', request(2), profile, 'ACCEPTED', 1, 12, 30.0),
                ('future', request(3), profile, 'ACCEPTED', 20, 25, 99.0),
                ('wrong_cpu', request(3), dict(profile, dp_workers=1, task_cpu_count=2), 'ACCEPTED', 2, 14, 500.0),
                ('target', request(3), profile, 'RUNNING', 19, None, None),
                ('queued', request(3), profile, 'QUEUED', None, None, None),
            ]
            samples = []
            with closing(sqlite3.connect(directory / 'QUEUE.sqlite3')) as db, db:
                db.execute("""CREATE TABLE jobs (job_id TEXT PRIMARY KEY, method TEXT, request TEXT,
                    eligibility TEXT, state TEXT, host_id TEXT, enqueued_epoch REAL,
                    assigned_epoch REAL, completed_epoch REAL)""")
                for job, q, runtime, state, assigned, completed, seconds in cases:
                    db.execute('INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?)',
                               (job, q['method'], json.dumps(q), json.dumps(dict(execution_profiles={'local': runtime})),
                                state, 'local' if assigned else None, assigned or 1, assigned, completed))
                    if completed:
                        samples.append(dict(key=q3_cpu_measurement_key(q, runtime),
                            timing_class=q3_cpu_measurement_key(q, runtime, timing_class=True),
                            job_id=job, task_cpu_count=runtime['task_cpu_count'],
                            dp_workers=runtime['dp_workers'], wall_seconds=seconds))
            record_q3_cpu_samples(history, samples)

            forecast = T.forecast_q3_queue(d, job_ids=('target', 'queued', 'missing'))
            priority = T.Q3PriorityTimings(d, history)
            priority.refresh()
            self.assertEqual(priority.estimate(request(3), profile), 99.0)
            self.assertEqual(priority.estimate(request(3), dict(profile, dp_workers=1, task_cpu_count=2)), 500.0)
            self.assertIsNone(priority.estimate(dict(request(3), optimizer_source='different'), profile))
        estimates = {row['job_id']: row for row in forecast['jobs']}
        target, queued = estimates['target'], estimates['queued']
        self.assertEqual(forecast['missing_job_ids'], ['missing'])
        self.assertEqual(target['workload']['count_table_cells'], 27)
        estimate, = target['estimates']
        self.assertEqual((estimate['basis'], estimate['seconds'], estimate['sample_count']),
                         ('CELL_SCALED_EXTRAPOLATION', 45.0, 1))
        self.assertEqual(estimate['reference_sizes'], [18])
        estimate, = queued['estimates']
        self.assertEqual((estimate['basis'], estimate['seconds'], estimate['sample_count']),
                         ('MEASURED_SIZE', 99.0, 1))

    def test_incremental_forecast_index_matches_full_rebuild_and_decodes_each_request_once(self):
        from contextlib import closing
        from trottertracks.rpe_host_profiles import (
            initialize_q3_cpu_history, q3_cpu_measurement_key, record_q3_cpu_samples,
        )

        profile = dict(host_id='local', root='/worker', interpreter='/python', dp_workers=3, task_cpu_count=4)
        narrow = dict(profile, dp_workers=1, task_cpu_count=2)
        route = dict(kind='hchain_scoped_q3', view_commit='view', binding=dict(system='H2'))

        def request(rounds, source='source'):
            return dict(method='FULL_PF', route=route, optimizer_source=source,
                        N_X=[2]*rounds, N_Y=[2]*rounds, origin=dict(M=rounds-1))

        def sample(job, q, runtime, seconds):
            return dict(key=q3_cpu_measurement_key(q, runtime),
                        timing_class=q3_cpu_measurement_key(q, runtime, timing_class=True),
                        job_id=job, task_cpu_count=runtime['task_cpu_count'],
                        dp_workers=runtime['dp_workers'], wall_seconds=seconds)

        def normalized(observations):
            return {key: sorted(values) for key, values in observations.items() if values}

        with tempfile.TemporaryDirectory() as d:
            directory = Path(d) / 'distributed'
            directory.mkdir()
            history = directory / 'Q3_CPU.node.sqlite3'
            initialize_q3_cpu_history(history)
            queue = directory / 'QUEUE.sqlite3'
            with closing(sqlite3.connect(queue)) as db, db:
                db.execute("""CREATE TABLE jobs (job_id TEXT PRIMARY KEY, method TEXT, request TEXT,
                    eligibility TEXT, state TEXT, host_id TEXT, enqueued_epoch REAL,
                    assigned_epoch REAL, completed_epoch REAL)""")

            def add(job, q, runtime, state, completed):
                with closing(sqlite3.connect(queue)) as db, db:
                    db.execute('INSERT OR REPLACE INTO jobs VALUES (?,?,?,?,?,?,?,?,?)',
                               (job, q['method'], json.dumps(q),
                                json.dumps(dict(execution_profiles={'local': runtime})),
                                state, 'local', 1, 1, completed))

            def check(index):
                with closing(sqlite3.connect(queue.as_uri() + '?mode=ro', uri=True)) as db:
                    full = normalized(T._q3_forecast_observations(db, history))
                    incremental = normalized(index.update(db, history))
                self.assertEqual(incremental, full)
                return full

            index = T._ForecastObservationIndex()
            add('a', request(2), profile, 'ACCEPTED', 10)
            add('b', request(3), profile, 'ACCEPTED', 11)
            add('narrow', request(3), narrow, 'ACCEPTED', 12)
            add('late', request(3), profile, 'RUNNING', None)
            record_q3_cpu_samples(history, [
                sample('a', request(2), profile, 30.), sample('b', request(3), profile, 90.),
                sample('narrow', request(3), narrow, 400.),
                # a timing whose queue row is not accepted yet, and one of
                # another queue that shares this node history
                sample('late', request(3), profile, 70.),
                sample('elsewhere', request(3), profile, 5.)])
            first = check(index)
            self.assertEqual(sum(map(len, first.values())), 3)
            observations = index.samples
            # Nothing new: no request is decoded and the snapshot object stays.
            with patch.object(T, '_q3_forecast_sample', side_effect=AssertionError('request decoded again')):
                with closing(sqlite3.connect(queue.as_uri() + '?mode=ro', uri=True)) as db:
                    self.assertIs(index.update(db, history), observations)
            # The pending timing is read once its job is accepted; a new
            # timing of an unrelated source is filtered like the full scan.
            add('late', request(3), profile, 'ACCEPTED', 13)
            add('other', request(3, 'different'), profile, 'ACCEPTED', 14)
            record_q3_cpu_samples(history, [sample('other', request(3, 'different'), profile, 50.)])
            decoded = []
            original = T._q3_forecast_sample

            def counted(*args, **kwargs):
                decoded.append(args[0])
                return original(*args, **kwargs)

            with patch.object(T, '_q3_forecast_sample', side_effect=counted):
                second = check(index)
            self.assertEqual(len(decoded), 2 + 5)  # the incremental index read only late/other
            self.assertIsNot(index.samples, observations)
            self.assertEqual(sum(map(len, second.values())), 5)
            self.assertEqual(normalized(observations), first)  # the earlier snapshot is unchanged

            priority = T.Q3PriorityTimings(d, history)
            priority.refresh()
            self.assertEqual(normalized(priority.observations), second)
            self.assertEqual(priority.estimate(request(3), profile), 80.0)

    def test_single_horizon_class_priority_does_not_open_request_history(self):
        from trottertracks.rpe_host_profiles import (
            initialize_q3_cpu_history, q3_cpu_measurement_key, record_q3_cpu_samples,
        )
        profile = dict(host_id='local', root='/worker', interpreter='/python',
                       dp_workers=3, task_cpu_count=4)
        request = dict(method='FULL_PF', route=dict(kind='hchain_scoped_q3',
                       view_commit='view', binding=dict(system='H6')),
                       optimizer_source='source', N_X=[2]*13, N_Y=[2]*13, origin=dict(M=12))
        with tempfile.TemporaryDirectory() as d:
            history=Path(d)/'history.sqlite3'
            initialize_q3_cpu_history(history)
            record_q3_cpu_samples(history,[dict(key=q3_cpu_measurement_key(request,profile),
                timing_class=q3_cpu_measurement_key(request,profile,timing_class=True),
                job_id=str(i),task_cpu_count=4,dp_workers=3,wall_seconds=seconds)
                for i,seconds in enumerate((8.,12.))])
            priority=T.Q3PriorityTimings(d,history,class_only=True)
            priority.refresh()
            self.assertFalse(priority.queue.exists())
            self.assertEqual(priority.estimate(request,profile),10.)
            self.assertIsNone(priority.estimate(dict(request,optimizer_source='other'),profile))
            self.assertIsNone(priority.estimate(request,dict(profile,task_cpu_count=2,dp_workers=1)))

    def fixture(self, directory, worker_clock='worker:boot', worker_offset=1000000):
        run=Path(directory);job='job';attempt='attempt'
        def event(name,t,**kw):return dict(event=name,monotonic=t,clock_id='central:boot',invocation='run',**kw)
        rows=[event('ENQUEUE',0,job=job),
              event('QUEUE_WAIT_STATE',0,reasons={job:'ALL_ELIGIBLE_SLOTS_BUSY'}),
              event('QUEUE_WAIT_STATE',2,reasons={job:'DISPATCH_READINESS_OR_POLL_WAIT'}),
              event('LAUNCH',3,job=job,attempt_id=attempt,host_id='remote',method='PR_DF',configuration='config',queue_wait_seconds=3),
              event('DEPENDENCY_WAIT_START',4,job=job,method='PR_DF'),
              event('RESULT_RECEIVED',12,job=job,attempt_id=attempt,host_id='remote',method='PR_DF'),
              event('TRANSFER_COMPLETE',12.2,job=job,method='PR_DF',transfer_seconds=.2),
              event('DEPENDENCY_WAIT_END',12.3,job=job,method='PR_DF'),
              event('ADOPT',12.4,job=job,method='PR_DF',configuration='config'),
              event('SEARCH_ADOPT',12.5,job=job,attempt_id=attempt,host_id='remote',method='PR_DF',configuration='config')]
        (run/'PROGRESS.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in rows))
        folder=run/'jobs/PR_DF/job';folder.mkdir(parents=True)
        (folder/'LAUNCH.json').write_text(json.dumps(dict(attempt_id=attempt,host_id='remote')))
        body=[dict(event='Q3_BODY_START',monotonic=worker_offset+5,clock_id=worker_clock,call_id='body'),
              dict(event='Q3_BODY_END',monotonic=worker_offset+11,clock_id=worker_clock,call_id='body',completed=True)]
        (folder/'Q3_BODY_TIMING.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in body))
        return run

    def test_cross_host_skew_never_subtracted(self):
        with tempfile.TemporaryDirectory()as d:
            result=T.summarize(self.fixture(d));r=result['rows'][0]
            self.assertEqual(r['Q3_body_seconds'],6)
            self.assertEqual(r['B_assignment_to_Q3_body']['kind'],'BOUNDED')
            self.assertEqual(r['B_assignment_to_Q3_body']['upper_seconds'],3)
            self.assertEqual(r['C_Q3_body_to_controller_receive']['upper_seconds'],3)
            self.assertAlmostEqual(r['D_receive_to_search_adopt_seconds'],.5)
            self.assertAlmostEqual(result['D_while_optimizer_waiting_union_seconds'],.3)
            self.assertEqual(result['queue_wait_observed_union_by_reason']['ALL_ELIGIBLE_SLOTS_BUSY'],2)

    def test_same_host_direct_body_times(self):
        with tempfile.TemporaryDirectory()as d:
            r=T.summarize(self.fixture(d,worker_clock='central:boot',worker_offset=0))['rows'][0]
            self.assertEqual(r['B_assignment_to_Q3_body']['seconds'],2)
            self.assertEqual(r['C_Q3_body_to_controller_receive']['seconds'],1)

    def test_reboot_domains_cannot_pair(self):
        self.assertIsNone(T.delta(dict(clock_id='host:boot1',monotonic=2),dict(clock_id='host:boot2',monotonic=5)))

    def test_host_wait_seconds_include_empty_queues_and_skip_missing_observations(self):
        def snapshot(t, hosts, clock='node:boot', invocation='first'):
            return dict(event='QUEUE_WAIT_STATE', monotonic=t, clock_id=clock,
                        invocation=invocation, hosts=hosts, reasons={})

        empty = dict(idle_reason='CANDIDATE_SHORTAGE')
        preparing = dict(idle_reason='PREPARATION_WAIT')
        older_worker = dict(capacity_wait='NO_READY_DEMAND', cpu_supply={'available_cpu': 2})
        busy_worker = dict(capacity_wait='NO_READY_DEMAND', cpu_supply={'available_cpu': 0})
        rows = [
            snapshot(0, {'local': empty, 'peer': older_worker, 'busy': busy_worker}),
            snapshot(12, {'local': preparing, 'peer': {}, 'busy': busy_worker}),
            snapshot(15, {'local': {}, 'peer': empty}),
            snapshot(18, {'local': empty}),  # peer disappears
            snapshot(90, {'local': empty}),  # observer stalled
            snapshot(103, {'local': preparing}, clock='node:other'),  # clock changed
            snapshot(106, {'local': empty}, clock='node:other', invocation='second'),
            snapshot(110, {'local': {}}, clock='node:other', invocation='second'),
        ]
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run/'PROGRESS.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
            result = T.summarize(run)
        self.assertEqual(result['host_dispatch_wait_observed_seconds_by_reason'], {
            'local': {'CANDIDATE_SHORTAGE': 16., 'PREPARATION_WAIT': 3.},
            'peer': {'NO_READY_DEMAND': 12.},
        })
        self.assertEqual(result['queue_wait_observed_union_by_reason'], {})

    def test_summed_wait_is_not_elapsed_union(self):
        self.assertEqual(T.union_seconds([('c',1,4),('c',2,5)]),4)
        self.assertEqual(T.union_seconds([('c1',1,4),('c2',2,5)]),6)

    def test_artifact_other_attempt_is_rejected(self):
        with tempfile.TemporaryDirectory()as d:
            run=self.fixture(d)
            (run/'jobs/PR_DF/job/LAUNCH.json').write_text(json.dumps(dict(host_id='remote',attempt_id='different')))
            r=T.summarize(run)['rows'][0]
            self.assertFalse(r['artifact_attempt_matches']);self.assertIsNone(r['Q3_body_seconds'])

    def test_duplicate_transfer_uses_first_receipt(self):
        with tempfile.TemporaryDirectory()as d:
            run=self.fixture(d)
            with(run/'PROGRESS.jsonl').open('a')as f:
                f.write(json.dumps(dict(event='RESULT_RECEIVED',job='job',attempt_id='attempt',host_id='remote',method='PR_DF',clock_id='central:boot',monotonic=100,invocation='run'))+'\n')
            self.assertAlmostEqual(T.summarize(run)['rows'][0]['D_receive_to_search_adopt_seconds'],.5)

    def test_body_observation_keeps_value_and_exception(self):
        class Accelerator:
            def __call__(self,x):
                if x<0:raise ValueError('unchanged')
                return x*7
        original=Accelerator.__call__
        with tempfile.TemporaryDirectory()as d:
            with T.body_context(SimpleNamespace(Accelerator=Accelerator),d):
                self.assertEqual(Accelerator()(4),28)
                with self.assertRaisesRegex(ValueError,'unchanged'):Accelerator()(-1)
            events=T.read_lines(Path(d)/'Q3_BODY_TIMING.jsonl')
            self.assertEqual([r['event']for r in events],['Q3_BODY_START','Q3_BODY_END']*2)
            self.assertFalse(events[-1]['completed'])
        self.assertIs(Accelerator.__call__,original)

    def test_observation_reuses_optional_host_admission_when_integrated(self):
        from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
        from trottertracks.rpe_q3_store import JobStore
        with tempfile.TemporaryDirectory()as d:
            store=JobStore(Path(d)/'queue.sqlite3')
            store.reserve('PR_DF','job',{'route':{'kind':'artificial'}},1,True)
            ex=DistributedExecutor.__new__(DistributedExecutor)
            ex.store=store;ex.distributed={'required_hosts':['server2','optional-wsl']}
            ex.hosts={'server2':{'capacity':1,'slots':1}}
            ex.state=SimpleNamespace(tasks={Path('job'):SimpleNamespace(status='QUEUED',job=Path('job'),rule={'kind':'artificial'})},active=0)
            ex.capacity=2;logs=[];ex.log=lambda **row:logs.append(row)
            accepting=[True]
            ex._host_admission_policy=lambda:({'hosts':{}},None)
            ex._host_admission=lambda h,p,e:dict(optional=h=='optional-wsl',accepting=accepting[0],max_slots=None)
            # Exercise the observation body directly: the daemon wrapper now
            # runs asynchronously and has its own lifecycle regression tests.
            ex._report_queue_snapshot()
            self.assertEqual(logs[-1]['reasons']['job'],'DISPATCH_READINESS_OR_POLL_WAIT')
            accepting[0]=False;ex._report_queue_snapshot()
            self.assertEqual(logs[-1]['reasons']['job'],'HOST_ADMISSION_HOLD')

    def test_saved_three_hosts_have_missing_body_not_fake_compute(self):
        timeline=ROOT/'docs/research/rpe_distributed_q3/checks/REAL_THREE_HOST_TIMELINE.jsonl'
        r=T.summarize(ROOT,timeline=timeline)
        self.assertEqual(r['attempts'],18)
        self.assertEqual({h:v['count']for h,v in r['by_host'].items()},{'server2':11,'server1':2,'local':5})
        self.assertEqual(r['missing_counts']['Q3_body_seconds'],18)
        self.assertEqual(r['missing_counts']['D_receive_to_search_adopt_seconds'],0)
        self.assertEqual(r['queue_wait_state_observations'],0)
        self.assertTrue(all(v['receive_boundary']=='LEGACY_VALIDATED_PERSISTED_RESULT'for v in r['rows']))


if __name__=='__main__':unittest.main()
