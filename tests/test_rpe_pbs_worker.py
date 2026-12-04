"""Synthetic checks of PBS allocation boundaries and durable communication only."""
import base64
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from trottertracks import rpe_pbs_worker as P


def profile():
    return dict(host_id='pbs-artificial', root=str(ROOT), work_dir='/tmp/unlaunched',
                interpreter=sys.executable, route_views={}, dp_workers=2,
                slot_policy=dict(mode='auto', initial_slots=1),
                pbs=dict(worker_source='ARTIFICIAL', library_threads=2,
                         minimum_task_seconds=5, drain_seconds=2))


def allocation():
    return dict(job_id='41.prism', ncpus=8, memory_bytes=8*1024**3,
                walltime_seconds=180, select_nodes=1)


class AllocationTests(unittest.TestCase):
    def test_untimed_local_reservation_accepts_fixed_signal_without_an_estimate(self):
        from trottertracks.rpe_pbs import fits_local_pbs_request
        signal = dict(route=dict(kind='preparation'),
                      preparation=dict(stage='signal', provider='PF_SIGNALS', source=dict(commit='fixed')))
        horizon = dict(deadline=None, host='pbs-0', minimum_task_seconds=60,
                       rules=dict(preparation_task_seconds=[], drain_seconds=30))
        with patch.object(P.time, 'monotonic', return_value=100):
            assert fits_local_pbs_request(signal, horizon)
            assert not fits_local_pbs_request(signal, dict(horizon, deadline=1000))
            horizon['rules']['preparation_task_seconds'].append(dict(
                stage='signal', provider='PF_SIGNALS', source='fixed', seconds=120))
            assert not fits_local_pbs_request(signal, dict(horizon, deadline=249))
            assert fits_local_pbs_request(signal, dict(horizon, deadline=250))

    def test_legacy_session_fallback_does_not_limit_independent_untimed_reservation(self):
        from trottertracks import rpe_pbs
        p = profile()
        p['pbs']['offline_common_controller'] = True
        old = dict(allocation(), allocation_source='PBS_QSTAT_RESOURCE_LIST',
                   walltime_source='WORKER_SESSION_REQUEST', physical_walltime_seconds=None,
                   walltime_seconds=86400, remaining_seconds=12589)
        saved = old.copy()
        with patch.object(P.time, 'monotonic', return_value=100):
            self.assertIsNone(P.allocation_deadline(p, old))
            horizon = dict(deadline=P.allocation_deadline(p, old), host='pbs-artificial',
                           rules={}, minimum_task_seconds=21600)
            request = dict(route=dict(kind='artificial'))
            self.assertTrue(rpe_pbs.fits_local_pbs_request(request, horizon))
            for finite in (dict(old, physical_walltime_seconds=86400),
                           dict(old, walltime_source='PBS_QSTAT_RESOURCE_LIST'),
                           {k:v for k,v in old.items() if k!='physical_walltime_seconds'}):
                horizon['deadline'] = P.allocation_deadline(p, finite)
                self.assertEqual(horizon['deadline'], 12689)
                self.assertFalse(rpe_pbs.fits_local_pbs_request(request, horizon))
            self.assertEqual(P.allocation_deadline(profile(), old), 12689)
            self.assertIsNone(P.allocation_deadline(p, dict(allocation(), walltime_seconds=None)))
        self.assertEqual(old, saved)

    def test_both_worker_entrypoints_use_effective_deadline_without_editing_receipt(self):
        from trottertracks import _pipeline_pbs_q3_worker as transport
        with patch.dict(sys.modules, {'trottertracks._collection_q3_worker': transport}):
            from trottertracks import _pipeline_pbs_worker as pipeline
        for module in (P, pipeline):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as directory:
                folder = Path(directory)
                p = profile()
                p['pbs'].update(offline_common_controller=True, allocation_dir=directory)
                receipt = dict(allocation(), allocation_source='PBS_QSTAT_RESOURCE_LIST',
                               walltime_source='WORKER_SESSION_REQUEST', physical_walltime_seconds=None,
                               walltime_seconds=86400, remaining_seconds=86400)
                P.atomic(folder/'PROFILE.json', p)
                P.atomic(folder/'ALLOCATION.json', receipt)
                before = (folder/'ALLOCATION.json').read_bytes()
                resources = dict(actual=receipt, library_threads=1)
                with (patch.object(module, 'fixed_worker', return_value={}),
                      patch.object(module, 'allocation_profile', return_value=(p, resources)) as bind,
                      patch.object(module, 'check_runtime_profile', return_value={'status':'PASS'}),
                      patch.object(module, 'AllocationWorker') as worker,
                      patch.object(module.signal, 'signal'), patch.dict(os.environ, {})):
                    self.assertEqual(module.run(folder/'PROFILE.json'), 0)
                self.assertEqual(bind.call_args.args[1], receipt)
                self.assertIsNone(worker.call_args.kwargs['deadline'])
                worker.return_value.run_allocation.assert_called_once_with()
                self.assertEqual((folder/'ALLOCATION.json').read_bytes(), before)

    def test_actual_pbs_bound_wins_over_machine_cpu_and_nodefile(self):
        p = profile()
        p['route_profiles'] = [dict(profile=dict(dp_workers=3))]
        result, resources = P.allocation_profile(p, allocation(),
            environ=dict(PBS_JOBID='41.prism', PBS_NP='96'),
            snapshot=dict(allowed_cpu_count=96, allowed_memory_bytes=2**40))
        self.assertEqual(resources['cpu_count'], 8)
        self.assertEqual(resources['task_cpu_count'], 6)
        self.assertEqual(result['slot_policy']['max_slots'], 1)
        self.assertEqual(result['route_profiles'][0]['profile']['dp_workers'], 3)
        self.assertEqual(p['slot_policy'], dict(mode='auto', initial_slots=1))

    def test_cpu_memory_and_compiler_footprint_share_one_bound(self):
        p = profile()
        p['preparation_profiles'] = [dict(stage='compile', profile=dict(task_cpu_count=3))]
        p['pbs']['task_memory_bytes'] = 3*1024**3
        result, resources = P.allocation_profile(p, allocation(),
            environ=dict(PBS_JOBID='41.prism'),
            snapshot=dict(allowed_cpu_count=6, allowed_memory_bytes=4*1024**3))
        self.assertEqual(result['slot_policy']['max_slots'], 1)
        self.assertEqual(resources['memory_bytes'], 4*1024**3)
        self.assertTrue(resources['one_shared_slot_pool'])
        p['pbs']['task_memory_bytes'] = 20*1024**3
        with self.assertRaisesRegex(ValueError, 'memory footprint'):
            P.allocation_profile(p, allocation(), environ=dict(PBS_JOBID='41.prism'), snapshot={})

    def test_job_identity_single_node_and_oversized_dp_rejected(self):
        with self.assertRaisesRegex(ValueError, 'PBS_JOBID'):
            P.allocation_profile(profile(), allocation(), environ={})
        multi = dict(allocation(), select_nodes=2)
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            P.allocation_profile(profile(), multi, environ=dict(PBS_JOBID='41.prism'))
        small = dict(allocation(), ncpus=2)
        with self.assertRaisesRegex(ValueError, 'CPU footprint'):
            P.allocation_profile(profile(), small, environ=dict(PBS_JOBID='41.prism'), snapshot={})


class SpoolTests(unittest.TestCase):
    def test_backfill_accepts_controller_measurement_without_local_samples(self):
        from trottertracks import _pipeline_pbs_q3_worker as transport
        with patch.dict(sys.modules, {'trottertracks._collection_q3_worker': transport}):
            from trottertracks import _pipeline_pbs_worker as pipeline

        gib = 1024**3
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            worker = object.__new__(pipeline.AllocationWorker)
            worker.profile = dict(pbs={})
            worker.memory_backfill = True
            worker.memory_history = {}
            worker.records, worker.launch_tracking = {}, set()
            worker.slots = 2
            worker.pbs_resources = dict(cpu_count=96, memory_bytes=350*gib)
            worker.drain_seconds = 0
            worker.resource_report = {}
            worker.control = lambda: {}
            worker.accepting = lambda: True
            worker.remaining = lambda: 600
            launched = []

            def launch(attempt):
                launched.append(attempt.name)
                pipeline.atomic(attempt/'WORKER_STATE.json', dict(state='TRANSFERRED'))

            worker._launch = launch

            def add_attempt(name, order, memory, *, state='ASSIGNED', measured=False, candidate=None):
                attempt = root/name
                attempt.mkdir()
                resources = dict(cpu=8, memory_bytes=memory*gib, standby=False, order=order, seconds=1)
                if measured:
                    resources['q3_memory_measured'] = True
                worker.records[attempt] = dict(request=dict(configuration_id=candidate or name),
                                               pbs_launch_resources=resources)
                worker.launch_tracking.add(attempt)
                pipeline.atomic(attempt/'WORKER_STATE.json', dict(state=state))
                return attempt

            active = add_attempt('active', 0, 215, state='RUNNING')
            add_attempt('head', 1, 160)
            add_attempt('default-small', 2, 4)
            add_attempt('measured-too-large', 3, 135, measured=True)
            add_attempt('same-candidate', 4, 4, measured=True, candidate='head')
            add_attempt('measured-small', 5, 4, measured=True)
            add_attempt('another-measured-small', 6, 4, measured=True)

            with patch.object(pipeline, 'event'):
                worker._launch_buffered()
                worker._launch_buffered()
                self.assertEqual(launched, ['measured-small'])
                pipeline.atomic(active/'WORKER_STATE.json', dict(state='TRANSFERRED'))
                worker._launch_buffered()
                self.assertEqual(launched[:2], ['measured-small', 'head'])

    def test_q3_backfill_reuses_distinct_completed_samples_and_leaves_head_room(self):
        from trottertracks import _pipeline_pbs_q3_worker as transport
        with patch.dict(sys.modules, {'trottertracks._collection_q3_worker': transport}):
            from trottertracks import _pipeline_pbs_worker as pipeline

        gib = 1024**3
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            worker = object.__new__(pipeline.AllocationWorker)
            worker.profile = dict(pbs={})
            worker.memory_backfill = True
            worker.memory_history_path = root/'Q3_MEMORY_HISTORY.json'
            worker.memory_history, worker.memory_checked = {}, set()
            worker.records, worker.launch_tracking = {}, set()
            worker.slots = 1
            worker.pbs_resources = dict(cpu_count=4, memory_bytes=9*gib)
            worker.drain_seconds = 0
            worker.resource_report = {}
            worker.control = lambda: {}
            worker.accepting = lambda: True
            worker.remaining = lambda: 600
            launched = []
            worker._launch = lambda path: (launched.append(path.name), pipeline.atomic(
                path/'WORKER_STATE.json', dict(state='TRANSFERRED')))

            def job(name, shots, memory, order, *, completed=False):
                path = root/name
                path.mkdir()
                request = dict(method='PR_DF', N_X=[shots], N_Y=[shots], configuration_id=name,
                               route=dict(kind='artificial'))
                assignment = dict(job_id=name, request=request, pbs_launch_resources=dict(
                    cpu=2, memory_bytes=memory*gib, standby=True, order=order, seconds=1))
                pipeline.atomic(path/'WORKER_PROFILE.json', dict(interpreter=sys.executable, dp_workers=2))
                pipeline.atomic(path/'WORKER_STATE.json', dict(state='ASSIGNED'))
                if completed:
                    pipeline.atomic(path/'PROCESS_RETURN.json', dict(returncode=0, signal=None))
                    pipeline.atomic(path/'OUTCOME.json', dict(status='INCONCLUSIVE'))
                    pipeline.atomic(path/'OWNED_RESOURCES.json', dict(peak_rss_bytes=gib))
                    worker._learn_q3_memory(path, assignment)
                else:
                    worker.records[path] = assignment
                    worker.launch_tracking.add(path)
                return path

            job('history-one', 8, 3, 0, completed=True)
            job('history-two', 8, 3, 0, completed=True)
            worker.memory_history = pipeline.read(worker.memory_history_path)
            active = job('active', 16, 3, 0)
            pipeline.atomic(active/'WORKER_STATE.json', dict(state='UNKNOWN'))
            head = job('head', 16, 8, 1)
            job('unmeasured', 9, 3, 2)
            job('fits', 8, 6, 3)
            job('other-fit', 8, 6, 4)
            worker.slots = 2  # One free slot behind the active reservation.
            with patch.object(pipeline, 'resource_state', side_effect=lambda _, state: state), patch.object(pipeline, 'event'):
                worker._launch_buffered()
                worker._launch_buffered()
                self.assertEqual(launched, ['fits'])
                pipeline.atomic(active/'WORKER_STATE.json', dict(state='TRANSFERRED'))
                worker._launch_buffered()
                self.assertEqual(launched[:2], ['fits', head.name])

    def test_worker_releases_collection_slot_but_keeps_evidence_until_final_ack(self):
        from trottertracks import _pipeline_pbs_q3_worker as worker

        with tempfile.TemporaryDirectory() as directory:
            attempt = Path(directory)/'job'/'attempt'
            attempt.mkdir(parents=True)
            for name in ('OUTCOME.json', 'PROCESS_RETURN.json', 'RESULT.json'):
                (attempt/name).write_text('{}')
            state = worker.save_state(attempt, 'COMPLETED_PENDING_TRANSFER')
            instance = object.__new__(worker.Worker)
            instance.profile = dict(pbs=dict(defer_q3_evidence=True))
            instance.reported = {}
            instance.transferred_attempts = set()
            instance.transferred_prefixes = set()
            instance.terminal_resources = {}
            instance.terminal_preparation_observations = {}
            instance.pbs_evidence_checks = {}
            calls = []

            def send(endpoint, payload):
                calls.append((endpoint, payload))
                return dict(ok=True, duplicate='pbs_evidence_status' in payload,
                            evidence_pending='pbs_evidence_status' not in payload)

            instance._reconcile = lambda *_: state
            instance._post = send
            assignment = dict(job_id='job', attempt_id='attempt', request_sha256='fixed',
                              request=dict(route=dict(kind='artificial')))
            with patch.object(worker.Storage, 'reclaim_transferred_attempt') as reclaim, \
                 patch.object(worker, 'event'):
                instance._service_attempt(attempt, assignment)
                self.assertEqual(calls[0][1]['pbs_evidence'], {'RESULT.json': 2})
                self.assertEqual(worker.read(attempt/'WORKER_STATE.json')['state'], 'COMPLETED_PENDING_TRANSFER')
                self.assertTrue((attempt/'PBS_CORE_ACK.json').is_file())
                reclaim.assert_not_called()
                instance.pbs_evidence_checks.clear()  # the time for the next status poll has passed
                instance._service_attempt(attempt, assignment)
                self.assertTrue(calls[1][1]['pbs_evidence_status'])
                self.assertNotIn('files', calls[1][1])
                self.assertEqual(worker.read(attempt/'WORKER_STATE.json')['state'], 'TRANSFERRED')
                reclaim.assert_called_once()

    def test_timeout_restart_reuses_the_one_acquisition_before_next_poll(self):
        with tempfile.TemporaryDirectory() as directory:
            first = P.SpoolTransport(directory, deadline=time.monotonic()+1,
                                     timeout_seconds=.005, poll_seconds=.001)
            with self.assertRaises(TimeoutError):
                first('/v1/poll', dict(host_id='ARTIFICIAL', slots=2,
                                      readiness_checked_monotonic={'old': 1.}))
            original = next(first.requests.glob('*.json'))
            saved = json.loads(original.read_text())
            restarted = P.SpoolTransport(directory, deadline=time.monotonic()+1,
                                         timeout_seconds=.005, poll_seconds=.001)
            with self.assertRaises(TimeoutError):
                restarted('/v1/poll', dict(host_id='ARTIFICIAL', slots=1))
            self.assertEqual(list(restarted.requests.glob('*.json')), [original])
            self.assertEqual(json.loads(original.read_text()), saved)
            P.atomic(restarted.responses/original.name, dict(ok=True, result=dict(assignments=['SAME_ORIGINAL_ATTEMPT'])))
            result = restarted('/v1/poll', dict(host_id='ARTIFICIAL', slots=1,
                                               readiness_checked_monotonic={'new': 2.}))
            self.assertEqual(result['assignments'], ['SAME_ORIGINAL_ATTEMPT'])
            self.assertEqual(result['submitted_readiness'], {'old': 1.})
            self.assertEqual(list(restarted.requests.glob('*.json')), [])

    def test_timeout_retains_request_for_controller_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            transport = P.SpoolTransport(directory, deadline=time.monotonic()+1,
                                         timeout_seconds=.02, poll_seconds=.001)
            with self.assertRaises(TimeoutError):
                transport('/v1/complete', dict(job_id='ARTIFICIAL'))
            requests = list((Path(directory)/'requests').glob('*.json'))
            self.assertEqual(len(requests), 1)
            self.assertEqual(json.loads(requests[0].read_text())['endpoint'], '/v1/complete')

    def test_poll_with_no_allocation_deadline_uses_rpc_timeout(self):
        from trottertracks import _pipeline_pbs_q3_worker as transport
        with patch.dict(sys.modules, {'trottertracks._collection_q3_worker': transport}):
            from trottertracks import _pipeline_pbs_worker as pipeline

        for module in (P, pipeline):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as directory:
                spool = module.SpoolTransport(directory, deadline=None,
                                              timeout_seconds=.01, poll_seconds=.001)
                payload = dict(slots=1)
                with self.assertRaisesRegex(TimeoutError, 'PBS gateway response remains pending'):
                    spool('/v1/poll', payload)

                request, = spool.requests.glob('*.json')
                saved = P.read(request)
                P.atomic(spool.responses/request.name,
                         dict(ok=True, request_id=saved['request_id'], result=dict(assignments=[])))
                self.assertEqual(spool('/v1/poll', payload)['assignments'], [])
                self.assertFalse(request.exists())
                self.assertFalse((spool.responses/request.name).exists())

    def test_response_roundtrip_cleans_only_consumed_message(self):
        with tempfile.TemporaryDirectory() as directory:
            transport = P.SpoolTransport(directory, deadline=time.monotonic()+5,
                                         timeout_seconds=2, poll_seconds=.001)
            def respond():
                while not list(transport.requests.glob('*.json')):
                    time.sleep(.001)
                request = next(transport.requests.glob('*.json'))
                data = json.loads(request.read_text())
                P.atomic(transport.responses/request.name,
                         dict(ok=True, request_id=data['request_id'], result=dict(ok=True, duplicate=True)))
            thread = threading.Thread(target=respond)
            thread.start()
            result = transport('/v1/complete', dict(job_id='ARTIFICIAL'))
            thread.join(timeout=2)
            self.assertTrue(result['duplicate'])
            self.assertEqual(list(transport.requests.glob('*.json')), [])
            self.assertEqual(list(transport.responses.glob('*.json')), [])


class AdmissionTests(unittest.TestCase):
    def worker(self, directory):
        worker = P.AllocationWorker.__new__(P.AllocationWorker)
        worker.directory = Path(directory)
        worker.processes = {}
        worker.deadline = time.monotonic()+1
        worker.minimum_task_seconds = 5
        worker.idle_release_seconds = 0
        worker.idle_since = None
        worker.drain_seconds = 2
        worker.draining = False
        worker.stop = threading.Event()
        worker.host_id = 'pbs-artificial'
        worker.profile = profile()
        worker.profile['work_dir'] = directory
        worker._terminal_resources = {}
        worker._terminal_prefixes = set()
        worker._terminal_preparation_observations = {}
        return worker

    def test_unbounded_worker_still_honors_stop_and_emits_json_null(self):
        from trottertracks import _pipeline_pbs_q3_worker as transport
        with patch.dict(sys.modules, {'trottertracks._collection_q3_worker': transport}):
            from trottertracks import _pipeline_pbs_worker as pipeline
        actual = dict(allocation(), walltime_seconds=None, remaining_seconds=None)
        for module in (P, pipeline):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as directory:
                p = profile()
                _, resources = module.allocation_profile(p, actual,
                    environ=dict(PBS_JOBID='41.prism'), snapshot={})
                old = self.worker(directory)
                worker = module.AllocationWorker.__new__(module.AllocationWorker)
                worker.__dict__.update(old.__dict__, deadline=None, last_heartbeat=-1,
                                       pbs_resources=resources, slots=1, start_clock=P.stamp(),
                                       exit_reason=None)
                worker.heartbeat(force=True)
                saved = json.loads((Path(directory)/'STATE.json').read_text())
                self.assertIsNone(saved['remaining_seconds'])
                self.assertTrue(saved['accepting'])
                P.atomic(Path(directory)/'CONTROL.json', dict(stop=True))
                worker.heartbeat(force=True)
                saved = json.loads((Path(directory)/'STATE.json').read_text())
                self.assertEqual(saved['state'], 'DRAINING')
                self.assertFalse(saved['accepting'])

    def test_busy_preparation_readiness_does_not_block_q3_assignment(self):
        with tempfile.TemporaryDirectory() as directory:
            worker = self.worker(directory)
            worker._open_readiness()
            worker.work = Path(directory)
            worker.eligibility_challenges = []
            worker.records = {}
            worker.slots = 8
            worker.poll_seconds = 1
            worker.source_sha = 'ARTIFICIAL'
            slow_started, unblock = threading.Event(), threading.Event()
            slow = dict(job_id='slow', request_sha256='a', request=dict(route=dict(kind='preparation'),
                        preparation=dict(input_git_bundles=[{'sha256': 'a'*64}])))
            fast = dict(job_id='fast', request_sha256='b', request=dict(route=dict(kind='q3')))
            fast_assignment = dict(fast, attempt_id='existing-attempt')
            polls = []

            def prepare(challenges):
                if challenges == [slow]:
                    slow_started.set()
                    unblock.wait(3)
                    raise TimeoutError('metadata temporarily unavailable')

            def fingerprints(profile, challenges):
                self.assertEqual(challenges, [fast])
                return dict(host_fingerprints={'fast': {'proof': 'artificial'}}, readiness_errors={})

            def controller(endpoint, payload):
                self.assertEqual(endpoint, '/v1/poll')
                polls.append(payload)
                if len(polls) == 3:
                    raise TimeoutError('lost reply')
                if 'fast' in payload['host_fingerprints']:
                    return dict(assignments=[fast_assignment], eligibility_challenges=[slow])
                return dict(assignments=[], eligibility_challenges=[slow, fast])

            report = dict(occupied=0, slots=8)
            try:
                with patch.object(worker, '_resource_offer', return_value=report), \
                        patch.object(worker, 'accepting', return_value=True), \
                        patch.object(worker, '_prepare_challenge_artifacts', side_effect=prepare), \
                        patch.object(P, 'host_fingerprints', side_effect=fingerprints), \
                        patch.object(worker, '_post', side_effect=controller), \
                        patch.object(worker, '_receive_assignment') as launch:
                    worker._poll_assignments(True)
                    worker._poll_assignments(True)
                    self.assertTrue(slow_started.wait(1))
                    worker.readiness_running['fast'][2].result(timeout=1)
                    worker._poll_assignments(True)
                    launch.assert_not_called()
                    worker._poll_assignments(True)
                    launch.assert_called_once_with(fast_assignment)
                    self.assertFalse(worker.readiness_running['slow'][2].done())
                    self.assertEqual(polls[2]['host_fingerprints'], polls[3]['host_fingerprints'])
                    self.assertIn('fast', polls[3]['readiness_checked_monotonic'])
                    self.assertNotIn('fast', worker.readiness_pending)
                    unblock.set()
                    worker.readiness_running['slow'][2].result(timeout=1)
                    worker._poll_assignments(True)
                    self.assertIn('metadata temporarily unavailable', polls[-1]['readiness_errors']['slow'])
                    worker._poll_assignments(True)
                    self.assertNotIn('slow', worker.readiness_running)
            finally:
                unblock.set()
                worker._close_readiness()

    def test_cached_preparation_finishes_while_another_bundle_is_delayed(self):
        with tempfile.TemporaryDirectory() as directory:
            worker = self.worker(directory)
            worker._open_readiness()
            worker.poll_seconds = 1
            slow_io, unblock = threading.Event(), threading.Event()
            contents = b'artificial saved bundle'
            saved = hashlib.sha256(contents).hexdigest()
            P.worker_cache(worker.profile).put({saved: base64.b64encode(contents)})
            challenges = [dict(job_id=name, request_sha256=name, request=dict(route=dict(kind='preparation'),
                               preparation=dict(input_git_bundles=[{'sha256': sha}])))
                          for name, sha in (('transfer', 'a'*64), ('compile', saved), ('audit', saved))]

            def prepare(challenges):
                self.assertEqual([item['job_id'] for item in challenges], ['transfer'])
                slow_io.set()
                unblock.wait(3)

            def fingerprint(profile, challenges):
                return dict(host_fingerprints={item['job_id']: {'proof': 'artificial'} for item in challenges},
                            readiness_errors={})

            try:
                with patch.object(worker, 'accepting', return_value=True), \
                        patch.object(worker, '_prepare_challenge_artifacts', side_effect=prepare), \
                        patch.object(P, 'host_fingerprints', side_effect=fingerprint):
                    worker._readiness_delivered(dict(eligibility_challenges=challenges))
                    # Start the next check while every execution slot is busy.
                    worker._poll_readiness(dict(slots=0), True)
                    self.assertTrue(slow_io.wait(1))
                    worker._poll_readiness(dict(slots=4), True)
                    for name in ('compile', 'audit'):
                        worker.readiness_running[name][2].result(timeout=1)
                    current = worker._poll_readiness(dict(slots=4), True)
                    self.assertEqual(set(current['host_fingerprints']), {'compile', 'audit'})
                    worker._readiness_delivered(dict(submitted_readiness={'compile': 0.}))
                    self.assertEqual(set(worker.readiness_ready), {'compile', 'audit'})
                    worker._readiness_delivered(dict(submitted_readiness=current['readiness_checked_monotonic']))
                    self.assertEqual(set(worker.readiness_pending), {'transfer'})
                    self.assertFalse(worker.readiness_running['transfer'][2].done())
            finally:
                unblock.set()
                worker._close_readiness()

    def test_collection_overlaps_distinct_attempts_and_keeps_polling(self):
        with tempfile.TemporaryDirectory() as directory:
            worker = self.worker(directory)
            worker.collection_workers = 2
            worker.collection = P.ThreadPoolExecutor(max_workers=2)
            worker.collection_inflight, worker.records = {}, {}
            worker.preparation_transfers, worker.reported = set(), {}
            for name in ('one', 'two', 'three'):
                attempt = Path(directory)/name
                attempt.mkdir()
                P.save_state(attempt, 'COMPLETED_PENDING_TRANSFER')
                worker.records[attempt] = dict(request={})
            entered = {p: threading.Event() for p in worker.records}
            release = threading.Event()

            def service(attempt, assignment, *, transfer):
                entered[attempt].set()
                release.wait(2)

            try:
                with patch.object(worker, '_service_attempt', side_effect=service) as collect, \
                        patch.object(worker, '_poll_assignments', return_value=3) as poll:
                    self.assertEqual(worker.tick(), 3)
                    self.assertTrue(entered[Path(directory)/'one'].wait(1))
                    self.assertTrue(entered[Path(directory)/'three'].wait(1))
                    self.assertFalse(entered[Path(directory)/'two'].is_set())
                    self.assertEqual(worker.tick(), 3)
                    self.assertEqual(collect.call_count, 2)
                    self.assertEqual(poll.call_count, 2)
            finally:
                release.set()
                worker._close_collection()

    def test_preparation_transfer_does_not_block_another_preparation(self):
        with tempfile.TemporaryDirectory() as directory:
            worker = self.worker(directory)
            worker.collection_workers = 3
            worker.collection = P.ThreadPoolExecutor(max_workers=3)
            worker.collection_inflight, worker.records = {}, {}
            worker.preparation_transfers, worker.reported = set(), {}
            attempts = [Path(directory)/name for name in ('complete-a', 'complete-b', 'ready')]
            for attempt, state in zip(attempts, ('COMPLETED_PENDING_TRANSFER', 'COMPLETED_PENDING_TRANSFER', 'ASSIGNED')):
                attempt.mkdir()
                P.save_state(attempt, state)
                worker.records[attempt] = dict(request={'preparation': {}})
            try:
                with patch.object(worker, '_service_attempt') as collect, patch.object(worker, '_poll_assignments'):
                    worker.tick()
                    for future in worker.collection_inflight.values():
                        future.result(timeout=2)
                self.assertEqual({call.args[0]: call.kwargs['transfer'] for call in collect.call_args_list},
                                 dict(zip(attempts, (True, False, False))))
            finally:
                worker._close_collection()

    def test_release_validation_waits_for_assignment_bundles(self):
        from trottertracks import rpe_release_deployment as deployment
        from trottertracks.rpe_q3_worker import digest, worker_cache
        with tempfile.TemporaryDirectory() as directory:
            worker = self.worker(directory)
            worker.work = Path(directory)
            worker.records = {}
            manifest, layout = (worker.work/name for name in ('MANIFEST.json','HOST.json'))
            for path in (manifest, layout):
                P.atomic(path, {})
            worker.profile['pbs']['deployment'] = dict(manifest=manifest, layout=layout)
            raw = b'ARTIFICIAL_SYNTHETIC_BUNDLE'
            sha = hashlib.sha256(raw).hexdigest()
            request = dict(route=dict(kind='preparation'), preparation=dict(stage='compile',
                provider='PF_COMPILE', artificial=True, input_git_bundles=[dict(sha256=sha)]))
            assignment = dict(job_id='prep-fixed', attempt_id='attempt-fixed', request=request,
                              request_sha256=digest(request))
            durable = worker.work/'prep-fixed/attempt-fixed/ASSIGNMENT.json'
            def validate(*args):
                self.assertEqual(worker_cache(worker.profile).path(sha).read_bytes(), raw)
                self.assertFalse(durable.exists())
            with patch.object(worker, '_post', return_value={'blobs': {sha:base64.b64encode(raw).decode()}}) as post, \
                    patch.object(deployment, 'validate_assignment_release', side_effect=validate) as validation:
                worker._acquire(assignment)
            post.assert_called_once_with('/v1/artifacts/get', {'hashes':[sha]})
            validation.assert_called_once()
            self.assertTrue(durable.exists())

    def test_delayed_assignment_never_launches_past_admission_cutoff(self):
        with tempfile.TemporaryDirectory() as directory:
            worker = self.worker(directory)
            attempt = Path(directory)/'ARTIFICIAL'/'attempt'
            attempt.mkdir(parents=True)
            with patch.object(P.Worker, '_launch') as launch:
                worker._launch(attempt)
            launch.assert_not_called()
            state = json.loads((attempt/'WORKER_STATE.json').read_text())
            self.assertEqual(state['state'], 'UNKNOWN')
            self.assertFalse(state['detail']['scientific_execution_started'])
            self.assertFalse(state['detail']['automatic_retry'])

    def test_received_assignment_launches_without_waiting_for_the_next_poll(self):
        with tempfile.TemporaryDirectory() as directory:
            worker = self.worker(directory)
            worker.work = Path(directory)
            attempt = worker.work/'job'/'attempt'
            attempt.mkdir(parents=True)
            assignment = dict(job_id='job', attempt_id='attempt')
            P.save_state(attempt, 'ASSIGNED')
            def launch(path):
                P.save_state(path, 'STARTING')
            with patch.object(P.Worker, '_acquire') as acquire, patch.object(worker, '_launch', side_effect=launch) as start:
                worker._receive_assignment(assignment)
                worker._receive_assignment(assignment)
            self.assertEqual(acquire.call_count, 2)
            start.assert_called_once_with(attempt)

    def test_authoritative_pbs_bounds_allow_auto_slots_without_job_cgroup(self):
        with tempfile.TemporaryDirectory() as directory:
            worker = self.worker(directory)
            worker.pbs_resources = dict(actual=dict(allocation(), ncpus=2))
            observed = dict(allowed_cpu_count=96, allowed_memory_bytes=2**40,
                            allocation_bounds_complete=False, missing_controls=['cpu', 'memory'])
            with patch.object(P.Worker, 'resource_snapshot', return_value=observed):
                resources = worker.resource_snapshot()
            self.assertEqual(resources['allowed_cpu_count'], 2)
            self.assertEqual(resources['allowed_memory_bytes'], 8*1024**3)
            self.assertTrue(resources['allocation_bounds_complete'])
            self.assertEqual(resources['missing_controls'], ['cpu', 'memory'])

    def test_new_allocation_offers_its_own_slots_with_a_shared_attempt_spool(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spool = root/'spool'
            spool.mkdir()
            snapshot = dict(allowed_cpu_count=12, allowed_memory_bytes=49*1024**3)
            old = self.worker(root/'small')
            new = self.worker(root/'large')
            for worker, slots in ((old, 1), (new, 6)):
                worker.directory.mkdir()
                worker.profile.update(root=str(ROOT), work_dir=str(spool),
                                      slot_policy=dict(mode='auto', initial_slots=slots))
                worker.work = spool
                worker.records = {}
            with patch.object(P.AllocationWorker, 'resource_snapshot', return_value=snapshot):
                self.assertEqual(old._resource_offer()['slots'], 1)
                self.assertEqual(new._resource_offer()['slots'], 6)
                self.assertEqual(old._resource_offer()['slots'], 1)
            for worker, slots in ((old, 1), (new, 6)):
                state = json.loads((worker.directory/'SLOT_STATE.json').read_text())
                self.assertEqual(state['target_slots'], slots)

    def test_idle_release_writes_exit_without_waiting_for_walltime(self):
        with tempfile.TemporaryDirectory() as directory:
            worker = self.worker(directory)
            worker.deadline = time.monotonic()+60
            worker.poll_seconds = .001
            worker.last_heartbeat = -1
            worker.exit_reason = None
            worker.start_clock = P.stamp()
            worker.pbs_resources = dict(actual=allocation())
            worker.slots = 1
            P.atomic(Path(directory)/'CONTROL.json', dict(release_when_idle=True))
            with patch.object(worker, 'tick') as tick, patch.object(worker, 'pending', return_value=False), patch.object(worker, 'close'):
                worker.run_allocation()
            tick.assert_called_once_with(acquire=True)
            state = json.loads((Path(directory)/'STATE.json').read_text())
            self.assertEqual(state['state'], 'EXITED')
            self.assertEqual(state['exit_reason'], 'CONTROLLER_IDLE_RELEASE')
            self.assertFalse(state['accepting'])


if __name__ == '__main__':
    unittest.main()


def test_pipeline_terminal_prefix_cached_without_reopening_state(tmp_path):
    from trottertracks import _pipeline_pbs_q3_worker as worker
    instance=worker.Worker.__new__(worker.Worker)
    attempt=tmp_path/'attempt'; attempt.mkdir()
    worker.save_state(attempt,'TRANSFERRED')
    instance.profile={}
    instance.records={attempt:{'prefix_key':'prefix'}}
    instance.transferred_attempts=set(); instance.transferred_prefixes=set()
    instance.terminal_resources={}; instance.terminal_preparation_observations={}
    assert instance._cached_prefixes() == ['prefix']
    with patch.object(worker,'read',side_effect=AssertionError('terminal state was already recorded')):
        assert instance._cached_prefixes() == ['prefix']
        assert not instance.pending()


def test_spool_consumption_receipt_binds_original_request_and_response(tmp_path):
    transport=P.SpoolTransport(tmp_path,deadline=time.monotonic()+3,timeout_seconds=.005,
                               poll_seconds=.001,consumption_receipts=True)
    try:
        transport('/v1/poll',{'host_id':'fixture','slots':1})
    except TimeoutError:
        pass
    else:
        raise AssertionError('expected artificial timeout')
    request=next(transport.requests.glob('*.json'))
    original=P.read(request)
    answer=dict(ok=True,result=dict(assignments=['fixture']))
    P.atomic(transport.responses/request.name,answer)
    assert transport('/v1/poll',{'host_id':'fixture','slots':2})['assignments']==['fixture']
    assert not request.exists()
    assert P.read(tmp_path/'consumed'/request.name)==dict(
        request_sha256=P.digest(original),response_sha256=P.digest(answer))


def test_rollover_guard_requires_positive_live_original_adapter(tmp_path):
    from trottertracks.rpe_pbs_attempt_control import rollover_owner_live
    import json
    old=tmp_path/'job'/'attempt';old.mkdir(parents=True)
    (old/'WORKER_STATE.json').write_text(json.dumps({'state':'RUNNING'}))
    (old/'WORKER_LAUNCH.json').write_text(json.dumps({'pid':123}))
    records={old:{'job_id':'job','attempt_id':'attempt'}}
    guard={'owners':[['job','attempt']]}
    assert rollover_owner_live(records,guard,lambda pid,path:pid==123 and path==old)
    assert not rollover_owner_live(records,guard,lambda *_:False)
    (old/'PROCESS_RETURN.json').write_text('{}')
    assert not rollover_owner_live(records,guard,lambda *_:True)
    assert rollover_owner_live(records,None,lambda *_:False)


def test_pipeline_disk_full_does_not_drop_owner_or_other_receipts(tmp_path):
    from trottertracks import _pipeline_pbs_q3_worker as W
    import errno
    from types import SimpleNamespace
    attempts={tmp_path/'a':{'job_id':'a'},tmp_path/'b':{'job_id':'b'}};calls=[]
    def reconcile(path,assignment):
        calls.append(assignment['job_id'])
        if assignment['job_id']=='a':raise OSError(errno.ENOSPC,'fixture')
    worker=SimpleNamespace(records=attempts,_reap_supervisors=lambda:None,
                           _service_attempt=reconcile,_poll_assignments=lambda acquire:37)
    assert W.Worker.tick(worker)==37 and calls==['a','b'] and len(attempts)==2
