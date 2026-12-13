"""Synthetic eligibility at durable queue/RPC boundaries; no adapters run."""
import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from trottertracks import rpe_method_optimizer as O
from trottertracks import rpe_q3_coordinator as Q
from trottertracks import rpe_optimizer_concurrent as C
from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
from types import SimpleNamespace
from unittest.mock import patch


class EligibilityQueue(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name) / 'run'
        self.executors = []
        self.addCleanup(self.close_all)
        self.source = subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip()
        self.routes = {'METHOD': [dict(kind='artificial', interpreter=sys.executable, configuration_ids='*')]}
        self.problem = dict(accuracy=dict(epsilon_E_decimal='1'), target=dict(energy_ha=0), rpe=dict(M=1))

    def executor(self, *, max_concurrent=3, **distributed):
        ex = DistributedExecutor(ROOT, self.run, self.routes, {}, self.problem, optimizer_source=self.source,
            max_concurrent=max_concurrent, budgets={'METHOD':8}, distributed=dict(port=0, affinity_wait_seconds=0, **distributed))
        self.executors.append(ex)
        return ex

    def close(self, ex):
        if ex.state.driver.closed: return
        with ex.state.cv:
            for task in ex.state.tasks.values():
                if task.status == 'RUNNING': task.status = 'DONE'; task.event.set()
            ex.state.active = 0
        ex.finish()

    def close_all(self):
        for ex in self.executors: self.close(ex)

    def proposal(self, cid, chain=False):
        return dict(configuration_id=cid, vector=(1,1,1,1), cost=Fraction(4),
                    origin=dict(kind='CHAIN_LOOKAHEAD_IF_PREVIOUS_PASSES' if chain else 'SYNTHETIC_INDEPENDENT'))

    def policy(self, ex, definitions):
        policy = dict(schema='RPE_Q3_HOST_ELIGIBILITY_V1', jobs={})
        facts = {}
        for proposal, hosts in definitions:
            view = ex.for_method('METHOD');job = view.job_dir(proposal)
            request = view.request(proposal, job, view.route(proposal['configuration_id']))
            cells = {};facts[job.name] = {}
            for host in hosts:
                raw = dict(host=host, runtime='SYNTHETIC', request_sha256=Q.digest(request))
                cells[host] = dict(status='PASS', current_host_fingerprint=raw, current_host_fingerprint_sha256=Q.digest(raw))
                facts[job.name][host] = raw
            record = dict(method='METHOD', request_sha256=Q.digest(request), source_manifest=ex.source_manifest,
                          source_manifest_sha256=Q.digest(ex.source_manifest), input_hashes=[],
                          eligible_host_ids=hosts, hosts=cells)
            record['decision_sha256'] = Q.digest(record)
            policy['jobs'][job.name] = record
        ex.distributed['host_eligibility'] = policy
        return facts

    def poll(self, ex, host, facts=None, slots=1):
        return ex.rpc('/v1/poll', dict(host_id=host, slots=slots, source_sha=ex.optimizer_source,
                      cached_prefixes=[], host_fingerprints=facts or {}))

    def test_native_fixed_readiness_survives_queue_wait_but_new_failure_revokes_it(self):
        from trottertracks import rpe_local_audit_pilot as pilot

        ex = self.executor(independent_local_search=True, execution_hosts=['local'],
                           local_worker=dict(host_id='local', prefetch_before_poll=True))
        facts = dict(schema='RPE_Q3_CURRENT_HOST_FINGERPRINT_V1', request_sha256='a'*64)
        t = time.monotonic()
        with patch.object(pilot, 'unified_binding', return_value=dict(job_id='job.pbs')):
            with patch.object(C.time, 'monotonic', return_value=t):
                ex._remember_local_q3_check('local', 'job', facts)
            with patch.object(C.time, 'monotonic', return_value=t+C.NATIVE_READINESS_SECONDS+1):
                self.assertEqual(ex._native_worker_facts(), {'job': facts})
                ex._record_native_readiness({'job': dict(request_sha256='a'*64, facts=None,
                                                        checked_at=time.monotonic())})
                self.assertEqual(ex._native_worker_facts(), {})

    def test_independent_controller_starts_timing_refresh_before_endpoint(self):
        from trottertracks.rpe_q3_timing import Q3PriorityTimings

        def refresh(*, background):
            directory = self.run / 'distributed'
            self.assertTrue(background)
            self.assertTrue((directory / 'SOURCE.json').is_file())
            self.assertFalse((directory / 'ENDPOINT.json').exists())

        history = self.run.parent / 'history.sqlite3'
        with patch.dict(os.environ, {'RPE_NODE_Q3_CPU_DB': str(history)}), \
                patch.object(Q3PriorityTimings, 'refresh', side_effect=refresh) as warmup:
            ex = self.executor(independent_local_search=True, execution_hosts=['local'], q3_time_priority=True)
            warmup.assert_called_once_with(background=True)
            self.assertEqual(ex.q3_priority_timings.history, history)

    def test_resume_q3_recheck_is_serviced_before_zero_slot_return(self):
        ex=self.executor(independent_local_search=True,execution_hosts=['local'])
        with patch.object(ex,'_refresh_resume_q3_rechecks') as refresh:
            reply=self.poll(ex,'local',slots=0)
            refresh.assert_called_once_with('local')
            self.assertEqual(reply['assignments'],[])

    def test_independent_readiness_reaches_a_poll_already_waiting_for_the_queue(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        ex.distributed['local_worker'] = dict(prefetch_before_poll=True, slots=3)
        proposal = self.proposal('exact-local-readiness')
        facts, = self.policy(ex, [(proposal, ['local'])]).values()
        task = ex.for_method('METHOD')._enqueue(proposal, demand=True)
        job = task.job.name
        proof = facts['local']
        common = dict(host_id='local', source_sha=self.source)
        poll = dict(common, slots=1, native_readiness_checked_at={})

        def publish(stamp, request_sha, fact):
            return ex.rpc('/v1/readiness', dict(common, observations={
                job: dict(request_sha256=request_sha, facts=fact, checked_at=stamp)}))

        with patch.object(ex, '_timing_queue'):
            wrong = dict(proof, request_sha256='different')
            publish(time.monotonic(), 'different', wrong)
            publish(time.monotonic()-31., proof['request_sha256'], proof)
            self.assertEqual(ex.rpc('/v1/poll', poll)['assignments'], [])
            with ThreadPoolExecutor(max_workers=1) as lane:
                entered = threading.Event()
                load = ex.store.cached_owned_rows

                def read_owners():
                    entered.set()
                    return load()

                with patch.object(ex.store, 'cached_owned_rows', side_effect=read_owners), ex.state.cv:
                    pending = lane.submit(ex.rpc, '/v1/poll', poll)
                    self.assertTrue(entered.wait(3))
                    stamp = time.monotonic()
                    self.assertEqual(publish(stamp, proof['request_sha256'], proof), dict(ok=True))
                    publish(stamp-.001, 'different', wrong)  # An older response cannot displace the proof.
                    self.assertFalse(pending.done())
                    self.assertEqual(ex.store.row(job)['state'], 'QUEUED')
                assigned, = pending.result(timeout=3)['assignments']
                self.assertEqual(assigned['job_id'], job)
            (self.run/'STOP_REQUESTED.json').write_text('{"reason":"USER_REQUESTED_STOP"}')
            self.assertEqual(publish(time.monotonic(), proof['request_sha256'], proof), dict(stop=True))
            poll['durable_assignments'] = [[job, assigned['attempt_id'], assigned['request_sha256']]]
            self.assertEqual(ex.rpc('/v1/poll', poll)['assignments'], [])

    def test_independent_slow_prelaunch_scan_leaves_unrelated_claims_open(self):
        ex = self.executor()
        stopped, fresh = self.proposal('proved-before-launch'), self.proposal('fresh-job')
        view = ex.for_method('METHOD')
        first_job, next_job = (view.job_dir(p).name for p in (stopped, fresh))
        facts = self.policy(ex, [(stopped, ['a', 'local']), (fresh, ['local'])])
        view._enqueue(stopped, demand=True)
        first, = self.poll(ex, 'a', {first_job: facts[first_job]['a']})['assignments']
        evidence = dict(kind='FAILED_DRY_CHECK_BEFORE_EXECUTION', job_id=first_job,
                        attempt_id=first['attempt_id'], request_sha256=first['request_sha256'],
                        returncode=2, signal=None)
        ex.rpc('/v1/state', dict(host_id='a', job_id=first_job, attempt_id=first['attempt_id'], state='UNKNOWN',
            detail=dict(reason='ValueError: Existing adapter dry-check failed', automatic_retry=False,
                        resource_released=True, prelaunch_rejection=evidence)))
        view._enqueue(fresh, demand=True)
        ex.distributed.update(independent_local_search=True, execution_hosts=['local'],
                              local_worker=dict(prefetch_before_poll=True, slots=3))
        ex.store.owned_rows()  # Prime the observer's snapshot after the first attempt exited.
        common = dict(host_id='local', source_sha=self.source)
        poll = dict(common, slots=1, native_readiness_checked_at={next_job: time.monotonic()},
                    host_fingerprints={next_job: facts[next_job]['local']})
        entered, release = threading.Event(), threading.Event()
        read = ex.store.prelaunch_rejections

        def scan():
            entered.set()
            assert release.wait(5)
            return read()

        with (patch.object(ex.store, 'prelaunch_rejections', side_effect=scan) as discovery,
              patch.object(ex, '_timing_queue'), ThreadPoolExecutor(max_workers=1) as lane):
            pending = lane.submit(ex.rpc, '/v1/poll', poll)
            try:
                self.assertTrue(entered.wait(3))
                assigned, = pending.result(timeout=3)['assignments']
                self.assertEqual(assigned['job_id'], next_job)
                poll['durable_assignments'] = [[next_job, assigned['attempt_id'], assigned['request_sha256']]]
                self.assertEqual(ex.store.row(first_job)['attempt_id'], first['attempt_id'])
                fresh_facts = facts[first_job]['local']
                ex.rpc('/v1/readiness', dict(common, observations={first_job: dict(
                    request_sha256=fresh_facts['request_sha256'], checked_at=time.monotonic(), facts=fresh_facts)}))
                self.assertEqual(ex.rpc('/v1/poll', poll)['assignments'], [])
                discovery.assert_called_once()
            finally:
                release.set()
            ex.prelaunch_recovery_future.result(timeout=3)
            self.assertEqual(ex.store.row(first_job)['state'], 'QUEUED')
            self.assertIsNone(ex.store.row(first_job)['attempt_id'])
            replacement, = ex.rpc('/v1/poll', poll)['assignments']
            self.assertEqual(replacement['job_id'], first_job)
            self.assertNotEqual(replacement['attempt_id'], first['attempt_id'])
            self.assertEqual(ex.store.counts('METHOD'), 2)
            self.assertEqual([event['event'] for event in ex.store.events()].count('REDISPATCH_AFTER_DRY_CHECK'), 1)
            # The productive scan keeps the short interval; empty rescans
            # back off until a new rejection is reported.
            self.assertEqual(ex.prelaunch_recovery_interval, C.PRELAUNCH_RECOVERY_SECONDS)
            for expected in (10., 20., 40., 60., 60.):
                ex._scan_local_prelaunch('local', 1)
                self.assertEqual(ex.prelaunch_recovery_interval, expected)
            ex.rpc('/v1/state', dict(host_id='local', job_id=first_job, attempt_id=replacement['attempt_id'],
                state='UNKNOWN', detail=dict(reason='ValueError: Existing adapter dry-check failed',
                    automatic_retry=False, resource_released=True, prelaunch_rejection=dict(
                        evidence, attempt_id=replacement['attempt_id'], request_sha256=replacement['request_sha256']))))
            self.assertEqual(ex.prelaunch_recovery_interval, C.PRELAUNCH_RECOVERY_SECONDS)

    def test_independent_probe_window_prioritizes_startable_preferred_grid(self):
        from trottertracks import rpe_scaled_shots as S
        ex = self.executor(controller_queue_first=True)
        ex.local_pbs_horizon = dict(deadline=1)
        low = self.proposal('low')
        far = self.proposal('far')
        for proposal, k in ((low,-12),(far,-2)):
            proposal['origin'] = dict(kind=S.RULE, aliases=[dict(kind='GRID',k=k,divisor=4)])
        view=ex.for_method('METHOD')
        facts=self.policy(ex,[(low,['local']),(far,['local'])])
        for proposal in (low,far):
            view._enqueue(proposal,demand=True)
        low_id,far_id=(view.job_dir(p).name for p in (low,far))
        ex.poll_probe_offsets['local']=1
        with patch.object(ex,'_host_readiness_limit',return_value=1), \
                patch.object(ex,'_fits_host_walltime',return_value=True):
            reply=self.poll(ex,'local')
            self.assertEqual(reply['assignments'],[])
            self.assertEqual([c['job_id'] for c in reply['eligibility_challenges']],[low_id])
            # A resource class that cannot use the offer must not consume
            # the one metadata lane ahead of a startable surplus candidate.
            with patch.object(ex,'_fits_host_task_class',side_effect=lambda host,row:row['job_id']!=low_id):
                reply=self.poll(ex,'local')
                self.assertEqual(reply['assignments'],[])
                self.assertEqual([c['job_id'] for c in reply['eligibility_challenges']],[far_id])
                reply=self.poll(ex,'local',{far_id:facts[far_id]['local']})
                self.assertEqual([a['job_id'] for a in reply['assignments']],[far_id])
        self.assertEqual(ex.store.row(low_id)['state'],'QUEUED')

    def test_independent_capacity_uses_live_proof_before_unchecked_preferred_band(self):
        from trottertracks import rpe_scaled_shots as S
        ex = self.executor(controller_queue_first=True)
        ex.local_pbs_horizon = dict(deadline=1)
        ex.distributed['local_worker'] = dict(host_id='local',slot_policy={'separate_task_resources':True})
        proposals = [self.proposal(name) for name in ('low','near','far')]
        for proposal, k in zip(proposals,(-12,-10,-2)):
            proposal['origin'] = dict(kind=S.RULE, aliases=[dict(kind='GRID',k=k,divisor=4)])
        view=ex.for_method('METHOD')
        facts=self.policy(ex,[(p,['local']) for p in proposals])
        for proposal in proposals:
            view._enqueue(proposal,demand=True)
        low, near, far = [view.job_dir(p).name for p in proposals]
        classes = dict(zip((low,near,far),('q3:low','q3:near','q3:far')))
        ex.hosts['local']={'host_fingerprints':{far:facts[far]['local']},'resource_report':{}}
        with patch.object(ex,'_task_resource_class',side_effect=lambda row,_:classes[row['job_id']]), \
                patch.object(ex,'_fits_host_walltime',return_value=True):
            f=ex._capacity_feedback('local',history=(0,0,0))
            self.assertEqual(f['capacity_ready_jobs'],3)
            self.assertEqual(f['ready_jobs_now'],1)
            self.assertEqual(f['ready_task_class_order'],['q3:far','q3:low','q3:near'])
            ex.hosts['local']['host_fingerprints'][low]=facts[low]['local']
            f=ex._capacity_feedback('local',history=(0,0,0))
            self.assertEqual(f['ready_task_class_order'],['q3:low','q3:far','q3:near'])

    def test_live_capacity_uses_published_proofs_without_another_poll(self):
        from trottertracks import rpe_local_audit_pilot as pilot

        allocation = dict(job_id='job.pbs', allocation_dir='/pbs/a', memory_bytes=350*pilot.GIB)
        local = dict(host_id='local', prefetch_before_poll=True,
                     **{pilot.UNIFIED: True, pilot.PBS_POLICY: allocation})
        ex = self.executor(independent_local_search=True, execution_hosts=['local'], local_worker=local)
        proposal = self.proposal('published-before-poll')
        facts, = self.policy(ex, [(proposal, ['local'])]).values()
        job = ex.for_method('METHOD')._enqueue(proposal, demand=True).job.name
        proof = facts['local']
        with patch.dict('os.environ', PBS_JOBID='job.pbs', RPE_PBS_Q3_ALLOCATION_DIR='/pbs/a'), patch.object(
                ex, '_task_resource_class', return_value='q3:class'), patch.object(ex, '_declared_task_cpu', return_value=1), \
                patch.object(ex, '_timing_queue'):
            ex.rpc('/v1/poll', dict(host_id='local', source_sha=self.source, slots=0, capacity=0, observe_only=True,
                    resource_report={'separate_task_resources': True}, native_readiness_checked_at={}))

            def feedback():
                return ex._capacity_feedback('local', history=(0, 0, 0))['live_headroom_ready']

            def publish(fact):
                return ex.rpc('/v1/readiness', dict(host_id='local', source_sha=self.source,
                    observations={job: dict(checked_at=time.monotonic(), request_sha256=fact['request_sha256'],
                                            facts=fact)}))

            self.assertEqual(feedback(), [])
            self.assertEqual(publish(dict(proof, request_sha256='old')), {'ok': True})
            self.assertEqual(feedback(), [])
            self.assertEqual(publish(proof), {'ok': True})
            self.assertEqual([row['job'] for row in feedback()], [job])
            later = time.monotonic() + C.NATIVE_READINESS_SECONDS + 1.
            with patch.object(C.time, 'monotonic', return_value=later):
                # An old poll must not renew an expired native proof.
                ex.hosts['local']['host_fingerprints'] = {job: proof}
                self.assertEqual(feedback(), [])
                ex.rpc('/v1/poll', dict(host_id='local', source_sha=self.source, slots=0, capacity=0, observe_only=True,
                    resource_report={'separate_task_resources': True}, host_fingerprints={job: proof}))
                self.assertEqual([row['job'] for row in feedback()], [job])
        self.assertEqual(ex.store.row(job)['state'], 'QUEUED')

    def test_prelaunch_failure_redispatches_once_with_same_reservation(self):
        self.check_prelaunch_failure_redispatch(generic=False)

    def test_supervisor_prelaunch_failure_redispatches_once_with_same_reservation(self):
        self.check_prelaunch_failure_redispatch(generic=True)

    def check_prelaunch_failure_redispatch(self, *, generic):
        ex = self.executor()
        proposal = self.proposal('prelaunch')
        view = ex.for_method('METHOD')
        job = view.job_dir(proposal)
        facts = self.policy(ex, [(proposal, ['a', 'b'])])[job.name]
        view._enqueue(proposal, demand=True)
        first, = self.poll(ex, 'a', {job.name: facts['a']})['assignments']

        def report(assignment, host, *, proof=True):
            evidence = dict(kind='FAILED_DRY_CHECK_BEFORE_EXECUTION', job_id=job.name,
                            attempt_id=assignment['attempt_id'], request_sha256=assignment['request_sha256'],
                            returncode=2, signal=None)
            detail = dict(reason='ValueError: Existing adapter dry-check failed', automatic_retry=False,
                          resource_released=True)
            if generic:
                detail['reason']='OSError: fixed metadata unavailable'
                evidence.update(kind='SUPERVISOR_FAILED_BEFORE_EXECUTION',reason=detail['reason'],
                                scientific_execution_started=False)
            if proof:
                detail['prelaunch_rejection'] = evidence
            return ex.rpc('/v1/state', dict(host_id=host, job_id=job.name, attempt_id=assignment['attempt_id'],
                                            state='UNKNOWN', detail=detail))

        report(first, 'a', proof=False)
        self.assertEqual(self.poll(ex, 'b', {job.name: facts['b']})['assignments'], [])
        report(first, 'a')
        self.assertEqual(self.poll(ex, 'a', {job.name: facts['a']})['assignments'], [])
        self.assertEqual(self.poll(ex, 'b')['assignments'], [])
        second, = self.poll(ex, 'b', {job.name: facts['b']})['assignments']
        self.assertEqual(second['request'], first['request'])
        self.assertEqual(second['job_id'], first['job_id'])
        self.assertNotEqual(second['attempt_id'], first['attempt_id'])
        self.assertEqual(ex.store.counts('METHOD'), 1)
        self.assertTrue((job/'attempt-history'/first['attempt_id']/'LAUNCH.json').exists())
        self.assertEqual(report(first, 'a'), dict(ok=True, disposition='STATE_OUTSIDE_CURRENT_RUN'))
        report(second, 'b')
        self.assertEqual(self.poll(ex, 'a', {job.name: facts['a']})['assignments'], [])
        self.assertEqual([event['event'] for event in ex.store.events()].count('REDISPATCH_AFTER_DRY_CHECK'), 1)

    def test_skips_unsupported_head_for_next_independent_without_chain_backfill(self):
        ex = self.executor();view = ex.for_method('METHOD')
        head, chain, later = self.proposal('head'), self.proposal('chain', True), self.proposal('later')
        facts = self.policy(ex, [(head,['a']), (chain,['b']), (later,['b'])])
        view._enqueue(head, demand=True);view._enqueue(chain);view._enqueue(later)
        raw = {job:hosts['b'] for job, hosts in facts.items() if 'b' in hosts}
        rows = self.poll(ex,'b',raw)['assignments']
        self.assertEqual([r['job_id'] for r in rows], [view.job_dir(later).name])
        self.assertEqual(ex.store.row(view.job_dir(head).name)['state'], 'QUEUED')
        self.assertEqual(ex.store.row(view.job_dir(chain).name)['state'], 'QUEUED')
        self.assertFalse((view.job_dir(head)/'LAUNCH.json').exists())

    def test_all_hosts_held_has_no_reservation_launch_or_scientific_verdict(self):
        ex = self.executor();view = ex.for_method('METHOD');p = self.proposal('held')
        self.policy(ex, [(p,[])])
        self.assertFalse(view._enqueue(p))
        answer = view.answer(p)
        self.assertEqual(answer['status'],'HOST_ELIGIBILITY_HOLD')
        self.assertEqual(answer['calls'],0)
        self.assertEqual(ex.store.counts('METHOD'),0)
        self.assertIsNone(ex.store.row(view.job_dir(p).name))
        self.assertFalse(list(self.run.glob('jobs/*/*/LAUNCH.json')))

    def test_new_q3_proposal_uses_configured_cpu_width_without_pinning_it(self):
        ex = DistributedExecutor.__new__(DistributedExecutor)
        local = dict(host_id='local', root='/worker', interpreter='/python', task_cpu_count=8, dp_workers=7,
                     q3_cpu_policy=dict(independent_auto=True))
        ex.distributed = dict(local_worker=local)
        ex.q3_time_priority = True
        ex.method = 'METHOD'
        ex.optimizer_source = self.source
        ex.prefix_cache_directory = None
        ex.large_shot_bounds = False
        ex.route = lambda cid: dict(kind='hchain_scoped_q3', view_commit='synthetic')

        def estimate(request, profile):
            self.assertNotIn('request_id', request)
            self.assertEqual((profile['task_cpu_count'], profile['dp_workers']), (8, 7))
            return 42

        refreshes = []
        ex.q3_priority_timings = SimpleNamespace(refresh=lambda **kwargs: refreshes.append(kwargs),
                                                 snapshot_estimator=lambda: estimate)
        self.assertEqual(ex.q3_proposal_estimator()(self.proposal('candidate')), 42)
        self.assertEqual(refreshes, [{'background': True}])

    def test_short_q3_keeps_priority_over_larger_cold_trial_at_actual_claim(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'], q3_time_priority=True)
        view = ex.for_method('METHOD')

        def candidate(cid, M, k, shots):
            return dict(self.proposal(cid), vector=(shots, shots) * (M + 1),
                        origin=dict(kind='RPE_SCALED_SHOTS_V1', balance_horizon_q3=True, M=M,
                                    aliases=[dict(kind='GRID', k=k, divisor=4)]))

        short, heavy = candidate('short', 9, 11, 20), candidate('heavy', 8, 19, 100)
        facts = self.policy(ex, [(short, ['local']), (heavy, ['local'])])
        short_job, heavy_job = (view.job_dir(proposal).name for proposal in (short, heavy))
        view._enqueue(heavy, demand=True)
        view._enqueue(short, demand=True)

        def poll(available, cold=()):
            return ex.rpc('/v1/poll', dict(host_id='local', slots=1, capacity=1, source_sha=ex.optimizer_source,
                          host_fingerprints={job: proof['local'] for job, proof in facts.items()},
                          resource_report=dict(admitted_task_classes=[available],
                                               admitted_task_class_slots={available: 1},
                                               cold_q3_trial_classes=list(cold))))['assignments']

        def estimate(request, profile):
            return {'short': 480, 'heavy': 9000}[request['configuration_id']]
        timing = SimpleNamespace(refresh=lambda **_: None, snapshot_estimator=lambda: estimate)
        with patch.object(ex, 'q3_priority_timings', timing), patch.object(
                ex, '_task_resource_class', side_effect=lambda row, host: row['request']['configuration_id']):
            self.assertEqual(poll('heavy', ('heavy',)), [])
            self.assertEqual(ex.store.row(heavy_job)['state'], 'QUEUED')
            assigned, = poll('short')
        self.assertEqual(assigned['job_id'], short_job)

    def test_unified_pbs_offer_claims_only_the_exact_selected_q3(self):
        import os
        from trottertracks import rpe_local_audit_pilot as pilot

        local = dict(host_id='local', **{pilot.UNIFIED:True, pilot.PBS_POLICY:
                     dict(job_id='job.pbs', allocation_dir='/pbs/a', memory_bytes=350*pilot.GIB)})
        ex = self.executor(independent_local_search=True, execution_hosts=['local'], local_worker=local)
        ex.state.budgets['METHOD'] = 'UNLIMITED'
        view = ex.for_method('METHOD')
        other, selected = self.proposal('other'), self.proposal('selected')
        facts = self.policy(ex, [(other, ['local']), (selected, ['local'])])
        view._enqueue(other, demand=True)
        view._enqueue(selected, demand=True)
        chosen = view.job_dir(selected).name
        report = dict(admitted_task_classes=['q3:class'], admitted_task_class_slots={'q3:class':1},
                      pbs_live_headroom=dict(jobs=[chosen], free_bytes=100*pilot.GIB,
                                             guard_bytes=8*pilot.GIB, occupied=0))
        poll = dict(host_id='local', slots=1, capacity=1, source_sha=ex.optimizer_source,
                    host_fingerprints={job: proof['local'] for job, proof in facts.items()},
                    resource_report=report)
        with patch.dict(os.environ, PBS_JOBID='job.pbs', RPE_PBS_Q3_ALLOCATION_DIR='/pbs/a'), patch.object(
                ex, '_task_resource_class', return_value='q3:class'):
            assignment, = ex.rpc('/v1/poll', poll)['assignments']
        assert assignment['job_id'] == chosen and assignment[pilot.UNIFIED] is True
        assert ex.store.row(view.job_dir(other).name)['state'] == 'QUEUED'

    def test_live_pbs_reselects_within_measured_budget_when_preferred_proofs_expire(self):
        from trottertracks import rpe_local_audit_pilot as pilot

        allocation = dict(job_id='job.pbs', allocation_dir='/pbs/a', memory_bytes=350*pilot.GIB)
        local = dict(host_id='local', prefetch_before_poll=True, slots=3,
                     **{pilot.UNIFIED: True, pilot.PBS_POLICY: allocation})
        ex = self.executor(max_concurrent='auto', independent_local_search=True,
                           execution_hosts=['local'], local_worker=local)
        ex.state.budgets['METHOD'] = 'UNLIMITED'
        view = ex.for_method('METHOD')
        names = ('expired', 'preferred', 'expired-during-poll', 'over-cpu', 'fits', 'other')
        proposals = {name: self.proposal(name) for name in names}
        facts = self.policy(ex, [(proposal, ['local']) for proposal in proposals.values()])
        for proposal in proposals.values():
            view._enqueue(proposal, demand=True)
        ids = {name: view.job_dir(proposal).name for name, proposal in proposals.items()}
        preferred = names[:3]
        # The worker bounds replacements by the CPU charge of its actual
        # offer. Give the expired proposal two cores so the fitting
        # replacement fits after the measured preferred charge.
        report = dict(limits={}, feedback=dict(live_headroom_ready=[
            dict(job=ids[name], cpu=2 if name == 'expired' else 1, age=0, seconds=1, **{'class': name})
            for name in preferred]))
        resources = dict(allocation_bounds_complete=True, allowed_cpu_count=12, observed_live_cpu_cores=7.5,
                         machine_mem_available_bytes=100*pilot.GIB, machine_mem_total_bytes=350*pilot.GIB,
                         clock=dict(monotonic=2))
        peaks = {'preferred': dict(measured_q3_cpu=True, average_cpu_cores=1.2),
                 'over-cpu': dict(dp_workers=4), 'fits': dict(dp_workers=3)}
        now = time.monotonic()
        checked = {job: now for job in facts}
        checked[ids['expired']] = now - C.NATIVE_READINESS_SECONDS - 1
        native_facts = ex._native_worker_facts

        def facts_at_selection(jobs=None):
            current = native_facts(jobs)
            if jobs is not None and not isinstance(jobs, dict):
                current.pop(ids['expired-during-poll'], None)
            return current

        with patch.dict('os.environ', PBS_JOBID='job.pbs', RPE_PBS_Q3_ALLOCATION_DIR='/pbs/a'), patch.object(
                ex, '_task_resource_class', side_effect=lambda row, host: row['request']['configuration_id']), patch.object(
                ex, '_declared_task_cpu', return_value=1), patch.object(
                ex, '_native_worker_facts', side_effect=facts_at_selection):
            pilot.unified_offer(local, report, [], resources, deque([(1, 100*pilot.GIB)]), peaks)
            self.assertEqual(report['pbs_live_headroom']['jobs'], [ids[name] for name in preferred])
            poll = dict(host_id='local', slots=report['slots'], capacity=report['capacity'],
                        source_sha=ex.optimizer_source, resource_report=report,
                        host_fingerprints={job: proof['local'] for job, proof in facts.items()},
                        native_readiness_checked_at=checked)
            assigned = ex.rpc('/v1/poll', poll)['assignments']

        self.assertEqual([assignment['job_id'] for assignment in assigned], [ids['preferred'], ids['fits']])
        for name in ('expired', 'expired-during-poll', 'over-cpu', 'other'):
            self.assertEqual(ex.store.row(ids[name])['state'], 'QUEUED')

    def test_live_pbs_backfills_an_unused_compile_offer_with_newly_ready_q3(self):
        from trottertracks import rpe_local_audit_pilot as pilot

        allocation = dict(job_id='job.pbs', allocation_dir='/pbs/a', memory_bytes=350*pilot.GIB)
        local = dict(host_id='local', prefetch_before_poll=True, slots=3,
                     parallel_hchain_readiness=True, **{pilot.UNIFIED: True, pilot.PBS_POLICY: allocation})
        ex = self.executor(max_concurrent='auto', independent_local_search=True,
                           execution_hosts=['local'], local_worker=local)
        ex.state.budgets['METHOD'] = 'UNLIMITED'
        view = ex.for_method('METHOD')
        proposal = self.proposal('ready-after-offer')
        facts = self.policy(ex, [(proposal, ['local'])])
        view._enqueue(proposal, demand=True)
        job = view.job_dir(proposal).name
        report = dict(limits={}, readiness_headroom_limit=1, **{pilot.PHASED_Q3: True},
                      feedback=dict(live_headroom_ready=[
                          dict(job='compile-no-longer-available', cpu=2, age=0, seconds=1,
                               **{'class': 'preparation:compile:HCHAIN_SCOPED:source'})]))
        resources = dict(allocation_bounds_complete=True, allowed_cpu_count=12, observed_live_cpu_cores=8,
                         machine_mem_available_bytes=100*pilot.GIB, machine_mem_total_bytes=350*pilot.GIB,
                         clock=dict(monotonic=2))
        with patch.dict(os.environ, PBS_JOBID='job.pbs', RPE_PBS_Q3_ALLOCATION_DIR='/pbs/a'), patch.object(
                ex, '_declared_task_cpu', return_value=1):
            pilot.unified_offer(local, report, [], resources, deque([(1, 100*pilot.GIB)]), {})
            self.assertEqual(report['pbs_live_headroom']['jobs'], ['compile-no-longer-available'])
            poll = dict(host_id='local', slots=report['slots'], capacity=report['capacity'],
                        source_sha=ex.optimizer_source, resource_report=report,
                        native_readiness_checked_at={}, native_prefetch_active=True,
                        native_preparation_prefetch_active=True)
            first = ex.rpc('/v1/poll', poll)
            self.assertEqual(first['assignments'], [])
            if first.get('dispatch_deferred') == 'QUEUE_SNAPSHOT_PENDING':
                ex.native_dispatch_snapshot.result(timeout=3)
            assignment, = ex.rpc('/v1/poll', dict(poll, host_fingerprints={job: facts[job]['local']},
                                                native_readiness_checked_at={job: time.monotonic()}))['assignments']
        self.assertEqual(assignment['job_id'], job)
        self.assertTrue(assignment[pilot.UNIFIED])

    def test_native_determination_requires_restored_terminal_and_current_offer(self):
        from trottertracks import rpe_local_audit_pilot as pilot
        allocation = dict(job_id='job.pbs', allocation_dir='/pbs/a', memory_bytes=350*pilot.GIB)
        local = dict(host_id='local', prefetch_before_poll=True, slots=3, parallel_hchain_readiness=True,
                     **{pilot.UNIFIED: True, pilot.PBS_POLICY: allocation})
        ex = self.executor(independent_local_search=True, execution_hosts=['local'], local_worker=local,
                           local_result_manifest=True, hchain_parallel_terminal=True)
        terminal, price = [ex.submit_preparation(dict(method='METHOD', route=dict(kind='preparation'),
            preparation=dict(stage='determination', provider='HCHAIN_DETERMINATION', artificial=True,
                             command=['ARTIFICIAL_ONLY'], outputs=[name])), budget=8, approved=True)
            for name in ('terminal.json', 'price.json')]
        live = dict(jobs=[price, terminal], free_bytes=200*pilot.GIB, guard_bytes=8*pilot.GIB)
        report = dict(mode='AUTO', separate_task_resources=True, pbs_live_headroom=live)
        offer = dict(slots=2, capacity=2, source_sha=self.source, host_id='local', resource_report=report,
                     native_prefetch_active=True, native_preparation_prefetch_active=True,
                     native_readiness_checked_at={})
        with (patch.dict(os.environ, PBS_JOBID='job.pbs', RPE_PBS_Q3_ALLOCATION_DIR='/pbs/a'),
              patch.object(ex, '_schedule_live_ready_feedback'), patch.object(ex, '_timing_queue'),
              patch.object(ex, '_declared_task_cpu', return_value=1)):
            ex.rpc('/v1/poll', dict(offer, slots=0, observe_only=True))
            for job in (terminal, price):
                proof = dict(request_sha256=ex.store.row(job)['request_sha256'])
                ex.rpc('/v1/readiness', dict(host_id='local', source_sha=self.source, observations={
                    job: dict(checked_at=time.monotonic(), **proof, facts=proof)}))
            ex._refresh_live_ready_feedback('local')
            self.assertFalse(ex.state.live_ready_feedback['live_headroom_ready'])
            ex.parallel_terminal_jobs = frozenset([terminal])
            ex._refresh_live_ready_feedback('local')
            feedback = ex._dispatch_capacity_feedback('local')
            self.assertEqual([r['job'] for r in feedback['live_headroom_ready']], [terminal])
            report['feedback'] = dict(feedback, screen_revision=feedback['screen_revision']-1)
            self.assertFalse(ex.rpc('/v1/poll', offer)['assignments'])
            report['feedback'] = feedback
            self.assertEqual([a['job_id'] for a in ex.rpc('/v1/poll', offer)['assignments']], [terminal])
            self.assertEqual(ex.store.row(price)['state'], 'QUEUED')

    def test_native_mixed_offer_keeps_the_grid_and_delivers_claims_during_full_queue_wait(self):
        from trottertracks import rpe_local_audit_pilot as pilot, rpe_scaled_shots as shots

        allocation = dict(job_id='job.pbs', allocation_dir='/pbs/a', memory_bytes=350*pilot.GIB)
        local = dict(host_id='local', prefetch_before_poll=True, slots=3,
                     parallel_hchain_readiness=True, **{pilot.UNIFIED: True, pilot.PBS_POLICY: allocation})
        ex = self.executor(max_concurrent=3, independent_local_search=True, execution_hosts=['local'],
                           local_worker=local, local_result_manifest=True)
        ex.state.budgets['METHOD'] = 'UNLIMITED'
        ex.state.width_preparation_progress_priority = True
        view = ex.for_method('METHOD')
        low, ready = self.proposal('unproved-low'), self.proposal('newly-verified')
        for proposal, k in ((low, -10), (ready, -9)):
            proposal['origin'] = dict(kind=shots.RULE, aliases=[dict(kind='GRID', k=k, divisor=4)])
        facts = self.policy(ex, [(low, ['local']), (ready, ['local'])])
        low_job, q3_job = [view._enqueue(proposal, demand=True).job.name for proposal in (low, ready)]
        compile_job, unproved_compile = [ex.submit_preparation(dict(method='METHOD', route=dict(kind='preparation'),
            preparation=dict(stage='compile', provider='HCHAIN_SCOPED', artificial=True,
                             command=['ARTIFICIAL_ONLY'], outputs=[name])), budget=8, approved=True)
            for name in ('ready.json', 'unproved.json')]
        compile_proof = dict(request_sha256=ex.store.row(compile_job)['request_sha256'])
        offer = dict(slots=2, capacity=2, source_sha=self.source, host_id='local', native_prefetch_active=True,
                     native_preparation_prefetch_active=True, native_readiness_checked_at={},
                     resource_report=dict(mode='AUTO', separate_task_resources=True, **{pilot.PHASED_Q3: True},
                         pbs_live_headroom=dict(jobs=[compile_job, 'no-longer-queued'], free_bytes=200*pilot.GIB,
                             guard_bytes=8*pilot.GIB, **{pilot.LIVE_SELECTION_BUDGET: dict(
                                 cpu=4, launches=2, preflights=0, admissions=2, preflight_replacements=1,
                                 measured_cpu={})})))

        def publish(job, proof):
            ex.rpc('/v1/readiness', dict(host_id='local', source_sha=self.source, observations={
                job: dict(checked_at=time.monotonic(), request_sha256=proof['request_sha256'], facts=proof)}))

        feedback_started, release_feedback = threading.Event(), threading.Event()
        calculate_feedback = ex._capacity_feedback

        def slow_feedback(*args, **kwargs):
            feedback_started.set()
            self.assertTrue(release_feedback.wait(5))
            return calculate_feedback(*args, **kwargs)

        with (patch.dict(os.environ, PBS_JOBID='job.pbs', RPE_PBS_Q3_ALLOCATION_DIR='/pbs/a'),
              patch.object(ex, '_schedule_live_ready_feedback'), patch.object(ex, '_timing_queue'),
              patch.object(ex, '_declared_task_cpu', return_value=1)):
            ex.rpc('/v1/poll', dict(offer, slots=0, observe_only=True))
            publish(compile_job, compile_proof)
            with (ThreadPoolExecutor(max_workers=1) as publisher,
                  patch.object(ex, '_capacity_feedback', side_effect=slow_feedback),
                  patch.object(ex, '_native_offer_snapshot', side_effect=AssertionError('waited for full queue'))):
                feedback = publisher.submit(ex._refresh_live_ready_feedback, 'local')
                try:
                    self.assertTrue(feedback_started.wait(2))
                    # The unproved low Q3 anchors the grid. Unproved
                    # compile rows stay in dedicated readiness.
                    self.assertEqual(set(ex.state.live_ready_dispatch_order), {low_job, q3_job, compile_job})
                    self.assertNotIn(unproved_compile, ex.state.live_ready_queue_rows[1])
                    publish(q3_job, facts[q3_job]['local'])
                    response = ex.rpc('/v1/poll', offer)
                    self.assertEqual([item['job_id'] for item in response['assignments']], [compile_job, q3_job])
                    self.assertFalse(feedback.done())
                    # A lost HTTP response must replay the same committed owners.
                    replay = ex.rpc('/v1/poll', offer)
                    self.assertEqual({(item['job_id'], item['attempt_id']) for item in replay['assignments']},
                                     {(item['job_id'], item['attempt_id']) for item in response['assignments']})
                finally:
                    release_feedback.set()
                feedback.result(timeout=3)
            self.assertEqual(ex.store.row(low_job)['state'], 'QUEUED')
            self.assertEqual(ex.store.row(unproved_compile)['state'], 'QUEUED')
            view._enqueue(self.proposal('new-grid-membership'), demand=True)
            budget = pilot.LiveSelectionBudget.from_offer(offer['resource_report']['pbs_live_headroom'])
            self.assertIsNone(ex._published_native_offer_snapshot([low_job], budget, {}))

    def test_published_offer_rechecks_new_q3_front_without_waiting_for_unrelated_compile(self):
        from trottertracks import rpe_local_audit_pilot as pilot, rpe_scaled_shots as shots

        allocation = dict(job_id='job.pbs', allocation_dir='/pbs/a', memory_bytes=350*pilot.GIB)
        local = dict(host_id='local', prefetch_before_poll=True, slots=2, parallel_hchain_readiness=True,
                     **{pilot.UNIFIED: True, pilot.PBS_POLICY: allocation})
        ex = self.executor(max_concurrent=2, independent_local_search=True, execution_hosts=['local'],
                           local_worker=local, local_result_manifest=True)
        ex.state.budgets['METHOD'] = 'UNLIMITED'
        view = ex.for_method('METHOD')
        low, far = self.proposal('new-small-grid-point'), self.proposal('previous-grid-head')
        for proposal, k in ((low, -12), (far, -4)):
            proposal['origin'] = dict(kind=shots.RULE, aliases=[dict(kind='GRID', k=k, divisor=4)])
        facts = self.policy(ex, [(far, ['local']), (low, ['local'])])
        far_id = view._enqueue(far, demand=True).job.name
        low_id = view.job_dir(low).name
        poll = dict(host_id='local', source_sha=self.source, slots=1, capacity=2, native_prefetch_active=True,
                    native_preparation_prefetch_active=True, native_readiness_checked_at={},
                    resource_report=dict(mode='AUTO', separate_task_resources=True, **{pilot.PHASED_Q3: True},
                        pbs_live_headroom=dict(jobs=['finished-compile'], free_bytes=200*pilot.GIB,
                            guard_bytes=8*pilot.GIB, **{pilot.LIVE_SELECTION_BUDGET: dict(
                                cpu=2, launches=1, preflights=0, admissions=1, preflight_replacements=1,
                                measured_cpu={})})))

        def publish(job):
            proof = facts[job]['local']
            ex._record_native_readiness({job: dict(checked_at=time.monotonic(), request_sha256=proof['request_sha256'],
                                                   facts=proof)})

        owner_inputs = ex.store.allocation_owner_inputs

        def insert_q3(owners):
            view._enqueue(low, demand=True)
            publish(low_id)
            return owner_inputs(owners)

        def insert_compile(owners):
            ex.submit_preparation(dict(method='METHOD', route=dict(kind='preparation'),
                preparation=dict(stage='compile', artificial=True, command=['ARTIFICIAL_ONLY'], outputs=['ready.json'])),
                budget=8, approved=True)
            return owner_inputs(owners)

        def revoke_during_resource_plan(*_):
            ex._record_native_readiness({far_id: dict(checked_at=time.monotonic(),
                request_sha256=facts[far_id]['local']['request_sha256'], facts=None)})
            return 1

        with (patch.dict(os.environ, PBS_JOBID='job.pbs', RPE_PBS_Q3_ALLOCATION_DIR='/pbs/a'),
              patch.object(ex, '_schedule_live_ready_feedback'), patch.object(ex, '_timing_queue'),
              patch.object(ex, '_declared_task_cpu', return_value=1)):
            ex.rpc('/v1/poll', dict(poll, slots=0, observe_only=True))
            publish(far_id)
            ex._refresh_live_ready_feedback('local')
            budget = pilot.LiveSelectionBudget.from_offer(poll['resource_report']['pbs_live_headroom'])
            self.assertIsNotNone(ex._published_native_offer_snapshot([far_id], budget, {}))
            ex.set_hchain_preparation_priority({}, kappa=({far['configuration_id']: (2, False, 4)}, {}))
            self.assertIsNone(ex._published_native_offer_snapshot([far_id], budget, {}))
            ex._refresh_live_ready_feedback('local')

            def change_kappa(owners):
                ex.set_hchain_preparation_priority({}, kappa=({far['configuration_id']: (1, False, 4)}, {}))
                return owner_inputs(owners)

            with patch.object(ex.store, 'allocation_owner_inputs', side_effect=change_kappa):
                response = ex.rpc('/v1/poll', poll)
            self.assertEqual(response.get('dispatch_deferred'), 'QUEUE_SNAPSHOT_CHANGED')
            self.assertEqual(response['assignments'], [])
            self.assertIsNone(ex.store.row(far_id)['attempt_id'])
            ex._refresh_live_ready_feedback('local')
            claim = ex.store.claim

            def change_kappa_after_plan(*args, **kwargs):
                ex.set_hchain_preparation_priority({}, kappa=({}, {}))
                return claim(*args, **kwargs)

            with patch.object(ex.store, 'claim', side_effect=change_kappa_after_plan) as commit:
                response = ex.rpc('/v1/poll', poll)
            commit.assert_called_once()
            self.assertEqual(response.get('dispatch_deferred'), 'QUEUE_SNAPSHOT_CHANGED')
            self.assertEqual(response['assignments'], [])
            self.assertIsNone(ex.store.row(far_id)['attempt_id'])
            ex._refresh_live_ready_feedback('local')
            with (patch.object(ex, '_native_offer_snapshot', side_effect=AssertionError('read the full queue')),
                  patch.object(ex, '_declared_task_cpu', side_effect=revoke_during_resource_plan) as revoke):
                self.assertEqual(ex.rpc('/v1/poll', poll)['assignments'], [])
                revoke.assert_called()
            self.assertIsNone(ex.store.row(far_id)['attempt_id'])
            publish(far_id)
            with patch.object(ex.store, 'allocation_owner_inputs', side_effect=insert_q3):
                initial = ex.rpc('/v1/poll', poll)
            self.assertEqual(initial.get('dispatch_deferred'), 'QUEUE_SNAPSHOT_CHANGED')
            self.assertEqual(initial['assignments'], [])
            self.assertIsNone(ex.store.row(far_id)['attempt_id'])
            ex._refresh_live_ready_feedback('local')
            with (patch.object(ex, '_native_offer_snapshot', side_effect=AssertionError('read the full queue')),
                  patch.object(ex.store, 'allocation_owner_inputs', side_effect=insert_compile)):
                assignment, = ex.rpc('/v1/poll', poll)['assignments']
            self.assertEqual(assignment['job_id'], low_id)

    def test_q3_waits_for_host_admission_and_claims_original_request_once(self):
        ex = self.executor(controller_parallel=True, live_q3_readiness=True,
                           local_worker=dict(host_id='local', slots=0))
        view = ex.for_method('METHOD')
        proposal = self.proposal('temporarily-unavailable')
        job = view.job_dir(proposal)
        self.policy(ex, [])
        ex.hosts['local'] = dict(accepting_new_jobs=False)
        fingerprint = dict(source_manifest=ex.source_manifest)

        def probe(command, payload):
            assignment = payload['assignment']
            if assignment['request']['configuration_id'] == 'rejected':
                result = dict(status='HOLD', reason='Fixed input differs')
            else:
                result = dict(status='PASS', fingerprint=fingerprint, profile=payload['profile'],
                              request_sha256=assignment['request_sha256'])
            return SimpleNamespace(returncode=0, stdout=json.dumps(result))

        def wait_for_probe():
            with ex.state.cv:
                self.assertTrue(ex.state.cv.wait_for(lambda: not ex.live_readiness_inflight, timeout=5))

        with patch('trottertracks.rpe_live_q3_readiness.run_local_readiness_probe', side_effect=probe) as checker:
            view.answer_now(proposal)
            wait_for_probe()
            waiting = view.answer_now(proposal)
            self.assertEqual(waiting['status'], 'DISPATCH_PENDING')
            self.assertEqual(waiting['reason'], 'Q3_NO_ACCEPTING_PROBE_HOST')
            self.assertEqual(waiting['calls'], 0)
            self.assertIsNone(ex.store.row(job.name))
            checker.assert_not_called()
            self.assertTrue(view.await_dispatch([waiting]))

            receipt_path = self.run/'distributed'/'q3-readiness'/job.name/'READINESS.json'
            original = json.loads(receipt_path.read_text())['assignment']
            with ex.state.cv:
                ex.hosts['local']['accepting_new_jobs'] = True
                ex.state.cv.notify_all()
            view.answer_now(proposal)
            wait_for_probe()
            view.answer_now(proposal)
            row = ex.store.row(job.name)
            self.assertEqual(row['state'], 'QUEUED')
            self.assertEqual(row['request'], original['request'])
            self.assertEqual(row['request_sha256'], original['request_sha256'])
            claimed, = self.poll(ex, 'local', {job.name: fingerprint})['assignments']
            self.assertEqual(claimed['job_id'], job.name)
            replay, = self.poll(ex, 'local', {job.name: fingerprint})['assignments']
            self.assertEqual(replay['attempt_id'], claimed['attempt_id'])
            request = claimed['request']
            allocation = [dict(m=m, N_X=x, N_Y=y) for m, (x, y) in enumerate(zip(request['N_X'], request['N_Y']))]
            bound = O.enc(Fraction(1, 2))
            outcome = dict(status=O.PASS, MSE_lower=bound, MSE_upper=bound, artificial=True,
                           identity=dict(request['expected'], allocation=allocation, contract_matches=True))
            files = {'OUTCOME.json': outcome, 'PROCESS_RETURN.json': dict(returncode=0, signal=None)}
            result = dict(host_id='local', job_id=job.name, attempt_id=claimed['attempt_id'],
                          request_sha256=claimed['request_sha256'],
                          files={name: base64.b64encode(json.dumps(value).encode()).decode() for name, value in files.items()})
            self.assertFalse(ex.rpc('/v1/complete', result)['duplicate'])
            self.assertEqual(view.answer_now(proposal)['status'], O.PASS)
            self.assertIsNotNone(ex.store.row(job.name)['adopted_epoch'])
            self.assertEqual(ex.store.counts('METHOD'), 1)

            rejected = self.proposal('rejected')
            view.answer_now(rejected)
            wait_for_probe()
            self.assertEqual(view.answer_now(rejected)['status'], 'HOST_ELIGIBILITY_HOLD')
            self.assertIsNone(ex.store.row(view.job_dir(rejected).name))

    def test_synchronous_scaled_search_defers_unavailable_probe_host(self):
        ex = self.executor(live_q3_readiness=True, local_worker=dict(host_id='local', slots=0))
        view = ex.for_method('METHOD')
        view.defer_probe_host_wait = True
        proposal = self.proposal('synchronous-host-wait')
        self.policy(ex, [])
        ex.hosts['local'] = dict(accepting_new_jobs=False)
        job = view.job_dir(proposal)

        with patch('trottertracks.rpe_live_q3_readiness.run_local_readiness_probe') as checker:
            waiting = view.answer(proposal)
            self.assertEqual(waiting, dict(status='DISPATCH_PENDING', reason='Q3_NO_ACCEPTING_PROBE_HOST',
                                           job_id=job.name, calls=0))
            self.assertTrue(view.await_dispatch([waiting]))
            self.assertIsNone(ex.store.row(job.name))
            checker.assert_not_called()

    def test_selective_dispatch_wait_returns_exactly_the_changed_deferrals(self):
        """P5: re-answer only deferred heads whose answer can differ; never miss one."""
        ex = self.executor()
        view = ex.for_method('METHOD')
        first, second = self.proposal('first'), self.proposal('second')
        facts = self.policy(ex, [(first, ['local']), (second, ['local'])])
        waiting = [view.answer_now(p) for p in (first, second)]
        self.assertEqual([w['reason'] for w in waiting], ['Q3_PREFLIGHT_OR_RESULT_PENDING'] * 2)
        jobs = [view.job_dir(p).name for p in (first, second)]
        # Unfinished uncancelled tasks: the wake-up re-answers nothing, and a
        # changed probe revision is recorded as a re-answer would record it.
        with ex.state.cv:
            ex.state.probe_revision = getattr(ex.state, 'probe_revision', 0) + 1
        self.assertEqual(view.await_dispatch(waiting, selective=True), frozenset())
        self.assertEqual({w['probe_revision'] for w in waiting}, {ex.state.probe_revision})
        self.assertEqual([view.answer_now(p)['status'] for p in (first, second)], ['DISPATCH_PENDING'] * 2)
        # The ordinary boolean protocol is unchanged.
        self.assertIs(view.await_dispatch(waiting), True)

        claimed, = self.poll(ex, 'local', {jobs[0]: facts[jobs[0]]['local']})['assignments']
        self.assertEqual(claimed['job_id'], jobs[0])
        self.assertEqual(view.await_dispatch(waiting, selective=True), frozenset())  # RUNNING
        request = claimed['request']
        allocation = [dict(m=m, N_X=x, N_Y=y) for m, (x, y) in enumerate(zip(request['N_X'], request['N_Y']))]
        bound = O.enc(Fraction(1, 2))
        outcome = dict(status=O.PASS, MSE_lower=bound, MSE_upper=bound, artificial=True,
                       identity=dict(request['expected'], allocation=allocation, contract_matches=True))
        files = {'OUTCOME.json': outcome, 'PROCESS_RETURN.json': dict(returncode=0, signal=None)}
        self.assertFalse(ex.rpc('/v1/complete', dict(
            host_id='local', job_id=jobs[0], attempt_id=claimed['attempt_id'],
            request_sha256=claimed['request_sha256'],
            files={name: base64.b64encode(json.dumps(value).encode()).decode()
                   for name, value in files.items()}))['duplicate'])
        self.assertEqual(view.await_dispatch(waiting, selective=True), frozenset({jobs[0]}))
        self.assertEqual(view.answer_now(first)['status'], O.PASS)
        self.assertEqual(view.answer_now(second)['status'], 'DISPATCH_PENDING')

        # A retired reservation and an unidentified deferral are both re-answered.
        with ex.state.cv:
            ex._cancel(ex.state.tasks[view.job_dir(second)], cancellation=dict(reason='TEST'))
        self.assertEqual(view.await_dispatch(waiting, selective=True), frozenset(jobs))
        # With nothing left to wait for, both protocols end the wait.
        self.assertIs(view.await_dispatch(waiting[1:], selective=True), False)
        self.assertIs(view.await_dispatch(waiting[1:]), False)
        self.assertIs(view.await_dispatch([waiting[0], dict(waiting[1], job_id=None)], selective=True), True)

    def test_standby_retries_after_host_admission_returns_without_a_new_offer(self):
        ex = self.executor(controller_parallel=True, live_q3_readiness=True,
                           local_worker=dict(host_id='local', slots=0))
        view = ex.for_method('METHOD')
        proposal = self.proposal('standby-waiting-for-host')
        job = view.job_dir(proposal)
        self.policy(ex, [])
        ex.hosts['local'] = dict(accepting_new_jobs=False)

        def probe(command, payload):
            assignment = payload['assignment']
            result = dict(status='PASS', fingerprint=dict(source_manifest=ex.source_manifest),
                          profile=payload['profile'], request_sha256=assignment['request_sha256'])
            return SimpleNamespace(returncode=0, stdout=json.dumps(result))

        def wait_for_probe():
            with ex.state.cv:
                self.assertTrue(ex.state.cv.wait_for(lambda: not ex.live_readiness_inflight, timeout=5))

        with patch('trottertracks.rpe_live_q3_readiness.run_local_readiness_probe', side_effect=probe) as checker:
            view.prefetch_standby(None, [proposal], retain_independent=True)
            wait_for_probe()
            view._fill_standby()
            self.assertEqual(list(view.standby), [proposal])
            self.assertFalse(view._standby_can_fill())
            self.assertIsNone(ex.store.row(job.name))
            checker.assert_not_called()
            receipt = self.run/'distributed'/'q3-readiness'/job.name/'READINESS.json'
            original = json.loads(receipt.read_text())['assignment']

            with ex.state.cv:
                ex.hosts['local']['accepting_new_jobs'] = True
                # No readiness result or replacement selector offer has arrived.
                self.assertEqual(view._awaiting_probe_revision, ex.state.probe_revision)
                view._standby_probe_retry_at = 0
            view._fill_standby()
            wait_for_probe()
            view._fill_standby()
            row = ex.store.row(job.name)
            self.assertEqual(row['state'], 'QUEUED')
            self.assertEqual(row['request_sha256'], original['request_sha256'])
            self.assertEqual(row['request'], original['request'])
            self.assertEqual(list(view.standby), [])
            checker.assert_called_once()

    def test_challenge_then_current_fingerprint_and_runtime_change_hold(self):
        ex = self.executor();view = ex.for_method('METHOD');p = self.proposal('current')
        facts = self.policy(ex, [(p,['a'])]);task = view._enqueue(p, demand=True)
        pending = self.poll(ex,'a')
        self.assertEqual(pending['assignments'],[])
        self.assertNotIn('attempt_id',pending['eligibility_challenges'][0])
        self.assertFalse((task.job/'LAUNCH.json').exists())
        changed = dict(facts[task.job.name]['a'],runtime='CHANGED')
        self.assertEqual(self.poll(ex,'a',{task.job.name:changed})['assignments'],[])
        self.assertEqual(ex.store.counts('METHOD'),0)
        self.assertEqual(view.answer(p)['status'],'HOST_ELIGIBILITY_HOLD')

    def test_probe_limit_rotates_to_independent_queued_requests(self):
        ex = self.executor(); view = ex.for_method('METHOD')
        proposals = [self.proposal(f'probe-{i}') for i in range(4)]
        self.policy(ex, [(proposal, ['a']) for proposal in proposals])
        for proposal in proposals:
            view._enqueue(proposal)
        replies = [self.poll(ex, 'a') for _ in proposals]
        self.assertTrue(all(not row['assignments'] and len(row['eligibility_challenges']) == 1 for row in replies))
        visited = {row['eligibility_challenges'][0]['job_id'] for row in replies}
        self.assertEqual(visited, {view.job_dir(proposal).name for proposal in proposals})

    def test_busy_only_pass_host_waits_without_assigning_unsupported_host(self):
        ex = self.executor();view = ex.for_method('METHOD');p = self.proposal('busy')
        facts = self.policy(ex, [(p,['a'])]);task = view._enqueue(p, demand=True)
        current = {task.job.name:facts[task.job.name]['a']}
        self.assertEqual(self.poll(ex,'a',current,slots=0)['assignments'],[])
        self.assertEqual(self.poll(ex,'b',slots=1)['assignments'],[])
        waiting = ex.store.row(task.job.name)
        self.assertEqual(waiting['state'],'QUEUED')
        self.assertIsNone(waiting['host_id'])
        self.assertEqual(ex.store.counts('METHOD'),1)
        self.assertFalse((task.job/'LAUNCH.json').exists())
        acquired = self.poll(ex,'a',current,slots=1)['assignments']
        self.assertEqual([row['job_id']for row in acquired],[task.job.name])
        self.assertEqual(acquired[0]['request_sha256'],waiting['request_sha256'])

    def test_missing_host_never_blocks_an_independent_assignment_or_retries_unknown(self):
        ex = self.executor(required_hosts=['offline-host'])
        view = ex.for_method('METHOD')
        lost, ready = self.proposal('lost'), self.proposal('independent')
        facts = self.policy(ex, [(lost, ['a']), (ready, ['b'])])
        owned = view._enqueue(lost, demand=True)
        first, = self.poll(ex, 'a', {owned.job.name: facts[owned.job.name]['a']})['assignments']
        ex.rpc('/v1/state', dict(host_id='a', job_id=first['job_id'], attempt_id=first['attempt_id'],
                                 state='UNKNOWN', detail=dict(reason='ARTIFICIAL_EXIT_MISSING')))
        status = view.answer(lost)
        self.assertEqual((status['status'], status['failure_scope']), ('UNKNOWN', 'CONFIGURATION'))
        self.assertEqual(view.scope_unknown(view.job_dir(ready), ready, status)['failure_scope'], 'GLOBAL')
        independent = view._enqueue(ready, demand=True)
        second, = self.poll(ex, 'b', {independent.job.name: facts[independent.job.name]['b']})['assignments']
        self.assertEqual(second['job_id'], independent.job.name)
        self.assertEqual(self.poll(ex, 'a', {owned.job.name: facts[owned.job.name]['a']})['assignments'], [])
        self.assertEqual(ex.store.row(owned.job.name)['attempt_id'], first['attempt_id'])
        self.assertEqual(ex.store.row(owned.job.name)['state'], 'UNKNOWN')

    def test_interim_selector_yield_keeps_queue_until_user_stop(self):
        ex = self.executor(work_conserving_search=True)
        view = ex.for_method('METHOD')
        proposal = self.proposal('still-ready')
        self.policy(ex, [(proposal, ['a'])])
        task = view._enqueue(proposal, demand=True)
        ready = SimpleNamespace(has_new=lambda method: False)

        def select(*args, **kwargs):
            return {'METHOD': dict(stop_reason='WORK_SLICE_YIELDED', new_calls=0, budget={})}

        with patch.object(O, 'optimize', side_effect=select):
            C.optimize(ROOT, self.problem, executor=ex, methods=['METHOD'], context={},
                       ready_source=ready, close_executor=False)
            self.assertEqual(ex.store.row(task.job.name)['state'], 'QUEUED')
            (self.run/'STOP_REQUESTED.json').touch()
            C.optimize(ROOT, self.problem, executor=ex, methods=['METHOD'], context={},
                       ready_source=ready, close_executor=False)
        self.assertEqual(ex.store.row(task.job.name)['state'], 'CANCELLED')

    def test_assigned_recovery_bypasses_new_readiness_and_duplicate_acceptance_stays_once(self):
        ex = self.executor();view = ex.for_method('METHOD');p = self.proposal('owned')
        facts = self.policy(ex, [(p,['a'])]);task = view._enqueue(p, demand=True)
        assigned = self.poll(ex,'a',{task.job.name:facts[task.job.name]['a']})['assignments'][0]
        self.close(ex)
        resumed = self.executor(required_hosts=['a','offline-host'])
        replay = self.poll(resumed,'a',{task.job.name:dict(runtime='CHANGED')})['assignments'][0]
        self.assertEqual(replay['attempt_id'],assigned['attempt_id'])
        request = replay['request'];allocation=[dict(m=m,N_X=x,N_Y=y)for m,(x,y)in enumerate(zip(request['N_X'],request['N_Y']))]
        outcome=dict(status=O.PASS,MSE_lower=O.enc(Fraction(1,2)),MSE_upper=O.enc(Fraction(1,2)),
                     artificial=True,identity=dict(request['expected'],allocation=allocation,contract_matches=True))
        files={'OUTCOME.json':outcome,'PROCESS_RETURN.json':dict(returncode=0,signal=None)}
        complete=dict(host_id='a',job_id=replay['job_id'],attempt_id=replay['attempt_id'],request_sha256=replay['request_sha256'],
                      files={name:base64.b64encode(json.dumps(value).encode()).decode()for name,value in files.items()})
        self.assertFalse(resumed.rpc('/v1/complete',complete)['duplicate'])
        self.assertTrue(resumed.rpc('/v1/complete',complete)['duplicate'])
        self.assertEqual(resumed.store.counts('METHOD'),1)
        self.assertEqual(sum(e['event']=='ACCEPT'for e in resumed.store.events()),1)

    def test_separate_fixed_computation_source_keeps_request_source(self):
        fixed = ROOT.parent/'rpe-distributed-q3-source-28d976b99'
        if not fixed.exists(): self.skipTest('fixed computation checkout is not available in this environment')
        sha='28d976b99cdf8329adcc1b79327e329e947ef774'
        ex=self.executor(computation_root=str(fixed),computation_source=sha)
        p=self.proposal('separate');view=ex.for_method('METHOD')
        request=view.request(p,view.job_dir(p),view.route(p['configuration_id']))
        self.assertEqual(request['optimizer_source'],sha)
        self.assertEqual(ex.source_manifest,Q.source_manifest(fixed,sha))
        self.assertEqual(ex.worker_script,ROOT/'scripts/run_rpe_q3_worker.py')


if __name__ == '__main__':
    unittest.main()
