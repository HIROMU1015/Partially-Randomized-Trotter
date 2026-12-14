"""Synthetic controller failures at durable claim/completion boundaries.

No adapter is launched: outcomes stand in for already completed artificial jobs.
"""
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
import errno
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from trottertracks import rpe_method_optimizer as O
from trottertracks import rpe_q3_coordinator as Q
from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
from trottertracks import rpe_scaled_shots as S
from test_rpe_optimizer_concurrent import fixture


def test_rollover_report_reduction_preserves_unresolved_and_terminal_stops():
    from trottertracks.rpe_pbs_attempt_control import defer_rollover_reports

    assert defer_rollover_reports({'PR_DF': {'stop_reason':'USER_REQUESTED_STOP'}})
    assert not defer_rollover_reports({'PR_DF': {'stop_reason':'Q3_BUDGET_EXHAUSTED'}})
    assert not defer_rollover_reports({'PR_DF': {'stop_reason':'STALE_JOB_NEEDS_REVIEW'}})
    assert not defer_rollover_reports({'PR_DF': {'stop_reason':'USER_REQUESTED_STOP',
                                                    'execution_holds':[{'status':'UNKNOWN'}]}})
    yielded = dict(stop_reason='WORK_SLICE_YIELDED', new_calls=0)
    waiting = dict(stop_reason='UNRESOLVED_SCALED_SCOPE', new_calls=0,
                   scaled_shots=dict(scope_wait_is_replayable=True))
    assert defer_rollover_reports({'PR_DF': yielded, 'FULL_PF': waiting})
    assert not defer_rollover_reports({'PR_DF': dict(yielded, new_calls=1)})
    assert defer_rollover_reports({'PR_DF': dict(yielded, new_calls=23)}, progress_saved=True)
    assert not defer_rollover_reports({'PR_DF': dict(yielded, new_calls=23, prior_q3_holds=[{'status':'HELD'}])},
                                      progress_saved=True)
    assert not defer_rollover_reports({'PR_DF': {'stop_reason':'Q3_BUDGET_EXHAUSTED', 'new_calls':23}},
                                      progress_saved=True)
    assert not defer_rollover_reports({'FULL_PF': dict(waiting, scaled_shots={})})
    assert not defer_rollover_reports({'FULL_PF': dict(waiting, prior_q3_holds=[{'status':'HELD'}])})
    assert not defer_rollover_reports({'FULL_PF': dict(waiting,
        scaled_shots=dict(scope_wait_is_replayable=True, technical_recovery=[{'status':'UNKNOWN'}]))})



def test_hchain_rollover_defers_an_open_scaled_scope_replayed_from_the_ledger():
    from trottertracks.rpe_pbs_attempt_control import defer_rollover_reports

    groups = [dict(allocations=[dict(status='INCONCLUSIVE'), dict(status='PASS'), dict(status='PENDING')])]
    # 2026-12-10 H2/H4/H6: an open scope with adopted new calls, INCONCLUSIVE
    # outcomes and closure candidates forced a multi-GB rewrite at each switch.
    waiting = dict(stop_reason='UNRESOLVED_SCALED_SCOPE', new_calls=718, by_configuration=groups,
                   scaled_shots=dict(scope_wait_is_replayable=False), execution_holds=[])
    assert not defer_rollover_reports({'FULL_PF': waiting})
    assert defer_rollover_reports({'FULL_PF': waiting}, ledger_replayed=True)
    assert defer_rollover_reports({'PR_DF': dict(stop_reason='WORK_SLICE_YIELDED', new_calls=5),
                                   'FULL_PF': waiting}, ledger_replayed=True)
    for technical in ('TECHNICAL_HOLD', 'UNKNOWN'):
        held = dict(waiting, by_configuration=[dict(allocations=[dict(status=technical)])])
        assert not defer_rollover_reports({'FULL_PF': held}, ledger_replayed=True)
    for unresolved in (dict(execution_holds=[{'status': 'HELD'}]), dict(prior_q3_holds=[{'status': 'HELD'}]),
                       dict(scaled_shots=dict(technical_recovery=[{'status': 'UNKNOWN'}])),
                       dict(by_configuration=None)):
        assert not defer_rollover_reports({'FULL_PF': dict(waiting, **unresolved)}, ledger_replayed=True)
    for decision in ('SCALED_SHOT_GRID_COMPLETE', 'Q3_BUDGET_EXHAUSTED', 'UNKNOWN_RESULT', 'STALE_JOB_NEEDS_REVIEW'):
        assert not defer_rollover_reports({'FULL_PF': waiting, 'PR_DF': dict(stop_reason=decision, new_calls=0)},
                                          ledger_replayed=True)

def test_release_handoff_defers_reports_without_the_live_switch_behaviour(tmp_path, monkeypatch):
    # A same-RUN release resumes from this package's ledger like a live
    # switch; only report deferral follows from it (2026-12-10 H2/H6 drains).
    from trottertracks import rpe_pbs_attempt_control as control
    part = tmp_path/'part'
    part.mkdir()
    executor = object.__new__(DistributedExecutor)
    executor._controller_rollover_part = part
    monkeypatch.setenv(control.CONTROLLER_ROLLOVER_ENV, str(part))
    assert not executor._report_handoff_requested() and not control.report_handoff_for_run(part)
    (part/'STOP_REQUESTED.json').write_text(json.dumps(dict(
        reason='PBS_BLOCK_HANDOFF', requested_epoch=1., clock_id='c', release_update=dict(source='b'*40))))
    assert executor._report_handoff_requested() and not executor._controller_rollover_requested()
    assert control.report_handoff_for_run(part) and not control.controller_rollover_for_run(part)
    assert not control.report_handoff_for_run(tmp_path/'other')
    executor._local_controller_rollover = True
    assert not executor._report_handoff_requested()
    executor._local_controller_rollover = False
    (part/'STOP_REQUESTED.json').write_text(json.dumps(dict(reason='PBS_BLOCK_HANDOFF', requested_epoch=1., clock_id='c')))
    assert not executor._report_handoff_requested() and not control.report_handoff_for_run(part)


class ControllerFailures(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name) / 'run'
        self.executors = []
        self.addCleanup(self.close_all)
        self.source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        self.routes = {'PR_PAULI': [dict(kind='artificial', interpreter=sys.executable, configuration_ids='*',
            artificial=dict(weights=[1, 1], scale='1/1000', tau='1'))]}
        self.problem = dict(accuracy=dict(e=1), target=dict(energy_ha=0), rpe=dict(M=1))

    def test_pbs_startup_intervals_on_artificial_resume(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from trottertracks.rpe_startup_history import StartupHistory

        first = self.executor()
        self.enqueue(first, 'accepted')
        first.rpc('/v1/complete', self.completion(self.poll(first)['assignments'][0]))
        self.close_one(first)
        stream = StringIO()
        history = StartupHistory(wait_for_executor=True)
        with redirect_stdout(stream), patch.dict(os.environ, {'RPE_PBS_LOCAL_HORIZON': '{"host":"fixture"}'}):
            resumed = DistributedExecutor(ROOT, self.run, self.routes, {}, self.problem,
                optimizer_source=self.source, max_concurrent=2, budgets={'PR_PAULI': 8},
                distributed=dict(port=0, affinity_wait_seconds=0), startup_history=history)
            self.executors.append(resumed)
            self.assertFalse(self.poll(resumed)['assignments'])
            for name in ('first', 'second'):
                self.enqueue(resumed, name)
                self.assertEqual(len(self.poll(resumed)['assignments']), 1)
        events = [json.loads(line) for line in stream.getvalue().splitlines() if 'PBS_STARTUP_HISTORY' in line]
        expected = ['open_store', 'accepted_resume_job_keys', 'restore_legacy_jobs', 'resume_setup',
                    'resume_rows', 'restore_active',
                    'restore_accepted', 'distributed_start', 'first_poll', 'first_claim']
        self.assertEqual([r['stage'] for r in events], expected)
        for event in events:
            self.assertEqual(event['invocation'], resumed.invocation)
            if event['stage'] == 'open_store':
                self.assertLessEqual(event['end_seconds'], 0)
            else:
                self.assertLessEqual(0, event['start_seconds'])
            self.assertLessEqual(event['start_seconds'], event['end_seconds'])
            self.assertTrue(event['start_utc'].endswith('Z') and event['end_utc'].endswith('Z'))
        for event in (events[1], events[4]):
            self.assertEqual(event['accepted'], 1)
            self.assertIn('read_bytes', event)
        self.assertEqual(events[-1]['jobs'], 1)

    def test_pbs_handoff_preserves_unclaimed_job_for_resume_without_reselection(self):
        first = self.executor()
        queued = self.enqueue(first, 'queued-before-handoff')
        job = queued.job.name
        (self.run/'STOP_REQUESTED.json').write_text(json.dumps({'reason':'PBS_BLOCK_HANDOFF'}))
        self.assertTrue(first._user_stop_requested())
        self.assertEqual(queued.status,'CANCELLED')  # only invocation-local
        self.assertEqual(first.store.row(job)['state'],'QUEUED')
        self.assertIsNone(first.store.row(job)['attempt_id'])
        self.assertEqual(first.state.metrics['queued_retained'],1)
        self.assertEqual(first.state.metrics['queued_cancelled'],0)
        self.close_one(first)
        (self.run/'STOP_REQUESTED.json').unlink()
        resumed = self.executor()
        self.assertEqual(resumed.store.row(job)['state'],'QUEUED')
        assignment, = self.poll(resumed,1)['assignments']
        self.assertEqual(assignment['job_id'],job)
        self.assertEqual(resumed.store.counts('PR_PAULI'),1)

    def test_pbs_handoff_close_before_stop_poll_keeps_durable_reservations(self):
        first=self.executor()
        task=self.enqueue(first,'before-close-without-stop-poll')
        job=task.job.name
        (self.run/'STOP_REQUESTED.json').write_text(json.dumps({'reason':'PBS_BLOCK_HANDOFF'}))
        self.close_one(first)
        self.assertEqual(first.store.row(job)['state'],'QUEUED')
        self.assertIsNone(first.store.row(job)['attempt_id'])
        (self.run/'STOP_REQUESTED.json').unlink()
        resumed=self.executor()
        self.assertEqual(resumed.store.row(job)['state'],'QUEUED')

    def test_queue_observer_feedback_only_observes_a_stop(self):
        executor = self.executor(capacity=2)
        queued = self.enqueue(executor, 'queued-during-observation')
        self.poll(executor, 0)
        Q.atomic_json(self.run/'STOP_REQUESTED.json', dict(reason='PBS_BLOCK_HANDOFF'))
        with patch.object(executor, '_user_stop_requested',
                          side_effect=AssertionError('the observer applied a STOP')):
            feedback = executor._capacity_feedback_batch()
        self.assertIn('server1', feedback)
        self.assertEqual(queued.status, 'QUEUED')
        self.assertFalse(queued.event.is_set())
        self.assertEqual(executor.state.metrics['queued_retained'], 0)
        self.assertTrue(executor._user_stop_requested())
        self.assertEqual(executor.state.metrics['queued_retained'], 1)

    def test_controller_rollover_admits_new_work_and_adopts_live_owner_once(self):
        first = self.executor(capacity=2)
        old = self.enqueue(first, 'running-on-old-controller')
        queued = self.enqueue(first, 'queued-for-new-controller')
        original, = self.poll(first)['assignments']
        self.assertEqual(original['job_id'], old.job.name)
        first.rpc('/v1/state', dict(host_id='server1', job_id=old.job.name,
            attempt_id=original['attempt_id'], state='RUNNING', detail={}))
        first._controller_rollover_part = self.run
        # Publish the marker atomically, as the PBS rollover does. The queue
        # observer thread may read it at any moment; a half-written marker
        # is not a handoff and would cancel the queued reservation.
        Q.atomic_json(self.run/'STOP_REQUESTED.json', dict(
            reason='PBS_BLOCK_HANDOFF', controller_rollover=dict(protocol=1)))
        with patch('trottertracks.rpe_optimizer_concurrent.time.time', return_value=time.time()+600):
            first._check_worker_contact()
        with patch.object(first.store, 'row', side_effect=AssertionError('rollover read a queued row')):
            self.assertTrue(first._user_stop_requested())
        self.assertTrue(queued.event.is_set())
        self.assertEqual(first.state.metrics['queued_retained'], 1)
        self.assertFalse(old.event.is_set())
        self.assertIsNone(first.for_method('PR_PAULI').answer(self.proposal('running-on-old-controller')))
        self.assertEqual(self.poll(first)['assignments'], [])
        with ThreadPoolExecutor(max_workers=1) as pool:
            closing = pool.submit(first.finish)
            try:
                closing.result(timeout=5)
            finally:
                if not closing.done():
                    first.rpc('/v1/complete', self.completion(original))
        self.assertEqual(first.store.row(old.job.name)['state'], 'RUNNING')
        self.assertEqual(first.store.row(queued.job.name)['state'], 'QUEUED')
        (self.run/'STOP_REQUESTED.json').unlink()

        successor = self.executor(capacity=2)
        successor._controller_rollover_part = self.run
        successor.rpc('/v1/poll', dict(host_id='local', slots=0, source_sha=self.source))
        endpoint = json.loads((self.run/'distributed'/'ENDPOINT.json').read_bytes())
        self.assertTrue(endpoint['local_poll_ready'])
        live, = successor._owned_attempts()
        self.assertEqual(live['attempt_id'], original['attempt_id'])
        new, = self.poll(successor)['assignments']
        self.assertEqual(new['job_id'], queued.job.name)
        self.assertEqual(successor.store.row(old.job.name)['state'], 'RUNNING')
        # The same old receipt remains attributable to the original attempt.
        receipt = self.completion(original)
        self.assertEqual(successor.rpc('/v1/complete', receipt), dict(ok=True, duplicate=False))
        self.assertEqual(successor.rpc('/v1/complete', receipt), dict(ok=True, duplicate=True))
        successor.rpc('/v1/complete', self.completion(new))
        self.assertEqual(successor.store.counts('PR_PAULI'), 2)
        self.assertEqual(successor.store.technical_retry_charges('PR_PAULI'), 0)

    def test_handoff_waking_unstarted_demand_is_not_an_unknown_result(self):
        executor=self.executor()
        view=executor.for_method('PR_PAULI');proposal=self.proposal('waiting-before-handoff')
        def handoff(task):
            self.assertEqual(task.status,'QUEUED')
            (self.run/'STOP_REQUESTED.json').write_text(json.dumps({'reason':'PBS_BLOCK_HANDOFF'}))
            self.assertTrue(executor._user_stop_requested())
            self.assertTrue(task.event.is_set())
            self.assertEqual(task.status,'CANCELLED')
            return True
        with patch.object(view,'_wait_for_task',side_effect=handoff):
            self.assertIsNone(view.answer(proposal))
        job=view.job_dir(proposal)
        row=executor.store.row(job.name)
        self.assertEqual(row['state'],'QUEUED')
        self.assertIsNone(row['attempt_id'])
        self.assertNotIn(job,executor.state.adopted_jobs)
        self.assertEqual(view.answer_now(proposal),dict(status='STOP_REQUESTED',calls=0))

    def test_independent_unreadable_stop_preserves_unclaimed_reservation(self):
        first=self.executor()
        task=self.enqueue(first,'unreadable-stop')
        job=task.job.name
        (self.run/'STOP_REQUESTED.json').write_text('{')
        with patch.dict(os.environ,{'RPE_PBS_INDEPENDENT_PREPARATION':'1'}):
            self.assertTrue(first._user_stop_requested())
            self.assertEqual(first.store.row(job)['state'],'QUEUED')
            self.close_one(first)
        self.assertEqual(first.store.row(job)['state'],'QUEUED')

    def test_independent_resume_restores_legacy_user_stop_but_not_other_cancellations(self):
        first = self.executor()
        interrupted = self.enqueue(first, 'before-legacy-stop')
        excluded = self.enqueue(first, 'cost-bound')
        uncertain = self.enqueue(first, 'unconfirmed-owner')
        changed = self.enqueue(first, 'changed-fixed-contract')
        with first.state.cv:
            first._cancel(excluded, cancellation={'reason':'COST_BOUND'})
        (self.run/'STOP_REQUESTED.json').write_text(json.dumps({'reason':'USER_REQUESTED_STOP'}))
        self.assertTrue(first._user_stop_requested())
        original = first.store.row(interrupted.job.name)
        self.assertEqual(original['state'],'CANCELLED')
        self.assertIsNone(original['attempt_id'])
        (uncertain.job/'PROCESS_RETURN.json').write_text('{}')
        with first.store._connection(write=True) as db:
            db.execute('UPDATE jobs SET contract=? WHERE job_id=?', ('{}',changed.job.name))
        self.close_one(first)
        (self.run/'STOP_REQUESTED.json').unlink()
        with patch.dict(os.environ, {'RPE_PBS_INDEPENDENT_PREPARATION':'1'}):
            resumed = self.executor()
        restored = resumed.store.row(interrupted.job.name)
        self.assertEqual(restored['state'],'QUEUED')
        self.assertEqual(restored['request'],original['request'])
        self.assertEqual(restored['contract'],original['contract'])
        self.assertIsNone(restored['attempt_id'])
        self.assertEqual(resumed.store.row(excluded.job.name)['state'],'CANCELLED')
        self.assertEqual(resumed.store.row(uncertain.job.name)['state'],'CANCELLED')
        self.assertEqual(resumed.store.row(changed.job.name)['state'],'CANCELLED')
        assignment, = self.poll(resumed,1)['assignments']
        self.assertEqual(assignment['job_id'],interrupted.job.name)
        self.assertEqual(resumed.store.counts('PR_PAULI'),1)

    def test_technical_q3_recovery_dispatches_fresh_attempt_without_blocking_sibling(self):
        ex=self.executor(capacity=2)
        first=self.enqueue(ex,'recoverable')
        sibling=self.enqueue(ex,'independent')
        original,=self.poll(ex,1)['assignments']
        self.assertEqual(original['job_id'],first.job.name)
        proof=dict({k:original[k] for k in ('job_id','attempt_id','request_sha256')},
                   reason='TECHNICAL_MEMORY_ERROR',session_ended=True,operator_stop=False,
                   scientific_execution_started=True)
        ex.rpc('/v1/state',dict(host_id='server1',job_id=original['job_id'],attempt_id=original['attempt_id'],
            state='UNKNOWN',detail=dict(technical_q3_exit=proof,resource_released=True,automatic_retry=False)))
        waiting=ex.for_method('PR_PAULI').answer_now(self.proposal('recoverable'))
        self.assertEqual(waiting['reason'],'Q3_TECHNICAL_RECOVERY_PENDING')
        other,=self.poll(ex,1)['assignments']
        self.assertEqual(other['job_id'],sibling.job.name)
        self.assertEqual(ex.rpc('/v1/complete',self.completion(other)),dict(ok=True,duplicate=False))
        with ex.store._connection(write=True) as db:
            db.execute('UPDATE jobs SET updated_epoch=? WHERE job_id=?',(time.time()-100,original['job_id']))
        ex.state.technical_q3_scan_after=0
        retry,=ex.rpc('/v1/poll',dict(host_id='other',slots=1,source_sha=self.source))['assignments']
        self.assertEqual(retry['job_id'],original['job_id'])
        self.assertNotEqual(retry['attempt_id'],original['attempt_id'])
        self.assertEqual(ex.store.technical_retry_charges('PR_PAULI'),1)
        self.assertEqual(ex.store.counts('PR_PAULI'),3)
        payload=self.completion(retry);payload['host_id']='other'
        self.assertEqual(ex.rpc('/v1/complete',payload),dict(ok=True,duplicate=False))
        self.assertEqual(ex.for_method('PR_PAULI').answer(self.proposal('recoverable'))['status'],O.PASS)

    def test_local_technical_recovery_does_not_hold_up_independent_claim(self):
        ex=self.executor(capacity=2,local_result_manifest=True)
        first=self.enqueue(ex,'recoverable-local')
        sibling=self.enqueue(ex,'independent-local')
        def poll(slots):
            return ex.rpc('/v1/poll',dict(host_id='local',slots=slots,source_sha=self.source))
        original,=poll(1)['assignments']
        self.assertEqual(original['job_id'],first.job.name)
        ex.state.technical_q3_recovery_future.result(timeout=5)
        proof=dict({k:original[k] for k in ('job_id','attempt_id','request_sha256')},
                   reason='TECHNICAL_MEMORY_ERROR',session_ended=True,operator_stop=False,
                   scientific_execution_started=True)
        ex.rpc('/v1/state',dict(host_id='local',job_id=original['job_id'],attempt_id=original['attempt_id'],
            state='UNKNOWN',detail=dict(technical_q3_exit=proof,resource_released=True,automatic_retry=False)))
        with ex.store._connection(write=True) as db:
            db.execute('UPDATE jobs SET updated_epoch=? WHERE job_id=?',(time.time()-100,original['job_id']))
        started,release=threading.Event(),threading.Event()
        from trottertracks import rpe_q3_recovery as recovery
        real = recovery.retry_proof
        def inspect_files(*args, **kwargs):
            started.set()
            if not release.wait(10):raise AssertionError('Synthetic scan not released')
            return real(*args, **kwargs)
        ex.state.technical_q3_scan_after=0
        with patch.object(recovery,'retry_proof',side_effect=inspect_files) as scan, ThreadPoolExecutor(1) as pool:
            try:
                claim=pool.submit(poll,1)
                self.assertTrue(started.wait(5))
                other,=claim.result(timeout=5)['assignments']
                self.assertEqual(other['job_id'],sibling.job.name)
                self.assertFalse(ex.state.technical_q3_recovery_future.done())
                ex.state.technical_q3_scan_after=0
                poll(0)
                self.assertEqual(scan.call_count,1)
            finally:
                release.set()
            ex.state.technical_q3_recovery_future.result(timeout=5)
        self.assertEqual(ex.store.row(first.job.name)['state'],'QUEUED')
        ex.rpc('/v1/complete',dict(self.completion(other),host_id='local'))
        retry,=poll(1)['assignments']
        self.assertEqual(retry['job_id'],original['job_id'])
        self.assertNotEqual(retry['attempt_id'],original['attempt_id'])
        self.assertEqual(ex.store.technical_retry_charges('PR_PAULI'),1)
        ex.rpc('/v1/complete',dict(self.completion(retry),host_id='local'))

    def test_local_background_recovery_respects_stop_before_requeue(self):
        ex=self.executor(capacity=1,local_result_manifest=True)
        task=self.enqueue(ex,'recovery-then-stop')
        def poll(slots):
            return ex.rpc('/v1/poll',dict(host_id='local',slots=slots,source_sha=self.source))
        original,=poll(1)['assignments']
        ex.state.technical_q3_recovery_future.result(timeout=5)
        proof=dict({k:original[k] for k in ('job_id','attempt_id','request_sha256')},
                   reason='TECHNICAL_MEMORY_ERROR',session_ended=True,operator_stop=False,
                   scientific_execution_started=True)
        ex.rpc('/v1/state',dict(host_id='local',job_id=original['job_id'],attempt_id=original['attempt_id'],
            state='UNKNOWN',detail=dict(technical_q3_exit=proof,resource_released=True,automatic_retry=False)))
        with ex.store._connection(write=True) as db:
            db.execute('UPDATE jobs SET updated_epoch=? WHERE job_id=?',(time.time()-100,original['job_id']))
        started,release=threading.Event(),threading.Event()
        candidates=ex.store.technical_q3_candidates
        def scan():
            rows=candidates()
            started.set()
            if not release.wait(10):raise AssertionError('Synthetic scan not released')
            return rows
        ex.state.technical_q3_scan_after=0
        with patch.object(ex.store,'technical_q3_candidates',side_effect=scan):
            try:
                poll(0)
                self.assertTrue(started.wait(5))
                (self.run/'STOP_REQUESTED.json').write_text(json.dumps({'reason':'USER_REQUESTED_STOP'}))
                self.assertTrue(ex._user_stop_requested())
            finally:
                release.set()
            ex.state.technical_q3_recovery_future.result(timeout=5)
        self.assertEqual(ex.store.row(task.job.name)['state'],'UNKNOWN')
        self.assertEqual(ex.store.row(task.job.name)['attempt_id'],original['attempt_id'])
        self.assertEqual(ex.store.technical_retry_charges('PR_PAULI'),0)

    def test_recovery_scheduling_skips_busy_condition_until_next_poll(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'], local_result_manifest=True)
        with (patch.object(ex, '_recover_technical_q3') as recover,
              ThreadPoolExecutor(max_workers=1) as peer):
            with ex.state.cv:
                peer.submit(ex._schedule_local_technical_q3_recovery).result(timeout=2)
                recover.assert_not_called()
            ex._schedule_local_technical_q3_recovery()
            ex.state.technical_q3_recovery_future.result(timeout=2)
            recover.assert_called_once_with()

    def test_unknown_only_requeues_after_release_when_all_slots_are_occupied(self):
        ex=self.executor(capacity=1)
        task=self.enqueue(ex,'uncertain-exit')
        original,=self.poll(ex,1)['assignments']
        ex.rpc('/v1/state',dict(host_id='server1',job_id=original['job_id'],attempt_id=original['attempt_id'],
            state='UNKNOWN',detail=dict(automatic_retry=False,reason='LAUNCH_STATE_UNCERTAIN_NO_ADAPTER_EXIT_RECEIPT')))
        with ex.store._connection(write=True) as db:
            db.execute('UPDATE jobs SET updated_epoch=? WHERE job_id=?',(time.time()-100,original['job_id']))
        ex.state.technical_q3_scan_after=0
        self.assertFalse(self.poll(ex,0)['assignments'])
        self.assertEqual(ex.store.row(task.job.name)['state'],'UNKNOWN')
        self.assertFalse(self.poll(ex,1)['assignments'])
        ex.rpc('/v1/state',dict(host_id='server1',job_id=original['job_id'],attempt_id=original['attempt_id'],
            state='UNKNOWN',detail=dict(automatic_retry=False,resource_released=True)))
        with ex.store._connection(write=True) as db:
            db.execute('UPDATE jobs SET updated_epoch=? WHERE job_id=?',(time.time()-100,original['job_id']))
        ex.state.technical_q3_scan_after=0
        self.poll(ex,0)
        self.assertEqual(ex.store.row(task.job.name)['state'],'QUEUED')
        retry,=self.poll(ex,1)['assignments']
        self.assertEqual(retry['job_id'],original['job_id'])
        self.assertNotEqual(retry['attempt_id'],original['attempt_id'])
        with self.assertRaisesRegex(ValueError,'Different execution host/attempt'):
            ex.rpc('/v1/complete',self.completion(original))
        self.assertEqual(ex.store.row(task.job.name)['attempt_id'],retry['attempt_id'])
        self.assertEqual(ex.rpc('/v1/complete',self.completion(retry)),dict(ok=True,duplicate=False))

    def test_actual_user_stop_still_cancels_unclaimed_job(self):
        executor=self.executor()
        queued=self.enqueue(executor,'queued-before-stop')
        (self.run/'STOP_REQUESTED.json').write_text(json.dumps({'reason':'USER_REQUESTED_STOP'}))
        self.assertTrue(executor._user_stop_requested())
        self.assertEqual(executor.store.row(queued.job.name)['state'],'CANCELLED')

    def test_historical_reuse_count_follows_append_and_log_replacement(self):
        self.run.mkdir()
        log = self.run / 'PROGRESS.jsonl'
        row = b'{"event":"RESULT_REUSE","host_id":"server1"}'
        log.write_bytes(row + b'\n' + row[:8])
        executor = SimpleNamespace(run_dir=self.run, state=SimpleNamespace(), lock=threading.Lock())
        count = lambda: dict(DistributedExecutor._reuse_counts(executor))
        self.assertEqual(count(), {'server1': 1})
        with log.open('ab') as stream:
            stream.write(row[8:] + b'\n')
        self.assertEqual(count(), {'server1': 2})
        self.assertEqual(count(), {'server1': 2})
        replacement = log.with_suffix('.new')
        replacement.write_bytes(row.replace(b'server1', b'server2') + b'\n')
        replacement.replace(log)
        self.assertEqual(count(), {'server2': 1})

    def test_reuse_history_deduplicates_same_job_across_invocations(self):
        from trottertracks.rpe_optimizer_concurrent import reuse_history, queue_wait_signature
        self.run.mkdir()
        log = self.run/'PROGRESS.jsonl'
        log.write_text('\n'.join(json.dumps(dict(event='RESULT_REUSE', host_id='server1', job='original', invocation=i))
                                 for i in (1, 2))+'\n')
        counts, jobs = reuse_history(log)
        self.assertEqual(dict(counts), {'server1': 1})
        self.assertEqual(jobs, {'original'})
        payload = {'hosts': {'server1': {'storage': {'used_bytes': 10, 'filesystem_free_bytes': 20,
                                                   'reason': None, 'accepting_new_jobs': True}}}}
        changed = deepcopy(payload)
        changed['hosts']['server1']['storage']['used_bytes'] = 11
        changed['hosts']['server1']['cpu_supply'] = {'volatile': 2}
        changed['hosts']['server1']['storage']['measurement_seconds'] = 3
        snapshot=deepcopy(changed)
        self.assertEqual(queue_wait_signature(payload), queue_wait_signature(changed))
        self.assertEqual(changed,snapshot)
        changed['hosts']['server1']['storage']['accepting_new_jobs'] = False
        self.assertNotEqual(queue_wait_signature(payload), queue_wait_signature(changed))

    def test_delayed_result_file_write_does_not_block_independent_poll(self):
        self.check_delayed_completion_blocks_only_its_attempt('install_files')

    def test_slow_receipt_transaction_does_not_hold_queue_condition(self):
        self.check_delayed_completion_blocks_only_its_attempt('complete_hashed')

    def check_delayed_completion_blocks_only_its_attempt(self, phase):
        executor = self.executor()
        self.enqueue(executor, 'slow-transfer')
        first, = self.poll(executor, slots=1)['assignments']
        second = self.enqueue(executor, 'ready-on-other-host')
        entered, release = threading.Event(), threading.Event()
        owner = Q if phase == 'install_files' else executor.store
        operation = getattr(owner, phase)

        def slow_operation(*args, **kwargs):
            entered.set()
            self.assertTrue(release.wait(5))
            return operation(*args, **kwargs)

        with ThreadPoolExecutor(max_workers=2) as pool, patch.object(owner, phase, side_effect=slow_operation):
            completion = pool.submit(executor.rpc, '/v1/complete', self.completion(first))
            try:
                self.assertTrue(entered.wait(3))
                poll = pool.submit(executor.rpc, '/v1/poll', dict(host_id='other', slots=1, source_sha=self.source))
                assigned, = poll.result(timeout=3)['assignments']
                self.assertEqual(assigned['job_id'], second.job.name)
                self.assertFalse(completion.done())
            finally:
                release.set()
            self.assertEqual(completion.result(timeout=3), dict(ok=True, duplicate=False))

    def executor(self, capacity=2, q3_budget=8, **distributed):
        result = DistributedExecutor(ROOT, self.run, self.routes, {}, self.problem,
            optimizer_source=self.source, max_concurrent=capacity, budgets={'PR_PAULI': q3_budget},
            distributed=dict(port=0, affinity_wait_seconds=0, **distributed))
        self.executors.append(result)
        return result

    def test_local_prior_cas_reuse_does_not_import_scientific_history(self):
        from trottertracks.rpe_preparation_artifacts import ArtifactCache
        from hashlib import sha256

        old = ArtifactCache(Path(self.tmp.name)/'old/artifacts')
        data = b'fixed artificial input'
        sha = sha256(data).hexdigest()
        old.put_stream(sha, lambda stream: stream.write(data))
        ex = self.executor(independent_local_search=True, execution_hosts=['local'],
                           local_prior_artifact_caches=[str(old.root)])
        self.assertEqual(ex.artifact_cache.missing([sha]), [])
        self.assertTrue(ex.artifact_cache.path(sha).samefile(old.path(sha)))
        self.assertEqual(ex.store.counts('PR_PAULI'), 0)

    def test_strict_q3_order_ranks_all_methods_by_point_then_M_then_size(self):
        ex = object.__new__(DistributedExecutor)
        ex.distributed = dict(finish_small_scaled_points=True, independent_local_search=True,
                              execution_hosts=['local'], controller_queue_first=True)
        ex.state = SimpleNamespace(owner_clock={}, cv=threading.Condition())
        ex.pbs_manager = None
        ex.pbs_held_methods = set()
        tasks = []

        def task(name, method, k, M, vector, demand):
            origin = dict(kind=S.RULE, M=M, balance_horizon_q3=True,
                          aliases=[dict(kind='GRID', k=k, divisor=4)])
            item = SimpleNamespace(job=SimpleNamespace(name=name), status='QUEUED', demand=demand,
                                   rule={'kind': 'hchain_scoped_q3'}, view=SimpleNamespace(method=method),
                                   owner=(method, name), enqueue=len(tasks),
                                   proposal=dict(configuration_id=name, vector=vector, cost=Fraction(1), origin=origin))
            tasks.append(item)

        # A selected (demand) head of one method and per-method fronts used to
        # pass a smaller waiting point of another method (H8, 2026-12-09).
        task('tpf-k-5', 'TRUNCATED_PF', -5, 11, (1, 1), True)
        task('df-k-6-M12', 'PR_DF', -6, 12, (1, 1), False)
        task('fpf-k-6-large', 'FULL_PF', -6, 11, (40, 40), True)
        task('df-k-6', 'PR_DF', -6, 11, (1, 1), False)
        queue = ex._ready_queue(tasks=tasks, include_preparation=False)
        self.assertEqual([t.job.name for t in queue], ['df-k-6', 'fpf-k-6-large', 'df-k-6-M12', 'tpf-k-5'])
        rows = {t.job.name: dict(state='QUEUED', method=t.view.method, eligibility=None, request={}) for t in tasks}
        # Running smaller PR_DF work no longer moves its waiting Q3 behind
        # another method's front.
        running = [dict(tasks[3].proposal, method='PR_DF',
                        origin=dict(tasks[3].proposal['origin'], aliases=[dict(kind='GRID', k=-7, divisor=4)]))]
        self.assertEqual(ex._upper_grid_backfill('local', queue, rows, running), (set(), set()))

    def test_independent_capacity_counts_fresh_and_saved_compatible_classes(self):
        ex=object.__new__(DistributedExecutor)
        ex.distributed={'local_worker':{'host_id':'local','slot_policy':{'separate_task_resources':True}}}
        ex.local_pbs_horizon={'deadline':1}
        ex.invocation='fixture'
        ex.pbs_held_methods=set()
        ex.hosts={'local':{'host_fingerprints':{'p':{'fresh':True}},'resource_report':{}}}
        ex.state=SimpleNamespace(allocation_start=0,failure=None,closed=False,cv=threading.Condition(),tasks={})
        ex._user_stop_requested=lambda:False
        ex._host_supports_stage=lambda *_:True
        ex._fits_host_walltime=lambda *_:True
        ex._fits_host_preparation_forecast=lambda *_,**kw:True
        ex._owned_attempts=lambda:[]
        ex._task_resource_class=lambda row,host:row['resource_class']
        rows={}
        tasks=[]
        for job,kind in [('p','preparation'),('q','hchain_scoped_q3'),('r','hchain_scoped_q3')]:
            tasks.append(SimpleNamespace(job=SimpleNamespace(name=job),status='QUEUED',rule={'kind':kind},
                                         proposal={}))
            rows[job]={'job_id':job,'state':'QUEUED','method':'METHOD','request':{'route':{'kind':kind}},
                'request_sha256':'fixture-'+job,'resource_class':'preparation:p' if job=='p' else 'q3:'+job,
                'eligibility':{'eligible_host_ids':['local'],'host_fingerprints':{'local':'fixture'}}}
        ex.store=SimpleNamespace(eligible=lambda req,el,host,facts,jid,**kw:jid in facts,
                                 rows_for=lambda ids:{job:rows[job] for job in ids})
        ex._ready_queue=lambda **kw:tasks
        got=ex._capacity_feedback('local',history=(0,0,0),now=1,queue_rows=rows,ready_preparations={'p':True})
        self.assertEqual(got['ready_jobs_now'],1)
        self.assertEqual(got['capacity_ready_jobs'],3)
        self.assertEqual(got['wait_counts']['WORKER_READINESS_CHECK_WAIT'],2)
        self.assertEqual(got['ready_task_class_order'],['preparation:p','q3:q','q3:r'])
        self.assertNotIn('q3_headroom_class',got)  # H4 need not reserve a mixed-stage head

        # Keep a controller observation distinct from a real task-bound
        # declaration, so the worker cannot bypass single-trial fallback.
        rows['p']['request']['preparation']={'provider':'HCHAIN_SCOPED','stage':'compile'}
        rows['p']['eligibility']['execution_profiles']={'local':dict(task_cpu_count=1,task_memory_bytes=123)}
        with patch('trottertracks.rpe_q3_resources.comparable_preparation_memory',return_value=456):
            got=ex._capacity_feedback('local',history=(0,0,0),now=1,queue_rows=rows,ready_preparations={'p':True})
        self.assertEqual(got['declared_task_class_resources']['preparation:p'],
                         dict(cpu=1,memory_bytes=456,explicit_memory_bytes=123))
        # PSS dynamic backfill must compute the actual numeric forecast,
        # including pending Q3 profiles, without breaking the queue observer.
        ex.distributed['local_worker']['slot_policy']['dynamic_cold_q3_backfill']=True
        ex._preparation_forecast=lambda host,row,**kw: {'seconds': 12.5}
        for jid in ('q','r'):
            rows[jid]['eligibility']['execution_profiles']={'local':dict(dp_workers=1,task_cpu_count=2)}
        def estimate(request, runtime):
            return 21.0 if request is rows['q']['request'] else float('nan')
        ex.q3_priority_timings = SimpleNamespace(snapshot_estimator=lambda: estimate)
        got=ex._capacity_feedback('local',history=(0,0,0),now=1,queue_rows=rows,ready_preparations={'p':True})
        self.assertEqual(got['ready_task_class_seconds_upper'],{'preparation:p':12.5,'q3:q':21.0})
        # Same class, different allocations. A long neighbour must not
        # be used as the estimate for both launch candidates.
        def per_job(request, runtime):
            return 62.0 if request is rows['q']['request'] else 7604.0
        ex.q3_priority_timings = SimpleNamespace(snapshot_estimator=lambda: per_job)
        for task in tasks:
            task.enqueue = 0
        with (patch('trottertracks.rpe_local_audit_pilot.unified_binding', return_value={}),
              patch.dict(rows['r'], resource_class='q3:q'),
              patch.dict(ex.hosts['local']['host_fingerprints'], q={}, r={})):
            live = ex._capacity_feedback('local', history=(0,0,0), now=1, queue_rows=rows,
                                         ready_preparations={'p':True})
            self.assertEqual(live['ready_task_class_seconds_upper']['q3:q'], 7604)
            self.assertEqual({r['job']:r['q3_seconds'] for r in live['live_headroom_ready']
                              if 'q3_seconds' in r}, {'q':62, 'r':7604})
            ex.state.queue_feedback = {'local':live}
            ex.state.q3_launch_priority = lambda: True
            self.assertTrue(ex._dispatch_capacity_feedback('local')['q3_priority'])
            ex.state.q3_launch_priority = lambda: False
            self.assertFalse(ex._dispatch_capacity_feedback('local')['q3_priority'])
            self.assertNotIn('q3_priority', live)
        del ex.state.queue_feedback, ex.state.q3_launch_priority
        del ex.distributed['local_worker']['slot_policy']['dynamic_cold_q3_backfill']
        del ex.q3_priority_timings
        for jid in ('q','r'): rows[jid]['eligibility'].pop('execution_profiles')

        rows['p']['request'].pop('preparation')
        rows['p']['eligibility'].pop('execution_profiles')

        # A preparation fits the physical limit alone, but not beside
        # the still-owned forecast. Do not advertise its class as runnable.
        storage=dict(accepting_new_jobs=True,used_bytes=90,limit_bytes=100)
        ex.hosts['local']['resource_report']['storage']=storage
        owner=dict(host_id='local',state='RUNNING',method='PR_DF',job_id='owned',attempt_id='try')
        ex._owned_attempts=lambda:[owner]
        rows['owned']=dict(job_id='owned',detail={'storage_reservation_bytes':8},request={})
        ex._preparation_forecast=lambda host,row:dict(storage_bytes=5) if row['job_id']=='p' else {}
        got=ex._capacity_feedback('local',history=(0,0,0),now=1,queue_rows=rows,ready_preparations={'p':True})
        self.assertEqual(got['storage_reservation_wait_jobs'],1)
        self.assertEqual(got['wait_counts']['STORAGE_RESERVATION_WAIT'],1)
        self.assertEqual(got['capacity_ready_jobs'],2)
        self.assertNotIn('preparation:p',got['ready_task_class_order'])
        storage['excluded_paths']=['/fixture/owned/try']
        got=ex._capacity_feedback('local',history=(0,0,0),now=1,queue_rows=rows,ready_preparations={'p':True})
        self.assertEqual(got['storage_reservation_wait_jobs'],0)
        self.assertEqual(got['capacity_ready_jobs'],3)
        ex.hosts['local']['resource_report'].pop('storage')
        ex._owned_attempts=lambda:[]
        rows.pop('owned')

        ex.hchain_preparation_priority={}
        got=ex._capacity_feedback('local',history=(0,0,0),now=1,queue_rows=rows,ready_preparations={'p':True})
        self.assertNotIn('q3_headroom_class',got)
        ex.hosts['local']['host_fingerprints']['q']={'fresh':True}
        got=ex._capacity_feedback('local',history=(0,0,0),now=1,queue_rows=rows,ready_preparations={'p':True})
        self.assertEqual(got['q3_headroom_class'],'q3:q')
        ex._owned_attempts=lambda:[{'host_id':'local','state':'RUNNING','method':'PR_DF','job_id':'running'}]
        got=ex._capacity_feedback('local',history=(0,0,0),now=1,queue_rows=rows,ready_preparations={'p':True})
        self.assertNotIn('q3_headroom_class',got)
        ex.local_pbs_horizon=None
        del ex.hosts['local']['host_fingerprints']['q']
        got=ex._capacity_feedback('local',history=(0,0,0),now=1,queue_rows=rows,ready_preparations={'p':True})
        self.assertEqual(got['ready_task_class_order'],['preparation:p'])  # legacy behavior

    def test_independent_metadata_supply_does_not_shrink_with_ready_slot_offer(self):
        ex=object.__new__(DistributedExecutor)
        ex.local_pbs_horizon={'deadline':1}
        ex.distributed={'work_conserving_search':True,'local_worker':{'dp_workers':2,
            'slot_policy':{'mode':'auto','max_slots':94,'resource_limits':{'cpu_count':94}}}}
        ex.state=SimpleNamespace(allocation_auto=True,tasks={})
        ex.pbs_manager=None
        ex.ready_queue_waves=2
        ex.hosts={'local':{'capacity':11,'resource_report':{'resources':{'allowed_cpu_count':96},
                                                           'limits':{'memory_slots':11}}}}
        ex._host_admission_policy=lambda:(None,None)
        ex._host_admission=lambda *args:dict(accepting=True,max_slots=None)
        ex._offer_fresh=lambda *_:True
        ex._host_supports_stage=lambda *_:True
        self.assertEqual(ex._independent_q3_supply_lanes('local'),47)
        ex.hosts['local']['resource_report']['resources']['allowed_cpu_count']=94.0
        self.assertEqual(ex._independent_q3_supply_lanes('local'),47)
        self.assertEqual(ex._standby_headroom(),188)
        ex.local_pbs_horizon=None
        self.assertEqual(ex._standby_headroom(),44)

    def test_fixed_capacity_run_keeps_ready_waves_queued_beyond_its_slots(self):
        # H4, 2026-12-10: a saved fixed concurrency of 94 bounded active plus
        # queued Q3 at 95, so a short-job run had no next wave ready.
        ex=object.__new__(DistributedExecutor)
        ex.local_pbs_horizon={'deadline':1}
        ex.capacity=94
        ex.distributed={'work_conserving_search':True,'local_worker':{'dp_workers':1,
            'slot_policy':{'mode':'auto','max_slots':96,'resource_limits':{'cpu_count':96}}}}
        ex.state=SimpleNamespace(allocation_auto=False,tasks={},active=94)
        ex.pbs_manager=None
        ex.ready_queue_waves=2
        ex.hosts={'local':{'capacity':20,'resource_report':{'resources':{'allowed_cpu_count':96}}}}
        ex._host_admission_policy=lambda:(None,None)
        ex._host_admission=lambda *args:dict(accepting=True,max_slots=None)
        ex._offer_fresh=lambda *_:True
        ex._host_supports_stage=lambda *_:True
        # Two waves of the 96-lane pool plus their missing deficit, bounded
        # by two waves of the saved fixed concurrency.
        self.assertEqual(ex._standby_headroom(),188)
        self.assertEqual(ex._standby_capacity(),94)
        with patch('trottertracks.rpe_optimizer_concurrent.queued_count',return_value=187):
            self.assertTrue(ex._standby_has_capacity())
        with patch('trottertracks.rpe_optimizer_concurrent.queued_count',return_value=188):
            self.assertFalse(ex._standby_has_capacity())
        ex.hosts['local']['resource_report']['resources']['allowed_cpu_count']=24
        ex.distributed['local_worker']['slot_policy']['resource_limits']['cpu_count']=24
        self.assertEqual(ex._standby_headroom(),96)  # 2*(24 lanes)*2, unclamped
        ex.ready_queue_waves=1
        self.assertEqual(ex._standby_headroom(),1)  # no lookahead configured
        ex.ready_queue_waves=2
        ex.distributed['work_conserving_search']=False
        self.assertEqual(ex._standby_headroom(),1)

    def test_independent_claims_q3_before_preparation_when_no_q3_is_executing(self):
        from trottertracks.rpe_preparation_queue import normalize_preparation_request
        ex=self.executor(capacity=2,controller_queue_first=True)
        q3=self.enqueue(ex,'q3-priority')
        # The store retains the synthetic fixture. Only the dispatch route
        # label is substituted, so no numerical adapter can execute.
        q3.rule=dict(q3.rule,kind='hchain_scoped_q3')
        prep=normalize_preparation_request(dict(route={'kind':'preparation'},method='ARTIFICIAL',
            preparation=dict(stage='signal',provider='ARTIFICIAL_SIGNAL',artificial=True,
                source=ex.source_manifest,identity='priority-prep',outputs=['products'],
                command=['@PYTHON@','@SOURCE@/scripts/artificial_preparation_leaf.py'])))
        prep_id=ex.submit_preparation(prep,budget=1,approved=True)
        ex.local_pbs_horizon={'deadline':1}
        ex.hchain_preparation_priority={}
        with patch.object(ex,'_fits_host_walltime',return_value=True),patch.object(ex,'_timing_queue'):
            reply=ex.rpc('/v1/poll',dict(host_id='local',source_sha=self.source,slots=1,capacity=2))
        self.assertEqual([a['job_id'] for a in reply['assignments']],[q3.job.name])
        self.assertEqual(ex.store.row(prep_id)['state'],'QUEUED')

    def test_independent_busy_poll_still_requests_a_q3_proof(self):
        ex=self.executor()
        ex.local_pbs_horizon={'deadline':1}
        ex.hchain_preparation_priority={}
        q3={'job_id':'q','request':{'route':{'kind':'hchain_scoped_q3'}}}
        prep={'job_id':'p','request':{'route':{'kind':'preparation'}}}
        with patch.object(ex,'_independent_q3_challenge',return_value=[q3]) as q, \
             patch.object(ex,'_pending_preparation_challenges',return_value=[prep]), \
             patch.object(ex,'_host_readiness_limit',return_value=2), \
             patch.object(ex,'_recover_technical_q3'), \
             patch.object(ex,'_timing_queue'):
            reply=ex.rpc('/v1/poll',dict(host_id='local',source_sha=self.source,slots=0,capacity=2))
            q.assert_called_once_with('local',{},limit=2)
        self.assertEqual(reply['assignments'],[])
        self.assertEqual(reply['eligibility_challenges'],[q3,prep])

    def test_independent_prefetch_delivers_metadata_during_slow_owner_read(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        ex.distributed['local_worker'] = {'prefetch_before_poll': True, 'slots': 2}
        q3 = {'job_id': 'q', 'request': {'route': {'kind': 'hchain_scoped_q3'}}}
        prep = {'job_id': 'p', 'request': {'route': {'kind': 'preparation'}}}
        slow, release = threading.Event(), threading.Event()

        def read_owners():
            slow.set()
            assert release.wait(5)
            return []

        common = dict(host_id='local', source_sha=self.source)
        offer = dict(common, slots=0, capacity=2, observe_only=True)
        request = dict(common, limit=9, accepting_new_jobs=True)
        with (patch.object(ex.store, 'cached_owned_rows', return_value=None),
              patch.object(ex.store, 'owned_rows', side_effect=read_owners),
              patch.object(ex, '_independent_q3_challenge', return_value=[q3]) as probe,
              patch.object(ex, '_pending_preparation_challenges', return_value=[prep]),
              patch.object(ex, '_timing_queue'),
              ThreadPoolExecutor(max_workers=2) as pool):
            normal = pool.submit(ex.rpc, '/v1/poll', offer)
            try:
                self.assertTrue(slow.wait(3))
                hints = pool.submit(ex.rpc, '/v1/prefetch', request).result(timeout=3)
                self.assertEqual(hints['eligibility_challenges'], [q3, prep])
                probe.assert_called_once_with('local', {}, limit=2, inflight={}, tasks=())
                self.assertFalse(normal.done())
                self.assertEqual(ex.store.counts('PR_PAULI'), 0)
                with ex.state.cv:
                    while_claiming = pool.submit(ex.rpc, '/v1/prefetch', request).result(timeout=3)
                self.assertEqual(while_claiming['eligibility_challenges'], [q3, prep])
                (self.run/'STOP_REQUESTED.json').write_text('{"reason":"USER_REQUESTED_STOP"}')
                self.assertEqual(ex.rpc('/v1/prefetch', request), dict(stop=True, eligibility_challenges=[]))
            finally:
                release.set()
            self.assertEqual(normal.result(timeout=3)['assignments'], [])

    def test_independent_controller_enables_prefetch_for_an_older_gateway_profile(self):
        older = dict(host_id='local', slots=1, interpreter=sys.executable, parallel_hchain_readiness=True)
        with (patch.dict(os.environ, {'RPE_PBS_INDEPENDENT_PREPARATION': '1'}),
              patch.object(DistributedExecutor, '_start_local_worker') as start):
            ex = self.executor(independent_local_search=True, execution_hosts=['local'], local_worker=older)
        profile_path, = start.call_args.args
        self.assertTrue(ex.distributed['local_worker']['prefetch_before_poll'])
        self.assertTrue(json.loads(profile_path.read_bytes())['prefetch_before_poll'])
        self.assertNotIn('prefetch_before_poll', older)

    def test_common_rollover_detaches_intake_from_the_retained_gateway_sample(self):
        from trottertracks import rpe_controller_context, rpe_worker_storage as storage
        from trottertracks.rpe_q3_worker import Worker

        sample = self.run/'STORAGE_USAGE_GATEWAY.json'
        older_policy = dict(limit_bytes=100*1024**3, roots=[str(self.run)],
                            sample_path=str(self.run/'STORAGE_SAMPLE.json'), parent_compute_sample=str(sample))
        older = dict(host_id='local', slots=1, interpreter=sys.executable, storage_limit=older_policy)
        preparation = dict(older, storage_limit=dict(older_policy, admission_filesystem_only=True))
        env = dict(RPE_PBS_INDEPENDENT_PREPARATION='1', RPE_PBS_Q3_ALLOCATION_DIR=str(self.run),
                   PBS_JOBID='fixture.pbs')
        with (patch.dict(os.environ, env),
              patch.object(rpe_controller_context, 'release_source', self.source),
              patch.object(DistributedExecutor, '_start_local_worker') as start):
            ex = self.executor(independent_local_search=True, execution_hosts=['local'],
                               local_worker=older, preparation_profiles={'local': preparation})
        profile_path, = start.call_args.args
        worker_profile = json.loads(profile_path.read_bytes())
        expected = dict(older_policy, admission_without_storage=True)
        self.assertEqual(worker_profile['storage_limit'], expected)
        self.assertEqual(ex.distributed['preparation_profiles']['local']['storage_limit'], expected)
        self.assertNotIn('admission_without_storage', older_policy)
        self.assertTrue(preparation['storage_limit']['admission_filesystem_only'])

        worker = SimpleNamespace(profile=worker_profile, work=self.run/'worker')
        with patch.object(storage, 'allocation_storage_report',
                          return_value=dict(accepting_new_jobs=False, reason='STORAGE_USAGE_UNAVAILABLE')) as read:
            self.assertEqual(Worker._storage_offer(worker, {'slots': 3}), {'slots': 3})
            read.assert_not_called()
            self.assertFalse(storage.report(expected, measurement_only=True)['accepting_new_jobs'])
            read.assert_called_once()

    def test_independent_prefetch_q3_allowance_leaves_preparation_window_available(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        ex.distributed['local_worker'] = {'prefetch_before_poll': True, 'slots': 8}
        q3 = {'job_id': 'q', 'request': {'route': {'kind': 'hchain_scoped_q3'}}}
        prep = {'job_id': 'p', 'request': {'route': {'kind': 'preparation'}}}
        offer = dict(host_id='local', source_sha=self.source, accepting_new_jobs=True, limit=4)
        with (patch.object(ex, '_independent_q3_challenge', return_value=[q3]) as probe,
              patch.object(ex, '_pending_preparation_challenges', return_value=[prep]) as preparation):
            result = ex.rpc('/v1/prefetch', dict(offer, q3_limit=2))
            self.assertEqual(result['eligibility_challenges'], [q3, prep])
            probe.assert_called_once_with('local', {}, limit=2, inflight={}, tasks=())
            preparation.assert_called_once_with('local', 4, fingerprints={}, inflight={}, advisory=True)
            probe.reset_mock()
            result = ex.rpc('/v1/prefetch', dict(offer, q3_limit=0))
            self.assertEqual(result['eligibility_challenges'], [prep])
            probe.assert_not_called()

    def test_normal_poll_reuses_prefetch_candidates_and_excludes_current_checks(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        ex.distributed['local_worker'] = {'prefetch_before_poll': True, 'slots': 3}
        q3 = [dict(job_id=job, request_sha256=job+'-fixed', request={'route': {'kind': 'hchain_scoped_q3'}})
              for job in ('proved', 'checking', 'remaining')]
        common = dict(host_id='local', source_sha=self.source)
        with (patch.object(ex, '_independent_q3_challenge', return_value=q3) as build,
              patch.object(ex, '_pending_preparation_challenges', return_value=[]),
              patch.object(ex, '_timing_queue')):
            self.assertEqual(ex.rpc('/v1/prefetch', dict(common, limit=3, accepting_new_jobs=True))
                             ['eligibility_challenges'], q3)
            offer = dict(common, slots=0, capacity=3, observe_only=True,
                         resource_report={'readiness_headroom_limit': 3},
                         host_fingerprints={'proved': {'current': True}},
                         readiness_inflight={'checking': 'checking-fixed'})
            answer = ex.rpc('/v1/poll', offer)
            self.assertEqual(answer['eligibility_challenges'], q3[2:])
            self.assertEqual(answer['assignments'], [])
            build.assert_called_once()

    def test_scoped_prefetch_delivers_the_ready_side_while_peer_selection_waits(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        ex.distributed['local_worker'] = dict(prefetch_before_poll=True, parallel_hchain_readiness=True, slots=1)
        common = dict(host_id='local', source_sha=self.source, limit=3, accepting_new_jobs=True)

        for slow, fast in (('q3', 'preparation'), ('preparation', 'q3')):
            with self.subTest(slow=slow):
                entered, release = threading.Event(), threading.Event()

                def select(kind):
                    if kind == slow:
                        entered.set()
                        assert release.wait(4)
                    return [{'job_id': kind}]

                with (patch.object(ex, '_independent_q3_challenge',
                                   side_effect=lambda *a, **k: select('q3')) as q3,
                      patch.object(ex, '_pending_preparation_challenges',
                                   side_effect=lambda *a, **k: select('preparation')) as preparation,
                      ThreadPoolExecutor(max_workers=2) as pool):
                    def offer(kind):
                        return dict(common, prefetch_scope=kind, separate_preparation=kind == 'preparation')

                    pending = pool.submit(ex.rpc, '/v1/prefetch', offer(slow))
                    try:
                        assert entered.wait(2)
                        duplicate = ex.rpc('/v1/prefetch', dict(common, prefetch_scope=slow))
                        assert duplicate['prefetch_deferred'] is True
                        assert ex.rpc('/v1/prefetch', common)['prefetch_deferred'] is True
                        done = pool.submit(ex.rpc, '/v1/prefetch', offer(fast))
                        assert done.result(timeout=2)['eligibility_challenges'] == [{'job_id': fast}]
                        assert not pending.done()
                    finally:
                        release.set()
                    assert pending.result(timeout=2)['eligibility_challenges'] == [{'job_id': slow}]
                    q3.assert_called_once_with('local', {}, limit=1, inflight={}, tasks=())
                    preparation.assert_called_once_with('local', 3, fingerprints={}, inflight={},
                                                        advisory=False, max_challenges=3)

    def test_native_claim_does_not_rebuild_an_expired_prefetch_wave(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        ex.distributed['local_worker'] = {'prefetch_before_poll': True, 'slots': 3}
        job = self.enqueue(ex, 'claim-while-next-wave-is-building')
        challenge = dict(job_id='next', request_sha256='next-fixed', request={'route': {'kind': 'hchain_scoped_q3'}})
        ex.prefetch_q3_challenges['local'] = (time.monotonic()-6, [challenge])
        offer = dict(host_id='local', source_sha=self.source, slots=1, capacity=3,
                     native_readiness_checked_at={}, native_prefetch_active=True,
                     resource_report={'readiness_headroom_limit': 3})
        with (patch.object(ex, '_independent_q3_challenge', return_value=[challenge]) as build,
              patch.object(ex, '_timing_queue')):
            response = ex.rpc('/v1/poll', offer)
            self.assertEqual([row['job_id'] for row in response['assignments']], [job.job.name])
            self.assertEqual(response['eligibility_challenges'], [])
            build.assert_not_called()
            fallback = ex.rpc('/v1/poll', dict(offer, slots=0, native_prefetch_active=False))
            self.assertEqual(fallback['eligibility_challenges'], [challenge])
            build.assert_called_once()

    def test_independent_poll_uses_cached_owners_until_the_atomic_claim(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        ex.distributed['local_worker'] = {'prefetch_before_poll': True, 'slots': 2}
        job = self.enqueue(ex, 'claim-from-advisory-snapshot')
        self.assertEqual(ex.store.owned_rows(), [])
        with (patch.object(ex.store, 'owned_rows', side_effect=AssertionError('Synchronous owner read')),
              patch.object(ex, '_timing_queue')):
            offer = dict(host_id='local', source_sha=self.source, slots=1, capacity=2)
            assignment, = ex.rpc('/v1/poll', offer)['assignments']
        self.assertEqual(assignment['job_id'], job.job.name)
        self.assertEqual(ex.store.cached_owned_rows()[0]['attempt_id'], assignment['attempt_id'])

    def test_preparation_prefetch_does_not_hold_a_ready_claim(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        ex.distributed['local_worker'] = {'prefetch_before_poll': True, 'parallel_hchain_readiness': True, 'slots': 3}
        job = self.enqueue(ex, 'ready-during-preparation-prefetch')
        challenge = {'job_id': 'prep', 'request': {'route': {'kind': 'preparation'}}}
        building, release = threading.Event(), threading.Event()

        def select(*args, **kwargs):
            building.set()
            if not release.wait(5):
                raise TimeoutError('Fixture did not release the preparation selector')
            return [challenge]

        common = dict(host_id='local', source_sha=self.source)
        offer = dict(common, slots=1, capacity=3, native_prefetch_active=False,
                     native_preparation_prefetch_active=True, native_readiness_checked_at={},
                     resource_report={'readiness_headroom_limit': 3})
        with (patch.object(ex, '_pending_preparation_challenges', side_effect=select) as preparation,
              patch.object(ex, '_timing_queue'), ThreadPoolExecutor(max_workers=2) as pool):
            background = pool.submit(ex.rpc, '/v1/prefetch', dict(common, limit=2, q3_limit=0,
                separate_preparation=True, audit_readiness_refresh={'prep': 'fixed'}, accepting_new_jobs=True))
            try:
                self.assertTrue(building.wait(2))
                response = pool.submit(ex.rpc, '/v1/poll', offer).result(timeout=2)
                assignment, = response['assignments']
                self.assertEqual(assignment['job_id'], job.job.name)
                self.assertFalse(background.done())
            finally:
                release.set()
            result = background.result(timeout=2)
            self.assertIs(result['separate_preparation'], True)
            self.assertEqual(result['eligibility_challenges'], [challenge])
            preparation.assert_called_once_with('local', 2, fingerprints={}, inflight={},
                                                advisory=False, refresh_due={'prep': 'fixed'})
            response = ex.rpc('/v1/poll', dict(offer, slots=0, native_preparation_prefetch_active=False))
            self.assertEqual(response['eligibility_challenges'], [challenge])

    def test_opening_a_claim_connection_leaves_the_queue_available(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        ex.distributed['local_worker'] = {'prefetch_before_poll': True, 'slots': 2}
        job = self.enqueue(ex, 'slow-connection-before-claim')
        opening, release = threading.Event(), threading.Event()
        claim_connection = ex.store.claim_connection

        @contextmanager
        def slow_connection(timings):
            opening.set()
            if not release.wait(5):
                raise TimeoutError('Fixture did not release the claim connection')
            with claim_connection(timings) as connection:
                yield connection

        offer = dict(host_id='local', source_sha=self.source, slots=1, capacity=2,
                     native_readiness_checked_at={}, native_prefetch_active=True)
        with (patch.object(ex.store, 'claim_connection', side_effect=slow_connection),
              patch.object(ex, '_timing_queue'), ThreadPoolExecutor(max_workers=1) as pool):
            pending = pool.submit(ex.rpc, '/v1/poll', offer)
            try:
                self.assertTrue(opening.wait(2))
                acquired = ex.state.cv.acquire(timeout=1)
                self.assertTrue(acquired)
                try:
                    self.assertIsNone(ex.store.row(job.job.name)['attempt_id'])
                finally:
                    ex.state.cv.release()
            finally:
                release.set()
            assignment, = pending.result(timeout=2)['assignments']
        self.assertEqual(ex.store.row(job.job.name)['attempt_id'], assignment['attempt_id'])

    def test_saturated_independent_q3_refreshes_next_proof_even_with_active_q3(self):
        ex=self.executor()
        ex.local_pbs_horizon={'deadline':1}
        challenge={'job_id':'next','request':{'route':{'kind':'hchain_scoped_q3'}}}
        with patch.object(ex,'_independent_q3_challenge',return_value=[challenge]) as check, \
             patch.object(ex,'_host_has_executing_q3',return_value=True), \
             patch.object(ex,'_pending_preparation_challenges',return_value=[]), \
             patch.object(ex,'_host_readiness_limit',return_value=2), \
             patch.object(ex,'_recover_technical_q3'), patch.object(ex,'_timing_queue'):
            reply=ex.rpc('/v1/poll',dict(host_id='local',source_sha=self.source,slots=0,capacity=2))
            check.assert_called_once_with('local',{},limit=2)
        self.assertEqual(reply['assignments'],[])
        self.assertEqual(reply['eligibility_challenges'],[challenge])

    def test_native_offer_retries_without_claiming_during_queue_lock_contention(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        ex.distributed['local_worker'] = {'prefetch_before_poll': True, 'slots': 2}
        task = self.enqueue(ex, 'wait-for-queue-writer')
        offer = dict(host_id='local', source_sha=self.source, slots=1, capacity=2,
                     native_readiness_checked_at={}, native_prefetch_active=True,
                     resource_report={'readiness_headroom_limit': 2})

        with ThreadPoolExecutor(max_workers=1) as pool:
            with ex.state.cv:
                response = pool.submit(ex.rpc, '/v1/poll', offer).result(timeout=2)
                self.assertEqual(response['dispatch_deferred'], 'QUEUE_LOCK_BUSY')
                self.assertIn(response['deferred_phase'], ('queue_snapshot', 'claim'))
                self.assertEqual(ex.hosts['local']['resource_report'], offer['resource_report'])
                self.assertEqual(response['assignments'], [])
                self.assertIsNone(ex.store.row(task.job.name)['attempt_id'])
        response = ex.rpc('/v1/poll', offer)
        self.assertEqual(len(response['assignments']), 1, response)
        assignment, = response['assignments']
        self.assertEqual(assignment['job_id'], task.job.name)
        self.assertEqual(ex.store.row(task.job.name)['attempt_id'], assignment['attempt_id'])

    def test_native_poll_reuses_the_controller_digest_for_saved_candidates(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        ex.distributed['local_worker'] = {'prefetch_before_poll': True, 'slots': 2}
        jobs = [self.enqueue(ex, f'native-digest-{i}').job.name for i in range(3)]
        observations = {}
        for job in jobs:
            sha = ex.store.row(job)['request_sha256']
            facts = dict(request_sha256=sha, files={'runner': job})
            ex.store.set_eligibility(job, dict(request_sha256=sha, input_hashes=[], eligible_host_ids=['local'],
                                               host_fingerprints={'local': Q.digest(facts)}))
            observations[job] = dict(checked_at=time.monotonic(), request_sha256=sha, facts=facts)
        ex._record_native_readiness(observations)
        offer = dict(host_id='local', source_sha=self.source, slots=1, capacity=2,
                     native_readiness_checked_at={}, native_prefetch_active=True)
        with patch.object(Q, 'digest', wraps=Q.digest) as hashed:
            assignment, = ex.rpc('/v1/poll', offer)['assignments']
        assert assignment['job_id'] in jobs
        assert not any(call.args[0] == proof['facts'] for call in hashed.call_args_list
                       for proof in observations.values())

    def test_native_claim_does_not_hold_queue_during_sqlite_write(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        ex.distributed['local_worker'] = {'prefetch_before_poll': True, 'slots': 2}
        task = self.enqueue(ex, 'slow-native-write')
        writing, release = threading.Event(), threading.Event()
        transaction = ex.store._transaction

        @contextmanager
        def slow_commit(db, **kwargs):
            with transaction(db, **kwargs):
                yield db
                if kwargs.get('write') and kwargs.get('claim_timings') is not None:
                    writing.set()
                    assert release.wait(5)

        offer = dict(host_id='local', source_sha=self.source, slots=1, capacity=2,
                     native_readiness_checked_at={})
        with (patch.object(ex.store, '_transaction', side_effect=slow_commit),
              ThreadPoolExecutor(max_workers=1) as pool):
            pending = pool.submit(ex.rpc, '/v1/poll', offer)
            try:
                assert writing.wait(3)
                assert ex.state.cv.acquire(timeout=1)
                ex.state.cv.release()
                assert task.status == 'QUEUED'
            finally:
                release.set()
            assignment, = pending.result(timeout=3)['assignments']
        assert ex.store.row(task.job.name)['attempt_id'] == assignment['attempt_id']

    def test_distributed_monitor_shutdown_and_startup_failure_leave_no_dispatcher(self):
        before = set(threading.enumerate())
        with patch.object(Q, 'serve', side_effect=OSError('synthetic startup failure')):
            with self.assertRaisesRegex(OSError, 'synthetic startup'):
                self.executor()
        ex = self.executor()
        assert ex.dispatcher is None and ex.monitor.is_alive()
        self.close_one(ex)
        assert not ex.monitor.is_alive()
        assert not [t for t in set(threading.enumerate()) - before
                    if t.name in ('rpe-job-dispatch', 'rpe-owned-process-monitor')]

    def test_price_change_during_native_claim_then_cancel_and_retry(self):
        from trottertracks.rpe_optimizer_concurrent import transition_task
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        ex.distributed['local_worker'] = {'prefetch_before_poll': True, 'slots': 2}
        ex.set_hchain_preparation_priority({'leaf': (1,)})
        task = self.enqueue(ex, 'stale')
        writing, release = threading.Event(), threading.Event()
        transaction = ex.store._transaction

        @contextmanager
        def slow_begin(db, **kwargs):
            if kwargs.get('write') and kwargs.get('claim_timings') is not None:
                writing.set()
                assert release.wait(5)
            with transaction(db, **kwargs):
                yield db

        offer = dict(host_id='local', source_sha=self.source, slots=1, capacity=2,
                     native_readiness_checked_at={})
        with patch.object(ex.store, '_transaction', side_effect=slow_begin), ThreadPoolExecutor(1) as pool:
            future = pool.submit(ex.rpc, '/v1/poll', offer)
            try:
                assert writing.wait(3)
                ex.set_hchain_preparation_priority({'leaf': (0,)})
            finally:
                release.set()
            assert future.result(timeout=3)['dispatch_deferred'] == 'QUEUE_SNAPSHOT_CHANGED'
        with ex.state.cv:
            prior = ex.state.tasks.read_generation()
            ex.store.cancel(task.view.method, task.job.name)
            transition_task(ex.state, task, 'CANCELLED')
            assert task.job.name not in ex.state.tasks.read_generation().queued
            assert prior.observed[task.job].status == 'QUEUED'
        current = self.enqueue(ex, 'fresh')
        start = threading.Barrier(2)

        def poll():
            start.wait(timeout=3)
            return ex.rpc('/v1/poll', dict(offer))['assignments']

        with ThreadPoolExecutor(2) as pool:
            polls = [pool.submit(poll) for _ in range(2)]
            replies = [future.result(timeout=5) for future in polls]
        replies.append(ex.rpc('/v1/poll', offer)['assignments'])
        attempts = {(a['job_id'], a['attempt_id']) for result in replies for a in result}
        assert attempts == {(current.job.name, ex.store.row(current.job.name)['attempt_id'])}
        # Let the asynchronous statistics reader close its SQLite handle
        # before the fixture deletes the temporary directory.
        with ex.state.cv:
            assert ex.state.cv.wait_for(lambda: not getattr(ex.state, 'queue_observation_active', False), 5)
        assert [e['job_id'] for e in ex.store.events() if e['event'] == 'ASSIGN'] == [current.job.name]

    def test_native_claim_discards_an_offer_replaced_during_sqlite_wait(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        ex.distributed['local_worker'] = {'prefetch_before_poll': True, 'slots': 2}
        task = self.enqueue(ex, 'replaced-resource-offer')
        writing, release = threading.Event(), threading.Event()
        transaction = ex.store._transaction

        @contextmanager
        def slow_begin(db, **kwargs):
            if kwargs.get('write') and kwargs.get('claim_timings') is not None:
                writing.set()
                assert release.wait(5)
            with transaction(db, **kwargs):
                yield db

        offer = dict(host_id='local', source_sha=self.source, slots=1, capacity=2,
                     native_readiness_checked_at={})
        with (patch.object(ex.store, '_transaction', side_effect=slow_begin),
              ThreadPoolExecutor(max_workers=1) as pool):
            try:
                pending = pool.submit(ex.rpc, '/v1/poll', offer)
                assert writing.wait(3)
                observed = ex.rpc('/v1/poll', dict(offer, slots=0, observe_only=True))
                assert observed['assignments'] == []
            finally:
                release.set()
            reply = pending.result(timeout=3)
        assert reply['dispatch_deferred'] == 'OFFER_REPLACED'
        assert ex.store.row(task.job.name)['attempt_id'] is None
        assert not [row for row in ex.store.events() if row['event'] == 'ASSIGN']
        assert len(ex.rpc('/v1/poll', offer)['assignments']) == 1

    def test_native_claim_retired_during_commit_is_left_for_rollover_recovery(self):
        from trottertracks.rpe_startup_history import StartupHistory
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        ex.distributed['local_worker'] = {'prefetch_before_poll': True, 'slots': 2}
        task = self.enqueue(ex, 'handoff-during-native-commit')
        ex.startup_history = StartupHistory()
        writing, release = threading.Event(), threading.Event()
        transaction = ex.store._transaction

        @contextmanager
        def slow_commit(db, **kwargs):
            with transaction(db, **kwargs):
                yield db
                if kwargs.get('write') and kwargs.get('claim_timings') is not None:
                    writing.set()
                    assert release.wait(5)

        offer = dict(host_id='local', source_sha=self.source, slots=1, capacity=2,
                     native_readiness_checked_at={})
        with (patch.object(ex.startup_history, 'finish', wraps=ex.startup_history.finish) as finish,
              patch.object(ex.store, '_transaction', side_effect=slow_commit),
              ThreadPoolExecutor(max_workers=1) as pool):
            pending = pool.submit(ex.rpc, '/v1/poll', offer)
            try:
                assert writing.wait(3)
                with ex.state.cv:
                    ex._release_rollover_waiters()
            finally:
                release.set()
            assert pending.result(timeout=3)['assignments'] == []
        owner = ex.store.row(task.job.name)
        assert owner['state'] == 'ASSIGNED' and owner['attempt_id']
        assert not (task.job/'LAUNCH.json').exists()
        assert ex.state.metrics['launched'] == 0
        claim, = [c for c in finish.call_args_list if c.args[0] == 'first_claim']
        assert claim.kwargs['jobs'] == 1 and claim.kwargs['registered'] == 0
        # Do not remove the temporary ledger while the poll's diagnostic
        # reader is still opening SQLite WAL files. Production never waits here.
        with ex.state.cv:
            assert ex.state.cv.wait_for(lambda: not getattr(ex.state, 'queue_observation_active', False), 5)

    def test_native_claim_rolls_back_when_stop_arrives_before_commit(self):
        from trottertracks.rpe_startup_history import StartupHistory
        with patch.dict(os.environ, RPE_PBS_LOCAL_HORIZON='{"deadline":null}'):
            ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        ex.startup_history = StartupHistory()
        assert ex.store.short_operation_condition is ex.state.cv
        ex.distributed['local_worker'] = {'prefetch_before_poll': True, 'slots': 2}
        task = self.enqueue(ex, 'stop-during-native-write')
        connection = ex.store.claim_connection

        @contextmanager
        def stopped_connection(timings):
            with connection(timings) as db:
                (self.run/'STOP_REQUESTED.json').write_text(json.dumps({'reason': 'USER_REQUESTED_STOP'}))
                yield db

        offer = dict(host_id='local', source_sha=self.source, slots=1, capacity=2,
                     native_readiness_checked_at={})
        with patch.object(ex.store, 'claim_connection', side_effect=stopped_connection):
            reply = ex.rpc('/v1/poll', offer)
        assert reply['host_admission']['accepting'] is False
        assert reply['assignments'] == []
        assert ex.store.row(task.job.name)['state'] == 'CANCELLED'
        assert not [row for row in ex.store.events() if row['event'] == 'ASSIGN']
        assert ex.startup_history.claim_pending

    def test_native_snapshot_can_read_in_background_and_reuse_its_result(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        task = self.enqueue(ex, 'background-snapshot')
        started, release = threading.Event(), threading.Event()
        snapshot = ex._ready_queue_snapshot

        def read(**kwargs):
            started.set()
            assert release.wait(5)
            return snapshot(**kwargs)

        with patch.object(ex, '_ready_queue_snapshot', side_effect=read) as pending:
            try:
                first = ex._native_offer_snapshot((), time.monotonic()+3, background=True)
                assert started.wait(2)
                assert first == (None, 'QUEUE_SNAPSHOT_PENDING', None, None)
                second = ex._native_offer_snapshot((), time.monotonic()+3, background=True)
                assert second == first
            finally:
                release.set()
            ex.native_dispatch_snapshot.result(timeout=3)
            result, _, reused, _ = ex._native_offer_snapshot((), time.monotonic()+3, background=True)
            assert reused
            assert [item.job.name for item in result[0]] == [task.job.name]
            assert pending.call_count == 1

    def test_native_ready_offer_uses_the_pending_snapshot_without_another_read(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        task = self.enqueue(ex, 'waiting-for-live-ready-snapshot')
        started, release, waiting = threading.Event(), threading.Event(), threading.Event()
        snapshot = ex._ready_queue_snapshot

        def delayed_read(**kwargs):
            started.set()
            assert release.wait(5)
            return snapshot(**kwargs)

        with (patch.object(ex, '_ready_queue_snapshot', side_effect=delayed_read) as read,
              ThreadPoolExecutor(max_workers=1) as poller):
            try:
                first = ex._native_offer_snapshot((), time.monotonic()+5, background=True)
                assert first[1] == 'QUEUE_SNAPSHOT_PENDING'
                assert started.wait(2)
                pending = ex.native_dispatch_snapshot
                result = pending.result

                def wait_for_read(*, timeout):
                    assert 0 < timeout <= ex.allocation_config['offer_ttl_seconds']
                    waiting.set()
                    return result(timeout=timeout)

                with patch.object(pending, 'result', side_effect=wait_for_read):
                    ready = poller.submit(ex._native_offer_snapshot, (task.job.name,), time.monotonic()+5,
                                          background=True, wait_for_ready=True)
                    assert waiting.wait(1)
                    release.set()
                    rows, _, _, version = ready.result(timeout=3)
                assert version == ex._native_queue_version()
                assert [item.job.name for item in rows[0]] == [task.job.name]
                assert read.call_count == 1
            finally:
                release.set()

    def test_native_offer_returns_before_a_stalled_snapshot_and_keeps_the_job(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        ex.distributed['local_worker'] = {'prefetch_before_poll': True, 'slots': 2}
        task = self.enqueue(ex, 'stalled-snapshot')
        prepared = ex.submit_preparation(dict(method='PR_PAULI', route=dict(kind='preparation'),
            preparation=dict(stage='compile', artificial=True, command=['ARTIFICIAL_ONLY'], outputs=['receipt.json'])),
            budget=2, approved=True)
        started, release = threading.Event(), threading.Event()
        snapshot = ex._ready_queue_snapshot

        def wait_before_snapshot(**kwargs):
            started.set()
            assert release.wait(5)
            return snapshot(**kwargs)

        offer = dict(host_id='local', source_sha=self.source, slots=1, capacity=2,
                     native_readiness_checked_at={}, native_prefetch_active=True)
        with (patch('trottertracks.rpe_optimizer_concurrent._DIRECT_OFFER_SECONDS', .85),
              patch.object(ex, '_ready_queue_snapshot', side_effect=wait_before_snapshot) as pending,
              ThreadPoolExecutor(max_workers=1) as poller):
            try:
                reply = poller.submit(ex.rpc, '/v1/poll', offer)
                assert started.wait(2)
                response = reply.result(timeout=2)
                assert response['dispatch_deferred'] == 'OFFER_EXPIRED'
                assert response['deferred_phase'] == 'queue_snapshot'
                assert response['assignments'] == []
                assert ex.store.row(task.job.name)['attempt_id'] is None
                retry = ex.rpc('/v1/poll', offer)
                assert retry['dispatch_deferred'] == 'QUEUE_SNAPSHOT_PENDING'
                assert pending.call_count == 1
            finally:
                release.set()
            ex.native_dispatch_snapshot.result(timeout=3)
            assert ex.store.row(prepared)['state'] == 'QUEUED'
            assignment, = ex.rpc('/v1/poll', offer)['assignments']
            assert pending.call_count == 1  # Reuse the read that outlasted the first offer.
        assert assignment['job_id'] == task.job.name

    def test_cached_native_offer_uses_current_queue_membership_through_claim(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        ex.distributed['local_worker'] = {'prefetch_before_poll': True, 'slots': 2}
        first = self.enqueue(ex, 'originally-in-native-snapshot')
        offer = dict(host_id='local', source_sha=self.source, slots=1, capacity=2,
                     native_readiness_checked_at={}, native_prefetch_active=True)
        snapshot, _, _, _ = ex._native_offer_snapshot((), time.monotonic()+3)
        assert [task.job.name for task in snapshot[0]] == [first.job.name]
        load_owner_inputs = ex.store.allocation_owner_inputs

        def register_during_planning(owners):
            self.enqueue(ex, 'queued-after-native-snapshot')
            return load_owner_inputs(owners)

        with patch.object(ex.store, 'allocation_owner_inputs', side_effect=register_during_planning):
            reply = ex.rpc('/v1/poll', offer)
        assert reply.get('dispatch_deferred') == 'QUEUE_SNAPSHOT_CHANGED'
        assert not reply['assignments']
        assert ex.store.row(first.job.name)['attempt_id'] is None
        with patch.object(ex, '_ready_queue_snapshot', wraps=ex._ready_queue_snapshot) as read:
            assignment, = ex.rpc('/v1/poll', offer)['assignments']
            assert read.call_count == 1
        assert assignment['job_id'] == first.job.name

    def test_native_offer_returns_its_committed_owner_after_the_deadline(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        ex.distributed['local_worker'] = {'prefetch_before_poll': True, 'slots': 2}
        task = self.enqueue(ex, 'committed-before-deadline')
        offer = dict(host_id='local', source_sha=self.source, slots=1, capacity=2,
                     native_readiness_checked_at={}, native_prefetch_active=True)
        publish = ex._publish_launch_marker
        elapsed = 0

        def publish_after_deadline(row):
            nonlocal elapsed
            elapsed = 11
            return publish(row)

        with (patch('trottertracks.rpe_optimizer_concurrent.time', wraps=time) as clock,
              patch.object(ex, '_publish_launch_marker', side_effect=publish_after_deadline)):
            clock.monotonic.side_effect = lambda: time.monotonic() + elapsed
            reply = ex.rpc('/v1/poll', offer)

        assert 'dispatch_deferred' not in reply
        assignment, = reply['assignments']
        assert assignment['job_id'] == task.job.name
        assert assignment['attempt_id'] == ex.store.row(task.job.name)['attempt_id']

    def test_native_claim_deferral_delivers_existing_owner_without_assigning_again(self):
        ex = self.executor(capacity=2, independent_local_search=True, execution_hosts=['local'])
        ex.distributed['local_worker'] = {'prefetch_before_poll': True, 'slots': 2}
        first = self.enqueue(ex, 'existing-owner')
        offer = dict(host_id='local', source_sha=self.source, slots=1, capacity=2,
                     native_readiness_checked_at={}, native_prefetch_active=True,
                     resource_report={'readiness_headroom_limit': 2})
        existing, = ex.rpc('/v1/poll', offer)['assignments']
        second = self.enqueue(ex, 'next-owner')
        planning, finish = threading.Event(), threading.Event()
        owner_inputs = ex.store.allocation_owner_inputs

        def pause(planned):
            result = owner_inputs(planned)
            planning.set()
            self.assertTrue(finish.wait(5))
            return result

        with (patch.object(ex.store, 'allocation_owner_inputs', side_effect=pause),
              ThreadPoolExecutor(max_workers=1) as pool):
            request = pool.submit(ex.rpc, '/v1/poll', dict(offer, slots=2))
            try:
                if not planning.wait(2):
                    self.fail(request.result(timeout=1))
                with ex.state.cv:
                    finish.set()
                    response = request.result(timeout=2)
                    self.assertEqual(response['deferred_phase'], 'claim')
                    self.assertEqual(response['assignments'], [existing])
                    self.assertIsNone(ex.store.row(second.job.name)['attempt_id'])
            finally:
                finish.set()

        self.assertEqual(ex.store.row(first.job.name)['attempt_id'], existing['attempt_id'])
        durable = [[existing[key] for key in ('job_id', 'attempt_id', 'request_sha256')]]
        assigned, = ex.rpc('/v1/poll', dict(offer, durable_assignments=durable))['assignments']
        self.assertEqual(assigned['job_id'], second.job.name)

    def test_independent_first_q3_poll_prefetches_a_bounded_wave(self):
        ex = self.executor()
        ex.local_pbs_horizon = {'deadline':1}
        ex.hchain_preparation_priority = {}
        with patch.object(ex, '_independent_q3_challenge', return_value=[]) as q3, \
             patch.object(ex, '_pending_preparation_challenges', return_value=[]) as preparation, \
             patch.object(ex, '_host_readiness_limit', return_value=4), \
             patch.object(ex, '_recover_technical_q3'), patch.object(ex, '_timing_queue'):
            reply = ex.rpc('/v1/poll', dict(host_id='local', source_sha=self.source, slots=3,
                                           capacity=8, readiness_inflight={'compiling':'exact'}))
        q3.assert_called_once_with('local', {}, limit=4, inflight={'compiling':'exact'})
        preparation.assert_called_once_with('local', 3, fingerprints={}, inflight={'compiling':'exact'})
        self.assertEqual(reply['assignments'], [])

    def test_independent_readiness_headroom_drives_the_next_wave_during_active_q3(self):
        ex = self.executor()
        ex.local_pbs_horizon = {'deadline':1}
        challenge = {'job_id':'next','request':{'route':{'kind':'hchain_scoped_q3'}}}
        with patch.object(ex, '_independent_q3_challenge', return_value=[challenge]) as q3, \
             patch.object(ex, '_host_has_executing_q3', return_value=True), \
             patch.object(ex, '_host_readiness_limit', return_value=1), \
             patch.object(ex, '_pending_preparation_challenges', return_value=[]), \
             patch.object(ex, '_recover_technical_q3'), patch.object(ex, '_timing_queue'):
            reply = ex.rpc('/v1/poll', dict(host_id='local', source_sha=self.source, slots=1,
                capacity=2, resource_report={'readiness_headroom_limit':8}, observe_only=True))
        q3.assert_called_once_with('local', {}, limit=8)
        self.assertEqual(reply['eligibility_challenges'], [challenge])
        self.assertEqual(reply['assignments'], [])

    def test_independent_readiness_and_dispatch_share_cross_horizon_timing(self):
        ex = self.executor()
        ex.local_pbs_horizon = {'deadline': time.monotonic() + 2400}
        ex.q3_time_priority = True
        def estimate(request, _profile):
            return request['seconds']
        ex.q3_priority_timings = SimpleNamespace(
            refresh=lambda **_: None, snapshot_estimator=lambda: estimate)
        # The shot proxy prefers M=8, but the observed-time estimate favors
        # M=9. The later k at M=9 cannot overtake its own head.
        rows = {}
        self.addCleanup(ex.state.tasks.clear)
        for job, M, k, shots, seconds in (
                ('heavy', 8, 19, 10, 100), ('later', 9, 15, 30, 20), ('light', 9, 12, 20, 50)):
            request = dict(route={'kind': 'hchain_scoped_q3'}, seconds=seconds)
            proposal = dict(vector=(shots, shots) * (M + 1), cost=shots,
                            origin=dict(kind=S.RULE, M=M, balance_horizon_q3=True,
                                        aliases=[dict(kind='GRID', k=k, divisor=4)]))
            ex.state.tasks[job] = SimpleNamespace(
                job=SimpleNamespace(name=job), status='QUEUED', rule=request['route'],
                proposal=proposal, demand=True, owner=job, view=SimpleNamespace(method='PR_DF'),
                enqueue=0, q3_timing_input=(request, None))
            rows[job] = dict(job_id=job, state='QUEUED', method='PR_DF', request=request,
                             request_sha256=job, eligibility={'eligible_host_ids': ['local']})

        order = [task.job.name for task in ex._ready_queue(rows=rows)]
        self.assertEqual(order, ['light', 'later', 'heavy'])
        with patch.object(ex, '_fits_host_walltime', return_value=True), \
             patch.object(ex, '_assignment', side_effect=lambda row, **_: dict(job_id=row['job_id'])), \
             patch.object(ex.store, 'eligible', return_value=False), \
             patch.object(ex.store, 'q3_readiness_rows', side_effect=lambda ids: {job: rows[job] for job in ids}), \
             patch.object(ex.store, 'rows_for', side_effect=lambda ids: {job: rows[job] for job in ids}) as payloads:
            checks = ex._independent_q3_challenge('local', {}, limit=1)
        self.assertEqual(checks, [{'job_id': 'light'}])
        payloads.assert_called_once_with(['light'])

    def test_preparation_skips_an_exact_inflight_check_and_refills_its_window(self):
        ex = object.__new__(DistributedExecutor)
        ex.distributed = {}
        ex.preparation_probe_offsets = {}
        ex._preparation_probe_targets = lambda: {'local'}
        ex._host_supports_stage = lambda *_: True
        ex.store = SimpleNamespace(preparation_states=lambda _: {})
        ex.preparation_pending = {
            job:dict(request={'request_id':job}, decision={'request_sha256':job+'-current'})
            for job in ('first','next','other')}
        ex._pending_preparation_assignment = lambda record,host: dict(job_id=record['request']['request_id'])
        self.assertEqual(ex._pending_preparation_challenges('local', 1,
            inflight={'first':'first-current', 'next':'stale'}), [{'job_id':'next'}])
        self.assertEqual(ex._pending_preparation_challenges('local', 1,
            inflight={'first':'first-current', 'next':'stale'}), [{'job_id':'other'}])

    def test_independent_q3_proof_is_metadata_only_and_requires_compatible_saved_owner(self):
        ex=object.__new__(DistributedExecutor)
        ex.state=SimpleNamespace(cv=threading.Condition(),tasks={})
        task=SimpleNamespace(job=SimpleNamespace(name='q'),status='QUEUED',rule={'kind':'hchain_scoped_q3'})
        ex.state.tasks['q']=task
        ex._ready_queue=lambda **kw:[task]
        ex.pbs_held_methods=set()
        ex._host_supports_stage=lambda *_:True
        ex._fits_host_walltime=lambda *_:True
        row={'job_id':'q','method':'PR_DF','state':'QUEUED','request':{'route':{'kind':'hchain_scoped_q3'}},
             'request_sha256':'fixture','eligibility':{'eligible_host_ids':['local']}}
        ex.store=SimpleNamespace(rows_for=lambda ids:{'q':row},q3_readiness_rows=lambda ids:{'q':row},
                                 eligible=lambda req,el,host,facts,jid,**kw:jid in facts)
        ex._assignment=lambda row,host_id:dict(job_id='q',attempt_id=None,request=row['request'])
        result=ex._independent_q3_challenge('local',{})
        self.assertEqual(result,[dict(job_id='q',request=row['request'])])
        self.assertEqual(row['state'],'QUEUED')
        self.assertEqual(ex._independent_q3_challenge('local',{'q':{'current':True}}),[])
        row['eligibility']['eligible_host_ids']=['other']
        self.assertEqual(ex._independent_q3_challenge('local',{}),[])

    def test_saturated_proof_window_skips_current_head_and_stays_bounded(self):
        ex=object.__new__(DistributedExecutor)
        ex.state=SimpleNamespace(cv=threading.Condition(),tasks={})
        jobs = ('first','second','third','fourth')
        rows = {}
        for job in jobs:
            ex.state.tasks[job]=SimpleNamespace(job=SimpleNamespace(name=job),status='QUEUED',
                                                rule={'kind':'hchain_scoped_q3'})
            rows[job]={'job_id':job,'method':'PR_DF','state':'QUEUED',
                       'request':{'route':{'kind':'hchain_scoped_q3'}},
                       'request_sha256':'fixture-'+job,'eligibility':{'eligible_host_ids':['local']}}
        ex._ready_queue=lambda **kw:list(ex.state.tasks.values())
        ex.pbs_held_methods=set()
        ex._host_supports_stage=lambda *_:True
        ex._fits_host_walltime=lambda *_:True
        payload_reads=[]
        def full_rows(ids):
            payload_reads.extend(ids)
            return {job:rows[job] for job in ids}
        ex.store=SimpleNamespace(rows_for=full_rows,
            q3_readiness_rows=lambda ids:{job:{k:v for k,v in rows[job].items() if k!='request'} for job in ids},
            eligible=lambda req,el,host,facts,jid,**kw:jid in facts)
        ex._assignment=lambda row,host_id:dict(job_id=row['job_id'],attempt_id=None,request=row['request'])
        hints=ex._independent_q3_challenge('local',{'first':{'current':True}},limit=2)
        self.assertEqual([item['job_id'] for item in hints],['second','third'])
        self.assertTrue(all('attempt_id' not in item for item in hints))
        self.assertEqual(payload_reads,['second','third'])
        payload_reads.clear()
        hints = ex._independent_q3_challenge('local', {'first': {'current': True}}, limit=2,
                                             inflight={'second': 'fixture-second', 'third': 'stale'})
        self.assertEqual([item['job_id'] for item in hints], ['third', 'fourth'])
        self.assertEqual(payload_reads,['third','fourth'])

    def test_local_second_slot_only_pairs_sized_price_calibrations(self):
        from types import SimpleNamespace
        trial = DistributedExecutor.__new__(DistributedExecutor)
        profile = {'host_id': 'local', 'preparation_profiles': [dict(stage='compile',
                   provider='DF_CALIBRATION', profile=dict(host_id='local', task_cpu_count=4))]}
        trial.distributed = dict(local_worker=profile, local_calibration_pair=dict(memory_reserve_bytes=100))
        calib = dict(route={'kind': 'preparation'}, preparation=dict(stage='compile', provider='DF_CALIBRATION',
                     source={}, parallel_df_price_axes=True))
        trial._owned_attempts = lambda: [dict(host_id='local', job_id='first')]
        trial.store = SimpleNamespace(row=lambda _: {'request': calib})
        with patch('trottertracks.rpe_q3_resources.resource_snapshot', return_value={
                'machine_mem_available_bytes': 200, 'allowed_cpu_count': 8}) as resources:
            self.assertTrue(trial._local_calibration_pair_allows('local', calib))
            self.assertFalse(trial._local_calibration_pair_allows('local', {'route': {'kind': 'Q3'}}))
            resources.return_value['allowed_cpu_count'] = 7
            self.assertFalse(trial._local_calibration_pair_allows('local', calib))
            resources.return_value.update(allowed_cpu_count=8, remaining_group_memory_bytes=99)
            self.assertFalse(trial._local_calibration_pair_allows('local', calib))
            trial.distributed['local_calibration_pair']['pf_preparation'] = True
            profile['preparation_profiles'].append(dict(stage='audit', provider='PF_AUDIT',
                profile=dict(host_id='local', task_cpu_count=1)))
            audit = dict(route={'kind': 'preparation'},
                         preparation=dict(stage='audit', provider='PF_AUDIT', source={}))
            trial.store.row = lambda _: {'request': audit}
            resources.return_value.update(remaining_group_memory_bytes=100)
            self.assertTrue(trial._local_calibration_pair_allows('local', audit))

    def test_preparation_preference_yields_only_while_worker_can_take_the_task(self):
        import time
        ex = self.executor(preparation_host_preference=dict(
            providers=['PF_AUDIT'], host='local0-wsl', seconds=12))
        row = dict(job_id='fixture', enqueued_epoch=time.time(),
                   request=dict(preparation=dict(provider='PF_AUDIT')))
        ex.rpc('/v1/poll', dict(host_id='local0-wsl', slots=1, capacity=1,
                               source_sha=self.source, observe_only=True))
        policy, error = ex._host_admission_policy()
        self.assertTrue(ex._wait_for_preparation_preference('local', row, policy, error))
        self.assertFalse(ex._wait_for_preparation_preference('local0-wsl', row, policy, error))
        ex.preparation_pending['fixture'] = dict(failures={'local0-wsl': 'HOLD'})
        self.assertFalse(ex._wait_for_preparation_preference('local', row, policy, error))
        ex.preparation_pending.clear()
        row['enqueued_epoch'] -= 13
        self.assertFalse(ex._wait_for_preparation_preference('local', row, policy, error))
        prep = dict(method='ARTIFICIAL', route=dict(kind='preparation'),
                    preparation=dict(stage='audit', provider='PF_AUDIT', artificial=True,
                                     command=['ARTIFICIAL_ONLY'], outputs=['receipt.json']))
        job = ex.submit_preparation(prep, approved=True, budget=1)
        poll = dict(slots=1, capacity=1, source_sha=self.source)
        self.assertEqual(ex.rpc('/v1/poll', dict(poll, host_id='local'))['assignments'], [])
        assignments = ex.rpc('/v1/poll', dict(poll, host_id='local0-wsl'))['assignments']
        self.assertEqual([item['job_id'] for item in assignments], [job])

    def test_slot_offer_cannot_claim_a_different_resource_class(self):
        server = SimpleNamespace(server_address=('127.0.0.1', 1), shutdown=lambda: None,
                                 server_close=lambda: None)
        with patch.object(Q, 'serve', return_value=(server, SimpleNamespace(join=lambda: None))):
            ex = self.executor()
        jobs = {}
        for provider in ('COLD', 'MEASURED_A', 'MEASURED_B'):
            request = dict(method='ARTIFICIAL', route=dict(kind='preparation'),
                preparation=dict(stage='audit', provider=provider, artificial=True,
                                 command=['ARTIFICIAL_ONLY'], outputs=['receipt.json']))
            jobs[provider] = ex.submit_preparation(request, approved=True, budget=3)
        value = dict(host_id='local', slots=2, capacity=2, source_sha=self.source,
                     resource_report=dict(admitted_task_classes=['preparation:audit:MEASURED_A',
                                                                 'preparation:audit:MEASURED_B'],
                         admitted_task_class_slots={'preparation:audit:MEASURED_A':0,'preparation:audit:MEASURED_B':1}))
        assignments = ex.rpc('/v1/poll', value)['assignments']
        self.assertEqual({item['job_id'] for item in assignments}, {jobs['MEASURED_B']})
        self.assertEqual(ex.store.row(jobs['MEASURED_A'])['state'], 'QUEUED')
        self.assertEqual(ex.store.row(jobs['COLD'])['state'], 'QUEUED')

    def close_one(self, executor):
        # The fixture starts no processes, so release only its synthetic tasks
        # to avoid hanging test teardown when testing a missing _finished call.
        from trottertracks.rpe_optimizer_concurrent import transition_task
        with executor.state.cv:
            for task in executor.state.tasks.values():
                if task.status == 'RUNNING':
                    transition_task(executor.state,task,'DONE'); task.event.set()
            executor.state.active = 0
            executor.state.cv.notify_all()
        executor.finish()

    def close_all(self):
        for executor in self.executors:
            self.close_one(executor)
            # A final asynchronous queue snapshot may still publish status.
            # Wait here only, before TemporaryDirectory removes the fixture.
            with executor.state.cv:
                self.assertTrue(executor.state.cv.wait_for(
                    lambda: not getattr(executor.state, 'queue_observation_active', False), timeout=5))

    def proposal(self, name):
        return dict(configuration_id=name, vector=(1, 1, 1, 1), cost=Fraction(4), origin=dict(kind='ARTIFICIAL'))

    def enqueue(self, executor, name):
        return executor.for_method('PR_PAULI')._enqueue(self.proposal(name), demand=True)

    def poll(self, executor, slots=1):
        return executor.rpc('/v1/poll', dict(host_id='server1', slots=slots, cached_prefixes=[], source_sha=self.source))

    def completion(self, assignment):
        request = assignment['request']
        allocation = [dict(m=m, N_X=x, N_Y=y) for m, (x, y) in enumerate(zip(request['N_X'], request['N_Y']))]
        outcome = dict(status=O.PASS, MSE_lower=dict(numerator=1, denominator=500),
            MSE_upper=dict(numerator=1, denominator=500), artificial=True,
            identity=dict(request['expected'], allocation=allocation, contract_matches=True),
            request_id=assignment['job_id'], route='artificial')
        files = {'OUTCOME.json': outcome, 'PROCESS_RETURN.json': dict(returncode=0, signal=None)}
        return dict(host_id='server1', job_id=assignment['job_id'], attempt_id=assignment['attempt_id'],
            request_sha256=assignment['request_sha256'],
            files={name: base64.b64encode(json.dumps(value).encode()).decode() for name, value in files.items()})

    def test_independent_q3_reservation_does_not_hold_dispatch_lock(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        ready = self.enqueue(ex, 'ready-before-slow-reservation')
        view = ex.for_method('PR_PAULI')
        proposal = self.proposal('slow-reservation')
        job = view.job_dir(proposal)
        reserve = ex.store.reserve_row
        committed, release = threading.Event(), threading.Event()

        def slow_reserve(**item):
            row = reserve(**item)
            committed.set()
            self.assertTrue(release.wait(5))
            return row

        with ThreadPoolExecutor(max_workers=2) as pool, patch.object(ex.store, 'reserve_row', slow_reserve):
            pending = pool.submit(view._enqueue, proposal)
            try:
                self.assertTrue(committed.wait(3))
                poll = pool.submit(ex.rpc, '/v1/poll', dict(host_id='local', slots=2, source_sha=self.source))
                assigned, = poll.result(timeout=3)['assignments']
                self.assertEqual(assigned['job_id'], ready.job.name)
                self.assertEqual(ex.store.row(job.name)['state'], 'QUEUED')
                self.assertFalse((job/'LAUNCH.json').exists())
            finally:
                release.set()
            self.assertEqual(pending.result(timeout=3).job, job)
        self.assertTrue((job/'REQUEST.json').is_file())

    def test_independent_q3_reservation_respects_stop_before_publication(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        view = ex.for_method('PR_PAULI')
        proposal = self.proposal('stop-during-reservation')
        job = view.job_dir(proposal)
        reserve = ex.store.reserve_row

        def stop_after_commit(**item):
            row = reserve(**item)
            (ex.run_dir/'STOP_REQUESTED.json').write_text('{"reason":"USER_REQUESTED_STOP"}')
            return row

        with patch.object(ex.store, 'reserve_row', stop_after_commit):
            self.assertIs(view._enqueue(proposal), False)
        self.assertEqual(ex.store.row(job.name)['state'], 'CANCELLED')
        self.assertNotIn(job, ex.state.tasks)
        self.assertFalse((job/'LAUNCH.json').exists())

    def test_independent_q3_request_read_leaves_dispatch_open(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        ready = self.enqueue(ex, 'ready-during-request-read')
        view = ex.for_method('PR_PAULI')
        proposal = self.proposal('slow-request-read')
        job = view.job_dir(proposal)
        entered, release = threading.Event(), threading.Event()
        load = ex.store.row
        reads = 0

        def slow_read(job_id):
            nonlocal reads
            if job_id == job.name:
                reads += 1
                if reads == 2:
                    self.assertFalse(ex.state.cv._is_owned())
                    entered.set()
                    self.assertTrue(release.wait(5))
            return load(job_id)

        with ThreadPoolExecutor(max_workers=2) as pool, patch.object(ex.store, 'row', slow_read):
            pending = pool.submit(view._enqueue, proposal)
            try:
                self.assertTrue(entered.wait(3))
                poll = pool.submit(ex.rpc, '/v1/poll', dict(host_id='local', slots=2, source_sha=self.source))
                assigned, = poll.result(timeout=3)['assignments']
                self.assertEqual(assigned['job_id'], ready.job.name)
            finally:
                release.set()
            self.assertEqual(pending.result(timeout=3).job, job)

    def test_independent_q3_receipts_share_one_commit_before_acknowledgement(self):
        ex = self.executor(capacity=4, independent_local_search=True, execution_hosts=['local'])
        for i in range(4):
            self.enqueue(ex, f'batch-completion-{i}')
        owned = ex.rpc('/v1/poll', dict(host_id='local', slots=4, source_sha=self.source))['assignments']
        self.assertEqual(len(owned), 4)
        packets = [dict(self.completion(row), host_id='local') for row in owned]
        # The per-attempt transfer lock uses stripes. Use two independent
        # stripes so this fixture always reaches the same commit cohort.
        stripe = lambda packet: hash((packet['job_id'], packet['attempt_id'])) % len(ex.transfer_locks)
        first = packets[0]
        second = next(packet for packet in packets if stripe(packet) != stripe(first))
        with (patch.object(ex.store, 'complete_hashed_many', wraps=ex.store.complete_hashed_many) as write,
              ThreadPoolExecutor(2) as pool):
            with ex.worker_state_write_lock:
                replies = [pool.submit(ex.rpc, '/v1/complete', packet) for packet in (first, second)]
                deadline = time.monotonic()+5
                while time.monotonic() < deadline:
                    with ex.worker_state_batch_lock:
                        if len(ex.q3_completion_batch or ()) == 2:
                            break
                    time.sleep(.005)
                else:
                    self.fail('Verified receipts did not gather in a batch')
                self.assertTrue(all(not reply.done() for reply in replies))
                self.assertTrue(all(ex.store.row(p['job_id'])['state'] == 'ASSIGNED' for p in (first, second)))
            self.assertEqual([reply.result(timeout=5) for reply in replies],
                             [dict(ok=True, duplicate=False)]*2)
            write.assert_called_once()
        self.assertEqual(ex.state.metrics['q3_completion_batch_items'], 2)
        self.assertEqual(ex.rpc('/v1/complete', first), dict(ok=True, duplicate=True))
        for packet in packets:
            if packet not in (first, second):
                ex.rpc('/v1/complete', packet)
        self.assertEqual(sum(event['event'] == 'ACCEPT' for event in ex.store.events()), 4)

    def test_busy_q3_reservation_releases_queue_condition_and_rechecks_stop(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        view = ex.for_method('PR_PAULI')
        reserve = ex.store.reserve_row

        def run(proposal, stop):
            entered = threading.Event()

            def reserve_candidate(**item):
                entered.set()
                return reserve(**item)

            with (patch.object(ex.store, 'reserve_row', side_effect=reserve_candidate),
                  ThreadPoolExecutor(1) as pool):
                with ex.store._connection(write=True):
                    future = pool.submit(view._enqueue, proposal, demand=True)
                    self.assertTrue(entered.wait(2))
                    self.assertTrue(ex.state.cv.acquire(timeout=2))
                    try:
                        self.assertFalse(future.done())
                        if stop:
                            Q.atomic_json(ex.run_dir/'STOP_REQUESTED.json', {'reason': 'USER_REQUESTED_STOP'})
                    finally:
                        ex.state.cv.release()
                    if stop:
                        self.assertIs(future.result(timeout=3), False)
                return future.result(timeout=5)

        active = run(self.proposal('contention-retry'), False)
        self.assertIsNotNone(active)
        self.assertEqual(ex.store.row(active.job.name)['state'], 'QUEUED')
        # Remove the first unclaimed row so STOP does not itself need a
        # cancellation transaction while the synthetic writer is paused.
        with ex.state.cv:
            ex._cancel(active)
        stopped = self.proposal('contention-stop')
        self.assertIs(run(stopped, True), False)
        self.assertIsNone(ex.store.row(view.job_dir(stopped).name))

    def test_q3_registration_does_not_hold_queue_condition_during_progress_write(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        view = ex.for_method('PR_PAULI')
        prepared = threading.Event()
        restore = view._restore_task

        def restore_candidate(*args, **kwargs):
            task = restore(*args, **kwargs)
            prepared.set()
            return task

        with (patch.object(view, '_restore_task', side_effect=restore_candidate),
              ThreadPoolExecutor(1) as pool):
            with ex.lock:
                queued = pool.submit(view._enqueue, self.proposal('blocked-progress-write'), demand=True)
                self.assertTrue(prepared.wait(2))
                self.assertTrue(ex.state.cv.acquire(timeout=2))
                try:
                    self.assertFalse(queued.done())
                finally:
                    ex.state.cv.release()
            self.assertEqual(queued.result(timeout=3).status, 'QUEUED')

    def test_native_q3_recovery_opens_its_connection_outside_the_queue_lock(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        view = ex.for_method('PR_PAULI')
        proposal = self.proposal('recover-owner-with-slow-connection')
        task = view._enqueue(proposal, demand=True)
        assignment, = ex.rpc('/v1/poll', dict(host_id='local', slots=1, source_sha=self.source))['assignments']
        with ex.state.cv:
            ex.state.tasks.pop(task.job)
            ex.state.active -= 1
        snapshot_read = threading.Event()
        opening, release = threading.Event(), threading.Event()
        original_row = ex.store.row
        original_connection = ex.store._connection

        def row(job_id):
            result = original_row(job_id)
            snapshot_read.set()
            return result

        @contextmanager
        def slow_connection(**kwargs):
            if snapshot_read.is_set() and not opening.is_set():
                opening.set()
                assert release.wait(5)
            with original_connection(**kwargs) as database:
                yield database

        with (patch.object(ex.store, 'row', side_effect=row),
              patch.object(ex.store, '_connection', side_effect=slow_connection),
              ThreadPoolExecutor(1) as pool):
            future = pool.submit(view._enqueue, proposal, True)
            try:
                self.assertTrue(opening.wait(3))
                self.assertTrue(ex.state.cv.acquire(timeout=1))
                ex.state.cv.release()
            finally:
                release.set()
            self.assertEqual(future.result(timeout=3).status, 'RUNNING')
        self.assertEqual(ex.store.row(task.job.name)['attempt_id'], assignment['attempt_id'])
        ex.rpc('/v1/complete', dict(self.completion(assignment), host_id='local'))

    def test_native_q3_does_not_reconcile_the_owner_of_an_adopted_verdict(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        view = ex.for_method('PR_PAULI')
        proposal = self.proposal('previously-adopted-verdict')
        task = view._enqueue(proposal, demand=True)
        assignment, = ex.rpc('/v1/poll', dict(host_id='local', slots=1, source_sha=self.source))['assignments']
        ex.rpc('/v1/complete', dict(self.completion(assignment), host_id='local'))
        self.assertEqual(view.answer(proposal)['status'], O.PASS)
        self.assertIsNotNone(ex.store.row(task.job.name)['adopted_epoch'])
        with ex.state.cv:
            ex.state.tasks.pop(task.job, None)
        with patch.object(ex.store, 'attempt_owner', side_effect=AssertionError('read a settled owner')):
            self.assertIsNone(view._enqueue(proposal, demand=True))

    def test_native_q3_skips_the_queue_lock_for_an_unadopted_verdict(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        view = ex.for_method('PR_PAULI')
        proposal = self.proposal('received-but-unadopted-verdict')
        task = view._enqueue(proposal, demand=True)
        assignment, = ex.rpc('/v1/poll', dict(host_id='local', slots=1, source_sha=self.source))['assignments']
        ex.rpc('/v1/complete', dict(self.completion(assignment), host_id='local'))
        row = ex.store.row(task.job.name)
        self.assertEqual((row['state'], row['adopted_epoch']), ('ACCEPTED', None))
        self.assertEqual(row['detail']['outcome_status'], O.PASS)
        with ex.state.cv:
            ex.state.tasks.pop(task.job, None)
        held = []
        original_lock = view._rpc_queue_lock

        def recording_lock(path, *args, **kwargs):
            held.append(path)
            return original_lock(path, *args, **kwargs)

        with (patch.object(ex.store, 'attempt_owner', side_effect=AssertionError('read a settled owner')),
              patch.object(view, '_rpc_queue_lock', side_effect=recording_lock)):
            self.assertIsNone(view._enqueue(proposal, demand=True))
        self.assertNotIn('q3_enqueue_recovery', held)
        # The verdict is still adopted through the ordinary answer path.
        self.assertEqual(view.answer(proposal)['status'], O.PASS)
        self.assertIsNotNone(ex.store.row(task.job.name)['adopted_epoch'])

    def test_standby_reoffer_skips_an_unadopted_verdict_without_ledger_reads(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'], capacity=4)
        view = ex.for_method('PR_PAULI')
        proposal = self.proposal('unadopted-standby-verdict')
        task = view._enqueue(proposal, demand=True)
        assignment, = ex.rpc('/v1/poll', dict(host_id='local', slots=1, source_sha=self.source))['assignments']
        ex.rpc('/v1/complete', dict(self.completion(assignment), host_id='local'))
        self.assertEqual(ex.store.row(task.job.name)['adopted_epoch'], None)
        with ex.state.cv:
            ex.state.tasks.pop(task.job, None)
        self.assertNotIn(task.job, ex.state.settled_standby_jobs)
        view.prefetch_standby(None, [proposal])
        self.assertIn(task.job, ex.state.settled_standby_jobs)
        # A resumed selector re-offers the same unadopted verdict on every
        # wakeup. The terminal row is not read again.
        with patch.object(ex.store, 'row', side_effect=AssertionError('reread a settled verdict')):
            view.prefetch_standby(None, [proposal])
            self.assertTrue(view._standby_has_task(proposal))
        # Adoption still uses the ordinary answer path.
        self.assertEqual(view.answer(proposal)['status'], O.PASS)
        self.assertIsNotNone(ex.store.row(task.job.name)['adopted_epoch'])

    def test_standby_does_not_settle_a_technical_outcome(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'], capacity=4)
        view = ex.for_method('PR_PAULI')
        proposal = self.proposal('technical-standby-outcome')
        task = view._enqueue(proposal, demand=True)
        assignment, = ex.rpc('/v1/poll', dict(host_id='local', slots=1, source_sha=self.source))['assignments']
        ex.rpc('/v1/complete', dict(self.completion(assignment), host_id='local'))
        with ex.store._connection(write=True) as db:
            db.execute("UPDATE jobs SET detail=json_set(detail,'$.outcome_status','UNKNOWN') WHERE job_id=?",
                       (task.job.name,))
        with ex.state.cv:
            ex.state.tasks.pop(task.job, None)
        view.prefetch_standby(None, [proposal])
        self.assertNotIn(task.job, ex.state.settled_standby_jobs)

    def test_native_q3_technical_outcome_still_rechecks_the_owner_under_the_lock(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        view = ex.for_method('PR_PAULI')
        proposal = self.proposal('technical-outcome-stays-locked')
        task = view._enqueue(proposal, demand=True)
        assignment, = ex.rpc('/v1/poll', dict(host_id='local', slots=1, source_sha=self.source))['assignments']
        ex.rpc('/v1/complete', dict(self.completion(assignment), host_id='local'))
        with ex.store._connection(write=True) as db:
            db.execute("UPDATE jobs SET detail=json_set(detail,'$.outcome_status','UNKNOWN') WHERE job_id=?",
                       (task.job.name,))
        with ex.state.cv:
            ex.state.tasks.pop(task.job, None)
        held, owners = [], []
        original_lock, original_owner = view._rpc_queue_lock, ex.store.attempt_owner

        def recording_lock(path, *args, **kwargs):
            held.append((path, kwargs.get('phase')))
            return original_lock(path, *args, **kwargs)

        def recording_owner(*args, **kwargs):
            owners.append(args[0])
            return original_owner(*args, **kwargs)

        with (patch.object(ex.store, 'attempt_owner', side_effect=recording_owner),
              patch.object(view, '_rpc_queue_lock', side_effect=recording_lock)):
            self.assertIsNone(view._enqueue(proposal, demand=True))
        self.assertIn(('q3_enqueue_recovery', 'row_ACCEPTED'), held)
        # No write by this controller since the row was read: the journal
        # vouches for the owner without a second SQLite read under the lock.
        self.assertEqual(owners, [])
        # A write by this controller after the read makes the locked recheck read it.
        held.clear()
        original_row = ex.store.row

        def row_then_write(job_id):
            row = original_row(job_id)
            if job_id == task.job.name:
                ex.store.record_result_reuse(job_id, 'local')
            return row

        with (patch.object(ex.store, 'attempt_owner', side_effect=recording_owner),
              patch.object(ex.store, 'row', side_effect=row_then_write),
              patch.object(view, '_rpc_queue_lock', side_effect=recording_lock)):
            self.assertIsNone(view._enqueue(proposal, demand=True))
        self.assertIn(('q3_enqueue_recovery', 'row_ACCEPTED'), held)
        self.assertEqual(owners, [task.job.name])

    def _record_owner_reads(self, ex, view):
        """Record (job_ids, queue locks held) for each durable owner read."""
        inside, reads = [], []
        original_lock, original_owners = view._rpc_queue_lock, ex.store.attempt_owners

        @contextmanager
        def recording_lock(path, *args, **kwargs):
            with original_lock(path, *args, **kwargs) as acquired:
                inside.append(path)
                try:
                    yield acquired
                finally:
                    inside.pop()

        def recording_owners(job_ids, **kwargs):
            job_ids = list(job_ids)
            reads.append((tuple(job_ids), tuple(inside)))
            return original_owners(job_ids, **kwargs)

        return reads, inside, recording_lock, recording_owners

    def test_native_q3_publication_reads_the_owner_outside_the_queue_lock(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        view = ex.for_method('PR_PAULI')
        proposal = self.proposal('owner-read-before-publication-lock')
        job = view.job_dir(proposal).name
        reads, inside, recording_lock, recording_owners = self._record_owner_reads(ex, view)
        stop_checks, original_stop = [], view._user_stop_requested

        def recording_stop():
            stop_checks.append(tuple(inside))
            return original_stop()

        with (patch.object(view, '_rpc_queue_lock', side_effect=recording_lock),
              patch.object(ex.store, 'attempt_owners', side_effect=recording_owners),
              patch.object(view, '_user_stop_requested', side_effect=recording_stop)):
            task = view._enqueue(proposal, demand=True)
        self.assertEqual(task.status, 'QUEUED')
        self.assertIn(((job,), ()), reads)
        self.assertEqual([read for read in reads if job in read[0] and read[1]], [])
        # Shared-filesystem STOP markers are not read under the publication lock.
        self.assertTrue(stop_checks)
        self.assertEqual([held for held in stop_checks if 'q3_enqueue_publish' in held], [])
        assignment, = ex.rpc('/v1/poll', dict(host_id='local', slots=1, source_sha=self.source))['assignments']
        self.assertEqual(assignment['job_id'], job)
        ex.rpc('/v1/complete', dict(self.completion(assignment), host_id='local'))
        self.assertEqual(view.answer(proposal)['status'], O.PASS)

    def test_native_q3_publication_rereads_an_owner_this_controller_changed_after_reading(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        view = ex.for_method('PR_PAULI')
        proposal = self.proposal('owner-cancelled-before-publication-lock')
        job = view.job_dir(proposal).name
        reads, _, recording_lock, recording_owners = self._record_owner_reads(ex, view)
        cancelled = []

        def read_then_cancel(job_ids, **kwargs):
            owners = recording_owners(job_ids, **kwargs)
            owner = owners.get(job)
            if not cancelled and owner and owner['state'] == 'QUEUED' and not reads[-1][1]:
                # Another controller thread retires the unpublished
                # reservation after this read and before the publication lock.
                cancelled.append(ex.store.cancel(view.method, job))
            return owners

        with (patch.object(view, '_rpc_queue_lock', side_effect=recording_lock),
              patch.object(ex.store, 'attempt_owners', side_effect=read_then_cancel)):
            self.assertIs(view._enqueue(proposal, demand=True), False)
        self.assertEqual(cancelled, [True])
        self.assertIn(((job,), ('q3_enqueue_publish',)), reads)
        self.assertIsNone(ex.state.tasks.get(view.job_dir(proposal)))
        self.assertEqual(ex.store.row(job)['state'], 'CANCELLED')

    def test_native_q3_stop_after_the_publication_check_cancels_the_published_task(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        view = ex.for_method('PR_PAULI')
        proposal = self.proposal('stop-after-publication-check')
        job = view.job_dir(proposal).name
        reads, inside, recording_lock, recording_owners = self._record_owner_reads(ex, view)
        original_stop, stopped = view._user_stop_requested, []

        def stop_after_check():
            stopping = original_stop()
            if not stopped and not inside and ((job,), ()) in reads:
                # The STOP arrives after the publication's own check.
                Q.atomic_json(ex.run_dir/'STOP_REQUESTED.json', {'reason': 'USER_REQUESTED_STOP'})
                stopped.append(stopping)
            return stopping

        with (patch.object(view, '_rpc_queue_lock', side_effect=recording_lock),
              patch.object(ex.store, 'attempt_owners', side_effect=recording_owners),
              patch.object(view, '_user_stop_requested', side_effect=stop_after_check)):
            task = view._enqueue(proposal, demand=True)
        self.assertEqual(stopped, [False])
        self.assertEqual(task.status, 'QUEUED')
        # The next STOP check, by any thread, retires it like any queued task.
        self.assertTrue(view._user_stop_requested())
        self.assertEqual(task.status, 'CANCELLED')
        row = ex.store.row(job)
        self.assertEqual((row['state'], row['detail']['cancellation']['reason']),
                         ('CANCELLED', 'USER_STOP_REQUESTED'))
        self.assertEqual(ex.rpc('/v1/poll', dict(host_id='local', slots=1, source_sha=self.source))['assignments'], [])

    def test_release_pending_q3_resumes_exact_owner_and_adopts_once(self):
        from trottertracks import rpe_pbs_pending_q3 as H, rpe_q3_worker as W
        import fcntl

        root = Path(self.tmp.name)/'run'
        self.run = part = root/'independent-search/parts'/('p'*20)
        first = self.executor(local_result_manifest=True)
        task = self.enqueue(first,'finished-at-release')
        assignment, = first.rpc('/v1/poll',dict(host_id='local',slots=1,source_sha=self.source))['assignments']
        job, attempt = assignment['job_id'], assignment['attempt_id']
        first.rpc('/v1/state',dict(host_id='local',job_id=job,attempt_id=attempt,state='RUNNING',detail={}))
        leaf = part/'worker'/job/attempt
        leaf.mkdir(parents=True)
        Q.atomic_json(leaf/'ASSIGNMENT.json', assignment)
        Q.atomic_json(leaf/'WORKER_PROFILE.json',dict(host_id='local',local_result_manifest=True))
        Q.atomic_json(leaf/'WORKER_STATE.json',dict(state='COMPLETED_PENDING_TRANSFER',detail={}))
        for name, raw in self.completion(assignment)['files'].items():
            (leaf/name).write_bytes(base64.b64decode(raw))
        old_token, new_token = 'a'*32, 'b'*32
        allocation = root/'allocations'/old_token
        allocation.mkdir(parents=True)
        update = dict(worker_source=self.source,worker_root=str(ROOT),handoff_completed_q3=True)
        release = dict(allocation=str(allocation),token=old_token,pbs_job_id='synthetic-pbs',
                       clock_id='synthetic-clock',source='c'*40,successor=self.source)
        Q.atomic_json(allocation/'CONTROL.json',dict(stop=True,transport_release_update=update))
        state = dict(source_sha=release['source'],clock_id=release['clock_id'],
                     job_id=release['pbs_job_id'],state='DRAINING')
        Q.atomic_json(allocation/'STATE.json',state)
        Q.atomic_json(allocation/'SESSION_START.json',dict(job_id=release['pbs_job_id']))
        Q.atomic_json(leaf/'PBS_ATTEMPT_OWNER.json',dict(
            {k:assignment[k] for k in ('job_id','attempt_id','request_sha256')},
            allocation_dir=str(allocation),token=old_token,clock_id=release['clock_id'],
            pbs_job_id=release['pbs_job_id'],supervisor_pid=1234))
        Q.atomic_json(part/'STOP_REQUESTED.json',dict(reason='PBS_BLOCK_HANDOFF',
                          release_update=dict(source=self.source)))
        first._controller_rollover_part = part
        with patch.dict(os.environ,dict(PBS_JOBID=release['pbs_job_id'],
                                        RPE_PBS_Q3_ALLOCATION_DIR=str(allocation))):
            self.assertEqual(H.scope(part),release)
            with patch.object(W,'supervisor_session_ended',return_value=True):
                record=H.publish(leaf,assignment,release)
            # No old receiver and no transfer. The controller can exit with
            # the original row still RUNNING, with no scientific re-run.
            first.finish()
        self.assertEqual(first.store.row(job)['state'],'RUNNING')
        Q.atomic_json(allocation/'STATE.json',dict(state,state='EXITED',exit_reason='CONTROLLER_STOP_DRAIN'))
        Q.atomic_json(allocation/'SESSION_END.json',dict(reason='WORKER_EXIT',returncode=0))
        Q.atomic_json(part/'distributed/LOCAL_WORKER_EXIT.json',dict(
            reason='RELEASE_PENDING_Q3_HANDOFF',returncode=0,
            controller_pid=json.loads((part/'distributed/ENDPOINT.json').read_bytes())['pid']))
        (part/'worker/WORKER.lock').touch()
        row = first.store.row(job)
        self.assertEqual(H.verify(part,row,sessions={old_token},update=update),record)
        with (part/'worker/WORKER.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                H.verify(part,row,sessions={old_token},update=update)
        with self.assertRaises(ValueError):
            H.verify(part,row,sessions={new_token},update=update)
        proof = {k:record[k] for k in ('token','job_id','attempt_id','request_sha256','completion_sha256')}
        saved = root/'recovery'/'fixture'
        saved.mkdir(parents=True)
        Q.atomic_json(saved/'SESSIONS.json',dict(previous={'host':old_token},
            selected={'host':new_token},release_update=update,pending_q3_deliveries={part.name:[proof]}))
        (part/'STOP_REQUESTED.json').unlink()
        with patch.dict(os.environ,dict(PBS_JOBID='new-reservation',
                RPE_PBS_Q3_ALLOCATION_DIR=str(root/'allocations'/new_token))):
            self.assertEqual(H.selected_deliveries(part,self.source),{job:proof})
            with patch.dict(os.environ,{'PBS_JOBID':'another-reservation'}):
                self.assertEqual(H.verify(part,row,successor=self.source),record)
                profile_path=leaf/'WORKER_PROFILE.json'
                prior_profile=profile_path.read_bytes()
                Q.atomic_json(profile_path,dict(host_id='local',local_result_manifest=True,work_dir='/node/local'))
                try:
                    with self.assertRaisesRegex(ValueError,'original reservation'):
                        H.verify(part,row,successor=self.source)
                finally:
                    profile_path.write_bytes(prior_profile)
            successor=self.executor(local_result_manifest=True,independent_local_search=True,
                                    execution_hosts=['local'])
        # Test the normal receipt handler with the verified successor selection.
        successor._pending_q3_deliveries={job:proof}
        successor._controller_rollover_part=part
        try:
            Q.atomic_json(part/'distributed/LOCAL_WORKER.json',dict(
                host_id='local',work_dir=str(part/'worker'),local_result_manifest=True))
            payload=dict(host_id='local',job_id=job,attempt_id=attempt,request_sha256=row['request_sha256'],
                         local_files=W.local_result_manifest(leaf))
            for wrong in (dict(payload,attempt_id='foreign'),dict(payload,request_sha256='wrong')):
                with self.assertRaises(ValueError):
                    successor.rpc('/v1/complete',wrong)
            # A marker disappearing after the inventory must not silently
            # turn a selected completion into an ordinary unrestricted one.
            marker=leaf/H.MARKER
            marker.rename(leaf/'held-marker')
            try:
                with self.assertRaises((OSError,ValueError)):
                    successor.rpc('/v1/complete',payload)
            finally:
                (leaf/'held-marker').rename(marker)
            invalid=dict(payload,local_files=dict(payload['local_files']))
            invalid['local_files']['OUTCOME.json']=dict(invalid['local_files']['OUTCOME.json'],sha256='0'*64)
            with self.assertRaises(ValueError):
                successor.rpc('/v1/complete',invalid)
            destination=task.job/'OUTCOME.json'
            destination.write_text('conflicting publication')
            try:
                with self.assertRaises(ValueError):
                    successor.rpc('/v1/complete',payload)
                self.assertEqual(successor.store.row(job)['state'],'RUNNING')
            finally:
                destination.unlink()
            # The restarted local worker's existing receipt service, not
            # a manual recovery command, brings the completed attempt in.
            worker = W.Worker.__new__(W.Worker)
            worker.profile = dict(host_id='local',work_dir=str(part/'worker'),local_result_manifest=True)
            worker.host_id = 'local'
            worker.transport = successor.rpc
            worker.records = {leaf:assignment}
            worker.processes = {}
            worker.reported = {}
            worker._upload_artifacts = lambda *_: None
            with patch.dict(os.environ, {'PBS_JOBID':'new-reservation'}):
                worker._service_attempt(leaf,assignment)
            self.assertEqual(json.loads((leaf/'WORKER_STATE.json').read_bytes())['state'],'TRANSFERRED')
            self.assertEqual(successor.rpc('/v1/complete',payload),dict(ok=True,duplicate=True))
            self.assertEqual(successor.store.row(job)['completion_sha256'],record['completion_sha256'])
            self.assertEqual(successor.for_method('PR_PAULI').answer(
                self.proposal('finished-at-release'))['status'],O.PASS)
            events=[event['event'] for event in successor.store.events() if event['job_id']==job]
            self.assertEqual(events.count('ACCEPT'),1)
            self.assertEqual(events.count('ADOPT'),1)
        finally:
            Q.atomic_json(part/'STOP_REQUESTED.json',dict(reason='PBS_BLOCK_HANDOFF',
                            controller_rollover=dict(protocol=1)))

    def test_pending_compile_received_after_retarget_preserves_original_attempt(self):
        self._check_pending_preparation('compile')

    def test_pending_signal_received_after_retarget_preserves_original_attempt(self):
        self._check_pending_preparation('signal')

    def test_pending_audit_received_after_retarget_preserves_original_attempt(self):
        self._check_pending_preparation('audit')

    def test_pending_audit_without_q3_manifest_checks_receipts_and_adopts_once(self):
        self._check_pending_preparation('audit', legacy=True)

    def _check_pending_preparation(self, stage, *, legacy=False):
        import hashlib
        from trottertracks.rpe_completion_acceptance import MissingPreparationArtifacts
        from trottertracks import rpe_pbs_pending_q3 as H, rpe_q3_worker as W
        from trottertracks.rpe_preparation_queue import normalize_preparation_request

        root = Path(self.tmp.name)/'run'
        self.run = part = root/'independent-search/parts'/('p'*20)
        ex = self.executor(local_result_manifest=not legacy)
        prep = normalize_preparation_request(dict(route={'kind':'preparation'},method='ARTIFICIAL',
            preparation=dict(stage=stage, provider='ARTIFICIAL', artificial=True, source=ex.source_manifest)))
        job = ex.submit_preparation(prep, budget=1, approved=True)
        work, = ex.rpc('/v1/poll', dict(host_id='local', slots=1, source_sha=self.source))['assignments']
        attempt = work['attempt_id']
        ex.rpc('/v1/state',dict(host_id='local',job_id=job,attempt_id=attempt,state='RUNNING',detail={}))
        row = ex.store.row(job)
        leaf = part/'worker'/job/attempt
        old = root/'allocations'/('a'*32)
        new = root/'allocations'/('b'*32)
        for directory in (leaf, old, root/'recovery/fixture'):
            directory.mkdir(parents=True)
        original = dict(worker_source='c'*40,worker_root=str(ROOT),handoff_completed_q3=True,
                        handoff_completed_preparations=True)
        update = dict(original,worker_source=self.source)
        release = dict(allocation=str(old),token=old.name,pbs_job_id='test',clock_id='test-clock',
                       source='d'*40,successor=original['worker_source'],preparations=True)
        source = work['request']['preparation']['source']
        blob = b'artificial audit receipt'
        sha = hashlib.sha256(blob).hexdigest()
        artifacts = {'fixture.json':sha} if legacy else {}
        outcome = dict(request_id=job,request_sha256=row['request_sha256'],stage=stage,
                       source_manifest=source,status='PREPARATION_COMPLETE',artifacts=artifacts,
                       execution_profile_sha256=work.get('host_execution_profile_sha256'))
        Q.atomic_json(leaf/'ASSIGNMENT.json',work)
        profile = dict(host_id='local')
        if not legacy:
            profile['local_result_manifest'] = True
        Q.atomic_json(leaf/'WORKER_PROFILE.json',profile)
        Q.atomic_json(leaf/'WORKER_STATE.json',dict(state='COMPLETED_PENDING_TRANSFER'))
        Q.atomic_json(leaf/'PROCESS_RETURN.json',dict(returncode=0,signal=None))
        Q.atomic_json(leaf/'PREPARATION_RECEIPT.json',dict(returncode=0,signal=None,source=source))
        Q.atomic_json(leaf/'ARTIFACT_MANIFEST.json',artifacts)
        Q.atomic_json(leaf/'OUTCOME.json',outcome)
        Q.atomic_json(leaf/'PBS_ATTEMPT_OWNER.json',dict(
            {k:work[k] for k in H.A.IDENTITY}, allocation_dir=str(old),token=old.name,clock_id='test-clock',
            pbs_job_id='test'))
        Q.atomic_json(old/'CONTROL.json',dict(stop=True,transport_release_update=original,
                                             transport_release_targets=[update]))
        Q.atomic_json(old/'SESSION_START.json',dict(job_id='test'))
        Q.atomic_json(old/'SESSION_END.json',dict(reason='WORKER_EXIT',returncode=0))
        Q.atomic_json(old/'STATE.json',dict(source_sha=release['source'],clock_id='test-clock',job_id='test',
                                          state='EXITED',exit_reason='CONTROLLER_STOP_DRAIN'))
        with patch.object(W,'supervisor_session_ended',return_value=True):
            self.assertFalse(H.completed_local(leaf,work))
            self.assertTrue(H.terminal_outcome(leaf,work,dict(returncode=0,signal=None),outcome,preparations=True))
            if legacy:
                for name, bad in (
                        ('PROCESS_RETURN.json',dict(returncode=1)),
                        ('PROCESS_RETURN.json',dict(returncode=0,signal=9)),
                        ('PREPARATION_RECEIPT.json',None),
                        ('PREPARATION_RECEIPT.json',dict(source={},returncode=0)),
                        ('OUTCOME.json',dict(outcome,status='PREPARATION_FAILED')),
                        ('OUTCOME.json',dict(outcome,request_sha256='wrong')),
                        ('OUTCOME.json',dict(outcome,source_manifest={})),
                        ('OUTCOME.json',dict(outcome,artifacts={'fixture.json':'bad'})),
                        ('ARTIFACT_MANIFEST.json',{'fixture.json':'0'*64}),
                        ('ARTIFACT_MANIFEST.json',None),
                        ('PBS_ATTEMPT_OWNER.json',dict(H.read(leaf/H.A.OWNER),attempt_id='other'))):
                    original_file = H.read(leaf/name)
                    if bad is None:
                        (leaf/name).unlink()
                    else:
                        Q.atomic_json(leaf/name,bad)
                    with self.assertRaises(ValueError):
                        H.publish(leaf,work,release)
                    self.assertFalse((leaf/H.MARKER).exists())
                    Q.atomic_json(leaf/name,original_file)
            record=H.publish(leaf,work,release)
        if legacy:
            Q.atomic_json(leaf/'OUTCOME.json',dict(outcome,source_manifest={}))
            with self.assertRaisesRegex(ValueError,'Pending handoff outcome differs'):
                H.verify(part,row,successor=self.source)
            Q.atomic_json(leaf/'OUTCOME.json',outcome)
        proof = {k:record[k] for k in ('token','job_id','attempt_id','request_sha256','completion_sha256')}
        Q.atomic_json(root/'recovery/fixture/SESSIONS.json',dict(previous={'host':old.name},selected={'host':new.name},
                      release_update=update,pending_q3_deliveries={part.name:[proof]}))
        payload = dict(host_id='local',job_id=job,attempt_id=attempt,request_sha256=row['request_sha256'],
                       files=W.result_bundle(leaf))
        with patch.dict(os.environ,dict(PBS_JOBID='test',RPE_PBS_Q3_ALLOCATION_DIR=str(new))):
            ex._pending_q3_deliveries = H.selected_deliveries(part,self.source)
            with self.assertRaisesRegex(ValueError,'another successor'):
                H.verify(part,row,successor=original['worker_source'])
            invalid = dict(payload,files=dict(payload['files'], **{'OUTCOME.json':base64.b64encode(b'{}').decode()}))
            with self.assertRaisesRegex(ValueError,'completion hash'):
                ex.rpc('/v1/complete',invalid)
            if legacy:
                with self.assertRaises(MissingPreparationArtifacts):
                    ex.rpc('/v1/complete',payload)
                self.assertNotEqual(ex.store.row(job)['state'],'ACCEPTED')
                ex.artifact_cache.put({sha:base64.b64encode(blob).decode()})
            self.assertTrue(ex.rpc('/v1/complete',payload)['ok'])
            self.assertEqual(ex.rpc('/v1/complete',payload),dict(ok=True,duplicate=True))
        self.assertTrue(ex.store.adopt(job))
        self.assertFalse(ex.store.adopt(job))
        events = [item['event'] for item in ex.store.events() if item['job_id']==job]
        self.assertEqual((events.count('ASSIGN'),events.count('ACCEPT'),events.count('ADOPT')),(1,1,1))
        self.assertEqual(ex.store.row(job)['completion_sha256'],record['completion_sha256'])

    def test_local_manifest_completion_shares_inode_and_keeps_legacy_digest(self):
        from trottertracks.rpe_q3_worker import local_result_manifest
        executor=self.executor(local_result_manifest=True)
        task=self.enqueue(executor,'local-manifest')
        assignment,=executor.rpc('/v1/poll',dict(host_id='local',slots=1,source_sha=self.source))['assignments']
        spool=Path(self.tmp.name)/'spool';directory=spool/assignment['job_id']/assignment['attempt_id']
        directory.mkdir(parents=True)
        Q.atomic_json(self.run/'distributed/LOCAL_WORKER.json',dict(host_id='local',work_dir=str(spool),local_result_manifest=True))
        Q.atomic_json(directory/'ASSIGNMENT.json',assignment)
        Q.atomic_json(directory/'WORKER_STATE.json',dict(state='COMPLETED_PENDING_TRANSFER'))
        legacy=self.completion(assignment)
        for name,value in legacy['files'].items():
            (directory/name).write_bytes(base64.b64decode(value))
        # A long and odd-sized file exercises streaming base64 boundary parity.
        extra=b'0123456789'*100000+b'abcde'
        (directory/'proof.json').write_bytes(extra)
        legacy['files']['proof.json']=base64.b64encode(extra).decode()
        payload=dict(host_id='local',job_id=assignment['job_id'],attempt_id=assignment['attempt_id'],
                     request_sha256=assignment['request_sha256'],local_files=local_result_manifest(directory))
        transfer=self.run/'distributed/transfers'/assignment['job_id']/assignment['attempt_id']
        transfer.mkdir(parents=True)
        (transfer/'proof.json.local-transfer').write_bytes(b'interrupted unpublished copy')
        self.assertEqual(executor.rpc('/v1/complete',payload),dict(ok=True,duplicate=False))
        events = map(json.loads, (self.run/'PROGRESS.jsonl').read_text().splitlines())
        completion, = [event for event in events if event.get('event') == 'TRANSFER_COMPLETE']
        timings = completion['ledger_breakdown']
        self.assertEqual(completion['lock_wait_seconds'], timings['controller_lock_wait'])
        self.assertEqual(set(timings), {'controller_lock_wait', 'controller_lock_held', 'sqlite_connection',
                                        'sqlite_begin', 'sqlite_transaction', 'sqlite_commit'})
        self.assertLessEqual(sum(timings.values()), completion['ledger_seconds'])
        self.assertFalse((transfer/'proof.json.local-transfer').exists())
        self.assertEqual(executor.rpc('/v1/complete',payload),dict(ok=True,duplicate=True))
        row=executor.store.row(task.job.name)
        self.assertEqual(row['completion_sha256'],Q.digest(legacy['files']))
        transfer=self.run/'distributed/transfers'/assignment['job_id']/assignment['attempt_id']
        self.assertTrue((directory/'proof.json').samefile(transfer/'proof.json'))
        self.assertTrue((transfer/'proof.json').samefile(task.job/'proof.json'))
        altered=deepcopy(payload);altered['local_files']['proof.json']['sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'content differs'):
            executor.rpc('/v1/complete',altered)

    def test_hchain_start_fence_allows_replay_but_not_new_claims_until_ranked(self):
        executor = self.executor(hchain_initialize_priority=True)
        first = self.enqueue(executor, 'before-ranking')
        second = self.enqueue(executor, 'second-before-ranking')
        self.assertEqual(self.poll(executor, slots=2)['assignments'], [])
        self.assertEqual(executor.store.row(first.job.name)['state'], 'QUEUED')
        executor.set_hchain_preparation_priority({})
        owned, = self.poll(executor, slots=1)['assignments']
        executor.hchain_priority_pending = True  # restored owner's replay during next Resume
        replay = self.poll(executor, slots=2)['assignments']
        self.assertEqual(len(replay), 1)
        self.assertEqual(replay[0]['attempt_id'], owned['attempt_id'])
        self.assertEqual(executor.store.row(second.job.name)['state'], 'QUEUED')
        self.assertFalse(executor.rpc('/v1/complete', self.completion(owned))['duplicate'])
        executor.set_hchain_preparation_priority({})
        next_assignment, = self.poll(executor, slots=1)['assignments']
        self.assertEqual(next_assignment['job_id'], second.job.name)
        executor.rpc('/v1/complete', self.completion(next_assignment))

    def test_q3_resend_allows_only_appended_upload_timings(self):
        executor = self.executor()
        task = self.enqueue(executor, 'q3-resend')
        assignment, = self.poll(executor)['assignments']
        payload = self.completion(assignment)
        name = 'TRANSPORT_TIMING.jsonl'
        original = b'{"event":"RESULT_BUNDLE_READY"}\n'
        encode = lambda raw: base64.b64encode(raw).decode('ascii')
        payload['files'][name] = encode(original)
        self.assertFalse(executor.rpc('/v1/complete', payload)['duplicate'])
        accepted = executor.store.row(task.job.name)
        retry = dict(payload, files=dict(payload['files'], **{name: encode(original + b'{"event":"WORKER_TRANSFER_START"}\n')}))
        self.assertTrue(executor.rpc('/v1/complete', retry)['duplicate'])
        for change in ({'OUTCOME.json': encode(b'{}')}, {name: encode(b'{"event":"WORKER_TRANSFER_START"}\n')},
                       {name: encode(original + b'{"event":"ADAPTER_PROCESS_END"}\n')}):
            with self.assertRaisesRegex(ValueError, 'Duplicate completion changed artifacts'):
                executor.rpc('/v1/complete', dict(retry, files={**retry['files'], **change}))
        self.assertEqual(executor.store.row(task.job.name), accepted)
        self.assertEqual([row['event'] for row in executor.store.events()].count('ACCEPT'), 1)
        saved = self.run/'distributed'/'transfers'/task.job.name/assignment['attempt_id']/name
        self.assertEqual(saved.read_bytes(), original)

    def test_worker_contact_check_reads_queue_owners_off_the_shared_lock(self):
        executor = self.executor()
        task = self.enqueue(executor, 'contact-check')
        self.poll(executor)
        owned_rows = executor.store.owned_rows
        locked = []
        caller = threading.get_ident()
        def observed_owned_rows():
            if threading.get_ident() == caller:  # not the background monitor's own check
                locked.append(executor.state.cv._is_owned())
            return owned_rows()
        with patch.object(executor.store, 'owned_rows', side_effect=observed_owned_rows):
            executor._check_worker_contact()
            # Recent contact: one advisory read, none under the shared lock.
            self.assertEqual(locked, [False])
            self.assertEqual(executor.state.tasks[task.job].status, 'RUNNING')
            with patch('trottertracks.rpe_optimizer_concurrent.time.time', return_value=time.time()+600):
                executor._check_worker_contact()
        # A suspected loss is confirmed by a locked read before it is applied.
        self.assertEqual(locked, [False, False, True])
        held = executor.for_method('PR_PAULI').answer(self.proposal('contact-check'))
        self.assertEqual(held['reason'], 'WORKER_CONTACT_LOST')

    def test_resumed_controller_counts_contact_grace_from_its_endpoint_opening(self):
        first = self.executor()
        self.enqueue(first, 'running-across-restart')
        assignment, = self.poll(first)['assignments']
        self.close_one(first)
        job = self.run/'jobs'/'PR_PAULI'/assignment['job_id']
        real_time, real_serve = time.time, Q.serve
        shift = [0.]

        def serve_after_slow_restore(*args, **kwargs):
            # Restoring the saved results outlasts the grace before workers
            # can reach the new endpoint, as in a mature H2 rollover.
            shift[0] += 200
            return real_serve(*args, **kwargs)

        with (patch('trottertracks.rpe_optimizer_concurrent.time.time', side_effect=lambda: real_time()+shift[0]),
              patch.object(Q, 'serve', side_effect=serve_after_slow_restore)):
            successor = self.executor()
            self.assertEqual(successor.state.tasks[job].status, 'RUNNING')
            shift[0] += 60  # within the grace of the opening, beyond it since startup began
            successor._check_worker_contact()
            self.assertEqual(successor.state.tasks[job].status, 'RUNNING')
            shift[0] += 60
            successor._check_worker_contact()
        held = successor.for_method('PR_PAULI').answer(self.proposal('running-across-restart'))
        self.assertEqual(held['reason'], 'WORKER_CONTACT_LOST')
        self.assertEqual(successor.store.row(job.name)['attempt_id'], assignment['attempt_id'])
        self.assertGreaterEqual(successor._worker_contact_epoch - successor.state.allocation_epoch, 200)

    def test_contact_check_waits_until_worker_services_are_ready(self):
        executor = self.executor()
        task = self.enqueue(executor, 'not-yet-served')
        self.poll(executor)
        executor._worker_services_ready = False
        with patch('trottertracks.rpe_optimizer_concurrent.time.time', return_value=time.time()+600):
            executor._check_worker_contact()
        self.assertEqual(executor.state.tasks[task.job].status, 'RUNNING')
        executor._worker_services_ready = True
        with patch('trottertracks.rpe_optimizer_concurrent.time.time', return_value=time.time()+600):
            executor._check_worker_contact()
        self.assertEqual(executor.for_method('PR_PAULI').answer(self.proposal('not-yet-served'))['reason'],
                         'WORKER_CONTACT_LOST')

    def test_lost_worker_contact_yields_only_owned_attempt_and_recovers_after_restart(self):
        executor = self.executor()
        first = self.enqueue(executor, 'first')
        second = self.enqueue(executor, 'independent')
        assignment, = self.poll(executor)['assignments']
        self.assertEqual(assignment['job_id'], first.job.name)
        old_attempt = executor.store.row(first.job.name)['attempt_id']
        with patch('trottertracks.rpe_optimizer_concurrent.time.time', return_value=time.time()+600):
            executor._check_worker_contact()
        held = executor.for_method('PR_PAULI').answer(self.proposal('first'))
        self.assertTrue(O.is_local_unknown(held))
        self.assertEqual(held['reason'], 'WORKER_CONTACT_LOST')
        self.assertEqual(executor.store.row(first.job.name)['state'], 'ASSIGNED')
        other, = executor.rpc('/v1/poll', dict(host_id='server2', slots=1, source_sha=self.source))['assignments']
        self.assertEqual(other['job_id'], second.job.name)
        executor.rpc('/v1/complete', dict(self.completion(other), host_id='server2'))
        self.assertEqual(executor.for_method('PR_PAULI').answer(self.proposal('independent'))['status'], O.PASS)
        executor.finish()
        resumed = self.executor()
        replay, = self.poll(resumed)['assignments']
        self.assertEqual(replay['attempt_id'], old_attempt)
        self.assertEqual(resumed.store.counts('PR_PAULI', started_only=True), 2)
        resumed.rpc('/v1/complete', self.completion(replay))
        self.assertEqual(resumed.for_method('PR_PAULI').answer(self.proposal('first'))['status'], O.PASS)
        self.assertTrue(resumed.rpc('/v1/complete', self.completion(replay))['duplicate'])
        self.assertEqual(sum(e['event'] == 'ADOPT' for e in resumed.store.events()), 2)

    def test_native_replay_reads_the_ledger_only_for_unreceived_owners(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        ex.distributed['local_worker'] = {'prefetch_before_poll': True, 'slots': 2}
        task = self.enqueue(ex, 'native-missing-receipt')
        offer = dict(host_id='local', source_sha=self.source, slots=1, capacity=2,
                     native_readiness_checked_at={})
        first, = ex.rpc('/v1/poll', offer)['assignments']
        owners = ex.store.owned_rows()
        with patch.object(ex.store, '_connection',
                          side_effect=AssertionError('already received owner must not be read')):
            receipt = [[first[key] for key in ('job_id', 'attempt_id', 'request_sha256')]]
            assert ex._replay_assignments('local', {}, receipt, 1, owners) == []
            assert ex._replay_assignments('local', {}, [], 0, owners) == []
        replay, = ex._replay_assignments('local', {}, [], 1, owners)
        assert replay['attempt_id'] == first['attempt_id']
        assert replay['job_id'] == task.job.name
        assert sum(row['event'] == 'ASSIGN' for row in ex.store.events()) == 1

    def test_native_durable_owner_does_not_consume_next_delivery_window(self):
        executor=self.executor(capacity=2)
        first=self.enqueue(executor,'first')
        owned,=self.poll(executor,slots=1)['assignments']
        second=self.enqueue(executor,'second')
        result=executor.rpc('/v1/poll',dict(host_id='server1',slots=1,capacity=2,
            cached_prefixes=[],source_sha=self.source,durable_assignments=[[owned['job_id'],owned['attempt_id'],owned['request_sha256']]]))
        self.assertEqual([a['job_id'] for a in result['assignments']],[second.job.name])
        self.assertEqual(executor.store.row(first.job.name)['attempt_id'],owned['attempt_id'])

    def test_lost_poll_response_replays_same_attempt_without_overfilling(self):
        from http.client import IncompleteRead
        from io import BytesIO
        from trottertracks.rpe_q3_timing import RPCRetryBackoff
        from trottertracks.rpe_q3_worker import Worker

        executor = self.executor(capacity=2)
        first_task = self.enqueue(executor, 'first')
        second_task = self.enqueue(executor, 'second')
        worker = object.__new__(Worker)
        worker.controller, worker.host_id, worker.profile = 'http://localhost', 'server1', {}
        worker._http_slots = threading.BoundedSemaphore(1)
        now = [0.]
        worker._rpc_backoff = RPCRetryBackoff(clock=lambda: now[0])
        replies = []

        class Truncated(BytesIO):
            def read(self):
                raise IncompleteRead(super().read(32), len(self.getvalue())-32)

        def send(request, timeout):
            reply = executor.rpc('/v1/poll', json.loads(request.data))
            replies.append(reply['assignments'])
            return (Truncated if len(replies) == 1 else BytesIO)(json.dumps(reply, default=str).encode())

        payload = dict(host_id='server1', slots=1, cached_prefixes=[], source_sha=self.source)
        with patch('urllib.request.urlopen', side_effect=send):
            with self.assertRaises(OSError) as failure:
                worker._http('/v1/poll', payload)
            self.assertIsInstance(failure.exception.__cause__, IncompleteRead)
            self.assertTrue(worker._rpc_backoff.waiting('/v1/poll'))
            now[0] += 1
            replayed = worker._http('/v1/poll', payload)['assignments']
        lost = replies[0]
        self.assertEqual(replayed, lost)
        self.assertEqual(len(replayed), 1)
        self.assertEqual(executor.store.row(second_task.job.name)['state'], 'QUEUED')
        self.assertEqual(executor.store.counts('PR_PAULI', started_only=True), 1)
        executor.rpc('/v1/complete', self.completion(lost[0]))
        self.assertTrue(first_task.event.is_set())
        next_assignment = self.poll(executor)['assignments']
        self.assertEqual(next_assignment[0]['job_id'], second_task.job.name)

    def test_independent_claim_busy_defers_without_losing_queue_or_owner(self):
        import sqlite3
        ex=self.executor(capacity=2)
        task=self.enqueue(ex,'busy-claim')
        ex.local_pbs_horizon={'deadline':1}
        error=sqlite3.OperationalError('database is locked')
        error.sqlite_errorcode=sqlite3.SQLITE_BUSY
        observed=[]
        def capture():
            observed.append(ex.state.dispatch_wait_observations['local'][1].copy()
                            if hasattr(ex.state,'dispatch_wait_observations') else {})
        with patch.object(ex,'_fits_host_walltime',return_value=True):
            for operation in ('allocation_owner_inputs', 'claim'):
                with (self.subTest(operation=operation), patch.object(ex.store,operation,side_effect=error),
                      patch.object(ex,'_timing_queue',side_effect=capture)):
                    reply=ex.rpc('/v1/poll',dict(host_id='local',source_sha=self.source,slots=1,capacity=2))
                    self.assertEqual(observed[-1],{task.job.name:'SQLITE_QUEUE_BUSY_WAIT'})
                    self.assertEqual(reply['assignments'],[])
                    self.assertEqual(ex.store.row(task.job.name)['state'],'QUEUED')
                    self.assertEqual(task.status,'QUEUED')
                    self.assertEqual(ex.state.dispatch_wait_observations['local'][1][task.job.name],
                                     'SQLITE_QUEUE_BUSY_WAIT')
            assignment,=ex.rpc('/v1/poll',dict(host_id='local',source_sha=self.source,slots=1,capacity=2))['assignments']
        self.assertEqual(assignment['job_id'], task.job.name)

    def test_independent_claim_reads_owner_inputs_outside_lock_and_defers_on_new_owner(self):
        ex = self.executor(capacity=3, independent_local_search=True, execution_hosts=['local'])
        first = self.enqueue(ex, 'first')
        offer = dict(host_id='local', source_sha=self.source, slots=1, capacity=3)
        original, = ex.rpc('/v1/poll', offer)['assignments']
        self.assertEqual(original['job_id'], first.job.name)
        next_owner = self.enqueue(ex, 'appears-during-planning')
        candidate = self.enqueue(ex, 'waits-for-next-poll')
        original_inputs = ex.store.allocation_owner_inputs
        arrivals = []

        def allocate_during_prefetch(owners):
            self.assertFalse(ex.state.cv._is_owned())
            inputs = original_inputs(owners)
            arrivals.extend(ex.store.claim('local', 1, allowed_jobs=[next_owner.job.name]))
            return inputs

        with patch.object(ex.store, 'allocation_owner_inputs', side_effect=allocate_during_prefetch):
            reply = ex.rpc('/v1/poll', dict(offer, durable_assignments=[
                [original[key] for key in ('job_id','attempt_id','request_sha256')]]))
        self.assertEqual(reply['assignments'], [])
        arrived, = arrivals
        self.assertEqual(ex.store.row(next_owner.job.name)['attempt_id'], arrived['attempt_id'])
        self.assertEqual(ex.store.row(first.job.name)['attempt_id'], original['attempt_id'])
        self.assertEqual(ex.store.row(candidate.job.name)['state'], 'QUEUED')
        self.assertEqual(ex.state.dispatch_wait_observations['local'][1][candidate.job.name],
                         'OWNERSHIP_SNAPSHOT_CHANGED')
        durable = [[owner[key] for key in ('job_id','attempt_id','request_sha256')]
                   for owner in (original, arrived)]
        assigned, = ex.rpc('/v1/poll', dict(offer, slots=3, durable_assignments=durable))['assignments']
        self.assertEqual(assigned['job_id'], candidate.job.name)

    def test_independent_claim_checks_for_stop_after_resource_planning(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'])
        task = self.enqueue(ex, 'stop-before-commit')
        marker = self.run/'STOP_REQUESTED.json'

        def request_stop(host, row):
            marker.write_text(json.dumps({'reason':'USER_REQUESTED_STOP'}))
            return {}

        with patch.object(ex, '_preparation_forecast', side_effect=request_stop):
            reply = ex.rpc('/v1/poll', dict(host_id='local', source_sha=self.source, slots=1, capacity=2))
        self.assertTrue(marker.is_file())
        self.assertEqual(reply['assignments'], [])
        self.assertIsNone(ex.store.row(task.job.name)['attempt_id'])
        self.assertFalse(any(e['event']=='ASSIGN' for e in ex.store.events()))

    def test_deferred_readiness_progress_writes_once_after_releasing_queue_lock(self):
        ex=self.executor()
        batches=[]
        def write(records):
            self.assertFalse(ex.state.cv._is_owned())
            batches.append(records)
        with patch.object(ex,'_write_progress_records',side_effect=write):
            with ex._defer_progress(), ex.state.cv:
                ex.log(event='PREPARATION_HOST_READINESS',job='fixture',status='PASS')
                ex.for_method('PREPARATION:compile').log(event='ENQUEUE',job='fixture')
                self.assertEqual(batches,[])
        self.assertEqual(len(batches),1)
        self.assertEqual([r['event'] for r in batches[0]],['PREPARATION_HOST_READINESS','ENQUEUE'])

    def test_dispatch_wait_observation_distinguishes_class_blocker_and_ignores_old_poll(self):
        ex=self.executor(capacity=2)
        task=self.enqueue(ex,'class-blocked')
        with patch.object(ex,'_fits_host_task_class',return_value=False),patch.object(ex,'_timing_queue'):
            ex.rpc('/v1/poll',dict(host_id='local',source_sha=self.source,slots=1,capacity=2))
        observed, reasons=ex.state.dispatch_wait_observations['local']
        self.assertEqual(reasons[task.job.name],'RESOURCE_CLASS_OR_FORECAST_WAIT')
        ex._report_queue_snapshot()
        self.assertEqual(ex.state.last_queue_reasons[task.job.name],'RESOURCE_CLASS_OR_FORECAST_WAIT')
        ex.hosts['local']['poll_started']=observed+1
        ex._report_queue_snapshot()
        self.assertNotEqual(ex.state.last_queue_reasons[task.job.name],'RESOURCE_CLASS_OR_FORECAST_WAIT')

    def test_queue_observation_shares_rows_and_falls_back_on_transient_read(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'],
                           live_ready_refill=True, work_conserving_search=True)
        task = self.enqueue(ex, 'observe-once')
        with patch.object(ex, '_timing_queue'):
            ex.rpc('/v1/poll', dict(host_id='local', source_sha=self.source, slots=0, capacity=0,
                                   resource_report=dict(separate_task_resources=True)))
        observed = []
        for fail in (False, True):
            ex.state.next_queue_timing = 0
            with (patch.object(ex.store, 'active_queue_view', wraps=ex.store.active_queue_view,
                               side_effect=OSError('temporary') if fail else None) as read,
                  patch.object(ex.store, 'rows_for', wraps=ex.store.rows_for) as fallback):
                ex._timing_queue()
                with ex.state.cv:
                    assert ex.state.cv.wait_for(lambda: not ex.state.queue_observation_active, timeout=5)
                read.assert_called_once()
                assert bool(fallback.call_count) == fail
                observed.append(ex.state.last_queue_status)
                assert task.job.name in ex.state.last_queue_reasons
        assert observed[0] is not observed[1]
        assert observed[0]['queued_task_reasons'] == observed[1]['queued_task_reasons']

    def test_queue_observation_explains_pbs_held_reservation_outside_runnable_tasks(self):
        ex = self.executor()
        task = self.enqueue(ex, 'pbs-held')
        ex.pbs_held_methods = frozenset({'PR_PAULI'})
        with patch('trottertracks.rpe_optimizer_concurrent.tasks_with_status', return_value=[]):
            ex._report_queue_snapshot()
        self.assertEqual(ex.state.last_queue_reasons, {task.job.name: 'PBS_METHOD_HELD'})
        row = ex.store.row(task.job.name)
        self.assertEqual(row['state'], 'QUEUED')
        self.assertIsNone(row['attempt_id'])

    def test_coordinator_first_leaves_remote_work_and_runs_local_preparation(self):
        from trottertracks.rpe_preparation_queue import normalize_preparation_request
        executor = self.executor(controller_queue_first=True,
                                 host_stage_capabilities={'local0-wsl': ['q3']})

        def poll(host, observe_only=False):
            return executor.rpc('/v1/poll', dict(host_id=host, source_sha=self.source, slots=1,
                                                capacity=1, observe_only=observe_only))['assignments']

        poll('local0-wsl', observe_only=True)
        evaluation = self.enqueue(executor, 'remote-first')
        self.enqueue(executor, 'surplus')
        prep = normalize_preparation_request(dict(route={'kind': 'preparation'}, method='ARTIFICIAL',
            preparation=dict(stage='signal', provider='ARTIFICIAL_SIGNAL', artificial=True,
                source=executor.source_manifest, identity='replenish', outputs=['products'],
                command=['@PYTHON@', '@SOURCE@/scripts/artificial_preparation_leaf.py'])))
        prep_id = executor.submit_preparation(prep, budget=1, approved=True)
        self.assertEqual([a['job_id'] for a in poll('local')], [prep_id])
        self.assertEqual([a['job_id'] for a in poll('local0-wsl')], [evaluation.job.name])

    def test_coordinator_prefetch_starts_checks_before_reserving_jobs(self):
        executor = self.executor(controller_queue_first=True, live_q3_readiness=True)
        executor.live_readiness_workers = 2
        view = executor.for_method('PR_PAULI')
        first, second = self.proposal('demand'), self.proposal('standby')
        saved = self.proposal('already-known')

        def checked(request, job, *, prefetch=False, **kwargs):
            if prefetch:
                self.assertIsNone(executor.store.row(job))
            return None

        with patch.object(view, '_eligibility_for', side_effect=checked) as check, \
                patch.object(view, 'has_job', side_effect=lambda p: p == saved):
            view.prefetch_standby(first, [saved, second])
        calls = [call for call in check.call_args_list if call.kwargs.get('prefetch')]
        self.assertEqual([call.args[1] for call in calls[:2]], [view.job_dir(p).name for p in (first, second)])
        self.assertTrue(all(not call.kwargs['blocking'] for call in calls))
        self.assertTrue(all(executor.store.row(view.job_dir(p).name) for p in (first, second)))

    def test_independent_prefetch_can_check_inputs_before_a_prior_owner_blocks_the_claim(self):
        executor = self.executor(controller_queue_first=True, live_q3_readiness=True,
                                 independent_local_search=True, execution_hosts=['local'], work_conserving_search=True)
        executor.state.budgets['PR_PAULI'] = 'UNLIMITED'
        executor.live_readiness_workers = 2
        view = executor.for_method('PR_PAULI')
        first, second = self.proposal('old-owner'), self.proposal('standby')
        old_job = self.run/'old'/'jobs'/'PR_PAULI'/view.job_dir(first).name
        actions = []

        def checked(request, job, *, prefetch=False, **kwargs):
            if prefetch:
                actions.append(('check', job))
            return None

        def prior(proposal, **kwargs):
            actions.append(('prior', view.job_dir(proposal).name))
            return old_job if proposal == first else None

        with patch.object(view, '_eligibility_for', side_effect=checked), patch.object(view, 'prior_job', side_effect=prior):
            view.prefetch_standby(first, [second])
        first_id, second_id = (view.job_dir(p).name for p in (first, second))
        self.assertEqual(actions[:3], [('check', first_id), ('check', second_id), ('prior', first_id)])
        self.assertIsNone(executor.store.row(first_id))
        self.assertIsNotNone(executor.store.row(second_id))

    def test_independent_prefetch_spends_its_probe_window_on_new_candidates(self):
        from trottertracks.rpe_plan_history_cache import HistoryInventory

        executor = self.executor(controller_queue_first=True, live_q3_readiness=True,
                                 independent_local_search=True, execution_hosts=['local'], work_conserving_search=True)
        executor.state.budgets['PR_PAULI'] = 'UNLIMITED'
        executor.live_readiness_workers = 1
        view = executor.for_method('PR_PAULI')
        historical, fresh = self.proposal('historical'), self.proposal('fresh')
        old_id, fresh_id = (view.job_dir(p).name for p in (historical, fresh))
        old = self.run/'old'
        directory = old/'jobs'/'PR_PAULI'
        view.prior_run_dirs = [old]
        view.prior_history_inventory = HistoryInventory()
        view.prior_history_inventory.directories[directory] = SimpleNamespace(names={old_id})
        warmed = []

        def check(request, job, *, prefetch=False, **kwargs):
            if prefetch:
                warmed.append(job)
            return None

        with patch.object(view, '_eligibility_for', side_effect=check), \
                patch.object(view, 'prior_job', side_effect=lambda p, **kw: directory/old_id if p == historical else None):
            view.prefetch_standby(historical, [fresh])
        self.assertEqual(warmed[0], fresh_id)
        self.assertNotIn(old_id, warmed)
        self.assertIsNone(executor.store.row(old_id))
        self.assertIsNotNone(executor.store.row(fresh_id))

    def test_coordinator_does_not_promote_q3_ahead_of_older_ready_preparation(self):
        from trottertracks.rpe_preparation_queue import normalize_preparation_request
        executor = self.executor(controller_queue_first=True, live_ready_refill=True, work_conserving_search=True)
        prep = normalize_preparation_request(dict(route={'kind': 'preparation'}, method='ARTIFICIAL',
            preparation=dict(stage='signal', provider='ARTIFICIAL_SIGNAL', artificial=True,
                source=executor.source_manifest, identity='independent', outputs=['products'],
                command=['@PYTHON@', '@SOURCE@/scripts/artificial_preparation_leaf.py'])))
        prepare_id = executor.submit_preparation(prep, budget=1, approved=True)
        evaluation = self.enqueue(executor, 'demand')
        view = executor.for_method('PR_PAULI')
        ahead = view._enqueue(dict(self.proposal('conditional'),
                                  origin=dict(kind='CHAIN_LOOKAHEAD_IF_PREVIOUS_PASSES')))
        self.assertEqual([t.job.name for t in executor._ready_queue()], [prepare_id, evaluation.job.name, ahead.job.name])

    def test_width_preparation_prioritizes_nearly_ready_candidate_without_displacing_q3(self):
        from trottertracks.rpe_preparation_queue import normalize_preparation_request

        executor = self.executor(controller_queue_first=True, live_ready_refill=True)

        def preparation(candidate, stage):
            request = normalize_preparation_request(dict(route={'kind':'preparation'}, method='ARTIFICIAL',
                preparation=dict(stage=stage, provider='ARTIFICIAL_'+stage, artificial=True,
                    source=executor.source_manifest, identity=candidate,
                    outputs=[f'workspace/run/pf_auto/candidates/{candidate}/{stage}'],
                    command=['@PYTHON@','@SOURCE@/scripts/artificial_preparation_leaf.py'])))
            return executor.submit_preparation(request, approved=True)

        slower = [preparation('long','signal'), preparation('long','compile')]
        q3 = self.enqueue(executor,'demand').job.name
        near = preparation('near','audit')
        baseline, _ = executor._ready_queue_snapshot()
        executor.state.width_preparation_progress_priority = True
        preferred, _ = executor._ready_queue_snapshot()
        baseline = [t.job.name for t in baseline]
        preferred = [t.job.name for t in preferred]
        self.assertEqual(preferred.index(q3),baseline.index(q3))
        self.assertEqual(set(preferred),set(baseline))
        self.assertEqual([job for job in preferred if job != q3],[near,*slower])

    def test_independent_pbs_prefers_short_q3_but_backfills_when_it_does_not_fit(self):
        executor = self.executor(controller_queue_first=True)
        executor.local_pbs_horizon = dict(deadline=time.monotonic() + 2400, host='pbs-0',
                                          rules=dict(task_seconds=dict(q3=1200)), minimum_task_seconds=1)
        view = executor.for_method('PR_PAULI')
        long = view._enqueue(dict(self.proposal('long'), vector=(80, 80, 80, 80),
                                  cost=Fraction(20), origin=dict(kind=S.RULE)), demand=True)
        short = view._enqueue(dict(self.proposal('short'), vector=(4, 4, 4, 4),
                                   cost=Fraction(100), origin=dict(kind=S.RULE)), demand=False)
        self.assertEqual([task.job.name for task in executor._ready_queue()], [short.job.name, long.job.name])

        # Simulate an offer too small for the shorter job's resource class.
        with patch.object(executor, '_fits_host_task_class', side_effect=lambda _, row: row['job_id'] != short.job.name):
            first, = executor.rpc('/v1/poll', dict(host_id='local', slots=1, source_sha=self.source))['assignments']
        self.assertEqual(first['job_id'], long.job.name)
        self.assertEqual(executor.store.row(short.job.name)['state'], 'QUEUED')
        receipt = [first[key] for key in ('job_id', 'attempt_id', 'request_sha256')]
        second, = executor.rpc('/v1/poll', dict(host_id='local', slots=1, source_sha=self.source,
                                               durable_assignments=[receipt]))['assignments']
        self.assertEqual(second['job_id'], short.job.name)

    def test_independent_grid_shares_slots_between_methods_before_upper_backfill(self):
        from trottertracks.rpe_preparation_queue import normalize_preparation_request

        self.routes['FULL_PF'] = self.routes['PR_PAULI']
        executor = self.executor(capacity=8, controller_queue_first=True)
        executor.local_pbs_horizon = dict(deadline=time.monotonic() + 2400, host='pbs-0',
                                          rules=dict(task_seconds=dict(q3=1200)), minimum_task_seconds=1)

        def submit(method, name, k, shots, divisor=4):
            return executor.for_method(method)._enqueue(dict(self.proposal(name),
                vector=(shots,) * 4, origin=dict(kind=S.RULE, aliases=[dict(kind='GRID', k=k, divisor=divisor)])),
                demand=True).job.name

        upper = [submit('PR_PAULI', f'upper-{i}', 2, 5) for i in range(3)]
        between = submit('PR_PAULI', 'between', 1, 4)
        light = submit('FULL_PF', 'light', 0, 34)
        blocked = submit('FULL_PF', 'waiting', 0, 35)
        farther = submit('PR_PAULI', 'farther', 4, 10)

        def prepare(identity):
            prep = normalize_preparation_request(dict(route={'kind': 'preparation'}, method='ARTIFICIAL',
                preparation=dict(stage='signal', provider='ARTIFICIAL_SIGNAL', artificial=True,
                    source=executor.source_manifest, identity=identity, outputs=['products'],
                    command=['@PYTHON@', '@SOURCE@/scripts/artificial_preparation_leaf.py'])))
            return executor.submit_preparation(prep, budget=2, approved=True)

        prepare_id = prepare('other-method')
        self.assertLess([t.job.name for t in executor._ready_queue()].index(light), 2)

        offer = dict(host_id='local', slots=8, source_sha=self.source)
        with patch.object(executor, '_fits_host_task_class',
                          side_effect=lambda _, row: row['job_id'] != blocked):
            first = executor.rpc('/v1/poll', offer)['assignments']
        ids = [a['job_id'] for a in first]
        self.assertEqual(set(ids[:2]), {light, prepare_id})
        self.assertEqual(ids[2:], [*upper, between, farther])
        self.assertEqual(executor.store.row(blocked)['state'], 'QUEUED')
        receipts = [[a[k] for k in ('job_id', 'attempt_id', 'request_sha256')] for a in first]
        second = executor.rpc('/v1/poll', dict(offer, durable_assignments=receipts))['assignments']
        self.assertEqual([a['job_id'] for a in second], [blocked])
        receipts += [[a[k] for k in ('job_id', 'attempt_id', 'request_sha256')] for a in second]
        self.assertEqual(executor.rpc('/v1/poll', dict(offer, durable_assignments=receipts))['assignments'], [])
        self.assertEqual(executor.store.row(between)['state'], 'ASSIGNED')
        self.assertEqual(executor.store.row(farther)['state'], 'ASSIGNED')
        # The low, next-stride and surplus bands used only eight actual
        # slots. No additional candidate, attempt or standby was created.
        self.assertEqual(len(receipts), 8)
        self.assertEqual(sum(e['event']=='ASSIGN' for e in executor.store.events()), 8)

    def test_independent_grid_stride_uses_the_divisor_of_pending_lower_check(self):
        executor = self.executor(capacity=5, controller_queue_first=True)
        executor.local_pbs_horizon = dict(deadline=time.monotonic() + 2400, host='pbs-0',
                                          rules=dict(task_seconds=dict(q3=1200)), minimum_task_seconds=1)
        view = executor.for_method('PR_PAULI')

        def submit(name, *ks):
            proposal = dict(self.proposal(name),
                origin=dict(kind=S.RULE, aliases=[dict(kind='GRID', k=k, divisor=8) for k in ks]))
            return view._enqueue(proposal, demand=True).job.name

        near = [submit('near', 0), submit('rounded-alias', -1, 0)]
        between = submit('between', -1)
        farther = submit('farther', 1)
        executor.live_readiness_grid_coordinates[('checking', 'fixture')] = (Fraction(-2, 8), 8)
        offer = dict(host_id='local', slots=5, source_sha=self.source)
        first = executor.rpc('/v1/poll', offer)['assignments']
        self.assertEqual({a['job_id'] for a in first[:2]}, set(near))
        self.assertEqual([a['job_id'] for a in first[2:]], [between, farther])
        self.assertEqual(executor.store.row(between)['state'], 'ASSIGNED')
        self.assertEqual(executor.store.row(farther)['state'], 'ASSIGNED')

    def test_independent_grid_surplus_remains_resource_demand(self):
        executor = self.executor(capacity=8, controller_queue_first=True)
        executor.local_pbs_horizon = dict(deadline=time.monotonic() + 2400, host='pbs-0',
                                          rules=dict(task_seconds=dict(q3=1200)), minimum_task_seconds=1)
        executor.distributed['local_worker'] = dict(host_id='local', slot_policy={'separate_task_resources': True})
        view = executor.for_method('PR_PAULI')
        for i in range(6):
            view._enqueue(dict(self.proposal('upper-' + str(i)),
                origin=dict(kind=S.RULE, aliases=[dict(kind='GRID', k=i+4, divisor=8)])), demand=True)
        # A lower, still-checking candidate used to suppress every one of
        # these independently executable jobs from the worker's demand.
        executor.live_readiness_grid_coordinates[('checking', 'fixture')] = (Fraction(-12, 8), 8)
        with patch.object(executor, '_task_resource_class', return_value='synthetic-q3'):
            feedback = executor._capacity_feedback('local')
        self.assertEqual(feedback['capacity_ready_jobs'], 6)
        self.assertEqual(feedback['ready_task_class_order'], ['synthetic-q3']*6)

    def test_preparation_binding_mismatch_does_not_block_reconciliation_or_q3(self):
        executor = self.executor()
        prep = dict(route=dict(kind='preparation'), method='ARTIFICIAL',
                    preparation=dict(stage='compile', provider='ARTIFICIAL_COMPILE', artificial=True,
                    source=executor.source_manifest, identity='compile', outputs=['products'],
                    command=['@PYTHON@', '@SOURCE@/scripts/artificial_preparation_leaf.py']))
        job_id = executor.submit_preparation(prep, budget=1, approved=True)
        assignment, = self.poll(executor)['assignments']
        self.assertEqual(assignment['job_id'], job_id)
        payload = dict(host_id='server1', job_id=job_id, attempt_id=assignment['attempt_id'],
                       request_sha256=assignment['request_sha256'])
        outcome = dict(request_id=job_id, request_sha256=assignment['request_sha256'], stage='audit',
                       source_manifest=executor.source_manifest, status='PREPARATION_COMPLETE', artifacts={})
        files = {'OUTCOME.json': outcome, 'PROCESS_RETURN.json': dict(returncode=0, signal=None)}
        payload['files'] = {name:base64.b64encode(json.dumps(value).encode()).decode()
                            for name,value in files.items()}
        with self.assertRaisesRegex(ValueError, 'stage/SOURCE differs'):
            executor.rpc('/v1/complete', payload)
        result = executor.preparation_result(job_id, wait=True, adopt=False)
        self.assertEqual(result['reason'], 'WORKER_RESULT_MISMATCH')
        self.assertIsNone(executor.store.row(job_id)['adopted_epoch'])
        self.assertEqual(executor.store.row(job_id)['attempt_id'], assignment['attempt_id'])
        other = self.enqueue(executor, 'independent')
        assigned, = executor.rpc('/v1/poll', dict(host_id='other', slots=1, source_sha=self.source))['assignments']
        self.assertEqual(assigned['job_id'], other.job.name)

    def test_shared_spool_outside_run_notification_creates_no_owner(self):
        from trottertracks.rpe_pbs_worker import AllocationWorker

        executor = self.executor()
        old = dict(host_id='server1', job_id='prep-older-run', attempt_id='saved-attempt',
                   state='UNKNOWN')
        self.assertEqual(executor.rpc('/v1/state', old),
                         dict(ok=True, disposition='STATE_OUTSIDE_CURRENT_RUN'))
        self.assertIsNone(executor.store.row(old['job_id']))
        with self.assertRaisesRegex(ValueError, 'Different execution host/attempt'):
            executor.rpc('/v1/complete', old)
        queued = self.enqueue(executor, 'current-request')
        assignment, = self.poll(executor)['assignments']
        same_job = dict(old, job_id=queued.job.name)
        for stale in (same_job, dict(same_job, host_id='other', attempt_id=assignment['attempt_id'])):
            self.assertEqual(executor.rpc('/v1/state', stale),
                             dict(ok=True, disposition='STATE_OUTSIDE_CURRENT_RUN'))
            with self.assertRaisesRegex(ValueError, 'Different execution host/attempt'):
                executor.rpc('/v1/complete', stale)
        self.assertEqual(executor.store.row(queued.job.name)['attempt_id'], assignment['attempt_id'])
        self.assertEqual(executor.store.row(queued.job.name)['state'], 'ASSIGNED')

        worker = AllocationWorker.__new__(AllocationWorker)
        worker.host_id, worker.reported = same_job['host_id'], {}
        attempt = self.run/'synthetic-old-attempt'
        with patch.object(worker, '_reconcile', return_value=dict(state='UNKNOWN', detail={})), \
                patch.object(worker, 'transport', side_effect=executor.rpc, create=True) as transport:
            worker._service_attempt(attempt, same_job)
            worker._service_attempt(attempt, same_job)
            transport.assert_called_once()
        self.assertEqual(executor.rpc('/v1/state', dict(same_job, attempt_id=assignment['attempt_id'],
                                                        state='RUNNING')), dict(ok=True))
        independent = self.enqueue(executor, 'independent-after-old-state')
        next_assignment, = executor.rpc('/v1/poll', dict(host_id='other', slots=1,
                                                         source_sha=self.source))['assignments']
        self.assertEqual(next_assignment['job_id'], independent.job.name)

    def test_existing_queue_with_explicit_auto_round_keeps_auto_capacity(self):
        from trottertracks.rpe_q3_store import JobStore

        JobStore(self.run/'distributed'/'QUEUE.sqlite3')
        Q.atomic_json(self.run/'ROUND.json', {'executor': {'max_concurrent_jobs': 'auto'}})
        executor = self.executor(capacity='auto')
        self.assertTrue(executor.state.allocation_auto)
        self.assertEqual(executor.allocation_settings['max_concurrent_jobs'], 'auto')
        self.enqueue(executor, 'first')
        self.enqueue(executor, 'second')
        assignments = self.poll(executor, slots=2)['assignments']
        self.assertEqual(len(assignments), 2)

    def test_missing_worker_exit_is_held_without_blocking_independent_assignment(self):
        ex = self.executor(capacity='auto')
        proposal = self.proposal('unresolved')
        view = ex.for_method('PR_PAULI')
        task = view._enqueue(proposal, demand=True)
        assignment, = self.poll(ex)['assignments']
        owner = {key: assignment[key] for key in ('job_id', 'attempt_id')}
        owner['host_id'] = 'server1'
        detail = dict(reason='LAUNCH_STATE_UNCERTAIN_NO_ADAPTER_EXIT_RECEIPT', automatic_retry=False)
        ex.rpc('/v1/state', dict(owner, state='UNKNOWN', detail=detail))
        answer = view.answer(proposal)
        self.assertTrue(O.is_local_unknown(answer))
        self.assertEqual(answer['calls'], 1)
        view.hold_configuration(proposal, answer)
        second = self.enqueue(ex, 'independent')
        other, = ex.rpc('/v1/poll', dict(host_id='other', slots=1, source_sha=self.source))['assignments']
        self.assertEqual(other['job_id'], second.job.name)
        ex.rpc('/v1/complete', dict(self.completion(other), host_id='other'))
        self.assertEqual(ex.store.row(task.job.name)['state'], 'UNKNOWN')
        self.assertEqual(ex.store.row(task.job.name)['attempt_id'], assignment['attempt_id'])
        self.assertTrue(O.is_local_unknown(view.answer(proposal)))
        self.assertEqual(ex.metrics()['unresolved_q3_attempts'][0]['job_id'], task.job.name)
        self.assertFalse(self.poll(ex)['assignments'])
        ex.rpc('/v1/state', dict(owner, state='UNKNOWN', detail=dict(detail, resource_released=True)))
        third = self.enqueue(ex, 'same-host-after-exit')
        replacement, = self.poll(ex)['assignments']
        self.assertEqual(replacement['job_id'], third.job.name)
        self.assertTrue(O.is_local_unknown(view.answer(proposal)))
        self.assertEqual(ex.store.row(task.job.name)['attempt_id'], owner['attempt_id'])

    def test_standby_probe_allows_completion_and_rechecks_stop_before_reserving(self):
        executor = self.executor(live_q3_readiness=True)
        self.enqueue(executor, 'owned')
        assignment = self.poll(executor)['assignments'][0]
        executor.distributed['host_eligibility'] = dict(schema='RPE_Q3_HOST_ELIGIBILITY_V1', jobs={})
        started, release, completed = threading.Event(), threading.Event(), threading.Event()

        def slow_probe(view, request, job, decision, *, publish):
            started.set()
            if not release.wait(5):
                raise AssertionError('Completion was blocked by readiness')
            return dict(decision, eligible_host_ids=['server1'], host_fingerprints={'server1':'verified'})

        def finish_owned():
            executor.rpc('/v1/complete', self.completion(assignment))
            completed.set()

        view = executor.for_method('PR_PAULI')
        waiting = self.proposal('standby')
        with patch('trottertracks.rpe_live_q3_readiness.probe', side_effect=slow_probe):
            standby = threading.Thread(target=view.prefetch_standby, args=(None,[waiting]))
            standby.start()
            receiver = threading.Thread(target=finish_owned)
            try:
                self.assertTrue(started.wait(2))
                receiver.start()
                self.assertTrue(completed.wait(1))
                Q.atomic_json(executor.run_dir/'STOP_REQUESTED.json', {'reason':'USER_REQUESTED_STOP'})
            finally:
                release.set()
                standby.join(5)
                if receiver.ident is not None:
                    receiver.join(5)
        self.assertIsNone(executor.store.row(view.job_dir(waiting).name))
        self.assertEqual(executor.store.row(assignment['job_id'])['state'], 'ACCEPTED')

    def test_independent_standby_is_dispatchable_during_optional_q3_input_scan(self):
        ex = self.executor(capacity=1, q3_budget='UNLIMITED', independent_local_search=True,
            execution_hosts=['local'], work_conserving_search=True, controller_parallel=True,
            live_q3_readiness=True)
        view = ex.for_method('PR_PAULI')
        choice = self.proposal('selected-first')
        alternatives = [self.proposal(f'optional-{i}') for i in range(10)]
        started, release = threading.Event(), threading.Event()
        checked = []

        def slow_optional_inputs(candidates):
            checked.extend(candidates)
            started.set()
            self.assertTrue(release.wait(5))

        with patch.object(view, '_prefetch_input_readiness', side_effect=slow_optional_inputs), \
             patch.object(view, '_live_readiness_window', return_value=2), \
             ThreadPoolExecutor(max_workers=1) as pool:
            submission = pool.submit(view.prefetch_standby, choice, alternatives)
            try:
                self.assertTrue(started.wait(2))
                assignment, = ex.rpc('/v1/poll',
                    dict(host_id='local', slots=1, cached_prefixes=[], source_sha=self.source))['assignments']
                self.assertEqual(assignment['job_id'], view.job_dir(choice).name)
                self.assertLessEqual(len(checked), 2)
                self.assertNotIn(choice, checked)
                ex.rpc('/v1/complete', dict(self.completion(assignment), host_id='local'))
                self.assertFalse(submission.done())
            finally:
                release.set()
            submission.result(timeout=3)

    def test_slow_prior_lookup_does_not_block_independent_completion(self):
        executor = self.executor()
        self.enqueue(executor, 'owned')
        assignment = self.poll(executor)['assignments'][0]
        started, release, completed = threading.Event(), threading.Event(), threading.Event()
        view = executor.for_method('PR_PAULI')
        waiting = self.proposal('waiting')

        def slow_prior(*args, **kwargs):
            started.set()
            if not release.wait(5):
                raise AssertionError('Completion was blocked by prior history')
            return None

        def finish_owned():
            executor.rpc('/v1/complete', self.completion(assignment))
            completed.set()

        with patch.object(view, 'prior_job', side_effect=slow_prior):
            standby = threading.Thread(target=view._enqueue, args=(waiting,))
            receiver = threading.Thread(target=finish_owned)
            standby.start()
            try:
                self.assertTrue(started.wait(2))
                receiver.start()
                self.assertTrue(completed.wait(1))
                Q.atomic_json(executor.run_dir/'STOP_REQUESTED.json', {'reason':'USER_REQUESTED_STOP'})
            finally:
                release.set()
                standby.join(5)
                if receiver.ident is not None:
                    receiver.join(5)
        self.assertIsNone(executor.store.row(view.job_dir(waiting).name))
        self.assertEqual(executor.store.row(assignment['job_id'])['state'], 'ACCEPTED')

    def test_joining_host_refreshes_queued_readiness_without_blocking_poll(self):
        executor = self.executor(live_q3_readiness=True,
                                 host_eligibility=dict(schema='RPE_Q3_HOST_ELIGIBILITY_V1', jobs={}))
        started, release = threading.Event(), threading.Event()
        fingerprint = {'fixture':'current'}

        def probe(view, request, job, decision, *, publish):
            hosts = ['server1']
            if 'joined' in view.hosts:
                started.set()
                if not release.wait(5):
                    raise AssertionError('Joining host poll was blocked')
                hosts.append('joined')
            return dict(decision, eligible_host_ids=hosts, host_fingerprints={h:Q.digest(fingerprint) for h in hosts})

        with patch('trottertracks.rpe_live_q3_readiness.probe', side_effect=probe):
            task = self.enqueue(executor, 'new-host')
            poll = dict(host_id='joined', slots=1, source_sha=self.source,
                        host_fingerprints={task.job.name:fingerprint})
            try:
                self.assertEqual(executor.rpc('/v1/poll', poll)['assignments'], [])
                self.assertTrue(started.wait(2))
            finally:
                release.set()
            with executor.state.cv:
                self.assertTrue(executor.state.cv.wait_for(lambda: not executor.live_readiness_inflight, timeout=3))
            claimed = executor.rpc('/v1/poll', poll)['assignments']
            self.assertEqual([row['job_id'] for row in claimed], [task.job.name])
            executor.rpc('/v1/complete', dict(self.completion(claimed[0]), host_id='joined'))

    def test_no_eligible_host_is_rechecked_without_reserving_twice(self):
        executor = self.executor(live_q3_readiness=True,
                                 host_eligibility=dict(schema='RPE_Q3_HOST_ELIGIBILITY_V1', jobs={}))
        view = executor.for_method('PR_PAULI')
        proposal = self.proposal('on-retry')
        fingerprint = {'fixture':'current'}

        def recovered(view, request, job, decision, *, publish):
            return dict(decision, eligible_host_ids=['server1'],
                        host_fingerprints={'server1':Q.digest(fingerprint)})

        with patch('trottertracks.rpe_live_q3_readiness.probe',
                   side_effect=lambda _, rq, job, result, **kw: result) as probe:
            self.assertFalse(view._enqueue(proposal))
            self.assertFalse(view._enqueue(proposal))
            self.assertEqual(probe.call_count, 1)
            self.assertIsNone(executor.store.row(view.job_dir(proposal).name))
        cache = executor.eligibility_policy_cache['live_checks']
        key, (checked, hosts, result) = next(iter(cache.items()))
        cache[key] = (checked - 11, hosts, result)
        with patch('trottertracks.rpe_live_q3_readiness.probe', side_effect=recovered) as probe:
            task = view._enqueue(proposal)
            self.assertIs(view._enqueue(proposal), task)
            self.assertEqual(probe.call_count, 1)
            assignment, = executor.rpc('/v1/poll', dict(host_id='server1', slots=1, source_sha=self.source,
                host_fingerprints={task.job.name:fingerprint}))['assignments']
            executor.rpc('/v1/complete', self.completion(assignment))
        self.assertEqual(executor.store.counts('PR_PAULI', started_only=True), 1)

    def test_late_host_pass_is_visible_to_scheduler_before_that_host_polls(self):
        executor = self.executor(live_q3_readiness=True,
                                 host_eligibility=dict(schema='RPE_Q3_HOST_ELIGIBILITY_V1', jobs={}))
        release = threading.Event()
        view = executor.for_method('PR_PAULI')

        def check(_, request, job, decision, *, publish):
            def ready(hosts):
                return dict(decision, eligible_host_ids=hosts,
                            host_fingerprints={h: Q.digest({'host': h}) for h in hosts},
                            host_decisions={h: {'status': 'PASS'} for h in hosts}, execution_profiles={})
            publish(ready(['server1']))
            if not release.wait(4):
                raise AssertionError('Expected the first host before the late PASS')
            return ready(['server1', 'pbs-0'])

        with patch('trottertracks.rpe_live_q3_readiness.probe', side_effect=check):
            try:
                task = view._enqueue(self.proposal('late-host'))
                original = executor.store.row(task.job.name)
                self.assertEqual(original['eligibility']['eligible_host_ids'], ['server1'])
            finally:
                release.set()
            with executor.state.cv:
                self.assertTrue(executor.state.cv.wait_for(lambda: not executor.live_readiness_inflight, 3))
        row = executor.store.row(task.job.name)
        self.assertEqual(row['eligibility']['eligible_host_ids'], ['server1', 'pbs-0'])
        self.assertEqual(task.supply_hosts, frozenset({'server1', 'pbs-0'}))
        self.assertEqual(row['request_sha256'], original['request_sha256'])
        self.assertEqual(row['state'], 'QUEUED')
        self.assertIsNone(row['attempt_id'])

    def test_first_verified_host_claims_before_other_host_finishes_its_probe(self):
        executor = self.executor(capacity=2, live_q3_readiness=True,
                                 host_eligibility=dict(schema='RPE_Q3_HOST_ELIGIBILITY_V1', jobs={}))
        view = executor.for_method('PR_PAULI')
        proposal = self.proposal('early-pass')
        local = {'fixture':'local'}
        remote = {'fixture':'remote'}
        released = threading.Event()

        def probe(executor, request, job, decision, *, publish):
            def snapshot(facts):
                return dict(decision, eligible_host_ids=list(facts),
                            host_fingerprints={host:Q.digest(value) for host,value in facts.items()},
                            host_decisions={host:{'status':'PASS'} for host in facts}, execution_profiles={})
            publish(snapshot({'server1':local}))
            if not released.wait(5):
                raise AssertionError('Assignment waited for the slow host')
            return snapshot({'server1':local, 'remote':remote})

        with patch('trottertracks.rpe_live_q3_readiness.probe', side_effect=probe):
            try:
                task = view._enqueue(proposal, demand=True)
                self.assertTrue(executor.live_readiness_inflight)
                poll = dict(host_id='server1', slots=1, source_sha=self.source,
                            host_fingerprints={task.job.name:local})
                assignment, = executor.rpc('/v1/poll', poll)['assignments']
                executor.rpc('/v1/complete', self.completion(assignment))
            finally:
                released.set()
            with executor.state.cv:
                self.assertTrue(executor.state.cv.wait_for(lambda: not executor.live_readiness_inflight, 3))
            answer = executor.rpc('/v1/poll', dict(poll, host_id='remote',
                                                 host_fingerprints={task.job.name:remote}))
            self.assertEqual(answer['assignments'], [])
        self.assertEqual(executor.store.counts('PR_PAULI', started_only=True), 1)

    def test_pbs_checks_standby_on_compute_worker_before_reserving(self):
        from trottertracks.rpe_pbs import PbsManager, stamp

        executor = self.executor(capacity='auto', live_q3_readiness=True,
                                 host_eligibility=dict(schema='RPE_Q3_HOST_ELIGIBILITY_V1', jobs={}))
        host, token, allocation_id = 'pbs-0', 'owned-allocation', 'artificial.pbs'
        worker = dict(host_id=host, profile={'host_id': host})
        settings = dict(remote_root='/unused', workers=[worker])
        manager = PbsManager(executor, settings, gateway=SimpleNamespace())
        executor.pbs_manager = manager
        try:
            manager.state['allocations'][token] = dict(
                spec=dict(profile=worker['profile'], reason={}), status='R', submitted_clock=stamp())
            observed = dict(accepting=True, job_id=allocation_id, hostname='compute-node',
                            pid=123, source_sha='fixed-worker', start_clock=stamp(), remaining_seconds=300)
            manager.allocations = [dict(token=token, host_id=host, job_id=allocation_id,
                                        status='R', worker=observed)]
            view = executor.for_method('PR_PAULI')
            proposal = self.proposal('prefetched-on-compute-node')
            job = view.job_dir(proposal)
            request = view.request(proposal, job, view.route(proposal['configuration_id']))
            facts = dict(schema='RPE_Q3_CURRENT_HOST_FINGERPRINT_V1', request_sha256=Q.digest(request))

            def check(_, rq, job_id, decision, *, publish):
                ready = dict(decision, eligible_host_ids=[host], host_decisions={host: {'status': 'PASS'}},
                             host_fingerprints={host: Q.digest(facts)}, execution_profiles={})
                publish(ready)
                return ready

            def poll(rpc_id, **payload):
                call = dict(request_id=rpc_id, endpoint='/v1/poll', clock=stamp(),
                            payload=dict(host_id=host, slots=2, capacity=2, source_sha=self.source,
                                resource_report=dict(pbs=dict(job_id=allocation_id, accepting=True,
                                    remaining_seconds=300, minimum_task_seconds=1)), **payload))
                response = manager._dispatch(token, call)
                self.assertTrue(response['ok'], response)
                return response['result']

            initial = poll('initial')
            self.assertEqual(initial['eligibility_challenges'], [])
            with patch('trottertracks.rpe_live_q3_readiness.probe', side_effect=check):
                view._eligibility_for(request, job.name, blocking=True)
                with executor.state.cv:
                    pending = executor.pbs_q3_check_queue[host]
                    first_received = pending[job.name][0]
                    second = self.proposal('later-pbs-preflight')
                    second_job = view.job_dir(second)
                    second_request = view.request(second, second_job, view.route(second['configuration_id']))
                    subsequent = dict(pending[job.name][2], request_sha256=Q.digest(second_request))
                    with patch.object(view, '_live_readiness_window', return_value=2):
                        view._plan_pbs_q3_checks(second_job.name, second_request, subsequent)
                        view._plan_pbs_q3_checks(job.name, request, pending[job.name][2])
                    self.assertEqual(list(pending), [job.name, second_job.name])
                    self.assertEqual(pending[job.name][0], first_received)
                    pending.pop(second_job.name)
                challenge, = poll('preflight')['eligibility_challenges']
                self.assertEqual(challenge['request_sha256'], Q.digest(request))
                self.assertNotIn('attempt_id', challenge)
                self.assertIsNone(executor.store.row(job.name))
                self.assertEqual(poll('proof', host_fingerprints={job.name: facts})['assignments'], [])
                self.assertIsNone(executor.store.row(job.name))
                task = view._enqueue(proposal, demand=True)
                self.assertEqual(task.job, job)
                assignment, = poll('next')['assignments']
                self.assertEqual(assignment['job_id'], job.name)
                replay, = poll('replay')['assignments']
                self.assertEqual(replay, assignment)
                receipt = dict(self.completion(assignment), host_id=host)
                executor.rpc('/v1/complete', receipt)
                self.assertEqual(poll('after-completion')['assignments'], [])
                self.assertEqual(executor.store.counts('PR_PAULI', started_only=True), 1)
                events = [json.loads(line) for line in (manager.directory/'EVENTS.jsonl').read_text().splitlines()]
                self.assertTrue(any(e['event']=='PBS_Q3_ASSIGNED_WITH_PREFETCHED_PROOF' and job.name in e['jobs']
                                    for e in events))
        finally:
            executor.pbs_manager = None
            manager.lock.close()

    def test_standby_refills_after_another_polling_host_joins_and_finishes(self):
        executor = DistributedExecutor(ROOT, self.run, self.routes, {}, self.problem,
            optimizer_source=self.source, max_concurrent='auto', budgets={'PR_PAULI': 4},
            distributed=dict(port=0, affinity_wait_seconds=0, work_conserving_search=True))
        self.executors.append(executor)
        view = executor.for_method('PR_PAULI')
        proposals = [self.proposal(name) for name in ('demand', 'ready-one', 'ready-two', 'ready-three', 'outside-budget')]
        view.prefetch_standby(proposals[0], proposals[1:])
        first = self.poll(executor)['assignments'][0]
        self.assertEqual(first['request']['configuration_id'], 'demand')
        answers = []
        waiter = threading.Thread(target=lambda: answers.append(view.answer(proposals[0])))
        waiter.start()
        try:
            for proposal in proposals[1:-1]:
                reply = executor.rpc('/v1/poll', dict(host_id='joined', source_sha=self.source, slots=1, capacity=1))
                assignment = reply['assignments'][0]
                self.assertEqual(assignment['request']['configuration_id'], proposal['configuration_id'])
                self.assertEqual(executor.store.row(first['job_id'])['state'], 'ASSIGNED')
                executor.rpc('/v1/complete', dict(self.completion(assignment), host_id='joined'))
                with executor.state.cv:
                    executor.state.cv.wait_for(lambda: executor.store.counts('PR_PAULI') == 4 or
                        any(t.status == 'QUEUED' for t in executor.state.tasks.values()), timeout=3)
            self.assertEqual(executor.store.counts('PR_PAULI', started_only=True), 4)
            self.assertEqual(executor.rpc('/v1/poll', dict(host_id='joined', source_sha=self.source,
                                                         slots=1, capacity=1))['assignments'], [])
        finally:
            executor.rpc('/v1/complete', self.completion(first))
            waiter.join(timeout=3)
        self.assertEqual(answers[0]['status'], O.PASS)

    def test_standby_prepares_the_next_wave_while_pbs_is_full(self):
        ex = DistributedExecutor(ROOT, self.run, self.routes, {}, self.problem,
            optimizer_source=self.source, max_concurrent='auto', budgets={'PR_PAULI': 5},
            distributed=dict(port=0, affinity_wait_seconds=0, work_conserving_search=True, ready_queue_waves=1))
        self.executors.append(ex)
        request = dict(host_id='pbs-0', slots=2, capacity=2, source_sha=self.source)
        ex.rpc('/v1/poll', dict(request, observe_only=True))
        view = ex.for_method('PR_PAULI')
        proposals = [self.proposal(f'wave-{i}') for i in range(5)]
        view.prefetch_standby(proposals[0], proposals[1:])
        first = ex.rpc('/v1/poll', request)['assignments']
        self.assertEqual(len(first), 2)
        self.assertEqual(sum(x['state'] == 'QUEUED' for x in ex.store.rows()), 2)
        for task in first:
            ex.rpc('/v1/complete', dict(self.completion(task), host_id='pbs-0'))
        second = ex.rpc('/v1/poll', request)['assignments']
        self.assertEqual(len(second), 2)
        self.assertTrue({a['job_id'] for a in first}.isdisjoint(a['job_id'] for a in second))

    def test_queue_observer_reports_actual_thread_cpu_and_wall_time(self):
        ex=self.executor(capacity=2)
        self.enqueue(ex,'profile-fixture')
        ex.rpc('/v1/poll',dict(host_id='server1',slots=1,capacity=1,source_sha=self.source,observe_only=True))
        ex._timing_queue()
        with ex.state.cv:
            self.assertTrue(ex.state.cv.wait_for(lambda:bool(getattr(ex.state,'queue_observer_profile',{})),timeout=5))
            profile=dict(ex.state.queue_observer_profile)
        self.assertGreater(profile['samples'],0)
        self.assertGreater(profile['thread_cpu_seconds'],0)
        self.assertGreater(profile['wall_seconds'],0)
        self.assertLessEqual(profile['report_cpu_seconds'],profile['thread_cpu_seconds'])

    def test_spare_slot_matching_does_not_hold_queue_lock_or_discard_advisory_on_notify(self):
        from concurrent.futures import ThreadPoolExecutor
        ex=self.executor(capacity=1)
        self.enqueue(ex,'fixture-demand')
        ex.rpc('/v1/poll',dict(host_id='server1',slots=1,capacity=1,source_sha=self.source,observe_only=True))
        entered=threading.Event();release=threading.Event()
        def slow_match(*args,**kwargs):
            entered.set();assert release.wait(3);return set()
        with patch.object(DistributedExecutor,'_match_ready_jobs',side_effect=slow_match), ThreadPoolExecutor() as pool:
            future=pool.submit(ex.has_spare_slot)
            try:
                self.assertTrue(entered.wait(3))
                self.assertTrue(ex.state.cv.acquire(timeout=1))
                try:ex.state.cv.notify_all()
                finally:ex.state.cv.release()
            finally:release.set()
            self.assertTrue(future.result(timeout=3))

    def test_full_standby_window_does_not_starve_another_method_demand(self):
        ex = self.executor(capacity=1)
        view = ex.for_method('PR_PAULI')
        other = SimpleNamespace(method='PR_DF')
        view.state.tasks['standby'] = SimpleNamespace(status='QUEUED', demand=False,
            rule={'kind':'artificial'}, view=other)
        view.state.active = 1
        try:
            self.assertFalse(view._standby_has_capacity())
            self.assertTrue(view._demand_has_queue_room())
            view.state.tasks['demand'] = SimpleNamespace(status='QUEUED', demand=True,
                rule={'kind':'artificial'}, view=view)
            self.assertFalse(view._demand_has_queue_room())
        finally:
            view.state.tasks.clear()
            view.state.active = 0

    def test_standby_method_turn_balances_only_ready_competing_methods(self):
        from collections import deque
        ex=self.executor(capacity=4)
        a=ex.for_method('PR_PAULI'); b=ex.for_method('PR_DF')
        a.standby=deque([{}]); b.standby=deque([{}])
        ex.state.standby_views={'PR_PAULI':a,'PR_DF':b}
        ex.state.tasks['standby']=SimpleNamespace(status='QUEUED',demand=False,rule={'kind':'artificial'},view=a)
        try:
            self.assertTrue(a._standby_method_turn())
            ex.state.active=a._standby_capacity()+a._standby_headroom()-2
            self.assertFalse(a._standby_method_turn())
            self.assertTrue(b._standby_method_turn())
            b._awaiting_probe_revision=getattr(ex.state,'probe_revision',0)
            self.assertTrue(a._standby_method_turn())
        finally:
            ex.state.tasks.clear();ex.state.standby_views.clear();ex.state.active=0

    def test_fleet_prepares_two_waves_for_each_host_before_pbs_first_offer(self):
        from types import SimpleNamespace
        ex = self.executor(capacity='auto', controller_queue_first=True, work_conserving_search=True)
        for host in ('local', 'server2', 'local0-wsl'):
            ex.rpc('/v1/poll', dict(host_id=host, slots=1, capacity=1, source_sha=self.source, observe_only=True))
        ex.state.budgets['PR_PAULI'] = 64
        view = ex.for_method('PR_PAULI')
        gib = 1024**3
        # The memory allowance fits four two-CPU Q3s, despite 96 configured CPUs.
        view.pbs_manager = SimpleNamespace(configured={'pbs-0': {'profile': {'dp_workers': 2}}},
            settings={'resources': {'ncpus': 96, 'mem': '33gb'}, 'allocation_sizing': {
                'per_task_resources': True, 'q3_startup_memory_bytes_per_task': 8*gib}},
            accepting_allocation=lambda *_: False)
        candidates = [self.proposal(f'candidate-{i}') for i in range(48)]
        view.prefetch_standby(candidates[0], candidates[1:])
        rows = ex.store.rows()
        self.assertEqual(len(rows), 3 + 2*(3+4))
        self.assertTrue(all(row['state'] == 'QUEUED' for row in rows))
        from trottertracks.rpe_optimizer_concurrent import set_task_supply_hosts
        with view.state.cv:
            for task in view.state.tasks.values():
                set_task_supply_hosts(view.state,task,{'server2'})
        self.assertTrue(view._standby_can_fill())
        view._fill_standby()
        self.assertGreater(len(ex.store.rows()), len(rows))
        delivered = set()
        for host in ('local', 'server2', 'local0-wsl', 'pbs-0'):
            poll = dict(host_id=host, slots=1, capacity=1, source_sha=self.source)
            for wave in range(2):
                assignment, = ex.rpc('/v1/poll', poll)['assignments']
                self.assertNotIn(assignment['job_id'], delivered)
                delivered.add(assignment['job_id'])
                ex.rpc('/v1/complete', dict(self.completion(assignment), host_id=host))
        self.assertEqual(len(delivered), 8)

    def test_pbs_reserves_one_buffered_q3_while_cpu_is_full_and_keeps_attempt(self):
        from trottertracks.rpe_pbs import GIB
        executor = self.executor(capacity=2, pbs_ready_buffer=True)
        executor.distributed['pbs'] = dict(workers=[dict(host_id='pbs-0', profile=dict(dp_workers=2))],
            task_seconds=dict(q3=1), allocation_sizing=dict(q3_startup_memory_bytes_per_task=GIB))
        view = executor.for_method('PR_PAULI')
        tasks = [view._enqueue(self.proposal(f'buffer-{i}'), demand=i==0) for i in range(4)]
        poll = dict(host_id='pbs-0', source_sha=self.source, slots=4, capacity=8,
            resource_report=dict(pbs=dict(remaining_seconds=120, accepting=True, launch_fit=True,ready_buffer=True,
                resource_pool=dict(cpu_count=8, memory_bytes=12*GIB))))
        with patch('trottertracks.rpe_pbs.resource_need_with_q3_memory', return_value=(4, GIB, False)):
            first, second = executor.rpc('/v1/poll', poll)['assignments']
        self.assertFalse(first['pbs_launch_resources']['standby'])
        self.assertFalse(second['pbs_launch_resources']['standby'])
        self.assertNotIn('q3_memory_measured', first['pbs_launch_resources'])
        for owner in (first, second):
            executor.rpc('/v1/state', dict(host_id='pbs-0', job_id=owner['job_id'], attempt_id=owner['attempt_id'], state='RUNNING'))
        with patch('trottertracks.rpe_pbs.resource_need_with_q3_memory', return_value=(2, GIB, True)):
            buffered = executor.rpc('/v1/poll', dict(poll,slots=0))['assignments']
        standby, = buffered
        self.assertTrue(standby['pbs_launch_resources']['standby'])
        self.assertIs(standby['pbs_launch_resources']['q3_memory_measured'], True)
        row = executor.store.row(standby['job_id'])
        self.assertEqual(row['attempt_id'], standby['attempt_id'])
        self.assertEqual(row['detail']['pbs_launch_resources'], standby['pbs_launch_resources'])
        self.assertEqual(executor.store.row(tasks[3].job.name)['state'], 'QUEUED')
        self.assertIsNone(row['started_epoch'])
        self.assertFalse(executor.store.requeue_pbs_buffer(row['job_id'], row['attempt_id']))
        with patch('trottertracks.rpe_pbs.resource_need_with_q3_memory', return_value=(4, GIB, False)):
            replay, = executor.rpc('/v1/poll', dict(poll,slots=0))['assignments']
        self.assertEqual(standby, replay)
        identity = {key: row[key] for key in ('job_id', 'attempt_id', 'request_sha256')}
        detail = dict(reason='PBS_ADMISSION_DEADLINE_BEFORE_LAUNCH', scientific_execution_started=False,
                      pbs_buffer_reserved=True, automatic_retry=False)
        executor.store.update('pbs-0', row['job_id'], row['attempt_id'], 'UNKNOWN', detail)
        self.assertFalse(executor.store.requeue_pbs_buffer(row['job_id'], row['attempt_id']))
        detail.update(resource_released=True, pbs_admission_exit=dict(token='ended', **identity))
        executor.store.update('pbs-0', row['job_id'], row['attempt_id'], 'UNKNOWN', detail)
        self.assertTrue(executor.store.requeue_pbs_buffer(row['job_id'], row['attempt_id']))
        self.assertEqual(executor.store.row(row['job_id'])['state'], 'QUEUED')

    def test_pbs_bulk_offer_delivers_multiple_waves_without_starting_them(self):
        from trottertracks.rpe_pbs import GIB
        executor = self.executor(capacity=2, pbs_ready_buffer=True, pbs_standby_waves=2)
        executor.distributed['pbs'] = dict(workers=[dict(host_id='pbs-0', profile=dict(dp_workers=2))],
            task_seconds=dict(q3=1), allocation_sizing=dict(q3_startup_memory_bytes_per_task=GIB))
        view = executor.for_method('PR_PAULI')
        tasks = [view._enqueue(self.proposal(f'bulk-{i}'), demand=i<2) for i in range(8)]
        large = {t.job.name for t in tasks[:2]}
        poll = dict(host_id='pbs-0', source_sha=self.source, slots=2, capacity=8,
            resource_report=dict(pbs=dict(remaining_seconds=120, accepting=True, launch_fit=True, ready_buffer=True,
                resource_pool=dict(cpu_count=8, memory_bytes=12*GIB))))
        with patch('trottertracks.rpe_pbs.resource_need_with_q3_memory',
                   side_effect=lambda request, *_: (4 if request['request_id'] in large else 2, GIB, False)):
            assignments = executor.rpc('/v1/poll', poll)['assignments']
        standby = [item for item in assignments if item['pbs_launch_resources']['standby']]
        self.assertEqual(len(assignments), 8)
        self.assertEqual(len(standby), 6)
        self.assertTrue(all(executor.store.row(item['job_id'])['started_epoch'] is None for item in standby))

    def test_pbs_buffered_work_leaves_room_for_a_late_priority_request(self):
        from trottertracks.rpe_pbs import GIB
        executor = self.executor(capacity=2, pbs_ready_buffer=True)
        executor.distributed['pbs'] = dict(workers=[dict(host_id='pbs-0', profile=dict(dp_workers=2))],
            task_seconds=dict(q3=1), allocation_sizing=dict(q3_startup_memory_bytes_per_task=GIB))
        view = executor.for_method('PR_PAULI')
        for i in range(2):
            self.enqueue(executor, f'active-{i}')
        standby = view._enqueue(self.proposal('waiting-standby'), demand=False)
        poll = dict(host_id='pbs-0', source_sha=self.source, slots=2, capacity=8,
            resource_report=dict(pbs=dict(remaining_seconds=120, accepting=True, launch_fit=True, ready_buffer=True,
                resource_pool=dict(cpu_count=8, memory_bytes=12*GIB))))
        with patch('trottertracks.rpe_pbs.resource_need_with_q3_memory',
                   side_effect=lambda request, *_: (2 if request['request_id'] == standby.job.name else 4, GIB, False)):
            first, second, prepositioned = executor.rpc('/v1/poll', poll)['assignments']
            self.assertTrue(prepositioned['pbs_launch_resources']['standby'])
            for owner in (first, second):
                executor.rpc('/v1/state', dict(host_id='pbs-0', job_id=owner['job_id'],
                    attempt_id=owner['attempt_id'], state='RUNNING'))
            executor.rpc('/v1/complete', dict(self.completion(first), host_id='pbs-0'))
            priority = self.enqueue(executor, 'late-priority')
            manager = SimpleNamespace(configured={'pbs-0': {}}, settings={}, startup_jobs=lambda **_: set(),
                                      accepting_allocation=lambda *_: True, replacement_fenced=lambda *_: False)
            with patch.object(executor, 'pbs_manager', manager), \
                 patch.object(executor, '_pending_preparation_challenges', return_value=[]) as check:
                answer = executor.rpc('/v1/poll', dict(poll, slots=1, durable_assignments=[[
                    prepositioned['job_id'], prepositioned['attempt_id'], prepositioned['request_sha256']]]))
                check.assert_called_once_with('pbs-0', 2)
            fresh, = answer['assignments']
            self.assertEqual(fresh['job_id'], priority.job.name)
            self.assertFalse(fresh['pbs_launch_resources']['standby'])
            self.assertEqual(executor.store.row(standby.job.name)['attempt_id'], prepositioned['attempt_id'])

    def test_pbs_adopts_core_before_deferred_evidence_and_recovers_archive_after_restart(self):
        from trottertracks.rpe_pbs import PbsManager
        from trottertracks._pipeline_pbs_q3_worker import result_bundle

        executor = self.executor(capacity=1, pbs_gateway_completion_workers=2,
            pbs_dispatch_gateway=dict(path='/fixed/gateway', sha256='fixed', split_exchange=True,
                selective_harvest=True, bounded_results=True, defer_q3_evidence=True))
        settings = dict(ssh_alias='artificial', remote_root='/private/test', workers=[dict(host_id='pbs-0', profile={})])
        self.enqueue(executor, 'archive')
        poll = dict(host_id='pbs-0', slots=1, source_sha=self.source)
        owner, = executor.rpc('/v1/poll', poll)['assignments']
        attempt = Path(self.tmp.name)/'worker'
        attempt.mkdir()
        full = self.completion(owner)
        for name, data in full['files'].items():
            (attempt/name).write_bytes(base64.b64decode(data))
        extra = attempt/'application'/'RESULT.json'
        extra.parent.mkdir()
        extra.write_bytes(b'artificial evidence' * 90_000)
        deferred = {}
        files = result_bundle(attempt, deferred=deferred)
        self.assertEqual(files, full['files'])
        self.assertEqual(deferred, {'application/RESULT.json': extra.stat().st_size})
        gateway = SimpleNamespace(close=lambda: None)
        manager = PbsManager(executor, settings, gateway=gateway)
        try:
            manager.state['allocations']['token'] = dict(status='F', spec=dict(profile=dict(host_id='pbs-0')))
            payload = dict(full, host_id='pbs-0', pbs_evidence=deferred)
            packet = dict(request_id='complete-core', endpoint='/v1/complete', payload=payload)
            response = manager._dispatch_ready('token', packet)
            marker = manager.evidence_directory/owner['job_id']/(owner['attempt_id']+'.json')
            self.assertEqual(executor.store.row(owner['job_id'])['state'], 'ACCEPTED')
            self.assertFalse(response['result']['duplicate'])
            self.assertTrue(response['result']['evidence_pending'])
            central = self.run/'jobs'/'PR_PAULI'/owner['job_id']
            self.assertTrue((central/'OUTCOME.json').exists())
            self.assertFalse((central/'application/RESULT.json').exists())
            next_task = self.enqueue(executor, 'next-while-archiving')
            self.assertEqual(executor.rpc('/v1/poll', poll)['assignments'][0]['job_id'], next_task.job.name)
            manager.save()
        finally:
            manager.close(retain_allocation=True)
        manager = PbsManager(executor, settings, gateway=gateway)
        try:
            self.assertTrue(marker.exists())
            status = dict(request_id='complete-status', endpoint='/v1/complete',
                          payload={key: payload[key] for key in ('job_id','attempt_id','request_sha256','host_id')})
            status['payload']['pbs_evidence_status'] = True
            self.assertTrue(manager._dispatch_ready('token', status)['result']['evidence_pending'])
            with patch.object(manager, '_read_bulk', return_value=extra.read_bytes()) as read:
                manager._advance_deferred_evidence()
                manager.evidence_pending[1].result(timeout=3)
                self.assertEqual(read.call_args.kwargs['attempt_id'], owner['attempt_id'])
            final = manager._dispatch_ready('token', status)['result']
            self.assertTrue(final['duplicate'])
            self.assertFalse(final['evidence_pending'])
            self.assertEqual((central/'application/RESULT.json').read_bytes(), extra.read_bytes())
            self.assertFalse(marker.exists())
            with executor.store._connection() as db:
                self.assertEqual(db.execute("SELECT count(*) FROM events WHERE job_id=? AND event='ACCEPT'",
                                           (owner['job_id'],)).fetchone()[0], 1)
        finally:
            manager.close(retain_allocation=True)

    def test_proved_unstarted_pbs_ordinary_assignment_returns_to_same_queue(self):
        executor = self.executor()
        task = self.enqueue(executor, 'before-science')
        assignment, = executor.rpc('/v1/poll', dict(host_id='pbs-0', source_sha=self.source,
                                                   slots=1, capacity=1))['assignments']
        owner = {field: assignment[field] for field in ('job_id', 'attempt_id', 'request_sha256')}
        self.assertEqual(executor.store.counts('PR_PAULI', observed_only=True), 0)
        decline = dict(reason='PBS_ADMISSION_DEADLINE_BEFORE_LAUNCH', automatic_retry=False,
                       scientific_execution_started=False, resource_released=True,
                       pbs_admission_exit=dict(owner, token='finished-allocation'))
        answer = executor.rpc('/v1/state', dict(owner, host_id='pbs-0', state='UNKNOWN', detail=decline))
        self.assertEqual(answer['disposition'], 'REQUEUED_PROVED_UNSTARTED')
        self.assertEqual(executor.store.row(task.job.name)['state'], 'QUEUED')
        self.assertEqual(task.status, 'QUEUED')
        from trottertracks.rpe_optimizer_concurrent import queued_count,tasks_with_status
        self.assertIn(task,tasks_with_status(executor.state,'QUEUED'))
        self.assertEqual(queued_count(executor.state,'q3'),1)
        self.assertTrue((task.job/'attempt-history'/assignment['attempt_id']/'LAUNCH.json').is_file())
        self.assertEqual(executor.store.counts('PR_PAULI'), 1)
        self.assertEqual(executor.store.counts('PR_PAULI', observed_only=True), 0)

    def test_pbs_refills_after_q3_exit_before_transfer_ack(self):
        from trottertracks.rpe_pbs import GIB
        executor = self.executor(capacity=3)
        executor.distributed['pbs'] = dict(workers=[dict(host_id='pbs-0', profile=dict(dp_workers=2))],
            task_seconds=dict(q3=1), allocation_sizing=dict(q3_startup_memory_bytes_per_task=2*GIB))
        first = self.enqueue(executor, 'awaiting-transfer')
        second = self.enqueue(executor, 'replacement')
        poll = dict(host_id='pbs-0', source_sha=self.source, slots=3, capacity=3,
            resource_report=dict(pbs=dict(remaining_seconds=120, accepting=True,
                resource_pool=dict(cpu_count=2, memory_bytes=3*GIB))))
        owned, = executor.rpc('/v1/poll', poll)['assignments']
        self.assertEqual(owned['job_id'], first.job.name)
        identity = dict(host_id='pbs-0', job_id=owned['job_id'], attempt_id=owned['attempt_id'])
        executor.rpc('/v1/state', dict(identity, state='RUNNING'))
        self.assertFalse(executor.rpc('/v1/poll', poll)['assignments'])
        executor.rpc('/v1/state', dict(identity, state='UNKNOWN'))
        self.assertFalse(executor.rpc('/v1/poll', poll)['assignments'])
        executor.rpc('/v1/state', dict(identity, state='COMPLETED_PENDING_TRANSFER'))
        replacement, = executor.rpc('/v1/poll', poll)['assignments']
        self.assertEqual(replacement['job_id'], second.job.name)
        self.assertEqual(executor.store.row(first.job.name)['attempt_id'], owned['attempt_id'])
        self.assertEqual(executor.store.row(first.job.name)['state'], 'COMPLETED_PENDING_TRANSFER')
        completion = dict(self.completion(owned), host_id='pbs-0')
        self.assertFalse(executor.rpc('/v1/complete', completion)['duplicate'])
        self.assertTrue(executor.rpc('/v1/complete', completion)['duplicate'])

    def test_readiness_window_uses_fresh_cpu_deficit_and_check_time(self):
        executor = self.executor(capacity='auto', live_q3_readiness=True,
                                 live_readiness_max_workers=8)
        executor.state.ready_cpu_supply = {'pbs-0': {'missing_cpu': 20, 'q3_cpus_per_job': 2}}
        with patch.object(executor, '_offer_fresh', return_value=True):
            executor.state.q3_readiness_seconds = 1
            self.assertEqual(executor._live_readiness_window(), 2)
            executor.state.q3_readiness_seconds = 4
            self.assertEqual(executor._live_readiness_window(), 8)
            executor.state.ready_cpu_supply['pbs-0']['missing_cpu'] = 0
            self.assertEqual(executor._live_readiness_window(), executor.live_readiness_workers)

    def test_parallel_readiness_reuses_fast_host_lane_while_other_host_times_out(self):
        ex = self.executor(capacity=4, controller_parallel=True, live_readiness_max_workers=1,
            live_q3_readiness=True, host_eligibility=dict(schema='RPE_Q3_HOST_ELIGIBILITY_V1', jobs={}))
        view = ex.for_method('PR_PAULI')
        gate, slow_started = threading.Event(), threading.Event()
        observed = []

        def probe(view, request, job, decision, *, publish, dispatch, targets):
            def check(item):
                host, _ = item
                observed.append((job, host))
                if host == 'slow':
                    slow_started.set()
                    gate.wait(5)
                return host, dict(facts=host)

            def receive(host, result):
                decision['eligible_host_ids'].append(host)
                decision.setdefault('host_fingerprints', {})[host] = Q.digest(result)
                decision.setdefault('host_decisions', {})[host] = dict(status='PASS')
                publish(deepcopy(decision))

            def finish(deferred):
                return dict(decision, deferred_hosts=sorted(deferred))

            dispatch([(host, None) for host in ('server1', 'slow') if targets is None or host in targets],
                     check, receive, finish)

        def wait_for_pass(proposal):
            job = view.job_dir(proposal)
            with ex.state.cv:
                self.assertTrue(ex.state.cv.wait_for(lambda: any(
                    key[0] == job.name and 'server1' in decision['eligible_host_ids']
                    for key, decision in ex.live_readiness_partial.items()) or any(
                    key[0] == job.name and 'server1' in cached[2]['eligible_host_ids']
                    for key, cached in ex.eligibility_policy_cache['live_checks'].items()), timeout=3))
            return view._enqueue(proposal, defer_readiness=True)

        with patch('trottertracks.rpe_live_q3_readiness.probe', side_effect=probe):
            try:
                first = self.proposal('first-with-slow-host')
                view._enqueue(first, defer_readiness=True)
                self.assertTrue(slow_started.wait(3))
                self.assertIsNotNone(wait_for_pass(first))
                following = self.proposal('follows-on-fast-host')
                view._enqueue(following, defer_readiness=True)
                task = wait_for_pass(following)
                self.assertIsNotNone(ex.store.row(task.job.name))
                self.assertEqual(ex.live_readiness_host_counts['slow'], 1)
                self.assertNotIn((task.job.name, 'slow'), observed)
                assignment, = ex.rpc('/v1/poll', dict(host_id='server1', slots=1, source_sha=self.source,
                    host_fingerprints={task.job.name: {'facts': 'server1'}}))['assignments']
                self.assertEqual(assignment['job_id'], task.job.name)
            finally:
                gate.set()
                with ex.state.cv:
                    self.assertTrue(ex.state.cv.wait_for(lambda: not ex.live_readiness_inflight, timeout=3))

    def test_candidate_stays_pending_when_the_newly_cached_probe_was_deferred(self):
        from trottertracks.rpe_optimizer_concurrent import _CHECK_PENDING

        ex = self.executor(controller_parallel=True, live_q3_readiness=True)
        view = ex.for_method('PR_PAULI')
        proposal = self.proposal('deferred-before-queue-registration')

        def finish_during_enqueue(request, job, **_):
            original = dict(request_sha256=Q.digest(request), input_hashes=[], eligible_host_ids=[],
                            reasons=['NO_REQUEST_SPECIFIC_HOST_EVIDENCE'])
            newer = dict(original, reasons=['ALL_LIVE_DRY_CHECKS_HELD'], deferred_hosts=['local'])
            ex.eligibility_policy_cache['live_checks'] = {(job, original['request_sha256']): (0, set(), newer)}
            return original

        with patch.object(view, '_eligibility_for', side_effect=finish_during_enqueue):
            self.assertIs(view._enqueue(proposal, defer_readiness=True), _CHECK_PENDING)
        job = view.job_dir(proposal).name
        self.assertNotIn(job, ex.eligibility_holds)
        self.assertIsNone(ex.store.row(job))

        route = view.route(proposal['configuration_id'])
        request_sha = Q.digest(view.request(proposal, view.job_dir(proposal), route))
        rejected = dict(request_sha256=request_sha, eligible_host_ids=[], reasons=['ALL_LIVE_DRY_CHECKS_HELD'])
        pending = dict(rejected, reasons=['LIVE_DRY_CHECK_DEFERRED'], deferred_hosts=['local'])
        with patch.object(view, '_eligibility_for', side_effect=[pending, rejected]) as check:
            self.assertIs(view._enqueue(proposal), False)
            self.assertEqual(check.call_count, 2)
        self.assertEqual(ex.eligibility_holds[job], rejected)

    def test_blocking_deferred_candidate_waits_for_admission_and_fresh_evidence(self):
        ex = self.executor(controller_parallel=True, live_q3_readiness=True)
        view = ex.for_method('PR_PAULI')
        proposal = self.proposal('deferred-with-admission-closed')
        ex.hosts['local'] = {'accepting_new_jobs': False}
        initial, retried, finished = (threading.Event() for _ in range(3))
        attempts = iter((initial, retried, finished))

        def readiness(request, _job, **_):
            phase = next(attempts)
            phase.set()
            result = dict(request_sha256=Q.digest(request), eligible_host_ids=[])
            if phase is finished:
                return dict(result, reasons=['ALL_LIVE_DRY_CHECKS_HELD'])
            return dict(result, reasons=['LIVE_DRY_CHECK_DEFERRED'], deferred_hosts=['local'])

        with (patch.object(view, '_eligibility_for', side_effect=readiness),
              ThreadPoolExecutor(max_workers=1) as pool):
            future = pool.submit(view._enqueue, proposal)
            try:
                self.assertTrue(initial.wait(3))
                self.assertFalse(retried.wait(.1))
                self.assertNotIn(view.job_dir(proposal).name, ex.eligibility_holds)
            finally:
                with ex.state.cv:
                    ex.hosts['local']['accepting_new_jobs'] = True
                    ex.state.cv.notify_all()
            self.assertTrue(retried.wait(3))
            self.assertFalse(finished.wait(.1))
            self.assertIs(future.result(timeout=3), False)

    def test_slow_readiness_receipt_keeps_the_queue_lock_available(self):
        ex = self.executor(controller_parallel=True, live_q3_readiness=True)
        start_check, writing, release, finished = (threading.Event() for _ in range(4))

        def check(_item):
            assert start_check.wait(3)
            return 'local', {}

        def save(_host, _result):
            writing.set()
            assert release.wait(3)

        ex._dispatch_live_checks(('job', 'hash'), [('local', None)], check, save, lambda _deferred: finished.set())
        start_check.set()
        try:
            self.assertTrue(writing.wait(3))
            self.assertTrue(ex.state.cv.acquire(blocking=False))
            ex.state.cv.release()
            self.assertFalse(finished.is_set())
        finally:
            release.set()
        self.assertTrue(finished.wait(3))

    def test_standby_dry_checks_roll_while_slow_request_is_pending(self):
        from concurrent.futures import ThreadPoolExecutor
        ex = self.executor(capacity=4, controller_queue_first=True, work_conserving_search=True,
            live_q3_readiness=True, host_eligibility=dict(schema='RPE_Q3_HOST_ELIGIBILITY_V1', jobs={}))
        ex.live_readiness_pool.shutdown()
        ex.live_readiness_pool = ThreadPoolExecutor(2)
        ex.live_readiness_workers = 2
        view = ex.for_method('PR_PAULI')
        ex.state.budgets['PR_PAULI'] = 4
        gate = threading.Event()
        observed = []
        def check(executor, request, job, decision, *, publish):
            name = request['configuration_id']
            observed.append(name)
            if name == 'slow':
                gate.wait(5)
            return dict(decision, eligible_host_ids=['server1'], host_fingerprints={'server1': 'fixture'})
        proposals = [self.proposal(i) for i in ('demand', 'slow', 'fast', 'next', 'extra')]
        try:
            with patch('trottertracks.rpe_live_q3_readiness.probe', side_effect=check):
                view.prefetch_standby(proposals[0], proposals[1:])
                import time
                end = time.monotonic() + 3
                while time.monotonic() < end and ex.store.counts('PR_PAULI') < 3:
                    with ex.state.cv:
                        ex.state.cv.wait_for(view._standby_can_fill, timeout=.1)
                    view._fill_standby()
                self.assertIsNone(ex.store.row(view.job_dir(proposals[1]).name))
                self.assertIsNotNone(ex.store.row(view.job_dir(proposals[3]).name))
                gate.set()
                end = time.monotonic() + 3
                while time.monotonic() < end and ex.store.counts('PR_PAULI') < 4:
                    with ex.state.cv:
                        ex.state.cv.wait_for(view._standby_can_fill, timeout=.1)
                    view._fill_standby()
                self.assertEqual(ex.store.counts('PR_PAULI'), 4)
                self.assertEqual(len(observed), len(set(observed)))
        finally:
            gate.set()

    def test_selector_input_wait_keeps_reserving_dry_checked_standby(self):
        # H8 part on cpucluster041 (2026-12-09): the selector offered its
        # deferred backfill once and then waited for a small point's inputs.
        # One refill pass reserves only one dry-check window, so the rest of
        # the offered standby stayed unreserved while CPUs were idle.
        from concurrent.futures import ThreadPoolExecutor
        ex = self.executor(capacity=16, q3_budget=12, controller_queue_first=True, work_conserving_search=True,
            live_q3_readiness=True, host_eligibility=dict(schema='RPE_Q3_HOST_ELIGIBILITY_V1', jobs={}))
        ex.live_readiness_pool.shutdown()
        ex.live_readiness_pool = ThreadPoolExecutor(2)
        ex.live_readiness_workers = ex.live_readiness_max_workers = 2
        view = ex.for_method('PR_PAULI')
        checked = []
        def check(executor, request, job, decision, *, publish):
            checked.append(request['configuration_id'])
            return dict(decision, eligible_host_ids=['server1'], host_fingerprints={'server1': 'fixture'})
        proposals = [self.proposal(f'input-wait-{i}') for i in range(12)]
        with patch('trottertracks.rpe_live_q3_readiness.probe', side_effect=check):
            view.prefetch_standby(None, proposals)
            end = time.monotonic() + 3
            while time.monotonic() < end and len(checked) < 2:
                time.sleep(.01)
            time.sleep(.2)
            # The offer's own pass leaves the remaining standby unreserved.
            self.assertLess(ex.store.counts('PR_PAULI'), len(proposals))
            deadline = time.monotonic() + 10
            ready = lambda: ex.store.counts('PR_PAULI') == len(proposals)
            stopped = lambda: time.monotonic() > deadline
            self.assertTrue(view.await_selector_inputs(ready, stopped))
        self.assertEqual(ex.store.counts('PR_PAULI'), len(proposals))
        self.assertEqual(len(checked), len(set(checked)))
        with ex.state.cv:
            note = dict(ex.state.selector_status['PR_PAULI'])
        self.assertEqual(note['phase'], 'SELECTING')
        self.assertEqual(note['refilled_total'], len(proposals))

    def test_selector_input_wait_returns_when_stopped(self):
        ex = self.executor(capacity=2, controller_queue_first=True, work_conserving_search=True)
        view = ex.for_method('PR_PAULI')
        seen = []
        def stopped():
            seen.append(getattr(ex.state, 'selector_status', {}).get('PR_PAULI', {}).get('phase'))
            return len(seen) > 2
        self.assertFalse(view.await_selector_inputs(lambda: False, stopped))
        self.assertEqual(seen[1:], ['AWAITING_INPUTS', 'AWAITING_INPUTS'])
        self.assertEqual(ex.state.selector_status['PR_PAULI']['phase'], 'SELECTING')

    def test_controller_status_file_reports_selectors_queue_and_environment(self):
        from collections import deque
        from trottertracks.rpe_optimizer_concurrent import CONTROLLER_STATUS, CONTROLLER_STATUS_SCHEMA
        ex = self.executor(capacity=2)
        self.enqueue(ex, 'status-fixture')
        view = ex.for_method('PR_PAULI')
        view.note_selector_status(phase='AWAITING_INPUTS', phase_epoch=time.time() - 30,
                                  small_point_wait=dict(blocking_M=12, blocking_grid_k=-12, reason='INPUT_WAITING'))
        view.note_search_progress('PR_PAULI', dict(configurations=dict(settled=1, in_progress=1), total=2,
                                                   settled_fraction=0.5))
        with ex.state.cv:
            view.standby = deque([self.proposal('later')])
            ex.state.standby_views = {'PR_PAULI': view}
        status = Path(ex.run_dir)/CONTROLLER_STATUS
        with patch.dict(os.environ, RPE_PBS_INDEPENDENT_PREPARATION='1', RPE_FIXTURE_TOKEN='hidden'):
            # A worker poll schedules the queue observation, which writes the status.
            ex.rpc('/v1/poll', dict(host_id='server1', slots=1, capacity=1, source_sha=self.source, observe_only=True))
            with ex.state.cv:
                self.assertTrue(ex.state.cv.wait_for(
                    lambda: not ex.state.queue_observation_active and status.exists(), timeout=5))
        value = json.loads(status.read_text())
        self.assertEqual(value['schema'], CONTROLLER_STATUS_SCHEMA)
        self.assertEqual(value['sequence'], 1)
        self.assertEqual(value['controller']['pid'], os.getpid())
        self.assertEqual(value['controller']['environment']['RPE_PBS_INDEPENDENT_PREPARATION'], '1')
        self.assertNotIn('RPE_FIXTURE_TOKEN', value['controller']['environment'])
        selector = value['selectors']['PR_PAULI']
        self.assertEqual(selector['phase'], 'AWAITING_INPUTS')
        self.assertGreaterEqual(selector['phase_age_seconds'], 30)
        self.assertEqual(selector['small_point_wait']['blocking_M'], 12)
        self.assertEqual(selector['standby_remaining'], 1)
        progress = value['search_progress']['PR_PAULI']
        self.assertEqual((progress['total'], progress['settled_fraction']), (2, 0.5))
        self.assertIn('observed_age_seconds', progress)
        self.assertEqual(selector['queued_speculative'] + selector['queued_demand'], 1)
        self.assertEqual(value['queue']['active_jobs']['PR_PAULI'], {'QUEUED': 1})
        self.assertIn('server1', value['queue']['hosts'])
        self.assertIn('observed_age_seconds', value['queue'])
        self.assertIn('server1', value['hosts'])
        # The next observation within the interval does not rewrite the file.
        ex.state.next_queue_timing = 0
        ex._timing_queue()
        with ex.state.cv:
            self.assertTrue(ex.state.cv.wait_for(lambda: not ex.state.queue_observation_active, timeout=5))
        self.assertEqual(json.loads(status.read_text())['sequence'], 1)

    def test_controller_status_write_failure_is_logged_once_and_not_raised(self):
        ex = self.executor(capacity=2)
        ex.rpc('/v1/poll', dict(host_id='server1', slots=1, capacity=1, source_sha=self.source, observe_only=True))
        logged = []
        log = ex.log
        ex.log = lambda **event: (logged.append(event), log(**event))
        with patch.object(Q, 'atomic_json', side_effect=OSError('fixture full')):
            for _ in range(2):
                ex.state.next_controller_status = 0
                ex.state.next_queue_timing = 0
                ex._timing_queue()
                with ex.state.cv:
                    self.assertTrue(ex.state.cv.wait_for(
                        lambda: not ex.state.queue_observation_active
                        and getattr(ex.state, 'queue_feedback', None) is not None, timeout=5))
        failures = [event for event in logged if event.get('event') == 'CONTROLLER_STATUS_FAILED']
        self.assertEqual([event['reason'] for event in failures], ['OSError: fixture full'])
        self.assertEqual(ex.state.controller_status_sequence, 2)

    def test_live_standby_checks_stop_markers_off_the_shared_lock(self):
        ex = self.executor(capacity=4, controller_queue_first=True, work_conserving_search=True,
            live_q3_readiness=True, host_eligibility=dict(schema='RPE_Q3_HOST_ELIGIBILITY_V1', jobs={}))
        view = ex.for_method('PR_PAULI')
        ex.state.budgets['PR_PAULI'] = 2
        locked = []
        stop_requested = view._user_stop_requested
        def observed_stop():
            if sys._getframe(1).f_code.co_name == '_fill_standby':
                locked.append(ex.state.cv._is_owned())
            return stop_requested()
        view._user_stop_requested = observed_stop
        def check(executor, request, job, decision, *, publish):
            return dict(decision, eligible_host_ids=['server1'], host_fingerprints={'server1': 'fixture'})
        with patch('trottertracks.rpe_live_q3_readiness.probe', side_effect=check):
            view.prefetch_standby(None, [self.proposal('stop-check-a'), self.proposal('stop-check-b')])
            end = time.monotonic() + 3
            while time.monotonic() < end and ex.store.counts('PR_PAULI') < 2:
                with ex.state.cv:
                    ex.state.cv.wait_for(view._standby_can_fill, timeout=.1)
                view._fill_standby()
        self.assertEqual(ex.store.counts('PR_PAULI'), 2)
        self.assertTrue(locked)
        self.assertNotIn(True, locked)

    def repeated_standby_cycles(self, ex, cycles=3):
        """Offer one standby several times; count only work after the first cycle."""
        view = ex.for_method('PR_PAULI')
        ex.state.budgets['PR_PAULI'] = 8
        proposals = [self.proposal(f'standby-{i}') for i in range(3)]
        for proposal in proposals:
            ex.preparation_dependencies[proposal['configuration_id']] = ['prep-dependency']
        calls = dict(enqueue=0, rows=0)
        events = []
        store_row = ex.store.row
        selector = threading.get_ident()
        def row(job_id):
            # Count the selector's own reads, not asynchronous readiness I/O.
            calls['rows'] += threading.get_ident() == selector
            return store_row(job_id)
        def preparation_result(job_id, **_):
            row(job_id)  # the real dependency check reads the shared ledger
            return dict(status='PREPARATION_COMPLETE')
        enqueue = view._enqueue
        def counted_enqueue(*args, **kwargs):
            calls['enqueue'] += 1
            return enqueue(*args, **kwargs)
        def log(**event):
            events.append(event)
        ex.store.row = row
        view.preparation_result = preparation_result
        view._enqueue = counted_enqueue
        view.log = log
        view.prefetch_standby(None, proposals)
        with ex.state.cv:
            self.assertTrue(ex.state.cv.wait_for(lambda: ex.store.counts('PR_PAULI') == 3, timeout=3))
        first = dict(calls, refills=sum(e['event'] == 'Q3_STANDBY_REFILL' for e in events))
        self.assertGreaterEqual(first['refills'], 1)  # live dry-checks may settle in parts
        self.assertGreater(first['enqueue'], 0)
        for _ in range(cycles):
            view.prefetch_standby(None, proposals)
        self.assertEqual(calls['enqueue'], first['enqueue'])
        self.assertEqual(calls['rows'], first['rows'])
        self.assertEqual(sum(e['event'] == 'Q3_STANDBY_REFILL' for e in events), first['refills'])
        self.assertEqual(sum(e['event'] == 'ENQUEUE' for e in events), 3)
        self.assertEqual(ex.store.counts('PR_PAULI'), 3)
        # A new proposal is still reserved, and only it is reported.
        view.prefetch_standby(None, [*proposals, self.proposal('standby-new')])
        with ex.state.cv:
            self.assertTrue(ex.state.cv.wait_for(lambda: ex.store.counts('PR_PAULI') == 4, timeout=3))
        refills = [e for e in events if e['event'] == 'Q3_STANDBY_REFILL']
        self.assertEqual(len(refills), first['refills'] + 1)
        self.assertEqual(refills[-1]['added'], 1)
        self.assertEqual(calls['enqueue'], first['enqueue'] + 1)

    def test_repeated_standby_skips_existing_tasks_without_ledger_reads(self):
        self.repeated_standby_cycles(self.executor(capacity=8))

    def test_repeated_live_standby_skips_existing_tasks_without_ledger_reads(self):
        ex = self.executor(capacity=8, controller_queue_first=True, work_conserving_search=True,
            live_q3_readiness=True, host_eligibility=dict(schema='RPE_Q3_HOST_ELIGIBILITY_V1', jobs={}))
        def check(executor, request, job, decision, *, publish):
            return dict(decision, eligible_host_ids=['server1'], host_fingerprints={'server1': 'fixture'})
        with patch('trottertracks.rpe_live_q3_readiness.probe', side_effect=check):
            view = ex.for_method('PR_PAULI')
            self.assertTrue(view.live_readiness_pool)
            original = DistributedExecutor._fill_standby
            def settled(self_view):
                # Let the asynchronous dry-checks of the first cycle finish.
                for _ in range(50):
                    original(self_view)
                    if not self_view.standby:
                        return
                    with ex.state.cv:
                        ex.state.cv.wait(.05)
            with patch.object(DistributedExecutor, '_fill_standby', settled):
                self.repeated_standby_cycles(ex)

    def test_unchanged_wait_offer_is_not_rescanned_within_the_interval(self):
        ex = self.executor(capacity=8)
        view = ex.for_method('PR_PAULI')
        proposals = [self.proposal(f'waiting-{i}') for i in range(3)]
        with patch('trottertracks.rpe_optimizer_concurrent.STANDBY_REOFFER_SECONDS', 60.):
            view.prefetch_standby(None, proposals)
            self.assertEqual(ex.store.counts('PR_PAULI'), 3)
            checked = []
            has_task = view._standby_has_task
            view._standby_has_task = lambda proposal: checked.append(proposal['configuration_id']) or has_task(proposal)
            queue = view.standby
            for _ in range(50):
                # A waiting selector rebuilds equal proposals on every wakeup.
                view.prefetch_standby(None, [dict(p, origin=dict(p['origin'])) for p in proposals])
            self.assertIs(view.standby, queue)
            self.assertEqual(checked, [])
            # Once the interval has passed, the same offer is rescanned in full.
            view._last_standby_offer = (0.,) + view._last_standby_offer[1:]
            view.prefetch_standby(None, proposals)
            self.assertIsNot(view.standby, queue)
            self.assertEqual(sorted(checked), sorted(p['configuration_id'] for p in proposals))
            # A changed offer and a demand are never coalesced.
            view.prefetch_standby(None, [*proposals, self.proposal('waiting-new')])
            self.assertEqual(ex.store.counts('PR_PAULI'), 4)
            view.prefetch_standby(self.proposal('demand'), [*proposals, self.proposal('waiting-new')])
            self.assertEqual(ex.store.counts('PR_PAULI'), 5)
        self.assertEqual(ex.store.technical_retry_charges('PR_PAULI'), 0)

    def test_unchanged_wait_offer_still_fills_a_freed_slot(self):
        ex = self.executor(capacity=2)
        view = ex.for_method('PR_PAULI')
        proposals = [self.proposal(f'backlog-{i}') for i in range(6)]
        with patch('trottertracks.rpe_optimizer_concurrent.STANDBY_REOFFER_SECONDS', 60.):
            view.prefetch_standby(None, proposals)
            reserved = ex.store.counts('PR_PAULI')
            self.assertLess(reserved, len(proposals))
            queue = view.standby
            view.prefetch_standby(None, proposals)
            self.assertEqual(ex.store.counts('PR_PAULI'), reserved)
            assignment, = self.poll(ex)['assignments']
            ex.rpc('/v1/complete', self.completion(assignment))
            view.prefetch_standby(None, proposals)
            self.assertIs(view.standby, queue)
            self.assertEqual(ex.store.counts('PR_PAULI'), reserved + 1)

    def test_native_launch_feedback_does_not_wait_for_full_queue_report(self):
        from trottertracks import rpe_local_audit_pilot as Pilot

        local = dict(host_id='local', prefetch_before_poll=True, slots=2, **{
            Pilot.UNIFIED: True, Pilot.PBS_POLICY: dict(job_id='fixture.pbs',
                allocation_dir='/fixture/pbs', memory_bytes=350*Pilot.GIB)})
        ex = self.executor(independent_local_search=True, execution_hosts=['local'], work_conserving_search=True)
        ex.distributed['local_worker'] = local
        task = self.enqueue(ex, 'ready-during-report')
        self.enqueue(ex, 'unchecked-during-report')
        sha = ex.store.row(task.job.name)['request_sha256']
        ex.hosts['local'] = dict(native_readiness=True, resource_report=dict(separate_task_resources=True))
        ex._record_native_readiness({task.job.name: dict(request_sha256=sha,
                           facts=dict(request_sha256=sha), checked_at=time.monotonic())})
        entered, release = threading.Event(), threading.Event()

        def diagnostic(_snapshot):
            entered.set()
            assert release.wait(5)

        with (patch.dict(os.environ, PBS_JOBID='fixture.pbs', RPE_PBS_Q3_ALLOCATION_DIR='/fixture/pbs'),
              patch.object(DistributedExecutor, '_report_queue_snapshot', autospec=True, side_effect=diagnostic),
              patch.object(DistributedExecutor, '_declared_task_cpu', return_value=1)):
            ex._timing_queue()
            try:
                assert entered.wait(3)
                ex._schedule_live_ready_feedback('local')
                with ex.state.cv:
                    assert ex.state.cv.wait_for(lambda: getattr(ex.state, 'live_ready_feedback', None), timeout=3)
                feedback = ex._dispatch_capacity_feedback('local')
                assert [item['job'] for item in feedback['live_headroom_ready']] == [task.job.name]
                assert ex.state.queue_observation_active
                # Revoking a proof must remove demand even if a full report
                # from before the revocation is still available.
                ex._record_native_readiness({task.job.name: dict(request_sha256=sha,
                    facts=None, checked_at=time.monotonic())})
                ex.state.next_live_ready_feedback = 0
                ex._schedule_live_ready_feedback('local')
                with ex.state.cv:
                    assert ex.state.cv.wait_for(lambda: not ex.state.live_ready_feedback_active, timeout=3)
                assert ex._dispatch_capacity_feedback('local')['live_headroom_ready'] == []
            finally:
                release.set()
                with ex.state.cv:
                    assert ex.state.cv.wait_for(lambda: not ex.state.queue_observation_active, timeout=3)

    def test_work_conserving_records_distinct_idle_slot_reasons(self):
        from trottertracks.rpe_preparation_queue import normalize_preparation_request
        from trottertracks.rpe_q3_timing import read_lines
        executor = DistributedExecutor(ROOT, self.run, self.routes, {}, self.problem,
            optimizer_source=self.source, max_concurrent='auto', budgets={'PR_PAULI': 1},
            distributed=dict(port=0, live_ready_refill=True, work_conserving_search=True,
                             host_stage_capabilities={'waiting-host': ['q3'], 'prep-host': ['signal']}))
        self.executors.append(executor)

        def poll(host, observe_only=False):
            # Treat each synthetic change as a separate telemetry sample.
            executor.state.next_queue_timing = 0
            reply = executor.rpc('/v1/poll', dict(host_id=host, source_sha=self.source, slots=1, capacity=1,
                                                observe_only=observe_only))
            with executor.state.cv:
                self.assertTrue(executor.state.cv.wait_for(
                    lambda: not executor.state.queue_observation_active, timeout=2))
            return reply

        poll('waiting-host')
        prep = normalize_preparation_request(dict(route={'kind': 'preparation'}, method='ARTIFICIAL',
            preparation=dict(stage='signal', provider='ARTIFICIAL_SIGNAL', artificial=True,
                source=executor.source_manifest, identity='idle-reason', outputs=['products'],
                command=['@PYTHON@', '@SOURCE@/scripts/artificial_preparation_leaf.py'])))
        executor.submit_preparation(prep, budget=1, approved=True)
        self.assertFalse(poll('waiting-host')['assignments'])
        assignment = poll('prep-host')['assignments'][0]
        executor.rpc('/v1/state', dict(host_id='prep-host', job_id=assignment['job_id'],
                     attempt_id=assignment['attempt_id'], state='RUNNING'))
        poll('waiting-host')
        self.enqueue(executor, 'waits-for-assignment')
        poll('waiting-host', observe_only=True)
        snapshots = read_lines(self.run/'PROGRESS.jsonl')
        reasons = {event.get('hosts', {}).get('waiting-host', {}).get('idle_reason') for event in snapshots}
        self.assertTrue({'CANDIDATE_SHORTAGE', 'PREPARATION_WAIT', 'ELIGIBLE_HOST_SHORTAGE', 'ASSIGNMENT_WAIT'} <= reasons)

    def test_zero_demand_offer_records_idle_reason_when_live_cpu_is_available(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'],
                           live_ready_refill=True, work_conserving_search=True)
        ex.distributed['local_worker'] = {'prefetch_before_poll': True, 'slots': 2}

        def observe(available_cpu, wait_counts=None):
            report = dict(
                feedback=dict(capacity_ready_jobs=0, wait_counts=wait_counts or {}),
                pbs_live_headroom=dict(wait='NO_READY_DEMAND', observed_cpu_cores=10,
                                       available_cpu=available_cpu))
            with patch.object(ex, '_timing_queue'):
                ex.rpc('/v1/poll', dict(host_id='local', source_sha=self.source, slots=0,
                                       capacity=0, resource_report=report))
            ex._report_queue_snapshot()
            snapshots = [json.loads(line) for line in (self.run/'PROGRESS.jsonl').read_text().splitlines()]
            return [row for row in snapshots if row['event'] == 'QUEUE_WAIT_STATE'][-1]['hosts']['local']

        assert observe(2)['idle_reason'] == 'CANDIDATE_SHORTAGE'
        assert observe(2, {'WORKER_READINESS_CHECK_WAIT': 1})['idle_reason'] == 'WORKER_READINESS_CHECK_WAIT'
        assert 'idle_reason' not in observe(0)

    def test_retransmit_after_accept_before_publish_releases_waiter_once(self):
        executor = self.executor()
        task = self.enqueue(executor, 'first')
        assigned = self.poll(executor)['assignments'][0]
        payload = self.completion(assigned)
        with patch.object(executor, '_publish_transfer', side_effect=OSError('ARTIFICIAL publish interruption')):
            with self.assertRaises(OSError):
                executor.rpc('/v1/complete', payload)
        self.assertEqual(executor.store.row(task.job.name)['state'], 'ACCEPTED')
        self.assertFalse(task.event.is_set())
        response = executor.rpc('/v1/complete', payload)
        self.assertEqual(response, dict(ok=True, duplicate=True))
        self.assertTrue(task.event.is_set(), 'Accepted retransmission must release the original waiter')
        self.assertEqual(task.status, 'DONE')
        self.assertEqual(executor.state.active, 0)
        self.assertEqual(executor.state.metrics['finished'], 1)
        executor.rpc('/v1/complete', payload)
        self.assertEqual(executor.state.metrics['finished'], 1)

    def test_scaled_completion_arriving_before_registration_is_reoffered_once(self):
        executor = self.executor()
        view = executor.for_method('PR_PAULI')
        proposal = dict(self.proposal('early'), origin=dict(kind=S.RULE, M=1))
        task = view._enqueue(proposal, demand=True)
        assignment, = self.poll(executor)['assignments']
        receipt = self.completion(assignment)
        executor.rpc('/v1/complete', receipt)

        self.assertEqual(list(view.read_scaled_completions(lambda key: None)), [])
        self.assertFalse(view.scaled_completion_pending())
        view.refresh_scaled_completions({'other'})
        self.assertFalse(view.scaled_completion_pending())
        view.refresh_scaled_completions({'early'})
        accepted, = view.read_scaled_completions(lambda key: proposal)
        self.assertEqual(accepted[0][0], 'early')
        self.assertIsNotNone(executor.store.row(task.job.name)['adopted_epoch'])
        executor.rpc('/v1/complete', receipt)
        view.refresh_scaled_completions({'early'})
        self.assertEqual(list(view.read_scaled_completions(lambda key: proposal)), [])

    def test_adopted_task_keeps_its_entry_but_releases_copied_context(self):
        executor = self.executor()
        view = executor.for_method('PR_PAULI')
        proposal = dict(self.proposal('released'), origin=dict(kind=S.RULE, M=1))
        task = view._enqueue(proposal, demand=True)
        self.assertIsNot(task.view, view)  # a per-task copy of the executor
        assignment, = self.poll(executor)['assignments']
        executor.rpc('/v1/complete', self.completion(assignment))
        row = executor.store.row(task.job.name)
        live_checks = executor.eligibility_policy_cache.setdefault('live_checks', {})
        live_checks[(task.job.name, row['request_sha256'])] = (0., frozenset(), {})
        live_checks[('other-job', row['request_sha256'])] = (0., frozenset(), {})
        task.q3_timing_input = (dict(route=task.rule), None)
        kind = task.rule['kind']
        self.assertGreater(len(task.rule), 1)

        accepted, = view.read_scaled_completions(lambda key: proposal)
        self.assertIsNotNone(executor.store.row(task.job.name)['adopted_epoch'])
        self.assertIs(executor.state.tasks[task.job], task)
        self.assertEqual(task.status, 'DONE')
        self.assertTrue(task.event.is_set())
        self.assertEqual(task.rule, {'kind': kind})
        self.assertIs(task.view, view)
        self.assertFalse(hasattr(task, 'q3_timing_input'))
        self.assertNotIn((task.job.name, row['request_sha256']), live_checks)
        self.assertIn(('other-job', row['request_sha256']), live_checks)
        # Lookups of the adopted owner behave as before the release.
        self.assertIs(view._enqueue(proposal, demand=True), task)
        self.assertTrue(view._standby_has_task(proposal))
        again = view.answer(proposal)
        self.assertEqual((again['status'], again['MSE_lower'], again['MSE_upper']),
                         (accepted[1]['status'], accepted[1]['MSE_lower'], accepted[1]['MSE_upper']))
        self.assertEqual(executor.store.counts('PR_PAULI'), 1)
        self.assertEqual(executor.metrics()['new_real_route_launches'],
                         int(kind not in ('artificial', 'preparation')))

    def test_resume_adopted_scaled_history_before_standby_and_late_registration(self):
        first=self.executor()
        proposal=dict(self.proposal('early'),origin=dict(kind=S.RULE,M=1))
        view=first.for_method('PR_PAULI')
        task=view._enqueue(proposal,demand=True)
        assignment,=self.poll(first)['assignments']
        first.rpc('/v1/complete',self.completion(assignment))
        answer=view.answer(proposal)
        adoption=first.store.row(task.job.name)['adopted_epoch']
        self.assertIsNotNone(adoption)
        self.close_one(first)
        resumed=self.executor()
        view=resumed.for_method('PR_PAULI');view.q3_time_priority=True
        view.recover_scaled_completions()
        self.assertEqual(list(view.read_scaled_completions(lambda key:None)),[])
        view.refresh_scaled_completions({'early'})
        result,=view.read_scaled_completions(lambda key:proposal)
        self.assertEqual(result[1]['MSE_upper'],answer['MSE_upper'])
        self.assertEqual(result[1]['calls'],0)
        self.assertEqual(resumed.store.row(task.job.name)['adopted_epoch'],adoption)
        self.assertEqual(resumed.store.counts('PR_PAULI'),1)
        # Next selector wave gets the exact same already adopted result.
        view.recover_scaled_completions()
        with patch.object(O.Executor,'ingest',side_effect=AssertionError('unchanged raw result reread')):
            again,=view.read_scaled_completions(lambda key:proposal)
        self.assertEqual(again,result)
        # Later waves of this process reuse the check bound to the queue row
        # identity and the current route. They read no job files.
        view.recover_scaled_completions()
        with patch.object(O,'load_json',side_effect=AssertionError('adopted request reread')), \
                patch.object(view,'same_route',side_effect=AssertionError('adopted route rechecked')):
            third,=view.read_scaled_completions(lambda key:proposal)
        self.assertEqual(third,result)
        # A proposal that differs from the checked one takes the full check.
        view.recover_scaled_completions()
        self.assertEqual(list(view.read_scaled_completions(
            lambda key:dict(proposal,cost=proposal['cost']+1))),[])
        # A changed queue identity takes the full check again.
        view.state.scaled_replay_memo[task.job]['identity']=('changed',)
        view.recover_scaled_completions()
        with patch.object(O,'load_json',wraps=O.load_json) as load:
            fourth,=view.read_scaled_completions(lambda key:proposal)
        self.assertTrue(load.called)
        self.assertEqual(fourth,result)
        # A new controller process checks the job files again.
        view.state.scaled_replay_memo.clear()
        request_path=task.job/'REQUEST.json';original=request_path.read_bytes()
        document=json.loads(original);document['cost']={'numerator':9,'denominator':1}
        request_path.write_text(json.dumps(document))
        view.recover_scaled_completions()
        self.assertEqual(list(view.read_scaled_completions(lambda key:proposal)),[])
        request_path.write_bytes(original)
        # Missing raw evidence follows the existing adopted-summary gate.
        view.state.scaled_replay_memo.clear()
        (task.job/'OUTCOME.json').unlink()
        view.recover_scaled_completions()
        restored,=view.read_scaled_completions(lambda key:proposal)
        self.assertEqual(restored[1]['source'],'ACCEPTED_CENTRAL_SUMMARY')
        self.assertEqual(restored[1]['calls'],0)
        self.assertEqual(resumed.store.row(task.job.name)['adopted_epoch'],adoption)

    def test_numeric_replay_survives_ready_route_copy_and_reclassifies_without_io(self):
        from trottertracks.rpe_preparation_round import install_ready_candidates

        proposals, jobs = self._seed_selector_replay_index(('a', 'b'))
        ex = self.executor()
        first = ex.for_method('PR_PAULI')
        first.q3_time_priority = True
        first.recover_scaled_completions()
        original = list(first.read_scaled_completions(proposals.get))
        self.assertEqual(len(original), 2)
        adopted = [ex.store.row(j.name)['adopted_epoch'] for j in jobs]
        view = ex.for_method('PR_PAULI')
        view.q3_time_priority = view.exploratory_cost = True
        installed, deferred = install_ready_candidates(view, view.method,
            [dict(configuration_id=c) for c in ('a', 'b')], ex.routes, ex.expected)
        self.assertEqual((len(installed), deferred), (2, []))
        self.assertIsNot(view.route('a'), first.route('a'))
        self.assertNotIn('status', ex.state.scaled_replay_memo[jobs[0]]['evidence'])
        with patch.object(O, 'load_json', side_effect=AssertionError('reopened request/return')), \
                patch.object(O, 'job_outcome', side_effect=AssertionError('reopened outcome')), \
                patch.object(view, 'same_route', side_effect=AssertionError('revalidated job')):
            view.recover_scaled_completions()
            self.assertEqual(list(view.read_scaled_completions(lambda key: None)), [])
            view.refresh_scaled_completions({'a', 'b'})
            self.assertEqual(list(view.read_scaled_completions(proposals.get)), original)
            for price in (5, 7):
                view.recover_scaled_completions()
                rows = list(view.read_scaled_completions(lambda k: dict(proposals[k], cost=Fraction(price))))
                self.assertEqual(rows, original)
                for key, evidence in rows:
                    self.assertEqual(S._classification(evidence, Fraction(1, 500)), O.PASS)
                    self.assertEqual(S._classification(evidence, Fraction(1, 501)), O.FAIL)
                    self.assertEqual(evidence['calls'], 0)
        # A changed effective route invalidates only that configuration,
        # even when the route object is mutated in place.
        view.route('a')['artificial'] = dict(view.route('a')['artificial'], scale='2/1000')
        view.recover_scaled_completions()
        with patch.object(O, 'load_json', wraps=O.load_json) as load:
            remaining = list(view.read_scaled_completions(proposals.get))
        self.assertEqual([key[0] for key, _ in remaining], ['b'])
        self.assertEqual({args.args[0].parent for args in load.call_args_list}, {jobs[0]})
        self.assertEqual([ex.store.row(j.name)['adopted_epoch'] for j in jobs], adopted)

    def test_numeric_replay_binds_hchain_inputs_and_pinned_evaluator(self):
        from trottertracks.rpe_preparation_artifacts import HCHAIN_CAS_INPUTS

        view = self.executor().for_method('PR_DF')
        cid = 'df'
        rule = dict(kind='hchain_scoped_q3', configuration_ids=[cid], view_commit='a'*40,
                    input_storage=HCHAIN_CAS_INPUTS, price_independent=True, interpreter='/first/python',
                    configurations={cid: dict(configuration=dict(sha256='c'*64), signal_packet=dict(sha256='b'*64))})
        view.routes = {view.method: O.snapshot_q3_routes([rule])}
        view.expected = {cid: dict(M=1)}
        proposal = dict(self.proposal(cid), origin=dict(kind=S.RULE))
        key = cid, proposal['vector']
        job = view.job_dir(proposal)
        request = dict(N_X=[1,1], N_Y=[1,1], origin=proposal['origin'], cost=O.enc(proposal['cost']))
        replay = dict(configuration_id=cid, request_sha256='d'*64, completion_sha256='e'*64,
                      attempt_id='first', outcome_status='INCONCLUSIVE')
        evidence = dict(status='INCONCLUSIVE', MSE_lower=Fraction(0), MSE_upper=Fraction(1, 2**4000))
        view._remember_replay(job, replay, proposal, request, evidence)
        view.routes = deepcopy(view.routes)
        view.route(cid)['interpreter'] = '/second/python'
        lookup = lambda: view._remembered_replay(job, replay, {key: proposal}.get)
        self.assertEqual(lookup()[1]['MSE_upper'], evidence['MSE_upper'])
        for fields, change in ((view.expected[cid], dict(M=2)), (view.route(cid), dict(view_commit='f'*40)),
                               (view.route(cid)['configurations'][cid]['signal_packet'], dict(sha256='0'*64)),
                               (replay, dict(request_sha256='1'*64)), (replay, dict(attempt_id='second'))):
            with patch.dict(fields, change):
                self.assertIsNone(lookup())
        self.assertIsNotNone(lookup())

    def test_new_adoption_seeds_registration_without_second_read(self):
        ex = self.executor()
        view = ex.for_method('PR_PAULI')
        view.q3_time_priority = True
        view.recover_scaled_completions(by_registration=True)
        proposal = dict(self.proposal('streamed'), origin=dict(kind=S.RULE, M=1))
        task = view._enqueue(proposal, demand=True)
        assignment, = self.poll(ex)['assignments']
        ex.rpc('/v1/complete', self.completion(assignment))
        (_, live), = view.read_scaled_completions(lambda key: proposal)
        self.assertEqual(live['calls'], 1)
        epoch = ex.store.row(task.job.name)['adopted_epoch']
        with patch.object(ex.store, 'adopted_scaled_results_for_jobs', side_effect=AssertionError('ledger reread')), \
                patch.object(O, 'load_json', side_effect=AssertionError('job reread')):
            view.refresh_scaled_completions({'streamed'}, proposals=[proposal])
            (_, again), = view.read_scaled_completions(lambda key: proposal)
        self.assertEqual(again, dict(live, calls=0, same_run_adopted_history=True))
        self.assertEqual(ex.store.row(task.job.name)['adopted_epoch'], epoch)
        self.assertEqual(ex.store.counts('PR_PAULI'), 1)

    def test_selector_replay_decisions_match_cold_warm_and_resume(self):
        proposals, _ = self._seed_selector_replay_index(('candidate',))
        def select(view, price):
            view.q3_time_priority = view.exploratory_cost = True
            view.recover_scaled_completions()
            candidate = dict(configuration_id='candidate', name='candidate', method=view.method, ready=True,
                             needs=[], key={}, M=1, prices=[Fraction(price)]*4)
            search = dict(exploratory_cost=True, scaled_shots=dict(M=[1], compare_paper=False,
                          grid=dict(min_k=-5, max_k=0, divisor=1)))
            offered = []
            def backend(row):
                offered.append((row['configuration_id'], row['vector']))
                return dict(status=O.PASS, MSE_lower=Fraction(0), MSE_upper=Fraction(0),
                            source='ARTIFICIAL', calls=1)
            knowledge = {}
            result = S.run(view.method, [candidate], knowledge, SimpleNamespace(answer=backend), search,
                           Fraction(S.EPSILON)**2, None, read_completed=view.read_scaled_completions)
            key, = proposals
            self.assertEqual(knowledge[key]['status'], O.FAIL)
            self.assertEqual(knowledge[key]['cost'], 4*price)
            self.assertTrue(offered)
            self.assertNotIn(key, offered)
            return offered, knowledge, result['by_configuration'], result['stop_reason'], result['new_calls']
        ex = self.executor()
        view = ex.for_method('PR_PAULI')
        cold = select(view, 1)
        view.routes = deepcopy(view.routes)
        with patch.object(O, 'load_json', side_effect=AssertionError('reopened job')):
            self.assertEqual(cold, select(view, 1))
            repriced = select(view, 3)
        self.close_one(ex)
        successor = self.executor().for_method('PR_PAULI')
        self.assertEqual(repriced, select(successor, 3))

    def _seed_selector_replay_index(self, names):
        first = self.executor()
        first.enable_selector_replay_index('fixed-plan-sha')
        view = first.for_method('PR_PAULI')
        proposals = {}
        jobs = []
        for name in names:
            proposal = dict(self.proposal(name), origin=dict(kind=S.RULE, M=1))
            task = view._enqueue(proposal, demand=True)
            assignment, = self.poll(first)['assignments']
            first.rpc('/v1/complete', self.completion(assignment))
            view.answer(proposal)
            key = proposal['configuration_id'], proposal['vector']
            proposals[key] = proposal
            jobs.append(task.job)
        self.close_one(first)
        return proposals, jobs

    def _selector_replay_successor(self, plan='fixed-plan-sha'):
        executor = self.executor()
        executor.enable_selector_replay_index(plan)
        view = executor.for_method('PR_PAULI')
        view.q3_time_priority = True
        view.recover_scaled_completions()
        return executor, view

    def test_staged_replay_loads_only_registered_candidates_with_or_without_index(self):
        proposals, jobs = self._seed_selector_replay_index(('earlier','later','last'))
        before = []
        for indexed in (False, True):
            executor = self.executor()
            if indexed:
                executor.enable_selector_replay_index('fixed-plan-sha')
            view = executor.for_method('PR_PAULI')
            view.q3_time_priority = True
            view.recover_scaled_completions(by_registration=True)
            self.assertFalse(view.scaled_completion_pending())
            adopted_before = [executor.store.row(job.name)['adopted_epoch'] for job in jobs]
            observed = []
            for cid in ('earlier', 'later'):
                proposal, = [p for (candidate,_), p in proposals.items() if candidate == cid]
                view.selection_allocation_owner_batch([(cid, [proposal['vector']], view.route(cid))],
                                                      for_registration=True)
                with patch.object(view, '_allocation_job_dir', side_effect=AssertionError('recomputed job path')):
                    view.refresh_scaled_completions({cid}, proposals=[proposal])
                batch = list(view.read_scaled_completions(proposals.get))
                self.assertEqual([key[0] for key,_ in batch], [cid])
                observed.extend(batch)
            if indexed:
                executor.verify_selector_replay_index()
                self.assertEqual(len(executor.state.selector_replay_index.scheduled), 2)
            self.assertEqual([executor.store.row(job.name)['adopted_epoch'] for job in jobs], adopted_before)
            self.assertEqual(executor.store.counts('PR_PAULI'), 3)
            self.close_one(executor)
            if indexed:
                self.assertEqual(observed, before)
            else:
                before = observed
        # The last receipt was still in the ledger after both handoffs.
        successor, view = self._selector_replay_successor()
        self.assertEqual([key[0] for key,_ in view.read_scaled_completions(proposals.get)],
                         ['earlier','later','last'])

    def test_generation_checkpoint_replays_adopted_result_and_execution_hold(self):
        from rpe_hchain_async_report import method_state
        from trottertracks.rpe_saved_report import write_resume_checkpoint
        proposals, jobs = self._seed_selector_replay_index(('accepted',))
        hold = dict(configuration_id='independent-hold', method='PR_PAULI',
                    status='UNKNOWN', reason='FIXTURE_HOLD', job='fixture')
        state = method_state({'PR_PAULI': dict(stop_reason='UNRESOLVED_SCALED_SCOPE',
                                               execution_holds=[hold])})
        write_resume_checkpoint(self.run/'ROUND_RESULT.json','handoff',state,phase='STOPPED')
        # No full result exists. The successor must use the durable ledger.
        self.assertFalse((self.run/'ROUND_RESULT.json').exists())
        successor, view = self._selector_replay_successor()
        self.assertEqual(successor.execution_holds['PR_PAULI']['independent-hold'], hold)
        before = successor.store.row(jobs[0].name)['adopted_epoch']
        self.assertIsNotNone(before)
        answers = dict(view.read_scaled_completions(proposals.get))
        answer, = answers.values()
        self.assertEqual(answer['status'], O.PASS)
        self.assertEqual(answer['MSE_upper'], Fraction(1,500))
        self.assertEqual(answer['calls'], 0)
        successor.verify_selector_replay_index()
        self.assertEqual(successor.store.row(jobs[0].name)['adopted_epoch'], before)
        self.assertEqual(successor.store.counts('PR_PAULI'), 1)

    def test_disk_selector_first_build_does_not_decode_unregistered_raw_outcomes(self):
        proposals, jobs = self._seed_selector_replay_index(('not-ready-yet', 'ready-now'))
        # A different fixture namespace has no on-disk answers yet, as on the
        # first index build. The actual accepted queue rows are unchanged.
        executor, view = self._selector_replay_successor(plan='first-build')
        before = [executor.store.row(job.name)['adopted_epoch'] for job in jobs]
        ready = {key: proposal for key, proposal in proposals.items()
                 if key[0] == 'ready-now'}
        with patch.object(O, 'job_outcome', wraps=O.job_outcome) as decoded:
            restored = list(view.read_scaled_completions(ready.get))
            self.assertEqual([key[0] for key, _ in restored], ['ready-now'])
            self.assertEqual({call.args[0] for call in decoded.call_args_list}, {jobs[1]})
            decoded.reset_mock()
            # The unmatched raw result is not decoded until its own input
            # registration, and keeps its original adoption and zero charge.
            view.refresh_scaled_completions({'not-ready-yet'})
            later = list(view.read_scaled_completions(proposals.get))
            self.assertEqual([key[0] for key, _ in later], ['not-ready-yet'])
            self.assertEqual({call.args[0] for call in decoded.call_args_list}, {jobs[0]})
            self.assertTrue(all(answer['calls'] == 0 for _, answer in restored+later))
        self.assertEqual([executor.store.row(job.name)['adopted_epoch'] for job in jobs], before)
        executor.verify_selector_replay_index()

    def test_disk_selector_replay_mixed_hits_torn_tail_and_rollover(self):
        proposals, jobs = self._seed_selector_replay_index(('index-one', 'index-two', 'index-three'))
        path, = (self.run/'distributed/Q3_SELECTOR_INDEX').glob('PR_PAULI.v2.*.jsonl')
        self.assertTrue(path.is_file())
        lines = path.read_bytes().splitlines()
        # Keep the first valid row, corrupt the second identity and tear the third.
        entries = [json.loads(line) for line in lines if b'"entry"' in line]
        self.assertEqual(len(entries), 3)
        entries[1]['entry']['identity'][0] = 'other-request'
        from trottertracks.rpe_q3_store import digest
        entries[1]['sha256'] = digest(entries[1]['entry'])
        with path.open('wb') as stream:
            for entry in entries[:2]:
                stream.write(json.dumps(entry).encode()+b'\n')
            stream.write(b'{"entry":')
        executor, view = self._selector_replay_successor()
        before = [executor.store.row(job.name)['adopted_epoch'] for job in jobs]
        # A rollover before registration defers exactly the existing inbox.
        view._controller_rollover_part = self.run
        marker = self.run/'STOP_REQUESTED.json'
        marker.write_text(json.dumps(dict(reason='PBS_BLOCK_HANDOFF', controller_rollover=dict(protocol=1))))
        self.assertEqual(list(view.read_scaled_completions(proposals.get)), [])
        marker.unlink()
        view.recover_scaled_completions()
        with patch.object(view, 'take_count', wraps=view.take_count) as counted:
            actual = list(view.read_scaled_completions(proposals.get))
            self.assertEqual(counted.call_count, 0)
        index = executor.state.selector_replay_index
        executor.verify_selector_replay_index()
        self.assertEqual(len(index.scheduled), 1)
        self.assertEqual([executor.store.row(job.name)['adopted_epoch'] for job in jobs], before)
        self.assertEqual([a['calls'] for _, a in actual], [0, 0, 0])
        self.close_one(executor)
        # Rebuilt records survive the torn tail and preserve full yield order.
        warm, view = self._selector_replay_successor()
        self.assertEqual(list(view.read_scaled_completions(proposals.get)), actual)
        warm.verify_selector_replay_index()
        self.assertEqual(len(warm.state.selector_replay_index.scheduled), 2)
        self.close_one(warm)
        cold, view = self._selector_replay_successor(plan='different-plan')
        self.assertEqual(list(view.read_scaled_completions(proposals.get)), actual)
        cold.verify_selector_replay_index()
        self.assertEqual(len(cold.state.selector_replay_index.scheduled), 0)
        self.close_one(cold)
        with patch('trottertracks.rpe_selector_replay_index.VERSION', 3):
            versioned, view = self._selector_replay_successor()
            self.assertEqual(list(view.read_scaled_completions(proposals.get)), actual)
            versioned.verify_selector_replay_index()
            self.assertEqual(len(versioned.state.selector_replay_index.scheduled), 0)
            self.close_one(versioned)
        plain = self.executor()
        view = plain.for_method('PR_PAULI')
        view.q3_time_priority = True
        view.recover_scaled_completions()
        self.assertEqual(list(view.read_scaled_completions(proposals.get)), actual)
        restored = [json.loads(line) for line in (self.run/'PROGRESS.jsonl').read_text().splitlines()
                    if 'Q3_ADOPTED_HISTORY_RESTORED' in line]
        self.assertEqual([(r['restored'], r['adopted'], r['offered']) for r in restored[-5:]],
                         [(3, 0, 3)]*5)

    def test_disk_selector_replay_corrupt_payload_is_local_miss_and_rebuilt(self):
        proposals, jobs = self._seed_selector_replay_index(('payload-one', 'payload-two'))
        directory = self.run/'distributed/Q3_SELECTOR_INDEX'
        records = [json.loads(line)['entry'] for line in
                   next(directory.glob('PR_PAULI.v2.*.jsonl')).read_text().splitlines() if '"entry"' in line]
        record = next(r for r in records if r['job'] == jobs[0].name)
        path, = directory.glob('PR_PAULI.v2.*.answers.zlib')
        with path.open('r+b') as stream:
            stream.seek(record['payload']['offset'])
            byte = stream.read(1)
            stream.seek(record['payload']['offset'])
            stream.write(bytes([byte[0] ^ 1]))
        ex, view = self._selector_replay_successor()
        actual = list(view.read_scaled_completions(proposals.get))
        ex.verify_selector_replay_index()
        self.assertEqual(len(actual), 2)
        self.assertEqual(len(ex.state.selector_replay_index.scheduled), 1)
        self.close_one(ex)
        warm, view = self._selector_replay_successor()
        self.assertEqual(list(view.read_scaled_completions(proposals.get)), actual)
        warm.verify_selector_replay_index()
        self.assertEqual(len(warm.state.selector_replay_index.scheduled), 1)
        self.close_one(warm)
        again, view = self._selector_replay_successor()
        self.assertEqual(list(view.read_scaled_completions(proposals.get)), actual)
        again.verify_selector_replay_index()
        self.assertEqual(len(again.state.selector_replay_index.scheduled), 0)

    def test_disk_selector_replay_restores_pending_audit_after_exit(self):
        proposals, _ = self._seed_selector_replay_index(('pending-audit',))
        ex, view = self._selector_replay_successor()
        index = ex.state.selector_replay_index
        self.assertEqual(len(list(view.read_scaled_completions(proposals.get))), 1)
        pending_bytes = index.pending_path.read_bytes()
        for future in index.pending:
            future.result()
        self.close_one(ex)
        self.assertFalse(index.pending_path.exists())
        # A killed controller leaves the same already flushed references.
        index.pending_path.write_bytes(pending_bytes+b'{"torn":')
        successor, _ = self._selector_replay_successor()
        successor.verify_selector_replay_index()
        self.assertEqual(len(successor.state.selector_replay_index.scheduled), 0)
        self.assertFalse(index.pending_path.exists())

    def test_disk_selector_replay_preserves_unmatched_before_receipt_check(self):
        proposals, jobs = self._seed_selector_replay_index(('unmatched-index',))
        receipt = jobs[0]/'PROCESS_RETURN.json'
        original = receipt.read_bytes()
        executor, view = self._selector_replay_successor()
        receipt.unlink()
        self.assertEqual(list(view.read_scaled_completions(lambda key: None)), [])
        self.assertEqual(view.state.unmatched_scaled_completions[view.method],
                         {jobs[0]: 'unmatched-index'})
        self.assertFalse(view.pending_scaled_registration())
        receipt.write_bytes(original)
        view.refresh_scaled_completions({'unmatched-index'})
        answers = list(view.read_scaled_completions(proposals.get))
        self.assertEqual(len(answers), 1)
        executor.verify_selector_replay_index()

    def test_disk_selector_replay_explicit_version_without_source_fingerprint(self):
        proposals, _ = self._seed_selector_replay_index(('no-fingerprint',))
        with patch('inspect.getsource', side_effect=OSError('unavailable source')):
            successor, view = self._selector_replay_successor()
        self.assertTrue(successor.state.selector_replay_index.cache_available)
        self.assertEqual(len(list(view.read_scaled_completions(proposals.get))), 1)
        successor.verify_selector_replay_index()
        self.assertEqual(len(successor.state.selector_replay_index.scheduled), 1)
        self.close_one(successor)
        with patch('trottertracks.rpe_selector_replay_index.ANSWER_VERSION', 2):
            changed, view = self._selector_replay_successor()
            self.assertEqual(len(list(view.read_scaled_completions(proposals.get))), 1)
            changed.verify_selector_replay_index()
            self.assertEqual(len(changed.state.selector_replay_index.scheduled), 0)

    def test_disk_selector_replay_corrupt_published_audit_line_disables_only_index(self):
        proposals, _ = self._seed_selector_replay_index(('corrupt-audit',))
        ex, view = self._selector_replay_successor()
        self.assertEqual(len(list(view.read_scaled_completions(proposals.get))), 1)
        index = ex.state.selector_replay_index
        pending_bytes = index.pending_path.read_bytes()
        self.close_one(ex)
        index.pending_path.write_bytes(pending_bytes+b'{invalid}\n')
        successor = self.executor()
        successor.enable_selector_replay_index('fixed-plan-sha')
        successor.verify_selector_replay_index()
        self.assertTrue(index.pending_path.exists())
        self.assertTrue(successor.state.selector_replay_index.disabled)
        self.assertIsNone(successor.state.failure)
        self.assertFalse((self.run/'STOP_REQUESTED.json').exists())

    def test_disk_selector_replay_keeps_new_completion_adoption_once(self):
        proposals, jobs = self._seed_selector_replay_index(('previous-answer',))
        current = self.executor()
        view = current.for_method('PR_PAULI')
        proposal = dict(self.proposal('new-answer'), origin=dict(kind=S.RULE, M=1))
        task = view._enqueue(proposal, demand=True)
        assignment, = self.poll(current)['assignments']
        current.rpc('/v1/complete', self.completion(assignment))
        self.assertIsNone(current.store.row(task.job.name)['adopted_epoch'])
        self.close_one(current)
        proposals[('new-answer', proposal['vector'])] = proposal
        ex, view = self._selector_replay_successor()
        with patch.object(view, 'take_count', wraps=view.take_count) as counted:
            outputs = list(view.read_scaled_completions(proposals.get))
        ex.verify_selector_replay_index()
        self.assertEqual([key[0] for key, _ in outputs], ['new-answer', 'previous-answer'])
        self.assertEqual(counted.call_count, 1)
        self.assertEqual(ex.store.counts('PR_PAULI'), 2)
        self.assertIsNotNone(ex.store.row(task.job.name)['adopted_epoch'])
        self.assertEqual(len(ex.state.selector_replay_index.scheduled), 1)

    def test_disk_selector_replay_failure_during_finish_is_a_failed_exit(self):
        proposals, jobs = self._seed_selector_replay_index(('handoff-audit',))
        path = jobs[0]/'OUTCOME.json'
        outcome = json.loads(path.read_text())
        outcome['MSE_upper'] = dict(numerator=9, denominator=1)
        path.write_text(json.dumps(outcome))
        ex, view = self._selector_replay_successor()
        list(view.read_scaled_completions(proposals.get))
        for future in ex.state.selector_replay_index.pending:
            future.result()
        with self.assertRaisesRegex(RuntimeError, 'review required'):
            self.close_one(ex)
        self.assertTrue(ex.state.driver.closed)

    def test_disk_selector_replay_missing_raw_uses_accepted_summary(self):
        proposals, jobs = self._seed_selector_replay_index(('index-present', 'index-removed'))
        (jobs[1]/'OUTCOME.json').unlink()
        ex, view = self._selector_replay_successor()
        answers = dict(view.read_scaled_completions(proposals.get))
        ex.verify_selector_replay_index()
        self.assertEqual(len(ex.state.selector_replay_index.scheduled), 1)
        self.assertEqual(answers[('index-removed', self.proposal('index-removed')['vector'])]['source'],
                         'ACCEPTED_CENTRAL_SUMMARY')

    def _replay_audit_batch_with_changed_answer(self, *, replaced):
        proposals, jobs = self._seed_selector_replay_index(('changed', 'same', 'other'))
        path = jobs[0]/'OUTCOME.json'
        outcome = json.loads(path.read_text())
        outcome['MSE_upper'] = dict(numerator=9, denominator=1)
        path.write_text(json.dumps(outcome))
        ex, view = self._selector_replay_successor()
        index = ex.state.selector_replay_index
        snapshots = []
        original = ex.store.replay_audit_rows

        def snapshot(ids):
            rows = original(ids)
            snapshots.append(set(rows))
            if replaced and len(snapshots) == 2:
                rows[jobs[0].name]['attempt_id'] = 'new-owner'
            return rows

        # Collect the three references before the single audit lane runs.
        gate = threading.Event()
        index.pool.submit(gate.wait, 5)
        with patch.object(ex.store, 'replay_audit_rows', snapshot):
            try:
                self.assertEqual(len(list(view.read_scaled_completions(proposals.get))), 3)
            finally:
                gate.set()
            if replaced:
                ex.verify_selector_replay_index()
                self.assertFalse(index.disabled)
                self.assertNotIn((view.method, jobs[0].name), index.references)
                self.assertEqual(len(index.verified), 2)
                self.assertFalse((self.run/'STOP_REQUESTED.json').exists())
            else:
                with self.assertRaisesRegex(RuntimeError, 'review required'):
                    ex.verify_selector_replay_index()
                self.assertTrue((self.run/'STOP_REQUESTED.json').exists())
            self.assertEqual(snapshots, [{job.name for job in jobs}]*2)
        self.close_one(ex)

    def test_disk_selector_replay_batch_stops_decoding_at_handoff(self):
        proposals, jobs = self._seed_selector_replay_index(('handoff-a', 'handoff-b', 'handoff-c'))
        ex, view = self._selector_replay_successor()
        index = ex.state.selector_replay_index
        gate = threading.Event()
        index.pool.submit(gate.wait, 5)
        decoded = []
        read = index._read_reference
        def decode(ref):
            decoded.append(ref['job'])
            index._closing.set()
            return read(ref)
        with patch.object(index, '_read_reference', decode):
            try:
                self.assertEqual(len(list(view.read_scaled_completions(proposals.get))), len(jobs))
            finally:
                gate.set()
            for future in index.pending:
                future.result(timeout=5)
        self.assertEqual(len(decoded), 1)
        self.assertTrue(index.pending_path.exists())
        self.assertTrue(index._interrupted)
        self.close_one(ex)
        successor, _ = self._selector_replay_successor()
        successor.verify_selector_replay_index()
        restored = successor.state.selector_replay_index
        self.assertEqual(len(restored.verified), len(jobs))
        self.assertFalse(restored.pending_path.exists())
        self.close_one(successor)

    def test_disk_selector_replay_batch_changed_identity_is_only_a_miss(self):
        self._replay_audit_batch_with_changed_answer(replaced=True)

    def test_disk_selector_replay_batch_same_identity_still_stops(self):
        self._replay_audit_batch_with_changed_answer(replaced=False)

    def test_disk_selector_replay_mismatch_stops_and_disables_run(self):
        proposals, jobs = self._seed_selector_replay_index(('index-mismatch',))
        path = jobs[0]/'OUTCOME.json'
        outcome = json.loads(path.read_text())
        outcome['MSE_upper'] = dict(numerator=9, denominator=1)
        path.write_text(json.dumps(outcome))
        ex, view = self._selector_replay_successor()
        list(view.read_scaled_completions(proposals.get))
        with self.assertRaisesRegex(RuntimeError, 'review required'):
            ex.verify_selector_replay_index()
        self.assertIsNotNone(ex.state.failure)
        failure = json.loads((self.run/'Q3_SELECTOR_INDEX_FAILED.json').read_text())
        self.assertEqual(failure['job'], jobs[0].name)
        self.assertEqual(failure['configuration'], 'index-mismatch')
        self.assertTrue(ex.state.selector_replay_index.disabled)
        self.assertEqual(json.loads((self.run/'STOP_REQUESTED.json').read_text())['reason'],
                         'Q3_SELECTOR_REPLAY_INDEX_MISMATCH')
        self.assertIn('Q3_SELECTOR_REPLAY_INDEX_MISMATCH', (self.run/'PROGRESS.jsonl').read_text())
        self.close_one(ex)
        next_ex, _ = self._selector_replay_successor()
        self.assertTrue(next_ex.state.selector_replay_index.disabled)

    def test_resume_trusts_adopted_q3_publication_without_walking_it(self):
        first=self.executor()
        proposal=self.proposal('adopted-publication')
        task=self.enqueue(first,'adopted-publication')
        first.rpc('/v1/complete',self.completion(self.poll(first)['assignments'][0]))
        unadopted=self.enqueue(first,'accepted-unadopted')
        first.rpc('/v1/complete',self.completion(self.poll(first)['assignments'][0]))
        first.for_method('PR_PAULI').answer(proposal)
        self.assertIsNotNone(first.store.row(task.job.name)['adopted_epoch'])
        self.assertIsNone(first.store.row(unadopted.job.name)['adopted_epoch'])
        self.close_one(first)
        published=[]
        original=DistributedExecutor._publish_transfer
        def observed(executor,row,**kwargs):
            published.append(row['job_id'])
            return original(executor,row,**kwargs)
        with patch.object(DistributedExecutor,'_publish_transfer',observed):
            resumed=self.executor()
        self.assertEqual(published,[unadopted.job.name])
        again=resumed.for_method('PR_PAULI').answer(proposal)
        self.assertEqual(again['status'],O.PASS)
        self.assertEqual(again['calls'],0)

    def test_resume_adopted_summary_without_original_transfer(self):
        import shutil
        first=self.executor(); task=self.enqueue(first,'summary-only')
        assignment,=self.poll(first)['assignments']
        first.rpc('/v1/complete',self.completion(assignment))
        view=first.for_method('PR_PAULI');proposal=self.proposal('summary-only')
        answer=view.answer(proposal)
        self.assertEqual(answer['status'],O.PASS)
        self.assertIsNotNone(first.store.row(task.job.name)['adopted_epoch'])
        # Simulate unavailable original result/transfer in an artificial run.
        self.close_one(first)
        (task.job/'OUTCOME.json').unlink()
        shutil.rmtree(self.run/'distributed/transfers'/task.job.name/assignment['attempt_id'])
        resumed=self.executor()
        found=resumed.for_method('PR_PAULI').answer(proposal,allow_new=False)
        self.assertEqual(found['source'],'ACCEPTED_CENTRAL_SUMMARY')
        self.assertEqual(found['MSE_upper'],answer['MSE_upper'])
        self.assertEqual(found['calls'],0)
        self.assertEqual(resumed.store.counts('PR_PAULI'),1)
        self.assertFalse((task.job/'OUTCOME.json').exists())

    def test_scaled_adoption_with_two_hosts_and_resume(self):
        from run_rpe_method_optimizer import make_executor

        method = 'PR_PAULI'
        tau = Fraction(S.EPSILON)**2
        for scenario in ('late_ready', 'live_standby', 'drained_standby', 'same_series'):
            with self.subTest(scenario=scenario):
                same_series = scenario == 'same_series'
                problem, context, routes = fixture([method])
                problem['rpe']['M'] = 1
                problem['search'].update(rule=S.RULE, work_conserving_search=True, lookahead=2,
                                         work_slice_steps=1 if scenario == 'drained_standby' else None,
                                         scaled_shots=dict(M=[1], grid=dict(min_k=-1 if same_series else 0,
                                                                            max_k=0, divisor=1),
                                                           compare_paper=False))
                context['tau'] = tau
                context['saved'] = O.SavedBackend([], {})
                first, second = context['candidates']
                first.update(prices=[Fraction(1)]*4)
                second.update(prices=[Fraction(2)]*4)
                winner = first if same_series else second
                ready = threading.Event()
                draining = threading.Event()

                def subscribe(*_):
                    def take():
                        if not ready.is_set():
                            return [], None
                        ready.clear()
                        return [second], None
                    return ready.is_set, take

                source = None
                if scenario == 'late_ready':
                    context['candidates'] = [first]
                    source = SimpleNamespace(subscribe=subscribe, has_new=lambda _: ready.is_set())
                if same_series:
                    context['candidates'] = [first]
                    problem['search']['max_steps_per_method'] = None
                run = self.run/scenario
                spec = dict(methods=[method], science_approved=True,
                            max_new_q3_per_method={method: 'UNLIMITED' if same_series else 2},
                            executor=dict(scheduler='concurrent', max_concurrent_jobs=2,
                                          prior_run_dirs=[str(run)],
                                          distributed=dict(port=0, work_conserving_search=True)))
                ex, optimize = make_executor(ROOT, run, routes, {}, problem, spec)
                self.executors.append(ex)
                answers, errors = [], []

                def finish(view):
                    if view.run_dir == run and view.method == method:
                        draining.set()
                    return original_finish(view)

                original_finish = DistributedExecutor.finish

                def search():
                    try:
                        with patch.object(DistributedExecutor, 'finish', finish):
                            answers.append(optimize(ROOT, problem, context=context, executor=ex, ready_source=source,
                                                    max_new=spec['max_new_q3_per_method']))
                    except Exception as exc:
                        errors.append(exc)

                def claim(host):
                    deadline = time.monotonic() + 5
                    while time.monotonic() < deadline:
                        assignments = ex.rpc('/v1/poll', dict(host_id=host, slots=1, capacity=1,
                                                             source_sha=self.source))['assignments']
                        if assignments:
                            assigned, = assignments
                            return assigned
                        time.sleep(.01)
                    self.fail(f'{host} did not claim an eligible artificial job: {errors}')

                def complete(task, host, passes):
                    payload = self.completion(task)
                    out = json.loads(base64.b64decode(payload['files']['OUTCOME.json']))
                    bound = O.enc(tau/2 if passes else tau*2)
                    out.update(status=O.PASS if passes else O.FAIL, MSE_lower=bound, MSE_upper=bound)
                    payload.update(host_id=host)
                    payload['files']['OUTCOME.json'] = base64.b64encode(json.dumps(out).encode()).decode()
                    self.assertFalse(ex.rpc('/v1/complete', payload)['duplicate'])
                    self.assertTrue(ex.rpc('/v1/complete', payload)['duplicate'])

                thread = threading.Thread(target=search, daemon=True)
                thread.start()
                try:
                    with ex.state.cv:
                        self.assertTrue(ex.state.cv.wait_for(lambda: bool(ex.store.rows()) or errors, timeout=5))
                    a = claim('server2')
                    self.assertEqual(a['request']['configuration_id'], first['configuration_id'])
                    if scenario == 'late_ready':
                        ex.rpc('/v1/poll', dict(host_id='pbs-0', slots=1, capacity=1,
                                               source_sha=self.source, observe_only=True))
                        with ex.state.cv:
                            ready.set()
                            ex.state.cv.notify_all()
                    with ex.state.cv:
                        self.assertTrue(ex.state.cv.wait_for(lambda: len(ex.store.rows()) == 2 or errors, timeout=5))
                    b = claim('pbs-0')
                    self.assertEqual(b['request']['configuration_id'], winner['configuration_id'])
                    if same_series:
                        self.assertEqual(a['request']['N_X'], [8, 6])
                        self.assertEqual(b['request']['N_X'], [15, 11])
                    if scenario == 'drained_standby':
                        complete(a, 'server2', False)
                        self.assertTrue(draining.wait(timeout=5))
                        complete(b, 'pbs-0', True)
                    else:
                        complete(b, 'pbs-0', True)
                        deadline = time.monotonic() + 5
                        while ex.store.row(b['job_id'])['adopted_epoch'] is None and time.monotonic() < deadline:
                            time.sleep(.01)
                        self.assertIsNotNone(ex.store.row(b['job_id'])['adopted_epoch'])
                        self.assertEqual(ex.store.row(a['job_id'])['state'], 'ASSIGNED')
                        complete(a, 'server2', False)
                    thread.join(timeout=8)
                    self.assertFalse(thread.is_alive())
                    self.assertFalse(errors, errors)
                    result = answers[0][method]
                    self.assertEqual(result['best']['configuration_id'], winner['configuration_id'])
                    if scenario == 'drained_standby':
                        self.assertIsNone(result['rule_adopted_best'])
                    self.assertEqual(result['held'], [])
                    self.assertEqual(result['evaluated_count'], 2)
                    if scenario != 'late_ready':
                        adopted = next(row for row in result['trace'] if row['job'] and row['job'].endswith(b['job_id']))
                        self.assertFalse(adopted['selected_by_rule'])
                finally:
                    self.close_one(ex)
                    thread.join(timeout=8)

                resumed, optimize = make_executor(ROOT, run, routes, {}, problem, spec)
                self.executors.append(resumed)
                context['candidates'] = [first] if same_series else [first, second]
                result = optimize(ROOT, problem, context=context, executor=resumed,
                                  max_new=spec['max_new_q3_per_method'])[method]
                self.assertEqual(result['best']['configuration_id'], winner['configuration_id'])
                self.assertEqual(result['evaluated_count'], 2)
                self.assertEqual(resumed.store.counts(method, started_only=True), 2)
                events = resumed.store.events()
                self.assertEqual([e['event'] for e in events].count('ACCEPT'), 2)
                self.assertEqual([e['event'] for e in events].count('ADOPT'), 2)

    def test_new_run_publication_checks_share_one_index(self):
        from trottertracks.rpe_publication_checks import INDEX
        executor = self.executor(publication_check_index=True)
        self.enqueue(executor, 'first')
        assigned = self.poll(executor)['assignments'][0]
        executor.rpc('/v1/complete', self.completion(assigned))
        stage = self.run/'distributed'/'transfers'/assigned['job_id']/assigned['attempt_id']
        index = self.run/'distributed'/INDEX
        self.assertFalse((self.run/'distributed'/'publication_checks').exists())
        rows = [json.loads(line) for line in index.read_bytes().splitlines()]
        self.assertEqual([(r['job_id'], r['attempt_id']) for r in rows], [(assigned['job_id'], assigned['attempt_id'])])
        stable = max(stamp[-1] for root in ('stage', 'job') for stamp in rows[0][root].values())+2_000_000_000
        self.close_one(executor)
        with index.open('ab') as stream:
            stream.write(b'{"job_id":"interrupted"')  # a crash during an append
        rglob = Path.rglob
        def no_transfer_walk(path, pattern):
            if path == stage:
                raise AssertionError('unchanged publication must not walk files')
            return rglob(path, pattern)
        with patch('trottertracks.rpe_optimizer_concurrent.time.time_ns', return_value=stable), \
             patch.object(Path, 'rglob', no_transfer_walk):
            resumed = self.executor(publication_check_index=True)
        resumed.publication_checks.save('j'*20, 'a'*32, dict(completion_sha256='0'*64, stage={}, job={}))
        self.close_one(resumed)
        lines = index.read_bytes().splitlines()
        self.assertEqual(lines[1], b'{"job_id":"interrupted"')
        self.assertEqual(json.loads(lines[2])['job_id'], 'j'*20)
        self.assertEqual(self.executor(publication_check_index=True).publication_checks.read('j'*20, 'a'*32),
                         dict(completion_sha256='0'*64, stage={}, job={}))

    def test_accepted_publication_records_member_identities_for_export_reuse(self):
        from trottertracks.rpe_q3_retention import reused_accepted_transfer_check
        executor = self.executor()
        task = self.enqueue(executor, 'first')
        assigned = self.poll(executor)['assignments'][0]
        payload = self.completion(assigned)
        payload['files']['raw/RESULT.json'] = base64.b64encode(b'ARTIFICIAL raw evidence\n').decode()
        executor.rpc('/v1/complete', payload)
        row = executor.store.row(assigned['job_id'])
        stage = self.run/'distributed'/'transfers'/assigned['job_id']/assigned['attempt_id']
        marker = self.run/'distributed'/'publication_checks'/assigned['job_id']/(assigned['attempt_id']+'.json')
        self.assertIsInstance(json.loads(marker.read_text()).get('transfer_snapshot'), str)
        check = lambda completion=row['completion_sha256']: reused_accepted_transfer_check(
            self.run, assigned['job_id'], assigned['attempt_id'], completion, stage, task.job)
        self.assertTrue(check())
        self.assertFalse(check('0'*64))
        # Any rewrite of an accepted member, even with the same size, is a new identity.
        raw = stage/'raw/RESULT.json'
        before = raw.stat()
        raw.write_bytes(b'ARTIFICIAL raw EVIDENCE\n')
        os.utime(raw, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assertFalse(check())
        self.close_one(executor)

    def test_controller_restart_publishes_accepted_staging_without_new_attempt(self):
        executor = self.executor()
        proposal = self.proposal('first')
        task = self.enqueue(executor, 'first')
        assigned = self.poll(executor)['assignments'][0]
        payload = self.completion(assigned)
        evidence = b'ARTIFICIAL raw evidence\n' * 100_000
        payload['files']['raw/RESULT.json'] = base64.b64encode(evidence).decode()
        link = Q.os.link

        def interrupt_before_outcome(source, destination):
            if source.name == 'OUTCOME.json':
                raise OSError('ARTIFICIAL publish interruption')
            return link(source, destination)

        with patch.object(Q.os, 'link', side_effect=interrupt_before_outcome):
            with self.assertRaises(OSError):
                executor.rpc('/v1/complete', payload)
        self.assertFalse((task.job/'OUTCOME.json').exists())
        stage = self.run/'distributed'/'transfers'/assigned['job_id']/assigned['attempt_id']
        self.assertTrue((task.job/'raw/RESULT.json').samefile(stage/'raw/RESULT.json'))
        self.close_one(executor)
        resumed = self.executor()
        for name in payload['files']:
            self.assertTrue((task.job/name).samefile(stage/name), name)
        self.assertEqual((task.job/'raw/RESULT.json').read_bytes(), evidence)
        marker=self.run/'distributed'/'publication_checks'/assigned['job_id']/(assigned['attempt_id']+'.json')
        self.assertTrue(marker.is_file())
        saved=json.loads(marker.read_text());stable=max(stamp[-1] for root in ('stage','job') for stamp in saved[root].values())+2_000_000_000
        self.close_one(resumed)
        rglob = Path.rglob
        exists = Path.exists
        def no_transfer_walk(path, pattern):
            if path == stage:
                raise AssertionError('unchanged publication must not walk files')
            return rglob(path, pattern)
        def no_legacy_probe(path):
            if path.parent == task.job and path.name in ('LAUNCH.json','STARTING.json'):
                raise AssertionError('accepted ledger job must not be scanned as legacy work')
            return exists(path)
        with patch.dict(os.environ,{'RPE_PBS_LOCAL_HORIZON':'{"fixture":true}'}), \
             patch('trottertracks.rpe_optimizer_concurrent.time.time_ns',return_value=stable), \
             patch.object(Path,'rglob',no_transfer_walk), patch.object(Path,'exists',no_legacy_probe):
            resumed=self.executor()
        self.close_one(resumed)
        # A new PBS node mounts the same share under another st_dev. The
        # server-side inode and times still identify the unchanged entries.
        moved=json.loads(marker.read_text())
        for root in ('stage','job'):
            for stamp in moved[root].values():
                stamp[0]+=1000
        marker.write_text(json.dumps(moved))
        with patch.dict(os.environ,{'RPE_PBS_LOCAL_HORIZON':'{"fixture":true}'}), \
             patch('trottertracks.rpe_optimizer_concurrent.time.time_ns',return_value=stable), \
             patch.object(Path,'rglob',no_transfer_walk), patch.object(Path,'exists',no_legacy_probe):
            resumed=self.executor()
        (task.job/'raw/RESULT.json').unlink()
        self.close_one(resumed)
        resumed=self.executor()
        self.assertTrue((task.job/'raw/RESULT.json').samefile(stage/'raw/RESULT.json'))
        answer = resumed.for_method('PR_PAULI').answer(proposal)
        self.assertEqual(answer['status'], O.PASS)
        self.assertEqual(answer['calls'], 0)
        self.assertEqual(resumed.store.row(task.job.name)['attempt_id'], assigned['attempt_id'])
        self.assertEqual(resumed.store.counts('PR_PAULI', started_only=True), 1)
        self.assertEqual(self.poll(resumed)['assignments'], [])
        self.assertEqual([e['event'] for e in resumed.store.events()].count('ACCEPT'), 1)
        self.assertEqual([e['event'] for e in resumed.store.events()].count('ADOPT'), 1)
        self.close_one(resumed)
        orphan = task.job.with_name('unregistered-start')
        orphan.mkdir()
        (orphan/'STARTING.json').touch()
        with patch.dict(os.environ,{'RPE_PBS_LOCAL_HORIZON':'{"fixture":true}'}):
            with self.assertRaisesRegex(ValueError, 'Unresolved start requires review'):
                self.executor()

    def test_transfer_can_publish_to_another_filesystem_and_reject_changed_legacy_copy(self):
        stage = self.run/'transfer'
        stage.mkdir(parents=True)
        raw = b'ARTIFICIAL exact bytes'
        (stage/'OUTCOME.json').write_bytes(raw)
        job = self.run/'job'
        with patch.object(Q.os, 'link', side_effect=OSError(errno.EXDEV, 'artificial mount')):
            Q.publish_staged_files(stage, job)
        outcome = job/'OUTCOME.json'
        self.assertEqual(outcome.read_bytes(), raw)
        self.assertFalse(outcome.samefile(stage/'OUTCOME.json'))
        # Previous releases retain separate copies. Replay compares the
        # exact bytes and leaves both file identities intact.
        Q.publish_staged_files(stage, job)
        self.assertFalse(outcome.samefile(stage/'OUTCOME.json'))
        outcome.write_bytes(b'changed'.ljust(len(raw), b' '))
        with self.assertRaisesRegex(ValueError, 'Changed immutable artifact: OUTCOME.json'):
            Q.publish_staged_files(stage, job)
        self.assertEqual((stage/'OUTCOME.json').read_bytes(), raw)

    def test_successful_artifact_requires_both_zero_return_and_no_signal(self):
        executor = self.executor()
        task = self.enqueue(executor, 'first')
        payload = self.completion(self.poll(executor)['assignments'][0])
        payload['files']['PROCESS_RETURN.json'] = base64.b64encode(json.dumps(dict(returncode=0, signal=9)).encode()).decode()
        with self.assertRaisesRegex(ValueError, 'clean adapter exit'):
            executor.rpc('/v1/complete', payload)
        self.assertNotEqual(executor.store.row(task.job.name)['state'], 'ACCEPTED')
        self.assertFalse((task.job/'OUTCOME.json').exists())
        held = executor.for_method('PR_PAULI').answer(self.proposal('first'))
        self.assertTrue(O.is_local_unknown(held))
        self.assertEqual(held['reason'], 'WORKER_RESULT_MISMATCH')
        other = self.enqueue(executor, 'independent')
        assignment, = executor.rpc('/v1/poll', dict(host_id='other', slots=1, source_sha=self.source))['assignments']
        self.assertEqual(assignment['job_id'], other.job.name)

    def test_prior_records_counts_host_reuse_once_and_excludes_transfer_validation(self):
        executor = self.executor()
        proposal = self.proposal('first')
        task = self.enqueue(executor, 'first')
        assigned = self.poll(executor)['assignments'][0]
        payload = self.completion(assigned)
        executor.rpc('/v1/complete', payload)
        view = executor.for_method('PR_PAULI')
        self.assertEqual(executor.metrics()['by_host']['server1']['reused'], 0)

        # Validation of the transfer copy is not reuse by the optimizer, even
        # after the same attempt has been durably accepted and published.
        staging = self.run/'distributed'/'transfers'/assigned['job_id']/assigned['attempt_id']
        self.assertEqual(view.ingest(staging, proposal, calls=0)['status'], O.PASS)
        self.assertEqual(executor.metrics()['by_host']['server1']['reused'], 0)
        self.assertEqual(view.ingest(task.job, proposal, calls=1)['status'], O.PASS)
        self.assertEqual(executor.metrics()['by_host']['server1']['reused'], 0)

        # Use the normal saved-result entry, rather than answer(), because
        # optimize loads prior_records before asking for any new proposals.
        view.prior_run_dirs = [self.run]
        view.optimizer_history_directory = self.run/'cache'/'prior-q3'
        candidate = dict(configuration_id='first', ready=True, prices=[Fraction(1)]*4)
        known, refused = view.prior_records([candidate])
        self.assertEqual(refused, [])
        self.assertEqual(known[('first', proposal['vector'])]['source'], 'PRIOR_ROUND_JOB')
        self.assertEqual(known[('first', proposal['vector'])]['calls'], 0)
        self.assertEqual(executor.metrics()['by_host']['server1']['reused'], 1)

        # Reloading the catalog and directly ingesting/answering the same saved
        # job within this invocation must not inflate the host's reuse count.
        with patch.object(view, 'ingest', side_effect=AssertionError('Cached evidence should not be revalidated')), \
             patch.object(view, 'record_prior_result_reuse', wraps=view.record_prior_result_reuse) as reuse:
            self.assertEqual(view.prior_records([candidate]), (known, refused))
            reuse.assert_called_once_with(task.job)
        view.ingest(task.job, proposal, calls=0)
        view.answer(proposal)
        self.assertEqual(executor.metrics()['by_host']['server1']['reused'], 1)
        events = [json.loads(line) for line in (self.run/'PROGRESS.jsonl').read_text().splitlines()]
        reused = [event for event in events if event['event'] == 'RESULT_REUSE']
        self.assertEqual(reused, [])  # one canonical durable event, not a duplicate progress row
        self.assertEqual(executor.store.result_reuses(), {task.job.name:'server1'})

    def test_resumed_answer_of_adopted_result_opens_no_queue_write(self):
        executor = self.executor()
        proposal = self.proposal('adopted-before-resume')
        task = self.enqueue(executor, 'adopted-before-resume')
        executor.rpc('/v1/complete', self.completion(self.poll(executor)['assignments'][0]))
        first = executor.for_method('PR_PAULI').answer(proposal)
        self.close_one(executor)
        resumed = self.executor()
        # The first resumed answer records the one durable RESULT_REUSE.
        resumed.for_method('PR_PAULI').answer(proposal)
        writes = []
        original = type(resumed.store)._connection
        def counted(store, *, write=False, **options):
            writes.append(write)
            return original(store, write=write, **options)
        with patch.object(type(resumed.store), '_connection', counted):
            again = resumed.for_method('PR_PAULI').answer(proposal)
        self.assertNotIn(True, writes)
        self.assertEqual(resumed.store.result_reuses(), {task.job.name: 'server1'})
        self.assertEqual({k: again[k] for k in ('status', 'MSE_lower', 'MSE_upper')},
                         {k: first[k] for k in ('status', 'MSE_lower', 'MSE_upper')})
        import sqlite3
        with sqlite3.connect(self.run/'distributed'/'QUEUE.sqlite3') as db:
            self.assertEqual(db.execute("SELECT count(*) FROM events WHERE event='ADOPT'").fetchone()[0], 1)

    def test_unadopted_completion_read_reports_adoption_timing(self):
        executor = self.executor()
        proposal = self.proposal('accepted-while-stopped')
        self.enqueue(executor, 'accepted-while-stopped')
        executor.rpc('/v1/complete', self.completion(self.poll(executor)['assignments'][0]))
        self.close_one(executor)
        view = self.executor().for_method('PR_PAULI')
        view.recover_scaled_completions()
        key = proposal['configuration_id'], proposal['vector']
        self.assertEqual([k for k, _ in view.read_scaled_completions({key: proposal}.get)], [key])
        events = [json.loads(line) for line in (self.run/'PROGRESS.jsonl').read_text().splitlines()]
        timing, = [e for e in events if e['event'] == 'Q3_ADOPTED_HISTORY_RESTORED']
        self.assertEqual((timing['adopted'], timing['restored'], timing['offered']), (1, 0, 1))
        self.assertGreaterEqual(timing['seconds'], 0)

    def test_deferred_standby_completion_waits_for_the_normal_selector_after_resume(self):
        executor = self.executor()
        view = executor.for_method('PR_PAULI')
        proposal = dict(self.proposal('deferred-standby'), origin=dict(kind=S.RULE, M=1))
        standby = dict(proposal, origin=dict(proposal['origin'], defer_until_selected=True))
        self.assertIsNone(view.answer_accepted(proposal))
        task = view._enqueue(standby)
        self.assertIsNone(view.answer_accepted(proposal))
        assignment, = self.poll(executor)['assignments']
        self.assertTrue(assignment['request']['origin']['defer_until_selected'])
        executor.rpc('/v1/complete', self.completion(assignment))
        self.close_one(executor)

        resumed = self.executor()
        view = resumed.for_method('PR_PAULI')
        view.recover_scaled_completions()
        self.assertEqual(list(view.read_scaled_completions(lambda key: proposal)), [])
        self.assertEqual(list(view.read_scaled_completions(None,
            boundary_proposals={task.job: proposal}, stopped=lambda: False)), [])
        self.assertIsNone(resumed.store.row(task.job.name)['adopted_epoch'])
        answer = view.answer_accepted(proposal)
        self.assertIn(answer['status'], (O.PASS, O.FAIL, 'INCONCLUSIVE'))
        self.assertIsNotNone(resumed.store.row(task.job.name)['adopted_epoch'])
        self.assertEqual(resumed.store.counts('PR_PAULI'), 1)

    def test_arrival_adoption_reads_a_deferred_standby_result(self):
        executor = self.executor()
        view = executor.for_method('PR_PAULI')
        proposal = dict(self.proposal('arrival-standby'), origin=dict(kind=S.RULE, M=1))
        standby = dict(proposal, origin=dict(proposal['origin'], defer_until_selected=True))
        task = view._enqueue(standby)
        assignment, = self.poll(executor)['assignments']
        executor.rpc('/v1/complete', self.completion(assignment))
        self.close_one(executor)

        resumed = self.executor()
        view = resumed.for_method('PR_PAULI')
        view.enable_arrival_adoption()
        view.recover_scaled_completions()
        key = proposal['configuration_id'], proposal['vector']
        (got, answer), = view.read_scaled_completions(lambda wanted: proposal if wanted == key else None)
        self.assertEqual(got, key)
        self.assertIn(answer['status'], (O.PASS, O.FAIL, 'INCONCLUSIVE'))
        self.assertIsNotNone(resumed.store.row(task.job.name)['adopted_epoch'])
        self.assertEqual(resumed.store.counts('PR_PAULI'), 1)

    def test_arrival_adoption_reads_a_settled_unadopted_standby_once(self):
        ex = self.executor(independent_local_search=True, execution_hosts=['local'], capacity=4)
        view = ex.for_method('PR_PAULI')
        proposal = dict(self.proposal('settled-arrival'), origin=dict(kind=S.RULE, M=1))
        standby = dict(proposal, origin=dict(proposal['origin'], defer_until_selected=True))
        task = view._enqueue(standby)
        assignment, = ex.rpc('/v1/poll', dict(host_id='local', slots=1, source_sha=self.source))['assignments']
        ex.rpc('/v1/complete', dict(self.completion(assignment), host_id='local'))
        with ex.state.cv:
            # As after a restart: the verdict is settled, unread and unadopted.
            ex.state.tasks.pop(task.job, None)
            ex.state.scaled_completions['PR_PAULI'].clear()
        self.assertIsNone(ex.store.row(task.job.name)['adopted_epoch'])
        view.enable_arrival_adoption()
        view.prefetch_standby(None, [standby])
        self.assertIn(task.job, ex.state.settled_standby_jobs)
        self.assertTrue(view.scaled_completion_pending())
        key = proposal['configuration_id'], proposal['vector']
        self.assertEqual([k for k, _ in view.read_scaled_completions(lambda wanted: proposal)], [key])
        self.assertIsNotNone(ex.store.row(task.job.name)['adopted_epoch'])
        # A later re-offer skips the settled row and offers nothing again.
        view.prefetch_standby(None, [standby])
        self.assertFalse(view.scaled_completion_pending())

    def test_strict_standby_turn_breaks_equal_backlogs_by_the_smallest_next_point(self):
        from collections import deque
        ex = self.executor(capacity=4, finish_small_scaled_points=True, independent_local_search=True,
                           execution_hosts=['local'])
        a = ex.for_method('PR_PAULI'); b = ex.for_method('PR_DF')

        def head(k):
            return dict(configuration_id=f'k{k}', vector=(1, 1), cost=Fraction(2),
                        origin=dict(kind=S.RULE, M=1, aliases=[dict(kind='GRID', k=k, divisor=4)]))

        def queued(name, view):
            ex.state.tasks[name] = SimpleNamespace(status='QUEUED', demand=False,
                                                   rule={'kind': 'artificial'}, view=view)

        a.standby = deque([head(-5)]); b.standby = deque([head(-6)])
        ex.state.standby_views = {'PR_PAULI': a, 'PR_DF': b}
        queued('a1', a); queued('b1', b)
        try:
            self.assertTrue(a._standby_method_turn())
            ex.state.active = a._standby_capacity()+a._standby_headroom()-3
            # Equal backlogs: the smaller next point (PR_DF) takes the last positions.
            self.assertFalse(a._standby_method_turn())
            self.assertTrue(b._standby_method_turn())
            # A larger backlog of waiting work yields the position even with the
            # smaller point (2026-12-09: FULL_PF filled the window, CPUs idled).
            queued('b2', b)
            ex.state.active -= 1
            self.assertTrue(a._standby_method_turn())
            self.assertFalse(b._standby_method_turn())
        finally:
            ex.state.tasks.clear(); ex.state.standby_views.clear(); ex.state.active = 0

    def test_width_boundary_adopts_arrival_and_replays_same_attempt_after_restart(self):
        executor = self.executor()
        executor.state.width_boundary_adoption = True
        view = executor.for_method('PR_PAULI')
        proposal = dict(self.proposal('boundary'), origin=dict(kind=S.RULE, M=1))
        key = proposal['configuration_id'], proposal['vector']
        task = view._enqueue(proposal, demand=True)
        assignment, = self.poll(executor)['assignments']
        adopted = threading.Event()
        original_adopt = executor.store.adopt
        publish = executor._finish_received_task

        def signal_adoption(*args, **kwargs):
            result = original_adopt(*args, **kwargs)
            adopted.set()
            return result

        def publish_from_owning_view(*args):
            publish(*args)
            # A late horizon has a route only in the originating selector.
            executor.routes = {}

        with (patch.object(executor.store, 'adopt', side_effect=signal_adoption),
              patch.object(executor, '_finish_received_task', side_effect=publish_from_owning_view),
              patch.object(executor, 'routes', executor.routes)):
            finish = executor.start_width_boundary_adoption(['PR_PAULI'])
            try:
                executor.rpc('/v1/complete', self.completion(assignment))
                self.assertTrue(adopted.wait(5))
            finally:
                finish()
        before = executor.store.row(task.job.name)
        self.assertEqual(before['attempt_id'], assignment['attempt_id'])
        self.assertIsNotNone(before['adopted_epoch'])
        view.recover_scaled_completions()
        self.assertEqual(view.width_boundary_candidates({'boundary'}), {'boundary'})
        with patch.object(O.Executor, 'ingest', side_effect=AssertionError('unchanged raw result reread')):
            (_, same_run), = view.read_scaled_completions({key: proposal}.get)
        self.assertEqual(same_run['scaled_cycle_boundary_attempt'], before['attempt_id'])
        view.recover_scaled_completions()
        self.assertFalse(view.scaled_completion_pending())
        self.close_one(executor)

        successor = self.executor()
        successor.state.width_boundary_adoption = True
        view = successor.for_method('PR_PAULI')
        view.recover_scaled_completions()
        self.assertEqual(view.width_boundary_candidates({'boundary'}), {'boundary'})
        (restored_key, answer), = view.read_scaled_completions({key: proposal}.get)
        self.assertEqual(restored_key, key)
        self.assertTrue(answer['same_run_adopted_history'])
        self.assertEqual(answer['scaled_cycle_boundary_attempt'], before['attempt_id'])
        self.assertEqual(answer['calls'], 0)
        self.assertEqual(successor.store.row(task.job.name)['adopted_epoch'], before['adopted_epoch'])
        self.assertEqual(successor.store.counts('PR_PAULI'), 1)

    def test_second_fast_driver_cannot_open_the_same_part(self):
        owner = self.executor()
        with self.assertRaisesRegex(ValueError, 'fast driver already owns'):
            self.executor()
        task = self.enqueue(owner, 'first-owner')
        assignment, = self.poll(owner)['assignments']
        self.assertEqual(assignment['job_id'], task.job.name)

    def test_width_boundary_publishes_adoptions_after_one_journal_sync(self):
        from trottertracks.rpe_pbs_ledger_journal import LedgerJournal, sequences

        executor = self.executor()
        executor.state.width_boundary_adoption = True
        view = executor.for_method('PR_PAULI')
        proposed = {}
        for name in ('boundary-first', 'boundary-second'):
            proposal = dict(self.proposal(name), origin=dict(kind=S.RULE, M=1))
            task = view._enqueue(proposal, demand=True)
            assignment, = self.poll(executor)['assignments']
            executor.rpc('/v1/complete', self.completion(assignment))
            proposed[task.job] = proposal
        store = executor.store
        journal = LedgerJournal(store.path, executor.run_dir/'distributed',
                                dict(generation=1, checkpoint_sequence=0))
        with store._connection() as db:
            journal.initialize(db, 0)
        store.ledger_journal = journal
        real_sync = journal.sync

        def check_before_publication(**kwargs):
            self.assertTrue(all(store.row(job.name)['adopted_epoch'] for job in proposed))
            self.assertFalse(view.width_boundary_candidates({'boundary-first', 'boundary-second'}))
            self.assertFalse(set(proposed) & executor.state.adopted_jobs)
            real_sync(**kwargs)

        with patch.object(journal, 'sync', side_effect=check_before_publication) as sync:
            answers = list(view.read_scaled_completions(None, boundary_proposals=proposed, stopped=lambda: False))
            sync.assert_called_once()
        self.assertEqual([key[0] for key, _ in answers], ['boundary-first', 'boundary-second'])
        self.assertEqual(view.width_boundary_candidates({'boundary-first', 'boundary-second'}),
                         {'boundary-first', 'boundary-second'})
        with store._connection() as db:
            self.assertEqual(sequences(db), (4, 4))
            self.assertEqual(db.execute("SELECT count(*) FROM events WHERE event='ADOPT'").fetchone()[0], 2)

    def test_width_boundary_leaves_unverified_results_to_the_selector(self):
        executor = self.executor()
        executor.state.width_boundary_adoption = True
        view = executor.for_method('PR_PAULI')
        proposal = dict(self.proposal('ordinary-check'), origin=dict(kind=S.RULE, M=1))
        task = view._enqueue(proposal, demand=True)
        assignment, = self.poll(executor)['assignments']
        executor.rpc('/v1/complete', self.completion(assignment))
        self.assertEqual(list(view.read_scaled_completions(
            None, boundary_proposals={task.job: proposal}, stopped=lambda: True)), [])
        self.assertIsNone(executor.store.row(task.job.name)['adopted_epoch'])
        with patch.object(view, '_cached_transfer_answer', return_value=None):
            self.assertEqual(list(view.read_scaled_completions(
                None, boundary_proposals={task.job: proposal}, stopped=lambda: False)), [])
        self.assertIsNone(executor.store.row(task.job.name)['adopted_epoch'])
        self.assertTrue(view.scaled_completion_pending())
        key = proposal['configuration_id'], proposal['vector']
        self.assertEqual([k for k, _ in view.read_scaled_completions({key: proposal}.get)], [key])
        self.assertIsNotNone(executor.store.row(task.job.name)['adopted_epoch'])

    def test_rollover_defers_unread_q3_completion_to_next_controller(self):
        executor = self.executor()
        proposal = self.proposal('accepted-before-rollover')
        task = self.enqueue(executor, 'accepted-before-rollover')
        assignment, = self.poll(executor)['assignments']
        executor.rpc('/v1/complete', self.completion(assignment))
        view = executor.for_method('PR_PAULI')
        view.recover_scaled_completions()
        view._controller_rollover_part = self.run
        marker = self.run/'STOP_REQUESTED.json'
        marker.write_text(json.dumps(dict(reason='PBS_BLOCK_HANDOFF', controller_rollover=dict(protocol=1))))
        self.assertEqual(list(view.read_scaled_completions(lambda _: self.fail('read during rollover'))), [])
        self.assertIsNone(executor.store.row(task.job.name)['adopted_epoch'])
        self.close_one(executor)
        marker.unlink()

        successor = self.executor()
        view = successor.for_method('PR_PAULI')
        view.recover_scaled_completions()
        key = proposal['configuration_id'], proposal['vector']
        self.assertEqual([saved for saved, _ in view.read_scaled_completions({key:proposal}.get)], [key])
        saved = successor.store.row(task.job.name)
        self.assertEqual(saved['attempt_id'], assignment['attempt_id'])
        self.assertIsNotNone(saved['adopted_epoch'])
        self.assertEqual(successor.store.counts('PR_PAULI'), 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)


def test_task_index_tracks_queue_claim_cancel_resume_and_removal():
    from trottertracks.rpe_optimizer_concurrent import TaskIndex,tasks_with_status,transition_task
    state=SimpleNamespace(tasks=TaskIndex())
    for number in range(1000):
        job=Path(str(number));state.tasks[job]=SimpleNamespace(job=job,status='DONE')
    first=SimpleNamespace(job=Path('first'),status='QUEUED')
    state.tasks[first.job]=first
    assert tasks_with_status(state,'QUEUED')==(first,)
    transition_task(state,first,'RUNNING')
    assert tasks_with_status(state,'QUEUED')==()
    assert tasks_with_status(state,'RUNNING')==(first,)
    transition_task(state,first,'DONE')
    fresh=SimpleNamespace(job=first.job,status='QUEUED')
    state.tasks[first.job]=fresh
    transition_task(state,fresh,'CANCELLED')
    assert not tasks_with_status(state,'QUEUED')
    assert state.tasks.pop(first.job) is fresh
    assert not tasks_with_status(state,'CANCELLED')
    assert len(tasks_with_status(state,'DONE'))==1000


def test_task_index_counts_change_only_on_owner_and_demand_transitions():
    from trottertracks.rpe_optimizer_concurrent import TaskIndex,queued_count,set_task_demand,transition_task
    state=SimpleNamespace(tasks=TaskIndex())
    first=SimpleNamespace(job=Path('one'),status='QUEUED',demand=False,
                          rule={'kind':'fixture'},view=SimpleNamespace(method='PR'))
    state.tasks[first.job]=first
    assert queued_count(state,'all')==queued_count(state,'q3')==1
    assert queued_count(state,'speculative','PR')==1
    set_task_demand(state,first,True)
    assert queued_count(state,'speculative','PR')==0
    assert queued_count(state,'demand','PR')==queued_count(state,'demand')==1
    transition_task(state,first,'RUNNING')
    assert queued_count(state,'all')==queued_count(state,'demand','PR')==0
    transition_task(state,first,'DONE')
    assert queued_count(state,'q3')==0


def test_task_index_supply_counts_are_updated_for_eligibility_and_ownership():
    from trottertracks.rpe_optimizer_concurrent import TaskIndex,queued_supply_counts,set_task_supply_hosts,transition_task
    state=SimpleNamespace(tasks=TaskIndex())
    task=SimpleNamespace(job=Path('task'),status='QUEUED',rule={'kind':'fixture'},supply_hosts=None)
    state.tasks[task.job]=task
    assert queued_supply_counts(state,('a','b'))=={'a':1,'b':1}
    set_task_supply_hosts(state,task,frozenset({'b'}))
    assert queued_supply_counts(state,('a','b'))=={'a':0,'b':1}
    transition_task(state,task,'RUNNING')
    assert queued_supply_counts(state,('a','b'))=={'a':0,'b':0}
    transition_task(state,task,'QUEUED')
    assert queued_supply_counts(state,('a','b'))=={'a':0,'b':1}
    del state.tasks[task.job]
    assert queued_supply_counts(state,('a','b'))=={'a':0,'b':0}

def test_progress_unavailable_does_not_prevent_completion_telemetry(tmp_path):
    from types import SimpleNamespace
    from collections import Counter
    from trottertracks.rpe_optimizer_concurrent import ConcurrentExecutor, DistributedExecutor, reuse_history
    from trottertracks.rpe_q3_store import JobStore
    (tmp_path/'PROGRESS.jsonl').symlink_to(tmp_path/'missing-mount/PROGRESS.jsonl')
    ex=SimpleNamespace(run_dir=tmp_path, method='fake', invocation='one', lock=threading.Lock(),
                       state=SimpleNamespace(),store=JobStore(tmp_path/'queue.sqlite'))
    ConcurrentExecutor.log(ex,event='RESULT_RECEIVED',job='synthetic')
    assert ex.state.progress_write_failures==1
    assert reuse_history(tmp_path/'PROGRESS.jsonl')==(Counter(),set())
    assert ex.store.record_result_reuse('synthetic','local')
    assert not ex.store.record_result_reuse('synthetic','local')
    assert DistributedExecutor._reuse_counts(ex)=={'local':1}

def test_compact_candidate_request_recognized_routes_only_and_keeps_projection():
    from trottertracks.rpe_optimizer_concurrent import ConcurrentExecutor
    original=dict(kind='pauli_b_common_entry', configurations={'target':{'x':1},'source':{'x':1},'unrelated':{'x':2}},
                  configuration_ids=['target','unrelated'],horizon_projection={'source_configuration_id':'source'})
    result=ConcurrentExecutor.compact_candidate_route(SimpleNamespace(),original,'target')
    assert result['configurations']=={'target':{'x':1},'source':{'x':1}}
    assert result['configuration_ids']==['target']
    assert set(original['configurations'])=={'target','source','unrelated'}
    custom=dict(original,kind='custom')
    assert ConcurrentExecutor.compact_candidate_route(SimpleNamespace(),custom,'target') is custom

def test_pf_compact_candidate_request_retains_exact_first_template():
    from trottertracks.rpe_optimizer_concurrent import ConcurrentExecutor
    rule=dict(kind='pf_b_pf6',templates=[dict(commit='old',path='unrelated'),dict(commit='fixed',path='selected'),
                                        dict(commit='later',path='duplicate')])
    ex=SimpleNamespace(pf_template_reader=SimpleNamespace(commit=lambda value:value),
                       pf_template_source=lambda rule,cid:dict(commit='fixed',path='selected',selector=[]))
    result=ConcurrentExecutor.compact_candidate_route(ex,rule,'cfg')
    assert result['templates']==[rule['templates'][1]]
    assert len(rule['templates'])==3


def test_hold_diagnostic_drops_full_inputs_without_changing_decision():
    from trottertracks.rpe_optimizer_concurrent import compact_hold_diagnostic
    full=dict(request_sha256='request',decision_sha256='decision',input_hashes={'x':'big'},
              reasons=['header\nshort'],host_decisions={'local':{'status':'HOLD','reasons':['x'*20000+'\nlast']}})
    summary=compact_hold_diagnostic(full)
    assert summary['host_decisions']['local']['reasons']==['last']
    assert summary['reasons']==['short'] and 'input_hashes' not in summary
    assert full['input_hashes']=={'x':'big'}

def test_only_explicit_local_preparation_placement_can_skip_bundle():
    d=dict(local_worker={'host_id':'local'},preparation={'stable_input_bundle':True},
           preparation_provider_hosts={'PF_COMPILE':['local'],'PF_AUDIT':['local','remote'],'DF_SIGNALS':['local']},
           pf_legacy_compile_hosts=['remote'])
    assert DistributedExecutor.local_only_preparation_providers(d)=={'DF_SIGNALS'}
    d['pf_legacy_compile_hosts']=['local']
    assert DistributedExecutor.local_only_preparation_providers(d)=={'PF_COMPILE','DF_SIGNALS'}
    d['preparation']['stable_input_bundle']=False
    assert not DistributedExecutor.local_only_preparation_providers(d)

def test_independent_single_node_implicit_placement_reuses_local_git_objects():
    from trottertracks.rpe_preparation_bridge import STAGES
    settings = dict(local_worker={'host_id':'local'}, execution_hosts=['local'],
                    preparation_profiles={'local':{}},
                    preparation={'local_shared_git_inputs':True})
    assert DistributedExecutor.local_only_preparation_providers(settings) == set(STAGES)
    settings['preparation_provider_hosts'] = {'PF_SIGNALS': [], 'PF_COMPILE':['remote']}
    assert DistributedExecutor.local_only_preparation_providers(settings) == set(STAGES)-{'PF_SIGNALS','PF_COMPILE'}
    settings['execution_hosts'].append('remote')
    assert not DistributedExecutor.local_only_preparation_providers(settings)
    settings['execution_hosts'] = ['local']
    settings['relay'] = {'remote': {}}
    assert not DistributedExecutor.local_only_preparation_providers(settings)


def test_new_completion_format_omits_only_byte_identical_original_request(tmp_path):
    from trottertracks.rpe_q3_worker import result_bundle
    from trottertracks._pipeline_pbs_q3_worker import result_bundle as pipeline_bundle
    req={'request_id':'fixture','route':{'kind':'artificial'},
         'completion_transport_version':'REFERENCE_ORIGINAL_REQUEST_V1'}
    Q.atomic_json(tmp_path/'ASSIGNMENT.json',dict(request=req))
    for name in ('OUTCOME.json','PROCESS_RETURN.json','RESOLVED_REQUEST.json'):
        (tmp_path/name).write_text('{}')
    original=tmp_path/'ORIGINAL_REQUEST.json'
    original.write_text(json.dumps(req)+'\n')
    for bundle in (result_bundle,pipeline_bundle):
        files=bundle(tmp_path)
        assert 'ORIGINAL_REQUEST.json' not in files
        assert 'RESOLVED_REQUEST.json' in files
    # A different byte sequence is retained as evidence; legacy requests
    # also retain the original transfer shape.
    original.write_text(json.dumps(req,indent=2)+'\n')
    assert 'ORIGINAL_REQUEST.json' in result_bundle(tmp_path)
    assert 'ORIGINAL_REQUEST.json' in pipeline_bundle(tmp_path)
    req.pop('completion_transport_version')
    Q.atomic_json(tmp_path/'ASSIGNMENT.json',dict(request=req))
    original.write_text(json.dumps(req)+'\n')
    assert 'ORIGINAL_REQUEST.json' in result_bundle(tmp_path)

def test_stale_worker_notification_does_not_repeat_or_discard_result(tmp_path):
    from trottertracks.rpe_q3_worker import Worker
    from urllib.error import HTTPError
    worker=Worker.__new__(Worker);worker.work=tmp_path;worker.outside_current_run={};worker.reported={}
    assignment=dict(job_id='old',attempt_id='attempt',request_sha256='fixed')
    attempt=tmp_path/'old/attempt'
    calls=[]
    def post(endpoint,payload):
        calls.append(endpoint)
        if endpoint=='/v1/state':
            raise HTTPError('http://127.0.0.1',409,'fixture',None,None)
        if endpoint=='/v1/attempt':
            return {'disposition':'STATE_OUTSIDE_CURRENT_RUN'}
        raise AssertionError('old result must not be sent to a different run')
    worker._post=post;worker._reconcile=lambda *_:dict(state='COMPLETED_PENDING_TRANSFER',detail={})
    worker._acquire=lambda _:None
    worker._service_attempt(attempt,assignment)
    worker._service_attempt(attempt,assignment)
    assert calls==['/v1/state','/v1/attempt'] and attempt in worker.outside_current_run
    worker._receive_assignment(assignment)
    assert attempt not in worker.outside_current_run


def test_bulk_current_ownership_reads_queue_and_legacy_markers(tmp_path):
    from trottertracks.rpe_q3_store import JobStore

    view = DistributedExecutor.__new__(DistributedExecutor)
    view.method, view.run_dir, view.contract = 'FULL_PF', tmp_path, 'fixture'
    view.routes = {}
    view.store = JobStore(tmp_path/'queue.sqlite')
    view.state = SimpleNamespace(cv=threading.Condition(), tasks={})
    rows = [dict(configuration_id=cid, vector=(1, 1)) for cid in
            ('queued', 'cancelled', 'memory', 'launch', 'starting', 'outcome', 'empty')]
    queued, cancelled, memory, launch, starting, outcome, empty = map(view.job_dir, rows)
    for job in (queued, cancelled):
        assert view.store.reserve(view.method, job.name, {'artificial': True}, 8, True)
    assert view.store.cancel(view.method, cancelled.name)
    view.state.tasks[memory] = SimpleNamespace(status='QUEUED')
    for job, name in [(launch, 'LAUNCH.json'), (starting, 'STARTING.json'), (outcome, 'OUTCOME.json')]:
        job.mkdir(parents=True)
        (job/name).touch()
    empty.mkdir()
    expected = {(row['configuration_id'], row['vector']) for row in rows if view.has_current_job(row)}
    assert expected == {(name, (1, 1)) for name in ('queued', 'memory', 'launch', 'starting', 'outcome')}
    with patch.object(view.store, 'attempt_owners', wraps=view.store.attempt_owners) as batch:
        assert view.current_job_keys(rows) == expected
        assert batch.call_count == 1
    assert view.store.cancel(view.method, queued.name)
    (empty/'OUTCOME.json').touch()
    assert view.current_job_keys(rows) == (expected - {('queued', (1, 1))}) | {('empty', (1, 1))}


def test_input_readiness_prefetch_leaves_scientific_queue_empty():
    view = DistributedExecutor.__new__(DistributedExecutor)
    view.method, view.controller_parallel, view.live_readiness_pool = 'FULL_PF', True, object()
    view.distributed = {'work_conserving_search': True}
    view.state = SimpleNamespace(cv=threading.Condition(), closed=False, budgets={'FULL_PF': 'UNLIMITED'})
    view._independent_local_host = lambda host: host == 'local'
    view._live_readiness_window = lambda: 8
    view._live_readiness_has_room = lambda: True
    view._user_stop_requested = lambda: False
    view._budget_reserved = lambda: False
    view._standby_has_task = view.has_current_job = lambda _: False
    view._candidate_preparation_ready = lambda _: True
    view.prior_run_dirs = []
    view.job_dir = lambda proposal: Path(proposal['configuration_id'])
    view.route = lambda _: {'kind': 'hchain_scoped_q3'}
    view.request = lambda proposal, *_: proposal
    checks = []
    view._eligibility_for = lambda request, job, **kwargs: checks.append((job, kwargs))
    view._enqueue = lambda *_a, **_k: (_ for _ in ()).throw(AssertionError('unexpected reservation'))
    proposals = [dict(configuration_id=str(i), vector=(1, 1)) for i in range(8)]
    view.prefetch_q3_readiness(proposals)
    view._user_stop_requested = lambda: True
    view.prefetch_q3_readiness(proposals[2:])
    assert checks == [(str(i), {'blocking': False, 'prefetch': True, 'readiness_only': True}) for i in range(2)]


def test_local_state_rpc_coalesces_concurrent_reports(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    from trottertracks.rpe_q3_store import JobStore
    from types import SimpleNamespace
    ex = DistributedExecutor.__new__(DistributedExecutor)
    ex.distributed = {'local_worker': {'host_id':'local'}}
    ex.store = JobStore(tmp_path/'queue.sqlite')
    from collections import Counter
    ex.state = SimpleNamespace(cv=threading.Condition(),metrics=Counter())
    ex.worker_contact_lock=threading.Lock();ex.worker_contact={}
    ex.worker_state_batch_lock=threading.Lock();ex.worker_state_write_lock=threading.Lock();ex.worker_state_batch=None
    ex.log=lambda **_:None
    for i in range(8):
        assert ex.store.reserve('TEST',str(i),{'artificial':True},8,True)
    owners = ex.store.claim('local',8)
    def packet(row, **extra):
        return dict({k:row[k] for k in ('job_id','attempt_id','request_sha256','host_id')},state='RUNNING') | extra
    packets=[packet(row) for row in owners]
    packets[1]['request_sha256']='foreign'
    # A state regression in one item must not block independent reports.
    ex.store.update('local',owners[2]['job_id'],owners[2]['attempt_id'],'COMPLETED_PENDING_TRANSFER')
    ex.store.complete('local',owners[3]['job_id'],owners[3]['attempt_id'],owners[3]['request_sha256'],{'a':'b'})
    with patch.object(ex.store,'report_worker_states',wraps=ex.store.report_worker_states) as write, ThreadPoolExecutor(8) as pool:
        with ex.worker_state_write_lock:
            futures=[pool.submit(ex.rpc,'/v1/state',p) for p in packets]
            deadline=time.monotonic()+5
            while time.monotonic()<deadline:
                with ex.worker_state_batch_lock:
                    if len(ex.worker_state_batch or [])==8:break
                time.sleep(.005)
            else:raise AssertionError('Fixture did not gather concurrent RPCs')
        assert futures[0].result(5)=={'ok':True}
        assert futures[1].result(5)=={'ok':True,'disposition':'STATE_OUTSIDE_CURRENT_RUN'}
        assert isinstance(futures[2].exception(5),ValueError)
        assert futures[3].result(5)['disposition']=='STATE_ALREADY_ACCEPTED'
        assert all(f.result(5)=={'ok':True} for f in futures[4:])
        assert write.call_count==1
    assert ex.state.metrics['worker_state_batch_items']==8
    assert ex.state.metrics['worker_state_batch_commits']==1
    # A normal notification must commit and respond even while the optimizer
    # holds its queue lock. The store still checks the exact owner.
    with ThreadPoolExecutor(1) as pool, ex.state.cv:
        assert pool.submit(ex.rpc,'/v1/state',packets[0]).result(3)=={'ok':True}
    assert [ex.store.row(o['job_id'])['state'] for o in owners]==[
        'RUNNING','ASSIGNED','COMPLETED_PENDING_TRANSFER','ACCEPTED']+['RUNNING']*4


def test_resume_restores_only_unowned_jobs_cancelled_during_current_handoff(tmp_path):
    from trottertracks.rpe_q3_store import JobStore
    part=tmp_path/'part';part.mkdir()
    store=JobStore(part/'distributed/QUEUE.sqlite3')
    def reserve(job,method='PR_DF'):
        request={'request_id':job,'method':method,'route':{'kind':'artificial'}}
        assert store.reserve(method,job,request,10,True)
    for job in ('old','close','stop','prune','owned','other'):reserve(job)
    assert store.cancel('PR_DF','old',cancellation={'reason':'EXECUTOR_CLOSE'})
    from trottertracks.rpe_q3_timing import stamp
    t=stamp()
    marker=part/'STOP_REQUESTED.json';marker.write_text(json.dumps({'reason':'PBS_BLOCK_HANDOFF',
                                      'requested_epoch':t['epoch'],'clock_id':t['clock_id']}))
    # The old cancellation predates the actual marker, even when the
    # filesystem timestamp is on a different clock.
    os.utime(marker,(1,1))
    assert store.row('old')['updated_epoch']<=t['epoch']
    for job,reason in (('close','EXECUTOR_CLOSE'),('stop','USER_STOP_REQUESTED'),('prune','CONFIGURATION_PRICE_PRUNED'),('owned','EXECUTOR_CLOSE')):
        assert store.cancel('PR_DF',job,cancellation={'reason':reason})
    (part/'worker/owned/attempt').mkdir(parents=True)
    assert set(store.restore_handoff_reservations(part))=={'close','stop'}
    assert all(store.row(job)['state']=='QUEUED' for job in ('close','stop','other'))
    assert all(store.row(job)['state']=='CANCELLED' for job in ('prune','owned','old'))
    assert store.restore_handoff_reservations(part)==[]


def test_handoff_restoration_uses_explicit_same_clock_legacy_boundary_and_no_new_reserves(tmp_path):
    from trottertracks.rpe_q3_store import JobStore
    from trottertracks.rpe_q3_timing import stamp
    part=tmp_path/'part';part.mkdir()
    store=JobStore(part/'distributed/QUEUE.sqlite3')
    def reserve(job,method):
        assert store.reserve(method,job,{'request_id':job,'method':method,
                              'route':{'kind':'artificial'}},5,True)
    reserve('q3','PR_DF');reserve('prep','PREPARATION:signal');reserve('other','FULL_PF')
    clock=stamp()
    (part/'STOP_REQUESTED.json').write_text(json.dumps({'reason':'PBS_BLOCK_HANDOFF'}))
    for job,method in [('q3','PR_DF'),('prep','PREPARATION:signal'),('other','FULL_PF')]:
        assert store.cancel(method,job,cancellation={'reason':'USER_STOP_REQUESTED'})
    reserve('new','FULL_PF')
    assert store.restore_handoff_reservations(part)==[]
    assert set(store.restore_handoff_reservations(part,handoff_epoch=clock['epoch'],
                                                   handoff_clock=clock['clock_id']))=={'q3','prep'}
    assert store.row('other')['state']=='CANCELLED'


def test_count_scope_hold_summary_records_only_bounds_and_exceeded_limits():
    from trottertracks.rpe_optimizer_concurrent import compact_hold_diagnostic
    scope=dict(reason='COUNT_ONLY_SCOPE_EXCEEDED',bounds={'maximum_round_outcomes':4356,
        'verification_pairs_upper':20,'transition_pairs_upper':101,'large_payload':'omit'},
        limits={'maximum_round_outcomes':4225,'maximum_verification_pairs':30},
        transition_limit=100,adapter_commit='fixed-adapter',route_commit='fixed-route',scientific_evaluation_calls=0)
    full=dict(reasons=['COUNT_ONLY_SCOPE_EXCEEDED'],host_decisions={},controller_scope=scope)
    summary=compact_hold_diagnostic(full)['controller_scope']
    assert summary['exceeded']==['maximum_round_outcomes','transition_pairs_upper']
    assert summary['limits']['maximum_transition_pairs']==100
    assert 'large_payload' not in summary['bounds']
    assert summary['adapter_commit']=='fixed-adapter' and summary['scientific_evaluation_calls']==0


def test_independent_controller_preserves_foreign_telemetry_but_never_offers_its_rss(monkeypatch):
    from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
    from trottertracks import rpe_q3_resources as R
    monkeypatch.setenv('RPE_PBS_INDEPENDENT_PREPARATION','1')
    monkeypatch.setattr(R,'physical_resource_host',lambda:'node-a')
    executor=object.__new__(DistributedExecutor)
    sample=dict(host='local',physical_host='node-b',peak_rss_bytes=100,elapsed_seconds=2,unique_event_bytes=90)
    filtered=executor._runtime_preparation_observation(sample)
    assert 'peak_rss_bytes' not in filtered and sample['peak_rss_bytes']==100
    assert filtered['elapsed_seconds']==2 and filtered['unique_event_bytes']==90
    assert 'peak_rss_bytes' not in executor._runtime_preparation_observation(dict(sample,physical_host=None))
    assert executor._runtime_preparation_observation(dict(sample,physical_host='node-a'))['peak_rss_bytes']==100
    # Another node of the same hardware type supplies a 1.25x upper bound;
    # a different or unrecorded type still supplies none.
    node=dict(cpu_count=96,affinity_cpu_count=96,mem_total_bytes=377*10**9,cpu_model='Fixture CPU')
    monkeypatch.setattr(R,'current_node_type',lambda:dict(node))
    same=dict(sample,resource_node_type=node,peak_pss_bytes=80,peak_pss_charge_bytes=80,pss_samples=3)
    bounded=executor._runtime_preparation_observation(same)
    assert (bounded['peak_rss_bytes'],bounded['peak_pss_charge_bytes'],bounded['pss_samples'])==(125,100,3)
    assert same['peak_rss_bytes']==100
    for other in (dict(node,cpu_model='Other CPU'),None):
        assert 'peak_rss_bytes' not in executor._runtime_preparation_observation(dict(same,resource_node_type=other))
    assert 'peak_rss_bytes' not in executor._runtime_preparation_observation(dict(same,physical_host=None))


def test_fixed_capability_holds_do_not_consume_native_preparation_wave():
    """Known incompatible compile/audit manifests cannot use a probe slot."""
    from trottertracks import rpe_preparation_worker as P

    ex = object.__new__(DistributedExecutor)
    ex.distributed = {'local_worker': {'prefetch_before_poll': True}}
    ex.preparation_probe_offsets = {}
    ex._native_readiness_enabled = lambda host: host == 'local'
    ex._preparation_probe_targets = lambda: {'local'}
    ex._host_supports_stage = lambda *_: True
    inspected = []
    ex.store = SimpleNamespace(preparation_states=lambda ids: inspected.extend(ids) or {})
    mismatch = 'ValueError: Selected preparation adapter does not provide the requested common capability'

    def record(job, sha, error=None):
        return dict(request=dict(request_id=job, preparation=dict(
            stage='compile', provider='HCHAIN_SCOPED', source={'commit': 'scientific-source'},
            required_adapter_files={'runner': sha})),
            decision=dict(request_sha256=job, eligible_host_ids=[]),
            failures={'local': error} if error else {}, failure_epochs={'local': 0})

    fixed = dict(host_id='local', preparation_adapter_manifest=dict(commit='fixed', files={'runner': 'valid'}))
    profile = dict(host_id='local', preparation_profiles=[
        dict(stage='compile', provider='HCHAIN_SCOPED', profile=fixed)])
    ex._configured_preparation_profile = lambda host: profile
    ex._pending_preparation_assignment = lambda row, host: dict(job_id=row['request']['request_id'])
    ex.preparation_pending = {f'old-{i}': record(f'old-{i}', 'old', mismatch) for i in range(6000)}
    ex.preparation_pending.update({
        'recovered': record('recovered', 'valid', mismatch),
        'transient': record('transient', 'old', 'worker unavailable'),
        'new': record('new', 'valid')})
    snapshot = deepcopy(ex.preparation_pending)
    with patch.object(P, 'check_required_adapter', wraps=P.check_required_adapter) as capability:
        wave = ex._pending_preparation_challenges('local', 3)
    assert wave == [{'job_id': job} for job in ('recovered', 'transient', 'new')]
    assert inspected == ['recovered', 'transient', 'new']
    assert capability.call_count == 2
    assert ex.preparation_pending == snapshot  # No changed hold/decision or reservation.

    # A matching replacement profile reopens the ordinary probe path;
    # a prior rejection is not permanently cached or converted into PASS.
    fixed['preparation_adapter_manifest']['files']['runner'] = 'old'
    ex.preparation_probe_offsets.clear()
    assert ex._pending_preparation_challenges('local', 2) == [
        {'job_id': 'old-0'}, {'job_id': 'old-1'}]


def test_native_pending_preparation_proofs_survive_large_queue_without_weakening_claim():
    from trottertracks import rpe_optimizer_concurrent as C
    from trottertracks import rpe_local_audit_pilot as pilot
    from trottertracks.rpe_q3_store import JobStore

    ex = object.__new__(DistributedExecutor)
    ex.distributed = {}
    ex.native_readiness_lock = threading.Lock()
    ex.native_readiness = {}
    ex.preparation_pending = {f'prep-{i}': {'decision': {'request_sha256': f'sha-{i}'}}
                              for i in range(6000)}
    t = time.monotonic()
    def proof(i, at=t, *, schema='RPE_PREPARATION_CURRENT_HOST_FINGERPRINT_V1'):
        return dict(request_sha256=f'sha-{i}', checked_at=at,
                    facts=dict(schema=schema, request_sha256=f'sha-{i}'))

    with patch.object(pilot, 'unified_binding', return_value={'job_id': 'fixture'}):
        with patch.object(C.time, 'monotonic', return_value=t):
            for start in range(0, 6000, 96):
                ex._record_native_readiness({f'prep-{i}': proof(i)
                                            for i in range(start, min(start+96, 6000))})
            # Other observations have their own original 4096-entry limit.
            ex._record_native_readiness({f'q-{i}': proof(i, schema='RPE_Q3_CURRENT_HOST_FINGERPRINT_V1')
                                         for i in range(4097)})
        with patch.object(C.time, 'monotonic', return_value=t+C.NATIVE_READINESS_SECONDS+1):
            facts = ex._native_worker_facts()
            assert len(facts) == 6000 + 4096
            assert all(f'prep-{i}' in facts for i in range(6000))
            assert 'q-0' not in facts and 'q-4096' in facts
            expected = dict(request_sha256='sha-0', eligible_host_ids=['local'],
                            host_fingerprints={'local': Q.digest(facts['prep-0'])})
            assert JobStore.eligible({}, expected, 'local', facts, 'prep-0', request_sha256='sha-0')
            assert not JobStore.eligible({}, expected, 'other', facts, 'prep-0', request_sha256='sha-0')
            assert not JobStore.eligible({}, expected, 'local', {'prep-0': proof(1)['facts']},
                                         'prep-0', request_sha256='sha-0')

            # A newer negative result revokes the prior PASS; a removed or
            # modified REQUEST cannot survive on the retained proof.
            ex._record_native_readiness({'prep-0': dict(request_sha256='sha-0', facts=None,
                                                       checked_at=time.monotonic())})
            ex.preparation_pending.pop('prep-1')
            ex.preparation_pending['prep-2']['decision']['request_sha256'] = 'changed'
            assert not ex._native_worker_facts(('prep-0', 'prep-1', 'prep-2'))
            assert not JobStore.eligible({}, expected, 'local', ex._native_worker_facts(),
                                         'prep-0', request_sha256='sha-0')
            ex._record_native_readiness({})
            assert 'prep-1' not in ex.native_readiness and 'prep-2' not in ex.native_readiness

    # Non-fixed/ordinary observations still expire on the original TTL.
    ex.native_readiness.clear()
    with patch.object(pilot, 'unified_binding', return_value=None):
        with patch.object(C.time, 'monotonic', return_value=t):
            ex._record_native_readiness({'prep-3': proof(3)})
            assert 'prep-3' in ex._native_worker_facts()
        with patch.object(C.time, 'monotonic', return_value=t+C.NATIVE_READINESS_SECONDS+1):
            ex._record_native_readiness({'prep-3': proof(3)})  # A late proof is not fresh.
            assert 'prep-3' not in ex._native_worker_facts()


def test_compact_preparation_scan_grows_past_proven_queue_without_changing_probe_order():
    ex = object.__new__(DistributedExecutor)
    ex.distributed = {'local_worker': {'prefetch_before_poll': True}}
    ex.preparation_probe_offsets = {}
    ex._native_readiness_enabled = lambda host: host == 'local'
    ex._preparation_probe_targets = lambda: {'local'}
    ex._host_supports_stage = lambda *_: True
    calls = []
    def states(ids):
        calls.append(len(ids))
        return {job: ('PREPARATION:compile', 'QUEUED') for job in ids}
    ex.store = SimpleNamespace(preparation_states=states)
    ex._pending_preparation_assignment = lambda record, host: dict(job_id=record['request']['request_id'])
    def record(job):
        return dict(request=dict(request_id=job),
                    decision=dict(request_sha256=job, eligible_host_ids=['local']),
                    reports={'local': job})
    ex.preparation_pending = {f'proved-{i}': record(f'proved-{i}') for i in range(6000)}
    fingerprints = {job: job for job in ex.preparation_pending}
    ex.preparation_pending.update({job: record(job) for job in ('new-1', 'new-2')})
    assert ex._pending_preparation_challenges('local', 2, fingerprints=fingerprints) == [
        {'job_id': 'new-1'}, {'job_id': 'new-2'}]
    assert sum(calls) == 6002
    assert len(calls) <= 8


def test_wide_preparation_probe_uses_cancelled_exceptions_for_exact_retained_passes():
    """The wide read avoids payload rows but retains cancellation, retry and ordering."""
    ex = object.__new__(DistributedExecutor)
    ex.preparation_probe_offsets = {}
    ex._native_readiness_enabled = lambda host: host == 'local'
    ex._preparation_probe_targets = lambda: {'local'}
    ex._host_supports_stage = lambda *_: True
    ex._pending_preparation_assignment = lambda row, host: dict(job_id=row['request']['request_id'])
    ex.state = SimpleNamespace(queue_feedback={'local': {'audit_prefetch_jobs': ['refresh']}})
    rows, fingerprints, ledger, full_reads, compact_reads = {}, {}, {}, [], []

    def add(job, state, *, current=True, report=True):
        proof = dict(schema='RPE_PREPARATION_CURRENT_HOST_FINGERPRINT_V1',
                     request_sha256=job if current else 'stale')
        if state is not None:
            ledger[job] = state
        fingerprints[job] = proof
        rows[job] = dict(request=dict(request_id=job), decision=dict(
            request_sha256=job, eligible_host_ids=['local']),
            reports={'local': proof} if report else {})

    for i in range(96):
        add(f'proved-{i}', ('QUEUED', 'ACCEPTED', None, 'RUNNING')[i % 4])
    ledger['proved-61'] = 'CANCELLED'
    add('inflight', 'QUEUED')
    add('refresh', 'QUEUED')
    add('stale', 'QUEUED', current=False, report=False)
    add('changed-report', 'QUEUED', report=False)
    ex.preparation_pending = rows

    def states(ids):
        full_reads.extend(ids)
        return {job: ('PREPARATION:audit', ledger[job]) for job in ids if job in ledger}

    def cancellations(ids):
        compact_reads.extend(ids)
        return {job for job in ids if ledger.get(job) == 'CANCELLED'}

    ex.store = SimpleNamespace(preparation_states=states, cancelled_job_ids=cancellations)
    args = dict(fingerprints=fingerprints, inflight={'inflight': 'inflight'},
                refresh_due={'refresh': 'refresh'})
    # The ordinary, non-widened scan provides the reference behaviour.
    ex.distributed = {}
    expected = ex._pending_preparation_challenges('local', 4, **args)
    assert [x['job_id'] for x in expected] == ['refresh', 'proved-61', 'stale', 'changed-report']
    ex.preparation_probe_offsets.clear()
    full_reads.clear()
    compact_reads.clear()
    ex.distributed = {'local_worker': {'prefetch_before_poll': True}}
    assert ex._pending_preparation_challenges('local', 4, **args) == expected
    assert len(compact_reads) >= 32
    assert 'proved-61' in compact_reads
    assert 'refresh' in full_reads and 'refresh' not in compact_reads
    assert 'stale' in full_reads and 'changed-report' in full_reads
    assert 'inflight' not in full_reads and 'inflight' not in compact_reads
    assert len(set(full_reads)) < len(rows) // 2


def test_empty_preparation_rotation_rests_until_inputs_change_or_time_passes():
    # H4 2026-12-12: every poll re-read all pending preparation states only
    # to return no challenge. An unchanged empty rotation now rests briefly.
    from trottertracks import rpe_optimizer_concurrent as C
    ex = object.__new__(DistributedExecutor)
    ex.distributed = {}
    ex.preparation_probe_offsets = {}
    ex._preparation_probe_targets = lambda: {'local'}
    ex._host_supports_stage = lambda *_: True
    ledger = {f'busy-{i}': 'RUNNING' for i in range(100)}
    reads = []
    ex.store = SimpleNamespace(preparation_states=lambda ids: reads.extend(ids) or
                               {job: ('PREPARATION:compile', ledger[job]) for job in ids if job in ledger})
    ex.preparation_pending = {job: dict(request={'request_id': job}, decision={'request_sha256': job})
                              for job in ledger}
    ex._pending_preparation_assignment = lambda record, host: dict(job_id=record['request']['request_id'])
    clock = [1000.]
    with patch.object(C.time, 'monotonic', side_effect=lambda: clock[0]):
        assert ex._pending_preparation_challenges('local', 2) == []
        assert len(reads) == 100
        reads.clear()
        assert ex._pending_preparation_challenges('local', 2) == []
        assert reads == []  # Unchanged inputs: no second full read.
        # A newly pending request changes the answer and is offered at once.
        ex.preparation_pending['new'] = dict(request={'request_id': 'new'}, decision={'request_sha256': 'new'})
        assert ex._pending_preparation_challenges('local', 2) == [{'job_id': 'new'}]
        reads.clear()
        # A state change in the ledger is picked up after the bounded rest.
        del ex.preparation_pending['new']
        assert ex._pending_preparation_challenges('local', 2) == []
        ledger['busy-7'] = 'QUEUED'
        assert ex._pending_preparation_challenges('local', 2) == []
        clock[0] += C.PREPARATION_EMPTY_SCAN_MAX_SECONDS + 1
        assert ex._pending_preparation_challenges('local', 2) == [{'job_id': 'busy-7'}]


def test_replayed_state_uses_contact_snapshot_only_until_owner_changes(tmp_path):
    from trottertracks import rpe_local_audit_pilot as pilot
    from trottertracks.rpe_q3_store import JobStore
    ex = object.__new__(DistributedExecutor)
    ex.distributed = dict(independent_local_search=True, execution_hosts=['local'])
    ex.worker_contact, ex.worker_contact_lock = {}, threading.Lock()
    ex.state = SimpleNamespace(cv=threading.Condition(), closed=False, failure=None)
    store = ex.store = JobStore(tmp_path/'test.db')
    assert store.reserve('PR_DF', 'job', dict(artificial=True), 2, True)
    row, = store.claim('local', 1)
    report = dict(host_id='local', job_id='job', attempt_id=row['attempt_id'],
                  request_sha256=row['request_sha256'], state='UNKNOWN')
    stale = dict(report, attempt_id='previous', detail={pilot.ENDED: True})
    with store._connection(write=True) as db:
        store._event(db, 'job', 'Q3_TECHNICAL_REQUEUED', dict(original=stale))
    proof = store.retired_attempt('job', 'local', 'previous', row['request_sha256'])
    assert proof
    read = store.attempt_owner
    expected = dict(ok=True, disposition='STATE_ALREADY_ACCEPTED', completion_sha256='f'*64)

    def race(job):
        before = read(job)
        assert not ex.state.cv._is_owned()
        store.complete_hashed('local', job, row['attempt_id'], row['request_sha256'], 'f'*64, outcome_status=O.PASS)
        # A previous owner was observed, then the current one completed.
        return dict(before, attempt_id='previous')

    with (patch.object(store, 'attempt_owner', side_effect=race),
          patch.object(store, 'report_worker_state', wraps=store.report_worker_state) as write):
        assert ex.rpc('/v1/state', report) == expected
        write.assert_called_once()
    with patch.object(store, 'report_worker_state', side_effect=AssertionError('unexpected writer')):
        for ex.state.closed in (False, True):
            assert ex.rpc('/v1/state', report) == expected
            assert ex.rpc('/v1/state', stale) == dict(ok=True, disposition='STATE_OUTSIDE_CURRENT_RUN',
                                                       retired_attempt=proof)
            assert ex.rpc('/v1/state', dict(report, request_sha256='wrong')) == dict(
                ok=True, disposition='STATE_OUTSIDE_CURRENT_RUN')
    assert read('job')['completion_sha256'] == 'f'*64


def test_empty_and_already_published_preparations_do_not_read_profile(tmp_path):
    ex = object.__new__(DistributedExecutor)
    ex.distributed = dict(preparation_profiles={'local': {}})
    ex.run_dir = tmp_path
    ex.state = SimpleNamespace(tasks={tmp_path/'jobs/PREPARATION:compile/job': SimpleNamespace(status='QUEUED')})
    proof = dict(request_sha256='fixed')
    ex.preparation_pending = {'job': dict(request=dict(preparation=dict(stage='compile')), reports={'local': proof})}
    with patch.object(ex, '_configured_preparation_profile', side_effect=AssertionError('profile read')):
        for fingerprints in ({}, {'job': proof}, {'no-longer-pending': proof}):
            assert not ex._check_pending_preparation_reports('local', fingerprints, {}, native=True)
        assert ex._check_pending_preparation_reports('local', {}, {'job': 'retry'}, native=True)['job'][2] == 'retry'


def test_draining_state_rechecks_external_attempt_replacement(tmp_path, monkeypatch):
    from trottertracks.rpe_q3_store import JobStore
    ex = object.__new__(DistributedExecutor)
    ex.distributed = dict(independent_local_search=True, execution_hosts=['local'])
    ex.worker_contact, ex.worker_contact_lock = {}, threading.Lock()
    ex.state = SimpleNamespace(cv=threading.Condition(), closed=True, failure=None)
    store = ex.store = JobStore(tmp_path/'test.db')
    assert store.reserve('PR_DF', 'job', dict(artificial=True), 2, True)
    row, = store.claim('local', 1)
    report = dict(host_id='local', job_id='job', attempt_id=row['attempt_id'],
                  request_sha256=row['request_sha256'], state='UNKNOWN')
    store.complete_hashed('local', 'job', row['attempt_id'], row['request_sha256'], 'f'*64,
                          outcome_status='UNKNOWN')
    read = store.attempt_owner
    ex.local_pbs_horizon = True
    ex._controller_rollover_part = tmp_path

    def race(job):
        before = read(job)
        if before['state'] == 'ACCEPTED':
            subprocess.run([sys.executable, '-c', """
import sys
from trottertracks.rpe_q3_store import JobStore
s = JobStore(sys.argv[1])
with s._connection(write=True) as db:
    db.execute("UPDATE jobs SET state='QUEUED',attempt_id=NULL,host_id=NULL,completion_sha256=NULL")
    s._event(db, 'job', 'Q3_TECHNICAL_REQUEUED', {})
assert s.claim('local', 1)
""", str(store.path)], check=True)
        return before
    monkeypatch.setattr(store, 'attempt_owner', race)
    assert ex.rpc('/v1/state', report) == dict(ok=True, disposition='STATE_OUTSIDE_CURRENT_RUN')
    assert read('job')['state'] == 'ASSIGNED' and read('job')['attempt_id'] != row['attempt_id']
