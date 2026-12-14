"""Artificial transport/process recovery checks; no H4 numerical leaf is run."""
from copy import deepcopy
import base64
import hashlib
import json
from pathlib import Path
import os
import sqlite3
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from trottertracks import rpe_q3_worker as W


def fixture(directory):
    profile = dict(host_id='worker-test', root=str(ROOT), work_dir=str(Path(directory) / 'spool'),
        interpreter=sys.executable, route_views={}, prefix_cache_directory=str(Path(directory) / 'prefix'), slots=1)
    request = dict(request_id='aabb0011', method='PR_DF', configuration_id='ARTIFICIAL', N_X=[2]*13, N_Y=[2]*13,
        expected=dict(configuration_id='ARTIFICIAL'),
        route=dict(kind='artificial', interpreter=sys.executable, view_commit=None,
            artificial=dict(weights=[1]*13, scale='1', tau='7', sleep_seconds=.08)))
    assignment = dict(job_id=request['request_id'], method=request['method'], attempt_id='attempt-1', request=request,
        request_sha256=W.digest(request), source_manifest=dict(commit=W.head(ROOT), files={
            'scripts/run_rpe_optimizer_q3_job.py':hashlib.sha256((ROOT/'scripts/run_rpe_optimizer_q3_job.py').read_bytes()).hexdigest()}),
        input_hashes=[], prefix_key='artificial-prefix')
    return profile, assignment


class FakeController:
    def __init__(self, assignment, lose_ack=False):
        self.assignment = assignment; self.offered = False; self.completed = None; self.messages = []; self.lose_ack = lose_ack
        self.complete_calls = 0

    def __call__(self, endpoint, payload):
        self.messages.append((endpoint, payload))
        if endpoint == '/v1/poll':
            assignments = [] if self.offered else [self.assignment]
            self.offered = True
            return dict(assignments=assignments, stop=False)
        if endpoint == '/v1/transfer-metric':
            return dict(ok=True)
        if endpoint == '/v1/state':
            return dict(ok=True)
        if endpoint == '/v1/attempt':
            return dict(ok=True,state='COMPLETED_PENDING_TRANSFER')
        if endpoint == '/v1/complete':
            self.complete_calls += 1
            duplicate = self.completed is not None
            if self.completed is not None:
                assert self.completed == payload
            self.completed = payload
            if self.lose_ack and self.complete_calls == 1:
                raise OSError('Artificial lost acknowledgement after server accepted result')
            return dict(ok=True, duplicate=duplicate)
        raise AssertionError(endpoint)


def finish(worker, timeout=8):
    deadline = time.monotonic()+timeout
    while worker.pending() and time.monotonic() < deadline:
        worker.tick(acquire=False); time.sleep(.015)
    if worker.pending():
        raise AssertionError('Artificial worker did not finish: '+str({str(p):W.read(p/'WORKER_STATE.json')for p in worker.records}))


class WorkerTests(unittest.TestCase):
    def test_local_preparation_checks_claim_once_before_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            for reject in (False, True):
                with self.subTest(reject=reject):
                    profile, assignment = fixture(tmp)
                    assignment['request']['route']['kind'] = 'preparation'
                    assignment['request']['preparation'] = dict(stage='signal')
                    assignment['request_sha256'] = W.digest(assignment['request'])
                    attempt = Path(tmp)/('rejected' if reject else 'accepted')/'attempt'
                    attempt.mkdir(parents=True)
                    W.atomic(attempt/'ASSIGNMENT.json', assignment)
                    W.atomic(attempt/'WORKER_PROFILE.json', profile)
                    W.save_state(attempt, 'STARTING')
                    modes = []

                    def adapter(profile, attempt, mode, output):
                        modes.append(mode)
                        if mode == 'dry-check':
                            self.assertEqual(W.read(attempt/'RESOLVED_REQUEST.json'), assignment['request'])
                            if reject:
                                return 2
                            W.atomic(output/'DRY_CHECK.json', dict(status='DRY_CHECK_PASS'))
                        else:
                            self.assertTrue((attempt/'SCIENTIFIC_STARTING.json').exists())
                            W.atomic(attempt/'PROCESS_RETURN.json', {})
                        return 0

                    with (patch.object(W.PBSAttempt, 'register'), patch.object(W.PBSAttempt, 'before_launch'),
                          patch.object(W.PBSAttempt, 'local_supervisor', return_value={'owner': 1}),
                          patch.object(W.PBSAttempt, 'independent_worker_part', return_value=Path(tmp)),
                          patch.object(W, 'validate_assignment', side_effect=AssertionError('repeated check')),
                          patch.object(W, '_run_adapter', side_effect=adapter),
                          patch.object(W, 'validate_completed', return_value=dict(status='PREPARATION_COMPLETE')),
                          patch.object(W, 'event')):
                        self.assertEqual(W.supervise(attempt), 2 if reject else 0)
                    self.assertEqual(modes, ['dry-check'] if reject else ['dry-check', 'execute'])
                    if reject:
                        self.assertFalse((attempt/'SCIENTIFIC_STARTING.json').exists())

    def test_shared_q3_route_restores_the_same_fixed_request_and_owner(self):
        from trottertracks.rpe_preparation_artifacts import ArtifactCache, reference_q3_assignment_route

        with tempfile.TemporaryDirectory() as tmp:
            profile, original = fixture(tmp)
            cache = ArtifactCache(Path(tmp)/'shared')
            profile['central_artifact_cache_directory'] = str(cache.root)
            for kind in ('pf_b_pf6', 'prdf_d2_common_entry', 'hchain_scoped_q3'):
                assignment = deepcopy(original)
                assignment['attempt_id'] = kind
                assignment['request']['route'] = dict(kind=kind, view_commit='a'*40)
                assignment['request_sha256'] = W.digest(assignment['request'])
                referenced = reference_q3_assignment_route(assignment, cache)
                self.assertNotIn('route', referenced['request'])
                self.assertEqual(referenced['request_sha256'], assignment['request_sha256'])
                worker = W.Worker(profile, 'http://controller')
                with patch.object(W, 'select_host_profile', return_value=profile):
                    try:
                        wrong = dict(referenced, request_sha256='a'*64)
                        with self.assertRaisesRegex(ValueError, 'Assignment request SHA256 differs'):
                            worker._acquire(wrong)
                        self.assertFalse(worker.records)
                        self.assertTrue(worker._shared_q3_route_cache_failed)
                        worker._acquire(referenced)
                        acquired = worker.work/assignment['job_id']/kind
                        self.assertEqual(W.read(acquired/'ASSIGNMENT.json'), assignment)
                        self.assertEqual(W.read(acquired/'ORIGINAL_REQUEST.json'), assignment['request'])
                        worker._acquire(assignment)
                    finally:
                        worker.close()
                # The next route case starts with an empty worker spool.
                profile['work_dir'] = str(Path(tmp)/kind)

    def test_fixed_pbs_q3_dispatch_preserves_the_selected_adapter_and_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = 'scripts/run_rpe_optimizer_q3_job.py'
            entry = root/'transport'/name
            entry.parent.mkdir(parents=True)
            entry.touch()
            original = str(root/'fixed'/name)
            command = [sys.executable,'-B',original,'--mode','execute','--route-views','views.json']
            adapter = dict(root=str(root/'fixed'), commit='06c50ce3628d7ce8b98c0cd04a54eb0c749557c8', files={name:'fixed'})
            previous = root/'previous'/name
            previous.parent.mkdir(parents=True)
            previous.touch()
            with patch.dict(os.environ, PBS_JOBID='test.job', RPE_PBS_TRANSPORT_ROOT=str(root/'previous')):
                for commit in (adapter['commit'], 'b'*40):
                    selected = dict(adapter, commit=commit)
                    for mode in ('dry-check', 'execute', 'collect'):
                        command[4] = mode
                        self.assertEqual(W.fixed_q3_command(command,mode,selected,transport_root=root/'transport'),
                            [*command[:2],str(entry),'--fixed-adapter',commit,*command[2:]])
                self.assertEqual(W.fixed_q3_command(command,'collect',None,transport_root=root/'transport'),command)
                same = [*command[:2],str(entry),*command[3:]]
                self.assertEqual(W.fixed_q3_command(same,'collect',dict(adapter,root=str(root/'transport')),
                                                   transport_root=root/'transport'),same)

    def test_phased_execute_requires_the_matching_attempt_owner(self):
        with tempfile.TemporaryDirectory() as tmp:
            attempt = Path(tmp)
            allocation = attempt/'allocation'
            identity = dict(job_id='job', attempt_id='attempt', request_sha256='request')
            owner = dict(identity, allocation_dir=str(allocation), pbs_job_id='test.job',
                         supervisor_pid=77, clock_id=W.stamp()['clock_id'])
            worker = object.__new__(W.Worker)
            worker.profile = {}
            worker.stop = W.threading.Event()
            W.exclusive(attempt/W.PBSAttempt.OWNER, owner)
            W.exclusive(attempt/W.AuditPilot.Q3_READY, owner)
            with (patch.object(W.AuditPilot,'unified_binding',return_value=dict(
                    job_id='test.job', allocation_dir=str(allocation))),
                  patch.object(W,'process_alive',return_value=True)):
                worker._permit_q3_execute(attempt,dict(identity,request_sha256='different'))
                self.assertFalse((attempt/W.AuditPilot.Q3_PERMIT).exists())
                worker.outside_current_run = {attempt: 0}
                worker._permit_q3_execute(attempt,identity)
                self.assertFalse((attempt/W.AuditPilot.Q3_PERMIT).exists())
                worker.outside_current_run.clear()
                worker.stop.set()
                worker._permit_q3_execute(attempt,identity)
                self.assertFalse((attempt/W.AuditPilot.Q3_PERMIT).exists())
                worker.stop.clear()
                worker._permit_q3_execute(attempt,identity)
            self.assertEqual(W.read(attempt/W.AuditPilot.Q3_PERMIT),owner)
            (attempt/W.AuditPilot.Q3_READY).unlink()
            with patch.object(W.time,'sleep',side_effect=AssertionError('valid permit did not wake supervisor')):
                W.wait_for_q3_execute(attempt,owner,lambda: None)
            (attempt/W.AuditPilot.Q3_READY).unlink()
            W.exclusive(attempt/W.PBSAttempt.REQUEST,owner)
            with self.assertRaises(W.PBSAttempt.AttemptStopped):
                W.wait_for_q3_execute(attempt,owner,lambda: None)

    def test_unstarted_pbs_q3_stops_with_run_but_survives_live_handoff(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)/'independent-search'
            part = run/'parts'/'part'
            allocation = run/'allocation'
            allocation.mkdir(parents=True)
            for reason in ('allocation', 'run', 'part', 'foreign_handoff', 'live_handoff', 'no_rollover_env'):
                with self.subTest(reason=reason):
                    attempt = part/'worker'/'job'/reason
                    attempt.mkdir(parents=True)
                    owner = dict(allocation_dir=str(allocation))
                    control = allocation/'CONTROL.json'
                    run_stop = run/'STOP_REQUESTED.json'
                    part_stop = part/'STOP_REQUESTED.json'
                    for path in (control, run_stop, part_stop):
                        path.unlink(missing_ok=True)
                    W.exclusive(control, dict(stop=reason == 'allocation', pause=True))
                    if reason == 'run':
                        W.exclusive(run_stop, dict(reason='USER_REQUESTED_STOP'))
                    marker = dict(reason='PBS_BLOCK_HANDOFF')
                    if reason not in ('part', 'no_rollover_env'):
                        marker['controller_rollover'] = dict(
                            protocol=W.PBSAttempt.CONTROLLER_ROLLOVER_PROTOCOL,
                            allocation=str(allocation if reason != 'foreign_handoff' else run/'other'))
                    W.exclusive(part_stop, marker)
                    # An already published permit may race with Stop. The
                    # supervisor checks the current stop before using it.
                    W.exclusive(attempt/W.AuditPilot.Q3_PERMIT, owner)
                    configured_part = '' if reason == 'no_rollover_env' else str(part)
                    with patch.dict(os.environ, {W.PBSAttempt.CONTROLLER_ROLLOVER_ENV:configured_part}):
                        if reason == 'live_handoff':
                            W.wait_for_q3_execute(attempt, owner, lambda: None)
                            self.assertFalse((attempt/W.PBSAttempt.INTERRUPTED).exists())
                        else:
                            with self.assertRaises(W.PBSAttempt.AttemptStopped):
                                W.wait_for_q3_execute(attempt, owner, lambda: None)
                            stopped = W.read(attempt/W.PBSAttempt.INTERRUPTED)
                            self.assertEqual(stopped['action'], 'BEFORE_ADAPTER_LAUNCH')
                            self.assertEqual(stopped['reason'], 'RUN_STOP_REQUESTED')
                            self.assertFalse((attempt/'SCIENTIFIC_STARTING.json').exists())

    def test_pbs_q3_observes_stop_after_permit_without_second_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            attempt = Path(directory)
            profile, assignment = fixture(directory)
            profile[W.AuditPilot.PHASED_Q3] = True
            W.exclusive(attempt/'WORKER_PROFILE.json', profile)
            W.exclusive(attempt/'ASSIGNMENT.json', assignment)
            W.save_state(attempt, 'STARTING')
            owner = dict(allocation_dir=directory)

            def adapter(profile, attempt, mode, output):
                self.assertEqual(mode, 'dry-check')
                W.exclusive(output/'DRY_CHECK.json', dict(status='DRY_CHECK_PASS'))
                return 0

            wait = W.wait_for_q3_execute

            def permitted_then_stopped(*args):
                wait(*args)
                W.exclusive(attempt/'CONTROL.json', dict(stop=True))

            W.exclusive(attempt/W.AuditPilot.Q3_PERMIT, owner)
            with (patch.object(W.PBSAttempt, 'register'),
                  patch.object(W.PBSAttempt, 'local_supervisor', return_value=owner),
                  patch.object(W, 'wait_for_q3_execute', side_effect=permitted_then_stopped),
                  patch.object(W, 'validate_assignment', return_value={}) as validated,
                  patch.object(W, '_run_adapter', side_effect=adapter)):
                self.assertEqual(W.supervise(attempt), 2)
            self.assertEqual(validated.call_count, 1)
            self.assertFalse((attempt/'SCIENTIFIC_STARTING.json').exists())
            self.assertEqual(W.read(attempt/W.PBSAttempt.INTERRUPTED)['reason'], 'RUN_STOP_REQUESTED')
            self.assertFalse(W.read(attempt/'WORKER_STATE.json')['detail']['automatic_retry'])

    def test_adapter_modes_reuse_fixed_file_observations_and_detect_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root/'readiness'
            cache.mkdir()
            adapter = root/'adapter.py'
            adapter.write_bytes(b'fixed input')
            commit = 'a'*40
            profile = dict(root=str(root), interpreter=sys.executable, adapter_root=str(root), route_views={},
                           adapter_manifest=dict(commit=commit,
                                                 files={adapter.name: hashlib.sha256(b'fixed input').hexdigest()}))
            with (patch.dict(os.environ, {W.Q3_READINESS_CACHE_ENV: str(cache)}),
                  patch('trottertracks.rpe_readiness_io.time.time_ns',
                        return_value=adapter.stat().st_ctime_ns + 2_000_000_000),
                  patch.object(W.subprocess, 'check_output', return_value=commit+'\n')):
                W._adapter_command(profile, root, 'dry-check', root/'dry')
                observations = {path: path.stat().st_mtime_ns for path in cache.glob('*.json')}
                self.assertTrue(observations)
                W._adapter_command(profile, root, 'execute', root)
                self.assertEqual(observations, {path: path.stat().st_mtime_ns for path in observations})
                adapter.write_bytes(b'changed fixed input')
                with self.assertRaisesRegex(ValueError, 'Adapter SOURCE hash differs'):
                    W._adapter_command(profile, root, 'execute', root)

    def test_exclusive_launch_marker_publishes_only_complete_json(self):
        from trottertracks import _pipeline_pbs_q3_worker as packaged

        for module in (W, packaged):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as directory:
                marker = Path(directory)/'SUPERVISOR_STARTED.json'
                def observe_partial_write(value, stream, **kwargs):
                    stream.write('{"pid":')
                    stream.flush()
                    self.assertFalse(marker.exists())
                    stream.write(str(value['pid']) + '}')

                with patch.object(module.json, 'dump', side_effect=observe_partial_write):
                    module.exclusive(marker, {'pid': 23})
                with self.assertRaises(FileExistsError):
                    module.exclusive(marker, {'pid': 45})
                self.assertEqual(module.read(marker), {'pid': 23})

    def test_legacy_partial_launch_marker_keeps_attempt_owned_during_poll(self):
        from trottertracks import _pipeline_pbs_q3_worker as packaged

        for module in (W, packaged):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as directory:
                profile, assignment = fixture(directory)
                profile['slot_policy'] = {'mode': 'auto', 'initial_slots': 1, 'max_slots': 1}
                worker = module.Worker(profile, 'http://127.0.0.1:1', transport=FakeController(assignment))
                try:
                    worker._acquire(assignment)
                    attempt, = worker.records
                    module.save_state(attempt, 'STARTING')
                    (attempt/'SUPERVISOR_STARTED.json').write_text('{"pid":')
                    worker._resource_offer()
                    self.assertEqual(worker._reconcile(attempt, assignment)['state'], 'UNKNOWN')
                    self.assertEqual(worker._resource_offer()['occupied'], 1)
                    self.assertFalse((attempt/'SCIENTIFIC_STARTING.json').exists())
                finally:
                    worker.close()

    def test_native_service_width_grows_and_launch_does_not_wait_for_transfer(self):
        from concurrent.futures import Future
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as directory:
            profile,assignment=fixture(directory)
            profile.update(slot_policy=dict(mode='auto',initial_slots=1,max_slots=8))
            worker=W.Worker(profile,'http://127.0.0.1:1')
            worker._open_native_lanes()
            self.addCleanup(worker.close)
            self.assertEqual(worker.slots,1)
            worker.slots=8
            launches=[];receipts=[]
            def submit(items):
                def call(fn,attempt,assignment):
                    items.append(attempt);return Future()
                return call
            for i in range(7):
                attempt=worker.work/f'job{i}'/'attempt';attempt.mkdir(parents=True)
                W.save_state(attempt,'ASSIGNED' if i else 'COMPLETED_PENDING_TRANSFER')
                worker.records[attempt]=assignment
            with patch.object(worker._native_launch,'submit',side_effect=submit(launches)), \
                 patch.object(worker._native_collection,'submit',side_effect=submit(receipts)), \
                 patch.object(worker,'_poll_assignments',return_value=0):
                worker.tick()
                worker.tick()
            self.assertEqual(len(launches),6)
            self.assertEqual(len(receipts),1)
            self.assertEqual(worker._native_launch._max_workers,8)

    def test_native_receipts_continue_at_zero_slots_and_skip_backoff(self):
        from concurrent.futures import Future
        with tempfile.TemporaryDirectory() as directory:
            profile,assignment=fixture(directory)
            profile.update(slot_policy=dict(mode='auto',initial_slots=1,max_slots=8))
            worker=W.Worker(profile,'http://127.0.0.1:1')
            worker._open_native_lanes()
            self.addCleanup(worker.close)
            worker.slots=0
            attempts=[]
            for i in range(5):
                attempt=worker.work/f'job{i}'/'attempt';attempt.mkdir(parents=True)
                W.save_state(attempt,'COMPLETED_PENDING_TRANSFER')
                worker.records[attempt]=assignment
                attempts.append(attempt)
            worker._transfer_backoff={a:(time.monotonic()+120,2) for a in attempts[:2]}
            with patch.object(worker._native_collection,'submit',side_effect=lambda *args: Future()), \
                 patch.object(worker,'_poll_assignments',return_value=0):
                worker.tick()
            self.assertEqual(list(worker._native_receipts),attempts[2:])

    def test_native_receipts_rotate_when_all_service_lanes_are_busy(self):
        from concurrent.futures import Future
        with tempfile.TemporaryDirectory() as directory:
            profile,assignment=fixture(directory)
            worker=W.Worker(profile,'http://127.0.0.1:1')
            worker._open_native_lanes()
            self.addCleanup(worker.close)
            attempts=[]
            for i in range(5):
                attempt=worker.work/f'job{i}'/'attempt';attempt.mkdir(parents=True)
                W.save_state(attempt,'COMPLETED_PENDING_TRANSFER')
                worker.records[attempt]=assignment
                attempts.append(attempt)
            with patch.object(worker._native_collection,'submit',side_effect=lambda *args: Future()), \
                 patch.object(worker,'_poll_assignments',return_value=0):
                worker.tick()
                self.assertEqual(list(worker._native_receipts),attempts[:2])
                for future in worker._native_receipts.values():future.set_result(None)
                worker.tick()
                self.assertEqual(list(worker._native_receipts),attempts[2:4])

    def test_local_result_receipt_requires_exact_adopted_completion(self):
        for case in ('accepted_on_restart','lost_ack','state_timeout','wrong_digest','unadopted','foreign','not_ok'):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                profile,assignment=fixture(directory)
                profile['local_result_manifest']=True
                worker=W.Worker(profile,'http://127.0.0.1:1')
                try:
                    attempt=worker.work/assignment['job_id']/assignment['attempt_id']
                    attempt.mkdir(parents=True)
                    W.atomic(attempt/'ASSIGNMENT.json',assignment)
                    W.atomic(attempt/'OUTCOME.json',{'artificial':True})
                    W.atomic(attempt/'PROCESS_RETURN.json',{'returncode':0})
                    W.save_state(attempt,'COMPLETED_PENDING_TRANSFER')
                    state=W.read(attempt/'WORKER_STATE.json')
                    expected=W.digest(W.result_bundle(attempt))
                    observed=dict(ok=True,disposition='STATE_ALREADY_ACCEPTED',
                                  completion_sha256=expected,publication_adopted=True)
                    if case=='wrong_digest':observed['completion_sha256']='wrong'
                    if case=='unadopted':observed.pop('publication_adopted')
                    if case=='foreign':observed['disposition']='STATE_OUTSIDE_CURRENT_RUN'
                    if case=='not_ok':observed['ok']=False
                    if case=='lost_ack':
                        worker._transfer_backoff={attempt:(time.monotonic()-1,2)}
                    def post(endpoint,payload):
                        if endpoint=='/v1/state':
                            self.assertEqual(payload['request_sha256'],assignment['request_sha256'])
                            if case=='state_timeout':raise OSError('Synthetic state reply timeout')
                            return dict(ok=True,disposition='STATE_ALREADY_ACCEPTED' if case!='lost_ack' else None)
                        if endpoint=='/v1/attempt':
                            self.assertEqual(payload['request_sha256'],assignment['request_sha256'])
                            return observed
                        if endpoint=='/v1/complete':
                            self.assertIn('local_files',payload)
                            if case=='wrong_digest':raise ValueError('Different completion')
                            return dict(ok=True,duplicate=True)
                        if endpoint=='/v1/transfer-metric':return dict(ok=True)
                        raise AssertionError(endpoint)
                    with patch.object(worker,'_reconcile',return_value=state), \
                         patch.object(worker,'_upload_artifacts') as upload, \
                         patch.object(worker,'_post',side_effect=post) as rpc:
                        worker._service_attempt(attempt,assignment)
                    endpoints=[call.args[0] for call in rpc.call_args_list]
                    self.assertIn('/v1/attempt',endpoints)
                    no_transfer=case in ('accepted_on_restart','lost_ack','state_timeout','foreign')
                    self.assertEqual('/v1/complete' not in endpoints,no_transfer)
                    self.assertEqual(not upload.called,no_transfer)
                    self.assertEqual(W.read(attempt/'WORKER_STATE.json')['state'],
                                     'COMPLETED_PENDING_TRANSFER' if case in ('wrong_digest','foreign') else 'TRANSFERRED')
                    if case=='foreign':self.assertIn(attempt,worker.outside_current_run)
                finally:worker.close()

    def test_local_running_result_coalesces_terminal_write_and_falls_back_after_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            profile, assignment = fixture(directory)
            profile['local_result_manifest'] = True
            worker = W.Worker(profile, 'http://127.0.0.1:1')
            try:
                attempt = worker.work/assignment['job_id']/assignment['attempt_id']
                attempt.mkdir(parents=True)
                W.atomic(attempt/'ASSIGNMENT.json', assignment)
                status = 'MODEL_BOUND_EXCEEDS_ADOPTED_THRESHOLD'
                W.atomic(attempt/'OUTCOME.json', {'status': status})
                W.atomic(attempt/'PROCESS_RETURN.json', {'returncode': 0})
                W.save_state(attempt, 'COMPLETED_PENDING_TRANSFER', outcome_status=status)
                state = W.read(attempt/'WORKER_STATE.json')
                worker.reported[attempt] = {'state': 'RUNNING', 'detail': {}}
                endpoints = []

                def post(endpoint, payload):
                    endpoints.append(endpoint)
                    if endpoint == '/v1/complete' and endpoints == ['/v1/complete']:
                        raise OSError('Synthetic transfer interruption')
                    return {'ok': True}

                with (patch.object(worker, '_reconcile', return_value=state),
                      patch.object(worker, '_upload_artifacts'),
                      patch.object(worker, '_post', side_effect=post)):
                    worker._service_attempt(attempt, assignment)
                    self.assertEqual(endpoints, ['/v1/complete'])
                    self.assertEqual(W.read(attempt/'WORKER_STATE.json')['state'], 'COMPLETED_PENDING_TRANSFER')
                    worker._transfer_backoff[attempt] = (0, 2)
                    worker._service_attempt(attempt, assignment)
                self.assertEqual(endpoints, ['/v1/complete', '/v1/state', '/v1/complete', '/v1/transfer-metric'])
                self.assertEqual(W.read(attempt/'WORKER_STATE.json')['state'], 'TRANSFERRED')
            finally:
                worker.close()

    def test_native_readiness_publishes_fast_result_without_waiting_and_reuses_exact_proof(self):
        from concurrent.futures import Future
        from types import SimpleNamespace
        worker=object.__new__(W.Worker);worker._native_proofs={};worker._native_probes={}
        worker.profile = {}
        worker.eligibility_challenges=[dict(job_id=j,request={'route':{'kind':'artificial'}}) for j in ('fast','slow')]
        submitted={}
        def submit(fn,item,report):
            future=Future();submitted[item['job_id']]=future;return future
        worker._native_readiness=SimpleNamespace(submit=submit)
        assert not worker._poll_readiness({'slots':2},True)['host_fingerprints']
        submitted['fast'].set_result(({'host_fingerprints':{'fast':{'verified':True}}},time.monotonic()))
        assert worker._poll_readiness({'slots':2},True)['host_fingerprints']=={'fast':{'verified':True}}
        assert worker._poll_readiness({'slots':2},True)['host_fingerprints']=={'fast':{'verified':True}}
        assert not submitted['slow'].done()
        worker.eligibility_challenges[0]=dict(worker.eligibility_challenges[0],changed=True)
        assert not worker._poll_readiness({'slots':2},True)['host_fingerprints']
        submitted['slow'].set_result(({'host_fingerprints':{'slow':{'verified':True}}},time.monotonic()-31))
        with patch.object(W, 'event') as log:
            assert not worker._poll_readiness({'slots':2},True)['host_fingerprints']
        log.assert_called_once_with(worker.profile, 'READINESS_EXPIRED_BEFORE_DELIVERY', count=1)

    def test_independent_native_readiness_shares_one_runtime_probe_per_poll(self):
        from concurrent.futures import Future
        from types import SimpleNamespace

        worker = object.__new__(W.Worker)
        worker.profile = {'parallel_hchain_readiness': True}
        worker._native_proofs, worker._native_probes = {}, {}
        worker.eligibility_challenges = [dict(job_id=job, request={'route': {'kind': 'artificial'}})
                                         for job in ('first', 'second')]
        submitted = {}

        def submit(fn, item, report, cache):
            future = Future()
            submitted[item['job_id']] = (cache, future)
            return future

        worker._native_readiness = SimpleNamespace(submit=submit)
        worker._poll_readiness({'slots': 2}, True)
        first_cache, first = submitted['first']
        assert first_cache is submitted['second'][0]
        first.set_result(({'host_fingerprints': {'first': {'verified': True}}}, time.monotonic()))
        assert not worker._poll_readiness({'slots': 0}, False)['host_fingerprints']
        worker.eligibility_challenges.append(dict(job_id='next', request={'route': {'kind': 'artificial'}}))
        assert worker._poll_readiness({'slots': 2}, True)['host_fingerprints'] == {'first': {'verified': True}}
        assert submitted['next'][0] is not first_cache
        assert not submitted['second'][1].done()

    def test_native_readiness_starts_next_wave_on_reply_without_repeating_probes(self):
        from concurrent.futures import Future
        from types import SimpleNamespace

        worker = object.__new__(W.Worker)
        worker.profile = {'parallel_hchain_readiness': True}
        worker.stop = threading.Event()
        worker._native_proofs, worker._native_probes = {}, {}
        worker.eligibility_challenges = [
            dict(job_id=job, request={'route': {'kind': 'artificial'}})
            for job in ('owned', 'light', 'failed')]
        submitted = []
        def submit(fn, item, report, cache):
            submitted.append(item['job_id'])
            return Future()
        worker._native_readiness = SimpleNamespace(submit=submit)
        response = dict(assignments=[dict(job_id='owned')])
        offer = dict(slots=3)
        worker._prefetch_delivered_readiness(dict(response, host_admission={'accepting':False}), offer)
        assert submitted == []
        worker._prefetch_delivered_readiness(response, offer, failed={'failed'})
        assert submitted == ['light']
        worker._prefetch_delivered_readiness(response, offer, failed={'failed'})
        assert submitted == ['light']

    def test_native_prefetch_never_waits_for_the_advisory_response(self):
        from concurrent.futures import Future
        from types import SimpleNamespace

        worker = object.__new__(W.Worker)
        worker.profile = {'parallel_hchain_readiness': True}
        worker.source_sha = 'fixed'
        worker.stop = threading.Event()
        worker._native_proofs, worker._native_probes = {}, {}
        worker._native_prefetch_request = None
        worker._native_prefetch_active = True
        worker._native_prefetch_checks = 0
        worker.eligibility_challenges = []
        scheduled, checks = [], []

        def request(fn, path, payload):
            assert path == '/v1/prefetch'
            assert payload['source_sha'] == 'fixed'
            future = Future()
            scheduled.append((payload, future))
            return future

        def submit(fn, item, report, cache):
            checks.append(item['job_id'])
            return Future()

        worker._native_prefetch = SimpleNamespace(submit=request)
        worker._native_readiness = SimpleNamespace(submit=submit)
        offer, payload = {'slots': 2}, {'host_fingerprints': {}}
        worker._prefetch_before_poll(offer, payload)
        worker._prefetch_before_poll(offer, payload)
        assert len(scheduled) == 1
        assert checks == []
        assert payload['native_prefetch_active'] is True
        challenge = dict(job_id='next', request_sha256='next-fixed', request={'route': {'kind': 'artificial'}})
        scheduled[0][1].set_exception(OSError('fixture: prefetch unavailable'))
        worker._prefetch_before_poll(offer, payload)
        assert payload['native_prefetch_active'] is False
        assert len(scheduled) == 2
        scheduled[1][1].set_result({'eligibility_challenges': [challenge]})
        worker._prefetch_before_poll(offer, payload)
        assert checks == ['next']
        assert payload['native_prefetch_active'] is True
        assert worker._native_prefetch_checks == 1
        assert scheduled[2][0]['readiness_inflight'] == {'next': 'next-fixed'}
        scheduled[2][1].set_result({'stop': True, 'eligibility_challenges': [challenge]})
        worker._prefetch_before_poll(offer, payload)
        assert worker.stop.is_set()
        assert len(scheduled) == 3
        assert checks == ['next']

    def test_native_prefetch_services_new_checks_while_assignment_reply_is_pending(self):
        from concurrent.futures import Future
        from types import SimpleNamespace

        worker = object.__new__(W.Worker)
        worker.profile = {'parallel_hchain_readiness': True, 'prefetch_before_poll': True}
        worker.source_sha, worker.stop = 'fixed', threading.Event()
        worker.eligibility_challenges = []
        worker._native_prefetch_active, worker._native_prefetch_checks = True, 0
        first_poll = Future()
        now = time.monotonic()
        worker._native_poll_request = (first_poll, {'slots': 1}, (now, now, now), False)
        report = dict(occupied=1, slots=0, readiness_headroom_limit=3)
        worker._resource_offer = lambda **_: report

        ready = dict(job_id='ready', request_sha256='ready-fixed')
        failed = dict(job_id='failed', request_sha256='failed-fixed')
        next_item = dict(job_id='next', request_sha256='next-fixed')
        done, rejected = Future(), Future()
        done.set_result(({'host_fingerprints': {'ready': {'request_sha256': 'ready-fixed'}}}, now))
        rejected.set_result(({'readiness_errors': {'failed': 'fixture: check failed'}}, now))
        worker._native_proofs = {}
        worker._native_probes = {'ready': (ready, done), 'failed': (failed, rejected)}
        worker._native_prefetch_request = Future()
        worker._native_prefetch_request.set_result(
            {'eligibility_challenges': [next_item, failed], 'separate_preparation': True})
        checks, requests = [], []

        def check(fn, item, offer, cache):
            checks.append(item['job_id'])
            return Future()

        def request(fn, endpoint, payload):
            requests.append((endpoint, payload))
            return Future()

        worker._native_readiness = SimpleNamespace(submit=check)
        worker._native_prefetch = SimpleNamespace(submit=request)
        worker._poll_assignments(True)

        assert not first_poll.done()
        assert worker._native_poll_request[0] is first_poll
        assert checks == ['next']
        assert requests[0][0] == '/v1/prefetch'
        assert requests[0][1]['host_fingerprints'] == {'ready': {'request_sha256': 'ready-fixed'}}
        assert requests[0][1]['readiness_inflight'] == {'next': 'next-fixed'}
        assert requests[0][1]['separate_preparation'] is True
        offer = {}
        worker._prefetch_before_poll(report, offer)
        assert offer['native_preparation_prefetch_active'] is True
        worker._native_prefetch_request.set_result({'prefetch_deferred': True, 'eligibility_challenges': []})
        offer = {'host_fingerprints': {}}
        worker._prefetch_before_poll(report, offer)
        assert offer['native_preparation_prefetch_active'] is True
        assert offer['native_prefetch_active'] is True
        worker._native_prefetch_request.set_exception(OSError('fixture disconnect'))
        offer = {'host_fingerprints': {}}
        worker._prefetch_before_poll(report, offer)
        assert offer['native_prefetch_active'] is False
        assert 'native_preparation_prefetch_active' not in offer
        assert worker._poll_readiness(report, True)['readiness_errors'] == {'failed': 'fixture: check failed'}

    def test_split_prefetch_applies_ready_reply_and_saves_the_other_when_full(self):
        from concurrent.futures import Future
        from types import SimpleNamespace

        worker = object.__new__(W.Worker)
        worker.profile = {'parallel_hchain_readiness': True}
        worker._native_split_prefetch = True
        worker._native_prefetch_active = worker._native_preparation_prefetch_active = True
        worker._native_prefetch_checks = 0
        worker.source_sha, worker.stop = 'fixed', threading.Event()
        worker._native_probes, worker._native_proofs = {}, {}
        worker.eligibility_challenges = []
        offers, checks = {}, []

        def request(fn, endpoint, payload):
            assert endpoint == '/v1/prefetch'
            future = Future()
            offers[payload['prefetch_scope']] = future
            return future

        def check(fn, item, report, cache):
            checks.append(item['job_id'])
            return Future()

        worker._native_prefetch = SimpleNamespace(submit=request)
        worker._native_readiness = SimpleNamespace(submit=check)
        report, payload = dict(slots=0, readiness_headroom_limit=1), dict(host_fingerprints={})
        worker._prefetch_before_poll(report, payload)
        assert set(offers) == {'q3', 'preparation'}
        old_q3 = offers['q3']
        old_q3.set_exception(OSError('fixture: one prefetch lane timed out'))
        worker._prefetch_before_poll(report, payload)
        assert offers['q3'] is not old_q3
        assert payload['native_prefetch_active'] is True
        assert payload['native_preparation_prefetch_active'] is True
        q3 = dict(job_id='q', request_sha256='q-fixed', request={'route': {'kind':'hchain_scoped_q3'}})
        next_q3 = dict(q3, job_id='q2', request_sha256='q2-fixed')
        prep = dict(job_id='p', request_sha256='p-fixed', request={'route': {'kind':'preparation'}})
        offers['preparation'].set_result(dict(eligibility_challenges=[prep], separate_preparation=True))
        worker._prefetch_before_poll(report, payload)
        assert checks == ['p'] and not offers['q3'].done()
        offers['q3'].set_result(dict(eligibility_challenges=[q3, next_q3]))
        worker._prefetch_before_poll(report, payload)
        assert worker._native_prefetch_request is offers['q3']
        worker._native_probes.clear()
        worker._prefetch_before_poll(report, payload)
        assert checks == ['p', 'q']
        assert worker._native_prefetch_request is offers['q3']
        worker._native_probes.clear()
        worker._prefetch_before_poll(report, payload)
        assert checks == ['p', 'q', 'q2']
        worker._native_preparation_prefetch_request = Future()
        worker._native_preparation_prefetch_request.set_result(dict(eligibility_challenges=[prep],
            _prefetch_received_monotonic=time.monotonic()-W.NATIVE_READINESS_SECONDS-1))
        worker._prefetch_before_poll(report, payload)
        assert worker._native_preparation_prefetch_request is None
        assert checks == ['p', 'q', 'q2']
        worker._native_prefetch_request = Future()
        worker._native_prefetch_request.set_result(dict(stop=True))
        worker._prefetch_before_poll(report, payload)
        assert worker.stop.is_set()
        assert worker._native_prefetch_request is None

    def test_native_q3_refill_tracks_turnover_and_only_counts_usable_proofs(self):
        from collections import deque

        worker = object.__new__(W.Worker)
        worker.poll_seconds = 1
        worker._native_q3_check_seconds = worker._native_q3_dispatch_seconds = 2
        worker._native_q3_completion_times = deque(100-i for i in range(30))
        worker._native_proofs = {
            'ready': ({}, {}, 115),
            'expires-during-dispatch': ({}, {}, 101),
            'preparation': ({'route': {'kind': 'preparation'}}, {}, 115),
        }
        worker._native_probes = {'checking': ({}, None)}
        report = {'slots': 0}
        with patch.object(W.time, 'monotonic', return_value=100):
            assert worker._native_q3_prefetch_limit(report, 16, 0) == 3
            assert worker._native_q3_prefetch_limit(report, 16, 8) == 9
            assert worker._native_q3_prefetch_limit(report, 6, 8) == 4
            worker._native_q3_completion_times = deque([98])
            assert worker._native_q3_prefetch_limit(report, 16, 0) == 1
            worker._native_q3_completion_times = deque([50])
            assert worker._native_q3_prefetch_limit(report, 16, 0) is None

    def test_native_completed_readiness_is_sent_without_another_poll(self):
        from concurrent.futures import Future, ThreadPoolExecutor
        from types import SimpleNamespace

        worker = object.__new__(W.Worker)
        worker.profile = {}
        worker.source_sha = 'fixed'
        worker.stop = threading.Event()
        worker._native_proofs, worker._native_probes = {}, {}
        worker._native_publications = {}
        worker._native_publishing = False
        worker._native_publication_lock = threading.Lock()
        observed = threading.Event()
        replies = []
        check = Future()
        worker._native_readiness = SimpleNamespace(submit=lambda *_: check)
        worker.eligibility_challenges = [dict(job_id='next', request_sha256='exact',
                                              request=dict(route=dict(kind='artificial')))]

        def post(path, payload):
            replies.append((path, payload))
            observed.set()
            return dict(ok=True)

        worker._post = post
        with ThreadPoolExecutor(max_workers=1) as lane:
            worker._native_publication_lane = lane
            worker._submit_native_readiness(worker.eligibility_challenges, {'slots': 1})
            checked_at = time.monotonic()
            facts = dict(request_sha256='exact')
            check.set_result(({'host_fingerprints': {'next': facts}}, checked_at))
            assert observed.wait(3)
            assert replies == [('/v1/readiness', dict(source_sha='fixed', observations={
                'next': dict(request_sha256='exact', checked_at=checked_at, facts=facts)}))]
            assert worker._native_proofs == {}
            assert worker._poll_readiness({'slots': 1}, True)['host_fingerprints'] == {'next': facts}

    def test_native_readiness_keeps_a_preparation_check_moving_during_q3_refill(self):
        from concurrent.futures import Future
        from types import SimpleNamespace

        worker = object.__new__(W.Worker)
        worker.profile = {'parallel_hchain_readiness': True}
        worker._native_proofs, worker._native_probes = {}, {}
        worker._native_readiness = SimpleNamespace(submit=lambda *_: Future())
        challenges = [dict(job_id=job, request=dict(route=dict(kind=kind)))
                      for job,kind in (('q1','hchain_scoped_q3'), ('q2','hchain_scoped_q3'),
                                       ('compile1','preparation'), ('compile2','preparation'))]
        worker._submit_native_readiness(challenges, {'slots':2})
        self.assertEqual(list(worker._native_probes), ['q1','q2','compile1'])
        worker._submit_native_readiness(challenges, {'slots':2})
        self.assertEqual(list(worker._native_probes), ['q1','q2','compile1'])

    def test_independent_pbs_readiness_uses_live_cpu_and_memory_instead_of_execution_slots(self):
        from concurrent.futures import Future
        from types import SimpleNamespace

        worker = object.__new__(W.Worker)
        worker.host_id = 'local'
        worker.profile = {'parallel_hchain_readiness': True}
        worker._native_readiness_workers = 94
        worker._native_proofs, worker._native_probes = {}, {}
        worker._native_readiness = SimpleNamespace(submit=lambda *_: Future())
        challenges = [dict(job_id=f'q{i}', request=dict(route=dict(kind='hchain_scoped_q3')))
                      for i in range(30)]
        challenges += [dict(job_id='audit', request=dict(route=dict(kind='preparation')))]
        gib = 1024**3
        report = dict(slots=0, occupied_cpu_cores=106.37, resources=dict(
            machine_cpu_count=96, allowed_cpu_count=94, allocation_bounds_complete=True,
            machine_mem_available_bytes=74*gib))
        with patch.dict(os.environ, {'PBS_JOBID':'fixture', 'RPE_PBS_INDEPENDENT_PREPARATION':'1'}), \
             patch.object(W.Resources, 'node_cpu_ticks', side_effect=[(0, 0), (747, 1000), (1494, 2000), (2241, 3000)]):
            worker._update_readiness_headroom(report)
            assert report['readiness_headroom_limit'] == 1  # First tick has no CPU delta.
            worker._update_readiness_headroom(report)
            assert report['readiness_headroom_limit'] == 22
            worker._submit_native_readiness(challenges, report)
            assert len(worker._native_probes) == 22

            report['slots'] = 50
            report['resources']['remaining_group_memory_bytes'] = 2*gib
            worker._update_readiness_headroom(report)
            assert report['readiness_headroom_limit'] == 1
            worker._submit_native_readiness(challenges, report)
            assert len(worker._native_probes) == 22  # Existing checks drain with no additions.
            worker._native_probes.clear()
            worker._submit_native_readiness(challenges, report)
            assert list(worker._native_probes) == ['audit']

            # When live admission is selected, physical free memory outside
            # the PBS grant is unavailable to readiness checks too.
            worker.profile.update(host_id='local', pbs_live_headroom_scheduling=True,
                                  slot_policy=dict(resource_limits=dict(memory_bytes=300*gib)))
            report['resources'].pop('remaining_group_memory_bytes')
            report['resources']['machine_mem_total_bytes'] = 372*gib
            with patch.dict(os.environ, {'RPE_PBS_Q3_ALLOCATION_DIR':'/synthetic-allocation'}):
                worker._update_readiness_headroom(report)
            assert report['readiness_headroom_limit'] == 1

    def test_shared_node_lane_readiness_counts_only_its_own_tasks(self):
        # H8, 2026-12-10: two 48-CPU lanes on one 96-CPU node each compared
        # their share with the node-wide 49% and kept one readiness check.
        worker = object.__new__(W.Worker)
        worker.host_id = 'local'
        worker.profile = {'parallel_hchain_readiness': True,
                          'slot_policy': dict(resource_limits=dict(cpu_count=48, shared_node_cpu_count=96))}
        worker._native_readiness_workers = 48
        report = dict(slots=0, resources=dict(machine_cpu_count=96, allowed_cpu_count=48,
                      allocation_bounds_complete=True, machine_mem_available_bytes=300*1024**3))
        own = [dict(state='RUNNING', observed_cpu_cores=1.0)]*30 + [dict(state='TRANSFERRED', observed_cpu_cores=1.0)]*9
        with patch.dict(os.environ, {'PBS_JOBID':'fixture', 'RPE_PBS_INDEPENDENT_PREPARATION':'1'}), \
             patch.object(W.Resources, 'node_cpu_ticks', side_effect=[(0, 0), (490, 1000), (980, 2000)]):
            worker._update_readiness_headroom(report, own)
            worker._update_readiness_headroom(report, own)
            assert report['readiness_headroom_limit'] == 18  # min(48-30, 96-47)
            worker.profile['slot_policy']['resource_limits'].pop('shared_node_cpu_count')
            worker._update_readiness_headroom(report, own)
            assert report['readiness_headroom_limit'] == 1

    def test_readiness_cpu_baseline_averages_the_recent_window(self):
        # H4, 2026-12-10: the per-poll CPU swung the dry-check headroom
        # between 11 and 82 within one short-Q3 wave.
        worker = object.__new__(W.Worker)
        worker.profile = {}
        assert worker._readiness_cpu_baseline((0, 0), now=0.) is None
        assert worker._readiness_cpu_baseline((10, 100), now=20.) == (0, 0)
        assert worker._readiness_cpu_baseline((90, 200), now=40.) == (0, 0)
        assert worker._readiness_cpu_baseline((100, 300), now=61.) == (0, 0)
        # The newest sample at least 60 s old becomes the baseline.
        assert worker._readiness_cpu_baseline((110, 400), now=81.) == (10, 100)
        assert worker._readiness_cpu_baseline((120, 500), now=200.) == (110, 400)
        assert len(worker._readiness_cpu_samples) == 2
        # A missing tick restarts the window instead of mixing clocks.
        assert worker._readiness_cpu_baseline(None, now=201.) == (110, 400)
        assert worker._readiness_cpu_baseline((130, 600), now=202.) is None
        # A zero window restores the previous per-poll measurement.
        worker.profile = {'readiness_cpu_average_seconds': 0}
        assert worker._readiness_cpu_baseline((140, 700), now=203.) == (130, 600)
        assert worker._readiness_cpu_baseline((150, 800), now=204.) == (140, 700)

    def test_readiness_headroom_uses_averaged_cpu_not_the_last_interval(self):
        worker = object.__new__(W.Worker)
        worker.host_id = 'local'
        worker.profile = {'parallel_hchain_readiness': True}
        worker._native_readiness_workers = 94
        report = dict(slots=0, resources=dict(machine_cpu_count=96, allowed_cpu_count=94,
                      allocation_bounds_complete=True, machine_mem_available_bytes=300*1024**3))
        clock = iter([0., 30., 60.])
        # 20% busy for 30 s, then 90% busy for the next 30 s.
        with patch.dict(os.environ, {'PBS_JOBID':'fixture', 'RPE_PBS_INDEPENDENT_PREPARATION':'1'}), \
             patch.object(W.Resources, 'node_cpu_ticks', side_effect=[(0, 0), (200, 1000), (1100, 2000)]), \
             patch.object(W.time, 'monotonic', side_effect=lambda: next(clock)):
            worker._update_readiness_headroom(report)
            worker._update_readiness_headroom(report)
            assert report['readiness_headroom_limit'] == 74  # 94 - 20% of 96
            worker._update_readiness_headroom(report)
            # 55% over 60 s rather than the last interval's 90%.
            assert report['readiness_headroom_limit'] == 41

    def test_assignment_reply_received_during_offer_is_reconciled_in_the_same_tick(self):
        from concurrent.futures import Future
        from types import SimpleNamespace

        worker = object.__new__(W.Worker)
        worker.profile, worker.source_sha, worker.stop = {}, 'fixed', threading.Event()
        worker.records, worker._terminal_resources, worker.slots = {}, {}, 2
        worker._cached_prefixes = lambda: []
        worker._artifact_inventory_payload = lambda: {}
        worker._poll_readiness = lambda *args, **kwargs: {}
        submitted, finished = [], []
        worker._native_assignment_poll = SimpleNamespace(
            submit=lambda fn, payload: submitted.append(payload) or Future())
        worker._native_poll_wakeup = threading.Event()
        worker._finish_assignment_poll = lambda *args: finished.append(args)
        now = time.monotonic()
        for slots, polls in ((0, 0), (2, 1)):
            reply = Future()
            pending_payload = {'slots': 1}
            worker._native_poll_request = (reply, pending_payload, (now, now, now), False)
            report = dict(occupied=1, slots=slots)

            def offer(*, pending_poll=None, reply=reply, report=report):
                assert pending_poll is pending_payload  # the reservation is still charged
                reply.set_result(({'assignments': []}, now))
                return report

            worker._resource_offer = offer
            submitted.clear(); finished.clear()
            with patch.object(W.Preparation, 'cached_metadata_bundle_hashes', return_value=[]):
                worker._poll_assignments(True)
            assert len(finished) == 1 and finished[0][2] is pending_payload
            # A conservative offer without slots waits for the next measurement.
            assert len(submitted) == polls
            if polls:
                assert submitted[0]['slots'] == 2
                request = worker._native_poll_request[0]
                assert not worker._native_poll_wakeup.is_set()
                request.set_result(({}, now))
                assert worker._native_poll_wakeup.is_set()
            else:
                assert worker._native_poll_request is None

    def test_live_cpu_accounting_is_averaged_between_usage_events(self):
        worker = object.__new__(W.Worker)
        worker._note_live_cpu_accounting(dict(wait='CPU_CAPACITY_WAIT', cpu_accounting=dict(
            allowed_cpu=48, observed_cpu=48., unseen_start_cpu=2., initial_available_cpu=-2., available_cpu=-2.,
            shared_node_cpus=96, own_observed_cpu=30.)))
        worker._note_live_cpu_accounting(dict(wait=None, offer_limit=dict(stop='DEMAND_EXHAUSTED'), cpu_accounting=dict(
            allowed_cpu=48, observed_cpu=44., unseen_start_cpu=0., initial_available_cpu=4., available_cpu=0.,
            shared_node_cpus=96, own_observed_cpu=26.)))
        summary = worker._live_cpu_accounting_summary()
        assert summary == dict(offers=2, cpu_wait_offers=1, shared_node_cpus=96, mean_allowed_cpu=48,
                               mean_observed_cpu=46., mean_unseen_start_cpu=1., mean_own_observed_cpu=28.,
                               mean_initial_available_cpu=1., mean_available_cpu=-1.)
        worker._live_cpu_accounting = None
        assert worker._live_cpu_accounting_summary() == {}

    def test_independent_pbs_utilization_records_periodic_counts_with_stable_capacity(self):
        worker = object.__new__(W.Worker)
        worker._resource_host = 'fixture-node'
        worker.profile = {'host_id':'local'}
        report = dict(resources=dict(machine_mem_total_bytes=100, machine_mem_available_bytes=25),
                      feedback=dict(ready_jobs_now=3, wait_counts={'WORKER_READINESS_CHECK_WAIT':4}),
                      stage='MEASURED_TASK_HEADROOM')
        with patch.dict(os.environ, {'PBS_JOBID':'fixture-job'}), \
             patch.object(W.time, 'monotonic', side_effect=[10., 59., 70.]), \
             patch.object(W, 'stamp', return_value={'clock_id':'fixture','monotonic':80.}), \
             patch.object(W.Resources, 'node_cpu_ticks', side_effect=[(10,100),(60,160)]), \
             patch.object(W, 'event') as emit:
            for _ in range(3):
                worker._record_pbs_utilization(report, [])
        self.assertEqual(emit.call_count, 2)
        record = emit.call_args.kwargs
        self.assertEqual(record['interval_seconds'], 60.)
        self.assertEqual(record['node_cpu_percent'], 83.3)
        self.assertEqual(record['node_max_resource_percent'], 83.3)
        self.assertEqual(record['wait_counts'], {'WORKER_READINESS_CHECK_WAIT':4})

    def test_mixed_compile_repoll_after_503_with_assigned_job(self):
        with tempfile.TemporaryDirectory() as directory:
            profile, item = fixture(directory)
            profile['slot_policy'] = dict(mode='auto', initial_slots=1, separate_task_resources=True,
                                          pack_measured_task_classes=True, mixed_hchain_compile_shape_trials=True)
            worker = W.Worker(profile, 'http://127.0.0.1:1')
            self.addCleanup(worker.close)
            worker.resource_snapshot = lambda: dict(allowed_cpu_count=8, allowed_memory_bytes=2**32)
            attempt = worker.work/item['job_id']/item['attempt_id']
            attempt.mkdir(parents=True)
            worker.records[attempt] = item
            W.atomic(attempt/'WORKER_PROFILE.json', profile)
            W.save_state(attempt, 'ASSIGNED')
            offline = W.urllib.error.HTTPError('/v1/poll', 503, 'busy', {}, None)
            with patch.object(worker, '_post', side_effect=[offline, dict(assignments=[], stop=False)]) as post:
                self.assertEqual(worker._poll_assignments(True), 1)
                self.assertEqual(worker._poll_assignments(True), 1)
            self.assertEqual([call.args[0] for call in post.call_args_list], ['/v1/poll'] * 2)
            for call in post.call_args_list:
                self.assertEqual(call.args[1]['slots'], 0)
            self.assertEqual(W.read(attempt/'WORKER_STATE.json')['state'], 'ASSIGNED')

    def test_native_resource_offer_does_not_reread_transferred_history(self):
        with tempfile.TemporaryDirectory() as directory:
            profile,assignment=fixture(directory)
            worker=W.Worker(profile,'http://127.0.0.1:1')
            self.addCleanup(worker.close)
            attempt=worker.work/'job'/'attempt';attempt.mkdir(parents=True)
            W.save_state(attempt,'TRANSFERRED');worker.records[attempt]=assignment
            assert worker._resource_offer()['occupied']==0
            real_read=W.read
            def no_terminal(path):
                assert attempt not in Path(path).parents
                return real_read(path)
            with patch.object(W,'read',side_effect=no_terminal):
                assert worker._resource_offer()['occupied']==0
                assert worker._cached_prefixes()==['artificial-prefix']
                assert not worker.pending()

    def test_live_pbs_poll_delivers_readiness_while_owned_pss_is_pending(self):
        from concurrent.futures import Future
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
                'PBS_JOBID': 'fixture.pbs', 'RPE_PBS_Q3_ALLOCATION_DIR': '/synthetic-allocation',
                'RPE_PBS_INDEPENDENT_PREPARATION': '1'}):
            profile, assignment = fixture(directory)
            gib = 1024**3
            profile.update(host_id='local', parallel_hchain_readiness=True, pbs_live_headroom_scheduling=True,
                           slot_policy=dict(mode='auto', initial_slots=2, pss_memory_accounting=True,
                                            resource_limits=dict(cpu_count=8, memory_bytes=64*gib)))
            worker = W.Worker(profile, 'http://127.0.0.1:1')
            self.addCleanup(worker.close)
            attempt = worker.work/assignment['job_id']/assignment['attempt_id']
            attempt.mkdir(parents=True)
            worker.records[attempt] = assignment
            W.atomic(attempt/'WORKER_PROFILE.json', profile)
            W.save_state(attempt, 'RUNNING')
            worker._open_native_lanes()
            worker._native_pss_sampling.shutdown()

            pss = Future()
            worker._native_pss_sampling = SimpleNamespace(submit=lambda *args: pss, shutdown=lambda **kwargs: None)
            next_job = dict(job_id='next', request={'route': {'kind': 'artificial'}})
            proof = {'verified': True}
            checked = Future()
            checked.set_result(({'host_fingerprints': {'next': proof}}, time.monotonic()))
            worker.eligibility_challenges = [next_job]
            worker._native_probes['next'] = (next_job, checked)
            worker.resource_snapshot = lambda: dict(clock=W.stamp(), allocation_bounds_complete=True,
                allowed_cpu_count=8, machine_cpu_count=8, allowed_memory_bytes=64*gib,
                machine_mem_total_bytes=64*gib, machine_mem_available_bytes=32*gib)
            rss = dict(rss_bytes=2*gib, cpu_seconds=1., cpu_sample_consistent=True)
            with patch.object(W, 'launch_pids', return_value=[123]), \
                 patch.object(W, 'process_alive', return_value=True), \
                 patch.object(W.Resources, 'owned_tree_sample', return_value=rss) as sample, \
                 patch.object(worker, '_post', return_value={'eligibility_challenges': [next_job]}) as poll:
                worker._poll_assignments(True)
                worker._native_poll_request[0].result(timeout=2)
                self.assertFalse(pss.done())
                sample.assert_called_once_with(123)
                self.assertEqual(poll.call_args.args[1]['host_fingerprints'], {'next': proof})

                # A slow PSS result retains its actual sampling time. It may
                # contribute a peak observation but cannot act as current RSS.
                sampled_at = W.stamp()
                sampled_at['monotonic'] -= 20
                pss.set_result((sampled_at, dict(pss_bytes=gib)))
                worker._resource_offer()
                observation = W.read(attempt/'OWNED_RESOURCES.json')
                self.assertEqual(observation['peak_pss_bytes'], gib)
                self.assertIsNone(observation['current_pss_bytes'])
                self.assertEqual(observation['pss_last_attempt']['monotonic'], sampled_at['monotonic'])

    def test_live_pbs_slot_log_keeps_counts_without_copying_the_ready_queue(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
                'PBS_JOBID': 'fixture.pbs', 'RPE_PBS_Q3_ALLOCATION_DIR': '/synthetic-allocation',
                'RPE_PBS_INDEPENDENT_PREPARATION': '1'}):
            profile, _ = fixture(directory)
            gib = 1024**3
            profile.update(host_id='local', pbs_live_headroom_scheduling=True,
                           slot_policy=dict(mode='auto', initial_slots=2,
                                            resource_limits=dict(cpu_count=8, memory_bytes=64*gib)))
            worker = W.Worker(profile, 'http://127.0.0.1:1')
            self.addCleanup(worker.close)
            worker.resource_snapshot = lambda: dict(clock=W.stamp(), allocation_bounds_complete=True,
                allowed_cpu_count=8, machine_cpu_count=8, allowed_memory_bytes=64*gib,
                machine_mem_total_bytes=64*gib, machine_mem_available_bytes=32*gib)
            W.atomic(worker.work/'CAPACITY_FEEDBACK.json', dict(resource_host=worker._resource_host,
                ready_jobs_now=32, declared_task_class_resources={'compile': {'description': 'x'*32768}}))
            with patch.object(W, 'event') as emit:
                offer = worker._resource_offer()
            log, = [call.kwargs for call in emit.call_args_list if call.args[1] == 'SLOT_CAPACITY_DECISION']
            self.assertEqual(log['feedback']['ready_jobs_now'], 32)
            self.assertEqual(log['live_headroom']['launch_window'], offer['pbs_live_headroom']['launch_window'])
            for key in ('launch_guard_bytes', 'offer_bounds', 'offer_limit'):
                self.assertEqual(log['live_headroom'][key], offer['pbs_live_headroom'][key])
            self.assertNotIn('declared_task_class_resources', log['feedback'])
            self.assertIn('declared_task_class_resources', offer['feedback'])

    def test_live_q3_permit_can_be_issued_during_one_pending_assignment_poll(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
                'PBS_JOBID': 'fixture.pbs', 'RPE_PBS_Q3_ALLOCATION_DIR': '/synthetic-allocation',
                'RPE_PBS_INDEPENDENT_PREPARATION': '1'}):
            gib = 1024**3
            profile, assignment = fixture(directory)
            profile.update(host_id='local', pbs_live_headroom_scheduling=True,
                           slot_policy=dict(mode='auto', initial_slots=2,
                                            resource_limits=dict(cpu_count=8, memory_bytes=64*gib)))
            worker = W.Worker(profile, 'http://127.0.0.1:1')
            self.addCleanup(worker.close)
            worker._open_native_lanes()
            attempt = worker.work/assignment['job_id']/assignment['attempt_id']
            attempt.mkdir(parents=True)
            worker.records[attempt] = assignment
            W.atomic(attempt/'WORKER_PROFILE.json', dict(profile, **{W.AuditPilot.PHASED_Q3: True}))
            W.save_state(attempt, 'STARTING')
            owner = {key: assignment[key] for key in W.PBSAttempt.IDENTITY}
            owner.update(allocation_dir='/synthetic-allocation', pbs_job_id='fixture.pbs',
                         supervisor_pid=123, clock_id=W.stamp()['clock_id'])
            W.exclusive(attempt/W.PBSAttempt.OWNER, owner)
            worker.resource_snapshot = lambda: dict(clock=W.stamp(), allocation_bounds_complete=True,
                allowed_cpu_count=8, machine_cpu_count=8, allowed_memory_bytes=64*gib,
                machine_mem_total_bytes=64*gib, machine_mem_available_bytes=32*gib)
            waiting, unblock = W.threading.Event(), W.threading.Event()

            def controller(endpoint, payload):
                self.assertEqual(endpoint, '/v1/poll')
                self.assertEqual(payload['slots'], 0)
                waiting.set()
                if not unblock.wait(5):
                    raise AssertionError('test did not release controller')
                return dict(stop=True)

            with patch.object(worker, '_post', side_effect=controller) as post, \
                 patch.object(W, 'process_alive', return_value=True):
                try:
                    worker._poll_assignments(True)
                    self.assertTrue(waiting.wait(2))
                    request = worker._native_poll_request[0]
                    W.exclusive(attempt/W.AuditPilot.Q3_READY, owner)
                    worker._poll_assignments(True)
                    self.assertEqual(W.read(attempt/W.AuditPilot.Q3_PERMIT), owner)
                    self.assertFalse(request.done())
                    post.assert_called_once()
                finally:
                    unblock.set()
                request.result(timeout=2)
                worker._poll_assignments(True)
                self.assertTrue(worker.stop.is_set())
                self.assertIsNone(worker._native_poll_request)
                post.assert_called_once()

    def test_only_an_owned_released_external_exit_qualifies_for_a_new_mixed_trial(self):
        with tempfile.TemporaryDirectory() as directory:
            profile, item = fixture(directory)
            profile['slot_policy'] = dict(mode='auto', initial_slots=1)
            worker = W.Worker(profile,'http://127.0.0.1:1')
            self.addCleanup(worker.close)
            worker.resource_snapshot = lambda:{}
            attempt = worker.work/item['job_id']/item['attempt_id']
            attempt.mkdir(parents=True)
            worker.records[attempt] = item
            W.atomic(attempt/'WORKER_PROFILE.json', profile)
            proof = dict({k:item[k] for k in W.PBSAttempt.IDENTITY}, session_ended=True,
                         operator_stop=False, reason='PBS_KEEPER_SESSION_ENDED')
            for change, allowed in (({}, True), ({'reason':'TECHNICAL_MEMORY_ERROR'}, False),
                                    ({'attempt_id':'earlier'}, False), ({'session_ended':False}, False)):
                W.save_state(attempt,'UNKNOWN',resource_released=True,technical_q3_exit=dict(proof,**change))
                with patch.object(W.Resources,'decide_slots', return_value=({},dict(capacity=1,mode='TEST'))) as decide:
                    worker._resource_offer()
                job, = decide.call_args.args[3]
                self.assertEqual(job['state'],'EXITED')
                self.assertEqual(job.get('external_trial_interruption',False),allowed)

    def test_missing_preparation_bundle_keeps_independent_q3_readiness(self):
        worker = object.__new__(W.Worker)
        failed = {'job_id': 'prep-missing'}
        independent = {'job_id': 'q3-ready'}

        def prepare(challenges):
            if failed in challenges:
                raise OSError('missing input bundle')

        with patch.object(worker, '_prepare_challenge_artifacts', side_effect=prepare), \
             patch.object(worker, '_check_challenges',
                          return_value={'host_fingerprints': {'q3-ready': 'verified'}}) as check:
            result = worker._check_readiness_batch([failed, independent], {})
        check.assert_called_once_with([independent], {})
        self.assertEqual(result['host_fingerprints'], {'q3-ready': 'verified'})
        self.assertEqual(result['readiness_errors'], {'prep-missing': 'missing input bundle'})

    def test_prelaunch_failure_releases_only_after_supervisor_unlocks(self):
        with tempfile.TemporaryDirectory() as directory:
            attempt = Path(directory)
            W.atomic(attempt/'WORKER_STATE.json', dict(state='UNKNOWN', detail=dict(
                automatic_retry=False, reason='ValueError: Existing adapter dry-check failed')))
            W.atomic(attempt/'WORKER_DRY-CHECK_RETURN.json', dict(returncode=1))
            W.atomic(attempt/'SUPERVISOR_STARTED.json', dict(pid=143))
            W.atomic(attempt/'SUPERVISOR_LAUNCH.json', dict(pid=143))
            with (attempt/'WORKER_PROCESS.lock').open('wb') as lock:
                W.fcntl.flock(lock, W.fcntl.LOCK_EX)
                self.assertFalse(W.failed_dry_check_released(attempt))
            self.assertTrue(W.failed_dry_check_released(attempt))
            (attempt/'SCIENTIFIC_STARTING.json').touch()
            self.assertFalse(W.failed_dry_check_released(attempt))
            self.assertEqual(W.read(attempt/'WORKER_STATE.json')['state'], 'UNKNOWN')

    def test_native_supervisor_preserves_a_scoped_provider_launcher(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            calls = root/'provider-calls.jsonl'
            launcher = root/'provider-python'
            body = root/'provider-launch.py'
            body.write_text('import json,os,sys\nfrom pathlib import Path\n'+
                'args=sys.argv[1:]\n'+
                'script=next((Path(a).name for a in args if a.endswith(".py")), "")\n'+
                'if script=="run_rpe_q3_worker.py": raise SystemExit("Provider launcher rejects transport supervisor")\n'+
                'with open('+repr(str(calls))+',"a") as stream: stream.write(json.dumps(args)+"\\n")\n'+
                'os.execv('+repr(sys.executable)+',['+repr(sys.executable)+',*args])\n')
            launcher.write_text('#!/bin/sh\nexec '+shlex.quote(sys.executable)+' '+shlex.quote(str(body))+' \"$@\"\n')
            launcher.chmod(0o755)
            profile, assignment = fixture(directory)
            profile['interpreter'] = str(launcher)
            controller = FakeController(assignment)
            worker = W.Worker(profile, 'http://unused', transport=controller)
            try:
                worker.tick()
                finish(worker)
                attempt = worker.work/assignment['job_id']/assignment['attempt_id']
                self.assertEqual(W.read(attempt/'WORKER_STATE.json')['state'], 'TRANSFERRED',
                    {p.name:p.read_text() for p in attempt.glob('WORKER_*') if p.is_file()})
                self.assertEqual(W.read(attempt/'PROCESS_RETURN.json')['returncode'], 0)
                self.assertEqual(W.read(attempt/'WORKER_PROFILE.json')['interpreter'], str(launcher))
                commands = [json.loads(line) for line in calls.read_text().splitlines()]
                self.assertTrue(any('run_rpe_optimizer_q3_job.py' in str(args) for args in commands))
                self.assertFalse(any('run_rpe_q3_worker.py' in str(args) for args in commands))
                self.assertEqual(controller.complete_calls, 1)
            finally:
                for process in worker.processes.values():
                    process.wait(timeout=8)
                worker.close()

    def test_unknown_detached_session_releases_only_after_the_session_exits(self):
        with tempfile.TemporaryDirectory() as directory:
            attempt = Path(directory)
            process = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(10)'],
                                       start_new_session=True)
            try:
                W.atomic(attempt/'SUPERVISOR_STARTED.json', dict(pid=process.pid, session_id=process.pid))
                W.atomic(attempt/'SUPERVISOR_LAUNCH.json', dict(pid=process.pid))
                (attempt/'WORKER_PROCESS.lock').touch()
                (attempt/'TRANSPORT_TIMING.jsonl').write_text(json.dumps(W.stamp()))
                self.assertEqual(W.resource_state(attempt, 'UNKNOWN'), 'UNKNOWN')
            finally:
                process.terminate()
                process.wait(timeout=5)
            self.assertEqual(W.resource_state(attempt, 'UNKNOWN'), 'EXITED')
            self.assertFalse((attempt/'PROCESS_RETURN.json').exists())

    def test_unknown_attempt_only_releases_capacity_with_exit_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            attempt = Path(temporary)
            current = 'worker-test:4e765e4d-eda5-4ab3-a055-3dd044269f59'
            with patch.object(W, 'stamp', return_value={'clock_id': current}):
                self.assertEqual(W.resource_state(attempt, 'UNKNOWN'), 'UNKNOWN')
                timing = attempt / 'TRANSPORT_TIMING.jsonl'
                timing.write_text(json.dumps({'clock_id': current}))
                self.assertEqual(W.resource_state(attempt, 'UNKNOWN'), 'UNKNOWN')
                old_boot = '93477fd0-0fe1-4542-80a1-8bffdea6d1ce'
                timing.write_text(json.dumps({'clock_id': 'elsewhere:' + old_boot}))
                self.assertEqual(W.resource_state(attempt, 'UNKNOWN'), 'UNKNOWN')
                timing.write_text(json.dumps({'clock_id': 'worker-test:' + old_boot}))
                self.assertEqual(W.resource_state(attempt, 'UNKNOWN'), 'EXITED')
                self.assertEqual(W.resource_state(attempt, 'COMPLETED_PENDING_TRANSFER'),
                                 'COMPLETED_PENDING_TRANSFER')
                timing.unlink()
                (attempt / 'PROCESS_RETURN.json').touch()
                self.assertEqual(W.resource_state(attempt, 'UNKNOWN'), 'UNKNOWN')
                W.atomic(attempt / 'PROCESS_RETURN.json', {'returncode': 1})
                self.assertEqual(W.resource_state(attempt, 'UNKNOWN'), 'EXITED')
                W.atomic(attempt / 'WORKER_LAUNCH.json', {'pid': 99})
                with patch.object(W, 'process_alive', return_value=True):
                    self.assertEqual(W.resource_state(attempt, 'UNKNOWN'), 'UNKNOWN')

    def test_storage_limit_stops_new_offers_and_preserves_completion(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(W.Storage, 'SAMPLE_SECONDS', 0):
            base = Path(temporary)
            files = base/'files'; files.mkdir()
            profile, assignment = fixture(temporary)
            profile['storage_limit'] = dict(limit_bytes=8192, roots=[str(files)], sample_path=str(base/'usage.json'))
            remote = FakeController(assignment)
            worker = W.Worker(profile, 'http://127.0.0.1:1', transport=remote)
            try:
                worker.tick()
                self.assertEqual(len(worker.records), 1)
                large = files/'fixture.data'
                large.write_bytes(b'x'*32768)
                worker.tick()
                held = [value for path, value in remote.messages if path=='/v1/poll'][-1]
                self.assertEqual(held['slots'], 0)
                self.assertFalse(held['accepting_new_jobs'])
                self.assertEqual(held['resource_report']['storage']['reason'], 'STORAGE_LIMIT_REACHED')
                finish(worker)
                self.assertEqual(remote.complete_calls, 1)
                self.assertEqual(large.stat().st_size, 32768)
            finally:
                for process in worker.processes.values():
                    process.wait(timeout=8)
                worker.close()
            status = W.mailbox(profile, 'status', {'metadata_only':True})
            self.assertFalse(status['accepting_new_jobs'])
            self.assertEqual(status['slots'], 0)
            large.unlink()
            reopened = W.mailbox(profile, 'status', {'metadata_only':True})
            self.assertTrue(reopened['accepting_new_jobs'])
            self.assertEqual(reopened['slots'], 1)

    def test_storage_counts_unique_blocks_and_fails_closed_on_unreadable_usage(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base/'worker'; root.mkdir()
            nested = root/'spool'; nested.mkdir()
            second = base/'cache'; second.mkdir()
            original = nested/'file'; original.write_bytes(b'a'*32768)
            (second/'link').hardlink_to(original)
            policy = dict(limit_bytes=2**20, roots=[str(root),str(nested),str(second)],
                          sample_path=str(base/'report.json'))
            report = W.Storage.report(policy)
            self.assertEqual(report['used_bytes'], W.Storage._used_bytes([root, second]))
            self.assertLess(report['used_bytes'], 65536)
            with patch.object(W.Storage, '_used_bytes', side_effect=OSError('fixture unreadable')), \
                 patch.object(W.Storage, 'SAMPLE_SECONDS', 0):
                self.assertEqual(W.Storage.report(policy)['reason'], 'STORAGE_USAGE_UNAVAILABLE')

    def test_storage_can_evict_only_checkpoint_cache_when_spool_has_no_safe_copies(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache = root / 'prefix'
            cache.mkdir()
            checkpoint = cache / ('1' * 64 + '.json.gz')
            checkpoint.write_bytes(b'x' * 32768)
            admissions = cache / '.prefix-admissions.json'
            admissions.write_text('{}')
            protected = cache / 'PROTECTED_RECEIPT.json'
            protected.write_text('retained')
            policy = dict(roots=[str(cache)], limit_bytes=32768, sample_path=str(root / 'usage.json'))
            report = W.Storage.report(policy, prefix_cache=str(cache), refresh=True)
            self.assertTrue(report['accepting_new_jobs'])
            self.assertEqual(report['evicted_prefix_checkpoints'], 1)
            self.assertFalse(checkpoint.exists())
            self.assertEqual(admissions.read_text(), '{}')
            self.assertEqual(protected.read_text(), 'retained')

    def test_storage_reclaims_only_acknowledged_worker_copies(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            runs = base/'runs'
            spool = runs/'run-a'/'workers'/'pbs-0'

            def make(job, state, status='PREPARATION_COMPLETE'):
                attempt = spool/job/'attempt-1'
                workspace = attempt/'workspaces'
                workspace.mkdir(parents=True)
                (workspace/'expanded-input').write_bytes(b'0'*131072)
                (attempt/'WORKER_PROCESS.lock').touch()
                W.atomic(attempt/'WORKER_PROFILE.json', dict(work_dir=str(spool)))
                W.atomic(attempt/'ASSIGNMENT.json', dict(job_id=job, attempt_id=attempt.name,
                    request_sha256='fixed-request', request=dict(route=dict(kind='preparation'))))
                W.atomic(attempt/'OUTCOME.json', dict(status=status,
                    request_id=job, request_sha256='fixed-request', artifacts={}))
                W.atomic(attempt/'PROCESS_RETURN.json', dict(returncode=0))
                W.save_state(attempt, state)
                return attempt

            acknowledged = make('acknowledged', 'TRANSFERRED')
            pending = make('pending', 'COMPLETED_PENDING_TRANSFER')
            unknown = make('unknown', 'UNKNOWN')
            running = make('running', 'RUNNING')
            failed = make('failed', 'TRANSFERRED', 'PREPARATION_FAILED')
            dry_check = acknowledged/'_dry_check'
            dry_check.mkdir()
            (dry_check/'input').write_bytes(b'1'*131072)
            limit = W.Storage._used_bytes([runs])
            policy = dict(limit_bytes=limit, roots=[str(runs)], sample_path=str(base/'usage.json'))
            first = W.Storage.report(policy, pbs_runs=str(runs), refresh=True)
            self.assertTrue(first['accepting_new_jobs'])
            self.assertEqual(first['reclaimed_copies'], 1)
            self.assertFalse(dry_check.exists())
            self.assertTrue((acknowledged/'workspaces').is_dir())

            policy['limit_bytes'] = first['used_bytes']
            second = W.Storage.report(policy, spools=(str(spool),), refresh=True)
            self.assertTrue(second['accepting_new_jobs'])
            self.assertFalse((acknowledged/'workspaces').exists())
            self.assertEqual(W.read(acknowledged/'WORKER_STATE.json')['state'], 'TRANSFERRED')
            self.assertTrue((acknowledged/'OUTCOME.json').is_file())
            for attempt in (pending, unknown, running, failed):
                self.assertTrue((attempt/'workspaces'/'expanded-input').is_file())

    def test_transferred_cleanup_is_immediate_and_preserves_unreceived_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            attempt = root/'job'/'attempt'
            dry = attempt/'_dry_check'
            dry.mkdir(parents=True)
            (dry/'temporary').write_bytes(b'artificial')
            (attempt/'WORKER_PROCESS.lock').touch()
            W.atomic(attempt/'ASSIGNMENT.json', dict(job_id='job', attempt_id='attempt',
                request=dict(route=dict(kind='artificial'))))
            W.atomic(attempt/'OUTCOME.json', dict(status='ARTIFICIAL'))
            policy = dict(roots=[str(root)])
            W.save_state(attempt, 'COMPLETED_PENDING_TRANSFER')
            W.Storage.reclaim_transferred_attempt(policy, attempt)
            self.assertTrue(dry.exists())
            W.save_state(attempt, 'TRANSFERRED')
            W.Storage.reclaim_transferred_attempt(policy, attempt)
            self.assertFalse(dry.exists())
            self.assertTrue((attempt/'OUTCOME.json').is_file())

    def test_terminal_cleanup_check_is_independent_of_capacity_and_preserves_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spool = root/'worker'
            candidates = {}
            for state in ('TRANSFERRED', 'COMPLETED_PENDING_TRANSFER', 'UNKNOWN'):
                attempt = spool/state/'attempt'
                dry = attempt/'_dry_check'
                dry.mkdir(parents=True)
                (dry/'temporary').touch()
                (attempt/'WORKER_PROCESS.lock').touch()
                W.atomic(attempt/'ASSIGNMENT.json', dict(job_id=state, attempt_id='attempt',
                    request=dict(route=dict(kind='artificial'))))
                W.save_state(attempt, state)
                candidates[state] = dry
            policy = dict(roots=[str(root)], sample_path=str(root/'usage.json'),
                          limit_bytes=100*2**30, cleanup_on_completion=True)
            with patch.object(W.Storage,'_used_bytes',side_effect=AssertionError('unexpected usage scan')):
                result = W.Storage.reclaim_from_measurement(
                    policy, {'used_bytes': 4096}, spools=[spool])
            self.assertEqual(result, dict(status='CHECKED', copied_files=1, shared_files=0, shared_bytes=0))
            self.assertFalse(candidates['TRANSFERRED'].exists())
            self.assertTrue(candidates['COMPLETED_PENDING_TRANSFER'].exists())
            self.assertTrue(candidates['UNKNOWN'].exists())
            result = W.Storage.reconcile_transferred_workspaces(policy, [spool])
            self.assertEqual(result['copied_files'], 0)

    def test_terminal_cleanup_preserves_excluded_descendants_and_skips_a_busy_scan(self):
        import fcntl

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spool = root/'worker'
            attempt = spool/'job'/'attempt'
            protected = attempt/'_dry_check'/'sealed'/'retained'
            protected.parent.mkdir(parents=True)
            protected.write_bytes(b'retained')
            (attempt/'WORKER_PROCESS.lock').touch()
            W.atomic(attempt/'ASSIGNMENT.json', dict(job_id='job', attempt_id='attempt',
                request=dict(route=dict(kind='artificial'))))
            W.save_state(attempt, 'TRANSFERRED')
            policy = dict(roots=[str(root)], sample_path=str(root/'usage.json'),
                          limit_bytes=100*2**30, cleanup_on_completion=True,
                          filesystem_only=True, sealed_roots=[str(protected.parent)])
            W.Storage.reclaim_transferred_attempt(policy, attempt)
            self.assertTrue(protected.is_file())
            self.assertEqual(W.Storage.reconcile_transferred_workspaces(policy, [spool])['copied_files'], 0)
            lock = root/'STORAGE_COPY_RECLAIM.lock'
            with lock.open('ab') as owner:
                fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.assertEqual(W.Storage.reconcile_transferred_workspaces(policy, [spool]),
                                 dict(status='CLEANUP_ALREADY_RUNNING'))

    def test_received_local_preparation_shares_only_verified_cache_copies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            part = root/'independent-search/parts/part'
            attempt = part/'worker/job/attempt'
            attempt.mkdir(parents=True)
            local, central = part.parent/'artifacts', part/'distributed/artifacts'
            hashes = []
            for contents, matching in ((b'bundle', True), (b'second', False)):
                sha = hashlib.sha256(contents).hexdigest()
                for cache in (local, central):
                    path = cache/sha[:2]/sha
                    path.parent.mkdir(parents=True)
                    path.write_bytes(contents if matching or cache == local else b'broken')
                hashes.append(sha)
            W.atomic(attempt/'ASSIGNMENT.json', dict(host_id='local',job_id='job',attempt_id='attempt',
                request_sha256='fixed',request=dict(route=dict(kind='preparation'),
                    preparation=dict(input_git_bundles=[dict(sha256=sha) for sha in hashes]))))
            W.atomic(attempt/'WORKER_PROFILE.json', dict(artifact_cache_directory=str(local)))
            W.atomic(attempt/'OUTCOME.json', dict(status='PREPARATION_FAILED',request_id='job',
                request_sha256='fixed',artifacts={}))
            policy = dict(roots=[str(root)],sample_path=str(root/'usage.json'),
                          limit_bytes=100*2**30,cleanup_on_completion=True)
            def paths(sha):
                return local/sha[:2]/sha, central/sha[:2]/sha
            copy, original = paths(hashes[0])
            W.save_state(attempt, 'COMPLETED_PENDING_TRANSFER')
            W.Storage.reclaim_transferred_attempt(policy, attempt)
            self.assertFalse(copy.samefile(original))
            W.save_state(attempt, 'TRANSFERRED')
            W.Storage.reclaim_transferred_attempt(policy, attempt)
            self.assertTrue(copy.samefile(original))
            self.assertEqual(copy.read_bytes(), b'bundle')
            copy, original = paths(hashes[1])
            self.assertFalse(copy.samefile(original))
            self.assertEqual(copy.read_bytes(), b'second')
            original.unlink()
            original.symlink_to(original.name)
            W.Storage.reclaim_transferred_attempt(policy, attempt)
            self.assertTrue(original.is_symlink())
            self.assertEqual(copy.read_bytes(), b'second')

    def test_transferred_preparation_failure_requires_proof_that_body_never_ran(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for state, prelaunch, body_log in [('TRANSFERRED', True, False),
                                               ('TRANSFERRED', False, False),
                                               ('TRANSFERRED', True, True),
                                               ('UNKNOWN', True, False)]:
                with self.subTest(state=state, prelaunch=prelaunch, body_log=body_log):
                    attempt = root/f'{state}-{prelaunch}-{body_log}'/'attempt'
                    workspace = attempt/'workspace'
                    workspace.mkdir(parents=True)
                    (workspace/'expanded-input').write_text('working copy')
                    (attempt/'WORKER_PROCESS.lock').touch()
                    W.atomic(attempt/'ASSIGNMENT.json', dict(job_id=attempt.parent.name, attempt_id=attempt.name,
                        request_sha256='fixed', request=dict(route=dict(kind='preparation'))))
                    W.atomic(attempt/'OUTCOME.json', dict(status='PREPARATION_FAILED', request_id=attempt.parent.name,
                        request_sha256='fixed', artifacts={}, git_bundles=[],
                        workspace_error=dict(scientific_body_started=False) if prelaunch else {}))
                    W.atomic(attempt/'PROCESS_RETURN.json', dict(returncode=2))
                    if body_log:
                        (attempt/'PREPARATION_BODY.log').touch()
                    W.save_state(attempt, state)
                    W.Storage.reclaim_transferred_attempt(dict(roots=[str(root)]), attempt)
                    removed = state == 'TRANSFERRED' and prelaunch and not body_log
                    self.assertEqual(workspace.exists(), not removed)
                    self.assertTrue((attempt/'OUTCOME.json').is_file())
                    self.assertTrue((attempt/'PROCESS_RETURN.json').is_file())

    def test_storage_reclaims_configured_route_checkpoint_caches(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            default, routed = root/'default', root/'routed'
            default.mkdir(); routed.mkdir()
            checkpoint = routed/('1'*64+'.json.gz')
            checkpoint.write_bytes(b'x'*32768)
            profile = dict(prefix_cache_directory=str(default), route_profiles=[
                dict(profile={'prefix_cache_directory':str(routed)})])
            policy = dict(roots=[str(root)], limit_bytes=32768, sample_path=str(root/'usage.json'))
            report = W.Storage.report(policy, cache_directories=W.Storage.prefix_caches(profile), refresh=True)
            self.assertTrue(report['accepting_new_jobs'])
            self.assertEqual(report['evicted_prefix_checkpoints'], 1)
            self.assertFalse(checkpoint.exists())

    def test_storage_watcher_follows_the_resumed_invocation(self):
        sys.path.insert(0, str(ROOT/'scripts'))
        from reclaim_rpe_worker_storage import invocation_active

        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            self.assertFalse(invocation_active(run))
            W.atomic(run/'LAUNCH.json', dict(invocation_id='new'))
            W.atomic(run/'EXIT.json', dict(invocation_id='previous'))
            self.assertTrue(invocation_active(run))
            W.atomic(run/'EXIT.json', dict(invocation_id='new'))
            self.assertFalse(invocation_active(run))

    def test_local_cache_duplicate_reclaim_refetches_queued_and_preserves_unmatched_files(self):
        sys.path.insert(0, str(ROOT/'scripts'))
        from reclaim_rpe_worker_storage import local_duplicate_cache
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run, cache = root/'run', root/'cache'
            central = run/'distributed/artifacts'
            central.mkdir(parents=True)
            profile = dict(host_id='local', artifact_cache_directory=str(cache), work_dir=str(root/'spool'),
                           storage_limit=dict(roots=[str(cache)], limit_bytes=1024, sample_path=str(root/'usage.json')))
            previous, other = root/'previous', root/'other'
            for parent in (previous, other):
                parent.mkdir()
                W.atomic(parent/'LAUNCH.json', dict(invocation_id=parent.name))
                W.atomic(parent/'EXIT.json', dict(invocation_id=parent.name))
            eligible = {}
            for name, copies in (('duplicate', (cache,central)), ('queued', (cache,central)),
                                 ('previous', (cache,previous/'distributed/artifacts')),
                                 ('different', (cache,other/'distributed/artifacts')), ('private', (cache,))):
                raw = name.encode()
                digest = hashlib.sha256(raw).hexdigest()
                eligible[name] = digest
                for directory in copies:
                    target = directory/digest[:2]/digest
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(raw)
            W.atomic(run/'CONTROLLER_CONFIG.json', dict(state_directory=str(root)))
            W.atomic(root/'CURRENT_TARGET.json', dict(run_directory=str(run)))
            W.atomic(root/'RUNS.json', {p.name:dict(run_directory=str(p),evaluation_identity=identity)
                                       for p,identity in ((run,'same'),(previous,'same'),(other,'different'))})
            (root/'REGISTRY.lock').touch(); (root/'usage.lock').touch()
            W.atomic(root/'usage.json', dict(policy=dict(limit_bytes=1024,roots=[str(cache)]),
                       report=dict(reason='STORAGE_LIMIT_REACHED',limit_bytes=1024,used_bytes=1024**3)))
            with sqlite3.connect(run/'distributed/QUEUE.sqlite3') as db:
                db.execute('CREATE TABLE jobs(host_id,state,request)')
                db.execute('INSERT INTO jobs VALUES (NULL,?,?)', ('QUEUED',json.dumps({'sha':eligible['queued']})))
            self.assertEqual(set(local_duplicate_cache(run,profile)),{eligible['duplicate'],eligible['previous'],eligible['queued']})
            for name in ('different','private'):
                digest = eligible[name]
                self.assertEqual((cache/digest[:2]/digest).read_text(),name)
            for name in ('duplicate','queued'):
                digest = eligible[name]
                self.assertEqual((central/digest[:2]/digest).read_text(),name)

    def test_remote_cache_reclaim_preserves_unknown_and_unverified_copies(self):
        from trottertracks.rpe_worker_storage import duplicate_inventory, reclaim_verified_duplicates
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache = root/'cache'
            spool = root/'spool'
            attempt = spool/'job'/'attempt'
            attempt.mkdir(parents=True)
            sample = root/'usage.json'
            policy = dict(limit_bytes=1024, roots=[str(cache)])
            profile = dict(work_dir=str(spool), artifact_cache_directory=str(cache),
                           storage_limit=dict(policy, sample_path=str(sample)))
            W.atomic(sample, dict(policy=policy, report=dict(reason=None, limit_bytes=1024, used_bytes=980)))
            sample.with_suffix('.lock').touch()
            files = {}
            for name in ('duplicated', 'unknown', 'local-only'):
                sha = hashlib.sha256(name.encode()).hexdigest()
                path = cache/sha[:2]/sha
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(name)
                files[name] = path
            W.atomic(attempt/'ASSIGNMENT.json', {'input': files['unknown'].name})
            inventory = duplicate_inventory(profile)
            proof = {files[name].name: inventory[files[name].name] for name in ('duplicated', 'unknown')}
            W.atomic(attempt/'WORKER_STATE.json', {'state': 'RUNNING'})
            self.assertEqual(reclaim_verified_duplicates(profile, proof), {})
            W.atomic(attempt/'WORKER_STATE.json', {'state': 'UNKNOWN'})
            second = root/'older-pbs-run'/'workers'/'pbs-0'
            other = second/'old-job'/'attempt'
            other.mkdir(parents=True)
            W.atomic(other/'WORKER_STATE.json', {'state': 'UNKNOWN'})
            W.atomic(other/'ASSIGNMENT.json', {'input': files['duplicated'].name})
            self.assertEqual(reclaim_verified_duplicates(profile, proof, spools=[second, spool]), {})
            W.atomic(attempt/'WORKER_STATE.json', {'state': 'COMPLETED_PENDING_TRANSFER'})
            self.assertEqual(reclaim_verified_duplicates(profile, proof), {})
            W.atomic(attempt/'OUTCOME.json', {'artifacts': {'saved': files['unknown'].name}})
            W.atomic(attempt/'PROCESS_RETURN.json', {'returncode': 0})
            self.assertEqual(set(reclaim_verified_duplicates(profile, proof)), {files['duplicated'].name})
            self.assertEqual(W.read(attempt/'WORKER_STATE.json')['state'], 'COMPLETED_PENDING_TRANSFER')
            self.assertTrue(files['unknown'].is_file())
            self.assertTrue(files['local-only'].is_file())

    def test_artificial_execute_transfer_duplicate_ack_and_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            profile, assignment = fixture(temporary); remote = FakeController(assignment, lose_ack=True)
            worker = W.Worker(profile, 'http://127.0.0.1:1', poll_seconds=.01, transport=remote)
            worker.tick(); finish(worker)
            self.assertEqual(remote.complete_calls, 2)
            timings = [p['timing'] for route,p in remote.messages if route == '/v1/transfer-metric']
            self.assertEqual(len(timings), 1)
            self.assertGreater(timings[0]['bytes'], 0)
            files = remote.completed['files']
            self.assertNotIn('REQUEST.json', files); self.assertNotIn('LAUNCH.json', files)
            self.assertIn('PROCESS_RETURN.json', files)
            self.assertEqual(json.loads(base64.b64decode(files['PROCESS_RETURN.json']))['returncode'], 0)
            result = json.loads(base64.b64decode(files['OUTCOME.json']))
            self.assertEqual(result['MSE_upper'], dict(numerator=13, denominator=2))
            attempt = next(iter(worker.records))
            self.assertEqual(W.read(attempt/'WORKER_STATE.json')['state'], 'TRANSFERRED')
            stages = (attempt/'JOB_STAGES.jsonl').read_text()
            self.assertEqual(stages.count('ARTIFICIAL_EVALUATION_START'), 1)
            worker.close()
            resumed = W.Worker(profile, 'http://127.0.0.1:1', transport=remote)
            resumed.tick(acquire=False)
            self.assertEqual((attempt/'JOB_STAGES.jsonl').read_text(), stages)
            resumed.close()
            receipt = W.read(attempt/'PROCESS_RETURN.json'); receipt['returncode'] = 1
            W.atomic(attempt/'PROCESS_RETURN.json', receipt)
            with self.assertRaisesRegex(ValueError, 'Nonzero adapter exit'):
                W.validate_completed(profile, assignment, attempt)

    def test_source_request_and_input_hashes_fail_before_execution(self):
        with tempfile.TemporaryDirectory() as temporary:
            profile, assignment = fixture(temporary)
            wrong = deepcopy(assignment); wrong['request']['N_X'][0] = 1
            with self.assertRaisesRegex(ValueError, 'Request SHA256'):
                W.validate_assignment(profile, wrong)
            wrong = deepcopy(assignment); wrong['source_manifest']['files']['scripts/run_rpe_optimizer_q3_job.py'] = '0'*64
            with self.assertRaisesRegex(ValueError, 'SOURCE hash'):
                W.validate_assignment(profile, wrong)
            wrong = deepcopy(assignment); wrong['input_hashes'] = [dict(commit=W.head(ROOT), path='AGENTS.md', sha256='0'*64)]
            with self.assertRaisesRegex(ValueError, 'input hash'):
                W.validate_assignment(profile, wrong)
            self.assertFalse((Path(profile['work_dir'])/'aabb0011').exists())

    def test_host_paths_resolve_without_changing_original_or_scientific_id(self):
        with tempfile.TemporaryDirectory() as temporary:
            profile, assignment = fixture(temporary); before = deepcopy(assignment)
            resolved = W.validate_assignment(profile, assignment)
            self.assertEqual(assignment, before)
            self.assertEqual(resolved['request_id'], assignment['job_id'])
            self.assertEqual(resolved['execution_profile']['prefix_cache_directory'], profile['prefix_cache_directory'])

    def test_host_dp_workers_override_preserves_original_request_and_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            profile, assignment = fixture(temporary)
            assignment['request']['execution_profile'] = dict(dp_workers=8)
            assignment['request_sha256'] = W.digest(assignment['request'])
            original = deepcopy(assignment)
            resolved = W.validate_assignment(dict(profile, dp_workers=2), assignment)
            self.assertEqual(resolved['execution_profile']['dp_workers'], 2)
            self.assertEqual(assignment, original)
            for key in ('method', 'configuration_id', 'N_X', 'N_Y', 'expected', 'request_id'):
                self.assertEqual(resolved[key], original['request'][key])
            for invalid in (0, -1, True, '2'):
                with self.assertRaisesRegex(ValueError, 'host dp_workers'):
                    W.validate_assignment(dict(profile, dp_workers=invalid), assignment)

    def test_fresh_process_reads_and_recovers_large_exact_json_without_execution(self):
        # Fresh -I processes avoid a false PASS from an earlier catalog/adapter
        # import having already removed Python's integer-string digit limit.
        with tempfile.TemporaryDirectory() as temporary:
            profile, assignment = fixture(temporary)
            directory = Path(temporary)
            large = '9'*4500
            number = directory/'LARGE_EXACT.json'
            number.write_text('{"denominator":1,"numerator":'+large+'}')
            probe = '''import hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1])/'src'))
from trottertracks import rpe_q3_worker as W
value = W.read(sys.argv[2])
print(json.dumps(dict(limit=getattr(sys,'get_int_max_str_digits',lambda:0)(),
    canonical_sha256=hashlib.sha256(W.canonical(value)).hexdigest())))
'''
            observed = json.loads(subprocess.check_output([sys.executable, '-I', '-B', '-c', probe,
                str(ROOT), str(number)], cwd=ROOT))
            self.assertEqual(observed['limit'], 0)
            self.assertEqual(observed['canonical_sha256'], hashlib.sha256(number.read_bytes()).hexdigest())

            # Seed saved artificial completion artifacts only. Mailbox status
            # must collect them without starting any adapter or supervisor.
            attempt = Path(profile['work_dir'])/assignment['job_id']/assignment['attempt_id']
            attempt.mkdir(parents=True)
            W.atomic(attempt/'ASSIGNMENT.json', assignment)
            W.atomic(attempt/'WORKER_PROFILE.json', profile)
            W.save_state(attempt, 'RUNNING', synthetic_saved_completion=True)
            W.atomic(attempt/'PROCESS_RETURN.json', dict(returncode=0, signal=None))
            body = ('"status":"MODEL_BOUND_MEETS_ADOPTED_THRESHOLD",'
                '"MSE_upper":{"numerator":'+large+',"denominator":1}')
            (attempt/'ARTIFICIAL_RESULT.json').write_text('{'+body+'}')
            outcome = '{'+body+',"request_id":'+json.dumps(assignment['job_id'])+',"route":"artificial"}'
            (attempt/'OUTCOME.json').write_text(outcome)
            original_hash = hashlib.sha256((attempt/'OUTCOME.json').read_bytes()).hexdigest()
            profile_path = directory/'PROFILE.json'; W.atomic(profile_path, profile)
            response = json.loads(subprocess.check_output([sys.executable, '-I', '-B',
                str(ROOT/'scripts/run_rpe_q3_worker.py'), '--profile', str(profile_path), '--mailbox', 'status'],
                input=b'{}', cwd=ROOT))
            row = response['attempts'][0]
            self.assertEqual(row['state'], 'COMPLETED_PENDING_TRANSFER', row)
            self.assertEqual(W.read(attempt/'WORKER_STATE.json')['state'], 'COMPLETED_PENDING_TRANSFER')
            transferred = base64.b64decode(row['files']['OUTCOME.json'])
            self.assertEqual(hashlib.sha256(transferred).hexdigest(), original_hash)
            self.assertEqual(hashlib.sha256((attempt/'OUTCOME.json').read_bytes()).hexdigest(), original_hash)
            for name in ('SCIENTIFIC_STARTING.json', 'SUPERVISOR_STARTED.json', 'WORKER_LAUNCH.json', 'JOB_STAGES.jsonl'):
                self.assertFalse((attempt/name).exists(), 'Saved completion recovery must not execute an adapter')

    def test_ambiguous_start_is_unknown_and_never_reexecuted(self):
        with tempfile.TemporaryDirectory() as temporary:
            profile, assignment = fixture(temporary); remote = FakeController(assignment)
            worker = W.Worker(profile, 'http://127.0.0.1:1', transport=remote)
            worker._acquire(assignment); attempt = next(iter(worker.records))
            W.save_state(attempt, 'STARTING')
            worker.tick(acquire=False)
            self.assertEqual(W.read(attempt/'WORKER_STATE.json')['state'], 'UNKNOWN')
            self.assertFalse((attempt/'SCIENTIFIC_STARTING.json').exists())
            worker.close()
            resumed = W.Worker(profile, 'http://127.0.0.1:1', transport=remote)
            resumed.tick(acquire=False)
            self.assertFalse((attempt/'SCIENTIFIC_STARTING.json').exists())
            resumed.close()

    def test_terminal_attempt_reaps_supervisor_after_transfer_or_supersession(self):
        import os
        from trottertracks import _pipeline_pbs_q3_worker as packaged

        for module, terminal in ((W, 'TRANSFERRED'), (W, 'SUPERSEDED'), (packaged, 'TRANSFERRED')):
            with self.subTest(module=module.__name__, terminal=terminal), tempfile.TemporaryDirectory() as directory:
                profile, assignment = fixture(directory)
                worker = module.Worker(profile, 'http://127.0.0.1:1', transport=FakeController(assignment))
                try:
                    worker._acquire(assignment)
                    attempt, = worker.records
                    if module is W:
                        worker._open_native_lanes()
                    module.save_state(attempt, terminal)
                    original = (attempt/'WORKER_STATE.json').read_bytes()
                    with subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read(); sys.exit(7)'],
                                          stdin=subprocess.PIPE) as child:
                        worker.processes[attempt] = child
                        worker.tick(acquire=False)
                        self.assertIs(worker.processes.get(attempt), child)
                        child.stdin.close()
                        # Observe an exit without consuming the worker's wait status.
                        os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)
                        worker.tick(acquire=False)
                        worker.tick(acquire=False)
                        self.assertNotIn(attempt, worker.processes)
                        with self.assertRaises(ChildProcessError):
                            os.waitpid(child.pid, os.WNOHANG)
                    events = [json.loads(row) for row in (worker.work/'WORKER_EVENTS.jsonl').read_text().splitlines()]
                    returns = [e for e in events if e['event'] == 'SUPERVISOR_RETURN']
                    self.assertEqual([(e['job_id'], e['attempt_id'], e['returncode']) for e in returns],
                                     [(assignment['job_id'], assignment['attempt_id'], 7)])
                    self.assertEqual((attempt/'WORKER_STATE.json').read_bytes(), original)
                finally:
                    worker.close()

    def test_failed_launch_marker_still_tracks_child_through_close(self):
        import os
        from trottertracks import _pipeline_pbs_q3_worker as packaged

        for module in (W, packaged):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as directory:
                profile, assignment = fixture(directory)
                worker = module.Worker(profile, 'http://127.0.0.1:1', transport=FakeController(assignment))
                try:
                    worker._acquire(assignment)
                    attempt, = worker.records
                    with subprocess.Popen([sys.executable, '-c', 'pass']) as child, \
                            patch.dict(os.environ, RPE_PBS_OPERATIONAL_LAUNCHER='fixture', RPE_PBS_TRANSPORT_ROOT=directory), \
                            patch.object(module.subprocess, 'Popen', return_value=child), \
                            patch.object(module, 'exclusive', side_effect=OSError('fixture marker failure')):
                        with self.assertRaisesRegex(OSError, 'fixture marker failure'):
                            worker._launch(attempt)
                        self.assertIs(worker.processes[attempt], child)
                        os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)
                        worker.close()
                        self.assertEqual(child.returncode, 0)
                        self.assertEqual(module.read(attempt/'WORKER_STATE.json')['state'], 'STARTING')
                finally:
                    if not worker.lock.closed:
                        worker.close()

    def test_adapter_monitor_error_reaps_child_without_publishing_success(self):
        from trottertracks import _pipeline_pbs_q3_worker as packaged

        for module in (W, packaged):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as directory:
                profile, _ = fixture(directory)
                attempt = Path(directory)
                with subprocess.Popen([sys.executable, '-c', 'pass']) as child, \
                        patch.object(module.subprocess, 'Popen', return_value=child), \
                        patch.object(module, '_adapter_command', return_value=['unused']), \
                        patch.object(module.PBSAttempt, 'wait_adapter', side_effect=OSError('fixture monitor error')):
                    with self.assertRaisesRegex(OSError, 'fixture monitor error'):
                        module._run_adapter(profile, attempt, 'execute', attempt/'unused')
                    self.assertEqual(child.returncode, 0)
                    self.assertFalse((attempt/'PROCESS_RETURN.json').exists())

    def test_polling_restart_adopts_live_supervisor_and_saved_exit(self):
        with tempfile.TemporaryDirectory() as temporary:
            profile, assignment = fixture(temporary)
            assignment['request']['route']['artificial']['sleep_seconds'] = 1.0
            assignment['request_sha256'] = W.digest(assignment['request'])
            profile['slots'] = 2
            remote = FakeController(assignment)
            worker = W.Worker(profile, 'http://127.0.0.1:1', transport=remote)
            worker.tick(); worker.tick(acquire=False)
            attempt = next(iter(worker.records)); process = worker.processes[attempt]
            deadline = time.monotonic()+4
            while not (attempt/'WORKER_LAUNCH.json').exists() and time.monotonic()<deadline:
                time.sleep(.01)
            self.assertTrue((attempt/'WORKER_LAUNCH.json').exists())
            part = Path(temporary)
            stop = part/'STOP_REQUESTED.json'
            W.atomic(stop, dict(reason='PBS_BLOCK_HANDOFF', controller_rollover=dict(
                protocol=W.PBSAttempt.CONTROLLER_ROLLOVER_PROTOCOL)))
            with patch.dict(os.environ, {W.PBSAttempt.CONTROLLER_ROLLOVER_ENV:str(part)}):
                worker.run(once=True)
            self.assertIsNone(process.poll())
            stop.unlink()
            resumed = W.Worker(profile, 'http://127.0.0.1:1', transport=remote)
            try:
                offer = resumed._resource_offer()
                self.assertEqual((offer['occupied'], offer['slots']), (1, 1))
                finish(resumed)
                process.wait(timeout=4)
                self.assertEqual((attempt/'JOB_STAGES.jsonl').read_text().count('ARTIFICIAL_EVALUATION_START'), 1)
                self.assertEqual(W.read(attempt/'PROCESS_RETURN.json')['returncode'], 0)
            finally:
                resumed.close()

    def test_ssh_mailbox_submit_status_duplicate_and_ack(self):
        with tempfile.TemporaryDirectory() as temporary:
            profile, assignment = fixture(temporary)
            first = W.mailbox(profile, 'submit', assignment)
            self.assertEqual(first, dict(ok=True, duplicate=False))
            duplicate = W.mailbox(profile, 'submit', assignment)
            self.assertEqual(duplicate, dict(ok=True, duplicate=True))
            deadline = time.monotonic()+8
            while time.monotonic() < deadline:
                status = W.mailbox(profile, 'status')
                row = status['attempts'][0]
                if row['state'] == 'COMPLETED_PENDING_TRANSFER':break
                self.assertIn(row['state'], ('STARTING', 'RUNNING'))
                time.sleep(.02)
            self.assertEqual(row['state'], 'COMPLETED_PENDING_TRANSFER', row)
            self.assertEqual(status['slots'], 1)
            self.assertIn('OUTCOME.json', row['files'])
            self.assertEqual(status['cached_prefixes'], ['artificial-prefix'])
            ack = dict(job_id=assignment['job_id'], attempt_id=assignment['attempt_id'])
            compact = W.mailbox(profile, 'status', {'metadata_only':True})
            self.assertNotIn('files', compact['attempts'][0])
            request = dict(ack, request_sha256=assignment['request_sha256'])
            self.assertEqual(W.mailbox(profile, 'result', request)['files'], row['files'])
            with self.assertRaisesRegex(ValueError, 'identity differs'):
                W.mailbox(profile, 'result', dict(request, request_sha256='other'))
            self.assertEqual(W.mailbox(profile, 'ack', ack), dict(ok=True, duplicate=False))
            self.assertEqual(W.mailbox(profile, 'ack', ack), dict(ok=True, duplicate=True))
            status = W.mailbox(profile, 'status')
            self.assertEqual(status['attempts'][0]['state'], 'TRANSFERRED')
            self.assertNotIn('files', status['attempts'][0])
            compact = W.mailbox(profile, 'status', {'metadata_only':True})
            self.assertEqual(compact['attempts'], [])
            self.assertEqual(compact['cached_prefixes'], ['artificial-prefix'])
            attempt = Path(profile['work_dir'])/assignment['job_id']/assignment['attempt_id']
            self.assertEqual((attempt/'JOB_STAGES.jsonl').read_text().count('ARTIFICIAL_EVALUATION_START'), 1)
            profile_path = Path(temporary)/'profile.json';profile_path.write_text(json.dumps(profile))
            output = subprocess.check_output([sys.executable, '-B', str(ROOT/'scripts/run_rpe_q3_worker.py'),
                '--profile', str(profile_path), '--mailbox', 'status'], input=b'{}', cwd=ROOT)
            self.assertEqual(len(output.splitlines()), 1)
            self.assertEqual(json.loads(output)['host_id'], profile['host_id'])

    def test_host_daemon_lock_and_unsafe_bundle_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            profile, _ = fixture(temporary)
            worker = W.Worker(profile, 'http://127.0.0.1:1', transport=lambda *a:None)
            with self.assertRaisesRegex(ValueError, 'Another polling worker'):
                W.Worker(profile, 'http://127.0.0.1:1')
            for path in ('../SOURCE.json', '/absolute', 'a/../OUTCOME.json'):
                with self.assertRaises(ValueError):W.safe_relative(path)
            worker.close()


if __name__ == '__main__':
    unittest.main()


def test_independent_poller_records_its_own_pbs_allocation_in_the_lock(tmp_path, monkeypatch):
    from trottertracks.rpe_q3_timing import stamp

    allocation = tmp_path/'allocations'/'current'
    spool = tmp_path/'independent-search'/'parts'/'case'/'worker'
    profile, _ = fixture(tmp_path)
    profile.update(host_id='local', work_dir=str(spool))
    monkeypatch.setenv('RPE_PBS_Q3_ALLOCATION_DIR', str(allocation))
    monkeypatch.setenv('RPE_PBS_LOCAL_HORIZON', '{}')
    monkeypatch.setenv('PBS_JOBID', '102.fixture')

    worker = W.Worker(profile, 'http://127.0.0.1:9', transport=lambda *args: None)
    try:
        assert W.read(spool/'WORKER.lock') == dict(
            allocation=allocation.name, pbs_job_id='102.fixture', clock_id=stamp()['clock_id'])
    finally:
        worker.close()


def test_prior_keeper_session_end_releases_resources_without_retry(tmp_path):
    from trottertracks import rpe_pbs_attempt_control as control
    old = tmp_path/'old-session'; old.mkdir()
    attempt = tmp_path/'attempt'; attempt.mkdir()
    assignment = dict(job_id='j', attempt_id='a', request_sha256='fixed')
    owner = dict(assignment, allocation_dir=str(old), token=old.name, pbs_job_id='123.artificial',
                 clock_id='prior:boot', supervisor_pid=42)
    W.atomic(attempt/control.OWNER, owner)
    W.atomic(attempt/'SUPERVISOR_STARTED.json', {'pid':42})
    W.atomic(old/'ALLOCATION.json', {'job_id':owner['pbs_job_id']})
    W.atomic(old/'SESSION_START.json', {'job_id':owner['pbs_job_id'],'epoch':1})
    profile = {'pbs':{'allocation_dir':str(tmp_path/'new-session')}}
    assert control.exit_evidence(attempt, assignment, profile, lambda *_:False) is None
    W.atomic(old/'SESSION_END.json', {'reason':'WORKER_ERROR','returncode':3,'epoch':2})
    proof = control.exit_evidence(attempt, assignment, profile, lambda *_:False)
    assert proof['keeper_session_end']['returncode'] == 3
    assert proof['attempt_id'] == 'a' and not proof['operator_stop']
    assert control.exit_evidence(attempt, dict(assignment, attempt_id='different'), profile, lambda *_:False) is None


def test_live_launch_window_ignores_another_supervisors_marker(tmp_path, monkeypatch):
    monkeypatch.setenv('PBS_JOBID', 'fixture.pbs')
    monkeypatch.setenv('RPE_PBS_Q3_ALLOCATION_DIR', '/synthetic-allocation')
    profile, assignment = fixture(tmp_path)
    profile.update(host_id='local', slot_policy=dict(mode='auto'),
                   **{W.AuditPilot.UNIFIED: True, W.AuditPilot.PBS_POLICY: dict(
                       job_id='fixture.pbs', allocation_dir='/synthetic-allocation',
                       memory_bytes=350*W.AuditPilot.GIB)})
    worker = W.Worker(profile, 'http://127.0.0.1:1')
    try:
        attempt = worker.work/assignment['job_id']/assignment['attempt_id']
        attempt.mkdir(parents=True)
        worker.records[attempt] = assignment
        W.atomic(attempt/'WORKER_PROFILE.json', profile)
        W.save_state(attempt, 'RUNNING')
        W.atomic(attempt/'WORKER_LAUNCH.json', dict(pid=501, supervisor_pid=500,
            epoch=time.time()-W.PBSAttempt.STOP_GRACE_SECONDS-1))
        monkeypatch.setattr(W, 'process_alive', lambda pid, path: True)
        monkeypatch.setattr(W.Resources, 'owned_tree_sample', lambda pid: dict(rss_bytes=1000, cpu_seconds=0))
        with (patch.object(W.Resources, 'decide_slots', wraps=W.Resources.decide_slots) as decide,
              patch.object(W, 'launch_pids', return_value=(500,)) as owned):
            worker._resource_offer()
            assert decide.call_args.args[3][0]['launch_observed'] is True
            owned.return_value = (502,)
            worker._resource_offer()
            assert decide.call_args.args[3][0]['launch_observed'] is False
            assert not worker._live_launch_records
    finally:
        worker.close()


def test_live_startup_rss_requires_a_body_and_two_current_samples(tmp_path):
    assignment = {'request': {'route': {'kind': 'preparation'}}}
    rss = {'sampled_pids': 3, 'rss_bytes': 1000}
    clock = {'clock_id': 'local-boot', 'monotonic': 1}
    identity = (1, 2, 100., 'local-boot')
    assert W.startup_rss_observation(tmp_path, assignment, rss, clock, identity, None) is None
    (tmp_path/'JOB_STAGES.jsonl').write_text(json.dumps(dict(clock, event='PREPARATION_BODY_START')) + '\n')
    assert W.startup_rss_observation(tmp_path, assignment, dict(rss, sampled_pids=2), clock, identity, None) is None
    first = W.startup_rss_observation(tmp_path, assignment, rss, clock, identity, None)
    assert first[3] is None
    same = W.startup_rss_observation(tmp_path, assignment, rss, dict(clock, monotonic=1.1), identity, first)
    assert same == first
    second = W.startup_rss_observation(tmp_path, assignment, dict(rss, rss_bytes=1200),
                                       dict(clock, monotonic=2), identity, first)
    assert second[3] > 200
    stale = W.startup_rss_observation(tmp_path, assignment, rss, dict(clock, monotonic=40), identity, second)
    assert stale[3] is None
    changed = W.startup_rss_observation(tmp_path, assignment, rss, clock, (1, 3, 100., 'local-boot'), first)
    assert changed[3] is None


def test_hchain_startup_uses_owned_receipt_then_two_rss_samples(tmp_path):
    assignment = dict(job_id='q3', request=dict(request_id='q3', configuration_id='case',
        N_X=[3], N_Y=[3], route={'kind': 'hchain_scoped_q3'}))
    identity = (1, 2, 100., 'local-boot')
    marker = tmp_path/'HCHAIN_STARTED.json'
    receipt = dict(request_id='q3', identity=dict(configuration_id='case',
        allocation=[dict(m=0, N_X=3, N_Y=3)]))

    def sample(when, previous=None):
        clock = dict(clock_id='local-boot', monotonic=when)
        return W.startup_rss_observation(tmp_path, assignment, dict(sampled_pids=2, rss_bytes=1000),
                                         clock, identity, previous)

    marker.write_text(json.dumps(dict(receipt, request_id='other')))
    assert sample(1) is None
    marker.write_text(json.dumps(dict(receipt, identity=dict(receipt['identity'], allocation=[]))))
    assert sample(1) is None
    marker.write_text(json.dumps(receipt))
    found = sample(1)
    assert found == (identity, 1, None, None)
    assert sample(1.1, found) == found
    first = sample(2, found)
    assert first == (identity, 2, 1000, None)
    assert sample(3, first) == (identity, 3, 1000, 0)


def test_mailbox_readiness_reuses_resource_bounded_parallel_checker():
    challenges=[{'job_id':'a'},{'job_id':'b'},{'job_id':'c'}]
    profile={'host_id':'fixture'}
    with patch.object(W.Resources,'resource_snapshot',return_value={'allowed_cpu_count':4,'machine_mem_available_bytes':4*1024**3}), \
         patch.object(W,'host_fingerprints',return_value={'host_fingerprints':{},'readiness_errors':{}}) as check:
        assert W.mailbox(profile,'readiness',{'challenges':challenges})['host_id']=='fixture'
        assert check.call_args.kwargs['q3_parallel']==2
        assert check.call_args.kwargs['preparation_parallel']==2


def test_terminal_telemetry_ack_drops_only_matching_sample():
    worker=object.__new__(W.Worker)
    worker.profile={}
    sample={'attempt_id':'a','completed':True}
    worker._terminal_preparation_observations={'path':sample}
    worker._capacity_feedback({'preparation_observation_ack':{'a':'wrong'}})
    assert worker._terminal_preparation_observations
    worker._capacity_feedback({'preparation_observation_ack':{'a':W.digest(sample)}})
    assert not worker._terminal_preparation_observations


def test_mailbox_cached_storage_never_scans_on_pending_measurement(tmp_path):
    from trottertracks import rpe_worker_storage as storage
    policy={'limit_bytes':1000000,'roots':[str(tmp_path)],'sample_path':str(tmp_path/'sample.json')}
    with patch.object(storage,'_used_bytes',side_effect=AssertionError('poll must not scan disk')):
        result=storage.report(policy,proactive=True,cache_only=True)
    assert not result['accepting_new_jobs'] and result['reason']=='STORAGE_MEASUREMENT_PENDING'


def test_native_overlay_new_mailbox_action_does_not_use_old_parser(tmp_path,monkeypatch,capsys):
    import io, sys
    import run_rpe_native_worker_overlay as overlay
    from trottertracks import rpe_q3_worker as worker
    path=tmp_path/'profile.json';path.write_text('{}')
    monkeypatch.setattr(overlay,'load_overlay',lambda:tmp_path)
    monkeypatch.setattr(overlay.runpy,'run_path',lambda *_a,**_kw:pytest.fail('frozen CLI rejects new action'))
    monkeypatch.setattr(worker,'mailbox',lambda profile,action,payload:{'ok':action=='storage-sample'})
    monkeypatch.setattr(sys,'argv',['overlay','--profile',str(path),'--mailbox','storage-sample'])
    monkeypatch.setattr(sys,'stdin',io.StringIO('{}'))
    overlay.main()
    assert json.loads(capsys.readouterr().out)=={'ok':True}


@pytest.mark.parametrize('pipeline', [False, True])
def test_artifact_inventory_worker_sends_full_after_ack_loss(tmp_path,monkeypatch,pipeline):
    from trottertracks import _pipeline_pbs_q3_worker as packaged
    from trottertracks.rpe_pbs import PbsManager
    from trottertracks.rpe_preparation_artifacts import ArtifactCache
    profile, _ = fixture(tmp_path)
    hashes = ['a'*64]
    monkeypatch.setattr(ArtifactCache,'hashes',lambda self:list(hashes))
    worker = (packaged if pipeline else W).Worker(profile,'',transport=FakeController(None))
    manager = object.__new__(PbsManager)

    def exchange():
        payload = worker._artifact_inventory_payload()
        received = payload.copy()
        ack = manager._artifact_inventory('token',received)
        if ack:
            assert received['cached_artifact_sha256'] == hashes
        worker._capacity_feedback({'artifact_inventory_ack':ack} if ack else {})
        return payload

    try:
        inventory = worker._poll_inventory
        assert exchange() == {}
        inventory.thread.join(2)
        full = exchange()
        assert full['cached_artifact_sha256'] == hashes
        revision = {'artifact_inventory_revision':W.digest(hashes)}
        assert exchange() == revision

        # Withholding a hint during a refresh is not an ACK loss.
        inventory.next_refresh = 0
        assert exchange() == {}
        inventory.thread.join(2)
        assert exchange() == revision

        # A controller restart does lose the ACK, requiring a full resend.
        manager.artifact_inventory.clear()
        assert exchange() == revision
        assert exchange() == full
        hashes.append('b'*64)
        inventory.next_refresh = 0
        assert exchange() == {}
        inventory.thread.join(2)
        assert exchange()['cached_artifact_sha256'] == hashes
    finally:
        worker.close()


def test_fixed_git_blob_cache_keeps_full_sha_and_resolves_locator(monkeypatch):
    from collections import OrderedDict
    from trottertracks import rpe_q3_coordinator as Q
    commit = W.head(ROOT)
    path = 'AGENTS.md'
    expected = hashlib.sha256(subprocess.check_output(['git','show',commit+':'+path],cwd=ROOT)).hexdigest()
    monkeypatch.setattr(Q, '_blob_hashes', OrderedDict())
    reads = []
    original = Q._read_git_blob_hashes

    def read(root, objects):
        reads.append(tuple(objects))
        return original(root, objects)

    monkeypatch.setattr(Q, '_read_git_blob_hashes', read)
    assert Q.fixed_git_blob_sha(ROOT,commit,path)==expected
    assert Q.fixed_git_blob_sha(ROOT,commit,path)==expected
    assert len(reads) == 1


def test_concurrent_fixed_blob_read_keeps_single_exact_result_and_retries_errors(monkeypatch):
    from concurrent.futures import Future, ThreadPoolExecutor
    import pytest
    from trottertracks import rpe_q3_coordinator as Q

    reading = threading.Event()
    sharing = threading.Event()
    release = threading.Event()
    reads = []

    class ObservedFuture(Future):
        def result(self, timeout=None):
            sharing.set()
            return super().result(timeout)

    def read(root, objects):
        reads.append((root, *objects))
        reading.set()
        assert release.wait(5)
        if len(reads) == 1:
            raise OSError('temporary fixture read error')
        return {object_id: 'f' * 64 for object_id in objects}

    monkeypatch.setattr(Q, 'Future', ObservedFuture)
    monkeypatch.setattr(Q, '_read_git_blob_hashes', read)
    key = ('fixture-root', 'a' * 40)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(Q._shared_immutable_git_blob_sha, *key)
        assert reading.wait(5)
        again = pool.submit(Q._shared_immutable_git_blob_sha, *key)
        try:
            assert sharing.wait(5)
        finally:
            release.set()
        for pending in (first, again):
            with pytest.raises(OSError, match='temporary fixture'):
                pending.result(timeout=5)
    assert reads == [key]
    assert Q._shared_immutable_git_blob_sha(*key) == 'f' * 64
    assert reads == [key, key]


def test_assignment_verifies_fixed_inputs_with_one_git_locator_read(tmp_path, monkeypatch):
    from collections import OrderedDict
    import pytest
    from trottertracks import rpe_q3_coordinator as Q
    profile, assignment = fixture(str(tmp_path))
    commit = assignment['source_manifest']['commit']
    paths = ['AGENTS.md', 'PROJECT_MAP.md']
    assignment['input_hashes'] = [
        dict(commit=commit, path=path, sha256=hashlib.sha256(subprocess.check_output(
            ['git', 'show', commit + ':' + path], cwd=ROOT)).hexdigest()) for path in paths
    ]
    original = Q._fixed_blob_locations
    calls = []
    def resolve(root, locators):
        calls.append(tuple(locators))
        return original(root, locators)
    monkeypatch.setattr(Q, '_fixed_blob_locations', resolve)
    monkeypatch.setattr(Q, '_blob_hashes', OrderedDict())
    original_popen = subprocess.Popen
    body_calls = []

    def popen(command, *args, **kwargs):
        if command == ['git', '--no-replace-objects', 'cat-file', '--batch']:
            body_calls.append(command)
        return original_popen(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, 'Popen', popen)
    assert W.validate_assignment(profile, assignment)['request_id'] == assignment['job_id']
    assert calls == [tuple((commit, path) for path in paths)]
    assert len(body_calls) == 1
    assignment['input_hashes'][1]['sha256'] = '0' * 64
    with pytest.raises(ValueError, match='Fixed input hash differs: PROJECT_MAP.md'):
        W.validate_assignment(profile, assignment)
    assert len(body_calls) == 1
    with pytest.raises(Q.FixedGitBlobMissing, match='missing'):
        Q.fixed_git_blob_hashes(ROOT, [(commit, paths[0]), (commit, 'missing')])


def test_native_overlay_import_check_rejects_stale_bound_attribute():
    import run_rpe_native_worker_overlay as overlay
    from trottertracks import rpe_host_profiles as profiles,rpe_q3_timing as timing
    from types import SimpleNamespace
    import pytest
    resources=SimpleNamespace(stamp=timing.stamp)
    storage=object()
    worker=SimpleNamespace(Resources=resources,Storage=storage,stamp=timing.stamp,
        timing_append=timing.append,_select_q3_profile=profiles.select_host_profile,
        validate_adapter_profile=profiles.validate_adapter_profile,check_runtime_profile=profiles.check_runtime_profile)
    overlay.check_imports(worker,resources,storage,timing,profiles)
    worker.stamp=lambda:None
    with pytest.raises(ValueError,match='reference differs: stamp'):
        overlay.check_imports(worker,resources,storage,timing,profiles)


def test_default_prefix_cache_limit_uses_existing_storage_high_water_policy(tmp_path):
    profile,assignment=fixture(str(tmp_path))
    profile['prefix_cache_directory']=str(tmp_path/'prefix')
    profile['storage_limit']={'limit_bytes':10*2**30,'roots':[str(tmp_path)],
                              'sample_path':str(tmp_path/'storage.json')}
    resolved=W.validate_assignment(profile,assignment)
    assert resolved['execution_profile']['prefix_cache_max_bytes']==7*2**30
    assignment['request']['execution_profile']={'prefix_cache_max_bytes':123}
    assignment['request_sha256']=W.digest(assignment['request'])
    assert W.validate_assignment(profile,assignment)['execution_profile']['prefix_cache_max_bytes']==123


def test_readiness_runtime_cache_is_batch_local_and_stat_bound(tmp_path):
    from trottertracks.rpe_plan_readiness import RuntimeProbeBatch
    interpreter=tmp_path/'launcher'
    interpreter.write_text('first')
    calls=[]
    def probe():
        calls.append(1)
        return {'version':str(len(calls))}
    first=RuntimeProbeBatch()
    assert first.get(str(interpreter),False,probe)=={'version':'1'}
    assert first.get(str(interpreter),False,probe)=={'version':'1'}
    interpreter.write_text('second')
    assert first.get(str(interpreter),False,probe)=={'version':'2'}
    assert RuntimeProbeBatch().get(str(interpreter),False,probe)=={'version':'3'}


def test_readiness_view_cache_detects_tracked_edits_and_index_changes(tmp_path):
    import subprocess
    from unittest.mock import patch
    from trottertracks import rpe_plan_readiness as readiness
    def git(*args):return subprocess.check_output(['git',*args],cwd=tmp_path)
    git('init','-q');git('config','user.name','fixture');git('config','user.email','fixture@example.invalid')
    tracked=tmp_path/'tracked';tracked.write_text('one');git('add','tracked');git('commit','-qm','fixture')
    cache=readiness.RuntimeProbeBatch()
    with patch.object(readiness,'_view_fingerprint',wraps=readiness._view_fingerprint) as probe:
        first=cache.view(tmp_path)
        assert cache.view(tmp_path)==first and probe.call_count==1
        tracked.write_text('two')
        changed=cache.view(tmp_path)
        assert changed['tracked_changes'] and probe.call_count==2
        git('add','tracked')
        assert cache.view(tmp_path)==changed and probe.call_count==3
        tracked.unlink()
        assert cache.view(tmp_path)['tracked_changes']['tracked']=='MISSING'


def test_terminal_observation_ack_is_durable_and_exact(tmp_path):
    worker=object.__new__(W.Worker)
    worker.profile={}
    attempt=tmp_path/'attempt';attempt.mkdir()
    sample={'attempt_id':'a','completed':True}
    worker._terminal_preparation_observations={attempt:sample}
    worker._capacity_feedback({'preparation_observation_ack':{'a':'wrong'}})
    assert not (attempt/'PREPARATION_OBSERVATION_ACK.json').exists()
    worker._capacity_feedback({'preparation_observation_ack':{'a':W.digest(sample)}})
    assert W.read(attempt/'PREPARATION_OBSERVATION_ACK.json')=={'sha256':W.digest(sample)}
    assert not worker._terminal_preparation_observations


def test_implicit_prefix_budget_subtracts_non_cache_usage(tmp_path):
    from trottertracks import rpe_worker_storage as storage
    import time
    p={'limit_bytes':1000,'roots':[str(tmp_path)],'sample_path':str(tmp_path/'sample.json')}
    caches=[str(tmp_path/'cache1'),str(tmp_path/'cache2')]
    assert storage.implicit_prefix_budget(p,caches,700)==350
    W.atomic(Path(p['sample_path']),dict(policy=storage.policy_identity(p),sampled_epoch=time.time(),
        report=dict(used_bytes=800,prefix_cache_bytes=300,prefix_cache_roots=caches)))
    assert storage.implicit_prefix_budget(p,caches,700)==100


def test_legacy_overlay_missing_new_hash_helpers_still_checks_fixed_content(tmp_path,monkeypatch):
    import pytest
    from trottertracks import rpe_q3_coordinator as Q
    profile,assignment=fixture(str(tmp_path))
    path='scripts/run_rpe_optimizer_q3_job.py';commit=assignment['source_manifest']['commit']
    blob=subprocess.check_output(['git','show',commit+':'+path],cwd=ROOT)
    assignment['input_hashes']=[dict(commit=commit,path=path,sha256=hashlib.sha256(blob).hexdigest())]
    monkeypatch.delattr(W.Preparation,'fixed_file_sha')
    monkeypatch.delattr(Q,'fixed_git_blob_hashes')
    monkeypatch.delattr(Q,'fixed_git_blob_sha')
    assert W.validate_assignment(profile,assignment)['request_id']==assignment['job_id']
    assignment['input_hashes'][0]['sha256']='0'*64
    with pytest.raises(ValueError,match='Fixed input hash differs'):
        W.validate_assignment(profile,assignment)


def test_runtime_probe_shared_view_does_not_share_runtime_metadata(tmp_path):
    from trottertracks.rpe_plan_readiness import RuntimeProbeBatch
    interpreter=tmp_path/'python';interpreter.write_text('fixture')
    shared=RuntimeProbeBatch(view_ttl=30.)
    first=RuntimeProbeBatch(shared_view=shared)
    second=RuntimeProbeBatch(shared_view=shared)
    assert first.get(str(interpreter),False,lambda:{'packages':'old'})=={'packages':'old'}
    assert second.get(str(interpreter),False,lambda:{'packages':'new'})=={'packages':'new'}


def test_mailbox_terminal_index_avoids_repeat_assignment_json_reads(tmp_path,monkeypatch):
    profile,assignment=fixture(str(tmp_path))
    attempt=Path(profile['work_dir'])/assignment['job_id']/assignment['attempt_id'];attempt.mkdir(parents=True)
    W.atomic(attempt/'ASSIGNMENT.json',assignment)
    W.atomic(attempt/'WORKER_STATE.json',{'state':'TRANSFERRED','detail':{}})
    first=W.Worker(profile,'http://unused',metadata_fast=True)
    try:first._resource_offer()
    finally:first.close()
    original=W.read
    def read(path):
        if Path(path) in (attempt/'ASSIGNMENT.json',attempt/'WORKER_STATE.json'):
            raise AssertionError('unchanged terminal JSON should not be opened')
        return original(path)
    monkeypatch.setattr(W,'read',read)
    second=W.Worker(profile,'http://unused',metadata_fast=True)
    try:
        assert attempt in second._terminal_resources and attempt not in second.records
        assert second._resource_offer()['occupied']==0
    finally:second.close()


def test_native_pbs_restart_reuses_terminal_facts_and_loads_active_attempts(tmp_path,monkeypatch):
    profile,assignment=fixture(str(tmp_path))
    profile['host_id']='local'
    assignment=dict(assignment,host_id='local')
    monkeypatch.setenv('RPE_PBS_INDEPENDENT_PREPARATION','1')
    monkeypatch.setenv('RPE_PBS_LOCAL_HORIZON','{}')
    monkeypatch.setattr(W.Resources,'physical_resource_host',lambda clock=None:'pbs-fixture')
    work=Path(profile['work_dir'])
    terminal=work/assignment['job_id']/assignment['attempt_id']
    active=terminal.with_name('active-attempt')
    for path, state in ((terminal,'TRANSFERRED'),(active,'RUNNING')):
        path.mkdir(parents=True)
        W.atomic(path/'ASSIGNMENT.json',dict(assignment,attempt_id=path.name))
        W.atomic(path/'WORKER_STATE.json',dict(state=state,detail={}))
    first=W.Worker(profile,'http://unused')
    try:first._resource_offer()
    finally:first.close()
    original=W.read
    def read(path):
        assert Path(path) != terminal/'ASSIGNMENT.json'
        return original(path)
    monkeypatch.setattr(W,'read',read)
    second=W.Worker(profile,'http://unused')
    try:
        assert terminal in second._terminal_resources
        assert list(second.records)==[active]
        assert second.pending()
    finally:second.close()
    monkeypatch.setattr(W,'read',original)
    W.atomic(terminal/'WORKER_STATE.json',dict(state='COMPLETED_PENDING_TRANSFER',detail={}))
    third=W.Worker(profile,'http://unused')
    try:
        assert terminal not in third._terminal_resources
        assert set(third.records)=={active,terminal}
    finally:third.close()


def test_native_pbs_stale_terminal_measurements_do_not_block_first_poll(tmp_path, monkeypatch):
    profile, assignment = fixture(str(tmp_path))
    profile['host_id'] = assignment['host_id'] = 'local'
    monkeypatch.setenv('RPE_PBS_INDEPENDENT_PREPARATION', '1')
    monkeypatch.setenv('RPE_PBS_LOCAL_HORIZON', '{}')
    monkeypatch.setattr(W.Resources, 'physical_resource_host', lambda clock=None: 'pbs-fixture')
    attempt = Path(profile['work_dir'])/assignment['job_id']/assignment['attempt_id']
    attempt.mkdir(parents=True)
    W.atomic(attempt/'ASSIGNMENT.json', assignment)
    W.atomic(attempt/'WORKER_STATE.json', dict(state='TRANSFERRED', detail={}))
    old = W.Worker(profile, 'http://unused')
    try:
        old._terminal_profile_key = 'legacy-transport-profile'
        old._remember_terminal(attempt, assignment)
    finally:
        old.close()

    with patch.object(W.Worker, '_terminal_identity', side_effect=AssertionError('stale index cannot match')):
        worker = W.Worker(profile, 'http://unused')
    try:
        assert not worker.records and not worker.pending()
        assert worker._resource_offer()['occupied'] == 0
        assert attempt not in worker._terminal_resources
        worker._open_native_lanes()
        worker._rebuild_terminal_metadata(worker._native_collection)
        worker._terminal_rebuild_future.result(timeout=5)
        worker._rebuild_terminal_metadata(worker._native_collection)
        assert worker._terminal_resources[attempt]['state'] == 'TRANSFERRED'
    finally:
        worker.close()

    updated = W.Worker(dict(profile, transport_generation='new-common-release'), 'http://unused')
    try:
        assert attempt in updated._terminal_resources
        assert not updated._terminal_rebuild
    finally:
        updated.close()


def test_exclusive_mailbox_restart_scans_only_active(tmp_path,monkeypatch):
    profile,assignment=fixture(str(tmp_path));profile['mailbox_indexed_spool']=True
    worker=W.Worker(profile,'http://unused',metadata_fast=True)
    try:
        worker._acquire(assignment)
        attempt=worker.work/assignment['job_id']/assignment['attempt_id']
        W.save_state(attempt,'TRANSFERRED');worker._resource_offer()
    finally:worker.close()
    original=Path.glob
    def no_history(path,pattern):
        if pattern=='*/*/ASSIGNMENT.json':raise AssertionError('metadata poll scanned history')
        return original(path,pattern)
    monkeypatch.setattr(Path,'glob',no_history)
    info=W.mailbox(profile,'status',{'metadata_only':True})
    assert info['attempts']==[] and info['cached_prefixes']==[assignment['prefix_key']]
    assert W.mailbox(profile,'resources')['resource_report']['occupied']==0
    assert W.mailbox(profile,'ack',{'job_id':assignment['job_id'],'attempt_id':assignment['attempt_id']})['duplicate']


def test_indexed_spool_rebuilds_legacy_history_and_after_source_change(tmp_path):
    profile,assignment=fixture(str(tmp_path));profile['mailbox_indexed_spool']=True
    attempt=Path(profile['work_dir'])/assignment['job_id']/assignment['attempt_id'];attempt.mkdir(parents=True)
    W.atomic(attempt/'ASSIGNMENT.json',assignment)
    W.atomic(attempt/'WORKER_STATE.json',{'state':'TRANSFERRED','detail':{}})
    index=Path(profile['work_dir'])/'MAILBOX_ACTIVE_V1.json'
    first=W.Worker(profile,'http://unused',metadata_fast=True)
    try:
        assert not first.records and W.read(index)['active'] == []
        assert first._cached_prefixes() == [assignment['prefix_key']]
        assert first._resource_offer()['occupied'] == 0
    finally:first.close()
    saved=W.read(index);saved['identity']['source']='old-source';W.atomic(index,saved)
    second=W.Worker(profile,'http://unused',metadata_fast=True)
    try:
        assert attempt not in second.records
        assert W.read(index)['active'] == []
        assert second._cached_prefixes() == [assignment['prefix_key']]
        assert second._resource_offer()['occupied']==0
    finally:second.close()
    index.write_text('corrupt fixture')
    third=W.Worker(profile,'http://unused',metadata_fast=True)
    try:assert third._resource_offer()['occupied']==0
    finally:third.close()


def test_terminal_advisory_index_compacts_and_recovers_corruption(tmp_path):
    from types import SimpleNamespace
    import json
    index=tmp_path/'TERMINAL_METADATA.jsonl'
    index.write_text(''.join(json.dumps({'path':'job/attempt','n':i})+'\n' for i in range(160)))
    worker=SimpleNamespace(work=tmp_path)
    assert W.Worker._read_terminal_index(worker)=={'job/attempt':{'path':'job/attempt','n':159}}
    assert len(index.read_text().splitlines())==1
    index.write_text('not json\n')
    assert W.Worker._read_terminal_index(worker)=={}
    assert not index.exists()


def test_worker_rechecks_foreign_owner_without_relaunch(tmp_path,monkeypatch):
    from types import SimpleNamespace
    attempt=tmp_path/'job/attempt';assignment={'job_id':'job','attempt_id':'attempt','request_sha256':'fixed'}
    worker=W.Worker.__new__(W.Worker);worker.outside_current_run={attempt:100};worker.reported={}
    calls=[];worker._reconcile=lambda *_:{'state':'COMPLETED_PENDING_TRANSFER','detail':{}}
    worker._launch=lambda *_:(_ for _ in ()).throw(AssertionError('must not launch retained result'))
    def post(endpoint,payload):
        calls.append(endpoint)
        return {'ok':True,'state':'UNKNOWN'}
    worker._post=post
    monkeypatch.setattr(W.time,'monotonic',lambda:99)
    worker._service_attempt(attempt,assignment,transfer=False);assert not calls
    monkeypatch.setattr(W.time,'monotonic',lambda:101)
    worker._service_attempt(attempt,assignment,transfer=False)
    assert calls==['/v1/attempt','/v1/state'] and attempt not in worker.outside_current_run
    worker.outside_current_run[attempt]=100;worker._reconcile=lambda *_:{'state':'ASSIGNED','detail':{}}
    worker._service_attempt(attempt,assignment,transfer=False)
    assert attempt in worker.outside_current_run  # only redispatch can launch


def test_legacy_readiness_probe_constructor_with_native_overlay(monkeypatch):
    from trottertracks import rpe_plan_readiness as R,rpe_host_eligibility as H
    class LegacyProbe:
        def __init__(self):pass
    monkeypatch.setattr(R,'RuntimeProbeBatch',LegacyProbe)
    def fingerprint(assignment,profile,*,runtime_cache=None):
        assert isinstance(runtime_cache,LegacyProbe)
        return {'fixed':assignment['job_id']}
    monkeypatch.setattr(H,'current_host_fingerprint',fingerprint)
    challenges=[{'job_id':name,'request':{'route':{'kind':'artificial'}}} for name in ('a','b')]
    worker=W.Worker.__new__(W.Worker);worker.profile={}
    assert worker._check_challenges(challenges,{'slots':2})['host_fingerprints']=={'a':{'fixed':'a'},'b':{'fixed':'b'}}
    assert W.host_fingerprints({},challenges,view_cache=object())['readiness_errors']=={}


def test_selected_attempt_preserves_host_wide_prefix_budget(tmp_path):
    profile,assignment=fixture(str(tmp_path))
    profile['storage_limit']={'limit_bytes':10*2**30,'roots':[str(tmp_path)],'sample_path':str(tmp_path/'sample.json')}
    routed=dict(profile,prefix_cache_directory=str(tmp_path/'routed'))
    profile['route_profiles']=[dict(route_kind='artificial',profile=routed)]
    worker=W.Worker(profile,'http://unused')
    try:
        worker._acquire(assignment)
        selected=W.read(Path(profile['work_dir'])/assignment['job_id']/assignment['attempt_id']/'WORKER_PROFILE.json')
        assert 'route_profiles' not in selected
        assert set(W.Storage.prefix_caches(selected))=={profile['prefix_cache_directory'],routed['prefix_cache_directory']}
        assert W.validate_assignment(selected,assignment)['execution_profile']['prefix_cache_max_bytes']==7*2**30//2
    finally:worker.close()


def test_legacy_mailbox_ack_reads_only_requested_attempt(tmp_path,monkeypatch):
    import pytest
    profile,assignment=fixture(str(tmp_path));root=Path(profile['work_dir'])
    target=root/assignment['job_id']/assignment['attempt_id'];target.mkdir(parents=True)
    W.atomic(target/'ASSIGNMENT.json',assignment)
    W.save_state(target,'COMPLETED_PENDING_TRANSFER')
    for i in range(50):
        other=root/f'history-{i}'/'attempt';other.mkdir(parents=True)
        W.atomic(other/'ASSIGNMENT.json',dict(assignment,job_id=f'history-{i}',attempt_id='attempt'))
        W.save_state(other,'TRANSFERRED')
    glob=Path.glob;read=W.read;reads=[]
    def no_scan(path,pattern):
        assert pattern!='*/*/ASSIGNMENT.json'
        return glob(path,pattern)
    def only_target(path):
        if Path(path).name=='ASSIGNMENT.json':
            reads.append(Path(path));assert Path(path)==target/'ASSIGNMENT.json'
        return read(path)
    monkeypatch.setattr(Path,'glob',no_scan);monkeypatch.setattr(W,'read',only_target)
    monkeypatch.setattr(W.Worker,'_read_terminal_index',lambda *_:pytest.fail('ACK read terminal index'))
    ack={'job_id':assignment['job_id'],'attempt_id':assignment['attempt_id']}
    assert W.mailbox(profile,'ack',ack)=={'ok':True,'duplicate':False}
    assert W.mailbox(profile,'ack',ack)=={'ok':True,'duplicate':True}
    assert reads==[target/'ASSIGNMENT.json']*2
    W.atomic(target/'ASSIGNMENT.json',dict(assignment,attempt_id='other'))
    with pytest.raises(ValueError,match='completion owner differs'):W.mailbox(profile,'ack',ack)


def test_legacy_submit_batch_uses_existing_terminal_metadata(tmp_path,monkeypatch):
    profile,assignment=fixture(str(tmp_path))
    target=Path(profile['work_dir'])/assignment['job_id']/assignment['attempt_id'];target.mkdir(parents=True)
    W.atomic(target/'ASSIGNMENT.json',assignment);W.save_state(target,'TRANSFERRED')
    first=W.Worker(profile,'http://unused',metadata_fast=True)
    try:first._resource_offer()
    finally:first.close()
    read=W.read
    def no_history(path):
        assert Path(path)!=target/'ASSIGNMENT.json'
        return read(path)
    monkeypatch.setattr(W,'read',no_history)
    assert W.mailbox_submit_batch(profile,[])==[]


@pytest.mark.parametrize('packaged', [False, True], ids=['native', 'pbs-launcher'])
def test_terminal_resource_offer_reads_decimal_outcome_once_through_transfer(tmp_path, monkeypatch, packaged):
    from trottertracks import _pipeline_pbs_q3_worker as pbs_worker
    module = pbs_worker if packaged else W
    profile, assignment = fixture(str(tmp_path))
    profile['slot_policy'] = dict(mode='auto')
    attempt = Path(profile['work_dir']) / assignment['job_id'] / assignment['attempt_id']
    attempt.mkdir(parents=True)
    outcome = attempt / 'OUTCOME.json'
    raw = ('{"request_id":"' + assignment['job_id'] +
           '","status":"MODEL_BOUND_MEETS_ADOPTED_THRESHOLD","proof":' + '9' * 237369 + '}')
    outcome.write_text(raw)
    W.atomic(attempt / 'ASSIGNMENT.json', assignment)
    W.atomic(attempt / 'WORKER_PROFILE.json', profile)
    W.atomic(attempt / 'PROCESS_RETURN.json', dict(returncode=0, signal=None))
    W.atomic(attempt / 'Q3_EXECUTION_RESOURCES.json', {})
    W.save_state(attempt, 'COMPLETED_PENDING_TRANSFER')

    opened = []
    original_open = Path.open
    def count_open(path, *args, **kwargs):
        if path == outcome:
            opened.append(path)
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', count_open)
    worker = module.Worker(profile, 'http://unused')
    try:
        worker._resource_offer()
        worker._resource_offer()
        W.save_state(attempt, 'TRANSFERRED')
        worker._resource_offer()
        terminal = worker.terminal_resources if packaged else worker._terminal_resources
        assert terminal[attempt]['terminal_success'] is True
        assert attempt not in worker._pending_terminal_outcomes
        assert opened == [outcome]
    finally:
        worker.close()
    assert outcome.read_text() == raw


def test_terminal_resource_fields_follow_replacement_and_preserve_string_ids(tmp_path):
    from trottertracks import rpe_q3_resources as R
    path = tmp_path / 'OUTCOME.json'
    cache = {}
    assert R.terminal_outcome_fields(tmp_path, cache) == {}
    path.write_text('{')
    assert R.terminal_outcome_fields(tmp_path, cache) == {}
    assert not cache
    W.atomic(path, dict(request_id=123, status='INCONCLUSIVE'))
    assert R.terminal_outcome_fields(tmp_path, cache) == {'status': 'INCONCLUSIVE'}
    W.atomic(path, dict(request_id='123', status='PREPARATION_COMPLETE', proof='0xabc'))
    assert R.terminal_outcome_fields(tmp_path, cache) == {'request_id': '123', 'status': 'PREPARATION_COMPLETE'}
    path.unlink()
    assert R.terminal_outcome_fields(tmp_path, cache) == {}


def test_inconclusive_resource_receipts_rebuild_old_terminal_indexes(tmp_path):
    """An operational sample is not a scientific PASS or a retry."""
    from trottertracks import rpe_q3_resources as R
    for indexed in (False, True):
        profile, assignment = fixture(str(tmp_path/str(indexed)))
        profile.update(dp_workers=2, slot_policy=dict(mode='auto', separate_task_resources=True,
            pack_measured_task_classes=True), mailbox_indexed_spool=indexed)
        request = assignment['request']
        request['route'] = dict(kind='hchain_scoped_q3', view_commit='a'*40)
        assignment.update(request_sha256=W.digest(request), q3_evaluator='RPE_FINITE_SUPPORT_MSE_V1')
        kind = R.measured_resource_class(request, assignment['q3_evaluator'], profile)
        attempt = Path(profile['work_dir'])/assignment['job_id']/assignment['attempt_id']
        attempt.mkdir(parents=True)
        receipt = dict(returncode=0, signal=None, wall_seconds=2.)
        outcome = dict(request_id=assignment['job_id'], status='INCONCLUSIVE')
        sample = dict(schema='RPE_Q3_EXECUTION_RESOURCES_V1', key='b'*64,
            policy_host_id=profile['host_id'], host_id=profile['host_id'],
            job_id=assignment['job_id'], attempt_id=assignment['attempt_id'], request_sha256=assignment['request_sha256'],
            method=request['method'], route_kind=request['route']['kind'], dp_workers=2,
            task_cpu_count=2, wall_seconds=2., cpu_seconds=3., samples=4, peak_rss_bytes=95_141_888)
        for name, value in [('ASSIGNMENT.json',assignment), ('WORKER_STATE.json',dict(state='TRANSFERRED',detail={})),
                            ('WORKER_PROFILE.json',profile), ('PROCESS_RETURN.json',receipt), ('OUTCOME.json',outcome),
                            ('Q3_EXECUTION_RESOURCES.json',sample)]:
            W.atomic(attempt/name,value)
        assert not R.successful_terminal_sample(attempt)
        for change in (dict(attempt_id='old'), dict(policy_host_id='foreign'), dict(request_sha256='wrong'),
                       dict(samples=1)):
            W.atomic(attempt/'Q3_EXECUTION_RESOURCES.json',dict(sample,**change))
            assert R.terminal_q3_peak(attempt,assignment,profile)==0
        W.atomic(attempt/'Q3_EXECUTION_RESOURCES.json',sample)
        W.atomic(attempt/'PROCESS_RETURN.json',dict(receipt,returncode=1))
        assert R.terminal_q3_peak(attempt,assignment,profile)==0
        W.atomic(attempt/'PROCESS_RETURN.json',receipt)
        assert R.execution_average_cpu(R.terminal_q3_resources(attempt,assignment,profile))==1.5
        # Model the previous worker's summary, where INCONCLUSIVE was excluded.
        with patch.object(R,'successful_terminal_sample',return_value=False), patch.object(W,'TERMINAL_RESOURCE_VERSION',1):
            old = W.Worker(profile,'http://unused',metadata_fast=True)
            try:
                old._resource_offer()
                assert kind not in old._terminal_class_resources
            finally:
                old.close()
        if indexed:
            path=attempt.parent.parent/'MAILBOX_ACTIVE_V1.json'
            index=W.read(path);index['identity'].pop('resource_version')
            W.atomic(path,index)
        else:
            path=attempt.parent.parent/'TERMINAL_METADATA.jsonl'
            entries=[json.loads(line) for line in path.read_text().splitlines()]
            for entry in entries:
                entry['identity'][0]=W.digest(profile)
            path.write_text(''.join(json.dumps(entry)+'\n' for entry in entries))
        worker = W.Worker(profile,'http://unused',metadata_fast=True)
        try:
            worker._resource_offer()
            assert worker._terminal_class_resources[kind]['peak_rss_bytes']==sample['peak_rss_bytes']
            assert worker._terminal_class_resources[kind]['average_cpu_cores']==1.5
            assert worker._terminal_class_resources[kind]['terminal_success'] is True
            assert W.read(attempt/'OUTCOME.json')==outcome
        finally:
            worker.close()


def test_same_node_assignment_poll_waits_for_durable_controller_reply():
    import io
    from unittest.mock import patch

    worker = object.__new__(W.Worker)
    worker._http_slots = W.threading.BoundedSemaphore(16)
    worker._rpc_backoff = W.RPCRetryBackoff()
    worker.controller = 'http://127.0.0.1:8763'
    worker.host_id = 'local'
    worker.profile = {'local_result_manifest': True}
    with patch.object(W.urllib.request, 'urlopen', side_effect=lambda *a, **k: io.BytesIO(b'{}')) as call:
        assert worker._http('/v1/poll', {}) == {}
        assert call.call_args.kwargs['timeout'] == 120
        worker._http('/v1/prefetch', {})
        assert call.call_args.kwargs['timeout'] == 10
        worker._http('/v1/state', {})
        assert call.call_args.kwargs['timeout'] == 10
        worker._http('/v1/complete', {})
        assert call.call_args.kwargs['timeout'] == 60
        worker.profile['local_result_manifest'] = False
        worker._http('/v1/poll', {})
        assert call.call_args.kwargs['timeout'] == 10

def test_native_deferred_poll_preserves_readiness_and_accepts_an_existing_owner(tmp_path):
    from unittest.mock import Mock, patch

    worker = object.__new__(W.Worker)
    worker.work, worker.records, worker.profile = tmp_path, {}, {}
    worker.inline_readiness_retry = False
    actions = Mock()
    worker._capacity_feedback = actions.capacity_feedback
    worker._readiness_delivered = Mock()
    worker._prefetch_delivered_readiness = Mock()
    worker._receive_assignment = actions.receive_assignment
    worker._native_q3_dispatch_seconds = 6.
    worker._native_q3_completion_times = []
    worker.eligibility_challenges = [{'job_id': 'previous-hint'}]
    replay = {'job_id': 'existing', 'attempt_id': 'owner'}
    response = dict(assignments=[replay], eligibility_challenges=[], dispatch_deferred='QUEUE_LOCK_BUSY',
                    deferred_phase='claim')
    with patch.object(W, 'event') as log:
        worker._finish_assignment_poll(response, 2., dict(resource_report={'slots': 1},
                                                           accepting_new_jobs=True), (1., 1., 1.), True)
    worker._receive_assignment.assert_called_once_with(replay)
    assert [call[0] for call in actions.mock_calls] == ['receive_assignment', 'capacity_feedback']
    worker._readiness_delivered.assert_not_called()
    worker._prefetch_delivered_readiness.assert_not_called()
    assert worker.eligibility_challenges == [{'job_id': 'previous-hint'}]
    assert worker._native_q3_dispatch_seconds == 6.
    assert log.call_args.args[1] == 'NATIVE_POLL_DEFERRED'


def test_native_capacity_feedback_reuses_the_published_copy(tmp_path):
    from unittest.mock import patch

    worker = object.__new__(W.Worker)
    worker.work = tmp_path
    worker.profile = {'slot_policy': {'mode': 'auto'}}
    worker._resource_host = 'node:session'
    worker._native_assignment_poll = object()
    feedback = {'measurement_seconds': 1, 'live_headroom_ready': [{'job': 'compile'}]}
    with (patch.object(W, 'read', side_effect=AssertionError('reread persisted feedback')),
          patch.object(W, 'diagnostic_atomic', return_value=True) as publish):
        worker._capacity_feedback({'capacity_feedback': feedback})
        worker._capacity_feedback({'capacity_feedback': feedback})
        publish.assert_called_once_with(tmp_path/'CAPACITY_FEEDBACK.json', dict(feedback, resource_host='node:session'))
    assert worker._native_capacity_feedback == dict(feedback, resource_host='node:session')


def test_native_collect_only_retry_reaches_transfer_without_reexecuting(tmp_path, monkeypatch):
    import os
    from trottertracks.rpe_q3_recovery import retry_proof, local_collection_pending
    profile, assignment = fixture(str(tmp_path))
    worker = W.Worker(profile, 'http://127.0.0.1:1')
    try:
        worker._open_native_lanes()
        worker._acquire(assignment)
        attempt = worker.work/assignment['job_id']/assignment['attempt_id']
        worker.reported[attempt] = W.save_state(attempt, 'UNKNOWN', reason='collection failed')
        W.atomic(attempt/'PROCESS_RETURN.json', {'returncode':0, 'signal':None})
        result = {'request_id':assignment['job_id'],'route':'artificial','status':'INCONCLUSIVE'}
        W.atomic(attempt/'ARTIFICIAL_RESULT.json', result)
        marker = attempt/'WORKER_COLLECT_RETURN.json'
        W.atomic(marker, {'returncode':3, 'signal':None})
        (attempt/'WORKER_COLLECT.log').write_text('OSError: [Errno 28] No space left on device\n')
        (tmp_path/'distributed').mkdir()
        W.atomic(tmp_path/'distributed/LOCAL_WORKER.json', dict(profile, host_id='local'))
        old_row = dict(assignment, host_id='local', state='UNKNOWN')
        assert local_collection_pending(tmp_path, old_row)
        assert not local_collection_pending(tmp_path, dict(old_row, request_sha256='another'))
        controller = FakeController(assignment)
        monkeypatch.setattr(worker, '_post', controller)
        monkeypatch.setattr(W, 'supervisor_session_ended', lambda _: True)
        monkeypatch.setattr(worker, '_poll_assignments', lambda _: 0)
        modes = []
        def collect(profile, directory, mode, output):
            assert mode == 'collect' and not marker.exists()
            modes.append(mode)
            W.atomic(output/'OUTCOME.json', result)
            W.atomic(marker, {'returncode':0, 'signal':None})
            return 0
        monkeypatch.setattr(W, '_run_adapter', collect)
        worker.tick(acquire=False)
        worker._native_receipts[attempt].result(timeout=5)
        detail = W.read(attempt/'WORKER_STATE.json')['detail']
        assert detail['collection_retry_pending'] and worker.pending()
        assert retry_proof(dict(assignment, host_id='local', state='UNKNOWN', detail=detail), attempt) is None
        os.utime(marker,(time.time()-90,)*2)
        worker._unknown_recheck_after.clear()
        worker.tick(acquire=False)
        worker._native_receipts[attempt].result(timeout=5)
        assert modes == ['collect'] and controller.complete_calls == 1
        assert W.read(attempt/'WORKER_STATE.json')['state'] == 'TRANSFERRED'
        assert len(list((attempt/'collection-history').glob('*/WORKER_COLLECT_RETURN.json'))) == 1
    finally:
        worker.close()


def test_native_rpc_burst_shares_connections_across_lanes(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from trottertracks.rpe_q3_coordinator import serve

    lock = W.threading.Lock()
    active = peak = 0
    def reply(endpoint, request):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak,active)
        try:
            W.time.sleep(.01)
            return dict(index=request['index'])
        finally:
            with lock:
                active -= 1
    server, thread = serve(SimpleNamespace(rpc=reply), '127.0.0.1', 0)
    profile, _ = fixture(tmp_path)
    profile['host_id'] = 'local'
    monkeypatch.setenv('RPE_PBS_LOCAL_HORIZON','{}')
    try:
        worker = W.Worker(profile,'http://127.0.0.1:'+str(server.server_port))
        try:
            def send(index):
                return worker._post(('/v1/state','/v1/poll','/v1/complete')[index%3],dict(index=index))
            with ThreadPoolExecutor(48) as pool:
                assert [msg['index'] for msg in pool.map(send,range(96))] == list(range(96))
            assert server.request_queue_size >= 96 and 1 < peak <= 16
        finally:
            worker.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_independent_prefix_budget_caps_only_resolved_execution(tmp_path):
    profile,assignment=fixture(str(tmp_path))
    profile['prefix_cache_directory']=str(tmp_path/'prefix')
    profile['storage_limit']={'limit_bytes':50*2**30,'roots':[str(tmp_path)],
                              'sample_path':str(tmp_path/'storage.json')}
    profile['prefix_cache_budget_bytes']=4*2**30
    assignment['request']['execution_profile']={'prefix_cache_max_bytes':40*2**30}
    assignment['request_sha256']=W.digest(assignment['request'])
    assert W.validate_assignment(profile,assignment)['execution_profile']['prefix_cache_max_bytes']==4*2**30
    assert assignment['request']['execution_profile']['prefix_cache_max_bytes']==40*2**30
    del profile['prefix_cache_budget_bytes']
    assert W.validate_assignment(profile,assignment)['execution_profile']['prefix_cache_max_bytes']==40*2**30


def test_independent_mailbox_move_keeps_owner_index_but_discards_foreign_aggregate(tmp_path,monkeypatch):
    from concurrent.futures import Future

    profile,assignment=fixture(str(tmp_path))
    profile['host_id']=assignment['host_id']='local'
    profile['mailbox_indexed_spool']=True
    monkeypatch.setenv('RPE_PBS_INDEPENDENT_PREPARATION','1')
    monkeypatch.setattr(W.Resources,'physical_resource_host',lambda clock=None:'node-a')
    first=W.Worker(profile,'http://unused',metadata_fast=True)
    try:
        first._acquire(assignment)
        active=set(first._indexed_active)
        first._terminal_prefixes.add('fixture-prefix')
        first._terminal_class_resources={'fixture':dict(state='TRANSFERRED',resource_class='fixture',
            terminal_success=True,peak_rss_bytes=10**8,dp_workers=1)}
        first._save_indexed_spool()
    finally:first.close()
    monkeypatch.setattr(W.Resources,'physical_resource_host',lambda clock=None:'node-b')
    original=Path.glob
    def no_scan(path,pattern):
        if pattern=='*/*/ASSIGNMENT.json':raise AssertionError('node move scanned all terminal owners')
        return original(path,pattern)
    monkeypatch.setattr(Path,'glob',no_scan)
    second=W.Worker(profile,'http://unused',metadata_fast=True)
    try:
        assert second._indexed_active==active
        assert 'fixture-prefix' in second._terminal_prefixes
        assert second._terminal_class_resources=={}
        job=dict(terminal_success=True,resource_class='fixture',peak_rss_bytes=10**8,
                 dp_workers=1,measurement_host='node-a')
        second._cache_terminal_summary(second.work/'finished'/'attempt',job,None,None)
        assert not second._terminal_class_resources
        second._cache_terminal_summary(second.work/'local-done'/'attempt',
            dict(job,measurement_host='node-b'),None,None)
        assert second._terminal_class_resources['fixture']['peak_rss_bytes']==10**8
        # The class summary counts successful local attempts (reservation margin).
        second._cache_terminal_summary(second.work/'local-done'/'second',
            dict(job,measurement_host='node-b'),None,None)
        assert second._terminal_class_resources['fixture']['terminal_samples']==2
        compile_class = 'preparation:compile:HCHAIN_SCOPED:source:2:::family:shape:2:8:9:2:7'
        compile_job = dict(job, resource_class=compile_class, max_wall_seconds=12)
        for attempt, sample in (
            ('missing', dict(compile_job, measurement_host='node-b')),
            ('foreign', dict(compile_job, average_cpu_cores=1.9)),
            ('measured', dict(compile_job, measurement_host='node-b', average_cpu_cores=1.31)),
            ('measured-again', dict(compile_job, measurement_host='node-b', average_cpu_cores=1.5)),
        ):
            second._cache_terminal_summary(second.work/'compile'/attempt, sample, None, None)
        summary = second._terminal_class_resources[compile_class]
        assert summary['measured_compile_samples'] == 3
        assert summary['measured_compile_cpu_samples'] == 2
        assert summary['measured_compile_cpu_total'] == 2.81
        assert summary['average_cpu_cores'] == 1.5
        # The foreground can see a replayed completion before the background
        # restore of the same transferred attempt returns.
        attempt = second.work/'compile'/'measured-again'
        second._terminal_rebuild_future = Future()
        second._terminal_rebuild_future.set_result([(attempt, {}, second._terminal_identity(attempt),
                                                     (second._terminal_resources[attempt], None))])
        second._rebuild_terminal_metadata(None)
        assert summary['measured_compile_cpu_samples'] == 2
        assert summary['measured_compile_cpu_total'] == 2.81
        # A completed observation measured here names this node's type.
        monkeypatch.setattr(W.Resources,'current_node_type',lambda:{'cpu_model':'fixture'})
        observation={}
        second._bind_observation_host(observation,'node-b')
        assert observation=={'physical_host':'node-b','resource_node_type':{'cpu_model':'fixture'}}
        observation={}
        second._bind_observation_host(observation,'node-a')
        assert observation=={'physical_host':'node-a'}
    finally:second.close()


def test_independent_peer_resource_reader_is_same_run_terminal_and_read_only(tmp_path, monkeypatch):
    own=tmp_path/'independent-search/parts/own'; peer=own.parent/'peer'
    kind='preparation:compile:HCHAIN_SCOPED:fixed:1:::HCHAIN_PRICE_LOAD_V1:shape:False:9:10:2:9'
    profile=dict(interpreter='/fixed/python',preparation_profiles=[dict(stage='compile',
        provider='HCHAIN_SCOPED',source_commit='fixed',profile=dict(task_cpu_count=1))])
    for part in (own,peer):
        (part/'worker').mkdir(parents=True)
        W.atomic(part/'ROUND.json',dict(hchain={'fixed':True},executor={'distributed':{'local_worker':
            dict(profile,work_dir=str(part/'worker'))}}))
    path=peer/'worker/SLOT_STATE.json'
    node=dict(cpu_count=96,affinity_cpu_count=96,mem_total_bytes=377*10**9,cpu_model='Fixture CPU')
    monkeypatch.setattr(W.Resources,'current_node_type',lambda:dict(node))
    state=dict(resource_host='node-b',task_resource_peak_scope='SUCCESSFUL_TERMINAL_ONLY',resource_node_type=node,
               task_resource_peaks={kind:dict(peak_rss_bytes=100,dp_workers=1,observed_cpu_cores=.5)})
    W.atomic(path,state)
    worker=W.Worker.__new__(W.Worker);worker.work=own/'worker';worker._resource_host='node-a'
    monkeypatch.setenv('RPE_PBS_PEER_RESOURCE_PARTS',json.dumps(['peer','own']))
    original=path.read_bytes()
    assert worker._peer_resource_samples()=={kind:dict(peak_rss_bytes=100,dp_workers=1)}
    assert path.read_bytes()==original
    # Another hardware type (or an unrecorded one) is never a peer bound.
    for bad in (dict(state,resource_host='node-a'),dict(state,task_resource_peak_scope='RUNNING_OR_UNKNOWN'),
                dict(state,resource_host=None,decision_clock={'clock_id':'node-b:boot'}),
                dict(state,decision_clock={'clock_id':'node-c:boot'}),
                dict(state,resource_node_type=dict(node,cpu_model='Other CPU')),
                {k:v for k,v in state.items() if k!='resource_node_type'}):
        W.atomic(path,bad);worker._peer_resource_cache=None
        assert worker._peer_resource_samples()=={}
    W.atomic(path,state);worker._peer_resource_cache=None
    # A concurrent peer version switch must not pair the new runtime with
    # the old slot evidence during the read.
    peer_round=peer/'ROUND.json'
    original_round=peer_round.read_bytes()
    actual_read=W.read
    def changing_round(p):
        result=actual_read(p)
        if p==path:
            peer_round.write_bytes(original_round+b' ')
        return result
    with patch.object(W,'read',side_effect=changing_round):
        assert worker._peer_resource_samples()=={}
    worker._peer_resource_cache=None
    monkeypatch.setenv('RPE_PBS_PEER_RESOURCE_PARTS',json.dumps(['../peer']))
    assert worker._peer_resource_samples()=={}


@pytest.mark.parametrize('legacy_preparation', [False, True])
def test_release_worker_joins_inflight_receipt_and_hands_off_only_remaining(tmp_path, monkeypatch, legacy_preparation):
    from trottertracks import rpe_pbs_pending_q3 as H
    from types import SimpleNamespace
    import threading

    part=tmp_path/'run/independent-search/parts/fixture'
    spool=part/'worker'
    scope=dict(allocation='/fixed/allocation',token='old',pbs_job_id='job',clock_id='clock',
               source='a'*40,successor='b'*40)
    if legacy_preparation:
        scope['preparations'] = True
    monkeypatch.setattr(W,'supervisor_session_ended',lambda _:True)
    records={}
    for jid in ('inflight','remaining'):
        path=spool/jid/'attempt'
        path.mkdir(parents=True)
        request=dict(request_id=jid,route={'kind':'artificial'})
        if legacy_preparation:
            request.update(route=dict(kind='preparation'),preparation=dict(stage='audit',source={'commit':'mock'}))
        assignment=dict(job_id=jid,attempt_id='attempt',request_sha256=W.digest(request),request=request)
        W.atomic(path/'ASSIGNMENT.json',assignment)
        W.atomic(path/'WORKER_PROFILE.json',dict(host_id='local'))
        W.atomic(path/'PBS_ATTEMPT_OWNER.json',dict(
            {k:assignment[k] for k in ('job_id','attempt_id','request_sha256')},
            allocation_dir=scope['allocation'],token=scope['token'],
            pbs_job_id=scope['pbs_job_id'],clock_id=scope['clock_id']))
        W.atomic(path/'WORKER_STATE.json',dict(state='COMPLETED_PENDING_TRANSFER',detail={}))
        W.atomic(path/'PROCESS_RETURN.json',dict(returncode=0,signal=None))
        if legacy_preparation:
            W.atomic(path/'OUTCOME.json',dict(status='PREPARATION_COMPLETE',request_id=jid,stage='audit',
                     source_manifest={'commit':'mock'},request_sha256=W.digest(request),artifacts={}))
            W.atomic(path/'PREPARATION_RECEIPT.json',dict(returncode=0,source={'commit':'mock'}))
            W.atomic(path/'ARTIFACT_MANIFEST.json',{})
        else:
            W.atomic(path/'OUTCOME.json',dict(status='INCONCLUSIVE',request_id=jid,route='artificial'))
            assert not H.completed_local(path,assignment,preparations=True)
            W.atomic(path/'WORKER_PROFILE.json',dict(host_id='local',local_result_manifest=True))
        records[path]=assignment
    monkeypatch.setattr(H,'scope',lambda _:scope)
    monkeypatch.setattr(W.PBSAttempt,'independent_worker_part',lambda _:part)
    monkeypatch.setattr(W.PBSAttempt,'controller_rollover_part',lambda:None)
    monkeypatch.setattr(W.PBSAttempt,'local_controller_rollover_run',lambda:None)
    monkeypatch.setenv('PBS_JOBID','job')
    monkeypatch.setattr(W,'event',lambda *a,**k:None)
    calls=[]
    class FixtureWorker(W.Worker):
        def tick(self, acquire=True):
            assert not calls
            calls.append(('tick',acquire))
        def _reap_supervisors(self):
            pass
    worker=FixtureWorker.__new__(FixtureWorker)
    worker.records=records
    worker._terminal_resources={}
    worker.work=spool
    worker.host_id='local'
    worker.profile=dict(host_id='local',local_result_manifest=True)
    if legacy_preparation:
        del worker.profile['local_result_manifest']
    worker.stop=threading.Event()
    worker.poll_seconds=0.001
    worker.lock=SimpleNamespace(close=lambda:calls.append(('lock_closed',)))
    class Inflight:
        def shutdown(self, *, wait, cancel_futures):
            assert wait and cancel_futures
            calls.append(('joined',))
            # The already-started receipt reaches its normal atomic ACK.
            W.save_state(spool/'inflight/attempt','TRANSFERRED')
    worker._native_collection=Inflight()
    assert worker.pending() and not worker.pending(handoff=scope)
    worker.run(drain=True)
    assert calls==[('tick',False),('joined',),('lock_closed',)]
    assert not (spool/'inflight/attempt'/H.MARKER).exists()
    assert (spool/'remaining/attempt'/H.MARKER).is_file()
    assert W.read(spool/'remaining/attempt/WORKER_STATE.json')['state']=='COMPLETED_PENDING_TRANSFER'


def test_handoff_publication_failure_keeps_other_receipts(tmp_path,monkeypatch):
    from trottertracks import rpe_pbs_pending_q3 as H
    from types import SimpleNamespace
    worker = W.Worker.__new__(W.Worker)
    worker.records = {tmp_path/'bad':dict(job_id='bad',attempt_id='a'),
                      tmp_path/'good':dict(job_id='good',attempt_id='b')}
    worker._terminal_resources = {}
    worker._prepared_q3_handoff = {'fixture':True}
    worker.profile = {'host_id':'local'}
    worker.lock = SimpleNamespace(close=lambda:None)
    worker._reap_supervisors = lambda:None
    monkeypatch.setattr(W,'read',lambda _:dict(state='COMPLETED_PENDING_TRANSFER'))
    calls, published = [], []
    def publish(attempt,assignment,release):
        if assignment['job_id']=='bad':
            raise ValueError('damaged receipt')
        published.append(assignment['job_id'])
    monkeypatch.setattr(H,'publish',publish)
    monkeypatch.setattr(W,'event',lambda p,event,**kw:calls.append((event,kw['job_id'])))
    worker.close()
    assert published==['good']
    assert calls==[('Q3_PENDING_TRANSFER_HANDOFF_FAILED','bad'),('Q3_PENDING_TRANSFER_HANDOFF','good')]


@pytest.mark.parametrize('case', ['keeper', 'scheduler', 'active', 'pid', 'token', 'local'])
def test_shutdown_scans_only_local_unknown_owners(tmp_path, monkeypatch, case):
    from types import SimpleNamespace
    control = W.PBSAttempt
    old = tmp_path/'old'
    old.mkdir()
    path = tmp_path/'attempt'
    path.mkdir()
    row = dict(job_id='job', attempt_id='attempt', method='PR_DF', request_sha256='fixed')
    owner = dict(row, allocation_dir=str(old), token='wrong' if case == 'token' else old.name,
                 pbs_job_id='123.test', supervisor_pid=42,
                 clock_id=W.stamp()['clock_id'] if case == 'local' else 'other:boot')
    W.atomic(path/control.OWNER, owner)
    W.atomic(path/'SUPERVISOR_STARTED.json', dict(pid=43 if case == 'pid' else 42))
    W.atomic(old/'ALLOCATION.json', dict(job_id='123.test'))
    W.atomic(old/'SESSION_START.json', dict(job_id='123.test', epoch=1))
    if case == 'scheduler':
        W.atomic(old/'ALLOCATION_END.json', dict(job_id='123.test', token='old', job_state='F'))
    elif case != 'active':
        W.atomic(old/'SESSION_END.json', dict(reason='WORKER_EXIT', returncode=0, epoch=2))
    state = dict(state='UNKNOWN', detail=dict(resource_released=case != 'active'))
    W.atomic(path/'WORKER_STATE.json', state)
    profile = dict(pbs=dict(allocation_dir=str(tmp_path/'new')), host_id='local', work_dir=str(tmp_path))
    worker = SimpleNamespace(profile=profile, records={path:row}, _terminal_resources={})
    scans = []
    monkeypatch.setattr(control, 'process_tags_remain', lambda tags: scans.append(list(tags)) or True)
    monkeypatch.setattr(W, 'process_alive', lambda *_: False if case == 'local' else pytest.fail('foreign pid'))
    assert W.Worker.pending(worker) is (case == 'local')
    if case == 'local':
        assert len(scans) == 1
        return
    assert not control.detached_children_remain([owner]) and not scans
    cache = {}
    assert W.capacity_owner(path, row, state['detail'], cache)[0]
    with patch.object(control, 'read', side_effect=AssertionError('re-read owner')):
        assert W.capacity_owner(path, row, state['detail'], cache)[0]
    assert W.q3_resource_state(path, 'UNKNOWN', row) == 'EXITED'
    assert not W.Worker.pending(worker)
    assert W.read(path/'WORKER_STATE.json') == state
    log = W.read(tmp_path/'WORKER_EVENTS.jsonl')
    assert log['attempt_id'] == 'attempt' and log['confirmed'] == (case in ('keeper','scheduler'))
