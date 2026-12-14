"""Synthetic worker exit, probe ownership and subreaper tests."""
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
from trottertracks import rpe_q3_worker as W, rpe_process_tags as tags
from test_rpe_q3_worker import fixture
import run_rpe_pbs_storage_worker as launcher


@pytest.mark.parametrize('outside', [False, True])
def test_stop_after_transfer_expiry_and_restart(tmp_path, monkeypatch, outside):
    profile, assignment = fixture(tmp_path)
    profile.update(host_id='local', local_result_manifest=True)
    assignment['request']['preparation'] = dict(stage='compile')
    assignment['request_sha256'] = W.digest(assignment['request'])
    attempt = Path(profile['work_dir'])/assignment['job_id']/assignment['attempt_id']
    attempt.mkdir(parents=True)
    W.save_state(attempt, 'COMPLETED_PENDING_TRANSFER')
    owner = {k:assignment[k] for k in W.PBSAttempt.IDENTITY}
    W.atomic(attempt/W.TRANSFER_RETRY, dict(owner, **W.stamp(), local_deadline=time.monotonic()-1))
    events = []
    monkeypatch.setattr(W, 'event', lambda p, name, **details: events.append((name, details)))
    for _ in range(2):
        worker = W.Worker(profile, 'http://127.0.0.1:1')
        worker.records[attempt] = assignment
        worker.reported[attempt] = W.read(attempt/'WORKER_STATE.json')
        if outside:
            worker.outside_current_run = {attempt:time.monotonic()+30}
        worker._open_native_lanes = lambda: None
        worker._reconcile = lambda *a: W.read(attempt/'WORKER_STATE.json')
        worker._post = lambda *a: pytest.fail('expired delivery was retried')
        assert worker.pending()
        def poll(acquire):
            assert acquire, 'stop should not enter another tick'
            now = time.monotonic()
            worker._finish_assignment_poll(dict(stop=True), now,
                dict(resource_report=dict(slots=0), accepting_new_jobs=False), (now, now, now), False)
        worker._poll_assignments = poll
        worker.run()
        assert worker.stop.is_set() and not worker.pending()
        assert worker.pending(handoff=True)
    assert [e['disposition'] for n,e in events if n=='TRANSFER_RETRY_EXPIRED']==['SAME_RUN_SUCCESSOR']*2
    W.save_state(attempt, 'RUNNING')
    assert worker.pending()


@pytest.mark.parametrize('since,code', [(0,2),(10,2),(11,1)])
def test_scan_skips_d_and_preserves_ambiguous_owner(tmp_path, since, code):
    pid = tmp_path/'12345678'
    pid.mkdir()
    (pid/'stat').write_text('12345678 (has ) spaces) D ' + '0 '*18 + '10')
    (pid/'environ').write_bytes(b'TEST=found')
    program = tags._SCAN.replace("Path('/proc')", "Path("+repr(str(tmp_path))+")")
    result = subprocess.run([sys.executable, '-B', '-c', program, '--since='+str(since), 'TEST=found'],timeout=2)
    assert result.returncode == code


@pytest.mark.parametrize('tagged', [False, True])
def test_drain_and_unknown_recheck_only_transient_d_tasks(tmp_path, monkeypatch, tagged):
    from types import SimpleNamespace

    control = W.PBSAttempt
    monkeypatch.setenv('PBS_JOBID', 'synthetic')
    monkeypatch.setattr(W, 'process_alive', lambda *a: False)
    row = dict(method='PR_DF', job_id='job', attempt_id='attempt', request_sha256='sha')
    owner = dict(row, token='token', supervisor_pid=123, pbs_job_id='synthetic',
                 clock_id=control.stamp()['clock_id'], allocation_dir=str(tmp_path))
    W.atomic(tmp_path/control.OWNER, owner)
    W.atomic(tmp_path/'SUPERVISOR_STARTED.json', dict(pid=123))
    W.save_state(tmp_path, 'UNKNOWN', resource_released=True)
    worker = SimpleNamespace(records={tmp_path:row}, _terminal_resources={})
    profile = dict(pbs=dict(allocation_dir=str(tmp_path)))
    # Replay the measured medians and p99s (ms) on a virtual clock in
    # the helper. The final task may carry the tag after leaving D.
    setup = """
durations = [10, 10, 22, 573, 211, 1545]
now = 0.
def advance(seconds):
    global now
    now += seconds
time.monotonic = lambda: now
time.sleep = advance
seen = set()
class Task:
    def __init__(self, i):
        self.i = i
        self.name = str(10000000+i)
    def stat(self):
        assert self.i not in seen
        seen.add(self.i)
        return os.stat('.')
    def __truediv__(self, key):
        self.key = key
        return self
    def read_bytes(self):
        if self.i == len(durations):
            assert self.key == 'stat'
            return b'1 (rpe-tag-probe) D 2'
        blocked = now*1000 < durations[self.i]
        if self.key == 'stat':
            return b'1 (python) ' + (b'D' if blocked else b'R') + b' 2'
        assert self.key == 'environ' and not blocked
        return next(iter(targets)) if TAGGED and self.i == len(durations)-1 else b''
tasks = [Task(i) for i in range(len(durations)+1)]
""".replace('TAGGED', str(tagged))
    program = tags._SCAN.replace('started =', setup+'started =').replace(
        "pathlib.Path('/proc').glob('[0-9]*')", 'tasks')
    monkeypatch.setattr(tags, '_SCAN', program)
    monkeypatch.setattr(tags, '_scan', None)
    monkeypatch.setattr(tags, '_exit_probe', None)
    assert W.Worker.pending(worker) is tagged
    proof = control.exit_evidence(tmp_path, row, profile, lambda *_: True)
    assert (proof is None) is tagged


def test_only_marked_blocked_direct_probe_can_leave_drain(monkeypatch, tmp_path):
    probe = tmp_path/'20'
    (probe/'fd').mkdir(parents=True)
    (probe/'comm').write_text(tags._PROBE_NAME)
    (probe/'stat').write_text('20 (probe) D '+str(os.getpid()))
    monkeypatch.setattr(tags, 'Path', lambda path: tmp_path)
    monkeypatch.setattr(tags.os, 'kill', lambda *_: pytest.fail('signalled a child'))
    assert not tags.blocked_probe(20)  # name alone is insufficient
    (probe/'fd/3').symlink_to('/memfd:'+tags._PROBE_FD+' (deleted)')
    assert tags.blocked_probe(20)  # no cmdline or environ to read
    (probe/'stat').write_text('20 (probe) D 0')
    assert not tags.blocked_probe(20)
    (probe/'stat').write_text('20 (probe) R '+str(os.getpid()))
    assert not tags.blocked_probe(20)


def test_drain_reaps_probe_and_keeps_waiting_for_scientific_child(monkeypatch):
    status = iter([(0,0),(21,0),(0,0),(22,0),(0,0)])
    def reap(*args):
        return next(status)
    checks = []
    monkeypatch.setattr(launcher.os, 'waitpid', reap)
    monkeypatch.setattr(launcher.os, 'kill', lambda *_: pytest.fail('signalled a child'))
    monkeypatch.setattr(launcher, 'only_blocked_probes', lambda: checks.append(True) or len(checks)==3)
    monkeypatch.setattr(launcher.time, 'sleep', lambda _: None)
    launcher.drain_worker_children()
    assert len(checks)==3


def test_blocked_pid_is_neither_a_positive_match_nor_an_exit(monkeypatch,tmp_path):
    pid = tmp_path/'123'
    pid.mkdir()
    (pid/'stat').write_text('123 (python) D 5')
    monkeypatch.setattr(W, 'Path', lambda p: tmp_path)
    monkeypatch.setattr(W.os, 'kill', lambda pid,sig: None)
    assert W.process_alive(123, 'job') is None
    monkeypatch.setattr(W, 'launch_pids', lambda *a, **k: [123])
    assert W.resource_state(tmp_path, 'UNKNOWN') == 'UNKNOWN'
