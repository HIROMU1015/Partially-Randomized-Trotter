"""Synthetic timing and conservative memory-pressure calibration."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]

from trottertracks import rpe_pbs_attempt_control as control
from trottertracks.rpe_q3_timing import stamp
from trottertracks.rpe_q3_worker import atomic
from inspect_rpe_pbs_memory_release import load_sample, readiness


def sample(at, *, group, host, clock_id='node:boot', cgroup='/pbs/attempts'):
    return dict(clock=dict(clock_id=clock_id, monotonic=at),
                remaining_group_memory_bytes=group, machine_mem_available_bytes=host,
                allowed_memory_bytes=350*1024**3, allocation_bounds_complete=True,
                memory_bounds=[dict(kind='CGROUP_V2_MEMORY_MAX', path=cgroup, value=350*1024**3)])


def test_observation_requires_same_allocation_drained_owner_and_actual_headroom():
    owner = dict(clock_id='node:boot', pbs_job_id='pbs.1')
    before = sample(12, group=30, host=25)
    after = sample(16, group=60, host=52)
    request = dict(owner=owner, clock=dict(clock_id='node:boot', monotonic=10), reason='RELEASE_UPDATE')
    result = control.memory_release_observation(owner, before, after, request, drained=True)
    assert result['status'] == 'HEADROOM_RECOVERED'
    assert result['effective_headroom_gain_bytes'] == 27
    assert result['request_to_detected_seconds'] == 2
    assert result['request_to_observed_seconds'] == 6
    for changed in (sample(16, group=31, host=24), sample(16, group=30, host=85),
                    dict(after, allocation_bounds_complete=False),
                    sample(16, group=60, host=52, clock_id='peer:boot'),
                    sample(16, group=60, host=52, cgroup='/pbs/other')):
        assert control.memory_release_observation(owner, before, changed, request,
                                                  drained=True)['status'] == 'UNCONFIRMED'
    assert control.memory_release_observation(owner, before, after, request,
                                              drained=False)['status'] == 'UNCONFIRMED'
    foreign = dict(request, clock=dict(clock_id='peer:boot', monotonic=10))
    assert 'request_to_observed_seconds' not in control.memory_release_observation(
        owner, before, after, foreign, drained=True)


def test_same_clock_stop_calibrates_only_from_independent_confirmed_episodes():
    def row(start, end, clock='node:boot', status='HEADROOM_RECOVERED', scope='CGROUP_AND_HOST'):
        return dict(status=status, owner_clock_id=clock, allocation_memory_bytes=350*1024**3,
                    requested_monotonic=start, observed_monotonic=end, memory_scope=scope)

    overlap = [row(i, i+6) for i in range(8)]
    summary, = readiness(overlap, 2)
    assert summary['independent_episodes'] == 1
    assert summary['status'] == 'INSUFFICIENT_EVIDENCE'
    observed = [row(i*20, i*20+15) for i in range(5)]
    summary, = readiness(observed[:4] + [row(100, 101, status='UNCONFIRMED')], 2)
    assert summary['unconfirmed'] == 1
    assert summary['status'] == 'INSUFFICIENT_EVIDENCE'
    summaries = readiness(observed+[row(1, 2, clock='peer:boot')], 2, growth=4, jump=10)
    ready = next(r for r in summaries if r['clock_id']=='node:boot')
    assert ready['status'] == 'PROVISIONAL_THRESHOLD'
    assert ready['response_window_seconds'] == 17
    assert ready['required_growth_headroom_bytes'] == 78
    assert summaries[1]['status'] == 'INSUFFICIENT_EVIDENCE'
    incomplete, = readiness(observed, 2, complete=False)
    assert incomplete['status'] == 'INSUFFICIENT_EVIDENCE'
    split = readiness(observed[:4] + [row(100, 101, scope='PBS_DECLARED_LIMIT_AND_HOST')], 2)
    assert all(r['status'] == 'INSUFFICIENT_EVIDENCE' for r in split)
    unavailable = readiness(observed + [row(100, 101, status='UNCONFIRMED', scope=None)], 2)
    assert all(r['status'] == 'INSUFFICIENT_EVIDENCE' for r in unavailable)
    quick, = readiness([row(i*20, i*20+1) for i in range(5)], 2)
    assert quick['response_window_seconds'] == control.STOP_GRACE_SECONDS+3


def test_pbs_declared_limit_supports_nodes_without_cgroup_memory_ceiling():
    owner = dict(clock_id='node:boot', pbs_job_id='pbs.1')
    limit = [dict(kind='DECLARED_RESEARCH_MEMORY_BOUND', value=350*1024**3)]
    before = dict(sample(12, group=None, host=25), memory_bounds=limit)
    after = dict(sample(16, group=None, host=52), memory_bounds=limit)
    report = control.memory_release_observation(owner, before, after, {}, drained=True)
    assert report['status'] == 'HEADROOM_RECOVERED'
    assert report['memory_scope'] == 'PBS_DECLARED_LIMIT_AND_HOST'
    assert report['effective_headroom_gain_bytes'] == 27
    assert control.memory_release_observation(owner, before, dict(after, memory_bounds=[]), {},
                                              drained=True)['status'] == 'UNCONFIRMED'


@pytest.mark.skipif(os.name != 'posix', reason='requires private process group')
def test_owned_adapter_stop_observation_preserves_result_and_request(tmp_path, monkeypatch):
    attempt = tmp_path/'job'/'try1'
    attempt.mkdir(parents=True)
    owner = dict(job_id='job', attempt_id='try1', request_sha256='a'*64,
                 supervisor_pid=os.getsid(0), pbs_job_id='pbs.1', token='token',
                 clock_id=stamp()['clock_id'])
    atomic(attempt/control.OWNER, owner)
    atomic(attempt/control.REQUEST, owner)
    atomic(attempt/control.STOP_TIMING, dict(owner=owner, clock=stamp(), reason='RELEASE_UPDATE'))
    readings = iter([dict(sample(0, group=10, host=20), clock=stamp()),
                     dict(sample(0, group=30, host=40), clock=stamp())])
    monkeypatch.setattr(control, 'detached_child_remains', lambda owner: False)
    from trottertracks.rpe_q3_timing import append

    capture, publish = control.observe_memory_release(attempt, owner, readings.__next__, append)
    process = subprocess.Popen([sys.executable,'-B','-c','import time; time.sleep(60)'], process_group=0)
    try:
        assert control.wait_adapter(process, attempt, owner, atomic, observe_stop=capture) == (-signal.SIGTERM, True)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    assert not (attempt/'TRANSPORT_TIMING.jsonl').exists()
    publish()
    assert json.loads((attempt/control.REQUEST).read_bytes()) == owner
    result = load_sample(attempt)
    assert result['effective_headroom_gain_bytes'] == 20
    assert result['status'] == 'HEADROOM_RECOVERED'


def test_release_request_records_the_local_clock_without_extending_stop_authority(tmp_path, monkeypatch):
    from trottertracks.rpe_pbs_release_interruption import publish_request, RELEASE_RETRY

    owner = dict(clock_id=stamp()['clock_id'], pbs_job_id='pbs.1')
    update = dict(worker_source='b'*40)
    monkeypatch.setenv('PBS_JOBID', 'pbs.1')
    assert publish_request(tmp_path, owner, update)
    assert json.loads((tmp_path/control.REQUEST).read_bytes()) == owner
    assert json.loads((tmp_path/RELEASE_RETRY).read_bytes()) == dict(owner=owner, release_update=update)
    evidence = (tmp_path/control.STOP_TIMING).read_bytes()
    assert json.loads(evidence)['clock']['clock_id'] == owner['clock_id']
    assert publish_request(tmp_path, owner, update)
    assert (tmp_path/control.STOP_TIMING).read_bytes() == evidence
    foreign = tmp_path/'peer'
    foreign.mkdir()
    assert publish_request(foreign, dict(owner, clock_id='peer:boot'), update)
    assert not (foreign/control.STOP_TIMING).exists()


def test_uninterruptible_process_tag_probe_never_spawns_a_second_probe(monkeypatch):
    from types import SimpleNamespace
    from trottertracks import rpe_process_tags as tags

    now = [100.]
    launched = []

    class Probe:
        status = None
        signals = 0

        def poll(self):
            return self.status

        def kill(self):
            # A process in D state remains unreaped even after SIGKILL.
            self.signals += 1

        def wait(self, timeout):
            raise subprocess.TimeoutExpired('proc-tag-inspection', timeout)

    def start(*args, **options):
        launched.append(Probe())
        return launched[-1]

    monkeypatch.setattr(tags, '_scan', None)
    monkeypatch.setattr(tags, '_observed', {})
    monkeypatch.setattr(tags, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(tags, 'subprocess', SimpleNamespace(Popen=start, DEVNULL=subprocess.DEVNULL,
                                                          TimeoutExpired=subprocess.TimeoutExpired))

    assert tags.remains('TEST_OWNER=one', wait=False)
    now[0] += tags.SCAN_TIMEOUT
    assert tags.remains('TEST_OWNER=two', wait=False)
    assert tags.remains('TEST_OWNER=one')
    assert len(launched) == 1 and launched[0].signals == 1
    launched[0].status = -9
    assert tags.remains('TEST_OWNER=two')
    assert len(launched) == 2 and launched[1].signals == 1


def test_asynchronous_tag_probe_releases_capacity_only_on_completed_absence(monkeypatch):
    from types import SimpleNamespace
    from trottertracks import rpe_process_tags as tags

    now = [100.]
    probe = SimpleNamespace(status=None)
    probe.poll = lambda: probe.status
    monkeypatch.setattr(tags, '_scan', None)
    monkeypatch.setattr(tags, '_observed', {})
    monkeypatch.setattr(tags, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(tags, 'subprocess', SimpleNamespace(Popen=lambda *_a, **_k: probe,
                                                          DEVNULL=subprocess.DEVNULL))
    assert tags.remains('TEST_OWNER=one', wait=False)
    probe.status = 1
    assert not tags.remains('TEST_OWNER=one', wait=False)
    assert not tags.remains('TEST_OWNER=one', wait=False)
    assert tags.remains('TEST_OWNER=other', wait=False)
    probe.status = 2
    assert tags.remains('TEST_OWNER=other', wait=False)
