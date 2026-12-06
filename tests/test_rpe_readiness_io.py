"""Artificial metadata workload only; no scientific Q3 or PBS execution."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from unittest.mock import patch

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]

from trottertracks.rpe_readiness_io import ReadinessIOLane, ReadinessObservationCache
from trottertracks import rpe_live_q3_readiness as live
import run_rpe_pbs_storage_worker as storage


def test_readiness_lane_grows_only_on_successful_saturation_and_backoff_once_per_wave():
    lane=ReadinessIOLane(3)
    good=dict(status='PASS',readiness_seconds=1.)
    for _ in range(6):assert lane.observe(good,inflight=1,maximum=96) is None
    for _ in range(2):assert lane.observe(good,inflight=3,maximum=96) is None
    assert lane.observe(good,inflight=3,maximum=96)==(3,4)
    for _ in range(4):lane.observe(good,inflight=4,maximum=96)
    assert lane.window==5
    timeout=dict(status='HOLD',reason='Command timed out after 90 seconds',readiness_seconds=90.)
    assert lane.observe(timeout,inflight=5,maximum=96)==(5,3)
    for i in range(4,0,-1):
        assert lane.observe(timeout,inflight=i,maximum=96) is None
    assert lane.window==3
    for _ in range(3):lane.observe(good,inflight=3,maximum=96)
    assert lane.window==4


def test_readiness_slow_saturation_reacts_before_timeout():
    lane=ReadinessIOLane(8)
    lane.observe(dict(status='PASS',readiness_seconds=2),inflight=8,maximum=96)
    # One expensive point is not enough to infer congestion.
    assert lane.observe(dict(status='PASS',readiness_seconds=15),inflight=8,maximum=96) is None
    assert lane.observe(dict(status='PASS',readiness_seconds=20),inflight=8,maximum=96)==(8,4)
    assert lane.window==4


def test_readiness_learns_slow_routes_and_ignores_isolated_latency_spikes():
    def passed(seconds):
        return dict(status='PASS', readiness_seconds=seconds)

    lane = ReadinessIOLane(4)
    for _ in range(4):
        assert lane.observe(passed(63), inflight=4, maximum=8, kind='PR_DF') is None
    assert lane.reference('PR_DF') == pytest.approx(63)
    assert lane.observe(passed(62), inflight=4, maximum=8, kind='PR_DF') == (4, 5)

    lane = ReadinessIOLane(6)
    lane.observe(passed(41), inflight=6, maximum=8, kind='PR_DF')
    assert lane.observe(passed(65), inflight=6, maximum=8, kind='PR_DF') is None
    lane.observe(passed(43), inflight=6, maximum=8, kind='PR_DF')
    assert lane.observe(passed(66), inflight=6, maximum=8, kind='PR_DF') is None
    assert lane.observe(passed(67), inflight=6, maximum=8, kind='PR_DF') == (6, 3)


def row(name,sha='a'*64):
    return dict(commit='b'*40,path=name,sha256=sha)


def test_local_cache_coalesces_exact_git_lookup_across_concurrent_requests(tmp_path):
    cache=ReadinessObservationCache(tmp_path)
    lock=threading.Lock();calls=[]
    def check(rows):
        with lock:calls.append(rows)
        time.sleep(.02)
        return []
    with ThreadPoolExecutor(12) as pool:
        results=list(pool.map(lambda _:cache.missing_git_inputs(tmp_path,[row('one')],check), range(24)))
    assert results==[[]]*24
    assert calls==[[row('one')]]
    assert cache.missing_git_inputs(tmp_path,[row('one'),row('two')],check)==[]
    assert calls[-1]==[row('two')]
    # A different exact hash/repository is a different observation.
    cache.missing_git_inputs(tmp_path,[row('one','c'*64)],check)
    cache.missing_git_inputs(tmp_path/'other',[row('one')],check)
    assert len(calls)==4


def test_git_hint_expiry_and_missing_inputs_are_not_cached(tmp_path):
    cache=ReadinessObservationCache(tmp_path);calls=[]
    def check(rows):
        calls.append(rows)
        return [r for r in rows if r['path']=='missing']
    with patch('trottertracks.rpe_readiness_io.time.monotonic',return_value=100):
        assert cache.missing_git_inputs(tmp_path,[row('one'),row('missing')],check)==[row('missing')]
        assert cache.missing_git_inputs(tmp_path,[row('one'),row('missing')],check)==[row('missing')]
    assert calls[-1]==[row('missing')]
    with patch('trottertracks.rpe_readiness_io.time.monotonic',return_value=131):
        cache.missing_git_inputs(tmp_path,[row('one')],check)
    assert calls[-1]==[row('one')]


def test_slow_git_batch_does_not_block_other_inputs_in_the_same_checkout(tmp_path):
    cache = ReadinessObservationCache(tmp_path)
    warm, slow, other = (row(name) for name in ('warm', 'slow', 'other'))
    slow_started = threading.Event()
    release_slow = threading.Event()
    cache.missing_git_inputs(tmp_path, [warm], lambda rows: [])

    def slow_lookup(rows):
        assert rows == [slow]
        slow_started.set()
        assert release_slow.wait(5)
        return []

    with ThreadPoolExecutor(3) as pool:
        slow_future = pool.submit(cache.missing_git_inputs, tmp_path, [slow], slow_lookup)
        try:
            assert slow_started.wait(2)
            cached = pool.submit(cache.missing_git_inputs, tmp_path, [warm],
                                 lambda rows: pytest.fail('Repeated a cached lookup'))
            fast = pool.submit(cache.missing_git_inputs, tmp_path, [warm, other], lambda rows: rows)
            assert cached.result(timeout=2) == []
            assert fast.result(timeout=2) == [other]
            assert not slow_future.done()
        finally:
            release_slow.set()
        assert slow_future.result() == []


def test_file_and_view_observations_revalidate_on_actual_change_or_expiry(tmp_path):
    cache=ReadinessObservationCache(tmp_path);p=tmp_path/'fixed.py';p.write_bytes(b'old')
    time.sleep(1.05)  # a stable, not recently modified fixed file
    calls=[]
    def verify():
        calls.append(p.read_bytes())
        return hashlib.sha256(calls[-1]).hexdigest()
    assert cache.verified_git_file(p,'c'*40,verify)==verify()
    assert len(calls)==2
    assert cache.verified_git_file(p,'c'*40,verify)==hashlib.sha256(b'old').hexdigest()
    assert len(calls)==2
    p.write_bytes(b'new')
    assert cache.verified_git_file(p,'c'*40,verify)==hashlib.sha256(b'new').hexdigest()
    assert len(calls)==3
    assert cache.verified_git_file(p,'d'*40,verify)==hashlib.sha256(b'new').hexdigest()
    assert len(calls)==4
    assert cache.file_sha(p)==hashlib.sha256(b'new').hexdigest()
    with pytest.raises(ValueError,match='changed'):
        def bad():
            p.write_bytes(b'changed')
            return '0'*64
        cache.verified_git_file(p,'e'*40,bad)


def test_observation_cache_loss_does_not_block_real_check(tmp_path):
    cache=ReadinessObservationCache(tmp_path/'absent')
    assert cache.missing_git_inputs(tmp_path,[row('x')],lambda rows:rows)==[row('x')]
    p=tmp_path/'source';p.write_text('fixed')
    assert cache.file_sha(p)==hashlib.sha256(b'fixed').hexdigest()


def test_storage_scan_cadence_reuses_only_the_existing_fresh_window():
    healthy=dict(report=dict(limit_bytes=100,used_bytes=70,accepting_new_jobs=True,
                             reason=None,reclaim_start_bytes=80,reclaim_pending=False))
    interval=lambda record:storage.next_storage_scan_age(record,max_age=30,sample_seconds=5)
    assert interval(healthy)==20
    assert interval(dict(report=dict(healthy['report'],used_bytes=80)))==5
    assert interval(dict(report=dict(healthy['report'],reclaim_pending=True)))==5
    assert interval(dict(report=dict(healthy['report'],accepting_new_jobs=False)))==5
    assert interval(dict(report=dict(healthy['report'],used_bytes=None)))==5
    assert interval(None)==5


@pytest.mark.skipif(os.name != 'posix', reason='POSIX process group only')
def test_slow_probe_start_reads_the_entire_request_after_a_stop_poll():
    data = 'x' * (512 * 1024)
    script = (
        'import json, sys, time; time.sleep(1.15); '
        'print(len(json.load(sys.stdin)["data"]))'
    )
    result = live.run_local_readiness_probe(
        [sys.executable, '-B', '-c', script],
        {'local_probe_group': True, 'data': data}, timeout=5, stopped=lambda: False)
    assert result.returncode == 0, result.stderr
    assert int(result.stdout) == len(data)


@pytest.mark.skipif(os.name!='posix',reason='POSIX process group only')
@pytest.mark.parametrize('stopped', [False, True], ids=['timeout', 'controller_stop'])
def test_closed_local_readiness_probe_kills_its_synthetic_children(tmp_path, stopped):
    marker=tmp_path/'child'
    child='import time;time.sleep(60)'
    code='import subprocess,sys,time,pathlib;p=subprocess.Popen([sys.executable,"-c",sys.argv[2]]);pathlib.Path(sys.argv[1]).write_text(str(p.pid));time.sleep(60)'
    with pytest.raises(InterruptedError if stopped else subprocess.TimeoutExpired):
        live.run_local_readiness_probe([sys.executable,'-c',code,str(marker),child],{'local_probe_group':True},
                                       timeout=5 if stopped else .5, stopped=marker.exists if stopped else None)
    pid=int(marker.read_text())
    deadline=time.monotonic()+2
    while time.monotonic()<deadline:
        try:state=(Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[0]
        except (FileNotFoundError,ProcessLookupError):break
        if state in ('Z','X'):break
        time.sleep(.02)
    else:pytest.fail('synthetic readiness child still live')


def test_probe_cache_never_skips_a_request_specific_dry_check(tmp_path,monkeypatch):
    import json
    root=tmp_path/'worker';pkg=root/'src/trottertracks';pkg.mkdir(parents=True)
    (pkg/'__init__.py').touch()
    (pkg/'rpe_host_profiles.py').write_text('def select_host_profile(profile,assignment):return profile\ndef profile_core(profile):return profile\n')
    (pkg/'rpe_host_eligibility.py').write_text('def current_host_fingerprint(*args):return {"fixture":True}\n')
    scripts=root/'scripts';scripts.mkdir()
    checks=tmp_path/'checks';git_count=tmp_path/'git-count'
    checker=scripts/'check_rpe_q3_host_readiness.py'
    checker.write_text(
        'import json,sys,os\nfrom pathlib import Path\n'
        'assert "--metadata-cache" in sys.argv\n'
        'with open(os.environ["MOCK_CHECK_COUNT"],"a") as f:f.write("check\\n")\n'
        'assignment=json.loads(Path(sys.argv[2]).read_text());out=Path(sys.argv[6]);out.mkdir()\n'
        '(out/"READINESS.json").write_text(json.dumps(dict(status="REAL_HOST_DRY_CHECK_PASS",scientific_evaluation_calls=0,request_sha256=assignment["request_sha256"])))\n')
    fake=tmp_path/'bin';fake.mkdir()
    git=fake/'git'
    git.write_text('#!/bin/sh\nprintf "git\\n" >> "$MOCK_GIT_COUNT"\nwhile IFS= read -r line; do printf "blob\\n"; done\n')
    git.chmod(0o700)
    monkeypatch.setenv('PATH',str(fake)+os.pathsep+os.environ['PATH'])
    monkeypatch.setenv('MOCK_GIT_COUNT',str(git_count))
    monkeypatch.setenv('MOCK_CHECK_COUNT',str(checks))
    cache=tmp_path/'cache';cache.mkdir()
    payload=dict(worker_root=str(root),profile={'root':str(root)},metadata_cache=str(cache),
                 metadata_cache_helper=str(ROOT/'src/trottertracks/rpe_readiness_io.py'),
                 local_probe_group=True,assignment=dict(request={'route':{'kind':'test'}},
                 request_sha256='fixture',input_hashes=[row('shared')]))
    for _ in range(2):
        result=live.run_local_readiness_probe([sys.executable,'-B','-c',live._HOST_PROBE],payload)
        assert result.returncode==0,result.stderr
        assert json.loads(result.stdout)['status']=='PASS'
    assert git_count.read_text().splitlines()==['git']
    assert checks.read_text().splitlines()==['check','check']


def test_independent_controller_io_window_is_separate_from_q3_capacity():
    from types import SimpleNamespace
    from trottertracks.rpe_optimizer_concurrent import DistributedExecutor
    ex=DistributedExecutor.__new__(DistributedExecutor)
    ex.live_readiness_workers=3
    ex.live_readiness_max_workers=96
    ex.live_readiness_refill_seconds=5
    ex.controller_parallel=True
    ex.readiness_io_lane=ReadinessIOLane(3)
    ex.state=SimpleNamespace(allocation_auto=True,ready_cpu_supply={'local':dict(missing_cpu=90,q3_cpus_per_job=1)},
                             q3_readiness_seconds=60,allocation_capacity=94)
    with patch.object(ex,'_offer_fresh',return_value=True):
        assert ex._live_readiness_window()==3
        for _ in range(3):
            ex.readiness_io_lane.observe(dict(status='PASS',readiness_seconds=2),inflight=3,maximum=96)
        assert ex._live_readiness_window()==4
        assert ex.capacity==94


def test_adapter_manifest_hash_cache_never_accepts_changed_fixed_file(tmp_path):
    from trottertracks.rpe_host_profiles import validate_adapter_profile
    root=tmp_path/'adapter';root.mkdir()
    code=root/'fixed.py';code.write_bytes(b'fixed')
    profile=dict(adapter_root=str(root),adapter_manifest={'commit':'a'*40,
        'files':{'fixed.py':hashlib.sha256(b'fixed').hexdigest()}})
    cache_dir=tmp_path/'cache';cache_dir.mkdir()
    cache=ReadinessObservationCache(cache_dir)
    with patch('trottertracks.rpe_host_profiles.subprocess.check_output',return_value='a'*40+'\n'):
        assert validate_adapter_profile(profile,readiness_cache=cache)['commit']=='a'*40
        code.write_bytes(b'changed')
        with pytest.raises(ValueError,match='Adapter SOURCE hash differs'):
            validate_adapter_profile(profile,readiness_cache=cache)


def test_recent_same_stat_file_is_not_reused(tmp_path):
    cache=ReadinessObservationCache(tmp_path);p=tmp_path/'fixed';p.write_bytes(b'old')
    identity=cache._identity(p)
    with patch.object(cache,'_identity',return_value=identity), patch(
            'trottertracks.rpe_readiness_io.time.time_ns',return_value=max(identity[-2:])+1):
        assert cache.file_sha(p)==hashlib.sha256(b'old').hexdigest()
        p.write_bytes(b'new')
        assert cache.file_sha(p)==hashlib.sha256(b'new').hexdigest()


def test_independent_storage_scan_low_water_cadence():
    healthy=dict(report=dict(limit_bytes=100,used_bytes=20,accepting_new_jobs=True,
                             reason=None,reclaim_start_bytes=80,reclaim_target_bytes=70,
                             reclaim_pending=False,measurement_seconds=60))
    interval=lambda r:storage.next_storage_scan_age(r,max_age=30,sample_seconds=5,low_water_seconds=600)
    assert interval(healthy)==300
    assert interval(dict(report=dict(healthy['report'],measurement_seconds=220)))==130
    assert interval(dict(report=dict(healthy['report'],used_bytes=80)))==5
    assert interval(dict(report=dict(healthy['report'],reclaim_pending=True)))==5

    hold=dict(report=dict(healthy['report'],used_bytes=101,accepting_new_jobs=False,reason='STORAGE_LIMIT_REACHED'))
    assert interval(hold)==60
    assert storage.low_water_reclaim_progress({'reclaimed_ended_history_bytes':1})
    assert not storage.low_water_reclaim_progress({'status':'CHECKED','shared_bytes':0})
