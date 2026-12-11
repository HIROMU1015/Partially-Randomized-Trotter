"""Synthetic supply-continuity checks for independent PBS searches.

Filesystem fixtures, fake dry checks and fake reservations only: no scientific
Q3, no PBS job and no real readiness probe. The fixtures reproduce two supply
stops seen in the H4/H6/H8 PROGRESS logs on 2026-12-06:

* every ~21 minutes the ended-run storage subtotal expired before its renewal
  started, so admission reported STORAGE_USAGE_UNAVAILABLE for the whole
  renewal (about 0.5-4 minutes) and no Q3 could be checked or launched;
* the readiness I/O window learned its latency reference from 12 s PF checks,
  halved on ordinary 50 s PR_DF checks, and one slow or hanging check could
  then hold the whole (window 1) lane until its 120 s timeout.
"""
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]

from trottertracks import rpe_worker_storage as S
from trottertracks.rpe_readiness_io import ReadinessIOLane
from trottertracks import rpe_optimizer_concurrent as C
import run_rpe_pbs_storage_worker as launcher

GIB = 1024**3


# --------------------------------------------------------------------------
# Storage admission: renew the ended-run subtotal before it expires.
# --------------------------------------------------------------------------

def _ended(run):
    session = run/'allocations/old'
    session.mkdir(parents=True)
    (session/'SESSION_START.json').write_text(json.dumps({'job_id': 'fixture', 'epoch': 1}))
    (session/'SESSION_END.json').write_text(json.dumps({'reason': 'WORKER_EXIT', 'returncode': 0, 'epoch': 2}))


def _age_cache(cache, seconds):
    """Make the saved ended-run subtotal exactly ``seconds`` old (same boot)."""
    record = json.loads(cache.read_bytes())
    now = S.stamp()
    record['clock'] = dict(clock_id=now['clock_id'], monotonic=now['monotonic']-seconds,
                           epoch=now['epoch']-seconds)
    record['epoch'] = record['clock']['epoch']
    cache.write_text(json.dumps(record))


def test_ended_subtotal_renews_inside_lead_but_reuses_before_it(tmp_path, monkeypatch):
    molecule = tmp_path/'molecules/H4'
    old, active = molecule/('a'*20), molecule/('b'*20)
    _ended(old)
    active.mkdir()
    (old/'payload').write_bytes(b'x'*4096)
    (active/'new').write_bytes(b'y'*4096)
    sample = tmp_path/'usage.json'
    policy = dict(limit_bytes=100*GIB, roots=[str(molecule)], sample_path=str(sample), cleanup_on_completion=True)
    identity = S.policy_identity(policy)
    # Previous sample: one 40 s active scan, last renewal took 100 s.
    report = dict(used_bytes=8192, accepting_new_jobs=True, measurement_seconds=40,
                  historical_renewal_seconds=100)
    sample.write_text(json.dumps(dict(policy=identity, sampled_epoch=time.time(), report=report)))
    assert S.historical_renewal_lead(report) == 300
    scans = []
    actual = S._parallel_used_bytes

    def scan(roots, **kw):
        scans.append((tuple(roots), tuple(kw['excluded_paths'])))
        return actual(roots, **kw)
    monkeypatch.setattr(S, '_parallel_used_bytes', scan)

    def measure():
        seen = {}
        return S._historical_storage_measure(policy, identity, sample, timeout=10, observations=seen), seen

    first, seen = measure()
    assert first is not None and not seen[str(old)]['reused']
    assert type(seen[str(molecule)]['historical_renewal_seconds']) is float
    cache = sample.with_suffix('.ended-runs')/(old.name+'.json')
    assert 'renewal_seconds' in json.loads(cache.read_bytes())
    ended_scans = sum(1 for _, excluded in scans if not excluded)
    # Before the lead: reuse the still-valid subtotal (only the active scan).
    _age_cache(cache, S.HISTORICAL_STORAGE_RECHECK-300-30)
    reused, seen = measure()
    assert reused is not None and seen[str(old)]['reused']
    assert sum(1 for _, excluded in scans if not excluded) == ended_scans
    # Inside the lead the lease is still valid, but the renewal starts now.
    _age_cache(cache, S.HISTORICAL_STORAGE_RECHECK-300+5)
    renewed, seen = measure()
    assert renewed is not None and not seen[str(old)]['reused']
    assert sum(1 for _, excluded in scans if not excluded) == ended_scans+1
    # A slower last renewal moves the start earlier, at most to half a lease.
    assert S.historical_renewal_lead(dict(report, historical_renewal_seconds=200)) == 500
    assert S.historical_renewal_lead(dict(report, historical_renewal_seconds=5000)) == S.HISTORICAL_STORAGE_RECHECK//2
    # The lease itself is unchanged: an expired subtotal is never reused.
    _age_cache(cache, S.HISTORICAL_STORAGE_RECHECK+1)
    expired, seen = measure()
    assert expired is not None and not seen[str(old)]['reused']


def _gateway_record(*, sampled_epoch, monotonic, historical_age, clock_id):
    report = dict(limit_bytes=100*GIB, used_bytes=60*GIB, accepting_new_jobs=True, reason=None,
                  filesystem_free_bytes=500*GIB, filesystem_min_free_bytes=10*GIB,
                  reclaim_start_bytes=40*GIB, reclaim_target_bytes=35*GIB, reclaim_pending=True,
                  independent_reserve_lease=True, recent_growth_bytes=GIB, measurement_seconds=40,
                  admission_sample=True, used_bytes_estimate=True,
                  historical_subtotal_epoch=sampled_epoch-historical_age,
                  historical_subtotal_clock_id=clock_id, historical_renewal_seconds=100)
    clock = dict(clock_id=clock_id, monotonic=monotonic, epoch=sampled_epoch)
    return dict(sampled_epoch=sampled_epoch, sample_clock=clock, local_observation_clock=clock,
                independent_low_water_seconds=600, report=report)


def test_admission_stays_available_through_an_early_renewal(tmp_path, monkeypatch):
    """Readers bridge the renewal scan with the previous unexpired sample."""
    policy = dict(limit_bytes=100*GIB, roots=[str(tmp_path)], sample_path=str(tmp_path/'usage.json'),
                  reclaim_start_bytes=40*GIB, reclaim_target_bytes=35*GIB)
    gateway = tmp_path/'STORAGE_USAGE_GATEWAY.json'
    now = dict(clock_id='node', monotonic=10_000., epoch=1_000_000.)
    monkeypatch.setattr(S, 'stamp', lambda: dict(now))
    monkeypatch.setattr(S.time, 'time', lambda: now['epoch'])
    monkeypatch.setattr(S, '_independent_free_sample', lambda *args: 500*GIB)
    # The subtotal was 700 s old when this ordinary sample was published.
    record = _gateway_record(sampled_epoch=now['epoch'], monotonic=now['monotonic'],
                             historical_age=700, clock_id='node')
    record['policy'] = S.policy_identity(policy)
    gateway.write_text(json.dumps(record))

    def admitted(after):
        now.update(monotonic=10_000.+after, epoch=1_000_000.+after)
        return S.allocation_storage_report(policy, gateway)['accepting_new_jobs']

    due = launcher.next_storage_scan_age(record, max_age=30, sample_seconds=5, low_water_seconds=600)
    # The sampler starts the renewal scan inside the lead (not at 1200 s) ...
    assert due == S.HISTORICAL_STORAGE_RECHECK-300-700+5 < 300
    assert 700+due >= S.HISTORICAL_STORAGE_RECHECK-S.historical_renewal_lead(record['report'])
    # ... and admission stays available for a 150 s renewal plus active scan.
    for after in range(0, due+150+1, 15):
        assert admitted(after), after
    # Without the early start, the same sample expires with the subtotal and
    # every reader refuses intake until the late renewal finishes.
    assert not admitted(S.HISTORICAL_STORAGE_RECHECK-700+1)


def test_sampler_cadence_without_historical_subtotal_is_unchanged():
    healthy = dict(report=dict(limit_bytes=100, used_bytes=20, accepting_new_jobs=True, reason=None,
                               reclaim_start_bytes=80, reclaim_target_bytes=70, reclaim_pending=False,
                               measurement_seconds=60))
    interval = lambda r: launcher.next_storage_scan_age(r, max_age=30, sample_seconds=5, low_water_seconds=600)
    assert launcher.historical_renewal_scan_age(healthy, sample_seconds=5) is None
    assert interval(healthy) == 300
    # A subtotal that is already inside its lead asks for the next sample.
    late = dict(healthy, sampled_epoch=2000.,
                report=dict(healthy['report'], historical_subtotal_epoch=2000.-1100))
    assert interval(late) == 5


def test_ended_renewal_leaves_time_for_the_next_capacity_scan(monkeypatch):
    record = _gateway_record(sampled_epoch=1000., monotonic=2000., historical_age=700, clock_id='node')
    monkeypatch.setattr(S, 'stamp', lambda: dict(clock_id='node', monotonic=2260., epoch=9999.))
    budget = lambda due: S.ended_storage_renewal_budget(record, due, low_water_seconds=600, max_age=30)
    # Use the allocation's elapsed time even after a wall-clock change.
    assert budget(300) == 35
    assert budget(800) == 210
    assert budget(265) == 0


# --------------------------------------------------------------------------
# Readiness lane: per-kind latency and stragglers do not block other work.
# --------------------------------------------------------------------------

def test_per_kind_reference_keeps_window_for_ordinary_slow_kind():
    pf, prdf = dict(status='PASS', readiness_seconds=12.), dict(status='PASS', readiness_seconds=50.)
    # The previous single reference: two ordinary PR_DF checks halve the window.
    single = ReadinessIOLane(6)
    single.observe(pf, inflight=6, maximum=96)
    single.observe(prdf, inflight=6, maximum=96)
    assert single.observe(prdf, inflight=6, maximum=96) == (6, 3)
    lane = ReadinessIOLane(6)
    for _ in range(6):
        assert lane.observe(pf, inflight=6, maximum=96, kind='FULL_PF') in (None, (6, 7))
        lane.observe(prdf, inflight=6, maximum=96, kind='PR_DF')
        lane.observe(dict(prdf, readiness_seconds=66.), inflight=6, maximum=96, kind='PR_DF')
    assert lane.window >= 6
    assert lane.reference('PR_DF') > 40 and lane.reference('FULL_PF') < 15
    window = lane.window
    # Real congestion of a kind still backs off ...
    lane.observe(dict(pf, readiness_seconds=40.), inflight=window, maximum=96, kind='FULL_PF')
    assert lane.observe(dict(pf, readiness_seconds=45.), inflight=window, maximum=96,
                        kind='FULL_PF') == (window, (window+1)//2)
    # ... and so does a timeout of any kind.
    lane = ReadinessIOLane(4)
    lane.observe(prdf, inflight=4, maximum=96, kind='PR_DF')
    timeout = dict(status='HOLD', reason='Command timed out after 120 seconds', readiness_seconds=120.)
    assert lane.observe(timeout, inflight=4, maximum=96, kind='PR_DF') == (4, 2)
    assert lane.straggler_seconds('PR_DF') == 100.
    assert lane.straggler_seconds('UNMEASURED') is None


def _executor(window=1):
    ex = C.DistributedExecutor.__new__(C.DistributedExecutor)
    ex.method = 'TRUNCATED_PF'
    ex.state = SimpleNamespace(cv=threading.Condition(), closed=False, failure=None, probe_revision=0,
                               metrics=Counter(), allocation_auto=False)
    ex.live_readiness_pool = object()
    ex.controller_parallel = True
    ex.ready_queue_waves = 1
    ex.distributed = dict(local_worker=dict(host_id='local'))
    ex.hosts = {'local': dict(accepting_new_jobs=True, capacity=96)}
    ex.live_readiness_workers = window
    ex.live_readiness_max_workers = 96
    ex.live_readiness_planning = set()
    ex.live_readiness_host_counts = Counter()
    ex.live_readiness_check_started = {}
    ex.live_readiness_host_pools = {}
    ex.readiness_io_lane = ReadinessIOLane(window)
    ex.readiness_io_lane.latency_references['TRUNCATED_PF'] = 10.
    ex.readiness_connections = None
    ex.logs = []
    ex.log = lambda **event: ex.logs.append(event)
    return ex


def test_straggling_check_no_longer_holds_window_one_lane():
    ex = _executor(window=1)
    with patch.object(ex, '_independent_q3_supply_lanes', return_value=0):
        assert ex._live_readiness_has_room('local')
        ex.live_readiness_host_counts['local'] = 1
        ex.live_readiness_check_started['slow'] = ('local', time.monotonic(), 'TRUNCATED_PF')
        assert not ex._live_readiness_has_room('local')  # an ordinary in-flight check still counts
        straggling = time.monotonic()-ReadinessIOLane.STRAGGLER_MIN_SECONDS-1
        ex.live_readiness_check_started['slow'] = ('local', straggling, 'TRUNCATED_PF')
        assert ex._live_readiness_has_room('local')
        # At most one window of stragglers is excluded.
        ex.live_readiness_host_counts['local'] = 2
        ex.live_readiness_check_started['slow-2'] = ('local', straggling, 'TRUNCATED_PF')
        assert not ex._live_readiness_has_room('local')
        # A kind without a measured reference is never treated as a straggler.
        ex.live_readiness_host_counts['local'] = 1
        ex.live_readiness_check_started.clear()
        ex.live_readiness_check_started['unknown'] = ('local', straggling, 'PR_DF')
        assert not ex._live_readiness_has_room('local')


@pytest.mark.parametrize('pre_dispatch', [False, True], ids=['host-check', 'input-check'])
def test_runnable_q3_is_reserved_while_an_eligibility_check_is_slow(pre_dispatch):
    ex = _executor(window=1)
    ex.live_readiness_planning_started = {}
    slow, fast = dict(configuration_id='slow', vector=(1, 1)), dict(configuration_id='fast', vector=(1, 1))
    ex.standby = deque([slow, fast])
    reserved = []

    def enqueue(proposal, demand=False, *, defer_readiness=False):
        assert defer_readiness
        if proposal is slow:
            return C._CHECK_PENDING  # its dry check is still running
        ex.state.metrics['submitted'] += 1
        reserved.append(proposal['configuration_id'])
        return SimpleNamespace(status='QUEUED')
    ex._enqueue = enqueue
    ex._standby_has_task = lambda proposal: False
    ex._standby_priority_deadline = lambda *args: None
    ex._budget_reserved = lambda: False
    ex._user_stop_requested = lambda: False
    with patch.object(ex, '_standby_can_fill', side_effect=lambda: bool(ex.standby)), \
            patch.object(ex, '_independent_q3_supply_lanes', return_value=0):
        # While the slow check is within its normal latency the lane is full.
        if pre_dispatch:
            key = ('slow', 'sha')
            limit = ex.READINESS_PLANNING_STRAGGLER_SECONDS
            ex._mark_readiness_planning(key)
        else:
            limit = ReadinessIOLane.STRAGGLER_MIN_SECONDS
            ex.live_readiness_check_started['slow'] = ('local', time.monotonic(), 'TRUNCATED_PF')
        ex._fill_standby()
        assert reserved == [] and list(ex.standby) == [slow, fast]
        # The refill is re-armed for the moment the delayed check stops blocking.
        assert 0 < ex._standby_probe_retry_at-time.monotonic() <= limit
        begun = time.monotonic()-limit-1
        if pre_dispatch:
            ex.live_readiness_planning_started[key] = begun
        else:
            ex.live_readiness_check_started['slow'] = ('local', begun, 'TRUNCATED_PF')
        ex._fill_standby()
    assert reserved == ['fast']
    assert list(ex.standby) == [slow]  # still pending; its own result decides it
    assert any(event['event'] == 'Q3_STANDBY_REFILL' and event['added'] == 1 for event in ex.logs)


def test_fast_dry_checks_complete_while_a_slow_check_hangs(monkeypatch):
    """Real threads: a hanging check does not stop later checks from finishing."""
    ex = _executor(window=1)
    monkeypatch.setattr(ReadinessIOLane, 'STRAGGLER_MIN_SECONDS', .05)
    ex.readiness_io_lane.latency_references['TRUNCATED_PF'] = .01
    release = threading.Event()
    received = []

    def check(item):
        if item[1] == 'slow':
            release.wait(10)
        return item[0], dict(status='PASS', readiness_seconds=.001)

    def receive(host, result):
        received.append(result)

    finished = []
    try:
        with patch.object(ex, '_independent_q3_supply_lanes', return_value=0):
            ex._dispatch_live_checks(('slow-job', 'sha'), [('local', 'slow')], check, receive, finished.append)
            assert ex.live_readiness_host_counts['local'] == 1
            # Within its normal latency, the next candidate is deferred.
            ex._dispatch_live_checks(('early', 'sha'), [('local', 'fast')], check, receive, finished.append)
            assert finished == [{'local'}] and not received
            time.sleep(.08)  # the hanging check is now a straggler
            for n in range(3):
                ex._dispatch_live_checks((f'fast-{n}', 'sha'), [('local', 'fast')], check, receive,
                                         finished.append)
                deadline = time.monotonic()+5
                while len(received) <= n and time.monotonic() < deadline:
                    time.sleep(.005)
            assert len(received) == 3 and not release.is_set()
            assert ex.live_readiness_host_counts['local'] == 1  # only the hanging check remains
    finally:
        release.set()
        for pool in ex.live_readiness_host_pools.values():
            pool.shutdown(wait=True)
    assert ex.live_readiness_host_counts['local'] == 0
    assert not ex.live_readiness_check_started


# --------------------------------------------------------------------------
# Readiness lane: stuck pre-dispatch work and unexpected errors release it.
# --------------------------------------------------------------------------

def test_stale_planning_entry_no_longer_holds_window_one_lane():
    ex = _executor(window=1)
    ex.live_readiness_planning_started = {}
    with patch.object(ex, '_independent_q3_supply_lanes', return_value=0):
        ex._mark_readiness_planning(('stuck', 'sha'))
        assert not ex._live_readiness_has_room()  # ordinary planning still counts
        retry_at = ex._next_readiness_straggler_at()
        assert retry_at is not None and retry_at-time.monotonic() <= ex.READINESS_PLANNING_STRAGGLER_SECONDS
        ex.live_readiness_planning_started[('stuck', 'sha')] -= ex.READINESS_PLANNING_STRAGGLER_SECONDS+1
        assert ex._live_readiness_has_room()
        # At most one window of stale planning entries is excluded.
        ex._mark_readiness_planning(('stuck-2', 'sha'))
        ex.live_readiness_planning_started[('stuck-2', 'sha')] -= ex.READINESS_PLANNING_STRAGGLER_SECONDS+1
        assert not ex._live_readiness_has_room()
        ex._clear_readiness_planning(('stuck', 'sha'))
        ex._clear_readiness_planning(('stuck-2', 'sha'))
        assert not ex.live_readiness_planning and not ex.live_readiness_planning_started


def test_unexpected_readiness_error_releases_the_request(monkeypatch):
    from trottertracks import rpe_live_q3_readiness as R
    ex = _executor(window=1)
    ex.live_readiness_planning_started = {}
    ex.eligibility_policy_cache = {}
    ex.live_readiness_inflight = {}
    ex.live_readiness_partial = {}
    ex.live_readiness_grid_coordinates = {}
    ex.live_readiness_pool = ThreadPoolExecutor(max_workers=1)
    ex._user_stop_requested = lambda: False
    ex._independent_local_host = lambda host: False
    ex._publish_queued_readiness = lambda *args: None
    ex._plan_pbs_q3_checks = lambda *args: None

    def broken(*args, **kwargs):
        raise TypeError('unexpected receipt shape')
    monkeypatch.setattr(R, 'probe', broken)
    result = dict(request_sha256='sha', eligible_host_ids=[], host_fingerprints={},
                  reasons=['NO_REQUEST_SPECIFIC_HOST_EVIDENCE'])
    try:
        with patch.object(ex, '_independent_q3_supply_lanes', return_value=0):
            ex._live_eligibility(dict(method='TRUNCATED_PF'), 'job', result, blocking=False,
                                 previous=None, host=None, prefetch=True)
            future = ex.live_readiness_inflight.get(('job', 'sha'))
            assert future is not None
            future.result(timeout=5)
            # The request is no longer in flight, the lane is free again and
            # the error is a HOLD for this request (retried as usual).
            assert ('job', 'sha') not in ex.live_readiness_inflight
            assert not ex.live_readiness_planning and not ex.live_readiness_planning_started
            assert ex._live_readiness_has_room()
            decision = ex.eligibility_policy_cache['live_checks'][('job', 'sha')][2]
            assert not decision['eligible_host_ids']
            assert any('TypeError' in reason for reason in decision['reasons'])
    finally:
        ex.live_readiness_pool.shutdown(wait=True)


def test_preparation_eligibility_does_not_wait_for_a_full_q3_readiness_lane():
    """Signal/compile/audit preparations never queue behind Q3 dry checks."""
    ex = _executor(window=1)
    ex.live_readiness_host_counts['local'] = 1  # a fresh, ordinary Q3 check
    ex.live_readiness_check_started['q3'] = ('local', time.monotonic(), 'TRUNCATED_PF')
    decided = []
    ex._preparation_eligibility_for = lambda request, job_id: decided.append(job_id) or dict(
        eligible_host_ids=['local'], reasons=[])
    with patch.object(ex, '_independent_q3_supply_lanes', return_value=0):
        assert not ex._live_readiness_has_room()
        for stage in ('signal', 'compile', 'audit'):
            request = dict(method='PREPARATION', route=dict(kind='preparation'),
                           preparation=dict(stage=stage))
            assert ex._eligibility_for(request, 'prep-'+stage)['eligible_host_ids'] == ['local']
    assert decided == ['prep-signal', 'prep-compile', 'prep-audit']


# --------------------------------------------------------------------------
# Prior owners: the ownership check repeats, its diagnostic record does not.
# --------------------------------------------------------------------------

def test_ended_prior_owner_is_verified_each_time_but_logged_once(tmp_path, monkeypatch):
    from trottertracks import rpe_method_optimizer as O
    from trottertracks.rpe_plan_history_cache import HistoryInventory
    job = tmp_path/'old-run/jobs/FULL_PF/9ee62fd6ee3f15c3c388'
    job.mkdir(parents=True)
    vector = O.interleave([1, 2], [3, 4])
    (job/'REQUEST.json').write_text(json.dumps(dict(method='FULL_PF', request_id=job.name,
                                                    configuration_id='cid', N_X=[1, 2], N_Y=[3, 4])))
    (job/'PROCESS_RETURN.json').write_text(json.dumps(dict(returncode=0, signal=None)))
    (job/'OUTCOME.json').write_text('{}')  # exported copy: no LAUNCH.json
    ex = _executor()
    ex.method = 'FULL_PF'
    ex.exploratory_cost = True
    ex.prior_q3_holds = []
    ex.prior_history_inventory = HistoryInventory()
    ex.route = lambda cid: dict(kind='fixture')
    verified = []

    def receipt(path, saved):
        verified.append(path)
        return True
    ex._prior_completed_receipt = receipt
    monkeypatch.setattr(O, 'job_outcome', lambda path, metadata_only=False: (
        dict(request_id=path.name, status=O.PASS), None))
    proposal = dict(configuration_id='cid', vector=vector)
    clock = [1000.]
    monkeypatch.setattr(C.time, 'monotonic', lambda: clock[0])
    for _ in range(20):
        assert ex._ended_incompatible_prior(job, proposal)
        clock[0] += .07
    assert len(verified) == 20  # every lookup still checks the receipts
    records = [e for e in ex.logs if e['event'] == 'PRIOR_Q3_OWNER_FINISHED_DIFFERENT_EVALUATION']
    assert len(records) == 1
    clock[0] += C.DistributedExecutor.PRIOR_FINISHED_REPORT_SECONDS
    assert ex._ended_incompatible_prior(job, proposal)
    assert len([e for e in ex.logs if e['event'] == 'PRIOR_Q3_OWNER_FINISHED_DIFFERENT_EVALUATION']) == 2
    # A STOP still retains the old owner immediately.
    (job/'STOP.json').write_text('{}')
    assert not ex._ended_incompatible_prior(job, proposal)


@pytest.fixture
def historical_runs(tmp_path, monkeypatch):
    molecule = tmp_path/'molecules/H8'
    runs = [molecule/(letter*20) for letter in 'abc']
    for run in runs:
        _ended(run)
        (run/'payload').write_bytes(b'x'*4096)
    active = molecule/('d'*20)
    active.mkdir()
    sample = tmp_path/'usage.json'
    policy = dict(limit_bytes=100*GIB, roots=[str(molecule)], sample_path=str(sample),
                  cleanup_on_completion=True)
    identity = S.policy_identity(policy)
    report = dict(used_bytes=0, accepting_new_jobs=True)
    sample.write_text(json.dumps(dict(policy=identity, sampled_epoch=time.time(), report=report)))
    scans = []
    exact = S._parallel_used_bytes

    def scan(roots, **kw):
        scans.append((tuple(roots), tuple(kw['excluded_paths']), kw.get('independent_roots', False)))
        return exact(roots, **kw)

    monkeypatch.setattr(S, '_parallel_used_bytes', scan)
    monkeypatch.setattr(S.shutil, 'disk_usage', lambda path: SimpleNamespace(free=200*GIB))
    return molecule, runs, active, sample, policy, identity, report, scans


def test_managed_change_renews_one_run_and_invalidates_its_previous_offer(historical_runs):
    molecule, runs, active, sample, policy, identity, report, scans = historical_runs
    seen = {}
    initial, _ = S._historical_storage_measure(policy, identity, sample, timeout=10, observations=seen)
    assert set(scans[0][0]) == set(map(str, runs)) and scans[0][2] is True
    old = seen[str(molecule)]
    old_report = dict(historical_subtotal_epoch=old['historical_subtotal_epoch'],
                      historical_mutations=old['historical_mutations'])
    S._observed_history_mutations.cache_clear()
    assert S.historical_sample_fresh(old_report, 1)
    scans.clear()
    with S.historical_storage_mutation(runs[0]/'payload'):
        (runs[0]/'payload').write_bytes(b'g'*(4*4096))
        seen = {}
        with pytest.raises(subprocess.TimeoutExpired):
            S.measure_compute_storage(policy, identity, sample, timeout=0.2, observations=seen, reclaim_start=0)
        assert not seen
        assert all(excluded for _, excluded, _ in scans)
    scans.clear()
    # At the next normal metadata refresh, even a fresh-looking offer under
    # the previous token is ineligible for reuse.
    S._observed_history_mutations.cache_clear()
    assert not S.historical_sample_fresh(old_report, 1)
    result, _ = S._historical_storage_measure(policy, identity, sample, timeout=10, observations=seen)
    assert result > initial
    assert scans[0] == ((str(runs[0]),), (), False)
    assert scans[1][0] == (str(molecule),)
    assert all(seen[str(run)]['reused'] for run in runs[1:])


@pytest.mark.parametrize('mutation_phase', ['ended batch', 'active walk', 'writer at start'])
def test_changed_ended_run_is_the_only_one_remeasured(historical_runs, monkeypatch, mutation_phase):
    molecule, runs, active, sample, policy, identity, _, scans = historical_runs
    changed = runs[1]
    payload = changed/'payload'
    walk = S._parallel_used_bytes

    def change_during_walk(roots, **kwargs):
        used = walk(roots, **kwargs)
        if len(roots) == len(runs) and mutation_phase == 'ended batch':
            with S.historical_storage_mutation(payload):
                payload.write_bytes(b'y'*65536)
        elif kwargs['excluded_paths']:
            if mutation_phase == 'writer at start':
                payload.write_bytes(b'y'*65536)
                writer.close()
            elif mutation_phase == 'active walk':
                with S.historical_storage_mutation(payload):
                    payload.write_bytes(b'y'*65536)
        return used

    monkeypatch.setattr(S, '_parallel_used_bytes', change_during_walk)
    seen = {}
    with ExitStack() as writer:
        if mutation_phase == 'writer at start':
            writer.enter_context(S.historical_storage_mutation(payload))
        used, _ = S.measure_compute_storage(policy, identity, sample, timeout=10, observations=seen, reclaim_start=0)
    assert len(scans) == 3
    expected = set(map(str, runs))
    if mutation_phase == 'writer at start':
        expected.remove(str(changed))
    assert set(scans[0][0]) == expected and scans[0][2]
    assert scans[1][0] == (str(molecule),) and set(scans[1][1]) == set(map(str, runs))
    assert scans[2] == ((str(changed),), (), False)
    assert used == walk([molecule], timeout=10, excluded_paths=(), observations={})
    assert seen[str(changed)]['bytes'] == walk([changed], timeout=10, excluded_paths=(), observations={})


def test_run_reopening_during_active_walk_requires_joint_scan(historical_runs, monkeypatch):
    molecule, runs, active, sample, policy, identity, _, scans = historical_runs
    walk = S._parallel_used_bytes

    def reopen(roots, **kwargs):
        used = walk(roots, **kwargs)
        if kwargs['excluded_paths']:
            (runs[0]/'allocations/new').mkdir()
        return used

    monkeypatch.setattr(S, '_parallel_used_bytes', reopen)
    seen = {}
    used, _ = S.measure_compute_storage(policy, identity, sample, timeout=10, observations=seen, reclaim_start=0)
    assert scans[-1] == ((str(molecule),), (), False)
    assert used == walk([molecule], timeout=10, excluded_paths=(), observations={})
    assert 'historical_mutations' not in seen[str(molecule)]


def test_optional_ended_cleanup_waits_for_joint_admission_sample(historical_runs):
    molecule, runs, active, sample, policy, identity, _, scans = historical_runs
    observed = {}
    S._historical_storage_measure(policy, identity, sample, timeout=10, observations=observed)
    historical = observed[str(molecule)]
    measured = dict(used_bytes=86*GIB, limit_bytes=100*GIB, reason=None,
                    accepting_new_jobs=True, reclaim_pending=True, **{
                        key: historical[key] for key in ('historical_mutations', 'historical_subtotal_epoch')})
    options = dict(pbs_runs=str(molecule), active_namespace=active)
    result = S.reclaim_from_measurement(policy, measured, **options)
    assert result['ended_cleanup_needs_joint_sample'] is True
    assert all(S._historical_mutation_identity(run) is None for run in runs)

    scans.clear()
    exact = S.report(policy, refresh=True, proactive=True, measurement_only=True, joint_history=True)
    assert scans == [((str(molecule),), (), False)]
    assert 'historical_mutations' not in exact
    assert exact['accepting_new_jobs'] is True
    # Keep pressure above the soft watermark with a synthetic byte count.
    result = S.reclaim_from_measurement(policy, dict(exact, used_bytes=86*GIB), **options)
    assert not result.get('ended_cleanup_needs_joint_sample')
    assert sum(S._historical_mutation_identity(run) is not None for run in runs) == 1


@pytest.mark.parametrize('phase', ['active walk', 'destination walk'])
@pytest.mark.parametrize('destination', ['archives/delivery-cache', 'cache/artifacts'])
def test_archiving_across_run_boundary_is_counted(historical_runs, monkeypatch, phase, destination):
    molecule, runs, _, sample, policy, identity, _, scans = historical_runs
    target = molecule / destination
    target.mkdir(parents=True)
    shared = str(molecule / destination.split('/')[0])
    source = runs[1]/'payload'
    source.write_bytes(b'x'*131072)
    walk = S._parallel_used_bytes
    moved = False

    def scan(roots, **kwargs):
        nonlocal moved
        used = walk(roots, **kwargs)
        active_walk = bool(kwargs['excluded_paths'])
        if not moved and (active_walk if phase == 'active walk' else tuple(roots) == (shared,)):
            with S.historical_storage_mutation(source):
                (target/'compressed').write_bytes(b'y'*65536)
                source.unlink()
            moved = True
        return used

    monkeypatch.setattr(S, '_parallel_used_bytes', scan)
    measured, _ = S.measure_compute_storage(policy, identity, sample, timeout=10, observations={}, reclaim_start=0)
    assert moved
    assert sum(batch == (str(molecule),) for batch, _, _ in scans) == 1
    assert sum(batch == (shared,) for batch, _, _ in scans) == (2 if phase == 'destination walk' else 1)
    assert measured == walk([molecule], timeout=10, observations={}, excluded_paths=())


def test_new_archive_root_during_active_walk_discards_split_total(historical_runs, monkeypatch):
    molecule, runs, _, sample, policy, identity, _, scans = historical_runs
    walk = S._parallel_used_bytes

    def scan(roots, **kwargs):
        total = walk(roots, **kwargs)
        if kwargs['excluded_paths']:
            with S.historical_storage_mutation(runs[0]):
                destination = molecule/'archives/delivery-cache'
                destination.mkdir(parents=True)
                (runs[0]/'payload').rename(destination/'bundle')
        return total

    monkeypatch.setattr(S, '_parallel_used_bytes', scan)
    seen = {}
    used, _ = S.measure_compute_storage(policy, identity, sample, timeout=10, observations=seen, reclaim_start=0)
    assert scans[-1] == ((str(molecule),), (), False)
    assert 'historical_mutations' not in seen[str(molecule)]
    assert used == walk([molecule], timeout=10, excluded_paths=(), observations={})


@pytest.mark.parametrize('stale', [False, True])
def test_independent_cleanup_refreshes_selected_run_without_joint_sweep(historical_runs, monkeypatch, stale):
    molecule, runs, active, sample, policy, identity, _, scans = historical_runs
    seen = {}
    S._historical_storage_measure(policy, identity, sample, timeout=10, observations=seen)
    measured = dict(seen[str(molecule)], used_bytes=86*GIB, limit_bytes=100*GIB,
                    reason=None, accepting_new_jobs=True, reclaim_pending=True)
    targets = []
    def reclaim(candidates, roots, used, goal, **kwargs):
        targets.append(used-goal)
        return used, 0
    monkeypatch.setattr(S, '_reclaim', reclaim)
    cache = molecule/'dp-cache'
    cache.mkdir()
    monkeypatch.setattr(S, '_used_bytes', lambda *a, **kw: pytest.fail('eviction from split estimate'))
    if stale:
        assert S.historical_sample_fresh(measured, 0)
        with S.historical_storage_mutation(runs[0]):
            pass
    result = S.reclaim_from_measurement(dict(policy, admission_without_storage=True), measured,
                                        pbs_runs=str(molecule), active_namespace=active, cache_directories=[cache])
    assert not result.get('ended_cleanup_needs_joint_sample')
    assert targets == ([] if stale else [S.duplicate_reclaim_target(measured)])
    selected = result['ended_namespace_checked']
    assert selected in measured['historical_mutations']
    scans.clear()
    next_report = S.report(policy, refresh=True, proactive=True, measurement_only=True)
    assert next_report['accepting_new_jobs'] and next_report['used_bytes_estimate']
    assert [batch for batch, excluded, _ in scans if not excluded] == [(selected,)]
    assert next_report['historical_mutations'][selected] != measured['historical_mutations'][selected]


def test_capacity_scan_takes_and_returns_turn_from_running_cleanup(historical_runs, monkeypatch):
    from trottertracks import rpe_pbs_delivery_retention as retention

    molecule, runs, active, sample, policy, identity, _, _ = historical_runs
    part = runs[0]/'independent-search/parts/old'
    (part/'distributed/artifacts').mkdir(parents=True)
    turns = launcher.StorageTurns()
    stop = threading.Event()
    writing = threading.Event()
    order = []

    def compact(target, **kwargs):
        assert target == part
        writing.set()
        assert turns.requested.wait(3)
        assert S.storage_stopping()
        return dict(status='INTERRUPTED', net_bytes=0)

    monkeypatch.setattr(retention, 'compact', compact)
    def maintenance():
        assert turns.begin_maintenance(stop)
        try:
            S.set_storage_stop_event(launcher.MaintenancePass(stop, turns))
            result = S.reclaim_from_measurement(policy, {}, pbs_runs=str(molecule),
                                                active_namespace=active, periodic=True)
            assert result['status'] == 'INTERRUPTED'
            order.append('released writer')
        finally:
            S.set_storage_stop_event(stop)
            turns.end_maintenance()
        assert turns.begin_maintenance(stop)
        try:
            order.append('resumed cleanup')
        finally:
            turns.end_maintenance()

    with ThreadPoolExecutor(max_workers=1) as threads:
        worker = threads.submit(maintenance)
        assert writing.wait(3)
        with pytest.raises(BlockingIOError):
            S._historical_mutation_identity(runs[0], check_writer=True)
        with turns.measure(stop, 3) as remaining:
            assert 0 < remaining <= 3
            assert S._historical_mutation_identity(runs[0], check_writer=True)
            used, _ = S.measure_compute_storage(policy, identity, sample, timeout=remaining,
                                                observations={}, reclaim_start=0)
            assert used > 0
            order.append('measured')
        worker.result(timeout=3)
    assert order == ['released writer', 'measured', 'resumed cleanup']


def test_handoff_timeout_preserves_writer_and_releases_request():
    turns = launcher.StorageTurns()
    stop = threading.Event()
    assert turns.begin_maintenance(stop)
    try:
        with pytest.raises(subprocess.TimeoutExpired), turns.measure(stop, 0.02):
            pytest.fail('scan started while the writer held its turn')
        assert not turns.requested.is_set()
    finally:
        turns.end_maintenance()
    with turns.measure(stop, 1) as remaining:
        assert remaining > 0


def test_interrupted_inventory_restarts_with_every_hash(tmp_path, monkeypatch):
    from trottertracks import rpe_pbs_delivery_retention as retention
    from trottertracks.rpe_preparation_artifacts import ArtifactCache

    hashes = {format(i, '064x') for i in range(256)}
    index = tmp_path/'index'
    index.write_text(''.join(json.dumps(dict(sha256=sha))+'\n' for sha in hashes))
    cache = ArtifactCache(tmp_path/'artifacts')
    (cache.root/'00').mkdir(parents=True)
    for sha in hashes:
        cache.path(sha).touch()
    inventories = [(lambda: retention._delivery_index_hashes(index, retention._index_version(index)), 1),
                   (lambda: cache.hashes(check_stop=retention._check_inventory_stop), 2)]
    for inventory, turns_before_stop in inventories:
        checks = iter([False] * turns_before_stop + [True])
        monkeypatch.setattr(S, 'storage_stopping', lambda: next(checks))
        with pytest.raises(InterruptedError):
            inventory()
        monkeypatch.setattr(S, 'storage_stopping', lambda: False)
        assert set(inventory()) == hashes


def test_staggered_renewals_keep_the_oldest_unrenewed_age(historical_runs):
    molecule, runs, active, sample, policy, identity, report, scans = historical_runs
    seen = {}
    S._historical_storage_measure(policy, identity, sample, timeout=10, observations=seen)
    for number, run in enumerate(runs):
        _age_cache(sample.with_suffix('.ended-runs')/(run.name+'.json'), 1100-60*number)
    for number, run in enumerate(runs):
        scans.clear()
        S._historical_storage_measure(policy, identity, sample, timeout=10, observations=seen)
        assert scans[0][0] == (str(run),)
        if number < len(runs)-1:
            assert time.time()-seen[str(molecule)]['historical_subtotal_epoch'] >= 1040-60*number


def test_ended_runs_can_renew_before_the_next_active_scan(historical_runs):
    molecule, runs, active, sample, policy, identity, report, scans = historical_runs
    S._historical_storage_measure(policy, identity, sample, timeout=10, observations={})
    cache = sample.with_suffix('.ended-runs')
    for run, age in zip(runs, (1164, 1040, 650)):
        _age_cache(cache/(run.name+'.json'), age)
    # A recent joint capacity scan can have no historical timestamp even
    # when cached ended namespaces will expire before its next ordinary scan.
    original = sample.read_bytes()
    scans.clear()
    recorded = cache/(runs[0].name+'.json')
    data = json.loads(recorded.read_bytes())
    data['renewal_seconds'] = 50
    recorded.write_text(json.dumps(data))
    assert S.renew_ended_storage_subtotals(policy, sample, timeout=10) is None
    assert scans == []
    data['renewal_seconds'] = 0
    recorded.write_text(json.dumps(data))
    delay = S.renew_ended_storage_subtotals(policy, sample, timeout=10)
    assert 240 <= delay <= 250
    assert len(scans) == 1 and set(scans[0][0]) == {str(run) for run in runs[:2]}
    assert scans[0][1:] == ((), True)
    assert sample.read_bytes() == original

    scans.clear()
    seen = {}
    measured = S._historical_storage_measure(policy, identity, sample, timeout=10, observations=seen)
    assert measured is not None
    assert len(scans) == 1
    scanned, excluded, split = scans[0]
    assert scanned == (str(molecule),) and set(excluded) == set(map(str, runs)) and not split
    assert all(seen[str(run)]['reused'] for run in runs)


def test_corrupt_and_foreign_expired_subtotals_are_renewed_independently(historical_runs):
    molecule, runs, active, sample, policy, identity, report, scans = historical_runs
    seen = {}
    S._historical_storage_measure(policy, identity, sample, timeout=10, observations=seen)
    expired, kept, corrupt = [sample.with_suffix('.ended-runs')/(run.name+'.json') for run in runs]
    row = json.loads(expired.read_bytes())
    row['clock']['clock_id'] = 'other-node'
    expired.write_text(json.dumps(row))
    past = time.time()-S.HISTORICAL_STORAGE_RECHECK-10
    os.utime(expired, (past, past))
    corrupt.write_text('{')
    kept_before = kept.stat().st_mtime_ns
    scans.clear()
    S._historical_storage_measure(policy, identity, sample, timeout=10, observations=seen)
    assert set(scans[0][0]) == {str(runs[0]), str(runs[2])}
    assert seen[str(runs[1])]['reused'] and kept.stat().st_mtime_ns == kept_before


def test_split_usage_deduplicates_at_the_hard_reserve_and_after_run_removal(historical_runs):
    molecule, runs, active, sample, policy, identity, report, scans = historical_runs
    source = runs[0]/'payload'
    amount = source.stat().st_blocks*512
    os.link(source, runs[0]/'local_link')
    os.link(source, runs[1]/'cross_link')
    os.link(source, active/'cross_link')
    shared = molecule/'archives/delivery-cache'
    shared.mkdir(parents=True)
    os.link(source, shared/'archived_link')
    exact = lambda: S._parallel_used_bytes([molecule], timeout=10, excluded_paths=(), observations={})
    seen = {}
    result, _ = S._historical_storage_measure(policy, identity, sample, timeout=10, observations=seen)
    assert result == exact()+3*amount

    # Per-RUN entries must remain stand-alone when the inode's first RUN
    # leaves the monitored namespace.
    runs[0].rename(molecule.parents[1]/'removed-run')
    result, _ = S._historical_storage_measure(policy, identity, sample, timeout=10, observations=seen)
    actual = exact()
    assert result == actual+2*amount

    policy['limit_bytes'] = actual*12//10  # Still below the hard limit, inside the reserve.
    identity = S.policy_identity(policy)
    sample.write_text(json.dumps(dict(policy=identity, sampled_epoch=time.time(), report=report)))
    scans.clear()
    result, _ = S.measure_compute_storage(policy, identity, sample, timeout=10,
                                          observations=seen, reclaim_start=0)
    assert result == actual and scans[-1] == ((str(molecule),), (), False)


def test_estimated_growth_near_reserve_keeps_exact_sample_until_joint_scan(historical_runs, monkeypatch):
    molecule, runs, active, sample, policy, identity, _, scans = historical_runs
    assert S._historical_storage_measure(policy, identity, sample, timeout=10, observations={}) is not None
    prior = dict(policy=identity, sampled_epoch=time.time()-300, independent_low_water_seconds=600,
                 report=dict(used_bytes=84*GIB, accepting_new_jobs=True, reason=None,
                             filesystem_free_bytes=200*GIB, independent_reserve_lease=True))
    sample.write_text(json.dumps(prior))

    scans = []
    def scan(roots, *, excluded_paths, **_):
        scans.append(tuple(excluded_paths))
        if excluded_paths:
            return 89*GIB
        # The pending estimate must not replace the admissible receipt.
        assert S.allocation_storage_report(policy, sample)['accepting_new_jobs'] is True
        return 84*GIB

    monkeypatch.setattr(S, '_parallel_used_bytes', scan)
    result = S.report(policy, refresh=True, proactive=True, measurement_only=True)
    assert [set(batch) for batch in scans] == [set(map(str, runs)), set()]
    assert result['used_bytes'] == 84*GIB and result['recent_growth_bytes'] == 0
    assert 'historical_mutations' not in result


def test_subtotal_expiring_during_active_walk_is_remeasured_before_use(historical_runs, monkeypatch):
    molecule, runs, active, sample, policy, identity, report, scans = historical_runs
    S._historical_storage_measure(policy, identity, sample, timeout=10, observations={})
    _age_cache(sample.with_suffix('.ended-runs')/(runs[0].name+'.json'), 1150)
    _age_cache(sample.with_suffix('.ended-runs')/(runs[1].name+'.json'), 1110)
    previous_walker, previous_stamp = S._parallel_used_bytes, S.stamp
    advance = 0
    def stamp():
        clock = previous_stamp()
        clock['monotonic'] += advance
        return clock
    def scan(roots, **kw):
        nonlocal advance
        if kw['excluded_paths']:
            advance = 100
        return previous_walker(roots, **kw)
    monkeypatch.setattr(S, 'stamp', stamp)
    monkeypatch.setattr(S, '_parallel_used_bytes', scan)
    scans.clear()
    observed = {}
    assert S._historical_storage_measure(policy, identity, sample, timeout=10, observations=observed) is not None
    # The oldest was renewed before the active walk. The second expired during it.
    assert [batch for batch, excluded, _ in scans if not excluded] == [(str(runs[0]),), (str(runs[1]),)]
    assert not observed[str(runs[1])]['reused']


def test_restore_staging_invalidates_storage_even_when_other_files_shrink(historical_runs):
    from trottertracks.rpe_preparation_retention import verified_bundle

    molecule, runs, active, sample, policy, identity, report, scans = historical_runs
    old_file = active/'previous'
    old_file.write_bytes(b'old'*16384)
    S._historical_storage_measure(policy, identity, sample, timeout=10, observations={})
    scans.clear()
    archive_cache = runs[0]/'distributed/artifacts'
    with verified_bundle('0'*64, archive_cache) as (staged, target):
        old_file.unlink()
        staged.write_bytes(b'new'*16384)
        os.link(staged, target)
    result, _ = S._historical_storage_measure(policy, identity, sample, timeout=10, observations={})
    assert scans[0] == ((str(runs[0]),), (), False)
    assert result == S._parallel_used_bytes([molecule], timeout=10, excluded_paths=(), observations={})
