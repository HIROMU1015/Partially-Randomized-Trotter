"""Synthetic replay of phased PBS offers. No adapter or scientific input."""
from collections import deque
from copy import deepcopy
import json

import pytest

from trottertracks import rpe_local_audit_pilot as P

G = P.GIB
Q = 'q3:count_dp:PR_DF:view:adapter:1:26:4'
OTHER = Q.replace('count_dp', 'finite_support')
COLD = Q.replace('adapter', 'new')
SAMPLE = dict(resource_class=Q, state='TRANSFERRED', terminal_success=True, terminal_samples=20,
              peak_rss_bytes=G//2, peak_pss_charge_bytes=G//4, max_wall_seconds=12)


def demand(*classes):
    return [dict(job=f'q{i}', age=i, seconds=1, cpu=1,
                 **{'class': kind, P.PHASED_Q3: True, P.BALANCED_Q3_ORDER: True})
            for i, kind in enumerate(classes)]


def owner(i, phase='ready', kind=Q):
    return dict(state='STARTING', resource_class=kind, attempt_id=str(i), **{P.PHASED_Q3: phase})


@pytest.fixture
def replay(monkeypatch):
    def offer(rows=None, *, samples=(SAMPLE,), active=(), free=21, host='node', cpu=0, pending=None,
              allowed=96, base=2, accepting=True, limit=96, checks=96, peaks=None):
        part = 175 if allowed == 48 else 350
        binding = dict(job_id='fixture', allocation_dir='/pbs/fixture', memory_bytes=part*G)
        monkeypatch.setenv('PBS_JOBID', binding['job_id'])
        monkeypatch.setenv('RPE_PBS_Q3_ALLOCATION_DIR', binding['allocation_dir'])
        monkeypatch.setenv(P.ALLOCATION_MEMORY_ENV, json.dumps(dict(binding, memory_bytes=350*G,
                                                                    part_memory_bytes=part*G)))
        policy = dict(resource_limits=dict(cpu_count=allowed, shared_node_cpu_count=96))
        profile = dict(host_id='local', slot_policy=policy, **{P.UNIFIED: True, P.PBS_POLICY: binding})
        rows = demand(Q, Q, Q, COLD) if rows is None else rows
        report = dict(limits=dict(explicit_max_slots=limit), readiness_headroom_limit=checks,
                      feedback=dict(live_headroom_ready=rows, resource_host=host),
                      storage=dict(accepting_new_jobs=accepting), **{P.PHASED_Q3: True})
        resources = dict(allocation_bounds_complete=True, allowed_cpu_count=allowed,
                         machine_mem_total_bytes=350*G, machine_mem_available_bytes=int(free*G),
                         pbs_part_base_memory_bytes=base*G, observed_live_cpu_cores=cpu,
                         clock=dict(monotonic=2, clock_id='node:boot'))
        permits = P.unified_offer(profile, report, [*active, *samples], resources, deque([(1, int(free*G))]),
                                  peaks or {}, pending_poll=pending)
        live = report['pbs_live_headroom']
        assert report['capacity'] == len(active) + report['slots']
        assert len(live['jobs']) == report['slots'] == sum(report['admitted_task_class_slots'].values())
        return live, permits
    return offer


def test_same_order_exact_class_and_poll_replay(replay):
    rows = demand(Q, OTHER, COLD, Q)
    original = deepcopy(rows)
    samples = (SAMPLE, dict(SAMPLE, resource_class=OTHER, peak_pss_charge_bytes=G))
    before, _ = replay(rows, samples=samples, host='different')
    live, _ = replay(rows, samples=samples)
    assert rows == original and before['jobs'] == ['q0'] and live['jobs'] == ['q0', 'q1']
    assert live['offer_bounds']['extra_q3_bytes'] == 3*G//2
    assert live['launch_window'] == before['launch_window'] == 1
    assert live['launch_unit_bytes'] == live['guard_bytes'] == 8*G
    for _ in range(2):
        budget = P.LiveSelectionBudget.from_offer(live)
        assert budget.fit(Q, 1, True) == 1
        budget.charge(1, True, kind=Q)
        assert budget.fit(COLD, 1, True) is None and budget.fit(OTHER, 1, False) is None
        assert budget.fit(OTHER, 1, True) == 1
        budget.charge(1, True, kind=OTHER)
        assert budget.total_preflights == budget.cpu == budget.admissions == 0
        pending = dict(slots=2, resource_report=dict(pbs_live_headroom=live))
        again, permits = replay(rows, samples=samples, pending=pending)
        assert not permits and not again['jobs'] and again['poll_reserved_cpu'] == 2
    bad = deepcopy(pending)
    bad['resource_report']['pbs_live_headroom'][P.LIVE_SELECTION_BUDGET]['measured_preflights'] = {Q: -1}
    held, permits = replay(pending=bad, active=[owner(1)])
    assert not permits and not held['jobs'] and held['poll_reserved_cpu'] == 96
    assert replay(demand(Q, COLD, OTHER), samples=samples)[0]['jobs'] == ['q0']


@pytest.mark.parametrize('change', [dict(terminal_samples=19), dict(terminal_success=False),
    dict(peak_pss_charge_bytes=None), dict(peak_pss_charge_bytes=0), dict(peak_rss_bytes=0),
    dict(peak_rss_bytes=4*G), dict(resource_class='q3:count_dp'), dict(resource_class=COLD)])
def test_uncertain_class_stays_ordinary_without_disabling_others(replay, change):
    samples = (dict(SAMPLE, **change), dict(SAMPLE, resource_class=OTHER))
    assert replay(demand(OTHER, Q, 'q3:cold'), samples=samples, peaks={Q: SAMPLE})[0]['jobs'] == ['q0']
    assert replay(demand(Q, OTHER, 'q3:cold'), samples=samples)[0]['jobs'] == ['q0', 'q1']


def test_check_limits_and_recheck_before_actual_start(replay):
    rows = demand(Q, Q, COLD)
    for change in (dict(cpu=95), dict(limit=1), dict(checks=1), dict(free=16.5)):
        assert replay(rows, **change)[0]['jobs'] == ['q0']
    rows[1]['retry'] = dict(free_bytes=20*G, occupied=0)
    assert replay(rows)[0]['jobs'] == ['q0']
    owners = [owner(0), owner(1)]
    assert replay(active=owners)[1] == ['0', '1']
    for change in (dict(cpu=95), dict(free=16.5), dict(host='foreign'), dict(samples=())):
        assert replay(active=owners, **change)[1] == ['0']
    assert replay(active=owners, accepting=False)[1] == []
    assert not replay(active=owners, free=7)[1]
    assert not replay(active=[owner(0, 'checking')])[0]['jobs']
    assert not replay(active=[owner(0, 'permitted'), owner(1, 'checking')])[0]['jobs']
    assert replay(active=[owner(0, 'permitted'), owner(1)])[1] == ['1']
    assert not replay(active=[owner(0, 'permitted'), owner(1)], free=16.5)[1]


def test_physical_compile_growth_and_missing_pss_restrict_reselection(replay):
    compile_job = dict(resource_class='preparation:compile:unknown', state='RUNNING', current_rss_bytes=2*G)
    live, _ = replay(active=[compile_job], free=27)
    assert live['unseen_compile_bytes'] == 16*G and live['compile_memory_bytes'] == 3*G
    assert live['jobs'] == ['q0', 'q1', 'q2']
    budget = P.LiveSelectionBudget.from_offer(live)
    assert budget.preflights == 0 and budget.measured_preflights == {Q: 3}
    assert budget.fit(COLD, 1, True) is None and budget.fit('preparation:compile:unknown', 1, False) is None
    assert replay(active=[compile_job], free=26)[0]['jobs'] == ['q0', 'q1']
    active = [compile_job, owner(0), owner(1), owner(2)]
    assert replay(active=active, free=27)[1] == ['0', '1', '2']
    assert replay(active=active, free=26)[1] == ['0']  # only the original cold ramp


def test_two_parts_keep_independent_margins_during_simultaneous_growth(replay):
    for part in range(2):
        live, _ = replay(allowed=48, base=154, free=42)
        assert live['part_free_bytes'] == 21*G and live['jobs'] == ['q0', 'q1']
        assert 2*(live['guard_bytes']*2 + live['offer_bounds']['extra_q3_bytes']) <= 42*G
        owners = [owner(f'{part}-0'), owner(f'{part}-1')]
        assert len(replay(allowed=48, base=154, active=owners, free=42)[1]) == 2
        # The node shrinks while the part estimates are still stale.
        assert replay(allowed=48, base=154, free=32)[0]['jobs'] == ['q0']
        assert len(replay(allowed=48, base=154, active=owners, free=32)[1]) == 1
        assert len(replay(allowed=48, base=159, active=owners, free=42)[1]) == 1
        assert not replay(allowed=48, base=159, active=owners, free=7)[1]
        assert not replay(allowed=48, base=154, cpu=96, free=42)[0]['jobs']


def test_one_live_outlier_changes_only_its_own_price(replay):
    samples = (SAMPLE, dict(SAMPLE, resource_class=OTHER))
    burst = dict(state='RUNNING', resource_class=Q, current_rss_bytes=2*G)
    assert replay(demand(OTHER, Q, COLD), samples=samples, active=[burst])[0]['jobs'] == ['q0']
    assert replay(demand(Q, OTHER, COLD), samples=samples, active=[burst])[0]['jobs'] == ['q0', 'q1']
    assert not replay(active=[burst], free=7)[0]['jobs']
