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
              allowed=96, base=2, accepting=True, limit=96, checks=96, peaks=None, priority=False, trend=None, screen=None):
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
                      feedback=dict(live_headroom_ready=rows, resource_host=host, q3_priority=priority, screen_cost_peaks=screen),
                      storage=dict(accepting_new_jobs=accepting), **{P.PHASED_Q3: True})
        resources = dict(allocation_bounds_complete=True, allowed_cpu_count=allowed,
                         machine_mem_total_bytes=350*G, machine_mem_available_bytes=int(free*G),
                         pbs_part_base_memory_bytes=base*G, observed_live_cpu_cores=cpu,
                         clock=dict(monotonic=2, clock_id='node:boot'))
        permits = P.unified_offer(profile, report, [*active, *samples], resources, deque(trend or [(1, int(free*G))]),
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


def test_selector_gate_and_two_fitting_q3_without_stealing_preparation_slots(replay):
    from run_rpe_hchain_round import q3_launch_priority
    rows = demand(Q, Q, Q, COLD)
    for row in rows:
        row.update(seconds=7604)
    rows[0]['retry'] = dict(free_bytes=100*G, occupied=0)
    rows.insert(0, dict(job='prep', seconds=5, age=0, cpu=1, **{'class': 'preparation:audit'}))
    front = dict(PR_DF=dict(reason='SELECTING_READY_HEAD', ready_heads=2))
    assert q3_launch_priority(front, 64, 64)
    assert not q3_launch_priority(front, 63, 64)
    assert not q3_launch_priority(front, 64, 65)
    assert not q3_launch_priority(dict(front, PF=dict(reason='INPUT_WAITING')), 100, 64)
    assert not q3_launch_priority(dict(PR_DF=dict(reason='SELECTING_READY_HEAD', ready_heads=0)), 100, 64)
    assert not q3_launch_priority({}, 100, 64)
    assert replay(rows, free=32)[0]['jobs'][0] == 'prep'
    assert replay(rows, free=32, priority=True)[0]['jobs'] == ['q1', 'q2', 'prep']
    assert replay(rows, free=32, priority=True, limit=1)[0]['jobs'] == ['q1']
    assert replay(rows, free=32, priority=True, checks=0)[0]['jobs'] == ['prep']
    assert replay(rows, free=40, priority=True, active=[owner(7, 'checking')])[0]['jobs'][:2] == ['q1','prep']
    active = [owner(7, 'checking'), owner(8, 'checking')]
    assert replay(rows, free=48, priority=True, active=active)[0]['jobs'][0] == 'prep'
    assert replay(rows, free=48, priority=True, accepting=False)[0]['jobs'] == []


def test_pacing_preserves_reserved_memory_and_reverts_on_growth(replay):
    rows = [dict(job=str(i), age=0, seconds=1, cpu=1, **{'class': 'preparation:audit'}) for i in range(20)]
    trend = [(i, 80*G) for i in range(-4, 2)]
    live, _ = replay(rows, free=80, trend=trend)
    assert live['offer_bounds']['ramp_extra'] == 2
    assert live['launch_window'] == len(live['jobs']) == 5
    assert live['guard_bytes'] == 8*G and live['offer_bounds']['memory_window'] == 9
    pending = dict(slots=5, resource_report=dict(pbs_live_headroom=live))
    outlier = dict(state='RUNNING', resource_class=Q, current_rss_bytes=G)
    price = dict(state='RUNNING', resource_class='preparation:compile:price', current_rss_bytes=2*G)
    for change in (dict(free=79), dict(active=[outlier]), dict(pending=pending),
                   dict(allowed=48, base=148), dict(accepting=False)):
        result, _ = replay(rows, trend=trend, **dict({'free': 80}, **change))
        assert len(result['jobs']) <= 3
    # Large outstanding compile growth consumes the physical increment.
    result, _ = replay(rows, trend=trend, free=80, active=[price],
                       peaks={price['resource_class']: dict(peak_pss_bytes=40*G)})
    assert result['unseen_compile_bytes'] == 60*G
    assert 'ramp_extra' not in result['offer_bounds']


def test_saturated_previous_wave_can_only_add_one_funded_check(replay):
    active = [owner(0, 'checking')]
    trend = [(i, 21*G) for i in range(-4, 2)]
    live, _ = replay(active=active, priority=True, trend=trend)
    assert live['jobs'] == ['q0'] and live['wait'] is None
    credit = P.LiveSelectionBudget.from_offer(live)
    assert credit.admissions == credit.cpu == credit.total_preflights == 1
    assert credit.fit(COLD, 1, True) is None and credit.fit(Q, 1, False) is None
    assert credit.fit(Q, 1, True) == 1
    for change in (dict(free=20), dict(priority=False), dict(checks=1), dict(limit=1),
                   dict(accepting=False), dict(samples=()), dict(cpu=96),
                   dict(pending=dict(slots=1, resource_report=dict(pbs_live_headroom=live)))):
        assert not replay(active=active, trend=trend, **dict({'priority':True}, **change))[0]['jobs']


def test_q3_ranking_uses_successful_same_class_times_only_when_stocked(replay):
    sample = dict(SAMPLE)
    for elapsed in (None, -1, float('nan'), 58, 60, 62, 64):
        P.record_q3_duration(sample, elapsed)
    assert 'q3_median_seconds' not in sample
    P.record_q3_duration(sample, 7604)
    assert sample['q3_median_seconds'] == 62
    rows = [dict(job='prep', seconds=120, age=0, cpu=1, **{'class':'preparation:audit'}),
            dict(demand(Q)[0], seconds=7604)]
    owners = [owner(1, 'checking'), owner(2, 'checking')]
    def first(priority, evidence=sample):
        return replay(rows, priority=priority, free=48, active=owners, samples=[evidence])[0]['jobs'][0]
    assert first(True) == 'q0' and first(False) == 'prep'
    assert first(True, dict(sample, resource_class=OTHER)) == 'prep'
    assert first(True, dict(sample, terminal_success=False)) == 'prep'
    assert P.rank_seconds(dict(rows[1], q3_seconds=100), 7604, {Q:62}) == 100
    for _ in range(20):
        P.record_q3_duration(sample, 90)
    assert len(sample['q3_durations']) == 15 and sample['q3_median_seconds'] == 90


def test_faster_ramp_does_not_displace_waiting_q3_checks(replay):
    rows = [dict(job=f'p{i}', seconds=1, cpu=1, age=500, **{'class':'preparation:audit'}) for i in range(10)]
    rows += demand(*([COLD]*10))
    trend = [(i, 88*G) for i in range(-4, 2)]
    before, _ = replay(rows, free=88, samples=())
    after, _ = replay(rows, free=88, samples=(), priority=True, trend=trend)
    assert after['jobs'][:2] == ['q0', 'q1']
    assert after[P.LIVE_SELECTION_BUDGET]['preflights'] == before[P.LIVE_SELECTION_BUDGET]['preflights'] == 7
    active = [owner(i, kind=COLD) for i in range(5)]
    assert len(replay(rows, samples=(), free=88, active=active)[1]) == 3
    assert len(replay(rows, samples=(), free=88, active=active, trend=trend, priority=True)[1]) == 5


def test_parallel_cost_charges_unseen_growth_and_yields_to_normal_work(replay):
    cost = dict(job='screen', cpu=1, age=0, parallel_terminal=True,
                **{'class':'preparation:determination'})
    peaks = {'screen': 72*G, 'owner': 60*G}
    live, _ = replay([cost], free=120, screen=peaks)
    assert live['cost_screen_jobs'] == live['jobs'] == ['screen']
    # The last parallel owner can still drain after the controller switches
    # to final selection and no longer marks new work as background.
    live, _ = replay([dict(cost, parallel_terminal=False)], free=120, screen=peaks)
    assert live['jobs'] == ['screen']
    live, _ = replay([cost,dict(cost,job='owner')], free=120, screen=peaks)
    assert len(live['cost_screen_jobs']) == 1
    live, _ = replay([cost], free=60, screen=peaks)
    assert not live['jobs']
    active = dict(resource_class=cost['class'],state='RUNNING',job_id='owner',current_pss_bytes=G)
    live, _ = replay([cost], free=120, screen=peaks, active=[active])
    assert live['cost_screen_owners'] == ['owner'] and not live['jobs']
    live, _ = replay([cost,*demand(Q)], free=120, screen=peaks)
    assert live['jobs'] == ['q0']


def test_pending_cost_offer_reserves_future_peak_before_next_response(replay):
    cost = dict(job='screen', cpu=1, age=0, parallel_terminal=True,
                **{'class':'preparation:determination'})
    first, _ = replay([cost], free=120, screen={'screen':96*G})
    assert first['jobs'] == ['screen']
    # New feedback may no longer carry the original queue. The reservation
    # must come from the offer that is still awaiting its assignment reply.
    pending = dict(slots=1, resource_report=dict(pbs_live_headroom=first))
    ordinary = [dict(job=str(i),cpu=1,age=0,**{'class':'preparation:compile'}) for i in range(3)]
    second, _ = replay(ordinary, free=120, pending=pending)
    assert second['compile_memory_bytes'] <= 16*G
    assert len(second['jobs']) <= 1
    after, _ = replay(ordinary, free=120)
    assert len(after['jobs']) > 1
