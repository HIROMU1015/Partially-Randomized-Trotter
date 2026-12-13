"""Opt-in RomuTail pilot that trades audit reservations for measured headroom."""
from collections import Counter, deque
from contextlib import suppress
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
from statistics import median
import subprocess
import sys
import time

from . import rpe_q3_resources as Resources
from . import rpe_pbs_attempt_control as PBS
from .rpe_pbs_attempt_control import IDENTITY, group_has_live_members

POLICY = 'local_audit_pilot_until'
PBS_POLICY = 'pbs_audit_pilot_allocation'
LIVE_HEADROOM = 'pbs_audit_live_headroom'
UNIFIED = 'pbs_live_headroom_scheduling'
UNIFIED_ENV = 'RPE_PBS_LIVE_HEADROOM_SCHEDULING'
ALLOCATION_MEMORY_ENV = 'RPE_PBS_MEMORY_ALLOCATION'
LIVE_RETRY = 'pbs_live_memory_retry'
LIVE_LAUNCH = 'pbs_live_memory_launch'
PHASED_Q3 = 'pbs_phased_q3_launch'
BALANCED_Q3_ORDER = 'balanced_q3_order'
Q3_PRIORITY_TARGET = 2
LIVE_SELECTION_BUDGET = 'selection_budget'
Q3_READY = 'Q3_READY_FOR_EXECUTE.json'
Q3_PERMIT = 'Q3_EXECUTE_PERMIT.json'
LIVE_BATCH_UNTIL = 'pbs_audit_live_batch_until'
READINESS_PREFETCH = 'pbs_audit_readiness_prefetch'
ASSIGNED = 'local_audit_memory_pilot'
NORMAL_RETRY = 'local_audit_normal_retry'
ENDED = 'local_audit_pressure_exit'
STALLED = 'PBS_PRICE_AUDIT_STALLED'
PRICE_PROGRESS = 'HCHAIN_PRICE_PROGRESS.jsonl'
PRICE_PROGRESS_ENV = 'RPE_HCHAIN_PRICE_PROGRESS'
MEMORY_FAILURE_STOP = 'PBS_AUDIT_MEMORY_FAILURE_STOP.json'
BODY_LOG = 'PREPARATION_BODY.log'
REQUEUE = 'LOCAL_AUDIT_PILOT_REQUEUED'
TAG = 'RPE_LOCAL_AUDIT_PILOT_ATTEMPT'
AUDIT = 'PREPARATION:audit'
GIB = 2**30
PBS_MEMORY_FLOOR = 8 * GIB
MONITOR_INTERVAL = .5
LAUNCH_TREND_SECONDS = 5
LAUNCH_FAST_WINDOW_SECONDS = 2
PRESSURE_TARGET_SECONDS = 3
PRESSURE_RECHECK_SECONDS = 2
MEMORY_TREND_SECONDS = 60
MEMORY_TREND_INTERVAL = 2
MEMORY_ADMISSION_SECONDS = 30
MEMORY_EMERGENCY_FLOOR = PBS_MEMORY_FLOOR + 3 * GIB
MEMORY_ADMISSION_FLOOR = MEMORY_EMERGENCY_FLOOR + GIB
COLD_COMPILE_MEMORY = 16 * GIB
PRICE_AUDIT_SAMPLE_INTERVAL = 10
PRICE_AUDIT_IDLE_SECONDS = 15 * 60
PRICE_AUDIT_IDLE_CPU_CORES = .01


def revocable_audit(row):
    """Whether the queued audit can use the existing pressure retry path."""
    request = row['request']
    preparation = request.get('preparation') or {}
    return (row['method'] == AUDIT and preparation.get('provider') == 'HCHAIN_SCOPED'
            and not preparation.get('supersedes_preparation')
            and request.get('original_contract', {}).get('automatic_retry') is not False
            and not row.get('detail', {}).get(NORMAL_RETRY))


def headroom(resources):
    total = resources.get('allowed_memory_bytes')
    available = [resources[k] for k in ('machine_mem_available_bytes', 'remaining_group_memory_bytes')
                 if type(resources.get(k)) is int]
    if resources.get('allocation_bounds_complete') is not True or not total or not available:
        return None
    return min(available), max(2 * GIB, math.ceil(total / 10))


def offer(profile, report, peaks, jobs, resources, *, now):
    """Add one launch at a time once ordinary measured packing is full."""
    until = profile.get(POLICY, 0)
    if profile.get(PBS_POLICY):
        offer_pbs(profile, report, peaks, jobs, resources, until=until, now=now)
        return
    if (type(until) not in (float, int) or not now < until or profile.get('host_id') != 'local'
            or profile.get('pbs') or os.environ.get('PBS_JOBID')
            or report['slots'] or report['stage'] not in ('MEASURED_TASK_HEADROOM',
                                                         'DECLARED_OR_MEASURED_TASK_HEADROOM')
            or not (report.get('storage') or {}).get('accepting_new_jobs', True)):
        return
    boundary = headroom(resources)
    if boundary is None:
        return
    free, floor = boundary
    occupied = [job for job in jobs if job['state'] in Resources.OCCUPIED]
    used_cpus = sum(max(1, job.get('dp_workers') or 1, job.get('observed_cpu_cores') or 0) for job in occupied)
    spare_cpus = (resources.get('allowed_cpu_count') or 0) - used_cpus
    feedback = report.get('feedback') or {}
    classes = {}
    for kind in feedback.get('ready_task_class_order', ()):
        sample = peaks.get(kind, {})
        memory = sample.get('peak_pss_charge_bytes') or sample.get('peak_pss_bytes')
        seconds = sample.get('max_wall_seconds')
        forecast = (feedback.get('ready_task_class_seconds_upper') or {}).get(kind, 0)
        if (kind.startswith('preparation:audit:HCHAIN_SCOPED:') and memory and seconds
                and seconds <= 60 and forecast <= 90 and (sample.get('dp_workers') or 1) <= spare_cpus
                and free >= floor + GIB + 2 * memory):
            classes[kind] = 1
    if classes:
        report.update(slots=1, capacity=max(report['capacity'], report['occupied'] + 1),
                      admitted_task_classes=list(classes), admitted_task_class_slots=classes,
                      **{ASSIGNED: until})


def pbs_binding(profile):
    binding = profile.get(PBS_POLICY)
    if (isinstance(binding, dict) and binding.get('job_id') == os.environ.get('PBS_JOBID')
            and binding.get('allocation_dir') == os.environ.get('RPE_PBS_Q3_ALLOCATION_DIR')
            and binding.get('job_id') and binding.get('allocation_dir')
            and type(binding.get('memory_bytes')) is int and binding['memory_bytes'] > 0):
        return binding
    return None


def pbs_headroom(binding, resources, *, include_deficit=False):
    """Use the physical free space, net of memory outside the PBS grant."""
    total = resources.get('machine_mem_total_bytes')
    free = resources.get('machine_mem_available_bytes')
    group = resources.get('remaining_group_memory_bytes')
    if resources.get('allocation_bounds_complete') is not True or not total or free is None:
        return group if include_deficit and type(group) is int else None
    available = free - max(0, total - binding['memory_bytes'])
    if type(group) is int:
        available = min(available, group)
    return available if include_deficit else max(0, available)


def allocation_memory(binding):
    """Use the actual single-node grant carried by the owning PBS launcher."""
    try:
        actual = json.loads(os.environ.get(ALLOCATION_MEMORY_ENV, 'null'))
        if (isinstance(actual, dict)
                and all(actual.get(key) == binding[key] for key in ('job_id', 'allocation_dir'))
                and type(actual.get('memory_bytes')) is int
                and actual['memory_bytes'] >= binding['memory_bytes']
                and actual.get('part_memory_bytes') == binding['memory_bytes']):
            return actual, 'VERIFIED_PBS_ALLOCATION'
    except (KeyError, ValueError, TypeError):
        pass
    return binding, 'PBS_BINDING_FALLBACK'


def memory_trend(history, now, available):
    """Keep one observation per interval, independent of worker poll speed."""
    if history and now < history[-1][0]:
        history.clear()
    while history and now-history[0][0] > MEMORY_TREND_SECONDS:
        history.popleft()
    if not history or now-history[-1][0] >= MEMORY_TREND_INTERVAL:
        history.append((now, available))
    return history


def sustained_memory_loss(points):
    # Separate non-overlapping intervals make an isolated jump one vote.
    if not points:
        return 0
    end, after = points[-1]
    rates = []
    for start, before in reversed(points):
        elapsed = end-start
        if elapsed < MEMORY_TREND_INTERVAL:
            continue
        if elapsed > 2*MEMORY_TREND_INTERVAL or points[-1][0]-start > MEMORY_TREND_SECONDS:
            break
        rates.append((before-after)/elapsed)
        end, after = start, before
    if len(rates) < 3 or (recent := median(rates[:3])) <= 0:
        return 0
    return max(recent, median(rates))


def emergency_memory_loss(available, rate):
    horizon = PBS.STOP_GRACE_SECONDS + 1 + MONITOR_INTERVAL
    projected = PBS_MEMORY_FLOOR + math.ceil(rate*horizon)
    threshold = max(MEMORY_EMERGENCY_FLOOR, projected)
    if available <= MEMORY_EMERGENCY_FLOOR:
        return threshold, 'MEMORY_EMERGENCY_BOUNDARY'
    if available <= projected:
        return threshold, 'MEMORY_EMERGENCY_PROJECTED'
    return threshold, None


def admission_memory_guard(rate):
    return PBS_MEMORY_FLOOR + math.ceil(rate*MEMORY_ADMISSION_SECONDS)


def launch_trend_sampled(points):
    if not points or points[-1][0]-points[0][0] < LAUNCH_TREND_SECONDS:
        return False
    cutoff = points[-1][0]-LAUNCH_TREND_SECONDS
    return all(end-start <= LAUNCH_FAST_WINDOW_SECONDS
               for (start, _), (end, _) in zip(points, points[1:]) if end >= cutoff)


def needed_headroom(points):
    """Convert a single owned launch's measured RSS growth into a margin."""
    deltas = [(max(0, old-new), end-start) for (start,old),(end,new) in zip(points, points[1:])
              if end > start]
    if not deltas:
        return PBS_MEMORY_FLOOR
    rate = max(drop / elapsed for drop, elapsed in deltas)
    jump = max(drop for drop, _ in deltas)
    return PBS_MEMORY_FLOOR + math.ceil(jump + rate*(PBS.STOP_GRACE_SECONDS+1+MONITOR_INTERVAL))


def live_headroom_offer(profile, report, jobs, resources, history, *, peaks=None):
    """Offer revocable audits using observed PBS headroom and its trend."""
    binding = pbs_binding(profile)
    if profile.get(LIVE_HEADROOM) is not True or not binding or profile.get('host_id') != 'local':
        return
    allocation, scope = allocation_memory(binding)
    free = pbs_headroom(allocation, resources)
    clock = resources.get('clock') or {}
    if free is None or 'monotonic' not in clock:
        history.clear()
        return
    now = clock['monotonic']
    if history and now <= history[-1][0]:
        history.clear()
    history.append((now, free))
    while history and now - history[0][0] > 65:
        history.popleft()
    guard = admission_memory_guard(sustained_memory_loss(history))
    if (len(history) < 2 or free <= max(guard, MEMORY_ADMISSION_FLOOR) or report.get('slots')
            or not (report.get('storage') or {}).get('accepting_new_jobs', True)):
        return
    occupied = [job for job in jobs if job['state'] in Resources.OCCUPIED]
    cpus = resources.get('allowed_cpu_count') or 0
    slots_left = (profile.get('slot_policy') or {}).get('max_slots', cpus) - len(occupied)
    if slots_left < 1:
        return
    if any(job.get('pressure_audit') and job['state'] != 'RUNNING' for job in occupied):
        return
    spare = cpus - sum(max(1, job.get('dp_workers') or 1, job.get('observed_cpu_cores') or 0)
                       for job in occupied)
    feedback = report.get('feedback') or {}
    ready_count = feedback.get('ready_jobs_now', 0)
    if not ready_count:
        return
    declared = feedback.get('declared_task_class_resources') or {}
    seconds = feedback.get('ready_task_class_seconds_upper') or {}
    order = feedback.get('ready_task_class_order') or ()
    until = profile.get(LIVE_BATCH_UNTIL)
    batch_enabled = type(until) is int and type(clock.get('epoch')) in (int, float) and clock['epoch'] < until
    ready = Counter(feedback.get('audit_revocable_ready_classes',
                                 order[:ready_count] if batch_enabled else order))
    widths = {kind: max(2, (declared.get(kind) or {}).get('cpu') or 0) for kind in ready
              if kind.startswith('preparation:audit:HCHAIN_SCOPED:')}
    classes = sorted((kind for kind, width in widths.items() if spare >= width),
                     key=lambda kind: seconds.get(kind) or math.inf)
    if not classes:
        return
    slots = 1
    quotas = dict.fromkeys(classes, 1)
    if batch_enabled:
        measured = [kind for kind in classes if (peaks or {}).get(kind, {}).get('terminal_samples', 0) >= 2]
        if measured:
            # Scale the wave by the node's observed recovery margin. A recent
            # steep decrease shrinks the wave even before the next audit starts.
            remaining = min(4, slots_left, max(1, free // guard))
            quotas = {}
            for kind in measured:
                count = min(remaining, ready[kind], int(spare // widths[kind]))
                if count:
                    quotas[kind] = count
                    remaining -= count
                    spare -= count * widths[kind]
                if not remaining:
                    break
            slots = sum(quotas.values())
    report.update(slots=slots, capacity=max(report['capacity'], report['occupied']+slots),
                  admitted_task_classes=list(quotas), admitted_task_class_slots=quotas,
                  pbs_audit_pressure=dict(free_bytes=free, guard_bytes=guard, offered_slots=slots, memory_scope=scope,
                                          admission='live_headroom', batch_enabled=batch_enabled), **{ASSIGNED: True})


def unified_binding(profile):
    independent = os.environ.get('RPE_PBS_INDEPENDENT_PREPARATION') == '1'
    enabled = profile.get(UNIFIED) is True or (independent and os.environ.get(UNIFIED_ENV) == '1')
    if profile.get('host_id') != 'local' or not enabled:
        return None
    if binding := pbs_binding(profile):
        return binding
    allocation = os.environ.get('RPE_PBS_Q3_ALLOCATION_DIR')
    job = os.environ.get('PBS_JOBID')
    memory = ((profile.get('slot_policy') or {}).get('resource_limits') or {}).get('memory_bytes')
    if independent and allocation and job and type(memory) is int and memory > 0:
        return dict(allocation_dir=allocation, job_id=job, memory_bytes=memory)
    return None


def audit_prefetch_enabled(profile):
    return profile.get(READINESS_PREFETCH) is True or unified_binding(profile) is not None


def retry_fits(retry, free, occupied, guard):
    """A stopped task needs a genuine improvement over its last launch."""
    return not retry or free >= retry['free_bytes']+guard or occupied < retry['occupied']


def request_allows_pressure_stop(request, contract=None):
    return all(isinstance(scope, dict) and scope.get('automatic_retry') is not False
               and scope.get('one_shot') is not True
               for scope in (request, request.get('original_contract') or {}, contract or {}))


@dataclass
class LiveSelectionBudget:
    cpu: float
    launches: int
    preflights: int
    admissions: int
    measured_cpu: dict
    signal_launches: int = 0
    signal_classes: tuple[str, ...] = ()
    compile_launches: int = 0
    compile_classes: tuple[str, ...] = ()
    preflight_replacements: int = 0
    compile_memory: int | None = None
    compile_memory_by_class: dict | None = None
    measured_preflights: dict | None = None

    @property
    def total_preflights(self):
        return self.preflights + sum((self.measured_preflights or {}).values())

    def check_slots(self, kind, launches):
        return (self.preflights + (self.measured_preflights or {}).get(kind, 0)
                + min(self.preflight_replacements, launches))

    @classmethod
    def from_offer(cls, offer):
        values = offer.get(LIVE_SELECTION_BUDGET)
        if not isinstance(values, dict):
            return None
        cpu, launches, preflights, admissions, measured = (
            values.get(key) for key in ('cpu', 'launches', 'preflights', 'admissions', 'measured_cpu'))
        signal_launches = values.get('signal_launches', 0)
        signal_classes = values.get('signal_classes', ())
        compile_launches = values.get('compile_launches', 0)
        compile_classes = values.get('compile_classes', ())
        preflight_replacements = values.get('preflight_replacements', 0)
        compile_memory = values.get('compile_memory_bytes')
        class_memory = values.get('compile_memory_by_class', {})
        checks = values.get('measured_preflights', {})
        if (type(cpu) not in (int, float) or not math.isfinite(cpu) or cpu < 0
                or any(type(value) is not int or value < 0 for value in
                       (launches, preflights, admissions, signal_launches, compile_launches, preflight_replacements))
                or preflight_replacements > launches
                or not isinstance(checks, dict)
                or any(not detailed_q3_class(k) or type(n) is not int or n <= 0 for k, n in checks.items())
                or (checks and preflights + sum(checks.values()) > admissions)
                or not isinstance(measured, dict)
                or any(type(value) not in (int, float) or not math.isfinite(value) or value < 1
                       for value in measured.values())
                or not isinstance(signal_classes, (tuple, list))
                or (signal_launches and not signal_classes)
                or any(not is_hchain_signal_class(kind) for kind in signal_classes)
                or not isinstance(compile_classes, (tuple, list))
                or (compile_launches and not compile_classes)
                or any(not is_measured_light_launch_class(kind) for kind in compile_classes)
                or (compile_memory is not None and (type(compile_memory) is not int or compile_memory < 0))
                or not isinstance(class_memory, dict)
                or any(not is_compile(kind) or type(size) is not int or size <= 0 for kind, size in class_memory.items())):
            return None
        return cls(cpu, launches + signal_launches + compile_launches, preflights, admissions, measured,
                   signal_launches, tuple(signal_classes), compile_launches, tuple(compile_classes),
                   preflight_replacements, compile_memory, class_memory, dict(checks))

    def fit(self, kind, declared_cpu, phased):
        launches = self.launches - self.signal_launches - self.compile_launches
        if phased:
            slots = self.check_slots(kind, launches)
        elif kind in self.signal_classes:
            slots = launches + self.signal_launches
        elif kind in self.compile_classes:
            slots = launches + self.compile_launches
        else:
            slots = launches
        if not self.admissions or not slots:
            return None
        if not phased and is_compile(kind) and self.compile_memory is not None:
            if self.memory_for(kind) > self.compile_memory:
                return None
        cpu = 1 if phased else self.measured_cpu.get(kind, declared_cpu)
        return cpu if type(cpu) in (int, float) and 0 < cpu <= self.cpu else None

    def shortfall(self, kind, declared_cpu, phased):
        """Name the budget that made fit() reject this row."""
        launches = self.launches - self.signal_launches - self.compile_launches
        if phased:
            if not self.check_slots(kind, launches):
                return 'PREFLIGHT_BUDGET'
        elif not launches + (self.signal_launches if kind in self.signal_classes else
                             self.compile_launches if kind in self.compile_classes else 0):
            return 'LAUNCH_WINDOW'
        if not phased and is_compile(kind) and self.compile_memory is not None:
            if self.memory_for(kind) > self.compile_memory:
                return 'COMPILE_MEMORY'
        return 'CPU'

    def memory_for(self, kind):
        return (self.compile_memory_by_class or {}).get(kind, math.inf)

    def charge(self, cpu, phased, *, kind=None):
        self.cpu -= cpu
        self.admissions -= 1
        if phased and self.measured_preflights and self.measured_preflights.get(kind):
            self.measured_preflights[kind] -= 1
        elif phased and self.preflights:
            self.preflights -= 1
        else:
            self.launches -= 1
            if phased:
                self.preflight_replacements -= 1
            elif self.signal_launches and kind in self.signal_classes:
                self.signal_launches -= 1
            elif self.compile_launches and kind in self.compile_classes:
                self.compile_launches -= 1
        if not phased and is_compile(kind) and self.compile_memory is not None:
            self.compile_memory -= self.memory_for(kind)


def is_hchain_signal_class(kind):
    return isinstance(kind, str) and kind.startswith('preparation:signal:HCHAIN_SCOPED:')


def is_compile(kind):
    return isinstance(kind, str) and (kind == 'preparation:compile' or kind.startswith('preparation:compile:'))


def compile_memory_room(binding, resources, occupied, peaks, kinds, declared, *, free, guard, pending):
    """Charge owned bytes once and reserve the rest of each compile's peak."""
    active = []
    live = {}
    resident_total = 0
    for job in occupied:
        pss = job.get('current_pss_bytes') or 0
        resident = pss or job.get('current_rss_bytes') or 0
        resident_total += resident
        kind = job.get('resource_class')
        if is_compile(kind):
            kinds.add(kind)
            active.append((kind, pss, resident))
            if pss and job['state'] == 'RUNNING':
                live[kind] = max(live.get(kind, 0), pss, job.get('peak_pss_bytes') or 0)
    bounds = {}
    for kind in kinds:
        sample = peaks.get(kind) or {}
        prior = sample.get('peak_pss_charge_bytes') or sample.get('peak_pss_bytes') or sample.get('peak_rss_bytes') or 0
        observed = max(live.get(kind, 0), prior)
        explicit = (declared.get(kind) or {}).get('explicit_memory_bytes') or 0
        bounds[kind] = max(explicit, math.ceil(1.5*observed) if observed else COLD_COMPILE_MEMORY)
    # Physical free already includes the resident bytes. Without visible
    # PSS, keep the full launch charge on the physical side.
    unseen = sum(max(0, bounds[kind]-pss) for kind, pss, _ in active)
    lane_used = resident_total + sum(max(0, bounds[kind]-resident) for kind, _, resident in active)
    lane_free = binding['memory_bytes'] - resources.get('pbs_part_base_memory_bytes', 2*GIB) - lane_used
    return max(0, min(lane_free, free-unseen) - guard - pending), bounds, lane_free, unseen


def is_hchain_compile_class(kind):
    # A detailed compile class carries its workload family, shape, axis mode
    # and four scale bands. A runtime-only class is too broad for extra starts.
    return (isinstance(kind, str) and kind.startswith('preparation:compile:HCHAIN_SCOPED:')
            and kind.count(':') >= 13)


def is_measured_light_launch_class(kind):
    """Classes the class-restricted measured launch channel may carry."""
    return is_hchain_compile_class(kind) or (isinstance(kind, str) and kind.startswith('q3:')) \
        or is_hchain_audit_class(kind)


def short_signal_samples(jobs, demand):
    """Use the worker's successful local terminal summaries for ready classes."""
    wanted = {row['class'] for row in demand if is_hchain_signal_class(row['class']) and not row.get('retry')}
    if not wanted:
        return {}
    measured = {}
    for job in jobs:
        kind = job.get('resource_class')
        if kind not in wanted or job['state'] != 'TRANSFERRED' or job.get('terminal_success') is not True:
            continue
        samples = job.get('terminal_samples', 0)
        wall, peak = job.get('max_wall_seconds', 0), job.get('peak_rss_bytes', 0)
        charge = max(peak, job.get('peak_pss_charge_bytes', 0))
        if samples >= 2 and 0 < wall < PBS.STOP_GRACE_SECONDS and 0 < peak <= charge <= PBS_MEMORY_FLOOR:
            measured[kind] = max(measured.get(kind, 0), samples)
    return measured


def measured_light_compile_resources(jobs, demand, declared, *, pending_classes=()):
    wanted = {row['class'] for row in demand if is_hchain_compile_class(row['class'])}
    wanted.update(pending_classes)
    wanted.update(job.get('resource_class') for job in jobs if job['state'] in Resources.OCCUPIED)
    measured = {}
    cpu = {}
    for job in jobs:
        kind = job.get('resource_class')
        if (kind not in wanted or not is_hchain_compile_class(kind) or job['state'] != 'TRANSFERRED'
                or job.get('terminal_success') is not True
                or job.get('measured_compile_samples', 0) < 5):
            continue
        rss = job.get('peak_rss_bytes', 0)
        charge = max(rss, job.get('peak_pss_charge_bytes', 0))
        # Keep the existing light-class qualification. Use its measured
        # bound only while a launch has not become visible in live usage.
        explicit = (declared.get(kind) or {}).get('explicit_memory_bytes', 0)
        if 0 < rss and 3 * charge <= 2 * PBS_MEMORY_FLOOR and explicit <= PBS_MEMORY_FLOOR:
            measured[kind] = math.ceil(max(measured.get(kind, 0), 1.5 * charge, explicit))
            cpu_samples = job.get('measured_compile_cpu_samples', 0)
            cpu_total = job.get('measured_compile_cpu_total', 0)
            if (cpu_samples >= 5 and type(cpu_total) in (int, float)
                    and math.isfinite(cpu_total) and cpu_total > 0):
                # Use completed averages for this exact local class, with
                # the same margin as measured Q3 CPU demand.
                cpu[kind] = max(cpu.get(kind, 1.), 1.25 * (cpu_total / cpu_samples))
    return measured, cpu


# Completed same-node samples of one Q3 class before its own peak, rather
# than the whole node-wide pressure margin, sizes each of its launches.
MEASURED_LAUNCH_SAMPLES = 20
MEASURED_LAUNCH_MARGIN = 1.5


def is_hchain_audit_class(kind):
    return isinstance(kind, str) and kind.startswith('preparation:audit:HCHAIN_SCOPED:')


def detailed_q3_class(kind):
    # measured_resource_class includes method, view, adapter, workers and shot shape.
    if not isinstance(kind, str) or not kind.startswith(('q3:count_dp:', 'q3:finite_support:')):
        return False
    fields = kind.split(':')
    return len(fields) == 8 and all(fields)


def measured_q3_launch_bounds(jobs, *, phased_bounds=None):
    bounds = {}
    for job in jobs:
        kind = job.get('resource_class') or ''
        q3 = kind.startswith('q3:')
        # H-chain audits are short local checks measured like Q3. On H2
        # (2026-12-10) about 80% of ready work was such audits with about
        # 1 GB peaks over 350+ samples, yet each kept every launch at the
        # 27 GB node guard and only about 4 launches were offered at a time.
        if (job['state'] != 'TRANSFERRED' or job.get('terminal_success') is not True
                or not (q3 or is_hchain_audit_class(kind))
                or type(job.get('terminal_samples')) is not int
                or job['terminal_samples'] < MEASURED_LAUNCH_SAMPLES):
            continue
        rss, pss = job.get('peak_rss_bytes', 0), job.get('peak_pss_charge_bytes', 0)
        if not all(type(size) is int and 0 <= size < 2**63 for size in (rss, pss)):
            continue
        charge = max(rss, pss)
        # An audit keeps the light-class qualification used for compiles.
        if charge > 0 and (q3 or 3 * charge <= 2 * PBS_MEMORY_FLOOR):
            bounds[kind] = max(bounds.get(kind, 0), math.ceil(MEASURED_LAUNCH_MARGIN*charge))
            if phased_bounds is not None and rss and pss and detailed_q3_class(kind):
                phased_bounds[kind] = bounds[kind]
    return bounds


def measured_launch_unit(launch_guard, bounds, classes):
    """Per-launch memory charge when every class in play has a measured bound.

    One unmeasured class keeps the full launch guard for every launch, and
    a measured bound never charges more than that guard.
    """
    unit = max((bounds.get(kind, launch_guard) for kind in classes), default=launch_guard)
    return max(1, min(launch_guard, unit))


def measured_compile_room(free, guard, launch_guard, starting, preflight, general_slots, bounds, classes):
    unseen = sum(bounds.get(job.get('resource_class'), launch_guard) for job in starting)
    # Dry-checks and ordinary starts can still turn into a full launch.
    unseen += launch_guard * (len(preflight) + general_slots)
    return max(0, (free-guard-unseen)//max(bounds[kind] for kind in classes))


def record_q3_duration(summary, seconds):
    """Bound the same-host sample in the existing class summary."""
    if type(seconds) in (int, float) and 0 < seconds < math.inf:
        values = summary.get('q3_durations') or []
        if not isinstance(values, list) or not all(type(t) in (int, float) and 0 < t < math.inf
                                                  for t in values[-14:]):
            values = []
        values = summary['q3_durations'] = values[-14:] + [seconds]
        if len(values) >= 5:
            summary['q3_median_seconds'] = median(values)


def rank_seconds(row, fallback, medians):
    estimate = row.get('q3_seconds') or row.get('seconds') or fallback
    measured = medians.get(row['class'])
    if measured and (not estimate or estimate > 4 * measured or measured > 4 * estimate):
        return measured
    return estimate


def prioritize_q3(rows, needed, selection, free, count, guard):
    """Take only the shortfall, using the actual residual budget after each yield."""
    promoted = set()
    for row in rows:
        if len(promoted) >= needed or selection.cpu < 1:
            break
        if (not row['class'].startswith('q3:') or row.get('parallel_terminal')
                or not retry_fits(row.get('retry'), free, count, guard)):
            continue
        phased = row.get(PHASED_Q3)
        if not selection.admissions:
            # The caller can still consider one measured overflow check.
            if phased and selection.preflights:
                yield row
                return
            continue
        if selection.fit(row['class'], row['cpu'], phased) is not None:
            promoted.add(row['job'])
            yield row
    for row in rows:
        if row['job'] not in promoted:
            yield row


def unified_offer(profile, report, jobs, resources, history, peaks, *, pending_poll=None):
    """Replace the reservation offer with a single measured admission decision."""
    occupied = [job for job in jobs if job['state'] in Resources.OCCUPIED]
    count = len(occupied)
    binding = unified_binding(profile)
    allocation, scope = allocation_memory(binding) if binding else (None, None)
    free = pbs_headroom(allocation, resources) if allocation else None
    clock = resources.get('clock') or {}
    now = clock.get('monotonic')
    if now is None or free is None or (history and now < history[-1][0]):
        history.clear()
    if now is not None and free is not None:
        if not history or now > history[-1][0]:
            history.append((now, free))
        while history and now-history[0][0] > 65:
            history.popleft()
    # Node-wide free memory can look flat when an older task frees memory
    # as a new one grows. Also account for measured growth of early starts.
    early = [job for job in occupied if 'startup_rss_growth_bytes' in job]
    points = list(history)
    paced = binding is not None and 'pbs_part_base_memory_bytes' in resources
    early_growth = sum(job['startup_rss_growth_bytes'] for job in early
                       if not (paced and is_compile(job.get('resource_class'))))
    guard = max(admission_memory_guard(sustained_memory_loss(points)), PBS_MEMORY_FLOOR+early_growth)
    cpus = resources.get('allowed_cpu_count') or 0
    measured_cpu = resources.get('observed_live_cpu_cores')
    demand = report['feedback'].get('live_headroom_ready', ())
    pending_slots = pending_poll['slots'] if pending_poll else 0
    pending_budget = (LiveSelectionBudget.from_offer(pending_poll['resource_report'].get('pbs_live_headroom'))
                      if pending_slots else None)
    priority = report['feedback'].get('q3_priority') is True
    needed = 0
    if priority:
        active_q3 = sum((job.get('resource_class') or '').startswith('q3:') for job in occupied)
        reserved_q3 = min(pending_slots, pending_budget.total_preflights) if pending_budget else 0
        needed = max(0, Q3_PRIORITY_TARGET - active_q3 - reserved_q3)
    compile_memory, class_memory, lane_free, unseen_compile = None, {}, None, 0
    pending_compile_bytes = (pending_budget.compile_memory or 0) if pending_budget else 0
    declared = report['feedback'].get('declared_task_class_resources') or {}
    screen_peaks = report['feedback'].get('screen_cost_peaks') or {}
    cost_jobs, cost_owners = [], []
    if paced and free is not None:
        # Determination runs in the generic lane, but its compilation may
        # grow long after startup. Reserve the peak not yet visible in PSS.
        # A pending poll can complete during this measurement. Its offered
        # jobs are not in occupied yet, even if queue feedback has changed.
        growth = (pending_poll['resource_report']['pbs_live_headroom'].get('cost_screen_bytes', 0)
                  if pending_slots else 0)
        if screen_peaks or growth:
            for job in occupied:
                owner = job.get('job_id')
                if owner in screen_peaks:
                    cost_owners.append(owner)
                    growth += max(0, screen_peaks[owner] - (job.get('current_pss_bytes') or 0))
            free = max(0, free - growth)
            binding = dict(binding, memory_bytes=binding['memory_bytes'] - growth)
        compile_memory, class_memory, lane_free, unseen_compile = compile_memory_room(
            binding, resources, occupied, peaks, {row['class'] for row in demand if is_compile(row['class'])},
            declared, free=free, guard=guard, pending=pending_compile_bytes)
        free = max(0, min(lane_free, free))
    compile_bounds, compile_cpu = {}, {}
    if measured_cpu is not None and (profile.get('slot_policy') or {}).get('dynamic_cold_compile_backfill', True):
        compile_bounds, compile_cpu = measured_light_compile_resources(
            jobs, demand, declared,
            pending_classes=pending_budget.compile_classes if pending_budget else ())
    compile_classes = {row['class'] for row in demand if row['class'] in compile_bounds}
    preflight = [job for job in occupied if job.get(PHASED_Q3) in ('checking', 'ready')]
    starting = [job for job in occupied
                if (job.get(PHASED_Q3) not in ('checking', 'ready')
                    and job['state'] in ('ASSIGNED', 'STARTING'))
                or (job['state'] == 'RUNNING' and job.get('launch_observed') is False)]
    account = starting + early if measured_cpu is not None else (
        job for job in occupied if job.get(PHASED_Q3) not in ('checking', 'ready'))
    unseen_cpu = 0
    for job in account:
        kind = job.get('resource_class')
        expected = compile_cpu.get(kind)
        if expected is None:
            expected = Resources._class_cpu_charge(peaks.get(kind) or job, cpus)
        # Charge only the part of a starting task's CPU demand that the
        # current node observation has not already seen. A task's complete
        # CPU window takes several seconds; its rate since the last baseline
        # is already part of the node-wide measurement. On H4 (2026-12-10)
        # waves of about 35 such starts were charged a full core each on top
        # of the node measurement, and offers stopped at about 60% CPU.
        observed = Resources.seen_cpu_cores(job) if measured_cpu is not None else 0
        unseen_cpu += max(0, expected-observed)
    used_cpu = (measured_cpu or 0) + unseen_cpu
    if measured_cpu is None:
        used_cpu += sum(job[PHASED_Q3] == 'checking' for job in preflight)
    remaining_cpu = cpus-used_cpu
    cpu_accounting = dict(allowed_cpu=cpus, observed_cpu=measured_cpu, unseen_start_cpu=unseen_cpu)
    node_cpus = Resources.shared_node_cpus(profile)
    if measured_cpu is not None and node_cpus is not None and node_cpus > cpus:
        # A static share of a node shared with other package lanes. The
        # node-wide measurement includes the siblings' tasks; charging all of
        # it to this share stopped both H8 lanes at about half of the node
        # (2026-12-10). Bound the share by this lane's own tasks and the node
        # by the node-wide measurement.
        own_cpu = sum(Resources.seen_cpu_cores(job) for job in occupied)
        remaining_cpu = min(cpus-own_cpu-unseen_cpu, node_cpus-measured_cpu-unseen_cpu)
        cpu_accounting.update(shared_node_cpus=node_cpus, own_observed_cpu=own_cpu)
    cpu_accounting['initial_available_cpu'] = remaining_cpu
    memory_window = 0
    launch_guard = launch_unit = None
    measured_launch_sizing = (profile.get('slot_policy') or {}).get('measured_q3_launch_sizing', True) is not False
    # The worker filters terminal summaries and capacity feedback by physical
    # host. Never qualify a check from peer peaks or an unbound summary.
    host = Resources.physical_resource_host(clock)
    local_checks = (paced and scope == 'VERIFIED_PBS_ALLOCATION' and not pending_slots
                    and measured_cpu is not None and report.get(PHASED_Q3) is True
                    and host and host == report['feedback'].get('resource_host'))
    check_bounds = {} if local_checks else None
    launch_bounds = (measured_q3_launch_bounds(jobs, phased_bounds=check_bounds) | compile_bounds
                     if measured_launch_sizing else {})
    launch_classes = ({job.get('resource_class') for job in starting+preflight}
                      | {row['class'] for row in demand})
    if free is not None and free > max(guard, MEMORY_ADMISSION_FLOOR):
        launch_guard = guard
        if measured_launch_sizing:
            # Every launch still in flight or offerable belongs to a class
            # with many completed samples on this node. Charge each its
            # measured peak with margin; the node-wide margin stays reserved.
            launch_unit = measured_launch_unit(launch_guard, launch_bounds, launch_classes)
        else:
            launch_unit = launch_guard
        memory_window = max(1, (free-launch_guard)//launch_unit)
        if measured_launch_sizing and pending_budget is not None:
            # An outstanding offer may carry such a channel; keep its bounds.
            for kind in pending_budget.compile_classes:
                if kind in launch_bounds:
                    compile_bounds.setdefault(kind, launch_bounds[kind])
        if measured_launch_sizing and measured_cpu is not None and launch_unit >= launch_guard:
            # One unmeasured class in play keeps every ordinary launch at the
            # full guard. Ready rows of measured classes need not wait behind
            # it: give them the class-restricted measured channel, charged at
            # their own bound under the full pressure margin. On H2
            # (2026-12-10) about a fifth of offers stopped at 13-16 launches
            # with 331 GiB free and 31 measured audits ready.
            phased = {row['class'] for row in demand if row.get(PHASED_Q3)}
            for row in demand:
                kind = row['class']
                if kind in launch_bounds and kind not in compile_bounds and kind not in phased:
                    compile_bounds[kind] = launch_bounds[kind]
                    compile_classes.add(kind)
    observed_wave = sum(1 for job in occupied if job.get('launch_observed') is True
                        and job.get('recent_live_launch') is True and 'startup_rss_growth_bytes' not in job)
    measured_launches = launch_unit is not None and launch_unit < launch_guard
    # Grow the initial batch sublinearly with spare memory. Increase it as
    # recent starts become visible; keep all unfinished launches in the same
    # window even when they were assigned by separate polls. Launches of
    # measured classes need not wait for their growth to be seen again.
    launch_window = (memory_window if measured_launches else
                     min(memory_window, math.isqrt(memory_window)+observed_wave))
    sampled = measured_cpu is not None and launch_trend_sampled(points)
    if sampled:
        # A densely observed wave can refill more of the same current
        # headroom. Early starts count only after their growth was measured
        # and included in task_guard above.
        observed_starts = observed_wave + len(early)
        launch_window = max(launch_window, min(memory_window, math.isqrt(memory_window*(1+observed_starts))))
    # Relax only the observation ramp. Never enlarge the memory window or
    # reuse an outstanding poll. A recent loss or a live underestimate
    # immediately removes the increment, without interrupting any owner.
    original_window = launch_window
    stable = (sampled and paced and scope == 'VERIFIED_PBS_ALLOCATION' and not pending_slots
            and memory_window and guard == PBS_MEMORY_FLOOR
            and points[-1][1] >= points[-2][1]
            and not any(max(j.get('current_rss_bytes') or 0, j.get('current_pss_bytes') or 0)
                        > launch_bounds.get(j.get('resource_class'), guard) for j in occupied))
    if stable and launch_window < memory_window:
        share = pbs_headroom(allocation, resources) * binding['memory_bytes'] // allocation['memory_bytes']
        funded = min(compile_memory, share - guard - unseen_compile) // guard - len(preflight)
        if any(row.get(PHASED_Q3) and retry_fits(row.get('retry'), free, count, guard)
               for row in demand):
            # Ordinary and phased starts share the outer admission limit.
            # Accelerate existing permits without taking new checks away
            # from a mixed wave to start additional preparation instead.
            ready_permits = sum(job[PHASED_Q3] == 'ready' for job in preflight)
            funded = min(funded, len(starting) + ready_permits)
        launch_window = max(launch_window, min(launch_window + 2, memory_window, funded))
    budget = max(0, launch_window-len(starting))
    # A signal burst can finish before the ordinary launch observation and
    # never contribute to observed_wave. Let confirmed short signals expand
    # their own window within the same live CPU and memory bounds.
    short_signals = short_signal_samples(jobs, demand) if measured_cpu is not None else {}
    signal_window = min(memory_window, launch_window + sum(n-1 for n in short_signals.values()))
    signal_budget = max(0, signal_window-len(starting)) - budget
    maximum = report['limits'].get('explicit_max_slots')
    remaining_slots = max(0, maximum-count) if type(maximum) is int else len(demand)
    # New work in both phases shares this outer memory bound. A permit for
    # an existing dry-check converts one owner and does not add to the total.
    admission_budget = max(0, memory_window-len(starting)-len(preflight))
    preflight_budget = max(0, report.get('readiness_headroom_limit', cpus)-len(preflight))
    reserved_launches = reserved_cpu = 0
    available_before_poll = remaining_cpu
    pacing_reservations = 0
    if pending_slots:
        # The controller may still claim up to the launch/CPU budget it saw.
        # Reserve it until its reply is reconciled into the local owner list.
        if pending_budget is None:
            reserved_launches = pacing_reservations = memory_window
            reserved_cpu = max(0, remaining_cpu)
            budget = signal_budget = admission_budget = preflight_budget = 0
        else:
            reserved_launches = min(pending_budget.launches, pending_slots)
            pacing_reservations = reserved_launches
            reserved_cpu = pending_budget.cpu
            if not reserved_launches:
                # The outstanding poll can claim only phased dry-checks,
                # which cost one CPU each in LiveSelectionBudget.fit().
                reserved_cpu = min(reserved_cpu, pending_slots, pending_budget.total_preflights,
                                   pending_budget.admissions)
            if (memory_window and pending_budget.compile_launches
                    and all(kind in compile_bounds for kind in pending_budget.compile_classes)):
                # The offer can be reselected. Take the worst combination of
                # ordinary launches and the heaviest eligible light class.
                ordinary = min(reserved_launches, pending_budget.launches-pending_budget.compile_launches)
                compile_bytes = (reserved_launches-ordinary)*max(compile_bounds[kind]
                                                                 for kind in pending_budget.compile_classes)
                equivalent = ordinary + (compile_bytes+launch_guard-1)//launch_guard
                pending_checks = min(pending_slots, pending_budget.total_preflights)
                if len(starting)+len(preflight)+pending_checks+equivalent <= memory_window:
                    pacing_reservations = min(reserved_launches, equivalent)
            signal_budget = max(0, signal_budget - max(0, pacing_reservations - budget))
            budget = max(0, budget - pacing_reservations)
            admission_budget = max(0, admission_budget - min(pending_budget.admissions, pending_slots))
            pending_preflights = pending_budget.total_preflights + pending_budget.preflight_replacements
            preflight_budget = max(0, preflight_budget - min(pending_preflights, pending_slots))
        remaining_cpu -= reserved_cpu
    # These owners are already charged in the outer memory window. Only
    # completed same-class measurements can relax the inner cold-start ramp.
    measured_fits = len(starting)+len(preflight)+pacing_reservations <= memory_window
    measured_budget = (max(0, memory_window-len(starting)-pacing_reservations) if measured_fits else 0)
    low_memory_q3 = {
        job['resource_class'] for job in jobs if job['state'] == 'TRANSFERRED'
        and job.get('terminal_success') is True and (job.get('resource_class') or '').startswith('q3:')
        and type(job.get('terminal_samples')) is int and job['terminal_samples'] >= 5
        and type(job.get('peak_rss_bytes', 0)) is int and type(job.get('peak_pss_charge_bytes', 0)) is int
        and job.get('max_wall_seconds', 0) > 0
        and 0 < max(job.get('peak_rss_bytes', 0), job.get('peak_pss_charge_bytes', 0))
                * max(1, launch_window) <= PBS_MEMORY_FLOOR
    } if measured_cpu is not None else set()
    # Reserve the full ordinary window in the lane. Independently reserve
    # physical growth after price and compile, using only bound Q3 owners.
    # One extra check per window limits simultaneous unobserved growth.
    lane_spare = physical_spare = 0
    if check_bounds and memory_window and launch_unit == guard:
        lane_spare = free - guard - memory_window * guard
        growth_room = compile_memory
        if binding['memory_bytes'] < allocation['memory_bytes']:
            # Two parts can observe the same free bytes before either
            # launches. Only spend this part's share on an expansion.
            share = pbs_headroom(allocation, resources) * binding['memory_bytes'] // allocation['memory_bytes']
            lane_spare = min(lane_spare, share - guard - memory_window * guard)
            growth_room = min(growth_room, share - guard - unseen_compile)
        if lane_spare > 0:
            for job in occupied:
                kind = job.get('resource_class')
                if kind in check_bounds and max(job.get('current_rss_bytes') or 0,
                                                job.get('current_pss_bytes') or 0) > check_bounds[kind]:
                    del check_bounds[kind]  # a live outlier invalidates only its own class
            physical_spare = growth_room - sum(
                min(guard, check_bounds.get(j.get('resource_class'), guard)) for j in starting + preflight)
    overflow = (lane_spare > 0 and physical_spare >= 0
                and len(starting) + len(preflight) == memory_window + 1
                and any(check_bounds.get(j['resource_class'], guard) <= lane_spare for j in preflight))
    if overflow:
        # A fully funded extra check must not disable ordinary measured
        # permits merely because the old owner-count test sees one more.
        measured_budget = max(0, memory_window - len(starting))
    measured_permits = waiting_startup = waiting_poll = 0
    permits = []
    reason = 'LIVE_HEADROOM_READY'
    if len(history) < 2 or not memory_window:
        reason = 'LIVE_MEMORY_HEADROOM_WAIT'
    elif not report.get('storage', {}).get('accepting_new_jobs', True):
        reason = 'STORAGE_RESERVATION_WAIT'
    quota = Counter()
    chosen = []
    selection_budget = {}
    compile_budget = 0
    extra_compile_launches = 0
    mixed_compile_expansion = False
    if reason == 'LIVE_HEADROOM_READY':
        # Owners which finished their dry-check go first. Reserving a permit
        # counts as a scientific start until the ordinary RSS observation.
        for job in preflight:
            if job[PHASED_Q3] != 'ready':
                continue
            cpu = Resources._class_cpu_charge(peaks.get(job['resource_class']) or job, cpus)
            measured = job['resource_class'] in low_memory_q3
            extra = not budget and measured and measured_budget > 0
            # Recompute from fresh owners, samples and CPU. Convert only
            # the last check beyond a full ordinary window, never a poll.
            if (overflow and len(starting) + len(permits) == memory_window
                    and check_bounds.get(job['resource_class'], guard) <= lane_spare):
                extra = True
            if (not budget and not extra) or cpu > remaining_cpu:
                launches = len(starting)+len(permits)
                could_start = (launches < launch_window or measured
                    and len(starting)+len(preflight) <= memory_window and launches < memory_window)
                if could_start and cpu <= available_before_poll and (reserved_launches or reserved_cpu):
                    waiting_poll += 1
                elif not could_start:
                    waiting_startup += 1
                continue
            permits.append(job['attempt_id'])
            if extra:
                measured_permits += 1
                signal_budget = max(0, signal_budget-1)
            budget = max(0, budget-1)
            measured_budget = max(0, measured_budget-1)
            remaining_cpu -= cpu
            available_before_poll -= cpu
        light_count = sum(row['class'] in compile_classes for row in demand)
        compile_budget = min(light_count,
                             max(0, admission_budget-budget-signal_budget))
        if compile_classes and not pending_slots:
            # Charge generic starts and ongoing preflights at their existing
            # conservative bound, including dry-checks offered in this wave.
            # Measured compiles can use the remaining launch headroom.
            dry_checks = sum(bool(row.get(PHASED_Q3)) and retry_fits(row.get('retry'), free, count, guard)
                             for row in demand)
            other_count = sum(not row.get(PHASED_Q3) and row['class'] not in compile_classes
                              for row in demand)
            reserve = min(needed, dry_checks, preflight_budget, admission_budget, remaining_slots,
                          max(0, int(remaining_cpu)))
            general_slots = min(admission_budget-reserve, budget+signal_budget, other_count)
            new_preflights = min(preflight_budget, dry_checks, admission_budget-general_slots)
            light_room = min(light_count, measured_compile_room(
                free, guard, launch_guard, starting, preflight, general_slots+new_preflights,
                compile_bounds, compile_classes))
            if light_room > compile_budget:
                budget = min(budget, general_slots)
                signal_budget = min(signal_budget, general_slots-budget)
                preflight_budget = new_preflights
                compile_budget = light_room
                admission_budget = general_slots+compile_budget+preflight_budget
                mixed_compile_expansion = bool(preflight_budget)
        # A saturated ordinary wave may have arrived in the previous poll.
        # Its measured +1 check remains possible, with the very same lane,
        # class, retry, CPU and physical checks as a single combined offer.
        check_only = (needed and stable and not admission_budget and preflight_budget
                      and len(starting) + len(preflight) == memory_window
                      and lane_spare > 0 and physical_spare > 0)
        if not demand:
            reason = 'NO_READY_DEMAND'
        elif (not admission_budget and not check_only) or (
                not budget and not signal_budget and not compile_budget
                and not (preflight_budget and any(row.get(PHASED_Q3) for row in demand))):
            reason = 'LIVE_STARTUP_OBSERVATION_WAIT'
        elif not remaining_slots:
            reason = 'EXECUTOR_SLOT_LIMIT'
        elif remaining_cpu < 1:
            reason = 'CPU_CAPACITY_WAIT'
        elif not any(retry_fits(row.get('retry'), free, count, guard) for row in demand):
            reason = 'LIVE_RETRY_HEADROOM_WAIT'
    # Which bound shaped this offer. Free slots that stay unoffered while
    # Q3 work waits can then be attributed without re-deriving the budgets.
    offer_bounds = dict(memory_window=memory_window, launch=budget, signal=signal_budget,
                        compile=compile_budget, preflight=preflight_budget, admission=admission_budget,
                        remaining_slots=remaining_slots)
    if launch_window > original_window:
        offer_bounds['ramp_extra'] = launch_window - original_window
    next_check = None
    offer_limit = dict(stop=reason)
    if reason == 'LIVE_HEADROOM_READY':
        measured_cpu_by_class = {kind: Resources._class_cpu_charge(sample, cpus)
                                 for kind, sample in peaks.items() if sample}
        measured_cpu_by_class.update(compile_cpu)
        selection = LiveSelectionBudget(remaining_cpu, budget + signal_budget + compile_budget, preflight_budget,
                                        admission_budget, measured_cpu_by_class, signal_budget, tuple(short_signals),
                                        compile_budget, tuple(sorted(compile_classes)),
                                        compile_memory=compile_memory, compile_memory_by_class=class_memory)
        initial_cpu = selection.cpu
        seconds_default = max((row.get('seconds') or 0 for row in demand), default=0)
        medians = {j['resource_class']: t for j in jobs
                   if j['state'] == 'TRANSFERRED' and j.get('terminal_success') is True
                   and type(t := j.get('q3_median_seconds')) in (float, int) and 0 < t < math.inf
                   and detailed_q3_class(j.get('resource_class'))} if priority else {}
        preferred = sorted(demand, key=lambda row: (
            (rank_seconds(row, seconds_default, medians) if priority else row.get('seconds') or seconds_default)
            - row['age'],
            peaks.get(row['class'], {}).get('peak_rss_bytes', 0)))
        # The controller already compares the next staged allocation of
        # each M. Keep that order within Q3 while sharing slots with other work.
        balanced = iter(row for row in demand if row.get(BALANCED_Q3_ORDER))
        signals = iter(row for row in demand if is_hchain_signal_class(row['class']))
        # Signal order also carries the controller's closest-Q3-input priority.
        preferred = [next(balanced) if row.get(BALANCED_Q3_ORDER) else
                     next(signals) if is_hchain_signal_class(row['class']) else row for row in preferred]
        if mixed_compile_expansion:
            # Keep one already-prioritized dry-check in the mixed wave when
            # the extra compile slots would otherwise spend the last CPU.
            first_check = next(row for row in preferred
                               if row.get(PHASED_Q3) and retry_fits(row.get('retry'), free, count, guard))
            preferred.remove(first_check)
            preferred.insert(0, first_check)
        # A terminal bound may only spend spare ordinary launch capacity.
        # Signal, preflight and compile credits are never screening slots.
        background = any(row.get('parallel_terminal') for row in preferred)
        if background:
            preferred.sort(key=lambda row: bool(row.get('parallel_terminal')))
        if needed:
            preferred = prioritize_q3(preferred, needed, selection, free, count, guard)
        ordinary_chosen = False
        # Never borrow from a regular memory wait or an outstanding offer.
        cost_room = ((compile_memory or 0) - guard if screen_peaks and not pending_slots
                     and all(row.get('parallel_terminal') or row['job'] in screen_peaks
                             for row in demand) else 0)
        stop, skipped = 'DEMAND_EXHAUSTED', Counter()
        for row in preferred:
            peak = screen_peaks.get(row['job'], 0)
            if (peak and peak > cost_room) or (cost_jobs and not peak and cost_room < guard):
                continue
            if row.get('parallel_terminal') and (
                    ordinary_chosen or selection.admissions <= 1 or selection.cpu < row['cpu'] + 1
                    or selection.launches - selection.compile_launches - selection.signal_launches <= 1
                    or (type(maximum) is int and remaining_slots - len(chosen) <= 1)):
                continue
            if len(chosen) >= remaining_slots:
                stop = 'EXECUTOR_SLOT_LIMIT'
                break
            if not selection.admissions:
                stop = 'ADMISSION_BUDGET'
                if (lane_spare > 0 and selection.cpu >= 1 and selection.preflights and row.get(PHASED_Q3)
                        and row['class'] in check_bounds and row['job'] not in chosen
                        and retry_fits(row.get('retry'), free, count, guard)):
                    next_check = row
                break
            phased = row.get(PHASED_Q3)
            cpu = selection.fit(row['class'], row['cpu'], phased)
            if cpu is None:
                skipped[selection.shortfall(row['class'], row['cpu'], phased)] += 1
                continue
            if not retry_fits(row.get('retry'), free, count, guard):
                skipped['RETRY_HEADROOM'] += 1
                continue
            quota[row['class']] += 1
            chosen.append(row['job'])
            if peak:
                cost_room -= peak
                cost_jobs.append(row['job'])
            elif screen_peaks:
                cost_room -= guard
            ordinary_chosen |= not row.get('parallel_terminal')
            selection.charge(cpu, phased, kind=row['class'])
        extra_compile_launches = compile_budget-selection.compile_launches
        extra_signal_launches = signal_budget-selection.signal_launches
        remaining_cpu = selection.cpu
        # Advertise just the launches and dry-checks selected for this
        # offer. A pending reply must protect them, including replacements
        # in the same envelope, without tying up unoffered launch slots.
        preflights_offered = preflight_budget-selection.preflights
        launches_offered = len(chosen)-preflights_offered-extra_compile_launches-extra_signal_launches
        selection_budget = dict(cpu=min(initial_cpu, math.ceil(initial_cpu-remaining_cpu)),
                                launches=launches_offered, preflights=preflights_offered,
                                admissions=len(chosen), measured_cpu=selection.measured_cpu)
        if compile_memory is not None:
            selection_budget.update(compile_memory_bytes=compile_memory-selection.compile_memory,
                                    compile_memory_by_class={kind: class_memory[kind] for kind in quota
                                                             if kind in class_memory})
        if report.get(PHASED_Q3) is True and launches_offered and selection.preflights:
            # If an ordinary launch is no longer claimable, its already
            # funded slot can admit a newly ready dry-check. Measured
            # compile and short-signal slots keep their class restrictions.
            selection_budget['preflight_replacements'] = min(launches_offered, selection.preflights)
        if extra_signal_launches:
            selection_budget.update(signal_launches=extra_signal_launches, signal_classes=selection.signal_classes)
        if extra_compile_launches:
            selection_budget.update(compile_launches=extra_compile_launches, compile_classes=selection.compile_classes)
        if not chosen:
            if check_only:
                reason = 'LIVE_STARTUP_OBSERVATION_WAIT'
            elif skipped['COMPILE_MEMORY']:
                reason = 'LIVE_COMPILE_MEMORY_WAIT'
            else:
                reason = ('LIVE_STARTUP_OBSERVATION_WAIT'
                          if not budget and not signal_budget and not compile_budget and not preflight_budget
                          else 'CPU_CAPACITY_WAIT')
        offer_limit = dict(stop=stop, **({'skipped': dict(skipped)} if skipped else {}))
    report.update(capacity=count+len(chosen), occupied=count, slots=len(chosen),
                  admitted_task_classes=list(quota), admitted_task_class_slots=dict(quota),
                  stage='PBS_LIVE_HEADROOM', reasons=[reason],
                  pbs_live_headroom=dict(jobs=chosen, free_bytes=free, guard_bytes=guard, occupied=count,
                                         **(dict(cost_screen_jobs=cost_jobs,
                                                 cost_screen_bytes=sum(screen_peaks[j] for j in cost_jobs))
                                            if cost_jobs else {}),
                                         **({'cost_screen_owners': cost_owners} if cost_owners else {}),
                                         memory_scope=scope, part_free_bytes=lane_free,
                                         compile_memory_bytes=compile_memory,
                                         poll_reserved_compile_bytes=pending_compile_bytes,
                                         unseen_compile_bytes=unseen_compile,
                                         launch_window=launch_window, pending_launches=len(starting),
                                         signal_launch_window=signal_window,
                                         extra_compile_launches=extra_compile_launches,
                                         early_observed_launches=len(early),
                                         preflight_pending=len(preflight), execute_permits=len(permits),
                                         measured_extra_permits=measured_permits,
                                         ready_q3_waiting_startup=waiting_startup, ready_q3_waiting_poll=waiting_poll,
                                         poll_reserved_launches=reserved_launches, poll_reserved_cpu=reserved_cpu,
                                         poll_startup_pacing_reservations=pacing_reservations,
                                         observed_cpu_cores=measured_cpu, available_cpu=remaining_cpu,
                                         cpu_accounting=dict(cpu_accounting, available_cpu=remaining_cpu),
                                         launch_guard_bytes=launch_guard, launch_unit_bytes=launch_unit,
                                         offer_bounds=offer_bounds, offer_limit=offer_limit,
                                         wait=None if chosen else reason,
                                         **({LIVE_SELECTION_BUDGET: selection_budget} if chosen else {})))
    report['memory_estimate_scope'] = 'OBSERVED_PBS_HEADROOM'
    # Finalize ordinary selection (including any dedicated price offer)
    # first. A pure dry-check wave cannot spend a launch or compile credit.
    if next_check and selection_budget['preflights'] == len(chosen):
        kind = next_check['class']
        cost = check_bounds[kind]
        # Keep generic slots whenever possible. If physical growth fits
        # only at measured prices, bind those slots to their exact classes
        # through controller re-selection and delayed poll reconciliation.
        checks = {}
        if physical_spare < len(chosen) * guard + cost:
            checks = {k: n for k, n in quota.items() if check_bounds.get(k, guard) < guard}
        generic = len(chosen) - sum(checks.values())
        required = generic * guard + sum(n * check_bounds[k] for k, n in checks.items())
        if cost <= lane_spare and required + cost <= physical_spare:
            checks[kind] = checks.get(kind, 0) + 1
            chosen.append(next_check['job'])
            quota[kind] += 1
            selection_budget.update(preflights=generic, measured_preflights=checks,
                                    cpu=selection_budget['cpu'] + 1, admissions=len(chosen))
            report.update(capacity=count + len(chosen), slots=len(chosen),
                          admitted_task_classes=list(quota), admitted_task_class_slots=dict(quota))
            live = report['pbs_live_headroom']
            if check_only:
                report['reasons'] = ['LIVE_HEADROOM_READY']
                live.update(wait=None, **{LIVE_SELECTION_BUDGET: selection_budget})
            live['available_cpu'] = live['cpu_accounting']['available_cpu'] = remaining_cpu - 1
            offer_bounds['extra_q3_bytes'] = cost
    report['limits'].update(memory_slots=None, cpu_slots=None)
    report['limits'].pop('memory_sample_headroom_factor', None)
    for key in ('isolated_resource_class', 'pbs_overlap_pilot', 'growth_bounded_backfill'):
        report.pop(key, None)
    return permits


def offer_pbs(profile, report, peaks, jobs, resources, *, until, now):
    """Pack measured pressure-revocable audits and probe one cold job at a time."""
    binding = pbs_binding(profile)
    if (not binding or type(until) is not int or until <= now or profile.get('host_id') != 'local'
            or report.get('slots') or not (report.get('storage') or {}).get('accepting_new_jobs', True)):
        return
    occupied = [job for job in jobs if job['state'] in Resources.OCCUPIED]
    policy = profile.get('slot_policy') or {}
    allocation, scope = allocation_memory(binding)
    free = pbs_headroom(allocation, resources)
    if free is None:
        return
    cpu = (resources.get('allowed_cpu_count') or 0)
    slots_left = min(policy.get('max_slots', math.floor(cpu)), math.floor(cpu)) - len(occupied)
    cpu -= sum(max(1, job.get('dp_workers') or 1, job.get('observed_cpu_cores') or 0) for job in occupied)

    def measured(kind):
        return (peaks.get(kind) or {}).get('terminal_samples', 0) >= 2

    def reservation(kind):
        peak = peaks.get(kind) or {}
        return max(policy.get('preparation_trial_memory_bytes', 0),
                   Resources.class_memory_reservation(peak) if peak.get('peak_rss_bytes') else GIB)

    clock = resources.get('clock') or {}
    now_mono = clock.get('monotonic', time.monotonic())
    grew = 0
    startup = 0
    pilots = 0
    cold_warming = False
    for job in occupied:
        points = [(point['monotonic'], point['bytes']) for point in job.get('pss_history', ())
                  if point.get('clock_id') == clock.get('clock_id')
                  and 0 <= now_mono-point['monotonic'] <= 65]
        grew += math.ceil(sustained_memory_loss([(t, -v) for t, v in points])*MEMORY_ADMISSION_SECONDS)
        if job.get('pressure_audit'):
            pilots += 1
            kind = job.get('resource_class')
            current = job.get('current_pss_charge_bytes') or job.get('current_rss_bytes') or 0
            startup += max(0, reservation(kind)-current)
            if (not measured(kind) and (job['state'] != 'RUNNING' or len(points) < 3
                    or points[-1][0]-points[0][0] < 8)):
                cold_warming = True
    if cpu < 1 or slots_left < 1:
        return

    guard = max(MEMORY_ADMISSION_FLOOR, PBS_MEMORY_FLOOR + grew)
    headroom = free-guard-startup
    feedback = report.get('feedback') or {}
    ready = Counter((feedback.get('ready_task_class_order') or ())[:feedback.get('ready_jobs_now', 0)])
    forecast = feedback.get('ready_task_class_seconds_upper') or {}
    decl = feedback.get('declared_task_class_resources') or {}
    candidates = sorted((seconds,kind) for kind in ready
                        if kind.startswith('preparation:audit:HCHAIN_SCOPED:')
                        and (seconds := Resources._positive(forecast.get(kind))))
    quotas = {}
    seconds = None
    for duration, kind in candidates:
        local = measured(kind)
        if not local and cold_warming:
            continue
        peak = peaks.get(kind) or {}
        declaration = decl.get(kind) or {}
        cpus = max(2, peak.get('dp_workers') or 1, declaration.get('cpu') or 1)
        memory = max(reservation(kind), declaration.get('memory_bytes') or 0)
        fits = min(ready[kind] if local else 1, slots_left,
                   math.floor(cpu/cpus), math.floor(headroom/memory))
        if fits < 1:
            continue
        quotas[kind] = fits
        seconds = duration if seconds is None else min(seconds, duration)
        cpu -= fits*cpus
        slots_left -= fits
        headroom -= fits*memory
        cold_warming = cold_warming or not local
    if not quotas:
        return
    slots = sum(quotas.values())
    report.update(slots=slots, capacity=max(report['capacity'], report['occupied'] + slots),
                  admitted_task_classes=list(quotas), admitted_task_class_slots=quotas,
                  pbs_audit_pressure=dict(free_bytes=free,guard_bytes=guard,seconds=seconds,active_pilots=pilots,
                                          offered_slots=slots,unmaterialized_bytes=startup,memory_scope=scope),
                  **{ASSIGNED: until})


def authorized(profile, assignment, *, owner=None):
    prep = assignment.get('request', {}).get('preparation') or {}
    if assignment.get(ASSIGNED) is not True or profile.get('host_id') != 'local':
        return False
    if assignment.get(UNIFIED) is True:
        if not unified_binding(profile) or not request_allows_pressure_stop(assignment['request']):
            return False
    elif assignment.get('method') != AUDIT or prep.get('stage') != 'audit' or prep.get('provider') != 'HCHAIN_SCOPED':
        return False
    if os.environ.get('PBS_JOBID'):
        binding = unified_binding(profile) or pbs_binding(profile)
        return bool(binding and owner and owner.get('pbs_job_id') == binding['job_id']
                    and owner.get('allocation_dir') == binding['allocation_dir']
                    and all(owner.get(k) == assignment.get(k) for k in IDENTITY))
    return owner is None and not profile.get('pbs')



def audit_memory_failure(attempt):
    """Recognize a fatal Rust allocator diagnostic from this attempt only."""
    try:
        with (attempt/BODY_LOG).open('rb') as log:
            info = os.fstat(log.fileno())
            # Let a provider that can return its own receipt do so first.
            if time.time()-info.st_mtime < 5:
                return None
            offset = max(0, info.st_size-8192)
            log.seek(offset)
            if offset:
                log.readline(8192)
            for line in log.read(8192).splitlines():
                if re.fullmatch(rb'memory allocation of [1-9][0-9]* bytes failed', line):
                    return line.decode('ascii')
    except OSError:
        pass
    return None


def memory_failure_stop_blocked(attempt):
    part = attempt.parents[2]
    return any(p.exists() for p in (
        attempt/'PREPARATION_RECEIPT.json', attempt/'OUTCOME.json',
        part/'STOP_REQUESTED.json', part.parents[1]/'STOP_REQUESTED.json'))


def interrupt_logged_pbs_memory_failure(attempt, assignment, profile, write_once):
    """Ask the owning supervisor to stop a pilot with a fatal allocator error."""
    request = attempt/PBS.REQUEST
    if (request.exists() or (attempt/PBS.INTERRUPTED).exists()
            or not (assignment.get(UNIFIED) is True or revocable_audit(assignment))
            or attempt.resolve() != attempt or not audit_memory_failure(attempt)):
        return
    owner = PBS.read(attempt/PBS.OWNER)
    if (not owner or not authorized(profile, assignment, owner=owner)
            or owner.get('clock_id') != PBS.stamp()['clock_id']
            or (attempt/'PROCESS_RETURN.json').exists() or memory_failure_stop_blocked(attempt)):
        return
    # Reuse the detached supervisor's private process-group stop. The two
    # links identify one request, so a competing ordinary STOP is never retried.
    marker = attempt/MEMORY_FAILURE_STOP
    try:
        write_once(marker, owner)
    except FileExistsError:
        if marker.is_symlink() or PBS.read(marker) != owner:
            return
    try:
        os.link(marker, request)
    except FileExistsError:
        pass


def completed_logged_pbs_memory_failure(attempt, assignment, profile, owner, receipt):
    """Prove a real failed adapter exit without rewriting its process receipt."""
    marker, request = attempt/MEMORY_FAILURE_STOP, attempt/PBS.REQUEST
    if (not owner or not authorized(profile, assignment, owner=owner)
            or not (assignment.get(UNIFIED) is True or revocable_audit(assignment))
            or owner.get('clock_id') != PBS.stamp()['clock_id']
            or memory_failure_stop_blocked(attempt) or not marker.is_file() or not request.is_file()
            or marker.is_symlink() or request.is_symlink() or not marker.samefile(request)
            or PBS.read(request) != owner or receipt.get('signal') not in (signal.SIGTERM, signal.SIGKILL)
            or receipt.get('automatic_retry') is not False):
        return None
    failure = audit_memory_failure(attempt)
    stopped = PBS.read(attempt/PBS.INTERRUPTED) or {}
    if (not failure or stopped.get('action') != 'SIGNAL_ADAPTER_GROUP'
            or any(stopped.get(k) != v for k, v in owner.items())
            or PBS.detached_child_remains(owner) or tagged_child_remains(assignment['attempt_id'])):
        return None
    proof = dict({key: assignment[key] for key in IDENTITY}, drained=True,
                 pbs_job_id=owner['pbs_job_id'], provider_memory_failure=failure)
    if assignment.get(UNIFIED) is True:
        proof['live_headroom'] = True
    return proof


def last_progress(path):
    try:
        with path.open('rb') as log:
            size = os.fstat(log.fileno()).st_size
            log.seek(max(0, size-4096))
            lines = log.read(4096).splitlines()
            return json.loads(lines[-1]) if lines else {}
    except FileNotFoundError:
        return {}


def pressure_result_pending(attempt, assignment=None):
    if any((attempt/name).exists() for name in ('PREPARATION_RECEIPT.json', 'OUTCOME.json',
                                               'API_RETURN.json', 'PROCESS_RETURN.json', PBS.REQUEST)):
        return True
    try:
        stages = last_progress(attempt/'JOB_STAGES.jsonl')
        if (stages.get('event') == 'PREPARATION_BODY_END' and stages.get('returncode') == 0
                or stages.get('stage') in ('SCIENTIFIC_ROUTE_RETURNED', 'JOB_END')):
            return True
        if not assignment or not assignment.get('request', {}).get('preparation'):
            return False
        from .rpe_q3_recovery import preparation_output_paths

        return any(output.exists() for output in preparation_output_paths(assignment, attempt))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        # Invalid output scope is not evidence that an attempt is safe to stop.
        return True


def stop_candidate(path, required, *, binding=None, cgroup=None):
    """Rank eligible owners using private dirty bytes and the work already used."""
    candidates = []
    clock = PBS.stamp()
    for entry in path.glob('*.json'):
        try:
            running = PBS.read(entry) or {}
            if cgroup is not None and cgroup not in (running.get('memory_groups') or ()):
                continue
            job = running.get('job_id')
            if not isinstance(job, str) or Path(job).name != job or job in ('.', '..'):
                continue
            attempt_id = running.get('attempt_id', entry.stem)
            if binding is not None:
                attempt = Path(running['attempt_path'])
                owner = PBS.read(attempt/PBS.OWNER) or {}
                if (not attempt.is_absolute() or attempt != attempt.resolve()
                        or attempt.name != attempt_id or attempt.parent.name != job
                        or owner.get('pbs_job_id') != binding['job_id']
                        or owner.get('allocation_dir') != binding['allocation_dir']
                        or owner.get('clock_id') != clock['clock_id']
                        or owner.get('supervisor_pid') != running.get('supervisor')
                        or any(owner.get(key) != running.get(key) for key in IDENTITY)):
                    continue
            else:
                attempt = path.parent/job/attempt_id
                owner = None
            assignment = PBS.read(attempt/'ASSIGNMENT.json')
            if owner and (not assignment or any(owner.get(key) != assignment.get(key) for key in IDENTITY)):
                continue
            if pressure_result_pending(attempt, assignment):
                continue
            pid = running['pid']
            if os.getsid(pid) != running['supervisor'] or os.getpgid(pid) != pid:
                continue
            usage = PBS.read(attempt/'OWNED_RESOURCES.json') or {}
            pss_stamp = usage.get('pss_last_attempt') or {}
            pss = usage.get('current_pss_bytes')
            private = usage.get('current_private_dirty_bytes')
            if (type(pss) is not int or pss <= 0 or usage.get('attempt_id') != attempt_id
                    or pss_stamp.get('clock_id') != clock['clock_id']
                    or not 0 <= clock['monotonic'] - pss_stamp.get('monotonic', -math.inf) <= Resources.PSS_SAMPLE_MAX_AGE):
                # Summed RSS is only a ranking hint when physical accounting
                # is absent. It is never credited as memory reclaimed.
                usage = Resources.owned_tree_sample(pid)
                pss = usage['rss_bytes']
                private = None
            loss = usage.get('cpu_seconds')
            if type(loss) not in (int, float) or not math.isfinite(loss) or loss < 0:
                loss = max(0, clock['monotonic']-running['started'])
            if type(private) is int and 0 < private <= pss:
                rank = (0 if private >= required else 1, (1+loss) / max(1, min(private, required)), -pss)
            else:
                rank = (2 if pss >= required else 3, (1+loss) / max(1, min(pss, required)), -pss)
            candidates.append((*rank, -running['started'], entry))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return min(candidates)[-1] if candidates else None


def pressure_target(path):
    """Read the shared, short-lived decision before competing for the stop lock."""
    try:
        value = PBS.read(path) or {}
        name = value.get('attempt')
        if (isinstance(name, str) and Path(name).name == name and name.endswith('.json')
                and type(value.get('threshold_bytes')) is int
                and type(value.get('selection_seconds')) in (int, float)
                and 0 <= time.monotonic() - value['selected_at'] < PRESSURE_TARGET_SECONDS
                and path.with_name(name).is_file()):
            return value
    except (OSError, TypeError, KeyError, AttributeError):
        pass
    return None


class PriceAuditProgress:
    """Observe CPU of the adapter's complete process tree during one audit phase."""

    def __init__(self, attempt):
        self.attempt = attempt
        self.next_sample = 0
        self.previous = None
        self.idle_since = 0

    def latest_phase(self):
        return last_progress(self.attempt/PRICE_PROGRESS)

    def stalled(self, pid, now):
        if now < self.next_sample:
            return None
        self.next_sample = now + PRICE_AUDIT_SAMPLE_INTERVAL
        try:
            stages = (self.attempt/'JOB_STAGES.jsonl').stat()
            progress = self.latest_phase()
            phase = (stages.st_mtime_ns, progress.get('stage'), progress.get('monotonic'))
            sample = Resources.owned_tree_sample(pid, all_threads=True)
        except (OSError, ValueError):
            self.previous = None
            return None
        if not sample['cpu_sample_consistent']:
            self.previous = None
            return None
        cpu = sample['cpu_seconds']
        previous = self.previous
        self.previous = now, cpu, phase
        if previous is None:
            self.idle_since = now
            return None
        last, last_cpu, last_phase = previous
        elapsed = now - last
        if (phase != last_phase or not 0 < elapsed <= 3 * PRICE_AUDIT_SAMPLE_INTERVAL
                or not 0 <= cpu - last_cpu <= PRICE_AUDIT_IDLE_CPU_CORES * elapsed):
            self.idle_since = now
        idle_seconds = now - self.idle_since
        if idle_seconds >= PRICE_AUDIT_IDLE_SECONDS:
            return dict(reason=STALLED, stalled_seconds=idle_seconds,
                        price_progress=progress, observed_cpu_seconds=cpu,
                        observed_processes=sample['sampled_pids'])
        return None


def wait_pbs_adapter(process, attempt, profile, assignment, owner, cpu_before, write_once):
    binding = unified_binding(profile) or pbs_binding(profile)
    allocation, scope = allocation_memory(binding)
    shared = scope == 'VERIFIED_PBS_ALLOCATION'
    initial_resources = Resources.resource_snapshot(profile)
    memory_groups = [row['path'] for row in initial_resources.get('memory_bounds', ())
                     if row.get('kind', '').startswith('CGROUP') and 'path' in row]

    def register(root, identifier):
        directory = root/'PBS_AUDIT_PRESSURE'
        directory.mkdir(exist_ok=True)
        marker = directory/(identifier+'.json')
        write_once(marker, dict({key: assignment[key] for key in IDENTITY}, pid=process.pid,
                                supervisor=owner['supervisor_pid'], started=time.monotonic(),
                                attempt_path=str(attempt), memory_groups=memory_groups))
        return directory, marker

    def note_error(error):
        with suppress(OSError):
            print(f'PBS_PRESSURE_COORDINATION_UNAVAILABLE {scope}: {error}', file=sys.stderr, flush=True)

    try:
        identifier = assignment['attempt_id']
        if not shared:
            directory, item = register(attempt.parents[1], identifier)
        else:
            try:
                # Each package lane has its own attempt identities.
                suffix = hashlib.sha256(os.fsencode(attempt)).hexdigest()[:16]
                directory, item = register(Path(binding['allocation_dir']), identifier+'-'+suffix)
            except OSError as error:
                note_error(error)
                shared = False
                scope = 'PBS_BINDING_FALLBACK_PRESSURE_DIRECTORY'
                allocation = binding
                directory, item = register(attempt.parents[1], identifier)
    except OSError as error:
        note_error(error)
        code, stopped = PBS.wait_adapter(process, attempt, owner, write_once)
        return code, stopped, None
    selection = directory/'STOP_TARGET'
    recheck = directory/'RECHECK'
    history = deque()
    request = assignment['request']
    prep = request.get('preparation') or {}
    progress = None
    if (assignment['method'] == AUDIT and prep.get('provider') == 'HCHAIN_SCOPED'
            and not prep.get('supersedes_preparation') and request_allows_pressure_stop(request)):
        from .rpe_q3_recovery import preparation_output_paths

        try:
            outputs = preparation_output_paths(assignment, attempt)
        except (KeyError, TypeError, ValueError):
            pass
        else:
            progress = PriceAuditProgress(attempt)

    def observe():
        resources = Resources.resource_snapshot(profile)
        available = pbs_headroom(allocation, resources, include_deficit=True)
        cgroup = (resources.get('remaining_group_memory_path')
                  if available == resources.get('remaining_group_memory_bytes') else None)
        return available, cgroup

    def free_now():
        return observe()[0]

    def publish(path, value):
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(value))
        temporary.replace(path)

    def awaiting_effect(now):
        previous = PBS.read(recheck) or {}
        checked = previous.get('checked_at')
        return type(checked) in (int, float) and 0 <= now-checked < PRESSURE_RECHECK_SECONDS

    lock_error_reported = False
    try:
        while True:
            if PBS.stop_requested(attempt, owner):
                code, stopped = PBS.wait_adapter(process, attempt, owner, write_once)
                return code, stopped, None
            try:
                return process.wait(timeout=MONITOR_INTERVAL), False, None
            except subprocess.TimeoutExpired:
                pass
            available = free_now()
            now = time.monotonic()
            if available is None:
                history.clear()
                rate = 0
                threshold, reason = None, None
            else:
                memory_trend(history, now, available)
                rate = sustained_memory_loss(history)
                threshold, reason = emergency_memory_loss(available, rate)
            stall = progress.stalled(process.pid, now) if progress is not None else None
            if not reason and not stall:
                continue
            # A transient error in optional coordination should not turn
            # an otherwise healthy scientific result into an unknown exit.
            try:
                lock_file = (directory/'STOP.lock').open('a')
            except OSError as error:
                if not lock_error_reported:
                    note_error(error)
                    lock_error_reported = True
                continue
            with lock_file as lock, suppress(OSError):
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if PBS.stop_requested(attempt, owner) or awaiting_effect(time.monotonic()):
                    continue
                target = pressure_target(selection)
                if target and target['attempt'] != item.name:
                    continue
                available, cgroup = observe()
                threshold, reason = emergency_memory_loss(available, rate) if available is not None else (None, None)
                if stall and (memory_failure_stop_blocked(attempt) or any(p.exists() for p in outputs)
                              or (PBS.read(Path(binding['allocation_dir'])/'CONTROL.json') or {}).get('stop') is True):
                    progress = None
                    stall = None
                if not stall:
                    if not reason:
                        if target:
                            selection.unlink(missing_ok=True)
                        continue
                    if not target:
                        started = time.monotonic()
                        candidate = stop_candidate(directory, threshold-available+GIB,
                                                   binding=binding if shared else None, cgroup=cgroup)
                        if candidate is None:
                            continue
                        selected = time.monotonic()
                        target = dict(attempt=candidate.name, selected_at=selected, threshold_bytes=threshold,
                                      selection_seconds=selected-started)
                        publish(selection, target)
                        if candidate != item:
                            continue
                if pressure_result_pending(attempt, assignment):
                    if target:
                        selection.unlink(missing_ok=True)
                    continue
                picked_up_at = time.monotonic()

                def release_stop_turn():
                    if lock.closed:
                        return
                    # An adapter in uninterruptible I/O can outlive the stop
                    # grace. Observe the actual effect before another choice,
                    # then resample again after the memory has had time to settle.
                    try:
                        publish(recheck, dict(checked_at=time.monotonic(),
                                              available_after_signal_bytes=free_now(), attempt=item.name))
                    except OSError:
                        # Keep the turn through the settling interval when a
                        # transient filesystem error prevents publishing it.
                        time.sleep(PRESSURE_RECHECK_SECONDS)
                    finally:
                        if target:
                            with suppress(OSError):
                                selection.unlink(missing_ok=True)
                        lock.close()

                exit = pressure_exit(process, attempt, assignment, cpu_before,
                                     available, free_now, grace=PBS.STOP_GRACE_SECONDS,
                                     release_stop_turn=release_stop_turn)
                if exit is not None:
                    code, evidence = exit
                    if evidence:
                        evidence.update({key: owner[key] for key in ('allocation_dir', 'token', 'clock_id',
                                                                      'supervisor_pid') if key in owner})
                        evidence.update(pbs_job_id=binding['job_id'], pressure_threshold_bytes=threshold,
                                        pressure_memory_scope=scope, reason=reason)
                        if cgroup is not None:
                            evidence['pressure_cgroup_path'] = cgroup
                        if target:
                            evidence.update(pressure_selection_seconds=target['selection_seconds'],
                                            pressure_pickup_seconds=picked_up_at-target['selected_at'])
                        if stall:
                            evidence.update(stall)
                        if assignment.get(UNIFIED) is True:
                            evidence['live_headroom'] = True
                            with suppress(OSError):
                                evidence['interruptible_at_stop'] = sum(1 for _ in directory.glob('*.json'))
                    return code, False, evidence
    finally:
        with suppress(OSError):
            item.unlink(missing_ok=True)


def tagged_child_remains(tag):
    return PBS.process_tag_remains(f'{TAG}={tag}')


def pressure_exit(process, attempt, assignment, cpu_before, available, snapshot, *, grace,
                  release_stop_turn=None):
    """Stop one private process group and confirm that its processes left."""
    if (attempt/'PREPARATION_RECEIPT.json').exists() or (attempt/'OUTCOME.json').exists():
        if not release_stop_turn:
            return process.wait(), None
        release_stop_turn()
        return None
    group = process.pid
    try:
        if os.getpgid(group) != group or os.getsid(group) != os.getpid():
            return None
    except ProcessLookupError:
        return process.wait(), None
    stopped_at = time.monotonic()
    try:
        os.killpg(group, signal.SIGTERM)
    except ProcessLookupError:
        return process.wait(), None
    # Keep the leader unreaped so escalation cannot signal a reused group ID.
    while group_has_live_members(group) and time.monotonic()-stopped_at < grace:
        time.sleep(.05)
    if group_has_live_members(group):
        try:
            os.killpg(group, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if release_stop_turn:
        # A group in kernel I/O can remain alive after SIGKILL. The owner
        # still waits for its exit, while the other groups can react to pressure.
        release_stop_turn()
    code = process.wait()
    if code == 0:
        return code, None
    drained = not group_has_live_members(group) and not tagged_child_remains(assignment['attempt_id'])
    used = Resources.child_cpu_seconds()
    return code, dict({key: assignment[key] for key in IDENTITY}, drained=drained,
        available_before_bytes=available, available_after_bytes=snapshot(),
        seconds_to_exit=time.monotonic()-stopped_at,
        cpu_seconds=max(0, used-cpu_before) if used is not None and cpu_before is not None else None)


def wait_adapter(process, attempt, profile, assignment, cpu_before):
    """Shed one private RomuTail audit group at a time."""
    snapshot = lambda: headroom(Resources.resource_snapshot(profile))
    while True:
        try:
            return process.wait(timeout=.5), None
        except subprocess.TimeoutExpired:
            pass
        before = snapshot()
        if before is None or before[0] > before[1]:
            continue
        with (attempt.parents[1]/'LOCAL_AUDIT_PRESSURE.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            before = snapshot()
            if before is None or before[0] > before[1]:
                continue
            def available_now():
                value = snapshot()
                return value[0] if value else None
            exit = pressure_exit(process, attempt, assignment, cpu_before, before[0], available_now, grace=2)
            if exit is not None:
                return exit
