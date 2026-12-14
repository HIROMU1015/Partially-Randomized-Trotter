"""Work-conserving execution around the unchanged per-configuration search rule.

The search controls adoption, including eligible out-of-order scaled results.
Finite budgets include reservations before
launch; running scientific workers are never cancelled to discard lookahead.
"""
from collections import Counter, defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from fractions import Fraction
from functools import partial
from io import BytesIO
from copy import copy, deepcopy
import fcntl
import hashlib
from itertools import chain, islice
import json
import math
import os
import shutil
import re
from pathlib import Path, PurePosixPath
import threading
import tempfile
import time
from types import SimpleNamespace
import subprocess
import sys
from . import rpe_local_audit_pilot as AuditPilot
import signal
import sqlite3
import stat

from .rpe_pbs_ledger import LedgerUnavailable, ledger_path

from . import rpe_method_optimizer as O
from .rpe_q3_timing import stamp, compact_queue_reasons, q3_count_cells, q3_horizon_lane
from .rpe_lock_profile import ProfiledRLock, SharedLockProfile
from .rpe_startup_history import mark as startup_mark
try:
    from .rpe_readiness_io import NATIVE_READINESS_SECONDS
except ImportError:  # A controller-only overlay can retain the older fixed module.
    NATIVE_READINESS_SECONDS = 30.
# This operational module may be selected ahead of an older frozen profile
# module. Keep its route vocabulary available in that supported resume path.
try:
    from .rpe_host_profiles import Q3_EXECUTION_ROUTE_KINDS
except ImportError:
    Q3_EXECUTION_ROUTE_KINDS = frozenset((
        'pf_b_pf6', 'pauli_b_ld3', 'pauli_b_ld5', 'pauli_b_common_entry',
        'prdf_d2_split', 'prdf_d2_common_entry', 'hchain_scoped_q3',
    ))

LIVE_READINESS_RETRY_SECONDS = 10
# A waiting selector repeats an unchanged standby offer on every wakeup.
# Within this interval the current queue keeps filling without a rescan.
STANDBY_REOFFER_SECONDS = 1.
# A selector waiting for inputs makes no new offer. It still reserves its
# offered standby one dry-check window at a time, at most this often.
SELECTOR_WAIT_REFILL_SECONDS = .25
# Bounds for skipping an unchanged, fully empty preparation probe rotation.
PREPARATION_EMPTY_SCAN_MIN_SECONDS = 5.
PREPARATION_EMPTY_SCAN_MAX_SECONDS = 60.
# CONTROLLER_STATUS.json beside PROGRESS.jsonl: one small advisory snapshot
# that a login-node reader can open without the node's queue database.
CONTROLLER_STATUS = 'CONTROLLER_STATUS.json'
CONTROLLER_STATUS_SCHEMA = 'rpe-controller-status-v1'
CONTROLLER_STATUS_SECONDS = float(os.environ.get('RPE_CONTROLLER_STATUS_SECONDS', '15'))
PRELAUNCH_RECOVERY_SECONDS = 5.
# Concurrent read-only checks of unchanged accepted publications at startup
# (cold NFS on a new node). Not part of the saved-evidence validator.
STARTUP_PUBLICATION_WORKERS = 16
PRELAUNCH_RECOVERY_MAX_SECONDS = 60.


def strict_q3_point_order(executor):
    """The independent fixed-grid search ranks all ready Q3 in strict_q3_order.

    Free CPUs then go to the smallest waiting point of any method, never to a
    later point because its own method or horizon is further behind.
    """
    distributed = getattr(executor, 'distributed', None) or {}
    independent = getattr(executor, '_independent_local_host', None)
    return (distributed.get('finish_small_scaled_points') is True
            and independent is not None and bool(independent('local')))


def q3_dispatch_lane(proposal, method):
    horizon = q3_horizon_lane(proposal)
    return (method, horizon) if horizon is not None else None


def readiness_hold_signature(decision):
    if decision is None:return None
    def reason(text):
        lines=[line.strip() for line in str(text).splitlines() if line.strip() and 'nesting too deep' not in line]
        return lines[-1] if lines else ''
    return (decision.get('request_sha256'),decision.get('source_manifest_sha256'),
            tuple(sorted(decision.get('eligible_host_ids',()))),tuple(sorted(reason(x) for x in decision.get('reasons',()))),
            tuple(sorted((host,row.get('status'),tuple(reason(x) for x in row.get('reasons',())))
                         for host,row in (decision.get('host_decisions') or {}).items())))


def diagnostic_hold_reason(value):
    lines=[line.strip() for line in str(value).splitlines()
           if line.strip() and 'nesting too deep' not in line]
    return lines[-1][-512:] if lines else ''


def preparation_adapter_mismatch(record, targets):
    failures = record.get('failures', {})
    return (bool(targets) and not targets.intersection((record.get('decision') or {}).get('eligible_host_ids', ()))
            and all('Selected preparation adapter does not provide the requested common capability'
                    in str(failures.get(host, '')) for host in targets))


def compact_hold_diagnostic(decision):
    """Diagnostic-only summary; durable eligibility is left byte-identical."""
    if decision is None:return None
    result=dict(request_sha256=decision.get('request_sha256'),
                decision_sha256=decision.get('decision_sha256'),
                eligible_host_ids=decision.get('eligible_host_ids',[]),
                reasons=[diagnostic_hold_reason(value) for value in decision.get('reasons',[])],
                host_decisions={host:dict(status=row.get('status'),
                    reasons=[diagnostic_hold_reason(value) for value in row.get('reasons',[])])
                    for host,row in (decision.get('host_decisions') or {}).items()})
    scope=decision.get('controller_scope')
    if isinstance(scope,dict) and scope.get('reason')=='COUNT_ONLY_SCOPE_EXCEEDED':
        the_bounds=('maximum_round_outcomes','verification_pairs_upper','transition_pairs_upper')
        the_limits=('maximum_round_outcomes','maximum_verification_pairs')
        bounds={k:v for k,v in (scope.get('bounds') or {}).items() if k in the_bounds and type(v) is int}
        limits={k:v for k,v in (scope.get('limits') or {}).items() if k in the_limits and type(v) is int}
        if type(scope.get('transition_limit')) is int:
            limits['maximum_transition_pairs']=scope['transition_limit']
        result['controller_scope']=dict(reason=scope['reason'],bounds=bounds,limits=limits,
            exceeded=[k for k,limit in zip(the_bounds,(*the_limits,'maximum_transition_pairs'))
                      if k in bounds and limit in limits and bounds[k]>limits[limit]],
            adapter_commit=scope.get('adapter_commit'),route_commit=scope.get('route_commit'),
            scientific_evaluation_calls=scope.get('scientific_evaluation_calls'))
    return result


def readiness_retry_seconds(decision):
    # Input identity errors cannot be repaired by polling the same bytes every
    # ten seconds. Keep a watchdog for changed remote deployments; do not
    # suppress transient failures or any independent candidate.
    reasons=[str(x) for row in (decision.get('host_decisions') or {}).values() for x in row.get('reasons',())]
    def static_failure(message):
        lower=message.lower()
        return (bool(re.search(r'(?:id|source|configuration|input|binding|manifest).{0,100}(?:mismatch|differs|not found|missing)',lower))
                or ('git' in lower and 'returned non-zero exit status 128' in lower))
    if reasons and all(static_failure(x) for x in reasons):
        return 120
    return LIVE_READINESS_RETRY_SECONDS

_CHECK_PENDING = object()
_PROBE_HOST_PENDING = object()
_REUSE_HISTORY_LOCK = threading.Lock()
# Fallback for executors restored without __init__ (one optimizer per process).
_OBSERVATION_SCHEDULE_LOCK = threading.Lock()
_NATIVE_POLL_QUEUE_WAIT_SECONDS = .1
_DIRECT_OFFER_SECONDS = 10.
_REUSE_HISTORY = {}


class _NativeFacts(dict):
    """Controller-owned observation. Never accept a digest from the wire."""
    __slots__ = ('sha256',)

    def __init__(self, facts):
        from .rpe_q3_coordinator import digest
        super().__init__(deepcopy(dict(facts)))
        self.sha256 = digest(self)


def _same_native_facts(left, right):
    if isinstance(left, _NativeFacts) and isinstance(right, _NativeFacts):
        # Python equality alone conflates e.g. 1 and True in a report.
        return left.sha256 == right.sha256
    return left == right


def _observed_eligible(store, row, host, fingerprints):
    """Advisory checks only. The transaction still hashes current facts."""
    job = row['job_id']
    facts = fingerprints.get(job)
    saved = row['eligibility']
    if saved and isinstance(facts, _NativeFacts):
        return (store.eligible(row.get('request', {}), saved, request_sha256=row['request_sha256'])
                and host in saved['eligible_host_ids']
                and facts.get('request_sha256') == row['request_sha256']
                and facts.sha256 == saved['host_fingerprints'][host])
    return store.eligible(row.get('request', {}), saved, host, fingerprints, job,
                          request_sha256=row['request_sha256'])


class _EligibilityScan:
    """Transient measurements and verified inputs for one poll, never ownership."""
    def __init__(self, rpc, published_facts):
        from .rpe_q3_store import QUEUE_STORE_PROFILE
        self.profile = QUEUE_STORE_PROFILE
        if self.profile is not None:
            self.store_start = self.profile.thread_totals()
        self.rpc = rpc
        self.facts = published_facts
        self.verified = {} if published_facts is not None else None
        self.next_peer_check = 0.
        self.metrics = dict(artifact_inputs=0, artifact_seconds=0., peer_checks=0, peer_seconds=0.)

    def check_rpc(self, index, job):
        if self.rpc is None:
            return
        # Unproved published rows preserve the shot frontier only. poll(0)
        # can hand off the GIL thousands of times under load. Check the
        # deadline on every row, the socket on every potential candidate
        # and at least once per 32 rows or 10 ms while scanning the rest.
        now = time.monotonic()
        peer = (self.facts is None or job in self.facts or index % 32 == 0
                or now >= self.next_peer_check)
        self.rpc.remaining(peer=peer)
        if peer:
            self.metrics['peer_checks'] += 1
            self.metrics['peer_seconds'] += time.monotonic() - now
            self.next_peer_check = now + .01

    def check_inputs(self, cache, hashes):
        started = time.monotonic()
        try:
            if self.verified is None:
                return not cache.missing(hashes)
            return not cache.missing(hashes, verified=self.verified)
        finally:
            self.metrics['artifact_seconds'] += time.monotonic() - started
            self.metrics['artifact_inputs'] += len(hashes)

    def summary(self):
        if self.profile is not None:
            count, seconds = self.profile.thread_totals()
            self.metrics.update(store_calls=count-self.store_start[0], store_seconds=seconds-self.store_start[1])
        return dict(self.metrics, stable_inputs=len(self.verified or ()))


def reuse_history(path):
    """Incremental diagnostic index, shared by executor instances of a run."""
    path = Path(path).resolve()
    try:
        stream = path.open('rb')
    except OSError:
        with _REUSE_HISTORY_LOCK:
            cached = _REUSE_HISTORY.get(path)
            return (cached[2].copy(), cached[3].copy()) if cached else (Counter(), set())
    with _REUSE_HISTORY_LOCK, stream as progress:
        stat = os.fstat(progress.fileno())
        identity = (stat.st_dev, stat.st_ino)
        previous, offset, counts, jobs = _REUSE_HISTORY.get(path, (None, 0, None, None))
        if previous != identity or stat.st_size < offset:
            offset, counts, jobs = 0, Counter(), set()
        progress.seek(offset)
        for line in progress:
            if not line.endswith(b'\n'):
                break
            if b'RESULT_REUSE' in line:
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    offset += len(line)
                    continue
                if row.get('event') == 'RESULT_REUSE' and row.get('host_id'):
                    job = row.get('job')
                    if not job or job not in jobs:
                        counts[row['host_id']] += 1
                    if job:
                        jobs.add(job)
            offset += len(line)
        _REUSE_HISTORY[path] = (identity, offset, counts, jobs)
        return counts.copy(), jobs.copy()


class ProgressMetrics:
    """Fold complete progress events once per file and accounting interval."""
    def __init__(self):
        self.lock = threading.Lock()
        self.key = self.identity = None
        self.offset = 0

    def read(self, path, invocation, start, capacity, seed):
        key = (invocation, start, seed and seed['monotonic'])
        with self.lock, open_diagnostic(path) as stream:
            try:
                stat = os.fstat(stream.fileno())
                identity, end = (stat.st_dev, stat.st_ino), stat.st_size
            except OSError:
                identity, end = None, 0
            changed = self.identity is not None and (identity != self.identity or end < self.offset)
            if self.key != key or changed:
                self.key, self.identity = key, identity
                self.offset = 0 if changed or start > end else start
                self.active = set(seed['active']) if seed else set()
                self.queued = set(seed['queued']) if seed else set()
                self.waiting = Counter()
                self.adopted = set()
                self.first = self.last = seed['monotonic'] if seed else None
                self.capacity = seed['capacity'] if seed else capacity
                self.busy = self.available = self.ready = self.empty = self.dependency = 0.
                self.errors = 0
            self.identity = identity
            stream.seek(self.offset)
            while stream.tell() < end:
                try:
                    line = stream.readline()
                except OSError:
                    self.errors += 1
                    break
                if not line.endswith(b'\n'):
                    break
                self.offset = stream.tell()
                try:
                    event = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    self.errors += 1
                    continue
                if event.get('invocation') != invocation:
                    continue
                now, kind, job = event['monotonic'], event['event'], event.get('job')
                if self.first is None:
                    self.first = self.last = now
                dt = max(0, now-self.last)
                self.last = now
                self.busy += len(self.active)*dt
                self.available += self.capacity*dt
                idle = max(0,self.capacity-len(self.active))*dt
                if self.queued: self.ready += idle
                elif sum(self.waiting.values()): self.dependency += idle
                else: self.empty += idle
                if kind in ('EXECUTOR_START','AUTO_CAPACITY'): self.capacity = event['capacity']
                elif kind == 'DEPENDENCY_WAIT_START': self.waiting[job] += 1
                elif kind == 'DEPENDENCY_WAIT_END': self.waiting[job] -= 1
                elif kind == 'ENQUEUE': self.queued.add(job)
                elif kind == 'LAUNCH':
                    self.queued.discard(job)
                    self.active.add(job)
                elif kind in ('CANCEL_QUEUED','PBS_HANDOFF_QUEUE_RETAINED','PRELAUNCH_QUEUE_RETAINED'):
                    self.queued.discard(job)
                elif kind in ('EXIT','RESUME_EXIT'): self.active.discard(job)
                elif kind == 'RESUME_RUNNING': self.active.add(job)
                elif kind == 'ADOPT': self.adopted.add(job)
            elapsed = self.last-self.first if self.first is not None else 0.
            return (self.adopted.copy(), self.busy, self.available, self.ready, self.empty,
                    self.dependency, elapsed, self.errors)


def diagnostic_size(path):
    try:
        return path.stat().st_size
    except OSError:
        return 0


def open_diagnostic(path):
    try:
        return path.open('rb')
    except OSError:
        return BytesIO()


def queue_wait_signature(payload):
    """Resource byte counters are telemetry, not changes in eligibility."""
    # Only the host telemetry is edited; copying the full reasons map would
    # duplicate every queued job on every observation.
    stable = dict(payload)
    if 'hosts' in stable:
        stable['hosts']={name:dict(host) for name,host in stable['hosts'].items()}
    for host in stable.get('hosts', {}).values():
        # CPU-supply estimates fluctuate on each poll. Preserve them in
        # the timed snapshot (at most 30 s apart), not the change signature.
        host.pop('cpu_supply',None)
        if host.get('storage'):
            storage=host['storage']=dict(host['storage'])
            storage.pop('measurement_seconds',None)
            for field in ('used_bytes', 'filesystem_free_bytes'):
                storage.pop(field, None)
    # The immutable per-job reasons already live in last_queue_reasons.
    # Compare them directly instead of sorting and serializing all job IDs.
    return stable.pop('reasons', None), json.dumps(stable, sort_keys=True)


def queue_status_summary(payload, reasons, rows):
    """The queue part of CONTROLLER_STATUS.json, from one queue observation.

    ``rows`` are the observed active queue rows. Their ``started_epoch`` and
    the returned ``observed_epoch`` use the controller node's clock.
    """
    now = time.time()
    jobs = defaultdict(Counter)
    preparations = []
    for row in rows:
        jobs[row['method']][row['state']] += 1
        started = row.get('started_epoch')
        if row['method'].startswith('PREPARATION:') and started is not None:
            preparations.append(dict(job_id=row['job_id'], stage=row['method'].partition(':')[2],
                                     state=row['state'], host=row['host_id'],
                                     running_seconds=round(now - started, 1)))
    preparations.sort(key=lambda row: -row['running_seconds'])
    summary = dict(observed_epoch=now, active=payload['active'], capacity=payload['capacity'],
                   active_jobs={method: dict(states) for method, states in sorted(jobs.items())},
                   queued_task_reasons=dict(Counter(reasons.values())),
                   hosts={host: dict(observation) for host, observation in payload['hosts'].items()},
                   longest_running_preparations=preparations[:10])
    if 'preparation_adapter_mismatch' in payload:
        summary['preparation_adapter_mismatch'] = payload['preparation_adapter_mismatch']
    if 'preparation_budget_blocked' in payload:
        summary['preparation_budget_blocked'] = payload['preparation_budget_blocked']
    return summary


def _status_scalars(mapping):
    return {key: value for key, value in (mapping or {}).items()
            if value is None or isinstance(value, (str, int, float, bool))}


def _status_ages(entry, now):
    """Add ``<name>_age_seconds`` beside each ``<name>_epoch`` (same clock)."""
    ages = {key[:-len('_epoch')] + '_age_seconds': round(now - value, 1)
            for key, value in entry.items()
            if key.endswith('_epoch') and isinstance(value, (int, float)) and not isinstance(value, bool)}
    return dict(entry, **ages)


def hchain_q3_probe_window(rows, start, limit):
    """Share a PBS metadata check with an already queued scientific Q3."""
    rotated = rows[start:] + rows[:start]
    if limit:
        index = next((index for index, row in enumerate(rotated)
                      if row['request']['route']['kind'] in Q3_EXECUTION_ROUTE_KINDS), None)
        if index is not None:
            rotated.insert(0, rotated.pop(index))
    return rotated[:limit]


def _write(path, value):
    with Path(path).open('x') as f:json.dump(value,f,default=str);f.write('\n')


def _tree_rss(pid):
    """Sample only this executor's process trees; no shared-server traversal."""
    total=0;todo=[pid];seen=set()
    while todo:
        p=todo.pop()
        if p in seen:continue
        seen.add(p)
        try:
            for line in Path('/proc/%s/status'%p).read_text().splitlines():
                if line.startswith('VmRSS:'):total+=int(line.split()[1]);break
            todo.extend(map(int,Path('/proc/%s/task/%s/children'%(p,p)).read_text().split()))
        except (OSError,ValueError):pass
    return total


# Seconds between SHARED_LOCK_PROFILE summaries of the shared condition.
SHARED_LOCK_PROFILE_SECONDS = 60


class RevisionCondition(threading.Condition):
    """A notification revision prevents lost wakeups around advisory off-lock work.

    The reentrant lock records per-site wait and hold times unless
    ``RPE_SHARED_LOCK_PROFILE=0``; the monitor drains them periodically.
    """
    def __init__(self):
        if os.environ.get('RPE_SHARED_LOCK_PROFILE') == '0':
            self.lock_profile = None
            super().__init__(threading.RLock())
        else:
            self.lock_profile = SharedLockProfile(helpers=('_rpc_queue_lock',))
            super().__init__(ProfiledRLock(self.lock_profile))
        self.revision=0

    def notify(self,n=1):
        self.revision+=1
        return super().notify(n)


class TaskIndex(dict):
    """The ordinary task mapping plus a live status index.

    All changes are made under the existing state condition lock. Terminal
    objects stay available to adopters/metrics without every poll scanning
    them, and read-only snapshot/test dictionaries retain the old fallback.
    """
    def __init__(self):
        super().__init__()
        self.by_status={'QUEUED':{},'RUNNING':{}}
        self.queued_counts=Counter()
        self.queued_supply=Counter()
        self.queued_revision = 0
        self.queued_q3_revision = 0
        self.queued_by_name = {}
        self.queued_q3 = {}
        self.observed = {}
        self.generation = None
        self.probe_order = None

    def read_generation(self):
        # Called under cv. Published mappings are never mutated. Only changed
        # jobs need a new observation object, including on requeue/replacement.
        if self.generation is None:
            self.generation = SimpleNamespace(revision=self.queued_revision,
                queued=self.queued_by_name.copy(), q3=self.queued_q3.copy(),
                observed=self.observed.copy())
        return self.generation

    def _count_queued(self,task,delta,key=None,*,updating=False):
        if task.status!='QUEUED':return
        self.generation = None
        if key is None:
            key = task.job
        job = getattr(getattr(task, 'job', None), 'name', key)
        if delta > 0:
            self.queued_by_name[job] = task
            self.observed[key] = copy(task)
        elif not updating:
            self.queued_by_name.pop(job, None)
            self.observed.pop(key, None)
        demand=bool(getattr(task,'demand',False))
        self.queued_counts['all']+=delta
        if demand:self.queued_counts['demand']+=delta
        if getattr(task,'rule',{}).get('kind')=='preparation':return
        self.queued_q3_revision += 1
        self.probe_order = None
        if delta > 0:
            self.queued_q3[job] = task
        elif not updating:
            self.queued_q3.pop(job, None)
        self.queued_counts['q3']+=delta
        hosts=getattr(task,'supply_hosts',None)
        for host in ((None,) if hosts is None else hosts):self.queued_supply[host]+=delta
        method=getattr(getattr(task,'view',None),'method',None)
        self.queued_counts[('demand' if demand else 'speculative',method)]+=delta

    def set_demand(self,task,demand):
        if getattr(task, 'demand', None) == demand:
            return
        if self.get(task.job) is not task:
            task.demand=demand;return
        if task.status == 'QUEUED':
            self.queued_revision += 1
        self._count_queued(task,-1,updating=True)
        task.demand=demand
        self._count_queued(task,1)

    def set_supply_hosts(self,task,hosts):
        if hasattr(task, 'supply_hosts') and task.supply_hosts == hosts:
            return
        if self.get(task.job) is not task:
            task.supply_hosts=hosts;return
        if task.status == 'QUEUED':
            self.queued_revision += 1
        self._count_queued(task,-1,updating=True)
        task.supply_hosts=hosts
        self._count_queued(task,1)

    def __setitem__(self,key,task):
        old=self.get(key)
        if task.status == 'QUEUED' or (old is not None and old.status == 'QUEUED'):
            self.queued_revision += 1
        if old is not None:
            self._count_queued(old,-1,key)
            self.by_status.get(old.status,{}).pop(key,None)
        super().__setitem__(key,task)
        if task.status in self.by_status:self.by_status[task.status][key]=task
        self._count_queued(task,1,key)

    def __delitem__(self,key):
        if self[key].status == 'QUEUED':
            self.queued_revision += 1
        self._count_queued(self[key],-1,key)
        self.by_status.get(self[key].status,{}).pop(key,None)
        super().__delitem__(key)

    def clear(self):
        for key in tuple(self):
            del self[key]

    def pop(self,key,*default):
        if key not in self:
            if default:return default[0]
            raise KeyError(key)
        task=self[key]
        del self[key]
        return task

    def transition(self,task,status):
        current=self.get(task.job) is task
        if current:
            if task.status != status and 'QUEUED' in (task.status, status):
                self.queued_revision += 1
            self._count_queued(task,-1)
            self.by_status.get(task.status,{}).pop(task.job,None)
            if status in self.by_status:self.by_status[status][task.job]=task
        task.status=status
        if current:self._count_queued(task,1)


def tasks_with_status(state,status):
    tasks=state.tasks
    if isinstance(tasks,TaskIndex) and status in tasks.by_status:
        return tuple(tasks.by_status[status].values())
    return tuple(task for task in tasks.values() if task.status==status)


def transition_task(state,task,status):
    if isinstance(state.tasks,TaskIndex):
        state.tasks.transition(task,status)
    else:
        task.status=status


def set_task_demand(state,task,demand):
    if isinstance(state.tasks,TaskIndex):state.tasks.set_demand(task,demand)
    else:task.demand=demand


def set_task_supply_hosts(state,task,hosts):
    if isinstance(state.tasks,TaskIndex):state.tasks.set_supply_hosts(task,hosts)
    else:task.supply_hosts=hosts


def queued_supply_counts(state,hosts):
    if isinstance(state.tasks,TaskIndex):
        counts=state.tasks.queued_supply
        return {host:counts[None]+counts[host] for host in hosts}
    covered=Counter()
    for task in tasks_with_status(state,'QUEUED'):
        if task.rule['kind']!='preparation':
            allowed=task.supply_hosts
            covered.update(hosts if allowed is None else set(hosts)&allowed)
    return covered


def queued_count(state,kind,method=None):
    if isinstance(state.tasks,TaskIndex):
        return state.tasks.queued_counts[(kind,method) if method is not None else kind]
    tasks=tasks_with_status(state,'QUEUED')
    if kind=='all':return len(tasks)
    if kind=='demand' and method is None:return sum(bool(t.demand) for t in tasks)
    tasks=[t for t in tasks if t.rule['kind']!='preparation']
    if kind=='q3':return len(tasks)
    return sum(t.view.method==method and (bool(t.demand)==(kind=='demand')) for t in tasks)


class ConcurrentExecutor(O.Executor):
    supports_nonblocking_prefetch=True
    def __init__(self,*args,budgets=None,science_approved=True,dp_workers=None,prefix_cache_directory=None,
                 prefix_checkpoint_rounds=None,prefix_cache_max_bytes=None,prefix_selective_checkpoint_rounds=(),
                 prefix_selective_window_seconds=None,compact_q3_evidence=False,parallel_dp_residual=False,
                 profile_dp_residual=False,persistent_dp_residual_pool=False,large_shot_bounds=False,
                 q3_evaluation_policy=None,**kwargs):
        super().__init__(*args,**kwargs)
        from .rpe_plan_history_cache import HistoryInventory
        from .rpe_q3_evaluation import policy
        self.q3_evaluation_policy=policy(q3_evaluation_policy)
        self.prior_history_inventory = HistoryInventory()
        if dp_workers is not None and (type(dp_workers)is not int or dp_workers<1):
            raise ValueError('Positive integer dp_workers required')
        if prefix_cache_max_bytes is not None and (type(prefix_cache_max_bytes) is not int or prefix_cache_max_bytes < 1):
            raise ValueError('Positive integer prefix_cache_max_bytes required')
        if type(compact_q3_evidence) is not bool:
            raise ValueError('compact_q3_evidence must be a boolean')
        if type(large_shot_bounds) is not bool:
            raise ValueError('large_shot_bounds must be a boolean')
        if type(parallel_dp_residual) is not bool:
            raise ValueError('parallel_dp_residual must be a boolean')
        if type(profile_dp_residual) is not bool or (profile_dp_residual and not parallel_dp_residual):
            raise ValueError('profile_dp_residual requires parallel_dp_residual')
        if type(persistent_dp_residual_pool) is not bool or (persistent_dp_residual_pool and not parallel_dp_residual):
            raise ValueError('persistent_dp_residual_pool requires parallel_dp_residual')
        if not isinstance(prefix_selective_checkpoint_rounds,(list,tuple)) or any(
                type(m) is not int or m not in (prefix_checkpoint_rounds or ())
                for m in prefix_selective_checkpoint_rounds):
            raise ValueError('Selective prefix rounds must occur in prefix_checkpoint_rounds')
        if prefix_selective_window_seconds is not None and (
                type(prefix_selective_window_seconds) is not int or prefix_selective_window_seconds < 1):
            raise ValueError('Positive integer prefix_selective_window_seconds required')
        self.run_dir.mkdir(parents=True,exist_ok=True)
        driver=(self.run_dir/'FAST_DRIVER.lock').open('a')
        try:fcntl.flock(driver,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            driver.close();raise ValueError('A fast driver already owns this run directory')
        self.capacity=max(1,kwargs.get('max_concurrent',1));self.dp_workers=dp_workers
        self.prefix_cache_directory=None if prefix_cache_directory is None else str(Path(prefix_cache_directory).resolve())
        self.prefix_checkpoint_rounds=prefix_checkpoint_rounds
        self.prefix_cache_max_bytes=prefix_cache_max_bytes
        self.prefix_selective_checkpoint_rounds=list(prefix_selective_checkpoint_rounds)
        self.prefix_selective_window_seconds=prefix_selective_window_seconds
        self.compact_q3_evidence=compact_q3_evidence
        self.large_shot_bounds=large_shot_bounds
        self.parallel_dp_residual=parallel_dp_residual
        self.profile_dp_residual=profile_dp_residual
        self.persistent_dp_residual_pool=persistent_dp_residual_pool
        self.state=SimpleNamespace(cv=RevisionCondition(),tasks=TaskIndex(),active=0,closed=False,
            failure=None,owner_clock={},clock=0,budgets=budgets or {},approved=science_approved,existing=Counter(),
            reserved=Counter(),metrics=Counter(),by_method={},pids={},driver=driver,peak_RSS_KiB=0,peak_active=0,adopted_jobs=set(),observations=defaultdict(list),external={},monitor_stop=threading.Event())
        self.state.scaled_completions = defaultdict(dict)
        self.state.unmatched_scaled_completions = defaultdict(dict)
        self.state.scaled_recovered = set()
        self.state.scaled_adopted_history = defaultdict(dict)
        self.state.scaled_boundary_history = defaultdict(dict)
        self.state.scaled_boundary_ready = defaultdict(set)
        self.state.scaled_adopted_answers = {}
        # Same-RUN adopted results already checked against their files.
        self.state.scaled_replay_memo = {}
        self.state.reuse_lock = threading.Lock()
        self.state.progress_local = threading.local()
        self.state.reused_jobs = set()
        # Standby jobs whose durable row already holds a scientific verdict.
        # Re-offers skip them without another ledger read (see _enqueue).
        self.state.settled_standby_jobs = set()
        self.invocation=str(os.getpid())+'-'+str(time.time_ns())
        progress = self.run_dir/'PROGRESS.jsonl'
        self.progress_metrics = ProgressMetrics()
        self.progress_start = diagnostic_size(progress)
        self.log(event='EXECUTOR_START',capacity=self.capacity,dp_workers=dp_workers)
        try:
            self._restore_legacy_jobs()
        except BaseException:
            fcntl.flock(driver,fcntl.LOCK_UN);driver.close()
            raise
        self.state.peak_active=self.state.active
        self.dispatcher = None
        if not isinstance(self, DistributedExecutor):
            self.dispatcher = threading.Thread(target=self._dispatch, name='rpe-job-dispatch', daemon=False)
            self.dispatcher.start()
        self.monitor=threading.Thread(target=self._monitor,name='rpe-owned-process-monitor',daemon=True)
        self.monitor.start()

    def _restore_legacy_jobs(self, *, accepted=(), remember_marker_directories=False):
        from .rpe_plan_history_cache import _directory_version
        marker_directories = {}
        for method in self.routes:
            base=self.run_dir/'jobs'/method
            if not base.is_dir():
                continue
            before = None
            if remember_marker_directories:
                try:
                    before = _directory_version(base)
                except OSError:
                    pass
            names = set() if before is not None else None
            for job in base.iterdir():
                if names is not None:
                    names.add(job.name)
                if (method,job.name) in accepted:
                    continue
                marker = job/'LAUNCH.json'
                if not marker.exists():
                    if (job/'STARTING.json').exists():
                        self.state.existing[method] += 1
                        if not (job/'OUTCOME.json').exists():
                            raise ValueError('Unresolved start requires review; no retry: '+str(job))
                    continue
                self.state.existing[method] += 1
                try:launch=json.loads(marker.read_text())
                except (OSError,ValueError):continue
                if not(job/'PROCESS_RETURN.json').exists()and self.alive(launch,job):
                    self.state.external[job]=launch;self.state.pids[job]=launch['pid'];self.state.active+=1
                    self.for_method(method).log(event='RESUME_RUNNING',job=job.name,pid=launch['pid'])
            if names is not None:
                try:
                    if _directory_version(base) == before:
                        marker_directories[method] = base, before, names
                except OSError:
                    pass
        if marker_directories:
            self.state.selection_marker_directories = marker_directories

    def for_method(self,method):
        view=ConcurrentExecutor.__new__(ConcurrentExecutor);view.__dict__.update(self.__dict__);view.method=method
        # The normal factory decorates the owning executor's finish() to close
        # its optional price-validation service. A method view must use its
        # class finish(), which drains only that method and keeps the shared
        # queue alive for preparation continuations and subsequent batches.
        view.__dict__.pop('finish',None)
        return view

    def _active_selection_io(self):
        profile = getattr(self, 'selection_io_profile', None)
        return profile if profile is not None and profile.thread_id == threading.get_ident() else None

    def prior_job(self, proposal, *, exclude=(), advisory=False, job_name=None, directory_versions=None):
        """Find earlier owners through the same index as saved result selection."""
        profile = self._active_selection_io()
        if profile is None:
            return self._prior_job(proposal, exclude, advisory, job_name, directory_versions=directory_versions)
        profile.counters['prior_owner_calls'] += 1
        started = time.monotonic()
        try:
            return self._prior_job(proposal, exclude, advisory, job_name, profile,
                                   directory_versions=directory_versions)
        finally:
            profile.counters['prior_owner_seconds'] += time.monotonic() - started

    def _prior_job(self, proposal, exclude, advisory, job_name, profile=None, *, directory_versions=None):
        from .rpe_q3_recovery import released_prior_owner
        inventory = getattr(self, 'prior_history_inventory', None)
        if inventory is None:
            return super().prior_job(proposal, exclude=exclude)
        name = self.job_dir(proposal).name if job_name is None else job_name
        directories = (base/'jobs'/self.method for base in self.prior_run_dirs)
        options = {}
        if profile is not None:
            options['profile'] = profile
        if directory_versions is not None:
            options['directory_versions'] = directory_versions
        paths = tuple(inventory.prior_paths(directories, name, **options))
        fallback = None
        retired = set()
        cid = proposal['configuration_id']
        for marker in ('OUTCOME.json', 'LAUNCH.json'):
            for job in paths:
                if job in retired or not (job/marker).exists() or (exclude and job.resolve() in exclude):
                    continue
                if released_prior_owner(self, job, proposal):
                    retired.add(job)
                    continue
                if marker == 'OUTCOME.json':
                    if advisory:
                        if self._ended_incompatible_prior(job, proposal, advice_only=True):
                            retired.add(job)
                            continue
                        # A selector only needs to know that this allocation
                        # may already have an owner. Check its route and
                        # receipts when it is read or actually reserved.
                        return job
                    if self.prior_same_route(job, cid):
                        return job
                    if self._ended_incompatible_prior(job, proposal):
                        retired.add(job)
                        continue
                if marker=='LAUNCH.json' and self.accepted_summary(job,proposal) is not None:return job
                if fallback is None:
                    fallback = job
        return fallback

    @staticmethod
    def _same_fixed_data(left, right, reader, compared, *, df_signal=False):
        if type(left) is not type(right):
            return False
        if isinstance(left, dict):
            if df_signal and left.get('status') == right.get('status'):
                signal_schema = re.fullmatch(r'ALL([1-9][0-9]*)_PHYSICAL_MEANS_NUMERICALLY_CHECKED_RMSE_UNQUALIFIED',
                                             str(left.get('status','')))
                if signal_schema:
                    # The raw carrier denotes the publication containing the
                    # per-round source records. Compare every referenced round.
                    if not all(isinstance(packet.get('raw_result_carrier'), str)
                               and len(packet['means']) == int(signal_schema.group(1)) and all(
                                   row['source']['commit'] == packet['raw_result_carrier']
                                   and row['normalization']['source'] == row['source'] for row in packet['means'])
                               for packet in (left, right)):
                        return False
                    left, right = ({k: v for k, v in obj.items() if k != 'raw_result_carrier'} for obj in (left, right))
                elif (left.get('status') == 'LOCAL_FINITE_MEAN_NOT_RMSE_QUALIFIED'
                      and all({'B_identity', 'B_law_binding', 'signal', 'numerical'} <= obj.keys()
                              for obj in (left, right))):
                    # Rebinding and normalizer revision are provenance. All
                    # numeric fields and their physical identities still match.
                    left, right = ({k: v for k, v in obj.items() if k not in ('reuse', 'normalizer_revision')}
                                   for obj in (left, right))
            if left.keys() != right.keys():
                return False
            if {'commit', 'path'} <= left.keys() and left.keys() <= {'commit', 'path', 'selector'}:
                pair = (json.dumps(left, sort_keys=True), json.dumps(right, sort_keys=True))
                if pair[0] == pair[1] or pair in compared:
                    return True
                compared.add(pair)
                return ConcurrentExecutor._same_fixed_data(reader.read(left), reader.read(right), reader, compared,
                                                           df_signal=df_signal)
            return all(ConcurrentExecutor._same_fixed_data(v, right[k], reader, compared, df_signal=df_signal)
                       for k, v in left.items())
        if isinstance(left, list):
            return len(left) == len(right) and all(
                ConcurrentExecutor._same_fixed_data(a, b, reader, compared, df_signal=df_signal)
                for a, b in zip(left, right))
        if isinstance(left, float):
            return left.hex() == right.hex()
        return left == right

    def prior_same_route(self, job, cid, *, request=None):
        if self.same_route(job, cid, request=request):
            return True
        if not getattr(self, 'exploratory_cost', False):
            return False
        try:
            old = request if request is not None else O.load_json(job/'REQUEST.json')
            route = self.route(cid) or {}
            expected = self.expected_for(cid, route)
            before = old['expected']
            if (old['configuration_id'] != cid or old['optimizer_source'] != self.optimizer_source
                    or route.get('kind') not in ('prdf_d2_common_entry', 'pauli_b_common_entry', 'pf_b_pf6')
                    or not before.get('binding_id') or not expected.get('binding_id')
                    or not expected.get('total_configuration_id')
                    or before.get('total_configuration_id') != expected['total_configuration_id']
                    or old['request_id'] != job.name):
                return False
            older = self.prior_route_fields(old['route'], cid)
            newer = self.prior_route_fields(route, cid)
            for data, identity in ((older, before), (newer, expected)):
                if data['entry']['binding_id'] != identity['binding_id']:
                    return False
                data['entry'] = {k: v for k, v in data['entry'].items() if k != 'binding_id'}
                data['expected'] = {k: v for k, v in identity.items() if k != 'binding_id'}
            reader = getattr(self, 'prior_route_reader', None)
            if route['kind'] == 'pf_b_pf6':
                # Compare the effective template case and its evaluator
                # contract, not unrelated cases in the same publication.
                import ast
                names = {n.targets[0].id: ast.literal_eval(n.value)
                         for n in ast.parse(Path(self.adapter).read_text()).body
                         if isinstance(n, ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0], ast.Name)
                         and n.targets[0].id in ('DROP','CONTRACT')}
                reader = reader if reader is not None else O.Reader(self.root)
                for data, rule, identity in ((older,old['route'],before),(newer,route,expected)):
                    template=reader.read(self.pf_template_source(rule,cid))
                    source_cid=(rule.get('horizon_projection') or {}).get('source_configuration_id',cid)
                    [case]=[c for c in template['cases'] if (c.get('configuration_id') or c.get('original_configuration_id'))==source_cid]
                    if case.get('binding_id') != identity['binding_id']:
                        return False
                    data['template_case']={k:v for k,v in case.items() if k not in set(names['DROP'])|{'binding_id'}}
                    data['template_contract']={k:template[k] for k in ('kernel_source','C_source','acceleration','price_policy',*names['CONTRACT']) if k in template}
            key = json.dumps([older, newer], sort_keys=True)
            inventory = self.prior_history_inventory
            with inventory.lock:
                same = inventory.route_equivalence.get(key)
            if same is None:
                reader = reader if reader is not None else O.Reader(self.root)
                same = self._same_fixed_data(older, newer, reader, set(),
                                             df_signal=route['kind'] == 'prdf_d2_common_entry')
                with inventory.lock:
                    inventory.route_equivalence[key] = same
            # The cached route comparison only describes fixed inputs. A
            # reusable result still needs the current receipt and owner proof.
            return same and self._prior_completed_receipt(job, O.load_json(job/'PROCESS_RETURN.json'))
        except (OSError, ValueError, KeyError, TypeError, SyntaxError, subprocess.CalledProcessError):
            return False

    def prior_history_route_excluded(self, request, current_context, resolved_root):
        """Reject decisive PR-DF route mismatches before reading ownership evidence."""
        # The ordinary validator still decides every positive match. Keep its
        # existing path-relocation exception for verified retired PBS roots.
        if (getattr(self.prior_same_route, '__func__', None) is not ConcurrentExecutor.prior_same_route
                or getattr(self.same_route, '__func__', None) is not O.Executor.same_route
                or getattr(self.prior_route_fields, '__func__', None) is not O.Executor.prior_route_fields):
            return False
        previous_route = request.get('route') or {}
        current_route = current_context['route']
        if previous_route.get('kind') != 'prdf_d2_common_entry' or current_route.get('kind') != 'prdf_d2_common_entry':
            return False
        host_paths = ('interpreter', 'view')
        # Neither exact comparison nor exploratory rebinding can reconcile
        # different scalar route settings or total-configuration identities.
        # Git locators and other structured inputs still get the fixed reader.
        scalar_types = (str, int, bool, float, type(None))
        if any(type(previous_route.get(field)) in scalar_types and type(expected) in scalar_types
               and previous_route.get(field) != expected
               for field, expected in current_route.items() if field not in host_paths):
            return True
        current_total = current_context['expected'].get('total_configuration_id')
        if current_total and (request.get('expected') or {}).get('total_configuration_id') != current_total:
            return True
        if not any(isinstance(previous_route.get(field), str) and isinstance(current_route.get(field), str)
                   and previous_route[field] != current_route[field] for field in host_paths):
            return False
        # The exploratory comparison can resolve Git locators, but does
        # not normalize these two scalar paths.
        if (resolved_root not in getattr(self, 'retired_pbs_history_roots', ())
                or not previous_route.get('view_commit')
                or previous_route['view_commit'] != current_route.get('view_commit')):
            return True
        # The ordinary exact comparison may ignore relocated host paths,
        # but in that case all the remaining fields still have to match.
        try:
            cid = current_context['expected']['configuration_id']
            previous = self.prior_route_fields(previous_route, cid)
            expected = json.loads(json.dumps(current_context['expected'], default=str))
            return (request.get('expected') != expected or previous['entry'] != current_context['entry']
                    or {k: v for k, v in previous['route'].items() if k not in host_paths}
                    != {k: v for k, v in current_route.items() if k not in host_paths})
        except (KeyError, ValueError, TypeError, AttributeError):
            return False  # Preserve the normal diagnostic for malformed metadata.

    @staticmethod
    def prior_export_record(job):
        from .rpe_pbs_offline import independent_q3_export_record
        return independent_q3_export_record(job)

    def prior_export_records(self, jobs, *, snapshots=None):
        from .rpe_pbs_offline import independent_q3_export_records
        # Specialized readers retain their individual ownership checks.
        if self.prior_export_record is not ConcurrentExecutor.prior_export_record:
            return None
        return independent_q3_export_records(jobs, snapshots=snapshots)

    def _prior_completed_receipt(self, job, receipt):
        if type(receipt.get('returncode')) is not int or receipt['returncode'] != 0 or receipt.get('signal') is not None:
            return False
        if (job/'LAUNCH.json').is_file():
            return True
        # PBS exports the accepted result and its byte hashes, without the
        # original launch marker. Verify that proof before relying on its exit.
        record = self.prior_export_record(job)
        if not isinstance(record, dict):
            return False
        owner = record.get('accepted_owner') or {}
        hashes = record.get('receipt_sha256') or {}
        names = {'REQUEST.json', 'OUTCOME.json', 'PROCESS_RETURN.json'}
        if (not isinstance(owner, dict) or not isinstance(hashes, dict) or not owner.get('attempt_id')
                or not re.fullmatch(r'[0-9a-f]{64}', str(owner.get('completion_sha256'))) or hashes.keys() != names):
            return False
        for name, expected in hashes.items():
            with (job/name).open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                    return False
        return True

    def ingest_prior(self, job, proposal):
        if not (job/'OUTCOME.json').exists():
            if (summary:=self.accepted_summary(job,proposal)) is not None:return summary
        cid = proposal['configuration_id']
        if self.same_route(job, cid):
            return super().ingest_prior(job, proposal)
        if not self.prior_same_route(job, cid):
            return dict(status='UNKNOWN', reason='PRIOR_FIXED_INPUT_DIFFERS', calls=0)
        old = O.load_json(job/'REQUEST.json')
        outcome, _ = O.job_outcome(job)
        if (outcome.get('request_id') != job.name or outcome.get('route') != old['route']['kind']
                or (outcome.get('identity') or {}).get('signal_packet') !=
                   self.prior_route_fields(old['route'], cid)['entry']['signal_packet']):
            return dict(status='UNKNOWN', reason='PRIOR_RESULT_INPUT_IDENTITY_DIFFERS', calls=0)
        view = self.for_method(self.method)
        view.expected = dict(self.expected, **{cid: old['expected']})
        return view.ingest(job, proposal, calls=0)

    @staticmethod
    def _finished_prior_signature(job):
        """Bind a positive terminal proof to every receipt it relied on."""
        job=Path(job)
        try:
            if job.resolve()!=job:
                return None
            names=('REQUEST.json','PROCESS_RETURN.json','OUTCOME.json',
                   'COLLECTED_OUTCOME.json','COLLECT_SUPERVISION.json','LAUNCH.json')
            paths=[job/name for name in names]
            if not (job/'LAUNCH.json').is_file():
                # The accepted-owner record belongs to a mutable export
                # manifest/index. Same-size writes can share stat fields,
                # so never skip the current owner record and exact receipt
                # check merely because a positive proof was memoized.
                return None
            evidence=[]
            for path in paths:
                try:
                    info=path.lstat()
                except FileNotFoundError:
                    evidence.append((path,None))
                else:
                    if not stat.S_ISREG(info.st_mode):
                        return None
                    evidence.append((path,(info.st_dev,info.st_ino,info.st_size,
                        info.st_mtime_ns,info.st_ctime_ns)))
            return tuple(evidence)
        except (OSError,ValueError,IndexError,RuntimeError):
            return None

    def _ended_incompatible_prior(self, job, proposal, *, advice_only=False):
        # Recalculate only a different evaluation after proving the old owner
        # finished. An explicit hold or failed/absent exit still owns its job.
        from .rpe_q3_recovery import prior_job_directory

        if not getattr(self, 'exploratory_cost', False) or self.route(proposal['configuration_id']) is None:
            return False
        if ((job/'STOP.json').exists() or (job/'STOP').exists() or any(
                row['method'] == self.method and row['job_id'] == job.name
                and prior_job_directory(row).resolve() == job.resolve()
                for row in getattr(self, 'prior_q3_holds', ()))):
            return False
        # The owner proof, not the scientific route comparison, is memoized.
        # A new STOP/hold is checked on every call; route availability may
        # change as fixed Git objects are recovered and is never memoized here.
        inventory = getattr(self,'prior_history_inventory',None)
        key=(job,self.method,proposal['configuration_id'],tuple(proposal['vector']))
        if advice_only:
            if inventory is None:
                return False
            with inventory.lock:
                return time.monotonic() < inventory.prior_export_advice.get(key, 0)
        signature=self._finished_prior_signature(job) if inventory is not None else None
        if signature is not None:
            with inventory.lock:
                if inventory.prior_finished.get(key)==signature:
                    inventory.prior_finished.move_to_end(key)
                    return True
                inventory.prior_finished.pop(key,None)
        verified = False
        try:
            receipt = O.load_json(job/'PROCESS_RETURN.json')
            request = O.load_json(job/'REQUEST.json')
            if (request.get('method') != self.method or request['request_id'] != job.name
                    or request['configuration_id'] != proposal['configuration_id']
                    or O.interleave(request['N_X'], request['N_Y']) != tuple(proposal['vector'])
                    or not self._prior_completed_receipt(job, receipt)):
                return False
            out, _ = O.job_outcome(job, metadata_only=True)
            if out['request_id'] != job.name or out['status'] not in (O.PASS, O.FAIL, 'INCONCLUSIVE'):
                return False
            verified = True
        except (OSError, ValueError, KeyError, TypeError):
            return False
        finally:
            if inventory is not None and signature is None:
                with inventory.lock:
                    inventory.prior_export_advice.pop(key, None)
                    if verified:
                        inventory.prior_export_advice[key] = time.monotonic() + 120
                        while len(inventory.prior_export_advice) > 4096:
                            inventory.prior_export_advice.popitem(last=False)
        if signature is not None:
            if self._finished_prior_signature(job)!=signature:
                return False  # changed while checking: retain ownership
            with inventory.lock:
                inventory.prior_finished[key]=signature
                inventory.prior_finished.move_to_end(key)
                while len(inventory.prior_finished)>4096:
                    inventory.prior_finished.popitem(last=False)
        if self._report_prior_finished(inventory, key):
            self.log(event='PRIOR_Q3_OWNER_FINISHED_DIFFERENT_EVALUATION', job=job,
                     prior_job=str(job), configuration=proposal['configuration_id'])
        return True

    PRIOR_FINISHED_REPORT_SECONDS = 300

    @classmethod
    def _report_prior_finished(cls, inventory, key):
        """Rate-limit the diagnostic record, never the ownership check.

        An exported prior owner without LAUNCH.json is verified again on
        every lookup (by design). A selector that re-answers the same head
        several times per second then wrote one record per lookup: about
        8 records/s for hours on the shared PROGRESS.jsonl (H4, 2026-12-06).
        """
        if inventory is None:
            return True
        reported = getattr(inventory, 'prior_finished_reported', None)
        if reported is None:
            return True
        now = time.monotonic()
        with inventory.lock:
            last = reported.get(key)
            if last is not None and now-last < cls.PRIOR_FINISHED_REPORT_SECONDS:
                return False
            reported[key] = now
            reported.move_to_end(key)
            while len(reported) > 4096:
                reported.popitem(last=False)
        return True

    def selection_has_job(self):
        """Use bounded export advice only when ranking unlimited PBS work."""
        policy = getattr(self, 'distributed', None) or {}
        if (not policy.get('local_result_manifest')
                or self.state.budgets.get(self.method) not in (None, 'UNLIMITED')):
            return self.has_job
        return lambda proposal: self.has_job(proposal, advisory=True)

    def log(self,**event):
        record = dict(UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                      **stamp(),invocation=self.invocation,method=self.method,**event)
        if event.get('event') == 'EXECUTOR_START' and getattr(self, 'startup_history', None):
            self.startup_history.anchor(self.invocation, record['monotonic'])
        pending = getattr(getattr(self.state, 'progress_local', None), 'records', None)
        if pending is not None:
            pending.append(deepcopy(record))
        else:
            ConcurrentExecutor._write_progress_records(self,[record])

    def _write_progress_records(self, records):
        if not records:
            return
        for event in records:
            job = event.get('job')
            if not job:
                continue
            event['job'] = Path(str(job)).name
            # Readiness/enqueue diagnostics do not describe an owned
            # attempt. Avoid opening (usually nonexistent) launch markers.
            if (event.get('event') in ('ENQUEUE','PREPARATION_HOST_READINESS','PREPARATION_HOLD',
                                       'PREPARATION_PROBE_PENDING','HCHAIN_PRICE_PREPARATION_RETIRED_READINESS')
                    or all(event.get(k) is not None for k in ('host_id','attempt_id'))):
                continue
            marker = self.run_dir/'jobs'/str(event['method'])/event['job']/'LAUNCH.json'
            try:
                owner = json.loads(marker.read_text())
            except (OSError, ValueError):
                owner = {}
            for key in ('host_id', 'attempt_id'):
                if owner.get(key) is not None:event.setdefault(key, owner[key])
        with self.lock:
            try:
                with (self.run_dir/'PROGRESS.jsonl').open('a') as f:
                    f.writelines(json.dumps(event,default=str)+'\n' for event in records)
            except OSError:
                self.state.progress_write_failures = getattr(self.state,'progress_write_failures',0)+len(records)

    @contextmanager
    def _defer_progress(self):
        # Use only around bounded advisory preparation/offer publication.
        # Each method view shares the same state and thread-local batch.
        local = getattr(self.state, 'progress_local', None)
        if local is None or getattr(local, 'records', None) is not None:
            yield
            return
        local.records = []
        try:
            yield
        finally:
            records, local.records = local.records, None
            self._write_progress_records(records)

    def compact_candidate_route(self, rule, cid):
        """Keep only the immutable entries consumed by this candidate's reviewed adapter."""
        kind=rule.get('kind')
        if kind not in ('pf_b_pf6','pauli_b_ld3','pauli_b_ld5','prdf_d2_split',
                        'pauli_b_common_entry','prdf_d2_common_entry'):
            return rule
        compact=dict(rule)
        source=(rule.get('horizon_projection') or {}).get('source_configuration_id',cid)
        if 'configurations' in rule:
            compact['configurations']={key:rule['configurations'][key]
                                        for key in dict.fromkeys((cid,source)) if key in rule['configurations']}
        if isinstance(rule.get('configuration_ids'),list) and cid in rule['configuration_ids']:
            compact['configuration_ids']=[cid]
        # The PF route already compares the first effective template on reuse.
        # Other historical template adapters still compare their full list.
        if kind=='pf_b_pf6' and rule.get('templates'):
            try:
                selected=self.pf_template_source(rule,cid)
                locator=next(loc for loc in rule['templates'] if
                             dict(commit=self.pf_template_reader.commit(loc['commit']),path=loc['path'],
                                  selector=list(loc.get('inputs_selector',[])))==selected)
            except (StopIteration,KeyError,TypeError,ValueError,OSError,subprocess.SubprocessError):
                return rule
            compact['templates']=[locator]
        return compact

    def request(self,proposal,job,rule):
        from .rpe_host_profiles import PREFIX_PR_Q3_ROUTES, REVIEWED_PR_Q3_ROUTES
        projection = rule.get('horizon_projection')
        configurations = rule.get('configurations')
        if configurations is not None:
            request_id = proposal['configuration_id']
            source_id = projection['source_configuration_id'] if projection else request_id
            source = configurations.get(source_id)
            if source is None and rule.get('templates') and rule['kind'] in (
                    'pf_b_pf6', 'pauli_b_ld3', 'pauli_b_ld5', 'prdf_d2_split'):
                # A partial registry must not mask a case selected from the
                # saved templates. The fixed input hasher indexes this field
                # by request ID whenever it is present.
                rule = {key: value for key, value in rule.items() if key != 'configurations'}
            elif projection and source is not None:
                # The hasher uses the request ID. The worker uses the original
                # ID and validates the requested prefix against that source.
                rule = dict(rule, configurations={**configurations, request_id: source})
        req=super().request(proposal,job,rule)
        if getattr(self,'distributed',{}).get('compact_candidate_requests') is True:
            compact=self.compact_candidate_route(rule,proposal['configuration_id'])
            if self.expected_for(proposal['configuration_id'],compact)==req['expected']:
                req['route']=compact
            req['completion_transport_version']='REFERENCE_ORIGINAL_REQUEST_V1'
        if rule['kind']=='hchain_scoped_q3' and getattr(self,'distributed',{}).get('hchain_hexz_proof') is True:
            # New RUNs from the HEXZ release (2026-12-10): rpe_hexz frame, written once.
            req['hchain_proof_storage']='HEXZ_JSON_V1'
        elif rule['kind']=='hchain_scoped_q3' and getattr(self,'distributed',{}).get('hchain_zstd_proof') is True:
            # New RUNs whose Q3 adapter is this release: written once, never re-encoded.
            req['hchain_proof_storage']='ZSTD_JSON_V1'
        elif rule['kind']=='hchain_scoped_q3' and getattr(self,'distributed',{}).get('hchain_compressed_proof') is True:
            req['hchain_proof_storage']='GZIP_JSON_V1'
        if (rule['kind']=='hchain_scoped_q3' and getattr(self,'distributed',{}).get('hchain_cas_inputs') is True
                and hasattr(self, 'artifact_cache')):
            from .rpe_preparation_artifacts import reference_hchain_q3
            req = reference_hchain_q3(req, self.artifact_cache)
        execution = req['execution_profile'] = dict(dp_workers=self.dp_workers)
        artificial = rule['kind'] == 'artificial'
        route = req['method'], rule['kind']
        if self.prefix_cache_directory is not None:
            execution.update(prefix_cache_directory=self.prefix_cache_directory,
                prefix_checkpoint_rounds=self.prefix_checkpoint_rounds)
        if artificial or route in REVIEWED_PR_Q3_ROUTES or (
                route in PREFIX_PR_Q3_ROUTES and self.prefix_selective_checkpoint_rounds):
            # Distributed hosts resolve their own prefix cache directory.
            if self.prefix_cache_max_bytes is not None:
                execution['prefix_cache_max_bytes'] = self.prefix_cache_max_bytes
            if self.prefix_checkpoint_rounds is not None:
                execution['prefix_checkpoint_rounds'] = self.prefix_checkpoint_rounds
            if self.prefix_selective_checkpoint_rounds:
                execution['prefix_selective_checkpoint_rounds'] = self.prefix_selective_checkpoint_rounds
                if self.prefix_selective_window_seconds is not None:
                    execution['prefix_selective_window_seconds'] = self.prefix_selective_window_seconds
            if self.parallel_dp_residual:
                execution['parallel_dp_residual'] = True
            if self.profile_dp_residual:
                execution['profile_dp_residual'] = True
            if self.persistent_dp_residual_pool:
                execution['persistent_dp_residual_pool']=True
        if self.compact_q3_evidence and (artificial or route in REVIEWED_PR_Q3_ROUTES):
            execution['compact_q3_evidence'] = True
        if self.large_shot_bounds and req.get('origin', {}).get('kind') == 'RPE_SCALED_SHOTS_V1':
            execution['large_shot_bounds'] = True
        if getattr(self,'q3_evaluation_policy',None) and req.get('origin', {}).get('kind') == 'RPE_SCALED_SHOTS_V1':
            execution['q3_evaluation_policy'] = self.q3_evaluation_policy
        return req

    def prefetch_state(self):
        """Current capacity and completed speculation; in-flight work is not waste."""
        with self.state.cv:
            tasks=[t for t in self.state.tasks.values() if self.method is None or t.view.method==self.method]
            speculative=[t for t in tasks if t.started and getattr(t,'speculative',False)]
            return dict(capacity=self.capacity,active_jobs=self.state.active,
                speculative_launched=len(speculative),
                speculative_completed=sum(t.status=='DONE' for t in speculative),
                speculative_running=sum(t.status=='RUNNING' for t in speculative),
                speculative_adopted=sum(t.job in self.state.adopted_jobs for t in speculative))

    def launched(self,method):
        base=self.run_dir/'jobs'/method
        return sum((d/'LAUNCH.json').exists()or(d/'STARTING.json').exists()for d in base.iterdir())if base.exists()else 0

    def has_current_job(self,proposal):
        return self._has_current_job_path(self.job_dir(proposal))

    def _has_current_job_path(self, job):
        with self.state.cv:
            task=self.state.tasks.get(job)
            queued=task is not None and task.status!='CANCELLED'
        return queued or self._has_job_markers(job)

    @staticmethod
    def _has_job_markers(job):
        return ((job/'OUTCOME.json').exists() or (job/'LAUNCH.json').exists()
                or (job/'STARTING.json').exists())

    def has_job(self,proposal,*,advisory=False):
        return self.has_current_job(proposal) or self.prior_job(proposal,advisory=advisory) is not None

    def _enqueue(self,proposal,demand=False):
        job=self.job_dir(proposal);s=self.state
        with s.cv:
            if self._user_stop_requested():return False
            if s.failure:raise RuntimeError('Executor persistence/start failure; no new launches: '+s.failure)
            if proposal['configuration_id']in self.execution_holds.get(self.method,{}):return None
            old=s.tasks.get(job)
            if old and old.status!='CANCELLED':
                if demand:set_task_demand(s,old,True);s.cv.notify_all()
                return old
            if(job/'OUTCOME.json').exists()or(job/'LAUNCH.json').exists()or(job/'STARTING.json').exists():return None
        rule=self.route(proposal['configuration_id'])
        if rule is None or self.prior_job(proposal) is not None:return None
        with s.cv:
            if self._user_stop_requested():return False
            if s.failure:raise RuntimeError('Executor persistence/start failure; no new launches: '+s.failure)
            if proposal['configuration_id']in self.execution_holds.get(self.method,{}):return None
            old=s.tasks.get(job)
            if old and old.status!='CANCELLED':
                if demand:set_task_demand(s,old,True);s.cv.notify_all()
                return old
            if(job/'OUTCOME.json').exists()or(job/'LAUNCH.json').exists()or(job/'STARTING.json').exists():return None
            cap=s.budgets.get(self.method)
            cap=None if cap in(None,'UNLIMITED')else cap
            if not s.approved or(cap is not None and s.existing.get(self.method,0)+s.reserved[self.method]>=cap):return False
            if s.closed:raise RuntimeError('Executor is closed')
            task=SimpleNamespace(view=self,job=job,proposal=deepcopy(proposal),rule=rule,
                owner=(self.method,proposal['configuration_id']),demand=demand,status='QUEUED',
                event=threading.Event(),enqueue=time.monotonic(),error=None,started=False)
            s.tasks[job]=task;s.reserved[self.method]+=1;s.metrics['submitted']+=1
            try:self.log(event='ENQUEUE',job=job.name,configuration=proposal['configuration_id'],demand=demand, origin=proposal.get('origin',{}).get('kind'))
            except OSError as exc:
                self._stop_after_failure(exc);raise
            s.cv.notify_all();return task

    def prefetch(self,proposals,scope='CONFIGURATION'):
        """Nonblocking. Retire stale *queued* speculation, never a running job."""
        if scope not in ('CONFIGURATION','METHOD'):raise ValueError('Unknown prefetch scope')
        if not proposals and scope != 'METHOD':return
        desired={self.job_dir(p)for p in proposals}
        owner=(self.method,proposals[0]['configuration_id']) if proposals else None
        with self.state.cv:
            for t in tasks_with_status(self.state,'QUEUED'):
                same_scope=(t.view.method==self.method) if scope=='METHOD' else t.owner==owner
                if same_scope and t.status=='QUEUED'and not t.demand and t.job not in desired:self._cancel(t)
        for i,p in enumerate(proposals):self._enqueue(p,demand=(i==0))

    def retire_priced_out(self, configurations):
        """Retire only work still owned by this method's local queue."""
        with self.state.cv:
            self.standby = deque(p for p in getattr(self,'standby', ())
                                 if p['configuration_id'] not in configurations)
            for task in tasks_with_status(self.state,'QUEUED'):
                if task.status=='QUEUED' and task.owner[0]==self.method and task.owner[1] in configurations \
                        and task.rule['kind']!='preparation':
                    self._cancel(task, cancellation=dict(reason='CONFIGURATION_PRICE_PRUNED'))

    def retire_queued_allocations(self, keys):
        """Retire only explicitly resolved/pruned allocations, not a changed ranking."""
        reasons = keys if isinstance(keys, dict) else {}
        keys = set(keys)
        if not keys:return
        def identity(proposal):
            return proposal['configuration_id'], tuple(proposal['vector'])
        with self.state.cv:
            self.standby = deque(p for p in getattr(self, 'standby', ()) if identity(p) not in keys)
            for task in tasks_with_status(self.state,'QUEUED'):
                if (task.status == 'QUEUED' and task.owner[0] == self.method
                        and task.rule['kind'] != 'preparation' and identity(task.proposal) in keys):
                    decision = reasons.get(identity(task.proposal))
                    if decision is None:
                        self._cancel(task,cancellation=dict(reason='ALLOCATION_RETIRED_BY_SELECTOR'))
                    else:
                        self._cancel(task, cancellation=O.jsonable(decision))

    def _enqueue_demand(self, proposal):
        return self._enqueue(proposal, demand=True)

    def _repeated_standby_offer(self, choice, offered, retain_independent):
        """An identical wait offer within the interval continues the same queue."""
        last = getattr(self, '_last_standby_offer', None)
        return (choice is None and last is not None and time.monotonic() < last[0]
                and getattr(self, 'standby', None) is last[1]
                and last[3] == retain_independent and last[2] == offered)

    def prefetch_standby(self, choice, proposals, *, retain_independent=False):
        """Reserve the demand first and retain the rest as unreserved alternatives."""
        proposals = deque(proposals)
        offered = tuple(proposals)
        if self._repeated_standby_offer(choice, offered, retain_independent):
            # Rescanning would only revisit the already reserved prefix and
            # repeat the cancellation check. Fill the remaining slots instead.
            self._fill_standby()
            return
        self._last_standby_offer = ((time.monotonic() + STANDBY_REOFFER_SECONDS, proposals, offered,
                                     retain_independent) if choice is None else None)
        demand = self.job_dir(choice) if choice is not None else None
        with self.state.cv:
            self.standby = proposals
            views = getattr(self.state,'standby_views',None)
            if views is None:
                views = self.state.standby_views = {}
            views[self.method] = self
            speculative = [t for t in tasks_with_status(self.state,'QUEUED') if t.view.method == self.method
                           and t.status == 'QUEUED' and not t.demand]
        if speculative:
            # The dispatcher may consume the deque while route lookup runs.
            # Cancel only the original still-unstarted speculative tasks.
            identities={(t.proposal.get('configuration_id'),tuple(t.proposal.get('vector',()))) for t in speculative}
            desired={self.job_dir(p) for p in offered
                     if (p.get('configuration_id'),tuple(p.get('vector',()))) in identities}
            with self.state.cv:
                for t in speculative:
                    if (self.standby is proposals and t.status == 'QUEUED' and not t.demand
                            and self.state.tasks.get(t.job) is t
                            and t.job not in desired and t.job != demand
                            and not (retain_independent and t.proposal.get('origin', {}).get('kind')
                                     != 'CHAIN_LOOKAHEAD_IF_PREVIOUS_PASSES')):
                        self._cancel(t)
        if choice is not None and self._enqueue_demand(choice) is False:
            with self.state.cv:
                # Queued reservations can be reassigned to demand. Running jobs retain theirs.
                t = (next((t for t in reversed(speculative) if t.status == 'QUEUED'
                           and not t.demand and t.job != demand), None) if self._budget_reserved() else None)
                if t is not None:
                    self._cancel(t)
            if t is not None:
                self._enqueue_demand(choice)
        self._fill_standby()

    def _budget_reserved(self):
        cap = self.state.budgets.get(self.method)
        return type(cap) is int and self.state.existing.get(self.method, 0)+self.state.reserved[self.method] >= cap

    def _standby_capacity(self):
        return self.capacity

    def _standby_headroom(self):
        return 1

    def _standby_has_capacity(self):
        s = self.state
        return s.active + queued_count(s,'q3') < self._standby_capacity() + self._standby_headroom()

    def _standby_probe_ready(self):
        if getattr(self, '_awaiting_probe_revision', None) != getattr(self.state, 'probe_revision', 0):
            return True
        retry_at = getattr(self, '_standby_probe_retry_at', None)
        return retry_at is not None and time.monotonic() >= retry_at

    def _standby_method_turn(self):
        """Shared speculative window: prioritize the least supplied active method."""
        s = self.state
        competing = [method for method,view in getattr(s,'standby_views',{}).items()
                     if method != self.method and getattr(view,'standby',None)
                     and not view._budget_reserved()
                     and view._standby_probe_ready()]
        # Fairness reserves the last shared positions. An idle selector
        # must not hold an otherwise empty window hostage.
        remaining=self._standby_capacity()+self._standby_headroom()-s.active-queued_count(s,'q3')
        if not competing or remaining>len(competing):
            return True
        mine=queued_count(s,'speculative',self.method)
        if strict_q3_point_order(self) and getattr(self, 'standby', None):
            # The fewest waiting reservations still decides first; among
            # methods with equal backlogs the smallest next point goes first.
            # A point-only turn let one method's slow-to-start work (FULL_PF
            # behind phased launch and startup observation) take every freed
            # position while ready PR_DF/TRUNCATED_PF standby stayed outside
            # the queue: on 2026-12-09 node CPU fell from 92% to 46% (H6)
            # and from 61% to 28% (H8). The ready queue keeps the strict order.
            from .rpe_q3_timing import strict_q3_order
            key = (mine, strict_q3_order(self.standby[0]))
            return all(key <= (queued_count(s,'speculative',method),
                               strict_q3_order(s.standby_views[method].standby[0])) for method in competing)
        return all(mine<=queued_count(s,'speculative',method) for method in competing)

    def _standby_can_fill(self):
        return (getattr(self, 'standby', None) and not self.state.failure and not self.state.closed
                and self._standby_method_turn() and self._standby_has_capacity())

    def _standby_has_task(self, proposal):
        """An already reserved, running or finished proposal needs no _enqueue.

        The selector re-offers its whole standby each cycle. Skipping these
        avoids per-dependency ledger reads and a false refill record.
        """
        job = self.job_dir(proposal)  # route lookup stays outside the lock
        with self.state.cv:
            if job in getattr(self.state, 'settled_standby_jobs', ()):
                # A PASS/FAIL/INCONCLUSIVE row is terminal. Its result is
                # adopted through the ordinary answer path, never by standby.
                return True
            task = self.state.tasks.get(job)
            return task is not None and task.status != 'CANCELLED'

    def _fill_standby(self):
        # Prepare the next jobs while the current ones run. Advance past
        # duplicates and holds so a completion never revisits the same work.
        before = self.state.metrics['submitted']
        while True:
            with self.state.cv:
                if not self._standby_can_fill():
                    break
                proposal = self.standby.popleft()
            if self._standby_has_task(proposal):
                continue
            if self._enqueue(proposal) is False:
                with self.state.cv:
                    if self._budget_reserved() or self._user_stop_requested():
                        self.standby.clear()
                        break
        added = self.state.metrics['submitted'] - before
        if added:
            self._standby_refilled(added)

    def _standby_refilled(self, added):
        self.log(event='Q3_STANDBY_REFILL', added=added, remaining=len(self.standby))
        with self.state.cv:
            entry = self._selector_status_entry()
            entry.update(last_refill_epoch=time.time(), last_refill_added=added,
                         refilled_total=entry.get('refilled_total', 0) + added)

    def _selector_status_entry(self):
        # Caller holds the shared condition.
        notes = getattr(self.state, 'selector_status', None)
        if notes is None:
            notes = self.state.selector_status = {}
        return notes.setdefault(self.method, {})

    def note_selector_status(self, **fields):
        """Record this method selector's own state for CONTROLLER_STATUS.json."""
        with self.state.cv:
            self._selector_status_entry().update(fields)

    def note_search_progress(self, key, summary):
        """Record advisory search progress (per method, or κ families) for CONTROLLER_STATUS.json."""
        with self.state.cv:
            progress = getattr(self.state, 'search_progress', None)
            if progress is None:
                progress = self.state.search_progress = {}
            progress[key] = dict(summary, observed_epoch=time.time())

    def _selector_status_snapshot(self):
        """Copy the selector notes and their standby queues (caller holds the shared condition)."""
        s = self.state
        notes = {method: dict(note) for method, note in getattr(s, 'selector_status', {}).items()}
        for method, view in getattr(s, 'standby_views', {}).items():
            standby = getattr(view, 'standby', None)
            notes.setdefault(method, {}).update(
                standby_remaining=len(standby) if standby is not None else 0,
                awaiting_dry_checks=not view._standby_probe_ready(),
                queued_speculative=queued_count(s, 'speculative', method),
                queued_demand=queued_count(s, 'demand', method),
                budget_reserved=view._budget_reserved())
        return notes

    def await_selector_inputs(self, ready, stopped):
        """Wait for selector inputs while reserving the already offered standby.

        A selector that waits for a small point's inputs makes no new offer.
        Dry-checked standby reservations still advance one check window at a
        time, so the wait itself must keep refilling. Before this, an input
        wait stopped the deferred backfill after its first window (H8 part on
        cpucluster041, 2026-12-09: about 3,600 ready PR_DF proposals stayed
        unreserved for about 50 minutes with most CPUs idle).

        ``ready`` and ``stopped`` are evaluated under the shared condition.
        """
        state = self.state
        next_fill = 0.
        waiting = False
        try:
            while True:
                with state.cv:
                    if ready():
                        return True
                    if stopped():
                        return False
                    if not waiting:
                        waiting = True
                        self._selector_status_entry().update(phase='AWAITING_INPUTS', phase_epoch=time.time())
                    now = time.monotonic()
                    if now < next_fill:
                        state.cv.wait(min(.5, next_fill - now))
                        continue
                    if not self._standby_can_fill():
                        # Some refill conditions (a dry-check retry time) do not notify.
                        state.cv.wait(.5)
                        continue
                next_fill = time.monotonic() + SELECTOR_WAIT_REFILL_SECONDS
                self._fill_standby()
        finally:
            if waiting:
                self.note_selector_status(phase='SELECTING', phase_epoch=time.time())

    def search_profile(self, configuration_id):
        route = self.route(configuration_id) or {}
        return (route.get('kind'), route.get('interpreter'), route.get('view_commit'),
                self.dp_workers, self.prefix_cache_directory)

    def search_profile_for_proposal(self, proposal):
        return self.search_profile(proposal['configuration_id'])

    def search_observations(self):
        with self.state.cv:
            return list(self.state.observations.get(self.method, ()))

    def _cancel(self,t, *, cancellation=None, retained=None):
        transition_task(self.state,t,'CANCELLED');self.state.reserved[t.view.method]-=1
        self.state.metrics['queued_retained' if retained else 'queued_cancelled']+=1;t.event.set()
        self.state.cv.notify_all()
        if retained:
            t.view.log(event=retained,job=t.job.name)
        else:
            cancellation=dict(cancellation or {})
            cancellation.setdefault('reason','SPECULATION_RETIRED')
            t.view.log(event='CANCEL_QUEUED',job=t.job.name,cancellation=cancellation)

    def hold_configuration(self,proposal,answer):
        super().hold_configuration(proposal,answer)
        with self.state.cv:
            for task in tasks_with_status(self.state,'QUEUED'):
                if task.owner==(self.method,proposal['configuration_id']):
                    self._cancel(task, cancellation=dict(reason='CONFIGURATION_HELD',
                                                         detail=answer.get('reason')))
            self.state.cv.notify_all()  # running workers finish and preserve their outcomes

    def _dispatch(self):
        s=self.state
        while True:
            with s.cv:
                queue=list(tasks_with_status(s,'QUEUED'))
                if s.closed and not queue:return
                if s.failure or not queue or s.active>=self.capacity:
                    s.cv.wait(.1);continue
                t=min(queue,key=lambda t:(not t.demand,s.owner_clock.get(t.owner,-1),t.enqueue))
                s.clock+=1;s.owner_clock[t.owner]=s.clock;transition_task(s,t,'RUNNING');t.speculative=not t.demand;s.active+=1
                s.peak_active=max(s.peak_active,s.active)
                s.cv.notify_all()  # the dispatch may empty the queue with spare slots
            self._start(t)

    def _user_stop_requested(self):
        """Stop intake and release only unassigned work; preserve remote owners."""
        if not (self.run_dir/'STOP_REQUESTED.json').exists():return False
        from .rpe_q3_coordinator import rpc_lock

        with rpc_lock(self.state.cv):
            for task in tasks_with_status(self.state,'QUEUED'):
                self._cancel(task, cancellation=dict(reason='USER_STOP_REQUESTED'))
            self.state.cv.notify_all()
        return True

    def _stop_after_failure(self,error):
        # Persistence/start failure stops new launches; existing children finish.
        notify=getattr(self.state,'failure_callback',None)
        if notify is not None:notify(error)
        with self.state.cv:
            if self.state.failure is None:self.state.failure=str(error)
            if isinstance(error,BaseException)and getattr(self.state,'primary_exception',None)is None:
                self.state.primary_exception=error
            for task in tasks_with_status(self.state,'QUEUED'):
                if task.status=='QUEUED':
                    task.error=str(error)
                    try:self._cancel(task, cancellation=dict(reason='EXECUTOR_FAILURE'))
                    except OSError:pass  # the queue event is already released
            self.state.cv.notify_all()

    def _candidate_ready_fields(self, configuration):
        """Signal-ready to first Q3 launch of an H-chain candidate, once."""
        marks = getattr(self, 'hchain_candidate_ready', None)
        mark = marks.pop(configuration, None) if marks else None
        if mark is None:
            return {}
        ready, signal = mark
        fields = dict(candidate_ready_to_launch_seconds=time.monotonic()-ready)
        if signal is not None:
            fields['signal_to_candidate_ready_seconds'] = signal
        return fields

    def _start(self,t):
        s=self.state;v=t.view;job=t.job;start=time.time();proc=None
        t.started_monotonic = time.monotonic()
        try:
            job.mkdir(parents=True,exist_ok=True)
            if not(job/'REQUEST.json').exists():_write(job/'REQUEST.json',v.request(t.proposal,job,t.rule))
            # A crash in the Popen -> LAUNCH interval is unresolved, never a retry.
            _write(job/'STARTING.json',dict(parent_pid=os.getpid(),epoch=start,automatic_retry=False))
            proc=v.run_adapter(job,t.rule,'execute');t.started=True
            with self.lock:self.uncounted.add(job)
            with s.cv:
                s.metrics['launched']+=1;s.by_method.setdefault(v.method,Counter())['launched']+=1
                s.pids[job]=proc.pid
                if t.speculative:s.metrics['speculative_launched']+=1
            _write(job/'LAUNCH.json',dict(pid=proc.pid,started=start,kind=t.rule['kind']))
            v.log(event='LAUNCH',job=job.name,configuration=t.proposal['configuration_id'],
                  pid=proc.pid,queue_wait_seconds=time.monotonic()-t.enqueue,active=s.active,demand=not t.speculative,
                  **self._candidate_ready_fields(t.proposal['configuration_id']))
        except Exception as exc:
            t.error=repr(exc);self._stop_after_failure(exc)
            O.record_runtime_error(self.run_dir,exc,'Q3_START',job=job.name)
            if proc is None:self._finished(t,None,start);return
            # Popen succeeded: retain its slot and wait even if LAUNCH could not save.
        def wait():
            code=None
            try:
                code=proc.wait()
                _write(job/'PROCESS_RETURN.json',dict(returncode=code if code>=0 else None,signal=-code if code<0 else None,
                                                    wall_seconds=time.time()-start,automatic_retry=False))
            except Exception as exc:
                t.error=repr(exc);self._stop_after_failure(exc)
                O.record_runtime_error(self.run_dir,exc,'Q3_WAIT',job=job.name)
            finally:self._finished(t,code,start)
        thread=threading.Thread(target=wait,name='rpe-wait-'+job.name,daemon=False)
        with self.lock:self.waiters.append(thread)
        thread.start()

    def _finished(self,t,code,start):
        s=self.state
        with s.cv:
            transition_task(s,t,'DONE');s.active-=1;s.pids.pop(t.job,None);s.metrics['finished']+=1
            t.finished_at = time.monotonic()
            try:t.view.log(event='EXIT',job=t.job.name,returncode=code,error=t.error,wall_seconds=time.time()-start)
            except OSError as exc:
                t.error=repr(exc);self._stop_after_failure(exc)
                O.record_runtime_error(self.run_dir,exc,'Q3_EXIT_RECORD',job=t.job.name)
            finally:
                if code == 0 and not t.error:
                    self._note_scaled_completion(t.view.method, t.job, t.proposal['origin'])
                t.event.set()
                s.cv.notify_all()

    def _note_scaled_completion(self, method, job, origin):
        from .rpe_scaled_shots import RULE
        if (origin.get('kind') == RULE and job not in self.state.adopted_jobs
                and job not in self.state.unmatched_scaled_completions[method]):
            self.state.scaled_completions[method][job] = None

    def scaled_completion_pending(self):
        return bool(self.state.scaled_completions[self.method])

    def enable_arrival_adoption(self, enabled=True):
        """Adopt this selector's later-point standby results as they arrive.

        Only the fixed unlimited exploratory selector enables this
        (rpe_scaled_shots.run). There a series' decisions depend only on its
        own results, so the order of adoption does not change any outcome.
        The selector advances the series at once instead of leaving it, and
        the CPU, idle until the result's point is selected.
        """
        self.adopt_deferred_on_arrival = bool(enabled)

    def pending_scaled_registration(self):
        """Only arrivals awaiting a proposal, never already adopted replays."""
        with self.state.cv:
            history = self.state.scaled_adopted_history[self.method]
            unmatched = self.state.unmatched_scaled_completions[self.method]
            return frozenset(cid for job, cid in unmatched.items() if job not in history)

    def refresh_scaled_completions(self, configuration_ids, *, proposals=()):
        """Queue accepted history only when its allocations are registered."""
        restored = {}
        if getattr(self, 'scaled_registration_replay', False):
            route = self.selection_routes()
            staged_paths = getattr(self, 'registration_owner_paths', {})
            self.registration_owner_paths = {}
            jobs = {}
            for proposal in proposals:
                cid = proposal['configuration_id']
                vector = proposal['vector']
                current = route(cid) or {}
                checked_route, checked_paths = staged_paths.get(cid, (None, {}))
                job = checked_paths.get(vector) if checked_route is current else None
                if job is None:
                    job = self._allocation_job_dir(cid, vector, current)
                jobs[job.name] = job
            # As with the ordinary replay cache, an adopted scientific
            # result is immutable. Look up only jobs not already seen in
            # this controller, including jobs adopted since the last wave.
            history = self.state.scaled_adopted_history[self.method]
            restored = {job: history[job] for job in jobs.values() if job in history}
            missing = [name for name, job in jobs.items() if job not in restored]
            if missing:
                restored.update((jobs[name], row) for name, row in
                                self.store.adopted_scaled_results_for_jobs(self.method, missing).items())
        with self.state.cv:
            inbox = self.state.scaled_completions[self.method]
            deferred = self.state.unmatched_scaled_completions[self.method]
            for job, configuration in tuple(deferred.items()):
                if configuration in configuration_ids:
                    del deferred[job]
                    inbox[job] = None
            if restored:
                self.state.scaled_adopted_history[self.method].update(restored)
                inbox.update(dict.fromkeys(restored))

    def enable_selector_replay_index(self, plan_sha256):
        """The H-chain entry has already verified the fixed PLAN bytes."""
        if not hasattr(self, 'store'):
            return
        from . import rpe_selector_replay_index
        from .rpe_q3_store import digest

        validator = digest([rpe_selector_replay_index.ANSWER_VERSION, self.computation_source])
        def failed(report, error):
            details = dict(report)
            method = details.pop('method', None)
            try:
                (self.for_method(method) if method else self).log(
                    event='Q3_SELECTOR_REPLAY_INDEX_MISMATCH', **details)
            finally:
                from .rpe_q3_worker import atomic
                try:
                    atomic(self.run_dir/'STOP_REQUESTED.json',
                           dict(reason='Q3_SELECTOR_REPLAY_INDEX_MISMATCH', requested_epoch=time.time()),
                           publish_once=True)
                except FileExistsError:
                    pass
                finally:
                    self._stop_after_failure(error)
        self.state.selector_replay_index = rpe_selector_replay_index.SelectorReplayIndex(
            self.run_dir, plan_sha256, validator, failed, verify_batch=self._audit_index_batch)
        self.state.selector_replay_index.check_external_failure()
        self.state.selector_replay_index.recover_pending(self._resume_index_audit,
                                                        stamps_for=self._resume_index_stamps)

    @staticmethod
    def _replay_audit_stamp(job, replay):
        # Preserve the exact accepted-ledger identity. Also invalidate a
        # receipt if the raw request/return/outcome file was replaced.
        markers = []
        for name in ('REQUEST.json', 'PROCESS_RETURN.json', 'OUTCOME.json'):
            st = (job/name).stat()
            markers.append([st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns])
        return dict(identity=list(ConcurrentExecutor._replay_identity(replay)), files=markers)

    def _resume_index_stamps(self, references):
        rows = self.store.replay_audit_rows(ref['job'] for ref in references if 'job' in ref)
        stamps = {}
        for ref in references:
            method, jid = ref['method'], ref.get('job')
            row = rows.get(jid)
            if row is not None and row['method'] == method:
                try:
                    stamps[method, jid] = self._replay_audit_stamp(self.run_dir/'jobs'/method/jid, row)
                except OSError:
                    pass  # Full validation or retry rather than a skip.
        return stamps

    def _audit_index_batch(self, references, read_reference, closing):
        """Bracket the existing full checks with two short ledger snapshots."""
        from .rpe_selector_replay_index import STALE_IDENTITY

        jobs = [ref['job'] for ref in references]
        # Only this private view (and its method copies) sees the first
        # snapshot. No transaction spans file reads or exact validation.
        view = copy(self)
        view._audit_rows = self.store.replay_audit_rows(jobs)
        provisional = []
        for ref in references:
            if closing.is_set():
                break
            try:
                entry = read_reference(ref)
                result = view._resume_index_audit(ref['method'], entry)
                # Only a potential mismatch needs the full answer for its
                # report. Do not retain a whole batch of large fractions.
                provisional.append((entry if result is False else ref, result))
                del entry
            except Exception:
                provisional.append(None)  # retry just this item on the ordinary path
        after = self.store.replay_audit_rows(jobs)
        for i, job in enumerate(jobs[:len(provisional)]):
            if after.get(job) != view._audit_rows.get(job):
                provisional[i] = references[i], STALE_IDENTITY
        return provisional

    def _current_index_identity(self, job, replay):
        rows = getattr(self, '_audit_rows', None)
        if rows is None:
            rows = self.store.replay_audit_rows([job.name])
        current = rows.get(job.name)
        return (current is not None and current['method'] == self.method
                and self._replay_identity(current) == self._replay_identity(replay))

    def _resume_index_audit(self, method, entry):
        from .rpe_selector_replay_index import decode_answer, STALE_IDENTITY
        from .rpe_q3_evaluation import request_policy
        from .rpe_q3_store import digest
        view = self.for_method(method)
        job = self.run_dir/'jobs'/method/entry['job']
        names = ('request_sha256', 'completion_sha256', 'attempt_id', 'outcome_status')
        replay = dict(zip(names, entry['identity']))
        if not view._current_index_identity(job, replay):
            return STALE_IDENTITY
        before = self._replay_audit_stamp(job, replay) if (job/'OUTCOME.json').is_file() else None
        request = O.load_json(job/'REQUEST.json')
        if digest(request) != replay['request_sha256']:
            raise ValueError('Cannot validate indexed REQUEST against accepted hash')
        key = request['configuration_id'], O.interleave(request['N_X'], request['N_Y'])
        if [key[0], list(key[1])] != entry['key']:
            raise ValueError('Cannot reconstruct indexed configuration and vector')
        view.route = lambda cid: request['route']
        view.expected_for = lambda cid, route: request['expected']
        view.q3_evaluation_policy = request_policy(request)
        proposal = dict(configuration_id=key[0], vector=key[1],
                        cost=None if request['cost'] is None else O.frac(request['cost']),
                        origin=request.get('origin'))
        if (view._replay_route_key(proposal) != entry['route']
                or digest(view._transfer_validation_key(proposal, request)) != entry['validation']
                or entry['cost'] != request.get('cost')):
            raise ValueError('Cannot reconstruct indexed validation context')
        return view._audit_indexed_replay(job, replay, proposal, decode_answer(entry['answer']),
                                           request=request, initial_stamp=before)

    def verify_selector_replay_index(self):
        if index := getattr(self.state, 'selector_replay_index', None):
            index.verify_all()
            self.log(event=('Q3_SELECTOR_REPLAY_INDEX_UNVERIFIED' if index.unverified else
                            'Q3_SELECTOR_REPLAY_INDEX_VERIFIED'), audited=len(index.scheduled),
                     disabled=index.disabled, unverified=index.unverified)

    def _replay_route_key(self, proposal):
        from .rpe_q3_store import digest
        cid = proposal['configuration_id']
        route = self.route(cid)
        if not route or route.get('kind') not in ('hchain_scoped_q3', 'artificial'):
            return None
        # Only the effective candidate's route matters. Do not repeatedly
        # hash the entire scope's configuration table for each saved job.
        fields = self.prior_route_fields(route, cid)
        if route.get('kind') == 'hchain_scoped_q3' and re.fullmatch(
                r'[0-9a-f]{40}', route.get('view_commit') or ''):
            fields['route'].pop('interpreter', None)
            fields['route'].pop('view', None)
        return digest([fields, self.expected_for(cid, route),
                       getattr(self, 'q3_evaluation_policy', None)])

    def _index_adopted_replay(self, job, replay, proposal, request, answer):
        from .rpe_selector_replay_index import encode_answer
        from .rpe_q3_store import digest
        index = getattr(self.state, 'selector_replay_index', None)
        if index is None or index.disabled or not index.cache_available or answer.get('source') == 'ACCEPTED_CENTRAL_SUMMARY':
            return
        try:
            route = self._replay_route_key(proposal)
            if route is None or not all(self._replay_identity(replay)):
                return
            entry = dict(job=job.name, identity=list(self._replay_identity(replay)),
                         key=[request['configuration_id'], list(O.interleave(request['N_X'], request['N_Y']))],
                         cost=request.get('cost'), origin={'kind': (request.get('origin') or {}).get('kind')},
                         route=route, validation=digest(self._transfer_validation_key(proposal, request)),
                         answer=encode_answer(dict(answer, calls=0, allocation_rule='RPE_SCALED_SHOTS_V1',
                                                   same_run_adopted_history=True)))
            index.remember(self.method, entry)
        except (OSError, ValueError, KeyError, TypeError, ArithmeticError):
            pass

    def _index_replay_hit(self, job, replay, entry, reference, proposal_for):
        from .rpe_selector_replay_index import decode_answer
        from .rpe_q3_store import digest
        index = self.state.selector_replay_index
        if index.disabled:
            return None
        try:
            key = entry['key'][0], tuple(entry['key'][1])
            proposal = proposal_for(key)
            if (proposal is None or self.job_dir(proposal) != job
                    or key[0] != replay['configuration_id']
                    or self._replay_route_key(proposal) != entry['route']
                    or (not getattr(self, 'exploratory_cost', False)
                        and (entry['cost'] is None or O.frac(entry['cost']) != proposal['cost']))
                    or digest(self._transfer_validation_key(proposal, dict(origin=entry['origin']))) != entry['validation']):
                return None
            answer = decode_answer(entry['answer'])
            if answer['status'] != replay['outcome_status'] or answer.get('calls') != 0:
                return None
        except (OSError, ValueError, KeyError, TypeError, ArithmeticError):
            return None
        # The verified metadata binds the effective route, expected identity
        # and proposal. The audit reconstructs them from the immutable
        # REQUEST, as on crash recovery, without retaining giant answers in
        # queued closures.
        try:
            stamp = self._replay_audit_stamp(job, replay)
        except OSError:
            return None
        if not index.verify_later(reference, self._resume_index_audit, stamp=stamp):
            return None
        nx, ny = O.split(key[1])
        self._remember_replay(job, replay, proposal,
                              dict(N_X=nx, N_Y=ny, cost=entry['cost'], origin=entry['origin']), answer, indexed=True)
        result = dict(answer)
        if replay.get('scaled_cycle_boundary'):
            result['scaled_cycle_boundary_attempt'] = replay['attempt_id']
        return key, result

    def _audit_indexed_replay(self, job, replay, proposal, answer, *, request=None, initial_stamp=None):
        from .rpe_q3_store import digest
        from .rpe_selector_replay_index import STALE_IDENTITY
        if request is None and not self._current_index_identity(job, replay):
            return STALE_IDENTITY
        if request is None:
            request = O.load_json(job/'REQUEST.json')
        if (digest(request) != replay['request_sha256']
                or self.job_dir(proposal) != job
                or not self.same_route(job, proposal['configuration_id'], request=request)):
            raise ValueError('Cannot validate indexed route and REQUEST')
        if not (job/'OUTCOME.json').is_file():
            actual = self.accepted_summary(job, proposal, request=request)
            if actual is None:
                raise ValueError('Cannot validate indexed result from accepted summary')
            equal = all(actual[k] == answer[k] for k in ('status', 'MSE_lower', 'MSE_upper'))
            stamp = True  # No raw-file stamp; no subsequent shortcut.
        else:
            stamp = initial_stamp if initial_stamp is not None else self._replay_audit_stamp(job, replay)
            receipt = O.load_json(job/'PROCESS_RETURN.json')
            if receipt.get('returncode') != 0 or receipt.get('signal') is not None:
                raise ValueError('Cannot validate indexed process receipt')
            actual = O.Executor.ingest(self, job, proposal, calls=0)
            if stamp != self._replay_audit_stamp(job, replay):
                raise OSError('Indexed input files changed during validation')
            equal = dict(actual, calls=0, allocation_rule='RPE_SCALED_SHOTS_V1',
                         same_run_adopted_history=True) == answer
        # A real mismatch can stop this part only for the same accepted key.
        # A legitimate requeue/replacement is simply a cold index miss.
        if not self._current_index_identity(job, replay):
            return STALE_IDENTITY
        return stamp if equal else False

    def _prefetch_replay(self, job, replay, *, allow_index=True):
        """Only filesystem work, never selector state, adoption or charging."""
        from .rpe_q3_store import digest
        try:
            raw = (job/'OUTCOME.json').is_file()
            index = self.state.selector_replay_index
            hit = index.lookup(self.method, job.name, self._replay_identity(replay)) if raw and allow_index else None
            if hit is not None:
                entry, reference = hit
                return dict(raw=raw, entry=entry, reference=reference)
        except (OSError, ValueError, KeyError, TypeError):
            return None  # The canonical path determines the metadata error.
        try:
            request = O.load_json(job/'REQUEST.json')
            if digest(request) != replay['request_sha256']:
                return dict(invalid=True)
        except (OSError, ValueError, KeyError, TypeError, ArithmeticError):
            return dict(invalid=True)
        # A cache miss may belong to a configuration whose allocation table
        # has not even been registered yet. Prefetch only its compact REQUEST
        # (which the selector needs to defer it); do not read/decode the raw
        # outcome or process receipt before proposal_for says it is usable.
        return dict(raw=raw, request=request)

    def _prefetch_registered_outcome(self, job, prepared):
        """Parallel raw reads only for allocations registered by the selector."""
        try:
            marker = self._outcome_marker(job)
            receipt = O.load_json(job/'PROCESS_RETURN.json')
            prepared.update(marker=marker, receipt=receipt)
            if receipt.get('returncode') == 0 and receipt.get('signal') is None:
                prepared['decoded'] = O.job_outcome(job)
        except (OSError, ValueError, KeyError, TypeError, ArithmeticError, AttributeError):
            pass  # The canonical path retries any missing optional predecode.
        return prepared

    def _prefetched_replays(self, jobs, history, enabled, proposal_for):
        if not enabled:
            yield from ((i, job, None) for i, job in enumerate(jobs))
            return
        # One bounded batch per method. Only adopted rows can be prefetched;
        # live completions retain their original sequential adoption path.
        with ThreadPoolExecutor(max_workers=16, thread_name_prefix='rpe-replay-read') as pool:
            for start in range(0, len(jobs), 16):
                batch = jobs[start:start+16]
                if self._controller_rollover_requested():
                    yield start, batch[0], None
                    return
                futures = {job: pool.submit(self._prefetch_replay, job, history[job])
                           for job in batch if job in history and job not in self.state.scaled_replay_memo}
                prepared = {job: future.result() for job, future in futures.items()}
                outcomes = {}
                # The selector owns proposal_for and its registration table.
                # Do not consult it from I/O threads or predecode unmatched
                # raw outcomes. Keep each batch's original yield order.
                for job, value in prepared.items():
                    if value is None or not value.get('raw') or 'request' not in value:
                        continue
                    request = value['request']
                    try:
                        key = request['configuration_id'], O.interleave(request['N_X'], request['N_Y'])
                    except (KeyError, TypeError, ValueError):
                        continue  # Leave the ordinary validation unchanged.
                    if proposal_for(key) is not None:
                        outcomes[job] = pool.submit(self._prefetch_registered_outcome, job, value)
                for offset, job in enumerate(batch):
                    yield start+offset, job, outcomes[job].result() if job in outcomes else prepared.get(job)
                self.state.selector_replay_index.flush()

    def read_scaled_completions(self, proposal_for, *, boundary_proposals=None, stopped=None):
        """Read published completions and validated same-RUN adopted history.

        Already adopted results must reveal their next grid heads BEFORE
        speculative allocation. Nothing here re-adopts or re-executes them.
        """
        between_cycles = boundary_proposals is not None
        if between_cycles:
            # Leave any unverified work in the ordinary selector's inbox.
            jobs, history = tuple(boundary_proposals), {}
        else:
            with self.state.cv:
                jobs = tuple(self.state.scaled_completions[self.method])
                self.state.scaled_completions[self.method].clear()
                history = self.state.scaled_adopted_history[self.method]
        # The background boundary reader has a fixed proposal set. Stage
        # its adoption commits before exposing any to the next selector.
        boundary_adoptions = [] if between_cycles and getattr(self.store, 'ledger_journal', None) else None
        restored=adopted=index_hits=memo_hits=0
        began=time.monotonic()
        replay_index = getattr(self.state, 'selector_replay_index', None)
        for index, job, prepared in self._prefetched_replays(
                jobs, history, replay_index is not None and not between_cycles, proposal_for):
            if replay_index is not None and replay_index.error is not None:
                raise replay_index.error
            if between_cycles and stopped():
                break
            if not between_cycles and index % 16 == 0 and self._controller_rollover_requested():
                # Leave unread results in the ledger for the successor.
                # Do not consume the remainder of a historical replay for
                # an invocation that can no longer submit work.
                with self.state.cv:
                    self.state.scaled_completions[self.method].update(dict.fromkeys(jobs[index:]))
                self.log(event='PBS_ROLLOVER_COMPLETION_READ_DEFERRED',
                         examined=index, remaining=len(jobs)-index,
                         seconds=time.monotonic()-began)
                break
            replay=history.get(job)
            if replay is not None and (hit := self._remembered_replay(job, replay, proposal_for)) is not None:
                key, answer = hit
                if answer is None:
                    # A verified allocation can arrive before its cohort.
                    # Defer by the cached key without reopening REQUEST.
                    with self.state.cv:
                        self.state.scaled_completions[self.method].pop(job, None)
                        self.state.unmatched_scaled_completions[self.method][job] = key[0]
                    continue
                restored += 1
                memo_hits += 1
                yield key, answer
                self._after_replay_yield(job, answer, history)
                continue
            if prepared is not None and prepared.get('entry') is not None:
                hit = self._index_replay_hit(job, replay, prepared['entry'], prepared['reference'], proposal_for)
                if hit is not None:
                    key, answer = hit
                    restored += 1
                    index_hits += 1
                    yield key, answer
                    self._after_replay_yield(job, answer, history)
                    continue
                prepared = self._prefetch_replay(job, replay, allow_index=False)
            if prepared is not None and prepared.get('invalid'):
                continue
            raw=prepared['raw'] if prepared is not None else (job/'OUTCOME.json').is_file()
            if not raw and replay is None:
                continue
            if replay is not None:
                try:
                    from .rpe_q3_store import digest
                    request = prepared['request'] if prepared is not None else O.load_json(job/'REQUEST.json')
                    if prepared is None and digest(request)!=replay['request_sha256']:continue
                except (OSError,ValueError,TypeError):
                    continue
            else:
                try:
                    request = O.load_json(job/'REQUEST.json')
                except (OSError, ValueError):
                    if between_cycles:
                        continue
                    raise
            if (replay is None and (request.get('origin') or {}).get('defer_until_selected') is True
                    and not getattr(self, 'adopt_deferred_on_arrival', False)):
                continue  # The ordinary answer path adopts it when selected.
            cid = request['configuration_id']
            key = cid, O.interleave(request['N_X'], request['N_Y'])
            proposal = boundary_proposals[job] if between_cycles else proposal_for(key)
            if between_cycles and (proposal['configuration_id'], tuple(proposal['vector'])) != key:
                continue
            if proposal is None:
                with self.state.cv:
                    if replay is not None or job not in self.state.adopted_jobs:
                        self.state.scaled_completions[self.method].pop(job, None)
                        self.state.unmatched_scaled_completions[self.method][job] = cid
                continue
            if (self.job_dir(proposal) != job or not self.same_route(job, cid,request=request)
                    or (not getattr(self, 'exploratory_cost', False) and
                        (request.get('cost') is None or O.frac(request['cost']) != proposal['cost']))):
                continue
            if replay is not None:
                if raw:
                    try:
                        marker=prepared['marker'] if prepared is not None and 'marker' in prepared else self._outcome_marker(job)
                        receipt=prepared['receipt'] if prepared is not None and 'receipt' in prepared else O.load_json(job/'PROCESS_RETURN.json')
                        if receipt.get('returncode')!=0 or receipt.get('signal') is not None:continue
                        identity=(marker,replay['request_sha256'],replay['completion_sha256'],
                                  self._transfer_validation_key(proposal,request))
                        cache=self.state.scaled_adopted_answers
                        old=cache.get(job)
                        if old is not None and old[0]==identity:
                            answer=dict(old[1])
                        else:
                            previous = getattr(O._PREDECODED_OUTCOME, 'value', None)
                            try:
                                if prepared is not None and 'decoded' in prepared:
                                    O._PREDECODED_OUTCOME.value = (job, prepared['decoded'])
                                answer=O.Executor.ingest(self,job,proposal,calls=0)
                            finally:
                                O._PREDECODED_OUTCOME.value = previous
                            if marker!=self._outcome_marker(job):continue
                            if (answer['status']==replay['outcome_status'] and
                                    answer['MSE_lower'] is not None and answer['MSE_upper'] is not None
                                    and 0<=answer['MSE_lower']<=answer['MSE_upper']):
                                cache[job]=(identity,dict(answer))
                    except (OSError,ValueError,KeyError,TypeError,ArithmeticError):
                        continue
                else:
                    # Preserve the existing exact adopted-summary fallback
                    # only for unavailable raw outcomes.
                    answer=self.accepted_summary(job,proposal,request=request)
                if answer is None or answer['status']!=replay['outcome_status']:continue
                answer=dict(answer,calls=0,allocation_rule='RPE_SCALED_SHOTS_V1',same_run_adopted_history=True)
                remembered = dict(answer)
                if replay.get('scaled_cycle_boundary'):
                    answer['scaled_cycle_boundary_attempt'] = replay['attempt_id']
            else:
                try:
                    receipt = O.load_json(job/'PROCESS_RETURN.json')
                except (OSError, ValueError):
                    if between_cycles:
                        continue
                    raise
                if receipt.get('returncode') != 0 or receipt.get('signal') is not None:
                    continue
                cached = getattr(self, '_cached_transfer_answer', None)
                answer = cached(job, proposal, 0) if cached is not None else None
                if answer is None:
                    if between_cycles:
                        continue
                    answer = O.Executor.ingest(self, job, proposal, calls=0)
            if answer['status'] not in (O.PASS, O.FAIL, 'INCONCLUSIVE'):
                continue
            lower, upper = answer['MSE_lower'], answer['MSE_upper']
            if lower is None or upper is None or not 0 <= lower <= upper:
                continue
            if replay is None:
                if between_cycles:
                    if stopped():
                        break
                    from .rpe_q3_store import digest

                    finalize = self._adopt_answer(job, proposal, answer, boundary_request_sha=digest(request),
                                                  defer_publication=boundary_adoptions is not None)
                    if not finalize:
                        continue
                    if boundary_adoptions is not None:
                        boundary_adoptions.append((job, key, answer, finalize))
                        continue
                    self.take_count(job)
                else:
                    answer['calls'] = self.take_count(job)
                    self._adopt_answer(job, proposal, answer)
                adopted+=1
            else:
                restored+=1
                self._remember_replay(job, replay, proposal, request, remembered)
                if raw:
                    self._index_adopted_replay(job, replay, proposal, request, remembered)
            yield key, answer
            self._after_replay_yield(job, answer, history)
        if boundary_adoptions:
            self._sync_ledger()
            for job, key, answer, finalize in boundary_adoptions:
                finalize()
                self.take_count(job)
                adopted += 1
                yield key, answer
        if index_hits:
            self.log(event='Q3_SELECTOR_REPLAY_INDEX_USED', hits=index_hits, offered=len(jobs))
        if restored or adopted:
            # seconds includes the selector's own work between yielded results.
            self.log(event='Q3_ADOPTED_HISTORY_RESTORED',restored=restored,adopted=adopted,
                     offered=len(jobs),memo_hits=memo_hits,seconds=round(time.monotonic()-began,3),
                     **({'cycle_boundary': True} if between_cycles else {}))


    @staticmethod
    def _replay_identity(replay):
        return tuple(replay.get(name) for name in
                     ('request_sha256', 'completion_sha256', 'attempt_id', 'outcome_status'))

    def _numeric_replay_context(self, proposal):
        # READY installs a fresh route dict for each candidate. Bind the
        # effective inputs, not the identity of that temporary dict. The
        # existing index key covers the pinned evaluator, prepared hashes,
        # binding, expected M and evaluation policy, excluding placement.
        try:
            route = self._replay_route_key(proposal)
        except (OSError, ValueError, KeyError, TypeError, ArithmeticError):
            return None
        if route is None:
            # Legacy template routes have no semantic index key. Keep the
            # original object-identity restriction for those only.
            cid = proposal['configuration_id']
            rule = self.route(cid)
            if rule is None:
                return None
            route = (id(rule), rule, self.expected_for(cid, rule), getattr(self, 'q3_evaluation_policy', None))
        return self.method, self.contract, getattr(self, 'computation_source', None), route

    def _remember_replay(self, job, replay, proposal, request, answer, *, indexed=False):
        """Keep verified exact bounds, never a selector's threshold decision."""
        context = self._numeric_replay_context(proposal)
        if context is None:
            return
        cid = proposal['configuration_id']
        evidence = dict(answer)
        evidence.pop('status', None)  # Original outcome comes from the accepted row.
        evidence.pop('scaled_cycle_boundary_attempt', None)
        evidence.update(calls=0, allocation_rule='RPE_SCALED_SHOTS_V1', same_run_adopted_history=True)
        self.state.scaled_replay_memo[job] = dict(
            identity=self._replay_identity(replay), context=context,
            key=(cid, O.interleave(request['N_X'], request['N_Y'])), cost=request.get('cost'),
            origin=(request.get('origin') or {}).get('kind'),
            validation=self._transfer_validation_key(proposal, request), evidence=evidence, indexed=indexed)

    def _remembered_replay(self, job, replay, proposal_for):
        memo = self.state.scaled_replay_memo.get(job)
        if memo is None or memo['identity'] != self._replay_identity(replay):
            return None
        index = getattr(self.state, 'selector_replay_index', None)
        if memo.get('indexed') and (index is None or index.disabled):
            return None  # No further use of a disabled optional index.
        key = memo['key']
        if replay.get('configuration_id', key[0]) != key[0]:
            return None
        proposal = proposal_for(key)
        if proposal is None:
            return key, None
        if (proposal['configuration_id'], tuple(proposal['vector'])) != key or self.job_dir(proposal) != job:
            return None
        if (self._numeric_replay_context(proposal) != memo['context']
                or (not getattr(self, 'exploratory_cost', False)
                    and (memo['cost'] is None or O.frac(memo['cost']) != proposal['cost']))
                or self._transfer_validation_key(proposal, dict(origin=dict(kind=memo['origin']))) != memo['validation']):
            return None
        # absorb() always classifies these numbers against the current
        # threshold and uses the current row's price and cutoff.
        answer = dict(memo['evidence'], status=replay['outcome_status'])
        if replay.get('scaled_cycle_boundary'):
            answer['scaled_cycle_boundary_attempt'] = replay['attempt_id']
        return key, answer

    def _after_replay_yield(self, job, answer, history):
        if answer.get('scaled_cycle_boundary_attempt'):
            with self.state.cv:
                # The selector has seen this handoff. Later slices can use
                # their usual same-RUN history instead of replaying it anew.
                if self.state.scaled_boundary_history[self.method].pop(job, None) is not None:
                    if history is self.state.scaled_boundary_history[self.method]:
                        self.state.scaled_adopted_answers.pop(job, None)
                        self.state.scaled_replay_memo.pop(job, None)

    def _monitor(self):
        s=self.state
        check_owners = getattr(self, '_check_worker_contact', None)
        next_check = 0
        next_lock_report = time.monotonic() + SHARED_LOCK_PROFILE_SECONDS
        while True:
            with s.cv:
                pids=list(s.pids.values());closed=s.closed;external=list(s.external.items())
            if closed:return
            for job,launch in external:
                if(job/'PROCESS_RETURN.json').exists()or not self.alive(launch,job):
                    with s.cv:
                        if job in s.external:
                            del s.external[job];s.pids.pop(job,None);s.active-=1
                            self.for_method(job.parent.name).log(event='RESUME_EXIT',job=job.name)
                            s.cv.notify_all()
            rss=sum(_tree_rss(p)for p in pids)
            with s.cv:s.peak_RSS_KiB=max(s.peak_RSS_KiB,rss)
            if check_owners is not None and time.monotonic() >= next_check:
                if index := getattr(s, 'selector_replay_index', None):
                    index.check_external_failure()
                check_owners()
                if getattr(self, '_worker_services_ready', False):
                    self._supervise_worker_services()
                next_check = time.monotonic() + 5
            if time.monotonic() >= next_lock_report:
                self._report_shared_lock_profile()
                next_lock_report = time.monotonic() + SHARED_LOCK_PROFILE_SECONDS
            s.monitor_stop.wait(.1)

    def _report_shared_lock_profile(self):
        """Log where the shared condition was held or awaited since the last report."""
        profile = getattr(self.state.cv, 'lock_profile', None)
        summary = None if profile is None else profile.drain()
        if summary is not None:
            try:
                self.log(event='SHARED_LOCK_PROFILE', **summary)
            except (OSError, TypeError, ValueError):
                pass  # Diagnostics never stop the owned-process monitor.
        from .rpe_q3_store import QUEUE_STORE_PROFILE
        store = None if QUEUE_STORE_PROFILE is None else QUEUE_STORE_PROFILE.drain()
        if store is not None:
            try:
                self.log(event='QUEUE_STORE_PROFILE', **store)
            except (OSError, TypeError, ValueError):
                pass

    def has_spare_slot(self, *, allow_queued_speculation=False):
        with self.state.cv:
            return (not self.state.failure and self.state.active < self.capacity
                    and not queued_count(self.state,'demand' if allow_queued_speculation else 'all'))

    def _can_take_ready_candidates(self):
        return self.has_spare_slot()

    def _controller_rollover_requested(self):
        part = getattr(self, '_controller_rollover_part', None)
        if part is None:
            return False
        from .rpe_pbs_attempt_control import controller_rollover_requested, local_controller_rollover_requested

        if getattr(self, '_local_controller_rollover', False):
            return local_controller_rollover_requested(part)
        from .rpe_pbs_pending_q3 import scope
        return controller_rollover_requested(part) or scope(part) is not None

    def _report_handoff_requested(self):
        """Report deferral only: a live switch, or a PBS release whose successor replays the ledger."""
        if self._controller_rollover_requested():
            return True
        part = getattr(self, '_controller_rollover_part', None)
        if part is None or getattr(self, '_local_controller_rollover', False):
            return False
        from .rpe_pbs_attempt_control import release_handoff_requested

        return release_handoff_requested(part)

    def _wait_for_task(self, task):
        """Wake for fresh work when a slot is available, or for completed results."""
        s = self.state
        ready_pending = getattr(self, 'ready_pending', None)
        completion_pending = getattr(self, 'completion_pending', None)
        self.log(event='DEPENDENCY_WAIT_START', job=task.job.name)
        try:
            if ready_pending is None and completion_pending is None and not getattr(self, 'standby', None):
                if getattr(self, '_controller_rollover_part', None) is None:
                    task.event.wait()
                    return True
                while not task.event.wait(.25):
                    if self._controller_rollover_requested():
                        return False
                return True

            def fresh_ready():
                return ready_pending is not None and ready_pending() and self._can_take_ready_candidates()

            def reselect():
                if completion_pending is not None and completion_pending():
                    return 'Q3_WAIT_YIELD_FOR_COMPLETION'
                if fresh_ready():
                    return 'Q3_WAIT_YIELD_FOR_READY'
                return None

            next_advisory = 0.0
            next_rollover = 0.0
            while True:
                if task.event.is_set():
                    return True
                if time.monotonic() >= next_rollover:
                    # The request is a shared-filesystem read; keep it out
                    # of the controller's shared lock and poll it at the
                    # same cadence as the plain wait above.
                    if self._controller_rollover_requested():
                        return False
                    next_rollover = time.monotonic()+.25
                with s.cv:
                    if task.event.is_set():
                        return True
                    remaining=next_advisory-time.monotonic()
                    if remaining>0:
                        s.cv.wait(remaining)
                        continue
                    revision=s.cv.revision
                event=reselect()
                next_advisory=time.monotonic()+.25
                with s.cv:
                    if task.event.is_set():return True
                    if event:break
                    if s.cv.revision!=revision:
                        # Notifications also arrive for telemetry. Avoid
                        # immediately repeating a costly advisory snapshot.
                        s.cv.wait(.05)
                        continue
                    if not self._standby_can_fill():
                        s.cv.wait(.25 if getattr(self, '_controller_rollover_part', None) else None)
                        continue
                self._fill_standby()
            self.log(event=event, job=task.job.name)
            return False
        finally:
            self.log(event='DEPENDENCY_WAIT_END', job=task.job.name)

    def _ingest_current_answer(self, job, proposal, calls):
        return self.ingest(job, proposal, calls)

    def _unstarted_cancelled_by_stop(self, task):
        # A retained handoff reservation wakes its waiting selector by setting
        # the task event, just like a completed adapter. It was never started.
        # Do not convert that wakeup into an UNKNOWN numerical result.
        return (task is not None and task.status=='CANCELLED' and not task.started
                and not task.error and not self.state.failure and self._user_stop_requested())

    def answer(self,proposal,allow_new=True):
        job=self.job_dir(proposal);s=self.state
        with s.cv:
            task=s.tasks.get(job)
            if task and task.status=='CANCELLED':task=None
            if task:set_task_demand(s,task,True);s.cv.notify_all()
        if task and not task.event.is_set() and not self._wait_for_task(task):
            if self._controller_rollover_requested():return None
            return dict(status='RESELECT_READY', job=str(job), calls=0)
        if self._unstarted_cancelled_by_stop(task):return None
        if task and task.error == 'HOST_ELIGIBILITY_HOLD':
            return self._held_answer(proposal)
        if task and task.error:
            return dict(status='UNKNOWN',reason=task.error,source='EXECUTOR_FAILURE',calls=self.take_count(job),
                        MSE_lower=None,MSE_upper=None,job=str(job))
        if(job/'OUTCOME.json').exists():answer=self._ingest_current_answer(job,proposal,calls=self.take_count(job))
        elif (summary:=self.accepted_summary(job,proposal)) is not None:answer=summary
        else:
            prior = self.prior_job(proposal) if task is None and not (job/'LAUNCH.json').exists() else None
            if prior is not None:
                # The base handles completed, live and unresolved prior-owner
                # jobs read-only; do not ingest a LAUNCH without an OUTCOME.
                answer=super().answer(proposal,allow_new=False)
            elif task is None and(job/'LAUNCH.json').exists():
                answer=super().answer(proposal,allow_new=False)
            elif task is None and(job/'STARTING.json').exists():
                return dict(status='STALE_JOB',job=str(job))
            else:
                if not allow_new and task is None:return None
                task=self._enqueue(proposal,demand=True)
                if task is False:
                    # A user stop declines new work; it is not a numerical
                    # answer. Keep the priority search out of its MSE/call
                    # accounting and let the outer driver persist the stop.
                    if self._user_stop_requested():return None
                    return dict(status='BUDGET_EXHAUSTED',job=None)
                if task is None:return dict(status='NO_ROUTE',job=None)
                if not self._wait_for_task(task):
                    if self._controller_rollover_requested():return None
                    return dict(status='RESELECT_READY', job=str(job), calls=0)
                if self._unstarted_cancelled_by_stop(task):return None
                if task.error == 'HOST_ELIGIBILITY_HOLD':
                    return self._held_answer(proposal)
                if(job/'OUTCOME.json').exists():answer=self._ingest_current_answer(job,proposal,calls=self.take_count(job))
                else:answer=dict(status='UNKNOWN',reason=task.error or'ADAPTER_EXIT_WITHOUT_OUTCOME',
                    source='NEW_Q3_JOB',calls=self.take_count(job),MSE_lower=None,MSE_upper=None,job=str(job))
        answer=self.scope_unknown(job,proposal,answer)
        if answer is not None and answer['status']not in('IN_PROGRESS','STALE_JOB','NO_ROUTE'):
            self._adopt_answer(job, proposal, answer)
        return answer

    def _adopt_answer(self, job, proposal, answer):
        s = self.state
        with s.cv:
            s.scaled_completions[self.method].pop(job, None)
            s.unmatched_scaled_completions[self.method].pop(job, None)
            task = s.tasks.get(job)
            first=job not in s.adopted_jobs
            if first:
                s.adopted_jobs.add(job);s.metrics['adopted']+=1;s.by_method.setdefault(self.method,Counter())['adopted']+=1
                if task and getattr(task,'speculative',False):s.metrics['speculative_adopted']+=1
                if (getattr(self, 'standby', None) is not None and task and task.status == 'DONE'
                    and answer['status'] in (O.PASS, O.FAIL) and hasattr(task, 'started_monotonic')):
                    cid = proposal['configuration_id']
                    s.observations[self.method].append(dict(
                        id=job.name, kind='SHOT_Q3', method=self.method, configuration_id=cid,
                        profile=self.search_profile(cid), status=answer['status'],
                        finished_at=task.finished_at, seconds=task.finished_at-task.started_monotonic))
        if first:self.log(event='ADOPT',job=job.name,configuration=proposal['configuration_id'],status=answer['status'])

    def detach_standby_view(self):
        s=self.state
        with s.cv:
            views=getattr(s,'standby_views',{})
            if self.method is not None and views.get(self.method) is self:
                views.pop(self.method,None)
                if getattr(self,'standby',None): self.standby.clear()
                s.cv.notify_all()

    def finish(self):
        s=self.state
        with s.cv:
            if s.closed and s.driver.closed:return
            if self.method is not None:self.detach_standby_view()
            for t in s.tasks.values():
                if t.status=='QUEUED'and(self.method is None or t.view.method==self.method):
                    if (self.method is None and getattr(s, 'retain_queued_preparation', False)
                            and t.demand and t.rule['kind'] == 'preparation'):
                        continue
                    self._cancel(t, cancellation=dict(reason='EXECUTOR_CLOSE'))
            detach_ended = getattr(self, '_detach_ended_pressure_tasks', None) if self.method is None else None
            next_detach = 0.
            while (any(t.status=='RUNNING'and(self.method is None or t.view.method==self.method)for t in s.tasks.values())
                   or (self.wait_for_running and any(self.method is None or job.parent.name==self.method for job in s.external))):
                # The independent distributed executor owns claims in SQLite.
                # Its detached supervisors carry on under the same keeper.
                if self._controller_rollover_requested():
                    break
                if detach_ended is not None and time.monotonic() >= next_detach:
                    next_detach = time.monotonic() + 5
                    if detach_ended():
                        continue
                s.cv.wait(.1)
            if self.method is not None:return
            s.closed=True;s.cv.notify_all()
            s.monitor_stop.set()
        if self.dispatcher is not None:
            self.dispatcher.join()
        self.monitor.join()
        for t in self.waiters:t.join()
        self.prior_history_inventory.close()
        # Operational telemetry writes must finish before DRIVER ownership
        # is released; a successor must never share a journal writer.
        if close_publication := getattr(self,'_finish_preparation_publication',None):
            close_publication()
        if drain_observations := getattr(self,'_finish_preparation_observations',None):
            drain_observations()
        try:
            if index := getattr(s, 'selector_replay_index', None):
                index.close()
            self.log(event='EXECUTOR_STOP')
        finally:fcntl.flock(s.driver,fcntl.LOCK_UN);s.driver.close()

    def metrics(self):
        s=self.state
        with s.cv:
            launched={str(t.job)for t in s.tasks.values()if t.started}
            seed = getattr(s, 'cycle_measurement_seed', None)
            if not hasattr(self, 'progress_metrics'):
                self.progress_metrics = ProgressMetrics()
            (adopted, busy, available, idle_ready, idle_empty, idle_dependency,
             elapsed, unreadable_lines) = self.progress_metrics.read(
                self.run_dir/'PROGRESS.jsonl', self.invocation, self.progress_start, self.capacity, seed)
            if seed is not None:
                adopted.update(job.name for job in s.adopted_jobs)
            real=s.metrics.get('archived_real_route_launches',0)+sum(
                t.rule['kind'] not in ('artificial','preparation') and t.started for t in s.tasks.values())
            counts={k:s.metrics[k]for k in ('submitted','queued_cancelled','queued_retained','launched','finished','adopted','speculative_launched','speculative_adopted')}
            return dict(**counts,peak_active=s.peak_active,sampled_owned_tree_peak_RSS_KiB=s.peak_RSS_KiB,
                completed_not_adopted=sum(Path(j).name not in adopted for j in launched),
                by_method={m:dict(c)for m,c in s.by_method.items()},max_concurrent_jobs=self.capacity,
                dp_workers=self.dp_workers,new_real_route_launches=real,executor_failure=s.failure,elapsed_seconds=elapsed,
                busy_job_seconds=busy,idle_slot_seconds_no_queued_candidate=idle_empty+idle_dependency,
                idle_slot_seconds_waiting_selected_result=idle_dependency,
                idle_slot_seconds_no_queued_or_selected_result=idle_empty,
                idle_slot_seconds_with_queued_candidate=idle_ready,
                integrated_available_slot_seconds=available,
                slot_utilization=busy/available if available else 0,
                unreadable_progress_lines=unreadable_lines,
                progress_write_failures=getattr(s,'progress_write_failures',0),
                capacity_measurement='INTEGRATED_EXECUTOR_START_AND_AUTO_CAPACITY_INTERVALS',
                speculative_adoption_fraction=s.metrics['speculative_adopted']/s.metrics['speculative_launched']if s.metrics['speculative_launched']else None,
                memory_scope='sampled sum of owned job process RSS, .1s interval; shared pages may be double-counted')


def max_width_signal_missing_frozen_input(request):
    """An unstarted private mapper request must carry its own Git input."""
    from .rpe_preparation_bridge import DistributedPreparationBridge
    preparation=request.get('preparation') or {}
    locator=DistributedPreparationBridge.max_width_signal_locator(preparation)
    return bool(locator and not any((x['commit'],x['path'])==(locator['commit'],locator['path'])
                                    for x in preparation.get('input_hashes',())))


def max_width_signal_key(request):
    """The numerical signal request, independent of Git bundle packaging."""
    from .rpe_preparation_bridge import DistributedPreparationBridge
    preparation = request.get('preparation') or {}
    locator = DistributedPreparationBridge.max_width_signal_locator(preparation)
    if not locator:
        return None
    digest = preparation.get('inputs', {}).get('workspace/'+locator['path'])
    if not digest:
        return None
    command = preparation['command']
    return (locator['path'], digest, preparation['source']['commit'],
            command[command.index('--transport-source')+1], tuple(preparation.get('dependencies', ())),
            json.dumps(request.get('original_contract'), sort_keys=True))


_SIGNAL_INPUT_INDEX_LOCK = threading.Lock()


def _signal_jobs_with_input(store, input_digest):
    """Signal preparation jobs whose saved request names this input digest.

    A saved request is never rewritten. Parse each signal row once, in rowid
    order, instead of a substring scan over every saved request: on live
    queues that scan read the large request records and their overflow pages
    under the controller's shared lock for every preparation submission.
    """
    with _SIGNAL_INPUT_INDEX_LOCK:
        index = store.__dict__.get('_max_width_signal_inputs')
        if index is None:
            index = store.__dict__['_max_width_signal_inputs'] = {'rowid': 0, 'jobs': {}}
        with store._connection() as db:
            rows = db.execute("SELECT rowid, job_id, request FROM jobs WHERE method='PREPARATION:signal' "
                              "AND rowid>? ORDER BY rowid", (index['rowid'],)).fetchall()
        for rowid, job, saved in rows:
            index['rowid'] = max(index['rowid'], rowid)
            try:
                found = max_width_signal_key(json.loads(saved))
            except (ValueError, KeyError, TypeError, AttributeError, IndexError):
                found = None
            if found is not None:
                index['jobs'].setdefault(found[1], []).append(job)
        return list(index['jobs'].get(input_digest, ()))


def max_width_signal_owner(store, request):
    """Reuse an owned numerical input; an explicit successor may exclude only its old attempt."""
    key = max_width_signal_key(request)
    if key is None:
        return None
    superseded = (request['preparation'].get('supersedes_preparation') or {}).get('job_id')
    ids = _signal_jobs_with_input(store, key[1])
    owners = [row for job in ids if job != superseded and (row := store.row(job)) is not None
              and not (row['state'] == 'CANCELLED' and row.get('attempt_id') is None)
              and max_width_signal_key(row['request']) == key]
    if not owners:
        return None
    # Historical duplicates are evidence, not a new retry or a second adoption.
    # Prefer the already adopted owner; an existing successor is preferred over
    # its failed predecessor, then the first durable reservation.
    return min(owners, key=lambda row: (row.get('adopted_epoch') is None,
        not bool(row['request']['preparation'].get('supersedes_preparation')),
        row.get('attempt_id') is None, row.get('enqueued_epoch', 0), row['job_id']))


def stale_max_width_readiness(store,pending,states):
    """Return only old, unclaimed delivery records safe to retire on Resume."""
    retired=[]
    for job,record in pending.items():
        owner = max_width_signal_owner(store, record['request'])
        if not (max_width_signal_missing_frozen_input(record['request']) or
                owner is not None and owner['job_id'] != job):continue
        state=states.get(job,(None,None))[1]
        if state not in (None,'QUEUED','CANCELLED'):continue
        row=store.row(job)
        if row and row.get('attempt_id') is not None:continue
        if state=='QUEUED' and not store.cancel(row['method'],job,cancellation=dict(
                reason='STALE_OR_DUPLICATE_PREPARATION_INPUT')):continue
        retired.append(job)
    return retired


class DistributedExecutor(ConcurrentExecutor):
    """The existing queue/adoption order, with persistent host-owned attempts.

    Every host, including this controller's local slots, uses the same adapter
    worker. Assignment never expires merely because transport is unavailable.
    """
    supports_pbs_method_holds = True
    pbs_held_methods = frozenset()

    @property
    def capacity(self):
        # Method views copy __dict__, but share the controller state. Dynamic
        # capacity must therefore live there, not in a copied scalar.
        state = getattr(self, 'state', None)
        return getattr(state, 'allocation_capacity', getattr(self, '_capacity', 1))

    @capacity.setter
    def capacity(self, value):
        self._capacity = value

    def __init__(self, *args, distributed, startup_history=None, **kwargs):
        self.startup_history = startup_history
        from .rpe_q3_store import JobStore
        from . import rpe_q3_coordinator as Q
        self.distributed = deepcopy(distributed)
        self.pbs_held_methods = frozenset(distributed.get('pbs_held_methods', ()))
        self.local_pbs_horizon = json.loads(os.environ.get('RPE_PBS_LOCAL_HORIZON', 'null'))
        local = self.distributed.get('local_worker') or {}
        if local.get('host_id') == 'local' and self._independent_local_host('local'):
            from . import rpe_controller_context

            if rpe_controller_context.independent_pbs():
                # A retained gateway can still write a ROUND with the old
                # admission policy. The common controller owns local intake.
                preparation = (self.distributed.get('preparation_profiles') or {}).get('local')
                for profile in (local, preparation):
                    if isinstance(profile, dict) and (policy := profile.get('storage_limit')):
                        policy.pop('admission_filesystem_only', None)
                        policy['admission_without_storage'] = True
        if (os.environ.get('RPE_PBS_INDEPENDENT_PREPARATION') == '1'
                and local.get('host_id') == 'local' and self._independent_local_host('local')
                and local.get('parallel_hchain_readiness') is True):
            # A controller-only rollout retains the previous gateway, which
            # can still generate a profile from before this prefetch option.
            local.setdefault('prefetch_before_poll', True)
        # H-chain Resume restores queue ownership before the runner has ranked its frozen graph.
        self.hchain_priority_pending = distributed.get('hchain_initialize_priority') is True
        self.parallel_terminal = self.distributed.pop('hchain_parallel_terminal', False)
        self.parallel_terminal_jobs = frozenset()
        self.ready_queue_waves = distributed.get('ready_queue_waves', 2 if distributed.get('work_conserving_search') else 1)
        if type(self.ready_queue_waves) is not int or self.ready_queue_waves < 1:
            raise ValueError('ready_queue_waves must be a positive integer')
        self.eligibility_holds = {}
        self.resume_q3_rechecks = {}
        # Serialize retransmissions of the same attempt without blocking other hosts.
        self.transfer_locks = tuple(threading.Lock() for _ in range(32))
        self.launch_marker_lock = threading.Lock()
        self.worker_state_batch_lock = threading.Lock()
        self.worker_state_write_lock = threading.Lock()
        self.prefetch_locks = {kind: threading.Lock() for kind in ('q3', 'preparation')}
        self.prefetch_tasks = ()
        self.prefetch_q3_challenges = {}
        self.native_readiness_lock = threading.Lock()
        self.native_readiness = {}
        self.preparation_publication_lane = ThreadPoolExecutor(max_workers=1, thread_name_prefix='pbs-prep-publication')
        self.preparation_publication_host = None
        self.preparation_publication_errors = {}
        self.preparation_publication_active = False
        self.preparation_publication_closed = False
        self.prelaunch_recovery_lane = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rpe-prelaunch-recovery')
        self.prelaunch_recovery_future = None
        self.prelaunch_recovery_snapshot = (0., [])
        # A scan that neither proposes a probe nor redispatches backs off;
        # a newly reported dry-check rejection resets it.
        self.prelaunch_recovery_interval = PRELAUNCH_RECOVERY_SECONDS
        self.prelaunch_redispatches = 0
        self.worker_state_batch = None
        self.q3_completion_batch = None
        self.eligibility_policy_cache = {}
        self.live_readiness_inflight = {}
        self.live_readiness_grid_coordinates = {}
        self.live_readiness_partial = {}
        self.live_readiness_planning = set()
        # request key -> monotonic start of its pre-dispatch readiness work
        self.live_readiness_planning_started = {}
        self.live_readiness_host_counts = Counter()
        # future -> (host, monotonic start, kind) of each in-flight host check
        self.live_readiness_check_started = {}
        self.live_readiness_host_pools = {}
        self.readiness_io_lane = None
        self.readiness_metadata_cache = None
        self.poll_probe_offsets = {}
        self.pbs_q3_check_queue = {}
        self.live_readiness_workers = max(1, len(kwargs.get('problem', args[4] if len(args)>4 else {}).get('methods', {})))
        self.controller_parallel = distributed.get('controller_parallel') is True
        self.live_readiness_max_workers = distributed.get('live_readiness_max_workers')
        if self.controller_parallel:
            from .rpe_q3_resources import controller_metadata_workers
            memory_workers=controller_metadata_workers(concurrent_producers=3)
            if self.live_readiness_max_workers is None:self.live_readiness_max_workers=memory_workers
            elif type(self.live_readiness_max_workers) is int and self.live_readiness_max_workers>0:
                self.live_readiness_max_workers=min(self.live_readiness_max_workers,memory_workers)
        self.live_readiness_refill_seconds = distributed.get('live_readiness_refill_seconds', 5)
        if (self.live_readiness_max_workers is not None and
                (type(self.live_readiness_max_workers) is not int or self.live_readiness_max_workers < 1)):
            raise ValueError('Positive live readiness worker limit required')
        if self.live_readiness_refill_seconds <= 0:
            raise ValueError('Positive live readiness limits required')
        self.live_readiness_pool = (ThreadPoolExecutor(max_workers=self.live_readiness_max_workers or self.live_readiness_workers, thread_name_prefix='rpe-q3-readiness')
                                    if self.distributed.get('live_q3_readiness') is True else None)
        if self.local_pbs_horizon and self.live_readiness_pool is not None:
            from .rpe_readiness_io import ReadinessIOLane
            from .rpe_worker_storage import _local_storage_roots
            if self.controller_parallel:
                self.readiness_io_lane = ReadinessIOLane(
                    min(self.live_readiness_workers,self.live_readiness_max_workers or self.live_readiness_workers))
            # A scratch cache on NFS would create yet more shared I/O.
            try:
                if _local_storage_roots([tempfile.gettempdir()]):
                    self.readiness_metadata_cache = tempfile.TemporaryDirectory(prefix='rpe-readiness-io-')
            except OSError:
                pass  # disposable optimisation; the original verification still works
        self.readiness_connections = None
        if self.live_readiness_pool is not None and self.controller_parallel:
            from .rpe_live_q3_readiness import ReadinessConnections
            self.readiness_connections = ReadinessConnections()
        self.host_admission_cache = {}
        self.preparation_holds = {}
        self.preparation_dependencies = {}
        run = Path(args[1]).resolve()
        self.local_cpu_history = None
        local = self.distributed.get('local_worker')
        if (local and (local.get('q3_cpu_policy') or {}).get('independent_auto') is True
                and not os.environ.get('RPE_NODE_Q3_CPU_DB')):
            from .rpe_host_profiles import initialize_q3_cpu_history
            from .rpe_q3_resources import resource_snapshot
            cpu_count = resource_snapshot(local)['allowed_cpu_count']
            if type(cpu_count) is not int or cpu_count < 2:
                raise ValueError('Local Q3 CPU learning needs a known CPU allowance')
            local.setdefault('slot_policy', {}).setdefault('resource_limits', {})['cpu_count'] = cpu_count
            distributed = self.distributed
            self.local_cpu_history = run/'distributed'/('Q3_CPU.' + os.uname().nodename + '.sqlite3')
            self.local_cpu_history.parent.mkdir(parents=True, exist_ok=True)
            initialize_q3_cpu_history(self.local_cpu_history)
            os.environ['RPE_NODE_Q3_CPU_DB'] = str(self.local_cpu_history)
        requested_capacity = kwargs.get('max_concurrent', 1)
        if requested_capacity != 'auto' and (type(requested_capacity) is not int or requested_capacity < 1):
            raise ValueError('Positive max_concurrent_jobs or auto required')
        settings_path = run/'distributed'/'ALLOCATION_SETTINGS.json'
        default_allocation = dict(priority_groups=[['server2', 'server1', 'local'], ['local0-wsl']],
                                  offer_ttl_seconds=2.0, discovery_grace_seconds=1.0)
        config = dict(default_allocation, **(distributed.get('auto_allocation') or {}))
        if (config.get('offer_ttl_seconds', 0) <= 0 or config.get('remote_offer_ttl_seconds', 1) <= 0
                or config.get('discovery_grace_seconds', -1) < 0):
            raise ValueError('Positive offer lifetime and nonnegative discovery grace required')
        if settings_path.exists():
            settings = json.loads(settings_path.read_text())
            if settings.get('schema') != 'RPE_Q3_ALLOCATION_SETTINGS_V1':
                raise ValueError('Unknown saved allocation settings')
            saved = settings['max_concurrent_jobs']
            if requested_capacity != 'auto' and requested_capacity != saved:
                raise ValueError('Saved run concurrency cannot change on resume')
            requested_capacity = saved
            config = settings['auto_allocation']
        else:
            if requested_capacity == 'auto' and ledger_path(run, write=False, retry=True).exists():
                old_round = json.loads((run/'ROUND.json').read_text()) if (run/'ROUND.json').exists() else {}
                requested_capacity = old_round.get('executor', {}).get('max_concurrent_jobs', 1)
            settings = dict(schema='RPE_Q3_ALLOCATION_SETTINGS_V1',
                mode='auto' if requested_capacity == 'auto' else 'fixed',
                max_concurrent_jobs=requested_capacity, auto_allocation=config)
        self.allocation_settings = settings
        self.allocation_settings_path = settings_path
        self.allocation_config = config
        kwargs['max_concurrent'] = 1 if requested_capacity == 'auto' else requested_capacity
        queue = run/'distributed'/'QUEUE.sqlite3'
        opening = startup_mark()
        self.store = JobStore(queue, reuse_connections=self.local_pbs_horizon, retry_location=True,
                              pbs_resume=bool(self.local_pbs_horizon))
        if startup_history:
            startup_history.finish('open_store', opening)
        self.q3_memory_learner = None
        if distributed.get('pbs') and self.distributed['pbs'].get('q3_memory_learning'):
            from .rpe_q3_memory import MemoryLearner
            self.distributed.setdefault('pbs_pinned_settings',deepcopy(self.distributed['pbs']))
            self.q3_memory_learner=MemoryLearner(run/'distributed/Q3_MEMORY_LEARNING.json',self.distributed['pbs'])
            distributed=dict(distributed,pbs=self.distributed['pbs'])
        self.queue_snapshot_lock = threading.Lock()
        self.queue_snapshot_revision = None
        self.queue_snapshot_rows = {}
        self.native_dispatch_snapshot_lock = threading.Lock()
        self.native_dispatch_snapshot = None
        self.native_claim_lock = threading.Lock()
        self.native_claim_pending = frozenset()
        self.preparation_observations_path = run/'distributed'/'PREPARATION_RESOURCE_OBSERVATIONS.json'
        self.preparation_observation_lock = threading.Lock()
        # Hands advisory samples to the single writer without the optimizer
        # condition; independent polls waited about 1-1.6 s for it per poll.
        self.preparation_observation_schedule_lock = threading.Lock()
        self.preparation_observations = {item['attempt_id']:item for item in
            self.distributed.get('preparation_resource_observations', ()) if item.get('attempt_id')}
        if self.preparation_observations_path.is_file():
            try:
                for item in json.loads(self.preparation_observations_path.read_text()):
                    self.preparation_observations[item['attempt_id']] = item
                from .rpe_q3_resources import load_observation_deltas
                for item in load_observation_deltas(self.preparation_observations_path):
                    self.preparation_observations[item['attempt_id']] = item
            except (OSError, ValueError, TypeError, KeyError) as error:
                import warnings
                warnings.warn('Saved preparation resource observations unavailable: '+str(error))
        if self.preparation_observations:
            observations = [self._runtime_preparation_observation(item) for item in self.preparation_observations.values()]
            self.distributed['preparation_resource_observations'] = observations
            if distributed.get('pbs'):
                self.distributed['pbs']['preparation_resource_observations'] = observations
                distributed = dict(distributed, pbs=self.distributed['pbs'])
        from .rpe_search_continuation import verify_retired_preparation_attempts
        self.retired_preparation_attempts = set(verify_retired_preparation_attempts(run).values())
        from .rpe_pbs_ended_handoff import prior_failed_preparations
        problem = args[4] if len(args)>4 else kwargs['problem']
        self.prior_pbs_failed_preparation = prior_failed_preparations(kwargs.get('prior_run_dirs', ()), problem)
        # For the same hash-bound numerical input, moving the Git locator to
        # the local continuation checkout does not authorize another attempt.
        self.prior_pbs_failed_signal_keys = {key[1:]: row for row in self.prior_pbs_failed_preparation
                                             if (key := max_width_signal_key(row['request'])) is not None}
        self.prior_pbs_failed_job_ids = {row['job_id']: row for row in self.prior_pbs_failed_preparation}
        from .rpe_preparation_artifacts import ArtifactCache, predecessor_artifact_roots
        prior_artifacts = list(predecessor_artifact_roots(kwargs.get('prior_run_dirs', ())))
        if (self.distributed.get('independent_local_search') is True
                and self.distributed.get('execution_hosts') == ['local']):
            # These are CAS sources only, independent of scientific history reuse.
            prior_artifacts.extend(Path(path) for path in self.distributed.get('local_prior_artifact_caches', ()))
        self.artifact_cache = ArtifactCache(run/'distributed'/'artifacts', prior_roots=prior_artifacts)
        self.preparation_pending_path = run/'distributed'/'PREPARATION_PENDING.json'
        from .rpe_preparation_artifacts import read_preparation_readiness
        with self.store._connection() as db:
            self.preparation_pending = read_preparation_readiness(self.preparation_pending_path.parent, db)
        self.preparation_compat_reissues = self.store.preparation_compat_reissues()
        # Readiness failures are observations, not permanent host exclusions.
        # Recheck unstarted reservations on Resume as well as unreserved work.
        saved_jobs = self.store.preparation_states(self.preparation_pending)
        finished=[job for job,value in saved_jobs.items() if value[1]=='ACCEPTED']
        # A stopped controller may have persisted readiness before reserving a
        # request. Retire only an unclaimed old transport; its owning candidate
        # will rebuild the identical science input on the normal path.
        finished.extend(stale_max_width_readiness(self.store,self.preparation_pending,saved_jobs))
        if finished:
            self.store.save_preparation_readiness({job:None for job in finished})
            for job in finished:self.preparation_pending.pop(job,None)
        for job_id, record in self.preparation_pending.items():
            if job_id not in saved_jobs or saved_jobs[job_id][1] in ('QUEUED', 'CANCELLED'):
                record['probe_started_epoch'] = time.time()
                record['failure_epochs'] = {}
        self.preparation_probe_offsets = {}
        self.hosts = {}
        self.worker_contact = {}
        self.worker_contact_lock = threading.Lock()
        self.input_hash_cache = {}
        self.local_worker = None
        self.local_worker_pid = None
        self.pbs_manager = None
        self.rpc_server = None
        super().__init__(*args, **kwargs)
        setup_started = startup_mark()
        if self.local_pbs_horizon:
            self.store.short_operation_condition = self.state.cv
        from .rpe_pbs_attempt_control import controller_rollover_part, local_controller_rollover_run
        from .rpe_publication_checks import PublicationChecks
        from .rpe_readiness_records import ReadinessRecords

        self.publication_checks = PublicationChecks(
            self.run_dir, index=distributed.get('publication_check_index') is True)
        self.readiness_records = ReadinessRecords(
            self.run_dir, store=distributed.get('readiness_record_store') is True)

        if (distributed.get('local_worker') or {}).get('host_id') == 'local':
            if self.local_pbs_horizon and controller_rollover_part() == self.run_dir:
                self._controller_rollover_part = self.run_dir
            elif (distributed.get('execution_hosts') == ['local']
                  and not self.local_pbs_horizon and not distributed.get('pbs')
                  and not distributed.get('relay') and local_controller_rollover_run() == self.run_dir):
                self._controller_rollover_part = self.run_dir
                self._local_controller_rollover = True
        try:
            if self.store.ledger_journal is not None:
                self.store.ledger_journal.start(self.log)
            if self.local_pbs_horizon:
                self.store.start_job_summary()
            self.state.allocation_auto = requested_capacity == 'auto'
            self.state.allocation_capacity = kwargs['max_concurrent']
            self.state.allocation_start = time.monotonic()
            self.state.allocation_epoch = time.time()
            self.state.allocation_waits = {}
            self.state.allocation_wait_totals = {}
            self.state.allocation_discovery = {}
            self.state.preparation_q3_headroom_waits = {}
            if not settings_path.exists(): Q.atomic_json(settings_path, settings)
            self.controller_source = distributed.get('controller_source', self.optimizer_source)
            self.computation_root = Path(distributed.get('computation_root', self.root)).resolve()
            self.computation_source = distributed.get('computation_source', self.optimizer_source)
            self.optimizer_source = self.computation_source
            self.worker_script = Path(distributed.get('worker_script', self.root/'scripts/run_rpe_q3_worker.py')).resolve()
            self.source_manifest = Q.source_manifest(self.computation_root, self.computation_source)
            self.release_manifest=None
            if distributed.get('release_manifest'):
                from .rpe_release_deployment import read,manifest_reference,ensure_components
                self.release_manifest=read(distributed['release_manifest'])
                reference=manifest_reference(self.release_manifest)
                if reference!=distributed.get('required_release'):
                    raise ValueError('Controller release/component binding changed')
                if distributed.get('local_worker')and distributed.get('local_deployment_layout'):
                    report=ensure_components(self.release_manifest,read(distributed['local_deployment_layout']),
                        components=['optimizer'])
                    if report['status']!='PASS':raise ValueError('Local optimizer deployment HOLD: '+str(report['holds']))
            contract_path = run/'distributed'/'SOURCE.json'
            fixed = dict(source=self.source_manifest, evaluation_contract=self.contract)
            if contract_path.exists() and json.loads(contract_path.read_text()) != fixed:
                raise ValueError('Distributed run SOURCE/evaluation contract changed; use a new run')
            if not contract_path.exists(): Q.atomic_json(contract_path, fixed)
            scaled_shots = problem.get('search', {}).get('scaled_shots', {})
            h2_mk = scaled_shots.get('h2_mk_expansion') is True
            self.q3_time_priority = (self.distributed.get('q3_time_priority', h2_mk) is True
                                     and self._independent_local_host('local'))
            self.q3_priority_single_horizon = (self.q3_time_priority and not h2_mk
                                               and len(scaled_shots.get('M', ())) <= 1)
            self.q3_priority_timings = None
            if self.q3_time_priority and (history := os.environ.get('RPE_NODE_Q3_CPU_DB')):
                from .rpe_q3_timing import Q3PriorityTimings
                self.q3_priority_timings = Q3PriorityTimings(
                    run, history, class_only=self.q3_priority_single_horizon, queue=self.store.path)
                # PBS supplies its own history. Read it while restoring the queue.
                if self.local_cpu_history is None:
                    self.q3_priority_timings.refresh(background=True)
            # A Resume must restore round ownership before worker communication.
            # Read current policy once; valid durable decisions are rechecked at
            # the next actual host claim instead of dry-checking every queued
            # candidate while the fixed endpoint is still offline.
            resume_policy=self.distributed.get('host_eligibility')
            if isinstance(resume_policy,(str,Path)):
                try:
                    policy_path=Path(resume_policy)
                    if not policy_path.is_absolute():policy_path=self.root/policy_path
                    resume_policy=json.loads(policy_path.read_text())
                except (OSError,ValueError):resume_policy=None
            if os.environ.get('RPE_PBS_INDEPENDENT_PREPARATION') == '1':
                self._restore_user_stop_q3(resume_policy)
                if self.distributed.get('live_q3_readiness') is True:
                    restored=self.store.restore_resume_eligibility_holds(run,self.state.budgets,
                        self.state.approved,self.contract,Q.digest(self.source_manifest),
                        held_methods=self.pbs_held_methods | (set(self.state.budgets)-self.routes.keys()))
                    if restored:self.log(event='HOST_ELIGIBILITY_RESERVATIONS_RESTORED',count=len(restored))
            self._restore_unreserved_preparation_readiness()
            if startup_history:
                startup_history.finish('resume_setup', setup_started)
            active_rows, accepted_rows = (startup_history.read('resume_rows', self.store.resume_rows)
                                          if startup_history else self.store.resume_rows())
            active_started = startup_mark()
            with self.state.cv:
                for row in active_rows:
                    if row['method'] in self.pbs_held_methods:
                        if (row['state'] != 'QUEUED' and not (row['state'] == 'UNKNOWN'
                                and row['detail'].get('resource_released') is True
                                and not row['detail'].get('collection_retry_pending'))):
                            raise ValueError('PBS held method still has an outstanding owner: '+row['job_id'])
                        continue
                    if row['state'] == 'UNKNOWN' and self._restore_pbs_unstarted(row):
                        row = self.store.row(row['job_id'])
                    existing = (max_width_signal_owner(self.store, row['request'])
                                if row['state']=='QUEUED' and row.get('attempt_id') is None else None)
                    if (row['state']=='QUEUED' and row.get('attempt_id') is None
                            and (max_width_signal_missing_frozen_input(row['request']) or
                                 existing is not None and existing['job_id'] != row['job_id'])):
                        self.store.cancel(row['method'],row['job_id'],cancellation=dict(
                            reason='STALE_OR_DUPLICATE_PREPARATION_INPUT'))
                        self.store.save_preparation_readiness({row['job_id']:None})
                        self.preparation_pending.pop(row['job_id'],None)
                        continue
                    if row['state'] == 'QUEUED':
                        row=self._restore_queued_row(row,resume_policy)
                        if row is None:continue
                    if row['state'] not in ('CANCELLED', 'ACCEPTED'):
                        self._restore_task(row)
            if startup_history:
                startup_history.finish('restore_active', active_started, active=len(active_rows))
            publication_started = startup_mark()
            # Restore accepted results before exposing the endpoint. An
            # unchanged publication only needs its directory stamps checked.
            # An adopted Q3 result was read from its published job directory;
            # the queue row is trusted and its links are not walked again.
            if distributed.get('hchain_kappa_transition'):
                # Consumed before the initial priority fence opens. Reuse these
                # rows instead of scanning the ledger for obsolete requests.
                self.kappa_resume_rows = active_rows
            trusted = 0
            deferred_publication = []
            from .rpe_pbs_ledger_journal import JournalPending
            publishable = []
            for row in accepted_rows:
                if row.get('adopted_epoch') is not None and not row['method'].startswith('PREPARATION:'):
                    trusted += 1
                    continue
                publishable.append(row)
            # Unchanged publications need only reads; on a cold NFS client the
            # serial walk was ~85 rows/s (H4 on a new node: 15 min). Check them
            # concurrently first; anything else keeps the serial repair path.
            settled = self._settled_startup_publications(publishable)
            for row in publishable:
                if (row['job_id'], row['attempt_id']) in settled:
                    continue
                try:
                    self._publish_transfer(row, startup=True, sync_timeout=0)
                except JournalPending:
                    deferred_publication.append(row)
            if deferred_publication:
                threading.Thread(target=self._resume_transfer_publication, args=(deferred_publication,),
                                 name='pbs-ledger-publication-recovery', daemon=True).start()
            if self.local_cpu_history is not None:
                self._restore_local_q3_cpu(accepted_rows)
                if self.q3_priority_timings is not None:
                    self.q3_priority_timings.refresh(background=True)
            if self.local_pbs_horizon:
                self.log(event='PBS_RESUME_ACCEPTED_RESTORED', accepted=len(accepted_rows), adopted_trusted=trusted,
                         settled_concurrently=len(settled), seconds=time.monotonic()-publication_started[0])
            if self.q3_memory_learner is not None and self.q3_memory_learner.policy:
                from .rpe_q3_memory import observation
                samples = []
                for row in accepted_rows:
                    leaf=run/'distributed/transfers'/row['job_id']/row['attempt_id']
                    if (row['method'].startswith('PREPARATION:') or row['attempt_id'] in self.q3_memory_learner.observations
                            or not any((leaf/name).is_file() for name in ('Q3_EXECUTION_RESOURCES.json','OWNED_RESOURCES.json'))):
                        continue
                    try:
                        sample = observation(self.store.row(row['job_id']), leaf)
                        if sample is not None:
                            samples.append(sample)
                    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
                        self.log(event='Q3_MEMORY_OBSERVATION_FAILED',job_id=row['job_id'],reason=str(error))
                if samples:
                    try:
                        owned = self.store.rows_for(r['job_id'] for r in self._owned_attempts())
                        self.q3_memory_learner.update_many(samples, owned.values(), self.distributed['pbs'])
                    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
                        self.log(event='Q3_MEMORY_OBSERVATION_FAILED',reason=str(error),batch_size=len(samples))
            if startup_history:
                startup_history.finish('restore_accepted', publication_started, accepted=len(accepted_rows))
            distributed_started = startup_mark()
            from .rpe_pbs_pending_q3 import selected_deliveries
            self._pending_q3_deliveries = (selected_deliveries(run, self.controller_source)
                                           if self._independent_local_host('local') else {})
            endpoint = run/'distributed/ENDPOINT.json'
            port = distributed.get('port', 8763)
            if (port == 0 and distributed.get('hchain_initialize_priority')
                    and (distributed.get('relay') or distributed.get('local_worker'))
                    and not distributed.get('pbs') and endpoint.is_file()):
                # Same-run Resume needs the original endpoint even when its
                # first invocation acquired an ephemeral loopback port.
                port = Q.loopback_endpoint_port(json.loads(endpoint.read_bytes())['url'])
            self.rpc_server, self.rpc_thread = Q.serve(self, distributed.get('bind', '127.0.0.1'), port)
            address = self.rpc_server.server_address
            self.controller_url = 'http://127.0.0.1:'+str(address[1])
            Q.atomic_json(endpoint, dict(url=self.controller_url, pid=os.getpid(), source=self.optimizer_source))
            self.start_controller_relay(address[1])
            if distributed.get('pbs'):
                from .rpe_pbs import PbsManager
                self.pbs_manager = PbsManager(self, distributed['pbs'])
                self.pbs_manager.start()
            profile = self.distributed.get('local_worker')
            if profile and profile.get('slots', 0) > 0:
                profile = dict(profile)
                profile.setdefault('root', str(self.computation_root))
                profile.setdefault('work_dir', str(run/'distributed'/'server2-worker'))
                if (self._independent_local_host(profile.get('host_id'))
                        and profile.get('prefetch_before_poll') is True
                        and profile.get('parallel_hchain_readiness') is True):
                    profile['split_readiness_prefetch'] = True
                # Only controller-launched local workers use the central CAS.
                profile['central_artifact_cache_directory'] = str(self.artifact_cache.root)
                if distributed.get('local_result_manifest') is True:
                    profile['local_result_manifest'] = True
                providers=self.local_only_preparation_providers(distributed)
                if providers:
                    try:
                        # Expose only already-local Git object stores to the
                        # controller and its own worker. The bridge checks
                        # each requested locator before omitting a bundle.
                        from .rpe_pbs_offline import input_environment
                        env=input_environment(list(dict.fromkeys([self.root,self.computation_root])))
                        profile['local_shared_git_object_directories']=env['GIT_ALTERNATE_OBJECT_DIRECTORIES']
                        self.local_shared_git_object_directories=env['GIT_ALTERNATE_OBJECT_DIRECTORIES']
                        self.local_shared_preparation_providers=providers
                    except (OSError,ValueError,subprocess.SubprocessError):
                        # The ordinary verified bundle remains available.
                        pass
                if distributed.get('local_deployment_layout') and self.release_manifest:
                    profile['deployment'] = dict(manifest=distributed['release_manifest'],
                                                 layout=distributed['local_deployment_layout'])
                    continuation = distributed.get('local_pf_continuation')
                    if continuation:
                        release = continuation['references'][profile['host_id']]['id']
                        profile['task_deployments'] = {release: {key: continuation[key] for key in ('manifest','layout')}}
                profile_path = run/'distributed'/'LOCAL_WORKER.json'
                Q.atomic_json(profile_path, profile)
                self._local_profile_path = profile_path
                self._start_local_worker(profile_path)
            self._worker_contact_epoch = time.time()
            self._worker_services_ready = True
            self.log(event='DISTRIBUTED_START', url=self.controller_url, controller_source=self.controller_source,
                computation_source=self.computation_source, computation_root=str(self.computation_root),
                allocation_settings=settings,
                q3_incumbent_leverage_methods=self.distributed.get('q3_incumbent_leverage_methods', []))
            if startup_history:
                startup_history.finish('distributed_start', distributed_started)
        except BaseException:
            with self.state.cv:
                self.state.closed = True
                self.state.cv.notify_all()
                self.state.monitor_stop.set()
            self.monitor.join()
            self._finish_preparation_publication()
            self._close_live_readiness()
            self.stop_controller_relay()
            if self.pbs_manager:
                if self.pbs_manager.hold_node is True and not self._user_stop_requested():
                    self.pbs_manager.close(retain_allocation=True)
                else:
                    self.pbs_manager.close()
            if self.rpc_server: self.rpc_server.shutdown(); self.rpc_server.server_close()
            self.store.close_connections()
            fcntl.flock(self.state.driver, fcntl.LOCK_UN); self.state.driver.close()
            raise

    def _sync_ledger(self, *, timeout=None):
        store = getattr(self, 'store', None)
        if getattr(store, 'ledger_journal', None) is not None:
            store.sync_ledger(timeout=timeout)

    def log(self, **event):
        # Reuse the existing dependency-wait boundaries emitted by the normal
        # answer path. These durations share the controller's monotonic clock.
        state = getattr(self, 'state', None)
        name = event.get('event')
        if (name in ('DEPENDENCY_WAIT_START', 'DEPENDENCY_WAIT_END')
                and state is not None and hasattr(state, 'allocation_waits') and event.get('job')):
            job = Path(str(event['job'])).name
            with self.lock:
                if name == 'DEPENDENCY_WAIT_START':
                    state.allocation_waits.setdefault(job, []).append(time.monotonic())
                else:
                    starts = state.allocation_waits.get(job, [])
                    if starts:
                        elapsed = time.monotonic()-starts.pop()
                        state.allocation_wait_totals[job] = state.allocation_wait_totals.get(job, 0)+elapsed
        return super().log(**event)

    def start_controller_relay(self, port):
        """The ordinary controller owns its direct SSH mailbox polling too."""
        settings=self.distributed.get('relay')
        if not settings:return
        from .rpe_q3_coordinator import atomic_json, bound_controller_relay, controller_relay_configuration
        directory = self.run_dir/'distributed/relay'
        directory.mkdir(parents=True, exist_ok=True)
        path = directory/'CONFIG.json'
        relay = self.distributed.get('relay_script', str(self.root/'scripts/run_rpe_q3_relay.py'))
        config = controller_relay_configuration(self.run_dir, settings, port)
        # A crashed controller can leave its polling relay alive. Reuse only
        # that exact endpoint/configuration; never create a second poller.
        with (directory/'RELAY.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pid, running_script = bound_controller_relay(directory, config)
                self.state.controller_relay_directory = directory
                if running_script != Path(relay).resolve():
                    # Finish its current mailbox exchange before replacing
                    # the old poller. Remote workers keep their attempts.
                    (directory/'STOP').touch()
                    self.state.relay_release_rollover = True
                    self.log(event='CONTROLLER_RELAY_RELEASE_DRAIN',pid=pid,selected_relay=relay)
                else:
                    self.log(event='CONTROLLER_RELAY_REUSED',configuration=str(path))
                return
            atomic_json(path,config);(directory/'STOP').unlink(missing_ok=True)
            self.state.relay_release_rollover = False
        command = [sys.executable, '-B', relay, '--config', str(path), '--run']
        with (directory/'RELAY.log').open('a')as log:
            process=subprocess.Popen(command,cwd=self.root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                start_new_session=True,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
        self.state.controller_relay_directory=directory
        self.state.controller_relay_process=process
        atomic_json(directory/'LAUNCH.json',dict(pid=process.pid,command=command))
        self.log(event='CONTROLLER_RELAY_STARTED',configuration=str(path),pid=process.pid)

    def stop_controller_relay(self):
        directory=getattr(self.state,'controller_relay_directory',None)
        if directory:
            (directory/'STOP').touch()
            self.log(event='CONTROLLER_RELAY_STOP_REQUESTED',received_worker_jobs_preserved=True)
            process=getattr(self.state,'controller_relay_process',None)
            if process is not None:
                try:process.wait(timeout=self.distributed['relay'].get('request_timeout_seconds',30)+2)
                except subprocess.TimeoutExpired:
                    self.log(event='CONTROLLER_RELAY_DRAIN_PENDING',received_worker_jobs_preserved=True)

    def for_method(self, method):
        view = DistributedExecutor.__new__(DistributedExecutor)
        view.__dict__.update(self.__dict__)
        view.__dict__.pop('finish', None)
        view.method = method
        return view

    def alive(self, launch, job):
        if launch.get('attempt_id'): return False  # a remote PID has no controller-local meaning
        return super().alive(launch, job)

    def _restore_legacy_jobs(self):
        # Independent PBS has already accounted for accepted attempts in
        # SQLite. Their result files are still reconciled by publication.
        # Keep probing unregistered starts for legacy or incomplete evidence.
        if self.local_pbs_horizon:
            options = {'remember_marker_directories': True} if os.environ.get('RPE_PBS_INDEPENDENT_PREPARATION') == '1' else {}
            keys = self.store.accepted_resume_job_keys
            accepted = self.startup_history.read('accepted_resume_job_keys', keys) if self.startup_history else keys()
        else:
            accepted, options = (), {}
        started = startup_mark()
        super()._restore_legacy_jobs(accepted=accepted, **options)
        if self.startup_history:
            self.startup_history.finish('restore_legacy_jobs', started)

    @staticmethod
    def local_only_preparation_providers(distributed):
        """Only the already-declared local placements can bypass Git transport."""
        local=distributed.get('local_worker') or {}
        preparation=distributed.get('preparation') or {}
        if local.get('host_id') != 'local' or not (preparation.get('stable_input_bundle') or preparation.get('local_shared_git_inputs')):
            return set()
        placement = distributed.get('preparation_provider_hosts') or {}
        providers = {provider for provider, hosts in placement.items()
                     if hosts and set(hosts) == {'local'}}
        # Independent PBS has only the node-local worker, even for providers
        # without their own placement override. Do not fall back to delivery
        # packs just because a single-node plan omitted that redundant entry.
        if (preparation.get('local_shared_git_inputs') is True
                and set(distributed.get('execution_hosts') or ()) == {'local'}
                and not distributed.get('pbs') and not distributed.get('relay')
                and set(distributed.get('preparation_profiles') or ()) <= {'local'}):
            from .rpe_preparation_bridge import STAGES
            providers.update(set(STAGES) - set(placement))
        legacy=distributed.get('pf_legacy_compile_hosts')
        if legacy and set(legacy)!={'local'}:
            providers.difference_update(('PF_COMPILE','PF_HOLDOUT_COMPILE'))
        return providers

    def _local_daemon_alive(self, pid, profile_path):
        if type(pid) is not int: return False
        try:
            if Path(f'/proc/{pid}/stat').read_bytes().rsplit(b')', 1)[-1].strip().startswith(b'D '):
                return None  # no positive owner match, never signal a blocked PID
            command = Path('/proc/%s/cmdline' % pid).read_bytes().decode(errors='replace')
            return str(profile_path) in command and str(self.worker_script) in command
        except OSError: return False

    def _start_local_worker(self, profile_path):
        from .rpe_q3_coordinator import atomic_json

        directory = profile_path.parent
        daemon = directory/'LOCAL_DAEMON.json'
        previous = json.loads(daemon.read_bytes()) if daemon.exists() else {}
        profile_digest = hashlib.sha256(profile_path.read_bytes()).hexdigest()
        if (self._local_daemon_alive(previous.get('pid'), profile_path)
                and previous.get('profile_sha256') == profile_digest):
            self.local_worker_pid = previous['pid']
            return
        # A different transport release may still own the spool. Drain that
        # polling daemon, not its detached scientific supervisors. The next
        # supervisor tick starts this release after the old owner exits.
        pid = previous.get('pid')
        if type(pid) is int and pid > 0:
            try:
                if Path(f'/proc/{pid}/stat').read_bytes().rsplit(b')', 1)[-1].strip().startswith(b'D '):
                    return
                args = Path('/proc/%s/cmdline' % pid).read_bytes().decode(errors='replace').split('\0')
                if (str(profile_path) in args and '--profile' in args
                        and args[args.index('--profile')+1] == str(profile_path)
                        and any(Path(x).name == 'run_rpe_q3_worker.py' for x in args)):
                    if ('--controller' not in args
                            or args[args.index('--controller')+1] != self.controller_url):
                        raise RuntimeError('Existing local worker profile has another controller endpoint')
                    self.local_worker_pid = pid
                    # The first /proc read may have caught transient I/O
                    # sleep. This exact second observation supersedes it.
                    if str(self.worker_script) in args and previous.get('profile_sha256') == profile_digest:
                        return
                    if getattr(self, '_local_rollover_pid', None) != pid:
                        os.kill(pid, signal.SIGTERM)
                        self._local_rollover_pid = pid
                        self.log(event='LOCAL_WORKER_RELEASE_DRAIN', pid=pid, selected_worker=str(self.worker_script))
                    return
            except (OSError, ValueError, IndexError):
                pass
        command = [sys.executable, '-B', str(self.worker_script), '--profile', str(profile_path),
                   '--controller', self.controller_url, '--poll-seconds', '.1']
        if self.distributed.get('controller_queue_first'):
            command = ['nice', '-n', '10', *command]
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
        with (directory/'LOCAL_WORKER.log').open('a') as log:
            self.local_worker = subprocess.Popen(command, cwd=self.root, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        self.local_worker_pid = self.local_worker.pid
        atomic_json(daemon, dict(pid=self.local_worker_pid, profile=str(profile_path),
                                 worker_script=str(self.worker_script), profile_sha256=profile_digest))

    def _supervise_worker_services(self):
        if self.state.closed or self.state.failure or self._user_stop_requested():
            return
        for name, restart in (('relay', self._check_relay_process), ('local', self._check_local_process)):
            try:
                restart()
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                self.log(event='WORKER_SERVICE_RESTART_PENDING', service=name, reason=str(error))

    def _check_relay_process(self):
        directory = getattr(self.state, 'controller_relay_directory', None)
        if directory is None or ((directory/'STOP').exists()
                                  and not getattr(self.state,'relay_release_rollover',False)):
            return
        # The relay can be adopted from a surviving controller invocation.
        # Its lifetime flock, rather than a possibly reused PID, is decisive.
        with (directory/'RELAY.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
        process = getattr(self.state, 'controller_relay_process', None)
        if process is None or process.poll() is not None:
            self.start_controller_relay(self.rpc_server.server_address[1])

    def _check_local_process(self):
        profile = getattr(self, '_local_profile_path', None)
        if profile is not None and self._local_daemon_alive(self.local_worker_pid, profile) is False:
            self._start_local_worker(profile)

    def _restore_pbs_unstarted(self, row):
        from .rpe_q3_coordinator import atomic_json

        detail = row['detail']
        if not detail.get('pbs_admission_exit'):
            return False
        job = self.run_dir/'jobs'/row['method']/row['job_id']
        launch = job/'LAUNCH.json'
        if launch.is_file():
            marker = json.loads(launch.read_bytes())
            if marker.get('attempt_id') == row['attempt_id']:
                history = job/'attempt-history'/row['attempt_id']/'LAUNCH.json'
                if not history.is_file():
                    history.parent.mkdir(parents=True, exist_ok=True)
                    atomic_json(history, marker)
        return self.store.requeue_pbs_buffer(row['job_id'], row['attempt_id'])

    def _host_admission_policy(self):
        """Optional participation is independent of request-specific readiness.

        A configured file is replaced atomically by the operator. Failure to
        read it stops new claims, while previously owned attempts still recover.
        """
        policy = self.distributed.get('host_admission')
        if policy is None: return dict(hosts={}), None
        try:
            if isinstance(policy, (str, Path)):
                path = Path(policy)
                if not path.is_absolute(): path = self.root/path
                st = path.stat()
                signature = (str(path.resolve()), st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
                if self.host_admission_cache.get('signature') != signature:
                    loaded = json.loads(path.read_text())
                    self.host_admission_cache.update(signature=signature, policy=loaded)
                policy = self.host_admission_cache['policy']
            if (not isinstance(policy, dict) or
                    policy.get('schema', 'RPE_Q3_HOST_ADMISSION_V1') != 'RPE_Q3_HOST_ADMISSION_V1' or
                    not isinstance(policy.get('hosts'), dict)):
                raise ValueError('HOST_ADMISSION_POLICY_INVALID')
            for host, rule in policy['hosts'].items():
                if not isinstance(host, str) or not host or not isinstance(rule, dict):
                    raise ValueError('HOST_ADMISSION_HOST_INVALID')
                if type(rule.get('accepting')) is not bool:
                    raise ValueError('HOST_ADMISSION_ACCEPTING_REQUIRED:' + host)
                if 'optional' in rule and type(rule['optional']) is not bool:
                    raise ValueError('HOST_ADMISSION_OPTIONAL_INVALID:' + host)
                if 'max_slots' in rule and (type(rule['max_slots']) is not int or rule['max_slots'] < 0):
                    raise ValueError('HOST_ADMISSION_MAX_SLOTS_INVALID:' + host)
            return policy, None
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return dict(hosts={}), str(exc)

    def _host_admission(self, host, policy, error=None):
        execution_hosts = self.distributed.get('execution_hosts')
        if execution_hosts is not None and host not in execution_hosts:
            return dict(accepting=False, optional=True, max_slots=0,
                        reason='OUTSIDE_FIXED_EXECUTION_HOSTS')
        rule = policy['hosts'].get(host, {})
        disposition=dict(accepting=rule.get('accepting', True) and error is None,
                    optional=rule.get('optional', False), max_slots=rule.get('max_slots'),
                    error=error)
        if rule.get('accepting') is False:
            disposition['reason']=rule.get('reason') or 'UNSPECIFIED_OPERATOR_HOLD'
            expiry=rule.get('until_epoch')
            disposition['until_epoch']=expiry
            if not rule.get('reason') or type(expiry) not in (int,float):
                disposition['review_needed']='OPERATOR_HOLD_WITHOUT_REASON_OR_REVIEW_TIME'
            elif expiry <= time.time():
                disposition['review_needed']='OPERATOR_HOLD_REVIEW_TIME_PASSED'
            # Expiry requests a review, not automatic scientific admission.
        return disposition

    @staticmethod
    def _belongs_to_resource_offer(row, host, report):
        if row.get('host_id') != host:
            return False
        pbs = (report or {}).get('pbs') or {}
        token = pbs.get('allocation_token')
        if token is None:
            return True
        detail = row.get('detail') or {}
        if isinstance(detail, str):
            detail = json.loads(detail)
        old_token = detail.get('pbs_allocation_token')
        if old_token is not None:
            return old_token == token
        owner = (row.get('job_id'), row.get('attempt_id'), row.get('request_sha256'))
        return owner not in {tuple(value) for value in pbs.get('other_allocation_owners', ())}

    def _offer_owners(self, host, owned, report=None):
        if report is None:
            report = self.hosts.get(host, {}).get('resource_report')
        return [row for row in owned if self._belongs_to_resource_offer(row, host, report)]

    def _resource_owners(self, host, owned, report=None):
        return [row for row in self._offer_owners(host, owned, report)
                if self._uses_pbs_task_resources(row)]

    def _host_new_slots(self, host, slots, admission, *, owned=None):
        if not admission['accepting']: return 0
        maximum = admission['max_slots']
        if maximum is None: return slots
        # UNKNOWN and completed-but-untransferred attempts still belong to this
        # host. A communication outage must not open another execution slot.
        owned = self._owned_attempts() if owned is None else owned
        count = len(self._offer_owners(host, owned))
        return min(slots, max(0, maximum-count))

    def _local_calibration_pair_allows(self, host, request, *, owned=None):
        trial = self.distributed.get('local_calibration_pair')
        if host != 'local' or trial is None:
            return True
        active = [row['job_id'] for row in (self._owned_attempts() if owned is None else owned)
                  if row['host_id'] == host]
        if not active:
            return True
        if len(active) != 1 or not request.get('preparation'):
            return False
        owned = [self.store.row(active[0])['request']]
        preparations = [(item.get('preparation') or {}) for item in [*owned, request]]
        pf_providers = {'PF_SIGNALS', 'PF_AUDIT', 'PF_HOLDOUT_AUDIT', 'PF_MODEL_FREEZE', 'PF_FINISH'}
        pf_pair = trial.get('pf_preparation') and all(p.get('provider') in pf_providers for p in preparations)
        calibration_pair = all(p.get('provider') == 'DF_CALIBRATION' and p.get('parallel_df_price_axes') is True
                               for p in preparations)
        if not (pf_pair or calibration_pair):
            return False
        from .rpe_q3_resources import resource_snapshot
        profile = self.distributed['local_worker']
        budget = resource_snapshot(profile)
        free = [budget[key] for key in ('machine_mem_available_bytes', 'remaining_group_memory_bytes')
                if budget.get(key) is not None]
        from .rpe_pbs_worker import request_cpu_footprint
        try:
            cpus = sum(request_cpu_footprint(profile, item) for item in [*owned, request])
        except (KeyError, ValueError):
            return False
        return (bool(free) and min(free) >= trial['memory_reserve_bytes']
                and (budget.get('allowed_cpu_count') or 0) >= cpus)

    def _wait_for_preparation_preference(self, host, row, policy, error, *, owned=None):
        preference = self.distributed.get('preparation_host_preference')
        prep = row['request'].get('preparation') or {}
        if not preference or prep.get('provider') not in preference['providers']:
            return False
        preferred = preference['host']
        if (host == preferred or time.time() - row['enqueued_epoch'] >= preference['seconds']
                or not self._host_supports_stage(preferred, row['request'])
                or not self._offer_free(preferred, policy, error, owned=owned)):
            return False
        record = self.preparation_pending.get(row['job_id'], {})
        return preferred not in record.get('failures', {})

    def _owned_attempts(self, rows=None):
        if rows is None and hasattr(self.store,'owned_rows'):
            rows=self.store.owned_rows()
        elif rows is None:
            with self.store._connection() as database:
                rows=[dict(row) for row in database.execute(
                    "SELECT job_id,host_id,attempt_id,request_sha256,state,method,detail,assigned_epoch FROM jobs "
                    "WHERE host_id IS NOT NULL AND state IN "
                    "('ASSIGNED','STARTING','RUNNING','UNKNOWN','COMPLETED_PENDING_TRANSFER') ORDER BY rowid")]
        # UNKNOWN still owns the request. Release only its capacity when
        # the worker proved it exited or a retired PBS allocation is verified.
        def released(row):
            if row['state'] != 'UNKNOWN':
                return False
            if (row['method'].startswith('PREPARATION:')
                    and (row['job_id'], row['attempt_id']) in self.retired_preparation_attempts):
                return True
            detail = row['detail'] if isinstance(row['detail'], dict) else json.loads(row['detail'])
            return detail.get('resource_released') is True and detail.get('automatic_retry') is False

        return [row for row in rows if not released(row)]

    def _worker_contact_check_due(self):
        state = self.state
        if state.closed or not tasks_with_status(state,'RUNNING'):
            return False
        if not hasattr(state, 'allocation_epoch'):
            return False  # DistributedExecutor startup has not reached the worker setup.
        if not getattr(self, '_worker_services_ready', False):
            # Restored attempts cannot report before this endpoint opens.
            return False
        # The poller drains on purpose during a rollover. The successor owns reconciliation.
        return not self._controller_rollover_requested()

    def _check_worker_contact(self):
        """Yield waiters after lost contact while keeping the queue attempt owned."""
        state = self.state
        with state.cv:
            if not self._worker_contact_check_due():
                return
        # Read the durable owners without the shared condition: this check
        # runs every few seconds and usually finds no lost contact. A row
        # that looks lost is confirmed by the locked read below. An owner
        # committed after this read carries a fresh assignment epoch; any
        # other change is seen by the next check, well within the grace.
        advisory = self.store.owned_rows() if hasattr(self.store, 'owned_rows') else None
        with state.cv:
            if not self._worker_contact_check_due():
                return
            now = time.time()
            relay = self.distributed.get('relay') or {}
            pbs = self.distributed.get('pbs') or {}
            grace = 3 * max(30, relay.get('request_timeout_seconds', 30),
                            pbs.get('request_timeout_seconds', 20),
                            self.allocation_config.get('remote_offer_ttl_seconds', 0))
            with self.worker_contact_lock:
                recent = self.worker_contact.copy()
            # A resumed or rolled-over controller restores saved results
            # before it serves workers. Count the grace from the opening.
            opened = getattr(self, '_worker_contact_epoch', state.allocation_epoch)
            def lost(row):
                task = state.tasks.get(self.run_dir/'jobs'/row['method']/row['job_id'])
                if task is None or task.status != 'RUNNING':
                    return None
                observed = self.hosts.get(row['host_id'], {}).get('epoch', opened)
                if now - max(observed, row['assigned_epoch'], recent.get(row['host_id'], 0), opened) <= grace:
                    return None
                return task
            if advisory is not None and not any(lost(row) for row in self._owned_attempts(advisory)):
                return
            for row in self._owned_attempts():
                task = lost(row)
                if task is None:
                    continue
                assigned = row['assigned_epoch']
                task.error = 'WORKER_CONTACT_LOST'
                self._finished(task, None, assigned)
                task.view.log(event='WORKER_CONTACT_LOST', job=row['job_id'], host_id=row['host_id'],
                              attempt_id=row['attempt_id'], owner_preserved=True, automatic_retry=False)

    def _offer_free(self, host, policy, error=None, *, owned=None, current_poll=None):
        """Fresh unused capacity, never a lease on an assigned evaluation."""
        info = self.hosts.get(host)
        if not self._offer_fresh(host) and not self._inflight_direct_offer(host, current_poll):
            return 0
        if info.get('accepting_new_jobs') is False: return 0
        admission = self._host_admission(host, policy, error)
        owned = self._owned_attempts() if owned is None else owned
        free = self._host_new_slots(host, info['reported_slots'], admission, owned=owned)
        # Transfer-pending attempts retain result ownership and storage
        # reservations, but have finished their worker-side computation.
        current = {row['attempt_id'] for row in self._resource_owners(host, owned, info.get('resource_report'))}
        # An offer cannot be reused by another poll after its free slot has
        # already been committed to an attempt by this controller.
        free = max(0, free-len(current-set(info.get('owned_at_offer', []))))
        capacity = info.get('capacity')
        if type(capacity) is int and capacity >= 0:
            free = min(free, max(0, capacity-len(current)))
        return free

    def _offer_fresh(self, host):
        ttl = self.allocation_config['offer_ttl_seconds']
        info = self.hosts.get(host, {})
        manager = self.pbs_manager
        if manager is not None and host in manager.configured:
            pbs = (info.get('resource_report') or {}).get('pbs') or {}
            if not manager.accepting_allocation(host, pbs.get('job_id')):
                return False
            # A PBS poll traverses two shared-spool exchanges, and can carry
            # several fixed-input checks. Use the gateway's transport window.
            ttl = max(ttl, manager.settings.get('request_timeout_seconds', 20))
        elif 'remote_offer_ttl_seconds' in self.allocation_config and any(
                w['host_id'] == host for w in (self.distributed.get('relay') or {}).get('workers', ())):
            ttl = self.allocation_config['remote_offer_ttl_seconds']
        return time.monotonic() - info.get('observed_monotonic', float('-inf')) <= ttl

    def _inflight_direct_offer(self, host, poll_started):
        """The replying direct poll owns its offer, not another host's stale offer."""
        if poll_started is None:return False
        info = self.hosts.get(host, {})
        if info.get('poll_started') != poll_started:return False
        if self.pbs_manager is not None and host in self.pbs_manager.configured:return False
        if any(w['host_id'] == host for w in (self.distributed.get('relay') or {}).get('workers', ())):return False
        # The transport may wait longer for an already committed receipt.
        # A newer observation or a completed/lost RPC cannot extend this offer.
        return time.monotonic() - poll_started <= _DIRECT_OFFER_SECONDS

    def _refresh_capacity(self, policy, error=None, *, queue=None, rows=None, owned=None, current_offer=None):
        if not self.state.allocation_auto: return
        owned = self._owned_attempts() if owned is None else owned
        queue = self._ready_queue() if queue is None else queue
        available = {host:self._offer_free(host, policy, error, owned=owned,
                     current_poll=current_offer[1] if current_offer and host == current_offer[0] else None)
                     for host in self.hosts.copy()}
        available = {host:min(free,len(queue)) for host,free in available.items() if free > 0}
        usable = len(self._match_ready_jobs(queue, available, owned=owned, rows=rows))
        capacity = max(1, len(owned)+usable)
        with self.state.cv:
            if capacity != self.state.allocation_capacity:
                self.state.allocation_capacity = capacity
                self.log(event='AUTO_CAPACITY', capacity=capacity, unresolved_owned=len(owned),
                         ready_jobs=len(queue), fresh_free_slots=sum(available.values()),
                         request_compatible_slots=usable,
                         reason='MATCHED_READY_REQUESTS_TO_PARTICIPATING_FRESH_ELIGIBLE_SLOTS')

    def set_hchain_preparation_priority(self, ranks, *, kappa=None):
        """Publish the complete rank table before enabling any new claims."""
        published = dict(ranks)
        with self.state.cv:
            self.hchain_preparation_priority = published
            self._priority_revision = getattr(self, '_priority_revision', 0) + 1
            if kappa is not None:
                self.state.hchain_kappa_priorities = kappa
            self.hchain_priority_pending = False
            self.state.cv.notify_all()

    def q3_incumbent_leverage_sink(self):
        """Share only operational ranking evidence, never alter a Q3 request."""
        if (not getattr(self, 'q3_time_priority', False)
                or self.method not in self.distributed.get('q3_incumbent_leverage_methods', ())):
            return None

        def publish(evidence):
            with self.state.cv:
                active = {(t.proposal.get('configuration_id'), tuple(t.proposal.get('vector', ())))
                          for t in tasks_with_status(self.state, 'RUNNING') if t.view.method == self.method}
                evidence = {key: value for key, value in evidence.items() if key not in active}
                current = getattr(self.state, 'q3_incumbent_leverage_evidence', {})
                if current.get(self.method) != evidence:
                    self.state.q3_incumbent_leverage_evidence = dict(current, **{self.method: evidence})
                    self.state.cv.notify_all()
                return evidence

        return publish

    def q3_proposal_estimator(self):
        """Estimate unreserved candidates without pinning a new CPU width."""
        if not self.q3_time_priority:
            return None
        timing = self.q3_priority_timings
        if timing is None:
            return lambda proposal: None
        timing.refresh(background=True)
        estimate_seconds = timing.snapshot_estimator()
        from .rpe_host_profiles import select_host_profile
        local = self.distributed.get('local_worker') or {}

        def estimate(proposal):
            route = self.route(proposal['configuration_id'])
            if not route or route['kind'] != 'hchain_scoped_q3':
                return None
            nx, ny = O.split(proposal['vector'])
            execution = {}
            if self.prefix_cache_directory is not None:
                execution.update(prefix_cache_directory=self.prefix_cache_directory,
                                 prefix_checkpoint_rounds=self.prefix_checkpoint_rounds)
            if self.large_shot_bounds:
                execution['large_shot_bounds'] = True
            # Without a request ID the ordinary selector uses the configured
            # CPU footprint and does not reserve a learned width in SQLite.
            request = dict(method=self.method, route=route, optimizer_source=self.optimizer_source,
                           N_X=nx, N_Y=ny, execution_profile=execution)
            profile = select_host_profile(local, {'request': request})
            return estimate_seconds(request, profile)

        return estimate

    def _ready_queue(self, *, rows=None, readiness=None, tasks=None, include_preparation=True, probe_only=False):
        manager = getattr(self, 'pbs_manager', None)
        offline_priority = manager.offline_priority() if hasattr(manager, 'offline_priority') else {}
        finish_small = self.distributed.get('finish_small_scaled_points') is True
        kappa_candidates, kappa_preparations = getattr(self.state, 'hchain_kappa_priorities', ({}, {}))
        stage_index = int(finish_small)

        def priority(task):
            preparation = task.rule['kind'] == 'preparation'
            conditional = (task.proposal.get('origin', {}).get('kind') == 'CHAIN_LOOKAHEAD_IF_PREVIOUS_PASSES'
                           and not task.demand)
            if self.distributed.get('controller_queue_first'):
                # Fill workers from ready independent steps across candidates.
                # A candidate's current Q3 does not outrank others' preparation.
                rank = int(conditional)
            else:
                rank = 2 if not task.demand else int(self.distributed.get('live_ready_refill', False) and preparation)
                if self.distributed.get('work_conserving_search') and not preparation and not task.demand and not conditional:
                    rank = 1
            hchain = getattr(self, 'hchain_preparation_priority', None)
            if hchain is not None and not preparation and task.demand:
                # A ready Q3 advances the actual candidate and ranking directly.
                rank = -1
            if preparation and hchain is not None:
                default = (float('inf'), 3) if finish_small else (3,)
                priority_key = hchain.get(task.job.name, default)
                if kappa_preparations:
                    # Keep cost-deferred prices after ordinary work even if
                    # one happens to share a probe with a prioritized family.
                    kappa = ((math.inf,) if priority_key[stage_index] == 3 else
                             kappa_preparations.get(task.job.name, (math.inf,)))
                    priority_key = (*priority_key[:stage_index], kappa, *priority_key[stage_index:])
            else:
                priority_key = (0,)
            return (getattr(task, 'optional_price_validation', False), rank,
                    offline_priority.get(task.owner, offline_priority.get(task.view.method, len(offline_priority))),
                    priority_key,
                    self.state.owner_clock.get(task.owner, -1), task.enqueue)

        if tasks is None:
            with self.state.cv:
                tasks = tasks_with_status(self.state,'QUEUED')
        queue = sorted((task for task in tasks if task.status == 'QUEUED'
                       and (task.rule['kind'] != 'preparation' or include_preparation and (rows is None or task.job.name in rows)
                            and (readiness.get(task.job.name,False) if readiness is not None else
                                 self._task_ready(task, None if rows is None else rows[task.job.name], verify=False)))), key=priority)
        if (rows is not None and self.distributed.get('preparation_time_priority') is True
                and self._independent_local_host('local')
                and self.distributed.get('preparation_resource_observations')):
            # Re-rank already-ready price work, never change the dispatch
            # lanes, shared cost deferrals, Q3 positions, or an owned attempt.
            # A limited lookahead scales with the actual local worker pool;
            # remaining work stays in the queue and is considered as it drains.
            local = self.distributed.get('local_worker') or {}
            cpus = ((local.get('slot_policy') or {}).get('resource_limits') or {}).get('cpu_count')
            slots = local.get('slots', 1)
            window = 4 * max(1, cpus if type(cpus) is int else slots if type(slots) is int else 1)
            by_lane = defaultdict(list)
            examined = defaultdict(int)
            for index, task in enumerate(queue):
                if task.rule['kind'] != 'preparation':
                    continue
                row = rows.get(task.job.name) or {}
                stage = (row.get('request', {}).get('preparation') or {}).get('stage')
                if stage not in ('compile', 'audit'):
                    continue
                base = priority(task)
                if getattr(self, 'hchain_preparation_priority', None) is None:
                    tier = base[3][:1]
                else:
                    phase = stage_index + bool(kappa_preparations)
                    tier = base[3][:phase + (2 if base[3][phase] == 2 else 1)]
                lane = (*base[:3], stage, tier)
                if examined[lane] >= window:
                    continue
                examined[lane] += 1
                value = self._preparation_forecast('local', row, include_hchain=True, time_only=True).get('seconds')
                if type(value) in (int, float) and math.isfinite(value) and value > 0:
                    by_lane[lane].append((index, value, task))
            for measured in by_lane.values():
                for (index, _, _), (_, _, task) in zip(measured, sorted(measured, key=lambda item:(item[1],item[0]))):
                    queue[index] = task
        if rows is not None and getattr(self.state, 'width_preparation_progress_priority', False):
            # Like the H2 preparation order, advance candidates with the
            # smallest remaining workload. Width tasks carry candidate
            # identity in their declared output workspace; shared or
            # unclassified work keeps the existing queue position.
            candidates, remaining = {}, Counter()
            for job, row in rows.items():
                stage = row['request'].get('preparation') or {}
                if (row['state'] != 'QUEUED' or not stage or stage.get('optional_price_validation')
                        or row['method'] in self.pbs_held_methods):
                    continue
                scopes = set()
                for output in stage.get('outputs', ()):
                    path = PurePosixPath(output).parts
                    if not path or path[0] != 'workspace':
                        continue
                    for i in range(1, len(path) - 2):
                        if path[i] in ('completion', 'pf_auto') and path[i+1] == 'candidates':
                            scopes.add(path[:i+3])
                            break
                if len(scopes) == 1:
                    candidate, = scopes
                    candidates[job] = candidate
                    remaining[candidate] += 1

            lanes = defaultdict(list)
            for index, task in enumerate(queue):
                if task.rule['kind'] == 'preparation' and (candidate := candidates.get(task.job.name)):
                    lanes[priority(task)[:3]].append((index, remaining[candidate], task))
            for lane in lanes.values():
                for (index, _, _), (_, _, task) in zip(lane, sorted(lane, key=lambda entry:entry[1])):
                    queue[index] = task
        if strict_q3_point_order(self):
            from .rpe_q3_timing import prioritize_kappa_q3, strict_q3_order
            from .rpe_scaled_shots import RULE

            # One order across methods, configurations and horizons: point k,
            # then M, then count-table size. Preparation and other lanes keep
            # their positions; the demand flag no longer moves a Q3 ahead of
            # a smaller point of another method (2026-12-09, H8: about 39% of
            # one part's launches passed a waiting smaller PR_DF point).
            positions = [index for index, task in enumerate(queue)
                         if task.proposal.get('origin', {}).get('kind') == RULE]
            ordered = sorted((queue[index] for index in positions), key=lambda task: strict_q3_order(task.proposal))
            for index, task in zip(positions, ordered):
                queue[index] = task
            if kappa_candidates:
                # Adaptive κ keeps its rank only among PR_DF work at the same k and M.
                prioritize_kappa_q3(queue, kappa_candidates, lambda task: task.proposal,
                    lane=lambda task: strict_q3_order(task.proposal)[:3] if task.view.method == 'PR_DF'
                    and task.proposal.get('origin', {}).get('kind') == RULE else None)
            return queue
        if self._independent_local_host('local'):
            from .rpe_q3_timing import (balance_q3_horizons, q3_grid_level,
                                        reorder_measured_q3, short_q3_order)
            from .rpe_scaled_shots import RULE

            # Keep preparation and other queue lanes in their existing positions.
            # Resource and readiness checks can still skip the first candidate.
            positions = [index for index, task in enumerate(queue)
                         if task.proposal.get('origin', {}).get('kind') == RULE
                         and q3_horizon_lane(task.proposal) is None]
            balanced = [index for index, task in enumerate(queue)
                        if q3_horizon_lane(task.proposal) is not None]
            # A single-M independent search has no balance_horizon_q3
            # marker in its immutable request. Rank within its existing grid
            # lane, not by adding a new origin field.
            single = positions if (not probe_only and getattr(self, 'q3_priority_single_horizon', False)
                                   and self.q3_priority_timings is not None) else []
            timed = balanced + single
            estimate = None
            if timed and getattr(self, 'q3_time_priority', False):
                timing = self.q3_priority_timings
                if timing is None:
                    estimate = lambda task: None
                else:
                    timing.refresh(background=True)
                    estimate_seconds = timing.snapshot_estimator()
                    from .rpe_q3_timing import _q3_forecast_profile
                    forecast_rows = rows
                    if forecast_rows is None:
                        forecast_rows = getattr(self, 'queue_snapshot_rows', {})
                        if single:
                            forecast_rows = {**forecast_rows, **self.store.rows_for(
                                queue[index].job.name for index in single)}

                    def estimate(task):
                        row = forecast_rows.get(task.job.name)
                        if row is not None:
                            profile = _q3_forecast_profile(row.get('eligibility') or {}, 'local')
                            return estimate_seconds(row['request'], profile)
                        # Readiness can rank new tasks before the next
                        # dispatch snapshot without loading full queue rows.
                        saved = getattr(task, 'q3_timing_input', None)
                        return estimate_seconds(*saved) if saved is not None else None

            evidence = getattr(self.state, 'q3_incumbent_leverage_evidence', {})
            diagnostics = {}
            def candidate_evidence(task):
                return evidence.get(task.view.method, {}).get(
                    (task.proposal.get('configuration_id'), tuple(task.proposal['vector'])))

            for index, task in zip(balanced, balance_q3_horizons(
                    (queue[index] for index in balanced), lambda task: task.proposal, estimate=estimate,
                    leverage=candidate_evidence if evidence else None,
                    on_leverage=diagnostics.update if evidence and not probe_only else None), strict=True):
                queue[index] = task
            if single:
                for index, task in zip(single, balance_q3_horizons(
                        (queue[index] for index in single), lambda task: task.proposal, estimate=estimate,
                        leverage=candidate_evidence if evidence else None,
                        on_leverage=diagnostics.update if evidence else None), strict=True):
                    queue[index] = task
            if evidence and timed and not probe_only:
                scored = [(index, queue[index], diagnostics[id(queue[index])])
                          for index in timed if id(queue[index]) in diagnostics]
                if scored:
                    promoted = [entry for entry in scored if entry[2]['priority_factor'] > 1.]
                    index, task, fact = (promoted[0] if promoted else max(scored, key=lambda x: x[2]['score']))
                    signature = (task.job.name, bool(promoted), fact['decision'], round(fact['score'], 1), fact['competitors'])
                    old, last = getattr(self.state, 'q3_incumbent_leverage_log', (None, float('-inf')))
                    now = time.monotonic()
                    if (signature != old and now-last >= 15) or now-last >= 300:
                        self.state.q3_incumbent_leverage_log = (signature, now)
                        self.log(event='Q3_INCUMBENT_LEVERAGE_PRIORITY', job=task.job.name,
                                 queue_position=index, promoted=bool(promoted),
                                 compared_candidates=len(scored), boosted_candidates=len(promoted), **fact)
                elif (configured := [index for index in timed
                                      if queue[index].view.method in self.distributed.get('q3_incumbent_leverage_methods', ())]):
                    index=configured[0]; task=queue[index]
                    signature=(task.job.name,False,'NO_COMPARABLE_CUTOFF_OR_GRID')
                    old,last=getattr(self.state,'q3_incumbent_leverage_log',(None,float('-inf')))
                    now=time.monotonic()
                    if (signature!=old and now-last>=15) or now-last>=300:
                        self.state.q3_incumbent_leverage_log=(signature,now)
                        self.log(event='Q3_INCUMBENT_LEVERAGE_PRIORITY',job=task.job.name,queue_position=index,
                                 promoted=False,compared_candidates=0,boosted_candidates=0,
                                 decision='NO_COMPARABLE_CUTOFF_OR_GRID',candidate_method=task.view.method)
            positions = [] if single else positions
            ordered = sorted((queue[index] for index in positions),
                             key=lambda task: short_q3_order(task.proposal))
            for index, task in zip(positions, ordered):
                queue[index] = task
            grid = [(index, level, queue[index]) for index in positions
                    if (level := q3_grid_level(queue[index].proposal)) is not None]
            for (index, _, _), (_, _, task) in zip(grid, sorted(grid, key=lambda entry: entry[1])):
                queue[index] = task
            if rows is not None and len(grid) > 1 and (path := os.environ.get('RPE_NODE_Q3_CPU_DB')):
                from .rpe_host_profiles import q3_timing_seconds

                now = time.monotonic()
                refreshed, estimates = getattr(self, '_q3_timing_estimates', (float('-inf'), {}))
                if now-refreshed >= 5:
                    try:
                        estimates = q3_timing_seconds(path)
                    except (OSError, ValueError, sqlite3.Error):
                        pass
                    self._q3_timing_estimates = (now, estimates)
                if estimates:
                    # The first sort can change the level at a slot.
                    ordered_grid = [(index, q3_grid_level(queue[index].proposal), queue[index])
                                    for index, _, _ in grid]
                    reorder_measured_q3(queue, ordered_grid, rows, estimates)
            if finish_small:
                # Different methods can offer work concurrently. Keep the
                # measured ordering inside a point, and preparation positions.
                positions = [i for i, task in enumerate(queue)
                             if task.proposal.get('origin', {}).get('kind') == RULE]

                def point(task):
                    level = q3_grid_level(task.proposal)
                    M = task.proposal['origin'].get('M', float('inf'))
                    return level if level is not None else float('inf'), M

                for i, task in zip(positions, sorted((queue[i] for i in positions), key=point)):
                    queue[i] = task
                if kappa_candidates:
                    from .rpe_q3_timing import prioritize_kappa_q3

                    prioritize_kappa_q3(queue, kappa_candidates, lambda task: task.proposal,
                        lane=lambda task: (point(task), task.demand) if task.view.method == 'PR_DF'
                        and task.proposal.get('origin', {}).get('kind') == RULE else None)
        return queue

    def _ready_queue_snapshot(self, *, defer_if_busy=False):
        # This is the dispatch lane: read durable rows once and defer the
        # preparation dependency/artifact scan until a matching host exists.
        condition = self.state.cv
        if not condition.acquire(timeout=_NATIVE_POLL_QUEUE_WAIT_SECONDS if defer_if_busy else -1):
            return None
        try:
            index = self.state.tasks
            tasks = (index.read_generation().queued if isinstance(index, TaskIndex) else
                     {task.job.name:task for task in tasks_with_status(self.state,'QUEUED')})
        finally:
            condition.release()
        if not hasattr(self,'queue_snapshot_lock') or not hasattr(self.store,'queue_rows_delta'):
            rows = self.store.rows_for(tasks)
        else:
            # Never hold the cache mutex during shared-filesystem SQLite
            # reads. Each caller gets one coherent transaction snapshot;
            # out-of-order readers must not roll back the shared revision.
            with self.queue_snapshot_lock:
                previous_revision,known=self.queue_snapshot_revision,self.queue_snapshot_rows
            revision,changed,updates=self.store.queue_rows_delta(tasks,previous_revision,known)
            rows={job:row for job,row in known.items() if job in tasks and job not in changed}
            rows.update(updates)
            with self.queue_snapshot_lock:
                if self.queue_snapshot_revision is None or revision>=self.queue_snapshot_revision:
                    self.queue_snapshot_revision,self.queue_snapshot_rows=revision,rows
        # Only queue candidates, not ready proof. _match_ready_jobs and the
        # claim path check actual dependencies before using these rows.
        possible={job:True for job,row in rows.items() if row['state']=='QUEUED'}
        return self._ready_queue(rows=rows,readiness=possible,tasks=tuple(tasks.values())), dict(rows)

    def _prepared_offer_snapshot(self, offered):
        """Reuse the published ready rows for a preparation-only offer."""
        state = self.state
        if not offered or not state.cv.acquire(blocking=False):
            return None
        try:
            _, cached_rows = getattr(state, 'live_ready_queue_rows', (None, {}))
            if not all(job in cached_rows and cached_rows[job]['state'] == 'QUEUED' for job in offered):
                return None
            if (getattr(state, 'live_ready_rank_table', None) is not getattr(self, 'hchain_preparation_priority', None)
                    or getattr(state, 'live_ready_dispatch_kappa', None) is not getattr(state, 'hchain_kappa_priorities', None)):
                return None
            if isinstance(state.tasks, TaskIndex):
                generation = state.tasks.read_generation()
                if generation.q3:
                    return None
                queued = generation.queued.values()
            else:
                queued = tasks_with_status(state, 'QUEUED')
            width_priority = getattr(state, 'width_preparation_progress_priority', False)
            order = getattr(state, 'live_ready_dispatch_order', None)
        finally:
            state.cv.release()
        if (width_priority or any(task.rule['kind'] != 'preparation'
                or task.proposal.get('origin', {}).get('kind') == 'CHAIN_LOOKAHEAD_IF_PREVIOUS_PASSES'
                for task in queued)):
            # Mixed Q3 grids and ordered lookahead need their whole
            # outstanding frontier, including jobs without current proofs.
            return None
        tasks = tuple(task for task in queued if task.job.name in cached_rows)
        rows = {task.job.name: cached_rows[task.job.name] for task in tasks
                if cached_rows[task.job.name]['state'] == 'QUEUED'}
        if not all(job in rows for job in offered):
            return None
        # Cached rows only limit advisory planning. The real claim still
        # compares current ownership, exact eligibility and fresh proof.
        if order is not None and len(order) == len(rows) and all(job in rows for job in order):
            by_name = {task.job.name: task for task in tasks}
            return [by_name[job] for job in order], rows
        readiness = dict.fromkeys(rows, True)
        return self._ready_queue(rows=rows, readiness=readiness, tasks=tasks), rows

    def _published_native_offer_snapshot(self, offered, budget, errors):
        """Plan from published work and the complete waiting Q3 grid."""
        state = self.state
        proofs = self._native_worker_facts().keys() - errors.keys()
        if not state.cv.acquire(timeout=_NATIVE_POLL_QUEUE_WAIT_SECONDS):
            return None
        try:
            order = getattr(state, 'live_ready_dispatch_order', None)
            kappa = getattr(state, 'hchain_kappa_priorities', None)
            # The priority table is replaced atomically. A publication
            # still being refreshed cannot supply work in a superseded order.
            if order is None or getattr(state, 'live_ready_dispatch_kappa', None) is not kappa:
                return None
            _, cached = state.live_ready_queue_rows
            if isinstance(state.tasks, TaskIndex):
                generation = state.tasks.read_generation()
                queued, q3 = generation.queued, generation.q3.keys()
                if getattr(state, 'live_ready_rank_table', None) is not getattr(self, 'hchain_preparation_priority', None):
                    return None
                if getattr(state, 'live_ready_q3_revision', state.tasks.queued_q3_revision) != state.tasks.queued_q3_revision:
                    return None
            else:
                queued = {task.job.name: task for task in tasks_with_status(state, 'QUEUED')}
                q3 = {job for job, task in queued.items() if task.rule['kind'] != 'preparation'}
            ordered = getattr(state, 'live_ready_positions', None)
            feedback = getattr(state, 'live_ready_feedback', None) or {}
            q3_revision = getattr(state.tasks, 'queued_q3_revision', None)
        finally:
            state.cv.release()
        # Membership, ranks and feedback are replace-only publications.
        # Ownership, task identity and Q3 generation are rechecked at claim.
        preferred = set(offered) & queued.keys()
        if ordered is None:
            ordered = {job: i for i, job in enumerate(order)}
        # A new grid point may change the lowest outstanding k. Use the
        # ordinary snapshot until the background lane includes it.
        if not (q3 | preferred) <= ordered.keys():
            return None
        for job in q3:
            eligibility = cached[job]['eligibility']
            saved_hosts = None if eligibility is None else frozenset(eligibility['eligible_host_ids'])
            if queued[job].supply_hosts != saved_hosts:
                return None
        prepared = {row['job'] for row in feedback.get('live_headroom_ready', ())
                    if row['job'] in proofs and row['class'].startswith('preparation:')
                    and budget.fit(row['class'], row['cpu'], False) is not None}
        selected = (q3 | preferred | prepared) & queued.keys() & ordered.keys()
        candidates = selected & proofs
        if not candidates:
            return None
        if any(not queued[job].demand and queued[job].proposal.get('origin', {}).get('kind')
               == 'CHAIN_LOOKAHEAD_IF_PREVIOUS_PASSES' for job in candidates | preferred):
            # Conditional lookahead still depends on skips in the full
            # ordered queue, including unproven preparation work.
            return None
        queue = [queued[job] for job in sorted(selected, key=ordered.__getitem__)]
        rows = {task.job.name: cached[task.job.name] for task in queue}
        return (queue, rows), q3_revision, kappa

    def _native_queue_version(self):
        state = self.state
        if isinstance(state.tasks, TaskIndex):
            return (state.tasks.queued_revision, state.clock, self.pbs_held_methods,
                    getattr(self, 'hchain_preparation_priority', None),
                    getattr(state, 'hchain_kappa_priorities', None),
                    getattr(state, 'q3_incumbent_leverage_evidence', None),
                    getattr(state, 'width_preparation_progress_priority', False))
        return None

    def _native_offer_snapshot(self, offered, deadline, *, background=False, wait_for_ready=False):
        """Refresh the mixed queue without holding up the published-work path."""
        condition = self.state.cv
        if background and (snapshot := self._prepared_offer_snapshot(offered)) is not None:
            return snapshot, 'QUEUE_LOCK_BUSY', True, None
        with self.native_dispatch_snapshot_lock:
            pending = self.native_dispatch_snapshot
            reading = pending is not None and not pending.done()
            if reading and not (background and wait_for_ready):
                return None, 'QUEUE_SNAPSHOT_PENDING', None, None
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                return None, 'OFFER_EXPIRED', None, None
            if pending is not None and not reading and pending.exception() is None:
                snapshot, _, version, finished = pending.result()
                if (snapshot is not None and version is not None
                        and time.monotonic()-finished <= self.allocation_config['offer_ttl_seconds']
                        and condition.acquire(blocking=False)):
                    try:
                        if version == self._native_queue_version():
                            queue, rows = snapshot
                            return (list(queue), dict(rows)), 'QUEUE_LOCK_BUSY', True, version
                    finally:
                        condition.release()
            if not reading:
                pending = self.native_dispatch_snapshot = Future()

        def read_snapshot():
            try:
                snapshot = None if background else self._prepared_offer_snapshot(offered)
                prepared_cache = snapshot is not None
                version = None
                if (snapshot is None and time.monotonic() < deadline
                        and condition.acquire(timeout=_NATIVE_POLL_QUEUE_WAIT_SECONDS)):
                    try:
                        version = self._native_queue_version()
                    finally:
                        condition.release()
                    busy_ms = max(1, int((deadline-time.monotonic())*1000))
                    with self.store.bounded_busy_timeout(busy_ms):
                        snapshot = self._ready_queue_snapshot(defer_if_busy=True)
                pending.set_result((snapshot, prepared_cache, version, time.monotonic()))
            except Exception as error:
                pending.set_exception(error)
                if background:
                    self.log(event='NATIVE_QUEUE_SNAPSHOT_READ_FAILED', reason=str(error))

        if not reading:
            threading.Thread(target=read_snapshot, name='rpe-dispatch-snapshot', daemon=True).start()
        if background and not wait_for_ready:
            return None, 'QUEUE_SNAPSHOT_PENDING', None, None
        wait = max(0., deadline-time.monotonic())
        if background:
            # A current offer for proved work can use the read already in
            # flight. Keep idle discovery asynchronous and use the existing
            # dispatch snapshot freshness window as the wait bound.
            wait = min(wait, self.allocation_config['offer_ttl_seconds'])
        try:
            snapshot, prepared_cache, version, _ = pending.result(timeout=wait)
        except TimeoutError:
            if pending.done() and pending.exception() is not None:
                raise
            reason = 'QUEUE_SNAPSHOT_PENDING' if background and time.monotonic() < deadline else 'OFFER_EXPIRED'
            return None, reason, None, None
        except sqlite3.OperationalError as error:
            if (getattr(error, 'sqlite_errorcode', 0) or 0) & 255 not in (
                    sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_PROTOCOL):
                raise
            snapshot, prepared_cache, version = None, False, None
        if time.monotonic() >= deadline:
            return None, 'OFFER_EXPIRED', None, None
        if snapshot is not None and version is not None:
            # Eligibility refresh can replace a row in this poll's working copy.
            queue, rows = snapshot
            snapshot = list(queue), dict(rows)
        return snapshot, 'QUEUE_LOCK_BUSY', prepared_cache, version

    def _budget_reserved(self):
        cap = self.state.budgets.get(self.method)
        return type(cap) is int and self.store.counts(self.method) >= cap

    @staticmethod
    def _uses_pbs_task_resources(row):
        # Workers publish this state after the adapter and local collection
        # have both finished. Transfer still owns the attempt and result bytes.
        return row.get('state') != 'COMPLETED_PENDING_TRANSFER'

    def _ready_cpu_supply(self, ready, owned, policy, error):
        """Measure compatible waiting work against each fresh worker's CPU offer."""
        from .rpe_pbs import GIB, owned_resource_need, task_estimate
        from .rpe_pbs_worker import runtime_cpu_footprint

        manager = self.pbs_manager
        if hasattr(self, '_observation_data'):
            waiting = self._observation_data[0]
            snapshot = getattr(self, '_observed_active', None)
            if snapshot is None:
                snapshot = self.store.rows_for(row['job_id'] for row in owned)
        else:
            waiting = snapshot = self.store.rows_for([t.job.name for t in ready] + [r['job_id'] for r in owned])
        rows = [waiting[task.job.name] for task in ready if task.job.name in waiting]
        owned_rows = [snapshot[row['job_id']] for row in owned]
        supply = {}
        eligible = {}
        live_remaining = {}
        for host, info in self.hosts.items():
            if (not self._offer_fresh(host) or info.get('accepting_new_jobs') is False
                    or not self._host_admission(host, policy, error)['accepting']):
                continue
            slots = self._offer_free(host, policy, error, owned=owned)
            report = info.get('resource_report') or {}
            limit = (report.get('resources') or {}).get('allowed_cpu_count')
            pool = (report.get('pbs') or {}).get('resource_pool')
            if pool is not None:
                limit = pool['cpu_count']
            profile = (manager.configured[host]['profile'] if manager and host in manager.configured
                       else self.distributed.get('local_worker') or {} if host == 'local' else {})

            def footprint(row):
                if pool is not None:
                    return owned_resource_need(row, profile, manager.settings, host)
                runtime = ((row['eligibility'] or {}).get('execution_profiles') or {}).get(host)
                if runtime is None:
                    return None
                from .rpe_q3_resources import runtime_cpu_footprint as measured_cpu_footprint
                evaluator=((row.get('eligibility') or {}).get('host_decisions') or {}).get(host, {}).get('evaluator')
                from .rpe_q3_resources import finite_support_serial
                if finite_support_serial(runtime, evaluator):
                    return measured_cpu_footprint(runtime, request=row['request'], evaluator=evaluator), 0
                return runtime_cpu_footprint(profile, runtime), 0

            try:
                running = [footprint(row) for row in self._resource_owners(host, owned_rows, report)]
                if None in running:
                    continue
                # A job that fits after a running task completes is useful
                # replacement work. Live claims still use the remaining RAM.
                memory_limit = pool['memory_bytes'] - GIB if pool is not None else None
                free_memory = memory_limit - sum(memory for _, memory in running) if pool is not None else None
                free_cpu = max(0, limit - sum(cpu for cpu, _ in running)) if limit else None
                compatible_jobs = 0
                fits_now = 0
                estimates = []
                q3_estimates = []
                unknown = 0
                host_jobs = {}
                for row in rows:
                    request = row['request']
                    if (not self._host_supports_stage(host, request) or not self._fits_host_walltime(host, request)
                            or not self._fits_host_preparation_forecast(host, row)
                            or not self.store.eligible(request, row['eligibility'], host,
                                                       info.get('host_fingerprints'), row['job_id'],
                                                       request_sha256=row['request_sha256'])):
                        continue
                    need = footprint(row)
                    if need is None:
                        unknown += 1
                        continue
                    cpu, memory = need
                    if (memory_limit is not None and memory > memory_limit) or (limit and cpu > limit):
                        continue
                    compatible_jobs += 1
                    fits = ((free_cpu is None or cpu <= free_cpu)
                            and (free_memory is None or memory <= free_memory)
                            and self._fits_host_preparation_forecast(host, row, live=True))
                    if fits:
                        fits_now += 1
                    stage = (request.get('preparation') or {}).get('stage', 'q3')
                    seconds = task_estimate(request, manager.settings, host) if pool is not None else None
                    host_jobs[row['job_id']] = (cpu, stage, cpu * seconds if seconds else None, fits, memory)
                    estimates.append(cpu)
                    if stage == 'q3':
                        q3_estimates.append(cpu)
                known_limit = type(limit) is int and limit > 0
                if not known_limit and report.get('mode') != 'FIXED':
                    continue
                # Maintain a replacement wave even with zero free slots. A
                # current completion is too late to begin a remote preflight.
                spare = max(0, limit - sum(cpu for cpu, _ in running)) if known_limit else slots * max(estimates, default=0)
                footprint_hint = min(estimates, default=max(1, profile.get('dp_workers') or 1))
                lanes = max(1, info.get('capacity') or slots)
                next_wave = lanes * footprint_hint
                if known_limit:
                    next_wave = min(limit, next_wave)
                target = max(spare, next_wave) * self.ready_queue_waves
                live_remaining[host] = [spare, free_memory]
                supply[host] = dict(available_cpu=spare, ready_cpu=0, ready_cpu_fitting_now=0,
                                    capacity_source='RESOURCE_OFFER' if known_limit else 'FIXED_SLOTS_BY_READY_FOOTPRINT',
                                    ready_cpu_by_stage={}, unestimated_jobs=unknown,
                                    compatible_ready_jobs=compatible_jobs, ready_jobs_fitting_free_resources=fits_now,
                                    ready_cpu_seconds_by_stage={}, unknown_duration_jobs=0,
                                    ready_cpu_seconds=0, target_cpu_seconds=(
                                        target * self.live_readiness_refill_seconds if pool is not None else None),
                                    q3_cpus_per_job=min(q3_estimates, default=footprint_hint),
                                    target_cpu=target, missing_cpu=target)
                for job, estimate in host_jobs.items():
                    eligible.setdefault(job, {})[host] = estimate
            except (KeyError, ValueError, TypeError):
                continue
        # Supply is a forecast, independent of actual assignment. Allocate
        # inflexible jobs first and count a flexible job only once.
        for options in sorted(eligible.values(), key=len):
            host = max(options, key=lambda h: (
                supply[h]['missing_cpu'] / max(1, supply[h]['target_cpu']),
                supply[h]['available_cpu'] > 0, -self._host_rank(h)))
            cpu, stage, cpu_seconds, fits, memory = options[host]
            row = supply[host]
            # A separate conservative live packing estimate prevents work that
            # only fits after existing owners exit from suppressing refill.
            remaining_cpu, remaining_memory = live_remaining[host]
            if fits and cpu <= remaining_cpu and (remaining_memory is None or memory <= remaining_memory):
                row['ready_cpu_fitting_now'] += cpu
                live_remaining[host] = [remaining_cpu-cpu,
                    None if remaining_memory is None else remaining_memory-memory]
            row['ready_cpu'] += cpu
            stages = row['ready_cpu_by_stage']
            stages[stage] = stages.get(stage, 0) + cpu
            row['missing_cpu'] = max(0, row['target_cpu'] - row['ready_cpu'])
            if cpu_seconds is None:
                row['unknown_duration_jobs'] += 1
            else:
                seconds_by_stage = row['ready_cpu_seconds_by_stage']
                seconds_by_stage[stage] = seconds_by_stage.get(stage, 0) + cpu_seconds
                row['ready_cpu_seconds'] += cpu_seconds
        return supply

    def preparation_needs_refill(self):
        """Keep producing while any accepting host lacks ready work."""
        with self.state.cv:
            supply = [row for host, row in getattr(self.state, 'ready_cpu_supply', {}).items()
                      if self._offer_fresh(host)]
            return not supply or any(
                not row['ready_cpu'] or row['missing_cpu'] or row['unestimated_jobs']
                or row.get('available_cpu',0) > row.get('ready_cpu_fitting_now',row['ready_cpu'])
                or (row.get('target_cpu_seconds') is not None and not row['unknown_duration_jobs']
                    and row['ready_cpu_seconds'] < row['target_cpu_seconds'])
                for row in supply
            )

    def has_queued_q3(self):
        """A reserved Q3 can be dispatched while the planner changes its view."""
        with self.state.cv:
            return queued_count(self.state, 'q3') > 0

    def _standby_capacity(self):
        if not self.state.allocation_auto:
            return self.capacity
        policy, error = self._host_admission_policy()
        hosts = self.hosts.copy()
        owned = self._owned_attempts() if hosts else []
        fresh = sum(self._offer_free(host, policy, error, owned=owned) for host in hosts)
        return max(self.capacity, self.state.active + fresh)

    def _independent_q3_supply_lanes(self, host):
        """Size metadata lookahead from the authorized pool, not today's queue.

        The worker's measured offer can shrink because only a few candidates
        have fresh proofs. Using that smaller offer as the next supply ceiling
        makes an idle node self-limiting. This is not an execution-slot offer.
        """
        if not self._independent_local_host(host) or not self._offer_fresh(host):
            return 0
        profile = self.distributed.get('local_worker') or {}
        policy = profile.get('slot_policy') or {}
        report = self.hosts.get(host, {}).get('resource_report') or {}
        resources = report.get('resources') or {}
        cpu = resources.get('allowed_cpu_count')
        if (policy.get('mode') != 'auto' or type(cpu) not in (int, float) or cpu < 1
                or resources.get('allocation_bounds_complete') is False):
            return 0
        declared = (policy.get('resource_limits') or {}).get('cpu_count')
        if type(declared) is int and declared > 0:
            cpu = min(cpu, declared)
        hint = (getattr(self.state, 'ready_cpu_supply', {}).get(host) or {}).get('q3_cpus_per_job')
        per_job = hint if type(hint) is int and hint > 0 else (profile.get('task_cpu_count') or profile.get('dp_workers') or 1)
        lanes = max(1, int(cpu // max(1, per_job)))
        slots = policy.get('max_slots')
        if type(slots) is int and slots > 0:
            lanes = min(lanes, slots)
        memory = resources.get('allowed_memory_bytes')
        peak = report.get('peak_job_memory_bytes', report.get('peak_job_rss_bytes'))
        # The offer's memory_slots can itself be limited by today's empty
        # queue. Use measured RSS against the authorized memory instead.
        if (not AuditPilot.unified_binding(profile) and type(memory) is int and memory > 0
                and type(peak) in (int, float) and peak > 0):
            lanes = min(lanes, max(1, int(memory // (1.5 * peak))))
        return lanes

    def _fixed_capacity_lookahead(self):
        """A fixed-concurrency run may still keep ready waves queued.

        Claims remain capped by ``self.capacity``; only QUEUED standby can
        exceed it. Without this, the shared window ``active + queued`` is
        bounded by ``capacity + 1`` and a busy fixed run has no next wave.
        """
        return (not self.state.allocation_auto and self.ready_queue_waves > 1
                and bool(self.distributed.get('work_conserving_search')))

    def _standby_headroom(self):
        if not self.distributed.get('work_conserving_search'):
            return super()._standby_headroom()
        fixed = self._fixed_capacity_lookahead()
        if not self.state.allocation_auto and not fixed:
            return super()._standby_headroom()
        policy, error = self._host_admission_policy()
        targets = {}
        manager = self.pbs_manager
        potential = {}
        if (self.ready_queue_waves > 1 and manager is not None
                and manager.settings.get('allocation_sizing', {}).get('per_task_resources')):
            # Size the preparation of requests against the authorized pool. A
            # small first qsub must not become the ceiling for the next qsub.
            from .rpe_pbs import usable_memory
            from .rpe_pbs_worker import runtime_cpu_footprint
            settings = manager.settings
            for host, worker in manager.configured.items():
                profile = worker['profile']
                slots = profile.get('slot_policy', {})
                cpu = min(settings['resources']['ncpus'], slots.get('resource_limits', {}).get(
                    'cpu_count', settings['resources']['ncpus']))
                runtimes = [profile] + [r['profile'] for r in profile.get('route_profiles', ())]
                per_job = max(runtime_cpu_footprint(profile, rt) for rt in runtimes)
                usable = usable_memory(profile, settings)
                memory = max(settings['allocation_sizing'].get('q3_startup_memory_bytes_per_task', 0),
                             (profile.get('pbs') or {}).get('task_memory_bytes') or 0)
                memory_lanes = usable // memory if memory else int(usable > 0)
                potential[host] = min(cpu // per_job, memory_lanes, slots.get('max_slots') or cpu)
        if self.ready_queue_waves > 1:
            for host in self.hosts:
                if lanes := self._independent_q3_supply_lanes(host):
                    potential[host] = max(potential.get(host, 0), lanes)
        for host in self.hosts.keys() | potential.keys():
            admission = self._host_admission(host, policy, error)
            offer = self.hosts.get(host, {})
            if not admission['accepting']:
                continue
            fresh = self._offer_fresh(host)
            if fresh and offer.get('accepting_new_jobs') is False:
                continue
            lanes = max(potential.get(host, 0), int(offer.get('capacity') or 0) if fresh else 0)
            if admission['max_slots'] is not None:
                lanes = min(lanes, admission['max_slots'])
            if lanes and self._host_supports_stage(host, {}):
                targets[host] = lanes * self.ready_queue_waves
        capacity = sum(targets.values())
        if self.ready_queue_waves > 1 and capacity:
            # A backlog usable only on one host can conceal a shortage on the
            # others. Look ahead by at most their missing waves as well.
            covered = queued_supply_counts(self.state,targets.keys())
            deficits = {host: max(0, count - covered[host]) for host, count in targets.items()}
            cpu_supply = getattr(self.state, 'ready_cpu_supply', {})
            for host in targets.keys() & cpu_supply.keys():
                offer = cpu_supply[host]
                # CPU deficits supplement the lane allowance when waiting jobs
                # use fewer cores than the current host profile can allocate.
                if self._offer_fresh(host) and not offer['unestimated_jobs']:
                    cpu_per_q3 = offer['q3_cpus_per_job']
                    deficits[host] = max(deficits[host],
                        (offer['missing_cpu'] + cpu_per_q3 - 1) // cpu_per_q3)
            capacity += sum(deficits.values())
        if fixed:
            # Lookahead proportional to the fixed concurrency, never to a
            # larger authorized pool the saved RUN cannot use.
            capacity = min(capacity, self.capacity * self.ready_queue_waves)
        return max(1, capacity)

    def _can_take_ready_candidates(self):
        if self.ready_queue_waves > 1 and (self.state.allocation_auto or self._fixed_capacity_lookahead()) \
                and self.distributed.get('work_conserving_search'):
            with self.state.cv:
                queued = queued_count(self.state,'q3')
                return not self._budget_reserved() and queued < self._standby_headroom()
        return super()._can_take_ready_candidates()

    def _live_readiness_window(self):
        maximum = self.live_readiness_max_workers or self.live_readiness_workers
        lane = getattr(self,'readiness_io_lane',None)
        if lane is not None:
            maximum = min(maximum, lane.window)
        if not self.state.allocation_auto:
            return maximum if self.controller_parallel else min(maximum, self.live_readiness_workers)
        if maximum <= self.live_readiness_workers:
            return maximum
        missing = 0
        for host, supply in getattr(self.state, 'ready_cpu_supply', {}).items():
            if not self._offer_fresh(host):
                continue
            per_job = max(1, supply.get('q3_cpus_per_job', 1))
            missing += (supply['missing_cpu'] + per_job - 1) // per_job
        if not missing and not getattr(self.state, 'ready_cpu_supply', {}):
            missing = self._standby_capacity()
        horizon = self.live_readiness_refill_seconds
        seconds = getattr(self.state, 'q3_readiness_seconds', horizon)
        from math import ceil
        return min(maximum, max(self.live_readiness_workers, ceil(missing * min(1., seconds / horizon))))

    def _standby_can_fill(self):
        return self._standby_probe_ready() and super()._standby_can_fill()

    def _host_readiness_limit(self, host):
        window = self._live_readiness_window()
        local = self.distributed.get('local_worker') or {}
        if self.readiness_connections is not None and host != local.get('host_id'):
            window = min(window, self.readiness_connections.channels_per_host)
        capacity = max(self.hosts.get(host, {}).get('capacity') or 0, self._independent_q3_supply_lanes(host))
        return min(window, self.ready_queue_waves * capacity) if capacity else window

    def _readiness_stragglers(self, host=None):
        """In-flight checks far beyond the normal latency of their own kind.

        One slow or hanging dry check (for example one that will reach the
        120 s probe timeout) must not hold the readiness lane from other
        candidates that fit the current resources. Only measured kinds can
        have stragglers; the callers exclude at most one window of them.
        """
        lane = getattr(self, 'readiness_io_lane', None)
        started = getattr(self, 'live_readiness_check_started', None)
        if lane is None or not started:
            return 0
        now = time.monotonic()
        count = 0
        for observed, begun, kind in list(started.values()):
            limit = lane.straggler_seconds(kind)
            if (host is None or observed == host) and limit is not None and now-begun >= limit:
                count += 1
        return count

    def _next_readiness_straggler_at(self):
        """Monotonic time at which the next in-flight check becomes a straggler."""
        lane = getattr(self, 'readiness_io_lane', None)
        started = getattr(self, 'live_readiness_check_started', None) or {}
        planning = getattr(self, 'live_readiness_planning_started', None) or {}
        now = time.monotonic()
        times = [begun+limit for _, begun, kind in list(started.values())
                 if lane is not None and (limit := lane.straggler_seconds(kind)) is not None
                 and begun+limit > now]
        times.extend(begun+self.READINESS_PLANNING_STRAGGLER_SECONDS for begun in list(planning.values())
                     if begun+self.READINESS_PLANNING_STRAGGLER_SECONDS > now)
        return min(times, default=None)

    READINESS_PLANNING_STRAGGLER_SECONDS = 60.

    def _stale_readiness_planning(self):
        """Pre-dispatch readiness work (input hashing) far beyond normal.

        Planning normally ends within seconds, when the per-host checks are
        dispatched. One stuck or abandoned planning entry must not hold a
        one-check window from every other request.
        """
        started = getattr(self, 'live_readiness_planning_started', None)
        if not started:
            return 0
        limit = time.monotonic()-self.READINESS_PLANNING_STRAGGLER_SECONDS
        return sum(1 for key, begun in list(started.items())
                   if begun <= limit and key in self.live_readiness_planning)

    def _blocking_readiness_planning(self):
        window = self._live_readiness_window()
        return len(self.live_readiness_planning)-min(self._stale_readiness_planning(), window)

    def _mark_readiness_planning(self, key):
        self.live_readiness_planning.add(key)
        started = getattr(self, 'live_readiness_planning_started', None)
        if started is not None:
            started[key] = time.monotonic()

    def _clear_readiness_planning(self, key):
        self.live_readiness_planning.discard(key)
        started = getattr(self, 'live_readiness_planning_started', None)
        if started is not None:
            started.pop(key, None)

    def _blocking_readiness_count(self, host):
        count = self.live_readiness_host_counts[host]
        return count-min(self._readiness_stragglers(host), self._host_readiness_limit(host))

    def _live_readiness_has_room(self, host=None):
        if not self.controller_parallel:
            return len(self.live_readiness_inflight) < self._live_readiness_window()
        if self._blocking_readiness_planning() >= self._live_readiness_window():
            return False
        hosts = [host] if host else [name for name, row in self.hosts.items()
                                    if row.get('accepting_new_jobs', True)]
        return not hosts or any(self._blocking_readiness_count(name) < self._host_readiness_limit(name)
                                for name in hosts)

    def _close_live_readiness(self):
        if self.live_readiness_pool:
            self.live_readiness_pool.shutdown(wait=False, cancel_futures=True)
        for pool in self.live_readiness_host_pools.values():
            pool.shutdown(wait=False, cancel_futures=True)
        if self.readiness_connections is not None:
            self.readiness_connections.close()
        cache = getattr(self,'readiness_metadata_cache',None)
        if cache is not None:
            try:cache.cleanup()
            except OSError:pass  # disposable scratch; never obstruct STOP

    def _dispatch_live_checks(self, key, participants, check, receive, finish):
        """Use separate bounded lanes and publish each host as it finishes."""
        delivery = threading.Lock()
        checking, deferred = {}, set()
        with self.state.cv:
            self._clear_readiness_planning(key)
            started = getattr(self, 'live_readiness_check_started', None)
            if started is None:
                started = self.live_readiness_check_started = {}
            kind = getattr(self, 'method', None)
            for item in participants if not self.state.closed else ():
                host = item[0]
                if self._blocking_readiness_count(host) >= self._host_readiness_limit(host):
                    deferred.add(host)
                    continue
                pool = self.live_readiness_host_pools.get(host)
                if pool is None:
                    pool = self.live_readiness_host_pools[host] = ThreadPoolExecutor(
                        max_workers=self.live_readiness_max_workers or self.live_readiness_workers,
                        thread_name_prefix='rpe-q3-readiness-'+host)
                self.live_readiness_host_counts[host] += 1
                future = pool.submit(check, item)
                checking[future] = host
                started[future] = (host, time.monotonic(), kind)

        def complete(future):
            # Serialize this request's callbacks, while unrelated polls and
            # results can proceed during its durable readiness receipt write.
            with delivery:
                host = checking.pop(future)
                try:
                    if not self.state.closed and not future.cancelled():
                        observed_host, result = future.result()
                        lane = getattr(self,'readiness_io_lane',None)
                        local = self.distributed.get('local_worker') or {}
                        if lane is not None and host == local.get('host_id'):
                            with self.state.cv:
                                change = lane.observe(result, inflight=self.live_readiness_host_counts[host],
                                    maximum=self.live_readiness_max_workers or self.live_readiness_workers,
                                    kind=kind)
                            if change:
                                self.log(event='Q3_READINESS_IO_WINDOW',host_id=host,old=change[0],
                                         new=change[1],seconds=result.get('readiness_seconds'),
                                         status=result.get('status'))
                        receive(observed_host, result)
                except (OSError, KeyError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                    self.log(event='Q3_HOST_READINESS_ERROR', job=key[0], host_id=host, reason=str(error))
                finally:
                    with self.state.cv:
                        started.pop(future, None)
                        self.live_readiness_host_counts[host] -= 1
                        self.state.probe_revision = getattr(self.state, 'probe_revision', 0) + 1
                        self.state.cv.notify_all()
                    if not checking:
                        finish(deferred)

        if not checking:
            finish(deferred)
        for future in tuple(checking):
            future.add_done_callback(complete)

    def _standby_priority_deadline(self, proposal, checking, now):
        """A brief opportunity for an earlier, much cheaper grid head's check.

        Never wait for an unavailable host or a missing scientific dependency.
        Only actual in-flight metadata checks are passed in by the caller.
        """
        if not getattr(self,'q3_time_priority',False):
            return None
        horizon=q3_horizon_lane(proposal)
        if horizon is None:return None
        cells=q3_count_cells(tuple(proposal['vector']))
        waits=getattr(self,'_standby_short_check_started',{})
        deadlines=[]
        for earlier in checking:
            old_horizon=q3_horizon_lane(earlier)
            if (old_horizon is None or old_horizon==horizon
                    or 3*q3_count_cells(tuple(earlier['vector']))>=cells):
                continue
            key=(earlier['configuration_id'],tuple(earlier['vector']))
            deadline=waits.setdefault(key,now)+2*LIVE_READINESS_RETRY_SECONDS
            if now<deadline:deadlines.append(deadline)
        self._standby_short_check_started=waits
        return min(deadlines,default=None)

    def _standby_check_limit(self):
        """Pending standby checks per refill pass.

        A slow host check or pre-dispatch input check is still popped as
        CHECK_PENDING. Leave room to examine later proposals in either case.
        """
        window = self._live_readiness_window()
        delayed = self._readiness_stragglers() + self._stale_readiness_planning()
        return window + min(delayed, window)

    def _fill_standby(self):
        if not (self.live_readiness_pool and (self.controller_parallel or
                self.ready_queue_waves > 1 and self.distributed.get('work_conserving_search'))):
            return super()._fill_standby()
        # A selector must be able to adopt its demand result while later
        # requests are still in dry-check. Leave pending proposals unreserved.
        waiting = []
        checking = []
        retry_at = None
        check_limit = getattr(self, '_standby_check_limit', None) or self._live_readiness_window
        with self.state.cv:
            revision = getattr(self.state, 'probe_revision', 0)
            standby = getattr(self, 'standby', None)
            before = self.state.metrics['submitted']
        while True:
            with self.state.cv:
                fillable = getattr(self, 'standby', None) is standby and self._standby_can_fill()
            if not fillable:
                break
            # The STOP and handoff checks read shared-filesystem markers.
            # Keep them outside the shared condition; a STOP that arrives
            # afterwards is seen on the next proposal.
            stopping = self._user_stop_requested()
            with self.state.cv:
                if getattr(self, 'standby', None) is not standby or not self._standby_can_fill():
                    break
                if self._budget_reserved() or stopping:
                    self.standby.clear()
                    waiting.clear()
                    break
                proposal = self.standby.popleft()
            if self._standby_has_task(proposal):
                getattr(self,'_standby_short_check_started',{}).pop(
                    (proposal.get('configuration_id'),tuple(proposal.get('vector',()))),None)
                continue
            now=time.monotonic()
            deadline=self._standby_priority_deadline(proposal,checking,now)
            if deadline is not None:
                waiting.append(proposal)
                retry_at=min(retry_at or deadline,deadline)
                if len(waiting)>=check_limit():break
                continue
            task = self._enqueue(proposal, defer_readiness=True)
            key=(proposal.get('configuration_id'),tuple(proposal.get('vector',())))
            if task is _CHECK_PENDING or task is _PROBE_HOST_PENDING:
                waiting.append(proposal)
                if task is _CHECK_PENDING:
                    checking.append(proposal)
                else:
                    getattr(self,'_standby_short_check_started',{}).pop(key,None)
                    deadline=now+LIVE_READINESS_RETRY_SECONDS
                    retry_at=min(retry_at or deadline,deadline)
                if len(waiting) >= check_limit():
                    break
            else:
                getattr(self,'_standby_short_check_started',{}).pop(key,None)
        with self.state.cv:
            if waiting and self.standby is standby:
                standby.extendleft(reversed(waiting))
                self._awaiting_probe_revision = revision
                # Revisit when a pending check turns into a straggler, so the
                # next candidates do not wait for its (possibly 120 s) result.
                next_straggler = getattr(self, '_next_readiness_straggler_at', None)
                straggler_at = next_straggler() if next_straggler else None
                if straggler_at is not None:
                    retry_at = min(retry_at or straggler_at, straggler_at)
                # Admission can return without publishing a dry-check result.
                self._standby_probe_retry_at = retry_at
            # Count only new durable reservations, as the base refill does.
            added = self.state.metrics['submitted'] - before
        if added:
            self._standby_refilled(added)

    def has_spare_slot(self, *, allow_queued_speculation=False):
        # Advisory result only: actual claim independently verifies ownership,
        # eligibility, current resource offers and budgets in its transaction.
        state=self.state
        with state.cv:
            if state.failure or state.closed:return False
            snapshot=copy(self)
            snapshot.hosts=self.hosts.copy()
            snapshot.host_admission_cache=dict(self.host_admission_cache)
            snapshot.state=copy(state)
            snapshot.state.cv=threading.Condition()
            snapshot.state.owner_clock=dict(state.owner_clock)
            queued=queued_count(state,'demand')
        attempts=snapshot._owned_attempts()
        owned=max(snapshot.state.active,len(attempts))
        if not snapshot.hosts:
            result=not owned
        else:
            policy,error=snapshot._host_admission_policy()
            offers={host:snapshot._offer_free(host,policy,error,owned=attempts) for host in snapshot.hosts}
            offers={host:count for host,count in offers.items() if count}
            free=sum(offers.values())
            if not snapshot.state.allocation_auto:free=min(free,snapshot.capacity-owned)
            if free<=0:result=False
            elif free>queued:result=True
            else:
                with state.cv:
                    source = (state.tasks.read_generation().q3.values() if isinstance(state.tasks, TaskIndex)
                              else tasks_with_status(state, 'QUEUED'))
                    tasks = tuple(copy(task) for task in source if task.demand and task.rule['kind'] != 'preparation')
                demand=snapshot._ready_queue(tasks=tasks,include_preparation=False)
                result=free>len(snapshot._match_ready_jobs(demand,offers,owned=attempts))
        with state.cv:
            return bool(result and not state.failure and not state.closed)

    @staticmethod
    def _bound_timing_profile(request, host, profile):
        from .rpe_host_profiles import digest, profile_core
        route = request['route']
        bound = digest(profile_core(profile)) if profile is not None else None
        return host, route.get('kind'), route.get('view_commit'), bound

    def search_profile_for_proposal(self, proposal):
        route = self.route(proposal['configuration_id'])
        if route is None:
            return None
        measured = {row['profile'] for row in self.search_observations()
                    if row['configuration_id'] == proposal['configuration_id']
                    and row['profile'][1:3] == (route.get('kind'), route.get('view_commit'))}
        if not measured:
            return None
        request = {'route': route}
        with self.state.cv:
            policy, error = self._host_admission_policy()
            compatible = [profile for profile in measured if (host := profile[0]) in self.hosts
                        and self._host_admission(host, policy, error)['accepting']
                        and self.hosts[host]['accepting_new_jobs']
                        and self._offer_fresh(host)
                        and self._host_supports_stage(host, request) and self._fits_host_walltime(host, request)]
            if not compatible:
                return None
            return min(compatible, key=lambda item: (not self._offer_free(item[0], policy, error),
                                                      self._host_rank(item[0]), item[0], item[3] or ''))

    def _q3_completion_observation(self, row, transfer, validation):
        if validation['status'] not in (O.PASS, O.FAIL):
            return
        from .rpe_q3_timing import q3_body_spans
        try:
            _, _, spans = q3_body_spans(transfer)
        except (OSError, ValueError, KeyError, TypeError):
            return  # missing timing does not affect acceptance of a validated result
        profiles = (row.get('eligibility') or {}).get('execution_profiles', {})
        host = row['host_id']
        profile = profiles.get(host)
        if not spans or (profile is None and not self.store.artificial(row['request'])):
            return
        return dict(
            id=row['job_id'], kind='SHOT_Q3', method=row['method'],
            configuration_id=row['request']['configuration_id'],
            profile=self._bound_timing_profile(row['request'], host, profile),
            status=validation['status'], finished_at=time.monotonic(), seconds=sum(spans))

    def _host_rank(self, host):
        groups = self.allocation_config['priority_groups']
        if host == 'local' and self.distributed.get('controller_queue_first'):
            return len(groups)
        return next((index for index, group in enumerate(groups) if host in group), 0)

    def _preferred_ready_jobs(self, host, queue, policy, error=None, *, rows=None):
        """Match existing READY jobs to immediately usable higher-priority slots.

        This is only a choice among free execution slots. It creates no job
        ownership, budget reservation or attempt ID. Augmenting paths preserve
        the original candidate order while avoiding a flexible job consuming
        the sole compatible slot of another independent job.
        """
        rank = self._host_rank(host)
        if rank == 0: return set()
        preferred = [h for h in self.hosts.copy() if self._host_rank(h) < rank]
        owned = self._owned_attempts() if preferred else []
        available = {h:self._offer_free(h, policy, error, owned=owned) for h in preferred}
        available = {h:min(count, len(queue)) for h,count in available.items() if count > 0}
        return self._match_ready_jobs(queue, available, owned=owned, rows=rows)

    def _match_ready_jobs(self, queue, available, *, owned=None, rows=None):
        """One request per usable host slot, preserving candidate order."""
        if not available:
            return set()
        owners = {h:[] for h in available}
        compatible = {};skipped = {h:False for h in available}
        policy, error = (self._host_admission_policy() if self.distributed.get('preparation_host_preference')
                         else (None, None))
        if owned is None and (self.distributed.get('preparation_host_preference')
                              or ('local' in available and self.distributed.get('local_calibration_pair'))):
            owned = self._owned_attempts()
        queue = list(queue)
        if rows is None:
            rows = self.store.rows_for(task.job.name for task in queue)
        def assign(job, seen):
            for preferred in compatible[job]:
                if preferred in seen: continue
                seen.add(preferred)
                if len(owners[preferred]) < available[preferred]:
                    owners[preferred].append(job)
                    return True
                for offset, other in enumerate(list(owners[preferred])):
                    if assign(other, seen):
                        owners[preferred][offset] = job
                        return True
            return False

        matched=set();capacity=sum(available.values())
        for task in queue:
            compatible[task.job.name] = []
            row = rows.get(task.job.name)
            if row is None or row['state'] != 'QUEUED':
                continue
            dependency_ready=None
            for h in available:
                if not self._host_supports_stage(h, row['request']) or not self._fits_host_walltime(h, row['request']):
                    skipped[h] = True
                    continue
                if not self.store.eligible(row['request'], row['eligibility'], h,
                        self.hosts[h].get('host_fingerprints'), row['job_id'], request_sha256=row['request_sha256']):
                    skipped[h] = True
                    continue
                if (not self._fits_host_task_class(h, row)
                        or self._wait_for_preparation_preference(h, row, policy, error, owned=owned)
                        or not self._local_calibration_pair_allows(h, row['request'], owned=owned)):
                    skipped[h] = True
                    continue
                if task.rule['kind']=='preparation':
                    if dependency_ready is None:dependency_ready=self._task_ready(task,row,verify=False)
                    if not dependency_ready:
                        skipped[h]=True
                        continue
                conditional = task.proposal.get('origin', {}).get('kind') == 'CHAIN_LOOKAHEAD_IF_PREVIOUS_PASSES'
                if not (conditional and skipped[h] and not task.demand):
                    compatible[task.job.name].append(h)

            if assign(task.job.name, set()): matched.add(task.job.name)
            if len(matched)==capacity:break
        return matched

    def _host_supports_stage(self, host, request):
        capabilities = (self.distributed.get('host_stage_capabilities') or {}).get(host)
        preparation=request.get('preparation') or {}
        stage = preparation.get('stage', 'q3')
        provider = preparation.get('provider')
        providers = (self.distributed.get('preparation_provider_hosts') or {}).get(provider)
        continuation = self.distributed.get('local_pf_continuation')
        if (continuation and provider and provider.startswith('PF_')
                and preparation.get('source', {}).get('commit') == continuation['source']
                and host not in continuation['references']):
            return False
        if provider in ('PF_COMPILE', 'PF_HOLDOUT_COMPILE') and self.distributed.get('pf_legacy_compile_hosts'):
            adapter = 'private/pf-transport/scripts/run_pf_preparation_stage.py'
            if adapter not in preparation.get('inputs', {}):
                providers = self.distributed['pf_legacy_compile_hosts']
        request_hosts = self.distributed.get('preparation_request_hosts') or {}
        placements = request_hosts.get(request.get('request_id'))
        predecessor = preparation.get('supersedes_preparation') or {}
        inherited_placements = (request_hosts.get(predecessor.get('job_id'))
                                if predecessor.get('inherit_host_placement') is True else None)
        return ((capabilities is None or stage in capabilities)
                and (providers is None or host in providers)
                and (placements is None or host in placements)
                and (inherited_placements is None or host in inherited_placements))

    def _independent_local_host(self, host):
        distributed = getattr(self, 'distributed', {})
        return host == 'local' and (bool(getattr(self, 'local_pbs_horizon', None))
            or (distributed.get('independent_local_search') is True
                and distributed.get('execution_hosts') == ['local']))

    def _independent_hchain_host(self, host):
        return self._independent_local_host(host) and getattr(self, 'hchain_preparation_priority', None) is not None

    def _upper_grid_backfill(self, host, queue, rows, owned_proposals=()):
        """Prefer the front and next stride in each balanced method/horizon before surplus work."""
        if not self._independent_local_host(host) or strict_q3_point_order(self):
            # The strict order already places every later point behind every
            # smaller one, across methods. A per-method front would pass over
            # a smaller point whose method has other work running.
            return set(), set()
        from .rpe_q3_timing import q3_grid_coordinate, q3_grid_coordinates
        from .rpe_scaled_shots import PROGRESSIVE_K_STRIDE

        waiting = {}
        for task in queue:
            aliases = q3_grid_coordinates(task.proposal)
            row = rows.get(task.job.name) if aliases else None
            if row is None or row['state'] != 'QUEUED' or row['method'] in self.pbs_held_methods:
                continue
            decision = row['eligibility']
            if decision is not None and host not in decision['eligible_host_ids']:
                continue
            if self._fits_host_walltime(host, row['request']):
                waiting[task.job.name] = q3_dispatch_lane(task.proposal, row['method']), aliases
        if not waiting:
            return set(), set()
        checking = getattr(self, 'live_readiness_grid_coordinates', {}).copy()
        points = defaultdict(list)
        for lane, aliases in waiting.values():
            points[lane].extend(aliases)
        for level, divisor, *lane in checking.values():
            points[lane[0] if lane else None].append((level, divisor))
        for proposal in owned_proposals:
            if (point := q3_grid_coordinate(proposal)) is not None:
                points[q3_dispatch_lane(proposal, proposal.get('method'))].append(point)
        # Anchor to the lowest outstanding allocation, including owned work
        # and initial checks, so repeated polls do not advance the band.
        fronts = {lane: min(values, key=lambda point: (point[0], -point[1])) for lane, values in points.items()}
        upper = {job for job, (lane, aliases) in waiting.items()
                 if all(level != fronts[lane][0] for level, _ in aliases)}
        # Rounded aliases can give the same exact allocation at both k+1
        # and k+2. Keep its single job eligible at the next allowed band.
        stride = 1 if self.distributed.get('finish_small_scaled_points') is True else PROGRESSIVE_K_STRIDE
        deferred = set()
        for job in upper:
            lane, aliases = waiting[job]
            front, divisor = fronts[lane]
            next_level = front + Fraction(stride, divisor)
            if all(level != next_level for level, _ in aliases):
                deferred.add(job)
        return upper, deferred

    def _cold_q3_predecessors(self, host, queue, rows, upper, deferred, poll):
        """Keep a larger unmeasured trial behind proven, smaller queue heads.

        Isolated offers also need a bounded recheck: a previous poll can
        offer the big class before a small class's fresh proof arrives.
        A blocked/unavailable light candidate must not deadlock the host.
        """
        report=poll.get('resource_report') or {}
        cold_classes=set(report.get('cold_q3_trial_classes',()))
        isolated=report.get('isolated_resource_class')
        if (host!='local' or not getattr(self,'q3_time_priority',False)
                or not (cold_classes or isolated)):
            return {}
        fingerprints = poll.get('host_fingerprints') or {}
        rejected = poll.get('readiness_errors') or {}
        ahead = defaultdict(list)
        blocked_by = {}
        now=time.monotonic()
        queue_ids={task.job.name for task in queue}
        waits={job:since for job,since in getattr(self.state,'isolated_q3_predecessor_wait',{}).items()
               if job in queue_ids}
        for task in sorted(queue, key=lambda task: task.job.name in upper):
            job = task.job.name
            row = rows.get(job)
            horizon = q3_horizon_lane(task.proposal)
            if (horizon is None or job in deferred or row is None or row['state'] != 'QUEUED'
                    or row['method'] in self.pbs_held_methods):
                continue
            eligibility = row['eligibility'] or {}
            if (not (eligibility.get('host_fingerprints') or {}).get(host)
                    or host not in eligibility.get('eligible_host_ids', ())
                    or job in rejected
                    or not self._host_supports_stage(host, row['request'])
                    or not self._fits_host_walltime(host, row['request'])):
                continue
            if job in fingerprints and not self.store.eligible(row['request'], eligibility, host, fingerprints,
                                                               job, request_sha256=row['request_sha256']):
                continue
            cells = q3_count_cells(tuple(task.proposal['vector']))
            earlier = ahead[row['method']]
            kind=self._task_resource_class(row,host)
            smaller={other for other,M,size in earlier if M!=horizon and size<cells}
            if kind in cold_classes:
                blocked_by[job]=smaller
            elif kind==isolated and smaller:
                since=waits.setdefault(job,now)
                if now-since<2*LIVE_READINESS_RETRY_SECONDS:
                    blocked_by[job]=smaller
            elif kind==isolated:
                waits.pop(job,None)
            earlier.append((job, horizon, cells))
        self.state.isolated_q3_predecessor_wait=waits
        return blocked_by

    @staticmethod
    def _host_has_executing_q3(host, owned):
        return any(row['host_id'] == host and not row['method'].startswith('PREPARATION:')
                   and row['state'] in ('ASSIGNED', 'STARTING', 'RUNNING') for row in owned)

    def _independent_q3_challenge(self, host, fingerprints, *, limit=1, inflight=None, tasks=None):
        """Preflight a bounded window of already queued Q3, even at saturation.

        The proof is metadata only. Actual assignment still needs the live
        fingerprint, the worker's resource offer and its atomic queue claim.
        """
        index = self.state.tasks
        queue = key = None
        if (tasks is None or isinstance(tasks, dict)) and self.state.cv.acquire(blocking=tasks is None):
            try:
                if isinstance(index, TaskIndex) and strict_q3_point_order(self) and getattr(self, 'pbs_manager', None) is None:
                    current = index.read_generation().q3
                    if tasks is None or tasks is current:
                        tasks = current
                        key = (index.queued_q3_revision, self.state.clock,
                               getattr(self.state, 'hchain_kappa_priorities', None),
                               getattr(self, 'hchain_preparation_priority', None) is not None)
                        if index.probe_order is not None and index.probe_order[0] == key:
                            queue = index.probe_order[1]
                if tasks is None:
                    tasks = tasks_with_status(self.state, 'QUEUED')
            finally:
                self.state.cv.release()
        if queue is None:
            source = tasks.values() if isinstance(tasks, dict) else tasks
            q3 = tuple(task for task in source if task.rule['kind'] in Q3_EXECUTION_ROUTE_KINDS)
            queue = self._ready_queue(tasks=q3, include_preparation=False, probe_only=True)
            if key is not None and self.state.cv.acquire(blocking=False):
                try:
                    if index.queued_q3_revision == key[0]:
                        index.probe_order = key, queue
                finally:
                    self.state.cv.release()
        # Do not read thousands of unrelated preparation rows, or the
        # entire Q3 queue, just to refresh the next metadata window.
        requests = []
        def needs_probe(row):
            return (row is not None and row['state'] == 'QUEUED' and row['method'] not in self.pbs_held_methods
                    and (inflight or {}).get(row['job_id']) != row['request_sha256']
                    and host in (row['eligibility'] or {}).get('eligible_host_ids', ())
                    and not _observed_eligible(self.store, row, host, fingerprints))

        # Cache only metadata already visited. A durable write invalidates
        # its job even if local task membership has not caught up yet.
        compact = {}
        empty_key = None
        if key is not None and queue and hasattr(self.store, 'queue_invalidations'):
            revision, known = getattr(self, '_probe_rows', (None, {}))
            try:
                revision, changed = self.store.queue_invalidations(revision)
            except (OSError, sqlite3.Error):
                revision, changed = None, None
            # Only remember a fully covered negative answer. In particular
            # a failed assignment or walltime check can change without a
            # ledger write. Never use this for eligibility or a claim.
            if revision is not None and limit > 0:
                empty_key = (host, key, frozenset(self.pbs_held_methods),
                             getattr(self, '_priority_revision', 0))
                memo = getattr(self, '_empty_q3_probe', None)
                if (memo and memo[0] == empty_key and time.monotonic() < memo[1]
                        and changed is not None and not changed.intersection(tasks)
                        and memo[4] is known and len(known) == len(tasks)
                        # New reports must pass the canonical hash check.
                        # Dict equality conflates 1, 1.0 and True. Also
                        # bind this answer to its own ledger projection if
                        # two prefetch requests publish concurrently.
                        and all(fingerprints.get(job) is memo[2].get(job)
                                and (inflight or {}).get(job) == memo[3].get(job) for job in tasks)):
                    self._probe_rows = revision, known
                    return []
            if changed is not None:
                compact = {job: row for job, row in known.items() if job in tasks and job not in changed}
        else:
            revision = None
        for offset in range(0, len(queue), 32):
            group = queue[offset:offset+32]
            missing = [t.job.name for t in group if t.job.name not in compact]
            if missing:
                compact.update(self.store.q3_readiness_rows(missing))
            waiting = [task.job.name for task in group if needs_probe(compact.get(task.job.name))]
            if waiting:
                empty_key = None
            while waiting and len(requests) < limit:
                size = limit - len(requests)
                selected, waiting = waiting[:size], waiting[size:]
                rows = self.store.rows_for(selected)
                for job in selected:
                    row = rows.get(job)
                    if (not needs_probe(row) or not self._host_supports_stage(host, row['request'])
                            or not self._fits_host_walltime(host, row['request'])):
                        continue
                    try:
                        challenge = self._assignment(row, host_id=host)
                    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
                        continue
                    challenge.pop('attempt_id', None)
                    requests.append(challenge)
            if len(requests) >= limit:
                break
        if revision is not None:
            self._probe_rows = revision, compact
            if empty_key and len(compact) == len(tasks):
                # RPC documents are decoded afresh, and the native cache
                # replaces whole proofs under its lock. Retain only these
                # immutable values for queued jobs, not a copy of each proof.
                self._empty_q3_probe = (
                    empty_key, time.monotonic()+PREPARATION_EMPTY_SCAN_MIN_SECONDS,
                    {job: fingerprints[job] for job in tasks if job in fingerprints},
                    {job: inflight[job] for job in tasks if inflight and job in inflight}, compact)
            else:
                self._empty_q3_probe = None
        return requests

    def _hchain_q3_headroom(self, host, queue, rows, owners, pool, profile, settings):
        """Let one ready Q3 accumulate its existing reservation on a PBS node."""
        from .rpe_pbs import GIB, resource_need

        if any(row['host_id'] == host and not row['method'].startswith('PREPARATION:')
               and self._uses_pbs_task_resources(row) for row in owners):
            return None
        preference=settings.get('q3_measurement_preference',{}).get(host,[])
        if preference:
            from .rpe_pbs import measured_q3_memory
            from .rpe_q3_worker import select_host_profile
            ranks={method:i for i,method in enumerate(preference)}
            def measurement_rank(task):
                row=rows.get(task.job.name) or {}
                rank=ranks.get(row.get('method'),len(ranks))
                if rank<len(ranks) and row.get('request'):
                    try:
                        runtime=select_host_profile(profile,{'request':row['request']})
                        if measured_q3_memory(row['request'],runtime,host,settings.get('q3_learned_memory')) is not None:
                            return len(ranks)
                    except (KeyError,ValueError):pass
                return rank
            queue=sorted(queue,key=measurement_rank)
        for task in queue:
            if not task.demand or task.status != 'QUEUED' or task.rule['kind'] not in Q3_EXECUTION_ROUTE_KINDS:
                continue
            row = rows.get(task.job.name)
            if row is None or row['state'] != 'QUEUED':
                continue
            decision = row['eligibility'] or {}
            if (host not in decision.get('eligible_host_ids', ()) or
                    not self._fits_host_walltime(host, row['request']) or
                    not self._fits_host_task_class(host, row)):
                continue
            try:
                cpu, memory = resource_need(row['request'], profile, settings, host)
            except (KeyError, ValueError):
                continue
            if cpu <= pool['cpu_count'] and memory <= pool['memory_bytes'] - GIB:
                return task, cpu, memory
        return None

    def _fits_host_walltime(self, host, request):
        from .rpe_pbs import fits_local_pbs_request, fits_request
        horizon = getattr(self, 'local_pbs_horizon', None)
        if horizon and host == 'local':
            return fits_local_pbs_request(request, horizon)
        return fits_request(request, self.hosts.get(host, {}).get('resource_report'),
                            self.distributed.get('pbs') or {}, host)

    def _task_resource_class(self, row, host):
        from .rpe_q3_resources import measured_resource_class, resource_class, preparation_workload
        eligibility = row['eligibility'] or {}
        decision = eligibility.get('host_decisions', {}).get(host, {})
        runtime = eligibility.get('execution_profiles', {}).get(host)
        if runtime is not None:
            version = (self.hosts.get(host, {}).get('resource_report') or {}).get('preparation_class_version')
            workload = None
            if version == 3:
                if row.get('attempt_id') and row.get('state') not in ('QUEUED','CANCELLED'):
                    workload = (row.get('detail') or {}).get('preparation_workload')
                else:
                    workload = preparation_workload(row['request'], artifact_cache=getattr(self,'artifact_cache',None))
            return measured_resource_class(row['request'], decision.get('evaluator'), runtime,
                preparation_detail=version in (2, 3), workload=workload)
        return resource_class(row['request'], decision.get('evaluator'))

    @staticmethod
    def _declared_task_cpu(request, runtime, evaluator):
        preparation = request.get('preparation')
        if ((preparation or {}).get('provider') == 'HCHAIN_SCOPED' or not preparation and runtime):
            from .rpe_q3_resources import runtime_cpu_footprint
            return runtime_cpu_footprint(runtime, request=request, evaluator=evaluator)
        return runtime.get('task_cpu_count') or runtime.get('dp_workers')

    def _phased_live_launch(self, row, report):
        return (report.get(AuditPilot.PHASED_Q3) is True and not row['request'].get('preparation')
                and self._may_interrupt_for_live_memory(row))

    def _fits_host_task_class(self, host, row):
        observed = self.hosts.get(host, {})
        report = observed.get('resource_report') or {}
        classes = report.get('admitted_task_classes')
        if (classes is not None and not observed.get('live_reselection')
                and self._task_resource_class(row, host) not in classes):
            return False
        return self._fits_host_preparation_forecast(host, row, live=True)

    def _fits_host_preparation_forecast(self, host, row, *, live=False):
        from .rpe_q3_resources import fixed_pf_compile_memory_floor
        report = self.hosts.get(host, {}).get('resource_report') or {}
        forecast = self._preparation_forecast(host, row)
        floor = fixed_pf_compile_memory_floor(row['request'])
        if floor is not None:
            forecast = dict(forecast or {}, memory_bytes=max(floor, (forecast or {}).get('memory_bytes', 0)))
        if not forecast:return True
        profile = self.distributed.get('local_worker') or {}
        if host == 'local' and AuditPilot.unified_binding(profile) and floor is None:
            if live:
                return self._fits_preparation_storage(report, forecast)
            limit = (report.get('storage') or {}).get('limit_bytes')
            return type(limit) is not int or forecast.get('storage_bytes', 0) <= limit
        if (host == 'local' and row['method'] == AuditPilot.AUDIT
                and profile.get(AuditPilot.LIVE_HEADROOM) is True and AuditPilot.pbs_binding(profile)
                and (row['request'].get('preparation') or {}).get('provider') == 'HCHAIN_SCOPED'
                and not row.get('detail', {}).get(AuditPilot.NORMAL_RETRY)):
            # The revocable admission uses the worker's observed headroom.
            # Storage and the ordinary claim's resource check still apply.
            if live:
                return self._fits_preparation_storage(report, forecast)
            limit = (report.get('storage') or {}).get('limit_bytes')
            return type(limit) is not int or forecast.get('storage_bytes', 0) <= limit
        resources = report.get('resources') or {}
        pool = (report.get('pbs') or {}).get('resource_pool') or {}
        if floor is not None and live and not pool and not any(type(resources.get(key)) is int
                for key in ('remaining_group_memory_bytes', 'machine_mem_available_bytes')):
            return False
        memory = pool.get('memory_bytes', resources.get('allowed_memory_bytes'))
        if type(memory) is int and forecast.get('memory_bytes', 0) > memory:
            return False
        # On non-PBS hosts the worker's current memory pressure is the live
        # check; the PBS pool is accounted atomically at claim below.
        if live and not pool:
            for key in ('remaining_group_memory_bytes', 'machine_mem_available_bytes'):
                available = resources.get(key)
                if type(available) is int and forecast.get('memory_bytes', 0) > available:
                    return False
        if not live:
            storage = report.get('storage') or {}
            limit = storage.get('limit_bytes')
            return type(limit) is not int or forecast.get('storage_bytes', 0) <= limit
        return self._fits_preparation_storage(report, forecast)

    def _runtime_preparation_observation(self, item):
        if os.environ.get('RPE_PBS_INDEPENDENT_PREPARATION')=='1' and item.get('host')=='local':
            from .rpe_q3_resources import (current_node_type, physical_resource_host,
                                           provisional_peak_view, same_resource_node_type)
            if item.get('physical_host') and item['physical_host']==physical_resource_host():
                return item
            if item.get('physical_host') and same_resource_node_type(item.get('resource_node_type'), current_node_type()):
                # Another node of the same hardware type: an upper bound
                # with the inherited-measurement margin, not a local peak.
                return provisional_peak_view(item)
            # Retain the original sample in the checkpoint for exact
            # per-attempt recovery, but not its foreign/local-unknown RSS.
            return {k:v for k,v in item.items() if k not in ('peak_rss_bytes','peak_pss_bytes','peak_pss_charge_bytes','pss_samples')}
        return item

    def _schedule_preparation_observations(self, host, report):
        """Independent local polls never wait for advisory telemetry fsync.

        Keep one writer and at most one pending report. Completed worker
        samples are replayed until the existing durable ACK; intermediate
        running maxima are advisory. Drain the latest report on shutdown.
        """
        samples=(report or {}).get('preparation_observations') or ()
        if not samples:
            return
        if not self._independent_local_host(host):
            self._learn_preparation_resources(host,report)
            return
        s=self.state
        lock=getattr(self,'preparation_observation_schedule_lock',None) or _OBSERVATION_SCHEDULE_LOCK
        with lock:
            if s.closed or s.failure:
                return
            s.preparation_observation_pending=(host, samples)
            if getattr(s,'preparation_observation_writer_active',False):
                return
            pool=getattr(s,'preparation_observation_pool',None)
            if pool is None:
                pool=s.preparation_observation_pool=ThreadPoolExecutor(
                    max_workers=1,thread_name_prefix='pbs-prep-observation')
            s.preparation_observation_writer_active=True
            def persist():
                while True:
                    with lock:
                        pending=s.preparation_observation_pending
                        if pending is None:
                            s.preparation_observation_writer_active=False
                            return
                        s.preparation_observation_pending=None
                    observed_host, observed_samples=pending
                    try:
                        self._learn_preparation_resources(observed_host,
                            {'preparation_observations':observed_samples})
                    except Exception as error:
                        # Advisory resource telemetry cannot stop the search.
                        # The worker replays any sample without a durable ACK.
                        self.log(event='PREPARATION_RESOURCE_OBSERVATION_FAILED',
                                 host_id=observed_host,reason=str(error))
            try:
                s.preparation_observation_future=pool.submit(persist)
            except RuntimeError:
                # Shutdown won the race with this advisory sample. The worker
                # replays it until a durable ACK, as after any other failure.
                s.preparation_observation_writer_active=False

    def _finish_preparation_publication(self):
        with self.native_readiness_lock:
            self.preparation_publication_closed = True
            self.preparation_publication_host = None
            self.preparation_publication_errors.clear()
        self.preparation_publication_lane.shutdown(wait=True, cancel_futures=True)

    def _finish_preparation_observations(self):
        pool=getattr(self.state,'preparation_observation_pool',None)
        if pool is not None:
            pool.shutdown(wait=True)

    def _learn_preparation_resources(self, host, report):
        from .rpe_q3_resources import preparation_workload, save_observation_delta
        samples = (report or {}).get('preparation_observations') or ()
        if not samples:return
        # Completed telemetry is intentionally replayable. Avoid reopening the
        # large scientific request for a sample whose accepted envelope is unchanged.
        with self.preparation_observation_lock:
            def changed(sample):
                if not isinstance(sample, dict) or 'job_id' not in sample:
                    return False
                old = self.preparation_observations.get(sample.get('attempt_id'), {})
                if (old.get('host') != host or old.get('job_id') != sample['job_id']
                        or old.get('request_sha256') != sample.get('request_sha256')):
                    return True
                for key in ('peak_rss_bytes', 'cpu_count', 'unique_event_bytes', 'stored_path_units', 'peak_pss_bytes', 'peak_pss_charge_bytes', 'pss_samples'):
                    value = sample.get(key)
                    if type(value) is int and value > old.get(key, 0):
                        return True
                return sample.get('completed') is True and (
                    old.get('completed') is not True or old.get('elapsed_seconds') != sample.get('elapsed_seconds')
                    or (sample.get('physical_host') is not None and old.get('physical_host')!=sample.get('physical_host')))
            samples = [sample for sample in samples if changed(sample)]
        if not samples:
            return
        rows = self.store.rows_for(s['job_id'] for s in samples)
        with self.preparation_observation_lock:
            changed = {}
            updated = self.preparation_observations.copy()
            for sample in samples:
                if not isinstance(sample, dict):continue
                row = rows.get(sample.get('job_id'))
                if (not row or row['host_id'] != host or row['attempt_id'] != sample.get('attempt_id')
                        or row['request_sha256'] != sample.get('request_sha256')):continue
                workload = preparation_workload(row['request'], artifact_cache=getattr(self,'artifact_cache',None))
                # A completed PF signal may have no modelled workload. Its
                # exact owned telemetry still needs a durable ACK; without
                # this record the worker replays every old observation on
                # every poll. An empty shape cannot feed a real forecast.
                if workload is None and sample.get('completed') is not True:continue
                identity = row['attempt_id']
                old = updated.get(identity, {})
                record = dict(old, job_id=row['job_id'], attempt_id=identity, host=host, workload=workload or {},
                              request_sha256=row['request_sha256'])
                runtime = ((row.get('eligibility') or {}).get('execution_profiles') or {}).get(host)
                if runtime:
                    from .rpe_preparation_worker import digest as profile_digest
                    record['runtime_profile_sha256'] = profile_digest(runtime)
                for key in ('peak_rss_bytes', 'cpu_count', 'unique_event_bytes', 'stored_path_units', 'peak_pss_bytes', 'peak_pss_charge_bytes', 'pss_samples'):
                    value = sample.get(key)
                    if type(value) is int and value > 0:record[key] = max(old.get(key, 0), value)
                # A successful completion report is useful for operational
                # runtime only; it never adopts a result or changes ownership.
                if sample.get('completed') is True:
                    record['completed'] = True
                    physical=sample.get('physical_host')
                    if isinstance(physical,str) and physical and not old.get('physical_host_conflict'):
                        if old.get('physical_host') not in (None,physical):
                            record.pop('physical_host',None)
                            record.pop('resource_node_type',None)
                            record['physical_host_conflict']=True
                        else:
                            record['physical_host']=physical
                            if isinstance(sample.get('resource_node_type'),dict):
                                record['resource_node_type']=sample['resource_node_type']
                    duration = sample.get('elapsed_seconds')
                    if type(duration) in (int, float) and duration > 0 and duration < float('inf'):
                        record['elapsed_seconds'] = duration
                if record != old:
                    updated[identity] = record
                    changed[identity] = record
            if changed:
                observations = [self._runtime_preparation_observation(item) for item in updated.values()]
                save_observation_delta(self.preparation_observations_path,updated,changed)
                self.preparation_observations = updated
                previous=self.distributed.get('preparation_resource_observations')
                index=getattr(self,'_preparation_forecast_index',None)
                if index is not None and index[0] is previous:
                    self._preparation_forecast_index=(observations,index[1].with_updates(self._runtime_preparation_observation(item) for item in changed.values()))
                self.distributed['preparation_resource_observations'] = observations
                if self.distributed.get('pbs'):
                    self.distributed['pbs']['preparation_resource_observations'] = observations
                if self.pbs_manager:
                    self.pbs_manager.settings['preparation_resource_observations'] = observations

    def _preparation_observation_ack(self, host, report):
        from .rpe_q3_coordinator import digest
        # Acknowledgments only suppress replay of already persisted telemetry.
        # They do not acknowledge scientific completion or release ownership.
        records = self.preparation_observations
        ack = {};unmatched=[]
        for sample in (report or {}).get('preparation_observations') or ():
            if not isinstance(sample,dict) or sample.get('completed') is not True:
                continue
            attempt = sample.get('attempt_id')
            record = records.get(attempt,{})
            if (record.get('host') != host or record.get('job_id') != sample.get('job_id')
                    or record.get('request_sha256') != sample.get('request_sha256')
                    or record.get('completed') is not True
                    or record.get('elapsed_seconds') != sample.get('elapsed_seconds')
                    or (sample.get('physical_host') and not record.get('physical_host_conflict')
                        and sample['physical_host']!=record.get('physical_host'))):
                if not record and isinstance(sample.get('job_id'),str) and isinstance(attempt,str):unmatched.append(sample)
                continue
            if any(type(sample.get(k)) is int and sample[k] > record.get(k,0) for k in
                   ('peak_rss_bytes','cpu_count','unique_event_bytes','stored_path_units','peak_pss_bytes','peak_pss_charge_bytes','pss_samples')):
                continue
            ack[attempt] = digest(sample)
        # A previous run's terminal telemetry has no current owner. Dispose
        # of that advisory replay only; no result/attempt/ownership changes.
        if unmatched:
            rows=self.store.rows_for(s['job_id'] for s in unmatched)
            for sample in unmatched:
                row=rows.get(sample['job_id'])
                if row is None or (row['host_id']==host and row['attempt_id']!=sample['attempt_id']):
                    ack[sample['attempt_id']]=digest(sample)
        return ack

    def _preparation_forecast(self, host, row, *, include_hchain=False, time_only=False):
        from .rpe_q3_resources import PreparationForecastIndex
        observations = self.distributed.get('preparation_resource_observations')
        if not observations or not row['request'].get('preparation'):return {}
        # Observation lists are replaced on publication, never updated in place.
        # Store source and index as one pair to avoid mismatching revisions.
        cached = getattr(self, '_preparation_forecast_index', None)
        if cached is None or cached[0] is not observations:
            cached = (observations, PreparationForecastIndex(observations))
            self._preparation_forecast_index = cached
        runtime = ((row.get('eligibility') or {}).get('execution_profiles') or {}).get(host) or {}
        prefer_pss=(self.hosts.get(host,{}).get('resource_report') or {}).get('memory_accounting')=='PSS_WHEN_COMPLETE_ELSE_RSS'
        if include_hchain and row['request']['preparation'].get('provider')=='HCHAIN_SCOPED':
            from .rpe_q3_resources import preparation_workload
            workload = preparation_workload(row['request'], artifact_cache=getattr(self,'artifact_cache',None))
            if time_only:
                seconds = cached[1].price_seconds(workload, runtime.get('task_cpu_count'), host)
                return {'seconds': math.ceil(seconds)} if seconds else {}
            return cached[1].forecast_workload(workload, cpu_count=runtime.get('task_cpu_count'),
                                               host=host, prefer_pss=prefer_pss)
        return cached[1].forecast(row['request'], cpu_count=runtime.get('task_cpu_count'), host=host,
                                  prefer_pss=prefer_pss)

    @staticmethod
    def _preparation_storage_reservation(owned, old, forecast, excluded):
        # Only paths explicitly excluded from this physical storage report
        # have released their forecast reservation.
        if (owned['job_id'], owned['attempt_id']) in excluded:
            return 0
        return max(old['detail'].get('storage_reservation_bytes', 0),
                   forecast.get('storage_bytes', 0))

    @staticmethod
    def _fits_preparation_storage(report, forecast, reserved=0):
        storage = report.get('storage') or {}
        needed = forecast.get('storage_bytes', 0)
        if not storage:
            return True
        if storage.get('accepting_new_jobs') is False:
            return False
        used, limit = storage.get('used_bytes'), storage.get('limit_bytes')
        free, minimum = storage.get('filesystem_free_bytes'), storage.get('filesystem_min_free_bytes')
        # An absent forecast is unknown, not a zero-byte guarantee. A
        # declared zero-byte footprint may fit exactly at the reservation
        # boundary, but unmeasured work may not consume nonexistent space.
        known_zero = 'storage_bytes' in forecast and type(needed) is int and needed == 0
        if storage.get('filesystem_only') is True:
            return (type(free) is int and type(minimum) is int
                    and (free-reserved > minimum or known_zero and free-reserved == minimum)
                    and free-reserved-needed >= minimum)
        return (type(used) is int and type(limit) is int
                and (used + reserved < limit or known_zero and used + reserved == limit)
                and used + reserved + needed <= limit
                and (type(free) is not int or type(minimum) is not int or free-reserved-needed >= minimum))

    def _prioritize_probe_classes(self, host, rows, limit, slots):
        observed = self.hosts.get(host, {})
        classes = (observed.get('resource_report') or {}).get('admitted_task_classes')
        if not classes:return rows[:limit]
        fitting, other = [], []
        for row in rows:
            preferred = not observed.get('live_reselection') or self._task_resource_class(row, host) in classes
            (fitting if preferred and self._fits_host_task_class(host, row) else other).append(row)
        preferred = min(limit, max(1, slots), len(fitting))
        # A cold class needs its own current proof rather than a round trip
        # through the entire heterogeneous queue. Other requests still get
        # their share of the metadata window, including zero-fit classes.
        return (fitting[:preferred] + other + fitting[preferred:])[:limit]

    def _capacity_wait_totals(self,now):
        totals=dict(self.state.allocation_wait_totals)
        for job,starts in self.state.allocation_waits.items():
            if starts:totals[job]=totals.get(job,0)+sum(now-start for start in starts)
        return totals

    def _observation_rows(self):
        # One coherent view for queue reasons, standby supply and feedback.
        # Never use this advisory cache to authorize a reservation.
        if hasattr(self, '_observation_data'):
            return self._observation_data
        tasks = tasks_with_status(self.state, 'QUEUED')
        names = {task.job.name for task in tasks}
        if hasattr(self, '_observed_active'):
            rows = {job: self._observed_active[job] for job in names if job in self._observed_active}
        else:
            rows = self.store.rows_for(names)
        present = set()
        readiness = {t.job.name: self._task_ready(t, rows[t.job.name], verify=False, present=present)
                     for t in tasks if t.rule['kind'] == 'preparation' and t.job.name in rows}
        if hasattr(self, 'observed_generation'):
            self._observation_data = rows, readiness
        return rows, readiness

    def _capacity_feedback_batch(self):
        now=time.monotonic()
        histories=self.store.capacity_history_batch(self.hosts,self.state.allocation_epoch,self._capacity_wait_totals(now))
        rows, ready_preparations = self._observation_rows()
        # The queue observer calls this on a snapshot whose condition is
        # private while counters, task events and the store are shared, so
        # STOP is only observed here; the controller applies it under its lock.
        return {host:self._capacity_feedback(host,history=histories[host],now=now,
                    queue_rows=rows,ready_preparations=ready_preparations,advisory_only=True)
                for host in self.hosts}

    def _preparation_q3_headroom(self, host, live_order, pending_order, owned, now):
        """Bounded headroom for a Q3 with a previous exact host proof.

        Give its current proof a brief chance before a whole wave of long
        compile jobs fills RAM. No proof means no claim; an unavailable Q3
        cannot hold back preparations indefinitely.
        """
        if not self._independent_hchain_host(host):
            return None
        waits=getattr(self.state,'preparation_q3_headroom_waits',None)
        if waits is None:waits=self.state.preparation_q3_headroom_waits={}
        if self._host_has_executing_q3(host,owned):
            waits.pop(host,None);return None
        live=next((k for k in live_order if k.startswith('q3:')),None)
        if live is not None:
            # Keep the existing fresh-proof headroom irrespective of grace.
            return live
        pending=next((k for k in pending_order if k.startswith('q3:')),None)
        has_preparation=any(k.startswith('preparation:compile:') for k in (*live_order,*pending_order))
        if pending is None or not has_preparation:
            waits.pop(host,None);return None
        # Do not renew this window when the pending queue head rotates.
        since=waits.setdefault(host,now)
        return pending if 0<=now-since<2*LIVE_READINESS_RETRY_SECONDS else None

    def _screen_dispatch_allowed(self, row, report=None):
        # Only explicitly restored parallel owners can use this shared stage.
        # A cost job additionally requires a worker that charged its peak.
        if row['job_id'] not in self.parallel_terminal_jobs:
            return False
        if report is None:
            return True
        if row['job_id'] in getattr(self, 'parallel_cost_bytes', {}):
            live = report.get('pbs_live_headroom') or {}
            if row['job_id'] not in live.get('cost_screen_jobs', ()):
                return False
        feedback = report.get('feedback') or {}
        return (feedback.get('controller_invocation') == self.invocation
                and feedback.get('screen_revision') == self.state.tasks.queued_revision)

    def _capacity_feedback(self, host, *, history=None, now=None, queue_rows=None, ready_preparations=None,
                           advisory_only=False, ordered_queue=None):
        now=time.monotonic() if now is None else now
        from . import rpe_keeper_handoff as keeper
        prep_limit = keeper.preparation_limit(getattr(self, '_controller_rollover_part', None))
        if history is None:history=self.store.capacity_history(host,self.state.allocation_epoch,self._capacity_wait_totals(now))
        usable, adopted, selected = history
        local = self.distributed.get('local_worker') or {}
        report = self.hosts.get(host, {}).get('resource_report') or {}
        # Older auto workers report their class admissions without the
        # explicit capability field. Keep these profiles interoperable.
        reported_classes = report.get('mode') == 'AUTO' and (
            'admitted_task_classes' in report or 'isolated_resource_class' in report)
        class_admission = bool(report.get('separate_task_resources') or reported_classes or
                               (host == local.get('host_id') and
                                (local.get('slot_policy') or {}).get('separate_task_resources')))
        classify = class_admission or self.distributed.get('live_readiness_max_workers') is not None
        ready = 0
        capacity_ready = 0
        wait_counts = Counter()
        ready_classes = set()
        audit_prefetch = host == 'local' and AuditPilot.audit_prefetch_enabled(local)
        measured_audits = set(report.get('local_measured_audit_classes', ())) if audit_prefetch else set()
        revocable_audits, ordinary_audits, revocable_ready = [], [], []
        declared_classes = {}
        q3_trial_cpus = {}
        q3_trial_policy = (local.get('slot_policy') or {}) if host == local.get('host_id') else {}
        q3_trial_memory = q3_trial_policy.get('q3_trial_memory_bytes')
        q3_trial_enabled = (type(q3_trial_memory) is int and q3_trial_memory > 0
                            or q3_trial_policy.get('adjacent_q3_trial_memory') is True)
        unified = host == 'local' and AuditPilot.unified_binding(local) is not None
        growth_backfill = (unified or q3_trial_policy.get('dynamic_cold_q3_backfill',
            report.get('memory_accounting') == 'PSS_WHEN_COMPLETE_ELSE_RSS') is True
            or q3_trial_policy.get('dynamic_cold_compile_backfill') is True)
        timings = getattr(self, 'q3_priority_timings', None)
        estimate_q3 = (timings.snapshot_estimator()
                       if growth_backfill and host == local.get('host_id') and timings is not None else None)
        class_seconds = {}
        unknown_seconds = set()
        live_ready = []
        class_order = []
        pending_class_order = []
        upper_class_order = []
        pending_upper_class_order = []
        surplus_class_order = []
        pending_surplus_class_order = []
        observed = self.hosts.get(host, {})
        rejected = observed.get('readiness_errors') or {}
        # Native workers publish checks independently of acquisition. Use
        # their current proofs for the next offer, just as the claim does.
        native = unified and observed.get('native_readiness') is True
        fingerprints = ({job: facts for job, facts in self._native_worker_facts().items()
                         if job not in rejected} if native else observed.get('host_fingerprints') or {})
        admission = observed.get('host_admission') or {}
        storage = (observed.get('resource_report') or {}).get('storage') or {}
        can_plan = (admission.get('accepting', True) and admission.get('max_slots') != 0
                    and observed.get('accepting_new_jobs', True) and storage.get('accepting_new_jobs', True))
        if can_plan:
            stopped = ((self.run_dir/'STOP_REQUESTED.json').exists() or self._controller_rollover_requested()
                       if advisory_only else self._user_stop_requested())
            can_plan = not stopped and not self.state.failure and not self.state.closed
        def declare(row, kind):
            runtime=(row.get('eligibility') or {}).get('execution_profiles', {}).get(host) or {}
            memory=runtime.get('task_memory_bytes') or 0
            explicit_memory=memory
            evaluator=((row.get('eligibility') or {}).get('host_decisions') or {}).get(host, {}).get('evaluator')
            cpus = self._declared_task_cpu(row['request'], runtime, evaluator)
            if (q3_trial_enabled and kind.startswith('q3:')
                    and runtime and type(cpus) is int and 0 < cpus <= runtime.get('q3_initial_cpu_count', cpus)):
                q3_trial_cpus[kind] = max(cpus, q3_trial_cpus.get(kind,0))
            if row['request'].get('preparation') and type(cpus) is int and cpus>0:
                from .rpe_q3_resources import comparable_preparation_memory
                from .rpe_preparation_worker import digest as profile_digest
                estimate=comparable_preparation_memory(row['request'],
                    self.distributed.get('preparation_resource_observations'), cpu_count=cpus, host=host,
                    runtime_sha256=profile_digest(runtime),
                    prefer_pss=report.get('memory_accounting')=='PSS_WHEN_COMPLETE_ELSE_RSS')
                memory=max(memory,estimate or 0)
            predicted = None
            if growth_backfill:
                if row['request'].get('preparation'):
                    predicted=self._preparation_forecast(host,row,include_hchain=True,time_only=True).get('seconds')
                elif runtime and estimate_q3 is not None:
                    predicted=estimate_q3(row['request'], runtime)
                if type(predicted) in (int,float) and math.isfinite(predicted) and predicted>0:
                    class_seconds[kind]=max(predicted,class_seconds.get(kind,0))
                else:
                    unknown_seconds.add(kind)
                    predicted = None
            if type(memory) is int and memory>0 and type(cpus) is int and cpus>0:
                old=declared_classes.get(kind,{})
                declaration=dict(memory_bytes=max(memory,old.get('memory_bytes',0)),
                                 cpu=max(cpus,old.get('cpu',0)))
                if row['request'].get('preparation'):
                    # Preserve operational compatibility with older workers
                    # while letting current workers distinguish a borrowed
                    # observation from an actual request-bound reservation.
                    declaration['explicit_memory_bytes']=max(explicit_memory,old.get('explicit_memory_bytes',0))
                declared_classes[kind]=declaration
            return cpus, predicted

        if ordered_queue is not None:
            queue = ordered_queue
        elif class_admission and advisory_only and hasattr(self, '_observed_ready'):
            queue = self._observed_ready
        elif class_admission:
            queue=self._ready_queue(rows=queue_rows,readiness=ready_preparations) if queue_rows is not None else self._ready_queue()
        else:queue=tasks_with_status(self.state,'QUEUED')
        pending=[task for task in queue if can_plan and task.status=='QUEUED']
        rows=queue_rows if queue_rows is not None else self.store.rows_for(task.job.name for task in pending)
        upper = set()
        deferred = set()
        if class_admission and self._independent_local_host(host):
            with self.state.cv:
                running = [dict(task.proposal, method=task.view.method)
                           for task in tasks_with_status(self.state, 'RUNNING')]
            upper, deferred = self._upper_grid_backfill(host, pending, rows, running)
        reserved_storage = storage_wait = 0
        owned = getattr(self, '_observed_owners', None) if advisory_only else None
        owner_rows = getattr(self, '_observed_active', None) if advisory_only else None
        if storage and pending:
            if owned is None:
                owned = self._owned_attempts()
            host_owners = [row for row in owned if row['host_id'] == host]
            if owner_rows is None:
                owner_rows = self.store.rows_for(row['job_id'] for row in host_owners)
            excluded = {tuple(Path(path).parts[-2:]) for path in storage.get('excluded_paths', ())}
            reserved_storage = sum(self._preparation_storage_reservation(
                row, owner_rows[row['job_id']], self._preparation_forecast(host, owner_rows[row['job_id']]), excluded)
                for row in host_owners if row['job_id'] in owner_rows)
        for task in pending:
            if ordered_queue is not None and native and task.job.name not in fingerprints:
                # Keep unchecked Q3 in the frontier above. The background
                # launch offer only needs forecasts for proven work.
                continue
            row = rows.get(task.job.name)
            if row is None or row['state'] != 'QUEUED' or row['method'] in self.pbs_held_methods:
                continue
            if (getattr(self, 'parallel_terminal', False) and row['method'] == 'PREPARATION:determination'
                    and not self._screen_dispatch_allowed(row)):
                continue
            if task.rule['kind']=='preparation':
                if prep_limit and keeper.deferred(self, host, row, prep_limit):
                    wait_counts['LONG_PREPARATION_DEFERRED'] += 1
                    continue
                deps_ready=(ready_preparations.get(task.job.name,False) if ready_preparations is not None
                       else self._task_ready(task,row,verify=False))
                if not deps_ready:
                    wait_counts['PREPARATION_DEPENDENCY_OR_ARTIFACT_WAIT'] += 1
                    continue
            if not self._host_supports_stage(host, row['request']):
                wait_counts['HOST_STAGE_UNSUPPORTED'] += 1
                continue
            if not self._fits_host_walltime(host, row['request']):
                wait_counts['PBS_REMAINING_TIME_WAIT'] += 1
                continue
            if not self._fits_host_preparation_forecast(host, row):
                wait_counts['RESOURCE_FORECAST_WAIT'] += 1
                continue
            eligibility = row['eligibility'] or {}
            fresh = _observed_eligible(self.store, row, host, fingerprints)
            if native and fresh:
                fresh = fingerprints.get(row['job_id'], {}).get('request_sha256') == row['request_sha256']
            live_fit = self._fits_host_preparation_forecast(host, row, live=True)
            storage_fit = not storage or self._fits_preparation_storage(
                report, self._preparation_forecast(host, row), reserved_storage)
            ready += int(fresh and live_fit and storage_fit)
            # A request-specific dry-check establishes demand even while the
            # busy worker has no claim-time fingerprint in its current poll.
            if not fresh and (row['job_id'] in fingerprints or row['job_id'] in rejected
                              or host not in eligibility.get('eligible_host_ids', ())
                              or not eligibility.get('host_fingerprints', {}).get(host)):
                wait_counts['WORKER_READINESS_ERROR' if row['job_id'] in rejected
                            else 'WORKER_READINESS_CHECK_WAIT'] += 1
                continue
            if not storage_fit:
                storage_wait += 1
                wait_counts['STORAGE_RESERVATION_WAIT'] += 1
                continue
            capacity_ready += 1
            if not fresh:
                wait_counts['WORKER_READINESS_CHECK_WAIT'] += 1
            elif not live_fit:
                wait_counts['RESOURCE_FORECAST_WAIT'] += 1
            if classify:
                kind = self._task_resource_class(row, host)
                if audit_prefetch and kind.startswith('preparation:audit:'):
                    revocable = not unified and AuditPilot.revocable_audit(row)
                    if revocable and fresh and live_fit:
                        revocable_ready.append(kind)
                    if kind in measured_audits:
                        choices = revocable_audits if revocable else ordinary_audits
                        if len(choices) < 4:
                            choices.append((row['job_id'], fresh))
                admitted = report.get('admitted_task_classes')
                if (fresh and live_fit and admitted is not None and kind not in admitted
                        and not observed.get('live_reselection')):
                    wait_counts['RESOURCE_CLASS_WAIT'] += 1
                ready_classes.add(kind)
                if class_admission and live_fit:
                    # Keep future-fit demand in capacity_ready, but do not
                    # isolate this worker for a class that cannot currently
                    # start due to RAM or storage. Independent classes remain
                    # eligible for a cold trial or a measured free slot.
                    if row['job_id'] in deferred:
                        (surplus_class_order if fresh else pending_surplus_class_order).append(kind)
                    elif row['job_id'] in upper:
                        (upper_class_order if fresh else pending_upper_class_order).append(kind)
                    else:
                        (class_order if fresh else pending_class_order).append(kind)
                    cpus, predicted = declare(row, kind)
                    if unified and fresh and type(cpus) is int and cpus > 0:
                        planned = dict(job=row['job_id'], **{'class': kind}, cpu=cpus,
                            age=max(0., now-task.enqueue), retry=(row.get('detail') or {}).get(AuditPilot.LIVE_RETRY))
                        if (getattr(self, 'parallel_terminal', False)
                                and row['method'] == 'PREPARATION:determination'):
                            planned['parallel_terminal'] = True
                        if getattr(self, 'q3_time_priority', False) and q3_horizon_lane(task.proposal) is not None:
                            planned[AuditPilot.BALANCED_Q3_ORDER] = True
                        if self._phased_live_launch(row, report):
                            planned[AuditPilot.PHASED_Q3] = True
                        if kind.startswith('q3:') and predicted is not None:
                            # Ranking can use the individual allocation. Keep
                            # the conservative class maximum for admission.
                            planned['q3_seconds'] = predicted
                        live_ready.append(planned)
        for item in live_ready:
            item['seconds'] = class_seconds.get(item['class'])
        # Live proof determines dispatchability. Preserve grid priority
        # among tasks with proof, then advertise pending proof demand to
        # keep metadata and spare capacity moving. A pending low-band
        # request must not consume all slots ahead of a ready surplus job.
        live_order = class_order + upper_class_order + surplus_class_order
        pending_order = pending_class_order + pending_upper_class_order + pending_surplus_class_order
        headroom_class = None
        if class_admission:
            # Keep estimates for currently owned work even after it is no
            # longer in the ready queue. Ownership and worker RAM checks remain.
            if owned is None:
                owned = self._owned_attempts()
            active = [row['job_id'] for row in owned
                      if row['host_id'] == host and row['method'].startswith('PREPARATION:')]
            if not unified:
                headroom_class = self._preparation_q3_headroom(host, live_order, pending_order, owned, now)
            if active:
                if owner_rows is None:
                    owner_rows = self.store.rows_for(active)
                for job in active:
                    if job in owner_rows:
                        row = owner_rows[job]
                        declare(row, self._task_resource_class(row, host))
        ready_now = ready
        if self.distributed.get('work_conserving_search'):
            recent = getattr(self.state, 'host_ready_backlog', {})
            self.state.host_ready_backlog = recent
            # Use the same horizon that determines how much readiness work
            # should already be in flight. Polling at a completion must not
            # discard demand that was observed just before it.
            horizon = self.live_readiness_refill_seconds
            observations = {count: at for count, at in recent.get(host, {}).items() if now - at <= horizon}
            if ready:
                observations[ready] = now
            recent[host] = observations
            ready = max(observations, default=0)
        # A successful durable check is supply, even while its latest worker
        # proof is being refreshed. Never confuse it with permission to claim.
        order = (live_order + pending_order if self._independent_local_host(host)
                 else class_order or pending_class_order)
        preferred_audits = (revocable_audits+ordinary_audits)[:4]
        return dict(controller_invocation=self.invocation, measurement_seconds=now-self.state.allocation_start,
            controller_clock_id=stamp()['clock_id'],
            usable_results=usable, adopted_results=adopted,
            decision_wait_seconds=selected,
            decision_wait_scope='SUM_SELECTED_JOB_DEPENDENCY_WAIT_SPANS_SAME_CONTROLLER_CLOCK',
            ready_jobs=ready, ready_jobs_now=ready_now, capacity_ready_jobs=capacity_ready,
            storage_reservation_wait_jobs=storage_wait, wait_counts=dict(wait_counts),
            ready_task_classes=sorted(ready_classes), capacity=self.capacity,
            **({'live_headroom_ready': live_ready} if unified else {}),
            **({'screen_cost_peaks': self.parallel_cost_bytes} if unified and
               getattr(self, 'parallel_cost_bytes', None) else {}),
            **({'audit_prefetch_jobs': [job for job, _ in preferred_audits],
                'audit_prefetch_ready': sum(fresh for _, fresh in preferred_audits),
                'audit_revocable_ready_classes': revocable_ready} if audit_prefetch else {}),
            **({'ready_task_class_order': order, 'mixed_task_class_quotas': True,
                **({'q3_headroom_class': headroom_class} if headroom_class else {}),
                'declared_task_class_resources': declared_classes,
                **({'ready_task_class_seconds_upper': {k:v for k,v in class_seconds.items() if k not in unknown_seconds}} if growth_backfill else {}),
                **({'q3_trial_runtime_cpus': q3_trial_cpus} if q3_trial_enabled else {})} if class_admission else {}))

    def _restore_user_stop_q3(self, policy):
        """Re-arm exact, never-assigned legacy user-stop reservations on Resume.

        Modern PBS_BLOCK_HANDOFF already retains these as QUEUED. Older
        releases cancelled them and depended on rediscovery by the optimizer.
        Do not restore any cost/MSE/other cancellation, assigned attempt, or
        different scientific contract. The ordinary budget and host proof
        checks still govern reservation and claim.
        """
        from .rpe_q3_coordinator import prefix_key
        from .rpe_q3_store import canonical

        if not self.state.approved or (self.run_dir/'STOP_REQUESTED.json').exists():
            return
        for row in self.store.unassigned_user_stop_q3():
            if (self.run_dir/'STOP_REQUESTED.json').exists():
                break
            method, job_id, request = row['method'], row['job_id'], row['request']
            if method in self.pbs_held_methods or method not in self.routes:
                continue
            job = self.run_dir/'jobs'/method/job_id
            if any((job/name).exists() for name in ('LAUNCH.json','STARTING.json','OUTCOME.json','PROCESS_RETURN.json')):
                continue  # Never reopen a possible original scientific owner.
            if (request.get('request_id') != job_id or request.get('method') != method
                    or canonical(row['contract']) != canonical(dict(evaluation=self.contract, prefix_key=prefix_key(request)))):
                self.log(event='USER_STOP_RESERVATION_HELD', job=job_id, reason='FIXED_REQUEST_CONTRACT')
                continue
            try:
                decision = self._restore_queued_eligibility(row, policy)
                if (self.run_dir/'STOP_REQUESTED.json').exists():
                    break
                restored = self.store.reserve(method, job_id, request, self.state.budgets.get(method),
                                              self.state.approved, contract=row['contract'], eligibility=decision)
            except (ValueError, KeyError, TypeError) as error:
                self.log(event='USER_STOP_RESERVATION_HELD', job=job_id, reason=str(error)[:800])
                continue
            if restored:
                self.log(event='USER_STOP_RESERVATION_RESTORED', job=job_id)
            else:
                self.log(event='USER_STOP_RESERVATION_HELD', job=job_id, reason='BUDGET_OR_ELIGIBILITY')

    def _restore_queued_eligibility(self,row,policy):
        """Reuse the fixed durable request's proof, not any stale worker offer."""
        from .rpe_q3_coordinator import digest
        previous=row['eligibility']; request=row['request']; job=row['job_id']
        if row['detail'].get('prelaunch_recovery') is True:return previous
        saved = self._resume_eligibility(row)
        if (saved is None and previous is not None and request['route']['kind']=='pf_b_pf6'):
            # A storage adapter replacement requires a fresh host proof.
            # The old policy can still list the previous PASS for this request.
            return dict(request_sha256=row['request_sha256'],
                        source_manifest_sha256=digest(self.source_manifest),
                        eligible_host_ids=[], host_fingerprints={},
                        reasons=['NO_REQUEST_SPECIFIC_HOST_EVIDENCE'])
        if self._preparation_request(request) is None and isinstance(saved,dict):
            if isinstance(policy,dict) and policy.get('schema')=='RPE_Q3_HOST_ELIGIBILITY_V1':
                record=(policy.get('jobs') or {}).get(job)
                if ((record is None or record.get('decision_sha256')==saved.get('decision_sha256'))
                        and digest(request)==row['request_sha256']
                        and saved.get('source_manifest_sha256')==digest(self.source_manifest)
                        and isinstance(saved.get('input_hashes'),list)
                        and self.store.eligible(request,saved,request_sha256=row['request_sha256'])):
                    return saved
        return self._eligibility_for(request,job,blocking=False,previous=saved,queued=True)

    def _preparation_runtime_readiness_update(self,request,saved):
        """Refresh proofs whose unassigned execution profile can be upgraded."""
        from .rpe_preparation_worker import select_preparation_profile, preparation_profile_core
        preparation = request.get('preparation') or {}
        stage = preparation.get('stage')
        if (not self._independent_local_host('local')
                or preparation.get('provider') != 'HCHAIN_SCOPED' or stage not in ('compile', 'signal')):
            return None
        previous = (saved.get('execution_profiles') or {}).get('local')
        if not previous or (stage == 'compile' and previous.get('task_cpu_count') != 1):
            return None
        try:
            configured = self._configured_preparation_profile('local')
            signal = configured.get('common_signal_adapter')
            if stage == 'signal' and not signal:
                return None
            selected = preparation_profile_core(select_preparation_profile(
                configured, {'request': request}, artifact_cache=getattr(self, 'artifact_cache', None)))
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if stage == 'compile':
            if selected.get('task_cpu_count') != 2 or dict(previous, task_cpu_count=2) != selected:
                return None
        else:
            replacement = dict(previous)
            if 'task_cpu_count' in selected:
                replacement['task_cpu_count'] = selected['task_cpu_count']
            if selected == previous or selected not in (replacement, dict(replacement, **signal)):
                return None
        return dict(saved,eligible_host_ids=[],host_fingerprints={},execution_profiles={},
                    reasons=['NO_REQUEST_SPECIFIC_HOST_EVIDENCE'])

    def _restore_unreserved_preparation_readiness(self,saved_jobs=None):
        # A previous controller can persist a PASS before reserving the row.
        # Refresh the proof before the old profile can claim new work.
        if not self._independent_local_host('local'):return
        candidates={}
        for job,record in self.preparation_pending.items():
            decision=self._preparation_runtime_readiness_update(record['request'],record.get('decision') or {})
            if decision is not None:
                candidates[job]=dict(record,decision=decision,reports={},failures={},failure_epochs={},
                                     probe_started_epoch=time.time())
        if not candidates:return
        # Read only the selected candidates, after acquiring controller
        # ownership; no extra full-history query for H4 or H6.
        if saved_jobs is None:saved_jobs=self.store.preparation_states(candidates)
        updates={job:record for job,record in candidates.items() if job not in saved_jobs}
        if updates:
            self.store.save_preparation_readiness(updates)
            self.preparation_pending.update(updates)

    def _restore_changed_preparation_readiness(self,row):
        """Refresh only an unassigned durable reservation, not its owner."""
        if (row.get('state')!='QUEUED' or row.get('attempt_id') is not None
                or row['detail'].get('prelaunch_recovery')):
            return None
        request=row['request']
        decision=self._preparation_runtime_readiness_update(request,row.get('eligibility') or {})
        if decision is None:return None
        job=row['job_id']
        pending=self.preparation_pending.get(job)
        if pending is None:
            # An existing durable reservation never needs a second budget
            # reservation. Preserve the exact contract for the new proof.
            pending=dict(request=request,budget=0,approved=self.state.approved,
                         contract=deepcopy(row['contract']['evaluation']),reports={},failures={})
        else:
            pending=deepcopy(pending)
        pending.update(decision=decision,reports={},failures={},failure_epochs={},probe_started_epoch=time.time())
        self.store.save_preparation_readiness({job:pending})
        self.preparation_pending[job]=pending
        self.store.set_eligibility(job,decision,retain_queued=True)
        return self.store.row(job)

    def _restore_queued_row(self,row,policy):
        from .rpe_q3_store import resume_readiness_pending
        if (restored:=self._restore_changed_preparation_readiness(row)) is not None:
            return restored
        decision=self._restore_queued_eligibility(row,policy)
        recheck=(self._independent_local_host('local') and row.get('attempt_id') is None
                 and not row['detail'].get('prelaunch_recovery')
                 and row['request']['route']['kind'] in ('hchain_scoped_q3', 'pf_b_pf6')
                 and self.distributed.get('live_q3_readiness') is True and resume_readiness_pending(decision))
        pending=getattr(self,'preparation_pending',{}).get(row['job_id'])
        preparation_recheck=(self._independent_local_host('local') and row.get('attempt_id') is None
            and not row['detail'].get('prelaunch_recovery') and self._preparation_request(row['request']) is not None
            and pending is not None and pending.get('request')==row['request']
            and pending.get('decision')==decision and resume_readiness_pending(decision))
        retain=recheck or preparation_recheck
        if decision!=row['eligibility'] or not self.store.eligible(
                row['request'],decision,request_sha256=row['request_sha256']):
            if not self.store.set_eligibility(row['job_id'],decision,retain_queued=retain) and not retain:
                self.eligibility_holds[row['job_id']]=decision
                return None
            row=self.store.row(row['job_id'])
        if recheck and row is not None and row['state']=='QUEUED':
            # Empty evidence cannot authorize a claim. The ordinary worker
            # offer schedules a bounded new proof even with zero free slots.
            self.resume_q3_rechecks[row['job_id']]=None
        return row

    def _refresh_resume_q3_rechecks(self, host):
        """Revalidate retained reservations independently of free worker slots."""
        pending=getattr(self,'resume_q3_rechecks',None)
        if not pending or not self._independent_local_host(host) or not self._live_readiness_has_room(host):return
        from itertools import islice
        with self.state.cv:
            jobs=list(islice(pending,self._host_readiness_limit(host)))
            for job in jobs:pending[job]=pending.pop(job)
        rows=self.store.rows_for(jobs)
        for job in jobs:
            row=rows.get(job)
            if (row is None or row['state']!='QUEUED' or row['method'] in self.pbs_held_methods
                    or (row['eligibility'] or {}).get('eligible_host_ids')):
                with self.state.cv:pending.pop(job,None)
                continue
            if not self._live_readiness_has_room(host):break
            if not self._fits_host_walltime(host,row['request']):continue
            saved=row['eligibility']
            # No prior PASS may survive a profile mismatch. The proof pool
            # applies its normal per-host limit, retry interval and STOP.
            decision=self._live_eligibility(row['request'],job,saved,blocking=False,
                                            previous=None,host=host,prefetch=True)
            with self.state.cv:
                if decision['eligible_host_ids']:
                    self._publish_queued_readiness(job,row['request'],decision)
                elif decision.get('controller_scope') or (decision.get('host_decisions') and all(
                        cell.get('reasons') in (['COUNT_ONLY_SCOPE_EXCEEDED'], ['FINITE_SUPPORT_INTEGER_SCOPE_EXCEEDED'],
                            ['OUTSIDE_VALIDATED_R3_SCALAR_EQUIVALENCE_DOMAIN'])
                        for cell in decision['host_decisions'].values())):
                    # An actual fixed-scope rejection, unlike missing host
                    # evidence, follows the existing technical-HOLD policy.
                    task=self.state.tasks.get(self.run_dir/'jobs'/row['method']/job)
                    current=self.store.row(job)
                    if (task is not None and task.status=='QUEUED' and current is not None
                            and current['state']=='QUEUED' and current['eligibility']==saved
                            and not self._user_stop_requested()):
                        self.store.set_eligibility(job,decision)
                        self.eligibility_holds[job]=decision
                        task.error='HOST_ELIGIBILITY_HOLD'
                        ConcurrentExecutor._cancel(self,task)
                        pending.pop(job,None)

    def _relocated_host_profile(self, host, eligibility):
        paths=(self.distributed.get('host_transport_paths') or {}).get(host)
        profile=((eligibility or {}).get('execution_profiles') or {}).get(host)
        if not paths or profile is None:return False
        from .rpe_pbs import pbs_transport_paths
        return pbs_transport_paths(profile,paths)!=profile

    def _resume_eligibility(self, row):
        """Recheck queued Q3 when its saved host or storage adapter binding changes."""
        previous = row['eligibility']
        request = row['request']
        kind = request['route']['kind']
        if (not previous or kind not in ('hchain_scoped_q3', 'pf_b_pf6')
                or self.distributed.get('live_q3_readiness') is not True):
            return previous
        if kind == 'pf_b_pf6' and (not self._independent_local_host('local')
                or row.get('state') != 'QUEUED' or row.get('attempt_id') is not None):
            return previous
        from .rpe_host_profiles import profile_core, select_host_profile
        profiles = previous.get('execution_profiles') or {}
        configured = {worker['host_id']: worker['profile']
                      for worker in (self.distributed.get('pbs') or {}).get('workers', [])}
        local = self.distributed.get('local_worker')
        if local:
            configured.setdefault(local['host_id'], local)
        for host, profile in configured.items():
            if host not in profiles:
                continue
            if kind == 'pf_b_pf6' and host != 'local':
                continue
            live = profile_core(select_host_profile(profile, {'request': request}))
            if kind == 'pf_b_pf6':
                if any(live.get(key) != profiles[host].get(key) for key in ('adapter_root', 'adapter_manifest')):
                    return None
            elif live != profiles[host]:
                return None
        return previous

    def _eligibility_for(self, request, job_id, *, blocking=True, previous=None, host=None,
                         prefetch=False, queued=False, readiness_only=False):
        """Bind a prepared host decision to this exact scientific request."""
        from . import rpe_q3_coordinator as Q
        if request.get('route', {}).get('kind') == 'preparation':
            return self._preparation_eligibility_for(request, job_id)
        policy = self.distributed.get('host_eligibility')
        if policy is None and self.store.artificial(request):
            return None
        result = dict(request_sha256=Q.digest(request), source_manifest_sha256=Q.digest(self.source_manifest),
                      eligible_host_ids=[], host_fingerprints={}, reasons=[])
        try:
            if isinstance(policy, (str, Path)):
                path = Path(policy)
                if not path.is_absolute(): path = self.root/path
                st = path.stat();signature = (str(path.resolve()), st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
                if self.eligibility_policy_cache.get('signature') != signature:
                    self.eligibility_policy_cache.update(signature=signature, policy=json.loads(path.read_text()))
                policy = self.eligibility_policy_cache['policy']
            if not isinstance(policy, dict) or policy.get('schema') != 'RPE_Q3_HOST_ELIGIBILITY_V1':
                raise ValueError('MISSING_HOST_ELIGIBILITY_POLICY')
            record = (policy.get('jobs') or {}).get(job_id)
            if not isinstance(record, dict): raise ValueError('NO_REQUEST_SPECIFIC_HOST_EVIDENCE')
            if record.get('decision_sha256') != Q.digest({k:v for k,v in record.items() if k != 'decision_sha256'}):
                raise ValueError('HOST_ELIGIBILITY_DECISION_CONTENT_CHANGED')
            if not queued:
                current_source = Q.source_manifest(self.computation_root, self.computation_source)
                head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=self.computation_root, text=True).strip()
                if current_source != self.source_manifest or head != self.computation_source:
                    raise ValueError('COMPUTATION_SOURCE_CHANGED')
            for key, expected in (('request_sha256', result['request_sha256']),
                                  ('source_manifest_sha256', result['source_manifest_sha256']),
                                  ('method', request['method'])):
                if record.get(key) != expected: raise ValueError('HOST_ELIGIBILITY_CHANGED_' + key.upper())
            if record.get('source_manifest') != self.source_manifest:
                raise ValueError('HOST_ELIGIBILITY_CHANGED_SOURCE_MANIFEST')
            by_input = lambda rows: sorted(rows, key=lambda r:(r['commit'], r['path'], r['sha256']))
            actual_inputs = Q.input_hashes(self.computation_root, request, self.input_hash_cache)
            if by_input(record.get('input_hashes', [])) != by_input(actual_inputs):
                raise ValueError('HOST_ELIGIBILITY_CHANGED_INPUT_HASHES')
            result['decision_sha256'] = record.get('decision_sha256')
            if not result['decision_sha256']: raise ValueError('NO_HOST_ELIGIBILITY_DECISION_DIGEST')
            result['host_decisions'] = {name: dict(status=cell.get('status', 'UNCHECKED'),
                reasons=cell.get('reasons', [])) for name, cell in (record.get('hosts') or {}).items()}
            result['execution_profiles'] = {}
            for host in record.get('eligible_host_ids', []):
                cell = (record.get('hosts') or {}).get(host, {})
                fingerprint = cell.get('current_host_fingerprint_sha256')
                if cell.get('status') == 'PASS' and isinstance(fingerprint, str) and fingerprint:
                    current = (self.hosts.get(host, {}).get('host_fingerprints') or {}).get(job_id)
                    if isinstance(current, dict) and Q.digest(current) != fingerprint:
                        result['reasons'].append('CURRENT_HOST_FINGERPRINT_CHANGED:' + host)
                        result['host_decisions'][host] = dict(status='UNCHECKED',
                            reasons=['CURRENT_HOST_FINGERPRINT_CHANGED'])
                        continue
                    result['eligible_host_ids'].append(host)
                    result['host_fingerprints'][host] = fingerprint
                    if cell.get('execution_profile') is not None:
                        result['execution_profiles'][host] = deepcopy(cell['execution_profile'])
            if not result['eligible_host_ids']: result['reasons'].append('ALL_HOSTS_FAIL_OR_UNCHECKED')
        except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
            result['reasons'].append(str(exc))
        if (self.distributed.get('live_q3_readiness') is True and not result['eligible_host_ids']
                and result['reasons'] in (['NO_REQUEST_SPECIFIC_HOST_EVIDENCE'],
                                          ['HOST_ELIGIBILITY_CHANGED_REQUEST_SHA256'])):
            return self._live_eligibility(request, job_id, result, blocking=blocking, previous=previous,
                                          host=host, prefetch=prefetch, readiness_only=readiness_only)
        if (self.distributed.get('live_q3_readiness') is True and queued and host is not None
                and host not in result['eligible_host_ids'] and 'decision_sha256' in result):
            # One host's PASS must not freeze another host's old HOLD after
            # its provider/files have changed. Recheck only the missing host.
            return self._live_eligibility(request,job_id,result,blocking=False,
                                          previous=previous or result,host=host,prefetch=True)
        return result

    def _publish_queued_readiness(self, job_id, request, decision):
        """Make an additional host visible to dispatch and PBS demand immediately."""
        hosts = frozenset(decision['eligible_host_ids'])
        task = self.state.tasks.get(self.run_dir/'jobs'/request['method']/job_id)
        if (not hosts or task is None or task.status != 'QUEUED' or self.state.closed
                or self._user_stop_requested()):
            return
        row = self.store.row(job_id)
        if (row is not None and row['state'] == 'QUEUED'
                and row['request_sha256'] == decision['request_sha256']
                and row['detail'].get('prelaunch_recovery') is not True
                and row['eligibility'] != decision
                and self.store.set_eligibility(job_id, decision)):
            set_task_supply_hosts(self.state,task,hosts)
            getattr(self,'resume_q3_rechecks',{}).pop(job_id,None)
            getattr(self,'eligibility_holds',{}).pop(job_id,None)

    def _plan_pbs_q3_checks(self, job_id, request, decision):
        """Let the allocated worker check shortlisted requests before reservation."""
        if self.pbs_manager is None or self.state.closed:
            return
        for host in self.pbs_manager.configured:
            if host not in decision['eligible_host_ids']:
                if host in decision.get('host_decisions', {}):
                    self.pbs_q3_check_queue.get(host, {}).pop(job_id, None)
                continue
            pending = self.pbs_q3_check_queue.setdefault(host, {})
            previous = pending.get(job_id)
            if previous and previous[2]['request_sha256'] == decision['request_sha256']:
                # Late eligibility from other hosts must not push an already
                # waiting request behind the next compute-node check batch.
                pending[job_id] = (previous[0], request, decision)
            else:
                pending[job_id] = (time.monotonic(), request, decision)
            supply = getattr(self.state, 'ready_cpu_supply', {}).get(host, {})
            per_job = max(1, supply.get('q3_cpus_per_job', 1))
            depth = max(self._live_readiness_window(), (supply.get('target_cpu', 0) + per_job - 1) // per_job)
            while len(pending) > depth:
                del pending[next(reversed(pending))]

    def _pbs_q3_challenges(self, host, fingerprints, existing, slots):
        from .rpe_pbs import Q3_WORKER_PROOF_SECONDS

        current_pending = self.pbs_q3_check_queue.get(host, {})
        pending = current_pending.copy()
        limit = min(slots, self._live_readiness_window()) - len(existing)
        if not pending or limit <= 0:
            return []
        rows = self.store.rows_for(pending)
        now = time.monotonic()
        result = []
        unreserved = []
        # Already queued requests take precedence over speculative probes.
        for job_id in sorted(pending, key=lambda job: job not in rows):
            checked, request, decision = pending[job_id]
            row = rows.get(job_id)
            if (now - checked >= Q3_WORKER_PROOF_SECONDS
                    or row is not None and (row['state'] != 'QUEUED'
                        or row['request_sha256'] != decision['request_sha256'])):
                with self.state.cv:
                    if current_pending.get(job_id) is pending[job_id]:
                        del current_pending[job_id]
                continue
            if (job_id in existing or not self._host_supports_stage(host, request)
                    or not self._fits_host_walltime(host, request)
                    or self.store.eligible(request, decision, host, fingerprints, job_id)):
                continue
            try:
                challenge = self._assignment(dict(job_id=job_id, method=request['method'],
                    request=request, request_sha256=decision['request_sha256'], attempt_id=None),
                    host_id=host, eligibility=decision)
            except (OSError, KeyError, ValueError, subprocess.SubprocessError) as error:
                with self.state.cv:
                    if current_pending.get(job_id) is pending[job_id]:
                        del current_pending[job_id]
                self.log(event='PBS_Q3_PREFLIGHT_UNAVAILABLE', job=job_id, host_id=host, reason=str(error))
                continue
            challenge.pop('attempt_id', None)
            result.append(challenge)
            if row is None:
                unreserved.append(job_id)
            if len(result) == limit:
                break
        if unreserved:
            self.log(event='PBS_Q3_PREFLIGHT_BEFORE_RESERVATION', host_id=host, jobs=unreserved)
        return result

    def _live_eligibility(self, request, job_id, result, *, blocking, previous, host,
                          prefetch=False, readiness_only=False):
        """Share a probe per REQUEST and admit hosts as their independent checks pass."""
        from .rpe_live_q3_readiness import probe
        from .rpe_q3_coordinator import digest

        key = (job_id, result['request_sha256'])
        with self.state.cv:
            cache = self.eligibility_policy_cache.setdefault('live_checks', {})
            cached = cache.get(key)
            seen = frozenset(name for name, report in self.hosts.items()
                              if report.get('accepting_new_jobs', True))
            eligible = (cached[2] if cached else None) or previous or result
            if not eligible['eligible_host_ids'] and previous:
                eligible = previous  # a claim still requires a fresh matching worker fingerprint
            eligible = self.live_readiness_partial.get(key, eligible)
            future = self.live_readiness_inflight.get(key)
            facts=(self.hosts.get(host,{}).get('host_fingerprints') or {}).get(job_id) if host else None
            if (host in eligible['eligible_host_ids'] and (self._relocated_host_profile(host,eligible)
                    or isinstance(facts,dict) and digest(facts)!=eligible.get('host_fingerprints',{}).get(host))):
                eligible=deepcopy(eligible)
                eligible['eligible_host_ids'].remove(host)
                eligible.get('host_fingerprints',{}).pop(host,None)
                eligible.get('execution_profiles',{}).pop(host,None)
                eligible.setdefault('host_decisions',{})[host]=dict(status='UNCHECKED',reasons=['CURRENT_HOST_FINGERPRINT_CHANGED'])
                cache.pop(key,None);cached=None
            missing_host = host is not None and host in seen and host not in eligible['eligible_host_ids']
            if blocking or missing_host or prefetch:
                deferred = set(eligible.get('deferred_hosts', ())) & seen
                targets = {host} if self.controller_parallel and missing_host and eligible['eligible_host_ids'] else None
                if targets is None and deferred and not eligible['eligible_host_ids']:
                    targets = deferred
                host_decisions = eligible.get('host_decisions') or {}
                # A passed local profile does not make another host's fixed
                # scope rejection transient. Keep that host's probe lane open
                # for different requests until this invocation changes.
                holds = ([host_decisions.get(host, {})] if missing_host else host_decisions.values())
                fixed_scope_hold = holds and all(h.get('reasons') in (
                    ['COUNT_ONLY_SCOPE_EXCEEDED'], ['OUTSIDE_VALIDATED_R3_SCALAR_EQUIVALENCE_DOMAIN'],
                    ['FINITE_SUPPORT_INTEGER_SCOPE_EXCEEDED'])
                    for h in holds)
                stale = not cached or (not eligible.get('controller_scope') and (
                    bool(deferred.intersection(targets or seen)) or
                    cached[1] != seen or not fixed_scope_hold
                    and (not eligible['eligible_host_ids'] or missing_host)
                    and time.monotonic() - cached[0] >= readiness_retry_seconds(eligible)))
                if (stale and future is None and not self.state.closed and not self._user_stop_requested()
                        and (blocking or self._live_readiness_has_room(host if targets == {host} else None))):
                    started = time.monotonic()
                    def merge(decision):
                        if not decision.get('controller_scope'):
                            # An unobserved host keeps its prior PASS until this
                            # refresh reaches it. The claim still checks current facts.
                            observed = set(decision.get('host_decisions', {}))
                            for name in eligible['eligible_host_ids']:
                                if name not in observed and name not in decision['eligible_host_ids']:
                                    decision['eligible_host_ids'].append(name)
                                    for section in ('host_fingerprints', 'execution_profiles'):
                                        if name in eligible.get(section, {}):
                                            decision.setdefault(section, {})[name] = eligible[section][name]
                            for name, cell in eligible.get('host_decisions', {}).items():
                                decision.setdefault('host_decisions', {}).setdefault(name, cell)
                            waiting = (deferred - observed) | set(decision.get('deferred_hosts', ()))
                            if waiting:
                                decision['deferred_hosts'] = sorted(waiting)
                            if decision['eligible_host_ids']:
                                decision['reasons'] = []
                        decision.pop('decision_sha256', None)
                        decision['decision_sha256'] = digest(decision)
                        return decision

                    def record_first_pass():
                        if key not in self.live_readiness_partial:
                            elapsed = time.monotonic() - started
                            previous_seconds = getattr(self.state, 'q3_readiness_seconds', elapsed)
                            self.state.q3_readiness_seconds = .75 * previous_seconds + .25 * elapsed

                    def publish(decision):
                        with self.state.cv:
                            if self.state.closed:
                                return
                            record_first_pass()
                            decision['eligible_host_ids'].sort()
                            decision = merge(decision)
                            self.live_readiness_partial[key] = decision
                            self._publish_queued_readiness(job_id, request, decision)
                            self._plan_pbs_q3_checks(job_id, request, decision)
                            self.state.probe_revision = getattr(self.state, 'probe_revision', 0) + 1
                            self.state.cv.notify_all()

                    def finish(decision):
                        with self.state.cv:
                            decision = merge(decision)
                            if decision['eligible_host_ids'] and not self.state.closed:
                                record_first_pass()
                            cache[key] = (time.monotonic(), seen, decision)
                            self.live_readiness_partial.pop(key, None)
                            self.live_readiness_inflight.pop(key, None)
                            self.live_readiness_grid_coordinates.pop(key, None)
                            self._clear_readiness_planning(key)
                            if not decision.get('deferred_hosts') or decision['eligible_host_ids']:
                                self.state.probe_revision = getattr(self.state, 'probe_revision', 0) + 1
                            self.state.cv.notify_all()
                            self._publish_queued_readiness(job_id, request, decision)
                            self._plan_pbs_q3_checks(job_id, request, decision)

                    def dispatch(participants, check_host, receive, snapshot):
                        def finish_checks(deferred_hosts):
                            try:
                                decision = snapshot(deferred_hosts)
                            except Exception as error:
                                # Any failure to save the receipt (also e.g. a
                                # locked queue database) must still release the
                                # request's in-flight marker below.
                                decision = deepcopy(self.live_readiness_partial.get(key, result))
                                if not decision['eligible_host_ids']:
                                    decision['reasons'] = [str(error) if isinstance(error, OSError)
                                                           else f'{type(error).__name__}: {error}']
                            finish(decision)

                        self._dispatch_live_checks(key, participants, check_host, receive, finish_checks)

                    def check():
                        try:
                            options = dict(dispatch=dispatch, targets=targets) if self.controller_parallel else {}
                            decision = probe(self, request, job_id, deepcopy(result), publish=publish, **options)
                        except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                            decision = dict(result, reasons=[*result['reasons'], str(exc)])
                        except Exception as exc:
                            # An unexpected error used to end this future with
                            # the request still in flight and planning: the
                            # request (and with a one-check window every other
                            # request) then waited forever. It is a HOLD.
                            decision = dict(result, reasons=[*result['reasons'], f'{type(exc).__name__}: {exc}'])
                        if decision is not None:
                            finish(decision)

                    future = self.live_readiness_pool.submit(check)
                    self.live_readiness_inflight[key] = future
                    if self.controller_parallel:
                        self._mark_readiness_planning(key)
            # A blocked method may warm its input proof. It enters the
            # dispatch frontier only when an ordinary requester reaches it.
            if (not readiness_only and future is not None and self._independent_local_host('local')
                    and key not in self.live_readiness_grid_coordinates):
                from .rpe_q3_timing import q3_grid_coordinate
                if (point := q3_grid_coordinate(request)) is not None:
                    lane = q3_dispatch_lane(request, request['method'])
                    self.live_readiness_grid_coordinates[key] = (*point, lane) if lane is not None else point
            if not blocking or future is None or eligible['eligible_host_ids']:
                return deepcopy(eligible)
            while key in self.live_readiness_inflight and not self._user_stop_requested():
                if key in self.live_readiness_partial:
                    return deepcopy(self.live_readiness_partial[key])
                self.state.cv.wait(.25)
            if self._user_stop_requested():
                return deepcopy(result)
            return deepcopy(cache[key][2])

    def _enqueue_demand(self, proposal):
        return self._enqueue(proposal, demand=True,
                             defer_readiness=self.controller_parallel and self.live_readiness_pool is not None)

    def _prefetch_input_readiness(self, candidates, *, readiness_only=False, max_checks=None):
        if (self.controller_parallel or self.distributed.get('controller_queue_first')) and self.live_readiness_pool:
            overlap_history = (self._independent_local_host('local')
                               and self.distributed.get('work_conserving_search') is True
                               and self.state.budgets.get(self.method) == 'UNLIMITED')
            # For independent PBS prepare the bounded wave while old owners
            # are being checked. _enqueue still revalidates every owner that
            # could block a real reservation.
            already_known = self.has_current_job if overlap_history else self.has_job
            history = getattr(self, 'prior_history_inventory', None) if overlap_history else None
            directories = tuple(base/'jobs'/self.method for base in self.prior_run_dirs) if history else ()
            checked = 0
            for proposal in candidates:
                with self.state.cv:
                    limit = self._live_readiness_window() if max_checks is None else max_checks
                    if (self.state.closed or self._user_stop_requested() or self._budget_reserved()
                            or checked >= limit
                            or not self._live_readiness_has_room()):
                        break
                # An in-memory task already answers has_job without a ledger read.
                if (self._standby_has_task(proposal) or already_known(proposal)
                        or not self._candidate_preparation_ready(proposal)):
                    continue
                job = self.job_dir(proposal)
                # Old outcomes usually answer without starting a dry-check.
                # Leave them to normal enqueue, including incompatible old
                # results that have to be re-evaluated under the current route.
                if history is not None and history.indexed_prior_job(directories, job.name):
                    continue
                route = self.route(proposal['configuration_id'])
                if route is None:
                    continue
                request = self.request(proposal, job, route)
                self._eligibility_for(request, job.name, blocking=False, prefetch=True, readiness_only=readiness_only)
                checked += 1

    def prefetch_q3_readiness(self, proposals):
        """Check a blocked method's head inputs without reserving an attempt."""
        if (self._independent_local_host('local')
                and self.distributed.get('work_conserving_search') is True
                and self.state.budgets.get(self.method) == 'UNLIMITED'
                and self.live_readiness_pool):
            # Keep the ordinary readiness lanes available for the smaller point.
            window = self._live_readiness_window()
            self._prefetch_input_readiness(islice(proposals, window), readiness_only=True,
                                           max_checks=max(1, window // 4))

    def prefetch_standby(self, choice, proposals, *, retain_independent=False):
        self._awaiting_probe_revision = None
        proposals = list(proposals)
        if self._repeated_standby_offer(choice, tuple(proposals), retain_independent):
            # The readiness of this offer was requested within the interval.
            self._fill_standby()
            return
        if (self.controller_parallel and self.live_readiness_pool is not None
                and self._independent_local_host('local')
                and self.distributed.get('work_conserving_search') is True
                and self.state.budgets.get(self.method) == 'UNLIMITED'):
            # Publish the chosen wave before scanning optional Q3 inputs.
            # The refill still checks persisted ownership and eligibility.
            super().prefetch_standby(choice, proposals, retain_independent=retain_independent)
            window = self._live_readiness_window()
            with self.state.cv:
                remaining = tuple(islice(self.standby, window))
            if remaining:
                self._prefetch_input_readiness(remaining)
            return
        self._prefetch_input_readiness(chain((choice,) if choice is not None else (), proposals))
        return super().prefetch_standby(choice, proposals, retain_independent=retain_independent)

    @staticmethod
    def _preparation_request(request):
        return request.get('preparation') if request.get('route', {}).get('kind') == 'preparation' else None

    def _preparation_dependency_outcome(self, predecessor):
        row = self.store.attempt_owner(predecessor)
        if row is None or row['state'] != 'ACCEPTED':
            raise ValueError('Preparation dependency is not accepted: '+predecessor)
        path = self.run_dir/'jobs'/row['method']/predecessor/'OUTCOME.json'
        def signature():
            info=path.stat()
            return (row['completion_sha256'],info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns)
        revision=signature()
        cache=getattr(self,'_dependency_outcomes',None)
        if cache is None:cache=self._dependency_outcomes={}
        saved=cache.get(predecessor)
        stable=time.time_ns()-max(revision[-2:])>=1_000_000_000
        if stable and saved is not None and saved[0]==revision:
            return saved[1]
        outcome=json.loads(path.read_text())
        if outcome.get('status')!='PREPARATION_COMPLETE':
            raise ValueError('Preparation dependency did not complete: '+predecessor)
        if stable and signature()==revision:
            cache[predecessor]=(revision,outcome)
        return outcome

    def _preparation_inputs(self, request, *, outcomes=None):
        from .rpe_preparation_artifacts import preparation_dependency_manifest
        def outcome_for(predecessor):
            outcome=(outcomes or {}).get(predecessor)
            return self._preparation_dependency_outcome(predecessor) if outcome is None else outcome
        return preparation_dependency_manifest(request,outcome_for)

    def _task_ready(self, task, row=None, *, verify=True, present=None, scan=None):
        request = (self.store.row(task.job.name) if row is None else row)['request']
        preparation = self._preparation_request(request)
        if preparation is None: return True
        try:
            outcomes={predecessor:self._preparation_dependency_outcome(predecessor)
                      for predecessor in preparation.get('dependencies',[])}
            hashes = self._preparation_inputs(request,outcomes=outcomes).values()
            if verify:
                if scan is not None:
                    return scan.check_inputs(self.artifact_cache, hashes)
                return not self.artifact_cache.missing(hashes)
            if scan is not None and scan.verified is not None:
                return self.artifact_cache.available(hashes, verified=scan.verified)
            if present is None:
                return self.artifact_cache.available(hashes)
            # Advisory sweep only. Never reuse a negative or feed these
            # hints to the offer verification or a claim.
            pending = set(hashes) - present
            if pending and not self.artifact_cache.available(pending):
                return False
            present.update(pending)
            return True
        except (KeyError, ValueError, OSError): return False

    def _preparation_eligibility_for(self, request, job_id, *, row=...):
        from . import rpe_q3_coordinator as Q
        preparation = self._preparation_request(request)
        policy = self.distributed.get('preparation_host_eligibility')
        pending = self.preparation_pending.get(job_id)
        if pending is not None: return deepcopy(pending['decision'])
        if row is ...:
            row = self.store.row(job_id)
        # Explicit submission decisions are persisted in the same durable row;
        # there is no implicit transfer of Q3's PASS to a different stage.
        if policy is None and row is not None: return row['eligibility']
        if policy is None and self.store.artificial(request): return None
        result = dict(request_sha256=Q.digest(request), eligible_host_ids=[], host_fingerprints={},
                      execution_profiles={}, reasons=[])
        try:
            if isinstance(policy, (str, Path)):
                path = Path(policy)
                if not path.is_absolute(): path = self.root/path
                policy = json.loads(path.read_text())
            if not isinstance(policy, dict) or policy.get('schema') != 'RPE_PREPARATION_HOST_ELIGIBILITY_V1':
                raise ValueError('MISSING_PREPARATION_STAGE_READINESS')
            record = (policy.get('jobs') or {}).get(job_id)
            if not isinstance(record, dict): raise ValueError('NO_EXACT_PREPARATION_REQUEST_EVIDENCE')
            if record.get('decision_sha256') != Q.digest({k:v for k,v in record.items() if k != 'decision_sha256'}):
                raise ValueError('PREPARATION_READINESS_DECISION_CHANGED')
            if record.get('request_sha256') != Q.digest(request): raise ValueError('PREPARATION_REQUEST_CHANGED')
            if record.get('source_manifest') != preparation.get('source'): raise ValueError('PREPARATION_SOURCE_CHANGED')
            if record.get('input_hashes', []) != preparation.get('input_hashes', []): raise ValueError('PREPARATION_INPUTS_CHANGED')
            result['decision_sha256'] = record['decision_sha256']
            result['host_decisions'] = {host:dict(status=cell.get('status', 'UNCHECKED'),reasons=cell.get('reasons', []))
                for host,cell in (record.get('hosts') or {}).items()}
            for host in record.get('eligible_host_ids', []):
                cell = record.get('hosts', {}).get(host, {})
                fp = cell.get('current_host_fingerprint_sha256')
                if cell.get('status') != 'PASS' or not isinstance(fp, str) or not fp: continue
                current = (self.hosts.get(host, {}).get('host_fingerprints') or {}).get(job_id)
                if current is not None and Q.digest(current) != fp:
                    result['reasons'].append('CURRENT_PREPARATION_FINGERPRINT_CHANGED:'+host)
                    continue
                result['eligible_host_ids'].append(host);result['host_fingerprints'][host] = fp
                if cell.get('execution_profile') is not None: result['execution_profiles'][host] = deepcopy(cell['execution_profile'])
            if not result['eligible_host_ids']: result['reasons'].append('ALL_PREPARATION_HOSTS_FAIL_OR_UNCHECKED')
        except (OSError, KeyError, ValueError, TypeError) as exc: result['reasons'].append(str(exc))
        return result

    def _configured_preparation_profile(self, host):
        configured = (self.distributed.get('preparation_profiles') or {}).get(host)
        if isinstance(configured, (str, Path)):
            path = Path(configured)
            if not path.is_absolute(): path = self.root/path
            def signature():
                stat = path.stat()
                return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            before = signature()
            cache = getattr(self, '_preparation_profile_cache', None)
            if cache is None:
                cache = self._preparation_profile_cache = {}
            previous = cache.get(path)
            stable = time.time_ns()-max(before[-2:]) >= 1_000_000_000
            if stable and previous is not None and previous[0] == before:
                configured = deepcopy(previous[1])
            else:
                configured = json.loads(path.read_text())
                if stable and signature() == before:
                    cache[path] = (before, deepcopy(configured))
        if not isinstance(configured, dict) or configured.get('host_id') != host:
            raise ValueError('No configured preparation stage profiles for host: '+host)
        if exact := getattr(self.store, 'preparation_exact_stages', ()):
            return dict(configured, preparation_exact_stages=tuple(sorted(exact)))
        return configured

    def _save_preparation_pending(self, jobs):
        self.store.save_preparation_readiness({job: self.preparation_pending.get(job) for job in jobs})

    def discard_pending_preparation(self, job):
        with self.state.cv:
            if job in self.preparation_pending:
                record = self.preparation_pending.pop(job)
                try:
                    self.store.save_preparation_readiness({job: None})
                except Exception:
                    self.preparation_pending[job] = record
                    raise

    def reissue_held_preparation(self, job):
        """Rebuild one demanded, unowned capability HOLD on the current release."""
        from .rpe_hchain_science_versions import stage_versions
        from .rpe_q3_coordinator import digest
        from .rpe_preparation_queue import normalize_preparation_request
        from .rpe_preparation_worker import check_required_adapter, select_preparation_profile

        local = (self.distributed.get('local_worker') or {}).get('host_id')
        if not local or self._user_stop_requested():
            return None
        with self.state.cv:
            if successor := self.preparation_compat_reissues.get(job):
                return successor
            old = self.preparation_pending.get(job)
            if not old or old['approved'] is not True or not preparation_adapter_mismatch(old, {local}):
                return None
            request = deepcopy(old['request'])
        spec = request['preparation']
        if (spec['provider'] != 'HCHAIN_SCOPED' or spec.get('required_adapter_commit')
                or spec.get('reissued_preparation') or spec.get('dry_check_only')):
            return None
        configured = self._configured_preparation_profile(local)
        signal_runner = spec['stage'] == 'signal' and '--spectral-signals' in spec['command']
        option = configured.get('common_signal_adapter' if signal_runner else 'common_preparation_adapter') or {}
        manifest = option.get('preparation_adapter_manifest') or {}
        versions = stage_versions(manifest.get('output_versions', {}), spec['stage'])
        required = (spec.get('required_adapter_files') or {}).keys()
        files = manifest.get('files') or {}
        if not versions or not required <= files.keys():
            return None
        current_files = {name:files[name] for name in required}
        if current_files == spec.get('required_adapter_files') and versions == spec.get('output_versions'):
            return None  # a fresh probe of the current request can clear the old observation
        spec['required_adapter_files'] = current_files
        spec['output_versions'] = versions
        spec['reissued_preparation'] = [dict(job_id=job, attempt_id=None, reason='OBSOLETE_SCIENCE_CAPABILITY')]
        spec.pop('scientific_job_sha256', None)
        request.pop('request_id', None)
        try:
            selected = select_preparation_profile(configured, request)
            check_required_adapter(spec, selected.get('preparation_adapter_manifest'), configured)
            request = normalize_preparation_request(request, source_manifest=self.source_manifest)
        except (OSError, ValueError):
            return None
        successor = request['request_id']
        decision = dict(request_sha256=digest(request), eligible_host_ids=[], host_fingerprints={},
                        execution_profiles={}, reasons=['PREPARATION_HOST_METADATA_PENDING'])
        new = dict(request=request, budget=old['budget'], approved=old['approved'], contract=old['contract'],
                   decision=decision, reports={}, failures={}, probe_started_epoch=time.time())
        with self.state.cv:
            if (self.preparation_pending.get(job) is not old or self._user_stop_requested()
                    or not preparation_adapter_mismatch(old, {local})):
                return None
            replaced = self.store.replace_held_preparation(job, old, successor, new)
            if not replaced:
                return None
            successor, needs_probe = replaced
            self.preparation_pending.pop(job)
            self.preparation_holds.pop(job, None)
            self.eligibility_holds.pop(job, None)
            self.preparation_compat_reissues[job] = successor
            if needs_probe:
                self.preparation_pending[successor] = new
            getattr(self, 'independent_hchain_preparations', set()).add(successor)
            self.state.cv.notify_all()
        event = 'HCHAIN_PREPARATION_COMPAT_REISSUED' if needs_probe else 'HCHAIN_PREPARATION_ALTERNATIVE'
        self.log(event=event, job=job, successor=successor, stage=spec['stage'])
        return successor

    def _pending_preparation_assignment(self, record, host):
        from .rpe_q3_coordinator import digest
        from .rpe_preparation_worker import (
            select_preparation_profile, preparation_profile_core, saved_preparation_adapter_pass)
        request=record['request'];prep=request['preparation']
        request_sha256=digest(request)
        assignment=dict(job_id=request['request_id'],request=request,request_sha256=request_sha256,
            source_manifest=prep['source'],input_hashes=prep.get('input_hashes',[]),prefix_key='preparation:'+request_sha256)
        configured = self._configured_preparation_profile(host)
        profile=preparation_profile_core(select_preparation_profile(
            configured, assignment, artifact_cache=getattr(self, 'artifact_cache', None)))
        if any(all(profile.get(k) == v for k,v in option.items())
               for option in configured.get('previous_common_preparation_adapters', ())):
            # A prior PASS is optional, retained only for compatibility with
            # an older worker. It is not needed to select the exact adapter.
            prior = saved_preparation_adapter_pass(configured, record, host)
            if prior is not None:
                assignment['prior_preparation_pass'] = prior
            key = (assignment['job_id'], host, request_sha256)
            seen = getattr(self, '_historical_preparation_selections', None)
            if seen is None:
                seen = self._historical_preparation_selections = set()
            if key not in seen:
                seen.add(key)
                self.log(event='PREPARATION_HISTORICAL_ADAPTER_SELECTED', job=assignment['job_id'], host_id=host,
                         adapter_root=profile['preparation_adapter_root'],
                         adapter_commit=profile['preparation_adapter_manifest']['commit'],
                         reason=('EXACT_SAVED_PASS_REQUIRES_CURRENT_FINGERPRINT' if prior else
                                 'EXACT_HISTORICAL_CAPABILITY_REQUIRES_CURRENT_FINGERPRINT'))
        assignment.update(host_execution_profile=profile,host_execution_profile_sha256=digest(profile))
        reference = self._task_release(request, host)
        if reference is not None:
            assignment['required_release'] = reference
        return assignment

    def _preparation_probe_targets(self):
        """Hosts whose current participation may resolve pending readiness.

        Busy hosts remain targets: a free execution slot is not required for a
        metadata probe. An optional paused, absent or stale host cannot turn
        established failures on participating hosts into a participation wait.
        """
        policy,error=self._host_admission_policy()
        targets=set()
        for host in self.distributed.get('preparation_profiles')or{}:
            admission=self._host_admission(host,policy,error)
            observed=self.hosts.get(host)
            if not admission['accepting']or admission['max_slots']==0:continue
            if observed is not None and observed.get('accepting_new_jobs')is False:continue
            if admission['optional'] and (observed is None or
                    not self._offer_fresh(host)):continue
            targets.add(host)
        return targets

    def _preparation_probe_hold(self, record):
        targets={host for host in self._preparation_probe_targets()
                 if self._host_supports_stage(host,record['request'])}
        if targets.intersection(record['decision']['eligible_host_ids']):return None
        if targets and not targets.issubset(record.get('failures',{})):return None
        reasons = deepcopy(record.get('failures', {}))
        request = record['request']
        policy, error = self._host_admission_policy()
        manager = self.pbs_manager
        for host in (self.distributed.get('preparation_profiles') or {}):
            if host in targets or host in reasons:
                continue
            admission = self._host_admission(host, policy, error)
            if not self._host_supports_stage(host, request):
                reasons[host] = 'STAGE_OR_PROVIDER_NOT_CONFIGURED'
            elif not admission['accepting'] or admission['max_slots'] == 0:
                reasons[host] = 'HOST_ADMISSION_HOLD'
            elif manager is not None and host in manager.configured:
                from .rpe_pbs import task_estimate
                if not (task_estimate(request, manager.settings, host) or 0) > 0:
                    reasons[host] = 'PBS_WALLTIME_ESTIMATE_UNAVAILABLE'
                    continue
                try:
                    self._pending_preparation_assignment(record, host)
                except (OSError, KeyError, ValueError, TypeError) as exc:
                    reasons[host] = str(exc)
                    continue
                # PBS may have to acquire a worker just to check this request.
                # Keep only this candidate's lane waiting for a bounded period.
                started = record.get('probe_started_epoch', 0)
                if 0 <= time.time() - started < manager.preparation_readiness_wait_seconds(host):
                    return None
                reasons[host] = 'PBS_PREPARATION_READINESS_WAIT_EXPIRED'
            else:
                offer = self.hosts.get(host, {})
                storage = (offer.get('resource_report') or {}).get('storage') or {}
                reason = storage.get('reason')
                # A missing usage measurement suspends new claims. Keep watching
                # this preparation while a participating worker refreshes it.
                if ((request['preparation'].get('provider') == 'HCHAIN_SCOPED'
                         or self._independent_local_host(host))
                        and offer.get('accepting_new_jobs') is False
                        and reason in (None, 'STORAGE_MEASUREMENT_PENDING', 'STORAGE_USAGE_UNAVAILABLE')
                        and (not admission['optional'] or self._offer_fresh(host))):
                    return None
                reasons[host] = reason or 'HOST_HAS_NO_FRESH_ACCEPTING_OFFER'
        reason = 'ALL_PARTICIPATING_PREPARATION_HOSTS_FAIL_OR_UNCHECKED' if targets else 'NO_PARTICIPATING_PREPARATION_HOST'
        if preparation_adapter_mismatch(record, targets):
            reason = 'PREPARATION_ADAPTER_CAPABILITY_MISMATCH'
        return dict(status='HOST_ELIGIBILITY_HOLD', reason=reason,
            host_reasons=reasons,probe_host_ids=sorted(targets))

    def _pending_preparation_challenges(self, host, free_slots, *, fingerprints=None, inflight=None,
                                        refresh_due=None, advisory=False, max_challenges=None):
        if host not in self._preparation_probe_targets():return []
        pending = self.preparation_pending
        size = len(pending)
        if not size:
            self.preparation_probe_offsets.pop(host, None)
            self._probe_requirement_keys = {}
            return []
        start = self.preparation_probe_offsets.get(host, 0) % size
        # Fill the current offer. Even a busy host can check the next request
        # in advance. Scan just enough compact state rows to fill the window.
        target = max(1, free_slots)
        profile = self.distributed.get('local_worker') or {}
        if host == 'local' and profile.get('parallel_hchain_readiness') is True:
            from .rpe_q3_resources import preparation_readiness_limit
            offer = self.hosts.get(host, {}).get('resource_report') or {}
            target = preparation_readiness_limit(profile, offer)
        if max_challenges is not None:
            target = min(target, max_challenges)
        if target < 1:
            return []
        challenges, changed, examined = [], set(), 0
        feedback = getattr(getattr(self, 'state', None), 'queue_feedback', {}).get(host, {})
        preferred = list(islice((job for job in feedback.get('audit_prefetch_jobs', ()) if job in pending), target))
        def fallback():
            # Snapshot keys only if the explicit demand did not fill the
            # window. A removed readiness record may disappear meanwhile.
            ids = list(pending)
            for job in chain(islice(ids, start, None), islice(ids, start)):
                yield job, False
        # A full rotation that found no challenge read every pending state
        # and returned nothing; the next poll repeated it (H4 2026-12-12:
        # about 22 empty scans a minute, up to 8.5 MB and 6 s each, while
        # claims waited for the ledger). Skip the rotation for a bounded,
        # growing interval while nothing that can change its answer has
        # changed. Explicit worker demand is still served.
        empty_scans = getattr(self, '_preparation_empty_scans', None)
        if empty_scans is None:
            empty_scans = self._preparation_empty_scans = {}
        # Only the independent local worker can reuse the compact durable
        # states. Keep absent IDs too: their first reservation writes an
        # event. Never cache the per-host scheduling decision.
        native_local = (host == 'local' and profile.get('prefetch_before_poll') is True
                        and self._native_readiness_enabled(host))
        revision = invalid = None
        known = {}
        if native_local and hasattr(self.store, 'queue_invalidations'):
            previous, cached = getattr(self, '_pending_probe_rows', (None, {}))
            try:
                revision, invalid = self.store.queue_invalidations(previous)
            except (OSError, sqlite3.Error):
                invalid = None
        signature = (size, fingerprints or {}, inflight or {}, refresh_due or {}, revision,
                     getattr(self.store, 'preparation_readiness_revision', None),
                     getattr(self, '_priority_revision', 0),
                     getattr(getattr(getattr(self, 'state', None), 'tasks', None), 'queued_revision', None))
        memo = empty_scans.get(host)
        resting = (memo is not None and memo[1] == signature and time.monotonic() < memo[0]
                   and pending.keys() == memo[3])
        if native_local and revision is None:
            resting = False  # No durable invalidation signal for this scan.
        if resting and not preferred:
            return []
        if resting:
            def fallback():
                return iter(())
        rotated = chain(((job, True) for job in preferred), fallback())
        prefetched = set()
        batch = max(32, target)
        checked_at = time.time()
        if invalid is not None:
            known = {job: state for job, state in cached.items() if job in pending and job not in invalid}
        retry_at = float('inf')
        # A recorded fixed compile/audit capability rejection cannot turn
        # into a PASS while the selected manifest still lacks the requested
        # bytes. Check the existing predicate once per equivalent requirement
        # in this wave, before spending worker or SQLite lookup slots. Reload
        # the configured profile on the next wave; recovery after a release
        # or profile change still requires an ordinary request-bound probe.
        from .rpe_preparation_worker import (
            select_preparation_profile, check_required_adapter)
        capability_cache = {}
        # Revalidate each distinct capability against the current profile.
        # Keys are interned within a scan. Their identities remain live in
        # previous_keys, so repeat holds need no manifest tuple hashing.
        checked_keys = {}
        previous_keys = getattr(self, '_probe_requirement_keys', {})
        requirement_keys = {}
        configured = None

        def requirement_key(spec):
            required = spec.get('required_adapter_files')
            if (spec.get('provider') != 'HCHAIN_SCOPED' or spec.get('stage') not in ('compile', 'audit')
                    or not isinstance(required, dict) or not required):
                return None
            if not all(isinstance(k, str) and isinstance(v, str) for k, v in required.items()):
                return None
            source_commit = (spec.get('source') or {}).get('commit')
            required_commit = spec.get('required_adapter_commit')
            if not isinstance(source_commit, str) or (required_commit is not None and not isinstance(required_commit, str)):
                return None
            return (spec['stage'], source_commit, 'required_adapter_commit' in spec,
                    required_commit, tuple(sorted(required.items())),
                    json.dumps(spec.get('output_versions'), sort_keys=True, separators=(',', ':')))

        def still_incompatible(job, record, decision, request_sha, failure):
            nonlocal configured
            if not native_local or host in decision.get('eligible_host_ids', ()):
                return False
            old = previous_keys.get(job)
            spec = (record.get('request') or {}).get('preparation') or {}
            if (old is not None and old[0] == request_sha and old[1] is spec
                    and old[3] is failure and isinstance(failure, str)):
                key = old[2]
                if len(requirement_keys) < 16384:
                    requirement_keys[job] = old
                known_result = checked_keys.get(id(key))
                if known_result is not None:
                    return known_result
            else:
                if not preparation_adapter_mismatch(record, {host}):
                    return False
                key = requirement_key(spec)
                if key is None:
                    return False
            if configured is None:
                try:
                    configured = self._configured_preparation_profile(host)
                except (OSError, KeyError, ValueError, TypeError):
                    return False  # Normal probing handles an unavailable profile.
            if key not in capability_cache:
                incompatible = False
                try:
                    selected = select_preparation_profile(configured, {'request': record['request']})
                except (OSError, KeyError, ValueError, TypeError) as error:
                    incompatible = str(error) == 'Historical preparation adapter root missing'
                else:
                    try:
                        check_required_adapter(spec, selected.get('preparation_adapter_manifest'), configured)
                    except ValueError as error:
                        incompatible = str(error) == 'Selected preparation adapter does not provide the requested common capability'
                capability_cache[key] = key, incompatible
            shared_key, incompatible = capability_cache[key]
            checked_keys[id(shared_key)] = incompatible
            if request_sha and job not in requirement_keys and len(requirement_keys) < 16384:
                requirement_keys[job] = (request_sha, spec, shared_key, failure)
            return incompatible

        next_batch = len(preferred) or batch
        while keys := list(islice(rotated, next_batch)):
            next_batch = batch
            before = len(challenges)
            # Only survivors need a state read or a second pass. Keep the
            # rotation position even when a long rejected prefix is skipped.
            group, records = [], {}
            for job, priority in keys:
                if not priority and job in prefetched:
                    continue
                record = pending.get(job)
                if record is None:
                    continue
                if not priority:
                    examined += 1
                decision = record.get('decision') or {}
                request_sha = decision.get('request_sha256')
                if request_sha and inflight and inflight.get(job) == request_sha:
                    continue
                failures = record.get('failures', {})
                if host in failures:
                    if still_incompatible(job, record, decision, request_sha, failures[host]):
                        continue
                    due = record.get('failure_epochs', {}).get(host, 0) + 60
                    if checked_at < due:
                        retry_at = min(retry_at, due)
                        continue
                records[job] = record
                group.append((job, priority, record, examined))
            candidates = records.keys()
            # With both the request-bound native PASS and the exact accepted
            # report, the ordinary loop skips absent and QUEUED rows; it also
            # skips all other states except CANCELLED. For a wide retained
            # prefix, read only those exceptions from the existing covering
            # state index instead of touching thousands of large job rows.
            # Refresh-due audit requests still use the normal state lookup.
            def retained(job):
                record = records[job]
                decision = record.get('decision') or {}
                proof = (fingerprints or {}).get(job)
                sha = decision.get('request_sha256')
                return (isinstance(proof, dict) and sha
                        and proof.get('schema') == 'RPE_PREPARATION_CURRENT_HOST_FINGERPRINT_V1'
                        and proof.get('request_sha256') == sha
                        and host in decision.get('eligible_host_ids', ())
                        and record.get('reports', {}).get(host) == proof
                        and (refresh_due or {}).get(job) != sha)

            proven = {job for job in candidates if retained(job)} if native_local else set()
            # None means the cancellation-only projection was negative.
            # It is useful only while the exact host proof is still present.
            excluded = {job for job in proven if job in known and known[job] is None}
            missing = [job for job in candidates if job not in excluded and known.get(job) is None]
            retained_only = set(missing).intersection(proven)
            if len(retained_only) >= max(32, target):
                missing = [job for job in missing if job not in retained_only]
                cancelled = self.store.cancelled_job_ids(retained_only)
                unchanged = retained_only - cancelled
                excluded.update(unchanged)
                known.update(dict.fromkeys(unchanged))
                # The covering lookup proves only cancellation. Do not
                # infer the actual state of any other retained request.
                known.update((job, (None, 'CANCELLED')) for job in cancelled)
            if missing:
                current = self.store.preparation_states(missing)
                known.update((job, current.get(job, (None, None))) for job in missing)
            states = known
            for job_id, priority, record, position in group:
                if job_id in excluded or (not priority and job_id in prefetched):
                    continue
                # An identical request under an active worker check should
                # leave room for the next candidate to be prepared.
                request_sha = (record.get('decision') or {}).get('request_sha256')
                if request_sha and (inflight or {}).get(job_id) == request_sha:
                    continue
                state = states.get(job_id, (None, None))[1]
                if state not in (None, 'QUEUED', 'CANCELLED'):
                    continue
                if not self._host_supports_stage(host, record['request']):
                    continue
                if (host in record.get('failures', {}) and
                        checked_at - record.get('failure_epochs', {}).get(host, 0) < 60):
                    continue
                # The native publisher can still be committing a checked
                # request. Free the next probe slot for unchecked work.
                fingerprint = (fingerprints or {}).get(job_id)
                if (state is None and self._native_readiness_enabled(host) and isinstance(fingerprint, dict)
                        and fingerprint.get('schema') == 'RPE_PREPARATION_CURRENT_HOST_FINGERPRINT_V1'
                        and fingerprint.get('request_sha256') == request_sha):
                    continue
                # A queued request with the same accepted report doesn't
                # consume the next preparation metadata window again.
                if (state == 'QUEUED' and fingerprints and job_id in fingerprints
                        and host in (record.get('decision') or {}).get('eligible_host_ids', ())
                        and record.get('reports', {}).get(host) == fingerprints[job_id]
                        and not (priority and request_sha and (refresh_due or {}).get(job_id) == request_sha)):
                    continue
                try:
                    challenges.append(self._pending_preparation_assignment(record, host))
                    if priority:
                        prefetched.add(job_id)
                except (OSError,KeyError,ValueError,TypeError) as exc:
                    if advisory:
                        continue  # The normal poll records persistent preparation failures.
                    with self.state.cv:
                        if self.preparation_pending.get(job_id) is not record:
                            continue
                        failure=str(exc)
                        record.setdefault('failure_epochs', {}).setdefault(host, time.time())
                        if record.setdefault('failures',{}).get(host)!=failure:
                            record['failures'][host] = failure
                            record['failure_epochs'][host] = time.time()
                            changed.add(job_id)
                        hold=self._preparation_probe_hold(record)
                        if hold is not None:self.preparation_holds[job_id]=hold
                    continue
                if len(challenges) == target:
                    examined = position
                    break
            if len(challenges) == target:
                break
            if native_local and len(challenges) == before:
                # A large proven/held prefix must not require one SQLite
                # connection per small wave. Grow only compact state reads,
                # not the worker's challenge window or dispatch order.
                batch *= 2
                next_batch = batch
        if changed:
            with self.state.cv:
                self._save_preparation_pending(changed)
        self.preparation_probe_offsets[host] = (start + examined) % size
        if native_local:
            self._probe_requirement_keys = requirement_keys
        if revision is not None:
            self._pending_probe_rows = revision, known
        if not challenges and not resting and examined >= size:
            previous = memo[2] if memo is not None and memo[1] == signature else 0
            delay = min(PREPARATION_EMPTY_SCAN_MAX_SECONDS,
                        max(PREPARATION_EMPTY_SCAN_MIN_SECONDS, 2*previous))
            # Offers contain immutable facts, but the caller can reuse or
            # replace a mapping with a different same-sized set of jobs.
            snapshot = (size, *(dict(items) for items in signature[1:4]), *signature[4:])
            empty_scans[host] = (time.monotonic()+min(delay, retry_at-time.time()), snapshot, delay,
                                 frozenset(pending))
        elif challenges:
            empty_scans.pop(host, None)
        return challenges

    def _check_pending_preparation_reports(self, host, fingerprints, errors, *, native=False):
        from .rpe_q3_coordinator import digest
        from .rpe_preparation_worker import validate_preparation_fingerprint
        if not (fingerprints or errors) or host not in (self.distributed.get('preparation_profiles') or {}):
            return {}
        reports = {}
        # A pure check of the same request, host profile and fingerprint has
        # the same answer. Repeated publications reuse it for this process.
        memo = getattr(self, '_preparation_check_memo', None)
        if memo is None or len(memo) > 4*len(self.preparation_pending) + 1024:
            memo = self._preparation_check_memo = {
                key: value for key, value in (memo or {}).items() if key[0] in self.preparation_pending}
        # Most retained native proofs already have a published task.
        # Read the host profile only for a check that will actually run.
        profile_checked = False
        for job_id in sorted(fingerprints.keys() | errors.keys()):
            record = self.preparation_pending.get(job_id)
            if record is None or not self._host_supports_stage(host, record['request']):
                continue
            try:
                if job_id in errors:
                    raise ValueError(errors[job_id])
                fingerprint = fingerprints[job_id]
                if (native and host not in record.get('failures', {})
                        and fingerprint == record['reports'].get(host)):
                    stage = record['request']['preparation']['stage']
                    task = self.state.tasks.get(self.run_dir/'jobs'/('PREPARATION:'+stage)/job_id)
                    if task is not None and task.status == 'QUEUED':
                        continue  # This exact check already published the queued task.
                if not profile_checked:
                    try:
                        profile_token = digest(self._configured_preparation_profile(host))
                    except (OSError, KeyError, ValueError, TypeError, AttributeError):
                        profile_token = None
                    profile_checked = True
                identity = (record.get('decision') or {}).get('request_sha256'), profile_token
                saved = memo.get((job_id, host))
                if (saved is not None and None not in identity and saved[0] == identity
                        and saved[1] == fingerprint):
                    reports[job_id] = (record, (fingerprint, deepcopy(saved[2]), saved[3]), None)
                    continue
                assignment = self._pending_preparation_assignment(record, host)
                selected = validate_preparation_fingerprint(
                    assignment, self._configured_preparation_profile(host), fingerprint)
                checked = (fingerprint, selected, digest(fingerprint))
                if None not in identity:
                    memo[job_id, host] = (identity, deepcopy(fingerprint), deepcopy(selected), checked[2])
                reports[job_id] = (record, checked, None)
            except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
                reports[job_id] = (record, None, str(exc))
        return reports

    def _schedule_preparation_publication(self, host, errors, *, poll_started):
        """Keep preparation publication off the independent worker's claim RPC."""
        if not self.preparation_pending:
            return
        with self.native_readiness_lock:
            if (self.preparation_publication_closed or self.state.closed or self.state.failure
                    or self.hosts.get(host, {}).get('poll_started') != poll_started):
                return
            for job, error in errors.items():
                if job not in self.preparation_pending:
                    continue
                previous = self.native_readiness.get(job)
                if previous is not None and previous['checked_at'] > poll_started:
                    continue
                self.native_readiness.pop(job, None)
                self.preparation_publication_errors[job] = (poll_started, error)
            if not self.native_readiness and not self.preparation_publication_errors:
                return
            self.preparation_publication_host = host
            if not self.preparation_publication_active:
                self.preparation_publication_active = True
                self.preparation_publication_lane.submit(self._publish_native_preparation)

    def _publish_native_preparation(self):
        while True:
            with self.native_readiness_lock:
                host = self.preparation_publication_host
                self.preparation_publication_host = None
                if host is None:
                    self.preparation_publication_active = False
                    return
                pending_errors = self.preparation_publication_errors
                self.preparation_publication_errors = {}
            started = time.monotonic()
            try:
                if not self.preparation_pending:
                    continue
                facts = self._native_worker_facts()
                fingerprints = {job: proof for job, proof in facts.items()
                                if (record := self.preparation_pending.get(job)) is not None
                                and record['decision']['request_sha256'] == proof['request_sha256']}
                errors = {job: error for job, (seen, error) in pending_errors.items()
                          if started-NATIVE_READINESS_SECONDS < seen and job not in facts}
                if not fingerprints and not errors:
                    continue
                reports = self._check_pending_preparation_reports(host, fingerprints, errors, native=True)
                if not reports:
                    continue
                checked = time.monotonic()

                def report_current(job):
                    # The canonical native proof can be replaced, revoked, or
                    # expire while a history or artifact read is in progress.
                    return self._native_worker_facts((job,)).get(job) == fingerprints.get(job)

                self._refresh_pending_preparation(host, reports, poll_started=None, report_current=report_current)
                self._schedule_live_ready_feedback(host)
                seconds = time.monotonic()-started
                if seconds >= 2:
                    self.log(event='PREPARATION_READINESS_PUBLICATION_TIMING', host_id=host,
                             seconds=seconds, validate_seconds=checked-started, count=len(reports))
            except Exception as error:
                # Fresh proofs remain available for the next poll. The normal
                # queue is still authoritative after an interrupted publication.
                self.log(event='PREPARATION_READINESS_PUBLICATION_FAILED', host_id=host, reason=str(error))

    def _refresh_pending_preparation(self, host, reports, *, poll_started, report_current=None):
        if not reports or host not in self._preparation_probe_targets():
            return

        def batch_current():
            if getattr(self.state,'closed',False) or getattr(self.state,'failure',None):
                return False
            if poll_started is None:
                return not self.preparation_publication_closed
            return self.hosts.get(host, {}).get('poll_started') == poll_started

        def active():
            return batch_current() and not self._user_stop_requested()

        if not active():
            return
        native = report_current is not None and self._native_readiness_enabled(host)
        readiness_rows = getattr(self.store, 'preparation_readiness_rows', self.store.rows_for)

        def current_report(job):
            return (batch_current() and not (self.run_dir/'STOP_REQUESTED.json').exists()
                    and not self._controller_rollover_requested()
                    and self.preparation_pending.get(job) is reports[job][0] and report_current(job))

        def queue_task(job, record):
            return self.state.tasks.get(self.run_dir/'jobs'/('PREPARATION:'+record['request']['preparation']['stage'])/job)

        rows = readiness_rows(reports)
        modified = set()
        ready = []
        for job_id, (record, checked, error) in reports.items():
            old = rows.get(job_id)
            if old is not None and (old['state'] not in ('QUEUED', 'CANCELLED')
                                    or old['detail'].get('prelaunch_recovery') is True):
                continue
            # Identical successful metadata reports do not change a queued
            # reservation. Avoid taking the global lock and DB write per poll.
            if (error is None and checked is not None and old is not None
                    and old['state']=='QUEUED' and old['eligibility']==record['decision']
                    and host not in record.get('failures',{})
                    and record['decision']['host_fingerprints'].get(host)==checked[2]
                    and (not native or queue_task(job_id, record) is not None)):
                continue
            ready.append(job_id)

        def report_pass(job_id, record, changed):
            if changed:
                preparation = record['request']['preparation']
                started = record.get('probe_started_epoch')
                self.log(event='PREPARATION_HOST_READINESS', job=job_id, host_id=host,
                    status='PASS', stage=preparation['stage'], provider=preparation.get('provider'),
                    seconds_since_probe_requested=max(0, time.time()-started) if started else None)

        def report_failure(job_id, record, old, decision, exc):
            failure=str(exc);failures=record.setdefault('failures',{})
            changed=failures.get(host)!=failure;failures[host]=failure
            epochs = record.setdefault('failure_epochs', {})
            if changed or host not in epochs or time.time() - epochs[host] >= 60:
                # Persist actual failures/decisions, not periodic retry telemetry.
                epochs[host] = time.time()
            if host in decision['eligible_host_ids']:
                decision['eligible_host_ids'].remove(host);decision['host_fingerprints'].pop(host,None);decision['execution_profiles'].pop(host,None);changed=True
            decision['reasons']=['NO_MATCHING_PREPARATION_STAGE_HOST']if not decision['eligible_host_ids']else[]
            changed = changed or decision != record['decision']
            record['decision']=decision
            if changed:
                modified.add(job_id)
                self.log(event='PREPARATION_HOST_READINESS',job=job_id,host_id=host,status='UNCHECKED',stage=record['request']['preparation']['stage'],reason=failure)
            if old is not None and old['state']=='QUEUED' and old['eligibility']!=decision:
                updates[job_id] = decision
            hold=self._preparation_probe_hold(record)
            if hold is not None:self.preparation_holds[job_id]=hold

        # A fresh readiness report used to re-enter submit_preparation with
        # this condition already held, implicitly locking the entire old
        # history/CAS lookup. Check each fresh owner outside that condition.
        # The import itself still owns the ordinary lock and SQLite fence.
        def lookup_prior(job_id):
            from .rpe_preparation_queue import normalize_preparation_request
            record, _, _ = reports[job_id]
            request = contract = None
            try:
                request = normalize_preparation_request(record['request'], source_manifest=self.source_manifest)
                if request['request_id'] != job_id:
                    raise ValueError('Pending preparation request identity differs')
                preparation = request['preparation']
                contract = dict(evaluation=deepcopy(record['contract']), dependencies=preparation['dependencies'])

                def current():
                    return (batch_current() and (report_current is None or report_current(job_id))
                            and self.preparation_pending.get(job_id) is record
                            and record['request'] == request and record['contract'] == contract['evaluation'])

                reused = (not preparation.get('dry_check_only') and current()
                          and not self._user_stop_requested() and self.store.attempt_owner(job_id) is None
                          and self._reuse_partition_preparation(request,'PREPARATION:'+preparation['stage'],
                                contract,still_current=current))
                return job_id, (request,contract,bool(reused),None)
            except (OSError,KeyError,ValueError,TypeError) as error:
                return job_id, (request,contract,False,error)

        # Commit fresh H-chain reservations in bounded groups, leaving the queue
        # lock between groups. All existing submit/ownership checks still run.
        prior_seconds = 0.
        prior_checked = prior_reused = 0

        def publish_reservations(reservations, reserved_rows, deferred, *, stopping=False):
            owners = {}
            if native:
                committed_ids = [row['job_id'] for row in reserved_rows if isinstance(row, dict)]
                if committed_ids:
                    # Request files were materialized off-lock. A reservation
                    # may have been retired or acquired before publication.
                    with self.store.bounded_busy_timeout(100):
                        owners = self.store.attempt_owners(committed_ids)
            self.state.metrics['preparation_reservation_batch_items'] += len(reserved_rows)
            self.state.metrics['preparation_reservation_batch_commits'] += 1
            for item, row in zip(reservations, reserved_rows):
                job_id = item['job_id']
                record, old, decision, changed = deferred[job_id]
                if native and isinstance(row, dict):
                    owner = owners.get(job_id)
                    if owner is None or any(row.get(key) != value for key, value in owner.items()):
                        continue
                if stopping:
                    if (row is not None and not isinstance(row, Exception)
                            and row['state'] == 'QUEUED' and row['attempt_id'] is None
                            and self._queue_handoff_reason() is None):
                        reason = ('USER_STOP_REQUESTED' if (self.run_dir/'STOP_REQUESTED.json').exists()
                                  else 'EXECUTOR_FAILURE' if self.state.failure else 'EXECUTOR_CLOSE')
                        self.store.cancel(item['method'], job_id, cancellation=dict(reason=reason))
                    continue
                if native and (self.preparation_pending.get(job_id) is not record
                               or record['decision'] is not decision or not report_current(job_id)):
                    # A committed reservation is still unowned. The next
                    # valid proof may publish it, without reserving it again.
                    continue
                if isinstance(row, Exception):
                    report_failure(job_id, record, old, decision, row)
                    continue
                try:
                    self._publish_preparation_reservation(item, row, request_saved=native and row is not None)
                    report_pass(job_id, record, changed)
                except (OSError, KeyError, ValueError, TypeError) as exc:
                    report_failure(job_id, record, old, decision, exc)
            self.state.cv.notify_all()

        for offset in range(0, len(ready), 16):
            group = ready[offset:offset+16]
            # Do not start another I/O group for a superseded poll or STOP.
            if not active():
                break
            prior = {}
            if getattr(self,'prior_run_dirs',()):
                fresh = [job_id for job_id in group if rows.get(job_id) is None
                         and reports[job_id][1] is not None and reports[job_id][2] is None]
                began = time.monotonic()
                if len(fresh)>1 and self._independent_local_host(host):
                    # Bounded NFS metadata/CAS overlap, not a scientific pool.
                    # Reused results need no new budget. New reservations
                    # below still commit in the original report order.
                    with ThreadPoolExecutor(max_workers=min(4,len(fresh)), thread_name_prefix='pbs-prep-reuse') as pool:
                        prior = dict(pool.map(lookup_prior,fresh))
                else:
                    prior = dict(map(lookup_prior,fresh))
                prior_seconds += time.monotonic()-began
                prior_checked += len(fresh)
                prior_reused += sum(value[2] for value in prior.values())
            # The native lane rechecks ownership at submit/commit. Read this
            # advisory batch before taking the lock needed by ordinary polls.
            if native:
                current_rows = readiness_rows(group)
            submissions = []
            with self._defer_progress(), self._rpc_queue_lock(
                    'preparation_readiness', host, phase='publish_batch'):
                if not active():
                    break
                if not native:
                    current_rows = readiness_rows(group)
                reservations = []
                updates = {}
                deferred = {}
                for job_id in group:
                    record, checked, error = reports[job_id]
                    if (self.preparation_pending.get(job_id) is not record
                            or (report_current is not None and not report_current(job_id))):
                        continue
                    old = current_rows.get(job_id)
                    reused = False
                    if job_id in prior:
                        request,contract,reused,lookup_error = prior[job_id]
                        if contract is not None and (record['request']!=request or record['contract']!=contract['evaluation']):
                            continue  # report/preflight no longer names the current request
                        if lookup_error is not None:
                            error=lookup_error
                    if old is not None and ((old['state'] not in ('QUEUED', 'CANCELLED')
                                            and not (reused and old['state']=='ACCEPTED'))
                                            or old['detail'].get('prelaunch_recovery') is True):
                        continue
                    if (native and (task := queue_task(job_id, record)) is not None
                            and task.status not in ('QUEUED', 'CANCELLED')):
                        continue
                    decision=deepcopy(record['decision']);changed=False
                    try:
                        if error is not None:
                            raise ValueError(error)
                        fingerprint,selected,current=checked
                        changed=decision['host_fingerprints'].get(host)!=current
                        if host not in decision['eligible_host_ids']:decision['eligible_host_ids'].append(host);changed=True
                        decision['host_fingerprints'][host]=current;decision['execution_profiles'][host]=selected
                        if host in record.setdefault('failures',{}):record['failures'].pop(host);changed=True
                        record.setdefault('failure_epochs', {}).pop(host, None)
                        record['reports'][host]=fingerprint
                        decision['reasons']=[]
                        record['decision']=decision
                        if changed:
                            modified.add(job_id)
                        self.preparation_holds.pop(job_id,None)
                        if old is None or old['state']=='CANCELLED':
                            if native:
                                submissions.append((job_id, record, old, decision, changed))
                                continue
                            count = len(reservations)
                            self.submit_preparation(record['request'],budget=record['budget'],approved=record['approved'],
                                contract=record['contract'],eligibility=decision,_reservation_batch=reservations,
                                _partition_reuse_checked=True)
                            if len(reservations) != count:
                                deferred[job_id] = (record, old, decision, changed)
                                continue
                        elif old['state']=='QUEUED':
                            if old['eligibility']!=decision:
                                updates[job_id] = decision
                            if native and queue_task(job_id, record) is None:
                                # Recover a durable reservation whose proof
                                # changed before in-memory publication.
                                submissions.append((job_id, record, old, decision, changed))
                                continue
                        report_pass(job_id, record, changed)
                    except (OSError,KeyError,ValueError,TypeError) as exc:
                        report_failure(job_id, record, old, decision, exc)
                if not native and reservations and not self._user_stop_requested():
                    reserved_rows = self.store.reserve_many(reservations)
                    publish_reservations(reservations, reserved_rows, deferred)
                if not native and updates:
                    self.store.set_eligibility_many(updates)
            for job_id, record, old, decision, changed in submissions:
                def current(job_id=job_id, record=record, decision=decision):
                    return current_report(job_id) and record['decision'] is decision

                if not current():
                    continue
                try:
                    count = len(reservations)
                    with self._defer_progress():
                        self.submit_preparation(record['request'], budget=record['budget'], approved=record['approved'],
                            contract=record['contract'], eligibility=decision, _reservation_batch=reservations,
                            _partition_reuse_checked=True, _readiness_current=current)
                    if len(reservations) != count:
                        deferred[job_id] = (record, old, decision, changed)
                        continue
                    report_pass(job_id, record, changed)
                except (OSError, KeyError, ValueError, TypeError) as exc:
                    with self._defer_progress(), self.state.cv:
                        if current():
                            report_failure(job_id, record, old, decision, exc)
            if native and updates:
                self.store.set_eligibility_many(updates, current=lambda job: current_report(job)
                    and reports[job][0]['decision'] is updates[job], preserve_prelaunch_recovery=True)
            if native and reservations and active():
                # As for independent Q3, the worker only claims published
                # tasks. The exact reservation and budget commit can wait on
                # SQLite without holding the controller's allocation lock.
                def current_reservation(job):
                    record, _, decision, _ = deferred[job]
                    return current_report(job) and record['decision'] is decision

                reserved_rows = self.store.reserve_many(reservations, current=current_reservation)
                for index, row in enumerate(reserved_rows):
                    if row is not None and not isinstance(row, Exception) and row['state'] != 'ACCEPTED':
                        try:
                            self._materialize_task_request(row)
                        except (OSError, ValueError) as error:
                            reserved_rows[index] = error
                with self._defer_progress(), self._rpc_queue_lock(
                        'preparation_readiness', host, phase='publish_reserved'):
                    publish_reservations(reservations, reserved_rows, deferred,
                                         stopping=self._user_stop_requested() or not batch_current())
        if modified:
            if native:
                with self.state.cv:
                    entries = {}
                    for job in modified:
                        record = reports[job][0]
                        saved = record.copy()
                        for key in ('reports', 'failures', 'failure_epochs'):
                            if key in record:
                                saved[key] = record[key].copy()
                        entries[job] = record, saved

                def current_entry(job):
                    record, saved = entries[job]
                    return self.preparation_pending.get(job) is record and record == saved

                self.store.save_preparation_readiness({job: saved for job, (_, saved) in entries.items()},
                                                      current=current_entry)
                with self.state.cv:
                    self.state.cv.notify_all()
            else:
                with self._rpc_queue_lock('preparation_readiness', host, phase='save_pending'):
                    self._save_preparation_pending(modified)
                    self.state.cv.notify_all()
        if prior_seconds>=2:
            self.log(event='PREPARATION_HISTORY_LOOKUP_TIMING',host_id=host,
                     seconds=prior_seconds,checked=prior_checked,reused=prior_reused)

    def _recover_technical_q3(self):
        """Return failed Q3 allocations to the normal dispatch queue."""
        s = self.state
        if not s.approved or self._user_stop_requested() or s.closed or s.failure:
            return
        for row in self.store.technical_q3_candidates():
            job_id, method, attempt = row['job_id'], row['method'], row['attempt_id']
            if method in self.pbs_held_methods:
                continue
            job = self.run_dir/'jobs'/method/job_id
            # Completion staging and publication use this same attempt lock.
            # Never recover an owner while a late result is being installed.
            lock = self.transfer_locks[hash((job_id, attempt)) % len(self.transfer_locks)]
            if not lock.acquire(blocking=False):
                continue
            try:
                with s.cv:
                    if self._user_stop_requested() or s.closed or s.failure:
                        return
                    task = s.tasks.get(job)
                    if task is not None and (task.status == 'RUNNING' or not task.event.is_set()):
                        continue
                # The attempt lock fences late publication. File reads can be
                # slow on PBS storage; unrelated poll and receipt lanes stay open.
                plan = self.store.plan_technical_q3_retry(job_id, attempt, job)
                if plan is None:
                    continue
                from .rpe_q3_recovery import local_collection_pending
                if local_collection_pending(self.run_dir, row):
                    continue
                with s.cv:
                    if self._user_stop_requested() or s.closed or s.failure:
                        return
                    task = s.tasks.get(job)
                    if task is not None and (task.status == 'RUNNING' or not task.event.is_set()):
                        continue
                    if not self.store.commit_technical_q3_retry(plan, s.budgets.get(method), job):
                        continue
                    s.tasks.pop(job, None)
                    self.uncounted.discard(job)
                    s.adopted_jobs.discard(job)
                    s.scaled_completions[method].pop(job, None)
                    s.unmatched_scaled_completions[method].pop(job, None)
                    cid = row['request']['configuration_id']
                    held = self.execution_holds.get(method, {}).get(cid)
                    if held and held.get('job') and Path(held['job']).name == job_id:
                        self.execution_holds[method].pop(cid, None)
                    self._restore_task(self.store.row(job_id), demand=True)
                    self.log(event='Q3_TECHNICAL_REDISPATCH', job=job_id, original_attempt_id=attempt)
                    s.cv.notify_all()
            except (OSError, ValueError, sqlite3.Error) as error:
                self.log(event='Q3_TECHNICAL_RECOVERY_HELD', job=job_id, reason=str(error))
            finally:
                lock.release()
        self._recover_preparation_failures()

    def _preparation_failure_retry_budget(self, row):
        """Use the fixed PBS round's preparation budget, never a new grant."""
        if (row.get('host_id')!='local' or self.run_dir.parent.name!='parts'
                or self.run_dir.parent.parent.name!='independent-search'):
            return None
        try:
            budgets=getattr(self,'_fixed_preparation_retry_budgets',None)
            if budgets is None:
                spec=json.loads((self.run_dir/'ROUND.json').read_bytes())
                budgets=self._fixed_preparation_retry_budgets=spec['executor']['distributed']['preparation']['budgets']
            return budgets[row['request']['preparation']['stage']]
        except (OSError,ValueError,KeyError,TypeError):
            return None

    def _preparation_retry_pending(self, row):
        from .rpe_q3_recovery import interrupted_preparation_candidate
        return bool(row and (row['state']=='ACCEPTED' and row['detail'].get('preparation_retry_reason') is not None
                    or row['state']=='UNKNOWN' and row['detail'].get(AuditPilot.ASSIGNED) is True
                    and row['detail'].get('resource_released') is True and row['detail'].get(AuditPilot.ENDED)
                    and not row['detail'].get('preparation_retry_hold')
                    or interrupted_preparation_candidate(row) and self._preparation_failure_retry_budget(row)=='UNLIMITED'))

    def _live_pressure_budget(self, row):
        if row['method'].startswith('PREPARATION:'):
            return self._preparation_failure_retry_budget(row)
        return self.state.budgets.get(row['method'])

    def _may_interrupt_for_live_memory(self, row):
        if not AuditPilot.request_allows_pressure_stop(row['request'], row.get('contract')):
            return False
        budget = self._live_pressure_budget(dict(row, host_id='local'))
        if row['method'].startswith('PREPARATION:'):
            return budget == 'UNLIMITED'
        return budget in (None, 'UNLIMITED')

    def _recover_live_preparation_pressure(self, summary):
        """Retire one released attempt without waiting for a keeper handoff."""
        from .rpe_q3_recovery import released_memory_preparation, released_memory_preparation_evidence
        from .rpe_q3_worker import supervisor_session_ended

        s = self.state
        if (not released_memory_preparation(summary) or not self._independent_local_host('local')
                or not s.approved or s.failure or s.closed or self._user_stop_requested()):
            return None
        profile = self.distributed['local_worker']
        job_id, attempt = summary['job_id'], summary['attempt_id']
        if not all(isinstance(name,str) and re.fullmatch(r'[A-Za-z0-9_-]+',name) for name in (job_id,attempt)):
            return None
        row = self.store.row(job_id)
        if (not row or not released_memory_preparation(row)
                or any(row[key] != summary[key] for key in AuditPilot.IDENTITY)):
            return None
        budget = self._live_pressure_budget(row)
        if budget != 'UNLIMITED':
            return None  # maintain the fixed live pressure retry contract
        worker = Path(profile['work_dir'])/job_id/attempt
        lock_path = worker/'WORKER_PROCESS.lock'
        job = self.run_dir/'jobs'/row['method']/job_id
        transfer = self.run_dir/'distributed/transfers'/job_id/attempt
        guard = self.transfer_locks[hash((job_id,attempt)) % len(self.transfer_locks)]
        if not guard.acquire(blocking=False):
            return None
        try:
            if (worker.resolve() != worker or lock_path.is_symlink() or not lock_path.is_file()
                    or not supervisor_session_ended(worker)):
                return None
            with lock_path.open('rb') as process_lock:
                fcntl.flock(process_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                verified = released_memory_preparation_evidence(row,worker,job,transfer,profile)
                if verified is None:
                    return None  # saved outcome or incomplete evidence remains with the old owner
                proof, versions = verified
                event = 'PREPARATION_RELEASE_REQUEUED'
                with self._rpc_queue_lock('/v1/state', 'local', phase='released_preparation'):
                    if not s.approved or s.closed or s.failure or self._user_stop_requested():
                        return None
                    if not self.store.requeue_live_memory_task(row,proof,versions,budget,job,event=event):
                        return None
                    task = s.tasks.get(job)
                    if task is not None and task.status == 'RUNNING':
                        transition_task(s,task,'QUEUED')
                        task.started,task.error=False,None
                        s.active -= 1
                    else:
                        s.tasks.pop(job,None)
                        self._restore_task(dict(row,state='QUEUED'),demand=True,request_saved=True)
                    self.uncounted.discard(job)
                    self.preparation_holds.pop(job_id,None)
                    s.cv.notify_all()
                self.log(event=event,job=job_id,attempt_id=attempt,pressure=proof)
                return dict(ok=True, disposition='STATE_OUTSIDE_CURRENT_RUN',
                    retired_attempt=dict({key:row[key] for key in AuditPilot.IDENTITY},host_id='local',event=event))
        except (OSError, KeyError, TypeError, ValueError):
            return None  # NFS/spool/SQLite observations can be retried on the next ordinary poll
        finally:
            guard.release()

    def _recover_released_memory_preparations(self):
        if not self._independent_local_host('local') or self._user_stop_requested():
            return
        cursor = getattr(self, '_memory_preparation_cursor', (0., ''))
        rows = self.store.released_memory_preparation_candidates(cursor)
        for row in rows:
            self._recover_live_preparation_pressure(row)
        self._memory_preparation_cursor = (rows[-1]['enqueued_epoch'],rows[-1]['job_id']) if len(rows) == 64 else (0., '')

    def _recover_local_pressure_audit(self, summary, job, task):
        """Return the exact drained task to the shared queue."""
        state = self.state
        profile = self.distributed.get('local_worker') or {}
        if (summary.get('host_id') != 'local' or self.distributed.get('execution_hosts') != ['local']
                or self.distributed.get('pbs') or not state.approved or state.failure or state.closed
                or self._user_stop_requested()):
            return None
        row = self.store.row(summary['job_id'])
        proof = row['detail'][AuditPilot.ENDED]
        unified = row['detail'].get(AuditPilot.UNIFIED) is True
        if unified and (not AuditPilot.unified_binding(profile) or not self._may_interrupt_for_live_memory(row)):
            return None
        retry_event = (('PREPARATION_RELEASE_REQUEUED' if row['method'].startswith('PREPARATION:')
                        else 'Q3_TECHNICAL_REQUEUED') if unified else AuditPilot.REQUEUE)
        worker = Path(profile['work_dir'])/row['job_id']/row['attempt_id']
        lock = worker/'WORKER_PROCESS.lock'
        from .rpe_q3_worker import read, supervisor_session_ended
        from .rpe_q3_recovery import evidence_version, preparation_output_paths

        def requeue():
            if (worker.resolve() != worker or lock.is_symlink() or not lock.is_file()
                    or not supervisor_session_ended(worker)):
                return False
            with lock.open('rb') as process_lock:
                fcntl.flock(process_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                assignment = worker/'ASSIGNMENT.json'
                receipt = worker/'PROCESS_RETURN.json'
                evidence = (assignment, receipt, worker/'WORKER_STATE.json', worker/'OUTCOME.json',
                            worker/'PREPARATION_RECEIPT.json', job/'OUTCOME.json')
                if proof.get('reason') == AuditPilot.STALLED:
                    outputs = preparation_output_paths(row, worker)
                    evidence += tuple(outputs)
                else:
                    outputs = ()
                if 'provider_memory_failure' in proof:
                    evidence += (worker/AuditPilot.MEMORY_FAILURE_STOP, worker/AuditPilot.BODY_LOG,
                                 worker/AuditPilot.PBS.REQUEST, worker/AuditPilot.PBS.INTERRUPTED)
                if any(path.is_symlink() for path in evidence):
                    return False
                versions = {path: evidence_version(path) for path in evidence}
                assigned = read(assignment)
                status = read(worker/'WORKER_STATE.json')
                process = read(receipt)
                owner = read(worker/'PBS_ATTEMPT_OWNER.json') if (worker/'PBS_ATTEMPT_OWNER.json').is_file() else None
                exit_proof = process.get(AuditPilot.ENDED)
                if 'provider_memory_failure' in proof:
                    exit_proof = AuditPilot.completed_logged_pbs_memory_failure(worker, assigned, profile, owner, process)
                if (not AuditPilot.authorized(profile, assigned, owner=owner)
                        or assigned['request'] != row['request']
                        or any(assigned[key] != row[key] for key in AuditPilot.IDENTITY)
                        or status['state'] != 'UNKNOWN' or status['detail'].get(AuditPilot.ENDED) != proof
                        or exit_proof != proof or process.get('signal') not in (15, 9)
                        or any(path.exists() for path in outputs)
                        or (unified and proof.get('pbs_job_id') != owner.get('pbs_job_id'))
                        or (job/'OUTCOME.json').exists()
                        or ((worker/'OUTCOME.json').is_file() and (unified
                            or read(worker/'OUTCOME.json').get('status') == 'PREPARATION_COMPLETE'))
                        or ((worker/'PREPARATION_RECEIPT.json').is_file() and read(worker/'PREPARATION_RECEIPT.json').get('returncode') == 0)
                        or self._user_stop_requested()):
                    return False
                if unified:
                    return self.store.requeue_live_memory_task(row, proof, versions,
                        self._live_pressure_budget(row), job, event=retry_event)
                budget = self.distributed['preparation']['budgets']['audit']
                return self.store.requeue_local_pressure_audit(row, proof, versions, budget, job)

        try:
            requeued = requeue()
        except BlockingIOError:
            raise  # the worker sends this report again after the owner drains
        except (OSError, KeyError, ValueError) as error:
            self.log(event='LOCAL_AUDIT_PRESSURE_EVIDENCE_HELD',job=row['job_id'],reason=str(error))
            requeued = False
        if not requeued:
            self.store.hold_preparation_failure_retry(row['job_id'],row['attempt_id'],'LOCAL_AUDIT_PRESSURE_EVIDENCE_HELD')
            state.cv.notify_all()
            return None
        if task is not None and task.status == 'RUNNING':
            transition_task(state,task,'QUEUED')
            task.started,task.error=False,None
            state.active -= 1
        else:
            state.tasks.pop(job,None)
            self._restore_task(self.store.row(row['job_id']),demand=True)
        self.uncounted.discard(job)
        self.preparation_holds.pop(row['job_id'],None)
        state.cv.notify_all()
        self.log(event=retry_event,job=row['job_id'],attempt_id=row['attempt_id'],pressure=proof)
        return dict(ok=True, disposition='STATE_OUTSIDE_CURRENT_RUN',
                    retired_attempt=dict({key:row[key] for key in AuditPilot.IDENTITY},host_id='local',event=retry_event))

    def _recover_preparation_failures(self):
        """Requeue only drained, acknowledged, typed provider failures."""
        if self.run_dir.parent.name!='parts' or self.run_dir.parent.parent.name!='independent-search':return
        import fcntl
        from .rpe_q3_recovery import (read, preparation_failure_retry_reason, evidence_version,
                                    potential_scientific_evidence, IDENTITY,
                                    interrupted_preparation_candidate, live_interrupted_preparation_proof,
                                    preparation_output_paths)
        from .rpe_q3_store import digest
        from .rpe_worker_storage import filesystem_clock
        s=self.state
        for row in self.store.pending_preparation_failure_retries():
            if self._user_stop_requested() or s.closed or s.failure or not s.approved:
                return
            job_id,method,attempt=(row[k] for k in ('job_id','method','attempt_id'))
            job=self.run_dir/'jobs'/method/job_id
            lock=self.transfer_locks[hash((job_id,attempt))%len(self.transfer_locks)]
            if not lock.acquire(blocking=False):continue
            try:
                def hold(reason):
                    with s.cv:
                        if self.store.hold_preparation_failure_retry(job_id,attempt,reason):
                            self.log(event='PREPARATION_RETRY_HELD',job=job_id,reason=reason)
                            s.cv.notify_all()
                budget=self._preparation_failure_retry_budget(row)
                if budget!='UNLIMITED':
                    hold('FIXED_PREPARATION_BUDGET_NOT_UNLIMITED');continue
                worker=self.run_dir/'worker'/job_id/attempt
                process_lock_path=worker/'WORKER_PROCESS.lock'
                if (worker.resolve()!=worker or not worker.is_dir() or process_lock_path.is_symlink()
                        or not process_lock_path.is_file()):
                    hold('PREPARATION_ATTEMPT_UNAVAILABLE');continue
                interrupted=row['state']=='UNKNOWN'
                if interrupted and not interrupted_preparation_candidate(row):
                    hold('PREPARATION_INTERRUPTION_PROOF_CHANGED');continue
                marker=worker/'WORKER_STATE.json' if interrupted else job/'OUTCOME.json'
                if not marker.is_file():continue  # acceptance may precede publication
                count=self.store.preparation_retry_count(job_id)
                info=marker.stat();clock=filesystem_clock(marker.parent)
                if (clock is None or clock[0]!=info.st_dev or
                        clock[1]-info.st_mtime_ns<min(1800,30*2**min(count,6))*10**9):continue
                with process_lock_path.open('rb') as process_lock:
                    fcntl.flock(process_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    if interrupted:
                        versions={}
                        proof=live_interrupted_preparation_proof(row,worker,job,
                            self.run_dir/'distributed/transfers'/job_id/attempt,versions)
                        if proof is None:
                            hold('PREPARATION_INTERRUPTED_EVIDENCE_NOT_RETRYABLE');continue
                        commit=self.store.commit_interrupted_preparation_retry
                    else:
                        try:paths=preparation_output_paths(row,worker)
                        except (ValueError,KeyError,TypeError):
                            hold('PREPARATION_OUTPUT_SCOPE_INVALID');continue
                        receipts=[job/name for name in ('OUTCOME.json','PREPARATION_RECEIPT.json','PROCESS_RETURN.json')]
                        receipts.extend(worker/name for name in ('OUTCOME.json','PREPARATION_RECEIPT.json','PROCESS_RETURN.json',
                            'WORKER_STATE.json','ASSIGNMENT.json','STOP','STOP.json','PBS_ATTEMPT_STOP_REQUEST.json',
                            'PBS_ATTEMPT_INTERRUPTED.json','RESULT.json'))
                        if any(p.is_symlink() for p in receipts):
                            hold('PREPARATION_RECEIPT_ALIAS');continue
                        versions={p:evidence_version(p) for p in (job,worker,*receipts,*paths)}
                        reason=preparation_failure_retry_reason(row,job)
                        if reason!=row['detail'].get('preparation_retry_reason'):
                            hold('PREPARATION_FAILURE_PROOF_CHANGED');continue
                        state=read(worker/'WORKER_STATE.json') or {}
                        if state.get('state')!='TRANSFERRED':continue  # allow normal acknowledgement/resend
                        assignment=read(worker/'ASSIGNMENT.json') or {}
                        if (any(assignment.get(k)!=row[k] for k in IDENTITY)
                                or assignment.get('host_id')!=row['host_id']
                                or assignment.get('request')!=row['request']
                                or digest(assignment.get('request'))!=row['request_sha256']
                                or read(worker/'OUTCOME.json')!=read(marker)
                                or any(read(worker/name)!=read(job/name) for name in ('PREPARATION_RECEIPT.json','PROCESS_RETURN.json'))
                                or any((worker/name).exists() for name in ('STOP','STOP.json','PBS_ATTEMPT_STOP_REQUEST.json',
                                                                          'PBS_ATTEMPT_INTERRUPTED.json','RESULT.json'))):
                            hold('PREPARATION_ATTEMPT_EVIDENCE_OR_OWNER_CHANGED');continue
                        # The failed manifest is empty; retain uncollected output.
                        if any(path.is_file() or potential_scientific_evidence(path) for path in paths):
                            hold('PREPARATION_UNCOLLECTED_EVIDENCE');continue
                        proof=dict(reason=reason,scientific_execution_started=True,operator_stop=False,
                                   **{k:row[k] for k in IDENTITY})
                        commit=self.store.commit_preparation_failure_retry
                    with s.cv:
                        if self._user_stop_requested() or s.closed or s.failure:return
                        task=s.tasks.get(job)
                        if task is not None and (task.status=='RUNNING' or not task.event.is_set()):continue
                        if not commit((row,proof,count,versions),budget,job):continue
                        s.tasks.pop(job,None);self.uncounted.discard(job)
                        self.preparation_holds.pop(job_id,None)
                        self._restore_task(self.store.row(job_id),demand=True)
                        self.log(event='PREPARATION_TECHNICAL_REDISPATCH',job=job_id,original_attempt_id=attempt,
                                 reason=proof.get('exit_reason',proof['reason']))
                        s.cv.notify_all()
            except BlockingIOError:
                continue
            except (OSError,ValueError,KeyError,TypeError,sqlite3.Error) as error:
                self.log(event='PREPARATION_RETRY_DEFERRED',job=job_id,reason=str(error))
            finally:lock.release()

    def _schedule_local_technical_q3_recovery(self):
        """One independent scan; ordinary local claims need not await it."""
        s = self.state
        if not s.cv.acquire(blocking=False):
            return  # The next poll can schedule the still-pending scan.
        try:
            if s.closed or s.failure:
                return
            future = getattr(s, 'technical_q3_recovery_future', None)
            if future is not None and not future.done():
                return
            if time.monotonic() < getattr(s, 'technical_q3_scan_after', 0):
                return
            s.technical_q3_scan_after = time.monotonic()+5
            pool = getattr(s, 'technical_q3_recovery_pool', None)
            if pool is None:
                pool = s.technical_q3_recovery_pool = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix='rpe-local-q3-recovery')
            s.technical_q3_recovery_future = pool.submit(self._run_local_technical_q3_recovery)
        finally:
            s.cv.release()

    def _technical_q3_scan_done(self, began):
        """Keep the full technical-candidate scan to about a tenth of the time.

        On a large shared-filesystem queue one scan reads every accepted Q3
        record (hundreds of MB, several seconds); repeating it every 5 s kept
        a controller reading its queue continuously (2026-12-10 H2/H4).
        """
        elapsed = time.monotonic()-began
        s = self.state
        s.technical_q3_scan_after = max(getattr(s, 'technical_q3_scan_after', 0),
                                        time.monotonic()+min(300., max(5., 9*elapsed)))

    def _run_local_technical_q3_recovery(self):
        began = time.monotonic()
        try:
            self._recover_released_memory_preparations()
            self._recover_technical_q3()
        except Exception as error:
            # A scan-level failure is retryable on a later ordinary poll;
            # it neither grants a new owner nor blocks unrelated dispatch.
            self.log(event='Q3_TECHNICAL_RECOVERY_SCAN_FAILED', reason=str(error))
        finally:
            self._technical_q3_scan_done(began)

    def _local_prelaunch_challenges(self, host, slots):
        # Read only the last completed discovery. Do not wait for a ledger
        # scan or acquire the controller condition on this path.
        with self.native_readiness_lock:
            future = self.prelaunch_recovery_future
            if future is not None and future.done():
                self.prelaunch_recovery_snapshot = future.result()
                self.prelaunch_recovery_future = None
            checked_at, challenges = self.prelaunch_recovery_snapshot
            now = time.monotonic()
            if (self.prelaunch_recovery_future is None and now >= checked_at + self.prelaunch_recovery_interval
                    and not self.state.closed and not self.state.failure):
                self.prelaunch_recovery_future = self.prelaunch_recovery_lane.submit(
                    self._scan_local_prelaunch, host, slots)
            return challenges[:slots] if now < checked_at + NATIVE_READINESS_SECONDS else []

    def _scan_local_prelaunch(self, host, slots):
        started = time.monotonic()
        redispatches = self.prelaunch_redispatches
        try:
            challenges = self._prelaunch_recovery_challenges(host, slots, None)
        except Exception as error:
            self.log(event='PRELAUNCH_RECOVERY_SCAN_FAILED', host_id=host, reason=str(error))
            challenges = []
        finished = time.monotonic()
        with self.native_readiness_lock:
            if challenges or self.prelaunch_redispatches != redispatches:
                self.prelaunch_recovery_interval = PRELAUNCH_RECOVERY_SECONDS
            else:
                # Rows that were already found ineligible stay so until a new
                # rejection or a changed host proof arrives; a changed proof
                # is still seen within PRELAUNCH_RECOVERY_MAX_SECONDS.
                self.prelaunch_recovery_interval = min(PRELAUNCH_RECOVERY_MAX_SECONDS,
                                                       2*self.prelaunch_recovery_interval)
        if finished-started >= 1.:
            self.log(event='PRELAUNCH_RECOVERY_SCAN_TIMING', host_id=host,
                     seconds=finished-started, challenges=len(challenges))
        return finished, challenges

    def _prelaunch_recovery_challenges(self, host, slots, fingerprints):
        """Use normal host checks and keep an ended attempt's reservation."""
        from .rpe_q3_coordinator import atomic_json, digest
        from .rpe_preparation_worker import validate_preparation_fingerprint

        challenges = []
        if (not self.state.approved or self.state.closed or self.state.failure
                or self._user_stop_requested()):
            return challenges
        for row in self.store.prelaunch_rejections():
            if row['method'] in self.pbs_held_methods:
                continue
            if self._user_stop_requested() or self.state.failure or self.state.closed:
                break
            job_id, request = row['job_id'], row['request']
            facts = (self._native_worker_facts({job_id}).get(job_id) if fingerprints is None
                     else fingerprints.get(job_id))
            if fingerprints is None and facts is not None and facts['request_sha256'] != row['request_sha256']:
                facts = None
            if facts is None and len(challenges) >= slots:
                continue
            if not self._host_supports_stage(host, request) or not self._fits_host_walltime(host, request):
                continue
            job = self.run_dir/'jobs'/row['method']/job_id
            if (job/'OUTCOME.json').exists() or (job/'PROCESS_RETURN.json').exists():
                continue
            transfer = self.run_dir/'distributed'/'transfers'/job_id/row['attempt_id']
            if (transfer/'OUTCOME.json').exists() or (transfer/'PROCESS_RETURN.json').exists():
                continue
            prep = self._preparation_request(request)
            try:
                if prep:
                    assignment = self._pending_preparation_assignment(dict(request=request), host)
                    decision = dict(request_sha256=row['request_sha256'], eligible_host_ids=[host],
                                    host_fingerprints={}, execution_profiles={})
                    if facts is not None:
                        profile = self._configured_preparation_profile(host)
                        selected = validate_preparation_fingerprint(assignment, profile, facts)
                        decision['host_fingerprints'][host] = digest(facts)
                        decision['execution_profiles'][host] = selected
                else:
                    decision = self._eligibility_for(request, job_id, blocking=False, host=host,
                                                     previous=row['eligibility'], prefetch=True)
                    if not decision or host not in decision['eligible_host_ids']:
                        continue
                    assignment = self._assignment(row, host_id=host, eligibility=decision)
                    assignment.pop('attempt_id', None)
                if facts is None:
                    if len(challenges) < slots:
                        assignment['prelaunch_recovery_probe'] = True
                        challenges.append(assignment)
                    continue
                if (host == row['host_id'] and digest(facts) ==
                        ((row['eligibility'] or {}).get('host_fingerprints') or {}).get(host)):
                    continue
                # A queued fallback still requires a fresh fingerprint at claim.
                decision = dict(decision, eligible_host_ids=[host])
                with self.state.cv:
                    if self._user_stop_requested() or self.state.closed or self.state.failure:
                        break
                    if fingerprints is None and self._native_worker_facts({job_id}).get(job_id) != facts:
                        continue
                    current = self.store.attempt_owner(job_id)
                    if (current is None or current['attempt_id'] != row['attempt_id']
                            or current['state'] != 'UNKNOWN'):
                        continue
                    launch = job/'LAUNCH.json'
                    if launch.is_file():
                        history = job/'attempt-history'/row['attempt_id']/'LAUNCH.json'
                        if not history.is_file():
                            history.parent.mkdir(parents=True, exist_ok=True)
                            atomic_json(history, json.loads(launch.read_bytes()))
                    if not self.store.requeue_prelaunch(job_id, row['attempt_id'], host, decision, facts):
                        continue
                    original = self.state.tasks.get(job)
                    demand = prep is not None or (original is not None and original.demand)
                    self.state.tasks.pop(job, None)
                    self._restore_task(self.store.row(job_id), demand=demand)
                    self.preparation_holds.pop(job_id, None)
                    self.eligibility_holds.pop(job_id, None)
                    self.prelaunch_redispatches += 1
                    self.log(event='PRELAUNCH_REDISPATCH', job=job_id, host_id=host,
                             original_host_id=row['host_id'], original_attempt_id=row['attempt_id'])
                    self.state.cv.notify_all()
                slots -= 1
                if not slots:
                    break
            except (OSError, KeyError, ValueError, TypeError, subprocess.SubprocessError):
                # Leave the same attempt available for safe re-observation.
                continue
        return challenges

    def _reuse_partition_preparation(self, request, method, contract, *, still_current=None):
        """Use the normal exact preparation identity; never adopt mismatched input."""
        job_id = request['request_id']
        for base in self.prior_run_dirs:
            if still_current is not None and not still_current():
                return False
            if base.name != 'offline-history' and not (base/'parts').is_dir():
                continue
            directory = base/'jobs'/method.replace(':','-')/job_id
            if not (directory/'ORIGIN.json').is_file():
                continue
            publishing = False
            try:
                documents = {name: (directory/name).read_bytes() for name in
                             ('REQUEST.json','PROCESS_RETURN.json','ORIGIN.json','OUTCOME.json')}
                saved, receipt, origin, outcome = map(json.loads, documents.values())
                if saved != request or origin.get('contract') != contract:
                    continue
                from .rpe_q3_store import digest as stored_digest
                if (origin.get('request_sha256') != stored_digest(request)
                        or outcome.get('request_sha256') != stored_digest(request)
                        or outcome.get('request_id') != job_id or outcome.get('status') != 'PREPARATION_COMPLETE'
                        or receipt.get('returncode') != 0 or receipt.get('signal') is not None):
                    continue
                missing = self.artifact_cache.missing(outcome.get('artifacts',{}).values())
                if missing and origin.get('part'):
                    raw = base/'parts'/origin['part']/'distributed'/'artifacts'
                    for sha in missing:
                        path = raw/sha[:2]/sha
                        if path.is_file():
                            self.artifact_cache.put_file(path,sha)
                if self.artifact_cache.missing(outcome.get('artifacts',{}).values()):
                    continue
                import base64
                from .rpe_q3_coordinator import _sync_directory, install_files, publish_staged_files
                from .rpe_q3_worker import safe_id

                target = self.run_dir/'jobs'/method/job_id
                stage = self.run_dir/'distributed'/'transfers'/job_id/safe_id(origin['attempt_id'])
                if any(target.glob('STOP*.json')) or any((target/name).exists() and
                        (target/name).read_bytes() != raw for name, raw in documents.items()):
                    continue
                install_files(stage, {name: base64.b64encode(raw) for name, raw in documents.items()},
                              include_request=True)
                _sync_directory(stage.parent)
                _sync_directory(stage.parent.parent)
                with self.state.cv:
                    if self._user_stop_requested() or (still_current is not None and not still_current()):
                        return False
                    if not self.store.import_partition_preparation(job_id, method, request, contract, origin, resume=True):
                        return False
                publishing = True
                self.store.sync_ledger()
                publish_staged_files(stage, target, include_request=True)
                with self.state.cv:
                    getattr(self,'preparation_holds',{}).pop(job_id,None)
                    getattr(self,'eligibility_holds',{}).pop(job_id,None)
                    self.state.cv.notify_all()
                self.log(event='PREPARATION_PARTITION_REUSE',job=job_id,origin=origin)
                return True
            except (KeyError,OSError,ValueError,TypeError):
                if publishing:
                    raise
                continue
        return False

    def submit_preparation(self, request, *, budget='UNLIMITED', approved=False, contract=None,
                           eligibility=None, dependencies=(), expected_job_id=None, _reservation_batch=None,
                           _initial_readiness=None, _partition_reuse_checked=False, _readiness_current=None,
                           _screen_ready=None):
        """Reserve one exact preparation, independent of candidate aliases/Q3 budget.

        Signal and compile callers may submit together; dependency-bearing work
        shares the queue and waits for accepted artifacts. This is an execution
        API, not an additional permission system: callers pass their existing
        stage contract's execution allowance and budget.
        """
        from . import rpe_q3_coordinator as Q
        from .rpe_preparation_queue import normalize_preparation_request
        request = normalize_preparation_request(request,source_manifest=self.source_manifest,dependencies=dependencies)
        preparation = request['preparation']
        optional = bool(preparation.get('optional_price_validation') or preparation.get('comparison_of'))
        job_id = request['request_id']
        if expected_job_id is not None and job_id != expected_job_id:
            from .pr_candidate_completion import Held
            raise Held('PREPARATION_REQUEST_MISMATCH:'+expected_job_id+':'+job_id)
        if expected_job_id is None and (successor := getattr(self, 'preparation_compat_reissues', {}).get(job_id)):
            return successor
        method = 'PREPARATION:'+preparation['stage']
        task_contract = dict(evaluation=deepcopy(contract),dependencies=preparation['dependencies'])
        if expected_job_id is None and preparation.get('scientific_job_sha256'):
            if owner := self.store.preparation_science_owner(request, task_contract):
                return owner
        # The ordinary graph registration has no queue lock here. Filesystem
        # lookup, artifact validation and staging do not block worker polls.
        if (not _partition_reuse_checked and self.prior_run_dirs and not preparation.get('dry_check_only')
                and not self._user_stop_requested() and self.store.attempt_owner(job_id) is None
                and self._reuse_partition_preparation(request,method,task_contract)):
            return job_id
        # Write this reservation's progress records after the shared lock
        # is released: each record may read a launch marker and appends to
        # the shared-filesystem progress log.
        with self._defer_progress(), self.state.cv:
            if _screen_ready is not None and not _screen_ready():
                return None
            if _readiness_current is not None and not _readiness_current():
                return job_id
            if self._user_stop_requested():
                self.preparation_holds[job_id]=dict(status='PREPARATION_HOLD',reason='USER_REQUESTED_STOP')
                return job_id
            if preparation.get('dry_check_only')is True:
                self.preparation_holds[job_id]=dict(status='PREPARATION_HOLD',reason='INSPECTION_ONLY_REQUEST_NOT_EXECUTABLE')
                self.log(event='PREPARATION_HOLD',job=job_id,stage=preparation['stage'],reason='INSPECTION_ONLY_REQUEST_NOT_EXECUTABLE')
                return job_id
            row = self.store.row(job_id)
            if _readiness_current is not None and row and row['detail'].get('prelaunch_recovery') is True:
                return job_id
            if row is None:
                prior = getattr(self, 'prior_pbs_failed_job_ids', {}).get(job_id)
                if prior is not None and Q.digest(request)!=prior['request_sha256']:
                    raise ValueError('Retired PBS preparation request identity differs')
                keys = getattr(self, 'prior_pbs_failed_signal_keys', {})
                if prior is None and keys:
                    key = max_width_signal_key(request)
                    prior = keys.get(key[1:]) if key is not None else None
                if prior is not None:
                    self.preparation_holds[job_id] = dict(status='PREPARATION_HOLD',
                        reason='PRIOR_PBS_PREPARATION_FAILED_NO_AUTOMATIC_RETRY', original_job_id=prior['job_id'],
                        original_attempt_id=prior['attempt_id'])
                    return job_id
            if (row is None or row.get('attempt_id') is None or
                    row['state'] == 'ACCEPTED' and row.get('adopted_epoch') is None):
                owner = max_width_signal_owner(self.store, request)
                if owner is not None and owner['job_id'] != job_id:
                    if row is not None and row['state'] == 'QUEUED':
                        task = self.state.tasks.get(self.run_dir/'jobs'/method/job_id)
                        cancellation=dict(reason='PREPARATION_REUSE_NUMERICAL_OWNER',original_job=owner['job_id'])
                        if task is not None and task.status == 'QUEUED':
                            self._cancel(task,cancellation=cancellation)
                        else:
                            self.store.cancel(method, job_id,cancellation=cancellation)
                    self.discard_pending_preparation(job_id)
                    self.log(event='PREPARATION_REUSE_NUMERICAL_OWNER', job=job_id,
                             original_job=owner['job_id'], stage=preparation['stage'])
                    return owner['job_id']
                key = max_width_signal_key(request)
                if owner is None and key is not None:
                    # Readiness itself owns no execution, but keep only one
                    # complete request while parallel worker preflights finish.
                    pending = [other for other, record in self.preparation_pending.items()
                               if other != job_id and max_width_signal_key(record['request']) == key
                               and not max_width_signal_missing_frozen_input(record['request'])
                               and (record['request']['preparation'].get('supersedes_preparation') or {}) ==
                                   (preparation.get('supersedes_preparation') or {})]
                    chosen = min([job_id, *pending]) if job_id in self.preparation_pending else min(pending, default=job_id)
                    if chosen != job_id:
                        self.discard_pending_preparation(job_id)
                        return chosen
            if (max_width_signal_missing_frozen_input(request)
                    and (row is None or row['state'] in ('QUEUED','CANCELLED') and row.get('attempt_id') is None)):
                from .pr_candidate_completion import PreparationWait
                raise PreparationWait('DISTRIBUTED_PREPARATION_OPERATIONAL_HOLD:DF_SIGNALS:MISSING_FROZEN_REQUEST_LOCATOR:'+job_id)
            if row is not None and (row['request_sha256'] != Q.digest(request) or row['contract'] != task_contract):
                from .pr_candidate_completion import Held
                raise Held('PREPARATION_REQUEST_MISMATCH:'+job_id)
            if row is None or row['state'] == 'CANCELLED':
                if eligibility is None:
                    eligibility = self._preparation_eligibility_for(request, job_id, row=row)
                if not self.store.eligible(request, eligibility):
                    pending = self.preparation_pending.get(job_id)
                    if (approved is True and budget not in (0,) and self.distributed.get('preparation_profiles')
                            and not self.store.artificial(request) and job_id not in self.preparation_pending):
                        empty=dict(request_sha256=Q.digest(request),eligible_host_ids=[],host_fingerprints={},execution_profiles={},reasons=['PREPARATION_HOST_METADATA_PENDING'])
                        pending = dict(request=request,budget=budget,approved=approved,contract=deepcopy(contract),decision=empty,reports={},failures={},probe_started_epoch=time.time())
                        if _initial_readiness is None:
                            self.store.save_preparation_readiness({job_id: pending})
                            self.preparation_pending[job_id] = pending
                        else:
                            pending = _initial_readiness.setdefault(job_id, pending)
                    self.eligibility_holds[job_id] = eligibility
                    self.preparation_holds[job_id] = dict(status='HOST_ELIGIBILITY_HOLD',reason='NO_MATCHING_PREPARATION_STAGE_HOST',host_eligibility=eligibility)
                    hold = self._preparation_probe_hold(pending) if pending is not None else self.preparation_holds[job_id]
                    if hold is None:
                        self.log(event='PREPARATION_PROBE_PENDING',job=job_id,stage=preparation['stage'])
                    else:
                        self.log(event='PREPARATION_HOLD',job=job_id,stage=preparation['stage'],
                            reason=hold['reason'],host_reasons={host:diagnostic_hold_reason(value)
                                for host,value in hold.get('host_reasons', {}).items()})
                    return job_id
                item = dict(method=method, job_id=job_id, request=request, budget=budget, approved=approved,
                            contract=task_contract, eligibility=eligibility)
                # H-chain preparation has one exact owner per request. Keep
                # max-width numerical alias reservations immediate, since their
                # subsequent owner checks must see each preceding reservation.
                if (_reservation_batch is not None and preparation.get('provider') == 'HCHAIN_SCOPED'
                        and not preparation.get('scientific_job_sha256')
                        and max_width_signal_key(request) is None):
                    _reservation_batch.append(item)
                    return job_id
                row = self.store.row(job_id) if self.store.reserve(**item) else None
                if row is None and expected_job_id is None and preparation.get('scientific_job_sha256'):
                    if owner := self.store.preparation_science_owner(request, task_contract):
                        return owner
                self._publish_preparation_reservation(item, row)
            elif row['state'] != 'ACCEPTED':
                self._restore_task(row, demand=not optional)
            self.state.cv.notify_all()
        return job_id

    def _publish_preparation_reservation(self, item, row, *, request_saved=False):
        """Restore a committed queue row (or preserve its existing budget hold)."""
        job_id, method = item['job_id'], item['method']
        preparation = item['request']['preparation']
        optional = bool(preparation.get('optional_price_validation') or preparation.get('comparison_of'))
        stage = preparation['stage']
        if row is None:
            hold = dict(status='PREPARATION_BUDGET_OR_PERMISSION_HOLD',
                        reason='PREPARATION_STAGE_BUDGET_EXHAUSTED' if item['approved'] else 'PREPARATION_STAGE_NOT_APPROVED',
                        stage=stage, budget=item['budget'], reserved=self.store.preparation_reservations().get(stage, 0))
            if self.preparation_holds.get(job_id) != hold:
                self.log(event='PREPARATION_HOLD', job=job_id, **hold)
            self.preparation_holds[job_id] = hold
            return
        if (preparation.get('provider') == 'HCHAIN_SCOPED' and not preparation.get('dependencies')
                and not preparation.get('dependency_inputs') and hasattr(self, 'independent_hchain_preparations')):
            self.independent_hchain_preparations.add(job_id)
        self.preparation_holds.pop(job_id, None)
        self.eligibility_holds.pop(job_id, None)
        self.state.metrics['preparation_submitted'] += 1
        self.for_method(method).log(event='ENQUEUE',job=job_id,configuration=job_id,stage=stage,demand=not optional,
            optional_price_validation=optional)
        if row['state'] != 'ACCEPTED':
            self._restore_task(row, demand=not optional, request_saved=request_saved)

    def ready_preparations(self, job_ids, *, wait, stop_requested):
        """Wait for a watched job's result or its terminal eligibility decision."""
        if not job_ids:
            return []
        local_watch = not wait and DistributedExecutor._independent_local_host(self, 'local')

        def read_once():
            if local_watch and hasattr(self.store, 'preparation_state_view'):
                view = self.store.preparation_state_view(job_ids, getattr(self, '_watch_view', None))
                self._watch_view = view
                states = view[2]
            else:
                states = self.store.preparation_states(job_ids,with_retry_candidates=True)
            original = states
            for job, (method,state) in original.items():
                if state=='TECHNICAL_RETRY_CANDIDATE':
                    row=self.store.row(job)
                    if states is original:
                        states = states.copy()
                    states[job]=(method,'TECHNICAL_RETRY_PENDING' if self._preparation_retry_pending(row)
                                 else row['state'] if row else None)
            # In a large independent H-chain graph, a result already in the
            # central store does not have to wait for readiness/hold checks on
            # thousands of other as-yet unreserved leaves. Preserve the same
            # full hold scan whenever there is no immediately publishable result.
            if not wait and getattr(self, 'independent_hchain_preparations', ()):
                completed = [job for job, (method, state) in states.items()
                             if state == 'ACCEPTED' and
                             (self.run_dir/'jobs'/method/job/'OUTCOME.json').is_file()]
                if completed:
                    return completed, False
            ready = []
            can_progress = False
            # Reuse indexed paths for queued leaves, including their local
            # error flags. Fall back for every non-indexed or terminal job.
            index = self.state.tasks
            queued = index.queued_by_name if isinstance(index, TaskIndex) else {}
            for job in job_ids:
                method, state = states.get(job, (None, None))
                if state=='TECHNICAL_RETRY_PENDING':
                    # Do not publish this as UNKNOWN/FAILED or spin on an
                    # already-set task event while recovery cools down.
                    can_progress |= getattr(self.state,'approved',True)
                    continue
                task = queued.get(job) if state == 'QUEUED' else None
                if task is None and method:
                    task = index.get(self.run_dir/'jobs'/method/job)
                if state == 'UNKNOWN' or (state == 'ACCEPTED' and
                        (self.run_dir/'jobs'/method/job/'OUTCOME.json').is_file()) or (task and task.error):
                    ready.append(job)
                if state == 'QUEUED':
                    # The H-chain graph proves these leaves lack predecessors.
                    # A nonblocking result watcher needs only their state, not
                    # thousands of repeated full request/eligibility decodes.
                    if not wait and job in getattr(self, 'independent_hchain_preparations', ()):
                        continue
                    if local_watch:
                        # Dynamic H-chain price jobs are outside the initial
                        # graph. The request itself proves an empty predecessor set.
                        record = self.preparation_pending.get(job)
                        prep = (record or {}).get('request', {}).get('preparation', {})
                        if prep.get('provider') == 'HCHAIN_SCOPED' and not (
                                prep.get('dependencies') or prep.get('dependency_inputs')):
                            continue
                    row = self.store.row(job)
                    if row is None or row['state'] != 'QUEUED':
                        # A claim, publication or cancellation raced the list.
                        # Let the next snapshot decide completion or HOLD.
                        can_progress |= wait
                        continue
                    if self._preparation_dependency_hold(row):
                        ready.append(job)
                    elif wait:
                        eligibility = (row.get('eligibility') or {}).get('eligible_host_ids')
                        if eligibility is None:  # Artificial queues may have no readiness policy.
                            can_progress = True
                        else:
                            policy, error = self._host_admission_policy()
                            age = time.time() - row['enqueued_epoch']
                            for host in eligibility:
                                admission = self._host_admission(host, policy, error)
                                offer = self.hosts.get(host, {})
                                if (not admission['accepting'] or admission['max_slots'] == 0
                                        or offer.get('accepting_new_jobs') is False):
                                    continue
                                if (self._offer_fresh(host) and self._fits_host_walltime(host, row['request'])
                                        or not offer and age < self.allocation_config['offer_ttl_seconds']):
                                    can_progress = True
                                    break
                elif state not in (None, 'CANCELLED'):
                    can_progress = True
                if state not in (None, 'CANCELLED'):
                    continue
                pending = self.preparation_pending.get(job)
                hold = self.preparation_holds.get(job, {})
                if (hold.get('status') == 'PREPARATION_BUDGET_OR_PERMISSION_HOLD'
                        or (pending is not None and self._preparation_probe_hold(pending) is not None)
                        or (pending is None and hold)):
                    ready.append(job)
                else:
                    can_progress |= pending is not None
            return ready, can_progress

        while not (self.state.closed or self.state.failure or stop_requested()):
            try:
                ready, can_progress = read_once()
            except (OSError, sqlite3.OperationalError) as error:
                if not local_watch:
                    raise
                from .rpe_pbs_ledger import TRANSIENT_LOCATION_ERRORS
                from .rpe_q3_store import QueueConnectionBusy
                if isinstance(error, OSError):
                    transient = error.errno in TRANSIENT_LOCATION_ERRORS
                else:
                    code = getattr(error, 'sqlite_errorcode', 0) or 0
                    transient = isinstance(error, QueueConnectionBusy) or (code & 255) in (
                        sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_IOERR)
                    if code in (sqlite3.SQLITE_IOERR_CORRUPTFS, sqlite3.SQLITE_IOERR_DATA, sqlite3.SQLITE_IOERR_AUTH):
                        raise
                if not transient:
                    raise
                # A partial scan proves neither readiness nor HOLD. Leave the
                # caller's pending set intact and retry from a fresh listing.
                self._watch_view = None
                self.log(event='PREPARATION_WATCH_RETRY', reason=str(error))
                return []
            if ready or not wait or not can_progress:
                return ready
            # Some admission deadlines and STOPs are set outside this
            # process. Result publication and local eligibility wake us.
            with self.state.cv:
                if not (self.state.closed or self.state.failure or stop_requested()):
                    self.state.cv.wait(.5)
        return []

    def _preparation_dependency_hold(self, row):
        for dependency in row['request']['preparation'].get('dependencies', []):
            result = self.preparation_result(dependency, adopt=False, materialize=False)
            if result is not None and result.get('status') != 'PREPARATION_COMPLETE':
                return dict(status='PREPARATION_DEPENDENCY_HOLD', reason='PREDECESSOR_NOT_COMPLETE',
                            dependency=dependency, predecessor=result, job_id=row['job_id'],
                            calls=0, preparation_calls=0)
        return None

    def preparation_result(self, job_id, *, wait=False, adopt=True, materialize=True, report_unowned=False):
        # Readiness can become a reservation while reading the store. Defer
        # classification by one poll if the probe was pending on either side.
        probing = report_unowned and job_id in self.preparation_pending
        row = self.store.row(job_id)
        if (report_unowned and not probing and job_id not in self.preparation_pending
                and job_id not in self.preparation_holds and (row is None or row['state'] == 'CANCELLED')):
            status = 'PREPARATION_OWNER_MISSING' if row is None else 'PREPARATION_CANCELLED'
            return dict(status=status, job_id=job_id, calls=0, preparation_calls=0)
        if row is not None and row['state'] == 'CANCELLED':
            row = None
        if wait and row is None and job_id in self.preparation_pending:
            self.log(event='DEPENDENCY_WAIT_START',job=job_id)
            try:
                with self.state.cv:
                    while row is None and not self.state.closed:
                        if self._user_stop_requested() or self.state.failure is not None:
                            return dict(status='PREPARATION_STOPPED_BEFORE_RESERVATION',
                                        job_id=job_id,calls=0,preparation_calls=0)
                        pending=self.preparation_pending[job_id]
                        if self._preparation_probe_hold(pending)is not None:break
                        if pending['decision']['eligible_host_ids'] and job_id in self.preparation_holds and self.preparation_holds[job_id].get('status')=='PREPARATION_BUDGET_OR_PERMISSION_HOLD':break
                        self.state.cv.wait(.1);row=self.store.row(job_id)
                        if row is not None and row['state'] == 'CANCELLED':
                            row = None
            finally:self.log(event='DEPENDENCY_WAIT_END',job=job_id)
        if row is None:
            if job_id in self.preparation_pending:
                pending=self.preparation_pending[job_id]
                if self._preparation_probe_hold(pending)is None and self.preparation_holds.get(job_id,{}).get('status')!='PREPARATION_BUDGET_OR_PERMISSION_HOLD':return None
            hold = self.preparation_holds.get(job_id)
            if job_id in self.preparation_pending and(hold is None or hold.get('status')=='HOST_ELIGIBILITY_HOLD'):
                hold=self._preparation_probe_hold(self.preparation_pending[job_id])
            return None if hold is None else dict(hold,job_id=job_id,calls=0,preparation_calls=0)
        if self._preparation_request(row['request']) is None: raise ValueError('Not a preparation task')
        if row['state'] == 'QUEUED' and (hold := self._preparation_dependency_hold(row)):
            return hold
        task = self.state.tasks.get(self.run_dir/'jobs'/row['method']/job_id)
        if wait and row['state'] != 'ACCEPTED' and task is not None and not task.event.is_set():
            self.for_method(row['method']).log(event='DEPENDENCY_WAIT_START',job=job_id)
            try:
                while not task.event.wait(.1):
                    if self._user_stop_requested() or self.state.closed or self.state.failure is not None:
                        return dict(status='PREPARATION_WAIT_INTERRUPTED', job_id=job_id, calls=0, preparation_calls=0)
                    if hold := self._preparation_dependency_hold(row):
                        return hold
            finally: self.for_method(row['method']).log(event='DEPENDENCY_WAIT_END',job=job_id)
            row = self.store.row(job_id)
        if DistributedExecutor._preparation_retry_pending(self,row):
            if not wait:return None
            with self.state.cv:
                while DistributedExecutor._preparation_retry_pending(self,row):
                    if (self._user_stop_requested() or self.state.closed or self.state.failure is not None
                            or not getattr(self.state,'approved',True)):
                        return dict(status='PREPARATION_WAIT_INTERRUPTED',job_id=job_id,calls=0,preparation_calls=0)
                    self.state.cv.wait(.2);row=self.store.row(job_id)
            return self.preparation_result(job_id,wait=wait,adopt=adopt,materialize=materialize)
        if row['state'] == 'ACCEPTED':
            job = self.run_dir/'jobs'/row['method']/job_id
            try:
                outcome = json.loads((job/'OUTCOME.json').read_text())
            except FileNotFoundError:
                return None  # ACCEPTED precedes transfer publication; OUTCOME is published last.
            if not materialize:
                return dict(status=outcome['status'], job_id=job_id)
            artifacts = job/'artifacts'
            manifest = outcome.get('artifacts', {})
            if not adopt and self.artifact_cache.missing(manifest.values()):
                return dict(status='PREPARATION_RESULT_ARTIFACTS_MISSING', job_id=job_id,
                            calls=0, preparation_calls=1)
            self.artifact_cache.materialize(manifest, artifacts, immutable=True)
            if adopt: self.adopt_preparation(job_id)
            return dict(outcome,job_id=job_id,job=str(job),artifact_directory=str(artifacts),calls=0,preparation_calls=1)
        if row['state'] == 'UNKNOWN' or (task and task.error):
            return dict(status='UNKNOWN',reason=task.error if task else 'PREPARATION_STATE_UNKNOWN',job_id=job_id,calls=0,preparation_calls=1)
        return None

    def adopt_preparation(self, job_id):
        row = self.store.row(job_id)
        if row is None or row['state'] != 'ACCEPTED' or self._preparation_request(row['request']) is None:
            raise ValueError('Only a received preparation result can be adopted')
        if row['detail'].get('preparation_retry_reason') is not None:
            raise ValueError('Preparation has a pending technical retry')
        job = self.run_dir/'jobs'/row['method']/job_id
        outcome = json.loads((job/'OUTCOME.json').read_text())
        adopted = self.store.adopt(job_id)
        self._sync_ledger()
        if adopted:
            self.for_method(row['method']).log(event='ADOPT',job=job_id,configuration=job_id,
                status=outcome['status'],stage=row['request']['preparation']['stage'])
            self.state.metrics['preparation_adopted'] += 1

    def await_preparation(self, job_id, *, adopt=True):
        return self.preparation_result(job_id,wait=True,adopt=adopt)

    def _publish_initial_readiness(self, staged):
        if not staged:
            return
        start = time.monotonic()
        with self.state.cv:
            acquired = time.monotonic()
            # A concurrent submission or poll may have already established
            # a newer decision or claimed the same logical request.
            states = self.store.preparation_states(staged)
            fresh = {job: record for job, record in staged.items()
                     if job not in self.preparation_pending and
                     (job not in states or states[job][1] == 'CANCELLED')}
            if not fresh:
                return
            write_started = time.monotonic()
            self.store.save_preparation_readiness(fresh)
            stats = self.state.metrics
            stats['initial_readiness_write_seconds'] += time.monotonic() - write_started
            stats['initial_readiness_lock_wait_seconds'] += acquired - start
            stats['initial_readiness_batch_items'] += len(fresh)
            stats['initial_readiness_batch_commits'] += 1
            self.preparation_pending.update(fresh)
            self.state.cv.notify_all()

    def configure_preparation_graph(self, settings, *, skip=None, registration_order=None):
        """Submit an explicitly supplied graph; candidate selection stays outside."""
        from . import rpe_q3_coordinator as Q
        frozen = self.run_dir/'distributed'/'PREPARATION_GRAPH.json'
        from .rpe_preparation_queue import load_preparation_graph,pack_preparation_graph
        if frozen.exists() and load_preparation_graph(frozen)!=settings:
            raise ValueError('Preparation graph changed on resume; use a new run')
        if not frozen.exists():
            Q.atomic_json(frozen,pack_preparation_graph(settings) if self.distributed.get('compact_preparation_graph') is True else settings)
        jobs, pending = {}, list(settings.get('tasks', []))
        if registration_order is not None:
            pending.sort(key=lambda item: registration_order[item['name']])
        self.independent_hchain_preparations = set()
        while pending:
            ready = [item for item in pending if all(name in jobs for name in item.get('dependencies', []))]
            if not ready: raise ValueError('Preparation graph has missing or cyclic dependencies')
            for offset in range(0, len(ready), 16):
                staged = {}
                try:
                    for item in ready[offset:offset+16]:
                        request = deepcopy(item['request'])
                        prep = request['preparation']
                        if prep.get('dependency_inputs'):
                            prep['dependency_inputs'] = {jobs.get(name,name):paths for name,paths in prep['dependency_inputs'].items()}
                        predecessors = [jobs[name] for name in item.get('dependencies', [])]
                        independent = (prep.get('provider') == 'HCHAIN_SCOPED' and not predecessors
                                       and not prep.get('dependencies') and not prep.get('dependency_inputs'))
                        if skip is not None and skip(request):
                            from .rpe_preparation_queue import preparation_job_id
                            jobs[item['name']] = preparation_job_id(request, source_manifest=self.source_manifest,
                                                                   dependencies=predecessors)
                        else:
                            independent_price = independent and prep.get('stage') in ('compile', 'audit')
                            jobs[item['name']] = self.submit_preparation(request,budget=item.get('budget',0),approved=item.get('approved') is True,
                                contract=item.get('contract'),eligibility=item.get('eligibility'),dependencies=predecessors,
                                _initial_readiness=staged if independent_price else None)
                        if independent:
                            self.independent_hchain_preparations.add(jobs[item['name']])
                finally:
                    self._publish_initial_readiness(staged)
            # Remove the completed topological layer together, retaining the
            # original node order. The fixed H-chain graph has thousands of
            # independent leaves in one layer.
            ready_ids = {id(item) for item in ready}
            pending = [item for item in pending if id(item) not in ready_ids]
        self.preparation_dependencies.update({configuration:[jobs[name] for name in names]
            for configuration,names in settings.get('candidate_dependencies', {}).items()})
        Q.atomic_json(self.run_dir/'distributed'/'PREPARATION_BINDINGS.json',dict(tasks=jobs,candidate_dependencies=self.preparation_dependencies))
        return jobs

    def _candidate_preparation_ready(self, proposal):
        for job_id in self.preparation_dependencies.get(proposal['configuration_id'], []):
            result = self.preparation_result(job_id,adopt=False)
            if result is None or result.get('status') != 'PREPARATION_COMPLETE': return False
        return True

    def _wait_candidate_preparation(self, proposal, *, wait=True):
        for job_id in self.preparation_dependencies.get(proposal['configuration_id'], []):
            from .rpe_q3_store import QueueConnectionBusy
            try:
                job_id = self.reissue_held_preparation(job_id) or job_id
            except (OSError, QueueConnectionBusy):
                pass  # the next normal demand can repeat the readiness check
            result = self.preparation_result(job_id, wait=wait)
            if result is None and not wait:
                return dict(status='DISPATCH_PENDING', reason='CANDIDATE_PREPARATION_RUNNING',
                            job_id=job_id, calls=0)
            if result is None or result.get('status') != 'PREPARATION_COMPLETE':
                return dict(status='HOST_ELIGIBILITY_HOLD',reason='CANDIDATE_PREPARATION_NOT_COMPLETE',preparation=result,host_eligibility=dict(preparation_task=job_id,result=result),job_id=job_id,calls=0,MSE_lower=None,MSE_upper=None,job=None)
        return None

    def _held_answer(self, proposal, *, wait_for_probe_host=False):
        job = self.job_dir(proposal)
        hold = self.eligibility_holds.get(job.name)
        if ((wait_for_probe_host or getattr(self, 'defer_probe_host_wait', False))
                and hold and hold['reasons'] == ['Q3_NO_ACCEPTING_PROBE_HOST']):
            return dict(status='DISPATCH_PENDING', reason='Q3_NO_ACCEPTING_PROBE_HOST',
                        job_id=job.name, calls=0)
        return dict(status='HOST_ELIGIBILITY_HOLD', reason='NO_MATCHING_ELIGIBLE_HOST',
                    host_eligibility=hold, source='HOST_READINESS',
                    calls=0, MSE_lower=None, MSE_upper=None, job=None)

    def _materialize_task_request(self, row):
        from .rpe_q3_evidence import publish_bytes
        job = self.run_dir/'jobs'/row['method']/row['job_id']
        request_path = job/'REQUEST.json'
        job.mkdir(parents=True, exist_ok=True)
        if not request_path.exists():
            publish_bytes(request_path, (json.dumps(row['request'], default=str)+'\n').encode())

    def _restore_task(self, row, proposal=None, demand=False, *, request_saved=False):
        request = row['request']; method = row['method']
        preparation = self._preparation_request(request) or {}
        optional = bool(preparation.get('optional_price_validation') or preparation.get('comparison_of'))
        if optional: demand = False
        job = self.run_dir/'jobs'/method/row['job_id']
        old = self.state.tasks.get(job)
        if old and old.status != 'CANCELLED':
            set_task_demand(self.state,old,old.demand or demand)
            return old
        if not request_saved:
            if self._independent_local_host('local'):
                self._materialize_task_request(row)
            else:
                job.mkdir(parents=True, exist_ok=True)
                if not (job/'REQUEST.json').exists():
                    _write(job/'REQUEST.json', request)
        if proposal is None and self._preparation_request(request):
            proposal = dict(configuration_id=row['job_id'], origin=dict(kind='PREPARATION'), cost=0)
        if proposal is None:
            proposal = dict(configuration_id=request['configuration_id'], vector=O.interleave(request['N_X'], request['N_Y']),
                            cost=None if request['cost'] is None else O.frac(request['cost']), origin=request['origin'])
        running = row['state'] not in ('QUEUED', 'UNKNOWN')
        task = SimpleNamespace(view=self.for_method(method), job=job, proposal=deepcopy(proposal), rule=request['route'],
            owner=(method, proposal['configuration_id']), demand=demand, status='RUNNING' if running else 'QUEUED',
            event=threading.Event(), enqueue=time.monotonic()-max(0, time.time()-row['enqueued_epoch']),
            error=None, started=running, speculative=not demand, optional_price_validation=optional)
        decision = row.get('eligibility')
        task.supply_hosts = None if decision is None else frozenset(decision['eligible_host_ids'])
        if getattr(self, 'q3_time_priority', False) and q3_horizon_lane(proposal) is not None:
            from .rpe_q3_timing import _q3_forecast_profile
            timing_request = {key: request[key] for key in (
                'method', 'route', 'N_X', 'N_Y', 'optimizer_source', 'execution_profile') if key in request}
            task.q3_timing_input = timing_request, _q3_forecast_profile(decision or {}, 'local')
        self.state.tasks[job] = task
        if running:
            self.state.active += 1
            task.view.log(event='RESUME_RUNNING', job=job.name, host_id=row['host_id'], attempt_id=row['attempt_id'])
        elif row['state'] == 'QUEUED':
            self.state.reserved[method] += 1
        if row['state'] == 'UNKNOWN':
            task.error = 'WORKER_STATE_UNKNOWN_RECONCILIATION_REQUIRED'
            transition_task(self.state,task,'DONE'); task.event.set()
        self.state.peak_active = max(self.state.peak_active, self.state.active)
        return task

    def _late_parent_replay(self, hold, view, proposal, parent_job, request):
        """Retire only an unowned replay; accept a late parent with exact durable ownership."""
        job=view.job_dir(proposal)
        row=self.store.row(job.name)
        if row and (row['state'] not in ('QUEUED','CANCELLED') or row.get('attempt_id') is not None
                    or row.get('detail',{}).get('prelaunch_recovery')):
            return False
        if (job/'LAUNCH.json').exists() or (job/'STARTING.json').exists():
            return False
        try:
            database=ledger_path(hold['parent_directory'], write=False)
        except LedgerUnavailable:
            return False
        if not database.is_file():return False
        db=sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True)
        try:
            db.row_factory=sqlite3.Row
            prior=db.execute("SELECT state,host_id,attempt_id,request_sha256,completion_sha256 FROM jobs WHERE job_id=?",
                             (parent_job.name,)).fetchone()
        finally:db.close()
        launch=O.load_json(parent_job/'LAUNCH.json')
        if (prior is None or prior['state']!='ACCEPTED' or not prior['completion_sha256']
                or prior['request_sha256']!=hold['request_sha256']
                or prior['host_id']!=launch.get('host_id') or prior['attempt_id']!=launch.get('attempt_id')):
            return False
        if not view.same_route(parent_job,proposal['configuration_id']):
            return False
        result=view.ingest_prior(parent_job,proposal)
        if not result or result['status'] not in (O.PASS,O.FAIL,'INCONCLUSIVE'):
            return False
        decision=dict(reason='PRIOR_Q3_LATE_PARENT_VALIDATED', status=result['status'],
                      parent_job_id=parent_job.name)
        with self.state.cv:
            row=self.store.row(job.name)
            if (job/'LAUNCH.json').exists() or (job/'STARTING.json').exists():
                return False
            if row is not None and row['state']=='QUEUED' and row.get('attempt_id') is None:
                if row.get('detail',{}).get('prelaunch_recovery'):
                    return False
                task=self.state.tasks.get(job)
                if task is not None:
                    if task.status!='QUEUED':return False
                    view._cancel(task, cancellation=decision)
                else:
                    self.store.cancel(view.method,job.name,cancellation=decision)
                row=self.store.row(job.name)
            if (row is not None and (row['state']!='CANCELLED' or row.get('attempt_id') is not None)
                    or (job/'LAUNCH.json').exists() or (job/'STARTING.json').exists()):
                return False
        return True

    def replay_prior_q3(self, *, wait=True):
        """Dispatch authorized exact replays; nonblocking calls retain unresolved holds."""
        from .rpe_q3_coordinator import digest

        if self._user_stop_requested():return False
        checked = []
        resolved = set()
        for hold in self.prior_q3_holds:
            if hold.get('replay_exact') is not True:
                continue
            method, job_id = hold['method'], hold['job_id']
            if method in self.pbs_held_methods:
                continue
            parent_job = Path(hold['parent_directory'])/'jobs'/method/job_id
            request = O.load_json(parent_job/'REQUEST.json')
            view = self.for_method(method)
            cid = request['configuration_id']
            proposal = dict(configuration_id=cid, vector=O.interleave(request['N_X'], request['N_Y']),
                            origin=request['origin'], cost=None if request['cost'] is None else O.frac(request['cost']))
            row = self.store.row(job_id)
            if (parent_job/'OUTCOME.json').exists() and not wait:
                # A duplicate parent publication must never open a new
                # successor attempt. Positive accepted ownership is required
                # before removing the original hold.
                try:
                    valid=(digest(request)==hold['request_sha256']
                           and request['optimizer_source']==self.computation_source
                           and view.job_dir(proposal).name==job_id
                           and (row is None or row['request']==request))
                    if valid and self._late_parent_replay(hold,view,proposal,parent_job,request):
                        resolved.add((method,job_id))
                        view.log(event='PRIOR_Q3_LATE_PARENT_VALIDATED',job=job_id)
                        continue
                except (OSError,ValueError,KeyError,sqlite3.Error):
                    pass
                view.log(event='PRIOR_Q3_REPLAY_HELD', job=job_id, reason='PARENT_OUTCOME_RECONCILIATION_REQUIRED')
                continue
            if (digest(request) != hold['request_sha256']
                    or request['optimizer_source'] != self.computation_source
                    or view.job_dir(proposal).name != job_id or not view.same_route(parent_job, cid)
                    or view.prior_job(proposal, exclude=(parent_job.resolve(), view.job_dir(proposal).resolve())) is not None
                    or (row is not None and row['request'] != request)
                    or (parent_job/'OUTCOME.json').exists()):
                if not wait:
                    view.log(event='PRIOR_Q3_REPLAY_HELD',job=job_id,reason='BINDING_OR_OWNER_CHANGED')
                    continue
                raise ValueError('Prior Q3 replay binding or ownership changed: '+job_id)
            checked.append((view, proposal, parent_job, request))

        # Dispatch the whole independent set before waiting for any result.
        for view, proposal, parent_job, request in checked:
            if self._user_stop_requested():
                return False
            view._enqueue(proposal, demand=True, replay=(parent_job, request), defer_readiness=not wait)
        for view, proposal, parent_job, request in checked:
            row = self.store.row(request['request_id'])
            if not wait:
                if not row or row['state'] != 'ACCEPTED':
                    # Keep the exact hold until its own durable result arrives.
                    # The independent selector can continue while this owner waits.
                    continue
                job = view.job_dir(proposal)
                if not (job/'OUTCOME.json').is_file():
                    continue  # ACCEPTED can precede publication of the last file.
                with self.state.cv:
                    task = self.state.tasks.get(job)
                    if task is not None and not task.event.is_set():
                        continue
            if row is None or row['state'] == 'CANCELLED':
                if self._user_stop_requested():
                    return False
                raise RuntimeError('No eligible allocation for exact Q3 replay: '+parent_job.name)
            answer = view.answer(proposal, allow_new=False)
            if not answer or answer['status'] not in (O.PASS, O.FAIL, 'INCONCLUSIVE'):
                if not wait:
                    view.log(event='PRIOR_Q3_REPLAY_HELD', job=parent_job.name, reason='RESULT_RECONCILIATION_REQUIRED')
                    continue
                raise RuntimeError('Exact Q3 replay requires reconciliation: '+parent_job.name)
            resolved.add((view.method, parent_job.name))
            view.log(event='PRIOR_Q3_REPLAY_VALIDATED', job=parent_job.name, parent_job=str(parent_job))
        self.prior_q3_holds[:] = [hold for hold in self.prior_q3_holds if
            hold.get('replay_exact') is not True or (hold['method'],hold['job_id']) not in resolved]
        return not any(hold.get('replay_exact') is True for hold in self.prior_q3_holds)

    def _enqueue(self, proposal, demand=False, *, replay=None, defer_readiness=False):
        from .rpe_q3_coordinator import prefix_key
        if not self._candidate_preparation_ready(proposal):
            return False
        job = self.job_dir(proposal)
        s = self.state
        native = self._independent_local_host('local')
        row_changed = object()

        def current_task():
            if self._user_stop_requested():
                return True, False
            if s.failure:
                raise RuntimeError('Executor persistence failure: ' + s.failure)
            task = s.tasks.get(job)
            if task and task.status != 'CANCELLED':
                set_task_demand(s,task,task.demand or demand)
                s.cv.notify_all()
                return True, task
            return False, None

        def current_job(row, *, request_saved=False, connection=None, revision=None):
            resolved, task = current_task()
            if resolved:
                return True, task, None
            if not native:
                row = self.store.row(job.name)
            elif revision is None or not self.store.unchanged_since(job.name, revision):
                # Read/decode the fixed request outside the intake lock.
                # This narrow read still checks the current durable owner.
                # It is skipped when this process has not written the row
                # since before `row` was read: only another process could
                # have changed it, as it could right after this read.
                owner = self.store.attempt_owner(job.name, connection=connection)
                if (owner is None) != (row is None) or (
                        owner is not None and any(row.get(key) != value for key, value in owner.items())):
                    return True, row_changed, None
            if row and row['state'] == 'ACCEPTED':
                return True, None, row
            if row and row['state'] not in ('QUEUED', 'CANCELLED'):
                return True, self._restore_task(row, proposal, demand, request_saved=request_saved), row
            if proposal['configuration_id'] in self.execution_holds.get(self.method, {}):
                return True, None, row
            if s.closed:
                raise RuntimeError('Executor is closed')
            return False, None, row

        with s.cv:
            resolved, task = current_task()
            if resolved:
                return task
        # The first ledger read only chooses what to prepare. Any ownership
        # recovery or actual registration rechecks the row under the lock.
        while True:
            revision = self.store.change_revision() if native else None
            row = self.store.row(job.name)
            if (native and row and row['state'] == 'ACCEPTED'
                    and row['detail'].get('outcome_status') in (
                        O.PASS, O.FAIL, 'INCONCLUSIVE')):
                # A scientific verdict is terminal whether or not it has been
                # adopted yet: technical retries apply only to an UNKNOWN
                # outcome (rpe_q3_recovery.retry_proof), and adoption changes
                # no owner. The locked recheck would return no task without
                # any change, so a re-offered settled candidate does not take
                # the shared queue lock. A current waiter can still own its
                # local reply.
                with s.cv:
                    _, task = current_task()
                    if task is None and hasattr(s, 'settled_standby_jobs'):
                        # Later standby re-offers skip this settled row without
                        # reading the ledger again (a resumed selector re-offers
                        # thousands of unadopted verdicts while it catches up).
                        s.settled_standby_jobs.add(job)
                        if getattr(self, 'adopt_deferred_on_arrival', False):
                            # An earlier process left this verdict unadopted.
                            # Read it through the ordinary completion path once.
                            self._note_scaled_completion(self.method, job, proposal.get('origin') or {})
                            s.cv.notify_all()
                return task
            if (s.closed or (row and row['state'] not in ('QUEUED', 'CANCELLED'))
                    or proposal['configuration_id'] in self.execution_holds.get(self.method, {})):
                request_saved = bool(native and row and row['state'] not in ('QUEUED', 'CANCELLED', 'ACCEPTED'))
                if request_saved:
                    self._materialize_task_request(row)
                connection = self.store._connection() if native else nullcontext()
                # The observed row state attributes any remaining long hold.
                phase = 'row_' + (row['state'] if row else 'NONE')
                with connection as db, self._defer_progress(), self._rpc_queue_lock(
                        'q3_enqueue_recovery', 'controller', phase=phase):
                    resolved, task, row = current_job(row, request_saved=request_saved, connection=db,
                                                      revision=revision)
                if task is row_changed:
                    continue
                if resolved:
                    return task
            break
        if (row is None or row['state'] == 'CANCELLED') and (not s.approved or self._budget_reserved()):
            return False
        # Prior ownership and fixed route reads can traverse large Git blobs.
        # Do not block worker polls or outcome intake during these reads.
        if not row or row['state'] == 'CANCELLED':
            excluded = (replay[0].resolve(),) if replay else ()
            if (job/'OUTCOME.json').exists() or (job/'LAUNCH.json').exists() or self.prior_job(proposal, exclude=excluded) is not None:
                return None
            rule = replay[1]['route'] if replay else self.route(proposal['configuration_id'])
            if rule is None:
                return None
        request = row['request'] if row else replay[1] if replay else self.request(proposal, job, rule)

        options = dict(blocking=False, prefetch=True) if defer_readiness else {}
        eligibility = self._eligibility_for(request, job.name, previous=row and row['eligibility'], **options)
        while (not defer_readiness and eligibility and not eligibility['eligible_host_ids']
               and (deferred := eligibility.get('deferred_hosts'))):
            # Blocking callers still need a conclusive answer. Wait for a
            # probe lane to free up without retaining the queue lock.
            with s.cv:
                if s.closed or self._user_stop_requested():
                    return False
                if s.failure:
                    raise RuntimeError('Executor persistence failure: ' + s.failure)
                existing = s.tasks.get(job)
                if existing and existing.status != 'CANCELLED':
                    set_task_demand(s, existing, existing.demand or demand)
                    s.cv.notify_all()
                    return existing
                retry_hosts = [host for host in deferred
                               if self.hosts.get(host, {}).get('accepting_new_jobs', True)]
                if not retry_hosts:
                    retry_hosts = [host for host, offer in self.hosts.items()
                                   if offer.get('accepting_new_jobs', True)]
                if not any(self._live_readiness_has_room(host) for host in retry_hosts):
                    s.cv.wait(.25)
                    continue
            previous = eligibility
            eligibility = self._eligibility_for(request, job.name, previous=previous)
            if eligibility == previous:
                # A fresh cached deferral can outlast a host offer. Bound
                # retries even when an unrelated task wakes the condition.
                with s.cv:
                    s.cv.wait_for(lambda: s.closed or s.failure, timeout=.25)

        contract = dict(evaluation=self.contract, prefix_key=prefix_key(request))

        def publish_task(reserved, *, request_saved=False):
            if reserved is None:
                return False
            task = self._restore_task(reserved, proposal, demand, request_saved=request_saved)
            s.metrics['submitted'] += 1
            self.log(event='ENQUEUE', job=job.name, configuration=proposal['configuration_id'], demand=demand,
                     origin=proposal.get('origin', {}).get('kind'))
            s.cv.notify_all()
            return task

        def publish():
            nonlocal eligibility
            revision = self.store.change_revision() if native else None
            row = self.store.row(job.name) if native else None
            connection = self.store._connection() if native else nullcontext()
            with connection as db, self._defer_progress(), self._rpc_queue_lock('q3_enqueue', 'controller'):
                resolved, task, row = current_job(row, connection=db, revision=revision)
                if resolved:
                    return task
                if row and row['request'] != request:
                    if row['state'] == 'QUEUED':
                        return self._restore_task(row, proposal, demand)
                    raise ValueError('Scientific request changed during host readiness')
                if (not row or row['state'] == 'CANCELLED') and (
                        (job/'OUTCOME.json').exists() or (job/'LAUNCH.json').exists()):
                    return None
                if eligibility and 'input_hashes' in eligibility:
                    # A faster host may have published before the reservation existed.
                    key = (job.name, eligibility['request_sha256'])
                    cached = self.eligibility_policy_cache.get('live_checks', {}).get(key)
                    latest = self.live_readiness_partial.get(key) or (cached and cached[2])
                    if latest and set(latest['eligible_host_ids']) > set(eligibility['eligible_host_ids']):
                        eligibility = latest
                if defer_readiness and eligibility and not eligibility['eligible_host_ids']:
                    key = (job.name, eligibility['request_sha256'])
                    if key in self.live_readiness_inflight:
                        return _CHECK_PENDING
                    if eligibility['reasons'] in (['NO_REQUEST_SPECIFIC_HOST_EVIDENCE'],
                                                  ['HOST_ELIGIBILITY_CHANGED_REQUEST_SHA256']):
                        cached = self.eligibility_policy_cache.get('live_checks', {}).get(key)
                        if cached is None:
                            return _CHECK_PENDING
                        # The asynchronous check may have finished outside the lock.
                        eligibility = cached[2]
                    if eligibility.get('deferred_hosts'):
                        return _CHECK_PENDING
                if not self.store.eligible(request, eligibility):
                    if row and row['state'] == 'QUEUED':
                        self.store.set_eligibility(job.name, eligibility)
                    previous_hold = self.eligibility_holds.get(job.name)
                    self.eligibility_holds[job.name] = eligibility
                    if readiness_hold_signature(previous_hold) != readiness_hold_signature(eligibility):
                        self.log(event='HOST_ELIGIBILITY_HOLD', job=job.name, eligibility=compact_hold_diagnostic(eligibility))
                    if defer_readiness and not demand and eligibility['reasons'] == ['Q3_NO_ACCEPTING_PROBE_HOST']:
                        return _PROBE_HOST_PENDING
                    return False
                self.eligibility_holds.pop(job.name, None)
                if row and row['state'] == 'QUEUED':
                    self.store.set_eligibility(job.name, eligibility)
                    return self._restore_task(self.store.row(job.name), proposal, demand)
                reservation = dict(
                    method=self.method, job_id=job.name, request=request, budget=s.budgets.get(self.method),
                    approved=s.approved, contract=contract, eligibility=eligibility)
                if not native:
                    return publish_task(self.store.reserve_row(**reservation))

            # The SQLite transaction checks the exact request, budget, and
            # existing row. Native dispatch only claims published tasks, so
            # this unowned reservation cannot enter the worker's queue yet.
            reserved = self.store.reserve_row(**reservation)
            if reserved is None:
                return False
            if reserved['state'] == 'QUEUED':
                self._materialize_task_request(reserved)
            with self.store._connection() as db:
                # Read the owner before the shared lock (a slow NFS SQLite
                # read). It is read again under the lock only if this process
                # has written the row since; see current_job.
                revision = self.store.change_revision()
                advisory = self.store.attempt_owner(job.name, connection=db)
                # The STOP and handoff markers are shared-filesystem reads
                # too. A STOP that arrives after this check cancels the
                # published task at the next check, like any queued task.
                stopping = self._user_stop_requested()
                with self._defer_progress(), self._rpc_queue_lock('q3_enqueue_publish', 'controller'):
                    task = s.tasks.get(job)
                    if task and task.status != 'CANCELLED' and not stopping and not s.failure:
                        set_task_demand(s, task, task.demand or demand)
                        s.cv.notify_all()
                        return task
                    owner = (advisory if self.store.unchanged_since(job.name, revision)
                             else self.store.attempt_owner(job.name, connection=db))
                    if owner is None or owner['state'] == 'CANCELLED':
                        return False
                    if owner['state'] == 'ACCEPTED':
                        return None
                    held = proposal['configuration_id'] in self.execution_holds.get(self.method, {})
                    if stopping or s.closed or s.failure or held:
                        if owner['state'] == 'QUEUED' and self._queue_handoff_reason() is None:
                            row = self.store.row(job.name)
                            if row and not row['detail'].get('prelaunch_recovery'):
                                reason = 'CANDIDATE_EXECUTION_HOLD'
                                if stopping:
                                    reason = 'USER_STOP_REQUESTED'
                                elif s.failure:
                                    reason = 'EXECUTOR_FAILURE'
                                elif s.closed:
                                    reason = 'EXECUTOR_CLOSE'
                                self.store.cancel(self.method, job.name, cancellation=dict(reason=reason))
                        if s.failure:
                            raise RuntimeError('Executor persistence failure: ' + s.failure)
                        return None if held else False
                    if owner['state'] != 'QUEUED':
                        return self._restore_task(self.store.row(job.name), proposal, demand)
                    if reserved['state'] != 'QUEUED':
                        reserved = self.store.row(job.name)
                        return publish_task(reserved)
                    return publish_task(reserved, request_saved=True)

        if not native:
            return publish()
        # A busy SQLite writer should not hold up /v1/poll. Retry with the
        # original ownership and STOP checks and the normal overall deadline.
        from .rpe_q3_store import _CONNECTION_TIMEOUT_SECONDS
        deadline = time.monotonic() + _CONNECTION_TIMEOUT_SECONDS
        while True:
            try:
                with self.store.bounded_busy_timeout(100):
                    result = publish()
                if result is not row_changed:
                    return result
            except sqlite3.OperationalError as error:
                if ((getattr(error, 'sqlite_errorcode', 0) or 0) & 255 not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
                        or time.monotonic() >= deadline):
                    raise
            if time.monotonic() >= deadline:
                raise TimeoutError('Q3 reservation changed while checking queue ownership: '+job.name)
            time.sleep(.025)

    def _pbs_handoff_requested(self):
        marker=self.run_dir/'STOP_REQUESTED.json'
        try:
            return json.loads(marker.read_bytes()).get('reason') == 'PBS_BLOCK_HANDOFF'
        except FileNotFoundError:
            return False  # The ordinary case; no second shared-filesystem lookup.
        except (OSError, ValueError, AttributeError):
            # A transient shared-FS read of a stop marker must stop intake
            # without destructively interpreting it as a permanent user STOP.
            return os.environ.get('RPE_PBS_INDEPENDENT_PREPARATION')=='1' and marker.exists()

    def _queue_handoff_reason(self):
        if getattr(self, '_local_controller_rollover', False) and self._controller_rollover_requested():
            return 'LOCAL_HANDOFF_QUEUE_RETAINED'
        if self._pbs_handoff_requested():
            return 'PBS_HANDOFF_QUEUE_RETAINED'
        return None

    def _user_stop_requested(self):
        # A controller handoff keeps the durable reservations for Resume.
        retained = self._queue_handoff_reason()
        if retained is None:
            return super()._user_stop_requested()
        from .rpe_q3_coordinator import rpc_lock

        with rpc_lock(self.state.cv):
            if self._controller_rollover_requested():
                self._release_rollover_waiters()
                return True
            for task in tasks_with_status(self.state,'QUEUED'):
                if task.status != 'QUEUED':
                    continue
                row = self.store.row(task.job.name)
                if row and row['state'] == 'QUEUED' and row.get('attempt_id') is None:
                    ConcurrentExecutor._cancel(self, task, retained=retained)
                else:
                    self._cancel(task)
            self.state.cv.notify_all()
        return True

    def _release_rollover_waiters(self):
        # The queue, including rows the poller may already have claimed, is
        # authoritative across this handoff. Release only this controller's
        # waits in memory while the same attempt owners finish independently.
        state = self.state
        count = 0
        for task in tasks_with_status(state, 'QUEUED'):
            transition_task(state, task, 'CANCELLED')
            state.reserved[task.view.method] -= 1
            task.event.set()
            count += 1
        if count:
            state.metrics['queued_retained'] += count
            state.cv.notify_all()
            self.log(event='PBS_ROLLOVER_WAITERS_RELEASED', tasks=count)

    def _cancel(self, task, *, cancellation=None):
        row = self.store.row(task.job.name)
        if (row and row['state']=='QUEUED' and row.get('attempt_id') is None
                and (cancellation or {}).get('reason') in ('EXECUTOR_CLOSE','USER_STOP_REQUESTED')
                and (retained := self._queue_handoff_reason())):
            # finish() may run before the next stop poll, for example when
            # the preparation producer has already set its stop event.
            # Closing that invocation must not cancel durable reservations.
            ConcurrentExecutor._cancel(self,task,retained=retained)
            return
        if row and row['state'] == 'QUEUED' and row['detail'].get('prelaunch_recovery') is True:
            super()._cancel(task, retained='PRELAUNCH_QUEUE_RETAINED')  # preserve the original reservation for the next Resume
            return
        cancellation=dict(cancellation or {})
        cancellation.setdefault('reason','SPECULATION_RETIRED')
        if self.store.cancel(task.view.method, task.job.name, cancellation=cancellation):
            super()._cancel(task, cancellation=cancellation)

    def launched(self, method):
        return self.store.counts(method, started_only=True)

    def has_current_job(self, proposal):
        job = self.job_dir(proposal)
        row = self.store.attempt_owner(job.name)
        return (row is not None and row['state'] != 'CANCELLED') or self._has_current_job_path(job)

    def _selection_job_markers(self, job, profile):
        if profile is None:
            return job.is_dir() and self._has_job_markers(job)
        profile.counters['current_marker_checks'] += 1
        started = time.monotonic()
        try:
            return job.is_dir() and self._has_job_markers(job)
        finally:
            profile.counters['current_marker_seconds'] += time.monotonic() - started

    def current_job_keys(self, proposals):
        """Bulk advisory lookup for ranking, including pre-ledger markers."""
        jobs = {(p['configuration_id'], p['vector']): self.job_dir(p) for p in proposals}
        if not jobs:
            return set()
        owners = self.store.attempt_owners(job.name for job in jobs.values())
        occupied = {name for name, row in owners.items() if row['state'] != 'CANCELLED'}
        with self.state.cv:
            occupied.update(job.name for job in jobs.values()
                            if (task := self.state.tasks.get(job)) is not None and task.status != 'CANCELLED')
        profile = self._active_selection_io()
        return {key for key, job in jobs.items()
                if job.name in occupied or self._selection_job_markers(job, profile)}

    def selection_allocation_owners(self, cid, vectors, *, route):
        return self.selection_allocation_owner_batch([(cid, vectors, route)])[cid]

    def selection_allocation_owner_batch(self, allocations, *, for_registration=False):
        """Look up exact job identities for a bounded registration cohort."""
        profile = self._active_selection_io()
        if profile is None:
            return self._selection_allocation_owner_batch(allocations, for_registration)
        profile.counters['owner_batches'] += 1
        started = time.monotonic()
        try:
            return self._selection_allocation_owner_batch(allocations, for_registration, profile)
        finally:
            profile.counters['owner_batch_seconds'] += time.monotonic() - started

    def _selection_allocation_owner_batch(self, allocations, for_registration, profile=None):
        jobs_by_candidate = {
            cid: {vector: self._allocation_job_dir(cid, vector, route) for vector in vectors}
            for cid, vectors, route in allocations
        }
        if for_registration and getattr(self, 'scaled_registration_replay', False):
            self.registration_owner_paths = {
                cid: (route, jobs_by_candidate[cid]) for cid, _, route in allocations
            }
        jobs = dict.fromkeys(job for mapping in jobs_by_candidate.values() for job in mapping.values())
        if profile is not None:
            profile.counters['owner_batch_allocations'] += len(jobs)
        owners = {}
        if jobs:
            job_ids = (job.name for job in jobs)
            # Registration is advisory. Dispatch still takes the normal claim
            # transaction and rechecks the live owner and markers.
            owners = (self.store.attempt_owners(job_ids, short=False) if for_registration
                      else self.store.attempt_owners(job_ids))
        occupied = {name for name, row in owners.items() if row['state'] != 'CANCELLED'}
        with self.state.cv:
            occupied.update(job.name for job in jobs
                            if (task := self.state.tasks.get(job)) is not None and task.status != 'CANCELLED')
        advisory = bool((self.distributed or {}).get('local_result_manifest'))
        # Current ownership was checked above. The earlier directories use
        # the same historical lookup and memo as the single-candidate path.
        memo = getattr(self.state, 'selection_prior_owners', None)
        if memo is None:
            memo = self.state.selection_prior_owners = {}

        from .rpe_plan_history_cache import _directory_version

        def unchanged(directory, expected, *, prior=False):
            if profile is not None:
                field = 'prior_directory_verifications' if prior else 'current_directory_verifications'
                profile.counters[field] += 1
            try:
                if expected is None and not directory.parent.parent.is_dir():
                    return False
                return _directory_version(directory) == expected
            except OSError:
                return False

        snapshots = getattr(self.state, 'selection_marker_directories', {})
        current = snapshots.get(self.method) if for_registration else None
        if current is not None and not unchanged(*current[:2]):
            snapshots.pop(self.method, None)
            current = None
        versions = {} if for_registration and getattr(self, 'prior_history_inventory', None) else None

        def collect(snapshot, directory_versions):
            checked = {}

            def current_owner(job):
                if snapshot is not None and job.parent == snapshot[0] and job.name not in snapshot[2]:
                    return False  # The legacy-startup directory snapshot covers this exact name.
                return self._selection_job_markers(job, profile)

            def prior_owner(cid, vector, job):
                if profile is not None:
                    profile.counters['prior_owner_checks'] += 1
                key = self.method, job.name, advisory
                if key in memo:
                    return memo[key]
                if key not in checked:
                    prior = self.prior_job(dict(configuration_id=cid, vector=vector),
                                           advisory=advisory, job_name=job.name,
                                           **({'directory_versions': directory_versions}
                                              if directory_versions is not None else {}))
                    checked[key] = prior is not None
                return checked[key]

            owners = {
                cid: {vector for vector, job in mapping.items()
                      if job.name in occupied or current_owner(job)
                      or (self.prior_run_dirs and prior_owner(cid, vector, job))}
                for cid, mapping in jobs_by_candidate.items()
            }
            return owners, checked

        result, checked = collect(current, versions)
        # A cached absence is only evidence for the observed directory version.
        # If publication changed it during the registration batch, repeat the
        # ordinary lookups before memoizing these answers or pruning the grid.
        if ((current is not None and not unchanged(*current[:2]))
                or (versions and not all(unchanged(directory, stamp, prior=True) for directory, stamp in versions.items()))):
            result, checked = collect(None, None)
        memo.update(checked)
        return result

    def empty_current_selection_history(self):
        """A first wave without current queue owners or legacy receipt paths."""
        with self.state.cv:
            if any(task.view.method == self.method for task in self.state.tasks.values()):
                return False
        if (self.run_dir/'jobs'/self.method).exists():
            return False
        with self.store._connection() as db:
            return db.execute("SELECT 1 FROM jobs WHERE method=? AND state!='CANCELLED' LIMIT 1",
                              (self.method,)).fetchone() is None

    def _task_release(self, request, host):
        reference = self.distributed.get('required_release')
        continuation = self.distributed.get('local_pf_continuation')
        preparation = self._preparation_request(request)
        if (reference and continuation and preparation and preparation['provider'].startswith('PF_')
                and preparation['source']['commit'] == continuation['source']):
            if (host not in continuation['references']
                    or continuation['manifest']['parent_release'] != reference):
                raise ValueError('PF continuation host or parent release differs')
            reference = continuation['references'][host]
        return deepcopy(reference)

    def _publish_launch_marker(self, row):
        """The durable queue owns the attempt; publish its marker before delivery.

        A concurrent replay or Resume can reconstruct the identical marker if
        the first poll was interrupted after the claim transaction committed.
        """
        from .rpe_q3_coordinator import atomic_json
        job = self.run_dir/'jobs'/row['method']/row['job_id']
        path = job/'LAUNCH.json'
        with self.launch_marker_lock:
            if path.is_file():
                old = json.loads(path.read_bytes())
                if old.get('attempt_id') == row['attempt_id']:
                    return
            atomic_json(path,dict(host_id=row['host_id'],attempt_id=row['attempt_id'],pid=None,
                started=row['assigned_epoch'],kind=row['request']['route']['kind'],transport='distributed'))

    def _assignment(self, row, host_id=None, *, eligibility=None):
        from .rpe_q3_coordinator import input_hashes, prefix_key, digest
        from .rpe_host_profiles import profile_core
        preparation = self._preparation_request(row['request'])
        eligibility = eligibility if eligibility is not None else row.get('eligibility') or {}
        inputs = preparation.get('input_hashes', []) if preparation else eligibility.get('input_hashes')
        if inputs is None:
            inputs = input_hashes(self.computation_root, row['request'], self.input_hash_cache)
        value = dict(job_id=row['job_id'], method=row['method'], attempt_id=row['attempt_id'], request=row['request'],
            request_sha256=row['request_sha256'], source_manifest=preparation.get('source', self.source_manifest) if preparation else self.source_manifest,
            input_hashes=inputs,
            prefix_key=('preparation:'+row['request_sha256']) if preparation else prefix_key(row['request']))
        if preparation:
            value['artifact_manifest'] = self._preparation_inputs(row['request'])
        # Eligibility can change only before claim. Assigned rows retain the
        # selected profile for replay/recovery even after policy replacement.
        host = host_id or row.get('host_id')
        profile = (eligibility.get('execution_profiles') or {}).get(host)
        evaluator = (eligibility.get('host_decisions') or {}).get(host, {}).get('evaluator')
        if evaluator:
            value['q3_evaluator'] = evaluator
        if profile is not None:
            if preparation:
                from .rpe_preparation_worker import preparation_profile_core
                value['host_execution_profile'] = preparation_profile_core(profile)
            else: value['host_execution_profile'] = profile_core(profile)
            value['host_execution_profile_sha256'] = digest(value['host_execution_profile'])
        detail = row.get('detail') or {}
        if detail.get(AuditPilot.ASSIGNED) is True and (preparation or detail.get(AuditPilot.UNIFIED) is True):
            value[AuditPilot.ASSIGNED] = True
            if detail.get(AuditPilot.UNIFIED) is True:
                value[AuditPilot.UNIFIED] = True
        if preparation and detail.get('preparation_workload') is not None:
            value['preparation_workload'] = detail['preparation_workload']
        launch_fit = detail.get('pbs_launch_resources')
        if launch_fit is not None and row.get('state') == 'ASSIGNED':
            value['pbs_launch_resources'] = launch_fit
        if row.get('state')=='ASSIGNED' and detail.get('pbs_rollover_guard') is not None:
            value['pbs_rollover_guard']=detail['pbs_rollover_guard']
        reference = self._task_release(row['request'], host)
        if reference is not None:
            value['required_release'] = reference
        return value

    def _schedule_live_ready_feedback(self, host):
        """Refresh PBS launch demand independently of the full-queue report."""
        if (not self._native_readiness_enabled(host)
                or AuditPilot.unified_binding(self.distributed.get('local_worker') or {}) is None):
            return
        state = self.state
        if not state.cv.acquire(blocking=False):
            return
        try:
            now = time.monotonic()
            if (state.closed or state.failure or not self.hosts.get(host, {}).get('native_readiness')
                    or getattr(state, 'live_ready_feedback_active', False)
                    or now < getattr(state, 'next_live_ready_feedback', 0)):
                return
            state.live_ready_feedback_active = True
            state.next_live_ready_feedback = now + 2
        finally:
            state.cv.release()
        threading.Thread(target=self._refresh_live_ready_feedback, args=(host,),
                         name='rpe-live-ready', daemon=True).start()

    def _refresh_live_ready_feedback(self, host):
        state = self.state
        try:
            facts = self._native_worker_facts()
            with state.cv:
                snapshot = copy(self)
                snapshot.hosts = {host: self.hosts[host]}
                snapshot.host_admission_cache = {}
                snapshot.state = copy(state)
                index = state.tasks
                generation = index.read_generation() if isinstance(index, TaskIndex) else None
                q3_revision = getattr(index, 'queued_q3_revision', None)
                observed = (generation.observed if generation is not None else
                            {t.job: copy(t) for t in tasks_with_status(state, 'QUEUED')})
                snapshot.state.tasks = {t.job: copy(t) for t in tasks_with_status(state, 'RUNNING')}
                snapshot.state.cv = threading.Condition()
                snapshot.state.owner_clock = dict(state.owner_clock)
                snapshot.state.host_ready_backlog = {}
                summary = getattr(state, 'queue_feedback', {}).get(host) or {}
            snapshot.state.tasks.update((path, t) for path, t in observed.items()
                                        if t.rule['kind'] != 'preparation' or t.job.name in facts)
            queued = tasks_with_status(snapshot.state, 'QUEUED')
            jobs = {task.job.name for task in queued}
            revision, known = getattr(state, 'live_ready_queue_rows', (None, {}))
            revision, changed, updates = self.store.queue_rows_delta(jobs, revision, known)
            rows = {job: row for job, row in known.items() if job in jobs and job not in changed}
            rows.update(updates)
            present = set()
            readiness = {task.job.name: snapshot._task_ready(task, rows[task.job.name], verify=False, present=present)
                         for task in queued
                         if task.rule['kind'] == 'preparation' and task.job.name in rows}
            queue = snapshot._ready_queue(rows=rows, readiness=readiness)
            order = tuple(task.job.name for task in queue
                          if (row := rows.get(task.job.name)) is not None and row['state'] == 'QUEUED')
            positions = {job: i for i, job in enumerate(order)}
            with state.cv:
                if not (state.closed or state.failure):
                    state.live_ready_positions = positions
                    state.live_ready_rank_table = getattr(snapshot, 'hchain_preparation_priority', None)
                    state.live_ready_q3_revision = q3_revision
                    state.live_ready_queue_rows = revision, rows
                    state.live_ready_dispatch_order = order
                    state.live_ready_dispatch_kappa = getattr(snapshot.state, 'hchain_kappa_priorities', None)
            # Publish the claim view before resource forecasts and feedback.
            # The claim itself rechecks proof, dependencies and ownership.
            history = tuple(summary.get(key, 0) for key in
                            ('usable_results', 'adopted_results', 'decision_wait_seconds'))
            feedback = snapshot._capacity_feedback(host, history=history, queue_rows=rows,
                                                   ready_preparations=readiness, advisory_only=True, ordered_queue=queue)
            if generation is not None and getattr(snapshot, 'parallel_terminal', False):
                feedback['screen_revision'] = generation.revision
            # An index first built on the shallow snapshot must reach the
            # owner for the next measurement delta and feedback wave.
            cached = getattr(snapshot, '_preparation_forecast_index', None)
            if cached is not None and cached[0] is self.distributed.get('preparation_resource_observations'):
                self._preparation_forecast_index = cached
            with state.cv:
                if not (state.closed or state.failure):
                    state.live_ready_feedback = feedback
        except (OSError, KeyError, TypeError, ValueError, RuntimeError, sqlite3.Error) as error:
            if not state.closed:
                self.log(event='LIVE_READY_FEEDBACK_FAILED', host_id=host, reason=str(error))
        finally:
            with state.cv:
                state.live_ready_feedback_active = False
                state.cv.notify_all()

    def _dispatch_capacity_feedback(self, host):
        summary = getattr(self.state, 'queue_feedback', {}).get(host)
        live = (getattr(self.state, 'live_ready_feedback', None)
                if host == 'local' and self.hosts.get(host, {}).get('native_readiness') else None)
        priority = getattr(self.state, 'q3_launch_priority', None)
        if host == 'local' and priority is not None and (live is not None or summary is not None):
            # Recheck the small selector snapshot even on a cached queue hit.
            if live is None:
                summary = dict(summary, q3_priority=priority())
            else:
                live = dict(live, q3_priority=priority())
        if live is None:
            return summary
        if summary is None:
            return live
        # Slow diagnostics may complete after a fresher launch calculation.
        # Only the latter supplies current demand and its task-class metadata.
        fields = ('live_headroom_ready', 'ready_jobs_now', 'ready_task_class_order', 'declared_task_class_resources',
                  'ready_task_class_seconds_upper', 'screen_revision', 'screen_cost_peaks', 'q3_priority')
        return dict(summary, **{key: live[key] for key in fields if key in live})

    def _timing_queue(self):
        """Schedule one background observation from a short in-memory snapshot."""
        state = self.state
        now = time.monotonic()
        # Queue statistics are advisory. A completed assignment reply should
        # never wait for a writer just to start the next observation.
        if not state.cv.acquire(blocking=False):
            return
        try:
            if state.closed or getattr(state, 'queue_observation_active', False) or now < getattr(state, 'next_queue_timing', 0):
                return
            snapshot = copy(self)
            snapshot.hosts = self.hosts.copy()  # Each poll replaces the complete host report.
            snapshot.host_admission_cache = {}
            # Only advisory fields of the pending records are consumed below.
            # Freeze membership here, format failures on the observer thread.
            snapshot.preparation_pending = self.preparation_pending.copy()
            snapshot.state = copy(state)
            snapshot.state.cv = threading.Condition()
            if isinstance(state.tasks, TaskIndex):
                snapshot.observed_generation = state.tasks.read_generation()
                snapshot.state.tasks = {t.job: copy(t) for t in tasks_with_status(state, 'RUNNING')}
            else:
                snapshot.state.tasks = {task.job: copy(task) for status in ('QUEUED','RUNNING')
                                        for task in tasks_with_status(state,status)}
            snapshot.state.owner_clock = dict(state.owner_clock)
            snapshot.state.host_ready_backlog = dict(getattr(state, 'host_ready_backlog', {}))
            try:
                snapshot.state.selector_status = self._selector_status_snapshot()
            except (AttributeError, KeyError, TypeError, ValueError) as error:
                # Status is advisory; this runs inside a worker poll.
                snapshot.state.selector_status = dict(error=dict(reason=f'{type(error).__name__}: {error}'))
            state.queue_observation_active = True
            state.next_queue_timing = now + 2
        finally:
            state.cv.release()
        threading.Thread(target=self._collect_queue_observation, args=(snapshot,),
                         name='rpe-queue-observer', daemon=True).start()

    def _collect_queue_observation(self, snapshot):
        state = self.state
        started=time.monotonic();cpu_started=time.thread_time()
        try:
            with self.lock:
                snapshot.state.allocation_wait_totals = dict(state.allocation_wait_totals)
                snapshot.state.allocation_waits = {job: tuple(starts) for job, starts in state.allocation_waits.items()}
            if hasattr(snapshot, 'observed_generation'):
                snapshot.state.tasks.update(snapshot.observed_generation.observed)
            snapshot._report_queue_snapshot()
            report_cpu=time.thread_time()-cpu_started
            feedback = snapshot._capacity_feedback_batch()
            profile=dict(samples=1,wall_seconds=time.monotonic()-started,
                         thread_cpu_seconds=time.thread_time()-cpu_started,report_cpu_seconds=report_cpu)
            with state.cv:
                if not state.closed:
                    totals=getattr(state,'queue_observer_profile',Counter())
                    totals.update(profile);state.queue_observer_profile=totals
                    state.queue_feedback = feedback
                    if hasattr(snapshot.state, 'observed_rows'):
                        state.observed_rows = snapshot.state.observed_rows
                        state.observed_pending = getattr(snapshot.state, 'observed_pending', None)
                    state.last_timing_queue = getattr(snapshot.state, 'last_timing_queue', None)
                    state.last_timing_queue_at = getattr(snapshot.state, 'last_timing_queue_at', 0)
                    state.last_queue_reasons = getattr(snapshot.state, 'last_queue_reasons', None)
                    state.ready_cpu_supply = getattr(snapshot.state, 'ready_cpu_supply', {})
                    state.host_ready_backlog = snapshot.state.host_ready_backlog
                    state.last_queue_status = getattr(snapshot.state, 'last_queue_status', None)
        except (OSError, KeyError, TypeError, ValueError, RuntimeError, sqlite3.Error) as error:
            if not state.closed:
                self.log(event='QUEUE_OBSERVATION_FAILED', reason=str(error))
        finally:
            # A failed queue read still publishes the selectors with the
            # previous queue observation and its age.
            self._publish_controller_status(snapshot)
            with state.cv:
                state.queue_observation_active = False
                state.cv.notify_all()

    def _publish_controller_status(self, snapshot):
        """Replace CONTROLLER_STATUS.json beside PROGRESS.jsonl, at most every 15 s.

        On a PBS node the part directory is on the shared filesystem. One
        ``cat`` on the login node then shows the selectors, the queue and the
        worker offer without attaching to the node or opening its queue
        database. The file is advisory: no scheduling decision reads it, and a
        failed write is logged once per distinct reason and never raised.
        """
        state = self.state
        now = time.monotonic()
        with state.cv:
            if (CONTROLLER_STATUS_SECONDS <= 0 or state.closed
                    or now < getattr(state, 'next_controller_status', 0)):
                return
            state.next_controller_status = now + CONTROLLER_STATUS_SECONDS
            sequence = state.controller_status_sequence = getattr(state, 'controller_status_sequence', 0) + 1
            metrics = {str(key): value for key, value in state.metrics.items()
                       if isinstance(value, (int, float)) and not isinstance(value, bool)}
        from . import rpe_q3_coordinator as Q
        # Any failure here is reported and dropped: status is not allowed to
        # stop the controller or the queue observation that called it.
        try:
            Q.atomic_json(self.run_dir/CONTROLLER_STATUS, self._controller_status(snapshot, sequence, metrics))
            error = None
        except Exception as caught:  # noqa: BLE001
            error = f'{type(caught).__name__}: {caught}'
        if error != getattr(state, 'controller_status_error', None):
            state.controller_status_error = error
            if error is not None:
                self.log(event='CONTROLLER_STATUS_FAILED', reason=error)

    def _controller_status(self, snapshot, sequence, metrics):
        import socket
        written = stamp()
        now = written['epoch']
        s = snapshot.state
        hosts = {}
        for host, info in snapshot.hosts.items():
            report = info.get('resource_report') or {}
            live = report.get('pbs_live_headroom')
            feedback = report.get('feedback') or {}
            hosts[host] = dict(
                accepting_new_jobs=info.get('accepting_new_jobs', True),
                offer=dict(_status_scalars(report), reasons=report.get('reasons')),
                live_headroom=None if live is None else dict(_status_scalars(live), jobs=len(live.get('jobs') or ())),
                feedback=dict(_status_scalars(feedback), wait_counts=feedback.get('wait_counts', {})))
        queue = getattr(s, 'last_queue_status', None)
        hidden = ('TOKEN', 'SECRET', 'PASSWORD', 'KEY', 'AUTH', 'CREDENTIAL')
        return dict(
            schema=CONTROLLER_STATUS_SCHEMA, sequence=sequence,
            written=dict(written, UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(now))),
            note=('Epochs use the controller node clock. Each *_age_seconds is measured on that clock '
                  'at written.epoch; add the time since the file was written.'),
            controller=dict(pid=os.getpid(), hostname=socket.gethostname(), invocation=self.invocation,
                            run_dir=str(self.run_dir), controller_source=getattr(self, 'controller_source', None),
                            environment={key: value for key, value in sorted(os.environ.items())
                                         if key.startswith('RPE_') and not any(word in key for word in hidden)}),
            policy={key: self.distributed.get(key) for key in (
                'work_conserving_search', 'finish_small_scaled_points', 'live_ready_refill',
                'controller_queue_first', 'controller_parallel')},
            selectors={method: _status_ages(note, now)
                       for method, note in sorted(getattr(s, 'selector_status', {}).items(), key=lambda item: str(item[0]))},
            queue=None if queue is None else _status_ages(queue, now),
            **({'determination': s.search_progress['determination']} if 'determination' in
               (getattr(s, 'search_progress', None) or {}) else {}),
            search_progress={key: _status_ages(value, now)
                             for key, value in sorted(dict(getattr(s, 'search_progress', None) or {}).items()) if key != 'determination'},
            hosts=hosts, metrics=metrics)

    def _report_queue_snapshot(self):
        """Measure ready work without holding the allocation lock."""
        s=self.state;reasons={}
        started = time.monotonic();cpu_started=time.thread_time()
        admission=None;admission_error=None
        # Use the newer optional-host policy when supplied by the integration;
        # do not copy or change its dispatch/admission implementation here.
        if hasattr(self,'_host_admission_policy'):
            admission,admission_error=self._host_admission_policy()
        queued_tasks = tasks_with_status(s, 'QUEUED')
        view = None
        if (hasattr(self, 'observed_generation') and self._independent_local_host('local')
                and hasattr(self.store, 'active_queue_view')):
            # This executor copy lives for one observation. Never publish
            # these owner rows to the live allocation or claim caches.
            try:
                view = self.store.active_queue_view(
                    {t.job.name for t in queued_tasks}, getattr(s, 'observed_rows', None))
            except (OSError, sqlite3.Error) as error:
                self.log(event='QUEUE_OBSERVATION_FALLBACK', reason=str(error))
        if view is not None:
            s.observed_rows = view
            self._observed_active = snapshot = view[1]
            self._observed_owners = owned_attempts = self._owned_attempts(
                row for row in snapshot.values()
                if row['state'] != 'QUEUED' and row['host_id'] is not None)
        else:
            with self.store._connection() as db:
                snapshot={r['job_id']:dict(r)for r in db.execute(
                    "SELECT job_id,method,host_id,state,started_epoch FROM jobs WHERE state IN "
                    "('QUEUED','ASSIGNED','STARTING','RUNNING','UNKNOWN','COMPLETED_PENDING_TRANSFER')")}
            owned_attempts = self._owned_attempts()
        # PBS method holds are kept in the durable queue but are not restored
        # as runnable tasks. Explain them without changing admission or ownership.
        reasons.update((job, 'PBS_METHOD_HELD') for job, row in snapshot.items()
                       if row['state'] == 'QUEUED' and row['method'] in self.pbs_held_methods)
        queue_rows, dependencies_ready = self._observation_rows()
        owned=Counter(r['host_id'] for r in owned_attempts)
        transfer = Counter(row['host_id'] for row in owned_attempts if row['state']=='COMPLETED_PENDING_TRANSFER')
        capacity_wait = {}
        dispatch_observations = {
            host: value[1] for host, value in getattr(s, 'dispatch_wait_observations', {}).items()
            if self.hosts.get(host, {}).get('poll_started') == value[0]}
        for host, info in self.hosts.items():
            report = info.get('resource_report') or {}
            limits = report.get('limits') or {}
            cpu, ram = limits.get('cpu_slots'), limits.get('memory_slots')
            executing = owned[host]-transfer[host]
            demand = (report.get('feedback') or {}).get('capacity_ready_jobs')
            if demand == 0 and (report.get('feedback') or {}).get('storage_reservation_wait_jobs', 0):
                reason = 'STORAGE_RESERVATION_WAIT'
            elif (demand == 0 and self._independent_local_host(host) and executing >= (info.get('capacity') or 0)
                    and info.get('accepting_new_jobs', True)
                    and (report.get('storage') or {}).get('accepting_new_jobs', True)):
                reason = 'NO_READY_DEMAND'
            elif transfer[host] and executing < (info.get('capacity') or 0):
                reason = 'RESULT_TRANSFER_WAIT'
            elif (live_wait := (report.get('pbs_live_headroom') or {}).get('wait')):
                reason = live_wait
            elif report.get('stage') in ('ISOLATED_RESOURCE_CLASS_TRIAL','COLD_START_UNMEASURED'):
                reason = 'RESOURCE_TRIAL_WAIT'
            elif ram is not None and cpu is not None and ram < cpu and executing >= ram:
                reason = 'MEMORY_RESERVATION_WAIT'
            elif (cpu is not None and executing >= cpu and cpu > 0):
                reason = 'CPU_CAPACITY_WAIT'
            else:
                reason = 'EXECUTOR_SLOT_LIMIT'
            capacity_wait[host] = reason
        for task in queued_tasks:
            if task.status!='QUEUED' or task.job.name in reasons:continue
            row=queue_rows.get(task.job.name)
            if row is None or task.job.name not in snapshot:continue
            decision=row['eligibility']
            allowed=decision.get('eligible_host_ids',[]) if decision else list(self.hosts)
            if admission is not None:
                allowed=[h for h in allowed if self._host_admission(h,admission,admission_error)['accepting']
                    and self._host_admission(h,admission,admission_error)['max_slots']!=0
                    and self.hosts.get(h,{}).get('accepting_new_jobs') is not False
                    and (not self._host_admission(h,admission,admission_error)['optional'] or
                         self._offer_fresh(h))]
            def capacity(h):
                value=self.hosts[h].get('capacity')
                maximum=None if admission is None else self._host_admission(h,admission,admission_error)['max_slots']
                return min(value,maximum)if value is not None and maximum is not None else value
            if not dependencies_ready.get(task.job.name, True):reason='PREPARATION_DEPENDENCY_OR_ARTIFACT_WAIT'
            elif admission_error or(admission is not None and not allowed):reason='HOST_ADMISSION_HOLD'
            elif (task.rule['kind'] == 'preparation' and allowed
                    and all(capacity_wait.get(h) == 'STORAGE_RESERVATION_WAIT' for h in allowed)):
                reason = 'STORAGE_RESERVATION_WAIT'
            elif allowed and all(h in self.hosts and capacity(h) == 0 for h in allowed):
                reason=('NO_READY_DEMAND' if all(capacity_wait[h] == 'NO_READY_DEMAND' for h in allowed)
                        else 'ELIGIBLE_HOSTS_REPORT_ZERO_CAPACITY')
            elif allowed and all(h in self.hosts and capacity(h) is not None and
                    owned[h]>=capacity(h) for h in allowed):
                waits = {capacity_wait[h] for h in allowed}
                reason = next(iter(waits)) if len(waits)==1 else 'MULTIPLE_HOST_CAPACITY_REASONS'
            elif s.active>=self.capacity:reason='EXECUTOR_SLOT_LIMIT'
            elif not allowed or any(h not in self.hosts for h in allowed):reason='ELIGIBLE_HOST_AVAILABILITY_UNKNOWN'
            else:reason='DISPATCH_READINESS_OR_POLL_WAIT'
            observed = [dispatch_observations.get(h, {}).get(task.job.name) for h in allowed]
            if (reason in ('DISPATCH_READINESS_OR_POLL_WAIT','NO_READY_DEMAND','ELIGIBLE_HOSTS_REPORT_ZERO_CAPACITY')
                    and observed and all(observed)):
                reason = observed[0] if len(set(observed)) == 1 else 'MULTIPLE_HOST_DISPATCH_BLOCKERS'
            reasons[task.job.name]=reason
        payload=dict(reasons=reasons,active=s.active,capacity=self.capacity,
            hosts={h:dict(capacity=v.get('capacity'),slots=v['slots'], transfer_pending=transfer[h],
                          capacity_wait=capacity_wait[h] if owned[h] >= (v.get('capacity') or 0) else None,
                          dispatch_wait_counts=dict(Counter(dispatch_observations.get(h, {}).values())),
                          capacity_feedback_wait_counts=((v.get('resource_report') or {}).get('feedback') or {}).get('wait_counts', {}))
                   for h,v in self.hosts.items()})
        if self.distributed.get('live_ready_refill'):
            ready = self._ready_queue(rows=queue_rows, readiness=dependencies_ready)
            if hasattr(self, '_observed_active'):
                self._observed_ready = ready
            # This diagnostic needs the charged counts only for a finite
            # budget; the count reads every preparation record of the queue.
            reserved = (self.store.preparation_reservations()
                        if any(record.get('budget') not in (None, 'UNLIMITED')
                               for record in self.preparation_pending.values()) else {})
            budget_blocked = {}
            checking = False
            mismatches = Counter()
            probe_hosts = self._preparation_probe_targets() if self.preparation_pending else set()
            if not self.preparation_pending:
                s.observed_pending = None
                pending_states = {}
            elif hasattr(s, 'observed_rows'):
                s.observed_pending = self.store.preparation_state_view(
                    self.preparation_pending, getattr(s, 'observed_pending', None))
                pending_states = s.observed_pending[2]
            else:
                pending_states = self.store.preparation_states(self.preparation_pending)
            for job, record in self.preparation_pending.items():
                if job in pending_states:
                    continue
                stage = record['request']['preparation']['stage']
                if record.get('failures'):
                    targets = {h for h in probe_hosts if self._host_supports_stage(h, record['request'])}
                    if preparation_adapter_mismatch(record, targets):
                        mismatches[stage] += 1
                budget = record.get('budget')
                if budget not in (None, 'UNLIMITED') and reserved.get(stage, 0) >= budget:
                    budget_blocked[stage] = budget_blocked.get(stage, 0) + 1
                else:
                    checking = True
            if mismatches:
                payload['preparation_adapter_mismatch'] = dict(mismatches)
            if budget_blocked:
                payload['preparation_budget_blocked'] = {
                    stage: dict(waiting=count, reserved=reserved.get(stage, 0))
                    for stage, count in budget_blocked.items()}
            waiting_preparation = (any(task.rule['kind'] == 'preparation' and task.status in ('QUEUED', 'RUNNING')
                                       for task in s.tasks.values()) or checking)
            work_conserving = self.distributed.get('work_conserving_search')
            if work_conserving:
                s.ready_cpu_supply = self._ready_cpu_supply(ready, owned_attempts, admission, admission_error)
            for host, observation in payload['hosts'].items():
                cpu = getattr(s, 'ready_cpu_supply', {}).get(host)
                if cpu is not None:
                    observation['cpu_supply'] = cpu
                free = self._offer_free(host, admission, admission_error, owned=owned_attempts)
                observation.update(owned=owned[host], fresh_free_slots=free)
                info = self.hosts[host]
                report = info.get('resource_report') or {}
                storage = report.get('storage')
                if storage is not None:
                    observation['storage'] = storage
                    if not storage['accepting_new_jobs']:
                        observation['idle_reason'] = storage['reason']
                live = report.get('pbs_live_headroom') or {}
                if (work_conserving and not free and not observation.get('idle_reason')
                        and self._offer_fresh(host) and info.get('accepting_new_jobs', True)
                        and live.get('wait') == 'NO_READY_DEMAND'
                        and live.get('observed_cpu_cores') is not None and (live.get('available_cpu') or 0) >= 1):
                    # A demand-limited offer has zero slots even with CPU free.
                    # Use the pending queue and worker checks to explain it.
                    checking_readiness = observation['capacity_feedback_wait_counts'].get('WORKER_READINESS_CHECK_WAIT')
                    observation['idle_reason'] = (
                        'WORKER_READINESS_CHECK_WAIT' if checking_readiness else
                        'PREPARATION_WAIT' if waiting_preparation else
                        'PREPARATION_BUDGET_HOLD' if budget_blocked else
                        'NO_READY_DEMAND' if ready else 'CANDIDATE_SHORTAGE')
                elif free:
                    compatible = self._match_ready_jobs(ready, {host: free}, owned=owned_attempts, rows=queue_rows)
                    if work_conserving:
                        blocked_by_resources = (cpu is not None and cpu['compatible_ready_jobs']
                                                and not cpu['ready_jobs_fitting_free_resources'])
                        observation['idle_reason'] = ('TASK_RESOURCE_WAIT' if blocked_by_resources else
                            'ASSIGNMENT_WAIT' if compatible else
                            'ELIGIBLE_HOST_SHORTAGE' if ready else
                            'PREPARATION_WAIT' if waiting_preparation else
                            'PREPARATION_BUDGET_HOLD' if budget_blocked else 'CANDIDATE_SHORTAGE')
                    else:
                        observation['idle_reason'] = ('NO_READY_TASK' if not ready else
                            'DISPATCH_READINESS_OR_POLL_WAIT' if compatible else 'NO_ELIGIBLE_READY_TASK')
            if mismatches:
                for observation in payload['hosts'].values():
                    if observation.get('idle_reason') == 'PREPARATION_WAIT':
                        observation['idle_reason'] = 'PREPARATION_ADAPTER_CAPABILITY_MISMATCH'
        s.last_queue_status = queue_status_summary(payload, reasons, snapshot.values())
        marker=queue_wait_signature(payload)
        now=time.monotonic()
        if marker!=getattr(s,'last_timing_queue',None) or now-getattr(s,'last_timing_queue_at',0)>=30:
            s.last_timing_queue=marker;s.last_timing_queue_at=now
            previous = getattr(s, 'last_queue_reasons', None)
            payload.pop('reasons')
            self.log(event='QUEUE_WAIT_STATE', report_seconds=now-started,
                     thread_cpu_seconds=time.thread_time()-cpu_started,
                     **payload, **compact_queue_reasons(reasons, previous))
            s.last_queue_reasons = reasons

    @contextmanager
    def _rpc_queue_lock(self, path, host, *, claim_timings=None, phase=None, defer_if_busy=False):
        from .rpe_q3_coordinator import rpc_acquire
        waiting = time.monotonic()
        condition = self.state.cv
        if not rpc_acquire(condition, _NATIVE_POLL_QUEUE_WAIT_SECONDS if defer_if_busy else None):
            yield False
            return
        acquired = time.monotonic()
        try:
            yield True
        finally:
            held = time.monotonic()-acquired
            condition.release()
            if claim_timings is not None:
                claim_timings['lock_wait'] = acquired - waiting
                claim_timings['lock_held'] = held
        detail = {} if phase is None else {'phase': phase}
        if acquired-waiting >= 1:
            self.log(event='DISTRIBUTED_RPC_LOCK_WAIT', endpoint=path, host_id=host, seconds=acquired-waiting, **detail)
        if held >= 1:
            self.log(event='DISTRIBUTED_RPC_LOCK_HELD', endpoint=path, host_id=host, seconds=held, **detail)

    @contextmanager
    def _advisory_claim_timeout(self, host, *, deadline=None):
        # Never let advisory allocation monopolize the controller for the
        # default 30-second SQLite busy wait. Existing owners are replayed
        # normally; no new owner exists if the claim transaction fails.
        status = dict(busy=False)
        bounded = getattr(self.store, 'bounded_busy_timeout', None)
        if not self._independent_local_host(host) or bounded is None:
            yield status
            return
        try:
            timeout = 2000 if deadline is None else max(0, min(2000, int((deadline-time.monotonic())*1000)))
            with bounded(timeout):
                yield status
        except sqlite3.OperationalError as error:
            if (getattr(error, 'sqlite_errorcode', 0) & 255) not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise
            if (self.run_dir/'STOP_REQUESTED.json').exists():
                # A STOP may have arrived during planning. Reconcile it
                # with the ordinary durable stop path, not the short
                # advisory timeout.
                self._user_stop_requested()
            status['busy'] = True
            self.log(event='POLL_QUEUE_BUSY',host_id=host,reason=str(error))

    def _batch_local_worker_state(self, host, value):
        """Coalesce simultaneous local worker RPCs without changing their protocol."""
        def write(items, _):
            return self.store.report_worker_states(items)

        row, _ = self._batch_local_ledger_write('worker_state', host, (host, value), write)
        if row is not None and row['state'] == 'ACCEPTED' and 'request_sha256' in value:
            self._sync_ledger()
        return self._worker_state_reply(row, value)

    def _batch_local_ledger_write(self, kind, host, value, write):
        """Write a bounded group without holding the optimizer condition."""
        from .rpe_q3_coordinator import RPCDeferred, rpc_lock, rpc_remaining, rpc_request

        reply = Future()
        batch_name = kind + '_batch'
        with rpc_lock(self.worker_state_batch_lock):
            batch = getattr(self, batch_name)
            leader = batch is None or len(batch) >= 32
            if leader:
                batch = []
                setattr(self, batch_name, batch)
            batch.append((value, reply, rpc_request()))
        if leader:
            # Allow concurrent native lanes a brief opportunity to gather.
            # While the direct ledger writer is busy, gathering continues up to 32.
            try:
                time.sleep(0.005)
                waiting = time.monotonic()
                # These reports update only the attempt ledger. The store's
                # ownership/transition checks and SQLite transaction serialize
                # them with claims, completion and requeue. They must not
                # hold the optimizer's queue lock during a slow disk commit.
                # UNKNOWN keeps its original reconciliation path under cv.
                with rpc_lock(self.worker_state_write_lock):
                    acquired = time.monotonic()
                    with self.worker_state_batch_lock:
                        if getattr(self, batch_name) is batch:
                            setattr(self, batch_name, None)
                    live = []
                    for item, result, request in batch:
                        try:
                            if request is not None:
                                request.remaining()
                        except RPCDeferred as error:
                            result.set_exception(error)
                        else:
                            live.append((item, result))
                    timings = {}
                    rows = write((item for item, _ in live), timings)
                    written = time.monotonic()
                    with self.worker_state_batch_lock:
                        self.state.metrics[batch_name+'_items'] += len(rows)
                        self.state.metrics[batch_name+'_commits'] += 1
                timings.update(batch_wait_seconds=acquired-waiting, batch_items=len(rows))
                for (_, result), row in zip(live, rows):
                    if isinstance(row, Exception):
                        result.set_exception(row)
                    else:
                        result.set_result((row, timings))
                if written-waiting >= 1:
                    self.log(event=kind.upper()+'_BATCH_WRITE_TIMING',host_id=host,items=len(rows),
                             wait_seconds=acquired-waiting,write_seconds=written-acquired)
            except BaseException as error:
                with self.worker_state_batch_lock:
                    if getattr(self, batch_name) is batch:
                        setattr(self, batch_name, None)
                for _, result, _ in batch:
                    if not result.done():
                        result.set_exception(error)
                if not isinstance(error, Exception):
                    raise
        if rpc_request() is not None:
            while not reply.done():
                try:
                    return reply.result(timeout=min(.05, rpc_remaining()))
                except TimeoutError:
                    continue
        return reply.result()

    @staticmethod
    def _worker_state_reply(row, report):
        if row is None:
            # Shared spools may contain a different attempt. Do not adopt it.
            return dict(ok=True, disposition='STATE_OUTSIDE_CURRENT_RUN')
        if row['state'] == 'ACCEPTED' and 'request_sha256' in report:
            return dict(ok=True, disposition='STATE_ALREADY_ACCEPTED', completion_sha256=row['completion_sha256'])
        return dict(ok=True)

    def rpc(self, path, value):
        from .rpe_q3_coordinator import rpc_lock, rpc_remaining

        rpc_remaining()
        owner = revision = None
        if path in ('/v1/complete','/v1/state') and value.get('job_id') and value.get('attempt_id'):
            if (path == '/v1/state' and value.get('host_id') == 'local'
                    and self.distributed.get('independent_local_search') is True
                    and hasattr(self.store, 'change_revision') and hasattr(self.store, 'unchanged_since')):
                revision = self.store.change_revision()
            owner=self.store.attempt_owner(value['job_id'])
            if owner is not None and (value.get('host_id'),value['attempt_id'])==(owner['host_id'],owner['attempt_id']):
                with rpc_lock(self.worker_contact_lock):
                    self.worker_contact[value['host_id']]=time.time()
        if path == '/v1/complete':
            return self._receive_completion(value)
        s = self.state
        host = value['host_id']
        if not isinstance(host, str) or not host: raise ValueError('Nonempty host_id required')
        if path in ('/v1/attempt', '/v1/attempts'):
            attempts = value['attempts'] if path == '/v1/attempts' else [value]
            rows = self.store.attempt_owners(item['job_id'] for item in attempts)
            replies = {}
            for item in attempts:
                row = rows.get(item['job_id'])
                attempt = item['attempt_id']
                if not attempt or row is None or (host, attempt, item['request_sha256']) != (
                        row['host_id'], row['attempt_id'], row['request_sha256']):
                    reply = dict(ok=True, disposition='STATE_OUTSIDE_CURRENT_RUN')
                    if (attempt and row and row['request_sha256'] == item['request_sha256']
                            and row['attempt_id'] != attempt and hasattr(self.store, 'retired_attempt')):
                        proof = self.store.retired_attempt(item['job_id'], host, attempt, item['request_sha256'])
                        if proof:
                            reply['retired_attempt'] = proof
                elif row['state'] == 'ACCEPTED':
                    reply = dict(ok=True, disposition='STATE_ALREADY_ACCEPTED', completion_sha256=row['completion_sha256'])
                    if row.get('adopted_epoch') is not None:reply['publication_adopted']=True
                else:
                    reply = dict(ok=True, state=row['state'])
                replies[attempt] = reply
            if any(answer.get('completion_sha256') or answer.get('retired_attempt') for answer in replies.values()):
                self._sync_ledger()
            return dict(attempts=replies) if path == '/v1/attempts' else replies[value['attempt_id']]
        if path == '/v1/transfer-metric':
            row = self.store.attempt_owner(value['job_id'])
            owned = (row is not None and value['attempt_id'] and
                     (host, value['attempt_id']) == (row['host_id'], row['attempt_id']))
            if not owned:
                raise ValueError('Different execution host/attempt')
            self.for_method(row['method']).log(event='TRANSFER_TIMING', job=value['job_id'], host_id=host,
                attempt_id=value['attempt_id'], **value.get('timing', {}))
            return dict(ok=True)
        # The content-addressed cache installs only complete hash-checked
        # files. Hashing and encoding large bundles need no queue lock.
        if path.startswith('/v1/artifacts/'):
            if path == '/v1/artifacts/missing': return dict(missing=self.artifact_cache.missing(value.get('hashes', [])))
            if path == '/v1/artifacts/get': return dict(blobs=self.artifact_cache.get(value.get('hashes', [])))
            if path == '/v1/artifacts/put': return dict(ok=True, **self.artifact_cache.put(value.get('blobs', {})))
            raise ValueError('Unknown artifact RPC endpoint')
        if path == '/v1/prefetch':
            scope = value.get('prefetch_scope')
            if scope not in (None, 'q3', 'preparation'):
                raise ValueError('Unknown readiness prefetch scope')
            # Repeated requests of one kind share a reader. A legacy
            # combined request uses both locks and stays compatible.
            kinds = (scope,) if scope is not None else self.prefetch_locks
            started = time.monotonic()
            with ExitStack() as locks:
                for kind in kinds:
                    lock = self.prefetch_locks[kind]
                    if not lock.acquire(blocking=False):
                        return dict(eligibility_challenges=[], prefetch_deferred=True)
                    locks.callback(lock.release)
                response = self._prefetch_candidates(host, value)
            seconds = time.monotonic()-started
            if scope is not None and seconds >= 2:
                self.log(event='PREFETCH_PHASE_TIMING', scope=scope, host_id=host, seconds=seconds,
                         challenges=len(response['eligibility_challenges']))
            return response
        if path == '/v1/readiness':
            if not self._native_readiness_enabled(host) or value.get('source_sha') != self.optimizer_source:
                raise ValueError('Readiness publication requires the independent worker and fixed SOURCE')
            if (s.closed or s.failure or (self.run_dir/'STOP_REQUESTED.json').exists()
                    or self._controller_rollover_requested()):
                return dict(stop=True)
            if self._record_native_readiness(value['observations']):
                poll_started = self.hosts.get(host, {}).get('poll_started')
                if poll_started is not None and any(job in self.preparation_pending for job in value['observations']):
                    self._schedule_preparation_publication(host, {}, poll_started=poll_started)
                self._schedule_live_ready_feedback(host)
            return dict(ok=True)
        if path == '/v1/poll':
            response = self._poll(host, value)
            if response.get('dispatch_deferred'):
                return response
            if (value.get('shared_q3_route_cache') is True and self._independent_local_host(host)
                    and response.get('assignments')):
                from .rpe_preparation_artifacts import reference_q3_assignment_route

                try:
                    response['assignments'] = [reference_q3_assignment_route(job, self.artifact_cache)
                                               for job in response['assignments']]
                except (OSError, ValueError):
                    pass  # The exact inline assignment and its owner can still be delivered.
            ack = self._preparation_observation_ack(host, value.get('resource_report'))
            if ack: response['preparation_observation_ack'] = ack
            revision=value.get('artifact_inventory_revision')
            if isinstance(revision,str) and not (value.get('resource_report') or {}).get('pbs'):
                # Direct HTTP acquisition does not consume the advisory list.
                response['artifact_inventory_ack']=revision
            return response
        if path == '/v1/state':
            from .rpe_q3_recovery import released_memory_preparation

            # Ready preparations can reclaim their exact old owner after
            # the queue transaction releases the shared optimizer condition.
            if (host == (self.distributed.get('local_worker') or {}).get('host_id')
                    and value.get('state') in ('STARTING', 'RUNNING', 'COMPLETED_PENDING_TRANSFER')):
                return self._batch_local_worker_state(host, value)
            pressure_row = None
            with self._rpc_queue_lock(path, host):
                # Only read-only replies may reuse the contact lookup. A
                # live transition always validates the owner in its write
                # transaction. Any concurrent change takes that same path.
                current = (revision is not None and owner is not None
                           and self.store.unchanged_since(value['job_id'], revision))
                def matches(row):
                    return (row is not None and row['attempt_id'] == value['attempt_id']
                            and row['host_id'] == host
                            and value.get('request_sha256', row['request_sha256']) == row['request_sha256'])

                # Only a live independent controller can exclude outside
                # writers. Recheck advisory replies during drain or handoff.
                if current and (not matches(owner) or owner['state'] == 'ACCEPTED'):
                    part = getattr(self, '_controller_rollover_part', None)
                    if (not getattr(self, 'local_pbs_horizon', None) or part is None or s.closed or s.failure
                            or (part/'STOP_REQUESTED.json').exists() or self._controller_rollover_requested()):
                        owner = self.store.attempt_owner(value['job_id'])
                if current and not matches(owner):
                    row = None
                elif current and owner['state'] == 'ACCEPTED' and 'request_sha256' in value:
                    row = owner
                else:
                    row = self.store.report_worker_state(host, value)
                if row is None:
                    # A stale report cannot change the queue. Look up its
                    # immutable retirement event after releasing the condition.
                    if host != 'local' or not (value.get('detail') or {}).get(AuditPilot.ENDED):
                        return dict(ok=True, disposition='STATE_OUTSIDE_CURRENT_RUN')
                elif row['state'] == 'ACCEPTED' and 'request_sha256' in value:
                    self._sync_ledger(timeout=0)  # The allocation condition is held.
                    return dict(ok=True, disposition='STATE_ALREADY_ACCEPTED', completion_sha256=row['completion_sha256'])
                elif released_memory_preparation(row) and self._independent_local_host(host):
                    pressure_row = row
                elif row['state'] == 'UNKNOWN':
                    job = self.run_dir/'jobs'/row['method']/row['job_id']
                    task = s.tasks.get(job)
                    detail = row['detail']
                    if detail.get('prelaunch_rejection'):
                        with rpc_lock(self.native_readiness_lock):
                            self.prelaunch_recovery_interval = PRELAUNCH_RECOVERY_SECONDS
                    if (detail.get(AuditPilot.ASSIGNED) is True and detail.get(AuditPilot.ENDED)
                            and detail.get('resource_released') is True and not detail.get('preparation_retry_hold')):
                        recovered = self._recover_local_pressure_audit(row,job,task)
                        if recovered: return recovered
                    if (not s.closed and not s.failure and not self._user_stop_requested()
                            and self._restore_pbs_unstarted(row)):
                        if task and task.status == 'RUNNING':
                            transition_task(s,task,'QUEUED')
                            task.started,task.error=False,None
                            s.active -= 1
                        else:
                            s.tasks.pop(job, None)
                            self._restore_task(self.store.row(row['job_id']))
                        self.uncounted.discard(job)
                        s.cv.notify_all()
                        self._sync_ledger(timeout=0)
                        return dict(ok=True, disposition='REQUEUED_PROVED_UNSTARTED')
                    if task and task.status == 'RUNNING':
                        task.error = 'WORKER_UNKNOWN:'+str(value.get('detail'))
                        self._finished(task, None, row['assigned_epoch'])
            if row is None:
                # A later owner has a different attempt ID. Never infer retirement
                # from the current owner, or mutate it on the strength of a proof.
                reply = dict(ok=True, disposition='STATE_OUTSIDE_CURRENT_RUN')
                proof = self.store.retired_attempt(value['job_id'], host, value['attempt_id'], value.get('request_sha256'))
                if proof:
                    self._sync_ledger(timeout=0)
                    reply['retired_attempt'] = proof
                return reply
            if pressure_row is not None:
                recovered = self._recover_live_preparation_pressure(pressure_row)
                if recovered is not None:
                    return recovered
                return dict(ok=True, pressure_recovery_pending=True)
            return dict(ok=True)
        raise ValueError('Unknown Q3 RPC endpoint')

    def _native_readiness_enabled(self, host):
        profile = self.distributed.get('local_worker') or {}
        return self._independent_local_host(host) and profile.get('prefetch_before_poll') is True

    def _remember_local_q3_check(self, host, job, fingerprint):
        if (self._native_readiness_enabled(host)
                and AuditPilot.unified_binding(self.distributed.get('local_worker') or {}) is not None):
            self._record_native_readiness({job: dict(request_sha256=fingerprint.get('request_sha256'),
                checked_at=time.monotonic(), facts=fingerprint)})

    def _native_preparation_request_pending(self, job, proof):
        record = getattr(self, 'preparation_pending', {}).get(job)
        return (record is not None
                and (record.get('decision') or {}).get('request_sha256') == proof['request_sha256'])

    def _record_native_readiness(self, observations):
        from .rpe_q3_coordinator import rpc_lock

        if not isinstance(observations, dict):
            raise ValueError('Readiness observations must map job IDs to check results')
        reusable_allocation = AuditPilot.unified_binding((getattr(self, 'distributed', None) or {}).get('local_worker') or {})
        changed = False
        # New observations are published by replacement. Avoid serializing
        # repeated reports or holding the readiness lock during JSON hashing.
        incoming = {}
        for job, proof in observations.items():
            at = proof['checked_at']
            old = self.native_readiness.get(job)
            if type(at) in (float, int) and (old is None or old['checked_at'] < at):
                facts = proof['facts']
                incoming[job] = (dict(proof, facts=_NativeFacts(facts))
                                 if isinstance(facts, dict) else proof)
        with rpc_lock(self.native_readiness_lock):
            now = time.monotonic()
            cutoff = now - NATIVE_READINESS_SECONDS
            for job, old in list(self.native_readiness.items()):
                if ((old['checked_at'] <= cutoff and not old.get('reusable'))
                        or (old.get('pending_preparation') and not self._native_preparation_request_pending(job, old))):
                    del self.native_readiness[job]
            for job, proof in incoming.items():
                checked_at = proof['checked_at']
                sha, facts = proof['request_sha256'], proof['facts']
                if (type(checked_at) not in (float, int) or not cutoff < checked_at <= now
                        or not isinstance(sha, str) or not sha
                        or (facts is not None and (not isinstance(facts, dict) or facts.get('request_sha256') != sha))):
                    continue
                previous = self.native_readiness.get(job)
                if previous is None or previous['checked_at'] < checked_at:
                    # Fixed files are checked by the local runner when it opens
                    # them. A queue wait alone does not change this observation.
                    reusable = (reusable_allocation is not None and facts is not None and facts.get('schema') in
                                ('RPE_Q3_CURRENT_HOST_FINGERPRINT_V1', 'RPE_PREPARATION_CURRENT_HOST_FINGERPRINT_V1'))
                    self.native_readiness.pop(job, None)
                    pending_preparation = (reusable and facts['schema'] == 'RPE_PREPARATION_CURRENT_HOST_FINGERPRINT_V1'
                                           and self._native_preparation_request_pending(job, proof))
                    self.native_readiness[job] = dict(proof, reusable=reusable, pending_preparation=pending_preparation)
                    changed |= previous is None or not _same_native_facts(previous['facts'], facts)
            # An allocation-bound preparation PASS may already be reused
            # indefinitely on this fixed allocation. Do not evict it simply
            # because there are more queued preparation requests than the
            # general observation cache holds. Retention is bounded by exact
            # pending requests; claims, rejection and request changes still
            # remove the corresponding proof. Keep the original bound for
            # transient/other observations (including Q3).
            if len(self.native_readiness) > 4096:
                unbound = [job for job, proof in self.native_readiness.items() if not proof.get('pending_preparation')]
                for job in unbound[:max(0, len(unbound)-4096)]:
                    del self.native_readiness[job]
        return changed

    def _native_worker_facts(self, jobs=None):
        from .rpe_q3_coordinator import rpc_lock

        with rpc_lock(self.native_readiness_lock):
            after = time.monotonic() - NATIVE_READINESS_SECONDS
            records = (self.native_readiness.items() if jobs is None
                       else ((job, self.native_readiness.get(job)) for job in jobs))
            return {job: proof['facts'] for job, proof in records
                    if proof is not None and (proof.get('reusable') or proof['checked_at'] > after)
                    and proof['facts'] is not None
                    and (not proof.get('pending_preparation') or self._native_preparation_request_pending(job, proof))}

    def _prefetch_candidates(self, host, value):
        """Deliver metadata work before the native worker asks for an allocation."""
        profile = self.distributed.get('local_worker') or {}
        if not self._native_readiness_enabled(host):
            raise ValueError('Prefetch requires the independent PBS worker profile')
        if value.get('source_sha') != self.optimizer_source:
            raise ValueError('Worker fixed SOURCE differs')
        limit = value.get('limit')
        q3_limit = value.get('q3_limit', limit)
        fingerprints = value.get('host_fingerprints') or {}
        inflight = value.get('readiness_inflight') or {}
        scope = value.get('prefetch_scope')
        separate_preparation = (value.get('separate_preparation') is True
                                and profile.get('parallel_hchain_readiness') is True)
        refresh_due = value.get('audit_readiness_refresh') or {}
        if (type(limit) is not int or limit < 0 or type(q3_limit) is not int or q3_limit < 0
                or not isinstance(fingerprints, dict) or not isinstance(inflight, dict)
                or not isinstance(refresh_due, dict)):
            raise ValueError('Invalid readiness offer')

        def stopping():
            return (self.state.closed or self.state.failure
                    or (self.run_dir/'STOP_REQUESTED.json').exists()
                    or self._controller_rollover_requested())

        if stopping():
            return dict(stop=True, eligibility_challenges=[])
        if AuditPilot.unified_binding(profile) is not None:
            fingerprints = {**self._native_worker_facts(), **fingerprints}
            refresh_due = {}  # A fixed observation no longer ages out of this allocation's queue.
        policy, error = self._host_admission_policy()
        admission = self._host_admission(host, policy, error)
        challenges = []
        if (limit and value.get('accepting_new_jobs') is True and admission['accepting']
                and admission['max_slots'] != 0 and not getattr(self, 'hchain_priority_pending', False)):
            ordinary_limit = min(limit, profile.get('slots', limit))
            if scope != 'preparation':
                # Read a recent view if another poll is committing. The
                # selector still verifies queued state and request identity.
                if self.state.cv.acquire(blocking=False):
                    try:
                        index = self.state.tasks
                        self.prefetch_tasks = ((index.read_generation().q3 or ()) if isinstance(index, TaskIndex)
                                               else tasks_with_status(self.state, 'QUEUED'))
                    finally:
                        self.state.cv.release()
                if q3_limit:
                    challenges = self._independent_q3_challenge(host, fingerprints, limit=min(q3_limit, ordinary_limit),
                                                                inflight=inflight, tasks=self.prefetch_tasks)
                self.prefetch_q3_challenges[host] = (time.monotonic(), challenges)
            if scope != 'q3':
                preparation_limit = limit if scope == 'preparation' else ordinary_limit
                preparation = self._pending_preparation_challenges(host, preparation_limit, fingerprints=fingerprints,
                    inflight=inflight, advisory=not separate_preparation,
                    **({'refresh_due': refresh_due} if refresh_due else {}),
                    **({'max_challenges': limit} if scope == 'preparation' else {}))
                challenges = challenges + preparation
        if stopping():
            return dict(stop=True, eligibility_challenges=[])
        return dict(stop=False, host_admission=admission, eligibility_challenges=challenges,
                    **({'separate_preparation': True} if separate_preparation else {}))

    def _poll(self, host, value):
        startup = getattr(self, 'startup_history', None)
        first = startup.first_poll() if startup and startup.poll_pending else None
        started = checkpoint = time.monotonic()
        cpu_started=time.thread_time()
        phases = {}
        claim_timings = {}
        def mark(phase):
            nonlocal checkpoint
            now = time.monotonic()
            phases[phase] = now-checkpoint
            checkpoint = now
        try:
            response = self._poll_prepared(host, value, mark, claim_timings)
            if (host == 'local' and getattr(self, '_controller_rollover_part', None) is not None
                    and not getattr(self, '_controller_poll_ready', False)
                    and not value.get('observe_only') and not response.get('stop')
                    and not response.get('dispatch_deferred')):
                from .rpe_q3_worker import diagnostic_atomic

                try:
                    self._controller_poll_ready = diagnostic_atomic(self.run_dir/'distributed'/'ENDPOINT.json',
                        dict(url=self.controller_url, pid=os.getpid(), source=self.optimizer_source,
                             controller_source=self.controller_source, local_poll_ready=True))
                except OSError:
                    pass  # The next poll can confirm readiness again.
            return response
        finally:
            seconds = time.monotonic()-started
            if first:
                startup.finish('first_poll', first, host_id=host, observe_only=value.get('observe_only') is True)
            if seconds >= 2:
                mark('reply')
                self.log(event='POLL_PHASE_TIMING', host_id=host, seconds=seconds, phases=phases,
                         thread_cpu_seconds=time.thread_time()-cpu_started,
                         observe_only=value.get('observe_only') is True,
                         **({'claim_breakdown':claim_timings} if claim_timings else {}))

    def _dispatch_stop_pending(self):
        """Check the intake fence without cancelling queued work."""
        return (self.run_dir/'STOP_REQUESTED.json').exists() or (
            getattr(self, '_local_controller_rollover', False) and self._controller_rollover_requested())

    def _replay_assignments(self, host, report, receipts, limit, owner_snapshot):
        if not limit:
            return []
        durable = {tuple(receipt) for receipt in receipts
                   if isinstance(receipt, list) and len(receipt) == 3
                   and all(isinstance(field, str) for field in receipt)}

        def missing(row):
            return (row['job_id'], row['attempt_id'], row['request_sha256']) not in durable and (
                self._belongs_to_resource_offer(row, host, report))

        if owner_snapshot is not None:
            pending = self.native_claim_pending
            owners = {row['job_id']: row['attempt_id'] for row in owner_snapshot
                      if row['state'] == 'ASSIGNED' and row['job_id'] not in pending and missing(row)}
        else:
            # Older/remote pollers still reconcile from the durable queue.
            with self.store._connection() as db:
                rows = db.execute(
                    "SELECT job_id,host_id,attempt_id,request_sha256,state,detail FROM jobs "
                    "WHERE host_id=? AND state='ASSIGNED' ORDER BY enqueued_epoch,job_id LIMIT ?",
                    (host, -1 if durable or (report.get('pbs') or {}).get('allocation_token') else limit))
                owners = {row['job_id']: row['attempt_id'] for row in rows if missing(dict(row))}
            owners = dict(list(owners.items())[:limit])
        if not owners:
            return []
        replay = [row for job, row in self.store.rows_for(owners).items()
                  if row['state'] == 'ASSIGNED' and owners[job] == row['attempt_id'] and missing(row)]
        replay.sort(key=lambda row: (row['enqueued_epoch'], row['job_id']))
        assignments = []
        if replay:
            self._sync_ledger()
        for row in replay[:limit]:
            self._publish_launch_marker(row)
            assignments.append(self._assignment(row))
        return assignments

    def _poll_prepared(self, host, value, mark, claim_timings):
        """Plan against current offers, then commit only live claims."""
        from . import rpe_keeper_handoff as keeper
        prep_limit = keeper.preparation_limit(getattr(self, '_controller_rollover_part', None))
        from . import rpe_q3_coordinator as Q
        s = self.state
        poll_started = time.monotonic()
        if value.get('source_sha') != self.optimizer_source: raise ValueError('Worker fixed SOURCE differs')
        slots = value['slots']
        if type(slots) is not int or slots < 0: raise ValueError('Nonnegative free slots required')
        report = value.get('resource_report') or {}
        pbs_offer = report.get('pbs') or {}
        pool = pbs_offer.get('resource_pool')
        pilot_profile = self.distributed.get('local_worker') or {}
        unified = host == 'local' and AuditPilot.unified_binding(pilot_profile) is not None
        live_offer = report.get('pbs_live_headroom') or {}
        offered = ()
        live_budget = None
        if (unified and pool is None and type(live_offer.get('free_bytes')) is int
                and type(live_offer.get('guard_bytes')) is int
                and live_offer['free_bytes'] > live_offer['guard_bytes']):
            offered = live_offer.get('jobs') or ()
            # A controller-only overlay may still import an older fixed module.
            budget_type = getattr(AuditPilot, 'LiveSelectionBudget', None)
            if slots and offered and budget_type is not None:
                live_budget = budget_type.from_offer(live_offer)
        buffered = (self.distributed.get('pbs_ready_buffer') is True and pool is not None
                    and pbs_offer.get('ready_buffer') is True and pbs_offer.get('launch_fit') is True)
        from .rpe_pbs import standby_capacity
        standby_waves = self.distributed.get('pbs_standby_waves')
        buffer_slots, buffer_memory = standby_capacity(pool, standby_waves) if buffered else (0, 0)
        delivery_slots = slots + buffer_slots
        fingerprints = value.get('host_fingerprints') or {}
        errors = value.get('readiness_errors') or {}
        if not isinstance(fingerprints, dict) or not isinstance(errors, dict):
            raise ValueError('Host readiness must map job IDs to current facts or errors')
        checked_at = value.get('native_readiness_checked_at')
        native_readiness = isinstance(checked_at, dict) and self._native_readiness_enabled(host)
        retryable_offer = native_readiness and not value.get('observe_only')
        deadline = None
        if retryable_offer and slots and self.pbs_manager is None and not self.distributed.get('relay'):
            deadline = poll_started + _DIRECT_OFFER_SECONDS - _NATIVE_POLL_QUEUE_WAIT_SECONDS

        def expired():
            Q.rpc_remaining()
            return deadline is not None and time.monotonic() >= deadline

        def defer_offer(phase, assignments=(), *, reason='QUEUE_LOCK_BUSY'):
            # No new attempt was committed. The worker can release this
            # offer as soon as it receives the normal reply. Replay any
            # owner from an earlier poll that was already found.
            return dict(assignments=list(assignments), stop=False, dispatch_deferred=reason,
                        deferred_phase=phase,
                        eligibility_challenges=[], capacity_feedback=self._dispatch_capacity_feedback(host))

        dedicated_q3_prefetch = native_readiness and value.get('native_prefetch_active') is True
        dedicated_preparation_prefetch = (native_readiness
                                          and value.get('native_preparation_prefetch_active') is True
                                          and pilot_profile.get('parallel_hchain_readiness') is True)

        published_dispatch = (live_budget is not None and dedicated_preparation_prefetch
                              and self.pbs_manager is None and self._independent_local_host(host))
        using_published_queue = False
        published_q3_revision = None
        published_kappa = None
        planned_ranks = getattr(self, 'hchain_preparation_priority', None)
        dispatch_queue_version = None

        def dispatch_snapshot():
            nonlocal dispatch_queue_version, using_published_queue, published_q3_revision, published_kappa
            if deadline is None:
                return self._ready_queue_snapshot(defer_if_busy=retryable_offer), 'QUEUE_LOCK_BUSY'
            if published_dispatch:
                published = self._published_native_offer_snapshot(offered, live_budget, errors)
                if published is not None:
                    snapshot, published_q3_revision, published_kappa = published
                    using_published_queue = True
                    claim_timings.update(queue_snapshot_scope='PUBLISHED_READY',
                                         queue_snapshot_rows=len(snapshot[1]))
                    return snapshot, 'QUEUE_LOCK_BUSY'
            # The dedicated prefetch lanes refresh missing proofs without
            # relying on the full list in the ordinary poll reply.
            preferred = offered if live_budget is not None and dedicated_preparation_prefetch else ()
            snapshot, reason, cache_used, dispatch_queue_version = self._native_offer_snapshot(
                preferred, deadline, background=published_dispatch,
                wait_for_ready=published_dispatch and any(job in fingerprints for job in preferred))
            if snapshot is not None:
                claim_timings['queue_snapshot_scope'] = (
                    'REUSED_FULL' if dispatch_queue_version is not None and cache_used
                    else 'PREPARATION_CACHE' if cache_used else 'FULL')
                claim_timings['queue_snapshot_ready_cache'] = cache_used
                claim_timings['queue_snapshot_reused'] = dispatch_queue_version is not None and cache_used
                claim_timings['queue_snapshot_rows'] = len(snapshot[1])
            return snapshot, reason

        if native_readiness:
            self._record_native_readiness({
                job: dict(request_sha256=facts.get('request_sha256'), facts=facts, checked_at=checked_at[job])
                for job, facts in fingerprints.items() if job in checked_at and isinstance(facts, dict)})
        inflight = value.get('readiness_inflight') if self._independent_local_host(host) else None
        if not isinstance(inflight, dict):
            inflight = {}
        host_capacity = value.get('capacity')
        if host_capacity is not None and (type(host_capacity) is not int or host_capacity < 0):
            raise ValueError('Nonnegative host capacity required')
        with Q.rpc_lock(self.worker_contact_lock):
            self.worker_contact[host] = time.time()
        # Profile and request validation are independent of queue ownership.
        preparation_reports = (None if native_readiness else
                               self._check_pending_preparation_reports(host, fingerprints, errors))
        mark("validate_preparation_reports")
        admission_policy, admission_error = self._host_admission_policy()
        # The background queue observer and the claim transaction refresh the
        # independent PBS plan. Only an uninitialized cache needs a read here.
        owner_snapshot = None
        if self._independent_local_host(host):
            if (self.distributed.get('local_worker') or {}).get('prefetch_before_poll') is True:
                owner_snapshot = self.store.cached_owned_rows()
            if owner_snapshot is None:
                owner_snapshot = self.store.owned_rows()
        owned = self._owned_attempts(owner_snapshot) if owner_snapshot is not None else self._owned_attempts()
        mark('load_ownership')
        if expired():
            return defer_offer('load_ownership', reason='OFFER_EXPIRED')
        def publish_offer():
            admission = self._host_admission(host, admission_policy, admission_error)
            new_slots = self._host_new_slots(host, slots, admission, owned=owned)
            observation = dict(epoch=time.time(), poll_started=poll_started, slots=new_slots, reported_slots=slots,
                               capacity=host_capacity, host_admission=admission,
                               accepting_new_jobs=value.get('accepting_new_jobs', True),
                               observed_monotonic=time.monotonic(),
                               owned_at_offer=[row['attempt_id'] for row in self._resource_owners(host, owned, report)],
                               resource_report=value.get('resource_report'),
                               live_reselection=live_budget is not None,
                               native_readiness=native_readiness,
                               cached_prefixes=value.get('cached_prefixes', []),
                               host_fingerprints=fingerprints, readiness_errors=value.get('readiness_errors'))
            with Q.rpc_lock(self.worker_contact_lock):
                previous = self.hosts.get(host)
                if previous is not None and poll_started < previous.get('poll_started', float('-inf')):
                    return previous['host_admission'], False
                self.hosts[host] = observation
            if previous is None:
                self.log(event='HOST_FIRST_POLL', host_id=host, capacity=host_capacity)
            return admission, True

        if native_readiness:
            admission, recorded = publish_offer()
            # Normally an observation needs no queue operations. Keep the
            # established STOP reconciliation on the exceptional path.
            stopping = self._dispatch_stop_pending() and self._user_stop_requested()
            if s.cv.acquire(blocking=False):
                try:
                    s.cv.notify_all()
                finally:
                    s.cv.release()
        else:
            with self._defer_progress(), self._rpc_queue_lock('/v1/poll', host, phase='record_offer'):
                stopping = self._user_stop_requested()
                admission, recorded = publish_offer()
                s.cv.notify_all()
        if not recorded:
            return dict(assignments=[], stop=False, host_admission=admission, eligibility_challenges=[],
                        capacity_feedback=self._dispatch_capacity_feedback(host))
        mark("record_offer")
        if not stopping and expired():
            return defer_offer('record_offer', reason='OFFER_EXPIRED')
        if native_readiness:
            self._schedule_live_ready_feedback(host)
        try:self._schedule_preparation_observations(host, value.get('resource_report'))
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
            self.log(event='PREPARATION_RESOURCE_OBSERVATION_FAILED', host_id=host, reason=str(error))
        mark("learn_preparation_resources")
        if native_readiness:
            fingerprints = {job: facts for job, facts in self._native_worker_facts().items() if job not in errors}
            if not stopping:
                self._schedule_preparation_publication(host, errors, poll_started=poll_started)
        else:
            self._refresh_pending_preparation(host, preparation_reports, poll_started=poll_started)
        mark("publish_preparation_readiness")
        if not stopping and expired():
            return defer_offer('publish_preparation_readiness', reason='OFFER_EXPIRED')
        new_slots = self._offer_free(host, admission_policy, admission_error, owned=owned, current_poll=poll_started)
        may_probe = (not stopping and not s.failure and not s.closed and admission['accepting']
                     and admission['max_slots'] != 0 and value.get('accepting_new_jobs', True)
                     and (self._offer_fresh(host) or self._inflight_direct_offer(host, poll_started))
                     and ((value.get('resource_report') or {}).get('storage') or {}).get('accepting_new_jobs', True))
        probe_slots = max(new_slots, buffer_slots)
        if may_probe and not getattr(self,'hchain_priority_pending',False):
            self._refresh_resume_q3_rechecks(host)
        mark("resume_q3_rechecks")
        if not stopping and expired():
            return defer_offer('resume_q3_rechecks', reason='OFFER_EXPIRED')
        if dedicated_preparation_prefetch:
            # The worker already receives these challenges through /v1/prefetch.
            # Ordinary claims still check the current exact proof independently.
            pending_challenges = []
        elif may_probe and self._independent_local_host(host):
            refresh_due = value.get('audit_readiness_refresh') or {}
            pending_challenges = self._pending_preparation_challenges(host, probe_slots, fingerprints=fingerprints,
                inflight=inflight, **({'refresh_due':refresh_due} if isinstance(refresh_due,dict) and refresh_due else {}))
        else:
            pending_challenges = self._pending_preparation_challenges(host, probe_slots) if may_probe else []
        readiness_headroom = (value.get('resource_report') or {}).get('readiness_headroom_limit')
        if (may_probe and self._independent_local_host(host)
                and not getattr(self, 'hchain_priority_pending', False)
                and (readiness_headroom is not None or not new_slots
                     or self._independent_hchain_host(host) and not self._host_has_executing_q3(host, owned))):
            # Keep the next metadata wave available even while Q3 runs.
            lookahead = readiness_headroom
            if lookahead is None:
                lookahead = max(1, min(self._host_readiness_limit(host), max(new_slots, host_capacity or 1)))
            last = self.prefetch_q3_challenges.get(host)
            if last is not None and time.monotonic() - last[0] <= 5:
                # These are hints only. The dispatch below uses current row
                # identities, readiness proofs and ownership for its claim.
                q3_hints = [item for item in last[1] if item['job_id'] not in fingerprints
                            and (item['job_id'] not in inflight
                                 or item['request_sha256'] != inflight[item['job_id']])][:lookahead]
            elif not dedicated_q3_prefetch:
                q3_hints = self._independent_q3_challenge(
                    host, fingerprints, limit=lookahead, **({'inflight': inflight} if inflight else {}))
            else:
                # The worker's background request already builds this wave.
                # A stale hint should not repeat metadata IO on the claim path.
                q3_hints = []
            pending_challenges = q3_hints + pending_challenges
        mark("prepare_readiness_challenges")
        if not stopping and expired():
            return defer_offer('prepare_readiness_challenges', reason='OFFER_EXPIRED')
        observed_only = value.get('observe_only') is True
        if observed_only:
            # Discovery never reserves work. Reuse the last claim's
            # Q3 challenges and keep fresh preparation checks moving.
            previous = getattr(s, 'queue_probe_hints', {}).get(host, ())
            if may_probe and new_slots and previous:
                current = self.store.attempt_owners(item['job_id'] for item in previous)
                for item in previous:
                    row = current.get(item['job_id'])
                    if row is None or (row['request_sha256'] == item['request_sha256'] and
                            (row['state'] == 'QUEUED' or
                             row['state'] == 'UNKNOWN' and item.get('prelaunch_recovery_probe'))):
                        pending_challenges.append(item)
            self._timing_queue()
            return dict(assignments=[], stop=False,
                host_admission=dict(accepting=False, reason='USER_REQUESTED_STOP') if stopping else admission,
                eligibility_challenges=pending_challenges,
                capacity_feedback=self._dispatch_capacity_feedback(host))
        # Recover provably unstarted requests before taking the queue snapshot,
        # so a fresh compatible offer can immediately claim the recovered job.
        if may_probe:
            # UNKNOWN ownership can itself account for every slot. Requeue
            # failures even with zero slots; the ordinary next offer still
            # governs actual launch capacity.
            # Same-node independent searches run a single recovery scan
            # alongside ordinary dispatch. Preserve the remote/legacy
            # protocol's immediate recovery and the same retry conditions.
            if native_readiness or host == 'local' and self.distributed.get('local_result_manifest') is True:
                self._schedule_local_technical_q3_recovery()
            else:
                with s.cv:
                    scan = time.monotonic() >= getattr(s, 'technical_q3_scan_after', 0)
                    if scan:
                        s.technical_q3_scan_after = time.monotonic()+5
                if scan:
                    began = time.monotonic()
                    try:
                        self._recover_technical_q3()
                    finally:
                        self._technical_q3_scan_done(began)
        mark("technical_q3_recovery")
        if not stopping and expired():
            return defer_offer('technical_q3_recovery', reason='OFFER_EXPIRED')
        if may_probe and new_slots:
            pending_challenges.extend(self._local_prelaunch_challenges(host, new_slots) if native_readiness
                                      else self._prelaunch_recovery_challenges(host, new_slots, fingerprints))
        mark("prelaunch_recovery")
        queue = rows = None
        if may_probe and (new_slots or buffer_slots) and not published_dispatch:
            snapshot, reason = dispatch_snapshot()
            if snapshot is None:
                mark('queue_snapshot')
                return defer_offer('queue_snapshot', reason=reason)
            queue, rows = snapshot
            mark('queue_snapshot')
            self._refresh_capacity(admission_policy, admission_error, queue=queue, rows=rows, owned=owned,
                                   current_offer=(host, poll_started))
        mark("match_capacity")
        if not stopping and expired():
            return defer_offer('match_capacity', reason='OFFER_EXPIRED')
        dispatch_waits = {}
        def wait(task, reason):
            dispatch_waits[task.job.name] = reason
        def reply(*, probe_rows=(), **fields):
            def expired_reply():
                if (not fields.get('assignments') and not fields.get('stop')
                        and (fields.get('host_admission') or {}).get('accepting') is not False):
                    return defer_offer('reply', reason='OFFER_EXPIRED')
                return dict(fields, eligibility_challenges=[], capacity_feedback=self._dispatch_capacity_feedback(host))

            if expired():
                return expired_reply()
            existing=fields.get('eligibility_challenges',[])
            challenges = {item['job_id']:item for item in existing+pending_challenges}
            is_pbs = self.pbs_manager is not None and host in self.pbs_manager.configured
            prioritize_q3 = is_pbs or self._independent_hchain_host(host)
            independent = self._independent_local_host(host)
            if dedicated_q3_prefetch:
                probe_rows = [row for row in probe_rows
                              if row['request']['route']['kind'] not in Q3_EXECUTION_ROUTE_KINDS]
            if published_dispatch:
                probe_rows = [row for row in probe_rows if not row['request'].get('preparation')]
            if independent and probe_rows:
                # Filter before sizing/advancing the metadata window. A
                # blocked preparation or a held method cannot use a native
                # readiness lane that a startable Q3 needs.
                candidates = []
                for row in probe_rows:
                    if expired():
                        return expired_reply()
                    task = s.tasks.get(self.run_dir/'jobs'/row['method']/row['job_id'])
                    if (task is None or task.status != 'QUEUED' or row['state'] != 'QUEUED'
                            or inflight.get(row['job_id']) == row['request_sha256']
                            or row['method'] in self.pbs_held_methods
                            or not self._fits_host_preparation_forecast(host, row)
                            or (task.rule['kind'] == 'preparation' and not self._task_ready(task, row, verify=False))):
                        continue
                    candidates.append(row)
                probe_rows = candidates
            if probe_rows:
                # Workers verify the exact release during their metadata
                # check. Keep a slow host from holding the shared lock
                # while the controller validates every waiting request.
                start = self.poll_probe_offsets.get(host, 0) % len(probe_rows)
                limit = min(len(probe_rows), max(new_slots, self._host_readiness_limit(host)))
                rotated = probe_rows[start:]+probe_rows[:start]
                if independent:
                    with self._rpc_queue_lock('/v1/poll', host, phase='reply_readiness',
                                              defer_if_busy=retryable_offer) as acquired:
                        running = [task.proposal for task in tasks_with_status(s, 'RUNNING')] if acquired else None
                    if running is None:
                        ordered = []
                    else:
                        upper, surplus = self._upper_grid_backfill(host, queue, rows, running)
                        ordered = sorted(rotated, key=lambda row: (
                            not self._fits_host_task_class(host, row),
                            row['job_id'] in surplus, row['job_id'] in upper))
                else:
                    ordered = self._prioritize_probe_classes(host, rotated, len(probe_rows), new_slots)
                window = hchain_q3_probe_window(ordered, 0, limit) if prioritize_q3 else ordered[:limit]
                for row in window:
                    if expired():
                        return expired_reply()
                    try:
                        if self._preparation_request(row['request']) is not None:
                            task=s.tasks.get(self.run_dir/'jobs'/row['method']/row['job_id'])
                            if task is None or not self._task_ready(task,row):continue
                        challenge = self._assignment(row, host_id=host)
                    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                        self.log(event='HOST_PROBE_INPUT_UNAVAILABLE', host_id=host,
                                 job=row['job_id'], reason=str(error))
                        continue
                    challenge.pop('attempt_id', None)
                    challenges[challenge['job_id']] = challenge
                self.poll_probe_offsets[host] = (start+limit) % len(probe_rows)
            if may_probe and probe_slots and is_pbs:
                for challenge in self._pbs_q3_challenges(host, fingerprints, challenges, probe_slots):
                    challenges[challenge['job_id']] = challenge
            fields['eligibility_challenges'] = list(challenges.values())
            if is_pbs:
                fields['eligibility_challenges'].sort(
                    key=lambda item: item['request']['route']['kind'] not in Q3_EXECUTION_ROUTE_KINDS)
            elif prioritize_q3:
                items = fields['eligibility_challenges']
                fields['eligibility_challenges'] = hchain_q3_probe_window(items, 0, len(items))
            if expired():
                return expired_reply()
            with self._rpc_queue_lock('/v1/poll', host, phase='reply',
                                      defer_if_busy=retryable_offer) as acquired:
                if acquired and self.hosts[host]['poll_started'] == poll_started:
                    hints = getattr(s, 'queue_probe_hints', None)
                    if hints is None:
                        hints = s.queue_probe_hints = {}
                    hints[host] = tuple(item for item in fields['eligibility_challenges']
                                        if not self._preparation_request(item['request'])
                                        or item.get('prelaunch_recovery_probe'))
                    observations = dict(getattr(s, 'dispatch_wait_observations', {}))
                    observations[host] = (poll_started, dict(dispatch_waits))
                    s.dispatch_wait_observations = observations
            self._timing_queue()
            return dict(fields, capacity_feedback=self._dispatch_capacity_feedback(host))
        # Reconcile a lost response with the original owner, including on
        # the first poll after a restart. Known receipts require no SQL read.
        is_pbs = self.pbs_manager is not None and host in self.pbs_manager.configured
        assignments = self._replay_assignments(host, report, value.get('durable_assignments', ()),
                                               delivery_slots, owner_snapshot if native_readiness else None)
        mark('replay_assignments')
        if stopping:
            return reply(assignments=assignments, stop=False,
                         host_admission=dict(accepting=False,reason='USER_REQUESTED_STOP'))
        journal = getattr(self.store, 'ledger_journal', None)
        if journal is not None and journal.report_allocation_pause():
            return reply(assignments=assignments, stop=False,
                         host_admission=dict(accepting=False, reason='PBS_LEDGER_JOURNAL_RETRY'))
        if getattr(self,'hchain_priority_pending',False):
            # Existing attempts may be replayed and all completions remain accepted.
            # No new scientific owner is created before the rank table is ready.
            return reply(assignments=assignments,stop=False,host_admission=admission,eligibility_challenges=[])
        if (self.pbs_manager and pool is not None
                and self.pbs_manager.replacement_fenced(host,pbs_offer.get('job_id'))):
            return reply(assignments=assignments,stop=False,host_admission=admission,
                         eligibility_challenges=[])
        if (not new_slots and not (buffer_slots and may_probe)) or (published_dispatch and len(assignments) >= slots):
            return reply(assignments=assignments, stop=False, host_admission=admission,
                        eligibility_challenges=[])
        if queue is None:
            snapshot, reason = dispatch_snapshot()
            if snapshot is None:
                mark('queue_snapshot')
                return defer_offer('queue_snapshot', assignments, reason=reason)
            queue, rows = snapshot
            if published_dispatch:
                mark('queue_snapshot')
                self._refresh_capacity(admission_policy, admission_error, queue=queue, rows=rows, owned=owned,
                                       current_offer=(host, poll_started))
                mark('match_published_capacity')
        if s.failure or s.closed: return reply(assignments=assignments, stop=False, host_admission=admission)
        eligible, challenges = [], []
        skipped = False
        offered_ids = set(offered) if using_published_queue else ()
        replacement_preparations = Counter()
        if native_readiness:
            fingerprints = {job: facts for job, facts in self._native_worker_facts(rows).items()
                            if job not in errors and rows[job]['request_sha256'] == facts['request_sha256']}
        scan = _EligibilityScan(Q.rpc_request(), fingerprints if using_published_queue else None)
        mark("load_queue")
        for index, task in enumerate(queue):
            scan.check_rpc(index, task.job.name)
            if deadline is not None and time.monotonic() >= deadline:
                claim_timings['eligibility'] = scan.summary()
                mark('check_eligibility')
                return defer_offer('check_eligibility', assignments, reason='OFFER_EXPIRED')
            row = rows.get(task.job.name)
            if row is None or row['state'] != 'QUEUED' or row['method'] in self.pbs_held_methods:
                continue
            if row['job_id'] in getattr(self,'resume_q3_rechecks',{}):
                wait(task, 'CONTROLLER_READINESS_RECHECK_WAIT')
                skipped=True
                continue  # requires the fresh controller proof, not just an old worker fact
            if not self._host_supports_stage(host, row['request']):
                wait(task, 'HOST_STAGE_UNSUPPORTED')
                skipped = True
                continue
            if not self._fits_host_walltime(host, row['request']):
                wait(task, 'PBS_REMAINING_TIME_WAIT')
                skipped = True
                continue
            saved = row['eligibility']
            facts = fingerprints.get(row['job_id'])
            if using_published_queue and (facts is None or (
                    not task.demand and task.proposal.get('origin', {}).get('kind') == 'CHAIN_LOOKAHEAD_IF_PREVIOUS_PASSES')):
                # The unproved Q3 rows are present only to keep the shot
                # frontier intact. Dedicated readiness still handles them.
                continue
            replacement_stage = ((row['request'].get('preparation') or {}).get('stage')
                                 if using_published_queue and row['job_id'] not in offered_ids else None)
            if replacement_stage is not None and replacement_preparations[replacement_stage] >= new_slots:
                continue
            preparation = self._preparation_request(row['request'])
            if (preparation is None and self._relocated_host_profile(host,saved)
                    and self.distributed.get('live_q3_readiness') is True):
                self._live_eligibility(row['request'],row['job_id'],saved,blocking=False,
                                       previous=saved,host=host,prefetch=True)
                wait(task, 'CONTROLLER_READINESS_RECHECK_WAIT')
                skipped=True
                continue  # keep reservation until the fresh host proof is published
            # Live evidence is bound to the immutable request at reservation
            # and claim requires this host's current exact fingerprint.
            # A host without a stored PASS still goes through live readiness.
            saved_host = saved and 'input_hashes' in saved and host in saved['eligible_host_ids']
            matched = (saved_host and isinstance(facts, dict)
                       and (facts.sha256 if isinstance(facts, _NativeFacts) else Q.digest(facts))
                       == saved['host_fingerprints'].get(host))
            if (row['detail'].get('prelaunch_recovery') is True
                    or preparation is not None and saved is not None
                    or (saved_host and (facts is None or matched))):
                decision = saved
            else:
                # Queue admission bound the fixed controller SOURCE. The
                # claim still needs this worker's matching current facts.
                decision = self._eligibility_for(row['request'], row['job_id'], blocking=False,
                                                 previous=saved, host=host, queued=True)
            if decision != saved or not self.store.eligible(
                    row['request'], decision, request_sha256=row['request_sha256']):
                with s.cv:
                    current = self.store.row(row['job_id'])
                    if (task.status != 'QUEUED' or current['state'] != 'QUEUED'
                            or current['eligibility'] != saved or self._user_stop_requested()):
                        continue
                    if not self.store.set_eligibility(row['job_id'], decision):
                        self.eligibility_holds[row['job_id']] = decision
                        task.error = 'HOST_ELIGIBILITY_HOLD'
                        ConcurrentExecutor._cancel(self, task)
                        skipped = True
                        continue
                    self.eligibility_holds.pop(row['job_id'], None)
                    set_task_supply_hosts(s,task,None if decision is None else frozenset(decision['eligible_host_ids']))
                    row = rows[row['job_id']] = dict(row, eligibility=decision)
            if decision is not None and host not in decision['eligible_host_ids']:
                wait(task, 'HOST_ELIGIBILITY_WAIT')
                skipped = True
                continue
            # A saved PASS without current worker facts only needs a
            # challenge. Recomputing the same controller decision cannot
            # turn it into a claimable worker proof.
            # Membership was checked above. Only this offer's exact saved
            # decision can reuse the digest. Fresh native facts and the
            # transactional claim below still make independent checks.
            if (decision is not None and facts is None) or not (
                    (matched and decision is saved) or self.store.eligible(
                        row['request'], decision, host, fingerprints, row['job_id'],
                        request_sha256=row['request_sha256'])):
                # Metadata challenge only: no attempt ID, reservation
                # transition, LAUNCH or scientific execution occurs.
                if row['job_id'] not in self.preparation_pending:
                    challenges.append(row)
                wait(task, 'WORKER_READINESS_ERROR' if row['job_id'] in errors else 'WORKER_READINESS_CHECK_WAIT')
                skipped = True
                continue
            if not self._fits_host_task_class(host, dict(row, eligibility=decision)):
                wait(task, 'RESOURCE_CLASS_OR_FORECAST_WAIT')
                skipped = True
                continue
            if task.rule['kind']=='preparation' and not self._task_ready(task,row,scan=scan):
                wait(task, 'PREPARATION_DEPENDENCY_OR_ARTIFACT_WAIT')
                skipped=True
                continue
            conditional = task.proposal.get('origin', {}).get('kind') == 'CHAIN_LOOKAHEAD_IF_PREVIOUS_PASSES'
            if skipped and conditional and not task.demand:
                wait(task, 'LOOKAHEAD_PREDECESSOR_WAIT')
                continue
            eligible.append(task)
            if replacement_stage is not None:
                # Check at most one offer's worth of verified replacements
                # per preparation stage. Bad rows don't consume the window.
                replacement_preparations[replacement_stage] += 1
        claim_timings['eligibility'] = scan.summary()
        mark('check_eligibility')
        if self.pbs_manager is not None:
            starting = self.pbs_manager.startup_jobs(except_host=host)
            eligible = [task for task in eligible if task.job.name not in starting]
            starting = self.pbs_manager.startup_jobs()
            queue = [task for task in queue if task.job.name not in starting]
        reserved_for_preferred = self._preferred_ready_jobs(
            host, queue, admission_policy, admission_error, rows=rows)
        if reserved_for_preferred:
            skipped_preferred = False
            remaining_tasks = []
            for task in eligible:
                if task.job.name in reserved_for_preferred:
                    skipped_preferred = True
                    continue
                if (skipped_preferred and not task.demand and
                        task.proposal.get('origin', {}).get('kind') == 'CHAIN_LOOKAHEAD_IF_PREVIOUS_PASSES'):
                    continue
                remaining_tasks.append(task)
            eligible = remaining_tasks
        # Direct workers may poll before the other hosts are observed.
        # One bounded discovery interval allows simultaneous free
        # offers to arrive; it never waits for a busy host to finish.
        rank = self._host_rank(host)
        if s.allocation_auto and rank > 0 and eligible:
            higher = [h for group in self.allocation_config['priority_groups'][:rank] for h in group]
            unknown = [h for h in higher if h not in self.hosts]
            # Start once at this host's first eligible poll, rather
            # than at controller startup (planning/placement can be
            # slow). Any higher-group observation ends discovery:
            # an absent third host cannot delay known surplus work.
            now = time.monotonic()
            since = s.allocation_discovery.setdefault(host, now)
            if (unknown and not any(h in self.hosts for h in higher) and
                    now-since < self.allocation_config['discovery_grace_seconds']):
                def needs_discovery(task):
                    row = rows.get(task.job.name)
                    decision = row['eligibility'] if row else None
                    return decision is None or bool(set(unknown).intersection(decision['eligible_host_ids']))

                eligible = [task for task in eligible if not needs_discovery(task)]
                if not eligible:
                    return reply(assignments=assignments, stop=False, probe_rows=challenges,
                                 host_admission=admission, waiting_for_discovery=unknown)
        # Prefix locality is considered only among eligible hosts for
        # the same first dispatchable task, never an unsupported host.
        if eligible and time.monotonic()-eligible[0].enqueue < self.distributed.get('affinity_wait_seconds', .2):
            first = rows.get(eligible[0].job.name)
            if first and not self._preparation_request(first['request']) and (key := Q.prefix_key(first['request'])) not in value.get('cached_prefixes', []):
                preferred = [h for h, info in self.hosts.copy().items() if h != host and info['slots'] > 0
                    and self._host_rank(h) <= self._host_rank(host)
                    and self._host_new_slots(h, info.get('reported_slots', info['slots']),
                        self._host_admission(h, admission_policy, admission_error)) > 0
                    and time.time()-info['epoch'] < 2 and key in info['cached_prefixes']
                    and self._host_supports_stage(h, first['request'])
                    and self._fits_host_walltime(h, first['request'])
                    and self._fits_host_task_class(h, first)
                    and self.store.eligible(first['request'], first['eligibility'], h,
                                           info.get('host_fingerprints'), first['job_id'])]
                if preferred:
                    eligible = eligible[1:]
        if host == 'local' and self.distributed.get('controller_queue_first'):
            eligible.sort(key=lambda task: not (
                task.rule['kind'] == 'preparation' and task.demand))
            if self._independent_hchain_host(host) and not self._host_has_executing_q3(host, owned):
                first_q3 = next((i for i, task in enumerate(eligible)
                                 if task.rule['kind'] in Q3_EXECUTION_ROUTE_KINDS), None)
                if first_q3 is not None:
                    eligible.insert(0, eligible.pop(first_q3))
        if not eligible:
            return reply(assignments=assignments, stop=False, probe_rows=challenges, host_admission=admission)
        mark('select_assignments')
        if expired():
            return defer_offer('select_assignments', assignments, reason='OFFER_EXPIRED')
        claimed = []
        publications = []
        standby_claimed = standby_cpu = standby_memory = 0
        latest_policy, latest_error = self._host_admission_policy()
        owner_inputs = None
        if self._independent_local_host(host):
            started = time.monotonic()
            with self._advisory_claim_timeout(host, deadline=deadline) as prefetch:
                owner_inputs = self.store.allocation_owner_inputs(row for row in owned if row['host_id'] == host)
            claim_timings['owner_inputs'] = time.monotonic() - started
            if prefetch['busy']:
                for task in eligible:
                    wait(task, 'SQLITE_QUEUE_BUSY_WAIT')
                return reply(assignments=assignments, stop=False, probe_rows=challenges, host_admission=admission)
        if expired():
            return defer_offer('owner_inputs', assignments, reason='OFFER_EXPIRED')
        split_claim = retryable_offer and deadline is not None

        def register_claims(claimed_rows):
            nonlocal standby_claimed
            last_poll, last_waits = getattr(s, 'dispatch_wait_observations', {}).get(host, (poll_started, {}))
            registered = []
            for row in claimed_rows:
                task, standby = planned[row['job_id']]
                if task.status != 'QUEUED' or s.tasks.get(task.job) is not task:
                    # A handoff may release its local waiters during commit.
                    # The exact durable owner can still be recovered by Resume.
                    continue
                registered.append(row)
                transition_task(s,task,'RUNNING'); task.started = True; task.speculative = not task.demand
                s.clock += 1; s.owner_clock[task.owner] = s.clock; s.active += 1
                s.peak_active = max(s.peak_active,s.active)
                self.uncounted.add(task.job)
                s.metrics['launched'] += 1
                s.by_method.setdefault(row['method'],Counter())['launched'] += 1
                if task.speculative: s.metrics['speculative_launched'] += 1
                standby_claimed += int(standby)
                preceding_wait = last_waits.get(row['job_id'])
                publications.append((row,task.view,dict(event='LAUNCH',job=row['job_id'],host_id=host,
                    attempt_id=row['attempt_id'],configuration=task.proposal['configuration_id'],
                    queue_wait_seconds=time.monotonic()-task.enqueue,active=s.active,demand=task.demand,
                    phase='ASSIGNED',pbs_standby=standby,
                    **self._candidate_ready_fields(task.proposal['configuration_id']),
                    provider=(row['request'].get('preparation') or {}).get('provider'),
                    eligible_hosts=(row['eligibility'] or {}).get('eligible_host_ids'),
                    **({'dispatch_scope': claim_timings['queue_snapshot_scope']}
                       if 'queue_snapshot_scope' in claim_timings else {}),
                    **({'previous_dispatch_wait': preceding_wait, 'previous_dispatch_wait_age_seconds':
                        max(0., poll_started-last_poll)} if preceding_wait else {}))))
            return registered

        startup = getattr(self, 'startup_history', None)
        claim_span = None

        def persist_claim(db, *, before_commit=None):
            nonlocal claim_span
            claim_fingerprints = fingerprints
            if native_readiness:
                claim_fingerprints = {job: facts for job, facts in self._native_worker_facts(planned).items()
                                      if job not in errors and expected[job][0] == facts['request_sha256']}
            claim_start = startup_mark() if startup and startup.claim_pending else None
            result = self.store.claim(host, len(planned), value.get('cached_prefixes', []), list(planned),
                host_fingerprints=claim_fingerprints, assignment_details=details, expected=expected,
                expected_owners=owner_snapshot, timings=claim_timings, connection=db,
                offer_deadline=deadline,
                offer_requests={job: claim_rows[job]['request'] for job in planned},
                before_commit=(lambda rows: before_commit(rows, claim_fingerprints)) if before_commit else None)
            # Registration can lose a local waiter to rollover even though
            # SQLite has committed the ASSIGN. A rollback returns no rows.
            if result and claim_start:
                claim_span = startup.committed_claim(claim_start, len(result))
            if claim_timings.get('ownership_snapshot_changed'):
                for task in eligible:
                    if task.status == 'QUEUED':
                        wait(task, 'OWNERSHIP_SNAPSHOT_CHANGED')
            return result

        connection = (self.store.claim_connection(claim_timings, short=False)
                      if self._independent_local_host(host) and not split_claim else nullcontext())
        with self._advisory_claim_timeout(host, deadline=deadline) as claim_status, connection as db, self._rpc_queue_lock(
                '/v1/poll', host, claim_timings=claim_timings, phase='claim',
                defer_if_busy=retryable_offer) as acquired:
            if not acquired:
                return defer_offer('claim', assignments)
            if expired():
                return defer_offer('claim', assignments, reason='OFFER_EXPIRED')
            if planned_ranks is not getattr(self, 'hchain_preparation_priority', None):
                return defer_offer('claim', assignments, reason='QUEUE_SNAPSHOT_CHANGED')
            if dispatch_queue_version is not None and dispatch_queue_version != self._native_queue_version():
                return defer_offer('claim', assignments, reason='QUEUE_SNAPSHOT_CHANGED')
            if using_published_queue and published_kappa is not getattr(s, 'hchain_kappa_priorities', None):
                return defer_offer('claim', assignments, reason='QUEUE_SNAPSHOT_CHANGED')
            if (published_q3_revision is not None and published_q3_revision != s.tasks.queued_q3_revision
                    and any(task.rule['kind'] != 'preparation' for task in eligible)):
                # A newly queued or reclassified Q3 may have moved the
                # grid front after planning. Unrelated preparation changes
                # do not invalidate the Q3 order.
                return defer_offer('claim', assignments, reason='QUEUE_SNAPSHOT_CHANGED')
            snapshot_started = time.monotonic()
            stopping = (stopping if split_claim else self._user_stop_requested())
            stopping = stopping or s.failure or s.closed or getattr(self,'hchain_priority_pending',False)
            stopping = stopping or (self.pbs_manager and pool is not None
                and self.pbs_manager.replacement_fenced(host,pbs_offer.get('job_id')))
            stale = self.hosts[host]['poll_started'] != poll_started
            admission_policy, admission_error = latest_policy, latest_error
            owned_now = ([] if stale or stopping else owned if owner_snapshot is not None
                         else self._owned_attempts())
            host_owners = [row for row in owned_now if row['host_id'] == host]
            if owner_inputs is None:
                owner_rows = self.store.rows_for(row['job_id'] for row in host_owners)
            else:
                owner_rows = {}
                for row in host_owners:
                    payload = owner_inputs.get(self.store.allocation_owner_key(row))
                    if payload is None:
                        # The next poll can account for the new owner without
                        # reading full REQUESTs under the allocation lock.
                        for task in eligible:
                            wait(task, 'OWNERSHIP_SNAPSHOT_CHANGED')
                        stale = True
                        owned_now, host_owners, owner_rows = [], [], {}
                        break
                    owner_rows[row['job_id']] = dict(row, detail=json.loads(row['detail']), **payload)
            planning = time.monotonic()
            claim_timings['owner_snapshot'] = planning - snapshot_started
            standby_owners = {}
            standby_active = 0
            for row in owned_now:
                if row['state'] != 'ASSIGNED':
                    continue
                launch_fit = json.loads(row['detail']).get('pbs_launch_resources') or {}
                if launch_fit.get('standby') is True:
                    standby_owners[row['job_id']] = launch_fit
                    task = s.tasks.get(self.run_dir/'jobs'/row['method']/row['job_id'])
                    standby_active += task is not None and task.status == 'RUNNING'
            unresolved = len(owned_now) - len(standby_owners)
            active = s.active - standby_active
            new_slots = 0 if stale or stopping else self._offer_free(
                host, admission_policy, admission_error, owned=owned_now, current_poll=poll_started)
            remaining = max(0, min(slots-len(assignments), new_slots,
                self.capacity-max(active, unresolved)-len(reserved_for_preferred)))
            resource_pool = pool
            spare_delivery = max(0, delivery_slots-len(assignments))
            # Startable assignments keep the existing global capacity limit.
            # The bounded PBS delivery window is separate from running
            # capacity. Actual CPU and RAM are charged at launch.
            extra = buffer_slots if (not (stale or stopping) and may_probe and self._offer_fresh(host)
                    and self._host_admission(host, admission_policy, admission_error)['accepting']
                    and self._host_admission(host, admission_policy, admission_error)['max_slots'] is None) else 0
            standby_cpu = standby_memory = 0
            # Existing owners retain their identity. Reserve their remaining
            # predicted writes conservatively until a terminal receipt arrives.
            reserved_storage = reserved_memory = new_memory = 0
            resource_owners = self._resource_owners(host, owned_now, value.get('resource_report'))
            owned_grid = (row['request'] for row in owner_rows.values()
                          if row['state'] in ('ASSIGNED', 'STARTING', 'RUNNING'))
            upper_grid, deferred_grid = ((set(), set()) if stale or stopping
                                        else self._upper_grid_backfill(host, queue, rows, owned_grid))
            storage = (value.get('resource_report') or {}).get('storage') or {}
            excluded = {tuple(Path(path).parts[-2:]) for path in storage.get('excluded_paths', ())}
            current_owners = {row['attempt_id'] for row in resource_owners}
            for owned in host_owners:
                old = owner_rows[owned['job_id']]
                existing_forecast = self._preparation_forecast(host, old)
                # PBS storage is shared between physical allocations. Release
                # forecast bytes only for an explicitly excluded attempt path.
                reserved_storage += self._preparation_storage_reservation(
                    owned, old, existing_forecast, excluded)
                if owned['attempt_id'] in current_owners:
                    reserved_memory += existing_forecast.get('memory_bytes', 0)
            host_busy = False
            q3_headroom = None
            if resource_pool is not None and (remaining or extra):
                from .rpe_pbs import GIB, owned_resource_need, resource_need_with_q3_memory, task_estimate
                settings = self.distributed['pbs']
                worker = next(w for w in settings['workers'] if w['host_id'] == host)
                free_cpu = resource_pool['cpu_count']
                free_memory = resource_pool['memory_bytes'] - GIB
                for owned in resource_owners:
                    if self._uses_pbs_task_resources(owned):
                        old = owner_rows[owned['job_id']]
                        if (launch_fit := standby_owners.get(owned['job_id'])) is not None:
                            standby_cpu += launch_fit['cpu']
                            standby_memory += launch_fit['memory_bytes']
                            continue
                        cpu, memory = owned_resource_need(old, worker['profile'], settings, host)
                        host_busy = True
                        free_cpu -= cpu
                        free_memory -= memory
                q3_headroom = self._hchain_q3_headroom(
                    host, [task for task in queue if task.job.name not in upper_grid], rows, owned_now,
                    resource_pool, worker['profile'], settings)
                if q3_headroom is not None:
                    eligible.sort(key=lambda task: task is not q3_headroom[0])
            if upper_grid:
                eligible.sort(key=lambda task: (task.job.name in deferred_grid, task.job.name in upper_grid))
            standby_claimed = 0
            planned, details, expected = {}, {}, {}
            # Reuse the fetched ready-queue snapshot, not another NFS
            # read transaction for every candidate under the lock. The
            # atomic claim compares request, eligibility and detail before
            # creating an owner; a stale proposal can only leave a slot idle.
            claim_rows = rows
            class_quotas = report.get('admitted_task_class_slots') if live_budget is None else None
            pilot = report.get(AuditPilot.ASSIGNED)
            pilot_end = pilot_profile.get(AuditPilot.POLICY)
            if unified:
                # Preferred jobs keep their order. A measured selection
                # budget can also fund replacements from the ready queue.
                live_positions = {job: i for i, job in enumerate(offered)}
                remaining = min(remaining, len(live_positions))
                extra = 0
                eligible.sort(key=lambda task: live_positions.get(task.job.name, len(live_positions)))
            if live_budget is not None and native_readiness and not (stale or stopping):
                current_fingerprints = self._native_worker_facts(task.job.name for task in eligible)
            live_headroom = (pilot is True and pilot_profile.get(AuditPilot.LIVE_HEADROOM) is True
                             and AuditPilot.pbs_binding(pilot_profile) is not None)
            if pilot is not None:
                timed_pilot = type(pilot) is int and type(pilot_end) is int and pilot == pilot_end > time.time()
                if host != 'local' or resource_pool is not None or not (live_headroom or timed_pilot):
                    remaining = 0
            if live_headroom and class_quotas:
                order = {kind: i for i, kind in enumerate(class_quotas)}
                eligible.sort(key=lambda task: order.get(self._task_resource_class(rows[task.job.name], host), len(order))
                              if rows[task.job.name]['method'] == AuditPilot.AUDIT else len(order))
            class_claimed = Counter()
            screening = unified and getattr(self, 'parallel_terminal', False)
            claimed_foreground = False
            if screening:
                eligible.sort(key=lambda t: rows[t.job.name]['method'] == 'PREPARATION:determination')
            cold_predecessors = ({} if stale or stopping or unified
                                 else self._cold_q3_predecessors(host, queue, rows, upper_grid, deferred_grid, value))
            for task in (() if stale or stopping else eligible):
                if expired():
                    return defer_offer('resource_plan', assignments, reason='OFFER_EXPIRED')
                if remaining <= 0 and (not extra or not spare_delivery):
                    break
                if task.status != 'QUEUED': continue
                upper_probe = task.job.name in upper_grid
                # Preserve the common version's work-conserving surplus
                # backfill, but do not let a cold trial jump proven short heads.
                predecessors = cold_predecessors.get(task.job.name)
                if ((upper_probe and not remaining)
                        or (predecessors and not predecessors <= planned.keys())):
                    wait(task, 'LOOKAHEAD_PREDECESSOR_WAIT')
                    continue
                row = claim_rows.get(task.job.name)
                if task.status != 'QUEUED' or row is None or row['state']!='QUEUED':continue
                if row['method'] == 'PREPARATION:determination':
                    if getattr(self, 'parallel_terminal', False):
                        if (not screening or row['job_id'] not in live_positions or queued_count(s, 'q3')
                                or claimed_foreground or not self._screen_dispatch_allowed(row, report)):
                            continue
                    elif (row['job_id'] in getattr(self, 'parallel_cost_bytes', {})
                          and row['job_id'] not in live_offer.get('cost_screen_jobs', ())):
                        # A queued parallel owner can outlive the selector. Never
                        # substitute it into a slot reserved for a cheaper job.
                        continue
                if unified and ((live_budget is None and row['job_id'] not in live_positions)
                        or not AuditPilot.retry_fits(
                        (row.get('detail') or {}).get(AuditPilot.LIVE_RETRY), live_offer['free_bytes'], len(owned_now),
                        live_offer['guard_bytes'])):
                    continue
                if pilot is not None and not AuditPilot.revocable_audit(row):
                    continue
                if prep_limit and keeper.deferred(self, host, row, prep_limit):
                    wait(task, 'LONG_PREPARATION_DEFERRED')
                    continue
                if task.rule['kind']=='preparation' and not self._task_ready(task,row,verify=False,scan=scan):
                    wait(task, 'PREPARATION_DEPENDENCY_OR_ARTIFACT_WAIT')
                    continue
                if not self._fits_host_walltime(host, row['request']):
                    wait(task, 'PBS_REMAINING_TIME_WAIT')
                    continue
                if not self._fits_host_task_class(host, row):
                    wait(task, 'RESOURCE_CLASS_OR_FORECAST_WAIT')
                    continue
                task_class = self._task_resource_class(row, host) if class_quotas is not None else None
                if class_quotas is not None and class_claimed[task_class] >= class_quotas.get(task_class, 0):
                    wait(task, 'RESOURCE_CLASS_QUOTA_WAIT')
                    continue
                if self._wait_for_preparation_preference(host, row, admission_policy, admission_error, owned=owned_now):
                    wait(task, 'PREPARATION_HOST_PREFERENCE_WAIT')
                    continue
                if not self._local_calibration_pair_allows(host, row['request'], owned=owned_now):
                    wait(task, 'CALIBRATION_PAIR_WAIT')
                    continue
                forecast = self._preparation_forecast(host, row)
                if not self._fits_preparation_storage(report, forecast, reserved_storage):
                    wait(task, 'STORAGE_RESERVATION_WAIT')
                    continue
                if resource_pool is None and forecast.get('memory_bytes') and not (live_headroom or unified):
                    resources = report.get('resources') or {}
                    allowed = resources.get('allowed_memory_bytes')
                    available = [resources[k] for k in ('remaining_group_memory_bytes', 'machine_mem_available_bytes')
                                 if type(resources.get(k)) is int]
                    if ((pilot is None and type(allowed) is int and reserved_memory + forecast['memory_bytes'] > allowed)
                            or (available and new_memory + forecast['memory_bytes'] > min(available))):
                        wait(task, 'MEMORY_RESERVATION_WAIT')
                        continue
                if live_budget is not None:
                    if native_readiness and (row['job_id'] in errors or not self.store.eligible(
                            row['request'], row['eligibility'], host, current_fingerprints, row['job_id'],
                            request_sha256=row['request_sha256'])):
                        wait(task, 'WORKER_READINESS_CHECK_WAIT')
                        continue
                    eligibility = row['eligibility'] or {}
                    runtime = (eligibility.get('execution_profiles') or {}).get(host) or {}
                    evaluator = (eligibility.get('host_decisions') or {}).get(host, {}).get('evaluator')
                    phased = self._phased_live_launch(row, report)
                    declared_cpu = self._declared_task_cpu(row['request'], runtime, evaluator)
                    cpu = None
                    if type(declared_cpu) is int and declared_cpu > 0:
                        task_class = self._task_resource_class(row, host)
                        cpu = live_budget.fit(task_class, declared_cpu, phased)
                    if cpu is None:
                        wait(task, 'LIVE_HEADROOM_BUDGET_WAIT')
                        continue
                launch_fit = None
                standby = False
                if resource_pool is not None:
                    try:
                        cpu, memory, measured_q3 = resource_need_with_q3_memory(
                            row['request'], worker['profile'], settings, host)
                    except (KeyError, ValueError):
                        wait(task, 'RESOURCE_FORECAST_UNAVAILABLE')
                        continue
                    if (q3_headroom is not None and task.rule['kind'] == 'preparation'
                            and (cpu + q3_headroom[1] > free_cpu or memory + q3_headroom[2] > free_memory)):
                        wait(task, 'Q3_HEADROOM_WAIT')
                        continue
                    fits = cpu <= free_cpu and memory <= free_memory
                    standby = not (remaining and fits)
                    if standby and upper_probe:
                        continue
                    prep_buffer = (task.rule['kind'] == 'preparation'
                        and pbs_offer.get('preparation_ready_buffer') is True
                        and task.job.name in getattr(self, 'independent_hchain_preparations', ()))
                    if standby and (not extra or not host_busy or (task.demand and not prep_buffer)
                            or (task.rule['kind'] == 'preparation' and not prep_buffer)
                            or (fits and standby_waves is None and not prep_buffer)
                            or task.proposal.get('origin', {}).get('kind') == 'CHAIN_LOOKAHEAD_IF_PREVIOUS_PASSES'
                            or cpu > resource_pool['cpu_count'] or memory > resource_pool['memory_bytes']-GIB
                            or standby_cpu+cpu > extra or standby_memory+memory > buffer_memory):
                        wait(task, 'CPU_RESERVATION_WAIT' if cpu>free_cpu else
                             'MEMORY_RESERVATION_WAIT' if memory>free_memory else 'PBS_READY_BUFFER_WAIT')
                        continue
                    if self.distributed.get('pbs_ready_buffer') is True and pbs_offer.get('launch_fit') is True:
                        seconds = task_estimate(row['request'],settings,host) or pbs_offer.get('minimum_task_seconds',1)
                        launch_fit = dict(cpu=cpu, memory_bytes=memory, seconds=seconds, standby=standby, order=time.time_ns())
                        if measured_q3:
                            launch_fit['q3_memory_measured'] = True
                        if forecast.get('storage_bytes'):launch_fit['storage_bytes'] = forecast['storage_bytes']
                elif not remaining:
                    break
                detail = {'pbs_launch_resources': launch_fit} if launch_fit else {}
                if unified and self._may_interrupt_for_live_memory(row):
                    detail.update({AuditPilot.UNIFIED: True, AuditPilot.ASSIGNED: True,
                                   AuditPilot.LIVE_LAUNCH: dict(free_bytes=live_offer['free_bytes'],
                                                               occupied=len(owned_now))})
                elif pilot is not None:
                    detail[AuditPilot.ASSIGNED] = True
                if pbs_offer.get('rollover_guard') is not None:
                    detail['pbs_rollover_guard']=deepcopy(pbs_offer['rollover_guard'])
                if forecast.get('storage_bytes'):
                    detail['storage_reservation_bytes'] = forecast['storage_bytes']
                if pbs_offer.get('allocation_token'):
                    detail['pbs_allocation_token'] = pbs_offer['allocation_token']
                if report.get('preparation_class_version') == 3:
                    from .rpe_q3_resources import preparation_workload
                    workload = preparation_workload(row['request'], artifact_cache=getattr(self,'artifact_cache',None))
                    if workload:detail['preparation_workload'] = workload
                if live_budget is not None:
                    live_budget.charge(cpu, phased, kind=task_class)
                planned[row['job_id']] = (task, standby)
                if screening and row['method'] != 'PREPARATION:determination':
                    claimed_foreground = True
                if class_quotas is not None:
                    class_claimed[task_class] += 1
                details[row['job_id']] = detail
                expected[row['job_id']] = (row['request_sha256'],row['eligibility'],row['detail'])
                # Charge proposed owners conservatively before the single
                # transaction. A rejected owner can only leave capacity idle;
                # it cannot let later work overbook CPU/RAM/storage.
                reserved_storage += forecast.get('storage_bytes', 0)
                reserved_memory += forecast.get('memory_bytes', 0)
                new_memory += forecast.get('memory_bytes', 0)
                owned_now.append(dict(row,host_id=host,state='ASSIGNED'))
                spare_delivery -= 1
                if standby:
                    standby_cpu += cpu
                    standby_memory += memory
                else:
                    remaining -= 1
                    host_busy = True
                    if resource_pool is not None:
                        free_cpu -= cpu
                        free_memory -= memory
                        if task.rule['kind'] in Q3_EXECUTION_ROUTE_KINDS:
                            q3_headroom = None
            claim_timings['resource_plan'] = time.monotonic() - planning
            if expired():
                return defer_offer('resource_plan', assignments, reason='OFFER_EXPIRED')
            if planned and split_claim:
                planned_active, planned_capacity = s.active, self.capacity
                planned_q3_revision = s.tasks.queued_q3_revision if isinstance(s.tasks, TaskIndex) else None
                planned_kappa = getattr(s, 'hchain_kappa_priorities', None)
            elif planned and not self._user_stop_requested():
                claimed = register_claims(persist_claim(db))

        if planned and split_claim:
            rejection = None

            def can_commit(selected, claim_fingerprints):
                nonlocal rejection
                selected_ids = [row['job_id'] for row in selected]
                current_fingerprints = self._native_worker_facts(selected_ids)
                if expired():
                    rejection = 'OFFER_EXPIRED'
                elif self._dispatch_stop_pending():
                    rejection = 'STOP_PENDING'
                elif self.distributed.get('host_admission') is not None and (
                        self._host_admission_policy() != (latest_policy, latest_error)):
                    rejection = 'QUEUE_SNAPSHOT_CHANGED'
                elif any(not _same_native_facts(current_fingerprints.get(job), claim_fingerprints.get(job))
                         for job in selected_ids):
                    rejection = 'READINESS_CHANGED'
                elif not s.cv.acquire(blocking=False):
                    # Some queue writers acquire the condition before SQLite.
                    # A transaction must never wait while holding the inverse order.
                    rejection = 'QUEUE_LOCK_BUSY'
                else:
                    try:
                        if s.closed or s.failure or getattr(self, 'hchain_priority_pending', False):
                            rejection = 'QUEUE_SNAPSHOT_CHANGED'
                        elif self.hosts[host]['poll_started'] != poll_started:
                            rejection = 'OFFER_REPLACED'
                        elif (planned_kappa is not getattr(s, 'hchain_kappa_priorities', None)
                              or planned_ranks is not getattr(self, 'hchain_preparation_priority', None)):
                            rejection = 'QUEUE_SNAPSHOT_CHANGED'
                        elif (isinstance(s.tasks, TaskIndex) and s.tasks.queued_q3_revision != planned_q3_revision
                              and any(planned[job][0].rule['kind'] != 'preparation' for job in selected_ids)):
                            rejection = 'QUEUE_SNAPSHOT_CHANGED'
                        elif (self.capacity < planned_capacity or s.active > planned_active
                              or any(row['method'] in self.pbs_held_methods for row in selected)):
                            rejection = 'QUEUE_SNAPSHOT_CHANGED'
                        else:
                            tasks = (planned[job][0] for job in selected_ids)
                            if any(s.tasks.get(task.job) is not task or task.status != 'QUEUED' for task in tasks):
                                rejection = 'QUEUE_SNAPSHOT_CHANGED'
                    finally:
                        s.cv.release()
                return rejection is None

            if not self.native_claim_lock.acquire(blocking=False):
                return defer_offer('claim', assignments, reason='CLAIM_PENDING')
            try:
                self.native_claim_pending = frozenset(planned)
                with (self._advisory_claim_timeout(host, deadline=deadline) as claim_status,
                      self.store.claim_connection(claim_timings) as db):
                    if not expired():
                        claimed = persist_claim(db, before_commit=can_commit)
                with s.cv:
                    # A committed owner whose local waiter retired during
                    # commit belongs to recovery, not this worker reply.
                    claimed = register_claims(claimed)
                    if claimed:
                        s.cv.notify_all()
            finally:
                self.native_claim_pending = frozenset()
                self.native_claim_lock.release()
            if rejection == 'STOP_PENDING':
                self._user_stop_requested()
                return reply(assignments=assignments, stop=False,
                             host_admission=dict(accepting=False, reason='USER_REQUESTED_STOP'))
            if rejection is not None:
                return defer_offer('claim', assignments, reason=rejection)

        if claim_span:
            begin, end, count = claim_span
            startup.finish('first_claim', begin, end=end, host_id=host, jobs=count, registered=len(claimed))
        if claim_status['busy']:
            for task in eligible:
                if task.status == 'QUEUED':
                    wait(task, 'SQLITE_QUEUE_BUSY_WAIT')
        if claimed and native_readiness:
            with self.native_readiness_lock:
                for row in claimed:
                    self.native_readiness.pop(row['job_id'], None)
        mark('claim_assignments')
        # SQLite ownership was committed in one transaction. File publication
        # and progress logging no longer serialize unrelated worker polls.
        if claimed or publications:
            self._sync_ledger()
        for row, view, event in publications:
            self._publish_launch_marker(row)
            view.log(**event)
            if row['detail'].get(AuditPilot.ASSIGNED) is True:
                self.log(event='LOCAL_AUDIT_PILOT_ASSIGNED',job=row['job_id'],attempt_id=row['attempt_id'])
        if standby_claimed:
            self.log(event='PBS_READY_BUFFER_ASSIGNED', host_id=host, jobs=standby_claimed,
                     standby_cpu=standby_cpu, standby_memory_bytes=standby_memory)
        assignments.extend(self._assignment(row) for row in claimed)
        mark('publish_assignments')
        # reply() publishes the exact current-poll blockers before starting
        # the throttled queue observer. An earlier snapshot would miss them.
        # The claim transaction rechecked every current owner. The same
        # immutable request snapshot can be reused for advisory capacity.
        if claimed and not expired() and not self.distributed.get('work_conserving_search'):
            claimed_ids = {row['job_id'] for row in claimed}
            left = [task for task in queue if task.job.name not in claimed_ids and task.status == 'QUEUED']
            self._refresh_capacity(admission_policy, admission_error, queue=left, rows=rows)
        return reply(assignments=assignments, stop=False, probe_rows=challenges, host_admission=admission)

    def _receive_completion(self, value):
        """Verify independent transfers before taking the shared queue lock."""
        from . import rpe_q3_coordinator as Q
        from .rpe_completion_acceptance import (
            MissingPreparationArtifacts, keep_staged_transfer_timing, preparation_transfer_retry_matches,
            validate_preparation_result,
        )

        host, job_id, attempt = (value[k] for k in ('host_id', 'job_id', 'attempt_id'))
        with Q.rpc_lock(self.transfer_locks[hash((job_id, attempt)) % len(self.transfer_locks)]):
            row = self.store.row(job_id)
            if row is None or (host, attempt) != (row['host_id'], row['attempt_id']):
                raise ValueError('Different execution host/attempt')
            if value['request_sha256'] != row['request_sha256']:
                raise ValueError('Completion request hash differs')
            job = self.run_dir/'jobs'/row['method']/job_id
            transfer = self.run_dir/'distributed'/'transfers'/job_id/attempt
            preparation = self._preparation_request(row['request'])
            local_manifest = value.get('local_files')
            handoff = None
            selected = getattr(self, '_pending_q3_deliveries', {}).get(job_id)
            if selected is not None:
                from .rpe_pbs_pending_q3 import verify as verify_pending_handoff
                if (host != 'local' or bool(preparation) != ('files' in value)
                        or bool(preparation) == (local_manifest is not None)):
                    raise ValueError('Pending handoff requires the original local completion')
                try:
                    handoff = verify_pending_handoff(self.run_dir, row, successor=self.controller_source)
                    if any(handoff.get(k) != v for k,v in selected.items()):
                        raise ValueError('Pending Q3 differs from the selected handoff')
                except (OSError, ValueError, KeyError, TypeError) as error:
                    self.log(event='Q3_PENDING_TRANSFER_HANDOFF_HOLD', job=job_id, attempt_id=attempt,
                             reason=str(error))
                    raise
            if local_manifest is not None:
                if preparation or 'files' in value or self.distributed.get('local_result_manifest') is not True:
                    raise ValueError('Local completion transport is not configured for this job')
                profile = json.loads((self.run_dir/'distributed/LOCAL_WORKER.json').read_text())
                if host != profile.get('host_id') or profile.get('local_result_manifest') is not True:
                    raise ValueError('Local completion host differs')
                if any(Path(name).name!=name or name in ('','.','..') for name in (job_id,attempt)):
                    raise ValueError('Unsafe local completion identity')
                directory = Path(profile['work_dir']).resolve()/job_id/attempt
                if directory.resolve()!=directory:
                    raise ValueError('Local completion directory is not owned')
                assignment=json.loads((directory/'ASSIGNMENT.json').read_text())
                state=json.loads((directory/'WORKER_STATE.json').read_text())
                if ((assignment['job_id'],assignment['attempt_id'],assignment['request_sha256']) !=
                        (job_id,attempt,row['request_sha256']) or Q.digest(assignment['request'])!=row['request_sha256']
                        or state['state'] not in ('COMPLETED_PENDING_TRANSFER','TRANSFERRED')):
                    raise ValueError('Local completion ownership differs')
                from .rpe_q3_worker import result_bundle_paths
                local_files = result_bundle_paths(directory)
                local_identities={}
                completion_sha = Q.local_result_digest(local_files, local_manifest,identities=local_identities)
                if handoff is not None and completion_sha != handoff['completion_sha256']:
                    raise ValueError('Pending Q3 completion hash differs')
                transfer_bytes = sum(item['size'] for item in local_manifest.values())
                files = None
            else:
                files = value['files']
                if preparation and (row['state'] != 'ACCEPTED' or handoff is not None):
                    files = keep_staged_transfer_timing(files, transfer/'TRANSPORT_TIMING.jsonl')
                completion_sha = Q.digest(files)
                transfer_bytes = sum(len(x)*3//4-x.count('=') for x in files.values())
                if handoff is not None and completion_sha != handoff['completion_sha256']:
                    raise ValueError('Pending preparation completion hash differs')
            if row['state'] == 'ACCEPTED':
                if row['completion_sha256'] != completion_sha and not (
                        files is not None and preparation_transfer_retry_matches(
                            files, transfer/'TRANSPORT_TIMING.jsonl', row['completion_sha256'])):
                    raise ValueError('Duplicate completion changed artifacts')
                Q.rpc_remaining()
                self._publish_transfer(row)
                receipt = json.loads((job/'PROCESS_RETURN.json').read_text())
                if not preparation:
                    self._learn_local_q3_cpu(row, transfer)
                if not preparation and self.q3_memory_learner is not None:
                    try:self._learn_q3_memory(row,transfer)
                    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
                        self.log(event='Q3_MEMORY_OBSERVATION_FAILED',host_id=host,reason=str(error))
                with self._defer_progress(), Q.rpc_lock(self.state.cv):
                    self._finish_received_task(job, row, receipt)
                return dict(ok=True, duplicate=True)

            started = time.monotonic()
            view = self.for_method(row['method'])
            view.log(event='RESULT_RECEIVED', job=job_id, host_id=host, attempt_id=attempt)
            Q.rpc_remaining()
            transfer.mkdir(parents=True, exist_ok=True)
            if local_manifest is not None:
                Q.install_local_result(transfer,local_files,local_manifest,identities=local_identities)
            else:
                Q.install_files(transfer, files)
            if not (transfer/'REQUEST.json').exists():
                source=job/'REQUEST.json'
                expected=(json.dumps(row['request'],default=str)+'\n').encode()
                if not source.is_symlink() and source.is_file() and source.read_bytes()==expected:
                    try:os.link(source,transfer/'REQUEST.json')
                    except OSError:_write(transfer/'REQUEST.json',row['request'])
                else:_write(transfer/'REQUEST.json',row['request'])
            receipt = json.loads((transfer/'PROCESS_RETURN.json').read_text())
            outcome = json.loads((transfer/'OUTCOME.json').read_text(), parse_int=O._outcome_int)
            validation, rejection, validation_key = None, None, None
            if preparation:
                try:
                    live_binding = None
                    if handoff is not None:
                        live_binding = handoff.get('preparation_live_binding')
                    elif self._independent_local_host(host) and row['detail'].get(AuditPilot.UNIFIED) is True:
                        live_binding = AuditPilot.unified_binding(self._configured_preparation_profile(host))
                    validate_preparation_result(row, receipt, outcome, self.artifact_cache,
                                                legacy_live_binding=live_binding)
                except MissingPreparationArtifacts:
                    raise  # Keep the original uploader able to supply missing blobs.
                except ValueError as error:
                    rejection = str(error)
                if handoff is not None and (rejection is not None or outcome['status'] != handoff['outcome_status']):
                    raise ValueError('Pending preparation result validation differs: '+str(rejection))
            else:
                success = outcome['status'] in (O.PASS, O.FAIL, 'INCONCLUSIVE')
                if success and (receipt.get('returncode') != 0 or receipt.get('signal') is not None):
                    rejection = 'Successful outcome without a clean adapter exit'
                else:
                    with Q.rpc_lock(self.state.cv):
                        task = self.state.tasks.get(job)
                        proposal = task.proposal if task else dict(configuration_id=row['request']['configuration_id'],
                            vector=O.interleave(row['request']['N_X'], row['request']['N_Y']))
                        owner = task.view if task and row['request']['route'].get('horizon_projection') else view
                    validation = owner.ingest(transfer, proposal, calls=0)
                    if success and validation['status'] == 'UNKNOWN':
                        rejection = 'Transferred outcome identity mismatch: '+str(validation.get('reason'))
                    if handoff is not None and (rejection is not None
                            or validation['status'] != handoff['outcome_status']):
                        raise ValueError('Pending Q3 fixed ingest differs')
                    if success and rejection is None and task is not None:
                        validation_key = owner._transfer_validation_key(proposal, row['request'])
            if handoff is not None:
                # Refuse conflicting immutable publication before acceptance.
                for name in files if preparation else local_files:
                    source = transfer/name if preparation else local_files[name]
                    target = job/name
                    if (target.exists() or target.is_symlink()) and not Q._same_artifact(source, target):
                        raise ValueError('Pending handoff existing publication differs: '+name)
            verified = time.monotonic()
            with self._defer_progress(), Q.rpc_lock(self.state.cv):
                lock_acquired = time.monotonic()
                task = self.state.tasks.get(job)
                if rejection is not None:
                    current = self.store.row(job_id)
                    if (host, attempt, row['request_sha256']) != (
                            current['host_id'], current['attempt_id'], current['request_sha256']):
                        raise ValueError('Execution owner changed during result verification')
                    self._hold_result_transfer(current, task, rejection)
            lock_released = time.monotonic()
            ledger_timings = dict(controller_lock_wait=lock_acquired-verified,
                                  controller_lock_held=lock_released-lock_acquired)
            # complete_hashed checks owner, request and duplicate digest in the
            # write transaction. The per-attempt lock spans staging to publication.
            diagnostic = outcome.get('failure_diagnostic') if preparation else None
            failure_phase = diagnostic.get('phase') if isinstance(diagnostic, dict) else None
            retry_options={}
            if preparation and outcome['status']=='PREPARATION_FAILED' and self._preparation_failure_retry_budget(row)=='UNLIMITED':
                from .rpe_q3_recovery import preparation_failure_retry_reason
                if reason:=preparation_failure_retry_reason(row,transfer):
                    retry_options['preparation_retry_reason']=reason
            identity = dict(host_id=host, job_id=job_id, attempt_id=attempt,
                            request_sha256=row['request_sha256'], completion_sha=completion_sha)
            Q.rpc_remaining()
            if not preparation and self._independent_local_host(host):
                def write(items, timings):
                    return self.store.complete_hashed_many(items, timings=timings)

                (accepted, duplicate), batch_timings = self._batch_local_ledger_write(
                    'q3_completion', host, dict(identity, outcome_status=outcome['status']), write)
                ledger_timings.update(batch_timings)
            else:
                accepted, duplicate = self.store.complete_hashed(
                    **identity, outcome_status=outcome['status'], failure_phase=failure_phase,
                    timings=ledger_timings, **retry_options)
            committed = time.monotonic()
            # Staging is durable and the attempt lock still owns this publication.
            # An unrelated poll or completion need not wait for file copies.
            self._publish_transfer(accepted)
            published = time.monotonic()
            if not preparation:
                self._learn_local_q3_cpu(accepted, transfer)
            if preparation and not duplicate:
                # Current workers already preserve the provider's process-tree
                # measurement in the validated outcome. Learn on old transports
                # as well as from new workers' live observations.
                measurement = outcome.get('resource_measurement') or {}
                peak = measurement.get('peak_sampled_rss_bytes')
                if type(peak) is int and peak > 0:
                    runtime = ((row.get('eligibility') or {}).get('execution_profiles') or {}).get(host) or {}
                    sample = dict(job_id=job_id, attempt_id=attempt, request_sha256=row['request_sha256'],
                                  peak_rss_bytes=peak, cpu_count=measurement.get('task_cpu_count') or runtime.get('task_cpu_count') or 1,
                                  completed=outcome.get('status') == 'PREPARATION_COMPLETE')
                    try:
                        provider_receipt = json.loads((transfer/'PREPARATION_RECEIPT.json').read_text())
                        sample['elapsed_seconds'] = provider_receipt.get('wall_seconds')
                    except (OSError, ValueError):pass
                    try:self._learn_preparation_resources(host, dict(preparation_observations=[sample]))
                    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
                        self.log(event='PREPARATION_RESOURCE_OBSERVATION_FAILED', host_id=host, reason=str(error))
            try:
                marker = self._outcome_marker(job) if validation_key is not None else None
            except OSError:
                marker = None  # this optional optimization must not interrupt durable acceptance
            observation = (self._q3_completion_observation(accepted, transfer, validation)
                           if not duplicate and validation is not None and self.distributed.get('work_conserving_search')
                           else None)
            if not preparation and self.q3_memory_learner is not None:
                try:self._learn_q3_memory(accepted,transfer)
                except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
                    self.log(event='Q3_MEMORY_OBSERVATION_FAILED',host_id=host,reason=str(error))
            # The EXIT record is written once the shared lock is released.
            with self._defer_progress(), Q.rpc_lock(self.state.cv):
                if marker is not None and task is not None and task is self.state.tasks.get(job):
                    task.validated_transfer = (marker, validation_key, validation)
                if observation is not None:
                    self.state.observations[row['method']].append(observation)
                self._finish_received_task(job, accepted, receipt)
            if not duplicate:
                if handoff is not None:
                    view.log(event='Q3_PENDING_TRANSFER_HANDOFF_RECEIVED', job=job_id, attempt_id=attempt,
                             completion_sha256=completion_sha, predecessor=handoff['token'])
                view.log(event='TRANSFER_COMPLETE', job=job_id, host_id=host,
                    attempt_id=attempt, stage=preparation['stage'] if preparation else 'q3',
                    transfer_seconds=time.monotonic()-started, validation_seconds=verified-started,
                    lock_wait_seconds=lock_acquired-verified, ledger_seconds=committed-verified,
                    ledger_breakdown=ledger_timings, publication_seconds=published-committed,
                    post_publication_seconds=time.monotonic()-published,
                    transfer_bytes=transfer_bytes,
                    worker_transfer_seconds=value.get('transfer_seconds'))
            return dict(ok=True, duplicate=duplicate)

    def _local_q3_cpu_sample(self, row, transfer):
        if self.local_cpu_history is None or row['host_id'] != 'local':
            return None
        from .rpe_host_profiles import accepted_q3_cpu_sample, q3_measurement_host
        try:
            policy_host = q3_measurement_host(self.distributed['local_worker'])
            return accepted_q3_cpu_sample(row, transfer, policy_host)
        except FileNotFoundError:
            return None
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
            self.log(event='Q3_CPU_OBSERVATION_FAILED', job_id=row['job_id'], reason=str(error))
            return None

    def _record_local_q3_cpu(self, samples):
        from .rpe_host_profiles import record_q3_cpu_samples
        if samples:
            try:
                record_q3_cpu_samples(self.local_cpu_history, samples)
            except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
                self.log(event='Q3_CPU_OBSERVATION_FAILED', job_id=samples[0]['job_id'],
                         count=len(samples), reason=str(error))

    def _learn_local_q3_cpu(self, row, transfer):
        sample = self._local_q3_cpu_sample(row, transfer)
        if sample is not None:
            self._record_local_q3_cpu([sample])

    def _restore_local_q3_cpu(self, accepted_rows):
        transfers = self.run_dir/'distributed/transfers'
        # Preparation and archived transfers with no CPU receipt cannot
        # contribute measurements. Avoid decoding their requests at startup.
        leaves = {}
        for row in accepted_rows:
            if row['host_id'] != 'local' or row['method'].startswith('PREPARATION:'):
                continue
            leaf = transfers/row['job_id']/row['attempt_id']
            if (leaf/'Q3_EXECUTION_RESOURCES.json').is_file():
                leaves[row['job_id']] = leaf
        ids = iter(leaves)
        from itertools import islice
        while batch := list(islice(ids, 64)):
            rows = self.store.rows_for(batch)
            samples = []
            for job in batch:
                if job in rows and (sample := self._local_q3_cpu_sample(rows[job], leaves[job])) is not None:
                    samples.append(sample)
            self._record_local_q3_cpu(samples)

    def _learn_q3_memory(self,row,transfer):
        from .rpe_q3_coordinator import rpc_lock

        if self.q3_memory_learner is None or not self.q3_memory_learner.policy:
            return
        from .rpe_q3_memory import observation
        sample=observation(row,transfer)
        with rpc_lock(self.state.cv):self._update_q3_memory(sample)

    def _update_q3_memory(self,sample):
        if (sample is None or self.q3_memory_learner is None or not self.q3_memory_learner.policy
                or sample['attempt_id'] in self.q3_memory_learner.observations):return
        pbs=self.distributed['pbs']
        def owned():
            return self.store.rows_for(r['job_id'] for r in self._owned_attempts()).values()
        if self.q3_memory_learner.update(sample,owned,pbs) and self.pbs_manager is not None:
            for key in ('q3_owned_reservations','q3_learned_memory'):
                self.pbs_manager.settings[key]=pbs[key]

    def _finish_received_task(self, job, row, receipt):
        task = self.state.tasks.get(job)
        if task:
            task.error = None
            if task.status == 'RUNNING':
                self._finished(task, receipt.get('returncode'), row['assigned_epoch'])
            else:
                task.event.set()
        if (not self._preparation_request(row['request']) and row['adopted_epoch'] is None
                and receipt.get('returncode') == 0):
            self._note_scaled_completion(row['method'], job, row['request'].get('origin') or {})
        if self._preparation_request(row['request']) and row['state']=='ACCEPTED':
            self.discard_pending_preparation(row['job_id'])
        self.state.cv.notify_all()

    def _hold_result_transfer(self, row, task, reason):
        # Keep the rejected transfer and its durable execution owner for review.
        if task and task.status == 'RUNNING':
            task.error = 'WORKER_RESULT_MISMATCH'
            self._finished(task, None, row['assigned_epoch'])
        self.for_method(row['method']).log(event='RESULT_TRANSFER_HOLD', job=row['job_id'],
            attempt_id=row['attempt_id'], host_id=row['host_id'], reason=reason)
        raise ValueError(reason)

    def _resume_transfer_publication(self, rows):
        for row in rows:
            while not self.state.closed:
                try:
                    self._publish_transfer(row, startup=True, sync_timeout=5)
                    break
                except (OSError, sqlite3.OperationalError):
                    if self.store.ledger_journal.stopped.wait(1):
                        return
                except ValueError as error:
                    # A mismatched immutable result remains a specific transfer hold.
                    self.log(event='PBS_LEDGER_TRANSFER_RECOVERY_HELD', job=row['job_id'], reason=str(error))
                    break

    def _settled_startup_publications(self, rows):
        """Keys of startup publications that need no file changes, checked concurrently."""
        if len(rows) < 2*STARTUP_PUBLICATION_WORKERS:
            return set()  # small queues keep the serial path
        checks = getattr(self, 'publication_checks', None)
        if checks is None:
            from .rpe_publication_checks import PublicationChecks
            checks = self.publication_checks = PublicationChecks(
                self.run_dir, index=getattr(self, 'distributed', {}).get('publication_check_index') is True)

        def settled(row):
            try:
                job = self.run_dir/'jobs'/row['method']/row['job_id']
                stage = self.run_dir/'distributed'/'transfers'/row['job_id']/row['attempt_id']
                # The same preconditions as the startup branch of _publish_transfer.
                if (stage.exists() and (job/'OUTCOME.json').is_file() and (job/'PROCESS_RETURN.json').is_file()
                        and self._startup_publication_settled(row, job, stage, checks)):
                    return row['job_id'], row['attempt_id']
            except (OSError, ValueError, KeyError, TypeError):
                pass
            return None

        with ThreadPoolExecutor(max_workers=STARTUP_PUBLICATION_WORKERS,
                                thread_name_prefix='rpe-startup-publication') as pool:
            return {key for key in pool.map(settled, rows) if key is not None}

    def _startup_publication_settled(self, row, job, stage, checks):
        """Whether a startup publication needs no file changes (read-only apart from receipts).

        True when the saved receipt still matches every directory stamp, or a
        fresh link walk finds the transfer already published (its receipt is
        then saved). Callers may run it concurrently: it never publishes files.
        """
        from .rpe_q3_coordinator import (publication_directory_stamp as signature,
                                         publication_directory_unchanged as unchanged)

        # An accepted transfer's directory entries are immutable. Reuse
        # a previously verified link walk only while *all* source and
        # destination directory identities (including empty source dirs)
        # remain unchanged. A replaced/deleted child updates its parent.
        identity = row.get('completion_sha256')
        try:
            saved = checks.read(row['job_id'], row['attempt_id'])
            if identity and saved.get('completion_sha256') == identity:
                paths = [(stage, saved['stage']), (job, saved['job'])]
                now_ns=time.time_ns()
                if all('.' in stamps and all(not Path(name).is_absolute() and '..' not in Path(name).parts
                                              and now_ns-max(stamp[-2:])>=1_000_000_000
                                              and unchanged(root/name, stamp) for name,stamp in stamps.items())
                       for root,stamps in paths):
                    return True
        except (OSError, ValueError, KeyError, TypeError):
            pass  # The receipt is advisory; retain the normal repair path.
        # Start a fresh check. Save the directory snapshot only if the
        # complete traversal was link-identical and no directory changed.
        def linked():
            stage_dirs, job_dirs = {'.':signature(stage)}, {'.':signature(job)}
            for source in stage.rglob('*'):
                name = source.relative_to(stage)
                if source.is_dir() and not source.is_symlink():
                    stage_dirs[name.as_posix()] = signature(source)
                    continue
                if source==stage/'REQUEST.json' or not (source.is_file() or source.is_symlink()):continue
                target=job/name
                if (source.is_symlink() or target.is_symlink() or not target.is_file()
                        or not target.resolve().is_relative_to(job.resolve()) or not source.samefile(target)):
                    return False
                for parent in name.parents:
                    key = parent.as_posix()
                    if key not in job_dirs:
                        job_dirs[key] = signature(job/parent)
            if identity and all(signature(root/name)==stamp for root,stamps in ((stage,stage_dirs),(job,job_dirs))
                                for name,stamp in stamps.items()):
                try:
                    checks.save(row['job_id'], row['attempt_id'],
                                dict(completion_sha256=identity,stage=stage_dirs,job=job_dirs))
                except OSError:
                    pass  # A missing acceleration record is not a hold.
            return True
        try:
            return linked()
        except (OSError,ValueError):
            return False

    def _publish_transfer(self, row, *, startup=False, sync_timeout=None):
        from .rpe_q3_coordinator import (publish_staged_files, publication_directory_stamp as signature,
                                         publication_directory_unchanged as unchanged)

        if not startup:
            self._sync_ledger()
        job = self.run_dir/'jobs'/row['method']/row['job_id']
        stage = self.run_dir/'distributed'/'transfers'/row['job_id']/row['attempt_id']
        if (startup and not row['method'].startswith('PREPARATION:') and not (job/'OUTCOME.json').is_file()
                and (not (stage/'OUTCOME.json').is_file() or not (stage/'PROCESS_RETURN.json').is_file())):
            from .rpe_accepted_history import accepted_summary
            if accepted_summary(job,root=self.root) is not None:
                # Already adopted. Keep the raw absence explicit, never
                # manufacture an outcome file or repeat the calculation.
                self.log(event='ADOPTED_SUMMARY_RECOVERY',job=row['job_id'])
                return
        if not stage.exists():
            if (job/'OUTCOME.json').exists(): return
            raise ValueError('Accepted completion is missing its transfer directory')
        checks = getattr(self, 'publication_checks', None)
        if checks is None:  # an executor assembled without __init__ (recovery tools, fixtures)
            from .rpe_publication_checks import PublicationChecks
            checks = self.publication_checks = PublicationChecks(
                self.run_dir, index=getattr(self, 'distributed', {}).get('publication_check_index') is True)
        if startup and (job/'OUTCOME.json').is_file() and (job/'PROCESS_RETURN.json').is_file():
            # An accepted transfer's directory entries are immutable. Reuse
            # a previously verified link walk only while *all* source and
            # destination directory identities (including empty source dirs)
            # remain unchanged. A replaced/deleted child updates its parent.
            identity = row.get('completion_sha256')
            try:
                saved = checks.read(row['job_id'], row['attempt_id'])
                if identity and saved.get('completion_sha256') == identity:
                    paths = [(stage, saved['stage']), (job, saved['job'])]
                    now_ns=time.time_ns()
                    if all('.' in stamps and all(not Path(name).is_absolute() and '..' not in Path(name).parts
                                                  and now_ns-max(stamp[-2:])>=1_000_000_000
                                                  and unchanged(root/name, stamp) for name,stamp in stamps.items())
                           for root,stamps in paths):
                        return
            except (OSError, ValueError, KeyError, TypeError):
                pass  # The receipt is advisory; retain the normal repair path.
            # Start a fresh check. Save the directory snapshot only if the
            # complete traversal was link-identical and no directory changed.
            def linked():
                stage_dirs, job_dirs = {'.':signature(stage)}, {'.':signature(job)}
                for source in stage.rglob('*'):
                    name = source.relative_to(stage)
                    if source.is_dir() and not source.is_symlink():
                        stage_dirs[name.as_posix()] = signature(source)
                        continue
                    if source==stage/'REQUEST.json' or not (source.is_file() or source.is_symlink()):continue
                    target=job/name
                    if (source.is_symlink() or target.is_symlink() or not target.is_file()
                            or not target.resolve().is_relative_to(job.resolve()) or not source.samefile(target)):
                        return False
                    for parent in name.parents:
                        key = parent.as_posix()
                        if key not in job_dirs:
                            job_dirs[key] = signature(job/parent)
                if identity and all(signature(root/name)==stamp for root,stamps in ((stage,stage_dirs),(job,job_dirs))
                                    for name,stamp in stamps.items()):
                    try:
                        checks.save(row['job_id'], row['attempt_id'],
                                    dict(completion_sha256=identity,stage=stage_dirs,job=job_dirs))
                    except OSError:
                        pass  # A missing acceleration record is not a hold.
                return True
            try:
                if linked():return
            except (OSError,ValueError):
                pass
        if startup:
            self._sync_ledger(timeout=sync_timeout)  # A repaired publication must also be durable.
        imported = bool(row.get('detail', {}).get('prior_partition_reuse'))
        captured = publish_staged_files(stage, job, capture_signature=True, include_request=imported)
        if captured and row.get('completion_sha256'):
            receipt = dict(completion_sha256=row['completion_sha256'], **captured)
            if not startup:
                # This controller hash-verified these bytes at acceptance and
                # wrote them. Their member identities let the worker's export
                # skip re-reading every accepted artifact while none changed.
                from .rpe_q3_retention import accepted_transfer_snapshot
                if snapshot := accepted_transfer_snapshot(stage, job):
                    receipt['transfer_snapshot'] = snapshot
            try:
                checks.save(row['job_id'], row['attempt_id'], receipt)
            except OSError:pass  # acceleration only

    def recover_scaled_completions(self, *, by_registration=False):
        # Reoffer adopted results at selector boundaries for independent
        # time-priority searches. A staged selector offers only each cohort's
        # receipts, through the same identity and audit path.
        # Other searches keep the unadopted inbox and consume explicit width
        # boundary handoffs through the same identity-checked path.
        replay=bool(getattr(self,'q3_time_priority',False) and not getattr(self,'q3_priority_single_horizon',False))
        first = self.method not in self.state.scaled_recovered
        boundary = getattr(self.state, 'width_boundary_adoption', False)
        self.scaled_registration_replay = replay and by_registration and not boundary
        if replay and not self.scaled_registration_replay:
            adopted = self.store.adopted_scaled_results(self.method)
        elif first and boundary:
            adopted = self.store.adopted_scaled_results(self.method, cycle_boundary_only=True)
        else:
            adopted = {}
        directory = self.run_dir/'jobs'/self.method
        jobs = {directory/job_id: row for job_id, row in adopted.items()}
        unadopted = self.store.unadopted_results(self.method) if first else ()
        with self.state.cv:
            inbox = self.state.scaled_completions[self.method]
            if first:
                inbox.update((directory/job_id, None) for job_id in unadopted)
                self.state.scaled_recovered.add(self.method)
            if first and boundary:
                self.state.scaled_boundary_ready[self.method].update(
                    row['configuration_id'] for row in adopted.values() if row['scaled_cycle_boundary'])
            if replay and not self.scaled_registration_replay:
                self.state.scaled_adopted_history[self.method] = jobs
            elif boundary:
                history = self.state.scaled_boundary_history[self.method]
                history.update(jobs)
                self.state.scaled_adopted_history[self.method] = history
                unmatched = self.state.unmatched_scaled_completions[self.method]
                jobs = (job for job in history if job not in unmatched)
            inbox.update(dict.fromkeys(jobs))

    def width_boundary_candidates(self, configuration_ids):
        with self.state.cv:
            pending = self.state.scaled_boundary_ready[self.method]
            ready = pending.intersection(configuration_ids)
            pending.difference_update(ready)
            return ready

    def start_width_boundary_adoption(self, methods):
        """Consume newly accepted Q3 while no width selector owns the inbox."""
        if not getattr(self.state, 'width_boundary_adoption', False):
            return None
        state = self.state
        stop = threading.Event()
        marker = self.run_dir/'STOP_REQUESTED.json'

        def stopped():
            return stop.is_set() or state.closed or state.failure is not None or marker.exists()

        def drain():
            examined = set()
            while not stopped():
                with state.cv:
                    revision = state.cv.revision
                    pending = defaultdict(dict)
                    for method in methods:
                        for job in state.scaled_completions[method]:
                            task = state.tasks.get(job)
                            if (job not in examined and task is not None and task.status == 'DONE'
                                    and getattr(task, 'validated_transfer', None) is not None):
                                # Projected horizons can have a fixed route
                                # in their owning selector view alone.
                                pending[task.view][job] = task.proposal
                for view, proposals in pending.items():
                    examined.update(proposals)
                    for _ in view.read_scaled_completions(
                            None, boundary_proposals=proposals, stopped=stopped):
                        pass
                with state.cv:
                    state.cv.wait_for(lambda: stop.is_set() or state.cv.revision != revision)

        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rpe-boundary-adoption')
        future = pool.submit(drain)
        pool.shutdown(wait=False)

        def finish():
            with state.cv:
                stop.set()
                state.cv.notify_all()
            try:
                future.result()
            finally:
                pool.shutdown()

        return finish

    def _adopt_answer(self, job, proposal, answer, *, boundary_request_sha=None, defer_publication=False):
        current = self.store.row(job.name)
        scaled_cycle_boundary = boundary_request_sha is not None
        summary = None
        if scaled_cycle_boundary and (not current or current['state'] != 'ACCEPTED'
                or not current['attempt_id'] or not current['completion_sha256']
                or current['request_sha256'] != boundary_request_sha):
            return
        if current and current['state'] == 'ACCEPTED':
            if (answer.get('status') in (O.PASS,O.FAIL,'INCONCLUSIVE') and
                    answer.get('MSE_lower') is not None and answer.get('MSE_upper') is not None):
                def bound(value):
                    return {k:v for k,v in O.jsonable(Fraction(value)).items() if k in ('numerator','denominator')}
                summary=dict(status=answer['status'],MSE_lower=bound(answer['MSE_lower']),
                             MSE_upper=bound(answer['MSE_upper']))
            # The row was just read from the same queue. An already adopted
            # result needs no write transaction: adopt() would return False.
            options = {'scaled_cycle_boundary': True} if scaled_cycle_boundary else {}
            adopted = current.get('adopted_epoch') is None and self.store.adopt(
                current['job_id'],summary=summary,**options)
            if not defer_publication:
                self._sync_ledger()
            if not adopted:
                with self.state.cv:
                    self.state.scaled_completions[self.method].pop(job, None)
                return
        if defer_publication:
            return partial(self._publish_adoption, job, proposal, answer, current, summary, scaled_cycle_boundary)
        self._publish_adoption(job, proposal, answer, current, summary, scaled_cycle_boundary)
        return True

    def _publish_adoption(self, job, proposal, answer, current, summary, scaled_cycle_boundary):
        with self.state.cv:
            task = self.state.tasks.get(job)
            if scaled_cycle_boundary:
                request_sha, result_sha = current['request_sha256'], current['completion_sha256']
                self.state.scaled_boundary_history[self.method][job] = dict(request_sha256=request_sha,
                    completion_sha256=result_sha, outcome_status=answer['status'], scaled_cycle_boundary=True,
                    attempt_id=current['attempt_id'])
                self.state.scaled_boundary_ready[self.method].add(proposal['configuration_id'])
                if cached := getattr(task, 'validated_transfer', None):
                    marker, key, _ = cached
                    self.state.scaled_adopted_answers[job] = ((marker, request_sha, result_sha, key), dict(answer))
            if task is not None:
                task.validated_transfer = None
        super()._adopt_answer(job, proposal, answer)
        if current and current['state'] == 'ACCEPTED':
            if (summary is not None and answer.get('source') in ('NEW_Q3_JOB', 'ARTIFICIAL_JOB')
                    and (current['request'].get('origin') or {}).get('kind') == 'RPE_SCALED_SHOTS_V1'
                    and self.same_route(job, proposal['configuration_id'], request=current['request'])):
                replay = dict(job_id=job.name, configuration_id=proposal['configuration_id'],
                              request_sha256=current['request_sha256'], completion_sha256=current['completion_sha256'],
                              attempt_id=current['attempt_id'], outcome_status=answer['status'],
                              scaled_cycle_boundary=scaled_cycle_boundary)
                # Only after durable adoption. Width handoffs keep their own
                # one-shot receipt and cleanup, including across restarts.
                if not scaled_cycle_boundary and all(self._replay_identity(replay)):
                    self._remember_replay(job, replay, proposal, current['request'], answer)
                    if getattr(self, 'scaled_registration_replay', False):
                        with self.state.cv:
                            self.state.scaled_adopted_history[self.method][job] = replay
                self._index_adopted_replay(job, replay, proposal, current['request'], answer)
            self._release_adopted_task(job, current['request_sha256'])
        if (current and current['state'] == 'ACCEPTED' and current.get('host_id') == 'local' and current.get('attempt_id')
                and os.environ.get('RPE_PBS_INDEPENDENT_PREPARATION') == '1'):
            from .rpe_worker_storage import reclaim_transferred_attempt

            profile = self.distributed.get('local_worker') or {}
            spool = Path(profile.get('work_dir') or self.run_dir/'worker')
            reclaim_transferred_attempt(profile.get('storage_limit'), spool/job.name/current['attempt_id'])

    def _release_adopted_task(self, job, request_sha256):
        """Free what a finished, durably adopted Q3 task no longer uses.

        The task object stays in ``state.tasks`` as DONE, so every lookup
        (standby re-offers, ``_enqueue``, ``answer``) behaves as before.
        Only its per-task executor copy (``for_method``), its decoded route
        and its timing input are dropped; scheduler loops read just
        ``view.method`` and ``rule['kind']`` of a DONE task.  The readiness
        decision of the accepted request is not consulted again either.  A
        restarted controller keeps none of these for accepted rows.
        """
        s = self.state
        with s.cv:
            cache = self.eligibility_policy_cache.get('live_checks')
            if cache is not None:
                cache.pop((job.name, request_sha256), None)
            task = s.tasks.get(job)
            if (task is None or task.status != 'DONE' or task.error is not None
                    or job in s.pids or job in s.external
                    or getattr(task.view, 'method', None) != self.method):
                return
            rule = task.rule
            if isinstance(rule, dict) and set(rule) != {'kind'}:
                task.rule = {'kind': rule.get('kind')}
            task.view = self
            task.__dict__.pop('q3_timing_input', None)

    def scope_unknown(self, job, proposal, answer):
        answer = super().scope_unknown(job, proposal, answer)
        if (answer is None or answer['status'] != 'UNKNOWN' or self.state.failure
                or answer.get('failure_scope') == 'CONFIGURATION'):
            return answer
        # A transferred result is checked before publication. Only isolate a
        # failure at the job directory that owns the exact durable request.
        if job != self.job_dir(proposal):
            return answer
        row = self.store.row(job.name)
        if not row or not row['attempt_id'] or not row['host_id'] or row['method'] != self.method:
            return answer
        request = row['request']
        if (request['configuration_id'] != proposal['configuration_id']
                or request['optimizer_source'] != self.computation_source
                or O.interleave(request['N_X'], request['N_Y']) != tuple(proposal['vector'])
                or not self.same_route(job, proposal['configuration_id'], request=request)):
            return answer
        reason = answer.get('reason')
        if (row['state'] not in ('UNKNOWN', 'ACCEPTED')
                and reason not in ('WORKER_CONTACT_LOST', 'WORKER_RESULT_MISMATCH')):
            return answer
        return dict(answer, failure_scope='CONFIGURATION',
                    reason=reason or row['detail'].get('reason') or 'WORKER_STATE_UNKNOWN_RECONCILIATION_REQUIRED')

    def _demand_has_queue_room(self):
        # Standby is a prefetch window, not a priority inversion. Permit one
        # queued demand per method outside it. Claim still enforces resource
        # availability and the ordinary method budget.
        return self._standby_has_capacity() or not queued_count(self.state,'demand',self.method)

    def answer_accepted(self, proposal):
        """Adopt an eligible head whose existing attempt has already been accepted."""
        if self._user_stop_requested():
            return dict(status='STOP_REQUESTED', calls=0)
        job = self.job_dir(proposal)
        owner = self.store.attempt_owner(job.name)
        if owner is None or owner['state'] != 'ACCEPTED':
            return None
        with self.state.cv:
            task = self.state.tasks.get(job)
            if task is not None and not task.event.is_set():
                return None  # The transfer has yet to publish its validated files.
        if self._wait_candidate_preparation(proposal, wait=False) is not None:
            return None
        return self.answer(proposal, allow_new=False)

    def answer_now(self, proposal):
        """Advance one independent scaled allocation without waiting for its worker."""
        if self._user_stop_requested():
            return dict(status='STOP_REQUESTED', calls=0)
        blocked = self._wait_candidate_preparation(proposal, wait=False)
        if blocked is not None:
            return blocked
        if self.route(proposal['configuration_id']) is None:
            return dict(status='NO_ROUTE', calls=0)
        job = self.job_dir(proposal)
        row = self.store.row(job.name)
        if row and self._technical_q3_waiting(row, job):
            return dict(status='DISPATCH_PENDING', reason='Q3_TECHNICAL_RECOVERY_PENDING',
                        job_id=job.name, calls=0)
        with self.state.cv:
            revision = getattr(self.state, 'probe_revision', 0)
            crowded = ((row is None or row['state'] == 'CANCELLED')
                       and not self._budget_reserved() and not self._demand_has_queue_room())
        # Normal enqueue already verifies prior ownership. Only check here
        # when an existing owner would let this head pass a full queue.
        if crowded and not self.has_job(proposal):
            with self.state.cv:
                if not self._budget_reserved() and not self._demand_has_queue_room():
                    return dict(status='DISPATCH_PENDING', reason='Q3_QUEUE_WINDOW_FULL', job_id=job.name, calls=0)
        task = self._enqueue_demand(proposal)
        if task is _CHECK_PENDING or (task and not task.event.is_set()):
            return dict(status='DISPATCH_PENDING', reason='Q3_PREFLIGHT_OR_RESULT_PENDING',
                        job_id=job.name, probe_revision=revision, calls=0)
        if task is False:
            if job.name in self.eligibility_holds:
                return self._held_answer(proposal, wait_for_probe_host=True)
            return dict(status='BUDGET_EXHAUSTED', calls=0)
        result = self.answer(proposal, allow_new=False)
        if result is None and self._user_stop_requested():
            return dict(status='STOP_REQUESTED', calls=0)
        if (result is not None and result['status'] in (O.PASS, O.FAIL, 'INCONCLUSIVE')
                and not result.get('calls', 0) and row and row['state'] == 'ACCEPTED'
                and row.get('adopted_epoch') is not None):
            # A directly requested answer can also be an already-adopted
            # evaluation, even when the streaming history has not yielded it.
            result = dict(result, same_run_adopted_history=True)
        return result if result is not None else dict(status='TECHNICAL_HOLD', reason='Q3_NOT_AVAILABLE', calls=0)

    def _technical_q3_waiting(self, row, job):
        from .rpe_q3_recovery import retry_blocked_by_detail, retry_proof
        if row['state'] == 'UNKNOWN' and (row['detail'].get('collection_retry_pending')
                or row['detail'].get('resource_released') is not True):
            return not retry_blocked_by_detail(row['detail'])
        proof = retry_proof(row, job)
        if proof is None:
            return False
        charge = int(proof.get('scientific_execution_started') is not False)
        budget = self.state.budgets.get(row['method'])
        return type(budget) is not int or self.store.counts(row['method']) + charge <= budget

    def q3_recovery_pending(self, proposal):
        job=self.job_dir(proposal)
        row=self.store.row(job.name)
        if not row:return False
        return row['state'] in ('QUEUED','ASSIGNED','STARTING','RUNNING','COMPLETED_PENDING_TRANSFER') or self._technical_q3_waiting(row,job)

    def _dispatch_wait_stable(self, row):
        """A re-answer of this deferral would be the same DISPATCH_PENDING.

        answer_now returns an existing, uncancelled Q3 task before any other
        check can resolve it, and that task alone ends the wait (its event).
        """
        if row.get('reason') != 'Q3_PREFLIGHT_OR_RESULT_PENDING' or not row.get('job_id'):
            return False
        task = self.state.tasks.get(self.run_dir/'jobs'/self.method/row['job_id'])
        return task is not None and task.status != 'CANCELLED' and not task.event.is_set()

    def await_dispatch(self, pending, *, selective=False):
        """Wait for a publication or a host proof after checking independent work.

        With ``selective`` the wake-up is the same, but a True result becomes
        the job ids whose answer can have changed (P5). True still means
        "answer every deferral again": a completion or new READY candidate is
        pending, or a deferral has no job id. An unchanged deferral only gets
        the probe revision its re-answer would record.
        """
        if selective:
            with self.state.cv:
                revision = getattr(self.state, 'probe_revision', 0)
                for row in pending:
                    if 'probe_revision' in row and self._dispatch_wait_stable(row):
                        row['probe_revision'] = revision
        woke = self._await_dispatch(pending)
        if not selective or not woke:
            return woke
        with self.state.cv:
            if (self.scaled_completion_pending() or getattr(self, 'ready_pending', lambda: False)()
                    or any(not row.get('job_id') for row in pending)):
                return True
            return frozenset(row['job_id'] for row in pending if not self._dispatch_wait_stable(row))

    def _await_dispatch(self, pending):
        with self.state.cv:
            if self.state.closed or self.state.failure or self._user_stop_requested():
                return False
            ready_pending = getattr(self, 'ready_pending', lambda: False)
            if self.scaled_completion_pending() or ready_pending():
                return True
            q3 = [row for row in pending if row['reason'] == 'Q3_PREFLIGHT_OR_RESULT_PENDING']
            jobs = {row['job_id'] for row in q3}
            revision = getattr(self.state, 'probe_revision', 0)
            if any(revision != row['probe_revision'] for row in q3):
                return True
            if any(row['reason'] in ('Q3_TECHNICAL_RECOVERY_PENDING', 'Q3_NO_ACCEPTING_PROBE_HOST')
                   for row in pending):
                self.state.cv.wait(.25)
                return True  # recheck host admission, budget and STOP
            queue_wait = any(row['reason'] == 'Q3_QUEUE_WINDOW_FULL' for row in pending)
            if queue_wait or (q3 and self.live_readiness_inflight) or any(
                    task.job.name in jobs and task.status in ('QUEUED', 'RUNNING', 'DONE')
                    for task in self.state.tasks.values()):
                self.state.cv.wait(.25)
                return True
        preparation = {row['job_id'] for row in pending if row['reason'] == 'CANDIDATE_PREPARATION_RUNNING'}
        wait_ended = lambda: self._user_stop_requested() or ready_pending() or self.scaled_completion_pending()
        return bool(self.ready_preparations(preparation, wait=True, stop_requested=wait_ended)
                    or ready_pending() or self.scaled_completion_pending())

    def answer(self, proposal, allow_new=True):
        blocked = self._wait_candidate_preparation(proposal)
        if blocked is not None: return blocked
        job = self.job_dir(proposal)
        row = self.store.row(job.name)
        if row and row['state'] not in ('ACCEPTED', 'CANCELLED'):
            with self.state.cv:
                row = self.store.row(job.name)
                if row and row['state'] not in ('ACCEPTED', 'CANCELLED'):
                    self._restore_task(row, proposal, demand=True)
        answer = super().answer(proposal, allow_new)
        if answer and answer.get('status') == 'UNKNOWN' and getattr(self,'defer_technical_q3',False):
            current=self.store.row(job.name)
            if current and self._technical_q3_waiting(current,job):
                return dict(status='DISPATCH_PENDING',reason='Q3_TECHNICAL_RECOVERY_PENDING',job_id=job.name,
                            calls=answer.get('calls',0))
        if answer and answer.get('status') == 'RESELECT_READY':
            return answer  # a concurrent transfer is not adoption by this selector
        if answer and answer.get('status') == 'BUDGET_EXHAUSTED' and job.name in self.eligibility_holds:
            return self._held_answer(proposal)
        return self.scope_unknown(job, proposal, answer)

    def record_prior_result_reuse(self, job):
        job = Path(job)
        if job.parent.parent != self.run_dir/'jobs':
            return
        # This set only suppresses duplicate timing events. The caller has
        # already checked the current outcome, route and input evidence.
        with self.state.reuse_lock:
            if not getattr(self.state, 'reuse_history_loaded', False):
                _, jobs = reuse_history(self.run_dir/'PROGRESS.jsonl')
                self.state.reused_jobs.update(jobs)
                self.state.reused_jobs.update(self.store.result_reuses())
                self.state.reuse_history_loaded = True
            if job.name in self.state.reused_jobs:
                return
        host = self.store.accepted_host(job.name, job.parent.name)
        if host is not None:
            with self.state.reuse_lock:
                if job.name in self.state.reused_jobs:
                    return
                self.store.record_result_reuse(job.name, host)
                self.state.reused_jobs.add(job.name)
            # The queue event is the single durable reuse record; metrics
            # still read historical PROGRESS rows for old runs.

    @staticmethod
    def _outcome_marker(job):
        stat = (job/'OUTCOME.json').stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    def _transfer_validation_key(self, proposal, request=None):
        from .rpe_q3_coordinator import digest

        cid = proposal['configuration_id']
        route = self.route(cid)
        expected = self.expected_for(cid, route)
        risk = (route or {}).get('horizon_risk_source')
        origin = proposal.get('origin')
        if origin is None and request is None:
            return None  # preserve the normal REQUEST-origin fallback
        if origin is None:
            origin = request.get('origin')
        return (cid, tuple(proposal['vector']), tuple(expected.get(k) for k in
                ('total_configuration_id', 'binding_id', 'M')),
                digest(risk) if risk is not None else None, (origin or {}).get('kind'))

    def _cached_transfer_answer(self, job, proposal, calls):
        with self.state.cv:
            cached = getattr(self.state.tasks.get(job), 'validated_transfer', None)
        if cached is not None:
            marker, key, answer = cached
            try:
                current = self._outcome_marker(job)
            except OSError:
                current = None
            if marker == current and key == self._transfer_validation_key(proposal):
                locator = job.relative_to(self.root) if job.is_relative_to(self.root) else job
                return dict(answer, job=str(locator), calls=calls)
        return None

    def _ingest_current_answer(self, job, proposal, calls):
        answer = self._cached_transfer_answer(job, proposal, calls)
        if answer is None:
            return self.ingest(job, proposal, calls)
        if calls == 0:
            self.record_prior_result_reuse(job)
        return answer

    def ingest(self, job, proposal, calls):
        answer = super().ingest(job, proposal, calls)
        if calls == 0:
            self.record_prior_result_reuse(job)
        return answer

    def metrics(self):
        with self.state.cv:
            snapshot = copy(self)
            snapshot.state = copy(self.state)
            snapshot.state.cv = threading.Condition()
            snapshot.state.tasks = {job: copy(task) for job, task in self.state.tasks.items()}
            with self.worker_state_batch_lock:
                snapshot.state.metrics = self.state.metrics.copy()
            snapshot.state.queue_observer_profile=dict(getattr(self.state,'queue_observer_profile',{}))
            snapshot.state.by_method = {m: counts.copy() for m, counts in self.state.by_method.items()}
            snapshot.hosts = self.hosts.copy()
            snapshot.eligibility_holds = self.eligibility_holds.copy()
            snapshot.preparation_pending = {
                job: dict(record, failures=record.get('failures', {}).copy())
                for job, record in self.preparation_pending.items()}
        return snapshot._metrics_snapshot(self._reuse_counts())

    def _reuse_counts(self):
        # Reuses are distinct saved jobs, not the number of times the same
        # optimizer reread one receipt. Keep legacy jobless log rows readable.
        counts, jobs = reuse_history(self.run_dir/'PROGRESS.jsonl')
        if hasattr(self, 'store'):
            for job, host in self.store.result_reuses().items():
                if job not in jobs:
                    counts[host] += 1
        return counts

    def _metrics_snapshot(self, reused):
        result = super().metrics()
        lost = [job.name for job, task in self.state.tasks.items()
                if getattr(task, 'error', None) == 'WORKER_CONTACT_LOST']
        by_host, rows = self.store.metric_snapshot(lost)
        for host, count in reused.items():
            if host in by_host:
                by_host[host]['reused'] = count
        admission_policy, admission_error = self._host_admission_policy()
        admissions = {host:self._host_admission(host, admission_policy, admission_error)
                      for host in sorted(set(self.hosts) | set(admission_policy['hosts']))}
        result.update(distributed=True, by_host=by_host, host_admission=admissions,
                      queue_observer_profile=dict(getattr(self.state,'queue_observer_profile',{})),
                      ledger_batching={key:self.state.metrics.get(key,0) for key in (
                          'preparation_reservation_batch_items','preparation_reservation_batch_commits',
                          'initial_readiness_write_seconds','initial_readiness_lock_wait_seconds',
                          'initial_readiness_batch_items','initial_readiness_batch_commits',
                          'worker_state_batch_items','worker_state_batch_commits',
                          'q3_completion_batch_items','q3_completion_batch_commits')},
                      pbs=self.pbs_manager.metrics() if self.pbs_manager else None,
                      host_admission_error=admission_error,
                      allocation_settings=deepcopy(self.allocation_settings),
                      automatic_capacity=self.state.allocation_auto,
                      unresolved_owned_attempts=len(self._owned_attempts()),
                      unresolved_q3_attempts=[
                          {key: row[key] for key in ('method', 'job_id', 'attempt_id', 'host_id')}
                          for row in rows if not row['is_preparation']
                          and (row['state'] == 'UNKNOWN' or
                               getattr(self.state.tasks.get(self.run_dir/'jobs'/row['method']/row['job_id']),
                                       'error', None) == 'WORKER_CONTACT_LOST')],
                      host_offers={host:dict(capacity=info.get('capacity'),
                          fresh_free_slots=self._offer_free(host, admission_policy, admission_error),
                          reported_free_slots=info['reported_slots'],
                          observed_age_seconds=time.monotonic()-info.get('observed_monotonic', time.monotonic()),
                          priority_group=self._host_rank(host), resource_report=info.get('resource_report'),
                          capacity_feedback=self._capacity_feedback(host))
                          for host, info in self.hosts.items()},
                      persistent_reserved={m:self.store.counts(m) for m in self.routes},
                      host_eligibility_holds=deepcopy(self.eligibility_holds),
                      preparation=self.store.preparation_counts(),
                      preparation_readiness_pending={job:dict(stage=value['request']['preparation']['stage'],eligible_host_ids=value['decision']['eligible_host_ids'],failures=value.get('failures',{}))for job,value in self.preparation_pending.items() if self.store.row(job) is None},
                      actual_OS_host_count='recorded by integration harness; host IDs alone do not establish separate machines')
        return result

    def _detach_ended_pressure_tasks(self):
        """Stop draining attempts the memory pilot already ended, when no requeue may follow.

        Requeueing is withheld under a user STOP or a failure, so such a task would
        stay RUNNING in memory and the drain would never finish. Only the
        in-memory wait ends: the UNKNOWN row, its owner and attempt stay in the
        ledger, and the next controller requeues them. Called with the state lock.
        """
        from .rpe_q3_recovery import ended_pressure_attempt

        s = self.state
        if self.method is not None or not (s.failure or self._user_stop_requested()):
            return 0
        detached = 0
        for job, task in list(s.tasks.items()):
            if task.status != 'RUNNING':
                continue
            try:
                row = self.store.row(job.name)
            except (OSError, sqlite3.Error, ValueError):
                continue  # read again on the next check
            if not ended_pressure_attempt(row) or s.tasks.get(job) is not task or task.status != 'RUNNING':
                continue
            s.active -= 1
            del s.tasks[job]
            s.external.pop(job, None)
            s.pids.pop(job, None)
            detached += 1
            self.log(event='ENDED_PRESSURE_ATTEMPT_DETACHED', job=job.name, attempt_id=row['attempt_id'],
                     state=row['state'], owner_preserved=True, automatic_retry=False)
        if detached:
            s.cv.notify_all()
        return detached

    def finish(self):
        rollover = self._controller_rollover_requested()
        if rollover:
            with self.state.cv:
                self._release_rollover_waiters()
        if self.method is not None: return super().finish()
        if self.state.driver.closed: return
        # Optional diagnostics never extend search shutdown. The durable queue
        # retains both queued requests and the original owner/attempt of work
        # already assigned. Workers supervise their children independently;
        # stopping a polling daemon below never signals scientific children.
        # A subsequent controller reconciles the same rows, without retry.
        with self.state.cv:
            if self.state.failure or rollover or self._user_stop_requested():
                self.state.retain_queued_preparation = False
            for job, task in list(self.state.tasks.items()):
                if not getattr(task, 'optional_price_validation', False): continue
                if task.status == 'RUNNING': self.state.active -= 1
                del self.state.tasks[job]
                self.state.external.pop(job, None)
                self.state.pids.pop(job, None)
                self.log(event='OPTIONAL_VALIDATION_DETACHED',job=job.name,state=task.status,
                         owner_preserved=True,automatic_retry=False)
            self.state.cv.notify_all()
        super().finish()
        self.prelaunch_recovery_lane.shutdown(wait=True, cancel_futures=True)
        pool = getattr(self.state, 'technical_q3_recovery_pool', None)
        if pool is not None:
            # The closed state prevents new scans and further requeues.
            pool.shutdown(wait=True, cancel_futures=True)
        self._close_live_readiness()
        if self.pbs_manager:
            # A closed controller grants no further jobs. Retain the shared
            # reservation even after a technical controller failure; the
            # ordinary Resume must still reconcile every owned attempt.
            retain = (self.pbs_manager.retain_between_batches
                      and not self._user_stop_requested())
            self.pbs_manager.close(retain_allocation=retain)
        self.stop_controller_relay()
        try:
            self._finish_local_worker()
        finally:
            self._close_worker_rpc()
            if self.local_pbs_horizon or getattr(self.store, 'ledger_journal', None) is not None:
                self.store.close_connections()
        index = getattr(self.state, 'selector_replay_index', None)
        if index is not None and index.error is not None and not index.error_reported:
            # A mismatch detected while draining for a handoff must also
            # fail the normal controller exit, after releasing its resources.
            index.error_reported = True
            raise index.error

    def advance_cycle(self):
        """Keep live ownership; drop only terminal, durably adopted task objects.

        Long-lived services must not keep every previous candidate's copied
        route/context in memory or rescan the entire invocation log per cycle.
        """
        terminal = {r['job_id']:r for r in self.store.metric_rows()
                    if r['state']=='ACCEPTED' and r['adopted_epoch'] is not None
                    or r['state']=='CANCELLED' and r['attempt_id'] is None}
        with self.state.cv:
            s=self.state
            for job, task in list(s.tasks.items()):
                row=terminal.get(job.name)
                if row is None or job in s.pids or job in s.external:
                    continue
                if ((task.status=='DONE' and row['state']=='ACCEPTED') or
                        (task.status=='CANCELLED' and row['state']=='CANCELLED')):
                    if task.started and task.rule['kind'] not in ('artificial','preparation'):
                        s.metrics['archived_real_route_launches'] += 1
                    del s.tasks[job]
            with self.lock:
                self.progress_start=diagnostic_size(self.run_dir/'PROGRESS.jsonl')
            s.cycle_measurement_seed=dict(monotonic=time.monotonic(),capacity=self.capacity,
                active=[task.job.name for task in tasks_with_status(s,'RUNNING')],
                queued=[task.job.name for task in tasks_with_status(s,'QUEUED')])

    def queued_preparation_count(self):
        with self.store._connection() as db:
            return db.execute("SELECT count(*) FROM jobs WHERE state='QUEUED' "
                              "AND method LIKE 'PREPARATION:%' "
                              "AND NOT coalesce(json_extract(request,'$.preparation.optional_price_validation'),0) "
                              "AND json_extract(request,'$.preparation.comparison_of') IS NULL").fetchone()[0]

    def await_dispatchable_preparation(self):
        policy, error = self._host_admission_policy()
        owned = self._owned_attempts()
        offers = {host: self._offer_free(host, policy, error, owned=owned) for host in self.hosts.copy()}
        ready = [task for task in self._ready_queue() if task.rule['kind'] == 'preparation' and task.demand]
        jobs = self._match_ready_jobs(ready, {host: slots for host, slots in offers.items() if slots}, owned=owned)
        return self.ready_preparations(jobs, wait=True, stop_requested=self._user_stop_requested)

    def _close_worker_rpc(self):
        if self.rpc_server is not None:
            self.rpc_server.shutdown()
            self.rpc_server.server_close()
            self.rpc_thread.join()
            self.rpc_server = None

    def _local_attempts_settled(self, profile_path):
        try:
            profile = json.loads(profile_path.read_text())
            if any(row['host_id'] == profile['host_id'] for row in self._owned_attempts()):
                return False
            work = Path(profile['work_dir'])
            return work.is_dir() and all(
                json.loads(path.with_name('WORKER_STATE.json').read_text())['state'] in ('TRANSFERRED','SUPERSEDED')
                for path in work.glob('*/*/ASSIGNMENT.json'))
        except (OSError, ValueError, KeyError):
            return False

    def _finish_local_worker(self):
        from . import rpe_q3_coordinator as Q

        profile_path = self.run_dir/'distributed'/'LOCAL_WORKER.json'
        handoff = self._controller_rollover_requested()
        if self.local_worker is None:
            if handoff:
                from .rpe_pbs_attempt_control import controller_rollover_requested
                if (getattr(self, '_local_controller_rollover', False)
                        or controller_rollover_requested(self.run_dir)):
                    return  # The keeper checks the spool lock before replacing the controller.
            if self._local_daemon_alive(self.local_worker_pid, profile_path):
                os.kill(self.local_worker_pid, signal.SIGTERM)
            return
        worker = self.local_worker
        if handoff:
            # Leave the RPC open while the old poller finishes in-flight
            # spool writes and relinquishes WORKER.lock. Nobody signals its
            # attempt supervisors.
            if os.environ.get('PBS_JOBID'):
                from .rpe_pbs_attempt_control import ShutdownProgress, owned_shutdown_children

                progress = ShutdownProgress()
                progress.mark('controller', 'waiting_for_local_poller_handoff')
                from .rpe_keeper_handoff import watching
                while True:
                    if watching(self.run_dir, worker.pid, os.getpid()):
                        # The old process now only reaps its children. The gateway
                        # independently requires WORKER.lock to be free.
                        self.log(event='PBS_POLLER_RETIRED', pid=worker.pid)
                        return
                    try:
                        worker.wait(timeout=2)
                        break
                    except subprocess.TimeoutExpired:
                        progress.report(lambda: [dict(role='queue-worker', pid=worker.pid),
                                                 *owned_shutdown_children(worker.pid)])
            else:
                worker.wait()
            from .rpe_pbs_pending_q3 import scope
            release = scope(self.run_dir)
            Q.atomic_json(self.run_dir/'distributed'/'LOCAL_WORKER_EXIT.json',
                          dict(pid=worker.pid, controller_pid=os.getpid(), returncode=worker.returncode,
                               reason='RELEASE_PENDING_Q3_HANDOFF' if release else 'CONTROLLER_ROLLOVER'))
            if (release or getattr(self, '_local_controller_rollover', False)) and worker.returncode:
                raise RuntimeError('Local polling worker failed during controller handoff')
            return
        worker.terminate()
        if self._local_attempts_settled(profile_path):
            # The last poll depends on this endpoint. Once receipts are
            # transferred, close intake before waiting for the daemon.
            self._close_worker_rpc()
        reason = 'GRACEFUL'
        try:
            worker.wait(timeout=10)
        except subprocess.TimeoutExpired:
            if not self._local_attempts_settled(profile_path):
                raise
            # Only the owned polling Popen stops here, after both ledgers
            # confirm settlement. Scientific supervisors are detached.
            worker.kill()
            worker.wait(timeout=3)
            reason = 'IDLE_POLLER_STOPPED_AFTER_RPC_CLOSE'
        Q.atomic_json(self.run_dir/'distributed'/'LOCAL_WORKER_EXIT.json',
                      dict(pid=worker.pid, returncode=worker.returncode, reason=reason))


def optimize(root,problem,*,executor,methods=None,close_executor=True,defer_rollover_report=False,**kwargs):
    """Parallel methods; each retains O.optimize/run_method's own adoption order."""
    methods=list(methods or problem['methods'])
    if defer_rollover_report:
        kwargs['defer_rollover_report'] = True
    finalizers = {}
    ready_source = kwargs.get('ready_source')
    search = problem.get('search', {})
    grid = search.get('scaled_shots') or {}
    finish_small = (len(methods) > 1 and search.get('rule') == 'RPE_SCALED_SHOTS_V1'
                    and not grid.get('adaptive_boundaries') and O.execution_search_policy(search, executor).get(
                        'finish_small_scaled_points') is True)
    initial_point = (float('-inf'), min(grid['M'])) if finish_small else None
    active_points = dict.fromkeys(methods, initial_point)
    # Selectors that have not yet indexed their inputs. Meanwhile no other
    # selector adopts its deferred standby results on arrival
    # (rpe_scaled_shots.run arrival_blocked). Like active_points, a method
    # counts from the start, before its selector is submitted.
    registering = set(methods) if finish_small else set()

    def mark_registration(selector, pending):
        with executor.state.cv:
            if pending:
                registering.add(selector)
            elif selector in registering:
                registering.discard(selector)
                executor.state.cv.notify_all()

    def registering_elsewhere(selector):
        with executor.state.cv:
            return any(other is not selector for other in registering)

    def admit_point(selector, point, *, wait):
        with executor.state.cv:
            if active_points.get(selector) != point:
                active_points[selector] = point
                executor.state.cv.notify_all()
            # Register one same-M grid step ahead so readiness can begin
            # before the last smaller trial returns. The queue still gives
            # smaller ready work priority and checks resources at assignment.
            if wait and any(other is not None and other < point
                            and not (other[1] == point[1] and other[0] + 1 == point[0])
                            for other in active_points.values()):
                # Wake also on READY, a completion or STOP, so the caller can
                # refresh its own frontier rather than wait on a stale point.
                executor.state.cv.wait(.25)
                return False
            return True
    keep_active = (not close_executor and isinstance(executor, DistributedExecutor)
                   and executor.distributed.get('work_conserving_search')
                   and (ready_source is not None or getattr(executor.state, 'retain_between_cycles', False)))
    try:
        if kwargs.get('context') is None:kwargs['context']=O.prepare(root,problem,methods=methods)
        with ThreadPoolExecutor(max_workers=max(1,len(methods)))as pool:
            def report_failure(method,future):
                if future.cancelled():return
                error=future.exception()
                if error is None:
                    result=future.result().get(method,{})
                    if result.get('stop_reason')=='UNKNOWN_RESULT':
                        notify=getattr(executor.state,'failure_callback',None)
                        if notify is not None:notify(None)
                    return
                try:executor._stop_after_failure(error)
                finally:O.record_runtime_error(executor.run_dir,error,'METHOD_OPTIMIZE',method=method)
            def finished(method, view, selector, future):
                try:
                    report_failure(method, future)
                finally:
                    if on_input_wait := kwargs.get('on_preparation_input_wait'):
                        on_input_wait(method, frozenset())
                    view.detach_standby_view()
                    with executor.state.cv:
                        active_points.pop(selector, None)
                        registering.discard(selector)
                        executor.state.cv.notify_all()

            def submit(method):
                options = dict(kwargs, close_executor=False) if keep_active else kwargs
                view=executor.for_method(method)
                selector = object()
                if finish_small:
                    with executor.state.cv:
                        # A streamed method may restart before the prior
                        # future's done callback. Give it its own entry.
                        active_points.pop(method, None)
                        active_points[selector] = initial_point
                        registering.discard(method)
                        registering.add(selector)
                    def admission(point, *, wait):
                        return admit_point(selector, point, wait=wait)
                    options = dict(options, small_point_admission=admission,
                                   selector_registration=lambda pending: mark_registration(selector, pending),
                                   inputs_registering_elsewhere=lambda: registering_elsewhere(selector))
                future = pool.submit(O.optimize, root, problem, executor=view,
                                     methods=[method], scaled_finalizers=finalizers, **options)
                future.add_done_callback(lambda done: finished(method, view, selector, done))
                return future

            futures = {m: submit(m) for m in methods}
            if ready_source is None:
                out = {m: futures[m].result()[m] for m in methods}
            else:
                out = {}
                state = executor.state

                def idle_ready():
                    if defer_rollover_report and executor._report_handoff_requested():
                        return []
                    if not keep_active and not executor.has_spare_slot():
                        return []
                    return [m for m in out if m not in futures and ready_source.has_new(m)]

                while futures:
                    with state.cv:
                        revision=state.cv.revision
                        done=[m for m,f in futures.items() if f.done()]
                    ready=[] if done else idle_ready()
                    if not done and not ready:
                        with state.cv:
                            if state.cv.revision==revision and not any(f.done() for f in futures.values()):
                                state.cv.wait()
                        continue
                    for method in done:
                        out[method] = futures.pop(method).result()[method]
                    if not futures or any(r['stop_reason'] == 'UNKNOWN_RESULT' for r in out.values()):
                        # If one method failed, drain the other selector using the
                        # same failure callback and existing stop contract.
                        out.update((m, f.result()[m]) for m, f in futures.items())
                        break
                    restart = idle_ready() if done else ready
                    for method in restart:
                        futures[method] = submit(method)
    except BaseException:
        primary=getattr(executor.state,'primary_exception',None)
        if primary is not None:raise primary
        raise
    finally:
        if close_executor:executor.finish()
        elif not keep_active or executor.state.failure or executor._user_stop_requested():
            for method in methods:executor.for_method(method).finish()
    if defer_rollover_report and executor._report_handoff_requested() and not executor.state.failure:
        from .rpe_pbs_attempt_control import defer_rollover_reports

        if defer_rollover_reports(out):
            return out  # the independent H-chain driver keeps the last complete view
    for method, finalize in finalizers.items():
        finalize(out[method])
    metrics=executor.metrics()
    for m,result in out.items():
        if result.get('rollover_report_deferred'):
            continue
        counts=metrics['by_method'].get(m,{})
        result['adopted_new_calls']=result['new_calls']
        baseline = getattr(executor.state, 'cycle_metric_baseline', {}).get(m, {})
        result['new_calls']=max(0,counts.get('launched',0)-baseline.get('launched',0))
        result['budget']['new_calls']=result['new_calls']
        result['executor_metrics']=dict(metrics,method_launched=result['new_calls'],
            method_adopted=max(0,counts.get('adopted',0)-baseline.get('adopted',0)))
    return out
