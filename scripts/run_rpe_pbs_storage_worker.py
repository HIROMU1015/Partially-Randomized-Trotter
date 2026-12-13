#!/usr/bin/env python3
"""Start the fixed PBS transport with allocation-local gateway storage samples."""
from contextlib import contextmanager, nullcontext
import fcntl
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import threading
import tempfile
import time
from types import SimpleNamespace
import zipfile


COMPUTE_DU_TIMEOUT = 150
PARALLEL_SCAN_INITIAL_TIMEOUT = 360
# A complete directory measurement may legitimately need several minutes.
# This is not a maintenance timeout or an admission-sample lease.
FULL_STORAGE_SWEEP_MIN_TIMEOUT = 480
MAX_COMPUTE_DU_TIMEOUT = 600
MAX_STORAGE_SWEEP_SECONDS = 1800
MAINTENANCE_PASS_SECONDS = 600
STARTUP_MAINTENANCE_GRACE_SECONDS = 120
# A RUN lifecycle pass without remaining work waits this long; one with work
# continues after the next regular maintenance pass.
RUN_LIFECYCLE_IDLE_SECONDS = 1800
LIVE_RECORDS_IDLE_SECONDS = 1800
# Settled Q3 proofs of the running RUN: queue rows examined per part and pass.
LIVE_PROOF_IDLE_SECONDS = 1800
LIVE_PROOF_ROWS = 4000


class MaintenancePass:
    def __init__(self, stop, turns):
        self.stop = stop
        self.turns = turns
        self.deadline = time.monotonic() + MAINTENANCE_PASS_SECONDS

    def is_set(self):
        return (self.stop.is_set() or time.monotonic() >= self.deadline
                or self.turns is not None and self.turns.requested.is_set())


class StorageTurns:
    """Hand the independent worker's maintenance turn to a due capacity scan."""

    def __init__(self):
        self.requested = threading.Event()
        self.maintenance_pending = threading.Event()
        self.lock = threading.Lock()

    def begin_maintenance(self, stop):
        self.maintenance_pending.set()
        while not stop.is_set():
            if not self.requested.is_set() and self.lock.acquire(timeout=0.2):
                if not self.requested.is_set():
                    return True
                self.lock.release()
            stop.wait(0.2)
        self.maintenance_pending.clear()
        return False

    def end_maintenance(self):
        self.maintenance_pending.clear()
        self.lock.release()

    @contextmanager
    def measure(self, stop, timeout):
        deadline = time.monotonic() + timeout
        self.requested.set()
        try:
            while not stop.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                if self.lock.acquire(timeout=min(0.2, remaining)):
                    try:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0 or stop.is_set():
                            break
                        yield remaining
                        return
                    finally:
                        self.lock.release()
            raise subprocess.TimeoutExpired('storage maintenance handoff', timeout)
        finally:
            self.requested.clear()


def scan_timeout(seconds, *, failed=False):
    if type(seconds) not in (int, float) or not 0 <= seconds < float('inf'):
        return COMPUTE_DU_TIMEOUT
    cap = MAX_STORAGE_SWEEP_SECONDS if failed or seconds > MAX_COMPUTE_DU_TIMEOUT else MAX_COMPUTE_DU_TIMEOUT
    return max(COMPUTE_DU_TIMEOUT, int(min(cap, 2*seconds+30)))



def full_storage_sweep_timeout(timeout, policy, report=None):
    """Allow one full scan to finish without repeatedly discarding its work."""
    if policy.get('filesystem_only') is True:
        return timeout
    # A short active-only scan still reports the duration of the last
    # ended-run renewal. Keep that observation in the full sweep budget.
    observed_renewal = (report or {}).get('historical_renewal_seconds')
    if type(observed_renewal) in (int, float) and 0 <= observed_renewal < float('inf'):
        renewal_budget = int(min(MAX_STORAGE_SWEEP_SECONDS, 2 * observed_renewal + 30))
        timeout = max(timeout, renewal_budget)
    return max(FULL_STORAGE_SWEEP_MIN_TIMEOUT, timeout)


def storage_retry_delay(report):
    if report.get('reason') != 'STORAGE_USAGE_UNAVAILABLE':
        return 0
    seconds = report.get('measurement_seconds')
    if type(seconds) not in (int, float) or not 0 <= seconds < float('inf'):
        return 60
    if report.get('measurement_error') in ('TimeoutExpired', 'TimeoutError', 'StorageChildExitPending'):
        deadline = report.get('measurement_timeout_seconds')
        if type(deadline) in (int, float) and 0 < deadline < float('inf'):
            seconds = deadline
        elif MAX_COMPUTE_DU_TIMEOUT < seconds <= MAX_COMPUTE_DU_TIMEOUT + 5:
            # Older receipts included process termination in the elapsed time.
            seconds = MAX_COMPUTE_DU_TIMEOUT
        if seconds <= MAX_COMPUTE_DU_TIMEOUT:
            return 60
    return max(60, min(900, seconds))


def unavailable_storage_report(policy, failure=None):
    """Preserve a confirmed timeout when a sweep produced no shared receipt."""
    limit = None if policy.get('filesystem_only') is True else policy['limit_bytes']
    report = dict(limit_bytes=limit, used_bytes=None, accepting_new_jobs=False,
                  reason='STORAGE_USAGE_UNAVAILABLE')
    if isinstance(failure, subprocess.TimeoutExpired):
        timeout = failure.timeout
        if type(timeout) in (int, float) and 0 < timeout <= MAX_STORAGE_SWEEP_SECONDS:
            report.update(measurement_error=type(failure).__name__,
                          measurement_seconds=timeout, measurement_timeout_seconds=timeout)
    elif isinstance(failure, dict) and not failure.get('persist_error'):
        if failure.get('reason') in ('STORAGE_LIMIT_REACHED', 'FILESYSTEM_SPACE_LOW'):
            return dict(failure, accepting_new_jobs=False)
        if (failure.get('reason') == report['reason']
                and failure.get('measurement_error') in ('TimeoutExpired', 'TimeoutError', 'StorageChildExitPending')):
            report.update({key: failure[key] for key in
                           ('measurement_error', 'measurement_seconds', 'measurement_timeout_seconds')
                           if key in failure})
    return report


def saved_storage_capacity(path, identity, clock):
    """Recover the last measured capacity without renewing its sample clock."""
    try:
        record = json.loads(Path(path).read_bytes())
        if record['policy'] != identity:
            return None
        report = record['report']
        if report.get('reason') == 'STORAGE_USAGE_UNAVAILABLE' and not report.get('persist_error'):
            record = record.get('last_good') or {}
            report = record.get('report') or {}
        observed = record.get('local_observation_clock') or record.get('sample_clock') or {}
        if (record.get('policy') != identity or report.get('accepting_new_jobs') is not True
                or report.get('reason') is not None or report.get('admission_sample') is not True
                or observed.get('clock_id') != clock['clock_id']
                or type(observed.get('monotonic')) not in (int, float)
                or not 0 <= observed['monotonic'] <= clock['monotonic']
                or observed.get('epoch') != record.get('sampled_epoch')):
            return None
        return {key: record[key] for key in
                ('policy', 'sampled_epoch', 'report', 'sample_clock', 'local_observation_clock')
                if key in record}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def historical_renewal_scan_age(record, *, sample_seconds):
    """Sample age at which the ended-run subtotal enters its renewal lead.

    The renewal then runs while readers still use the previous, unexpired
    subtotal. Returns None when the sample carries no historical subtotal.
    """
    report = (record or {}).get('report') or {}
    historical, sampled = report.get('historical_subtotal_epoch'), (record or {}).get('sampled_epoch')
    if (type(historical) not in (int, float) or type(sampled) not in (int, float)
            or not 0 <= sampled-historical < float('inf')):
        return None
    try:
        from trottertracks.rpe_worker_storage import HISTORICAL_STORAGE_RECHECK, historical_renewal_lead
    except ImportError:
        return None  # an older storage module keeps its original cadence
    remaining = HISTORICAL_STORAGE_RECHECK-historical_renewal_lead(report)-(sampled-historical)
    # One sample period past the threshold, so the scan observes the lead.
    return max(sample_seconds, int(remaining)+sample_seconds)


def next_storage_scan_age(record, *, max_age, sample_seconds, low_water_seconds=0):
    """Scan before the low-water lease or the historical subtotal expires."""
    due = _lease_storage_scan_age(record, max_age=max_age, sample_seconds=sample_seconds,
                                  low_water_seconds=low_water_seconds)
    renewal = historical_renewal_scan_age(record, sample_seconds=sample_seconds)
    return due if renewal is None else min(due, renewal)


def _lease_storage_scan_age(record, *, max_age, sample_seconds, low_water_seconds=0):
    """Keep low-water samples until safely before their existing expiry.

    Near the reclaim threshold positive samples keep the original cadence.
    A measured hard hold can wait briefly for reclamation instead of an
    immediate repeat sweep; this never grants admission on a hard hold.
    """
    report = (record or {}).get('report', {})
    used, limit = report.get('used_bytes'), report.get('limit_bytes')
    if (low_water_seconds and type(limit) is int and type(used) is int
            and report.get('accepting_new_jobs') is False
            and report.get('reason') in ('STORAGE_LIMIT_REACHED','FILESYSTEM_SPACE_LOW')):
        return max(60,sample_seconds)
    if type(limit) is not int or limit <= 0:
        return sample_seconds
    if (low_water_seconds and report.get('independent_reserve_lease') is True
            and report.get('accepting_new_jobs') is True and type(used) is int):
        from trottertracks.rpe_worker_storage import independent_reserve_boundary
        if used < independent_reserve_boundary(limit,report):
            measured = report.get('measurement_seconds', 0)
            measured = measured if type(measured) in (int,float) and 0 <= measured < float('inf') else 0
            # Leave one observed sweep duration plus a scheduling margin
            # before the unchanged lease expires. Doubling the measured
            # duration made a >285s sweep start again after only five
            # seconds (even when plenty of hard-quota reserve remained).
            return max(sample_seconds,min(low_water_seconds//2,low_water_seconds-max(60,measured+45)))
        # Close to the hard quota, do not lease a stale positive sample.
        # Space pressure remains a hold until the next real observation.
        return max(sample_seconds,max_age-2*sample_seconds)
    start = report.get('reclaim_start_bytes',limit*80//100)
    if (report.get('accepting_new_jobs') is True and report.get('reason') is None
            and type(used) is int and type(start) is int
            and 0 <= used < min(start,limit*80//100)
            and not report.get('reclaim_pending')):
        target = report.get('reclaim_target_bytes',limit*70//100)
        if low_water_seconds and type(target) is int and used <= target:
            measured = report.get('measurement_seconds', 0)
            measured = measured if type(measured) in (int,float) and 0 <= measured < float('inf') else 0
            # Normally one full scan per five minutes; start earlier when
            # the previous sweep was slow enough to consume the lease.
            return max(sample_seconds, min(low_water_seconds//2,
                        low_water_seconds-max(60,2*measured+30)))
        return max(sample_seconds,max_age-2*sample_seconds)
    return sample_seconds


def startup_maintenance_delay(report, *, remaining, limit, reserve_boundary):
    """Delay only optional maintenance while a current positive sample has reserve."""
    if remaining <= 0 or type(limit) is not int:
        return 0
    used = (report or {}).get('used_bytes')
    if (type(used) is int and 0 <= used < reserve_boundary(limit, report)
            and report.get('accepting_new_jobs') is True and report.get('reason') is None):
        return min(5., remaining)
    return 0  # hard holds, low reserve and unknown capacity remain actionable


def low_water_reclaim_progress(result):
    return any(type(result.get(key)) is int and result[key] > 0 for key in
               ('copied_files','shared_bytes','evicted_prefix_checkpoints',
                'reclaimed_provider_bytes','reclaimed_ended_history_bytes','reclaimed_ended_metadata_bytes',
                'reclaimed_ended_worker_source_bytes','reclaimed_shared_metadata_bytes','reclaimed_delivery_bytes'))


def run_lifecycle_maintenance(policy, molecule, active_namespace, stop, schedule, *, scripts=None,
                              clock=time.monotonic):
    """Close ended RUNs and compact their settled storage after a regular maintenance pass.

    Stages 1 and 3 of the RUN storage lifecycle (scripts/maintain_rpe_run_lifecycle.py: compaction, seal);
    the optimizer itself does no compaction. `scripts` is the transport's
    scripts directory holding that module. Returns the pass summary, or None
    while disabled by `run_lifecycle: false` in the storage policy or not due.
    Errors are reported in the summary and never end regular maintenance.
    """
    if policy.get('run_lifecycle') is False or clock() < schedule.get('next', 0):
        return None
    try:
        if scripts is not None and str(scripts) not in sys.path:
            sys.path.append(str(scripts))
        from maintain_rpe_run_lifecycle import lifecycle_pass

        lock = Path(policy.get('exclusion_file', policy['sample_path'])).with_name('STORAGE_COPY_RECLAIM.lock')
        result = lifecycle_pass(molecule, lock, active_namespace=active_namespace, stop=stop)
    except Exception as error:  # Optional maintenance; the regular pass continues.
        result = dict(status='ERROR', error=f'{type(error).__name__}: {str(error)[:300]}')
    idle = result.get('status') in ('IDLE', 'BUSY', 'ERROR')
    schedule['next'] = clock()+RUN_LIFECYCLE_IDLE_SECONDS if idle else 0
    return result


def run_live_record_maintenance(policy, namespace, stop, schedule, state, *, clock=time.monotonic):
    """Pack launch receipts of the running RUN's settled attempts (plan A1 of the storage lifecycle).

    Uses the molecule's STORAGE_COPY_RECLAIM.lock without waiting; the
    optimizer itself does no packing. `state` keeps per-part progress for this
    process. Only parts whose controller runs on this host are packed; a part
    of the RUN run by another node is listed with `not_local` and left to that
    node's maintenance. Returns the pass summary, or None while disabled by
    `live_attempt_records: false` in the storage policy or not due. Errors are
    reported in the summary and never end regular maintenance.
    """
    import fcntl
    import tempfile
    from trottertracks import rpe_pbs_file_pack as packs

    if policy.get('live_attempt_records') is False or clock() < schedule.get('next', 0):
        return None
    result = dict(status='CHECKED', parts={})
    try:
        lock = Path(policy.get('exclusion_file', policy['sample_path'])).with_name('STORAGE_COPY_RECLAIM.lock')
        with lock.open('a+b') as owner:
            try:
                fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                result['status'] = 'BUSY'
            else:
                parts = Path(namespace)/'independent-search/parts'
                with tempfile.TemporaryDirectory(prefix='rpe-live-records-', dir='/tmp') as scratch:
                    for part in sorted(parts.iterdir()) if parts.is_dir() else ():
                        if stop():
                            break
                        if part.is_symlink() or not (part/'worker').is_dir():
                            continue
                        counts = packs.pack_live_attempt_records(part, scratch, state=state.setdefault(part.name, {}),
                                                                 stop=stop)
                        if any(counts.values()):
                            result['parts'][part.name] = counts
                if stop():
                    result['status'] = 'STOPPED'
    except Exception as error:  # Optional maintenance; the regular pass continues.
        result = dict(status='ERROR', error=f'{type(error).__name__}: {str(error)[:300]}')
    for key in ('packed', 'attempts', 'files', 'reclaimed_bytes', 'retained_bytes', 'failures'):
        result[key] = sum(counts.get(key, 0) for counts in result.get('parts', {}).values())
    # A pass that used its whole budget or found the lock busy continues at the next maintenance pass.
    schedule['next'] = 0 if result['status'] in ('STOPPED', 'BUSY') else clock()+LIVE_RECORDS_IDLE_SECONDS
    return result


def run_live_proof_maintenance(policy, namespace, stop, schedule, state, *, scripts=None, clock=time.monotonic,
                               rows=LIVE_PROOF_ROWS):
    """Convert the gzipped Q3 proofs of the running RUN's settled, adopted attempts to HEXZ.

    The running-part mode of scripts/compact_rpe_pbs_q3_results.py, a few
    thousand queue rows per part and pass; `state` keeps each part's job-ID
    cursor for this process and starts over after the last row, since rows
    settle in no job-ID order. Only parts whose controller runs on this host
    are converted (others are listed with `not_local`). Every reader since
    ef65937758 can restore the exact original gzip bytes. Current readers
    reuse a conversion's byte check while the archive and transfer identities
    match; older readers can still verify by restoring the original. Opt in with
    `live_q3_hexz: true` in the storage policy. Returns the pass summary, or
    None while not enabled or not due. Errors are reported in the summary and
    never end regular maintenance.
    """
    if policy.get('live_q3_hexz') is not True or clock() < schedule.get('next', 0):
        return None
    result = dict(status='CHECKED', parts={})
    try:
        if scripts is not None and str(scripts) not in sys.path:
            sys.path.append(str(scripts))
        import compact_rpe_pbs_q3_results as compact

        lock = Path(policy.get('exclusion_file', policy['sample_path'])).with_name('STORAGE_COPY_RECLAIM.lock')
        parts = Path(namespace)/'independent-search/parts'
        for part in sorted(parts.iterdir()) if parts.is_dir() else ():
            if stop():
                break
            if part.is_symlink() or not (part/'worker').is_dir():
                continue
            try:
                counts = compact.run(part, lock, zstd=True, hex=True, live=True, workers=2, samplers=False,
                                     after_job_id=state.get(part.name), limit=rows, stop=stop,
                                     progress=lambda event: None)
            except BlockingIOError:
                result['status'] = 'BUSY'
                break
            if counts.get('not_local'):
                result['parts'][part.name] = dict(not_local=1)
                continue
            state[part.name] = counts['next_job_id']  # None: the next pass starts over.
            if counts.get('status') == 'DEFERRED' or any(counts.get(key) for key in ('archived', 'failures')):
                result['parts'][part.name] = {key: counts[key] for key in
                                              ('archived', 'reclaimed_bytes', 'retained_bytes', 'failures',
                                               'unsettled', 'status', 'reason', 'detail') if key in counts}
        if stop() and result['status'] == 'CHECKED':
            result['status'] = 'STOPPED'
    except Exception as error:  # Optional maintenance; the regular pass continues.
        result = dict(status='ERROR', error=f'{type(error).__name__}: {str(error)[:300]}')
    for key in ('archived', 'reclaimed_bytes', 'retained_bytes', 'failures'):
        result[key] = sum(counts.get(key, 0) for counts in result.get('parts', {}).values())
    schedule['next'] = 0 if result['status'] in ('STOPPED', 'BUSY') else clock()+LIVE_PROOF_IDLE_SECONDS
    return result


class GatewayStorage:
    def __init__(self, sample, *, max_age, local_clock=False, policy_fingerprint=None, local_report=None,
                 admission_without_storage=False):
        self.policy_fingerprint = policy_fingerprint or (lambda policy: {key: policy[key] for key in ('limit_bytes', 'roots')})
        self.sample = sample
        self.max_age = max_age
        self.local_clock = local_clock
        self.local_report = local_report
        self.admission_without_storage = admission_without_storage
        self.in_progress = sample.with_name("STORAGE_SAMPLE_IN_PROGRESS.json")
        self.generation = None
        self.observed = None

    def admission_report(self, policy, **_):
        if self.admission_without_storage:
            return None
        return self.report(policy)

    def report(self, policy):
        if policy is None:
            return None
        if self.local_clock:
            reader = self.local_report
            if reader is None:
                from trottertracks.rpe_worker_storage import allocation_storage_report as reader
            return reader(policy,self.sample,max_age=self.max_age,
                          fingerprint=self.policy_fingerprint,stale_hold=True)
        limit = None if policy.get('filesystem_only') is True else policy['limit_bytes']
        unavailable = dict(limit_bytes=limit, used_bytes=None,
                           accepting_new_jobs=False, reason='STORAGE_USAGE_UNAVAILABLE')
        try:
            data = json.loads(self.sample.read_bytes())
            if data['policy'] != self.policy_fingerprint(policy):
                return unavailable
            generation = data['sampled_epoch']
            if type(generation) not in (int, float):
                return unavailable
            now = time.monotonic()
            if self.generation is not None and generation != self.generation:
                self.observed = now
            self.generation = generation
            if self.observed is not None and now-self.observed <= self.max_age:
                return data['report']
        except (OSError, KeyError, ValueError, TypeError):
            pass
        return unavailable


def shared_receipt_age(path, before, *, max_age):
    try:
        from trottertracks._pbs_storage_report import shared_filesystem_age
    except ImportError:
        from trottertracks.rpe_worker_storage import shared_filesystem_age
    return shared_filesystem_age(path,before,max_age=max_age)


def translated_storage_report(record, local_epoch):
    """Keep the age of a historical subtotal when translating a shared sample."""
    report=dict(record['report'])
    historical=report.get('historical_subtotal_epoch')
    if historical is not None:
        if (type(historical) not in (int,float) or not 0<=historical<=record['sampled_epoch']
                or report.get('historical_subtotal_clock_id')!=(record.get('sample_clock') or {}).get('clock_id')):
            # A foreign/inconsistent historical epoch cannot renew a lease.
            report['historical_subtotal_epoch']=None
            if report.get('reason') is None:
                report['reason']='STORAGE_USAGE_UNAVAILABLE'
            report['accepting_new_jobs']=False
        else:
            report['historical_subtotal_epoch']=local_epoch-(record['sampled_epoch']-historical)
    return report


class SharedStorageObservation:
    """Translate shared receipts to this node's clock without renewing them.

    Same-boot monotonic timestamps are comparable. For a foreign clock, a
    changed generation after the previous successful read bounds its age.
    """
    def __init__(self, policy, clock, *, warm_start=False):
        self.policy, self.clock = policy, clock
        self.warm_start = warm_start
        self.generation = None
        self.last_poll = None
        self.receipt = None
        self.seen = {}
        self.retry_at = 0

    def observe(self, path):
        now = self.clock()
        try:
            before=path.stat() if self.warm_start and self.generation is None else None
            record = json.loads(path.read_bytes())
            source = record['sample_clock']
            generation = [source['clock_id'], source['monotonic']]
            if (record['policy'] != self.policy or not isinstance(source['clock_id'], str)
                    or type(source['monotonic']) not in (int, float)
                    or not 0 <= source['monotonic'] < float('inf')
                    or type(source['epoch']) not in (int,float) or not 0<=source['epoch']<float('inf')
                    or record['sampled_epoch'] != source['epoch']
                    or not isinstance(record['report'], dict)):
                return None
        except FileNotFoundError:
            self.last_poll = now['monotonic']
            self.generation, self.receipt = None, None
            return None
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if generation != self.generation:
            if source['monotonic'] <= self.seen.get(source['clock_id'], -1):
                # Do not renew a previously observed or rolled-back receipt.
                return None
            self.seen[source['clock_id']] = source['monotonic']
            # For a foreign sample, start the cooldown when first observed.
            # The remote wall clock is not a scheduling clock on this node.
            ended = source['monotonic'] if source['clock_id'] == now['clock_id'] else now['monotonic']
            self.retry_at = ended + storage_retry_delay(record['report'])
            anchor = (source['monotonic'] if source['clock_id'] == now['clock_id']
                      else self.last_poll)
            warm_foreign=False
            # An explicitly enabled first observation may reuse a genuinely
            # recent foreign measurement, with current free-space/reserve
            # validation and its real age. The ordinary lease still expires.
            if (anchor is None and before is not None and record['report'].get('accepting_new_jobs') is True
                    and record['report'].get('admission_sample') is True
                    and not record['report'].get('used_bytes_estimate')):
                from trottertracks.rpe_worker_storage import INDEPENDENT_LOW_WATER_SECONDS, reusable_low_water_sample
                age=shared_receipt_age(path,before,max_age=INDEPENDENT_LOW_WATER_SECONDS)
                if age is not None and reusable_low_water_sample(self.policy,
                        translated_storage_report(record,now['epoch']-age),age,
                        max_age=INDEPENDENT_LOW_WATER_SECONDS,initial_scan=True) is not None:
                    anchor=now['monotonic']-age
                    warm_foreign=True
            # A delayed observation after a long I/O outage is not fresh.
            self.generation, self.receipt = generation, None
            if anchor is not None and 0 <= now['monotonic']-anchor:
                local_epoch=now['epoch']-(now['monotonic']-anchor)
                self.receipt = dict(record, sampled_epoch=local_epoch,
                                    local_observation_clock=dict(clock_id=now['clock_id'],monotonic=anchor,epoch=local_epoch),
                                    report=translated_storage_report(record,local_epoch),
                                    source_sampled_epoch=record['sampled_epoch'])
                self.receipt.pop('warm_foreign_age_verified',None)
                if warm_foreign:self.receipt['warm_foreign_age_verified']=True
        self.last_poll = now['monotonic']
        return self.receipt

    def in_progress(self, active, max_age):
        """Only a real shared scan started against this observed generation."""
        sweep = active.get('sweep_timeout_seconds', active['timeout_seconds'])
        age_limit = max_age
        if self.warm_start and 0 < sweep <= MAX_STORAGE_SWEEP_SECONDS:
            age_limit = max(age_limit, sweep)
        if (self.receipt is None or active['policy'] != self.policy
                or active['base_generation'] != self.generation
                or not 0 <= self.clock()['monotonic']-self.receipt['local_observation_clock']['monotonic'] <= age_limit):
            return None
        # A conservative lower bound on the scan's start; expiry is never
        # later than the actual scan's deadline.
        result = dict(policy=self.policy, started_epoch=self.receipt['sampled_epoch'],
                      timeout_seconds=min(active['timeout_seconds'], MAX_COMPUTE_DU_TIMEOUT))
        if self.warm_start and 0 < sweep <= MAX_STORAGE_SWEEP_SECONDS:
            result['sweep_timeout_seconds'] = sweep
        return result


def initial_scan_sample_epoch(record, scan_clock, max_age, now):
    """Bind a real first sweep to an already freshness-checked sample."""
    if not record or not max_age:
        return None
    if (record.get('sample_clock',{}).get('clock_id')!=scan_clock['clock_id']
            and record.get('warm_foreign_age_verified') is not True):
        return None
    epoch=record['sampled_epoch']
    return epoch if 0<=now-epoch<max_age else None


def configure_artifact_transport(launcher):
    """Use streaming CAS I/O without replacing a fixed provider or its receipts."""
    if launcher.suffix != '.pyz':return
    with zipfile.ZipFile(launcher) as package:
        if 'trottertracks/_pipeline_preparation_artifacts.py' not in package.namelist():return
    import trottertracks
    path = str(launcher)+'/trottertracks'
    if path not in trottertracks.__path__:trottertracks.__path__.append(path)
    from trottertracks import rpe_preparation_artifacts as pinned, _pipeline_preparation_artifacts as transport
    # The streaming cache methods form one implementation. Copying only
    # methods into an older class left its initialization and helpers missing.
    # Preserve the class identity for fixed modules that already imported it,
    # including staticmethod descriptors, while installing the coherent API.
    for name, implementation in vars(transport.ArtifactCache).items():
        if name not in ('__module__', '__dict__', '__weakref__', '__doc__'):
            setattr(pinned.ArtifactCache, name, implementation)


def load_bundled_module(launcher, module_name):
    """Select the explicitly packaged operational module, not the pinned copy."""
    import importlib.util
    import zipimport
    import trottertracks
    name = 'trottertracks.'+module_name
    loader = zipimport.zipimporter(str(launcher)+'/trottertracks')
    spec = importlib.util.spec_from_loader(name, loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    setattr(trottertracks, module_name, module)
    return module


def load_bundled_offline(launcher):
    return load_bundled_module(launcher, 'rpe_pbs_offline')


def configure_allocation_worker(profile, launcher):
    configure_artifact_transport(launcher)
    members = set()
    if launcher.suffix == '.pyz':
        with zipfile.ZipFile(launcher) as package:
            members = set(package.namelist())
        # Same-name modules in the fixed checkout must not shadow an
        # explicitly packaged operational update.
        for name in ('rpe_hchain_mapper', 'rpe_pbs_offline', 'rpe_dry_check_recovery', 'rpe_pbs_attempt_control',
                     'rpe_pbs_release_interruption'):
            if 'trottertracks/'+name+'.py' in members:
                load_bundled_module(launcher, name)
    from trottertracks import rpe_pbs_worker as pbs
    from trottertracks import rpe_q3_worker as worker

    transport = pbs
    cycle = worker
    bundled = 'trottertracks/_collection_pbs_worker.py' in members
    if bundled:
        # The deployment bundles only the operational implementation.
        # SOURCE, adapter and result validation still use the fixed checkout.
        import trottertracks
        trottertracks.__path__.append(str(launcher)+'/trottertracks')
        from trottertracks import _collection_pbs_worker as transport
        from trottertracks import _collection_q3_worker as cycle
        if 'trottertracks/_pipeline_q3_resources.py' in members:
            from trottertracks import _pipeline_q3_resources as resources
            cycle.Resources = transport.Resources = resources

    from trottertracks import rpe_pbs_attempt_control as attempt_control

    class MeasuredAllocationWorker(transport.AllocationWorker):
        def pending(self):
            if (not self.draining or not (self.directory/'PILOT.json').is_file()
                    or not self.control().get('stop')):
                return super().pending()
            # A disconnected controller may be unable to ACK before Stop. Its
            # normal harvest must still validate these files in the original run.
            for attempt in self.records:
                saved = worker.read(attempt/'WORKER_STATE.json')
                state = saved['state']
                if attempt_control.unreleased_unknown(attempt, saved):
                    return True
                if state in ('TRANSFERRED', 'UNKNOWN'):
                    continue
                if (state != 'COMPLETED_PENDING_TRANSFER' or
                        not all((attempt/name).is_file() for name in ('OUTCOME.json', 'PROCESS_RETURN.json'))):
                    return True
            return False

        def _resource_offer(self):
            report = super()._resource_offer()
            observations = {item['attempt_id']: item for item in report.get('preparation_observations', ())}
            terminal=getattr(self,'_terminal_resources',getattr(self,'terminal_resources',{}))
            for attempt, assignment in self.records.items():
                if attempt in terminal:continue
                spec = assignment['request'].get('preparation', {})
                if not spec or assignment['attempt_id'] in observations:
                    continue
                state = worker.read(attempt/'WORKER_STATE.json')['state']
                if state not in ('RUNNING', 'COMPLETED_PENDING_TRANSFER'):
                    continue
                marker = attempt/'SUPERVISOR_STARTED.json'
                path = attempt/'OWNED_RESOURCES.json'
                prior = worker.read(path) if path.is_file() else {}
                profile = worker.read(attempt/'WORKER_PROFILE.json')
                peak = prior.get('peak_rss_bytes', 0)
                if state == 'RUNNING' and marker.is_file():
                    pid = worker.read(marker).get('pid')
                    if worker.process_alive(pid, attempt):
                        sample = cycle.Resources.owned_tree_sample(pid)
                        if sample['rss_bytes'] > peak:
                            peak = sample['rss_bytes']
                            worker.atomic(path, dict(worker.stamp(), peak_rss_bytes=peak,
                                task_cpu_count=profile.get('task_cpu_count'), provider=spec['provider']))
                observe = getattr(cycle.Resources, 'owned_preparation_observation', None)
                if observe:
                    item = observe(attempt, assignment, profile, peak)
                    if item:observations[item['attempt_id']] = item
            if observations:report['preparation_observations'] = list(observations.values())
            return report

    pbs.AllocationWorker = MeasuredAllocationWorker
    if bundled:
        MeasuredAllocationWorker._service_attempt = cycle.Worker._service_attempt
        MeasuredAllocationWorker._poll_assignments = cycle.Worker._poll_assignments
        from trottertracks import _pipeline_release_deployment as deployment

        def validate_release(self, selected, assignment):
            deployment.validate_assignment_release(
                worker.read(selected['manifest']), worker.read(selected['layout']), assignment,
                self.profile, input_hash_cache=getattr(self, 'batch_input_hashes', None),
                request_validator=cycle.validate_assignment)

        MeasuredAllocationWorker._validate_release_assignment = validate_release

        if 'trottertracks/_pipeline_pbs_preparation_batch.py' in members:
            from trottertracks import _pipeline_pbs_preparation_batch as preparation_batch

            class CombinedAllocationWorker(preparation_batch.BatchPreparationAcquisition, MeasuredAllocationWorker):
                preparation_acquisition_workers = transport.READINESS_WORKERS

            pbs.AllocationWorker = CombinedAllocationWorker


def only_blocked_probes():
    from trottertracks.rpe_process_tags import blocked_probe
    try:
        children = {int(pid) for task in Path('/proc/self/task').glob('[0-9]*')
                    for pid in (task/'children').read_text().split()}
        return bool(children) and all(blocked_probe(pid) for pid in children)
    except (OSError, ValueError):
        return False


def drain_worker_children():
    """The worker owns the same detached children that the keeper would reap.

    Keep capacity observation alive in the parent until they have exited;
    never signal or relaunch a scientific child during technical shutdown.
    """
    from trottertracks.rpe_pbs_attempt_control import ShutdownProgress, owned_shutdown_children

    progress = ShutdownProgress()
    progress.mark('allocation-worker', 'draining_owned_children')
    while True:
        try:
            if os.waitpid(-1, os.WNOHANG)[0]:
                progress.mark('allocation-worker', 'reaped_owned_child')
                continue
        except InterruptedError:
            continue
        except ChildProcessError:
            return
        if only_blocked_probes():
            return  # No scientific child remains. Never signal an adopted PID.
        progress.report(lambda: owned_shutdown_children(os.getpid()))
        time.sleep(.2)


def become_worker_subreaper():
    import ctypes
    if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'Cannot track allocation worker children')


def drain_adopted_worker_children(pending_storage_groups=None, progress=None):
    # After an abrupt worker death (including SIGKILL), Linux reparents its
    # descendants to this subreaper's main thread. Do not waitpid(-1) here:
    # the independent sampling threads have their own du subprocesses.
    children = Path(f'/proc/self/task/{os.getpid()}/children')
    while True:
        pids = children.read_text().split()
        pending = pending_storage_groups() if pending_storage_groups is not None else ()
        waiting = False
        reaped = False
        for pid in map(int, pids):
            try:
                if pending and os.getpgid(pid) in pending:
                    continue
                ended, _ = os.waitpid(pid, os.WNOHANG)
                if not ended:
                    from trottertracks.rpe_process_tags import blocked_probe
                    waiting |= not blocked_probe(pid)
                reaped |= bool(ended)
            except (ChildProcessError, ProcessLookupError):
                pass
            except InterruptedError:
                waiting = True
        if not waiting and not reaped:
            return
        if progress is not None and reaped:
            progress.mark('launcher', 'reaped_adopted_child')
        if waiting:
            if progress is not None:
                from trottertracks.rpe_pbs_attempt_control import owned_shutdown_children

                progress.report(lambda: owned_shutdown_children(os.getpid()))
            time.sleep(.2)


def drain_requested(directory, *, shared_stop=False):
    try:
        if json.loads((directory/'CONTROL.json').read_bytes()).get('stop') is True:
            return True
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return shared_stop and (directory.parents[1]/'independent-search/STOP_REQUESTED.json').is_file()


def run_sampled_worker(launcher, script, args, stop_sampling, sampler_threads=(),
                       *, maintenance_stop=None, draining=None, pending_storage_groups=None, progress=None):
    # Sampling/maintenance stay in the launcher process. Exceptions in the
    # allocation worker cannot stop these threads while its owned children drain.
    from trottertracks.rpe_pbs_attempt_control import ShutdownProgress, owned_shutdown_children

    progress = progress or ShutdownProgress()
    try:
        become_worker_subreaper()
        command = [sys.executable, '-B', str(launcher), '--worker-only', str(script), *args]
        if maintenance_stop is None or draining is None:
            returncode = subprocess.run(command).returncode
        else:
            # End optional maintenance early while sampling continues
            # until every owned scientific child has finished.
            with subprocess.Popen(command) as worker:
                while True:
                    if not maintenance_stop.is_set() and draining():
                        maintenance_stop.set()
                        progress.mark('launcher', 'stop_received')
                    try:
                        returncode = worker.wait(timeout=2)
                        break
                    except subprocess.TimeoutExpired:
                        from trottertracks.rpe_pbs_paths import reap_worker_zombies
                        reap_worker_zombies(exclude={worker.pid})
                        if maintenance_stop.is_set():
                            progress.report(lambda: owned_shutdown_children(os.getpid()))
            maintenance_stop.set()
        progress.mark('launcher', 'allocation_worker_exited')
        if pending_storage_groups is None:
            drain_adopted_worker_children()
        else:
            drain_adopted_worker_children(pending_storage_groups, progress)
        return returncode
    finally:
        stop_sampling.set()
        if maintenance_stop is not None:
            maintenance_stop.set()
        progress.mark('launcher', 'stop_storage')
        while (live := [thread for thread in sampler_threads if thread.is_alive()]):
            progress.report(lambda: [dict(role=thread.name, pid=os.getpid(), tid=thread.native_id)
                                     for thread in live] + owned_shutdown_children(os.getpid()))
            live[0].join(timeout=.2)
        if pending_storage_groups is not None and (pending := pending_storage_groups()):
            try:
                print(f'PBS storage child exit unconfirmed for process groups {sorted(pending)}; '
                      'keeping their locks until exit', file=sys.stderr, flush=True)
            except OSError:
                pass
            while pending_storage_groups():
                progress.report(lambda: [dict(role='storage-command', process_group=group)
                                         for group in sorted(pending_storage_groups())])
                time.sleep(.2)
            drain_adopted_worker_children()


def main():
    args = sys.argv[1:]
    launcher = Path(sys.argv[0]).resolve()
    if args[:1] == ['--readiness-probe']:
        _, transport_root = args
        sys.path.insert(0, str(Path(transport_root)/'src'))
        configure_artifact_transport(launcher)
        if launcher.suffix == '.pyz':
            load_bundled_module(launcher, 'rpe_pbs_attempt_control')
        from trottertracks.rpe_pbs_attempt_control import serve_readiness_probe
        from trottertracks.rpe_q3_worker import host_fingerprints

        serve_readiness_probe(host_fingerprints)
        return
    if args[:1] == ['--supervise-attempt']:
        _, transport_root, attempt = args
        transport_root = Path(transport_root).resolve()
        os.environ['RPE_PBS_TRANSPORT_ROOT'] = str(transport_root)
        sys.path.insert(0, str(transport_root/'src'))
        import trottertracks
        trottertracks.__path__.append(str(launcher)+'/trottertracks')
        configure_artifact_transport(launcher)
        from trottertracks import _collection_q3_worker
        from trottertracks.rpe_host_profiles import fixed_q3_command

        original_command = _collection_q3_worker._adapter_command

        def adapter_command(profile, attempt, mode, output):
            command = original_command(profile, attempt, mode, output)
            if command[3:4] == ['--fixed-adapter']:
                return command
            attempt = Path(attempt)
            manifest = attempt/'ADAPTER_SOURCE.json'
            if manifest.is_file():
                assignment = _collection_q3_worker.read(attempt/'ASSIGNMENT.json')
                return fixed_q3_command(command, mode, _collection_q3_worker.read(manifest),
                                        transport_root=transport_root,
                                        route_kind=assignment['request']['route']['kind'])
            return command

        _collection_q3_worker._adapter_command = adapter_command
        with zipfile.ZipFile(launcher) as package:
            if 'trottertracks/_pipeline_q3_resources.py' in package.namelist():
                from trottertracks import _pipeline_q3_resources
                _collection_q3_worker.Resources = _pipeline_q3_resources
        raise SystemExit(_collection_q3_worker.supervise(Path(attempt)))
    worker_only = args[:1] == ['--worker-only']
    if worker_only:
        args.pop(0)
    check_imports = args[:1] == ['--check-imports']
    if check_imports:
        args.pop(0)
    if args and args[0] == '-B':
        sys.dont_write_bytecode = True
        args.pop(0)
    script = Path(args.pop(0)).resolve()
    if script.name != 'run_rpe_pbs_worker.py' or args[:1] != ['--profile']:
        raise ValueError('Expected the fixed PBS transport and profile')
    profile_path = Path(args[1]).resolve()
    profile = json.loads(profile_path.read_bytes())
    directory = Path(profile['pbs']['allocation_dir']).resolve()
    if profile_path != directory/'PROFILE.json':
        raise ValueError('PBS profile is outside its allocation')
    sys.path.insert(0, str(script.parents[1]/'src'))
    from trottertracks import rpe_worker_storage as storage
    from trottertracks.rpe_pbs_paths import worker_git_environment
    os.environ.update(worker_git_environment())
    from trottertracks.rpe_q3_timing import stamp
    sample = directory/'STORAGE_USAGE_GATEWAY.json'
    pbs = profile['pbs']
    compute_sampling = pbs.get('compute_storage_sampling') is True
    sample_report = storage.report
    sampler = None
    if compute_sampling and launcher.suffix == '.pyz':
        import trottertracks
        trottertracks.__path__.append(str(launcher)+'/trottertracks')
        from trottertracks import _pbs_storage_report as sampler
        sample_report = sampler.report
    implementation = sampler or storage
    independent_admission = bool(pbs.get('independent_root') and pbs.get('offline_common_controller') is True)
    observer = GatewayStorage(sample, max_age=30 if compute_sampling else 2*storage.SAMPLE_SECONDS, local_clock=compute_sampling,
                              policy_fingerprint=implementation.policy_identity if compute_sampling else None,
                              local_report=getattr(implementation,'allocation_storage_report',None),
                              admission_without_storage=independent_admission)
    storage.report = observer.admission_report
    os.environ.update(RPE_PBS_OPERATIONAL_LAUNCHER=str(launcher),
                      RPE_PBS_TRANSPORT_ROOT=str(script.parents[1]))
    configure_allocation_worker(profile, launcher)
    if check_imports:
        selected = sys.modules.get('trottertracks.rpe_pbs_offline')
        modules = {name:getattr(sys.modules.get('trottertracks.'+name),'__file__',None)
                   for name in ('rpe_pbs_offline','rpe_dry_check_recovery','rpe_pbs_attempt_control',
                                'rpe_pbs_worker','rpe_q3_worker','_collection_pbs_worker','_collection_q3_worker',
                                '_pipeline_q3_resources')}
        print(json.dumps(dict(status='PBS_WORKER_IMPORTS_PASS', profile=str(profile_path),
                              offline_module=getattr(selected, '__file__', None), modules=modules)))
        return
    stop_sampling = threading.Event()
    if compute_sampling and profile.get('storage_limit') and not worker_only:
        from trottertracks.rpe_pbs_attempt_control import ShutdownProgress

        shutdown_progress = ShutdownProgress()
        storage_child_locks = getattr(implementation, 'storage_child_locks', lambda *locks: nullcontext())
        cleanup_on_completion = False
        if reference := profile['pbs'].get('offline_plan'):
            from trottertracks.rpe_pbs_offline import independent_plan

            raw = Path(reference['path']).read_bytes()
            if hashlib.sha256(raw).hexdigest() != reference['sha256']:
                raise ValueError('PBS continuation plan digest differs')
            cleanup_on_completion = (independent_plan(json.loads(raw))
                                     and hasattr(implementation, 'reconcile_transferred_workspaces'))
        policy = dict(profile['storage_limit'], sample_path=str(sample),
                      cleanup_on_completion=cleanup_on_completion)
        if cleanup_on_completion:
            policy.setdefault('reclaim_ended_provider_sources',True)
        cleanup_interval = (getattr(implementation, 'COMPLETION_CLEANUP_SECONDS', None)
                            if cleanup_on_completion else None)
        policy['exclusion_file'] = str(implementation.storage_exclusion_file(profile['storage_limit']))

        # A shared-filesystem policy can have several physical reservations.
        # Reuse the existing report lock/cache for exactly that byte policy;
        # each allocation still gets its own fresh receipt and observation.
        initial_identity = observer.policy_fingerprint(policy)
        def policy_key(identity):
            return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
        configured_sample = Path(profile['storage_limit']['sample_path'])
        legacy_sample = configured_sample.with_name('STORAGE_COMPUTE_'+policy_key(initial_identity)+'.json')
        # One lock/receipt per stable set of accounting roots. The full policy
        # (including exclusions) must match before a receipt can be reused.
        watermarks = ('reclaim_start_bytes', 'reclaim_target_bytes')
        if any(key in policy and key not in initial_identity for key in watermarks):
            raise ValueError('Storage sampler does not support explicit cleanup thresholds')
        policy_details = ('excluded_paths', 'sealed_roots', *watermarks)
        base_identity = {k:v for k,v in initial_identity.items() if k not in policy_details}
        shared_sample = configured_sample.with_name('STORAGE_COMPUTE_CLOCKED_'+policy_key(base_identity)+'.json')
        shared_policy = dict(policy, sample_path=str(shared_sample))
        shared_active = shared_sample.with_suffix('.active.json')
        shared_lock = shared_sample.with_suffix('.sampler.lock')
        # Admission uses one allocation-local measurement. The previous
        # sampler mixed multiple full-directory rechecks into that measurement,
        # leaving no current capacity offer for minutes.
        maintenance_due = threading.Event()
        rescan_due = threading.Event()
        joint_history_due = threading.Event()
        maintenance_policy = dict(policy, sample_path=str(directory/'STORAGE_USAGE_MAINTENANCE.json'))
        turns = StorageTurns() if independent_admission and cleanup_on_completion else None
        if turns is not None:
            maintenance_policy['admission_without_storage'] = True

        stop_maintenance = threading.Event()
        startup_maintenance_until = time.monotonic()+STARTUP_MAINTENANCE_GRACE_SECONDS

        def bind_storage_stop(event):
            for module in (storage, sampler):
                bind = getattr(module, 'set_storage_stop_event', None)
                if bind is not None:
                    bind(event)

        lifecycle_schedule = {}
        live_records_schedule, live_records_state = {}, {}
        live_proofs_schedule, live_proofs_state = {}, {}

        def maintain_storage():
            shutdown_progress.mark('storage-cleanup', 'waiting')
            bind_storage_stop(stop_maintenance)
            try:
                os.nice(10)
            except OSError:
                pass
            while not stop_maintenance.is_set():
                if cleanup_interval is None and not maintenance_due.wait(5) and not cleanup_on_completion:
                    continue
                maintenance_due.clear()
                if stop_maintenance.is_set():
                    break
                if turns is not None and not turns.begin_maintenance(stop_maintenance):
                    break
                try:
                    pass_started = time.time()
                    budget = MaintenancePass(stop_maintenance, turns)
                    bind_storage_stop(budget)
                    result = None
                    try:
                        data = json.loads(sample.read_bytes())
                    except (OSError, ValueError):
                        data = {}
                    measured = {}
                    if (isinstance(data, dict) and isinstance(data.get('report'), dict)
                            and data.get('policy') == observer.policy_fingerprint(policy)):
                        if (cleanup_interval is None and turns is None) or (
                                (age := implementation.local_storage_sample_age(data)) is not None
                                and 0 <= age <= observer.max_age):
                            measured = data['report']
                    if cleanup_interval is None and cleanup_on_completion and not measured:
                        stop_maintenance.wait(10)
                        continue
                    if cleanup_on_completion and time.monotonic() < startup_maintenance_until:
                        # Only fresh healthy measurements defer optional
                        # startup maintenance. Unknown capacity can be cleaned.
                        delay = startup_maintenance_delay(measured if cleanup_interval is not None else observer.report(policy),
                            remaining=startup_maintenance_until-time.monotonic(),
                            limit=policy['limit_bytes'],
                            reserve_boundary=implementation.independent_reserve_boundary)
                        if delay:
                            stop_maintenance.wait(delay)
                            continue
                    if (joint_history_due.is_set() and measured.get('historical_mutations')
                            and startup_maintenance_delay(measured, remaining=storage.SAMPLE_SECONDS,
                                limit=policy['limit_bytes'], reserve_boundary=implementation.independent_reserve_boundary)):
                        stop_maintenance.wait(storage.SAMPLE_SECONDS)
                        continue
                    spools = [profile['work_dir']]
                    if cleanup_on_completion:
                        parts = sorted(p.parent for p in (directory.parents[1]/'independent-search/parts').glob('*/worker'))
                        spools.extend(part/'worker' for part in parts)
                    if cleanup_on_completion or measured:
                        shutdown_progress.mark('storage-cleanup', 'reclaiming')
                        result = implementation.reclaim_from_measurement(maintenance_policy, measured,
                            spools=spools, cache_directories=storage.prefix_caches(profile),
                            pbs_runs=str(directory.parents[2]), du_timeout=COMPUTE_DU_TIMEOUT,
                            **({'periodic':True} if cleanup_interval is not None else {}),
                            **({'active_namespace':str(directory.parents[1]),
                                'progress':lambda row: storage.atomic_json(Path(maintenance_policy['sample_path']),
                                                                           dict(epoch=time.time(),**row))}
                               if cleanup_on_completion else {}))
                    shutdown_progress.mark('storage-cleanup', 'reclaim_returned')
                    if stop_maintenance.is_set():
                        break
                    if (cleanup_on_completion and result is not None and result.get('status') == 'CHECKED'
                            and result.get('active_reconcile_checked',True)):
                        from trottertracks import pf_distributed_preparation

                        reconcile = getattr(pf_distributed_preparation, 'reconcile_published_pf_workspaces', None)
                        if reconcile:
                            reconcile(parts, maintenance_policy, budget.is_set)
                    if result is not None:
                        storage.atomic_json(Path(maintenance_policy['sample_path']), dict(epoch=time.time(), **result))
                        if result.get('ended_cleanup_needs_joint_sample'):
                            joint_history_due.set()
                            continue
                        if result.get('ended_namespace_checked') in (measured.get('historical_mutations') or {}):
                            rescan_due.set()
                        if (cleanup_on_completion and low_water_reclaim_progress(result)
                                and (measured.get('accepting_new_jobs') is not True
                                     or measured.get('used_bytes',0) is not None and
                                     measured.get('used_bytes',0) >= implementation.independent_reserve_boundary(
                                         policy['limit_bytes'],measured))):
                            rescan_due.set()
                    if turns is not None and turns.requested.is_set():
                        continue  # Release the turn in finally, resume after the scan.
                    if cleanup_on_completion and not stop_maintenance.is_set():
                        # Ended-RUN compaction runs here, off the optimizer's lanes,
                        # with its own pass budget.
                        lifecycle_budget = MaintenancePass(stop_maintenance, turns)
                        bind_storage_stop(lifecycle_budget)
                        shutdown_progress.mark('storage-cleanup', 'run-lifecycle')
                        lifecycle = run_lifecycle_maintenance(maintenance_policy, directory.parents[2],
                                                              directory.parents[1], lifecycle_budget.is_set,
                                                              lifecycle_schedule, scripts=script.parent)
                        if lifecycle is not None:
                            storage.atomic_json(Path(maintenance_policy['sample_path']).with_name(
                                'STORAGE_RUN_LIFECYCLE.json'), dict(epoch=time.time(), **lifecycle))
                    if cleanup_on_completion and not stop_maintenance.is_set():
                        # Settled attempts of this RUN, also off the optimizer's lanes.
                        live_budget = MaintenancePass(stop_maintenance, turns)
                        bind_storage_stop(live_budget)
                        shutdown_progress.mark('storage-cleanup', 'live-records')
                        live = run_live_record_maintenance(maintenance_policy, directory.parents[1],
                                                           live_budget.is_set, live_records_schedule,
                                                           live_records_state)
                        if live is not None:
                            storage.atomic_json(Path(maintenance_policy['sample_path']).with_name(
                                'STORAGE_LIVE_RECORDS.json'), dict(epoch=time.time(), **live))
                    if cleanup_on_completion and not stop_maintenance.is_set():
                        # Settled Q3 proofs of this RUN as HEXZ (opt-in), off the optimizer's lanes.
                        proof_budget = MaintenancePass(stop_maintenance, turns)
                        bind_storage_stop(proof_budget)
                        shutdown_progress.mark('storage-cleanup', 'live-proofs')
                        proofs = run_live_proof_maintenance(maintenance_policy, directory.parents[1],
                                                            proof_budget.is_set, live_proofs_schedule,
                                                            live_proofs_state, scripts=script.parent)
                        if proofs is not None:
                            storage.atomic_json(Path(maintenance_policy['sample_path']).with_name(
                                'STORAGE_LIVE_PROOFS.json'), dict(epoch=time.time(), **proofs))
                except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
                    if stop_maintenance.is_set():
                        break
                    try:
                        path = Path(maintenance_policy['sample_path'])
                        try:
                            partial = json.loads(path.read_bytes())
                            if partial.get('epoch',0) < pass_started:
                                partial = {}
                        except (OSError,ValueError,TypeError):
                            partial = {}
                        storage.atomic_json(path,dict(partial,epoch=time.time(),
                                            status='CLEANUP_DEFERRED',reason=str(error)))
                    except OSError:
                        pass  # a temporary filesystem error must not end maintenance
                finally:
                    if turns is not None:
                        yielded_to_scan = turns.requested.is_set()
                        turns.end_maintenance()
                if turns is not None and yielded_to_scan:
                    continue
                # The common central storage service also reclaims verified
                # copies; avoid repeated expensive reconciliation at poll rate.
                bind_storage_stop(stop_maintenance)
                stop_maintenance.wait(cleanup_interval or 300)

        initial_observation=SharedStorageObservation(initial_identity,stamp,warm_start=cleanup_on_completion)

        def sample_storage():
            shutdown_progress.mark('storage-sample', 'waiting')
            bind_storage_stop(stop_sampling)
            try:
                os.nice(5)
            except OSError:
                pass
            timeout = (PARALLEL_SCAN_INITIAL_TIMEOUT
                       if policy.get('filesystem_only') is not True
                       and (sampler or storage).parallel_storage_scan(policy)
                       else COMPUTE_DU_TIMEOUT)
            # Scan duration is useful across clock domains; the old receipt
            # is not trusted merely because it exists.
            for previous_path in (legacy_sample, shared_sample):
                try:
                    previous = json.loads(previous_path.read_bytes())
                    if previous['policy'] == observer.policy_fingerprint(policy):
                        measured = previous['report']
                        timeout = max(timeout, scan_timeout(measured.get('measurement_seconds'),
                                                           failed=bool(storage_retry_delay(measured))))
                except (OSError, KeyError, ValueError, TypeError):
                    pass
            marker = observer.in_progress
            observation = initial_observation
            published = None
            active_generation = None
            local_retry_at = 0
            next_ended_renewal = 0
            first_scan = True
            low_water_seconds = getattr(implementation, 'INDEPENDENT_LOW_WATER_SECONDS', 0) if cleanup_on_completion else 0
            last_good = saved_storage_capacity(sample, initial_identity, stamp()) if low_water_seconds else None
            renew_ended = getattr(implementation, 'renew_ended_storage_subtotals', None) if low_water_seconds else None
            renewal_stop = SimpleNamespace(is_set=lambda: stop_sampling.is_set()
                                          or rescan_due.is_set() or joint_history_due.is_set())

            def local_receipt(record):
                nonlocal last_good
                record = dict(record)
                if low_water_seconds:
                    record['independent_low_water_seconds'] = low_water_seconds
                    report = record['report']
                    if (report.get('accepting_new_jobs') is True and report.get('reason') is None
                            and report.get('admission_sample') is True):
                        last_good = {key:record[key] for key in
                                     ('policy','sampled_epoch','report','sample_clock','local_observation_clock') if key in record}
                    elif report.get('reason') == 'STORAGE_USAGE_UNAVAILABLE':
                        if last_good and last_good['policy'] == record['policy']:
                            record['last_good'] = last_good
                    elif report.get('accepting_new_jobs') is not True:
                        last_good = None  # A measured quota/physical-space hold supersedes the old estimate.
                return record

            def publish():
                nonlocal published, timeout, local_retry_at, next_ended_renewal
                record = observation.observe(shared_sample)
                if record is not None and observation.generation != published:
                    storage.atomic_json(sample, local_receipt(record))
                    published = observation.generation
                    measured = record['report']
                    next_ended_renewal = min(next_ended_renewal, time.monotonic()+observer.max_age)
                    # Learn another node's actual sweep duration as well.
                    suggested = scan_timeout(measured.get('measurement_seconds'),
                                             failed=bool(storage_retry_delay(measured)))
                    if measured.get('reason') == 'STORAGE_USAGE_UNAVAILABLE':
                        timeout = max(timeout, suggested)
                    else:
                        timeout = suggested
                        if type(measured.get('used_bytes')) is int:
                            local_retry_at = 0
                            if (joint_history_due.is_set() and not measured.get('used_bytes_estimate')
                                    and not measured.get('used_bytes_upper_bound')):
                                joint_history_due.clear()
                                maintenance_due.set()
                    if measured.get('reclaim_pending'):
                        maintenance_due.set()
                return record

            def unavailable(failure=None):
                clock=stamp()
                storage.atomic_json(sample, local_receipt(dict(policy=observer.policy_fingerprint(policy),
                    sampled_epoch=clock['epoch'],sample_clock=clock,report=unavailable_storage_report(policy, failure))))

            while not stop_sampling.is_set():
                try:
                    identity = observer.policy_fingerprint(policy)
                    if identity != observation.policy:
                        observation = SharedStorageObservation(identity, stamp)
                        published, active_generation = None, None
                        local_retry_at = 0
                        next_ended_renewal = 0
                        last_good = None
                        joint_history_due.clear()
                        marker.unlink(missing_ok=True)
                    shared_sample.parent.mkdir(parents=True, exist_ok=True)
                    publish()
                    with shared_lock.open('a+b') as lock:
                        try:
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            # A different allocation measures the same policy.
                            # Follow its receipt and real scan, without du or
                            # comparing the two nodes' wall-clock timestamps.
                            try:
                                publish()
                                active = json.loads(shared_active.read_bytes())
                                generation = active['scan_clock']
                                if generation != active_generation:
                                    marker.unlink(missing_ok=True)
                                    local = observation.in_progress(active, observer.max_age)
                                    if local is not None:
                                        storage.atomic_json(marker, local)
                                    active_generation = generation
                            except (OSError, ValueError, KeyError, TypeError):
                                marker.unlink(missing_ok=True)
                                active_generation = None
                        else:
                            # Another allocation may have completed since the
                            # pre-lock read. Never initiate a redundant fresh scan.
                            record = publish()
                            marker.unlink(missing_ok=True)
                            active_generation = None
                            due = next_storage_scan_age(record,max_age=observer.max_age,
                                sample_seconds=storage.SAMPLE_SECONDS,low_water_seconds=low_water_seconds)
                            if rescan_due.is_set() or joint_history_due.is_set():
                                due = min(due,storage.SAMPLE_SECONDS)
                            if record and due > observer.max_age and record['report'].get('accepting_new_jobs') is True:
                                age = time.time()-record['sampled_epoch']
                                if age > observer.max_age and implementation.reusable_low_water_sample(
                                        policy,record['report'],age,max_age=low_water_seconds) is None:
                                    due = storage.SAMPLE_SECONDS
                            retry_at = max(local_retry_at, observation.retry_at)
                            now = time.monotonic()
                            if (now >= retry_at
                                    and (record is None or not 0 <= time.time()-record['sampled_epoch'] < due
                                         or storage_retry_delay(record['report']))):
                                rescan_due.clear()
                                # Keep the existing adaptive admission lease
                                # bound separate from the actual scan deadline.
                                sweep_timeout = full_storage_sweep_timeout(timeout, policy, (record or {}).get('report'))
                                active = dict(policy=observer.policy_fingerprint(policy),
                                              base_generation=observation.generation,
                                              scan_clock=stamp(), timeout_seconds=timeout,
                                              sweep_timeout_seconds=sweep_timeout)
                                storage.atomic_json(shared_active, active)
                                local_active = dict(policy=active['policy'],started_epoch=time.time(),
                                                    timeout_seconds=min(timeout, MAX_COMPUTE_DU_TIMEOUT),
                                                    sweep_timeout_seconds=sweep_timeout)
                                if first_scan:
                                    epoch=initial_scan_sample_epoch(record,active['scan_clock'],low_water_seconds,time.time())
                                    if epoch is not None:local_active['initial_sampled_epoch']=epoch
                                first_scan = False
                                storage.atomic_json(marker, local_active)
                                try:
                                    started = time.monotonic()
                                    options = {'joint_history': True} if joint_history_due.is_set() else {}
                                    shutdown_progress.mark('storage-sample', 'measuring')
                                    handoff = turns.measure(stop_sampling, sweep_timeout) if turns else nullcontext(sweep_timeout)
                                    resume_cleanup = turns is not None and turns.maintenance_pending.is_set()
                                    with handoff as scan_seconds:
                                        with storage_child_locks(lock):
                                            result = sample_report(shared_policy, refresh=True, proactive=True,
                                                                   measurement_only=True, du_timeout=scan_seconds, **options)
                                        shutdown_progress.mark('storage-sample', 'measurement_returned')
                                        if stop_sampling.is_set():
                                            break
                                        # The resuming cleanup must see the new receipt.
                                        prior = published
                                        publish()
                                        if published == prior:
                                            unavailable(result)
                                        resume_cleanup |= turns is not None and turns.maintenance_pending.is_set()
                                    if result.get('reason') == 'STORAGE_USAGE_UNAVAILABLE':
                                        local_retry_at = time.monotonic()+storage_retry_delay(result)
                                        if (time.monotonic()-started >= sweep_timeout
                                                or result.get('measurement_error') in ('TimeoutExpired', 'StorageChildExitPending')):
                                            print('PBS storage measurement unavailable after %ds' % sweep_timeout, file=sys.stderr, flush=True)
                                            timeout = min(MAX_STORAGE_SWEEP_SECONDS, 2*sweep_timeout)
                                    else:
                                        local_retry_at = 0
                                        timeout = scan_timeout(result.get('measurement_seconds'))
                                    if (published != prior and resume_cleanup and cleanup_interval
                                            and result.get('accepting_new_jobs') is True
                                            and type(result.get('used_bytes')) is int and result['used_bytes'] <
                                            implementation.independent_reserve_boundary(policy['limit_bytes'], result)):
                                        # On an independent RUN, give interrupted cleanup a normal work
                                        # interval. No capacity receipt or admission lease is extended.
                                        local_retry_at = time.monotonic() + cleanup_interval
                                    if result.get('reclaim_pending'):
                                        maintenance_due.set()
                                finally:
                                    shared_active.unlink(missing_ok=True)
                                    marker.unlink(missing_ok=True)
                            elif (renew_ended is not None and record is not None
                                    and now >= max(retry_at, next_ended_renewal)):
                                # Renew the ended-run cache between capacity scans. Keep
                                # the shared sampler lock and reserve time for admission;
                                # an optional renewal never invalidates the last receipt.
                                report = record['report']
                                remaining = implementation.ended_storage_renewal_budget(
                                    record, due, low_water_seconds=low_water_seconds, max_age=observer.max_age)
                                bind_storage_stop(renewal_stop)
                                try:
                                    with storage_child_locks(lock):
                                        delay = renew_ended(shared_policy, shared_sample,
                                            timeout=min(full_storage_sweep_timeout(timeout, policy, report), remaining))
                                finally:
                                    bind_storage_stop(stop_sampling)
                                next_ended_renewal = time.monotonic()+(delay if delay is not None else observer.max_age)
                except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
                    if stop_sampling.is_set():
                        break
                    local_retry_at = max(local_retry_at, time.monotonic()+60)
                    if isinstance(error, subprocess.TimeoutExpired):
                        timeout = min(MAX_STORAGE_SWEEP_SECONDS, 2*full_storage_sweep_timeout(timeout, policy))
                    try:
                        unavailable(error)
                        marker.unlink(missing_ok=True)
                    except OSError:
                        pass  # old sample ages out; next scan retries
                stop_sampling.wait(storage.SAMPLE_SECONDS)
            try:
                marker.unlink(missing_ok=True)
            except OSError:
                pass

        # Start measurement and cleanup outside the worker's startup thread.
        threads = [threading.Thread(target=maintain_storage, name='pbs-storage-maintenance', daemon=True),
                   threading.Thread(target=sample_storage, name='pbs-storage-sample', daemon=True)]
        for thread in threads:
            thread.start()
        raise SystemExit(run_sampled_worker(launcher, script, args, stop_sampling, threads,
            maintenance_stop=stop_maintenance, draining=(lambda: drain_requested(directory,
                shared_stop=profile['pbs'].get('file_assignment_shared_stop') is True))
                if cleanup_on_completion else None,
            pending_storage_groups=getattr(implementation, 'pending_storage_child_groups', None),
            progress=shutdown_progress))
    if worker_only:
        # PBS's Linux keeper already uses this same subreaper mechanism. Put
        # it inside the worker subprocess so that the sampling parent remains
        # live throughout a normal or exceptional worker drain.
        become_worker_subreaper()
    sys.argv = [str(script), *args]
    try:
        runpy.run_path(str(script), run_name='__main__')
    finally:
        if worker_only:
            drain_worker_children()
        stop_sampling.set()


if __name__ == '__main__':
    main()
