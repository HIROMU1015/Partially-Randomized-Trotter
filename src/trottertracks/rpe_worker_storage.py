"""Host-wide intake limits and reclamation of acknowledged worker copies."""
from contextlib import ExitStack, closing, contextmanager, suppress
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
import ctypes
import errno
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import selectors
import shutil
import signal
import sqlite3
import stat
import subprocess
import tempfile
import threading
import time
import uuid

from .rpe_pbs_ledger import ledger_path

from .rpe_q3_coordinator import atomic_json, _sync_directory
from .rpe_q3_timing import stamp
from .rpe_preparation_artifacts import file_digest, worker_cache
from .rpe_dp_prefix_reuse import PrefixStore
from .rpe_pbs_paths import is_molecule_directory, run_molecule


SAMPLE_SECONDS = 5
COMPLETION_CLEANUP_SECONDS = 300
STALE_LOW_WATER_SECONDS = 30
INDEPENDENT_LOW_WATER_SECONDS = 600
INDEPENDENT_SWEEP_MAX_SECONDS = 1800
PREPARATION_COPIES = ('inputs', 'workspace', 'workspaces')
PF_SIGNAL_CACHE = 'pf-runtime-cache'
GIT_TEMP_PACK_MIN_AGE = 300
RECLAIM_WATERMARK_FIELDS = ('reclaim_start_bytes', 'reclaim_target_bytes')


def reclaim_watermarks(limit, *, proactive, policy=None):
    """Use explicit cleanup thresholds, or the existing limit percentages."""
    if policy is not None and any(key in policy for key in RECLAIM_WATERMARK_FIELDS):
        start, target = (policy.get(key) for key in RECLAIM_WATERMARK_FIELDS)
        if (policy.get('filesystem_only') is True or type(limit) is not int
                or type(start) is not int or type(target) is not int or not 0 <= target < start < limit):
            raise ValueError('Cleanup requires integer byte thresholds with 0 <= target < start < limit')
        return start, target
    high, low = (80, 70) if proactive else (95, 90)
    return limit * high // 100, limit * low // 100


@lru_cache(maxsize=32)
def _independent_free_sample(roots, tick):
    # A cheap physical-free observation, at most once per existing 5-second
    # sample interval in this process. It never performs directory walks.
    del tick
    paths = [Path(root) for root in roots]
    if not paths or not all(root.exists() for root in paths):
        return None
    return min(shutil.disk_usage(root).free for root in paths)


def independent_reserve_boundary(limit, observation):
    """Leave at least 10 GiB (or 20% of a tiny quota) and recent growth reserve."""
    growth = observation.get('recent_growth_bytes', 0)
    if type(growth) is not int or growth < 0:
        growth = 0
    return limit-max(min(10*1024**3,limit//5),2*growth)


def recent_storage_growth(previous, identity, used):
    if previous.get('policy') != identity:
        return 0
    old = (previous.get('report') or {}).get('used_bytes')
    epoch = previous.get('sampled_epoch')
    if type(old) is not int or type(epoch) not in (int, float) or not 0 <= epoch < float('inf'):
        return 0
    elapsed = max(1, time.time()-epoch)
    return int(max(0, used-old) * min(4, INDEPENDENT_LOW_WATER_SECONDS/elapsed))


def historical_sample_fresh(observation, age, sampled_epoch=None, *, check_writers=False):
    historical=observation.get('historical_subtotal_epoch')
    if historical is None:return True
    if not _historical_mutations_current(observation, check_writers=check_writers):return False
    if type(historical) not in (int,float):return False
    if sampled_epoch is None:  # legacy local callers
        return 0<=time.time()-historical<HISTORICAL_STORAGE_RECHECK
    if type(sampled_epoch) not in (int,float):return False
    prior_age=sampled_epoch-historical
    return 0<=prior_age and 0<=age and prior_age+age<HISTORICAL_STORAGE_RECHECK


def local_storage_sample_age(record, *, clock=None):
    """Receipt age in its local boot; foreign monotonic clocks never compare."""
    epoch=record.get('sampled_epoch')
    if type(epoch) not in (int,float) or not 0<=epoch<float('inf'):return None
    source=record.get('local_observation_clock')
    if source is None:source=record.get('sample_clock')
    if source is None:
        # Old allocation-local receipts have only the wall timestamp.
        return time.time()-epoch
    now=stamp() if clock is None else clock
    if (not isinstance(source,dict) or source.get('clock_id')!=now['clock_id']
            or source.get('epoch')!=epoch or type(source.get('monotonic')) not in (int,float)
            or not 0<=source['monotonic']<float('inf')):
        return None
    age=now['monotonic']-source['monotonic']
    return age if 0<=age<float('inf') else None


def reusable_low_water_sample(policy, observation, age, *, max_age=STALE_LOW_WATER_SECONDS, initial_scan=False,
                              sampled_epoch=None, recovering_measurement=False):
    """Estimate delayed low-water usage from the measured bytes and real free space.

    A long independent lease is only allowed strictly below the cleanup
    target, with reserve to the hard quota. A real initial replacement scan
    can bridge a same-node sample above the soft target, with 20% hard
    quota headroom. Shared-filesystem free-space
    changes are an operational estimate, not a certified per-tree bound.
    """
    if not 0 <= age < max_age or observation.get('reason') is not None:
        return None
    if not historical_sample_fresh(observation,age,sampled_epoch):
        return None
    used=observation.get('used_bytes');old_free=observation.get('filesystem_free_bytes')
    filesystem_only = policy.get('filesystem_only') is True and observation.get('filesystem_only') is True
    if type(old_free) is not int or (not filesystem_only and type(used) is not int):return None
    long = max_age > STALE_LOW_WATER_SECONDS
    try:
        roots=[Path(root) for root in (policy['roots'].values() if isinstance(policy['roots'],dict) else policy['roots'])]
        if long:
            free=_independent_free_sample(tuple(map(str,roots)),int(time.monotonic()//SAMPLE_SECONDS))
            if free is None:return None
        else:
            if not roots or not all(root.exists() for root in roots):return None
            free=min(shutil.disk_usage(root).free for root in roots)
    except (OSError,ValueError):return None
    start,target=reclaim_watermarks(policy['limit_bytes'],proactive=True,policy=policy)
    minimum=observation.get('filesystem_min_free_bytes',policy['limit_bytes']//10)
    growth = max(0, old_free-free)
    if recovering_measurement:
        recent_growth = observation.get('recent_growth_bytes')
        if type(recent_growth) is int and recent_growth > 0:
            growth = max(growth, math.ceil(recent_growth * age / INDEPENDENT_LOW_WATER_SECONDS))
    estimate = None if filesystem_only else used + growth
    boundary=(policy['limit_bytes']*80//100 if initial_scan else
              min(start,policy['limit_bytes']*80//100) if long else start)
    reserve_lease = long and observation.get('independent_reserve_lease') is True
    if reserve_lease or recovering_measurement:
        boundary = independent_reserve_boundary(policy['limit_bytes'], observation)
    if (free<minimum or not filesystem_only and
            (estimate>=boundary or long and not initial_scan and not reserve_lease and not recovering_measurement
             and (used>target or observation.get('reclaim_pending')))):
        return None
    report=dict(observation,filesystem_free_bytes=free,measurement_in_progress=True,
                measurement_age_seconds=age)
    if long and not filesystem_only:
        report.update(used_bytes=estimate, last_measured_used_bytes=used, used_bytes_estimate=True)
    return report


def duplicate_reclaim_target(usage):
    """Free only enough verified copies to restore the existing storage headroom."""
    if usage['reason'] not in (None, 'STORAGE_LIMIT_REACHED', 'FILESYSTEM_SPACE_LOW'):
        return 0
    limit, used = usage['limit_bytes'], usage['used_bytes']
    if used is None:
        return 0
    policy = usage if usage.get('reclaim_watermarks_explicit') is True else None
    high, low = reclaim_watermarks(limit, proactive=True, policy=policy)
    underway = usage.get('reclaim_start_bytes') == high and usage.get('reclaim_pending') is True
    quota = used - low if used >= high or underway else 0
    free, minimum = usage.get('filesystem_free_bytes'), usage.get('filesystem_min_free_bytes', 0)
    pressure = 2 * minimum - free if free is not None and free < minimum else 0
    return max(0, quota, pressure)


def duplicate_inventory(profile):
    policy = profile.get('storage_limit') or {}
    cache_path = profile.get('artifact_cache_directory')
    if not cache_path or cache_path not in policy.get('roots', []):
        return {}
    cache = Path(cache_path)
    return {path.name: path.stat().st_size for path in cache.glob('*/*')
            if path.parent.name == path.name[:2] and re.fullmatch('[a-f0-9]{64}', path.name)
            and path.resolve() == path and path.is_file() and path.stat().st_nlink == 1}


def _referenced_hashes(value):
    if isinstance(value, str) and re.fullmatch('[a-f0-9]{64}', value):
        yield value
    elif isinstance(value, (dict, list)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from _referenced_hashes(item)


def filesystem_clock(directory):
    """One timestamp witness on the target filesystem; not the node clock."""
    try:
        with tempfile.NamedTemporaryFile(dir=Path(directory),prefix='.storage-clock-') as witness:
            witness.write(b'1');witness.flush();os.fsync(witness.fileno())
            clock=os.fstat(witness.fileno())
            return clock.st_dev,max(clock.st_mtime_ns,clock.st_ctime_ns)
    except (OSError,ValueError):
        return None


def shared_filesystem_age(path, before, *, max_age):
    """Compare a fixed receipt with a timestamp from the same filesystem.

    The reader's wall-clock can differ from both the writer and the file
    server. The tiny temporary witness never renews the receipt.
    """
    try:
        clock=filesystem_clock(Path(path).parent)
        after=Path(path).stat()
        identity=lambda info:(info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns)
        if clock is None or identity(before)!=identity(after) or clock[0]!=before.st_dev:
            return None
        age=(clock[1]-min(before.st_mtime_ns,before.st_ctime_ns))/1e9
        return age if 0<=age<max_age else None
    except (OSError,ValueError):
        return None


def fixed_sample_age(path,before,record,*,max_age,clock_field='sample_clock',epoch_field='sampled_epoch'):
    if type(record.get(epoch_field)) not in (int,float) or not 0<=record[epoch_field]<float('inf'):
        return None
    source=record.get(clock_field)
    if clock_field=='clock' and source is None:
        return None  # old historical cache needs one clock-bound remeasurement
    if clock_field=='sample_clock' and record.get('local_observation_clock') is not None:
        source=record['local_observation_clock']
        # A rebased receipt's file publication time may be much later than
        # the source measurement. Only its own observer boot can use it.
        if not isinstance(source,dict) or source.get('clock_id')!=stamp()['clock_id']:
            return None
    now=stamp()
    if source is not None:
        if (not isinstance(source,dict) or source.get('epoch')!=record.get(epoch_field)
                or not isinstance(source.get('clock_id'),str)
                or type(source.get('monotonic')) not in (int,float)):
            return None
        if source['clock_id']==now['clock_id']:
            age=now['monotonic']-source['monotonic']
            return age if 0<=age<max_age else None
    return shared_filesystem_age(path,before,max_age=max_age)


def compute_storage_observation(policy, samples, *, max_age=330):
    """Read authoritative compute-node measurements without a login-node du.

    Use same-boot monotonic time or a timestamp witness on the same shared
    filesystem. Reports are maintenance observations, not admission offers.
    """
    if not policy:
        return None
    observations = []
    for value in samples:
        path = Path(value)
        try:
            if path.is_symlink():
                continue
            before=path.stat()
            data = json.loads(path.read_bytes())
            if (path.parent/'OFFLINE_ACTIVE').exists() and not data['report'].get('admission_sample'):
                continue
            age=fixed_sample_age(path,before,data,max_age=max_age)
            measured = data['report']
            if (data['policy'] != policy_identity(policy) or age is None
                    or measured['limit_bytes'] != policy['limit_bytes']
                    or type(measured['used_bytes']) is not int or measured['used_bytes'] < 0):
                continue
            observations.append(dict(report=measured, age_seconds=age, path=str(path)))
        except (OSError, KeyError, TypeError, ValueError):
            continue
    return min(observations, key=lambda value: value['age_seconds'], default=None)


def _compute_quota_hold(policy, samples):
    """Only an actual hard limit observation fences a legacy live spool."""
    if not samples:
        return False
    for path in samples:
        observation = compute_storage_observation(policy, [path])
        if observation is None:
            return False
        measured = observation['report']
        if (measured['accepting_new_jobs'] is not False or
                measured['reason'] != 'STORAGE_LIMIT_REACHED' or
                measured['used_bytes'] < policy['limit_bytes']):
            return False
    return True


def reclaim_verified_duplicates(profile, proof, *, spools=None, compute_samples=(), diagnostic=None):
    """Reclaim transport cache copies verified from the central CAS."""
    policy = profile['storage_limit']
    diagnostic = diagnostic if diagnostic is not None else {}
    sample = Path(policy['sample_path'])
    spools = sorted(set(map(Path, spools or [profile['work_dir']])))
    cache = Path(profile.get('artifact_cache_directory') or '.')
    if str(cache) not in policy['roots'] or not spools:
        diagnostic['reason'] = 'CACHE_OR_SPOOL_OUTSIDE_POLICY'
        return {}
    with ExitStack() as locks:
        fenced_live_spool = False
        for spool in spools:
            if spool.resolve() != spool or not spool.is_dir() or spool.stat().st_uid != os.getuid():
                diagnostic.update(reason='SPOOL_UNAVAILABLE', spool=str(spool))
                return {}
            worker_lock = locks.enter_context((spool/'WORKER.lock').open('a+b'))
            try:
                fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                # The active allocation daemon retains WORKER.lock even when
                # its real quota prevents intake. Its already-owned inputs
                # remain pinned; a verified unowned CAS copy is refetchable.
                if spool != Path(profile['work_dir']) or not _compute_quota_hold(policy, compute_samples):
                    diagnostic.update(reason='WORKER_LOCKED_NO_CONFIRMED_QUOTA_HOLD', spool=str(spool))
                    return {}
                fenced_live_spool = True
        storage_lock = locks.enter_context(sample.with_suffix('.lock').open('r+b'))
        fcntl.flock(storage_lock, fcntl.LOCK_EX)
        observation = compute_storage_observation(policy, compute_samples)
        if observation is None:
            observation = json.loads(sample.read_bytes())
            if observation['policy'] != policy_identity(policy):
                return {}
        report = observation['report']
        target = duplicate_reclaim_target(report)
        if target <= 0:
            return {}
        retained = set()
        for marker in (marker for spool in spools for marker in spool.glob('*/*/WORKER_STATE.json')):
            status = json.loads(marker.read_bytes())['state']
            if status == 'TRANSFERRED':
                continue
            if status == 'COMPLETED_PENDING_TRANSFER':
                # An ended task without its final ACK retains all referenced
                # inputs and outputs. It need not pin unrelated cache copies.
                if not all(marker.with_name(name).is_file() for name in
                           ('ASSIGNMENT.json', 'OUTCOME.json', 'PROCESS_RETURN.json')):
                    return {}
            elif status == 'ASSIGNED':
                if not marker.with_name('ASSIGNMENT.json').is_file():
                    return {}
            elif status in ('STARTING', 'RUNNING'):
                # A stale historical RUNNING marker does not pin the entire
                # host. Hold its individual execution lock for this cleanup,
                # retain its referenced blobs, and leave its state untouched.
                process = marker.with_name('WORKER_PROCESS.lock')
                if (not marker.with_name('ASSIGNMENT.json').is_file()
                        or process.is_symlink() or not process.is_file()):
                    diagnostic.update(reason='ATTEMPT_LOCK_UNAVAILABLE', attempt=str(marker.parent))
                    return {}
                attempt_lock = locks.enter_context(process.open('rb'))
                try:
                    fcntl.flock(attempt_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    diagnostic.update(reason='WORKER_HAS_ACTIVE_ATTEMPT', attempt=str(marker.parent), state=status)
                    return {}
            elif status != 'UNKNOWN':
                diagnostic.update(reason='WORKER_HAS_ACTIVE_ATTEMPT', attempt=str(marker.parent), state=status)
                return {}
            for name in ('ASSIGNMENT.json', 'ARTIFACT_MANIFEST.json', 'OUTCOME.json'):
                path = marker.with_name(name)
                if path.is_file():
                    retained.update(_referenced_hashes(json.loads(path.read_bytes())))
        # Older metadata caches record only imported hashes. Keep their ref
        # selector receipts before removing the last local raw bundle copy.
        imported = {}
        metadata_root = Path(profile.get('preparation_metadata_cache_directory') or
                             Path(profile['work_dir']).parent/'preparation-metadata-cache')
        try:
            from .rpe_preparation_worker import remember_imported_bundle
        except ImportError:  # A maintenance process on an older fixed worker.
            remember_imported_bundle = None
        if remember_imported_bundle is not None:
            for marker in metadata_root.glob('*/IMPORTED.json'):
                try:
                    repo = marker.parent/'objects.git'
                    for sha in json.loads(marker.read_bytes()):
                        if sha in proof and repo.is_dir():
                            imported.setdefault(sha, []).append(repo)
                except (OSError, ValueError, TypeError):
                    continue
        inventory = duplicate_inventory(profile)
        removed = {}
        for sha, size in proof.items():
            if fenced_live_spool and not _compute_quota_hold(policy, compute_samples):
                diagnostic['reason'] = 'QUOTA_HOLD_CLEARED'
                break
            if sha in retained or inventory.get(sha) != size:
                continue
            path = cache/sha[:2]/sha
            with path.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != sha:
                    continue
            try:
                if any(not remember_imported_bundle(repo, path, sha) for repo in imported.get(sha, ())):
                    continue
            except (OSError, ValueError, subprocess.SubprocessError):
                continue
            removed[sha] = path.stat().st_blocks * 512
            path.unlink()
            if sum(removed.values()) >= target:
                break
        diagnostic['removed'] = len(removed)
        diagnostic.setdefault('reason', 'REMOVED' if removed else 'NO_UNPINNED_MATCHING_COPY')
        return removed


def prefix_caches(profile):
    profiles = [profile, *(rule['profile'] for rule in profile.get('route_profiles', []))]
    return tuple(dict.fromkeys([*profile.get('host_prefix_cache_directories',()),
                                *(p['prefix_cache_directory'] for p in profiles if p.get('prefix_cache_directory'))]))


def monitored_prefix_caches(policy, paths):
    roots=[Path(root).resolve() for root in policy['roots']]
    excluded=[Path(root) for root in policy_identity(policy).get('excluded_paths',())]
    result={Path(path).resolve() for path in paths}
    return tuple(sorted(str(path) for path in result if any(path.is_relative_to(root) for root in roots)
                        and not any(path.is_relative_to(root) for root in excluded)))


def implicit_prefix_budget(policy, paths, target):
    caches=monitored_prefix_caches(policy,paths)
    available=target
    try:
        saved=json.loads(Path(policy['sample_path']).read_bytes())
        sample=saved['report']
        if (saved['policy']==policy_identity(policy) and 0<=time.time()-saved['sampled_epoch']<STALE_LOW_WATER_SECONDS
                and tuple(sample.get('prefix_cache_roots',()))==caches
                and type(sample.get('used_bytes')) is int and type(sample.get('prefix_cache_bytes')) is int):
            available=max(0,target-max(0,sample['used_bytes']-sample['prefix_cache_bytes']))
    except (OSError,ValueError,KeyError,TypeError):pass
    return max(1,available//max(1,len(caches)))


def storage_exclusion_file(policy):
    return Path(policy.get('exclusion_file', Path(policy['sample_path']).with_name('STORAGE_EXCLUSIONS.json')))


def policy_identity(policy):
    """Account for explicitly designated, retained legacy paths only.

    Exclusions are exact absolute descendants, not glob patterns. They affect
    quota accounting, never the actual filesystem-free check or raw retention.
    A removed config immediately invalidates a prior discounted sample.
    """
    identity = dict(limit_bytes=policy['limit_bytes'], roots=policy['roots'])
    if any(key in policy for key in RECLAIM_WATERMARK_FIELDS):
        values = reclaim_watermarks(policy['limit_bytes'], proactive=True, policy=policy)
        identity.update(zip(RECLAIM_WATERMARK_FIELDS, values))
    if policy.get('filesystem_only') is True:
        return dict(identity, filesystem_only=True)
    if policy.get('incremental_usage') is True:
        identity['incremental_usage']=True
    if sealed := policy.get('sealed_roots'):
        roots = list(map(Path, policy['roots']))
        if (not isinstance(sealed, list)
                or any(not isinstance(p, str) or not Path(p).is_absolute() or Path(p).as_posix() != p
                       or '..' in Path(p).parts or any(c in p for c in '*?[]\\')
                       or not any(Path(p).is_relative_to(root) for root in roots) for p in sealed)
                or any(p != other and Path(p).is_relative_to(other) for p in sealed for other in sealed)):
            raise ValueError('Sealed storage must use disjoint paths within the monitored roots')
        identity['sealed_roots'] = sorted(set(sealed))
    try:
        config = json.loads(storage_exclusion_file(policy).read_bytes())
    except FileNotFoundError:
        return identity
    paths = config.get('excluded_paths')
    if not isinstance(paths, list) or any(not isinstance(p, str) for p in paths):
        raise ValueError('Invalid storage exclusions')
    roots = [Path(p).resolve() for p in policy['roots']]
    checked = []
    for name in paths:
        path = Path(name)
        if (not path.is_absolute() or path.resolve() != path or any(c in name for c in '*?[]\\')
                or not any(path != root and path.is_relative_to(root) for root in roots)):
            raise ValueError('Storage exclusion is not an exact monitored descendant')
        checked.append(str(path))
    if checked:
        identity['excluded_paths'] = sorted(set(checked))
    return identity


_storage_thread = threading.local()
_pending_storage_children = {}
_pending_storage_lock = threading.Lock()
STORAGE_CHILD_EXIT_SECONDS = 2


class StorageChildExitPending(subprocess.TimeoutExpired):
    def __str__(self):
        return f'Storage child termination unconfirmed after {self.timeout}s: {self.cmd!r}'


@contextmanager
def storage_child_locks(*locks):
    previous = getattr(_storage_thread, 'locks', ())
    _storage_thread.locks = (*previous, *locks)
    try:
        yield
    finally:
        _storage_thread.locks = previous


def pending_storage_child_groups():
    with _pending_storage_lock:
        return set(_pending_storage_children)


def _scoped_storage_child_pending(locks):
    with _pending_storage_lock:
        return any(pending.intersection(locks) for pending in _pending_storage_children.values())


def _start_storage_child(command, **kwargs):
    locks = getattr(_storage_thread, 'locks', ())
    if _scoped_storage_child_pending(locks):
        raise StorageChildExitPending(command, STORAGE_CHILD_EXIT_SECONDS)
    return subprocess.Popen(command, start_new_session=True, pass_fds=tuple(lock.fileno() for lock in locks), **kwargs)


def _storage_child_exited(process):
    if process.poll() is None:
        return False
    # The leader may exit before git's children. A child blocked in I/O can
    # still hold the shared-filesystem lock or use its temporary files.
    try:
        os.killpg(process.pid, 0)
    except ProcessLookupError:
        return True
    from .rpe_pbs_attempt_control import group_has_live_members

    try:
        return not group_has_live_members(process.pid)
    except OSError:
        return False


def _finish_storage_child(process, command):
    try:
        if _storage_child_exited(process):
            return
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        deadline = time.monotonic()+STORAGE_CHILD_EXIT_SECONDS
        while not _storage_child_exited(process):
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(.05, remaining))
        else:
            return

        locks = getattr(_storage_thread, 'locks', ())
        descriptors = [os.dup(lock.fileno()) for lock in locks]
        with _pending_storage_lock:
            _pending_storage_children[process.pid] = frozenset(locks)

        def reap():
            while not _storage_child_exited(process):
                time.sleep(.2)
            for fd in descriptors:
                os.close(fd)
            with _pending_storage_lock:
                _pending_storage_children.pop(process.pid)

        threading.Thread(target=reap, name='storage-child-exit', daemon=True).start()
        raise StorageChildExitPending(command, STORAGE_CHILD_EXIT_SECONDS)
    finally:
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None:
                stream.close()


def set_storage_stop_event(event):
    """Bind only the calling sampler thread's du subprocesses to its lifetime."""
    _storage_thread.stop = event


def storage_stopping():
    stop = getattr(_storage_thread, 'stop', None)
    return ((stop is not None and stop.is_set())
            or _scoped_storage_child_pending(getattr(_storage_thread, 'locks', ())))


def _maintenance_output(command, *, timeout=None, input=None, stop_event=None, **kwargs):
    """Cancel only maintenance-owned reads or temporary builds, not workers."""
    stop = stop_event if stop_event is not None else getattr(_storage_thread, 'stop', None)
    if stop is None and timeout is None:
        options = {} if input is None else dict(input=input)
        return subprocess.check_output(command, timeout=timeout, **options, **kwargs)
    if stop is not None and stop.is_set():
        raise subprocess.TimeoutExpired(command, 0)
    with ExitStack() as stack:
        if input is not None:
            if kwargs.get('stdin') is not None:
                raise ValueError('stdin and input arguments may not both be used')
            # Popen.communicate(timeout=...) can time out before a large
            # input pipe is fully written. Retrying with input=None may
            # omit that pipe from the selector and wait forever for EOF.
            # An anonymous temporary file supplies the same exact bytes
            # independently of observation/cancellation polling.
            text = kwargs.get('text') or kwargs.get('universal_newlines') or kwargs.get('encoding') or kwargs.get('errors')
            if isinstance(input, str):
                if not text:
                    raise TypeError('Binary maintenance input must be bytes')
                stream = stack.enter_context(tempfile.TemporaryFile(mode='w+',
                    encoding=kwargs.get('encoding'), errors=kwargs.get('errors')))
            else:
                if text:
                    raise TypeError('Text maintenance input must be str')
                stream = stack.enter_context(tempfile.TemporaryFile(mode='w+b'))
            stream.write(input)
            stream.seek(0)
            kwargs['stdin'] = stream
        if stop is not None and stop.is_set():
            raise subprocess.TimeoutExpired(command, 0)
        process = _start_storage_child(command, stdout=subprocess.PIPE, **kwargs)
        deadline = None if timeout is None else time.monotonic()+timeout
        try:
            while True:
                remaining = .2 if deadline is None else deadline-time.monotonic()
                if (stop is not None and stop.is_set()) or remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout)
                try:
                    output, errors = process.communicate(timeout=min(.2,remaining))
                    if process.returncode:
                        raise subprocess.CalledProcessError(process.returncode,command,output,errors)
                    return output
                except subprocess.TimeoutExpired:
                    continue
        finally:
            _finish_storage_child(process, command)


def _du_output(command, *, timeout, **kwargs):
    return _maintenance_output(command, timeout=timeout, **kwargs)


def _timed_du(command, roots, observations, *, timeout):
    """Collect each top-level du result as it arrives from an unbuffered pipe."""
    command = [*command[:1], '--null', *command[1:]]
    if stdbuf := shutil.which('stdbuf'):
        command = [stdbuf, '-o0', *command]
    observations.clear()
    started = previous = time.monotonic()
    stop = getattr(_storage_thread, 'stop', None)
    entries = {os.fsencode(path): str(path) for path in roots}
    total = None
    buffer = b''
    env = dict(os.environ, LC_ALL='C')
    if stop is not None and stop.is_set():
        raise subprocess.TimeoutExpired(command, 0)
    with tempfile.TemporaryFile() as errors, selectors.DefaultSelector() as ready:
        process = _start_storage_child(command, stdout=subprocess.PIPE, stderr=errors, env=env)
        try:
            ready.register(process.stdout, selectors.EVENT_READ)
            stream_closed = False
            while True:
                remaining = started+timeout-time.monotonic()
                if remaining <= 0 or (stop is not None and stop.is_set()):
                    raise subprocess.TimeoutExpired(command, timeout)
                if stream_closed:
                    try:
                        status = process.wait(timeout=min(.2, remaining))
                    except subprocess.TimeoutExpired:
                        continue
                    break
                if not ready.select(min(.2, remaining)):
                    continue
                chunk = os.read(process.stdout.fileno(), 65536)
                if not chunk:
                    stream_closed = True
                    continue
                *rows, buffer = (buffer+chunk).split(b'\0')
                for row in rows:
                    count, path = row.split(b'\t', 1)
                    if path == b'total':
                        total = int(count)
                    elif path in entries:
                        now = time.monotonic()
                        observations[entries[path]] = dict(bytes=int(count),
                            **({'seconds': now-previous} if stdbuf else {}))
                        previous = now
            if status:
                errors.seek(0)
                raise subprocess.CalledProcessError(status, command, stderr=errors.read().decode(errors='replace'))
            if total is None or buffer or set(observations) != set(entries.values()):
                raise ValueError('Incomplete du totals')
            return total
        finally:
            _finish_storage_child(process, command)


def _used_bytes(roots, *, timeout=10, excluded_paths=(), observations=None):
    if observations is not None:
        observations.clear()
    existing = set()
    for path in roots:
        try:
            root = Path(path).resolve(strict=True)
        except FileNotFoundError:
            continue  # A worker may not have created this cache yet.
        if not root.is_dir():
            raise ValueError('Worker storage root is not a directory: ' + path)
        existing.add(root)
    ordered = sorted(existing, key=lambda root: (len(root.parts), str(root)))
    distinct = [root for i, root in enumerate(ordered)
                if not any(root.is_relative_to(parent) for parent in ordered[:i])]
    if not distinct:
        return 0
    command = ['du', '--summarize', '--total', '--block-size=1',
               *('--exclude='+path for path in excluded_paths), '--', *map(str, distinct)]
    deadline = time.monotonic() + timeout
    def measure(seconds):
        if observations is not None:
            return _timed_du(command, distinct, observations, timeout=seconds)
        output = _du_output(command, text=True, stderr=subprocess.PIPE, timeout=seconds)
        return int(output.splitlines()[-1].split('\t', 1)[0])
    try:
        return measure(timeout)
    except subprocess.CalledProcessError as error:
        # A worker can retire files during du. Retry only that ordinary race;
        # permission errors and a real timeout must remain unavailable.
        errors = [line for line in (error.stderr or '').splitlines() if line.strip()]
        if not errors or not all('No such file or directory' in line for line in errors):
            raise
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(command, timeout) from error
        return measure(remaining)


def parallel_storage_scan(policy):
    if 'parallel_usage_scan' in policy:
        return policy['parallel_usage_scan'] is True
    return any(is_molecule_directory(Path(path)) for path in policy['roots'])


def _parallel_used_bytes(roots, *, timeout, excluded_paths, observations, independent_roots=False):
    """Count shared inodes once across the scan, or once per independent root."""
    started = time.monotonic()
    deadline = started + timeout
    stop = getattr(_storage_thread, 'stop', None)
    locks = getattr(_storage_thread, 'locks', ())
    observations.clear()
    existing = sorted({Path(path).resolve() for path in roots if Path(path).exists()},
                      key=lambda path: (len(path.parts), str(path)))
    distinct = [path for index, path in enumerate(existing)
                if not any(path.is_relative_to(parent) for parent in existing[:index])]
    root_identities = {}
    for root in distinct:
        info = root.lstat()
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError('Worker storage root is not a directory: ' + str(root))
        root_identities[root] = info.st_dev, info.st_ino

    excluded = set(map(Path, excluded_paths))
    split_children = {'parts', 'jobs', 'price-recovery', 'tool-recovery'}
    split_names = split_children | {'independent-search', 'worker', 'workers', 'allocations',
                                    'completion', 'pf_auto', 'candidates', 'distributed', 'transfers', 'artifacts'}
    totals = dict.fromkeys(distinct, 0)
    shared_inodes = {}

    def record(root, inode, allocated):
        if independent_roots:
            inode = (root, inode)
        previous = shared_inodes.get(inode)
        if previous is None:
            shared_inodes[inode] = root, allocated
        else:
            owner, size = previous
            shared_inodes[inode] = min(owner, root), max(size, allocated)

    def split(root, path, depth, pieces, run_groups):
        if path in excluded:
            return
        if time.monotonic() >= deadline or (stop is not None and stop.is_set()):
            raise subprocess.TimeoutExpired('storage walk', timeout)
        if depth > 7:
            # find will stat this leaf; the split cannot use its metadata.
            pieces.append(str(path))
            return
        try:
            info = path.lstat()
        except FileNotFoundError:
            if path == root:
                raise
            return  # A child was retired after enumeration.
        # Limit pre-enumeration to the shared layout's container directories.
        # Each leaf goes to a single find process, including unknown subtrees.
        molecule_root = path == root and is_molecule_directory(root)
        if (stat.S_ISDIR(info.st_mode) and
                (molecule_root or path.name in split_names or path.parent.name in split_children
                 or (path == root or run_molecule(path)) and (path/'independent-search').is_dir())):
            try:
                entries = os.scandir(path)
            except FileNotFoundError:
                if path == root:
                    raise
                return
            allocated = info.st_blocks * 512
            if info.st_nlink > 1:
                record(root, f'{info.st_dev}:{info.st_ino}'.encode(), allocated)
            else:
                totals[root] += allocated
            with entries:
                for entry in entries:
                    child = Path(entry.path)
                    if child in excluded:
                        continue
                    if molecule_root and run_molecule(child) and entry.is_dir(follow_symlinks=False):
                        # Give each RUN its own batches, even when it has few
                        # leaves. All RUNs still share one inode inventory.
                        run_paths = []
                        split(root, child, 0, run_paths, run_groups)
                        run_groups.append(run_paths)
                    elif (child.name in split_names or path.name in split_children) and entry.is_dir(follow_symlinks=False):
                        split(root, child, depth+1, pieces, run_groups)
                    else:
                        pieces.append(str(child))
            return
        pieces.append(str(path))

    # Round-robin across monitored roots and sibling RUNs in the same pool.
    grouped_paths = []
    for root in distinct:
        paths = []
        run_groups = []
        split(root, root, 0, paths, run_groups)
        grouped_paths.extend((root, group) for group in (*run_groups, paths) if group)
    # A fixed batch sized from the entire molecule can put all provider
    # workspaces of a small but expensive RUN into one long find. Shard each
    # RUN across the existing lanes while retaining one shared inode tally.
    workers = 4
    path_count = sum(len(group) for _, group in grouped_paths)
    size = min(24, max(1, (path_count + workers - 1) // workers))
    grouped_batches = []
    for root, group in grouped_paths:
        stride = min(size, max(1, (len(group) + workers - 1) // workers)) if is_molecule_directory(root) else size
        grouped_batches.append([(root, group[offset:offset+stride]) for offset in range(0, len(group), stride)])
    batches = (batch for wave in zip_longest(*grouped_batches) for batch in wave if batch is not None)

    prune = []
    for path in excluded_paths:
        if prune:
            prune.append('-o')
        prune.extend(('-path',path))
    if prune:
        prune = ['(', *prune, ')', '-prune', '-o']
    find_env = dict(os.environ, LC_ALL='C')

    def measure(batch):
        with storage_child_locks(*locks):
            return measure_batch(batch)

    def measure_batch(batch):
        root, paths = batch
        set_storage_stop_event(stop)
        remaining = deadline-time.monotonic()
        # Single-link entries only need their block count. Emit inode
        # identity for entries that can occur in more than one batch.
        command = ['find', *paths, '-ignore_readdir_race', *prune,
                   '(', '-links', '-2', '-printf', '%b\\n', '-o', '-printf', '%D:%i %b\\n', ')']
        if remaining <= 0:
            raise subprocess.TimeoutExpired(command, timeout)
        try:
            output = _du_output(command, timeout=remaining, stderr=subprocess.PIPE, env=find_env)
        except subprocess.CalledProcessError as error:
            # GNU find may still report a vanished starting path or an ENOENT
            # elsewhere in the walk despite -ignore_readdir_race. The other
            # entries were measured. Any other diagnostic invalidates the scan.
            errors = (error.stderr or b'').splitlines()
            if (error.returncode != 1 or error.output is None or not errors
                    or not all(re.fullmatch(rb'find: .+: No such file or directory', line) for line in errors)):
                raise
            output = error.output
        return root, output

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for root, output in pool.map(measure, batches):
            for line in output.splitlines():
                first, sep, blocks = line.partition(b' ')
                if sep:
                    record(root, first, int(blocks) * 512)
                else:
                    totals[root] += int(first) * 512
    # Losing a monitored root would leave the walk incomplete even if find
    # reported only missing entries. Also reject a root replaced mid-scan.
    for root, identity in root_identities.items():
        info = root.lstat()
        if not stat.S_ISDIR(info.st_mode) or (info.st_dev, info.st_ino) != identity:
            raise ValueError('Worker storage root changed during scan: ' + str(root))
    for root, allocated in shared_inodes.values():
        totals[root] += allocated
    observations.update((str(root), dict(bytes=total)) for root, total in totals.items())
    return sum(totals.values())


class IncrementalStorageLedger:
    """Local allocated-block inventory with exact inode deduplication.

    Directory membership is reused only across identical directory identities;
    every file is restatted, so content growth and cross-root hardlinks are not
    estimated from old terminal states. Full du remains the reconciliation and
    fallback for unsupported or concurrently changing inventories.
    """
    def __init__(self):
        self.directories={}
        self.entries={}
        self.samples=0
        self.disabled=False
        self.lock=threading.Lock()

    @staticmethod
    def signature(info):
        return (info.st_dev,info.st_ino,info.st_mode,info.st_mtime_ns,info.st_ctime_ns)

    def scan(self,roots,*,deadline=None):
        existing=sorted({Path(path).resolve() for path in roots if Path(path).exists()},key=lambda p:(len(p.parts),str(p)))
        distinct=[p for i,p in enumerate(existing) if not any(p.is_relative_to(parent) for parent in existing[:i])]
        next_dirs={};next_entries={};seen_dirs=set();stack=[(path,True) for path in distinct]
        while stack:
            if deadline is not None and time.monotonic()>=deadline:raise TimeoutError('Incremental storage scan timed out')
            path,is_root=stack.pop();info=path.lstat();identity=(info.st_dev,info.st_ino)
            before=self.signature(info)
            if is_root and not stat.S_ISDIR(info.st_mode):raise ValueError('Storage root is not a directory')
            if stat.S_ISDIR(info.st_mode):
                if identity in seen_dirs:raise ValueError('Repeated directory inode; use du')
                seen_dirs.add(identity)
                old=self.directories.get(path)
                # Multiple directory mutations can share one filesystem
                # timestamp tick. Never reuse freshly changed membership.
                stable = time.time_ns()-max(before[-2:]) >= 1_000_000_000
                if old is not None and old[0]==before and stable:children=old[1]
                else:
                    with os.scandir(path) as directory:children=tuple(sorted(entry.name for entry in directory))
                if self.signature(path.lstat())!=before:raise ValueError('Directory changed during inventory')
                next_dirs[path]=(before,children)
                stack.extend((path/name,False) for name in children)
            blocks=info.st_blocks*512
            if identity in next_entries and next_entries[identity]!=blocks:raise ValueError('Hardlink changed during inventory')
            next_entries[identity]=blocks
        # Detect a membership change since an ancestor was enumerated. This is
        # a sampling boundary, like du, not a filesystem-wide write lock.
        for path,(signature,_) in next_dirs.items():
            if self.signature(path.lstat())!=signature:raise ValueError('Directory changed during inventory')
        total=sum(next_entries.values())
        delta=sum(next_entries.get(key,0)-old for key,old in self.entries.items())
        delta+=sum(size for key,size in next_entries.items() if key not in self.entries)
        if sum(self.entries.values())+delta!=total:raise ValueError('Storage delta total differs')
        self.directories,self.entries=next_dirs,next_entries
        return total

    def measure(self,roots,*,timeout,du):
        with self.lock:
            if self.disabled:return du()
            try:
                measured=self.scan(roots,deadline=time.monotonic()+timeout)
            except (OSError,ValueError,TimeoutError):
                self.directories.clear();self.entries.clear();self.samples=0
                return du()
            self.samples+=1
            # Reconcile the first inventory and every five subsequent samples.
            if self.samples==1 or self.samples%5==0:
                actual=du()
                if actual!=measured:
                    self.disabled=True;self.directories.clear();self.entries.clear()
                    return actual
            return measured


def _storage_mounts():
    entries = []
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        left, right = line.split(' - ', 1)
        path = re.sub(r'\\([0-7]{3})', lambda m: chr(int(m[1], 8)), left.split()[4])
        entries.append((Path(path), right.split()[0]))
    return entries


def _local_storage_roots(roots):
    """Only local POSIX filesystems with coherent directory stat caching."""
    try:
        mounts = _storage_mounts()
        for name in roots:
            path=Path(name).resolve()
            match=max((item for item in mounts if path.is_relative_to(item[0])),key=lambda item:len(item[0].parts))
            supported=('ext4','xfs','btrfs','tmpfs')
            if match[1] not in supported or any(mount.is_relative_to(path) and kind not in supported for mount,kind in mounts):return False
        return True
    except (OSError,ValueError,IndexError):return False


_USAGE_LEDGER_LOCK=threading.Lock()
_USAGE_LEDGER=None


def policy_used_bytes(policy,roots,*,timeout,excluded_paths=(),observations=None):
    def exact():
        options = {'observations': observations} if observations is not None else {}
        return _used_bytes(roots,timeout=timeout,excluded_paths=excluded_paths, **options)
    if policy.get('incremental_usage') is not True or excluded_paths or not _local_storage_roots(roots):return exact()
    global _USAGE_LEDGER
    identity=tuple(sorted(map(str,roots)))
    with _USAGE_LEDGER_LOCK:
        if _USAGE_LEDGER is None or _USAGE_LEDGER[0]!=identity:
            _USAGE_LEDGER=(identity,IncrementalStorageLedger())
        ledger=_USAGE_LEDGER[1]
    return ledger.measure(roots,timeout=timeout,du=exact)


HISTORICAL_STORAGE_RECHECK = 1200
# Start the replacement scan while the current ended-run subtotal is still
# valid. The 1200 s lease itself is unchanged. Starting the renewal only at
# expiry made every reader report STORAGE_USAGE_UNAVAILABLE for the whole
# renewal (about two minutes in every ~21 minutes on the PBS molecules).
HISTORICAL_RENEWAL_MIN_LEAD = 300


def historical_renewal_lead(report):
    """Seconds before HISTORICAL_STORAGE_RECHECK at which renewal starts.

    Leave twice the last ended-run renewal plus one ordinary sample and a
    scheduling margin, but never renew more often than every half lease.
    """
    def seconds(key):
        value = (report or {}).get(key)
        return value if type(value) in (int, float) and 0 <= value < float('inf') else 0
    lead = 2*seconds('historical_renewal_seconds') + seconds('measurement_seconds') + 60
    return int(min(HISTORICAL_STORAGE_RECHECK//2, max(HISTORICAL_RENEWAL_MIN_LEAD, lead)))


def _historical_storage_marker(run):
    return Path(run)/'STORAGE_HISTORY_MUTATION.lock'


@contextmanager
def historical_storage_mutation(path):
    """Invalidate a PBS RUN's subtotal around a managed write."""
    path = Path(path).absolute()
    run = next((p for p in (path, *path.parents) if run_molecule(p)), None)
    if run is None:
        yield
        return
    run = run.resolve()
    if not run_molecule(run) or not run.is_dir():
        yield
        return
    marker = _historical_storage_marker(run)
    fd = os.open(marker, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        # Writers may already hold a part/attempt lock. Shared locking here
        # makes overlapping writes visible without serializing those writers.
        fcntl.flock(fd, fcntl.LOCK_SH)
        os.write(fd, b'!')
        try:
            yield
        finally:
            os.write(fd, b'!')
    finally:
        os.close(fd)


def _historical_mutation_identity(run, *, check_writer=False):
    marker = _historical_storage_marker(run)
    try:
        if check_writer:
            with os.fdopen(os.open(marker, os.O_RDWR | os.O_NOFOLLOW), 'rb') as stream:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                info = os.fstat(stream.fileno())
        else:
            info = marker.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError('Invalid ended RUN storage marker: '+str(marker))
    # Device numbers can differ for the same mount on another PBS node.
    return [info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


@lru_cache(maxsize=32)
def _observed_history_mutations(runs, tick):
    del tick  # Reuse metadata reads across checks in this sampling interval.
    return {run: _historical_mutation_identity(run) for run in runs}


def _historical_mutations_current(observation, *, check_writers=False):
    stored = observation.get('historical_mutations')
    if stored is None:
        return True  # Older operational receipts have only the bounded lease.
    if not isinstance(stored, dict) or not all(isinstance(run, str) and run_molecule(Path(run)) for run in stored):
        return False
    try:
        if check_writers:
            return all(marker == _historical_mutation_identity(run, check_writer=True)
                       for run, marker in stored.items())
        return stored == _observed_history_mutations(tuple(sorted(stored)), int(time.monotonic()//SAMPLE_SECONDS))
    except (OSError, ValueError):
        return False


def _read_historical_run(path, identity, generation):
    try:
        if path.is_symlink():
            return None
        before = path.stat()
        saved = json.loads(path.read_bytes())
        if (not isinstance(saved, dict) or saved.get('policy') != identity
                or saved.get('generation') != generation
                or any(type(saved.get(key)) is not int or saved[key] < 0 for key in ('bytes', 'free_bytes'))
                or type(saved.get('renewal_seconds')) not in (int, float)
                or not 0 <= saved['renewal_seconds'] < float('inf')):
            return None
        age = fixed_sample_age(path, before, saved, max_age=HISTORICAL_STORAGE_RECHECK,
                               clock_field='clock', epoch_field='epoch')
        if age is not None:
            return saved, age
    except (OSError, ValueError):
        pass
    return None


def _historical_storage_root(policy, identity):
    roots = policy['roots']
    if (not _cleanup_on_completion(policy) or len(roots) != 1
            or not parallel_storage_scan(policy) or identity.get('excluded_paths')
            or identity.get('sealed_roots')):
        return None
    molecule = Path(roots[0]).resolve()
    return molecule if is_molecule_directory(molecule) else None


def _ended_storage_generation(molecule):
    result = {}
    for run in molecule.iterdir():
        if not run_molecule(run) or run.is_symlink() or not run.is_dir():
            continue
        ended = _ended_namespace_generation(run, measurement=True)
        if ended is not None:
            info = run.stat()
            try:
                marker = _historical_mutation_identity(run, check_writer=True)
            except BlockingIOError:
                # Still exclude this ended RUN from the active walk. Its
                # subtotal cannot be read or renewed until the writer exits.
                result[str(run)] = None
            else:
                result[str(run)] = [info.st_ino, info.st_ctime_ns, ended, marker]
    return result


# Stage 3 of the RUN storage lifecycle (docs/research/rpe_storage_lifecycle.md):
# scripts/maintain_rpe_run_lifecycle.py seals a compacted ended RUN in
# <run>/RUN_SEAL/ with a list of every file and the RUN's subtotal by the same
# walk as the ended-RUN cache. A current seal replaces the periodic renewal.
RUN_SEAL_DIRECTORY = 'RUN_SEAL'
RUN_SEAL_RECORD = 'SEAL.json'
RUN_SEAL_VERIFIED = 'VERIFIED.json'
RUN_SEAL_SCHEMA = 'RPE_RUN_SEAL_V1'
# The maintenance re-verifies a seal's file list daily; a seal it has not
# verified for this long falls back to the ordinary renewals.
RUN_SEAL_TRUST_SECONDS = 7*86400
# Node clocks differ by minutes; a verification time this far ahead is accepted.
RUN_SEAL_CLOCK_SKEW_SECONDS = 3600


def _json_value(value):
    return json.loads(json.dumps(value))


def sealed_run_bytes(run, key, *, now=None):
    """Allocated bytes of an ended RUN from its current seal, or None to measure the RUN.

    `key` is the RUN's _ended_storage_generation entry. The seal holds while
    the RUN's end evidence and historical mutation marker are the ones it
    recorded (managed writers change the marker) and the maintenance has
    verified the file list within RUN_SEAL_TRUST_SECONDS (against unmanaged
    writes). The seal and verification records, written after the subtotal,
    are added to it.
    """
    directory = Path(run)/RUN_SEAL_DIRECTORY
    try:
        info = (directory/RUN_SEAL_RECORD).lstat()
        if not stat.S_ISREG(info.st_mode):
            return None
        seal = json.loads((directory/RUN_SEAL_RECORD).read_bytes())
        if not isinstance(seal, dict):
            return None
        extra = info.st_blocks*512
        verified = seal.get('sealed_epoch')
        try:
            stamp_info = (directory/RUN_SEAL_VERIFIED).lstat()
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISREG(stamp_info.st_mode):
                return None
            later = json.loads((directory/RUN_SEAL_VERIFIED).read_bytes())
            if not isinstance(later, dict) or later.get('sealed_epoch') != seal.get('sealed_epoch'):
                return None
            verified = later.get('verified_epoch')
            extra += stamp_info.st_blocks*512
    except (OSError, ValueError):
        return None
    now = time.time() if now is None else now
    size = seal.get('bytes')
    if (seal.get('schema') != RUN_SEAL_SCHEMA or type(size) is not int or size < 0
            or type(verified) not in (int, float)
            or not -RUN_SEAL_CLOCK_SKEW_SECONDS <= now-verified <= RUN_SEAL_TRUST_SECONDS
            or seal.get('measurement_generation') != _json_value(key[2])
            or seal.get('mutation') != _json_value(key[3])):
        return None
    return size+extra


def _sealed_since_idle_visit(run):
    """Whether the ended RUN has a current seal (its end evidence and marker unchanged since sealing)."""
    try:
        key = [None, None, _ended_namespace_generation(run, measurement=True), _historical_mutation_identity(run)]
    except (OSError, ValueError):
        return False
    return key[2] is not None and sealed_run_bytes(run, key) is not None


def _read_ended_storage_subtotals(cache, identity, binding):
    records = {}
    for run, key in binding.items():
        if key is None:
            records[run] = None
            continue
        sealed = sealed_run_bytes(run, key)
        if sealed is not None:
            # Age 0 and no free-space reference: a sealed RUN is never due.
            records[run] = dict(bytes=sealed, free_bytes=0, renewal_seconds=0, sealed=True), 0
        else:
            records[run] = _read_historical_run(cache/(Path(run).name+'.json'), identity, key)
    return records


def _refresh_ended_storage_subtotals(molecule, cache, identity, binding, runs, timeout):
    """Cache each unchanged RUN independently; return the RUNs actually saved."""
    historical = {}
    free_before = shutil.disk_usage(molecule).free
    started = time.monotonic()
    options = {'independent_roots': True} if len(runs) > 1 else {}
    _parallel_used_bytes(runs, timeout=timeout, excluded_paths=(), observations=historical, **options)
    if storage_stopping() or set(historical) != set(runs):
        return None
    after = _ended_storage_generation(molecule)
    clock = stamp()
    free_bytes = max(free_before, shutil.disk_usage(molecule).free)
    seconds = time.monotonic()-started
    cache.mkdir(exist_ok=True)
    saved = set()
    for run in runs:
        if binding[run] is None or binding[run] != after.get(run):
            continue
        atomic_json(cache/(Path(run).name+'.json'),
                    dict(policy=identity, generation=binding[run], epoch=clock['epoch'], clock=clock,
                         bytes=historical[run]['bytes'], free_bytes=free_bytes, renewal_seconds=seconds))
        saved.add(run)
    return saved


def ended_storage_renewal_budget(record, scan_due, *, low_water_seconds, max_age):
    """Reserve the next capacity scan and the current receipt's admission margin."""
    age = local_storage_sample_age(record)
    if age is None:
        return 0
    admission_age = low_water_seconds
    historical = record['report'].get('historical_subtotal_epoch')
    if historical is not None:
        admission_age = min(admission_age, HISTORICAL_STORAGE_RECHECK-(record['sampled_epoch']-historical))
    return max(0, min(scan_due-SAMPLE_SECONDS, admission_age-max_age)-age)


def renew_ended_storage_subtotals(policy, sample, *, timeout):
    """Refresh due ended RUNs without measuring live trees or changing admission.

    The sampler holds its existing shared-policy lock. A full measurement
    populates the cache and still verifies it before publishing capacity.
    Return the delay until the next renewal, or None for the ordinary cadence.
    """
    if timeout <= 0 or storage_stopping():
        return None
    deadline = time.monotonic()+timeout
    try:
        identity = policy_identity(policy)
        molecule = _historical_storage_root(policy, identity)
        cache = sample.with_suffix('.ended-runs')
        if molecule is None or not cache.is_dir():
            return None
        previous = json.loads(sample.read_bytes())
        report = previous['report']
        used = report.get('used_bytes')
        if (previous['policy'] != identity or report.get('accepting_new_jobs') is not True
                or type(used) is not int or not 0 <= used < independent_reserve_boundary(policy['limit_bytes'], report)):
            return None
        binding = _ended_storage_generation(molecule)
        records = _read_ended_storage_subtotals(cache, identity, binding)
        observed = max((entry[0]['renewal_seconds'] for entry in records.values() if entry is not None), default=0)
        reported = report.get('historical_renewal_seconds')
        if type(reported) in (int, float) and 0 <= reported < float('inf'):
            observed = max(observed, reported)
        threshold = HISTORICAL_STORAGE_RECHECK-historical_renewal_lead(
            dict(report, historical_renewal_seconds=observed))
        due = [run for run, entry in records.items()
               if binding[run] is not None and ((entry is not None and entry[1] >= threshold)
               or (entry is None and (cache/(Path(run).name+'.json')).is_file()))]
        if due:
            remaining = deadline-time.monotonic()
            if remaining <= observed or _refresh_ended_storage_subtotals(
                    molecule, cache, identity, binding, due, remaining) != set(due):
                return None
            records = _read_ended_storage_subtotals(cache, identity, binding)
        ages = [entry[1] for entry in records.values() if entry is not None]
        return max(SAMPLE_SECONDS, threshold-max(ages)) if ages else None
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        return None


def _wait_for_ended_writer(runs, remaining):
    """Poll only contended markers rather than enumerating every session on NFS."""
    while True:
        time.sleep(min(1., remaining()))
        for run in runs:
            try:
                _historical_mutation_identity(run, check_writer=True)
            except BlockingIOError:
                continue
            return


def _historical_storage_measure(policy, identity, sample, *, timeout, observations):
    """Use bounded per-RUN measurements with an exact joint scan near quota."""
    molecule = _historical_storage_root(policy, identity)
    if molecule is None:
        return None
    start = time.monotonic()
    cache = sample.with_suffix('.ended-runs')

    def remaining():
        seconds = timeout-(time.monotonic()-start)
        if seconds <= 0 or storage_stopping():
            raise subprocess.TimeoutExpired('historical storage measurement', timeout)
        return seconds

    try:
        previous = json.loads(sample.read_bytes())
        report = previous['report']
        if previous['policy'] != identity:
            return None
        boundary = independent_reserve_boundary(policy['limit_bytes'], report)
        retrying_timeout = (report.get('reason') == 'STORAGE_USAGE_UNAVAILABLE'
                            and report.get('measurement_error') in ('TimeoutExpired', 'TimeoutError'))
        if (not retrying_timeout and (report.get('accepting_new_jobs') is not True
                or type(report.get('used_bytes')) is not int or report['used_bytes'] >= boundary)):
            return None
        binding = _ended_storage_generation(molecule)
        if not binding:
            return None

        records = _read_ended_storage_subtotals(cache, identity, binding)
        renew = [run for run, record in records.items() if record is None and binding[run] is not None]
        valid = sorted((run for run, record in records.items() if record is not None),
                       key=lambda run: (-records[run][1], run))
        if valid:
            oldest = valid[0]
            lease = HISTORICAL_STORAGE_RECHECK
            elapsed = report.get('measurement_seconds')
            active_budget = elapsed if type(elapsed) in (int, float) and 0 <= elapsed < float('inf') else 0
            if not renew and records[oldest][1] >= lease-historical_renewal_lead(report):
                renew.append(oldest)
            if renew:
                # Keep spreading ordinary renewals across samples. If other
                # records would expire during this walk, include them now.
                # Use the observed batch duration until its last member renews.
                horizon = max(records[run][0]['renewal_seconds'] for run in valid)
                horizon = min(lease//2, horizon+active_budget+2*SAMPLE_SECONDS)
                renew.extend(run for run in valid if run not in renew and records[run][1] >= lease-horizon)
        refreshed = set()
        if renew:
            saved = _refresh_ended_storage_subtotals(molecule, cache, identity, binding, renew, remaining())
            if saved is None:
                return None
            refreshed.update(saved)

        current = {}
        # Ended delivery cleanup can move bytes across the RUN boundary into
        # archives/delivery-cache or cache/artifacts. Keep those top-level
        # directories out of the large active walk and count them after repair.
        destinations = [molecule/'archives', molecule/'cache']
        shared = tuple(str(path) for path in destinations if path.exists())
        if any(path.is_symlink() for path in destinations):
            return None
        free_before_active = shutil.disk_usage(molecule).free
        active = _parallel_used_bytes(policy['roots'], timeout=remaining(), excluded_paths=(*binding, *shared), observations=current)
        active_finished = time.monotonic()
        shared_bytes = None
        repaired_after_active = False
        while True:
            remaining()
            records = _read_ended_storage_subtotals(cache, identity, binding)
            after = _ended_storage_generation(molecule)
            if after.keys() != binding.keys():
                return None
            if after != binding:
                binding = after
                shared_bytes = None
                continue
            missing = [run for run, entry in records.items() if entry is None]
            if not missing:
                if any(path.is_symlink() or path.exists() != (str(path) in shared) for path in destinations):
                    return None  # The partition used by the active walk changed.
                if shared and shared_bytes is None:
                    shared_bytes = _parallel_used_bytes(shared, timeout=remaining(), excluded_paths=(), observations={})
                    continue  # Revalidate generations and leases across the destination walk.
                break
            repaired_after_active = True
            shared_bytes = None
            ready = [run for run in missing if binding[run] is not None]
            if ready:
                saved = _refresh_ended_storage_subtotals(molecule, cache, identity, binding, ready, remaining())
                if saved is None:
                    return None
                refreshed.update(saved)
            else:
                _wait_for_ended_writer(missing, remaining)
        oldest_age = max(age for saved, age in records.values())
        free = shutil.disk_usage(molecule).free
        free_reference = max(saved['free_bytes'] for saved, age in records.values())
        if repaired_after_active or shared:
            # A repair must not restart the freshness clock for the active walk.
            oldest_age = max(oldest_age, time.monotonic()-active_finished)
            if oldest_age >= HISTORICAL_STORAGE_RECHECK:
                return None
            free_reference = max(free_reference, free_before_active)
        loss = max(0, free_reference-free)
        # The cached totals count each hardlink once per RUN. A shared inode
        # can only add to this sum; ask for a joint accurate total near quota.
        active += shared_bytes or 0
        used = active+sum(saved['bytes'] for saved, age in records.values())+loss
        # Publishing this estimate can itself tighten the reserve because
        # cross-RUN hardlinks make the total look like growth. Keep the
        # current receipt while obtaining the joint measurement in that case.
        next_boundary = independent_reserve_boundary(policy['limit_bytes'],
            dict(recent_growth_bytes=recent_storage_growth(previous, identity, used)))
        if used >= min(boundary, next_boundary):
            return None
        current[str(molecule)]['bytes'] = active
        observations.update(current)
        observations.update({run: dict(bytes=saved['bytes'], reused=run not in refreshed,
                                       **({'sealed': True} if saved.get('sealed') else {}))
                             for run, (saved, age) in records.items()})
        observations[str(molecule)].update(
            historical_subtotal_epoch=time.time()-oldest_age,
            historical_free_loss_bytes=loss,
            historical_mutations={run: key[-1] for run, key in binding.items()},
            historical_renewal_seconds=max(saved['renewal_seconds'] for saved, age in records.values()),
        )
        return used, False
    except (OSError, ValueError, KeyError, TypeError):
        return None


def measure_compute_storage(policy, identity, sample, *, timeout, observations, reclaim_start, joint_history=False):
    """Reuse verified, immutable history for the low-water admission decision."""
    roots = policy['roots']
    exclusions = identity.get('excluded_paths', ())
    sealed = [p for p in identity.get('sealed_roots', ())
              if not any(Path(p).is_relative_to(excluded) for excluded in exclusions)]

    def full(seconds):
        observations.clear()
        if parallel_storage_scan(policy):
            return _parallel_used_bytes(roots, timeout=seconds, excluded_paths=exclusions,
                                        observations=observations), False
        return policy_used_bytes(policy, roots, timeout=seconds, excluded_paths=exclusions,
                                 observations=observations), False

    if joint_history:
        return full(timeout)
    if not sealed:
        started = time.monotonic()
        historical = _historical_storage_measure(policy,identity,sample,timeout=timeout,observations=observations)
        if historical is not None:
            return historical
        remaining = timeout-(time.monotonic()-started)
        if remaining <= 0:
            raise subprocess.TimeoutExpired('storage measurement',timeout)
        return full(remaining)
    active = [p for p in roots if not any(Path(p).is_relative_to(parent) for parent in sealed)]
    # The walker resolves its roots. Prune sealed paths even when a monitored
    # ancestor was configured through an alias.
    active_exclusions = tuple(dict.fromkeys([*exclusions, *sealed]))

    def seal_identity():
        resolved = [Path(p).resolve() for p in active]
        mounts = _storage_mounts()
        result = {}
        for name in sealed:
            path = Path(name)
            if (path.resolve(strict=True) != path or not os.statvfs(path).f_flag & os.ST_RDONLY
                    or any(mount != path and mount.is_relative_to(path) for mount, _ in mounts)
                    or any(p.is_relative_to(path) for p in resolved)):
                raise ValueError('Storage history is not an independent read-only subtree: '+name)
            info = path.stat()
            result[name] = [info.st_dev, info.st_ino, info.st_ctime_ns, info.st_mtime_ns]
        return result

    started = time.monotonic()
    try:
        binding = seal_identity()
    except (OSError, ValueError, IndexError):
        return full(timeout)
    cache = sample.with_suffix('.sealed.json')
    try:
        saved = json.loads(cache.read_bytes())
    except (OSError, ValueError):
        saved = {}
    subtotal = None
    if isinstance(saved, dict) and saved.get('policy') == identity and saved.get('roots') == binding:
        subtotal = saved.get('bytes')
        subtotals = saved.get('subtotals', {})
        if not isinstance(subtotals, dict) or set(subtotals) != set(sealed) or any(
                not isinstance(row, dict) or type(row.get('bytes')) is not int or row['bytes'] < 0
                for row in subtotals.values()):
            subtotal = None
        elif sum(row['bytes'] for row in subtotals.values()) != subtotal:
            subtotal = None
    if type(subtotal) is not int or subtotal < 0:
        subtotal = _used_bytes(sealed, timeout=timeout, excluded_paths=exclusions, observations=observations)
        if seal_identity() != binding:
            raise ValueError('Read-only storage history changed during measurement')
        atomic_json(cache, dict(policy=identity, roots=binding, bytes=subtotal, subtotals=observations))
    else:
        observations.update({name: dict(row, reused=True) for name, row in subtotals.items()})
    remaining = timeout-(time.monotonic()-started)
    if remaining <= 0:
        raise subprocess.TimeoutExpired('storage usage', timeout)
    if subtotal >= reclaim_start:
        return full(remaining)
    current = {}
    try:
        live_usage = _parallel_used_bytes if parallel_storage_scan(policy) else _used_bytes
        used = live_usage(active, timeout=remaining, excluded_paths=active_exclusions, observations=current) + subtotal
    finally:
        observations.update(current)
    if seal_identity() != binding:
        raise ValueError('Read-only storage history changed during measurement')
    # Separate scans can charge cross-root hardlinks twice. Near cleanup,
    # obtain a joint total before an eviction or hard-limit decision.
    if used >= reclaim_start:
        remaining = timeout-(time.monotonic()-started)
        if remaining <= 0:
            raise subprocess.TimeoutExpired('storage usage', timeout)
        return full(remaining)
    return used, True


def _attempt_copies(marker):
    attempt = marker.parent
    if attempt.resolve() != attempt or marker.is_symlink():
        return
    try:
        state = json.loads(marker.read_bytes())
        if state.get('state') != 'TRANSFERRED':
            return
        assignment = json.loads((attempt/'ASSIGNMENT.json').read_bytes())
        if (assignment['job_id'], assignment['attempt_id']) != (attempt.parent.name, attempt.name):
            return
        paths = [(0, attempt/'_dry_check')]
        if assignment['request']['route']['kind'] == 'preparation':
            outcome = json.loads((attempt/'OUTCOME.json').read_bytes())
            receipt = json.loads((attempt/'PROCESS_RETURN.json').read_bytes())
            matches = (outcome['request_id'] == assignment['job_id']
                       and outcome['request_sha256'] == assignment['request_sha256'])
            if (matches and outcome['status'] == 'PREPARATION_COMPLETE'
                    and receipt.get('returncode') == 0 and receipt.get('signal') is None):
                artifacts = outcome['artifacts']
                profile = json.loads((attempt/'WORKER_PROFILE.json').read_bytes())
                cache = worker_cache(profile)
                if all(cache.path(sha).is_file() for sha in set(artifacts.values())):
                    paths += [(1, attempt/name) for name in PREPARATION_COPIES]
                    paths += [(2, path) for path in attempt.glob('*-output.bundle') if path.name in artifacts]
                    output_roots = {name.partition('/')[0] for name in artifacts}
                    if 'private' not in output_roots:
                        paths.append((1, attempt/'private'))
                    if (assignment['request'].get('preparation', {}).get('provider') == 'PF_SIGNALS'
                            and PF_SIGNAL_CACHE not in output_roots):
                        paths.append((1, attempt/PF_SIGNAL_CACHE))
            elif (matches and outcome['status'] == 'PREPARATION_FAILED'
                    and outcome.get('workspace_error', {}).get('scientific_body_started') is False
                    and outcome.get('artifacts') == {} and outcome.get('git_bundles') == []
                    and type(receipt.get('returncode')) is int and receipt['returncode'] > 0
                    and receipt.get('signal') is None and not (attempt/'PREPARATION_BODY.log').exists()):
                paths += [(1, attempt/name) for name in PREPARATION_COPIES]
        for priority, path in paths:
            if path.exists() and not path.is_symlink():
                yield priority, marker.stat().st_mtime_ns, path
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return


def _acknowledged_copies(spools, roots):
    monitored = {Path(root).resolve() for root in roots}
    for spool in sorted({Path(path).resolve() for path in spools}):
        if any(spool.is_relative_to(root) for root in monitored):
            for marker in spool.glob('*/*/WORKER_STATE.json'):
                if storage_stopping():
                    return
                if any((marker.parent/name).exists()
                       for name in ('_dry_check', *PREPARATION_COPIES, 'private', PF_SIGNAL_CACHE)):
                    yield from _attempt_copies(marker)


def _is_private_input_copy(private):
    """Verify the private work tree against the declared, durable inputs."""
    if not private.is_dir():
        return False
    attempt = private.parent
    assignment = json.loads((attempt/'ASSIGNMENT.json').read_bytes())
    preparation = assignment['request']['preparation']
    inputs = preparation['inputs']
    if (materialization := preparation.get('materialize_inputs')) is not None:
        inputs = {destination: inputs[name] for name, destination in materialization.items() if name in inputs}
    cache = worker_cache(json.loads((attempt/'WORKER_PROFILE.json').read_bytes()))
    pending = [private]
    verified = False
    while pending:
        for path in pending.pop().iterdir():
            if path.is_symlink():
                return False
            if path.is_dir():
                pending.append(path)
                continue
            sha = inputs.get(path.relative_to(attempt).as_posix())
            if not sha or not path.is_file():
                return False
            saved = cache.path(sha)
            if (saved.is_relative_to(private) or saved.resolve() != saved or not saved.is_file()
                    or file_digest(saved) != sha or (not saved.samefile(path) and file_digest(path) != sha)):
                return False
            verified = True
    return verified


def _remove_copy(path):
    lock = path.parent/'WORKER_PROCESS.lock'
    try:
        if not stat.S_ISREG(lock.lstat().st_mode):
            return False
        with lock.open('r+b') as process_lock:
            fcntl.flock(process_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if path.is_symlink():
                return False
            if path.name == 'private' and not _is_private_input_copy(path):
                return False
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
        return True
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def provider_source_blobs(workspace, revision):
    raw = _maintenance_output(['git','ls-tree','-r','-z',revision,'--','src','scripts','configs',
                                   'schemas','references','docs/archive'],cwd=workspace,stderr=subprocess.PIPE)
    return {os.fsdecode(name):(header.split()[2],header.split()[0]) for row in raw.split(b'\0') if row
            for header,name in [row.split(b'\t',1)] if header.split()[0] in (b'100644',b'100755')}


def write_shared_json(cache, path, value, *, replace=False, ensure_ascii=False):
    """Keep the original JSON bytes and a private name for each candidate."""
    raw = (json.dumps(value, indent=2, ensure_ascii=ensure_ascii) + '\n').encode('utf-8')
    sha = hashlib.sha256(raw).hexdigest()
    cache.put_stream(sha, lambda stream: stream.write(raw))
    blob = cache.path(sha)
    mode = stat.S_IMODE(blob.stat().st_mode)
    if mode & 0o222:
        blob.chmod(mode & ~0o222)
    if not replace:
        cache.materialize({path.name: sha}, path.parent, immutable=True)
        return
    # Layouts can grow before restore. Replace the name, never a shared inode.
    temporary = path.with_name('.provider-layout-' + uuid.uuid4().hex)
    try:
        cache.materialize({temporary.name: sha}, path.parent, immutable=True)
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def compact_provider_source(workspace, source, *, metadata_cache=None):
    """Retain candidate evidence and Git objects, not repeated clean source files.

    Call only after the owned provider has finished its current stage. Resume
    restores precisely the removed files before any provider command runs.
    """
    workspace = Path(workspace).resolve()
    layout = workspace.parent/'RETAINED_PROVIDER_SOURCE.json'
    def git(*args, input=None):
        return _maintenance_output(['git', *args], cwd=workspace,
                                       input=input, stderr=subprocess.PIPE)
    head = git('rev-parse', 'HEAD').decode().strip()
    base, current = provider_source_blobs(workspace,source), provider_source_blobs(workspace,head)
    names = [name for name, binding in base.items() if current.get(name) == binding
             and '\n' not in name and '\r' not in name
             and (workspace/name).is_file() and (workspace/name).resolve() == workspace/name
             and bool((workspace/name).stat().st_mode&stat.S_IXUSR)==(binding[1]==b'100755')]
    if not names:
        return 0
    oids = sorted({base[name][0] for name in names})
    rows = git('cat-file', '--batch-check', input=b'\n'.join(oids)+b'\n').splitlines()
    if len(rows) != len(oids):
        return 0
    available = {oid for oid, row in zip(oids, rows) if row.split()[1:2] == [b'blob']}
    names = [name for name in names if base[name][0] in available]
    if not names:
        return 0
    actual = git('hash-object', '--no-filters', '--stdin-paths',
                 input=os.fsencode('\n'.join(names)+'\n')).splitlines()
    if len(actual) != len(names):
        return 0
    removable = [name for name, oid in zip(names, actual) if oid == base[name][0]]
    if not removable:
        return 0
    previous = json.loads(layout.read_bytes()) if layout.is_file() else {}
    if previous and previous.get('source') != source:
        raise ValueError('Compacted provider source changed')
    modes=dict(previous.get('modes',{}))
    modes.update({name:stat.S_IMODE((workspace/name).stat().st_mode) for name in removable})
    record = dict(source=source, files=sorted(set(previous.get('files', ())) | set(removable)), modes=modes)
    if storage_stopping():
        return 0
    if metadata_cache is None:
        atomic_json(layout, record)
    else:
        write_shared_json(metadata_cache, layout, record, replace=True, ensure_ascii=True)
    reclaimed = 0
    for name in removable:
        path = workspace/name
        stat_result = path.stat()
        path.unlink()
        if stat_result.st_nlink == 1:
            reclaimed += stat_result.st_blocks*512
    return reclaimed


def compact_legacy_provider_index(workspace, source, cache, *, minimum=1024**2):
    """Convert an ended clean full index to Git's native shared split index.

    The caller holds the ended part's owner lock. This changes only derived
    Git index metadata, never HEAD, staged content, the worktree or objects.
    Even old Git readers can open the same original index path.
    """
    workspace,cache=Path(workspace),Path(cache)
    directory=workspace/'.git';index=directory/'index'
    if (directory.resolve()!=directory or index.resolve()!=index or cache.resolve()!=cache
            or not index.is_file() or (directory/'index.lock').exists()
            or list(directory.glob('sharedindex.*'))):return 0
    before=index.lstat()
    if not stat.S_ISREG(before.st_mode) or before.st_nlink!=1 or before.st_size<minimum:return 0
    def command(*args, index_path=index, data=None):
        env=dict(os.environ,GIT_INDEX_FILE=str(index_path))
        return _maintenance_output(['git','-c','core.splitIndex=true','-c','splitIndex.maxPercentChange=100',
            '-c','splitIndex.sharedIndexExpire=never',*args],cwd=workspace,env=env,input=data,
            stderr=subprocess.PIPE,timeout=60)
    def rows(index_path):
        values={}
        for record in command('ls-files','--stage','-v','-z',index_path=index_path).split(b'\0'):
            if not record:continue
            meta,name=record.split(b'\t',1);flag,mode,oid,stage=meta.split()
            if flag!=b'H' or stage!=b'0' or name in values:raise ValueError('Nonordinary provider index')
            values[name]=(mode,oid)
        return values
    original=rows(index)
    head={}
    for record in command('ls-tree','-r','-z','HEAD').split(b'\0'):
        if not record:continue
        meta,name=record.split(b'\t',1);mode,_,oid=meta.split();head[name]=(mode,oid)
    if original!=head or command('ls-files','--resolve-undo','-z'):return 0
    cache.mkdir(parents=True,exist_ok=True)
    if cache.resolve()!=cache or cache.stat().st_dev!=before.st_dev:return 0
    temporary=directory/('.index-split-'+uuid.uuid4().hex)
    published=False;created_base=None
    try:
        command('read-tree',source,index_path=temporary)
        command('update-index','--split-index',index_path=temporary)
        baseline=rows(temporary)
        zero=b'0'*len(next(iter(original.values()))[1]) if original else b'0'*40
        changes=[b'0 '+zero+b'\t'+name+b'\0' for name in baseline.keys()-original.keys()]
        changes.extend(mode+b' '+oid+b'\t'+name+b'\0' for name,(mode,oid) in original.items()
                       if baseline.get(name)!=(mode,oid))
        if changes:command('update-index','-z','--index-info',index_path=temporary,data=b''.join(changes))
        if rows(temporary)!=original:raise ValueError('Split index differs from original stage entries')
        bases=list(directory.glob('sharedindex.*'))
        if len(bases)!=1 or not re.fullmatch(r'sharedindex\.[0-9a-f]{40,64}',bases[0].name):return 0
        base=bases[0];saved=cache/base.name
        if base.is_symlink() or not base.is_file():return 0
        if temporary.stat().st_size>=before.st_size//2:return 0
        if not (saved.exists() or saved.is_symlink()):
            if temporary.stat().st_blocks+base.stat().st_blocks>before.st_blocks+128:return 0
            base.chmod(stat.S_IMODE(base.stat().st_mode)&~0o222)
            try:os.link(base,saved);created_base=saved
            except FileExistsError:pass
            new_base=base.stat().st_blocks*512 if base.samefile(saved) else 0
        else:new_base=0
        if (saved.resolve()!=saved or not saved.is_file() or saved.stat().st_mode&0o222):return 0
        if not base.samefile(saved):
            with saved.open('rb') as a,base.open('rb') as b:
                if hashlib.file_digest(a,'sha256').digest()!=hashlib.file_digest(b,'sha256').digest():return 0
            link=base.with_name('.shared-index-'+uuid.uuid4().hex)
            try:os.link(saved,link);os.replace(link,base)
            finally:link.unlink(missing_ok=True)
        def identity(info):return (info.st_dev,info.st_ino,info.st_size,info.st_mode,info.st_nlink,
                                   info.st_mtime_ns,info.st_ctime_ns)
        if (identity(index.lstat())!=identity(before) or (directory/'index.lock').exists() or storage_stopping()):return 0
        temporary.chmod(stat.S_IMODE(before.st_mode))
        with temporary.open('rb') as data:os.fsync(data.fileno())
        with base.open('rb') as data:os.fsync(data.fileno())
        # Publish after the shared base and its directory are durable.
        _sync_directory(cache);_sync_directory(directory)
        after=temporary.stat().st_blocks*512
        os.replace(temporary,index);published=True;_sync_directory(directory)
        return max(0,before.st_blocks*512-after-new_base)
    finally:
        temporary.unlink(missing_ok=True)
        if not published:
            for base in directory.glob('sharedindex.*'):
                base.unlink(missing_ok=True)
            if created_base is not None:
                with suppress(FileNotFoundError):
                    if created_base.stat().st_nlink==1:created_base.unlink()


def _restore_shared_provider_files(workspace, record, missing):
    """Link retained immutable source bytes instead of rematerializing them."""
    marker=workspace.parent/'SHARED_PROVIDER_SOURCE.json'
    provider=workspace.parent/'PROVIDER_SOURCE.json'
    if marker.is_symlink() or provider.is_symlink() or not marker.is_file() or not provider.is_file():
        return missing
    try:
        saved=json.loads(marker.read_bytes())
        original=json.loads(provider.read_bytes())
        template=Path(saved['template'])
        if (saved['source']!=record['source'] or original['source']!=record['source']
                or not template.is_absolute() or template.resolve()!=template
                or not template.is_dir()
                or json.loads((template.parent/'SOURCE.json').read_bytes())!=
                    dict(root=original['root'],source=record['source'])):
            return missing
    except (OSError,ValueError,TypeError,KeyError):
        return missing
    remaining=[]
    for name in missing:
        src,dst=template/name,workspace/name
        try:
            info=src.lstat()
            # Legacy layouts may record writable modes; their exact restore
            # remains unchanged. New shared layouts record read-only modes.
            if (src.resolve()!=src or not stat.S_ISREG(info.st_mode) or info.st_mode&0o222
                    or record.get('modes',{}).get(name)!=stat.S_IMODE(info.st_mode)):
                remaining.append(name);continue
            dst.parent.mkdir(parents=True,exist_ok=True)
            os.link(src,dst)
        except OSError:
            remaining.append(name)
    return remaining


def restore_provider_source(workspace):
    workspace = Path(workspace).resolve()
    layout = workspace.parent/'RETAINED_PROVIDER_SOURCE.json'
    if layout.is_symlink():raise ValueError('Invalid retained source marker')
    if not layout.is_file():
        return
    record = json.loads(layout.read_bytes())
    names=record['files']
    modes=record.get('modes',{})
    bindings=provider_source_blobs(workspace,record['source'])
    if any(name not in bindings or Path(name).is_absolute() or '..' in Path(name).parts
           or '\n' in name or '\r' in name or (workspace/name).resolve()!=workspace/name for name in names):
        raise ValueError('Invalid retained source path')
    if not set(modes)<=set(names) or any(type(mode) is not int or not 0<=mode<=0o7777 for mode in modes.values()):
        raise ValueError('Invalid retained source mode')
    missing = [name for name in names if not (workspace/name).exists()]
    with historical_storage_mutation(workspace):
        if missing:
            missing = _restore_shared_provider_files(workspace,record,missing)
        if missing:
            subprocess.run(['git', '--literal-pathspecs', 'restore', '--source='+record['source'],
                            '--worktree', '--ignore-skip-worktree-bits', '--pathspec-from-file=-',
                            '--pathspec-file-nul'], cwd=workspace,
                           input=b'\0'.join(map(os.fsencode, missing))+b'\0', check=True,
                           stderr=subprocess.PIPE)
            for name in missing:
                if name in modes:
                    (workspace/name).chmod(modes[name])
        if names:
            actual=subprocess.check_output(['git','hash-object','--no-filters','--stdin-paths'],cwd=workspace,
                input=os.fsencode('\n'.join(names)+'\n'),stderr=subprocess.PIPE).splitlines()
            if actual!=[bindings[name][0] for name in names]:
                raise ValueError('Retained source bytes differ; preserve workspace and marker')
            if any(stat.S_IMODE((workspace/name).stat().st_mode)!=mode for name,mode in modes.items()):
                raise ValueError('Retained source mode differs; preserve workspace and marker')
        layout.unlink()


def compact_failed_preparation_workspaces(attempt):
    """Drop only clean, reproducible source files after a failed result is ACKed.

    All scientific output, modified/untracked (including ignored) files, input
    paths and Git objects remain. A running or uncertain owner is never touched.
    """
    attempt = Path(attempt)
    lock = attempt/'WORKER_PROCESS.lock'
    layout = attempt/'FAILED_WORKSPACE_LAYOUT.json'
    try:
        if attempt.resolve() != attempt or not stat.S_ISREG(lock.lstat().st_mode):
            return 0
        with lock.open('r+b') as owner:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            state = json.loads((attempt/'WORKER_STATE.json').read_bytes())
            if state.get('state') != 'TRANSFERRED':
                return 0
            outcome = json.loads((attempt/'OUTCOME.json').read_bytes())
            if outcome.get('status') != 'PREPARATION_FAILED':
                return 0
            assignment = json.loads((attempt/'ASSIGNMENT.json').read_bytes())
            if (assignment['request']['route']['kind'] != 'preparation'
                    or (assignment['job_id'], assignment['attempt_id']) != (attempt.parent.name, attempt.name)):
                return 0
            receipt = json.loads((attempt/'PROCESS_RETURN.json').read_bytes())
            if (outcome['request_id'] != assignment['job_id']
                    or outcome['request_sha256'] != assignment['request_sha256']
                    or (receipt.get('returncode') in (None, 0) and receipt.get('signal') is None)):
                return 0
            spec = assignment['request']['preparation']
            declared = list(spec.get('outputs', [])) + list(spec.get('optional_outputs', []))
            declared += list((spec.get('materialize_inputs') or {}).values())
            declared += list(assignment.get('artifact_manifest', {}))
            declared += list(outcome.get('artifacts', {}))
            declared += [row['path'] for row in spec.get('working_input_hashes', [])]
            if spec.get('materialize_inputs') is None:
                inputs = spec.get('inputs', {})
                declared += list(inputs) if isinstance(inputs, dict) else [row['path'] for row in inputs]
            records = json.loads(layout.read_bytes()) if layout.is_file() else {}
            count = 0
            for workspace in [attempt/'workspace', *sorted((attempt/'workspaces').glob('*'))]:
                if (not workspace.is_dir() or workspace.resolve() != workspace or
                        not (workspace/'.git').is_dir()):
                    continue
                prefix = workspace.relative_to(attempt).as_posix()
                source = spec['source'] if prefix == 'workspace' else spec['workspaces'][workspace.name]['source']
                def git(*args):
                    return _maintenance_output(['git', *args], cwd=workspace,
                                                   stderr=subprocess.PIPE, timeout=30)
                head = git('rev-parse', 'HEAD').decode().strip()
                saved = records.get(prefix, {})
                if saved and saved['head'] != head:
                    continue
                # Only source files identical to the immutable base qualify.
                # Leave tracked provider changes, partial outputs and all
                # untracked files, even if Git would consider them clean.
                def blobs(revision):
                    raw = git('ls-tree', '-r', '-z', revision, '--', 'src', 'scripts',
                              'configs', 'schemas', 'references')
                    return {os.fsdecode(name): header.split()[2] for row in raw.split(b'\0') if row
                            for header, name in [row.split(b'\t',1)]
                            if header.split()[0] in (b'100644', b'100755')}
                base_blobs = blobs(source['commit'])
                current_blobs = blobs(head)
                candidates = {}
                for name, oid in base_blobs.items():
                    if current_blobs.get(name) != oid or '\n' in name or '\r' in name:
                        continue
                    rel = Path(prefix)/name
                    if any(rel.is_relative_to(Path(value)) for value in declared):
                        continue
                    path = workspace/name
                    if path.is_symlink() or not path.is_file() or path.resolve() != path:
                        continue
                    candidates[name] = oid
                if not candidates:
                    continue
                # A damaged metadata cache may be missing the only recoverable
                # Git object. Verify source availability and actual file bytes.
                names = sorted(candidates)
                oids = set(candidates.values())
                checked = _maintenance_output(['git','cat-file','--batch-check'],
                    cwd=workspace, input=b'\n'.join(sorted(oids))+b'\n',
                    stderr=subprocess.PIPE,timeout=30).splitlines()
                known = {oid for oid,row in zip(sorted(oids),checked) if not row.endswith(b' missing')}
                if len(checked) != len(oids):
                    continue
                names = [name for name in names if candidates[name] in known]
                if not names:
                    continue
                actual = _maintenance_output(['git','hash-object','--no-filters','--stdin-paths'],
                    cwd=workspace, input=os.fsencode('\n'.join(names)+'\n'),
                    stderr=subprocess.PIPE,timeout=30).splitlines()
                if len(actual) != len(names):
                    continue
                removable = [name for name,oid in zip(names,actual) if candidates[name] == oid]
                if not removable:
                    continue
                # Do not run sparse-checkout set here: it can unexpectedly
                # materialize other cones and increase the storage footprint.
                # The terminal workspace is for inspection only; record exact
                # removed paths before unlinking, and restore only those paths.
                records[prefix] = dict(saved, head=head,
                    files=sorted(set(saved.get('files', [])) | set(removable)))
                atomic_json(layout, records)
                for name in removable:
                    (workspace/name).unlink()
                count += 1
            records['_cleanup_complete'] = True
            atomic_json(layout, records)
            return count
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        return 0


def restore_failed_workspace(attempt, relative='workspace'):
    """Restore a compacted terminal workspace for inspection, not execution."""
    attempt = Path(attempt).resolve()
    workspace = attempt/relative
    if not workspace.resolve().is_relative_to(attempt) or workspace.resolve() != workspace:
        raise ValueError('Invalid retained workspace')
    with (attempt/'WORKER_PROCESS.lock').open('r+b') as owner, ExitStack() as mutations:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        mutations.enter_context(historical_storage_mutation(workspace))
        record = json.loads((attempt/'FAILED_WORKSPACE_LAYOUT.json').read_bytes())[relative]
        if subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=workspace, text=True).strip() != record['head']:
            raise ValueError('Retained workspace HEAD changed')
        if record.get('cones'):  # Layout from the earlier sparse-cone implementation.
            subprocess.run(['git', 'sparse-checkout', 'add', '--stdin'], cwd=workspace,
                input='\n'.join(record['cones'])+'\n', text=True, check=True, capture_output=True)
        missing = [name for name in record.get('files', [])
                   if not (workspace/name).exists() and not (workspace/name).is_symlink()]
        if missing:
            subprocess.run(['git','--literal-pathspecs','restore','--source='+record['head'],
                            '--worktree','--ignore-skip-worktree-bits',
                            '--pathspec-from-file=-','--pathspec-file-nul'],
                cwd=workspace, input=b'\0'.join(map(os.fsencode,missing))+b'\0',
                check=True,capture_output=True)



def _trim_finished_failure(attempt):
    layout = attempt/'FAILED_WORKSPACE_LAYOUT.json'
    try:
        if json.loads(layout.read_bytes()).get('_cleanup_complete'):
            return 0
    except FileNotFoundError:
        pass
    except (OSError, ValueError, AttributeError):
        return 0
    return compact_failed_preparation_workspaces(attempt)


def _overlaps_exclusion(path, excluded):
    return any(path.is_relative_to(root) or root.is_relative_to(path) for root in excluded)


def _cleanup_exclusions(policy):
    # Filesystem-only admission skips quota exclusions, but cleanup must still
    # respect the configured retained paths.
    identity = policy_identity(dict(policy, filesystem_only=False))
    return tuple(map(Path, (*identity.get('excluded_paths', ()), *identity.get('sealed_roots', ()))))


def _reclaim_attempt_copies(attempt, *, trim_failed=False, excluded=()):
    removed = sum(_remove_copy(path) for _, _, path in _attempt_copies(attempt/'WORKER_STATE.json')
                  if not _overlaps_exclusion(path, excluded))
    if (trim_failed and not _overlaps_exclusion(attempt, excluded)
            and ((attempt/'workspace/.git').is_dir()
                 or any(path.is_dir() for path in (attempt/'workspaces').glob('*/.git')))):
        removed += bool(_trim_finished_failure(attempt))
    return removed


def _cleanup_on_completion(policy):
    return (policy.get('cleanup_on_completion') is True
            or os.environ.get('RPE_PBS_INDEPENDENT_PREPARATION') == '1')


def _independent_worker_spool(spool):
    return (spool.name == 'worker' and spool.parent.parent.name == 'parts'
            and spool.parent.parent.parent.name == 'independent-search')


def _local_controller_layout(policy, spool, roots):
    """Resolve the explicitly configured same-host RUN and worker CAS."""
    layout = policy.get('local_controller_storage')
    if layout is None:
        return None
    try:
        run, worker, cache = (Path(layout[key]) for key in ('run', 'worker', 'artifact_cache'))
    except (KeyError, TypeError):
        return None
    if spool != worker:
        return None
    central = run/'distributed/artifacts'
    if (not all(path.is_absolute() and path.resolve() == path
                and any(path.is_relative_to(root) for root in roots)
                for path in (run, worker, cache, central))
            or not cache.is_relative_to(worker)):
        return None
    database = ledger_path(run, write=False)
    if database.resolve() != database or not database.is_file():
        return None
    return run, cache, central


def _local_preparation_received(run, assignment):
    database = ledger_path(run, write=False)
    with closing(sqlite3.connect(database.as_uri()+'?mode=ro', uri=True, timeout=1)) as db:
        return db.execute("""SELECT 1 FROM jobs WHERE job_id=? AND attempt_id=?
            AND request_sha256=? AND host_id='local' AND state='ACCEPTED'
            AND completion_sha256 IS NOT NULL""",
            (assignment['job_id'], assignment['attempt_id'], assignment['request_sha256'])).fetchone() is not None


def share_cached_copy(duplicate, original, sha):
    """Share verified immutable CAS bytes while keeping both locators readable."""
    if (not isinstance(sha, str) or not re.fullmatch(r'[0-9a-f]{64}', sha)
            or any(path.name != sha or path.parent.name != sha[:2] for path in (duplicate, original))):
        return 0
    temporary = None

    def contents(info):
        return (info.st_dev, info.st_ino, info.st_mode, info.st_uid, info.st_gid,
                info.st_size, info.st_mtime_ns)

    try:
        dest = duplicate.lstat()
        if dest.st_nlink != 1 or not stat.S_ISREG(dest.st_mode):
            return 0
        source = original.lstat()
        if (dest.st_ino == source.st_ino or dest.st_dev != source.st_dev or dest.st_mode != source.st_mode
                or dest.st_uid != source.st_uid or dest.st_gid != source.st_gid or dest.st_size != source.st_size):
            return 0
        if any(path.resolve(strict=True) != path for path in (duplicate, original)):
            return 0
        for path in (duplicate, original):
            with path.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != sha:
                    return 0
        checked_source = original.lstat()
        if contents(checked_source) != contents(source) or checked_source.st_ctime_ns != source.st_ctime_ns:
            return 0
        temporary = duplicate.with_name('.cache-share-' + uuid.uuid4().hex)
        os.link(original, temporary, follow_symlinks=False)
        # The link changes source ctime. The old destination must still be the
        # private copy whose bytes were checked before replacement.
        checked = duplicate.lstat()
        if (contents(temporary.lstat()) != contents(source) or contents(checked) != contents(dest)
                or checked.st_ctime_ns != dest.st_ctime_ns or checked.st_nlink != 1):
            return 0
        os.replace(temporary, duplicate)
        return dest.st_blocks * 512
    except (OSError, RuntimeError):
        return 0
    finally:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)


def _share_received_cache_copies(attempt, roots, excluded, *, local_layout=None):
    worker = attempt.parent.parent
    part = worker.parent
    if attempt.resolve() != attempt:
        return 0, 0
    if local_layout is not None:
        run, configured_cache, central_cache = local_layout
    elif _independent_worker_spool(worker):
        run = None
        central_cache = part/'distributed/artifacts'
    else:
        return 0, 0

    shared = reclaimed = 0
    try:
        from .rpe_preparation_artifacts import assigned_artifacts, preparation_bundle_hashes

        marker = attempt/'WORKER_STATE.json'
        if marker.is_symlink() or json.loads(marker.read_bytes()).get('state') != 'TRANSFERRED':
            return 0, 0
        assignment = json.loads((attempt/'ASSIGNMENT.json').read_bytes())
        if (assignment.get('host_id') != 'local' or
                (assignment['job_id'], assignment['attempt_id']) != (attempt.parent.name, attempt.name)
                or assignment['request']['route']['kind'] != 'preparation'):
            return 0, 0
        profile = json.loads((attempt/'WORKER_PROFILE.json').read_bytes())
        outcome = json.loads((attempt/'OUTCOME.json').read_bytes())
        if local_layout is not None:
            allowed = {configured_cache}
        else:
            from .rpe_pbs_paths import run_molecule
            allowed = {part.parent/'artifacts'}
            if len(part.parents) >= 4 and run_molecule(part.parents[2]):
                allowed.add(part.parents[3]/'cache/artifacts')
        local_cache = Path(profile['artifact_cache_directory'])
        if (local_cache not in allowed
                or not all(path.resolve() == path and any(path.is_relative_to(root) for root in roots)
                           for path in (local_cache,central_cache))
                or any(_overlaps_exclusion(path,excluded) for path in (local_cache,central_cache))
                or outcome.get('status') not in ('PREPARATION_COMPLETE', 'PREPARATION_FAILED')
                or outcome.get('request_id') != assignment['job_id']
                or outcome.get('request_sha256') != assignment['request_sha256']):
            return 0, 0
        if run is not None and not _local_preparation_received(run, assignment):
            return 0, 0
        hashes = set(assigned_artifacts(assignment).values()) | set(preparation_bundle_hashes(assignment))
        hashes.update(outcome.get('artifacts', {}).values())
        for sha in sorted(hashes):
            amount = share_cached_copy(local_cache/sha[:2]/sha, central_cache/sha[:2]/sha, sha)
            if amount:
                shared += 1
                reclaimed += amount
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ImportError, sqlite3.Error):
        pass
    return shared, reclaimed


def reclaim_transferred_attempt(policy, attempt):
    """Discard acknowledged working copies, retaining receipts and result blobs."""
    if policy is None:
        return
    roots = tuple(Path(root).resolve() for root in policy['roots'])
    if not any(attempt.is_relative_to(root) for root in roots):
        return
    at_finish = _cleanup_on_completion(policy)
    excluded = ()
    if at_finish:
        try:
            excluded = _cleanup_exclusions(policy)
        except (OSError, ValueError, KeyError, TypeError):
            return
        if any(attempt.is_relative_to(path) for path in excluded):
            return
    removed = _reclaim_attempt_copies(attempt, trim_failed=at_finish, excluded=excluded)
    if at_finish:
        spool = attempt.parent.parent
        local = _local_controller_layout(policy, spool, roots)
        _share_received_cache_copies(attempt, roots, excluded, local_layout=local)
        if local is not None or _independent_worker_spool(spool):
            share_independent_q3_copies([spool], roots, float('inf'), attempt=attempt, excluded=excluded,
                                        controller_run=local[0] if local else None)
    return removed


def _reconcile_transferred_workspaces(policy, spools):
    roots = tuple(Path(root).resolve() for root in policy['roots'])
    excluded = _cleanup_exclusions(policy)
    stop = getattr(_storage_thread, 'stop', None)
    removed = shared = reclaimed = 0
    for spool in sorted(set(map(Path, spools))):
        if spool.resolve() != spool or not any(spool.is_relative_to(root) for root in roots):
            continue
        local = _local_controller_layout(policy, spool, roots)
        for marker in spool.glob('*/*/WORKER_STATE.json'):
            if stop is not None and stop.is_set():
                return dict(status='INTERRUPTED', copied_files=removed, shared_files=shared, shared_bytes=reclaimed)
            attempt = marker.parent
            if any(attempt.is_relative_to(path) for path in excluded):
                continue
            removed += _reclaim_attempt_copies(attempt, trim_failed=True, excluded=excluded)
            files, amount = _share_received_cache_copies(attempt, roots, excluded, local_layout=local)
            shared += files
            reclaimed += amount
        if local is not None or _independent_worker_spool(spool):
            q3 = share_independent_q3_copies([spool], roots, float('inf'), excluded=excluded,
                                            controller_run=local[0] if local else None)
            shared += q3['files']
            reclaimed += q3['bytes']
    return dict(status='CHECKED', copied_files=removed, shared_files=shared, shared_bytes=reclaimed)


def reconcile_transferred_workspaces(policy, spools):
    """Catch acknowledged copies left by interruption, without measuring usage."""
    lock = storage_exclusion_file(policy).with_name('STORAGE_COPY_RECLAIM.lock')
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a+b') as owner:
        try:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return dict(status='CLEANUP_ALREADY_RUNNING')
        return _reconcile_transferred_workspaces(policy, spools)


def pending_pbs_completions(spool):
    """Inventory completed attempts whose worker session has not recorded an ACK."""
    candidates = []
    for marker in Path(spool).glob('*/*/WORKER_STATE.json'):
        try:
            state = json.loads(marker.read_bytes())
            if state['state'] == 'COMPLETED_PENDING_TRANSFER':
                candidates.append(dict(job_id=marker.parent.parent.name, attempt_id=marker.parent.name))
        except (OSError, KeyError, ValueError):
            continue
    return candidates


def acknowledge_pbs_completions(profile, spool, receipts):
    """Retire exactly the completion bytes already stored by the controller."""
    from .rpe_q3_worker import digest, event, result_bundle, safe_id, save_state

    spool = Path(spool)
    policy = profile.get('storage_limit')
    lock = spool/'WORKER.lock'
    if (not policy or not spool.is_dir() or spool.resolve() != spool
            or spool.stat().st_uid != os.getuid() or not lock.is_file() or lock.is_symlink()
            or not any(spool.is_relative_to(Path(root).resolve()) for root in policy['roots'])):
        return dict(acknowledged=0, reason='PBS_SPOOL_UNAVAILABLE')
    worker_profile = dict(profile, work_dir=str(spool))
    acknowledged = mismatch = deferred = 0
    with lock.open('rb') as worker_lock:
        try:
            fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return dict(acknowledged=0, reason='PBS_WORKER_OWNS_SPOOL')
        for receipt in receipts:
            try:
                job, attempt_id = (safe_id(receipt[key]) for key in ('job_id', 'attempt_id'))
                attempt = spool/job/attempt_id
                if attempt.resolve() != attempt or not attempt.is_dir():
                    raise ValueError('Unexpected PBS attempt path')
                paths = [attempt/name for name in ('ASSIGNMENT.json', 'WORKER_STATE.json', 'WORKER_PROCESS.lock')]
                if any(path.is_symlink() for path in paths):
                    raise ValueError('Unexpected PBS attempt metadata path')
                assignment = json.loads(paths[0].read_bytes())
                state = json.loads(paths[1].read_bytes())['state']
                request_sha = receipt['request_sha256']
                identity = (assignment.get('host_id', profile['host_id']), assignment['job_id'],
                            assignment['attempt_id'], assignment['request_sha256'])
                if identity != (profile['host_id'], job, attempt_id, request_sha):
                    raise ValueError('PBS attempt owner differs from central receipt')
                if state != 'COMPLETED_PENDING_TRANSFER':
                    continue
                with paths[2].open('rb') as execution_lock:
                    fcntl.flock(execution_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    completion_sha = receipt['completion_sha256']
                    if digest(assignment['request']) != request_sha or digest(result_bundle(attempt)) != completion_sha:
                        raise ValueError('PBS request or completion digest differs')
                    save_state(attempt, 'TRANSFERRED', via='PBS_HARVEST_ACK_RECOVERY',
                               request_sha256=request_sha, completion_sha256=completion_sha)
                    acknowledged += 1
                event(worker_profile, 'TRANSFER_ACK', job_id=job, attempt_id=attempt_id,
                      via='PBS_HARVEST_ACK_RECOVERY')
                reclaim_transferred_attempt(policy, attempt)
            except (KeyError, ValueError, TypeError):
                mismatch += 1
            except OSError:
                deferred += 1
    return dict(acknowledged=acknowledged, mismatch=mismatch, deferred=deferred)


class TerminalCopyLedger:
    """Delta estimates of currently reclaimable terminal copies, not quota proof.

    Each successful removal retires its estimate. Root changes invalidate it;
    a later full policy measurement remains authoritative even for unchanged
    directories (nested changes and hardlinks can affect actual disk use).
    """
    def __init__(self):
        self.entries={}
        self.lock=threading.Lock()

    @staticmethod
    def signature(path):
        try:info=Path(path).lstat()
        except OSError:return None
        return (info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns,info.st_nlink)

    def retain(self,paths):
        paths=set(map(str,paths))
        with self.lock:
            self.entries={name:value for name,value in self.entries.items() if name in paths}

    def retire(self,path):
        with self.lock:self.entries.pop(str(path),None)

    def sizes(self,paths,timeout):
        signatures={name:self.signature(name) for name in paths}
        with self.lock:
            result={name:self.entries[name][1] for name in paths if signatures[name] is not None
                    and name in self.entries and self.entries[name][0]==signatures[name]}
        missing=[name for name in paths if name not in result and signatures[name] is not None]
        if missing:
            command = ['du','--summarize','--block-size=1','--count-links','--',*missing]
            try:
                raw=_du_output(command, text=True,stderr=subprocess.PIPE,timeout=timeout)
            except subprocess.CalledProcessError as error:
                # Normal candidate cleanup may remove a path while this
                # advisory sizing pass is reading it. Keep only the measured
                # estimates and allow the other verified copies to be retired.
                errors = (error.stderr or '').splitlines()
                if error.returncode != 1 or not errors or not all(
                        'No such file or directory' in line for line in errors):
                    raise
                raw = error.output or ''
            measured={name:int(size) for size,name in (line.split('\t',1) for line in raw.splitlines())}
            result.update(measured)
            with self.lock:
                for name,size in measured.items():
                    signature=signatures.get(name)
                    if signature is not None and self.signature(name)==signature:
                        self.entries[name]=(signature,size)
        return result


_TERMINAL_COPY_LEDGER=TerminalCopyLedger()


def _reclaim(spools, roots, used, target, *, du_timeout=10, excluded_paths=(), remeasure=True, ledger=None):
    if used <= target:
        return used, 0
    excluded = tuple(map(Path, excluded_paths))
    copies = sorted(item for item in _acknowledged_copies(spools, roots)
                    if not _overlaps_exclusion(item[2], excluded))
    ledger=_TERMINAL_COPY_LEDGER if ledger is None else ledger
    ledger.retain(path for _,_,path in copies)
    removed = 0
    # Batch sizes are only a cleanup work estimate. Re-measure once at the
    # end, never use the estimate as an admission sample.
    initial = used
    for offset in range(0, len(copies), 32):
        if storage_stopping():
            return used, removed
        paths = [str(path) for _, _, path in copies[offset:offset+32]]
        sizes=ledger.sizes(paths,du_timeout)
        remaining = used
        for filename in paths:
            if storage_stopping():
                return max(0,remaining), removed
            if _remove_copy(Path(filename)):
                ledger.retire(filename)
                removed += 1
                remaining -= sizes.get(filename, 0)
                if remaining <= target:
                    break
        used = max(0, remaining)
        if used <= target:
            break
    if used > target:
        monitored = [Path(root).resolve() for root in roots]
        compacted = 0
        for spool in sorted({Path(path).resolve() for path in spools}):
            if not any(spool.is_relative_to(root) for root in monitored):
                continue
            # Only preparation attempts with a retained Git workspace can
            # reclaim source files. Ordinary Q3 and prelaunch failures have
            # no such directory, so do not open their receipts at all.
            attempts = {path.parent.parent for path in spool.glob('*/*/workspace/.git') if path.is_dir()}
            attempts.update(path.parent.parent.parent for path in spool.glob('*/*/workspaces/*/.git') if path.is_dir())
            for attempt in sorted(attempts):
                if storage_stopping():
                    return used, removed
                if not _overlaps_exclusion(attempt, excluded) and _trim_finished_failure(attempt):
                    compacted += 1
                    removed += 1
                    if compacted >= 8:
                        break
            if compacted >= 8:
                break
    if removed and remeasure:
        used = _used_bytes(roots, timeout=du_timeout, excluded_paths=excluded_paths)
    return (used if removed else initial), removed


def _share_transferred_git_packs(spools, roots, bytes_needed, *, excluded=()):
    """Share byte-identical immutable Git packs in acknowledged workspaces."""
    monitored = [Path(root).resolve() for root in roots]
    reclaimed = 0
    for spool in sorted({Path(path).resolve() for path in spools}):
        if not any(spool.is_relative_to(root) for root in monitored):
            continue
        for marker in spool.glob('*/*/WORKER_STATE.json'):
            if reclaimed >= bytes_needed or storage_stopping():
                return reclaimed
            attempt = marker.parent
            if (marker.resolve() != marker or _overlaps_exclusion(attempt, excluded)
                    or not (attempt/'workspaces').is_dir()):
                continue
            lock = attempt/'WORKER_PROCESS.lock'
            try:
                if not stat.S_ISREG(lock.lstat().st_mode):
                    continue
                with lock.open('r+b') as process_lock:
                    fcntl.flock(process_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    if json.loads(marker.read_bytes()).get('state') != 'TRANSFERRED':
                        continue
                    reclaimed += _share_attempt_git_packs(attempt)
            except (OSError, ValueError):
                continue
    return reclaimed


def _share_attempt_git_packs(attempt):
    copies = sorted(attempt.glob('workspaces/*/.git/objects/pack/pack-*'))
    original = attempt/'workspace/.git/objects/pack'
    reclaimed = 0
    for path in copies:
        if storage_stopping():
            return reclaimed
        source = original/path.name
        if (not re.fullmatch(r'pack-[a-f0-9]{40,64}\.(pack|idx)', path.name)
                or source.resolve() != source or path.resolve() != path):
            continue
        try:
            left, right = source.lstat(), path.lstat()
        except FileNotFoundError:
            continue
        if (not stat.S_ISREG(left.st_mode) or left.st_mode != right.st_mode
                or left.st_mode & 0o222 or left.st_size != right.st_size
                or left.st_dev != right.st_dev or left.st_ino == right.st_ino
                or (left.st_uid, left.st_gid) != (right.st_uid, right.st_gid)):
            continue
        with source.open('rb') as a, path.open('rb') as b:
            if hashlib.file_digest(a, 'sha256').digest() != hashlib.file_digest(b, 'sha256').digest():
                continue
        temporary = path.with_name('.shared-'+path.name)
        os.link(source, temporary)
        try:
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        if right.st_nlink == 1:
            reclaimed += right.st_blocks * 512
    return reclaimed


def _packed_objects(directory):
    objects = set()
    for index in sorted(directory.glob('*.idx')):
        with index.open('rb') as stream:
            output = _maintenance_output(['git', 'show-index'], stdin=stream, timeout=30)
        objects.update(line.split()[1] for line in output.splitlines())
    return objects


def _abandoned_pack_candidates(directory):
    clock = None
    for path in directory.glob('tmp_pack_*'):
        if not re.fullmatch(r'tmp_pack_[A-Za-z0-9]+', path.name):
            continue
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        if not (stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_uid == os.getuid()):
            continue
        if clock is None:
            clock = filesystem_clock(directory)
            if clock is None:
                return
        if info.st_dev == clock[0] and clock[1] - info.st_mtime_ns > GIT_TEMP_PACK_MIN_AGE * 10**9:
            yield path, info


def _reclaim_abandoned_packs(directory):
    """Drop unindexed files left by interrupted Git imports under the import lock."""
    candidates = dict(_abandoned_pack_candidates(directory))
    if not candidates:
        return 0
    proc = Path('/proc')
    if not (proc/'self/fd').is_dir():
        return 0
    open_paths = set()
    for process in proc.iterdir():
        try:
            if not process.name.isdigit() or process.stat().st_uid != os.getuid():
                continue
            for descriptor in (process/'fd').iterdir():
                try:
                    path = descriptor.readlink()
                except FileNotFoundError:
                    continue
                if path in candidates:
                    open_paths.add(path)
        except FileNotFoundError:
            continue  # Process exited during the scan.
        except PermissionError:
            # Unrelated protected processes do not write Git temporary
            # packs. An unreadable Git process leaves this cache unchanged.
            if (process/'comm').read_text().strip().startswith(('git', 'index-pack')):
                return 0
    reclaimed = 0
    for path, info in candidates.items():
        if path in open_paths:
            continue
        current = path.lstat()
        if (current.st_dev, current.st_ino, current.st_mtime_ns, current.st_size, current.st_nlink) == (
                info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size, info.st_nlink):
            path.unlink()
            reclaimed += info.st_blocks * 512
    return reclaimed


def _compact_metadata_packs(policy, spools, pbs_runs):
    """Reclaim temporary files and compact an idle worker's derived Git store."""
    roots = [Path(root).resolve() for root in policy['roots']]
    scratch_root = Path(policy['sample_path']).resolve().parent
    if any(scratch_root.is_relative_to(root) for root in roots):
        return 0, 0
    spools = set(spools)
    if pbs_runs:
        spools.update(str(spool) for spool in Path(pbs_runs).glob('*/independent-search/parts/*/worker'))
        spools.update(str(spool) for spool in Path(pbs_runs).glob('*/workers/*')
                      if (spool/'WORKER.lock').is_file())
    candidates = {}
    for spool_name in spools:
        spool = Path(spool_name).resolve()
        pool = spool.parent/'preparation-metadata-cache'
        for repository in pool.glob('*/objects.git'):
            if repository.resolve() == repository and any(repository.is_relative_to(root) for root in roots):
                candidates.setdefault(repository, [spool])
    if pbs_runs:
        shared = Path(pbs_runs).resolve()/'preparation-metadata-cache'
        for repository in shared.glob('*/objects.git'):
            if repository.resolve() == repository and any(repository.is_relative_to(root) for root in roots):
                candidates[repository] = sorted({Path(name).resolve() for name in spools})
    packed = []
    for repository, owners in candidates.items():
        directory = repository/'objects/pack'
        if directory.resolve() != directory:
            continue
        packs = list(directory.glob('*.pack'))
        indexed = sum(p.stat().st_blocks * 512 for p in packs) if len(packs) >= 8 else 0
        temporary = sum(info.st_blocks * 512 for _, info in _abandoned_pack_candidates(directory))
        if temporary or indexed >= 256 * 1024**2:
            packed.append((temporary, indexed, directory, owners))
    for temporary, indexed, directory, owners in sorted(packed, reverse=True):
        try:
            with ExitStack() as stack:
                for spool in owners:
                    worker_lock = stack.enter_context((spool/'WORKER.lock').open('rb'))
                    fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    if any(json.loads(marker.read_bytes()).get('state') in
                           ('ASSIGNED', 'STARTING', 'RUNNING', 'COMPLETED_PENDING_TRANSFER')
                           for marker in spool.glob('*/*/WORKER_STATE.json')):
                        raise BlockingIOError('Active worker attempts still own inputs')
                import_lock = stack.enter_context((directory.parents[2]/'IMPORT.lock').open('rb'))
                fcntl.flock(import_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                abandoned = _reclaim_abandoned_packs(directory) if temporary else 0
                if abandoned:
                    return 0, abandoned
                if indexed >= 256 * 1024**2:
                    compacted = _compact_pack_directory(directory, scratch_root)
                    if compacted:
                        return compacted, 0
        except (OSError, ValueError, subprocess.SubprocessError):
            continue
    return 0, 0


def _pack_git_environment():
    env={k:v for k,v in os.environ.items() if k not in ('GIT_DIR','GIT_COMMON_DIR','GIT_WORK_TREE',
        'GIT_INDEX_FILE','GIT_OBJECT_DIRECTORY','GIT_ALTERNATE_OBJECT_DIRECTORIES')}
    env.update(GIT_NO_REPLACE_OBJECTS='1',GIT_NO_LAZY_FETCH='1')
    return env


def _compact_pack_directory(directory, scratch_root, *, allow_publish_replace=False, diagnostics=None, live=False,
                            publish_lock=None):
    entries = list(directory.iterdir())
    if any(path.resolve() != path or not path.is_file() or path.suffix not in ('.pack', '.idx', '.rev')
           for path in entries):
        return 0
    if any(not path.with_suffix('.idx' if path.suffix=='.pack' else '.pack').is_file()
           for path in entries if path.suffix in ('.pack','.idx')):
        return 0
    reverse_indexes = [path for path in entries if path.suffix == '.rev']
    if any(not path.with_suffix('.pack').is_file() or not path.with_suffix('.idx').is_file()
           for path in reverse_indexes):
        return 0
    for path in reverse_indexes:
        _maintenance_output(['git', '-C', str(directory.parent.parent), 'index-pack', '--verify', '--rev-index',
                        str(path.with_suffix('.pack'))], stderr=subprocess.PIPE, timeout=60,env=_pack_git_environment())
    if directory.stat().st_dev != scratch_root.stat().st_dev:
        return 0
    original_stats = {path.name:path.lstat() for path in entries}
    before = sum(info.st_blocks * 512 for info in original_stats.values())
    if shutil.disk_usage(scratch_root).free < before:
        return 0
    originals = _packed_objects(directory)
    if not originals:
        return 0
    repo = directory.parent.parent
    with tempfile.TemporaryDirectory(prefix='rpe-cache-compact-', dir=scratch_root) as temp:
        scratch = Path(temp)/'objects'
        stage = scratch/'pack'
        stage.mkdir(parents=True, mode=directory.stat().st_mode & 0o777)
        env = dict(_pack_git_environment(), GIT_OBJECT_DIRECTORY=str(scratch),
                   GIT_ALTERNATE_OBJECT_DIRECTORIES=str(repo/'objects'))
        git = ['git', '-C', str(repo)]
        name = _maintenance_output([*git, '-c', 'pack.threads=2', 'pack-objects',
                                        str(stage/'pack')],
            input=b'\n'.join(sorted(originals)) + b'\n',
            env=env, stderr=subprocess.PIPE, timeout=180).decode().strip()
        _maintenance_output([*git, 'index-pack', '--verify', str(stage/f'pack-{name}.pack')],
                           stderr=subprocess.PIPE, timeout=60,env=_pack_git_environment())
        if _packed_objects(stage) != originals:
            raise ValueError('Compacted metadata pack has a different object set')
        after = sum(path.stat().st_blocks * 512 for path in stage.iterdir())
        if after > before or after == before and not live:
            if diagnostics is not None:
                diagnostics['no_savings']=True
            return 0
        if storage_stopping():
            return 0
        try:
            exchanged = False if live else _exchange_pack_directories(stage, directory)
        except OSError as error:
            if not allow_publish_replace or error.errno not in (errno.EINVAL,errno.ENOTSUP,errno.EOPNOTSUPP,errno.EXDEV,errno.ENOSYS):
                raise
            exchanged = False
        if exchanged:
            return before-after
        if not allow_publish_replace:
            return 0
        # Some PBS shared filesystems do not support RENAME_EXCHANGE.
        # With the ended owner and IMPORT lock held, publish the verified
        # union before retiring ANY old pack. An interrupted publication
        # leaves the old objects or the verified new union, never a gap.
        if publish_lock is not None:
            for path in stage.iterdir():
                with path.open('rb') as data:os.fsync(data.fileno())
        with ExitStack() as ownership:
            if publish_lock is not None:
                owner=ownership.enter_context(publish_lock.open('r+b'))
                fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
                # The import lock is intentionally acquired only here. An
                # additive import during staging invalidates the snapshot;
                # no old pack is removed by that unsuccessful pass.
                if not os.path.samestat(os.fstat(owner.fileno()),publish_lock.lstat()):
                    return 0
            return _publish_compacted_pack_set(stage,directory,original_stats,staged_synced=publish_lock is not None)


def _publish_compacted_pack_set(stage,directory,original_stats,*,staged_synced=False):
    def identity(info):
        return (info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_mode)
    existing={p.name:p.lstat() for p in directory.iterdir()}
    if (set(existing)!=set(original_stats)
            or any(identity(existing[name])!=identity(info) for name,info in original_stats.items())):
        return 0
    new=sorted(stage.iterdir(),key=lambda p:(p.suffix!='.pack',p.name))
    new_names={p.name for p in new}
    for path in new:
        destination=directory/path.name
        if not staged_synced:
            with path.open('rb') as data:os.fsync(data.fileno())
        try:
            os.link(path,destination)
        except FileExistsError:
            if destination.is_symlink() or not destination.is_file():
                raise ValueError('Unexpected replacement Git pack')
            # Protected keep/hardlinked pack components are staged as the
            # exact original inode, not as a second copy to hash repeatedly.
            if not path.samefile(destination):
                with path.open('rb') as a,destination.open('rb') as b:
                    if hashlib.file_digest(a,'sha256').digest()!=hashlib.file_digest(b,'sha256').digest():
                        raise ValueError('Existing replacement Git pack differs')
    _sync_directory(directory)
    # Detect a changed old pack or import before deleting anything. A new
    # valid union may stay behind on a failed attempt, which is safe.
    now={p.name:p.lstat() for p in directory.iterdir()}
    if (set(now)!=set(original_stats)|new_names
            or any(identity(now[name])!=identity(info) for name,info in original_stats.items())):
        return 0
    for name in sorted(set(original_stats)-new_names,key=lambda name:(name.endswith('.pack'),name)):
        (directory/name).unlink()
    _sync_directory(directory)
    after=sum(p.stat().st_blocks*512 for p in directory.iterdir())
    before=sum(info.st_blocks*512 for info in original_stats.values())
    return max(0,before-after)


def _exchange_pack_directories(left, right):
    rename = getattr(ctypes.CDLL(None, use_errno=True), 'renameat2', None)
    if rename is None:
        return False
    if rename(-100, os.fsencode(left), -100, os.fsencode(right), 2) != 0:
        raise OSError(ctypes.get_errno(), 'Cannot atomically exchange metadata packs')
    return True


def filesystem_free_by_root(roots):
    free = {}
    for name in roots:
        root = Path(name)
        while not root.exists():
            if root.parent == root:
                raise OSError('Cannot check free space for ' + name)
            root = root.parent
        free[name] = shutil.disk_usage(root).free
    return free


def filesystem_only_report(identity, sample, *, measurement_only, cache_only):
    """Check physical headroom while the per-run ceiling is suspended."""
    result = dict(filesystem_only=True, limit_bytes=None, used_bytes=None, filesystem_free_bytes=None,
                  filesystem_min_free_bytes=identity['limit_bytes']//10,
                  accepting_new_jobs=False, reclaim_pending=False,
                  reason='STORAGE_MEASUREMENT_PENDING' if cache_only else 'STORAGE_USAGE_UNAVAILABLE')
    if cache_only:
        try:
            saved = json.loads(sample.read_bytes())
            if (saved['policy'] == identity
                    and 0 <= time.time()-saved['sampled_epoch'] < SAMPLE_SECONDS):
                return saved['report']
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return result
    started = time.monotonic()
    try:
        free = filesystem_free_by_root(identity['roots'])
        low = [root for root, amount in free.items() if amount < result['filesystem_min_free_bytes']]
        result.update(filesystem_free_bytes=min(free.values()), filesystem_low_space_roots=low,
                      accepting_new_jobs=not low, reason='FILESYSTEM_SPACE_LOW' if low else None)
    except (OSError, ValueError) as error:
        result['measurement_error'] = type(error).__name__
    result['measurement_seconds'] = time.monotonic()-started
    clock = stamp()
    receipt = dict(policy=identity, sampled_epoch=clock['epoch'], report=result)
    if measurement_only:
        result.update(admission_sample=True, root_subtotals={})
        receipt['sample_clock'] = clock
    try:
        atomic_json(sample, receipt)
    except OSError as error:
        if error.errno not in (errno.ENOSPC, errno.EDQUOT):
            raise
        result.update(accepting_new_jobs=False, persist_error=type(error).__name__)
        if result['reason'] is None:
            result['reason'] = 'STORAGE_USAGE_UNAVAILABLE'
    return result


def recover_allocation_storage_sample(policy, sample, data, prior, lease, *, failed):
    """Keep admitting from a bounded estimate while a real scan recovers."""
    if policy.get('filesystem_only') or not prior.get('report', {}).get('admission_sample'):
        return None
    age = local_storage_sample_age(prior)
    if age is None:
        return None
    if failed:
        report = data['report']
        sweep = report.get('measurement_timeout_seconds', report.get('measurement_seconds'))
        # Include the timed-out sweep and a bounded interval for its rescan.
        recovering_until = 2 * lease
    else:
        try:
            active = json.loads(sample.with_name('STORAGE_SAMPLE_IN_PROGRESS.json').read_bytes())
            if active['policy'] != data['policy'] or active['started_epoch'] < data['sampled_epoch']:
                return None
            sweep = active.get('sweep_timeout_seconds', active.get('timeout_seconds'))
            if type(sweep) not in (int, float) or not 0 <= time.time()-active['started_epoch'] < sweep:
                return None
        except (OSError, ValueError, KeyError, TypeError):
            return None
        recovering_until = lease
    if type(sweep) not in (int, float) or not 0 < sweep <= INDEPENDENT_SWEEP_MAX_SECONDS:
        return None
    estimate = reusable_low_water_sample(policy, prior['report'], age, max_age=recovering_until+sweep,
                                         sampled_epoch=prior['sampled_epoch'], recovering_measurement=True)
    return dict(estimate, measurement_recovery_reuse=True) if estimate is not None else None


def allocation_storage_report(policy, sample, *, max_age=30, fingerprint=None, stale_hold=False):
    """Read only the one allocation sampler, with bounded low-water reuse."""
    limit = None if policy.get('filesystem_only') is True else policy['limit_bytes']
    unavailable = dict(limit_bytes=limit, used_bytes=None,
                       accepting_new_jobs=False, reason='STORAGE_USAGE_UNAVAILABLE')
    try:
        sample = Path(sample)
        data = json.loads(sample.read_bytes())
        identity = (fingerprint or policy_identity)(policy)
        if data['policy'] != identity:
            return unavailable
        report = data['report']
        epoch = data['sampled_epoch']
        age=local_storage_sample_age(data)
        if age is None:return unavailable
        lease = data.get('independent_low_water_seconds', 0)
        if type(lease) is int and 0 < lease <= INDEPENDENT_LOW_WATER_SECONDS:
            failed = report.get('reason') == 'STORAGE_USAGE_UNAVAILABLE'
            timed_out = report.get('measurement_error') in ('TimeoutExpired', 'TimeoutError', 'StorageChildExitPending')
            prior = (data.get('last_good') if timed_out and not report.get('persist_error') else None) if failed else data
            if (isinstance(prior, dict) and prior.get('policy') == identity
                    and prior.get('report', {}).get('accepting_new_jobs') is True
                    and (age > max_age or prior is not data)):
                prior_age=local_storage_sample_age(prior)
                estimate=(reusable_low_water_sample(policy,prior['report'],prior_age,
                    max_age=lease,sampled_epoch=prior['sampled_epoch']) if prior_age is not None else None)
                if estimate is not None:
                    return estimate
                recovery_estimate = recover_allocation_storage_sample(policy, sample, data, prior, lease, failed=failed)
                if recovery_estimate is not None:
                    return recovery_estimate
                if prior is not data or (type(used := prior['report'].get('used_bytes')) is int
                        and used <= reclaim_watermarks(policy['limit_bytes'],proactive=True,policy=policy)[1]):
                    return unavailable
        if 0 <= age <= max_age:
            if not historical_sample_fresh(report,age,epoch):
                return unavailable
            return report
        # The first full sweep after switching sessions need not block
        # intake when a same-boot, positive previous sample still has ample
        # headroom. The sampler marks the actual sweep, not just an intention;
        # neither the sample's age nor the cleanup thresholds are renewed.
        if (type(lease) is int and 0 < lease <= INDEPENDENT_LOW_WATER_SECONDS
                and max_age < age < lease and report.get('accepting_new_jobs') is True
                and policy.get('filesystem_only') is not True):
            try:
                active = json.loads(sample.with_name('STORAGE_SAMPLE_IN_PROGRESS.json').read_bytes())
                started, timeout = active['started_epoch'], active['timeout_seconds']
                if (active['policy'] == identity and active.get('initial_sampled_epoch') == epoch
                        and type(timeout) is int and 0 < timeout <= 600
                        and epoch <= started and 0 <= time.time()-started <= timeout):
                    estimate = reusable_low_water_sample(policy,report,age,max_age=lease,initial_scan=True,sampled_epoch=epoch)
                    if estimate is not None:
                        return dict(estimate,initial_scan_reuse=True)
            except (OSError,ValueError,KeyError,TypeError):
                pass
        used = report.get('used_bytes')
        measured = report.get('measurement_seconds')
        if age > max_age and report.get('independent_reserve_lease') is True and report.get('accepting_new_jobs') is True:
            return unavailable
        if (0 <= age <= max_age+600 and type(used) is int and 0 <= used <= policy['limit_bytes']*95//100
                and report.get('accepting_new_jobs') is True and type(measured) in (int,float)
                and 0 <= measured <= 600 and historical_sample_fresh(report, age, epoch)):
            active = json.loads(sample.with_name('STORAGE_SAMPLE_IN_PROGRESS.json').read_bytes())
            started = active['started_epoch']
            timeout = active.get('timeout_seconds', 150)
            if (type(timeout) is int and 0 < timeout <= 600 and active['policy'] == identity
                    and epoch <= started <= epoch+max_age and 0 <= time.time()-started <= timeout):
                roots = policy['roots']
                if isinstance(roots,dict):
                    roots = roots.values()
                existing = [Path(root) for root in roots if Path(root).exists()]
                if existing and all(shutil.disk_usage(root).free >= report.get('filesystem_min_free_bytes',policy['limit_bytes']//10)
                                    for root in existing):
                    return dict(report, measurement_in_progress=True, measurement_age_seconds=age)
        if ((stale_hold or type(lease) is int and 0 < lease <= INDEPENDENT_LOW_WATER_SECONDS)
                and max_age < age <= max_age+1200 and report.get('accepting_new_jobs') is False
                and report.get('reason') in ('STORAGE_LIMIT_REACHED','FILESYSTEM_SPACE_LOW') and type(used) is int):
            return dict(report,measurement_stale=True)
    except (OSError,ValueError,KeyError,TypeError):
        pass
    return unavailable


def parent_compute_storage_report(policy, *, for_admission=True):
    """Use the parent sample only for callers that need a storage reading."""
    if for_admission and policy.get('admission_without_storage') is True:
        return None
    return allocation_storage_report(policy, policy['parent_compute_sample'])


def report(policy, *, spools=(), pbs_runs=None, prefix_cache=None, cache_directories=(),
           refresh=False, compact_metadata=False, proactive=False, du_timeout=10, measurement_only=False,
           cache_only=False, nonblocking=False, joint_history=False):
    """Report intake state and reclaim copies independently of the hard limit."""
    if policy is None or policy.get('admission_without_storage') is True and not measurement_only:
        return None
    if policy.get('parent_compute_sample'):
        return parent_compute_storage_report(policy, for_admission=not measurement_only)
    limit, roots = policy['limit_bytes'], policy['roots']
    sample = Path(policy['sample_path'])
    if (type(limit) is not int or limit <= 0 or not roots
            or not isinstance(roots, list) or any(not Path(p).is_absolute() for p in roots)
            or not sample.is_absolute()):
        raise ValueError('Worker storage requires a positive byte limit and absolute paths')
    identity = policy_identity(policy)
    if identity.get('filesystem_only'):
        return filesystem_only_report(identity, sample, measurement_only=measurement_only, cache_only=cache_only)
    excluded_paths = identity.get('excluded_paths', ())
    start, target = reclaim_watermarks(limit, proactive=proactive, policy=identity)
    caches = list(dict.fromkeys([*([prefix_cache] if prefix_cache else []), *cache_directories]))
    if pbs_runs:
        caches.extend(str(path) for path in Path(pbs_runs).glob('*/independent-search/parts/dp-cache')
                      if str(path) not in caches)
    cleanup = dict(spools=list(spools), pbs_runs=pbs_runs, prefix_caches=caches)

    def recent(*,while_measuring=False):
        if refresh and not while_measuring:
            return None
        try:
            saved = json.loads(sample.read_bytes())
            if saved['policy'] == identity and 0 <= time.time() - saved['sampled_epoch'] < STALE_LOW_WATER_SECONDS:
                report = saved['report']
                if 'filesystem_free_bytes' not in report or bool(report.get('admission_sample')) != measurement_only:
                    return None
                same_watermarks = (
                    report.get('reclaim_start_bytes'), report.get('reclaim_target_bytes')
                ) == (start, target)
                if proactive and not same_watermarks:
                    return None
                age=time.time()-saved['sampled_epoch']
                if age>=SAMPLE_SECONDS:
                    return reusable_low_water_sample(policy,report,age) if while_measuring or cache_only else None
                if (report['used_bytes'] is None or report['used_bytes'] < start
                        or (same_watermarks and saved.get('cleanup') == cleanup)):
                    if while_measuring:
                        # A valid measured age is never refreshed just because
                        # another sampler holds the lock.
                        report=dict(report,measurement_in_progress=True,
                                    measurement_age_seconds=max(0,time.time()-saved['sampled_epoch']))
                    # Physical free space can shrink even during a fresh
                    # logical quota sample. Keep that existing hard boundary.
                    existing=[Path(root) for root in roots if Path(root).exists()]
                    if existing:
                        free=min(shutil.disk_usage(root).free for root in existing)
                        report=dict(report,filesystem_free_bytes=free)
                        if free<report.get('filesystem_min_free_bytes',0):
                            report.update(accepting_new_jobs=False,reason='FILESYSTEM_SPACE_LOW')
                    return report
        except (OSError, KeyError, TypeError, ValueError):
            pass
        return None

    try:
        cached = recent()
        if cached is not None:
            return cached
        if cache_only:
            return dict(limit_bytes=limit,used_bytes=None,accepting_new_jobs=False,
                        reason='STORAGE_MEASUREMENT_PENDING')
        sample.parent.mkdir(parents=True, exist_ok=True)
        compacted = abandoned = 0
        if compact_metadata and not measurement_only:
            observation = report(policy, spools=spools, pbs_runs=pbs_runs,
                                 cache_directories=caches, refresh=refresh, proactive=proactive,
                                 du_timeout=du_timeout,nonblocking=nonblocking)
            if observation.get('reclaim_pending'):
                compacted, abandoned = _compact_metadata_packs(policy, spools, pbs_runs)
            if not (compacted or abandoned):
                return observation
            refresh = True
        with sample.with_suffix('.lock').open('a+b') as lock, ExitStack() as child_scope:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0))
            except BlockingIOError:
                cached=recent(while_measuring=True)
                return cached if cached is not None else dict(limit_bytes=limit,used_bytes=None,
                        accepting_new_jobs=False,reason='STORAGE_MEASUREMENT_PENDING')
            child_scope.enter_context(storage_child_locks(lock))
            cached = recent()
            if cached is not None:
                return cached
            started = time.monotonic()
            observations = {}
            try:
                if measurement_only:
                    used, upper_bound = measure_compute_storage(policy, identity, sample, timeout=du_timeout,
                        observations=observations, reclaim_start=start, joint_history=joint_history)
                else:
                    used = policy_used_bytes(policy,roots,timeout=du_timeout,excluded_paths=excluded_paths)
                    upper_bound = False
                before, reclaimed, pack_bytes = used, 0, 0
                cleanup_due = used >= start and not _cleanup_on_completion(policy)
                cleanup_error = None
                evicted = 0
                try:
                    if cleanup_due and not measurement_only and (spools or pbs_runs):
                        candidates = list(spools)
                        if pbs_runs:
                            candidates.extend(Path(pbs_runs).glob('*/workers/*'))
                            candidates.extend(Path(pbs_runs).glob('*/independent-search/parts/*/worker'))
                        # Leave room for new attempts before the next cleanup pass.
                        used, reclaimed = _reclaim(candidates, roots, used, target, du_timeout=du_timeout, excluded_paths=excluded_paths, remeasure=False)
                    if cleanup_due and not measurement_only and used > target and (spools or pbs_runs):
                        pack_bytes = _share_transferred_git_packs(candidates, roots, used-target,
                                                                  excluded=tuple(map(Path, excluded_paths)))
                        used = max(0, used-pack_bytes)
                    if cleanup_due and not measurement_only and used > target:
                        for path in caches:
                            cache = Path(path).resolve()
                            if cache.is_dir() and any(cache.is_relative_to(Path(root).resolve()) for root in roots):
                                cache_size = _used_bytes([str(cache)], timeout=du_timeout)
                                store = PrefixStore(cache)
                                evicted += store.reclaim(cache_size - (used-target))
                                used = max(0, used-store.last_evicted_bytes)
                                if used <= target:
                                    break
                    if reclaimed or pack_bytes or evicted:
                        used = policy_used_bytes(policy,roots,timeout=du_timeout,excluded_paths=excluded_paths)
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    # A cleanup failure does not imply an unavailable capacity
                    # measurement. Remeasure because partial cleanup can leave
                    # temporary copies; never offer based on an unsafe estimate.
                    cleanup_error = type(error).__name__ + ': ' + str(error)
                    used = policy_used_bytes(policy,roots,timeout=du_timeout,excluded_paths=excluded_paths)
                filesystem_free = filesystem_free_by_root(roots)
                min_free = limit // 10
                low_roots = [name for name,free in filesystem_free.items() if free < min_free]
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                measured = dict(limit_bytes=limit, used_bytes=None, accepting_new_jobs=False,
                                reason='STORAGE_USAGE_UNAVAILABLE',filesystem_free_bytes=None,
                                filesystem_min_free_bytes=limit//10, measurement_error=type(error).__name__)
                if isinstance(error, (TimeoutError, subprocess.TimeoutExpired)):
                    measured['measurement_timeout_seconds'] = du_timeout
            else:
                measured = dict(limit_bytes=limit, used_bytes=used, accepting_new_jobs=used < limit and not low_roots,
                                reason='STORAGE_LIMIT_REACHED' if used >= limit else 'FILESYSTEM_SPACE_LOW' if low_roots else None,
                                filesystem_free_bytes=min(filesystem_free.values()),
                                filesystem_min_free_bytes=min_free,filesystem_low_space_roots=low_roots,
                                reclaim_start_bytes=start, reclaim_target_bytes=target,
                                reclaim_checked=cleanup_due or bool(compacted or abandoned),
                                reclaim_pending=(used >= start or bool(compacted or abandoned)) and used > target)
                if 'reclaim_start_bytes' in identity:
                    measured['reclaim_watermarks_explicit'] = True
                if upper_bound:
                    measured['used_bytes_upper_bound'] = True
                if cleanup_error is not None:
                    measured['cleanup_error'] = cleanup_error
                if used < before:
                    measured.update(reclaimed_copies=reclaimed, reclaimed_bytes=max(0, before-used))
                if evicted:
                    measured['evicted_prefix_checkpoints'] = evicted
                if compacted:
                    measured['compacted_metadata_bytes'] = compacted
                if abandoned:
                    measured['reclaimed_metadata_temporary_bytes'] = abandoned
            if type(measured.get('used_bytes')) is int and caches:
                # This is optional accelerator sizing, not a second admission
                # criterion. Measure once in the existing background sampler.
                try:
                    monitored=monitored_prefix_caches(policy,caches)
                    measured['prefix_cache_bytes']=_used_bytes(monitored,timeout=du_timeout,excluded_paths=excluded_paths)
                    measured['prefix_cache_roots']=list(monitored)
                except (OSError,ValueError,subprocess.SubprocessError):pass
            if excluded_paths:
                measured['excluded_paths'] = list(excluded_paths)
            if measurement_only:
                measured['admission_sample'] = True
                measured['root_subtotals'] = observations
                history_epochs = [row['historical_subtotal_epoch'] for row in observations.values()
                                  if 'historical_subtotal_epoch' in row]
                if history_epochs:
                    measured.update(used_bytes_estimate=True,historical_subtotal_epoch=min(history_epochs))
                    measured['historical_mutations'] = {run: key for row in observations.values()
                                                      for run, key in row.get('historical_mutations', {}).items()}
                    renewals = [row['historical_renewal_seconds'] for row in observations.values()
                                if type(row.get('historical_renewal_seconds')) in (int,float)]
                    if renewals:
                        # Lets the sampler schedule the next renewal early.
                        measured['historical_renewal_seconds'] = max(renewals)
                if _cleanup_on_completion(policy) and type(measured.get('used_bytes')) is int:
                    growth = 0
                    try:
                        previous = json.loads(sample.read_bytes())
                        growth = recent_storage_growth(previous, identity, measured['used_bytes'])
                    except (OSError, ValueError, KeyError, TypeError, AttributeError):
                        pass
                    measured.update(independent_reserve_lease=True,recent_growth_bytes=growth)
            measured['measurement_seconds'] = time.monotonic()-started
            stop = getattr(_storage_thread, 'stop', None)
            if (measurement_only and measured.get('measurement_error') in ('TimeoutExpired', 'StorageChildExitPending')
                    and stop is not None and stop.is_set()):
                # A stopped sampler did not complete a new observation.
                # Keep the previous shared sample and its original expiry.
                return measured
            try:
                clock = stamp()
                if (measurement_only and measured.get('historical_subtotal_epoch') is not None):
                    measured['historical_subtotal_clock_id']=clock['clock_id']
                receipt = dict(policy=identity, cleanup=cleanup, sampled_epoch=clock['epoch'], report=measured)
                if measurement_only:
                    receipt['sample_clock'] = clock
                atomic_json(sample, receipt)
            except OSError as error:
                if error.errno not in (errno.ENOSPC,errno.EDQUOT):raise
                # The measurement remains valid even when its diagnostic
                # persistence cannot allocate a block. In particular keep
                # FILESYSTEM_SPACE_LOW so the existing cleanup lane runs.
                measured['persist_error']=type(error).__name__+': '+str(error)
            return measured
    except OSError:
        return dict(limit_bytes=limit, used_bytes=None, accepting_new_jobs=False, reason='STORAGE_USAGE_UNAVAILABLE')


def _compact_ended_fixed_trees(part, workspaces, generation, excluded, target, stop):
    """One resumable pass per ended session inventory over redundant fixed trees.

    The caller owns the stopped part. A queue or pending preparation may
    still reference this workspace, so touch only Git trees reachable from
    the declared fixed SOURCE alternate, never its unique working files.
    """
    from .rpe_metadata_bundle import remove_repeated_provider_trees

    marker = part/'ENDED_PROVIDER_TREE_CLEANUP.json'
    if marker.is_symlink() or _overlaps_exclusion(marker, excluded):
        return 0, 0
    previous = {}
    if marker.is_file():
        try:
            previous = json.loads(marker.read_bytes())
        except (OSError, ValueError):
            return 0, 0
    checked = set(previous.get('checked', ())) if previous.get('sessions') == list(generation) else set()
    before = set(checked)
    compacted = reclaimed = 0
    try:
        for workspace in sorted(workspaces):
            if reclaimed >= target or stop is not None and stop.is_set():
                break
            key = str(workspace.relative_to(part))
            if key in checked or _overlaps_exclusion(workspace,excluded):
                continue
            try:
                if (workspace.parent/'PROVIDER_TREE_CLEANUP.json').is_file():
                    checked.add(key)
                    continue
                source_marker = workspace.parent/'PROVIDER_SOURCE.json'
                if source_marker.is_symlink():
                    continue
                fixed = json.loads(source_marker.read_bytes())
                source, root = fixed['source'], Path(fixed['root'])
                if (not root.is_dir() or not re.fullmatch(r'[a-f0-9]{40}',source)
                        or not (workspace/'.git/objects/info/alternates').is_file()):
                    continue
                count, bytes_freed = remove_repeated_provider_trees(workspace,root,source,
                    stop_requested=(stop.is_set if stop is not None else lambda:False))
                reclaimed += bytes_freed
                compacted += bool(count)
                if stop is not None and stop.is_set():
                    break  # Resume the interrupted workspace on the next pass.
                checked.add(key)
            except (OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError):
                continue  # Preserve any uncertain fixed input.
    finally:
        if checked != before:
            atomic_json(marker,dict(sessions=list(generation),checked=sorted(checked)))
    return compacted, reclaimed


def _reclaim_ended_history_cache(part, methods, excluded):
    """Discard only the run-local, rebuildable history DB of a stopped part."""
    root = part/'cache/prior-q3'
    if not root.is_dir() or root.resolve() != root or _overlaps_exclusion(root,excluded):
        return 0
    reclaimed = 0
    for method in methods:
        if not isinstance(method,str) or not re.fullmatch(r'[A-Z0-9_]+',method):
            continue
        path = root/(method+'.sqlite3')
        # A history cache is derived from raw jobs; never remove a queue DB,
        # a saved result, a symlink, or an unrecognized file.
        sidecars = [path.with_name(path.name+suffix) for suffix in ('-wal','-shm','-journal')]
        try:
            if not path.is_file() or path.resolve()!=path or any(p.exists() or p.is_symlink() for p in sidecars):
                continue
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
                continue
            with closing(sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
                tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not tables or not tables <= {'evidence','history_directory','history_job','history_absence'} or 'evidence' not in tables:
                continue
            path.unlink()
            if info.st_nlink == 1:
                reclaimed += info.st_blocks*512
        except (OSError,sqlite3.Error):
            continue
    return reclaimed


@lru_cache(maxsize=8)
def _full_fixed_blob_manifest(source_root, source):
    raw=_maintenance_output(['git','-C',source_root,'ls-tree','-r','-z',source],stderr=subprocess.PIPE)
    return {os.fsdecode(name):(header.split()[2],header.split()[0])
            for row in raw.split(b'\0') if row
            for header,name in [row.split(b'\t',1)]
            if header.split()[0] in (b'100644',b'100755')}


@lru_cache(maxsize=4096)
def _verified_fixed_blob(path, identity, oid):
    del identity
    # Hash the exact Git blob framing, not a filtered worktree representation.
    info=Path(path).stat()
    hasher=hashlib.sha1() if len(oid)==40 else hashlib.sha256()
    hasher.update(b'blob '+str(info.st_size).encode()+b'\0')
    with open(path,'rb') as stream:
        while chunk:=stream.read(1024**2):
            hasher.update(chunk)
    return hasher.hexdigest().encode()==oid


def share_fixed_workspace_files(workspace, source_root, source, cache):
    """Share only bytes proven equal to a fixed Git blob, including input docs.

    The path stays available, the scientific source repo is never modified,
    and unique/untracked/changed files and Git state are not touched.
    """
    workspace,source_root,cache=map(Path,(workspace,source_root,cache))
    if workspace.resolve()!=workspace or cache.resolve()!=cache:
        raise ValueError('Fixed source copy is outside its ordinary path')
    bindings=_full_fixed_blob_manifest(str(source_root.resolve()),source)
    names=[];stats={}
    for parent,dirs,files in os.walk(workspace,followlinks=False):
        if storage_stopping():return 0
        if Path(parent)==workspace and '.git' in dirs:dirs.remove('.git')
        for name in files:
            path=Path(parent)/name;relative=path.relative_to(workspace).as_posix()
            binding=bindings.get(relative)
            if binding is None or '\n' in relative or '\r' in relative or path.is_symlink():
                continue
            info=path.lstat()
            if (not stat.S_ISREG(info.st_mode) or info.st_uid!=os.getuid() or info.st_nlink!=1
                    or bool(info.st_mode&stat.S_IXUSR)!=(binding[1]==b'100755')):
                continue
            names.append(relative);stats[relative]=info
    if not names:return 0
    rows=_maintenance_output(['git','hash-object','--no-filters','--stdin-paths'],cwd=workspace,
        input=os.fsencode('\n'.join(names)+'\n'),stderr=subprocess.PIPE).splitlines()
    if len(rows)!=len(names):
        raise ValueError('Incomplete fixed workspace blob inventory')
    def key(info):return (info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_mode)
    reclaimed=created=0
    for name,oid in zip(names,rows):
        if storage_stopping():break
        if oid!=bindings[name][0]:continue
        path=workspace/name;info=stats[name]
        if key(path.lstat())!=key(info):continue
        mode=stat.S_IMODE(info.st_mode)&~0o222
        target=cache/oid.decode()[:2]/(oid.decode()+'-'+format(mode,'o'))
        target.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        if not target.exists():
            with tempfile.NamedTemporaryFile(dir=target.parent,prefix='.fixed-',delete=False) as tmp:
                temporary=Path(tmp.name)
                try:
                    with path.open('rb') as src:shutil.copyfileobj(src,tmp)
                    tmp.flush();os.fsync(tmp.fileno())
                    temporary.chmod(mode)
                    if not _verified_fixed_blob(str(temporary),key(temporary.stat()),oid):
                        raise ValueError('Shared blob does not match fixed Git bytes')
                    try:
                        os.link(temporary,target)
                        created+=temporary.stat().st_blocks*512
                    except FileExistsError:pass
                finally:temporary.unlink(missing_ok=True)
        t=target.lstat()
        if (target.resolve()!=target or not stat.S_ISREG(t.st_mode)
                or stat.S_IMODE(t.st_mode)!=mode or t.st_size!=info.st_size
                or not _verified_fixed_blob(str(target),key(t),oid)):
            raise ValueError('Shared fixed blob is not the declared immutable content')
        if key(path.lstat())!=key(info):continue
        temporary=path.with_name('.fixed-share-'+uuid.uuid4().hex)
        try:
            os.link(target,temporary);os.replace(temporary,path)
        finally:temporary.unlink(missing_ok=True)
        reclaimed+=info.st_blocks*512
    return max(0,reclaimed-created)


def share_terminal_pf_fixed_source(attempt, cache, excluded=()):
    """Share fixed files from an acknowledged failed PF or DF signal workspace."""
    attempt,cache=Path(attempt),Path(cache)
    if (attempt.resolve()!=attempt or _overlaps_exclusion(attempt,excluded)
            or _overlaps_exclusion(cache,excluded)):
        return 0
    marker=attempt/'SHARED_FIXED_SOURCE.json'
    lock=attempt/'WORKER_PROCESS.lock'
    if marker.exists() or marker.is_symlink() or lock.is_symlink() or not lock.is_file():
        return 0
    with lock.open('r+b') as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=json.loads((attempt/'WORKER_STATE.json').read_bytes())
        assignment=json.loads((attempt/'ASSIGNMENT.json').read_bytes())
        outcome=json.loads((attempt/'OUTCOME.json').read_bytes())
        receipt=json.loads((attempt/'PROCESS_RETURN.json').read_bytes())
        spec=assignment['request'].get('preparation') or {}
        if (state.get('state')!='TRANSFERRED' or spec.get('provider') not in ('PF_SIGNALS', 'DF_SIGNALS')
                or spec.get('workspaces') or not spec.get('source_workspace')
                or outcome.get('status')!='PREPARATION_FAILED'
                or (outcome.get('request_id'),outcome.get('request_sha256'))!=
                    (assignment['job_id'],assignment['request_sha256'])
                or (assignment['job_id'],assignment['attempt_id'])!=(attempt.parent.name,attempt.name)
                or type(receipt.get('returncode')) is not int or receipt['returncode']==0):
            return 0
        profile=json.loads((attempt/'WORKER_PROFILE.json').read_bytes())
        source=spec['source']['commit']
        root=(profile.get('preparation_sources') or {}).get(source,profile.get('root'))
        if isinstance(root,dict):root=root.get('root')
        workspace=attempt/'workspace'
        if not root or not workspace.is_dir() or not re.fullmatch(r'[a-f0-9]{40,64}',source):
            return 0
        amount=share_fixed_workspace_files(workspace,Path(root),source,cache)
        if not storage_stopping():
            atomic_json(marker,dict(source=source,reclaimed_bytes=amount))
        return amount


def _share_ended_terminal_pf_sources(part, target, excluded, stop):
    if not run_molecule(part.parents[2]):
        return 0
    cache=part.parents[3]/'cache/pf-fixed-blobs-v1'
    if _overlaps_exclusion(cache,excluded):
        return 0
    reclaimed=0
    for workspace in sorted((part/'worker').glob('*/*/workspace')):
        if reclaimed>=target or stop is not None and stop.is_set():
            break
        if not (workspace/'.git').is_dir():
            continue
        try:
            reclaimed+=share_terminal_pf_fixed_source(workspace.parent,cache,excluded)
        except (OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError):
            continue
    return reclaimed


def _compact_ended_metadata_cache(part, scratch_root, excluded, stop):
    """The ended RUN's import caches may contain many overlapping full packs."""
    return _compact_metadata_root(part.parent/'preparation-metadata', scratch_root, excluded, stop)


def _compact_metadata_root(root, scratch_root, excluded, stop, *, live=False):
    """Compact only exact object unions, using the importer's existing lock."""
    if scratch_root is None:
        return 0
    if not root.is_dir() or root.resolve()!=root or _overlaps_exclusion(root,excluded):
        return 0
    reclaimed=0
    for repository in sorted(root.glob('*/objects.git')):
        if stop is not None and stop.is_set():
            break
        directory=repository/'objects/pack'
        lock=repository.parent/'IMPORT.lock'
        try:
            if (directory.resolve()!=directory or _overlaps_exclusion(directory,excluded)
                    or not stat.S_ISREG(lock.lstat().st_mode)):
                continue
            packs=list(directory.glob('*.pack'))
            if len(packs)<16 and (len(packs)<8 or sum(p.stat().st_blocks*512 for p in packs)<256*1024**2):
                continue
            with lock.open('r+b') as owner:
                fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
                # An unchanged closed pack inventory needs no repeated
                # expensive compaction when the union had no savings.
                def inventory():
                    return [[p.name,v.st_ino,v.st_size,v.st_mtime_ns] for p in sorted(directory.iterdir())
                            for v in [p.lstat()]]
                marker=repository.parent/'PACK_COMPACTION_SCAN.json'
                if marker.is_symlink() or _overlaps_exclusion(marker,excluded):
                    continue
                before=inventory()
                try:
                    if json.loads(marker.read_bytes()).get('inventory')==before:
                        continue
                except FileNotFoundError:
                    pass
                details={}
                if not live:
                    amount=_compact_pack_directory(directory,scratch_root,allow_publish_replace=True,diagnostics=details)
                    reclaimed+=amount
                    if amount or details.get('no_savings'):
                        atomic_json(marker,dict(inventory=inventory()))
                    continue
            # Imports are additive and old packs remain available while the
            # verified union is built. Only publication needs IMPORT.lock.
            # If another import wins the race, defer instead of blocking it.
            amount=_compact_pack_directory(directory,scratch_root,allow_publish_replace=True,
                diagnostics=details,live=True,publish_lock=lock)
            reclaimed+=amount
            if details.get('no_savings'):
                with lock.open('r+b') as owner:
                    fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    if inventory()==before:
                        atomic_json(marker,dict(inventory=before))
        except (OSError,ValueError,subprocess.SubprocessError):
            continue
    return reclaimed


def _checked_ended_namespace_generation(run, *, measurement=False):
    def read(path):
        if path.is_symlink():
            raise ValueError('Unexpected session receipt symlink')
        return json.loads(path.read_bytes())
    sessions = sorted((run/'allocations').iterdir())
    if not sessions:
        return False
    generation=[]
    for directory in sessions:
        if not directory.is_dir() or directory.resolve() != directory:
            return False
        end_path=directory/'SESSION_END.json'
        start_path=directory/'SESSION_START.json'
        if end_path.is_symlink() or start_path.is_symlink():
            return False
        end=read(end_path) if end_path.is_file() else {}
        reason,code=end.get('reason'),end.get('returncode')
        if reason=='DETACHED_BEFORE_START':
            if start_path.exists():
                return False
            generation.append([directory.name,end_path.stat().st_mtime_ns,None])
            continue
        start=read(start_path)
        if not start.get('job_id'):
            return False
        if (reason=='WORKER_EXIT' and type(code) is int and code==0
                and start['epoch']<=end['epoch']):
            generation.append([directory.name,end_path.stat().st_mtime_ns,start_path.stat().st_mtime_ns])
            continue
        if not measurement:
            return False
        proof_path=directory/'ALLOCATION_END.json'
        binding_path=directory/'PILOT.json'
        if proof_path.is_file():
            # A scheduler-proved allocation end is adequate for bounded
            # subtotal reuse. It is not a successful ownership/cleanup seal.
            proof,binding=map(read,(proof_path,binding_path))
            physical=binding['token']
            if (not re.fullmatch(r'[0-9a-f]{32}',physical)
                    or proof.get('token')!=directory.name or proof.get('physical_token')!=physical
                    or not start.get('job_id') or proof.get('job_id')!=start['job_id']
                    or proof.get('job_state') not in ('F','X') or proof.get('job_name')!='RPE'+physical[:12]):
                return False
            generation.append([directory.name,'ALLOCATION_END',*[p.stat().st_mtime_ns
                for p in (proof_path,binding_path,start_path)]])
            continue
        if reason=='WORKER_ERROR' and type(code) is int and code!=0 and start['epoch']<=end['epoch']:
            # A managed keeper writes WORKER_ERROR only after waitpid has
            # reaped all detached children. A direct/unknown legacy worker
            # error by itself is not a sufficient cold-scope proof.
            allocation_path=directory/'ALLOCATION.json'
            binding,allocation=map(read,(binding_path,allocation_path))
            if (not re.fullmatch(r'[0-9a-f]{32}',binding.get('token',''))
                    or not binding.get('managed_host') or allocation.get('job_id')!=start['job_id']):
                return False
            generation.append([directory.name,'MANAGED_WORKER_ERROR',*[p.stat().st_mtime_ns for p in
                (end_path,start_path,binding_path,allocation_path)]])
            continue
        return False
    return generation



def _ended_namespace_generation(run, *, measurement=False):
    try:
        generation = _checked_ended_namespace_generation(run,measurement=measurement) or None
    except (OSError, ValueError, KeyError, TypeError):
        generation = None
    if generation is None and not measurement:
        # An interrupted RUN joins ended-RUN cleanup only through its current
        # RUN_END record, after the hold and without an operator RUN_HOLD.
        from .rpe_run_lifecycle import interrupted_generation
        generation = interrupted_generation(run)
    return generation


def _compact_unkept_controller_packs(directory, scratch_root, local_root, *, before_publish,
                                      max_packs=None,max_bytes=None,minimum=2,publish_lock=None):
    """Losslessly compact private unkept pack pairs in an isolated shadow.

    A local shadow makes the expensive random pack reads local. The original
    Git objects and every keep/linked pack inode survive failed publication.
    """
    directory,scratch_root,local_root=map(Path,(directory,scratch_root,local_root))
    if (directory.resolve()!=directory or directory.stat().st_dev!=scratch_root.stat().st_dev
            or not local_root.is_dir()):
        return 0
    entries={p.name:p.lstat() for p in directory.iterdir()}
    groups=[]
    for name,info in entries.items():
        p=Path(name)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid!=os.getuid()
                or p.suffix not in ('.pack','.idx','.keep','.rev')
                or p.with_suffix('.pack').name not in entries or p.with_suffix('.idx').name not in entries):
            return 0
        if p.suffix!='.pack' or p.with_suffix('.keep').name in entries:
            continue
        group={p.with_suffix(suffix).name for suffix in ('.pack','.idx','.rev')
               if p.with_suffix(suffix).name in entries}
        if all(entries[n].st_nlink==1 for n in group):
            groups.append((sum(entries[n].st_size for n in group),name,group))
    selected=set();selected_bytes=0;num_packs=0
    for size,_,group in sorted(groups):
        if max_packs is not None and num_packs>=max_packs or max_bytes is not None and selected_bytes+size>max_bytes:
            break
        selected.update(group);selected_bytes+=size;num_packs+=1
    if num_packs<minimum:
        return 0
    old_bytes=sum(entries[name].st_blocks*512 for name in selected)
    if shutil.disk_usage(local_root).free < 2*old_bytes+1024**3:
        return 0
    def identity(info):
        return (info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_mode)
    def unchanged_private_subset():
        # A new hardlink created during staging must also protect the
        # original pack path, not merely its surviving external inode.
        return all((current:=(directory/name).lstat()).st_nlink==1
                   and identity(current)==identity(entries[name]) for name in selected)
    stop=getattr(_storage_thread,'stop',None)
    def verified_copy(src,dst,original=None):
        digest=hashlib.sha256()
        with src.open('rb') as fin,dst.open('xb') as fout:
            while data:=fin.read(8*1024**2):
                if stop is not None and stop.is_set():
                    raise TimeoutError('Stopped pack staging')
                digest.update(data);fout.write(data)
        if original is not None and identity(src.lstat())!=identity(original):
            raise ValueError('Controller pack changed while staging')
        with dst.open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').digest()!=digest.digest():
                raise ValueError('Controller pack staging differs')
    with tempfile.TemporaryDirectory(prefix='rpe-ended-controller-',dir=local_root) as temp:
        local=Path(temp)
        shadow=local/'shadow.git'
        _maintenance_output(['git','init','--bare','-q',str(shadow)],timeout=30,stderr=subprocess.PIPE,
                            env=_pack_git_environment())
        stage=shadow/'objects/pack'
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda n:verified_copy(directory/n,stage/n,entries[n]),sorted(selected)))
        original_objects=_packed_objects(stage)
        _compact_pack_directory(stage,local,allow_publish_replace=True,live=True)
        if _packed_objects(stage)!=original_objects:
            raise ValueError('Compacted controller pack objects differ')
        if len(list(stage.glob('*.pack')))>=sum(n.endswith('.pack') for n in selected):
            return 0
        if storage_stopping() or not before_publish() or not unchanged_private_subset():
            return 0
        if shutil.disk_usage(scratch_root).free < sum(p.stat().st_size for p in stage.iterdir()):
            return 0
        with tempfile.TemporaryDirectory(prefix='rpe-ended-controller-publish-',dir=scratch_root) as tmp:
            publish=Path(tmp)/'pack';publish.mkdir()
            for p in stage.iterdir():
                verified_copy(p,publish/p.name)
            for name in sorted(set(entries)-selected):
                target=publish/name
                if target.exists():
                    # An identical protected pack may already be the union.
                    with target.open('rb') as a,(directory/name).open('rb') as b:
                        if hashlib.file_digest(a,'sha256').digest()!=hashlib.file_digest(b,'sha256').digest():
                            raise ValueError('Compacted pack collides with a protected component')
                    target.unlink()
                os.link(directory/name,target)
            if publish_lock is not None:
                for path in publish.iterdir():
                    if (stage/path.name).is_file():
                        with path.open('rb') as data:os.fsync(data.fileno())
                _sync_directory(publish)
            with ExitStack() as ownership:
                if publish_lock is not None:
                    if publish_lock.is_symlink():return 0
                    owner=ownership.enter_context(publish_lock.open('a+b'))
                    fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    if not os.path.samestat(os.fstat(owner.fileno()),publish_lock.lstat()):return 0
                if storage_stopping() or not before_publish() or not unchanged_private_subset():
                    return 0
                return max(0,_publish_compacted_pack_set(publish,directory,entries,
                    staged_synced=publish_lock is not None))


def _compact_ended_controller_packs(namespace, scratch_root, excluded):
    """Use all normal ended part-owner locks, never an active controller."""
    namespace=Path(namespace)
    directory=namespace/'independent-search/.git/objects/pack'
    if (not directory.is_dir() or directory.resolve()!=directory
            or _overlaps_exclusion(directory,excluded) or storage_stopping()):
        return 0
    generation=_ended_namespace_generation(namespace)
    if generation is None:
        return 0
    candidates=(os.environ.get('PBS_JOBFS'),os.environ.get('TMPDIR'),'/tmp')
    local_root=next((Path(p).resolve() for p in candidates if p and Path(p).is_dir()
                     and _local_storage_roots([p]) and not Path(p).resolve().is_relative_to(namespace.parent)),None)
    if local_root is None:
        return 0
    try:
        parts=list((namespace/'independent-search/parts').iterdir())
        if not parts:
            return 0
        with ExitStack() as owners:
            for part in sorted(parts):
                stop_path=part/'STOP_REQUESTED.json'
                if (not part.is_dir() or part.resolve()!=part or _overlaps_exclusion(part,excluded)
                        or not stat.S_ISREG((part/'OWNER.lock').lstat().st_mode)
                        or stop_path.is_symlink()
                        or json.loads(stop_path.read_bytes()).get('reason')!='PBS_BLOCK_HANDOFF'):
                    return 0
                if _process_owns_part(part):
                    return 0
                lock=owners.enter_context((part/'OWNER.lock').open('r+b'))
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            def still_ended():
                return (_ended_namespace_generation(namespace)==generation
                        and set((namespace/'independent-search/parts').iterdir())==set(parts))
            if not still_ended():
                return 0
            return _compact_unkept_controller_packs(directory,scratch_root,local_root,before_publish=still_ended)
    except (OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError):
        return 0


def _process_owns_part(part):
    """This process holds the package (NFS flock is per process; see rpe_pbs_offline)."""
    try:
        from .rpe_pbs_offline import lane_claimed
    except ImportError:
        return False
    return lane_claimed(part)


def _ended_provider_protected_paths(part, queue, workspaces):
    """Retain paths named by unresolved preparations or waiting Q3 requests."""
    from .rpe_host_profiles import Q3_EXECUTION_ROUTE_KINDS
    from .rpe_q3_coordinator import digest

    def request_paths(value, *, git_relative=False):
        if isinstance(value, str) and value.startswith('/'):
            yield Path(value)
        elif isinstance(value, dict):
            for key, item in value.items():
                yield from request_paths(key, git_relative=git_relative)
                if git_relative and key == 'path' and isinstance(item, str) and item:
                    yield Path(item)
                else:
                    yield from request_paths(item, git_relative=git_relative)
        elif isinstance(value, list):
            for item in value:
                yield from request_paths(item, git_relative=git_relative)

    pf = part/'pf_auto'
    preparation_paths = set()
    q3_paths = set()
    protected = set()
    with closing(sqlite3.connect(queue.as_uri()+'?mode=ro&immutable=1', uri=True)) as db:
        for state, raw, expected in db.execute(
                "SELECT state,request,request_sha256 FROM jobs WHERE state NOT IN ('ACCEPTED','CANCELLED')"):
            request = json.loads(raw)
            if not isinstance(request, dict) or digest(request) != expected:
                raise ValueError('Saved package contains an unverified request')
            route = request.get('route')
            if not isinstance(route, dict):
                raise ValueError('Saved package is missing a valid request route')
            if route['kind'] == 'preparation':
                prep = request.get('preparation')
                if not isinstance(prep, dict):
                    raise ValueError('Saved package is missing a valid preparation request')
                workspace = Path(prep.get('controller_root', '.'))
                if state not in ('QUEUED', 'UNKNOWN') or prep.get('workspaces') or workspace not in workspaces:
                    raise ValueError('Saved package has unresolved preparation ownership outside a single provider workspace')
                protected.add(workspace)
                preparation_paths.update(request_paths(request))
                continue
            if state != 'QUEUED' or route['kind'] not in Q3_EXECUTION_ROUTE_KINDS:
                raise ValueError('Saved package has an unresolved or unrecognized Q3 request')
            view = Path(route.get('view') or '.')
            if not view.is_absolute():
                raise ValueError('Saved Q3 request has no absolute source view')
            for path in request_paths(request, git_relative=True):
                if path.is_absolute():
                    q3_paths.add(path)
                else:
                    # Git locators are view-relative. Some saved routes carry
                    # the same relative names in the controller checkout.
                    q3_paths.update(base/path for base in (view, part.parent.parent, part))
    try:
        for path in preparation_paths:
            resolved = path.resolve()
            if path.is_relative_to(pf):
                protected.add(path)
            if path.is_relative_to(pf) or resolved.is_relative_to(pf):
                protected.add(resolved)
        for path in q3_paths:
            protected.update((path, path.resolve()))
    except RuntimeError as error:
        raise ValueError('Saved request path could not be resolved') from error
    return protected


def _compact_ended_provider_copies(pbs_runs, roots, target, *, excluded_paths=(), diagnostics=None, scratch_root=None, namespaces=None):
    """Recover clean checkout copies stranded before the normal PF cleanup."""
    try:
        from .rpe_saved_layout import provider_workspaces
    except ImportError:  # Old pinned worker packages lack the matching restore path.
        return 0, 0
    monitored = [Path(root).resolve() for root in roots]
    excluded = set(map(Path, excluded_paths))
    if scratch_root is not None:
        scratch_root=Path(scratch_root).resolve()
        if not scratch_root.is_dir() or any(scratch_root.is_relative_to(root) for root in monitored):
            scratch_root=None
    compacted = reclaimed = 0
    stop = getattr(_storage_thread, 'stop', None)

    def read(path):
        if path.is_symlink():
            raise ValueError('Unexpected symlink in saved package: ' + str(path))
        return json.loads(path.read_bytes())

    handoffs = (Path(pbs_runs).glob('*/independent-search/parts/*/STOP_REQUESTED.json')
                if namespaces is None else (path for namespace in namespaces
                  for path in namespace.glob('independent-search/parts/*/STOP_REQUESTED.json')))
    for handoff in sorted(handoffs):
        if stop is not None and stop.is_set():
            break
        part = handoff.parent
        if namespaces is not None and part.parents[2] not in namespaces:
            continue
        if (part.resolve() != part or not any(part.is_relative_to(root) for root in monitored)
                or any(part.is_relative_to(path) for path in excluded)):
            continue
        try:
            lock = part/'OWNER.lock'
            if not stat.S_ISREG(lock.lstat().st_mode) or _process_owns_part(part):
                continue
            with lock.open('r+b') as owner:
                fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                generation = _ended_namespace_generation(part.parents[2])
                if read(handoff).get('reason') != 'PBS_BLOCK_HANDOFF' or not generation:
                    continue
                spec = read(part/'ROUND.json')
                queue = ledger_path(part, write=False, require_ended=True)
                if queue.resolve() != queue or not queue.is_file():
                    continue
                journals = [queue.with_name(queue.name+suffix) for suffix in ('-wal', '-journal')]
                if any(path.is_symlink() or path.exists() and path.stat().st_size for path in journals):
                    continue  # Do not ignore uncheckpointed ownership records.
                history_bytes = _reclaim_ended_history_cache(part,spec.get('methods',()),excluded)
                reclaimed += history_bytes
                if diagnostics is not None:
                    diagnostics['reclaimed_ended_history_bytes'] = diagnostics.get('reclaimed_ended_history_bytes',0)+history_bytes
                if reclaimed >= target:
                    return compacted,reclaimed
                metadata_bytes=_compact_ended_metadata_cache(part,scratch_root,excluded,stop)
                reclaimed+=metadata_bytes
                if diagnostics is not None:
                    diagnostics['reclaimed_ended_metadata_bytes']=diagnostics.get('reclaimed_ended_metadata_bytes',0)+metadata_bytes
                if reclaimed >= target or stop is not None and stop.is_set():
                    return compacted,reclaimed
                worker_bytes=_share_ended_terminal_pf_sources(part,target-reclaimed,excluded,stop)
                reclaimed+=worker_bytes
                if diagnostics is not None:
                    diagnostics['reclaimed_ended_worker_source_bytes']=diagnostics.get('reclaimed_ended_worker_source_bytes',0)+worker_bytes
                if reclaimed >= target or stop is not None and stop.is_set():
                    return compacted,reclaimed
                if spec.get('executor',{}).get('distributed',{}).get('preparation',{}).get('compact_held_pf_source') is not True:
                    continue
                workspaces = set(provider_workspaces(part))
                trees, freed = _compact_ended_fixed_trees(part, workspaces, tuple(row[0] for row in generation),
                                                          excluded,target-reclaimed,stop)
                compacted += trees
                reclaimed += freed
                if reclaimed >= target or stop is not None and stop.is_set():
                    return compacted, reclaimed
                protected = excluded | _ended_provider_protected_paths(part, queue, workspaces)
                cache_path = part/'pf_auto/cache/pf-metadata'
                if (cache_path.resolve() != cache_path
                        or any(cache_path.is_relative_to(path) or path.is_relative_to(cache_path) for path in excluded)):
                    continue
                cache = worker_cache({'artifact_cache_directory': str(cache_path)})
                for workspace in sorted(workspaces):
                    if reclaimed >= target or (stop is not None and stop.is_set()):
                        return compacted, reclaimed
                    if _overlaps_exclusion(workspace, protected):
                        continue
                    try:
                        source = read(workspace.parent/'PROVIDER_SOURCE.json')['source']
                        if not re.fullmatch(r'[a-f0-9]{40,64}', source):
                            continue
                        freed=0
                        from .pf_candidate_space import PORT_SOURCE
                        index_cache=part.parents[3]/'cache/pf-shared-index-v1'
                        if (source==PORT_SOURCE and run_molecule(part.parents[2])
                                and not _overlaps_exclusion(index_cache,excluded)):
                            freed+=compact_legacy_provider_index(workspace,source,index_cache)
                        if not (workspace.parent/'RETAINED_PROVIDER_SOURCE.json').exists():
                            freed+=compact_provider_source(workspace, source, metadata_cache=cache)
                    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
                        continue
                    if freed:
                        compacted += 1
                        reclaimed += freed
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
            if diagnostics is not None:
                diagnostics['ended_history_deferred'] = True
            continue
    return compacted, reclaimed


def reclaim_from_measurement(policy, measured, *, spools=(), pbs_runs=None, cache_directories=(),
                             du_timeout=150, active_namespace=None, progress=None, periodic=False):
    """Clean terminal copies while the independent admission sampler runs.

    The returned counts/bytes are cleanup diagnostics only. The next actual
    filesystem scan decides admission. A periodic pass may reconcile verified
    copies and compact ended RUNs without a measurement or eviction target.
    """
    completion = _cleanup_on_completion(policy)
    scoped = (active_namespace is not None and pbs_runs is not None
              and is_molecule_directory(Path(pbs_runs).resolve()))
    periodic_history = periodic and completion and scoped
    reconciled = reconcile_transferred_workspaces(policy, spools) if completion and not scoped else None
    if reconciled is not None and reconciled['status'] != 'CHECKED':
        return reconciled
    if storage_stopping():
        return reconciled or dict(status='NO_PRESSURE',copied_files=0,shared_files=0,shared_bytes=0)
    target_bytes = duplicate_reclaim_target(measured) if 'reason' in measured else 0
    independent_estimate = (completion and scoped and policy.get('admission_without_storage') is True
            and bool(measured.get('historical_mutations')) and measured.get('reason') is None
            and type(measured.get('used_bytes')) is int
            and measured['used_bytes'] < independent_reserve_boundary(policy['limit_bytes'], measured))
    if not target_bytes and not scoped:
        return reconciled or dict(status='NO_PRESSURE', copied_files=0, shared_bytes=0)
    roots = policy['roots']
    candidates = list(spools)
    independent = []
    if pbs_runs and not scoped:
        candidates.extend(Path(pbs_runs).glob('*/workers/*'))
        independent = list(Path(pbs_runs).glob('*/independent-search/parts/*/worker'))
        candidates.extend(independent)
    # Multiple reservations on the same host/storage policy must not perform
    # duplicate cleanup; do not take the admission-sample lock during I/O.
    lock = Path(policy.get('exclusion_file', policy['sample_path'])).with_name('STORAGE_COPY_RECLAIM.lock')
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a+b') as owner, ExitStack() as mutations:
        try:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return dict(status='CLEANUP_ALREADY_RUNNING')
        mutations.enter_context(storage_child_locks(owner))
        if independent_estimate and target_bytes:
            # The independent optimizer admits jobs separately. Schedule ordinary
            # ended-RUN work without demanding a joint admission receipt. Only
            # use the byte target if the subtotal and all marker reads are fresh.
            periodic_history = True
            if measured.get('historical_subtotal_epoch') is None or not historical_sample_fresh(
                    measured, 0, check_writers=True):
                target_bytes = 0
        exclusions = _cleanup_exclusions(policy)
        extra = {}
        def publish_progress(stage, **counts):
            if progress is not None:
                progress(dict(status='CLEANUP_IN_PROGRESS',stage=stage,**extra,**counts))

        def compact_history(result, remaining):
            freed = 0
            if policy.get('reclaim_ended_provider_sources') is True:
                compacted, freed = _compact_ended_provider_copies(
                    pbs_runs, roots, remaining, excluded_paths=exclusions, diagnostics=result,
                    scratch_root=lock.parent, namespaces={selected_ended} if scoped else None)
                result.update(compacted_provider_workspaces=compacted,
                              reclaimed_provider_bytes=freed-result.get('reclaimed_ended_history_bytes',0)
                                  -result.get('reclaimed_ended_metadata_bytes',0)
                                  -result.get('reclaimed_ended_worker_source_bytes',0))
            if selected_ended is not None:
                checked = stamp()
                history[str(selected_ended)].update(epoch=checked['epoch'],maintenance_clock=checked,
                    complete=not storage_stopping() and not result.get('ended_history_deferred')
                    and not old_delivery_progress and freed < remaining,
                    made_progress=bool(freed or extra.get('reclaimed_ended_controller_pack_bytes')
                                       or old_delivery_bytes))
                atomic_json(history_marker,history)

        selected_ended = None
        sealed_idle = 0
        ended_cleanup_needs_joint_sample = False
        active_reconcile_checked = False
        if scoped:
            molecule = Path(pbs_runs).resolve()
            namespace = Path(active_namespace).resolve()
            if (namespace.parent != molecule or not is_molecule_directory(molecule)
                    or not any(molecule == Path(root).resolve() for root in roots)):
                return dict(status='CLEANUP_SCOPE_UNAVAILABLE')
            scratch = lock.parent
            if not any(scratch.is_relative_to(Path(root).resolve()) for root in roots):
                extra['reclaimed_shared_metadata_bytes'] = _compact_metadata_root(
                    molecule/'cache/preparation-metadata',scratch,exclusions,
                    getattr(_storage_thread,'stop',None),live=True)
                publish_progress('SHARED_METADATA')
            # The regular candidate-end path removes acknowledged copies.
            # Use the existing fallback cadence for both broad active
            # reconciliation and active legacy delivery archives.
            reconcile_marker = Path(policy['sample_path']).with_name('STORAGE_ACTIVE_RECONCILE.json')
            try:
                before_reconcile=reconcile_marker.stat()
                previous_reconcile = json.loads(reconcile_marker.read_bytes())
            except (OSError,ValueError):
                before_reconcile=None
                previous_reconcile = {}
            if not isinstance(previous_reconcile,dict):
                previous_reconcile = {}
            active_reconcile_checked = (not storage_stopping() and (
                previous_reconcile.get('namespace') != str(namespace)
                or previous_reconcile.get('epoch',0)==0
                or before_reconcile is None
                or fixed_sample_age(reconcile_marker,before_reconcile,previous_reconcile,
                                    max_age=1800,clock_field='maintenance_clock',epoch_field='epoch') is None))
            actual_pressure=(measured.get('reason') in ('STORAGE_LIMIT_REACHED','FILESYSTEM_SPACE_LOW')
                             or type(measured.get('used_bytes')) is int and
                             measured['used_bytes']>=independent_reserve_boundary(policy['limit_bytes'],measured))
            from .rpe_pbs_delivery_retention import compact, shared_repair_pending
            extra['reclaimed_delivery_bytes'] = 0
            for part in (sorted(namespace.glob('independent-search/parts/*'))
                         if active_reconcile_checked or actual_pressure else ()):
                if storage_stopping():
                    break
                if (not (part/'preparation/BUNDLE_CACHE.jsonl').is_file()
                        or _overlaps_exclusion(part,exclusions)
                        or _overlaps_exclusion(molecule/'cache/artifacts',exclusions)
                        or _overlaps_exclusion(molecule/'archives/delivery-cache',exclusions)):
                    continue
                try:
                    for _ in range(2):
                        if storage_stopping():
                            break
                        archived = compact(part,max_bundles=24,apply=True,active=True,
                                           reconcile_shared=bool(target_bytes),throttle_shared=True,
                                           completion_only=not actual_pressure)
                        net = max(0,archived.get('net_bytes',0))
                        extra['reclaimed_delivery_bytes'] += net
                        publish_progress('DELIVERY_CACHE')
                        if not net:
                            break
                except (OSError, ValueError, KeyError, TypeError, sqlite3.Error, subprocess.SubprocessError):
                    continue
            active_delivery_bytes=extra['reclaimed_delivery_bytes']
            # Rotation exists only for historical repairs. Do not keep
            # traversing every old RUN when ordinary completion cleanup
            # already handles the current namespace.
            history_marker = lock.with_name('STORAGE_ENDED_CLEANUP.json')
            try:
                history = json.loads(history_marker.read_bytes())
                if not isinstance(history,dict):
                    history = {}
            except (OSError, ValueError):
                history = {}
            if (periodic_history or target_bytes > sum(extra.values())) and not storage_stopping():
                ended = []
                history_changed=False
                clock=stamp();now=clock['epoch']
                for run in molecule.iterdir():
                    if run == namespace or not run_molecule(run) or _overlaps_exclusion(run,exclusions):
                        continue
                    generation = _ended_namespace_generation(run)
                    if generation is None:
                        continue
                    name=str(run)
                    previous = history.get(name,{})
                    if not isinstance(previous,dict) or previous.get('generation')!=generation:
                        previous = dict(generation=generation,epoch=0,complete=False)
                    if previous.get('made_progress') is False and _sealed_since_idle_visit(run):
                        # The last visit of this generation found nothing and
                        # the RUN was sealed after it. Another visit would only
                        # write the mutation marker and so break the seal.
                        sealed_idle += 1
                        continue
                    previous_clock=previous.get('maintenance_clock') or {}
                    comparable=(isinstance(previous_clock,dict) and previous_clock.get('clock_id')==clock['clock_id']
                                and type(previous_clock.get('monotonic')) in (int,float)
                                and 0<=previous_clock['monotonic']<=clock['monotonic'])
                    checked=previous_clock['monotonic'] if comparable else 0
                    # Remember last detailed measurements only as an advisory
                    # ordering hint. A joint du of the whole molecule has no
                    # per-RUN totals; it must not erase useful prior ordering.
                    subtotal=(measured.get('root_subtotals') or {}).get(name,{})
                    size=subtotal.get('bytes') if isinstance(subtotal,dict) else None
                    if type(size) is int and size>=0:
                        previous=dict(previous,observed_bytes=size,observed_epoch=now)
                        if previous!=history.get(name):
                            history[name]=previous
                            history_changed=True
                    elif (type(previous.get('observed_bytes')) is int and previous['observed_bytes']>=0
                          and type(previous.get('observed_epoch')) in (int,float)
                          and 0<=now-previous['observed_epoch']<86400):
                        size=previous['observed_bytes']
                    else:size=0
                    # A complete pass with no more verified savings is cold;
                    # a partial pass gets another turn after the other RUNs.
                    delay = 21600 if previous.get('complete') else 300 if previous.get('made_progress') else 1800
                    if not comparable or clock['monotonic']-checked >= delay:
                        # Largest previously unscanned namespace first, then
                        # rotate by last check so small RUNs cannot starve.
                        ended.append((checked,-size,name,generation))
                if ended and measured.get('historical_mutations') and not actual_pressure and not periodic_history:
                    # A write to any of these RUNs invalidates the admission
                    # subtotal for every pending job. Keep it usable while
                    # the sampler obtains a joint measurement for cleanup.
                    ended_cleanup_needs_joint_sample = True
                    ended = []
                if history_changed and not ended:
                    atomic_json(history_marker,history)
                if ended:
                    _, _, name, generation = min(ended)
                    selected_ended = Path(name)
                    old = history.get(name,{})
                    remembered = ({k:old[k] for k in ('observed_bytes','observed_epoch') if k in old}
                                  if isinstance(old,dict) and old.get('generation')==generation else {})
                    history[name] = dict(remembered,generation=generation,epoch=now,
                                         maintenance_clock=clock,complete=False)
                    atomic_json(history_marker,history)
                    mutations.enter_context(historical_storage_mutation(selected_ended))
                    old_delivery_progress = False
                    old_delivery_bytes = 0
                    extra['reclaimed_ended_controller_pack_bytes']=(
                        _compact_ended_controller_packs(selected_ended,lock.parent,exclusions)
                        if not any(lock.parent.resolve().is_relative_to(Path(root).resolve()) for root in roots)
                        else 0)
                    publish_progress('ENDED_CONTROLLER_PACKS')
                    for part in sorted(selected_ended.glob('independent-search/parts/*')):
                        if storage_stopping():
                            break
                        if (not ((part/'preparation/BUNDLE_CACHE.jsonl').is_file() or
                                 (part/'distributed/artifacts').is_dir())
                                or _overlaps_exclusion(part,exclusions)
                                or _overlaps_exclusion(molecule/'cache/artifacts',exclusions)
                                or _overlaps_exclusion(molecule/'archives/delivery-cache',exclusions)):
                            continue
                        try:
                            # Continue a proven saving in the same bounded
                            # maintenance pass. Stop on no progress, not just
                            # an arbitrary 24-item batch and a 30-minute wait.
                            while not storage_stopping():
                                archived = compact(part,max_bundles=24,apply=True,preserve_referenced=True)
                                net = max(0,archived.get('net_bytes',0))
                                extra['reclaimed_delivery_bytes'] += net
                                old_delivery_bytes += net
                                old_delivery_progress |= bool(net) or shared_repair_pending(part)
                                publish_progress('ENDED_DELIVERY_CACHE')
                                if not net or not periodic_history and sum(extra.values()) >= target_bytes:
                                    break
                        except (OSError,ValueError,KeyError,TypeError,sqlite3.Error,subprocess.SubprocessError):
                            # A still-owned or changed original must remain.
                            old_delivery_progress = True
            # Completion already removes acknowledged copies immediately.
            # The broad fallback sweep catches omissions, not every poll.
            if active_reconcile_checked and not storage_stopping():
                reconciled = _reconcile_transferred_workspaces(policy,spools)
                # Continue promptly if the fallback actually found omissions.
                saved = bool(reconciled.get('copied_files') or reconciled.get('shared_bytes') or active_delivery_bytes)
                checked_clock=stamp()
                atomic_json(reconcile_marker,dict(namespace=str(namespace),epoch=0 if saved else checked_clock['epoch'],
                            **({} if saved else dict(maintenance_clock=checked_clock))))
                publish_progress('ACTIVE_RECONCILE',**{k:v for k,v in reconciled.items() if k!='status'})
            else:
                candidates = []
            selected_namespaces = ([namespace] if active_reconcile_checked else []) + (
                [selected_ended] if selected_ended else [])
            independent = [p for run in selected_namespaces
                           for p in run.glob('independent-search/parts/*/worker')]
            candidates.extend(independent)
            if selected_ended:
                candidates.extend(selected_ended.glob('workers/*'))
            if not target_bytes or storage_stopping():
                result = dict(reconciled or dict(status='CHECKED',copied_files=0,shared_files=0,shared_bytes=0),
                              active_reconcile_checked=active_reconcile_checked,**extra)
                if sealed_idle:
                    result['ended_namespaces_sealed_idle'] = sealed_idle
                if periodic_history and selected_ended is not None and not storage_stopping():
                    result['ended_namespace_checked'] = str(selected_ended)
                    shared = share_independent_q3_copies(
                        selected_ended.glob('independent-search/parts/*/worker'), roots, float('inf'),
                        excluded=exclusions)
                    result['shared_files'] += shared['files']
                    result['shared_bytes'] += shared['bytes']
                    compact_history(result, float('inf'))
                if storage_stopping():
                    if _scoped_storage_child_pending((owner,)):
                        result.update(status='CLEANUP_DEFERRED', reason='STORAGE_CHILD_EXIT_UNCONFIRMED')
                    else:
                        result['status'] = 'INTERRUPTED'
                return result
        shared = share_independent_q3_copies(independent, roots, target_bytes, excluded=exclusions)
        used = measured['used_bytes']
        goal = max(0, used-target_bytes)
        reconciled = reconciled or dict(copied_files=0, shared_files=0, shared_bytes=0)
        estimated = max(0, used-shared['bytes']-reconciled['shared_bytes']-sum(extra.values()))
        estimated, removed = _reclaim(candidates, roots, estimated, goal,
            du_timeout=du_timeout, excluded_paths=exclusions, remeasure=False)
        pack_bytes = 0
        if estimated > goal:
            pack_bytes = _share_transferred_git_packs(candidates, roots, estimated-goal, excluded=exclusions)
            estimated = max(0, estimated-pack_bytes)
        evicted = 0
        # Split subtotals can count shared inodes several times. Only an
        # accurate measurement may trigger eviction of reusable checkpoints.
        caches = [] if independent_estimate else list(cache_directories)
        if pbs_runs and not independent_estimate:
            if is_molecule_directory(Path(pbs_runs)):
                caches.append(Path(pbs_runs)/'cache/dp')
            for pattern in ('*/independent-search/parts/dp-cache', '*/independent-search/parts/*/dp-cache'):
                paths = Path(pbs_runs).glob(pattern)
                caches.extend(path for path in paths if not scoped or any(path.is_relative_to(run) for run in selected_namespaces))
        for path in dict.fromkeys(map(Path,caches)):
            if estimated <= goal or storage_stopping():
                break
            try:
                path = path.resolve()
                if (_overlaps_exclusion(path, exclusions) or not path.is_dir()
                        or not any(path.is_relative_to(Path(root).resolve()) for root in roots)):
                    continue
                cache_size = _used_bytes([str(path)], timeout=du_timeout)
                # Do not repeatedly erase a useful cache to chase an
                # unreachable proactive low watermark dominated by old
                # RUNs. Under actual admission pressure the usual eviction
                # still applies, even if it can only recover part of the gap.
                if (scoped and estimated-goal>cache_size
                        and measured.get('reason')!='FILESYSTEM_SPACE_LOW'
                        and (measured.get('filesystem_free_bytes') is None or
                             measured['filesystem_free_bytes']>=measured.get('filesystem_min_free_bytes',0))
                        and measured['used_bytes']<independent_reserve_boundary(policy['limit_bytes'],measured)):
                    continue
                cache = PrefixStore(path)
                evicted += cache.reclaim(cache_size-(estimated-goal))
                estimated = max(0, estimated-cache.last_evicted_bytes)
            except (OSError, ValueError, subprocess.SubprocessError):
                continue
        result = dict(status='CHECKED', copied_files=removed+reconciled['copied_files'],
                      shared_files=shared['files']+reconciled['shared_files'],
                      shared_bytes=shared['bytes']+pack_bytes+reconciled['shared_bytes'],
                      evicted_prefix_checkpoints=evicted, **extra)
        publish_progress('CURRENT_AND_SELECTED_HISTORY',**{k:v for k,v in result.items() if k!='status' and k not in extra})
        if not storage_stopping():
            if periodic_history and selected_ended is not None:
                compact_history(result, float('inf'))
            elif (pbs_runs and (not scoped or selected_ended is not None) and estimated > goal
                  and policy.get('reclaim_ended_provider_sources') is True):
                compact_history(result, estimated-goal)
        if scoped:
            result['active_reconcile_checked'] = active_reconcile_checked
            if periodic_history and selected_ended is not None:
                result['ended_namespace_checked'] = str(selected_ended)
        if sealed_idle:
            result['ended_namespaces_sealed_idle'] = sealed_idle
        if ended_cleanup_needs_joint_sample:
            result['ended_cleanup_needs_joint_sample'] = True
        if storage_stopping():
            result['status'] = 'INTERRUPTED'
        return result



class BackgroundStorage:
    """Use the existing measured-admission and reclamation paths off the poll lane.

    A stale/missing measurement never authorizes new work. Cleanup estimates
    are diagnostic only; transfer and receipt polling need not wait for them.
    """
    def __init__(self, policy, *, spools=(), cache_directories=()):
        self.policy = policy
        self.spools = spools
        self.caches = cache_directories
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='rpe-storage')
        self.stop = threading.Event()
        self.sample = self.cleanup = None
        self.measured = None
        self.measured_at = float('-inf')
        self.cleanup_error = None
        self.cleanup_after = float('-inf')
        self.physical_pressure = False

    def _run(self, operation, *args, **kwargs):
        previous = getattr(_storage_thread, 'stop', None)
        set_storage_stop_event(self.stop)
        try:
            return operation(*args, **kwargs)
        finally:
            set_storage_stop_event(previous)

    def poll(self):
        now = time.monotonic()
        if self.cleanup is not None and self.cleanup.done():
            try:
                result = self.cleanup.result()
                self.cleanup_error = None
                if _cleanup_on_completion(self.policy):
                    self.cleanup_after = now + 300
                elif not isinstance(result, dict) or not any(result.get(key, 0) for key in
                        ('copied_files', 'shared_files', 'shared_bytes', 'evicted_prefix_checkpoints')):
                    self.cleanup_after = now + 60
                else:
                    self.cleanup_after = float('-inf')
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                self.cleanup_error = str(error)
                self.cleanup_after = now + 60
            self.cleanup = None
        if self.sample is not None and self.sample.done():
            fresh = False
            try:
                observation=self.sample.result()
                available = observation.get('reason') != 'STORAGE_MEASUREMENT_PENDING'
                fresh = available and not observation.get('measurement_in_progress')
                if available or self.measured is None:
                    self.measured=observation
                    self.measured_at=now-observation.get('measurement_age_seconds',0)
            except (OSError, ValueError, subprocess.SubprocessError):
                self.measured = None
                self.measured_at = now
            self.sample = None
            if fresh and self.measured:
                free = self.measured.get('filesystem_free_bytes')
                pressure = free is not None and free < self.measured.get('filesystem_min_free_bytes', 0)
                newly_low = pressure and not self.physical_pressure
                self.physical_pressure = pressure
                if (self.cleanup is None and (now >= self.cleanup_after or newly_low)
                        and (_cleanup_on_completion(self.policy)
                             or duplicate_reclaim_target(self.measured))):
                    self.cleanup = self.pool.submit(self._run, reclaim_from_measurement, self.policy, self.measured,
                        spools=self.spools, cache_directories=self.caches, du_timeout=10)
        if self.sample is None and now-self.measured_at >= .8*SAMPLE_SECONDS:
            self.sample = self.pool.submit(self._run, report, self.policy, spools=self.spools,
                cache_directories=self.caches, proactive=True, measurement_only=True, refresh=True,nonblocking=True)
        age=now-self.measured_at
        if self.measured is None:
            return dict(limit_bytes=self.policy['limit_bytes'], used_bytes=None, accepting_new_jobs=False,
                        reason='STORAGE_MEASUREMENT_PENDING')
        if age>=SAMPLE_SECONDS:
            value=reusable_low_water_sample(self.policy,self.measured,age)
            if value is None:
                return dict(limit_bytes=self.policy['limit_bytes'], used_bytes=None, accepting_new_jobs=False,
                            reason='STORAGE_MEASUREMENT_PENDING')
        else:
            value = dict(self.measured)
            # Low physical space is checked at every offer, independently of
            # the age of the logical usage sample.
            try:
                roots=[Path(root) for root in self.policy['roots'] if Path(root).exists()]
                if roots:
                    free=min(shutil.disk_usage(root).free for root in roots)
                    value['filesystem_free_bytes']=free
                    if free<value.get('filesystem_min_free_bytes',self.policy['limit_bytes']//10):
                        value.update(accepting_new_jobs=False,reason='FILESYSTEM_SPACE_LOW')
            except OSError:
                value.update(accepting_new_jobs=False,reason='STORAGE_MEASUREMENT_PENDING')
        if self.cleanup_error is not None:
            value['cleanup_error'] = self.cleanup_error
        return value

    def close(self):
        from .rpe_pbs_attempt_control import wait_optional_shutdown

        self.stop.set()
        running = {kind: (future,) for kind, future in (('sample', self.sample), ('cleanup', self.cleanup))
                   if future is not None}
        wait_optional_shutdown('background-storage', None, self.pool, running,
                               pending_groups=pending_storage_child_groups)


_Q3_RESULT_COPY_NAMES = ('RESULT.json', 'API_RETURN.json')
_Q3_COPY_SWEEP_BYTES = 1024**3


def _q3_copy_attempt(spool, job, attempt):
    if not (re.fullmatch(r'[a-zA-Z0-9_-]{1,128}', job)
            and re.fullmatch(r'[a-zA-Z0-9_-]{1,128}', attempt)):
        return None
    directory = spool/job/attempt
    if directory.resolve() != directory:
        return None
    marker, assignment_path = (directory/name for name in ('WORKER_STATE.json', 'ASSIGNMENT.json'))
    if marker.is_symlink() or assignment_path.is_symlink():
        return None
    if json.loads(marker.read_bytes()).get('state') != 'TRANSFERRED':
        return None
    assignment = json.loads(assignment_path.read_bytes())
    if (assignment['job_id'], assignment['attempt_id']) != (job, attempt):
        return None
    if assignment['request']['route']['kind'] in ('preparation', 'artificial'):
        return None
    if not (directory/'OUTCOME.json').is_file() or not (directory/'PROCESS_RETURN.json').is_file():
        return None
    return directory, assignment['request_sha256']


def share_independent_q3_copies(spools, roots, target, *, attempt=None, excluded=(), controller_run=None):
    """Share immutable result bytes with the local independent controller.

    A local ACCEPTED+adopted receipt is sufficient to prove a second copy is
    redundant on the same filesystem. No central network transfer or login
    node hashing is needed; both old locators remain readable.
    """
    files = reclaimed = 0
    if target <= 0:
        return dict(files=files, bytes=reclaimed)
    monitored = [Path(root).resolve() for root in roots]
    stop = getattr(_storage_thread, 'stop', None)
    for spool in sorted(set(map(Path, spools))):
        if spool.resolve() != spool or not any(spool.is_relative_to(root) for root in monitored):
            continue
        part = Path(controller_run) if controller_run is not None else spool.parent
        if (part.resolve() != part or not any(part.is_relative_to(root) for root in monitored)
                or _overlaps_exclusion(part/'jobs', excluded)):
            continue
        try:
            database = ledger_path(part, write=False)
            if not database.is_file() or database.resolve() != database:
                continue
            with closing(sqlite3.connect(database.as_uri()+'?mode=ro', uri=True, timeout=1)) as db:
                if attempt is None:
                    markers = spool.glob('*/*/WORKER_STATE.json')
                elif attempt.parent.parent == spool:
                    markers = (attempt/'WORKER_STATE.json',)
                else:
                    continue
                for marker in markers:
                    if stop is not None and stop.is_set():
                        return dict(files=files, bytes=reclaimed)
                    job, attempt_id = marker.parent.parent.name, marker.parent.name
                    try:
                        original = _q3_copy_attempt(spool, job, attempt_id)
                        if original is None:
                            continue
                        directory, request_sha = original
                        sql = """SELECT method FROM jobs WHERE job_id=? AND attempt_id=?
                            AND request_sha256=? AND state='ACCEPTED' AND adopted_epoch IS NOT NULL
                            AND completion_sha256 IS NOT NULL"""
                        if controller_run is not None:
                            sql += " AND host_id='local'"
                        row = db.execute(sql, (job, attempt_id, request_sha)).fetchone()
                        if not row or not re.fullmatch(r'[a-zA-Z0-9_:-]+', row[0]):
                            continue
                        lock = directory/'WORKER_PROCESS.lock'
                        if not stat.S_ISREG(lock.lstat().st_mode):
                            continue
                        with lock.open('rb') as owner:
                            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            if _q3_copy_attempt(spool, job, attempt_id) != original:
                                continue
                            # Both compact and older Q3 adapters publish durable
                            # top-level evidence as well as their nested raw files.
                            paths = [Path(name) for name in ('OUTCOME.json','COLLECTED_OUTCOME.json','CASE_INPUTS.json')]
                            paths += [Path(job)/name for name in (*_Q3_RESULT_COPY_NAMES,'FINITE_SUPPORT.json')]
                            for relative in paths:
                                path = directory/relative
                                source = part/'jobs'/row[0]/job/relative
                                if (path.resolve()!=path or source.resolve()!=source
                                        or _overlaps_exclusion(path, excluded) or _overlaps_exclusion(source, excluded)):
                                    continue
                                try:
                                    left, right = source.lstat(), path.lstat()
                                except FileNotFoundError:
                                    continue
                                if (not stat.S_ISREG(left.st_mode) or not stat.S_ISREG(right.st_mode)
                                    or left.st_dev != right.st_dev or left.st_ino == right.st_ino
                                    or left.st_size != right.st_size or right.st_nlink != 1):
                                    continue
                                with source.open('rb') as a, path.open('rb') as b:
                                    if hashlib.file_digest(a,'sha256').digest()!=hashlib.file_digest(b,'sha256').digest():
                                        continue
                                # Reading may change atime, not the immutable content identity.
                                def identity(info):
                                    return (info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_nlink)
                                if identity(source.stat())!=identity(left) or identity(path.stat())!=identity(right):
                                    continue
                                temporary=path.with_name('.share-'+uuid.uuid4().hex)
                                try:
                                    os.link(source,temporary)
                                    os.replace(temporary,path)
                                finally:
                                    temporary.unlink(missing_ok=True)
                                files+=1;reclaimed+=right.st_blocks*512
                                if reclaimed>=target:
                                    return dict(files=files,bytes=reclaimed)
                    except (OSError,ValueError,KeyError,TypeError):
                        continue
        except sqlite3.Error:
            continue
    return dict(files=files,bytes=reclaimed)


def q3_result_copy_inventory(profile, spools):
    """List only known Q3 copies for comparison with the central ledger."""
    roots = [Path(root).resolve() for root in profile['storage_limit']['roots']]
    items = []
    for spool in sorted(set(map(Path, spools))):
        if spool.resolve() != spool or not any(spool.is_relative_to(root) for root in roots):
            continue
        for marker in spool.glob('*/*/WORKER_STATE.json'):
            job, attempt = marker.parent.parent.name, marker.parent.name
            try:
                result = _q3_copy_attempt(spool, job, attempt)
                if result is None:
                    continue
                directory, request_sha256 = result
                for name in _Q3_RESULT_COPY_NAMES:
                    path = directory/job/name
                    if path.resolve() != path or not path.is_file():
                        continue
                    info = path.stat()
                    if info.st_nlink == 1:
                        items.append(dict(spool=str(spool), job=job, attempt=attempt, name=name,
                                          size=info.st_size, blocks=info.st_blocks*512,
                                          request_sha256=request_sha256))
            except (OSError, KeyError, ValueError, TypeError):
                continue
    return items


def reclaim_q3_result_copies(profile, spools, proofs, target):
    """Retire only byte-identical copies once worker ownership has closed."""
    if target <= 0:
        return dict(files=0, bytes=0)
    policy = profile['storage_limit']
    roots = [Path(root).resolve() for root in policy['roots']]
    allowed = set(map(Path, spools))
    removed = size = 0
    lockfile = Path(policy['sample_path']).with_suffix('.lock')
    with lockfile.open('r+b') as storage_lock:
        fcntl.flock(storage_lock, fcntl.LOCK_EX)
        for row in proofs:
            spool = Path(row['spool'])
            name = row['name']
            if (spool not in allowed or spool.resolve() != spool or name not in _Q3_RESULT_COPY_NAMES
                    or not any(spool.is_relative_to(root) for root in roots)):
                continue
            try:
                result = _q3_copy_attempt(spool, row['job'], row['attempt'])
                if result is None:
                    continue
                directory, request_sha256 = result
                if request_sha256 != row['request_sha256']:
                    continue
                lock_path = directory/'WORKER_PROCESS.lock'
                if not stat.S_ISREG(lock_path.lstat().st_mode):
                    continue
                with lock_path.open('rb') as execution_lock:
                    fcntl.flock(execution_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    if _q3_copy_attempt(spool, row['job'], row['attempt']) != result:
                        continue
                    path = directory/row['job']/name
                    if path.resolve() != path:
                        continue
                    before = path.lstat()
                    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_size != row['size']:
                        continue
                    with path.open('rb') as stream:
                        if hashlib.file_digest(stream, 'sha256').hexdigest() != row['sha256']:
                            continue
                    after = path.lstat()
                    if (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns) != (
                            before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns):
                        continue
                    path.unlink()
                    removed += 1
                    size += before.st_blocks*512
                    if size >= target:
                        break
            except (OSError, KeyError, ValueError, TypeError):
                continue
    return dict(files=removed, bytes=size)


def _ended_pbs_rpc_pairs(namespace):
    """Find candidate completion replays in closed allocation directories."""
    root = Path(namespace)/'allocations'
    for session in sorted(root.glob('*')):
        terminal = session/'SESSION_END.json'
        if (not re.fullmatch(r'[a-f0-9]{32}', session.name) or session.resolve() != session
                or terminal.is_symlink() or not terminal.is_file()):
            continue
        for request in sorted((session/'requests').glob('*.json')):
            if not re.fullmatch(r'(?:complete-[a-f0-9]{20}-)?[a-f0-9]{32}', request.stem):
                continue
            response = session/'responses'/request.name
            try:
                if request.resolve() != request or response.resolve() != response:
                    continue
                incoming, outgoing = request.stat(), response.stat()
                if not (stat.S_ISREG(incoming.st_mode) and stat.S_ISREG(outgoing.st_mode)
                        and incoming.st_nlink == outgoing.st_nlink == 1 and outgoing.st_size <= 4096):
                    continue
                reply = json.loads(response.read_bytes())
                result = reply.get('result') or {}
                if reply.get('ok') is True and result.get('ok') is True and type(result.get('duplicate')) is bool:
                    yield request, response, incoming.st_blocks*512+outgoing.st_blocks*512
            except (OSError, ValueError, AttributeError):
                continue


def pbs_completion_copy_inventory(namespace):
    return [(request.parents[1].name, request.stem, size)
            for request, _, size in _ended_pbs_rpc_pairs(namespace)]


def reclaim_pbs_completion_copies(profile, namespace, proof, adopted, target):
    """Reclaim matched successful RPC pairs after the central result was adopted."""
    from .rpe_q3_worker import digest

    policy = profile['storage_limit']
    namespace = Path(namespace)
    if namespace.resolve() != namespace or not any(namespace.is_relative_to(Path(root).resolve())
                                                     for root in policy['roots']):
        return dict(pairs=0, bytes=0)
    removed = size = 0
    proof = {(row['token'],row['request_id']):row for row in proof}
    with Path(policy['sample_path']).with_suffix('.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for request, response, pair_size in _ended_pbs_rpc_pairs(namespace):
            key = request.parents[1].name, request.stem
            saved = proof.get(key)
            if saved is None:
                continue
            try:
                incoming = json.loads(request.read_bytes())
                outgoing = json.loads(response.read_bytes())
                value = incoming['payload']
                if (incoming['endpoint'] != '/v1/complete' or incoming['request_id'] != key[1]
                        or digest(incoming) != saved['request_sha256'] or outgoing != saved['response']
                        or value['host_id'] != profile['host_id']):
                    continue
                owner = '|'.join(value[k] for k in ('job_id','attempt_id','request_sha256'))
                if owner not in adopted or digest(value['files']) != adopted[owner]:
                    continue
                request.unlink()
                response.unlink()
                removed += 1
                size += pair_size
                if size >= target:
                    break
            except (OSError, KeyError, ValueError, TypeError):
                continue
    return dict(pairs=removed, bytes=size)
