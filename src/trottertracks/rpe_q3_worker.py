"""Persistent pull worker for the coordinator's unchanged, source-bound Q3 adapter.

A detached per-attempt supervisor preserves adapter exit evidence if the network
or polling daemon disappears. An ambiguous launch is never retried elsewhere.
"""
from collections import deque
from copy import deepcopy
from .rpe_dry_check_recovery import dry_check_rejection, failed_dry_check_released
from .rpe_q3_evidence import COMPLETE as COMPLETE_Q3_OUTCOMES
from .rpe_q3_timing import RPCBackoffActive, RPCRetryBackoff, stamp, append as timing_append, read_lines as timing_read
from . import rpe_pbs_attempt_control as PBSAttempt
from . import rpe_local_audit_pilot as AuditPilot
from . import rpe_q3_resources as Resources
from . import rpe_worker_storage as Storage
from .rpe_readiness_io import NATIVE_READINESS_SECONDS
from .rpe_host_profiles import select_host_profile as _select_q3_profile, validate_adapter_profile, check_runtime_profile, fixed_q3_command
from . import rpe_preparation_worker as Preparation
from .rpe_preparation_artifacts import (PollArtifactInventory, Q3_ROUTE_REFERENCE, worker_cache, input_manifest,
                                        hchain_q3_hashes, resolve_hchain_q3)
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import fcntl
import hashlib
import json
import errno
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from uuid import UUID, uuid4


# Match the existing adapter: exact DP bounds may contain very long integers.
# Each mailbox/supervisor is a fresh process and cannot inherit its setting.
if hasattr(sys, 'set_int_max_str_digits'):
    sys.set_int_max_str_digits(0)


STATES = {'ASSIGNED', 'STARTING', 'RUNNING', 'UNKNOWN', 'COMPLETED_PENDING_TRANSFER', 'TRANSFERRED', 'SUPERSEDED'}
TERMINAL_RESOURCE_VERSION = 3
TRANSFER_RETRY_SECONDS = 15 * 60
TRANSFER_RETRY = 'PBS_TRANSFER_RETRY.json'
Q3_READINESS_CACHE_ENV = 'RPE_Q3_READINESS_CACHE_DIRECTORY'
# Dry-check headroom uses node CPU averaged over this window (seconds).
READINESS_CPU_AVERAGE_SECONDS = 60.


def pbs_backfill_tuning_path(work, job):
    key = hashlib.sha256(os.fsencode(work) + b'\x00' + job.encode()).hexdigest()[:32]
    return Path('/tmp') / f'rpe-pbs-backfill-{os.getuid()}-{key}.json'


def pbs_backfill_tuning(path, clock):
    """Read an expiring, node-local override for new admission decisions."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, 'rb') as stream:
            entry = os.fstat(fd)
            if entry.st_uid != os.getuid() or not stat.S_ISREG(entry.st_mode):
                return {}
            data = json.loads(stream.read(1024))
    except (OSError, ValueError):
        return {}
    if (not isinstance(data, dict)
            or set(data) - {'overlap_pilot'} != {'clock_id', 'until_monotonic', 'window_seconds', 'one_bit_growth'}
            or data['clock_id'] != clock['clock_id']
            or type(data['until_monotonic']) not in (int, float)
            or not 0 < data['until_monotonic'] - clock['monotonic'] <= 600
            or type(data['window_seconds']) is not int or not 60 <= data['window_seconds'] <= 180
            or type(data['one_bit_growth']) not in (int, float) or not 3 <= data['one_bit_growth'] <= 4
            or type(data.get('overlap_pilot', False)) is not bool):
        return {}
    return dict(dynamic_backfill_max_seconds=data['window_seconds'],
                q3_default_one_bit_growth=data['one_bit_growth'],
                **({'pbs_overlap_pilot': True} if data.get('overlap_pilot') else {}))


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), default=str).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def read(path):
    from .rpe_saved_report import read_saved_report

    return read_saved_report(path)


def atomic(path, value, *, publish_once=False):
    path = Path(path)
    temporary = path.with_name(f'{path.name}.tmp-{uuid4().hex}')
    stream = temporary.open('x')
    try:
        with stream:
            json.dump(value, stream, default=str, allow_nan=False)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        if publish_once:
            os.link(temporary, path)
            temporary.unlink()
        else:
            os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def diagnostic_atomic(path,value):
    """Optional resource telemetry must not kill a worker on ENOSPC."""
    try:
        atomic(path,value)
        return True
    except OSError as error:
        if error.errno not in (errno.ENOSPC,errno.EDQUOT):raise
        return False


def exclusive(path, value):
    atomic(path, value, publish_once=True)


def safe_id(value):
    if not isinstance(value, str) or not value or len(value) > 160 or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in value):
        raise ValueError('Unsafe job/attempt identifier')
    return value


def safe_relative(value):
    path = Path(value)
    if path.is_absolute() or not path.parts or any(p in ('.', '..') for p in path.parts):
        raise ValueError('Unsafe bundle/source path: ' + str(value))
    return path


def head(root):
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()


def process_alive(pid, marker):
    if type(pid) is not int or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        path = Path('/proc')/str(pid)
        if (path/'stat').read_bytes().rsplit(b')', 1)[-1].strip().startswith(b'D '):
            return None  # Neither a release proof nor a positive owner match.
        command = (path/'cmdline').read_bytes().decode(errors='replace')
        return str(marker) in command
    except (OSError, ProcessLookupError):
        return False


def launch_pids(attempt, *, include_adapter=False):
    """Yield recorded PIDs; an unreadable legacy marker still indicates possible ownership."""
    names = ('SUPERVISOR_STARTED.json', 'SUPERVISOR_LAUNCH.json')
    if include_adapter:
        names += ('WORKER_LAUNCH.json',)
    for name in names:
        try:
            marker = read(attempt / name)
        except FileNotFoundError:
            continue
        except ValueError:
            marker = None
        pid = marker.get('pid') if isinstance(marker, dict) else None
        yield pid if type(pid) is int and pid > 0 else None


_PROC = Path('/proc')
# One /proc walk serves every caller for this long. A worker can service
# many ended attempts per tick from dozens of threads; walking /proc once
# per call made those threads spin on the same scan (H8 2026-12-12: 49
# receipt threads, 127 ended attempts, ~1,300 processes, Q3 at ~1% of normal).
_SESSION_SCAN_SECONDS = 1.0
_session_scan_lock = threading.Lock()
_session_scan = (None, None)


def _process_session(stat_path):
    """Session id of a live (not zombie/dead) process, or None."""
    try:
        fields = stat_path.read_text().rsplit(')', 1)[1].split()
    except (FileNotFoundError, ProcessLookupError, IndexError):
        return None
    return None if fields[0] in ('Z', 'X') else int(fields[3])


def _session_members():
    """{session id: live member pids}, shared by all callers for a short time."""
    global _session_scan
    with _session_scan_lock:
        taken, members = _session_scan
        now = time.monotonic()
        if members is not None and now - taken < _SESSION_SCAN_SECONDS:
            return members
        members = {}
        for stat in _PROC.glob('[0-9]*/stat'):
            session = _process_session(stat)
            if session is not None:
                members.setdefault(session, set()).add(int(stat.parent.name))
        _session_scan = (now, members)
        return members


def session_has_live_members(session_id, *, exclude=()):
    if exclude:
        # Rare callers that exclude their own processes keep the exact
        # uncached walk: an excluded member may fork just after a shared one.
        return any(int(stat.parent.name) not in exclude and _process_session(stat) == session_id
                   for stat in _PROC.glob('[0-9]*/stat'))
    # Re-read only the listed members: a positive answer stays exact (a
    # member that exited since the shared walk is not counted).
    if any(_process_session(_PROC/str(pid)/'stat') == session_id
           for pid in _session_members().get(session_id, ())):
        return True
    # A session created after the shared walk has its leader (pid ==
    # session id) alive; check that exact process now instead of trusting
    # a snapshot taken before it existed. A live old member is never missed:
    # members of an ended session cannot reappear except through a new
    # leader, which this check sees.
    return _process_session(_PROC/str(session_id)/'stat') == session_id


def supervisor_session_ended(attempt):
    """A matching detached session with no live members cannot consume a slot."""
    try:
        started = read(attempt / 'SUPERVISOR_STARTED.json')
        launched = read(attempt / 'SUPERVISOR_LAUNCH.json')
        with (attempt / 'TRANSPORT_TIMING.jsonl').open() as stream:
            clock = json.loads(stream.readline())['clock_id']
        pid = started['pid']
        if (clock != stamp()['clock_id'] or type(pid) is not int or pid <= 0
                or launched['pid'] != pid or started.get('session_id', pid) != pid):
            return False
        adapter = attempt / 'WORKER_LAUNCH.json'
        if adapter.exists() and read(adapter).get('supervisor_pid') != pid:
            return False
        with (attempt / 'WORKER_PROCESS.lock').open('rb') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return not session_has_live_members(pid)
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return False


def resource_state(attempt, state):
    """Keep recovery ownership separate from CPU occupancy with exit evidence."""
    if state != 'UNKNOWN':
        return state
    if (attempt / PBSAttempt.OWNER).is_file():
        detail = read(attempt/'WORKER_STATE.json').get('detail', {})
        return 'EXITED' if detail.get('resource_released') is True else state
    for pid in launch_pids(attempt, include_adapter=True):
        if pid is None or process_alive(pid, attempt) is not False:
            return state
    if failed_dry_check_released(attempt):
        return 'EXITED'
    exit_receipt = attempt / 'PROCESS_RETURN.json'
    if exit_receipt.is_file():
        try:
            receipt = read(exit_receipt)
        except (OSError, ValueError):
            receipt = None  # An interrupted write cannot release a live slot.
        if isinstance(receipt, dict) and (
                type(receipt.get('returncode')) is int or type(receipt.get('signal')) is int):
            return 'EXITED'
    timing = attempt / 'TRANSPORT_TIMING.jsonl'
    if timing.is_file():
        try:
            with timing.open() as stream:
                original = json.loads(stream.readline()).get('clock_id', '')
            host, _, boot = original.partition(':')
            current_host, _, current_boot = stamp()['clock_id'].partition(':')
            if host == current_host and UUID(boot) != UUID(current_boot):
                return 'EXITED'
        except (ValueError, AttributeError):
            pass
    return 'EXITED' if supervisor_session_ended(attempt) else state


def saved_pbs_exit_proof(attempt, assignment, detail=None):
    """The persisted attempt-exit proof that already excluded tagged descendants.

    PBSAttempt.exit_evidence returns a proof only after the supervisor session
    ended and either a completed /proc scan found no process carrying the
    attempt tag, or the old reservation/keeper recorded its end after reaping
    its descendants. The worker then saves it with resource_released=True.
    """
    if detail is None:
        try:
            detail = (read(attempt/'WORKER_STATE.json') or {}).get('detail') or {}
        except (OSError, ValueError, AttributeError):
            return False
    proof = detail.get('pbs_attempt_exit') or {}
    return (detail.get('resource_released') is True and proof.get('session_ended') is True
            and all(proof.get(key) == assignment.get(key) for key in PBSAttempt.IDENTITY))


def observe_foreign_exit(worker, attempt, assignment, owner):
    """Report the prior reservation only. Never mutate or release its UNKNOWN."""
    reported = vars(worker).setdefault('_foreign_exits', {})
    if reported.get(attempt):
        return
    try:
        proof = PBSAttempt.exit_evidence(attempt, assignment, worker.profile, lambda _: False)
        confirmed = bool(proof and proof.get('session_ended') is True
                         and type(owner.get('supervisor_pid')) is int and owner['supervisor_pid'] > 0
                         and all(proof.get(k) == v for k, v in owner.items()))
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        confirmed = False
    if reported.get(attempt) == confirmed:
        return
    try:
        event(worker.profile, 'PBS_FOREIGN_ATTEMPT_EXIT', count=1, confirmed=confirmed,
              job_id=assignment['job_id'], attempt_id=assignment['attempt_id'],
              token=owner.get('token'), clock_id=owner['clock_id'])
    except OSError:
        return
    reported[attempt] = confirmed


def unknown_owner(attempt, assignment, detail):
    # Saved exit proofs contain the owner's clock. Reuse the same owner
    # lookup as capacity accounting, without probing the old reservation.
    if detail is not None and saved_pbs_exit_proof(attempt, assignment, detail):
        return detail['pbs_attempt_exit']
    return PBSAttempt.read(attempt/PBSAttempt.OWNER) or {}


def capacity_owner(attempt, assignment, detail, cache=None):
    # The PBS supervisor publishes the boot once per immutable attempt.
    # No prior-session I/O or repeated clock checks in the poll loop.
    if cache is not None and attempt in cache:
        return cache[attempt]
    try:
        owner = unknown_owner(attempt, assignment, detail)
    except OSError:
        return False, None  # keep capacity reserved and retry next time
    identity = PBSAttempt.foreign_clock(owner), owner
    if cache is not None and owner.get('clock_id'):
        cache[attempt] = identity
    return identity


def q3_resource_state(attempt, state, assignment, detail=None, *, identity=None):
    """Capacity observation, not proof of scientific attempt termination.

    An UNKNOWN Q3 without observed live processes need not occupy a slot
    forever. Existing process accounting and preparation rules remain intact.
    A saved attempt-exit proof is not re-scanned for tagged descendants: the
    capacity poll's asynchronous scan decides one tag per call and expires
    after 2 s, so on 2026-12-09 (H8-006) 62 stopped attempts with this proof
    kept 62 of 96 slots for hours.
    """
    if state != 'UNKNOWN':
        return resource_state(attempt,state)
    foreign, owner = identity or capacity_owner(attempt, assignment, detail)
    if owner is None:
        return 'UNKNOWN'
    if foreign:
        return 'EXITED'  # no local capacity, no change to the attempt
    if Preparation.is_preparation(assignment):
        return resource_state(attempt,state)
    for pid in launch_pids(attempt, include_adapter=True):
        if pid is None or process_alive(pid, attempt) is not False:
            return 'UNKNOWN'
    if saved_pbs_exit_proof(attempt, assignment, detail):
        return 'EXITED'
    if owner and PBSAttempt.detached_child_remains(owner, wait=False):
        return 'UNKNOWN'
    return 'EXITED'


def startup_rss_observation(attempt, assignment, sample, observed, identity, previous):
    """Use distinct samples of the executing body, with a fresh growth margin."""
    preparation = Preparation.is_preparation(assignment)
    # The preparation body is a child of the adapter. The Q3 body can run
    # inside the adapter, but the supervisor alone never qualifies.
    if sample.get('sampled_pids', 0) < (3 if preparation else 2):
        return None
    when, rss = observed['monotonic'], sample['rss_bytes']
    if previous is not None and previous[0] == identity:
        _, then, previous_rss, growth = previous
        elapsed = when - then
        if 0 <= elapsed < AuditPilot.MONITOR_INTERVAL:
            return previous
        if AuditPilot.MONITOR_INTERVAL <= elapsed <= Resources.PSS_SAMPLE_MAX_AGE:
            if previous_rss is None:
                return identity, when, rss, None
            margin = AuditPilot.needed_headroom([(then, -previous_rss), (when, -rss)]) - AuditPilot.PBS_MEMORY_FLOOR
            return identity, when, rss, max(growth or 0, margin)
    request = assignment['request']
    if request.get('route', {}).get('kind') == 'hchain_scoped_q3':
        try:
            marker = PBSAttempt.read(attempt/'HCHAIN_STARTED.json')
            allocation = [dict(m=m, N_X=nx, N_Y=ny)
                          for m, (nx, ny) in enumerate(zip(request['N_X'], request['N_Y'], strict=True))]
            if (marker and marker['request_id'] == assignment['job_id'] == request['request_id']
                    and marker['identity']['configuration_id'] == request['configuration_id']
                    and marker['identity']['allocation'] == allocation):
                # This fixed receipt has no monotonic timestamp. Take both RSS
                # samples after the worker has seen it on this owned launch.
                return identity, when, None, None
        except (OSError, KeyError, ValueError, TypeError):
            pass
    stages, start = (('JOB_STAGES.jsonl', 'PREPARATION_BODY_START') if preparation
                     else ('Q3_BODY_TIMING.jsonl', 'Q3_BODY_START'))
    try:
        if any(row.get('event') == start and row.get('clock_id') == observed['clock_id']
               and type(row.get('monotonic')) in (int, float) and row['monotonic'] <= when
               for row in timing_read(attempt/stages, expand_queue=False)):
            return identity, when, rss, None
    except (OSError, ValueError, AttributeError):
        pass
    return None


def event(profile, name, **detail):
    value = dict(stamp(), event=name, host_id=profile['host_id'], **detail)
    path = Path(profile['work_dir']) / 'WORKER_EVENTS.jsonl'
    try:
        with path.open('a') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            stream.write(json.dumps(value, default=str) + '\n'); stream.flush()
    except OSError as error:
        if error.errno not in (errno.ENOSPC,errno.EDQUOT):raise


def save_state(attempt, state, **detail):
    if state not in STATES:
        raise ValueError('Invalid worker state')
    value = dict(stamp(), state=state, detail=detail)
    atomic(Path(attempt) / 'WORKER_STATE.json', value)
    return value


def select_host_profile(profile, assignment):
    return Preparation.select_preparation_profile(profile, assignment) if Preparation.is_preparation(assignment) else _select_q3_profile(profile, assignment)


def validate_assignment(profile, assignment, *, runtime_cache=None):
    """Verify scientific content before resolving the host's execution paths."""
    base_profile = profile
    profile = select_host_profile(profile, assignment)
    if Preparation.is_preparation(assignment):
        import inspect
        kwargs = ({'runtime_cache': runtime_cache} if runtime_cache is not None and
                  'runtime_cache' in inspect.signature(Preparation.current_preparation_fingerprint).parameters else {})
        Preparation.current_preparation_fingerprint(assignment, base_profile, **kwargs)
        return deepcopy(assignment['request'])
    root = Path(profile['root']).resolve()
    request = assignment['request']
    if digest(request) != assignment['request_sha256']:
        raise ValueError('Request SHA256 differs')
    if request['request_id'] != assignment['job_id']:
        raise ValueError('Scientific job ID differs')
    if request['method'] != assignment['method']:
        raise ValueError('Method differs')
    manifest = assignment['source_manifest']
    if head(root) != manifest['commit']:
        raise ValueError('Worker HEAD differs from fixed SOURCE')
    for name, expected in manifest['files'].items():
        path = root / safe_relative(name)
        if not path.is_file() or getattr(Preparation,'fixed_file_sha',
            lambda p:hashlib.sha256(p.read_bytes()).hexdigest())(path)!=expected:
            raise ValueError('Worker SOURCE hash differs: ' + name)
    hashes = assignment.get('input_hashes', [])
    if hashes:
        from . import rpe_q3_coordinator as coordinator
        keys = [(row['commit'], row['path']) for row in hashes]
        for _, path in keys:
            safe_relative(path)
        if verify_batch := getattr(coordinator, 'fixed_git_blob_hashes', None):
            observed = verify_batch(root, keys)
        else:
            # Older pinned coordinators still support the per-locator path.
            verify_one = getattr(coordinator, 'fixed_git_blob_sha',
                lambda root, commit, path: hashlib.sha256(subprocess.check_output(
                    ['git', 'show', commit + ':' + path], cwd=root)).hexdigest())
            observed = {key: verify_one(root, *key) for key in keys}
        for key, locator in zip(keys, hashes, strict=True):
            if observed[key] != locator['sha256']:
                raise ValueError('Fixed input hash differs: ' + locator['path'])
    resolved = resolve_hchain_q3(deepcopy(request), profile)
    rule = resolved['route']
    rule['interpreter'] = profile['interpreter']
    if rule['kind'] != 'artificial':
        commit = rule['view_commit']
        view = Path(profile['route_views'][commit]).resolve()
        if head(view) != commit:
            raise ValueError('Route view HEAD differs')
        # Existing route check_source/metadata guards are additionally run by dry-check.
        rule['view'] = str(view)
        from .rpe_host_profiles import scoped_horizon_view

        if horizon := scoped_horizon_view(rule, profile):
            risk_commit, risk_view = horizon
            if head(Path(risk_view)) != risk_commit:
                raise ValueError('Scoped horizon risk view differs from the assigned fixed SOURCE')
            resolved['route_views'] = {risk_commit: risk_view}
    execution = resolved.setdefault('execution_profile', {})
    workers = profile.get('dp_workers')
    if workers is not None:
        if type(workers) is not int or workers < 1:
            raise ValueError('Positive integer host dp_workers required')
        execution['dp_workers'] = workers
    if profile.get('prefix_cache_directory') is not None:
        execution['prefix_cache_directory'] = str(Path(profile['prefix_cache_directory']).resolve())
        # The cache is disposable acceleration, not a scientific budget.
        # Derive the implicit limit from the actual storage policy rather
        # than using the reference 40 GiB default on every filesystem.
        policy=profile.get('storage_limit') or {}
        limit=policy.get('limit_bytes')
        cache=Path(execution['prefix_cache_directory'])
        if ('prefix_cache_max_bytes' not in execution and type(limit) is int and limit>0
                and policy.get('sample_path') and any(cache.is_relative_to(Path(root).resolve())
                                                       for root in policy.get('roots',()))):
            identity=Storage.policy_identity(policy)
            if not any(cache.is_relative_to(Path(root)) for root in identity.get('excluded_paths',())):
                _,target=Storage.reclaim_watermarks(limit,proactive=True,policy=identity)
                # Split the disposable allowance among the distinct
                # monitored prefix caches rather than giving each the quota.
                execution['prefix_cache_max_bytes']=Storage.implicit_prefix_budget(
                    policy,Storage.prefix_caches(base_profile),target)
        # The cap is allocation-local, not a new scientific REQUEST. A
        # recovered attempt retains its original durable WORKER_PROFILE.
        if 'prefix_cache_budget_bytes' in profile:
            budget = profile['prefix_cache_budget_bytes']
            requested = execution.get('prefix_cache_max_bytes',budget)
            if type(budget) is not int or budget < 1 or type(requested) is not int or requested < 1:
                raise ValueError('Positive integer independent prefix cache budget required')
            execution['prefix_cache_max_bytes'] = min(requested,budget)
    else:
        execution.pop('prefix_cache_directory', None)
    return resolved


def host_fingerprints(profile, challenges, *, q3_parallel=1, preparation_parallel=1, deployment=None,
                      view_cache=None, runtime_cache=None, readiness_cache=None):
    """Read current execution identities; never acquire or launch a job."""
    from .rpe_host_eligibility import current_host_fingerprint
    # Operational overlays can run against an older pinned host module.
    import inspect
    fingerprint_parameters = inspect.signature(current_host_fingerprint).parameters
    if 'runtime_cache' not in fingerprint_parameters:
        runtime_cache = None
    elif runtime_cache is None and (len(challenges)>1 or view_cache is not None):
        from .rpe_plan_readiness import RuntimeProbeBatch
        try:runtime_cache=RuntimeProbeBatch(shared_view=view_cache) if view_cache is not None else RuntimeProbeBatch()
        except TypeError:runtime_cache=RuntimeProbeBatch()  # legacy pinned readiness constructor
    preparation_cache = (runtime_cache if runtime_cache is not None and
                         'runtime_cache' in inspect.signature(Preparation.current_preparation_fingerprint).parameters else None)
    fingerprint_options = {'runtime_cache': runtime_cache} if runtime_cache is not None else {}
    if readiness_cache is not None and 'readiness_cache' in fingerprint_parameters:
        fingerprint_options['readiness_cache'] = readiness_cache
    fingerprints, errors = {}, {}
    deployment = deployment or profile.get('pbs') or profile
    def check(assignment):
        job = assignment['job_id']
        try:
            if assignment.get('attempt_id') is None and assignment.get('required_release'):
                from .rpe_release_deployment import prepare_worker_assignment
                prepare_worker_assignment(profile, assignment, deployment)
            fact = (Preparation.current_preparation_fingerprint(assignment, profile, check_workspace=True,
                        **({'runtime_cache': preparation_cache} if preparation_cache is not None else {}))
                    if Preparation.is_preparation(assignment) else
                    current_host_fingerprint(assignment, profile, **fingerprint_options))
            return job, fact, None
        except Exception as error:
            return job, None, type(error).__name__ + ': ' + str(error)

    def collect(results):
        for job, fact, error in results:
            if error is None:
                fingerprints[job] = fact
            else:
                errors[job] = error

    q3, preparation = [], []
    for item in challenges:
        (preparation if Preparation.is_preparation(item) else q3).append(item)
    for batch, parallel in ((q3, q3_parallel), (preparation, preparation_parallel)):
        if parallel > 1 and len(batch) > 1:
            with ThreadPoolExecutor(max_workers=min(len(batch), parallel)) as pool:
                collect(pool.map(check, batch))
        else:
            collect(map(check, batch))
    return dict(host_fingerprints=fingerprints, readiness_errors=errors)


def _adapter_command(profile, attempt, mode, output):
    saved_assignment = Path(attempt) / 'ASSIGNMENT.json'
    route_kind = None
    if saved_assignment.is_file():
        assignment = read(saved_assignment)
        profile = select_host_profile(profile, assignment)
        if Preparation.is_preparation(assignment):
            # The worker release supplies the transport. The profile still
            # binds the provider wrapper, fixed sources and runtime inputs.
            root = Path(__file__).resolve().parents[2]
            return [profile['interpreter'], '-B', str(root / 'scripts/run_rpe_preparation_job.py'),
                    '--assignment', str(saved_assignment), '--profile', str(Path(attempt)/'WORKER_PROFILE.json'),
                    '--task-root', str(attempt), '--output', str(output), '--mode', mode]
        route_kind = assignment['request']['route']['kind']
    cache_options = {}
    if directory := os.environ.get(Q3_READINESS_CACHE_ENV):
        from .rpe_readiness_io import ReadinessObservationCache
        cache_options['readiness_cache'] = ReadinessObservationCache(directory)
    # Share stat-bound file observations with readiness and the other adapter
    # modes. HEAD and interpreter/AST checks still run before each mode.
    adapter = validate_adapter_profile(profile, **cache_options)
    if profile.get('runtime_checks') and check_runtime_profile(profile, **cache_options)['status'] != 'PASS':
        raise ValueError('Fixed execution runtime AST guard did not pass')
    root = Path(adapter['root'] if adapter else profile['root'])
    command = [profile['interpreter'], '-B', str(root / 'scripts/run_rpe_optimizer_q3_job.py'),
               '--request', str(Path(attempt) / 'RESOLVED_REQUEST.json'), '--output', str(output), '--mode', mode]
    if adapter:
        paths = Path(attempt) / 'ROUTE_VIEWS.json'
        if paths.exists():
            if read(paths) != profile['route_views']:
                raise ValueError('Assigned adapter route views changed')
        else:
            atomic(paths, profile['route_views'])
        command += ['--route-views', str(paths)]
        record = Path(attempt) / 'ADAPTER_SOURCE.json'
        if record.exists() and read(record) != adapter:
            raise ValueError('Assigned adapter manifest changed')
        if not record.exists():
            atomic(record, adapter)
    # A keeper can retain its original transport root after rollover.
    return fixed_q3_command(command, mode, adapter, transport_root=Path(__file__).resolve().parents[2],
                            route_kind=route_kind)


def _run_adapter(profile, attempt, mode, output):
    started = time.monotonic()
    attempt = Path(attempt)
    owner = PBSAttempt.local_supervisor(attempt) if mode in ('dry-check', 'execute') else None
    PBSAttempt.before_launch(attempt, owner, exclusive)
    timing_append(attempt/'TRANSPORT_TIMING.jsonl','ADAPTER_PROCESS_START',mode=mode)
    measurement_assignment = None
    preparation_cpu_before = None
    cpu_before = None
    pilot = pressure_exit = None
    if mode == 'execute':
        try:
            candidate = read(attempt/'ASSIGNMENT.json')
            if AuditPilot.authorized(profile, candidate, owner=owner):
                pilot = candidate
            if Preparation.is_preparation(candidate):
                preparation_cpu_before = Resources.child_cpu_seconds()
            elif candidate['request']['route']['kind'] != 'artificial':
                measurement_assignment = candidate
                cpu_before = Resources.child_cpu_seconds()
        except (OSError, ValueError, KeyError, TypeError):
            pass
    env = PBSAttempt.adapter_environment(owner, profile if profile.get('library_threads') is not None else None)
    env.pop(Q3_READINESS_CACHE_ENV, None)
    if pilot:
        env[AuditPilot.TAG] = pilot['attempt_id']
    save_stop_timing = None
    with (Path(attempt) / ('WORKER_' + mode.upper() + '.log')).open('a') as log:
        command = _adapter_command(profile, attempt, mode, output)
        if command[3:4] == ['--fixed-adapter']:
            timing_append(attempt/'TRANSPORT_TIMING.jsonl', 'FIXED_Q3_DISPATCH', mode=mode)
        process = subprocess.Popen(command, cwd=profile.get('adapter_root', profile['root']),
            env=env, stdout=log, stderr=subprocess.STDOUT,
            **({'process_group': 0} if owner or pilot else {}))
        launch_error = None
        if mode == 'execute':
            try:
                exclusive(Path(attempt) / 'WORKER_LAUNCH.json', dict(pid=process.pid, supervisor_pid=os.getpid(), epoch=time.time()))
                save_state(attempt, 'RUNNING', pid=process.pid, supervisor_pid=os.getpid())
                event(profile, 'LAUNCH', job_id=Path(attempt).parent.name, attempt_id=Path(attempt).name, pid=process.pid)
            except Exception as error:
                # A launched adapter still needs its exit receipt on marker/log failure.
                launch_error = error
        try:
            observe_stop = None
            if owner is not None and measurement_assignment is not None:
                observe_stop, save_stop_timing = PBSAttempt.observe_memory_release(
                    attempt, owner, lambda: Resources.resource_snapshot(profile), timing_append)
            with Resources.sample_q3_execution(process.pid, measurement_assignment is not None,
                    measure_pss=(profile.get('slot_policy') or {}).get('pss_memory_accounting') is True) as sample:
                if pilot and owner is not None:
                    code, stopped, pressure_exit = AuditPilot.wait_pbs_adapter(
                        process, attempt, profile, pilot, owner,
                        preparation_cpu_before if preparation_cpu_before is not None else cpu_before, exclusive)
                elif pilot:
                    code, pressure_exit = AuditPilot.wait_adapter(process, attempt, profile, pilot, preparation_cpu_before)
                    stopped = False
                else:
                    code, stopped = PBSAttempt.wait_adapter(process, attempt, owner, exclusive, observe_stop=observe_stop)
        finally:
            process.wait()  # Retain ownership even if monitoring or marker publication fails.
    receipt = dict(returncode=code if code >= 0 else None, signal=-code if code < 0 else None,
                   wall_seconds=time.monotonic() - started, automatic_retry=False)
    if pressure_exit is not None:
        receipt[AuditPilot.ENDED] = pressure_exit
    if preparation_cpu_before is not None and code == 0 and not stopped:
        cpu_after = Resources.child_cpu_seconds()
        if cpu_after is not None and cpu_after > preparation_cpu_before:
            # Process-local RUSAGE_CHILDREN covers the reaped adapter and
            # its integrated children, not a sampled five-second CPU peak.
            receipt['cpu_seconds'] = cpu_after - preparation_cpu_before
    destination = 'PROCESS_RETURN.json' if mode == 'execute' else 'WORKER_' + mode.upper() + '_RETURN.json'
    atomic(Path(attempt) / destination, receipt, publish_once=True)
    if stopped and save_stop_timing is not None:
        save_stop_timing()
    if measurement_assignment is not None and not stopped:
        try:
            observation = Resources.q3_execution_observation(measurement_assignment, profile, receipt, sample, cpu_before)
            if observation is not None:
                atomic(attempt/'Q3_EXECUTION_RESOURCES.json', observation)
        except Exception:
            pass  # never alter the completed process receipt for optional telemetry
    timing_append(Path(attempt)/'TRANSPORT_TIMING.jsonl','ADAPTER_PROCESS_END',mode=mode,returncode=code)
    if stopped:
        raise PBSAttempt.AttemptStopped
    if launch_error is not None:
        raise launch_error
    return code


def validate_completed(profile, assignment, attempt):
    """Revalidate stored artifacts without another scientific execution."""
    attempt = Path(attempt)
    receipt = read(attempt / 'PROCESS_RETURN.json')
    if not (type(receipt.get('returncode')) is int or type(receipt.get('signal')) is int):
        raise ValueError('No adapter exit code/signal evidence')
    outcome = attempt / 'OUTCOME.json'
    if Preparation.is_preparation(assignment):
        if not (attempt / 'WORKER_COLLECT_RETURN.json').exists():
            _run_adapter(profile, attempt, 'collect', attempt)
        observed = Preparation.collect(assignment, profile, attempt)
        if observed['status'] == 'PREPARATION_COMPLETE' and (receipt.get('returncode') != 0 or receipt.get('signal') is not None):
            raise ValueError('Preparation success requires a clean adapter exit')
        return observed
    artificial = assignment['request']['route']['kind'] == 'artificial'
    # The artificial adapter writes OUTCOME with O_EXCL even in collect mode.
    # Existing OUTCOME is instead checked directly against ARTIFICIAL_RESULT.
    if artificial and outcome.exists():
        result = read(attempt / 'ARTIFICIAL_RESULT.json')
        observed = read(outcome)
        for name, value in result.items():
            if observed.get(name) != value:
                raise ValueError('Artificial worker artifact/outcome mismatch')
    elif not (attempt / 'WORKER_COLLECT_RETURN.json').exists():
        _run_adapter(profile, attempt, 'collect', attempt)
    if not outcome.exists():
        raise ValueError('No validated OUTCOME after collection')
    collected = attempt / 'COLLECTED_OUTCOME.json'
    if not artificial and collected.exists():
        observed = read(collected)
    else:
        observed = read(outcome)
    if not artificial:
        collection_return = read(attempt / 'WORKER_COLLECT_RETURN.json')
        if collection_return.get('returncode') not in (0, 2) or collection_return.get('signal') is not None:
            raise ValueError('Collection did not finish with a validated outcome')
    if observed.get('status') != 'UNKNOWN' and (receipt.get('returncode') != 0 or receipt.get('signal') is not None):
        raise ValueError('Nonzero adapter exit cannot authorize a successful outcome')
    if observed.get('request_id') != assignment['job_id'] or observed.get('route') != assignment['request']['route']['kind']:
        raise ValueError('Outcome job/route differs')
    evaluation_policy = (assignment['request'].get('execution_profile') or {}).get('q3_evaluation_policy')
    if evaluation_policy and observed.get('q3_evaluation_policy') != evaluation_policy:
        raise ValueError('Outcome differs from the requested Q3 evaluation policy')
    # Identity and numerical contract are checked again by the controller's ingest.
    if observed.get('status') not in ('MODEL_BOUND_MEETS_ADOPTED_THRESHOLD', 'MODEL_BOUND_EXCEEDS_ADOPTED_THRESHOLD', 'INCONCLUSIVE', 'UNKNOWN'):
        raise ValueError('Unsupported outcome status')
    from .rpe_q3_evidence import PRDF_BINDING_CACHE

    try:
        (attempt/PRDF_BINDING_CACHE).unlink(missing_ok=True)
    except OSError:
        pass
    return observed


def wait_for_q3_execute(attempt, owner, check_horizon):
    if owner is None:
        raise ValueError('Phased Q3 launch requires the local attempt owner')
    exclusive(attempt/AuditPilot.Q3_READY, owner)
    while True:
        PBSAttempt.before_phased_q3_launch(attempt, owner, exclusive)
        check_horizon()
        if PBSAttempt.read(attempt/AuditPilot.Q3_PERMIT) == owner:
            return
        time.sleep(AuditPilot.MONITOR_INTERVAL)


def supervise(attempt):
    """One-shot child independent of polling/network; never retries execute."""
    attempt = Path(attempt).resolve()
    profile = read(attempt / 'WORKER_PROFILE.json')
    assignment = read(attempt / 'ASSIGNMENT.json')
    lock = (attempt / 'WORKER_PROCESS.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close(); return 3
    if (attempt / 'SUPERVISOR_STARTED.json').exists() or read(attempt / 'WORKER_STATE.json')['state'] != 'STARTING':
        lock.close(); return 3
    try:
        exclusive(attempt / 'SUPERVISOR_STARTED.json',
                  dict(pid=os.getpid(), session_id=os.getsid(0), epoch=time.time()))
        PBSAttempt.register(profile, attempt, assignment, exclusive)
        owner = PBSAttempt.local_supervisor(attempt)
        phased = profile.get(AuditPilot.PHASED_Q3) is True
        independent = owner is not None and PBSAttempt.independent_worker_part(attempt.parent.parent) is not None
        preparation = Preparation.is_preparation(assignment)
        local_preparation = independent and preparation
        if phased:
            PBSAttempt.before_phased_q3_launch(attempt, owner, exclusive)
        runtime_cache = None
        if preparation and not local_preparation:
            import inspect
            if 'runtime_cache' in inspect.signature(Preparation.current_preparation_fingerprint).parameters:
                from .rpe_plan_readiness import RuntimeProbeBatch
                runtime_cache = RuntimeProbeBatch()
        options = {'runtime_cache': runtime_cache} if runtime_cache is not None else {}
        # The local preparation adapter dry-check validates the claimed
        # assignment and its workspace in the interruptible child process.
        resolved = (assignment['request'] if local_preparation
                    else validate_assignment(profile, assignment, **options))
        exclusive(attempt / 'RESOLVED_REQUEST.json', resolved)
        dry = attempt / '_dry_check'; dry.mkdir()
        if _run_adapter(profile, attempt, 'dry-check', dry) != 0:
            raise ValueError('Existing adapter dry-check failed')
        checked = read(dry / 'DRY_CHECK.json')
        if checked.get('status') != 'DRY_CHECK_PASS':
            raise ValueError('Existing adapter dry-check failed')
        evaluation_policy = (resolved.get('execution_profile') or {}).get('q3_evaluation_policy')
        if evaluation_policy and checked.get('q3_evaluation_policy') != evaluation_policy:
            raise ValueError('Worker adapter did not recognize the selected Q3 evaluation policy')
        limit = os.environ.get('RPE_PBS_LOCAL_HORIZON')

        def check_horizon():
            if limit:
                from .rpe_pbs import fits_local_pbs_request
                if not fits_local_pbs_request(assignment['request'], json.loads(limit)):
                    raise ValueError('PBS allocation has insufficient remaining time before execution')

        if phased:
            wait_for_q3_execute(attempt, owner, check_horizon)
        # Only a legacy supervisor route relies on two checks. A phased Q3
        # was validated and dry-checked by this attempt; after its permit
        # only the STOP and the remaining-time checks below are repeated.
        if not phased and (not independent or not (preparation or resolved['route']['kind'] == 'hchain_scoped_q3')):
            validate_assignment(profile, assignment, **options)
        if phased:
            check_horizon()
            PBSAttempt.before_phased_q3_launch(attempt, owner, exclusive)
        else:
            PBSAttempt.before_launch(attempt, owner, exclusive)
            check_horizon()
        exclusive(attempt / 'SCIENTIFIC_STARTING.json', dict(epoch=time.time(), automatic_retry=False))
        _run_adapter(profile, attempt, 'execute', attempt)
        if (AuditPilot.authorized(profile, assignment, owner=PBSAttempt.local_supervisor(attempt))
                and (pressure := read(attempt/'PROCESS_RETURN.json').get(AuditPilot.ENDED))):
            stalled = pressure.get('reason') == AuditPilot.STALLED
            reason = AuditPilot.STALLED if stalled else 'LOCAL_AUDIT_MEMORY_PRESSURE'
            save_state(attempt, 'UNKNOWN', reason=reason, automatic_retry=False,
                       resource_released=pressure['drained'], **{AuditPilot.ENDED: pressure})
            event(profile, AuditPilot.STALLED if stalled else 'LOCAL_AUDIT_PRESSURE_STOP', job_id=assignment['job_id'],
                  attempt_id=assignment['attempt_id'], pressure=pressure)
            return 2
        observed = validate_completed(profile, assignment, attempt)
        if (owner is not None and assignment['request']['route']['kind'] in
                ('prdf_d2_common_entry', 'prdf_d2_split') and observed['status'] != 'UNKNOWN'):
            from .rpe_q3_retention import compress_collected_proof

            try:
                if compress_collected_proof(attempt/safe_id(assignment['job_id'])):
                    timing_append(attempt/'TRANSPORT_TIMING.jsonl', 'Q3_PROOF_COMPRESSED')
            except (OSError, ValueError):
                # A storage problem must not discard the collected result.
                pass
        timing_append(attempt/'TRANSPORT_TIMING.jsonl','RESULT_BUNDLE_READY')
        save_state(attempt, 'COMPLETED_PENDING_TRANSFER', outcome_status=observed['status'])
        event(profile, 'COMPLETE', job_id=assignment['job_id'], attempt_id=assignment['attempt_id'],
              status=observed['status'], process_return=read(attempt / 'PROCESS_RETURN.json'))
        return 0
    except PBSAttempt.AttemptStopped:
        save_state(attempt, 'UNKNOWN', reason='OPERATOR_PBS_ATTEMPT_STOP', automatic_retry=False)
        return 2
    except Exception as error:
        reason = type(error).__name__ + ': ' + str(error)
        detail = dict(reason=reason, automatic_retry=False)
        if not Preparation.is_preparation(assignment):
            from .rpe_q3_recovery import collection_retry_pending
            if collection_retry_pending(attempt):
                detail['collection_retry_pending'] = True
        save_state(attempt, 'UNKNOWN', **detail)
        if not (attempt/'SCIENTIFIC_STARTING.json').exists():
            # This receipt is written by the one-shot supervisor itself, not
            # inferred later from a missing output or a lost connection.
            exclusive(attempt/'SUPERVISOR_PRELAUNCH_FAILURE.json', dict(
                job_id=assignment['job_id'], attempt_id=assignment['attempt_id'],
                request_sha256=assignment['request_sha256'], supervisor_pid=os.getpid(),
                reason=reason, returncode=2, scientific_execution_started=False))
        event(profile, 'UNCERTAIN', job_id=assignment['job_id'], attempt_id=assignment['attempt_id'], reason=str(error))
        return 2
    finally:
        lock.close()


# Controller markers and assignment/profile files stay owned by their sender.
_TRANSFER_OMIT = {'ASSIGNMENT.json', 'WORKER_PROFILE.json', 'WORKER_STATE.json', 'WORKER_PROCESS.lock',
    'SUPERVISOR_STARTED.json', 'SCIENTIFIC_STARTING.json', 'WORKER_LAUNCH.json', 'WORKER_SUPERVISOR.log',
    'SUPERVISOR_LAUNCH.json', 'STARTING.json', 'LAUNCH.json', 'REQUEST.json'}
_TRANSFER_OMIT.update((PBSAttempt.OWNER, PBSAttempt.REQUEST, PBSAttempt.INTERRUPTED, PBSAttempt.STOP_TIMING,
                       AuditPilot.MEMORY_FAILURE_STOP, 'PBS_PENDING_Q3_HANDOFF.json', TRANSFER_RETRY))


def result_bundle_paths(attempt):
    attempt = Path(attempt)
    assignment_path = attempt/'ASSIGNMENT.json'
    assignment=read(assignment_path) if assignment_path.exists() else {}
    if assignment and Preparation.is_preparation(assignment):
        names = ('OUTCOME.json', 'PROCESS_RETURN.json', 'ARTIFACT_MANIFEST.json', 'PREPARATION_RECEIPT.json',
                 'JOB_STAGES.jsonl', 'TRANSPORT_TIMING.jsonl', 'WORKER_COLLECT_RETURN.json', AuditPilot.PRICE_PROGRESS)
        files = {name:attempt/name for name in names if (attempt/name).is_file()}
    else:
        files = {}
        try:
            from .rpe_q3_coordinator import duplicate_original_request
            omit_original=duplicate_original_request(attempt,assignment.get('request',{}))
        except ImportError:
            omit_original=False  # old fixed operational overlay
        for path in sorted(attempt.rglob('*')):
            if path.is_symlink():
                raise ValueError('Symlink in result bundle')
            if path.is_file() and path.relative_to(attempt).parts[0] != '_dry_check' and str(path.relative_to(attempt)) not in _TRANSFER_OMIT:
                name = str(path.relative_to(attempt)); safe_relative(name)
                if omit_original and name=='ORIGINAL_REQUEST.json':continue
                files[name] = path
    if 'OUTCOME.json' not in files or 'PROCESS_RETURN.json' not in files:
        raise ValueError('Incomplete result bundle')
    return files


def result_bundle(attempt):
    return {name:base64.b64encode(path.read_bytes()).decode('ascii')
            for name,path in result_bundle_paths(attempt).items()}


def local_result_manifest(attempt):
    """A finalized local result can be transferred by immutable inode, not base64."""
    files = {}
    for name,path in result_bundle_paths(attempt).items():
        if path.is_symlink() or path.resolve() != path.absolute():
            raise ValueError('Symlink in local result bundle')
        before = path.stat()
        if before.st_mode & 0o222:
            path.chmod(before.st_mode & ~0o222)
        with path.open('rb') as stream:
            files[name] = dict(sha256=hashlib.file_digest(stream,'sha256').hexdigest(),size=before.st_size)
        after = path.stat()
        if (before.st_ino,before.st_size,before.st_mtime_ns)!=(after.st_ino,after.st_size,after.st_mtime_ns):
            raise ValueError('Local result changed after completion')
    return files


class Worker:
    def __init__(self, profile, controller, *, poll_seconds=1., transport=None, metadata_fast=False, mailbox_attempt=None):
        if mailbox_attempt is not None:
            mailbox_attempt=tuple(safe_id(part) for part in mailbox_attempt)
        self.profile = dict(profile)
        self.root = Path(profile['root']).resolve()
        self.work = Path(profile['work_dir']).resolve(); self.work.mkdir(parents=True, exist_ok=True)
        self.profile.update(root=str(self.root), work_dir=str(self.work))
        self.host_id = safe_id(profile['host_id'])
        if (self.host_id=='local' and profile.get('central_artifact_cache_directory')
                and profile.get('local_shared_git_object_directories')):
            os.environ['GIT_ALTERNATE_OBJECT_DIRECTORIES']=profile['local_shared_git_object_directories']
        self.slots = (profile.get('slot_policy') or {}).get('initial_slots', profile.get('slots', 1))
        if type(self.slots) is not int or self.slots < 1:
            raise ValueError('Positive integer worker slots required')
        if not Path(profile['interpreter']).is_absolute():
            raise ValueError('Worker interpreter must be absolute')
        self.controller = controller.rstrip('/'); self.poll_seconds = poll_seconds
        if poll_seconds <= 0:
            raise ValueError('Positive poll interval required')
        local_pbs = self.host_id == 'local' and os.environ.get('RPE_PBS_LOCAL_HORIZON')
        self._http_slots = threading.BoundedSemaphore(16) if local_pbs else nullcontext()
        self._rpc_backoff = RPCRetryBackoff()
        self.transport = transport or self._http
        # Direct HTTP (including independent PBS lanes) never uses this hint.
        self._poll_inventory = PollArtifactInventory(self.profile, digest, event) if transport else None
        self.source_sha = head(self.root)
        self.eligibility_challenges = []
        self.stop = threading.Event(); self.processes = {}; self.reported = {}; self.records = {}
        # Only supervisors launched by this generation. Recovered attempts
        # are billed and collected here, never watched by a second reaper.
        self._launched_here = set()
        self.outside_current_run = {}
        self.resource_report = None
        self.mixed_task_class_quotas = False
        self._terminal_resources = {}
        self._capacity_owners = {}
        self._pending_terminal_outcomes = {}
        self._terminal_prefixes = set()
        self._terminal_preparation_observations = {}
        self._resource_host = (Resources.physical_resource_host()
            if self.host_id=='local' and os.environ.get('RPE_PBS_INDEPENDENT_PREPARATION')=='1'
            else None)
        self.lock = (self.work / 'WORKER.lock').open('a')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close(); raise ValueError('Another polling worker owns this work_dir')
        if (part := PBSAttempt.independent_worker_part(self.work)) is not None:
            # Record the actual flock owner, not a controller's attempted launch.
            allocation = os.environ.get('RPE_PBS_Q3_ALLOCATION_DIR')
            job = os.environ.get('PBS_JOBID')
            owner = {}
            if local_pbs and allocation and job and Path(allocation).parent == part.parents[2]/'allocations':
                owner = dict(allocation=Path(allocation).name, pbs_job_id=job, clock_id=stamp()['clock_id'])
            try:
                self.lock.truncate(0)
                self.lock.write(json.dumps(owner))
                self.lock.flush()
            except BaseException:
                self.lock.close()
                raise
        self._indexed_spool=profile.get('mailbox_indexed_spool') is True
        # A native PBS restart commonly sees thousands of terminal leaves.
        # Reuse the existing verified terminal facts under the spool lock.
        # Assigned, running, and uncollected attempts still load normally.
        metadata_fast = metadata_fast or bool(local_pbs and self._resource_host and not self._indexed_spool)
        self._metadata_fast=metadata_fast
        independent_terminal = bool(local_pbs and self._resource_host and not self._indexed_spool
                                    and type(self) is Worker and mailbox_attempt is None)
        self._terminal_rebuild = deque()
        self._terminal_rebuild_future = None
        # Every resource sample comes from the attempt's saved profile and
        # receipts. A transport deployment no longer invalidates the spool
        # merely by changing the current gateway paths or polling settings.
        terminal_profile = (dict(host_id=self.host_id, mode=(self.profile.get('slot_policy') or {}).get('mode'))
                            if independent_terminal else self.profile)
        self._terminal_profile_key = (digest(dict(profile=terminal_profile, resource_version=TERMINAL_RESOURCE_VERSION,
                                                 resource_host=self._resource_host))
                                      if metadata_fast and not self._indexed_spool else None)
        self._indexed_active=set()
        index_path=self.work/'MAILBOX_ACTIVE_V1.json'
        if index_path.exists() and not self._indexed_spool:
            self.lock.close();raise ValueError('Indexed mailbox spool requires its fixed writer profile')
        if self._indexed_spool:
            try:self._open_indexed_spool(index_path)
            except BaseException:
                self.lock.close();raise
        if mailbox_attempt is not None:
            # An ACK reconciles just one explicit owner. Keep the same spool
            # lock and indexed-spool recovery, but do not load unrelated jobs.
            saved_index={}
            paths=[self.work.joinpath(*mailbox_attempt)/'ASSIGNMENT.json']
        else:
            saved_index=self._read_terminal_index() if metadata_fast and not self._indexed_spool else {}
            paths=(sorted((self.work/name/'ASSIGNMENT.json' for name in self._indexed_active))
                   if self._indexed_spool and metadata_fast else self.work.glob('*/*/ASSIGNMENT.json'))
        try:
            if independent_terminal:
                self._restore_native_spool(saved_index)
            else:
                for path in sorted(paths):
                    self._restore_spool_record(
                        path, self._read_spool_record(path, saved_index, mailbox_attempt=mailbox_attempt))
        except BaseException:
            self.lock.close()
            raise
        if controller!='http://127.0.0.1:1':  # one-shot mailbox is not a daemon start
            event(self.profile, 'WORKER_START', source_sha=self.source_sha, slots=self.slots)

    def _restore_native_spool(self, saved_index):
        # Each job has its own directory on the shared filesystem. Overlap
        # those reads, but restore in path order under the original spool
        # lock. This must finish before poll can assign or launch anything.
        with os.scandir(self.work) as entries:
            jobs = sorted(self.work / entry.name for entry in entries if entry.is_dir())

        def read_job(job):
            return [(path, self._read_spool_record(path, saved_index, defer_terminal=True))
                    for path in sorted(job.glob('*/ASSIGNMENT.json'))]

        with ThreadPoolExecutor(max_workers=8, thread_name_prefix='rpe-spool-restore') as pool:
            for start in range(0, len(jobs), 128):
                for records in pool.map(read_job, jobs[start:start + 128]):
                    for path, record in records:
                        self._restore_spool_record(path, record)

    def _read_spool_record(self, path, saved_index, *, defer_terminal=False, mailbox_attempt=None):
        if not path.is_file():  # an indexed path may precede assignment publication
            return None, None, False
        entry = saved_index.get(str(path.parent.relative_to(self.work)))
        cached_job = entry.get('job') if entry else None
        cached_terminal = isinstance(cached_job, dict) and cached_job.get('state') == 'TRANSFERRED'
        identity = entry.get('identity') if cached_terminal else None
        # Old release or measurement versions cannot match. Avoid nine
        # filesystem lookups for each of those advisory entries.
        if isinstance(identity, list) and identity[:2] == [self._terminal_profile_key, self.source_sha]:
            try:
                if identity == self._terminal_identity(path.parent):
                    return entry, None, False
            except OSError:
                pass  # use the authoritative files if the hint cannot be checked
        assignment = read(path)
        if assignment.get('host_id', self.host_id) != self.host_id:
            raise ValueError('Spool belongs to another host ID')
        if mailbox_attempt is not None and (assignment['job_id'], assignment['attempt_id']) != mailbox_attempt:
            raise ValueError('Mailbox completion owner differs')
        if defer_terminal and cached_terminal:
            try:
                if read(path.parent/'WORKER_STATE.json')['state'] == 'TRANSFERRED':
                    return None, assignment, True
            except (OSError, ValueError, KeyError, TypeError):
                pass  # Reconcile uncertain states through the normal spool path.
        return None, assignment, False

    def _restore_spool_record(self, path, record):
        entry, assignment, rebuild = record
        attempt = path.parent
        if entry is not None:
            self._cache_terminal_summary(attempt, entry['job'], entry.get('prefix'), entry.get('observation'))
        elif rebuild:
            self._terminal_rebuild.appendleft((attempt, assignment))
        elif assignment is not None:
            self.records[attempt] = assignment

    def _open_indexed_spool(self,path):
        """Recover the advisory index under the existing exclusive writer lock."""
        saved=None
        if path.is_file():
            try:saved=read(path)
            except (OSError,ValueError):pass
        if isinstance(saved,dict) and isinstance(saved.get('identity'),dict):
            identity=saved['identity']
            if identity.get('host_id')!=self.host_id:
                raise ValueError('Indexed mailbox spool belongs to another host ID')
            if (saved.get('schema') == 'RPE_MAILBOX_ACTIVE_V1' and identity.get('source') == self.source_sha
                    and identity.get('resource_version') == TERMINAL_RESOURCE_VERSION):
                try:
                    def valid(name):
                        parts=name.split('/')
                        if len(parts)!=2 or any(safe_id(part)!=part for part in parts):raise ValueError('Invalid indexed mailbox path')
                        return name
                    active={valid(name) for name in saved['active']}
                    observations={self.work/valid(name):sample for name,sample in saved['observations'].items()}
                    resources={row.get('resource_class'):row for row in saved['resources']}
                    prefixes=set(saved['prefixes'])
                except (ValueError,KeyError,TypeError,AttributeError):pass
                else:
                    self._indexed_active=active
                    # Keep the exact owner/prefix index even when moved, but
                    # do not treat an unbound or foreign aggregate as local RSS.
                    resource_host=getattr(self,'_resource_host',None)
                    self._terminal_class_resources=(resources if resource_host is None or
                        identity.get('resource_host')==resource_host else {})
                    self._terminal_prefixes.update(prefixes)
                    self._terminal_preparation_observations.update(observations)
                    return
        # Missing, malformed, or older-source index: one authoritative scan.
        # The old source was an index identity, not scientific ownership.
        for assignment_path in self.work.glob('*/*/ASSIGNMENT.json'):
            name=str(assignment_path.parent.relative_to(self.work))
            assignment=read(assignment_path)
            if (assignment.get('host_id',self.host_id)!=self.host_id
                    or name!=f"{safe_id(assignment['job_id'])}/{safe_id(assignment['attempt_id'])}"):
                raise ValueError('Indexed mailbox assignment owner/path differs')
            attempt = assignment_path.parent
            try:
                transferred = read(attempt / 'WORKER_STATE.json')['state'] == 'TRANSFERRED'
            except (FileNotFoundError, ValueError, TypeError, KeyError):
                transferred = False
            if transferred:
                self._remember_terminal(attempt, assignment, persist_index=False)
            else:
                self._indexed_active.add(name)
        self._save_indexed_spool()

    def _save_indexed_spool(self, *, required=True):
        if not getattr(self,'_indexed_spool',False):return
        writer=atomic if required else diagnostic_atomic
        writer(self.work/'MAILBOX_ACTIVE_V1.json',dict(schema='RPE_MAILBOX_ACTIVE_V1',
            identity=dict(host_id=self.host_id,source=self.source_sha,resource_version=TERMINAL_RESOURCE_VERSION,
                          **({'resource_host':self._resource_host} if getattr(self,'_resource_host',None) else {})),
            active=sorted(self._indexed_active),
            resources=list(getattr(self,'_terminal_class_resources',{}).values()),prefixes=sorted(self._terminal_prefixes),
            observations={str(path.relative_to(self.work)):sample for path,sample in self._terminal_preparation_observations.items()}))

    def _terminal_identity(self,attempt):
        facts=[]
        for name in ('ASSIGNMENT.json','WORKER_STATE.json','WORKER_PROFILE.json','OWNED_RESOURCES.json',
                     'Q3_EXECUTION_RESOURCES.json','PROCESS_RETURN.json','OUTCOME.json',
                     'PREPARATION_OBSERVATION_ACK.json','TRANSPORT_TIMING.jsonl'):
            try:
                info=(attempt/name).lstat()
                facts.append([info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns])
            except FileNotFoundError:facts.append(None)
        return [self._terminal_profile_key,self.source_sha,facts]

    def _read_terminal_index(self):
        index=self.work/'TERMINAL_METADATA.jsonl';entries={}
        if not index.is_file():return entries
        try:
            count=0
            with index.open('r+b') as stream:
                while raw:=stream.readline():
                    if not raw.endswith(b'\n'):
                        stream.seek(-len(raw),1);stream.truncate();break
                    row=json.loads(raw);entries[row['path']]=row;count+=1
            # Advisory metadata under WORKER.lock. Bound duplicate rows;
            # authoritative ASSIGNMENT/STATE remain available to rebuild it.
            if count>max(128,2*len(entries)):
                temporary=index.with_suffix('.tmp')
                try:
                    with temporary.open('w') as stream:
                        for row in entries.values():
                            stream.write(json.dumps(row,separators=(',',':'))+'\n')
                    temporary.replace(index)
                finally:temporary.unlink(missing_ok=True)
        except (ValueError,KeyError,TypeError):
            try:index.unlink(missing_ok=True)
            except OSError:pass
            return {}
        except OSError:pass
        return entries

    def _append_terminal_index(self,attempt,job,prefix,observation):
        if not getattr(self,'_metadata_fast',False) or getattr(self,'_indexed_spool',False):return
        try:
            row=dict(path=str(attempt.relative_to(self.work)),identity=self._terminal_identity(attempt),
                     job=job,prefix=prefix,observation=observation)
            with (self.work/'TERMINAL_METADATA.jsonl').open('a') as stream:
                stream.write(json.dumps(row,separators=(',',':'))+'\n')
        except OSError:pass # advisory index, authoritative spool remains intact

    @property
    def capacity_state_dir(self):
        return self.work

    def _capacity_feedback(self, response):
        if (inventory := getattr(self, '_poll_inventory', None)) is not None:
            inventory.feedback(response)
        ack = response.get('preparation_observation_ack') or {}
        terminal = getattr(self, '_terminal_preparation_observations', {})
        if ack:
            changed=False
            for path, sample in list(terminal.items()):
                if ack.get(sample.get('attempt_id')) == digest(sample):
                    if isinstance(path,Path) and not diagnostic_atomic(
                            path/'PREPARATION_OBSERVATION_ACK.json',{'sha256':digest(sample)}):
                        continue
                    terminal.pop(path, None);changed=True
            if changed:self._save_indexed_spool(required=False)
        feedback = response.get('capacity_feedback')
        if feedback is not None and (self.profile.get('slot_policy') or {}).get('mode') == 'auto':
            self.mixed_task_class_quotas = feedback.get('mixed_task_class_quotas') is True
            if getattr(self,'_resource_host',None):
                feedback=dict(feedback,resource_host=self._resource_host)
            path=self.capacity_state_dir/'CAPACITY_FEEDBACK.json'
            if getattr(self, '_native_assignment_poll', None) is not None:
                if feedback != getattr(self, '_native_capacity_feedback', None) and diagnostic_atomic(path, feedback):
                    self._native_capacity_feedback = feedback
            elif not path.is_file() or read(path)!=feedback:
                diagnostic_atomic(path,feedback)

    def resource_snapshot(self):
        return Resources.resource_snapshot(self.profile)

    def _record_pbs_utilization(self, report, jobs, *, overlap_enabled=False):
        job_id = os.environ.get('PBS_JOBID')
        if not getattr(self, '_resource_host', None) or not job_id:
            return
        now = time.monotonic()
        previous_at = getattr(self, '_last_utilization_at', None)
        if previous_at is not None and now-previous_at < 60:
            return
        self._last_utilization_at = now
        previous_cpu = getattr(self, '_previous_utilization_cpu', None)
        self._previous_utilization_cpu = cpu = Resources.node_cpu_ticks()
        resources = report.get('resources') or self.resource_snapshot()
        usage = Resources.pbs_utilization(resources, jobs, stamp(), previous_cpu, cpu)
        feedback = report.get('feedback') or {}
        headroom = report.get('pbs_live_headroom')
        try:
            event(self.profile, 'PBS_RESOURCE_USAGE', pbs_job_id=job_id,
                  interval_seconds=None if previous_at is None else round(now-previous_at, 1),
                  ready_jobs=feedback.get('ready_jobs_now'), wait_counts=feedback.get('wait_counts', {}),
                  readiness_inflight=len(getattr(self, '_native_probes', ())),
                  **({'prefetch_checks_started': self._native_prefetch_checks}
                     if hasattr(self, '_native_prefetch_checks') else {}),
                  **({'readiness_headroom_limit': report['readiness_headroom_limit']}
                     if 'readiness_headroom_limit' in report else {}),
                  memory_overlap_enabled=overlap_enabled,
                  overlap_offered_slots=(report.get('pbs_overlap_pilot') or {}).get('slots', 0),
                  **({'live_launch_window': headroom['launch_window'],
                      'live_signal_launch_window': headroom.get('signal_launch_window', headroom['launch_window']),
                      'live_extra_compile_launches': headroom.get('extra_compile_launches', 0),
                      'live_launches_pending': headroom['pending_launches'],
                      'live_launches_observed_early': headroom.get('early_observed_launches', 0),
                      'live_preflight_pending': headroom.get('preflight_pending', 0),
                      'live_execute_permits': headroom.get('execute_permits', 0),
                      'live_offered_slots': report['slots'],
                      'live_q3_admission': {key: headroom[key] for key in (
                          'measured_extra_permits', 'ready_q3_waiting_startup', 'ready_q3_waiting_poll',
                          'poll_reserved_launches', 'poll_reserved_cpu', 'poll_startup_pacing_reservations')
                          if key in headroom},
                      'live_q3_wait_seconds': self._live_q3_wait_seconds.copy()
                      if hasattr(self, '_live_q3_wait_seconds') else {},
                      'live_cpu_accounting': self._live_cpu_accounting_summary()} if headroom else {}),
                  **({'audit_prefetch_ready': feedback['audit_prefetch_ready'],
                      'audit_prefetch_target': len(feedback['audit_prefetch_jobs'])}
                     if 'audit_prefetch_ready' in feedback else {}),
                  stage=report.get('stage'), **usage)
        except OSError:
            pass  # An unavailable advisory log does not interrupt the worker.
        if hasattr(self, '_live_q3_wait_seconds'):
            self._live_q3_wait_seconds.clear()
        self._live_cpu_accounting = None

    LIVE_CPU_ACCOUNTING_FIELDS = ('allowed_cpu', 'observed_cpu', 'unseen_start_cpu', 'own_observed_cpu',
                                  'initial_available_cpu', 'available_cpu')

    def _note_live_cpu_accounting(self, headroom):
        """Accumulate the live offer's CPU terms between usage events."""
        accounting = headroom.get('cpu_accounting') or {}
        total = getattr(self, '_live_cpu_accounting', None)
        if total is None:
            total = self._live_cpu_accounting = dict(offers=0, cpu_wait_offers=0)
        total['offers'] += 1
        total['cpu_wait_offers'] += int(headroom.get('wait') == 'CPU_CAPACITY_WAIT'
                                        or (headroom.get('offer_limit') or {}).get('skipped', {}).get('CPU', 0) > 0)
        for key in self.LIVE_CPU_ACCOUNTING_FIELDS:
            value = accounting.get(key)
            if type(value) in (int, float) and math.isfinite(value):
                total[key] = total.get(key, 0.) + value
                total[key+'_n'] = total.get(key+'_n', 0) + 1
        if 'shared_node_cpus' in accounting:
            total['shared_node_cpus'] = accounting['shared_node_cpus']

    def _live_cpu_accounting_summary(self):
        """Mean CPU terms of the live offers since the previous usage event."""
        total = getattr(self, '_live_cpu_accounting', None) or {}
        summary = {key: total[key] for key in ('offers', 'cpu_wait_offers', 'shared_node_cpus') if key in total}
        for key in self.LIVE_CPU_ACCOUNTING_FIELDS:
            if total.get(key+'_n'):
                summary['mean_'+key] = round(total[key]/total[key+'_n'], 2)
        return summary

    def _storage_offer(self, report):
        background = getattr(self, '_background_storage', None)
        storage = background.poll() if background is not None else Storage.report(
            self.profile.get('storage_limit'), spools=(str(self.work),),
            cache_directories=Storage.prefix_caches(self.profile), proactive=True,
            **({'cache_only':True} if getattr(self,'_mailbox_cached_storage',False) else {}))
        if storage is not None:
            report['storage'] = storage
            if not storage['accepting_new_jobs']:
                report['slots'] = 0
        self.resource_report = report
        return report

    def _remember_terminal(self, attempt, assignment, *, persist_index=True):
        """A TRANSFERRED attempt cannot consume resources again in this spool."""
        if hasattr(self, '_launched_here'):
            self._launched_here.discard(attempt)
        if attempt in self._terminal_resources:
            return
        job, observation = self._terminal_summary(attempt, assignment, outcome_cache=self._pending_terminal_outcomes)
        prefix = assignment.get('prefix_key')
        self._cache_terminal_summary(attempt,job,prefix,observation)
        self._append_terminal_index(attempt,job,prefix,observation)
        if getattr(self,'_indexed_spool',False):
            self._indexed_active.discard(str(attempt.relative_to(self.work)))
            if persist_index:
                self._save_indexed_spool(required=False)

    def _terminal_summary(self, attempt, assignment, *, outcome_cache=None):
        """Read advisory resource facts without changing the spool or accounting."""
        job = dict(state='TRANSFERRED')
        observation = None
        if (self.profile.get('slot_policy') or {}).get('mode') == 'auto':
            saved = read(attempt/'WORKER_PROFILE.json')
            path = attempt/'OWNED_RESOURCES.json'
            previous = read(path) if path.is_file() else {}
            outcome = Resources.terminal_outcome_fields(attempt, outcome_cache)
            q3_sample = Resources.terminal_q3_resources(attempt, assignment, saved, outcome=outcome)
            q3_peak = q3_sample.get('peak_rss_bytes', 0)
            job['terminal_success'] = Resources.successful_terminal_sample(attempt, validated_q3_peak=q3_peak, outcome=outcome)
            if getattr(self,'_resource_host',None) is not None and job['terminal_success']:
                job['measurement_host']=Resources.terminal_execution_host(attempt/'TRANSPORT_TIMING.jsonl',
                    assignment['job_id'],assignment['attempt_id'])
            job.update(resource_class=Resources.measured_resource_class(assignment['request'],
                assignment.get('q3_evaluator'), saved, preparation_detail=True,
                workload=assignment.get('preparation_workload')),
                dp_workers=Resources.runtime_cpu_footprint(saved, request=assignment['request'], evaluator=assignment.get('q3_evaluator')),
                peak_rss_bytes=max(previous.get('peak_rss_bytes',0), q3_peak),
                observed_cpu_cores=previous.get('observed_cpu_cores',0))
            if job['terminal_success'] and (average := Resources.execution_average_cpu(q3_sample)):
                job['average_cpu_cores'] = average
            if job['terminal_success'] and Preparation.is_preparation(assignment):
                try:
                    average = Resources.preparation_average_cpu(read(attempt/'PROCESS_RETURN.json'))
                    if average is not None:
                        job['average_cpu_cores'] = average
                except (OSError, ValueError, TypeError, AttributeError):
                    pass  # optional telemetry, not ownership or outcome
            if job.get('terminal_success') is True:
                job.update(Resources.terminal_memory_metrics(previous, q3_sample, attempt))
            observation = Resources.owned_preparation_observation(attempt, assignment, saved, job['peak_rss_bytes'], memory_sample=job)
            if observation is not None and observation.get('completed') is True:
                if job.get('measurement_host'):
                    self._bind_observation_host(observation,job['measurement_host'])
                marker=attempt/'PREPARATION_OBSERVATION_ACK.json'
                try:ack=read(marker) if marker.is_file() else {}
                except (OSError,ValueError):ack={}
                if ack.get('sha256') == digest(observation):
                    observation = None
            else:
                observation = None
        return job, observation

    def _read_terminal_batch(self, batch):
        summaries = []
        for attempt, assignment in batch:
            try:
                identity = self._terminal_identity(attempt)
                if read(attempt/'WORKER_STATE.json')['state'] != 'TRANSFERRED':
                    summaries.append((attempt, assignment, None, None))
                    continue
                job, observation = self._terminal_summary(attempt, assignment)
                summaries.append((attempt, assignment, identity, (job, observation)))
            except (OSError, ValueError, TypeError, KeyError):
                continue  # Reclaimed or invalid optional resource files supply no sample.
        return summaries

    def _rebuild_terminal_metadata(self, pool):
        future = self._terminal_rebuild_future
        if future is not None:
            if not future.done():
                return
            self._terminal_rebuild_future = None
            for attempt, assignment, identity, summary in future.result():
                if attempt in self._terminal_resources:
                    continue  # The foreground already accounted for this receipt.
                if identity is None:
                    self.records[attempt] = assignment
                elif identity == self._terminal_identity(attempt):
                    job, observation = summary
                    prefix = assignment.get('prefix_key')
                    self._cache_terminal_summary(attempt,job,prefix,observation)
                    self._append_terminal_index(attempt,job,prefix,observation)
                else:
                    self._terminal_rebuild.append((attempt, assignment))
        if self._terminal_rebuild:
            batch = [self._terminal_rebuild.popleft() for _ in range(min(16, len(self._terminal_rebuild)))]
            self._terminal_rebuild_future = pool.submit(self._read_terminal_batch, batch)

    def _bind_observation_host(self,observation,host):
        observation['physical_host']=host
        # A sample measured on this node also names its hardware type, so
        # a later node of the same type may use it as a provisional bound.
        if host==getattr(self,'_resource_host',None) and (node := Resources.current_node_type()):
            observation['resource_node_type']=node

    def _cache_terminal_summary(self,attempt,job,prefix,observation):
        self._pending_terminal_outcomes.pop(attempt, None)
        self._terminal_resources[attempt] = job
        if observation is not None:self._terminal_preparation_observations[attempt]=observation
        classes=getattr(self,'_terminal_class_resources',None)
        if classes is None:classes=self._terminal_class_resources={}
        kind=job.get('resource_class')
        resource_host=getattr(self,'_resource_host',None)
        if job.get('terminal_success') is True and (resource_host is None or job.get('measurement_host')==resource_host):
            summary=classes.setdefault(kind,dict(state='TRANSFERRED',resource_class=kind,terminal_success=True))
            summary['terminal_samples']=summary.get('terminal_samples',0)+1
            for key in ('peak_rss_bytes','observed_cpu_cores','dp_workers'):
                summary[key]=max(summary.get(key,0),job.get(key,0))
            for key in ('peak_pss_bytes','peak_pss_charge_bytes','pss_samples','max_wall_seconds'):
                if job.get(key,0)>0:summary[key]=max(summary.get(key,0),job[key])
            if resource_host and AuditPilot.detailed_q3_class(kind):
                AuditPilot.record_q3_duration(summary, job.get('max_wall_seconds'))
            if (AuditPilot.is_hchain_compile_class(kind) and job.get('peak_rss_bytes', 0) > 0
                    and job.get('max_wall_seconds', 0) > 0):
                summary['measured_compile_samples'] = summary.get('measured_compile_samples', 0) + 1
                average = job.get('average_cpu_cores')
                if type(average) in (int, float) and math.isfinite(average) and average > 0:
                    summary['measured_compile_cpu_samples'] = summary.get('measured_compile_cpu_samples', 0) + 1
                    summary['measured_compile_cpu_total'] = summary.get('measured_compile_cpu_total', 0.) + average
            if (average := job.get('average_cpu_cores')) is not None:
                summary['average_cpu_cores'] = max(summary.get('average_cpu_cores', 0), average)
        if prefix:self._terminal_prefixes.add(prefix)

    def _cached_prefixes(self):
        prefixes = set(self._terminal_prefixes)
        for attempt, assignment in self.records.items():
            if attempt in self._terminal_resources or not assignment.get('prefix_key'):
                continue
            state = read(attempt/'WORKER_STATE.json')['state']
            if state == 'TRANSFERRED':
                self._remember_terminal(attempt, assignment)
            if state in ('COMPLETED_PENDING_TRANSFER','TRANSFERRED'):
                prefixes.add(assignment['prefix_key'])
        return sorted(prefixes)

    def _peer_resource_samples(self):
        """Read sibling worker terminal telemetry, not its queue or ownership."""
        configured = os.environ.get('RPE_PBS_PEER_RESOURCE_PARTS')
        host = getattr(self,'_resource_host',None)
        if not configured or not host:
            return {}
        now = time.monotonic()
        cached = getattr(self,'_peer_resource_cache',None)
        if cached is not None and 0<=now-cached[0]<10:
            return cached[1]
        result = {}
        try:
            part=self.work.parent
            if self.work.name!='worker' or part.parent.name!='parts':
                return {}
            peers=json.loads(configured)
            if not isinstance(peers,list) or not all(type(k) is str and safe_id(k)==k for k in peers):
                return {}
            def signature(path):
                info=path.stat()
                return (info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns)
            def profile(part):
                path=part/'ROUND.json'
                if path.resolve()!=path:
                    raise ValueError('Peer ROUND path differs')
                before=signature(path)
                doc=read(path)
                local=doc['executor']['distributed']['local_worker']
                if (not doc.get('hchain') or Path(local['work_dir'])!=part/'worker'
                        or signature(path)!=before):
                    raise ValueError('Peer does not name the stable fixed independent part')
                return local,path,before
            current,current_round,current_signature=profile(part)
            for name in dict.fromkeys(peers):
                if name==part.name:
                    continue
                try:
                    sibling=part.parent/name
                    if sibling.resolve()!=sibling:
                        continue
                    old,peer_round,peer_signature=profile(sibling)
                    path=sibling/'worker/SLOT_STATE.json'
                    if path.resolve()!=path:
                        continue
                    state=read(path)
                    # Only the current physical-node-bound slot format of a
                    # node of this hardware type may supply peer bounds. A
                    # legacy decision clock alone does not prove the
                    # aggregate was kept on that node.
                    remote=state.get('resource_host')
                    clock_host=Resources.physical_resource_host(state.get('decision_clock') or {})
                    if (not isinstance(remote,str) or not remote or remote==host
                            or clock_host is not None and clock_host!=remote
                            or not Resources.same_resource_node_type(state.get('resource_node_type'),
                                                                     Resources.current_node_type())
                            or state.get('task_resource_peak_scope')!='SUCCESSFUL_TERMINAL_ONLY'
                            or signature(peer_round)!=peer_signature
                            or signature(current_round)!=current_signature):
                        continue
                    for kind,sample in Resources.peer_resource_samples(old,current,state['task_resource_peaks']).items():
                        entry=result.setdefault(kind,{})
                        for key,value in sample.items():
                            entry[key]=max(entry.get(key,0),value)
                except (OSError,ValueError,TypeError,KeyError,AttributeError,RuntimeError):
                    continue
        except (OSError,ValueError,TypeError,KeyError,AttributeError,RuntimeError):
            pass
        self._peer_resource_cache=(now,result)
        return result

    @staticmethod
    def _sample_owned_pss(attempt, pid):
        observed = stamp()
        if process_alive(pid, attempt):
            try:
                return observed, Resources.owned_tree_sample(pid, include_pss=True)
            except (OSError, ValueError):
                pass
        return observed, {'pss_bytes': None}

    def _collect_owned_pss(self, attempt, pid, previous, observed):
        pending = self._native_pss_samples
        if attempt in pending:
            sampled_pid, future = pending[attempt]
            if sampled_pid != pid:
                del pending[attempt]
                future.cancel()
            elif not future.done():
                return previous
            else:
                del pending[attempt]
                sampled_at, sample = future.result()
                previous = dict(previous, **Resources.owned_pss_observation(sample, previous, sampled_at))
        if pid is not None and Resources.pss_sample_due(previous, observed):
            pending[attempt] = (pid, self._native_pss_sampling.submit(self._sample_owned_pss, attempt, pid))
        return previous

    def _pbs_part_base_memory(self):
        now = time.monotonic()
        when, size = getattr(self, '_pbs_base_memory', (-math.inf, 0))
        pool = getattr(self, '_native_pss_sampling', None)
        pending = getattr(self, '_pbs_base_memory_pending', None)
        if pending is not None and pending.done():
            size = pending.result() or size
            when = now
            self._pbs_base_memory_pending = pending = None
        if not size or (pool is None and now-when >= 30):
            when, size = now, Resources.pbs_part_base_memory()
        if pool is not None and pending is None and now-when >= 30:
            self._pbs_base_memory_pending = pool.submit(Resources.pbs_part_base_memory, pss=True)
        self._pbs_base_memory = when, size
        return size

    def _resource_offer(self, *, pending_poll=None):
        if (self.profile.get('slot_policy') or {}).get('mode') != 'auto':
            jobs = []
            for path in self.records:
                if path in self._terminal_resources:
                    continue
                saved = read(path/'WORKER_STATE.json')
                state = saved['state']
                if state == 'TRANSFERRED':
                    self._remember_terminal(path, self.records[path])
                    continue
                if state == 'UNKNOWN':
                    state = ('EXITED' if saved.get('detail', {}).get('resource_released') is True
                             and Preparation.is_preparation(self.records[path])
                             else q3_resource_state(path, state, self.records[path], saved.get('detail') or {},
                                 identity=capacity_owner(path, self.records[path], saved.get('detail'), self._capacity_owners)))
                jobs.append(dict(state=state))
            _, report = Resources.decide_slots(self.profile, {}, {}, jobs)
            self.slots = report['capacity']
            self._storage_offer(report)
            self._record_pbs_utilization(report, jobs)
            return report
        jobs = []
        preparation_observations = []
        unified = AuditPilot.unified_binding(self.profile) is not None
        previous_startup_rss = getattr(self, '_live_startup_rss', {})
        startup_rss = {}
        charges = {}
        previous_launches = getattr(self, '_live_launch_records', {})
        launch_records = {}
        phased_q3 = unified and getattr(self, '_native_launch', None) is not None
        ready_to_execute = {}
        background_pss = unified and getattr(self, '_native_pss_sampling', None) is not None
        if background_pss:
            for attempt in list(self._native_pss_samples):
                if attempt in self._terminal_resources or attempt not in self.records:
                    self._native_pss_samples.pop(attempt)[1].cancel()
        for attempt, assignment in self.records.items():
            if attempt in self._terminal_resources:
                continue
            try:
                persisted = read(attempt / 'WORKER_STATE.json')
            except OSError as error:
                if error.errno not in (errno.EIO, errno.ESTALE):
                    raise
                # Keep billing the last measurement and full forecast. Physical
                # headroom is still measured on this poll. No prior sample:
                # defer only this offer, without losing other receipt transfers.
                prior = getattr(self, '_last_active_charges', {}).get(attempt)
                if prior is None:
                    return dict(occupied=len(self.records), capacity=self.slots, slots=0,
                                stage='SPOOL_READ_RETRY')
                jobs.append(dict(prior, current_pss_bytes=0, launch_observed=False))
                charges[attempt] = prior
                continue
            state = persisted['state']
            if (state == 'RUNNING' and assignment.get(AuditPilot.ASSIGNED) is True
                    and (unified or self.profile.get(AuditPilot.PBS_POLICY))):
                try:
                    AuditPilot.interrupt_logged_pbs_memory_failure(attempt, assignment, self.profile, exclusive)
                except (OSError, TypeError, ValueError, KeyError) as error:
                    event(self.profile, 'PBS_AUDIT_MEMORY_FAILURE_HELD', job_id=assignment['job_id'],
                          reason=str(error))
            if state == 'TRANSFERRED':
                self._remember_terminal(attempt, assignment)
                continue
            if state == 'SUPERSEDED':
                self._pending_terminal_outcomes.pop(attempt, None)
                if background_pss and attempt in self._native_pss_samples:
                    self._native_pss_samples.pop(attempt)[1].cancel()
                continue
            saved = read(attempt / 'WORKER_PROFILE.json')
            path = attempt / 'OWNED_RESOURCES.json'
            previous = read(path) if path.exists() else {}
            observed = stamp()
            use_pss = (self.profile.get('slot_policy') or {}).get('pss_memory_accounting') is True
            pss_due = use_pss and Resources.pss_sample_due(previous, observed)
            measure = pss_due and not background_pss
            sample = dict(rss_bytes=0, cpu_seconds=0)
            identity = (capacity_owner(attempt, assignment, persisted['detail'], self._capacity_owners)
                        if state == 'UNKNOWN' else None)
            pid = (None if identity and (identity[0] or identity[1] is None) else
                   next((pid for pid in launch_pids(attempt) if process_alive(pid, attempt)), None))
            if pid is not None:
                sample = Resources.owned_tree_sample(pid, include_pss=True) if measure else Resources.owned_tree_sample(pid)
            if measure and 'pss_bytes' not in sample:
                sample['pss_bytes']=None
            peak = max(previous.get('peak_rss_bytes', 0), sample['rss_bytes'])
            outcome = None
            q3_sample = {}
            if state == 'COMPLETED_PENDING_TRANSFER':
                outcome = Resources.terminal_outcome_fields(attempt, self._pending_terminal_outcomes)
                q3_sample = Resources.terminal_q3_resources(attempt, assignment, saved, outcome=outcome)
            q3_peak = q3_sample.get('peak_rss_bytes',0)
            peak = max(peak, q3_peak)
            cpu_observation=Resources.owned_cpu_observation(sample,previous,observed,window_seconds=5.)
            resource = ('EXITED' if state == 'UNKNOWN' and persisted['detail'].get('resource_released') is True
                        and Preparation.is_preparation(assignment) else q3_resource_state(
                            attempt, state, assignment, persisted['detail'], identity=identity))
            kind = Resources.measured_resource_class(assignment['request'], assignment.get('q3_evaluator'), saved, preparation_detail=True,
                                                     workload=assignment.get('preparation_workload'))
            # Previously assigned attempts may predate evaluator metadata. Their
            # samples stay in the conservative count-DP profile.
            job = dict(state=resource, resource_class=kind, dp_workers=Resources.runtime_cpu_footprint(saved, request=assignment['request'], evaluator=assignment.get('q3_evaluator')),
                       peak_rss_bytes=peak,current_rss_bytes=sample['rss_bytes'],
                       rss_high_water_sum_bytes=max(previous.get('rss_high_water_sum_bytes',0),sample.get('rss_high_water_sum_bytes',0)),
                       **cpu_observation)
            if (assignment['request'].get('preparation') or {}).get('stage') == 'determination':
                job['job_id'] = assignment['job_id']
            if use_pss:
                pss_previous = previous
                if background_pss:
                    # The live PBS offer uses node headroom. Per-process PSS
                    # is still sampled, but an expensive smaps read cannot
                    # hold up the next poll or age out its readiness proofs.
                    pss_previous = self._collect_owned_pss(attempt, pid, previous, observed)
                job.update(Resources.owned_pss_observation(sample, pss_previous, observed))
            if kind.startswith('preparation:compile:') and (self.profile.get('slot_policy') or {}).get(
                    'dynamic_cold_compile_backfill') is True:
                start = previous.get('compile_start_clock') or {}
                if start.get('clock_id') != observed['clock_id']:
                    start = {}
                    if pss_due and resource == 'RUNNING':
                        try:
                            stages = timing_read(attempt/'JOB_STAGES.jsonl', expand_queue=False)
                            start = next(({'clock_id': row['clock_id'], 'monotonic': row['monotonic']}
                                for row in stages if row.get('event') == 'PREPARATION_BODY_START'
                                and row.get('stage') == 'compile' and row.get('clock_id') == observed['clock_id']
                                and type(row.get('monotonic')) in (int, float)), {})
                        except (OSError, ValueError, AttributeError):
                            pass
                if start:
                    job['compile_start_clock'] = start
            job['attempt_id'] = assignment['attempt_id']
            if saved.get(AuditPilot.PHASED_Q3) is True and resource in ('ASSIGNED', 'STARTING'):
                if (attempt/AuditPilot.Q3_PERMIT).is_file():
                    job[AuditPilot.PHASED_Q3] = 'permitted'
                elif (attempt/AuditPilot.Q3_READY).is_file():
                    job[AuditPilot.PHASED_Q3] = 'ready'
                    ready_to_execute[job['attempt_id']] = (attempt, assignment)
                else:
                    job[AuditPilot.PHASED_Q3] = 'checking'
            if assignment.get(AuditPilot.ASSIGNED) is True:
                job['pressure_audit'] = True
            if resource == 'EXITED' and state == 'UNKNOWN' and not Preparation.is_preparation(assignment):
                detail = persisted['detail']
                technical = detail.get('technical_q3_exit') or {}
                stopped = detail.get('pbs_attempt_exit') or {}
                # Memory failures, SIGKILL and unexplained exits do not establish
                # that the configured mixed-trial reservation remains suitable.
                for proof in (technical, stopped):
                    if (proof.get('session_ended') is True and detail.get('resource_released') is True
                            and all(proof.get(k) == assignment[k] for k in PBSAttempt.IDENTITY)
                            and (proof.get('operator_stop') is True or proof.get('reason') in (
                                'PBS_PHYSICAL_ALLOCATION_ENDED','PBS_KEEPER_SESSION_ENDED',
                                'TECHNICAL_ERRNO_5','TECHNICAL_ERRNO_28','TECHNICAL_ERRNO_122'))):
                        job['external_trial_interruption'] = True
            if resource in ('COMPLETED_PENDING_TRANSFER','TRANSFERRED'):
                job['terminal_success'] = Resources.successful_terminal_sample(attempt, validated_q3_peak=q3_peak, outcome=outcome)
                if getattr(self,'_resource_host',None) is not None and job['terminal_success']:
                    job['measurement_host']=Resources.terminal_execution_host(attempt/'TRANSPORT_TIMING.jsonl',
                        assignment['job_id'],assignment['attempt_id'])
                    job['terminal_success']=job['measurement_host']==self._resource_host
            if job.get('terminal_success') is True:
                job.update(Resources.terminal_memory_metrics(previous, q3_sample, attempt))
            if (state in ('ASSIGNED','STARTING','RUNNING','UNKNOWN') and resource!='EXITED'
                    and Resources.owned_sample_changed(previous,job)):
                diagnostic_atomic(path,dict(observed,**job))
            if type(saved.get('task_memory_bytes')) is int and saved['task_memory_bytes']>0:
                job['declared_memory_bytes']=saved['task_memory_bytes']
            if resource == 'RUNNING' and unified:
                # The launch file is written once per attempt. Cache only
                # complete evidence matching its currently owned supervisor.
                launch = previous_launches.get(attempt)
                if launch is None or pid is None or launch['supervisor_pid'] != pid:
                    launch = PBSAttempt.read(attempt/'WORKER_LAUNCH.json') or {}
                epoch = launch.get('epoch')
                age = time.time()-epoch if type(epoch) in (int, float) else 0
                owned_launch = (pid is not None and launch.get('supervisor_pid') == pid
                                and type(launch.get('pid')) is int and launch['pid'] > 0
                                and type(epoch) in (int, float) and age >= 0)
                if owned_launch:
                    launch_records[attempt] = launch
                job['launch_observed'] = bool(owned_launch and sample['rss_bytes'] and
                                              age >= PBSAttempt.STOP_GRACE_SECONDS)
                job['recent_live_launch'] = owned_launch and age < 3*PBSAttempt.STOP_GRACE_SECONDS
                if (owned_launch and age < PBSAttempt.STOP_GRACE_SECONDS
                        and sample['rss_bytes'] > 0 and sample.get('cpu_sample_consistent') is True):
                    identity = (pid, launch['pid'], epoch, observed['clock_id'])
                    point = startup_rss_observation(attempt, assignment, sample, observed, identity,
                                                    previous_startup_rss.get(attempt))
                    if point is not None:
                        startup_rss[attempt] = point
                        if point[3] is not None:
                            job.update(launch_observed=True, startup_rss_growth_bytes=point[3])
            if job['state'] in Resources.OCCUPIED:
                charges[attempt] = job
            jobs.append(job)
            observation = Resources.owned_preparation_observation(attempt, assignment, saved, peak, memory_sample=job)
            if observation is not None:
                if observation.get('completed') is True and job.get('measurement_host'):
                    self._bind_observation_host(observation,job['measurement_host'])
                preparation_observations.append(observation)
        self._live_startup_rss = startup_rss
        self._last_active_charges = charges
        self._live_launch_records = launch_records
        jobs.extend(getattr(self,'_terminal_class_resources',self._terminal_resources).values())
        preparation_observations.extend(self._terminal_preparation_observations.values())
        feedback_path = self.capacity_state_dir / 'CAPACITY_FEEDBACK.json'
        state_path = self.capacity_state_dir / 'SLOT_STATE.json'
        feedback = getattr(self, '_native_capacity_feedback', None)
        if feedback is None:
            feedback = read(feedback_path) if feedback_path.exists() else {}
        if getattr(self,'_resource_host',None) and feedback.get('resource_host')!=self._resource_host:
            feedback={}  # wait for the current controller's actual capacity feedback
        feedback = dict(feedback, mixed_task_class_quotas=getattr(self, 'mixed_task_class_quotas', False))
        previous = read(state_path) if state_path.exists() else {}
        resources = self.resource_snapshot() if (self.profile.get('slot_policy') or {}).get('mode') == 'auto' else {}
        if unified:
            resources['pbs_part_base_memory_bytes'] = self._pbs_part_base_memory()
        profile = self.profile
        tuning = {}
        job = os.environ.get('PBS_JOBID')
        if getattr(self, '_resource_host', None) and job:
            tuning = pbs_backfill_tuning(pbs_backfill_tuning_path(self.work, job), stamp())
            if tuning:
                profile = dict(profile, slot_policy=dict(profile['slot_policy'], **tuning))
        state, report = Resources.decide_slots(profile, previous, resources, jobs, feedback,
            peer_peaks=self._peer_resource_samples())
        if tuning:
            state['pbs_backfill_tuning'] = dict(tuning, decision_stage=report['stage'],
                offered_slots=report['slots'], **({'overlap': report['pbs_overlap_pilot']}
                    if 'pbs_overlap_pilot' in report else {}))
        else:
            state.pop('pbs_backfill_tuning', None)
        self._update_readiness_headroom(report, jobs)
        if preparation_observations:report['preparation_observations'] = preparation_observations
        report['preparation_class_version'] = 3
        if AuditPilot.audit_prefetch_enabled(self.profile):
            peaks = state.get('task_resource_peaks') or {}
            report['local_measured_audit_classes'] = [kind for kind, sample in peaks.items()
                if kind.startswith('preparation:audit:') and sample.get('terminal_samples', 0) >= 2]
        self.slots = report['capacity']
        self._storage_offer(report)
        if unified:
            if not hasattr(self, '_live_headroom_history'):
                self._live_headroom_history = deque()
            previous_cpu = getattr(self, '_live_admission_cpu', None)
            self._live_admission_cpu = current_cpu = Resources.node_cpu_ticks()
            cpu_percent = Resources.pbs_utilization(resources, (), stamp(), previous_cpu, current_cpu)['node_cpu_percent']
            if cpu_percent is not None:
                machine_cpus = resources.get('machine_cpu_count') or resources.get('allowed_cpu_count') or 0
                resources['observed_live_cpu_cores'] = cpu_percent/100*machine_cpus
            if phased_q3:
                report[AuditPilot.PHASED_Q3] = True
            permits = AuditPilot.unified_offer(self.profile, report, jobs, resources, self._live_headroom_history,
                                              state.get('task_resource_peaks', {}), pending_poll=pending_poll)
            headroom = report['pbs_live_headroom']
            self._note_live_cpu_accounting(headroom)
            now = time.monotonic()
            previous_wait = getattr(self, '_live_q3_wait_sample', None)
            if not hasattr(self, '_live_q3_wait_seconds'):
                self._live_q3_wait_seconds = {}
            if previous_wait is not None:
                elapsed = now-previous_wait[0]
                if 0 <= elapsed <= Resources.PSS_SAMPLE_MAX_AGE:
                    for reason in previous_wait[1]:
                        seconds = self._live_q3_wait_seconds
                        seconds[reason] = seconds.get(reason, 0.) + elapsed
            self._live_q3_wait_sample = (now, [reason for reason in ('ready_q3_waiting_startup',
                                                                   'ready_q3_waiting_poll') if headroom[reason]])
            for attempt_id in permits:
                self._permit_q3_execute(*ready_to_execute[attempt_id])
            state.update(target_slots=report['capacity'], stage=report['stage'])
            self.slots = report['capacity']
        elif self.profile.get(AuditPilot.LIVE_HEADROOM) or self.profile.get(AuditPilot.POLICY):
            if self.profile.get(AuditPilot.LIVE_HEADROOM):
                if not hasattr(self, '_audit_headroom_history'):
                    self._audit_headroom_history = deque()
                AuditPilot.live_headroom_offer(self.profile, report, jobs, resources, self._audit_headroom_history,
                                               peaks=state.get('task_resource_peaks', {}))
            else:
                AuditPilot.offer(self.profile, report, state.get('task_resource_peaks', {}), jobs, resources, now=time.time())
            self.slots = report['capacity']
            if AuditPilot.PBS_POLICY in self.profile and report.get(AuditPilot.ASSIGNED):
                pilot_shape = (tuple(report.get('admitted_task_classes', ())), report['occupied'], report['slots'])
                if pilot_shape != getattr(self, '_pressure_offer_shape', None):
                    self._pressure_offer_shape = pilot_shape
                    event(self.profile, 'PBS_AUDIT_PRESSURE_OFFER', occupied=report['occupied'],
                          **report.get('pbs_audit_pressure', {}))
        self._record_pbs_utilization(report, jobs, overlap_enabled=tuning.get('pbs_overlap_pilot') is True)
        if report['mode'] == 'AUTO':
            if previous.get('target_slots') != state.get('target_slots') or previous.get('stage') != report['stage']:
                feedback = report['feedback']
                headroom = report.get('pbs_live_headroom')
                detail = {}
                if headroom is not None:
                    # The current feedback file already holds the full queue.
                    # Capacity changes can occur several times per second.
                    feedback = {key: feedback[key] for key in (
                        'ready_jobs_now', 'capacity_ready_jobs', 'wait_counts', 'storage_reservation_wait_jobs',
                    ) if key in feedback}
                    detail['live_headroom'] = {key: headroom[key] for key in (
                        'free_bytes', 'guard_bytes', 'launch_window', 'pending_launches', 'extra_compile_launches',
                        'poll_reserved_launches', 'poll_reserved_cpu', 'poll_startup_pacing_reservations',
                        'launch_guard_bytes', 'launch_unit_bytes', 'preflight_pending', 'offer_bounds', 'offer_limit',
                        'memory_scope', 'part_free_bytes', 'compile_memory_bytes', 'poll_reserved_compile_bytes',
                        'early_observed_launches', 'cpu_accounting',
                    ) if key in headroom}
                event(self.profile, 'SLOT_CAPACITY_DECISION', capacity=report['capacity'], stage=report['stage'],
                      reasons=report['reasons'], limits=report['limits'],
                      occupied_cpu_cores=report.get('occupied_cpu_cores'),
                      dp_workers_per_q3=report['dp_workers_per_q3'], feedback=feedback, **detail)
            comparable = lambda value: {key:item for key,item in value.items() if key not in ('decision_clock','monotonic')}
            if comparable(state)!=comparable(previous) and not diagnostic_atomic(state_path,state):
                report.update(slots=0,storage_persist_error=True)
            if self.profile.get('persist_resource_offer') is True:
                offer_path=self.work/'RESOURCE_OFFER.json'
                try:old_offer=read(offer_path) if offer_path.is_file() else None
                except (OSError,ValueError):old_offer=None
                if report!=old_offer:diagnostic_atomic(offer_path,report)
        return report

    def _permit_q3_execute(self, attempt, assignment):
        part = PBSAttempt.controller_rollover_part()
        if (self.stop.is_set()
                or (part is not None and ((part/'STOP_REQUESTED.json').exists()
                                         or (part.parent.parent/'STOP_REQUESTED.json').exists()))
                or attempt in getattr(self, 'unowned_attempts', ())
                or attempt in getattr(self, 'outside_current_run', ())):
            return
        binding = AuditPilot.unified_binding(self.profile)
        owner = PBSAttempt.read(attempt/PBSAttempt.OWNER)
        if (not binding or not owner or PBSAttempt.read(attempt/AuditPilot.Q3_READY) != owner
                or any(owner.get(key) != assignment.get(key) for key in PBSAttempt.IDENTITY)
                or owner.get('pbs_job_id') != binding['job_id']
                or owner.get('allocation_dir') != str(Path(binding['allocation_dir']).resolve())
                or owner.get('clock_id') != stamp()['clock_id']
                or PBSAttempt.stop_requested(attempt, owner)
                or not process_alive(owner.get('supervisor_pid'), attempt)):
            return
        try:
            exclusive(attempt/AuditPilot.Q3_PERMIT, owner)
        except FileExistsError:
            pass
        except OSError as error:
            if error.errno not in (errno.ENOSPC, errno.EDQUOT):
                raise

    def _readiness_cpu_baseline(self, cpu, now=None):
        """Return the CPU sample that averages node use over the recent window.

        Short Q3 waves move the instantaneous node CPU between a few and most
        cores within seconds. Sizing dry-checks on the last poll interval then
        alternately starves and floods the next wave. The node-wide average
        over ``readiness_cpu_average_seconds`` (60 s by default) smooths that
        cycle; each dry-check is still charged one CPU at launch selection.
        """
        now = time.monotonic() if now is None else now
        window = self.profile.get('readiness_cpu_average_seconds', READINESS_CPU_AVERAGE_SECONDS)
        if type(window) not in (int, float) or not 0 <= window <= 3600:
            window = READINESS_CPU_AVERAGE_SECONDS
        samples = getattr(self, '_readiness_cpu_samples', None)
        if samples is None:
            samples = self._readiness_cpu_samples = deque()
        # Keep the newest sample at least one window old as the baseline.
        while len(samples) > 1 and now - samples[1][0] >= window:
            samples.popleft()
        baseline = samples[0][1] if samples else None
        if cpu is None:
            samples.clear()
        else:
            samples.append((now, cpu))
        return baseline

    def _update_readiness_headroom(self, report, jobs=()):
        workers = getattr(self, '_native_readiness_workers', None)
        if (workers is None or self.profile.get('parallel_hchain_readiness') is not True
                or self.host_id != 'local' or not os.environ.get('PBS_JOBID')
                or os.environ.get('RPE_PBS_INDEPENDENT_PREPARATION') != '1'):
            return
        cpu = Resources.node_cpu_ticks()
        previous_cpu = self._readiness_cpu_baseline(cpu)
        resources = report.get('resources') or {}
        if binding := AuditPilot.unified_binding(self.profile):
            allocation, _ = AuditPilot.allocation_memory(binding)
            free = AuditPilot.pbs_headroom(allocation, resources) or 0
            own_memory = sum((job.get('current_pss_bytes') or job.get('current_rss_bytes') or 0)
                             for job in jobs if job['state'] in Resources.OCCUPIED)
            share = binding['memory_bytes'] - resources.get('pbs_part_base_memory_bytes', 0) - own_memory
            resources = dict(resources, remaining_group_memory_bytes=max(0, min(free, share)))
        node_cpus = Resources.shared_node_cpus(self.profile)
        # A package lane's static share is compared with its own tasks; the
        # node-wide CPU also contains the sibling lanes' work.
        own = (sum(Resources.seen_cpu_cores(job) for job in jobs if job['state'] in Resources.OCCUPIED)
               if node_cpus is not None else None)
        report['readiness_headroom_limit'] = min(workers, Resources.pbs_readiness_headroom(
            resources, Resources.node_cpu_percent(previous_cpu, cpu), own_cpu_cores=own, node_cpus=node_cpus))

    def _http(self, endpoint, payload):
        data = json.dumps(payload, allow_nan=False).encode()
        from .rpe_q3_coordinator import RPC_TIMEOUT_HEADER

        request = urllib.request.Request(self.controller + endpoint, data=data, headers={'Content-Type': 'application/json'})
        timeout = 10
        if endpoint == '/v1/complete':
            timeout = self.profile.get('completion_timeout_seconds', 60)
        elif (endpoint == '/v1/poll' and self.host_id == 'local'
              and self.profile.get('local_result_manifest') is True):
            # A large, durable same-node queue can take longer than the remote
            # RPC deadline to publish an assignment. Let the original reply
            # finish rather than repeatedly claiming and losing its receipt.
            timeout = 120
        # The independent metadata lanes each have one sender.
        slots = None if endpoint in ('/v1/prefetch', '/v1/readiness') else self._http_slots
        deadline = getattr(self, '_release_transfer_deadline', None)
        if deadline is None:
            with slots if slots is not None else nullcontext():
                request.add_header(RPC_TIMEOUT_HEADER, str(int(timeout*1000)))
                with self._rpc_backoff.request(endpoint), urllib.request.urlopen(request, timeout=timeout) as response:
                    return json.load(response)
        if slots is not None and not slots.acquire(timeout=max(0, deadline-time.monotonic())):
            raise TimeoutError('Release transfer grace ended')
        try:
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise TimeoutError('Release transfer grace ended')
            timeout = min(timeout, remaining)
            request.add_header(RPC_TIMEOUT_HEADER, str(int(timeout*1000)))
            with self._rpc_backoff.request(endpoint), urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        finally:
            if slots is not None:
                slots.release()

    def _post(self, endpoint, payload):
        return self.transport(endpoint, dict(host_id=self.host_id, **payload))

    def _validate_acquisition(self, assignment):
        """An allocation worker may also enforce a deployed release contract."""

    def _acquire(self, assignment):
        assignment = deepcopy(assignment)
        safe_id(assignment['job_id']); safe_id(assignment['attempt_id'])
        referenced = Q3_ROUTE_REFERENCE in assignment
        try:
            if referenced:
                sha = assignment.pop(Q3_ROUTE_REFERENCE)
                if 'route' in assignment['request'] or not self.profile.get('central_artifact_cache_directory'):
                    raise ValueError('Route reference requires the shared cache')
                assignment['request']['route'] = json.loads(worker_cache(self.profile).read_verified_bytes(sha))
            if digest(assignment['request']) != assignment['request_sha256']:
                raise ValueError('Assignment request SHA256 differs')
        except (OSError, ValueError):
            if referenced:
                # The next poll replays the same owner with its inline route.
                self._shared_q3_route_cache_failed = True
            raise
        incoming = assignment.pop('artifact_blobs', {})
        if Preparation.is_preparation(assignment):
            cache = worker_cache(self.profile)
            cache.put(incoming)
            hashes = list(Preparation.assigned_artifacts(assignment).values())
            hashes += Preparation.missing_metadata_bundle_hashes(assignment, self.profile)
            missing = cache.missing(hashes)
            if missing:
                cache.put(self._post('/v1/artifacts/get', dict(hashes=missing))['blobs'])
            if cache.missing(hashes):raise ValueError('Preparation input artifacts not available')
        else:
            hashes = hchain_q3_hashes(assignment['request'])
            if hashes:
                cache = worker_cache(self.profile)
                cache.put(incoming)
                for sha in cache.missing(hashes.values()):
                    cache.put(self._post('/v1/artifacts/get', dict(hashes=[sha]))['blobs'])
                if cache.missing(hashes.values()):
                    raise ValueError('H-chain Q3 input artifacts not available')
        # Fixed release validation also checks the preparation input metadata.
        # It needs the verified bundles but must precede durable ownership.
        self._validate_acquisition(assignment)
        attempt = self.work / assignment['job_id'] / assignment['attempt_id']
        attempt.mkdir(parents=True, exist_ok=True)
        if (attempt / 'ASSIGNMENT.json').exists():
            before = read(attempt / 'ASSIGNMENT.json')
            if before != assignment:
                raise ValueError('Assignment changed for existing attempt')
            self.records[attempt] = before
            return
        # Publish the active discovery entry before the authoritative assignment.
        # An interrupted entry without ASSIGNMENT cannot launch anything.
        if getattr(self,'_indexed_spool',False):
            self._indexed_active.add(str(attempt.relative_to(self.work)))
            self._save_indexed_spool()
        # ASSIGNMENT becomes visible only after the exact request/profile are durable.
        selected_profile = select_host_profile(self.profile, assignment)
        if not Preparation.is_preparation(assignment):
            selected_profile['host_prefix_cache_directories']=list(Storage.prefix_caches(self.profile))
        if 'pbs' in self.profile:
            selected_profile['pbs'] = deepcopy(self.profile['pbs'])
        if assignment.get(AuditPilot.UNIFIED) is True:
            binding = AuditPilot.unified_binding(self.profile)
            if not binding:
                raise ValueError('Live memory scheduling assignment is outside its local PBS allocation')
            selected_profile.update({AuditPilot.UNIFIED: True, AuditPilot.PBS_POLICY: binding})
            if (getattr(self, '_native_launch', None) is not None
                    and (self.profile.get('slot_policy') or {}).get('mode') == 'auto'
                    and not Preparation.is_preparation(assignment)):
                selected_profile[AuditPilot.PHASED_Q3] = True
        elif assignment.get(AuditPilot.ASSIGNED) is True and AuditPilot.PBS_POLICY in self.profile:
            selected_profile[AuditPilot.PBS_POLICY] = self.profile[AuditPilot.PBS_POLICY]
        atomic(attempt / 'ORIGINAL_REQUEST.json', assignment['request'])
        atomic(attempt / 'WORKER_PROFILE.json', selected_profile)
        save_state(attempt, 'ASSIGNED')
        atomic(attempt / 'ASSIGNMENT.json', assignment)
        self.records[attempt] = assignment
        event(self.profile, 'ASSIGNED', job_id=assignment['job_id'], attempt_id=assignment['attempt_id'])
        timing_append(attempt/'TRANSPORT_TIMING.jsonl','WORKER_ASSIGNMENT_DURABLE',
            job_id=assignment['job_id'],attempt_id=assignment['attempt_id'])

    def _launch(self, attempt):
        # Durable before Popen: an interrupted handoff is ambiguous, never retried.
        profile = select_host_profile(read(attempt / 'WORKER_PROFILE.json'), read(attempt / 'ASSIGNMENT.json'))
        save_state(attempt, 'STARTING', automatic_retry=False)
        # Supervising is transport work. A provider's interpreter can be a
        # narrowly scoped launcher that deliberately rejects worker scripts.
        command = [sys.executable, '-B', str(Path(__file__).resolve().parents[2] / 'scripts/run_rpe_q3_worker.py'),
                   '--supervise-attempt', str(attempt)]
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
        env.pop(Q3_READINESS_CACHE_ENV, None)
        if cache := getattr(self, '_native_readiness_cache', None):
            env[Q3_READINESS_CACHE_ENV] = str(cache.directory)
        with (attempt / 'WORKER_SUPERVISOR.log').open('a') as log:
            process = subprocess.Popen(command, cwd=profile['root'], env=env,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            self.processes[attempt] = process
            self._launched_here.add(attempt)
        exclusive(attempt / 'SUPERVISOR_LAUNCH.json', dict(pid=process.pid, epoch=time.time()))

    def _poll_supervisor(self, attempt, process):
        code = process.poll()
        if code is not None and self.processes.pop(attempt, None) is process:
            # A collection thread and the worker loop may observe the same exit.
            event(self.profile, 'SUPERVISOR_RETURN', job_id=attempt.parent.name, attempt_id=attempt.name,
                  returncode=code if code >= 0 else None, signal=-code if code < 0 else None)
        return code

    def _reap_supervisors(self):
        # Transfer can retire the attempt before its detached supervisor exits.
        for attempt, process in self.processes.copy().items():
            self._poll_supervisor(attempt, process)

    def _reconcile(self, attempt, assignment):
        process = self.processes.get(attempt)
        if process is not None and self._poll_supervisor(attempt, process) is None:
            return read(attempt / 'WORKER_STATE.json')
        state = read(attempt / 'WORKER_STATE.json')
        if state['detail'].get(AuditPilot.ENDED):
            return state
        if (state['state'] in ('RUNNING', 'UNKNOWN')
                and (attempt/AuditPilot.MEMORY_FAILURE_STOP).is_file()
                and supervisor_session_ended(attempt)):
            try:
                evidence = AuditPilot.completed_logged_pbs_memory_failure(
                    attempt, assignment, self.profile, read(attempt/PBSAttempt.OWNER),
                    PBSAttempt.read(attempt/'PROCESS_RETURN.json') or {})
            except (OSError, TypeError, ValueError, KeyError):
                evidence = None
            if evidence:
                return save_state(attempt, 'UNKNOWN', reason='LOCAL_AUDIT_MEMORY_PRESSURE', automatic_retry=False,
                                  resource_released=True, **{AuditPilot.ENDED: evidence})
        proof = state.get('detail', {}).get('pbs_attempt_exit')
        if state['state'] in ('STARTING', 'RUNNING', 'UNKNOWN') and (attempt / PBSAttempt.OWNER).is_file():
            if not proof:
                proof = PBSAttempt.exit_evidence(attempt, assignment, self.profile, supervisor_session_ended)
            if proof and proof['operator_stop']:
                if state['detail'].get('pbs_attempt_exit') != proof:
                    state = save_state(attempt, 'UNKNOWN', reason='OPERATOR_PBS_ATTEMPT_STOP',
                                       automatic_retry=False, resource_released=True, pbs_attempt_exit=proof)
                return state
        if state['state'] in ('STARTING', 'RUNNING') or (
                state['state'] == 'UNKNOWN' and not state['detail'].get('technical_q3_exit')
                and not (attempt / PBSAttempt.INTERRUPTED).is_file()
                and (attempt / 'PROCESS_RETURN.json').is_file()
                and time.monotonic()>=getattr(self,'_unknown_recheck_after',{}).get(attempt,0)):
            for pid in launch_pids(attempt):
                if process_alive(pid, attempt) is not False:
                    return state
            # A process could have started before its first marker was saved.
            # Without a live known supervisor or receipt there is no safe retry.
            if (attempt / 'PROCESS_RETURN.json').exists():
                try:
                    if state['state']=='UNKNOWN' and not Preparation.is_preparation(assignment):
                        from .rpe_q3_recovery import prepare_collection_retry
                        ended = bool(proof and proof.get('session_ended') is True and not proof.get('operator_stop')) or (
                            not (attempt/PBSAttempt.OWNER).is_file() and supervisor_session_ended(attempt))
                        if ended and prepare_collection_retry(attempt, ended=True):
                            state = save_state(attempt, 'UNKNOWN', **dict(state['detail'], collection_retry_pending=True))
                    observed = validate_completed(read(attempt / 'WORKER_PROFILE.json'), assignment, attempt)
                    state = save_state(attempt, 'COMPLETED_PENDING_TRANSFER', outcome_status=observed['status'], recovered=True)
                    event(self.profile, 'RECOVER_COMPLETED', job_id=assignment['job_id'], attempt_id=assignment['attempt_id'])
                except Exception as error:
                    if not hasattr(self,'_unknown_recheck_after'):self._unknown_recheck_after={}
                    self._unknown_recheck_after[attempt]=time.monotonic()+5
                    detail=dict(reason=str(error),automatic_retry=False)
                    from .rpe_q3_recovery import collection_retry_pending
                    if not Preparation.is_preparation(assignment) and collection_retry_pending(attempt):
                        detail['collection_retry_pending'] = True
                    if (state['state']!='UNKNOWN' or any(state['detail'].get(k)!=v for k,v in detail.items())
                            or bool(state['detail'].get('collection_retry_pending')) != bool(detail.get('collection_retry_pending'))):
                        state=save_state(attempt,'UNKNOWN',**detail)
            else:
                state = save_state(attempt, 'UNKNOWN', reason='LAUNCH_STATE_UNCERTAIN_NO_ADAPTER_EXIT_RECEIPT', automatic_retry=False)
        if state['state'] == 'UNKNOWN':
            detail = state['detail']
            if detail.get('prelaunch_rejection') is None and (rejection := dry_check_rejection(attempt, assignment)):
                state = save_state(attempt, 'UNKNOWN', **dict(detail, resource_released=True, prelaunch_rejection=rejection))
            elif not detail.get('resource_released'):
                if proof:
                    state = save_state(attempt, 'UNKNOWN', **dict(
                        detail, resource_released=True, automatic_retry=False, pbs_attempt_exit=proof))
                elif not (attempt / PBSAttempt.OWNER).is_file() and resource_state(attempt, 'UNKNOWN') == 'EXITED':
                    state = save_state(attempt, 'UNKNOWN', **dict(detail, resource_released=True))
        if state['state'] == 'UNKNOWN' and not state['detail'].get('technical_q3_exit'):
            from .rpe_q3_recovery import worker_exit
            ended = bool(proof and proof.get('session_ended') is True) or (
                not (attempt / PBSAttempt.OWNER).is_file() and supervisor_session_ended(attempt))
            recovery = worker_exit(attempt, assignment, ended=ended, pbs_proof=proof)
            if recovery is not None:
                state = save_state(attempt, 'UNKNOWN', **dict(state['detail'],
                    technical_q3_exit=recovery, resource_released=True))
        return state

    def _prepare_challenge_artifacts(self, challenges):
        stop = getattr(self, '_native_readiness_stop', None)
        if stop is not None and stop.is_set():
            raise InterruptedError('Readiness stopped before artifact lookup')
        hashes=[]
        for assignment in challenges:
            if Preparation.is_preparation(assignment):hashes.extend(Preparation.missing_metadata_bundle_hashes(assignment,self.profile))
            else:hashes.extend(hchain_q3_hashes(assignment.get('request',{})).values())
        if not hashes:return
        cache=worker_cache(self.profile)
        for sha in cache.missing(hashes):
            if stop is not None and stop.is_set():
                raise InterruptedError('Readiness stopped before artifact transfer')
            try:
                blobs = self._post('/v1/artifacts/get', dict(hashes=[sha]))['blobs']
            except urllib.error.HTTPError as error:
                raise ValueError(f'Cannot fetch preparation bundle {sha}: {error}') from error
            cache.put(blobs)

    def _upload_artifacts(self, attempt, assignment):
        if not Preparation.is_preparation(assignment):return
        outcome = read(attempt/'OUTCOME.json')
        manifest = outcome.get('artifacts', {})
        hashes = list(dict.fromkeys(manifest.values()))
        missing = self._post('/v1/artifacts/missing', dict(hashes=hashes))['missing']
        cache = worker_cache(self.profile)
        Preparation.cache_deferred_artifacts(assignment, attempt, outcome, cache, missing)
        # The controller explicitly supplies this path to its local worker.
        # Only immutable worker-CAS objects are linked; remote workers use RPC.
        shared = self.profile.get('central_artifact_cache_directory')
        if shared and missing:
            from .rpe_preparation_artifacts import ArtifactCache
            central = ArtifactCache(Path(shared))
            original_missing = len(missing)
            missing = [sha for sha in missing
                       if not central.share_verified_file(cache.path(sha), sha)]
            # The normal central endpoint still checks the shared object bytes.
            if len(missing) != original_missing:
                missing = self._post('/v1/artifacts/missing', dict(hashes=hashes))['missing']
        # Upload one missing immutable object at a time. Reconnect asks again,
        # so completed large objects are never retransmitted with every status.
        for sha in missing:
            self._post('/v1/artifacts/put', dict(blobs=cache.get([sha])))

    def _check_challenges(self, challenges, report, *, runtime_cache=None):
        parallel = max(1, min(len(challenges), int(report.get('slots') or 1)))
        if runtime_cache is not None:
            return host_fingerprints(self.profile, challenges, q3_parallel=parallel, runtime_cache=runtime_cache,
                                     readiness_cache=getattr(self, '_native_readiness_cache', None))
        # Share only the stat-bound view facts. Runtime package probes are
        # never cached across independent calls (interpreter stat alone does
        # not establish the installed package state).
        cache=getattr(self,'_readiness_view_cache',None)
        if len(challenges)>1 or cache is not None:
            from .rpe_plan_readiness import RuntimeProbeBatch
            if cache is None:
                try:cache=self._readiness_view_cache=RuntimeProbeBatch(view_ttl=30.)
                except TypeError:cache=None  # old fixed overlay has no shared-view cache
        elif challenges:
            key=challenges[0].get('request',{}).get('route',{}).get('view_commit')
            if key and key==getattr(self,'_last_readiness_view',None):
                from .rpe_plan_readiness import RuntimeProbeBatch
                try:cache=self._readiness_view_cache=RuntimeProbeBatch(view_ttl=30.)
                except TypeError:cache=None
            self._last_readiness_view=key
        return host_fingerprints(self.profile,challenges,q3_parallel=parallel,**({'view_cache':cache} if cache is not None else {}))

    def _check_readiness_batch(self, challenges, report, *, runtime_cache=None):
        ready, failed = [], {}
        for assignment in challenges:
            try:
                self._prepare_challenge_artifacts([assignment])
            except (OSError, ValueError) as error:
                failed[assignment['job_id']] = str(error)
            else:
                ready.append(assignment)
        stop = getattr(self, '_native_readiness_stop', None)
        if ready and stop is not None and os.environ.get('PBS_JOBID'):
            result = PBSAttempt.run_readiness_probe(self.profile, ready, stop, batch=runtime_cache is not None,
                cache=getattr(self, '_native_readiness_cache', None))
        else:
            result = (self._check_challenges(ready, report, runtime_cache=runtime_cache)
                      if runtime_cache is not None else self._check_challenges(ready, report))
        result.setdefault('readiness_errors', {}).update(failed)
        return result

    inline_readiness_retry = True

    def _timed_readiness(self, item, report, runtime_cache=None):
        started = time.monotonic()
        result = (self._check_readiness_batch([item], report, runtime_cache=runtime_cache)
                  if runtime_cache is not None else self._check_readiness_batch([item], report))
        checked_at = time.monotonic()
        return dict(result, readiness_seconds=checked_at-started), checked_at

    def _queue_readiness_publication(self, item, future):
        stop = getattr(self, '_native_readiness_stop', None)
        if future.cancelled() or self.stop.is_set() or (stop is not None and stop.is_set()):
            return
        try:
            observations, checked_at = future.result()
        except (OSError, ValueError, KeyError, subprocess.SubprocessError):
            return  # The poll path still handles and logs the failure.
        job = item['job_id']
        facts = observations.get('host_fingerprints', {}).get(job)
        if facts is None and job not in observations.get('readiness_errors', {}):
            return
        with self._native_publication_lock:
            self._native_publications[job] = dict(request_sha256=item['request_sha256'],
                                                  checked_at=checked_at, facts=facts)
            if not self._native_publishing:
                self._native_publishing = True
                self._native_publication_lane.submit(self._publish_readiness)

    def _publish_readiness(self):
        while True:
            with self._native_publication_lock:
                if self.stop.is_set() or not self._native_publications:
                    self._native_publishing = False
                    return
                observations = self._native_publications
                self._native_publications = {}
            after = time.monotonic() - NATIVE_READINESS_SECONDS
            current = {job: proof for job, proof in observations.items() if proof['checked_at'] > after}
            if not current:
                continue
            try:
                self._post('/v1/readiness', dict(source_sha=self.source_sha, observations=current))
            except (OSError, ValueError, urllib.error.URLError):
                pass  # An older controller or a lost response can use the next poll.

    def _audit_readiness_refresh(self, report):
        preferred = (report.get('feedback') or {}).get('audit_prefetch_jobs', ())
        if not preferred or not AuditPilot.audit_prefetch_enabled(self.profile):
            return {}
        # A poll normally takes about ten seconds. Keep the existing proof
        # usable until its normal expiry while refreshing its exact request.
        now = time.monotonic()
        cache = getattr(self, '_native_proofs', {})
        return {job: cache[job][0]['request_sha256'] for job in preferred
                if job in cache and 0 < cache[job][2]-now <= 15}

    def _poll_readiness(self, report, accepting, *, defer_errors=False):
        challenges = self.eligibility_challenges if accepting else []
        if getattr(self, '_native_readiness', None) is not None:
            now = time.monotonic()
            cache, pending = self._native_proofs, self._native_probes
            current = {item['job_id']: item for item in challenges}
            for job, (item, fact, expires) in list(cache.items()):
                if expires <= now or (job in current and current[job] != item):
                    del cache[job]
            failures = getattr(self, '_native_readiness_failures', {}) if accepting else {}
            for job, (item, checked_at, _) in list(failures.items()):
                if checked_at+NATIVE_READINESS_SECONDS <= now or current.get(job, item) != item:
                    del failures[job]
            expired = 0
            for job, (item, future) in list(pending.items()):
                if not future.done():
                    continue
                del pending[job]
                try:
                    observations, checked_at = future.result()
                    if current.get(job, item) != item:
                        continue
                    if checked_at+NATIVE_READINESS_SECONDS <= now:
                        expired += 1
                        continue
                    fact = observations.get('host_fingerprints', {}).get(job)
                    if fact is not None:
                        cache[job] = (item, fact, checked_at+NATIVE_READINESS_SECONDS)
                        failures.pop(job, None)
                        elapsed = observations.get('readiness_seconds')
                        if (getattr(self, '_native_q3_completion_times', None) is not None
                                and not Preparation.is_preparation(item) and elapsed is not None):
                            previous = getattr(self, '_native_q3_check_seconds', elapsed)
                            self._native_q3_check_seconds = .75*previous + .25*elapsed
                    if accepting and job in observations.get('readiness_errors', {}):
                        cache.pop(job, None)
                        failures[job] = (item, checked_at, observations['readiness_errors'][job])
                except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                    event(self.profile, 'READINESS_OFFLINE', reason=str(error))
            # A slow assignment RPC need not hold a completed check in the
            # pool. Preserve rejections for the next ordinary poll.
            self._native_readiness_failures = failures if defer_errors else {}
            result = {'host_fingerprints': {},
                      'readiness_errors': {job: error for job, (_, _, error) in failures.items()}}
            if expired:
                event(self.profile, 'READINESS_EXPIRED_BEFORE_DELIVERY', count=expired)
            if not accepting:
                # Do not send or request proofs while admission is closed.
                # A capacity hold cannot invalidate the fixed request proof;
                # the original TTL and request-change checks still apply.
                return result
            result['host_fingerprints'] = {job: fact for job, (_,fact,_) in cache.items()}
            self._submit_native_readiness(challenges, report, failed=result['readiness_errors'])
            return result
        return self._check_readiness_batch(challenges, report)

    def _submit_native_readiness(self, challenges, report, *, failed=(), retain_unsubmitted=False):
        stop = getattr(self, '_native_readiness_stop', None)
        if stop is not None and stop.is_set():
            return
        cache, pending = self._native_proofs, self._native_probes
        refresh = self._audit_readiness_refresh(report)
        # One metadata check per free slot; keep a replacement check in
        # flight when all slots are occupied. Do not wait for a slow peer.
        limit = max(1, int(report.get('slots') or 0))
        preparation_limit = 1
        if self.profile.get('parallel_hchain_readiness') is True:
            preparation_limit = Resources.preparation_readiness_limit(self.profile, report)
            limit = max(limit, preparation_limit)
        live_limit = report.get('readiness_headroom_limit')
        if live_limit is not None:
            limit = live_limit
        preparation_pending = sum(Preparation.is_preparation(item) for item,_ in pending.values())
        mixed_readiness = self.profile.get('parallel_hchain_readiness') is True
        q3_pending = len(pending) - preparation_pending
        runtime_cache = None
        if mixed_readiness:
            challenges = list(challenges)
            # At a narrow live limit, give the other kind a turn so even
            # one lane can refill both Q3 and preparation.
            prefer_preparation = (live_limit is not None and not preparation_pending
                                  and (q3_pending > 0 or not getattr(self, '_last_readiness_preparation', True)))
            index = next((i for i,item in enumerate(challenges)
                          if Preparation.is_preparation(item) == prefer_preparation), None)
            if index is not None:
                challenges.insert(0, challenges.pop(index))
        remaining = iter(challenges)
        for item in remaining:
            job = item['job_id']
            preparation = Preparation.is_preparation(item)
            if len(pending) >= limit:
                if live_limit is not None or not mixed_readiness:
                    if retain_unsubmitted:
                        return [item, *remaining]
                    break
                pending_of_kind = preparation_pending if preparation else q3_pending
                if pending_of_kind:
                    continue
            refresh_selected = job in refresh and refresh[job] == item.get('request_sha256')
            if job in pending or job in failed or (job in cache and not refresh_selected):
                continue
            if preparation and preparation_pending >= preparation_limit:
                if retain_unsubmitted:
                    return [item, *remaining]
                continue
            if mixed_readiness and runtime_cache is None:
                from .rpe_plan_readiness import RuntimeProbeBatch

                # Reuse interpreter and fixed-view observations only for
                # checks launched by this poll. Each publishes on its own.
                view_cache = getattr(self, '_readiness_view_cache', None)
                try:
                    if view_cache is None:
                        view_cache = self._readiness_view_cache = RuntimeProbeBatch(view_ttl=30.)
                    runtime_cache = RuntimeProbeBatch(shared_view=view_cache)
                except TypeError:  # legacy fixed metadata overlay
                    runtime_cache = RuntimeProbeBatch()
            args = (item, report, runtime_cache) if runtime_cache is not None else (item, report)
            future = self._native_readiness.submit(self._timed_readiness, *args)
            pending[job] = (item, future)
            if getattr(self, '_native_publication_lane', None) is not None:
                future.add_done_callback(lambda done, challenge=item: self._queue_readiness_publication(challenge, done))
            if live_limit is not None:
                self._last_readiness_preparation = preparation
            preparation_pending += int(preparation)
            q3_pending += int(not preparation)

    def _receive_assignment(self, assignment):
        self._acquire(assignment)
        outside=getattr(self,'outside_current_run',{})
        if outside:
            attempt=self.work/assignment['job_id']/assignment['attempt_id']
            if attempt in outside:
                outside.pop(attempt,None)
                self.reported.pop(attempt,None)
        getattr(self, '_native_proofs', {}).pop(assignment['job_id'], None)

    def _outside_attempt(self, attempt, assignment, state, response, *, owner_checked):
        if (response or {}).get('disposition') != 'STATE_OUTSIDE_CURRENT_RUN':
            return False
        getattr(self, '_pressure_report_after', {}).pop(attempt, None)
        proof = response.get('retired_attempt') or {}
        if (state == 'UNKNOWN' and (proof.get('resultless_release') is True
                or assignment.get(AuditPilot.ASSIGNED) is True and (proof.get('event') == AuditPilot.REQUEUE
                    or assignment.get(AuditPilot.UNIFIED) is True and proof.get('event') in
                        ('PREPARATION_RELEASE_REQUEUED', 'Q3_TECHNICAL_REQUEUED')))
                and proof.get('host_id') == self.host_id
                and all(proof.get(k) == assignment[k] for k in PBSAttempt.IDENTITY)):
            save_state(attempt, 'SUPERSEDED', retired_attempt=proof)
            self.outside_current_run.pop(attempt, None)
        elif (state == 'COMPLETED_PENDING_TRANSFER' and response.get('ok') is True
                and proof.get('event') in ('Q3_TECHNICAL_REQUEUED','PREPARATION_RELEASE_REQUEUED',
                                           'REDISPATCH_AFTER_DRY_CHECK','PBS_READY_BUFFER_REQUEUED')
                and proof.get('host_id') == self.host_id
                and all(proof.get(k) == assignment[k] for k in PBSAttempt.IDENTITY)):
            previous = read(attempt/'WORKER_STATE.json')
            if previous['state'] == 'COMPLETED_PENDING_TRANSFER':
                save_state(attempt, 'SUPERSEDED', **dict(previous['detail'], retired_attempt=proof))
            self.outside_current_run.pop(attempt, None)
        else:
            self.outside_current_run[attempt] = (0 if state == 'COMPLETED_PENDING_TRANSFER' and not owner_checked
                                                 else time.monotonic()+30)
        return True

    def _transfer_retry_window(self, attempt, assignment, *, start=False):
        """A persistent local delivery deadline that survives poller replacement."""
        if not (self.host_id == 'local' and self.profile.get('local_result_manifest') is True):
            return None
        windows = getattr(self, '_transfer_retry_windows', None)
        if windows is None:
            windows = self._transfer_retry_windows = {}
        if attempt not in windows:
            identity = {key: assignment[key] for key in PBSAttempt.IDENTITY}
            path = attempt/TRANSFER_RETRY
            try:
                record = read(path)
                if any(record.get(key) != value for key,value in identity.items()):
                    raise ValueError('Transfer retry receipt belongs to another attempt')
            except FileNotFoundError:
                if not start:
                    return None
                record = dict(identity, **stamp(), local_deadline=time.monotonic()+TRANSFER_RETRY_SECONDS)
                atomic(path, record, publish_once=True)
            clock = stamp()
            if clock['clock_id'] == record['clock_id']:
                windows[attempt] = record['local_deadline']
            else:
                windows[attempt] = time.monotonic()+max(0., TRANSFER_RETRY_SECONDS
                                                       -max(0.,clock['epoch']-record['epoch']))
        return windows[attempt]

    def _transfer_expired(self, attempt, assignment):
        deadline = self._transfer_retry_window(attempt, assignment)
        if deadline is None or time.monotonic() < deadline:
            return False
        if not hasattr(self, '_expired_transfers'):
            self._expired_transfers = set()
        if attempt not in self._expired_transfers:
            event(self.profile, 'TRANSFER_RETRY_EXPIRED', job_id=assignment['job_id'],
                  attempt_id=assignment['attempt_id'], disposition='SAME_RUN_SUCCESSOR')
            self._expired_transfers.add(attempt)
        return True

    def _service_attempt(self, attempt, assignment, *, transfer=True):
        outside=getattr(self,'outside_current_run',None)
        if outside is None:
            outside=self.outside_current_run={}
        if attempt in outside:
            # A controller can reject the state report before the usual
            # delivery check. A replacement poller still has the local receipt.
            if transfer and getattr(self, 'host_id', None) == 'local' and self.profile.get('local_result_manifest') is True:
                try:
                    if (read(attempt/'WORKER_STATE.json')['state'] == 'COMPLETED_PENDING_TRANSFER'
                            and self._transfer_expired(attempt, assignment)):
                        return
                except (OSError, ValueError, KeyError, TypeError):
                    pass  # Continue exact ownership reconciliation.
            now=time.monotonic()
            if now<outside[attempt]:return
            # A durable owner can reappear after controller reattachment even
            # without another ASSIGNED dispatch. Query only exact ownership;
            # never launch or upload while the current run is still foreign.
            outside[attempt]=now+30
            try:
                response=self._post('/v1/attempt',{key:assignment[key] for key in ('job_id','attempt_id','request_sha256')})
            except (KeyError,OSError,ValueError,urllib.error.URLError):return
            response=response or {}
            if response.get('disposition') == 'STATE_OUTSIDE_CURRENT_RUN':
                self._outside_attempt(attempt, assignment, self._reconcile(attempt, assignment)['state'],
                                      response, owner_checked=True)
                return
            if not (response.get('ok') is True and (response.get('state') in ('ASSIGNED','STARTING','RUNNING','UNKNOWN','COMPLETED_PENDING_TRANSFER') or
                    response.get('disposition')=='STATE_ALREADY_ACCEPTED')):return
            # An unlaunched assignment still requires an exact redispatch.
            if self._reconcile(attempt,assignment)['state']=='ASSIGNED':return
            outside.pop(attempt,None);self.reported.pop(attempt,None)
        state = self._reconcile(attempt, assignment)
        if state['state'] == 'SUPERSEDED':
            return
        if state['detail'].get(AuditPilot.ENDED) and state['detail'].get('resource_released'):
            if not supervisor_session_ended(attempt):
                return  # wait for the exact owner's supervisor to release its lock
        if state['state'] == 'ASSIGNED':
            part = PBSAttempt.controller_rollover_part()
            if part is not None and PBSAttempt.controller_rollover_requested(part):
                return  # the successor will reconcile this same durable assignment
            self._launch(attempt); state = read(attempt / 'WORKER_STATE.json')
        payload = dict(job_id=assignment['job_id'], attempt_id=assignment['attempt_id'],
                       state=state['state'], detail=state['detail'])
        if 'request_sha256' in assignment:
            payload['request_sha256'] = assignment['request_sha256']
        already_accepted = state_report_failed = False
        # Timestamps are not state transitions. Keep the full state receipt
        # locally, but only report a changed state or detail.
        previous=self.reported.get(attempt) or {}
        transfer_pending = (transfer and state['state'] == 'COMPLETED_PENDING_TRANSFER'
                            and getattr(self, '_release_transfer_deadline', None) is None
                            and not (getattr(self, '_handoff_preparations_only', False)
                                     and Preparation.is_preparation(assignment)))
        direct_completion = (transfer_pending and previous.get('state') == 'RUNNING'
                             and state['detail'].get('outcome_status') in COMPLETE_Q3_OUTCOMES
                             and self.profile.get('local_result_manifest') is True
                             and not Preparation.is_preparation(assignment)
                             and attempt not in getattr(self, '_transfer_backoff', {}))
        state_report_seconds = 0.
        # A successful local completion can close an already reported RUNNING
        # attempt in one durable transaction. Retry the ordinary state report
        # if receipt delivery failed or the controller has not seen its start.
        if (not direct_completion and state['state'] != 'TRANSFERRED'
                and (state['state'] != 'UNKNOWN'
                     or time.monotonic() >= getattr(self, '_pressure_report_after', {}).get(attempt, 0))
                and (previous.get('state'),previous.get('detail')) != (state['state'],state['detail'])):
            state_report_started = time.monotonic()
            try:
                response=self._post('/v1/state', payload)
                if (response or {}).get('pressure_recovery_pending'):
                    if not hasattr(self, '_pressure_report_after'):
                        self._pressure_report_after = {}
                    self._pressure_report_after[attempt] = time.monotonic()+1
                    return
                getattr(self, '_pressure_report_after', {}).pop(attempt, None)
                self.reported[attempt] = state
                already_accepted = (response or {}).get('disposition')=='STATE_ALREADY_ACCEPTED'
                if self._outside_attempt(attempt, assignment, state['state'], response, owner_checked=False):
                    return
            except RPCBackoffActive:
                state_report_failed = True
            except (OSError, ValueError, urllib.error.URLError) as error:
                state_report_failed = True
                if getattr(error,'code',None)==409:
                    # A generic conflict is not proof of absent ownership.
                    # Ask the current controller about this exact attempt.
                    try:
                        owner={key:assignment[key] for key in ('job_id','attempt_id','request_sha256')}
                        response=self._post('/v1/attempt',owner)
                    except (KeyError,OSError,ValueError,urllib.error.URLError):
                        response={}
                    if self._outside_attempt(attempt, assignment, state['state'], response, owner_checked=True):
                        return
                event(self.profile, 'STATE_OFFLINE', job_id=assignment['job_id'], reason=str(error))
            finally:
                state_report_seconds = time.monotonic()-state_report_started
        if transfer_pending:
            if not hasattr(self,'_transfer_backoff'):self._transfer_backoff={}
            deadline,delay=self._transfer_backoff.get(attempt,(0,1))
            try:
                if self._transfer_expired(attempt, assignment):
                    return
            except (OSError, ValueError, KeyError, TypeError):
                return  # a later observation can read the exact local receipt
            if time.monotonic()<deadline:return
            try:
                started = time.monotonic()
                owner={key:assignment[key] for key in ('job_id','attempt_id','request_sha256')}
                response=None
                local = self.profile.get('local_result_manifest') is True and not Preparation.is_preparation(assignment)
                if local:
                    manifest=local_result_manifest(attempt)
                    transfer=dict(local_files=manifest)
                    size=sum(row['size'] for row in manifest.values())
                else:
                    files=result_bundle(attempt)
                    transfer=dict(files=files)
                    size=sum(len(v)*3//4-v.count('=') for v in files.values())
                receipt_prepared = time.monotonic()
                if (deadline or already_accepted or local and state_report_failed) and not Preparation.is_preparation(assignment):
                    try:observed=self._post('/v1/attempt',owner) or {}
                    except (OSError,ValueError,urllib.error.URLError):observed={}
                    if self._outside_attempt(attempt, assignment, state['state'], observed, owner_checked=True):
                        return
                    if (observed.get('ok') is True and observed.get('publication_adopted') is True
                            and observed.get('disposition')=='STATE_ALREADY_ACCEPTED'):
                        if local:
                            from .rpe_q3_coordinator import local_result_digest
                            completion_sha=local_result_digest(result_bundle_paths(attempt),manifest)
                        else:
                            completion_sha=digest(files)
                        if observed.get('completion_sha256')==completion_sha:
                            response=dict(ok=True,duplicate=True,reconciled=True);size=0
                if response is None:
                    self._upload_artifacts(attempt,assignment)
                    response=self._post('/v1/complete',dict(owner,**transfer))
                if response.get('ok') is not True:
                    raise ValueError('Controller refused completion')
                delivered = time.monotonic()
                timing = dict(upload_roundtrip_seconds=delivered-started, bytes=size,
                              state_report_seconds=state_report_seconds,
                              receipt_preparation_seconds=receipt_prepared-started,
                              delivery_seconds=delivered-receipt_prepared,
                              coalesced_terminal_report=direct_completion)
                save_state(attempt, 'TRANSFERRED', duplicate=response.get('duplicate', False))
                self._transfer_backoff.pop(attempt,None)
                getattr(self, '_transfer_retry_windows', {}).pop(attempt, None)
                Storage.reclaim_transferred_attempt(self.profile.get('storage_limit'), attempt)
                completions = getattr(self, '_native_q3_completion_times', None)
                if completions is not None and not response.get('duplicate') and not Preparation.is_preparation(assignment):
                    completions.append(delivered)
                event(self.profile, 'TRANSFER_ACK', job_id=assignment['job_id'], attempt_id=assignment['attempt_id'],
                      seconds=timing['upload_roundtrip_seconds'], bytes=size,
                      state_report_seconds=state_report_seconds, coalesced_terminal_report=direct_completion,
                      duplicate=response.get('duplicate', False))
                try:
                    self._post('/v1/transfer-metric', dict(job_id=assignment['job_id'], attempt_id=assignment['attempt_id'], timing=timing))
                except (OSError, ValueError, urllib.error.URLError) as error:
                    # Optional telemetry cannot undo a durable completion acknowledgement.
                    event(self.profile, 'TRANSFER_METRIC_OFFLINE', job_id=assignment['job_id'], reason=str(error))
            except (OSError, ValueError, urllib.error.URLError) as error:
                self._transfer_backoff[attempt]=(time.monotonic()+delay,min(delay*2,30))
                try:
                    self._transfer_retry_window(attempt, assignment, start=True)
                except (OSError, ValueError, KeyError, TypeError) as receipt_error:
                    event(self.profile, 'TRANSFER_RETRY_RECEIPT_UNAVAILABLE', job_id=assignment['job_id'],
                          reason=str(receipt_error))
                event(self.profile, 'TRANSFER_PENDING', job_id=assignment['job_id'], reason=str(error))

    def _artifact_inventory_payload(self):
        inventory = getattr(self, '_poll_inventory', None)
        return inventory.payload() if inventory else {}

    def _poll_assignments(self, acquire):
        pending = getattr(self, '_native_poll_request', None)
        if pending is not None:
            request, payload, timing, short_offer = pending
            if request.done():
                self._native_poll_request = pending = None
                try:
                    self._finish_assignment_poll(*request.result(), payload, timing, short_offer)
                except (OSError, ValueError, urllib.error.URLError) as error:
                    event(self.profile, 'POLL_OFFLINE', reason=str(error))
        started = time.monotonic()
        report = self._resource_offer(pending_poll=pending[1]) if pending is not None else self._resource_offer()
        offered_at = time.monotonic()
        active = report['occupied']
        reconciled = False
        if pending is not None and pending[0].done():
            # The reply arrived while this offer was measured. Reconcile it
            # now instead of one loop later: its CPU stays reserved until then.
            # This offer still charged the whole reservation, so it remains a
            # conservative offer. Send it only if it still offers slots;
            # otherwise the next tick measures without the reservation.
            request, payload, timing, short_offer = pending
            self._native_poll_request = pending = None
            reconciled = True
            try:
                self._finish_assignment_poll(*request.result(), payload, timing, short_offer)
            except (OSError, ValueError, urllib.error.URLError) as error:
                event(self.profile, 'POLL_OFFLINE', reason=str(error))
        if (pending is not None and acquire and getattr(self, '_native_prefetch', None) is not None
                and not self.stop.is_set()):
            storage_accepting = report.get('storage', {}).get('accepting_new_jobs', True)
            readiness = self._poll_readiness(report, storage_accepting, defer_errors=True)
            if storage_accepting:
                self._prefetch_before_poll(report, readiness, poll_wait=started-pending[2][2])
            else:
                self._cancel_native_prefetch()
        backoff = getattr(self, '_rpc_backoff', None)
        if (pending is None and acquire and not self.stop.is_set() and (not reconciled or report['slots'])
                and (backoff is None or not backoff.waiting('/v1/poll'))):
            cached = self._cached_prefixes()
            try:
                storage_accepting = report.get('storage', {}).get('accepting_new_jobs', True)
                payload = dict(slots=report['slots'], capacity=self.slots, resource_report=report, cached_prefixes=cached,
                               **self._artifact_inventory_payload(),
                               cached_metadata_bundle_sha256=Preparation.cached_metadata_bundle_hashes(self.profile), source_sha=self.source_sha,
                               accepting_new_jobs=storage_accepting,
                               durable_assignments=[[a['job_id'],a['attempt_id'],a['request_sha256']]
                                   for path,a in self.records.items() if path not in self._terminal_resources],
                               **self._poll_readiness(report, storage_accepting))
                if self.profile.get('prefetch_before_poll') is True:
                    if getattr(self, '_native_publication_lane', None) is not None:
                        payload['native_readiness_checked_at'] = {
                            job: self._native_proofs[job][2] - NATIVE_READINESS_SECONDS
                            for job in payload['host_fingerprints']}
                    if storage_accepting:
                        self._prefetch_before_poll(report, payload)
                        if self.stop.is_set():
                            return active
                    else:
                        self._cancel_native_prefetch()
                if (self.profile.get('central_artifact_cache_directory')
                        and not getattr(self, '_shared_q3_route_cache_failed', False)):
                    payload['shared_q3_route_cache'] = True
                if storage_accepting and self.profile.get('parallel_hchain_readiness') is True:
                    # Planning hints only. In-flight checks never count as proof.
                    payload['readiness_inflight'] = {
                        job: item['request_sha256']
                        for job, (item, future) in getattr(self, '_native_probes', {}).items()
                        if not future.done() and isinstance(item.get('request_sha256'), str)
                    }
                    if refresh := self._audit_readiness_refresh(report):
                        payload['audit_readiness_refresh'] = refresh
                checked_at = time.monotonic()
                short_offer = bool(report.get('pbs_overlap_pilot') or report.get('pbs_audit_pressure')
                                   or report.get('pbs_live_headroom'))
                if report['slots'] and short_offer and checked_at-offered_at > Resources.PSS_SAMPLE_MAX_AGE:
                    report.update(slots=0, capacity=active, admitted_task_classes=[], admitted_task_class_slots={})
                    for key in ('pbs_overlap_pilot', 'pbs_audit_pressure', AuditPilot.ASSIGNED):
                        report.pop(key, None)
                    if 'pbs_live_headroom' in report:
                        report['pbs_live_headroom'].update(jobs=[], wait='LIVE_SAMPLE_EXPIRED')
                    payload.update(slots=0, capacity=active)
                    self.slots = active
                timing = (started, offered_at, checked_at)
                lane = getattr(self, '_native_assignment_poll', None)
                if lane is not None:
                    request = lane.submit(self._request_assignments, payload)
                    self._native_poll_request = (request, payload, timing, short_offer)
                    wakeup = getattr(self, '_native_poll_wakeup', None)
                    if wakeup is not None:
                        request.add_done_callback(lambda _: wakeup.set())
                else:
                    self._finish_assignment_poll(*self._request_assignments(payload), payload, timing, short_offer)
            except (OSError, ValueError, urllib.error.URLError) as error:
                event(self.profile, 'POLL_OFFLINE', reason=str(error))
        return active

    def _request_assignments(self, payload):
        response = self._post('/v1/poll', payload)
        return response, time.monotonic()

    def _finish_assignment_poll(self, response, replied_at, payload, timing, short_offer):
        started, offered_at, checked_at = timing
        report = payload['resource_report']
        storage_accepting = payload['accepting_new_jobs']
        if self.inline_readiness_retry:
            self._capacity_feedback(response)
        deferred = response.get('dispatch_deferred')
        if not deferred:
            self.eligibility_challenges = response.get('eligibility_challenges', [])
            if not self.inline_readiness_retry:
                self._readiness_delivered(response)
            elif (storage_accepting and not response.get('assignments') and self.eligibility_challenges
                  and (not short_offer or time.monotonic()-offered_at <= Resources.PSS_SAMPLE_MAX_AGE)):
                payload.update(self._poll_readiness(report, storage_accepting))
                response = self._post('/v1/poll', payload)
                self._capacity_feedback(response)
                self.eligibility_challenges = response.get('eligibility_challenges', self.eligibility_challenges)
        assignments = response.get('assignments', [])
        new_assignments = [a for a in assignments if
            self.work / safe_id(a['job_id']) / safe_id(a['attempt_id']) not in self.records]
        if len(new_assignments) > report['slots']:
            raise ValueError('Controller overfilled announced slots')
        for assignment in assignments:
            self._receive_assignment(assignment)
        if not self.inline_readiness_retry:
            self._capacity_feedback(response)
        if new_assignments and report.get('pbs_overlap_pilot'):
            event(self.profile, 'PBS_MEMORY_OVERLAP_ASSIGN', jobs=[
                {key: a[key] for key in PBSAttempt.IDENTITY} for a in new_assignments],
                offer=report['pbs_overlap_pilot'])
        if response.get('stop'):
            self.stop.set()
        elif deferred:
            # This reply closed the offer without creating a new owner.
            # Preserve the previous readiness hints for the next offer.
            event(self.profile, 'NATIVE_POLL_DEFERRED', reason=deferred, phase=response.get('deferred_phase'),
                  rpc_seconds=replied_at-checked_at, replayed=len(assignments))
            return
        elif storage_accepting and not self.inline_readiness_retry:
            prefetch_offer = report
            if ('readiness_headroom_limit' in report
                    and time.monotonic()-offered_at > Resources.PSS_SAMPLE_MAX_AGE):
                prefetch_offer = dict(report, readiness_headroom_limit=1)
            self._prefetch_delivered_readiness(response, prefetch_offer, failed=payload.get('readiness_errors', ()))
        elapsed = time.monotonic()-started
        if report['slots'] and getattr(self, '_native_q3_completion_times', None) is not None:
            dispatch = time.monotonic()-checked_at
            previous = getattr(self, '_native_q3_dispatch_seconds', dispatch)
            self._native_q3_dispatch_seconds = .75*previous + .25*dispatch
        if elapsed >= 2:
            event(self.profile, 'NATIVE_POLL_TIMING', seconds=elapsed,
                offer_seconds=offered_at-started, metadata_seconds=checked_at-offered_at,
                rpc_seconds=replied_at-checked_at, acquisition_seconds=time.monotonic()-replied_at,
                assignments=len(new_assignments), terminal_attempts=len(self._terminal_resources))

    def tick(self, acquire=True):
        self._reap_supervisors()
        pool = getattr(self, '_native_collection', None)
        if pool is not None:
            self._rebuild_terminal_metadata(pool)
            launches = self._native_launches
            for pending in (launches, self._native_receipts):
                for attempt, future in list(pending.items()):
                    if future.done():
                        del pending[attempt]
                        try:future.result()
                        except OSError as error:
                            if error.errno not in (errno.ENOSPC, errno.EDQUOT, errno.EIO, errno.ESTALE):
                                raise
                            # The authoritative attempt remains in the spool.
                            # Retry the ordinary receipt/launch reconciliation.
                            continue
            # A receipt needs no scientific slot. Retain the already-sized
            # service pool even when admission closes, rotate after each
            # submission and do not spend a lane on a backed-off transfer.
            width = self._native_receipt_limit
            records = list(self.records.items())
            start = self._native_receipt_cursor % len(records) if records else 0
            for offset, (attempt, assignment) in enumerate(records[start:]+records[:start]):
                if (attempt in launches or attempt in self._native_receipts
                        or attempt in self._native_retired or attempt in self._terminal_resources):
                    continue
                try:
                    state = read(attempt/'WORKER_STATE.json')
                except OSError as error:
                    if error.errno not in (errno.EIO, errno.ESTALE):
                        raise
                    continue
                if state['state'] == 'SUPERSEDED':
                    self._launched_here.discard(attempt)
                    self._native_retired.add(attempt)
                    continue
                if state['state'] == 'TRANSFERRED':
                    self._native_retired.add(attempt)
                    self._remember_terminal(attempt, assignment)
                    continue
                if attempt in getattr(self, 'unowned_attempts', ()):
                    continue
                if state['state'] == 'ASSIGNED':
                    if len(launches) < max(1,self.slots):
                        launches[attempt] = self._native_launch.submit(self._service_attempt, attempt, assignment)
                    continue
                if len(self._native_receipts) >= width:
                    continue
                now = time.monotonic()
                if (now < getattr(self,'outside_current_run',{}).get(attempt,0) or
                        (state['state'] == 'UNKNOWN' and
                         now < getattr(self, '_pressure_report_after', {}).get(attempt, 0)) or
                        (state['state'] == 'COMPLETED_PENDING_TRANSFER' and
                         now < getattr(self,'_transfer_backoff',{}).get(attempt,(0,1))[0])):
                    continue
                if (state['state'] == 'UNKNOWN' and self.reported.get(attempt) == state
                        and not (attempt/'OUTCOME.json').exists()):
                    # Old spools may predate collection_retry_pending. A saved
                    # execute receipt can still turn into a verified completion.
                    interrupted = (attempt/PBSAttempt.INTERRUPTED).is_file()
                    if interrupted:
                        if (state['detail'].get('pbs_attempt_exit') or {}).get('operator_stop'):
                            continue
                    elif (now < getattr(self, '_unknown_recheck_after', {}).get(attempt, 0)
                          or state['detail'].get('technical_q3_exit')
                          or (state['detail'].get('resource_released') and not (attempt/'PROCESS_RETURN.json').is_file())):
                        continue
                    elif not (attempt/'PROCESS_RETURN.json').is_file():
                        if not hasattr(self, '_unknown_recheck_after'):
                            self._unknown_recheck_after = {}
                        self._unknown_recheck_after[attempt] = now + 5
                if (state['state'] == 'RUNNING' and self.reported.get(attempt) == state
                        and not (attempt/'PROCESS_RETURN.json').exists()):
                    process = self.processes.get(attempt)
                    if process is not None and process.poll() is None:
                        continue
                self._native_receipts[attempt] = pool.submit(self._service_attempt, attempt, assignment)
                self._native_receipt_cursor = (start+offset+1) % len(records)
            return self._poll_assignments(acquire)
        for attempt, assignment in list(self.records.items()):
            if attempt not in self._terminal_resources:
                self._service_attempt(attempt, assignment)
        return self._poll_assignments(acquire)

    def pending(self, *, handoff=False):
        owners = []
        expired = getattr(self, '_expired_transfers', ())
        if handoff:
            from .rpe_pbs_pending_q3 import completed_local
        preparations = isinstance(handoff, dict) and handoff.get('preparations') is True
        for attempt in self.records:
            if attempt in self._terminal_resources:
                continue
            state = read(attempt/'WORKER_STATE.json')
            if not handoff and state['state'] == 'COMPLETED_PENDING_TRANSFER' and attempt in expired:
                continue  # Stop polling only. Preserve the receipt and its owner.
            if state['state'] not in ('TRANSFERRED','SUPERSEDED','UNKNOWN'):
                if (handoff and getattr(self, '_handoff_preparations_only', False)
                        and not Preparation.is_preparation(self.records[attempt])):
                    return True
                if (handoff and state['state'] == 'COMPLETED_PENDING_TRANSFER'
                        and (completed_local(attempt, self.records[attempt], preparations=preparations)
                             or preparations and Preparation.is_preparation(self.records[attempt])
                             and supervisor_session_ended(attempt))):
                    continue
                return True
            if state['state']=='UNKNOWN':
                assignment=self.records[attempt]
                try:
                    owner = unknown_owner(attempt, assignment, state['detail'])
                except OSError:
                    return True  # retry this observation before assuming a foreign clock
                if PBSAttempt.foreign_clock(owner):
                    if not saved_pbs_exit_proof(attempt, assignment, state['detail']):
                        observe_foreign_exit(self, attempt, assignment, owner)
                    continue
                if Preparation.is_preparation(assignment):
                    if PBSAttempt.unreleased_unknown(attempt,state):return True
                elif (state['detail'].get('collection_retry_pending')
                      or PBSAttempt.unreleased_unknown(attempt,state)
                      or any(pid is None or process_alive(pid, attempt) is not False
                             for pid in launch_pids(attempt, include_adapter=True))):
                    return True
                elif saved_pbs_exit_proof(attempt, assignment, state['detail']):
                    continue
                elif owner:
                    owners.append(owner)
        # As in q3_resource_state(), but decided in one bounded scan. The
        # per-tag capacity observation expires before a long list completes.
        return bool(owners) and PBSAttempt.detached_children_remain(owners)

    def _open_native_lanes(self):
        # Keep at least one other receipt/launch moving during a bulk transfer.
        bound = (self.profile.get('slot_policy') or {}).get('max_slots', self.profile.get('slots', self.slots))
        bound = max(self.slots, bound)
        self._native_receipt_limit = max(2,bound+1)
        self._native_receipt_cursor = 0
        self._native_collection = ThreadPoolExecutor(max_workers=self._native_receipt_limit,
                                                     thread_name_prefix='rpe-local-receipt')
        self._native_launch = ThreadPoolExecutor(max_workers=bound, thread_name_prefix='rpe-local-launch')
        self._native_readiness = ThreadPoolExecutor(max_workers=bound, thread_name_prefix='rpe-local-readiness')
        self._native_readiness_stop = threading.Event()
        self._native_readiness_workers = bound
        self._native_receipts, self._native_launches, self._native_retired = {}, {}, set()
        self._native_proofs, self._native_probes = {}, {}
        if self.profile.get('prefetch_before_poll') is True:
            self._native_split_prefetch = (self.profile.get('split_readiness_prefetch') is True
                                           and self.profile.get('parallel_hchain_readiness') is True)
            self._native_prefetch = ThreadPoolExecutor(max_workers=2 if self._native_split_prefetch else 1,
                                                       thread_name_prefix='rpe-local-prefetch')
            self._native_prefetch_request = None
            self._native_preparation_prefetch_request = None
            self._native_prefetch_active = True
            self._native_preparation_prefetch_active = self._native_split_prefetch
            self._native_prefetch_checks = 0
            self._native_publication_lane = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rpe-local-readiness-send')
            self._native_publication_lock = threading.Lock()
            self._native_publications = {}
            self._native_publishing = False
        if AuditPilot.unified_binding(self.profile) is not None:
            # Keep node measurements and permits moving while one durable claim is in flight.
            self._native_assignment_poll = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rpe-local-assignment')
            self._native_poll_wakeup = threading.Event()
            if self.profile.get('prefetch_before_poll') is True:
                self._native_q3_completion_times = deque(maxlen=bound*int(NATIVE_READINESS_SECONDS))
            if (self.profile.get('slot_policy') or {}).get('pss_memory_accounting') is True:
                self._native_pss_sampling = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rpe-local-pss')
                self._native_pss_samples = {}
        if self.profile.get('parallel_hchain_readiness') is True:
            from .rpe_readiness_io import ReadinessObservationCache

            try:
                self._native_readiness_cache_directory = tempfile.TemporaryDirectory(prefix='rpe-worker-readiness-')
            except OSError:
                pass  # The existing uncached readiness checks still apply.
            else:
                self._native_readiness_cache = ReadinessObservationCache(self._native_readiness_cache_directory.name)
        policy = self.profile.get('storage_limit')
        if policy and not (policy.get('parent_compute_sample') or policy.get('admission_without_storage')):
            self._background_storage = Storage.BackgroundStorage(policy, spools=(str(self.work),),
                cache_directories=Storage.prefix_caches(self.profile))
        self.inline_readiness_retry = False

    def _readiness_delivered(self, response):
        """Allocation workers may schedule their own readiness after delivery."""

    def _cancel_native_prefetch(self):
        for name in ('_native_prefetch_request', '_native_preparation_prefetch_request'):
            if request := getattr(self, name, None):
                request.cancel()
                setattr(self, name, None)

    def _prefetch_before_poll(self, report, payload, *, poll_wait=0.):
        lane = getattr(self, '_native_prefetch', None)
        if lane is None or self.stop.is_set():
            return
        split = getattr(self, '_native_split_prefetch', False)
        requests = [('q3' if split else None, '_native_prefetch_request', '_native_prefetch_active')]
        if split:
            requests.append(('preparation', '_native_preparation_prefetch_request',
                             '_native_preparation_prefetch_active'))
            if not getattr(self, '_last_readiness_preparation', True):
                requests.reverse()
        pending = self._native_probes
        limit = report.get('readiness_headroom_limit', max(1, report['slots']))
        now = time.monotonic()
        replies = []
        for scope, name, active in requests:
            request = getattr(self, name, None)
            if request is None or not request.done():
                continue
            try:
                response = request.result()
            except (OSError, ValueError, urllib.error.URLError):
                setattr(self, name, None)
                if scope is None:
                    # A combined worker can fall back to ordinary discovery.
                    # Scoped requests retry independently of the claim RPC.
                    setattr(self, active, False)
                    self._native_preparation_prefetch_active = False
                continue
            if response.get('stop'):
                self.stop.set()
                self._cancel_native_prefetch()
                return
            if response.get('prefetch_deferred'):
                setattr(self, name, None)
                continue
            setattr(self, active, True)
            if scope is None:
                self._native_preparation_prefetch_active = response.get('separate_preparation') is True
            elif now - response.setdefault('_prefetch_received_monotonic', now) >= NATIVE_READINESS_SECONDS:
                setattr(self, name, None)
                continue
            replies.append((name, response))
        for name, response in replies:
            if split and len(pending) >= limit and response.get('eligibility_challenges'):
                # Keep the completed reply for the next available slot.
                continue
            before = len(pending)
            unsubmitted = self._prefetch_delivered_readiness(response, report,
                failed=payload.get('readiness_errors', ()), retain_unsubmitted=split)
            self._native_prefetch_checks += len(pending) - before
            if unsubmitted:
                response['eligibility_challenges'] = unsubmitted
            else:
                setattr(self, name, None)
        payload['native_prefetch_active'] = self._native_prefetch_active
        if getattr(self, '_native_preparation_prefetch_active', False):
            payload['native_preparation_prefetch_active'] = True
        else:
            payload.pop('native_preparation_prefetch_active', None)
        if limit <= len(pending) or all(getattr(self, name, None) is not None for _, name, _ in requests):
            return
        inflight = {job: item['request_sha256'] for job, (item, _) in pending.items()}
        q3_limit = self._native_q3_prefetch_limit(report, limit, poll_wait)
        preparation = self.profile.get('parallel_hchain_readiness') is True
        refresh_due = self._audit_readiness_refresh(report) if preparation else {}
        common = dict(source_sha=self.source_sha,
            accepting_new_jobs=True, limit=limit-len(pending), readiness_inflight=inflight,
            host_fingerprints=payload['host_fingerprints'])
        for scope, name, _ in requests:
            if getattr(self, name, None) is not None:
                continue
            offer = dict(common)
            if scope is not None:
                offer['prefetch_scope'] = scope
            if preparation and scope != 'q3':
                offer.update(separate_preparation=True, audit_readiness_refresh=refresh_due)
            if q3_limit is not None and scope != 'preparation':
                offer['q3_limit'] = q3_limit
            setattr(self, name, lane.submit(self._post, '/v1/prefetch', offer))

    def _native_q3_prefetch_limit(self, report, limit, poll_wait):
        completions = getattr(self, '_native_q3_completion_times', None)
        check = getattr(self, '_native_q3_check_seconds', None)
        dispatch = getattr(self, '_native_q3_dispatch_seconds', None)
        if not completions or check is None or dispatch is None:
            return None
        now = time.monotonic()
        recent = sum(0 <= now-at <= NATIVE_READINESS_SECONDS for at in completions.copy())
        if not recent:
            return None
        dispatch = min(NATIVE_READINESS_SECONDS, max(dispatch, poll_wait))
        # Cover completions expected during a check, a claim and the next
        # worker tick. Keep a fresh proof for that turnover even at saturation.
        lead = min(NATIVE_READINESS_SECONDS, check + dispatch + self.poll_seconds)
        replacements = math.ceil(recent * lead / NATIVE_READINESS_SECONDS)
        target = min(limit, report['slots'] + replacements)
        stock = sum(not Preparation.is_preparation(item) and expires > now + dispatch
                    for item, _, expires in self._native_proofs.values())
        checking = sum(not Preparation.is_preparation(item) for item, _ in self._native_probes.values())
        # Cached proofs can outlive candidate retirement. Keep a lane open
        # to discover the next queued request even when that stock looks full.
        return max(1, target - stock - checking)

    def _prefetch_delivered_readiness(self, response, report, *, failed=(), retain_unsubmitted=False):
        """Start a delivered metadata wave without waiting for execution slots."""
        admission = response.get('host_admission') or {}
        if (getattr(self, '_native_readiness', None) is None
                or self.profile.get('parallel_hchain_readiness') is not True
                or admission.get('accepting') is False or admission.get('max_slots') == 0
                or self.stop.is_set()):
            return
        assigned = {item['job_id'] for item in response.get('assignments', ())}
        challenges = response.get('eligibility_challenges', self.eligibility_challenges)
        return self._submit_native_readiness([item for item in challenges if item['job_id'] not in assigned],
                                             report, failed=failed, retain_unsubmitted=retain_unsubmitted)

    def run(self, *, once=False, drain=False, controller_owner_pid=None):
        polled = False
        first_tick = True
        rollover_part = (PBSAttempt.controller_rollover_part()
                         if hasattr(PBSAttempt, 'controller_rollover_part') else None)
        local_run = (PBSAttempt.local_controller_rollover_run()
                     if hasattr(PBSAttempt, 'local_controller_rollover_run') else None)
        pbs_part = PBSAttempt.independent_worker_part(self.work) if os.environ.get('PBS_JOBID') else None
        next_stop_check = 0.
        retiring = False
        try:
            if type(self) is Worker and not once and not drain:
                self._open_native_lanes()
            # Attempt supervisors survive a controller exit and keep the spool.
            while controller_owner_pid is None or os.getppid() == controller_owner_pid:
                if ((rollover_part is not None and PBSAttempt.controller_rollover_requested(rollover_part))
                        or (local_run is not None and PBSAttempt.local_controller_rollover_requested(local_run))):
                    retiring = rollover_part is not None and pbs_part == rollover_part
                    break
                if pbs_part is not None and not drain and time.monotonic() >= next_stop_check:
                    next_stop_check = time.monotonic()+1
                    drain = ((pbs_part/'STOP_REQUESTED.json').is_file()
                             or (pbs_part.parent.parent/'STOP_REQUESTED.json').is_file())
                release = None
                if drain and pbs_part is not None and self.host_id == 'local':
                    from .rpe_pbs_pending_q3 import scope
                    release = scope(pbs_part)
                    if self.profile.get('local_result_manifest') is not True:
                        # Legacy Q3 still needs ordinary RPC delivery. Do not
                        # apply the shared RPC deadline to those transfers.
                        self._handoff_preparations_only = bool(release and release.get('preparations'))
                        if not self._handoff_preparations_only:
                            release = None
                    elif (release is not None and release.get('preparations')
                          and getattr(self, '_release_transfer_deadline', None) is None):
                        self._release_transfer_deadline = time.monotonic()+60
                if drain and (stop := getattr(self, '_native_readiness_stop', None)) is not None:
                    stop.set()
                acquire = not drain and not self.stop.is_set() and not (once and polled)
                started = time.monotonic()
                wakeup = getattr(self, '_native_poll_wakeup', None)
                if wakeup is not None:
                    wakeup.clear()
                self.tick(acquire=acquire)
                if first_tick and rollover_part is not None:
                    event(self.profile, 'PBS_WORKER_FIRST_TICK', seconds=time.monotonic()-started,
                          restored_terminal=len(self._terminal_resources))
                first_tick = False
                if acquire:
                    polled = True
                if release is None and (drain or once or self.stop.is_set()) and not self.pending():
                    break
                if release is not None and not self.pending(handoff=release):
                    # close() joins already-started RPCs, cancels queued
                    # futures and records the remaining receipts.
                    self._prepared_q3_handoff = release
                    break
                if self.stop.is_set():
                    time.sleep(self.poll_seconds)
                elif wakeup is not None and getattr(self, '_native_poll_request', None) is not None:
                    # A poll reply holds an offer's CPU reservation until it is
                    # reconciled. Resume as soon as it arrives, not a full
                    # interval later. The interval still bounds the wait.
                    wakeup.wait(self.poll_seconds)
                else:
                    self.stop.wait(self.poll_seconds)
        finally:
            # Stopping polling never signals the detached scientific process.
            try:
                # A live retirement has no drain decision. Do not rescan the
                # retiring spool while the final RPC threads are still active.
                if retiring:
                    event(self.profile, 'WORKER_STOP', controller_rollover=True)
                else:
                    event(self.profile, 'WORKER_STOP', pending=self.pending())
            finally:
                self.close()
        if retiring and (self.processes or getattr(self, '_launched_here', None)):
            from .rpe_keeper_handoff import retire
            retire(rollover_part, self._launched_here | self.processes.keys())

    def close(self):
        if (stop := getattr(self, '_native_readiness_stop', None)) is not None:
            stop.set()
        background = getattr(self, '_background_storage', None)
        if background is not None:
            background.close()
            self._background_storage = None
        for name in ('_native_prefetch', '_native_pss_sampling', '_native_publication_lane',
                     '_native_assignment_poll', '_native_launch', '_native_collection'):
            pool = getattr(self, name, None)
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
                setattr(self, name, None)
        if (pool := getattr(self, '_native_readiness', None)) is not None:
            PBSAttempt.wait_readiness_shutdown(None, pool, self._native_probes)
            self._native_readiness = None
        if cache := getattr(self, '_native_readiness_cache_directory', None):
            cache.cleanup()
            self._native_readiness_cache_directory = None
        try:
            self._reap_supervisors()
            if release := getattr(self, '_prepared_q3_handoff', None):
                from .rpe_pbs_pending_q3 import publish
                for attempt, assignment in self.records.items():
                    try:
                        if (attempt not in self._terminal_resources and
                                read(attempt/'WORKER_STATE.json')['state'] == 'COMPLETED_PENDING_TRANSFER'):
                            publish(attempt, assignment, release)
                            event(self.profile, 'Q3_PENDING_TRANSFER_HANDOFF',
                                  job_id=assignment['job_id'], attempt_id=assignment['attempt_id'])
                    except Exception as exc:
                        # Keep this attempt owned and unresolved; inventory
                        # will HOLD it, rather than discard other clean receipts.
                        try:
                            event(self.profile, 'Q3_PENDING_TRANSFER_HANDOFF_FAILED',
                                  job_id=assignment['job_id'], attempt_id=assignment['attempt_id'],
                                  reason=str(exc))
                        except OSError:
                            pass  # The unresolved owner is still durable.
        finally:
            self.lock.close()


def _mailbox_submit(worker, payload, *, offer=None):
    assignment = payload.get('assignment', payload)
    safe_id(assignment['job_id']); safe_id(assignment['attempt_id'])
    attempt = worker.work / assignment['job_id'] / assignment['attempt_id']
    duplicate = (attempt / 'ASSIGNMENT.json').exists()
    profile = read(attempt / 'WORKER_PROFILE.json') if duplicate else worker.profile
    validate_assignment(profile, assignment)
    offer = worker._resource_offer() if offer is None else worker._storage_offer(dict(offer))
    if not duplicate and not offer.get('storage', {}).get('accepting_new_jobs', True):
        raise ValueError(offer['storage']['reason'])
    occupied_states = Resources.OCCUPIED if (worker.profile.get('slot_policy') or {}).get('mode') == 'auto' else ('ASSIGNED','STARTING','RUNNING')
    active = sum(resource_state(path, worker._reconcile(path, saved)['state']) in occupied_states
                 for path, saved in worker.records.items())
    if not duplicate and active >= worker.slots:
        raise ValueError('No free worker slot')
    worker._acquire(assignment)
    state = read(attempt / 'WORKER_STATE.json')
    if state['state'] == 'ASSIGNED':
        worker._launch(attempt)
        threading.Thread(target=worker.processes[attempt].wait, daemon=True).start()
    return dict(ok=True, duplicate=duplicate)


def mailbox_submit_batch(profile, assignments):
    """Share the one spool owner and its loaded records across submissions."""
    replies = []
    worker=Worker(profile,'http://127.0.0.1:1',metadata_fast=True)
    try:
        offer = worker._resource_offer()
        for assignment in assignments:
            try:
                result = _mailbox_submit(worker, assignment, offer=offer)
            except Exception as error:
                result = dict(ok=False, error=type(error).__name__ + ': ' + str(error))
            replies.append(dict(job_id=assignment['job_id'], attempt_id=assignment['attempt_id'],
                                result=result))
        return replies
    finally:
        worker.close()


def mailbox(profile, action, payload=None):
    """One SSH request against the same durable spool used by the HTTP daemon.

    Submit detaches the one-shot supervisor. Metadata-only status advertises
    capacity and attempt state, and result retrieves a specific validated attempt.
    """
    payload = payload or {}
    if action == 'storage-sample':
        # This path owns only the existing storage sample lock, never the
        # worker spool/attempt-launch lock. The relay can keep collecting.
        return dict(ok=True, storage=Storage.report(profile.get('storage_limit'),
                    spools=(str(Path(profile['work_dir']).resolve()),),
                    cache_directories=Storage.prefix_caches(profile),proactive=True,refresh=True,
                    **({'nonblocking':True} if 'nonblocking' in __import__('inspect').signature(Storage.report).parameters else {})))
    if action in ('artifacts-missing', 'artifacts-get', 'artifacts-put'):
        cache = worker_cache(profile)
        if action == 'artifacts-missing':
            hashes = payload.get('hashes', [])
            if 'preparation_challenges' in payload and 'direct_hashes' in payload:
                challenges = payload['preparation_challenges']
                direct = set(payload['direct_hashes'])
                declared = {sha for row in challenges for sha in Preparation.metadata_bundle_hashes(row)}
                if set(hashes) != direct | declared:
                    raise ValueError('Different declared preparation artifact hashes')
                hashes = list(direct | {sha for row in challenges
                        for sha in Preparation.missing_metadata_bundle_hashes(row, profile)})
            return dict(missing=cache.missing(hashes))
        if action == 'artifacts-get':return dict(blobs=cache.get(payload.get('hashes', [])))
        return dict(ok=True, **cache.put(payload.get('blobs', {})))
    if action == 'readiness':
        challenges = payload.get('challenges', [])
        parallel = (min(len(challenges), Resources.controller_metadata_workers(snapshot=Resources.resource_snapshot(profile)))
                    if len(challenges)>1 else 1)
        return dict(host_id=profile['host_id'], **host_fingerprints(profile, challenges,
                    q3_parallel=parallel, preparation_parallel=parallel, deployment=payload.get('deployment')))
    if action == 'result':
        job = safe_id(payload['job_id']); attempt_id = safe_id(payload['attempt_id'])
        attempt = Path(profile['work_dir']).resolve()/job/attempt_id
        assignment = read(attempt/'ASSIGNMENT.json')
        host = profile['host_id']
        if (payload.get('host_id', host) != host or
                (assignment['job_id'], assignment['attempt_id'], assignment.get('host_id', host),
                 assignment['request_sha256']) != (job, attempt_id, host, payload['request_sha256'])):
            raise ValueError('Completion identity differs from the saved assignment')
        state = read(attempt/'WORKER_STATE.json')['state']
        if state != 'COMPLETED_PENDING_TRANSFER':
            if (state != 'UNKNOWN' or not (attempt/'PROCESS_RETURN.json').is_file()
                    or not (attempt/'OUTCOME.json').is_file()):
                raise ValueError('Attempt has no pending completion')
            with (attempt/'WORKER_PROCESS.lock').open('rb') as lock:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                saved = read(attempt/'WORKER_PROFILE.json')
                validate_completed(saved, assignment, attempt)
        result = dict(files=result_bundle(attempt))
        if Preparation.is_preparation(assignment):
            result['artifact_manifest'] = read(attempt/'OUTCOME.json').get('artifacts', {})
        return result
    target=(payload['job_id'],payload['attempt_id']) if action=='ack' else None
    worker=Worker(profile,'http://127.0.0.1:1',
        metadata_fast=(action in ('resources','submit') or (action=='status' and payload.get('metadata_only') is True)),
        mailbox_attempt=target)
    worker._mailbox_cached_storage = payload.get('cached_storage') is True and action in ('status','resources')
    try:
        if action == 'resources':
            worker._capacity_feedback(payload)
            report = worker._resource_offer()
            return dict(ok=True, host_id=worker.host_id, capacity=worker.slots, resource_report=report)
        if action == 'submit':
            return _mailbox_submit(worker, payload)
        if action == 'ack':
            attempt = worker.work / safe_id(payload['job_id']) / safe_id(payload['attempt_id'])
            if attempt not in worker.records:raise ValueError('Unknown completion attempt')
            state = worker._reconcile(attempt, worker.records[attempt])
            if state['state'] not in ('COMPLETED_PENDING_TRANSFER', 'TRANSFERRED'):
                raise ValueError('Attempt is not complete')
            duplicate = state['state'] == 'TRANSFERRED'
            if not duplicate:
                save_state(attempt, 'TRANSFERRED', via='SSH_MAILBOX')
                event(worker.profile, 'TRANSFER_ACK', job_id=payload['job_id'], attempt_id=payload['attempt_id'], via='SSH_MAILBOX')
            if getattr(worker,'_indexed_spool',False):worker._remember_terminal(attempt,worker.records[attempt])
            Storage.reclaim_transferred_attempt(worker.profile.get('storage_limit'), attempt)
            return dict(ok=True, duplicate=duplicate)
        if action == 'status':
            metadata_only = payload.get('metadata_only') is True
            attempts = []; cached = set(worker._terminal_prefixes)
            for attempt, assignment in worker.records.items():
                state = worker._reconcile(attempt, assignment)
                if state['state'] == 'ASSIGNED':
                    worker._launch(attempt)
                    threading.Thread(target=worker.processes[attempt].wait, daemon=True).start()
                    state = read(attempt / 'WORKER_STATE.json')
                if state['state'] in ('COMPLETED_PENDING_TRANSFER', 'TRANSFERRED') and assignment.get('prefix_key'):
                    cached.add(assignment['prefix_key'])
                if metadata_only and state['state'] == 'TRANSFERRED':
                    continue
                row = dict(job_id=assignment['job_id'], attempt_id=assignment['attempt_id'],
                    state=state['state'], detail=state['detail'], request_sha256=assignment['request_sha256'])
                if not metadata_only and state['state'] == 'COMPLETED_PENDING_TRANSFER':
                    row['files'] = result_bundle(attempt)
                    if Preparation.is_preparation(assignment):
                        row['artifact_manifest'] = read(attempt/'OUTCOME.json').get('artifacts', {})
                attempts.append(row)
            report = worker._resource_offer()
            return dict(host_id=worker.host_id, slots=report['slots'], capacity=worker.slots, resource_report=report, source_sha=worker.source_sha,
                        accepting_new_jobs=report.get('storage', {}).get('accepting_new_jobs', True),
                        # A one-shot mailbox has no refresh cycle. The relay
                        # asks artifacts-missing for the exact selected inputs.
                        cached_prefixes=sorted(cached),
                        cached_metadata_bundle_sha256=Preparation.cached_metadata_bundle_hashes(profile),
                        attempts=attempts, metadata_only=metadata_only,
                        storage_async_supported=bool(profile.get('storage_limit')))
        raise ValueError('Unknown mailbox action')
    finally:
        worker.close()
