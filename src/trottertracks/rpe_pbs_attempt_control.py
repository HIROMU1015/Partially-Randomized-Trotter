"""Attempt-local stop and occupancy evidence, independent of the PBS pilot."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

from .rpe_process_tags import any_remains as process_tags_remain, remains as process_tag_remains
from .rpe_q3_timing import stamp


OWNER = 'PBS_ATTEMPT_OWNER.json'
REQUEST = 'PBS_ATTEMPT_STOP_REQUEST.json'
INTERRUPTED = 'PBS_ATTEMPT_INTERRUPTED.json'
STOP_TIMING = 'PBS_ATTEMPT_STOP_TIMING.json'
MEMORY_RELEASE = 'PBS_ATTEMPT_MEMORY_RELEASE'
IDENTITY = ('job_id', 'attempt_id', 'request_sha256')
CONTROLLER_ROLLOVER_PROTOCOL = 1
CONTROLLER_ROLLOVER_ENV = 'RPE_PBS_CONTROLLER_ROLLOVER_PART'
LOCAL_CONTROLLER_ROLLOVER_ENV = 'RPE_LOCAL_CONTROLLER_ROLLOVER_RUN'
LOCAL_CONTROLLER_HANDOFF = 'LOCAL_CONTROLLER_HANDOFF'
CONTROLLER_QUEUE_BUSY_EXIT = 75
STOP_GRACE_SECONDS = 10
ATTEMPT_ENV = 'RPE_PBS_ATTEMPT_OWNER'
SHUTDOWN_POLL_SECONDS = .2


class ShutdownProgress:
    """Report an outstanding stop using in-memory progress and owned children."""
    def __init__(self):
        self.next_report = time.monotonic()+5
        self.stages = {}

    def mark(self, role, stage):
        self.stages[role] = dict(stage=stage, last_progress_epoch=time.time())

    def report(self, waiting):
        now = time.monotonic()
        if now < self.next_report:
            return
        self.next_report = now+30
        try:
            row = dict(stamp(), event='PBS_SHUTDOWN_WAIT', pbs_job_id=os.environ.get('PBS_JOBID'),
                       pid=os.getpid(), stages=self.stages.copy(), waiting=waiting())
            print(json.dumps(row, sort_keys=True), file=sys.stderr, flush=True)
        except OSError:
            pass  # Diagnostic output never decides whether an owner has exited.


def owned_shutdown_children(pid):
    """Collect only this launcher's descendants, without reading the shared spool."""
    waiting = []
    parents = [pid]
    seen = set()
    for parent in parents:
        for task in Path(f'/proc/{parent}/task').glob('[0-9]*'):
            try:
                children = (task/'children').read_text().split()
            except OSError:
                continue
            for child in map(int, children):
                if child in seen:
                    continue
                seen.add(child)
                parents.append(child)
                path = Path(f'/proc/{child}')
                try:
                    fields = (path/'stat').read_text().rsplit(')', 1)[1].split()
                    state, cpu_ticks = fields[0], int(fields[11])+int(fields[12])
                    args = [] if state == 'D' else (path/'cmdline').read_bytes().split(b'\0')
                    command = (path/'comm').read_text().strip()
                except (OSError, IndexError, ValueError):
                    continue
                role = next((role for marker, role in (
                    (b'--readiness-probe', 'readiness-probe'),
                    (b'--supervise-attempt', 'attempt-supervisor'),
                    (b'--worker-only', 'allocation-worker'),
                ) if marker in args), command)
                if role == command:
                    role = next((role for name, role in (
                        (b'run_rpe_pbs_controller.py', 'controller'),
                        (b'run_rpe_q3_worker.py', 'queue-worker'),
                        (b'run_rpe_preparation_job.py', 'preparation'),
                        (b'run_rpe_optimizer_q3_job.py', 'Q3'),
                    ) if any(arg.endswith(b'/'+name) for arg in args)), command)
                waiting.append(dict(pid=child, parent_pid=parent, role=role, state=state, cpu_ticks=cpu_ticks))
    return waiting


def serve_readiness_probe(fingerprints):
    """One owned, metadata-only check, with the existing scratch observation cache."""
    request = json.load(sys.stdin)
    options = {}
    if request.get('batch'):
        from .rpe_plan_readiness import RuntimeProbeBatch
        options['runtime_cache'] = RuntimeProbeBatch()
    if request.get('cache'):
        from .rpe_readiness_io import ReadinessObservationCache
        options['readiness_cache'] = ReadinessObservationCache(request['cache'])
    result = fingerprints(request['profile'], request['challenges'], **options)
    print(json.dumps(result, allow_nan=False))


def _readiness_storage():
    if '.pyz/' in __file__:
        from . import _pbs_storage_report as storage
    else:
        from . import rpe_worker_storage as storage
    return storage


def run_readiness_probe(profile, challenges, stop, *, cache=None, batch=False, launcher=None):
    if launcher is None:
        entry = Path(__file__).resolve().parents[2]/'scripts/run_rpe_q3_worker.py'
        command = [sys.executable, '-B', str(entry), '--readiness-probe']
    else:
        command = [sys.executable, '-B', str(launcher), '--readiness-probe',
                   os.environ['RPE_PBS_TRANSPORT_ROOT']]
    request = dict(profile=profile, challenges=challenges, batch=batch,
                   cache=str(cache.directory) if cache is not None else None)
    return json.loads(_readiness_storage()._maintenance_output(command, stop_event=stop,
        input=json.dumps(request, allow_nan=False).encode(), stderr=subprocess.PIPE))


def wait_optional_shutdown(role, thread, pool, running, *, pending_groups):
    """Drain optional checks in bounded intervals with real ownership retained."""
    progress = ShutdownProgress()
    progress.mark(role, 'stop_requested')
    for entry in running.copy().values():
        entry[-1].cancel()
    previous = None
    while True:
        live = [job for job, data in running.copy().items() if not data[-1].done()]
        refill = thread is not None and thread.is_alive()
        if not live and not refill:
            break
        current = (frozenset(live), refill)
        if previous is not None and previous != current:
            progress.mark(role, 'operation_finished')
        previous = current
        progress.report(lambda: [dict(role=role, pid=os.getpid(), operations=live,
                                      tid=thread.native_id if refill else None),
                                 *owned_shutdown_children(os.getpid())])
        if refill:
            thread.join(timeout=SHUTDOWN_POLL_SECONDS)
        else:
            time.sleep(SHUTDOWN_POLL_SECONDS)
    if pool is not None:
        # A Future can be done before its publication callback returns.
        closer = threading.Thread(target=pool.shutdown, kwargs=dict(wait=True, cancel_futures=True))
        closer.start()
        while closer.is_alive():
            closer.join(timeout=SHUTDOWN_POLL_SECONDS)
            progress.report(lambda: [dict(role=role, stage='closing_pool', pid=os.getpid(), tid=closer.native_id)])
    while pending_groups():
        progress.report(lambda: [dict(role=role, process_group=group) for group in sorted(pending_groups())])
        time.sleep(SHUTDOWN_POLL_SECONDS)


def wait_readiness_shutdown(thread, pool, running):
    wait_optional_shutdown('readiness', thread, pool, running,
                           pending_groups=_readiness_storage().pending_storage_child_groups)


class AttemptStopped(Exception):
    """An operator stopped this attempt; it is never an automatic retry."""


def read(path):
    try:
        return json.loads(path.read_bytes())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def controller_rollover_part():
    """Only a controller launched by the owning independent PBS gateway."""
    directory = os.environ.get(CONTROLLER_ROLLOVER_ENV)
    return Path(directory) if directory else None


def independent_worker_part(spool):
    """Resolve the native spool's independent part even for fixed controllers."""
    part = controller_rollover_part()
    if part is not None and spool == part/'worker':
        return part
    candidate = spool.parent
    if (spool.name == 'worker' and candidate.parent.name == 'parts'
            and candidate.parent.parent.name == 'independent-search'):
        return candidate
    return None


def local_controller_rollover_run():
    directory = os.environ.get(LOCAL_CONTROLLER_ROLLOVER_ENV)
    return Path(directory) if directory else None


def local_controller_rollover_requested(run):
    return (run is not None and local_controller_rollover_run() == run
            and _controller_handoff(run, LOCAL_CONTROLLER_HANDOFF))


def controller_rollover_requested(part):
    return _controller_handoff(part, 'PBS_BLOCK_HANDOFF')


def _controller_handoff(part, reason):
    if part is None:
        return False
    marker = read(part/'STOP_REQUESTED.json')
    release = marker.get('controller_rollover') if isinstance(marker, dict) else None
    return (isinstance(release, dict) and marker.get('reason') == reason
            and release.get('protocol') == CONTROLLER_ROLLOVER_PROTOCOL)


def controller_rollover_for_run(run):
    part = controller_rollover_part()
    return part == Path(run) and controller_rollover_requested(part)


def release_handoff_requested(part):
    """The gateway stops this package for a same-RUN release update.

    The successor session resumes the package from the same queue ledger,
    as after a live controller switch, but the running attempts finish
    first. Only report deferral follows from it: attempt ownership and
    launches keep the ordinary STOP behaviour.
    """
    if part is None:
        return False
    marker = read(part/'STOP_REQUESTED.json')
    return (isinstance(marker, dict) and marker.get('reason') == 'PBS_BLOCK_HANDOFF'
            and isinstance(marker.get('release_update'), dict))


def report_handoff_requested(part):
    """A handoff whose successor replays this package's ledger (live switch or release)."""
    return controller_rollover_requested(part) or release_handoff_requested(part)


def report_handoff_for_run(run):
    part = controller_rollover_part()
    return part == Path(run) and report_handoff_requested(part)


def defer_rollover_reports(results, *, progress_saved=False, ledger_replayed=False):
    """Keep normal reporting for terminal decisions and unresolved evidence.

    ``ledger_replayed`` is for the independent H-chain package driver. Its
    successor restores adopted Q3 answers, charges and owners from the
    original queue ledger and job receipts, not from ROUND_RESULT. There an
    open scaled scope is not a decision: its new calls are durable, and
    INCONCLUSIVE outcomes and closure-validation candidates are derived again
    from the same answers. Rewriting the multi-GB full report only delayed the
    successor (2026-12-10: 18-30 min per node). Execution holds, prior Q3
    holds, technical recovery and TECHNICAL_HOLD/UNKNOWN allocations still
    keep the normal report.
    """
    for result in results.values():
        reason = result.get('stop_reason')
        holds = result.get('execution_holds', ())
        if reason in ('USER_REQUESTED_STOP', 'WAITING_FOR_INPUTS', 'JOB_IN_PROGRESS'):
            if any(row.get('status') == 'UNKNOWN' for row in holds):
                return False
            continue
        if holds or result.get('prior_q3_holds'):
            return False
        if ledger_replayed and reason == 'WORK_SLICE_YIELDED':
            continue
        if ledger_replayed and reason == 'UNRESOLVED_SCALED_SCOPE':
            groups = result.get('by_configuration')
            if (result.get('scaled_shots', {}).get('technical_recovery') or not isinstance(groups, list)
                    or any(allocation.get('status') in ('TECHNICAL_HOLD', 'UNKNOWN')
                           for group in groups for allocation in group.get('allocations', ()))):
                return False
            continue
        if (reason == 'WORK_SLICE_YIELDED' and progress_saved
                and type(result.get('new_calls')) is int and result['new_calls'] > 0):
            continue
        if result.get('new_calls') != 0:
            return False
        if reason == 'WORK_SLICE_YIELDED':
            continue
        scaled = result.get('scaled_shots', {})
        if (reason != 'UNRESOLVED_SCALED_SCOPE' or scaled.get('scope_wait_is_replayable') is not True
                or scaled.get('technical_recovery')):
            return False
    return True


def unreleased_unknown(attempt, state):
    return (state['state'] == 'UNKNOWN' and (attempt/OWNER).is_file()
            and state['detail'].get('resource_released') is not True)


def register(profile, attempt, assignment, write_once):
    """Called by the detached supervisor while it owns WORKER_PROCESS.lock."""
    allocation_dir = (profile.get('pbs') or {}).get('allocation_dir') or os.environ.get('RPE_PBS_Q3_ALLOCATION_DIR')
    if not allocation_dir or not os.environ.get('PBS_JOBID'):
        return
    directory = Path(allocation_dir).resolve()
    allocation = read(directory/'ALLOCATION.json') or {}
    pid = os.getpid()
    if os.getsid(0) != pid or allocation.get('job_id') != os.environ['PBS_JOBID']:
        return
    scope = {name: assignment[name] for name in IDENTITY}
    try:
        fields = Path('/proc/self/stat').read_bytes().rsplit(b')', 1)[1].split()
        scope['supervisor_start_ticks'] = int(fields[19])
    except (OSError, IndexError, ValueError):
        pass  # Without a start bound, D-state ownership remains ambiguous.
    write_once(attempt/OWNER, dict(scope, allocation_dir=str(directory), token=directory.name,
        pbs_job_id=allocation['job_id'], clock_id=stamp()['clock_id'], supervisor_pid=pid))


def local_supervisor(attempt):
    owner = read(attempt/OWNER)
    if owner and owner['supervisor_pid'] == os.getpid() == os.getsid(0):
        return owner
    return None


def stop_requested(attempt, owner):
    request = read(attempt/REQUEST)
    return request == owner


def before_launch(attempt, owner, write_once):
    if owner and stop_requested(attempt, owner):
        write_once(attempt/INTERRUPTED, dict(owner, action='BEFORE_ADAPTER_LAUNCH', stopped_epoch=time.time()))
        raise AttemptStopped


def before_phased_q3_launch(attempt, owner, write_once):
    """Let an owned Q3 waiting for execution leave on a normal RUN drain."""
    before_launch(attempt, owner, write_once)
    if not owner or not owner.get('allocation_dir'):
        return
    allocation = Path(owner['allocation_dir'])
    # The detached supervisor must only read the independent RUN it belongs to.
    part = independent_worker_part(attempt.parent.parent)
    control = read(allocation/'CONTROL.json')
    stopped = isinstance(control, dict) and control.get('stop') is True
    if part is not None and not stopped:
        stopped = (part.parent.parent/'STOP_REQUESTED.json').is_file()
        if not stopped:
            marker = part/'STOP_REQUESTED.json'
            value = read(marker)
            scope = value.get('controller_rollover') if isinstance(value, dict) else None
            keep_owner = (isinstance(scope, dict) and value.get('reason') == 'PBS_BLOCK_HANDOFF'
                          and scope.get('protocol') == CONTROLLER_ROLLOVER_PROTOCOL
                          and scope.get('allocation') == str(allocation))
            stopped = value is not None and not keep_owner
    if stopped:
        write_once(attempt/INTERRUPTED, dict(owner, action='BEFORE_ADAPTER_LAUNCH',
                   reason='RUN_STOP_REQUESTED', stopped_epoch=time.time()))
        raise AttemptStopped


def adapter_environment(owner, profile=None):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    if owner:
        env[ATTEMPT_ENV] = attempt_tag(owner)
    profile=profile or {}
    # Legacy native profiles retain their existing environment. New native
    # profiles may explicitly bind inner-library threads and their footprint.
    threads=profile.get('library_threads')
    if threads is not None:
        if (type(threads) is not int or threads<1 or
                (threads>1 and (type(profile.get('task_cpu_count')) is not int or
                 profile['task_cpu_count']<threads*max(1,profile.get('dp_workers') or 1)))):
            raise ValueError('Native library threads exceed the declared task CPU footprint')
        if (profile.get('pbs') or {}).get('library_threads',threads)!=threads:
            raise ValueError('Native library threads conflict with the PBS execution profile')
        from .rpe_pbs_worker import THREAD_VARIABLES
        env.update({key:str(threads) for key in THREAD_VARIABLES})
    return env


def rollover_owner_live(records,guard,alive):
    """A delayed backfill must still have a positively live original adapter."""
    if guard is None:return True
    owners={tuple(owner) for owner in guard.get('owners',())}
    for path,assignment in tuple(records.items()):
        if (assignment.get('job_id'),assignment.get('attempt_id')) not in owners:continue
        if (path/'PROCESS_RETURN.json').exists():continue
        state=read(path/'WORKER_STATE.json') or {}
        launch=read(path/'WORKER_LAUNCH.json') or {}
        if state.get('state')=='RUNNING' and alive(launch.get('pid'),path):return True
    return False


def attempt_tag(owner):
    return owner['token']+':'+owner['attempt_id']


def observe_memory_release(attempt, owner, snapshot, append):
    """Observe an owned stop once, without changing its outcome or timing fence."""
    before = None
    timing = None

    def observe(phase, group):
        nonlocal before, timing
        try:
            if phase == 'before':
                before = snapshot()
                return
            if before is None:
                return
            # PROCESS_RETURN alone is insufficient when an adapter has
            # descendants outside its original process group.
            drained = not group_has_live_members(group) and not detached_child_remains(owner)
            after = snapshot()
            timing = (before, after, drained)
        except Exception:
            pass  # an unavailable observation never changes the stop

    def save():
        if timing is None:
            return
        try:
            first, last, drained = timing
            request = read(attempt/STOP_TIMING) or {}
            append(attempt/'TRANSPORT_TIMING.jsonl', MEMORY_RELEASE, **{
                **{key:owner[key] for key in IDENTITY},
                **memory_release_observation(owner, first, last, request, drained=drained),
            })
        except Exception:
            pass  # advisory telemetry must never poison a stop or receipt

    return observe, save


def memory_release_observation(owner, before, after, request, *, drained):
    """Time only comparable same-allocation samples; report measurement misses."""
    first, last = (reading['clock'] for reading in (before, after))
    group_before, group_after = (
        reading['remaining_group_memory_bytes'] for reading in (before, after))
    free_before, free_after = (reading['machine_mem_available_bytes'] for reading in (before, after))
    limits = [[bound for bound in reading['memory_bounds'] if bound['kind'].startswith('CGROUP_')]
              for reading in (before, after)]
    declared = [[bound['value'] for bound in reading['memory_bounds']
                 if bound['kind'] == 'DECLARED_RESEARCH_MEMORY_BOUND'] for reading in (before, after)]
    same_clock = first['clock_id'] == last['clock_id'] == owner['clock_id']
    detected = first['monotonic']
    finished = last['monotonic']
    timing = dict(
        status='UNCONFIRMED', owner_clock_id=owner['clock_id'], pbs_job_id=owner['pbs_job_id'],
        detected_to_observed_seconds=finished-detected if same_clock and finished >= detected else None,
        group_free_before_bytes=group_before, group_free_after_bytes=group_after,
        host_free_before_bytes=free_before, host_free_after_bytes=free_after,
        allocation_memory_bytes=before.get('allowed_memory_bytes'),
    )
    if (not drained or timing['detected_to_observed_seconds'] is None
            or not all(reading.get('allocation_bounds_complete') is True for reading in (before, after))
            or limits[0] != limits[1]
            or before.get('allowed_memory_bytes') != after.get('allowed_memory_bytes')
            or any(type(value) is not int or value < 0 for value in (free_before, free_after))):
        return timing
    if limits[0]:
        if any(type(value) is not int or value < 0 for value in (group_before, group_after)):
            return timing
        timing['memory_scope'] = 'CGROUP_AND_HOST'
        gain = min(group_after, free_after) - min(group_before, free_before)
        recovered = group_after > group_before and gain > 0
    else:
        # Several PBS nodes expose no finite memory controller limit. In
        # that case keep the same declared reservation and corroborate the
        # drained owner with actual host headroom, as a separate measurement.
        if group_before is not None or group_after is not None or not declared[0] or declared[0] != declared[1]:
            return timing
        timing['memory_scope'] = 'PBS_DECLARED_LIMIT_AND_HOST'
        gain = free_after-free_before
        recovered = gain > 0
    timing['effective_headroom_gain_bytes'] = gain
    if recovered:
        timing['status'] = 'HEADROOM_RECOVERED'
    source = request.get('clock') or {}
    start = source.get('monotonic')
    if (request.get('owner') == owner and source.get('clock_id') == owner['clock_id']
            and request.get('reason') == 'RELEASE_UPDATE'
            and type(start) in (float, int) and 0 <= start <= detected):
        timing['request_to_detected_seconds'] = detected-start
        timing['request_to_observed_seconds'] = finished-start
        timing['requested_monotonic'] = start
        timing['observed_monotonic'] = finished
    return timing


def wait_adapter(process, attempt, owner, write_once, *, observe_stop=None):
    """Signal only the private group of this supervisor's unreaped child."""
    if not owner:
        return process.wait(), False
    while True:
        try:
            if stop_requested(attempt, owner):
                break
        except OSError:
            # An unreadable STOP is ambiguous. Remain the owner and reread it
            # while waiting for this already launched process.
            pass
        try:
            return process.wait(timeout=1), False
        except subprocess.TimeoutExpired:
            pass

    group = process.pid
    try:
        if os.getpgid(group) != group or os.getsid(group) != owner['supervisor_pid']:
            # An adapter that changed its isolation must finish normally.
            return process.wait(), False
    except ProcessLookupError:
        return process.wait(), False
    write_once(attempt/INTERRUPTED, dict(owner, action='SIGNAL_ADAPTER_GROUP', stopped_epoch=time.time()))
    if observe_stop is not None:
        observe_stop('before', group)

    def stopped():
        code = process.wait()
        if observe_stop is not None:
            observe_stop('after', group)
        return code, True

    try:
        os.killpg(group, signal.SIGTERM)
    except ProcessLookupError:
        return stopped()

    # Keep the child unreaped until escalation or group exit. This pins the
    # group ID even if the adapter exits ahead of one of its children.
    deadline = time.monotonic() + STOP_GRACE_SECONDS
    while time.monotonic() < deadline:
        if not group_has_live_members(group):
            return stopped()
        time.sleep(.25)
    try:
        os.killpg(group, signal.SIGKILL)
    except ProcessLookupError:
        pass
    return stopped()


def group_has_live_members(group):
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            fields = path.read_text().rsplit(')', 1)[1].split()
        except (FileNotFoundError, ProcessLookupError):
            continue
        if int(fields[2]) == group and fields[0] not in ('Z', 'X'):
            return True
    return False


def foreign_clock(owner):
    """Only an explicit different boot can rule out local descendants."""
    clock = owner.get('clock_id')
    return isinstance(clock, str) and bool(clock.strip()) and clock != stamp()['clock_id']


def _probe_bound(owners):
    clock = stamp()['clock_id']
    bounds = [owner.get('supervisor_start_ticks') for owner in owners if owner.get('clock_id') == clock]
    if len(bounds) == len(owners) and bounds and all(type(t) is int and t > 0 for t in bounds):
        return dict(since=min(bounds))
    return {}


def detached_child_remains(owner, *, wait=True):
    """A still-tagged descendant may have changed its process group or session."""
    return process_tag_remains(ATTEMPT_ENV+'='+attempt_tag(owner), wait=wait, **_probe_bound([owner]))


def detached_children_remain(owners):
    """One bounded scan for the tagged descendants of several ended attempts."""
    owners = [owner for owner in owners if not foreign_clock(owner)]
    if not owners:
        return False
    return process_tags_remain((ATTEMPT_ENV+'='+attempt_tag(owner) for owner in owners), **_probe_bound(owners))


def exit_evidence(attempt, assignment, profile, session_ended):
    owner = read(attempt/OWNER)
    if not owner:
        return None
    started = read(attempt/'SUPERVISOR_STARTED.json') or {}
    current = (profile.get('pbs') or {}).get('allocation_dir') or os.environ.get('RPE_PBS_Q3_ALLOCATION_DIR')
    if (not current or any(owner[key] != assignment.get(key) for key in IDENTITY)
            or owner['supervisor_pid'] != started.get('pid')):
        return None
    if (str(Path(current).resolve()) == owner['allocation_dir']
            and owner['pbs_job_id'] == os.environ.get('PBS_JOBID')
            and owner['clock_id'] == stamp()['clock_id']):
        if not session_ended(attempt) or detached_child_remains(owner):
            return None
        return dict(owner, session_ended=True, operator_stop=((attempt/INTERRUPTED).is_file() or stop_requested(attempt, owner)))
    # Managed keeper writes SESSION_END only after reaping its detached
    # descendants. Bind the receipt to the old allocation and job; neither a
    # missing receipt nor a different current job ID is sufficient evidence.
    prior = Path(owner['allocation_dir'])
    if prior.name != owner['token']:
        return None
    allocation = read(prior/'ALLOCATION.json') or {}
    terminal = read(prior/'ALLOCATION_END.json') or {}
    if (allocation.get('job_id') == owner['pbs_job_id']
            and terminal.get('token') == owner['token']
            and terminal.get('job_id') == owner['pbs_job_id']
            and terminal.get('job_state') in ('F','X')):
        return dict(owner, session_ended=True, operator_stop=((attempt/INTERRUPTED).is_file() or stop_requested(attempt, owner)),
                    scheduler_allocation_end=terminal)
    return keeper_session_exit_evidence(attempt, owner)


def keeper_session_exit_evidence(attempt, owner):
    """Observe the keeper's terminal receipt while holding the attempt lock."""
    prior = Path(owner['allocation_dir'])
    if prior.name != owner['token']:
        return None
    allocation = read(prior/'ALLOCATION.json') or {}
    session = read(prior/'SESSION_START.json') or {}
    ended = read(prior/'SESSION_END.json') or {}
    if (allocation.get('job_id') != owner['pbs_job_id']
            or session.get('job_id') != owner['pbs_job_id']
            or ended.get('reason') not in ('WORKER_EXIT', 'WORKER_ERROR')
            or type(ended.get('returncode')) is not int
            or type(session.get('epoch')) not in (int, float)
            or type(ended.get('epoch')) not in (int, float)
            or ended['epoch'] < session['epoch']):
        return None
    return dict(owner, session_ended=True, operator_stop=((attempt/INTERRUPTED).is_file() or stop_requested(attempt, owner)),
                keeper_session_end=ended)
