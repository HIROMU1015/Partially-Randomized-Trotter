"""Local attempt interruption for an explicitly authorized release drain.

Shared by the allocation's parent worker and the finite compute-side entry.
The scientific supervisor remains the only authority that signals its adapter.
"""
from contextlib import closing
import fcntl
import json
import math
import os
from pathlib import Path
import re
import sqlite3

from .rpe_pbs_ledger import ledger_path

from . import rpe_pbs_attempt_control as attempt_control
from .rpe_q3_worker import atomic, read
from .rpe_q3_recovery import potential_scientific_evidence, retry_blocked_by_detail
from .rpe_q3_store import JobStore, digest
from .rpe_q3_timing import stamp

RELEASE_RETRY = 'PBS_RELEASE_HANDOFF_RETRY.json'
RELEASE_LOG = 'RELEASE_INTERRUPTIONS.jsonl'
# A settled old controller has nothing left to report; its export is
# deferred to the successor session (D-08).
FAST_IDLE_GRACE_SECONDS = 5
# Keep attempts only within the rollout's default drain wait
# (scripts/rpe_pbs_rollout.py --drain-wait-seconds), so one rollout ends.
RELEASE_PROTECTION_LIMIT_SECONDS = 600


def optional(path):
    try:
        return read(path)
    except FileNotFoundError:
        return None


def release_preparation(row, stage):
    request = row.get('request') or {}
    prep = request.get('preparation') or {}
    return (row.get('method') == 'PREPARATION:'+stage and request.get('method') == 'HCHAIN'
            and request.get('route',{}).get('kind') == 'preparation'
            and prep.get('provider') == 'HCHAIN_SCOPED' and prep.get('stage') == stage)


def release_compile(row):
    return release_preparation(row, 'compile')


def release_signal(row):
    return release_preparation(row, 'signal')


def release_audit(row):
    return release_preparation(row, 'audit')


def preparation_outputs_absent(row, worker):
    paths = preparation_output_paths(row, worker)
    return bool(paths) and not any(path.exists() for path in paths)


def preparation_output_paths(row, worker):
    prep = row['request']['preparation']
    outputs = prep.get('outputs')
    if release_audit(row) and isinstance(outputs, list):
        outputs = [*outputs, *prep.get('optional_outputs', ())]
    if not (isinstance(outputs,list) and outputs and all(
        isinstance(name,str) and bool(name) and not Path(name).is_absolute()
        and '..' not in Path(name).parts and (worker/name).resolve() == worker/name for name in outputs)):
        return ()
    return tuple(worker/name for name in outputs)


def release_budget(round_spec, row):
    if release_compile(row) or release_signal(row) or release_audit(row):
        return round_spec['executor']['distributed']['preparation']['budgets'][row['request']['preparation']['stage']]
    return round_spec['max_new_q3_per_method'][row['method']]


def locations(part, row):
    if (not all(isinstance(row.get(key),str) and re.fullmatch(r'[A-Za-z0-9_-]+',row[key])
                for key in ('job_id','attempt_id'))
            or not (release_compile(row) or release_signal(row) or release_audit(row) or (isinstance(row.get('method'),str)
                and re.fullmatch(r'[A-Za-z0-9_-]+',row['method'])))):
        raise ValueError('Only exact Q3 or supported HCHAIN_SCOPED preparations may be interrupted')
    jid, attempt = row['job_id'], row['attempt_id']
    paths = (part/'worker'/jid/attempt, part/'jobs'/row['method']/jid,
             part/'distributed/transfers'/jid/attempt)
    if any(path.resolve() != path for path in paths):
        raise ValueError('Noncanonical attempt path')
    return paths


def owned_attempt(part, row, root, sessions):
    worker, job, transfer = locations(part,row)
    owner = read(worker/attempt_control.OWNER)
    assignment = read(worker/'ASSIGNMENT.json')
    if (any(owner.get(k) != row[k] or assignment.get(k) != row[k] for k in attempt_control.IDENTITY)
            or owner.get('token') not in sessions.values()
            or owner.get('allocation_dir') != str(root/'allocations'/owner['token'])
            or owner.get('supervisor_pid') != read(worker/'SUPERVISOR_STARTED.json').get('pid')
            or read(job/'REQUEST.json') != row['request'] or assignment.get('request') != row['request']
            or digest(row['request']) != row['request_sha256']
            or row['request'].get('route',{}).get('kind') == 'preparation'
            and not (release_compile(row) or release_signal(row) or release_audit(row))):
        raise ValueError('Attempt ownership differs from the fixed queue')
    start = read(root/'allocations'/owner['token']/'SESSION_START.json')
    if owner['pbs_job_id'] != start['job_id']:
        raise ValueError('Attempt is not owned by the old reservation')
    return worker, job, transfer, owner


def release_prelaunch_proof(worker, row, allocation):
    """Recognize a phased Q3 that left a release drain before adapter launch."""
    if (row['state'] != 'UNKNOWN' or row['method'].startswith('PREPARATION:')
            or row.get('completion_sha256') is not None):
        return None
    detail = row['detail']
    proof = detail.get('pbs_attempt_exit') or {}
    if (detail.get('reason') != 'OPERATOR_PBS_ATTEMPT_STOP'
            or detail.get('collection_retry_pending') or detail.get('resource_released') is not True
            or proof.get('session_ended') is not True or proof.get('operator_stop') is not True):
        return None
    owner = optional(worker/attempt_control.OWNER) or {}
    stop = optional(worker/attempt_control.INTERRUPTED) or {}
    state = optional(worker/'WORKER_STATE.json') or {}
    if (not owner or any(owner.get(key) != row[key] for key in attempt_control.IDENTITY)
            or owner.get('allocation_dir') != str(allocation) or owner.get('token') != allocation.name
            or any(proof.get(key) != value or stop.get(key) != value for key,value in owner.items())
            or stop.get('action') != 'BEFORE_ADAPTER_LAUNCH' or stop.get('reason') != 'RUN_STOP_REQUESTED'
            or state.get('state') != 'UNKNOWN' or state.get('detail', {}).get('pbs_attempt_exit') != proof
            or any((worker/name).exists() or (worker/name).is_symlink() for name in (
                RELEASE_RETRY, attempt_control.REQUEST, 'SCIENTIFIC_STARTING.json', 'WORKER_LAUNCH.json',
                'WORKER_EXECUTE.log', 'WORKER_EXECUTE_RETURN.json', 'PROCESS_RETURN.json', 'OUTCOME.json'))):
        return None
    return dict(proof, reason='PBS_RELEASE_DRAIN_BEFORE_Q3_LAUNCH', scientific_execution_started=False)


def release_marker(owner, update, preserve_signal_leaves=False):
    value = dict(owner=owner, release_update=update)
    if preserve_signal_leaves:
        value['preserve_signal_leaves'] = True
    return value


def publish_request(worker, owner, update, *, preserve_signal_leaves=False):
    """Only a newly published STOP may be identified as release-only."""
    request = worker/attempt_control.REQUEST
    mark = worker/RELEASE_RETRY
    value = release_marker(owner, update, preserve_signal_leaves)
    if request.exists():
        return optional(mark) == value and read(request) == owner
    requested = stamp()
    try:
        atomic(request,owner,publish_once=True)
    except FileExistsError:
        return False
    # A crash here leaves an ordinary STOP, never a guessed replay.
    try:
        atomic(mark,value,publish_once=True)
    except FileExistsError:
        if optional(mark)!=value:
            raise ValueError('Existing release interruption differs')
    if requested['clock_id'] == owner.get('clock_id') and os.environ.get('PBS_JOBID') == owner.get('pbs_job_id'):
        try:
            atomic(worker/attempt_control.STOP_TIMING,
                   dict(owner=owner, clock=requested, reason='RELEASE_UPDATE'), publish_once=True)
        except OSError:
            pass  # an advisory clock never changes the ordinary STOP/retry proof
    return True


def live_supervisor(worker, owner):
    pid = owner['supervisor_pid']
    try:
        path = Path('/proc')/str(pid)
        return (owner['pbs_job_id'] == os.environ.get('PBS_JOBID')
                and owner['clock_id'] == stamp()['clock_id']
                and path.stat().st_uid == os.getuid() and os.getsid(pid) == pid
                and not (path/'stat').read_bytes().rsplit(b')',1)[-1].strip().startswith(b'D ')
                and str(worker).encode() in (path/'cmdline').read_bytes())
    except (OSError,ProcessLookupError):
        return False


def peer_supervisor(worker, owner, peers):
    # The remote supervisor consumes only a STOP matching its own owner.
    # Require both its allocation heartbeat and a currently held attempt lock.
    if peers.get(owner['token']) != (owner.get('pbs_job_id'), owner.get('clock_id')):
        return False
    with (worker/'WORKER_PROCESS.lock').open('rb') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def signal_collector_active(root, owner):
    state = optional(root/'allocations'/owner['token']/'STATE.json') or {}
    return (state.get('state') == 'DRAINING' and state.get('independent_active') is True
            and state.get('job_id') == owner.get('pbs_job_id') and state.get('clock_id') == owner.get('clock_id'))


def signal_draining(root, owner, preserve_signal_leaves):
    if signal_collector_active(root, owner):
        return True
    if not preserve_signal_leaves:
        return False
    state = optional(root/'allocations'/owner['token']/'STATE.json') or {}
    return (state.get('state') == 'EXITED' and state.get('exit_reason') == 'CONTROLLER_STOP_DRAIN'
            and state.get('job_id') == owner.get('pbs_job_id') and state.get('clock_id') == owner.get('clock_id'))


def release_q3_grace(update):
    """An absent grace means ordinary drain, without automatic interruption."""
    value = update.get('q3_drain_grace_seconds') if isinstance(update,dict) else None
    return value if type(value) is int and value >= 0 else None


def _current_drain(root, part, token, update):
    if (root/'independent-search/STOP_REQUESTED.json').exists():
        return False
    stop = optional(part/'STOP_REQUESTED.json') or {}
    control = optional(root/'allocations'/token/'CONTROL.json') or {}
    return (stop.get('reason') == 'PBS_BLOCK_HANDOFF' and control.get('stop') is True
            and control.get('transport_release_update') == update
            and not (root/'allocations'/token/'SESSION_END.json').exists())


def _seconds(value):
    return value if type(value) in (int,float) and math.isfinite(value) else None


def release_protections(part, candidates, freed, clock):
    """D-01: attempts whose interruption would discard more than waiting costs.

    The keeper attaches the successor only after this session's processes
    end, so a kept attempt delays the node's switch. Keep (a) the node's
    isolated first attempt of an unmeasured class and (b) an attempt that
    had run at least half of its class's measured maximum wall time, but
    only while the drain has waited less than the attempt had already run
    before the drain, and only if their elapsed time exceeds the slot time
    the interrupted attempts leave idle until the last expected end. The
    wait never exceeds RELEASE_PROTECTION_LIMIT_SECONDS (the rollout's
    default drain wait), and a measured attempt is kept only if its class
    maximum lets it end within that window. All times are epochs of this
    node's clock; any other evidence keeps the previous behaviour
    (interrupt).
    """
    stop = optional(part/'STOP_REQUESTED.json') or {}
    slot = optional(part/'worker/SLOT_STATE.json') or {}
    requested = _seconds(stop.get('requested_epoch'))
    if (requested is None or stop.get('clock_id') != clock['clock_id']
            or (slot.get('decision_clock') or {}).get('clock_id') != clock['clock_id']):
        return {}
    now = clock['epoch']
    waited = now-requested
    peaks = slot.get('task_resource_peaks') or {}
    kept = {}
    for row, worker in candidates:
        start = _seconds((optional(worker/'SCIENTIFIC_STARTING.json') or {}).get('epoch'))
        kind = (optional(worker/'OWNED_RESOURCES.json') or {}).get('resource_class')
        if start is None or not isinstance(kind, str) or requested-start <= waited:
            continue
        before = requested-start
        window = min(before, RELEASE_PROTECTION_LIMIT_SECONDS)
        if waited >= window:
            continue
        peak = peaks.get(kind) or {}
        wall = _seconds(peak.get('max_wall_seconds'))
        if kind == slot.get('isolated_resource_class') and not peak.get('peak_rss_bytes'):
            reason, remaining = 'ISOLATED_UNMEASURED_CLASS', window-waited
        elif wall and wall > 0 and 2*before >= wall and wall-(now-start) <= window-waited:
            # Waiting for an attempt that cannot end in the window would
            # only add the wait to the discarded work.
            reason, remaining = 'MEASURED_WALL_HALF_ELAPSED', max(0, wall-(now-start))
        else:
            continue
        kept[(row['job_id'], row['attempt_id'])] = dict(
            job_id=row['job_id'], attempt_id=row['attempt_id'], method=row['method'],
            resource_class=kind, reason=reason, elapsed_seconds=round(now-start, 3),
            remaining_bound_seconds=round(remaining, 3), protect_until_epoch=requested+window)
    if kept and sum(v['elapsed_seconds'] for v in kept.values()) < (
            (len(candidates)-len(kept)+freed)*max(v['remaining_bound_seconds'] for v in kept.values())):
        return {}
    return kept


def _log_release(part, update, clock, requested, kept):
    """Append only changes: interruptions, or a different kept set."""
    path = part/RELEASE_LOG
    source = update.get('worker_source')
    previous = None
    try:
        with path.open() as stream:
            for line in stream:
                try:
                    value = json.loads(line)
                except ValueError:
                    continue
                if value.get('worker_source') == source:
                    previous = value
    except FileNotFoundError:
        pass
    ids = sorted([v['job_id'], v['attempt_id']] for v in kept)
    if not requested and ids == (previous or {}).get('kept_ids', []):
        return
    interrupted_seconds = sum(v['elapsed_seconds'] for v in requested if v['elapsed_seconds'] is not None)
    value = dict(event='PBS_RELEASE_INTERRUPTIONS', clock_id=clock['clock_id'], epoch=clock['epoch'],
                 worker_source=source, interrupted_count=len(requested),
                 interrupted_elapsed_seconds=round(interrupted_seconds, 3),
                 interrupted=requested, kept_count=len(kept), kept=kept, kept_ids=ids,
                 handed_over_count=0)
    with path.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(json.dumps(value, sort_keys=True)+'\n')


def request_part_interruptions(part, root, sessions, update, *, include_compile=False, include_q3=True,
                               include_signal=False, signal_peers=None, preview=False, preserve_signal_leaves=False,
                               price_attempts=()):
    """Request only positively owned, retry-budgeted Q3s in the local block.

    A finite entry and the allocation parent may overlap. Serialize only
    the request publication; previously interrupted but not yet requeued
    attempts still reserve their extra charge, including on repeated calls.
    """
    part,root=Path(part),Path(root)
    if (not re.fullmatch(r'[0-9a-f]{20}',part.name)
            or part!=root/'independent-search/parts'/part.name or part.resolve()!=part
            or not any(_current_drain(root,part,token,update) for token in sessions.values())):
        return []
    queue=ledger_path(part, write=False)
    if not queue.is_file():
        return []
    requested=[]
    with (part/'RELEASE_INTERRUPTION.lock').open('a+b') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return []
        round_spec=read(part/'ROUND.json')
        with closing(sqlite3.connect(queue.as_uri()+'?mode=ro',uri=True,timeout=1)) as db:
            db.row_factory=sqlite3.Row
            db.execute('PRAGMA query_only=ON')
            rows=[JobStore._decoded(row) for jid, attempt in price_attempts for row in db.execute(
                "SELECT * FROM jobs WHERE job_id=? AND attempt_id=? AND state IN ('RUNNING','UNKNOWN')",
                (jid, attempt))] if price_attempts else [JobStore._decoded(row) for row in db.execute(
                "SELECT * FROM jobs WHERE state IN ('RUNNING','UNKNOWN') AND "
                "(method NOT LIKE 'PREPARATION:%' OR method IN ('PREPARATION:compile','PREPARATION:signal'))")]
            if price_attempts:
                from .rpe_local_audit_pilot import request_allows_pressure_stop

                rows = [row for row in rows if (release_compile(row) or release_audit(row))
                        and request_allows_pressure_stop(row['request'], row['contract'])
                        and request_allows_pressure_stop(row['request'], (row['contract'] or {}).get('evaluation'))]
                marked_rows = [JobStore._decoded(active) for method in {row['method'] for row in rows}
                               for active in db.execute(
                                   "SELECT * FROM jobs WHERE method=? AND state IN ('RUNNING','UNKNOWN')",
                                   (method,))]
            else:
                rows = [row for row in rows if (include_compile and release_compile(row)
                        or include_signal and release_signal(row)
                        or include_q3 and not row['method'].startswith('PREPARATION:'))]
                marked_rows = rows
            outstanding={}
            already=set()
            uncertain_methods=set()
            for row in marked_rows:
                marker_exists=False
                try:
                    worker,_,_=locations(part,row)
                    marker_exists=(worker/RELEASE_RETRY).is_file()
                    if not marker_exists:
                        continue
                    marked=read(worker/RELEASE_RETRY)
                    if marked.get('release_update')!=update:
                        continue
                    worker,_,_,owner=owned_attempt(part,row,root,sessions)
                    if (marked not in (release_marker(owner,update),
                                       release_marker(owner,update,True) if release_signal(row) else None)
                            or optional(worker/attempt_control.REQUEST)!=owner):
                        uncertain_methods.add(row['method'])
                        continue
                    outstanding[row['method']]=outstanding.get(row['method'],0)+1
                    already.add((row['job_id'],row['attempt_id']))
                except (OSError,ValueError,KeyError,TypeError,AttributeError):
                    if marker_exists:
                        uncertain_methods.add(row['method'])
            candidates=[]
            for row in rows:
                if (row['state']!='RUNNING' or (row['job_id'],row['attempt_id']) in already
                        or row['method'] in uncertain_methods):
                    continue
                try:
                    worker,job,transfer,owner=owned_attempt(part,row,root,sessions)
                    signal=release_signal(row)
                    preserve = signal and preserve_signal_leaves
                    if (signal and not signal_draining(root,owner,preserve)
                            or not (live_supervisor(worker,owner)
                            or signal and signal_peers and peer_supervisor(worker,owner,signal_peers))):
                        continue
                    state=read(worker/'WORKER_STATE.json')
                    preparation = signal or release_compile(row) or release_audit(row)
                    outputs = preparation_output_paths(row, worker) if preparation else ()
                    saved = sum(path.exists() for path in outputs)
                    if (state['state']!='RUNNING' or (worker/'PROCESS_RETURN.json').exists()
                            or preparation and (not outputs or saved and (
                                not preserve or saved == len(outputs)))
                            or (worker/attempt_control.REQUEST).exists()
                            or any(potential_scientific_evidence(p,allow_attempt_stop=p==worker)
                                   or any((p/name).exists() for name in ('OUTCOME.json','API_RETURN.json','PREPARATION_RECEIPT.json','COLLECTED_OUTCOME.json'))
                                   for p in (worker,job,transfer))
                            or retry_blocked_by_detail(row['detail'],historical=True)):
                        continue
                    candidates.append((row,worker,owner))
                except (OSError,ValueError,KeyError,TypeError,AttributeError):
                    continue
            clock=stamp()
            try:
                kept={} if price_attempts else release_protections(
                    part,[(row,worker) for row,worker,_ in candidates],len(already),clock)
            except (OSError,ValueError,KeyError,TypeError,AttributeError):
                kept={}
            interrupted=[]
            for row,worker,owner in candidates:
                if (row['job_id'],row['attempt_id']) in kept:
                    continue
                try:
                    limit=release_budget(round_spec,row)
                    if limit!='UNLIMITED' and (type(limit) is not int or
                            JobStore._counts(db,row['method'])+outstanding.get(row['method'],0)+1>limit):
                        continue
                    preserve = release_signal(row) and preserve_signal_leaves
                    if (release_signal(row) and not signal_draining(root,owner,preserve)
                            or not _current_drain(root,part,owner['token'],update)
                            or not preview and not publish_request(worker,owner,update,preserve_signal_leaves=preserve)):
                        continue
                    outstanding[row['method']]=outstanding.get(row['method'],0)+1
                    requested.append(dict(package=part.name,**{k:row[k] for k in attempt_control.IDENTITY}))
                    start=_seconds((optional(worker/'SCIENTIFIC_STARTING.json') or {}).get('epoch'))
                    interrupted.append(dict(job_id=row['job_id'],attempt_id=row['attempt_id'],method=row['method'],
                        elapsed_seconds=None if start is None else round(clock['epoch']-start,3)))
                except (OSError,ValueError,KeyError,TypeError,AttributeError):
                    continue
        if not preview:
            try:
                _log_release(part,update,clock,interrupted,list(kept.values()))
            except (OSError,ValueError,TypeError,KeyError):
                pass  # The log never blocks or changes an interruption.
    return requested
