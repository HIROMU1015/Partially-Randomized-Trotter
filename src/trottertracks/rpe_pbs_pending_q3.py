"""Same-RUN release handoff of completed local Q3 receipts.

The queue remains the authority. This receipt identifies immutable spool bytes
that the successor may accept via the normal completion/adoption transaction.
It never releases or replaces an attempt, authorizes a retry, or adopts Q3.
"""
import fcntl
import json
import os
from contextlib import ExitStack
from pathlib import Path

from . import rpe_pbs_attempt_control as A
from . import rpe_q3_coordinator as Q
from .rpe_q3_evidence import COMPLETE as FINISHED

MARKER = 'PBS_PENDING_Q3_HANDOFF.json'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def release_target(control):
    """The latest target, independently of the old controller's stop marker."""
    changes = control.get('transport_release_targets', ())
    return changes[-1] if changes else control.get('transport_release_update')


def scope(part):
    """Only an explicit same-reservation release, never a user/ordinary STOP."""
    if part is None:
        return None
    try:
        allocation = Path(os.environ['RPE_PBS_Q3_ALLOCATION_DIR'])
        marker = read(part/'STOP_REQUESTED.json')
        control = read(allocation/'CONTROL.json')
        update = control['transport_release_update']
        state = read(allocation/'STATE.json')
        if (allocation.parent != part.parents[2]/'allocations'
                or (part.parent.parent/'STOP_REQUESTED.json').exists()
                or marker['reason'] != 'PBS_BLOCK_HANDOFF'
                or marker['release_update']['source'] != update['worker_source']
                or control['stop'] is not True or update.get('handoff_completed_q3') is not True
                or state['job_id'] != os.environ['PBS_JOBID']):
            return None
        return dict(allocation=str(allocation), token=allocation.name,
                    pbs_job_id=state['job_id'], clock_id=state['clock_id'],
                    source=state['source_sha'], successor=update['worker_source'])
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        return None


def completed_local(attempt, assignment):
    """A completed result is not an unfinished or interrupted attempt."""
    from .rpe_q3_worker import supervisor_session_ended
    try:
        state = read(attempt/'WORKER_STATE.json')
        receipt = read(attempt/'PROCESS_RETURN.json')
        outcome = read(attempt/'OUTCOME.json')
        profile = read(attempt/'WORKER_PROFILE.json')
        return (assignment.get('host_id', 'local') == 'local'
                and profile['host_id'] == 'local' and profile.get('local_result_manifest') is True
                and not assignment['request'].get('preparation')
                and state['state'] == 'COMPLETED_PENDING_TRANSFER'
                and not (attempt/A.INTERRUPTED).exists()
                and receipt.get('returncode') == 0 and receipt.get('signal') is None
                and outcome['status'] in FINISHED
                and outcome.get('request_id') == assignment['job_id']
                and outcome.get('route') == assignment['request']['route']['kind']
                and supervisor_session_ended(attempt))
    except (OSError, ValueError, TypeError, KeyError):
        return False


def publish(attempt, assignment, release):
    """Called under the spool lock after all running transfer futures finish."""
    from .rpe_q3_worker import atomic, local_result_manifest, result_bundle_paths
    owner = read(attempt/A.OWNER)
    identity = {k: assignment[k] for k in A.IDENTITY}
    require(all(owner.get(k) == v for k,v in identity.items())
            and owner.get('allocation_dir') == release['allocation']
            and all(owner.get(k) == release[k] for k in ('token','pbs_job_id','clock_id'))
            and Q.digest(assignment['request']) == identity['request_sha256'],
            'Pending Q3 owner differs from release')
    require(completed_local(attempt, assignment), 'Pending Q3 is not a clean finished attempt')
    manifest = local_result_manifest(attempt)
    record = dict(release, **identity, host_id='local',
                  completion_sha256=Q.local_result_digest(result_bundle_paths(attempt), manifest),
                  manifest=manifest, outcome_status=read(attempt/'OUTCOME.json')['status'])
    atomic(attempt/MARKER, record, publish_once=True)
    return record


def verify(part, row, *, sessions=None, update=None, successor=None):
    """Recheck exact ended owner and bytes; do not change either ledger.

    Called with OWNER.lock at inventory, and by the new controller under the
    ordinary per-attempt transfer lock. Failed checks leave ownership held.
    """
    from .rpe_q3_worker import safe_id, result_bundle_paths
    job, attempt = (safe_id(row[k]) for k in ('job_id','attempt_id'))
    path = part/'worker'/job/attempt
    require(path.resolve() == path.absolute(), 'Pending Q3 spool path differs')
    marker = read(path/MARKER)
    owner = read(path/A.OWNER)
    assignment = read(path/'ASSIGNMENT.json')
    request = row['request']
    profile = read(path/'WORKER_PROFILE.json')
    require(row['host_id'] == 'local' and row['state'] in ('RUNNING','COMPLETED_PENDING_TRANSFER','ACCEPTED')
            and not row['method'].startswith('PREPARATION:')
            and marker['host_id'] == assignment.get('host_id','local') == profile['host_id'] == 'local'
            and profile.get('local_result_manifest') is True
            and all(marker.get(k) == owner.get(k) == assignment.get(k) == row[k] for k in A.IDENTITY)
            and assignment['request'] == request and Q.digest(request) == row['request_sha256']
            and read(part/'jobs'/row['method']/job/'REQUEST.json') == request,
            'Pending Q3 request/owner differs')
    allocation = part.parents[2]/'allocations'/safe_id(marker['token'])
    require(str(allocation) == owner['allocation_dir'] == marker['allocation']
            and allocation.resolve() == allocation.absolute()
            and all(owner[k] == marker[k] for k in ('token','pbs_job_id','clock_id')),
            'Pending Q3 reservation differs')
    control, state, start, end = (read(allocation/name) for name in
        ('CONTROL.json','STATE.json','SESSION_START.json','SESSION_END.json'))
    original = control['transport_release_update']
    chosen = release_target(control)
    require(control['stop'] is True and original.get('handoff_completed_q3') is True
            and chosen.get('handoff_completed_q3') is True and original['worker_source'] == marker['successor']
            and state['source_sha'] == marker['source']
            and state['clock_id'] == marker['clock_id']
            and start['job_id'] == state['job_id'] == marker['pbs_job_id']
            and state['state'] == 'EXITED' and state['exit_reason'] == 'CONTROLLER_STOP_DRAIN'
            and end['reason'] == 'WORKER_EXIT' and end['returncode'] == 0,
            'Pending Q3 predecessor has no exact release end')
    if sessions is not None:
        require(marker['token'] in sessions and chosen == update,
                'Pending Q3 is outside the selected release')
        # OWNER.lock is already held by ended_inventory. Hold the other two
        # old writer locks throughout this check, not merely a PID observation.
        with ExitStack() as stack:
            for lock in (part/'FAST_DRIVER.lock', part/'worker/WORKER.lock'):
                stream = stack.enter_context(lock.open('rb'))
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            stop = read(part/'STOP_REQUESTED.json')
            endpoint = read(part/'distributed/ENDPOINT.json')
            exit_record = read(part/'distributed/LOCAL_WORKER_EXIT.json')
            require(stop['reason'] == 'PBS_BLOCK_HANDOFF'
                    and stop['release_update']['source'] == marker['successor']
                    and exit_record['reason'] == 'RELEASE_PENDING_Q3_HANDOFF'
                    and exit_record['returncode'] == 0
                    and exit_record['controller_pid'] == endpoint['pid'],
                    'Pending Q3 controller/poller stop differs')
    if successor is not None:
        require(chosen['worker_source'] == successor, 'Pending Q3 belongs to another successor')
        job_id = os.environ.get('PBS_JOBID')
        # The ordinary independent-search spool is under the shared RUN root.
        # A separately configured node-local spool cannot be carried across
        # physical reservations. All owner/session/result checks above remain.
        shared_spool = Path(profile.get('work_dir', part/'worker')).absolute() == (part/'worker').absolute()
        if not shared_spool:
            require(job_id is None or job_id == marker['pbs_job_id'],
                    'Pending Q3 successor is not on the original reservation')
    if row['state'] == 'ACCEPTED':
        require(row['completion_sha256'] == marker['completion_sha256'], 'Accepted Q3 completion differs')
    state = read(path/'WORKER_STATE.json')['state']
    require(state == 'COMPLETED_PENDING_TRANSFER' or
            (state == 'TRANSFERRED' and row['state'] == 'ACCEPTED'),
            'Pending Q3 worker state differs')
    receipt, outcome = read(path/'PROCESS_RETURN.json'), read(path/'OUTCOME.json')
    require(receipt.get('returncode') == 0 and receipt.get('signal') is None
            and outcome['status'] == marker['outcome_status'] and outcome['status'] in FINISHED
            and outcome.get('request_id') == job and outcome.get('route') == request['route']['kind'],
            'Pending Q3 outcome differs')
    require(Q.local_result_digest(result_bundle_paths(path), marker['manifest']) == marker['completion_sha256'],
            'Pending Q3 result hash differs')
    return marker


def selected_deliveries(part, source):
    """Use the normal immutable successor selection, not a guessed spool list."""
    raw = os.environ.get('RPE_PBS_Q3_ALLOCATION_DIR')
    if not raw or not os.environ.get('PBS_JOBID') or len(part.parents) < 3:
        return {}
    allocation = Path(raw)
    if allocation.parent != part.parents[2]/'allocations':
        return {}
    matches = []
    for path in (part.parents[2]/'recovery').glob('*/SESSIONS.json'):
        envelope = read(path)
        # A user-stopped resume stores its selection with the prior STOP
        # receipt. A release handoff stores the same selection at top level.
        record = envelope.get('resume', envelope)
        if allocation.name in record['selected'].values():
            matches.append(record)
    require(len(matches) <= 1, 'Multiple successor selections for pending Q3')
    if not matches:
        return {}
    record = matches[0]
    rows = record.get('pending_q3_deliveries', {}).get(part.name, [])
    if rows:
        update = record['release_update']
        host = next(host for host,token in record['selected'].items() if token == allocation.name)
        require(update.get('handoff_completed_q3') is True and update['worker_source'] == source
                and all(row['token'] == record['previous'][host] for row in rows),
                'Selected pending Q3 successor or physical reservation differs')
    answer = {row['job_id']: row for row in rows}
    require(len(answer) == len(rows), 'Duplicate pending Q3 selection')
    return answer
