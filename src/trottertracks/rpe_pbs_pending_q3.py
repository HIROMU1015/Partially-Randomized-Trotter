"""Same-RUN release handoff of completed local worker receipts.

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
        release = dict(allocation=str(allocation), token=allocation.name,
                       pbs_job_id=state['job_id'], clock_id=state['clock_id'],
                       source=state['source_sha'], successor=update['worker_source'])
        if update.get('handoff_completed_preparations') is True:
            release['preparations'] = True
        return release
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        return None


def terminal_outcome(attempt, assignment, receipt, outcome, *, preparations):
    request = assignment['request']
    preparation = request.get('preparation')
    if not preparation:
        return (outcome['status'] in FINISHED and outcome.get('request_id') == assignment['job_id']
                and outcome.get('route') == request['route']['kind'])
    if (not preparations or request.get('route', {}).get('kind') != 'preparation'
            or outcome.get('status') != 'PREPARATION_COMPLETE' or 'artifacts' not in outcome
            or type(receipt.get('returncode')) is not int):
        return False
    from .rpe_completion_acceptance import preparation_result_manifest
    try:
        artifacts = preparation_result_manifest(dict(assignment, host_id=assignment.get('host_id', 'local')),
                                                receipt, outcome)
        provider = read(attempt/'PREPARATION_RECEIPT.json')
        return (isinstance(provider, dict) and provider.get('source') == preparation['source']
                and type(provider.get('returncode')) is int and provider['returncode'] == 0
                and provider.get('signal') is None
                and artifacts == read(attempt/'ARTIFACT_MANIFEST.json'))
    except (ValueError, KeyError, TypeError):
        # Inventory can retire this one unverifiable preparation normally.
        return False


def preparation_files(attempt, job, attempt_id):
    """Use the ordinary preparation transfer bytes and first staged timing."""
    from .rpe_completion_acceptance import keep_staged_transfer_timing
    from .rpe_q3_worker import result_bundle_paths
    import base64

    files = result_bundle_paths(attempt)
    if any(path.is_symlink() or path.resolve() != path.absolute() for path in files.values()):
        raise ValueError('Preparation receipt path differs')
    staging = attempt.parents[2]/'distributed'/'transfers'/job/attempt_id
    if staging.resolve() != staging.absolute():
        raise ValueError('Preparation staging path differs')
    return keep_staged_transfer_timing(
        {name: base64.b64encode(path.read_bytes()).decode('ascii') for name, path in files.items()},
        staging/'TRANSPORT_TIMING.jsonl')


def preparation_live_binding(profile, release):
    from .rpe_local_audit_pilot import PBS_POLICY

    binding = profile.get(PBS_POLICY)
    if binding is None:
        return None
    require(binding.get('allocation_dir') == release['allocation'] and binding.get('job_id') == release['pbs_job_id']
            and type(binding.get('memory_bytes')) is int and binding['memory_bytes'] > 0,
            'Pending preparation allocation policy differs')
    return binding


def completed_local(attempt, assignment, *, preparations=False):
    """A completed result is not an unfinished or interrupted attempt."""
    from .rpe_q3_worker import supervisor_session_ended
    try:
        state = read(attempt/'WORKER_STATE.json')
        receipt = read(attempt/'PROCESS_RETURN.json')
        outcome = read(attempt/'OUTCOME.json')
        profile = read(attempt/'WORKER_PROFILE.json')
        return (assignment.get('host_id', 'local') == 'local'
                and profile['host_id'] == 'local'
                # Preparation bundles use their own receipt and artifact hashes.
                and (assignment['request'].get('preparation') or profile.get('local_result_manifest') is True)
                and state['state'] == 'COMPLETED_PENDING_TRANSFER'
                and not (attempt/A.INTERRUPTED).exists()
                and isinstance(receipt, dict) and isinstance(outcome, dict)
                and receipt.get('returncode') == 0 and receipt.get('signal') is None
                and terminal_outcome(attempt, assignment, receipt, outcome, preparations=preparations)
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
    require(completed_local(attempt, assignment, preparations=release.get('preparations') is True),
            'Pending handoff is not a clean finished attempt')
    preparation = assignment['request'].get('preparation')
    record = dict(release, **identity, host_id='local', outcome_status=read(attempt/'OUTCOME.json')['status'])
    if preparation:
        record.update(preparation_stage=preparation['stage'],
                      preparation_live_binding=preparation_live_binding(read(attempt/'WORKER_PROFILE.json'), release),
                      completion_sha256=Q.digest(preparation_files(attempt, identity['job_id'], identity['attempt_id'])))
    else:
        manifest = local_result_manifest(attempt)
        record.update(manifest=manifest,
                      completion_sha256=Q.local_result_digest(result_bundle_paths(attempt), manifest))
    atomic(attempt/MARKER, record, publish_once=True)
    return record


def rollover_exit(part):
    return poller_exit(part, 'CONTROLLER_ROLLOVER', 0)


def poller_exit(part, reason, code):
    """Called under WORKER.lock on the original node. Old daemons lack start ticks."""
    directory = part/'distributed'
    daemon = read(directory/'LOCAL_DAEMON.json')
    ended = read(directory/'LOCAL_WORKER_EXIT.json')
    pid = ended['pid']
    controller = ended['controller_pid']
    require(type(pid) is int and pid > 0 and type(daemon['pid']) is int and daemon['pid'] == pid
            and type(controller) is int and controller > 0 and read(directory/'ENDPOINT.json')['pid'] == controller
            and ended['reason'] == reason
            and type(ended['returncode']) is int and ended['returncode'] == code,
            'Rollover poller exit differs')
    require_process_gone(pid, daemon.get('start_ticks'), 'Rollover poller may still be alive')
    return dict(pid=pid, controller_pid=controller)


def require_process_gone(pid, ticks, message):
    require(type(pid) is int and pid > 0, message)
    try:
        stat = Path(f'/proc/{pid}/stat').read_bytes()
    except (FileNotFoundError, ProcessLookupError):
        pass
    else:
        fields = stat.rsplit(b')', 1)[-1].split()
        require(type(ticks) is int and ticks > 0 and len(fields) > 19 and int(fields[19]) != ticks, message)


def check_release_end(part, allocation, marker, preparation, sessions, update):
    control, state, start, end = (read(allocation/name) for name in
        ('CONTROL.json','STATE.json','SESSION_START.json','SESSION_END.json'))
    original = control['transport_release_update']
    chosen = release_target(control)
    require(control['stop'] is True and original.get('handoff_completed_q3') is True
            and chosen.get('handoff_completed_q3') is True and original['worker_source'] == marker['successor']
            and (not preparation or original.get('handoff_completed_preparations') is True
                 and chosen.get('handoff_completed_preparations') is True and marker.get('preparations') is True)
            and state['source_sha'] == marker['source']
            and state['clock_id'] == marker['clock_id']
            and start['job_id'] == state['job_id'] == marker['pbs_job_id']
            and state['state'] == 'EXITED' and state['exit_reason'] == 'CONTROLLER_STOP_DRAIN'
            and end['reason'] == 'WORKER_EXIT' and end['returncode'] == 0,
            'Pending Q3 predecessor has no exact release end')
    if sessions is not None:
        require(marker['token'] in sessions and chosen == update,
                'Pending Q3 is outside the selected release')
        part_stop = read(part/'STOP_REQUESTED.json')
        require(not (part.parent.parent/'STOP_REQUESTED.json').exists()
                and part_stop['reason'] == 'PBS_BLOCK_HANDOFF'
                and part_stop['release_update']['source'] == marker['successor'],
                'Pending Q3 release stop differs')
    return chosen


def recover_rollover_q3(part, row, sessions, update):
    """Only the explicit ended release drain may finish the missing poller publication."""
    from .rpe_q3_worker import safe_id
    from .rpe_q3_timing import stamp

    path = part/'worker'/safe_id(row['job_id'])/safe_id(row['attempt_id'])
    require(path.resolve() == path.absolute() and not (path/MARKER).exists() and not (path/MARKER).is_symlink()
            and row['state'] in ('RUNNING', 'COMPLETED_PENDING_TRANSFER')
            and row['host_id'] == 'local' and not row['method'].startswith('PREPARATION:')
            and not row['request'].get('preparation') and row['completion_sha256'] is None
            and row['adopted_epoch'] is None, 'Not an unaccepted local Q3 attempt')
    # The inventory caller holds OWNER.lock. Never replace a prior marker.
    with ExitStack() as stack:
        for name in ('FAST_DRIVER.lock', 'worker/WORKER.lock'):
            stream = stack.enter_context((part/name).open('rb'))
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        proof = rollover_exit(part)
        owner = read(path/A.OWNER)
        allocation = part.parents[2]/'allocations'/safe_id(owner['token'])
        require(owner['token'] in sessions and allocation.resolve() == allocation.absolute()
                and owner['pbs_job_id'] == os.environ.get('PBS_JOBID')
                and owner['clock_id'] == stamp()['clock_id']
                and all(owner[k] == row[k] for k in A.IDENTITY)
                and read(part/'jobs'/safe_id(row['method'])/row['job_id']/'REQUEST.json') == row['request'],
                'Rollover Q3 owner differs')
        control = read(allocation/'CONTROL.json')
        original = control['transport_release_update']
        state = read(allocation/'STATE.json')
        release = dict(token=owner['token'], allocation=str(allocation), pbs_job_id=owner['pbs_job_id'],
                       clock_id=owner['clock_id'], source=state['source_sha'], successor=original['worker_source'],
                       rollover_exit=proof)
        check_release_end(part, allocation, release, False, sessions, update)
        publish(path, read(path/'ASSIGNMENT.json'), release)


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
    preparation = request.get('preparation')
    expected_stage = preparation['stage'] if preparation else None
    profile = read(path/'WORKER_PROFILE.json')
    require(row['host_id'] == 'local' and row['state'] in ('RUNNING','COMPLETED_PENDING_TRANSFER','ACCEPTED')
            and row['method'].startswith('PREPARATION:') == bool(preparation)
            and marker.get('preparation_stage') == expected_stage
            and (not preparation or row['method'] == 'PREPARATION:'+expected_stage)
            and marker['host_id'] == assignment.get('host_id','local') == profile['host_id'] == 'local'
            and (preparation or profile.get('local_result_manifest') is True)
            and all(marker.get(k) == owner.get(k) == assignment.get(k) == row[k] for k in A.IDENTITY)
            and assignment['request'] == request and Q.digest(request) == row['request_sha256']
            and read(part/'jobs'/row['method']/job/'REQUEST.json') == request,
            'Pending Q3 request/owner differs')
    allocation = part.parents[2]/'allocations'/safe_id(marker['token'])
    require(str(allocation) == owner['allocation_dir'] == marker['allocation']
            and allocation.resolve() == allocation.absolute()
            and all(owner[k] == marker[k] for k in ('token','pbs_job_id','clock_id')),
            'Pending Q3 reservation differs')
    if preparation:
        require(marker.get('preparation_live_binding') == preparation_live_binding(profile, marker),
                'Pending preparation allocation policy changed')
    chosen = check_release_end(part, allocation, marker, preparation, sessions, update)
    if sessions is not None:
        # OWNER.lock is already held by ended_inventory. Hold the other two
        # old writer locks throughout this check, not merely a PID observation.
        with ExitStack() as stack:
            for lock in (part/'FAST_DRIVER.lock', part/'worker/WORKER.lock'):
                stream = stack.enter_context(lock.open('rb'))
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if 'rollover_exit' in marker:
                require(not preparation and marker['pbs_job_id'] == os.environ.get('PBS_JOBID')
                        and marker['rollover_exit'] == rollover_exit(part),
                        'Pending Q3 rollover proof differs')
            else:
                endpoint = read(part/'distributed/ENDPOINT.json')
                exit_record = read(part/'distributed/LOCAL_WORKER_EXIT.json')
                require(exit_record['reason'] == 'RELEASE_PENDING_Q3_HANDOFF'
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
    try:
        receipt, outcome = read(path/'PROCESS_RETURN.json'), read(path/'OUTCOME.json')
    except ValueError as exc:
        raise ValueError('Pending handoff outcome differs') from exc
    require(isinstance(receipt, dict) and isinstance(outcome, dict)
            and receipt.get('returncode') == 0 and receipt.get('signal') is None
            and outcome.get('status') == marker['outcome_status']
            and terminal_outcome(path, assignment, receipt, outcome, preparations=bool(preparation)),
            'Pending handoff outcome differs')
    completion = (Q.digest(preparation_files(path, job, attempt)) if preparation else
                  Q.local_result_digest(result_bundle_paths(path), marker['manifest']))
    require(completion == marker['completion_sha256'], 'Pending handoff result hash differs')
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
