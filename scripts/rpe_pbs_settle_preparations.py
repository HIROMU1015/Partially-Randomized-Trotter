"""Settle named local preparation attempts during an existing PBS release drain."""
import argparse
import base64
from contextlib import ExitStack, closing
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
from tempfile import TemporaryDirectory

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

from rpe_pbs_file_assignment import on_compute_node, read
from trottertracks import rpe_local_audit_pilot as pressure
from trottertracks import rpe_pbs_attempt_control as pbs
from trottertracks.rpe_pbs_ledger import ledger_path
from trottertracks import rpe_q3_coordinator as transfer
from trottertracks.rpe_completion_acceptance import (
    keep_staged_transfer_timing, preparation_result_manifest, validate_preparation_result,
)
from trottertracks.rpe_preparation_artifacts import ArtifactCache, worker_cache
from trottertracks.rpe_q3_recovery import evidence_version
from trottertracks.rpe_q3_store import JobStore
from trottertracks.rpe_q3_worker import result_bundle, save_state, supervisor_session_ended


def require(condition, message):
    if not condition:
        raise ValueError(message)


ENDED_OWNER_STATES = ('ASSIGNED', 'STARTING', 'RUNNING')


def exact_path(parent, name):
    target = parent/name
    require(target.resolve() == target, 'Attempt path is not canonical')
    return target


def drain_scope(part, allocation, *, ended=False):
    session, control = (read(allocation/name) for name in ('STATE.json', 'CONTROL.json'))
    start = read(allocation/'SESSION_START.json')
    update = control.get('transport_release_update') or {}
    stop = read(part/'STOP_REQUESTED.json')
    end_path = allocation/'SESSION_END.json'
    if ended:
        end = read(end_path)
        require(session.get('state') == 'EXITED' and session.get('exit_reason') == 'CONTROLLER_STOP_DRAIN'
                and end.get('reason') == 'WORKER_EXIT' and end.get('returncode') == 0
                and update.get('handoff_completed_preparations') is True,
                'Preparation recovery requires a normal same-RUN release end')
        from rpe_pbs_file_assignment import release_binding
        import rpe_pbs_pilot as pilot
        root = part.parents[2]
        binding = read(allocation/'PILOT.json')
        host = binding['managed_host']
        physical = release_binding(root, host, binding, start)
        pool = pilot.session_pool(root, binding)
        owner = pilot.managed_owner(pool)
        require(owner.get('namespace') == root.name and owner.get('session') == allocation.name
                and owner.get('logical_host', host) == host and pilot.current_managed_pool(root, host) == pool
                and read(pool/'CURRENT.json').get('token') == physical['token']
                and not (pool/'allocations'/physical['token']/'RELEASE.json').exists(),
                'Ended preparation belongs to another reservation')
    require(allocation.parent == part.parents[2]/'allocations'
            and not (part.parent.parent/'STOP_REQUESTED.json').exists()
            and session.get('state') in ('DRAINING', 'EXITED')
            and end_path.exists() == ended
            and session['job_id'] == start['job_id'] == os.environ['PBS_JOBID']
            and session['clock_id'] == pbs.stamp()['clock_id']
            and control.get('stop') is True and control.get('release_when_idle') is True
            and stop.get('reason') == 'PBS_BLOCK_HANDOFF'
            and stop['release_update']['source'] == update.get('worker_source')
            and update.get('handoff_completed_q3') is True,
            'Not the selected local release drain')
    scope = session['job_id'], session['clock_id'], update['worker_source']
    if ended:
        # The STOP remains bound to the original release. A prior retarget
        # changes only the receiver of the completed Q3 deliveries.
        from trottertracks.rpe_pbs_pending_q3 import release_target
        chosen = release_target(control)
        require(chosen.get('handoff_completed_q3') is True
                and chosen.get('handoff_completed_preparations') is True,
                'Selected successor cannot receive completed attempts')
        return (*scope, chosen['worker_source'])
    return scope


def accepted_result(row, stage, job, worker, *, execute, store):
    require(transfer.verified_staged_result(stage, job, row['completion_sha256']),
            'Accepted receipt hash differs')
    if execute:
        store.sync_ledger()
        transfer.publish_staged_files(stage, job)
        if read(worker/'WORKER_STATE.json')['state'] != 'TRANSFERRED':
            save_state(worker, 'TRANSFERRED', duplicate=True)
    return 'ALREADY_ACCEPTED'


def complete_preparation(store, row, job, worker, stage, profile, cache, *, execute, recheck):
    receipt = read(worker/'PROCESS_RETURN.json')
    provider = read(worker/'PREPARATION_RECEIPT.json')
    outcome = read(worker/'OUTCOME.json')
    require(receipt.get('returncode') == provider.get('returncode') == 0
            and receipt.get('signal') is None and provider.get('signal') is None
            and provider['source'] == row['request']['preparation']['source']
            and outcome['status'] == 'PREPARATION_COMPLETE'
            and outcome.get('artifacts') == read(worker/'ARTIFACT_MANIFEST.json'),
            'Missing or inconsistent terminal preparation receipt')
    binding = pressure.unified_binding(profile)
    artifacts = preparation_result_manifest(row, receipt, outcome, legacy_live_binding=binding)
    if execute:
        missing = cache.missing(artifacts.values())
        if missing:
            local = worker_cache(profile)
            for sha in missing:
                source = local.path(sha)
                if not cache.share_verified_file(source, sha):
                    cache.put_file(source, sha)
        validate_preparation_result(row, receipt, outcome, cache, legacy_live_binding=binding)
    else:
        for sha in set(artifacts.values()):
            # Preview the same immutable worker bytes execute would import.
            source = cache.path(sha)
            if not source.is_file():
                source = worker_cache(profile).path(sha)
            with source.open('rb') as stream:
                require(hashlib.file_digest(stream, 'sha256').hexdigest() == sha,
                        'Preparation artifact hash differs')
    files = keep_staged_transfer_timing(result_bundle(worker), stage/'TRANSPORT_TIMING.jsonl')
    if stage.is_dir():
        for name in files:
            saved = stage/name
            if saved.exists():
                require(not saved.is_symlink() and saved.read_bytes() == base64.b64decode(files[name], validate=True),
                        'Existing staged receipt differs: ' + name)
    if not execute:
        return 'RESULT_VERIFIED'
    # The old RPC can submit the same attempt. Each staged file is published
    # immutably and the ordinary queue transaction serializes acceptance.
    stage.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.preparation-', dir=stage.parent) as temporary:
        candidate = Path(temporary)
        transfer.install_files(candidate, files)
        for name in files:
            final = job/name
            if final.exists() or final.is_symlink():
                require(transfer._same_artifact(candidate/name, final), 'Published receipt differs: ' + name)
        recheck()
        transfer.publish_staged_files(candidate, stage)
    checksum = transfer.digest(files)
    require(transfer.verified_staged_result(stage, job, checksum), 'Staged receipt hash differs')
    _, duplicate = store.complete_hashed(row['host_id'], row['job_id'], row['attempt_id'],
        row['request_sha256'], checksum, outcome_status=outcome['status'])
    store.sync_ledger()
    transfer.publish_staged_files(stage, job)
    require(transfer.verified_staged_result(stage, job, checksum), 'Accepted receipt hash differs')
    if read(worker/'WORKER_STATE.json')['state'] != 'TRANSFERRED':
        save_state(worker, 'TRANSFERRED', duplicate=duplicate)
    return 'ALREADY_ACCEPTED' if duplicate else 'ACCEPTED'


def release_pressure_attempt(store, row, job, worker, stage, assignment, profile, owner, budget, *, execute, recheck):
    proof = row['detail'].get(pressure.ENDED)
    receipt = read(worker/'PROCESS_RETURN.json')
    state = read(worker/'WORKER_STATE.json')
    binding = profile.get(pressure.PBS_POLICY) or {}
    drained = proof.get('drained') if isinstance(proof, dict) else None
    late = drained is False
    require(isinstance(proof, dict) and profile['host_id'] == row['host_id'] == 'local'
            and profile.get(pressure.UNIFIED) is True and assignment.get(pressure.UNIFIED) is True
            and assignment.get(pressure.ASSIGNED) is True
            and binding.get('allocation_dir') == owner['allocation_dir']
            and binding.get('job_id') == owner['pbs_job_id']
            and type(binding.get('memory_bytes')) is int and binding['memory_bytes'] > 0
            and pressure.request_allows_pressure_stop(row['request'], row.get('contract'))
            and row['detail'].get(pressure.ASSIGNED) is True and row['detail'].get(pressure.UNIFIED) is True
            and state['state'] == 'UNKNOWN' and state['detail'].get('resource_released') is drained
            and proof == receipt.get(pressure.ENDED) == state['detail'].get(pressure.ENDED)
            and proof['pbs_job_id'] == owner['pbs_job_id'] and type(drained) is bool
            and proof.get('live_headroom') is True and not proof.get('operator_stop')
            and row['detail'].get('resource_released') is drained
            and all(proof[key] == row[key] for key in pbs.IDENTITY)
            and receipt.get('signal') in (9, 15) and receipt.get('automatic_retry') is False
            and row['adopted_epoch'] is None and row['completion_sha256'] is None
            and budget == 'UNLIMITED',
            'Memory exit is not a released retryable attempt')
    no_results = tuple(directory/name for directory in (worker, job, stage)
                       for name in ('OUTCOME.json', 'PREPARATION_RECEIPT.json', 'COLLECTED_OUTCOME.json'))
    versions = {}
    if late:
        from trottertracks.rpe_q3_recovery import (potential_scientific_evidence, preparation_output_paths,
                                                   retry_blocked_by_detail, retry_blocked_by_saved_evidence)
        require(row['method'] == pressure.AUDIT and not retry_blocked_by_detail(row['detail'])
                and not row['detail'].get('collection_retry_pending')
                and pressure.request_allows_pressure_stop(row['request'], (row.get('contract') or {}).get('evaluation'))
                and not retry_blocked_by_saved_evidence((worker, job, stage), versions=versions)
                and not any(potential_scientific_evidence(d) for d in (worker, job, stage)),
                'Unresolved audit evidence or STOP')
        no_results += tuple(preparation_output_paths(row, worker))
        for path in (worker/'WORKER_LAUNCH.json', worker/'WORKER_PROFILE.json', job/'REQUEST.json'):
            versions[path] = evidence_version(path)
        if not execute:
            require(JobStore.confirm_late_audit_exit(row, proof, worker), 'Audit release still unconfirmed')
    require(not any(path.exists() or path.is_symlink() for path in no_results),
            'Memory exit has result or receipt evidence')
    if not execute:
        return 'RELEASE_VERIFIED'
    versions.update({path: evidence_version(path) for path in (*no_results, worker/'ASSIGNMENT.json',
        worker/'PROCESS_RETURN.json', worker/'WORKER_STATE.json', worker/pbs.OWNER)})
    recheck()
    require(store.requeue_live_memory_task(row, proof, versions, budget, job, event='PREPARATION_RELEASE_REQUEUED',
                                           recheck_worker=worker if late else None),
            'Preparation changed before recovery')
    retired = store.retired_attempt(row['job_id'], row['host_id'], row['attempt_id'], row['request_sha256'])
    require(retired and retired.get('event') == 'PREPARATION_RELEASE_REQUEUED',
            'Attempt retirement was not recorded')
    save_state(worker, 'SUPERSEDED', retired_attempt=retired)
    return 'RELEASED_WITHOUT_RESULT'


def settle_one(store, row, part, allocation, target, profile, cache, budget, *, execute, recheck, ended=False):
    job_id, attempt, sha = target
    if not ended and row and row['state'] == 'QUEUED' and execute:
        retired = store.retired_attempt(job_id, 'local', attempt, sha)
        if retired and retired.get('event') == 'PREPARATION_RELEASE_REQUEUED':
            worker = exact_path(part/'worker'/job_id, attempt)
            require(read(worker/'WORKER_STATE.json')['state'] in ('UNKNOWN', 'SUPERSEDED'),
                    'Retired preparation spool differs')
            recheck()
            save_state(worker, 'SUPERSEDED', retired_attempt=retired)
            return 'ALREADY_RELEASED'
    require(row and row['host_id'] == 'local' and row['method'] in ('PREPARATION:signal', 'PREPARATION:compile', 'PREPARATION:audit')
            and row['attempt_id'] == attempt and row['request_sha256'] == sha
            and transfer.digest(row['request']) == sha
            and row['request']['preparation']['provider'] == 'HCHAIN_SCOPED'
            and row['method'] == 'PREPARATION:'+row['request']['preparation']['stage'],
            'Exact local preparation owner differs')
    worker = exact_path(part/'worker'/job_id, attempt)
    job = exact_path(part/'jobs'/row['method'], job_id)
    stage = exact_path(part/'distributed/transfers'/job_id, attempt)
    require(supervisor_session_ended(worker), 'Attempt supervisor has not ended')
    with (worker/'WORKER_PROCESS.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        recheck()
        assignment = read(worker/'ASSIGNMENT.json')
        owner = read(worker/pbs.OWNER)
        require(all(assignment[key] == owner[key] == row[key] for key in pbs.IDENTITY)
                and owner['token'] == allocation.name and owner['allocation_dir'] == str(allocation)
                and owner['pbs_job_id'] == os.environ['PBS_JOBID'] and owner['clock_id'] == pbs.stamp()['clock_id']
                and read(job/'REQUEST.json') == assignment['request'] == row['request'],
                'Preparation assignment or reservation differs')
        if row['state'] == 'ACCEPTED':
            return accepted_result(row, stage, job, worker, execute=execute, store=store)
        if ended:
            # The keeper can end before the worker reports STARTING/RUNNING
            # or the transfer; the ended session and supervisor prove no writer.
            require(row['state'] in ENDED_OWNER_STATES
                    and read(worker/'WORKER_STATE.json')['state'] == 'COMPLETED_PENDING_TRANSFER',
                    'Ended preparation has no completed result for the assigned attempt')
        else:
            if row['state'] == 'UNKNOWN':
                return release_pressure_attempt(store, row, job, worker, stage, assignment,
                                                read(worker/'WORKER_PROFILE.json'), owner, budget,
                                                execute=execute, recheck=recheck)
            require(row['state'] == read(worker/'WORKER_STATE.json')['state'] == 'COMPLETED_PENDING_TRANSFER',
                    'Preparation is not a complete owned result')
        require(row['completion_sha256'] is None and row['adopted_epoch'] is None
                and not (worker/pbs.INTERRUPTED).exists(), 'Preparation is not a complete owned result')
        return complete_preparation(store, row, job, worker, stage, profile, cache,
                                    execute=execute, recheck=recheck)


def settle(part, allocation, targets, *, execute, ended=False):
    on_compute_node()
    with ExitStack() as locks:
        if ended:
            from trottertracks.rpe_pbs_file_pack import local_live_owner
            require(not local_live_owner(part), 'Release predecessor controller is still alive')
            for path in (part/'OWNER.lock', part/'FAST_DRIVER.lock', part/'worker/WORKER.lock'):
                lock = locks.enter_context(path.open('rb'))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield from settle_owned(part, allocation, targets, execute=execute, ended=ended)


def settle_owned(part, allocation, targets, *, execute, ended):
    expected = drain_scope(part, allocation, ended=ended)
    def recheck():
        require(drain_scope(part, allocation, ended=ended) == expected, 'Release drain changed during settlement')

    require(targets and len({target[0] for target in targets}) == len(targets)
            and all(len(target) == 3 and re.fullmatch(r'prep-[0-9a-f]{24}', target[0])
                    and re.fullmatch(r'[0-9a-f]{32}', target[1]) and re.fullmatch(r'[0-9a-f]{64}', target[2])
                    for target in targets), 'Use explicit job, attempt and request hash targets')
    part_round = read(part/'ROUND.json')
    local = part_round['executor']['distributed']['local_worker']
    profile = read(part/'distributed/LOCAL_WORKER.json')
    require(profile['work_dir'] == str(part/'worker') and profile['host_id'] == local['host_id'] == 'local'
            and profile['central_artifact_cache_directory'] == str(part/'distributed/artifacts'),
            'Unexpected local preparation transport')
    cache = ArtifactCache(part/'distributed/artifacts')
    budgets = part_round['executor']['distributed']['preparation']['budgets']
    path = ledger_path(part, write=False)
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro', uri=True, timeout=2)) as db:
        db.execute('PRAGMA query_only=ON')
        active = ('STARTING','RUNNING') if ended else ('ASSIGNED','STARTING','RUNNING')
        marks = ','.join('?' for _ in active)
        named = {target[0] for target in targets} if ended else set()
        rollover = None
        exit_path = part/'distributed/LOCAL_WORKER_EXIT.json'
        if ended and exit_path.is_file() and read(exit_path).get('reason') == 'CONTROLLER_ROLLOVER':
            from trottertracks.rpe_pbs_pending_q3 import rollover_exit, verify
            rollover = rollover_exit(part)
        db.row_factory = sqlite3.Row
        for job, in db.execute(f"SELECT job_id FROM jobs WHERE state IN ({marks})", active):
            if job in named:
                continue
            # Only an immutable, independently verifiable Q3 delivery may
            # coexist with these named preparations. No running work is waived.
            require(rollover is not None, 'The old drain still has active attempts')
            row = JobStore._decoded(db.execute('SELECT * FROM jobs WHERE job_id=?', (job,)).fetchone())
            require(not row['method'].startswith('PREPARATION:') and row['completion_sha256'] is None
                    and row['adopted_epoch'] is None, 'Unexpected active preparation or completed owner')
            marker = verify(part, row, successor=expected[-1])
            require(marker.get('rollover_exit') == rollover and marker['token'] == allocation.name,
                    'Unresolved rollover Q3 owner')
    store = JobStore(part/'distributed/QUEUE.sqlite3') if execute else None
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro', uri=True, timeout=2)) as db:
        db.execute('PRAGMA query_only=ON')
        db.row_factory = sqlite3.Row
        for target in targets:
            job_id = target[0]
            try:
                row = store.row(job_id) if execute else JobStore._decoded(
                    db.execute('SELECT * FROM jobs WHERE job_id=?', (job_id,)).fetchone())
                method = row['method'] if row else ''
                budget = budgets.get(method.removeprefix('PREPARATION:'), 0)
                result = settle_one(store, row, part, allocation, target, profile, cache, budget,
                                    execute=execute, recheck=recheck, ended=ended)
                yield dict(job=job_id, attempt=target[1], status=result)
            except (OSError, ValueError, TypeError, KeyError, sqlite3.Error) as error:
                yield dict(job=job_id, attempt=target[1], status='HELD', reason=str(error))


def settle_released_during_drain(root, plan, sessions):
    """Run the named settlement for released attempts of this local old keeper."""
    current_job = os.environ.get('PBS_JOBID')
    if not current_job:
        return
    for token in sessions.values():
        allocation = root/'allocations'/token
        try:
            if read(allocation/'SESSION_START.json').get('job_id') != current_job:
                continue
        except (OSError, ValueError):
            continue
        for package in plan['packages']:
            if not re.fullmatch(r'[0-9a-f]{20}',package['id']):
                continue
            part = root/'independent-search/parts'/package['id']
            try:
                drain_scope(part,allocation)
                queue = ledger_path(part, write=False)
                with closing(sqlite3.connect(queue.as_uri()+'?mode=ro',uri=True,timeout=1)) as db:
                    db.execute('PRAGMA query_only=ON')
                    targets = db.execute("""SELECT job_id,attempt_id,request_sha256 FROM jobs
                        WHERE host_id='local' AND state='UNKNOWN'
                          AND method IN ('PREPARATION:signal','PREPARATION:compile','PREPARATION:audit')
                          AND (json_extract(detail,'$.resource_released')=1 OR
                               (method='PREPARATION:audit' AND json_extract(detail,'$.local_audit_pressure_exit.drained')=0))
                          AND json_type(detail,?)='object'""",
                        ('$.'+pressure.ENDED,)).fetchall()
                if targets:
                    list(settle(part,allocation,targets,execute=True))
            except (OSError, sqlite3.Error, ValueError, KeyError, TypeError):
                continue  # the usual ended inventory independently checks the old owners


def settle_finished_after_release(root, plan, sessions, inventory):
    """Accept finished local preparations left owned by a normally ended release session.

    The old keeper can end between the adapter's clean return and the queue
    transfer (H4 and H6 release drains, 2026-12-12), so the final inventory
    holds ASSIGNED/STARTING/RUNNING rows whose spool is already
    COMPLETED_PENDING_TRANSFER. Each one goes through the named ended-session
    settlement (same owner, reservation, receipt and hash checks as
    settle_one). Anything else stays unresolved for the existing recoveries.
    """
    root = Path(root)
    tokens = set(sessions.values())
    settled = []
    for package in plan['packages']:
        if not re.fullmatch(r'[0-9a-f]{20}', package['id']):
            continue
        record = inventory.get('packages', {}).get(package['id']) or {}
        rows, owners = record.get('unresolved') or [], record.get('unresolved_owner_sessions') or []
        if len(rows) != len(owners):
            continue
        part = root/'independent-search/parts'/package['id']
        by_session = {}
        for row, token in zip(rows, owners):
            if (token not in tokens or row.get('state') not in ENDED_OWNER_STATES
                    or row.get('method') not in ('PREPARATION:signal', 'PREPARATION:compile', 'PREPARATION:audit')
                    or not all(isinstance(row.get(k), str) and re.fullmatch(r'[A-Za-z0-9_-]+', row[k])
                               for k in ('job_id', 'attempt_id'))):
                continue
            try:
                state = read(part/'worker'/row['job_id']/row['attempt_id']/'WORKER_STATE.json')
            except (OSError, ValueError):
                continue
            if state.get('state') == 'COMPLETED_PENDING_TRANSFER':
                by_session.setdefault(token, []).append((row['job_id'], row['attempt_id'], row['request_sha256']))
        for token, targets in by_session.items():
            try:
                for result in settle(part, root/'allocations'/token, targets, execute=True, ended=True):
                    settled.append(dict(result, package=package['id']))
            except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
                settled.append(dict(package=package['id'], session=token, status='HELD', reason=str(error)))
    return settled


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--part', type=Path, required=True)
    parser.add_argument('--session', required=True)
    parser.add_argument('--targets', type=json.loads, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--after-session-end', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[0-9a-f]{32}', args.session):
        parser.error('Invalid release session')
    part = args.part.resolve(strict=True)
    allocation = part.parents[2]/'allocations'/args.session
    held = False
    for result in settle(part, allocation, args.targets, execute=args.execute, ended=args.after_session_end):
        print(json.dumps(result), flush=True)
        held |= result['status'] == 'HELD'
    sys.exit(int(held))
