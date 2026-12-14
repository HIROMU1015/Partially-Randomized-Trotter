#!/usr/bin/env python3
"""Explicit release-only Q3/compile interruption and exact same-RUN replay.

Use the existing attempt supervisor even with an older worker. A permanent
attempt STOP, scientific verdict, or missing exit evidence is never replayed.
All actions are within the assigned compute reservation.
"""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
import time

if '__file__' in globals():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))

from rpe_pbs_file_assignment import (read, encode, exact_file, on_compute_node,
    plan_hosts, request_release_drain, ended_inventory, drain_and_inventory,
    validate_release_update, release_drain_end)
from rpe_pbs_gateway import matches_scheduler_end, scheduler_attempt_exit
from trottertracks import rpe_pbs_attempt_control as attempt_control
from trottertracks.rpe_q3_recovery import (potential_scientific_evidence, interrupted_signal,
    retry_blocked_by_detail, retry_blocked_by_saved_evidence, ended_preparation_holds, worker_exit)
from trottertracks.rpe_q3_store import JobStore
from trottertracks.rpe_pbs_release_interruption import (
    RELEASE_RETRY, locations, owned_attempt, release_q3_grace, request_part_interruptions,
    release_compile, release_audit, release_signal, release_budget, release_marker, release_prelaunch_proof)

def optional(path):
    try:
        return read(path)
    except FileNotFoundError:
        return None


def context(plan_path, sessions, update):
    on_compute_node()
    validate_release_update(update)
    plan_path = Path(plan_path).resolve()
    plan = read(plan_path)
    root = plan_path.parent.parent
    from rpe_pbs_file_assignment import check_session_hosts, retired_hosts
    if (plan_path != root/'offline-plans'/(hashlib.sha256(encode(plan)).hexdigest()+'.json')
            or not check_session_hosts(plan, sessions, retired_hosts(update, plan))
            or len(set(sessions.values())) != len(sessions)
            or (root/'independent-search/STOP_REQUESTED.json').exists()):
        raise ValueError('Release interruption requires the same fixed RUN and no permanent STOP')
    for token in sessions.values():
        if not re.fullmatch(r'[0-9a-f]{32}',token):
            raise ValueError('Invalid old session')
        directory=root/'allocations'/token
        control=optional(directory/'CONTROL.json') or {}
        if control.get('stop') is True and control.get('transport_release_update')==update:
            continue
        end=optional(directory/'SESSION_END.json') or {}
        # An already ended session needs no drain request; a release may
        # follow its exact technical WORKER_ERROR (see release_drain_end).
        if not control.get('stop') and release_drain_end(end):
            continue
        raise ValueError('Not an explicit current version drain')
    return root, plan


def active_signal_peers(root, sessions, *, preserve_signal_leaves=False):
    def sample():
        active = {}
        for token in sessions.values():
            directory = root/'allocations'/token
            state = optional(directory/'STATE.json') or {}
            start = optional(directory/'SESSION_START.json') or {}
            clock, tick, job = state.get('clock_id'), state.get('monotonic'), state.get('job_id')
            if (state.get('state') == 'DRAINING' and state.get('independent_active') is True
                    and job and start.get('job_id') == job and isinstance(clock,str)
                    and type(tick) in (int,float) and not (directory/'SESSION_END.json').exists()):
                active[token] = (job,clock,tick)
        return active

    first = sample()
    time.sleep(6)
    peers = {token:(job,clock) for token,(job,clock,tick) in sample().items()
             if token in first and first[token][:2] == (job,clock) and first[token][2] < tick}
    if preserve_signal_leaves:
        for token in sessions.values():
            directory = root/'allocations'/token
            state = optional(directory/'STATE.json') or {}
            start = optional(directory/'SESSION_START.json') or {}
            job, clock = state.get('job_id'), state.get('clock_id')
            # A detached supervisor can still own its own attempt after the
            # controller exits. Its lock is checked before sending a request.
            if (state.get('state') == 'EXITED' and state.get('exit_reason') == 'CONTROLLER_STOP_DRAIN'
                    and job and start.get('job_id') == job and isinstance(clock,str)
                    and not (directory/'SESSION_END.json').exists()):
                peers[token] = (job,clock)
    return peers


def request_interruptions(plan_path, sessions, update, *, include_compile=False, include_q3=True,
                          include_signal=False, include_audit=False, preview=False, preserve_signal_leaves=False):
    """The finite compute entry uses the same local request path as the worker."""
    root,plan = context(plan_path,sessions,update)
    signal_peers = None
    if include_signal:
        signal_peers = (active_signal_peers(root,sessions,preserve_signal_leaves=True)
                        if preserve_signal_leaves else active_signal_peers(root,sessions))
    requested=[]
    for package in plan['packages']:
        if not re.fullmatch(r'[0-9a-f]{20}',package['id']):
            raise ValueError('Invalid package identity')
        part=root/'independent-search/parts'/package['id']
        try:
            requested.extend(request_part_interruptions(part,root,sessions,update,
                    include_compile=include_compile,include_q3=include_q3,include_signal=include_signal,
                    include_audit=include_audit,signal_peers=signal_peers,preview=preview,preserve_signal_leaves=preserve_signal_leaves))
        except (OSError,ValueError,KeyError,TypeError,sqlite3.Error):
            continue  # A later local request can recheck the same exact evidence.
    return requested


VERDICTS=('MODEL_BOUND_MEETS_ADOPTED_THRESHOLD','MODEL_BOUND_EXCEEDS_ADOPTED_THRESHOLD','INCONCLUSIVE')


def signalled_verdict(worker, job, transfer):
    """(verdict, evidence versions) of a Q3 signalled only after its own complete verdict, else None.

    Only the worker's own attempt directory may hold the result: nothing was
    transferred or collected, and no STOP of any kind exists anywhere.
    """
    import os
    from trottertracks.rpe_q3_recovery import evidence_version
    if any(potential_scientific_evidence(p) or any((p/name).exists() for name in ('OUTCOME.json','API_RETURN.json'))
           for p in (job,transfer)):
        return None
    versions={worker:evidence_version(worker)}
    for current,dirs,files in os.walk(worker):
        dirs[:]=[d for d in dirs if d not in ('_dry_check','attempt-history')]
        if Path(current)!=worker or any(name=='STOP' or name.endswith('STOP.json') for name in files) or any(
                name in files for name in ('COLLECTED_OUTCOME.json','API_RETURN.json')):
            return None
    try:
        # Read verdict metadata only; exact numbers stay unconverted text.
        outcome=json.loads((worker/'OUTCOME.json').read_bytes(),parse_int=str)
    except (OSError,ValueError):
        return None
    if not isinstance(outcome,dict) or outcome.get('status') not in VERDICTS:
        return None
    for name in ('OUTCOME.json','PROCESS_RETURN.json',*(n for n in os.listdir(worker) if n.startswith('HCHAIN_RESULT'))):
        versions[worker/name]=evidence_version(worker/name)
    return dict(status=outcome['status'],attempt_dir=str(worker)),versions


def release_retry_plan(store, part, row, root, sessions, update, *, user_resume=False):
    """Build retirement plan solely from exact old receipts, not a new verdict."""
    worker,job,transfer,owner=owned_attempt(part,row,root,sessions)
    detail=row['detail']
    state=read(worker/'WORKER_STATE.json')
    proof=detail.get('pbs_attempt_exit') or {}
    interrupt=optional(worker/attempt_control.INTERRUPTED) or {}
    receipt=optional(worker/'PROCESS_RETURN.json')
    if (row['state']!='UNKNOWN' or row.get('completion_sha256') is not None
            or detail.get('reason')!='OPERATOR_PBS_ATTEMPT_STOP' or detail.get('resource_released') is not True
            or detail.get('collection_retry_pending')
            or state.get('state')!='UNKNOWN' or state.get('detail',{}).get('pbs_attempt_exit')!=proof
            or state['detail'].get('resource_released') is not True
            or proof.get('session_ended') is not True or proof.get('operator_stop') is not True
            or any(proof.get(k)!=v or interrupt.get(k)!=v for k,v in owner.items())
            or interrupt.get('action')!='SIGNAL_ADAPTER_GROUP'
            or not interrupted_signal(receipt, confirmed_operator_stop=True) or receipt.get('automatic_retry') is not False
            or optional(worker/RELEASE_RETRY)!=(None if user_resume else dict(owner=owner,release_update=update))
            or optional(worker/attempt_control.REQUEST)!=owner
            or retry_blocked_by_detail(detail,historical=True)):
        return None
    # Even a known release signal must not hide a result or a scientific STOP.
    # One exception (user decision 2026-12-10): a Q3 that finished its exact
    # deterministic evaluation just as the release signal arrived (H8: PR_DF
    # wrote OUTCOME at 569 s, then SIGTERM before exit) is recomputed. Its
    # verdict stays in the retained attempt and is named in the retry record.
    signalled = None if user_resume else signalled_verdict(worker,job,transfer)
    if signalled is None and any(potential_scientific_evidence(p,allow_attempt_stop=p==worker)
           or any((p/name).exists() for name in ('OUTCOME.json','API_RETURN.json'))
           for p in (worker,job,transfer)):
        return None
    versions={}
    if retry_blocked_by_saved_evidence((job,transfer) if signalled else (worker,job,transfer),
                                       historical=True,versions=versions):
        return None
    if signalled:
        versions.update(signalled[1])
    with store._connection() as db:
        count=db.execute("SELECT count(*) FROM events WHERE job_id=? AND event='Q3_TECHNICAL_REQUEUED'",
                         (row['job_id'],)).fetchone()[0]
    # Preserve actual operator stop/exit evidence; charge a started attempt.
    # This proof is distinct from automatic technical-failure classification.
    retry=dict(proof,reason=('USER_RESUME_ENDED_OPERATOR_STOP' if user_resume else 'PBS_RELEASE_HANDOFF_INTERRUPTED'),
               scientific_execution_started=True)
    if signalled:
        retry['signalled_after_verdict']=signalled[0]
    if not user_resume:retry['release_update']=update
    return row,retry,count,versions


def stopped_poller_receipts(stack, store, part, root, sessions, update):
    """Under OWNER.lock, bind an interrupted handoff to its quiescent local spool."""
    from trottertracks.rpe_pbs_pending_q3 import poller_exit, require, require_process_gone
    from trottertracks.rpe_q3_timing import stamp

    for name in ('FAST_DRIVER.lock', 'worker/WORKER.lock'):
        stream = stack.enter_context((part/name).open('rb'))
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    poller_exit(part, 'RELEASE_PENDING_Q3_HANDOFF', -9)
    binding = read(part/'worker/WORKER.lock')
    token = binding['allocation']
    allocation = root/'allocations'/token
    require(token in sessions.values() and binding['clock_id'] == stamp()['clock_id']
            and binding['pbs_job_id'] == read(allocation/'SESSION_START.json')['job_id']
            and read(allocation/'CONTROL.json')['transport_release_update'] == update
            and read(part/'STOP_REQUESTED.json')['release_update']['source'] == update['worker_source'],
            'Interrupted poller release differs')
    with store._connection() as db:
        active = list(db.execute("SELECT job_id FROM jobs INDEXED BY jobs_state_enqueue "
                                 "WHERE state IN ('ASSIGNED','STARTING','RUNNING','UNKNOWN','COMPLETED_PENDING_TRANSFER')"))
    receipts = {}
    for (jid,) in active:
        row = store.row(jid)
        worker, job, transfer, owner = owned_attempt(part, row, root, sessions)
        state = read(worker/'WORKER_STATE.json')
        detail = state['detail']
        proof = detail.get('pbs_attempt_exit') or {}
        require(owner['token'] == token and owner['clock_id'] == binding['clock_id']
                and row['host_id'] == 'local' and row['adopted_epoch'] is None and row['completion_sha256'] is None
                and (row['state'] == 'UNKNOWN' or row['state'] == 'RUNNING' and release_compile(row))
                and state['state'] == 'UNKNOWN' and detail.get('reason') == 'OPERATOR_PBS_ATTEMPT_STOP'
                and not detail.get('collection_retry_pending') and not row['detail'].get('collection_retry_pending')
                and detail.get('resource_released') is True and proof.get('session_ended') is True
                and proof.get('operator_stop') is True and all(proof.get(k) == v for k,v in owner.items()),
                'Interrupted poller has an unsettled attempt: '+jid)
        require_process_gone(owner['supervisor_pid'], owner.get('supervisor_start_ticks'),
                             'Attempt supervisor may still be alive: '+jid)
        if not release_compile(row):
            receipts[row['attempt_id']] = proof
    return receipts


def retry_release_prelaunch(store, part, row, root, sessions, update, round_spec, *, receipts=None):
    """update=None: a user STOP, which drains the same unlaunched Q3 attempts."""
    worker, job, transfer, owner = owned_attempt(part,row,root,sessions)
    allocation = root/'allocations'/owner['token']
    control = read(allocation/'CONTROL.json')
    if (control.get('stop') is not True or control.get('transport_release_update') != update
            or (update is None and 'transport_release_update' in control)
            or any((part/name).exists() for name in ('SEARCH_TERMINATION.json', 'STOP', 'STOP.json'))):
        return False
    observed = row
    if (receipts and row['attempt_id'] in receipts and 'pbs_attempt_exit' not in row['detail']
            and 'resource_released' not in row['detail']):
        # The last poll can lag behind the supervisor. Validate the immutable
        # receipt in memory, but compare-and-commit against the original row.
        observed = dict(row, detail=dict(row['detail'], resource_released=True,
                                         pbs_attempt_exit=receipts[row['attempt_id']]))
    proof = release_prelaunch_proof(worker,observed,allocation)
    if proof and update is None:
        proof = dict(proof, reason='USER_RESUME_STOP_BEFORE_Q3_LAUNCH')
    if not proof or any(potential_scientific_evidence(path,allow_attempt_stop=path==worker)
                        or any((path/name).exists() for name in ('OUTCOME.json','API_RETURN.json'))
                        for path in (worker,job,transfer)):
        return False
    versions = {}
    if retry_blocked_by_saved_evidence((worker,job,transfer),historical=True,versions=versions):
        return False
    with store._connection() as db:
        claim = db.execute("SELECT max(sequence) FROM events WHERE job_id=? AND event='ASSIGN'",
                           (row['job_id'],)).fetchone()[0]
        if claim is None or db.execute("SELECT 1 FROM events WHERE job_id=? AND sequence>? "
                                      "AND event IN ('RUNNING','COMPLETED_PENDING_TRANSFER','ACCEPT') LIMIT 1",
                                      (row['job_id'],claim)).fetchone():
            return False
        count = db.execute("SELECT count(*) FROM events WHERE job_id=? AND event='Q3_TECHNICAL_REQUEUED'",
                           (row['job_id'],)).fetchone()[0]
    return store.commit_technical_q3_retry((row,proof,count,versions),release_budget(round_spec,row),job)


def release_preparation_retry_plan(store, part, row, root, sessions, update, inventory, *, user_resume=False):
    signal = release_signal(row)
    if not (release_compile(row) or (signal or release_audit(row)) and not user_resume):
        return None
    worker,job,transfer,owner=owned_attempt(part,row,root,sessions)
    marker = optional(worker/RELEASE_RETRY)
    preserve_signal_leaves = signal and not user_resume and marker == release_marker(owner,update,True)
    if (not preserve_signal_leaves and marker!=(None if user_resume else release_marker(owner,update))
            or optional(worker/attempt_control.REQUEST)!=owner):
        return None
    with store._connection() as db:
        holds=list(ended_preparation_holds(part,db,inventory['sessions'],
                    retry_stopped_preparation={(row['job_id'],row['attempt_id'])},held_attempt=worker,
                    retry_release_signal=signal,retry_release_audit=release_audit(row),preserve_signal_leaves=preserve_signal_leaves))
        if not any(all(hold.get(k)==row[k] for k in attempt_control.IDENTITY) for hold in holds):
            return None
        count=db.execute("SELECT count(*) FROM events WHERE job_id=? AND event='PREPARATION_RELEASE_REQUEUED'",
                         (row['job_id'],)).fetchone()[0]
    versions={}
    if retry_blocked_by_saved_evidence((worker,job,transfer),historical=True,versions=versions):
        return None
    stage = row['request']['preparation']['stage'].upper()
    proof=dict(owner,reason=f'{"USER_RESUME" if user_resume else "PBS_RELEASE"}_{stage}_INTERRUPTED',
               scientific_execution_started=True)
    if not user_resume:proof['release_update']=update
    return row,proof,count,versions


def reconcile_interruptions(plan_path, sessions, update, inventory):
    """Only after all old sessions have exited normally; keep the original budget."""
    root,plan=context(plan_path,sessions,update)
    return reconcile_owned_interruptions(root,plan,sessions,update,inventory)


def reconcile_stopped_attempts(plan_path,sessions,inventory,*,retired=()):
    """Called only by the explicitly selected stopped-RUN keeper attachment."""
    on_compute_node()
    plan_path=Path(plan_path).resolve();plan=read(plan_path);root=plan_path.parent.parent
    hosts = set(plan_hosts(plan))
    if (plan_path!=root/'offline-plans'/(hashlib.sha256(encode(plan)).hexdigest()+'.json')
            or not set(retired) < hosts or set(sessions) != hosts - set(retired)
            or len(set(sessions.values()))!=len(sessions)):
        raise ValueError('Stopped resume plan/session identity differs')
    for host,token in sessions.items():
        if not re.fullmatch(r'[0-9a-f]{32}',token):
            raise ValueError('Invalid old session')
        control=read(root/'allocations'/token/'CONTROL.json')
        if control.get('stop') is not True or 'transport_release_update' in control:
            raise ValueError('Stopped resume requires user-stopped sessions')
    stop=optional(root/'independent-search/STOP_REQUESTED.json')
    if stop is not None and (stop.get('reason')!='USER_REQUESTED_STOP' or stop.get('sessions',sessions)!=sessions):
        raise ValueError('Stopped resume encountered a different or scientific STOP')
    return reconcile_owned_interruptions(root,plan,sessions,None,inventory,user_resume=True)


def marked_attempt_sessions(root,sessions,inventory,marker):
    """A release marker may outlive its original normal session."""
    token=marker['owner']['token']
    if token in sessions.values():
        return sessions,inventory
    if not re.fullmatch(r'[0-9a-f]{32}',token):
        raise ValueError('Invalid original release session')
    allocation=root/'allocations'/token
    if allocation.resolve()!=allocation:
        raise ValueError('Noncanonical original release session')
    start=read(allocation/'SESSION_START.json')
    end=read(allocation/'SESSION_END.json')
    if (end.get('reason')!='WORKER_EXIT' or end.get('returncode')!=0
            or marker['owner']['allocation_dir']!=str(allocation)
            or marker['owner']['pbs_job_id']!=start['job_id']):
        raise ValueError('Original release session has no normal end proof')
    key='released:'+token
    return (dict(sessions,**{key:token}),
            dict(inventory,sessions=dict(inventory['sessions'],**{key:dict(
                session=token,session_start=start,session_end=end)})))


def preparation_interruption_paths(part,row):
    prep=row['request'].get('preparation') or {}
    method=row['method']
    if (method not in ('PREPARATION:signal','PREPARATION:compile','PREPARATION:audit')
            or method != 'PREPARATION:'+str(prep.get('stage'))
            or row['request'].get('route',{}).get('kind') != 'preparation'
            or not (prep.get('provider')=='HCHAIN_SCOPED' and row['request'].get('method')=='HCHAIN'
                    or prep.get('provider')=='PF_SIGNALS' and method=='PREPARATION:signal')
            or not all(isinstance(row.get(k),str) and re.fullmatch(r'[A-Za-z0-9_-]+',row[k])
                       for k in ('job_id','attempt_id'))):
        raise ValueError('Unsupported interrupted preparation')
    jid,attempt=row['job_id'],row['attempt_id']
    paths=(part/'worker'/jid/attempt,part/'jobs'/method/jid,part/'distributed/transfers'/jid/attempt)
    if any(p.resolve()!=p for p in paths):
        raise ValueError('Noncanonical preparation attempt')
    return paths


def retry_interrupted_preparation(store,part,row,inventory,round_spec):
    """Reuse the ended-preparation classifier, then the ordinary charged transaction."""
    worker,job,transfer=preparation_interruption_paths(part,row)
    with (worker/'WORKER_PROCESS.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (worker/RELEASE_RETRY).exists() or (worker/attempt_control.REQUEST).exists():
            return False
        with store._connection() as db:
            holds=list(ended_preparation_holds(part,db,inventory['sessions'],
                legacy_pf=row['request']['preparation']['provider']=='PF_SIGNALS',
                held_attempt=worker,same_run_interrupted_only=True))
            count=db.execute("SELECT count(*) FROM events WHERE job_id=? AND event='PREPARATION_RELEASE_REQUEUED'",
                             (row['job_id'],)).fetchone()[0]
        if len(holds)!=1 or any(holds[0].get(k)!=row[k] for k in attempt_control.IDENTITY):
            return False
        versions={}
        if retry_blocked_by_saved_evidence((worker,job,transfer),versions=versions):
            return False
        proof=dict(row['detail']['pbs_attempt_exit'],reason='PBS_SAME_RUN_PREPARATION_INTERRUPTED',
                   exit_reason=holds[0]['reason'],scientific_execution_started=True)
        budget=round_spec['executor']['distributed']['preparation']['budgets'][row['request']['preparation']['stage']]
        return store.commit_interrupted_preparation_retry((row,proof,count,versions),budget,job)


# Bounds for an attempt that has lost its exit receipt. The old reservation
# and its writer must still be quiescent. A running compile is never cut here.
RESULTLESS_WAIT_SECONDS = {'signal': 2*3600, 'compile': 12*3600, 'audit': 4*3600, 'q3': 6*3600}
UNVERIFIABLE_PREPARATION = frozenset(('Pending handoff result hash differs', 'Pending handoff outcome differs'))


def retry_resultless_release(store, part, row, root, sessions, round_spec, handoff_failure=None):
    """Retire one ended old attempt through the existing ownership/charge transaction."""
    from trottertracks import rpe_local_audit_pilot as pressure
    from trottertracks.rpe_q3_coordinator import digest
    from trottertracks.rpe_q3_recovery import evidence_version
    from trottertracks.rpe_q3_worker import session_has_live_members
    from trottertracks.rpe_q3_timing import stamp

    request, detail = row['request'], row['detail']
    contract = row.get('contract') or {}
    is_preparation = row['method'].startswith('PREPARATION:')
    failed_handoff = handoff_failure or {}
    corrupt = is_preparation and (failed_handoff.get('reason') in UNVERIFIABLE_PREPARATION
                                  or failed_handoff.get('missing_receipt') is True)
    states = ('RUNNING', 'COMPLETED_PENDING_TRANSFER') if corrupt else ('STARTING', 'RUNNING', 'UNKNOWN')
    if (row['host_id'] != 'local' or row['state'] not in states or row['completion_sha256'] is not None
            or row['adopted_epoch'] is not None or not pressure.request_allows_pressure_stop(request, contract)
            or not pressure.request_allows_pressure_stop(request, contract.get('evaluation'))
            or retry_blocked_by_detail(detail) or detail.get('collection_retry_pending')):
        return False
    if is_preparation:
        spec = request.get('preparation') or {}
        stage = spec.get('stage')
        if spec.get('provider') != 'HCHAIN_SCOPED' or spec.get('dry_check_only'):
            return False
        worker, job, transfer = preparation_interruption_paths(part, row)
        budget = round_spec['executor']['distributed']['preparation']['budgets'][stage]
        event = 'PREPARATION_RELEASE_REQUEUED'
    else:
        if request.get('route', {}).get('kind') != 'hchain_scoped_q3':
            return False
        stage = 'q3'
        worker, job, transfer = locations(part, row)
        budget = release_budget(round_spec, row)
        event = 'Q3_TECHNICAL_REQUEUED'

    with (worker/'WORKER_PROCESS.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        owner = read(worker/attempt_control.OWNER)
        assignment = read(worker/'ASSIGNMENT.json')
        allocation = root/'allocations'/owner['token']
        start = read(allocation/'SESSION_START.json')
        pid = owner['supervisor_pid']
        if (owner['token'] not in sessions.values() or owner['allocation_dir'] != str(allocation)
                or type(pid) is not int or pid <= 0 or owner['pbs_job_id'] != start['job_id']
                or read(worker/'SUPERVISOR_STARTED.json').get('pid') != pid
                or any(owner.get(k) != row[k] or assignment.get(k) != row[k] for k in attempt_control.IDENTITY)
                or assignment.get('request') != request or read(job/'REQUEST.json') != request
                or digest(request) != row['request_sha256'] or (worker/RELEASE_RETRY).exists()
                or (worker/attempt_control.REQUEST).exists() or (worker/attempt_control.INTERRUPTED).exists()):
            return False
        if is_preparation and detail.get(pressure.ENDED) and detail.get('resource_released') is True:
            from rpe_pbs_settle_preparations import release_pressure_attempt
            # The same released-memory proof and charge as the named manual
            # entry, now invoked by the ordinary same-RUN drain.
            if not (session_has_live_members(pid) or attempt_control.detached_child_remains(owner, wait=False)):
                def recheck():
                    if (root/'independent-search/STOP_REQUESTED.json').exists():
                        raise ValueError('Permanent RUN STOP')
                return release_pressure_attempt(store,row,job,worker,transfer,assignment,
                    read(worker/'WORKER_PROFILE.json'),owner,budget,execute=True,recheck=recheck) == 'RELEASED_WITHOUT_RESULT'
            return False
        ended = attempt_control.keeper_session_exit_evidence(worker, owner)
        if ended is None:
            # No durable exit receipt. Require the original clock and check
            # for survivors while holding the exact attempt lock.
            now = stamp()
            age = now['epoch'] - (row['started_epoch'] or row['assigned_epoch'] or now['epoch'])
            if (owner['clock_id'] != now['clock_id'] or age < RESULTLESS_WAIT_SECONDS[stage]
                    or session_has_live_members(pid) or attempt_control.detached_child_remains(owner, wait=False)):
                return False
        versions = {}
        paths = (worker, job, transfer)
        if retry_blocked_by_saved_evidence(paths, versions=versions):
            return False
        if any(potential_scientific_evidence(path) for path in paths):
            return False
        if not corrupt:
            for path in paths:
                outcome = optional(path/'OUTCOME.json')
                if outcome and outcome.get('status') not in ('UNKNOWN', 'PREPARATION_FAILED'):
                    return False
            saved = optional(worker/'PROCESS_RETURN.json')
            if saved and saved.get('returncode') == 0 and saved.get('signal') is None:
                return False  # clean return may still be collectable
        if (job/'OUTCOME.json').exists():
            return False  # never replace a published result
        with store._connection() as db:
            count = db.execute("SELECT count(*) FROM events WHERE job_id=? AND event=?", (row['job_id'],event)).fetchone()[0]
        if count:
            return False  # the exact original item gets at most one extra attempt here
        proof = dict(owner, reason='PBS_UNVERIFIABLE_PREPARATION' if corrupt else 'PBS_RESULTLESS_RELEASE',
                     terminal_status='RESULTLESS', confirmation='KEEPER_SESSION_END' if ended else 'DEADLINE_AND_NO_WRITER',
                     scientific_execution_started=True)
        if corrupt:
            proof['handoff_failure'] = failed_handoff['reason']
        return store.commit_resultless_release_retry((row,proof,count,versions),budget,job,event=event)


def reconciliation_needed(inventory):
    return inventory.get('status')=='HOLD' or any(
        package.get('technical_preparation_holds') for package in inventory.get('packages',{}).values())


def reconcile_scheduler_q3(store, part, row, root, sessions, ended_sessions):
    """Record an exact old allocation exit in the existing queue for retry on Resume."""
    from trottertracks.rpe_q3_worker import save_state

    if (row['state'] not in ('STARTING','RUNNING','UNKNOWN') or row.get('completion_sha256')
            or row['method'].startswith('PREPARATION:') or row['detail'].get('collection_retry_pending')
            or row['detail'].get('prior_partition_reuse') or retry_blocked_by_detail(row['detail'])):
        return False
    worker, job, transfer, owner = owned_attempt(part,row,root,sessions)
    if owner['token'] not in ended_sessions:
        return False
    with (worker/'WORKER_PROCESS.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state = read(worker/'WORKER_STATE.json')
        if (state['state'] not in ('STARTING','RUNNING','UNKNOWN')
                or retry_blocked_by_detail(state.get('detail'))
                or (state.get('detail') or {}).get('collection_retry_pending')
                or any(potential_scientific_evidence(path)
                       or any((path/name).exists() for name in ('OUTCOME.json','API_RETURN.json'))
                       for path in (worker,job,transfer))):
            return False
        assignment = read(worker/'ASSIGNMENT.json')
        proof = scheduler_attempt_exit(root/'allocations'/owner['token'], worker, assignment)
        if not proof or proof['scheduler_allocation_end'] != ended_sessions[owner['token']]:
            return False
        retry = worker_exit(worker,assignment,ended=True,pbs_proof=proof)
        if not retry or retry['reason'] != 'PBS_PHYSICAL_ALLOCATION_ENDED':
            return False
        # The queue's RUNNING state independently proves the adapter started.
        if row['state']=='RUNNING' or state['state']=='RUNNING':
            retry['scientific_execution_started'] = True
        detail = dict(reason=retry['reason'], automatic_retry=False, resource_released=True,
                      pbs_attempt_exit=proof, technical_q3_exit=retry)
        save_state(worker,'UNKNOWN',**dict(state['detail'],**detail))
        store.update(row['host_id'],row['job_id'],row['attempt_id'],'UNKNOWN',dict(row['detail'],**detail))
        return True


def record_detached_signal_exit(store, part, row, root, sessions, update):
    """Collect the stop receipt when the old polling worker already exited.

    The same exact proof applies to a released compile: its keeper can end
    right after the adapter stop, before the queue row leaves RUNNING
    (H6 release drain, 2026-12-12: five compiles stayed RUNNING after a
    normal WORKER_EXIT and held the final inventory).
    """
    from trottertracks.rpe_q3_worker import save_state

    signal = release_signal(row)
    if row['state'] != 'RUNNING' or not (signal or release_compile(row) or release_audit(row)) or update is None:
        return row
    worker, job, transfer, owner = owned_attempt(part,row,root,sessions)
    if (optional(worker/RELEASE_RETRY) != release_marker(owner,update,signal)
            or optional(worker/attempt_control.REQUEST) != owner
            or row.get('completion_sha256') is not None
            or retry_blocked_by_detail(row['detail'],historical=True)):
        return row
    state = read(worker/'WORKER_STATE.json')
    stop = optional(worker/attempt_control.INTERRUPTED) or {}
    receipt = optional(worker/'PROCESS_RETURN.json')
    if (state.get('state') != 'UNKNOWN' or state.get('detail',{}).get('reason') != 'OPERATOR_PBS_ATTEMPT_STOP'
            or stop.get('action') != 'SIGNAL_ADAPTER_GROUP' or any(stop.get(k) != v for k,v in owner.items())
            or not interrupted_signal(receipt,confirmed_operator_stop=True) or receipt.get('automatic_retry') is not False
            or any(potential_scientific_evidence(path,allow_attempt_stop=path==worker)
                   or any((path/name).exists() for name in ('OUTCOME.json','PREPARATION_RECEIPT.json'))
                   for path in (worker,job,transfer))):
        return row
    proof = attempt_control.keeper_session_exit_evidence(worker,owner)
    if not proof or proof.get('session_ended') is not True or proof.get('operator_stop') is not True:
        return row
    detail = dict(state['detail'],automatic_retry=False,resource_released=True,pbs_attempt_exit=proof)
    save_state(worker,'UNKNOWN',**detail)
    store.update(row['host_id'],row['job_id'],row['attempt_id'],'UNKNOWN',dict(row['detail'],**detail))
    return store.row(row['job_id'])


def requeue_stopped_memory_preparation(store, part, row, root, sessions, round_spec):
    """Requeue a preparation the memory pilot ended during a stopped session.

    A user STOP or release drain can withhold the old controller's live requeue, so the attempt
    stays UNKNOWN. Apply the controller's own evidence check and queue
    transaction here, bound to the ended session that owned the attempt: it
    must be one of the selected previous sessions with a normal WORKER_EXIT 0
    end, and the attempt's owner must name that session's job and allocation.
    """
    from trottertracks.rpe_q3_recovery import (read as read_attempt_evidence,
        released_memory_preparation, released_memory_preparation_evidence)

    if not released_memory_preparation(row):
        return False
    stage = row['request']['preparation']['stage']
    if round_spec['executor']['distributed']['preparation']['budgets'].get(stage) != 'UNLIMITED':
        return False  # the live requeue keeps the same fixed retry contract
    jid, attempt = row['job_id'], row['attempt_id']
    if not all(isinstance(x, str) and re.fullmatch(r'[A-Za-z0-9_-]+', x) for x in (jid, attempt)):
        return False
    worker, job, transfer = (part/'worker'/jid/attempt, part/'jobs'/row['method']/jid,
                             part/'distributed/transfers'/jid/attempt)
    owner = read_attempt_evidence(worker/attempt_control.OWNER) or {}
    token = owner.get('token')
    if not isinstance(token, str) or token not in sessions.values():
        return False
    allocation = root/'allocations'/token
    start = read_attempt_evidence(allocation/'SESSION_START.json') or {}
    end = read_attempt_evidence(allocation/'SESSION_END.json') or {}
    returncode = end.get('returncode')
    if (end.get('reason') != 'WORKER_EXIT' or type(returncode) is not int or returncode != 0
            or not start.get('job_id') or owner.get('pbs_job_id') != start.get('job_id')
            or owner.get('allocation_dir') != str(allocation)):
        return False
    binding = dict(job_id=start['job_id'], allocation_dir=str(allocation))
    with (worker/'WORKER_PROCESS.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verified = released_memory_preparation_evidence(row, worker, job, transfer, profile=None, binding=binding)
        if verified is None:
            return False
        proof, versions = verified
        return store.requeue_live_memory_task(row, proof, versions, 'UNLIMITED', job,
                                              event='PREPARATION_RELEASE_REQUEUED')


def reconcile_owned_interruptions(root,plan,sessions,update,inventory,*,user_resume=False):
    if (inventory.get('namespace')!=root.name or set(inventory['sessions'])!=set(sessions)
            or inventory.get('plan_sha256')!=hashlib.sha256(encode(plan)).hexdigest()
            or set(inventory['packages'])!={p['id'] for p in plan['packages']}):
        raise ValueError('Release interruption still has a live session')
    ended_sessions = {}
    from rpe_pbs_file_assignment import retired_hosts
    retired = retired_hosts(update, plan) if update is not None else set()
    for host, row in inventory['sessions'].items():
        token = sessions[host]
        directory = root/'allocations'/token
        end = optional(directory/'SESSION_END.json')
        if (host in retired and row.get('session')==token and end==row.get('session_end')
                and row.get('detached_before_start') and (end or {}).get('reason')=='DETACHED_BEFORE_START'):
            continue  # a retired host's successor that never attached
        if row.get('session')==token and end==row.get('session_end'):
            if end and (release_drain_end(end) if update is not None
                        else end.get('reason')=='WORKER_EXIT' and end.get('returncode')==0):
                continue
            if user_resume and end is None:
                proof = optional(directory/'ALLOCATION_END.json')
                start = read(directory/'SESSION_START.json')
                binding = read(directory/'PILOT.json')
                if (proof==row.get('allocation_end') and binding.get('managed_host')==host
                        and matches_scheduler_end(proof,token,binding.get('token'),start.get('job_id'))):
                    ended_sessions[token] = proof
                    continue
        raise ValueError('Release interruption still has a live session')
    restored=[]
    for package in plan['packages']:
        record=inventory['packages'][package['id']]
        unresolved=list(record['unresolved'])
        # Previously these known, ended preparations were left for a
        # different RUN to regenerate. The same-RUN successor needs to
        # retire a proved technical interruption in the original queue.
        unresolved.extend(record.get('technical_preparation_holds',()))
        if not unresolved:
            continue
        part=root/'independent-search/parts'/package['id']
        if (optional(part/'STOP_REQUESTED.json') or {}).get('reason')!='PBS_BLOCK_HANDOFF':
            continue
        with (part/'OWNER.lock').open('rb') as lock, ExitStack() as stack:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not user_resume and (root/'independent-search/STOP_REQUESTED.json').exists():
                raise ValueError('Permanent RUN STOP')
            store=JobStore(part/'distributed/QUEUE.sqlite3')
            round_spec=read(part/'ROUND.json')
            failed_handoffs = {item['job_id']:item for item in record.get('pending_q3_handoff_holds', ())}
            poller = optional(part/'distributed/LOCAL_WORKER_EXIT.json') or {}
            receipts = None
            if (update and update.get('handoff_completed_q3') is True
                    and poller.get('reason') == 'RELEASE_PENDING_Q3_HANDOFF' and poller.get('returncode') != 0):
                receipts = stopped_poller_receipts(stack, store, part, root, sessions, update)
            rollover = (poller or {}).get('reason') == 'CONTROLLER_ROLLOVER'
            for entry in unresolved:
                if rollover and entry['job_id'] in failed_handoffs:
                    # No poller remained to write the release receipt. Only
                    # ended settlement or a verified delivery can resolve it.
                    continue
                row=store.row(entry['job_id'])
                if row is None or any(row[k]!=entry[k] for k in ('method','state',*attempt_control.IDENTITY)):
                    continue
                try:
                    if ((user_resume or (update or {}).get('handoff_completed_preparations') is True)
                            and requeue_stopped_memory_preparation(store,part,row,root,sessions,round_spec)):
                        restored.append(dict(package=package['id'],**{k:row[k] for k in attempt_control.IDENTITY}))
                        continue
                    if ended_sessions and reconcile_scheduler_q3(store,part,row,root,sessions,ended_sessions):
                        restored.append(dict(package=package['id'],**{k:row[k] for k in attempt_control.IDENTITY}))
                        continue
                    if (failed_handoffs.get(row['job_id']) or {}).get('missing_receipt'):
                        from trottertracks.rpe_q3_worker import safe_id
                        worker = part/'worker'/safe_id(row['job_id'])/safe_id(row['attempt_id'])
                        if (optional(worker/'WORKER_STATE.json') or {}).get('state') == 'COMPLETED_PENDING_TRANSFER':
                            continue  # A missing marker alone does not justify a retry.
                    if update and update.get('handoff_completed_preparations') is True:
                        try:
                            retried = retry_resultless_release(store,part,row,root,sessions,round_spec,
                                                               failed_handoffs.get(row['job_id']))
                        except (OSError, ValueError, KeyError, TypeError):
                            retried = False  # fall through to the established exact recoveries
                        if retried:
                            restored.append(dict(package=package['id'],**{k:row[k] for k in attempt_control.IDENTITY}))
                            continue
                    if row['method'].startswith('PREPARATION:'):
                        if (row['detail'].get('pbs_attempt_exit') or {}).get('operator_stop') is False:
                            if retry_interrupted_preparation(store,part,row,inventory,round_spec):
                                restored.append(dict(package=package['id'],**{k:row[k] for k in attempt_control.IDENTITY}))
                            continue
                        if not (release_compile(row) or release_signal(row) or release_audit(row)):
                            continue
                    worker,job,_=locations(part,row)
                    with (worker/'WORKER_PROCESS.lock').open('rb') as owner_lock:
                        fcntl.flock(owner_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        # The original release-only marker belongs to this
                        # exact attempt, not to the latest transport update.
                        # A failed drain/reissued update or explicit user
                        # resume must not strand an already ended attempt.
                        # The existing owner, exit, no-evidence and budget
                        # checks below still apply; no ordinary STOP is
                        # converted to a release interruption.
                        marker=optional(worker/RELEASE_RETRY)
                        if marker is not None:
                            original_update=marker['release_update']
                            validate_release_update(original_update)
                            attempt_user_resume=False
                            attempt_sessions,attempt_inventory=marked_attempt_sessions(root,sessions,inventory,marker)
                        elif user_resume:
                            # A user STOP also leaves phased Q3 attempts that
                            # never launched their adapter. Retire the same
                            # exact unlaunched proof as a release drain; it is
                            # not charged. Signaled attempts are handled below.
                            if (not row['method'].startswith('PREPARATION:')
                                    and retry_release_prelaunch(store,part,row,root,sessions,None,round_spec)):
                                restored.append(dict(package=package['id'],
                                                     **{k:row[k] for k in attempt_control.IDENTITY}))
                                continue
                            original_update=None
                            attempt_user_resume=True
                            attempt_sessions,attempt_inventory=sessions,inventory
                        else:
                            if (not row['method'].startswith('PREPARATION:')
                                    and retry_release_prelaunch(store,part,row,root,sessions,update,round_spec,
                                                                receipts=receipts)):
                                restored.append(dict(package=package['id'],
                                                     **{k:row[k] for k in attempt_control.IDENTITY}))
                            continue
                        if row['method'].startswith('PREPARATION:'):
                            row=record_detached_signal_exit(store,part,row,root,attempt_sessions,original_update)
                            retry=release_preparation_retry_plan(store,part,row,root,attempt_sessions,original_update,
                                attempt_inventory,user_resume=attempt_user_resume)
                            commit=(store.commit_release_signal_retry if release_signal(row)
                                    else store.commit_release_audit_retry if release_audit(row)
                                    else store.commit_stopped_compile_retry if attempt_user_resume
                                    else store.commit_release_compile_retry)
                        else:
                            retry=release_retry_plan(store,part,row,root,attempt_sessions,original_update,
                                                     user_resume=attempt_user_resume)
                            commit=store.commit_technical_q3_retry
                        if retry and commit(retry,release_budget(round_spec,row),job):
                            restored.append(dict(package=package['id'],**{k:row[k] for k in attempt_control.IDENTITY}))
                except (OSError,ValueError,KeyError,TypeError):
                    continue
    return restored


def run(plan_path,sessions,update,*,wait_seconds=600):
    if release_q3_grace(update) is not None or update.get('compile_drain_grace_seconds') is not None:
        # The normal entry owns the explicit grace and the reconciliation.
        return dict(inventory=drain_and_inventory(plan_path,sessions,update,wait_seconds=wait_seconds),
                    mode='FAST_RELEASE_DRAIN')
    request_release_drain(plan_path,sessions,update)
    # The current child receives the internal STOP asynchronously. Give
    # that normal path a brief opportunity to write it, never interrupt
    # a package which has not acknowledged handoff.
    deadline=time.monotonic()+min(15,wait_seconds)
    requested=[]
    while True:
        requested=request_interruptions(plan_path,sessions,update)
        if requested or time.monotonic()>=deadline:
            break
        time.sleep(min(2,max(0,deadline-time.monotonic())))
    inventory=drain_and_inventory(plan_path,sessions,update,wait_seconds=wait_seconds)
    restored=[]
    if reconciliation_needed(inventory):
        restored=reconcile_interruptions(plan_path,sessions,update,inventory)
        if restored:
            inventory=ended_inventory(plan_path,sessions)
    return dict(inventory=inventory,requested=requested,restored=restored)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan',type=Path)
    parser.add_argument('--session',action='append',required=True)
    parser.add_argument('--release-file',type=Path,required=True)
    parser.add_argument('--wait-seconds',type=float,default=600)
    parser.add_argument('--include-compile',action='store_true',help='Explicitly include HCHAIN_SCOPED compile during this same-RUN release drain')
    parser.add_argument('--audit-only',action='store_true',help='Explicitly select only unfinished HCHAIN_SCOPED audits during release')
    parser.add_argument('--signal-only',action='store_true',help='Select only HCHAIN_SCOPED signals during a release drain')
    parser.add_argument('--preserve-signal-leaves',action='store_true',
                        help='With explicit signal selection, permit an incomplete batch to stop and retain its files')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--request-only',action='store_true',help='Interrupt eligible attempts during an already requested version drain')
    mode.add_argument('--preview',action='store_true',help='Check which signals or audits can be interrupted without requesting STOP')
    mode.add_argument('--reconcile-only',action='store_true',help='Reconcile only after all old sessions ended')
    args=parser.parse_args()
    sessions=dict(s.split('=',1) for s in args.session)
    if len(sessions)!=len(args.session):
        parser.error('Repeated session host')
    if args.include_compile and not args.request_only:
        parser.error('--include-compile applies to an already requested release drain')
    if args.audit_only and (args.include_compile or args.signal_only or not (args.request_only or args.preview)):
        parser.error('Audit selection requires --request-only or --preview and no other stages')
    if args.signal_only and not (args.request_only or args.preview) or args.preview and not (args.signal_only or args.audit_only):
        parser.error('Signal selection requires --request-only or --preview')
    if args.signal_only and args.include_compile:
        parser.error('Select either signal-only or include-compile')
    if args.preserve_signal_leaves and not args.signal_only:
        parser.error('Preserving incomplete signal batches requires explicit --signal-only selection')
    update=read(args.release_file)
    if args.request_only or args.preview:
        result=dict(preview=args.preview,requested=request_interruptions(args.plan,sessions,update,
            include_compile=args.include_compile,include_q3=not (args.signal_only or args.audit_only), include_audit=args.audit_only,
            include_signal=args.signal_only,preview=args.preview,preserve_signal_leaves=args.preserve_signal_leaves))
    elif args.reconcile_only:
        inventory=ended_inventory(args.plan,sessions)
        restored=reconcile_interruptions(args.plan,sessions,update,inventory) if reconciliation_needed(inventory) else []
        if restored:
            inventory=ended_inventory(args.plan,sessions)
        result=dict(inventory=inventory,restored=restored)
    else:
        result=run(args.plan,sessions,update,wait_seconds=args.wait_seconds)
    print(json.dumps(result))


if __name__=='__main__':
    main()
