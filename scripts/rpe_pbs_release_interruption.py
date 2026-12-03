#!/usr/bin/env python3
"""Explicit release-only Q3 interruption and exact same-RUN replay.

Use the existing attempt supervisor even with an older worker. A permanent
attempt STOP, scientific verdict, or missing exit evidence is never replayed.
All actions are within the assigned compute reservation.
"""
import argparse
from contextlib import closing
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
import time

if '__file__' in globals():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))

from rpe_pbs_file_assignment import (read, encode, exact_file, on_compute_node,
    plan_hosts, request_release_drain, ended_inventory, drain_and_inventory,
    validate_release_update)
from trottertracks import rpe_pbs_attempt_control as attempt_control
from trottertracks.rpe_q3_recovery import (potential_scientific_evidence, interrupted_signal,
    retry_blocked_by_detail, retry_blocked_by_saved_evidence)
from trottertracks.rpe_q3_store import JobStore, digest
from trottertracks.rpe_q3_timing import stamp

RELEASE_RETRY = 'PBS_RELEASE_HANDOFF_RETRY.json'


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
    if (plan_path != root/'offline-plans'/(hashlib.sha256(encode(plan)).hexdigest()+'.json')
            or set(sessions) != set(plan_hosts(plan)) or len(set(sessions.values())) != len(sessions)
            or (root/'independent-search/STOP_REQUESTED.json').exists()):
        raise ValueError('Release interruption requires the same fixed RUN and no permanent STOP')
    for token in sessions.values():
        if not re.fullmatch(r'[0-9a-f]{32}',token):
            raise ValueError('Invalid old session')
        control = read(root/'allocations'/token/'CONTROL.json')
        if control.get('stop') is not True or control.get('transport_release_update') != update:
            raise ValueError('Not an explicit current version drain')
    return root, plan


def locations(part, row):
    if not all(isinstance(row.get(key),str) and re.fullmatch(r'[A-Za-z0-9_-]+',row[key])
               for key in ('job_id','attempt_id','method')) or row['method'].startswith('PREPARATION:'):
        raise ValueError('Only exact Q3 attempts may be interrupted')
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
            or row['request'].get('route',{}).get('kind') == 'preparation'):
        raise ValueError('Attempt ownership differs from the fixed queue')
    start = read(root/'allocations'/owner['token']/'SESSION_START.json')
    if owner['pbs_job_id'] != start['job_id']:
        raise ValueError('Attempt is not owned by the old reservation')
    return worker, job, transfer, owner


def publish_request(worker, owner, update):
    """Only the creator of a new STOP can identify it as release-only.

    A crash between publication and the marker leaves a permanent STOP,
    never a guessed permission to replay.
    """
    request = worker/attempt_control.REQUEST
    mark = worker/RELEASE_RETRY
    value = dict(owner=owner, release_update=update)
    if request.exists():
        return optional(mark) == value and read(request) == owner
    with tempfile.NamedTemporaryFile(dir=worker, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(encode(owner))
        stream.flush()
        os.fsync(stream.fileno())
    try:
        try:
            os.link(temp,request)
        except FileExistsError:
            return False
        exact_file(mark,encode(value))
        return True
    finally:
        temp.unlink(missing_ok=True)


def live_supervisor(worker, owner):
    pid = owner['supervisor_pid']
    try:
        path = Path('/proc')/str(pid)
        return (owner['pbs_job_id'] == os.environ.get('PBS_JOBID')
                and owner['clock_id'] == stamp()['clock_id']
                and path.stat().st_uid == os.getuid() and os.getsid(pid) == pid
                and str(worker).encode() in (path/'cmdline').read_bytes())
    except (OSError,ProcessLookupError):
        return False


def request_interruptions(plan_path, sessions, update):
    """After normal drain, request only remaining owned Q3s on this node."""
    root,plan = context(plan_path,sessions,update)
    requested=[]
    for package in plan['packages']:
        if not re.fullmatch(r'[0-9a-f]{20}',package['id']):
            raise ValueError('Invalid package identity')
        part = root/'independent-search/parts'/package['id']
        stop = optional(part/'STOP_REQUESTED.json')
        if not stop or stop.get('reason') != 'PBS_BLOCK_HANDOFF':
            continue
        queue = part/'distributed/QUEUE.sqlite3'
        if not queue.is_file():
            continue
        limits = read(part/'ROUND.json')['max_new_q3_per_method']
        with closing(sqlite3.connect(queue.as_uri()+'?mode=ro',uri=True)) as db:
            db.row_factory=sqlite3.Row
            counts={}
            for raw in db.execute("SELECT * FROM jobs WHERE state='RUNNING' AND method NOT LIKE 'PREPARATION:%'"):
                row=JobStore._decoded(raw)
                try:
                    worker,job,transfer,owner=owned_attempt(part,row,root,sessions)
                    if not live_supervisor(worker,owner):
                        continue
                    limit=limits[row['method']]
                    if limit != 'UNLIMITED' and (type(limit) is not int or
                            JobStore._counts(db,row['method'])+counts.get(row['method'],0)+1>limit):
                        continue
                    state=read(worker/'WORKER_STATE.json')
                    if (state['state']!='RUNNING' or (worker/'PROCESS_RETURN.json').exists()
                            or any(potential_scientific_evidence(p,allow_attempt_stop=p==worker)
                                   or any((p/name).exists() for name in ('OUTCOME.json','API_RETURN.json'))
                                   for p in (worker,job,transfer))
                            or retry_blocked_by_detail(row['detail'],historical=True)):
                        continue
                    if ((root/'independent-search/STOP_REQUESTED.json').exists()
                            or (optional(part/'STOP_REQUESTED.json') or {}).get('reason') != 'PBS_BLOCK_HANDOFF'
                            or read(root/'allocations'/owner['token']/'CONTROL.json').get('transport_release_update') != update
                            or not publish_request(worker,owner,update)):
                        continue
                    counts[row['method']]=counts.get(row['method'],0)+1
                    requested.append(dict(package=package['id'],**{k:row[k] for k in attempt_control.IDENTITY}))
                except (OSError,ValueError,KeyError,TypeError):
                    continue
    return requested


def release_retry_plan(store, part, row, root, sessions, update):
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
            or not interrupted_signal(receipt) or receipt.get('automatic_retry') is not False
            or optional(worker/RELEASE_RETRY)!=dict(owner=owner,release_update=update)
            or optional(worker/attempt_control.REQUEST)!=owner
            or retry_blocked_by_detail(detail,historical=True)):
        return None
    # Even a known release signal must not hide a result or a scientific STOP.
    if any(potential_scientific_evidence(p,allow_attempt_stop=p==worker)
           or any((p/name).exists() for name in ('OUTCOME.json','API_RETURN.json'))
           for p in (worker,job,transfer)):
        return None
    versions={}
    if retry_blocked_by_saved_evidence((worker,job,transfer),historical=True,versions=versions):
        return None
    with store._connection() as db:
        count=db.execute("SELECT count(*) FROM events WHERE job_id=? AND event='Q3_TECHNICAL_REQUEUED'",
                         (row['job_id'],)).fetchone()[0]
    # Preserve actual operator stop/exit evidence; charge a started attempt.
    # This proof is distinct from automatic technical-failure classification.
    retry=dict(proof,reason='PBS_RELEASE_HANDOFF_INTERRUPTED',scientific_execution_started=True,
               release_update=update)
    return row,retry,count,versions


def reconcile_interruptions(plan_path, sessions, update, inventory):
    """Only after all old sessions have exited normally; keep the original budget."""
    root,plan=context(plan_path,sessions,update)
    if (inventory.get('namespace')!=root.name or set(inventory['sessions'])!=set(sessions)
            or inventory.get('plan_sha256')!=hashlib.sha256(encode(plan)).hexdigest()
            or set(inventory['packages'])!={p['id'] for p in plan['packages']}
            or any(r.get('session')!=sessions[h] or (r.get('session_end') or {}).get('reason')!='WORKER_EXIT'
                   or r['session_end'].get('returncode')!=0
                   or optional(root/'allocations'/sessions[h]/'SESSION_END.json')!=r['session_end']
                   for h,r in inventory['sessions'].items())):
        raise ValueError('Release interruption still has a live session')
    restored=[]
    for package in plan['packages']:
        unresolved=inventory['packages'][package['id']]['unresolved']
        if not unresolved:
            continue
        part=root/'independent-search/parts'/package['id']
        if (optional(part/'STOP_REQUESTED.json') or {}).get('reason')!='PBS_BLOCK_HANDOFF':
            continue
        with (part/'OWNER.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if (root/'independent-search/STOP_REQUESTED.json').exists():
                raise ValueError('Permanent RUN STOP')
            store=JobStore(part/'distributed/QUEUE.sqlite3')
            limits=read(part/'ROUND.json')['max_new_q3_per_method']
            for entry in unresolved:
                if entry['method'].startswith('PREPARATION:'):
                    continue
                row=store.row(entry['job_id'])
                if row is None or any(row[k]!=entry[k] for k in ('method','state',*attempt_control.IDENTITY)):
                    continue
                try:
                    worker,job,_=locations(part,row)
                    if not (worker/RELEASE_RETRY).is_file():
                        continue
                    with (worker/'WORKER_PROCESS.lock').open('rb') as owner_lock:
                        fcntl.flock(owner_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        retry=release_retry_plan(store,part,row,root,sessions,update)
                        if retry and store.commit_technical_q3_retry(retry,limits[row['method']],job):
                            restored.append(dict(package=package['id'],**{k:row[k] for k in attempt_control.IDENTITY}))
                except (OSError,ValueError,KeyError,TypeError):
                    continue
    return restored


def run(plan_path,sessions,update,*,wait_seconds=600):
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
    if inventory['status']=='HOLD':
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
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--request-only',action='store_true',help='Interrupt Q3 during an already requested version drain')
    mode.add_argument('--reconcile-only',action='store_true',help='Reconcile only after all old sessions ended')
    args=parser.parse_args()
    sessions=dict(s.split('=',1) for s in args.session)
    if len(sessions)!=len(args.session):
        parser.error('Repeated session host')
    update=read(args.release_file)
    if args.request_only:
        result=dict(requested=request_interruptions(args.plan,sessions,update))
    elif args.reconcile_only:
        inventory=ended_inventory(args.plan,sessions)
        restored=reconcile_interruptions(args.plan,sessions,update,inventory) if inventory['status']=='HOLD' else []
        if restored:
            inventory=ended_inventory(args.plan,sessions)
        result=dict(inventory=inventory,restored=restored)
    else:
        result=run(args.plan,sessions,update,wait_seconds=args.wait_seconds)
    print(json.dumps(result))


if __name__=='__main__':
    main()
