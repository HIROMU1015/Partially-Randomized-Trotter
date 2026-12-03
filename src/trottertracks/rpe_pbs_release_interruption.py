"""Local attempt interruption for an explicitly authorized release drain.

Shared by the allocation's parent worker and the finite compute-side entry.
The scientific supervisor remains the only authority that signals its adapter.
"""
from contextlib import closing
import fcntl
import os
from pathlib import Path
import re
import sqlite3

from . import rpe_pbs_attempt_control as attempt_control
from .rpe_q3_worker import atomic, read
from .rpe_q3_recovery import potential_scientific_evidence, retry_blocked_by_detail
from .rpe_q3_store import JobStore, digest
from .rpe_q3_timing import stamp

RELEASE_RETRY = 'PBS_RELEASE_HANDOFF_RETRY.json'
FAST_IDLE_GRACE_SECONDS = 15


def optional(path):
    try:
        return read(path)
    except FileNotFoundError:
        return None


def release_compile(row):
    request = row.get('request') or {}
    prep = request.get('preparation') or {}
    return (row.get('method') == 'PREPARATION:compile' and request.get('method') == 'HCHAIN'
            and request.get('route',{}).get('kind') == 'preparation'
            and prep.get('provider') == 'HCHAIN_SCOPED' and prep.get('stage') == 'compile')


def compile_outputs_absent(row, worker):
    outputs = row['request']['preparation'].get('outputs')
    return (isinstance(outputs,list) and bool(outputs) and all(
        isinstance(name,str) and bool(name) and not Path(name).is_absolute()
        and '..' not in Path(name).parts and not (worker/name).exists() for name in outputs))


def release_budget(round_spec, row):
    if release_compile(row):
        return round_spec['executor']['distributed']['preparation']['budgets']['compile']
    return round_spec['max_new_q3_per_method'][row['method']]


def locations(part, row):
    if (not all(isinstance(row.get(key),str) and re.fullmatch(r'[A-Za-z0-9_-]+',row[key])
                for key in ('job_id','attempt_id'))
            or not (release_compile(row) or (isinstance(row.get('method'),str)
                and re.fullmatch(r'[A-Za-z0-9_-]+',row['method'])))):
        raise ValueError('Only exact Q3 or HCHAIN_SCOPED compile attempts may be interrupted')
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
            or row['request'].get('route',{}).get('kind') == 'preparation' and not release_compile(row)):
        raise ValueError('Attempt ownership differs from the fixed queue')
    start = read(root/'allocations'/owner['token']/'SESSION_START.json')
    if owner['pbs_job_id'] != start['job_id']:
        raise ValueError('Attempt is not owned by the old reservation')
    return worker, job, transfer, owner


def publish_request(worker, owner, update):
    """Only a newly published STOP may be identified as release-only."""
    request = worker/attempt_control.REQUEST
    mark = worker/RELEASE_RETRY
    value = dict(owner=owner, release_update=update)
    if request.exists():
        return optional(mark) == value and read(request) == owner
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
    return True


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


def request_part_interruptions(part, root, sessions, update, *, include_compile=False, include_q3=True):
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
    queue=part/'distributed/QUEUE.sqlite3'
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
            rows=[JobStore._decoded(row) for row in db.execute(
                "SELECT * FROM jobs WHERE state IN ('RUNNING','UNKNOWN') AND "
                "(method NOT LIKE 'PREPARATION:%' OR method='PREPARATION:compile')")]
            rows=[r for r in rows if (include_compile and release_compile(r)
                    or include_q3 and not r['method'].startswith('PREPARATION:'))]
            outstanding={}
            already=set()
            uncertain_methods=set()
            for row in rows:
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
                    if (marked!=dict(owner=owner,release_update=update)
                            or optional(worker/attempt_control.REQUEST)!=owner):
                        uncertain_methods.add(row['method'])
                        continue
                    outstanding[row['method']]=outstanding.get(row['method'],0)+1
                    already.add((row['job_id'],row['attempt_id']))
                except (OSError,ValueError,KeyError,TypeError,AttributeError):
                    if marker_exists:
                        uncertain_methods.add(row['method'])
            for row in rows:
                if (row['state']!='RUNNING' or (row['job_id'],row['attempt_id']) in already
                        or row['method'] in uncertain_methods):
                    continue
                try:
                    worker,job,transfer,owner=owned_attempt(part,row,root,sessions)
                    if not live_supervisor(worker,owner):
                        continue
                    limit=release_budget(round_spec,row)
                    if limit!='UNLIMITED' and (type(limit) is not int or
                            JobStore._counts(db,row['method'])+outstanding.get(row['method'],0)+1>limit):
                        continue
                    state=read(worker/'WORKER_STATE.json')
                    if (state['state']!='RUNNING' or (worker/'PROCESS_RETURN.json').exists()
                            or release_compile(row) and not compile_outputs_absent(row,worker)
                            or any(potential_scientific_evidence(p,allow_attempt_stop=p==worker)
                                   or any((p/name).exists() for name in ('OUTCOME.json','API_RETURN.json','PREPARATION_RECEIPT.json','COLLECTED_OUTCOME.json'))
                                   for p in (worker,job,transfer))
                            or retry_blocked_by_detail(row['detail'],historical=True)):
                        continue
                    if not _current_drain(root,part,owner['token'],update) or not publish_request(worker,owner,update):
                        continue
                    outstanding[row['method']]=outstanding.get(row['method'],0)+1
                    requested.append(dict(package=part.name,**{k:row[k] for k in attempt_control.IDENTITY}))
                except (OSError,ValueError,KeyError,TypeError,AttributeError):
                    continue
    return requested
