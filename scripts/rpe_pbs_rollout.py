"""One-shot same-RUN PBS release rollout using the ordinary assignment protocol.

The fixed release may be staged with this command or provided beforehand.
Planning does not connect to PBS. Execution drains, inventories, prepares,
publishes and attaches inside the original reservations; no qsub/qdel or
background polling.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time
import uuid

import rpe_pbs_file_assignment as assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

# Verify the actual allocation and fixed update before the drain modifies
# any session. The same bounded probe distinguishes attachment from startup.
PROBE = (ROOT/'src/trottertracks/rpe_pbs_ledger.py').read_text() + r"""
import hashlib,json,math,os,socket,sqlite3,subprocess,sys,time
from contextlib import closing,redirect_stdout
from pathlib import Path
root,token,update_file,expected,job,node,destination,*optional=sys.argv[1:]
target_sessions={}
if len(optional)>=2 and optional[-2]=='--start-sessions':
    target_sessions=json.loads(optional[-1])
    optional=optional[:-2]
target_jobs=set()
if len(optional)>=2 and optional[-2]=='--start-jobs':
    target_jobs=set(json.loads(optional[-1]))
    optional=optional[:-2]
if target_sessions and not target_jobs:
    raise ValueError('Shared observation requires target jobs')
attach_wait=task_wait=0.
if len(optional)>=4 and optional[-4]=='--wait-attach' and optional[-2]=='--wait-task':
    attach_wait,task_wait=float(optional[-3]),float(optional[-1])
    optional=optional[:-4]
    if not all(math.isfinite(v) and v>=0 for v in (attach_wait,task_wait)):
        raise ValueError('Invalid observation wait')
apply_modes=('--apply','--apply-stopped-inbox')
if optional and optional!=['allow-missing-release'] and not (len(optional)==2 and optional[0] in apply_modes):
    raise ValueError('Invalid attached apply/probe request')
if (os.environ.get('PBS_JOBID') != job or
        socket.gethostname().split('.')[0].lower()!=node.split('.')[0].lower()
        or node.split('.')[0].lower() not in {n.split('.')[0].lower() for n in Path(os.environ['PBS_NODEFILE']).read_text().split()}):
    raise ValueError('Not the selected physical PBS allocation')
update=json.loads(expected)
rolling=update.get('keep_running_attempts') is True
release_present=False
if update_file:
    release=Path(update_file)
    release_present=release.is_file()
    if release_present:
        if json.loads(release.read_bytes())!=update:
            raise ValueError('Staged release update differs')
    elif optional!=['allow-missing-release']:
        raise ValueError('Fixed release update is not staged')
staged_ready=bool(release_present and
    (Path(update['worker_root'])/'scripts/rpe_pbs_file_assignment.py').is_file()
    and ('launcher' not in update or Path(update['launcher']['path']).is_file()))
adapter=update.get('q3_storage_adapter')
if adapter:
    adapter_root=Path(adapter['adapter_root'])
    staged_ready=staged_ready and (adapter_root/'scripts/run_rpe_optimizer_q3_job.py').is_file()
if staged_ready and optional==['allow-missing-release']:
    # Reuse an already staged fixed runtime only after the same clean
    # checkout check as the placement path. No pack rebuild or transfer.
    runtime=Path(update['worker_root'])
    def git(*args, path=runtime):
        return subprocess.check_output(['git','-c','gc.autoDetach=false','-c','maintenance.auto=false','-C',str(path),*args])
    if (runtime.resolve()!=runtime or Path(git('rev-parse','--show-toplevel').decode().strip())!=runtime
            or git('rev-parse','HEAD').decode().strip()!=update['worker_source']
            or git('diff','--name-only',update['worker_source'],'--')):
        raise ValueError('Existing fixed transport runtime differs')
    dependencies=update.get('runtime_inputs', {})
    for name in dependencies.get('extra_files', []):
        if not (runtime/name).is_file():
            raise ValueError('Existing fixed transport dependency is missing: '+name)
    for row in dependencies.get('git_inputs', []):
        if git('cat-file','-t',row['commit']+':'+row['path'])!=b'blob\n':
            raise ValueError('Existing fixed Git dependency differs: '+row['path'])
    if adapter:
        manifest=adapter['adapter_manifest']
        if (adapter_root.resolve()!=adapter_root
                or Path(git('rev-parse','--show-toplevel',path=adapter_root).decode().strip())!=adapter_root
                or git('rev-parse','HEAD',path=adapter_root).decode().strip()!=manifest['commit']
                or git('diff','--name-only',manifest['commit'],'--',path=adapter_root)):
            raise ValueError('Existing fixed Q3 adapter differs')
        for name,digest in manifest['files'].items():
            with (adapter_root/name).open('rb') as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest()!=digest:
                    raise ValueError('Existing fixed Q3 adapter dependency differs: '+name)
    if binding:=update.get('launcher'):
        with Path(binding['path']).open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=binding['sha256']:
                raise ValueError('Existing fixed launcher differs')
if optional and optional[0] in apply_modes:
    entry=Path(update['worker_root'])/'scripts/rpe_pbs_file_assignment.py'
    if not staged_ready or Path(optional[1])!=entry:
        raise ValueError('Attached apply requires the staged fixed release')
    # Reuse this verified compute attachment. Ordinary apply still performs
    # the complete reservation/ownership fence.
    # Older resident keepers reject the new screening option before launch.
    # Attach through the verified staged keeper, with the same inbox fences.
    if optional[0]=='--apply-stopped-inbox' or ('phase1_screening' in update and update.get('local_ledger') is True):
        packet=Path(destination)
        if packet.name!=token or packet.parent.name!='assignments':
            raise ValueError('Stopped resume requires the selected keeper inbox')
        # An older resident keeper can still supervise the verified session.
        # Use the staged keeper entry, which checks the generation, predecessor
        # end, ownership and fixed runtime before registering the new session.
        sys.path.insert(0,str(entry.parent))
        from rpe_pbs_file_assignment import apply
        with redirect_stdout(sys.stderr):
            apply(packet,generation=packet.parent.parent)
    elif ((Path(destination)/'ASSIGNMENT.json').is_file()
          and json.loads((Path(destination)/'ASSIGNMENT.json').read_bytes())
          .get('spec',{}).get('profile',{}).get('pbs',{}).get('local_ledger') is True):
        # Only the resident keeper inbox can activate a local ledger. Its
        # attachment is observed below; an attached apply here would only
        # fail and park the packet behind a HOLD the keeper skips.
        pass
    else:
        subprocess.run([sys.executable,'-B',str(entry),'--apply',destination],
                       check=True,stdout=subprocess.DEVNULL)
directory=Path(root)/'allocations'/token
def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else None
# A recorded attachment and an old READY marker are not evidence that a
# controller is currently active. Prefer the allocation-local monotonic clock.
try:
    clock=socket.gethostname()+':'+Path('/proc/sys/kernel/random/boot_id').read_text().strip()
except OSError:
    clock=None
def observe():
    start=read(directory/'SESSION_START.json')
    if start is not None and start.get('job_id')!=job:
        raise ValueError('Session belongs to another PBS reservation')
    state=read(directory/'STATE.json') or {}
    age=None
    if clock and state.get('clock_id')==clock and type(state.get('monotonic')) in (int,float):
        age=time.monotonic()-state['monotonic']
    elif type(state.get('epoch')) in (int,float):
        age=time.time()-state['epoch']
    fresh=bool(age is not None and 0<=age<=60 and state.get('job_id')==job
        and isinstance(state.get('hostname'),str) and state['hostname'].split('.')[0].lower()==node.split('.')[0].lower()
        and state.get('ready') is True and state.get('state')!='EXITED')
    rollout=read(directory/'CONTROLLER_ROLLOVER.json') if rolling else None
    # A worker running several package lanes keeps one record per lane.
    lanes=[read(path) or {} for path in sorted(directory.glob('CONTROLLER_ROLLOVER.lane*.json'))] if rolling else []
    control=(read(directory/'CONTROL.json') or {}) if rolling else {}
    applied_path,hold_path=Path(destination)/'APPLIED.json',Path(destination)/'HOLD.json'
    applied,hold=read(applied_path),read(hold_path)
    superseded=None
    # A keeper started from an older release can poll the inbox first and
    # hold an assignment that the attached apply then installs. A later
    # APPLIED receipt for this session supersedes that HOLD; a HOLD written
    # after the receipt still stops the rollout.
    if hold is not None and (applied or {}).get('token')==token:
        try:
            if applied_path.stat().st_mtime_ns>=hold_path.stat().st_mtime_ns:
                superseded,hold=hold,None
        except OSError:
            pass
    held=[lane for lane in [rollout,*lanes] if lane and lane.get('update')==update and lane.get('status')=='HOLD']
    if rolling and control.get('stop') is True:
        hold={'reason':'PBS_SESSION_STOP'}
    elif held:
        hold=held[0]
    report=dict(start=start,end=read(directory/'SESSION_END.json'),
        state={k:state.get(k) for k in ('state','source_sha','ready','independent_active','clock_id','host_id')},
        fresh_heartbeat=fresh,heartbeat_age_seconds=age,staged_release_ready=staged_ready,
        local_clock_confirmed=bool(clock and state.get('clock_id')==clock),
        applied=applied,hold=hold)
    if superseded is not None:
        report['superseded_hold']=superseded
    if rolling:
        report['controller_rollover']=rollout
        if lanes:
            report['controller_rollover_lanes']=lanes
        report['rollover_warmup_ready']=bool(staged_ready and not hold
            and control.get('controller_release_update')!=update
            and (rollout or {}).get('source')!=update['worker_source']
            and (Path(update['worker_root'])/'scripts/rpe_pbs_rollover_warmup.py').is_file())
    return report
def active(report):
    if rolling:
        status=report.get('controller_rollover') or {}
        # Another lane is either switched or idle (it starts its next
        # package with the new controller).
        lanes_switched=all(lane.get('update')==update and lane.get('source')==update['worker_source']
                           and lane.get('status') in ('ACTIVE','STARTING')
                           for lane in report.get('controller_rollover_lanes',()))
        return (report['start'] and report['fresh_heartbeat'] and report['state'].get('independent_active') is True
            and status.get('status')=='ACTIVE' and lanes_switched
            and status.get('source')==update['worker_source'] and status.get('update')==update)
    return (report.get('applied',{}).get('token')==token if report.get('applied') else False) and (
        report['start'] and report['fresh_heartbeat'] and report['state'].get('independent_active') is True
        and report['state'].get('source_sha')==update.get('worker_source'))
def selected_clocks(report):
    host=report['state']['host_id']
    stamp=report['controller_rollover']['started_epoch'] if rolling else report['start']['epoch']
    if not report['local_clock_confirmed']:
        return {}
    if not target_sessions:
        return {clock:(host,stamp)}
    if target_sessions.get(host)!=[token,job,clock,stamp]:
        return {}
    selected={clock:(host,stamp)}
    # The caller verified each heartbeat in its own reservation. Recheck the
    # shared session boundaries here without comparing clocks between nodes.
    for peer,(peer_token,peer_job,peer_clock,peer_stamp) in target_sessions.items():
        if peer==host:
            continue
        session=Path(root)/'allocations'/peer_token
        try:
            start=read(session/'SESSION_START.json') or {}
            state=read(session/'STATE.json') or {}
            if ((session/'SESSION_END.json').exists() or start.get('job_id')!=peer_job
                    or state.get('job_id')!=peer_job or state.get('host_id')!=peer
                    or state.get('clock_id')!=peer_clock or state.get('independent_active') is not True
                    or state.get('state')=='EXITED'):
                continue
            if rolling:
                release=read(session/'CONTROLLER_ROLLOVER.json') or {}
                if (release.get('status')!='ACTIVE' or release.get('update')!=update
                        or release.get('started_epoch')!=peer_stamp):
                    continue
            elif start.get('epoch')!=peer_stamp or state.get('source_sha')!=update['worker_source']:
                continue
            selected[peer_clock]=(peer,peer_stamp)
        except (OSError,ValueError):
            continue
    return selected
report=observe()
deadline=time.monotonic()+attach_wait
while not (active(report) or report['end'] or report['hold']) and time.monotonic()<deadline:
    time.sleep(min(1.,max(0.,deadline-time.monotonic())))
    report=observe()
target_starts={}
if (task_wait or target_jobs) and active(report) and not report['end'] and not report['hold']:
    # Observe the original queue, read-only, within this one attached
    # compute process. The session clock fences out all old RUN events.
    # Keep a per-queue high-water sequence after the initial indexed scan.
    first=None;seen={};host=report['state']['host_id']
    previous_clocks={}
    profile=read(directory/'PROFILE.json') or {}
    plan=read(Path(profile.get('pbs',{}).get('offline_plan',{}).get('path','/nonexistent'))) or {}
    deadline=time.monotonic()+task_wait
    while True:
        clocks=selected_clocks(report)
        if clocks!=previous_clocks:
            seen.clear()  # A peer's session records can become visible later.
            previous_clocks=clocks
        for pkg in plan.get('packages',[]):
            missing=sorted(target_jobs-target_starts.keys())
            if target_jobs and not missing:
                break
            part=Path(root)/'independent-search/parts'/pkg['id']
            if not target_jobs and (read(part/'BLOCK_STATUS.json') or {}).get('host_id')!=host:
                continue
            if not clocks:
                continue
            try:
                path=ledger_path(part, write=False)
                if not path.is_file():
                    continue
                with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,timeout=.2)) as db:
                    db.execute('BEGIN')
                    high=db.execute('SELECT coalesce(max(sequence),0) FROM events').fetchone()[0]
                    bounds=",".join("(?,?)" for _ in clocks)
                    query=("WITH clocks(clock_id,start_epoch) AS (VALUES "+bounds+") "
                           "SELECT e.epoch,e.job_id,j.method,c.clock_id FROM events e "
                           "JOIN jobs j ON j.job_id=e.job_id "
                           "JOIN clocks c ON c.clock_id=json_extract(e.detail,'$.clock_id') AND e.epoch>=c.start_epoch "
                           "WHERE e.sequence>? AND e.sequence<=? AND e.event='STARTING'")
                    params=tuple(value for ident,(_,epoch) in clocks.items() for value in (ident,epoch))
                    params+=(seen.get(path,0),high)
                    if missing:
                        query+=" AND e.job_id IN ("+",".join("?" for _ in missing)+")"
                        params+=tuple(missing)
                    query+=" ORDER BY e.sequence" if target_jobs else " ORDER BY e.epoch,e.sequence LIMIT 1"
                    events=db.execute(query,params).fetchall()
                    seen[path]=high
                for epoch,jid,method,event_clock in events:
                    event_host,start_epoch=clocks[event_clock]
                    started=dict(event='STARTING',epoch=epoch,job_id=jid,method=method,package=pkg['id'])
                    key='seconds_from_controller_start' if rolling else 'seconds_from_session_start'
                    started[key]=round(epoch-start_epoch,3)
                    if target_jobs:
                        started['host_id']=event_host
                        target_starts.setdefault(jid,started)
                    elif first is None or epoch<first['epoch']:
                        first=started
            except (OSError,sqlite3.Error,KeyError,TypeError):
                continue  # Optional observation never changes an attachment.
        if first or (target_jobs and target_jobs<=target_starts.keys()) or time.monotonic()>=deadline:
            break
        time.sleep(min(2.,max(0.,deadline-time.monotonic())))
        report=observe()
        if report['end'] or report['hold'] or not active(report):
            break
    if not target_jobs:
        report['first_task']=first
if target_jobs:
    report['target_task_starts']=target_starts
print(json.dumps(report))
"""


def named_nodes(values, hosts):
    nodes = {}
    for value in values:
        host, sep, binding = value.partition('=')
        job, at, node = binding.partition('@')
        if (not sep or not at or host in nodes or not re.fullmatch(r'[A-Za-z0-9_.-]+', job)
                or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', node)
                or job.startswith('-')):
            raise ValueError('Use HOST=JOB_ID@COMPUTE_NODE for each host')
        nodes[host] = (job, node)
    if set(nodes) != set(hosts) or len({j for j,n in nodes.values()}) != len(nodes):
        raise ValueError('Supply each fixed host and distinct original PBS reservations')
    return nodes


def status_node_values(values, rows, prior, prepared):
    """Reuse saved compute status/STATE, instead of transcribing job/node IDs."""
    result = []
    for item in values:
        host, sep, path = item.partition('=')
        if not sep or host not in rows:
            raise ValueError('Use HOST=STATUS_JSON for a selected host')
        data = assignment.read(path)
        allowed = {rows[host][3]['token']}
        if prepared:
            old_packet = (prior/host if (prior/host/'ASSIGNMENT.json').is_file() else prior)/'ASSIGNMENT.json'
            allowed.add(assignment.read(old_packet)['spec']['token'])
        # The previous operational verification recorded old/new sessions
        # together with one physical job and node at the top level.
        record = next((record for record in (data,data.get('new'),data.get('old'))
                       if isinstance(record,dict) and (record.get('token') or record.get('session')) in allowed),data)
        start = record.get('start') or {}
        token = record.get('token') or record.get('session')
        if token is None and Path(path).name == 'STATE.json':
            token = Path(path).parent.name
        job = data.get('job') or data.get('job_id')
        node = data.get('hostname') or data.get('host')
        if token not in allowed or not isinstance(job,str) or not isinstance(node,str) or (
                start and start.get('job_id') != job):
            raise ValueError('Saved status does not identify a selected session')
        result.append(host+'='+job+'@'+node.split('.')[0].lower())
    return result


def stage_runtime(args, update, alias, binding, interpreter):
    """Build locally, transfer files, place Git/runtime only in the allocation."""
    from rpe_pbs_rollout_stage import build_payload, STAGE_AND_CLEAN
    release_file = args.remote_release_file
    paths = [release_file,Path(update['worker_root'])]
    if 'launcher' in update:
        paths.append(Path(update['launcher']['path']))
    if 'q3_storage_adapter' in update:
        paths.append(Path(update['q3_storage_adapter']['adapter_root']))
    if any(not re.fullmatch(r'/[A-Za-z0-9_./-]+',str(p)) or '..' in p.parts for p in paths):
        raise ValueError('Use fixed absolute release paths for staged transfer')
    stage = release_file.parent/('.rollout-stage-'+uuid.uuid4().hex)
    with tempfile.TemporaryDirectory(prefix='rpe-rollout-') as tmp:
        payload = Path(tmp)
        manifest = build_payload(payload,args.runtime_source,update,args.launcher_file)
        # scp is only a file transfer through the configured login host.
        try:
            compute(args,alias,binding,'/bin/mkdir','-p','--',stage,timeout=120)
            subprocess.run(['scp','-q','-p','-o','BatchMode=yes','-o',assignment.SSH_CONNECT_OPTION,
                            '-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3',
                            *map(str,sorted(payload.iterdir())),alias+':'+str(stage)+'/'],
                           check=True,timeout=300)
            result = json.loads(compute(args,alias,binding,interpreter,'-B','-c',STAGE_AND_CLEAN,stage,
                release_file,assignment.encode(update).decode(),assignment.encode(manifest).decode(),
                *binding,timeout=600))
        except (OSError,ValueError,subprocess.SubprocessError) as error:
            # A lost connection does not prove that remote staging stopped.
            # Report the exact private directory instead of reconnecting to
            # delete potentially in-use files.
            raise RuntimeError('Release staging not confirmed; reconcile temporary directory '+str(stage)) from error
        if result.get('status')!='STAGED' or result.get('job')!=binding[0] or result.get('source')!=update['worker_source']:
            raise ValueError('Fixed runtime placement was not confirmed')
    return result


def compute(args, alias, binding, *command, timeout=1800):
    job, node = binding
    ssh = ['ssh','-T','-J',alias,'-o','BatchMode=yes',
           '-o','StrictHostKeyChecking=yes','-o',assignment.SSH_CONNECT_OPTION,
           '-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3']
    if args.identity:
        ssh += ['-i',str(args.identity),'-o','IdentitiesOnly=yes']
    managed_hosts=Path.home()/'.ssh/rpe-pbs-compute-known-hosts'
    known_hosts=args.known_hosts or (managed_hosts if managed_hosts.is_file() else None)
    if known_hosts:
        ssh += ['-o','UserKnownHostsFile='+json.dumps(str(known_hosts.resolve()))]
    target = (args.ssh_user+'@' if args.ssh_user else '') + node
    attached = ['/opt/pbs/bin/pbs_attach','-j',job,'/usr/bin/env',
                'PBS_JOBID='+job,'PBS_NODEFILE=/var/spool/pbs/aux/'+job,*map(str,command)]
    return subprocess.check_output([*ssh,target,shlex.join(attached)],timeout=timeout,text=True)


def packet_rows(path):
    _, _, packets = assignment.selected_packets(path)
    return {row[3]['profile']['host_id']:row for row in packets}


def job_start_result(status, reports, start_jobs):
    if not start_jobs:
        return dict(status=status)
    observed = {}
    for report in reports.values():
        for job, event in report.get('target_task_starts', {}).items():
            if job in start_jobs:
                observed.setdefault(job, event)
    missing = [job for job in start_jobs if job not in observed]
    if missing and status == 'INDEPENDENT_ACTIVE':
        status = 'JOB_START_PENDING'
    return dict(status=status, job_start_verification=dict(started=observed, pending=missing))


def rollout(args):
    start_jobs = getattr(args,'start_jobs',None)
    if start_jobs is None:
        start_jobs = []
    if (not isinstance(start_jobs,list) or any(not isinstance(job,str) or
            not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', job) for job in start_jobs)
            or len(set(start_jobs))!=len(start_jobs)):
        raise ValueError('Specify distinct job IDs for the selected RUN')
    prior, output = args.prior.resolve(), args.output.resolve()
    if prior == output:
        raise ValueError('Use a separate successor packet directory')
    update = assignment.read(args.release_file)
    assignment.validate_release_update(update)
    rolling = update.get('keep_running_attempts') is True
    run = Path(assignment.read(prior/'DELIVERY.json')['run'])
    # New physical reservations resume the same user-stopped RUN through the
    # ordinary stopped-resume entry: no new namespace or history import.
    reservations = None
    if getattr(args,'reservation',None):
        reservations = dict(item.split('=',1) for item in args.reservation)
        if len(reservations) != len(args.reservation) or not getattr(args,'remote_packet',None):
            raise ValueError('Stopped resume needs one HOST=SLOT and the new keeper inbox per host')
    if rolling and reservations:
        raise ValueError('A live controller update needs the original running reservation')
    stopped_names = ('EXIT.json','PBS_FILE_ASSIGNMENT_RECOVERY.json') if reservations else (
        'STOP_REQUESTED.json','EXIT.json','PBS_FILE_ASSIGNMENT_RECOVERY.json')
    if any((run/name).exists() for name in stopped_names):
        raise ValueError('Cannot roll out a stopped or finalized RUN')
    marker = assignment.read(run/'LAUNCH.json')
    prepared = marker.get('packet') == str(output)
    if rolling and prepared:
        raise ValueError('A live controller update uses the original selected packet')
    if prepared:
        if (marker.get('previous_packet') != str(prior) or marker.get('release_update') != update
                or marker.get('phase') != ('STOPPED_RESUME_PREPARED' if reservations else 'RELEASE_UPDATE_PREPARED')
                or reservations and marker.get('reservations') != reservations):
            raise ValueError('Selected successor belongs to another update')
    elif marker.get('packet') != str(prior):
        raise ValueError('Previous packet is no longer selected')
    elif reservations and not (run/'STOP_REQUESTED.json').is_file():
        raise ValueError('Stopped resume requires the user STOP of the previous sessions')
    rows = packet_rows(output if prepared else prior)
    hosts = list(rows)
    nodes = named_nodes(list(args.node or ()) + status_node_values(
        getattr(args,'status_file',()) or (),rows,prior,prepared),hosts)
    remote_packet=list(getattr(args,'remote_packet',None) or ()) or [
        h+'='+str(Path(rows[h][2]['destination']).parent) for h in hosts]
    parents = assignment.remote_parents(remote_packet,hosts)
    entry = Path(update['worker_root'])/'scripts/rpe_pbs_file_assignment.py'
    if not args.remote_release_file.is_absolute():
        raise ValueError('Use an absolute staged release file')
    plan = assignment.read(next(iter(rows.values()))[1]/'OFFLINE_PLAN.json')
    interpreter = plan['settings']['interpreter']
    sessions = {h:row[3]['token'] for h,row in rows.items()}
    if update.get('keeper_handoff') == 1:
        # In particular H8 retains its *already* retired second host. Do not
        # let a live update remove a host from the selected assignment.
        retired = assignment.retired_hosts(update, plan)
        if (len(rows) != 1 or not plan['round'].get('hchain')
                or retired != assignment.retired_hosts(marker.get('release_update'), plan)
                or not assignment.check_session_hosts(plan, sessions, retired)
                or retired.intersection(sessions)):
            raise ValueError('Keeper handoff must retain the selected H-chain fleet')
    remote_plan = next(iter(rows.values()))[3]['profile']['pbs']['offline_plan']['path']
    alias = next(iter(rows.values()))[2]['ssh_alias']
    inventory_path = output.with_name(output.name+'-inventory.json')
    if prepared:
        if not reservations and any(marker['release_bindings'][h]['job_id']!=nodes[h][0] for h in hosts):
            raise ValueError('Successor must use the inventoried PBS reservations')
        # Reuse the existing idempotent prepare validation, including inbox
        # and gateway paths, before publication.
        for h,row in rows.items():
            delivery = row[2]
            if (Path(delivery['destination']).parent != Path(parents[h])
                    or delivery['gateway'] != str(entry)):
                raise ValueError('Successor packet delivery differs from this rollout')
    if not args.execute:
        return dict(status='PLAN_ONLY',prepared=prepared,run=str(run),source=update['worker_source'],
                    mode='LIVE_CONTROLLER_UPDATE' if rolling else 'STOPPED_RESUME' if reservations else 'RELEASE_UPDATE',
                    nodes=nodes,sessions=sessions,remote_plan=remote_plan,output=str(output),
                    inventory=str(inventory_path),inboxes=parents,
                    **({'start_jobs':start_jobs} if start_jobs else {}),
                    stage_runtime=bool(getattr(args,'stage_runtime',False) and not prepared))

    def at(host,*command,timeout=1800):
        return compute(args,alias,nodes[host],*command,timeout=timeout)

    timings = {}
    def timed(name, operation):
        began = time.monotonic()
        try:
            return operation()
        finally:
            timings[name] = round(time.monotonic()-began,3)
    def probe(host,row,*,staged=True,apply=False,wait=False,start_sessions=None):
        action = () if staged else ('allow-missing-release',)
        if apply:
            action = ('--apply-stopped-inbox' if reservations else '--apply',str(entry))
        attach_wait=getattr(args,'attach_wait_seconds',0) if wait and not start_sessions else 0
        observe_targets=wait and start_jobs and (len(hosts)==1 or start_sessions)
        task_wait=getattr(args,'first_task_wait_seconds',0) if wait and (not start_jobs or observe_targets) else 0
        if attach_wait or task_wait:
            action+=('--wait-attach',str(attach_wait),'--wait-task',str(task_wait))
        if observe_targets:
            action+=('--start-jobs',json.dumps(start_jobs))
        if start_sessions:
            action+=('--start-sessions',json.dumps(start_sessions))
        return json.loads(at(host,interpreter,'-B','-c',PROBE,row[4],row[3]['token'],
            args.remote_release_file,assignment.encode(update).decode(),*nodes[host],
            row[2]['destination'],*action,timeout=max(1800 if apply else 120,attach_wait+task_wait+60)))

    def verify_starts(status,reports):
        if status!='INDEPENDENT_ACTIVE' or not start_jobs or len(hosts)==1:
            return job_start_result(status,reports,start_jobs)
        selected={}
        for host,report in reports.items():
            start=report.get('start') or {}
            state=report['state']
            boundary=(report['controller_rollover'].get('started_epoch') if rolling else start.get('epoch'))
            if (report.get('local_clock_confirmed') is True and state.get('host_id')==host
                    and start.get('job_id')==nodes[host][0] and type(boundary) in (int,float)
                    and math.isfinite(boundary) and state.get('clock_id')):
                selected[host]=[rows[host][3]['token'],nodes[host][0],state['clock_id'],boundary]
        if selected:
            observer=next(iter(selected))
            try:
                observed=timed('job_start_probe',lambda:probe(observer,rows[observer],wait=True,start_sessions=selected))
            except (OSError,ValueError,subprocess.SubprocessError) as error:
                return dict(job_start_result(status,reports,start_jobs),job_start_observation_error=str(error))
            return job_start_result(status,{observer:observed},start_jobs)
        return job_start_result(status,reports,start_jobs)

    def parallel(operation, selected):
        with ThreadPoolExecutor(max_workers=len(selected)) as pool:
            return dict(zip(selected,pool.map(operation,selected)))

    # Before draining, the old SESSION_START must match all selected physical
    # reservations. No science or maintenance runs on the login host.
    should_stage = getattr(args,'stage_runtime',False) and not prepared
    if reservations and not prepared:
        # The previous sessions ended in other reservations. Select the new
        # sessions first (local files only), so the probes below observe the
        # new allocations named by --node rather than an old session.
        timed('prepare_successor',lambda:assignment.prepare_stopped_resume(prior,output,reservations,remote_packet,
                                              str(entry),release_update=update))
        rows = packet_rows(output)
    probes = timed('preflight',lambda:parallel(lambda h:probe(h,rows[h],staged=not should_stage),hosts))
    if reservations:
        if should_stage and not all(row.get('staged_release_ready') is True for row in probes.values()):
            timed('stage_runtime',lambda:stage_runtime(args,update,alias,nodes[hosts[0]],interpreter))
            probes = timed('staged_preflight',lambda:parallel(lambda h:probe(h,rows[h]),hosts))
    elif not prepared:
        if any(not row['start'] for row in probes.values()):
            raise ValueError('Every old session must have started in its selected allocation')
        if should_stage and not all(row.get('staged_release_ready') is True for row in probes.values()):
            timed('stage_runtime',lambda:stage_runtime(args,update,alias,nodes[hosts[0]],interpreter))
            probes = timed('staged_preflight',lambda:parallel(lambda h:probe(h,rows[h]),hosts))
        if rolling:
            from trottertracks.rpe_pbs_attempt_control import CONTROLLER_ROLLOVER_PROTOCOL

            if any(row.get('end') or row.get('hold') or not row.get('fresh_heartbeat')
                    or (row.get('controller_rollover') or {}).get('protocol') != CONTROLLER_ROLLOVER_PROTOCOL
                    for row in probes.values()):
                return dict(status='ATTACH_HOLD',sessions=probes,timings_seconds=timings)
            session_args = [value for h in hosts for value in ('--session',h+'='+sessions[h])]

            def warm_controller(host):
                began = time.monotonic()
                try:
                    program = entry.with_name('rpe_pbs_rollover_warmup.py')
                    allocation = rows[host][4]/'allocations'/sessions[host]
                    report = json.loads(at(host, '/usr/bin/timeout', '-k', '2s', '20s',
                                           interpreter, '-B', program, allocation,
                                           nodes[host][0], host, update['worker_source'], timeout=25))
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    report = dict(status='FALLBACK', error=type(error).__name__)
                return dict(report, seconds=round(time.monotonic()-began, 3))

            def observe_controller(host):
                try:
                    return probe(host, rows[host], wait=True)
                except (OSError,ValueError,subprocess.SubprocessError) as error:
                    return dict(error=str(error))

            warm_hosts = [h for h in hosts if probes[h].get('rollover_warmup_ready')]
            with ThreadPoolExecutor(max_workers=max(1, len(warm_hosts))) as pool:
                warmups = {h:pool.submit(warm_controller,h) for h in warm_hosts}
                # Preload beside the mandatory predecessor/release checks.
                # The keeper can attach the successor even if warmup fails.
                request = timed('controller_release', lambda: json.loads(at(hosts[0],interpreter,'-B',entry,
                    '--drain-for-release-update',remote_plan,'--release-file',args.remote_release_file,*session_args)))
                if request.get('status') != 'CONTROLLER_RELEASE_REQUESTED':
                    raise ValueError('Live controller release was not selected')
                reports = timed('controller_probe',lambda:parallel(observe_controller,hosts))
                warmed = {h:future.result() for h,future in warmups.items()}
            status = 'ATTACH_PENDING'
            if any(row.get('error') or row.get('hold') or row.get('end') for row in reports.values()):
                status = 'ATTACH_HOLD'
            elif all(row.get('fresh_heartbeat') and row.get('state',{}).get('independent_active') is True
                    and (current := row.get('controller_rollover') or {})
                    and current.get('status') == 'ACTIVE' and current.get('update') == update
                    and current.get('source') == update['worker_source']
                    and (not update.get('keeper_handoff') or (
                        len(row.get('controller_rollover_lanes', ())) + 1 ==
                        rows[host][3]['profile']['pbs'].get('offline_concurrent_packages', 1)
                        and all(lane.get('status') == 'ACTIVE' and lane.get('update') == update
                                and lane.get('source') == update['worker_source']
                                for lane in row.get('controller_rollover_lanes', ()))))
                    for host, row in reports.items()):
                status = 'INDEPENDENT_ACTIVE'
            return dict(verify_starts(status,reports),sessions=reports,timings_seconds=timings,
                        **({'warmup': warmed} if warmed else {}),
                        **({'worker_modules_pending': request['worker_modules_pending']}
                           if request.get('worker_modules_pending') else {}))
        if inventory_path.is_file():
            # Resume a stopped local orchestration without discarding the
            # already verified final inventory. The original start/end
            # receipts must still be identical, not merely the same job ID.
            inventory = assignment.read(inventory_path)
            if inventory.get('status') != 'PASS' or any(
                    inventory['sessions'][h]['session_start'] != probes[h]['start']
                    or inventory['sessions'][h]['session_end'] != probes[h]['end']
                    for h in hosts):
                raise ValueError('Saved final inventory differs from the old sessions')
        else:
            first = hosts[0]
            session_args = [value for h in hosts for value in ('--session',h+'='+sessions[h])]
            prior_target = getattr(args, 'retarget_from', None)
            retarget = ('--retarget-from',prior_target) if prior_target else ()
            inventory = timed('drain_and_inventory',lambda:json.loads(at(first,interpreter,'-B',entry,'--drain-and-inventory-for-release-update',
                remote_plan,'--release-file',args.remote_release_file,*session_args,*retarget,
                '--drain-wait-seconds',str(args.drain_wait_seconds),
                timeout=max(1800,args.drain_wait_seconds+300))))
            if inventory['status'] != 'PASS':
                return dict(status=inventory['status'],inventory=inventory,timings_seconds=timings)
        if any(inventory['sessions'][h]['session_start']['job_id']!=nodes[h][0] for h in hosts):
            raise ValueError('Final inventory differs from original physical reservations')
        assignment.exact_file(inventory_path,assignment.encode(inventory))
        timed('prepare_successor',lambda:assignment.prepare_interrupted_resume(prior,output,inventory,None,remote_packet,
                                              str(entry),release_update=update))
        rows = packet_rows(output)
    def applied(h,report):
        return bool(report.get('applied') and report['applied'].get('token') == rows[h][3]['token'])
    if prepared and all(applied(h,probes[h]) for h in hosts):
        publication = dict(status='ASSIGNMENTS_ALREADY_APPLIED')
    else:
        publication = timed('publish',lambda:assignment.publish(output))
        if publication.get('status') not in ('ASSIGNMENT_PUBLISHED','ASSIGNMENTS_PUBLISHED'):
            return dict(status='PUBLICATION_PENDING',publication=publication,timings_seconds=timings)

    def apply_one(host):
        row = rows[host]
        try:
            if prepared:
                previous = probes[host]
                if previous.get('hold') or previous.get('end'):
                    return previous  # Never retry an ended session.
                if applied(host,previous):
                    if getattr(args,'attach_wait_seconds',0) or getattr(args,'first_task_wait_seconds',0) or start_jobs:
                        return probe(host,row,wait=True)
                    return previous
            return probe(host,row,apply=True,wait=True)
        except (OSError,ValueError,subprocess.SubprocessError) as error:
            # Do not lose other hosts' reports or reapply a session merely
            # because its optional follow-up observation disconnected.
            return dict(probes[host] if prepared else {},error=str(error))
    reports = timed('attach_and_probe',lambda:parallel(apply_one,hosts))
    # A successful attachment does not certify a started scientific process.
    def started(h, row):
        return (row.get('applied') and row['applied'].get('token') == rows[h][3]['token']
                and row.get('start') and not row.get('end') and not row.get('hold')
                and row.get('fresh_heartbeat') is True
                and row.get('state',{}).get('source_sha') == update['worker_source']
                and row.get('state',{}).get('independent_active') is True)
    status = 'ATTACH_PENDING'
    if any(row.get('error') or row.get('hold') or row.get('end') for row in reports.values()):
        status = 'ATTACH_HOLD'
    elif all(started(h,row) for h,row in reports.items()):
        status = 'INDEPENDENT_ACTIVE'
    return dict(verify_starts(status,reports),publication=publication,sessions=reports,timings_seconds=timings)


def fleet_rollout(args):
    """One local invocation for independent molecules sharing a fixed release."""
    path=args.fleet_plan.resolve()
    entries=assignment.read(path)
    if not isinstance(entries,dict) or not entries:
        raise ValueError('Fleet plan must map names to selected rollout packets')
    groups={};plans={};runs=set();jobs=set();outputs=set()
    for name,spec in entries.items():
        if (not isinstance(spec,dict) or set(spec)-{'prior','output','node','status_file','remote_packet','start_jobs'}
                or not {'prior','output'} <= set(spec)):
            raise ValueError('Invalid fleet rollout entry: '+name)
        group=copy(args)
        group.prior=(path.parent/spec['prior']).resolve()
        group.output=(path.parent/spec['output']).resolve()
        group.node=spec.get('node',[])
        group.status_file=[host+'='+str((path.parent/file).resolve()) for value in spec.get('status_file',[])
                           for host,sep,file in (value.partition('='),) if sep]
        if len(group.status_file)!=len(spec.get('status_file',[])):
            raise ValueError('Invalid fleet saved status: '+name)
        group.remote_packet=spec.get('remote_packet')
        group.start_jobs=spec.get('start_jobs')
        group.execute=False
        plan=rollout(group)
        selected_jobs={j for j,n in plan['nodes'].values()}
        run=Path(plan['run']).resolve()
        if run in runs or group.output in outputs or jobs & selected_jobs:
            raise ValueError('Fleet entries must own distinct RUNs, packets and physical reservations')
        runs.add(run);outputs.add(group.output);jobs.update(selected_jobs)
        groups[name]=group;plans[name]=plan
    if not args.execute:
        return dict(status='FLEET_PLAN_ONLY',groups=plans)
    staging=None
    if args.stage_runtime and any(not plan['prepared'] for plan in plans.values()):
        # All groups using one staged runtime must share the same PBS
        # delivery host. Stage once, before any group requests a drain.
        rows={name:packet_rows(g.output if plans[name]['prepared'] else g.prior) for name,g in groups.items()}
        aliases={row[2]['ssh_alias'] for group in rows.values() for row in group.values()}
        if len(aliases)!=1:
            raise ValueError('Shared fleet runtime requires one PBS delivery host')
        name=next(name for name,plan in plans.items() if not plan['prepared'])
        g=groups[name];host,row=next(iter(rows[name].items()))
        interpreter=assignment.read(row[1]/'OFFLINE_PLAN.json')['settings']['interpreter']
        update=assignment.read(args.release_file);alias=row[2]['ssh_alias'];binding=plans[name]['nodes'][host]
        report=json.loads(compute(g,alias,binding,interpreter,'-B','-c',PROBE,row[4],row[3]['token'],
            args.remote_release_file,assignment.encode(update).decode(),*binding,row[2]['destination'],
            'allow-missing-release',timeout=120))
        if not report.get('start'):
            raise ValueError('Fleet staging requires an existing reserved session')
        if report.get('staged_release_ready') is not True:
            staging=stage_runtime(g,update,alias,binding,interpreter)
    def run_group(name):
        group=groups[name];group.execute=True;group.stage_runtime=False
        try:
            return rollout(group)
        except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as error:
            return dict(status='ERROR',error=str(error))
    with ThreadPoolExecutor(max_workers=len(groups)) as pool:
        results=dict(zip(groups,pool.map(run_group,groups)))
    return dict(status='FLEET_INDEPENDENT_ACTIVE' if all(
        result.get('status')=='INDEPENDENT_ACTIVE' for result in results.values()) else 'FLEET_PARTIAL',
        groups=results,staging=staging)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--fleet-plan',type=Path,
                        help='JSON mapping molecule names to prior/output and saved node/inbox references')
    parser.add_argument('--release-file',type=Path,required=True)
    parser.add_argument('--remote-release-file',type=Path,required=True)
    parser.add_argument('--remote-packet',action='append',
                        help='Override the original same-reservation inbox; otherwise reuse it')
    parser.add_argument('--node',action='append',metavar='HOST=JOB_ID@COMPUTE_NODE')
    parser.add_argument('--reservation',action='append',metavar='HOST=SLOT',
                        help='Resume the user-stopped same RUN in new physical reservations (with --remote-packet HOST=INBOX)')
    parser.add_argument('--status-file',action='append',metavar='HOST=STATUS_JSON',
                        help='Reuse saved current-session status instead of typing job/node IDs')
    parser.add_argument('--stage-runtime',action='store_true',help='Build and stage the fixed transport before draining')
    parser.add_argument('--runtime-source',type=Path,default=ROOT)
    parser.add_argument('--launcher-file',type=Path,help='Local launcher matching the fixed update SHA, if selected')
    parser.add_argument('--ssh-user')
    parser.add_argument('--identity',type=Path)
    parser.add_argument('--known-hosts',type=Path)
    parser.add_argument('--drain-wait-seconds',type=float,default=600)
    parser.add_argument('--retarget-from',metavar='SHA',
                        help='Select a new transport while the previous SHA is still draining on its keeper')
    parser.add_argument('--attach-wait-seconds',type=float,default=30,
                        help='One bounded attached-node observation for a fresh controller heartbeat')
    parser.add_argument('--first-task-wait-seconds',type=float,default=0,
                        help='Bounded observation of STARTING after the new session')
    parser.add_argument('--start-job',dest='start_jobs',action='append',metavar='JOB_ID',
                        help='Verify this job STARTING after the update; repeat for each target')
    parser.add_argument('--execute',action='store_true',help='Perform an explicitly authorized same-RUN update; otherwise plan only')
    args = parser.parse_args()
    if args.fleet_plan:
        if any((args.prior,args.output,args.remote_packet,args.node,args.status_file,args.reservation,args.start_jobs,
                args.retarget_from)):
            parser.error('Fleet packet, node and job inputs belong in --fleet-plan')
    elif not args.prior or not args.output:
        parser.error('Select --prior and --output, or --fleet-plan')
    if not all(math.isfinite(v) and v>=0 for v in (args.drain_wait_seconds,args.attach_wait_seconds,args.first_task_wait_seconds)):
        parser.error('Use finite nonnegative technical waits')
    if args.ssh_user and not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*',args.ssh_user):
        parser.error('Invalid SSH user')
    print(json.dumps(fleet_rollout(args) if args.fleet_plan else rollout(args),ensure_ascii=False))


if __name__ == '__main__':
    main()
