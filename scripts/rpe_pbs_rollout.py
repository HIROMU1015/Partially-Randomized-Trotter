"""One-shot same-RUN PBS release rollout using the ordinary assignment protocol.

The fixed release may be staged with this command or provided beforehand.
Planning does not connect to PBS. Execution drains, inventories, prepares,
publishes and attaches inside the original reservations; no qsub/qdel or
background polling.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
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
PROBE = r"""
import hashlib,json,os,socket,subprocess,sys,time
from pathlib import Path
root,token,update_file,expected,job,node,destination,*optional=sys.argv[1:]
if optional and optional!=['allow-missing-release'] and not (len(optional)==2 and optional[0]=='--apply'):
    raise ValueError('Invalid attached apply/probe request')
if (os.environ.get('PBS_JOBID') != job or
        socket.gethostname().split('.')[0].lower()!=node.split('.')[0].lower()
        or node.split('.')[0].lower() not in {n.split('.')[0].lower() for n in Path(os.environ['PBS_NODEFILE']).read_text().split()}):
    raise ValueError('Not the selected physical PBS allocation')
update=json.loads(expected)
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
if staged_ready and optional==['allow-missing-release']:
    # Reuse an already staged fixed runtime only after the same clean
    # checkout check as the placement path. No pack rebuild or transfer.
    runtime=Path(update['worker_root'])
    def git(*args):
        return subprocess.check_output(['git','-c','gc.autoDetach=false','-c','maintenance.auto=false','-C',str(runtime),*args])
    if (runtime.resolve()!=runtime or Path(git('rev-parse','--show-toplevel').decode().strip())!=runtime
            or git('rev-parse','HEAD').decode().strip()!=update['worker_source']
            or git('diff','--name-only',update['worker_source'],'--')):
        raise ValueError('Existing fixed transport runtime differs')
    if binding:=update.get('launcher'):
        with Path(binding['path']).open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=binding['sha256']:
                raise ValueError('Existing fixed launcher differs')
if optional[:1]==['--apply']:
    entry=Path(update['worker_root'])/'scripts/rpe_pbs_file_assignment.py'
    if not staged_ready or Path(optional[1])!=entry:
        raise ValueError('Attached apply requires the staged fixed release')
    # Reuse this verified compute attachment. Ordinary apply still performs
    # the complete reservation/ownership fence.
    subprocess.run([sys.executable,'-B',str(entry),'--apply',destination],
                   check=True,stdout=subprocess.DEVNULL)
directory=Path(root)/'allocations'/token
def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else None
start=read(directory/'SESSION_START.json')
if start is not None and start.get('job_id')!=job:
    raise ValueError('Session belongs to another PBS reservation')
state=read(directory/'STATE.json') or {}
# A recorded attachment and an old READY marker are not evidence that a
# controller is currently active. Prefer the allocation-local monotonic clock.
age=None
try:
    clock=socket.gethostname()+':'+Path('/proc/sys/kernel/random/boot_id').read_text().strip()
except OSError:
    clock=None
if clock and state.get('clock_id')==clock and type(state.get('monotonic')) in (int,float):
    age=time.monotonic()-state['monotonic']
elif type(state.get('epoch')) in (int,float):
    age=time.time()-state['epoch']
fresh=bool(age is not None and 0<=age<=60 and state.get('job_id')==job
    and isinstance(state.get('hostname'),str) and state['hostname'].split('.')[0].lower()==node.split('.')[0].lower()
    and state.get('ready') is True and state.get('state')!='EXITED')
print(json.dumps(dict(start=start,end=read(directory/'SESSION_END.json'),
    state={k:state.get(k) for k in ('state','source_sha','ready','independent_active')},
    fresh_heartbeat=fresh,heartbeat_age_seconds=age,staged_release_ready=staged_ready,
    applied=read(Path(destination)/'APPLIED.json'),hold=read(Path(destination)/'HOLD.json'))))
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
    if args.known_hosts:
        ssh += ['-o','UserKnownHostsFile='+json.dumps(str(args.known_hosts.resolve()))]
    target = (args.ssh_user+'@' if args.ssh_user else '') + node
    attached = ['/opt/pbs/bin/pbs_attach','-j',job,'/usr/bin/env',
                'PBS_JOBID='+job,'PBS_NODEFILE=/var/spool/pbs/aux/'+job,*map(str,command)]
    return subprocess.check_output([*ssh,target,shlex.join(attached)],timeout=timeout,text=True)


def packet_rows(path):
    _, _, packets = assignment.selected_packets(path)
    return {row[3]['profile']['host_id']:row for row in packets}


def rollout(args):
    prior, output = args.prior.resolve(), args.output.resolve()
    if prior == output:
        raise ValueError('Use a separate successor packet directory')
    update = assignment.read(args.release_file)
    assignment.validate_release_update(update)
    run = Path(assignment.read(prior/'DELIVERY.json')['run'])
    if any((run/name).exists() for name in ('STOP_REQUESTED.json','EXIT.json','PBS_FILE_ASSIGNMENT_RECOVERY.json')):
        raise ValueError('Cannot roll out a stopped or finalized RUN')
    marker = assignment.read(run/'LAUNCH.json')
    prepared = marker.get('packet') == str(output)
    if prepared:
        if (marker.get('previous_packet') != str(prior) or marker.get('release_update') != update
                or marker.get('phase') != 'RELEASE_UPDATE_PREPARED'):
            raise ValueError('Selected successor belongs to another update')
    elif marker.get('packet') != str(prior):
        raise ValueError('Previous packet is no longer selected')
    rows = packet_rows(output if prepared else prior)
    hosts = list(rows)
    nodes = named_nodes(list(args.node or ()) + status_node_values(
        getattr(args,'status_file',()) or (),rows,prior,prepared),hosts)
    parents = assignment.remote_parents(args.remote_packet,hosts)
    entry = Path(update['worker_root'])/'scripts/rpe_pbs_file_assignment.py'
    if not args.remote_release_file.is_absolute():
        raise ValueError('Use an absolute staged release file')
    plan = assignment.read(next(iter(rows.values()))[1]/'OFFLINE_PLAN.json')
    interpreter = plan['settings']['interpreter']
    sessions = {h:row[3]['token'] for h,row in rows.items()}
    remote_plan = next(iter(rows.values()))[3]['profile']['pbs']['offline_plan']['path']
    alias = next(iter(rows.values()))[2]['ssh_alias']
    inventory_path = output.with_name(output.name+'-inventory.json')
    if prepared:
        if any(marker['release_bindings'][h]['job_id']!=nodes[h][0] for h in hosts):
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
                    nodes=nodes,sessions=sessions,remote_plan=remote_plan,output=str(output),
                    inventory=str(inventory_path),inboxes=parents,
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
    def probe(host,row,*,staged=True,apply=False):
        action = ('--apply',str(entry)) if apply else (() if staged else ('allow-missing-release',))
        return json.loads(at(host,interpreter,'-B','-c',PROBE,row[4],row[3]['token'],
            args.remote_release_file,assignment.encode(update).decode(),*nodes[host],
            row[2]['destination'],*action,timeout=1800 if apply else 120))

    def parallel(operation, selected):
        with ThreadPoolExecutor(max_workers=len(selected)) as pool:
            return dict(zip(selected,pool.map(operation,selected)))

    # Before draining, the old SESSION_START must match all selected physical
    # reservations. No science or maintenance runs on the login host.
    should_stage = getattr(args,'stage_runtime',False) and not prepared
    probes = timed('preflight',lambda:parallel(lambda h:probe(h,rows[h],staged=not should_stage),hosts))
    if not prepared:
        if any(not row['start'] for row in probes.values()):
            raise ValueError('Every old session must have started in its selected allocation')
        if should_stage and not all(row.get('staged_release_ready') is True for row in probes.values()):
            timed('stage_runtime',lambda:stage_runtime(args,update,alias,nodes[hosts[0]],interpreter))
            probes = timed('staged_preflight',lambda:parallel(lambda h:probe(h,rows[h]),hosts))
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
            inventory = timed('drain_and_inventory',lambda:json.loads(at(first,interpreter,'-B',entry,'--drain-and-inventory-for-release-update',
                remote_plan,'--release-file',args.remote_release_file,*session_args,
                '--drain-wait-seconds',str(args.drain_wait_seconds),
                timeout=max(1800,args.drain_wait_seconds+300))))
            if inventory['status'] != 'PASS':
                return dict(status=inventory['status'],inventory=inventory,timings_seconds=timings)
        if any(inventory['sessions'][h]['session_start']['job_id']!=nodes[h][0] for h in hosts):
            raise ValueError('Final inventory differs from original physical reservations')
        assignment.exact_file(inventory_path,assignment.encode(inventory))
        timed('prepare_successor',lambda:assignment.prepare_interrupted_resume(prior,output,inventory,None,args.remote_packet,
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
        if prepared:
            previous = probes[host]
            if applied(host,previous) or previous.get('hold') or previous.get('end'):
                return previous  # Never retry an already attached/ended session.
        try:
            return probe(host,row,apply=True)
        except (OSError,ValueError,subprocess.SubprocessError) as error:
            return dict(error=str(error))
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
    return dict(status=status,publication=publication,sessions=reports,timings_seconds=timings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--release-file',type=Path,required=True)
    parser.add_argument('--remote-release-file',type=Path,required=True)
    parser.add_argument('--remote-packet',action='append',required=True)
    parser.add_argument('--node',action='append',metavar='HOST=JOB_ID@COMPUTE_NODE')
    parser.add_argument('--status-file',action='append',metavar='HOST=STATUS_JSON',
                        help='Reuse saved current-session status instead of typing job/node IDs')
    parser.add_argument('--stage-runtime',action='store_true',help='Build and stage the fixed transport before draining')
    parser.add_argument('--runtime-source',type=Path,default=ROOT)
    parser.add_argument('--launcher-file',type=Path,help='Local launcher matching the fixed update SHA, if selected')
    parser.add_argument('--ssh-user')
    parser.add_argument('--identity',type=Path)
    parser.add_argument('--known-hosts',type=Path)
    parser.add_argument('--drain-wait-seconds',type=float,default=600)
    parser.add_argument('--execute',action='store_true',help='Perform an explicitly authorized same-RUN update; otherwise plan only')
    args = parser.parse_args()
    if not math.isfinite(args.drain_wait_seconds) or args.drain_wait_seconds < 0:
        parser.error('Use a finite nonnegative technical drain wait')
    if args.ssh_user and not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*',args.ssh_user):
        parser.error('Invalid SSH user')
    print(json.dumps(rollout(args),ensure_ascii=False))


if __name__ == '__main__':
    main()
