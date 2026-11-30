"""Prepare a PBS-only RUN attachment on RomuTail; apply it inside a PBS allocation.

The login node only receives files and, for an old keeper, a short qsub.
The ordinary keeper's attach_managed() remains the ownership authority.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import uuid

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_bytes())


def exact_file(path, data):
    """Publish once, with no partial file or overwrite on a repeated transfer."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(data)
    try:
        try:
            os.link(temp, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError('Existing fixed assignment file differs: '+str(path))
    finally:
        temp.unlink(missing_ok=True)


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()


def validate(root, spec, plan):
    if not root.is_absolute() or not re.fullmatch(r'[0-9a-f]{20}', root.name):
        raise ValueError('Expected ordinary PBS RUN namespace')
    if not re.fullmatch(r'[0-9a-f]{32}', spec['token']):
        raise ValueError('Expected fixed worker session token')
    if bool(spec.get('managed_reservation')) == bool(spec.get('managed_handoff')):
        raise ValueError('Select exactly one existing reservation or RUN handoff')
    settings = plan['settings']
    parts = plan['parts']
    packages = plan['packages']
    if (plan.get('schema') != 'RPE_PBS_OFFLINE_PLAN_V2' or settings.get('mode') != 'independent'
            or plan.get('round', {}).get('science_approved') is not True
            or settings.get('partition_start_requires_contact') or settings.get('partition_handoff')
            or not parts or any(p.get('owner') != 'pbs' for p in parts)
            or len(packages) != 1
            or sorted(packages[0]['members']) != sorted(p['id'] for p in parts)
            or plan['run_id'] != Path(spec['run_id']).name
            or not spec.get('reason', {}).get('independent_blocks')):
        raise ValueError('A single, fully PBS-owned independent package is required')
    pbs = spec['profile']['pbs']
    reference = pbs['offline_plan']
    if (reference['sha256'] != hashlib.sha256(encode(plan)).hexdigest()
            or Path(reference['path']) != root/'offline-plans'/(reference['sha256']+'.json')
            or Path(pbs['independent_root']) != root/'independent-search'):
        raise ValueError('Fixed plan bytes and worker namespace differ')


def on_compute_node():
    job = os.environ.get('PBS_JOBID')
    nodefile = os.environ.get('PBS_NODEFILE')
    if not job or not nodefile:
        raise RuntimeError('Apply the assignment inside an allocated PBS job')
    nodes = {name.split('.')[0].lower() for name in Path(nodefile).read_text().split()}
    if socket.gethostname().split('.')[0].lower() not in nodes:
        raise RuntimeError('Assignment process must run on its allocated compute node')


def apply(directory, *, generation=None):
    """No qsub or login-node Python; reuse normal keeper attachment and locks."""
    on_compute_node()
    import rpe_pbs_pilot as pilot

    directory = Path(directory)
    packet = read(directory/'ASSIGNMENT.json')
    root, spec = Path(packet['root']), packet['spec']
    plan = read(directory/'OFFLINE_PLAN.json')
    validate(root, spec, plan)
    if generation is not None:
        if directory.name != spec['token']:
            raise ValueError('Inbox directory differs from session token')
        generation = Path(generation).resolve()
        if reserved := spec.get('managed_reservation'):
            pool = pilot.reserved_node_pool(root, reserved['slot'])
            token = read(pool/'CURRENT.json')['token']
        else:
            transfer = spec['managed_handoff']
            predecessor = root.parent/pilot.safe_id(transfer['namespace'])
            old = predecessor/'allocations'/pilot.safe_id(transfer['session'])
            pool = pilot.session_pool(predecessor, read(old/'PILOT.json'))
            token = transfer['pilot_token']
        if generation != (pool/'allocations'/pilot.safe_id(token)).resolve():
            raise ValueError('Assignment targets a different physical reservation')
    launcher = packet.get('launcher')
    if launcher is not None:
        if launcher['path'] != spec['python'] or hashlib.sha256(Path(launcher['path']).read_bytes()).hexdigest() != launcher['sha256']:
            raise ValueError('Fixed worker launcher differs')
    settings = plan['settings']
    code = Path(settings['code_root'])
    if (not Path(settings['interpreter']).is_file() or not Path(spec['python']).is_file()
            or not (Path(spec['transport_root'])/'scripts/run_rpe_pbs_worker.py').is_file()
            or not (code/'scripts/run_rpe_method_optimizer.py').is_file()
            or subprocess.check_output(['git', '-C', str(code), 'rev-parse', 'HEAD'], text=True).strip() != settings['source']):
        raise ValueError('Fixed compute-node runtime is unavailable')
    if launcher is not None:
        # The ordinary gateway's import probe now runs inside the allocation.
        with tempfile.TemporaryDirectory(prefix='rpe-node-launcher-') as temp:
            profile = Path(temp)/'PROFILE.json'
            profile.write_bytes(encode(dict(pbs=dict(allocation_dir=temp, compute_storage_sampling=True))))
            subprocess.run([launcher['path'], '--check-imports', '-B',
                            str(Path(spec['transport_root'])/'scripts/run_rpe_pbs_worker.py'),
                            '--profile', str(profile)], check=True, timeout=12,
                           stdout=subprocess.DEVNULL)
    reference = spec['profile']['pbs']['offline_plan']
    exact_file(reference['path'], encode(plan))
    result = pilot.attach_managed(root, spec)
    print(json.dumps(result), flush=True)
    exact_file(directory/'APPLIED.json', encode({'token': spec['token'], 'pilot': result.get('pilot'),
                                               'stopped_before_registration': result.get('stopped_before_registration', False)}))
    return result


def process_inbox(generation):
    """A newer keeper can apply a small assignment packet directly when idle."""
    for directory in sorted((generation/'assignments').glob('*')):
        if (not directory.is_dir() or not re.fullmatch(r'[0-9a-f]{32}', directory.name)
                or (directory/'APPLIED.json').exists() or (directory/'HOLD.json').exists()):
            continue
        try:
            apply(directory, generation=generation)
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
            exact_file(directory/'HOLD.json', encode({'reason': str(error)}))


def apply_command(directory):
    # Check the execution site before touching any files.
    on_compute_node()
    try:
        return apply(directory)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        exact_file(Path(directory)/'HOLD.json', encode({'reason': str(error)}))
        raise


def prepare(run, output, remote_packet, remote_script, instruction):
    """Use a normal prepared RUN and its existing duplicate/owner preflight.

    No controller thread or SSH connection is started by this preparation.
    """
    sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
    from trottertracks.rpe_local0_search import Gateway, digest, fixed_implementation
    from trottertracks.rpe_pbs import PbsManager
    from trottertracks.rpe_pbs_offline import prepare_plan

    run, output = Path(run).resolve(), Path(output).resolve()
    config = read(run/'CONTROLLER_CONFIG.json')
    if Path(config['code_root']).resolve() != ROOT or (run/'LAUNCH.json').exists() or (run/'STOP_REQUESTED.json').exists():
        raise ValueError('Use a new normal Prepared RUN of this fixed version')
    scope, problem, spec = (read(run/name) for name in ('APPLIED_SCOPE.json', 'PROBLEM.json', 'ROUND.requested.json'))
    if (digest(problem) != scope['problem_sha256'] or digest(spec) != scope['round_requested_sha256']):
        raise ValueError('Prepared RUN inputs differ')
    fixed_implementation(config)
    settings = spec['hchain']['pbs_offline_search']
    distributed = deepcopy(spec['executor']['distributed'])
    if len(distributed['pbs']['workers']) != 1 or distributed.get('local_worker') or (distributed.get('relay') or {}).get('workers'):
        raise ValueError('Select exactly one PBS worker in the ordinary Prepare scope')
    if distributed.get('pbs_replacement') or settings.get('retained_pilot'):
        raise ValueError('Use a named reservation or the ordinary managed RUN handoff')
    result = {}

    def prepare_attachment(confirmed_run, confirmed_problem, confirmed_spec):
        plan = prepare_plan(confirmed_run, settings, round_spec=confirmed_spec)
        if plan is None:
            raise ValueError('Independent plan unavailable for this scope')
        distributed['pbs_offline_plan'] = plan
        executor = SimpleNamespace(run_dir=confirmed_run, distributed=distributed,
                                   prior_run_dirs=confirmed_spec['executor'].get('prior_run_dirs', ()))
        manager = PbsManager(executor, distributed['pbs'])
        try:
            host, worker = next(iter(manager.configured.items()))
            existing = list(manager.state['allocations'].values())
            if existing:
                if len(existing) != 1 or existing[0]['status'] != 'INTENT':
                    raise ValueError('Existing allocation intent must be reconciled')
                session = existing[0]['spec']
            else:
                session = manager._submit(host, worker, dict(independent_blocks=True, uncompleted_blocks=1), intent_only=True)
            root = Path(manager.settings['remote_root'])
            validate(root, session, plan)
            launcher = manager.future_storage_launcher or manager.storage_launcher
            packet = dict(root=str(root), spec=session)
            if launcher and session['python'] == launcher['path']:
                packet['launcher'] = launcher
            exact_file(output/'ASSIGNMENT.json', encode(packet))
            exact_file(output/'OFFLINE_PLAN.json', encode(plan))
            exact_file(confirmed_run/'PBS_PARTITION_PLAN.json', encode(plan))
            # Compatibility for a keeper already running the older pinned
            # code: one short control job, no new optimization reservation.
            interpreter = manager.settings['gateway_python']
            if not all(Path(p).is_absolute() for p in (remote_packet, remote_script, interpreter)):
                raise ValueError('Use fixed absolute compute-site paths')
            destination = str(Path(remote_packet)/session['token'])
            job = '\n'.join(['#!/bin/bash', '#PBS -N RPEa'+session['token'][:11],
                            '#PBS -q '+session['resources']['queue'], '#PBS -l select=1:ncpus=1:mem=1gb',
                            '#PBS -l walltime=00:05:00', '#PBS -r n', 'set -eu', 'umask 077',
                            'exec '+shlex.join([interpreter, '-B', remote_script, '--apply-assignment', destination]), ''])
            exact_file(output/'attach.pbs', job.encode())
            exact_file(output/'DELIVERY.json', encode(dict(run=str(confirmed_run), token=session['token'],
                destination=destination, gateway=remote_script, ssh_alias=manager.settings['ssh_alias'])))
            # Treat a deliverable attachment intent as an unresolved owner
            # in older ordinary Start/Resume readers too. No local PID or
            # claim of actual worker execution is recorded.
            invocation = uuid.uuid4().hex
            marker = dict(invocation_id=invocation, pid=None, mode='PBS_FILE_ASSIGNMENT',
                          phase='ASSIGNMENT_PREPARED', token=session['token'], packet=str(output))
            exact_file(confirmed_run/'invocations'/invocation/'LAUNCH.json', encode(marker))
            exact_file(confirmed_run/'LAUNCH.json', encode(marker))
            result.update(status='ASSIGNMENT_PREPARED', token=session['token'], root=str(root), packet=str(output))
        finally:
            manager.lock.close()

    # Preserve the ordinary Start's input, authorization, budget and ownership
    # checks. Its launch callback prepares a durable intent, not a local driver.
    response = Gateway(config, launch=prepare_attachment).handle(
        dict(action='start', run_id=run.name, instruction=instruction))
    if response.get('status') != 'STARTED' or not result:
        raise ValueError('Ordinary Start did not prepare an assignment: '+str(response.get('status')))
    return result


def publish(output, *, legacy_submit=False):
    """Explicit delivery: scp, short shell directory operations, optional qsub.

    A compatible keeper consumes an atomically published directory. For a
    legacy keeper the same packet is applied by the short PBS control job.
    No background reconnect or remote Python is executed by this function.
    """
    output = Path(output).resolve()
    delivery = read(output/'DELIVERY.json')
    packet = read(output/'ASSIGNMENT.json')
    plan = read(output/'OFFLINE_PLAN.json')
    validate(Path(packet['root']), packet['spec'], plan)
    run = Path(delivery['run'])
    marker = read(run/'LAUNCH.json')
    token = delivery['token']
    if (marker.get('mode') != 'PBS_FILE_ASSIGNMENT' or marker['token'] != token
            or token != packet['spec']['token'] or Path(marker['packet']) != output
            or (run/'STOP_REQUESTED.json').exists()):
        raise ValueError('This assignment is no longer the selected launch intent')
    alias, destination = delivery['ssh_alias'], Path(delivery['destination'])
    if (not re.fullmatch(r'[A-Za-z0-9_.-]+', alias) or not destination.is_absolute()
            or not re.fullmatch(r'/[A-Za-z0-9_./-]+', str(destination)) or destination.name != token):
        raise ValueError('Invalid fixed PBS delivery path')
    intent = output/'CONTROL_SUBMIT_STARTED.json'
    if legacy_submit and intent.exists():
        raise FileExistsError('Control qsub was already attempted; reconcile its job ID')
    # A partially copied directory is invisible to the keeper until rename.
    temporary = destination.with_name('.'+token+'.incoming-'+uuid.uuid4().hex)
    ssh = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', alias]
    published = output/'PUBLISHED.json'
    if not published.exists():
        subprocess.run([*ssh, 'umask 077; '+shlex.join(['mkdir', '-p', str(destination.parent)])+
                        ' && '+shlex.join(['mkdir', str(temporary)])], check=True, timeout=20)
        subprocess.run(['scp', '-q', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                        '-o', 'ServerAliveInterval=10', '-o', 'ServerAliveCountMax=2',
                        str(output/'ASSIGNMENT.json'), str(output/'OFFLINE_PLAN.json'),
                        str(output/'attach.pbs'), alias+':'+str(temporary)+'/'], check=True)
        # Never replace an already published packet. A lost reply leaves an
        # unresolved delivery, not permission to submit a different session.
        command = shlex.join(['mv', '-T', '-n', str(temporary), str(destination)])+' && '+shlex.join(['test', '!', '-e', str(temporary)])
        subprocess.run([*ssh, command], check=True, timeout=20)
        exact_file(published, encode(dict(token=token, destination=str(destination))))
    elif read(published) != dict(token=token, destination=str(destination)):
        raise ValueError('Existing publication location differs')
    if legacy_submit:
        # The control job is optional and used only for pinned older keepers.
        # Mark before qsub so a lost reply cannot submit another control job.
        with intent.open('x') as stream:
            json.dump({'token': token}, stream)
        accepted = subprocess.check_output([*ssh, shlex.join(['/opt/pbs/bin/qsub', str(destination/'attach.pbs')])],
                                           text=True, timeout=30).strip()
        exact_file(output/'CONTROL_JOB.json', encode({'job_id': accepted}))
        return dict(status='CONTROL_JOB_SUBMITTED', job_id=accepted, token=token)
    return dict(status='ASSIGNMENT_PUBLISHED', token=token)


def request_stop(output):
    output = Path(output).resolve()
    delivery = read(output/'DELIVERY.json')
    packet = read(output/'ASSIGNMENT.json')
    root, spec = Path(packet['root']), packet['spec']
    validate(root, spec, read(output/'OFFLINE_PLAN.json'))
    run = Path(delivery['run'])
    marker = read(run/'LAUNCH.json')
    if (marker.get('mode') != 'PBS_FILE_ASSIGNMENT' or marker['token'] != spec['token']
            or Path(marker['packet']) != output):
        raise ValueError('Assignment is not the selected RUN intent')
    from time import time
    from trottertracks.rpe_local0_search import write
    write(run/'STOP_REQUESTED.json', dict(reason='USER_REQUESTED_STOP', requested_epoch=time()))
    directory = root/'allocations'/spec['token']
    target = directory/'CONTROL.json'
    temporary = directory/('.CONTROL-'+uuid.uuid4().hex)
    payload = '{"stop":true,"release_when_idle":true}'
    command = ('umask 077; '+shlex.join(['mkdir', '-p', str(directory)])+' && '
               +shlex.join(['printf', '%s\\n', payload])+' > '+shlex.quote(str(temporary))+' && '
               +shlex.join(['mv', '-T', str(temporary), str(target)]))
    subprocess.run(['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                    delivery['ssh_alias'], command], check=True, timeout=20)
    return dict(status='STOP_REQUESTED_DRAINING', token=spec['token'])


def status(output):
    """One explicit read of small receipts; no Python on the login host."""
    output = Path(output)
    delivery = read(output/'DELIVERY.json')
    packet = read(output/'ASSIGNMENT.json')
    root, spec = Path(packet['root']), packet['spec']
    validate(root, spec, read(output/'OFFLINE_PLAN.json'))
    session = root/'allocations'/spec['token']
    paths = [Path(delivery['destination'])/name for name in ('APPLIED.json', 'HOLD.json')]
    paths += [session/name for name in ('SESSION_START.json', 'SESSION_END.json')]
    command = 'for file in '+' '.join(shlex.quote(str(p)) for p in paths)+('; do '
                'printf "\\n%s\\n" "${file##*/}"; '
                'if test -f "$file"; then cat "$file"; else printf "null"; fi; done; printf "\\n"')
    raw = subprocess.check_output(['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                                   delivery['ssh_alias'], command], text=True, timeout=20)
    lines = [line for line in raw.splitlines() if line.strip()]
    # Receipts are single-line JSON, as written by the common gateway.
    if len(lines) != 2*len(paths) or lines[::2] != [path.name for path in paths]:
        raise ValueError('PBS status receipt framing differs')
    return dict(zip(lines[::2], (json.loads(value) for value in lines[1::2])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', type=Path, metavar='RUN')
    mode.add_argument('--apply', type=Path, metavar='PACKET')
    mode.add_argument('--publish', type=Path, metavar='LOCAL_PACKET')
    mode.add_argument('--stop', type=Path, metavar='LOCAL_PACKET')
    mode.add_argument('--status', type=Path, metavar='LOCAL_PACKET')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--remote-packet')
    parser.add_argument('--remote-script')
    parser.add_argument('--instruction')
    parser.add_argument('--legacy-submit', action='store_true')
    args = parser.parse_args()
    if args.apply:
        apply_command(args.apply)
    elif args.publish:
        print(json.dumps(publish(args.publish, legacy_submit=args.legacy_submit)))
    elif args.stop:
        sys.path.insert(0, str(ROOT/'src'))
        print(json.dumps(request_stop(args.stop)))
    elif args.status:
        print(json.dumps(status(args.status)))
    else:
        if not all((args.output, args.remote_packet, args.remote_script, args.instruction)):
            parser.error('Prepare requires --output, --remote-packet, --remote-script and an explicit Start instruction')
        print(json.dumps(prepare(args.prepare, args.output, args.remote_packet, args.remote_script, args.instruction)))


if __name__ == '__main__':
    main()
