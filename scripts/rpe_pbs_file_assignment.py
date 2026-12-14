"""Prepare a PBS-only RUN attachment on RomuTail; apply it inside a PBS allocation.

The login node only receives files and runs short PBS management commands.
The ordinary keeper's attach_managed() remains the ownership authority.
"""
import argparse
from contextlib import contextmanager, nullcontext
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import runpy
import shlex
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import uuid

try:
    from rpe_pbs_paths import offline_controller_command, offline_controller_release, uses_fixed_h2_shot_grid
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    from trottertracks.rpe_pbs_paths import offline_controller_command, offline_controller_release, uses_fixed_h2_shot_grid

try:
    from rpe_pbs_ledger import JOURNAL_OPTIONS, LEDGER_PROTOCOL, QUEUE_NAME, journal_options, ledger_path, read_ledger_location
except ModuleNotFoundError:
    from trottertracks.rpe_pbs_ledger import JOURNAL_OPTIONS, LEDGER_PROTOCOL, QUEUE_NAME, journal_options, ledger_path, read_ledger_location

ROOT = Path(__file__).resolve().parents[1]
SSH_CONNECT_TIMEOUT = 60
SSH_CONNECT_OPTION = f'ConnectTimeout={SSH_CONNECT_TIMEOUT}'


def read(path):
    return json.loads(Path(path).read_bytes())


@contextmanager
def release_selection_lock(root, previous, *, wait=True):
    """Use the same fence for choosing a release target and attaching it."""
    import fcntl
    marker = root/'recovery'/hashlib.sha256(encode(previous)).hexdigest()
    marker.mkdir(parents=True, exist_ok=True)
    with (marker/'OWNER.lock').open('a+b') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError as error:
            raise ValueError('Release successor selection is in progress') from error
        yield marker/'SESSIONS.json'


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


def plan_hosts(plan):
    workers = plan['round'].get('executor', {}).get('distributed', {}).get('pbs', {}).get('workers', [])
    return [worker['host_id'] for worker in workers]


def retired_hosts(update, plan=None):
    """Fixed PLAN hosts that a release update leaves without a successor.

    A lost physical reservation (2026-12-10 H8: node 041 after an NFS stale
    handle) is not replaced. Its last session must have ended exactly, or
    never attached; the remaining hosts can claim every package of the PLAN.
    """
    retired = set((update or {}).get('retired_hosts', ()))
    if plan is not None and retired:
        hosts = set(plan_hosts(plan))
        if not retired < hosts:
            raise ValueError('Retired hosts must be a proper subset of the fixed PLAN hosts')
    return retired


def check_session_hosts(plan, sessions, retired=()):
    hosts = set(plan_hosts(plan))
    return set(sessions) <= hosts and hosts - set(sessions) <= set(retired) and bool(set(sessions) - set(retired))


def crashed_session_host(root, token):
    """The logical host of an exactly crashed (WORKER_ERROR) session, else None."""
    if not isinstance(token, str) or not re.fullmatch(r'[0-9a-f]{32}', token):
        return None
    directory = root/'allocations'/token
    try:
        end, start, spec = (read(directory/name) for name in ('SESSION_END.json', 'SESSION_START.json', 'SPEC.json'))
    except (OSError, ValueError):
        return None
    if (end.get('reason') != 'WORKER_ERROR' or type(end.get('returncode')) is not int or end['returncode'] == 0
            or not start.get('job_id') or spec.get('token') != token):
        return None
    return (spec.get('profile') or {}).get('host_id')


def validate(root, spec, plan):
    if not root.is_absolute() or not re.fullmatch(r'[0-9a-f]{20}', root.name):
        raise ValueError('Expected ordinary PBS RUN namespace')
    import rpe_pbs_pilot as pilot
    requested = (plan.get('round', {}).get('executor', {}).get('distributed') or {}).get('pbs') or {}
    molecule = pilot.run_molecule(root)
    if molecule != requested.get('molecule_directory') or (
            molecule is not None and molecule != plan['problem']['problem'].get('system')):
        raise ValueError('RUN namespace differs from the fixed molecule directory')
    if not re.fullmatch(r'[0-9a-f]{32}', spec['token']):
        raise ValueError('Expected fixed worker session token')
    if bool(spec.get('managed_reservation')) == bool(spec.get('managed_handoff')):
        raise ValueError('Select exactly one existing reservation or RUN handoff')
    settings = plan['settings']
    parts = plan['parts']
    packages = plan['packages']
    hosts = plan_hosts(plan)
    part_ids = [p['id'] for p in parts]
    members = [member for package in packages for member in package['members']]
    if (plan.get('schema') != 'RPE_PBS_OFFLINE_PLAN_V2' or settings.get('mode') != 'independent'
            or plan.get('round', {}).get('science_approved') is not True
            or settings.get('partition_start_requires_contact') or settings.get('partition_handoff')
            or not parts or any(p.get('owner') != 'pbs' for p in parts)
            or len(set(part_ids)) != len(part_ids)
            or len({p['id'] for p in packages}) != len(packages)
            or any(not p['members'] for p in packages)
            or sorted(members) != sorted(part_ids)
            or plan['run_id'] != Path(spec['run_id']).name
            or not spec.get('reason', {}).get('independent_blocks')):
        raise ValueError('Disjoint, fully PBS-owned independent packages are required')
    # Old single-node packets retain their exact one-package contract. The
    # multi-node entry uses one common PLAN, never a copy of the full budget
    # for every host. A worker can claim any compatible package under OWNER.lock.
    if len(hosts) <= 1:
        if len(packages) != 1:
            raise ValueError('A one-node assignment requires one independent package')
    elif (len(set(hosts)) != len(hosts) or len(packages) < len(hosts)
            or spec['profile']['host_id'] not in hosts
            or not plan['round'].get('hchain') or settings.get('file_assignment_shared_stop') is not True):
        raise ValueError('Multi-node assignment requires distinct H-chain hosts and enough independent packages')
    if plan['round'].get('hchain'):
        cases = [cid for part in parts for cid in part.get('case_ids', [])]
        if len(cases) != len(set(cases)):
            raise ValueError('Candidate IDs overlap between independent blocks')
    pbs = spec['profile']['pbs']
    offline_controller_release(plan, pbs)
    if len(hosts) > 1 and pbs.get('file_assignment_shared_stop') is not True:
        raise ValueError('Multi-node worker profile must honor the shared RUN STOP')
    if settings.get('common_controller') is True and pbs.get('offline_common_controller') is not True:
        raise ValueError('Fixed plan requires the common PBS controller')
    if pbs.get('offline_common_controller'):
        # The gateway can also run from a zipapp without trottertracks.
        overlay = pbs.get('offline_controller_overlay') or {}
        if (not re.fullmatch(r'[0-9a-f]{40}', pbs.get('worker_source', ''))
                or not Path(pbs.get('worker_root', '')).is_absolute()
                or Path(pbs['worker_root']) != Path(spec['transport_root'])
                or set(overlay) - {'base_source','q3_adapter'}):
            raise ValueError('Invalid common controller release binding')
    if 'q3_storage_adapter' in pbs:
        adapter = pbs['q3_storage_adapter']
        validate_q3_storage_adapter(adapter)
        expected_route = 'hchain_scoped_q3' if plan['round'].get('hchain') else 'pf_b_pf6'
        if (not pbs.get('offline_common_controller') or adapter['route_kind'] != expected_route
                or expected_route == 'pf_b_pf6' and plan['problem']['problem'].get('system') != 'H4'):
            raise ValueError('Q3 storage update does not match the fixed PBS plan')
    reference = pbs['offline_plan']
    if (reference['sha256'] != hashlib.sha256(encode(plan)).hexdigest()
            or Path(reference['path']) != root/'offline-plans'/(reference['sha256']+'.json')
            or Path(pbs['independent_root']) != root/'independent-search'):
        raise ValueError('Fixed plan bytes and worker namespace differ')


def remote_parents(remote_packet, hosts):
    """A common legacy upload directory or an inbox path for each host."""
    if isinstance(remote_packet, str):
        values = [remote_packet]
    else:
        values = list(remote_packet)
    if len(values) == 1 and '=' not in values[0]:
        parents = dict.fromkeys(hosts, values[0])
    else:
        parents = dict(value.split('=', 1) for value in values)
        if len(parents) != len(values) or set(parents) != set(hosts):
            raise ValueError('Provide one HOST=REMOTE_DIRECTORY for each selected PBS host')
    if any(not Path(path).is_absolute() or not re.fullmatch(r'/[A-Za-z0-9_./-]+', path) for path in parents.values()):
        raise ValueError('Use fixed absolute compute-site packet paths')
    return parents


def validate_fleet(plan, sessions, retired=()):
    """One shared scope, different physical reservations and session tokens."""
    if not check_session_hosts(plan, sessions, retired):
        raise ValueError('Assignment hosts differ from the fixed PLAN')
    if len({spec['token'] for spec in sessions.values()}) != len(sessions):
        raise ValueError('Duplicate PBS session token')
    bindings = [spec['profile']['pbs'] for spec in sessions.values()]
    if any(p.get('offline_common_controller') for p in bindings):
        if any(p.get('adaptive_kappa_rule') != bindings[0].get('adaptive_kappa_rule') for p in bindings):
            raise ValueError('Independent fleet requires one adaptive κ rule')
        releases = {(p.get('worker_source'),p.get('worker_root')) for p in bindings}
        if len(releases) != 1 or not all(p.get('offline_common_controller') is True for p in bindings):
            raise ValueError('Independent fleet requires one common controller release')
        controllers = [offline_controller_release(plan, pbs) for pbs in bindings]
        if len({(row['worker_source'], row['worker_root']) for row in controllers}) != 1:
            raise ValueError('Independent fleet requires one fixed scientific controller')
    named = [s['managed_reservation']['slot'] for s in sessions.values() if 'managed_reservation' in s]
    retained = [s['managed_handoff']['pilot_token'] for s in sessions.values() if 'managed_handoff' in s]
    if len(set(named)) != len(named) or len(set(retained)) != len(retained):
        raise ValueError('Select a distinct physical PBS reservation for each host')
    # Every host can claim every package; reject partial provider placement
    # instead of repeatedly offering work to an ineligible node.
    distributed = plan['round']['executor']['distributed']
    for key in ('preparation_provider_hosts', 'preparation_request_hosts'):
        for name, eligible in (distributed.get(key) or {}).items():
            if not set(sessions) <= set(eligible):
                raise ValueError('Multi-node package pool requires compatible preparation placement: '+name)
    capabilities = distributed.get('host_stage_capabilities') or {}
    required = {stage for stage, cap in distributed.get('preparation', {}).get('budgets', {}).items() if cap}
    if any(plan['round']['max_new_q3_per_method'].values()):
        required.add('q3')
    # A declared stage limitation must not send a whole independent package
    # to a node that cannot finish it. Unrestricted profiles retain the
    # existing ordinary readiness checks.
    for host in sessions:
        if host in capabilities and not required <= set(capabilities[host]):
            raise ValueError('Multi-node package pool has an ineligible stage on host '+host)
    # One molecule's storage limit remains shared, not one quota per node.
    policies = [s['profile'].get('storage_limit') for s in sessions.values()]
    quotas = {(p['limit_bytes'], tuple(sorted(set(p['roots']))), tuple(sorted(set(p.get('sealed_roots', ())))),
               p.get('filesystem_only') is True, p.get('reclaim_start_bytes'), p.get('reclaim_target_bytes'),
               p.get('reclaim_ended_provider_sources') is True)
              for p in policies if p}
    if any(not p for p in policies) or len(quotas) != 1:
        raise ValueError('Multi-node independent search requires the same molecule storage quota, cleanup policy and roots')
    for s in sessions.values():
        policy = s['profile']['storage_limit']
        if not any(Path(s['profile']['pbs']['independent_root']).is_relative_to(Path(root)) for root in policy['roots']):
            raise ValueError('The shared molecule storage quota must include the new RUN')


def on_compute_node():
    job = os.environ.get('PBS_JOBID')
    nodefile = os.environ.get('PBS_NODEFILE')
    if not job or not nodefile:
        raise RuntimeError('Apply the assignment inside an allocated PBS job')
    nodes = {name.split('.')[0].lower() for name in Path(nodefile).read_text().split()}
    if socket.gethostname().split('.')[0].lower() not in nodes:
        raise RuntimeError('Assignment process must run on its allocated compute node')


def pf_input_recovery(root):
    path = Path(root)/'src/trottertracks/pf_provider_recovery.py'
    return runpy.run_path(str(path)) if path.is_file() else None


def h4_saved_signal_repair(root):
    path = Path(root)/'src/trottertracks/rpe_h4_saved_signal_repair.py'
    return runpy.run_path(str(path)) if path.is_file() else None


def verify_fixed_h2_shot_settings(release_root, interpreter, shot_settings):
    # Import the fixed parser in isolation. This command reads metadata
    # only and never runs the optimizer or attaches to the queue.
    parser = (
        'import json, sys; sys.path.insert(0, sys.argv[1]); '
        'from trottertracks.rpe_scaled_shots import settings; '
        'json.dump(settings(json.load(sys.stdin)), sys.stdout)'
    )
    failure = 'The previous fixed H2 controller does not preserve its shot settings'
    try:
        result = subprocess.run([interpreter, '-IB', '-c', parser, str(release_root/'src')],
                                check=True, timeout=30, text=True, capture_output=True,
                                input=json.dumps(shot_settings))
        resolved = json.loads(result.stdout)
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        raise ValueError(failure) from error
    if not isinstance(resolved, dict) or any(
            key not in resolved or encode(resolved[key]) != encode(value) for key, value in shot_settings.items()):
        raise ValueError(failure)


def require_ledger_keeper(generation, job_id):
    try:
        proof = read(Path(generation)/'KEEPER_CAPABILITIES.json')
    except FileNotFoundError as error:
        raise ValueError('The resident PBS keeper does not support local ledgers') from error
    if proof != dict(job_id=job_id, local_ledger_protocol=LEDGER_PROTOCOL):
        raise ValueError('The resident PBS keeper has a different ledger protocol or PBS job')


def verify_assignment_runtime(spec, plan, launcher=None, *, controller_rollover=False, previous=False):
    """Fixed runtime and launcher import checks; callers run on a compute node."""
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
    pbs = spec['profile']['pbs']
    local_ledger = pbs.get('local_ledger') is True
    if local_ledger:
        if not pbs.get('offline_common_controller'):
            raise ValueError('A local ledger needs the common PBS controller')
        worker = Path(spec['python'])
        if worker.suffix == '.pyz':
            from zipfile import ZipFile
            with ZipFile(worker) as bundle:
                if 'trottertracks/rpe_pbs_ledger_lifecycle.py' not in bundle.namelist():
                    raise ValueError('The fixed PBS worker launcher does not support local ledgers')
        elif not (Path(spec['transport_root'])/'src/trottertracks/rpe_pbs_ledger_lifecycle.py').is_file():
            raise ValueError('The fixed PBS worker transport does not support local ledgers')
    if pbs.get('offline_common_controller'):
        release = offline_controller_release(plan, pbs)
        common_root = Path(release['worker_root'])
        legacy_h2 = uses_fixed_h2_shot_grid(plan)
        if legacy_h2 and controller_rollover:
            raise ValueError('The fixed H2 controller uses the stopped RUN resume path')
        entry = ('run_rpe_method_optimizer.py' if plan['round'].get('hchain') else 'run_rpe_schedule_search.py')
        options = ['--check-imports']
        probe = {}
        if 'q3_storage_adapter' in pbs:
            python = Path(spec['python'])
            if python.suffix == '.pyz':
                from zipfile import ZipFile

                bundled_sources = {
                    'rpe_pbs_offline.py': 'rpe_pbs_offline.py',
                    '_pipeline_q3_coordinator.py': 'rpe_q3_coordinator.py',
                    '_collection_q3_worker.py': '_pipeline_pbs_q3_worker.py',
                }
                with ZipFile(python) as bundle:
                    for member, source in bundled_sources.items():
                        name = 'trottertracks/' + member
                        if (name in bundle.namelist()
                                and bundle.read(name) != (Path(pbs['worker_root'])/'src/trottertracks'/source).read_bytes()):
                            raise ValueError('Q3 storage update requires the matching worker launcher: '+name)
            options.append('--check-q3-storage-profile')
            probe['input'] = json.dumps(dict(profile=spec['profile'],
                                             problem=plan['problem'], spec=plan['round']))
        result = subprocess.run(offline_controller_command(plan, pbs, entry, *options),
                       check=True, timeout=30, text=True,
                       stdout=subprocess.PIPE if controller_rollover or local_ledger else subprocess.DEVNULL, **probe)
        if local_ledger and json.loads(result.stdout).get('local_ledger_protocol') != LEDGER_PROTOCOL:
            raise ValueError('The fixed PBS controller does not support the local ledger protocol')
        scoped_preparation = ((plan['round'].get('executor') or {}).get('distributed') or {}).get('preparation')
        if (not previous and (plan['round'].get('hchain') or {}).get('plan')
                and (scoped_preparation or spec['profile'].get('preparation_profiles')
                     or pbs.get('use_common_preparation_adapter'))):
            # This can also be called by a standalone keeper zipapp. Load the
            # verifier from the staged transport and hash the selected controller.
            check = ('import json, sys; sys.path.insert(0, sys.argv[1]); '
                     'from trottertracks.rpe_hchain_scope import verify_node_preparation; '
                     'verify_node_preparation(**json.load(sys.stdin))')
            subprocess.run([settings['interpreter'], '-IB', '-c', check, str(Path(spec['transport_root'])/'src')],
                           input=json.dumps(dict(plan=plan, profile=spec['profile'])), text=True, check=True)
        if shadow := pbs.get('offline_shadow_determination'):
            # Imported evidence is auxiliary SHADOW only. Check it with
            # the fixed interpreter, but do not deny ordinary controller
            # startup: the controller verifies it and disables SHADOW on
            # failure. The fixed PLAN binding above remains mandatory.
            check = ("import json,sys;sys.path.insert(0,sys.argv[1]);"
                     "from trottertracks.rpe_hchain_live_shadow import load_prices;"
                     "load_prices(**json.load(sys.stdin))")
            from trottertracks.rpe_pbs_offline import mapped_paths
            substitutions = sorted(settings.get('path_map', {}).items(), key=lambda item: -len(item[0]))
            hchain = mapped_paths(plan['round']['hchain'], substitutions)
            try:
                subprocess.run([settings['interpreter'], '-IB', '-c', check, str(common_root/'src')],
                               input=json.dumps(dict(settings=shadow, plan_path=hchain['plan']['path'],
                                                     source=hchain['provider_source']['commit'])),
                               text=True, check=True)
            except (OSError, subprocess.SubprocessError) as exc:
                print(json.dumps(dict(event='SHADOW_PREFLIGHT_UNAVAILABLE', reason=str(exc))), file=sys.stderr)
        if legacy_h2:
            verify_fixed_h2_shot_settings(common_root, settings['interpreter'],
                                          plan['problem']['search']['scaled_shots'])
        if controller_rollover:
            from trottertracks.rpe_pbs_attempt_control import CONTROLLER_ROLLOVER_PROTOCOL

            if json.loads(result.stdout).get('controller_rollover_protocol') != CONTROLLER_ROLLOVER_PROTOCOL:
                raise ValueError('The selected controller cannot hand off live attempts')
    if launcher is not None:
        # The ordinary gateway's import probe now runs inside the allocation.
        with tempfile.TemporaryDirectory(prefix='rpe-node-launcher-') as temp:
            profile = Path(temp)/'PROFILE.json'
            profile.write_bytes(encode(dict(pbs=dict(allocation_dir=temp, compute_storage_sampling=True))))
            subprocess.run([launcher['path'], '--check-imports', '-B',
                            str(Path(spec['transport_root'])/'scripts/run_rpe_pbs_worker.py'),
                            '--profile', str(profile)], check=True, timeout=12,
                           stdout=subprocess.DEVNULL)


def verify_release_attachment(root, spec, plan, resume, launcher):
    """Overlap independent import checks and the ordinary ownership fence."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='pbs-release-imports') as pool:
        runtime = pool.submit(verify_assignment_runtime, spec, plan, launcher)
        verify_interrupted_attachment(root, spec, plan, resume, before_publish=runtime.result)


class StoppedResumeCancelled(ValueError):
    """A later user STOP fenced this selected resume before registration."""


def stopped_resume_has_stop(root,spec,resume):
    """A user STOP can be acknowledged even if the new runtime is unavailable."""
    selected=resume['selected']
    if (selected.get(spec['profile']['host_id'])!=spec['token']
            or any(not re.fullmatch(r'[0-9a-f]{32}',token) for token in selected.values())):
        raise ValueError('Stopped resume session set differs')
    for token in selected.values():
        control=root/'allocations'/token/'CONTROL.json'
        if control.is_file() and read(control).get('stop') is True:
            return True
    shared=root/'independent-search/STOP_REQUESTED.json'
    if shared.is_file():
        value=read(shared)
        return value.get('reason')=='USER_REQUESTED_STOP' and value.get('sessions')==selected
    return False


LOCAL_LEDGER_KEEPER_ONLY = 'Local ledger activation requires the resident keeper inbox'


def apply(directory, *, generation=None):
    """No qsub or login-node Python; reuse normal keeper attachment and locks."""
    on_compute_node()
    import rpe_pbs_pilot as pilot

    directory = Path(directory)
    packet = read(directory/'ASSIGNMENT.json')
    root, spec = Path(packet['root']), packet['spec']
    plan = read(directory/'OFFLINE_PLAN.json')
    validate(root, spec, plan)
    local_ledger = spec['profile']['pbs'].get('local_ledger') is True
    if local_ledger and generation is None:
        raise ValueError(LOCAL_LEDGER_KEEPER_ONLY)
    if generation is not None:
        if directory.name != spec['token']:
            raise ValueError('Inbox directory differs from session token')
        generation = Path(generation).resolve()
        if reserved := spec.get('managed_reservation'):
            pool = pilot.reserved_node_pool(root, reserved['slot'])
            token = read(pool/'CURRENT.json')['token']
        else:
            transfer = spec['managed_handoff']
            predecessor = pilot.decode_run_path(root, transfer['namespace'], transfer.get('namespace_path'))
            old = predecessor/'allocations'/pilot.safe_id(transfer['session'])
            pool = pilot.session_pool(predecessor, read(old/'PILOT.json'))
            token = transfer['pilot_token']
        if generation != (pool/'allocations'/pilot.safe_id(token)).resolve():
            raise ValueError('Assignment targets a different physical reservation')
        if local_ledger:
            require_ledger_keeper(generation, os.environ['PBS_JOBID'])
    resume = packet.get('interrupted_resume')
    launcher = packet.get('launcher')
    update = (resume or {}).get('release_update')
    if update is not None and 'launcher' in update and launcher != update['launcher']:
        raise ValueError('Release update launcher selection differs')
    stopped_resume = resume if resume and resume.get('stopped_run') is True else None
    cancelled=False
    if stopped_resume is not None:
        if generation is None:
            raise ValueError('Stopped RUN resume requires the selected keeper inbox')
        cancelled=stopped_resume_has_stop(root,spec,stopped_resume)
        if not cancelled:
            fixed = Path(spec['profile']['pbs']['offline_plan']['path'])
            if (directory/'OFFLINE_PLAN.json').read_bytes() != fixed.read_bytes():
                raise ValueError('Stopped resume OFFLINE_PLAN bytes differ')
            try:
                verify_stopped_attachment(root,spec,plan,stopped_resume,generation,launcher=launcher)
            except StoppedResumeCancelled:
                cancelled=True
        if cancelled:
            # Preserve the newer RUN STOP and let the ordinary managed
            # attachment publish DETACHED_BEFORE_START under its pool locks.
            control=root/'allocations'/spec['token']/'CONTROL.json'
            pilot.atomic(control,dict(pilot.read(control,{}),stop=True,release_when_idle=True))
    if plan['settings'].get('file_assignment_shared_stop') and (root/'independent-search'/'STOP_REQUESTED.json').exists():
        # Do not publish DETACHED_BEFORE_START outside the keeper's pool
        # lock: its claim may be recording SESSION_START concurrently.
        # The ordinary attach/claim path owns the terminal receipt.
        control = root/'allocations'/spec['token']/'CONTROL.json'
        pilot.atomic(control, dict(pilot.read(control, {}), stop=True, release_when_idle=True))
    if resume is not None and stopped_resume is None and update is not None:
        # Runtime imports and ended-ownership validation are independent,
        # read-only with respect to scientific execution. Overlap their
        # latency, but register/launch nothing until BOTH checks succeed.
        # The ownership check still owns the original recovery lock/fence.
        verify_release_attachment(root, spec, plan, resume, launcher)
    elif stopped_resume is None:
        if resume is not None:
            verify_interrupted_attachment(root, spec, plan, resume)
        verify_assignment_runtime(spec, plan, launcher)
    settings = plan['settings']
    code = Path(settings['code_root'])
    provider = plan['round'].get('pf_price_recheck_provider')
    if (provider and not cancelled and not (root/'independent-search/STOP_REQUESTED.json').exists()
            and (pf_recovery := pf_input_recovery(spec['transport_root']))):
        # The same longest-prefix rule as the child controller's path map.
        paths = sorted(settings.get('path_map', {}).items(), key=lambda pair: -len(pair[0]))
        def mapped_path(path):
            for before, after in paths:
                if path == before or path.startswith(before+'/'):
                    return after + path[len(before):]
            return path

        fixed_providers = [(dict(provider, root=mapped_path(provider['root'])), 'pf_provider_inputs')]
        original_entry = plan['round'].get('pf_completion', {}).get('entry')
        if isinstance(original_entry, str) and (base := pf_recovery['base_provider'](provider, mapped_path(original_entry))):
            fixed_providers.append((base, 'pf_base_provider_inputs'))
        for fixed, payload in fixed_providers:
            try:
                pf_recovery['restore_inputs'](fixed, packet.get(payload), evidence_repo=code)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                # A PF dependency shortage is local to that preparation path.
                print('Fixed PF provider recovery held: '+str(error), file=sys.stderr, flush=True)
    if (not cancelled and not (root/'independent-search/STOP_REQUESTED.json').exists()
            and (repair := h4_saved_signal_repair(spec['transport_root']))
            and repair['applies'](plan) and packet.get('h4_saved_signal_objects')):
        try:
            repair['restore_inputs'](root/'independent-search', packet['h4_saved_signal_objects'])
        except (OSError,ValueError,TypeError,subprocess.SubprocessError) as error:
            # The candidate remains held; unrelated exploration can proceed.
            print('Saved H4 signal recovery held: '+str(error),file=sys.stderr,flush=True)
    reference = spec['profile']['pbs']['offline_plan']
    exact_file(reference['path'], encode(plan))
    if stopped_resume is None:
        result = pilot.attach_managed(root, spec)
    elif cancelled:
        result=pilot.attach_managed(root,spec,expected_generation=Path(generation).name)
    else:
        result = pilot.attach_managed(root,spec,
            stopped_previous=stopped_resume['previous'][spec['profile']['host_id']],
            expected_generation=Path(generation).name)
    print(json.dumps(result), flush=True)
    exact_file(directory/'APPLIED.json', encode({'token': spec['token'], 'pilot': result.get('pilot'),
                                               'stopped_before_registration': result.get('stopped_before_registration', False)}))
    return result


def temporary_assignment_error(error):
    return (isinstance(error, (OSError, subprocess.TimeoutExpired)) and not isinstance(error, PermissionError)
            or isinstance(error, RuntimeError) and str(error).startswith('qstat failed:'))


def process_inbox(generation, retries=None):
    """A newer keeper can apply a small assignment packet directly when idle."""
    for directory in sorted((generation/'assignments').glob('*')):
        if (not directory.is_dir() or not re.fullmatch(r'[0-9a-f]{32}', directory.name)
                or (directory/'APPLIED.json').exists() or (directory/'HOLD.json').exists()):
            continue
        if retries and directory in retries and time.monotonic() < retries[directory][0]:
            continue
        try:
            apply(directory, generation=generation)
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
            if temporary_assignment_error(error):
                if retries is not None:
                    delay = min(30, 2*retries.get(directory, (0, 1))[1])
                    retries[directory] = (time.monotonic()+delay, delay)
                print('PBS assignment will retry: '+str(error), file=sys.stderr, flush=True)
                continue
            exact_file(directory/'HOLD.json', encode({'reason': str(error)}))
        if retries is not None:
            retries.pop(directory, None)


def apply_command(directory):
    # Check the execution site before touching any files.
    on_compute_node()
    try:
        return apply(directory)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        if not temporary_assignment_error(error) and str(error) != LOCAL_LEDGER_KEEPER_ONLY:
            # A local-ledger packet is applied by the resident keeper inbox;
            # a HOLD from another caller would make that keeper skip it.
            exact_file(Path(directory)/'HOLD.json', encode({'reason': str(error)}))
        raise


def write_delivery(local, packet, plan, parent, interpreter, remote_script, alias, run, *, reuse_inputs=False):
    session = packet['spec']
    token = session['token']
    if not reuse_inputs and (provider := plan['round'].get('pf_price_recheck_provider')):
        if recovery := pf_input_recovery(ROOT):
            inputs = recovery['delivery_inputs'](provider, ROOT)
            if inputs['blobs']:
                packet = dict(packet, pf_provider_inputs=inputs)
            entry = plan['round'].get('pf_completion', {}).get('entry')
            if base := recovery['base_provider'](provider, entry):
                inputs = recovery['delivery_inputs'](base, ROOT, (recovery['NATIVE_INPUT'],))
                if inputs['blobs']:
                    packet = dict(packet, pf_base_provider_inputs=inputs)
    saved_h4 = packet.get('h4_saved_signal_objects')
    if ((repair := h4_saved_signal_repair(ROOT)) and repair['applies'](plan)
            and repair['needs_delivery'](saved_h4)):
        try:
            if payload := repair['delivery_inputs'](ROOT, saved_h4):
                packet = dict(packet,h4_saved_signal_objects=payload)
        except (OSError,ValueError,subprocess.SubprocessError) as error:
            print('Saved H4 signal delivery held: '+str(error),file=sys.stderr,flush=True)
    exact_file(local/'ASSIGNMENT.json', encode(packet))
    exact_file(local/'OFFLINE_PLAN.json', encode(plan))
    destination = str(Path(parent)/token)
    job = '\n'.join(['#!/bin/bash', '#PBS -N RPEa'+token[:11],
                    '#PBS -q '+session['resources']['queue'], '#PBS -l select=1:ncpus=1:mem=1gb',
                    '#PBS -l walltime=00:05:00', '#PBS -r n', 'set -eu', 'umask 077',
                    'exec '+shlex.join([interpreter, '-B', remote_script, '--apply-assignment', destination]), ''])
    exact_file(local/'attach.pbs', job.encode())
    exact_file(local/'DELIVERY.json', encode(dict(run=str(run), token=token,
        destination=destination, gateway=remote_script, ssh_alias=alias)))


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
    settings = (spec.get('hchain') or {}).get('pbs_offline_search')
    if settings is None:
        settings = spec['executor']['distributed'].get('pbs_offline_search')
        if not settings or settings.get('file_assignment_pbs_only') is not True:
            raise ValueError('Use the explicit historical PBS-only independent setup')
    distributed = deepcopy(spec['executor']['distributed'])
    hosts = [worker['host_id'] for worker in distributed['pbs']['workers']]
    if (not hosts or len(hosts) != len(set(hosts))
            or any(not re.fullmatch(r'[A-Za-z0-9_-]+', host) for host in hosts)
            or distributed.get('local_worker') or (distributed.get('relay') or {}).get('workers')):
        raise ValueError('Select distinct PBS-only workers in the ordinary Prepare scope')
    parents = remote_parents(remote_packet, hosts)
    if not Path(remote_script).is_absolute():
        raise ValueError('Use a fixed absolute compute-site gateway path')
    multi = len(hosts) > 1
    settings = dict(settings)
    if multi:
        settings['file_assignment_shared_stop'] = True
    else:
        settings['packages_per_node'] = 1
        settings.pop('file_assignment_shared_stop', None)
    if distributed.get('pbs_replacement') or settings.get('retained_pilot'):
        raise ValueError('Use a named reservation or the ordinary managed RUN handoff')
    result = {}

    def prepare_attachment(confirmed_run, confirmed_problem, confirmed_spec):
        plan = prepare_plan(confirmed_run, settings, round_spec=confirmed_spec)
        if plan is None:
            raise ValueError('Independent plan unavailable for this scope')
        if multi and len(plan['packages']) < len(hosts):
            raise ValueError('The fixed scope has fewer independent packages than the selected PBS nodes')
        distributed['pbs_offline_plan'] = plan
        executor = SimpleNamespace(run_dir=confirmed_run, distributed=distributed,
                                   prior_run_dirs=confirmed_spec['executor'].get('prior_run_dirs', ()))
        manager = PbsManager(executor, distributed['pbs'])
        try:
            existing = {}
            for row in manager.state['allocations'].values():
                host = row['spec']['profile']['host_id']
                if host not in manager.configured or host in existing or row['status'] != 'INTENT':
                    raise ValueError('Existing allocation intent must be reconciled')
                existing[host] = row['spec']
            root = Path(manager.settings['remote_root'])
            sessions = {}
            for host, worker in manager.configured.items():
                session = existing.get(host)
                if session is None:
                    session = manager._submit(host, worker, dict(independent_blocks=True,
                        uncompleted_blocks=len(plan['packages'])), intent_only=True)
                validate(root, session, plan)
                sessions[host] = session
            if multi:
                validate_fleet(plan, sessions)
            launcher = manager.future_storage_launcher or manager.storage_launcher
            exact_file(confirmed_run/'PBS_PARTITION_PLAN.json', encode(plan))
            # Compatibility for a keeper already running the older pinned
            # code: one short control job per attachment, no new optimization reservation.
            interpreter = manager.settings['gateway_python']
            if not Path(interpreter).is_absolute():
                raise ValueError('Use fixed absolute compute-site paths')
            tokens = {}
            for host, session in sessions.items():
                local = output / host if multi else output
                token = tokens[host] = session['token']
                packet = dict(root=str(root), spec=session)
                if launcher and session['python'] == launcher['path']:
                    packet['launcher'] = launcher
                write_delivery(local, packet, plan, parents[host], interpreter, remote_script,
                               manager.settings['ssh_alias'], confirmed_run)
            if multi:
                exact_file(output/'DELIVERY.json', encode(dict(run=str(confirmed_run), sessions=tokens)))
            # Treat a deliverable attachment intent as an unresolved owner
            # in older ordinary Start/Resume readers too. No local PID or
            # claim of actual worker execution is recorded.
            invocation = uuid.uuid4().hex
            marker = dict(invocation_id=invocation, pid=None, mode='PBS_FILE_ASSIGNMENT',
                          phase='ASSIGNMENT_PREPARED', packet=str(output))
            ownership = {'sessions': tokens} if multi else {'token': next(iter(tokens.values()))}
            marker.update(ownership)
            exact_file(confirmed_run/'invocations'/invocation/'LAUNCH.json', encode(marker))
            exact_file(confirmed_run/'LAUNCH.json', encode(marker))
            result.update(status='ASSIGNMENT_PREPARED', root=str(root), packet=str(output), **ownership)
        finally:
            manager.lock.close()

    # Preserve the ordinary Start's input, authorization, budget and ownership
    # checks. Its launch callback prepares a durable intent, not a local driver.
    response = Gateway(config, launch=prepare_attachment).handle(
        dict(action='start', run_id=run.name, instruction=instruction))
    if response.get('status') != 'STARTED' or not result:
        raise ValueError('Ordinary Start did not prepare an assignment: '+str(response.get('status')))
    return result


def selected_packets(output):
    """Validate the entire local assignment before any network operation."""
    output = Path(output).resolve()
    delivery = read(output/'DELIVERY.json')
    run = Path(delivery['run'])
    marker = read(run/'LAUNCH.json')
    if marker.get('mode') != 'PBS_FILE_ASSIGNMENT' or Path(marker['packet']) != output:
        raise ValueError('Assignment is not the selected RUN intent')
    multi = 'sessions' in delivery
    if multi:
        tokens = delivery['sessions']
        if tokens != marker.get('sessions') or not tokens or any(
                not re.fullmatch(r'[A-Za-z0-9_-]+', host) for host in tokens):
            raise ValueError('Selected multi-node session identities differ')
        paths = [(host, output/host, token) for host, token in tokens.items()]
    else:
        paths = [(None, output, delivery['token'])]
        if marker.get('token') != delivery['token']:
            raise ValueError('Selected session identity differs')
    common = read(run/'PBS_PARTITION_PLAN.json') if multi else None
    packets = []
    roots = set()
    for host, path, token in paths:
        item, packet = read(path/'DELIVERY.json'), read(path/'ASSIGNMENT.json')
        plan = read(path/'OFFLINE_PLAN.json')
        root, spec = Path(packet['root']), packet['spec']
        validate(root, spec, plan)
        if (item['run'] != delivery['run'] or item['token'] != token or spec['token'] != token
                or (multi and (Path(spec['run_id']) != run or spec['profile']['host_id'] != host or plan != common))):
            raise ValueError('Packet does not match the selected RUN or common PLAN')
        alias, destination = item['ssh_alias'], Path(item['destination'])
        if (not re.fullmatch(r'[A-Za-z0-9_.-]+', alias) or not destination.is_absolute()
                or not re.fullmatch(r'/[A-Za-z0-9_./-]+', str(destination)) or destination.name != token):
            raise ValueError('Invalid fixed PBS delivery path')
        roots.add((root, alias))
        packets.append((host, path, item, spec, root))
    if multi:
        if len(roots) != 1:
            raise ValueError('All PBS sessions must share the same RUN namespace and filesystem')
        updates = [(read(path/'ASSIGNMENT.json').get('interrupted_resume') or {}).get('release_update')
                   for _, path, _, _, _ in packets]
        retired = set().union(*(retired_hosts(update, common) for update in updates))
        if len(tokens) < 2 and not retired:
            raise ValueError('Selected multi-node session identities differ')
        validate_fleet(common, {host: spec for host, _, _, spec, _ in packets}, retired)
    return run, multi, packets


def fleet_operation(packets, operation, status, failure_status):
    """Explicit best-effort delivery to every selected session, never a poller."""
    outcomes = {}
    failed = False
    for host, path, delivery, spec, root in packets:
        try:
            outcomes[host] = operation(path, delivery, spec, root)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            failed = True
            outcomes[host] = dict(status='RECONCILIATION_REQUIRED', token=spec['token'], reason=str(error))
    return dict(status=failure_status if failed else status, sessions=outcomes)


def publish(output, *, legacy_submit=False):
    """Explicit delivery: scp, short shell directory operations, optional qsub.

    A compatible keeper consumes an atomically published directory. For a
    legacy keeper the same packet is applied by the short PBS control job.
    No background reconnect or remote Python is executed by this function.
    """
    run, multi, packets = selected_packets(output)
    if (run/'STOP_REQUESTED.json').exists():
        raise ValueError('This assignment is no longer the selected launch intent')
    if legacy_submit and any((read(path/'ASSIGNMENT.json').get('interrupted_resume') or {}).get('stopped_run')
                             for _,path,_,_,_ in packets):
        raise ValueError('Stopped RUN resume requires direct keeper inbox publication')
    def operation(path, delivery, spec, root):
        return publish_one(path, delivery, legacy_submit=legacy_submit, reuse_receipt=multi)
    if multi:
        return fleet_operation(packets, operation, 'CONTROL_JOBS_SUBMITTED' if legacy_submit else 'ASSIGNMENTS_PUBLISHED',
                               'ASSIGNMENT_PUBLICATION_PENDING')
    _, path, delivery, spec, root = packets[0]
    return operation(path, delivery, spec, root)


def publish_packet_files(ssh, output, destination):
    """Resume the exact packet even if the sender lost the publish reply."""
    names = ('ASSIGNMENT.json', 'OFFLINE_PLAN.json', 'attach.pbs')
    temporary = destination.with_name('.'+destination.name+'.incoming-'+uuid.uuid4().hex)
    target = shlex.quote(str(destination))
    pending = shlex.quote(str(temporary))
    # Only read packet bytes in the reconciliation path. The initial transfer
    # still needs only the two short remote shell calls.
    checks = [f'test ! -L {target}', f'cd {target}']
    for name in names:
        checks.extend((f'test -f {name}', f'test ! -L {name}'))
    checks.append(shlex.join(['sha256sum', '--', *names]))
    inspect = ' && '.join(checks)

    def remote(command):
        return subprocess.run([*ssh, command], check=True, timeout=SSH_CONNECT_TIMEOUT + 20,
                              stdout=subprocess.PIPE, text=True).stdout

    def verify(listing):
        expected = []
        for name in names:
            with (output/name).open('rb') as stream:
                expected.append(f"{hashlib.file_digest(stream, 'sha256').hexdigest()}  {name}\n")
        if listing != ''.join(expected):
            raise ValueError('Published PBS assignment differs from the selected packet')

    mkdir = shlex.join(['mkdir', '-p', str(destination.parent)])
    result = remote(f"if test -e {target} || test -L {target}; then {inspect}; "
                    f"else umask 077; {mkdir} && mkdir {pending} && printf 'staged\n'; fi")
    if result != 'staged\n':
        verify(result)
        return
    subprocess.run(['scp', '-q', '-o', 'BatchMode=yes', '-o', SSH_CONNECT_OPTION,
                    '-o', 'ServerAliveInterval=10', '-o', 'ServerAliveCountMax=2',
                    *[str(output/name) for name in names], ssh[-1]+':'+str(temporary)+'/'], check=True)
    # A racing publisher may already have installed the same token.
    rename = shlex.join(['mv', '-T', '-n', str(temporary), str(destination)])
    result = remote(f"if {rename} && test ! -e {pending}; then printf 'published\n'; else {inspect}; fi")
    if result != 'published\n':
        verify(result)


def publish_one(output, delivery, *, legacy_submit, reuse_receipt=False):
    token = delivery['token']
    if (Path(delivery['run'])/'STOP_REQUESTED.json').exists():
        raise ValueError('This assignment is no longer the selected launch intent')
    alias, destination = delivery['ssh_alias'], Path(delivery['destination'])
    intent = output/'CONTROL_SUBMIT_STARTED.json'
    if legacy_submit and intent.exists():
        if reuse_receipt and (output/'CONTROL_JOB.json').is_file():
            return dict(status='CONTROL_JOB_SUBMITTED', job_id=read(output/'CONTROL_JOB.json')['job_id'], token=token)
        raise FileExistsError('Control qsub was already attempted; reconcile its job ID')
    ssh = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', SSH_CONNECT_OPTION, alias]
    published = output/'PUBLISHED.json'
    if not published.exists():
        try:
            publish_packet_files(ssh, output, destination)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
            if isinstance(error, subprocess.CalledProcessError) and error.returncode != 255:
                raise
            if (Path(delivery['run'])/'STOP_REQUESTED.json').exists():
                raise ValueError('This assignment is no longer the selected launch intent') from error
            publish_packet_files(ssh, output, destination)
        exact_file(published, encode(dict(token=token, destination=str(destination))))
    elif read(published) != dict(token=token, destination=str(destination)):
        raise ValueError('Existing publication location differs')
    if legacy_submit:
        # The control job is optional and used only for pinned older keepers.
        # Mark before qsub so a lost reply cannot submit another control job.
        with intent.open('x') as stream:
            json.dump({'token': token}, stream)
        accepted = subprocess.check_output([*ssh, shlex.join(['/opt/pbs/bin/qsub', '-f', str(destination/'attach.pbs')])],
                                           text=True, timeout=SSH_CONNECT_TIMEOUT + 30).strip()
        exact_file(output/'CONTROL_JOB.json', encode({'job_id': accepted}))
        return dict(status='CONTROL_JOB_SUBMITTED', job_id=accepted, token=token)
    return dict(status='ASSIGNMENT_PUBLISHED', token=token)


def request_stop(output):
    run, _, _ = selected_packets(output)
    from trottertracks.rpe_local0_search import locked
    # Gateway.handle may already own the state registry lock. Serialize
    # STOP publication and resume selection on this RUN, not that registry.
    with locked(run):
        return _request_stop_locked(output)


def _request_stop_locked(output):
    run, multi, packets = selected_packets(output)
    from time import time
    from trottertracks.rpe_local0_search import write
    tokens = {spec['profile']['host_id']:spec['token'] for _,_,_,spec,_ in packets}
    stop=run/'STOP_REQUESTED.json'
    invocation=read(run/'LAUNCH.json').get('invocation_id')
    current=read(stop) if stop.exists() else None
    # If an interrupted local resume selected LAUNCH before retiring the
    # old STOP, a subsequent explicit STOP must belong to the new session
    # generation. Never remove/overwrite a science STOP.
    if (current is None or current.get('reason')=='USER_REQUESTED_STOP'
            and (current.get('invocation_id')!=invocation or current.get('sessions')!=tokens)):
        write(stop,dict(reason='USER_REQUESTED_STOP',requested_epoch=time(),
                        invocation_id=invocation,sessions=tokens))
    if multi:
        # Fence the common package pool before detaching individual workers.
        # A generation-specific marker cannot be confused with the old STOP
        # when the user explicitly selects a later same-RUN resume.
        shared_error = None
        try:
            remote_control(packets[0][2]['ssh_alias'], packets[0][4]/'independent-search'/'STOP_REQUESTED.json',
                           encode(dict(reason='USER_REQUESTED_STOP',sessions=tokens)).decode())
        except (OSError, subprocess.SubprocessError) as error:
            shared_error = str(error)
        result = fleet_operation(packets, stop_one, 'STOP_REQUESTED_DRAINING', 'PBS_STOP_DELIVERY_PENDING')
        if shared_error:
            result.update(status='PBS_STOP_DELIVERY_PENDING', shared_stop_error=shared_error)
        return result
    _, path, delivery, spec, root = packets[0]
    return stop_one(path, delivery, spec, root)


def stop_one(output, delivery, spec, root):
    remote_control(delivery['ssh_alias'], root/'allocations'/spec['token']/'CONTROL.json',
                   '{"stop":true,"release_when_idle":true}')
    return dict(status='STOP_REQUESTED_DRAINING', token=spec['token'])


def remote_control(alias, target, payload):
    directory = target.parent
    temporary = directory/('.'+target.name+'-'+uuid.uuid4().hex)
    command = ('umask 077; '+shlex.join(['mkdir', '-p', str(directory)])+' && '
               +shlex.join(['printf', '%s\\n', payload])+' > '+shlex.quote(str(temporary))+' && '
               +shlex.join(['mv', '-T', str(temporary), str(target)]))
    if target.name == 'STOP_REQUESTED.json' and directory.name == 'independent-search':
        # The shared STOP may be a scientific/other hold. Only replace the
        # normal compact USER STOP formats produced by this entry.
        path=shlex.quote(str(target))
        permitted=(shlex.quote('{"reason":"USER_REQUESTED_STOP"}')+'|'
                   +shlex.quote('{"reason":"USER_REQUESTED_STOP","sessions":{')+'*'+shlex.quote('}}'))
        guard=(f'if test -e {path}; then case "$(cat {path})" in '
               f'{permitted}) ;; *) exit 0 ;; esac; fi; ')
        command = (shlex.join(['mkdir','-p',str(directory)])+' && '+
                   shlex.join(['flock','-x','-w','5',str(directory/'STOP.lock'),'sh','-c',guard+command]))
    subprocess.run(['ssh', '-T', '-o', 'BatchMode=yes', '-o', SSH_CONNECT_OPTION,
                    alias, command], check=True, timeout=SSH_CONNECT_TIMEOUT + 20)


def status(output):
    """One explicit read of small receipts; no Python on the login host."""
    output = Path(output).resolve()
    delivery = read(output/'DELIVERY.json')
    if 'sessions' not in delivery:
        # A legacy single packet's status can be read independently of the
        # local launch marker, including after a successor is selected.
        packet = read(output/'ASSIGNMENT.json')
        root, spec = Path(packet['root']), packet['spec']
        validate(root, spec, read(output/'OFFLINE_PLAN.json'))
        return status_one(output, delivery, spec, root)
    _, multi, packets = selected_packets(output)
    if multi:
        report = fleet_operation(packets, lambda *args:status_one(*args,include_allocation_end=True),
                                 'STATUS_READ', 'STATUS_INCOMPLETE')
        def ended(host,row):
            if row.get('SESSION_END.json') is not None:
                return True
            proof = row.get('ALLOCATION_END.json') or {}
            start = row.get('SESSION_START.json') or {}
            applied = row.get('APPLIED.json') or {}
            physical = applied.get('pilot')
            return bool(physical and proof.get('token')==delivery['sessions'][host]
                        and proof.get('physical_token')==physical and proof.get('job_id')==start.get('job_id')
                        and proof.get('job_state') in ('F','X') and proof.get('job_name')=='RPE'+physical[:12])
        report['all_sessions_ended'] = all(ended(host,row) for host,row in report['sessions'].items())
        return report
    _, path, delivery, spec, root = packets[0]
    return status_one(path, delivery, spec, root)


def status_one(output, delivery, spec, root, *, include_allocation_end=False):
    session = root/'allocations'/spec['token']
    paths = [Path(delivery['destination'])/name for name in ('APPLIED.json', 'HOLD.json')]
    paths += [session/name for name in ('SESSION_START.json', 'SESSION_END.json')]
    if include_allocation_end:
        paths.append(session/'ALLOCATION_END.json')
    command = 'for file in '+' '.join(shlex.quote(str(p)) for p in paths)+('; do '
                'printf "\\n%s\\n" "${file##*/}"; '
                'if test -f "$file"; then cat "$file"; else printf "null"; fi; done; printf "\\n"')
    raw = subprocess.check_output(['ssh', '-T', '-o', 'BatchMode=yes', '-o', SSH_CONNECT_OPTION,
                                   delivery['ssh_alias'], command], text=True, timeout=SSH_CONNECT_TIMEOUT + 20)
    lines = [line for line in raw.splitlines() if line.strip()]
    # Receipts are single-line JSON, as written by the common gateway.
    if len(lines) != 2*len(paths) or lines[::2] != [path.name for path in paths]:
        raise ValueError('PBS status receipt framing differs')
    return dict(zip(lines[::2], (json.loads(value) for value in lines[1::2])))


def scheduler_job_status(alias, job_id, pilot_token):
    """Read the exact keeper job from PBS, independently of its worker and spool."""
    if (not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', alias)
            or not re.fullmatch(r'[0-9]+\.[A-Za-z0-9][A-Za-z0-9.-]*', job_id)
            or not re.fullmatch(r'[0-9a-f]{32}', pilot_token)):
        raise ValueError('Expected a configured SSH alias, qualified PBS job ID and physical keeper token')
    ssh = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', SSH_CONNECT_OPTION, alias]
    qstat = shlex.join(['/opt/pbs/bin/qstat', '-x', '-f', '-F', 'json', job_id])
    result = subprocess.run([*ssh, 'id -un && exec '+qstat], capture_output=True, text=True,
                            timeout=SSH_CONNECT_TIMEOUT + 20)
    login, _, payload = result.stdout.partition('\n')
    errors = result.stderr.strip().splitlines()
    if result.returncode and (not errors or not all(
            'Unknown Job Id' in line or 'Job has finished' in line for line in errors)):
        raise RuntimeError('qstat failed: '+result.stderr.strip())
    job = json.loads(payload).get('Jobs', {}).get(job_id) if payload.strip() else None
    if job is None:
        return dict(status='PBS_JOB_UNCONFIRMED', job_id=job_id, job_state=None)
    output = PurePosixPath(job.get('Output_Path', '').split(':', 1)[-1])
    if (not login.strip() or job.get('Job_Owner', '').split('@')[0] != login.strip()
            or job.get('Job_Name') != 'RPE'+pilot_token[:12]
            or output.parts[-3:] != ('allocations', pilot_token, 'PBS.stdout')):
        raise ValueError('PBS job does not match the selected keeper or SSH user')
    state = job['job_state']
    return dict(status='PBS_JOB_ENDED' if state in ('F', 'X') else 'PBS_JOB_OBSERVED',
                job_id=job_id, job_state=state, exec_host=job.get('exec_host'))


def cancel_pbs_job(alias, job_id, pilot_token, *, wait_seconds=60):
    """Explicit operator cancellation; never part of normal STOP or rollover."""
    observed = scheduler_job_status(alias, job_id, pilot_token)
    if observed['status'] != 'PBS_JOB_OBSERVED':
        return dict(observed, cancellation='NOT_SENT')
    if observed['job_state'] == 'E':
        cancellation = 'ALREADY_EXITING'
    elif observed['job_state'] in ('R', 'Q', 'H', 'W', 'S', 'T', 'U'):
        ssh = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', SSH_CONNECT_OPTION, alias]
        command = shlex.join(['/opt/pbs/bin/qdel', job_id])
        try:
            result = subprocess.run([*ssh, command], capture_output=True, text=True,
                                    timeout=SSH_CONNECT_TIMEOUT + 20)
        except (OSError, subprocess.SubprocessError) as error:
            return dict(observed, status='PBS_CANCELLATION_UNCONFIRMED', cancellation='UNCONFIRMED',
                        reason=str(error))
        cancellation = 'ACCEPTED' if result.returncode == 0 else 'UNCONFIRMED'
    else:
        return dict(observed, cancellation='NOT_SENT')
    if cancellation == 'UNCONFIRMED':
        return dict(observed, status='PBS_CANCELLATION_UNCONFIRMED', cancellation=cancellation,
                    reason=result.stderr.strip() or f'qdel exited {result.returncode}')
    deadline = time.monotonic()+wait_seconds
    while True:
        try:
            observed = scheduler_job_status(alias, job_id, pilot_token)
        except (RuntimeError, OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            return dict(observed, status='PBS_CANCELLATION_UNCONFIRMED', cancellation=cancellation,
                        reason=str(error))
        if observed['status'] != 'PBS_JOB_OBSERVED':
            return dict(observed, cancellation=cancellation)
        remaining = deadline-time.monotonic()
        if remaining <= 0:
            return dict(observed, status='PBS_EXIT_PENDING', cancellation=cancellation)
        time.sleep(min(5, remaining))


def adopted_cost_jobs(db, methods):
    """Compact exact-price hints from the already adopted PASS ledger."""
    from fractions import Fraction
    from trottertracks.rpe_method_optimizer import PASS
    best = {}
    columns = {row[1] for row in db.execute('PRAGMA table_info(jobs)')}
    if not {'request','detail','adopted_epoch','completion_sha256'} <= columns:
        return {}  # Older inventories can still be collected without peer hints.
    for job,method,cost,kind in db.execute("""
        SELECT job_id,method,json_extract(request,'$.cost'),json_type(request,'$.cost') FROM jobs
         WHERE state='ACCEPTED' AND adopted_epoch IS NOT NULL
           AND attempt_id IS NOT NULL AND completion_sha256 IS NOT NULL
           AND json_valid(request) AND json_valid(detail)
           AND json_extract(detail,'$.outcome_status') IN (?,?)
        """,(PASS,'PASS')):
        if method not in methods or not re.fullmatch(r'[A-Za-z0-9_-]+',job):
            continue
        try:
            if kind == 'object':
                # The ordinary optimizer writes enc(Fraction), not a decimal
                # or a slash-separated string. Decode both integers exactly.
                pair = json.loads(cost)
                if (set(pair) != {'numerator','denominator'}
                        or type(pair['numerator']) is not int
                        or type(pair['denominator']) is not int
                        or pair['denominator'] <= 0):
                    continue
                value = Fraction(pair['numerator'], pair['denominator'])
            elif kind in ('integer','text') and type(cost) in (int,str):
                value = Fraction(cost)
            else:
                continue
        except (ValueError,ZeroDivisionError,TypeError,KeyError):
            continue
        if value >= 0 and (method not in best or (value,job) < best[method]):
            best[method] = value,job
    return {method:row[1] for method,row in sorted(best.items())}


def peer_cost_jobs(inventory, plan, root, update):
    """Use only the same RUN's other settled packages, at the update boundary."""
    if not update.get('share_peer_costs'):
        return {}
    if not plan['round'].get('hchain') or len(plan['packages']) < 2:
        return {}
    packages = inventory['packages']
    methods = set(plan['round']['methods'])
    result = {}
    for target in sorted(packages):
        jobs = []
        for package,row in sorted(packages.items()):
            if package == target:
                continue
            for method,job in sorted(row.get('adopted_cost_jobs', {}).items()):
                if method not in methods or not re.fullmatch(r'[A-Za-z0-9_-]+', job):
                    raise ValueError('Invalid peer incumbent job identity')
                jobs.append(str(root/'independent-search'/'parts'/package/'jobs'/method/job))
        result[target] = jobs
    return result


def ended_inventory(plan_path, sessions, *, retry_stopped_preparation=(), ownership_only=False,
                    retired=(), recover_rollover=False):
    """Explicit compute-node-only final inventory; never marks results imported.

    The parent RUN has no central queue. Inspect every durable package after
    *all* its session owners have ended, and retain unsettled attempts verbatim.
    """
    on_compute_node()
    import fcntl
    import sqlite3
    from contextlib import closing
    import rpe_pbs_pilot as pilot

    plan_path = Path(plan_path).resolve()
    plan = read(plan_path)
    sha = hashlib.sha256(encode(plan)).hexdigest()
    root = plan_path.parent.parent
    if (plan_path != root/'offline-plans'/(sha+'.json') or not check_session_hosts(plan, sessions, retired)
            or len(set(sessions.values())) != len(sessions)):
        raise ValueError('Final inventory must identify the fixed PLAN and every selected host')
    records, specs = {}, {}
    for host, token in sessions.items():
        if not re.fullmatch(r'[0-9a-f]{32}', token):
            raise ValueError('Invalid session token')
        directory = root/'allocations'/token
        # A partial publication may never reach a keeper. After the shared
        # STOP AND the exact per-session STOP exist, reconcile a provably
        # unregistered token under the same local pool lock as attachment.
        # No PBS reservation is altered; a late attachment sees the fence.
        if (not (directory/'SESSION_END.json').exists()
                and plan['settings'].get('file_assignment_shared_stop') is True
                and (root/'independent-search'/'STOP_REQUESTED.json').is_file()):
            with pilot.managed_pool_locks(pilot.managed_pool(root,host)):
                control = pilot.read(directory/'CONTROL.json', {})
                if (control.get('stop') is True
                        and not any((directory/name).exists() for name in
                                    ('SPEC.json','PILOT.json','SESSION_START.json','SESSION_END.json'))
                        and not (pilot.managed_pool(root,host)/'ORIGIN.json').exists()):
                    pilot.stop_session(directory)
        end_path = directory/'SESSION_END.json'
        end = read(end_path) if end_path.is_file() else None
        if end is None and all(
                (directory/name).is_file() for name in ('SPEC.json','PILOT.json','SESSION_START.json')):
            # A walltime/physical-node exit can kill the keeper before it
            # writes SESSION_END. Use the existing positive scheduler-end
            # receipt, never presume termination merely from missing files.
            spec = specs[host] = read(directory/'SPEC.json')
            validate(root,spec,plan)
            start, binding = (read(directory/name) for name in ('SESSION_START.json','PILOT.json'))
            if spec['token'] != token or spec['profile']['host_id'] != host or binding.get('managed_host') != host:
                raise ValueError('Final inventory session identity differs')
            physical = binding['token']
            proof_path = directory/'ALLOCATION_END.json'
            proof = read(proof_path) if proof_path.is_file() else None
            if proof is None:
                observed = pilot.physical(pilot.session_pool(root,binding),physical,force=True)
                if observed.get('job_id') == start.get('job_id'):
                    proof = pilot.gateway.record_scheduler_end(directory,observed['job_id'],
                        observed.get('scheduler') or {},physical_token=physical)
            if pilot.gateway.matches_scheduler_end(proof, token, physical, start.get('job_id')):
                records[host]=dict(session=token,session_start=start,session_end=None,pilot=binding,
                                   allocation_end=proof,control=pilot.read(directory/'CONTROL.json', {}))
                continue
        if end is None:
            raise FileNotFoundError(end_path)
        if end.get('reason') == 'DETACHED_BEFORE_START':
            # A positively acknowledged STOP before attachment is not a
            # scientific attempt. It has no physical session to hand off.
            if ((directory/'SESSION_START.json').exists()
                    or not read(directory/'CONTROL.json').get('stop')):
                raise ValueError('Detached session has contradictory launch evidence: '+host)
            if (directory/'SPEC.json').exists():
                spec = specs[host] = read(directory/'SPEC.json')
                validate(root, spec, plan)
                if spec['token'] != token or spec['profile']['host_id'] != host:
                    raise ValueError('Detached session identity differs: '+host)
            records[host] = dict(session=token, session_start=None, session_end=end, pilot=None,
                                 detached_before_start=True)
            continue
        spec = specs[host] = read(directory/'SPEC.json')
        validate(root, spec, plan)
        if spec['token'] != token or spec['profile']['host_id'] != host:
            raise ValueError('Final inventory session identity differs')
        start, binding = (read(directory/name) for name in ('SESSION_START.json','PILOT.json'))
        if (end.get('reason') not in ('WORKER_EXIT', 'WORKER_ERROR') or not start.get('job_id')
                or type(end.get('returncode')) is not int
                or (end['reason']=='WORKER_EXIT') != (end['returncode']==0)
                or binding.get('managed_host') != host or not binding.get('token')):
            raise ValueError('Session does not have paired worker termination evidence: '+host)
        records[host] = dict(session=token, session_start=start, session_end=end, pilot=binding,
                             control=pilot.read(directory/'CONTROL.json', {}))
    if len(sessions) > 1 and set(specs) == set(sessions):
        validate_fleet(plan, specs, retired)
    pilots = [r['pilot']['token'] for r in records.values() if r['pilot'] is not None]
    if len(set(pilots)) != len(pilots):
        raise ValueError('Final inventory does not identify distinct reservations')
    coverage_path = root/'independent-search'/'COVERAGE.json'
    coverage = read(coverage_path).get('parts', {}) if coverage_path.is_file() else {}
    packages = {}
    # A same-RUN release update resumes the very same queues. Its inventory
    # reacquires every OWNER lock and inspects queue ownership, unresolved
    # attempts, technical holds and peer hints, but skips the Q3 charge
    # history (5 ms per accepted job, 8-16 min on 2026-12-10 H4/H6/H8).
    # Those charges only size a finite budget for a new RUN's predecessor
    # refs; production budgets are UNLIMITED (2026-12-09/10) and the resumed
    # scientific child independently validates its whole history. A shared
    # RUN STOP selects the full inventory used for a new-RUN handoff.
    # A retired host's never-attached successor has no session to drain.
    drained = {host: row for host, row in records.items()
               if not (host in retired and row.get('detached_before_start'))}
    controls = [row.get('control', {}) for row in drained.values()]
    from trottertracks.rpe_pbs_pending_q3 import release_target
    update = release_target(controls[0]) if controls else None
    same_run_release = (not ownership_only and update is not None
                        and not (root/'independent-search/STOP_REQUESTED.json').exists()
                        and all(control.get('stop') is True and release_target(control) == update
                                for control in controls))
    # A zipapp has no sibling source tree. The package's fixed runtime on
    # this compute node supplies the same history reader used by the child.
    if plan.get('round', {}).get('hchain'):
        code = ROOT if (ROOT/'scripts/rpe_hchain_pbs_history.py').is_file() else Path(plan['settings']['code_root'])
        sys.path[:0] = [str(code/'src'), str(code/'scripts')]
    unsettled = {'ASSIGNED','STARTING','RUNNING','UNKNOWN','COMPLETED_PENDING_TRANSFER'}
    for unit in plan['packages']:
        package = unit['id']
        if not re.fullmatch(r'[0-9a-f]{20}', package):
            raise ValueError('Invalid package identity')
        part = root/'independent-search'/'parts'/package
        record = dict(counts={}, unresolved=[], coverage=coverage.get(package, {}))
        if part.is_dir() and not any(part.iterdir()):
            # A process can create the package directory just before it
            # acquires OWNER.lock. After every session has ended, an empty
            # directory contains no scientific attempt or checkpoint.
            record['unstarted'] = True
        elif part.is_dir():
            with (part/'OWNER.lock').open('rb') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if ownership_only:
                    from trottertracks.rpe_pbs_file_pack import local_live_owner
                    from trottertracks.rpe_pbs_offline import poller_lock_held
                    if local_live_owner(part):
                        raise ValueError('Stopped resume controller still exists: '+package)
                    for name in ('FAST_DRIVER.lock', 'worker/WORKER.lock'):
                        if poller_lock_held(part/name):
                            raise BlockingIOError('Stopped resume lock still held: '+str(part/name))
                location = read_ledger_location(part, retry=True)
                if location and location['mode'] == 'LOCAL' and location['state'] == 'ACTIVE':
                    from trottertracks.rpe_pbs_ledger_lifecycle import _same_job, drain_local_journal, recover_dead_ledger
                    if _same_job(location):
                        drain_local_journal(part, location)
                    elif any(item['session'] == location.get('session') for item in records.values()):
                        recover_dead_ledger(part, location)
                queue = ledger_path(part, write=False, retry=True)
                if queue.is_file():
                    with closing(sqlite3.connect(queue.as_uri()+'?mode=ro', uri=True, timeout=10)) as db:
                        db.execute('PRAGMA query_only=ON')
                        if queue != part/'distributed'/QUEUE_NAME:
                            from trottertracks.rpe_pbs_ledger_journal import require_flushed_snapshot
                            db.execute('BEGIN')
                            require_flushed_snapshot(db)
                        for method, state, count in db.execute('SELECT method,state,count(*) FROM jobs GROUP BY 1,2'):
                            record['counts'].setdefault(method, {})[state] = count
                        if not ownership_only and plan['round'].get('hchain') and len(plan['packages']) > 1:
                            record['adopted_cost_jobs'] = adopted_cost_jobs(db, set(plan['round']['methods']))
                        if any(state not in unsettled | {'QUEUED','ACCEPTED','CANCELLED'}
                               for states in record['counts'].values() for state in states):
                            raise ValueError('Unknown queue state in package '+package)
                        for jid, method, state, attempt, request_sha in db.execute(
                                "SELECT job_id,method,state,attempt_id,request_sha256 FROM jobs "
                                "WHERE state IN ('ASSIGNED','STARTING','RUNNING','UNKNOWN','COMPLETED_PENDING_TRANSFER')"):
                            record['unresolved'].append(dict(job_id=jid, method=method, state=state,
                                attempt_id=attempt, request_sha256=request_sha))
                        if (plan.get('round', {}).get('hchain') and (part/'ROUND.json').is_file()
                                and any(r['state']=='UNKNOWN' and not r['method'].startswith('PREPARATION:')
                                        for r in record['unresolved'])):
                            from trottertracks.rpe_q3_recovery import coverage_holds, retry_reason, validation_hold
                            holds = [r for r in coverage_holds(part, db)
                                     if r['state']=='UNKNOWN' and (retry_reason(r['reason']) or validation_hold(r['reason']))]
                            keys = {(r['job_id'], r['attempt_id'], r['request_sha256']) for r in holds}
                            record['technical_q3_holds'] = holds
                            record['unresolved'] = [r for r in record['unresolved']
                                if (r['job_id'], r['attempt_id'], r['request_sha256']) not in keys]
                        if any(r['state']=='UNKNOWN' and r['method'].startswith('PREPARATION:')
                               for r in record['unresolved']):
                            from trottertracks.rpe_q3_recovery import ended_preparation_holds
                            preparations = list(ended_preparation_holds(
                                part, db, records, legacy_pf=not plan.get('round', {}).get('hchain'),
                                retry_stopped_preparation=retry_stopped_preparation))
                            if preparations:
                                record['technical_preparation_holds'] = preparations
                                keys = {(r['job_id'],r['attempt_id'],r['request_sha256']) for r in preparations}
                                record['unresolved'] = [r for r in record['unresolved']
                                    if (r['job_id'],r['attempt_id'],r['request_sha256']) not in keys]
                        if same_run_release and update.get('handoff_completed_q3') is True:
                            from trottertracks.rpe_pbs_pending_q3 import MARKER, recover_rollover_q3, verify
                            db.row_factory = sqlite3.Row
                            for pending in list(record['unresolved']):
                                if (pending['state'] not in ('RUNNING','COMPLETED_PENDING_TRANSFER')
                                        or pending['method'].startswith('PREPARATION:')
                                        and update.get('handoff_completed_preparations') is not True):
                                    continue
                                try:
                                    row = dict(db.execute('SELECT * FROM jobs WHERE job_id=?',
                                                          (pending['job_id'],)).fetchone())
                                    row['request'] = json.loads(row['request'])
                                    if row['adopted_epoch'] is not None:
                                        raise ValueError('Pending Q3 already adopted')
                                    tokens = {t for h,t in sessions.items() if h not in retired}
                                    if recover_rollover and not pending['method'].startswith('PREPARATION:'):
                                        from trottertracks.rpe_q3_worker import safe_id
                                        path = part/'worker'/safe_id(row['job_id'])/safe_id(row['attempt_id'])
                                        if not (path/MARKER).exists():
                                            recover_rollover_q3(part, row, tokens, update)
                                    proof = verify(part, row, sessions=tokens, update=update)
                                except (OSError, ValueError, TypeError, KeyError) as error:
                                    record.setdefault('pending_q3_handoff_holds', []).append(
                                        dict(pending, reason=str(error), missing_receipt=isinstance(error, FileNotFoundError)))
                                    continue
                                record.setdefault('successor_q3_deliveries', []).append(
                                    {k: proof[k] for k in ('token','job_id','attempt_id','request_sha256','completion_sha256')})
                                record['unresolved'].remove(pending)
                            db.row_factory = None
                        if record['unresolved'] and (not ownership_only or retired):
                            # Attribute each open attempt to its exact session;
                            # only a crashed session's own attempts may wait for
                            # its same-reservation successor (release_update).
                            record['unresolved_owner_sessions'] = [
                                (pilot.read(part/'worker'/r['job_id']/r['attempt_id']/'PBS_ATTEMPT_OWNER.json', {}) or {}
                                 ).get('token') if all(isinstance(r.get(k), str) and re.fullmatch(r'[A-Za-z0-9_-]+', r[k])
                                                        for k in ('job_id', 'attempt_id')) else None
                                for r in record['unresolved']]
                        has_events = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='events'").fetchone()
                        charged_retries = has_events and db.execute(
                            "SELECT 1 FROM events WHERE event='Q3_TECHNICAL_REQUEUED' "
                            "AND json_extract(detail,'$.charged')>0 LIMIT 1").fetchone()
                    if (not ownership_only and not same_run_release and plan.get('round',{}).get('hchain')
                            and not record['unresolved']):
                        # Expose compact accounting, not a raw import or a
                        # scientific recalculation. The child checks it again.
                        import rpe_hchain_pbs_history as history
                        accepted_q3 = any(not method.startswith('PREPARATION:') and counts.get('ACCEPTED',0)
                                          for method,counts in record['counts'].items())
                        if charged_retries and not (part/'ROUND.json').is_file():
                            raise ValueError('Charged Q3 retries are missing their fixed ROUND: '+package)
                        if (accepted_q3 or charged_retries or record.get('technical_q3_holds')) and (part/'ROUND.json').is_file():
                            accepted_holds = []
                            record['q3_charges'] = history.charge_inventory(part, accepted_validation_holds=accepted_holds)
                            if accepted_holds:
                                record.setdefault('technical_q3_holds', []).extend(accepted_holds)
                        elif not accepted_q3:
                            record['q3_charges'] = {}
                elif any((part/name).exists() for name in ('jobs','worker','PROGRESS.jsonl','ROUND_RESULT.json')):
                    raise ValueError('Package has execution evidence but no queue: '+package)
                else:
                    record['unstarted'] = True
        else:
            record['unstarted'] = True
        packages[package] = record
    # A final inventory is ownership evidence only. Preserve original results
    # and use normal result adoption/collection independently before handoff.
    result=dict(status='HOLD' if any(r['unresolved'] for r in packages.values()) else 'PASS',
                namespace=root.name, plan_sha256=sha, sessions=records, packages=packages)
    if ownership_only:result['ownership_only']=True
    if same_run_release:result['same_run_release']=True  # never a new-RUN predecessor
    return result


def runtime_inputs(update):
    """Return sparse paths and historical inputs carried by a fixed release."""
    inputs = update.get('runtime_inputs', {})
    if not isinstance(inputs, dict) or set(inputs) - {'extra_files', 'git_inputs'}:
        raise ValueError('Invalid fixed runtime inputs')
    files, locators = inputs.get('extra_files', []), inputs.get('git_inputs', [])

    def relative(value):
        return (isinstance(value, str) and bool(value) and value != '.'
                and not PurePosixPath(value).is_absolute() and '..' not in PurePosixPath(value).parts
                and str(PurePosixPath(value)) == value)

    if (not isinstance(files, list) or not all(relative(path) for path in files)
            or not isinstance(locators, list) or not all(
                isinstance(row, dict) and set(row) == {'commit', 'path'} and relative(row['path'])
                and isinstance(row['commit'], str) and re.fullmatch(r'[0-9a-f]{40}', row['commit'])
                for row in locators)):
        raise ValueError('Expected fixed runtime files and Git input locators')
    return files, locators


def validate_q3_storage_adapter(adapter):
    if (not isinstance(adapter, dict)
            or set(adapter) != {'route_kind', 'previous_commit', 'adapter_root', 'adapter_manifest'}
            or adapter['route_kind'] not in ('hchain_scoped_q3', 'pf_b_pf6')
            or not isinstance(adapter['previous_commit'], str)
            or not re.fullmatch(r'[0-9a-f]{40}', adapter['previous_commit'])
            or not isinstance(adapter['adapter_root'], str)
            or not Path(adapter['adapter_root']).is_absolute()):
        raise ValueError('Invalid fixed Q3 storage adapter')
    manifest = adapter['adapter_manifest']
    if (not isinstance(manifest, dict) or set(manifest) != {'commit', 'files'}
            or not isinstance(manifest['commit'], str) or not re.fullmatch(r'[0-9a-f]{40}', manifest['commit'])
            or manifest['commit'] == adapter['previous_commit'] or not isinstance(manifest['files'], dict)):
        raise ValueError('Invalid Q3 storage adapter manifest')
    required = ('scripts/rpe_hchain_q3.py' if adapter['route_kind'] == 'hchain_scoped_q3'
                else 'src/trottertracks/rpe_q3_evidence.py')
    if (not {'scripts/run_rpe_optimizer_q3_job.py', required} <= manifest['files'].keys()
            or any(not isinstance(name, str) or not name or str(PurePosixPath(name)) != name
                   or PurePosixPath(name).is_absolute() or '..' in PurePosixPath(name).parts
                   or not isinstance(sha, str) or not re.fullmatch(r'[0-9a-f]{64}', sha)
                   for name, sha in manifest['files'].items())):
        raise ValueError('Q3 storage adapter source hashes are incomplete')


def validate_release_update(update):
    """Validate operational transport, queue supply, and storage updates."""
    if (not isinstance(update, dict)
            or set(update) - {'worker_source', 'worker_root', 'launcher', 'controller_supply', 'share_peer_costs',
                              'q3_drain_grace_seconds','compile_drain_grace_seconds','storage_limit',
                              'keep_running_attempts', 'keeper_handoff', 'runtime_inputs', 'q3_storage_adapter',
                              'concurrent_packages', 'retired_hosts', 'use_common_preparation_adapter', 'shadow_determination',
                              'handoff_completed_q3', 'handoff_completed_preparations',
                              'keep_common_preparation_adapter', 'local_ledger', 'adaptive_kappa_rule', 'phase1_screening'} - JOURNAL_OPTIONS.keys()
            or not re.fullmatch(r'[0-9a-f]{40}', update.get('worker_source', ''))
            or not Path(update.get('worker_root', '')).is_absolute()):
        raise ValueError('Use an explicit fixed common transport release')
    if 'adaptive_kappa_rule' in update:
        try:
            from rpe_pbs_paths import adaptive_kappa_percent
        except ImportError:
            from trottertracks.rpe_pbs_paths import adaptive_kappa_percent
        adaptive_kappa_percent(update)
    if 'local_ledger' in update and type(update['local_ledger']) is not bool:
        raise ValueError('Local ledger selection must be explicitly boolean')
    journal_options({key: update[key] for key in JOURNAL_OPTIONS.keys() & update.keys()})
    live_keys = {'worker_source','worker_root','keep_running_attempts','runtime_inputs'}
    if 'keeper_handoff' in update:
        if (type(update['keeper_handoff']) is not int or update['keeper_handoff'] != 1
                or update.get('keep_running_attempts') is not True):
            raise ValueError('Keeper handoff requires the live receipt protocol v1')
        live_keys.update(('keeper_handoff','retired_hosts'))
    if 'keep_running_attempts' in update and (
            update['keep_running_attempts'] is not True or set(update) - live_keys):
        raise ValueError('A live controller update changes only the controller and its local poller')
    if 'handoff_completed_q3' in update and (
            update['handoff_completed_q3'] is not True or update.get('q3_storage_adapter')):
        raise ValueError('Completed Q3 handoff requires a same-reservation release with unchanged Q3 storage')
    if 'handoff_completed_preparations' in update and (
            update['handoff_completed_preparations'] is not True or update.get('handoff_completed_q3') is not True):
        raise ValueError('Completed preparation handoff requires the ordinary completed Q3 release protocol')
    if 'use_common_preparation_adapter' in update and (
            (update['use_common_preparation_adapter'] is not True
             and update['use_common_preparation_adapter'] not in ('compile_audit', 'compile_audit_signal_mapper')) or 'q3_storage_adapter' in update):
        raise ValueError('A preparation-only release must preserve the fixed Q3 adapter')
    if 'keep_common_preparation_adapter' in update and (
            update['keep_common_preparation_adapter'] is not True
            or 'use_common_preparation_adapter' in update or 'q3_storage_adapter' in update
            or 'shadow_determination' in update):
        raise ValueError('Controller-only update must preserve the current preparation and Q3 adapters')
    runtime_inputs(update)
    if 'shadow_determination' in update:
        from trottertracks.rpe_hchain_live_shadow import validate_shadow_settings
        validate_shadow_settings(update['shadow_determination'])
    if 'concurrent_packages' in update and (type(update['concurrent_packages']) is not int
                                            or update['concurrent_packages'] < 1):
        raise ValueError('Concurrent packages must be a positive integer')
    if 'retired_hosts' in update:
        retired = update['retired_hosts']
        if (not isinstance(retired, list) or not retired or retired != sorted(set(retired))
                or any(not isinstance(host, str) or not re.fullmatch(r'[A-Za-z0-9_.-]+', host) for host in retired)):
            raise ValueError('Retired hosts must be a sorted list of distinct logical hosts')
    if 'q3_storage_adapter' in update:
        adapter = update['q3_storage_adapter']
        validate_q3_storage_adapter(adapter)
        runtime, adapter_root = Path(update['worker_root']), Path(adapter['adapter_root'])
        if runtime.is_relative_to(adapter_root) or adapter_root.is_relative_to(runtime):
            raise ValueError('Use separate fixed transport and Q3 adapter directories')
    if 'launcher' in update:
        launcher = update['launcher']
        if (not isinstance(launcher, dict) or set(launcher) != {'path', 'sha256'}
                or not Path(launcher['path']).is_absolute()
                or not re.fullmatch(r'[0-9a-f]{64}', launcher['sha256'])):
            raise ValueError('Invalid fixed release launcher')
    for field in ('q3_drain_grace_seconds','compile_drain_grace_seconds'):
        if field in update and (type(update[field]) is not int or update[field] < 0):
            raise ValueError('Release interruption grace must be a nonnegative integer: '+field)
    if 'share_peer_costs' in update and type(update['share_peer_costs']) is not bool:
        raise ValueError('Peer cost sharing must be explicitly boolean')
    if 'storage_limit' in update:
        quota = update['storage_limit']
        fields = {'limit_bytes','reclaim_start_bytes','reclaim_target_bytes'}
        if (not isinstance(quota,dict) or set(quota)!=fields
                or any(type(quota[k]) is not int for k in fields)
                or not 0 <= quota['reclaim_target_bytes'] < quota['reclaim_start_bytes'] < quota['limit_bytes']):
            raise ValueError('Storage update requires explicit ordered integer byte watermarks')
    supply = update.get('controller_supply', {})
    flags = {'controller_parallel', 'controller_queue_first', 'live_ready_refill'}
    counts = {'ready_queue_waves', 'live_readiness_max_workers'}
    if (not isinstance(supply, dict) or set(supply) - flags - counts
            or any(type(supply[k]) is not bool for k in flags & supply.keys())
            or any(type(supply[k]) is not int or supply[k] < 1 for k in counts & supply.keys())):
        raise ValueError('Invalid execution-only controller supply settings')


def release_binding(root, host, binding, start):
    import rpe_pbs_pilot as pilot
    if (binding.get('managed_host') != host or not re.fullmatch(r'[0-9a-f]{32}', binding.get('token',''))
            or not isinstance(start.get('job_id'), str) or not start['job_id']):
        raise ValueError('Release update requires the original started reservation')
    pool = pilot.session_pool(root, binding)
    if not pilot.named_reservation_pool(pool):
        raise ValueError('Release update requires an existing named reservation')
    return dict(slot=pool.name, token=binding['token'], job_id=start['job_id'])


def release_update_bindings(inventory, plan, root, previous, update, *, predecessors=()):
    from trottertracks.rpe_pbs_pending_q3 import release_target
    retired = retired_hosts(update, plan)
    options = dict(predecessors=predecessors) if predecessors else {}
    check_interrupted_inventory(inventory, plan, root, previous, release_update=True, retired=retired, **options)
    for host, row in inventory['sessions'].items():
        if host in retired:
            continue  # no successor; check_interrupted_inventory proved its end
        control = row.get('control')
        if not isinstance(control,dict) or (control.get('stop') is True and release_target(control) != update):
            raise ValueError('Release update inventory encounters a permanent session STOP')
    return {host: release_binding(root, host, row['pilot'], row['session_start'])
            for host, row in inventory['sessions'].items() if host not in retired}


def updated_worker_spec(before, token, update, *, peers=None, plan=None):
    """Only the operational transport may change; the fixed PLAN is untouched."""
    validate_release_update(update)
    result = deepcopy(before)
    pbs = result['profile']['pbs']
    if pbs.get('offline_common_controller') is not True:
        raise ValueError('Release update requires an already selected common controller')
    if plan is not None and uses_fixed_h2_shot_grid(plan):
        previous = offline_controller_release(plan, pbs)
        pbs['offline_fixed_controller'] = {key: previous[key] for key in ('worker_root', 'worker_source')}
    price_only = update.get('use_common_preparation_adapter') in ('compile_audit', 'compile_audit_signal_mapper')
    if update.get('keep_common_preparation_adapter') or price_only:
        previous_preparation = pbs.get('preparation_common_release') or {k: pbs[k] for k in ('worker_source', 'worker_root')}
    if update.get('keep_common_preparation_adapter'):
        if (pbs.get('use_common_preparation_adapter') is not True
                and pbs.get('use_common_preparation_adapter') not in ('compile_audit', 'compile_audit_signal_mapper')):
            raise ValueError('Keep preparation requires an existing common preparation adapter')
        pbs.setdefault('preparation_common_release', previous_preparation)
    elif update.get('use_common_preparation_adapter'):
        # An explicit preparation update selects the new release, not a
        # controller-only pin left by a prior handoff.
        pbs.pop('preparation_common_release', None)
    if price_only:
        # Retain the actual spectral transport across a price-only handoff.
        pbs.setdefault('preparation_signal_release', previous_preparation)
    elif update.get('use_common_preparation_adapter') is True:
        pbs.pop('preparation_signal_release', None)
    if pbs.get('offline_phase1_screening'):
        # Retain the exact determination adapter across controller upgrades.
        pbs.setdefault('phase1_screening_release', {k: pbs[k] for k in ('worker_source', 'worker_root')})
    pbs.update(worker_source=update['worker_source'], worker_root=update['worker_root'])
    if update.get('use_common_preparation_adapter'):
        pbs['use_common_preparation_adapter'] = update['use_common_preparation_adapter']
    if 'q3_storage_adapter' in update:
        pbs['q3_storage_adapter'] = deepcopy(update['q3_storage_adapter'])
    if 'storage_limit' in update:
        quota = result['profile'].get('storage_limit')
        if (not isinstance(quota,dict) or not quota.get('roots')
                or quota.get('filesystem_only') is True or type(quota.get('limit_bytes')) is not int):
            raise ValueError('Storage update requires existing directory-accounting policy')
        # The original measurement roots, cache locations, filesystem-free
        # enforcement and other settings remain unchanged. Both reclamation
        # watermarks are explicit, so raising the limit does not raise them.
        quota.update(deepcopy(update['storage_limit']))

    if 'adaptive_kappa_rule' in update:
        settings = (plan or {}).get('round', {}).get('hchain') or {}
        rule = update['adaptive_kappa_rule']
        if (settings.get('adaptive_kappa') is not True or uses_fixed_h2_shot_grid(plan)
                or pbs.get('adaptive_kappa_rule', rule) != rule):
            raise ValueError('Expected an adaptive H-chain RUN without a different active κ rule')
        pbs['adaptive_kappa_rule'] = deepcopy(rule)
    if 'phase1_screening' in update:
        from trottertracks.rpe_phase1_screening import compatible_screening, validate_settings
        screening = update['phase1_screening']
        settings = (plan or {}).get('round', {}).get('hchain')
        validate_settings(settings, screening, update['worker_root'])
        if (not compatible_screening(pbs.get('offline_phase1_screening'), screening)
                or not compatible_screening(settings.get('phase1_screening'), screening)):
            raise ValueError('Incompatible continued screening policy')
        pbs['offline_phase1_screening'] = deepcopy(screening)
    if 'offline_phase1_screening' in pbs and ('shadow_determination' in update or pbs.get('offline_shadow_determination')):
        raise ValueError('Independent screening cannot share a SHADOW determination')
    if 'shadow_determination' in update:
        if not plan or not plan.get('round', {}).get('hchain'):
            raise ValueError('Shadow determination requires a fixed H-chain round')
        shadow = update['shadow_determination']
        if shadow['plan_sha256'] != plan['round']['hchain']['plan']['sha256']:
            raise ValueError('Shadow determination belongs to another fixed PLAN')
        pbs['offline_shadow_determination'] = deepcopy(shadow)
    if 'local_ledger' in update:
        pbs['local_ledger'] = update['local_ledger']
    if options := {key: update[key] for key in JOURNAL_OPTIONS.keys() & update.keys()}:
        pbs['local_ledger_journal'] = pbs.get('local_ledger_journal', {}) | options
    if 'controller_supply' in update:
        pbs['offline_controller_supply'] = deepcopy(update['controller_supply'])
    if 'concurrent_packages' in update:
        # Execution-only: how many fixed packages one node runs at once.
        pbs['offline_concurrent_packages'] = update['concurrent_packages']
    if 'share_peer_costs' in update and peers is not None:
        pbs['offline_peer_cost_jobs'] = deepcopy(peers)
    result.update(token=token, transport_root=update['worker_root'])
    if 'launcher' in update:
        result['python'] = update['launcher']['path']
    result.pop('managed_handoff', None)
    return result


def released_worker_spec(before, token, binding, update, *, peers=None, plan=None):
    """Derive the exact new transport spec; fixed scientific PLAN stays byte-identical."""
    result = updated_worker_spec(before, token, update, peers=peers, plan=plan)
    result['managed_reservation'] = dict(slot=binding['slot'], minimum_remaining_seconds=
        (before.get('managed_reservation') or {}).get('minimum_remaining_seconds',30))
    fence = {k:binding[k] for k in ('token','job_id')}
    reason = result['reason']
    if 'replay_pilot' in reason and reason['replay_pilot'] != fence:
        raise ValueError('Release update differs from an existing reservation fence')
    if 'replay_pilot' not in reason:
        # This fence belongs to this one transport handoff, not to a
        # future recovery after the physical PBS reservation terminates.
        reason['release_update_reservation_fence'] = True
    reason['replay_pilot'] = fence
    return result


def interrupted_worker_spec(before):
    """Retire only a previously completed transport-update reservation fence."""
    result = deepcopy(before)
    reason = result.get('reason', {})
    if reason.get('release_update_reservation_fence') is True:
        reason.pop('release_update_reservation_fence')
        reason.pop('replay_pilot', None)
    return result


def release_launcher_staleness(target, rolling):
    """Worker modules of this release that its launcher would not run.

    A PBS launcher's bundled modules shadow the transport checkout, so a
    release that changes them without rebuilding it silently keeps the old
    ones (2026-12-10: the 7a98 package lanes and the 5798 report reader).
    A release update must rebuild it. A live controller update never reloads
    the worker; it reports the changes that wait for a release update.
    """
    if Path(target['python']).suffix != '.pyz':
        return []
    from build_rpe_pbs_combined_worker import stale_bundled_modules
    stale = stale_bundled_modules(target['python'], target['transport_root'])
    if stale and not rolling:
        raise ValueError('Rebuild the worker launcher for this release; it bundles older '+', '.join(stale))
    return stale


def check_keeper_handoff(plan, spec, directory, job, capability, *, selected=None):
    """Check the retained owner without acquiring or moving a ledger."""
    from trottertracks.rpe_pbs_ledger import resolve_ledger
    from trottertracks.rpe_pbs_offline import lane_rollover_name, pbs_units
    pbs = spec['profile']['pbs']
    if (not plan['round'].get('hchain') or not pbs.get('offline_common_controller')
            or pbs.get('offline_controller_overlay') or pbs.get('offline_fixed_controller')
            or (pbs.get('use_common_preparation_adapter') and not pbs.get('preparation_common_release'))
            or spec['token'] != directory.name or os.environ.get('PBS_JOBID') != job):
        raise ValueError('Keeper handoff requires a fixed H-chain adapter and the active reservation')
    units = pbs_units(plan)
    lanes = min(len(units), pbs.get('offline_concurrent_packages', 1))
    for i in range(lanes):
        lane = read(directory/lane_rollover_name(i))
        if (lane.get('protocol') != capability['protocol'] or lane.get('source') != capability['source']
                or lane.get('worker_root') != capability['worker_root']
                or (selected is None and lane.get('status') != 'READY')
                or (selected is not None and (lane.get('status') != 'ACTIVE' or lane.get('update') != selected))):
            raise ValueError('A previous controller generation has not settled on every lane')
    for unit in units:
        part = Path(pbs['independent_root'])/'parts'/unit['id']
        _, location = resolve_ledger(part, write=False, retry=True)
        # Unstarted and already ended packages have no live writers.
        if location and location['state'] == 'ACTIVE':
            if ((location['mode'] == 'LOCAL') != bool(pbs.get('local_ledger'))
                    or location['mode'] == 'LOCAL' and location.get('session') != directory.name):
                raise ValueError('Keeper handoff would change the active ledger owner')
        elif pbs.get('local_ledger') and (part/'distributed'/'ENDPOINT.json').exists() and not location:
            raise ValueError('Missing LOCAL ledger location for an existing controller')


def request_release_drain(plan_path, sessions, update, *, retarget_from=None):
    """Drain only this fleet on its retained named reservations, on a compute node.

    A version update is not a permanent RUN STOP. Keep all old control and
    session receipts and never turn an existing user STOP into a drain.
    """
    on_compute_node()
    import rpe_pbs_pilot as pilot
    from trottertracks.rpe_pbs_pending_q3 import release_target
    validate_release_update(update)
    rolling = update.get('keep_running_attempts') is True
    if retarget_from is not None and (rolling or retired_hosts(update).intersection(sessions)
                                     or not re.fullmatch(r'[0-9a-f]{40}', retarget_from)):
        raise ValueError('Retarget only an existing drain on the same reservations')
    plan_path = Path(plan_path).resolve()
    plan = read(plan_path)
    root = plan_path.parent.parent
    retired = retired_hosts(update, plan)
    if (plan_path != root/'offline-plans'/(hashlib.sha256(encode(plan)).hexdigest()+'.json')
            or not check_session_hosts(plan, sessions, retired)
            or len(set(sessions.values())) != len(sessions)):
        raise ValueError('Release drain must identify the fixed PLAN and every selected host')
    keeper = update.get('keeper_handoff') == 1
    if keeper and len(sessions) != 1:
        raise ValueError('Keeper handoff retains one independent allocation')
    if rolling and retired and (not keeper or retired.intersection(sessions)):
        raise ValueError('A live controller update cannot retire a host')
    if update.get('handoff_completed_q3') is True and retired.intersection(sessions):
        raise ValueError('Completed Q3 handoff cannot retire a currently selected host')
    rows = {}
    for host, token in sessions.items():
        if not re.fullmatch(r'[0-9a-f]{32}', token):
            raise ValueError('Invalid release drain session')
        directory = root/'allocations'/token
        if host in retired:
            retire_session(root, host, directory, update)
            continue
        spec, start, binding = (read(directory/name) for name in ('SPEC.json','SESSION_START.json','PILOT.json'))
        validate(root,spec,plan)
        if spec['token'] != token or spec['profile']['host_id'] != host:
            raise ValueError('Release drain session identity differs')
        physical = release_binding(root, host, binding, start)
        pool = pilot.session_pool(root, binding)
        before_local = spec['profile']['pbs'].get('local_ledger') is True
        if rolling and before_local and not keeper:
            raise ValueError('A local ledger release requires the ordinary session drain')
        if update.get('local_ledger', before_local):
            require_ledger_keeper(pool/'allocations'/physical['token'], physical['job_id'])
        # Validate this release against every fixed profile before stopping
        # even a single worker.
        target = released_worker_spec(spec, token, physical, update, plan=plan)
        if 'q3_storage_adapter' in update:
            validate(root, target, plan)
        rows[host] = (directory, spec, physical, pool)
    if len({row[3] for row in rows.values()}) != len(rows):
        raise ValueError('Release drain reservations overlap')
    checked = set()
    verified_controllers = {}
    worker_pending = {}
    if rolling:
        from trottertracks.rpe_pbs_attempt_control import CONTROLLER_ROLLOVER_PROTOCOL
    for host,(directory,spec,physical,pool) in rows.items():
        target = released_worker_spec(spec,spec['token'],physical,update,plan=plan)
        key = (target['python'], update['worker_source'], target['transport_root'], host)
        if key not in checked or 'q3_storage_adapter' in update:
            if rolling:
                verify_assignment_runtime(target,plan,controller_rollover=True)
            else:
                verify_assignment_runtime(target,plan,update.get('launcher'))
            checked.add(key)
        if stale := release_launcher_staleness(target, rolling):
            worker_pending[host] = stale
        if rolling:
            capability = pilot.read(directory/'CONTROLLER_ROLLOVER.json', {})
            if (capability.get('protocol') != CONTROLLER_ROLLOVER_PROTOCOL
                    or not isinstance(capability.get('worker_root'), str)
                    or not re.fullmatch(r'[0-9a-f]{40}', capability.get('source') or '')):
                raise ValueError('Live controller update requires a compatible running gateway: '+host)
            prior = dict(worker_source=capability.get('source'),worker_root=capability.get('worker_root'))
            verified_controllers[host] = prior
            predecessor = updated_worker_spec(spec,spec['token'],prior)
            key = (predecessor['python'], prior['worker_source'], prior['worker_root'], host)
            if key not in checked:
                verify_assignment_runtime(predecessor,plan,controller_rollover=True,previous=True)
                checked.add(key)
    # The already running worker keeps the original stop and interruption
    # contract. Only the transport chosen for the next session may change.
    transport_keys = {'worker_root', 'worker_source', 'launcher', 'runtime_inputs'}
    selection_lock = (release_selection_lock(root, sessions, wait=False) if retarget_from is not None
                      else nullcontext())
    retargeted = False
    with selection_lock as selection, pilot.managed_pool_locks(
            *(pool for host,row in rows.items() for pool in (row[3],pilot.managed_pool(root,host)))):
        if (root/'independent-search'/'STOP_REQUESTED.json').exists():
            raise ValueError('Release drain encountered a RUN STOP')
        writes = []
        for host,(directory,spec,physical,pool) in rows.items():
            owner = pilot.managed_owner(pool)
            generation = pool/'allocations'/physical['token']
            if (owner.get('namespace') != root.name or owner.get('session') != spec['token']
                    or owner.get('logical_host',host) != host
                    or pilot.current_managed_pool(root,host) != pool
                    or read(pool/'CURRENT.json').get('token') != physical['token']
                    or (generation/'RELEASE.json').exists()
                    or any(other != directory and not (other/'SESSION_END.json').is_file()
                           for other in pilot.sessions(generation))):
                raise ValueError('Release drain is not the current reservation owner: '+host)
            control = pilot.read(directory/'CONTROL.json', {})
            chosen = release_target(control)
            if control.get('stop') is True and chosen != update:
                if retarget_from is None or not isinstance(chosen, dict):
                    raise ValueError('Release drain encountered a permanent session STOP: '+host)
                if (control.get('release_when_idle') is not True or selection.exists()
                        or all((row[0]/'SESSION_END.json').exists() for row in rows.values())
                        or chosen['worker_source'] != retarget_from
                        or {k:v for k,v in chosen.items() if k not in transport_keys}
                           != {k:v for k,v in update.items() if k not in transport_keys}):
                    raise ValueError('Release drain target, phase or fixed settings differ: '+host)
                changes = control.get('transport_release_targets', ())
                writes.append((directory/'CONTROL.json',
                               dict(control, transport_release_targets=[*changes, update])))
                retargeted = True
                continue
            if retarget_from is not None and (control.get('stop') is not True or chosen != update):
                raise ValueError('There is no selected release drain to retarget: '+host)
            if rolling:
                capability = pilot.read(directory/'CONTROLLER_ROLLOVER.json', {})
                selected = control.get('controller_release_update')
                if ((directory/'SESSION_END.json').exists()
                        or control.get('stop') is True or control.get('pause') is True
                        or control.get('release_when_idle') is True
                        or capability.get('protocol') != CONTROLLER_ROLLOVER_PROTOCOL):
                    raise ValueError('Live controller update requires a compatible running gateway: '+host)
                if selected == update:
                    continue  # A retry observes the same already-published request.
                if keeper:
                    check_keeper_handoff(plan, spec, directory, physical['job_id'], capability,
                                         selected=selected)
                if verified_controllers[host] != dict(worker_source=capability.get('source'),
                                                      worker_root=capability.get('worker_root')):
                    raise ValueError('Controller changed during release preflight: '+host)
                if selected is not None and (capability.get('status') != 'ACTIVE'
                        or capability.get('update') != selected):
                    raise ValueError('Another controller release has not settled: '+host)
                if capability.get('source') == update['worker_source']:
                    raise ValueError('Controller release is already active: '+host)
                writes.append((directory/'CONTROL.json',dict(control,controller_release_update=update)))
                continue
            if (directory/'SESSION_END.json').exists():
                if not release_drain_end(read(directory/'SESSION_END.json')):
                    raise ValueError('Release drain encountered an abnormal session end: '+host)
            elif control.get('stop') is not True:
                writes.append((directory/'CONTROL.json',
                               dict(control,stop=True,release_when_idle=True,transport_release_update=update)))
        for control, value in writes:
            pilot.atomic(control,value)
    return dict(status='CONTROLLER_RELEASE_REQUESTED' if rolling else 'RELEASE_DRAIN_REQUESTED', sessions=sessions,
                **({'retargeted': True} if retargeted else {}),
                **({'worker_modules_pending': worker_pending} if worker_pending else {}))


def retire_session(root, host, directory, update):
    """Fence a retired host's session: it has ended, or it never attaches.

    A never-attached successor (its reservation was lost after publication)
    is stopped under the same pool lock as attachment, so a late keeper sees
    the STOP and records DETACHED_BEFORE_START instead of running.
    """
    import rpe_pbs_pilot as pilot
    if (directory/'SESSION_END.json').is_file():
        return
    with pilot.managed_pool_locks(pilot.managed_pool(root, host)):
        if (directory/'SESSION_END.json').is_file():
            return
        if any((directory/name).exists() for name in ('PILOT.json', 'SESSION_START.json')):
            raise ValueError('Retire only an ended or never-attached session: '+host)
        control = pilot.read(directory/'CONTROL.json', {})
        if control.get('stop') is True and control.get('transport_release_update') not in (None, update):
            raise ValueError('Retired session has another STOP: '+host)
        directory.mkdir(parents=True, exist_ok=True)
        pilot.atomic(directory/'CONTROL.json', dict(control, transport_release_update=update))
        pilot.stop_session(directory)


def matches_retired_allocation_end(row, host, token):
    binding = row.get('pilot') or {}
    proof = row.get('allocation_end') or {}
    physical = binding.get('token')
    return bool(binding.get('managed_host') == host and physical and proof.get('token') == token
                and proof.get('physical_token') == physical and proof.get('job_state') in ('F','X')
                and proof.get('job_id') and proof['job_id'] == (row.get('session_start') or {}).get('job_id')
                and proof.get('job_name') == 'RPE'+physical[:12])


def release_drain_end(end):
    """A worker end that a same-reservation release update may follow.

    A normal exit, or an exact technical worker error whose physical
    reservation is still current (checked by the callers). On 2026-12-10 one
    H8 session worker exited on an NFS stale handle while the other node kept
    running; its RUN, PLAN, ledgers and reservation were intact. The final
    inventory still has to PASS with settled ownership and results, and every
    STOP rule is unchanged.
    """
    reason, code = end.get('reason'), end.get('returncode')
    return type(code) is int and (reason, code == 0) in (('WORKER_EXIT', True), ('WORKER_ERROR', False))


def drain_and_inventory(plan_path, sessions, update, *, wait_seconds=600, retarget_from=None):
    """One finite compute-side operation; ordinary drain, then final inventory.

    A technical wait expiry does not terminate the scientific worker or
    release its reservation. Repeating the same explicit request is safe.
    """
    if type(wait_seconds) not in (int,float) or not 0 <= wait_seconds < float('inf'):
        raise ValueError('Invalid release drain wait')
    if update.get('keep_running_attempts') is True:
        raise ValueError('Live controller updates retain the existing PBS session')
    from trottertracks.rpe_pbs_pending_q3 import release_target
    options = {'retarget_from': retarget_from} if retarget_from is not None else {}
    request_release_drain(plan_path, sessions, update, **options)
    root = Path(plan_path).resolve().parent.parent
    started = time.monotonic()
    deadline = started+wait_seconds
    grace = update.get('q3_drain_grace_seconds')
    compile_grace = update.get('compile_drain_grace_seconds')
    graces = [v for v in (grace,compile_grace) if v is not None]
    # Reconciliation is also needed for already ended technical preparation
    # interruptions, even if this release uses ordinary (non-interrupting)
    # drain. It does not launch any new work.
    sys.path[:0]=[str(Path(update['worker_root'])/'src'),str(Path(update['worker_root'])/'scripts')]
    from rpe_pbs_release_interruption import reconcile_interruptions, reconciliation_needed
    if graces:
        # The current entry also supports an older pinned worker. New
        # allocation parents independently make requests on their own node.
        # The helper serializes exact per-package request publication.
        from rpe_pbs_release_interruption import request_interruptions
        next_interrupt = started+min(graces)
    retired = retired_hosts(update)
    pending = set(sessions) - retired
    next_settlement = started
    settlement_plan = None
    while True:
        if (root/'independent-search/STOP_REQUESTED.json').exists():
            raise ValueError('Release drain encountered a RUN STOP')
        original = update
        for host in list(pending):
            directory = root/'allocations'/sessions[host]
            control_path = directory/'CONTROL.json'
            control = read(control_path) if control_path.is_file() else {}
            if control.get('stop') is True and release_target(control) != update:
                raise ValueError('Release drain control changed: '+host)
            if control.get('stop') is True:
                original = control['transport_release_update']
            end = directory/'SESSION_END.json'
            if not end.is_file():
                if control.get('stop') is not True:
                    raise ValueError('Release drain control disappeared: '+host)
                continue
            if not release_drain_end(read(end)):
                raise ValueError('Release drain encountered an abnormal session end: '+host)
            pending.remove(host)
        if not pending:
            options=dict(retired=retired) if retired else {}
            if update.get('handoff_completed_q3') is True:
                options['recover_rollover'] = True
            inventory=ended_inventory(plan_path,sessions,**options)
            if reconciliation_needed(inventory):
                if original == update:
                    original = next((read(root/'allocations'/token/'CONTROL.json')['transport_release_update']
                                     for host, token in sessions.items() if host not in retired), update)
                restored=reconcile_interruptions(plan_path,sessions,original,inventory)
                if restored:
                    inventory=ended_inventory(plan_path,sessions,**options)
            if inventory.get('status')=='HOLD' and original.get('handoff_completed_preparations') is True:
                # Finished preparations whose keeper ended before the transfer.
                from rpe_pbs_settle_preparations import settle_finished_after_release
                settled=settle_finished_after_release(root,read(plan_path),
                    {h:t for h,t in sessions.items() if h not in retired},inventory)
                if any(item.get('status')=='ACCEPTED' for item in settled):
                    inventory=ended_inventory(plan_path,sessions,**options)
                if settled:
                    inventory=dict(inventory,ended_preparation_settlement=settled)
            return inventory
        now=time.monotonic()
        remaining=deadline-now
        if remaining <= 0:
            return dict(status='RELEASE_DRAIN_PENDING',sessions=sessions,pending=sorted(pending))
        if original.get('handoff_completed_preparations') is True and now >= next_settlement:
            # Older keepers may wait for their unfinished local rows before
            # writing SESSION_END. Reconcile only exact already-released
            # attempts on the assigned node, through the existing e50 entry.
            from rpe_pbs_settle_preparations import settle_released_during_drain
            if settlement_plan is None:
                settlement_plan = read(plan_path)
            settle_released_during_drain(root, settlement_plan, {host:sessions[host] for host in pending})
            next_settlement = time.monotonic()+15
        if graces and now>=next_interrupt:
            # This local fallback also covers the first upgrade from a
            # worker lacking the fast drain protocol. Never signal remotely;
            # the exact supervisor on this physical node owns the adapter.
            if compile_grace is None:
                request_interruptions(plan_path,sessions,original)
            else:
                request_interruptions(plan_path,sessions,original,
                    include_q3=grace is not None and now-started>=grace,
                    include_compile=now-started>=compile_grace)
            next_interrupt=time.monotonic()+5
        time.sleep(min(2,max(0,deadline-time.monotonic())))


def verify_interrupted_attachment(root, spec, plan, resume, *, before_publish=None):
    """Fence a single successor fleet on the compute filesystem before any attachment."""
    from trottertracks.rpe_pbs_pending_q3 import release_target
    previous, selected = resume['previous'], resume['selected']
    hosts = set(plan_hosts(plan))
    retired = retired_hosts(resume.get('release_update'), plan)
    if (not check_session_hosts(plan, previous, retired) or set(selected) != hosts - retired
            or len(set(selected.values())) != len(selected) or set(selected) - set(previous)
            or set(previous.values()) & set(selected.values()) or selected[spec['profile']['host_id']] != spec['token']):
        raise ValueError('Interrupted recovery session set differs')
    fixed = spec['profile']['pbs']['offline_plan']
    with release_selection_lock(root, previous) as record:
        controls = [root/'allocations'/token/'CONTROL.json' for token in previous.values()]
        update = resume.get('release_update')
        if update is not None:
            validate_release_update(update)
        def check_stop():
            if ((root/'independent-search/STOP_REQUESTED.json').exists()
                    or any(path.is_file() and (control := read(path)).get('stop') is True
                           and (update is None or release_target(control) != update) for path in controls)):
                raise ValueError('Interrupted recovery encountered a RUN STOP')
        check_stop()
        if not record.is_file():
            options = dict(retired=retired) if retired else {}
            inventory = (ended_inventory(fixed['path'], previous, **options)
                         if update is not None else ended_inventory(fixed['path'], previous))
            if update is None:
                check_interrupted_inventory(inventory, plan, root, previous)
            elif (release_update_bindings(inventory, plan, root, previous, update) != resume.get('release_bindings')
                  or peer_cost_jobs(inventory, plan, root, update) != resume.get('peer_cost_jobs', {})
                  or pending_q3_deliveries(inventory) != resume.get('pending_q3_deliveries', {})):
                raise ValueError('Release update reservation or peer result identities differ')
        host = spec['profile']['host_id']
        before = read(root/'allocations'/previous[host]/'SPEC.json')
        if update is not None:
            if released_worker_spec(before, spec['token'], resume['release_bindings'][host], update,
                                    peers=resume.get('peer_cost_jobs', {}), plan=plan) != spec:
                raise ValueError('Release update changed fixed worker or scientific resources')
        else:
            def fixed_fields(value):
                return {k:v for k,v in value.items() if k not in ('token','managed_reservation','managed_handoff')}
            if fixed_fields(interrupted_worker_spec(before)) != fixed_fields(spec) or not spec.get('managed_reservation'):
                raise ValueError('Interrupted recovery changed the fixed worker or resources')
        # Runtime imports may run in parallel, but the durable successor
        # selection belongs to the successful combination of both checks.
        # Recheck STOP after the slow preflight, while retaining OWNER.lock.
        if before_publish is not None:
            before_publish()
        check_stop()
        exact_file(record, encode(resume))


def _retired_worker_errors(run, retired):
    for path in sorted((Path(run)/'invocations').glob('*/INTERRUPTED_INVENTORY.json')):
        inventory = read(path)
        for host, row in (inventory.get('sessions') or {}).items():
            end = row.get('session_end') or {}
            if (host in retired and end.get('reason') == 'WORKER_ERROR' and release_drain_end(end)
                    and re.fullmatch(r'[0-9a-f]{32}', row.get('session') or '')):
                yield inventory, host, row


def crashed_retired_sessions(run, retired):
    """Retired hosts' sessions that this RUN's earlier inventories recorded as crashed."""
    return {row['session'] for _, _, row in _retired_worker_errors(run, retired)}


def stopped_retired_crashes(run, retired, namespace, plan_sha):
    """Carry only the earlier crash identities. A past HOLD is never today's inventory."""
    crashes = {}
    for inventory, host, row in _retired_worker_errors(run, retired):
        if inventory.get('namespace') != namespace or inventory.get('plan_sha256') != plan_sha:
            continue
        crashes[row['session']] = dict(
            previous={h: r['session'] for h, r in inventory['sessions'].items()},
            physical=(row.get('pilot') or {}).get('token'),
            job_id=(row.get('session_start') or {}).get('job_id'),
            returncode=row['session_end']['returncode'])
    return crashes


def check_interrupted_inventory(inventory, plan, root, previous, *, release_update=False, retired=(), predecessors=()):
    rows = inventory['sessions']
    retired = set(retired)
    if retired and not release_update:
        raise ValueError('Only a release update can retire a host')
    if (inventory.get('ownership_only') or inventory.get('namespace') != root.name or inventory.get('plan_sha256') != hashlib.sha256(encode(plan)).hexdigest()
            or set(rows) != set(previous) or set(inventory['packages']) != {p['id'] for p in plan['packages']}
            or inventory.get('status') not in ('PASS','HOLD')):
        raise ValueError('Interrupted inventory differs from the selected RUN')
    interrupted = False
    if retired and not check_session_hosts(plan, previous, retired):
        raise ValueError('Interrupted inventory differs from the selected RUN')
    for host, token in previous.items():
        row = rows[host]
        if row.get('session') != token:
            raise ValueError('Interrupted inventory names another session')
        end, proof = row.get('session_end') or {}, row.get('allocation_end') or {}
        if host in retired:
            # No successor will use this reservation. Require its exact end:
            # a never-attached STOP, a paired worker exit, or the scheduler.
            if row.get('detached_before_start') and end.get('reason') == 'DETACHED_BEFORE_START':
                continue
            if proof and not end and matches_retired_allocation_end(row, host, token):
                continue
            if (end.get('reason') in ('WORKER_EXIT', 'WORKER_ERROR') and type(end.get('returncode')) is int
                    and (end['reason']=='WORKER_EXIT') == (end['returncode']==0)):
                continue
            raise ValueError('Retired host has no exact session end: '+host)
        if proof:
            if release_update:
                raise ValueError('Release update cannot replace an ended physical reservation')
            binding = row.get('pilot') or {}
            physical = binding.get('token')
            if (end or binding.get('managed_host') != host or not physical or proof.get('token') != token
                    or proof.get('physical_token') != physical or proof.get('job_state') not in ('F','X')
                    or not proof.get('job_id') or proof['job_id'] != (row.get('session_start') or {}).get('job_id')
                    or proof.get('job_name') != 'RPE'+physical[:12]):
                raise ValueError('Interrupted allocation identity differs')
            interrupted = True
        elif end.get('reason') in ('WORKER_EXIT', 'WORKER_ERROR'):
            if type(end.get('returncode')) is not int or (end['reason']=='WORKER_EXIT') != (end['returncode']==0):
                raise ValueError('Interrupted worker exit differs')
            interrupted |= end['reason'] == 'WORKER_ERROR'
        else:
            raise ValueError('Missing ended worker or allocation')
    if release_update:
        # A release normally follows settled ownership and results. The one
        # exception mirrors interrupted resume: open attempts owned only by a
        # session that ended with an exact technical WORKER_ERROR wait for
        # that host's same-reservation successor (2026-12-10 H8: six
        # completed, uncollected Q3 of a worker lost to an NFS stale handle).
        crashed = {row.get('session') for row in rows.values()
                   if (row.get('session_end') or {}).get('reason') == 'WORKER_ERROR'}
        # A retired host's crashed session has no same-reservation successor.
        # Any remaining host's controller of the package recovers it from the
        # crashed session's exact end, as in interrupted resume.
        owners = {owner for package in inventory['packages'].values()
                  for owner in package.get('unresolved_owner_sessions') or ()}
        crashed |= {owner for owner in owners - crashed if retired and crashed_session_host(root, owner) in retired}
        # Off the compute site the session files are unreadable. A retired
        # host's session that an earlier release already replaced was proven
        # ended there and is named in the prior packets.
        crashed |= (owners & set(predecessors)) - set(previous.values()) if retired else set()
        if inventory['status'] != ('HOLD' if any(p.get('unresolved') for p in inventory['packages'].values())
                                   else 'PASS'):
            raise ValueError('Release update requires settled ownership and results')
        for package in inventory['packages'].values():
            unresolved = package.get('unresolved') or []
            owners = package.get('unresolved_owner_sessions')
            if unresolved and (not isinstance(owners, list) or len(owners) != len(unresolved)
                               or any(owner not in crashed for owner in owners)):
                raise ValueError('Release update requires settled ownership and results')
    elif not interrupted:
        raise ValueError('Use ordinary handoff for a normally ended RUN')


def pending_q3_deliveries(inventory):
    return {package: record['successor_q3_deliveries']
            for package, record in inventory['packages'].items() if record.get('successor_q3_deliveries')}


def prepare_interrupted_resume(prior, output, inventory, reservations, remote_packet, remote_script, *, release_update=None):
    """Resume the same fixed packages and original ledgers on replacement keepers."""
    from trottertracks.rpe_local0_search import locked, write
    from trottertracks.rpe_pbs_state import read_pbs_state, StateJournal
    prior, output = Path(prior).resolve(), Path(output).resolve()
    if prior == output or not Path(remote_script).is_absolute():
        raise ValueError('Use a separate recovery packet and fixed compute-site entry')
    run = Path(read(prior/'DELIVERY.json')['run'])
    if release_update is not None:
        validate_release_update(release_update)
        if release_update.get('keep_running_attempts') is True:
            raise ValueError('Live controller updates do not prepare successor packets')
    with locked(Path(read(run/'CONTROLLER_CONFIG.json')['state_directory'])), locked(run):
        current = read(run/'LAUNCH.json')
        if any((run/name).exists() for name in ('STOP_REQUESTED.json','EXIT.json','PBS_FILE_ASSIGNMENT_RECOVERY.json')):
            raise ValueError('Interrupted recovery cannot reopen a stopped or finalized RUN')
        if current.get('packet') == str(output) and current.get('previous_packet') == str(prior):
            _, _, packets = selected_packets(output)
            hosts = {spec['profile']['host_id'] for _, _, _, spec, _ in packets}
            if current.get('release_update') != release_update:
                raise ValueError('Release update selection differs from the prepared packet')
            if release_update is not None and reservations is None:
                reservations = {host: row['slot'] for host,row in current['release_bindings'].items()}
            parents = remote_parents(remote_packet, hosts)
            if set(reservations) != hosts:
                raise ValueError('Interrupted recovery reservation set differs')
            for _, _, delivery, spec, _ in packets:
                host = spec['profile']['host_id']
                if (spec['managed_reservation']['slot'] != reservations[host] or
                        Path(delivery['destination']).parent != Path(parents[host]) or
                        delivery['gateway'] != remote_script):
                    raise ValueError('Interrupted recovery selection differs from the prepared packet')
            return current
        run, multi, packets = selected_packets(prior)
        plan = read(run/'PBS_PARTITION_PLAN.json')
        previous = {s['profile']['host_id']:s['token'] for _,_,_,s,_ in packets}
        root = packets[0][4]
        retired = retired_hosts(release_update, plan)
        if retired and not multi:
            raise ValueError('Only a multi-node RUN can retire a host')
        active = {host: token for host, token in previous.items() if host not in retired}
        bindings, peers = {}, {}
        if release_update is not None:
            predecessors = {token for _, path, _, _, _ in packets
                            for host, token in ((read(path/'ASSIGNMENT.json').get('interrupted_resume') or {})
                                                .get('previous') or {}).items() if host in retired}
            # A packet names only the sessions it replaced. A crashed session
            # replaced two releases ago (2026-12-10 H8: 041's 9de4745e, then
            # its never-attached successor) is in this RUN's earlier inventory.
            predecessors |= crashed_retired_sessions(run, retired) if retired else set()
            bindings = release_update_bindings(inventory, plan, root, previous, release_update,
                                               predecessors=predecessors)
            peers = peer_cost_jobs(inventory, plan, root, release_update)
            actual = {host: row['slot'] for host,row in bindings.items()}
            if reservations is not None and reservations != actual:
                raise ValueError('Release update must retain the same named reservations')
            reservations = actual
            for _,_,_,before,_ in packets:
                if before['profile']['host_id'] in retired:
                    continue
                released_worker_spec(before,before['token'],bindings[before['profile']['host_id']],release_update,
                                     plan=plan)
        if set(reservations) != set(active) or len(set(reservations.values())) != len(active) or not all(
                re.fullmatch(r'[A-Za-z0-9_.-]+',slot) and slot not in ('.','..') for slot in reservations.values()):
            raise ValueError('Select a distinct managed reservation for each previous host')
        if release_update is None:
            check_interrupted_inventory(inventory, plan, root, previous)
        parents = remote_parents(remote_packet, active)
        old = run/'invocations'/current['invocation_id']
        exact_file(old/'INTERRUPTED_INVENTORY.json', encode(inventory))
        # Retrying an interrupted preparation selects the same invocation and packets.
        invocation = uuid.uuid5(uuid.NAMESPACE_URL, str(run)+':'+current['invocation_id']+':resume').hex
        selected = {h: uuid.uuid5(uuid.UUID(invocation), h).hex for h in active}
        recovery = dict(previous=previous, selected=selected)
        if release_update is not None:
            recovery.update(release_update=release_update, release_bindings=bindings, peer_cost_jobs=peers)
            if deliveries := pending_q3_deliveries(inventory):
                if release_update.get('handoff_completed_q3') is not True:
                    raise ValueError('Pending Q3 handoff is not selected')
                recovery['pending_q3_deliveries'] = deliveries
        selection = dict(output=str(output), reservations=reservations,
                         parents=parents, entry=remote_script, sessions=selected)
        if release_update is not None:
            selection.update(release_update=release_update, release_bindings=bindings, peer_cost_jobs=peers)
        exact_file(old/'INTERRUPTED_RESUME.json', encode(selection))
        state_path = run/'distributed/pbs/STATE.json'
        saved = old/'PBS_STATE.before-resume.json'
        if not saved.exists():
            exact_file(saved, encode(read_pbs_state(state_path)))
        state = read(saved)
        python = read(run/'distributed/pbs/SETTINGS.json')['gateway_python']
        for _, path, delivery, before, _ in packets:
            host = before['profile']['host_id']
            if host in retired:
                # Its exact end was checked above; no successor intent.
                state['allocations'].pop(previous[host], None)
                continue
            spec = interrupted_worker_spec(before)
            spec.pop('managed_handoff', None)
            spec['managed_reservation'] = dict(slot=reservations[host], minimum_remaining_seconds=
                (before.get('managed_reservation') or {}).get('minimum_remaining_seconds',30))
            spec['token'] = selected[host]
            if release_update is not None:
                spec = released_worker_spec(before, selected[host], bindings[host], release_update,
                                            peers=peers, plan=plan)
            packet = dict(read(path/'ASSIGNMENT.json'), spec=spec, interrupted_resume=recovery)
            if release_update is not None and 'launcher' in release_update:
                packet['launcher'] = deepcopy(release_update['launcher'])
            validate(root, spec, plan)
            write_delivery(output/host if multi else output, packet, plan, parents[host], python, remote_script,
                           delivery['ssh_alias'], run)
            state['allocations'].pop(previous[host])
            state['allocations'][selected[host]] = dict(status='INTENT', spec=spec)
        if multi:
            exact_file(output/'DELIVERY.json', encode(dict(run=str(run), sessions=selected)))
        marker = dict(mode='PBS_FILE_ASSIGNMENT', phase='INTERRUPTED_RESUME_PREPARED', invocation_id=invocation,
                      pid=None, packet=str(output), previous_packet=str(prior))
        marker.update(dict(sessions=selected) if multi else dict(token=next(iter(selected.values()))))
        if release_update is not None:
            marker.update(phase='RELEASE_UPDATE_PREPARED', release_update=release_update, release_bindings=bindings,
                          peer_cost_jobs=peers)
        exact_file(run/'invocations'/invocation/'LAUNCH.json', encode(marker))
        StateJournal(state_path, write).save(state, checkpoint=True)
        write(run/'LAUNCH.json', marker)
        return marker


def stopped_resume_spec(before, token, slot, update, *, plan=None):
    """Resume on a selected reservation, preserving the fixed plan."""
    if before['profile'].get('host_id') in retired_hosts(update, plan):
        raise ValueError('Stopped resume cannot restore a retired host')
    before = interrupted_worker_spec(before)
    if (before.get('reason') or {}).get('replay_pilot'):
        raise ValueError('Fixed reservation fence does not permit stopped RUN resume')
    if (str(before.get('python','')).endswith('.pyz')
            and before['profile']['pbs']['worker_source']!=update['worker_source'] and 'launcher' not in update):
        raise ValueError('The new transport requires its fixed matching worker launcher')
    result = updated_worker_spec(before, token, update, plan=plan)
    result['managed_reservation'] = dict(slot=slot, minimum_remaining_seconds=
        (before.get('managed_reservation') or {}).get('minimum_remaining_seconds',30))
    return result


def stopped_inboxes(root, reservations, remote_packet):
    """Require actual named keeper inboxes, not an extra compute apply step."""
    import rpe_pbs_pilot as pilot
    parents = remote_parents(remote_packet, reservations)
    if len(set(reservations.values())) != len(reservations) or len(set(parents.values())) != len(parents):
        raise ValueError('Stopped RUN resume needs distinct named reservations')
    for host, slot in reservations.items():
        if not re.fullmatch(r'[A-Za-z0-9_.-]+',slot) or slot in ('.','..'):
            raise ValueError('Invalid named reservation')
        inbox = Path(parents[host])
        pool = pilot.reserved_node_pool(root,slot)
        if (inbox.name!='assignments' or inbox.parent.parent!=pool/'allocations'
                or not re.fullmatch(r'[0-9a-f]{32}',inbox.parent.name)):
            raise ValueError('Stopped RUN resume requires the selected keeper inbox for '+host)
    return parents


def prepare_stopped_resume(prior, output, reservations, remote_packet, remote_script, *, release_update):
    """Select an explicit same-RUN successor; the keeper checks ended ownership.

    No historical result/charge import, new RUN, or remote compute preflight.
    The user's old STOP is archived with its invocation, not erased from history.
    """
    from trottertracks.rpe_local0_search import locked, write
    from trottertracks.rpe_pbs_state import read_pbs_state, StateJournal
    prior,output=Path(prior).resolve(),Path(output).resolve()
    validate_release_update(release_update)
    if release_update.get('keep_running_attempts') is True:
        raise ValueError('Stopped RUNs require the ordinary resume path')
    if prior==output or not Path(remote_script).is_absolute():
        raise ValueError('Use a distinct packet and fixed compute-site entry')
    run=Path(read(prior/'DELIVERY.json')['run'])
    with locked(Path(read(run/'CONTROLLER_CONFIG.json')['state_directory'])), locked(run):
        current=read(run/'LAUNCH.json')
        if any((run/name).exists() for name in ('EXIT.json','PBS_FILE_ASSIGNMENT_RECOVERY.json')):
            raise ValueError('A finalized RUN cannot be reopened')
        stop_path=run/'STOP_REQUESTED.json'
        if current.get('packet')==str(output) and current.get('previous_packet')==str(prior):
            if (current.get('phase')!='STOPPED_RESUME_PREPARED' or current.get('release_update')!=release_update
                    or current.get('reservations')!=reservations
                    or current.get('inboxes')!=remote_parents(remote_packet,reservations)
                    or current.get('entry')!=remote_script):
                raise ValueError('Stopped resume selection differs')
            # A crash after selecting LAUNCH but before retiring its old
            # STOP may be retried. Never retire a later invocation's STOP.
            archived=run/'invocations'/current['previous_invocation']/'STOP_REQUESTED.json'
            if stop_path.exists() and (not archived.exists() or stop_path.read_bytes()!=archived.read_bytes()):
                raise ValueError('Stopped resume encountered a new RUN STOP')
            selected_packets(output)
            stop_path.unlink(missing_ok=True)
            return current
        run,multi,packets=selected_packets(prior)
        previous={row[3]['profile']['host_id']:row[3]['token'] for row in packets}
        if set(reservations)!=set(previous):
            raise ValueError('Select one named reservation per previous host')
        root=packets[0][4]
        parents=stopped_inboxes(root,reservations,remote_packet)
        if not stop_path.is_file():
            raise ValueError('Stopped resume requires an existing user STOP')
        stop=read(stop_path)
        if (stop.get('reason')!='USER_REQUESTED_STOP' or stop.get('sessions',previous)!=previous
                or stop.get('invocation_id',current['invocation_id'])!=current['invocation_id']):
            raise ValueError('Stopped resume cannot override a scientific or different RUN STOP')
        plan=read(run/'PBS_PARTITION_PLAN.json')
        old=run/'invocations'/current['invocation_id']
        invocation=uuid.uuid5(uuid.NAMESPACE_URL,str(run)+':'+current['invocation_id']+':stopped-resume').hex
        selected={h:uuid.uuid5(uuid.UUID(invocation),h).hex for h in previous}
        recovery=dict(previous=previous,selected=selected,reservations=reservations,inboxes=parents,
                      release_update=release_update,stop=stop,stopped_run=True)
        retired = retired_hosts(release_update, plan)
        if set(previous) != set(plan_hosts(plan)) - retired:
            raise ValueError('Stopped resume must preserve the selected active hosts')
        if retired:
            for _, path, _, _, _ in packets:
                prior_resume = read(path/'ASSIGNMENT.json').get('interrupted_resume') or {}
                parent = prior_resume.get('previous')
                if (not parent or prior_resume.get('selected') != previous
                        or retired_hosts(prior_resume.get('release_update'), plan) != retired
                        or recovery.setdefault('retirement_parent', parent) != parent):
                    raise ValueError('Stopped resume retirement differs from selected packets')
            crashes = stopped_retired_crashes(run, retired, root.name, hashlib.sha256(encode(plan)).hexdigest())
            if crashes:
                recovery['retired_crashes'] = crashes
        exact_file(old/'STOPPED_RESUME.json',encode(dict(recovery,output=str(output),entry=remote_script)))
        # Store the original bytes including older marker formats.
        exact_file(old/'STOP_REQUESTED.json',stop_path.read_bytes())
        state_path=run/'distributed/pbs/STATE.json';saved=old/'PBS_STATE.before-resume.json'
        if not saved.exists():
            exact_file(saved,encode(read_pbs_state(state_path)))
        state=read(saved)
        python=read(run/'distributed/pbs/SETTINGS.json')['gateway_python']
        for _,path,delivery,before,_ in packets:
            host=before['profile']['host_id']
            spec=stopped_resume_spec(before,selected[host],reservations[host],release_update,plan=plan)
            packet=read(path/'ASSIGNMENT.json')
            packet.update(spec=spec,interrupted_resume=recovery)
            if 'launcher' in release_update:packet['launcher']=deepcopy(release_update['launcher'])
            validate(root,spec,plan)
            write_delivery(output/host if multi else output,packet,plan,parents[host],python,
                           remote_script,delivery['ssh_alias'],run,reuse_inputs=True)
            state['allocations'].pop(previous[host])
            state['allocations'][selected[host]]=dict(status='INTENT',spec=spec)
        if multi:exact_file(output/'DELIVERY.json',encode(dict(run=str(run),sessions=selected)))
        marker=dict(mode='PBS_FILE_ASSIGNMENT',phase='STOPPED_RESUME_PREPARED',invocation_id=invocation,
                    previous_invocation=current['invocation_id'],pid=None,packet=str(output),previous_packet=str(prior),
                    release_update=release_update,reservations=reservations,inboxes=parents,entry=remote_script)
        marker.update(dict(sessions=selected) if multi else dict(token=next(iter(selected.values()))))
        exact_file(run/'invocations'/invocation/'LAUNCH.json',encode(marker))
        StateJournal(state_path,write).save(state,checkpoint=True)
        write(run/'LAUNCH.json',marker)
        stop_path.unlink()
        return marker


def verify_retired_sessions(root, fixed, retired, directories, crashes):
    """Check each physical job once, including older workers on a lost reservation."""
    import rpe_pbs_pilot as pilot
    proved, missing, detached = set(), set(), set()
    for directory in directories:
        old = read(directory/'SPEC.json')
        profile = old['profile']
        host = profile['host_id']
        if host not in retired:
            continue
        proved.add(host)
        binding = read(directory/'PILOT.json')
        pool = pilot.session_pool(root, binding)
        physical = pilot.safe_id(binding['token'])
        generation = pool/'allocations'/physical
        job = read(directory/'SESSION_START.json').get('job_id')
        receipt = pilot.read(generation/'sessions'/(directory.name+'.json'), {})
        if (old['token'] != directory.name or not re.fullmatch(r'[0-9a-f]{32}', physical)
                or profile['pbs']['offline_plan'] != fixed or binding.get('managed_host') != host
                or not pilot.named_reservation_pool(pool) or receipt.get('directory') != str(directory)):
            raise ValueError('Retired session identity differs')
        release = pilot.read(generation/'RELEASE.json')
        proofs = [(path, pilot.read(path/'ALLOCATION_END.json')) for path in (generation, directory)]
        if release is not None:
            if type(release.get('epoch')) not in (int, float) or not release['epoch'] > 0:
                raise ValueError('Invalid retired reservation release')
            if any(pilot.gateway.matches_scheduler_end(proof, path.name, physical, job) for path, proof in proofs):
                continue

        # A lost named reservation may have neither receipt. Never replace
        # conflicting evidence, or infer an exit from an absent scheduler row.
        end = pilot.read(directory/'SESSION_END.json', {})
        if (not release_drain_end(end) or not re.fullmatch(r'[0-9]+(?:[.][A-Za-z0-9_.-]+)?', job or '')
                or any(proof is not None and not pilot.gateway.matches_scheduler_end(
                    proof, path.name, physical, job) for path, proof in proofs)):
            raise ValueError('Retired host lacks matching release and PBS end evidence')
        key = (host, pool, physical, job)
        missing.add(key)
        if end['reason'] == 'WORKER_EXIT':
            continue  # Earlier clean sessions share the final worker's physical fence.
        crash = crashes.get(directory.name, {})
        previous = crash.get('previous', {})
        if (previous.get(host) != directory.name or crash.get('physical') != physical
                or crash.get('job_id') != job or type(crash.get('returncode')) is not int
                or crash['returncode'] != end['returncode']):
            raise ValueError('Retired host lacks matching release and PBS end or crash inventory')
        # This is the durable selection written by verify_interrupted_attachment.
        selection = pilot.read(root/'recovery'/hashlib.sha256(encode(previous)).hexdigest()/'SESSIONS.json', {})
        successor = selection.get('selected', {}).get(host)
        if (selection.get('previous') != previous or not re.fullmatch(r'[0-9a-f]{32}', successor or '')
                or selection.get('release_bindings', {}).get(host) != dict(slot=pool.name, token=physical, job_id=job)):
            raise ValueError('Retired crash has no matching successor selection')
        child = root/'allocations'/successor
        if (pilot.read(child/'SESSION_END.json', {}).get('reason') != 'DETACHED_BEFORE_START'
                or pilot.read(child/'CONTROL.json', {}).get('stop') is not True
                or any((child/name).exists() for name in ('SESSION_START.json', 'PILOT.json'))):
            raise ValueError('Retired successor was not detached before start')
        detached.add(key)
    if proved != set(retired):
        raise ValueError('Missing started session for retired host')
    if missing != detached:
        raise ValueError('Retired host lacks matching release and PBS end evidence')
    if missing:
        # qstat is read-only. Do not use physical() or write scheduler receipts.
        jobs = pilot.gateway.qstat(*sorted({job for _, _, _, job in missing}))
        for _, _, physical, job in missing:
            row = jobs.get(job, {})
            if row.get('job_state') != 'F' or row.get('Job_Name') != 'RPE'+physical[:12]:
                raise ValueError('Retired reservation has no matching finished PBS job: '+job)


def verify_stopped_attachment(root,spec,plan,resume,generation,*,launcher=None):
    """One compute-side ownership reconciliation for the whole resumed fleet."""
    import fcntl
    from rpe_pbs_gateway import matches_scheduler_end
    previous,selected=resume['previous'],resume['selected']
    hosts=set(plan_hosts(plan))
    host=spec['profile']['host_id'];update=resume['release_update']
    validate_release_update(update)
    retired = retired_hosts(update, plan)
    hosts -= retired
    if (host not in hosts or set(resume['inboxes']) != hosts
            or set(previous)!=hosts or set(selected)!=hosts or set(resume['reservations'])!=hosts
            or len(set(previous.values()))!=len(hosts) or len(set(selected.values()))!=len(hosts)
            or set(previous.values())&set(selected.values()) or selected[host]!=spec['token']
            or any(not re.fullmatch(r'[0-9a-f]{32}',t) for t in (*previous.values(),*selected.values()))
            or resume['stop'].get('reason')!='USER_REQUESTED_STOP'
            or resume['stop'].get('sessions',previous)!=previous):
        raise ValueError('Stopped resume session set differs')
    if retired or 'retirement_parent' in resume:
        parent = resume.get('retirement_parent')
        path = root/'recovery'/hashlib.sha256(encode(parent)).hexdigest()/'SESSIONS.json'
        prior = read(path) if parent and path.is_file() else {}
        prior = prior.get('resume', prior)
        if (not retired or prior.get('previous') != parent or prior.get('selected') != previous
                or retired_hosts(prior.get('release_update'), plan) != retired):
            raise ValueError('Stopped resume retirement differs from saved selection')
    parents=stopped_inboxes(root,resume['reservations'],[h+'='+p for h,p in resume['inboxes'].items()])
    if Path(parents[host]).parent.resolve()!=Path(generation).resolve():
        raise ValueError('Stopped resume targets another physical generation')
    predecessor=root/'allocations'/previous[host]
    if (predecessor/'SESSION_END.json').is_file() and read(predecessor/'SESSION_END.json').get('reason')=='DETACHED_BEFORE_START':
        raise ValueError('Stopped resume predecessor was detached before start; reconcile the prior selection')
    before=read(predecessor/'SPEC.json')
    if stopped_resume_spec(before,spec['token'],resume['reservations'][host],update,plan=plan)!=spec:
        raise ValueError('Stopped resume changed fixed worker or scientific resources')
    verify_assignment_runtime(spec,plan,launcher)
    marker=root/'recovery'/hashlib.sha256(encode(previous)).hexdigest()
    marker.mkdir(parents=True,exist_ok=True)
    shared=root/'independent-search';shared.mkdir(parents=True,exist_ok=True)
    active_stop=shared/'STOP_REQUESTED.json'
    def check_stop(archived,saved):
        for token in selected.values():
            control=root/'allocations'/token/'CONTROL.json'
            if control.is_file() and read(control).get('stop') is True:
                raise StoppedResumeCancelled('Stopped resume encountered a new session STOP')
        if active_stop.exists():
            previous_stop=read(active_stop)
            if previous_stop.get('reason')=='USER_REQUESTED_STOP' and previous_stop.get('sessions')==selected:
                raise StoppedResumeCancelled('Stopped resume encountered a new RUN STOP')
            if (archived.exists() or previous_stop.get('reason')!='USER_REQUESTED_STOP'
                    or previous_stop.get('sessions',previous)!=previous):
                raise ValueError('Stopped resume encountered a new or scientific RUN STOP')
            if saved is not None:
                # If the verified transition had no shared STOP (usual
                # single-host case), a subsequently appearing bare marker
                # is not the old fence. Never archive it on a packet retry.
                if 'prior_shared_stop' in saved:
                    if saved['prior_shared_stop']!=previous_stop:
                        raise ValueError('Stopped resume encountered a changed RUN STOP')
                elif previous_stop.get('sessions')!=previous:
                    # Earlier transition format did not record absence.
                    # Do not guess which generation a bare marker belongs to.
                    raise ValueError('Stopped resume encountered an ambiguous RUN STOP')
            return previous_stop
        return None

    with (marker/'OWNER.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        record=marker/'SESSIONS.json'
        archived=marker/'STOP_REQUESTED.json'
        saved=read(record) if record.exists() else None
        if saved is not None and saved.get('resume',saved)!=resume:
            raise ValueError('A different successor fleet already owns this RUN')
        check_stop(archived,saved)
        if saved is None or not any((root/'allocations'/token/'SESSION_START.json').exists()
                                    for token in selected.values()):
            # Recheck an already verified but never started fleet after a
            # failed attachment. Once any successor starts, the original
            # fleet-wide ownership reconciliation is the durable fence.
            # All package OWNER locks and immutable old session receipts are
            # checked, but accepted Q3 and price history stays in its original
            # queue: no predecessor import/rehashing or new scientific call.
            sys.path[:0]=[str(Path(update['worker_root'])/'src'),str(Path(update['worker_root'])/'scripts')]
            from rpe_pbs_release_interruption import reconcile_stopped_attempts, reconciliation_needed
            plan_path=Path(spec['profile']['pbs']['offline_plan']['path'])
            options = dict(retired=retired) if retired else {}
            inventory=ended_inventory(plan_path,previous,ownership_only=True,**options)
            for h,row in inventory['sessions'].items():
                control=row.get('control',{})
                end=row.get('session_end') or {}
                allocation_ended = not end and matches_scheduler_end(
                    row.get('allocation_end'), previous[h], (row.get('pilot') or {}).get('token'),
                    (row.get('session_start') or {}).get('job_id'))
                if (row.get('session')!=previous[h] or control.get('stop') is not True
                        or 'transport_release_update' in control
                        or not (allocation_ended or (end.get('reason')=='WORKER_EXIT' and end.get('returncode')==0))):
                    raise ValueError('Stopped resume requires user-stopped sessions with exact end evidence')
            # No older or unrelated session may still own this RUN.
            # Attribute every started session, even when the last selection
            # for a retired host detached before start. Never infer an end
            # from an idle node, a worker exit alone or missing PBS history.
            started_sessions = []
            for directory in (root/'allocations').iterdir():
                # The selected successor may already have started: the keeper
                # attaches it while the rollout probe applies the same packet.
                if (directory.name in previous.values() or directory.name in selected.values()
                        or not (directory/'SESSION_START.json').exists()):
                    continue
                if retired:
                    started_sessions.append(directory)
                ended=directory/'SESSION_END.json'
                if ended.exists():
                    value=read(ended)
                    code=value.get('returncode')
                    if (value.get('reason') in ('WORKER_EXIT','WORKER_ERROR') and type(code) is int
                            and (value['reason']=='WORKER_EXIT')==(code==0)):
                        continue
                    if value.get('reason')=='HISTORY_ABSENT_NODE_LOCK_FREE':
                        # An older physical job can have expired from PBS
                        # history. Accept only its existing exact lock-free
                        # terminal proof, not missing scheduler data alone.
                        import rpe_pbs_pilot as pilot
                        binding=read(directory/'PILOT.json')
                        started=read(directory/'SESSION_START.json')
                        gen=pilot.session_pool(root,binding)/'allocations'/pilot.safe_id(binding['token'])
                        history=gen/'HISTORY_ABSENT.json'
                        if (gen/'RELEASE.json').is_file() and history.is_file() and read(history).get('job_id')==started.get('job_id'):
                            continue
                proof=directory/'ALLOCATION_END.json'
                if proof.exists():
                    value=read(proof)
                    started=read(directory/'SESSION_START.json')
                    binding=read(directory/'PILOT.json')
                    if matches_scheduler_end(value,directory.name,binding.get('token'),started.get('job_id')):
                        continue
                raise ValueError('Another RUN session has no end evidence')
            if retired:
                verify_retired_sessions(root, spec['profile']['pbs']['offline_plan'], retired,
                                        started_sessions, resume.get('retired_crashes', {}))
                for row in inventory['packages'].values():
                    owners = row.get('unresolved_owner_sessions', [])
                    if len(owners) != len(row['unresolved']) or not set(owners) <= set(previous.values()):
                        raise ValueError('Stopped resume has retired or unknown unresolved ownership')
            if reconciliation_needed(inventory):
                from trottertracks.rpe_pbs_ledger_lifecycle import close_local_ledger
                for package, row in inventory['packages'].items():
                    if not row.get('unresolved'):
                        continue
                    part = shared/'parts'/package
                    location = read_ledger_location(part)
                    if location and location['mode'] == 'LOCAL' and location['state'] == 'ENDED':
                        with (part/'OWNER.lock').open('r+b') as lock:
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            close_local_ledger(part, nfs=True)
                reconcile_stopped_attempts(plan_path,previous,inventory,**options)
                inventory=ended_inventory(plan_path,previous,ownership_only=True,**options)
            if inventory['status']!='PASS':
                raise ValueError('Stopped resume has unresolved attempt ownership')
        with (shared/'STOP.lock').open('a+b') as stop_lock:
            fcntl.flock(stop_lock,fcntl.LOCK_EX)
            retire=check_stop(archived,saved)
            if saved is None:
                exact_file(record,encode(dict(resume=resume,prior_shared_stop=retire)))
            if retire is not None:
                os.replace(active_stop,archived)


def collect_reports(output, inventory_file):
    """Explicit transfer/merge of ended package summaries; raw receipt adoption is separate."""
    run, multi, packets = selected_packets(output)
    if not multi:
        raise ValueError('Use the existing single-node recovery for legacy single-node packets')
    plan = read(run/'PBS_PARTITION_PLAN.json')
    inventory = read(inventory_file)
    root = packets[0][4]
    alias = packets[0][2]['ssh_alias']
    tokens = {host: spec['token'] for host, _, _, spec, _ in packets}
    observed = inventory.get('sessions', {})
    packages = inventory.get('packages', {})
    if (inventory.get('ownership_only') or inventory.get('status') not in ('PASS','HOLD') or inventory.get('namespace') != root.name
            or inventory.get('plan_sha256') != hashlib.sha256(encode(plan)).hexdigest()
            or tokens != {host: row['session'] for host,row in observed.items()}
            or set(packages) != {p['id'] for p in plan['packages']}):
        raise ValueError('Final inventory does not match this RUN and its packages')
    # The existing result reader preserves arbitrary-size exact Q3 integers.
    sys.path.insert(0, str(ROOT/'src'))
    from trottertracks.rpe_pbs_offline import COMPRESSED_BLOCK_REPORT, expand_compressed_report, publish_partition_view
    from trottertracks.rpe_q3_worker import atomic
    import fcntl
    coverage = {}
    pending = []
    history = run/'distributed'/'pbs'/'offline-history'
    with tempfile.TemporaryDirectory(prefix='rpe-final-reports-') as temporary:
        staging = Path(temporary)
        for package, row in packages.items():
            saved = row['coverage']
            coverage[package] = dict(saved, counts=row['counts'])
            if (saved.get('counts', {}) != row['counts'] or row.get('unresolved')
                    or saved.get('export_pending') or saved.get('export_hold')):
                # Summaries that have actually been saved are still useful
                # during a candidate-local hold. Never call their coverage
                # terminal or install a final ownership recovery receipt.
                pending.append(package)
                observed = coverage[package]
                observed['observed_termination'] = observed.pop('termination',None)
                observed['import_pending'] = 'FINAL_QUEUE_OR_EXPORT_UNSETTLED'
            reports = saved.get('reports', {})
            if not set(reports) <= {'ROUND_RESULT.json','SCOPE_MAP.json',COMPRESSED_BLOCK_REPORT}:
                raise ValueError('Unexpected package report name')
            for name, size in reports.items():
                target = staging/package/name
                target.parent.mkdir(parents=True, exist_ok=True)
                source = root/'independent-search'/'reports'/package/name
                subprocess.run(['scp','-q','-o','BatchMode=yes','-o',SSH_CONNECT_OPTION,
                                alias+':'+str(source),str(target)],check=True)
                if target.stat().st_size != size:
                    raise ValueError('Saved package report size differs: '+package+'/'+name)
                if name == COMPRESSED_BLOCK_REPORT:
                    expand_compressed_report(target, target.with_name('ROUND_RESULT.json'))
                    target.unlink()
                    target = target.with_name('ROUND_RESULT.json')
                read(target)
        final = inventory['status']=='PASS' and not pending
        recovery = run/'PBS_FILE_ASSIGNMENT_RECOVERY.json'
        with (run/'ROUND_REPORT.lock').open('a+b') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if recovery.is_file() and (not final or read(recovery)!=inventory):
                raise ValueError('An existing final ownership inventory differs; preserve its original evidence')
            for file in staging.glob('*/*.json'):
                target = history/'reports'/file.parent.name/file.name
                target.parent.mkdir(parents=True,exist_ok=True)
                # This is a derived compact report, not an original Q3 or
                # preparation receipt. A later settled snapshot may replace
                # the earlier partial view; the PBS originals remain intact.
                with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as stream:
                    update = Path(stream.name)
                    stream.write(file.read_bytes())
                try:
                    update.replace(target)
                finally:
                    update.unlink(missing_ok=True)
            coverage_file = history/'coverage'/'file-assignment-final.json'
            coverage_file.parent.mkdir(parents=True,exist_ok=True)
            atomic(coverage_file, dict(parts=coverage))
            if final:
                exact_file(recovery,encode(inventory))
            publish_partition_view(run,locked=True)
    # No fabricated EXIT, harvested flag, or raw result adoption.
    return dict(status='REPORTS_COLLECTED' if final else 'REPORTS_PARTIAL',
                ownership=inventory['status'], packages=len(packages), pending_packages=pending)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', type=Path, metavar='RUN')
    mode.add_argument('--apply', '--apply-assignment', type=Path, metavar='PACKET')
    mode.add_argument('--apply-stopped-inbox', type=Path, metavar='PACKET',
                      help='Apply an explicitly selected stopped-resume packet on its keeper allocation')
    mode.add_argument('--prepare-interrupted-resume', type=Path, metavar='PREVIOUS_PACKET')
    mode.add_argument('--prepare-release-update', type=Path, metavar='PREVIOUS_PACKET')
    mode.add_argument('--prepare-stopped-resume', type=Path, metavar='PREVIOUS_PACKET')
    mode.add_argument('--drain-for-release-update', type=Path, metavar='REMOTE_PLAN')
    mode.add_argument('--drain-and-inventory-for-release-update', type=Path, metavar='REMOTE_PLAN')
    parser.add_argument('--drain-wait-seconds', type=float, default=600,
                        help='Maximum wait for old sessions in the one-shot compute operation, not a calculation limit')
    parser.add_argument('--retarget-from', metavar='SHA',
                        help='Select a different transport during the same drain, if SHA is still selected')
    parser.add_argument('--publish-after-prepare', action='store_true',
                        help='Prepare and publish the selected release packet in one local operation')
    parser.add_argument('--release-file', type=Path, help='Fixed worker root/SHA and optional launcher/supply settings')
    parser.add_argument('--reservation', action='append', help='HOST=SLOT for interrupted same-RUN recovery')
    mode.add_argument('--publish', type=Path, metavar='LOCAL_PACKET')
    mode.add_argument('--stop', type=Path, metavar='LOCAL_PACKET')
    mode.add_argument('--status', type=Path, metavar='LOCAL_PACKET')
    mode.add_argument('--cancel-pbs-job', metavar='PBS_JOB_ID', help='Explicitly cancel one physical keeper job')
    mode.add_argument('--pbs-job-status', metavar='PBS_JOB_ID', help='Check one physical keeper job through PBS')
    parser.add_argument('--pbs-ssh-alias', help='Configured PBS login alias for scheduler-only operations')
    parser.add_argument('--pbs-keeper-token', help='Physical keeper generation token from the selected reservation')
    mode.add_argument('--ended-inventory', type=Path, metavar='REMOTE_PLAN')
    mode.add_argument('--collect-reports', type=Path, metavar='LOCAL_PACKET')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--remote-packet', action='append', help='Common legacy directory or HOST=INBOX per node')
    parser.add_argument('--remote-script', help='Fixed compute-site gateway zipapp or file-assignment script')
    parser.add_argument('--instruction')
    parser.add_argument('--session', action='append', help='HOST=TOKEN for the explicit final inventory')
    parser.add_argument('--retry-stopped-preparation', action='append', default=[], metavar='JOB=ATTEMPT',
                        help='Allow a stopped H-chain compile to be regenerated by the successor')
    parser.add_argument('--inventory-file', type=Path)
    parser.add_argument('--legacy-submit', action='store_true')
    args = parser.parse_args()
    scheduler_job = args.cancel_pbs_job or args.pbs_job_status
    if scheduler_job and not (args.pbs_ssh_alias and args.pbs_keeper_token):
        parser.error('PBS job operations need --pbs-ssh-alias and --pbs-keeper-token')
    if not scheduler_job and (args.pbs_ssh_alias or args.pbs_keeper_token):
        parser.error('PBS job identity options apply only to scheduler-only operations')
    if args.retry_stopped_preparation and not args.ended_inventory:
        parser.error('--retry-stopped-preparation applies to --ended-inventory')
    release_mode = args.prepare_release_update or args.prepare_stopped_resume or args.drain_for_release_update or args.drain_and_inventory_for_release_update
    if args.publish_after_prepare and not (args.prepare_release_update or args.prepare_stopped_resume):
        parser.error('--publish-after-prepare applies to release or stopped resume preparation')
    if args.release_file and not release_mode:
        parser.error('--release-file applies only to release updates')
    if args.retarget_from and not (args.drain_for_release_update or args.drain_and_inventory_for_release_update):
        parser.error('--retarget-from applies only to a release drain')
    if release_mode:
        if not args.release_file:
            parser.error('Release update requires --release-file')
    if args.apply:
        apply_command(args.apply)
    elif args.apply_stopped_inbox:
        packet = args.apply_stopped_inbox.resolve()
        if packet.parent.name != 'assignments':
            parser.error('Stopped resume requires the selected keeper inbox')
        apply(packet, generation=packet.parent.parent)
    elif args.drain_for_release_update or args.drain_and_inventory_for_release_update:
        if not args.session:
            parser.error('Release drain requires every --session HOST=TOKEN')
        sessions = dict(value.split('=',1) for value in args.session)
        if len(sessions) != len(args.session):
            parser.error('Repeated release drain host')
        options = dict(retarget_from=args.retarget_from) if args.retarget_from else {}
        if args.drain_and_inventory_for_release_update:
            result = drain_and_inventory(args.drain_and_inventory_for_release_update,sessions,
                                         read(args.release_file),wait_seconds=args.drain_wait_seconds,**options)
            if args.output and result['status'] in ('PASS','HOLD'):
                exact_file(args.output,encode(result))
        else:
            result = request_release_drain(args.drain_for_release_update,sessions,read(args.release_file),**options)
        print(json.dumps(result))
    elif args.prepare_release_update:
        if not all((args.output,args.inventory_file,args.remote_packet,args.remote_script)) or args.reservation:
            parser.error('Release update requires output, inventory and fixed delivery paths; reservations come from the ended inventory')
        sys.path.insert(0, str(ROOT/'src'))
        result = prepare_interrupted_resume(args.prepare_release_update,args.output,read(args.inventory_file),
              None,args.remote_packet,args.remote_script,release_update=read(args.release_file))
        if args.publish_after_prepare:
            result = dict(result,publication=publish(args.output))
        print(json.dumps(result))
    elif args.prepare_stopped_resume:
        if not all((args.output,args.reservation,args.remote_packet,args.remote_script)) or args.inventory_file or args.legacy_submit:
            parser.error('Stopped resume needs selected reservations, exact keeper inboxes, output and release; no predecessor inventory')
        sys.path.insert(0,str(ROOT/'src'))
        slots = dict(item.split('=',1) for item in args.reservation)
        if len(slots)!=len(args.reservation):
            parser.error('Repeated recovery host')
        result=prepare_stopped_resume(args.prepare_stopped_resume,args.output,slots,args.remote_packet,
                                      args.remote_script,release_update=read(args.release_file))
        if args.publish_after_prepare:
            result=dict(result,publication=publish(args.output))
        print(json.dumps(result))
    elif args.prepare_interrupted_resume:
        if not all((args.output, args.inventory_file, args.reservation, args.remote_packet, args.remote_script)):
            parser.error('Interrupted resume needs output, inventory, reservations, remote packet paths and entry')
        sys.path.insert(0, str(ROOT/'src'))
        slots = dict(item.split('=',1) for item in args.reservation)
        if len(slots) != len(args.reservation):
            parser.error('Repeated recovery host')
        print(json.dumps(prepare_interrupted_resume(args.prepare_interrupted_resume, args.output,
              read(args.inventory_file), slots, args.remote_packet, args.remote_script)))
    elif args.publish:
        print(json.dumps(publish(args.publish, legacy_submit=args.legacy_submit)))
    elif args.stop:
        sys.path.insert(0, str(ROOT/'src'))
        print(json.dumps(request_stop(args.stop)))
    elif args.status:
        print(json.dumps(status(args.status)))
    elif scheduler_job:
        operation = cancel_pbs_job if args.cancel_pbs_job else scheduler_job_status
        print(json.dumps(operation(args.pbs_ssh_alias, scheduler_job, args.pbs_keeper_token)))
    elif args.ended_inventory:
        if not args.session:
            parser.error('Final inventory requires every --session HOST=TOKEN')
        sessions = dict(value.split('=', 1) for value in args.session)
        if len(sessions) != len(args.session):
            parser.error('Repeated inventory host')
        selected = set()
        for value in args.retry_stopped_preparation:
            job, _, attempt = value.partition('=')
            if not all(re.fullmatch(r'[A-Za-z0-9_-]+', item) for item in (job, attempt)):
                parser.error('Use JOB=ATTEMPT for stopped H-chain compile retries')
            selected.add((job, attempt))
        result = ended_inventory(args.ended_inventory, sessions, retry_stopped_preparation=selected)
        if args.output:
            exact_file(args.output, encode(result))
        print(json.dumps(result))
    elif args.collect_reports:
        if not args.inventory_file:
            parser.error('Report collection requires --inventory-file from the compute-node final inventory')
        print(json.dumps(collect_reports(args.collect_reports, args.inventory_file)))
    else:
        if not all((args.output, args.remote_packet, args.remote_script, args.instruction)):
            parser.error('Prepare requires --output, --remote-packet, --remote-script and an explicit Start instruction')
        print(json.dumps(prepare(args.prepare, args.output, args.remote_packet, args.remote_script, args.instruction)))


if __name__ == '__main__':
    main()
