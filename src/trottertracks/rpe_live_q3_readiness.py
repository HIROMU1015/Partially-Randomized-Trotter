"""Request-specific dry-checks using the already deployed worker and adapter."""
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from functools import lru_cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import zlib

from . import rpe_q3_coordinator as Q
from .rpe_pbs import task_estimate


_RECEIPT_LOCKS = tuple(threading.Lock() for _ in range(64))


class ReadinessConnections:
    """One private OpenSSH master per target for short metadata checks."""

    # Leave room for the relay and gateway, even with the usual SSH limit of
    # ten sessions per connection. This bounds handshakes, not job CPU slots.
    channels_per_host = 8

    def __init__(self):
        self.sockets = tempfile.TemporaryDirectory(prefix='rpe-q3-probe-', dir='/tmp')
        self.locks = {}
        self.lock = threading.Lock()
        self.closed = False

    def options(self, ssh, alias):
        if Path(ssh[0]).name != 'ssh':
            return []
        token = hashlib.sha256(json.dumps([list(ssh), alias]).encode()).hexdigest()[:16]
        path = Path(self.sockets.name)/token
        with self.lock:
            target_lock = self.locks.setdefault(token, threading.Lock())
        with target_lock:
            if self.closed:
                raise OSError('Readiness connection pool closed')
            control = ['-o', 'ControlPath='+str(path)]
            flags = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=6']
            checked = path.is_socket() and subprocess.run([*ssh, *control, '-O', 'check', alias],
                stdin=subprocess.DEVNULL, capture_output=True, timeout=2).returncode == 0
            if not checked:
                subprocess.run([*ssh, *control, *flags, '-o', 'ControlMaster=yes', '-o', 'ControlPersist=15',
                                '-fNT', alias], stdin=subprocess.DEVNULL, capture_output=True, timeout=9, check=True)
            return [*control, '-o', 'ControlMaster=auto', '-o', 'ControlPersist=15']

    def close(self):
        with self.lock:
            self.closed = True
            self.sockets.cleanup()


@lru_cache(maxsize=8)
def relay_type(script):
    if script is None:
        from run_rpe_q3_relay import Relay
        return Relay
    spec = importlib.util.spec_from_file_location('_rpe_selected_q3_relay', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Relay

_REMOTE_PROBE = (
    'import base64,io,json,sys,zlib;v=json.load(sys.stdin);'
    'code=zlib.decompress(base64.b64decode(v.pop("probe_code")));'
    'sys.stdin=io.StringIO(json.dumps(v));exec(code)'
)

# Runs at the host. This only invokes the existing no-science readiness entry.
_HOST_PROBE = r"""
import base64
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

payload = json.load(sys.stdin)
root = Path(payload['worker_root'])
if payload.get('native_worker_script'):
    root = runpy.run_path(payload['native_worker_script'])['load_overlay']()
else:
    sys.path.insert(0, str(root/'src'))
from trottertracks import rpe_host_eligibility
from trottertracks.rpe_host_profiles import profile_core, select_host_profile

assignment = payload['assignment']
with tempfile.TemporaryDirectory(prefix='rpe-q3-live-') as directory:
    base = Path(directory)
    profile = Path(payload['profile_path']) if payload.get('profile_path') else base/'profile.json'
    if not payload.get('profile_path'):
        profile.write_text(json.dumps(payload['profile']))
    configured = json.loads(profile.read_text())
    if (assignment.get('required_release') and payload.get('deployment') and
            'input_objects' not in payload and 'input_pack' not in payload):
        try:
            from trottertracks import rpe_release_deployment
            prepare = getattr(rpe_release_deployment, 'prepare_worker_assignment', None)
            if prepare is not None:
                prepare(configured, assignment, payload['deployment'])
        except ImportError:
            pass  # An older worker can still check assets already placed for its fixed release.
        except (OSError, KeyError, ValueError, subprocess.SubprocessError) as error:
            print(json.dumps(dict(status='HOLD', reason='WORKER_DEPLOYMENT_HOLD: '+str(error))))
            raise SystemExit(0)
    effective = select_host_profile(configured, assignment)
    if 'q3_initial_cpu_count' in effective:
        # The fixed dry-check runner can predate the transport selector.
        # Give it the same selected profile that the worker will own.
        profile = base/'selected-profile.json'
        profile.write_text(json.dumps(effective))
    route = assignment['request']['route']
    if route.get('input_storage') == 'HCHAIN_Q3_CAS_V1':
        from trottertracks.rpe_preparation_artifacts import hchain_q3_hashes, worker_cache
        hashes = set(hchain_q3_hashes(assignment['request']).values())
        cache = worker_cache(effective)
        blobs = payload.get('input_artifact_blobs', {})
        if not set(blobs) <= hashes:
            raise ValueError('Q3 CAS input delivery outside assignment references')
        cache.put(blobs)
        absent = cache.missing(hashes)
        if absent:
            print(json.dumps(dict(status='NEEDS_Q3_CAS_INPUTS', hashes=absent)))
            raise SystemExit(0)
    repositories = {Path(effective['root']).resolve()}
    view = effective.get('route_views', {}).get(route.get('view_commit'))
    if view:
        repositories.add(Path(view).resolve())
    if route['kind'] in ('prdf_d2_split','prdf_d2_common_entry'):
        inner = effective.get('route_views', {}).get('27e70efe533862f38f4080aabb9cdd3ad1749fe9')
        if inner:
            repositories.add(Path(inner).resolve())

    def git(repo, *args, **kwargs):
        return subprocess.run(['git', *args], cwd=repo, capture_output=True,
                              env=dict(os.environ, GIT_NO_LAZY_FETCH='1', GIT_TERMINAL_PROMPT='0'), **kwargs)

    cache = None
    if payload.get('metadata_cache'):
        import importlib.util
        spec = importlib.util.spec_from_file_location('_rpe_local_readiness_io',payload['metadata_cache_helper'])
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        cache = helper.ReadinessObservationCache(payload['metadata_cache'])

    def unavailable_inputs(repo, rows):
        if not rows:
            return []
        locators = [os.fsencode(row['commit'] + ':' + row['path']) for row in rows]
        # Do one lookup per checkout for the common case. If Git cannot
        # enumerate a partial object store, preserve the per-locator fallback.
        if all(b'\n' not in locator and b'\x00' not in locator for locator in locators):
            batch = git(repo, 'cat-file', '--batch-check=%(objecttype)',
                        input=b'\n'.join(locators) + b'\n')
            reports = batch.stdout.split(b'\n')[:-1]
            if (not batch.returncode and len(reports) == len(rows)
                    and all(report in (b'blob', b'tree', b'commit', b'tag')
                            or report.endswith(b' missing') for report in reports)):
                return [row for row, report in zip(rows, reports) if report.endswith(b' missing')]
        return [row for row, locator in zip(rows, locators)
                if git(repo, 'cat-file', '-e', locator).returncode]

    # Input commits may be newer than this fixed scientific checkout.
    # Install their missing objects only; the checkout and its refs stay fixed.
    missing = []
    for repo in sorted(repositories):
        rows = assignment['input_hashes'] + payload.get('input_dependencies', [])
        locators = (cache.missing_git_inputs(repo, rows, lambda pending: unavailable_inputs(repo,pending))
                    if cache is not None else unavailable_inputs(repo,rows))
        if not locators:
            continue
        if 'input_pack' in payload:
            pack = base64.b64decode(payload['input_pack'], validate=True)
            if hashlib.sha256(pack).hexdigest() != payload['input_pack_sha256']:
                raise ValueError('Q3 input object pack hash differs')
            before = git(repo, 'rev-parse', 'HEAD', check=True).stdout
            git(repo, 'index-pack', '--stdin', '--keep=RPE fixed Q3 inputs', input=pack, check=True)
            if git(repo, 'rev-parse', 'HEAD', check=True).stdout != before:
                raise ValueError('Q3 checkout SOURCE changed during input installation')
            for row in locators:
                blob = git(repo, 'show', row['commit']+':'+row['path'], check=True).stdout
                if hashlib.sha256(blob).hexdigest() != row['sha256']:
                    raise ValueError('Installed Q3 input hash differs: '+row['path'])
        else:
            anchors = [commit for commit in payload.get('input_anchors', [])
                       if git(repo, 'cat-file', '-e', commit+'^{tree}').returncode == 0]
            objects = payload.get('input_objects', [])
            absent = []
            if objects:
                scanned = git(repo, 'cat-file', '--batch-check', input=('\n'.join(objects)+'\n').encode())
                if scanned.returncode:
                    # Git may abort batch lookup for a missing promisor object.
                    # Per-object existence checks still work in partial clones.
                    absent = [oid for oid in objects if git(repo, 'cat-file', '-e', oid).returncode]
                else:
                    absent = [row.split()[0] for row in scanned.stdout.decode().splitlines() if row.endswith(' missing')]
            missing.append(dict(commits=sorted({row['commit'] for row in locators}), anchors=anchors, objects=absent))
    if missing:
        print(json.dumps(dict(status='NEEDS_Q3_INPUT_OBJECTS', repositories=missing)))
        raise SystemExit(0)

    request = base/'ASSIGNMENT.json'
    request.write_text(json.dumps(assignment))
    output = base/'check'
    command = [sys.executable, '-B', str(root/'scripts/check_rpe_q3_host_readiness.py'),
               '--assignment', str(request), '--profile', str(profile), '--output', str(output)]
    if cache is not None:
        command += ['--metadata-cache', payload['metadata_cache']]
    try:
        checked = subprocess.run(command, capture_output=True, text=True, timeout=90)
    except subprocess.TimeoutExpired as error:
        # The local controller started this probe in its own session. The
        # inner timeout kills only its direct child in subprocess.run; also
        # stop the remaining descendants of this read-only probe.
        if payload.get('local_probe_group') and os.getpgrp()==os.getpid():
            import signal
            print(json.dumps(dict(status='HOLD',reason=str(error))),flush=True)
            os.killpg(os.getpgrp(),signal.SIGKILL)
        raise
    result = json.loads((output/'READINESS.json').read_text()) if (output/'READINESS.json').exists() else {}
    if checked.returncode or result.get('status') != 'REAL_HOST_DRY_CHECK_PASS':
        dry = result.get('adapter_result') or {}
        print(json.dumps(dict(status='HOLD', reason=dry.get('reason') or result.get('error') or checked.stderr[-2000:])))
    elif result.get('scientific_evaluation_calls') != 0 or result.get('request_sha256') != assignment['request_sha256']:
        raise ValueError('Dry-check changed the request or executed a scientific call')
    elif (policy := (assignment['request'].get('execution_profile') or {}).get('q3_evaluation_policy')) and (
            (result.get('adapter_result') or {}).get('q3_evaluation_policy') != policy):
        print(json.dumps(dict(status='HOLD', reason='Worker adapter did not recognize the selected Q3 evaluation policy')))
    else:
        checked_fingerprint = getattr(rpe_host_eligibility, 'fingerprint_after_dry_check', None)
        fingerprint = (checked_fingerprint(assignment, configured, result) if checked_fingerprint
                       else rpe_host_eligibility.current_host_fingerprint(assignment, configured))
        print(json.dumps(dict(status='PASS', request_sha256=assignment['request_sha256'],
                              fingerprint=fingerprint, profile=profile_core(effective),
                              evaluator=(result.get('adapter_result') or {}).get('evaluator'))))
"""


def run_local_readiness_probe(command, payload, *, timeout=120, stopped=None):
    """A timed-out read-only probe must not leave adapter/Git children behind."""
    if os.name != 'posix' or not payload.get('local_probe_group'):
        return subprocess.run(command,input=json.dumps(payload),text=True,
                              capture_output=True,timeout=timeout)
    import signal
    # communicate(None) does not resume writing stdin after a timed-out
    # communicate(payload) on POSIX. Give the probe its complete request
    # before polling it so a slow startup cannot leave it waiting for EOF.
    with tempfile.TemporaryFile(mode='w+', encoding='utf-8', dir='/tmp') as request:
        json.dump(payload, request)
        request.seek(0)
        process = subprocess.Popen(command, stdin=request, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        deadline = time.monotonic() + timeout
        while True:
            if stopped is not None and stopped():
                raise InterruptedError('Local Q3 readiness probe stopped with its controller')
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(command, timeout)
            try:
                stdout, stderr = process.communicate(timeout=min(remaining, 1) if stopped else remaining)
                break
            except subprocess.TimeoutExpired:
                if stopped is None:
                    raise
    except (InterruptedError, subprocess.TimeoutExpired):
        try:os.killpg(process.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        try:process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            # The signal is already pending for blocked kernel I/O. The
            # direct probe is reaped separately; don't wait forever on a
            # pipe held open by a D-state descendant.
            for stream in (process.stdin,process.stdout,process.stderr):
                if stream is not None:stream.close()
            try:process.wait(timeout=5)
            except subprocess.TimeoutExpired:pass  # SIGKILL pending on kernel I/O
        raise
    return subprocess.CompletedProcess(command,process.returncode,stdout,stderr)


def _supply_inputs(executor, payload, invoke, response):
    """Reuse the host's existing input objects and send the missing delta."""
    repositories = response['repositories']
    anchors = set.intersection(*(set(row['anchors']) for row in repositories))
    if not anchors:
        return dict(status='HOLD', reason='Q3 input delivery requires a placed fixed Git base')
    commits = {commit for row in repositories for commit in row['commits']}
    inputs = payload['assignment']['input_hashes'] + payload.get('input_dependencies', [])
    if not anchors <= set(payload['input_anchors']) or not commits <= {row['commit'] for row in inputs}:
        raise ValueError('Worker Git input inventory is outside the fixed Q3 assignment')
    root = executor.computation_root
    # An exact Git locator needs its commit, path trees and blob. Checking
    # the whole ancestry sends large unrelated histories to sparse workers.
    locators = []
    for row in inputs:
        commit = row['commit']
        if commit in commits:
            path = Path(row['path'])
            locators.extend([commit, commit+'^{tree}',
                             *(commit+':'+p.as_posix() for p in (*path.parents, path) if p != Path('.'))])
    started = time.monotonic()
    objects = set(subprocess.check_output(['git', 'rev-parse', *locators], cwd=root, text=True).split())
    timing = dict(locator_seconds=time.monotonic()-started, offered_objects=len(objects))
    started = time.monotonic()
    try:
        inventory = invoke(dict(payload, input_objects=sorted(objects)))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        return dict(status='HOLD', reason='Q3 input inventory: '+str(error)[-1500:],
                    input_transfer=dict(timing, inventory_seconds=time.monotonic()-started))
    timing['inventory_seconds'] = time.monotonic()-started
    if inventory['status'] != 'NEEDS_Q3_INPUT_OBJECTS':
        return inventory
    needed = sorted({oid for row in inventory['repositories'] for oid in row['objects']})
    if not needed:
        return dict(status='HOLD', reason='Q3 input locator missing despite available Git objects')
    if not set(needed) <= set(objects):
        raise ValueError('Worker requested objects outside the fixed Q3 input delta')
    started = time.monotonic()
    content = subprocess.check_output(['git', 'pack-objects', '--stdout', '--window=0'], cwd=root,
                                      input=('\n'.join(needed)+'\n').encode())
    sha256 = hashlib.sha256(content).hexdigest()
    timing.update(objects=len(needed), bytes=len(content), sha256=sha256, pack_seconds=time.monotonic()-started)
    started = time.monotonic()
    try:
        result = invoke(dict(payload, input_pack=base64.b64encode(content).decode(), input_pack_sha256=sha256))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        result = dict(status='HOLD', reason='Q3 input delivery and check: '+str(error)[-1500:])
    return dict(result, input_transfer=dict(timing, delivery_check_seconds=time.monotonic()-started))


def copy_git_locators(source, destination, locators):
    """Place the exact commit, trees and blobs needed to read fixed locators."""
    from .rpe_preparation_artifacts import artifact_path

    env = dict(os.environ, GIT_NO_LAZY_FETCH='1')
    targets = {}
    for commit, name in locators:
        path = artifact_path(name)
        if not re.fullmatch(r'[0-9a-f]{40}', commit):
            raise ValueError('Git locator must use a fixed commit')
        targets[commit+':'+path.as_posix()] = (commit, path)
    # Most locators already resolve from the destination or its shared
    # alternates. Inspect them in one Git process before packing a delta.
    batch = sorted(name for name in targets if '\n' not in name and '\r' not in name)
    present = set()
    checked = False
    if batch:
        result = subprocess.run(['git', 'cat-file', '--batch-check=%(objectname)'], cwd=destination,
            env=env, input=os.fsencode('\n'.join(batch)+'\n'), capture_output=True)
        rows = result.stdout.splitlines()
        checked = result.returncode == 0 and len(rows) == len(batch)
        if checked:
            present.update(name for name, row in zip(batch, rows) if re.fullmatch(rb'[0-9a-f]{40}', row))
    expressions = set()
    for named, (commit, path) in targets.items():
        if named in present:
            continue
        if (not checked or '\n' in named or '\r' in named) and subprocess.run(
                ['git', 'cat-file', '-e', named], cwd=destination, env=env,
                capture_output=True).returncode == 0:
            continue
        expressions.update({commit, commit+'^{tree}'})
        expressions.update(commit+':'+part.as_posix() for part in (*path.parents, path)
                           if part != PurePosixPath('.'))
    if not expressions:
        return
    objects = subprocess.check_output(['git', 'rev-parse', *sorted(expressions)], cwd=source,
                                      env=env, stderr=subprocess.PIPE)
    packed = subprocess.check_output(['git', 'pack-objects', '--stdout', '--window=0', '--no-reuse-delta'],
                                     cwd=source, env=env, input=objects, stderr=subprocess.PIPE)
    subprocess.run(['git', 'index-pack', '--stdin', '--keep=Fixed preparation input locators'],
                   cwd=destination, env=env, input=packed, check=True, capture_output=True)


def controller_input_hashes(executor, request):
    """Place newer provider receipts in the fixed controller-side Q3 object store."""
    target=executor.computation_root
    try:
        return Q.input_hashes(target,request,executor.input_hash_cache)
    except (subprocess.CalledProcessError, getattr(Q, 'FixedGitBlobMissing', subprocess.CalledProcessError)):
        if target==executor.root:
            raise
    expected=Q.input_hashes(executor.root,request)
    before=subprocess.check_output(['git', 'rev-parse', 'HEAD'],cwd=target)
    copy_git_locators(executor.root, target, {(row['commit'], row['path']) for row in expected})
    observed=Q.input_hashes(target,request)
    if observed!=expected or subprocess.check_output(['git','rev-parse','HEAD'],cwd=target)!=before:
        raise ValueError('Controller Q3 input placement changed fixed SOURCE or input bytes')
    executor.input_hash_cache.update({(row['commit'],row['path']):row for row in observed})
    return observed


def q3_input_dependencies(executor, request):
    """Resolve provider/source and packet dependencies before any worker dry-check."""
    route = request['route']
    locators = list(route.get('fixed_input_dependencies', ()))
    if route.get('max_width_source'):
        # The fixed mapper calls B's helpers by Git locator, not by ordinary
        # Python import. Read the provider's own dependency declaration.
        import ast
        source = route['max_width_source']
        provider = 'src/trottertracks/pr_df_max_width.py'
        key = ('q3_provider_deps', source, provider)
        cache = executor.input_hash_cache
        if key not in cache:
            raw = subprocess.check_output(['git','show',source+':'+provider],cwd=executor.root)
            tree = ast.parse(raw)
            [ref] = [ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
                     and any(isinstance(t,ast.Name) and t.id=='B_SOURCE' for t in n.targets)]
            paths = sorted({ast.literal_eval(n.args[1]) for n in ast.walk(tree)
                            if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
                            and n.func.id=='_load' and len(n.args)>1 and isinstance(n.args[1],ast.Constant)})
            if not paths:raise ValueError('Fixed mapper dependency declaration absent')
            cache[key] = [dict(commit=ref,path=path) for path in paths]
        locators.extend(cache[key])
    if route['kind'] in ('prdf_d2_split', 'prdf_d2_common_entry'):
        binding = route.get('configurations', {}).get(request.get('configuration_id'), route)
        locator = binding.get('signal_packet')
        if locator:
            key = ('prdf_signal_inputs', Q.digest(locator))
            cache = executor.input_hash_cache
            if key not in cache:
                packet = json.loads(subprocess.check_output(
                    ['git','show',locator['commit']+':'+locator['path']],cwd=executor.computation_root))
                for selector in locator.get('selector', ()):packet=packet[selector]
                cache[key]=[row['source'] for row in packet.get('means', ())]
            locators.extend(cache[key])
    return controller_input_hashes(executor, dict(route=dict(kind=route['kind'], sources=locators))) if locators else []


_SCOPE_CHECK = """
import json
from pathlib import Path
import runpy
import sys

payload = json.load(sys.stdin)
adapter = runpy.run_path(payload['entry'])
request, views = payload['request'], payload['views']
route = request['route']
select = adapter.get('select_evaluator')
policy = (request.get('execution_profile') or {}).get('q3_evaluation_policy')
if policy and not select:
    # An older local adapter cannot decide the scope of a capable remote host.
    print('null')
    raise SystemExit(0)
view = Path(views[route['view_commit']])
horizon = adapter['horizon_of'](request)
supported_horizon = adapter.get('horizon_supported')
if not (supported_horizon(request, horizon) if supported_horizon else horizon is None or horizon <= 12):
    print(json.dumps(dict(reason='OUTSIDE_VALIDATED_R3_SCALAR_EQUIVALENCE_DOMAIN', M=horizon)))
else:
    case, inputs = adapter['scoped_case'](view, request)
    options = (dict(adaptive_evaluation=True, max_width_source=route.get('max_width_source'),
                    extended_horizon=horizon == 13 and route['kind'] in ('prdf_d2_split','prdf_d2_common_entry'))
               if select and policy else {})
    implementation = adapter['route'](view, route['kind'], views, **options)
    bounds = implementation.bounds(case['allocation']['shots'])
    supported = adapter.get('finite_support_requested')
    if select is None:
        count_ok = adapter['in_scope'](bounds, inputs['options'])
        finite_ok = not count_ok and bool(supported and supported(request, case))
    else:
        count_ok, finite_ok = select(request, case, inputs, bounds)
    if not (count_ok or finite_ok):
        print(json.dumps(dict(reason='COUNT_ONLY_SCOPE_EXCEEDED', bounds=bounds,
                              limits={key: inputs['options'][key] for key in
                                      ('maximum_round_outcomes', 'maximum_verification_pairs')},
                              transition_limit=inputs['options']['total_state_refinement']['maximum_transition_pairs'])))
    else:
        print('null')
"""


def controller_scope_hold(request, profile):
    """Use the fixed route's own count guard without evaluating the case."""
    if not profile or request['route']['kind'] in ('artificial', 'hchain_scoped_q3'):
        return None
    from .rpe_host_profiles import select_host_profile, validate_adapter_profile

    try:
        profile = select_host_profile(profile, {'request': request})
        adapter = validate_adapter_profile(profile)
        if adapter is None:
            return None
        views = profile['route_views']
        risk = request['route'].get('horizon_risk_source')
        if risk is not None and risk['commit'] not in views:
            return None  # A legacy local profile cannot disqualify a remote extension.
        commit = request['route']['view_commit']
        view = Path(views[commit])
        if subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=view, text=True).strip() != commit:
            return None
        if subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', 'scripts', 'src'], cwd=view).returncode:
            return None
        entry = 'scripts/run_rpe_optimizer_q3_job.py'
        result = json.loads(subprocess.check_output(
            [profile['interpreter'], '-B', '-c', _SCOPE_CHECK],
            input=json.dumps(dict(entry=str(Path(adapter['root']) / entry), request=request, views=views)),
            cwd=adapter['root'], text=True, stderr=subprocess.PIPE, timeout=20))
        if result is not None:
            return dict(result, adapter_commit=adapter['commit'], adapter_sha256=adapter['files'][entry],
                        route_commit=commit, scientific_evaluation_calls=0)
    except (OSError, KeyError, ValueError, subprocess.SubprocessError):
        # An unavailable controller view does not establish a route-wide hold.
        return None
    return None


def accepts_probe(executor, host, policy, error):
    admission = executor._host_admission(host, policy, error)
    if not admission['accepting'] or admission.get('max_slots') == 0:
        return False
    manager = getattr(executor, 'pbs_manager', None)
    if manager is not None and host in manager.configured and not any(
            row['host_id'] == host and row['status'] == 'R' for row in manager.allocations):
        # A drained PBS session's last negative offer cannot prevent the
        # request check needed to attach its successor to the reservation.
        return True
    observed = executor.hosts.get(host, {})
    return (observed.get('accepting_new_jobs', True)
            and ((observed.get('resource_report') or {}).get('storage') or {}).get('accepting_new_jobs', True))


def readiness_records(executor):
    """The executor's receipt layout (shared by its method views)."""
    from .rpe_readiness_records import ReadinessRecords

    records = getattr(executor, 'readiness_records', None)
    if not isinstance(records, ReadinessRecords):  # an executor assembled without __init__
        records = executor.readiness_records = ReadinessRecords(
            executor.run_dir, store=(getattr(executor, 'distributed', None) or {}).get('readiness_record_store') is True)
    return records


def probe(executor, request, job_id, decision, *, publish=None, dispatch=None, targets=None):
    """Obtain real-input dry checks for new jobs before reserving a slot."""
    def check_open():
        if executor.state.closed:
            raise InterruptedError('Q3 readiness probe stopped with its controller')

    check_open()
    assignment = dict(job_id=job_id, method=request['method'], request=request,
                      request_sha256=Q.digest(request), source_manifest=executor.source_manifest)
    if executor.distributed.get('required_release'):
        assignment['required_release'] = executor.distributed['required_release']
    local = executor.distributed.get('local_worker') or {}
    policy, error = executor._host_admission_policy()
    hold = controller_scope_hold(request, local)
    horizon_can_differ = (hold and hold['reason']=='OUTSIDE_VALIDATED_R3_SCALAR_EQUIVALENCE_DOMAIN'
                          and request['route'].get('horizon_risk_source'))
    if hold is not None and not horizon_can_differ:
        decision.update(reasons=[hold['reason']], execution_profiles={}, host_decisions={}, controller_scope=hold)
        records = readiness_records(executor)
        record = records.path(job_id)
        # Keep host observations already saved by an earlier controller version.
        with _RECEIPT_LOCKS[hash(record) % len(_RECEIPT_LOCKS)]:
            if not executor.state.closed:
                records.write(job_id, dict(assignment=assignment, scope=hold), 'CONTROLLER_SCOPE.json')
        return dict(decision, decision_sha256=Q.digest(decision))
    assignment['input_hashes'] = controller_input_hashes(executor, request)
    check_open()
    existing = {(row['commit'], row['path']) for row in assignment['input_hashes']}
    dependencies = [row for row in q3_input_dependencies(executor, request)
                    if (row['commit'], row['path']) not in existing]
    check_open()
    configured = []
    # The manager selects the current operational transport separately from
    # the run's immutable PBS contract. Probe the same profile and Git view
    # that a newly attached worker will actually use.
    manager=getattr(executor,'pbs_manager',None)
    pbs = getattr(manager,'settings',None) or executor.distributed.get('pbs') or {}
    def accepting(host):
        return accepts_probe(executor, host, policy, error)

    pbs_workers = {worker['host_id']: worker for worker in pbs.get('workers', []) if pbs.get('walltime_policy')}
    if local:
        configured.append((local['host_id'], None))
    configured.extend((host, None) for host in pbs_workers)
    relay = executor.run_dir/'distributed'/'relay'/'CONFIG.json'
    bridge = None
    connections = getattr(executor, 'readiness_connections', None)
    if relay.is_file():
        bridge = relay_type(executor.distributed.get('relay_script'))(relay)
        bridge.readiness_connections = connections
        bridge.config['request_timeout_seconds'] = 120
        configured.extend((worker['host_id'], worker) for worker in bridge.config.get('workers', [])
                          if worker.get('enabled', True))
    execution_hosts = executor.distributed.get('execution_hosts')
    configured = [(host, worker) for host, worker in configured if (targets is None or host in targets)
                  and (execution_hosts is None or host in execution_hosts)]
    participants = [(host, worker) for host, worker in configured if accepting(host)
                    and (worker is None or not executor._host_admission(host, policy, error)['optional']
                         or executor.hosts.get(host, {}).get('accepting_new_jobs') is True)]

    def check_host(item):
        host, worker = item
        try:
            check_open()
            anchors = [executor.computation_source, (request.get('route') or {}).get('view_commit')]
            provider = executor.distributed.get('live_q3_input_base')
            if provider:
                anchors.append(provider)
            payload = dict(assignment=assignment, input_anchors=[value for value in anchors if value])
            if dependencies:
                payload['input_dependencies'] = dependencies
            if host in pbs_workers:
                if not (task_estimate(request, pbs, host) or 0) > 0:
                    return host, dict(status='HOLD', reason='PBS_WALLTIME_ESTIMATE_UNAVAILABLE')
                # The gateway and compute nodes share the deployed fixed views.
                # The worker repeats the normal fingerprint on the allocated node.
                declared=pbs_workers[host]
                payload.update(profile=declared['profile'], worker_root=pbs['transport_root'],
                    deployment=dict(deployment=declared.get('deployment') or pbs.get('deployment'),
                                    task_deployments=declared.get('task_deployments',{})))
                reuse = connections.options(['ssh'], pbs['ssh_alias']) if connections else []
                command = ['ssh', *reuse, '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
                           pbs['ssh_alias'], shlex.join([pbs['gateway_python'], '-B', '-c', _HOST_PROBE])]
                def invoke(data):
                    checked = subprocess.run(command, input=json.dumps(data), text=True,
                                             capture_output=True, check=True, timeout=120)
                    return json.loads(checked.stdout)
            elif worker is None:
                root = executor.worker_script.parent.parent
                local_profile = dict(local)
                if request['route'].get('input_storage') == 'HCHAIN_Q3_CAS_V1':
                    local_profile['central_artifact_cache_directory'] = str(executor.artifact_cache.root)
                    local_profile.setdefault('work_dir',str(executor.run_dir/'distributed'/'server2-worker'))
                payload.update(profile=local_profile, worker_root=str(root))
                metadata = getattr(executor,'readiness_metadata_cache',None)
                # The common checker accepts the cache flag; an older native
                # overlay remains on its original no-cache validation path.
                helper = Path(__file__).with_name('rpe_readiness_io.py')
                if metadata is not None and not (root/'NATIVE_WORKER_OVERLAY.json').is_file() and (root/'src/trottertracks/rpe_readiness_io.py').is_file():
                    payload.update(metadata_cache=metadata.name,metadata_cache_helper=str(helper))
                if (root/'NATIVE_WORKER_OVERLAY.json').is_file():
                    payload['native_worker_script'] = str(executor.worker_script)
                distributed=executor.distributed
                if distributed.get('local_deployment_layout') and distributed.get('release_manifest'):
                    payload['deployment']=dict(deployment=dict(manifest=distributed['release_manifest'],
                                                              layout=distributed['local_deployment_layout']))
                def invoke(data):
                    if getattr(executor,'local_pbs_horizon',None) and os.name=='posix':
                        data=dict(data,local_probe_group=True)
                    options = {'stopped': lambda: executor.state.closed} if data.get('local_probe_group') else {}
                    checked = run_local_readiness_probe([sys.executable, '-B', '-c', _HOST_PROBE],data,**options)
                    if checked.returncode:
                        if data.get('local_probe_group'):
                            try:
                                hold=json.loads(checked.stdout)
                                if hold.get('status')=='HOLD':return hold
                            except (ValueError,AttributeError):pass
                        return dict(status='HOLD', reason='LOCAL_Q3_PROBE_FAILED: '+checked.stderr.strip()[-1200:])
                    return json.loads(checked.stdout)
            else:
                # Keep Windows argv short even as the metadata checker grows.
                payload.update(worker_root=worker['root'], profile_path=worker['profile'],
                               probe_code=base64.b64encode(zlib.compress(_HOST_PROBE.encode())).decode())
                payload['deployment']={key:worker[key] for key in ('deployment','task_deployments') if key in worker}
                def invoke(data):
                    return bridge.remote_command(worker, [worker.get('python', 'python3'), '-B', '-c', _REMOTE_PROBE],
                                                 'q3-readiness', data)[0]
            result = invoke(payload)
            if result['status'] == 'NEEDS_Q3_CAS_INPUTS':
                from .rpe_preparation_artifacts import hchain_q3_hashes
                hashes = result['hashes']
                if not hashes or not set(hashes) <= set(hchain_q3_hashes(request).values()):
                    raise ValueError('Host requested CAS input outside the assignment')
                result = invoke(dict(payload,input_artifact_blobs=executor.artifact_cache.get(hashes)))
            if result['status'] == 'NEEDS_Q3_INPUT_OBJECTS':
                result = _supply_inputs(executor, payload, invoke, result)
            return host, result
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            return host, dict(status='HOLD', reason=str(exc)[-2000:])

    def check(item):
        started = time.monotonic()
        host, result = check_host(item)
        return host, dict(result, readiness_seconds=time.monotonic() - started)

    def snapshot(deferred=()):
        value = deepcopy(decision)
        value['eligible_host_ids'].sort()
        if deferred:
            value['deferred_hosts'] = sorted(deferred)
        if value['eligible_host_ids']:
            value['reasons'] = []
        elif deferred and not value['host_decisions']:
            value['reasons'] = ['LIVE_DRY_CHECK_DEFERRED']
        elif configured and not participants:
            value['reasons'] = ['Q3_NO_ACCEPTING_PROBE_HOST']
        else:
            value['reasons'] = ['ALL_LIVE_DRY_CHECKS_HELD']
        return dict(value, decision_sha256=Q.digest(value))

    observations = {}
    records = readiness_records(executor)
    record = records.path(job_id)
    previous = {}
    saved = records.read(job_id) if targets is not None else None
    if saved is not None:
        if (saved.get('assignment') == assignment or saved.get('assignment_sha256')==Q.digest(assignment)):
            previous = saved.get('observations', {})

    def save(complete):
        # Concurrent checks for different requests can publish independently.
        # Serialize replacements of the same receipt without the queue lock.
        with _RECEIPT_LOCKS[hash(record) % len(_RECEIPT_LOCKS)]:
            if not executor.state.closed:
                snapshot=dict(assignment=assignment,observations={**previous,**observations},complete=complete)
                # A preclaim readiness receipt retains the complete request.
                # Once the durable queue owns exactly those bytes, a repeated
                # observation can refer to that immutable owner instead.
                store=getattr(executor,'store',None)
                row=store.row(job_id) if store is not None else None
                if row is not None and row.get('request_sha256')==assignment['request_sha256'] and row.get('request')==assignment['request']:
                    snapshot['assignment']={k:v for k,v in assignment.items() if k!='request'}
                    snapshot['assignment_sha256']=Q.digest(assignment)
                    snapshot['request_ref']={'job_id':job_id,'sha256':assignment['request_sha256'],'source':'QUEUE.sqlite3'}
                records.write(job_id, snapshot)

    decision.update(input_hashes=assignment['input_hashes'], execution_profiles={}, host_decisions={})

    def receive(host, result):
        observations[host] = result
        fingerprint = result.get('fingerprint') or {}
        current = result.get('status') == 'PASS' and result.get('request_sha256') == assignment['request_sha256']
        if current and fingerprint.get('source_manifest') == executor.source_manifest:
            decision['eligible_host_ids'].append(host)
            decision['host_fingerprints'][host] = Q.digest(fingerprint)
            decision['execution_profiles'][host] = result['profile']
            decision['host_decisions'][host] = dict(status='PASS', reasons=[])
            if result.get('evaluator'):
                decision['host_decisions'][host]['evaluator'] = result['evaluator']
            if remember := getattr(executor, '_remember_local_q3_check', None):
                remember(host, job_id, fingerprint)
            if publish is not None and (dispatch is None or len(participants) > 1):
                save(complete=False)
                publish(snapshot())
        else:
            decision['host_decisions'][host] = dict(status='HOLD', reasons=[result.get('reason', 'Fingerprint differs')])

    def finish(deferred=()):
        if observations or not deferred:
            save(complete=not deferred)
        return snapshot(deferred)

    if dispatch is not None:
        dispatch(participants, check, receive, finish)
        return None
    with ThreadPoolExecutor(max_workers=max(1, len(participants))) as pool:
        for future in as_completed(pool.submit(check, item) for item in participants):
            receive(*future.result())
    return finish()
