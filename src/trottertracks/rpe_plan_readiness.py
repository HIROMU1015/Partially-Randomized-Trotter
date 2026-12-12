"""Prepare plan-only Q3 requests and run or reuse explicit host dry checks.

No worker, controller, queue, execute or collect API is used here. The fixed
33928bf delivery is read through Git and is never changed or republished.
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import threading

from .rpe_pbs_ledger import ledger_path

from . import rpe_method_optimizer as O
from . import rpe_q3_coordinator as Q

SOURCE = '28d976b99cdf8329adcc1b79327e329e947ef774'
BASELINE = '33928bf80cca18ce3f1fa3ddde88d27d7e2b7e5b'
BASE = 'docs/research/rpe_distributed_h4_plan_20261117'
METHODS = ('FULL_PF', 'TRUNCATED_PF', 'PR_PAULI', 'PR_DF')


def _git(root, *args):
    return subprocess.check_output(['git', *args], cwd=root)


def _blob(root, commit, name):
    return _git(root, 'show', commit + ':' + name)


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + '\n')


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def baseline_delivery(root, commit=BASELINE, prefix=BASE):
    """Return immutable blob identities without opening old output directories."""
    raw = _git(root, 'ls-tree', '-r', '-z', commit, '--', prefix)
    files = []
    for line in raw.split(b'\0'):
        if not line:
            continue
        meta, name = line.split(b'\t', 1)
        mode, kind, oid = meta.decode().split()
        name = name.decode()
        if (name.startswith(prefix + '/inputs/') or name.startswith(prefix + '/requests/')
                or name.startswith(prefix + '/assignments/') or name.startswith(prefix + '/profiles/')
                or name.startswith(prefix + '/dry-check/') or name.rsplit('/', 1)[-1] in
                ('LOCAL0_DRY_CHECK.md', 'LOCAL0_DRY_CHECK.zip')):
            files.append(dict(commit=commit, path=name, git_blob=oid))
    return dict(commit=commit, files=files, access='READ_ONLY_GIT_BLOBS_NO_OLD_PATH_WRITES')


def build_readiness(root, context, problem, round_, result, output, *,
                    baseline_commit=BASELINE, baseline_prefix=BASE, execution_route_updates=()):
    """Build requests from a normal entry result, then write early READY.json.

    ``context['routes']`` may contain the already prepared effective routes;
    otherwise problem routes plus round routes_override are used. Exact baseline
    matches retain the original REQUEST/assignment bytes and remote ZIP bytes.
    New candidates get a separate versioned delivery, never the old delivery.
    """
    root, output = Path(root).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    if _git(root, 'rev-parse', 'HEAD').decode().strip() != SOURCE:
        raise ValueError('Readiness requests require the fixed computation SOURCE28d')
    routes = deepcopy(context.get('routes') or problem['execution_routes'])
    if 'routes' not in context:
        routes.update(deepcopy(round_.get('routes_override', {})))
    changed_routes = {}
    for update in execution_route_updates:
        method, cid = update['method'], update['configuration_id']
        replacement = deepcopy(update['route'])
        if replacement.get('configuration_ids') != [cid]:
            raise ValueError('Execution route update must be limited to its declared configuration')
        rules = routes.get(method, [])
        current = next((rule for rule in rules if rule.get('configuration_ids') in (None, '*')
                        or cid in rule['configuration_ids']), None)
        if current is None:
            continue
        if current == replacement:
            changed_routes[method] = rules
            continue
        if (current.get('view_commit') != update['from_view_commit']
                or current.get('kind') != replacement.get('kind')):
            raise ValueError('Execution route upgrade does not match the existing route')
        routes[method] = [replacement] + rules
        changed_routes[method] = routes[method]
    executor = O.Executor(root, output / 'unsubmitted', routes, context['expected'], problem,
                          optimizer_source=SOURCE, launch_disabled=True)
    manifest = Q.source_manifest(root, SOURCE)
    input_cache, assignments, rows, unchanged = {}, {}, [], True
    for method, summary in result['methods'].items():
        pending = summary.get('pending_request')
        if pending is None:
            rows.append(dict(method=method, status='NO_PENDING_REQUEST'))
            continue
        proposal = deepcopy(pending)
        if proposal['cost'] is not None:
            proposal['cost'] = O.frac(proposal['cost'])
        method_executor = executor.for_method(method)
        rule = method_executor.route(proposal['configuration_id'])
        if rule is None:
            unchanged = False
            rows.append(dict(method=method, status='NO_ROUTE_ADAPTER', proposal=pending))
            continue
        job = method_executor.job_dir(proposal)
        request = method_executor.request(proposal, job, rule)
        request['execution_profile'] = dict(dp_workers=3, prefix_checkpoint_rounds=[5, 11])
        assignment = dict(job_id=job.name, attempt_id='READINESS_ONLY_NO_EXECUTION_' + job.name,
                          method=method, request=request, request_sha256=Q.digest(request),
                          source_manifest=manifest, input_hashes=Q.input_hashes(root, request, input_cache),
                          prefix_key=Q.prefix_key(request), scope='READINESS_ONLY_NEVER_SUBMIT')
        old_request_bytes = _blob(root, baseline_commit, baseline_prefix + '/requests/' + method + '.json')
        old_assignment_bytes = _blob(root, baseline_commit, baseline_prefix + '/assignments/' + method + '.json')
        same = request == json.loads(old_request_bytes) and assignment == json.loads(old_assignment_bytes)
        unchanged = unchanged and same
        request_path = output / 'requests' / (method + '.json')
        assignment_path = output / 'assignments' / (method + '.json')
        if same:
            request_path.parent.mkdir(parents=True, exist_ok=True)
            assignment_path.parent.mkdir(parents=True, exist_ok=True)
            request_path.write_bytes(old_request_bytes)
            assignment_path.write_bytes(old_assignment_bytes)
        else:
            _write(request_path, request)
            _write(assignment_path, assignment)
        assignments[method] = str(assignment_path)
        rows.append(dict(method=method, status='UNEVALUATED', job_id=job.name,
                         configuration_id=request['configuration_id'], N_X=request['N_X'], N_Y=request['N_Y'],
                         cost=request['cost'], origin=request['origin'], classification=pending.get('cls'),
                         request=str(request_path), assignment=str(assignment_path),
                         request_sha256=assignment['request_sha256'], baseline_byte_identical=same,
                         dimensions_before=dict(source='FIXED28D_CHECKED', input='CHECKED',
                                                route='NOT_DRY_CHECKED', runtime='NOT_DRY_CHECKED'),
                         dimensions_after=dict(source='FIXED28D_CHECKED', input='CHECKED',
                                               route='NOT_DRY_CHECKED', runtime='NOT_DRY_CHECKED')))
    unchanged = unchanged and set(assignments) == set(METHODS)
    delivery = baseline_delivery(root, baseline_commit, baseline_prefix)
    for name in ('server2.json', 'server1.json', 'local.json'):
        path = output / 'profiles' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_blob(root, baseline_commit, baseline_prefix + '/profiles/' + name))
    # Fixed remote commands, deployment paths and ZIP are preserved byte for byte.
    for name in ('LOCAL0_DRY_CHECK.md', 'LOCAL0_DRY_CHECK.zip'):
        (output / name).write_bytes(_blob(root, baseline_commit, baseline_prefix + '/' + name))
    delivery['remote_bundle_status'] = 'EXACT_BASELINE_COPY' if unchanged else 'BASELINE_COPY_NEW_CANDIDATES_REQUIRE_VERSIONED_BUNDLE'
    if not unchanged:
        import zipfile
        bundle = output / 'LOCAL0_DRY_CHECK_NEW_CANDIDATES.zip'
        with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED) as archive:
            for name in ('server1.json', 'local.json'):
                archive.write(output / 'profiles' / name, 'profiles/' + name)
            for method, path in assignments.items():
                archive.write(path, 'assignments/' + method + '.json')
            archive.writestr('scripts/check_rpe_q3_host_readiness.py',
                             _blob(root, baseline_commit, 'scripts/check_rpe_q3_host_readiness.py'))
        delivery['new_bundle'] = str(bundle)
        delivery['new_bundle_notice'] = 'NEW CANDIDATES: use a new owned remote directory; baseline commands and paths are historical and unchanged'
    _write(output / 'BASELINE_DELIVERY.json', delivery)
    queue_states = current_queue_states(round_.get('executor', {}).get('prior_run_dirs', ()))
    queue_unconfirmed = any(s['status'] != 'READ_ONLY_QUEUE_STATE' for s in queue_states)
    for row in rows:
        owners = [s for s in queue_states if s.get('job_id') == row.get('job_id') and s.get('state') != 'CANCELLED']
        row.update(existing_queue_owners=owners,
                   queue_dispatchable=not queue_unconfirmed and not owners,
                   dispatchable=False,
                   dispatchability=('HELD_QUEUE_STATE_UNCONFIRMED' if queue_unconfirmed else
                                    'HELD_EXISTING_OWNER' if owners else 'DRY_CHECK_PENDING'))
    ready = dict(schema='RPE_PLAN_READINESS_V1', status='PREPARED_NOT_DRY_CHECKED',
                 routes_override=changed_routes,
                 computation_source=SOURCE, candidates=rows, assignments=assignments,
                 server2_profile=str(output / 'profiles/server2.json'),
                 old_remote_delivery_unchanged=unchanged, baseline=str(output / 'BASELINE_DELIVERY.json'),
                 current_operational_queue_states=queue_states,
                 queue_state_confirmed=not queue_unconfirmed,
                 remote_dispatchability=('BLOCKED_QUEUE_STATE_UNCONFIRMED' if queue_unconfirmed else
                                         'AWAITING_REMOTE_HOST_DRY_CHECK'),
                 wall_seconds=time.monotonic() - started, scientific_calls=0, queue_operations=0,
                 output=str(output))
    _write(output / 'CANDIDATES.json', rows)
    _write(output / 'READY.json', ready)
    return ready


def _view_fingerprint(path):
    path = Path(path).resolve()
    head = _git(path, 'rev-parse', 'HEAD').decode().strip()
    dirty = _git(path, 'diff', 'HEAD', '--name-only').decode().splitlines()
    from .rpe_preparation_worker import fixed_file_sha
    changed = {name: fixed_file_sha(path / name) if (path / name).is_file() else 'MISSING'
               for name in dirty}
    return dict(path=str(path), head=head, tracked_changes=changed)


class RuntimeProbeBatch:
    """Reuse metadata probes within one readiness batch, never across polls."""
    def __init__(self, *, shared_view=None, view_ttl=None):
        self.values={}
        self.locks={}
        self.view_values={}
        self.view_epochs={}
        self.shared_view=shared_view
        self.view_ttl=view_ttl
        self.lock=threading.Lock()

    @staticmethod
    def identity(interpreter, compact):
        path=Path(interpreter)
        def stat_key(stat):
            return stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns
        return (str(path),stat_key(path.lstat()),str(path.resolve()),stat_key(path.stat()),compact)

    def get(self, interpreter, compact, probe):
        key=self.identity(interpreter,compact)
        with self.lock:
            lock=self.locks.setdefault(key,threading.Lock())
        with lock:
            if key not in self.values:
                value=probe()
                if self.identity(interpreter,compact)!=key:
                    raise ValueError('Interpreter changed during readiness metadata probe')
                self.values[key]=value
            return deepcopy(self.values[key])

    @staticmethod
    def _stat_key(path):
        try:
            info=path.lstat()
        except FileNotFoundError:
            return None
        return (info.st_dev,info.st_ino,info.st_mode,info.st_size,info.st_mtime_ns,info.st_ctime_ns)

    def view(self, path):
        """Cache Git's exact view result only while its tracked stat inventory agrees.

        This cache belongs to a single metadata batch. Every worker execution
        still performs the ordinary unshared SOURCE/dry-check guards. Gitlinks,
        sparse/unmerged indices and unstable inventories use the original path.
        """
        if self.shared_view is not None:return self.shared_view.view(path)
        root=Path(path).resolve()
        with self.lock:
            lock=self.locks.setdefault(('view',str(root)),threading.Lock())
        with lock:
            head=_git(root,'rev-parse','HEAD').decode().strip()
            entry=self.view_values.get(root)
            if entry is not None and (self.view_ttl is None or time.monotonic()-self.view_epochs.get(root,float('-inf'))<self.view_ttl):
                old_head,meta,files,before,value=entry
                if (head==old_head and tuple(self._stat_key(p) for p in meta+files)==before):
                    return deepcopy(value)
            # A sparse or unmerged index, or a submodule, cannot be described
            # by ordinary tracked file stat signatures alone.
            meta=tuple(root/Path(os.fsdecode(_git(root,'rev-parse','--git-path',name).strip()))
                       for name in ('index','config','config.worktree','HEAD','info/exclude','info/attributes'))
            if any(p.is_symlink() for p in meta):
                self.view_values.pop(root,None)
                return _view_fingerprint(root)
            meta_initial=tuple(self._stat_key(p) for p in meta)
            rows=_git(root,'ls-files','--stage','-z').split(b'\0')
            files=[]
            for row in rows:
                if not row:continue
                info,name=row.split(b'\t',1)
                mode,_,stage=info.split()
                if stage!=b'0' or mode not in (b'100644',b'100755',b'120000'):
                    self.view_values.pop(root,None)
                    return _view_fingerprint(root)
                files.append(root/os.fsdecode(name))
            files=tuple(files)
            before=tuple(self._stat_key(p) for p in meta+files)
            value=_view_fingerprint(root)
            after=tuple(self._stat_key(p) for p in meta+files)
            if before==after and before[:len(meta)]==meta_initial and value['head']==head:
                self.view_values[root]=(head,meta,files,after,deepcopy(value))
                self.view_epochs[root]=time.monotonic()
            else:
                self.view_values.pop(root,None)
            return value


def dry_check_fingerprint(root, assignment, profile, *, verified_assignment=False, runtime=None, runtime_cache=None):
    """Refresh source/input/route/runtime evidence before considering a cache."""
    from .rpe_host_profiles import (COMPACT_Q3_RUNTIME_PROBE, check_compact_q3_runtime,
                                    needs_compact_q3_runtime, select_host_profile, profile_core,
                                    scoped_horizon_view)
    profile = select_host_profile(profile, assignment)
    root = Path(profile['root'])
    route = assignment['request']['route']
    view = profile['route_views'].get(route['view_commit'], '')
    runtime_code = ('import sys,json,platform,importlib.metadata as m; '
                    'd={}; '
                    '\nfor n in ("numpy","scipy","numba","python-flint"):'
                    '\n try: d[n]=m.version(n)'
                    '\n except m.PackageNotFoundError: d[n]=None'
                    '\nprint(json.dumps(dict(executable=sys.executable,version=sys.version,platform=platform.platform(),packages=d),sort_keys=True))')
    if runtime is None:
        compact=needs_compact_q3_runtime(assignment['request'])
        def probe():
            if compact:
                observed=json.loads(check_compact_q3_runtime(profile['interpreter'], COMPACT_Q3_RUNTIME_PROBE + runtime_code))
                observed['compact_q3_sqlite']='PASS'
                return observed
            return json.loads(subprocess.check_output([profile['interpreter'], '-B', '-c', runtime_code]))
        # Actual runtime AST guards are deliberately not shared.
        runtime=(runtime_cache.get(profile['interpreter'],compact,probe)
                 if runtime_cache is not None and not profile.get('runtime_checks') else probe())
    executable = Path(profile['interpreter']).resolve()
    stat = executable.stat()
    fingerprint_view = runtime_cache.view if runtime_cache is not None else _view_fingerprint
    views = [fingerprint_view(view)]
    if horizon := scoped_horizon_view(route, profile):
        from .rpe_preparation_worker import fixed_file_sha
        from .rpe_q3_evaluation import M13_RISK

        commit, risk_view = horizon
        observed = fingerprint_view(risk_view)
        if (route['horizon_risk_source'] != M13_RISK or observed['head'] != commit
                or fixed_file_sha(Path(observed['path']) / M13_RISK['path']) != M13_RISK['sha256']):
            raise ValueError('Scoped horizon view differs from the fixed risk SOURCE')
        views.append(observed)
    # The pinned PR-DF caller loads this nested absolute view before runtime_check.
    if route['kind'].startswith('prdf_d2'):
        if profile.get('adapter_root'):
            import ast
            def constant(source, name):
                for node in ast.parse(source).body:
                    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
                        return ast.literal_eval(node.value)
                raise ValueError('Missing fixed PR-DF dependency declaration: ' + name)
            old = constant((Path(view) / 'scripts/run_pr_df_ld_split_q3_resume.py').read_text(), 'OLD')
            caller = _git(view, 'show', old + ':scripts/run_pr_df_ld_split_q3.py').decode()
            inner_commit = constant(caller, 'Q3_SOURCE')
            nested = Path(profile['route_views'][inner_commit])
        else:
            nested = Path('/home/AbeHiromu/projects/partially-randomized-trotter-worktrees/d2-pr-df-ld-split-q3-source-20261115')
        views.append(fingerprint_view(nested))
    if verified_assignment:
        source = assignment['source_manifest']
        source_head = source['commit']
        input_hashes = assignment.get('input_hashes', [])
    else:
        source = Q.source_manifest(root, SOURCE)
        source_head = _git(root, 'rev-parse', 'HEAD').decode().strip()
        input_hashes = Q.input_hashes(root, assignment['request'])
    return dict(source=source, source_head=source_head, input_hashes=input_hashes,
                request_sha256=Q.digest(assignment['request']), profile=profile_core(profile), views=views,
                runtime=runtime, interpreter_stat=dict(path=str(executable), size=stat.st_size,
                mtime_ns=stat.st_mtime_ns, inode=stat.st_ino))


def run_server2_dry_checks(root, assignments, profile, output, *, cache=None, checker=None):
    """Run all independent adapter dry checks concurrently, or reuse fresh cache.

    Cached failures remain failures. A cached result is labelled CACHED_RESULT_REUSED
    and keeps the original result locator/status; it is never called a fresh PASS.
    """
    root, output = Path(root).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    profile_path = Path(profile).resolve()
    profile_data = _read(profile_path)
    checker = Path(checker or Path(__file__).resolve().parents[2] / 'scripts/check_rpe_q3_host_readiness.py')
    if isinstance(assignments, dict) and 'assignments' in assignments:
        assignments = assignments['assignments']
    old = {}
    if cache:
        cache_path = Path(cache)
        if cache_path.is_dir():
            cache_path /= 'DRY_CACHE.json'
        if cache_path.is_file():
            old = _read(cache_path).get('methods', {})
    started = time.monotonic()
    runtime_cache=RuntimeProbeBatch()

    def check(item):
        method, assignment_path = item
        assignment = _read(assignment_path)
        target = output / method
        error = None
        try:
            fingerprint = dry_check_fingerprint(root, assignment, profile_data,runtime_cache=runtime_cache)
        except Exception as exc:
            # Incomplete evidence disables cache, then real dry-check records the error.
            fingerprint = None
            error = dict(type=type(exc).__name__, reason=str(exc))
        prior = old.get(method) or {}
        previous_result = Path(prior.get('result', ''))
        previous_intact = previous_result.is_file() and _sha(previous_result.read_bytes()) == prior.get('result_sha256')
        if previous_intact:
            previous = _read(previous_result)
            if previous.get('status') == 'CACHED_RESULT_REUSED':
                original_path = Path(previous.get('original_result', ''))
                previous_intact = (original_path.is_file() and bool(previous.get('original_result_sha256'))
                    and _sha(original_path.read_bytes()) == previous['original_result_sha256'])
        if fingerprint is not None and fingerprint == prior.get('fingerprint') and previous_intact:
            original = _read(prior['result'])
            _write(target / 'READINESS.json', dict(status='CACHED_RESULT_REUSED',
                original_result=original.get('original_result', prior['result']), original_status=original.get('original_status', original['status']),
                original_result_sha256=original.get('original_result_sha256', _sha(previous_result.read_bytes())),
                fresh_dimensions_checked=['SOURCE', 'route', 'input', 'runtime'],
                fingerprint=Q.digest(fingerprint), scientific_evaluation_calls=0, queue_operations=0))
            mode = 'CACHED'
        else:
            target.mkdir()
            # The existing checker insists on a new directory, so remove the empty placeholder.
            target.rmdir()
            with (output / (method + '.log')).open('w') as log:
                subprocess.run([sys.executable, '-B', str(checker), '--assignment', str(assignment_path),
                    '--profile', str(profile_path), '--output', str(target)], cwd=root,
                    stdout=log, stderr=subprocess.STDOUT)
            mode = 'LIVE_DRY_CHECK'
        observed = _read(target / 'READINESS.json')
        return method, dict(mode=mode, status=observed['status'], original_status=observed.get('original_status'),
                            result=str(target / 'READINESS.json'), result_sha256=_sha((target / 'READINESS.json').read_bytes()),
                            fingerprint=fingerprint,
                            freshness_error=error,
                            dimensions_before=dict(source='CHECKED' if fingerprint else 'INCOMPLETE',
                                route='CHECKED' if fingerprint else 'INCOMPLETE', input='CHECKED' if fingerprint else 'INCOMPLETE',
                                runtime='CHECKED' if fingerprint else 'INCOMPLETE'),
                            dimensions_after=dict(source='CHECKED' if fingerprint else 'SEE_DRY_CHECK',
                                route=observed.get('original_status', observed['status']),
                                input=observed.get('original_status', observed['status']),
                                runtime=observed.get('original_status', observed['status'])))

    with ThreadPoolExecutor(max_workers=max(1, len(assignments))) as pool:
        checked = dict(pool.map(check, assignments.items()))
    summary = dict(schema='RPE_PLAN_DRY_CACHE_V1', methods=checked,
                   live_checks=sum(v['mode'] == 'LIVE_DRY_CHECK' for v in checked.values()),
                   cached_checks=sum(v['mode'] == 'CACHED' for v in checked.values()),
                   wall_seconds=time.monotonic() - started, scientific_calls=0, queue_operations=0)
    _write(output / 'DRY_CACHE.json', summary)
    return summary


def finish_readiness(prepared, dry_checks):
    """Publish completion separately from the early prepared-only READY event."""
    ready = deepcopy(prepared)
    ready.update(status='DRY_CHECKS_COMPLETED', server2=dry_checks)
    for row in ready['candidates']:
        check = dry_checks['methods'].get(row['method'])
        if check:
            row['dimensions_before'] = check['dimensions_before']
            row['dimensions_after'] = check['dimensions_after']
            passed = (check.get('original_status') or check['status']) == 'REAL_HOST_DRY_CHECK_PASS'
            row['dispatchable'] = row.get('queue_dispatchable', True) and passed
            if row.get('queue_dispatchable', True):
                row['dispatchability'] = ('DRY_CHECK_PASS_NO_EXISTING_QUEUE_OWNER_OBSERVED' if passed else
                                         'HELD_DRY_CHECK_NOT_PASS')
    _write(Path(ready['output']) / 'CANDIDATES.json', ready['candidates'])
    _write(Path(ready['output']) / 'READY.json', ready)
    return ready


def current_queue_states(prior_run_dirs):
    """Read existing controller queues through SQLite read-only URI connections.

    Do not instantiate JobStore: its constructor sets WAL and creates tables.
    Unknown schema/state or an unreadable database becomes an explicit hold.
    No database is created when a prior run has no distributed queue.
    """
    import sqlite3
    required = {'job_id', 'method', 'host_id', 'attempt_id', 'state'}
    known = {'QUEUED', 'ASSIGNED', 'STARTING', 'RUNNING', 'UNKNOWN',
             'COMPLETED_PENDING_TRANSFER', 'ACCEPTED', 'CANCELLED'}
    states, seen = [], set()
    for prior in prior_run_dirs:
        path = ledger_path(prior, write=False).resolve()
        if path in seen or not path.exists():
            continue
        seen.add(path)
        database = None
        try:
            database = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)
            database.execute('PRAGMA query_only=ON')
            columns = {row[1] for row in database.execute('PRAGMA table_info(jobs)')}
            if not required.issubset(columns):
                raise ValueError('Unknown jobs schema; missing columns: ' + ','.join(sorted(required - columns)))
            rows = database.execute('SELECT job_id,method,host_id,attempt_id,state FROM jobs ORDER BY job_id').fetchall()
            observed = time.time()
            for row in rows:
                item = dict(zip(('job_id', 'method', 'host_id', 'attempt_id', 'state'), row))
                item.update(database=str(path), observed_epoch=observed,
                            status='READ_ONLY_QUEUE_STATE' if item['state'] in known else 'QUEUE_STATE_UNCONFIRMED',
                            mode='sqlite_uri_mode_ro_query_only')
                if item['state'] not in known:
                    item['error'] = 'Unknown queue state: ' + str(item['state'])
                states.append(item)
        except Exception as exc:
            states.append(dict(database=str(path), status='QUEUE_SCHEMA_OR_READ_UNCONFIRMED',
                               error_type=type(exc).__name__, error=str(exc),
                               dispatchable=False, observed_epoch=time.time()))
        finally:
            if database is not None:
                database.close()
    return states
