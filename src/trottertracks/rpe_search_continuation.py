"""Verify a technical-stop handoff without mutating its original ledger."""
import hashlib
import fcntl
import json
from collections import Counter
from contextlib import closing
from pathlib import Path
import sqlite3

from .rpe_pbs_ledger import ledger_path

from .rpe_release_registry import fingerprint
from .rpe_saved_report import read_saved_report, saved_report_path


def load(path):
    from .rpe_pbs_state import is_pbs_state,read_pbs_state
    if is_pbs_state(path):return read_pbs_state(path)
    return read_saved_report(path)


def terminal_hchain_pbs_parent(parent, spec, evidence, launch, driver, stop):
    """Accept terminal PBS ownership evidence for an exact, disjoint H-chain scope."""
    from .rpe_hchain_scope import fixed_plan

    if (stop.get('reason') != 'USER_REQUESTED_STOP'
            or not launch.get('invocation_id') or launch['invocation_id'] != evidence['invocation_id']
            or driver.get('invocation_id') != launch['invocation_id']
            or fingerprint(stop) != evidence['stop_sha256']):
        raise ValueError('Stopped PBS predecessor invocation or STOP differs')
    for owner in (launch, driver):
        pid = owner['pid']
        if type(pid) is not int or pid <= 0:
            raise ValueError('PBS predecessor controller PID is unidentified')
        try:
            args = (Path('/proc')/str(pid)/'cmdline').read_bytes().split(b'\0')
        except FileNotFoundError:
            continue
        if str(parent).encode() in args:
            raise ValueError('PBS predecessor still has a live controller')
    with (parent/'FAST_DRIVER.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        queue = ledger_path(parent, write=False)
        with closing(sqlite3.connect(queue.as_uri()+'?mode=ro', uri=True)) as db:
            if db.execute("SELECT 1 FROM jobs WHERE state NOT IN ('ACCEPTED','CANCELLED') LIMIT 1").fetchone():
                raise ValueError('PBS predecessor still has unsettled central work')

    raw = Path(evidence['inventory']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != evidence['inventory_sha256']:
        raise ValueError('Terminal PBS inventory changed')
    snapshot = json.loads(raw)
    fixed = snapshot['parents'][parent.name]
    settings = load(parent/'distributed/pbs/SETTINGS.json')
    allocations = load(parent/'distributed/pbs/STATE.json')['allocations']
    partition = load(parent/'PBS_PARTITION_PLAN.json')
    packages = {p['id']: set(p['members']) for p in partition['packages']}
    if (set(packages) != {fixed['package']} or not allocations
            or Path(settings['remote_root']).name != fixed['namespace']):
        raise ValueError('Terminal PBS inventory differs from the predecessor namespace or partition')
    for allocation in allocations.values():
        observed = allocation.get('observed') or {}
        job = observed.get('job_id')
        profile = allocation['spec']['profile']
        if (snapshot['scheduler'].get(job, {}).get('state') != 'F'
                or profile.get('pbs', {}).get('independent_root') != settings['remote_root']+'/independent-search'):
            raise ValueError('PBS predecessor allocation lacks paired terminal evidence')

    methods = {cid: part['method'] for part in partition['parts']
               if part['id'] in packages[fixed['package']] for cid in part['case_ids']}
    unresolved_states = {'ASSIGNED','STARTING','RUNNING','UNKNOWN','COMPLETED_PENDING_TRANSFER'}
    allowed = unresolved_states | {'ACCEPTED','QUEUED','CANCELLED'}
    counts = fixed['counts']
    if any(state not in allowed or type(n) is not int or n < 0
           for states in counts.values() for state,n in states.items()):
        raise ValueError('Terminal PBS inventory contains an unsupported queue state')
    reported = Counter({(method, state): n for method, states in counts.items()
                        for state, n in states.items() if state in unresolved_states and n})
    unresolved = fixed['unresolved']
    if (len({row['job_id'] for row in unresolved}) != len(unresolved)
            or Counter((row['method'], row['state']) for row in unresolved) != reported
            or any(methods.get(row['configuration_id']) != row['method'] or not row['attempt_id']
                   or not row['request_sha256'] for row in unresolved)):
        raise ValueError('Terminal PBS inventory does not identify every unsettled trial')

    hchain = spec['hchain']
    _, current = fixed_plan(hchain)
    selected = set(hchain.get('case_ids', (row['id'] for row in current['cases'])))
    excluded = {row['configuration_id'] for row in unresolved}
    if selected & excluded:
        raise ValueError('Successor includes a candidate with an unsettled PBS trial')
    if excluded and hchain.get('adaptive_kappa') is True:
        # The adaptive successor owns a whole family, not just its seed κ IDs.
        # A prior unknown at κ=8 must not become a later automatic extension.
        from .rpe_hchain_mapper import family_key
        _, predecessor = fixed_plan(load(parent/'ROUND.json')['hchain'])
        families = {family_key(c) for c in current['cases'] if c['id'] in selected and c['method']=='PR_DF'}
        if any(c['id'] in excluded and c['method']=='PR_DF' and family_key(c) in families
               for c in predecessor['cases']):
            raise ValueError('Adaptive successor family contains an unsettled PBS trial')
    if excluded and any(cap != 'UNLIMITED' for cap in spec['max_new_q3_per_method'].values()):
        raise ValueError('Excluded PBS trials require whole-scope finite-budget reconciliation')
    return unresolved


def reconciled_prior_runs(spec):
    """Recognize ended owners without synthesizing an EXIT or changing attempts."""
    priors = {Path(path).resolve() for path in spec['executor'].get('prior_run_dirs', [])}
    verified = {}
    for evidence in spec.get('reconciled_prior_runs', []):
        parent = Path(evidence['parent_directory']).resolve()
        if parent not in priors:
            raise ValueError('Reconciled parent must stay in the duplicate audit')
        launch = load(parent/'LAUNCH.json')
        driver = load(parent/'NORMAL_DRIVER.json')
        stop = load(parent/'STOP_REQUESTED.json')
        if evidence.get('mode') == 'HCHAIN_TERMINAL_PBS':
            verified[parent] = terminal_hchain_pbs_parent(parent, spec, evidence, launch, driver, stop)
            continue
        relay = load(parent/'distributed/relay/STATUS.json')
        if evidence.get('mode') == 'STOP_DRAIN_PREPARATION':
            # The parent has fenced all new dispatch. Existing preparation
            # may drain on its original host while the successor continues.
            # This is not a synthesized EXIT or permission to retry.
            if (launch['invocation_id'] != evidence['invocation_id']
                    or driver['invocation_id'] != launch['invocation_id']
                    or stop.get('reason') != 'USER_REQUESTED_STOP'
                    or fingerprint(stop) != evidence['stop_sha256']):
                raise ValueError('Draining parent STOP or invocation differs')
            expected = {r['job_id']:r for r in evidence['owned_preparation']}
            with sqlite3.connect((ledger_path(parent, write=False)).as_uri()+'?mode=ro', uri=True) as db:
                rows = db.execute("SELECT job_id,method,state,host_id,attempt_id,request_sha256 FROM jobs WHERE state IN ('QUEUED','ASSIGNED','RUNNING')").fetchall()
                for job, method, state, host, attempt, digest in rows:
                    if (state == 'QUEUED' or not method.startswith('PREPARATION:')
                            or expected.get(job) != dict(job_id=job,method=method,host_id=host,attempt_id=attempt,request_sha256=digest)):
                        raise ValueError('Draining parent still has unfenced work: '+job)
                for job, fixed in expected.items():
                    row = db.execute('SELECT method,host_id,attempt_id,request_sha256 FROM jobs WHERE job_id=?',(job,)).fetchone()
                    if row != tuple(fixed[key] for key in ('method','host_id','attempt_id','request_sha256')):
                        raise ValueError('Draining parent preparation ownership changed: '+job)
            verified[parent] = list(expected.values())
            continue
        failure = load(parent/'KAPPA_STATE.json').get('stop') or {}
        if (launch['invocation_id'] != evidence['invocation_id']
                or driver['invocation_id'] != launch['invocation_id']
                or stop.get('reason') != 'USER_REQUESTED_STOP'
                or relay.get('stopped') is not True
                or failure.get('reason') != 'RUNTIME_EXCEPTION'
                or failure.get('error_type') != 'TimeoutExpired'
                or str(parent/'distributed/LOCAL_WORKER.json') not in failure.get('message', '')):
            raise ValueError('Parent does not have the reconciled worker-shutdown evidence')
        for owner in (launch, driver, relay):
            pid = owner['pid']
            if type(pid) is not int or pid <= 0 or (Path('/proc')/str(pid)).exists():
                raise ValueError('Reconciled parent still has a live owner')
        with (parent/'FAST_DRIVER.lock').open('rb') as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            with sqlite3.connect((ledger_path(parent, write=False)).as_uri()+'?mode=ro', uri=True) as db:
                rows = db.execute('SELECT job_id, method, state, host_id, attempt_id, request_sha256, detail, request '
                                  'FROM jobs ORDER BY job_id').fetchall()
        if (fingerprint(rows) != evidence['queue_sha256']
                or any(row[2] not in ('ACCEPTED', 'CANCELLED', 'UNKNOWN') for row in rows)):
            raise ValueError('Reconciled parent queue changed or has live jobs')
        unknown = [row for row in rows if row[2] == 'UNKNOWN']
        if any(not row[4] or json.loads(row[6]).get('automatic_retry') is not False for row in unknown):
            raise ValueError('Reconciled parent has an unbounded unknown attempt')
        for job_id, method, _, _, _, _, _, request in unknown:
            if method.startswith('PREPARATION:'):
                provider = json.loads(request).get('preparation', {}).get('provider')
                method = {'PAULI_SIGNALS': 'PR_PAULI'}.get(provider)
            if method is None or method in spec['methods']:
                raise ValueError('Reconciled parent has an unresolved attempt in scope: '+job_id)
        receipts = evidence['terminal_pbs_jobs']
        for record in load(parent/'distributed/pbs/STATE.json')['allocations'].values():
            observed = record.get('observed') or {}
            job = observed.get('job_id')
            if not job or (record.get('status') != 'F' and receipts.get(job) != 'F'):
                raise ValueError('Reconciled parent still has an unresolved PBS allocation')
        verified[parent] = [dict(job_id=row[0], method=row[1], host_id=row[3],
                                 attempt_id=row[4], request_sha256=row[5]) for row in unknown]
    return verified


def verify_retired_preparation_attempts(run):
    """Bind inherited holds to the same request and ended parent allocation."""
    from .rpe_q3_coordinator import digest

    lineage = run/'RUN_LINEAGE.json'
    if not lineage.is_file():
        return {}
    handoff = load(lineage)
    carried = handoff.get('retired_preparation_attempts', {})
    if not carried:
        return {}
    def entry(directory, job):
        with sqlite3.connect((ledger_path(directory, write=False)).resolve().as_uri()+'?mode=ro', uri=True) as db:
            return db.execute('SELECT method, host_id, attempt_id, request_sha256, request, state, detail '
                              'FROM jobs WHERE job_id=?', (job,)).fetchone()

    verified = {}
    for job, hold in carried.items():
        row = entry(run, job)
        receipt = hold['allocation_receipt']
        if (not row or not row[0].startswith('PREPARATION:')
                or row[1:4] != ('pbs-0', hold['attempt_id'], hold['request_sha256'])
                or row[5] != 'UNKNOWN' or json.loads(row[6]).get('automatic_retry') is not False
                or digest(json.loads(row[4])) != row[3] or receipt['job_state'] not in ('F', 'X')):
            raise ValueError('Retired preparation ownership differs: '+job)
        parent = Path(handoff['parent_directory']).resolve()
        visited = {run.resolve()}
        while True:
            if (parent in visited or load(parent/'LAUNCH.json')['invocation_id'] != load(parent/'EXIT.json')['invocation_id']
                    or load(parent/'distributed/relay/STATUS.json').get('stopped') is not True):
                raise ValueError('Retired preparation attempts require a stopped parent')
            if entry(parent, job) != row:
                raise ValueError('Retired preparation ownership differs: '+job)
            verified[(parent/'jobs'/row[0]/job).resolve()] = (job, row[2])
            allocations = load(parent/'distributed/pbs/STATE.json')['allocations'].values()
            if any(a['spec']['profile']['host_id'] == 'pbs-0' and
                   a.get('observed', {}).get('job_id') == receipt['pbs_job_id'] for a in allocations):
                break
            # A successor can carry the same retired attempt across another
            # handoff. Its terminal allocation remains in the original run.
            lineage = parent/'RUN_LINEAGE.json'
            previous = load(lineage) if lineage.is_file() else {}
            if previous.get('retired_preparation_attempts', {}).get(job) != hold:
                raise ValueError('Retired preparation ownership differs: '+job)
            visited.add(parent)
            parent = Path(previous['parent_directory']).resolve()
    return verified


def preparation_rejected_before_science(job):
    """Verify a local preparation stopped before a scientific command ran."""
    from .rpe_q3_coordinator import digest
    from .rpe_release_deployment import manifest_reference

    if not job.parent.name.startswith('PREPARATION:'):
        return False
    parent = job.parents[2]
    queue = ledger_path(parent, write=False)
    if not queue.is_file():
        return False
    with sqlite3.connect(queue.resolve().as_uri()+'?mode=ro', uri=True) as db:
        row = db.execute('''SELECT state, method, host_id, attempt_id, request_sha256, detail,
            started_epoch, completed_epoch, adopted_epoch, completion_sha256, request
            FROM jobs WHERE job_id=?''', (job.name,)).fetchone()
    if not row or row[0:2] != ('UNKNOWN', job.parent.name) or any(x is not None for x in row[7:10]):
        return False
    detail = json.loads(row[5])
    if detail.get('automatic_retry') is not False or detail.get('resource_released') is not True:
        return False
    if not all((parent/path).is_file() for path in ('EXIT.json', 'STOP_REQUESTED.json',
                                                   'distributed/relay/STATUS.json')):
        return False
    if (load(parent/'LAUNCH.json')['invocation_id'] != load(parent/'EXIT.json')['invocation_id']
            or load(parent/'distributed/relay/STATUS.json').get('stopped') is not True):
        return False
    request = load(job/'REQUEST.json')
    owner = load(job/'LAUNCH.json')
    dist = load(parent/'ROUND.requested.json')['executor']['distributed']
    worker = dist['local_worker']
    work_dir = Path(worker['work_dir'])
    if ((row[2], row[3], row[4]) != (worker['host_id'], owner['attempt_id'], digest(request))
            or json.loads(row[10]) != request
            or owner['host_id'] != row[2] or not work_dir.is_dir()
            or (parent/'distributed/transfers'/job.name).exists()
            or set(p.name for p in job.iterdir()) != {'REQUEST.json', 'LAUNCH.json'}):
        return False
    stage = request['preparation']['stage']
    source = request['preparation']['source']['commit']
    manifest = load(Path(dist['release_manifest']))
    if (row[1] != 'PREPARATION:'+stage or not dist.get('local_deployment_layout')
            or dist.get('required_release') != manifest_reference(manifest)):
        return False
    if detail['reason'] == 'PREPARATION_DISPATCH_VALIDATION_REJECTED_BEFORE_DELIVERY':
        return (row[6] is None and not (work_dir/job.name).exists()
                and not any(manifest['components'][name]['source'] == source
                            for name in manifest['stage_components'].get(stage, [])))
    spec = request['preparation']
    if spec.get('provider') != 'PAULI_COMPILE' or spec.get('publish_pauli_binding') is not True:
        return False
    # Older workers recorded this failure in stderr before they wrote a
    # preparation outcome. Bind that receipt to the original worker attempt.
    attempt = work_dir/job.name/row[3]
    if (row[6] is None or (attempt/'PREPARATION_BODY.log').exists()
            or not all((attempt/path).is_file() for path in ('ASSIGNMENT.json', 'PROCESS_RETURN.json',
                                                           'WORKER_STATE.json', 'WORKER_EXECUTE.log'))):
        return False
    assignment = load(attempt/'ASSIGNMENT.json')
    receipt = load(attempt/'PROCESS_RETURN.json')
    worker_state = load(attempt/'WORKER_STATE.json')
    return (assignment['request'] == request and assignment['attempt_id'] == row[3]
            and assignment['request_sha256'] == row[4] and receipt.get('returncode') == 1
            and receipt.get('signal') is None and receipt.get('automatic_retry') is False
            and worker_state.get('state') == 'UNKNOWN' and worker_state.get('detail') == detail
            and (attempt/'WORKER_EXECUTE.log').read_text().rstrip().endswith(
                'ValueError: Pauli publication base ref differs from the fixed provider'))


def verify_pbs_prelaunch_rejections(run, prior_dirs, *, evidence_entries=None):
    """Recognize one known supervisor rejection using its original attempt."""
    from .rpe_q3_coordinator import digest

    file = run/'PBS_PRELAUNCH_REJECTIONS.json'
    if evidence_entries is None:
        if file.is_file():
            evidence_entries = load(file)
        else:
            requested = run/'ROUND.requested.json'
            contract = (load(requested).get('continuation') or {}) if requested.is_file() else {}
            evidence_entries = (contract.get('pbs_prelaunch_rejections')
                                if contract.get('kind') == 'OPERATIVE_PBS_PRELAUNCH_REPAIR' else None)
    if evidence_entries is None:
        return set()
    prior = {Path(path).resolve() for path in prior_dirs}
    verified = set()
    execution_files = {'WORKER_LAUNCH.json', 'SCIENTIFIC_STARTING.json', 'SUPERVISOR_STARTED.json',
                       'PROCESS_RETURN.json', 'OUTCOME.json', 'PREPARATION_BODY.log'}
    for evidence in evidence_entries:
        parent = Path(evidence['prior_run']).resolve()
        assignment = evidence['assignment']
        job, attempt = assignment['job_id'], assignment['attempt_id']
        if parent not in prior or not all(len(value) <= 100 and Path(value).name == value for value in (job, attempt)):
            raise ValueError('PBS prelaunch rejection is outside the prior scope')
        with sqlite3.connect((ledger_path(parent, write=False)).as_uri()+'?mode=ro', uri=True) as db:
            row = db.execute('SELECT method, host_id, attempt_id, request_sha256, request, state, detail, completion_sha256 '
                             'FROM jobs WHERE job_id=?', (job,)).fetchone()
        allocations = load(parent/'distributed/pbs/STATE.json')['allocations'].values()
        owner = next((a for a in allocations if (a.get('observed') or {}).get('job_id') == evidence['job_id']), None)
        model_freeze = evidence.get('kind') == 'PF_MODEL_FREEZE_WRAPPER_REJECTION'
        if evidence.get('kind') not in (None, 'PF_MODEL_FREEZE_WRAPPER_REJECTION'):
            raise ValueError('Unknown PBS prelaunch rejection kind')
        expected_method = 'PREPARATION:audit' if model_freeze else 'PREPARATION:signal'
        expected_provider = 'PF_MODEL_FREEZE' if model_freeze else 'PF_SIGNALS'
        if (not row or row[0] != expected_method
                or row[1:4] != ('pbs-0', attempt, digest(assignment['request']))
                or row[3] != assignment['request_sha256'] or json.loads(row[4]) != assignment['request']
                or assignment['request']['preparation']['provider'] != expected_provider
                or row[5] != 'UNKNOWN' or row[7] is not None
                or evidence['worker_state']['state'] != 'UNKNOWN'
                or evidence['worker_state']['detail'] != json.loads(row[6])
                or evidence['worker_state']['detail'].get('automatic_retry') is not False
                or evidence['job_state'] != 'F' or not owner
                or evidence['attempt'] != str(Path(owner['spec']['profile']['work_dir'])/job/attempt)
                or not {'ASSIGNMENT.json','SUPERVISOR_LAUNCH.json','WORKER_SUPERVISOR.log'}.issubset(evidence['files'])
                or execution_files.intersection(evidence['files'])
                or not evidence['supervisor_log'].rstrip().endswith(
                    'ValueError: Unsupported fixed PF entry: run_rpe_q3_worker.py')
                or load(parent/'LAUNCH.json')['invocation_id'] != load(parent/'EXIT.json')['invocation_id']
                or load(parent/'distributed/relay/STATUS.json')['stopped'] is not True):
            raise ValueError('PBS prelaunch rejection evidence differs: '+job)
        if model_freeze:
            returned = evidence.get('supervisor_return') or {}
            spec = assignment['request']['preparation']
            launch, ended = load(parent/'LAUNCH.json'), load(parent/'EXIT.json')
            if (spec.get('stage') != 'audit'
                    or assignment['request'].get('original_contract', {}).get('stage') != 'PF_MODEL_FREEZE'
                    or returned.get('event') != 'SUPERVISOR_RETURN' or returned.get('host_id') != 'pbs-0'
                    or (returned.get('job_id'), returned.get('attempt_id')) != (job, attempt)
                    or type(returned.get('returncode')) is not int or returned['returncode'] != 1
                    or returned.get('signal') is not None
                    or {'PREPARATION_STARTED.json', 'PREPARATION_RECEIPT.json'}.intersection(evidence['files'])
                    or type(ended.get('returncode')) is not int or ended['returncode'] not in (0, -2)
                    or load(parent/'STOP_REQUESTED.json').get('reason') != 'USER_REQUESTED_STOP'
                    or (load(parent/'KAPPA_STATE.json').get('stop') or {}).get('reason') != 'USER_REQUESTED_STOP'
                    or _has_local_owner(launch.get('pid'), parent)):
                raise ValueError('PF model prelaunch rejection lacks an ended transport-only attempt: '+job)
            for marker in ('NORMAL_DRIVER.json', 'distributed/LOCAL_DAEMON.json', 'distributed/relay/LAUNCH.json'):
                path = parent/marker
                if path.is_file() and _has_local_owner(load(path).get('pid'), parent):
                    raise ValueError('PF model prelaunch parent still has a live owner: '+job)
        directory = parent/'jobs'/row[0]/job
        if (load(directory/'REQUEST.json') != assignment['request'] or (directory/'OUTCOME.json').exists()
                or (model_freeze and set(p.name for p in directory.iterdir()) != {'REQUEST.json', 'LAUNCH.json'})):
            raise ValueError('PBS prelaunch rejection no longer matches the prior job')
        verified.add(directory.resolve())
    return verified

def _legacy_problem_identity(problem):
    """Relocated hash-bound molecular inputs keep the same scientific identity."""
    def identity(value):
        if isinstance(value, dict):
            return {k: identity(v) for k, v in value.items()
                    if not (k == 'path' and 'sha256' in value)}
        if isinstance(value, list):
            return [identity(v) for v in value]
        return value
    return {key: identity(problem[key]) for key in ('problem', 'rpe', 'target', 'accuracy')}


def _legacy_failed_return(parent, job, fixed, problem):
    """Retain a terminal imported failure as an exact-allocation no-retry hold.

    Old local executors had neither a distributed queue nor parent EXIT. Their
    original nonzero return receipt is not a scientific result or retry grant.
    Import provenance and a read-only source-host check establish which ended
    attempt is retained; none of its original evidence is modified.
    """
    from .rpe_q3_coordinator import digest

    job_id, method = fixed['job_id'], fixed['method']
    if fixed.get('replay_exact'):
        raise ValueError('Legacy failed Q3 cannot be replayed: ' + job_id)
    required = {'REQUEST.json', 'LAUNCH.json', 'STARTING.json', 'PROCESS_RETURN.json', 'FIXED_INPUTS.json'}
    hashes = fixed['files_sha256']
    if set(hashes) != required or (job/'OUTCOME.json').exists():
        raise ValueError('Legacy failed Q3 evidence changed: ' + job_id)
    for name, expected in hashes.items():
        path = (parent if name == 'FIXED_INPUTS.json' else job)/name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Legacy failed Q3 evidence hash differs: ' + job_id + ':' + name)
    provenance = fixed['provenance_manifest']
    manifest_path = Path(provenance['path']).resolve()
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != provenance['sha256']:
        raise ValueError('Legacy Q3 transfer manifest changed: ' + job_id)
    manifest = load(manifest_path)
    roots = [row for row in manifest['roots']
             if (manifest_path.parent/row['snapshot_root']).resolve() == parent]
    if len(roots) != 1:
        raise ValueError('Legacy Q3 parent lacks source provenance: ' + job_id)
    original = Path(roots[0]['original_root'])
    files = {row['path']: row for row in manifest['files']}
    for name, expected in hashes.items():
        relative = Path(name) if name == 'FIXED_INPUTS.json' else Path('jobs')/method/job_id/name
        record = files.get((Path(roots[0]['snapshot_root'])/relative).as_posix(), {})
        if record.get('sha256') != expected or record.get('original') != str(original/relative):
            raise ValueError('Legacy Q3 imported file provenance differs: ' + job_id)
    request, launch, starting, receipt = (load(job/name) for name in
        ('REQUEST.json', 'LAUNCH.json', 'STARTING.json', 'PROCESS_RETURN.json'))
    old_problem = load(parent/'FIXED_INPUTS.json')['problem']
    if (_legacy_problem_identity(problem) != _legacy_problem_identity(old_problem)
            or (request.get('request_id'), request.get('method')) != (job_id, method)
            or digest(request) != fixed['request_sha256']
            or type(receipt.get('returncode')) is not int or receipt['returncode'] == 0
            or receipt.get('automatic_retry') is not False or starting.get('automatic_retry') is not False
            or type(launch.get('pid')) is not int or launch['pid'] <= 0
            or type(starting.get('parent_pid')) is not int or starting['parent_pid'] <= 0):
        raise ValueError('Legacy failed Q3 terminal identity differs: ' + job_id)
    observed = fixed['liveness']
    path = Path(observed['path']).resolve()
    if hashlib.sha256(path.read_bytes()).hexdigest() != observed['sha256']:
        raise ValueError('Legacy Q3 source-host check changed: ' + job_id)
    check = load(path)
    if (check.get('host_id') != fixed['host_id']
            or check.get('original_parent_directory') != str(original)
            or type(check.get('active_owner_count')) is not int or check['active_owner_count'] != 0
            or job_id not in check.get('checked_job_ids', [])
            or check.get('job_process_ids', {}).get(job_id) != dict(pid=launch['pid'], parent_pid=starting['parent_pid'])):
        raise ValueError('Legacy Q3 source host still owns an attempt or check differs: ' + job_id)
    from .rpe_q3_recovery import retry_blocked_by_saved_evidence, interrupted_signal
    signal=receipt.get('signal') or (-receipt['returncode'] if receipt['returncode']<0 else None)
    reason=interrupted_signal(dict(returncode=None,signal=signal))
    recovery=dict(technical_recovery=True,legacy_terminal=True) if not retry_blocked_by_saved_evidence((job,),historical=True) else {}
    return dict(fixed, parent_directory=str(parent), configuration_id=request['configuration_id'],
                N_X=request['N_X'], N_Y=request['N_Y'], reason=reason or 'LEGACY_FAILED_RETURN_NO_RETRY',**recovery)


def verify_prior_q3_holds(root, run, problem, spec):
    """Keep an unresolved prior evaluation out of both reuse and new dispatch."""
    from .rpe_q3_coordinator import digest

    options = spec.get('executor', {})
    declarations = options.get('prior_q3_holds', ())
    holds = {}
    if not declarations:
        return holds
    # Compare against the same resolved set of fixed predecessor RUNs for
    # every hold. Repeated realpath lookups across all predecessors can
    # dominate startup on PBS shared storage.
    prior = {(root / path).resolve() for path in options.get('prior_run_dirs', ())}
    current = run.resolve()
    for fixed in declarations:
        parent = Path(fixed['parent_directory']).resolve()
        job_id, method = fixed['job_id'], fixed['method']
        if (parent == current or parent not in prior or method not in spec['methods']
                or len(job_id) != 20 or any(c not in '0123456789abcdef' for c in job_id)):
            raise ValueError('Prior Q3 hold must refer to a job in the duplicate audit')
        if fixed.get('kind') == 'LEGACY_FAILED_RETURN':
            job = parent/'jobs'/method/job_id
            holds[str(job)] = _legacy_failed_return(parent, job, fixed, problem)
            continue
        if fixed.get('kind') == 'PBS_ENDED_UNKNOWN':
            from .rpe_pbs_ended_handoff import verify_unknown_q3
            job = parent/'jobs'/method/job_id
            holds[str(job)] = verify_unknown_q3(parent, fixed, problem)
            continue
        if fixed.get('kind') == 'LOCAL_INTERRUPTED_WRITE':
            if fixed.get('replay_exact'):
                raise ValueError('Prior distributed Q3 replay cannot use a local hold: '+job_id)
            job = parent/'jobs'/method/job_id
            old_problem = load(parent.parent/'PROBLEM.json')
            request = load(job/'REQUEST.json')
            outcome = job/'OUTCOME.json'
            returned = job/'PROCESS_RETURN.json'
            owner = load(parent/'CONTROLLER_PID.json')
            if (any(problem[key] != old_problem[key] for key in ('problem','rpe','target','accuracy'))
                    or (request['request_id'],request['method']) != (job_id,method)
                    or digest(request) != fixed['request_sha256']
                    or not (job/'STARTING.json').is_file() or not (job/'LAUNCH.json').is_file()
                    or (outcome.exists() and outcome.stat().st_size)
                    or not returned.is_file() or returned.stat().st_size):
                raise ValueError('Prior local Q3 write hold changed: '+job_id)
            for marker, directory in ((owner,parent),(load(job/'LAUNCH.json'),job)):
                try:
                    command = (Path('/proc')/str(marker['pid'])/'cmdline').read_bytes()
                except FileNotFoundError:
                    continue
                if str(directory).encode() in command:
                    raise ValueError('Prior local Q3 still has a live owner: '+job_id)
            from .rpe_q3_recovery import retry_blocked_by_saved_evidence
            recoverable=not retry_blocked_by_saved_evidence((job,),historical=True)
            holds[str(job)] = dict(fixed, parent_directory=str(parent),
                                  configuration_id=request['configuration_id'], N_X=request['N_X'],
                                  N_Y=request['N_Y'], reason='INTERRUPTED_RESULT_PERSISTENCE_NO_RETRY',
                                  **({'technical_recovery':True,'legacy_terminal':True} if recoverable else {}))
            continue
        old_problem = load(parent/'PROBLEM.json')
        launch, end = load(parent/'LAUNCH.json'), load(parent/'EXIT.json')
        drained = (launch['invocation_id'] == end['invocation_id']
                   and load(parent/'distributed/relay/STATUS.json').get('stopped') is True)
        draining = (any(r.get('mode') == 'STOP_DRAIN_PREPARATION' and Path(r['parent_directory']).resolve() == parent
                        for r in spec.get('reconciled_prior_runs', ())) and parent in reconciled_prior_runs(spec))
        if (any(problem[key] != old_problem[key] for key in ('problem', 'rpe', 'target', 'accuracy'))
                or not (drained or draining)):
            raise ValueError('Prior Q3 hold requires the same scientific problem and a stopped parent')
        job = parent/'jobs'/method/job_id
        request = load(job/'REQUEST.json')
        owner = load(job/'LAUNCH.json')
        queue = ledger_path(parent, write=False)
        with sqlite3.connect(queue.as_uri()+'?mode=ro', uri=True) as db:
            row = db.execute('''SELECT state, method, host_id, attempt_id, request_sha256, request,
                detail, completed_epoch, adopted_epoch, completion_sha256 FROM jobs WHERE job_id=?''',
                (job_id,)).fetchone()
        terminal = fixed.get('kind') == 'TERMINAL_WORKER_UNKNOWN'
        if (not row or row[:5] != ('ACCEPTED' if terminal else 'UNKNOWN',
                                   method, fixed['host_id'], fixed['attempt_id'], fixed['request_sha256'])
                or json.loads(row[5]) != request or digest(request) != fixed['request_sha256']
                or owner.get('host_id') != row[2] or owner.get('attempt_id') != row[3]
                or (request['request_id'], request['method']) != (job_id, method)):
            raise ValueError('Prior Q3 hold no longer matches the unresolved attempt: '+job_id)
        detail = json.loads(row[6])
        if terminal:
            outcome_bytes = (job/'OUTCOME.json').read_bytes()
            receipt_bytes = (job/'PROCESS_RETURN.json').read_bytes()
            outcome, receipt = json.loads(outcome_bytes), json.loads(receipt_bytes)
            if (row[7] is None or row[8] is not None or row[9] != fixed['completion_sha256']
                    or detail.get('outcome_status') != 'UNKNOWN' or outcome.get('status') != 'UNKNOWN'
                    or outcome.get('request_id') != job_id or outcome.get('scientific_evaluation_calls') != 0
                    or type(receipt.get('returncode')) is not int or receipt['returncode'] == 0
                    or receipt.get('automatic_retry') is not False
                    or hashlib.sha256(outcome_bytes).hexdigest() != fixed['outcome_sha256']
                    or hashlib.sha256(receipt_bytes).hexdigest() != fixed['process_return_sha256']):
                raise ValueError('Prior terminal Q3 hold differs from its zero-call receipt: '+job_id)
            reason = outcome['reason']
        else:
            if (detail.get('automatic_retry') is not False or any(value is not None for value in row[7:])
                    or (job/'OUTCOME.json').exists()):
                raise ValueError('Prior Q3 hold no longer matches the unresolved attempt: '+job_id)
            reason = detail['reason']
        if fixed.get('replay_exact') is True:
            if (terminal or reason != 'LAUNCH_STATE_UNCERTAIN_NO_ADAPTER_EXIT_RECEIPT'
                    or (job/'PROCESS_RETURN.json').exists()
                    or _has_local_owner(launch.get('pid'), parent)):
                raise ValueError('Prior Q3 replay requires a stopped, interrupted attempt: '+job_id)
        from .rpe_q3_recovery import retry_proof, validation_hold
        repaired = fixed.get('repaired_validation')
        if repaired is not None and (repaired != validation_hold(reason) or fixed.get('replay_exact')):
            raise ValueError('Repaired validation differs from the fixed prior hold: '+job_id)
        recoverable = not fixed.get('replay_exact') and retry_proof(dict(job_id=job_id,method=method,
            host_id=row[2],attempt_id=row[3],request_sha256=row[4],state=row[0],detail=detail,
            completion_sha256=row[9]),job,historical=True,repaired_validation=repaired) is not None
        holds[str(job)] = dict(fixed, parent_directory=str(parent), method=method,
                               configuration_id=request['configuration_id'], N_X=request['N_X'], N_Y=request['N_Y'],
                               reason=reason, **({'technical_recovery':True} if recoverable else {}))
    return holds


def _has_local_owner(pid, run):
    if type(pid) is not int:
        return False
    try:
        return str(run).encode() in (Path('/proc')/str(pid)/'cmdline').read_bytes()
    except FileNotFoundError:
        return False


def verify_budget_parents(run,problem,spec):
    """A new run can lift its Q3 ceiling while the old terminal runs stay fixed."""
    from .rpe_local0_search import digest

    prior={Path(path).resolve() for path in spec['executor']['prior_run_dirs']}
    report={}
    for fixed in spec['q3_budget_parents']:
        parent=Path(fixed['path']).resolve()
        method=fixed['method']
        if parent==run.resolve() or parent not in prior or spec['max_new_q3_per_method'].get(method)!='UNLIMITED':
            raise ValueError('Unbounded continuation must retain its capped parent in the duplicate audit')
        applied=load(parent/'APPLIED_SCOPE.json')
        old=load(parent/'ROUND.requested.json')
        previous_problem=load(parent/'PROBLEM.json')
        if (applied['signature']!=fixed['signature'] or applied['code_source']!=fixed['controller_source'] or
                applied['round_requested_sha256']!=digest(old) or
                applied['problem_sha256']!=digest(previous_problem) or
                any(problem[k]!=previous_problem[k] for k in ('problem','rpe','target','accuracy'))):
            raise ValueError('Unbounded continuation differs from the fixed parent inputs')
        final=load(parent/'EXIT.json')
        result=load(parent/'ROUND_RESULT.json')['methods'][method]
        if (final['invocation_id']!=load(parent/'LAUNCH.json')['invocation_id'] or
                result['stop_reason']!='Q3_BUDGET_EXHAUSTED'):
            raise ValueError('Parent did not settle at its Q3 ceiling')
        for name in ('LAUNCH.json','NORMAL_DRIVER.json','distributed/relay/STATUS.json'):
            path=parent/name
            if path.exists():
                pid=load(path).get('pid')
                try: command=(Path('/proc')/str(pid)/'cmdline').read_bytes()
                except FileNotFoundError:continue
                if str(parent).encode() in command or str(fixed['path']).encode() in command:
                    raise ValueError('Unbounded continuation still has a live parent owner')
        pbs=parent/'distributed/pbs/STATE.json'
        if pbs.exists() and load(pbs).get('allocations'):
            raise ValueError('Unbounded continuation has an unresolved parent PBS owner')
        queue=ledger_path(parent, write=False)
        with sqlite3.connect(queue.as_uri()+'?mode=ro',uri=True) as db:
            rows=db.execute('SELECT job_id,method,state,host_id,attempt_id,request_sha256 FROM jobs ORDER BY job_id').fetchall()
            from .rpe_q3_store import JobStore
            retry_charges=JobStore._retry_charges(db,method)
        if fingerprint(rows)!=fixed['queue_sha256'] or any(row[2] not in ('ACCEPTED','CANCELLED') for row in rows):
            raise ValueError('Unbounded continuation parent has changed or unresolved attempts')
        accepted=sum(row[1]==method and row[2]=='ACCEPTED' and bool(row[3] and row[4]) for row in rows)
        cap=old['max_new_q3_per_method'][method]
        if type(cap) is not int or accepted+retry_charges!=cap:
            raise ValueError('Parent adopted Q3 count does not match its original ceiling')
        report[method]=dict(parent=parent.name,old_q3_ceiling=cap,accepted=accepted,new_q3_ceiling='UNLIMITED',
                           parent_queue_sha256=fixed['queue_sha256'], **({'technical_retry_charges':retry_charges} if retry_charges else {}))
    return report


def verify(run, problem, spec):
    from .rpe_local0_search import digest

    contract = spec['continuation']
    preparation_repair = contract.get('kind') == 'OPERATIVE_PREPARATION_REPAIR'
    pbs_prelaunch_repair = contract.get('kind') == 'OPERATIVE_PBS_PRELAUNCH_REPAIR'
    deployment_repair = contract.get('kind') == 'OPERATIVE_DEPLOYMENT_REPAIR' or preparation_repair or pbs_prelaunch_repair
    repair = contract.get('kind') == 'OPERATIVE_METADATA_REPAIR' or deployment_repair
    if contract.get('kind') not in (None, 'OPERATIVE_METADATA_REPAIR', 'OPERATIVE_DEPLOYMENT_REPAIR', 'OPERATIVE_PREPARATION_REPAIR', 'OPERATIVE_PBS_PRELAUNCH_REPAIR'):
        raise ValueError('Unknown continuation kind')
    previous = Path(contract['parent_directory']).resolve()
    if previous == run.resolve() or previous.name != contract['parent_run_id']:
        raise ValueError('Continuation parent identity differs')
    selected = load(previous/'APPLIED_SCOPE.json')
    old = load(previous/'ROUND.requested.json')
    if (selected['code_source'] != contract['parent_code_source']
            or selected['signature'] != contract['parent_signature']
            or selected['round_requested_sha256'] != digest(old)
            or selected['problem_sha256'] != digest(problem)
            or load(previous/'PROBLEM.json') != problem):
        raise ValueError('Continuation parent SOURCE, problem or scope binding differs')
    for key in ('base_commit', 'methods', 'initial', 'method_overrides', 'search_overrides',
                'kappa_families', 'max_steps_per_method', 'width_families'):
        if spec.get(key) != old.get(key):
            raise ValueError('Continuation changes the adopted scope: '+key)
    if previous.as_posix() not in spec['executor'].get('prior_run_dirs', []):
        raise ValueError('Continuation must retain the parent in the duplicate audit')
    if (previous/'STOP_REQUESTED.json').exists() and not deployment_repair:
        raise ValueError('Continuation preserves the previous explicit STOP')
    launch = load(previous/'LAUNCH.json')
    stopped = load(previous/'EXIT.json')
    end = load(previous/'KAPPA_STATE.json').get('stop') or {}
    if deployment_repair:
        stop_file = previous/'STOP_REQUESTED.json'
        metadata_file = previous/'completion/STATE.json'
        stop_bytes = stop_file.read_bytes()
        metadata_bytes = metadata_file.read_bytes()
        saved_metadata = json.loads(metadata_bytes)
        from .pr_candidate_completion import read_completion_state
        if read_completion_state(metadata_file) != saved_metadata:
            raise ValueError('Continuation requires a fully checkpointed completion state')
        records = saved_metadata['records']
        hold_keys = contract.get('metadata_hold_keys')
        prefix = ('DISTRIBUTED_PREPARATION_OPERATIONAL_HOLD:DF_DESCRIPTOR:'
                  'INPUT_OR_SOURCE_METADATA_UNAVAILABLE:Fixed bundle validation view SOURCE differs: ')
        if (stopped.get('invocation_id') != launch.get('invocation_id')
                or type(stopped.get('returncode')) is not int or stopped['returncode'] not in (0, -2)
                or end.get('reason') != 'USER_REQUESTED_STOP'
                or json.loads(stop_bytes).get('reason') != 'USER_REQUESTED_STOP'
                or hashlib.sha256(stop_bytes).hexdigest() != contract.get('parent_stop_sha256')
                or hashlib.sha256(metadata_bytes).hexdigest() != contract.get('parent_metadata_state_sha256')
                or not isinstance(hold_keys, list) or (not hold_keys and not preparation_repair and not pbs_prelaunch_repair)
                or len(set(hold_keys)) != len(hold_keys)):
            raise ValueError('Continuation requires the saved normal STOP and deployment metadata hold')
        if preparation_repair:
            from .rpe_preparation_repair import verify_attempts
            verify_attempts(previous, contract['preparation_retry_jobs'])
        for key in hold_keys:
            row = records.get(key) or {}
            from .pr_candidate_completion import Completion
            metadata_only = Completion.metadata_path_failure(row, metadata_file.parent/'candidates'/key)
            descriptor_hold = (row.get('method') == 'PR_DF' and row.get('status') == 'WAITING_DISTRIBUTED_PREPARATION'
                               and row.get('recoverable_preparation') is True and row.get('scientific_failure') is False
                               and row.get('reason', '').startswith(prefix))
            if not (metadata_only or descriptor_hold):
                raise ValueError('Continuation cannot repair a scientific failure or another metadata hold')
        from .pr_candidate_completion import preparation_retry_protected
        if any(preparation_retry_protected(row) for row in records.values()):
            # Candidate-level stops remain terminal across a deployment repair.
            # Completion imports these records without retrying them; require an
            # immutable copy of the entire parent state in that existing path.
            import subprocess
            protected = spec.get('candidate_completion', {}).get('protected_stops_from', [])
            preserved = False
            for locator in protected:
                raw = subprocess.check_output(
                    ['git', 'show', locator['commit']+':'+locator['path']],
                    cwd=Path(__file__).resolve().parents[2])
                if json.loads(raw) == json.loads(metadata_bytes):
                    preserved = True
                    break
            if not preserved:
                raise ValueError('Continuation must preserve candidate scientific STOPs in the protected state')
    elif repair:
        error_log = previous/'RUNTIME_ERRORS.jsonl'
        raw = error_log.read_bytes()
        entries = [json.loads(line) for line in raw.splitlines() if line.strip()]
        driver = next((row for row in reversed(entries) if row.get('phase') == 'DRIVER'), {})
        message = end.get('message', '')
        # This continuation repairs the metadata owner-check entry point, never a
        # numerical subprocess or an arbitrary scientific runtime exception.
        if (stopped.get('invocation_id') != launch.get('invocation_id')
                or type(stopped.get('returncode')) is not int or stopped['returncode'] == 0
                or end.get('reason') != 'RUNTIME_EXCEPTION'
                or end.get('error_type') != 'CalledProcessError'
                or 'scripts/check_pf_preparation_owner.py' not in message
                or 'ORIGINAL_OWNER_CHECK.json' not in message
                or hashlib.sha256(raw).hexdigest() != contract.get('parent_error_log_sha256')
                or any(driver.get(k) != end.get(k) for k in ('error_type', 'message'))
                or driver.get('event') != 'RUNTIME_EXCEPTION'):
            raise ValueError('Continuation requires the saved metadata owner-check failure')
    elif (stopped.get('invocation_id') != launch.get('invocation_id')
            or stopped.get('returncode') in (None, 0)
            or end.get('reason') != 'RUNTIME_EXCEPTION'
            or end.get('error_type') != 'TimeoutExpired'
            or str(previous/'distributed/LOCAL_WORKER.json') not in end.get('message', '')):
        raise ValueError('Continuation requires a reconciled polling-worker shutdown failure')
    if repair:
        relay = previous/'distributed/relay/STATUS.json'
        if relay.exists() and load(relay).get('stopped') is not True:
            raise ValueError('Continuation parent relay is not stopped')
    result = saved_report_path(previous/'ROUND_RESULT.json')
    from .rpe_saved_report import resume_checkpoint
    checkpoint = resume_checkpoint(previous/'ROUND_RESULT.json')
    if checkpoint is not None or result.exists() or not repair:
        methods = checkpoint['methods'] if checkpoint is not None else load(result)['methods']
        reasons = {row['stop_reason'] for row in methods.values()}
        if reasons & {'UNKNOWN_RESULT', 'STALE_JOB_NEEDS_REVIEW', 'NO_ROUTE_ADAPTER', 'HOST_ELIGIBILITY_HOLD'}:
            raise ValueError('Continuation preserves the scientific STOP')
    for marker in ('LAUNCH.json', 'NORMAL_DRIVER.json', 'distributed/LOCAL_DAEMON.json',
                   'distributed/relay/LAUNCH.json'):
        path = previous/marker
        if path.exists():
            pid = load(path).get('pid')
            try:
                cmd = (Path('/proc')/str(pid)/'cmdline').read_bytes()
            except FileNotFoundError:
                continue
            if str(previous).encode() in cmd:
                raise ValueError('Continuation parent still has a live owner: '+marker)
    pbs = previous/'distributed/pbs/STATE.json'
    if pbs.exists() and load(pbs).get('allocations'):
        if not repair:
            raise ValueError('Continuation requires reconciliation of the parent PBS allocation')
        terminal = contract.get('terminal_pbs_jobs', {})
        for record in load(pbs)['allocations'].values():
            job = (record.get('observed') or {}).get('job_id')
            if not job or (record.get('status') not in ('F', 'X') and terminal.get(job) not in ('F', 'X')):
                raise ValueError('Continuation requires a terminal parent PBS allocation')
    prelaunch_paths = set()
    if pbs_prelaunch_repair:
        entries = contract.get('pbs_prelaunch_rejections')
        if (not isinstance(entries, list) or not entries
                or any(Path(row['prior_run']).resolve() != previous
                       or row.get('kind') != 'PF_MODEL_FREEZE_WRAPPER_REJECTION' for row in entries)):
            raise ValueError('PBS prelaunch continuation must bind the selected parent attempts')
        prelaunch_paths = verify_pbs_prelaunch_rejections(run, [str(previous)], evidence_entries=entries)
    ledger = ledger_path(previous, write=False)
    with sqlite3.connect(ledger.as_uri()+'?mode=ro', uri=True) as sql:
        rows = sql.execute('SELECT job_id, method, state, host_id, attempt_id, request_sha256 FROM jobs ORDER BY job_id').fetchall()
    if any(row[2] not in ('ACCEPTED', 'CANCELLED')
           and not (row[2] == 'UNKNOWN' and (previous/'jobs'/row[1]/row[0]).resolve() in prelaunch_paths) for row in rows):
        raise ValueError('Continuation parent has unresolved or unknown attempts')
    if fingerprint(rows) != contract['parent_queue_sha256']:
        raise ValueError('Continuation parent queue changed')
    counts = {}
    for _, method, status, *_ in rows:
        if status == 'ACCEPTED':
            counts[method] = counts.get(method, 0) + 1
    if counts != contract['consumed']:
        raise ValueError('Continuation consumed budget differs from the parent queue')
    if any(row[2] == 'ACCEPTED' and (not row[3] or not row[4]) for row in rows):
        raise ValueError('Continuation parent accepted job is missing its owner/attempt')
    old_budgets = old['executor']['distributed']['preparation']['budgets']
    new_budgets = spec['executor']['distributed']['preparation']['budgets']
    if repair:
        for job_id, method, state, *_ in rows:
            if state == 'ACCEPTED' and not method.startswith('PREPARATION:'):
                outcome = load(previous/'jobs'/method/job_id/'OUTCOME.json')
                if outcome.get('status') not in ('MODEL_BOUND_MEETS_ADOPTED_THRESHOLD',
                                                  'MODEL_BOUND_EXCEEDS_ADOPTED_THRESHOLD', 'INCONCLUSIVE'):
                    raise ValueError('Continuation preserves the scientific STOP in an accepted outcome')
    def deduct(value, used):
        if repair and value == 'UNLIMITED':
            return value
        if type(value) is not int:
            raise ValueError('Continuation has an invalid parent budget')
        return value - used
    remaining = {k: deduct(n, counts.get('PREPARATION:'+k, 0)) for k, n in old_budgets.items()}
    remaining_q3 = {k: deduct(n, counts.get(k, 0)) for k, n in old['max_new_q3_per_method'].items()}
    if (remaining != new_budgets or remaining_q3 != spec['max_new_q3_per_method']
            or any(type(n) is int and n < 0 for n in (*remaining.values(), *remaining_q3.values()))):
        raise ValueError('Continuation increases or resets the parent budget')
    return dict(parent=previous.name, consumed=counts, remaining=remaining, remaining_q3=remaining_q3,
                parent_queue_sha256=contract['parent_queue_sha256'])
