"""Reuse accepted H-chain leaves without creating another scientific owner."""
import base64
from collections import Counter
from contextlib import ExitStack, closing, contextmanager
from copy import deepcopy
from functools import lru_cache
import hashlib
import math
import os
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile

from run_rpe_hchain_preparation import leaves, partial_signal_outputs, planned_inputs, preparation_request
from trottertracks.rpe_preparation_artifacts import ArtifactCache
from trottertracks.rpe_pbs_ledger import ledger_path
from trottertracks.rpe_q3_coordinator import digest
from trottertracks.rpe_completion_acceptance import preparation_result_manifest
from trottertracks import rpe_hchain_preparation_validation as validation
from trottertracks.rpe_hchain_mapper import H4_SIGNAL_ADAPTER_FILES
from trottertracks.rpe_q3_evaluation import compatible_provider_contract, validate_prepared_signal
from trottertracks.rpe_hchain_signal import EARLY_SIGNAL_STARTUP_FILE, SIGNAL_ENGINE_FILE, SIGNAL_PRIMITIVES_FILE

PLAN_FIELDS=("owner","binding","target","compiler","scope","price_cohort","pr_df_price_lowering",
             "verified_saved_preparations","saved_preparation_export","provider_contract","price_input_sources",
             "preparation_validation","startup_git_inputs","signal_backend")

# Accepted signals retain their original bytes and fixed scientific SOURCE.
# These digests cover diagnostic, sparse startup and propagation changes. Bind the
# destination as well so a later revision must establish its own compatibility.
SIGNAL_ADAPTER_COMPATIBLE_DIGESTS = {
    SIGNAL_ENGINE_FILE: (
        '6119c51d47283e758e1351a0f3a58dec25af1a25b00230f9f6a903ade33ccd25',
        '5c8fac6e9f79f0f141c113af98f80f008a940d8ddfd0ae851151bb167672a1a6',
        'fd0b85ffe8016da30a3f694fc8cd434553ba8b83c2fa90da643b9dcafe2594ce',
        '691cbf5ee64f82ca6f5c2b5aa8128300f08aa1f32eb814651fd21c12ce945c2f',
    ),
    # V1 keeps the fixed budget; packets with a V2 policy are compared separately.
    EARLY_SIGNAL_STARTUP_FILE: (
        '10bacfcb1a15e9fb7a1415b0619132b06e8d2361127ca6b1a9d91899a7bfc7c6',
        'ca630e1620a1bbc26fa3891ffee68c27ede5098358f6c052bb78c56709418000',
    ),
    SIGNAL_PRIMITIVES_FILE: (
        '58e8e1c8a2c832a1ec24fa218faf19e0a535a66934eadf9a591bda7d15472117',
        '168cdf11edf7c3a74158fa89e99cdd2f12a207e71575aac77fd3b03923097ab7',
        '463916236c99e4ae88d2088f48b0097e85f8997a5e6a363a43aa5e770e64489c',
    ),
    'src/trottertracks/pr_rpe_signal_provider.py': (
        '6b12ac3b5700b8487fb3bf379dd4ccbde865ae896139547d77d7183ae719fadc',
        'fbd14b407b5771940768d45a942e9d7a9987a5388c9351c65c6ff93a7c40154d',
        'e71aeaf9f5c9208967f52d926609440f298c9aa421233c2aa2371b8272c58280',
    ),
    'src/trottertracks/baseline_signal_numerics.py': (
        'b1119edd28a6c6d25cc5bdc56952a1adf7fc1c52b559752e6b522a8388587e1f',
        '6dc71eb463fc86fd46cac0d2c61242a0599bc50c496e00580ab88f99c822ef21',
    ),
    'src/trottertracks/pr_df_descriptor_extension.py': (
        'fccb20a4f1743e7e5727a578a4ce0ea3cd83d8afcc082218c8203ab2e31d969f',
        '41a70f30b705dbe88adaaad3d540405dc3f0dc75cb2d4f58f4a7bd65bda4115f',
    ),
    'src/trottertracks/rpe_h4_raw_inputs.py': (
        '4c96f28ea2687f34e3fda6fdca26c22b4bac60f5d2453e9ffea032c516fd74e1',
        '05daa4d546bc0de3862d1de037cc6ff0fb3fce8f28ef56cd335fcec7a56f0153',
    ),
}


def _signal_adapter_matches(name, previous, current):
    compatible = SIGNAL_ADAPTER_COMPATIBLE_DIGESTS.get(name, ())
    return previous == current or (bool(compatible) and current == compatible[-1] and previous in compatible[:-1])


def _read(path):
    return json.loads(Path(path).read_bytes())


def _positive_end(run):
    """Do not use an uncertain or still-writing predecessor."""
    try:
        launch,ended=(_read(run/name) for name in ('LAUNCH.json','EXIT.json'))
        return bool(launch.get('invocation_id') and launch['invocation_id']==ended.get('invocation_id'))
    except (OSError,ValueError,KeyError,TypeError):
        return False


def _matching_packet(packet, plan, *, preparation_additions):
    if (preparation_additions.get('preparation_validation') == validation.COMMON
            and packet.get('preparation_validation') == validation.LEGACY):
        packet = dict(packet, preparation_validation=validation.COMMON)
    if 'provider_contract' in preparation_additions and compatible_provider_contract(
            packet.get('binding', {}), packet.get('provider_contract'), plan.get('provider_contract')):
        packet = dict(packet, provider_contract=plan['provider_contract'])
    fields = [key for key in PLAN_FIELDS if key in packet or key not in preparation_additions]
    return {k: packet[k] for k in fields if k in packet} == {k: plan[k] for k in fields if k in plan}


def _completion(prior,row):
    # The immutable staged transfer bytes are the original accepted digest.
    job,attempt=row['job_id'],row['attempt_id']
    if any(not isinstance(v,str) or Path(v).name!=v or v in ('','.','..') for v in (job,attempt)):
        raise ValueError('Invalid predecessor identity')
    directory=prior/'distributed/transfers'/job/attempt
    if directory.resolve()!=directory or not directory.is_dir():
        raise ValueError('Missing accepted transfer')
    files={}
    for path in directory.iterdir():
        if path.name=='REQUEST.json':
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError('Unexpected preparation transfer entry')
        files[path.name]=base64.b64encode(path.read_bytes()).decode()
    if digest(files)!=row['completion_sha256']:
        # Older retention layouts sometimes removed only transfer diagnostics.
        # The accepted job's copies can reconstruct the exact original digest
        # without modifying a stopped run or weakening the scientific check.
        from trottertracks.rpe_saved_layout import DIAGNOSTICS
        stage=row['request']['preparation']['stage']
        published=prior/'jobs'/('PREPARATION:'+stage)/job
        for name in DIAGNOSTICS-files.keys():
            path=published/name
            if path.is_file() and not path.is_symlink():
                files[name]=base64.b64encode(path.read_bytes()).decode()
        if digest(files)!=row['completion_sha256']:
            raise ValueError('Accepted preparation transfer differs')
    return tuple(json.loads(base64.b64decode(files[name])) for name in
                 ('PROCESS_RETURN.json','OUTCOME.json','PREPARATION_RECEIPT.json'))


@contextmanager
def read_ended_pbs_queue(queue, *, bulk=False, require_local_snapshot=False):
    """Read a queue whose writers have already been reconciled and ended."""
    queue = queue.resolve()
    files = (queue, queue.with_name(queue.name+'-wal'), queue.with_name(queue.name+'-journal'))

    def identity(path):
        try:
            info = path.stat()
        except FileNotFoundError:
            return None
        return info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns, info.st_size

    before = tuple(map(identity, files))
    if before[0] is None:
        raise FileNotFoundError(queue)

    def verify_source():
        if tuple(map(identity, files)) != before:
            raise ValueError('Ended predecessor queue changed while being read: '+str(queue))

    with ExitStack() as stack:
        has_journal = any(version is not None and version[-1] for version in before[1:])
        # Large ended ledgers are read by several startup phases. Avoid NFS
        # random SQLite page reads where node-local scratch can safely hold a
        # sequential snapshot. No source writes or durable scratch files.
        scratch = None
        if has_journal or (bulk and before[0][-1] >= 64*1024**2):
            from trottertracks.rpe_worker_storage import _local_storage_roots
            total = sum(version[-1] for version in before if version is not None)
            for root in map(Path, filter(None, (os.environ.get('PBS_JOBFS'), os.environ.get('TMPDIR'), '/tmp'))):
                try:
                    if (root.is_absolute() and root.is_dir() and _local_storage_roots([root])
                            and (has_journal or root.stat().st_dev != before[0][0])
                            and shutil.disk_usage(root).free >= 2*total+256*1024**2):
                        scratch = root
                        break
                except OSError:
                    continue
        if scratch is not None:
            # If a partial copy fills scratch, discard it before the direct
            # read fallback, not after another potentially long NFS scan.
            with ExitStack() as snapshot:
                try:
                    directory = Path(snapshot.enter_context(tempfile.TemporaryDirectory(prefix='rpe-queue-', dir=scratch)))
                    for path, version in zip(files, before):
                        if version is not None:
                            shutil.copyfile(path, directory/path.name)
                    verify_source()
                    db = (sqlite3.connect(directory/queue.name) if has_journal else
                          sqlite3.connect((directory/queue.name).as_uri()+'?mode=ro&immutable=1',uri=True))
                except (OSError,sqlite3.OperationalError):
                    # Scratch exhaustion/unavailability must not lose history.
                    scratch = None
                else:
                    stack.enter_context(snapshot.pop_all())
        if scratch is None:
            if has_journal and require_local_snapshot:
                raise ValueError('No compute-local snapshot for ended queue with pending journal')
            suffix = '?mode=ro' if has_journal else '?mode=ro&immutable=1'
            db = sqlite3.connect(queue.as_uri()+suffix, uri=True)
        stack.enter_context(closing(db))
        db.execute('PRAGMA query_only=ON')
        yield db
    verify_source()


def _accepted_rows(db, stages, *, terminal_pbs=False):
    try:
        read_queue = (read_ended_pbs_queue(db,bulk=True) if terminal_pbs else
                      closing(sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1', uri=True)))
        with read_queue as connection:
            connection.row_factory=sqlite3.Row
            adopted = '' if terminal_pbs else ' AND adopted_epoch IS NOT NULL'
            methods = tuple('PREPARATION:'+stage for stage in stages)
            placeholders = ','.join('?' for _ in methods)
            yield from connection.execute("""SELECT job_id,attempt_id,host_id,request,contract,request_sha256,
                completion_sha256,eligibility FROM jobs WHERE state='ACCEPTED'""" + adopted +
                f" AND method IN ({placeholders})"
                " AND json_extract(request,'$.preparation.provider')='HCHAIN_SCOPED'"
                " AND json_extract(request,'$.preparation.comparison_of') IS NULL ORDER BY rowid", methods)
    except (OSError,sqlite3.Error):
        return  # optional reuse cannot prevent a normal fresh graph


def _terminal_multi_pbs_session(session, spec):
    """The existing keeper receipt or positive, identity-bound PBS exit."""
    end_path = session/'SESSION_END.json'
    if end_path.is_file():
        end = _read(end_path); reason = end['reason']
        if reason=='DETACHED_BEFORE_START':
            return not (session/'SESSION_START.json').exists()
        return (reason in ('WORKER_EXIT','WORKER_ERROR') and (session/'SESSION_START.json').is_file()
                and type(end.get('returncode')) is int and (reason=='WORKER_EXIT') == (end['returncode']==0))
    proof, binding, start = (_read(session/name) for name in ('ALLOCATION_END.json','PILOT.json','SESSION_START.json'))
    physical = binding['token']
    return (binding.get('managed_host')==spec['profile']['host_id'] and proof.get('token')==session.name
            and proof.get('physical_token')==physical and proof.get('job_id')==start.get('job_id')
            and proof.get('job_state') in ('F','X') and proof.get('job_name')=='RPE'+physical[:12])


def _plan_file_identity(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns, info.st_size


@lru_cache(maxsize=8)
def _verified_ended_plan(path, sha, identity):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha or _plan_file_identity(path) != identity:
        raise ValueError('PBS preparation predecessor PLAN differs')
    return json.loads(raw)


def read_ended_pbs_plan(fixed, *, session):
    """Reuse unchanged PLAN bytes, independently of the compute node clock."""
    path = Path(fixed['path']).resolve()
    identity = _plan_file_identity(path)
    # The session's own start/end markers were written on the same FS.
    # A recently touched plan must still be fully hash checked. A node's
    # advanced wall clock does not establish stability.
    stable = False
    for name in ('SESSION_END.json','SESSION_START.json'):
        try:
            mark = (Path(session)/name).stat()
        except OSError:
            continue
        if mark.st_dev == identity[0] and mark.st_ctime_ns - max(identity[2:4]) >= 1_000_000_000:
            stable = True
            break
    if not stable:
        return _verified_ended_plan.__wrapped__(path, fixed['sha256'], identity)
    # Keep the validated cached document private to the reader.
    return deepcopy(_verified_ended_plan(path, fixed['sha256'], identity))


def ended_pbs_preparation_part(reference):
    """Resolve the actual ended standalone session and its fixed package."""
    session = Path(reference['session_directory']).resolve()
    spec = _read(session/'SPEC.json')
    start = _read(session/'SESSION_START.json')
    if spec['token'] != session.name or start['job_id'] != reference['pbs_job']:
        raise ValueError('PBS preparation predecessor session is unresolved')
    pbs = spec['profile']['pbs']
    root = Path(pbs['independent_root']).resolve()
    fixed = pbs['offline_plan']
    if root.parent != session.parent.parent:
        raise ValueError('PBS preparation predecessor PLAN differs')
    plan = read_ended_pbs_plan(fixed, session=session)
    multi = plan.get('settings', {}).get('file_assignment_shared_stop') is True
    if multi or not (session/'SESSION_END.json').is_file():
        if not _terminal_multi_pbs_session(session,spec):
            raise ValueError('PBS preparation predecessor session is unresolved')
    else:
        end = _read(session/'SESSION_END.json')
        if end['reason'] not in ('WORKER_EXIT','WORKER_ERROR') or type(end.get('returncode')) is not int:
            raise ValueError('PBS preparation predecessor session is unresolved')
    packages = plan['packages']
    part = reference['package']
    if part not in {p['id'] for p in packages} or Path(part).name != part:
        raise ValueError('PBS preparation predecessor package differs')
    path = root/'parts'/part
    if multi or (root.parent/'recovery').is_dir():
        # One ended session no longer proves the shared package repository
        # is quiescent: another selected node may still own/reopen a package.
        # The same RUN's shared STOP prevents any undispatched session from
        # entering; otherwise require every intended host to be terminal.
        import fcntl
        requested = {w['host_id'] for w in plan['round']['executor']['distributed']['pbs']['workers']}
        retired = set()
        successors = set()
        for marker in (root.parent/'recovery').glob('*/SESSIONS.json'):
            recovery = _read(marker)
            if set(recovery['previous']) != requested or set(recovery['selected']) != requested:
                raise ValueError('Interrupted predecessor fleet differs')
            retired.update(recovery['previous'].items())
            successors.update(recovery['selected'].items())
        seen = set()
        observed = set()
        for sibling in session.parent.iterdir():
            if not (sibling/'SPEC.json').is_file():
                if (sibling/'SESSION_START.json').exists():
                    raise ValueError('PBS multi-node predecessor has an unidentified started session')
                continue
            sibling_spec = _read(sibling/'SPEC.json')
            host = sibling_spec['profile']['host_id']
            if (host not in requested or sibling_spec['token'] != sibling.name
                    or sibling_spec['profile']['pbs']['offline_plan'] != fixed):
                raise ValueError('PBS multi-node predecessor session differs from its fixed scope')
            if not _terminal_multi_pbs_session(sibling,sibling_spec):
                raise ValueError('PBS multi-node predecessor has an unsettled sibling session')
            observed.add((host,sibling.name))
            if (host,sibling.name) not in retired:
                if host in seen:
                    raise ValueError('Duplicate active predecessor host')
                seen.add(host)
        if not successors <= observed:
            raise ValueError('Interrupted successor still awaiting attachment')
        stop = root/'STOP_REQUESTED.json'
        if seen != requested and (not stop.is_file() or _read(stop).get('reason') != 'USER_REQUESTED_STOP'):
            raise ValueError('PBS multi-node predecessor may still accept unregistered workers')
        owner = path/'OWNER.lock'
        if owner.is_file():
            with owner.open('rb') as lock:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    return path


def keeper_resource_predecessors(profile):
    """Find earlier ended sessions of the same keeper allocation.

    The existing keeper's session locators supply the references, so ordinary
    RUN switches need no extra operator configuration or PBS status queries.
    """
    try:
        from rpe_pbs_pilot import session_pool, sessions, safe_id
        allocation = Path(profile['pbs']['allocation_dir']).resolve()
        binding, started = (_read(allocation/name) for name in ('PILOT.json', 'SESSION_START.json'))
        generation = session_pool(allocation.parents[1], binding)/'allocations'/safe_id(binding['token'])
        earlier = list(sessions(generation))
    except (ImportError, OSError, ValueError, KeyError, TypeError, AttributeError, IndexError):
        return []
    references = []
    for session in earlier:
        try:
            session = session.resolve()
            if session == allocation or session.parents[1] == allocation.parents[1]:
                continue
            start, end, spec = (_read(session/name) for name in ('SESSION_START.json', 'SESSION_END.json', 'SPEC.json'))
            # Earlier PBS jobs of the same keeper allocation qualify too:
            # their peaks are node-bound by the seeding node-type check.
            if end['epoch'] > started['epoch'] or end['reason'] not in ('WORKER_EXIT','WORKER_ERROR'):
                continue
            fixed = spec['profile']['pbs']['offline_plan']
            raw = Path(fixed['path']).read_bytes()
            if hashlib.sha256(raw).hexdigest() != fixed['sha256']:
                continue
            references.extend(dict(session_directory=str(session), pbs_job=start['job_id'], package=p['id'])
                              for p in json.loads(raw)['packages'])
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError):
            continue
    return references


def _resource_runtime(profile):
    from trottertracks.rpe_q3_resources import resource_runtime
    return resource_runtime(profile)


def _compatible_resource_classes(previous, current, peaks, provider_commit):
    def stages(profile):
        return {(r['stage'], r.get('source_commit')): _resource_runtime(r['profile'])
                for r in profile.get('preparation_profiles', ()) if r.get('provider') == 'HCHAIN_SCOPED'}

    old_stages, new_stages = stages(previous), stages(current)
    q3_same = (_resource_runtime(previous) == _resource_runtime(current)
               and previous.get('route_profiles') == current.get('route_profiles'))
    result = {}
    for kind, sample in peaks.items():
        fields = kind.split(':')
        if len(fields) >= 7 and fields[0] == 'preparation' and fields[2] == 'HCHAIN_SCOPED':
            stage = (fields[1], fields[3])
            if (fields[3] != provider_commit or stage not in new_stages
                    or old_stages.get(stage) != new_stages[stage]):
                continue
        elif not (kind.startswith('q3:') and q3_same):
            continue
        if not isinstance(sample, dict):
            continue
        memory, cpus, observed = (sample.get('peak_rss_bytes'), sample.get('dp_workers'),
                                  sample.get('observed_cpu_cores', 0))
        if (type(memory) is int and memory > 0 and type(cpus) is int and cpus > 0
                and type(observed) in (int, float) and math.isfinite(observed) and observed >= 0):
            result[kind] = dict(peak_rss_bytes=memory, dp_workers=cpus, observed_cpu_cores=observed)
    return result


def _recover_inconclusive_resource_classes(prior, work, profile, *, physical_host=None):
    """Re-read accepted operational receipts missing in an older slot cache."""
    from trottertracks import rpe_q3_resources as resources
    from trottertracks.rpe_q3_worker import safe_id
    database = ledger_path(prior, write=False)
    result = {}
    try:
        with closing(sqlite3.connect(database.resolve().as_uri()+'?mode=ro', uri=True, timeout=1)) as db:
            rows = db.execute("""SELECT job_id,attempt_id,host_id,request_sha256 FROM jobs
                WHERE state='ACCEPTED' AND method NOT LIKE 'PREPARATION:%'
                AND (json_extract(detail,'$.outcome_status')='INCONCLUSIVE'
                     OR json_extract(detail,'$.outcome_status') IS NULL)""")
            for job_id, attempt_id, host_id, request_sha in rows:
                try:
                    attempt = work/safe_id(job_id)/safe_id(attempt_id)
                    if not (attempt/'Q3_EXECUTION_RESOURCES.json').is_file():
                        continue
                    # In an independent PBS RUN the logical host "local"
                    # survives physical relocation. Bind each legacy receipt
                    # to the actual compute node rather than the last slot host.
                    if (physical_host is not None and resources.terminal_execution_host(
                            attempt/'TRANSPORT_TIMING.jsonl',job_id,attempt_id)!=physical_host):
                        continue
                    outcome = _read(attempt/'OUTCOME.json')
                    if outcome.get('status') != 'INCONCLUSIVE':
                        continue
                    assignment = _read(attempt/'ASSIGNMENT.json')
                    runtime = _read(attempt/'WORKER_PROFILE.json')
                    request = assignment['request']
                    if ((assignment['job_id'], assignment['attempt_id'], assignment['request_sha256']) !=
                            (job_id, attempt_id, request_sha) or digest(request) != request_sha
                            or assignment.get('host_id', host_id) != host_id
                            or runtime['host_id'] != host_id or host_id != profile['host_id']):
                        continue
                    peak = resources.terminal_q3_peak(attempt, assignment, runtime)
                    if not peak:
                        continue
                    kind = resources.measured_resource_class(request, assignment.get('q3_evaluator'), runtime)
                    sample = result.setdefault(kind, {})
                    owned = _read(attempt/'OWNED_RESOURCES.json') if (attempt/'OWNED_RESOURCES.json').is_file() else {}
                    observed = owned.get('observed_cpu_cores', 0)
                    owned_peak = owned.get('peak_rss_bytes', 0)
                    if type(owned_peak) is not int or owned_peak < 0:
                        owned_peak = 0
                    if type(observed) not in (int,float) or not math.isfinite(observed) or observed < 0:
                        observed = 0
                    for key, value in dict(peak_rss_bytes=max(peak, owned_peak),
                            dp_workers=resources.runtime_cpu_footprint(runtime, request=request, evaluator=assignment.get('q3_evaluator')),
                            observed_cpu_cores=observed).items():
                        sample[key] = max(sample.get(key, 0), value)
                except (OSError, ValueError, KeyError, TypeError, AttributeError):
                    continue
    except (OSError, sqlite3.Error):
        pass
    return result


def _preparation_attempt_on_host(prior, method, job, attempt, physical_host):
    """Use the completed attempt's own timing, not the last slot-state host."""
    from trottertracks.rpe_q3_worker import safe_id
    from trottertracks.rpe_q3_resources import terminal_execution_host
    job, attempt = safe_id(job), safe_id(attempt)
    paths = (prior/'distributed/transfers'/job/attempt/'TRANSPORT_TIMING.jsonl',
             prior/'jobs'/method/job/'TRANSPORT_TIMING.jsonl')
    for path in paths:
        if path.is_file():
            return terminal_execution_host(path,job,attempt)==physical_host
    return False


def _recover_completed_preparation_classes(prior, profile, current, known, *, physical_host):
    """Recover measured peaks from existing request-bound controller telemetry.

    Older workers can retain only the trailing slot classes. Select the
    largest completed sample per class and verify its exact accepted job,
    attempt, workload and runtime in the ended queue.
    This is operational telemetry, never a scientific result import.
    """
    from trottertracks import rpe_q3_resources as resources
    from trottertracks.rpe_preparation_worker import digest as profile_digest, select_preparation_profile
    rules = {(r['stage'],r.get('source_commit')):r['profile']
             for r in profile.get('preparation_profiles',()) if r.get('provider')=='HCHAIN_SCOPED'}
    current_rules = {(r['stage'],r.get('source_commit')):_resource_runtime(r['profile'])
                     for r in current.get('preparation_profiles',()) if r.get('provider')=='HCHAIN_SCOPED'}
    rules = {k:v for k,v in rules.items() if current_rules.get(k)==_resource_runtime(v)}
    if not rules:
        return {}
    path = prior/'distributed/PREPARATION_RESOURCE_OBSERVATIONS.json'
    try:
        samples = {o['attempt_id']:o for o in _read(path) if isinstance(o,dict) and o.get('attempt_id')}
        for o in resources.load_observation_deltas(path):
            if isinstance(o,dict) and o.get('attempt_id'):
                samples[o['attempt_id']] = o
    except (OSError, ValueError, TypeError, AttributeError, KeyError):
        return {}
    candidates = {}
    for o in samples.values():
        try:
            workload = o['workload']
            stage, source = workload['stage'], workload['source']
            runtime = rules[stage,source]
            cpu, peak = o['cpu_count'], o['peak_rss_bytes']
            if (o.get('completed') is not True or o.get('host') != profile['host_id']
                    or o.get('physical_host_conflict') or o.get('physical_host') not in (None,physical_host)
                    or workload['provider'] != 'HCHAIN_SCOPED'
                    or workload['family'] != 'HCHAIN_PRICE_LOAD_V1'
                    or type(cpu) is not int or not 0 < cpu <= runtime.get('task_cpu_count',0)
                    or type(peak) is not int or peak <= 0
                    or not all(type(workload[k]) is int and workload[k] > 0 for k in
                               ('peak_units','total_units','axis_jobs','path_units'))):
                continue
            request = {'preparation':dict(stage=stage, provider='HCHAIN_SCOPED',source={'commit':source})}
            kind = resources.measured_resource_class(request, runtime=dict(runtime,task_cpu_count=cpu),
                                                     preparation_detail=True,workload=workload)
            if peak > known.get(kind,{}).get('peak_rss_bytes',0):
                candidates.setdefault(kind,[]).append(o)
        except (KeyError,TypeError,ValueError,AttributeError):
            continue
    if not candidates:
        return {}
    result = {}
    try:
        cache=ArtifactCache(prior/'distributed/artifacts')
        with read_ended_pbs_queue(ledger_path(prior, write=False)) as db:
            for kind, group in candidates.items():
                # A stale/missing largest sample must not discard smaller
                # valid samples of the same class. Use the maximum valid one.
                for o in sorted(group,key=lambda o:o['peak_rss_bytes'],reverse=True):
                    try:
                        row = db.execute("""SELECT attempt_id,host_id,request_sha256,eligibility,method,request
                                FROM jobs WHERE job_id=? AND state='ACCEPTED' AND completion_sha256 IS NOT NULL""",
                                (o['job_id'],)).fetchone()
                        if not row:
                            continue
                        attempt,host,sha,eligibility,method,raw = row
                        workload=o['workload']
                        runtime=(json.loads(eligibility or '{}').get('execution_profiles') or {}).get(host)
                        request=json.loads(raw)
                        if (attempt != o['attempt_id'] or host != o['host'] or sha != o['request_sha256']
                                or method != 'PREPARATION:'+workload['stage'] or digest(request)!=sha
                                or not runtime or profile_digest(runtime) != o.get('runtime_profile_sha256')
                                or _resource_runtime(runtime)!=_resource_runtime(select_preparation_profile(profile,request))
                                or resources.runtime_cpu_footprint(runtime,request=request) != o['cpu_count']
                                or resources.preparation_workload(request,artifact_cache=cache)!=workload
                                or not _preparation_attempt_on_host(prior,method,o['job_id'],attempt,physical_host)):
                            continue
                        actual=resources.measured_resource_class(request,runtime=runtime,preparation_detail=True,workload=workload)
                        if actual == kind:
                            result[kind]=dict(peak_rss_bytes=o['peak_rss_bytes'],dp_workers=o['cpu_count'],observed_cpu_cores=0)
                            break
                    except (OSError,ValueError,KeyError,TypeError,AttributeError):
                        continue
    except (OSError,sqlite3.Error,ValueError,KeyError,TypeError,AttributeError):
        return {}
    return result


def seed_prior_worker_resources(run, settings, distributed, prior_run_dirs=(), *, resume_existing=False):
    """Reuse successful terminal resource peaks from ended runs.

    No scientific result, cost, owner, capacity decision or throughput state
    is transferred. Peaks of this physical host are measured peaks; those of
    another host of the same node type are provisional bounds until this
    host completes the class. A changed fixed plan/runtime or another (or
    unknown) node type starts with the ordinary measurement policy instead.
    """
    run = Path(run).resolve()
    profile = distributed.get('local_worker') or {}
    if not (profile.get('slot_policy') or {}).get('separate_task_resources') or not profile.get('work_dir'):
        return 0
    work = Path(profile['work_dir']).resolve()
    if not work.is_relative_to(run):
        return 0  # do not seed a shared/live worker directory
    existing=(ledger_path(run, write=False)).is_file()
    if existing and not resume_existing:
        return 0
    # The independent controller runs under its part OWNER lock. Keep the
    # worker's ordinary exclusive lock too if a previous spool exists.
    with ExitStack() as owner:
        lock=work/'WORKER.lock'
        if lock.exists():
            import fcntl
            try:
                if lock.is_symlink() or not lock.is_file():
                    return 0
                stream=owner.enter_context(lock.open('r+b'))
                fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except OSError:
                return 0
        return _seed_prior_worker_resources(run,settings,distributed,prior_run_dirs,work,profile,
                                            existing=existing)


def _seed_prior_worker_resources(run,settings,distributed,prior_run_dirs,work,profile,*,existing):
    from trottertracks.rpe_q3_worker import atomic
    from trottertracks.rpe_q3_resources import (current_node_type, merge_resource_peaks, physical_resource_host,
                                                relocated_slot_state, same_resource_node_type, slot_resource_host)
    predecessors = [Path(p).resolve() for p in prior_run_dirs if _positive_end(Path(p))]
    for reference in settings.get('pbs_preparation_predecessors', ()):
        try:
            predecessors.append(ended_pbs_preparation_part(reference))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    host = physical_resource_host()
    if host is None:return 0
    node = current_node_type()
    path = work/'SLOT_STATE.json'
    try:
        current = _read(path) if path.is_file() else {}
    except (OSError, ValueError):
        return 0  # existing state handling remains the worker's responsibility
    if not isinstance(current,dict):
        return 0
    independent=os.environ.get('RPE_PBS_INDEPENDENT_PREPARATION')=='1'
    # Worker will start on this node: another host's peaks remain only as
    # provisional bounds of the same node type; local measurements recovered
    # below may still become measured peaks.
    current=relocated_slot_state(current,host,node,independent=independent)
    merged = dict(current.get('task_resource_peaks') or {}) if (
        current.get('task_resource_peak_scope') == 'SUCCESSFUL_TERMINAL_ONLY' or not current.get('schema')) else {}
    provisional = merge_resource_peaks(current.get('inherited_resource_peaks'))
    inherited = set()
    if existing:
        for kind,sample in _recover_completed_preparation_classes(run,profile,profile,merged,physical_host=host).items():
            entry=merged.setdefault(kind,{})
            for metric,value in sample.items():
                entry[metric]=max(entry.get(metric,0),value)
            inherited.add(kind)
    for prior in dict.fromkeys(predecessors):
        if prior == run:
            continue
        try:
            spec = _read(prior/'ROUND.json')
            old = spec['hchain']
            if (old['plan']['sha256'] != settings['plan']['sha256'] or
                    any(old.get(k) != settings.get(k) for k in ('provider_source', 'assets', 'openblas_coretype',
                        'spectral_signals', 'adaptive_kappa_planning', 'adaptive_price_calibration'))):
                continue
            previous = spec['executor']['distributed']['local_worker']
            old_work = Path(previous['work_dir']).resolve()
            if not old_work.is_relative_to(prior) or old_work == work:
                continue
            state = _read(old_work/'SLOT_STATE.json')
            # Local peaks need this physical host. Another host's peaks of
            # the same node type (CPU model/count, MemTotal) are provisional
            # bounds, verified per attempt against that measuring host.
            measured_host = slot_resource_host(state)
            local = measured_host == host
            if (state.get('task_resource_peak_scope') != 'SUCCESSFUL_TERMINAL_ONLY' or measured_host is None
                    or not local and not same_resource_node_type(state.get('resource_node_type'), node)):
                continue
            peaks = deepcopy(state.get('task_resource_peaks', {}))
            target = merged if local else provisional
            # Older workers excluded completed INCONCLUSIVE jobs. Recover
            # their bound resource receipts on this same ended allocation
            # before applying the existing fixed-runtime class checks.
            # Same-RUN startup supplements the missing preparation samples
            # without reopening every old Q3 INCONCLUSIVE receipt.
            if (not existing and _resource_runtime(previous) == _resource_runtime(profile)
                    and previous.get('route_profiles') == profile.get('route_profiles')):
                for kind, measured in _recover_inconclusive_resource_classes(
                        prior, old_work, previous,
                        physical_host=measured_host if independent or not local else None).items():
                    entry = peaks.setdefault(kind, {})
                    for metric, value in measured.items():
                        entry[metric] = max(entry.get(metric, 0), value)
            known = {kind:dict(peak_rss_bytes=max(peaks.get(kind,{}).get('peak_rss_bytes',0),
                                                target.get(kind,{}).get('peak_rss_bytes',0)))
                     for kind in peaks.keys() | target.keys()}
            for kind, measured in _recover_completed_preparation_classes(prior,previous,profile,known,
                                                                         physical_host=measured_host).items():
                entry=peaks.setdefault(kind,{})
                for metric,value in measured.items():
                    entry[metric]=max(entry.get(metric,0),value)
            if not local:
                # An unconfirmed same-type bound of that host stays provisional.
                peaks = merge_resource_peaks(state.get('inherited_resource_peaks'), peaks)
            samples = _compatible_resource_classes(previous, profile, peaks, settings['provider_source']['commit'])
            for kind, sample in samples.items():
                if not local and merged.get(kind, {}).get('peak_rss_bytes'):
                    continue  # this host's own measurement takes precedence
                combined = dict(target.get(kind, {}))
                for metric, value in sample.items():
                    combined[metric] = max(combined.get(metric, 0), value)
                if combined != target.get(kind):
                    target[kind] = combined
                    inherited.add(kind)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue  # missing optional telemetry is never a start fence
    if inherited:
        provisional = {k:v for k,v in provisional.items() if not merged.get(k,{}).get('peak_rss_bytes')}
        try:
            work.mkdir(parents=True, exist_ok=True)
            atomic(path, dict(current, task_resource_peak_scope='SUCCESSFUL_TERMINAL_ONLY',
                              resource_host=host,task_resource_peaks=merged,
                              **({'resource_node_type':node} if node else {}),
                              **({'inherited_resource_peaks':provisional} if provisional else {}),
                              inherited_resource_classes=sorted(set(current.get('inherited_resource_classes', ())) | inherited)))
        except OSError:
            return 0
    return len(inherited)


def reuse_prior_leaves(executor,plan,settings,budgets,run):
    """Only exact fixed-plan, explicitly pinned-runtime leaves are reused.

    The new graph has not been frozen yet. No job/attempt or budget record
    is synthesized: the original accepted owner remains the provenance.
    """
    spectral_signals = settings.get('spectral_signals', False)
    if type(spectral_signals) is not bool:
        raise ValueError('spectral_signals must be a boolean')
    run=Path(run).resolve()
    # A lost graph in an existing invocation is not a new graph authorization.
    store=getattr(executor,'store',None)
    if store is not None:
        with store._connection() as db:
            if db.execute('SELECT 1 FROM jobs LIMIT 1').fetchone():
                return 0
    from trottertracks.rpe_hchain_preparation_validation import declared_preparation_openblas_core, saved_preparation_archive
    from trottertracks.rpe_preparation_worker import valid_openblas_core

    core = settings.get('openblas_coretype')
    if core is None:
        return 0
    declared = declared_preparation_openblas_core(plan, core, saved_preparation_archive(plan))
    if not valid_openblas_core(core, declared):
        return 0
    targets={}
    for stage in ('signal','compile','audit'):
        if not budgets.get(stage):
            continue
        for cell in planned_inputs(plan,stage).values():
            paths=plan['scope']['price_paths'] if stage!='signal' and cell['method']=='PR' else 1
            for index in range(paths):
                targets[(stage,cell['id'],index)]=cell
    if not targets:
        return 0
    stages = sorted({key[0] for key in targets})
    reused = 0
    rejected = Counter()
    skipped_unneeded_batches = 0
    staged = {}
    provenance = run/'distributed/HCHAIN_PREPARATION_REUSE.jsonl'
    stopped = getattr(executor, '_user_stop_requested', lambda: False)
    samples = getattr(executor, 'science_version_samples', None)
    current_fixed = None

    def predecessor_upgrade(prior):
        nonlocal current_fixed
        try:
            previous = _read(prior/'ROUND.json')['hchain']
            if previous['plan']['sha256'] == settings['plan']['sha256']:
                return None, {}
            if current_fixed is None:
                from trottertracks.rpe_hchain_scope import fixed_plan
                _, current_fixed = fixed_plan(settings)
            additions = validation.fixed_preparation_additions(previous, settings, current_fixed)
            if additions:
                return previous['plan']['sha256'], additions
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return None, {}

    def publish_staged(source_cache):
        nonlocal reused
        if not staged:
            return
        if stopped():
            staged.clear()
            return
        # Record every old owner durably before exposing any of these leaves.
        # Most price batches contain one leaf, so share the sync across them.
        try:
            provenance.parent.mkdir(parents=True, exist_ok=True)
            with provenance.open('a') as stream:
                for entry in staged.values():
                    stream.write(json.dumps(entry, separators=(',', ':'))+'\n')
                stream.flush()
                os.fsync(stream.fileno())
        except OSError:
            rejected['INVALID_OR_UNAVAILABLE_RECEIPT'] += len(staged)
            staged.clear()
            return
        for key, entry in staged.items():
            manifest = entry['artifacts']
            try:
                ordered = sorted(manifest, key=lambda name: (not name.endswith('.events.json.xz'), name))
                source_cache.materialize({name: manifest[name] for name in ordered}, run, immutable=True)
            except (OSError, ValueError):
                rejected['INVALID_OR_UNAVAILABLE_RECEIPT'] += 1
                continue
            targets.pop(key)
            reused += 1
        staged.clear()

    predecessors = [(Path(p).resolve(),False) for p in executor.prior_run_dirs]
    for reference in settings.get('pbs_preparation_predecessors', []):
        try:predecessors.append((ended_pbs_preparation_part(reference),True))
        except (OSError,ValueError,KeyError,TypeError):rejected['PBS_PREDECESSOR_NOT_ENDED']+=1
    for prior, terminal_pbs in predecessors:
        if not targets:
            break
        if prior==run or (not terminal_pbs and not _positive_end(prior)):
            rejected['PREDECESSOR_NOT_ENDED']+=1;continue
        db=ledger_path(prior, write=False); root=prior/'distributed/artifacts'
        if not db.is_file() or not root.is_dir():
            rejected['PREDECESSOR_QUEUE_OR_CAS_MISSING']+=1;continue
        wal=Path(str(db)+'-wal')
        if not terminal_pbs and wal.is_file() and wal.stat().st_size:
            rejected['LIVE_WAL']+=1;continue  # immutable SQLite must not ignore committed WAL rows
        old=ArtifactCache(root)
        compatible_sha, additions = predecessor_upgrade(prior)
        last_packet_sha = None
        packet = None
        for record in _accepted_rows(db, stages, terminal_pbs=terminal_pbs):
            if stopped():
                return reused
            if not targets:
                break
            try:
                row=dict(record)
                request=row['request']=json.loads(row['request'])
                prep=request['preparation'];stage=prep['stage']
                command=prep['command']
                batch=json.loads(command[command.index('--targets')+1])
                # The ledger already names the requested targets. Open the
                # old plan and receipts only if this batch may fill a gap.
                keys = {(stage, cell_id, index) for cell_id, index in batch}
                needed = keys.intersection(targets)
                if not needed:
                    skipped_unneeded_batches += 1
                    continue
                legacy_spectral = stage == 'signal' and 'signal_backend' not in plan and spectral_signals
                if ('--spectral-signals' in command) != legacy_spectral:
                    rejected['SPECTRAL_SIGNALS_DIFFERS']+=1;continue
                fixed_sha = json.loads(row['contract'])['evaluation'].get('fixed_plan_sha256')
                upgrade = compatible_sha is not None and fixed_sha == compatible_sha
                if (digest(request)!=row['request_sha256'] or
                        (fixed_sha != settings['plan']['sha256'] and not upgrade) or
                        prep['source']!=settings['provider_source'] or
                        prep['required_paths']!={'hchain_assets':settings['assets']} or
                        prep['runtime_requirements'].get('openblas_coretype')!=core):
                    rejected['FIXED_INPUT_OR_CORE_DIFFERS']+=1;continue
                if needed.intersection(staged):
                    publish_staged(old)  # Keep the earlier donor's priority or try this one if it failed.
                    if not needed.intersection(targets):
                        skipped_unneeded_batches += 1
                        continue
                packet_sha=prep['inputs']['PLAN.json']
                if packet is None or packet_sha != last_packet_sha:
                    try:
                        packet = json.loads(old.read_verified_bytes(packet_sha))
                    except FileNotFoundError:
                        rejected['PACKET_MISSING'] += 1
                        continue
                    last_packet_sha = packet_sha
                if not _matching_packet(packet, plan, preparation_additions=additions if upgrade else {}):
                    rejected['PACKET_DIFFERS'] += 1
                    continue
                matching=[];present=False
                for cell,index,name in leaves(packet,stage,batch):
                    key=(stage,cell['id'],index)
                    if targets.get(key)==cell:
                        if (run/name).exists():present=True
                        else:matching.append((key,cell,name))
                if not matching:
                    rejected['TARGET_ALREADY_PRESENT' if present else 'PACKET_TARGET_DIFFERS']+=1;continue
                expected=preparation_request(packet,packet_sha,stage,batch,source=settings['provider_source'],
                    assets=settings['assets'],spectral_signals=spectral_signals,
                    openblas_coretype=core)['preparation']
                if prep.get('input_hashes', []) != expected.get('input_hashes', []):
                    rejected['FIXED_GIT_INPUTS_DIFFER'] += 1
                    continue
                adapter_files = expected.get('required_adapter_files', {})
                prior_adapter_files = prep.get('required_adapter_files', {})
                signal_files = (SIGNAL_ENGINE_FILE, EARLY_SIGNAL_STARTUP_FILE, SIGNAL_PRIMITIVES_FILE)
                if stage == 'signal' and 'src/trottertracks/rpe_h4_raw_inputs.py' in adapter_files:
                    signal_files += H4_SIGNAL_ADAPTER_FILES
                if any(name in adapter_files and not _signal_adapter_matches(
                        name, prior_adapter_files.get(name), adapter_files[name]) for name in signal_files):
                    rejected['SIGNAL_ADAPTER_DIFFERS'] += 1
                    continue
                cross_version = stage == 'signal' and any(
                    prior_adapter_files.get(name) != adapter_files[name] for name in signal_files if name in adapter_files)
                if cross_version and stage in getattr(store, 'preparation_exact_stages', ()):
                    rejected['SCIENTIFIC_SAMPLE_DISABLED_STAGE'] += 1
                    continue
                # These additional imports are metadata/readiness probes,
                # not changes in the fixed provider or scientific command.
                old_runtime=dict(prep['runtime_requirements']);new_runtime=dict(expected['runtime_requirements'])
                old_imports=old_runtime.get('imports',[]);new_imports=new_runtime.get('imports',[])
                if (old_imports in ([],['numpy'],['numpy','scipy.linalg'])
                        and new_imports in (['numpy','scipy.linalg'],
                                            ['matplotlib.pyplot','openfermionpyscf'],
                                            ['matplotlib.pyplot','openfermionpyscf','numpy','scipy.linalg'])
                        and set(old_imports)<=set(new_imports)):
                    old_runtime['imports']=new_runtime['imports']
                if old_runtime!=new_runtime or prep['command']!=expected['command']:
                    rejected['RUNTIME_OR_COMMAND_DIFFERS']+=1;continue
                process,outcome,receipt=_completion(prior,row)
                failed = outcome.get('status') == 'PREPARATION_FAILED'
                if outcome.get('status') != 'PREPARATION_COMPLETE' and not (failed and stage == 'signal'):
                    rejected['OUTCOME_NOT_COMPLETE']+=1;continue
                row['eligibility'] = json.loads(row['eligibility'])
                artifacts = preparation_result_manifest(row, process, outcome)
                runtime=receipt['runtime'];environment=receipt['numerical_environment']
                adapter_code, provider_code = process.get('returncode'), receipt.get('returncode')
                if (type(provider_code) is not int or (provider_code <= 0 if failed else provider_code != 0)
                        or receipt.get('signal') is not None or
                        receipt['source']!=prep['source'] or runtime.get('openblas_coretype')!=core or
                        runtime['packages']!=prep['runtime_requirements']['packages'] or
                        environment.get('OPENBLAS_CORETYPE')!=core or
                        any(environment.get(k)!='1' for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'))):
                    rejected['RECEIPT_RUNTIME_DIFFERS']+=1;continue
                if failed:
                    if type(adapter_code) is not int or adapter_code <= 0 or process.get('signal') is not None:
                        rejected['OUTCOME_NOT_COMPLETE'] += 1
                        continue
                    partial_result = partial_signal_outputs(old, packet, prep, outcome, receipt=receipt)
                    if partial_result is None:
                        rejected['OUTCOME_NOT_COMPLETE'] += 1
                        continue
                    _, _, completed = partial_result
                    matching = [leaf for leaf in matching if leaf[2] in completed]
                elif set(artifacts)!=set(prep['outputs']):
                    rejected['OUTPUT_MANIFEST_DIFFERS']+=1;continue
                for key,cell,name in matching:
                    manifest = {name: artifacts[name]}
                    sidecar = None
                    if stage != 'signal' and cell.get('R_outer'):
                        sidecar = str(Path(name).with_suffix('.events.json.xz'))
                        manifest[sidecar] = artifacts[sidecar]
                    try:
                        # Parse the exact bytes verified against the original manifest.
                        value = json.loads(old.read_verified_bytes(manifest[name]))
                    except FileNotFoundError:
                        rejected['INVALID_OR_UNAVAILABLE_RECEIPT'] += 1
                        continue
                    # Count each exact-identity mismatch by its first differing field.
                    expected_fields=[('owner',plan['owner']),('candidate',cell)]
                    if stage!='signal':
                        expected_fields+=[('index',key[2]),('cohort',plan.get('price_cohort','H6_SCOPE_'+plan['owner'])),
                                          ('compiler',plan['compiler'])]
                    differs=next((field for field,expected in expected_fields if value.get(field)!=expected),None)
                    if differs is not None:
                        rejected['LEAF_'+differs.upper()+'_DIFFERS']+=1;continue
                    if validation.enabled(plan):
                        try:
                            if stage == 'signal':
                                validate_prepared_signal(value, cell)
                            else:
                                validation.price_counts(plan, cell, value, key[2])
                        except (KeyError, TypeError, ValueError):
                            rejected['INVALID_OR_UNAVAILABLE_RECEIPT'] += 1
                            continue
                    if sidecar is not None:
                        event=value.get('events',{})
                        if (event.get('sha256')!=manifest[sidecar] or event.get('file')!=Path(sidecar).name
                                or old.missing([manifest[sidecar]])
                                or event.get('size_bytes')!=old.path(manifest[sidecar]).stat().st_size):
                            rejected['LEAF_EVENTS_DIFFERS']+=1;continue
                    staged[key] = dict(stage=key[0], cell=key[1], index=key[2], prior_run=str(prior),
                                       job_id=row['job_id'], attempt_id=row['attempt_id'],
                                       request_sha256=row['request_sha256'], completion_sha256=row['completion_sha256'],
                                       artifacts=manifest)
                if (samples is not None and cross_version and not failed
                        and any(staged.get(key, {}).get('job_id') == row['job_id'] for key,_,_ in matching)):
                    try:
                        samples.register_import(prior, row, artifacts)
                    except (OSError, ValueError, KeyError, TypeError):
                        rejected['SCIENTIFIC_SAMPLE_UNAVAILABLE'] += 1
                if len(staged) >= 64:
                    publish_staged(old)
            except (OSError,ValueError,KeyError,TypeError,IndexError,AttributeError,sqlite3.Error):
                rejected['INVALID_OR_UNAVAILABLE_RECEIPT']+=1;continue
        publish_staged(old)
    if (reused or rejected or skipped_unneeded_batches) and (log := getattr(executor, 'log', None)):
        log(event='PREPARATION_LEAF_REUSE_SUMMARY', reused=reused, rejected=dict(rejected),
            skipped_unneeded_batches=skipped_unneeded_batches)
    return reused
