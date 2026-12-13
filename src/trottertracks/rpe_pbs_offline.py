"""Partition a fixed search and reconcile the PBS allocation's local work."""
from collections import Counter, defaultdict
from concurrent.futures import Future
from contextlib import closing, contextmanager
from copy import deepcopy
from functools import lru_cache
import os
import fcntl
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
import shutil
import signal
import sqlite3
import subprocess
import threading
import time

from .rpe_pbs_paths import offline_controller_command, offline_controller_release, uses_fixed_h2_shot_grid
from .rpe_q3_worker import atomic, digest, read
from .rpe_pbs_ledger import QUEUE_NAME, LedgerLocationBusy, LedgerUnavailable, ledger_path, read_ledger_location
from .rpe_saved_report import (read_method_checkpoint, report_revision, report_sha256, resume_checkpoint, saved_report_methods, saved_report_path,
                                write_methods_sidecar)


BLOCK_REPORT_FORMAT = 2
# The same compact report, saved as Zstandard for the central controller to
# expand after transfer. Only allocations whose controller and gateway both
# support it are told so (`pbs.compressed_block_reports` in their profile).
COMPRESSED_BLOCK_REPORT = 'ROUND_RESULT.json.zst'
COMPRESSED_BLOCK_REPORT_FORMAT = 3
BLOCK_REPORT_ZSTD_LEVEL = 3
PARTITION_REPORT_FORMAT = 2


def compressed_block_reports(profile):
    return ((profile.get('pbs') or {}).get('compressed_block_reports') is True
            and shutil.which('zstd') is not None)


def write_compressed_report(path, value):
    """Write the bytes `atomic` would write, Zstandard-compressed and checked, to a new file."""
    import io

    path = Path(path)
    with path.open('xb') as output:
        process = subprocess.Popen(['zstd', '-q', f'-{BLOCK_REPORT_ZSTD_LEVEL}', '--check', '-c'],
                                   stdin=subprocess.PIPE, stdout=output)
        try:
            with io.TextIOWrapper(process.stdin, encoding='utf-8') as stream:
                json.dump(value, stream, default=str, allow_nan=False)
                stream.write('\n')
        finally:
            if process.wait(timeout=3600) != 0:
                raise ValueError('Cannot compress PBS block report '+str(path))
        output.flush()
        os.fsync(output.fileno())
    subprocess.run(['zstd', '-qt', '--', str(path)], check=True, timeout=3600)


def expand_compressed_report(source, target):
    """Expand a received compressed block report to `target`, replacing it atomically."""
    target = Path(target)
    temporary = target.with_name('.'+target.name+'.expand')
    try:
        with temporary.open('wb') as output:
            subprocess.run(['zstd', '-qdc', '--', str(source)], stdout=output, check=True, timeout=3600)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def delta_export_enabled(plan):
    return (plan.get('round', {}).get('executor', {}).get('distributed') or {}).get('offline_export_delta') is True


def manifest_revision(records):
    return max(len(records), max((r.get('export_revision', 0) for r in records.values()), default=0))


def export_count(directory):
    legacy = Path(directory)/'RESULTS.json'
    if legacy.is_file():
        return manifest_revision(read(legacy))
    index = Path(directory)/'RESULTS.sqlite3'
    if index.is_file():
        with closing(sqlite3.connect(index.resolve().as_uri()+('?mode=rw' if index.with_name(index.name+'-journal').exists() else '?mode=ro'), uri=True, timeout=10)) as db:
            return db.execute('SELECT COALESCE(MAX(seq),0) FROM results').fetchone()[0]
    return 0


def open_delta_export(directory):
    index = Path(directory)/'RESULTS.sqlite3'
    index.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(index, timeout=10)
    try:
        db.execute('CREATE TABLE IF NOT EXISTS results (seq INTEGER PRIMARY KEY, '
                   'key TEXT NOT NULL UNIQUE, record TEXT NOT NULL)')
        db.commit()
        return db
    except BaseException:
        db.close()
        raise


@lru_cache(maxsize=4)
def _export_manifest_snapshot(raw):
    # Metadata timestamps are not a content identity: in-place same-size
    # writes may share even nanosecond stat fields on a shared filesystem.
    # Reuse parsing only for the actual bytes, not the previous file stat.
    return json.loads(raw)


_export_reads = {}
_export_reads_lock = threading.Lock()
_MISSING_EXPORT_MANIFEST = object()


def _read_export_manifest(manifest):
    def identity(value):
        return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns

    with _export_reads_lock:
        pending = _export_reads.get(manifest)
        if pending is None:
            pending = _export_reads[manifest] = Future()
            reader = True
        else:
            reader = False
    if not reader:
        return pending.result()

    try:
        try:
            info = manifest.stat()
        except FileNotFoundError:
            info = None
        finally:
            # Seal the group before opening the file. A later lookup must
            # open the path itself even if NFS reports the old attributes.
            with _export_reads_lock:
                del _export_reads[manifest]
        if info is None:
            records = _MISSING_EXPORT_MANIFEST
        else:
            with manifest.open('rb') as stream:
                opened = os.fstat(stream.fileno())
                raw = stream.read()
                after = os.fstat(stream.fileno())
            records = None
            if identity(info) == identity(opened) == identity(after) == identity(manifest.stat()):
                records = _export_manifest_snapshot(raw)
    except BaseException as error:
        pending.set_exception(error)
        raise
    pending.set_result(records)
    return records


def independent_q3_export_records(jobs, *, snapshots=None):
    """Read owner records for an explicit set of jobs in one snapshot per export.

    `snapshots` lets one history lookup reuse the full-manifest snapshot it
    already read for its earlier batches. A job absent from that snapshot is
    left to the caller's fresh individual read.
    """
    grouped = defaultdict(dict)
    for path in jobs:
        job = Path(path)
        if job.parent.parent.name == 'jobs':
            grouped[job.parents[2]][f'{job.parent.name}/{job.name}'] = job
    found = {}
    # Freeze the requested keys before any open. A subsequent call still
    # reads its own snapshot, even when the stat fields match.
    for root, requested in grouped.items():
        try:
            if snapshots is not None and root in snapshots:
                records = snapshots[root]
            else:
                records = _read_export_manifest(root/'RESULTS.json')
                if snapshots is not None and isinstance(records, dict):
                    snapshots[root] = records
            if records is _MISSING_EXPORT_MANIFEST:
                index = root/'RESULTS.sqlite3'
                if not index.is_file():
                    continue
                with closing(sqlite3.connect(index.as_uri()+'?mode=ro', uri=True, timeout=1)) as db:
                    rows = db.execute('SELECT key,record FROM results WHERE key IN (SELECT value FROM json_each(?))',
                                      (json.dumps(list(requested)),)).fetchall()
                for key, raw in rows:
                    try:
                        found[requested[key]] = json.loads(raw)
                    except (TypeError, ValueError):
                        continue
            elif isinstance(records, dict):
                found.update((path, records[key]) for key, path in requested.items() if key in records)
        except (OSError, ValueError, sqlite3.Error):
            continue
    return found


def independent_q3_export_record(job):
    """Read the committed owner record for an exported Q3 result."""
    job = Path(job)
    return independent_q3_export_records((job,)).get(job)


def queued_independent_q3_seconds(connection,policy,host,*,part=None):
    """Estimate positively ready local demand using the fixed PBS policy.

    Preparation inputs must already be available; this is advisory only and
    the child retains its normal exact claim and input verification.
    """
    from .rpe_pbs import task_estimate
    estimates=[]
    for method,kind,commit in connection.execute("""
        SELECT DISTINCT method,json_extract(request,'$.route.kind'),
               json_extract(request,'$.route.view_commit')
        FROM jobs WHERE state='QUEUED' AND method NOT LIKE 'PREPARATION:%'
          AND EXISTS (SELECT 1 FROM json_each(eligibility,'$.eligible_host_ids') WHERE value='local')
    """):
        estimate=task_estimate(dict(method=method,route={'kind':kind,'view_commit':commit}),policy,host)
        if type(estimate) in (int,float) and math.isfinite(estimate) and estimate>0:
            estimates.append(estimate)
    if part is not None:
        from .rpe_preparation_artifacts import ArtifactCache, preparation_dependency_manifest
        part=Path(part)
        cache=ArtifactCache(part/'distributed'/'artifacts')
        outcomes={}
        def outcome_for(predecessor):
            if predecessor not in outcomes:
                row=connection.execute('SELECT method,state FROM jobs WHERE job_id=?',(predecessor,)).fetchone()
                if row is None or row[1]!='ACCEPTED':raise ValueError('Dependency not accepted')
                outcome=read(part/'jobs'/row[0]/predecessor/'OUTCOME.json')
                if outcome.get('status')!='PREPARATION_COMPLETE':raise ValueError('Dependency did not complete')
                outcomes[predecessor]=outcome
            return outcomes[predecessor]
        for raw, in connection.execute("""
            SELECT request FROM jobs WHERE state='QUEUED' AND method LIKE 'PREPARATION:%'
              AND EXISTS (SELECT 1 FROM json_each(eligibility,'$.eligible_host_ids') WHERE value='local')
        """):
            try:
                request=json.loads(raw)
                prep=request['preparation']
                estimate=task_estimate(request,policy,host)
                if (type(estimate) not in (int,float) or not math.isfinite(estimate)
                        or estimate<=max(estimates,default=0)):
                    continue
                for predecessor in prep.get('dependencies',[]):outcome_for(predecessor)
                manifest=preparation_dependency_manifest(request,outcome_for)
                if cache.available(manifest.values()):estimates.append(estimate)
            except (KeyError,ValueError,TypeError,OSError):
                continue
    return max(estimates,default=0)


def partition_contact_valid(plan,contact,*,now=None):
    """New opt-in plans may start a block only during fresh central contact."""
    settings=plan['settings']
    if settings.get('partition_start_requires_contact') is not True:return True
    lease=settings.get('partition_contact_seconds',30)
    if type(lease) is not int or lease<=0:raise ValueError('Invalid partition contact window')
    if settings.get('partition_contact_protocol',1)==2:
        observed=contact.get('observed_monotonic') if isinstance(contact,dict) else None
        age=(time.monotonic() if now is None else now)-observed if type(observed) in (int,float) else float('inf')
    else:
        age=(time.time() if now is None else now)-contact if type(contact) in (int,float) else float('inf')
    return math.isfinite(age) and 0<=age<lease


def partition_plan_sha(plan):
    return hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def partition_handoff_record(plan,unit):
    members=unit.get('members',[unit['id']])
    return dict(schema='RPE_PARTITION_HANDOFF_V1',run_id=plan['run_id'],plan_sha256=partition_plan_sha(plan),
                unit=unit['id'],members=members,owner='central',new_claims=0)


def partition_handed_off(plan,unit,path):
    marker=Path(path)/'CENTRAL_HANDOFF.json'
    if not marker.is_file():return False
    if plan['settings'].get('partition_handoff') is not True or marker.is_symlink():
        raise ValueError('Partition handoff was not selected in the fixed plan')
    if read(marker)!=partition_handoff_record(plan,unit):raise ValueError('Partition handoff identity differs')
    return True


def local_handoff_scope(plan,receipt):
    """Prepare exact local child scope from a positive remote fence; no launch.

    The parent plan and its existing queue remain immutable. This retains the
    original per-block budget and prior-charge allocation, rather than adding
    another copy of the parent's budget.
    """
    if not independent_plan(plan) or plan['settings'].get('partition_handoff') is not True:
        raise ValueError('Partition handoff is not selected')
    units=[unit for unit in pbs_units(plan) if unit['id']==receipt.get('unit')]
    if len(units)!=1 or receipt!=partition_handoff_record(plan,units[0]):raise ValueError('Partition handoff identity differs')
    spec=restrict_round(plan,unit_members(plan,units[0]))
    distributed=spec['executor'].get('distributed') or {}
    local=distributed.get('local_worker')
    if not local:raise ValueError('No fixed RomuTail local worker in the original plan')
    # The local host's Q3 adapter writes the gzip proof format (no zstd tool is required there).
    for key in ('pbs','pbs_pinned_settings','relay','pbs_offline_plan','legacy_relay_command','hchain_zstd_proof',
                'hchain_hexz_proof'):
        distributed.pop(key,None)
    distributed['execution_hosts']=[local['host_id']]
    if 'preparation_profiles' in distributed:
        distributed['preparation_profiles']={host:profile for host,profile in distributed['preparation_profiles'].items() if host==local['host_id']}
    for field in ('preparation_provider_hosts','preparation_request_hosts'):
        if field in distributed:distributed[field]={key:[host for host in hosts if host==local['host_id']] for key,hosts in distributed[field].items()}
    if spec.get('hchain'):
        spec['hchain']['pbs_nodes']=0;spec['hchain'].pop('pbs_offline_search',None)
        # A local child is read by local tools that expect the ordinary report.
        spec['hchain'].pop('compressed_round_reports',None)
    spec['round_id']=str(spec['round_id'])+'-romutail-handoff-'+receipt['unit']
    # Adoption/start of this child is separately scoped by the normal entry.
    spec['science_approved']=False
    return deepcopy(plan['problem']),spec


def register_local_handoff_completion(plan,directory):
    """Adopt only an exact, normally finished local child; never run a leaf."""
    from contextlib import closing
    directory=Path(directory).resolve();receipt=read(directory/'HANDOFF.json')
    problem,spec=local_handoff_scope(plan,receipt)
    if read(directory/'PROBLEM.json')!=problem or read(directory/'ROUND.json')!=spec:
        raise ValueError('Prepared local handoff documents differ')
    child=directory/'child-run'
    if child.resolve()!=child:raise ValueError('Local handoff child directory differs')
    running_spec=dict(spec,science_approved=True)
    if read(child/'PROBLEM.json')!=problem or read(child/'ROUND.json')!=running_spec:
        raise ValueError('Local child has a different fixed scope')
    termination=read(child/'SEARCH_TERMINATION.json')
    if termination.get('reason') not in ('REQUESTED_WIDTH_RULE_EXHAUSTED','Q3_BUDGET_EXHAUSTED','EXPLICIT_STEP_LIMIT','HCHAIN_SCOPE_COMPLETE','COMPLETE_WITHIN_SELECTED_CASES','HCHAIN_INPUTS_EXHAUSTED'):
        raise ValueError('Local child has no normal terminal scope')
    if (child/'STOP_REQUESTED.json').exists():raise ValueError('Local child has a STOP requiring review')
    report=read(child/'ROUND_RESULT.json')
    if set(report.get('methods',{}))!=set(spec['methods']):raise ValueError('Local child report methods differ')
    if spec.get('hchain') and report.get('scope_owner')!=plan['hchain_preparation']['owner']:
        raise ValueError('Local child H-chain binding differs')
    hchain_case_ids = None
    if spec.get('hchain'):
        hchain_case_ids = set(spec['hchain']['case_ids'])
        if spec['hchain'].get('adaptive_kappa') is True:
            from .rpe_hchain_scope import fixed_plan, provider_root
            from .rpe_hchain_adaptive_scope import AdaptiveCases
            from run_rpe_hchain_round import load_provider
            _, fixed = fixed_plan(spec['hchain'])
            _, mapper = load_provider(provider_root(spec['hchain']), fixed.get('provider_contract'))
            seed = [c for c in fixed['cases'] if c['id'] in hchain_case_ids]
            adaptive = AdaptiveCases(fixed, seed, mapper, child/'ADAPTIVE_CASES.json',
                                     spec['hchain']['plan']['sha256'], preserve_seed=bool(spec['hchain'].get('legacy')))
            if set(report.get('adaptive_case_ids', [])) != {c['id'] for wave in adaptive.waves for c in wave}:
                raise ValueError('Local child adaptive case report differs from its fixed family state')
            hchain_case_ids.update(c['id'] for c in adaptive.physical_cases)
    database=ledger_path(child, write=False)
    if not database.is_file():raise ValueError('Local child has no durable queue')
    caps=dict(spec['max_new_q3_per_method'])
    caps.update({'PREPARATION:'+stage:cap for stage,cap in spec['executor']['distributed'].get('preparation',{}).get('budgets',{}).items()})
    counts=Counter();accepted_ids=[]
    with closing(sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        db.row_factory=sqlite3.Row;db.execute('BEGIN')
        for row in db.execute('SELECT job_id,method,state,host_id,attempt_id,request,request_sha256,completion_sha256,detail FROM jobs'):
            method=row['method'];job=row['job_id']
            if method not in caps or Path(job).name!=job:raise ValueError('Local child job outside fixed scope')
            if row['state']=='CANCELLED' and not row['attempt_id']:continue
            if (row['state']!='ACCEPTED' or not row['attempt_id'] or Path(row['attempt_id']).name!=row['attempt_id']
                    or not row['completion_sha256'] or len(row['completion_sha256'])!=64):
                raise ValueError('Local child still has unconfirmed ownership')
            job_dir=child/'jobs'/method/job
            request=read(job_dir/'REQUEST.json');outcome=read(job_dir/'OUTCOME.json');returned=read(job_dir/'PROCESS_RETURN.json')
            if (request.get('request_id')!=job or request!=json.loads(row['request']) or digest(request)!=row['request_sha256']
                    or outcome.get('request_id')!=job or returned.get('signal') is not None):
                raise ValueError('Local child receipt identity differs')
            failed_preparation = (spec.get('hchain') and method.startswith('PREPARATION:')
                                  and termination.get('reason') == 'HCHAIN_INPUTS_EXHAUSTED'
                                  and outcome.get('status') == 'PREPARATION_FAILED'
                                  and returned.get('returncode') == 2)
            if returned.get('returncode') != 0 and not failed_preparation:
                raise ValueError('Local child receipt identity differs')
            if hchain_case_ids is not None and not method.startswith('PREPARATION:') and request.get('configuration_id') not in hchain_case_ids:
                raise ValueError('Local child H-chain case outside transferred unit')
            # Use the normal controller's accepted transfer rather than a report
            # alone. Prior-partition imports require separate provenance review.
            if json.loads(row['detail']).get('prior_partition_reuse') is True:
                raise ValueError('Local child prior-partition evidence requires reconciliation')
            if row['host_id']!=spec['executor']['distributed']['local_worker']['host_id']:
                raise ValueError('Local child receipt has a different worker owner')
            stage=child/'distributed'/'transfers'/job/row['attempt_id']
            for name in ('OUTCOME.json','PROCESS_RETURN.json'):
                if not (stage/name).is_file() or not (stage/name).samefile(job_dir/name):
                    raise ValueError('Local child accepted transfer is not published')
            counts[method]+=1;accepted_ids.append(job)
        from .rpe_q3_store import JobStore
        for method in counts:
            counts[method]+=JobStore._retry_charges(db,method)
        if any(cap not in (None,'UNLIMITED') and counts[method]>cap for method,cap in caps.items()):
            raise ValueError('Local child exceeds transferred budget')
    # A second locally executed owner is not a reusable partition import.
    # Check the parent and any sibling transferred child before publishing.
    other_queues=[path for path in directory.parent.glob('*/child-run/distributed/QUEUE.sqlite3') if path!=database]
    if directory.parent.name=='partition-handoffs' and directory.parent.parent.name=='pbs':
        other_queues.append(ledger_path(directory.parents[3], write=False))
    for other in other_queues:
        if not other.is_file():continue
        with closing(sqlite3.connect(other.resolve().as_uri()+'?mode=ro',uri=True)) as db:
            for start in range(0,len(accepted_ids),500):
                block=accepted_ids[start:start+500]
                placeholders=','.join('?' for _ in block)
                if db.execute(f"SELECT 1 FROM jobs WHERE state!='CANCELLED' AND job_id IN ({placeholders}) LIMIT 1",block).fetchone():
                    raise ValueError('Local child job has another local owner')
    files={name:report_sha256(child/name) for name in ('ROUND_RESULT.json','SEARCH_TERMINATION.json')}
    if (child/'SCOPE_MAP.json').is_file():files['SCOPE_MAP.json']=hashlib.sha256((child/'SCOPE_MAP.json').read_bytes()).hexdigest()
    completion=dict(handoff=receipt,termination=termination,child=str(child),files=files,counts=dict(counts))
    marker=directory/'LOCAL_COMPLETION.json'
    if marker.is_file() and read(marker)!=completion:raise ValueError('Existing local handoff completion differs')
    if not marker.is_file():atomic(marker,completion)
    return completion


def local_handoff_coverage(plan,directory,*,verified=None):
    """Read exact immutable local handoff view without treating a fence as done."""
    directory=Path(directory);result={}
    for unit in pbs_units(plan):
        path=directory/unit['id'];marker=path/'HANDOFF.json'
        if not marker.is_file():continue
        expected=partition_handoff_record(plan,unit)
        if read(marker)!=expected:raise ValueError('Saved partition handoff identity differs')
        row=dict(handoff=expected)
        complete=path/'LOCAL_COMPLETION.json'
        if complete.is_file():
            value=read(complete);child=path/'child-run'
            if value['handoff']!=expected or Path(value['child']).resolve()!=child.resolve():raise ValueError('Local handoff completion identity differs')
            for name,sha in value['files'].items():
                report=child/name
                def identity():
                    info=report.stat();return (info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns)
                before=identity()
                if verified is not None and verified.get(report)==(sha,before):continue
                if hashlib.sha256(report.read_bytes()).hexdigest()!=sha or identity()!=before:
                    raise ValueError('Local handoff report changed')
                if verified is not None:verified[report]=(sha,before)
            row.update(termination=value['termination'],local_child=str(child))
        result[unit['id']]=row
    return result


def sqlite_busy(error):
    # The PBS shared filesystem can briefly reject even a read-only snapshot.
    # Only retry contention; leave corruption and real SQL errors visible.
    message = str(error).lower()
    code = getattr(error, 'sqlite_errorcode', 0) or 0
    return (code & 255 in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_PROTOCOL)
            or 'locked' in message or 'busy' in message or message == 'locking protocol')


def publish_result_file(source, target):
    """Publish an immutable result, recovering an interrupted previous copy.

    Called under the existing export lock for independent blocks. The source
    remains intact; a temporary name is only a derived copy, never ownership.
    """
    temporary = target.with_name(target.name+'.tmp')
    temporary.unlink(missing_ok=True)
    if target.exists() and source.samefile(target):
        return
    try:
        try:
            os.link(source, temporary)
        except OSError:
            shutil.copyfile(source, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def fixed_case_selection(plan, spec):
    """Record the declared subset of the physical seed plan, before package splitting."""
    settings = spec['hchain']
    fixed = {case['id'] for case in plan['cases'] if case['method'] in spec['methods']}
    selected = set(settings.get('case_ids', fixed))
    exclusions = settings.get('case_exclusions', {})
    return dict(fixed_count=len(fixed), selected_count=len(selected),
                excluded={cid: exclusions.get(cid, {'reason': 'OUTSIDE_REQUESTED_CASE_IDS'})
                          for cid in sorted(fixed - selected)})


def partition_round(round_spec, problem=None, *, independent=False):
    if independent and round_spec.get('hchain'):
        from .rpe_hchain_scope import fixed_plan

        _, plan = fixed_plan(round_spec['hchain'])
        cases = [case for case in plan['cases'] if case['method'] in round_spec['methods']]
        if 'case_ids' in round_spec['hchain']:
            ids = round_spec['hchain']['case_ids']
            wanted = set(ids)
            cases = [case for case in cases if case['id'] in wanted]
            if len(wanted) != len(ids) or wanted != {case['id'] for case in cases}:
                raise ValueError('H-chain partition differs from the fixed candidate scope')
        groups = {}
        for case in cases:
            width = case['width_over_h']
            value = Fraction(width['numerator'], width['denominator']) if isinstance(width, dict) else Fraction(str(width))
            groups.setdefault((case['method'], value), []).append(case['id'])
        parts = []
        for (method, width), ids in groups.items():
            value = dict(numerator=width.numerator, denominator=width.denominator)
            boundary = dict(method=method, axis='width_over_h', value=value, width=value)
            parts.append(dict(boundary, id=digest(boundary)[:20], case_ids=ids))
        return parts
    widths = round_spec.get('search_overrides', {}).get('requested_widths') or (
        (problem or {}).get('search', {}).get('requested_widths') or {})
    parts = []
    for method in round_spec['methods']:
        values = widths.get(method) or [None]
        axis = 'width'
        base = dict((problem or {}).get('methods', {}).get(method, {}),
                    **round_spec.get('method_overrides', {}).get(method, {}))
        if independent and base.get('configuration_ids'):
            values = [None]
        if independent and len(values) == 1 and not base.get('configuration_ids'):
            # Split a single-width scope only along an already declared axis.
            # Never invent additional physical parameters or configuration IDs.
            for key in (('L_D_values',) if method.startswith('PR_')
                        else (() if base.get('configuration_ids') else ('delta_over_h_values', 'p_values'))):
                if isinstance(base.get(key), list) and len(base[key]) > 1:
                    axis, values = key, base[key]
                    break
        seen = set()
        for value in values:
            if independent:
                from .rpe_kappa_schedule import _frac
                canonical = str(_frac(value)) if axis == 'width' and value is not None else digest(value)
                if canonical in seen:
                    continue
                seen.add(canonical)
                boundary = dict(method=method, axis=axis, value=value,
                                width=value if axis == 'width' else None)
            else:
                boundary = dict(method=method, width=value)
            parts.append(dict(boundary, id=digest(boundary)[:20]))
    return parts


def divide_budget(value, blocks, *, weights=None, minimum_positive=False):
    if value == 'UNLIMITED':
        return {block['id']: value for block in blocks}
    if type(value) is not int or value < 0:
        raise ValueError('Invalid fixed search budget')
    count = len(blocks)
    if weights is not None:
        sizes = [weights.get(block['id'], 0) for block in blocks]
        if any(type(n) is not int or n < 0 for n in sizes):
            raise ValueError('Invalid preparation leaf weights')
        total = sum(sizes)
        if total:
            if minimum_positive and value < sum(n>0 for n in sizes):
                raise ValueError('Preparation budget cannot cover every nonempty partition')
            base=[int(n>0) for n in sizes] if minimum_positive else [0]*count
            remaining=value-sum(base)
            shares = [Fraction(remaining*n,total) for n in sizes]
            caps = [int(share) for share in shares]
            for i in sorted(range(count), key=lambda i: -(shares[i]-caps[i]))[:remaining-sum(caps)]:
                caps[i] += 1
            return {block['id']:cap+floor for block,cap,floor in zip(blocks,caps,base)}
    return {block['id']: value//count + (i < value%count) for i, block in enumerate(blocks)}


def hchain_preparation_weights(plan, parts, batch_sizes=None):
    """Count fixed preparation leaves by width block, including shared price probes."""
    stages = {stage:{} for stage in ('signal','compile','audit')}
    cases = {case['id']:case for case in plan['cases']}
    def group(cell, step=None):
        raw = cell['actual_step'] if step is None else step
        step = Fraction(raw['numerator'],raw['denominator']) if isinstance(raw,dict) else Fraction(raw)
        return cell['method'],cell['formula'],cell['prefix'],step,cell['K']
    def paths(cell):
        return plan['scope']['price_paths'] if cell['method'] == 'PR' else 1
    for part in parts:
        cid = part['id']
        cells = {cell['id']:cell for case_id in part['case_ids'] for cell in cases[case_id]['rounds']}
        stages['signal'][cid] = len(cells)
        if not plan.get('designs'):
            stages['compile'][cid] = stages['audit'][cid] = 0
            continue
        # The same dependency identity as the fixed provider's select_cases:
        # direct designs include selected physical cells; fitted designs share
        # all calibration anchors and their holdout inside this block.
        used = {group(cell) for cell in cells.values()}
        anchors, holdouts = {}, {}
        for design in plan['designs']:
            first = next(iter(design['anchors']), design.get('reference'))
            if first is None or group(first, design['target_step']) not in used:
                continue
            anchors.update((cell['id'],cell) for cell in design['anchors']
                if design['mode'] != 'DIRECT' or cell['id'] in cells)
            if design.get('holdout') is not None:
                cell = design['holdout']; holdouts[cell['id']] = cell
        stages['compile'][cid] = sum(paths(cell) for cell in anchors.values())
        stages['audit'][cid] = sum(paths(cell) for key,cell in holdouts.items() if key not in anchors)
    if batch_sizes is not None:
        for stage, weights in stages.items():
            size=batch_sizes.get(stage,1)
            if type(size) is not int or size<1:raise ValueError('Invalid preparation batch size')
            for part, leaves in weights.items():weights[part]=(leaves+size-1)//size
    return stages


def exact_hchain_preparation_weights(plan, parts, settings, budgets, run, provider, worker):
    """Count the same fixed stage batches that independent child rounds enqueue.

    Shared anchors are counted once per actual independent child, rather than
    pretending a different child owns its inputs. No leaf is executed here.
    """
    from run_rpe_hchain_round import batches
    stages={stage:{} for stage in ('signal','compile','audit')}
    by_id={case['id']:case for case in plan['cases']}
    for part in parts:
        selected=provider.select_cases(plan,[by_id[cid] for cid in part['case_ids']])
        counts=Counter(batch[0][0] for batch in batches(selected,run/'independent-search'/'parts'/part['id'],
                        worker,settings['batch_sizes'],budgets))
        for stage in stages:stages[stage][part['id']]=counts[stage]
    return stages


def bind_file_assignment_parent(run, spec, pbs):
    """Anchor child coverage checks to the named predecessor, even with empty input lists."""
    from .rpe_q3_worker import safe_id
    from .rpe_hchain_preparation_validation import compatible_fixed_plan
    handoff = pbs.get('managed_run_handoff') or {}
    continuation = spec.get('continuation') or {}
    parent_id = continuation.get('parent_run_id') or handoff.get('parent_run_id')
    if not parent_id:
        return
    parent = Path(continuation.get('parent_directory') or run.parent/safe_id(parent_id)).resolve()
    if parent == run.resolve() or parent.name != parent_id:
        raise ValueError('PBS continuation parent identity differs')
    launch = read(parent/'LAUNCH.json')
    if launch.get('mode') != 'PBS_FILE_ASSIGNMENT':
        return
    old_plan = read(parent/'PBS_PARTITION_PLAN.json')
    previous = old_plan['round'].get('hchain') or {}
    settings = spec['hchain']
    if not compatible_fixed_plan(previous, settings):
        return  # Only the physical reservation is reusable across scientific plans.
    inventory = read(parent/'PBS_FILE_ASSIGNMENT_RECOVERY.json')
    root = Path(read(parent/'distributed/pbs/SETTINGS.json')['remote_root'])
    if inventory['status'] != 'PASS' or inventory['namespace'] != root.name or not root.is_absolute():
        raise ValueError('Missing settled PBS continuation parent')
    packages = {unit['id'] for unit in old_plan['packages']}
    if 'sessions' in inventory:
        sessions = inventory['sessions'].values()
        selected = set(launch['sessions'].values()) if 'sessions' in launch else {launch['token']}
        if set(inventory['packages']) != packages or inventory['plan_sha256'] != digest(old_plan):
            raise ValueError('PBS continuation parent inventory differs from its plan')
    else:
        sessions, selected = [inventory], {launch['token']}
        if packages != {inventory['package']}:
            raise ValueError('PBS continuation parent package differs')
    if {row['session'] for row in sessions} != selected:
        raise ValueError('PBS continuation parent sessions differ')
    started = {str(root/'allocations'/safe_id(row['session'])): row['session_start']['job_id']
               for row in sessions if row.get('session_start')}
    explicit = settings.get('pbs_continuation_parent')
    if explicit is not None:
        if (explicit['session_directory'] not in started or started[explicit['session_directory']] != explicit['pbs_job']
                or explicit['package'] not in packages):
            raise ValueError('Explicit PBS continuation parent differs from the named RUN')
    elif started:
        session = min(started)
        settings['pbs_continuation_parent'] = dict(session_directory=session, pbs_job=started[session],
                                                   package=min(packages))
    elif (any(not r.get('unstarted') for r in inventory.get('packages', {}).values()) or
          any(previous.get(key) for key in ('pbs_continuation_parent', 'pbs_q3_predecessors', 'pbs_preparation_predecessors'))):
        raise ValueError('PBS continuation parent has history but no started session')


def prepare_plan(run, settings, *, round_spec=None):
    scope, problem = (read(run/name) for name in ('APPLIED_SCOPE.json', 'PROBLEM.json'))
    round_spec = deepcopy(round_spec if round_spec is not None else read(run/'ROUND.json'))
    if round_spec.get('science_approved') is not True:
        raise ValueError('PBS continuation requires the fixed normal search scope')
    for name in ('code_root', 'interpreter'):
        if not Path(settings[name]).is_absolute():
            raise ValueError('PBS continuation requires fixed absolute runtime paths')
    if any(not Path(path).is_absolute() for path in settings.get('input_repositories', ())):
        raise ValueError('PBS continuation requires absolute fixed input repository paths')
    setup = dict(settings)
    if not re_full_sha(setup['source']):
        raise ValueError('PBS continuation requires a fixed optimizer commit')
    budgets = round_spec['max_new_q3_per_method']
    prep = (round_spec['executor'].get('distributed') or {}).get('preparation', {}).get('budgets', {})
    if 'memory_bytes_per_task' in setup and (type(setup['memory_bytes_per_task']) is not int
                                           or setup['memory_bytes_per_task'] <= 0):
        raise ValueError('PBS continuation requires a positive task memory estimate')
    if {'max_steps_per_method', 'max_cycles'}.intersection(scope.get('scope', {}).get('stop', {})):
        return None  # These whole-run limits cannot be silently multiplied.
    independent = setup.get('mode') == 'independent'
    if setup.get('partition_start_requires_contact') is True:
        if not independent:raise ValueError('Partition contact leases require independent blocks')
        setup.setdefault('partition_contact_protocol',2)
        if setup['partition_contact_protocol'] not in (1,2):raise ValueError('Invalid partition contact protocol')
        partition_contact_valid({'settings':setup},None)
    if setup.get('partition_handoff') is True and setup.get('partition_start_requires_contact') is not True:
        raise ValueError('Partition handoff requires the fixed contact lease policy')
    if not independent and any(v not in ('UNLIMITED', 0) for v in (*budgets.values(), *prep.values())):
        return None
    parts = partition_round(round_spec, problem, independent=independent)
    if independent:
        hchain = bool(round_spec.get('hchain'))
        distributed = round_spec['executor'].get('distributed') or {}
        setup.setdefault('common_controller', distributed.get('pbs_common_controller', True))
        pbs_only = (hchain or setup.get('file_assignment_pbs_only') is True) and not distributed.get('local_worker') and not (
            (distributed.get('relay') or {}).get('workers'))
        if pbs_only and not hchain:
            setup.setdefault('node_q3_cpu_learning', True)
        if not parts or len(parts) < 2 and not pbs_only:
            return None  # No disjoint split; use the ordinary shared queue.
        pbs = distributed.get('pbs') or {}
        if hchain:
            bind_file_assignment_parent(run, round_spec, pbs)
        if hchain and not pbs.get('workers'):
            raise ValueError('Independent H-chain search requires PBS worker profiles')
        if hchain and pbs_only:
            setup.pop('node_q3_cpu_learning', None)
            for worker in pbs['workers']:
                profile = worker['profile']
                profile['q3_cpu_policy'] = dict(profile.get('q3_cpu_policy') or {}, independent_auto=True)
        pbs_cpu = (pbs.get('resources') or {}).get('ncpus',0)*len(pbs.get('workers',[]))
        local = distributed.get('local_worker') or {}
        other_cpu = (local.get('slot_policy') or {}).get('resource_limits',{}).get('cpu_count',0)
        # If a complete fleet estimate is not available, keep a configurable
        # equal-share starting point; block ownership is still disjoint.
        auto_share = Fraction(pbs_cpu,pbs_cpu+other_cpu) if pbs_cpu and other_cpu else Fraction(1,2)
        share = Fraction(str(setup.get('pbs_share', auto_share)))
        if not (0 < share <= 1 if pbs_only else 0 < share < 1):
            raise ValueError('pbs_share must lie strictly between zero and one')
        # Interleave methods so an entire expensive method is not prioritized
        # merely because it is first in ROUND. All blocks remain whole.
        grouped = {m: [p for p in parts if p['method'] == m] for m in round_spec['methods']}
        interleaved = [group[i] for i in range(max(map(len, grouped.values())))
                       for group in grouped.values() if i < len(group)]
        number = len(parts) if pbs_only else max(1, min(len(parts)-1, round(len(parts)*share)))
        pbs_hosts = {worker['host_id'] for worker in pbs.get('workers',[])}
        blocked = set()
        if pbs_hosts:
            for provider, hosts in (distributed.get('preparation_provider_hosts') or {}).items():
                if pbs_hosts.intersection(hosts):
                    continue
                if provider.startswith('PF_'):
                    blocked.update(('FULL_PF','TRUNCATED_PF'))
                elif provider.startswith('DF_'):
                    blocked.add('PR_DF')
                elif provider.startswith('PAULI_'):
                    blocked.add('PR_PAULI')
                elif provider == 'HCHAIN_SCOPED':
                    blocked.update(round_spec['methods'])
        central_ids = set(setup.get('central_block_ids', ()))
        if central_ids - {p['id'] for p in parts}:
            raise ValueError('Central-only block is outside the fixed search')
        pbs_ids = {p['id'] for p in [p for p in interleaved if p['method'] not in blocked and p['id'] not in central_ids][:number]}
        if pbs_only and len(pbs_ids) != len(parts):
            raise ValueError('H-chain PBS-only plan has a block without an eligible PBS host')
        if not pbs_ids:
            return None
        charges = {}
        if hchain and 'legacy' in round_spec['hchain']:
            from .rpe_hchain_scope import fixed_plan
            from rpe_hchain_legacy import charges_by_case, checked, summary_continuation
            _, physical = fixed_plan(round_spec['hchain'])
            _, history = checked(round_spec['hchain'], physical)
            if summary_continuation(round_spec['hchain']) and any(type(cap) is int for cap in budgets.values()):
                from run_rpe_hchain_round import preflight_context
                by_id = preflight_context(problem,round_spec,run=run)['legacy']['q3_charges_by_case']
            else:
                by_id = charges_by_case(history['records'], history['holds'])
            charges = {p['id']:sum(by_id.get(cid, 0) for cid in p['case_ids']) for p in parts}
        if hchain and round_spec['hchain'].get('pbs_q3_predecessors'):
            # Finite budgets need the ended package's compact charge inventory
            # before assigning disjoint block quotas. The child verifies it
            # against its original durable queue and adaptive family mapping.
            seen_refs = {}
            by_id = Counter()
            selected_cases = {cid for p in parts for cid in p['case_ids']}
            for ref in round_spec['hchain']['pbs_q3_predecessors']:
                key = Path(ref['session_directory']).parent.parent, ref['package']
                if key in seen_refs:
                    if any(seen_refs[key].get(field) != ref.get(field) for field in
                           ('q3_charges','repaired_validation_attempts','price_independent_plan_sha256')):
                        raise ValueError('Conflicting predecessor inventories for one PBS package')
                    continue
                seen_refs[key] = ref
                if 'q3_charges' not in ref and any(type(cap) is int for cap in budgets.values()):
                    raise ValueError('Finite PBS continuation requires predecessor Q3 charge inventory')
                for cid,n in ref.get('q3_charges',{}).items():
                    if type(n) is not int or n < 0:
                        raise ValueError('Invalid previous PBS Q3 charge')
                    if cid in selected_cases:
                        by_id[cid] += n
                    elif not ref.get('price_independent_plan_sha256'):
                        raise ValueError('Previous PBS Q3 charge outside fixed scope')
            for p in parts:
                charges[p['id']] = charges.get(p['id'],0)+sum(by_id[cid] for cid in p['case_ids'])
        remaining = {method: cap if cap == 'UNLIMITED' else max(
            0, cap-sum(charges.get(p['id'],0) for p in grouped[method]))
                     for method, cap in budgets.items()}
        prep_weights = {}
        if hchain:
            from .rpe_hchain_scope import fixed_plan
            _, physical = fixed_plan(round_spec['hchain'])
            if any(type(cap) is int and cap>0 for cap in prep.values()):
                from .rpe_hchain_scope import provider_root
                from run_rpe_hchain_round import load_provider
                hs=round_spec['hchain']
                provider,worker=load_provider(provider_root(hs),physical.get('provider_contract'))
                prep_weights=exact_hchain_preparation_weights(physical,parts,hs,prep,run,provider,worker)
            else:
                prep_weights = hchain_preparation_weights(physical,parts,round_spec['hchain'].get('batch_sizes',{}))
        prep_quotas = {stage: divide_budget(cap, parts, weights=prep_weights.get(stage),minimum_positive=hchain)
                       for stage,cap in prep.items()}
        for block in parts:
            quota = divide_budget(remaining[block['method']], grouped[block['method']])[block['id']]
            block.update(owner='pbs' if block['id'] in pbs_ids else 'central',
                         q3_budget=quota if quota == 'UNLIMITED' else quota+charges.get(block['id'],0),
                         preparation_budgets={stage: quotas[block['id']] for stage,quotas in prep_quotas.items()})
        # The local optimizer must never receive its parent's PBS plan back.
        (round_spec['executor'].get('distributed') or {}).pop('pbs_offline_plan', None)
    plan = dict(schema='RPE_PBS_OFFLINE_PLAN_V2' if independent else 'RPE_PBS_OFFLINE_PLAN_V1',
                run_id=scope['run_id'], scope=scope, settings=setup, problem=problem,
                round=round_spec, parts=parts)
    if independent and round_spec.get('hchain'):
        from .rpe_hchain_scope import fixed_plan
        from run_rpe_hchain_preparation import planned_inputs
        _, physical = fixed_plan(round_spec['hchain'])
        if round_spec['hchain'].get('legacy') and round_spec['hchain'].get('adaptive_kappa'):
            plan['deduplicate_untried_legacy_seeds'] = True
        plan['fixed_case_selection'] = fixed_case_selection(physical, round_spec)
        plan['hchain_preparation'] = dict(owner=physical['owner'], binding=physical['binding'],
            stages={stage: sorted(planned_inputs(physical, stage)) for stage in ('signal','compile','audit')})
    if independent:
        holds = round_spec.get('executor', {}).get('prior_q3_holds', [])
        preflight = run/'DUPLICATE_PREFLIGHT.json'
        if holds:
            if not preflight.is_file() or read(preflight).get('status') != 'PASS':
                raise ValueError('Independent search requires verified prior Q3 holds')
            plan['verified_prior_q3_holds'] = read(preflight)['prior_q3_holds']
        waiting = [p for p in interleaved if p['owner']=='pbs']
        nodes = max(1,len(pbs.get('workers',[])))
        waves = setup.get('packages_per_node',2)
        if type(waves) is not int or waves < 1:
            raise ValueError('packages_per_node must be positive')
        groups = min(len(waiting),nodes*waves)
        packages=[]
        for i in range(groups):
            members=waiting[i::groups]
            ids=[p['id'] for p in members]
            packages.append(dict(id=ids[0] if len(ids)==1 else digest(ids)[:20],
                members=ids,methods=list(dict.fromkeys(p['method'] for p in members))))
        plan['packages']=packages
    return plan


def independent_plan(plan):
    return bool(plan and plan.get('schema') == 'RPE_PBS_OFFLINE_PLAN_V2')


def restrict_round(plan, parts, *, source=None):
    """Restrict an existing exact scope along its one declared partition axis."""
    spec = deepcopy(source if source is not None else plan['round'])
    methods = [m for m in spec['methods'] if any(p['method'] == m for p in parts)]
    spec['methods'] = methods
    if spec.get('hchain'):
        spec['hchain']['case_ids'] = [cid for part in parts for cid in part['case_ids']]
        if 'fixed_case_selection' in plan:
            spec['hchain']['partition_case_selection'] = dict(plan['fixed_case_selection'],
                assigned_count=len(spec['hchain']['case_ids']))
        if plan.get('deduplicate_untried_legacy_seeds') is True:
            spec['hchain']['deduplicate_untried_legacy_seeds'] = True
    overrides = spec.setdefault('method_overrides', {})
    for method in list(overrides):
        if method not in methods:
            del overrides[method]
    search = spec.setdefault('search_overrides', {})
    widths = search.get('requested_widths') or plan['problem'].get('search', {}).get('requested_widths') or {}
    widths = {m: deepcopy(values) for m, values in widths.items() if m in methods}
    for method in methods:
        group = [p for p in parts if p['method'] == method]
        axis = group[0]['axis']
        values = [p['value'] for p in group]
        if axis == 'width_over_h' and spec.get('hchain'):
            pass  # The fixed H-chain plan selects exact case IDs, not H4 width overrides.
        elif axis == 'width':
            if values != [None]:
                widths[method] = values
        else:
            overrides.setdefault(method, {})[axis] = values
            if axis == 'delta_over_h_values':
                overrides[method]['delta_over_h_range'] = [values[0], values[-1]]
                overrides[method]['configuration_ids'] = None
        caps = [p['q3_budget'] for p in group]
        spec['max_new_q3_per_method'][method] = ('UNLIMITED' if 'UNLIMITED' in caps else sum(caps))
    spec['max_new_q3_per_method'] = {m: spec['max_new_q3_per_method'][m] for m in methods}
    search['requested_widths'] = widths or None
    executor = spec.get('executor', {})
    if 'prior_q3_holds' in executor:
        executor['prior_q3_holds'] = [row for row in executor['prior_q3_holds'] if row['method'] in methods]
    for key in ('width_families', 'q3_budget_parents'):
        if key in spec:
            spec[key] = [row for row in spec[key] if row['method'] in methods]
    distributed = spec['executor'].get('distributed') or {}
    if distributed.get('preparation'):
        stages = distributed['preparation'].get('budgets', {})
        for stage in stages:
            caps = [p['preparation_budgets'].get(stage, 0) for p in parts]
            stages[stage] = 'UNLIMITED' if 'UNLIMITED' in caps else sum(caps)
    return spec


def pbs_parts(plan):
    return [p for p in plan['parts'] if p.get('owner') == 'pbs'] if independent_plan(plan) else plan['parts']


def pbs_units(plan):
    return plan.get('packages',pbs_parts(plan))


def unit_members(plan, unit):
    if 'members' not in unit:
        return [unit]
    return [p for p in pbs_parts(plan) if p['id'] in unit['members']]


def all_parts_finished(plan, coverage):
    terminal = {'REQUESTED_WIDTH_RULE_EXHAUSTED', 'Q3_BUDGET_EXHAUSTED', 'EXPLICIT_STEP_LIMIT', 'HCHAIN_SCOPE_COMPLETE','COMPLETE_WITHIN_SELECTED_CASES','HCHAIN_INPUTS_EXHAUSTED'}
    return all((coverage.get(p['id'], {}).get('termination') or {}).get('reason') in terminal
               for p in pbs_units(plan))


def re_full_sha(value):
    return isinstance(value, str) and len(value) == 40 and all(c in '0123456789abcdef' for c in value)


def mapped_paths(tree, substitutes):
    if isinstance(tree, dict):
        return {k: mapped_paths(v, substitutes) for k, v in tree.items()}
    if isinstance(tree, list):
        return [mapped_paths(v, substitutes) for v in tree]
    if isinstance(tree, str):
        for source, target in substitutes:
            if tree == source or tree.startswith(source + '/'):
                return target + tree[len(source):]
    return tree


def fixed_validation_repositories(plan):
    """Include the declared provider baselines without modifying the frozen PLAN."""
    settings = plan['settings']
    repositories = list(settings.get('input_repositories', ()))
    preparation = plan['round'].get('executor', {}).get('distributed', {}).get('preparation') or {}
    substitutions = sorted(settings.get('path_map', {}).items(), key=lambda item: -len(item[0]))
    for commit, path in (preparation.get('bundle_validation_sources') or {}).items():
        local = Path(mapped_paths(path, substitutions))
        if not local.is_dir():
            # An unused provider for another host need not be staged here.
            # Existing stage validation still rejects a required missing view.
            continue
        observed = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=local,
                                           text=True, timeout=10).strip()
        if observed != commit:
            raise ValueError('Fixed bundle validation view SOURCE differs: '+commit)
        repositories.append(str(local))
    return list(dict.fromkeys(repositories))


def input_environment(repositories, *, include_inherited=True):
    """Expose already-staged immutable Git objects to this subprocess."""
    environment = dict(os.environ)
    if not include_inherited:
        environment.pop('GIT_ALTERNATE_OBJECT_DIRECTORIES', None)
    if repositories:
        object_dirs = []
        for path in repositories:
            relative = subprocess.check_output(['git', 'rev-parse', '--git-path', 'objects'], cwd=path,
                                               text=True, timeout=10).strip()
            directory = (Path(path)/relative).resolve()
            if not directory.is_dir():
                raise ValueError('Missing PBS offline input objects: '+str(directory))
            object_dirs.append(str(directory))
        if inherited := environment.get('GIT_ALTERNATE_OBJECT_DIRECTORIES'):
            # Git may quote complex inherited paths; keep the original value
            # in that uncommon case rather than misparse its syntax.
            if inherited.startswith('"') or '"' in inherited:
                from .rpe_metadata_bundle import flattened_object_directories
                environment['GIT_ALTERNATE_OBJECT_DIRECTORIES'] = os.pathsep.join(
                    flattened_object_directories(object_dirs)+[inherited])
                return environment
            object_dirs.extend(item for item in inherited.split(os.pathsep) if item)
        from .rpe_metadata_bundle import flattened_object_directories
        environment['GIT_ALTERNATE_OBJECT_DIRECTORIES'] = os.pathsep.join(
            flattened_object_directories(object_dirs))
    return environment


def select_common_controller(profile):
    """Select the whole transport release, retaining an explicitly pinned Q3 adapter."""
    pbs = profile['pbs']
    overlay = pbs.pop('offline_controller_overlay', None)
    if overlay and overlay.get('q3_adapter'):
        pbs['offline_controller_overlay'] = {key: deepcopy(overlay[key]) for key in ('base_source','q3_adapter')}
    pbs['offline_common_controller'] = True


def common_controller_root(plan, profile):
    pbs = profile.get('pbs', {})
    if not pbs.get('offline_common_controller'):
        return None
    if not independent_plan(plan) or not re_full_sha(pbs.get('worker_source')):
        raise ValueError('Common controller requires an independent fixed transport release')
    overlay = pbs.get('offline_controller_overlay') or {}
    if set(overlay) - {'base_source','q3_adapter'}:
        raise ValueError('Common controller cannot be combined with partial controller modules')
    root = Path(offline_controller_release(plan, pbs)['worker_root'])
    if not root.is_absolute():
        raise ValueError('Common controller release requires an absolute worker root')
    return root


SHARED_PREFIX_CACHE_BYTES = 4 * 2**30
CACHE_TRANSPORT_FIELDS = ('prefix_cache_directory','artifact_cache_directory',
                          'preparation_metadata_cache_directory','prefix_cache_budget_bytes',
                          'prior_artifact_cache_directories')


def molecule_cache_root(path, profile):
    """Shared disposable cache only inside the exact monitored molecule."""
    from .rpe_pbs_paths import run_molecule
    path = Path(path).absolute()
    if (path.parent.name != 'parts' or path.parent.parent.name != 'independent-search'
            or not run_molecule(path.parents[2])):
        return None
    root = path.parents[3]
    if (root.resolve() != root or not any(root == Path(value).resolve()
            for value in (profile.get('storage_limit') or {}).get('roots', ()))):
        return None
    return root/'cache'


def share_molecule_caches(selected, path):
    cache = molecule_cache_root(path,selected)
    if cache is None:
        return
    fields = dict(prefix_cache_directory=str(cache/'dp'),
                  artifact_cache_directory=str(cache/'artifacts'),
                  preparation_metadata_cache_directory=str(cache/'preparation-metadata'),
                  prefix_cache_budget_bytes=SHARED_PREFIX_CACHE_BYTES,
                  prior_artifact_cache_directories=[str(Path(path).parent/'artifacts')])
    selected.update(deepcopy(fields))
    for rule in selected.get('route_profiles', ()):
        # Explicit legacy route cache locations were outside the monitored
        # molecule; bind only these disposable transport paths here.
        rule['profile'].update(deepcopy(fields))


def migrate_shared_cache_fields(previous, current):
    """Allow only the selected cache transport fields during normal handoff."""
    if 'prefix_cache_budget_bytes' not in current:
        return
    for name in CACHE_TRANSPORT_FIELDS:
        if name in current:
            previous[name] = deepcopy(current[name])
    for old, new in zip(previous.get('route_profiles', ()), current.get('route_profiles', ())):
        for name in CACHE_TRANSPORT_FIELDS:
            if name in new['profile']:
                old['profile'][name] = deepcopy(new['profile'][name])


# H4's previously adopted PBS large-shot PF adapter (2026-11-21). This
# restores the exact known selection, not a new numerical implementation
# from the moving common transport release.
_H4_PF_VIEW = 'cbc471c913072de45c25a0ed22d51dff8a9b7034'
_H4_OLD_COUNT_ADAPTER = 'f67a86291a8a0247f99bd952d7ea0b41ab1a14b9'
_H4_LARGE_SHOT_MANIFEST = {
    'commit': 'bb0fd4cd975a7705995edbd07618c0dfc17aff11',
    'files': {
        'scripts/run_rpe_optimizer_q3_job.py': 'afed21398d7b1f884e319d6d4981c06660bb9d49c32666da78e7e1ea411a10e3',
        'src/trottertracks/rpe_dp_prefix_reuse.py': '545ba0f0a5fb0ff3a46d1bddc941d9dace3211cffe035cb4df643df5a4074beb',
        'src/trottertracks/rpe_q3_timing.py': '6b806ea8f8b220390322f68be50cb77bd9121ccb3ecefacd7525ea5378e3c82c',
        'src/trottertracks/rpe_q3_evidence.py': '1f80e70905c65603a1c6aca44594e1850d7a10e6513bc832bbc482682a7cd98c',
        'src/trottertracks/rpe_large_shot_bounds.py': '1d99a56d6bd5a1c2f364db47fb1b1f3a7e8e23e28fb7a4c27711971079be4e38',
    },
}


def _h4_legacy_pf_rule(rule):
    return (rule.get('route_kind') == 'pf_b_pf6' and rule.get('view_commit') == _H4_PF_VIEW
            and not rule.get('horizon_risk_commit'))


def restore_h4_large_shot_pf_adapter(problem, spec, profile):
    """Repair only the known H4 PF binding when its fixed flag is enabled."""
    if (problem.get('problem',{}).get('system') != 'H4' or spec.get('hchain')
            or spec.get('executor',{}).get('large_shot_bounds') is not True
            or (spec.get('search_overrides',{}).get('scaled_shots') or {}).get('M') != [12]):
        return
    from .rpe_host_profiles import validate_adapter_profile
    for rule in profile.get('route_profiles', ()):
        if not _h4_legacy_pf_rule(rule):
            continue
        runtime = rule['profile']
        if (runtime.get('adapter_manifest') or {}).get('commit') != _H4_OLD_COUNT_ADAPTER:
            continue  # retain every explicit other adapter/route
        old_root=Path(runtime.get('adapter_root',''))
        if not old_root.is_absolute() or old_root.name != 'romutail-pbs-task-resources-f67a86291':
            continue
        selected=dict(adapter_root=str(old_root.parent/'romutail-large-shots-bb0fd4cd97'),
                      adapter_manifest=deepcopy(_H4_LARGE_SHOT_MANIFEST))
        try:
            validate_adapter_profile(selected)
        except (OSError,ValueError,subprocess.SubprocessError):
            # Missing optional historical release must not block unrelated
            # routes; retain the original scope guard and explicit warning.
            print(json.dumps(dict(event='H4_LARGE_SHOT_ADAPTER_UNAVAILABLE',
                                  adapter_root=selected['adapter_root'])),flush=True)
            continue
        runtime.update(selected)


def migrate_h4_large_shot_pf_adapter(previous, current):
    """Allow exactly the restored operational PF adapter on a settled Resume."""
    old_rules=previous.get('route_profiles',())
    new_rules=current.get('route_profiles',())
    if len(old_rules)!=len(new_rules):
        return
    for old,new in zip(old_rules,new_rules):
        if not (_h4_legacy_pf_rule(old) and _h4_legacy_pf_rule(new)):
            continue
        a,b=old['profile'],new['profile']
        old_root=Path(a.get('adapter_root',''))
        if ((a.get('adapter_manifest') or {}).get('commit') == _H4_OLD_COUNT_ADAPTER
                and old_root.is_absolute() and old_root.name=='romutail-pbs-task-resources-f67a86291'
                and b.get('adapter_manifest') == _H4_LARGE_SHOT_MANIFEST
                and Path(b.get('adapter_root','')) == old_root.parent/'romutail-large-shots-bb0fd4cd97'):
            a.update(adapter_root=b['adapter_root'],adapter_manifest=deepcopy(b['adapter_manifest']))


def bind_q3_storage_adapter(profile, update):
    """Replace only the named Q3 adapter, keeping the fixed evaluation profile."""
    kind = update['route_kind']
    targets = [rule['profile'] for rule in profile.get('route_profiles', ())
               if rule.get('route_kind') == kind and not rule.get('horizon_risk_commit')
               and (kind != 'pf_b_pf6' or _h4_legacy_pf_rule(rule))]
    if kind == 'hchain_scoped_q3' and not targets:
        targets = [profile]
    replacement = {key: update[key] for key in ('adapter_root', 'adapter_manifest')}
    if not targets:
        raise ValueError('Q3 storage update does not match the fixed route adapter')
    for target in targets:
        if all(target.get(key) == value for key, value in replacement.items()):
            continue
        previous = target.get('adapter_manifest') or {}
        if (previous.get('commit') != update['previous_commit']
                or set(previous.get('files', ())) - replacement['adapter_manifest']['files'].keys()):
            raise ValueError('Q3 storage update does not match the fixed route adapter')
    for target in targets:
        target.update(deepcopy(replacement))
    return targets


def verify_q3_storage_adapter(profile, problem, spec):
    """Check the proposed fixed adapter before draining the reservation."""
    from .rpe_host_profiles import validate_adapter_profile

    selected = deepcopy(profile)
    pbs = selected['pbs']
    restore_h4_large_shot_pf_adapter(problem, spec, selected)
    if existing := (pbs.get('offline_controller_overlay') or {}).get('q3_adapter'):
        selected.update(existing)
    for target in bind_q3_storage_adapter(selected, pbs['q3_storage_adapter']):
        validate_adapter_profile(target)


# This pinned H8 provider already implements a two-axis fork using the
# reserved CPU slot; no change to compiler, path seeds or fixed provider.
FIXED_H68_PROVIDER = '9aa6d186b45201fda02178edd62e2a5d89cc8d7c'
_H8_PARALLEL_PRICE_SOURCE = FIXED_H68_PROVIDER


def uses_fixed_h68_provider(settings, system):
    return (system in ('H6', 'H8')
            and (settings.get('provider_source') or {}).get('commit') == FIXED_H68_PROVIDER)


def _parallel_compile_source(problem, spec):
    settings = spec.get('hchain') or {}
    system = problem.get('problem', {}).get('system')
    if settings.get('parallel_price_axes') is True:
        return (settings.get('provider_source') or {}).get('commit')
    if uses_fixed_h68_provider(settings, system):
        # Retain the fixed H6/H8 profile rule for earlier RUNs.
        return FIXED_H68_PROVIDER
    return None


def _parallel_compile_rule(rule, source):
    return (rule.get('provider') == 'HCHAIN_SCOPED' and rule.get('stage') == 'compile'
            and rule.get('source_commit') in (None, source)
            and (source != FIXED_H68_PROVIDER or rule.get('source_commit') == source)
            and rule.get('profile', {}).get('task_cpu_count') == 1)


def parallel_hchain_compile_profile(problem, spec, selected):
    source = _parallel_compile_source(problem, spec)
    if not source or (selected.get('slot_policy') or {}).get('resource_limits', {}).get('cpu_count', 0) < 2:
        return
    for rule in selected.get('preparation_profiles', ()):
        if _parallel_compile_rule(rule, source):
            rule['profile']['task_cpu_count'] = 2


def migrate_parallel_hchain_compile_profile(old, new, *, source):
    # The ordinary handoff equality check still validates all other fields.
    if not source:
        return
    for a, b in zip(old.get('preparation_profiles', ()), new.get('preparation_profiles', ())):
        if _parallel_compile_rule(a, source) and dict(a, profile=dict(a['profile'], task_cpu_count=2)) == b:
            a['profile']['task_cpu_count'] = 2


def fixed_h68_storage_bridge(update):
    if update['route_kind'] != 'hchain_scoped_q3':
        return False
    try:
        from ._pipeline_preparation_artifacts import H6_INLINE_STORAGE_ADAPTER
    except ImportError:
        from .rpe_preparation_artifacts import H6_INLINE_STORAGE_ADAPTER
    return (update['adapter_manifest']['commit'] == H6_INLINE_STORAGE_ADAPTER
            and 'scripts/rpe_hchain_q3.py' in update['adapter_manifest']['files'])


@lru_cache(maxsize=8)
def common_signal_adapter(root, source, *, mapper=False):
    from .rpe_hchain_mapper import adapter_capability_files
    from .rpe_hchain_science_versions import output_versions

    files = adapter_capability_files(root, mapper=mapper, signal_backend=True, validate=True,
                                     early_signal=True, shared_signal_primitives=True)
    return dict(preparation_adapter_root=str(root),
                preparation_adapter_manifest=dict(commit=source, files=files,
                    **({'output_versions': versions} if (versions := output_versions(root)) else {})))


def preparation_common_release(plan, pbs, key='preparation_common_release'):
    release = pbs.get(key, offline_controller_release(plan, pbs))
    if (not isinstance(release, dict) or not isinstance(release.get('worker_root'), str)
            or not Path(release['worker_root']).is_absolute() or not re_full_sha(release.get('worker_source'))):
        raise ValueError('Common preparation requires a fixed absolute release')
    return release


@lru_cache(maxsize=8)
def common_preparation_adapter(root, source, h4_raw):
    """Pin the operational H-chain preparation files independently of Q3."""
    from .rpe_hchain_mapper import adapter_capability_files
    from .rpe_hchain_science_versions import output_versions

    files = adapter_capability_files(root, mapper=True, price=True,
                                     price_policy=(Path(root)/'src/trottertracks/rpe_price_policy.py').is_file(),
                                     h4_raw=h4_raw, lowering=True,
                                     validate=True, signal_backend=True, early_signal=True,
                                     shared_signal_primitives=True)
    return dict(preparation_adapter_root=str(root),
                preparation_adapter_manifest=dict(commit=source, files=files,
                    **({'output_versions': versions} if (versions := output_versions(root)) else {})))


def inherit_common_signal_adapters(previous, current, key='common_signal_adapter'):
    """Keep fixed transports needed to redeliver already claimed preparation."""
    history_key = 'previous_' + key + 's'
    active = current.get(key)
    if active is None:
        return
    history = [adapter for adapter in previous.get(history_key, ()) if adapter != active]
    retired = previous.get(key)
    if retired and retired != active and retired not in history:
        history.append(retired)
    if history:
        current[history_key] = deepcopy(history)


def part_documents(plan, part, profile, path):
    settings = plan['settings']
    substitutions = sorted(settings.get('path_map', {}).items(), key=lambda item: -len(item[0]))
    problem = mapped_paths(plan['problem'], substitutions)
    original = restrict_round(plan, unit_members(plan,part)) if independent_plan(plan) else plan['round']
    spec = mapped_paths(original, substitutions)
    if (spec.get('candidate_completion') or {}).get('df_max_width_source'):
        spec['candidate_completion']['df_max_width_code_root'] = settings['code_root']
    spec['round_id'] = str(spec['round_id']) + '-pbs-' + part['id']
    if not independent_plan(plan):
        method=part['method']
        spec['methods']=[method]
        spec['max_new_q3_per_method']={method:spec['max_new_q3_per_method'][method]}
        spec.setdefault('search_overrides',{})['requested_widths']=(
            {method:[part['width']]} if part['width'] is not None else None)
    selected = deepcopy(profile)
    selected.pop('pbs', None)
    if independent_plan(plan):
        # The selected stage profiles are now local to the acquired node.
        for rule in selected.get('preparation_profiles', []):
            rule['profile']['host_id'] = 'local'
        for rule in selected.get('route_profiles', []):
            if isinstance(rule, dict) and isinstance(rule.get('profile'), dict):
                rule['profile']['host_id'] = 'local'
        spec.pop('release_worker_policy', None)
        # Read the new plan's generated policy from its fixed ROUND. A RUN
        # predating CPU learning can also lack the old option.
        fixed_pbs = (plan['round']['executor'].get('distributed') or {}).get('pbs') or {}
        automatic_scoped_q3 = (spec.get('hchain') and 'node_q3_cpu_learning' not in settings
                               and any((worker['profile'].get('q3_cpu_policy') or {}).get('independent_auto') is True
                                       for worker in fixed_pbs.get('workers', ())))
        legacy_auto = settings.get('node_q3_cpu_learning') is True
        threads = (profile.get('pbs') or {}).get('library_threads', 1)
        if threads == 1 and (legacy_auto or (automatic_scoped_q3 and profile.get('library_threads', 1) == 1)):
            cpu = dict(selected.get('q3_cpu_policy') or {}, independent_auto=True)
            if automatic_scoped_q3:
                cpu.pop('classes', None)
                cpu.pop('from_dp_workers', None)
            selected['q3_cpu_policy'] = cpu
    selected.update(host_id='local', work_dir=str(path/'worker'),
                    prefix_cache_directory=str(path.parent/'dp-cache'),
                    artifact_cache_directory=str(path.parent/'artifacts'),
                    preparation_metadata_cache_directory=str(path.parent/'preparation-metadata'))
    if independent_plan(plan):
        share_molecule_caches(selected,path)
    distributed = spec['executor'].get('distributed', {})
    placement = {}
    if independent_plan(plan):
        original_host = profile['host_id']
        for key in ('preparation_provider_hosts','preparation_request_hosts'):
            if key in distributed:
                placement[key] = {name:['local'] if original_host in hosts else []
                                  for name,hosts in distributed[key].items()}
        if original_host in (distributed.get('host_stage_capabilities') or {}):
            placement['host_stage_capabilities']={'local':distributed['host_stage_capabilities'][original_host]}
        if hosts := distributed.get('pf_legacy_compile_hosts'):
            placement['pf_legacy_compile_hosts'] = ['local'] if original_host in hosts else hosts
    # The ordinary local dispatcher executes the preparation DAG and Q3
    # on the same allocation. There is no scheduler or remote relay here.
    for key in ('pbs', 'pbs_pinned_settings', 'relay', 'legacy_relay_command',
                'release_manifest', 'local_deployment_layout', 'execution_hosts',
                'required_hosts', 'required_release', 'host_admission',
                'host_eligibility', 'host_stage_capabilities', 'preparation_host_preference',
                'preparation_provider_hosts', 'local_pf_continuation', 'local_resource_worker',
                'pbs_offline_plan', 'pbs_offline_search', 'preparation_request_hosts', 'host_transport_paths'):
        distributed.pop(key, None)
    worker_script = Path(settings['code_root'])/'scripts/run_rpe_q3_worker.py'
    if independent_plan(plan):
        nested = profile.get('pbs', {})
        overlay = nested.get('offline_controller_overlay') or {}
        common_root = common_controller_root(plan, profile)
        if common_root is not None:
            worker_script = common_root/'scripts/run_rpe_q3_worker.py'
            if (spec.get('hchain') and not uses_fixed_h2_shot_grid(plan)
                    and any(rule.get('stage') == 'signal' and rule.get('provider') == 'HCHAIN_SCOPED'
                            for rule in selected.get('preparation_profiles', ())
                            if rule.get('profile', {}).get('preparation_adapter_manifest'))
                    and (common_root/'src/trottertracks/rpe_hchain_signal_primitives.py').is_file()):
                signal_release = nested.get('preparation_signal_release', preparation_common_release(plan, nested))
                selected['common_signal_adapter'] = common_signal_adapter(
                    Path(signal_release['worker_root']), signal_release['worker_source'],
                    mapper=nested.get('use_common_preparation_adapter') == 'compile_audit_signal_mapper')
            if nested.get('use_common_preparation_adapter') in ('compile_audit', 'compile_audit_signal_mapper'):
                selected['common_preparation_stages'] = ['compile', 'audit']
            if nested.get('use_common_preparation_adapter'):
                release = preparation_common_release(plan, nested)
                selected['common_preparation_adapter'] = common_preparation_adapter(
                    Path(release['worker_root']), release['worker_source'], problem['problem']['system'] == 'H4')
            restore_h4_large_shot_pf_adapter(problem,spec,selected)
            if (profile.get('pbs') or {}).get('library_threads',1)==1:
                parallel_hchain_compile_profile(problem, spec, selected)
            if uses_fixed_h68_provider(spec.get('hchain') or {}, problem.get('problem', {}).get('system')):
                # The executor drains its own tasks. A previous owner is
                # reconciled by the keeper and the fixed queue on resume.
                spec['executor']['wait_for_running_jobs'] = False
                cpu = selected.get('q3_cpu_policy') or {}
                if cpu.get('independent_auto') is True:
                    cpu.pop('classes', None)
                    cpu.pop('from_dp_workers', None)
        if adapter := overlay.get('q3_adapter'):
            # A separately pinned historical adapter may only accept inline JSON
            # and the gzip proof format.
            distributed.pop('hchain_cas_inputs', None)
            distributed.pop('hchain_zstd_proof', None)
            distributed.pop('hchain_hexz_proof', None)
            if (not spec.get('hchain') or overlay.get('base_source') != settings['source']
                    or set(adapter) != {'adapter_root', 'adapter_manifest'}):
                raise ValueError('Q3 adapter selection does not match the fixed H-chain plan')
            # The existing adapter profile validates its own fixed checkout and
            # bytes at readiness and launch; the request SOURCE stays pinned.
            selected.update(deepcopy(adapter))
        if storage_adapter := nested.get('q3_storage_adapter'):
            if common_root is None:
                raise ValueError('Q3 storage update requires the common controller')
            bind_q3_storage_adapter(selected, storage_adapter)
            # A bound storage adapter has its own fixed proof format.
            distributed.pop('hchain_zstd_proof', None)
            distributed.pop('hchain_hexz_proof', None)
            if fixed_h68_storage_bridge(storage_adapter):
                distributed.update(hchain_cas_inputs=True, hchain_compressed_proof=True)
        if storage_policy := selected.get('storage_limit'):
            if common_root is not None:
                storage_policy.pop('admission_filesystem_only',None)
                storage_policy['admission_without_storage'] = True
            if sample := nested.get('independent_storage_sample'):
                storage_policy['parent_compute_sample'] = sample
                if overlay.get('worker_script'):
                    worker_script = Path(overlay['worker_script'])
    distributed.update(placement)
    if independent_plan(plan) and common_controller_root(plan,profile) is not None:
        distributed.setdefault('preparation_time_priority', True)
        distributed.setdefault('live_readiness_max_workers', 8)
        # The readiness pool is provider-independent despite its historic
        # flag name. H4 PF signals also need multiple independent checks.
        selected['parallel_hchain_readiness'] = True
        selected['prefetch_before_poll'] = True
    if spec.get('hchain'):
        spec['hchain'].pop('pbs_offline_search', None)
        distributed.pop('auto_allocation', None)
        spec['hchain']['pbs_nodes'] = 0
        if independent_plan(plan):
            selected['parallel_hchain_readiness'] = True
            # Match the proven independent controller's supply policy.
            # Explicit round settings continue to win, including step limits.
            distributed.setdefault('controller_parallel', spec.get('search_overrides', {}).get('controller_parallel', True))
            distributed.setdefault('controller_queue_first', True)
            distributed.setdefault('live_ready_refill', True)
            distributed.setdefault('ready_queue_waves', 2)
            distributed.setdefault('live_readiness_max_workers', 8)
            if common_root is not None:
                # Old independent rounds froze the two-lane limit before the
                # common metadata memory bound was available. Only an execution
                # profile override below may retain that legacy limit.
                if distributed['live_readiness_max_workers'] == 2:
                    distributed['live_readiness_max_workers'] = 8
                if all(v == 'UNLIMITED' for v in spec['max_new_q3_per_method'].values()):
                    distributed.setdefault('saved_price_ordering', True)
                    distributed.setdefault('fixed_pf_receipt_pruning', True)
        if selected.get('storage_limit'):
            # Host-specific sampler names cannot freeze a block to one node.
            # Keep the same quota roots and limit; only the cache path follows
            # the durable block as it changes allocation owner.
            selected['storage_limit']['sample_path'] = str(path/'STORAGE_SAMPLE.json')
    if independent_plan(plan):
        if common_root is not None and all(v == 'UNLIMITED' for v in spec['max_new_q3_per_method'].values()):
            # These flags rank already eligible Q3 work and apply to either
            # fixed execution path. Finite budgets retain their fixed order.
            distributed.setdefault('q3_time_priority', True)
            distributed.setdefault('q3_incumbent_leverage_methods', list(spec['methods']))
        supply = (profile.get('pbs') or {}).get('offline_controller_supply', {})
        if supply:
            flags = {'controller_parallel','controller_queue_first','live_ready_refill'}
            counts = {'ready_queue_waves','live_readiness_max_workers'}
            if (common_controller_root(plan, profile) is None or not isinstance(supply, dict)
                    or set(supply) - flags - counts
                    or any(type(supply[key]) is not bool for key in flags & supply.keys())
                    or any(type(supply[key]) is not int or supply[key] < 1 for key in counts & supply.keys())):
                raise ValueError('Invalid independent controller supply override')
            # A distinct transport profile can raise the old two-lane
            # default without editing the fixed scientific ROUND or quota.
            distributed.update(deepcopy(supply))
        if 'adaptive_kappa_rule' in nested:
            from .rpe_pbs_paths import adaptive_kappa_percent
            adaptive_kappa_percent(nested)
            if common_root is None or (spec.get('hchain') or {}).get('adaptive_kappa') is not True:
                raise ValueError('Relative κ requires an adaptive H-chain controller')
            spec['hchain']['adaptive_kappa_rule'] = deepcopy(nested['adaptive_kappa_rule'])
        if 'offline_phase1_screening' in nested:
            from .rpe_phase1_screening import configure, enable_local_determination
            if nested.get('offline_shadow_determination'):
                raise ValueError('Independent screening cannot share a SHADOW determination')
            release = preparation_common_release(plan, nested, 'phase1_screening_release')
            configure(selected, spec.get('hchain'), nested['offline_phase1_screening'],
                      Path(release['worker_root']) if common_root else None, release['worker_source'])
            enable_local_determination(distributed)
        shadow = nested.get('offline_shadow_determination')
        if shadow is not None:
            from .rpe_hchain_live_shadow import validate_shadow_settings
            validate_shadow_settings(shadow)
            if (common_root is None or not spec.get('hchain')
                    or spec['hchain']['plan']['sha256'] != shadow['plan_sha256']):
                raise ValueError('Shadow determination requires its fixed H-chain PLAN')
            spec['hchain']['shadow_determination'] = deepcopy(shadow)
        peers = (profile.get('pbs') or {}).get('offline_peer_cost_jobs')
        if peers is not None:
            if common_controller_root(plan,profile) is None or not isinstance(peers,dict):
                raise ValueError('Invalid peer cost hints for independent controller')
            packages = {item['id'] for item in plan['packages']}
            if set(peers) - packages:
                raise ValueError('Peer cost hints name an unknown package')
            if spec.get('hchain'):
                hints = peers.get(part['id'], [])
                base = Path(profile['pbs']['independent_root'])/'parts'
                if (not isinstance(hints,list) or any(type(job) is not str for job in hints)):
                    raise ValueError('Peer cost hints must be job directories')
                for locator in hints:
                    job = Path(locator)
                    if (len(job.parts) < 4 or job.parents[2].parent != base
                            or job.parents[2].name not in packages-{part['id']}
                            or job.parent.parent.name != 'jobs'
                            or job.parent.name not in plan['round']['methods']
                            or any(x in ('.','..') for x in job.parts)):
                        raise ValueError('Peer cost hint is not from another package of this RUN')
                spec['hchain']['offline_peer_cost_incumbent_jobs'] = list(hints)
        # The independent controller and native worker share this exact local
        # spool. Use the existing hash-checked reference transport for Q3;
        # preparation retains its normal CAS/receipt transport.
        distributed.setdefault('local_result_manifest', True)
        # Central saved decisions are tied to different host identities.
        # Start with an empty local policy so the normal per-request live
        # dry-check obtains fresh proof instead of treating the policy as absent.
        distributed['host_eligibility'] = {'schema':'RPE_Q3_HOST_ELIGIBILITY_V1','jobs':{}}
        if distributed.get('preparation'):
            distributed['preparation']['local_shared_git_inputs'] = True
            distributed['preparation']['compact_held_pf_source'] = True
            distributed['preparation']['index_live_pf_audits'] = True
    distributed.update(bind='127.0.0.1', port=0, local_worker=selected, preparation_profiles={'local': selected},
                       execution_hosts=['local'], live_q3_readiness=True, worker_script=str(worker_script))
    if 'computation_source' in distributed:
        distributed['computation_root'] = selected['root']
    spec['executor']['distributed'] = distributed
    spec['executor']['max_concurrent_jobs'] = selected['slots']
    if independent_plan(plan):
        if 'verified_prior_q3_holds' in plan:
            spec['executor'].pop('prior_q3_holds', None)
            spec['executor']['partition_prior_q3_holds'] = [mapped_paths(row,substitutions) for row in plan['verified_prior_q3_holds']
                                                               if row['method'] in spec['methods'] and
                                                               (not spec.get('hchain') or row['configuration_id'] in spec['hchain']['case_ids'])]
        # Every block can read previously exported Q3 receipts on the same
        # durable filesystem without a controller round trip.
        spec['executor'].setdefault('prior_run_dirs', []).append(str(path.parent.parent))
        spec['executor']['prior_run_dirs'] = list(dict.fromkeys(spec['executor']['prior_run_dirs']))
    spec['executor']['prior_run_dirs'] = [p for p in spec['executor'].get('prior_run_dirs', ())
                                          if Path(p).is_dir()]
    if not independent_plan(plan):
        spec['price_validation'] = dict(spec.get('price_validation') or {}, compile_approved=False)
    return problem, spec


def queue_has_owned_work(queue, methods=None):
    selected, args = ('', ()) if methods is None else (
        'method IN (SELECT value FROM json_each(?)) AND ', (json.dumps(methods),))
    with closing(sqlite3.connect(queue.resolve().as_uri()+'?mode=ro', uri=True)) as db:
        return db.execute(f"""SELECT 1 FROM jobs WHERE {selected}
            (state IN ('ASSIGNED','STARTING','RUNNING','COMPLETED_PENDING_TRANSFER')
                 OR state='UNKNOWN' AND (json_extract(detail,'$.resource_released') IS NOT 1
                                       OR json_extract(detail,'$.collection_retry_pending') IS 1))
            LIMIT 1""", args).fetchone() is not None


def held_methods_quiescent(path, methods):
    queue = ledger_path(path, write=False)
    if not queue.is_file():
        return not (path/'worker').exists() and not (path/'jobs').exists()
    if queue_has_owned_work(queue, methods):
        return False
    # A local daemon also restores its own spool. A stale unlaunched
    # assignment must never start merely because the queue has moved on.
    for file in (path/'worker').glob('*/*/ASSIGNMENT.json'):
        receipt = read(file.with_name('WORKER_STATE.json'))
        if receipt['state'] in ('TRANSFERRED','SUPERSEDED'):
            continue
        if methods is None or read(file)['request'].get('method') in methods:
            detail = receipt.get('detail') or {}
            if (receipt['state'] != 'UNKNOWN' or detail.get('resource_released') is not True
                    or detail.get('collection_retry_pending')):
                return False
    return True


def poller_lock_held(lock):
    try:
        with lock.open('r+b') as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
    except FileNotFoundError:
        pass
    return False


def saved_poller_owner(part):
    lock = part/'worker'/'WORKER.lock'
    with lock.open('rb') as stream:
        raw = stream.read(4096)
    if raw:
        owner = json.loads(raw)
        return owner if isinstance(owner, dict) else {}
    # Older pollers left an empty lock. Their usage records bind a job to
    # this spool. A subsequent worker start invalidates that observation.
    with (lock.parent/'WORKER_EVENTS.jsonl').open('rb') as stream:
        offset = max(0, stream.seek(0, os.SEEK_END) - 1024**2)
        stream.seek(offset)
        if offset:
            stream.readline()
        events = stream.read().split(b'\n')[:-1]
    clock = None
    for line in reversed(events):
        event = json.loads(line)
        clock = clock or event.get('clock_id')
        if event.get('clock_id') != clock or event.get('event') in ('WORKER_START', 'WORKER_STOP'):
            break
        if event.get('event') == 'PBS_RESOURCE_USAGE':
            return {key: event.get(key) for key in ('pbs_job_id', 'clock_id')}
    return {}


def poller_allocation_ended(allocation, job):
    start = read(allocation/'SESSION_START.json')
    binding = read(allocation/'PILOT.json')
    proof = read(allocation/'ALLOCATION_END.json')
    physical = binding.get('token')
    return bool(physical and start.get('job_id') == job and proof.get('token') == allocation.name
                and proof.get('physical_token') == physical and proof.get('job_id') == job
                and proof.get('job_state') in ('F', 'X') and proof.get('job_name') == 'RPE'+physical[:12])


# OWNER.lock files held by any package lane of this worker process. On NFS,
# flock is emulated with per-process POSIX locks: a second lane of the same
# process would "acquire" a sibling lane's package, and closing any handle of
# that file releases the sibling's lock. Never open a sibling lane's lock.
_PROCESS_CLAIMS = set()


def lane_claimed(path):
    return str(Path(path)/'OWNER.lock') in _PROCESS_CLAIMS


def package_lanes(plan, profile, directory, resources):
    """The worker's package searches: up to ``offline_concurrent_packages`` at once.

    A node may run several fixed packages concurrently, each with a static
    share of the allocation (one-node H8 after the loss of its second
    reservation, 2026-12-10).
    """
    lanes = profile['pbs'].get('offline_concurrent_packages', 1)
    if type(lanes) is not int or lanes < 1:
        raise ValueError('PBS offline_concurrent_packages must be a positive integer')
    if lanes > 1 and independent_plan(plan):
        lanes = min(lanes, max(1, len(pbs_units(plan))))
        share = lane_resources(resources, lanes)
        return [OfflineSearch(plan, profile, directory, share, lane=lane) for lane in range(lanes)]
    return [OfflineSearch(plan, profile, directory, resources)]


def lane_resources(resources, lanes):
    """One package lane's static share of the acquired node."""
    if type(lanes) is not int or lanes < 1:
        raise ValueError('PBS offline_concurrent_packages must be a positive integer')
    if lanes == 1:
        return resources
    share = deepcopy(resources)
    share['cpu_count'] = max(1, resources['cpu_count']//lanes)
    # The lanes' tasks share one node-wide CPU measurement. Keep the whole
    # node size so each lane can tell its own work from its siblings'.
    share['shared_node_cpu_count'] = resources['cpu_count']
    share['memory_bytes'] = resources['memory_bytes']//lanes
    share['maximum_slots'] = max(1, resources['maximum_slots']//lanes)
    return share


def lane_rollover_name(lane):
    return 'CONTROLLER_ROLLOVER.json' if not lane else 'CONTROLLER_ROLLOVER.lane%d.json' % lane


class OfflineSearch:
    """Run bounded slices of the normal optimizer inside the acquired node."""

    @property
    def claim(self):
        return self.__dict__.get('_claim')

    @claim.setter
    def claim(self, value):
        old = self.__dict__.get('_claim')
        if old is not None and old is not value:
            _PROCESS_CLAIMS.discard(getattr(old, 'name', None))
        if value is not None and isinstance(getattr(value, 'name', None), str):
            _PROCESS_CLAIMS.add(value.name)
        self.__dict__['_claim'] = value

    def __init__(self, plan, profile, directory, resources, *, popen=subprocess.Popen, lane=0):
        from .rpe_pbs_worker import task_cpu_footprint

        self.plan, self.profile = plan, deepcopy(profile)
        self.independent = independent_plan(plan)
        self._refresh_saved_reports = self.independent
        if self.independent and profile['pbs'].get('compute_storage_sampling'):
            self.profile['pbs']['independent_storage_sample'] = str(Path(directory)/'STORAGE_USAGE_GATEWAY.json')
        self.parts = pbs_units(plan)
        self.claim = None
        from .rpe_local_audit_pilot import UNIFIED
        live_headroom = self.independent and profile.get(UNIFIED) is True
        cpu_slots = resources['cpu_count'] // task_cpu_footprint(profile)
        if live_headroom:
            self.slots = min(resources['maximum_slots'], cpu_slots)
        else:
            memory = max(0, resources['memory_bytes']-1024**3)
            task_memory = plan['settings'].get('memory_bytes_per_task') or memory
            self.slots = min(resources['maximum_slots'], cpu_slots, memory//task_memory if task_memory else 0)
        self.profile['slots'] = self.slots
        self.profile['slot_policy'] = dict(mode='fixed', initial_slots=self.slots, max_slots=self.slots,
            resource_limits={k: resources[k] for k in ('cpu_count', 'memory_bytes', 'shared_node_cpu_count')
                             if k in resources})
        if self.independent and self.slots:
            # Start with the known estimate, then let the ordinary local
            # worker's measured resource scheduler use the acquired node.
            maximum = min(resources['maximum_slots'], resources['cpu_count'])
            initial = self.slots
            self.slots = maximum
            self.profile['slots'] = maximum
            self.profile['slot_policy'].update(mode='auto', initial_slots=initial, max_slots=maximum,
                separate_task_resources=True, pack_measured_task_classes=True)
            if profile['pbs'].get('library_threads', 1) == 1:
                self.profile['slot_policy'].update(measured_q3_cpu=True, adjacent_q3_trial_memory=True)
            if common_controller_root(plan,profile):
                # The independent launch reconstructs slot_policy from the
                # allocation. Connect the supported PSS/backfill options here
                # instead of silently losing them during that reconstruction.
                configured = profile.get('slot_policy') or {}
                pss=configured.get('pss_memory_accounting',True)
                backfill=configured.get('dynamic_cold_q3_backfill',True)
                compile_backfill = configured.get('dynamic_cold_compile_backfill', backfill)
                if any(type(value) is not bool for value in (pss, backfill, compile_backfill)):
                    raise ValueError('Invalid PSS/backfill resource policy')
                self.profile['slot_policy'].update(pss_memory_accounting=pss,
                    dynamic_cold_q3_backfill=pss and backfill,
                    dynamic_cold_compile_backfill=pss and compile_backfill)
            sizing = (plan['round'].get('executor', {}).get('distributed', {}).get('pbs') or {}).get('allocation_sizing', {})
            q3_memory = sizing.get('q3_startup_memory_bytes_per_task')
            if not live_headroom and type(q3_memory) is int and q3_memory > 0:
                self.profile['slot_policy']['q3_trial_memory_bytes'] = q3_memory
            if plan['round'].get('hchain'):
                self.profile['slot_policy'].update(mixed_cold_preparation_trials=True,
                    mixed_hchain_compile_shape_trials=True,
                    preparation_trial_memory_bytes=plan['settings'].get('memory_bytes_per_task') or 0)
        self.directory = Path(directory)/'offline-search'
        if self.independent:
            durable = Path(profile['pbs']['independent_root']).resolve()
            policy = profile.get('storage_limit')
            if policy and not any(durable.is_relative_to(Path(root).resolve()) for root in policy['roots']):
                raise ValueError('PBS independent workspace is outside its storage quota')
            self.directory = durable
        scratch = os.environ.get('PBS_JOBFS') or os.environ.get('TMPDIR')
        self.parts_dir = (Path(scratch)/('rpe-'+plan['run_id']+'-'+Path(directory).name)/'parts'
                          if scratch and Path(scratch).is_dir() else None)
        if self.independent:
            # A new allocation opens the same durable checkpoints, not a
            # fresh scientific run. PBS nodes share this owned run directory.
            self.parts_dir = self.directory/'parts'
        self.process = None
        self.part = None
        self.popen = popen
        self.cursor = 0
        self.retry_after = {}
        self.input_holds = {}
        self.validated_entry = None
        self.environment = None
        self.recheck_at = 0.
        self.next_export_at = 0.
        self.storage_ready = self.independent or not bool(profile.get('storage_limit'))
        self.controller_rollover_path = None
        # Several lanes of one worker share the allocation; each lane has its
        # own live controller rollover record.
        self.lane = lane
        self.allocation_path = Path(directory)
        self.actual_allocation = resources.get('actual') or {}
        if self.independent:
            pointer = Path(directory)/'offline-search'
            pointer.mkdir(parents=True, exist_ok=True)
            atomic(pointer/'INDEPENDENT.json', dict(root=str(self.directory)))
            if (profile['pbs'].get('offline_common_controller') is True
                    and not uses_fixed_h2_shot_grid(plan)):
                self.controller_rollover_path = Path(directory)/lane_rollover_name(lane)
                self._record_controller_rollover('READY')
        self.revision = 0
        if self.independent:
            self.revision = self.shared_revision()
        else:
            self.revision = export_count(self.directory)
            coverage = self.directory/'COVERAGE.json'
            if coverage.exists():
                self.revision += read(coverage)['changes']

    def shared_revision(self):
        if not self.independent:
            return self.revision
        manifest = self.directory/'RESULTS.json'
        if not manifest.is_file():
            manifest = self.directory/'RESULTS.sqlite3'
        coverage = self.directory/'COVERAGE.json'
        def cached_revision(path, field, load):
            try:
                info = path.stat()
                version = (str(path),info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns)
            except FileNotFoundError:
                version = None
            saved = getattr(self,field,None)
            if saved is None or saved[0] != version:
                saved = version, load() if version is not None else 0
                setattr(self,field,saved)
            return saved[1]
        # A coverage-only update must not parse a growing RESULTS.json or
        # wait for its SQLite writer again; both are advisory revisions.
        return (cached_revision(manifest,'_manifest_revision_cache',lambda:export_count(self.directory))
                + cached_revision(coverage,'_coverage_revision_cache',lambda:read(coverage).get('changes',0)))

    def pending(self):
        return any(not (self.parts_dir/p['id']/'SEARCH_TERMINATION.json').is_file()
                   and not (self.independent and partition_handed_off(self.plan,p,self.parts_dir/p['id']))
                   for p in self.parts) if self.parts_dir is not None else True

    def _entry(self):
        if self.validated_entry is None:
            settings = self.plan['settings']
            root = Path(settings['code_root'])
            revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root,
                                               text=True, timeout=10).strip()
            filename = 'run_rpe_method_optimizer.py' if self.plan['round'].get('hchain') else 'run_rpe_schedule_search.py'
            entry = root/'scripts'/filename
            if revision != settings['source'] or not entry.is_file():
                raise ValueError('PBS continuation optimizer deployment differs')
            # Preparation publishes relative Git locators. An independent
            # run must therefore have its parts inside a checkout, not beside
            # the fixed runtime. One sparse shared-object checkout per durable
            # run retains all block checkpoints and keeps evidence in quota.
            if self.independent and not self.directory.resolve().is_relative_to(root.resolve()):
                entry = self._durable_entry(root, settings['source'])
            fixed_repositories = fixed_validation_repositories(self.plan) if self.independent else settings.get('input_repositories', ())
            repositories = [root, entry.parents[1], *fixed_repositories]
            if common_root := common_controller_root(self.plan, self.profile):
                if common_root not in repositories:
                    repositories.append(common_root)
            self.environment = input_environment(repositories)
            if self.independent:
                fixed = input_environment([root, *fixed_repositories], include_inherited=False)
                self.environment['RPE_PBS_FIXED_INPUT_GIT_ALTERNATES'] = fixed['GIT_ALTERNATE_OBJECT_DIRECTORIES']
            self.environment['RPE_PBS_FIXED_PATH_MAP'] = json.dumps(settings.get('path_map',{}))
            self.validated_entry = entry
        return self.validated_entry

    def _durable_entry(self, source_root, revision):
        root = self.directory.resolve()
        root.mkdir(parents=True, exist_ok=True)
        paths = ('scripts', 'src', 'tools', 'configs', 'schemas', 'pyproject.toml',
                 'requirements.txt', 'requirements-gpu.txt', 'setup.py', 'setup.cfg')
        def git(*args, **kwargs):
            return subprocess.run(['git', '-C', str(root), *args], check=True,
                                  capture_output=True, text=True, timeout=120, **kwargs).stdout.strip()
        with (root/'RUNTIME.lock').open('a+b') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (root/'.git').exists():
                git('init', '--quiet')
            source_objects = subprocess.check_output(['git', '-C', str(source_root), 'rev-parse',
                '--path-format=absolute', '--git-path', 'objects'], text=True, timeout=10).strip()
            alternate = root/'.git/objects/info/alternates'
            alternate.parent.mkdir(parents=True, exist_ok=True)
            if not alternate.exists():
                alternate.write_text(source_objects+'\n')
            head = subprocess.run(['git','-C',str(root),'rev-parse','--verify','HEAD'],
                                  capture_output=True, text=True, timeout=10)
            if head.returncode:
                # A portable runtime may lack unrelated historical blobs.
                # Keep SOURCE as parent but index only its exact code trees.
                tree = git('mktree', input=git('ls-tree', revision, '--', *paths)+'\n')
                base = git('-c','user.name=RPE worker','-c','user.email=rpe-worker@localhost',
                           'commit-tree',tree,'-p',revision,'-m','Portable evidence checkout')
                git('checkout','--detach',base)
                atomic(root/'PORTABLE_SOURCE.json', {'source':revision,'evidence_base':base})
            elif git('diff','--name-only',revision,'--',*paths):
                raise ValueError('Durable PBS optimizer code differs from fixed SOURCE')
            if git('ls-files','--others','--exclude-standard','--',*paths):
                raise ValueError('Unexpected durable PBS optimizer files')
        entry = root/'scripts'/('run_rpe_method_optimizer.py' if self.plan['round'].get('hchain') else 'run_rpe_schedule_search.py')
        if not entry.is_file():
            raise ValueError('Durable PBS optimizer entry missing')
        return entry

    def _record_controller_rollover(self, status, **detail):
        from .rpe_pbs_attempt_control import CONTROLLER_ROLLOVER_PROTOCOL

        record = dict(protocol=CONTROLLER_ROLLOVER_PROTOCOL, status=status,
                      source=self.profile['pbs']['worker_source'],
                      worker_root=self.profile['pbs']['worker_root'], **detail)
        atomic(self.controller_rollover_path, record)
        self.controller_rollover_record = record

    def request_stop(self, *, controller_rollover=None, release_update=None):
        if self.part is not None and not (self.part/'STOP_REQUESTED.json').exists():
            from .rpe_q3_timing import stamp
            clock=stamp()
            marker = dict(reason='PBS_BLOCK_HANDOFF' if self.independent else 'PBS_OFFLINE_HANDOFF',
                          requested_epoch=clock['epoch'], clock_id=clock['clock_id'])
            if controller_rollover is not None:
                marker['controller_rollover'] = controller_rollover
            if self.independent and isinstance(release_update, dict) and release_update.get('worker_source'):
                # The same RUN continues from this package's ledger after a
                # same-reservation release; its controller need not rewrite
                # the full report before it exits (release_handoff_requested).
                marker['release_update'] = dict(source=release_update['worker_source'])
            try:
                atomic(self.part/'STOP_REQUESTED.json', marker, publish_once=True)
            except FileExistsError:
                pass  # Preserve a STOP published by another caller during this write.

    def _allocation(self):
        return getattr(self, 'allocation_path', None) or self.controller_rollover_path.parent

    def _rollover_scope(self, update):
        from .rpe_pbs_attempt_control import CONTROLLER_ROLLOVER_PROTOCOL

        return dict(protocol=CONTROLLER_ROLLOVER_PROTOCOL,
                    allocation=str(self._allocation()), source=update['worker_source'])

    def _recover_orphaned_poller(self):
        """Ask an ended reservation's poller to release this package cooperatively."""
        if (not getattr(self, 'controller_rollover_path', None) or self.part is None
                or time.monotonic() < getattr(self, 'next_poller_recovery_at', 0)):
            return
        self.next_poller_recovery_at = time.monotonic()+30
        part = self.part
        try:
            if (self._rollover_stopped() or (part/'STOP_REQUESTED.json').exists()
                    or (part/'SEARCH_TERMINATION.json').exists()):
                return
            endpoint = read(part/'distributed'/'ENDPOINT.json')
            if endpoint.get('pid') != self.process.pid or endpoint.get('local_poll_ready'):
                return
            if not poller_lock_held(part/'worker'/'WORKER.lock'):
                return
            owner = saved_poller_owner(part)
            job, clock = owner.get('pbs_job_id'), owner.get('clock_id')
            if not isinstance(job, str) or not job or not clock or job == os.environ.get('PBS_JOBID'):
                return
            allocations = self._allocation().parent
            token = owner.get('allocation')
            if token is not None and (not isinstance(token, str) or Path(token).name != token
                                      or token in ('', '.', '..')):
                return
            candidates = [allocations/token] if token else allocations.iterdir()
            matches = []
            for allocation in candidates:
                start = allocation/'SESSION_START.json'
                if start.is_file() and read(start).get('job_id') == job:
                    matches.append(allocation)
            if len(matches) != 1:
                return
            prior = matches[0]
            scope = self._rollover_scope(self.profile['pbs'])
            if (read(prior/'STATE.json').get('clock_id') != clock
                    or read(prior/'CONTROLLER_ROLLOVER.json').get('protocol') != scope['protocol']
                    or not poller_allocation_ended(prior, job)
                    or queue_has_owned_work(ledger_path(part, write=False))):
                return
            if (self._rollover_stopped() or not poller_lock_held(part/'worker'/'WORKER.lock')
                    or saved_poller_owner(part) != owner):
                return
            scope.update(allocation=str(prior), orphaned_poller_job=job)
            self.request_stop(controller_rollover=scope)
        except (OSError, ValueError, sqlite3.OperationalError):
            # Lock ownership, queue startup and receipt publication can race.
            # Missing or unreadable evidence leaves ordinary admission in place.
            return

    def _rollover_queue_owners_match(self, predecessor_pid):
        """Read only the live owners once, while neither controller nor poller can write."""
        from .rpe_pbs_attempt_control import IDENTITY, INTERRUPTED, OWNER, REQUEST
        from .rpe_q3_timing import stamp
        from .rpe_q3_worker import process_alive, safe_id

        part = self.part
        distributed = part/'distributed'
        allocation = self._allocation().resolve()
        try:
            if (allocation/'SESSION_END.json').exists():
                return False
            pilot = read(allocation/'ALLOCATION.json')
            endpoint = read(distributed/'ENDPOINT.json')
            daemon = read(distributed/'LOCAL_DAEMON.json')
            poller_exit = read(distributed/'LOCAL_WORKER_EXIT.json')
            if (not pilot.get('job_id') or endpoint.get('pid') != predecessor_pid
                    or type(daemon.get('pid')) is not int or daemon['pid'] <= 0
                    or poller_exit != dict(pid=daemon['pid'], controller_pid=predecessor_pid,
                                          returncode=0, reason='CONTROLLER_ROLLOVER')):
                return False
            queue = ledger_path(part, write=False)
            with closing(sqlite3.connect(queue.resolve().as_uri()+'?mode=ro', uri=True, timeout=1)) as db:
                owners = db.execute("""SELECT job_id,attempt_id,request_sha256,host_id,state FROM jobs
                    WHERE state IN ('ASSIGNED','STARTING','RUNNING','COMPLETED_PENDING_TRANSFER')
                       OR state='UNKNOWN' AND (json_extract(detail,'$.resource_released') IS NOT 1
                                             OR json_extract(detail,'$.collection_retry_pending') IS 1)
                    """).fetchall()
            clock = stamp()['clock_id']
            for job, attempt_id, sha, host, queue_state in owners:
                path = part/'worker'/safe_id(job)/safe_id(attempt_id)
                identity = dict(zip(IDENTITY, (job, attempt_id, sha)))
                assignment = read(path/'ASSIGNMENT.json')
                if (host != 'local' or assignment.get('host_id') != host
                        or any(assignment.get(k) != v for k, v in identity.items())
                        or digest(assignment['request']) != sha
                        or (path/REQUEST).exists() or (path/INTERRUPTED).exists()):
                    return False
                state = read(path/'WORKER_STATE.json')['state']
                if queue_state == state == 'ASSIGNED':
                    if any((path/name).exists() for name in
                           (OWNER,'SUPERVISOR_STARTED.json','SUPERVISOR_LAUNCH.json',
                            'WORKER_LAUNCH.json','PROCESS_RETURN.json')):
                        return False
                    continue  # The durable request can be delivered under the same attempt ID.
                if (queue_state == 'UNKNOWN'
                        or state not in ('STARTING','RUNNING','COMPLETED_PENDING_TRANSFER','TRANSFERRED')):
                    return False
                owner = read(path/OWNER)
                started = read(path/'SUPERVISOR_STARTED.json')
                pid = owner.get('supervisor_pid')
                expected = dict(identity, allocation_dir=str(allocation), token=allocation.name,
                                pbs_job_id=pilot['job_id'], clock_id=clock)
                if (any(owner.get(k) != v for k, v in expected.items()) or type(pid) is not int or pid <= 0
                        or started.get('pid') != pid or started.get('session_id') != pid
                        or not (process_alive(pid, path) or (path/'PROCESS_RETURN.json').is_file())):
                    return False
        except sqlite3.OperationalError as error:
            if sqlite_busy(error):
                raise  # The existing control loop backs off and checks again.
            return False
        except (OSError, ValueError, TypeError, AttributeError, KeyError, sqlite3.DatabaseError):
            return False
        return True

    def _advance_controller_rollover(self, update, *, runnable, batch):
        """Switch the queue owner inside the same PBS session and package lock."""
        from . import rpe_pbs_attempt_control as attempt_control

        status = self.controller_rollover_record
        if status.get('update') == update and status['status'] == 'HOLD':
            return True
        pbs = self.profile['pbs']
        if status.get('update') == update and status['status'] in ('STARTING', 'ACTIVE'):
            if status['status'] == 'STARTING':
                if self.process is None and self.part is not None:
                    if runnable and time.monotonic() >= self.recheck_at:
                        self._start_rollover_part(update, batch)
                    return True
                if self.process is None:
                    return False  # No local package was running when the request arrived.
                endpoint = self.part/'distributed'/'ENDPOINT.json'
                daemon = self.part/'distributed'/'LOCAL_DAEMON.json'
                if self.process.poll() is not None:
                    self._record_controller_rollover('HOLD', update=update, reason='SUCCESSOR_CONTROLLER_EXITED')
                    return True
                observed = read(endpoint) if endpoint.is_file() else {}
                if (observed.get('pid') == self.process.pid and observed.get('local_poll_ready') is True and daemon.is_file()
                        and read(daemon).get('worker_script') ==
                        str(Path(pbs['worker_root'])/'scripts/run_rpe_q3_worker.py')):
                    self._record_controller_rollover('ACTIVE', update=update,
                        started_epoch=status['started_epoch'], part=self.part.name,
                        **{k: status[k] for k in ('recovered_queue_contention',) if k in status})
            return False
        if (status.get('update') not in (None, update) and status['status'] not in ('READY', 'ACTIVE')):
            raise ValueError('Another controller release is in progress')
        scope = self._rollover_scope(update)
        recovered_queue_contention = False
        if self.part is not None:
            if status['status'] != 'DRAINING':
                self._record_controller_rollover('DRAINING', update=update)
            self.request_stop(controller_rollover=scope)
            marker = read(self.part/'STOP_REQUESTED.json')
            if marker.get('reason') != 'PBS_BLOCK_HANDOFF' or marker.get('controller_rollover') != scope:
                self._record_controller_rollover('HOLD', update=update, reason='PART_HAS_ANOTHER_STOP')
                return True
            predecessor = self.process
            if predecessor is not None:
                code = predecessor.poll()
                if code is None:
                    return True
                if code and code != getattr(attempt_control, 'CONTROLLER_QUEUE_BUSY_EXIT', None):
                    self.process = None
                    self._record_controller_rollover('HOLD', update=update, reason='PREDECESSOR_CONTROLLER_EXITED')
                    return True
            # The retired poller must finish any writes to the existing
            # spool. The supervisors use their own per-attempt locks.
            spool_lock = self.part/'worker'/'WORKER.lock'
            if self._rollover_stopped() or not runnable or time.monotonic() < self.recheck_at:
                return True
            if spool_lock.is_file():
                with spool_lock.open('r+b') as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        return True
                    if predecessor is not None and code:
                        recovered_queue_contention = self._rollover_queue_owners_match(predecessor.pid)
            if predecessor is not None and code and not recovered_queue_contention:
                self.process = None
                self._record_controller_rollover('HOLD', update=update, reason='PREDECESSOR_QUEUE_OWNERS_UNVERIFIED')
                return True
            self.process = None
        pbs.update(worker_source=update['worker_source'], worker_root=update['worker_root'])
        self._record_controller_rollover('STARTING', update=update, started_epoch=time.time(),
            **({'recovered_queue_contention': True} if recovered_queue_contention else {}))
        if self.part is None:
            # Standard admission will claim the next eligible package.
            self.recheck_at = 0.
            return False
        self._start_rollover_part(update, batch)
        return True

    def _rollover_stopped(self):
        # Older fixed independent PLANs stop by per-session CONTROL, while
        # newer plans can also share one STOP across the molecule.
        if (self.directory/'STOP_REQUESTED.json').exists():
            return True
        allocation = (self.profile.get('pbs') or {}).get('allocation_dir')
        if allocation is None:
            return False
        control = Path(allocation)/'CONTROL.json'
        return (control.is_file() and read(control).get('stop') is True)

    def _start_rollover_part(self, update, batch):
        if self._rollover_stopped():
            return
        stop = self.part/'STOP_REQUESTED.json'
        marker = read(stop) if stop.is_file() else {}
        if marker.get('reason') != 'PBS_BLOCK_HANDOFF' or marker.get('controller_rollover') != self._rollover_scope(update):
            self._record_controller_rollover('HOLD', update=update, reason='PART_HAS_ANOTHER_STOP')
            return
        if (self.part/'SEARCH_TERMINATION.json').exists():
            # Another package would not account for this package's detached
            # work. Only release the claim after the established owner check.
            if not held_methods_quiescent(self.part, None):
                self._record_controller_rollover('HOLD', update=update, reason='FINISHED_PACKAGE_HAS_OWNERS')
                return
            self.claim.close()
            self.claim, self.part = None, None
            self.recheck_at = 0.
            return
        part = next(item for item in self.parts if item['id'] == self.part.name)
        started = self._start_part(self.part, part, batch, rollover_marker=marker)
        if started is None:
            self.recheck_at = time.monotonic()+5  # the predecessor's report is still being read
        elif not started:
            self._record_controller_rollover('HOLD', update=update, reason='SUCCESSOR_CONTROLLER_HELD')

    def _settled_release_child(self):
        """Only a quiescent, explicitly version-draining independent child."""
        if not self.independent or self.part is None:
            return False
        try:
            allocation = Path(self.profile['pbs']['allocation_dir'])
            control = read(allocation/'CONTROL.json')
            update = control.get('transport_release_update')
            if (control.get('stop') is not True or not isinstance(update,dict)
                    or not update.get('worker_source') or not update.get('worker_root')
                    or (self.directory/'STOP_REQUESTED.json').exists()
                    or read(self.part/'STOP_REQUESTED.json').get('reason') != 'PBS_BLOCK_HANDOFF'):
                return False
            queue = ledger_path(self.part, write=False)
            if not queue.is_file():
                return False
            with closing(sqlite3.connect(queue.as_uri()+'?mode=ro',uri=True,timeout=1)) as db:
                rows=db.execute("SELECT job_id,method,state,attempt_id,request_sha256,detail,request FROM jobs "
                    "WHERE state IN ('ASSIGNED','STARTING','RUNNING','COMPLETED_PENDING_TRANSFER','UNKNOWN')").fetchall()
            from .rpe_pbs_release_interruption import (
                release_compile, release_signal, preparation_outputs_absent, release_prelaunch_proof)
            for job,method,state,attempt,sha,detail,raw_request in rows:
                if state != 'UNKNOWN' or not attempt:
                    return False
                detail=json.loads(detail)
                worker=self.part/'worker'/job/attempt
                row = dict(job_id=job,method=method,state=state,attempt_id=attempt,request_sha256=sha,detail=detail)
                if release_prelaunch_proof(worker,row,allocation):
                    with (worker/'WORKER_PROCESS.lock').open('rb') as lock:
                        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    continue
                if method.startswith('PREPARATION:'):
                    row=dict(method=method,request=json.loads(raw_request))
                    if (not (release_compile(row) or release_signal(row)) or not preparation_outputs_absent(row,worker)
                            or detail.get('reason')!='OPERATOR_PBS_ATTEMPT_STOP'):
                        return False
                marker=read(worker/'PBS_RELEASE_HANDOFF_RETRY.json')
                owner=marker['owner']
                proof=detail.get('pbs_attempt_exit') or {}
                worker_state=read(worker/'WORKER_STATE.json')
                interruption=read(worker/'PBS_ATTEMPT_INTERRUPTED.json')
                receipt=read(worker/'PROCESS_RETURN.json')
                # This module may be bundled alongside an older fixed
                # checkout whose recovery helper does not know shell exit
                # statuses. The exact release marker and owner proof below
                # remain mandatory for either representation.
                code, sig = receipt.get('returncode'), receipt.get('signal')
                stopped_receipt = ((code is None and type(sig) is int and sig in (2,9,15))
                                   or (sig is None and type(code) is int and code in (130,137,143)))
                if (marker.get('release_update')!=update or detail.get('resource_released') is not True
                        or detail.get('collection_retry_pending')
                        or proof.get('session_ended') is not True or proof.get('operator_stop') is not True
                        or any(proof.get(k)!=v for k,v in owner.items())
                        or owner.get('job_id')!=job or owner.get('attempt_id')!=attempt
                        or owner.get('request_sha256')!=sha or owner.get('allocation_dir')!=str(allocation)
                        or worker_state.get('state')!='UNKNOWN'
                        or worker_state.get('detail',{}).get('resource_released') is not True
                        or worker_state.get('detail',{}).get('pbs_attempt_exit')!=proof
                        or interruption.get('action')!='SIGNAL_ADAPTER_GROUP'
                        or any(interruption.get(k)!=v for k,v in owner.items())
                        or not stopped_receipt
                        or receipt.get('automatic_retry') is not False):
                    return False
                with (worker/'WORKER_PROCESS.lock').open('rb') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            return True
        except (OSError,ValueError,KeyError,TypeError,sqlite3.Error,AttributeError):
            return False

    def _defer_release_export(self, part, update):
        """A same-RUN release keeps the authoritative ledger in place.

        Return None for the ordinary final export path, False for a transient
        lock/queue wait, and True after publishing nonterminal coverage. A
        completed scientific block still requires the ordinary final export.
        """
        if (not self.independent or not isinstance(update,dict)
                or not update.get('worker_source') or not update.get('worker_root')
                or (part/'SEARCH_TERMINATION.json').exists()):
            return None
        worker_relinquished = False
        process = getattr(self, 'process', None)
        if update.get('handoff_completed_preparations') is True and process is not None and process.poll() is not None:
            # Receipt settlement and retirement belong to inventory after
            # the keeper ends. The old side has no final export to await.
            try:
                worker_exit = read(part/'distributed/LOCAL_WORKER_EXIT.json')
                endpoint = read(part/'distributed/ENDPOINT.json')
                worker_relinquished = (worker_exit['reason'] == 'RELEASE_PENDING_Q3_HANDOFF'
                    and worker_exit['returncode'] == 0 and worker_exit['controller_pid'] == endpoint['pid'] == process.pid)
            except (OSError, ValueError, TypeError, KeyError):
                pass
        if not worker_relinquished and not self._settled_release_child():
            return None
        allocation = Path(self.profile['pbs']['allocation_dir'])
        try:
            control = read(allocation/'CONTROL.json')
            if control.get('stop') is not True or control.get('transport_release_update') != update:
                return None
            with (self.directory/'EXPORT.lock').open('a+b') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                control = read(allocation/'CONTROL.json')
                if ((part/'SEARCH_TERMINATION.json').exists()
                        or (self.directory/'STOP_REQUESTED.json').exists()
                        or control.get('stop') is not True or control.get('transport_release_update') != update):
                    return None
                queue = ledger_path(part, write=False)
                counts = {}
                with self._export_ledger(part, queue) as db:
                    for method,state,total in db.execute('SELECT method,state,count(*) FROM jobs GROUP BY 1,2'):
                        counts.setdefault(method,{})[state] = total
                # The ordinary final inventory independently checks ownership
                # and the raw accepted evidence. This is deliberately NOT
                # terminal or export-reconciled coverage.
                path = self.directory/'COVERAGE.json'
                status = read(path) if path.is_file() else dict(changes=0,parts={})
                previous = status['parts'].get(part.name,{})
                observed = dict(counts=counts,termination=None,
                    export_hold='SAME_RUN_RELEASE_EXPORT_DEFERRED')
                for name in ('reports','report_revision','block_report_format','block_status'):
                    if name in previous:
                        observed[name]=previous[name]
                if previous != observed:
                    status['parts'][part.name] = observed
                    status['changes'] += 1
                    atomic(path,status)
                    self.revision += 1
                return True
        except (BlockingIOError, TimeoutError):
            return False
        except sqlite3.OperationalError as error:
            if sqlite_busy(error):
                return False
            raise
        except (OSError, ValueError, KeyError, TypeError):
            return None  # Fall back to ordinary export, never claim reconciliation.

    def _fast_release_interruptions(self, now, update):
        """Each compute node initiates only its own approved release stops."""
        if (not isinstance(update,dict) or not any(k in update for k in ('q3_drain_grace_seconds','compile_drain_grace_seconds'))
                or not self.independent or self.part is None
                or (self.directory/'STOP_REQUESTED.json').exists()):
            return False
        from .rpe_pbs_release_interruption import release_q3_grace, request_part_interruptions
        grace=release_q3_grace(update)
        compile_grace=update.get('compile_drain_grace_seconds')
        graces=[v for v in (grace,compile_grace) if type(v) is int and v>=0]
        if not graces:
            return False
        since=getattr(self,'release_q3_since',None)
        if since is None:
            self.release_q3_since=since=now
        if now-since<min(graces) or now<getattr(self,'release_q3_check',0):
            return True
        self.release_q3_check=now+5
        allocation=Path(self.profile['pbs']['allocation_dir'])
        try:
            if compile_grace is None:
                request_part_interruptions(self.part,allocation.parents[1],
                    {self.profile['host_id']:allocation.name},update)
            else:
                request_part_interruptions(self.part,allocation.parents[1],
                    {self.profile['host_id']:allocation.name},update,
                    include_q3=grace is not None and now-since>=grace,
                    include_compile=now-since>=compile_grace)
        except (OSError,ValueError,KeyError,TypeError,sqlite3.Error):
            pass  # Exact evidence is required; a transient failure is retried.
        return True

    def _release_child_only_tracker(self):
        """Inspect only the tracked controller's own remaining children."""
        try:
            root=Path('/proc')/str(self.process.pid)
            if root.stat().st_uid!=os.getuid():
                return False
            def children(process):
                result=set()
                for thread in (process/'task').iterdir():
                    result.update((thread/'children').read_text().split())
                return result
            for name in children(root):
                child=Path('/proc')/name
                fields=(child/'stat').read_text().rsplit(')',1)[1].split()
                if fields[0]=='Z':
                    continue
                if (fields[0]=='D' or child.stat().st_uid!=os.getuid()
                        or int(fields[1])!=self.process.pid
                        or b'multiprocessing.resource_tracker import main' not in (child/'cmdline').read_bytes()
                        or children(child)):
                    return False
            return True
        except (OSError,ValueError,TypeError,AttributeError,IndexError):
            return False

    def _interrupt_idle_release_child(self, now, *, idle_grace=60):
        """Use the parent's original Popen, never a guessed PID or group.

        Allow ordinary stop/report completion first. If a quiescent old
        controller continues optional history/selector work, request its normal
        KeyboardInterrupt cleanup. The keeper still must reap every child
        and persist SESSION_END before any successor is attachable.
        """
        if getattr(self,'release_idle_terminated',False) or now < getattr(self,'release_idle_check',0):
            return
        self.release_idle_check=now+5
        if not self._settled_release_child():
            self.release_idle_since=None
            return
        if getattr(self,'release_idle_signalled',False):
            # On old controller paths SIGINT may remove its poller/pool but
            # leave a quiescent controller waiting on the resource tracker.
            # Use only the parent's tracked Popen, never a guessed PID.
            signalled_at=getattr(self,'release_idle_signal_at',now)
            if now-signalled_at>=30 and self._release_child_only_tracker():
                try:
                    if self.process.poll() is None and self._settled_release_child() and self._release_child_only_tracker():
                        self.process.send_signal(signal.SIGTERM)
                        self.release_idle_terminated=True
                except ProcessLookupError:
                    pass
            return
        since=getattr(self,'release_idle_since',None)
        if since is None:
            self.release_idle_since=now
        elif now-since>=idle_grace:
            # Recheck on this iteration, immediately before the signal.
            try:
                if self.process.poll() is None:
                    self.process.send_signal(signal.SIGINT)
                    self.release_idle_signalled=True
                    self.release_idle_signal_at=now
            except ProcessLookupError:
                pass

    def reserve_storage(self, storage):
        if self.storage_ready or self.parts_dir is None:
            return
        used, limit = storage.get('used_bytes'), storage.get('limit_bytes')
        if type(used) is not int or type(limit) is not int or limit <= used:
            return
        # The durable result is a second copy, so reserve up to the scratch
        # allowance for it within the last verified remaining host budget.
        remaining = (limit-used)//2
        if remaining:
            self.profile['storage_limit'] = dict(limit_bytes=remaining, roots=[str(self.parts_dir)],
                                                 sample_path=str(self.parts_dir/'STORAGE_USAGE.json'))
            self.storage_ready = True

    def _input_revision(self, part, *, child_exit=False):
        # Use the logical queue revision rather than WAL mtime: opening a new
        # process or checkpointing SQLite is not evidence of new inputs.
        db = ledger_path(part, write=False)
        queue = None
        owned = []
        if db.is_file():
            try:
                from contextlib import closing
                with closing(sqlite3.connect(db.resolve().as_uri()+'?mode=ro', uri=True, timeout=1)) as connection:
                    queue = connection.execute('SELECT max(sequence) FROM events').fetchone()[0]
                    if child_exit:
                        owned = connection.execute(
                            "SELECT job_id,attempt_id FROM jobs WHERE host_id='local' AND attempt_id IS NOT NULL "
                            "AND state IN ('ASSIGNED','STARTING','RUNNING','UNKNOWN','COMPLETED_PENDING_TRANSFER') "
                            "ORDER BY job_id").fetchall()
            except sqlite3.OperationalError as error:
                if not sqlite_busy(error):
                    raise
                return None  # Do not reopen a held block on an unknown revision.
        paths = (saved_report_path(part/'ROUND_RESULT.json'), part/'KAPPA_STATE.json',
                 part/'ROUND.json', part/'PROBLEM.json')
        if child_exit:
            # An orphaned worker can finish before its controller records a new event.
            paths += tuple(part/'worker'/job/attempt/name for job, attempt in owned
                           for name in ('WORKER_STATE.json','PROCESS_RETURN.json','WORKER_COLLECT_RETURN.json'))
        revision = [queue]
        for path in paths:
            try:
                stat = path.stat()
            except FileNotFoundError:
                revision.append(None)
            else:
                revision.append([stat.st_mtime_ns, stat.st_size])
        return revision

    def _child_exit(self, part, code):
        if (part/'SEARCH_TERMINATION.json').is_file() or (part/'STOP_REQUESTED.json').is_file():
            return
        path = part/'BLOCK_STATUS.json'
        current = read(path) if path.is_file() else {}
        revision = self._input_revision(part, child_exit=True)
        reasons = []
        if saved_report_path(part/'ROUND_RESULT.json').is_file() or resume_checkpoint(part/'ROUND_RESULT.json') is not None:
            methods = saved_round_methods(part)
            reasons = (['ROUND_RESULT_SUMMARY_PENDING'] if methods is None else
                       sorted({row['stop_reason'] for row in methods.values() if row.get('stop_reason')}))
        diagnostic = ''
        if code and (part/'OFFLINE.log').is_file():
            with (part/'OFFLINE.log').open('rb') as log:
                log.seek(max(0, log.seek(0, os.SEEK_END)-4096))
                lines = log.read().decode(errors='replace').splitlines()
                diagnostic = next((line.strip()[:512] for line in reversed(lines) if line.strip()), '')
        signature = [code, reasons, diagnostic, revision[0] if revision else None]
        failures = current.get('child_failures', 0) + 1 if signature == current.get('child_exit') else 1
        state = 'CHILD_EXIT_RETRY' if code and failures < 2 else 'WAITING_FOR_CHILD_INPUT'
        atomic(path, dict(status=state, child_failures=failures, child_exit=signature, input_revision=revision,
                          returncode=code, observed_epoch=time.time(),
                          allocation=(self.profile.get('pbs') or {}).get('allocation_dir')))

    def _input_wait_unchanged(self, part):
        status = part/'BLOCK_STATUS.json'
        if not status.is_file() or (part/'SEARCH_TERMINATION.json').is_file():
            return False
        saved = read(status)
        if saved.get('status') not in ('WAITING_FOR_INPUTS', 'WAITING_FOR_CHILD_INPUT') or 'input_revision' not in saved:
            return False
        if (saved.get('status') == 'WAITING_FOR_CHILD_INPUT' and saved.get('allocation') !=
                (self.profile.get('pbs') or {}).get('allocation_dir')):
            return False
        revision = self._input_revision(part, child_exit=saved['status'] == 'WAITING_FOR_CHILD_INPUT')
        return revision is None or revision == saved['input_revision']

    def _hold_input_wait(self, part):
        if (part/'SEARCH_TERMINATION.json').exists() or (part/'STOP_REQUESTED.json').exists():
            return
        result = saved_report_path(part/'ROUND_RESULT.json')
        state = part/'KAPPA_STATE.json'
        reasons = set()
        if result.is_file() or resume_checkpoint(part/'ROUND_RESULT.json') is not None:
            methods = saved_round_methods(part)
            if methods is None:
                return  # a large report is still being summarized off this thread
            reasons.update(r.get('stop_reason') for r in methods.values())
        if state.is_file():
            reasons.add((read(state).get('stop') or {}).get('reason'))
        if not reasons.intersection({'WAITING_FOR_INPUTS', 'SCOPE_HELD_INPUTS'}):
            return
        revision = self._input_revision(part)
        atomic(part/'BLOCK_STATUS.json', dict(status='WAITING_FOR_INPUTS',
            reasons=sorted(r for r in reasons if r), input_revision=revision))
        self.input_holds[part.name] = revision

    def _shared_stop_requested(self):
        if not self.independent:
            return False
        marker = self.directory/'STOP_REQUESTED.json'
        if not marker.exists():
            return False
        # Older fixed plans may lack the shared user STOP feature. A failed
        # Q3 selector index is a scientific RUN STOP for those plans too.
        return (self.plan['settings'].get('file_assignment_shared_stop') is True
                or read(marker).get('reason') == 'Q3_SELECTOR_REPLAY_INDEX_MISMATCH')

    def _selector_index_restart_held(self):
        return self.independent and (self.directory/'Q3_SELECTOR_INDEX_RESTART_HOLD.json').exists()

    def advance(self, *, disconnected, runnable, batch, stop=False, contact=None, release_update=None,
                controller_release=None, startup_storage_sample=None):
        stop = stop or self._shared_stop_requested()
        if (controller_release and not stop and not self._selector_index_restart_held()
                and getattr(self, 'controller_rollover_path', None)):
            if self._advance_controller_rollover(controller_release, runnable=runnable, batch=batch):
                return True
        if stop and self.process is None and self.claim is not None:
            self.claim.close()
            self.claim, self.part = None, None
        if self.process is not None:
            if stop or (not self.independent and not disconnected):
                self.request_stop(release_update=release_update if stop else None)
            code = self.process.poll()
            if code is None:
                fast=False
                if not stop and not controller_release:
                    self._recover_orphaned_poller()
                if stop:
                    now=time.monotonic()
                    fast=self._fast_release_interruptions(now,release_update)
                    if fast:
                        from .rpe_pbs_release_interruption import FAST_IDLE_GRACE_SECONDS
                        self._interrupt_idle_release_child(now,idle_grace=FAST_IDLE_GRACE_SECONDS)
                    else:
                        self._interrupt_idle_release_child(now)
                # The independent child saves raw results in its own queue.
                # During an explicit fast drain, do the normal export once
                # on exit instead of repeatedly rescanning large histories.
                if not fast and time.monotonic() >= self.next_export_at:
                    added = self.export(self.part, max_seconds=8) if self.independent else self.export(self.part)
                    if added is None:
                        # A sibling is exporting; do not block the worker
                        # control/STOP loop behind an optional export lock.
                        self.next_export_at = time.monotonic()+3
                        return True
                    if self.independent:
                        self.record_coverage(self.part, nonblocking=True)
                        if not stop and not self._selector_index_restart_held():
                            self._rotate_waiting_part()
                    self.next_export_at = time.monotonic()+20
                return True
            rollover = getattr(self, 'controller_rollover_record', {})
            if (controller_release and not stop and rollover.get('update') == controller_release
                    and not held_methods_quiescent(self.part, None)):
                # A different package would omit this package's still-owned
                # attempts from admission. Retain this package and its ledger.
                self._record_controller_rollover('HOLD', update=controller_release,
                    reason='CONTROLLER_EXITED_WITH_OWNERS')
                return True
            if time.monotonic() < getattr(self, '_ledger_finish_retry', 0):
                return True
            try:
                self._finish_part_ledger(self.part, stop, release_update)
            except (OSError, sqlite3.OperationalError):
                self._ledger_finish_retry = time.monotonic()+5
                raise
            deferred = self._defer_release_export(self.part, release_update) if stop and release_update else None
            if deferred is False:
                return True  # retry only this ended child's lightweight coverage
            added = 0 if deferred else self.export(self.part)
            if self.independent and not stop:
                self._child_exit(self.part, code)
                if code == 0:
                    self._hold_input_wait(self.part)
            if not deferred:
                self.record_coverage(self.part)
            if added and not self.independent and not (self.part/'SEARCH_TERMINATION.json').exists():
                self.cursor = (self.cursor-1) % len(self.parts)
            if self.claim is not None:
                self.claim.close()
                self.claim = None
            if self.independent and not (self.part/'SEARCH_TERMINATION.json').exists():
                self.retry_after[self.part.name] = time.monotonic()+30
            self.process, self.part = None, None
        if stop and getattr(self, '_local_ledger_parts', ()):
            if time.monotonic() < getattr(self, '_ledger_finish_retry', 0):
                return True
            try:
                self._finish_idle_ledgers(release_update)
            except (OSError, sqlite3.OperationalError):
                self._ledger_finish_retry = time.monotonic()+5
                raise
            if self._local_ledger_parts:
                return True
        if (stop or self._selector_index_restart_held() or (self.independent and not partition_contact_valid(self.plan,contact))
                or (not self.independent and not disconnected) or not (runnable or startup_storage_sample)
                or self.parts_dir is None or not self.storage_ready
                or self.slots < 1
                or time.monotonic() < self.recheck_at):
            return False
        parts = self.parts
        first = self.cursor
        for offset in range(len(parts)):
            if self._shared_stop_requested() or self._selector_index_restart_held():
                return False
            index = (first + offset) % len(parts)
            part = parts[index]
            if time.monotonic() < self.retry_after.get(part['id'],0):
                continue
            path = self.parts_dir/part['id']
            if self._input_wait_unchanged(path):
                continue
            self.input_holds.pop(part['id'], None)
            if (path/'SEARCH_TERMINATION.json').exists():
                if self.independent:
                    coverage = self.directory/'COVERAGE.json'
                    known = read(coverage).get('parts', {}) if coverage.is_file() else {}
                    if not known.get(part['id'], {}).get('export_owner_reconciled'):
                        self.export(path)
                        self.record_coverage(path)
                continue
            if self.independent and lane_claimed(path):
                continue  # a sibling lane of this process owns it
            self.cursor = (index+1) % len(parts)
            path.mkdir(parents=True, exist_ok=True)
            if self.independent:
                claim = (path/'OWNER.lock').open('a+b')
                try:
                    fcntl.flock(claim, fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    claim.close()
                    continue
                self.claim = claim
                try:
                    handed_off=partition_handed_off(self.plan,part,path)
                except BaseException:
                    claim.close();self.claim=None;raise
                if handed_off:
                    claim.close();self.claim=None;continue
            try:
                startup = {'startup_storage_sample': startup_storage_sample} if not runnable else {}
                if self._start_part(path, part, batch, **startup):
                    return True
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                if self.independent:
                    atomic(path/'BLOCK_STATUS.json',dict(status='WAITING_FOR_FIXED_INPUT',reason=str(error)))
                    self.record_coverage(path)
                self.retry_after[part['id']] = time.monotonic()+30
                if self.claim is not None:
                    self.claim.close()
                    self.claim = None
                if not self.independent:
                    raise
            except BaseException:
                if self.claim is not None:
                    self.claim.close()
                    self.claim = None
                raise
        self.recheck_at = time.monotonic()+30
        return False

    def _rotate_waiting_part(self):
        """A blocked block must not monopolize a whole node."""
        if self.part is None or not any(p['id'] != self.part.name and
                not (self.parts_dir/p['id']/'SEARCH_TERMINATION.json').exists() for p in self.parts):
            return
        state = self.part/'KAPPA_STATE.json'
        hchain = self.part/'HCHAIN_IDLE_WAIT.json'
        try:
            wait = read(hchain)
        except FileNotFoundError:
            wait = None
        hchain_wait = isinstance(wait,dict) and wait.get('reason') == 'NO_RESERVED_WORK'
        if not hchain_wait and (not state.is_file() or not read(state).get('recovery_wait')):
            return
        database = ledger_path(self.part, write=False)
        if hchain_wait and not database.is_file():
            return
        if database.is_file():
            from contextlib import closing
            try:
                with closing(sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True,timeout=1)) as connection:
                    connection.execute('BEGIN')
                    if hchain_wait:
                        revision = connection.execute('SELECT COALESCE(max(sequence),0) FROM events').fetchone()[0]
                        if revision != wait.get('queue_revision') or not hchain.is_file():
                            return
                        live = connection.execute("SELECT 1 FROM jobs WHERE state IN ('QUEUED','ASSIGNED','STARTING','RUNNING',"
                            "'COMPLETED_PENDING_TRANSFER','UNKNOWN') LIMIT 1").fetchone()
                    else:
                        live, = connection.execute("SELECT count(*) FROM jobs WHERE state IN ('ASSIGNED','STARTING','RUNNING')").fetchone()
            except sqlite3.OperationalError as error:
                if not sqlite_busy(error):
                    raise
                return  # Ownership was not established; leave this block running.
            if live:
                return
        if self.independent:
            # A different block is useful only if it is currently eligible
            # for claim. Advisory lock check does not transfer its ownership.
            claimable=False
            for block in self.parts:
                if block['id']==self.part.name or time.monotonic()<getattr(self,'retry_after',{}).get(block['id'],0):continue
                path=self.parts_dir/block['id']
                if lane_claimed(path):continue
                if (path/'SEARCH_TERMINATION.json').exists() or self._input_wait_unchanged(path):continue
                path.mkdir(parents=True,exist_ok=True)
                try:
                    with (path/'OWNER.lock').open('a+b') as lock:
                        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        if (path/'CENTRAL_HANDOFF.json').is_file() and partition_handed_off(self.plan,block,path):continue
                        claimable=True;break
                except (OSError,ValueError):continue
            if not claimable:return
        self.request_stop()

    def _recover_fixed_input_failure(self, path, entry):
        """Archive a demonstrably pre-science block stop after its input is restored."""
        state = path/'KAPPA_STATE.json'
        if not self.independent or not state.is_file():
            return
        marker = path/'STOP_REQUESTED.json'
        if marker.is_file() and read(marker).get('reason') != 'PBS_BLOCK_HANDOFF':
            return
        stop = (read(state).get('stop') or {})
        message = str(stop.get('message',''))
        if stop.get('reason') != 'RUNTIME_EXCEPTION':
            return
        # A missing immutable Git commit is a technical input failure, not a
        # failed scientific evaluation. Only retry when the exact ref now resolves.
        import re
        match = re.search(r"'([0-9a-f]{40})\^\{commit\}'", message)
        if match:
            if subprocess.run(['git','-C',str(entry.parents[1]),'cat-file','-e',match.group(1)+'^{commit}'],
                              stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode:
                return
        elif 'not in the subpath' not in message or not path.resolve().is_relative_to(entry.parents[1].resolve()):
            return
        if any((path/'jobs').glob('*/*')) or any(path.rglob('SCIENTIFIC_STARTING.json')):
            return
        db = ledger_path(path, write=False)
        if db.is_file():
            with sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True) as connection:
                if connection.execute('SELECT 1 FROM jobs LIMIT 1').fetchone():
                    return
        archive = path/'technical-stop-history'/digest(stop)[:20]
        if archive.exists():
            return
        archive.mkdir(parents=True)
        for child in list(path.iterdir()):
            if child.name not in ('OWNER.lock','technical-stop-history'):
                child.rename(archive/child.name)
        atomic(path/'TECHNICAL_RECOVERY.json',dict(reason='FIXED_INPUT_RESTORED_BEFORE_SCIENCE',
                                                   archived=str(archive),original_stop=stop))

    def _controller_command(self, entry):
        """Run the common release against the fixed data checkout, or honor a legacy overlay."""
        command = [self.plan['settings']['interpreter'], '-B']
        if common_controller_root(self.plan, self.profile):
            return offline_controller_command(self.plan, self.profile['pbs'], entry.name,
                                              fixed_root=entry.parents[1])
        overlay = self.profile.get('pbs', {}).get('offline_controller_overlay')
        if not overlay:
            return command+[str(entry)]
        if overlay['base_source'] != self.plan['settings']['source']:
            raise ValueError('PBS controller overlay belongs to another fixed optimizer')
        files = overlay['modules']
        order = ('rpe_lock_profile', 'rpe_q3_timing', 'rpe_host_profiles', 'rpe_q3_resources', 'rpe_q3_recovery', 'rpe_q3_store',
                 'rpe_pbs_attempt_control', 'rpe_q3_coordinator', 'rpe_pbs_ended_handoff',
                 'rpe_preparation_artifacts', 'rpe_worker_storage', 'rpe_preparation_bridge',
                 'rpe_q3_memory', 'rpe_pbs', 'rpe_readiness_io', 'rpe_live_q3_readiness', 'rpe_plan_history_cache', 'rpe_optimizer_concurrent')
        if not {'rpe_q3_store','rpe_optimizer_concurrent'} <= set(files) <= set(order):
            raise ValueError('Unsupported PBS controller overlay modules')
        modules = []
        for name in order:
            if name not in files:
                continue
            item = files[name]
            path = Path(item['path'])
            if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
                raise ValueError('PBS controller overlay differs: '+name)
            modules.append((name,str(path)))
        bootstrap = (
            'import importlib.util,json,runpy,sys\n'
            'entry,root,modules=sys.argv[1:4]\n'
            'sys.argv=[entry,*sys.argv[4:]]\n'
            'sys.path.insert(0,root+"/src")\n'
            'import trottertracks\n'
            'for name,path in json.loads(modules):\n'
            '    spec=importlib.util.spec_from_file_location("trottertracks."+name,path)\n'
            '    module=importlib.util.module_from_spec(spec)\n'
            '    sys.modules[spec.name]=module\n'
            '    spec.loader.exec_module(module)\n'
            '    setattr(trottertracks,name,module)\n'
            'runpy.run_path(entry,run_name="__main__")')
        return command+['-c',bootstrap,str(entry),str(entry.parents[1]),json.dumps(modules)]

    def _finish_part_ledger(self, part, stop, release_update):
        if not self.independent or part not in getattr(self, '_local_ledger_parts', ()):
            return
        if not stop and not (part/'SEARCH_TERMINATION.json').exists():
            return
        from .rpe_pbs_ledger_lifecycle import close_local_ledger, drain_local_journal

        update = release_update or {}
        nfs = update.get('local_ledger') is False
        keep_local = (release_update and not nfs and self.profile['host_id'] not in update.get('retired_hosts', ())
                      and not (self.directory/'STOP_REQUESTED.json').exists())
        if keep_local:
            location = read_ledger_location(part)
            if location and location['state'] == 'ACTIVE':
                drain_local_journal(part, location)
        else:
            close_local_ledger(part, nfs=nfs)
        self._local_ledger_parts.discard(part)

    def _finish_idle_ledgers(self, release_update):
        for part in sorted(getattr(self, '_local_ledger_parts', ())):
            if lane_claimed(part):
                continue
            with (part/'OWNER.lock').open('a+b') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                self._finish_part_ledger(part, True, release_update)

    def _start_part(self, path, part, batch, *, rollover_marker=None, startup_storage_sample=None):
        stop_marker = path/'STOP_REQUESTED.json'
        if rollover_marker is not None and (not stop_marker.is_file() or read(stop_marker) != rollover_marker):
            return False
        if self.independent and stop_marker.is_file():
            release = read(stop_marker).get('controller_rollover')
            if release is not None:
                owner = Path(release['allocation'])
                orphan = release.get('orphaned_poller_job')
                if orphan:
                    allowed = (owner.parent == self.directory.parent/'allocations'
                               and poller_allocation_ended(owner, orphan)
                               and not poller_lock_held(path/'worker'/'WORKER.lock'))
                else:
                    allowed = (str(owner) == self.profile['pbs'].get('allocation_dir')
                               or (owner/'SESSION_END.json').is_file())
                if not allowed:
                    self.claim.close()
                    self.claim = None
                    return False
        entry = self._entry()
        held_methods = []
        if self.plan['round'].get('hchain') and (saved_report_path(path/'ROUND_RESULT.json').is_file()
                or resume_checkpoint(path/'ROUND_RESULT.json') is not None):
            outcomes = saved_round_methods(path)
            if outcomes is None:
                # A child process is reading a large report. Keep the
                # heartbeat and the other lanes moving; start it next pass.
                if rollover_marker is None and self.claim is not None:
                    self.claim.close()
                    self.claim = None
                    self.retry_after[part['id']] = time.monotonic()+5
                return None
            reasons = {r['stop_reason'] for r in outcomes.values() if r.get('stop_reason')}
            marker = path/'STOP_REQUESTED.json'
            handoff = marker.is_file() and read(marker).get('reason') == 'PBS_BLOCK_HANDOFF'
            blocked = {'UNKNOWN_RESULT','STALE_JOB_NEEDS_REVIEW','NO_ROUTE_ADAPTER'}
            if not handoff:
                blocked.add('USER_REQUESTED_STOP')
            if self.independent and reasons.intersection(blocked):
                from .rpe_scaled_shots import GRID_COMPLETE_STOPS
                scoped = {p['method'] for p in unit_members(self.plan, part)}
                held_methods = sorted(m for m, r in outcomes.items() if r.get('stop_reason') in blocked)
                runnable = scoped - set(held_methods) - {m for m,r in outcomes.items()
                    if r.get('stop_reason') in GRID_COMPLETE_STOPS | {'Q3_BUDGET_EXHAUSTED','STEP_LIMIT'}}
                overlay = self.profile.get('pbs', {}).get('offline_controller_overlay') or {}
                controller = overlay.get('modules', {}).get('rpe_optimizer_concurrent')
                common_root = common_controller_root(self.plan, self.profile)
                controller_entry = common_root/'scripts'/entry.name if common_root else entry
                supports_holds = ('--pbs-held-method' in controller_entry.read_text() and
                    (controller is None or 'supports_pbs_method_holds' in Path(controller['path']).read_text()))
                if (runnable and set(outcomes) <= scoped and (handoff or 'USER_REQUESTED_STOP' not in reasons)
                        and supports_holds and held_methods_quiescent(path, held_methods)):
                    blocked.clear()
            if reasons.intersection(blocked):
                atomic(path/'BLOCK_STATUS.json',dict(status='REQUIRES_RESUME_REVIEW', reasons=sorted(reasons)))
                self.record_coverage(path)
                if self.claim is not None:
                    self.claim.close()
                    self.claim = None
                return False
        self._recover_fixed_input_failure(path, entry)
        problem, spec = part_documents(self.plan, part, self.profile, path)
        if startup_storage_sample is not None:
            local = spec['executor']['distributed']['local_worker']
            policy = local.get('storage_limit') or {}
            if (not self.independent or spec.get('hchain') or not spec.get('search_to_rule_stop')
                    or policy.get('parent_compute_sample') != str(startup_storage_sample)):
                raise ValueError('PBS width startup needs the allocation storage sampler')
        for name, data in (('PROBLEM.json', problem), ('ROUND.json', spec)):
            file = path/name
            saved = file.exists()
            previous = read(file) if saved else None
            if saved and self.independent and name == 'ROUND.json' and isinstance(previous, dict):
                after = data['executor']['distributed']
                if any(after['local_worker'].get(key) for key in ('common_signal_adapter', 'common_preparation_adapter')):
                    before = previous['executor']['distributed']
                    for old_profile, new_profile in ((before['local_worker'], after['local_worker']),
                            (before['preparation_profiles']['local'], after['preparation_profiles']['local'])):
                        for key in ('common_signal_adapter', 'common_preparation_adapter'):
                            inherit_common_signal_adapters(old_profile, new_profile, key)
            if saved and previous != data:
                # Existing blocks may have been created before live local
                # readiness was connected. This changes no physical inputs.
                if self.independent and name == 'ROUND.json':
                    try:
                        from ._pbs_storage_report import RECLAIM_WATERMARK_FIELDS, reclaim_watermarks
                    except ImportError:
                        from .rpe_worker_storage import RECLAIM_WATERMARK_FIELDS, reclaim_watermarks

                    migrated = deepcopy(previous)
                    settings = migrated['executor']['distributed']
                    if 'host_eligibility' not in settings:
                        settings['host_eligibility'] = {'schema':'RPE_Q3_HOST_ELIGIBILITY_V1','jobs':{}}
                    current = data['executor']['distributed']
                    if (data['executor'].get('wait_for_running_jobs') is False
                            and uses_fixed_h68_provider(spec.get('hchain') or {}, problem.get('problem', {}).get('system'))
                            and common_controller_root(self.plan, self.profile) is not None):
                        migrated['executor']['wait_for_running_jobs'] = False
                    # Same-node queue supply only changes how existing
                    # eligible work is fed to workers, not its science.
                    for key in ('controller_parallel', 'controller_queue_first', 'live_ready_refill',
                                'ready_queue_waves', 'live_readiness_max_workers', 'saved_price_ordering',
                                'fixed_pf_receipt_pruning', 'preparation_time_priority',
                                'q3_time_priority', 'q3_incumbent_leverage_methods'):
                        if key in current:
                            settings[key] = deepcopy(current[key])
                    if spec.get('hchain') and 'adaptive_kappa_rule' in self.profile.get('pbs', {}):
                        # One-way activation. A changed or removed rule must not
                        # silently reopen a family on the same saved ROUND.
                        migrated['hchain'].setdefault('adaptive_kappa_rule', data['hchain']['adaptive_kappa_rule'])
                    if (spec.get('hchain') and 'offline_shadow_determination' in self.profile.get('pbs',{})):
                        shadow = data['hchain']['shadow_determination']
                        # SHADOW never changes phase-one decisions. Its new
                        # policy stream is independent of earlier projections.
                        migrated['hchain']['shadow_determination'] = deepcopy(shadow)
                    if (spec.get('hchain') and 'offline_peer_cost_jobs' in self.profile.get('pbs',{})):
                        hints = data['hchain'].get('offline_peer_cost_incumbent_jobs', [])
                        migrated['hchain']['offline_peer_cost_incumbent_jobs'] = deepcopy(hints)
                    # These two fields select same-node transport and
                    # resource admission, never a scientific request change.
                    if current.get('local_result_manifest') is True and 'local_result_manifest' not in settings:
                        settings['local_result_manifest'] = True
                    for old_profile, new_profile in (
                            (settings['local_worker'], current['local_worker']),
                            (settings['preparation_profiles']['local'], current['preparation_profiles']['local'])):
                        migrate_shared_cache_fields(old_profile,new_profile)
                        if common_controller_root(self.plan,self.profile):
                            migrate_h4_large_shot_pf_adapter(old_profile,new_profile)
                            for field in ('common_signal_adapter', 'previous_common_signal_adapters',
                                          'common_preparation_adapter', 'previous_common_preparation_adapters',
                                          'common_preparation_stages'):
                                if field in new_profile:
                                    old_profile[field] = deepcopy(new_profile[field])
                                else:
                                    old_profile.pop(field, None)
                            migrate_parallel_hchain_compile_profile(old_profile, new_profile,
                                source=_parallel_compile_source(problem, spec))
                            if new_profile.get('parallel_hchain_readiness') is True:
                                old_profile['parallel_hchain_readiness'] = True
                            if new_profile.get('prefetch_before_poll') is True:
                                old_profile['prefetch_before_poll'] = True
                        memory = (new_profile.get('slot_policy') or {}).get('q3_trial_memory_bytes')
                        if type(memory) is int and memory>0:
                            old_profile.setdefault('slot_policy', {})['q3_trial_memory_bytes'] = memory
                    for key in ('local_shared_git_inputs', 'compact_held_pf_source', 'index_live_pf_audits'):
                        if current.get('preparation', {}).get(key) is True:
                            settings['preparation'][key] = True
                    # The new allocation owns a fresh sampler path and
                    # transport. Neither is part of the scientific contract.
                    if common_controller_root(self.plan, self.profile):
                        settings['worker_script'] = current['worker_script']
                    if current.get('local_worker', {}).get('storage_limit', {}).get('parent_compute_sample'):
                        settings['worker_script'] = current['worker_script']
                        for field in ('local_worker',):
                            settings[field]['storage_limit']['parent_compute_sample'] = current[field]['storage_limit']['parent_compute_sample']
                        settings['preparation_profiles']['local']['storage_limit']['parent_compute_sample'] = current['preparation_profiles']['local']['storage_limit']['parent_compute_sample']
                    # The same fixed independent package may resume under an
                    # explicitly selected CPU execution profile. No science,
                    # preparation, budget or ownership fields may differ.
                    if ('q3_cpu_policy' in settings.get('local_worker',{}) or
                            'q3_cpu_policy' in current.get('local_worker',{})):
                        for old_profile,new_profile in ((settings['local_worker'],current['local_worker']),
                                (settings['preparation_profiles']['local'],current['preparation_profiles']['local'])):
                            if 'q3_cpu_policy' in new_profile:
                                old_profile['q3_cpu_policy'] = deepcopy(new_profile['q3_cpu_policy'])
                            else:
                                old_profile.pop('q3_cpu_policy',None)
                    # A package may move between compatible reservations
                    # with different *actual* CPU/RAM capacity. These
                    # fields are calculated from the allocation, not the
                    # fixed science or the package's evaluation budget.
                    migrated['executor']['max_concurrent_jobs'] = data['executor']['max_concurrent_jobs']
                    for old_profile,new_profile in ((settings['local_worker'],current['local_worker']),
                            (settings['preparation_profiles']['local'],current['preparation_profiles']['local'])):
                        old_profile['slots'] = new_profile['slots']
                        if self.plan['settings'].get('file_assignment_shared_stop') is True:
                            old_profile['slot_policy'] = deepcopy(new_profile['slot_policy'])
                        else:
                            for key in ('initial_slots','max_slots','resource_limits','measured_q3_cpu',
                                        'adjacent_q3_trial_memory','mixed_hchain_compile_shape_trials',
                                        'pss_memory_accounting','dynamic_cold_q3_backfill','dynamic_cold_compile_backfill'):
                                if key in new_profile['slot_policy']:
                                    old_profile.setdefault('slot_policy', {})[key] = new_profile['slot_policy'][key]
                                elif key in ('mixed_hchain_compile_shape_trials','pss_memory_accounting',
                                            'dynamic_cold_q3_backfill','dynamic_cold_compile_backfill'):
                                    old_profile.get('slot_policy', {}).pop(key, None)
                        old_quota = old_profile.get('storage_limit') or {}
                        new_quota = new_profile.get('storage_limit') or {}
                        old_limit, new_limit = old_quota.get('limit_bytes'), new_quota.get('limit_bytes')
                        explicit = any(key in quota for quota in (old_quota, new_quota)
                                       for key in RECLAIM_WATERMARK_FIELDS)
                        if ((old_limit == new_limit or explicit and type(new_limit) is int and new_limit > 0)
                                and 'roots' in old_quota and 'roots' in new_quota
                                and set(old_quota['roots']) == set(new_quota['roots'])):
                            if explicit:
                                reclaim_watermarks(new_limit, proactive=True, policy=new_quota)
                                old_quota['limit_bytes'] = new_limit
                            old_quota['roots'] = deepcopy(new_quota['roots'])
                            for key in ('sealed_roots', 'parallel_usage_scan', 'filesystem_only',
                                        'admission_filesystem_only', 'admission_without_storage',
                                        'reclaim_ended_provider_sources', *RECLAIM_WATERMARK_FIELDS):
                                if key in new_quota:
                                    old_quota[key] = deepcopy(new_quota[key])
                                else:
                                    old_quota.pop(key, None)
                    pbs = self.profile.get('pbs', {})
                    storage_adapter = pbs.get('q3_storage_adapter')
                    if (not storage_adapter and spec.get('hchain')
                            and (adapter := (pbs.get('offline_controller_overlay') or {}).get('q3_adapter'))):
                        for old_profile,new_profile in ((settings['local_worker'],current['local_worker']),
                                (settings['preparation_profiles']['local'],current['preparation_profiles']['local'])):
                            if any(new_profile.get(key) != value for key,value in adapter.items()):
                                raise ValueError('Selected Q3 adapter differs from the resumed profile')
                            old_profile.update(deepcopy(adapter))
                    if storage_adapter:
                        bind_q3_storage_adapter(settings['local_worker'], storage_adapter)
                        bind_q3_storage_adapter(settings['preparation_profiles']['local'], storage_adapter)
                        if fixed_h68_storage_bridge(storage_adapter):
                            for key in ('hchain_cas_inputs', 'hchain_compressed_proof'):
                                settings[key] = current[key]
                    if spec.get('hchain') and 'offline_phase1_screening' in pbs:
                        from .rpe_phase1_screening import migrate_screening
                        migrate_screening(migrated, data)
                    if migrated == data:
                        archive = path/'technical-stop-history'/('ROUND.before-transport-'+digest(previous)[:12]+'.json')
                        archive.parent.mkdir(exist_ok=True)
                        if not archive.exists():
                            atomic(archive, previous)
                        atomic(file, data)
                    else:
                        raise ValueError('PBS continuation part inputs changed')
                else:
                    raise ValueError('PBS continuation part inputs changed')
            if not saved:
                atomic(file, data)
        marker = path/'STOP_REQUESTED.json'
        stopped = marker.exists()
        handoff = read(marker) if self.independent and stopped else None
        if rollover_marker is not None and handoff != rollover_marker:
            return False
        resuming_handoff = handoff is not None and handoff.get('reason') == 'PBS_BLOCK_HANDOFF'
        if stopped:
            if self.independent and not resuming_handoff:
                self.claim.close()
                self.claim = None
                self.recheck_at = time.monotonic()+30
                return False
        pbs_profile = self.profile.get('pbs') or {}
        if self.independent and pbs_profile.get('local_ledger') is True:
            from .rpe_pbs_ledger_lifecycle import open_local_ledger

            open_local_ledger(path, pbs_profile['allocation_dir'], pbs_profile.get('local_ledger_journal', {}))
            if not hasattr(self, '_local_ledger_parts'):
                self._local_ledger_parts = set()
            self._local_ledger_parts.add(path)
        elif self.independent and pbs_profile.get('local_ledger') is False:
            location = read_ledger_location(path)
            if location and location['mode'] == 'LOCAL':
                if location['state'] != 'ENDED':
                    raise LedgerUnavailable('The owner has not completed the local-ledger shutdown')
                from .rpe_pbs_ledger_lifecycle import close_local_ledger

                close_local_ledger(path, nfs=True)
        if stopped and self.independent and ledger_path(path, write=False).is_file():
            from .rpe_q3_store import JobStore
            JobStore(path/'distributed/QUEUE.sqlite3').restore_handoff_reservations(path,held_methods=held_methods)
        (path/'HCHAIN_IDLE_WAIT.json').unlink(missing_ok=True)
        command = self._controller_command(entry)+[
                   '--problem', str(path/'PROBLEM.json'), '--round', str(path/'ROUND.json'),
                   '--run-dir', str(path)]
        if startup_storage_sample is not None:
            command += ['--pbs-width-startup-storage-sample', str(startup_storage_sample)]
        for method in held_methods:
            command += ['--pbs-held-method', method]
        if not spec.get('hchain'):
            command += ['--batch', str(min(batch, self.slots))]
        if not self.independent:
            command += ['--max-cycles', '1']
        with (path/'OFFLINE.log').open('ab') as log:
            kwargs = {'pass_fds': (self.claim.fileno(),)} if self.claim is not None else {}
            environment = dict(self.environment or os.environ)
            if self.independent:
                environment['RPE_PBS_INDEPENDENT_PREPARATION'] = '1'
                if getattr(self, 'controller_rollover_path', None):
                    from .rpe_pbs_attempt_control import CONTROLLER_ROLLOVER_ENV
                    environment[CONTROLLER_ROLLOVER_ENV] = str(path)
                # Only explicitly selected sibling packages of the same
                # independent H-chain RUN can offer provisional measurements.
                environment.pop('RPE_PBS_PEER_RESOURCE_PARTS',None)
                if spec.get('hchain') and common_controller_root(self.plan,self.profile):
                    peers = [u['id'] for u in pbs_units(self.plan) if u['id']!=part['id']]
                    if peers:
                        environment['RPE_PBS_PEER_RESOURCE_PARTS'] = json.dumps(peers)
            if self.profile.get('host_id'):
                # Preserve block portability: physical host identity is
                # attempt-local runtime metadata, never a ROUND field.
                environment['RPE_Q3_MEASUREMENT_HOST_ID'] = self.profile['host_id']
            selected_worker = spec['executor']['distributed'].get('local_worker') or {}
            if self.independent and (selected_worker.get('q3_cpu_policy') or {}).get('independent_auto') is True:
                try:
                    from ._pipeline_host_profiles import initialize_q3_cpu_history
                except ImportError:
                    from .rpe_host_profiles import initialize_q3_cpu_history
                # Physical hosts can change between allocations. Compare only
                # samples from the same machine and the same logical host.
                self.cpu_history = self.directory/('Q3_CPU.' + os.uname().nodename + '.sqlite3')
                initialize_q3_cpu_history(self.cpu_history)
                environment['RPE_NODE_Q3_CPU_DB'] = str(self.cpu_history)
            if self.independent and hasattr(self, 'allocation_deadline'):
                policy = self.plan['round']['executor']['distributed'].get('pbs') or {}
                rules = {k: policy[k] for k in ('task_seconds', 'q3_task_seconds', 'preparation_task_seconds',
                                                'preparation_resource_observations', 'drain_seconds') if k in policy}
                environment['RPE_PBS_LOCAL_HORIZON'] = json.dumps(dict(
                    deadline=self.allocation_deadline, host=self.profile['host_id'], rules=rules,
                    minimum_task_seconds=self.profile['pbs'].get('minimum_task_seconds', 60)))
            allocation = (self.profile.get('pbs') or {}).get('allocation_dir')
            if allocation:
                # Preserve the physical session for attempt recovery and the
                # existing resource measurement inheritance, without ROUND edits.
                environment['RPE_PBS_Q3_ALLOCATION_DIR'] = allocation
                from .rpe_local_audit_pilot import ALLOCATION_MEMORY_ENV
                environment.pop(ALLOCATION_MEMORY_ENV, None)
                actual = getattr(self, 'actual_allocation', {})
                memory = actual.get('memory_bytes')
                share = ((self.profile.get('slot_policy') or {}).get('resource_limits') or {}).get('memory_bytes')
                if (self.independent and actual.get('select_nodes') == 1
                        and actual.get('job_id') and actual['job_id'] == environment.get('PBS_JOBID')
                        and Path(allocation).resolve() == self.allocation_path.resolve()
                        and type(memory) is int and type(share) is int and memory >= share > 0):
                    environment[ALLOCATION_MEMORY_ENV] = json.dumps(dict(
                        allocation_dir=allocation, job_id=actual['job_id'], memory_bytes=memory,
                        part_memory_bytes=share))
                if self.independent and spec.get('hchain'):
                    environment['RPE_HCHAIN_RESOURCE_ALLOCATION'] = allocation
            rolling_handoff = resuming_handoff and handoff.get('controller_rollover') is not None
            if rolling_handoff and self._rollover_stopped():
                return False
            if stopped:
                if self.independent and read(marker) != handoff:
                    raise ValueError('PBS package stop changed before controller launch')
                marker.unlink()
            try:
                self.process = self.popen(command, stdin=subprocess.DEVNULL,
                                          stdout=log, stderr=subprocess.STDOUT, env=environment, **kwargs)
            except OSError:
                if rolling_handoff:
                    try:
                        atomic(marker, handoff, publish_once=True)
                    except FileExistsError:
                        pass  # Respect a stop published during the failed launch.
                raise
        self.part = path
        self.release_idle_since=None
        self.release_idle_check=0
        self.release_idle_signalled=False
        self.release_idle_terminated=False
        self.release_idle_signal_at=None
        self.release_q3_since=None
        self.release_q3_check=0
        if self.independent:
            marker = path/'BLOCK_STATUS.json'
            previous = read(marker) if marker.is_file() else {}
            atomic(marker, dict(status='RUNNING', host_id=self.profile['host_id'],
                                **{k:previous[k] for k in ('child_failures','child_exit') if k in previous}))
        # A resumed controller has the original authoritative ledger. Do
        # not compete with its first ready work by bulk-copying old results
        # immediately. A final exit always exports (or explicitly defers).
        self.next_export_at = time.monotonic()+(120 if resuming_handoff else 20)
        return True

    def export(self, part, *, max_seconds=None):
        """Publish fixed completed results without racing another allocation."""
        from .rpe_pbs_ledger_journal import JournalPending

        try:
            if self.independent:
                self.directory.mkdir(parents=True, exist_ok=True)
                with (self.directory/'EXPORT.lock').open('a+b') as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | (fcntl.LOCK_NB if max_seconds is not None else 0))
                    except BlockingIOError:
                        return None
                    return self._export(part, max_seconds=max_seconds)
            return self._export(part, max_seconds=max_seconds)
        except (LedgerLocationBusy, JournalPending):
            return None  # The next scheduled export retries the same receipts.

    @contextmanager
    def _export_ledger(self, part, queue):
        with closing(sqlite3.connect(queue.resolve().as_uri()+'?mode=ro', uri=True, timeout=1)) as db:
            if queue != part/'distributed'/QUEUE_NAME:
                from .rpe_pbs_ledger_journal import require_flushed_snapshot
                db.execute('BEGIN')
                require_flushed_snapshot(db)
            yield db

    def _export(self, part, *, max_seconds=None):
        manifest = self.directory/'RESULTS.json'
        # The immutable plan selects the format. Never migrate a live legacy
        # export implicitly, or maintain two competing authoritative indexes.
        if delta_export_enabled(getattr(self, 'plan', {})) and not manifest.exists():
            with closing(open_delta_export(self.directory)) as db:
                return self._export_records(part, db, max_seconds=max_seconds)
        return self._export_records(part, max_seconds=max_seconds)

    def _delta_export_keys(self, db):
        """Follow the append-only index, including commits from sibling allocations."""
        index = self.directory/'RESULTS.sqlite3'
        info = index.stat()
        identity = (info.st_dev, info.st_ino)
        high = db.execute('SELECT coalesce(max(seq),0) FROM results').fetchone()[0]
        saved, cursor, keys = getattr(self, '_export_key_cache', (None, 0, {}))
        if saved != identity or high < cursor:
            cursor, keys = 0, {}
            self._export_methods = {}
            self._export_queues = {}
        if high > cursor:
            keys.update((key, json.loads(owner) if owner else None) for key, owner in db.execute(
                "SELECT key,json_extract(record,'$.accepted_owner') FROM results WHERE seq>? AND seq<=?", (cursor, high)))
        self._export_key_cache = identity, high, keys
        return keys

    def _accepted_export_jobs(self, part, known, *, delta=False):
        """Follow committed acceptance events from the independent H-chain controller."""
        if not independent_plan(self.plan):
            return None
        queue = ledger_path(part, write=False)
        if not queue.is_file():
            return {}  # No owner can be verified until the original queue is available.
        cache = getattr(self, '_export_queues', None)
        if cache is None:
            cache = self._export_queues = {}
        info = queue.stat()
        identity = info.st_dev, info.st_ino
        saved, cursor, waiting = cache.get(part, (None, 0, {}))
        with self._export_ledger(part, queue) as db:
            if not db.in_transaction:
                db.execute('BEGIN')
            cold = saved != identity
            if cold and 'sequence' not in {row[1] for row in db.execute('PRAGMA table_info(events)')}:
                cold = True  # Older queues need a fresh owner snapshot on each pass.
                high = None
            else:
                high = db.execute('SELECT coalesce(max(sequence),0) FROM events').fetchone()[0]
            fields = ("j.method,j.job_id,j.state,j.attempt_id,j.completion_sha256,j.request_sha256,"
                      "json_extract(j.detail,'$.prior_partition_reuse')")
            if cold or high is None or cursor is None or high < cursor:
                waiting = {}
                rows = db.execute(f"SELECT {fields} FROM jobs j WHERE state='ACCEPTED'")
            else:
                rows = db.execute(f"""SELECT DISTINCT {fields} FROM events e
                    JOIN jobs j ON j.job_id=e.job_id WHERE e.sequence>? AND e.sequence<=?
                    AND e.event IN ('ACCEPT','REUSE_PARTITION_PREPARATION','Q3_TECHNICAL_REQUEUED')""",
                    (cursor, high))
            for method, job, state, attempt, completion, request_sha, reused in rows:
                path = part/'jobs'/method/job
                if state == 'ACCEPTED':
                    waiting[path] = (dict(attempt_id=attempt, completion_sha256=completion), request_sha, reused)
                else:
                    waiting.pop(path, None)
        for path, (owner, _, _) in list(waiting.items()):
            key = path.parent.name.replace(':', '-')+'/'+path.name
            published = known.get(key) if delta else (known.get(key) or {}).get('accepted_owner')
            if published == owner:
                del waiting[path]
        cache[part] = identity, high, waiting
        return waiting

    def _unexported_jobs(self, part, known):
        # Creating a job changes the method directory. Publishing a receipt in
        # an existing job does not, so keep retrying its path until indexed.
        methods = getattr(self, '_export_methods', None)
        if methods is None:
            methods = self._export_methods = {}
        root = part/'jobs'
        if not root.is_dir():
            return
        for method in root.iterdir():
            if not method.is_dir() or (not self.independent and method.name.startswith('PREPARATION:')):
                continue
            info = method.stat()
            version = (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns)
            previous, waiting = methods.get(method, (None, set()))
            prefix = method.name.replace(':', '-') + '/'
            if version != previous:
                waiting = {path for path in method.iterdir() if prefix+path.name not in known and path.is_dir()}
            else:
                waiting = {path for path in waiting if prefix+path.name not in known}
            methods[method] = version, waiting
            yield from waiting

    def _export_records(self, part, delta=None, *, max_seconds=None):
        deadline = None if max_seconds is None else time.monotonic()+max_seconds
        manifest = self.directory/'RESULTS.json'
        def signature():
            try:
                stat = manifest.stat()
                return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            except FileNotFoundError:
                return None
        revision = signature()
        cached = getattr(self, '_export_manifest_cache', None)
        published = {} if delta is not None else (
            cached[1] if cached is not None and cached[0] == revision else (read(manifest) if revision else {}))
        records = {}
        new = 0
        incomplete = 0
        input_cache = None
        preparation_rows = None
        retry_charges_by_job = None
        if delta is None and cached is not None and revision != cached[0]:
            # A replaced legacy manifest can remove previously exported keys.
            if not cached[1].keys() <= published.keys():
                self._export_methods = {}
                self._export_queues = {}
        known = self._delta_export_keys(delta) if delta is not None else published
        owners = self._accepted_export_jobs(part, known, delta=delta is not None) if getattr(self,'plan',None) else None
        candidates = list(owners) if owners is not None else self._unexported_jobs(part, known)
        if deadline is not None and not isinstance(candidates,list):
            candidates = list(candidates)
        for index,job in enumerate(candidates):
            if index and deadline is not None and time.monotonic() >= deadline:
                incomplete += len(candidates)-index
                break  # publish completed receipts and retain the remaining owners
            outcome = job/'OUTCOME.json'
            if not outcome.is_file():
                continue
            if job.parent.name.startswith('PREPARATION:'):
                if not self.independent:
                    continue
                # Preserve the original stage in the receipt; use an ordinary
                # filename component for the existing bulk gateway.
                method = job.parent.name.replace(':','-')
            else:
                method = job.parent.name
            key = f'{method}/{job.name}'
            names = ('REQUEST.json', 'OUTCOME.json', 'PROCESS_RETURN.json')
            if any(not (job/name).is_file() for name in names):
                incomplete += 1
                continue
            request = read(job/'REQUEST.json')
            source = job
            owner = None
            if owners is not None:
                owner, request_sha, reused = owners[job]
                if not all(owner.values()) or digest(request) != request_sha:
                    incomplete += 1
                    continue
                if not reused:
                    try:
                        from ._pipeline_q3_coordinator import _same_artifact, verified_staged_result
                    except ImportError:
                        from .rpe_q3_coordinator import _same_artifact, verified_staged_result
                    from .rpe_q3_certificate_removal import verified_accepted_result
                    source = part/'distributed/transfers'/job.name/owner['attempt_id']
                    from .rpe_q3_retention import reused_accepted_transfer_check
                    try:
                        def check_original(stage, destination, completion):
                            return (reused_accepted_transfer_check(part, job.name, owner['attempt_id'],
                                                                   completion, stage, destination)
                                    or verified_staged_result(stage, destination, completion))

                        verified = (all((source/name).is_file() and _same_artifact(source/name, job/name)
                                        for name in ('OUTCOME.json','PROCESS_RETURN.json'))
                                    and verified_accepted_result(source, job, owner['completion_sha256'],
                                            verify_original=check_original))
                    except (OSError, ValueError):
                        verified = False
                    if not verified:
                        incomplete += 1
                        continue
            receipt = read(source/'PROCESS_RETURN.json')
            if (receipt.get('returncode') != 0 or receipt.get('signal') is not None
                    or request.get('request_id') != job.name):
                if owners is not None and request.get('request_id') == job.name:
                    owners.pop(job)  # A fresh ACCEPT event reopens this candidate.
                continue
            origin = None
            if self.independent and method.startswith('PREPARATION-'):
                db = ledger_path(part, write=False)
                if not db.is_file():
                    incomplete += 1
                    continue
                if preparation_rows is None:
                    try:
                        with self._export_ledger(part, db) as connection:
                            preparation_rows = {item[0]: item[1:] for item in connection.execute(
                                'SELECT job_id,request_sha256,contract,attempt_id,completion_sha256,state '
                                "FROM jobs WHERE method LIKE 'PREPARATION:%' AND state IN ('ACCEPTED','CANCELLED')")}
                    except sqlite3.OperationalError as error:
                        if not sqlite_busy(error):
                            raise
                        preparation_rows = {}  # Retry the intact receipts on the next export.
                row = preparation_rows.get(job.name)
                if row and row[4]=='CANCELLED':
                    continue  # positively terminal, never an exportable receipt
                if not row or row[4] != 'ACCEPTED' or not row[2] or row[0] != digest(request):
                    incomplete += 1
                    continue
                origin = dict(request_sha256=row[0], contract=json.loads(row[1]), attempt_id=row[2],
                              completion_sha256=row[3], host_id=self.profile['host_id'], part=part.name)
            from .rpe_preparation_artifacts import ArtifactCache, hchain_q3_hashes
            input_hashes = hchain_q3_hashes(request)
            input_artifacts = {}
            if input_hashes:
                if input_cache is None:
                    input_cache = ArtifactCache(part/'distributed'/'artifacts')
                cache = input_cache
                try:
                    missing = cache.missing(input_hashes.values())
                except (OSError, ValueError):
                    missing = True
                if missing:
                    incomplete += 1
                    continue  # Do not advertise a receipt with unrecoverable input references.
                input_artifacts = {sha:cache.path(sha).stat().st_size for sha in set(input_hashes.values())}
            destination = self.directory/'jobs'/key
            destination.mkdir(parents=True, exist_ok=True)
            try:
                for name in names:
                    publish_result_file((job if name == 'REQUEST.json' else source)/name, destination/name)
                records[key] = dict(part=part.name, files={name: (destination/name).stat().st_size
                                                           for name in names})
                if owner:
                    records[key]['accepted_owner'] = owner
                    hashes = {}
                    for name in names:
                        with (destination/name).open('rb') as stream:
                            hashes[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
                    records[key]['receipt_sha256'] = hashes
                if input_artifacts:
                    records[key]['input_artifacts'] = input_artifacts
            except OSError as error:
                # A single interrupted/temporarily unavailable file must not
                # prevent other confirmed results from reaching the manifest.
                pending = getattr(self, 'export_pending', {})
                self.export_pending = pending
                if pending.get(key) != str(error) and getattr(self,'profile',{}).get('work_dir'):
                    from .rpe_q3_worker import event
                    event(self.profile, 'PBS_INDEPENDENT_EXPORT_PENDING', job=job.name, reason=str(error))
                pending[key] = str(error)
                records.pop(key, None)
                incomplete += 1
                continue
            getattr(self, 'export_pending', {}).pop(key, None)
            if self.independent and not method.startswith('PREPARATION-'):
                if retry_charges_by_job is None:
                    queue=ledger_path(part, write=False)
                    retry_charges_by_job={}
                    if queue.is_file():
                        with self._export_ledger(part, queue) as connection:
                            if connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='events'").fetchone():
                                retry_charges_by_job=dict(connection.execute("SELECT job_id,sum(json_extract(detail,'$.charged')) FROM events WHERE event='Q3_TECHNICAL_REQUEUED' GROUP BY job_id"))
                if retry_charges_by_job.get(job.name):records[key]['technical_retry_charges']=retry_charges_by_job[job.name]
                measurement = self._q3_resource_receipt(part,job.name,request,receipt,read(outcome))
                if measurement is not None:
                    records[key]['q3_execution_resources'] = measurement
            if self.independent and method.startswith('PREPARATION-'):
                outcome_value = read(outcome)
                artifacts = outcome_value.get('artifacts', {})
                cache = part/'distributed'/'artifacts'
                if not all((cache/sha[:2]/sha).is_file() for sha in artifacts.values()):
                    del records[key]
                    incomplete += 1
                    continue
                records[key]['artifacts'] = {sha: (cache/sha[:2]/sha).stat().st_size
                                            for sha in set(artifacts.values())}
                records[key]['origin'] = origin
                atomic(destination/'ORIGIN.json',origin)
            new += 1
        if new:
            if delta is not None:
                with delta:
                    delta.executemany('INSERT OR REPLACE INTO results(key,record) VALUES (?,?)',
                        [(key,json.dumps(item,sort_keys=True,separators=(',',':'))) for key,item in records.items()])
            else:
                revision = manifest_revision(published)
                for index, record in enumerate(records.values(), start=1):
                    record['export_revision'] = revision + index
                published = {**published, **records}
                atomic(manifest, published)
            self.revision += new
        if getattr(self, 'cpu_history', None):
            try:
                from ._pipeline_host_profiles import record_q3_cpu_samples
            except ImportError:
                from .rpe_host_profiles import record_q3_cpu_samples
            pending = getattr(self, '_pending_cpu_samples', {})
            for key, record in records.items():
                sample = record.get('q3_execution_resources') or {}
                if sample.get('cpu_measurement_node') == os.uname().nodename:
                    pending[key] = sample
            if pending:
                try:
                    record_q3_cpu_samples(self.cpu_history, pending.values())
                except sqlite3.OperationalError as error:
                    if not sqlite_busy(error):
                        raise
                else:
                    pending.clear()
            self._pending_cpu_samples = pending
        if delta is None:
            self._export_manifest_cache = (signature(), published)
        if delta is not None or self.independent:
            # The new standalone multi-node entry may still use the legacy
            # full RESULTS.json format. Its final inventory must not promote
            # an incomplete export just because no delta cursor was selected.
            pending_parts = getattr(self, '_delta_export_pending', {})
            pending_parts[part.name] = incomplete
            self._delta_export_pending = pending_parts
        return new

    def _q3_resource_receipt(self, part, job, request, receipt, outcome):
        from contextlib import closing
        transfer = part/'distributed'/'transfers'/job
        try:
            if not any(transfer.glob('*/Q3_EXECUTION_RESOURCES.json')):
                return None
            # The allocation launcher has its own operational modules. A
            # frozen science checkout may predate resource receipt support.
            try:
                from ._pipeline_host_profiles import q3_cpu_measurement_key
                from ._pipeline_q3_resources import valid_q3_execution_receipt
            except ImportError:
                from .rpe_host_profiles import q3_cpu_measurement_key
                from .rpe_q3_resources import valid_q3_execution_receipt
            with self._export_ledger(part, ledger_path(part, write=False)) as db:
                row = db.execute('SELECT attempt_id,host_id,request_sha256,state,eligibility FROM jobs WHERE job_id=?',(job,)).fetchone()
            if not row or row[3]!='ACCEPTED' or row[2]!=digest(request):return None
            sample = read(transfer/row[0]/'Q3_EXECUTION_RESOURCES.json')
            host = self.profile['host_id']
            runtime = json.loads(row[4])['execution_profiles'][row[1]]
            runtime['q3_measurement_host_id'] = host
            if (sample.get('host_id')==row[1] and sample.get('key')==q3_cpu_measurement_key(request,runtime)
                    and sample.get('memory_class_key',q3_cpu_measurement_key(request,runtime,memory_class=True))
                        ==q3_cpu_measurement_key(request,runtime,memory_class=True)
                    and sample['dp_workers']==runtime['dp_workers']
                    and (runtime.get('task_cpu_count') is None or sample['task_cpu_count']==runtime['task_cpu_count'])
                    and valid_q3_execution_receipt(sample,request,receipt,outcome,policy_host=host,attempt=row[0])):
                return dict(sample, timing_class=q3_cpu_measurement_key(request, runtime, timing_class=True))
        except (ImportError, OSError, ValueError, KeyError, TypeError, AttributeError, sqlite3.Error):
            # Optional measurements must not interrupt lossless Q3 export.
            # Keep the original receipt in the block for later inspection.
            pass
        return None

    def _missing_accepted_exports(self, db, part):
        """Reconcile accepted owners against the published index at termination."""
        rows = db.execute("SELECT method,job_id,json_extract(detail,'$.outcome_status'),attempt_id,completion_sha256 "
                          "FROM jobs WHERE state='ACCEPTED'")
        manifest = self.directory/'RESULTS.json'
        if manifest.is_file():
            published = {k:v.get('accepted_owner') for k,v in read(manifest).items()}
        elif (self.directory/'RESULTS.sqlite3').is_file():
            index = (self.directory/'RESULTS.sqlite3').resolve().as_uri()+'?mode=ro'
            with closing(sqlite3.connect(index, uri=True, timeout=1)) as connection:
                published = self._delta_export_keys(connection)
        else:
            published = {}
        missing = 0
        for method, job, status, attempt, completion in rows:
            key = method.replace(':', '-')+'/'+job
            if key in published:
                if independent_plan(getattr(self,'plan',{})) and published[key] != dict(
                        attempt_id=attempt, completion_sha256=completion):
                    missing += 1
                continue
            if attempt and completion and status in (None, 'UNKNOWN', 'PREPARATION_FAILED'):
                # A positively failed exit is intentionally excluded from export.
                # UNKNOWN alone cannot identify the adapter's exit status.
                source = part/'distributed/transfers'/job/attempt
                path = source/'PROCESS_RETURN.json'
                if path.is_file():
                    receipt = read(path)
                    if receipt.get('signal') is not None or (type(receipt.get('returncode')) is int
                                                             and receipt['returncode'] != 0):
                        try:
                            from ._pipeline_q3_coordinator import verified_staged_result
                        except ImportError:
                            from .rpe_q3_coordinator import verified_staged_result
                        try:
                            if verified_staged_result(source, part/'jobs'/method/job, completion):
                                continue
                        except (OSError, ValueError):
                            pass  # Unverifiable evidence still counts as pending.
            missing += 1
        return missing

    def record_coverage(self, part, *, nonblocking=False):
        if self.independent:
            with (self.directory/'EXPORT.lock').open('a+b') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0))
                except BlockingIOError:
                    return
                return self._record_coverage(part)
        return self._record_coverage(part)

    def _block_reports(self, part, previous):
        """Refresh derived reports under EXPORT.lock, without examining the work ledger."""
        reports = self.directory/'reports'/part.name
        reports.mkdir(parents=True, exist_ok=True)
        compressed = compressed_block_reports(getattr(self, 'profile', None) or {})
        expected = COMPRESSED_BLOCK_REPORT_FORMAT if compressed else BLOCK_REPORT_FORMAT
        report = COMPRESSED_BLOCK_REPORT if compressed else 'ROUND_RESULT.json'
        observed = {}
        changed = False
        names = ('SCOPE_MAP.json','ROUND_RESULT.json')
        for name in names:
            source, target = saved_report_path(part/name), reports/(report if name == 'ROUND_RESULT.json' else name)
            if not source.is_file():
                continue
            source_mtime = source.stat().st_mtime_ns
            current_format = name != 'ROUND_RESULT.json' or previous.get('block_report_format')==expected
            if target.is_file() and target.stat().st_mtime_ns==source_mtime and current_format:
                continue
            temporary = target.with_suffix('.tmp')
            if name == 'ROUND_RESULT.json' and source.stat().st_size > INLINE_REPORT_BYTES:
                # Compact a large report in a child; offer it on a later pass.
                def compacted():
                    return temporary.is_file() and temporary.stat().st_mtime_ns == source_mtime
                job = ['compact', str(part/name), str(temporary), '1' if compressed else '0', str(source_mtime)]
                revision = report_revision(source.stat())
                if not compacted() and not (report_job(str(source), revision, job) and compacted()):
                    if not compacted():
                        report_job(str(source), revision, job)  # a methods-only child may have finished
                    continue
            elif name == 'ROUND_RESULT.json':
                if compressed:
                    temporary.unlink(missing_ok=True)
                    write_compressed_report(temporary,compact_block_report(read(source)))
                else:
                    atomic(temporary,compact_block_report(read(source)))
                os.utime(temporary,ns=(source_mtime,source_mtime))
            else:
                try:
                    temporary.unlink(missing_ok=True)
                    os.link(source,temporary)
                except OSError:
                    shutil.copy2(source,temporary)
            temporary.replace(target)
            changed = True
        # Offer one form of the compact report: drop the other once this one exists.
        other = reports/('ROUND_RESULT.json' if compressed else COMPRESSED_BLOCK_REPORT)
        if (reports/report).is_file() and other.is_file():
            other.unlink()
            changed = True
        offered = ('SCOPE_MAP.json','ROUND_RESULT.json',COMPRESSED_BLOCK_REPORT)
        stats = {name:(reports/name).stat() for name in offered if (reports/name).is_file()}
        observed['reports'] = {name:info.st_size for name,info in stats.items()}
        # A format upgrade can change the transferred report at the same source mtime.
        observed['report_revision'] = max(max((info.st_mtime_ns for info in stats.values()),default=0),
                                          previous.get('report_revision',0)+int(changed))
        if report in stats:
            if saved_report_path(part/'ROUND_RESULT.json').is_file():
                observed['block_report_format'] = expected
            elif 'block_report_format' in previous:
                observed['block_report_format'] = previous['block_report_format']
        elif stats.keys() & {'ROUND_RESULT.json',COMPRESSED_BLOCK_REPORT} and 'block_report_format' in previous:
            observed['block_report_format'] = previous['block_report_format']
        return observed

    def refresh_saved_block_reports(self):
        """Refresh known blocks on restart, including blocks that have already finished."""
        coverage = self.directory/'COVERAGE.json'
        if not coverage.is_file():
            self._refresh_saved_reports = False
            return
        with (self.directory/'EXPORT.lock').open('a+b') as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                return
            status = read(coverage)
            changed = False
            expected = COMPRESSED_BLOCK_REPORT_FORMAT if compressed_block_reports(getattr(self, 'profile', None) or {}) else BLOCK_REPORT_FORMAT
            for unit in self.parts:
                key = unit['id']
                previous = status['parts'].get(key)
                part = self.parts_dir/key
                if (previous is None or previous.get('block_report_format')==expected
                        or not saved_report_path(part/'ROUND_RESULT.json').is_file()):
                    continue
                status['parts'][key] = dict(previous,**self._block_reports(part,previous))
                changed = True
            if changed:
                status['changes'] += 1
                atomic(coverage,status)
                self.revision += 1
        self._refresh_saved_reports = False

    def _record_coverage(self, part):
        path = self.directory/'COVERAGE.json'
        status = read(path) if path.exists() else dict(changes=0, parts={})
        marker = part/'SEARCH_TERMINATION.json'
        from .rpe_pbs_ledger_journal import JournalPending
        try:
            db = ledger_path(part, write=False)
        except LedgerLocationBusy:
            return
        counts = {}
        technical_holds = []
        termination = read(marker) if marker.is_file() else None
        missing = 0
        if db.is_file():
            from contextlib import closing

            try:
                with self._export_ledger(part, db) as connection:
                    if not connection.in_transaction:
                        connection.execute('BEGIN')
                    for method, state, total in connection.execute("SELECT method,state,count(*) FROM jobs GROUP BY 1,2"):
                        counts.setdefault(method, {})[state] = total
                    if termination and self.independent:
                        missing = self._missing_accepted_exports(connection, part)
                        from .rpe_q3_recovery import coverage_holds
                        technical_holds=list(coverage_holds(part,connection))
                        if independent_plan(getattr(self, 'plan', {})):
                            released = sum(row['state'] == 'UNKNOWN' for row in technical_holds)
                            missing += sum(n.get('UNKNOWN', 0) for n in counts.values()) - released
                    policy=self.profile.get('pbs',{}).get('successor_task_estimates')
                    if self.independent and policy is not None:
                        seconds=queued_independent_q3_seconds(connection,policy,self.profile['host_id'],part=part)
                        self.waiting_estimate=dict(part=part.name,seconds=seconds,epoch=time.time())
            except JournalPending:
                return
            except sqlite3.OperationalError as error:
                if not sqlite_busy(error):
                    raise
                return  # Keep the last valid coverage; do not end the worker.
        observed = dict(counts=counts, termination=termination)
        if termination and self.independent and independent_plan(getattr(self, 'plan', {})):
            if not db.is_file():
                observed['export_hold'] = 'QUEUE_UNAVAILABLE'
                observed['termination'] = None
            missing += sum(total.get(state, 0) for total in counts.values()
                           for state in ('ASSIGNED','STARTING','RUNNING','COMPLETED_PENDING_TRANSFER'))
        if observed['termination'] and self.independent and not missing:
            observed['export_reconciled'] = True
            observed['export_owner_reconciled'] = True
        if technical_holds:observed['technical_q3_holds']=technical_holds
        if (incomplete := max(missing, getattr(self,'_delta_export_pending',{}).get(part.name, 0))):
            observed.pop('export_reconciled', None)
            observed.pop('export_owner_reconciled', None)
            observed['termination'] = None
            observed['export_pending'] = incomplete
        if self.independent:
            status_path=part/'BLOCK_STATUS.json'
            if status_path.is_file():
                observed['block_status']=read(status_path)
            observed.update(self._block_reports(part,status['parts'].get(part.name,{})))
        if status['parts'].get(part.name) != observed:
            status['parts'][part.name] = observed
            status['changes'] += 1
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic(path, status)
            self.revision += 1


def width_startup_storage_sample(search, storage):
    """Start only the width controller's metadata phase during a real scan."""
    if storage.get('reason') not in ('STORAGE_USAGE_UNAVAILABLE', 'STORAGE_MEASUREMENT_PENDING'):
        return None
    profile = getattr(search, 'profile', {})
    pbs = profile.get('pbs', {})
    round_spec = search.plan.get('round', {})
    if (round_spec.get('hchain') or not round_spec.get('search_to_rule_stop')
            or not pbs.get('independent_storage_sample')
            or common_controller_root(search.plan, profile) is None):
        return None
    sample = Path(pbs['independent_storage_sample'])
    try:
        active = read(sample.with_name('STORAGE_SAMPLE_IN_PROGRESS.json'))
        age = time.time() - active['started_epoch']
        if 0 <= age < active['sweep_timeout_seconds'] <= 1800:
            return sample
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def advance_independent(worker, control):
    """The node-local search is primary, not a fallback for a broken SSH.

    A worker may run several package lanes at once on one acquired node
    (``offline_concurrent_packages``); each lane owns one package at a time.
    """
    lanes = getattr(worker, 'offline_searches', None) or (worker.offline_search,)
    results = [_advance_lane(worker, search, control) for search in lanes]
    busy = any(lane_busy for lane_busy, _ in results)
    worker.offline_active = busy
    marker = worker.directory/'INDEPENDENT_ACTIVE'
    if busy:
        marker.touch()
    else:
        marker.unlink(missing_ok=True)
    return any(result for _, result in results)


def _advance_lane(worker, search, control):
    """Advance one package lane; return (busy, keep_independent_primary)."""
    if hasattr(worker, 'deadline'):
        search.allocation_deadline = worker.deadline
    active = False
    coverage = search.directory/'COVERAGE.json'
    if getattr(search,'_refresh_saved_reports',False) and time.monotonic()>=getattr(search,'_report_refresh_after',0):
        try:
            search.refresh_saved_block_reports()
        except (OSError,ValueError,KeyError,TypeError) as error:
            from .rpe_q3_worker import event
            search._report_refresh_after = time.monotonic()+30
            event(worker.profile, 'PBS_INDEPENDENT_REPORT_REFRESH_PENDING', reason=str(error))
    if (search.process is None and not getattr(search, '_local_ledger_parts', ())
            and not search.pending() and coverage.is_file()):
        saved = read(coverage).get('parts', {})
        if (all_parts_finished(search.plan, saved)
                and all(saved[p['id']].get('export_owner_reconciled') for p in pbs_units(search.plan))):
            return False, False
    if search.process is None:
        # No independent process overlaps previously assigned central work.
        for attempt, assignment in tuple(worker.records.items()):
            state = read(attempt/'WORKER_STATE.json')
            if state['state'] in ('STARTING', 'RUNNING', 'UNKNOWN'):
                state = worker._reconcile(attempt, assignment)
            active |= (state['state'] in ('ASSIGNED','STARTING','RUNNING')
                       or state['state'] == 'UNKNOWN' and not state.get('detail', {}).get('resource_released'))
    stopping = bool(control.get('stop') or not worker.accepting()
                    or worker.remaining() < worker.drain_seconds + 2*worker.minimum_task_seconds)
    report = getattr(worker, 'resource_report', None)
    storage = (report or {}).get('storage') or {}
    # Independent mode intentionally suppresses the ordinary poll loop.
    # Renew a blocked storage offer here, otherwise successful asynchronous
    # cleanup/sampling can never become visible to a waiting package.
    now = time.monotonic()
    controller_release = control.get('controller_release_update')
    retired_for_rollover = (controller_release and search.process is not None
                            and search.process.poll() is not None)
    if (not stopping and (search.process is None or retired_for_rollover) and not active and
            (report is None or not storage.get('accepting_new_jobs', True)) and
            now >= getattr(search, 'next_resource_refresh', 0.)):
        search.next_resource_refresh = now + 3.
        report = worker._resource_offer()
        storage = (report or {}).get('storage') or {}
    try:
        arguments=dict(disconnected=False,runnable=not active and storage.get('accepting_new_jobs',True),
                       batch=max(1,worker.slots),stop=stopping)
        if not stopping and not active and search.process is None and not arguments['runnable']:
            sample = width_startup_storage_sample(search, storage)
            if sample is not None:
                arguments['startup_storage_sample'] = sample
        if control.get('stop') is True and 'transport_release_update' in control:
            arguments['release_update']=control['transport_release_update']
        if controller_release:
            arguments['controller_release'] = controller_release
        if search.plan['settings'].get('partition_start_requires_contact') is True:
            if search.plan['settings'].get('partition_contact_protocol',1)==2:
                token=control.get('contact')
                old=getattr(search,'contact_token',None)
                if token is not None and old is not None and token!=old:
                    search.contact_observed_monotonic=time.monotonic()
                if token is not None:search.contact_token=token
                # First observation after restart is not evidence of fresh
                # contact. Wait until a new token arrives on this node.
                arguments['contact']={'observed_monotonic':getattr(search,'contact_observed_monotonic',None)} if token is not None else None
            else:arguments['contact']=control.get('contact')
        busy=search.advance(**arguments)
    except (OSError, KeyError, ValueError, subprocess.SubprocessError, sqlite3.OperationalError) as error:
        if isinstance(error, sqlite3.OperationalError) and not sqlite_busy(error):
            raise
        from .rpe_q3_worker import event
        search.recheck_at = time.monotonic()+30
        event(worker.profile, 'PBS_INDEPENDENT_BLOCK_PENDING', reason=str(error))
        busy = search.process is not None or bool(stopping and getattr(search, '_local_ledger_parts', ()))
    if search.process is not None:
        return busy, True
    # Until the first usable storage reading, keep the independent backlog
    # primary. If no block is currently claimable, normal pull is assistance.
    return busy, busy or (not stopping and not active and search.pending()
                          and not storage.get('accepting_new_jobs', True))


def compact_block_report(report):
    """Send the search view, not the allocation-by-allocation report repeatedly.

    Keep the allocation outcomes and shot choices. Omit repeated price
    evidence/quote bodies, which are transferred as exact original receipts.
    The full local report stays in the durable block.
    """
    row_fields=('configuration_id','source_configuration_id','method','configuration','M','best','comparison_best',
                'mse_feasible','cost_status','minimum_status','price_status','needs','required_rounds',
                'unresolved_competitors','allocations','configuration_source','signal_source','price_source',
                'comparison_delta_RZ','paper_comparison_pending','promising','adaptive_shots')
    method_fields=('method','best','stop_reason','new_calls','evaluated_count','budget','evaluation_summary','hchain_search_stop')
    result={key:report[key] for key in ('schema','optimizer_source','scope_owner','ready','price_pruned','inherited','adaptive_kappa_frontier','adaptive_case_ids',
        'adaptive_kappa_aliases','adaptive_kappa_rule','adaptive_kappa_activation','adaptive_price_calibration','matched_pr_price','held_tasks','fixed_case_selection') if key in report}
    result['resume_records_exported']=False
    if 'report_phase' in report:result['report_phase']=report['report_phase']
    if 'exact_result_source' in report:result['exact_result_source']=report['exact_result_source']
    result['methods']={}
    for method,entry in report.get('methods',{}).items():
        projected={key:entry[key] for key in method_fields if key in entry}
        projected['by_configuration']=[{key:row[key] for key in row_fields if key in row}
                                      for row in entry.get('by_configuration',[])]
        if 'scaled_shots' in entry:
            projected['scaled_shots']=entry['scaled_shots']
        projected['partition_report_status']='COMPACT_VIEW_EXACT_Q3_RECEIPTS_EXPORTED_SEPARATELY'
        result['methods'][method]=projected
    return result


# A saved H-chain report above this size is parsed in a child process. The
# H8 package report reached 6.4 GB on 2026-12-10: one json.loads held the
# worker's GIL for minutes at every claim and controller rollover, so the
# allocation heartbeat went stale and a rollover took up to 40 minutes.
INLINE_REPORT_BYTES = 64 * 1024**2
_REPORT_JOBS = {}
_REPORT_JOBS_LOCK = threading.Lock()
_REPORT_JOB_RETRY_SECONDS = 60
_REPORT_JOB_CODE = ('import sys\n'
                    'from trottertracks.rpe_pbs_offline import run_report_job\n'
                    'raise SystemExit(run_report_job(sys.argv[1:]))')


def report_job(key, revision, argv):
    """True once a child finished for this report version, None while it runs."""
    import sys

    with _REPORT_JOBS_LOCK:
        job = _REPORT_JOBS.get(key)
        if job is not None and job['revision'] != revision:
            if job['process'].poll() is None:
                job['process'].kill()
                job['process'].wait()
            job = _REPORT_JOBS.pop(key) and None
        if job is not None:
            code = job['process'].poll()
            if code is None:
                return None
            if code == 0:
                del _REPORT_JOBS[key]
                return True
            job.setdefault('retry_at', time.monotonic()+_REPORT_JOB_RETRY_SECONDS)
            if time.monotonic() < job['retry_at']:
                return None
            del _REPORT_JOBS[key]
        # A PBS launcher loads this module from its zipapp, which does not
        # carry every module; the fixed transport checkout of the same
        # release does (RPE_PBS_TRANSPORT_ROOT).
        transport = os.environ.get('RPE_PBS_TRANSPORT_ROOT')
        roots = (str(Path(transport)/'src') if transport else None, str(Path(__file__).resolve().parents[1]),
                 os.environ.get('PYTHONPATH'))
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, roots)))
        process = subprocess.Popen([sys.executable, '-B', '-c', _REPORT_JOB_CODE, *argv], env=env,
                                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        _REPORT_JOBS[key] = dict(revision=revision, process=process)
        return None


def run_report_job(argv):
    """Child: record a saved report's resume fields, optionally its compact block view."""
    kind, report = argv[0], Path(argv[1])
    saved = saved_report_path(report)
    before = saved.stat()
    value = read(report)
    if report_revision(saved_report_path(report).stat()) != report_revision(before):
        return 3
    write_methods_sidecar(report, value.get('methods', {}), stat=before)
    if kind == 'compact':
        temporary, compressed, mtime = Path(argv[2]), argv[3] == '1', int(argv[4])
        if before.st_mtime_ns != mtime:
            return 3
        compact = compact_block_report(value)
        del value
        temporary.unlink(missing_ok=True)
        if compressed:
            write_compressed_report(temporary, compact)
        else:
            atomic(temporary, compact)
        os.utime(temporary, ns=(mtime, mtime))
    return 0


def saved_round_methods(part):
    """Resume fields; None while a large report is summarized off the worker thread."""
    report = Path(part)/'ROUND_RESULT.json'
    methods = saved_report_methods(report)
    if methods is not None:
        return methods
    saved = saved_report_path(report)
    stat = saved.stat()
    if stat.st_size <= INLINE_REPORT_BYTES:
        return read_method_checkpoint(report)
    if report_job(str(saved), report_revision(stat), ['methods', str(report)]):
        return saved_report_methods(report)
    return None


def matches_block(part, method, coordinates):
    if part['method'] != method:
        return False
    if part['value'] is None:
        return True
    from .rpe_kappa_schedule import _frac
    key = {'width':'delta_pf','L_D_values':'L_D','p_values':'p',
           'delta_over_h_values':'delta_over_h'}[part['axis']]
    observed = coordinates.get(key)
    return observed is not None and _frac(observed) == _frac(part['value'])


def merge_partition_maps(plan, central, remote):
    """Join logical coordinates, retaining unsupported/unstarted cells."""
    from collections import Counter
    from .rpe_scope_map import build_scope_map
    from .rpe_scaled_shots import settings
    problem = deepcopy(plan['problem'])
    for method, change in plan['round'].get('method_overrides', {}).items():
        change = deepcopy(change)
        if 'generation' in change:
            problem['methods'][method].setdefault('generation',{}).update(change.pop('generation'))
        problem['methods'][method].update(change)
    from .rpe_schedule_search import requested_widths
    for method, widths in (requested_widths(problem,plan['round']) or {}).items():
        problem['methods'][method]['requested_delta_pf_values'] = [w['raw'] for w in widths]
    search = dict(problem.get('search',{}),**plan['round'].get('search_overrides',{}))
    horizons = settings(search.get('scaled_shots'))['M']
    methods={m:problem['methods'][m] for m in plan['round']['methods']}
    document = build_scope_map(methods, horizons, mapper_version={
        m:(spec.get('generation') or {}).get('kind') for m,spec in methods.items()})
    def index_map(source):
        return {(method,digest(row['coordinates'])):row
                for method,info in source.get('methods',{}).items() for row in info.get('rows',[])}
    indexes={key:index_map(value) for key,value in remote.items()}
    indexes['central']=index_map(central or {})
    package_for={p['id']:unit['id'] for unit in pbs_units(plan) for p in unit_members(plan,unit)}
    for method,info in document['methods'].items():
        for i,row in enumerate(info['rows']):
            parts = [part for part in plan['parts'] if matches_block(part,method,row['coordinates'])]
            if len(parts) != 1:
                raise ValueError('Logical coordinate has ambiguous independent ownership')
            part = parts[0]
            owner_key = 'central' if part['owner']=='central' else package_for[part['id']]
            observed = indexes.get(owner_key,{}).get((method,digest(row['coordinates'])))
            if observed is not None:
                row = deepcopy(observed)
            elif part['owner']=='pbs':
                row['status'] = 'PBS_BLOCK_PENDING'
            row.update(block_id=part['id'],owner=part['owner'])
            info['rows'][i]=row
        counts=Counter(row['status'] for row in info['rows'])
        resolved=counts['EVALUATED_FEASIBLE']+counts['EVALUATED_NO_PASS']
        info.update(counts=dict(counts),resolved=resolved,unresolved=info['requested']-resolved,
                    mse_pass_price_required=sum(bool(row.get('price_required')) for row in info['rows']),
                    mapper_reason_counts=dict(Counter(row['reason_kind'] for row in info['rows'] if row.get('reason_kind'))))
    return document


def partition_method_stop(reasons):
    """Report the least complete outcome across the same method's partitions."""
    from .rpe_scaled_shots import GRID_COMPLETE_STOPS
    reasons = set(reasons)
    if len(reasons) == 1:
        return reasons.pop()
    unresolved = reasons - GRID_COMPLETE_STOPS - {'Q3_BUDGET_EXHAUSTED', 'STEP_LIMIT'}
    if unresolved:
        return unresolved.pop() if len(unresolved) == 1 and None not in unresolved else 'MIXED_PARTITION_STOPS'
    if 'STEP_LIMIT' in reasons:
        return 'STEP_LIMIT'
    if 'Q3_BUDGET_EXHAUSTED' in reasons:
        return 'Q3_BUDGET_EXHAUSTED'
    prefix = 'EXPLORATORY' if any(reason.startswith('EXPLORATORY') for reason in reasons) else 'SCALED_SHOT'
    suffix = '_WITH_INCONCLUSIVE' if any(reason.endswith('_WITH_INCONCLUSIVE') for reason in reasons) else ''
    return prefix + '_GRID_COMPLETE' + suffix


def merge_partition_reports(plan, central, remote, coverage, scope_map=None):
    """Aggregate reported feasible minima; do not infer a global proof."""
    from .rpe_kappa_schedule import _frac
    result = deepcopy(central or (next(iter(remote.values()), {})))
    result['schema'] = 'RPE_OPTIMIZER_ROUND_RESULT_V1'
    result['round'] = plan['round']
    result['partitioned_search'] = dict(parts=plan['parts'],packages=pbs_units(plan),coverage=coverage,
                                       pbs_complete=all_parts_finished(plan,coverage))
    methods = {}
    def best(rows):
        rows = [row for row in rows if isinstance(row,dict) and row.get('cost') is not None]
        return min(rows,key=lambda row:_frac(row['cost'])) if rows else None
    for method in plan['round']['methods']:
        owned = []
        if central and method in central.get('methods',{}):
            owned.append(('central', central['methods'][method]))
        parts = [unit for unit in pbs_units(plan)
                 if any(p['method']==method for p in unit_members(plan,unit))]
        owned += [(p['id'], remote[p['id']]['methods'][method]) for p in parts
                  if p['id'] in remote and method in remote[p['id']].get('methods',{})]
        items = [item for _, item in owned]
        if not items:
            methods[method] = dict(stop_reason='PBS_BLOCKS_PENDING',by_configuration=[],new_calls=0)
            continue
        combined = deepcopy(items[0])
        rows = {}
        for item in items:
            for row in item.get('by_configuration',[]):
                key=(row.get('configuration_id'),row.get('M'))
                if key not in rows or (row.get('best') and not rows[key].get('best')):
                    rows[key]=row
        combined['by_configuration']=list(rows.values())
        combined['new_calls']=sum(item.get('new_calls',0) for item in items)
        if any('hchain_search_stop' in item for item in items):
            stops = [item.get('hchain_search_stop') for item in items]
            combined['partition_hchain_search_stops'] = stops
            if None in stops:
                combined.pop('hchain_search_stop', None)
            else:
                combined['hchain_search_stop'] = partition_method_stop(stops)
        combined['partition_stop_reasons']=[item.get('stop_reason') for item in items]
        if 'budget' in combined:
            combined['budget']=dict(combined['budget'],max_new_q3=plan['round']['max_new_q3_per_method'][method],
                spent_before=sum((item.get('budget') or {}).get('spent_before',0) for item in items),
                new_calls=combined['new_calls'])
        combined['best']=best([item.get('best') for item in items])
        pending = any(not coverage.get(p['id'], {}).get('termination')
                      or method not in remote.get(p['id'], {}).get('methods', {}) for p in parts)
        if any(p.get('owner') == 'central' and p['method'] == method for p in plan['parts']):
            pending |= method not in (central or {}).get('methods', {})
        combined['stop_reason'] = ('PBS_BLOCKS_PENDING' if pending else
                                   partition_method_stop(combined['partition_stop_reasons']))
        scaled=[item['scaled_shots'] for item in items if item.get('scaled_shots')]
        if scaled:
            merged=deepcopy(scaled[0])
            for name in ('M12_best','all_M_best','comparison_only_best'):
                merged[name]=best([entry.get(name) for entry in scaled])
            for name in ('M12_minimum_status','all_M_minimum_status'):
                statuses={entry.get(name) for entry in scaled}
                # Partition-local proof is not a claim about unreturned blocks.
                if pending or len(statuses)!=1:
                    merged[name]='PROVISIONAL_EVALUATED_MINIMUM'
            compare, winner=merged['comparison_only_best'],merged['all_M_best']
            if compare and winner:
                delta=_frac(compare['cost'])-_frac(winner['cost'])
                merged['comparison_only_delta_RZ']=dict(numerator=delta.numerator,denominator=delta.denominator)
            else:
                merged['comparison_only_delta_RZ']=None
            if scope_map and method in scope_map['methods']:
                info=scope_map['methods'][method]
                merged['scope_coverage']=dict(merged.get('scope_coverage',{}),
                    requested=info['requested'],represented=sum(bool(r.get('configuration_id')) for r in info['rows']),
                    missing_count=sum(not bool(r.get('configuration_id')) for r in info['rows']),
                    logical_status_counts=info['counts'],scope_map='SCOPE_MAP.json')
            order = [row for entry in scaled for row in entry.get('estimated_order',[])]
            if order:
                order.sort(key=lambda row:(_frac(row['cost']),row['M'],row['configuration_id']))
                leading = {}
                for row in order:
                    row['leads_horizon'] = _frac(row['cost']) == leading.setdefault(row['M'],_frac(row['cost']))
                merged['estimated_order'] = order
            unpriced = {(row['configuration_id'],row['M']):row for entry in scaled
                        for row in entry.get('unpriced_feasible',[])}
            if unpriced:
                merged['unpriced_feasible']=list(unpriced.values())
            confirmations = [dict(row, partition_owner=owner)
                             for owner, item in owned
                             for row in (item.get('scaled_shots') or {}).get('closure_validation_candidates', ())]
            if confirmations:
                def confirmation_order(row):
                    cost = (row.get('allocation') or {}).get('cost')
                    return cost is None, _frac(cost) if cost is not None else 0, row['configuration_id'], row['M'], row['partition_owner']
                merged['closure_validation_candidates'] = sorted(confirmations, key=confirmation_order)
            combined['scaled_shots']=merged
        methods[method]=combined
    result['methods']=methods
    if plan['round'].get('hchain'):
        reports = [central or {}, *remote.values()]
        selection = plan.get('fixed_case_selection')
        if selection is None and 'case_ids' in plan['round']['hchain'] and 'plan' in plan['round']['hchain']:
            from .rpe_hchain_scope import fixed_plan
            _, physical = fixed_plan(plan['round']['hchain'])
            selection = fixed_case_selection(physical, plan['round'])
        result.pop('fixed_case_selection', None)
        if selection is not None:
            result['fixed_case_selection'] = selection
        if any('held_tasks' in report for report in reports):
            result['held_tasks_by_partition'] = {owner: report['held_tasks']
                for owner, report in [('central', central or {}), *remote.items()] if report.get('held_tasks')}
            result['held_tasks'] = {job: record for report in reports
                                    for job, record in report.get('held_tasks', {}).items()}
        if any(report.get('resume_records_exported') is False for report in reports):
            result['resume_records_exported']=False
        if any(report.get('report_phase')=='INTERMEDIATE' for report in reports):
            result['report_phase']='INTERMEDIATE'
        result['ready'] = sorted({cid for report in reports for cid in report.get('ready',[])})
        result['price_pruned'] = sorted({cid for report in reports for cid in report.get('price_pruned',[])})
        # Each report owns its fixed method/width unit; keep adaptive planning
        # and calibration diagnostics from all returned units, not just the
        # first one selected above for the report envelope.
        for field in ('adaptive_kappa_frontier', 'adaptive_price_calibration'):
            if any(field in report for report in reports):
                result[field] = [dict(row, partition_owner=owner)
                    for owner, report in [('central', central or {}), *remote.items()]
                    for row in report.get(field, [])]
        activations = {owner: report['adaptive_kappa_activation']
                       for owner, report in [('central', central or {}), *remote.items()]
                       if 'adaptive_kappa_activation' in report}
        if activations:
            result.pop('adaptive_kappa_activation', None)
            result['adaptive_kappa_activations'] = activations
            result['adaptive_kappa_rules'] = {owner: report.get('adaptive_kappa_rule')
                for owner, report in [('central', central or {}), *remote.items()]
                if report.get('adaptive_kappa_frontier')}
            result.pop('adaptive_kappa_rule', None)
        if any('matched_pr_price' in report for report in reports):
            matched = {}
            for owner, report in [('central', central or {}), *remote.items()]:
                for cid, checks in report.get('matched_pr_price', {}).items():
                    matched.setdefault(cid, []).extend(dict(check, partition_owner=owner) for check in checks)
            result['matched_pr_price'] = matched
        if any('adaptive_case_ids' in report for report in reports):
            result['adaptive_case_ids'] = sorted({cid for report in reports for cid in report.get('adaptive_case_ids', [])})
            aliases = {}
            for report in reports:
                for cid, owner in report.get('adaptive_kappa_aliases', {}).items():
                    if cid in aliases and aliases[cid] != owner:
                        raise ValueError('Conflicting adaptive physical aliases in partition reports')
                    aliases[cid] = owner
            result['adaptive_kappa_aliases'] = aliases
    return result


def publish_partition_view(run, *, locked=False):
    run=Path(run)
    if not locked:
        with (run/'ROUND_REPORT.lock').open('a+b') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            return publish_partition_view(run,locked=True)
    plan=read(run/'PBS_PARTITION_PLAN.json')
    history=run/'distributed'/'pbs'/'offline-history'
    def optional(path):
        return read(path) if saved_report_path(path).is_file() else None
    remote_maps={}
    remote_reports={}
    coverage={}
    for marker in (history/'coverage').glob('*.json'):
        for key,row in read(marker).get('parts',{}).items():
            old=coverage.get(key,{})
            if row.get('report_revision',0)>=old.get('report_revision',0):
                coverage[key]=row
    local_handoffs=local_handoff_coverage(plan,run/'distributed'/'pbs'/'partition-handoffs')
    for unit,row in local_handoffs.items():
        if coverage.get(unit,{}).get('termination'):raise ValueError('Local handoff also has PBS terminal evidence')
        coverage[unit]=row
    report_paths = [(part['id'],Path(local_handoffs[part['id']]['local_child']) if
                     part['id'] in local_handoffs and local_handoffs[part['id']].get('local_child') else history/'reports'/part['id'])
                    for part in pbs_units(plan)]
    files=[run/'SCOPE_MAP_CENTRAL.json',run/'ROUND_RESULT_CENTRAL.json']
    files.extend(root/name for _,root in report_paths for name in ('SCOPE_MAP.json','ROUND_RESULT.json'))
    revision = [['partition_report_format',PARTITION_REPORT_FORMAT]]
    revision += [[str(path),path.stat().st_mtime_ns,path.stat().st_size]
                 for path in map(saved_report_path,files) if path.is_file()]
    revision += [[key,row.get('termination')] for key,row in sorted(coverage.items()) if row.get('termination')]
    status=optional(run/'PBS_PARTITION_STATUS.json') or {}
    result_path = run/'ROUND_RESULT.json'
    hchain = plan['round'].get('hchain')
    if hchain:
        # Worker launchers also bundle this module, but only the controller publishes the view.
        from .rpe_search_view import publish_search_view
    if status.get('publication_revision')==revision:
        updated=dict(status,coverage=coverage,pbs_complete=all_parts_finished(plan,coverage))
        if updated!=status:
            atomic(run/'PBS_PARTITION_STATUS.json',updated)
        if hchain and result_path.is_file():
            publish_search_view(result_path)
        return
    for part,path in report_paths:
        if value:=optional(path/'SCOPE_MAP.json'):
            remote_maps[part]=value
        if value:=optional(path/'ROUND_RESULT.json'):
            remote_reports[part]=value
    local_map=optional(run/'SCOPE_MAP_CENTRAL.json')
    scope_map=None
    if local_map or remote_maps:
        scope_map=merge_partition_maps(plan,local_map,remote_maps)
        atomic(run/'SCOPE_MAP.json',scope_map)
    local_report=optional(run/'ROUND_RESULT_CENTRAL.json')
    winners={}
    if local_report or remote_reports:
        result=merge_partition_reports(plan,local_report,remote_reports,coverage,scope_map)
        atomic(result_path,result)
        if hchain:
            publish_search_view(result_path,result)
        write_partition_table(run/'PER_METHOD.csv',result['methods'])
        winners={method:(entry.get('scaled_shots') or {}).get('all_M_best')
                 for method,entry in result['methods'].items()}
        winners={method:{k:row[k] for k in ('configuration_id','M','cost') if k in row}
                 for method,row in winners.items() if row}
    atomic(run/'PBS_PARTITION_STATUS.json',dict(parts=plan['parts'],packages=pbs_units(plan),coverage=coverage,
            pbs_complete=all_parts_finished(plan,coverage),best_by_method=winners,publication_revision=revision))


def write_partition_table(path, methods):
    """Same user-facing method columns, with exact receipts kept in JSON."""
    import csv
    from .rpe_kappa_schedule import _frac
    def value(row,name):
        return row.get(name,'') if row else ''
    def bound(row,name):
        raw=value(row,name)
        if isinstance(raw,dict) and 'lower_30' in raw:
            return raw['lower_30' if name.endswith('lower') else 'upper_30']
        try:return '%.16e'%float(_frac(raw))
        except (ValueError,TypeError,KeyError):return raw
    temporary=Path(path).with_suffix('.tmp')
    with temporary.open('w',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow(['method','best_candidate','configuration','N_X','N_Y','status','MSE_lower','MSE_upper',
                         'cost_RZ','stop_reason','next_Q3_candidate','next_Q3_N_X','next_Q3_cost_RZ',
                         'ready_candidates','not_ready_candidates','evaluated'])
        for method,entry in methods.items():
            b,p=entry.get('best'),entry.get('pending_request')
            writer.writerow([method,value(b,'candidate'),json.dumps(value(b,'configuration')),
                ' '.join(map(str,value(b,'N_X'))),' '.join(map(str,value(b,'N_Y'))),
                value(b,'status'),bound(b,'MSE_lower'),bound(b,'MSE_upper'),value(b,'cost_display'),
                entry.get('stop_reason'),value(p,'candidate'),' '.join(map(str,value(p,'N_X'))),
                value(p,'cost'),len(entry.get('ready_candidates',[])),len(entry.get('not_ready_candidates',[])),
                entry.get('evaluated_count',len(entry.get('by_configuration',[])))])
    temporary.replace(path)
