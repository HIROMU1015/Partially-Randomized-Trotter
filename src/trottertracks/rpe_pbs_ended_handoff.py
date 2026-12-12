"""Read-only reconciliation of an ended, legacy independent PBS search.

The transferred source ledger stays unchanged.  A separate local history can
reuse completed receipts and retain unresolved owners without pretending that
the old partition negotiated a normal handoff or a normal EXIT.
"""
from pathlib import Path
from contextlib import contextmanager, closing
import hashlib
import json
import os
import re
import shutil
import sqlite3

from .rpe_pbs_ledger import ledger_path

from .rpe_q3_coordinator import digest


SOURCE = 'PBS_ENDED_SOURCE.json'


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def scheduler_receipt(path):
    """Read the existing targeted qstat output, not a newly invented EXIT."""
    text = Path(path).read_text()
    jobs = re.findall(r'^Job Id:\s*(\S+)\s*$', text, re.M)
    states = re.findall(r'^\s*job_state\s*=\s*(\S+)\s*$', text, re.M)
    if len(jobs) != 1 or states != ['F']:
        raise ValueError('Original PBS allocation is not positively ended')
    return jobs[0]


def source_path(path):
    # A fixed independent PLAN specifies how archived input paths are mounted
    # on PBS. Do not rewrite the original ended-PBS source evidence.
    from .rpe_pbs_offline import mapped_paths
    mapping=json.loads(os.environ.get('RPE_PBS_FIXED_PATH_MAP','{}'))
    return Path(mapped_paths(str(path),sorted(mapping.items(),key=lambda item:-len(item[0]))))


def source_parts(source, problem):
    from .rpe_pbs_offline import independent_plan, pbs_units, unit_members, restrict_round
    from .rpe_search_continuation import _legacy_problem_identity

    parent = source_path(source['original_run']).resolve()
    job = scheduler_receipt(source_path(source['scheduler_record']))
    if (read(parent/'RUN_LINEAGE.json').get('retained_pbs_job_id') != job
            or not any(a.get('observed', {}).get('job_id') == job
                       for a in read(parent/'distributed/pbs/STATE.json')['allocations'].values())
            or read(parent/'LAUNCH.json')['invocation_id'] != read(parent/'EXIT.json')['invocation_id']):
        raise ValueError('Ended PBS reservation does not belong to the stopped original run')
    plan = read(parent/'PBS_PARTITION_PLAN.json')
    if not independent_plan(plan):
        raise ValueError('Original PBS partition is not independent')
    snapshot = source_path(source['snapshot']).resolve()
    parts = {}
    for unit in pbs_units(plan):
        name = unit['id']; part = snapshot/name
        round_ = read(part/'ROUND.json'); fixed = read(part/'FIXED_INPUTS.json')
        expected = restrict_round(plan, unit_members(plan, unit))
        def budgets(spec):
            return spec.get('executor',{}).get('distributed',{}).get('preparation',{}).get('budgets',{})
        if (round_['methods'] != expected['methods']
                or round_['search_overrides']['requested_widths'] != expected['search_overrides']['requested_widths']
                or round_.get('method_overrides',{}) != expected.get('method_overrides',{})
                or round_['search_overrides'].get('scaled_shots') != expected['search_overrides'].get('scaled_shots')
                or round_['max_new_q3_per_method'] != expected['max_new_q3_per_method']
                or budgets(round_) != budgets(expected)
                or _legacy_problem_identity(read(part/'PROBLEM.json')) != _legacy_problem_identity(problem)
                or _legacy_problem_identity(fixed['problem']) != _legacy_problem_identity(problem)):
            raise ValueError('Original PBS package scope or scientific identity differs: '+name)
        parts[name] = part
    if set(source['parts']) != set(parts):
        raise ValueError('Transferred PBS packages differ from original allocation')
    return parts


@contextmanager
def ledger(part):
    with closing(sqlite3.connect(ledger_path(part, write=False, require_ended=True).resolve().as_uri()+'?mode=ro&immutable=1', uri=True)) as db:
        db.row_factory = sqlite3.Row
        yield db


def owner_record(part, item):
    with ledger(part) as db:
        row = db.execute('SELECT * FROM jobs WHERE job_id=?', (item['job_id'],)).fetchone()
    if row is None or row['attempt_id'] != item['attempt_id'] or row['request_sha256'] != item['request_sha256']:
        raise ValueError('Transferred PBS attempt owner differs')
    request = json.loads(row['request'])
    if digest(request) != row['request_sha256'] or request.get('request_id') != row['job_id']:
        raise ValueError('Transferred PBS request differs')
    return row, request


def worker_receipt(part, row, request):
    path = part/'worker'/row['job_id']/row['attempt_id']
    assignment = read(path/'ASSIGNMENT.json')
    if (assignment['job_id'], assignment['attempt_id'], assignment['request_sha256']) != (
            row['job_id'], row['attempt_id'], digest(request)):
        raise ValueError('Original PBS worker assignment differs')
    return path, read(path/'WORKER_STATE.json')['state']


def check_q3_receipt(path, request):
    """Use the ordinary Q3 identity/receipt check; no evaluator is invoked."""
    from types import SimpleNamespace
    from . import rpe_method_optimizer as O
    receipt = read(path/'PROCESS_RETURN.json')
    if (receipt.get('returncode') != 0 or receipt.get('signal') is not None
            or read(path/'OUTCOME.json').get('request_id') != request['request_id']):
        raise ValueError('PBS Q3 receipt did not complete')
    view = SimpleNamespace(root=path, route=lambda _: request['route'],
                           expected_for=lambda cid, rule: request['expected'],
                           scope_unknown=lambda job, proposal, result: result)
    result = O.Executor.ingest(view, path, dict(configuration_id=request['configuration_id'],
        vector=O.interleave(request['N_X'], request['N_Y']), origin=request.get('origin')), calls=0)
    if result['status'] not in (O.PASS, O.FAIL, 'INCONCLUSIVE'):
        raise ValueError('PBS Q3 outcome identity differs')


def verify_unknown_q3(history, fixed, problem):
    source = read(history/SOURCE)
    parts = source_parts(source, problem)
    if fixed.get('replay_exact') or fixed['part'] not in parts:
        raise ValueError('An ended PBS UNKNOWN attempt is not a retry authorization')
    part = parts[fixed['part']]
    row, request = owner_record(part, fixed)
    path, state = worker_receipt(part, row, request)
    job = history/'jobs'/fixed['method']/fixed['job_id']
    original = part/'jobs'/fixed['method']/fixed['job_id']
    launch = read(original/'LAUNCH.json')
    if (row['state'] != 'RUNNING' or row['method'] != fixed['method'] or state != 'UNKNOWN'
            or (launch.get('host_id'),launch.get('attempt_id')) != (row['host_id'],row['attempt_id'])
            or (path/'OUTCOME.json').exists() or (path/'PROCESS_RETURN.json').exists()
            or (job/'OUTCOME.json').exists() or read(job/'REQUEST.json') != request
            or read(original/'REQUEST.json') != request or read(job/'LAUNCH.json') != launch):
        raise ValueError('Unresolved PBS Q3 evidence differs')
    from .rpe_q3_recovery import retry_blocked_by_saved_evidence
    recoverable=not retry_blocked_by_saved_evidence((job,original,path),historical=True)
    return dict(fixed, parent_directory=str(history.resolve()), configuration_id=request['configuration_id'],
                N_X=request['N_X'], N_Y=request['N_Y'], reason='ENDED_PBS_ATTEMPT_UNKNOWN_NO_RETRY',
                **({'technical_recovery':True,'legacy_terminal':True} if recoverable else {}))


def failed_preparations(history, problem):
    """Return exact failed preparation owners, never successful evidence."""
    source = read(history/SOURCE); parts = source_parts(source, problem)
    expected = set()
    for name, part in parts.items():
        with ledger(part) as db:
            expected.update((name, row['job_id']) for row in db.execute(
                "SELECT job_id,detail FROM jobs WHERE state='ACCEPTED' AND method LIKE 'PREPARATION:%'")
                if json.loads(row['detail']).get('outcome_status')=='PREPARATION_FAILED')
    if (len(source['failed_preparation'])!=len(expected) or
            {(item['part'],item['job_id']) for item in source['failed_preparation']} != expected):
        raise ValueError('Failed PBS preparation owners are missing or duplicated')
    failed = []
    for item in source['failed_preparation']:
        part = parts[item['part']]; row, request = owner_record(part, item)
        path = part/'jobs'/row['method'].replace(':', '-')/row['job_id']
        outcome, receipt = read(path/'OUTCOME.json'), read(path/'PROCESS_RETURN.json')
        if (row['state'] != 'ACCEPTED' or not row['method'].startswith('PREPARATION:')
                or json.loads(row['detail']).get('outcome_status') != 'PREPARATION_FAILED'
                or not row['completion_sha256'] or outcome.get('status') != 'PREPARATION_FAILED'
                or outcome.get('request_sha256') != row['request_sha256']
                or read(path/'REQUEST.json') != request or receipt.get('returncode') in (None, 0)):
            raise ValueError('Failed PBS preparation evidence differs')
        failed.append(dict(item, request=request))
    return failed


def prior_failed_preparations(prior_dirs, problem):
    failed = []
    for directory in prior_dirs:
        path = Path(directory).resolve()
        if (path/SOURCE).is_file():
            failed.extend(failed_preparations(path, problem))
    return failed


def reusable_history_roots(prior_dirs, problem):
    """Recognize only the old exported history and its reconciled receipts."""
    prior = {Path(p).resolve() for p in prior_dirs}
    roots = set()
    for path in prior:
        if not (path/SOURCE).is_file():continue
        source = read(path/SOURCE); source_parts(source,problem)
        roots.add(path)
        original = source_path(source['original_run']).resolve()/'distributed/pbs/offline-history'
        if original.resolve() in prior:roots.add(original.resolve())
    return roots


def prepare_history(original_run, snapshot, scheduler_record, output, problem):
    """Create a separate reusable history from the already transferred bytes."""
    parent, snapshot, output = map(lambda p: Path(p).resolve(), (original_run, snapshot, output))
    if output.exists():
        raise ValueError('Use a new isolated history directory')
    plan = read(parent/'PBS_PARTITION_PLAN.json')
    from .rpe_pbs_offline import pbs_units
    source = dict(original_run=str(parent), snapshot=str(snapshot), scheduler_record=str(Path(scheduler_record).resolve()),
                  parts=[u['id'] for u in pbs_units(plan)], failed_preparation=[])
    parts = source_parts(source, problem)
    old_history = parent/'distributed/pbs/offline-history'
    completed = []; holds = []; failed = []
    for name, part in parts.items():
        with ledger(part) as db:
            if db.execute('pragma quick_check').fetchone()[0] != 'ok':
                raise ValueError('Transferred PBS ledger is not readable')
            rows = db.execute("SELECT * FROM jobs WHERE state IN ('ACCEPTED','RUNNING')").fetchall()
        for row in rows:
            job, method, state = row['job_id'], row['method'], row['state']
            item = dict(part=name, job_id=job, method=method, attempt_id=row['attempt_id'], request_sha256=row['request_sha256'])
            if method.startswith('PREPARATION:'):
                if state=='ACCEPTED' and json.loads(row['detail']).get('outcome_status')=='PREPARATION_FAILED':
                    failed.append(item)
                elif state!='ACCEPTED' or not (old_history/'jobs'/method.replace(':','-')/job/'OUTCOME.json').is_file():
                    raise ValueError('Additional preparation output/owner requires reconciliation: '+job)
                continue
            if method!='PR_DF':
                raise ValueError('Unexpected PBS Q3 method: '+method)
            if state=='ACCEPTED' and (old_history/'jobs'/method/job/'OUTCOME.json').is_file():
                continue
            row, request = owner_record(part, item)
            original = part/'jobs'/method/job
            if read(original/'REQUEST.json') != request:
                raise ValueError('Missing or different original PBS request')
            receipt_path = original
            if state=='RUNNING':
                receipt_path, worker_state = worker_receipt(part,row,request)
                if worker_state=='UNKNOWN' and not (receipt_path/'OUTCOME.json').exists() and not (receipt_path/'PROCESS_RETURN.json').exists():
                    holds.append(dict(item, kind='PBS_ENDED_UNKNOWN', parent_directory=str(output)))
                    continue
                if worker_state!='COMPLETED_PENDING_TRANSFER':
                    raise ValueError('PBS Q3 owner still needs reconciliation: '+job)
            check_q3_receipt(receipt_path, request)
            completed.append((item, original, receipt_path))
    source['failed_preparation']=failed
    output.mkdir(parents=True)
    write(output/SOURCE,source)
    failed_preparations(output,problem)
    for item, original, receipt_path in completed:
        job=output/'jobs'/item['method']/item['job_id'];job.mkdir(parents=True)
        for filename in ('REQUEST.json','LAUNCH.json'):
            shutil.copyfile(original/filename,job/filename)
        for filename in ('OUTCOME.json','PROCESS_RETURN.json'):
            shutil.copyfile(receipt_path/filename,job/filename)
        write(job/'IMPORTED.json',item)
    for item in holds:
        original=parts[item['part']]/'jobs'/item['method']/item['job_id'];job=output/'jobs'/item['method']/item['job_id'];job.mkdir(parents=True)
        for filename in ('REQUEST.json','LAUNCH.json'):
            shutil.copyfile(original/filename,job/filename)
        verify_unknown_q3(output,item,problem)
    expected_artifacts = {sha for item in failed for sha in read(
        parts[item['part']]/'jobs'/item['method'].replace(':','-')/item['job_id']/'OUTCOME.json').get('artifacts',{}).values()}
    for sha in expected_artifacts:
        if not re.fullmatch('[0-9a-f]{64}',sha):raise ValueError('Invalid partial artifact identity')
        path=snapshot/'partial-artifacts'/sha
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
            raise ValueError('Recovered partial signal artifact differs')
        target=output/'distributed/artifacts'/path.name[:2]/path.name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
    return dict(prior_run_dirs=[str(old_history),str(output)],prior_q3_holds=holds,
                completed_q3=len(completed),failed_preparation=len(failed))
