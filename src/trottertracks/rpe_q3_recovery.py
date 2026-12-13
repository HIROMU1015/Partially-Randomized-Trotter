"""Operational Q3 retry classification. No scientific STOP is a retry reason."""
import json
import os
import re
from pathlib import Path
if __package__:
    from .rpe_pbs_ledger import LedgerUnavailable, ledger_path
else:  # The gateway packages this module at the zipapp root.
    try:
        from rpe_pbs_ledger import LedgerUnavailable, ledger_path
    except ModuleNotFoundError:
        from trottertracks.rpe_pbs_ledger import LedgerUnavailable, ledger_path

UNCERTAIN_LAUNCH = 'LAUNCH_STATE_UNCERTAIN_NO_ADAPTER_EXIT_RECEIPT'
IDENTITY = ('job_id', 'attempt_id', 'request_sha256')
LEGACY_REASONS = frozenset(('PBS_WALLTIME_TERMINATION_WITHOUT_Q3_OUTCOME',
                            'USER_INTERRUPTED_AT_RUN_SWITCH'))
PREPARATION_HORIZON_HOLD = 'PBS_PREPARATION_HORIZON_REJECTED_BEFORE_EXECUTION'
PREPARATION_WORKDIR_HOLD = 'PBS_PREPARATION_WORKDIR_MISSING_BEFORE_EXECUTION'
PF_CACHE_READ_ONLY_HOLD = 'PBS_PF_CACHE_READ_ONLY_BEFORE_EXECUTION'
# An H-chain startup identity hold rejects every later preparation in its
# dry-check. Such an attempt never started; a successor RUN regenerates it.
PREPARATION_STARTUP_HOLD = 'PBS_HCHAIN_STARTUP_IDENTITY_HOLD_BEFORE_EXECUTION'
DRY_CHECK_REJECTION = 'ValueError: Existing adapter dry-check failed'
SUPERVISOR_HORIZON_REASON = 'ValueError: PBS allocation has insufficient remaining time before execution'


def technical_exception_reason(summary, *, preparation=False):
    """The same narrowly typed terminal exception policy as preparation."""
    if not isinstance(summary, str):
        return None
    match = re.match(r'^(?:OSError|BlockingIOError|TimeoutError|ConnectionError|ConnectionResetError|ConnectionAbortedError|ConnectionRefusedError|BrokenPipeError): \[Errno (5|11|12|28|32|103|104|110|111|122)\]', summary)
    if match and (not preparation or match[1] in ('11','12','28','110','122')):
        return 'TECHNICAL_ERRNO_' + match[1]
    if not preparation and summary == 'TimeoutError: timed out':
        return 'TECHNICAL_ERRNO_110'
    if re.fullmatch(r'(?:MemoryError|numpy(?:\.[\w]+)*\._ArrayMemoryError)(?::.*)?', summary):
        return 'TECHNICAL_MEMORY_ERROR'
    return None


def read(path):
    try:
        value=json.loads(Path(path).read_bytes())
        return value if isinstance(value,dict) else None
    except (OSError, ValueError):
        return None


def terminal_log_reason(path):
    try:
        with Path(path).open('rb') as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell()-8192))
            lines = stream.read().decode(errors='replace').splitlines()
        return technical_exception_reason(next((line.strip() for line in reversed(lines) if line.strip()), ''))
    except OSError:
        return None


def preparation_failure_retry_reason(row, directory):
    """A transferred, drained provider failure, not a scientific result.

    Do not infer OOM from exit code 137 or from a generic PREPARATION_FAILED.
    Partial outputs and any explicit STOP remain in the original path.
    """
    directory=Path(directory)
    if (row.get('method') not in ('PREPARATION:signal','PREPARATION:compile','PREPARATION:audit')
            or row.get('host_id')!='local' or not row.get('attempt_id')
            or row.get('adopted_epoch') is not None or retry_blocked_by_detail(row.get('detail'))):
        return None
    outcome=read(directory/'OUTCOME.json') or {}
    provider=read(directory/'PREPARATION_RECEIPT.json') or {}
    receipt=read(directory/'PROCESS_RETURN.json') or {}
    prep=row['request']['preparation']
    diag=outcome.get('failure_diagnostic') or {}
    if not isinstance(diag,dict):return None
    if (outcome.get('status')!='PREPARATION_FAILED' or outcome.get('request_id')!=row['job_id']
            or outcome.get('request_sha256')!=row['request_sha256'] or outcome.get('stage')!=prep['stage']
            or outcome.get('source_manifest')!=prep['source'] or outcome.get('artifacts')!={}
            or outcome.get('git_bundles')!=[] or diag.get('phase')!='PROVIDER_RETURN'
            or diag.get('provider')!=prep.get('provider') or diag.get('scientific_body_started') is not True
            or diag.get('returned_artifacts')!=0 or provider.get('provider_session_drained') is not True
            or provider.get('source')!=prep['source'] or provider.get('automatic_retry') is not False
            or receipt.get('automatic_retry') is not False
            or (provider.get('returncode'),provider.get('signal')) != (diag.get('returncode'),diag.get('signal'))
            or not retryable_reason(outcome.get('failure_summary')) or potential_scientific_evidence(directory)):
        return None
    if provider.get('returncode') is None and provider.get('signal')==9:
        return 'WORKER_ABNORMAL_SIGNAL_9'
    if type(provider.get('returncode')) is int and provider['returncode']!=0 and provider.get('signal') is None:
        return technical_exception_reason(outcome.get('failure_summary'))
    return None


MEMORY_PREPARATION_STAGES = ('PREPARATION:signal', 'PREPARATION:compile', 'PREPARATION:audit')


def released_memory_preparation(row):
    """Use the worker's existing resource-release protocol for all preparation stages."""
    from . import rpe_local_audit_pilot as pressure
    detail = row.get('detail') or {}
    proof = detail.get(pressure.ENDED)
    return (row.get('method') in MEMORY_PREPARATION_STAGES and row.get('state') == 'UNKNOWN'
            and row.get('host_id') == 'local' and bool(row.get('attempt_id'))
            and detail.get(pressure.UNIFIED) is True and detail.get(pressure.ASSIGNED) is True
            and detail.get('resource_released') is True and isinstance(proof, dict)
            and proof.get('drained') is True and proof.get('live_headroom') is True
            and not proof.get('operator_stop')
            and all(proof.get(k) == row.get(k) for k in IDENTITY)
            and not retry_blocked_by_detail(detail))


def ended_pressure_attempt(row):
    """The memory pilot ended this attempt and released its resources.

    Nothing of the attempt is running. A drain that may not requeue it (user
    STOP or failure) stops waiting for it; its UNKNOWN row and owner remain for
    the next controller, which requeues it under the ordinary contract.
    """
    from . import rpe_local_audit_pilot as pressure
    detail = (row or {}).get('detail') or {}
    proof = detail.get(pressure.ENDED)
    return (bool(row) and row.get('state') == 'UNKNOWN' and row.get('host_id') == 'local'
            and bool(row.get('attempt_id')) and detail.get(pressure.ASSIGNED) is True
            and detail.get('resource_released') is True and isinstance(proof, dict)
            and proof.get('drained') is True and all(proof.get(k) == row.get(k) for k in IDENTITY))


def released_memory_preparation_evidence(row, worker, job, transfer, profile, *, binding=None):
    """Verify only the immutable stopped attempt under its process/spool locks.

    `binding` names the owning allocation (job_id, allocation_dir) when the
    caller is not that allocation itself: a stopped-resume keeper checks the
    ended session that owned the attempt instead of its own PBS environment.
    """
    from . import rpe_local_audit_pilot as pressure
    from .rpe_q3_store import digest

    if not released_memory_preparation(row):
        return None
    request = row['request']
    spec = request['preparation']
    if (row['method'] != 'PREPARATION:'+spec['stage'] or spec['provider'] != 'HCHAIN_SCOPED'
            or not pressure.request_allows_pressure_stop(request, row['contract'])
            or not pressure.request_allows_pressure_stop(request, (row['contract'] or {}).get('evaluation'))
            or row.get('completion_sha256') is not None or row.get('adopted_epoch') is not None):
        return None
    for directory in (worker, job, transfer):
        if directory.resolve() != directory:
            return None
    proof = row['detail'][pressure.ENDED]
    recorded = [worker/name for name in ('ASSIGNMENT.json','WORKER_PROFILE.json','WORKER_STATE.json',
                                         'PROCESS_RETURN.json',pressure.PBS.OWNER,'SUPERVISOR_STARTED.json')]
    absent = [directory/name for directory in (worker,job,transfer)
              for name in ('OUTCOME.json','PREPARATION_RECEIPT.json','COLLECTED_OUTCOME.json','API_RETURN.json',
                           'RESULT.json','STOP','STOP.json')]
    absent.extend(preparation_output_paths(row, worker))
    if not proof.get('provider_memory_failure'):
        absent.extend(worker/name for name in (pressure.PBS.REQUEST, pressure.PBS.INTERRUPTED))
    else:
        recorded.extend(worker/name for name in (pressure.MEMORY_FAILURE_STOP, pressure.BODY_LOG,
                                               pressure.PBS.REQUEST, pressure.PBS.INTERRUPTED))
    if any(path.is_symlink() for path in [*recorded,*absent,job/'REQUEST.json']):
        return None
    versions = {path:evidence_version(path) for path in (worker,job,transfer,job/'REQUEST.json',*recorded,*absent)}
    assignment, saved_profile, status, receipt, owner, supervisor = (
        read(worker/name) or {} for name in ('ASSIGNMENT.json','WORKER_PROFILE.json','WORKER_STATE.json',
                                             'PROCESS_RETURN.json',pressure.PBS.OWNER,'SUPERVISOR_STARTED.json'))
    saved_binding = saved_profile.get(pressure.PBS_POLICY) or pressure.unified_binding(saved_profile)
    current = binding if binding is not None else pressure.unified_binding(profile)
    if (not saved_binding or not current or saved_profile.get('host_id') != 'local'
            or any(owner.get(k) != saved_binding.get(b) or owner.get(k) != current.get(b)
                   for k,b in (('pbs_job_id','job_id'),('allocation_dir','allocation_dir')))
            or owner.get('token') != Path(owner['allocation_dir']).name
            or owner.get('supervisor_pid') != supervisor.get('pid')
            or any(assignment.get(k) != row[k] or owner.get(k) != row[k] for k in IDENTITY)
            or assignment.get(pressure.UNIFIED) is not True or assignment.get(pressure.ASSIGNED) is not True
            or assignment.get('request') != request or read(job/'REQUEST.json') != request
            or digest(request) != row['request_sha256'] or proof.get('pbs_job_id') != owner.get('pbs_job_id')
            or status.get('state') != 'UNKNOWN' or (status.get('detail') or {}).get('resource_released') is not True
            or status['detail'].get(pressure.ENDED) != proof or receipt.get('signal') not in (9,15)
            or receipt.get('automatic_retry') is not False or any(versions[p] is not None for p in absent)):
        return None
    ended = receipt.get(pressure.ENDED)
    if 'provider_memory_failure' in proof:
        ended = pressure.completed_logged_pbs_memory_failure(worker, assignment, saved_profile, owner, receipt)
    if ended != proof:
        return None
    return proof, versions


def interrupted_preparation_candidate(row):
    detail=row.get('detail') or {};proof=detail.get('pbs_attempt_exit') or {}
    return (isinstance(proof,dict) and row.get('state')=='UNKNOWN' and row.get('host_id')=='local' and row.get('attempt_id')
            and row.get('method') in ('PREPARATION:signal','PREPARATION:compile','PREPARATION:audit')
            and detail.get('resource_released') is True and not detail.get('preparation_retry_hold')
            and proof.get('session_ended') is True and proof.get('operator_stop') is False
            and all(proof.get(k)==row.get(k) for k in IDENTITY) and not retry_blocked_by_detail(detail))


def preparation_output_paths(row, worker):
    """The full declared output scope, including optional scientific evidence."""
    worker=Path(worker);prep=row['request']['preparation']
    names=[*prep['outputs'],*prep.get('optional_outputs',())]
    paths=[]
    for name in names:
        if not isinstance(name,str) or not name or Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('Unsafe preparation output')
        path=worker/name
        if path.resolve()!=path or path==worker:raise ValueError('Noncanonical preparation output')
        paths.append(path)
    if not paths:raise ValueError('Empty preparation output scope')
    return paths


def live_interrupted_preparation_proof(row, worker, job, transfer, versions):
    """Same ended-supervisor evidence as the release reconciler, without waiting for the keeper."""
    from .rpe_q3_store import digest
    if not interrupted_preparation_candidate(row):return None
    worker,job,transfer=map(Path,(worker,job,transfer))
    try:paths=preparation_output_paths(row,worker)
    except (ValueError,KeyError,TypeError):return None
    receipts=[worker/name for name in ('PBS_ATTEMPT_OWNER.json','ASSIGNMENT.json','WORKER_STATE.json',
        'PROCESS_RETURN.json','SUPERVISOR_STARTED.json','PBS_RELEASE_HANDOFF_RETRY.json',
        'PBS_ATTEMPT_STOP_REQUEST.json','PBS_ATTEMPT_INTERRUPTED.json')]
    if any(p.is_symlink() for p in receipts):return None
    initial={p:evidence_version(p) for p in (worker,job,transfer,*receipts,*paths)}
    owner=read(worker/'PBS_ATTEMPT_OWNER.json') or {}
    assignment=read(worker/'ASSIGNMENT.json') or {}
    state=read(worker/'WORKER_STATE.json') or {}
    proof=row['detail']['pbs_attempt_exit']
    receipt=read(worker/'PROCESS_RETURN.json') or {}
    exit_reason=interrupted_signal(receipt)
    if (not exit_reason or receipt.get('automatic_retry') is not False
            or state.get('state')!='UNKNOWN' or state.get('detail',{}).get('pbs_attempt_exit')!=proof
            or state['detail'].get('resource_released') is not True
            or any(owner.get(k)!=proof.get(k) or proof.get(k) is None for k in
                   (*IDENTITY,'allocation_dir','token','pbs_job_id','clock_id','supervisor_pid'))
            or any(assignment.get(k)!=row[k] for k in IDENTITY) or assignment.get('request')!=row['request']
            or digest(assignment.get('request'))!=row['request_sha256']
            or owner['supervisor_pid']!=(read(worker/'SUPERVISOR_STARTED.json') or {}).get('pid')
            or any((worker/name).exists() for name in ('PBS_RELEASE_HANDOFF_RETRY.json','PBS_ATTEMPT_STOP_REQUEST.json',
                                                       'PBS_ATTEMPT_INTERRUPTED.json'))):return None
    if any(potential_scientific_evidence(p) or any((p/name).exists() for name in
            ('OUTCOME.json','API_RETURN.json','PREPARATION_RECEIPT.json','COLLECTED_OUTCOME.json'))
           for p in (worker,job,transfer)):return None
    if any(p.exists() for p in paths):return None
    if retry_blocked_by_saved_evidence((worker,job,transfer),versions=versions):return None
    versions.update(initial)  # Preserve stamps from before the proof reads.
    return dict(proof,reason='PBS_SAME_RUN_PREPARATION_INTERRUPTED',exit_reason=exit_reason,
                scientific_execution_started=True)


def potential_scientific_evidence(directory, *, allow_attempt_stop=False):
    """Never discard a result or STOP awaiting collection/validation."""
    import os
    directory = Path(directory)
    errors = []
    def walk_error(error):
        # A missing directory has no saved evidence. An unreadable directory
        # cannot establish the absence of a result or scientific STOP.
        if not isinstance(error, FileNotFoundError) or Path(error.filename or directory) != directory:
            errors.append(error)
    for current, dirs, files in os.walk(directory, onerror=walk_error):
        dirs[:] = [d for d in dirs if d not in ('_dry_check', 'attempt-history')]
        if (not allow_attempt_stop or Path(current) != directory) and any(name in (
                'PBS_ATTEMPT_STOP_REQUEST.json', 'PBS_ATTEMPT_INTERRUPTED.json') for name in files):
            return True
        if any(name == 'STOP' or name.endswith('STOP.json') or name in (
                'RESULT.json', 'RESULT.json.gz', 'ARTIFICIAL_RESULT.json',
                'HCHAIN_RESULT.json', 'HCHAIN_RESULT.json.gz', 'HCHAIN_RESULT.json.zst', 'HCHAIN_RESULT.json.hexz',
                'FINITE_SUPPORT.json', 'FINITE_SUPPORT.json.gz',
                'COLLECTED_OUTCOME.json') for name in files):
            return True
    return bool(errors)


def interrupted_signal(receipt, *, confirmed_operator_stop=False):
    # A drained process killed by a signal did not achieve a scientific
    # verdict. Do not mislabel an abrupt SIGKILL as demonstrated OOM.
    if (receipt and receipt.get('returncode') is None
            and type(receipt.get('signal')) is int and receipt['signal'] in (2,9,15)):
        return 'WORKER_ABNORMAL_SIGNAL_'+str(receipt['signal'])
    # A shell/adapter may translate a signal to 128+signal. Only accept
    # this encoding with independently matched supervisor interruption
    # and ended-owner evidence; a bare exit code is not a retry reason.
    if (confirmed_operator_stop and receipt and receipt.get('signal') is None
            and type(receipt.get('returncode')) is int and receipt['returncode'] in (130,137,143)):
        return 'WORKER_ABNORMAL_SIGNAL_'+str(receipt['returncode']-128)
    return None


def _terminal_unknown_reason(outcome, receipt, job_id, log_reason=None):
    if (not isinstance(outcome, dict) or not isinstance(receipt, dict)
            or outcome.get('request_id') != job_id or outcome.get('status') != 'UNKNOWN'
            or outcome.get('MSE_lower') is not None or outcome.get('MSE_upper') is not None
            or receipt.get('automatic_retry') is not False
            or not (type(receipt.get('returncode')) is int or type(receipt.get('signal')) is int)):
        return None
    reason = technical_exception_reason(outcome.get('reason'))
    if reason is None and outcome.get('reason') == 'NO_WORKER_ARTIFACT_TO_COLLECT':
        reason = log_reason or interrupted_signal(receipt)
    return reason


def terminal_unknown(directory, job_id):
    """An already transferred typed operational failure, not a numerical answer."""
    directory = Path(directory)
    if potential_scientific_evidence(directory):
        return None
    return _terminal_unknown_reason(read(directory/'OUTCOME.json'), read(directory/'PROCESS_RETURN.json'),
                                    job_id, terminal_log_reason(directory/'WORKER_EXECUTE.log'))


def worker_exit(directory, assignment, *, ended, pbs_proof=None):
    """Only a drained exact session and no uncollected scientific result."""
    directory = Path(directory)
    if (not ended or assignment.get('request', {}).get('route', {}).get('kind') == 'preparation'
            or potential_scientific_evidence(directory)
            or (directory/'PBS_ATTEMPT_STOP_REQUEST.json').exists()
            or (pbs_proof and (pbs_proof.get('operator_stop') is not False or pbs_proof.get('session_ended') is not True
                or any(pbs_proof.get(k)!=assignment.get(k) for k in IDENTITY)))):
        return None
    # A failed scientific dry-check is not an abnormal worker disappearance.
    prelaunch = read(directory/'SUPERVISOR_PRELAUNCH_FAILURE.json') or {}
    dry = read(directory/'WORKER_DRY-CHECK_RETURN.json') or {}
    state = read(directory/'WORKER_STATE.json') or {}
    diagnostic = (state.get('detail') or {}).get('reason', '')
    typed_diagnostic = technical_exception_reason(prelaunch.get('reason') or diagnostic)
    if (prelaunch or (dry and (dry.get('returncode') != 0 or dry.get('signal') is not None))) and not typed_diagnostic:
        return None
    if isinstance(diagnostic,str) and re.match(r'^(?:ValueError|AssertionError|RuntimeError|TypeError|KeyError):', diagnostic):
        # The missing validated output is expected after an actual adapter crash;
        # its terminal exception (if any) is checked below instead.
        if diagnostic not in ('ValueError: Collection did not finish with a validated outcome',
                              'ValueError: No validated OUTCOME after collection'):
            return None
    outcome = read(directory/'OUTCOME.json')
    receipt = read(directory/'PROCESS_RETURN.json')
    reason = terminal_unknown(directory, assignment['job_id']) if outcome else None
    if outcome and reason is None:
        return None  # first collect or reconcile every other outcome
    if not outcome and (directory/'OUTCOME.json').exists():
        return None  # interrupted result write may still be recoverable
    if not outcome and receipt:
        if receipt.get('returncode') == 0 and receipt.get('signal') is None:
            return None
        reason = terminal_log_reason(directory/'WORKER_EXECUTE.log')
    # The reservation can end long after a completed nonzero adapter return.
    # That later scheduler event does not classify the earlier failure as a
    # technical interruption. Use it only for missing or interrupted returns.
    if (reason is None and pbs_proof and (interrupted_signal(receipt) or
            (receipt is None and not (directory/'PROCESS_RETURN.json').exists()))):
        if pbs_proof.get('scheduler_allocation_end'):
            reason = 'PBS_PHYSICAL_ALLOCATION_ENDED'
        elif pbs_proof.get('keeper_session_end'):
            reason = 'PBS_KEEPER_SESSION_ENDED'
    if reason is None and not outcome:
        reason = interrupted_signal(receipt)
    if reason is None and not receipt and not (directory/'PROCESS_RETURN.json').exists():
        reason = typed_diagnostic or 'WORKER_SESSION_ENDED_WITHOUT_RECEIPT'
    if reason is None:
        return None  # a generic nonzero exit is not evidence of a technical cause
    return dict({k: assignment[k] for k in IDENTITY}, reason=reason, session_ended=True,
                scientific_execution_started=(directory/'SCIENTIFIC_STARTING.json').exists(),
                operator_stop=False)


def retry_reason(reason):
    return isinstance(reason,str) and (reason in ('TECHNICAL_MEMORY_ERROR', 'PBS_PHYSICAL_ALLOCATION_ENDED',
                                 'PBS_KEEPER_SESSION_ENDED', 'WORKER_SESSION_ENDED_WITHOUT_RECEIPT', 'Q3_FAILED_OR_UNCONFIRMED')
                or re.fullmatch(r'(?:TECHNICAL_ERRNO_(5|11|12|28|32|103|104|110|111|122)|WORKER_ABNORMAL_SIGNAL_(2|9|15))', reason) is not None)


def proven_technical_exit(row):
    proof = (row.get('detail') or {}).get('technical_q3_exit') or {}
    reason = proof.get('reason', '')
    return bool(row.get('state') in ('UNKNOWN', 'ACCEPTED') and row.get('attempt_id') and row.get('host_id')
                and (row['state'] == 'ACCEPTED' or row['detail'].get('resource_released') is True)
                and not row['method'].startswith('PREPARATION:')
                and all(proof.get(k) == row.get(k) for k in IDENTITY)
                and proof.get('session_ended') is True and proof.get('operator_stop') is False
                and retry_reason(reason))


# Explicit scientific exclusions still stop a retry. Unknown/uncategorized
# failures are not a scientific verdict (user policy 2026-12-01).
SCIENCE_STOPS = ('COUNT_ONLY_SCOPE_EXCEEDED', 'OUTSIDE_VALIDATED_R3_SCALAR_EQUIVALENCE_DOMAIN',
                 'SCIENTIFIC_STOP', 'ARTIFICIAL_GATE_FAILURE', 'ACCEPTED_SUMMARY_INPUTS_UNAVAILABLE')


VALIDATION_HOLDS = frozenset(('OUTSIDE_DECLARED_TRANSITION_VERIFICATION_SCOPE',
                              'FINITE_SUPPORT_INTEGER_SCOPE_EXCEEDED',
                              'GOOD_SET_NOT_CLOSED_UNDER_ORIGINAL_DECODER'))


def validation_hold(reason):
    text = str(reason or '').removeprefix('ValueError: Worker reported UNKNOWN: ')
    return text if text in VALIDATION_HOLDS else None


def retryable_reason(reason, *, historical=False, repaired_validation=None):
    text=str(reason or '')
    code = validation_hold(reason)
    if code and code != repaired_validation:
        return False
    if any(code in text for code in SCIENCE_STOPS):
        return False
    if not historical and any(code in text for code in ('OPERATOR_PBS_ATTEMPT_STOP','USER_REQUESTED_STOP','STOP_REQUESTED')):
        return False
    return True


def retry_blocked_by_detail(detail, *, historical=False, repaired_validation=None):
    detail=detail or {}
    return (not retryable_reason(detail.get('reason'),historical=historical,repaired_validation=repaired_validation)
            or (not historical and any((detail.get(key) or {}).get('operator_stop') is True
                for key in ('technical_q3_exit','pbs_attempt_exit'))))


def evidence_version(path):
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns, info.st_size


def retry_blocked_by_saved_evidence(paths, *, historical=False, versions=None, repaired_validation=None):
    """Keep actual numerical verdicts and explicit STOPs, not partial output.

    An unreadable or incomplete result alone is no longer a permanent hold.
    The old attempt's files are retained and ordinary collection is preferred.
    """
    import os
    for directory in map(Path, paths):
        if versions is not None:
            versions[directory] = evidence_version(directory)
        for root, dirs, files in os.walk(directory):
            dirs[:]=[d for d in dirs if d not in ('_dry_check','attempt-history')]
            if versions is not None:
                # Capture before descending or reading. A late STOP, result, or
                # in-place update invalidates the decision before retirement.
                receipts = {'OUTCOME.json','COLLECTED_OUTCOME.json','PROCESS_RETURN.json'}
                for name in dirs + [name for name in files if name in receipts]:
                    path = Path(root)/name
                    versions[path] = evidence_version(path)
            if any(name=='STOP' or name.endswith('STOP.json') for name in files):
                return True
            if not historical and any(name in ('PBS_ATTEMPT_STOP_REQUEST.json','PBS_ATTEMPT_INTERRUPTED.json') for name in files):
                return True
            for name in ('OUTCOME.json','COLLECTED_OUTCOME.json'):
                if name not in files:continue
                # Exact MSE numerators/denominators can exceed Python's
                # decimal-digit conversion limit. Only read verdict metadata
                # here; never convert or re-evaluate scientific numbers.
                try:
                    outcome=json.loads((Path(root)/name).read_bytes(),parse_int=str)
                except (OSError,ValueError):
                    outcome=None
                if isinstance(outcome,dict) and (outcome.get('status') in (
                        'MODEL_BOUND_MEETS_ADOPTED_THRESHOLD','MODEL_BOUND_EXCEEDS_ADOPTED_THRESHOLD','INCONCLUSIVE')
                        or not retryable_reason(outcome.get('reason'),historical=historical,repaired_validation=repaired_validation)):
                    return True
    return False


def retry_proof(row, directory, *, historical=False, versions=None, repaired_validation=None):
    """Allow a failed/UNKNOWN allocation to retry without a known exit cause.

    A positive exit receipt is still useful for accounting; absence of one is
    recorded as unknown, not invented as a proven exit. Keep every old attempt.
    """
    if (not row or row.get('state') not in ('UNKNOWN','ACCEPTED') or not row.get('attempt_id')
            or not row.get('host_id') or row['method'].startswith('PREPARATION:')
            or (row.get('detail') or {}).get('prior_partition_reuse')):
        return None
    detail=row['detail']
    if row['state']=='ACCEPTED' and (detail.get('outcome_status')!='UNKNOWN' or not row.get('completion_sha256')):
        return None
    if detail.get('collection_retry_pending'):
        return None
    if detail.get('reason') == UNCERTAIN_LAUNCH and retry_blocked_by_detail(detail):
        return None
    if repaired_validation is not None:
        historical = False  # An explicit repair never overrides a STOP or an unsettled owner.
    if not historical and row['state'] == 'UNKNOWN':
        if detail.get('resource_released') is not True or detail.get('collection_retry_pending'):
            return None  # Preserve a possibly live owner or an outstanding collect-only retry.
    if retry_blocked_by_detail(detail,historical=historical,repaired_validation=repaired_validation):
        return None
    directory=Path(directory)
    archive=directory/'attempt-history'/row['attempt_id']
    transfer=directory.parents[2]/'distributed'/'transfers'/row['job_id']/row['attempt_id']
    copies=(directory,transfer,archive)
    if retry_blocked_by_saved_evidence(copies,historical=historical and detail.get('reason') != UNCERTAIN_LAUNCH,versions=versions,repaired_validation=repaired_validation):
        return None
    if proven_technical_exit(row):
        return row['detail']['technical_q3_exit']
    reason=next((reason for path in copies if (reason:=terminal_unknown(path,row['job_id']))),None)
    # The original recorded state and any incomplete results stay intact. A
    # started or ambiguous attempt remains charged. Do not invent end evidence.
    return dict({key:row[key] for key in IDENTITY},reason=reason or 'Q3_FAILED_OR_UNCONFIRMED',
                session_ended=True if row['state']=='ACCEPTED' else None,
                operator_stop=False,scientific_execution_started=True)


def legacy_retryable(hold):
    # Called only after the ordinary prior-scope/request/parent checks.
    return not hold.get('replay_exact') and retryable_reason(hold.get('reason'),historical=True)


def recovery_candidate_ids(holds):
    """Only already validated recoverable allocations, not bare historical IDs."""
    from .rpe_scaled_shots import indexed_holds
    return {(hold['method'], cid) for (cid, _), hold in indexed_holds(holds).items()
            if hold.get('technical_recovery') and not hold.get('replay_exact')}


def prior_job_directory(hold):
    parent = Path(hold['parent_directory'])
    method, jid = hold['method'], hold['job_id']
    return parent if (parent.parent.name, parent.name) == (method, jid) else parent/'jobs'/method/jid


def prior_history_holds(holds):
    protected = set()
    for hold in holds:
        job = prior_job_directory(hold)
        if hold.get('recovery_blocker') == 'PREDECESSOR_RESULT_TO_VALIDATE':
            continue  # The ordinary history reader still validates the exact result and route.
        if not hold.get('technical_recovery') or hold.get('kind') == 'LOCAL_INTERRUPTED_WRITE' or not (job/'OUTCOME.json').is_file():
            protected.add(job.resolve())
    return protected


def unconfirmed_predecessor(hold):
    # Untyped entries in a verified partition are exact old distributed UNKNOWN
    # rows. Missing end evidence is an uncertainty, including for legacy diagnostics.
    return (hold.get('reason') == UNCERTAIN_LAUNCH or
            (not hold.get('kind') and hold.get('state', 'UNKNOWN') == 'UNKNOWN' and
             all(hold.get(k) for k in ('attempt_id','host_id','request_sha256'))))


def partition_recovery(hold):
    """Refresh an already validated fixed partition hold on its execution host."""
    from .rpe_q3_store import digest
    hold = dict(hold)
    hold.pop('recovery_blocker', None)
    repaired = hold.get('repaired_validation')
    uncertain = unconfirmed_predecessor(hold)
    historical = not (repaired or uncertain)
    if hold.get('replay_exact') or not retryable_reason(hold.get('reason'), historical=historical,
                                                       repaired_validation=repaired):
        return dict(hold, technical_recovery=False)
    method, jid = hold['method'], hold['job_id']
    job = prior_job_directory(hold)
    request = read(job/'REQUEST.json')
    reason = None
    if not request and ((job/'REQUEST.json').exists() or not uncertain):
        reason = 'PREDECESSOR_REQUEST_UNAVAILABLE'
    elif request and (request.get('request_id') != jid or request.get('method') != method or
          any(request.get(key) != hold[key] for key in ('configuration_id', 'N_X', 'N_Y')) or
          digest(request) != hold.get('request_sha256')):
        reason = 'PREDECESSOR_REQUEST_MISMATCH'
    elif retry_blocked_by_saved_evidence((job,), historical=historical, repaired_validation=repaired):
        reason = 'PREDECESSOR_RESULT_OR_STOP'
        if (job/'OUTCOME.json').is_file() and not any(f.name == 'STOP' or f.name.endswith('STOP.json')
                or not historical and f.name in ('PBS_ATTEMPT_STOP_REQUEST.json','PBS_ATTEMPT_INTERRUPTED.json')
                for f in job.rglob('*')):
            try:
                outcome = json.loads((job/'OUTCOME.json').read_bytes(), parse_int=str)
            except (OSError, ValueError):
                outcome = None
            if (job/'PROCESS_RETURN.json').is_file() and isinstance(outcome, dict) and outcome.get('request_id') == jid and outcome.get('status') in (
                    'MODEL_BOUND_MEETS_ADOPTED_THRESHOLD','MODEL_BOUND_EXCEEDS_ADOPTED_THRESHOLD','INCONCLUSIVE'):
                reason = 'PREDECESSOR_RESULT_TO_VALIDATE'
    elif uncertain:
        # The parent matched this exact request before freezing the partition.
        # A node may not mount the old run. Missing files do not prove an exit.
        reason = uncertain_owner_blocker(job, hold)
    elif hold.get('kind') in ('LEGACY_FAILED_RETURN', 'LOCAL_INTERRUPTED_WRITE', 'PBS_ENDED_UNKNOWN'):
        # The parent validated these typed receipts before packaging this partition.
        return dict(hold, technical_recovery=True, legacy_terminal=True)
    elif not prior_terminal_failure(job, repaired_validation=repaired, expected_owner=hold):
        reason = 'PREDECESSOR_OWNER_UNCONFIRMED'
    if reason:
        return dict(hold, technical_recovery=False, recovery_blocker=reason)
    return dict(hold, technical_recovery=True)


def uncertain_owner_blocker(job, hold):
    """Honor newer positive evidence without requiring an unreachable exit receipt."""
    import sqlite3
    from contextlib import closing

    if not (hold.get('attempt_id') and hold.get('host_id') and
            re.fullmatch(r'[0-9a-f]{64}', str(hold.get('request_sha256')))):
        return 'PREDECESSOR_OWNER_UNCONFIRMED'
    owner = read(job/'LAUNCH.json')
    if owner and any(owner.get(k) != hold[k] for k in ('host_id', 'attempt_id')):
        return 'PREDECESSOR_OWNER_UNCONFIRMED'
    try:
        queue = ledger_path(job.parents[2], write=False)
    except LedgerUnavailable:
        return 'PREDECESSOR_OWNER_UNCONFIRMED'
    if queue.is_file():
        try:
            with closing(sqlite3.connect(queue.resolve().as_uri()+'?mode=ro', uri=True)) as db:
                row = db.execute('SELECT method,host_id,attempt_id,request_sha256,state,detail FROM jobs WHERE job_id=?',
                                 (hold['job_id'],)).fetchone()
            if row:
                if row[:4] != tuple(hold[k] for k in ('method','host_id','attempt_id','request_sha256')):
                    return 'PREDECESSOR_OWNER_UNCONFIRMED'
                detail = json.loads(row[5])
                if (row[4] != 'UNKNOWN' or detail.get('collection_retry_pending') or
                        retry_blocked_by_detail(detail)):
                    return 'PREDECESSOR_OWNER_UNCONFIRMED'
        except (sqlite3.Error, ValueError):
            return 'PREDECESSOR_OWNER_UNCONFIRMED'
    return None


def prior_terminal_failure(job, *, repaired_validation=None, expected_owner=None):
    """Validate an exact ended predecessor against its durable queue, read-only."""
    import sqlite3
    from contextlib import closing
    from .rpe_q3_store import digest

    job = Path(job)
    parent = job.parents[2]
    try:
        launch, end = read(parent/'LAUNCH.json'), read(parent/'EXIT.json')
        if not launch or not end or not launch.get('invocation_id') or launch['invocation_id'] != end.get('invocation_id'):
            return None
        owner, request = read(job/'LAUNCH.json'), read(job/'REQUEST.json')
        if not owner or not request:
            return None
        with closing(sqlite3.connect(ledger_path(parent, write=False).resolve().as_uri()+'?mode=ro', uri=True)) as db:
            db.row_factory = sqlite3.Row
            raw = db.execute('SELECT job_id,method,state,host_id,attempt_id,request_sha256,detail,completion_sha256 FROM jobs WHERE job_id=?', (job.name,)).fetchone()
        if not raw:
            return None
        row = dict(raw)
        row['detail'] = json.loads(row['detail'])
        if expected_owner and any(row[key] != expected_owner[key] for key in ('attempt_id','host_id','request_sha256')
                                  if key in expected_owner):
            return None
        if ((row['method'], row['host_id'], row['attempt_id'], row['request_sha256']) !=
                (job.parent.name, owner.get('host_id'), owner.get('attempt_id'), digest(request))
                or (request.get('method'), request.get('request_id')) != (row['method'],job.name)):
            return None
        proof=retry_proof(row,job,historical=True,repaired_validation=repaired_validation)
        reason=proof['reason'] if proof else None
        if reason:
            hold = dict(method=row['method'], job_id=job.name, parent_directory=str(parent),
                        configuration_id=request['configuration_id'], N_X=request['N_X'], N_Y=request['N_Y'],
                        reason=reason, technical_recovery=True)
            if row['detail'].get('reason') == UNCERTAIN_LAUNCH:
                hold.update(reason=UNCERTAIN_LAUNCH, attempt_id=row['attempt_id'], host_id=row['host_id'],
                            request_sha256=row['request_sha256'])
            return hold
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
        return None
    return None


def released_prior_owner(executor, job, proposal):
    """An explicit verified hold releases only its named predecessor."""
    job = Path(job)
    from . import rpe_method_optimizer as O
    for hold in getattr(executor, 'prior_q3_holds', ()):
        if not hold.get('technical_recovery') or hold['method'] != executor.method or hold['job_id'] != job.name:
            continue
        parent = Path(hold['parent_directory'])
        old = parent if parent.name == job.name and parent.parent.name == executor.method else parent/'jobs'/executor.method/job.name
        if (old.resolve() != job.resolve() or hold['configuration_id'] != proposal['configuration_id']
                or O.interleave(hold['N_X'],hold['N_Y']) != tuple(proposal['vector'])):
            continue
        if unconfirmed_predecessor(hold) and hold.get('request_sha256'):
            return partition_recovery(hold)['technical_recovery']
        repaired = hold.get('repaired_validation')
        if retry_blocked_by_saved_evidence((job,),historical=not repaired, repaired_validation=repaired):
            return False
        request = read(job/'REQUEST.json')
        if not request or request.get('configuration_id') != proposal['configuration_id'] or O.interleave(request['N_X'],request['N_Y']) != tuple(proposal['vector']):
            return False
        # The legacy manifest already proves its predecessor's termination.
        # For live-ledger history recheck the exact old invocation at dispatch.
        return bool(hold.get('legacy_terminal') or prior_terminal_failure(job,
                    repaired_validation=hold.get('repaired_validation')))
    return False


def recovery_result_check(executor, holds):
    """Compare independently validated results only for previously ambiguous attempts."""
    from collections import defaultdict
    from itertools import combinations
    from . import rpe_method_optimizer as O
    from .rpe_q3_evaluation import same_q3_bounds
    from .rpe_q3_store import digest

    indexed = defaultdict(list)
    for hold in holds:
        if hold.get('parent_directory') and (unconfirmed_predecessor(hold) or hold.get('technical_recovery')
                or hold.get('recovery_blocker') == 'PREDECESSOR_RESULT_TO_VALIDATE'):
            indexed[hold['configuration_id'], O.interleave(hold['N_X'], hold['N_Y'])].append(hold)
    if executor is None or not indexed:
        return None

    def check(proposal, answer):
        cid, vector = proposal['configuration_id'], tuple(proposal['vector'])
        owners = indexed.get((cid, vector))
        if (not owners or answer.get('status') not in (O.PASS, O.FAIL, 'INCONCLUSIVE')
                or any(answer.get(k) is None for k in ('MSE_lower','MSE_upper'))):
            return []
        current = executor.job_dir(proposal)
        paths = {current: None}
        for owner in owners:
            paths[prior_job_directory(owner)] = owner.get('request_sha256')
            for base in executor.prior_run_dirs:
                path = base/'jobs'/owner['method']/owner['job_id']
                paths.setdefault(path, None)  # A different retry can have its own request digest.
        selected = (executor.root/answer['job']).resolve() if answer.get('job') else None
        records = [(answer.get('job'), answer)]
        for path, expected_digest in paths.items():
            if not (path/'OUTCOME.json').is_file() or path.resolve() == selected:
                continue
            receipt = read(path/'PROCESS_RETURN.json')
            request = read(path/'REQUEST.json')
            if (not receipt or receipt.get('returncode') != 0 or receipt.get('signal') is not None
                    or not request or request.get('request_id') != path.name or request.get('method') != executor.method
                    or request.get('configuration_id') != cid or (request.get('N_X'),request.get('N_Y')) != O.split(vector)
                    or expected_digest and digest(request) != expected_digest):
                continue
            if not executor.prior_same_route(path, cid, request=request):
                continue
            try:
                outcome, _ = O.job_outcome(path, metadata_only=True)
                if outcome.get('request_id') != path.name:
                    continue
                record = executor.ingest_prior(path, proposal)
            except (OSError, ValueError, KeyError, TypeError):
                continue  # A partial or invalid late receipt is not a second scientific result.
            if (record.get('status') in (O.PASS, O.FAIL, 'INCONCLUSIVE') and record.get('MSE_lower') is not None
                    and record.get('MSE_upper') is not None and 0 <= record['MSE_lower'] <= record['MSE_upper']):
                records.append((str(path), record))
        if any(not same_q3_bounds(left, right) for (_, left), (_, right) in combinations(records, 2)):
            return [dict(job=job, **{k:r[k] for k in ('status','MSE_lower','MSE_upper')}) for job,r in records]
        return []
    return check


def discover_prior_holds(parents, problem):
    """Find positively terminated technical rows without scanning raw Q3 trees."""
    import sqlite3
    from contextlib import closing
    for parent in map(Path, parents):
        previous = read(parent/'PROBLEM.json')
        if not previous or any(previous.get(key) != problem.get(key) for key in ('problem','rpe','target','accuracy')):
            continue
        try:
            queue = ledger_path(parent, write=False)
        except LedgerUnavailable:
            continue
        if not queue.is_file():
            continue
        try:
            with closing(sqlite3.connect(queue.resolve().as_uri()+'?mode=ro', uri=True)) as db:
                rows = db.execute("""SELECT method,job_id FROM jobs WHERE method NOT LIKE 'PREPARATION:%'
                    AND (state='UNKNOWN'
                      OR state='ACCEPTED' AND json_extract(detail,'$.outcome_status')='UNKNOWN')""").fetchall()
        except sqlite3.Error:
            continue
        for method, job_id in rows:
            hold = prior_terminal_failure(parent/'jobs'/method/job_id)
            if hold:
                yield hold


def archive_attempt(directory, archive):
    import filecmp
    import os
    archive.mkdir(parents=True, exist_ok=True)
    def move(source, target):
        if source.is_symlink() or target.is_symlink():
            raise ValueError('Unexpected symlink in attempt archive: '+str(source))
        if not target.exists():
            os.replace(source,target)
        elif source.is_dir() and target.is_dir():
            for child in source.iterdir():
                move(child,target/child.name)
            source.rmdir()
        elif source.is_file() and target.is_file() and (source.samefile(target) or filecmp.cmp(source,target,shallow=False)):
            source.unlink()  # same bytes already safely archived
        else:
            raise ValueError('Conflicting previous attempt archive: '+str(target))
    for path in directory.iterdir():
        if path.name not in ('REQUEST.json','attempt-history'):
            move(path,archive/path.name)


Q3_LEDGER_METHODS = "SELECT DISTINCT method FROM jobs WHERE method NOT LIKE 'PREPARATION:%'"


def coverage_holds(directory, db):
    """Compact existing terminal Q3 ownership for a finished independent block."""
    from .rpe_q3_store import digest
    rows = db.execute(f"""SELECT job_id,method,state,host_id,attempt_id,request_sha256,detail,completion_sha256,request
        FROM jobs WHERE method IN ({Q3_LEDGER_METHODS}) AND state IN ('UNKNOWN','ACCEPTED') AND (state='UNKNOWN'
             OR json_extract(detail,'$.outcome_status')='UNKNOWN') ORDER BY rowid""")
    for raw in rows:
        row = dict(zip(('job_id','method','state','host_id','attempt_id','request_sha256','detail','completion_sha256','request'),raw))
        row['detail'], request = json.loads(row['detail']), json.loads(row['request'])
        job = directory/'jobs'/row['method']/row['job_id']
        if digest(request) != row['request_sha256']:
            continue
        # A live block's termination marker does not prove that its worker exited.
        code = validation_hold(row['detail'].get('reason')) or validation_hold(
            (read(job/'OUTCOME.json') or {}).get('reason'))
        proof = retry_proof(row,job,repaired_validation=code)
        reason = (code or proof['reason']) if proof else None
        if reason:
            charges = db.execute("SELECT COALESCE(sum(json_extract(detail,'$.charged')),0) FROM events WHERE job_id=? AND event='Q3_TECHNICAL_REQUEUED'",(row['job_id'],)).fetchone()[0]
            yield dict({k:row[k] for k in ('job_id','method','state','attempt_id','request_sha256')},
                configuration_id=request['configuration_id'], N_X=request['N_X'], N_Y=request['N_Y'],
                reason=reason, technical_retry_charges=charges,
                technical_attempt_charge=int(proof.get('scientific_execution_started') is not False))


PREPARATION_OPERATOR_STOP = 'OPERATOR_PBS_ATTEMPT_STOP'


def missing_preparation_workdir(worker, identity, request, log):
    """Confirm a preparation supervisor could not start on the original node."""
    assignment = read(worker/'ASSIGNMENT.json') or {}
    profile = read(worker/'WORKER_PROFILE.json') or {}
    state = read(worker/'WORKER_STATE.json') or {}
    cwd = profile.get('root')
    if (any(assignment.get(k) != v for k, v in identity.items())
            or profile.get('host_id') != 'local' or assignment.get('request') != request
            or read(worker/'ORIGINAL_REQUEST.json') != request
            or state.get('state') != 'UNKNOWN' or (state.get('detail') or {}).get('reason') != UNCERTAIN_LAUNCH
            or not isinstance(cwd, str) or not Path(cwd).is_absolute() or Path(cwd).exists()):
        return False
    # The supervisor must write its start record and process lock before it
    # can run either the dry check or the scientific command.
    if not {p.name for p in worker.iterdir()} <= {
        'ASSIGNMENT.json', 'ORIGINAL_REQUEST.json', 'OWNED_RESOURCES.json', 'TRANSPORT_TIMING.jsonl',
        'WORKER_PROFILE.json', 'WORKER_STATE.json', 'WORKER_SUPERVISOR.log',
    } or (worker/'WORKER_SUPERVISOR.log').stat().st_size:
        return False
    error = 'FileNotFoundError: [Errno 2] No such file or directory: ' + repr(cwd)
    return any('in _launch\n' in trace and 'cwd=profile[\'root\']' in trace and error in trace.splitlines()
               for trace in log.split('Traceback (most recent call last):'))


def ended_preparation_holds(part, db, sessions, *, legacy_pf=False, retry_stopped_preparation=(), held_attempt=None,
                            same_run_interrupted_only=False, retry_release_signal=False, preserve_signal_leaves=False,
                            retry_release_audit=False):
    """Classify strictly proved, uncollected H-chain preparation exits.

    The old record stays UNKNOWN and its evidence stays intact. Only a
    different ended-run successor may regenerate the missing preparation leaf.
    """
    from .rpe_dry_check_recovery import dry_check_rejection, supervisor_prelaunch_rejection
    from .rpe_q3_store import digest
    import fcntl
    from contextlib import nullcontext
    part = Path(part)
    root = part.parents[2]
    if (read(part/'STOP_REQUESTED.json') or {}).get('reason') != 'PBS_BLOCK_HANDOFF':
        return
    terminal = {r['session']:r for r in sessions.values()
                if (r.get('session_end') or {}).get('reason') == 'WORKER_EXIT'
                and r['session_end'].get('returncode') == 0}
    query=(
            "SELECT job_id,method,attempt_id,request_sha256,request,detail,completion_sha256,started_epoch "
            "FROM jobs WHERE state='UNKNOWN' AND method LIKE 'PREPARATION:%'")
    args=()
    if held_attempt is not None:
        query += ' AND job_id=? AND attempt_id=?'
        args=(held_attempt.parent.name,held_attempt.name)
    local_job = os.environ.get('PBS_JOBID')
    local_session = next(iter(terminal.values())) if len(sessions) == len(terminal) == 1 else None
    if local_session and (local_session.get('session_start') or {}).get('job_id') != local_job:
        local_session = None
    worker_log = None
    for jid, method, attempt, sha, raw, detail_raw, completion, started in db.execute(query,args):
        try:
            if held_attempt is not None and part/'worker'/str(jid)/str(attempt) != held_attempt:
                continue
            if not all(isinstance(x,str) and Path(x).name==x and x not in ('','.','..')
                       for x in (jid,attempt,method)) or completion:
                continue
            request, detail = json.loads(raw), json.loads(detail_raw)
            prep = request['preparation']
            if (detail.get('automatic_retry') is not False or detail.get('collection_retry_pending')
                    or digest(request) != sha or request.get('request_id') != jid
                    or method != 'PREPARATION:'+prep['stage']):
                continue
            operator_interruption = False
            if legacy_pf:
                if method != 'PREPARATION:signal' or prep.get('provider') != 'PF_SIGNALS':
                    continue
            elif request.get('method') != 'HCHAIN' or prep.get('provider') != 'HCHAIN_SCOPED':
                continue
            worker = part/'worker'/jid/attempt
            job = part/'jobs'/method/jid
            transfer = part/'distributed/transfers'/jid/attempt
            if worker.resolve()!=worker or job.resolve()!=job or transfer.resolve()!=transfer:
                continue
            if (local_session and not legacy_pf and not same_run_interrupted_only and started is None
                    and detail.get('reason') == UNCERTAIN_LAUNCH and not transfer.exists()):
                if worker_log is None:
                    log_path = part/'distributed/LOCAL_WORKER.log'
                    with log_path.open('rb') as stream:
                        stream.seek(max(0, log_path.stat().st_size - 65536))
                        worker_log = stream.read(65536).decode(errors='replace')
                identity = dict(job_id=jid, attempt_id=attempt, request_sha256=sha)
                if (missing_preparation_workdir(worker, identity, request, worker_log)
                        and not any(potential_scientific_evidence(path)
                                    for path in (job, part/'jobs'/method.replace(':', '-')/jid))):
                    yield dict(identity, method=method, state='UNKNOWN', reason=PREPARATION_WORKDIR_HOLD,
                               session_ended=True, resource_released=True, session=local_session['session'],
                               pbs_job=local_job)
                    continue
            if detail.get('resource_released') is not True:
                continue
            owner, assignment, receipt, state = (read(worker/name) for name in (
                'PBS_ATTEMPT_OWNER.json','ASSIGNMENT.json','PROCESS_RETURN.json','WORKER_STATE.json'))
            identity = dict(job_id=jid, attempt_id=attempt, request_sha256=sha)
            if (not all((owner,assignment,state)) or read(job/'REQUEST.json') != request
                    or any(owner.get(k)!=v or assignment.get(k)!=v for k,v in identity.items())
                    or assignment.get('request') != request or assignment.get('method') != method
                    or state.get('state')!='UNKNOWN' or (state.get('detail') or {}).get('resource_released') is not True):
                continue
            session = terminal.get(owner.get('token'))
            if (session is None or owner.get('pbs_job_id') != session['session_start']['job_id']
                    or Path(owner['allocation_dir']) != root/'allocations'/session['session']):
                continue
            if legacy_pf and not same_run_interrupted_only:
                prelaunch = dry_check_rejection(worker, assignment)
                if (not prelaunch or prelaunch['kind'] != 'FAILED_DRY_CHECK_BEFORE_EXECUTION'
                        or prelaunch != detail.get('prelaunch_rejection')
                        or prelaunch != state['detail'].get('prelaunch_rejection')
                        or owner.get('supervisor_pid') != (read(worker/'SUPERVISOR_STARTED.json') or {}).get('pid')):
                    continue
                with (worker/'WORKER_DRY-CHECK.log').open('rb') as log:
                    log.seek(max(0, (worker/'WORKER_DRY-CHECK.log').stat().st_size-4096))
                    tail = log.read(4096)
                if (b'in _metadata_input_repository' not in tail
                        or not re.search(rb"OSError: \[Errno 30\] Read-only file system: '[^'\n]+/IMPORT\.lock'", tail)):
                    continue
                reason = PF_CACHE_READ_ONLY_HOLD
            elif detail.get('reason') == SUPERVISOR_HORIZON_REASON:
                if same_run_interrupted_only:
                    continue
                prelaunch = supervisor_prelaunch_rejection(worker, assignment)
                if (not prelaunch or prelaunch != detail.get('prelaunch_rejection')
                        or prelaunch != state['detail'].get('prelaunch_rejection')
                        or owner.get('supervisor_pid') != (read(worker/'SUPERVISOR_STARTED.json') or {}).get('pid')
                        or prelaunch.get('reason') != SUPERVISOR_HORIZON_REASON):
                    continue
                reason = PREPARATION_HORIZON_HOLD
            elif detail.get('reason') == DRY_CHECK_REJECTION and not legacy_pf:
                if same_run_interrupted_only:
                    continue
                prelaunch = dry_check_rejection(worker, assignment)
                if (not prelaunch or prelaunch['kind'] != 'FAILED_DRY_CHECK_BEFORE_EXECUTION'
                        or prelaunch != detail.get('prelaunch_rejection')
                        or prelaunch != state['detail'].get('prelaunch_rejection')
                        or owner.get('supervisor_pid') != (read(worker/'SUPERVISOR_STARTED.json') or {}).get('pid')):
                    continue
                with (worker/'WORKER_DRY-CHECK.log').open('rb') as log:
                    log.seek(max(0, (worker/'WORKER_DRY-CHECK.log').stat().st_size-4096))
                    tail = log.read(4096)
                held = re.search(rb'ValueError: HCHAIN_STARTUP_IDENTITY_HOLD: ([^\n]+)\s*$', tail)
                if (not held or Path(held[1].decode(errors='replace'))
                        not in (part/'worker'/'HCHAIN_STARTUP_HOLDS').glob('[0-9a-f]'*64+'.json')):
                    continue
                reason = PREPARATION_STARTUP_HOLD
            else:
                proof = detail.get('pbs_attempt_exit') or {}
                reason = interrupted_signal(receipt, confirmed_operator_stop=proof.get('operator_stop') is True)
                if (not reason or receipt.get('automatic_retry') is not False
                        or any(proof.get(k) != owner[k] for k in (*IDENTITY,'allocation_dir','token','pbs_job_id',
                                                                 'clock_id','supervisor_pid'))
                        or proof.get('session_ended') is not True
                        or state['detail'].get('pbs_attempt_exit') != proof):
                    continue
                if proof.get('operator_stop') is True:
                    if same_run_interrupted_only:
                        continue
                    if (not (method == 'PREPARATION:compile'
                             or method == 'PREPARATION:signal' and retry_release_signal and held_attempt == worker
                             or method == 'PREPARATION:audit' and retry_release_audit and held_attempt == worker)
                            or (jid, attempt) not in retry_stopped_preparation
                            or detail.get('reason') != PREPARATION_OPERATOR_STOP
                            or read(worker/'PBS_ATTEMPT_STOP_REQUEST.json') != owner
                            or owner['supervisor_pid'] != (read(worker/'SUPERVISOR_STARTED.json') or {}).get('pid')):
                        continue
                    interruption = read(worker/'PBS_ATTEMPT_INTERRUPTED.json') or {}
                    if (interruption.get('action') != 'SIGNAL_ADAPTER_GROUP'
                            or any(interruption.get(k) != v for k,v in owner.items())):
                        continue
                    operator_interruption = True
                    reason = PREPARATION_OPERATOR_STOP
                elif proof.get('operator_stop') is not False:
                    continue
                if same_run_interrupted_only and (
                        owner.get('supervisor_pid') != (read(worker/'SUPERVISOR_STARTED.json') or {}).get('pid')
                        or (worker/'PBS_ATTEMPT_STOP_REQUEST.json').exists()
                        or retry_blocked_by_detail(detail)
                        or retry_blocked_by_detail(state['detail'])):
                    continue
            if reason in (PREPARATION_HORIZON_HOLD, PF_CACHE_READ_ONLY_HOLD, PREPARATION_STARTUP_HOLD) and any(
                    (d/name).exists() for d in (job,transfer)
                    for name in ('PROCESS_RETURN.json','SCIENTIFIC_STARTING.json','PREPARATION_STARTED.json')):
                continue
            # An existing output/receipt might still be collectable. Do not
            # convert that situation to a new calculation or erase any files.
            if any(potential_scientific_evidence(d, allow_attempt_stop=operator_interruption and d == worker)
                   or any((d/name).exists() for name in
                   ('OUTCOME.json','PREPARATION_RECEIPT.json','COLLECTED_OUTCOME.json'))
                   for d in (worker,job,transfer)):
                continue
            outputs=prep['outputs']
            if method == 'PREPARATION:audit' and isinstance(outputs, list):
                outputs = [*outputs, *prep.get('optional_outputs', ())]
            preserve = preserve_signal_leaves and retry_release_signal and operator_interruption and method == 'PREPARATION:signal'
            if (not isinstance(outputs,list) or not outputs or any(not isinstance(n,str)
                    or Path(n).is_absolute() or '..' in Path(n).parts or not n
                    or (worker/n).exists() and not preserve for n in outputs)):
                continue
            # The same-RUN release reconciler already owns this exact
            # attempt lock throughout its proof and queue transaction.
            with (nullcontext() if held_attempt==worker else (worker/'WORKER_PROCESS.lock').open('rb')) as lock:
                if lock is not None:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                yield dict(job_id=jid,method=method,state='UNKNOWN',attempt_id=attempt,
                    request_sha256=sha,reason=reason,session_ended=True,
                    resource_released=True,session=session['session'],pbs_job=owner['pbs_job_id'])
        except (OSError,ValueError,KeyError,TypeError,AttributeError):
            continue


def unsettled_coverage(coverage):
    """Only positive terminal inventory may subtract from UNKNOWN ownership."""
    from collections import Counter
    counts = coverage.get('counts')
    if not isinstance(counts,dict):
        return True
    terminal = Counter()
    seen = set()
    if coverage.get('termination'):
        for row in coverage.get('technical_q3_holds', []):
            key=(row.get('method'),row.get('job_id'))
            if (key in seen or not row.get('attempt_id') or not row.get('request_sha256')
                    or row.get('state') not in ('UNKNOWN','ACCEPTED') or key[0] not in counts
                    or key[0].startswith('PREPARATION:') or not (retry_reason(row.get('reason')) or validation_hold(row.get('reason')))
                    or re.fullmatch(r'[0-9a-f]{64}',str(row.get('request_sha256'))) is None):
                return True
            seen.add(key)
            terminal[key[0],row['state']]+=1
        for row in coverage.get('technical_preparation_holds', []):
            key=(row.get('method'),row.get('job_id'))
            if (key in seen or not row.get('attempt_id') or not row.get('job_id')
                    or row.get('state')!='UNKNOWN' or key[0] not in counts
                    or not key[0].startswith('PREPARATION:')
                    or row.get('session_ended') is not True or row.get('resource_released') is not True
                    or not row.get('session') or not row.get('pbs_job')
                    or row.get('reason') not in ('WORKER_ABNORMAL_SIGNAL_2','WORKER_ABNORMAL_SIGNAL_9',
                                                 'WORKER_ABNORMAL_SIGNAL_15', PREPARATION_HORIZON_HOLD,
                                                 PF_CACHE_READ_ONLY_HOLD, PREPARATION_OPERATOR_STOP,
                                                 PREPARATION_WORKDIR_HOLD, PREPARATION_STARTUP_HOLD)
                    or (row.get('reason') == PF_CACHE_READ_ONLY_HOLD and key[0] != 'PREPARATION:signal')
                    or (row.get('reason') == PREPARATION_OPERATOR_STOP and key[0] != 'PREPARATION:compile')
                    or re.fullmatch(r'[0-9a-f]{64}',str(row.get('request_sha256'))) is None):
                return True
            seen.add(key)
            terminal[key[0],'UNKNOWN']+=1
        if any(value>counts[method].get(state,0) for (method,state),value in terminal.items()):
            return True
    return any(total.get(state,0)-terminal[method,state]>0 for method,total in counts.items()
               for state in ('ASSIGNED','STARTING','RUNNING','UNKNOWN','COMPLETED_PENDING_TRANSFER'))


def collection_retry_pending(directory):
    """True only for a clean execute and a positively identified technical collect failure."""
    directory = Path(directory)
    receipt = read(directory/'PROCESS_RETURN.json')
    collect = read(directory/'WORKER_COLLECT_RETURN.json')
    if (not receipt or receipt.get('returncode') != 0 or receipt.get('signal') is not None or not collect
            or (collect.get('returncode') in (0, 2) and collect.get('signal') is None)
            or (directory/'PBS_ATTEMPT_STOP_REQUEST.json').exists() or (directory/'PBS_ATTEMPT_INTERRUPTED.json').exists()):
        return False
    log = directory/'WORKER_COLLECT.log'
    if not log.exists():
        # Resume even if the worker stopped after moving the log but before
        # moving the matching failed receipt.
        marker = directory/'WORKER_COLLECT_RETURN.json'
        try:
            log = directory/'collection-history'/str(marker.stat().st_mtime_ns)/log.name
        except FileNotFoundError:
            return False
    return bool(terminal_log_reason(log) or interrupted_signal(collect))


def local_collection_pending(run, row):
    """Recover an existing same-node spool before an old UNKNOWN can be redispatched."""
    if row['host_id'] != 'local' or row['state'] != 'UNKNOWN':
        return False
    profile = read(Path(run)/'distributed/LOCAL_WORKER.json') or {}
    if profile.get('host_id') != 'local' or not profile.get('work_dir'):
        return False
    attempt = Path(profile['work_dir'])/row['job_id']/row['attempt_id']
    state = read(attempt/'WORKER_STATE.json') or {}
    if not (state.get('state') == 'COMPLETED_PENDING_TRANSFER'
            or (state.get('state') == 'UNKNOWN' and ((state.get('detail') or {}).get('collection_retry_pending')
                                                      or collection_retry_pending(attempt)))):
        return False
    assignment = read(attempt/'ASSIGNMENT.json') or {}
    return all(assignment.get(key) == row[key] for key in IDENTITY)


def prepare_collection_retry(directory, *, ended):
    """Release only a failed collect receipt; never relaunch the scientific body."""
    import os
    from .rpe_worker_storage import filesystem_clock
    directory = Path(directory)
    if not ended or not collection_retry_pending(directory):
        return False
    history=directory/'collection-history'
    retries=list(history.iterdir()) if history.is_dir() else []
    marker=directory/'WORKER_COLLECT_RETURN.json'
    try:before=marker.stat()
    except FileNotFoundError:return False
    clock=filesystem_clock(directory)
    # The failed receipt uses the filesystem's time, not this compute node's
    # wall clock. An unavailable or changed receipt retains its cooldown.
    if (clock is None or clock[0]!=before.st_dev
            or clock[1]-before.st_mtime_ns < min(1800,30*2**min(len(retries),6))*10**9
            or evidence_version(marker)!= (before.st_dev,before.st_ino,before.st_mtime_ns,before.st_ctime_ns,before.st_size)):
        return False
    previous=history/str(before.st_mtime_ns)
    previous.mkdir(parents=True,exist_ok=True)
    # Keep the old diagnostics. The ordinary collect path then recomputes
    # only the validation/publication of existing scientific artifacts.
    log=directory/'WORKER_COLLECT.log'
    if log.exists():os.replace(log,previous/log.name)
    os.replace(marker,previous/marker.name)
    return True
