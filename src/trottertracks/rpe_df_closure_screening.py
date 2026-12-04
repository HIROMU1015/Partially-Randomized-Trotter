"""Screen closure-only failures without changing the fixed provider or receipt."""
from copy import deepcopy
import math
from pathlib import PurePosixPath


CONFIRM_TOLERANCE = 1e-9
SCREEN_TOLERANCE = 1e-8
FAILURE = 'RAW_CORRECTED_CLOSURE_GATE'
MARKER = 'df_closure_screening'
BUNDLE_TAG = 'DF_SCREENING_BUNDLE'
LOCAL_MEAN = 'LOCAL_FINITE_MEAN_NOT_RMSE_QUALIFIED'


def closure_observation(residual=None):
    """Classify an independently measured vector residual for exploration."""
    if residual is None:
        return dict(status='UNMEASURED', residual=None)
    if type(residual) not in (float, int) or not math.isfinite(residual) or residual < 0:
        raise ValueError('Invalid independently measured signal closure')
    if residual <= CONFIRM_TOLERANCE:
        status = 'WITHIN_STRICT_TOLERANCE'
    elif residual <= SCREEN_TOLERANCE:
        status = 'WITHIN_EXPLORATORY_TOLERANCE'
    else:
        status = 'OUTSIDE_TOLERANCE'
    return dict(status=status, residual=residual)


def recorded_closure(record):
    """Use a residual with independent propagation and matching allowance evidence."""
    if record.get('raw_corrected_independent_propagation') is not True:
        return closure_observation()
    numerical = record.get('numerical')
    signal = record.get('signal')
    allowance = signal.get('allowance_evidence') if isinstance(signal, dict) else None
    observed = numerical.get('closure') if isinstance(numerical, dict) else None
    recorded = allowance.get('raw_corrected_vector_closure') if isinstance(allowance, dict) else None
    if observed is None or recorded is None:
        raise ValueError('Missing independently measured signal closure evidence')
    if type(recorded) not in (int, float) or observed != recorded:
        raise ValueError('Inconsistent independently measured signal closure evidence')
    return closure_observation(observed)


def confirmation_rounds(horizon, observations, screening):
    """Identify rounds without a strict closure check, including old raw-only receipts."""
    pending = {}
    for m in range(horizon + 1):
        key = str(m)
        if key in screening:
            pending[key] = screening[key]
            continue
        entry = observations.get(key) or closure_observation()
        if entry['status'] != 'WITHIN_STRICT_TOLERANCE':
            pending[key] = entry
    return pending


def screening_enabled(settings, plan):
    """The exploratory route can screen full packets under the H4 PR-DF contract."""
    rounds = plan.get('rounds', ())
    requested = [row for row in rounds if row.get('decision') == 'REQUEST']
    return (settings.get('closure_screening') is True and settings.get('exploratory_cost') is True
            and not plan.get('terminal_reference')
            and [row.get('m') for row in rounds] == list(range(13)) and bool(requested)
            and all(row.get('decision') in ('REQUEST', 'REUSE') for row in rounds)
            and all(row.get('job', {}).get('physical_context', {}).get('binding', {}).get('system') == 'H4'
                    for row in requested))


def closure_only_failure(record):
    numerical = record.get('numerical') or {}
    residual = numerical.get('closure')
    evidence = (record.get('signal') or {}).get('allowance_evidence') or {}
    return (record.get('status') == 'NUMERICAL_FAILURE'
            and record.get('numerical_failure_reasons') == [FAILURE]
            and numerical.get('gate_pass') is False and numerical.get('exact_tail_gate_pass') is True
            and record.get('raw_corrected_independent_propagation') is True
            and record.get('scalar_once') is True
            and type(residual) in (float, int) and math.isfinite(residual)
            and CONFIRM_TOLERANCE < residual <= SCREEN_TOLERANCE
            and residual == evidence.get('raw_corrected_vector_closure'))


def screening_rounds(frozen, execution, read_raw):
    """Return the closure-only rounds of a complete, source-bound provider attempt."""
    plan = frozen['plan']
    jobs = {r['m']: r['job'] for r in plan['rounds'] if r['decision'] == 'REQUEST'}
    if (execution.get('schema') != 'PR_DF_CANDIDATE_SIGNAL_EXECUTION_V1'
            or execution.get('status') != 'PARTIAL_OR_HELD_NO_RETRY'
            or execution.get('automatic_retry') is not False
            or execution.get('configuration_id') != plan['configuration_id']
            or execution.get('requested_rounds') != list(jobs)
            or execution.get('unknown_provider_calls') != 0):
        return []
    rows = execution.get('rows', [])
    if [r.get('m') for r in rows] != list(jobs):
        return []
    provisional = []
    for row in rows:
        m = row['m']
        path = (PurePosixPath(frozen['output_directory'])/'raw'/f'm{m}.json').as_posix()
        if row.get('raw_path') != path:
            return []
        record = read_raw(path)
        if any(record.get(k) != jobs[m].get(k) for k in
               ('m', 'B_configuration_id', 'B_candidate_id', 'B_identity', 'B_law_binding', 'physical_context')):
            return []
        if row.get('status') == 'VALID' and record.get('status') == LOCAL_MEAN and record['numerical']['gate_pass'] is True:
            continue
        if row.get('status') != 'NUMERICAL_OR_INPUT_GATE_FAILED' or not closure_only_failure(record):
            return []
        provisional.append(m)
    return provisional


def screening_copy(record, original):
    """A separate carrier for the existing evaluator, retaining measured evidence."""
    if not closure_only_failure(record):
        raise ValueError('DF record is not eligible for closure screening')
    copy = deepcopy(record)
    copy.update(status=LOCAL_MEAN, numerical_failure_reasons=[])
    copy['numerical'].update(gate_pass=True, **{MARKER: dict(
        threshold=SCREEN_TOLERANCE, final_threshold=CONFIRM_TOLERANCE,
        closure=record['numerical']['closure'], original=original)})
    return copy


def packet_screening(packet):
    return {str(mean['m']): observations[MARKER] for mean in packet.get('means', ())
            if MARKER in (observations := (mean.get('uncertainty') or {}).get('numerical_observations') or {})}


def screening_locator(locator):
    return PurePosixPath((locator or {}).get('path') or '').name == BUNDLE_TAG + '.json'
