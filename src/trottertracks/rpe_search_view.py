"""Small display projection of an already saved H-chain round report."""

from contextlib import suppress
from datetime import datetime, timezone
from decimal import Decimal, localcontext
from functools import lru_cache
from fractions import Fraction
import json
import logging

from .rpe_kappa_schedule import _frac, approximate_ratio, is_hex_text
from .rpe_saved_report import read_saved_report, saved_report_path

SUMMARY = 'SEARCH_MAP_SUMMARY.json'
RESULT = 'ROUND_RESULT.json'
PASS = 'MODEL_BOUND_MEETS_ADOPTED_THRESHOLD'

SCOPE_FIELDS = {
    'formulas': '公式', 'width_over_h': 'Δ/h', 'prefixes': '接頭辞', 'kappas': 'κ',
    'K': 'K', 'p_values': 'p', 'L_D_values': 'L_D',
    'delta_over_h_values': 'Δ/h', 'requested_delta_pf_values': 'Δ',
    'absolute_kappa_values': '絶対κ', 'absolute_kappa_bounds': '絶対κの範囲',
    'configuration_ids': '構成ID',
}
CONFIG_FIELDS = {
    'formula': '公式', 'delta_over_h': 'Δ/h', 'width_over_h': 'Δ/h', 'p': 'p', 'L_D': 'L_D',
    'absolute_kappa': 'κ', 'kappa': 'κ', 'K': 'K', 'M': 'M',
    'delta_pf': 'Δ', 'requested_delta_pf': '指定Δ',
}


def report_revision(stat):
    return f'{stat.st_ino}-{stat.st_size}-{stat.st_mtime_ns}'


def read_report(path):
    return read_saved_report(path, parse_int=lambda text: text if len(text) > 1000 else int(text))


def display(value):
    """Keep exact prices and shot counts safe from JavaScript number conversion."""
    if isinstance(value, Fraction):
        from .rpe_method_optimizer import jsonable
        value = jsonable(value, hex_integers=True)
    if isinstance(value, dict) and 'numerator' in value and 'denominator' in value:
        if (is_hex_text(value['numerator']) or is_hex_text(value['denominator'])) and value.get('display'):
            return value['display']  # new PBS RUNs save large exact integers in hexadecimal
        numerator, denominator = (hex(v) if type(v) is int and v.bit_length() > 3322 else str(v)
                                  for v in (value['numerator'], value['denominator']))
        return numerator if denominator == '1' else f'{numerator}/{denominator}'
    if isinstance(value, list):
        items = ', '.join(display(item) for item in value[:32])
        return items + (f' …（全{len(value)}件）' if len(value) > 32 else '')
    if isinstance(value, dict):
        return ', '.join(f'{key}={display(item)}' for key, item in value.items())
    return str(value)


def fields(document, labels):
    return {label: display(document[key]) for key, label in labels.items() if document.get(key) is not None}


def detail_bound(value, direction):
    if isinstance(value, Fraction):
        value = dict(numerator=value.numerator, denominator=value.denominator)
    if isinstance(value, dict) and 'numerator' in value and 'denominator' in value:
        if any(is_hex_text(v) or (type(v) is int and v.bit_length() > 3322)
               for v in (value['numerator'], value['denominator'])):
            number = approximate_ratio(value['numerator'], value['denominator'])
        else:
            with localcontext() as context:
                context.prec = 8
                number = Decimal(value['numerator']) / Decimal(value['denominator'])
        return f'{number:.7E}' if number else '0'
    if isinstance(value, dict):
        return value.get(direction + '_30') or value.get('display') or display(value)
    return None if value is None else display(value)


def summarize_method(entry, scope, *, merged):
    scaled = entry.get('scaled_shots') or {}
    coverage = scaled.get('scope_coverage') or {}
    rows = entry.get('by_configuration') or ()
    # The optimizer has already ordered estimated costs with exact arithmetic.
    # Partition merges can contain the same coordinate from multiple reports.
    ranked = scaled.get('estimated_order') or [entry.get('best') or scaled.get('all_M_best')]
    selected = {}
    for candidate in ranked:
        if candidate and candidate.get('cost') is not None:
            configuration = candidate.get('configuration') or {}
            key = (candidate.get('configuration_id'), candidate.get('M', configuration.get('M')))
            selected.setdefault(key, candidate)
            if len(selected) == 5:
                break
    row_index = {}
    feasible = 0
    for row in rows:
        key = (row.get('configuration_id'), row.get('M'))
        if key in selected:
            row_index[key] = row
        feasible += bool(row.get('mse_feasible') or row.get('best'))

    candidates, details = [], []
    for key, candidate in selected.items():
        row = row_index.get(key, {})
        cost = display(candidate['cost'])
        outcome = row.get('best') or {}
        if outcome.get('cost') is None or display(outcome['cost']) != cost:
            outcome = candidate
        config = row.get('configuration') or candidate.get('configuration') or {}
        coordinates = fields(config, CONFIG_FIELDS)
        if 'Δ/h' not in coordinates and config.get('delta_pf') is not None and config.get('h') is not None:
            with suppress(ValueError, TypeError, KeyError, ZeroDivisionError):
                h = _frac(config['h'])
                if h > 0:
                    coordinates['Δ/h'] = str(_frac(config['delta_pf']) / h)
        candidates.append(dict(configuration_id=key[0], configuration=coordinates,
                               M=key[1], cost=cost, minimum_status=row.get('minimum_status')))
        details.append(dict(
            status=outcome.get('status') or PASS,
            mse_lower=detail_bound(outcome.get('MSE_lower'), 'lower'),
            mse_upper=detail_bound(outcome.get('MSE_upper'), 'upper'),
            shots_x=[str(x) for x in outcome.get('N_X') or ()],
            shots_y=[str(y) for y in outcome.get('N_Y') or ()],
        ))
    # A merged legacy report may carry evaluation counts from only one partition.
    evaluated = None if merged else entry.get('evaluated_count')
    return dict(scope=fields(scope, SCOPE_FIELDS), stop_reason=entry.get('stop_reason'),
                reported_configurations=len(rows), requested=coverage.get('requested'),
                represented=coverage.get('represented'), evaluated=evaluated,
                mse_feasible_configurations=feasible if rows else None, candidates=candidates,
                cost_stage=scaled.get('cost_stage')), details


def project_search_view(run, report, stat, document, *, logical_run_id=None):
    applied = read_report(run / 'APPLIED_SCOPE.json')
    scope = applied.get('applied', {}).get('requested', {}).get('hchain_scope')
    if not scope:
        return None
    problem = read_report(run / 'PROBLEM.json')
    model = problem.get('problem') or {}
    binding = model.get('binding') or {}
    if (not isinstance(applied['run_id'], str) or not applied['run_id']
            or applied['run_id'] not in (run.name, logical_run_id)
            or model.get('system') != scope.get('system')):
        raise ValueError('Run ID or molecule does not match the saved H-chain scope')
    metadata = fields(binding, {'geometry': '配置', 'basis': '基底', 'rank': 'DFランク',
                                'df_policy': 'DFランク方針', 'rank_policy': 'DFランク方針'})
    metadata.update(fields(scope, {'h': 'h', 'M': 'M'}))
    metadata.update(fields(problem.get('accuracy') or {}, {'epsilon_E_decimal': 'エネルギー精度 (Ha)'}))
    metadata.update(fields(scope.get('scaled_shots') or {}, {'grid': 'ショット格子'}))
    if 'adaptive_case_ids' in document:
        metadata.update({'κ探索':'適応型（初期点1,2,4）', 'κ追加候補':len(document['adaptive_case_ids']),
                         '同一回路の別κ':len(document.get('adaptive_kappa_aliases',{})),
                         'κ探索未確定系列':sum(p['status'] in ('OPEN','WAITING_FOR_POINT')
                                                for p in document.get('adaptive_kappa_frontier', []))})
    methods, details = [], []
    saved_methods = document.get('methods') or {}
    requested_methods = scope.get('methods') or {}
    for name in dict.fromkeys((*requested_methods, *saved_methods)):
        method, candidates = summarize_method(saved_methods.get(name) or {}, requested_methods.get(name) or {},
                                              merged=document.get('partitioned_search') is not None)
        methods.append(dict(name=name, **method))
        details.append(candidates)
    return dict(run=applied['run_id'], system=scope['system'], metadata=metadata, methods=methods, details=details,
                revision=report_revision(stat), result_file=report.name,
                saved_at=datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat())


@lru_cache(maxsize=4)
def _recover_search_view(report, revision, logical_run_id=None):
    """Cache the small projection while retrying writes of the same saved result."""
    stat = report.stat()
    if report_revision(stat) != revision:
        raise ValueError('Result changed before rebuilding its display summary')
    summary = project_search_view(report.parent, report, stat, read_report(report), logical_run_id=logical_run_id)
    if report_revision(report.stat()) != revision:
        raise ValueError('Result changed while rebuilding its display summary')
    return summary


def publish_search_view(report, document=None, *, logical_run_id=None, report_stat=None):
    """Optional view of the saved result. A display failure must not stop the search."""
    from .rpe_local0_search import write

    try:
        report = saved_report_path(report)
        if not report.with_name('APPLIED_SCOPE.json').is_file():
            return
        target = report.with_name(SUMMARY)
        stat = report.stat()
        revision = report_revision(stat)
        if report_stat is not None and report_revision(report_stat) != revision:
            return  # A newer report now owns the display summary.
        # The ordinary report writer can leave an unchanged report in place.
        with suppress(FileNotFoundError, ValueError):
            previous = read_report(target)
            if (isinstance(previous, dict) and previous.get('revision') == revision
                    and (logical_run_id is None or previous.get('run') in (report.parent.name, logical_run_id))):
                return
        if document is None:
            summary = _recover_search_view(report, revision, logical_run_id)
        else:
            summary = project_search_view(report.parent, report, stat, document, logical_run_id=logical_run_id)
        if summary is not None:
            write(target, summary, compact=True)
    except (OSError, TypeError, ValueError, KeyError, AttributeError, ArithmeticError):
        logging.getLogger(__name__).warning('H-chain search view could not be saved for %s', report.parent.name,
                                            exc_info=True)
