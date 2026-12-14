"""Replay matched-R price validation from the scoped provider's receipts."""
from fractions import Fraction
import math
from functools import lru_cache
from statistics import variance

from . import price_model_validation as linear
from .rpe_hchain_adaptive_price import VALIDATION_TOLERANCE
from .rpe_price_policy import PricePolicy, WELCH90_HOLD, fraction, upper_sqrt


AXES = ('X', 'Y')
DOMAIN_RELATIVE_SE = Fraction(1, 50)
FEATURES = ('one', 'q', 'qR')


@lru_cache(maxsize=32)
def critical_value(n):
    from scipy.stats import t

    # Two axes, two margins and at most three comparisons per campaign.
    return float(t.ppf(1 - .05 / (2 * 2 * 2 * 3), n - 1))


def comparison(prediction, calibration_variance, validation_samples, *, minimum_samples):
    """Compare both relative margins, including uncertainty of the fit."""
    observed = Fraction(sum(validation_samples), len(validation_samples))
    observed_variance = variance([Fraction(n) for n in validation_samples]) / len(validation_samples)
    critical = critical_value(minimum_samples)
    low, high = [1 - VALIDATION_TOLERANCE, 1 + VALIDATION_TOLERANCE]

    def interval(margin):
        center = float(prediction - margin * observed)
        radius = critical * float(calibration_variance + margin**2 * observed_variance) ** .5
        return [center - radius, center + radius]

    lower, upper = interval(low), interval(high)
    if lower[0] >= 0 >= upper[1]:
        grade = 'PASS'
    elif lower[1] < 0 or upper[0] > 0:
        grade = 'FAIL'
    else:
        grade = 'HOLD'
    return dict(grade=grade, lower=lower, upper=upper,
                validation_variance=float(observed_variance))


def prediction_weights(design, rhs):
    columns = list(zip(*design, strict=True))
    gram = [[sum(a * b for a, b in zip(one, other, strict=True)) for other in columns] for one in columns]
    normal_weights = linear._solve(gram, rhs)
    return [sum(a * b for a, b in zip(row, normal_weights, strict=True)) for row in design]


def next_step(checks, matched_variance):
    """Use the same two-axis decision with either provider's fixed cohorts."""
    grades = {checks[axis]['grade'] for axis in AXES}
    grade = 'FAIL' if 'FAIL' in grades else 'HOLD' if 'HOLD' in grades else 'PASS'
    calibrate = any(checks[axis]['grade'] == 'HOLD'
                    and matched_variance[axis] >= checks[axis]['validation_variance'] for axis in AXES)
    return grade, calibrate


def _samples(provider, plan, run, cell, indices):
    counts, sources = [], []
    for i in indices:
        path = run/'prices'/f"{cell['id']}-{i}.json"
        counts.append(provider.receipt_counts(plan, cell, path, i))
        sources.append(dict(path=str(path), index=i, sha256=provider.sha(path)))
    return {ax: [row[ax] for row in counts] for ax in AXES}, sources


def precision_check(predicted, calibration_variance, samples, policy=None, *, calibration_components=None):
    """Pointwise accuracy and precision of the difference of two independent means."""
    observed = Fraction(sum(samples), len(samples))
    validation_variance = variance([Fraction(v) for v in samples], xbar=observed) / len(samples)
    relative_error = (predicted - observed) / observed
    relative_variance = (calibration_variance + validation_variance) / observed**2
    tolerance = fraction(policy.tolerance) if policy else VALIDATION_TOLERANCE
    precision = fraction(policy.max_relative_se) if policy else DOMAIN_RELATIVE_SE
    precise = relative_variance <= precision**2
    error = abs(relative_error)
    extra = {}
    if policy and policy.decision_form == WELCH90_HOLD:
        if calibration_components is None:
            grade = 'HOLD'
            extra = dict(reason='MISSING_WELCH_CALIBRATION_COMPONENTS')
        else:
            components = [(fraction(v), n) for v,n in calibration_components]
            if (any(v < 0 or type(n) is not int or n < 2 for v,n in components)
                    or sum(v for v,_ in components) != calibration_variance):
                raise ValueError('Welch components differ from the frozen calibration variance')
            total = calibration_variance + validation_variance
            denominator = (sum(v*v/(n-1) for v,n in components)
                           + validation_variance**2/(len(samples)-1))
            df = None if denominator == 0 else total**2/denominator
            if total == 0:
                radius = Fraction(0)
            else:
                from scipy.stats import t
                critical = float(t.ppf(.95, math.inf if df is None else float(df)))
                radius = upper_sqrt(relative_variance)*Fraction(math.ceil(critical*10**10),10**10)
            grade = ('PASS' if error+radius <= tolerance else
                     'FAIL' if error-radius > tolerance else 'HOLD')
            extra = dict(interval_rule=WELCH90_HOLD, welch_df=None if df is None else str(df),
                         ci90=[str(relative_error-radius),str(relative_error+radius)])
    elif policy and policy.decision_form == 'INTERVAL':
        radius = upper_sqrt(relative_variance) * fraction(str(critical_value(len(samples))))
        grade = 'PASS' if error+radius <= tolerance else 'FAIL'
    else:
        grade = 'PASS' if error <= tolerance else 'FAIL'
    if not precise:
        grade = 'HOLD'
    return dict(grade=grade, paths=len(samples), relative_error=float(relative_error),
                relative_standard_error=float(relative_variance)**.5,
                calibration_variance=float(calibration_variance), validation_variance=float(validation_variance), **extra)


def domain_progress(provider, plan, run, design, *, saved_decisions=None):
    """Freeze an endpoint fit before testing an interior R and a distant q."""
    anchors = design['anchors']
    policy = PricePolicy(**plan['price_policy']).for_cell(anchors[-1]) if plan.get('price_policy') else None
    if policy and policy.decision_form == WELCH90_HOLD and anchors[-1].get('system') != 'H2':
        raise ValueError('Welch measured-domain V1 is scoped to H2 SHADOW')
    cap = provider.path_count(plan, anchors[-1])
    if policy and policy.max_paths is not None:
        cap = min(cap, policy.max_paths)
    if cap < 2:
        return dict(status='WAITING_FOR_PATH_BUDGET'), []
    prefix = 'domain-v2-' + policy.sha256 + '-' if policy else 'domain-v1-'
    directory = run/'matched_price_models'/(prefix + design.get('campaign_id', anchors[-1]['id']))
    directory.mkdir(exist_ok=True, parents=True)
    forecast = directory/'forecast.json'
    path = directory/'decision.json'
    if policy and policy.revision_mode=='SHADOW' and path.is_file():
        # Do not refit immutable completed domains at every shadow wave.
        # The decision binds its forecast; an already registered decision
        # also has a fixed SHA in the price ledger.
        decision_sha = provider.sha(path)
        decision = provider.read(path)
        expected_sha = (saved_decisions or {}).get(str(path), decision_sha)
        if (decision_sha != expected_sha or decision.get('policy_sha256') != policy.sha256
                or decision.get('prediction') != str(forecast)
                or decision.get('prediction_sha256') != provider.sha(forecast)
                or decision.get('status') not in ('VALIDATED','FAIL','HOLD')):
            raise ValueError('Changed frozen price decision or forecast')
        saved = provider.read(forecast)
        if (saved.get('policy_sha256') != policy.sha256
                or len(saved['checks']) != len(design['domain_checks'])
                or any(check['cell'] not in alternatives
                       or len(check['indices']) < 2 or len(set(check['indices'])) != len(check['indices'])
                       or not set(check['indices']) <= set(range(cap))
                       for check, alternatives in zip(saved['checks'], design['domain_checks'], strict=True))):
            raise ValueError('Changed frozen domain validation design')
        return dict(status=decision['status'], models=saved['models'], path=str(path), sha256=decision_sha), []

    def receipt(cell, i):
        return run/'prices'/f"{cell['id']}-{i}.json"

    missing = [('compile', cell, i) for cell in anchors for i in range(cap) if not receipt(cell, i).is_file()]
    if missing:
        return dict(status='WAITING_FOR_CALIBRATION'), missing

    observed = [_samples(provider, plan, run, cell, range(cap)) for cell in anchors]
    endpoints = design.get('R_domain', [anchors[0]['R_outer'], design['matched_R']])
    features = FEATURES if endpoints[0]!=endpoints[1] else ('one','q')
    matrix = [[Fraction(provider.features(cell)[f]) for f in features] for cell in anchors]
    models = {}
    for ax in AXES:
        records = [linear.record(cell_id=cell['id'], role='CALIBRATION', axis=ax,
                   route=dict(binding=plan['binding'], actual_step=cell['actual_step'], matched_R=design['matched_R']),
                   features=provider.features(cell), rz_count=Fraction(sum(counts[ax]), cap),
                   kind='DIRECT_COMPILED_FINITE_SAMPLE', source=sources,
                   implementation={'lowering_id': 'symmetric_directional'}, profile={'compiler': plan['compiler']},
                   n_paths=cap, law=dict(model='ideal_finite_RTE_law', K=cell['K']))
                   for cell, (counts, sources) in zip(anchors, observed, strict=True)]
        models[ax] = linear.fit(records, features=features, design_source=dict(R_endpoints=endpoints))
    # Select using receipt presence only. Both checks and all paths are
    # frozen together, so replay never selects a new point after seeing a miss.
    prior = provider.read(forecast)['checks'] if forecast.is_file() else None
    checks = []
    for position, alternatives in enumerate(design['domain_checks']):
        if prior is None:
            choices = [(cell, [i for i in range(cap) if not receipt(cell, i).exists()]) for cell in alternatives]
            choice = next(((cell, ids) for cell, ids in choices if len(ids) == cap), None)
            cell, indices = choice or max(choices, key=lambda pair: len(pair[1]))
            if len(indices) < 2:
                return dict(status='HOLD_NO_INDEPENDENT_VALIDATION_PATHS'), []
        else:
            saved = prior[position]
            cell, = [c for c in alternatives if c == saved['cell']]
            indices = saved['indices']
            if len(set(indices)) != len(indices) or len(indices) < 2 or not set(indices) <= set(range(cap)):
                raise ValueError('Invalid frozen domain validation indices')
        rhs = [Fraction(provider.features(cell)[f]) for f in features]
        weights = prediction_weights(matrix, rhs)
        predictions = {ax: provider.enc(linear.predict(models[ax], provider.features(cell))) for ax in AXES}
        variances = {ax: provider.enc(sum(w**2 * variance([Fraction(v) for v in counts[ax]]) / cap
                     for w, (counts, _) in zip(weights, observed, strict=True))) for ax in AXES}
        check = dict(cell=cell, indices=indices, predictions=predictions, calibration_variances=variances)
        if policy and policy.decision_form == WELCH90_HOLD:
            check['calibration_components'] = {ax:[
                dict(variance=provider.enc(w**2 * variance([Fraction(v) for v in counts[ax]]) / cap),paths=cap)
                for w,(counts,_) in zip(weights,observed,strict=True)] for ax in AXES}
        checks.append(check)
    version = dict(policy_sha256=policy.sha256) if policy else {}
    provider.retain(forecast, dict(models=models, checks=checks, **version, rule=dict(
        relative_error=policy.tolerance if policy else str(VALIDATION_TOLERANCE),
        combined_relative_standard_error=policy.max_relative_se if policy else str(DOMAIN_RELATIVE_SE),
        axes=list(AXES), first_paths=policy.initial_paths if policy else 4, extend='double only a point held for precision, up to frozen cohort')))
    outcomes, work = [], []
    for check in checks:
        cell, indices = check['cell'], check['indices']
        n = min(policy.initial_paths if policy else 4, len(indices))
        while True:
            selected = indices[:n]
            missing = [('audit', cell, i) for i in selected if not receipt(cell, i).is_file()]
            if missing:
                work.extend(missing)
                break
            values, sources = _samples(provider, plan, run, cell, selected)
            components = check.get('calibration_components')
            axes = {ax: precision_check(provider.exact(check['predictions'][ax]),
                                        provider.exact(check['calibration_variances'][ax]), values[ax], policy,
                                        calibration_components=None if components is None else
                                            [(provider.exact(c['variance']),c['paths']) for c in components[ax]])
                    for ax in AXES}
            grades = {row['grade'] for row in axes.values()}
            if 'FAIL' in grades or 'HOLD' not in grades or n == len(indices):
                outcomes.append(dict(cell=cell['id'], axes=axes, sources=sources))
                break
            n = min(n*2, len(indices))
    if work:
        return dict(status='WAITING_FOR_VALIDATION'), work
    grades = {row['grade'] for point in outcomes for row in point['axes'].values()}
    status = 'FAIL' if 'FAIL' in grades else 'HOLD' if 'HOLD' in grades else 'VALIDATED'
    path = directory/'decision.json'
    provider.retain(path, dict(status=status, checks=outcomes, prediction=str(forecast), **version,
                               prediction_sha256=provider.sha(forecast)))
    return dict(status=status, models=models, path=str(path), sha256=provider.sha(path)), []


def initial_look(provider, plan, design):
    cap = provider.path_count(plan, design['anchors'][-1])
    first = min(8, cap // 2)
    return cap, first, [(cell, range(first)) for cell in design['anchors']]


def missing_paths(specs, stage, available):
    return [(stage, cell, i) for cell, indices in specs for i in indices if not available(cell, i)]


def progress(provider, plan, run, design, *, allow_extra=True):
    """Request only the next independent look within the frozen path count.

    Each look freezes its model before submitting validation indices. After
    extending a calibration cohort, the next estimate uses fresh q=9 paths.
    """
    if 'domain_checks' in design:
        return domain_progress(provider, plan, run, design)
    anchors = design['anchors']
    match = anchors[-1]
    q9, *subsequent = design['adaptive_holdouts']
    cap, first, calibration = initial_look(provider, plan, design)
    if first < 2:
        return dict(status='WAITING_FOR_PATH_BUDGET'), []

    directory = run/'matched_price_models'/q9['id']
    directory.mkdir(parents=True, exist_ok=True)

    def raw_path(cell, index):
        return run/'prices'/f"{cell['id']}-{index}.json"

    def acquire(specs, stage):
        missing = missing_paths(specs, stage, lambda cell, i: raw_path(cell, i).is_file())
        if missing:
            return None, missing
        return [(cell, *_samples(provider, plan, run, cell, indices)) for cell, indices in specs], []

    def look(calibration, holdout, indices, label):
        observed, work = acquire(calibration, 'compile')
        if work:
            return dict(status='WAITING_FOR_CALIBRATION'), work
        models, predictions, variances = {}, {}, {}
        design_matrix = [[Fraction(provider.features(cell)[name]) for name in FEATURES]
                         for cell, _, _ in observed]
        weights = prediction_weights(design_matrix, [Fraction(provider.features(holdout)[name]) for name in FEATURES])
        components_by_axis = {}
        for axis in AXES:
            records = []
            components = {}
            for weight, (cell, samples, sources) in zip(weights, observed, strict=True):
                counts = samples[axis]
                records.append(linear.record(cell_id=cell['id'], role='CALIBRATION', axis=axis,
                    route=dict(binding=plan['binding'], actual_step=cell['actual_step'], matched_R=design['matched_R']),
                    features=provider.features(cell), rz_count=Fraction(sum(counts), len(counts)),
                    kind='DIRECT_COMPILED_FINITE_SAMPLE', source=sources,
                    implementation={'lowering_id': 'symmetric_directional'}, profile={'compiler': plan['compiler']},
                    n_paths=len(counts), law=dict(model='ideal_finite_RTE_law', K=cell['K'])))
                components[cell['id']] = weight**2 * variance([Fraction(n) for n in counts]) / len(counts)
            models[axis] = linear.fit(records, features=FEATURES, design_source=dict(matched_R=design['matched_R']))
            predictions[axis] = linear.predict(models[axis], provider.features(holdout))
            variances[axis] = sum(components.values())
            components_by_axis[axis] = components
        same_prediction = label in ('initial', 'extra-validation')
        forecast = directory/(('initial' if same_prediction else label) + '.forecast.json')
        if not forecast.exists() and any(raw_path(holdout, i).is_file() for i in indices):
            return dict(status='HOLD_MISSING_FROZEN_PREDICTION'), []
        provider.retain(forecast, dict(holdout=holdout, indices=list(range(cap) if same_prediction else indices),
                                       models=models,
                                       predictions={axis: provider.enc(value) for axis, value in predictions.items()}))
        validated, work = acquire([(holdout, indices)], 'audit')
        if work:
            return dict(status='WAITING_FOR_VALIDATION'), work
        (_, samples, sources), = validated
        n = min(len(indices), *(len(paths) for _, paths in calibration))
        checks = {axis: comparison(predictions[axis], variances[axis], samples[axis], minimum_samples=n)
                  for axis in AXES}
        grade, more_calibration = next_step(checks, {axis: parts[match['id']]
                                                   for axis, parts in components_by_axis.items()})
        calibration_target = match['id'] if more_calibration else None
        if grade == 'HOLD' and plan.get('refine_price_uncertainty') is True:
            hold_axes = [axis for axis in AXES if checks[axis]['grade'] == 'HOLD']
            # All additional calibration cohorts get the same number of
            # paths. Choose the contribution whose reduction helps most.
            contributions = {cell['id']: sum(components_by_axis[axis][cell['id']] for axis in hold_axes)
                             for cell in anchors}
            largest = max(contributions, key=contributions.get)
            validation = sum(checks[axis]['validation_variance'] for axis in hold_axes)
            calibration_target = largest if contributions[largest] >= validation else None
        status = 'VALIDATED' if grade == 'PASS' else grade
        path = directory/(label + '.decision.json')
        provider.retain(path, dict(status=status, checks=checks, validation_sources=sources, prediction=str(forecast),
                                   prediction_sha256=provider.sha(forecast)))
        return dict(status=status, calibrate=calibration_target is not None,
                    calibration_target=calibration_target, models=models, path=str(path),
                    sha256=provider.sha(path)), []

    result, work = look(calibration, q9, range(first), 'initial')
    used = range(first)
    if result['status'] == 'HOLD':
        target = result['calibration_target']
        if not allow_extra and (
                any(not raw_path(cell, i).is_file() for cell in anchors if cell['id'] == target
                    for i in range(first, cap))
                or any(not raw_path(q9, i).is_file() for i in range(first, cap))):
            return dict(result, refinement_deferred=True), []
        if target is not None:
            calibration = [(cell, range(cap) if cell['id'] == target else indices)
                           for cell, indices in calibration]
            used = range(first, cap)
            result, work = look(calibration, q9, used, 'extra-calibration')
        else:
            used = range(cap)
            # The same frozen prediction is evaluated on additional paths.
            result, work = look(calibration, q9, used, 'extra-validation')
    if result['status'] == 'FAIL' and subsequent:
        result, work = look([*calibration, (q9, used)], subsequent[0], range(first), 'next-independent-point')
    return result, work
