"""Replay matched-R price validation from the scoped provider's receipts."""
from fractions import Fraction
from functools import lru_cache
from statistics import variance

from . import price_model_validation as linear
from .rpe_hchain_adaptive_price import VALIDATION_TOLERANCE


AXES = ('X', 'Y')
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


def progress(provider, plan, run, design, *, allow_extra=True):
    """Request only the next independent look within the frozen path count.

    Each look freezes its model before submitting validation indices. After
    extending a calibration cohort, the next estimate uses fresh q=9 paths.
    """
    anchors = design['anchors']
    match = anchors[-1]
    q9, *subsequent = design['adaptive_holdouts']
    cap = provider.path_count(plan, match)
    first = min(8, cap // 2)
    if first < 2:
        return dict(status='WAITING_FOR_PATH_BUDGET'), []

    directory = run/'matched_price_models'/q9['id']
    directory.mkdir(parents=True, exist_ok=True)

    def raw_path(cell, index):
        return run/'prices'/f"{cell['id']}-{index}.json"

    def acquire(specs, stage):
        missing = [(stage, cell, i) for cell, indices in specs for i in indices if not raw_path(cell, i).is_file()]
        if missing:
            return None, missing
        observations = []
        for cell, indices in specs:
            samples = {axis: [] for axis in AXES}
            sources = []
            for i in indices:
                path = raw_path(cell, i)
                counts = provider.receipt_counts(plan, cell, path, i)
                for axis in AXES:
                    samples[axis].append(counts[axis])
                sources.append(dict(index=i, path=str(path), sha256=provider.sha(path)))
            observations.append((cell, samples, sources))
        return observations, []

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

    calibration = [(cell, range(first)) for cell in anchors]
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
