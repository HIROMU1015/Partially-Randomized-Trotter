"""H2 RZ price probes and independent, matched-R stopping decisions."""
from fractions import Fraction
from functools import lru_cache
from statistics import variance

from h2_df_schedule import AXES, FORMULAS, design_key, digest, enc, exact, grouped_rows, price_key, read


LOOKS = (8, 16, 32)
MATCHED_Q = (9, 14)
VALIDATED_PF_STEPS = frozenset(map(Fraction, (0.2, 1.6)))


def designs(cases):
    """Freeze the possible probes. Matched models are indexed by the actual R."""
    from trottertracks.rpe_hchain_adaptive_price import VALIDATION_Q

    output = []
    for key, cells in grouped_rows(cases).items():
        mode, formula, prefix, step, K = key
        pr = mode == 'PR'
        minimum = FORMULAS[formula] if pr else None

        def probe(q, R):
            # A probe's receipt identity is stable when a later κ introduces
            # the same circuit as a candidate round. Keep the exact step too.
            identity = ['H2_PRICE_STOP_V1', mode, formula, prefix, enc(step), K, q, R]
            return dict(system='H2', method=mode, formula=formula, prefix=prefix, K=K,
                        m=None, T=float(step*q), delta=float(step), actual_step=enc(step),
                        q=q, R_outer=R, calibration_only=True, id=digest(identity)[:20])

        common = dict(target_step=enc(step), calibration_step=enc(step))
        if not pr and step not in VALIDATED_PF_STEPS and len(cells) == 1:
            cell, = cells.values()
            if cell['q'] <= VALIDATION_Q[-1]:
                output.append(dict(common, mode='DIRECT', anchors=[cell], holdout=None,
                                   adaptive_holdouts=[]))
                continue
        anchors = [probe(1, minimum), probe(2, minimum)]
        check_R = minimum + 1 if pr else None
        if pr:
            anchors.append(probe(1, check_R))
        qs = (4,) if not pr and step in VALIDATED_PF_STEPS else VALIDATION_Q
        holdouts = [probe(q, check_R) for q in qs]
        actual_rs = {cell['R_outer'] for cell in cells.values()}
        if not pr or min(actual_rs) <= 2:
            output.append(dict(common, mode='AFFINE_QR' if pr else 'AFFINE_Q', anchors=anchors,
                               holdout=holdouts[0], adaptive_holdouts=holdouts, refit_on_pass=pr))
        if pr:
            for R in sorted(r for r in actual_rs if r > 2):
                matched = [probe(q, R) for q in MATCHED_Q]
                calibration = list({cell['id']: cell for cell in
                                    (*anchors, probe(4, check_R), probe(4, R))}.values())
                output.append(dict(common, mode='AFFINE_QR', matched_R=R, anchors=calibration,
                                   holdout=matched[0], adaptive_holdouts=matched))
    return output


def stage_for(cell):
    # A q=4 result may be both a low-R check and a high-R anchor. Give the
    # physical compilation the same owner in either role.
    return 'audit' if cell.get('calibration_only') and cell['q'] >= 4 else 'compile'


def worker_cells(cases, stage, requested):
    # Prepare the complete fixed family of each batch target. Building probes
    # for the other families is unnecessary for this worker identity check.
    def family(cell):
        step = cell['actual_step']
        return (cell['method'], cell['formula'], cell['prefix'], cell['K'],
                step['numerator'], step['denominator'])

    families = {family(cell) for cell in requested}
    relevant = (dict(rounds=[cell for cell in case['rounds'] if family(cell) in families]) for case in cases)
    return {cell['id']: cell for design in designs(relevant)
            for cell in (*design['anchors'], *design['adaptive_holdouts']) if stage_for(cell) == stage}


@lru_cache(maxsize=512)
def minimum_cost(M, divisor, minimum):
    from trottertracks.rpe_mk_pruning import cost_bounded_allocations

    # Every admitted compiled axis has a positive integer RZ count. The all-1
    # unit prices give a conservative floor even without a matched-R price.
    _, shots = next(cost_bounded_allocations(M, divisor, [1] * (2 * (M+1)), 1, minimum))
    return 2 * sum(shots)


def active_matches(plan, run, incumbent, terminal_bounds):
    """Request matched prices only where the comparison can still change."""
    from trottertracks.rpe_hchain_scope import H2_MAX_Q3_HORIZON
    from trottertracks.rpe_mk_pruning import minimum_terminal_shots, terminal_noise_factor
    from trottertracks.rpe_scaled_shots import EPSILON

    scope = plan['scope']
    policy = scope.get('scaled_shots', {})
    cutoff = incumbent if policy.get('h2_mk_expansion') else None
    available = {path.stem for path in (run/'signals').glob('*.json')}
    keys = set()
    for case in plan['cases']:
        M = case.get('M', scope['M'])
        if case['method'] != 'PR_DF' or not 1 <= M <= H2_MAX_Q3_HORIZON:
            continue
        targets = [cell for cell in case['rounds'] if cell['R_outer'] > 2]
        if not targets or any(cell['id'] not in available for cell in case['rounds']):
            continue
        if cutoff is not None:
            terminal = case['rounds'][-1]
            cid = terminal['id']
            if cid not in terminal_bounds:
                receipt = read(run/'signals'/f'{cid}.json')
                if receipt['candidate'] != terminal or receipt['owner'] != plan['owner']:
                    raise ValueError('H2 terminal signal belongs to a different physical schedule')
                raw = receipt['signal']['raw']
                noise = terminal_noise_factor(raw['real'], raw['imag'])
                terminal_bounds[cid] = minimum_terminal_shots(M, float(exact(scope['h'])), EPSILON,
                                                               noise_factor=noise)
            if minimum_cost(M, policy['grid']['divisor'], terminal_bounds[cid]) >= cutoff:
                continue
        keys.update(price_key(plan, cell) for cell in targets)
    return keys


@lru_cache(maxsize=1)
def critical_value():
    from scipy.stats import t

    # The preregistered matched-R contrasts use this quantile and 7 df.
    return float(t.ppf(1 - .05 / (2 * 2 * 2 * len(LOOKS)), 7))


def assess(predicted, observed, paths, fit_variance):
    """Test the lower and upper 5% contrasts at one cumulative look."""
    observed_variance = float(variance(paths)) / len(paths)
    result = {}
    for label, predictor_variance in (('conditional', 0), ('with_fit', fit_variance)):
        intervals = {}
        for margin in (0.95, 1.05):
            contrast = float(predicted) - margin * float(observed)
            half = critical_value() * (predictor_variance + margin**2 * observed_variance)**0.5
            intervals[str(margin)] = [contrast-half, contrast+half]
        low, high = intervals['0.95'], intervals['1.05']
        grade = ('PASS' if low[0] >= 0 >= high[1] else
                 'FAIL' if low[1] < 0 or high[0] > 0 else 'HOLD')
        result[label] = dict(grade=grade, intervals=intervals)
    return result


def grades(models):
    decisions = {}
    for label in ('conditional', 'with_fit'):
        axis_grades = {model['holdout'][label]['grade'] for model in models.values()}
        decisions[label] = 'FAIL' if 'FAIL' in axis_grades else 'HOLD' if 'HOLD' in axis_grades else 'PASS'
    return decisions


def progress(provider, plan, run, *, active_matched, cache, forecasts):
    """Use completed looks in order, scheduling missing paths for the next look only."""
    from trottertracks.rpe_hchain_adaptive_price import VALIDATION_TOLERANCE

    designs, work, validation, observed_paths = [], {}, {}, {}

    def have(cell, n, *, independent=False):
        cid = cell['id']
        key = cid, n
        if key not in observed_paths:
            observed_paths[key] = [i for i in range(n) if not (run/'prices'/f'{cid}-{i}.json').is_file()]
        missing = observed_paths[key]
        queue = validation if independent else work
        for i in missing:
            queue[stage_for(cell), cid, i] = cell
        return not missing

    for original in plan['designs']:
        key = design_key(original)
        if key in cache:
            designs.append(cache[key])
            continue
        design = dict(original, anchors=list(original['anchors']), path_counts={})
        designs.append(design)
        matched = 'matched_R' in design
        if matched and key not in active_matched:
            design['adaptive_status'] = 'WAITING_FOR_COMPARISON'
            continue
        anchor_ready = [have(c, provider.path_count(plan, c)) for c in design['anchors']]
        if design['mode'] == 'DIRECT':
            design['adaptive_status'] = 'DIRECT' if all(anchor_ready) else 'WAITING_FOR_CALIBRATION'
            continue
        if not all(anchor_ready):
            design['adaptive_status'] = 'WAITING_FOR_CALIBRATION'
            continue
        for holdout in design['adaptive_holdouts']:
            design['holdout'] = holdout
            looks = LOOKS if matched else (provider.path_count(plan, holdout),)
            if matched and holdout['id'] not in forecasts:
                try:
                    forecasts[holdout['id']] = provider.freeze_validation_forecast(plan, design, run)
                except (OSError, ValueError, KeyError) as error:
                    design.update(adaptive_status='CALIBRATION_OR_VALIDATION_UNADMITTED', adaptive_reason=str(error))
                    break
            for n in looks:
                design['path_counts'][holdout['id']] = n
                if not have(holdout, n, independent=True):
                    design['adaptive_status'] = 'WAITING_FOR_VALIDATION'
                    break
                models, errors = provider.price_models(dict(plan, designs=[design]), run, require_holdout=True)
                checks = [model.get('holdout') for model in models.values()]
                if len(checks) != len(AXES) or not all(checks):
                    design.update(adaptive_status='CALIBRATION_OR_VALIDATION_UNADMITTED', adaptive_reason=errors)
                    break
                if matched:
                    if any(model['holdout']['predicted'] != forecasts[holdout['id']][axis]
                           for (_, axis), model in models.items()):
                        raise ValueError('H2 matched-R forecast changed after the validation request')
                    decision = grades(models)
                    design['validation_result'] = dict(q=holdout['q'], paths=n, **decision)
                    if decision['conditional'] == 'FAIL':
                        design['adaptive_status'] = 'REFIT'
                        break
                    if decision['with_fit'] == 'PASS':
                        design['adaptive_status'] = 'VALIDATED'
                        break
                    if decision['with_fit'] == 'FAIL' or n == looks[-1]:
                        design['adaptive_status'] = 'VALIDATION_HELD'
                        break
                elif all(abs(exact(c['relative_error'])) <= VALIDATION_TOLERANCE for c in checks):
                    design['adaptive_status'] = 'VALIDATED'
                    if design.get('refit_on_pass'):
                        design['refit_holdout'] = True
                    break
                else:
                    design['adaptive_status'] = 'REFIT'
            if design['adaptive_status'] != 'REFIT':
                break
            if holdout == design['adaptive_holdouts'][-1]:
                design['adaptive_status'] = 'VALIDATION_HELD'
                break
            design['anchors'].append(holdout)
        if design['adaptive_status'] in ('VALIDATED', 'VALIDATION_HELD', 'CALIBRATION_OR_VALIDATION_UNADMITTED'):
            cache[key] = design
    return dict(plan, designs=designs), {**validation, **work}
