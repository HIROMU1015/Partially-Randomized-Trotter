"""Small, same-step compilation probes for the opt-in H-chain price policy."""
from copy import deepcopy
from fractions import Fraction
from importlib import import_module
import math


VALIDATION_Q = (4, 6, 9, 14, 21, 32)
VALIDATION_TOLERANCE = Fraction(1, 20)


def bounded_existing_holdouts(points, *, target=VALIDATION_Q[0]):
    """Select the nearest *available* bounded independent physical q.

    Historical providers can validate actual candidate rounds but cannot
    synthesize off-schedule probes. They share the q ceiling and small-probe
    target without claiming the newer provider's refitting capability.
    """
    eligible = [p for p in points if type(p.get('q')) is int and 0 < p['q'] <= VALIDATION_Q[-1]]
    if not eligible:
        return []
    distance = min(abs(p['q']-target) for p in eligible)
    return [p for p in eligible if abs(p['q']-target) == distance]


def designs(cases, worker):
    """Build deterministic probes through the fixed provider's physical mapper."""
    mapper = import_module(worker.calibration_design.__module__)
    all_cells = {cell['id']: cell for case in cases for cell in case['rounds']}
    output = []
    for key, cells in mapper.grouped_rows(cases).items():
        template = min(cells.values(), key=lambda cell: (cell['q'], cell['R_outer'] or 0, cell['id']))
        step = key[3]
        pr = key[0] == 'PR'
        minimum = mapper.FORMULAS[template['formula']] if pr else None

        def probe(q, r):
            cell = dict(template, m=None, T=float(step*q), delta=float(step), q=q, R_outer=r,
                        actual_step=mapper.enc(step), calibration_only=True)
            cell['id'] = mapper.physical_id(cell)
            return all_cells.get(cell['id'], cell)

        # A singleton physical circuit can reuse its exact direct price.
        if len(cells) == 1 and template['q'] <= 32 and not pr:
            output.append(dict(mode='DIRECT', target_step=mapper.enc(step), calibration_step=mapper.enc(step),
                               anchors=[template], holdout=None, adaptive_holdouts=[]))
            continue
        anchors = [probe(1, minimum), probe(2, minimum)]
        if pr:
            anchors.append(probe(1, minimum+1))
        holdouts = [probe(q, minimum+1 if pr else None) for q in VALIDATION_Q]
        output.append(dict(mode='AFFINE_QR' if pr else 'AFFINE_Q',
                           target_step=mapper.enc(step), calibration_step=mapper.enc(step),
                           anchors=anchors, holdout=holdouts[0], adaptive_holdouts=holdouts))
    return output


def allowed_designs(cases, worker):
    """All bounded calibration targets, for the worker's normal identity check."""
    result = []
    for design in designs(cases, worker):
        result.append(design)
        for holdout in design['adaptive_holdouts'][1:]:
            result.append(dict(design, anchors=[], holdout=holdout))
    return result


def matched_designs(cases, worker, *, fixed_cases=None, all_formulas=False, domain_validation=False):
    """Exact-step PR campaigns for each target R beyond the low-R anchors."""
    mapper = import_module(worker.calibration_design.__module__)
    all_cells = {cell['id']: cell for case in (fixed_cases if fixed_cases is not None else cases)
                 for cell in case['rounds']}
    result = {}
    for key, cells in mapper.grouped_rows(cases).items():
        if key[0] != 'PR' or key[4] != 2 or (not all_formulas and key[1] != '2nd'):
            continue
        step = key[3]
        template = min(cells.values(), key=lambda cell: (cell['q'], cell['R_outer'], cell['id']))
        minimum = mapper.FORMULAS[template['formula']]

        def probe(q, r):
            time = float(step*q)
            time = next((t for t in (time, math.nextafter(time, -math.inf), math.nextafter(time, math.inf))
                         if t/q == float(step)), None)
            if time is None:
                return None
            cell = dict(template, m=None, T=time, delta=float(step), q=q, R_outer=r,
                        actual_step=mapper.enc(step), calibration_only=True)
            cell['id'] = mapper.physical_id(cell)
            return all_cells.get(cell['id'], cell)

        for target in sorted({cell['R_outer'] for cell in cells.values() if cell['R_outer'] > minimum + 1}):
            q9, q14 = probe(9, target), probe(14, target)
            anchors = [probe(1, minimum), probe(2, minimum), probe(1, minimum+1),
                       probe(4, minimum+1), probe(4, target)]
            if domain_validation:
                # Powers of two preserve a representable binary64 step. Each
                # pair tests R interpolation and q extrapolation separately.
                middle = (minimum + target) // 2
                interior = [probe(q, middle) for q in (8, 16, 32)]
                distant = [probe(q, target) for q in (16, 32, 64)]
                if all(anchors + interior + distant):
                    result[key, target] = dict(matched_R=target, anchors=anchors, holdout=distant[0],
                        adaptive_holdouts=interior + distant, domain_checks=[interior, distant])
                continue
            if q9 is not None and all(anchors):
                result[key, target] = dict(matched_R=target, anchors=anchors, holdout=q9,
                                           adaptive_holdouts=[point for point in (q9, q14) if point is not None])
    return result


def progress(provider, plan, run, *, cache=None, wait_for_calibration=False):
    """Reconstruct the active design solely from validated saved receipts.

    A failed independent check becomes a calibration point for the next fit.
    The next check uses a different point, up to the explicit q ceiling.
    """
    def complete(cell):
        return all((run/'prices'/f"{cell['id']}-{i}.json").is_file()
                   for i in range(provider.path_count(plan, cell)))

    active = deepcopy(plan['designs'])
    for index, design in enumerate(active):
        identity = tuple(cell['id'] for cell in design['anchors'] + design['adaptive_holdouts'])
        if cache is not None and identity in cache:
            active[index] = deepcopy(cache[identity])
            continue
        if design['mode'] == 'DIRECT':
            design['adaptive_status'] = 'DIRECT'
            if cache is not None:
                cache[identity] = deepcopy(design)
            continue
        for holdout in design['adaptive_holdouts']:
            design['holdout'] = holdout
            if run is not None:
                missing_anchors = not all(complete(cell) for cell in design['anchors'])
                if missing_anchors or not complete(holdout):
                    design['adaptive_status'] = ('WAITING_FOR_CALIBRATION' if wait_for_calibration and missing_anchors
                                                 else 'WAITING_FOR_VALIDATION')
                    break
            fitted, errors = provider.price_models(dict(plan, designs=[design]), run, require_holdout=True)
            checks = [model.get('holdout') for model in fitted.values()]
            if len(checks) != 2 or any(not check or check.get('relative_error') is None for check in checks):
                design['adaptive_status'] = 'CALIBRATION_OR_VALIDATION_UNADMITTED'
                design['adaptive_reason'] = errors or 'X/Y independent comparisons unavailable'
                break
            if all(abs(provider.exact(check['relative_error'])) <= VALIDATION_TOLERANCE for check in checks):
                design['adaptive_status'] = 'VALIDATED'
                break
            if holdout == design['adaptive_holdouts'][-1]:
                design['adaptive_status'] = 'VALIDATION_LIMIT_REACHED'
                break
            design['anchors'].append(holdout)
        if cache is not None and design['adaptive_status'] in ('VALIDATED', 'VALIDATION_LIMIT_REACHED'):
            cache[identity] = deepcopy(design)
    return dict(plan, designs=active)
