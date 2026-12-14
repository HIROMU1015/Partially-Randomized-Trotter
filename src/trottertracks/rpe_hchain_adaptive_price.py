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


def samer_designs(cases, target, worker):
    mapper = import_module(worker.calibration_design.__module__)
    for case in cases:
        if case['method'] != 'PR_DF':
            continue
        for cell in case['rounds']:
            if cell['id'] == target:
                step = Fraction(**cell['actual_step'])
                anchors = []
                for q in (1, 2, 4):
                    probe = dict(cell, m=None, T=float(q*step), delta=float(step), q=q, calibration_only=True)
                    probe['id'] = mapper.physical_id(probe)
                    anchors.append(probe)
                return [dict(anchors=anchors, holdout=None)]
    return []


def allowed_designs(cases, worker):
    """All bounded calibration targets, for the worker's normal identity check."""
    result = []
    for design in designs(cases, worker):
        result.append(design)
        for holdout in design['adaptive_holdouts'][1:]:
            result.append(dict(design, anchors=[], holdout=holdout))
    return result


def matched_designs(cases, worker, *, fixed_cases=None, fixed_cells=None, all_formulas=False, domain_validation=False, policy=None):
    """Exact-step PR campaigns for each target R beyond the low-R anchors."""
    mapper = import_module(worker.calibration_design.__module__)
    all_cells = fixed_cells
    if all_cells is None:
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
                selected = policy.for_cell(template) if policy else None
                r_grid = selected.interior_R_points if selected else 'MIDPOINT'
                interior_q = selected.interior_q if selected else (8, 16, 32)
                distant_q = selected.distant_q if selected else (16, 32, 64)
                q_min = selected.distant_q_min if selected else 16
                r_points = [(minimum + target) // 2] if r_grid == 'MIDPOINT' else [
                    r for r in r_grid if minimum < r < target]
                if not r_points:
                    r_points = [(minimum + target) // 2]
                checks = [[probe(q, r) for q in interior_q] for r in r_points]
                if selected and selected.decision_form == 'INTERVAL_WELCH90_HOLD_V1':
                    max_q = max(c['q'] for c in cells.values() if c['R_outer'] <= target)
                    distant = ([probe(max_q,target)] if max_q < q_min else
                               [probe(q,target) for q in distant_q if q_min <= q <= max_q])
                    if not distant:
                        distant = [probe(max_q,target)]
                else:
                    distant = [probe(q, target) for q in distant_q if q >= q_min]
                per_r = selected and selected.R_model == 'PER_R'
                if per_r:
                    anchors = [probe(1,target),probe(2,target),probe(4,target)]
                    checks = []
                checks.append(distant)
                points = [cell for cohort in checks for cell in cohort]
                if all(anchors + points):
                    result[key, target] = dict(matched_R=target, anchors=anchors, holdout=distant[0],
                        adaptive_holdouts=points, domain_checks=checks)
                    if per_r:
                        result[key,target]['R_domain'] = [target,target]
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


def refined_domains(design, failed, worker, policy):
    """Derive fixed child designs from a parent's predeclared validation cell."""
    import hashlib
    import json
    mapper = import_module(worker.calibration_design.__module__)
    depth = len(design.get('refinement', ()))
    if depth >= policy.max_refinements:
        return []
    checks = design['domain_checks']
    if not any(failed in cohort for cohort in checks):
        raise ValueError('Refinement does not refer to a frozen check')
    lower, upper = design.get('R_domain', (design['anchors'][0]['R_outer'], design['matched_R']))
    r, q = failed['R_outer'], failed['q']
    step = Fraction(failed['actual_step']['numerator'], failed['actual_step']['denominator'])
    distant = failed in checks[-1]
    if not distant and not lower < r < upper:
        return []
    if distant and any(kind=='distant' for kind,_,_ in design.get('refinement', ())):
        return []
    trace = [*design.get('refinement',()), ('distant' if distant else 'interior', r, q)]

    def probe(q_, r_):
        time = float(step*q_)
        time = next((v for v in (time,math.nextafter(time,-math.inf),math.nextafter(time,math.inf))
                     if v/q_==float(step)),None)
        if time is None:
            raise ValueError('Refinement cannot preserve the physical step')
        cell = dict(failed,m=None,T=time,q=q_,R_outer=r_,delta=float(step),calibration_only=True)
        cell['id'] = mapper.physical_id(cell)
        # The failed validation value can be an anchor, never its own independent check.
        return failed if cell['id']==failed['id'] else cell

    children = []
    for lo,hi in ([(lower,upper)] if distant else [(lower,r),(r,upper)]):
        anchors = [probe(1,lo),probe(2,lo)]
        if hi!=lo:
            anchors.extend([probe(1,hi),probe(4,hi)])
        anchors.append(failed)
        anchors = list({a['id']:a for a in anchors}.values())
        midpoint = (lo+hi)//2
        positions = [] if midpoint==lo else [[probe(n,midpoint) for n in policy.interior_q]]
        minimum_q = max(policy.distant_q_min,q+1) if distant else policy.distant_q_min
        qs = [n for n in policy.distant_q if n>=minimum_q]
        if not qs:
            qs = [2*q]
        positions.append([probe(n,hi) for n in qs])
        calibration = {a['id'] for a in anchors}
        positions = [[c for c in cs if c['id'] not in calibration] for cs in positions]
        if not all(positions):
            continue
        campaign = hashlib.sha256(json.dumps([design['holdout']['id'],trace,lo,hi],sort_keys=True).encode()).hexdigest()
        children.append(dict(matched_R=hi, R_domain=[lo,hi], anchors=anchors, holdout=positions[-1][0],
                             adaptive_holdouts=[v for group in positions for v in group], domain_checks=positions,
                             campaign_id=campaign, refinement=trace))
    return children
