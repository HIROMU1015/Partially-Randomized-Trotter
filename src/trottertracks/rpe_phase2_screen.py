"""Offline H-chain screening. Suggestions never change the saved Q3 verdict."""
from collections import Counter, defaultdict

from .rpe_df_closure_screening import recorded_closure
from .rpe_large_shot_bounds import supports
from .rpe_phase2_candidate_reduction import PASS, FAIL, classify, order_key
from .rpe_phase2_decision import allocation_id
from .rpe_phase2_terminal_bound import VERSION
from .rpe_price_policy import fraction


def terminal_status(row, report, threshold):
    """Intersect the existing interval with a bound from the same resolved job."""
    lo, hi = map(fraction, row['bounds'])
    expected = PASS if hi <= threshold else FAIL if lo > threshold else 'INCONCLUSIVE'
    if not 0 <= lo <= hi or row['mse'] != expected:
        raise ValueError('Inconsistent original MSE interval')
    if report is None:
        return expected
    binding = dict(version=VERSION, mode='terminal', request=row['request_id'],
                   allocation=allocation_id(row), source=row['source'])
    proof = report['terminal']
    lower = fraction(proof['MSE_lower'])
    if (report['binding'] != binding or proof['version'] != VERSION
            or not supports([dict(N_X=row['N_X'][-1], N_Y=row['N_Y'][-1])])
            or proof['horizon'] != len(row['N_X']) - 1 or not 0 <= lower <= hi
            or list(map(fraction, report['bounds'])) != [max(lo, lower), hi]):
        raise ValueError('Terminal evidence differs from saved job or interval')
    return FAIL if lower > threshold else expected


def closure_status(case, evidence):
    """Only a complete set of independent round checks qualifies a leader."""
    missing = []
    for m, pid in enumerate(case['rounds']):
        item = evidence.get(pid)
        if item is None:
            missing.append(m)
            continue
        if (item['physical_id'] != pid or item['expected'] != case['raw'][m]
                or not abs(complex(**item['raw']) - complex(**case['raw'][m])) <= 1e-9):
            raise ValueError('Closure evidence differs from the physical signal')
        state = recorded_closure(item)['status']
        if state == 'UNMEASURED':
            missing.append(m)
        elif state != 'WITHIN_STRICT_TOLERANCE':
            return 'FAIL', []
    return ('HOLD' if missing else 'PASS'), missing


def screen(rows, cases, prices, evidence, threshold, get_terminal):
    """One front per configuration. A deferred row remains eligible next time."""
    closure, pending = {}, {}
    for cid, case in cases.items():
        closure[cid], pending[cid] = closure_status(case, evidence)
    allocations, seen = [], set()
    for row in rows:
        aid = allocation_id(row)
        case = cases[row['configuration_id']]
        shots = row['N_X']
        if (aid in seen or len(shots) != case['M'] + 1 or len(case['rounds']) != len(shots)
                or shots != row['N_Y'] or any(type(n) is not int or n <= 0 for n in shots)):
            raise ValueError('Duplicate or invalid scoped allocation')
        seen.add(aid)
        proof = get_terminal(aid) if row['mse'] == 'INCONCLUSIVE' else None
        status = terminal_status(row, proof, threshold)
        allocations.append(dict(row, allocation=aid, mse=status, prior_status=row['mse'],
                                terminal_checked=proof is not None))

    # Only normalized direct intervals may decide a comparison. Even a
    # validated model remains ordering evidence here, including at the border.
    normalized = {}
    for key, p in prices.items():
        if p.get('stage') == 'P4' and p.get('hi') is not None:
            if (type(p['basis']['paths']) is not int or p['basis']['paths'] < 0
                    or not 0 <= fraction(p['lo']) <= fraction(p['hi'])):
                raise ValueError('Invalid direct interval')
        normalized[key] = dict(p, measured_q_admitted=False)
    result = classify(allocations, cases, normalized, closure)
    waiting, leaders, counts = defaultdict(list), [], defaultdict(Counter)
    for a in result['details'].values():
        cid = a['configuration_id']
        if a['cost']['point'] is None and a.get('registered_point') is not None:
            a['cost']['point'] = fraction(a['registered_point'])
        if a['reason'] == 'STRICT_MSE_FAIL' and a['terminal_checked']:
            a['reason'] = 'TERMINAL_MSE_FAIL'
        if a['reason'] == 'ACTIVE':
            if a['mse'] == PASS:
                a['missing_rounds'] = pending[cid]
                if not pending[cid] and not a['cost']['missing']:
                    a['reason'] = 'DIRECT_INTERVAL_OVERLAP'
                    continue
                a['reason'] = 'CHECK_CLOSURE' if pending[cid] else 'CHECK_DIRECT_PRICE'
                leaders.append(a)
            else:
                waiting[cid].append(a)
    front = []
    for candidates in waiting.values():
        # Positive costs guarantee the lowest total shots cannot be strictly
        # dominated. Incomparable allocations are delayed, never eliminated.
        first = min(candidates, key=lambda a: (sum(a['N_X']), order_key(a)))
        for a in candidates:
            a['reason'] = 'DEFERRED'
        if first['terminal_checked']:
            first['reason'] = 'UNRESOLVED'
        elif not supports([dict(N_X=first['N_X'][-1], N_Y=first['N_Y'][-1])]):
            first['reason'] = 'TERMINAL_UNSUPPORTED'
        else:
            first['reason'] = 'CHECK_TERMINAL'
        front.append(first)
    for a in result['details'].values():
        counts[a['cohort']][a['reason']] += 1
    def priority(a):
        return a['cohort'], order_key(a)
    result.update(front=sorted(front, key=priority), leaders=sorted(leaders, key=priority),
                  counts=dict(counts))
    return result
