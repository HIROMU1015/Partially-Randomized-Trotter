"""The common scaled-shot loop with the H4 boundary walk.

The digests were recorded from the separate H4 loop at ca2897cf32 (before the
two loops were merged). Each covers the order of Q3 answers, dispatch waits
and the final per-allocation statuses, reasons, minima and stop reason.
"""
from fractions import Fraction
from hashlib import sha256
import json
import random

import pytest

from trottertracks import rpe_method_optimizer as O
from trottertracks import rpe_scaled_shots as S

TAU = Fraction(S.EPSILON) ** 2


def synthetic_scenario(seed, *, historical=True):
    rnd = random.Random(seed)
    M_values = rnd.choice([[0], [1], [0, 1]])
    grid = dict(min_k=rnd.randint(-3, 0), max_k=rnd.randint(1, 3), divisor=rnd.choice([1, 2, 4]))
    policy = dict(M=M_values, grid=grid, compare_paper=False)
    if historical:
        policy['adaptive_boundaries'] = True
    elif rnd.random() < 0.5:
        policy['adaptive_bounds'] = True
    search = dict(scaled_shots=policy)
    for flag in ('exploratory_cost', 'progressive_scaled_q3', 'feasibility_first', 'prefer_short_q3',
                 'prune_method_cost_dominated', 'prefetch_independent_references'):
        if rnd.random() < 0.5:
            search[flag] = True
    depth = rnd.choice([1, 1, 3, 16])
    if depth > 1:
        search.update(work_conserving_search=True, lookahead=depth)
    if rnd.random() < 0.3:
        search['max_steps_per_method'] = rnd.choice([3, 100000])
    candidates, late = [], {}
    for i in range(rnd.randint(1, 4)):
        M = rnd.choice(M_values)
        prices = [Fraction(rnd.randint(0, 4)) for _ in range(2 * (M + 1))]
        c = dict(configuration_id=f'c{i}', M=M, name=f'c{i}', method='FULL_PF', key={'i': i}, ready=True,
                 needs=[], prices=prices, price_quote={'policy': rnd.choice('AB')})
        if search.get('exploratory_cost') and rnd.random() < 0.4:
            # Prices arrive after a few selector cycles.
            late[c['configuration_id']] = (rnd.randint(1, 6), dict(c))
            c = dict(c, prices=None)
        candidates.append(c)
    thresholds = {c['configuration_id']: rnd.choice([1, 3, 8, 20, 60, 400]) for c in candidates}
    return search, candidates, late, thresholds, rnd.random() < 0.3, rnd.random() < 0.3


def run_synthetic(seed, *, historical=True, lookahead=None):
    search, candidates, late, thresholds, noise, pending_once = synthetic_scenario(seed, historical=historical)
    if lookahead is not None:
        search['lookahead'] = lookahead
    log = dict(queried=[], standby=[], retired=[], dispatch=[])
    owned, waiting = set(), set()
    calls = dict(n=0, ready=0)

    def key(row):
        return [row['configuration_id'], list(row['vector'])]

    def verdict(cid, vector):
        h = sum(vector) * 31 + int(cid[1:])
        if noise and h % 7 == 0:
            return 'INCONCLUSIVE'
        if noise and h % 5 == 0:
            return O.FAIL
        return O.PASS if min(vector) >= thresholds[cid] else O.FAIL

    def answer_now(row):
        calls['n'] += 1
        k = (row['configuration_id'], tuple(row['vector']))
        if pending_once and k not in waiting and (sum(row['vector']) + calls['n']) % 3 == 0:
            waiting.add(k)
            owned.add(k)
            log['dispatch'].append(key(row))
            return dict(status='DISPATCH_PENDING', reason='Q3_PREFLIGHT_OR_RESULT_PENDING', job_id=str(k),
                        probe_revision=0, calls=0)
        log['queried'].append(key(row))
        owned.add(k)
        lo, up = {O.PASS: (0, TAU), O.FAIL: (2 * TAU, 3 * TAU),
                  'INCONCLUSIVE': (0, 2 * TAU)}[verdict(row['configuration_id'], row['vector'])]
        return dict(status=O.PASS if up <= TAU else O.FAIL if lo > TAU else 'INCONCLUSIVE',
                    MSE_lower=Fraction(lo), MSE_upper=Fraction(up), calls=1, source='SYNTHETIC')

    def submit_standby(choice, rest):
        log['standby'].append([None if choice is None else key(choice), [key(r) for r in rest]])

    def retire(keys):
        log['retired'].append(sorted([[k[0], list(k[1]), sorted(v.items())] for k, v in keys.items()], key=repr))

    def refresh_ready():
        calls['ready'] += 1
        return [c for at, c in late.values() if at == calls['ready']], {}

    result = S.run('FULL_PF', candidates, {}, None, search, TAU, None, answer_now=answer_now,
                   submit_standby=submit_standby if search.get('work_conserving_search') else None,
                   retire_allocations=retire, refresh_ready=refresh_ready,
                   await_ready=lambda: any(at > calls['ready'] for at, _ in late.values()),
                   await_dispatch=lambda pending: True,
                   free=lambda row: (row['configuration_id'], tuple(row['vector'])) in owned)
    groups = [dict(cid=g['configuration_id'], M=g['M'], status=g['minimum_status'],
                   boundary=g.get('adaptive_boundary_status'),
                   best=None if g['best'] is None else list(g['best']['vector']),
                   rows=sorted([[list(r['vector']), r['status'], r.get('reason'), r['smallest_grid_k']]
                                for r in g['allocations']], key=repr))
              for g in result['by_configuration']]
    summary = dict(stop=result['stop_reason'], groups=groups, best=repr(result['scaled_shots']['all_M_best']),
                   new_calls=result['new_calls'])
    return log, summary


def scientific_digest(seed):
    log, summary = run_synthetic(seed, lookahead=1)
    payload = dict(queried=log['queried'], dispatch=log['dispatch'], summary=summary)
    return sha256(json.dumps(payload, sort_keys=True, default=repr).encode()).hexdigest()[:16]


# Recorded from the pre-merge H4 loop (ca2897cf32). The seeds cover price
# arrival, every boundary status and the upper-extension incumbent prune.
H4_LOOP_DIGESTS = {
    0: '9dc47e64940e7a3c',
    15: 'baa6716403e31a22',
    27: 'cfb8d2b69716625c',
    43: '132c94a6f97c4c48',
    62: '34814a8a9eab0c14',
    133: '9b5911013d41215c',
    178: 'b77d31a1c66c2031',
    197: 'e449dbcdc55e123d',
    246: '8d57454a22570948',
    279: '1b09ea9cb370adbc',
    281: '28e884fd427041da',
    357: 'be2c012d8779f54d',
    436: '5e249ff7b40791bc',
    483: 'fa7d5f039d3cf612',
    530: '31b5964297187658',
    785: 'd3aceecb058f3650',
    806: 'dca1392540c02b50',
    928: 'aac85f468eea228b',
    975: 'c012cc8d1e886d21',
    1007: '09f2543acd1e262a',
    1022: '20c4a7ae3387a442',
    1173: '538eace087487d85',
    1342: 'b949a21cea006f23',
    1566: 'a658b980fbd26070',
    1572: 'c901cd81ea38a9b9',
    1623: '05710a7ecb84a962',
    1651: 'f356277ed93bfdbd',
    1719: '969eed039207b9fb',
    1743: '1e4e954280290afe',
    1837: 'b0ad1695eb3345d2',
}


@pytest.mark.parametrize('seed', sorted(H4_LOOP_DIGESTS))
def test_common_loop_reproduces_the_former_h4_loop(seed):
    assert scientific_digest(seed) == H4_LOOP_DIGESTS[seed]
