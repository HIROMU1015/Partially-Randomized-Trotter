"""Synthetic tests of the common scaled-shot selector loop.

H4_LOOP_DIGESTS were recorded from the separate H4 loop at ca2897cf32 (before
the two loops were merged). Each covers the order of Q3 answers, dispatch
waits and the final per-allocation statuses, reasons, minima and stop reason.
The provisional-price boundary cases intentionally changed at b423384964.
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


# b423384964 keeps provisional-price boundaries open instead of treating
# estimated prices as final cutoffs. Seed 15 takes two more upper steps;
# the other three seeds report provisional HOLD at the same evaluated points.
H4_PROVISIONAL_BOUNDARY_DIGESTS = {
    15: '131abdb45206b7b1',
    246: 'c9930b9ef0f5477a',
    279: '0f64a5a0cb7d33e7',
    1022: '0f8a4ff4604f0d0a',
}


@pytest.mark.parametrize('seed', sorted(H4_LOOP_DIGESTS))
def test_common_loop_reproduces_the_former_h4_loop(seed):
    expected = H4_PROVISIONAL_BOUNDARY_DIGESTS.get(seed, H4_LOOP_DIGESTS[seed])
    assert scientific_digest(seed) == expected


def bounds(passed):
    return (0, TAU) if passed else (2 * TAU, 3 * TAU)


def fixed_answer(rule, queried=None):
    def answer(row):
        if queried is not None:
            queried.append((row['configuration_id'], row['vector'][0]))
        lo, up = bounds(rule(row))
        return dict(status=O.PASS if up <= TAU else O.FAIL, MSE_lower=Fraction(lo), MSE_upper=Fraction(up),
                    calls=1, source='SYNTHETIC')
    return answer


def priced(name, price, M=0, **extra):
    return dict(configuration_id=name, M=M, name=name, method='FULL_PF', key={}, ready=True, needs=[],
                prices=[Fraction(price)] * (2 * (M + 1)), **extra)


@pytest.mark.parametrize('historical', [False, True])
def test_progressive_lookahead_offers_sparse_points_only_after_every_head(historical):
    policy = dict(M=[0], grid=dict(min_k=0, max_k=5, divisor=1), compare_paper=False)
    if historical:
        policy['adaptive_boundaries'] = True
    runs = {}
    for lookahead in (1, 3):
        queried, waves = [], []
        search = dict(scaled_shots=policy, progressive_scaled_q3=True, work_conserving_search=True,
                      lookahead=lookahead, max_steps_per_method=100000)
        result = S.run('FULL_PF', [priced('a', 1), priced('b', 2)], {}, None, search, TAU, None,
                       answer_now=fixed_answer(lambda row: row['vector'][0] >= 88, queried),
                       submit_standby=lambda head, rest: waves.append(
                           (head and (head['configuration_id'], head['vector'][0]),
                            [(r['configuration_id'], r['vector'][0]) for r in rest])))
        runs[lookahead] = queried, waves, result['scaled_shots']['all_M_best']
    # The step limit no longer disables lookahead. Every head (b at k=0)
    # comes first; the next forward probes (k=2, k=4) of each series follow.
    assert runs[3][1][0] == (('a', 11), [('b', 11), ('a', 44), ('b', 44), ('a', 176), ('b', 176)])
    assert runs[1][1][0] == (('a', 11), [('b', 11)])
    # Lookahead changes only what may run early: answers, order and minimum agree.
    assert runs[3][0] == runs[1][0]
    assert runs[3][2] == runs[1][2] and runs[3][2]['N_X'] == [88]


def test_progressive_lookahead_keeps_the_head_and_follows_probe_order():
    rows = [dict(smallest_grid_k=k, aliases=[dict(kind='GRID', k=k, divisor=1)]) for k in (-1, 0, 1, 2, 3, 4)]
    policy = dict(grid=dict(min_k=-1, max_k=4, divisor=1))
    heads = lambda limit, inc: [r['smallest_grid_k'] for r in
                                S.progressive_grid_heads(rows, limit, policy, has_incumbent=inc)]
    assert heads(1, False) == [-1] and heads(1, True) == [-1]
    assert heads(6, False) == [-1, 0, 2, 4, 1, 3]
    assert heads(6, True) == [-1, 0, 1, 2, 3, 4]
    assert [r['smallest_grid_k'] for r in S.progressive_grid_heads(rows[2:], 1, policy, has_incumbent=False)] == [2]


def test_leverage_evidence_uses_the_real_method_cost_cutoff_through_the_selector():
    """A-1: run() builds and refreshes MethodCostCutoff; shared_limit must exist."""
    policy = dict(M=[0, 1], grid=dict(min_k=0, max_k=2, divisor=1), compare_paper=False,
                  balance_horizon_q3=True)
    hchain = dict(price_status='SOURCE_BOUND_HCHAIN_PRICES')
    published = []
    result = S.run('FULL_PF', [priced('a', 1, **hchain), priced('b', 1, M=1, **hchain)], {}, None,
                   dict(scaled_shots=policy), TAU, None,
                   answer_now=fixed_answer(lambda row: False), external_incumbent={'cost': Fraction(10**6)},
                   leverage_evidence_sink=lambda evidence: published.append(dict(evidence)))
    assert result['incumbent_scope'] == 'METHOD_ACROSS_HORIZONS'
    assert published and all(fact['limit'] == 10**6 for evidence in published for fact in evidence.values())
    assert {key[0] for key in published[0]} == {'a', 'b'}


def standby_digest(seed, historical):
    log, _ = run_synthetic(seed, historical=historical)
    return sha256(json.dumps(log, sort_keys=True, default=repr).encode()).hexdigest()[:16]


# Recorded before the per-cycle caching of dispatch keys, references and
# lookahead layers (5b61973225): every answer, standby list (order included)
# and retirement is unchanged by caching. The intentional exception is marked below.
STANDBY_DIGESTS = {
    (1, True): '2add8e41937c022b',
    (10, True): 'acbd2ab8d2d767fd',
    (11, True): '23f41fc30149a7a0',
    # b423384964 extends c1 and c3 to (22, 22) and adds two waves.
    (15, True): '0254bcf8fe47551b',
    (17, True): '180145fcbb76757a',
    (18, True): '8a095c61e9eb7459',
    (19, True): '677bac77e8510fb3',
    (23, True): '0379154645fb1f91',
    (24, True): '5c4e192e15b134be',
    (27, True): '5a70558b87c115e4',
    (33, True): '9a68cb112df3e0f4',
    (34, True): 'e35afc21a191fac3',
    (3, False): '89842be25db412d4',
    (6, False): '96329e2241416617',
    (7, False): 'c822b84a25464c73',
    (8, False): '1abc447bcb7cee27',
    (15, False): 'bd520af1c988fd4d',
    (16, False): 'aefef1866e4d2e60',
    (17, False): '18bf82c85e8a1502',
    (18, False): '42f3fa8774a3af02',
    (19, False): 'e001d71a0fb58581',
    (24, False): '5c4e192e15b134be',
    (29, False): 'dcb0f97ce9ca684e',
    (35, False): '76c7e3e4a12f76c8',
}


@pytest.mark.parametrize('seed,historical', sorted(STANDBY_DIGESTS))
def test_cached_standby_lists_match_the_rebuilt_lists(seed, historical):
    assert standby_digest(seed, historical) == STANDBY_DIGESTS[seed, historical]


def run_with_dispatch_waits(seed, *, selective):
    """Each first answer waits a few rounds for its worker; then it is final."""
    search, candidates, late, thresholds, noise, _ = synthetic_scenario(seed)
    rounds, answered, log = {}, [], dict(calls=0)

    def verdict(cid, vector):
        h = sum(vector) * 31 + int(cid[1:])
        if noise and h % 7 == 0:
            return 'INCONCLUSIVE'
        return O.PASS if min(vector) >= thresholds[cid] else O.FAIL

    def answer_now(row):
        log['calls'] += 1
        job = repr((row['configuration_id'], tuple(row['vector'])))
        if rounds.setdefault(job, (sum(row['vector']) + int(row['configuration_id'][1:])) % 4) > 0:
            return dict(status='DISPATCH_PENDING', reason='Q3_PREFLIGHT_OR_RESULT_PENDING', job_id=job,
                        probe_revision=0, calls=0)
        answered.append(job)
        lo, up = {O.PASS: (0, TAU), O.FAIL: (2 * TAU, 3 * TAU), 'INCONCLUSIVE': (0, 2 * TAU)}[
            verdict(row['configuration_id'], row['vector'])]
        return dict(status=O.PASS if up <= TAU else O.FAIL if lo > TAU else 'INCONCLUSIVE',
                    MSE_lower=Fraction(lo), MSE_upper=Fraction(up), calls=1, source='SYNTHETIC')

    # The clock is the number of waits, not of selector loop turns.
    clock = dict(now=0, seen=0)

    def await_dispatch(pending):
        # A worker round: every waiting job advances by one. Only finished
        # jobs change their answer; the selective protocol names exactly them.
        clock['now'] += 1
        for job in rounds:
            rounds[job] = max(0, rounds[job] - 1)
        return frozenset(row['job_id'] for row in pending if rounds[row['job_id']] == 0) if selective else True

    def await_ready():
        clock['now'] += 1
        return any(at > clock['seen'] for at, _ in late.values())

    def refresh_ready():
        arrived = [c for at, c in late.values() if clock['seen'] < at <= clock['now']]
        clock['seen'] = clock['now']
        return arrived, {}

    result = S.run('FULL_PF', candidates, {}, None, search, TAU, None, answer_now=answer_now,
                   submit_standby=(lambda choice, rest: None) if search.get('work_conserving_search') else None,
                   retire_allocations=lambda keys: None, refresh_ready=refresh_ready, await_ready=await_ready,
                   await_dispatch=await_dispatch, free=lambda row: False)
    groups = [(g['configuration_id'], g['minimum_status'], g.get('adaptive_boundary_status'), repr(g['best']),
               sorted((r['vector'], r['status'], r.get('reason')) for r in g['allocations']))
              for g in result['by_configuration']]
    return (answered, result['stop_reason'], groups, repr(result['scaled_shots']['all_M_best'])), log['calls']


@pytest.mark.parametrize('seed', range(0, 400, 7))
def test_selective_dispatch_wake_keeps_every_decision(seed):
    selective, selective_calls = run_with_dispatch_waits(seed, selective=True)
    everything, all_calls = run_with_dispatch_waits(seed, selective=False)
    assert selective == everything
    assert selective_calls <= all_calls
