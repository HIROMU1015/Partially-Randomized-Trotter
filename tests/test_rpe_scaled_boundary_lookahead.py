"""H4 lower boundary step offered while the configuration's prices are pending (A-4).

The step is only an execution-order change: the priced boundary walk alone
registers it, or retires it when declined. An interrupted early step is not
recovered as an out-of-grid allocation.
"""
from fractions import Fraction
import json

from trottertracks import rpe_method_optimizer as O
from trottertracks import rpe_scaled_shots as S
from trottertracks.rpe_scaled_shots_h4 import BoundaryWalk

TAU = Fraction(S.EPSILON) ** 2
SEARCH = dict(scaled_shots=dict(M=[0], grid=dict(min_k=0, max_k=2, divisor=1), compare_paper=False,
                                adaptive_boundaries=True),
              exploratory_cost=True, work_conserving_search=True, lookahead=16)


def candidate(cid, prices):
    return dict(configuration_id=cid, M=0, name=cid, method='FULL_PF', key={'id': cid}, ready=True, needs=[],
                prices=prices, price_quote={'policy': 'A'})


def search(depth):
    return dict(SEARCH, lookahead=depth)


def run(candidates, late, *, depth=16, held=(), thresholds=None):
    """``late`` maps a configuration to (ready cycle, its priced candidate)."""
    thresholds = thresholds or {}
    log = dict(queried=[], standby=[], retired=[])
    calls = dict(ready=0)

    def answer_now(row):
        log['queried'].append((row['configuration_id'], tuple(row['vector'])))
        passed = min(row['vector']) >= thresholds.get(row['configuration_id'], 1)
        bound = (0, TAU) if passed else (2 * TAU, 3 * TAU)
        return dict(status=O.PASS if passed else O.FAIL, MSE_lower=Fraction(bound[0]), MSE_upper=Fraction(bound[1]),
                    calls=1, source='SYNTHETIC')

    def refresh_ready():
        calls['ready'] += 1
        return [c for at, c in late.values() if at == calls['ready']], {}

    result = S.run('FULL_PF', [dict(c) for c in candidates], {}, None, search(depth), TAU, None,
                   answer_now=answer_now, submit_standby=lambda choice, rest: log['standby'].append(
                       [dict(r) for r in rest]),
                   retire_allocations=lambda keys: log['retired'].append(dict(keys)),
                   refresh_ready=refresh_ready, held=held,
                   await_ready=lambda: any(at > calls['ready'] for at, _ in late.values()),
                   await_dispatch=lambda pending: True, free=lambda row: False)
    return log, result


def science(result):
    """Everything the selector reports, except execution order."""
    rows = []
    for group in result['by_configuration']:
        rows.append((group['configuration_id'], group['minimum_status'], group.get('adaptive_boundary_status'),
                     repr(group['best'] and group['best']['vector']), repr(group['comparison_best']),
                     sorted((r['vector'], r['status'], r.get('reason'), r['smallest_grid_k'], repr(r['cost']))
                            for r in group['allocations'])))
    scaled = result['scaled_shots']
    return (result['stop_reason'], rows, repr(scaled['all_M_best']), scaled['all_M_minimum_status'],
            repr(scaled['comparison_only_best']), [r['vector'] for r in result['trace']])


def lookahead_rows(log):
    return [r for rest in log['standby'] for r in rest if r['origin'].get('boundary_lookahead')]


def test_lower_step_runs_while_prices_are_pending_and_is_adopted_by_the_priced_walk():
    unpriced = candidate('c0', None)
    late = {'c0': (4, candidate('c0', [Fraction(1), Fraction(1)]))}
    log, result = run([unpriced], late)
    offered = lookahead_rows(log)
    assert offered and {r['vector'] for r in offered} == {(6, 6)}
    assert all(r['origin'] == dict(kind=S.RULE, M=0, aliases=r['aliases'], boundary_lookahead=BoundaryWalk.LOOKAHEAD)
               and r['smallest_grid_k'] == -1 and r['cost'] is None for r in offered)
    # Early steps follow every ordinary standby row.
    for rest in log['standby']:
        marked = [bool(r['origin'].get('boundary_lookahead')) for r in rest]
        assert marked == sorted(marked)
    assert not log['retired'] or all(BoundaryWalk.LOOKAHEAD not in json.dumps(O.jsonable(batch))
                                     for batch in log['retired'])
    _, reference = run([unpriced], late, depth=1)
    assert science(result) == science(reference)
    c0, = result['by_configuration']
    step = next(r for r in c0['allocations'] if r['vector'] == (6, 6))
    assert step['status'] == O.PASS and step['smallest_grid_k'] == -1


def test_priced_walk_declines_and_retires_a_queued_early_step():
    # c1 is cheaper at every allocation, so c0 stops at its lower cost floor.
    expensive = candidate('c0', None)
    cheap = candidate('c1', [Fraction(1), Fraction(1)])
    late = {'c0': (12, candidate('c0', [Fraction(5), Fraction(5)]))}
    log, result = run([expensive, cheap], late)
    assert {r['vector'] for r in lookahead_rows(log) if r['configuration_id'] == 'c0'} == {(6, 6)}
    withdrawn = [batch for batch in log['retired'] if ('c0', (6, 6)) in batch]
    assert withdrawn == [{('c0', (6, 6)): dict(status='NOT_SELECTED', reason='BOUNDARY_LOOKAHEAD_NOT_EXTENDED')}]
    c0 = next(g for g in result['by_configuration'] if g['configuration_id'] == 'c0')
    assert c0['adaptive_boundary_status'] == 'LOWER_COST_FLOOR'
    assert (6, 6) not in {r['vector'] for r in c0['allocations']}
    _, reference = run([expensive, cheap], late, depth=1)
    assert science(result) == science(reference)


def interrupted_step(tmp_path, *, marked=True):
    job = 'a' * 20
    directory = tmp_path/'jobs'/'FULL_PF'/job
    directory.mkdir(parents=True)
    origin = dict(kind=S.RULE, M=0, aliases=[dict(kind='GRID', k=-1, divisor=1, value='2^(-1)')])
    if marked:
        origin['boundary_lookahead'] = BoundaryWalk.LOOKAHEAD
    (directory/'REQUEST.json').write_text(json.dumps(dict(request_id=job, method='FULL_PF', configuration_id='c0',
                                                          N_X=[6], N_Y=[6], cost=None, origin=origin)))
    return dict(method='FULL_PF', job_id=job, parent_directory=str(tmp_path), configuration_id='c0',
                N_X=[6], N_Y=[6], reason='INTERRUPTED', technical_recovery=True)


def test_interrupted_early_step_waits_for_the_priced_walk(tmp_path):
    hold = interrupted_step(tmp_path)
    log, result = run([candidate('c0', None)], {}, held=[hold])
    c0, = result['by_configuration']
    assert c0['adaptive_boundary_status'] == 'BOUNDARY_PRICE_PENDING'
    assert (6, 6) not in {r['vector'] for r in c0['allocations']}
    assert not lookahead_rows(log)  # the executor's recovery owns the attempt
    assert science(result) == science(run([candidate('c0', None)], {})[1])
    record, = S.recovery_report([hold], result, [])
    assert record['status'] == 'SELECTION_WAIT'
    # An ordinary interrupted allocation outside the grid is still recovered.
    plain = interrupted_step(tmp_path/'plain', marked=False)
    _, legacy = run([candidate('c0', None)], {}, held=[plain])
    row = next(r for r in legacy['by_configuration'][0]['allocations'] if r['vector'] == (6, 6))
    assert row['aliases'][0]['kind'] == 'TECHNICAL_RECOVERY' and row['smallest_grid_k'] is None


def test_interrupted_early_step_is_recovered_as_the_walked_step(tmp_path):
    hold = interrupted_step(tmp_path)
    late = {'c0': (2, candidate('c0', [Fraction(1), Fraction(1)]))}
    log, result = run([candidate('c0', None)], late, held=[hold])
    c0, = result['by_configuration']
    step = next(r for r in c0['allocations'] if r['vector'] == (6, 6))
    assert step['smallest_grid_k'] == -1 and step['recovery_job_id'] == hold['job_id']
    assert science(result) == science(run([candidate('c0', None)], late)[1])
    record, = S.recovery_report([hold], result, [])
    assert record['status'] == O.PASS


def test_interrupted_early_step_declined_by_the_priced_walk_is_not_selected(tmp_path):
    hold = interrupted_step(tmp_path)
    cheap = candidate('c1', [Fraction(1), Fraction(1)])
    late = {'c0': (2, candidate('c0', [Fraction(5), Fraction(5)]))}
    _, result = run([candidate('c0', None), cheap], late, held=[hold])
    c0 = next(g for g in result['by_configuration'] if g['configuration_id'] == 'c0')
    assert c0['adaptive_boundary_status'] == 'LOWER_COST_FLOOR'
    assert (6, 6) not in {r['vector'] for r in c0['allocations']}
    assert science(result) == science(run([candidate('c0', None), cheap], late)[1])
    record, = S.recovery_report([hold], result, [])
    assert (record['status'], record['reason']) == ('NOT_SELECTED', 'BOUNDARY_LOOKAHEAD_NOT_EXTENDED')
