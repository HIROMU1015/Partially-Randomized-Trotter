"""Advisory search progress written to CONTROLLER_STATUS.json (no search decision reads it)."""
from fractions import Fraction as F

from trottertracks import rpe_method_optimizer as O
from trottertracks import rpe_scaled_shots as S
from trottertracks.rpe_hchain_adaptive_scope import AdaptiveCases, kappa_frontier
from trottertracks.rpe_schedule_search import kappa_remaining_estimate

TAU = F(S.EPSILON)**2


def point(kappa, status='FEASIBLE', best=None):
    return dict(kappa=F(kappa), status=status, best=None if best is None else F(best))


def test_kappa_remaining_estimate_bounds_the_tenths_bisection():
    # Best κ=2 between 1 and 4: 9 tenths on the left (4 points), 19 on the right (5 points).
    seeds = [point(1, best=9), point(2, best=8), point(4, best=9)]
    assert kappa_remaining_estimate(seeds, 'OPEN') == 4 + 5
    # A point still running counts as remaining.
    assert kappa_remaining_estimate([*seeds, point('2.5', 'PENDING')], 'WAITING_FOR_POINT') == 1 + 4 + 3
    # Adjacent tenths: nothing left; a closed family is always zero.
    assert kappa_remaining_estimate([point('1.9', best=9), point(2, best=8), point('2.1', best=9),
                                     *seeds], 'OPEN') == 0
    assert kappa_remaining_estimate(seeds, 'REFINED_TO_TENTHS') == 0
    # The cheapest κ is the largest one: still extending upward, no bound.
    assert kappa_remaining_estimate([point(1, best=9), point(2, best=8), point(4, best=7)], 'OPEN') is None
    assert kappa_remaining_estimate([point(1, 'NO_FEASIBLE_FOUND')], 'OPEN') is None


def test_frontier_observes_families_for_kappa_progress():
    cases = [dict(method='PR_DF', id=f'{w}-{k}', formula='2nd', prefix=1, width_over_h=w, K=4, kappa=k)
             for w in (1, 2) for k in (1, 2, 4)]
    rows = [dict(configuration_id=f'1-{k}', best=dict(cost=c), minimum_status='GRID_MINIMUM_CONFIRMED',
                 unresolved_competitors=0) for k, c in ((1, 9), (2, 8), (4, 9))]
    rows.append(dict(configuration_id='2-1', best=None, minimum_status='NO_GRID_POINT_MEETS_LIMIT',
                     unresolved_competitors=0))
    seen = {}
    frontier = kappa_frontier(cases, {'PR_DF': {'by_configuration': rows}},
                              observe=lambda key, points, status: seen.setdefault(key, (status, len(points))))
    assert [f['status'] for f in frontier] == ['OPEN', 'WAITING_FOR_POINT']
    assert sorted(seen.values()) == [('OPEN', 3), ('WAITING_FOR_POINT', 3)]

    # The adaptive scope keeps the latest decision per seed family.
    adaptive = AdaptiveCases.__new__(AdaptiveCases)
    adaptive.families = {key: [] for key in seen}
    adaptive.families[('other', 0, F(1), 4, None)] = []
    for key, (status, _) in seen.items():
        points = ([point(1, best=9), point(2, best=8), point(4, best=9)] if status == 'OPEN'
                  else [point(1, 'NO_FEASIBLE_FOUND'), point(2, 'PENDING'), point(4, 'PENDING')])
        adaptive._observe_family(key, points, status)
    revision = adaptive.progress_revision
    adaptive._observe_family(key, points, status)  # unchanged: no new revision
    assert adaptive.progress_revision == revision
    progress = adaptive.progress()
    assert progress['families'] == 3 and progress['assessed'] == 2 and progress['unassessed'] == 1
    assert progress['by_status'] == {'OPEN': 1, 'WAITING_FOR_POINT': 1} and progress['closed'] == 0
    assert progress['kappa_points_settled'] == 4 and progress['kappa_points_pending'] == 2
    # Only the bounded family contributes to the κ-point fraction: 3 settled, about 9 left.
    assert progress['families_without_bound'] == 1 and progress['kappa_points_remaining_estimate'] == 9
    assert progress['kappa_point_fraction'] == round(3 / 12, 4)
    adaptive._observe_family(next(iter(seen)), [point(1, best=9)], 'REFINED_TO_TENTHS')
    assert adaptive.progress()['closed'] == 1


def candidate(cid, prices, *, ready=True):
    return dict(configuration_id=cid, name=cid, method='PR_PAULI', key={'L_D': 3, 'formula': '2nd'}, M=0,
                kappa_value='4', ready=ready, needs=[], labels=[], prices=prices)


def test_group_progress_classes():
    ok = dict(cost=2, smallest_grid_k=-1)
    def group(rows, *, ready=True, **candidate_fields):
        return dict(candidate=dict(candidate_fields), ready=ready,
                    rows=[dict(status=s, cost=c, smallest_grid_k=k) for s, c, k in rows])
    never = lambda group, row: False  # noqa: E731
    assert S.group_progress(group([(O.PASS, 2, -1), ('PENDING', 3, 0)]), ok, never) == 'settled'
    assert S.group_progress(group([(O.PASS, 2, -1), ('PENDING', 1, -2)]), ok, never) == 'in_progress'
    assert S.group_progress(group([(O.PASS, 2, -1), ('PENDING', 1, -2)]), ok, lambda g, r: True) == 'settled'
    assert S.group_progress(group([('PENDING', 1, -2)]), None, never) == 'not_started'
    assert S.group_progress(group([('INPUT_WAITING', 1, -2)], ready=False), None, never) == 'input_waiting'
    assert S.group_progress(group([(O.FAIL, 1, -2), (O.FAIL, 2, -1)]), None, never) == 'settled'
    assert S.group_progress(group([], unsupported_horizon=True), None, never) == 'outside_domain'


def test_scaled_search_reports_configuration_progress(monkeypatch):
    monkeypatch.setattr(S, 'SEARCH_PROGRESS_SECONDS', 0.)
    reports = []

    def answer(cid, vector):
        n = TAU / 2 if vector[0] in (6, 19) else 2 * TAU
        return n, n

    policy = S.settings(dict(M=[0], grid=dict(min_k=-2, max_k=0, divisor=2)))
    S.run('PR_PAULI', [candidate('a', [1, 1]), candidate('b', [2, 2])], {}, O.FixtureBackend(answer, TAU),
          dict(scaled_shots=policy), TAU, None, on_search_progress=reports.append)
    assert reports and reports[0]['total'] == 2
    assert set(reports[0]['configurations']) == {'settled', 'outside_domain', 'in_progress', 'input_waiting',
                                                 'not_started', 'not_registered'}
    assert reports[-1]['configurations']['settled'] == 2 and reports[-1]['settled_fraction'] == 1.0
    assert reports[-1]['compute_seconds'] >= 0


def test_controller_status_reader_shows_progress():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
    import show_rpe_controller_status as reader
    status = dict(controller={}, written={}, search_progress={
        'FULL_PF': dict(configurations=dict(settled=3, in_progress=1, not_registered=0), total=4,
                        settled_fraction=0.75, observed_age_seconds=12.),
        'PR_DF_KAPPA_FAMILIES': dict(families=10, closed=4, closed_fraction=0.4, kappa_point_fraction=0.6,
                                     kappa_points_settled=30, kappa_points_remaining_estimate=20,
                                     families_without_bound=1, unassessed=2, by_status={'OPEN': 4},
                                     observed_age_seconds=3.)})
    text = reader.summary(status)
    assert 'progress FULL_PF: 75.0% of 4 configurations settled' in text
    assert 'progress PR_DF_KAPPA_FAMILIES: 4/10 families closed (40.0%), κ points 60.0%' in text


def test_relative_progress_follows_grid_splits_on_each_side_of_current_winner():
    # The left interval [9.5,10] needs a split; [10,10.5] already meets 5%.
    ks = [1, 2, 4, F('9.5'), 10, F('10.5')]
    adaptive = AdaptiveCases.__new__(AdaptiveCases)
    adaptive.plan = {'scope': {}}
    adaptive.aliases = {}
    adaptive.families = {('2nd', 1, F(1), 2, None): []}
    adaptive.cases = [dict(method='PR_DF', formula='2nd', prefix=1, width_over_h=1, K=2,
                           id=str(k), kappa=k) for k in ks]
    results = {'PR_DF': {'by_configuration': [
        dict(configuration_id=str(k), best=dict(cost=1 if k == 10 else 2),
             minimum_status='GRID_MINIMUM_CONFIRMED') for k in ks]}}
    family, = adaptive.frontier(results, relative_percent=5)
    assert [p['kappa'] for p in family['next']] == ['97/10']
    assert adaptive.progress()['kappa_points_remaining_estimate'] == 1
    adaptive.frontier(results)
    assert adaptive.progress()['kappa_points_remaining_estimate'] == 6
    points = [point(k, best=abs(1024-k)+1) for k in (1, 2, 4, 512, 1024, 2048)]
    assert kappa_remaining_estimate(points, 'OPEN', relative_percent=5) == 4 + 5
    assert kappa_remaining_estimate(points[:-1], 'OPEN', relative_percent=5) is None
