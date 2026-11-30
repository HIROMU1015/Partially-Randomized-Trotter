"""Common adaptive scope decisions for fixed-plan H-chain providers.

This module only plans coordinates. Generating physical cases and transferring
their ownership must still use the ordinary fixed scientific provider/entry.
"""
from collections import defaultdict
from copy import deepcopy

from .rpe_kappa_schedule import _frac
from .rpe_schedule_search import adaptive_kappa_points, width_ratios_to_two


def seed_scope(scope, *, width_increment=1):
    """Construct the next fixed seed scope, without evaluating the Hamiltonian."""
    result = deepcopy(scope)
    widths = [str(value) for value in width_ratios_to_two(scope['h'], width_increment)]
    for method, rule in result['methods'].items():
        rule['width_over_h'] = list(widths)
        if method == 'PR_DF':
            rule['kappas'] = ['1', '2', '4']
    return result


def kappa_frontier(cases, results):
    """Next exact κ per physical family, with unresolved results kept separate.

    Never treats an incomplete shot search or cost/method hold as an evaluated
    infeasible point. A proposal is not permission to execute outside PLAN.
    """
    indexed = {row['configuration_id']: row for row in results.get('PR_DF', {}).get('by_configuration', [])}
    families = defaultdict(list)
    for case in cases:
        if case['method'] != 'PR_DF':
            continue
        family = (case['formula'], case['prefix'], _frac(case['width_over_h']), case.get('K'))
        row = indexed.get(case['id'], {})
        best = row.get('best')
        complete = not row.get('unresolved_competitors') and not (row.get('adaptive_shots') or {}).get('wait')
        verdict = row.get('minimum_status')
        if complete and best and verdict in ('GRID_MINIMUM_CONFIRMED', 'PROVISIONAL_GRID_MINIMUM'):
            status = 'FEASIBLE'
        elif complete and verdict == 'NO_GRID_POINT_MEETS_LIMIT':
            status = 'NO_FEASIBLE_FOUND'
        else:
            status = 'PENDING'
        families[family].append(dict(kappa=_frac(case['kappa']), status=status,
                                     best=_frac(best['cost']) if status == 'FEASIBLE' else None))
    frontier = []
    for (formula, prefix, width, order), points in sorted(families.items(), key=lambda item: str(item[0])):
        choices, status = adaptive_kappa_points(points)
        frontier.append(dict(formula=formula, prefix=prefix, width_over_h=str(width), K=order,
                             status=status, next=[dict(kappa=str(kappa), reason=reason) for kappa, reason in choices]))
    return frontier
