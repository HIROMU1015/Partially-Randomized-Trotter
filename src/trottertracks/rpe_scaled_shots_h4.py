"""H4 adaptive boundaries for the common scaled-shot selector.

The selection loop is :func:`rpe_scaled_shots.run`. This module keeps only the
historical H4 differences: its settings and the boundary walk that adds one
distinct vector beyond a resolved edge of the fixed grid.
"""
from fractions import Fraction

# Historical imports of the shared helpers remain valid.
from .rpe_scaled_shots import (  # noqa: F401
    DEFAULT, EPSILON, GRID_COMPLETE_STOPS, RULE, allocation_menu, base_shots, dyadic_count,
    horizon_candidates, paper_counts, projection_id, run, scope_coverage)


def settings(value=None):
    supplied = {} if value is None else value
    if not isinstance(supplied, dict) or set(supplied) - (set(DEFAULT) | {'adaptive_boundaries'}):
        raise ValueError('Expected M, grid, compare_paper and/or adaptive_boundaries')
    if type(supplied.get('adaptive_boundaries', False)) is not bool:
        raise ValueError('adaptive_boundaries must be a boolean')
    result = dict(DEFAULT, **supplied)
    horizon, grid = result['M'], result['grid']
    if (not isinstance(horizon, list) or not horizon
            or any(type(m) is not int or m < 0 for m in horizon)):
        raise ValueError('M must list nonnegative maximum round indices')
    if (not isinstance(grid, dict) or set(grid) != {'min_k', 'max_k', 'divisor'}
            or any(type(v) is not int for v in grid.values())
            or grid['min_k'] > grid['max_k'] or grid['divisor'] < 1):
        raise ValueError('grid requires integer min_k <= max_k and positive divisor')
    if type(result['compare_paper']) is not bool:
        raise ValueError('compare_paper must be a boolean')
    normalized = dict(M=sorted(set(horizon)), grid=dict(grid), compare_paper=result['compare_paper'])
    if supplied.get('adaptive_boundaries'):
        normalized['adaptive_boundaries'] = True
    return normalized


class BoundaryWalk:
    """Walk beyond the fixed grid one distinct vector at a time.

    Only returned PASS/FAIL results move a boundary. A lower step needs the
    configuration's prices for its cost floor; an upper step also needs a
    feasible priced incumbent of the same horizon and price policy.
    """
    # Waiting at an edge leaves the configuration's minimum unresolved.
    WAITS = ('BOUNDARY_PRICE_PENDING', 'BOUNDARY_INCUMBENT_PENDING')

    def __init__(self, policy, groups, best_for, add_allocation):
        self.policy, self.groups = policy, groups
        self.best_for, self.add_allocation = best_for, add_allocation
        self.incumbents = {}

    @staticmethod
    def comparison_key(group):
        candidate = group['candidate']
        return candidate['M'], (candidate.get('price_quote') or {}).get('policy')

    def refresh(self):
        updated = {}
        for group in self.groups.values():
            best = self.best_for(group, True)
            if best is None:
                continue
            key = self.comparison_key(group)
            updated[key] = min(best['cost'], updated.get(key, best['cost']))
        if updated != self.incumbents:
            for group in self.groups.values():
                key = self.comparison_key(group)
                if updated.get(key) != self.incumbents.get(key):
                    group.pop('pending_cache', None)
            self.incumbents = updated

    def prune_upper(self, group, row):
        """An extension above the fixed grid stops at the comparable incumbent."""
        if (row['smallest_grid_k'] > self.policy['grid']['max_k'] and row['cost'] is not None
                and (incumbent := self.incumbents.get(self.comparison_key(group))) is not None
                and row['cost'] >= incumbent):
            row.update(status='COST_PRUNED', reason='ADAPTIVE_UPPER_INCUMBENT_COST_LIMIT')
            return True
        return False

    def next_rows(self, group):
        while extensions := self.extend(group):
            # A previous invocation may already own the exact vector.
            if extensions[0]['status'] == 'PENDING':
                return extensions
        return []

    def extend(self, group):
        """Add at most one unknown vector after resolving the current boundary."""
        from . import rpe_method_optimizer as O
        c = group['candidate']
        if c.get('technical_recovery_only'):
            return []
        grid = sorted((r for r in group['rows'] if r['smallest_grid_k'] is not None),
                      key=lambda r: r['smallest_grid_k'])
        if not grid or not group['ready']:
            return []
        group.pop('boundary_status', None)
        first, last = grid[0], grid[-1]
        passed = [row for row in grid if row['status'] == O.PASS]
        direction = group.get('boundary_direction')
        if passed and passed[0] is first and direction != 1:
            boundary, direction = first, -1
        elif not passed and all(row['status'] == O.FAIL for row in grid) and direction != -1:
            boundary, direction = last, 1
        else:
            return []
        if group['prices'] is None:
            group['boundary_status'] = 'BOUNDARY_PRICE_PENDING'
            return []
        if direction == -1 and min(boundary['vector']) == max(boundary['vector']) == 1:
            group['boundary_status'] = 'ALL_AXES_ONE_SHOT'
            return []
        # An upper step compares only to a feasible, priced allocation of
        # this method at the same horizon and under the same price policy.
        incumbent = self.incumbents.get(self.comparison_key(group))
        if direction == 1 and incumbent is None:
            group['boundary_status'] = 'BOUNDARY_INCUMBENT_PENDING'
            return []
        if direction == -1 and incumbent is not None and sum(group['prices']) >= incumbent:
            group['boundary_status'] = 'LOWER_COST_FLOOR'
            return []
        bases = base_shots(c['M'])
        divisor = self.policy['grid']['divisor']
        vectors = {r['vector'] for r in grid}
        k = boundary['smallest_grid_k'] + direction
        while True:
            counts = [dyadic_count(b, k, divisor) for b in bases]
            vector = tuple(n for n in counts for _ in O.AXES)
            if vector not in vectors:
                break
            k += direction
        cost = O.cost(vector, group['prices'])
        if direction == 1 and cost >= incumbent or direction == -1 and cost >= boundary['cost']:
            group['boundary_status'] = 'BOUNDARY_COST_LIMIT'
            return []
        group['boundary_direction'] = direction
        alias = dict(kind='GRID', k=k, divisor=divisor, value=f'2^({Fraction(k, divisor)})')
        existing = next((r for r in group['rows'] if r['vector'] == vector), None)
        if existing is not None:
            existing['aliases'].append(alias)
            existing['smallest_grid_k'] = k
            return [existing]
        return [self.add_allocation(group, vector, [alias])]
