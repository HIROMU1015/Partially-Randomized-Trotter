"""Optional, reversible PR-DF price screen for one fixed PLAN and price snapshot.

Use only the PLAN's own cases, accepted outcomes and current price revisions
(same scientific inputs, compiler and policy). Rebuild on price/leader changes
and reconsider the full frontier. Never publish these estimates as revisions,
MSE outcomes or certified exclusions. No transfer layer is enabled by default.

For a wave, construct KappaPriceScreen(plan, adaptive.search_cases, rows,
revisions.current, layers=..., model_layers=...). Pass it as price_screen to
adaptive.advance and scaled_shots.run. Read screen.deferred for spans and
allocation["price_estimate"] for skipped grid work. Rebuild with newly mapped
cases before applying new evidence. Use finalists() for final confirmation,
without reopening the grid. A model-priced leader still needs direct P4.
Take one snapshot before a wave, and incorporate new P4 at the next boundary.
A changed snapshot requires the original rows, never the projected rows.
fixed_model takes the result of rpe_phase1_model.load_model, never a forecast.
"""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from fractions import Fraction

from .rpe_df_closure_screening import confirmation_rounds
from .rpe_hchain_mapper import family_key
from .rpe_hchain_price_wave import PASS, shot_weights
from .rpe_hchain_schedule import FORMULAS
from .rpe_price_policy import cost_interval, fraction, model_interval
from .rpe_scaled_shots import TERMINAL_MSE_PRUNED, allocation_menu, independent_kappa_grid, settings

R_FACTOR = Fraction(99, 100)


def _interval(record):
    """Use already widened intervals, never a point quote or a prior estimate."""
    if record.get('state') not in ('ADMITTED', 'SHADOW') or record.get('hi') is None:
        return None
    basis = record.get('basis', {})
    lo, hi = fraction(record['lo']), fraction(record['hi'])
    if not 0 <= lo <= hi:
        return None
    if record['stage'] == 'P4' and basis.get('paths', 0) >= 8:
        return lo, hi
    if (record['stage'] in ('P2', 'P3') and basis.get('delta') is not None
            and record.get('point') is not None and (basis.get('validated_q') or basis.get('outside_r'))
            and (lo, hi) == model_interval(record['point'], basis['delta'])):
        return lo, hi
    return None


def _key(case, cell, axis):
    return (family_key(case), cell['system'], cell['method'], cell['m'],
            fraction(cell['actual_step']), cell['q'], axis)


class KappaPriceScreen:
    """Layer keys are (system, formula, prefix, K). A model needs separate
    permission for cross-R use. Its native interval alone does not imply that
    the same model has been validated at another R.
    """

    def __init__(self, plan, cases, rows, current, *, layers=(), model_layers=(), fixed_model=None):
        self.system = plan['scope']['system']
        self.binding = plan['binding']
        self.compiler = plan.get('compiler')
        self.price_policy = plan.get('price_policy')
        self.horizon = plan['scope']['M']
        self.shots = settings(plan['scope']['scaled_shots'])
        self.layers = frozenset(layers)
        self.model_layers = frozenset(model_layers)
        if not self.model_layers <= self.layers:
            raise ValueError('Model transfer requires an enabled R layer')
        if isinstance(cases, dict):
            cases = cases.values()
        self.cases = {c['id']: self._explicit(c) for c in cases if c['method'] == 'PR_DF'
                      and len(c['rounds']) == c.get('M', self.horizon) + 1
                      and all(r['system'] == self.system for r in c['rounds'])}
        self.intervals = {}
        self.models = set()
        self.outside_r = set()
        self.blocked = set()
        self.leaders = {}
        self._winning_shots = {}
        self._menus = {}
        self.deferred = {}
        self._point_prices = {}
        valid = {}
        if self.price_policy:
            from .rpe_price_policy import PricePolicy
            policy = PricePolicy(**self.price_policy)
        for key, record in current.items():
            if self.price_policy and (record.get('root_policy', record.get('policy')) != policy.sha256
                                      or record.get('mode') != policy.revision_mode):
                self.blocked.add(key)
                continue
            if (record.get('physical_id', key[0]), record.get('axis', key[1])) != key:
                raise ValueError('Mismatched physical price identity')
            bounds = _interval(record)
            if bounds is None:
                if record['stage'] != 'P1':
                    self.blocked.add(key)
                continue
            if fixed_model is not None:
                valid[key] = record
            self.intervals[key] = bounds
            if record['stage'] != 'P4':
                self.models.add(key)
                if record.get('basis', {}).get('outside_r'):
                    self.outside_r.add(key)
        if fixed_model is not None:
            from .rpe_phase1_model import estimates
            estimates_by_axis, sources = estimates(self.cases, valid, fixed_model)
            for key, bounds in estimates_by_axis.items():
                if key[0] in sources and key not in self.intervals and key not in self.blocked:
                    self.intervals[key] = bounds
                    self.models.add(key)

        for row in rows:
            case = self.cases.get(row['configuration_id'])
            if (not case or row.get('execution_hold') or row.get('technical_recovery_only')
                    or confirmation_rounds(case['M'], row.get('signal_closure') or {},
                                           row.get('closure_screening_rounds') or {})):
                continue
            for a in row.get('allocations', ()):
                if (a['status'] != PASS or a.get('smallest_grid_k') is None
                        or a.get('conflicting_results') or not any(a['N_X'] + a['N_Y'])):
                    continue
                weights = list(shot_weights(case, a))
                _, upper = cost_interval(weights, self.intervals)
                if upper is None:
                    continue
                provisional = any(n and key in self.models for key, n in weights)
                rank = upper, provisional, case['id']
                group = self.leader_key(case)
                shots = (tuple(a['N_X']), tuple(a['N_Y']))
                if group not in self.leaders or (rank, shots) < (self.leaders[group], self._winning_shots[group]):
                    self.leaders[group] = rank
                    self._winning_shots[group] = shots

        # Index only original intervals. The same physical round can occur at
        # many logical points. A carried lower bound never enters this index.
        prices = defaultdict(dict)
        for case in self.cases.values():
            if not self._eligible(case):
                continue
            for cell in case['rounds']:
                r = cell['R_outer']
                if r <= FORMULAS[case['formula']]:
                    continue
                for axis in 'XY':
                    key = cell['id'], axis
                    if key in self.intervals or key in self.blocked:
                        prices[_key(case, cell, axis)][r] = key
        self._index = {key: (sorted(values), values) for key, values in prices.items()}

    @staticmethod
    def leader_key(case):
        return case.get('M')

    def _explicit(self, case):
        return case if 'M' in case else dict(case, M=self.horizon)

    def check_plan(self, plan):
        scope = plan['scope']
        if (plan['binding'] != self.binding or plan.get('compiler') != self.compiler
                or plan.get('price_policy') != self.price_policy or scope['system'] != self.system
                or scope['M'] != self.horizon or settings(scope['scaled_shots']) != self.shots):
            raise ValueError('Price screen belongs to another PLAN')

    def _layer(self, case):
        return self.system, case['formula'], case['prefix'], case['K']

    def _eligible(self, case):
        return (case['method'] == 'PR_DF' and self.leader_key(case) in self.leaders
                and self._layer(case) in self.layers and case['formula'] in FORMULAS
                and len(case['rounds']) == case['M'] + 1
                and all(c['system'] == self.system and c['method'] == 'PR'
                        and c['formula'] == case['formula'] and c['prefix'] == case['prefix']
                        and c['K'] == case['K'] and c['m'] == i
                        for i, c in enumerate(case['rounds'])))

    def _lower(self, case, cell, axis, end):
        """end is the right physical round or None for an upward extension."""
        key = cell['id'], axis
        r = cell['R_outer']
        if key in self.blocked:
            return 0
        if end is not None:
            if _key(case, cell, axis) != _key(case, end, axis) or end['R_outer'] < r:
                return 0
            if end['id'] == cell['id'] and key in self.intervals:
                own = self.intervals[key][0]
                if key not in self.outside_r or self._layer(case) not in self.model_layers:
                    return own
                # For a point with the fallback width, also use the nearest
                # strictly smaller R. Never propagate an already carried lower.
                grid, by_r = self._index.get(_key(case, cell, axis), ([], {}))
                j = bisect_left(grid, r) - 1
                if j < 0 or by_r[grid[j]] in self.blocked:
                    return own
                return max(own, R_FACTOR * self.intervals[by_r[grid[j]]][0])
        if r <= FORMULAS[case['formula']]:
            return 0
        grid, by_r = self._index.get(_key(case, cell, axis), ([], {}))
        i = bisect_right(grid, r) - 1
        if i < 0:
            return 0
        ref = by_r[grid[i]]
        if ((grid[i] == r and ref != key) or ref in self.blocked
                or ref in self.models and self._layer(case) not in self.model_layers):
            return 0
        lower = R_FACTOR * self.intervals[ref][0]
        # A cheaper observed point inside a span must veto an optimistic
        # transfer. Never compound the 1% allowance over multiple R steps.
        stop = len(grid) if end is None else bisect_right(grid, end['R_outer'])
        for j in range(i + 1, stop):
            other = by_r[grid[j]]
            if other in self.blocked:
                return 0
            lower = min(lower, R_FACTOR * self.intervals[other][0])
        return lower

    def _prices(self, case, end):
        right = end['rounds'] if end else [None] * len(case['rounds'])
        return tuple(self._lower(case, cell, axis, last)
                     for cell, last in zip(case['rounds'], right, strict=True) for axis in 'XY')

    def _decision(self, case, vector, prices):
        upper, provisional, leader = self.leaders[self.leader_key(case)]
        lower = sum(n * price for n, price in zip(vector, prices, strict=True))
        if lower > upper:
            return dict(lower=str(lower), upper=str(upper), leader=leader,
                        model_upper=provisional, status='ESTIMATED_PRICE_DEFERRED')

    def allocation(self, cid, vector):
        """Return an exploratory deferral or None. Never change accepted work."""
        case = self.cases.get(cid)
        if case is None:
            return None
        if cid not in self._point_prices:
            self._point_prices[cid] = self._prices(case, case) if self._eligible(case) else None
        prices = self._point_prices[cid]
        if prices is not None:
            return self._decision(case, vector, prices)

    def finalists(self):
        """One strict-closure grid PASS per comparison group. Request only its missing P4.

        Absence means no finite incumbent. Rebuild after any new measurements
        before publishing a winner, since both U and the winner can change.
        """
        targets = {}
        for group, (upper, model, cid) in sorted(self.leaders.items()):
            nx, ny = self._winning_shots[group]
            weights = shot_weights(self.cases[cid], dict(N_X=nx, N_Y=ny))
            needs = sorted({key for key, n in weights if n and key in self.models})
            targets[group] = dict(configuration_id=cid, N_X=nx, N_Y=ny, upper=str(upper),
                              status='NEEDS_P4' if model else 'DIRECT_PASS', required_p4=needs)
        return targets

    def _grid(self, m):
        if m not in self._menus:
            # Ceil preserves the order of the multipliers on every axis.
            # Exclude comparison-only vectors from the optimisation grid.
            self._menus[m] = tuple(sorted(v for v, origins in allocation_menu(m, self.shots).items()
                                          if any(a['kind'] == 'GRID' for a in origins)))
        return self._menus[m]

    def _exploratory_row(self, row):
        """Use the same U for historical points and newly deferred work.

        A deferred point remains an endpoint but cannot initiate a bisection
        or extension. This is a search convention, not a bound on neighbours.
        No saved cost cutoff is trusted across a revision: reprice the first
        vector not ruled out by MSE, including unreported higher grid points.
        """
        cid = row['configuration_id']
        case = self.cases.get(cid)
        verdict = row.get('minimum_status')
        projected = row.get('determination_kappa', {}).get('status')
        if (not case or not self._eligible(case) or self.shots.get('adaptive_bounds')
                or self.shots.get('adaptive_boundaries') or row.get('execution_hold')
                or row.get('technical_recovery_only') or (row.get('adaptive_shots') or {}).get('wait')
                or projected not in (None, 'PROVISIONAL_FEASIBLE', 'PROVISIONAL_INCONCLUSIVE')
                or (not projected and (row.get('unresolved_competitors') or verdict not in (
                    'METHOD_COST_DOMINATED_CONFIGURATION_UNRESOLVED', 'GRID_MINIMUM_CONFIRMED',
                    'PROVISIONAL_GRID_MINIMUM', 'ESTIMATED_PRICE_DEFERRED')))):
            return row
        grid = self._grid(case['M'])
        failed, held, rest = set(), [], []
        for a in row.get('allocations', ()):
            if a.get('smallest_grid_k') is None:
                continue
            status = a['status']
            if a.get('conflicting_results') or status not in (
                    TERMINAL_MSE_PRUNED, 'COST_PRUNED', PASS, 'INCONCLUSIVE', 'ESTIMATED_PRICE_DEFERRED'):
                return row
            if status == 'ESTIMATED_PRICE_DEFERRED':
                held.append(a)
            else:
                rest.append(a)
            if status == TERMINAL_MSE_PRUNED:
                failed.add(tuple(a['vector']) if 'vector' in a else
                           tuple(n for pair in zip(a['N_X'], a['N_Y'], strict=True) for n in pair))
        if (not held and not rest) or (not held and self.leaders[self.leader_key(case)][2] == cid):
            return row
        if held and rest and not independent_kappa_grid(rest):
            return row
        first = next((v for v in grid if v not in failed), None)
        if first is not None and (decision := self.allocation(cid, first)):
            return dict(row, determination_kappa=dict(status='PRICE_RULE_DEFERRED',
                        closure_screening_cost=None, price_estimate=decision))
        if not held or any(not self.allocation(cid, a['vector']) for a in held):
            return row
        # An actual affordable PASS still leads an ordinary refinement.
        cost = (row.get('best') or {}).get('cost')
        if cost is None:
            return row
        return dict(row, determination_kappa=dict(status='PROVISIONAL_FEASIBLE', closure_screening_cost=cost))

    def exploratory_results(self, results):
        # Only the next exploratory proposal sees this temporary projection.
        method = results.get('PR_DF', {})
        rows = [self._exploratory_row(r) for r in method.get('by_configuration', ())]
        return dict(results, PR_DF=dict(method, by_configuration=rows))

    def _floor(self, horizon):
        if self.shots.get('adaptive_bounds') or self.shots.get('adaptive_boundaries'):
            return (1,) * (2 * (horizon + 1))
        # Reference comparisons can still be required at the unit multiplier.
        # Paper counts are always at least the unit counts.
        from .rpe_scaled_shots import base_shots
        unit = tuple(n for n in base_shots(horizon) for _ in 'XY')
        return min(self._grid(horizon)[0], unit)

    def defer_span(self, case, ordered):
        """Check a whole bracket, never infer a bracket from its midpoint."""
        case = self._explicit(case)
        if not self._eligible(case):
            return False
        k = fraction(case['kappa'])
        index = bisect_left(ordered, k, key=lambda c: fraction(c['kappa']))
        if index == 0:
            return False
        left = self._explicit(ordered[index - 1])
        right = self._explicit(ordered[index]) if index < len(ordered) else None
        if any(family_key(c) != family_key(case) or not self._eligible(c) for c in (left, right) if c):
            return False
        floor = self._floor(case['M'])
        decision = self._decision(case, floor, self._prices(left, right))
        if not decision or not self._decision(case, floor, self._prices(case, case)):
            # Make the emitted point available for partial grid screening.
            # Never promote an estimate to the reference-price index.
            self.cases.setdefault(case['id'], case)
            return False
        self.deferred[case['id']] = dict(decision, kappa=str(k), lo=str(fraction(left['kappa'])),
            hi=str(fraction(right['kappa'])) if right else None, kind='INTERVAL' if right else 'UPPER_EXTENSION')
        return True
