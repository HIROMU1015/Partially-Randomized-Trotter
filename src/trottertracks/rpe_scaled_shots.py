"""Finite whole-allocation search on a run-defined RPE multiplier grid."""
from collections import Counter, deque
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction
from hashlib import sha256
from heapq import heapify, heappop, heappush, nsmallest
from itertools import chain, count, islice
import json
from threading import get_ident
from time import monotonic, time

RULE = 'RPE_SCALED_SHOTS_V1'
PROGRESSIVE_K_STRIDE = 2
GRID_COMPLETE_STOPS = frozenset({
    'SCALED_SHOT_GRID_COMPLETE', 'EXPLORATORY_GRID_COMPLETE', 'EXPLORATORY_GRID_COMPLETE_WITH_PRICE_DEFERRALS',
    'SCALED_SHOT_GRID_COMPLETE_WITH_INCONCLUSIVE', 'EXPLORATORY_GRID_COMPLETE_WITH_INCONCLUSIVE',
})
EPSILON = '0.00159360010199040'
DEFAULT = dict(M=[11, 12, 13], grid=dict(min_k=-12, max_k=16, divisor=4), compare_paper=True)
TERMINAL_MSE_PRUNED = 'MODEL_BOUND_EXCEEDS_ADOPTED_THRESHOLD'


def own_grid_prune_reason(k, cost, feasible_k, best):
    if feasible_k is not None and k > feasible_k:
        return 'OWN_GRID_PASS_DOMINATES_INTEGER_COUNTS'
    if best is not None and (cost, k) >= (best['cost'], best['smallest_grid_k']):
        return 'OWN_GRID_PASS_COST_OR_TIE'
    return None


def exploratory_verdict(best, feasible, blockers, waiting):
    if best is not None:
        return 'PROVISIONAL_EVALUATED_MINIMUM' if blockers else 'PROVISIONAL_GRID_MINIMUM'
    if feasible is not None:
        return 'MSE_PASS_COST_UNAVAILABLE'
    return 'NO_CONFIRMED_GRID_POINT' if blockers or waiting else 'NO_GRID_POINT_MEETS_LIMIT'


def exploratory_order(winners):
    """Order feasible exploratory grid winners and mark all ties at each horizon."""
    by_horizon = {}
    order = []
    for cost, horizon, cid in sorted(winners):
        lead = by_horizon.setdefault(horizon, cost)
        order.append(dict(configuration_id=cid, M=horizon, cost=cost, leads_horizon=cost == lead))
    return order


def settings(value=None):
    supplied = {} if value is None else value
    if isinstance(supplied,dict) and 'adaptive_boundaries' in supplied:
        from .rpe_scaled_shots_h4 import settings as historical_settings
        return historical_settings(supplied)
    options = {'adaptive_bounds', 'balance_horizon_q3'}
    if not isinstance(supplied, dict) or set(supplied) - (set(DEFAULT) | options):
        raise ValueError('Expected M, grid, compare_paper, adaptive_bounds or balance_horizon_q3')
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
    policy = dict(M=sorted(set(horizon)), grid=dict(grid), compare_paper=result['compare_paper'])
    for option in ('adaptive_bounds', 'balance_horizon_q3'):
        if option in supplied:
            if type(supplied[option]) is not bool:
                raise ValueError(f'{option} must be a boolean')
            policy[option] = supplied[option]
    return policy


def base_shots(M):
    return [11 + 4 * (M - m) for m in range(M + 1)]


def dyadic_count(b, k, divisor):
    """Return ceil(b * 2**(k/divisor)) using only integer comparisons."""
    power = b ** divisor
    if k < 0:
        denominator = 1 << -k
        target = (power + denominator - 1) // denominator
    else:
        target = power << k
    lo, hi = 1, 1 << ((target.bit_length() + divisor - 1) // divisor)
    while lo < hi:
        n = (lo + hi) // 2
        if n ** divisor >= target:
            hi = n
        else:
            lo = n + 1
    return lo


def first_k_with_terminal_shots(minimum, start, divisor):
    """The first exponent at or above start that can reach the shot floor."""
    base = base_shots(0)[0]
    if dyadic_count(base, start, divisor) >= minimum:
        return start
    low, step = start, 1
    while dyadic_count(base, start + step, divisor) < minimum:
        low = start + step
        step *= 2
    high = start + step
    while low + 1 < high:
        mid = (low + high) // 2
        if dyadic_count(base, mid, divisor) >= minimum:
            high = mid
        else:
            low = mid
    return high


def fixed_grid_start(candidate, policy):
    """Order history checks by the first grid point the known floor permits."""
    grid = policy['grid']
    start, end, divisor = grid['min_k'], grid['max_k'], grid['divisor']
    minimum = candidate.get('terminal_shot_minimum', 1)
    if minimum <= 1:
        return start, candidate['M']
    if dyadic_count(base_shots(0)[0], end, divisor) < minimum:
        return float('inf'), candidate['M']
    return first_k_with_terminal_shots(minimum, start, divisor), candidate['M']


def paper_counts(bases, kappa):
    """Certify each ceiling using enclosing Decimal bounds for exp(2/kappa)."""
    if kappa <= 0:
        raise ValueError('Paper comparison requires positive absolute kappa')
    argument = Fraction(2) / kappa
    precision = 32
    while True:
        with localcontext() as ctx:
            ctx.prec = precision
            ctx.rounding = ROUND_FLOOR
            lo = (Decimal(argument.numerator) / Decimal(argument.denominator)).exp().next_minus()
            low = [int((lo * b).to_integral_value(rounding=ROUND_CEILING)) for b in bases]
            ctx.rounding = ROUND_CEILING
            hi = (Decimal(argument.numerator) / Decimal(argument.denominator)).exp().next_plus()
            high = [int((hi * b).to_integral_value(rounding=ROUND_CEILING)) for b in bases]
        if low == high:
            return low
        precision *= 2


def allocation_menu(M, policy, *, kappa=None):
    """A unique interleaved vector, with every generating multiplier retained."""
    menu = {}
    base = base_shots(M)

    def add(shots, alias):
        vector = tuple(n for n in shots for _ in ('X', 'Y'))
        menu.setdefault(vector, []).append(alias)

    grid = policy['grid']
    for k in range(grid['min_k'], grid['max_k'] + 1):
        divisor = grid['divisor']
        exponent = Fraction(k, divisor)
        add([dyadic_count(b, k, divisor) for b in base],
            dict(kind='GRID', k=k, divisor=divisor, value=f'2^({exponent})'))
    add(base, dict(kind='UNIT_REFERENCE', value='1'))
    if policy['compare_paper'] and kappa is not None:
        kappa = Fraction(kappa)
        add(paper_counts(base, kappa),
            dict(kind='PAPER_REFERENCE', kappa=str(kappa), value=f'exp(2/({kappa}))'))
    return menu


def projection_id(configuration_id, source_M, M):
    identity = json.dumps([RULE, 'PREFIX', configuration_id, source_M, M], separators=(',', ':'))
    return sha256(identity.encode()).hexdigest()


def _classification(answer, threshold):
    from . import rpe_method_optimizer as O
    status = answer.get('status')
    lo, up = answer.get('MSE_lower'), answer.get('MSE_upper')
    if status in (O.PASS, O.FAIL, 'INCONCLUSIVE') and lo is not None and up is not None and 0 <= lo <= up:
        return O.PASS if up <= threshold else O.FAIL if lo > threshold else 'INCONCLUSIVE'
    if (status in ('NO_ROUTE', 'HOST_ELIGIBILITY_HOLD', 'STALE_JOB', 'TECHNICAL_HOLD') or
            answer.get('failure_kind') in ('PRE_API_SCOPE_REJECTION', 'WORKER_INTERRUPTED')):
        return 'TECHNICAL_HOLD'
    return 'IN_PROGRESS' if status == 'IN_PROGRESS' else 'UNKNOWN'


def scope_coverage(method_scope, horizons, rows):
    """Match the declared finite design axes before claiming scope exhaustion."""
    from itertools import islice, product
    from math import prod
    from .rpe_scope_map import scope_axes, coordinate, row_coordinates

    scope = method_scope or {}
    axes = scope_axes(scope, horizons)

    seen = set()
    for row in rows:
        if not row['configuration_id'] or row.get('technical_recovery_only'):
            continue
        seen.add(coordinate(axes, row_coordinates(row)))
    values = list(axes.values())
    requested = prod(map(len, values))
    represented = sum(all(v in grid for v, grid in zip(key, values)) for key in seen)
    missing = requested - represented
    sample = (islice((row for row in product(*values) if row not in seen), 32) if missing else ())
    return dict(axes=list(axes), absolute_kappa_bounds=scope.get('absolute_kappa_bounds'),
                requested=requested, represented=represented, missing_count=missing,
                missing_sample=[dict(zip(axes, row)) for row in sample])


def indexed_holds(held):
    from .rpe_method_optimizer import interleave
    result = {}
    for h in held:
        key = (h['configuration_id'], interleave(h['N_X'], h['N_Y']))
        # One unresolved owner is enough to block another invocation of this vector.
        if key not in result or not h.get('technical_recovery'):
            result[key] = h
    return result


def recovery_heads(group, ordinary, limit, free, order, *, progressive=False):
    """Offer exact interrupted allocations through the same per-series window."""
    recovery = [row for row in group.get('recovery_rows', ()) if row['status'] == 'PENDING']
    if not recovery:
        return ordinary
    # All rows have passed scientific pruning. Keep both ordinary and
    # recovery candidates in the staged order when that policy is active.
    candidates = {row['vector']: row for row in [*ordinary, *sorted(recovery, key=order)]}
    if progressive:
        return sorted(candidates.values(), key=order)[:limit]
    targets = {row['vector'] for row in recovery}
    return sorted(candidates.values(), key=lambda row: (
        not (free and free(row)), row['vector'] not in targets))[:limit]


def scaled_reservation_order(row, order, *, progressive):
    recovery = ('recovery_job_id' not in row, row['smallest_grid_k'] is None)
    return (*order, *recovery) if progressive else (*recovery, *order)


def progressive_grid_heads(grid, limit, policy, *, has_incumbent):
    """Prefer dense small allocations, then probe every second distinct grid step.

    The unit allocation is the dense/sparse boundary. Keep skipped vectors
    pending. After finding a comparable PASS, or exhausting the forward probes,
    finish any remaining lower-cost points without inferring their MSE.

    The first row is the series head. A lookahead limit appends the rows this
    order would reach next if each earlier row failed. They are only unpruned
    pending rows of this series; pruning and every decision stay with the head.
    """
    ordered = sorted(grid, key=lambda row: row['smallest_grid_k'])
    light = [row for row in ordered if row['smallest_grid_k'] <= 0]
    sparse = ordered[len(light):]
    if not has_incumbent:
        first = max(0, policy['grid']['min_k'])
        probe = [any(alias['kind'] == 'GRID' and (alias['k'] - first) % PROGRESSIVE_K_STRIDE == 0
                     for alias in row['aliases']) for row in sparse]
        sparse = ([row for row, p in zip(sparse, probe) if p]
                  + [row for row, p in zip(sparse, probe) if not p])
    return (light + sparse)[:limit]


def quarantine_conflict(check, key, row, answer, known, knowledge):
    conflicts = check(row, answer)
    if not conflicts:
        return False
    row.update(status='TECHNICAL_HOLD', reason='CONFLICTING_Q3_RESULTS', conflicting_results=conflicts,
               MSE_lower=None, MSE_upper=None)
    known.pop(key, None)
    knowledge.pop(key, None)
    return True


def reconcile_late_results(check, held, registered, known, knowledge, groups):
    if not check:
        return False
    changed = False
    for key in held:
        if key in known and key in registered:
            _, row = registered[key]
            if quarantine_conflict(check, key, row, known[key], known, knowledge):
                changed = True
    if changed:
        # A withdrawn incumbent may have pruned other vectors before the late receipt.
        for group in groups.values():
            group.pop('pending_cache', None)
            for row in group['rows']:
                if row['status'] == 'COST_PRUNED':
                    row.update(status='PENDING', reason=None)
                    row.pop('method_cost_cutoff', None)
    return changed


def recovery_report(held, result, exclusions, executor=None):
    """Account for each original attempt even when no group was registered."""
    from . import rpe_method_optimizer as O
    if not held:
        return []
    by_id = {g['configuration_id']: g for g in result.get('by_configuration') or ()}
    protected = indexed_holds(held)
    excluded = {r['configuration_id']:r['reason'] for r in exclusions}
    waiting = {(r['configuration_id'], r.get('job_id')):r for r in result.get('dispatch_wait', ())}
    records = []
    lookahead = {}
    from .rpe_scaled_shots_h4 import BoundaryWalk
    for h in held:
        cid = h['configuration_id']
        group = by_id.get(cid, {})
        vector = O.interleave(h['N_X'], h['N_Y'])
        row = next((r for r in group.get('allocations', ()) if tuple(r['vector']) == vector), {})
        status = row.get('status')
        reason = row.get('reason')
        if (not row and group and group.get('adaptive_boundary_status') not in BoundaryWalk.WAITS
                and 'adaptive_boundary_status' in group and BoundaryWalk.lookahead_origin(h, lookahead)):
            # An early lower step that the priced boundary walk did not reach
            # is not a candidate allocation. Its attempt is never adopted.
            records.append(dict(job_id=h['job_id'], configuration_id=cid, N_X=h['N_X'], N_Y=h['N_Y'],
                                status='NOT_SELECTED', reason='BOUNDARY_LOOKAHEAD_NOT_EXTENDED',
                                current_job_id=None))
            continue
        if row.get('conflicting_results'):
            records.append(dict(job_id=h['job_id'], configuration_id=cid, N_X=h['N_X'], N_Y=h['N_Y'],
                                status='TECHNICAL_HOLD', reason=row['reason'], current_job_id=None,
                                conflicting_results=row['conflicting_results']))
            continue
        job_id = None
        queue_state = None
        if executor is not None and getattr(executor,'store',None) is not None and (group or executor.route(cid)):
            proposal = dict(configuration_id=cid, vector=vector)
            job_id = executor.job_dir(proposal).name
            current = executor.store.row(job_id)
            if current and current['request'].get('configuration_id') == cid and all(
                    current['request'].get(key) == h[key] for key in ('N_X','N_Y')):
                queue_state = current['state']
                # Retirement of an unstarted queue reservation is not itself
                # the scientific decision. Preserve the selector's reason.
                if queue_state != 'CANCELLED' or status not in (O.PASS, O.FAIL, 'INCONCLUSIVE', 'COST_PRUNED', 'TECHNICAL_HOLD'):
                    status, reason = queue_state, (current.get('detail') or {}).get('reason')
                    if queue_state == 'CANCELLED':
                        reason = (current.get('detail') or {}).get('cancellation', {}).get('reason') or reason
            elif (wait := waiting.get((cid,job_id))):
                status, reason = 'DISPATCH_PENDING', wait.get('reason')
            else:
                job_id = None
        if not job_id and status not in (O.PASS, O.FAIL, 'INCONCLUSIVE', 'COST_PRUNED'):
            if cid in excluded and not group:
                reason = excluded[cid]
                if reason.startswith('RECOVERY_INPUTS_UNAVAILABLE'):
                    status = 'PREPARATION_WAIT'
                elif reason in ('ADAPTIVE_KAPPA_NOT_SELECTED','MISSING_ABSOLUTE_KAPPA_FOR_SCOPE_CHECK'):
                    status = 'SCOPE_WAIT'
                else:
                    status = 'SCOPE_EXCLUDED'
            elif not (owner := protected[cid,vector]).get('technical_recovery'):
                status, reason = 'HELD', owner.get('recovery_blocker') or owner.get('reason')
            elif not group:
                status, reason = 'SCOPE_WAIT', 'CONFIGURATION_NOT_REGISTERED_IN_CURRENT_SCOPE'
            elif group.get('minimum_status') == 'OUTSIDE_QUALIFIED_EVALUATOR_DOMAIN':
                status = reason = 'OUTSIDE_QUALIFIED_EVALUATOR_DOMAIN'
            elif group.get('needs') and status in (None, 'INPUT_WAITING'):
                status, reason = 'PREPARATION_WAIT', group['needs']
            elif status in (None, 'PENDING'):
                status, reason = 'SELECTION_WAIT', result['stop_reason']
        record = dict(job_id=h['job_id'], configuration_id=cid, N_X=h['N_X'], N_Y=h['N_Y'],
                      status=status, reason=reason, current_job_id=job_id)
        if queue_state == 'CANCELLED':
            record['queue_state'] = queue_state
        if status == 'COST_PRUNED' and 'method_cost_cutoff' in row:
            record['method_cost_cutoff'] = row['method_cost_cutoff']
        records.append(record)
    return records


METHOD_COST_LIMIT = 'METHOD_INCUMBENT_COST_LIMIT'


class MethodCostCutoff:
    """Compare comparable fixed prices within a horizon or against an adopted PASS.

    Exploratory model prices may change after validation. Adaptive PR families
    need their own minima to choose further kappa values, so neither uses this
    native cutoff. An explicit ceiling may be used for adaptive PR when the
    frontier receives the unresolved configuration's cost lower bound.
    """
    def __init__(self, name, search, adaptive, external_incumbent=None, on_method_cost_limit=None):
        schedule = (search.get('schedule_wide_by_method') or {}).get(name, {})
        is_pr = name.startswith('PR_')
        adaptive_kappa = is_pr and (search.get('adaptive_kappa') is True or schedule.get('adaptive_kappa') is True
                                    or schedule.get('adaptive_absolute_kappa') is True)
        fixed_prices = search.get('exploratory_cost') is not True
        self.native_enabled = (fixed_prices and search.get('prune_method_cost_dominated') is True
                               and not (is_pr and (adaptive or adaptive_kappa)))
        self.retain_adaptive_frontier = (fixed_prices
            and (external_incumbent or {}).get('retain_adaptive_frontier') is True)
        self.external_incumbent = external_incumbent if fixed_prices and (
            not adaptive_kappa or self.retain_adaptive_frontier) else None
        self.native_horizons = search.get('native_hchain_horizons') is True
        self.enabled = self.native_enabled or self.external_incumbent is not None
        self.shared_key = (name, None, None, 'SOURCE_BOUND_HCHAIN_PRICES')
        self.adaptive = adaptive
        self.limits = {}
        self.on_method_cost_limit = on_method_cost_limit
        self.dirty = True

    def invalidate(self):
        self.dirty = True

    def key(self, group):
        c = group['candidate']
        prices = c.get('prices')
        if (prices is None or len(prices) != 2 * (c['M'] + 1)
                or not all(type(p) in (int, Fraction) and p >= 0 for p in prices)):
            return None
        policy = (c.get('price_quote') or {}).get('policy')
        status = c.get('price_status')
        if (self.external_incumbent is not None and (c['method'], None, policy, status) == self.shared_key
                and (not self.native_horizons or c['M'] == self.external_incumbent['M'])):
            return self.shared_key
        if self.native_enabled:
            return c['method'], c['M'], policy, status

    def shared_limit(self, group):
        if self.external_incumbent is not None and self.key(group) == self.shared_key:
            return self.limits.get(self.shared_key)

    def refresh(self, groups, *, force=False):
        if not self.enabled or not (self.dirty or force):
            return
        self.dirty = False
        limits = ({self.shared_key: self.external_incumbent['cost']}
                  if self.external_incumbent is not None else {})
        from .rpe_method_optimizer import PASS
        for group in groups.values():
            if group['candidate'].get('closure_screening_rounds'):
                continue
            key = self.key(group)
            if key is None:
                continue
            cost = min((r['cost'] for r in group['rows']
                        if r['status'] == PASS and not r.get('conflicting_results')
                        and r['smallest_grid_k'] is not None and r['cost'] is not None),
                       default=None)
            if cost is not None:
                limits[key] = min(limits.get(key, cost), cost)
        if limits == self.limits:
            return
        previous, self.limits = self.limits, limits
        if (self.on_method_cost_limit is not None and self.external_incumbent is not None
                and previous.get(self.shared_key) != limits.get(self.shared_key)):
            self.on_method_cost_limit(self.shared_key[0], limits.get(self.shared_key))
        for group in groups.values():
            key = self.key(group)
            if previous.get(key) == limits.get(key):
                continue
            group.pop('pending_cache', None)
            for row in group['rows']:
                if row['status'] == 'COST_PRUNED' and row.get('reason') == METHOD_COST_LIMIT:
                    if self.dominates(group, row):
                        row['method_cost_cutoff'] = limits[key]
                    else:
                        row.update(status='PENDING', reason=None)
                        row.pop('method_cost_cutoff', None)

    def dominates(self, group, row):
        if not self.enabled or row['cost'] is None:
            return False
        key = self.key(group)
        if row['smallest_grid_k'] is None and not (
                key == self.shared_key and {a['kind'] for a in row.get('aliases', ())} == {'UNIT_REFERENCE'}):
            return False
        limit = self.limits.get(key)
        if limit is None or row['cost'] < limit:
            return False
        if self.adaptive and key != self.shared_key and sum(group['candidate']['prices']) < limit:
            # A PASS at the lower edge can open cheaper, as yet unregistered k.
            # Do not discard this decision point even if it cannot itself win.
            first = min(r['smallest_grid_k'] for r in group['rows']
                        if r['smallest_grid_k'] is not None)
            if row['smallest_grid_k'] == first:
                return False
        return True

    def prune(self, group, row):
        if self.dominates(group, row):
            row.update(status='COST_PRUNED', reason=METHOD_COST_LIMIT,
                       method_cost_cutoff=self.limits[self.key(group)])
            return True
        return False

    @staticmethod
    def is_pruned(row):
        return row['status'] == 'COST_PRUNED' and row.get('reason') == METHOD_COST_LIMIT

    def incomplete_configuration(self, group):
        return any(r['smallest_grid_k'] is not None and self.is_pruned(r) for r in group['rows'])


def incumbent_leverage_evidence(name, groups, cutoff, threshold):
    """A boost needs two adjacent, consistent failures near the MSE limit.

    The saved bounds are operational evidence, not a prediction of PASS.
    Pending comparable allocations still count as possible savings even if
    their own MSE evidence is insufficient for a boost.
    """
    from . import rpe_method_optimizer as O

    def failure_bounds(row):
        if row.get('status') != O.FAIL or row.get('conflicting_results'):
            return None
        try:
            lo,hi=(O.frac(row[k]) for k in ('MSE_lower','MSE_upper'))
        except (KeyError,TypeError,ValueError,ArithmeticError):
            return None
        return (lo,hi) if 0 < threshold < lo <= hi else None

    evidence = {}
    for group in groups.values():
        if group['candidate'].get('technical_recovery_only') or group['candidate'].get('closure_screening_rounds'):
            continue
        limit = cutoff.shared_limit(group)
        if limit is None:
            continue
        pending = group.get('pending_cache') or ()
        if not pending:
            continue
        previous = {}
        for row in group['rows']:
            bounds=failure_bounds(row)
            for a in row.get('aliases', ()):
                if a.get('kind') == 'GRID':
                    key=(a['divisor'], a['k'])
                    # Ambiguous duplicate grid evidence never supports promotion.
                    previous[key]=bounds if key not in previous else None
        for row in pending:
            if ('recovery_job_id' in row or row['status'] != 'PENDING'
                    or row.get('cost') is None or row['cost'] >= limit or row.get('smallest_grid_k') is None):
                continue
            fact = dict(method=name, limit=limit, mse_supported=False, mse_reason='NOT_SERIES_HEAD')
            if row is pending[0]:
                grid = min((a for a in row['aliases'] if a.get('kind') == 'GRID'),
                           key=lambda a: (a['k'], -a['divisor']), default=None)
                prior=previous.get((grid['divisor'],grid['k']-1)) if grid is not None else None
                older=previous.get((grid['divisor'],grid['k']-2)) if grid is not None else None
                fact['mse_reason']='MISSING_OR_CONFLICTING_PREVIOUS_FAILURE'
                if prior is not None:
                    lo,hi=prior
                    fact.update(previous_k=grid['k']-1, mse_ratio=float(hi/threshold),
                                mse_lower_ratio=float(lo/threshold))
                    if hi > Fraction(6,5)*threshold:
                        fact['mse_reason']='PREVIOUS_MSE_UPPER_TOO_FAR'
                    elif older is None:
                        fact['mse_reason']='MISSING_OR_CONFLICTING_TREND'
                    else:
                        fact.update(trend_from_k=grid['k']-2,trend_from_upper_ratio=float(older[1]/threshold))
                        if lo<older[0] and hi<older[1]:
                            fact.update(mse_supported=True,mse_reason='NEAR_AND_DECREASING')
                        else:
                            fact['mse_reason']='MSE_BOUNDS_NOT_DECREASING'
            evidence[row['configuration_id'], row['vector']] = fact
    return evidence


# Advisory progress in CONTROLLER_STATUS.json; no search decision reads it.
SEARCH_PROGRESS_SECONDS = 300.
PROGRESS_UNRESOLVED = frozenset({'PENDING', 'INPUT_WAITING', 'TECHNICAL_HOLD', 'IN_PROGRESS', 'UNKNOWN',
                                 'INCONCLUSIVE'})


def group_progress(group, best, dominated):
    """Classify one configuration's grid search for progress display only.

    ``settled``: no unresolved grid point can still undercut the cheapest PASS
    (the same competitor rule as the final summary), or every point is
    resolved. Points the method incumbent already dominates do not count.
    The other classes are ``input_waiting`` (inputs or prices pending),
    ``in_progress`` (some point resolved) and ``not_started``.
    """
    if group['candidate'].get('unsupported_horizon'):
        return 'outside_domain'
    started = blocked = False
    for row in group['rows']:
        status = row['status']
        if status not in ('PENDING', 'INPUT_WAITING'):
            started = True
        k = row['smallest_grid_k']
        if (status in PROGRESS_UNRESOLVED and k is not None and not dominated(group, row)
                and (best is None or row['cost'] is None or (row['cost'], k) < (best['cost'], best['smallest_grid_k']))):
            blocked = True
    if not blocked and not group.get('adaptive_wait'):
        return 'settled'
    if not group['ready']:
        return 'input_waiting'
    return 'in_progress' if started else 'not_started'


def independent_kappa_grid(allocations):
    """An entire κ grid settled by evidence independent of other candidates."""
    from .rpe_method_optimizer import PASS, FAIL

    points = [row for row in allocations if row.get('smallest_grid_k') is not None]
    return bool(points) and all(
        not row.get('conflicting_results') and (
            row['status'] in (PASS, FAIL, TERMINAL_MSE_PRUNED)
            or (row['status'] == 'COST_PRUNED' and row.get('reason') in (
                'OWN_GRID_PASS_COST_OR_TIE', 'OWN_GRID_PASS_DOMINATES_INTEGER_COUNTS')))
        for row in points)


class SelectionIOProfile:
    """In-memory timings for one selector thread, read only by diagnostics."""

    def __init__(self, prior_directories):
        self.thread_id = get_ident()
        self.prior_directories = prior_directories
        self.counters = Counter(dict.fromkeys((
            'owner_batches', 'owner_batch_allocations', 'owner_batch_seconds',
            'current_marker_checks', 'current_marker_seconds',
            'prior_owner_checks', 'prior_owner_calls', 'prior_owner_seconds',
            'prior_directory_visits', 'prior_directory_stats', 'prior_directory_stat_seconds',
            'prior_directory_verifications', 'current_directory_verifications'), 0))
        self.current = None
        self.completed_rounds = 0
        self.last = None
        self.longest = None
        self.slowest_prior = None

    def _round(self, now, current):
        started, baseline = current
        return dict(wall_seconds=round(max(0, now-started), 3),
                    **{key: round(value-baseline[key], 6) for key, value in self.counters.items()})

    def begin_round(self):
        now = monotonic()
        if self.current is not None:
            self.last = self._round(now, self.current)
            self.completed_rounds += 1
            if self.longest is None or self.last['wall_seconds'] > self.longest['wall_seconds']:
                self.longest = self.last
            if (self.slowest_prior is None
                    or self.last['prior_owner_seconds'] > self.slowest_prior['prior_owner_seconds']):
                self.slowest_prior = self.last
        self.current = now, self.counters.copy()

    def snapshot(self):
        current = self.current
        return dict(prior_directories=self.prior_directories, completed_rounds=self.completed_rounds,
                    last=self.last, longest=self.longest, slowest_prior=self.slowest_prior,
                    current=self._round(monotonic(), current) if current is not None else None,
                    totals={key: round(value, 6) for key, value in self.counters.items()})


def run(name, candidates, knowledge, backend, search, threshold, max_new, *, spent=0, free=None,
        science_approved=True, refresh_ready=None, submit_standby=None, held=(), flagged_stop=None,
        read_completed=None, after_drain=None, await_ready=None, method_scope=None,
        refresh_completions=None, pending_registration=None, answer_now=None, answer_accepted=None, await_dispatch=None,
        on_feasible=None, price_work_pending=None, retire_allocations=None, reconcile=None, external_incumbent=None,
        proposal_estimator=None, on_method_cost_limit=None, leverage_evidence_sink=None,
        rollover_requested=None, reservation_free=None, ready_wave_queued=None, on_boundary_result=None,
        small_point_admission=None, on_small_point_wait=None, input_registrations_pending=None,
        input_registration_scope=None, history_catchup=None, ready_updates_pending=None,
        on_preparation_progress=None, on_terminal_candidate=None, on_cost_candidate=None, defer_rollover_report=None, on_preparation_input_wait=None, on_input_registration=None,
        allocation_owners=None, allocation_owner_batch=None, empty_initial_history=(), reservation_free_many=None,
        prefetch_readiness=None, on_registration_front=None, kappa_updates=None,
        kappa_priorities=None, enable_arrival_adoption=None, arrival_blocked=None, on_search_progress=None, on_frontier_diagnostic=None, selection_io=None,
        classify_answer=_classification, price_screen=None):
    """Search the fixed allocation grid, with no assumed MSE monotonicity."""
    from decimal import DecimalException
    from . import rpe_method_optimizer as O
    from .rpe_q3_timing import balance_q3_horizons, prioritize_kappa_q3, progressive_q3_order, short_q3_order
    from .rpe_schedule_search import coarse_priority

    if threshold != Fraction(EPSILON)**2:
        raise ValueError('Scaled search must use the exact saved R08 MSE threshold')
    policy = settings(search['scaled_shots'])
    # The historical H4 policy differs only in how a resolved grid edge is
    # extended (rpe_scaled_shots_h4.BoundaryWalk). It has never used the
    # cross-horizon incumbent, timing estimates or horizon balancing.
    walking = policy.get('adaptive_boundaries') is True
    finish_small = not walking and search.get('finish_small_scaled_points') is True
    if walking:
        external_incumbent = on_method_cost_limit = proposal_estimator = leverage_evidence_sink = None
    adaptive = policy.get('adaptive_bounds') is True
    cutoff = MethodCostCutoff(name, search, adaptive or walking, external_incumbent, on_method_cost_limit)
    exploratory = search.get('exploratory_cost') is True
    # Conditional estimates apply only to new exploratory grid work. An
    # adaptive walk needs its actual edge results to define the next grid.
    if price_screen is not None and (not exploratory or adaptive or walking
                                     or name not in getattr(price_screen, 'allowed_methods', ('PR_DF',))
                                     or policy['grid'] != price_screen.shots['grid']
                                     or policy['compare_paper'] != price_screen.shots['compare_paper']
                                     or price_screen.shots.get('adaptive_bounds')
                                     or price_screen.shots.get('adaptive_boundaries')):
        price_screen = None
    balance_horizons = not walking and len(policy['M']) > 1 and search.get(
        'balance_horizon_q3', policy.get('balance_horizon_q3')) is True
    progressive = balance_horizons or search.get('progressive_scaled_q3') is True
    # A single fixed horizon can use the same measured head ordering without
    # changing the frozen allocation origin or enabling multi-M balancing.
    single_time_order = (not walking and len(policy['M']) == 1 and progressive
                         and science_approved and max_new is None and proposal_estimator is not None)
    feasibility_first = search.get('feasibility_first', False) is True and exploratory
    groups = {}
    readiness_by_horizon = {}
    registered = {}
    yielded = set()
    deferred = {}
    retired = set()
    held_keys = indexed_holds(held)
    held_configurations = {cid for cid, _ in held_keys} if on_preparation_progress is not None else set()
    trace, holds = [], []
    used, steps, completed_steps = 0, 0, 0
    replayed_steps = 0
    pending, fatal, requested_stop = None, False, None
    step_limit = search.get('max_steps_per_method')
    work_slice = search.get('work_slice_steps')
    evaluated = (O.PASS, O.FAIL, 'INCONCLUSIVE')
    budget = 0 if not science_approved else max_new
    can_defer = (defer_rollover_report is not None and rollover_requested is not None
                 and budget is None and step_limit is None and not held)
    next_stop_probe = 0.

    def deferred_report(*, force=False):
        nonlocal next_stop_probe
        if not can_defer or fatal or holds:
            return None
        now = monotonic()
        if not force and now < next_stop_probe:
            return None
        next_stop_probe = now + .25
        if rollover_requested() and defer_rollover_report():
            # The successor reads the same durable queue and evidence. A
            # retiring selector does not need to rebuild the full grid view.
            return dict(stop_reason='USER_REQUESTED_STOP', new_calls=used, rollover_report_deferred=True)

    if (handoff := deferred_report(force=True)) is not None:
        return handoff
    legacy = O.method_state([c for c in candidates if c.get('prices') is not None],
                            {key: row for key, row in knowledge.items() if row.get('allocation_rule') != RULE},
                            threshold)[1]
    known = dict(knowledge)
    knowledge.clear()
    slice_mode = search.get('ready_work_at_slice')
    replan_at_slice = (budget is None and work_slice is not None and slice_mode == 'refill'
                       and search.get('replan_at_work_slice') is True
                       and ready_wave_queued is not None and submit_standby is not None)
    slice_counts_new_results = budget is None and (slice_mode == 'drain' or replan_at_slice)
    # The queue spends no finite budget on optional points within a series.
    # For an unlimited run, preflight/dispatch can fill spare capacity ahead
    # of the next decision. Selection still takes one head per series. A
    # selector step limit counts heads only; it does not size the lookahead.
    configured_depth = search.get('lookahead', 1)
    depth = (configured_depth if search.get('work_conserving_search') is True and budget is None
             and type(configured_depth) is int and configured_depth > 1
             and submit_standby is not None else 1)

    incumbent_revision = 0

    def absorb(c, row, answer):
        nonlocal incumbent_revision
        key = (c['configuration_id'], row['vector'])
        if row.get('conflicting_results'):
            return
        prior_pass = row['status'] == O.PASS
        if reconcile and key in held_keys and quarantine_conflict(reconcile, key, row, answer, known, knowledge):
            if prior_pass:
                cutoff.invalidate()
            return
        status = classify_answer(answer, threshold)
        if prior_pass or status == O.PASS:
            cutoff.invalidate()
        row.pop('method_cost_cutoff', None)
        row.pop('price_estimate', None)
        row.pop('minimum_terminal_shots', None)
        row.update(status=status, MSE_lower=answer.get('MSE_lower'), MSE_upper=answer.get('MSE_upper'),
                   evidence=answer.get('source'), job=answer.get('job'), reason=answer.get('reason'))
        if status in evaluated:
            key = (c['configuration_id'], row['vector'])
            verified = dict(answer, status=status, cost=row['cost'])
            if c.get('closure_screening_rounds'):
                verified['closure_screening_rounds'] = c['closure_screening_rounds']
            knowledge[key] = known[key] = verified
            if ((on_terminal_candidate is not None or on_cost_candidate is not None)
                    and status in (O.PASS, 'INCONCLUSIVE') and row['job'] and key not in held_keys
                    and not c.get('execution_hold') and not c.get('technical_recovery_only')):
                if on_terminal_candidate is not None and status == 'INCONCLUSIVE':
                    on_terminal_candidate(row)
                if on_cost_candidate is not None:
                    on_cost_candidate(c, row)
            if adaptive and status == O.PASS and row['cost'] is not None:
                incumbent_revision += 1
            if (exploratory and on_feasible is not None and status == O.PASS
                    and row['smallest_grid_k'] is not None):
                on_feasible(name, c, row)

    native_parents = set()
    waiting_projections = {}
    series_dirty = True
    front = waiting_front = None
    incremental_small = (finish_small and not adaptive and not cutoff.enabled
                         and not (leverage_evidence_sink is not None and (balance_horizons or single_time_order)))
    prioritize_new_work = finish_small and not adaptive and not cutoff.enabled and budget is None and step_limit is None
    changed_groups = {}
    ready_heads = {}
    waiting_inputs, waiting_history = {}, {}
    fixed_menus = {}

    def point_order(row):
        # All points in this selector use the same fixed grid divisor.
        k = row['smallest_grid_k']
        return k if k is not None else float('inf'), row['M']

    def remove_group_points(key, group):
        old_head = group.pop('indexed_head', None)
        if old_head is not None:
            bucket = ready_heads[old_head]
            del bucket[key]
            if not bucket:
                del ready_heads[old_head]
        old_wait = group.pop('indexed_wait', None)
        if old_wait is not None:
            points = waiting_history if group['candidate'].get('history_pending') else waiting_inputs
            bucket = points[old_wait]
            del bucket[key]
            if not bucket:
                del points[old_wait]

    def allocation_row(group, vector, aliases):
        c = group['candidate']
        M, prices = c['M'], group['prices']
        grid = [a['k'] for a in aliases if a['kind'] == 'GRID']
        nx, ny = O.split(vector)
        row = dict(configuration_id=c['configuration_id'], candidate=c['name'], method=name, M=M, vector=vector,
                   N_X=nx, N_Y=ny, origin=dict(kind=RULE, M=M, aliases=aliases),
                   aliases=aliases, smallest_grid_k=min(grid) if grid else None,
                   cost=O.cost(vector, prices) if prices is not None else None,
                   status='PENDING' if group['ready'] else 'INPUT_WAITING')
        if balance_horizons:
            row['origin']['balance_horizon_q3'] = True
        return row

    def owns_allocation(row):
        key = row['configuration_id'], row['vector']
        return (key in known or key in held_keys
                or (reservation_free is not None and reservation_free(row))
                or (free is not None and free(row)))

    def register_allocation(group, vector, aliases, *, below_floor_owners=None):
        c = group['candidate']
        cid, ready = c['configuration_id'], group['ready']
        row = allocation_row(group, vector, aliases)
        saved = known.get((cid, vector))
        if saved is not None and saved.get('closure_screening_rounds') != c.get('closure_screening_rounds'):
            saved = None
        if saved is not None and (group['prices'] is not None or exploratory):
            absorb(c, row, saved)
        elif (cid, vector) in held_keys and not held_keys[cid, vector].get('technical_recovery'):
            row.update(status='TECHNICAL_HOLD', reason='INHERITED_Q3_HOLD')
        elif ready and vector[-1] < c.get('terminal_shot_minimum', 1):
            owned = (owns_allocation(row) if below_floor_owners is None else
                     vector in below_floor_owners or (cid, vector) in known or (cid, vector) in held_keys)
            if not owned:
                row.update(status=TERMINAL_MSE_PRUNED, reason='TERMINAL_SHOT_FLOOR',
                           minimum_terminal_shots=c['terminal_shot_minimum'])
        if (hold := held_keys.get((cid, vector))) and hold.get('technical_recovery'):
            row['recovery_job_id'] = hold['job_id']
            group.setdefault('recovery_rows', []).append(row)
        group['rows'].append(row)
        if ready and ((cid, vector) not in held_keys or held_keys[cid, vector].get('technical_recovery') or saved is not None):
            registered[cid, vector] = (c, row)
        return row

    def below_floor_vectors(candidate, menu):
        cid = candidate['configuration_id']
        floor = candidate.get('terminal_shot_minimum', 1)
        return [v for v in menu if v[-1] < floor and (cid, v) not in known and (cid, v) not in held_keys]

    def note_frontier_readiness(group, change):
        if on_frontier_diagnostic is not None:
            tally = readiness_by_horizon.setdefault(group['candidate']['M'], [0, 0])
            tally[not group['ready']] += change

    def register(c, *, initial=False, batch_owners=None):
        nonlocal series_dirty
        series_dirty = True
        cutoff.invalidate()
        if adaptive:
            for competing in groups.values():
                competing.pop('pending_cache', None)
        M, cid = c['M'], c['configuration_id']
        key = (c['method'], cid or c['name'], M)
        parent = c.get('source_configuration_id')
        projection_key = (c['method'], parent, M)
        if parent and c.get('horizon_preparation'):
            if projection_key in native_parents:
                return
        elif parent and c.get('ready') and not c.get('execution_needs'):
            native_parents.add(projection_key)
            # A projection awaiting inputs is replaced by its collected native
            # configuration. Other parents and selected shot attempts are independent.
            for obsolete in waiting_projections.pop(projection_key, ()):
                group = groups.pop(obsolete)
                remove_group_points(obsolete, group)
                note_frontier_readiness(group, -1)
                changed_groups.pop(obsolete, None)
        if previous := groups.get(key):
            remove_group_points(key, previous)
            note_frontier_readiness(previous, -1)
            previous_parent = previous['candidate'].get('source_configuration_id')
            previous_projections = waiting_projections.get((c['method'], previous_parent, M))
            if previous_projections is not None:
                previous_projections.discard(key)
        if parent and c.get('horizon_preparation') and not c['ready']:
            waiting_projections.setdefault(projection_key, set()).add(key)
        coordinates = dict(c.get('key') or {})
        if c.get('kappa_value') is not None:
            coordinates['kappa'] = c['kappa_value']
        priority = coarse_priority(search.get('coarse_axes', {}), name, coordinates)
        prices = c.get('prices')
        known_prices = prices is not None and len(prices) == 2 * (M + 1) and all(p >= 0 for p in prices)
        group = dict(candidate=c, rows=[], scope_priority=priority, prices=prices if known_prices else None,
                     ready=bool(cid) and c['ready'] and not c.get('execution_needs') and (known_prices or exploratory))
        groups[key] = group
        note_frontier_readiness(group, 1)
        if incremental_small:
            changed_groups[key] = group
        if c.get('unsupported_horizon'):
            return
        kappa = c.get('kappa_value')
        if policy['compare_paper'] and name.startswith('PR_') and kappa is None:
            group['paper_comparison_pending'] = 'ABSOLUTE_KAPPA_MISSING'
        if prioritize_new_work and not policy['compare_paper']:
            if M not in fixed_menus:
                fixed_menus[M] = allocation_menu(M, policy)
            menu = fixed_menus[M]
        else:
            try:
                menu = allocation_menu(M, policy, kappa=kappa)
            except (DecimalException, OverflowError, ValueError) as error:
                group['paper_comparison_pending'] = type(error).__name__
                menu = allocation_menu(M, policy)
        if c.get('technical_recovery_only'):
            # The adaptive planner did not select this family in the
            # current cycle. Restore only its already-owned allocations.
            menu = {v: a for v, a in menu.items() if (cid, v) in held_keys or (cid, v) in known}
        below_floor_owners = None
        if group['ready'] and allocation_owners is not None:
            floor = c.get('terminal_shot_minimum', 1)
            if initial and cid in empty_initial_history:
                below_floor_owners = set()
            elif floor > 1:
                vectors = below_floor_vectors(c, menu)
                if vectors:
                    below_floor_owners = (batch_owners[cid] if batch_owners is not None and cid in batch_owners
                                          else allocation_owners(cid, vectors))
        for vector, aliases in menu.items():
            register_allocation(group, vector, [dict(alias) for alias in aliases] if fixed_menus else aliases,
                                below_floor_owners=below_floor_owners)
        if price_screen is not None and group['ready'] and not c.get('technical_recovery_only'):
            estimates = [(row, estimate) for row in group['rows']
                         if row['status'] == 'PENDING' and row['smallest_grid_k'] is not None
                         and not any(a['kind'] == 'PAPER_REFERENCE' for a in row['aliases'])
                         and (cid, row['vector']) not in held_keys and (cid, row['vector']) not in known
                         and (estimate := price_screen.allocation(cid, row['vector']))]
            # Keep existing work even when the price has changed. Query
            # owners only for proposed deferrals, once per configuration.
            owned = (allocation_owners(cid, [r['vector'] for r, _ in estimates])
                     if estimates and allocation_owners is not None else set())
            for row, estimate in estimates:
                if row['vector'] not in owned and not owns_allocation(row):
                    row.update(status=estimate['status'], price_estimate=estimate)
        # A past interrupted allocation may predate the current k grid.
        # Revisit its exact vector without changing the grid or MSE rule.
        for (held_cid, vector), hold in held_keys.items():
            if (held_cid == cid and vector not in menu
                    and (hold.get('technical_recovery') or hold.get('recovery_blocker') == 'PREDECESSOR_RESULT_TO_VALIDATE')
                    and len(vector) == 2*(M+1) and all(type(n) is int and n >= 1 for n in vector)):
                if walk is not None and walk.lookahead_origin(hold, lookahead_holds):
                    # An early lower step joins this configuration only when
                    # the priced boundary decision reaches the same vector.
                    continue
                register_allocation(group, vector, [dict(kind='TECHNICAL_RECOVERY', job_id=hold['job_id'])])
        if finish_small and not group['ready']:
            # History reconciliation is independent of fresh dispatch. An
            # exact saved/owned allocation still gets the ordinary checks
            # when this candidate's history is installed.
            floor = c.get('terminal_shot_minimum', 1) if prioritize_new_work and c.get('history_pending') else 1
            group['waiting_front'] = min((point_order(row) for row in group['rows']
                if row['status'] == 'INPUT_WAITING' and (
                    row['vector'][-1] >= floor or (cid, row['vector']) in held_keys)), default=None)

    def best_for(group, grid):
        return min((row for row in group['rows'] if row['status'] == O.PASS and row['cost'] is not None and
                    (row['smallest_grid_k'] is not None) == grid),
                   key=lambda r: (r['cost'], r['smallest_grid_k'] or 0, r['vector']), default=None)

    priorities = {}

    def allocation_order(row):
        return (priorities.get(id(row), 1), groups[name, row['configuration_id'], row['M']]['scope_priority'],
                row['cost'] is None, row['cost'] if row['cost'] is not None else sum(row['vector']),
                row['M'], row['configuration_id'])

    def dispatch_order(row):
        order = allocation_order(row)
        if finish_small:
            return (*point_order(row), *short_q3_order(row), *order)
        if progressive:
            return (*progressive_q3_order(row), *order)
        if search.get('prefer_short_q3') is True:
            return (*short_q3_order(row), *order)
        return order

    # On a streaming history path ranking may use already-known work. Keep
    # the full lookup for the selected head, recovery, and scientific pruning.
    rank_free = reservation_free if reservation_free is not None and budget is None and step_limit is None else free
    rank_owned = None

    def reservation_priority(row):
        key = row['configuration_id'], row['vector']
        owned = key in rank_owned if rank_owned is not None else rank_free is not None and rank_free(row)
        return key in yielded, not owned

    walk = None
    lookahead_holds = {}
    # Lower boundary steps offered as standby while their prices are pending
    # (A-4), and those this invocation retired after a priced decision.
    speculated, retired_lookaheads = set(), set()

    def speculate(group, vector, aliases):
        cid = group['candidate']['configuration_id']
        if depth == 1 or not science_approved or (cid, vector) in known or (cid, vector) in held_keys:
            return None
        row = allocation_row(group, vector, aliases)
        row['origin']['boundary_lookahead'] = BoundaryWalk.LOOKAHEAD
        return row

    if walking:
        from .rpe_scaled_shots_h4 import BoundaryWalk
        walk = BoundaryWalk(policy, groups, best_for, register_allocation, speculate, provisional_prices=exploratory)

    def expand_grid(group):
        """Extend an evaluated endpoint by one distinct integer allocation.

        Only returned PASS/FAIL results drive extension. Reconstruct prior
        extensions from their deterministic vectors and ordinary saved/owned
        Q3 history, including after Resume.
        """
        c = group['candidate']
        rows = group['rows']
        group.pop('adaptive_wait', None)
        if c.get('technical_recovery_only'):
            return None
        prices = c.get('prices')
        scoped_price_pending = c.get('price_status') == 'WAITING_FOR_SCOPED_EXPLORATORY_PRICE'
        if scoped_price_pending and c.get('ready') and not c.get('execution_needs'):
            points = [r for r in rows if r['smallest_grid_k'] is not None]
            if points and all(r['status'] in (O.FAIL, TERMINAL_MSE_PRUNED, 'INCONCLUSIVE_AT_MAX_PRECISION', 'PHASE2_MSE_FAIL') for r in points):
                group['adaptive_wait'] = 'SCOPED_UPPER_GRID_PRICE_PENDING'
        if (not c.get('ready') or c.get('execution_needs') or prices is None
                or len(prices) != 2 * (c['M'] + 1) or any(p < 0 for p in prices) or not any(prices)):
            return None
        scoped_provisional_price = exploratory and c.get('price_status') == 'SOURCE_BOUND_HCHAIN_PRICES'
        same_horizon_only = cutoff.native_horizons or scoped_provisional_price
        divisor = policy['grid']['divisor']
        bases = base_shots(c['M'])
        def expansion_status(r):
            if r['status']=='INCONCLUSIVE' and c.get('phase2_grid_failures'):
                if (tuple(r['N_X']),tuple(r['N_Y'])) in c['phase2_grid_failures']:
                    return 'PHASE2_MSE_FAIL'
            return r['status']
        while True:
            points = sorted((r for r in rows if r['smallest_grid_k'] is not None),
                            key=lambda r: r['smallest_grid_k'])
            if not points or any(r['status'] in ('PENDING', 'INPUT_WAITING', 'IN_PROGRESS') for r in points):
                return None
            best = best_for(group, True)
            shared_limit = cutoff.limits.get(cutoff.shared_key) if cutoff.key(group) == cutoff.shared_key else None
            incumbent = shared_limit
            if incumbent is None and (not cutoff.retain_adaptive_frontier
                    or cutoff.native_horizons and cutoff.external_incumbent['M'] != c['M']):
                incumbent = min((r['cost'] for g in groups.values() if g is not group
                                 and not g['candidate'].get('closure_screening_rounds')
                                 and (not same_horizon_only or g['candidate']['M'] == c['M'])
                                 if (r := best_for(g, True)) is not None), default=None)
            open_cheaper_tail = False
            if shared_limit is not None and sum(prices) < shared_limit:
                first_k = policy['grid']['min_k']
                first_vector = [dyadic_count(base, first_k, divisor) for base in bases]
                open_cheaper_tail = O.cost(O.interleave(first_vector, first_vector), prices) >= shared_limit
            if (open_cheaper_tail or best is points[0]) and max(points[0]['vector']) > 1:
                direction, edge = -1, points[0]
            elif (c.get('phase2_lower_k') is not None and points[0]['smallest_grid_k']>c['phase2_lower_k']
                  and max(points[0]['vector'])>1):
                direction, edge = -1, points[0]
            elif best is None and all(expansion_status(r) in (O.FAIL, TERMINAL_MSE_PRUNED, 'INCONCLUSIVE_AT_MAX_PRECISION', 'PHASE2_MSE_FAIL') for r in points):
                direction, edge = 1, points[-1]
            else:
                return None
            ks = [alias['k'] for alias in edge['aliases'] if alias['kind'] == 'GRID']
            k = (min(ks) if direction < 0 else max(ks)) + direction
            minimum = c.get('terminal_shot_minimum')
            # Even below the floor, an exact saved or owned allocation
            # reached by adaptive expansion must be collected as usual.
            if (minimum and direction > 0 and not known and not held_keys
                    and free is None and reservation_free is None):
                k = first_k_with_terminal_shots(minimum, k, divisor)
            while True:
                n = [dyadic_count(b, k, divisor) for b in bases]
                vector = O.interleave(n, n)
                if vector != tuple(edge['vector']):
                    cost = O.cost(vector, prices)
                    if not open_cheaper_tail or cost < shared_limit:
                        proposal = dict(configuration_id=c['configuration_id'], vector=vector,
                                        N_X=n, N_Y=n, M=c['M'], cost=cost,
                                        origin=dict(kind=RULE, M=c['M']))
                        owned = owns_allocation(proposal)
                        if owned or minimum is None or n[-1] >= minimum:
                            break
                if direction < 0 and n[0] == 1:
                    return None
                k += direction
            if not owned:
                if direction > 0:
                    if incumbent is None:
                        group['adaptive_wait'] = 'NO_COMPARABLE_FEASIBLE_INCUMBENT'
                        return None
                    if cost >= incumbent:
                        if scoped_provisional_price:
                            group['adaptive_wait'] = 'SCOPED_UPPER_GRID_PROVISIONAL_COST'
                            return None
                        group['adaptive_stop'] = dict(reason='METHOD_INCUMBENT_COST', next_k=k, cost=cost)
                        return None
                elif best is not None and cost >= best['cost']:
                    return None
                elif (not scoped_provisional_price and incumbent is not None
                      and O.cost((1,) * len(vector), prices) >= incumbent):
                    group['adaptive_stop'] = dict(reason='METHOD_INCUMBENT_SHOT_FLOOR', next_k=k, cost=cost)
                    return None
            alias = dict(kind='GRID', k=k, divisor=divisor, value=f'2^({Fraction(k, divisor)})')
            existing = next((r for r in rows if tuple(r['vector']) == vector), None)
            if existing is not None:
                existing['aliases'].append(alias)
                old_k = existing['smallest_grid_k']
                existing['smallest_grid_k'] = k if old_k is None else min(k, old_k)
                row = existing
            else:
                row = register_allocation(group, vector, [alias])
            if row['status'] == 'PENDING':
                return row
            # A known extension may already be complete. Only a new endpoint
            # that still satisfies the same rule can extend again.

    def pending_allocations(group, limit=1):
        best = best_for(group, True)
        feasible_k = min((r['smallest_grid_k'] for r in group['rows']
                          if r['status'] == O.PASS and r['smallest_grid_k'] is not None), default=None) if exploratory else None
        grid = []
        reference = []
        for row in group['rows']:
            if row['status'] != 'PENDING':
                continue
            k = row['smallest_grid_k']
            if k is None:
                if policy['compare_paper'] or not cutoff.prune(group, row):
                    reference.append(row)
            elif walk is not None and walk.prune_upper(group, row):
                pass
            elif reason := own_grid_prune_reason(k, row['cost'], feasible_k, best):
                row.update(status='COST_PRUNED', reason=reason)
            elif not cutoff.prune(group, row):
                grid.append(row)
        if adaptive and not grid:
            extension = expand_grid(group)
            if extension is not None:
                grid.append(extension)
        if grid:
            if finish_small:
                return [min(grid, key=point_order)]
            if progressive:
                return progressive_grid_heads(grid, limit, policy, has_incumbent=(
                    best is not None or feasible_k is not None or cutoff.key(group) in cutoff.limits))
            if feasibility_first:
                all_grid = sorted((r for r in group['rows'] if r['smallest_grid_k'] is not None),
                                  key=lambda r: r['smallest_grid_k'])
                if feasible_k is None:
                    # Probe the largest and then a middle distinct vector.
                    # A FAIL does not imply anything about other shot counts.
                    probes = []
                    for probe in (all_grid[-1], all_grid[len(all_grid)//2]):
                        if probe['status'] == 'PENDING' and probe in grid and probe not in probes:
                            priorities[id(probe)] = 0
                            probes.append(probe)
                    if probes:
                        # The default fixed scope still runs one probe at a
                        # time. Only a new explicitly configured unlimited
                        # scope can reserve an independent second probe.
                        prefetch = search.get('feasibility_probe_prefetch') is True and budget is None
                        return probes[:limit] if prefetch else probes[:1]
                    for r in grid:
                        priorities[id(r)] = 2
                else:
                    for r in grid:
                        priorities[id(r)] = 1
            order = lambda r: (*allocation_order(r), r['smallest_grid_k'])
            return [min(grid, key=order)] if limit == 1 else sorted(grid, key=order)[:limit]
        if walk is not None and (extensions := walk.next_rows(group)):
            return extensions
        return [min(reference, key=lambda r: (*allocation_order(r), r['vector']))] if reference else []

    def record(c, row, answer, *, selected):
        nonlocal used, fatal, series_dirty, completed_steps, replayed_steps
        series_dirty = True
        used += answer.get('calls', 0)
        absorb(c, row, answer)
        if row['status'] in evaluated and (selected or replan_at_slice):
            replayed = not answer.get('calls', 0) and (
                answer.get('same_run_adopted_history') is True or
                answer.get('source') in ('SAVED', 'PRIOR_ROUND_JOB', 'ACCEPTED_CENTRAL_SUMMARY'))
            if slice_counts_new_results and replayed:
                replayed_steps += 1
            else:
                completed_steps += 1
        key = (c['method'], c['configuration_id'] or c['name'], c['M'])
        group = groups.get(key)
        if group is not None:
            group.pop('pending_cache', None)
            if incremental_small:
                changed_groups[key] = group
        if adaptive:
            # A new feasible result can release another configuration's
            # upper-endpoint wait, or tighten its cost stopping point.
            for competing in groups.values():
                competing.pop('pending_cache', None)
        if not answer.get('same_run_adopted_history'):
            trace.append(dict(row, calls=answer.get('calls', 0), answer_source=answer.get('source'),
                              cls='SCALED_SHOTS', selected_by_rule=selected))
        if row['status'] in ('TECHNICAL_HOLD', 'IN_PROGRESS', 'UNKNOWN'):
            holds.append(dict(row))
        if row['status'] == 'UNKNOWN' and answer.get('failure_scope') == 'GLOBAL':
            fatal = True
        if (name == 'PR_DF' and kappa_priorities is not None and on_preparation_progress is not None
                and group is not None
                and (row['status'] in ('TECHNICAL_HOLD', 'UNKNOWN', 'INCONCLUSIVE') or group.get('kappa_hold'))):
            from .rpe_hchain_adaptive_scope import unresolved_kappa_hold

            blocked = unresolved_kappa_hold(dict(allocations=group['rows'], best=best_for(group, True)))
            if blocked != group.get('kappa_hold', False):
                group['kappa_hold'] = blocked
                on_preparation_progress(name, dict(configuration_id=c['configuration_id'], kappa_hold=blocked))
        if (on_preparation_progress is not None and exploratory and c.get('prices') is None
                and c['configuration_id'] not in held_configurations and not c.get('technical_recovery_only')
                and row['smallest_grid_k'] is not None and row['status'] in (O.PASS, 'INCONCLUSIVE')):
            # Notify from the adoption path. Loading saved rows during grid
            # construction must not prepare prices for distant shot exponents.
            on_preparation_progress(name, dict(configuration_id=c['configuration_id'], price_needed=True))

    # Only the selector reads or changes this map. The controller never
    # edits READY snapshots, adopted answers, or the Q3 dispatch queue.
    checked_prices = {}

    def publish_settled_grid(group):
        c = group['candidate']
        cid = c['configuration_id']
        if (group.get('preparation_reported') or group['pending_cache'] or not group['ready']
                or cid in held_configurations or (group['prices'] is None and kappa_updates is None)
                or c.get('technical_recovery_only') or c.get('closure_screening_rounds')
                or group.get('adaptive_wait') or group.get('adaptive_stop')):
            return
        # Advance early only on evidence that is independent of other
        # configurations' incumbents. Method-cost closures, unresolved rows
        # and technical recovery still go through the ordinary wave summary.
        if not independent_kappa_grid(group['rows']):
            return
        if group['prices'] is None:
            # The READY copy can predate a verified price for this same
            # configuration, horizon and signal. Other holds still block.
            if (not exploratory or adaptive or walking
                    or (c.get('preparation_hold') and c['preparation_hold'] != c.get('price_hold'))
                    or c.get('execution_hold') or not c.get('signal_source')
                    or not any(row['status'] == O.PASS and row['smallest_grid_k'] is not None
                               for row in group['rows'])):
                return
            key = cid, c['M']
            if key not in checked_prices:
                # A complete restored PASS may bypass record(). Do not price
                # a distant saved point while its earlier grid is unresolved.
                if not group.get('price_requested'):
                    group['price_requested'] = True
                    on_preparation_progress(name, dict(configuration_id=cid, price_needed=True,
                                                       settled_pass=True))
                return
            signal, prices = checked_prices[key]
            if (signal != c['signal_source'] or len(prices) != 2 * (c['M'] + 1)
                    or not all(isinstance(p, (int, Fraction)) and p > 0 for p in prices)):
                return
            # Only independently closed grids can get here. No head or
            # allocation changes; retain the exact vectors for decision replay.
            group['prices'] = list(prices)
            group['candidate'] = dict(c, prices=group['prices'], price_status='SOURCE_BOUND_HCHAIN_PRICES')
            group['candidate'].pop('price_hold', None)
            group['candidate'].pop('preparation_hold', None)
            for row in group['rows']:
                row['cost'] = O.cost(row['vector'], prices)
                k = cid, row['vector']
                if k in knowledge:
                    knowledge[k] = known[k] = dict(knowledge[k], cost=row['cost'])
            kappa_updates.applied.put((cid, time()))
        best = best_for(group, True)
        verdict = 'NO_GRID_POINT_MEETS_LIMIT'
        if best is not None:
            verdict = 'PROVISIONAL_GRID_MINIMUM' if exploratory else 'GRID_MINIMUM_CONFIRMED'
        group['preparation_reported'] = True
        on_preparation_progress(name, dict(configuration_id=cid, best=None if best is None else {'cost': best['cost']},
                                           minimum_status=verdict, unresolved_competitors=0))

    def pending_series(group):
        ordinary = pending_allocations(group, depth)
        rows = group['pending_cache'] = recovery_heads(group, ordinary, depth, free,
            dispatch_order if progressive or finish_small else allocation_order,
            progressive=progressive or finish_small)
        if on_preparation_progress is not None and name == 'PR_DF' and not walking:
            publish_settled_grid(group)
        return rows

    def collect_completed():
        changed = False
        if read_completed is not None:
            for key, answer in read_completed(lambda key: registered[key][1] if key in registered else None):
                c, row = registered[key]
                if row['status'] not in evaluated or 'minimum_terminal_shots' in row:
                    record(c, row, answer, selected=False)
                    changed = True
                if (on_boundary_result is not None and answer.get('scaled_cycle_boundary_attempt')
                        and row['status'] in evaluated and row.get('job') == answer.get('job')):
                    on_boundary_result(key, answer)
        return changed

    leverage_evidence = {}
    def leverage(row):
        return leverage_evidence.get((row['configuration_id'], row['vector']))

    # Between two series recomputations, rows, statuses and priorities are
    # fixed. Each choice of a waiting cycle reuses the same dispatch keys,
    # references and lookahead layers instead of rebuilding them (P5).
    order_cache, standby_pool, ready_backfill = {}, None, None

    def dispatch_key(row):
        key = order_cache.get(id(row))
        if key is None:
            key = order_cache[id(row)] = dispatch_order(row)
        return key

    def generation_pool():
        nonlocal standby_pool
        if standby_pool is None:
            references = []
            if (not finish_small and submit_standby is not None
                    and search.get('prefetch_independent_references') and budget is None):
                head_ids = {id(row) for row in heads}
                references = [row for group in groups.values() for row in group['rows']
                              if row['status'] == 'PENDING' and row['smallest_grid_k'] is None
                              and id(row) not in head_ids]
                references.sort(key=allocation_order)
            dense, endgame = [], []
            if depth > 1 and not finish_small:
                # Give every series its next point before opening a deeper
                # layer. Within a series the cheapest unresolved points lead.
                # A deeper sparse (k > 0) point of the progressive order only
                # takes capacity left after every head and dense point, so
                # with S series and F free slots each series gets at most
                # ceil(F/S) of them.
                from itertools import zip_longest
                for layer in zip_longest(*(rows[1:] for rows in series)):
                    for r in sorted((r for r in layer if r is not None), key=dispatch_key):
                        (endgame if progressive and (r['smallest_grid_k'] or 0) > 0 else dense).append(r)
            ordered = sorted(references + dense, key=dispatch_key) if progressive else None
            standby_pool = references, dense, endgame, ordered
        return standby_pool

    lookaheads, offered_lookaheads, last_standby = [], set(), []
    selective_wake = (budget is None and step_limit is None and (work_slice is None or (
        search.get('ready_work_at_slice') == 'refill' and submit_standby is not None)))

    def lookahead_key(row):
        return row['configuration_id'], row['vector']

    defer_standby_adoption = (finish_small and exploratory and budget is None and step_limit is None
                              and submit_standby is not None
                              and search.get('q3_execute_during_input_wait') is True)
    # A resumed selector can receive thousands of ready configurations at once.
    # Give the existing standby scheduler a chance to refill between metadata batches.
    registration_batch = 64 if defer_standby_adoption and incremental_small else None
    # In the fixed unlimited exploratory search, a series' next point and its
    # own pruning depend only on that series' results (no method-cost cutoff,
    # adaptive bound or incumbent leverage). Its later-point standby results
    # are then adopted as they arrive, and no selector waits on another
    # method's smaller point before choosing its own. Each series moves on
    # as soon as its result is known; the queue keeps the smaller points
    # first (rpe_optimizer_concurrent strict_q3_order). User decision,
    # 2026-12-09: production searches use exploratory cost and no Q3 budget.
    arrival_adoption = (defer_standby_adoption and incremental_small and read_completed is not None
                        and enable_arrival_adoption is not None)
    # While another selector still indexes its inputs, this one keeps the
    # shared small-point gate and leaves deferred results unadopted. Otherwise
    # it walks its series through earlier unadopted verdicts and launches
    # later points during that registration, and the shared controller has
    # less time for it: on 2026-12-09 (H6) FULL_PF launched about 900 Q3 and
    # read about 3600 results while PR_DF registration took 1611-2613 s
    # instead of 180-270 s.
    arrival_open = None

    def refresh_arrival():
        nonlocal arrival_open
        active = arrival_adoption and (arrival_blocked is None or not arrival_blocked())
        if active != arrival_open and enable_arrival_adoption is not None:
            # The executor view outlives one selector invocation: set it either way.
            enable_arrival_adoption(active)
        arrival_open = active
        return active

    refresh_arrival()

    def offer_standby(choice, standby):
        """Keep selection order while offering independent ready work to the queue."""
        nonlocal last_standby, offered_lookaheads, ready_backfill
        if finish_small:
            standby = [row for row in standby if point_order(row) == front]
        if defer_standby_adoption:
            # The ready index already contains the next eligible allocation of
            # each independently verified series, including later grid points.
            if ready_backfill is None:
                ready = (chain.from_iterable(bucket.values() for bucket in ready_heads.values())
                         if incremental_small else (rows[0] for rows in series))
                later = (row for row in ready if row['status'] == 'PENDING' and not row.get('recovery_job_id'))
                ready_backfill = [dict(row, origin=dict(row['origin'], defer_until_selected=True))
                                  for row in sorted(later, key=lambda row: (point_order(row), dispatch_key(row)))]
            ordinary = {lookahead_key(row) for row in standby}
            if choice is not None:
                ordinary.add(lookahead_key(choice))
            standby.extend(row for row in ready_backfill if lookahead_key(row) not in ordinary)
        if finish_small and kappa_priorities is not None and (ranks := kappa_priorities()):
            prioritize_kappa_q3(standby, ranks, lambda row: row,
                lane=lambda row: (point_order(row), bool(row['origin'].get('defer_until_selected'))))
        last_standby = standby
        extra = [r for r in lookaheads if lookahead_key(r) not in registered] if science_approved else []
        offered_lookaheads = {lookahead_key(r) for r in extra}
        speculated.update(offered_lookaheads)
        submit_standby(choice, standby + extra)

    # While a resumed selector re-reads its saved history, every small batch
    # wakes it again. Re-offering the whole waiting standby on each wakeup
    # made the catch-up wait on the queue ledger (2026-12-09: about 100 min on
    # one PBS node for about two minutes of history validation). During the
    # catch-up, keep at most about half of the selector's time for re-offers;
    # the queue keeps the previous offer meanwhile. Blocking waits always
    # re-offer first.
    waiting_offer_seconds = search.get('waiting_standby_offer_seconds', 1.)
    next_waiting_offer = 0.

    def offer_waiting_standby(ready, *, catching_up=False):
        nonlocal next_waiting_offer
        if catching_up and history_catchup is not None and monotonic() < next_waiting_offer:
            return
        began = monotonic()
        if not defer_standby_adoption:
            offer_standby(None, [])
        else:
            # Offer only already verified heads of independent series. Their
            # completion stays unadopted until the ordinary selector requests it.
            eligible = (row for row in ready if not row.get('recovery_job_id') and row['status'] == 'PENDING')
            pending = [dict(row, origin=dict(row['origin'], defer_until_selected=True))
                       for row in sorted(eligible, key=dispatch_key)]
            offer_standby(None, pending)
        ended = monotonic()
        next_waiting_offer = ended + max(waiting_offer_seconds, ended - began)

    # Only the fixed unlimited selector can interleave the allocation table
    # with dispatch. Its per-series decisions do not depend on later groups.
    staged_inputs = (prioritize_new_work and incremental_small and allocation_owners is not None
                     and small_point_admission is not None and not balance_horizons and not single_time_order)
    staged_ready = (staged_inputs and allocation_owner_batch is not None
                    and registration_batch is not None and work_slice is None)
    pending_initial = deque()
    pending_ready_registrations = deque()
    pending_ready_tiers = []
    ready_sequence = count()
    ready_registered = False
    refresh_after_offer = False
    refreshed_initial = set()
    if staged_inputs:
        historical = {cid for cid, _ in known.keys() | held_keys.keys()}

        def earliest(candidate):
            cid = candidate['configuration_id']
            if cid in empty_initial_history and cid not in historical and candidate['ready']:
                return fixed_grid_start(candidate, policy)
            return policy['grid']['min_k'], candidate['M']

        pending_initial.extend(sorted(((earliest(c), c) for c in candidates), key=lambda row: row[0]))

    def register_batch(batch, *, initial):
        if (handoff := deferred_report()) is not None:
            return handoff
        owners = None
        if staged_ready:
            needs = []
            for c in batch:
                cid, horizon = c['configuration_id'], c['M']
                if (not cid or (initial and cid in refreshed_initial) or not c['ready'] or c.get('execution_needs') or c.get('unsupported_horizon')
                        or c.get('technical_recovery_only') or (initial and cid in empty_initial_history)
                        or c.get('terminal_shot_minimum', 1) <= 1):
                    continue
                if horizon not in fixed_menus:
                    fixed_menus[horizon] = allocation_menu(horizon, policy)
                if vectors := below_floor_vectors(c, fixed_menus[horizon]):
                    needs.append((cid, vectors))
            if needs:
                owners = allocation_owner_batch(needs)
        ids, replay_rows = set(), []
        for index, candidate in enumerate(batch):
            if index % 16 == 0 and (handoff := deferred_report()) is not None:
                return handoff
            cid = candidate['configuration_id']
            if initial and cid in refreshed_initial:
                continue
            if not initial and pending_initial:
                refreshed_initial.add(cid)
            register(candidate, initial=initial, batch_owners=owners)
            group = groups.get((candidate['method'], cid or candidate['name'], candidate['M']))
            if group is not None and group['ready']:
                ids.add(cid)
                if staged_ready and refresh_completions is not None:
                    replay_rows.extend(row for row in group['rows']
                                       if (cid, row['vector']) in registered)
        if (handoff := deferred_report(force=True)) is not None:
            return handoff
        if initial and not pending_initial and on_input_registration is not None:
            on_input_registration(len(groups))
        if refresh_completions is not None and ids:
            if staged_ready:
                refresh_completions(ids, proposals=replay_rows)
            else:
                refresh_completions(ids)

    def pending_registration_point():
        return min((queue[0][0] for queue in (pending_initial, pending_ready_tiers) if queue), default=None)

    unmatched_checked = frozenset()

    def prioritize_registrations():
        # The ordinary frontier still fences selection. Only move validated
        # inputs through the usual owner lookup and receipt checks earlier.
        nonlocal unmatched_checked, pending_initial
        wanted = pending_registration()
        if not wanted or wanted == unmatched_checked:
            unmatched_checked = wanted
            return None
        unmatched_checked = wanted

        def eligible(candidate):
            return (candidate['configuration_id'] in wanted and candidate['ready']
                    and not candidate.get('history_pending') and not candidate.get('execution_needs'))

        batch = nsmallest(registration_batch, (e for e in pending_ready_tiers if eligible(e[2])))
        if batch:
            selected = {seq for _, seq, _ in batch}
            pending_ready_tiers[:] = [e for e in pending_ready_tiers if e[1] not in selected]
            heapify(pending_ready_tiers)
            initial = False
        else:
            indices = (i for i, (_, c) in enumerate(pending_initial)
                       if eligible(c) and c['configuration_id'] not in refreshed_initial)
            selected = set(islice(indices, registration_batch))
            if not selected:
                return None
            remaining = deque()
            for i, entry in enumerate(pending_initial):
                (batch if i in selected else remaining).append(entry)
            pending_initial = remaining
            initial = True
        unmatched_checked = frozenset()
        if (handoff := register_batch([entry[-1] for entry in batch], initial=initial)) is not None:
            return handoff
        if collect_completed():
            deferred.clear()

    def register_next_point(*, after_ready=False):
        nonlocal ready_registered
        # An unchecked placeholder still fences ordinary selection. Verify and
        # offer READY work between placeholder batches so an earlier placeholder
        # cannot delay independent execution. Establish the initial input focus
        # first, then give the initial queue a turn after each READY batch.
        initial = bool(pending_initial) and (not pending_ready_tiers or after_ready or (
            not groups and pending_initial[0][0] < pending_ready_tiers[0][0]))
        batch = []
        if initial:
            point = pending_initial[0][0]
            while (pending_initial and pending_initial[0][0] == point
                   and (registration_batch is None or len(batch) < registration_batch)):
                batch.append(pending_initial.popleft()[1])
        else:
            point = pending_ready_tiers[0][0]
            while pending_ready_tiers and pending_ready_tiers[0][0] == point and len(batch) < registration_batch:
                batch.append(heappop(pending_ready_tiers)[2])
        ready_registered = not initial
        return register_batch(batch, initial=initial)

    if not pending_initial and (handoff := register_batch(candidates, initial=True)) is not None:
        return handoff
    next_progress = 0.
    diagnostic_counts = {}
    last_diagnostic = None
    next_diagnostic = 0.

    def report_search_progress():
        nonlocal next_progress
        if (on_search_progress is None and on_frontier_diagnostic is None) or monotonic() < next_progress:
            return
        started = monotonic()
        next_progress = started + SEARCH_PROGRESS_SECONDS
        counts = dict.fromkeys(('settled', 'outside_domain', 'in_progress', 'input_waiting', 'not_started'), 0)
        for group in groups.values():
            counts[group_progress(group, best_for(group, True), cutoff.dominates)] += 1
        counts['not_registered'] = len(pending_initial) + len(pending_ready_tiers)
        if on_frontier_diagnostic is not None:
            diagnostic_counts.update(counts)
        total = sum(counts.values())
        if on_search_progress is not None:
            on_search_progress(dict(configurations=counts, total=total,
                                    settled_fraction=round((counts['settled'] + counts['outside_domain']) / total, 4)
                                    if total else None,
                                    compute_seconds=round(monotonic() - started, 3)))

    def diagnose_frontier(reason, point, *, input_wait=(), unresolved=None):
        nonlocal last_diagnostic, next_diagnostic
        if on_frontier_diagnostic is None:
            return
        stamp = monotonic()
        signature = reason, point
        if signature == last_diagnostic and stamp < next_diagnostic:
            return
        last_diagnostic, next_diagnostic = signature, stamp + 15
        k, horizon = point if point is not None else (None, None)
        history = waiting_history.get(point, {})
        samples = []
        for group in islice(chain(history.values(), input_wait), 20):
            c = group['candidate']
            if c.get('history_pending'):
                condition = 'stage_history:prior_validation_pending'
            elif c.get('execution_needs'):
                condition = 'register:execution_needs'
            elif not c['ready']:
                condition = 'register:candidate_not_ready'
            else:
                condition = 'register:known_prices_or_exploratory'
            samples.append(dict(configuration=c['configuration_id'], source=c.get('source_configuration_id'),
                                condition=condition, needs=tuple(c.get('execution_needs') or c.get('needs', ()))[:3]))
        ready, missing = readiness_by_horizon.get(horizon, (0, 0))
        record = dict(reason=reason, grid_k=k if k != float('inf') else None, M=horizon,
            ready_candidates=ready, missing_candidates=missing, blocking_at_point=len(history)+len(input_wait),
            ready_heads=len(heads), initial_pending=len(pending_initial), scope_counts=diagnostic_counts.copy(),
            ready_pending=len(pending_ready_registrations)+len(pending_ready_tiers), inputs=samples)
        if unresolved is not None:
            # Why nothing is executable: the first unresolved groups and the
            # condition that keeps each out of the heads (display only).
            stuck = []
            for group in unresolved:
                c = group['candidate']
                statuses = Counter(row['status'] for row in group['rows'])
                open_points = sorted((row['smallest_grid_k'], row['M'] if 'M' in row else c.get('M'), row['status'])
                                     for row in group['rows'] if row['status'] in PROGRESS_UNRESOLVED
                                     and row['smallest_grid_k'] is not None)[:3]
                if c.get('unsupported_horizon'):
                    why = 'unsupported_horizon'
                elif c.get('history_pending'):
                    why = 'history_pending'
                elif not c['ready']:
                    why = 'candidate_not_ready'
                elif c.get('execution_needs'):
                    why = 'execution_needs'
                elif group['prices'] is None and not exploratory:
                    why = 'prices_unknown'
                elif group['ready']:
                    why = 'ready_without_head'
                else:
                    why = 'not_ready_other'
                stuck.append(dict(configuration=c['configuration_id'], why=why, statuses=dict(statuses),
                                  open_points=[list(p) for p in open_points],
                                  needs=tuple(c.get('execution_needs') or c.get('needs', ()))[:3],
                                  waiting_front=list(group['waiting_front']) if group.get('waiting_front') else None))
                if len(stuck) >= 20:
                    break
            record['unresolved'] = stuck
            record['unresolved_why'] = dict(Counter(item['why'] for item in stuck))
        on_frontier_diagnostic(record)

    last_wait = None
    last_input_wait = None
    last_readiness_probe = None
    last_registration_front = None
    while True:
        if selection_io is not None:
            selection_io.begin_round()
        report_search_progress()
        # A same-RUN handoff can arrive with all heads awaiting dispatch.
        # Stop before refreshing history or ranking another wave. The normal
        # summary still records a failure, evidence conflict, or reached limit.
        if rollover_requested is not None and rollover_requested():
            requested_stop = ('STEP_LIMIT' if step_limit is not None and steps >= step_limit
                              else 'USER_REQUESTED_STOP')
            break
        refresh_arrival()
        after_ready, ready_registered = ready_registered, False
        if refresh_ready is not None and not after_ready:
            added = []
            if not pending_ready_registrations and (not pending_ready_tiers or refresh_after_offer):
                refresh_after_offer = False
                added, values = refresh_ready()
                for key, value in values.items():
                    known.setdefault(key, value)
                if staged_ready:
                    # A late candidate may already own a below-floor point.
                    # The exact rank follows the owner check.
                    # Install newly validated smaller points before spending
                    # another cohort on higher points from the old backlog.
                    if added:
                        unmatched_checked = frozenset()
                    for c in added:
                        heappush(pending_ready_tiers, ((policy['grid']['min_k'], c['M']), next(ready_sequence), c))
                    added = []
                elif registration_batch is not None:
                    pending_ready_registrations.extend(added)
            if registration_batch is not None and not staged_ready:
                added = [pending_ready_registrations.popleft()
                         for _ in range(min(registration_batch, len(pending_ready_registrations)))]
            if added and (handoff := register_batch(added, initial=False)) is not None:
                return handoff
        if collect_completed():
            deferred.clear()
        if fatal:
            break
        if price_work_pending is not None and price_work_pending():
            requested_stop = 'WORK_SLICE_YIELDED'
            break
        if (staged_ready and pending_registration is not None and (pending_initial or pending_ready_tiers)
                and (flagged_stop is None or not flagged_stop())):
            if (handoff := prioritize_registrations()) is not None:
                return handoff
            if fatal:
                break
        if kappa_updates is not None and kappa_updates.deltas:
            # A history cohort can still be in flight. Its pending_series()
            # will observe the same checked price once its own grid settles.
            while kappa_updates.deltas:
                (cid, horizon), update = kappa_updates.deltas.popitem()
                checked_prices[cid, horizon] = update
                group = groups.get((name, cid, horizon))
                if on_preparation_progress is not None and group is not None and 'pending_cache' in group:
                    publish_settled_grid(group)
        frontier_changed = series_dirty
        if series_dirty and incremental_small:
            terminal = {}
            for index, (key, group) in enumerate(changed_groups.items()):
                if index % 16 == 0 and (handoff := deferred_report()) is not None:
                    return handoff
                remove_group_points(key, group)
                rows = pending_series(group)
                if rows:
                    point = group['indexed_head'] = point_order(rows[0])
                    ready_heads.setdefault(point, {})[key] = rows[0]
                if (point := group.get('waiting_front')) is not None:
                    group['indexed_wait'] = point
                    points = waiting_history if group['candidate'].get('history_pending') else waiting_inputs
                    points.setdefault(point, {})[key] = group
                if retire_allocations is not None:
                    for row in group['rows']:
                        allocation = (row['configuration_id'], row['vector'])
                        if (row['status'] in (*evaluated, 'COST_PRUNED', 'TECHNICAL_HOLD')
                                and allocation not in retired and allocation in registered
                                and registered[allocation][1] is row):
                            terminal[allocation] = {field: row[field] for field in (
                                'status', 'reason', 'method_cost_cutoff') if field in row}
            if terminal:
                retire_allocations(terminal)
                retired.update(terminal)
            changed_groups.clear()
            front = min(ready_heads, default=None)
            heads = list(ready_heads.get(front, {}).values())
            order_cache, standby_pool, ready_backfill = {}, None, None
            series_dirty = False
        if series_dirty:
            # A pending dispatch does not change any series. Recompute a group's
            # head only after its own evidence changes or it is registered anew.
            while True:
                if walk is not None:
                    walk.refresh()
                cutoff.refresh(groups)
                revision = incumbent_revision
                series = []
                for index, group in enumerate(groups.values()):
                    if index % 16 == 0 and (handoff := deferred_report()) is not None:
                        return handoff
                    if 'pending_cache' not in group:
                        pending_series(group)
                    if group['pending_cache']:
                        series.append(group['pending_cache'])
                # Reading a previously saved out-of-grid PASS can establish
                # an incumbent during this scan, without a new Q3 completion.
                if not adaptive or revision == incumbent_revision:
                    break
                for group in groups.values():
                    group.pop('pending_cache', None)
            if retire_allocations is not None:
                terminal = {key for key, (_, row) in registered.items()
                            if row['status'] in evaluated or row['status'] in ('COST_PRUNED', 'TECHNICAL_HOLD')}
                if cutoff.enabled:
                    for key in terminal.intersection(deferred):
                        if cutoff.is_pruned(registered[key][1]):
                            deferred.pop(key)
                    retired.intersection_update(terminal)
                if terminal - retired:
                    retire_allocations({key: {
                        field: registered[key][1][field]
                        for field in ('status', 'reason', 'method_cost_cutoff')
                        if field in registered[key][1]
                    } for key in terminal - retired})
                    retired.update(terminal)
            heads = [rows[0] for rows in series]
            if finish_small:
                front = min(map(point_order, heads), default=None)
                heads = [row for row in heads if point_order(row) == front]
                waiting_front = min((value for group in groups.values()
                    if (value := group.get('waiting_front')) is not None), default=None)
            order_cache, standby_pool, ready_backfill = {}, None, None
            if walk is not None:
                lookaheads = sorted((g['boundary_lookahead'] for g in groups.values() if g.get('boundary_lookahead')),
                                    key=allocation_order)
                declined = {g['boundary_declined'] for g in groups.values() if g.get('boundary_declined')}
                # A queued early step is withdrawn exactly when the priced walk
                # declines it. A running or finished one is never registered.
                withdrawn = {key for key in declined & speculated
                             if key not in retired_lookaheads and key not in registered}
                if withdrawn and retire_allocations is not None:
                    retire_allocations({key: dict(status='NOT_SELECTED', reason='BOUNDARY_LOOKAHEAD_NOT_EXTENDED')
                                        for key in withdrawn})
                retired_lookaheads.update(withdrawn)
            if leverage_evidence_sink is not None and (balance_horizons or single_time_order):
                leverage_evidence = incumbent_leverage_evidence(name, groups, cutoff, threshold)
                published = leverage_evidence_sink(leverage_evidence)
                if published is not None:
                    leverage_evidence = published
            series_dirty = False
        if pending_ready_registrations:
            diagnose_frontier('READY_BATCH_PENDING', pending_registration_point() or front)
            # Unprocessed configurations can still move the scientific frontier.
            # Dispatch only independent standby work until the batch is indexed.
            if heads and (flagged_stop is None or not flagged_stop()):
                offer_waiting_standby(heads, catching_up=True)
            continue
        active_input_waits = ()
        if incremental_small:
            waiting_front = min(waiting_history, default=None)
            inputs_open = (not prioritize_new_work or input_registrations_pending is None
                           or input_registrations_pending())
            if inputs_open and waiting_inputs:
                scope = input_registration_scope() if prioritize_new_work and input_registration_scope else None
                if scope is None:
                    point = min(waiting_inputs)
                    if waiting_front is None or point <= waiting_front:
                        waiting_front, active_input_waits = point, tuple(waiting_inputs[point].values())
                elif scope:
                    for point in sorted(waiting_inputs):
                        if waiting_front is not None and point > waiting_front:
                            break
                        active_input_waits = tuple(group for group in waiting_inputs[point].values()
                            if group['candidate']['configuration_id'] in scope
                            or (group['candidate'].get('source_configuration_id') in scope
                                and group['candidate'].get('horizon_preparation', {}).get('source_M', -1) >= point[1]))
                        if active_input_waits:
                            waiting_front = point
                            break
        pending_point = pending_registration_point()
        register_first = pending_point is not None and (front is None or pending_point <= front)
        report_input_wait = on_preparation_input_wait is not None and (staged_ready or not register_first)
        waiting_for_small = ((not register_first or report_input_wait)
                             and finish_small and waiting_front is not None and (front is None or waiting_front < front)
                             and await_ready is not None and (flagged_stop is None or not flagged_stop()))
        if report_input_wait:
            input_point = waiting_front if waiting_for_small else None
            if input_point is None:
                inputs = ()
            elif incremental_small:
                inputs = active_input_waits
            else:
                inputs = (g for g in groups.values() if g.get('waiting_front') == input_point
                          and not g['candidate'].get('history_pending'))
            input_ids = frozenset(g['candidate']['configuration_id'] for g in inputs)
            input_wait = (input_point, input_ids) if input_point is not None else None
            if input_wait != last_input_wait or (not staged_ready and input_point is not None and frontier_changed):
                on_preparation_input_wait(name, input_ids)
                last_input_wait = input_wait
        refresh_after_offer = (after_ready and ready_updates_pending is not None
                               and ready_updates_pending() and (flagged_stop is None or not flagged_stop()))
        if register_first or refresh_after_offer:
            # Keep the shared frontier at the earliest unregistered tier.
            # Give verified independent heads a chance to run before reading
            # another READY delivery, then check it before ordinary selection.
            lower = min((p for p in (front, waiting_front, pending_point) if p is not None), default=None)
            diagnose_frontier('REGISTRATION_PENDING', lower,
                              input_wait=active_input_waits if waiting_front == lower else ())
            if lower is not None:
                small_point_admission(lower, wait=False)
            if registration_batch is not None and heads and (flagged_stop is None or not flagged_stop()):
                offer_waiting_standby(heads, catching_up=True)
            if pending_initial or (register_first and not refresh_after_offer):
                if (handoff := register_next_point(after_ready=after_ready)) is not None:
                    return handoff
            continue
        if waiting_for_small:
            diagnose_frontier('INPUT_WAITING' if active_input_waits else 'PRIOR_HISTORY_PENDING',
                              waiting_front, input_wait=active_input_waits)
            if on_small_point_wait is not None and last_wait != (front, waiting_front):
                if incremental_small:
                    blockers = (*waiting_history.get(waiting_front, {}).values(), *active_input_waits)
                else:
                    blockers = [g for g in groups.values() if g.get('waiting_front') == waiting_front]
                blocked = next(iter(blockers))['candidate']
                k, M = waiting_front
                on_small_point_wait(dict(blocking_configuration=blocked['configuration_id'],
                                         blocking_M=M, blocking_grid_k=None if k == float('inf') else k,
                                         blockers_at_point=len(blockers),
                                         reason='PRIOR_HISTORY_PENDING' if blocked.get('history_pending') else 'INPUT_WAITING'))
                last_wait = front, waiting_front
            # Give small points awaiting inputs or history a chance to enter
            # the same wave. When registration is finished, unresolved inputs
            # remain in the report and do not prevent independent work.
            if small_point_admission is not None:
                small_point_admission(waiting_front, wait=False)
            if submit_standby is not None:
                # Skip a recent re-offer only when the selector will not block:
                # more registration or a history batch is already pending.
                offer_waiting_standby(heads, catching_up=pending_point is not None or (
                    history_catchup is not None and history_catchup()))
            if pending_point is not None:
                if (handoff := register_next_point(after_ready=after_ready)) is not None:
                    return handoff
                continue
            if await_ready():
                continue
        last_wait = None
        if finish_small and small_point_admission is not None:
            small_point_admission(front, wait=False)
        proposals = [row for row in heads if (row['configuration_id'], row['vector']) not in deferred]
        if (replan_at_slice and completed_steps >= work_slice
                and (step_limit is None or steps < step_limit)
                and (ready_wave_queued() or completed_steps > work_slice)):
            # Once there is durable work for the next wave, the adaptive
            # planner can move on while the queue keeps dispatching it.
            # A further completed result also lets a serial workload yield.
            requested_stop = ('USER_REQUESTED_STOP' if flagged_stop is not None and flagged_stop()
                              else 'WORK_SLICE_YIELDED')
            break
        if not proposals and deferred:
            diagnose_frontier('DISPATCH_WAIT', front or pending_point)
            if pending_point is not None:
                if (handoff := register_next_point(after_ready=after_ready)) is not None:
                    return handoff
                continue
            if defer_standby_adoption:
                offer_waiting_standby(heads)
            elif lookaheads and {lookahead_key(r) for r in lookaheads} - offered_lookaheads:
                offer_standby(None, last_standby)
            woke = await_dispatch(tuple(deferred.values())) if await_dispatch is not None else False
            # Re-answering an unchanged deferral only matters where a choice
            # itself can end this invocation: a finite budget, a step limit, a
            # draining work slice or STOP. Those keep the full re-answer.
            if isinstance(woke, frozenset) and selective_wake and not (
                    flagged_stop is not None and flagged_stop()):
                # Only these deferrals can answer differently (P5). An empty
                # set rechecks completions, READY candidates and STOP above.
                for key in [key for key, row in deferred.items() if row.get('job_id') in woke]:
                    del deferred[key]
                continue
            if woke or isinstance(woke, frozenset):
                deferred.clear()
                continue
            if rollover_requested is not None and rollover_requested():
                requested_stop = 'USER_REQUESTED_STOP'
            break
        if not proposals:
            diagnose_frontier('NO_READY_HEADS', waiting_front or pending_point or front,
                              unresolved=(group for group in groups.values()
                                          if any(row['status'] in PROGRESS_UNRESOLVED for row in group['rows'])))
            if depth > 1:
                offer_standby(None, [])
            if (not waiting_for_small and await_ready is not None
                    and not (flagged_stop is not None and flagged_stop()) and await_ready()):
                continue
            break
        references = None
        if step_limit is not None and steps >= step_limit:
            diagnose_frontier('STEP_LIMIT', front)
            requested_stop = 'STEP_LIMIT'
            break
        draining = False
        if work_slice is not None and completed_steps >= work_slice:
            can_continue = slice_mode == 'refill' and budget is None and submit_standby is not None
            if slice_mode == 'drain' and budget is None and free is not None:
                # Yield to the adaptive outer planner after the reservations.
                proposals = [row for row in chain(proposals, generation_pool()[0]) if free(row)]
                references = []
                can_continue = bool(proposals)
                draining = True
            if not can_continue:
                requested_stop = 'WORK_SLICE_YIELDED'
                break
        if (finish_small and small_point_admission is not None and not refresh_arrival()
                and (flagged_stop is None or not flagged_stop())
                and not small_point_admission(front, wait=True)):
            diagnose_frontier('SHARED_POINT_ADMISSION', front)
            if prefetch_readiness is not None and science_approved and budget is None and step_limit is None:
                now = monotonic()
                if (last_readiness_probe is None or last_readiness_probe[0] != front
                        or now - last_readiness_probe[1] >= 1):
                    prefetch_readiness(proposals)
                    last_readiness_probe = front, now
            if defer_standby_adoption:
                offer_waiting_standby(proposals, catching_up=staged_ready and pending_point is not None)
            if pending_point is not None and (handoff := register_next_point(after_ready=after_ready)) is not None:
                return handoff
            continue
        last_readiness_probe = None
        if (on_registration_front is not None and front is not None
                and front[0] != float('inf') and last_registration_front is None):
            on_registration_front(front)
            last_registration_front = front
        # Sort with current ownership and the latest completed timing snapshot.
        # Pruning, recovery and dispatch still use their exact checks.
        rank_owned = None
        if reservation_free_many is not None and budget is None and step_limit is None:
            rank_owned = reservation_free_many(proposals) if len(proposals) > 1 else set()
        estimate = (proposal_estimator() if proposal_estimator is not None
                    and (balance_horizons or single_time_order) else None)
        time_order = balance_horizons or (single_time_order and estimate is not None)
        if time_order:
            from itertools import groupby
            from operator import itemgetter
            ranked = sorted(((reservation_priority(row), row) for row in proposals), key=itemgetter(0))
            proposals = [row for _, batch in groupby(ranked, key=itemgetter(0))
                         for row in balance_q3_horizons((row for _, row in batch), lambda row: row, estimate=estimate,
                                                        leverage=leverage if leverage_evidence else None)]
        else:
            proposals.sort(key=lambda row: (*reservation_priority(row), *scaled_reservation_order(
                row, dispatch_key(row), progressive=progressive)))
        if finish_small and rank_owned is not None and kappa_priorities is not None and (ranks := kappa_priorities()):
            prioritize_kappa_q3(proposals, ranks, lambda row: row,
                lane=lambda row: (point_order(row), reservation_priority(row)))
        # A yielded job still owns its allocation and counts against the queue
        # budget. At the cap, keep collecting existing jobs ahead of new work.
        capped = budget is not None and spent + used >= budget
        choice = next((r for r in proposals if not capped or (free is not None and free(r))), proposals[0])
        can_read_early = balance_horizons and answer_now is not None
        is_free = free is not None and (capped or can_read_early) and free(choice)
        if flagged_stop is not None and flagged_stop():
            pending = choice
            requested_stop = 'USER_REQUESTED_STOP'
            break
        if not is_free and capped:
            diagnose_frontier('BUDGET_LIMIT', front)
            pending = choice
            break
        diagnose_frontier('SELECTING_READY_HEAD', front)
        # A saved/free head can expose the next cheap allocation in its
        # series. Do not fill the bounded standby queue with expensive work
        # before reading that immediate result. Owned but still running
        # heads keep the ordinary work-conserving standby path.
        early_answer = can_read_early and is_free
        answer = answer_now(choice) if early_answer else None
        if (not early_answer and defer_standby_adoption and answer_accepted is not None
                and (rank_owned is None or lookahead_key(choice) in rank_owned)):
            # The chosen head already passed the global point gate. Use its
            # durable result before rebuilding the standby ranking.
            answer = answer_accepted(choice)
            early_answer = answer is not None
        revealed_head = (early_answer and answer is not None and
                         answer.get('status') in evaluated)
        if submit_standby is not None and science_approved and not capped and not revealed_head:
            standby = [r for r in proposals if r is not choice]
            if deferred and not draining:
                standby.extend(r for r in heads if (r['configuration_id'], r['vector']) in deferred)
            # Draining has moved free references into the proposals and opens no layers.
            ready_refs, dense, endgame, ordered = ([], [], [], []) if draining else generation_pool()
            if references is None:
                references = ready_refs
            if balance_horizons:
                standby = list(balance_q3_horizons(standby + references + dense, lambda row: row, estimate=estimate,
                                                        leverage=leverage if leverage_evidence else None))
            elif progressive:
                # Equal to a stable sort of heads + references + dense layers.
                from heapq import merge
                standby = list(merge(sorted(standby, key=dispatch_key), ordered, key=dispatch_key))
            else:
                standby += references + dense
            offer_standby(choice, standby + endgame)
        if not early_answer:
            answer = answer_now(choice) if answer_now is not None else (
                backend.answer(choice) if backend is not None else None)
        if answer is not None and answer.get('status') == 'DISPATCH_PENDING':
            deferred[choice['configuration_id'], choice['vector']] = dict(answer, configuration_id=choice['configuration_id'])
            continue
        if answer is not None and answer.get('status') == 'RESELECT_READY':
            yielded.add((choice['configuration_id'], choice['vector']))
            continue
        if answer is None or answer.get('status') in ('BUDGET_EXHAUSTED', 'STOP_REQUESTED'):
            if (answer is not None and answer['status'] == 'BUDGET_EXHAUSTED' and deferred
                    and await_dispatch is not None and await_dispatch(tuple(deferred.values()))):
                deferred.clear()
                continue
            pending = choice
            if answer is not None:
                requested_stop = ('USER_REQUESTED_STOP' if answer['status'] == 'STOP_REQUESTED'
                                  else 'Q3_BUDGET_EXHAUSTED')
            elif rollover_requested is not None and rollover_requested():
                requested_stop = 'USER_REQUESTED_STOP'
            break
        c = groups[name, choice['configuration_id'], choice['M']]['candidate']
        steps += 1
        record(c, choice, answer, selected=True)
        if fatal:
            break

    def summarize():
        from .rpe_df_closure_screening import confirmation_rounds

        cutoff.refresh(groups, force=True)
        if walk is not None:
            walk.refresh()
        rows = []
        winners = []
        closure_confirmations = []
        unresolved_rows = False
        dominated_inconclusive = 0
        unresolved = {'PENDING', 'INPUT_WAITING', 'TECHNICAL_HOLD', 'IN_PROGRESS', 'UNKNOWN', 'INCONCLUSIVE'}
        for group in groups.values():
            c = group['candidate']
            pending_allocations(group)
            if adaptive and group.get('adaptive_wait'):
                unresolved_rows = True
            best = best_for(group, True)
            compare = best_for(group, False)
            blockers = []
            for allocation in group['rows']:
                status = allocation['status']
                if status not in unresolved:
                    continue
                k = allocation['smallest_grid_k']
                cost = allocation['cost']
                if k is not None and (best is None or cost is None
                                      or (cost, k) < (best['cost'], best['smallest_grid_k'])):
                    blockers.append(allocation)
                elif k is not None and status in ('INCONCLUSIVE', 'TECHNICAL_HOLD'):
                    if status == 'INCONCLUSIVE':
                        dominated_inconclusive += 1
                    continue
                unresolved_rows = True
            verdict = ('EVALUATED_MINIMUM' if blockers else 'GRID_MINIMUM_CONFIRMED') if best is not None else (
                'NO_CONFIRMED_GRID_POINT' if blockers or group.get('adaptive_wait') else 'NO_GRID_POINT_MEETS_LIMIT')
            feasible = None
            if exploratory:
                feasible = min((r for r in group['rows'] if r['status'] == O.PASS
                                and r['smallest_grid_k'] is not None),
                               key=lambda r: r['smallest_grid_k'], default=None)
                verdict = exploratory_verdict(best, feasible, blockers, group.get('adaptive_wait'))
            boundary_status = group.get('boundary_status')
            if walk is not None and boundary_status in walk.WAITS:
                unresolved_rows = True
                if best is None:
                    verdict = 'NO_CONFIRMED_GRID_POINT'
                else:
                    verdict = 'PROVISIONAL_EVALUATED_MINIMUM' if exploratory else 'EVALUATED_MINIMUM'
            shared_limit = (cutoff.limits.get(cutoff.shared_key)
                            if cutoff.retain_adaptive_frontier and cutoff.key(group) == cutoff.shared_key else None)
            limited_kappa = shared_limit is not None and (cutoff.incomplete_configuration(group)
                or (group.get('adaptive_stop') or {}).get('reason') in (
                    'METHOD_INCUMBENT_COST', 'METHOD_INCUMBENT_SHOT_FLOOR'))
            if cutoff.incomplete_configuration(group) or limited_kappa:
                verdict = 'METHOD_COST_DOMINATED_CONFIGURATION_UNRESOLVED'
            if c.get('unsupported_horizon'):
                verdict = 'OUTSIDE_QUALIFIED_EVALUATOR_DOMAIN'
            key = dict(c.get('key', {}), M=c['M'])
            spec = (c.get('generated_configuration') or {}).get('spec', {})
            for field in ('formula', 'delta_pf', 'h', 'L_D'):
                if spec.get(field) is not None:
                    key[field] = spec[field]
            if c.get('kappa_value') is not None:
                key['absolute_kappa'] = str(c['kappa_value'])
            row = dict(configuration_id=c['configuration_id'], source_configuration_id=c.get('source_configuration_id'),
                       method=name, M=c['M'], configuration=key, configuration_source=c.get('configuration_source'),
                       needs=c['needs'] + c.get('execution_needs', []),
                       price_status=c.get('price_status'), prices=c.get('prices'),
                       price_evidence=c.get('price_evidence'), price_quote=c.get('price_quote'),
                       signal_source=c.get('signal_source'),
                       best=best, minimum_status=verdict, unresolved_competitors=len(blockers), comparison_best=compare,
                       comparison_delta_RZ=None if best is None or compare is None else compare['cost']-best['cost'],
                       paper_comparison_pending=group.get('paper_comparison_pending'),
                       allocations=group['rows'], promising=len(blockers), required_rounds=c.get('required_rounds'))
            if price_screen is not None:
                deferred_count = sum(r['status'] == 'ESTIMATED_PRICE_DEFERRED' for r in group['rows'])
                if deferred_count:
                    row.update(estimated_deferred=deferred_count, minimum_status='ESTIMATED_PRICE_DEFERRED')
            if limited_kappa:
                row['adaptive_cost_lower_bound'] = shared_limit
            if c.get('technical_recovery_only'):
                row['technical_recovery_only'] = True
                if best is not None:
                    row['minimum_status'] = 'PROVISIONAL_EVALUATED_MINIMUM' if exploratory else 'EVALUATED_MINIMUM'
            if exploratory:
                row.update(mse_feasible=feasible, cost_status='PROVISIONAL' if c.get('prices') else 'UNAVAILABLE',
                           price_source=c.get('price_source'))
            if adaptive:
                row['adaptive_shots'] = dict(wait=group.get('adaptive_wait'), stop=group.get('adaptive_stop'))
            if walk is not None:
                row['adaptive_boundary_status'] = boundary_status
            if 'horizon_preparation' in c:
                row['horizon_preparation'] = c['horizon_preparation']
            if 'signal_closure' in c:
                row['signal_closure'] = c['signal_closure']
            if 'matched_pr_price' in c:
                row['matched_pr_price'] = c['matched_pr_price']
            screening = c.get('closure_screening_rounds') or {}
            if screening:
                row.update(best=None, comparison_best=None, comparison_delta_RZ=None,
                           closure_screening_rounds=screening, closure_screening_best=best,
                           minimum_status='CLOSURE_SCREENING_ONLY')
            rounds = (confirmation_rounds(c['M'], c.get('signal_closure') or {}, screening)
                      if exploratory and name == 'PR_DF' else {})
            if rounds:
                contenders = [r for r in group['rows'] if r['smallest_grid_k'] is not None
                              and r['status'] in (O.PASS, 'INCONCLUSIVE') and not cutoff.dominates(group, r)]
                if contenders:
                    selected = min(contenders, key=lambda r: (r['cost'] is None, r['cost'] or 0,
                                                              r['status'] != O.PASS, r['smallest_grid_k']))
                    confirmation = dict(configuration_id=c['configuration_id'], M=c['M'],
                        rounds=rounds, allocation=selected, signal_source=c.get('signal_source'),
                        status='STRICT_CLOSURE_VALIDATION_REQUIRED')
                    if feasible is not None and selected['status'] != O.PASS:
                        confirmation['screened_feasible_allocation'] = best or feasible
                    closure_confirmations.append(confirmation)
                    if screening:
                        row['minimum_status'] = 'STRICT_CLOSURE_VALIDATION_REQUIRED'
                        unresolved_rows = True
            rows.append(row)
            if best is not None and not screening:
                winners.append((best['cost'], c['M'], c['configuration_id'], best, c))

        def overall(winners):
            if winners:
                cost, _, _, row, c = min(winners, key=lambda w: w[:3])
                return dict(cost=cost, vector=row['vector'], candidate=c, record=knowledge[c['configuration_id'], row['vector']])

        conflicts = {(r['configuration_id'], r['vector']) for g in groups.values() for r in g['rows']
                     if r.get('conflicting_results')} if reconcile else set()
        winning = overall(winners)
        baseline = overall([w for w in winners if w[1] == 12])
        def external(value):
            if value is None or (value['candidate']['configuration_id'], tuple(value['vector'])) in conflicts:
                return None
            c, record = value['candidate'], value['record']
            vector = value['vector']
            row = next((r for r in rows if r['configuration_id'] == c['configuration_id'] and r['M'] == c['M']), None)
            return dict(configuration_id=c['configuration_id'], M=c['M'], configuration=c['key'],
                N_X=O.split(vector)[0], N_Y=O.split(vector)[1], cost=value['cost'],
                MSE_lower=record['MSE_lower'], MSE_upper=record['MSE_upper'], evidence=record['source'],
                aliases=None if row is None or row['best'] is None or row['best']['vector'] != vector else row['best']['aliases'])
        def scope_status(best, groups):
            if price_screen is not None and any(g.get('estimated_deferred') for g in groups):
                return 'ESTIMATED_PRICE_DEFERRED'
            if best is None:
                return 'NO_CONFIRMED_GRID_POINT'
            if best['candidate'].get('technical_recovery_only'):
                return 'PROVISIONAL_EVALUATED_MINIMUM' if exploratory else 'EVALUATED_MINIMUM'
            limit = best['cost']
            can_improve = walk is not None and any(g.get('adaptive_boundary_status') in walk.WAITS for g in groups)
            can_improve = can_improve or any((g.get('adaptive_shots') or {}).get('wait') for g in groups)
            can_improve = can_improve or any(r['smallest_grid_k'] is not None and
                              (r['status'] in unresolved or exploratory and r['status'] == O.PASS and r['cost'] is None)
                              and (r['cost'] is None or r['cost'] < limit)
                              for g in groups for r in g['allocations'])
            can_improve = can_improve or any(g['minimum_status'] == 'STRICT_CLOSURE_VALIDATION_REQUIRED'
                                             for g in groups)
            can_improve = can_improve or any(g['adaptive_cost_lower_bound'] < limit for g in groups
                                             if 'adaptive_cost_lower_bound' in g)
            if exploratory:
                return 'PROVISIONAL_EVALUATED_MINIMUM' if can_improve else 'PROVISIONAL_GRID_MINIMUM'
            return 'EVALUATED_MINIMUM' if can_improve else 'MINIMUM_WITHIN_REGISTERED_CANDIDATES'
        coverage = scope_coverage(method_scope, policy['M'], rows)
        has_pending = any(r['status'] == 'PENDING' for g in rows for r in g['allocations'])
        budget_exhausted = (pending is not None and has_pending and budget is not None
                            and spent + used >= budget)
        scope_wait_is_replayable = False
        if conflicts:
            stop = 'UNRESOLVED_SCALED_SCOPE'
        elif fatal:
            stop = 'UNKNOWN_RESULT'
        elif requested_stop and (requested_stop not in ('WORK_SLICE_YIELDED', 'Q3_BUDGET_EXHAUSTED') or has_pending):
            stop = requested_stop
        elif budget_exhausted:
            stop = 'Q3_BUDGET_EXHAUSTED'
        elif (not rows or coverage['missing_count']) or unresolved_rows or (
                exploratory and any(row.get('mse_feasible') is not None and row.get('cost_status') == 'UNAVAILABLE' for row in rows)):
            stop = 'UNRESOLVED_SCALED_SCOPE'
            scope_wait_is_replayable = not closure_confirmations and not any(
                allocation['status'] in ('TECHNICAL_HOLD', 'UNKNOWN', 'INCONCLUSIVE')
                for group in rows for allocation in group['allocations'])
        elif any(row['minimum_status'] == 'OUTSIDE_QUALIFIED_EVALUATOR_DOMAIN' for row in rows):
            stop = 'SCALED_SCOPE_INCLUDES_UNSUPPORTED_HORIZON'
        else:
            stop = 'EXPLORATORY_GRID_COMPLETE' if exploratory else 'SCALED_SHOT_GRID_COMPLETE'
            if dominated_inconclusive:
                stop += '_WITH_INCONCLUSIVE'
        if (price_screen is not None and stop in GRID_COMPLETE_STOPS
                and any(g.get('estimated_deferred') for g in rows)):
            stop = 'EXPLORATORY_GRID_COMPLETE_WITH_PRICE_DEFERRALS'
        horizon_requests = {}
        for row in rows:
            missing = row.get('required_rounds')
            if not missing:
                continue
            # Base inputs belong to the existing candidate preparation path.
            # All shot vectors for this source share one horizon request.
            preparation = row.get('horizon_preparation')
            rounds = preparation['extension_rounds'] if preparation is not None else missing
            key = (row['source_configuration_id'], row['configuration_id'], row['M'])
            horizon_requests[key] = dict(kind='HORIZON_INPUTS_MISSING', method=name, M=row['M'],
                configuration_id=row['configuration_id'], source_configuration_id=row['source_configuration_id'],
                configuration=row['configuration'], signal_rounds=rounds,
                price_round_axes=[dict(m=m, axis=axis) for m in rounds for axis in ('X','Y')])
            if preparation is not None:
                horizon_requests[key].update(preparation)
        input_requests = list(horizon_requests.values())
        compared = [(r['comparison_best']['cost'], r['M'], r['configuration_id'], r['comparison_best'])
                    for r in rows if r['comparison_best'] is not None]
        reference = min(compared, key=lambda r:r[:3])[3] if compared else None
        shortlist = {}
        if exploratory:
            estimated_order = exploratory_order(w[:3] for w in winners)
            shortlist = dict(cost_stage='EXPLORATORY_SHORTLIST', estimated_order=estimated_order,
                unpriced_feasible=[dict(configuration_id=r['configuration_id'], M=r['M'])
                                   for r in rows if r.get('mse_feasible')
                                   and r.get('closure_screening_best', r['best']) is None])
            if closure_confirmations:
                shortlist['closure_validation_candidates'] = sorted(closure_confirmations,key=lambda r:(
                    r['allocation']['cost'] is None,r['allocation']['cost'] or 0,r['configuration_id']))
        incumbent_scope = 'METHOD_AND_HORIZON' if cutoff.enabled else 'CONFIGURATION_AND_HORIZON'
        if cutoff.external_incumbent is not None and not cutoff.native_horizons:
            incumbent_scope = 'METHOD_ACROSS_HORIZONS'
            shortlist['method_cost_incumbent'] = cutoff.external_incumbent
        return dict(rule=RULE, incumbent_scope=incumbent_scope, incumbent=winning,
                    input_requests=input_requests,
                    trace=trace, held=holds, dispatch_wait=list(deferred.values()), pending_request=pending if pending is None or pending['status'] == 'PENDING' else None, new_calls=used, stop_reason=stop,
                    by_configuration=rows, scaled_shots=dict(policy=policy, scope_coverage=coverage,
                        scope_wait_is_replayable=scope_wait_is_replayable,
                        dominated_inconclusive=dominated_inconclusive, M12_best=external(baseline),
                        M12_minimum_status=scope_status(baseline, [r for r in rows if r['M'] == 12]),
                        all_M_best=external(winning), all_M_minimum_status=scope_status(winning, rows),
                        comparison_only_best=reference,
                        comparison_only_delta_RZ=None if reference is None or winning is None else reference['cost']-winning['cost'],
                        legacy_free_allocation_reference=external(legacy),
                        **({'work_slice': {'completed': completed_steps, 'replayed': replayed_steps}}
                           if slice_counts_new_results else {}), **shortlist))

    if requested_stop == 'USER_REQUESTED_STOP' and (handoff := deferred_report(force=True)) is not None:
        return handoff
    if not (staged_ready and requested_stop == 'USER_REQUESTED_STOP'):
        # A genuine final/limit result keeps its original complete report.
        while pending_registration_point() is not None:
            if (handoff := register_next_point()) is not None:
                return handoff
    # Work below the stop frontier stays in the original queue for Resume.
    if after_drain is not None:
        def finalize():
            completed = collect_completed()
            if reconcile_late_results(reconcile, held_keys, registered, known, knowledge, groups) or completed:
                return summarize()

        after_drain(finalize)
    reconcile_late_results(reconcile, held_keys, registered, known, knowledge, groups)
    return summarize()


def horizon_candidates(candidates, problem, policy, executor=None, catalog=None):
    """Keep base identities for archival reuse and bind shorter views to their owners."""
    from .rpe_method_optimizer import snapshot_q3_routes
    from .rpe_q3_evaluation import M13_RISK, scoped_horizon

    by_id = {r['configuration_id']: r for r in (catalog or {}).get('candidates', [])}
    exploratory = problem.get('search', {}).get('exploratory_cost') is True
    native_horizons = problem.get('search', {}).get('native_hchain_horizons') is True
    scoped_contract = problem.get('search', {}).get('scoped_q3_evaluation')
    legacy_scalar_scope = scoped_contract is None and problem.get('problem', {}).get('system') == 'H4'
    lookup_route = None
    if executor is not None:
        lookup_route = executor.selection_routes() if hasattr(executor, 'selection_routes') else executor.route
    sources = {(c['method'], c.get('source_configuration_id') or c.get('configuration_id'),
                c.get('M', problem['rpe']['M'])) for c in candidates if c.get('configuration_id')}
    result, added_routes = [], []
    def unsupported(method, M, route):
        if (route or {}).get('kind') == 'artificial':
            return False
        if scoped_contract is not None:
            return not scoped_horizon(M, scoped_contract)
        if not legacy_scalar_scope:
            return False
        from run_rpe_optimizer_q3_job import M13_ROUTES
        return M > 13 or (M == 13 and not any(name == method for name, _ in M13_ROUTES))
    for original in candidates:
        original_id = original['configuration_id']
        original_M = original.get('M', problem['rpe']['M'])
        c = dict(original, M=original_M)
        known = by_id.get(original_id) or {}
        c['key'] = dict(c['key'])
        for field in ('formula','delta_pf','h'):
            if known.get(field) is not None:
                c['key'].setdefault(field,known[field])
        kappa = known.get('kappa') or c.get('absolute_kappa')
        if c.get('kappa_value') is None and isinstance(kappa, dict):
            v = kappa.get('value', kappa)
            if isinstance(v, dict) and 'numerator' in v:
                c['kappa_value'] = str(Fraction(int(v['numerator']), int(v['denominator'])))
        if c.get('kappa_value') is None and isinstance(kappa, str):
            c['kappa_value'] = kappa
        base_route = lookup_route(original_id) if lookup_route is not None and original_id and c['ready'] else None
        if (scoped_contract is not None or legacy_scalar_scope) and original_M > 12:
            fixed = (base_route or {}).get('horizon_risk_source')
            parent = (base_route or {}).get('horizon_parent')
            scoped = ((base_route or {}).get('kind') == 'hchain_scoped_q3' and fixed == M13_RISK
                      and scoped_horizon(original_M, base_route.get('provider_contract') or {}))
            if not (original_M == 13 and fixed and (scoped or legacy_scalar_scope and parent and c.get('source_configuration_id'))
                    and (exploratory or len(c.get('prices') or ()) == 28)):
                c['execution_needs'] = list(dict.fromkeys([*c.get('execution_needs', []),
                    'OUTSIDE_VALIDATED_R3_SCALAR_EQUIVALENCE_DOMAIN']))
        if original_M in policy['M']:
            if unsupported(c['method'], original_M, base_route):
                c.update(unsupported_horizon=True, ready=False)
            result.append(c)
        if native_horizons or c.get('technical_recovery_only') or c.get('closure_screening_rounds'):
            continue  # Do not invent other horizon candidates for a replay.
        for M in policy['M']:
            if M == original_M or (original_id and (c['method'], original_id, M) in sources) or original.get('source_configuration_id'):
                continue
            item = dict(c, M=M, name=c['name'] + ':M=' + str(M), source_configuration_id=original_id,
                        key=dict(c['key'], M=M), needs=list(c['needs']), execution_needs=list(c.get('execution_needs', [])))
            item.pop('terminal_shot_minimum', None)  # A different terminal round needs its own bound.
            if original_id:
                item['configuration_id'] = projection_id(original_id, original_M, M)
            if unsupported(c['method'], M, base_route):
                item.update(ready=False, prices=None, unsupported_horizon=True, required_rounds=[],
                            price_status='OUTSIDE_QUALIFIED_EVALUATOR_DOMAIN')
                item['execution_needs'].append('NO_QUALIFIED_Q3_ROUTE_FOR_METHOD_AND_HORIZON')
                result.append(item)
                continue
            price_count = 2 * (original_M + 1)
            if (M < original_M and c['ready'] and original_id
                    and (exploratory or c.get('prices') is not None and len(c['prices']) == price_count)):
                if c.get('prices') is not None and len(c['prices']) == price_count:
                    item['prices'] = c['prices'][:2 * (M + 1)]
                    item['price_status'] = 'REUSED_SOURCE_HORIZON_PREFIX'
                item['price_axes'] = c.get('price_axes', [])[:2 * (M + 1)]
                native = lookup_route(item['configuration_id']) if lookup_route is not None else None
                native_ids = (native or {}).get('configuration_ids')
                if isinstance(native_ids, (list, tuple)) and item['configuration_id'] in native_ids:
                    item['execution_needs'] = [need for need in item['execution_needs']
                                               if need != 'Q3_ROUTE_CONFIGURATION_OR_TEMPLATE']
                    hold = executor.refresh_execution_hold(item['configuration_id'])
                    if hold:
                        item['execution_hold'] = hold
                        item['execution_needs'].append('SAVED_JOB_REVIEW_REQUIRED')
                elif base_route is not None:
                    base_rule = executor.expected_for(original_id, base_route)
                    projection = dict(source_configuration_id=original_id, source_M=original_M, M=M)
                    added_routes.append(dict(base_route, configuration_ids=[item['configuration_id']],
                                             horizon_projection=projection))
                    executor.expected[item['configuration_id']] = dict(base_rule, M=M)
                elif executor is not None:
                    item['execution_needs'].append('SOURCE_HORIZON_ROUTE_UNAVAILABLE')
            else:
                extension = list(range(original_M + 1, M + 1))
                item.update(ready=False, prices=None, price_status='HORIZON_INPUTS_MISSING',
                            required_rounds=extension if c['ready'] else list(range(M + 1)),
                            needs=list(dict.fromkeys(item['needs'] + ['SIGNAL_AND_PRICE_FOR_HORIZON'])))
                if (scoped_contract is not None or legacy_scalar_scope) and M > 12:
                    item['execution_needs'].append('OUTSIDE_VALIDATED_R3_SCALAR_EQUIVALENCE_DOMAIN')
                item['horizon_preparation'] = dict(source_M=original_M, base_inputs_ready=c['ready'],
                    base_preparation_needs=list(c['needs']), extension_rounds=extension,
                    evaluator_preflight_needs=list(dict.fromkeys(item['execution_needs'])))
            result.append(item)
    if added_routes:
        ids = {v['configuration_ids'][0] for v in added_routes}
        remaining = [v for v in executor.routes.get(executor.method, [])
                     if not (v.get('horizon_projection') and v['configuration_ids'][0] in ids)]
        executor.routes[executor.method] = snapshot_q3_routes(added_routes + remaining)
    return result
