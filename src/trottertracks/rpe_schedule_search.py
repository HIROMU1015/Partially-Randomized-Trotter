"""SCHEDULE_WIDE_V1: choose kappa by physical 13-round schedules over a wide range, without a fixed centre.

Families are (method, L_D, formula, width); within a family the exact mapper (rpe_kappa_schedule) turns kappa into the
13-round event counts R_m, so a schedule is an interval of kappa and every kappa of it is the same candidate.  kappa=2 and
the saved feasible points are ordinary sampled schedules; nothing is centred on them and no bound of an earlier round
(e.g. [1/2, 8]) is inherited.

Decisions (one call proposes up to ``per_decision`` schedules over all families; independent schedules can run in parallel):
  INIT_FLOOR_SCHEDULE   the schedule where every round has its minimum event count (kappa in (0, floor_end])
  INIT_FAR_SCHEDULE     a geometric ladder floor_end * ladder_ratio^j up to the family's range limit; a rung is skipped when a
                        sampled schedule lies within a factor sqrt(ladder_ratio) (saved feasible points count as sampled)
  REFINE                around the cheapest feasible schedule of each family within ``window`` x the global best: the
                        geometric midpoint towards a neighbour (cheaper neighbour first), moved to the next schedule not yet
                        sampled; resolved when the neighbour is the adjacent schedule or the kappa ratio <= refine_ratio
  EXTEND                a family's best is its highest (lowest) sampled schedule: one step explore_ratio outward
  EXPLORE               the widest gap (log kappa) between sampled schedules, any family, while it exceeds explore_ratio and
                        holds a schedule; interleaved with refinement (``exploit_per_explore`` refinements per exploration)
Range and stop bases, all reported per family:
  PROVEN_COST_FLOOR     with ``price_floor(family, R)`` (one shot per round and axis, the family's price rule) >= the global
                        best, no allocation of that schedule or of any larger kappa can be cheaper (prices grow with R)
  EMPIRICAL_UPPER_STOP  the last ``upper_stop_steps`` sampled schedules above the family best are all dearer by >= margin (or
                        have no feasible point) and their costs do not decrease -- an observation, not a proof
  NO_FEASIBILITY_PROGRESS  a family without a feasible point whose last ``upper_stop_steps`` schedules did not lower the
                        smallest MSE lower bound / tau -- an observation, not a proof
  RANGE_LIMIT           max_kappa (only when no other basis applies)
  RESOLVED              refinement reached adjacent schedules or the ratio limit; gaps are all <= explore_ratio
Point statuses used here: FEASIBLE (best = cheapest verified feasible cost), NO_FEASIBLE_FOUND (its shot search ended
without a feasible point; this is not a proof that every allocation fails), IN_PROGRESS, PENDING, UNAVAILABLE (inputs held or,
in a replay, no saved result).
"""
from fractions import Fraction
import math

from trottertracks import rpe_kappa_schedule as KS

RULE = 'SCHEDULE_WIDE_V1'
DEFAULTS = dict(ladder_ratio='4', explore_ratio='2', refine_ratio='33/32', exploit_per_explore=2, window='3/2',
                upper_stop_steps=2, upper_stop_margin='1/20', max_kappa='65536', per_decision=8)
TINY = Fraction(1, 10 ** 12)
INITIAL_ABSOLUTE_KAPPA = tuple(map(Fraction, (1, 2, 4)))
PROVISIONAL_KAPPA_STATUSES = ('CLOSURE_SCREENING_FEASIBLE', 'PROVISIONAL_FEASIBLE', 'PROVISIONAL_INCONCLUSIVE', 'DOMINATED_KAPPA_POINT')


def width_ratios_to_two(h, increment=1):
    """Return the positive requested-width grid, in units of the fixed h.

    The endpoint is exact, including when the fixed increment does not divide
    two. The physical mapper still computes q and T/q in the usual way.
    """
    h, increment = KS._frac(h), KS._frac(increment)
    if h <= 0 or increment <= 0:
        raise ValueError('Positive h and width increment are required')
    upper = Fraction(2) / h
    return sorted({increment * i for i in range(1, math.floor(upper / increment) + 1)} | {upper})


def coarse_axes(scope):
    """Initial alternating coordinates and the final endpoint for each axis."""
    axes = {}
    for method, requested in scope.items():
        axes[method] = {}
        for name, values in requested.items():
            ordered = sorted({KS._frac(value) for value in values})
            if ordered:
                axes[method][name] = [str(value) for value in sorted(set(ordered[::2]) | {ordered[-1]})]
    return axes


def coarse_priority(axes, method, coordinates):
    """Rank a ready candidate without excluding intermediate coordinates."""
    return int(any(coordinates.get(name) is None or str(KS._frac(coordinates[name])) not in values
                   for name, values in axes.get(method, {}).items()))


def scoped_coarse_priorities(candidates):
    """Rank fixed PLAN candidates with the same coarse axes as width search."""
    coordinates = {}
    scope = {}
    for case in candidates:
        method = case['method']
        names = ('prefix', 'width_over_h', 'kappa') if method == 'PR_DF' else ('prefix', 'width_over_h')
        point = {name: KS._frac(case[name]) for name in names}
        coordinates[case['id']] = method, point
        for name, value in point.items():
            scope.setdefault(method, {}).setdefault(name, set()).add(value)
    axes = coarse_axes(scope)
    return {cid: coarse_priority(axes, method, point) for cid, (method, point) in coordinates.items()}


def requested_widths(problem, spec):
    """Absolute requested PF widths, preserving exact JSON numbers.

    A missing declaration means the historical single-width entry.  In
    particular a JSON float is never parsed through str(float).
    """
    raw = spec.get('search_overrides', {}).get('requested_widths',
        problem.get('search', {}).get('requested_widths'))
    if raw is None:
        return None
    if not isinstance(raw, dict) or not raw:
        raise ValueError('requested_widths must map PR method names to nonempty lists')
    out = {}
    for method, values in raw.items():
        if method not in ('PR_PAULI', 'PR_DF') or method not in spec.get('methods', raw):
            raise ValueError('Unsupported requested-width method: '+method)
        if not isinstance(values, list) or not values:
            raise ValueError('Each method needs at least one requested PF width')
        seen = set(); out[method] = []
        for value in values:
            width = KS._frac(value)
            if width <= 0:
                raise ValueError('Requested PF width must be positive')
            if width not in seen:
                out[method].append(dict(raw=value, exact=str(width)))
                seen.add(width)
    return out


def width_family_key(method, ld, formula, delta, K=2):
    """A search family; kappa is deliberately absent from its identity."""
    return '%s|LD%d|%s|delta=%s|K%s' % (method, ld, formula, KS._frac(delta), 'UNRESOLVED' if K is None else str(K))


def settings(s):
    out = dict(DEFAULTS, **(s or {}))
    for k in ('ladder_ratio', 'explore_ratio', 'refine_ratio', 'window', 'upper_stop_margin', 'max_kappa'):
        out[k] = Fraction(str(out[k]))
    return out


def kappa_bounds(s):
    raw = (s or {}).get('kappa_bounds')
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError('kappa_bounds requires inclusive absolute lower/upper bounds')
    lo, hi = (KS._frac(v) for v in raw)
    if not 0 < lo <= hi:
        raise ValueError('Invalid positive inclusive absolute kappa bounds')
    return lo, hi


def kappa_values(s):
    """An explicit finite absolute-kappa grid, with exact membership."""
    raw = (s or {}).get('kappa_values')
    if raw is None:
        return None
    if not isinstance(raw, list) or not raw:
        raise ValueError('kappa_values requires a nonempty exact positive list')
    values = sorted({KS._frac(v) for v in raw})
    if values[0] <= 0:
        raise ValueError('kappa_values must be positive')
    bounds = kappa_bounds(s)
    if bounds is not None and any(not bounds[0] <= v <= bounds[1] for v in values):
        raise ValueError('kappa_values escape the requested bounds')
    return values


def kappa_allowed(s, value):
    value = KS._frac(value)
    grid, bounds = kappa_values(s), kappa_bounds(s)
    return ((not (s or {}).get('adaptive_absolute_kappa') or value >= 1)
            and (grid is None or value in grid) and
            (bounds is None or bounds[0] <= value <= bounds[1]))


def adaptive_point_status(best, settled, *, unavailable=False):
    """Common eligibility of a κ point for the next frontier decision."""
    if not settled:
        return 'UNAVAILABLE' if unavailable else 'PENDING'
    return 'FEASIBLE' if best is not None else 'NO_FEASIBLE_FOUND'


def adaptive_kappa_points(points, *, historical=False, relative_percent=None):
    """Endpoint expansion and local refinement on the exact 0.1 grid.

    Optional relative_percent stops at a fraction of the lower endpoint.
    It never changes the grid, midpoint, or endpoint expansion.
    Points belong to a single fixed width/formula/split and carry the
    completed shot search's cheapest feasible cost. Cost-limited points
    carry a lower bound and may still lead to another κ. PRICE_RULE_DEFERRED
    points delimit intervals but never initiate a new proposal. Such closure
    is conditional on this price snapshot. Other unresolved points must settle.
    """
    if relative_percent is not None and (historical or relative_percent not in (5, 10, 20)):
        raise ValueError('Expected a relative κ tolerance of 5, 10 or 20 percent on the adaptive grid')
    by_kappa = {KS._frac(p['kappa']): p for p in points}
    missing = [k for k in INITIAL_ABSOLUTE_KAPPA if k not in by_kappa]
    if missing:
        return [(k, 'ADAPTIVE_INITIAL') for k in missing], 'OPEN'
    if any(p['status'] not in ('FEASIBLE', 'NO_FEASIBLE_FOUND', 'COST_LIMITED', 'PRICE_RULE_DEFERRED',
                               *PROVISIONAL_KAPPA_STATUSES)
           for p in points):
        return [], 'WAITING_FOR_POINT'
    ordered = sorted(by_kappa)
    def neighbours(kappa):
        if historical:
            return absolute_kappa_steps(kappa, ordered, by_kappa)
        return _adaptive_kappa_steps(ordered.index(kappa), ordered, by_kappa, relative_percent)

    known = min(((KS._frac(p['best']), k) for k, p in by_kappa.items()
                 if p['status'] in ('FEASIBLE', 'COST_LIMITED') and p.get('best') is not None), default=None)
    provisional = min(((KS._frac(p['closure_screening_cost']), k) for k, p in by_kappa.items()
                      if p['status'] in PROVISIONAL_KAPPA_STATUSES
                      and p.get('closure_screening_cost') is not None), default=None)
    choices = {}
    if not any(p['status'] == 'COST_LIMITED' for p in points):
        if known is not None:
            choices.update(neighbours(known[1]))
    else:
        seen_schedules = set()
        for k in ordered:
            point = by_kappa[k]
            lower = point.get('cost_lower', point.get('best'))
            physical_id = point.get('physical_id', k)
            if physical_id in seen_schedules or point['status'] not in ('FEASIBLE', 'COST_LIMITED') or lower is None:
                continue
            seen_schedules.add(physical_id)  # Identical schedules tie in favour of smaller κ.
            if known is None or (KS._frac(lower), k) <= known:
                choices.update(neighbours(k))
    if provisional is not None and (known is None or provisional[0] < known[0]):
        reason = ('REFINE_CLOSURE_SCREENING_KAPPA' if by_kappa[provisional[1]]['status'] == 'CLOSURE_SCREENING_FEASIBLE'
                  else 'ADAPTIVE_PROVISIONAL_REFINEMENT')
        for k, _ in neighbours(provisional[1]):
            choices.setdefault(k, reason)
    if not choices and any(p['status'] == 'PRICE_RULE_DEFERRED' for p in points):
        if known is not None or provisional is not None or not any(
                p['status'] in ('PROVISIONAL_INCONCLUSIVE', 'PROVISIONAL_FEASIBLE') for p in points):
            return [], 'CLOSED_BY_PRICE_RULE'
    if known is None and provisional is None and not choices:
        if any(p['status'] in ('PROVISIONAL_INCONCLUSIVE', 'PROVISIONAL_FEASIBLE') for p in points):
            return [], 'AWAITING_PROVISIONAL_PRICE'
        return [], 'NO_FEASIBLE_OBSERVED'
    closed = 'REFINED_TO_TENTHS' if relative_percent is None else 'REFINED_TO_RELATIVE_TOLERANCE'
    return list(choices.items()), 'OPEN' if choices else closed


KAPPA_FAMILY_CLOSED = frozenset({'CLOSED_BY_PRICE_RULE', 'REFINED_TO_TENTHS', 'REFINED_TO_RELATIVE_TOLERANCE', 'NO_FEASIBLE_OBSERVED', 'KAPPA_LIMIT_REACHED'})


def kappa_remaining_estimate(points, status, *, relative_percent=None):
    """Advisory count of κ points a family may still need (progress display only).

    The ordinary refinement bisects each exact-tenth interval beside the
    cheapest point, so one side with ``n`` unvisited tenths needs at most
    about ``ceil(log2(n + 1))`` more points. Points without a settled result
    are counted as remaining. Returns ``None`` while the family still extends
    upward or has no comparable point, because then no bound is known.
    For a relative rule, follow each exact midpoint toward the current best.
    This is a projection with a fixed winner, not a bound on future branches.
    """
    if status in KAPPA_FAMILY_CLOSED:
        return 0
    by_kappa = {KS._frac(p['kappa']): p for p in points}
    ordered = sorted(by_kappa)
    pending = sum(p['status'] in ('PENDING', 'UNAVAILABLE') for p in points)
    missing = sum(k not in by_kappa for k in INITIAL_ABSOLUTE_KAPPA)
    costs = []
    for k, p in by_kappa.items():
        cost = p.get('best') if p['status'] in ('FEASIBLE', 'COST_LIMITED') else p.get('closure_screening_cost')
        if cost is not None:
            costs.append((KS._frac(cost), k))
    if not costs:
        return None
    best = min(costs)[1]
    index = ordered.index(best)
    if index == len(ordered) - 1:
        return None
    remaining = 0
    for lo, hi in _kappa_neighbour_intervals(index, ordered):
        if relative_percent is not None:
            while (mid := _kappa_midpoint(lo, hi, relative_percent)) is not None:
                remaining += 1
                if best == lo:
                    hi = mid
                else:
                    lo = mid
            continue
        tenths = max(0, math.ceil(10 * hi) - 1 - math.floor(10 * lo))
        remaining += math.ceil(math.log2(tenths + 1))
    return pending + missing + remaining


def _kappa_midpoint(lo, hi, relative_percent):
    """Use the lower endpoint regardless of which side requested the split."""
    if relative_percent is not None and 100 * (hi - lo) <= relative_percent * lo:
        return None
    lower, upper = math.floor(10 * lo) + 1, math.ceil(10 * hi) - 1
    return None if lower > upper else Fraction((lower + upper) // 2, 10)


def _adaptive_kappa_steps(index, ordered, by_kappa, relative_percent=None):
    """One exact winner's ordinary endpoint or neighbour probes."""
    best = ordered[index]
    if index == len(ordered) - 1:
        return [(2 * best, 'ADAPTIVE_EXTEND_UP')]
    choices = []
    for lo, hi in _kappa_neighbour_intervals(index, ordered):
        middle = _kappa_midpoint(lo, hi, relative_percent)
        if middle is None:
            continue
        neighbour = by_kappa[hi if lo == best else lo]
        cost = neighbour.get('best')
        choices.append((cost is None, Fraction(0) if cost is None else KS._frac(cost),
                        -(hi-lo), middle))
    return [(item[-1], 'ADAPTIVE_REFINE') for item in sorted(choices)]


def plan_adaptive(families, points, s):
    """Shared policy; the ordinary family dispatcher owns numerical generation."""
    from .rpe_pbs_paths import adaptive_kappa_percent
    percent = adaptive_kappa_percent(s)
    proposals, decisions, report = [], [], {}
    for key in sorted(families, key=str):
        mine = [p for p in points if p['family'] == key]
        choices, status = adaptive_kappa_points(mine, relative_percent=percent)
        represented = {families[key].R(KS._frac(p['kappa'])): p for p in mine}
        selected_schedules = set()
        for kappa, reason in choices:
            if kappa_allowed(s, kappa):
                schedule = families[key].R(kappa)
                previous = represented.get(schedule)
                if previous is not None:
                    if previous['status'] in ('FEASIBLE', 'NO_FEASIBLE_FOUND'):
                        proposals.append(dict(family=key, kappa=kappa, reason='ADAPTIVE_PHYSICAL_ALIAS',
                                              alias_kappa=KS._frac(previous['kappa'])))
                        decisions.append(dict(family=key, decision='ADAPTIVE_PHYSICAL_ALIAS', kappa=str(kappa)))
                    else:
                        status = 'WAITING_FOR_POINT'
                    continue
                if schedule in selected_schedules:
                    continue
                selected_schedules.add(schedule)
                proposals.append(dict(family=key, kappa=kappa, reason=reason))
                decisions.append(dict(family=key, decision=reason, kappa=str(kappa)))
        report[key] = dict(family=key, sampled=len(mine), refinement=status,
                           evaluated_kappas=sorted({KS._frac(p['kappa']) for p in mine}))
    feasible = [KS._frac(p['best']) for p in points if p['family'] in families
                and p['status'] == 'FEASIBLE' and p.get('best') is not None]
    waiting = any(row['refinement'] == 'WAITING_FOR_POINT' for row in report.values())
    return proposals[:settings(s)['per_decision']], decisions, dict(
        stop=None if proposals else 'WAIT_FOR_PENDING' if waiting else 'RULE_EXHAUSTED',
        global_best=min(feasible, default=None), families=report)
def kappa_seed_allowed(s, value):
    """Saved evidence becomes a candidate only when the adaptive rule selects it."""
    return kappa_allowed(s, value) and (not (s or {}).get('adaptive_absolute_kappa')
                                       or KS._frac(value) in INITIAL_ABSOLUTE_KAPPA)


def plan_grid(families, points, s):
    """Enumerate only requested grid values, without off-grid representatives.

    Distinct requested kappas remain visible even if their physical schedules
    coincide. The ordinary completion/evidence identity path owns that reuse.
    No empirical trend closes unvisited grid points.
    """
    grid = kappa_values(s)
    settings_ = settings(s)
    points = [p for p in points if p['family'] in families and KS._frac(p['kappa']) in grid]
    seen = {(p['family'], KS._frac(p['kappa'])) for p in points}
    feasible = [p['best'] for p in points if p['status'] == 'FEASIBLE' and p.get('best') is not None]
    proposals, decisions, report = [], [], {}
    for key in sorted(families, key=str):
        mine = [p for p in points if p['family'] == key]
        missing = [v for v in grid if (key, v) not in seen]
        report[key] = dict(family=key, requested_kappa_values=list(grid),
                           sampled=len(mine), unsampled_kappa_values=missing,
                           upper_basis='EXPLICIT_DISCRETE_GRID',
                           refinement='OPEN' if missing else 'RESOLVED')
    # Distribute each wave across families before proceeding along the grid.
    for value in grid:
        for key in sorted(families, key=str):
            if (key, value) not in seen and len(proposals) < settings_['per_decision']:
                proposals.append(dict(family=key, kappa=value, reason='EXPLICIT_KAPPA_GRID'))
                decisions.append(dict(family=key, decision='EXPLICIT_KAPPA_GRID', kappa=str(value)))
    pending = any(p['status'] in ('PENDING', 'IN_PROGRESS') for p in points)
    stop = None if proposals else 'WAIT_FOR_PENDING' if pending else 'RULE_EXHAUSTED'
    return proposals, decisions, dict(stop=stop, global_best=min(feasible) if feasible else None,
                                     families=report, requested_kappa_values=list(grid))


def plan_adaptive_kappa(families, points, policy):
    """Use exact tenths to refine the local bracket around the feasible minimum."""
    prior = {key: {} for key in families}
    for point in points:
        if point['family'] in prior:
            prior[point['family']][point['kappa']] = point
    reports, scheduled, costs = {}, [], []
    for key, sampled in sorted(prior.items()):
        ordered = sorted(sampled)
        feasible = [p for p in sampled.values() if p['status'] == 'FEASIBLE']
        best = min(feasible, key=lambda p: (p['best'], p['kappa']), default=None)
        if best is not None:
            costs.append(best['best'])
        proposals, status = adaptive_kappa_points(list(sampled.values()), historical=True)
        proposals = [(k, 'INITIAL_ABSOLUTE_KAPPA' if reason == 'ADAPTIVE_INITIAL' else reason)
                     for k, reason in proposals]
        unresolved = status == 'WAITING_FOR_POINT'
        scheduled.append([dict(family=key, kappa=k, reason=reason) for k, reason in proposals])
        reports[key] = dict(family=key, selected_kappa_values=ordered,
                            evaluated_kappa_values=[k for k in ordered if sampled[k]['status'] in
                                                    ('FEASIBLE', 'NO_FEASIBLE_FOUND')],
                            best=None if best is None else dict(kappa=best['kappa'], cost=best['best']),
                            refinement='OPEN' if proposals or unresolved else 'RESOLVED',
                            upper_basis='DOUBLE_ONLY_IF_UPPER_IS_BEST', unevaluated_scope='ALL_OTHER_KAPPA',
                            waiting=unresolved)
    limit = settings(policy)['per_decision']
    from itertools import zip_longest
    ordered = [proposal for wave in zip_longest(*scheduled)
               for proposal in wave if proposal is not None]
    choices = ordered[:limit]
    if policy.get('stream_initial_candidates') is True:
        # These seeds are determined without any Q3 result. Preserve the
        # ordinary decision prefix and leave adaptive refinements within it.
        choices.extend(p for p in ordered[limit:] if p['reason'] == 'INITIAL_ABSOLUTE_KAPPA'
                       and kappa_allowed(policy, p['kappa']))
    stop = None if choices else 'WAIT_FOR_PENDING' if any(r['waiting'] for r in reports.values()) else 'RULE_EXHAUSTED'
    return choices, [dict(p, decision=p['reason']) for p in choices], dict(
        families=reports, global_best=min(costs, default=None), stop=stop)


def _kappa_neighbour_intervals(index, ordered):
    if index > 0:
        yield ordered[index - 1], ordered[index]
    if index < len(ordered) - 1:
        yield ordered[index], ordered[index + 1]


def absolute_kappa_steps(kappa, ordered, sampled):
    position = ordered.index(kappa)
    if kappa == ordered[-1]:
        return [(2*kappa, 'DOUBLE_BEST_UPPER_KAPPA')]
    steps = []
    for left, right in _kappa_neighbour_intervals(position, ordered):
        midpoint = Fraction((10*left + 10*right)//2, 10)
        if left < midpoint < right and midpoint not in sampled:
            steps.append((midpoint, 'REFINE_ABSOLUTE_KAPPA'))
    return steps


def family_rows(lambda_R, h, delta, M=12, J=1):
    """Mapper constants without a configuration: T_m = 2^m h, q_m = ceil(T_m / delta), c_m = lambda_R^2 T_m^2 (exact)."""
    lam, h, delta = Fraction(lambda_R), Fraction(h), Fraction(delta)
    rows = []
    for m in range(M + 1):
        T = h * 2 ** m;q = math.ceil(T / delta)
        rows.append(dict(m=m, c=lam * lam * T * T, q=q, J=J))
    return rows


class Family:
    def __init__(self, key, rows):
        self.key, self.rows = key, [dict(m=r['m'], c=Fraction(r['c']), q=int(r['q']), J=int(r['J'])) for r in rows]
        up = KS.next_distinct(self.rows, TINY, 'up')
        self.floor_R = tuple(KS.R_vector(self.rows, TINY))
        self.floor_end = up['interval'][0] if up else None

    def R(self, k):
        return tuple(KS.R_vector(self.rows, Fraction(k)))

    def events(self, R):
        return sum(r['q'] * x for r, x in zip(self.rows, R))

    def floor_rep(self):
        return KS.simplest_between(0, self.floor_end) if self.floor_end else Fraction(1)

    def rep(self, k):
        """The simplest rational kappa of k's schedule (the same physical candidate as k)."""
        k = Fraction(k);up = KS.next_distinct(self.rows, k, 'up');down = KS.next_distinct(self.rows, k, 'down')
        start = down['interval'][1] if down else Fraction(0);end = up['interval'][0] if up else k * 2
        return KS.simplest_between(start, end) if start < end else k

    def next(self, k, direction):
        d = KS.next_distinct(self.rows, Fraction(k), direction)
        return None if d is None else d['kappa']

    def snap(self, k, toward, have_R, stop_at=None):
        """k, or the next schedule in direction ``toward`` not in have_R; None at / beyond stop_at or its schedule."""
        guard = 0
        while k is not None and self.R(k) in have_R and guard < 4096:
            k = self.next(k, toward);guard += 1
        if k is None or (stop_at is not None and ((toward == 'up' and k >= stop_at) or (toward == 'down' and k <= stop_at)
                                                  or self.R(k) == self.R(stop_at))):
            return None
        return k

    def between(self, a, b):
        """A schedule strictly between those of a < b exists."""
        n = self.next(a, 'up')
        return n is not None and n < b and self.R(n) != self.R(b)


class BoundedFamily(Family):
    """The same physical schedule mapper, restricted to a closed kappa domain."""
    def __init__(self, original, bounds):
        self.key, self.rows = original.key, original.rows
        self.lower, self.upper = bounds
        self.floor_R = self.R(self.lower)
        self.floor_end = min([self.upper] + [Fraction(n * r['q']) / r['c']
            for n, r in zip(self.floor_R, self.rows) if r['c'] > 0])

    def floor_rep(self):
        return self.lower

    def rep(self, k):
        representative = max(self.lower, min(self.upper, super().rep(k)))
        if self.R(representative) != self.R(k):
            raise ValueError('Bounded representative changed the physical schedule')
        return representative

    def next(self, k, direction):
        row = KS.next_distinct(self.rows, k, direction, [self.lower, self.upper])
        if row is None or not self.lower <= row['kappa'] <= self.upper:
            return None
        return row['kappa']

    def snap(self, k, toward, have_R, stop_at=None):
        k = max(self.lower, min(self.upper, k))
        return super().snap(k, toward, have_R, stop_at)


def _log(x):
    return math.log(float(x))


def plan_wide(families, points, s=None, price_floor=None, *, price_floor_best=None):
    """families: {key: Family}; points: dicts(family, kappa (Fraction), status, best (Fraction|None), min_lower_over_tau).
    Returns (proposals, decisions, report)."""
    if (s or {}).get('adaptive_kappa') is True:
        return plan_adaptive(families, points, s)
    if (s or {}).get('adaptive_absolute_kappa') is True:
        return plan_adaptive_kappa(families, points, s)
    if kappa_values(s) is not None:
        return plan_grid(families, points, s)
    bounds = kappa_bounds(s)
    if bounds is not None:
        families = {k: BoundedFamily(f, bounds) for k, f in families.items()}
        points = [p for p in points if bounds[0] <= p['kappa'] <= bounds[1]]
    s = settings(s)
    if bounds is not None:
        s['max_kappa'] = bounds[1]
    per_family = {k: [] for k in families}
    for p in points:
        if p['family'] in per_family:
            per_family[p['family']].append(p)
    feas = [p['best'] for p in points if p['status'] == 'FEASIBLE' and p.get('best') is not None]
    gbest = min(feas) if feas else None
    cutoff = gbest if price_floor_best is None else price_floor_best
    exploit, explore, init, decisions, report = [], [], [], [], {}
    for key in sorted(families, key=str):
        f, ps = families[key], sorted(per_family[key], key=lambda p: p['kappa'])
        have_R = {f.R(p['kappa']) for p in ps}
        known = [p for p in ps if p['status'] in ('FEASIBLE', 'NO_FEASIBLE_FOUND')]
        fbest = min((p for p in ps if p['status'] == 'FEASIBLE' and p.get('best') is not None), key=lambda p: (p['best'], p['kappa']),
                    default=None)
        rep = dict(family=key, floor_end=f.floor_end, sampled=len(ps), evaluated=len(known),
                   unavailable=sum(1 for p in ps if p['status'] == 'UNAVAILABLE'),
                   kappa_range=[min((p['kappa'] for p in ps), default=None), max((p['kappa'] for p in ps), default=None)],
                   kappa_range_evaluated=[min((p['kappa'] for p in known), default=None), max((p['kappa'] for p in known), default=None)],
                   best=None if fbest is None else dict(kappa=fbest['kappa'], cost=fbest['best']))
        # range limit
        hi, basis = s['max_kappa'], 'RANGE_LIMIT'
        if price_floor is not None and cutoff is not None:
            k = f.floor_end or Fraction(1)
            while k <= s['max_kappa']:
                lb = price_floor(key, f.R(k))
                if lb is not None and lb >= cutoff:
                    hi, basis = k, 'PROVEN_COST_FLOOR';break
                k *= 2
        # empirical upper stop
        ref = fbest['kappa'] if fbest else None
        above = [p for p in known if ref is None or p['kappa'] > ref]
        tail = above[-s['upper_stop_steps']:] if s.get('stop_by_observed_trend', True) and len(above) >= s['upper_stop_steps'] else []
        if fbest and tail:
            costs = [p['best'] if p['status'] == 'FEASIBLE' else None for p in tail]
            dear = all(c is None or c >= fbest['best'] * (1 + s['upper_stop_margin']) for c in costs)
            mono = all(a is None or b is None or b >= a for a, b in zip(costs, costs[1:])) and (costs[-1] is None or costs[0] is None
                                                                                              or costs[-1] >= costs[0])
            if dear and mono and tail[-1]['kappa'] < hi:
                hi, basis = tail[-1]['kappa'], 'EMPIRICAL_UPPER_STOP'
        elif not fbest and tail:
            lows = [p.get('min_lower_over_tau') for p in known]
            if len(lows) > s['upper_stop_steps'] and all(x is not None for x in lows):
                last = lows[-(s['upper_stop_steps'] + 1):]
                if all(b >= a for a, b in zip(last, last[1:])) and tail[-1]['kappa'] < hi:
                    hi, basis = tail[-1]['kappa'], 'NO_FEASIBILITY_PROGRESS'
        rep.update(upper_limit=hi, upper_basis=basis)
        if bounds is not None:
            rep.update(requested_kappa_bounds=list(bounds), bounds_inclusive=[True, True])
        # INIT
        mine = []
        fr = f.floor_rep()
        if f.floor_R not in have_R:
            mine.append((fr, 'INIT_FLOOR_SCHEDULE'))
        if bounds is not None and f.R(bounds[1]) not in have_R and f.R(bounds[1]) != f.floor_R and bounds[1] <= hi:
            mine.append((bounds[1], 'INIT_UPPER_BOUND_SCHEDULE'))
        k = f.floor_end or Fraction(1);half = math.log(float(s['ladder_ratio'])) / 2
        taken = [p['kappa'] for p in ps] + [v for v, _ in mine] + [fr]
        while True:
            k = k * s['ladder_ratio']
            if k > hi:
                break
            if f.R(k) in have_R or any(abs(_log(k / t)) < half for t in taken):
                continue
            mine.append((k, 'INIT_FAR_SCHEDULE'));taken.append(k)
        if mine:
            init += [dict(family=key, kappa=k, reason=r) for k, r in mine]
            decisions.append(dict(family=key, decision='INIT', kappas=[str(k) for k, _ in mine]));report[key] = rep;continue
        # REFINE / EXTEND around the family best (families within window of the global best)
        resolved = True
        if fbest and gbest is not None and fbest['best'] <= s['window'] * gbest:
            i = ps.index(fbest);sides = []
            for j, toward in ((i - 1, 'down'), (i + 1, 'up')):
                if 0 <= j < len(ps):
                    nb = ps[j];c = nb.get('best') if nb['status'] == 'FEASIBLE' else None
                    sides.append((0 if c is not None and c <= fbest['best'] * (1 + s['upper_stop_margin']) else 1, toward, nb))
            sides.sort(key=lambda x: (x[0], x[1]))
            for _, toward, nb in sides:
                a, b = (nb['kappa'], fbest['kappa']) if toward == 'down' else (fbest['kappa'], nb['kappa'])
                if b / a <= s['refine_ratio'] or not f.between(a, b):
                    continue
                mid = Fraction(math.sqrt(float(a * b))).limit_denominator(10 ** 6)
                mid = max(min(mid, b), a)
                k = f.snap(mid, toward, have_R, stop_at=nb['kappa'])
                if k is None:  # the midpoint's schedule is sampled: the first schedule next to the best on that side
                    k = f.snap(fbest['kappa'], toward, have_R, stop_at=nb['kappa'])
                if k is not None and basis == 'PROVEN_COST_FLOOR' and k > hi:
                    k = None  # no allocation of a schedule above the proven floor limit can be cheaper than the global best
                if k is not None:
                    exploit.append((fbest['best'], dict(family=key, kappa=k, reason='REFINE_' + toward.upper(), around=fbest['kappa'],
                                                        neighbour=nb['kappa'])))
                    resolved = False;break
            if resolved:
                top, low = ps[-1], ps[0]
                if fbest is top and fbest['kappa'] * s['explore_ratio'] <= hi:
                    k = f.snap(fbest['kappa'] * s['explore_ratio'], 'up', have_R)
                    if k is not None and k <= hi:
                        exploit.append((fbest['best'], dict(family=key, kappa=k, reason='EXTEND_UP', around=fbest['kappa'])));resolved = False
                if resolved and fbest is low and f.R(fbest['kappa']) != f.floor_R:
                    k = f.snap(fbest['kappa'] / s['explore_ratio'], 'down', have_R)
                    if k is not None:
                        exploit.append((fbest['best'], dict(family=key, kappa=k, reason='EXTEND_DOWN', around=fbest['kappa'])));resolved = False
        rep['refinement'] = 'RESOLVED' if resolved else 'OPEN'
        # EXPLORE gaps (below the family's upper limit)
        gaps = 0
        for a, b in zip(ps, ps[1:]):
            if a['kappa'] >= hi:
                break
            top = min(b['kappa'], hi)
            if top / a['kappa'] > s['explore_ratio'] and f.between(a['kappa'], top):
                k = f.snap(Fraction(math.sqrt(float(a['kappa'] * top))).limit_denominator(10 ** 6), 'up', have_R, stop_at=top)
                if k is not None:
                    explore.append((-_log(top / a['kappa']), dict(family=key, kappa=k, reason='EXPLORE_GAP', gap=[a['kappa'], top])));gaps += 1
        if ps and ps[-1]['kappa'] * s['explore_ratio'] <= hi and basis != 'EMPIRICAL_UPPER_STOP':
            k = f.snap(ps[-1]['kappa'] * s['explore_ratio'], 'up', have_R)
            if k is not None and k <= hi:
                explore.append((-_log(hi / ps[-1]['kappa']), dict(family=key, kappa=k, reason='EXPLORE_UP', gap=[ps[-1]['kappa'], hi])));gaps += 1
        rep['open_gaps'] = gaps;report[key] = rep
    exploit.sort(key=lambda x: (x[0], str(x[1]['family'])));explore.sort(key=lambda x: (x[0], str(x[1]['family'])))
    out, seen = list(init), {(p['family'], families[p['family']].R(p['kappa'])) for p in init}
    ex, xp = [p for _, p in exploit], [p for _, p in explore];n = 0
    while len(out) < max(s['per_decision'], len(init)) and (ex or xp):
        take = ex if ex and (n % (s['exploit_per_explore'] + 1) != s['exploit_per_explore'] or not xp) else xp
        p = take.pop(0);n += 1
        k = (p['family'], families[p['family']].R(p['kappa']))
        if k not in seen:
            seen.add(k);out.append(p)
    if price_floor is not None and price_floor_best is not None:
        kept=[]
        for p in out:
            lower=price_floor(p['family'],families[p['family']].R(p['kappa']))
            if lower is not None and lower>=cutoff:
                decisions.append(dict(family=p['family'],decision='PROVEN_COST_FLOOR',
                    kappa=str(p['kappa']),lower=str(lower),incumbent=str(cutoff)))
            else:
                kept.append(p)
        out=kept
    for p in out:
        p['kappa'] = families[p['family']].rep(p['kappa'])
        if bounds is not None and not bounds[0] <= p['kappa'] <= bounds[1]:
            raise ValueError('Physical schedule proposal escaped the requested absolute domain')
        if p['reason'] not in ('INIT_FLOOR_SCHEDULE', 'INIT_FAR_SCHEDULE'):
            decisions.append(dict(family=p['family'], decision=p['reason'], kappa=str(p['kappa'])))
    pending = [p for p in points if p['status'] in ('PENDING', 'IN_PROGRESS')]
    stop = None
    if not out:
        stop = 'WAIT_FOR_PENDING' if pending else 'RULE_EXHAUSTED'
    return out, decisions, dict(stop=stop, global_best=gbest, families=report)
