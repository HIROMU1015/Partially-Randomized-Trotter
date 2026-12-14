"""Common adaptive search for fixed-input H-chain providers.

The seed PLAN fixes families, scientific inputs and exact mapper data. Further
logical κ points are selected by the same rule as the physical-schedule driver.
"""
from collections import defaultdict
from copy import deepcopy
from functools import partial
import json
import math
from pathlib import Path

from .rpe_kappa_schedule import _frac
from .rpe_schedule_search import (INITIAL_ABSOLUTE_KAPPA, KAPPA_FAMILY_CLOSED, adaptive_kappa_points,
                                  adaptive_point_status, kappa_remaining_estimate, width_ratios_to_two)


from .rpe_hchain_mapper import family_key, physical_schedule, mapped_case, verify_mapper


def seed_scope(scope, *, width_increment=1):
    """Construct the next fixed seed scope, without evaluating the Hamiltonian."""
    result = deepcopy(scope)
    widths = [str(value) for value in width_ratios_to_two(scope['h'], width_increment)]
    for method, rule in result['methods'].items():
        rule['width_over_h'] = list(widths)
        if method == 'PR_DF':
            rule['kappas'] = [str(k) for k in INITIAL_ABSOLUTE_KAPPA]
    return result


def _kappa_evidence(row):
    if 'determination_kappa' in row:
        return dict(row['determination_kappa'], best=None), row['determination_kappa']['status'] != 'PENDING'
    best = row.get('best')
    complete = not row.get('unresolved_competitors') and not (row.get('adaptive_shots') or {}).get('wait')
    verdict = row.get('minimum_status')
    settled = complete and ((best is not None and verdict in ('GRID_MINIMUM_CONFIRMED', 'PROVISIONAL_GRID_MINIMUM'))
                           or (best is None and verdict == 'NO_GRID_POINT_MEETS_LIMIT'))
    status = adaptive_point_status(best, settled)
    point = dict(status=status, best=_frac(best['cost']) if status == 'FEASIBLE' else None)
    if status == 'FEASIBLE' and verdict == 'PROVISIONAL_GRID_MINIMUM':
        point.update(status='PROVISIONAL_FEASIBLE', closure_screening_cost=point['best'], best=None)
    elif complete and (screened := row.get('closure_screening_best')):
        point.update(status='CLOSURE_SCREENING_FEASIBLE', closure_screening_cost=_frac(screened['cost']), best=None)
    lower = row.get('adaptive_cost_lower_bound')
    if complete and verdict == 'METHOD_COST_DOMINATED_CONFIGURATION_UNRESOLVED' and lower is not None:
        cost = None if best is None else _frac(best['cost'])
        lower = _frac(lower)
        if cost is not None and cost <= lower:
            point.update(status='FEASIBLE', best=cost)
        else:
            point.update(status='COST_LIMITED', best=cost, cost_lower=lower)
    return point, settled


def _kappa_grid_blockers(row, statuses):
    pending = [allocation for allocation in row.get('allocations', ())
               if allocation.get('status') in statuses and allocation.get('smallest_grid_k') is not None]
    best = row.get('best') or {}
    if not pending or best.get('cost') is None:
        return pending
    best_k = best.get('smallest_grid_k')
    cutoff = (_frac(best['cost']), math.inf if best_k is None else _frac(best_k))
    return [a for a in pending if a.get('cost') is None
            or (_frac(a['cost']), _frac(a['smallest_grid_k'])) < cutoff]


def unresolved_kappa_hold(row):
    """Only unavailable or inconclusive competitors prevent a priority boost."""
    return (row.get('minimum_status') in ('OUTSIDE_QUALIFIED_EVALUATOR_DOMAIN', 'STRICT_CLOSURE_VALIDATION_REQUIRED')
            or bool(row.get('technical_recovery_only') or row.get('execution_hold'))
            or bool(_kappa_grid_blockers(row, ('INCONCLUSIVE', 'TECHNICAL_HOLD', 'UNKNOWN'))))


def kappa_frontier(cases, results, aliases=None, *, maximum=None, observe=None, relative_percent=None, filter_choices=None):
    """Next exact κ per physical family, with unresolved results kept separate.

    Never treats an incomplete shot search or cost/method hold as an evaluated
    infeasible point. A proposal is not permission to execute outside PLAN.
    """
    indexed = {row['configuration_id']: row for row in results.get('PR_DF', {}).get('by_configuration', [])}
    aliases = aliases or {}
    families = defaultdict(list)
    for case in cases:
        if case['method'] != 'PR_DF':
            continue
        family = family_key(case)
        physical_id = aliases.get(case['id'], case['id'])
        row = indexed.get(physical_id, {})
        point, settled = _kappa_evidence(row)
        blockers = _kappa_grid_blockers(row, ('INCONCLUSIVE',))
        pending = (dict(configuration_id=case['id'], kappa=str(_frac(case['kappa'])),
                        reason='INCONCLUSIVE_COMPETITOR', count=len(blockers)) if blockers and not settled else None)
        point.update(blocker=pending, kappa=_frac(case['kappa']), physical_id=physical_id)
        families[family].append(point)
    frontier = []
    for (formula, prefix, width, order, horizon), points in sorted(families.items(), key=lambda item: str(item[0])):
        choices, status = adaptive_kappa_points(points, relative_percent=relative_percent)
        if maximum is not None and any(kappa > maximum for kappa, _ in choices):
            choices = [(kappa, reason) for kappa, reason in choices if kappa <= maximum]
            if not choices:
                status = 'KAPPA_LIMIT_REACHED'
        key = formula, prefix, width, order, horizon
        if filter_choices and choices:
            choices = filter_choices(key, choices)
            if not choices:
                status = 'CLOSED_BY_PRICE_RULE'
        if observe is not None:
            observe(key, points, status)
        frontier.append(dict(formula=formula, prefix=prefix, width_over_h=str(width), K=order,
                             status=status, next=[dict(kappa=str(kappa), reason=reason) for kappa, reason in choices]))
        if relative_percent is not None:
            frontier[-1]['relative_percent'] = relative_percent
        if horizon is not None:
            frontier[-1]['M'] = horizon
        deferred = sum(p['status'] == 'PRICE_RULE_DEFERRED' for p in points)
        if deferred:
            frontier[-1]['price_deferred_points'] = deferred
        if (deferred or status == 'CLOSED_BY_PRICE_RULE'
                or any(p['status'] in ('PROVISIONAL_INCONCLUSIVE', 'DOMINATED_KAPPA_POINT') for p in points)):
            frontier[-1]['provisional'] = True
        blocked = [p['blocker'] for p in points if p['blocker']]
        if blocked:
            frontier[-1]['unresolved_points'] = blocked
    return frontier


class AdaptiveCases:
    """Replayable candidate additions within the immutable seed family set.

    This is candidate-generation state, not a separate execution/approval
    ledger. The normal preparation and Q3 stores own all actual attempts.
    """
    def __init__(self, plan, seed, worker, path, fixed_sha, *, preserve_seed=False, protected_seeds=None, snapshot=None):
        self.plan, self.seed, self.worker = plan, list(seed), worker
        self.path, self.fixed_sha = Path(path), fixed_sha
        self.mapping = plan['adaptive_kappa_mapper']
        if snapshot is None:
            verify_mapper(dict(plan, cases=self.seed), worker, self.mapping)
        self.families = {}
        for case in self.seed:
            if case['method'] == 'PR_DF':
                self.families.setdefault(family_key(case), []).append(case)
        if any({_frac(c['kappa']) for c in cs} != set(INITIAL_ABSOLUTE_KAPPA)
               for cs in self.families.values()):
            raise ValueError('Each adaptive family must own all three κ seed points')
        self.waves = []
        self.cases, self.aliases, self.schedules, self.ids = [], {}, {}, set()
        self.cases_by_family, self.family_by_id = defaultdict(list), {}
        record = snapshot
        if record is None and self.path.is_file():
            record = json.loads(self.path.read_bytes())
        self.rule = (record or {}).get('adaptive_kappa_rule')
        self.activation = (record or {}).get('adaptive_kappa_activation')
        self.retired_ids = set((self.activation or {}).get('extra_case_ids', ()))
        if record is not None:
            if record['fixed_plan_sha256'] != self.fixed_sha or record['seed_ids'] != self.seed_ids:
                raise ValueError('Adaptive case state belongs to another fixed partition')
            protected_seeds = record.get('protected_seed_ids')
        self.protected_seeds = None if protected_seeds is None else list(protected_seeds)
        protected = set(self.protected_seeds or ())
        by_id = {case['id']:case for case in self.seed}
        if not protected <= by_id.keys() or len(protected) != len(self.protected_seeds or ()):
            raise ValueError('Invalid protected seeds for fixed partition')
        # An established wave owner takes priority, then a seed carrying
        # evidence. Each protected seed retains its own exact packet and charges.
        for cid in self.protected_seeds or ():
            case = by_id[cid]
            if case['method'] == 'PR_DF':
                self.schedules.setdefault((family_key(case), physical_schedule(case)), cid)
        for case in self.seed:
            keep = preserve_seed if self.protected_seeds is None else case['id'] in protected
            self._add(case, preserve=keep)
        if record is not None:
            for wave in record['waves']:
                for case in wave:
                    seed = self.families.get(family_key(case), [])
                    if snapshot is None and (not seed or mapped_case(
                            plan, seed[0], case['kappa'], worker, self.mapping) != case):
                        raise ValueError('Saved adaptive case differs from its fixed family')
                    self._add(case)
                self.waves.append(wave)
            if self.rule is not None or self.activation is not None:
                from .rpe_pbs_paths import adaptive_kappa_percent
                percent = adaptive_kappa_percent(record)
                prior = (self.activation or {}).get('prior_waves')
                if (percent is None or type(prior) is not int or not 0 <= prior <= len(self.waves)
                        or self.retired_ids and not self.retired_ids <= self.redundant_midpoints(percent, prior_waves=prior)):
                    raise ValueError('Invalid saved adaptive κ transition')

    def save(self):
        from .rpe_local0_search import write
        state = dict(fixed_plan_sha256=self.fixed_sha, seed_ids=self.seed_ids, waves=self.waves)
        if self.rule is not None:
            state.update(adaptive_kappa_rule=self.rule, adaptive_kappa_activation=self.activation)
        if self.protected_seeds is not None:
            state['protected_seed_ids'] = self.protected_seeds
        write(self.path, state, compact=True)

    rule = activation = None
    retired_ids = frozenset()

    @property
    def relative_percent(self):
        return self.rule['relative_percent'] if self.rule else None

    @property
    def search_cases(self):
        return [c for c in self.cases if c['id'] not in self.retired_ids] if self.retired_ids else self.cases

    def redundant_midpoints(self, percent, *, prior_waves=None):
        """Only the last addition per family can still be waiting for its first decision.

        Earlier waves already supplied evidence. Preserve endpoints, expansions,
        aliases (including their owners) and any non-bisection grid requests.
        """
        from bisect import bisect_left
        from .rpe_schedule_search import _kappa_midpoint
        latest = {}
        for wave in self.waves[:prior_waves]:
            groups = defaultdict(set)
            for case in wave:
                groups[family_key(case)].add(case['id'])
            latest.update(groups)
        later = {c['id'] for wave in self.waves[prior_waves:] for c in wave} if prior_waves is not None else set()
        shared = set(self.aliases) | set(self.aliases.values())
        redundant = set()
        for key, family in self.cases_by_family.items():
            if key not in latest:
                continue
            added = latest[key]
            grid = sorted(_frac(c['kappa']) for c in family if c['id'] not in added and c['id'] not in later)
            for case in family:
                if case['id'] not in added or case['id'] in shared:
                    continue
                k = _frac(case['kappa'])
                i = bisect_left(grid, k)
                if (0 < i < len(grid) and _kappa_midpoint(grid[i-1], grid[i], None) == k
                        and _kappa_midpoint(grid[i-1], grid[i], percent) is None):
                    redundant.add(case['id'])
        return redundant

    def activate(self, rule, invocation, extra_ids):
        from datetime import datetime, timezone
        if self.rule is not None:
            if self.rule != rule:
                raise ValueError('Changing the active κ rule would reopen saved families')
            return
        self.rule = dict(rule)
        self.retired_ids = set(extra_ids)
        self.activation = dict(invocation=invocation, utc=datetime.now(timezone.utc).isoformat(),
                               prior_waves=len(self.waves), extra_case_ids=sorted(extra_ids))
        self.save()

    @property
    def seed_ids(self):
        return sorted(c['id'] for c in self.seed)

    @property
    def physical_cases(self):
        return [c for c in self.cases if c['id'] not in self.aliases]

    def _add(self, case, *, preserve=False):
        if case['id'] in self.ids:
            raise ValueError('Repeated adaptive logical case')
        if case['method'] == 'PR_DF':
            family = family_key(case)
            self.cases_by_family[family].append(case)
            self.family_by_id[case['id']] = family
            key = family, physical_schedule(case)
            if self.schedules.get(key) in self.retired_ids and case['id'] not in self.retired_ids:
                self.schedules[key] = case['id']
            elif key in self.schedules and not preserve:
                self.aliases[case['id']] = self.schedules[key]
            else:
                self.schedules.setdefault(key, case['id'])
        self.cases.append(case)
        self.ids.add(case['id'])

    def frontier(self, results, *, families=None, relative_percent=None, price_screen=None, returned=None):
        def screen_choices(key, choices):
            ordered = sorted((c for c in self.cases_by_family[key] if c['id'] not in self.retired_ids),
                             key=lambda c: _frac(c['kappa']))
            protected = (returned or {}).get(key, ())
            keep = []
            for k, reason in choices:
                case = mapped_case(self.plan, self.families[key][0], k, self.worker, self.mapping)
                if (reason == 'ADAPTIVE_INITIAL' or k in protected
                        or (key, physical_schedule(case)) in self.schedules
                        or not price_screen.defer_span(case, ordered)):
                    keep.append((k, reason))
            return keep

        if price_screen is not None:
            price_screen.check_plan(self.plan)
            price_screen.deferred.clear()
            results = price_screen.exploratory_results(results)
        maximum = self.plan["scope"].get("maximum_kappa")
        if self.rule is not None:
            if relative_percent is not None and relative_percent != self.relative_percent:
                raise ValueError('Frontier differs from the active κ rule')
            relative_percent = self.relative_percent
        cases = self.search_cases if families is None else (
            c for key in families for c in self.cases_by_family[key] if c['id'] not in self.retired_ids)
        observe = self._observe_family
        if relative_percent is not None:
            observe = partial(observe, relative_percent=relative_percent)
        return kappa_frontier(cases, results, self.aliases, relative_percent=relative_percent,
                              maximum=None if maximum is None else _frac(maximum), observe=observe,
                              filter_choices=screen_choices if price_screen is not None else None)

    def _observe_family(self, key, points, status, *, relative_percent=None):
        # Advisory progress only: the latest frontier decision seen per family.
        if key not in self.families:
            return
        settled = sum(p['status'] not in ('PENDING', 'UNAVAILABLE') for p in points)
        estimate = kappa_remaining_estimate(points, status, relative_percent=relative_percent)
        row = (status, settled, len(points) - settled, estimate)
        if getattr(self, 'family_progress', None) is None:
            self.family_progress = {}
        if self.family_progress.get(key) != row:
            self.family_progress[key] = row
            self.progress_revision = getattr(self, 'progress_revision', 0) + 1

    def progress(self):
        """Advisory PR_DF κ-family progress for CONTROLLER_STATUS.json.

        The seed PLAN fixes the families; only κ points are added. A family is
        counted from its latest frontier decision in this controller. Families
        not yet decided here are reported as ``unassessed``. ``remaining`` is
        the bisection estimate of :func:`kappa_remaining_estimate`; families
        still extending upward have no bound and are counted separately.
        """
        seen = getattr(self, 'family_progress', None) or {}
        statuses = {}
        settled = pending = remaining = bounded_settled = 0
        extending = 0
        for key in self.families:
            row = seen.get(key)
            if row is None:
                continue
            status, done, waiting, estimate = row
            statuses[status] = statuses.get(status, 0) + 1
            settled += done
            pending += waiting
            if estimate is None:
                extending += 1
            else:
                remaining += estimate
                bounded_settled += done
        assessed = sum(statuses.values())
        closed = sum(n for status, n in statuses.items() if status in KAPPA_FAMILY_CLOSED)
        known = bounded_settled + remaining
        return dict(**({'relative_percent': self.relative_percent} if self.rule else {}),
                    families=len(self.families), assessed=assessed, unassessed=len(self.families) - assessed,
                    closed=closed, by_status=dict(sorted(statuses.items())),
                    kappa_points_settled=settled, kappa_points_pending=pending,
                    kappa_points_remaining_estimate=remaining, families_without_bound=extending,
                    closed_fraction=round(closed / len(self.families), 4) if self.families else None,
                    # Over families with a known bound only.
                    kappa_point_fraction=round(bounded_settled / known, 4) if known else None)

    def live_outcomes(self, completed, settled, configurations, updated_ids, excluded):
        """Carry independent earlier results into an ordinary live κ decision."""
        from .rpe_scaled_shots import independent_kappa_grid

        families = {self.family_by_id[cid] for cid in updated_ids if cid in self.family_by_id}
        ids = {self.aliases.get(case['id'], case['id'])
               for family in families for case in self.cases_by_family[family] if case['id'] not in self.retired_ids}
        outcomes = []
        for cid in sorted(ids - excluded):
            if cid in settled:
                outcomes.append(settled[cid])
                continue
            row = completed.get(cid)
            current = configurations.get(cid)
            if (row and current and current.get('ready') and current.get('signal_source')
                    and not current.get('preparation_hold')
                    and current['signal_source'] == row.get('signal_source')
                    and current.get('prices') is not None and current['prices'] == row.get('prices')
                    and not row.get('technical_recovery_only')
                    and not (row.get('adaptive_shots') or {}).get('stop')
                    and _kappa_evidence(row)[1] and independent_kappa_grid(row.get('allocations', ()))):
                outcomes.append(row)
        return {'PR_DF': {'by_configuration': outcomes}}

    def work_priorities(self, outcomes, excluded, *, configurations=None):
        """Prefer families closer to their next ordinary adaptive decision."""
        families = {self.family_by_id[cid] for cid in outcomes if cid in self.family_by_id}
        ranks = {}
        configurations = {} if configurations is None else configurations
        for family in families:
            ids = {self.aliases.get(case['id'], case['id']) for case in self.cases_by_family[family] if case['id'] not in self.retired_ids}
            pending, costs = set(), []
            held = False
            for cid in ids:
                row = outcomes.get(cid, {})
                point, _ = _kappa_evidence(row)
                if point['status'] == 'PENDING':
                    pending.add(cid)
                    held |= (cid in excluded or bool(configurations.get(cid, {}).get('preparation_hold'))
                             or unresolved_kappa_hold(row))
                    continue
                cost = point.get('cost_lower', point.get('best'))
                if cost is None:
                    cost = point.get('closure_screening_cost')
                if cost is not None:
                    costs.append(cost)
            if held or not pending or pending == ids:
                continue
            rank = (len(pending), not costs, min(costs, default=0))
            ranks.update(dict.fromkeys(pending, rank))
        return ranks

    def advance(self, results, *, updated_ids=None, returned=None, price_screen=None):
        """A supplied price snapshot can defer ordinary spans for this wave only.

        Re-run with full outcomes after a price revision. A conditional
        closure is never persisted as a new case or physical alias.
        """
        if returned:
            returned = {key: {_frac(k) for k in values} for key, values in returned.items()}
        added = []
        families = None if updated_ids is None else {
            self.family_by_id[cid] for cid in updated_ids if cid in self.family_by_id}
        # Resolve inexpensive physical aliases immediately, then reevaluate the
        # same common frontier. Actual new cases remain pending until Q3.
        while True:
            wave = []
            for family in self.frontier(results, families=families, price_screen=price_screen, returned=returned):
                key = family_key(family)
                proposals = list(family['next'])
                if returned and key in returned:
                    sampled = {_frac(c['kappa']) for c in self.cases_by_family[key]}
                    sampled.update(_frac(p['kappa']) for p in proposals)
                    maximum = self.plan['scope'].get('maximum_kappa')
                    proposals.extend(dict(kappa=str(k),reason='PHASE2_GRID_EDGE')
                                     for k in sorted(returned[key]-sampled)
                                     if maximum is None or k<=_frac(maximum))
                for point in proposals:
                    case = mapped_case(self.plan, self.families[key][0], point['kappa'], self.worker, self.mapping)
                    self._add(case)
                    wave.append(case)
            if not wave:
                break
            self.waves.append(wave)
            added.extend(wave)
            if any(c['id'] not in self.aliases for c in wave):
                break
        if added:
            self.save()
        return added
