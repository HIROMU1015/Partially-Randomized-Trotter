"""Common adaptive search for fixed-input H-chain providers.

The seed PLAN fixes families, scientific inputs and exact mapper data. Further
logical κ points are selected by the same rule as the physical-schedule driver.
"""
from collections import defaultdict
from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path

from .rpe_kappa_schedule import _frac
from .rpe_schedule_search import adaptive_kappa_points, adaptive_point_status, width_ratios_to_two


from .rpe_hchain_mapper import family_key, physical_schedule, mapped_case, verify_mapper


def seed_scope(scope, *, width_increment=1):
    """Construct the next fixed seed scope, without evaluating the Hamiltonian."""
    result = deepcopy(scope)
    widths = [str(value) for value in width_ratios_to_two(scope['h'], width_increment)]
    for method, rule in result['methods'].items():
        rule['width_over_h'] = list(widths)
        if method == 'PR_DF':
            rule['kappas'] = ['1', '2', '4']
    return result


def kappa_frontier(cases, results, aliases=None):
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
        row = indexed.get(aliases.get(case['id'], case['id']), {})
        best = row.get('best')
        complete = not row.get('unresolved_competitors') and not (row.get('adaptive_shots') or {}).get('wait')
        verdict = row.get('minimum_status')
        settled = complete and ((best is not None and verdict in ('GRID_MINIMUM_CONFIRMED', 'PROVISIONAL_GRID_MINIMUM'))
                               or (best is None and verdict == 'NO_GRID_POINT_MEETS_LIMIT'))
        status = adaptive_point_status(best, settled)
        families[family].append(dict(kappa=_frac(case['kappa']), status=status,
                                     best=_frac(best['cost']) if status == 'FEASIBLE' else None))
    frontier = []
    for (formula, prefix, width, order), points in sorted(families.items(), key=lambda item: str(item[0])):
        choices, status = adaptive_kappa_points(points)
        frontier.append(dict(formula=formula, prefix=prefix, width_over_h=str(width), K=order,
                             status=status, next=[dict(kappa=str(kappa), reason=reason) for kappa, reason in choices]))
    return frontier


class AdaptiveCases:
    """Replayable candidate additions within the immutable seed family set.

    This is candidate-generation state, not a separate execution/approval
    ledger. The normal preparation and Q3 stores own all actual attempts.
    """
    def __init__(self, plan, seed, worker, path, fixed_sha, *, preserve_seed=False):
        self.plan, self.seed, self.worker = plan, list(seed), worker
        self.path, self.fixed_sha = Path(path), fixed_sha
        self.mapping = plan['adaptive_kappa_mapper']
        verify_mapper(dict(plan, cases=self.seed), worker, self.mapping)
        self.families = {}
        for case in self.seed:
            if case['method'] == 'PR_DF':
                self.families.setdefault(family_key(case), []).append(case)
        if any({_frac(c['kappa']) for c in cs} != {Fraction(1), Fraction(2), Fraction(4)}
               for cs in self.families.values()):
            raise ValueError('Each adaptive family must own all three κ seed points')
        self.waves = []
        self.cases, self.aliases, self.schedules, self.ids = [], {}, {}, set()
        for case in self.seed:
            self._add(case, preserve=preserve_seed)
        if self.path.is_file():
            record = json.loads(self.path.read_bytes())
            if (record['fixed_plan_sha256'] != self.fixed_sha or record['seed_ids'] != self.seed_ids):
                raise ValueError('Adaptive case state belongs to another fixed partition')
            for wave in record['waves']:
                for case in wave:
                    seed = self.families.get(family_key(case), [])
                    if not seed or mapped_case(plan, seed[0], case['kappa'], worker, self.mapping) != case:
                        raise ValueError('Saved adaptive case differs from its fixed family')
                    self._add(case)
                self.waves.append(wave)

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
            key = family_key(case), physical_schedule(case)
            if key in self.schedules and not preserve:
                self.aliases[case['id']] = self.schedules[key]
            else:
                self.schedules.setdefault(key, case['id'])
        self.cases.append(case)
        self.ids.add(case['id'])

    def frontier(self, results):
        return kappa_frontier(self.cases, results, self.aliases)

    def advance(self, results):
        added = []
        # Resolve inexpensive physical aliases immediately, then reevaluate the
        # same common frontier. Actual new cases remain pending until Q3.
        while True:
            wave = []
            for family in self.frontier(results):
                key = family['formula'], family['prefix'], _frac(family['width_over_h']), family['K']
                for point in family['next']:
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
            from .rpe_local0_search import write
            write(self.path, dict(fixed_plan_sha256=self.fixed_sha, seed_ids=self.seed_ids, waves=self.waves), compact=True)
        return added
