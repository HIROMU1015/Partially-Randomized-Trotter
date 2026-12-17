"""Transient price decisions at a PR-DF wave boundary. Nothing here is journaled."""
from collections import Counter, defaultdict

from .rpe_kappa_price_screen import KappaPriceScreen
from .rpe_schedule_search import KAPPA_FAMILY_CLOSED


def pr_group(formula, prefix):
    return ('RTE/' if prefix == 0 else 'PR_DF/') + formula


def comparison_group(case):
    """The optimization objective spans M, step, κ and cut position."""
    if case['method'] == 'PR_DF':
        return pr_group(case['formula'], case['prefix'])
    return case['method'] + '/' + case['formula']


def layer(case):
    return case['rounds'][0]['system'], case['formula'], case['prefix'], case['K']


def configured_layers(plan):
    return sorted({layer(c) for c in plan['cases'] if c['method'] == 'PR_DF'})


class WaveScreen(KappaPriceScreen):
    leader_key = staticmethod(comparison_group)

    def _exploratory_row(self, row):
        projected = super()._exploratory_row(row)
        cid = row['configuration_id']
        case = self.cases.get(cid)
        # An unresolved MSE can block the ordinary minimum, even though
        # SameR already rejected every surviving shot vector on price.
        # A screened second-order row can contain both deferred shots
        # and older outcomes. Recheck the full grid against today's U.
        deferred = (case and comparison_group(case) == 'PR_DF/2nd'
                    and row.get('minimum_status') == 'ESTIMATED_PRICE_DEFERRED')
        if (projected is not row or self.system != 'H4' or not case
                or comparison_group(case) not in ('PR_DF/2nd', 'PR_DF/4th', 'PR_DF/4th(m5_best)')
                or (not deferred and row.get('minimum_status') not in ('PROVISIONAL_EVALUATED_MINIMUM',
                    'MSE_PASS_COST_UNAVAILABLE', 'NO_CONFIRMED_GRID_POINT'))
                or row.get('determination_kappa') or not row.get('allocations')
                or (row.get('adaptive_shots') or {}).get('wait')
                or not self._eligible(case) or cid == self.leaders[self.leader_key(case)][2]):
            return projected
        from .rpe_minimal_samer import price_deferral
        decision = price_deferral(self, row)
        if not decision:
            return row
        return dict(row, determination_kappa=dict(status='PRICE_RULE_DEFERRED',
                    closure_screening_cost=None, price_estimate=decision))

    def dual_prices(self, ceilings):
        # Preserve the actual winner and its shots for final P4 confirmation.
        if not hasattr(self,'original'):
            self.original = self.leaders.copy()
        self.leaders = self.original.copy()
        for group, upper in ceilings.items():
            if group not in self.leaders:
                continue
            if upper is None:
                del self.leaders[group]
            else:
                _,model,cid = self.leaders[group]
                self.leaders[group] = upper,model,cid

    def finalists(self):
        from copy import copy
        original = copy(self)
        original.leaders = getattr(self,'original',self.leaders)
        return KappaPriceScreen.finalists(original)

    def defer_span(self, case, ordered):
        if not super().defer_span(case, ordered):
            return False
        self.deferred[case['id']]['layer'] = layer(case)
        return True


def build_screen(config, plan, cases, rows, current):
    options = config.get('kappa_price_screen') or {}
    if not options.get('layers'):
        return None
    return WaveScreen(plan, cases, rows, current, layers=map(tuple, options['layers']),
                      model_layers=map(tuple, options.get('model_layers', ())))


def report(screen, adaptive, rows, deferred):
    """Count intervals, individual endpoints, and unowned allocations separately."""
    counts = {k:Counter(spans=0, points=0, allocations=0, closed=0, pending_p4=0)
              for k in sorted(screen.layers)}
    for entry in screen.deferred.values():
        counts[entry['layer']]['spans'] += 1
    for row in rows:
        cid = row['configuration_id']
        case = screen.cases.get(cid)
        if case and layer(case) in counts:
            dest = counts[layer(case)]
            dest['allocations'] += deferred.get(cid, 0)
            dest['points'] += row.get('determination_kappa', {}).get('status') == 'PRICE_RULE_DEFERRED'
    states = defaultdict(set)
    for (formula, prefix, _, order, m), (status, *_) in getattr(adaptive, 'family_progress', {}).items():
        key = screen.system, formula, prefix, order
        if key in counts and status == 'CLOSED_BY_PRICE_RULE':
            counts[key]['closed'] += 1
        states[pr_group(formula, prefix)].add(status)
    closed = {g for g, statuses in states.items() if statuses <= KAPPA_FAMILY_CLOSED}
    finalists = {g:r for g,r in screen.finalists().items() if g in closed}
    for winner in finalists.values():
        key = layer(screen.cases[winner['configuration_id']])
        if key in counts:
            counts[key]['pending_p4'] += len({pid for pid,_ in winner['required_p4']})
    summary = {name:sum(v[name] for v in counts.values()) for name in next(iter(counts.values()))}
    summary['upper_by_group'] = {
        group:dict(upper=str(upper), model=model, configuration_id=cid, M=screen.cases[cid]['M'])
        for group, (upper, model, cid) in screen.leaders.items()}
    summary['layers'] = [dict(layer=list(key), **value) for key,value in counts.items()]
    return summary, finalists
