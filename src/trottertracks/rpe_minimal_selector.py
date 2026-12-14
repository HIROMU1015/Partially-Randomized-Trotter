"""Saved-only scaled-shot selection. Keep the certified interval lazy until requested."""
from collections import defaultdict
from fractions import Fraction

from . import rpe_method_optimizer as optimizer
from . import rpe_scaled_shots as scaled


def certified_status(answer, threshold):
    # The fixed H-chain adapter has already classified both bounds at this threshold.
    return answer['status']


def select(method, candidates, rows, search, *, on_proposal=None, **options):
    known = {}
    for r in rows:
        vector = optimizer.interleave(r['N_X'], r['N_Y'])
        known[r['configuration_id'], vector] = dict(
            MSE_lower=r.get('MSE_lower'), MSE_upper=r.get('MSE_upper'),
            status=r['outcome_status'], source=r['key'], job=r['key'], allocation_rule=scaled.RULE)

    def propose(row):
        if on_proposal is not None:
            on_proposal(row)
            return dict(status='DISPATCH_PENDING')
        return None

    return scaled.run(method, candidates, known, None, search, Fraction(scaled.EPSILON)**2,
                      None, answer_now=propose, classify_answer=certified_status, **options)


def registered_prices(prices):
    return [optimizer.frac(x) for x in prices]


def replay(rows, market, state):
    """One snapshot, no evaluator or queue. Report the current grid head per series."""
    groups = defaultdict(list)
    for r in rows:
        if 'configuration_id' in r:
            groups[r['kind'], r['configuration_id']].append(r)
    leaders, pending = {}, []
    search = state['problem']['search']
    for (method, cid), series in groups.items():
        prices = market.get(cid)
        candidate = dict(configuration_id=cid, method=method, M=len(series[0]['N_X'])-1,
                         key={}, terminal_shot_minimum=state.get('terminal_minima', {}).get(cid, 1), name=cid, needs=[], labels=[], ready=True,
                         prices=registered_prices(next(iter(prices.values()))) if prices else None)
        result = select(method, [candidate], series, search)
        if head := result['pending_request']:
            pending.append((method, cid, head['N_X'], head['N_Y']))
        if best := result['scaled_shots']['all_M_best']:
            rank = best['cost'], best['M'], cid
            if method not in leaders or rank < leaders[method][0]:
                leaders[method] = rank, best
    return {k: v[1] for k, v in leaders.items()}, pending


class IncrementalSearch:
    """Refresh only affected fixed-grid series; feed ready proposals to the planner."""
    def __init__(self):
        self.series = defaultdict(dict)
        self.results = {}
        self.offered = defaultdict(set)
        self.started = False
        self.ready = {}

    def __call__(self, planner):
        state = planner.state
        if 'problem' not in state:
            return
        answers = planner.answers
        if not self.started:
            for row in answers.rows.values():
                if 'configuration_id' in row:
                    self.series[row['kind'], row['configuration_id']][row['key']] = row
            self.started = True
        for method, cid in sorted(answers.dirty):
            if method.startswith('PREPARATION:'):
                continue
            key = method, cid
            rows = self.series[key]
            template = state.get('routes', {}).get(cid)
            if not rows and not template:
                continue
            prices = state.get('prices', {}).get(cid, {}).get('methods', {})
            axes = next(iter(prices.values()))['axes'] if prices else []
            horizon = (len(next(iter(rows.values()))['N_X'])-1 if rows else template['expected']['M'])
            candidate = dict(configuration_id=cid, name=cid, method=method, key={}, ready=True,
                             M=horizon, labels=[], needs=[],
                             terminal_shot_minimum=state.get('terminal_minima', {}).get(cid, 1),
                             prices=registered_prices([x['unit_price_RZ'] for x in axes]) if axes else None)
            result = select(method, [candidate], rows.values(), state['problem']['search'])
            self.results[key] = result['scaled_shots']['all_M_best']
            self.ready.pop(key, None)
            for previous in self.offered.pop(key, ()):
                answers.pending.pop(previous, None)
            if template and (head := result['pending_request']):
                self.ready[key] = candidate, template
                request = dict(template, **{k: head[k] for k in ('N_X', 'N_Y', 'origin')})
                self.offered[key].add(answers.offer(request, priority=template.get('priority', [0])))

    def changed(self, row):
        if 'configuration_id' in row:
            self.series[row['kind'], row['configuration_id']][row['key']] = row

    def prefetch_standby(self, planner):
        """Use the scaled selector's own pruning and standby order, without adopting."""
        from .rpe_minimal_planner import Answers
        offers = Answers()
        for key, (candidate, template) in self.ready.items():
            def request(row):
                return dict(template, **{k: row[k] for k in ('N_X', 'N_Y', 'origin')})
            view = offers.method(request)
            select(key[0], [candidate], self.series[key].values(), planner.state['problem']['search'],
                   submit_standby=view.prefetch_standby)
        return offers.pending.values()
