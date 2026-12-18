"""Saved-only scaled-shot selection. Keep the certified interval lazy until requested."""
from collections import defaultdict
from fractions import Fraction

from . import rpe_method_optimizer as optimizer
from . import rpe_scaled_shots as scaled
from .rpe_minimal_screen import comparison_group, pr_group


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
        self.heads = {}
        self.standby = {}
        self.allocations = {}
        self.leaders = {}
        self.loop = None
        self.deferred = {}
        self.screened = {}
        self.price_screen = None

    def __call__(self, planner):
        if self.started or not getattr(planner, 'run', {}).get('h68_hold'):
            return self._select(planner)
        # Build the H6/H8 grid in one batch. Keep young collections enabled
        # and let StageOne.defer collect the old generation at first dispatch.
        import gc
        thresholds = gc.get_threshold()
        try:
            gc.set_threshold(*thresholds[:2], max(thresholds[2], len(planner.answers.rows)))
            return self._select(planner)
        finally:
            gc.set_threshold(*thresholds)

    def _select(self, planner):
        state = planner.state
        if 'problem' not in state:
            planner.answers.dirty.clear()
            return
        answers = planner.answers
        if not self.started:
            for row in answers.rows.values():
                if 'configuration_id' in row:
                    self.series[row['kind'], row['configuration_id']][row['key']] = row
            answers.dirty.update((r['method'], cid) for cid, r in state.get('routes', {}).items())
            self.started = True
        if 'plan' in state and self.loop is None:
            from .rpe_minimal_loop import Round
            self.loop = Round(planner, self)
        stage = getattr(self.loop,'stage1',None)
        widths_changed = stage and getattr(self.loop,'closing',None) and stage.widths.configure(self.loop)
        if stage and getattr(self.loop,'closing',None):
            widths_changed = stage.pr_widths.configure(self.loop) or widths_changed
        if widths_changed:
            stage.retry = True
        if not widths_changed and not answers.dirty and self.loop is not None and self.loop.started:
            direct = getattr(self.loop,'leader_prices',None)
            if getattr(self.loop,'stage1',None) and getattr(self.loop,'closing',None):
                if not self.loop.closing.neighbors.received():
                    return
                self.loop.stage1.retry = True
            else:
                if not getattr(direct,'neighbors',None) or not direct.neighbors.received():
                    return
                self.update_leaders(planner)
                if not answers.dirty:
                    return
        self.refresh(planner)
        if self.loop:
            while True:
                changed = answers.dirty
                answers.dirty = set()
                try:
                    self.loop.advance(changed)
                    planner.issues.pop(('advance', 'retry'), None)
                except OSError as exc:
                    # The index cursor already moved. Retry this delta and
                    # any changes made before the error on the next tick.
                    answers.dirty.update(changed)
                    planner.issue('advance', 'retry', exc)
                    return
                except Exception:
                    answers.dirty.update(changed)
                    raise
                if not answers.dirty:
                    break
                self.refresh(planner)
            if getattr(self.loop, 'stage1', None):
                try:
                    self.loop.stage1.schedule()
                    planner.issues.pop(('h68','schedule'),None)
                except Exception as exc:
                    planner.issue('h68','schedule',exc)
            if getattr(self.loop, 'leader_prices', None):
                self.update_leaders(planner)
        else:
            answers.dirty.clear()

    def update_leaders(self, planner):
        direct = self.loop.leader_prices
        previous = direct.ceilings
        try:
            direct.update()
            planner.issues.pop(('leader_selection','retry'),None)
        except Exception as exc:
            planner.issue('leader_selection','retry',exc)
            return
        for group in previous.keys() | direct.ceilings.keys():
            if (group.startswith(('PR_DF/','RTE/')) and
                    previous.get(group,False) != direct.ceilings.get(group,False)):
                self.loop.rebuild = True
                self.loop.samer.reprice = True
                planner.answers.dirty.update(('PR_DF',cid) for _,_,cid in self.ranked.get(group,()))

    def screening(self, planner, template):
        if self.price_screen is None or template is None:
            return {}
        screen = self.price_screen
        if template['method'] != 'PR_DF':
            screen = getattr(self.loop,'stage1',None)
            if not screen or template['method'] not in screen.allowed_methods or not screen.upper:
                return {}
        from .rpe_minimal_import import scientific_key

        def owners(cid, vectors):
            owned = set()
            for v in vectors:
                nx, ny = optimizer.split(v)
                req = allocation_request(template, dict(N_X=nx, N_Y=ny, origin={}))
                key = scientific_key(req)
                if key in planner.count or key in planner.assigned or key in planner.answers.rows:
                    owned.add(v)
            return owned
        return dict(price_screen=screen, allocation_owners=owners)

    def refresh_routes(self, planner, ids=None):
        dirty = planner.answers.dirty
        planner.answers.dirty = {(r['method'],cid) for cid,r in planner.state.get('routes', {}).items()
                                 if (r['method'] == 'PR_DF' or getattr(self.loop,'stage1',None))
                                 and (ids is None or cid in ids)}
        try:
            self.refresh(planner)
        finally:
            planner.answers.dirty = dirty

    def refresh(self, planner):
        state, answers = planner.state, planner.answers
        changed = set()
        for method, cid in sorted(answers.dirty):
            if method.startswith('PREPARATION:'):
                continue
            key = method, cid
            try:
                self.heads.pop(cid, None)
                if method=='TRUNCATED_PF' and cid in getattr(getattr(self.loop,'stage1',None),'cut_ids',()):
                    # Retain all accepted series, but do not generate a leader,
                    # diagnostic, V2 head, price request or standby for this split.
                    continue
                rows = self.series[key]
                if self.loop and cid not in self.loop.cases and rows and all(r.get('neighbor') for r in rows.values()):
                    continue
                for k in list(rows):
                    if k not in answers.rows:
                        del rows[k]
                self.standby.pop(key, None)
                template = state.get('routes', {}).get(cid)
                if not rows and not template:
                    continue
                prices = state.get('prices', {}).get(cid, {}).get('methods', {})
                axes = next(iter(prices.values()))['axes'] if prices else []
                direct = getattr(self.loop, 'leader_prices', None)
                if direct and method in ('FULL_PF','TRUNCATED_PF'):
                    axes = direct.axes(axes)
                horizon = (len(next(iter(rows.values()))['N_X'])-1 if rows else template['expected']['M'])
                candidate = dict(configuration_id=cid, name=cid, method=method, key={}, ready=True,
                                 M=horizon, labels=[], needs=[],
                                 terminal_shot_minimum=state.get('terminal_minima', {}).get(cid, 1),
                                 prices=registered_prices([x['unit_price_RZ'] for x in axes]) if axes else None)
                precision = getattr(self.loop, 'precision', None)
                selected = rows.values()
                if precision and precision.overrides:
                    selected = [dict(a,outcome_status=precision.overrides[k]) if k in precision.overrides
                                else a for k,a in rows.items()]
                def ordinary(**options):
                    return select(method, [candidate], (a for a in selected
                                  if not a.get('standby') or a['key'] in answers.adopted),
                                  state['problem']['search'], **options)
                result = ordinary()
                # A standby answer is adopted only when the ordinary selector asks for it.
                while head := result['pending_request']:
                    saved = next((r for r in rows.values() if r.get('standby')
                                  and r['key'] not in answers.adopted
                                  and all(head[k] == r[k] for k in ('N_X', 'N_Y'))), None)
                    if saved is None:
                        break
                    answers.adopted[saved['key']] = saved
                    result = ordinary()
                self.results[key] = result['scaled_shots']['all_M_best']
                changed.add(method)
                if state.get('cases'):
                    self.allocations[cid] = result['by_configuration'][0]
                    if getattr(self.loop,'closing',None):
                        self.loop.closing.dirty.add(cid)
                stage = getattr(self.loop,'stage1',None)
                reference = stage and stage.reference(self.loop.cases[cid])
                if not reference and not template and self.loop and rows and result['pending_request']:
                    # An inherited allocation may expose a new head after a price revision.
                    # Only open the accepted input when the selector actually asks for it.
                    self.loop.inherit_route(next(iter(rows.values())))
                    template = state['routes'][cid]
                # Retain the unscreened rows for the next price revision.
                if getattr(self.loop,'closing',None):
                    self.deferred.pop(cid,None)
                    self.screened.pop(cid,None)
                if options := self.screening(planner, template):
                    result = ordinary(**options)
                    projected = result['by_configuration'][0]
                    self.deferred[cid] = projected.get('estimated_deferred', 0)
                    if self.deferred[cid]:
                        self.screened[cid] = projected
                    else:
                        self.screened.pop(cid, None)
                self.ready.pop(key, None)
                for previous in self.offered.pop(key, ()):
                    answers.pending.pop(previous, None)
                if not reference and template and (head := result['pending_request']):
                    self.ready[key] = candidate, template
                    if planner.run.get('monitor_version'):
                        self.heads[cid] = head
                    request = allocation_request(template, head)
                    self.offered[key].add(answers.offer(
                        request, priority=state.get('priorities', {}).get(cid, [0]),
                        dependencies=state.get('dependencies', {}).get(cid, ())))
                planner.issues.pop(('series', key), None)
            except Exception as exc:
                planner.issue('series', key, exc)
                changed.add(method)
                self.ready.pop(key, None)
                self.results.pop(key, None)
                self.allocations.pop(cid, None)
                self.screened.pop(cid, None)
                self.deferred.pop(cid, None)
                for previous in self.offered.pop(key, ()):
                    answers.pending.pop(previous, None)
        if changed:
            # A bare selector (without a PLAN) has no formula or prefix.
            winners = {}
            ranked = defaultdict(list)
            for (method, cid), result in self.results.items():
                if result:
                    group = (comparison_group(self.loop.cases[cid])
                             if self.loop and not getattr(self.loop,'incremental',False) else method)
                    rank = result['cost'], result['M'], cid
                    ranked[group].append(rank)
                    if group not in winners or rank < winners[group][0]:
                        winners[group] = rank, result
            self.ranked = ranked
            self.leaders = {group:dict(configuration_id=r['configuration_id'], M=r['M'],
                                       cost=str(r['cost']), key=r['evidence'])
                            for group, (_, r) in winners.items()}
        if changed and state.get('leaders', {}) != self.leaders:
            if getattr(self.loop, 'samer', None):
                state['leaders'] = self.leaders.copy()
            else:
                planner.record(leaders=self.leaders.copy())

    def wave(self, planner):
        from .rpe_minimal_wave import frontier, price_cohorts, screen
        from .rpe_minimal_store import interval
        state = planner.state
        cases = state['cases']
        rows = list(self.allocations.values())
        current = {(r['physical_id'], r['axis']): r for r in state.get('direct', ())}
        groups, prices, following = frontier(cases, rows, current, state['adaptive'], state['scope'], state=state)
        indexed = {c['id']:c for c in cases}
        allowed = None
        if planner.run.get('molecule') == 'H4':
            allowed = price_cohorts(indexed, rows, state, (
                (pr_group(v['formula'], v['prefix']), v['status']) for v in following))
        actions, _, _ = screen(indexed, rows, state, state['scope']['price_paths'],
                               lambda k: optimizer.frac(interval(planner.answers.rows[k])[1]),
                               price_groups=allowed)
        return groups, prices, following, actions

    def changed(self, row):
        if 'configuration_id' in row:
            self.series[row['kind'], row['configuration_id']][row['key']] = row

    def prefetch_standby(self, planner):
        """Use the scaled selector's own pruning and standby order, without adopting."""
        from .rpe_minimal_planner import Answers
        for key, (candidate, template) in self.ready.items():
            if key in self.standby:
                yield from self.standby[key]
                continue
            try:
                offers = Answers()
                def request(row):
                    return allocation_request(template, row)
                view = offers.method(request)
                select(key[0], [candidate], self.series[key].values(), planner.state['problem']['search'],
                       submit_standby=view.prefetch_standby, **self.screening(planner, template))
                deps = planner.state.get('dependencies', {}).get(key[1], ())
                self.standby[key] = [dict(item, dependencies=list(deps)) for item in offers.pending.values()]
                planner.issues.pop(('standby', key), None)
                yield from self.standby[key]
            except Exception as exc:
                planner.issue('standby', key, exc)


def allocation_request(template, row):
    if template['route'].get('kind') != 'hchain_scoped_q3':
        return dict(template, **{k:row[k] for k in ('N_X', 'N_Y', 'origin')})
    from pathlib import Path
    cid = template['configuration_id']
    executor = optimizer.Executor.__new__(optimizer.Executor)
    executor.expected = {cid:template['expected']}
    executor.method = template['method']
    executor.optimizer_source = template.get('optimizer_source')
    proposal = dict(configuration_id=cid, vector=optimizer.interleave(row['N_X'], row['N_Y']),
                    origin=row['origin'], cost=None)
    return dict(template, **executor.request(proposal, Path(cid), template['route']))
