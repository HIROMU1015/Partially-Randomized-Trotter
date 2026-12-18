"""Connect the H6/H8 stage-one frontier to the width and closing selectors."""
from collections import defaultdict

from .rpe_minimal_cancellation import Neighbors, LIMIT
from .rpe_minimal_closing import BUILD_PER_CYCLE, Closing, PASS
from .rpe_minimal_leaders import LeaderPrices
from .rpe_minimal_screen import comparison_group
from .rpe_price_policy import fraction


class Frontier(LeaderPrices):
    def __init__(self, loop):
        self.loop = loop
        self.adapter = loop.stage1.spec['adapter']
        self.neighbors = Neighbors(loop)
        self.status, self.pending = {}, {}
        self.owners = defaultdict(set)

    def ready(self, case):
        return case['method'] != 'PR_DF' or bool(case['prefix'])

    def price(self, group, case, win, info, wanted, *, measure=True):
        s = self.loop.stage1
        info.update(cid=case['id'], point=str(s.costs.get(case['id'],win['cost'])), upper=None)
        if case['method'] != 'PR_DF':
            cost, missing = s.deterministic(case,win,wanted,True)
            info['point'] = str(cost)
            if missing and case['id'] in s.widths.provisional:
                info.update(upper=str(s.widths.provisional[case['id']][0]),provisional=True)
        elif case['prefix']:
            info['closure'] = s.closure_summary(case)
            cost,missing = s.pr_upper(case,win,wanted,{})
            if missing and cost is not None:
                info.update(upper=str(cost),provisional=True)
        else:
            return  # The pure RTE track has no price upper endpoint.
        info['missing'] = len(missing)
        if not missing:
            info['upper'] = str(cost)

    def connect(self, leaders, ranks, wanted, upper, dirty):
        l = self.loop
        self.neighbors.index_cases()
        self.neighbors.consulted.clear()
        for g in sorted(dirty):
            if not ranks.get(g):
                self.status.pop(g,None)
                continue
            leader = leaders.get(g)
            cid = leader['configuration_id'] if leader else min(ranks[g])[2]
            case = l.cases[cid]
            win = l.search.results[case['method'],cid]
            info = dict(cid=cid, key=win['evidence'], point=leader['cost'] if leader else str(win['cost']),
                        upper=leader and leader['upper'], classification='pending')
            if leader and leader.get('provisional'):
                info['provisional'] = True
            self.status[g] = info
            try:
                info.update(self.neighbors.assess(case,win))
                if info['classification']=='cancellation':
                    self.second(g,info,wanted[g],ranks[g])
                info['group_close_ready'] = (info['classification']=='ordinary' or bool(info.get('defer_upper')))
            except Exception as exc:
                info.update(error=str(exc)[:160],group_close_ready=False)
        # U1 remains visible even where the reversible price screen must be disabled.
        for g,info in self.status.items():
            if info['classification']=='cancellation' and g in upper:
                if info.get('defer_upper'):
                    model = bool(info.get('provisional') or info['ordinary'].get('provisional'))
                    upper[g] = fraction(info['defer_upper']),model,info['cid']
                else:
                    del upper[g]


class H68Closing(Closing):
    def __init__(self,loop):
        if fraction(loop.state['problem']['accuracy']['epsilon_E_decimal']) != LIMIT:
            raise ValueError('Different fixed Q3 energy tolerance')
        super().__init__(loop)
        self.prices = Frontier(loop)
        self.neighbors = self.prices.neighbors
        self.market = loop.stage1
        self.market.jobs, self.market.missing = {}, {}
        self.market.needed, self.market.deferred = {}, set()
        self.active = set()
        self.extra = {}
        self.ranks = {}
        self.pr_above = defaultdict(set)
        self.expand = {}
        self.upper_terms = {}
        self.upper_cache = {}

    def connect(self,leaders,wanted,costs,upper,groups):
        l = self.l
        ranks = defaultdict(list)
        for g,members in groups.items():
            for case,best in members:
                cid = case['id']
                ranks[g].append((costs.get(cid,self.market.ranking.get(cid,best['cost'])),best['M'],cid))
        dirty = {g for g in set(ranks)|set(self.ranks) if ranks[g]!=self.ranks.get(g)}
        for g,info in self.prices.status.items():
            leader = leaders.get(g,{})
            if (info.get('provisional')!=leader.get('provisional') or
                    info['upper']!=leader.get('upper') or info['cid']!=leader.get('configuration_id',info['cid'])
                    or info['classification']=='pending' or info.get('waiting') or info.get('error')
                    or info.get('ordinary',{}).get('missing') or any(v.get('reading') or v.get('request')
                         for v in info.get('neighbors',())) or info.get('key') in self.neighbors.reads):
                dirty.add(g)
        self.ranks = ranks
        for g in dirty:
            self.extra[g] = {}
        self.prices.connect(leaders,ranks,self.extra,upper,dirty)
        for g in ranks:
            for pair,data in self.extra.get(g,{}).items():
                if pair not in wanted or wanted[pair][0]>data[0]:
                    wanted[pair] = data

    def refresh(self, cid):
        self.upper_terms.pop(cid, None)
        self.upper_cache.pop(cid, None)
        super().refresh(cid)

    def allocation_upper(self, cid, vector):
        cache = self.upper_cache.setdefault(cid,{})
        if vector not in cache:
            total = 0
            for n,(point,delta) in zip(vector,self.upper_terms[cid],strict=True):
                if point is None or delta is None:
                    total = None
                    break
                total += n * (point if not delta else point*(1+delta))
            cache[vector] = total
        return cache[vector]

    def axes(self,case):
        s = self.market
        l = self.l
        cid = case['id']
        terms = self.upper_terms[cid] = []
        for cell in case['rounds']:
            self.prices.owners[cell['id']].add((case['method'],cid))
        if case['method']!='PR_DF':
            rec = l.state['prices'].get(cid,{}).get('methods',{})
            axes = next(iter(rec.values()))['axes'] if rec else []
            values = {(a['physical_id'],a['axis']):a for a in axes}
            for cell in case['rounds']:
                pid = cell['id']
                for axis in 'XY':
                    a = values.get((pid,axis))
                    if (pid,0) in l.paid:
                        point = s.sample(pid,0)[axis]
                        terms.append((point,0))
                        yield point,0,point,True
                    elif a and a['kind']=='DIRECT_COMPILED_RZ':
                        point = fraction(a['unit_price_RZ'])
                        terms.append((point,0))
                        yield point,0,point,True
                    else:
                        point = fraction(a['unit_price_RZ']) if a else None
                        interval = (s.widths.bounds(comparison_group(case),pid,axis,point)
                                    if s.widths.rows and a and a['kind']=='CONDITIONAL_COMPILED_PRICE_MODEL'
                                    else None)
                        terms.append((interval[1] if interval else None,0))
                        yield 0,interval[0] if interval else 0,point,False
            return
        screen = l.search.price_screen
        explicit = screen.cases.get(cid) if screen else None
        eligible = explicit and screen._eligible(explicit)
        for cell in case['rounds']:
            pid = cell['id']
            direct = {}
            points = s.direct(cell,direct)
            if not points:
                missing = {}
                points = s.calibrate([(dict(case,rounds=[cell]),dict(N_X=[1],N_Y=[1]))],missing,{})
                points = points.get(pid)
                s.missing[pid] = list(missing)
                for pair,(_,_,target,probe) in missing.items():
                    self.prices.owners[pair[0]].add((case['method'],cid))
                    s.needed[pair] = case,target,probe,pair[1]
            for axis in 'XY':
                if direct:
                    if cell['system']=='H6':
                        self.pr_above[comparison_group(case)].discard(pid)
                    q = direct[pid,axis]
                    terms.append((q['hi'],0))
                    yield q['lo'],0,q['point'],True
                else:
                    w = s.pr_widths
                    quote = w.extended.get((cid, pid), points)
                    point = quote and quote[axis]
                    delta = w.width(cell, cid) if point and case['prefix'] else None
                    base = point*(1-delta) if delta else 0
                    if base:
                        w.quotes[pid] = points
                    if base and cell['q']>w.layer(cell)[4]:
                        self.pr_above[comparison_group(case)].add(pid)
                    other = screen._lower(explicit,cell,axis,cell) if eligible else 0
                    terms.append((point,delta))
                    yield base,max(0,other-base),point,False

    def refine_standard(self, group, info):
        """Use the existing same-R fit for undecided comparisons, before choosing P4."""
        s = self.market
        w = s.pr_widths
        method, _, formula = group.partition('/')
        if method != 'PR_DF' or formula not in w.standard or formula not in w.outside:
            return
        wins = [win for win in (info, info.get('ordinary', {})) if win.get('upper')]
        selected = set()
        for win in wins:
            high = fraction(win['upper'])
            for cid, rows in self.groups[group].items():
                if not rows or (cid in selected and win['cid'] in selected):
                    continue
                # L > U already settles both rank and the weaker U * 20/21 test.
                # Missing standard paths are not evidence of width ambiguity.
                if any(a.get('status')!=PASS and not missing and low <= high
                       and (cid != win['cid'] or a.get('job') != win.get('key'))
                       and (win.get('provisional') or any(gains.values()))
                       for a, (_, low, missing, gains) in rows):
                    selected.update((cid, win['cid']))
        if formula in w.expansion:
            needed = selected.intersection(cid for cid,_ in w.expansion[formula]['cases'])
            if self.expand.get(formula,set()) != needed:
                self.expand[formula] = needed
                s.retry = True
        for cid in sorted(selected - w.refined):
            case = self.l.cases[cid]
            if not any(w.width(c) and w.width(c) > fraction(w.standard[formula])
                       and c['id'] in w.quotes and not all((c['id'], j) in self.l.paid for j in range(8))
                       for c in case['rounds']):
                continue
            w.refined.add(cid)
            try:
                self.refresh(cid)
            except (KeyError, TypeError, ValueError, ArithmeticError, OSError) as exc:
                w.refined.discard(cid)
                self.errors[cid] = str(exc)
                continue
            s.monitor_dirty.add(cid)
            s.updated.add(group)
            if any(win['cid'] == cid for win in wins):
                s.retry = True

    def scan(self, group, info):
        self.refine_standard(group, info)
        super().scan(group, info)

    def update(self,sized):
        s = self.market
        active = {g for g,info in self.prices.status.items() if info.get('upper')}
        for g in self.active-active:
            self.report.pop(g,None)
            self.wanted.pop(g,None)
            self.passed_prices.pop(g,None)
            self.signatures.pop(g,None)
        self.active = active
        for g in active:
            if g not in self.signatures or len(self.neighbors.groups[g])!=getattr(self,'sizes',{}).get(g):
                self.dirty.update(self.neighbors.groups[g])
        self.sizes = {g:len(self.neighbors.groups[g]) for g in active}
        widths = s.widths
        self.protect_leaders()
        self.prices.pending = set(s.wanted)
        # The manual holds bind all adapters of a given physical path.
        for h in self.l.planner.run.get('held_compile',{}).values():
            pid,i = h['output'][7:-5].rsplit('-',1)
            self.prices.pending.add((pid,int(i)))
        self.prices.pending.update((name[7:].rsplit('-',1)[0],int(name.rsplit('-',1)[1][:-5]))
                                   for _,t in self.l.planner.assigned.values()
                                   for name in t['request'].get('preparation',{}).get('outputs',())
                                   if name.startswith('prices/') and name.endswith('.json') and not t.get('contender'))
        super().update(sized)
        if widths.config is not None or widths.invalid:
            self.reports()
        for g,pids in self.pr_above.items():
            if g in s.status['leaders']:
                s.status['leaders'][g]['above_verified_q'] = len(pids)
        for g,leader in s.status['leaders'].items():
            leader['closed_eta_5'] = self.report.get(g,{}).get('state')=='許容幅の中'
        for key,(group,band) in self.promote.items():
            task = self.l.answers.pending[key]
            if band == -1:
                task.pop('contender', None)
                task.pop('leader_price', None)
                if task['priority'][0] != -1:
                    task['priority'] = [-1, *task['priority'][1:]]
                continue
            task.update(contender=group,priority=[2**60,band,task['price_units'],key])
            if task['request']['preparation']['outputs'][0][7:].rsplit('-',1)[0] not in s.pass_cells:
                s.unresolved.add(key)
        for g,row in self.report.items():
            row['ノードに入らない'] = self.hold_nodes[g]
            other = self.prices.status[g].get('ordinary')
            if other and other.get('missing'):
                case = self.l.cases[other['cid']]
                row['U2_ノードに入らない'] = sum(
                    self.budgets(case,cell)[0] > self.capacity for cell in case['rounds']
                    if (cell['id'],0) in self.extra[g])

    def protect_leaders(self):
        s = self.market
        w = s.widths
        # Before publication keep the same internal demand and priorities.
        # Only the final handoff of new deterministic leader cells changes.
        w.blocked = {pid for (pid,i),(level,case,_,_) in s.wanted.items()
                     if i == 0 and level == -3 and case['method'] in s.allowed_methods
                     and (w.config is None or comparison_group(case) in w.rows or comparison_group(case) in w.pending)}
        for info in self.prices.status.values():
            for win in (info,info.get('ordinary',{})):
                if win.get('cid') in s.pr_widths.provisional:
                    w.blocked.update(s.pr_widths.provisional[win['cid']])
                elif win.get('provisional'):
                    w.blocked.update(w.provisional[win['cid']][1])

    def expansion_path(self, task):
        name = task['request']['preparation']['outputs'][0]
        pid, index = name[7:-5].rsplit('-',1)
        return any(pid==probe and int(index)>=base
                   for spec in self.market.pr_widths.expansion.values()
                   for _,targets in spec['cases'] for anchors in targets.values()
                   for probe,base in zip(anchors,(8,8,24)))

    def defer_queued(self, task):
        """Only mark already assigned leader work, or the named oversized RTE paths."""
        from .rpe_minimal_h68 import price_id
        s = self.market
        if task['key'] in self.l.planner.ops.get('defer_compile_keys',()):
            return True
        if task['priority'][0] != -3:
            return False
        pid = price_id(task['request']['preparation'])
        if pid in s.pr_widths.cells:
            w = s.pr_widths
            cell = w.cells[pid][1]
            layer = w.layer(cell)
            return bool(w.width(cell) or (layer and layer[2] in w.pending
                        and layer[2] not in w.invalid and layer[2] not in w.errors))
        shape = task.get('compile_shape') or s.memory.cells.get(pid)
        if shape and shape[0] in ('FULL','B0I'):
            group = ('FULL_PF/' if shape[0]=='FULL' else 'TRUNCATED_PF/') + shape[1]
            return group in s.widths.rows or (
                group in s.widths.pending and group not in s.widths.invalid)
        return False

    def suppressed(self, task):
        from .rpe_minimal_h68 import price_id
        pid = price_id(task['request']['preparation'])
        # A calibration anchor may also be a physical leader cell.
        return pid in self.market.widths.blocked and not (
            pid in self.market.pr_widths.cells and task['priority'][0] == -2)

    def include_passed(self, active):
        # Keep the existing wave of 12 builds. Reuse owned paths even if a
        # lower-bound request was first to submit the same physical output.
        l, s = self.l, self.market
        def include(pair, group):
            if (pair in l.paid or pair in s.p4_paths or pair in self.prices.pending
                    or pair in s.deferred or 'prices/%s-%d.json'%pair in s.ordinary):
                return False
            active[pair] = group, -1, None, None
            return True

        for key, (_, task) in l.planner.assigned.items():
            if task.get('contender') and key in l.answers.pending:
                name = task['request']['preparation']['outputs'][0]
                pid, i = name[7:-5].rsplit('-',1)
                pair = pid, int(i)
                if pair in self.passed_prices.get(task['contender'], {}):
                    self.pending[pair] = key
        for group, prices in self.passed_prices.items():
            for pair in self.pending:
                if pair in prices:
                    include(pair,group)
        from heapq import merge
        def offers(group, prices):
            for pair, size in prices.items():
                if pair not in self.pending:
                    yield size, group, pair
        streams = (offers(g,p) for g,p in self.passed_prices.items())
        left = BUILD_PER_CYCLE
        for _,group,pair in merge(*streams, key=lambda row:row[:2]):
            if include(pair,group):
                left -= 1
                if not left:
                    break

    def issue(self):
        self.prices.pending.update((pid,i) for pid in self.market.widths.blocked for i in range(8))
        super().issue()

    def reports(self):
        from .rpe_minimal_h68 import price_id
        s = self.market
        w = s.widths
        owned = {price_id(t['request']['preparation']) for _,t in self.l.planner.assigned.values()
                 if t['kind']=='PREPARATION:compile'}
        s.status['det_width'] = w.summary()
        for g,leader in s.status['leaders'].items():
            if g not in w.rows:
                continue
            row = self.report.get(g,{})
            info = self.prices.status.get(g,{})
            other = info.get('ordinary',{})
            label = dict(width_version=w.config['version'],width_removed=row.get('width_removed',0),
                         provisional=bool(info.get('provisional')),
                         ordinary_provisional=bool(other.get('provisional')))
            label['above_verified_q'] = len(w.above[g])
            delayed = {}
            for win in (info,other):
                if not win.get('provisional'):
                    continue
                case = self.l.cases[win['cid']]
                for cell in case['rounds']:
                    pid = cell['id']
                    if pid in w.blocked and pid not in owned:
                        delayed[pid] = self.budgets(case,cell)[0]
            # Compare the actual offers immediately before accepting this table.
            # Never count every possible cell of an eliminated allocation as a job.
            prior = w.previous.get(g,{})
            removed = {}
            for pair,(_,cid,cell) in prior.items():
                if (cell and pair not in self.wanted.get(g,{}) and pair not in self.l.paid
                        and pair not in self.prices.pending and pair[0] not in owned):
                    removed[pair] = self.budgets(self.l.cases[cid],cell)[0]
            label.update(delayed_leaders=len(delayed),delayed_bytes=sum(delayed.values()),
                         removed_offers=len(removed),removed_bytes=sum(removed.values()))
            leader.update(label)
            row.update(label)
