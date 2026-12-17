"""Direct prices and width diagnostics for closed H4 point winners."""
from collections import Counter, defaultdict
from fractions import Fraction
import time

from .rpe_df_closure_screening import recorded_closure
from .rpe_kappa_price_screen import _interval
from .rpe_price_policy import fraction

GROUPS = {method+'/'+formula for method in ('FULL_PF','TRUNCATED_PF','PR_DF')
          for formula in ('2nd','4th','4th(m5_best)')} - {'PR_DF/2nd'}


def deterministic_interval(axis, market):
    """H4 direct prices take precedence over the formula-wide model band."""
    point = fraction(axis['unit_price_RZ'])
    if axis['kind'] == 'DIRECT_COMPILED_RZ':
        return point, point
    delta = getattr(market, 'data', {}).get('deterministic_delta')
    if delta and axis['kind'] == 'CONDITIONAL_COMPILED_PRICE_MODEL' and point > 0:
        width = fraction(delta)
        return point*(1-width), point*(1+width)
    return 0, None


def plan_prices(case, best, axes, market):
    """Use direct prices or the current H4 model upper endpoints."""
    pr = case['method'] == 'PR_DF'
    upper, need = Fraction(), {}
    for cell, x, y in zip(case['rounds'], best['N_X'], best['N_Y'], strict=True):
        pid = cell['id']
        for axis,n in (('X',x),('Y',y)):
            if not n:
                continue
            if pr:
                rec = market.current[pid,axis]
                basis = rec.get('basis',{})
                if (rec['stage'] != 'P4' and (basis.get('validation_version') != market.spec['validation_version']
                        or basis.get('sha256') != market.spec['sha256'])) or not _interval(rec):
                    need[pid] = cell
                    continue
                value = fraction(rec['hi'])
            else:
                quote = axes[pid,axis]
                _, value = deterministic_interval(quote, market)
                if value is None:
                    need[pid] = cell
                    continue
            upper += n*value
    return need, None if need else upper


class LeaderPrices:
    def __init__(self, loop, adapter):
        self.loop, self.adapter = loop, adapter
        self.pending, self.values, self.status, self.owners = {}, {}, {}, defaultdict(set)
        self.closed, self.previous, self.changes = {}, {}, Counter()
        self.unread = set()
        self.observed = 0
        self.requested = defaultdict(set)
        self.seconds = 0.
        self.neighbors = None
        self.ceilings = {}
        if getattr(loop,'terminal_allfail',None):
            from .rpe_minimal_cancellation import Neighbors
            self.neighbors = Neighbors(loop)
        for cid,record in loop.state['prices'].items():
            case = loop.cases.get(cid)
            if case and case['method'] in ('FULL_PF','TRUNCATED_PF'):
                for a in next(iter(record['methods'].values()))['axes']:
                    if a['kind'] != 'DIRECT_COMPILED_RZ':
                        self.owners[a['physical_id']].add((case['method'],cid))

    def axes(self, axes):
        return [dict(a,kind='DIRECT_COMPILED_RZ',unit_price_RZ=self.values[a['physical_id']][a['axis']])
                if a['physical_id'] in self.values else a for a in axes]

    def collect(self, updates):
        l = self.loop
        for row in updates:
            if not row.get('leader_price') or row['outcome_status'] != 'PREPARATION_COMPLETE':
                continue
            pid = row['leader_price'][0]
            if pid in self.owners and pid not in self.values:
                self.unread.add(pid)
        for pid in tuple(self.unread):
            try:
                self.values[pid] = l.samer.sample(pid,0)
                l.answers.dirty.update(self.owners[pid])
                self.unread.remove(pid)
                l.planner.issues.pop(('leader_input',pid),None)
            except (OSError, KeyError, ValueError, TypeError) as exc:
                l.planner.issue('leader_input',pid,exc)

    def ready(self, case):
        entries = self.loop.state.get('entries',{}).get(case['id'],{}).get('signal_closure',{})
        return all(self.closed.get(cell['id'],entries.get(str(m),{}).get('status'))=='WITHIN_STRICT_TOLERANCE'
                   for m,cell in enumerate(case['rounds']))

    def price(self, group, case, win, info, wanted, *, measure=True):
        l = self.loop
        cid = case['id']
        info.update(cid=cid,point=str(win['cost']),upper=None)
        if not self.ready(case):
            info['closure_pending'] = True
            return
        if self.previous.setdefault(group,cid) != cid:
            self.changes[group] += 1
            self.previous[group] = cid
        axes = next(iter(l.state['prices'][cid]['methods'].values()))['axes']
        need, u = plan_prices(case,win,{(a['physical_id'],a['axis']):a for a in self.axes(axes)},l.samer)
        n = 8 if case['method']=='PR_DF' else 1
        if measure:
            for pid, cell in need.items():
                for i in range(n):
                    if (pid,i) not in l.paid and (pid,i) not in l.samer.p4_paths:
                        wanted.setdefault((pid,i),(group,case,cell))
                        self.requested[group].add((pid,i))
        paths = self.requested[group]
        info.update(upper=str(u) if u is not None else None, missing=len(need),
                    circuits=len({p for p,i in paths}), paths=len(paths),
                    accepted=sum(p in l.paid for p in paths), changes=self.changes[group])

    def second(self, group, first, wanted):
        l = self.loop
        skipped = first['isolated'] = [first['cid']]
        for _,_,cid in sorted(l.search.ranked[group]):
            case = l.cases[cid]
            if cid==first['cid'] or not self.ready(case):
                continue
            win = l.search.results[case['method'],cid]
            flag = self.neighbors.assess(case,win)
            if flag['classification']=='pending':
                first['waiting'] = dict(flag,cid=cid)
                return
            if flag['classification']=='cancellation':
                skipped.append(cid)
                continue
            other = first['ordinary'] = flag.copy()
            self.price(group+'/ordinary',case,win,other,wanted)
            first['point_ratio'] = float(win['cost']/fraction(first['point']))
            if first['upper'] and other['upper']:
                hi, hi2 = fraction(first['upper']),fraction(other['upper'])
                first['upper_ratio'] = float(hi2/hi)
                first['defer_upper'] = str(max(hi,hi2))
                return max(hi,hi2)
            return

    def update(self):
        start = time.monotonic()
        l = self.loop
        for d in l.state['decisions'][self.observed:]:
            for row in d.get('rounds',{}).values():
                self.closed[row['physical_id']] = recorded_closure(row)['status']
        self.observed = len(l.state['decisions'])
        wanted, status, ceilings = {}, {}, {}
        if self.neighbors:
            self.neighbors.consulted = set()
        for group in sorted(l.search.leaders):
            if not self.neighbors and group not in GROUPS:
                continue
            cid = l.search.leaders[group]['configuration_id']
            if cid in getattr(l,'reference_ids',()):
                status[group] = dict(cid=cid,point=l.search.leaders[group]['cost'],upper=None,classification='対象外（参考）')
                continue
            case = l.cases[cid]
            win = l.search.results[case['method'],cid]
            info = status[group] = dict(cid=cid,point=str(win['cost']),upper=None)
            try:
                if self.neighbors:
                    try:
                        info.update(self.neighbors.assess(case,win))
                    except Exception as exc:
                        info.update(classification='pending',reason=str(exc)[:180])
                if info.get('classification')=='cancellation':
                    ceilings[group] = None
                self.price(group,case,win,info,wanted,measure=group in GROUPS)
                if group in ceilings:
                    ceilings[group] = self.second(group,info,wanted)
            except Exception as exc:
                info.setdefault('classification','pending')
                info['error'] = str(exc)[:180]
        self.ceilings = ceilings
        for group,info in status.items():
            if self.neighbors:
                info['group_close_ready'] = False
                if 'ordinary' in info and ceilings.get(group) is not None:
                    try:
                        info['group_close_ready'] = self.neighbors.can_close(group,info)
                    except Exception as exc:
                        info['close_error'] = str(exc)[:150]
                elif info['classification']=='ordinary' and not info.get('closure_pending'):
                    # Ordinary groups keep their original closure requirements.
                    info.pop('group_close_ready')
        for pair,key in list(self.pending.items()):
            if pair not in wanted:
                if key not in l.planner.assigned:
                    l.answers.pending.pop(key,None)
                del self.pending[pair]
        for pair,(group,case,cell) in wanted.items():
            if pair in self.pending and self.pending[pair] in l.answers.pending:
                continue
            try:
                key = l.samer.offer(case, pair[0], cell, pair[1], leader=self.adapter)
                self.pending[pair] = key
                l.planner.issues.pop(('leader_price',pair),None)
            except (OSError,KeyError,ValueError,TypeError) as exc:
                l.planner.issue('leader_price',pair,exc)
        self.status = status
        self.seconds = round(time.monotonic()-start,6)
