"""Read-only frontier summaries and narrowly targeted H6/H8 planner requests."""
from collections import Counter, defaultdict
import json
import time

from .rpe_minimal_screen import comparison_group, pr_group
from .rpe_minimal_store import read, replace
from .rpe_minimal_worker import ordering
from .rpe_hchain_adaptive_scope import _kappa_grid_blockers


# Individual normal-queue raises for the two outstanding H6 B0I lower bounds.
H6_B0I_CLOSING_KEYS = frozenset((
    'a63e5ca25dbef696c2e5eb35b269a1e0574014a614ca7a5c27d1ee0d68673cff',
    'ee40623b7df1724346d41ad9a61232d936f86811a5facf513322d7b7695c801c',
))


def physical_group(shape):
    method, formula, prefix = shape
    if method == 'PR':
        return pr_group(formula, prefix)
    return {'B0I':'TRUNCATED_PF', 'FULL':'FULL_PF'}[method] + '/' + formula


def output_id(name):
    if name.startswith('signals/'):
        return name[8:].split('.')[0]
    if name.startswith('prices/'):
        return name[7:].rsplit('-',1)[0]


def work(loop, task):
    req = task['request']
    stage = loop.stage1
    if task.get('contender'):
        return 'contender',(task['contender'],)
    if task.get('diagnostic') or task.get('neighbor'):
        cid = (loop.answers.rows[task['diagnostic']]['configuration_id'] if task.get('diagnostic')
               else req['configuration_id'])
        case = loop.cases.get(cid) or loop.closing.neighbors.extra.get(cid)
        return ('diagnostic' if task.get('diagnostic') else 'neighbor_q3'), ((comparison_group(case),) if case else ())
    if task.get('precision_adapter'):
        cid = loop.answers.rows[task['dependencies'][0]]['configuration_id']
        return 'precision', (comparison_group(loop.cases[cid]),)
    if 'preparation' not in req:
        cid = req['configuration_id']
        return ('seed_q3' if cid in stage.seed else 'neighbor_q3'), (comparison_group(loop.cases[cid]),)
    spec = req['preparation']
    groups = set()
    for name in spec['outputs']:
        pid = output_id(name)
        if not pid:
            continue
        if pid in stage.consumers:
            groups.update(comparison_group(loop.cases[c]) for c in stage.consumers[pid])
        if pid in stage.memory.cells:
            groups.add(physical_group(stage.memory.cells[pid]))
    if task.get('compile_shape'):
        groups.add(physical_group(task['compile_shape']))
    return spec['stage'], tuple(sorted(groups))


def progress_values(group):
    return (group.get('upper'), group.get('competitors'),
            (group.get('closing') or {}).get('ordinary', 0), group.get('undecided'))


def waiting_for(molecule, group, data, pending):
    if data['state'] in ('within_eta','all_failed','reference'):
        return None
    if group in pending and data.get('upper') is None:
        return f'008 {molecule} {group} 決定論の幅'
    if (molecule == 'H6' and group == 'PR_DF/4th'
            and data.get('pr_cells',{}).get('competitor',{}).get('outside')):
        return '2次・吉田の層の外の幅'


class Monitor:
    def __init__(self, loop):
        self.loop, self.p = loop, loop.planner
        self.reports, self.last, self.changed = {}, {}, {}
        self.rte = defaultdict(dict)
        self.reference = {}
        if getattr(getattr(loop,'stage1',None),'reference',None):
            try:
                previous = read(self.p.root/'monitor.json')['groups']
                self.reference = {g:v for g,v in previous.items() if g.startswith('RTE/')}
                for g,v in previous.items():
                    if isinstance(v.get('changed'), (int,float)):
                        self.last[g], self.changed[g] = progress_values(v),v['changed']
            except (OSError,ValueError,KeyError,AttributeError,TypeError):
                pass
        self.unowned = Counter()
        self.signals = set()
        self.counts = defaultdict(Counter)
        self.members = {}
        self.pr_cells = defaultdict(Counter)
        # Newly scheduled waves are visible before the first Q3 receipt indexes
        # their prices. Count those cells without registering them for pricing.
        self.pr_rounds = {}
        self.summary = defaultdict(Counter)
        self.bucket = {}
        self.tags = {}
        self.contenders = set()
        self.done = {}
        self.inactive, self.idle, self.moving = {}, {}, {}
        self.promotions = {}
        self.raised_groups = set()
        self.prev_upper = {}
        self.start = True
        self.now = time.time
        self.family_revision = None
        self.families = defaultdict(Counter)

    def describe(self, key, t):
        if key not in self.tags:
            self.tags[key] = work(self.loop, t)
            kind, groups = self.tags[key]
            if kind == 'signal':
                self.signals.add(key)
            if kind == 'contender':
                self.contenders.add(key)
            if not groups:
                self.unowned[kind] += 1
        return self.tags[key]

    def case_counts(self, cid, group):
        l = self.loop
        s = l.stage1
        a = l.adaptive
        if cid in a.aliases or cid in a.retired_ids:
            return ('alias_or_retired',)
        if cid in s.floor_excluded or cid in l.excluded:
            return ('floor_excluded',)
        if cid in l.all_failed:
            return ('all_failed',)
        c = l.cases[cid]
        row = l.search.allocations.get(cid)
        counts = ['eligible']
        if group.startswith('RTE/'):
            best = l.search.results.get((c['method'],cid))
            if best:
                self.rte[group][cid] = best['cost'],best['M'],cid
            else:
                self.rte[group].pop(cid,None)
        if not row:
            names = [f"signals/{x['id']}.json" for x in c['rounds']]
            if any(n not in l.outputs for n in names):
                counts.append('no_signal')
            else:
                counts.append('no_series')
            return (*counts,'competitor')
        current = l.search.screened.get(cid, row)
        if cid in s.passed:
            counts.append('passed')
        if row['minimum_status']=='MSE_PASS_COST_UNAVAILABLE':
            counts.append('pass_needs_price')
        if row.get('execution_hold') or row.get('technical_recovery_only'):
            counts.append('technical')
        if _kappa_grid_blockers(current, ('INCONCLUSIVE',)):
            counts.append('undecided')
        if current.get('estimated_deferred'):
            counts.append('price_deferred')
        if (c['method'],cid) in l.search.ready:
            counts.append('q3_head')
        if cid in l.precision.heads:
            counts.append('precision_head')
        if group not in s.upper:
            counts.append('competitor')
        else:
            high, _, incumbent = s.upper[group]
            if cid != incumbent and s.blocks(group, cid, high):
                counts.append('competitor')
        return tuple(counts)

    def refresh(self):
        l, s = self.loop, self.loop.stage1
        dirty = s.monitor_dirty
        if self.start:
            dirty.update(l.cases)
        for group in self.prev_upper.keys() | s.upper.keys():
            if self.prev_upper.get(group) != s.upper.get(group) or group in s.monitor_bounds:
                dirty.update(s.cohorts[group])
        progress = getattr(l.adaptive,'family_progress',{})
        rev = getattr(l.adaptive,'progress_revision',0)
        if self.family_revision != rev:
            families = defaultdict(Counter)
            for key, (state, *_) in progress.items():
                group = pr_group(*key[:2])
                families[group][state] += 1
                if self.families and group in s.upper and self.progress.get(key) != state:
                    dirty.update(c['id'] for c in l.adaptive.cases_by_family[key])
            self.families = families
            self.progress = {k:v[0] for k,v in progress.items()}
            self.family_revision = rev
        for cid in dirty:
            if cid not in l.cases:
                continue
            group = comparison_group(l.cases[cid])
            previous = self.members.get(cid, ())
            new = self.case_counts(cid, group)
            if previous != new:
                self.counts[group].subtract(previous)
                self.counts[group].update(new)
                self.members[cid] = new
                if group.startswith('PR_DF/') and ('competitor' in previous) != ('competitor' in new):
                    cells = self.pr_cells[group]
                    for c in l.cases[cid]['rounds']:
                        cells[c['id']] += 1 if 'competitor' in new else -1
                        if not cells[c['id']]:
                            del cells[c['id']]
                            self.pr_rounds.pop(c['id'],None)
                        else:
                            self.pr_rounds[c['id']] = c
        dirty.clear()
        s.monitor_bounds.clear()
        self.prev_upper = s.upper.copy()
        self.start = False

    def forget(self, key):
        kind, groups = self.tags.pop(key)
        self.signals.discard(key)
        self.contenders.discard(key)
        if not groups:
            self.unowned[kind] -= 1

    def refresh_contenders(self, tasks):
        # A physical cell can become a direct price without changing key or
        # queue. An outstanding assignment keeps the role sent to the worker.
        p = self.p
        closing = getattr(self.loop, 'closing', None)
        keys = self.contenders.union(getattr(closing, 'promote', {}))
        keys.update(k for k, (_, t) in p.assigned.items() if t.get('contender'))
        for k in keys:
            if k not in self.tags:
                continue
            t = p.assigned[k][1] if k in p.assigned else p.answers.pending.get(k) or tasks.get(k)
            if not t:
                continue
            kind, groups = self.tags[k]
            old = groups[0] if kind == 'contender' else None
            if old == t.get('contender'):
                continue
            self.forget(k)
            new_kind, new_groups = self.describe(k, t)
            for state, previous in self.bucket.items():
                if k in previous:
                    for g in groups:
                        self.summary[state][g,kind] -= 1
                    for g in new_groups:
                        self.summary[state][g,new_kind] += 1

    def account(self, tasks, beats, oversized):
        """Only classify arrivals and state transitions. Reuse the dispatch sets."""
        p, s = self.p, self.loop.stage1
        pending = p.answers.pending
        self.refresh_contenders(tasks)
        running = {k for h in beats.values() if h for k in h['running']}
        assigned = set(p.assigned)
        waiting = tasks.keys() - assigned - oversized
        manual = set(s.status.get('manual_hold',{}))
        large = s.waiting - manual
        held = pending.keys() - tasks.keys() - assigned - manual - large
        deferred = {k for k in held if pending[k].get('price_deferred')}
        if s.widths.blocked:
            deferred.update(k for k in held if pending[k]['kind']=='PREPARATION:compile'
                            and self.loop.closing.suppressed(pending[k]))
        exhausted = {k for k in held if p.exhausted(k)}
        parked = {k for k in assigned-running if p.assigned[k][1].get('price_deferred')}
        deferred.update(parked)
        if getattr(s,'pr_widths',None):
            s.status['queue_deferred'] = {k:p.assigned[k][1]['memory'] for k in parked}
        # A heartbeat can outlive an assignment. Such a key has no task to
        # count on entry, but can acquire a tag before it leaves. Keep only
        # owned keys in the incremental counts and return the raw heartbeat.
        buckets = dict(running=running & assigned,queued=assigned-running-parked,waiting=waiting,
                       oversized=oversized-assigned,manual=manual,unresolved_large=large,
                       price_deferred=deferred,technical=exhausted-deferred,
                       dependency=held-deferred-exhausted)
        for state, keys in buckets.items():
            counter = self.summary[state]
            prev = self.bucket.get(state,set())
            for k in prev-keys:
                if k in self.tags:
                    kind, groups = self.tags[k]
                    for group in groups:
                        counter[group,kind] -= 1
            for k in keys-prev:
                t = p.assigned[k][1] if k in assigned else pending.get(k) or tasks.get(k)
                if t:
                    kind, groups = self.describe(k,t)
                elif k in manual:
                    name = s.status['manual_hold'][k]['output']
                    kind, groups = self.tags[k] = work(self.loop,dict(request=dict(
                        preparation=dict(stage='compile',outputs=[name]))))
                else:
                    continue
                for group in groups:
                    counter[group,kind] += 1
            for k in prev-keys:
                if k not in pending and k not in assigned and k not in manual and k in self.tags:
                    self.forget(k)
        self.bucket = buckets
        return running

    def report(self, tasks, beats, ordered, oversized, requests, status):
        p, l = self.p, self.loop
        s = l.stage1
        self.refresh()
        pr = getattr(s,'pr_widths',None)
        if pr:
            s.status['pr_width'] = pr.summary()
        running = self.account(tasks,beats,oversized)
        head = {}
        def choose(t, reason):
            key = t['key']
            kind, groups = self.describe(key,t)
            for group in groups:
                if group not in head:
                    info = dict(key=key,kind=kind,reason=reason,priority=t['priority'][0],
                                memory=t.get('memory'),cpu=t.get('cpu'),seconds=t.get('seconds'))
                    head[group] = info
        # Priority order is the planner's own order. Do not rank a second time.
        for t in sorted((v for k,(n,v) in p.assigned.items()
                         if k not in running and not v.get('price_deferred')),key=ordering):
            choose(t,'worker_queue')
        needed = {g for (g,kind),n in self.summary['waiting'].items() if n and
                  g not in head}
        for t in ordered:
            if not needed:
                break
            if t['key'] not in p.assigned and t['key'] not in oversized:
                choose(t,'reservation')
                for g in self.tags[t['key']][1]:
                    needed.discard(g)
        for state in ('dependency','oversized','manual','unresolved_large','price_deferred','technical'):
            if not any(n and g not in head for (g,_),n in self.summary[state].items()):
                continue
            for k in self.bucket[state]:
                if k in self.tags and any(g not in head for g in self.tags[k][1]):
                    t = tasks.get(k) or p.answers.pending.get(k)
                    if t:
                        choose(t,state)
        groups = {}
        now = self.now()
        outstanding = Counter(t['contender'] for k, (_, t) in p.assigned.items()
                              if t.get('contender') and k not in p.answers.rows)
        for group, count in self.counts.items():
            leader = s.status['leaders'].get(group)
            if not leader and self.rte.get(group):
                cost,M,cid = min(self.rte[group].values())
                leader = dict(configuration_id=cid,M=M,cost=str(cost))
            upper = leader and leader.get('upper')
            if leader and leader.get('closed_eta_5'):
                state = 'within_eta'
            elif upper:
                state = 'range'
            elif count['passed']:
                state = 'unbounded'
            elif not count['eligible'] and count['all_failed']:
                state = 'all_failed'
            else:
                state = 'no_pass'
            tab = dict(state=state,leader=leader,upper=upper,competitors=count['competitor'],
                       undecided=count['undecided'])
            if getattr(l,'closing',None):
                closing = l.closing
                info = closing.prices.status.get(group)
                report = closing.report.get(group)
                names = dict(within_eta='許容幅の中',range='範囲',unbounded='上限なし',
                             all_failed='規則の中で全敗',no_pass='合格未発見')
                tab['cancellation'] = info
                tab['closing'] = dict(report) if report else dict(state=names[state])
                if report:
                    # Closing counts offers, including cells still waiting for capacity.
                    if 'issued' in report:
                        tab['closing'].update(offered=report['issued'],
                                              issued=report['accepted'] + outstanding[group])
                    tab.update(state='within_eta' if report['state']=='許容幅の中' else 'range',
                               competitors=report['competitors'])
            if pr and group.startswith('PR_DF/'):
                info = tab.get('cancellation') or {}
                leaders = {c['id']:c for win in (leader or {},info.get('ordinary',{}))
                           if (cid := win.get('configuration_id',win.get('cid')))
                           for c in l.cases[cid]['rounds']}
                cells = dict(leader=pr.counts(leaders,l.paid,leaders),
                             competitor=pr.counts(self.pr_cells[group].keys()-leaders.keys(),
                                                  l.paid,self.pr_rounds))
                tab['pr_cells'] = cells
                s.status['pr_width'].setdefault('groups',{})[group] = cells
            values = progress_values(tab)
            if self.last.get(group) != values:
                self.changed[group] = now
                self.last[group] = values
            groups[group] = dict(tab,changed=self.changed[group],cases=+count,
                                 families=self.families[group],work={})
        for reason, stats in self.summary.items():
            for (group,kind),n in stats.items():
                if n and group in groups:
                    groups[group]['work'].setdefault(reason,{})[kind] = n
        # A batch shared with an excluded seed need not unlock any grid.
        # Only recommend signals tied to a real missing route.
        unlock = defaultdict(list)
        for key in self.signals:
            t = tasks.get(key)
            if t is None or key in running or key in oversized:
                continue
            routes = {comparison_group(l.cases[cid]) for name in t['request']['preparation']['outputs']
                      for cid in s.consumers.get(output_id(name),())
                      if 'no_signal' in self.members.get(cid,())}
            for g in routes:
                unlock[g].append(t)
        for g, data in groups.items():
            work = data['work']
            if g.startswith('RTE/') and getattr(s,'reference',None):
                previous = self.reference.setdefault(g, data.copy())
                last = {k:previous[k] for k in ('leader','upper','competitors','undecided','cases','changed')
                        if k in previous}
                data.update(last,state='reference',closing=dict(state='対象外（参考）'),
                            next=dict(reason='no_rule_work'))
                s.status.setdefault('reference',{})[g] = dict(last,state='対象外（参考）')
                continue
            # Expose the keys of a small closing queue for individual requests.
            if (g == 'TRUNCATED_PF/2nd' and p.run.get('molecule') == 'H6'
                    and 0 < work.get('waiting', {}).get('contender', 0) <= 2):
                data['contender_keys'] = sorted(k for k in self.contenders
                    if k in self.bucket['waiting'] and tasks[k].get('contender') == g)
            if s.withdrawn[g]:
                work['all_failed_only'] = dict(price=s.withdrawn[g])
            if unlock[g]:
                data['signal_count'] = len(unlock[g])
                data['signals'] = [dict(key=t['key'],priority=t['priority'][0],memory=t['memory'],
                                        cpu=t['cpu'],seconds=t['seconds'],
                                        reason='worker_queue' if t['key'] in p.assigned else 'reservation')
                                   for t in sorted(unlock[g],key=ordering)[:8]]
            cause = waiting_for(p.run.get('molecule'),g,data,getattr(s.widths,'pending',()))
            if cause:
                data['wait_for'] = cause
            if g in head:
                data['next'] = head[g]
            elif work.get('running'):
                data['next'] = dict(reason='running')
            elif data['state'] in ('within_eta','all_failed'):
                data['next'] = dict(reason='no_rule_work')
            elif data['cases'].get('q3_head') or data['cases'].get('precision_head') or data['cases'].get('no_signal'):
                data['next'] = dict(reason='no_dispatch')
            elif cause:
                data['next'] = dict(reason='publication' if cause.startswith('008 ') else 'user_decision',
                                    name=cause)
            elif data.get('closing',{}).get('waiting_families'):
                data['next'] = dict(reason='no_family_work')
            elif data.get('undecided'):
                data['next'] = dict(reason='no_undecided_work')
            else:
                data['next'] = dict(reason='no_dispatch')
            if not any(work.get(k) for k in ('running','queued','waiting')) and data['state'] not in (
                    'within_eta','all_failed') and (data['cases'].get('q3_head')
                    or data['cases'].get('precision_head') or s.wanted):
                target = self.missing(g)
                if target:
                    data['next'] = dict(reason='no_dispatch',add=target)
        owners = Counter(k for b in beats.values() if b for k in b['running']+b['queued'])
        last = previous = 0
        for node, minutes in p.by_minute.items():
            end = int((beats.get(node) or {}).get('wall',now)//60)
            for minute,n in list(minutes.items()):
                if minute < end-240:
                    del minutes[minute]
                elif minute < end-120:
                    previous += n
                elif minute < end:
                    last += n
        result = dict(version=p.run['monitor_version'],duration_version=1,time=now,groups=groups,unmapped=+self.unowned,
            recent_2h=last, previous_2h=previous,
            nodes={n:dict(cpu=b['cpu'],GiB=round(b['memory']/2**30,3),version=b['version'],
                          errors=len(b.get('errors',{})),backfill=b.get('backfill'),
                          running=len(b['running']),queued=len(b['queued']),
                          sample=b.get('sample'),wall=b.get('wall'),actual_cpu=b.get('actual_cpu'),
                          mem_available=b.get('mem_available'))
                   for n,b in beats.items() if b},
            requests=self.results(requests),accepted=p.monitor_counts,latest_q3=p.last_q3,
            overlaps=[k for k,v in owners.items() if v>1][:10],
            repeated=[k for k in p.repeated if k not in p.answers.rows][:10],
            issues=status['issue_count'],stalled=status['stalled'],
            differences=len(status['differences']),precision=status.get('precision'),
            price_hold=s.status.get('hold'),failures=status['preparation_failures'][:5])
        if getattr(l,'closing',None):
            if pr:
                result['pr_width'] = s.status['pr_width']
                result['queue_deferred'] = s.status['queue_deferred']
            if 'det_width' in s.status:
                result['det_width'] = s.status['det_width']
            result['closing_errors'] = [str(k)[:24]+' '+v[:130] for k,v in list(l.closing.errors.items())[:4]]
        self.durations(groups, result['nodes'], now)
        # Keep full allocation lists in status and compact summaries in monitor.
        for group, tab in groups.items():
            closing = tab.get('closing') or {}
            windows = closing.get('windows')
            if windows:
                status.setdefault('closing_sets', {})[group] = windows
                closing['windows'] = {name:dict(lower=w['lower'], upper=w['upper'],
                    blockers=w['blockers'], unpriced_breakdown=w['unpriced_breakdown'],
                    member_count=len(w['members']),
                    uncertain_count=len(w['uncertain']), details='status.json/closing_sets')
                    for name,w in windows.items()}
        if len(json.dumps(result,separators=(',',':')).encode()) > 100000:
            raise ValueError('oversized monitor')
        replace(p.root/'monitor.json',result)

    def durations(self, groups, nodes, now):
        # All durations are on the planner clock, including for remote workers.
        for g, data in groups.items():
            work = data['work']
            open_group = data['state'] not in ('within_eta','all_failed','reference')
            waiting = any(count for k in ('running','queued','waiting')
                          for kind,count in work.get(k,{}).items() if kind!='signal')
            if open_group and not waiting:
                data['inactive_since'] = self.inactive.setdefault(g,now)
            else:
                self.inactive.pop(g,None)
            if waiting and open_group:
                data['moving_since'] = self.moving.setdefault(g,now)
            else:
                self.moving.pop(g,None)
        for n in self.idle.keys()-nodes.keys():
            del self.idle[n]
        for n,b in nodes.items():
            cpu, mem = b['actual_cpu'],b['mem_available']
            if (cpu is not None and cpu<80 and mem is not None and mem>=100*2**30
                    and self.p.clock()-self.p.beats[n][1] < 90):
                b['idle_since'] = self.idle.setdefault(n,now)
            else:
                self.idle.pop(n,None)

    def missing(self, group):
        l = self.loop
        s = l.stage1
        for (pid,i),(level,c,_,_) in s.wanted.items():
            if comparison_group(c)!=group:
                continue
            # Leader demand survives a width hold. Leave calibration anchors
            # eligible and let other open heads surface during the hold.
            if level == -3 and pid in s.widths.blocked:
                continue
            name = f'prices/{pid}-{i}.json'
            if ((pid,i) not in l.paid and s.paths.get((pid,i)) not in l.answers.pending
                    and s.ordinary.get(name) not in l.answers.pending
                    and not any(v['output']==name for v in self.p.run.get('held_compile',{}).values())):
                kind = 'calibration' if level==-2 else 'P4' if c['method']=='PR_DF' else 'compile'
                return dict(kind=kind,physical_id=pid,path=i)
        for cid in s.cohorts[group]:
            if cid in l.all_failed or cid in l.excluded or cid in l.adaptive.aliases:
                continue
            key = l.cases[cid]['method'],cid
            if cid in l.search.heads and key in l.search.ready and not any(
                    k in l.answers.pending for k in l.search.offered[key]):
                a = l.search.heads[cid]
                return dict(kind='q3',configuration_id=cid,N_X=a['N_X'],N_Y=a['N_Y'])
            if cid in l.precision.heads and l.precision.available:
                a,_ = l.precision.heads[cid]
                if a['job'] not in l.precision.holds and l.precision.cached.get(a['job']) not in l.answers.pending:
                    return dict(kind='precision',configuration_id=cid,N_X=a['N_X'],N_Y=a['N_Y'])

    def closed(self, group):
        stage = self.loop.stage1
        if getattr(stage,'reference',None) and group.startswith('RTE/'):
            return True
        leader = getattr(stage,'status',{}).get('leaders',{}).get(group,{})
        counts = self.counts.get(group,{})
        return leader.get('closed_eta_5') or (counts.get('all_failed') and not counts.get('eligible'))

    def requests(self):
        self.raised_groups.clear()
        try:
            rows = read(self.p.root/'ops/requests.json')
        except FileNotFoundError:
            rows = []
        if not isinstance(rows,list):
            raise ValueError('expected a request list')
        active = {}
        for r in rows:
            if not isinstance(r,dict) or not isinstance(r.get('id'),str) or not 1<=len(r['id'])<=80:
                continue
            rid = r['id']
            if rid in active or not (r.get('reason') and r.get('time') and isinstance(r.get('target'),dict)
                                      and r.get('kind') in ('raise','add')):
                self.done[rid] = dict(state='refused',reason='invalid request')
            active[rid] = r
        for rid in self.done.keys()-active.keys():
            del self.done[rid]
        for rid,r in active.items():
            target = r.get('target')
            if rid in self.done or r.get('kind') != 'raise' or target.get('key'):
                continue
            group = target.get('group')
            if isinstance(group,str) and group in self.loop.stage1.cohorts and not self.closed(group):
                self.raised_groups.add(group)
        return active

    def build(self, target):
        """Resolve identifiers only through the current, fixed native frontier."""
        from .rpe_minimal_selector import allocation_request
        from .rpe_minimal_import import scientific_key
        p, l = self.p, self.loop
        stage = l.stage1
        kind = target['kind']
        if kind in ('q3','neighbor_q3','precision'):
            cid = target['configuration_id']
            if (cid in l.all_failed or cid in l.excluded or cid in l.adaptive.aliases
                    or cid in l.adaptive.retired_ids or cid in stage.floor_excluded):
                raise ValueError('excluded or all failed')
            case = l.cases[cid]
            def match(head):
                return all(isinstance(target[k],list) and all(type(v) is int and v>=0 for v in target[k])
                           and list(head[k])==target[k] for k in ('N_X','N_Y'))
            if kind == 'precision':
                prec = l.precision
                head,proof = prec.heads[cid]
                source = head['job']
                if (not prec.available or not match(head) or source in prec.holds or source in prec.done
                        or proof is not None):
                    raise ValueError('not an open V2 head')
                rank = next(i for i,(k,_) in enumerate(prec.ordered()) if k==source)
                if (prec.cached.get(source) in p.answers.pending or any(
                        t.get('precision_adapter') and source in t['dependencies']
                        for t in p.answers.pending.values())):
                    raise ValueError('already waiting')
                key = l.decision(prec.action(source,proof),source,rank)
                if key in p.answers.pending:
                    p.answers.pending[key]['priority'] = [-0.5,rank]
                return key
            if kind=='neighbor_q3' and cid in stage.seed:
                raise ValueError('not a neighbor')
            head = l.search.heads[cid]
            if not match(head):
                raise ValueError('not the current grid head')
            _,template = l.search.ready[case['method'],cid]
            req = allocation_request(template,head)
            key = scientific_key(req)
            if key in p.answers.pending:
                raise ValueError('already waiting')
            key = p.answers.offer(req,priority=p.state.get('priorities',{}).get(cid,[0]),
                                  dependencies=p.state.get('dependencies',{}).get(cid,()))
            l.search.offered[case['method'],cid].add(key)
            return key
        if kind not in ('compile','P4','calibration'):
            raise ValueError('not an enabled stage')
        pid,i = pair = target['physical_id'],target['path']
        if type(i) is not int or i<0:
            raise ValueError('invalid path')
        name = f'prices/{pid}-{i}.json'
        if pair in l.paid or name in l.outputs:
            raise ValueError('already accepted')
        if any(name==v['output'] for v in p.run.get('held_compile',{}).values()):
            raise ValueError('manual hold')
        if kind != 'calibration' and pid in stage.widths.blocked:
            raise ValueError('leader price deferred by width')
        if any(name in t['request'].get('preparation',{}).get('outputs',())
               for t in list(p.answers.pending.values())+[t for n,t in p.assigned.values()]):
            raise ValueError('already waiting or running')
        if pair not in stage.wanted:
            if kind!='compile' or name not in stage.ordinary:
                raise ValueError('not in current price frontier')
            # Re-offer just the native mapper's current template. No new campaign.
            item = stage.compile_templates[stage.ordinary[name]]
            if item['key'] in p.answers.rows or item['key'] in p.assigned:
                raise ValueError('already accepted or assigned')
            p.answers.pending[item['key']] = item.copy()
            return item['key']
        level,case,target_cell,probe = stage.wanted[pair]
        if ((kind=='P4' and (level!=-3 or case['method']!='PR_DF' or case['prefix']==0))
                or (kind=='calibration' and level!=-2) or case['id'] in l.all_failed
                or (kind=='compile' and (level!=-3 or case['method']=='PR_DF'))):
            raise ValueError('wrong price campaign')
        key = stage.offer(case,target_cell,probe,i,leader=stage.spec['adapter'] if target_cell is None else None)
        if key in p.answers.pending:
            item = p.answers.pending[key]
            item['priority'][0] = level
            if level==-2:
                item.pop('leader_price',None)
        return key

    def add(self, requests, sized, ready, capacity):
        p, l = self.p, self.loop
        consumed = sum(v.get('cpu_seconds',0) for v in self.done.values())
        for rid,r in requests.items():
            if rid in self.done or r['kind']!='add':
                continue
            key = None
            try:
                key = self.build(r['target'])
                if key in p.answers.rows or key in p.assigned:
                    raise ValueError('already accepted or assigned')
                t = sized(p.answers.pending[key])
                if getattr(l.stage1,'excluded_task',None) and l.stage1.excluded_task(t):
                    raise ValueError('RTE reference only')
                if p.exhausted(key) or not ready(t) or t.get('price_deferred'):
                    raise ValueError('failed, dependency or price hold')
                if key in l.stage1.unresolved and t['memory']>16*2**30 and t['priority'][0]>=0:
                    raise ValueError('unresolved large preparation')
                if t['memory']>capacity or not any(t['cpu']<=n['cpu'] and t['memory']<=n['memory']
                                                   for n in p.ops['nodes'].values()):
                    raise ValueError('no compatible node')
                cost = t['cpu']*t['seconds']
                if consumed+cost>2*3600*96:
                    raise ValueError('two-hour budget')
                if t.get('precision_adapter'):
                    l.precision.cached[t['dependencies'][0]] = key
                    l.checks.add(key)
                if t.get('samer_adapter'):
                    target = r['target']
                    l.stage1.paths[target['physical_id'],target['path']] = key
                consumed += cost
                self.done[rid] = dict(state='waiting',key=key,cpu_seconds=cost)
            except Exception as exc:
                if key is not None and key not in p.assigned:
                    p.answers.pending.pop(key,None)
                    if r['target'].get('kind') in ('q3','neighbor_q3'):
                        cid = r['target']['configuration_id']
                        l.search.offered[l.cases[cid]['method'],cid].discard(key)
                self.done[rid] = dict(state='refused',reason=str(exc)[:120] or 'outside fixed frontier')

    def promote(self, requests, tasks, beats, capacity):
        p, stage = self.p, self.loop.stage1
        running = {k for h in beats.values() if h for k in h['running']}
        manual = {a['output'] for a in p.run.get('held_compile',{}).values()}
        keys = set()
        self.promotions.clear()
        by_group = defaultdict(list)
        def boost(key, *, single=False):
            t = tasks.get(key)
            if (not t or key in running or key in stage.waiting or key in p.run.get('held_compile',{})
                    or t['memory']>capacity or t.get('price_deferred') or t.get('standby')
                    or manual.intersection(t['request'].get('preparation',{}).get('outputs',()))):
                return False
            if t.get('contender') and not (
                    single and p.run.get('molecule') == 'H6' and t['contender'] == 'TRUNCATED_PF/2nd'
                    and t['kind'] == 'PREPARATION:compile' and key in H6_B0I_CLOSING_KEYS):
                return False
            if key not in keys:
                keys.add(key)
                if t['priority'][:1] != [-4]:
                    t['priority'] = [-4,*t['priority']]
            return True
        for rid,r in requests.items():
            if rid in self.done or r.get('kind')!='raise':
                continue
            try:
                target = r['target']
                k = target.get('key')
                if not k:
                    group = target['group']
                    if group not in self.counts and group not in getattr(stage,'cohorts',{}):
                        raise ValueError('unknown group')
                    if self.closed(group):
                        self.done[rid] = dict(state='done',reason='closed',group=group)
                    else:
                        by_group[group].append(rid)
                        self.promotions[rid] = dict(state='active',group=group,raised=0)
                    continue
                if k in running or k in p.answers.rows:
                    self.promotions[rid] = dict(state='issued',key=k)
                    continue
                if k not in tasks and k not in p.answers.pending:
                    raise ValueError('not in current frontier')
                groups = self.describe(k,tasks.get(k) or p.answers.pending[k])[1]
                if groups and all(self.closed(g) for g in groups):
                    self.done[rid] = dict(state='done',reason='closed',key=k)
                elif boost(k, single=True):
                    self.promotions[rid] = dict(state='waiting',key=k)
                else:
                    self.promotions[rid] = dict(state='held',key=k,reason='reservation or hold')
            except Exception as exc:
                self.done[rid] = dict(state='refused',reason=str(exc)[:120])
        if by_group:
            for k,t in tasks.items():
                if k in running:
                    continue
                try:
                    groups = self.describe(k,t)[1]
                except (KeyError, ValueError, TypeError, IndexError):
                    continue
                for g in groups:
                    if g in by_group and boost(k):
                        for rid in by_group[g]:
                            self.promotions[rid]['raised'] += 1
        return keys

    def results(self, requests):
        statuses = {}
        p = self.p
        for rid in requests:
            v = self.done.get(rid) or self.promotions.get(rid) or dict(state='waiting')
            key = v.get('key')
            if v['state']=='waiting' and rid not in self.promotions:
                if key in p.assigned or key in p.answers.rows:
                    v = self.done[rid] = dict(v,state='issued')
                elif key not in p.answers.pending:
                    v = self.done[rid] = dict(v,state='refused',reason='no longer on frontier')
            statuses[rid] = v
        return statuses
