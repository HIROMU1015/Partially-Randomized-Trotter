"""H4 closing measurements. Rebuild from the accepted physical paths."""
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
import math
import time

from .rpe_minimal_screen import comparison_group, pr_group
from .rpe_minimal_precision import LIMIT, PASS, FAIL
from .rpe_price_policy import fraction
from .rpe_kappa_price_screen import _interval
from .rpe_schedule_search import KAPPA_FAMILY_CLOSED
from .rpe_scaled_shots import TERMINAL_MSE_PRUNED
from .rpe_phase2_decision import allocation_id
from .rpe_minimal_store import read
from .rpe_phase2_set_closing import Window, unresolved_head, unpriced_kind


BUILD_PER_CYCLE = 12


def priority(group):
    if group.startswith(('FULL_PF/', 'TRUNCATED_PF/')):
        return 1 if group.endswith('/2nd') else 4
    if group == 'PR_DF/2nd':
        return 2
    return None


def remaining(cid, row, proofs):
    """Only positive-price componentwise domination is used here."""
    passed = [a['vector'] for a in row['allocations'] if a['status']==PASS]
    for a in row['allocations']:
        if a['status'] in (FAIL, TERMINAL_MSE_PRUNED):
            continue
        if a['status']=='INCONCLUSIVE':
            d = proofs.get(allocation_id(dict(a,configuration_id=cid)))
            if d and fraction(d['lower'])>LIMIT and not a.get('conflicting_results'):
                continue
        if any(v!=a['vector'] and all(x<=y for x,y in zip(v,a['vector'],strict=True)) for v in passed):
            continue
        yield a


def price_axes(l, case):
    cid=case['id']
    pr=case['method']=='PR_DF'
    if not pr:
        axes=next(iter(l.state['prices'][cid]['methods'].values()))['axes']
        direct={(a['physical_id'],a['axis']):a for a in l.leader_prices.axes(axes)}
    screen=l.search.price_screen
    for cell in case['rounds']:
        for axis in 'XY':
            k=cell['id'],axis
            if not pr:
                q=direct[k]
                point=fraction(q['unit_price_RZ'])
                fixed=q['kind']=='DIRECT_COMPILED_RZ'
                yield point if fixed else 0,0,point,fixed
                continue
            rec=l.samer.current.get(k)
            bound=_interval(rec) if rec else None
            point=fraction(rec['point']) if rec and rec.get('point') is not None else None
            if bound:
                yield bound[0],0,point,rec['stage']=='P4'
            else:
                c=screen.cases.get(cid) if screen else None
                borrowed=screen._lower(c,cell,axis,cell) if c and screen._eligible(c) else 0
                yield 0,borrowed,point,False


def bounds(case, a, axes):
    low=borrowed=0
    missing=set()
    gain=Counter()
    for j,(n,(lo,other,point,fixed)) in enumerate(zip(a['vector'],axes,strict=True)):
        low+=lo*n
        borrowed+=other*n
        if point is None:
            missing.add(j//2)
        elif not fixed:
            gain[j//2]+=max(0,point-lo-other)*n
    return low,low+borrowed,missing,gain


def limits(info, first, second):
    return [(name,win['cid'],job,fraction(win['upper'])*20/21)
            for name,win,job in (('main',info,first),('ordinary',info.get('ordinary',{}),second))
            if win.get('upper')]


def thresholds(info, cid, a, first, second, cuts=None):
    """Separate the two 5% tests. Never discard an undecided allocation as isolated."""
    isolated=a['status']==PASS and cid in info.get('isolated',())
    for name,winner,job,cut in (limits(info, first, second) if cuts is None else cuts):
        if name=='ordinary' and isolated:
            continue
        if not (cid==winner and a.get('job')==job):
            yield name,cut


class Closing:
    def __init__(self,l):
        self.l=l
        self.groups=defaultdict(dict)
        self.dirty=set()
        self.initial=True
        self.report={}
        self.targets={}
        self.wanted={}
        self.passed_prices={}
        self.pending={}
        self.completed=defaultdict(dict)
        self.errors={}
        self.seen=set()
        self.signatures={}
        self.promote={}
        self.hold_nodes={}
        self.last=0.
        self.base_priority={}
        self.sized=None
        self.market = l.samer
        self.prices = l.leader_prices
        if not l.stage1:
            from .rpe_minimal_monitor import Monitor
            self.monitor=Monitor(self)

    def collect(self,row):
        l=self.l
        if row.get('diagnostic'):
            source=row['diagnostic']
            if row.get('screen'):
                try:
                    result=read(Path(row['directory'])/'artifacts/DECISION_RESULT.json')
                    self.prices.neighbors.diagnostic_rows[source]=result
                except (ValueError,OSError) as exc:
                    self.errors[source]=str(exc)
            else:
                self.errors[source]='diagnostic failed'
        if row.get('upper_stage') and row.get('screen') and row['key'] not in self.seen:
            self.seen.add(row['key'])
            l.precision.upper_samples.append((row.get('peak_tree_bytes') or row['peak_bytes'],row['cpu_seconds']))
        group=row.get('contender')
        if group:
            self.completed[group][row['key']]=row.get('cpu_seconds',0)
        if row.get('leader_price') or (self.l.stage1 and row.get('outputs') and
                row['outputs'][0].startswith('prices/')):
            pid=(row['leader_price'][0] if row.get('leader_price') else row['outputs'][0][7:].rsplit('-',1)[0])
            if group:
                self.signatures.pop(group,None)
            for method,cid in self.prices.owners.get(pid,()):
                self.dirty.add(cid)

    def budgets(self,case,cell):
        from .rpe_minimal_memory import shape
        from run_rpe_hchain_round import circuit_size
        units=circuit_size(cell)[0]
        t=self.sized(dict(kind='PREPARATION:compile',price_units=units,compile_shape=shape(cell),
                          request=dict(preparation=dict(outputs=['prices/'+cell['id']+'-0.json']))))
        if self.l.stage1:
            return t['memory'],t['cpu']*t['seconds']
        seconds=max(60,15+.05*units) if units>64 else t['seconds']
        return t['memory'],t['cpu']*seconds

    def refresh(self, cid):
        l=self.l
        case=l.cases[cid]
        group=comparison_group(case)
        bucket=self.groups[group]
        if (cid in l.excluded or cid in l.adaptive.aliases or cid in l.adaptive.retired_ids
                or (cid in l.stage1.floor_excluded if l.stage1 else len(case['rounds'])<=8)):
            bucket.pop(cid,None)
            return
        row=l.search.allocations.get(cid)
        if cid in l.all_failed:
            bucket[cid]=[]
        elif not row or row.get('technical_recovery_only') or row.get('execution_hold'):
            bucket[cid]=None
        else:
            alive=list(remaining(cid,row,{} if l.stage1 else l.terminal_allfail.proofs))
            axes=list(self.axes(case)) if alive else []
            bucket[cid]=[(a,bounds(case,a,axes)) for a in alive]
        self.errors.pop(cid,None)

    def axes(self,case):
        return price_axes(self.l,case)

    def scan(self, group, info):
        l=self.l
        cases=self.groups[group]
        first=info.get('key') or l.search.leaders.get(group,{}).get('key')
        ordinary=info.get('ordinary',{}).get('cid')
        second=l.search.results[l.cases[ordinary]['method'],ordinary]['evidence'] if ordinary else None
        band=priority(group)
        counts=Counter()
        lower=None
        may_refine=[]
        wanted={}
        held=set()
        nodes=set()
        restricted=set()
        cuts=limits(info,first,second)
        windows = {}
        if l.stage1 and info.get('upper'):
            for name,win,job in [('main', info, first), ('ordinary', info.get('ordinary',{}), second)]:
                if win.get('upper'):
                    windows[name] = Window(win['cid'],job,fraction(win['upper']),cases.get(win['cid']))
            cuts = [(name,w.cid,w.job,w.upper) for name,w in windows.items()]
        blockers_count = Counter(unpriced=0,below=0,v2=0)
        unpriced = Counter(passed=0,inconclusive=0,pending=0)
        probes = {}
        budgets={}
        for cid,rows in cases.items():
            if rows is None:
                held.add(cid)
                continue
            case=l.cases[cid]
            head=True
            done = l.precision.done if windows else {}
            blocked_head = False
            if windows and any(a['status']=='INCONCLUSIVE' for a,_ in rows):
                raw = l.search.allocations[cid]['allocations']
                blocked_head = unresolved_head(((a,None) for a in raw),done,PASS)
            for a,(base,lo,missing,gains) in rows:
                counts['remaining']+=1
                lower=lo if lower is None else min(lower,lo)
                key=a.get('job')
                counts['passed']+=int(a['status']==PASS)
                counts['undecided']+=int(a['status']=='INCONCLUSIVE')
                for window in windows.values():
                    if cid==window.cid and key==window.job:
                        window.add(cid,a,lo,window.upper,True,False)
                tests=thresholds(info,cid,a,first,second,cuts)
                blockers=[]
                for name,cut in tests:
                    if name=='main' and lo>cut:
                        counts['price_excluded']+=1
                    if lo<=cut:
                        if windows:
                            hi = None if missing else self.allocation_upper(cid,a['vector'])
                            reason = windows[name].add(cid,a,lo,hi,a['status']==PASS,
                                                       done.get(key)=='INCONCLUSIVE', blocked_head)
                            if not reason:
                                continue
                            if not blockers:
                                blockers_count[reason] += 1
                                if reason=='unpriced':
                                    unpriced[unpriced_kind(a['status']==PASS, done.get(key)=='INCONCLUSIVE')] += 1
                        counts[name]+=1
                        blockers.append(name)
                    elif base<=cut:
                        counts['assumption']+=1
                if l.stage1 and lo>base and not blockers and (not windows or lo>cuts[0][-1]) and any(
                        base<=cut for _,cut in thresholds(info,cid,a,first,second,cuts)):
                    counts['width_removed']+=1
                if not info.get('upper') and key!=first:
                    counts['main']+=1
                if (not l.stage1 and head and key in l.precision.first and l.precision.first[key]['status']=='INCONCLUSIVE'
                        and key not in l.precision.upper_done):
                    if blockers or (not info.get('upper') and group in ('RTE/2nd','RTE/4th(m5_best)')):
                        may_refine.append((lo,key))
                head=False
                if windows and blockers and a['status']==PASS:
                    # An upper endpoint needs the standard price, never a gain refinement.
                    for i in sorted(missing):
                        pid = case['rounds'][i]['id']
                        for pair in self.market.missing.get(pid,()):
                            probes.setdefault(pair[0],set()).add(pair)
                    continue
                if not blockers or not band:
                    continue
                if missing:
                    for i in sorted(missing):
                        pid=case['rounds'][i]['id']
                        pairs=self.market.missing.get(pid,())
                        if not pairs:
                            held.add(cid)
                        for pair in pairs:
                            if pair in self.market.deferred:
                                held.add(cid)
                            else:
                                wanted.setdefault(pair,(band,cid,None))
                    continue
                # Only the next physical cell per competitor. Re-rank after reception.
                best=None
                for j,gain in gains.items():
                    if gain<=0:
                        continue
                    cell=case['rounds'][j]
                    pid=cell['id']
                    if pid not in budgets:
                        budgets[pid]=self.budgets(case,cell)
                    memory,cost=budgets[pid]
                    if memory>self.capacity:
                        held.add(pid)
                        nodes.add(pid)
                        continue
                    if l.stage1 and 3*memory>self.capacity:
                        restricted.add(pid)
                        continue
                    score=gain/cost if band==2 else gain
                    if best is None or score>best[0]:
                        best=score,cell
                if best:
                    cell=best[1]
                    for i in range(8 if band==2 else 1):
                        pair=cell['id'],i
                        if pair not in l.paid and pair not in self.market.p4_paths:
                            wanted.setdefault(pair,(band,cid,cell))
                elif not gains or not any(gains.values()):
                    held.add(cid)
        pending_family=self.family_open.get(group,0)
        if not info.get('upper'):
            state=('上限なし' if counts['passed'] else
                   '合格未発見' if counts['remaining'] or held or pending_family or not cases else '規則の中で全敗')
        elif (counts['main'] or counts['ordinary'] or pending_family or held or
              info.get('classification')=='pending' or not info.get('group_close_ready',True)):
            state='範囲'
        else:
            state='許容幅の中'
        self.hold_nodes[group]=len(nodes)
        self.targets[group]=[(not group.endswith('/2nd'),group,lo,k) for lo,k in may_refine
                             if info.get('upper') or lo==lower]
        self.wanted[group]=wanted
        if l.stage1:
            from run_rpe_hchain_round import circuit_size
            # Sort probes once per changed group, not every path on every cycle.
            prices = self.passed_prices[group] = {}
            for paths in probes.values():
                size = circuit_size(self.market.needed[next(iter(paths))][2])
                prices.update(dict.fromkeys(sorted(paths),size))
            self.passed_prices[group] = dict(sorted(prices.items(),key=lambda row:row[1]))
        self.report[group]=dict(state=state,leader=info.get('cid'),upper=info.get('upper'),
             ordinary_upper=info.get('ordinary',{}).get('upper'),lower=str(lower) if lower is not None else None,
             competitors=counts['main'],ordinary=counts['ordinary'],undecided=counts['undecided'],
             assumed=counts['assumption'],held=len(held),waiting_families=pending_family,
             over_third=len(restricted))

        if windows:
            self.report[group].update(rule='MSE_COST_SET', lower=windows['main'].report()['lower'],
                                      windows={name:w.report() for name,w in windows.items()},
                                      blockers=dict(blockers_count), unpriced_breakdown=dict(unpriced),
                                      competitors=sum(blockers_count.values()))
        if l.stage1 and group.startswith('PR_DF/'):
            self.report[group]['price_excluded'] = counts['price_excluded']
        if l.stage1 and group in self.market.widths.rows:
            self.report[group]['width_removed'] = counts['width_removed']

    def update(self, sized):
        start=time.monotonic()
        l=self.l
        self.sized=sized
        self.capacity=max(v['memory'] for v in l.planner.ops['nodes'].values())
        flags=self.prices.neighbors
        flags.index_cases()
        changed=set()
        if self.initial and not l.stage1:
            self.dirty.update(l.search.allocations)
            self.initial=False
        for cid in sorted(self.dirty) if l.stage1 else self.dirty:
            if cid not in l.cases:
                continue
            group=comparison_group(l.cases[cid])
            if l.stage1 and group not in self.active:
                continue
            changed.add(group)
            try:
                self.refresh(cid)
            except (KeyError,TypeError,ValueError,ArithmeticError,OSError) as exc:
                self.groups[group][cid]=None
                self.errors[cid]=str(exc)
        self.dirty.clear()
        revision = getattr(l.adaptive,'progress_revision',0),len(l.adaptive.families)
        if getattr(self,'revision',None)!=revision:
            self.family_open=Counter()
            progress=getattr(l.adaptive,'family_progress',{})
            for f in l.adaptive.families:
                if progress.get(f,('OPEN',))[0] not in KAPPA_FAMILY_CLOSED:
                    self.family_open[pr_group(*f[:2])]+=1
            self.revision=revision
        for g in flags.groups:
            if l.stage1 and g not in self.active:
                continue
            info=self.prices.status.get(g,{})
            sig=(info.get('cid'),info.get('upper'),info.get('classification'),info.get('group_close_ready'),
                 info.get('ordinary',{}).get('cid'),info.get('ordinary',{}).get('upper'),
                 tuple(info.get('isolated',())),self.family_open[g],l.search.leaders.get(g,{}).get('key'))
            if self.signatures.get(g)!=sig or g in changed:
                self.scan(g,info)
                self.signatures[g]=sig
        targets=[k for *_,k in sorted(t for group in self.targets.values() for t in group)]
        if not l.stage1 and targets!=l.precision.upper_targets:
            l.precision.upper_targets=targets
            l.check_slots=None
        self.issue()
        self.last=round(time.monotonic()-start,6)

    def issue(self):
        l=self.l
        market=self.market
        active={}
        for group in sorted(self.wanted,key=lambda g:priority(g) or 10):
            for pair,data in self.wanted[group].items():
                if l.stage1 and 'prices/%s-%d.json'%pair in market.ordinary:
                    continue
                if pair in l.paid or pair in market.p4_paths or pair in self.prices.pending:
                    continue
                active.setdefault(pair,(group,*data))
        if l.stage1:
            self.include_passed(active)
        for pair,key in list(self.pending.items()):
            if pair not in active:
                if key not in l.planner.assigned and (not l.stage1 or
                        (l.answers.pending.get(key,{}).get('contender') or
                         self.promote.get(key,(None,None))[1]==-1) and pair not in self.prices.pending
                        and 'prices/%s-%d.json'%pair not in market.ordinary):
                    l.answers.pending.pop(key,None)
                del self.pending[pair]
        for key,prior in self.base_priority.items():
            task=l.answers.pending.get(key)
            if task and key in self.promote and task['priority'][:2]==[0,self.promote[key][1]]:
                task['priority']=prior
                task.pop('contender',None)
        self.base_priority={}
        self.promote={}
        offers=Counter()
        # Keep large wave construction outside the planner's critical path.
        built=0
        # Avoid letting an entire calibration backlog precede all direct requests.
        for pair,(g,band,cid,cell) in sorted(active.items(),key=lambda entry:
                (entry[1][1]==2 and entry[1][3] is None,entry[1][1])):
            try:
                key=self.pending.get(pair) or market.jobs.get(pair)
                if key not in l.answers.pending:
                    if built>=BUILD_PER_CYCLE:
                        continue
                    if cell is None:
                        if pair not in market.needed or pair in market.deferred:
                            continue
                        args=market.needed[pair]
                        if l.stage1 and args[1] is None:
                            key=market.offer(*args,leader=self.prices.adapter)
                        else:
                            key=market.offer(*args)
                        market.jobs[pair]=key
                    else:
                        key=market.offer(l.cases[cid],pair[0],cell,pair[1],leader=self.prices.adapter)
                    built+=1
                if key not in l.answers.pending:
                    continue
                if l.planner.exhausted(key):
                    self.errors[pair]='measurement exhausted'
                    continue
                if cell is not None or l.stage1:
                    self.pending[pair]=key
                self.promote[key]=g,band
                offers[g]+=1
                self.errors.pop(pair,None)
            except (KeyError,TypeError,ValueError,ArithmeticError,OSError) as exc:
                self.errors[pair]=str(exc)
        for g,r in self.report.items():
            done=self.completed[g]
            r.update(issued=len(done)+offers[g],accepted=len(done),cpu_seconds=round(sum(done.values()),3))

    def priorities(self):
        for key,(g,band) in self.promote.items():
            t=self.l.answers.pending.get(key)
            if t is not None:
                if t.get('contender')!=g or t['priority'][:2]!=[0,band]:
                    self.base_priority[key]=t['priority']
                    t['priority']=[0,band,*t['priority']]
                t['contender']=g
