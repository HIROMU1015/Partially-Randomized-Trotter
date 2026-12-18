"""H4 closing measurements. Rebuild from the accepted physical paths."""
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
import math
import time

from .rpe_minimal_screen import comparison_group, pr_group
from .rpe_minimal_precision import LIMIT, PASS, FAIL
from .rpe_price_policy import fraction
from .rpe_minimal_leaders import deterministic_interval
from .rpe_kappa_price_screen import _interval
from .rpe_schedule_search import KAPPA_FAMILY_CLOSED
from .rpe_scaled_shots import TERMINAL_MSE_PRUNED
from .rpe_phase2_decision import allocation_id
from .rpe_minimal_store import read


def paths_per_cell(group):
    if group.startswith(('FULL_PF/', 'TRUNCATED_PF/')):
        return 1
    if group.startswith('PR_DF/'):
        return 8
    return 0  # Reference only.


def measurement_value(gain, gap, cpu_seconds):
    """Fraction of a competitor's remaining gap per CPU second, for order only."""
    return (1. if gain >= gap else float(gain/gap)) / max(1, cpu_seconds)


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
                yield deterministic_interval(q,l.samer)[0],0,point,fixed
                continue
            rec=l.samer.current.get(k)
            bound=_interval(rec) if rec else None
            point=fraction(rec['point']) if rec and rec.get('point') is not None else None
            if bound:
                extra = 0
                if rec.get('basis',{}).get('outside_r') and screen:
                    c=screen.cases.get(cid)
                    if c and screen._eligible(c):
                        extra = max(0,screen._lower(c,cell,axis,cell)-bound[0])
                yield bound[0],extra,point,rec['stage']=='P4'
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


def thresholds(info, cid, a, first, second):
    """Separate the two 5% tests. Never discard an undecided allocation as isolated."""
    isolated=a['status']==PASS and cid in info.get('isolated',())
    for name,win,job in (('main',info,first),('ordinary',info.get('ordinary',{}),second)):
        if name=='ordinary' and isolated:
            continue
        if win.get('upper') and not (cid==win['cid'] and a.get('job')==job):
            yield name,fraction(win['upper'])*20/21


class Closing:
    def __init__(self,l):
        self.l=l
        self.groups=defaultdict(dict)
        self.dirty=set()
        self.initial=True
        self.report={}
        self.reference={}
        if getattr(l,'reference_ids',()):
            try:
                previous=read(l.planner.root/'status.json')['closing']
                self.reference={g:row for g,row in previous.items() if g.startswith('RTE/')}
            except (KeyError,ValueError,OSError,TypeError):
                pass  # Reconstruct the reference from accepted results if needed.
        self.targets={}
        self.wanted={}
        self.values={}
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
        from .rpe_minimal_monitor import Monitor
        self.monitor=Monitor(self)

    def collect(self,row):
        l=self.l
        if row.get('diagnostic'):
            source=row['diagnostic']
            if row.get('screen'):
                try:
                    result=read(Path(row['directory'])/'artifacts/DECISION_RESULT.json')
                    l.leader_prices.neighbors.diagnostic_rows[source]=result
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
        if row.get('leader_price'):
            pid=row['leader_price'][0]
            if group:
                self.signatures.pop(group,None)
            for method,cid in l.leader_prices.owners.get(pid,()):
                self.dirty.add(cid)

    def budgets(self,case,cell):
        from .rpe_minimal_memory import shape
        from run_rpe_hchain_round import circuit_size
        units=circuit_size(cell)[0]
        t=self.sized(dict(kind='PREPARATION:compile',price_units=units,compile_shape=shape(cell)))
        seconds=max(60,15+.05*units) if units>64 else t['seconds']
        return t['memory'],t['cpu']*seconds

    def refresh(self, cid):
        l=self.l
        case=l.cases[cid]
        group=comparison_group(case)
        bucket=self.groups[group]
        if (cid in l.excluded or cid in getattr(l, 'b0i_excluded', ())
                or cid in l.adaptive.aliases or cid in l.adaptive.retired_ids
                or len(case['rounds'])<=8):
            bucket.pop(cid,None)
            return
        row=l.search.allocations.get(cid)
        if cid in l.all_failed:
            bucket[cid]=[]
        elif not row or row.get('technical_recovery_only') or row.get('execution_hold'):
            bucket[cid]=None
        else:
            alive=list(remaining(cid,row,l.terminal_allfail.proofs))
            axes=list(price_axes(l,case)) if alive else []
            bucket[cid]=[(a,bounds(case,a,axes)) for a in alive]
        self.errors.pop(cid,None)

    def scan(self, group, info):
        l=self.l
        if group in self.reference:
            self.report[group]=dict(self.reference[group],state='対象外（参考）',held=0,waiting_families=0)
            return
        cases=self.groups[group]
        pr=group.startswith('PR_DF/')
        contenders=set()
        first=l.search.leaders.get(group,{}).get('key')
        ordinary=info.get('ordinary',{}).get('cid')
        second=l.search.results[l.cases[ordinary]['method'],ordinary]['evidence'] if ordinary else None
        paths=paths_per_cell(group)
        values=Counter()
        budgets={}
        def budget(case,cell):
            if cell['id'] not in budgets:
                budgets[cell['id']]=self.budgets(case,cell)
            return budgets[cell['id']]
        counts=Counter()
        lower=None
        may_refine=[]
        wanted={}
        held=set()
        nodes=set()
        for cid,rows in cases.items():
            if rows is None:
                held.add(cid)
                continue
            case=l.cases[cid]
            head=True
            for a,(base,lo,missing,gains) in rows:
                counts['remaining']+=1
                lower=lo if lower is None else min(lower,lo)
                key=a.get('job')
                counts['passed']+=int(a['status']==PASS)
                counts['undecided']+=int(a['status']=='INCONCLUSIVE')
                tests=dict(thresholds(info,cid,a,first,second))
                blockers=[]
                for name,cut in tests.items():
                    if lo<=cut:
                        counts[name]+=1
                        if pr:
                            contenders.update(c['id'] for c in case['rounds'])
                        blockers.append(name)
                    elif base<=cut:
                        counts['assumption']+=1
                if not info.get('upper') and key!=first:
                    counts['main']+=1
                if (head and key in l.precision.first and l.precision.first[key]['status']=='INCONCLUSIVE'
                        and key not in l.precision.upper_done):
                    if blockers:
                        may_refine.append((lo,key))
                head=False
                if not blockers or not paths:
                    continue
                if missing:
                    # Price a shared prerequisite once. Split the credit among
                    # the missing inputs needed to obtain this allocation's point.
                    count=sum(len(l.samer.missing.get(case['rounds'][i]['id'],())) for i in missing)
                    for i in sorted(missing):
                        pid=case['rounds'][i]['id']
                        pairs=l.samer.missing.get(pid,())
                        if not pairs:
                            held.add(cid)
                        for pair in pairs:
                            if pair in l.samer.deferred:
                                held.add(cid)
                            else:
                                wanted.setdefault(pair,(paths,cid,None))
                                if pair in l.samer.needed:
                                    _,cost=budget(case,l.samer.needed[pair][2])
                                    values[pair]+=1/(count*max(1,cost))
                    continue
                # Only the next physical cell per competitor. Re-rank after reception.
                gap=max(tests[name] for name in blockers)-lo
                best=None
                for j,gain in gains.items():
                    if gain<=0:
                        continue
                    cell=case['rounds'][j]
                    pid=cell['id']
                    memory,cost=budget(case,cell)
                    if memory>self.capacity:
                        held.add(pid)
                        nodes.add(pid)
                        continue
                    todo=[(pid,i) for i in range(paths)
                          if (pid,i) not in l.paid and (pid,i) not in l.samer.p4_paths]
                    if not todo:
                        continue
                    # Preserve the choice within each allocation. Only the order
                    # across the selected cells uses shared savings per CPU second.
                    score=gain/cost if paths==8 else gain
                    if best is None or score>best[0]:
                        best=score,cell,todo,measurement_value(gain,gap,cost*len(todo))
                if best:
                    _,cell,todo,value=best
                    for pair in todo:
                        wanted.setdefault(pair,(paths,cid,cell))
                        values[pair]+=value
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
        if group.startswith('RTE/'):
            state='対象外（参考）'
            held.clear()
            pending_family=0
        self.hold_nodes[group]=len(nodes)
        self.targets[group]=[(lo,k) for lo,k in may_refine
                             if info.get('upper') or lo==lower]
        self.wanted[group]=wanted
        self.values[group]=values
        self.report[group]=dict(state=state,leader=info.get('cid'),upper=info.get('upper'),
             ordinary_upper=info.get('ordinary',{}).get('upper'),lower=str(lower) if lower is not None else None,
             competitors=counts['main'],ordinary=counts['ordinary'],undecided=counts['undecided'],
             assumed=counts['assumption'],held=len(held),waiting_families=pending_family)
        if pr:
            leader={c['id'] for c in l.cases.get(info.get('cid'),{}).get('rounds',())}
            for field in ('outside_r','outside_ld'):
                ids=getattr(l.samer,field,{}).get(group,set())
                self.report[group][field+'_cells']=len(ids)
                self.report[group][field+'_leader']=len(ids & leader)
                self.report[group][field+'_contenders']=len(ids & contenders)
        if group.startswith('RTE/'):
            self.reference[group]=self.report[group]

    def update(self, sized):
        start=time.monotonic()
        l=self.l
        self.sized=sized
        self.capacity=max(v['memory'] for v in l.planner.ops['nodes'].values())
        flags=l.leader_prices.neighbors
        flags.index_cases()
        changed=set()
        if self.initial:
            self.dirty.update(l.search.allocations)
            self.initial=False
        for cid in self.dirty:
            if cid not in l.cases:
                continue
            group=comparison_group(l.cases[cid])
            changed.add(group)
            try:
                if group not in self.reference:
                    self.refresh(cid)
            except (KeyError,TypeError,ValueError,ArithmeticError) as exc:
                self.groups[group][cid]=None
                self.errors[cid]=str(exc)
        self.dirty.clear()
        self.family_open=Counter()
        for f,progress in l.adaptive.family_progress.items():
            if progress[0] not in KAPPA_FAMILY_CLOSED:
                self.family_open[pr_group(*f[:2])]+=1
        for g in flags.groups:
            info=l.leader_prices.status.get(g,{})
            sig=(info.get('cid'),info.get('upper'),info.get('classification'),info.get('group_close_ready'),
                 info.get('ordinary',{}).get('cid'),info.get('ordinary',{}).get('upper'),
                 tuple(info.get('isolated',())),self.family_open[g],l.search.leaders.get(g,{}).get('key'))
            if self.signatures.get(g)!=sig or g in changed:
                self.scan(g,info)
                self.signatures[g]=sig
        targets=[k for *_,k in sorted(t for group in self.targets.values() for t in group)]
        if targets!=l.precision.upper_targets:
            l.precision.upper_targets=targets
            l.check_slots=None
        self.issue()
        self.last=round(time.monotonic()-start,6)

    def issue(self):
        l=self.l
        market=l.samer
        active={}
        values=Counter()
        for group in self.wanted:
            for pair,data in self.wanted[group].items():
                if pair in l.paid or pair in market.p4_paths or pair in l.leader_prices.pending:
                    continue
                active.setdefault(pair,(group,*data))
                values[pair]+=self.values[group][pair]
        # A restart must not drop still-needed packets just because the
        # 12-new-request budget has not reached them yet.
        for key,(_,task) in l.planner.assigned.items():
            if task.get('contender') and task.get('leader_price'):
                pair=tuple(task['leader_price'])
                if pair in active and active[pair][3] is not None:
                    self.pending[pair]=key
                    l.answers.pending.setdefault(key,task.copy())
        for pair,key in list(self.pending.items()):
            if pair not in active:
                if l.leader_prices.pending.get(pair)==key:
                    # The same packet is now needed for U. Keep its leader rank.
                    if key in l.answers.pending:
                        l.answers.pending[key].pop('contender',None)
                elif key not in l.planner.assigned:
                    l.answers.pending.pop(key,None)
                del self.pending[pair]
        for key,prior in self.base_priority.items():
            task=l.answers.pending.get(key)
            if task and key in self.promote and task['priority'][:2]==[0,4]:
                task['priority']=prior
                task.pop('contender',None)
        self.base_priority={}
        self.promote={}
        offers=Counter()
        # Keep large wave construction outside the planner's critical path.
        built=0
        # Build and dispatch in the same order, including all paths of each cell.
        for pair in sorted(active,key=lambda p:(-values[p],p)):
            g,_,cid,cell=active[pair]
            try:
                key=self.pending.get(pair) or market.jobs.get(pair)
                if key not in l.answers.pending:
                    if built>=12:
                        continue
                    if cell is None:
                        if pair not in market.needed or pair in market.deferred:
                            continue
                        key=market.offer(*market.needed[pair])
                        market.jobs[pair]=key
                    else:
                        key=market.offer(l.cases[cid],pair[0],cell,pair[1],leader=l.leader_prices.adapter)
                    built+=1
                if key not in l.answers.pending:
                    continue
                if l.planner.exhausted(key):
                    self.errors[pair]='measurement exhausted'
                    continue
                if cell is not None:
                    self.pending[pair]=key
                self.promote[key]=g,(-values[pair],*pair)
                offers[g]+=1
                self.errors.pop(pair,None)
            except (KeyError,TypeError,ValueError,ArithmeticError,OSError) as exc:
                self.errors[pair]=str(exc)
        for g,r in self.report.items():
            done=self.completed[g]
            if not g.startswith('RTE/'):
                r['outside_validation_cells']=getattr(market,'status',{}).get(
                    'outside_validation_by_group',{}).get(g,0)
            r.update(issued=len(done)+offers[g],accepted=len(done),cpu_seconds=round(sum(done.values()),3))

    def priorities(self):
        for key,(g,rank) in self.promote.items():
            t=self.l.answers.pending.get(key)
            if t is not None:
                if key not in self.base_priority:
                    self.base_priority[key]=t['priority']
                t.update(priority=[0,4,*rank],contender=g)
