"""Non-blocking H4 planner summary and requests for existing planner actions."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import time

from .rpe_minimal_screen import comparison_group
from .rpe_minimal_memory import shape
from .rpe_minimal_store import replace
from .rpe_phase2_decision import allocation_id, PASS


def kind(task):
    if task.get('diagnostic') or task.get('neighbor'):
        return 'neighbor'
    if task.get('upper_stage'):
        return '65536'
    if task.get('precision_adapter'):
        return '8192'
    if task.get('leader_price'):
        return 'P4' if task.get('compile_shape',[None])[0]=='PR' else 'compile'
    if task.get('samer_adapter'):
        return 'calibration'
    return task['kind'].split(':')[-1] if task['kind'].startswith('PREPARATION:') else 'Q3'


class Monitor:
    def __init__(self, closing):
        self.closing=closing
        self.l=closing.l
        self.p=self.l.planner
        self.handled={}
        self.raised={}
        self.stalled={}
        self.idle={}
        self.flow={}
        self.previous={}
        self.baseline={}
        self.rev=None

    def groups(self,task):
        if task.get('contender'):
            yield task['contender']
            return
        l=self.l
        key=task['key']
        req=task.get('request',{})
        if task.get('leader_price'):
            for g,paths in l.leader_prices.requested.items():
                if tuple(task['leader_price']) in paths:
                    yield g.removesuffix('/ordinary')
            return
        if task.get('samer_adapter'):
            for out in req['preparation']['outputs']:
                if not out.startswith('prices/') or not out.endswith('.json'):
                    continue
                pid,i=Path(out).stem.rsplit('-',1)
                data=l.samer.needed.get((pid,int(i)))
                if data:
                    yield comparison_group(data[0])
            return
        cid=req.get('configuration_id')
        if not cid and task.get('dependencies'):
            cid=l.answers.rows.get(task['dependencies'][0],{}).get('configuration_id')
        if cid in l.cases:
            yield comparison_group(l.cases[cid])
        elif task.get('neighbor'):
            for g,info in l.leader_prices.status.items():
                if any(n.get('request')==key for n in info.get('neighbors',())):
                    yield g

    def read(self):
        try:
            requests=json.loads((self.p.root/'ops/requests.json').read_bytes())
        except FileNotFoundError:
            requests=[]
        if not isinstance(requests,list):
            raise ValueError('Expected request list')
        active={r['id'] for r in requests if isinstance(r,dict) and isinstance(r.get('id'),str)}
        self.handled={k:v for k,v in self.handled.items() if k in active}
        return requests

    def resolve(self,target,sized):
        l=self.l
        task_type=target['kind']
        if task_type in ('compile','P4','calibration'):
            pid,i=target['physical_id'],target['path']
            if type(i)!=int or i<0:
                raise ValueError('invalid path')
            pair=pid,i
            market=l.samer
            if pair in l.paid or pair in market.p4_paths:
                raise ValueError('accepted')
            if pair in market.deferred:
                raise ValueError('price or all-failed hold')
            if any(k in l.answers.pending or k in self.p.assigned for k in
                   (market.jobs.get(pair),self.closing.pending.get(pair),l.leader_prices.pending.get(pair))):
                raise ValueError('already active')
            if task_type=='P4' and 'configuration_id' in target:
                # An explicit direct quote can concern a passed design even
                # after the group closed. It has no automatic contender owner.
                cid=target['configuration_id']
                case=l.cases[cid]
                g=comparison_group(case)
                cell=next((r for r in case['rounds'] if r['id']==pid),None)
                if (not g.startswith('PR_DF/') or cell is None or i>=8
                        or not any(a['status']==PASS for a,_ in self.closing.groups[g].get(cid) or ())
                        or not all(market.current.get((pid,a),{}).get('stage')=='P3' for a in 'XY')):
                    raise ValueError('expected a passed PR model cell')
                if (any(t.get('leader_price')==[pid,i] for t in l.answers.pending.values())
                        or any(t.get('leader_price')==[pid,i] for _,t in self.p.assigned.values())):
                    raise ValueError('already active')
                memory,cpu=self.closing.budgets(case,cell)
                def build():
                    key=market.offer(case,pid,cell,i,leader=l.leader_prices.adapter)
                    l.answers.pending[key].update(priority=[0,4,0,pid,i],contender=g)
                    return key
            elif task_type=='calibration' and pair in market.needed:
                case,target_id,cell,i=market.needed[pair]
                if case.get('id') in getattr(l,'reference_ids',()):
                    raise ValueError('reference only')
                memory,cpu=self.closing.budgets(case,cell)
                if pair not in market.passed_m and memory>16*2**30:
                    raise ValueError('undecided memory hold')
                def build():
                    key=market.offer(case,target_id,cell,i)
                    market.jobs[pair]=key
                    return key
            else:
                for g,items in self.closing.wanted.items():
                    if pair in items:
                        paths,cid,cell=items[pair]
                        if cell and task_type==('P4' if paths==8 else 'compile'):
                            break
                else:
                    raise ValueError('not requested by current closing rules')
                case=l.cases[cid]
                memory,cpu=self.closing.budgets(case,cell)
                def build():
                    key=market.offer(case,pid,cell,i,leader=l.leader_prices.adapter)
                    self.closing.pending[pair]=key
                    self.closing.promote[key]=g,(-self.closing.values[g][pair],*pair)
                    self.closing.priorities()
                    return key
            if memory>self.closing.capacity:
                raise ValueError('node memory')
            return cpu,build
        cid=target['configuration_id']
        if cid in getattr(l,'reference_ids',()):
            raise ValueError('reference only')
        case=l.cases[cid]
        aid=target['allocation']
        if task_type in ('precision','8192','65536'):
            for job in l.answers.pending.values():
                if job.get('precision_adapter') and not job.get('diagnostic'):
                    row=l.answers.rows[job['dependencies'][0]]
                    if allocation_id(row)==aid:
                        raise ValueError('already active')
            for k,d in l.precision.first.items():
                if d['allocation']==aid and d['precision']['source']['configuration_id']==cid:
                    if k in l.precision.upper_targets and k not in l.precision.upper_done and task_type!='8192':
                        def build():
                            l.check_slots=None
                            l.fill_checks()
                            return l.precision.upper_cache[k]
                        return l.precision.report()['upper_estimate'][1],build
            a,_=l.precision.heads[cid]
            if allocation_id(dict(a,configuration_id=cid))==aid and task_type!='65536':
                def build():
                    l.check_slots=None
                    l.fill_checks()
                    return l.precision.cached[a['job']]
                return l.precision.config['seconds'],build
        if task_type in ('Q3','neighbor'):
            for task in l.answers.pending.values():
                req=task.get('request',{})
                if req.get('configuration_id')==cid and allocation_id(req)==aid:
                    raise ValueError('already active')
            if task_type=='Q3' and (case['method'],cid) in l.search.ready:
                def build():
                    l.answers.dirty.add((case['method'],cid))
                    l.search.refresh(l.planner)
                    return next(k for k in l.search.offered[case['method'],cid]
                                if allocation_id(l.answers.pending[k]['request'])==aid)
                return sized(dict(kind=case['method']))['seconds']*sized(dict(kind=case['method']))['cpu'],build
            if task_type=='neighbor':
                for g,info in l.leader_prices.status.items():
                    for row in (info,info.get('waiting',{}),info.get('ordinary',{})):
                        if not any(x.get('cid')==cid and x.get('request') for x in row.get('neighbors',())):
                            continue
                        win=l.search.results[case['method'],row['cid']]
                        if allocation_id(dict(win,configuration_id=cid))==aid:
                            return 1800,lambda:l.leader_prices.neighbors.request(case,win)['request']
        raise ValueError('not a current grid or precision request')

    def restore(self):
        # Undo only our overlay, before normal ranking or a change of consumer.
        for k,(task,prior) in self.raised.items():
            if self.l.answers.pending.get(k) is task and task['priority']==[-1]:
                task['priority']=prior
        self.raised.clear()

    def promote(self,name,target,running,sized):
        pending=self.l.answers.pending
        group=target.get('group')
        key=target.get('key')
        report=getattr(self.closing,'report',{})
        if bool(group)==bool(key) or (group and group not in report):
            raise ValueError('unknown target')
        previous=self.handled.get(name,{})
        if group and report[group]['state'] in ('許容幅の中','規則の中で全敗','対象外（参考）'):
            self.handled[name]=dict(state='済み',group=group)
            return
        if key and (key in running or key in getattr(self.l.answers,'rows',{})):
            if previous.get('state')=='適用中':
                self.handled[name]=dict(state='済み',key=key)
                return
            raise ValueError('already running or accepted')
        keys=[]
        for k,t in pending.items():
            if k in running or t.get('price_deferred') or self.p.exhausted(k):
                continue
            if (k==key if key else group in self.groups(t)):
                if key:
                    owners=set(self.groups(t))
                    if owners and all(report.get(g,{}).get('state') in ('許容幅の中','規則の中で全敗','対象外（参考）') for g in owners):
                        self.handled[name]=dict(state='済み',key=key)
                        return
                if sized(t)['memory']<=self.closing.capacity:
                    keys.append(k)
        if key and not keys:
            raise ValueError('no eligible waiting task')
        for k in keys:
            t=pending[k]
            self.raised.setdefault(k,(t,t['priority']))
            t['priority']=[-1]
        self.handled[name]=dict(state='適用中',count=len(keys),group=group,key=key)

    def requests(self,beats,sized):
        running={k for b in beats.values() if b for k in b['running']}
        remaining=192*3600
        for req in self.read():
            if not isinstance(req,dict) or not isinstance(req.get('id'),str):
                continue
            name=req['id']
            if name in self.handled and self.handled[name]['state']!='適用中':
                continue
            try:
                target=req['target']
                if not req.get('reason') or not req.get('time'):
                    raise ValueError('missing time or reason')
                if req['kind']=='raise':
                    self.promote(name,target,running,sized)
                    continue
                elif req['kind']=='add':
                    cost,build=self.resolve(target,sized)
                    if not 0<cost<=remaining:
                        raise ValueError('CPU budget')
                    key=build()
                    if key in self.l.answers.rows or key not in self.l.answers.pending:
                        raise ValueError('not pending')
                    remaining-=cost
                    keys=[key]
                else:
                    raise ValueError('unknown operation')
                self.handled[name]=dict(state='出した',count=len(keys),key=keys[0])
            except (ValueError,KeyError,OSError,TypeError,AttributeError,StopIteration) as exc:
                self.handled[name]=dict(state='拒否',reason=str(exc)[:150] or 'not eligible')

    def intervals(self,groups,nodes,beats,now):
        for g,row in groups.items():
            if (row['state'] not in ('許容幅の中','規則の中で全敗','対象外（参考）') and not row['running']
                    and not row['waiting'] and row['next']['reason'] not in ('規則上なし','判断待ち')):
                row['stalled_since']=self.stalled.setdefault(g,now)
                self.flow.pop(g,None)
            else:
                self.stalled.pop(g,None)
                row['flow_since']=self.flow.setdefault(g,now)
        for node,b in beats.items():
            if not b:
                self.idle.pop(node,None)
                continue
            cpu,mem,stamp=b.get('actual_cpu'),b.get('mem_available'),b.get('sampled_at')
            rec=nodes[node]
            rec.update(actual_cpu=cpu,mem_available=mem,sampled_at=stamp)
            avg=b.get('actual_cpu_30m')
            rec['actual_cpu_30m']=avg
            minimum=rec.get('min_wait_bytes')
            fits=rec.get('short_wait') or (minimum and mem is not None and minimum<=mem-40*2**30)
            if fits and avg is not None and avg<88 and stamp is not None and abs(now-stamp)<60:
                rec['idle_since']=self.idle.setdefault(node,min(stamp,now))
            else:
                self.idle.pop(node,None)

    def publish(self,beats,sized,status,ready=()):
        l=self.l
        market=l.samer
        running={k for b in beats.values() if b for k in b['running']}
        nodes={n:dict(cpu=b['cpu'],GiB=round(b['memory']/2**30,3),version=b['version'])
               for n,b in beats.items() if b}
        now=time.time()
        # Reuse SameR's consumer projection, including shared probes.
        rev=(id(market.needed),id(market.deferred),len(market.passed_m),
             status['accepted'])
        if rev!=self.rev:
            self.baseline=defaultdict(Counter)
            sizes={}
            for pair,(case,pid,probe,index) in market.needed.items():
                g=comparison_group(case)
                if g.startswith('RTE/'):
                    continue
                if pair in market.allfail_paths:
                    reason='all_failed'
                elif pair in market.deferred:
                    reason='price'
                else:
                    key=probe['id']
                    if key not in sizes:
                        sizes[key]=self.closing.budgets(case,probe)[0]
                    size=sizes[key]
                    if size>16*2**30 and pair not in market.passed_m:
                        reason='undecided_16GiB'
                    elif size>self.closing.capacity:
                        reason='node'
                    else:
                        continue
                self.baseline[g][reason]+=1
            self.rev=rev
        groups={g:dict(row,running=Counter(),waiting=Counter(),holds=self.baseline[g].copy())
                for g,row in self.closing.report.items()}
        preferred={}
        pending=l.answers.pending
        for k,t in pending.items():
            active=k in running
            reason=None
            if not active:
                if t.get('price_deferred'):
                    continue
                if self.p.exhausted(k):
                    reason='failure'
                elif any(d not in l.answers.rows for d in t.get('dependencies',())):
                    reason='dependency'
                elif sized(t)['memory']>self.closing.capacity:
                    reason='node'
            for g in set(self.groups(t)):
                if g not in groups:
                    continue
                row=groups[g]
                if reason:
                    row['holds'][reason]+=1
                else:
                    row['running' if active else 'waiting'][kind(t)]+=1
                if not active and (g not in preferred or t['priority']<preferred[g]):
                    preferred[g]=t['priority']
                    estimate=sized(t)
                    row['next']=dict(key=k,kind=kind(t),reason=reason or 'reservation',
                                     memory=estimate['memory'],GiB=round(estimate['memory']/2**30,3),
                                     cpu=estimate['cpu'],seconds=estimate['seconds'])
        for g,row in groups.items():
            if self.closing.hold_nodes.get(g):
                row['holds']['node']+=self.closing.hold_nodes[g]
            if 'next' not in row:
                waiting=next(iter(self.closing.wanted.get(g,{})),None)
                if row['running']:
                    row['next']=dict(reason='running')
                elif waiting:
                    stage=self.closing.wanted[g][waiting]
                    row['next']=dict(physical_id=waiting[0],path=waiting[1],reason='dependency',
                                     kind='calibration' if stage[2] is None else
                                          'P4' if stage[0]==8 else 'compile')
                elif row['state'] in ('許容幅の中','規則の中で全敗','対象外（参考）'):
                    row['next']=dict(reason='規則上なし')
                elif row.get('waiting_families'):
                    row['next']=dict(reason='family_open')
                elif row['held'] or row['undecided']:
                    row['next']=dict(reason='held' if row['held'] else 'undecided')
                else:
                    row['next']=dict(reason='dependency')
            previous=self.previous.get(g)
            if not previous or previous[0]!=row:
                self.previous[g]=row.copy(),now
            row['changed']=self.previous[g][1]
        # Include ready work behind a large first choice and the worker queue.
        from .rpe_minimal_worker import backfill_size
        for n,rec in nodes.items():
            queued=(self.p.assigned[k][1] for k in beats[n]['queued'] if k in self.p.assigned)
            waiting=[t for batch in (ready,queued) for t in batch
                     if not t.get('price_deferred') and t['memory']<=self.closing.capacity]
            rec.update(min_wait_bytes=min((t['memory'] for t in waiting),default=None),
                       short_wait=any(map(backfill_size,waiting)))
        self.intervals(groups,nodes,beats,now)
        self.p.receipts=recent=[t for t in self.p.receipts if t>=now-14400]
        current=sum(t>=now-7200 for t in recent)
        value=dict(time=now,nodes=nodes,groups=groups,requests=self.handled,
                   accepted=status['accepted'],last2=current,previous2=len(recent)-current,
                   repeated=[k for k,n in self.p.failure_counts.items() if n>=2 and k in pending][:8],
                   duplicate=list(running.intersection(k for b in beats.values() if b for k in b['queued']))[:8],
                   issues=status['issues'],errors=status['closing_errors'],precision=status['precision'],
                   extra=next((b.get('backfill')for b in beats.values() if b),None))
        if len(json.dumps(value).encode())>98000:
            value['requests']=dict(list(self.handled.items())[-25:])
            if len(json.dumps(value).encode())>98000:
                value['requests']={'error':'request list too large'}
        replace(self.p.root/'monitor.json',value)
