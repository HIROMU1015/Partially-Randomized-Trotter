"""Persist planned work and decisions between determination waves."""
import json
from pathlib import Path
import sqlite3

from .rpe_hchain_determination import digest
from .rpe_phase2_decision import decide, freeze, policy_for, allocation_id, boundary_return


class DecisionWave:
    def __init__(self,directory,price_policy,options):
        self.policy = policy_for(price_policy,options)
        self.directory = Path(directory)
        self.policy_id = freeze(directory,self.policy)
        with self.connection() as db:
            db.execute('CREATE TABLE IF NOT EXISTS decisions (seq INTEGER PRIMARY KEY, cohort TEXT, version TEXT, payload TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS work (id TEXT PRIMARY KEY, cohort TEXT, allocation TEXT, status TEXT, job TEXT, request TEXT, result TEXT)')

    def connection(self):
        name = ('PHASE2_DECISIONS.'+self.policy_id+'.sqlite3'
                if self.policy['mode']=='SHADOW' else 'PHASE2_DECISIONS.sqlite3')
        return sqlite3.connect(self.directory/name, timeout=getattr(self, 'busy_timeout', 30))

    def accept(self, request_id, receipt):
        """Record the worker's checked result; science inputs belong to the fixed request."""
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            record=db.execute('SELECT request,status,result FROM work WHERE id=?',(request_id,)).fetchone()
            if not record or receipt.get('request_id')!=request_id:
                raise ValueError('Unknown determination request')
            request=json.loads(record[0])
            if receipt.get('evaluator')!=self.policy['evaluator'] or receipt.get('allocation')!=request['allocation']:
                raise ValueError('Determination result belongs to another allocation or evaluator')
            if request['kind']=='MSE':
                if receipt.get('frontier')!=request['frontier'] or receipt.get('phase1_bounds') is None:
                    raise ValueError('Missing original interval or incorrect precision')
                from .rpe_phase2_risk import intersect
                intersect([receipt['phase1_bounds'],(receipt['MSE_lower'],receipt['MSE_upper'])])
            if request['kind']=='STRICT_CLOSURE':
                evidence = receipt['rounds']
                if set(evidence)!=set(request['rounds']) or any(evidence[m].get('physical_id')!=pid
                        for m,pid in zip(request['rounds'],request['physical_rounds'],strict=True)):
                    raise ValueError('Missing or mismatched strict closure rounds')
                from .rpe_df_closure_screening import recorded_closure
                statuses=[recorded_closure(e)['status'] for e in evidence.values()]
                if 'UNMEASURED' in statuses:
                    raise ValueError('Missing independently measured closure')
                receipt=dict(receipt,closure_status='PASS' if all(s=='WITHIN_STRICT_TOLERANCE' for s in statuses) else 'FAIL')
            payload=json.dumps(receipt,sort_keys=True)
            if record[1]=='ACCEPTED' and record[2]!=payload:
                raise ValueError('Conflicting accepted determination result')
            if record[1]=='CANCELLED':
                raise ValueError('Cancelled determination work')
            db.execute("UPDATE work SET status='ACCEPTED',result=? WHERE id=?",(payload,request_id))

    def plan(self, groups, cases, current, *, estimates=None, threshold=None, geometry=None, inputs=None):
        from .rpe_hchain_determination import wave_price_inputs
        if inputs is None:
            inputs = wave_price_inputs(current, self.policy.get('minimum_direct_paths', 0))
        decisions={}
        with self.connection() as db:
            accepted=db.execute("SELECT result,request FROM work WHERE status='ACCEPTED'").fetchall()
        results={}
        for payload,packet in accepted:
            r,req=json.loads(payload),json.loads(packet)
            entry=results.setdefault(req['allocation'],{})
            if req['kind']=='MSE':
                entry.setdefault('mse',[]).append(r)
                if entry.setdefault('phase1_bounds',r['phase1_bounds'])!=r['phase1_bounds']:
                    raise ValueError('Original Q3 bounds changed')
            elif req['kind']=='STRICT_CLOSURE':
                entry['closure_status']=r['closure_status']
        for entry in results.values():
            entry.get('mse',[]).sort(key=lambda r:r['frontier'])
        for cohort, group in groups.items():
            decision=decide(group,cases,current,self.policy,results=results,threshold=threshold,estimates=estimates,inputs=inputs)
            if decision['state']=='DETERMINED_MINIMUM' and geometry:
                row=decision['incumbent']
                if row['configuration_id'] in geometry:
                    decision['phase1_return']=boundary_return(row,**geometry[row['configuration_id']])
            decisions[cohort]=decision
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            for cohort,decision in decisions.items():
                rid=digest(decision)
                prev=db.execute('SELECT version FROM decisions WHERE cohort=? ORDER BY seq DESC LIMIT 1',(cohort,)).fetchone()
                if prev!=(rid,):
                    db.execute('INSERT INTO decisions(cohort,version,payload) VALUES(?,?,?)',
                               (cohort,rid,json.dumps(decision,separators=(',',':'))))
                action=decision['next']
                if action:
                    db.execute("INSERT OR IGNORE INTO work(id,cohort,allocation,status,request) VALUES(?,?,?,'PLANNED',?)",
                               (action['id'],cohort,action['allocation'],json.dumps(action,sort_keys=True)))
                excluded = set(decision['failed']+decision['eliminated_by_bound'])
                excluded.update(allocation_id(r) for r in groups[cohort]['dominated_inconclusive'])
                for ident in excluded:
                    db.execute("UPDATE work SET status='CANCELLED' WHERE cohort=? AND allocation=? AND status='PLANNED'",
                               (cohort,ident))
        return decisions

    def dispatch(self, decisions, slots, phase1_ready, *, submit, cancel):
        """Use an idempotent backend with the scientific request ID; cancel only queued owned jobs."""
        from .rpe_phase2_decision import capacity
        if self.policy['mode']!='APPLY':
            return []
        selected=[]
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            for cohort,decision in decisions.items():
                eliminated=set(decision['failed']+decision['eliminated_by_bound']+decision['dominated_inconclusive'])
                for rid,ident,job in db.execute("SELECT id,allocation,job FROM work WHERE cohort=? AND status='SUBMITTED'",
                                                (cohort,)).fetchall():
                    if ident in eliminated and cancel(job,reason='ELIMINATED_BY_BOUND'):
                        db.execute("UPDATE work SET status='CANCELLED' WHERE id=?",(rid,))
            running,=db.execute("SELECT count(*) FROM work WHERE status='SUBMITTED'").fetchone()
            free=max(0,capacity(slots,phase1_ready,self.policy)-running)
            for cohort,decision in sorted(decisions.items()):
                a=decision['next']
                if not a or free==0:
                    continue
                rid=a['id']
                row=db.execute('SELECT status FROM work WHERE id=?',(rid,)).fetchone()
                if row is None or row[0] not in ('PLANNED','CANCELLED'):
                    continue
                job=submit(rid,a)
                if not job:
                    continue
                db.execute("UPDATE work SET status='SUBMITTED',job=? WHERE id=?",(job,rid))
                selected.append(job)
                free-=1
        return selected
