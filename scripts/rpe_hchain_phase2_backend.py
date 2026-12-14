"""Translate wave actions to the independent run's existing reservation and artifact store."""
import base64
import hashlib
import json
from pathlib import Path

from rpe_hchain_q3 import RISK_COMMIT
from trottertracks.rpe_hchain_preparation_validation import price_counts
from trottertracks.rpe_price_ledger import price_record
from trottertracks.rpe_price_policy import direct_interval, fraction
from trottertracks.rpe_phase2_decision import allocation_id


PINNED_RISK_FILES={
    'src/trottertracks/rpe_total_risk.py':'852bc11ce4f4ed3cea38eade561243781e1f732e925ba5326da026c063727001',
    'src/trottertracks/rpe_total_decoder.py':'59af06d2b7c669171db37e8c13e7392aa326d3f6f0d1fc0aa90c32ae14cb1dc2',
    'src/trottertracks/rpe_deterministic_risk.py':'af472d0fdcc0bf797a2815e7d9a6b789b15be9c0e9285a89105109565e160091',
}


def decision_packet(fixed, case, action, req, prior, previous):
    plan={k:v for k,v in fixed.items() if k not in ('cases','designs','adaptive_case_definitions')}
    plan.update(cases=[case],designs=[])
    if 'adaptive_kappa_mapper' in plan and case['method']=='PR_DF':
        plan['adaptive_cases']=[case]
    return dict(action=action, case=case, plan=plan, request=req, outcome=prior, prior_intervals=previous)


class Backend:
    worker = 'scripts/run_rpe_hchain_phase2_worker.py'
    budget = 'UNLIMITED'

    def validate_original(self, action, req, prior):
        pass

    def required_files(self, kind):
        return self.adapter_files

    def __init__(self, run, executor, settings, wave, revisions):
        self.run,self.executor,self.settings,self.wave,self.revisions=Path(run),executor,settings,wave,revisions
        self.inputs={}
        self.cases={}
        self.holds={}
        root=Path(__file__).resolve().parents[1]
        names=['scripts/run_rpe_hchain_phase2_worker.py','scripts/run_rpe_phase2_mse.py',
               'scripts/rpe_hchain_q3.py','scripts/run_rpe_hchain_preparation.py',
               'src/trottertracks/rpe_phase2_closure.py','src/trottertracks/rpe_phase2_risk.py',
               'src/trottertracks/rpe_large_shot_bounds.py','src/trottertracks/rpe_phase2_decision.py',
               'src/trottertracks/rpe_hchain_determination.py','src/trottertracks/rpe_price_policy.py']
        self.adapter_files={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in names}

    def update_inputs(self, plan, cases, rows):
        self.plan,self.cases=plan,cases
        for row in rows:
            cid=row['configuration_id']
            for a in row.get('allocations',()):
                if a.get('job') and a.get('status') in ('INCONCLUSIVE','MODEL_BOUND_MEETS_ADOPTED_THRESHOLD'):
                    self.inputs[allocation_id(dict(a,configuration_id=cid))]=a['job']

    def original_path(self, original, action):
        return self.run/original

    def serialize(self, packet):
        return json.dumps(packet,sort_keys=True,separators=(',',':')).encode()

    def submit(self, rid, action):
        if rid in self.holds:
            self.holds.pop(rid)
        kind=action['kind']
        if kind=='PRICE' and action['stage']=='P2':
            self.holds[rid]='WAITING_FOR_PHASE1_P2_CALIBRATION'
            return None
        original=self.inputs.get(action['allocation'])
        if not original:
            self.holds[rid]='WAITING_FOR_ORIGINAL_ALLOCATION'
            return None
        source=self.original_path(original, action)
        if not (source/'REQUEST.json').is_file() or not (source/'OUTCOME.json').is_file():
            self.holds[rid]='WAITING_FOR_ORIGINAL_Q3_FILES'
            return None
        req=json.loads((source/'REQUEST.json').read_bytes())
        from trottertracks.rpe_method_optimizer import _outcome_int
        prior=json.loads((source/'OUTCOME.json').read_bytes(), parse_int=_outcome_int)
        cid=action['configuration_id']
        if prior['request_id']!=req['request_id'] or allocation_id(req)!=action['allocation']:
            raise ValueError('Different historical Q3 allocation')
        self.validate_original(action, req, prior)
        route=req['route']
        if route.get('input_storage')=='HCHAIN_Q3_CAS_V1':
            for item in route['configurations'][cid].values():
                item['json']=self.executor.artifact_cache.read_verified_bytes(item['sha256']).decode()
            route.pop('input_storage')
        case=self.cases[cid]
        with self.wave.connection() as db:
            past=db.execute("SELECT result FROM work WHERE allocation=? AND status='ACCEPTED'",(action['allocation'],))
            previous=[(r['MSE_lower'],r['MSE_upper']) for r in map(lambda x: json.loads(x[0]),past) if 'MSE_lower' in r]
        packet=decision_packet(self.plan, case, action, req, prior, previous)
        plan=packet['plan']
        if kind=='PRICE':
            cell=next(c for c in case['rounds'] if c['id']==action['physical_id'])
            policy=self.revisions.policy.for_cell(cell)
            count=plan['scope']['price_paths'] if cell['method']=='PR' else 1
            if action['stage']=='P3':
                if policy.delta_P3 is None:
                    self.holds[rid]='WAITING_FOR_LOCAL_PRICE_DELTA'
                    return None
                count=min(policy.initial_paths,count)
            if count<2:
                self.holds[rid]='INSUFFICIENT_FIXED_PATHS'
                return None
            packet['indices']=[i for i in range(count) if not self.available_path(cell,i).is_file()]
        raw=self.serialize(packet)
        sha=hashlib.sha256(raw).hexdigest()
        self.executor.artifact_cache.put({sha:base64.b64encode(raw).decode()})
        request=self.preparation(plan, kind, sha)
        self.holds.pop(rid,None)
        return self.reserve(request)

    def preparation(self, plan, kind, sha):
        fixed=self.settings['provider_source']
        directory=(plan.get('provider_contract') or {}).get('provider_directory','scripts/h6_fixed_run')
        request=dict(method='HCHAIN', route=dict(kind='preparation'), original_contract=dict(
            scope_owner=plan['owner'],fixed_plan_sha256=self.settings['plan']['sha256'],phase2_policy=self.wave.policy_id),
            preparation=dict(stage='determination',provider='HCHAIN_DETERMINATION',source=fixed,
                required_adapter_files=self.required_files(kind),
                required_paths={'hchain_assets':self.settings['assets']},inputs={'PHASE2_PACKET.json':sha},
                outputs=['DECISION_RESULT.json'],required_views={'risk':dict(source=dict(commit=RISK_COMMIT,files=PINNED_RISK_FILES))},
                runtime_requirements=dict(packages=(plan.get('provider_contract') or {}).get('packages',
                                              {'qiskit':'1.3.0','numpy':'1.26.4'})),
                command=['@PYTHON@','-B','@TRANSPORT@/'+self.worker,
                         '@INPUTS@/PHASE2_PACKET.json','@SOURCE@/'+directory,'@PATH:hchain_assets@',
                         '@VIEW:risk@','@WORK@']))
        return request

    def reserve(self, request):
        return self.executor.submit_preparation(request,budget=self.budget,approved=True,contract=request['original_contract'])

    def path(self, cell, i):
        return self.run/'phase2'/'prices'/f"{cell['id']}-{i}.json"

    def available_path(self,cell,index):
        # The original registration stays immutable. Reuse its hash-bound path
        # when the fixed worker would otherwise repeat that exact compile.
        local=self.path(cell,index)
        if local.exists():
            return local
        original=self.run/'prices'/local.name
        if original.is_file():
            evidence=self.revisions.current.get((cell['id'],'X'),{}).get('evidence',())
            checksum=hashlib.sha256(original.read_bytes()).hexdigest()
            if any(e['sha256']==checksum for e in evidence):
                return original
        return local

    def collect_prices(self, job, action, receipt):
        if action['configuration_id'] not in self.cases:
            return False
        self.prices(action, receipt)
        return True

    def prices(self, action, receipt):
        cell=next(c for c in self.cases[action['configuration_id']]['rounds'] if c['id']==action['physical_id'])
        self.revisions.record(self.price_records(action, receipt, cell))

    def price_records(self, action, receipt, cell):
        policy=self.revisions.policy.for_cell(cell)
        location = receipt['location']
        if not isinstance(location, str) or not location.strip():
            raise ValueError('Missing determination price worker hostname')
        for item in receipt['receipts']:
            price_counts(self.plan,cell,item,item['index'])
        for item in receipt['receipts']:
            path=self.path(cell,item['index'])
            path.parent.mkdir(exist_ok=True,parents=True)
            if path.exists():
                if json.loads(path.read_bytes())!=item:
                    raise ValueError('Changed determination price path')
            else:
                from trottertracks.rpe_local0_search import write
                write(path,item)
        count=self.plan['scope']['price_paths']
        if action['stage']=='P3':
            count=min(policy.initial_paths,count)
        counts,evidence=[],[]
        for i in range(count):
            path=self.available_path(cell,i)
            data=path.read_bytes()
            counts.append(price_counts(self.plan,cell,json.loads(data),i))
            evidence.append(dict(path=str(path),sha256=hashlib.sha256(data).hexdigest()))
        records=[]
        for ax in 'XY':
            samples=[r[ax] for r in counts]
            if action['stage']=='P4':
                row=price_record(cell,ax,'P4',policy,evidence,samples=samples,location=location)
            else:
                original=self.revisions.current[cell['id'],ax]
                if original['stage'] in ('P3','P4'):
                    continue
                row=price_record(cell,ax,'P3',policy,[*original['evidence'],*evidence],
                                 point=original['point'],validated_q=cell['q'])
                _,(lo,hi),_=direct_interval(samples)
                if row['hi'] is None or hi is None or not fraction(row['lo'])<=lo<=hi<=fraction(row['hi']):
                    row.update(state='UNRESOLVED',lo='0',hi=None,point=None)
            records.append(row)
        return records

    def collect(self):
        changed=False
        with self.wave.connection() as db:
            jobs=db.execute("SELECT id,job,request FROM work WHERE status='SUBMITTED'").fetchall()
        for rid,job,serialized in jobs:
            changed |= self.collect_one(rid, job, serialized)
        return changed

    def collect_one(self, rid, job, serialized, **result_options):
        result=self.executor.preparation_result(job,wait=False,adopt=False,**result_options)
        if result is None:
            return False
        if result['status']!='PREPARATION_COMPLETE':
            self.holds[rid]=result['status']
            with self.wave.connection() as db:
                db.execute("UPDATE work SET status='TECHNICAL_HOLD' WHERE id=?",(rid,))
            return True
        checksum=result['artifacts']['DECISION_RESULT.json']
        receipt=json.loads(self.executor.artifact_cache.read_verified_bytes(checksum))
        a=json.loads(serialized)
        if receipt.get('request_id')!=rid or a['allocation']!=receipt.get('allocation'):
            raise ValueError('Wrong phase-two worker result')
        if a['kind']=='PRICE' and not self.collect_prices(job,a,receipt):
            return False
        self.accept(rid,job,a,receipt)
        return True

    def accept(self, rid, job, action, receipt):
        self.wave.accept(rid,receipt)
        self.executor.adopt_preparation(job)

    def cancel(self, job, *, reason):
        executor=self.executor
        with executor.state.cv:
            row=executor.store.row(job)
            if row is None:
                executor.discard_pending_preparation(job)
                return True
            if row['state']!='QUEUED' or row.get('attempt_id') is not None:
                return False
            note=dict(reason=reason)
            task=executor.state.tasks.get(job)
            if task is not None:
                executor._cancel(task,cancellation=note)
                cancelled=executor.store.row(job)['state']=='CANCELLED'
            else:
                cancelled=executor.store.cancel('PREPARATION:determination',job,cancellation=note)
            if cancelled:
                executor.discard_pending_preparation(job)
            return cancelled
