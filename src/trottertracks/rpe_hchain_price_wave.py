"""Price revisions at an exploratory wave boundary, outside the allocation lock."""
from collections import Counter, defaultdict
from pathlib import Path
import json

from . import price_model_validation as linear
from .rpe_price_ledger import revision_rank, PriceLedger, price_record
from .rpe_price_policy import PricePolicy, cost_interval, fraction

PASS = 'MODEL_BOUND_MEETS_ADOPTED_THRESHOLD'


class ShadowGuard:
    # An optional observation stream may fail; the ordinary search may not.
    def __init__(self, run, enabled):
        self.enabled = enabled
        run = Path(run)
        root = run.parents[2] if (run.parent.name=='parts' and run.parents[1].name=='independent-search') else run
        self.path = root/'SHADOW_DISABLED.json'
        self.failure = None
        self.refresh()

    def refresh(self):
        if not self.enabled or self.failure is not None:
            return
        try:
            self.failure = json.loads(self.path.read_bytes())
        except FileNotFoundError:
            pass
        except (OSError, ValueError):
            self.failure = dict(stage='restore', reason='Unreadable SHADOW disable record')

    def call(self, stage, action):
        if not self.enabled:
            return action()  # APPLY errors retain their original behavior.
        self.refresh()
        if self.failure is not None:
            return None
        try:
            return action()
        except Exception as exc:
            self.failure = dict(stage=stage, reason=f'{type(exc).__name__}: {exc}')
            from .rpe_q3_worker import atomic
            try:
                atomic(self.path, self.failure, publish_once=True)
            except OSError:
                pass
            try:
                print(json.dumps(dict(event='HCHAIN_SHADOW_DISABLED', **self.failure)), flush=True)
            except OSError:
                pass
            return None


def shot_weights(case, allocation):
    for cell, nx, ny in zip(case['rounds'], allocation['N_X'], allocation['N_Y'], strict=True):
        yield (cell['id'], 'X'), nx
        yield (cell['id'], 'Y'), ny


def decide_price_groups(cases, outcomes, current, *, cohort=None):
    """Select P2 groups using only certified competitor ceilings in the same cohort."""
    intervals = {k: (r['lo'], r['hi']) for k,r in current.items()}
    best, allocations = {}, []
    for row in outcomes:
        cid = row['configuration_id']
        case = cases.get(cid)
        if case is None:
            continue
        group = cohort(case) if cohort else f"{case['method']}/{case['M']}"
        for a in row.get('allocations', ()):
            if a['status'] != PASS:
                continue
            weights = list(shot_weights(case,a))
            lo, hi = cost_interval(weights, intervals)
            allocations.append((cid, group, lo, weights))
            if hi is not None:
                best[group] = min(best.get(group, hi), hi)
    scheduled, affected, irrelevant = defaultdict(set), set(), set()
    for cid, group, lower, weights in allocations:
        if group in best and lower > best[group]:
            irrelevant.add(cid)
            continue
        for cell, hits in zip(cases[cid]['rounds'], zip(weights[::2], weights[1::2]), strict=True):
            if not any(shots and (key not in current or current[key]['stage']=='P1'
                                  or (current[key]['state']=='UNRESOLVED' and current[key]['stage']!='P2')) for key,shots in hits):
                continue
            key = (cell['formula'], cell['prefix'], cell['K'], str(fraction(cell['actual_step'])))
            scheduled[key].add(cid)
            affected.add(cid)
    priority = sorted(scheduled, key=lambda key: (-len(scheduled[key]), key))
    return dict(groups=[dict(group=list(key), candidates=sorted(scheduled[key])) for key in priority],
                candidates=sorted(affected), irrelevant=sorted(irrelevant-affected),
                ceilings={k: str(v) for k,v in best.items()})


class RevisionWave:
    def __init__(self, plan, run):
        self.policy = PricePolicy(**plan['price_policy'])
        self.mode = self.policy.revision_mode
        self.run = Path(run)
        self.ledger = PriceLedger(self.run)
        self.direct_evidence = {} if self.mode=='SHADOW' else None
        self.current = self.ledger.current(self.mode,self.policy.sha256, direct_evidence=self.direct_evidence)
        self.decision_hashes = {e['path']:e['sha256'] for row in self.current.values()
                                if row['stage']=='P2' for e in row['evidence']} if self.mode=='SHADOW' else None
        self.seen = set()
        self.registered = {}
        self.cases = {}
        self.measurements = {}
        self.summary = {}

    def record(self, records):
        if not records:
            return
        records = [dict(row,root_policy=self.policy.sha256) for row in records]
        if self.ledger.append(records):
            self.current = self.ledger.current(self.mode, self.policy.sha256, direct_evidence=self.direct_evidence)
            if self.decision_hashes is not None:
                self.decision_hashes.update((e['path'],e['sha256']) for row in records
                                            if row['stage']=='P2' for e in row['evidence'])

    def register(self, provider, plan, cases, rows, *, all_methods=False):
        additions, seen, receipts = [], set(), {}
        for case in cases:
            if case['method']!='PR_DF' and not all_methods:
                continue
            cid = case['id']
            self.cases[cid] = case
            axes = rows[cid].get('price_axes')
            if not axes or self.registered.get(cid) is axes:
                continue
            for a in axes:
                cell = case['rounds'][a['m']]
                evidence = a['price_evidence']
                direct = a['kind']=='DIRECT_COMPILED_RZ'
                evidence = evidence if isinstance(evidence,list) else [evidence]
                key = cell['id'], a['axis'], tuple(e['sha256'] for e in evidence)
                if key in self.seen or key in seen:
                    continue
                policy = self.policy.for_cell(cell)
                if direct:
                    if self.direct_evidence is not None and key in self.direct_evidence:
                        if fraction(self.direct_evidence[key]) != fraction(a['unit_price_RZ']):
                            raise ValueError('Direct receipt mean differs from saved registration')
                        seen.add(key)
                        continue
                    samples = []
                    for i,e in enumerate(evidence):
                        receipt_key = cell['id'], i, e['sha256']
                        if receipt_key not in receipts:
                            path = self.run/'prices'/f"{cell['id']}-{i}.json"
                            if provider.sha(path)!=e['sha256']:
                                raise ValueError('Changed direct receipt')
                            receipts[receipt_key] = provider.receipt_counts(plan,cell,path,i)
                        samples.append(receipts[receipt_key][a['axis']])
                    row = price_record(cell,a['axis'],'P4',policy,evidence,samples=samples,location='registered')
                    if fraction(row['point'])!=fraction(a['unit_price_RZ']):
                        raise ValueError('Direct receipt mean differs from registration')
                else:
                    row = price_record(cell,a['axis'],'P1',policy,evidence,point=a['unit_price_RZ'])
                old = self.current.get((cell['id'], a['axis']))
                if (old is None or revision_rank(old) < revision_rank(row)
                        or (revision_rank(old) == revision_rank(row)
                            and old['stage'] != 'P4')):
                    additions.append(row)
                seen.add(key)
        self.record(additions)
        self.seen.update(seen)
        self.registered.update({c['id']:rows[c['id']].get('price_axes') for c in cases if c['method']=='PR_DF' or all_methods})

    def accept(self, provider, proof, cells):
        decision = Path(proof['path'])
        if provider.sha(decision)!=proof['sha256']:
            raise ValueError('Changed P2 decision')
        frozen = provider.read(decision)
        path = decision.with_name('forecast.json')
        if frozen['status']!='VALIDATED' or provider.sha(path)!=frozen['prediction_sha256']:
            raise ValueError('Unverified P2 forecast')
        forecast = provider.read(path)
        max_q = max(check['cell']['q'] for check in forecast['checks'])
        records = []
        for cell in cells:
            policy = self.policy.for_cell(cell)
            for ax in ('X','Y'):
                model = forecast['models'][ax]
                lo,hi = model['design_source']['R_endpoints']
                if not lo<=cell['R_outer']<=hi or provider.group_key(cell)!=provider.group_key(forecast['checks'][-1]['cell']):
                    continue
                if (policy.decision_form == 'INTERVAL_WELCH90_HOLD_V1'
                        and (cell.get('system') != 'H2' or cell['q'] > max_q)):
                    continue
                point = linear.predict(model,provider.features(cell))
                if point > 0:
                    records.append(price_record(cell,ax,'P2',policy,[dict(path=str(decision),sha256=proof['sha256'])],
                                                point=point,validated_q=max_q))
        self.record(records)

    def prioritize(self, outcomes):
        selected = decide_price_groups({cid:c for cid,c in self.cases.items() if c['method']=='PR_DF'},outcomes,self.current)
        self.summary = dict(policy_sha256=self.policy.sha256, mode=self.mode,
                            stages=dict(Counter(r['stage'] for r in self.current.values())),
                            states=dict(Counter(r['state'] for r in self.current.values())),
                            unresolved_candidates=len(selected['candidates']),
                            groups=[dict(group=g['group'], candidates=len(g['candidates'])) for g in selected['groups']],
                            ceilings=selected['ceilings'], measurements=list(self.measurements.values()))
        return selected

    def decision_rows(self, outcomes):
        """Revise κ point costs on a copy; Q3 request inputs retain their original identity."""
        return decision_rows(outcomes,self.cases,self.current)

    def campaign(self, provider, plan, design, worker, cells):
        """Resume immutable endpoint and child fits, requesting one frozen cohort at a time."""
        from .rpe_hchain_adaptive_price import refined_domains
        from .rpe_hchain_matched_price import domain_progress
        policy = self.policy.for_cell(design['holdout'])
        stack = [(design, [])]
        final = []
        while stack:
            active, trace = stack.pop()
            state, work = domain_progress(provider, plan, self.run, active, saved_decisions=self.decision_hashes)
            if work:
                return dict(state, refinement=trace), work
            if state['status']=='VALIDATED':
                self.accept(provider,state,cells)
                final.append(state)
                continue
            if state['status']=='FAIL':
                frozen = provider.read(Path(state['path']))
                failed = next(c['cell'] for c in frozen['checks'] if any(a['grade']=='FAIL' for a in c['axes'].values()))
                cell = next(c for cohort in active['domain_checks'] for c in cohort if c['id']==failed)
                children = refined_domains(active,cell,worker,policy)
                if children:
                    for child in reversed(children):
                        stack.append((child,[*trace, [failed,child['campaign_id']]]))
                    continue
            reason = 'PRECISION_LIMIT' if state['status']=='HOLD' else state['status']
            final.append(dict(state, escalation=reason))
        if len(final)==1 and 'escalation' not in final[0]:
            return final[0], []
        held = [s for s in final if 'escalation' in s]
        return dict(status='PRICE_POLICY_ESCALATION' if held else 'VALIDATED_SUBDOMAINS',
                    reasons=[s['escalation'] for s in held], decisions=[s.get('path') for s in final]), []


def decision_rows(outcomes,cases,current):
    from .rpe_hchain_decision_replay import replay_grid
    revised = []
    for row in outcomes:
        case = cases.get(row['configuration_id'])
        if case is None:
            revised.append(row)
            continue
        units = []
        for cell in case['rounds']:
            for ax in ('X','Y'):
                key = cell['id'], ax
                record = current.get(key)
                point = record['point'] if record and record['stage']!='P1' else None
                units.append((key, None if point is None else fraction(point)))
        if 'allocations' not in row:
            # A live settle notification contains only its old scalar price. Wait for
            # the wave's shot vector before letting that notice advance a κ family.
            if row.get('best') is None:
                revised.append(row)
            else:
                revised.append(dict(row,best=None,minimum_status='MSE_PASS_COST_UNAVAILABLE',
                                    price_decision_status='UNRESOLVED'))
            continue
        new, _, _ = replay_grid(row,units)
        new['price_decision_status'] = 'PROVISIONAL' if new['best'] else 'UNRESOLVED'
        revised.append(new)
    return revised


def replay_price_evidence(snapshot, prices, directory):
    """Rebuild the SHADOW ledger and compute (method, M) intervals for accepted allocations."""
    policy = PricePolicy(**prices['policy'])
    if policy.revision_mode != 'SHADOW':
        raise ValueError('Offline evidence must use SHADOW revisions')
    cells = prices['cells']
    cases = {cid:dict(case,rounds=[cells[pid] for pid in case['rounds']])
             for cid,case in prices['physical_cases'].items()}
    ledger = PriceLedger(directory)
    try:
        records = prices['records'] + prices.get('supplement',[])
        for r in records:
            expected = policy.for_cell(cells[r['physical_id']])
            if r['mode']!='SHADOW' or r['policy']!=expected.sha256:
                raise ValueError('Offline evidence has a different policy')
            if r['stage']=='P1' and (fraction(r['lo'])!=0 or r['hi'] is not None):
                raise ValueError('P1 cannot supply either cost bound')
        ledger.append(records)
        selected = ledger.current('SHADOW')
    finally:
        ledger.close()
    from .rpe_hchain_decision_replay import comparison_rows, replay_kappa_settings, wave_choices
    rule = replay_kappa_settings(snapshot)
    rows = comparison_rows(snapshot['rows'], rule['extra_ids'])
    for cid in rule['extra_ids']:
        cases.pop(cid, None)
    intervals = {k:(row['lo'],row['hi']) for k,row in selected.items()}
    feasible = {}
    for row in rows:
        cid=row['configuration_id']
        case=cases[cid]
        for a in row['allocations']:
            if a['status']!=PASS:
                continue
            weights=list(shot_weights(case,a))
            lo,hi=cost_interval(weights,intervals)
            entry=dict(M=case['M'],method=case['method'],lower=str(lo),upper=None if hi is None else str(hi),
                       N_X=a['N_X'],N_Y=a['N_Y'])
            feasible.setdefault(cid,[]).append(entry)
    priority=decide_price_groups(cases,rows,selected)
    projected = decision_rows(rows,cases,selected)
    history = wave_choices(snapshot['cases'], snapshot['waves'], snapshot['aliases'], projected,
                           **rule)
    return dict(feasible=feasible,price_groups=priority, kappa_history=history,
                stages=dict(Counter(r['stage'] for r in selected.values())),policy=policy.sha256)
