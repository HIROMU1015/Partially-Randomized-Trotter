"""One V2 refinement per unresolved grid head, using the independent check queue."""
from collections import Counter
from fractions import Fraction
from pathlib import Path

from .rpe_phase2_decision import allocation_id, digest, PASS, FAIL
from .rpe_phase2_risk import intersect
from .rpe_phase2_risk_v2 import VERSION
from .rpe_phase1_screening import TERMINAL, VERSION as SCREEN, check_action
from .rpe_scaled_shots import EPSILON
from .rpe_price_policy import fraction

LIMIT = Fraction(EPSILON)**2
FRONTIER = 8192
UPPER = 65536


def binding(run, plan, key, case, row, proof, target, frontier=FRONTIER):
    if frontier not in (FRONTIER, UPPER):
        raise ValueError('Unsupported precision stage')
    aid = allocation_id(row)
    cells = [min((x+1)*(y+1), 16384) for x,y in zip(row['N_X'], row['N_Y'], strict=True)]
    check = check_action(dict(row, allocation=aid), 'TERMINAL', terminal_version=TERMINAL)
    if (proof['allocation'] != aid or proof['request_id'] != check['id']
            or proof['evaluator'] != SCREEN or proof['terminal_version'] != TERMINAL
            or proof['source']['configuration_id'] != case['id']
            or not 0 <= fraction(proof['lower']) <= LIMIT):
        raise ValueError('Not a matching unresolved terminal check')
    return dict(run=str(run), plan=plan, job=key, allocation=aid,
                rounds=[x['id'] for x in case['rounds']], source=proof['source'],
                terminal=proof['request_id'], threshold=str(LIMIT), target=target,
                version=VERSION, frontier=frontier, pairs=cells[0]+frontier*sum(cells[1:]))


def verdict(bounds):
    lo, hi = intersect(bounds)
    return lo, hi, PASS if hi <= LIMIT else FAIL if lo > LIMIT else 'INCONCLUSIVE'


def execute(packet, view, output):
    """Restore the fixed Q3 view. Pilot results follow the same intersection and checks."""
    import rpe_hchain_q3 as q3
    import run_rpe_phase2_resolution as res
    from .rpe_method_optimizer import frac
    a, req, plan, case = (packet[k] for k in ('action','request','plan','case'))
    prior, proof = packet['outcome'], a.get('terminal')
    req['route']['view'] = str(view)
    name, rows, shots, h, target, source, identity = q3.request_inputs(req, expected_compiler=plan['compiler'])
    b = a['binding']
    if a.get('diagnostic'):
        from .rpe_hchain_diagnostic import diagnostic_resources
        workers, _ = diagnostic_resources(case)
        return diagnostic(packet, view, output, (name,rows,shots,source,workers,h,target), identity)
    frontier = b['frontier']
    expected = binding(b['run'], b['plan'], req['request_id'], case, req, proof, target, frontier)
    if (b != expected or a['id'] != digest(expected) or a['allocation'] != b['allocation']
            or a['evaluator'] != VERSION or prior['request_id'] != req['request_id']
            or req['configuration_id'] != case['id'] or req['method'] != case['method']
            or prior['status'] != 'INCONCLUSIVE' or prior['identity'] != identity
            or source != b['source'] or source['source_job'] != plan['owner']
            or target != plan['target'] or req['route']['binding'] != plan['binding']
            or [x['candidate'] for x in rows] != case['rounds']):
        raise ValueError('Mismatched precision inputs')
    lo, hi = map(frac, (prior['MSE_lower'], prior['MSE_upper']))
    if not 0 <= lo <= LIMIT < hi:
        raise ValueError('Not an inconclusive Q3 interval')
    previous = [(lo,hi), (fraction(proof['lower']),hi)]
    if frontier == UPPER:
        first = a['first']
        if (first['request_id'] != digest(binding(b['run'], b['plan'], b['job'], case, req, proof, target))
                or first['status'] != 'INCONCLUSIVE' or a.get('pilot')):
            raise ValueError('Missing first stage')
        previous.append((fraction(first['MSE_lower']), fraction(first['MSE_upper'])))
        if verdict(previous)[2] != 'INCONCLUSIVE':
            raise ValueError('Already decided')
    if a.get('pilot'):
        saved = res.read(Path(a['pilot'])/(b['allocation']+'.json.gz'))
        if saved['binding'] != expected:
            raise ValueError('Different pilot inputs')
        z = saved['result']
    else:
        with res.fixed(req) as (risk,total):
            z = res.v2((name,rows,shots,source,1,h,target), frontier=frontier, pairs=b['pairs'],
                       previous_bounds=previous, threshold=LIMIT, risk=risk, total=total, round_cells=16384)
    cert = z['certificate']
    if (z['version'] != VERSION or z['frontier'] != frontier or z['pairs'] > b['pairs']
            or cert['source'] != source or cert['horizon'] != len(rows)-1):
        raise ValueError('Different precision evaluator or signal')
    lower, upper, status = verdict([*previous, cert['raw_bounds']])
    if (lower,upper,status) != (fraction(z['MSE_lower']),fraction(z['MSE_upper']),z['status']):
        raise ValueError('Different precision intersection')
    # A certificate can contain hundreds of thousands of states. Keep the full
    # proof in the existing artifact store, outside the hot acceptance path.
    output.mkdir(parents=True, exist_ok=True)
    res.write(output/'MSE_PROOF.json.gz',dict(binding=b,result=z))
    return dict(request_id=a['id'], allocation=b['allocation'], evaluator=VERSION, precision=b,
                MSE_lower=z['MSE_lower'], MSE_upper=z['MSE_upper'], status=status,
                pilot=bool(a.get('pilot')))


def diagnostic(packet, view, output, job, identity):
    import rpe_hchain_q3 as q3
    import run_rpe_phase2_resolution as res
    from .rpe_method_optimizer import frac
    a, req, plan, case = (packet[k] for k in ('action','request','plan','case'))
    prior, b = packet['outcome'], a['binding']
    _, rows, shots, source, _, h,target = job
    original = dict(source,evaluator='RPE_FINITE_SUPPORT_MSE_V1',
                    q3_evaluation_policy='ADAPTIVE_BOUNDED_COUNT_SUPPORT_V2')
    if (a['id'] != digest(b) or b != diagnostic_binding(req['request_id'],req,case,original)
            or prior['request_id'] != b['job'] or prior['identity'] != identity
            or req['route']['binding'] != plan['binding'] or target != plan['target']
            or source['source_job'] != plan['owner'] or source['view_commit'] != q3.RISK_COMMIT
            or [r['candidate'] for r in rows] != case['rounds']):
        raise ValueError('Different diagnostic inputs')
    with res.fixed(req):
        result = q3.compute((*job[:3],dict(original,evaluator='RPE_COUNT_DP'),*job[4:]))
    output.mkdir(parents=True, exist_ok=True)
    res.write(output/'MSE_PROOF.json.gz',dict(binding=b,result=result))
    data = result.get('result',{}).get('moments',{})
    answer = dict(request_id=a['id'],allocation=b['allocation'],diagnostic=b)
    if not data:
        return dict(answer,reason='missing diagnostic moments')
    try:
        intersect([(frac(x['MSE_lower']),frac(x['MSE_upper'])) for x in (prior,result)])
    except ValueError:
        return dict(answer,reason='disjoint diagnostic MSE')
    return dict(answer,moments={k:data[k] for k in ('mean_energy','bias','variance')})


def diagnostic_binding(key, row, case, source):
    return dict(job=key,allocation=allocation_id(row),source=source,mode='fixed_q3_moments',
                rounds=[x['id'] for x in case['rounds']])


def upper_estimate(samples):
    import math, statistics
    if len(samples) < 10:
        return 10*2**30, 14400
    return (math.ceil(1.25*max(m for m,t in samples)),
            math.ceil(statistics.median(t for m,t in samples[:10])))


class Precision:
    def __init__(self, loop, config):
        self.loop, self.config = loop, config
        self.done, self.overrides, self.heads, self.cached = {}, {}, {}, {}
        self.holds = {}
        self.first, self.upper_done, self.upper_cache = {}, {}, {}
        self.upper_samples = []
        self.upper_targets = []
        self.refined = set()
        self.available = False
        self.counts = Counter()
        self.initial = True
        self.returned = set()
        self.seconds = 0.

    def action(self, key, proof, upper=False):
        l = self.loop
        row = l.answers.rows[key]
        cid = row['configuration_id']
        case = l.cases[cid]
        if row['outcome_status'] != 'INCONCLUSIVE' or case['method'] != row['kind']:
            raise ValueError('Different original Q3')
        b = binding(l.root, l.planner.run['fixed_plan_sha256'], key, case, row, proof, l.plan['target'])
        if upper:
            b = binding(l.root, l.planner.run['fixed_plan_sha256'], key, case, row, proof, l.plan['target'], UPPER)
            return dict(kind='MSE', evaluator=VERSION, id=digest(b), allocation=b['allocation'],
                        configuration_id=cid, terminal=proof, binding=b, first=self.first[key])
        return dict(kind='MSE', evaluator=VERSION, id=digest(b), allocation=b['allocation'],
                    configuration_id=cid, terminal=proof, binding=b,
                    pilot=self.config['pilot'] if b['allocation'] in self.config['allocations'] else None)

    def accept(self, d, *, restored=False):
        l = self.loop
        b = d['precision']
        key, aid = b['job'], b['allocation']
        proof = l.terminal_allfail.proofs[aid]
        upper_step = b['frontier'] == UPPER
        action = self.action(key, proof, upper_step) if upper_step else self.action(key, proof)
        if (d['evaluator'] != VERSION or d['request_id'] != action['id']
                or d['allocation'] != aid or b != action['binding']):
            raise ValueError('Mismatched precision receipt')
        if not restored:
            from .rpe_method_optimizer import frac
            from .rpe_minimal_store import interval
            lo = frac(interval(l.answers.rows[key])[0])
            hi = l.upper(key)
            lower, upper = fraction(d['MSE_lower']), fraction(d['MSE_upper'])
            if verdict([(max(lo,fraction(proof['lower'])),hi),(lower,upper)]) != (lower,upper,d['status']):
                raise ValueError('Inconsistent precision receipt')
        if upper_step:
            if key in self.upper_done:
                return
            first = self.first[key]
            if (first['status'] != 'INCONCLUSIVE' or
                    verdict([(first['MSE_lower'],first['MSE_upper']),(d['MSE_lower'],d['MSE_upper'])])
                    != (fraction(d['MSE_lower']),fraction(d['MSE_upper']),d['status'])):
                raise ValueError('Upper stage not nested')
            self.upper_done[key] = d['status']
        elif key in self.done:
            return
        if d['status'] not in (PASS, FAIL, 'INCONCLUSIVE'):
            raise ValueError('Invalid V2 status')
        self.done[key] = d['status']
        if d['status'] != 'INCONCLUSIVE':
            self.refined.add(aid)
        if not upper_step:
            self.first[key] = d
            self.counts[d['status']] += 1
        self.counts['pilot'] += int(d['pilot'])
        cid = action['configuration_id']
        self.heads.pop(cid, None)
        self.cached.pop(key, None)
        if d['status'] in (PASS,FAIL):
            self.overrides[key] = d['status']
            l.answers.dirty.add((l.cases[cid]['method'],cid))
            if d['status'] == PASS and cid in l.samer.active and cid not in l.state['prices']:
                self.returned.add(cid)
            l.samer.reprice = True

    def head(self, cid, row):
        self.heads.pop(cid, None)
        if row.get('execution_hold') or row.get('technical_recovery_only'):
            return
        for a in sorted(row.get('allocations',()),key=lambda a:(
                a.get('smallest_grid_k') is None,a.get('smallest_grid_k'))):
            if a['status'] == PASS:
                return
            if a['status'] != 'INCONCLUSIVE':
                continue
            if a.get('conflicting_results') or a.get('smallest_grid_k') is None:
                return
            aid = allocation_id(dict(a,configuration_id=cid))
            proof = self.loop.terminal_allfail.proofs.get(aid)
            if not proof or a['job'] in self.done:
                return
            if fraction(proof['lower']) > LIMIT:
                if a['job'] not in self.loop.terminal_bounds:
                    return
                continue
            self.heads[cid] = a, proof
            return

    def refresh(self, changed, additions):
        l = self.loop
        rows = l.search.allocations
        ids = set(rows) if self.initial else {k for m,k in changed if not m.startswith('PREPARATION:')}
        ids.update(d['source']['configuration_id'] for d in additions if 'terminal_version' in d)
        for cid in ids:
            try:
                self.head(cid, rows.get(cid,{}))
            except (KeyError, ValueError, TypeError, ArithmeticError) as e:
                self.holds[cid] = str(e)
        self.initial = False

    def ordered(self):
        from .rpe_minimal_screen import comparison_group
        from .rpe_hchain_mapper import family_key
        l = self.loop
        best, families = {}, set()
        for (_,cid), win in l.search.results.items():
            if win:
                case = l.cases[cid]
                group = comparison_group(case)
                best[group] = min(best.get(group,win['cost']),win['cost'])
                if case['method']=='PR_DF':
                    families.add(family_key(case))
        screen = l.search.price_screen
        todo = []
        for cid,(a,proof) in self.heads.items():
            if cid in getattr(l,'reference_ids',()) or cid in l.all_failed or a['job'] in self.holds:
                continue
            case = l.cases[cid]
            group = comparison_group(case)
            pr = case['method']=='PR_DF'
            family = family_key(case) if pr else None
            rounds = [x['id'] for x in case['rounds']]
            cost = a.get('cost')
            near = cost is not None and group in best and cost*100 <= best[group]*105
            if screen and group in screen.leaders:
                evidence = [(screen.intervals.get((pid,axis)),n)
                            for pid,x,y in zip(rounds,a['N_X'],a['N_Y'],strict=True)
                            for axis,n in (('X',x),('Y',y))]
                near = (any(rec for rec,n in evidence)
                        and sum(rec[0]*n for rec,n in evidence if rec) < screen.leaders[group][0])
            if proof['allocation'] in self.config['allocations']:
                band = -1  # Restore existing evidence before spending CPU on more heads.
            elif near:
                band = 0
            elif group not in best and pr:
                band = 1
            else:
                band = 2 if pr else 3
            gaps = sum(len(l.samer.missing.get(pid,())) for pid in rounds)
            todo.append(((band, family not in families,cost is None,cost or 0,gaps,cid), a,proof,rounds))
        used, deferred = set(), []
        for rank,a,proof,rounds in sorted(todo):
            item = a['job'], proof
            if rank[0] == 1:
                if used.intersection(rounds):
                    deferred.append(item)
                    continue
                used.update(rounds)
            elif rank[0]>1 and deferred:
                yield from deferred
                deferred.clear()
            yield item
        yield from deferred

    def restore(self):
        l = self.loop
        l.terminal_allfail.proofs.update((d['allocation'],d) for d in l.state['decisions']
                                         if 'terminal_version' in d)
        for d in l.state['decisions']:
            if 'precision' in d:
                try:
                    self.accept(d, restored=True)
                except (ValueError,KeyError,TypeError,ArithmeticError) as e:
                    self.holds[d.get('allocation')] = str(e)

    def offer_upper(self, slots, offered):
        l = self.loop
        limit = l.planner.ops.get('upper_memory',0)
        if not limit:
            return
        memory,seconds = upper_estimate(self.upper_samples)
        tasks = [t for n,t in l.planner.assigned.values() if t.get('upper_stage') and t['key'] not in l.answers.rows]
        used = sum(t['memory'] for t in tasks)
        assigned = {t['dependencies'][0] for t in tasks}
        available = max(0,10-len(self.upper_samples)-len(tasks)) if len(self.upper_samples)<10 else slots
        for rank,key in enumerate(self.upper_targets):
            if key in self.upper_done or key in self.holds:
                continue
            if key in assigned:
                for task in tasks:
                    if task['dependencies'][0]==key:
                        l.answers.pending.setdefault(task['key'],task.copy())
                        offered.add(task['key'])
                continue
            if len(offered)>=slots or available<=0 or used+memory>limit:
                continue
            try:
                proof = l.terminal_allfail.proofs[self.first[key]['allocation']]
                task = self.upper_cache.get(key)
                if task not in l.answers.pending:
                    task = self.upper_cache[key] = l.decision(self.action(key,proof,True), key, rank)
                if task in l.answers.rows or l.planner.exhausted(task):
                    self.holds[key] = 'Upper stage unavailable'
                    continue
                l.answers.pending[task].update(priority=[0,3,1,rank],upper_stage=True,memory=memory,seconds=seconds)
                offered.add(task)
                available -= 1
                used += memory
            except (ValueError,KeyError,TypeError,OSError,ArithmeticError) as e:
                self.holds[key] = str(e)

    def offer(self, slots, offered):
        l = self.loop
        if len(offered) >= slots:
            return
        for rank,(key,proof) in enumerate(self.ordered()):
            try:
                if key not in self.cached:
                    self.cached[key] = l.decision(self.action(key,proof), key, rank)
                task = self.cached[key]
                if task in l.answers.rows or l.planner.exhausted(task):
                    self.holds[key] = 'No usable precision decision'
                    continue
                if task not in l.answers.pending:
                    del self.cached[key]
                    task = self.cached[key] = l.decision(self.action(key,proof), key, rank)
                l.answers.pending[task]['priority'] = [0,3,0,rank] if self.config.get('closing') else [2,rank]
                offered.add(task)
                if len(offered) >= slots:
                    return
            except (ValueError,KeyError,TypeError,OSError,ArithmeticError) as e:
                self.holds[key] = str(e)

    def report(self):
        return dict(upper_results=dict(Counter(self.upper_done.values())),upper_target=len(self.upper_targets),
                    upper_sample=len(self.upper_samples),upper_estimate=upper_estimate(self.upper_samples),heads=len(self.heads),accepted=len(self.done),
                    passed=self.counts[PASS],failed=self.counts[FAIL],undecided=self.counts['INCONCLUSIVE'],
                    pilot=self.counts['pilot'],holds=len(self.holds),price_returns=len(self.returned),
                    seconds=round(self.seconds,6))
