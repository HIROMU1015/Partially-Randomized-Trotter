"""Certify unresolved grid heads, refining only inconclusive first passes."""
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
FIRST = 2048


def binding(run, plan, key, case, row, proof, target, *, frontier=FRONTIER, previous=None):
    aid = allocation_id(row)
    cells = [min((x+1)*(y+1), 16384) for x,y in zip(row['N_X'], row['N_Y'], strict=True)]
    if proof is not None and (proof['allocation'] != aid
            or proof['request_id'] != check_action(dict(row, allocation=aid), 'TERMINAL',
                                                   terminal_version=TERMINAL)['id']
            or proof['evaluator'] != SCREEN or proof['terminal_version'] != TERMINAL
            or proof['source']['configuration_id'] != case['id']
            or not 0 <= fraction(proof['lower']) <= LIMIT):
        raise ValueError('Not a matching unresolved terminal check')
    if (frontier not in (FIRST, FRONTIER) or (previous and frontier != FRONTIER)
            or (proof is not None and (previous or frontier != FRONTIER))):
        raise ValueError('Invalid precision stage')
    return dict(run=str(run), plan=plan, job=key, allocation=aid,
                rounds=[x['id'] for x in case['rounds']],
                source=proof['source'] if proof else dict(configuration_id=case['id']),
                terminal=proof['request_id'] if proof else None, threshold=str(LIMIT), target=target,
                version=VERSION, frontier=frontier, pairs=cells[0]+frontier*sum(cells[1:]),
                **({'previous':previous} if previous else {}))


def verdict(bounds):
    lo, hi = intersect(bounds)
    return lo, hi, PASS if hi <= LIMIT else FAIL if lo > LIMIT else 'INCONCLUSIVE'


def original(packet):
    # Read the accepted files on the worker. No large interval or signal
    # packet is reconstructed in the planner's dispatch loop.
    import json
    from .rpe_minimal_import import scientific_key
    from .rpe_minimal_store import read
    b = packet['action']['binding']
    directory = Path(packet['original'])
    req = read(directory/'REQUEST.json')
    prior = json.loads((directory/'OUTCOME.json').read_bytes(), parse_int=str)
    if req['request_id'] != prior['request_id'] or scientific_key(req) != b['job']:
        raise ValueError('Different original Q3 job')
    identity = prior['identity']
    identity['M'] = int(identity['M'])
    identity['allocation'] = [{k:int(v) for k,v in a.items()} for a in identity['allocation']]
    req['request_id'] = prior['request_id'] = b['job']
    route = req['route']
    if route.get('input_storage') == 'HCHAIN_Q3_CAS_V1':
        del route['input_storage']
        for item in route['configurations'][req['configuration_id']].values():
            sha = item['sha256']
            try:
                item['json'] = (Path(packet['inputs'])/sha[:2]/sha).read_text()
            except FileNotFoundError:
                item['json'] = (Path(b.get('run') or packet['run'])/'results/inputs'/sha).read_text()
    return req, prior


def previous_interval(reference, expected, q3):
    """Use the accepted result adjacent to the immutable first certificate."""
    from .rpe_minimal_store import read
    cert = Path(reference['certificate'])
    d = read(cert.with_name('DECISION_RESULT.json'))
    if (cert.name != 'MSE_PROOF.json.gz' or d['precision'] != expected
            or d['request_id'] != reference['request_id'] or d['request_id'] != digest(expected)
            or d['status'] != 'INCONCLUSIVE' or d['pilot']):
        raise ValueError('Different first precision receipt')
    lo, hi = fraction(d['MSE_lower']), fraction(d['MSE_upper'])
    if verdict([q3,(lo,hi)]) != (lo,hi,'INCONCLUSIVE'):
        raise ValueError('Different first precision interval')
    return lo, hi


def execute(packet, view, output):
    """Restore the fixed Q3 view. Pilot results follow the same intersection and checks."""
    import rpe_hchain_q3 as q3
    import run_rpe_phase2_resolution as res
    from .rpe_method_optimizer import frac
    a, plan, case = (packet[k] for k in ('action','plan','case'))
    proof = a.get('terminal')
    if proof is None:
        if plan['binding']['system'] not in ('H6','H8'):
            raise ValueError('Expected a terminal check')
        req, prior = original(packet)
    else:
        req, prior = packet['request'], packet['outcome']
    req['route']['view'] = str(view)
    name, rows, shots, h, target, source, identity = q3.request_inputs(req, expected_compiler=plan['compiler'])
    b = a['binding']
    if a.get('diagnostic'):
        from .rpe_hchain_diagnostic import diagnostic_resources
        workers, _ = diagnostic_resources(case)
        return diagnostic(dict(packet,request=req,outcome=prior), view, output,
                          (name,rows,shots,source,workers,h,target), identity)
    args = b['run'], b['plan'], req['request_id'], case, req, proof, target
    expected = binding(*args, frontier=b['frontier'], previous=b.get('previous'))
    if (b != expected or a['id'] != digest(expected) or a['allocation'] != b['allocation']
            or a['evaluator'] != VERSION or prior['request_id'] != req['request_id']
            or req['configuration_id'] != case['id'] or req['method'] != case['method']
            or prior['status'] != 'INCONCLUSIVE' or prior['identity'] != identity
            or (proof is not None and source != b['source']) or source['source_job'] != plan['owner']
            or source['configuration_id'] != case['id']
            or target != plan['target'] or req['route']['binding'] != plan['binding']
            or [x['candidate'] for x in rows] != case['rounds']):
        raise ValueError('Mismatched precision inputs')
    lo, hi = map(frac, (prior['MSE_lower'], prior['MSE_upper']))
    if not 0 <= lo <= LIMIT < hi:
        raise ValueError('Not an inconclusive Q3 interval')
    previous = [(lo,hi)]
    if b.get('previous'):
        previous.append(previous_interval(b['previous'], binding(*args, frontier=FIRST), previous[0]))
    if proof is not None:
        previous.append((fraction(proof['lower']),hi))
    details = {}
    if a.get('pilot'):
        saved = res.read(Path(a['pilot'])/(b['allocation']+'.json.gz'))
        if saved['binding'] != expected:
            raise ValueError('Different pilot inputs')
        z = saved['result']
    else:
        # Import before fixed() temporarily swaps the package for the Q3 view.
        if proof is None:
            from .rpe_phase2_early_stop import compute
        with res.fixed(req) as (risk,total):
            job = (name,rows,shots,source,1,h,target)
            options = dict(frontier=b['frontier'], pairs=b['pairs'], previous_bounds=previous,
                           threshold=LIMIT, risk=risk, total=total, round_cells=16384)
            if proof is None:
                z, details = compute(job, **options)
            else:
                z = res.v2(job, **options)
    cert = z['certificate']
    if (z['version'] != VERSION or z['frontier'] != b['frontier'] or z['pairs'] > b['pairs']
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
                pilot=bool(a.get('pilot')), **details)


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


class Precision:
    def __init__(self, loop, config):
        self.loop, self.config = loop, config
        self.done, self.overrides, self.heads, self.cached = {}, {}, {}, {}
        self.holds = {}
        self.intermediate = {}
        self.refined = set()
        self.available = False
        self.counts = Counter()
        self.initial = True
        self.grid_only = bool(getattr(loop, 'stage1', None))
        self.bands = Counter()
        self.pilot_jobs = set()
        self.deferred = set()
        self.protected = set()
        self.returned = set()
        self.seconds = 0.

    def retry_of(self, source):
        # Only a named, failed first pass can be superseded. Keep both
        # immutable result paths, including when we replay the log.
        failed = self.config.get('retry_failed_v2', {}).get(source)
        if not failed or not self.grid_only:
            return None
        row = self.loop.answers.rows.get(failed, {})
        if (row.get('kind') == 'PREPARATION:determination'
                and row.get('outcome_status') == 'PREPARATION_FAILED'
                and row.get('failure_phase') == 'PROVIDER_RETURN'
                and row.get('precision') == source and not row.get('diagnostic')):
            return failed

    def initial_frontier(self):
        # A rollback changes only this return value. Prior receipts still refine.
        return FIRST

    def action(self, key, proof, *, frontier=None):
        l = self.loop
        row = l.answers.rows[key]
        cid = row['configuration_id']
        case = l.cases[cid]
        if row['outcome_status'] != 'INCONCLUSIVE' or case['method'] != row['kind']:
            raise ValueError('Different original Q3')
        prior = self.intermediate.get(key)
        pilot = allocation_id(row) in self.config['allocations']
        staged = self.grid_only and not pilot and not proof and l.planner.run.get('molecule') in ('H6','H8')
        if frontier is None:
            frontier = self.initial_frontier() if staged and not prior else FRONTIER
        if frontier == FIRST and not staged:
            raise ValueError('Not a regular precision job')
        b = binding(l.root, l.planner.run['fixed_plan_sha256'], key, case, row, proof, l.plan['target'],
                    frontier=frontier, previous=prior)
        return dict(kind='MSE', evaluator=VERSION, id=digest(b), allocation=b['allocation'],
                    configuration_id=cid, terminal=proof, binding=b,
                    pilot=self.config['pilot'] if pilot else None)

    def accept(self, d, *, restored=False):
        l = self.loop
        b = d['precision']
        key, aid = b['job'], b['allocation']
        proof = None if self.grid_only else l.terminal_allfail.proofs[aid]
        if key in self.done:
            return
        if key in self.intermediate and b['frontier'] == FIRST:
            if self.intermediate[key]['request_id'] != d['request_id']:
                raise ValueError('Different first precision request')
            return
        action = self.action(key, proof, frontier=b['frontier'])
        if (d['evaluator'] != VERSION or d['request_id'] != action['id']
                or d['allocation'] != aid or b != action['binding']):
            raise ValueError('Mismatched precision receipt')
        if not restored:
            from .rpe_method_optimizer import frac
            from .rpe_minimal_store import interval
            lo = frac(interval(l.answers.rows[key])[0])
            hi = l.upper(key)
            lower, upper = fraction(d['MSE_lower']), fraction(d['MSE_upper'])
            if proof is not None:
                lo = max(lo, fraction(proof['lower']))
            if verdict([(lo,hi),(lower,upper)]) != (lower,upper,d['status']):
                raise ValueError('Inconsistent precision receipt')
        if d['status'] not in (PASS, FAIL, 'INCONCLUSIVE'):
            raise ValueError('Invalid V2 status')
        if b['frontier'] == FIRST and d['status'] == 'INCONCLUSIVE':
            self.intermediate[key] = dict(request_id=d['request_id'], certificate=d['certificate'])
            self.cached.pop(key, None)
            return
        self.intermediate.pop(key, None)
        self.done[key] = d['status']
        if d['status'] != 'INCONCLUSIVE':
            self.refined.add(aid)
        self.counts[d['status']] += 1
        self.counts['pilot'] += int(d['pilot'])
        cid = action['configuration_id']
        self.heads.pop(cid, None)
        if d['status']=='INCONCLUSIVE' and self.grid_only and getattr(l,'closing',None):
            l.closing.dirty.add(cid)
        self.cached.pop(key, None)
        if d['status'] in (PASS,FAIL):
            self.overrides[key] = d['status']
            l.answers.dirty.add((l.cases[cid]['method'],cid))
            if d['status'] == PASS and (self.grid_only or cid in l.samer.active) and cid not in l.state['prices']:
                self.returned.add(cid)
            if not self.grid_only:
                l.samer.reprice = True

    def head(self, cid, row):
        self.heads.pop(cid, None)
        if self.grid_only and cid in self.loop.adaptive.aliases:
            return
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
            if self.grid_only:
                if a['job'] not in self.done:
                    if allocation_id(dict(a,configuration_id=cid)) in self.config['allocations']:
                        self.pilot_jobs.add(a['job'])
                    self.heads[cid] = a, None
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

    def price_skips(self):
        from .rpe_minimal_screen import comparison_group
        from .rpe_phase2_head_price import ceilings, above
        l = self.loop
        if not self.grid_only or not self.config.get('skip_overpriced_heads'):
            return set()
        closing = getattr(l, 'closing', None)
        if not closing or ('advance', 'retry') in l.planner.issues:
            return set()
        limits = ceilings(closing)
        raised = getattr(l.planner.monitor, 'raised_groups', ())
        skipped = set()
        for cid,(head,_) in self.heads.items():
            try:
                job = head['job']
                key = self.cached.get(job)
                if (job in self.intermediate or job in self.pilot_jobs or key in self.protected or key in l.planner.assigned
                        or cid in closing.errors):
                    continue
                group = comparison_group(l.cases[cid])
                if (group in limits and group not in raised and
                        above(closing.groups[group].get(cid), head, limits[group])):
                    skipped.add(job)
            except (KeyError, TypeError, ArithmeticError, ValueError):
                continue
        return skipped

    def ordered(self):
        # Filter the completed ranking. A skipped band-1 entry must not
        # change the order of other families sharing its physical cells.
        try:
            skipped = self.price_skips()
        except Exception:
            skipped = set()
        self.deferred = {self.cached[k] for k in skipped if k in self.cached}
        for job, proof in self.ranked():
            if job not in skipped:
                yield job, proof

    def ranked(self):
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
        # Preserve each live run's V2 ordering. H6 uses point costs, while
        # H8 retained the interval-based ranking for its PR frontier.
        use_intervals = not self.grid_only or (screen and l.planner.run.get('molecule') == 'H8')
        todo = []
        bands = Counter()
        for cid,(a,proof) in self.heads.items():
            if cid in l.all_failed or a['job'] in self.holds:
                continue
            case = l.cases[cid]
            group = comparison_group(case)
            if getattr(l,'stage1',None) and group.startswith('RTE/'):
                continue
            pr = case['method']=='PR_DF'
            family = family_key(case) if pr else None
            rounds = [x['id'] for x in case['rounds']]
            cost = a.get('cost')
            near = cost is not None and group in best and cost*100 <= best[group]*105
            if use_intervals and screen and group in screen.leaders:
                evidence = [(screen.intervals.get((pid,axis)),n)
                            for pid,x,y in zip(rounds,a['N_X'],a['N_Y'],strict=True)
                            for axis,n in (('X',x),('Y',y))]
                near = (any(rec for rec,n in evidence)
                        and sum(rec[0]*n for rec,n in evidence if rec) < screen.leaders[group][0])
            if not self.grid_only and proof['allocation'] in self.config['allocations']:
                band = -1  # Restore existing evidence before spending CPU on more heads.
            elif near:
                band = 0
            elif group not in best and pr and not group.startswith('RTE/2nd'):
                band = 1
            else:
                band = 2 if pr else 3
            bands[band] += 1
            if self.grid_only:
                if a['job'] in self.pilot_jobs:
                    band = -1  # Already computed. Restore the proof without running V2 again.
                gaps = sum((pid,0) not in l.paid for pid in rounds)
            else:
                gaps = sum(len(l.samer.missing.get(pid,())) for pid in rounds)
            todo.append(((band, family not in families,cost is None,cost or 0,gaps,cid), a,proof,rounds))
        self.bands = bands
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
        if not self.grid_only:
            l.terminal_allfail.proofs.update((d['allocation'],d) for d in l.state['decisions']
                                             if 'terminal_version' in d)
        from itertools import chain
        for d in chain(l.state.get('intermediate', ()), l.state['decisions']):
            if 'precision' in d:
                try:
                    self.accept(d, restored=True)
                except (ValueError,KeyError,TypeError,ArithmeticError) as e:
                    self.holds[d.get('allocation')] = str(e)

    def offer(self, slots, offered, *, spare=False):
        l = self.loop
        if len(offered) >= slots:
            return
        candidates = self.spare_candidates if spare else enumerate(self.ordered())
        groups = getattr(getattr(l.planner,'monitor',None),'raised_groups',())
        if groups and self.grid_only and not spare:
            # A group outside the materialized window would never reach promote().
            # Keep native ranks within each set, restoring pilot evidence first.
            raised = {self.heads[cid][0]['job'] for g in groups
                      for cid in l.stage1.cohorts[g] if cid in self.heads}
            if raised:
                candidates = sorted(candidates, key=lambda row: (
                    row[1][0] not in self.pilot_jobs, row[1][0] not in raised))
        candidates = iter(candidates)
        if not spare and self.grid_only:
            self.spare_candidates = candidates
        for rank,(key,proof) in candidates:
            try:
                if spare and (self.cached.get(key) in l.planner.assigned or not self.open_pf(key)):
                    continue
                if key not in self.cached:
                    self.cached[key] = l.decision(self.action(key,proof), key, rank)
                task = self.cached[key]
                if task in l.answers.rows or l.planner.exhausted(task):
                    self.holds[key] = 'No usable precision decision'
                    continue
                if task not in l.answers.pending:
                    del self.cached[key]
                    task = self.cached[key] = l.decision(self.action(key,proof), key, rank)
                l.answers.pending[task]['priority'] = [-0.5 if self.grid_only else 2, rank]
                offered.add(task)
                if len(offered) >= slots:
                    return
            except (ValueError,KeyError,TypeError,OSError,ArithmeticError) as e:
                self.holds[key] = str(e)

    def open_pf(self, source):
        from .rpe_minimal_screen import comparison_group
        l = self.loop
        if l.planner.run.get('molecule') != 'H6' or not l.planner.monitor:
            return None
        cid = l.answers.rows[source]['configuration_id']
        case = l.cases[cid]
        if case['method'] in ('FULL_PF','TRUNCATED_PF'):
            group = comparison_group(case)
            # A closed group can temporarily look open while the planner
            # restores the saved neighbors. Only defer the extra PF slot.
            if getattr(l, 'closing', None):
                info = l.closing.prices.status.get(group, {})
                if any(n.get('reading') for row in (info, info.get('waiting') or {})
                       for n in row.get('neighbors', ())):
                    return None
            if not l.planner.monitor.closed(group):
                return group

    def spare_pf(self, slots):
        # Continue the same ranking past the normal window, without changing it.
        extra = set()
        if self.available and slots and getattr(self, 'spare_candidates', None):
            self.offer(slots, extra, spare=True)
            self.loop.checks.update(extra)
        return extra

    def dispatch(self, slots, requests=None):
        # Materialize only the front of the queue. Never revoke an issued job.
        import time
        l = self.loop
        self.deferred.clear()
        if not self.available:
            return
        self.protected = {r['target']['key'] for r in (requests or {}).values()
                          if r.get('kind') == 'raise' and isinstance(r.get('target',{}).get('key'),str)}
        monitor = getattr(l.planner,'monitor',None)
        if monitor:
            self.protected.update(v['key'] for v in monitor.done.values()
                                  if v.get('state')=='waiting' and v.get('key'))
        self.spare_candidates = None
        begin = time.monotonic()
        assigned = {k for k, (_,t) in l.planner.assigned.items()
                    if t.get('precision_adapter') and not t.get('diagnostic') and k not in l.answers.rows}
        for k in assigned:
            packet = l.planner.assigned[k][1]
            l.answers.pending.setdefault(k, packet.copy())
            # Reuse the issued packet keyed by its Q3 source. Rebuilding
            # it here would serialize the same inputs with a new adapter.
            self.cached[packet['dependencies'][0]] = k
        offered = set()
        self.offer(slots, offered)
        monitor = getattr(l.planner,'monitor',None)
        if monitor:
            for result in monitor.done.values():
                key = result.get('key')
                if result['state']=='waiting' and key in l.checks and key in l.answers.pending:
                    source = l.answers.pending[key]['dependencies'][0]
                    cid = l.answers.rows[source]['configuration_id']
                    if cid in self.heads and self.heads[cid][0]['job']==source and source not in self.holds:
                        offered.add(key)
        # Keep already materialized packets without offering them to a worker.
        offered.update(self.deferred.intersection(l.checks))
        for key in set(l.checks) - offered - assigned:
            l.answers.pending.pop(key, None)
        l.checks = offered | assigned
        self.seconds += time.monotonic() - begin

    def report(self):
        return dict(heads=len(self.heads),intermediate=len(self.intermediate),accepted=len(self.done),bands=dict(self.bands),
                    passed=self.counts[PASS],failed=self.counts[FAIL],undecided=self.counts['INCONCLUSIVE'],
                    pilot=self.counts['pilot'],holds=len(self.holds),price_returns=len(self.returned),
                    seconds=round(self.seconds,6))
