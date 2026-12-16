"""Width diagnostics for H4. Only the ordinary selector can adopt a Q3 answer."""
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from math import sqrt
from pathlib import Path

from .rpe_hchain_mapper import mapped_case
from .rpe_minimal_import import scientific_key
from .rpe_minimal_selector import allocation_request
from .rpe_minimal_store import read
from .rpe_price_policy import fraction
from .rpe_scaled_shots import EPSILON

LIMIT = Fraction(EPSILON)
PRIORITY = (0, -0.5)


def coordinate(case):
    return (case['method'], case['formula'], len(case['rounds']), case['prefix'],
            case['K'], fraction(case['kappa']) if case['kappa'] else None)


def matches(row, case, win):
    return (row['kind'] == case['method'] and row['configuration_id'] == case['id']
            and all(row[a] == win[a] and len(row[a]) == len(case['rounds'])
                    and all(type(n) is int and n > 0 for n in row[a]) for a in ('N_X','N_Y')))


def moments(loop, case, row):
    import rpe_hchain_q3 as q3
    folder = Path(row['directory'])
    req = read(folder/'REQUEST.json')
    route = req['route']
    cid = case['id']
    if (loop.planner.run['fixed_plan_sha256'] != loop.state['adaptive']['fixed_plan_sha256']
            or scientific_key(req) != row['key'] or route['binding'] != loop.plan['binding']
            or route['scope_owner'] != loop.plan['owner'] or route['view_commit'] != q3.RISK_COMMIT
            or req['execution_profile']['q3_evaluation_policy'] != loop.state['round']['executor']['q3_evaluation_policy']
            or not matches(dict(req,kind=req['method']), case, row)):
        raise ValueError('different Q3 request or PLAN')
    path = next((p for base in (folder,folder/'artifacts') for p in base.glob('HCHAIN_RESULT.json*')
                 if p.name in q3.PROOF_NAMES.values()), None)
    if not path:
        raise FileNotFoundError('missing Q3 proof')
    doc = q3.read_proof(path)
    src, identity = doc['source'], doc['identity']
    shots = [dict(m=m,N_X=x,N_Y=y) for m,(x,y) in enumerate(zip(row['N_X'],row['N_Y'],strict=True))]
    if (doc['request_id'] != req['request_id'] or src['source_job'] != loop.plan['owner']
            or src['configuration_id'] != cid or identity['configuration_id'] != cid
            or identity['contract_matches'] is not True or identity['M'] != len(shots)-1
            or identity['allocation'] != shots or src['view_commit'] != q3.RISK_COMMIT
            or src['q3_evaluation_policy'] != req['execution_profile']['q3_evaluation_policy']
            or src['signal_packet_sha256'] != route['configurations'][cid]['signal_packet']['sha256']):
        raise ValueError('different Q3 evidence')
    data = doc['result'].get('result',{}).get('moments',{})
    if not data:
        certs = doc['result'].get('certificates',())
        if certs and all(c.get('schema')=='RPE_FINITE_SUPPORT_MSE_V1' for c in certs):
            return dict(finite=src,prior=[doc['result'][k]for k in ('MSE_lower','MSE_upper')])
        return {}
    result = {}
    for field in ('bias','variance'):
        lo,hi = map(fraction,data[field])
        if lo > hi:
            raise ValueError('reversed moments interval')
        result[field] = lo,hi
    return result


def verdict(biases):
    if any(b and -LIMIT < b[0] <= b[1] < LIMIT for b in biases):
        return 'ordinary', False
    if biases and all(b and (b[0] > LIMIT or b[1] < -LIMIT) for b in biases):
        return 'cancellation', len(biases)==2 and (biases[0][0] < 0) != (biases[1][0] < 0)
    return 'pending', False


def window(biases, variance):
    if len(biases)!=2 or not all(biases) or not variance:
        return {}
    slope = abs(sum(biases[1])-sum(biases[0]))/4
    margin = LIMIT**2 - sum(variance)/2
    if not slope or margin < 0:
        return {}
    half = sqrt(float(margin))/float(slope)
    return dict(half_width=half, twice_half_width=2*half)


class Neighbors:
    def __init__(self, loop):
        self.loop = loop
        self.cases, self.saved, self.cache, self.waiting = {}, {}, {}, {}
        self.extra = {}
        self.requests = set()
        self.offers = {}
        self.groups = {}
        self.reads = {}
        self.consulted = set()
        self.diagnostics, self.diagnostic_rows = {}, {}
        self.reader = ThreadPoolExecutor(max_workers=1)
        self.indexed = 0
        self.index_cases()

    def index_cases(self):
        from .rpe_minimal_screen import comparison_group
        cases = self.loop.state['cases']
        for c in cases[self.indexed:]:
            self.groups.setdefault(comparison_group(c),[]).append(c['id'])
            self.cases[coordinate(c),fraction(c['width_over_h'])] = c
        self.indexed = len(cases)

    def received(self):
        return any(self.reads[k].done() for k in self.consulted if k in self.reads)

    def adjacent(self, case, width):
        l = self.loop
        self.index_cases()
        key = coordinate(case), width
        if key not in self.cases and case['method']=='PR_DF':
            # The same κ may not have been visited in the neighboring family.
            # Use its fixed mapper without advancing or registering a search wave.
            seed = self.cases[(*key[0][:-1],Fraction(1)), width]
            self.cases[key] = mapped_case(l.plan, seed, case['kappa'], l.worker, l.adaptive.mapping)
        case = self.cases[key]
        if case['id'] not in getattr(l,'cases',{}):
            self.extra[case['id']] = case
        return case

    def request(self, case, win):
        l = self.loop
        cid = case['id']
        token = cid,tuple(win['N_X']),tuple(win['N_Y'])
        if self.offers.get(token) in l.answers.pending:
            return dict(request=self.offers[token])
        rows = l.search.series[case['method'],cid]
        template = l.state.get('routes',{}).get(cid)
        if not template and rows:
            template = read(Path(next(iter(rows.values()))['directory'])/'REQUEST.json')
            import rpe_hchain_q3 as q3
            if (template['route']['binding'] != l.plan['binding']
                    or template['route']['scope_owner'] != l.plan['owner']
                    or template['route']['view_commit'] != q3.RISK_COMMIT
                    or template['execution_profile']['q3_evaluation_policy']
                        != l.state['round']['executor']['q3_evaluation_policy']):
                raise ValueError('different inherited route')
        if not template:
            names = [f"signals/{c['id']}.json" for c in case['rounds']]
            missing = [('signal',c,0) for c,n in zip(case['rounds'],names) if n not in l.outputs]
            if missing:
                if cid not in l.cases and not all(n in self.waiting and self.waiting[n] in l.answers.pending
                                                  for n in names if n not in l.outputs):
                    from .rpe_minimal_wave import prepare
                    packet = dict(l.plan,adaptive_case_definitions=[case])
                    keys = prepare(l.planner,packet,[((0,1),missing,())],cache=l.artifact_cache,
                                   adapter_root=l.adapters['signal'])
                    for (pid,_),jobs in keys.items():
                        self.waiting[f'signals/{pid}.json'] = jobs[0]
                        if jobs[0] in l.answers.pending:
                            l.answers.pending[jobs[0]]['priority'] = list(PRIORITY)
                return dict(waiting_signals=len(missing))
            template, _ = l.route_inputs(case, names)
        origin = dict(kind='RPE_SCALED_SHOTS_V1',aliases=win['aliases'],M=win['M'],defer_until_selected=True)
        req = allocation_request(template,dict(N_X=win['N_X'],N_Y=win['N_Y'],origin=origin))
        key = scientific_key(req)
        if key not in l.answers.pending and key not in l.answers.rows:
            l.answers.offer(req,priority=PRIORITY,neighbor=True)
            self.requests.add(key)
        elif key in l.answers.pending:
            l.answers.pending[key]['priority'] = list(PRIORITY)
        self.offers[token] = key
        return dict(request=key)

    def get(self, case, row):
        key = row['key']
        self.consulted.add(key)
        if key not in self.saved:
            if key not in self.reads:
                self.reads[key] = self.reader.submit(moments,self.loop,case,row)
            if not self.reads[key].done():
                return None
            self.saved[key] = self.reads.pop(key).result()
        return self.saved[key]

    def supplement(self, case, row, data):
        from .rpe_minimal_precision import diagnostic_binding
        from .rpe_phase2_decision import digest
        l = self.loop
        source = row['key']
        b = diagnostic_binding(source,row,case,data['finite'])
        if source in self.diagnostic_rows:
            result = self.diagnostic_rows[source]
            if result.get('diagnostic')!=b or result.get('request_id')!=digest(b):
                return dict(reason='diagnostic identity')
            if result.get('reason'):
                return result
            return {k:tuple(map(fraction,v)) for k,v in result['moments'].items()}
        if source not in self.diagnostics or (self.diagnostics[source] not in l.answers.pending
                and self.diagnostics[source] not in l.answers.rows):
            action = dict(kind='MSE',diagnostic=True,allocation=b['allocation'],configuration_id=case['id'],
                          binding=b,id=digest(b))
            self.diagnostics[source] = l.decision(action,source,0,diagnostic_bounds=data['prior'])
        key = self.diagnostics[source]
        if key in l.answers.rows or l.planner.exhausted(key):
            return dict(reason='diagnostic failed')
        return dict(request=key)

    def assess(self, case, win):
        l = self.loop
        key = case['id'],win['evidence']
        if key in self.cache:
            return self.cache[key]
        center = l.answers.rows[win['evidence']]
        if not matches(center,case,win):
            raise ValueError('winner shots')
        width = fraction(case['width_over_h'])
        info = dict(width=int(width),edge=width in (1,20),M=win['M'],prefix=case['prefix'],
                    K=case['K'],kappa=str(coordinate(case)[-1]) if case['kappa'] else None,
                    k=min(a['k'] for a in win['aliases'] if a['kind']=='GRID'),neighbors=[])
        biases = []
        complete = True
        for w in (width-1,width+1):
            if not 1<=w<=20:
                continue
            item = dict(width=int(w))
            info['neighbors'].append(item)
            bias = None
            try:
                c = self.adjacent(case,w)
                item['cid'] = c['id']
                rows = l.search.series[c['method'],c['id']]
                row = next((r for r in rows.values() if matches(r,c,win)),None)
                if not row:
                    item.update(self.request(c,win))
                    complete = False
                else:
                    item['job'] = row['key']
                    data = self.get(c,row)
                    if data is None:
                        item['reading'] = True
                        complete = False
                    if (data and data.get('finite') and getattr(l,'closing',None)
                            and (getattr(l,'stage1',None) or case['formula']=='2nd' and
                            ((case['method']=='TRUNCATED_PF' and fraction(win['cost'])<241333620)
                             or (case['prefix']==0 and case['id'].startswith('6b6ac0a1f2e3') and w==2)))):
                        data = self.supplement(c,row,data)
                        if data.get('request'):
                            item['request'] = data['request']
                            complete = False
                    bias = (data or {}).get('bias')
                    if bias:
                        item['bias_mHa'] = [float(v*1000) for v in bias]
                    elif data is not None:
                        item['reason'] = data.get('reason','diagnostic pending' if 'request' in data else 'no moments')
            except Exception as exc:
                item['reason'] = str(exc)[:180]
                complete = False
            biases.append(bias)
        info['classification'],info['crossing'] = verdict(biases)
        if getattr(l,'stage1',None) and any(n.get('reason') not in (None,'diagnostic pending')
                                            for n in info['neighbors']):
            info.update(classification='pending',crossing=False)
        if len(biases)==2 and all(biases):
            try:
                data = self.get(case,center)
                if data is None:
                    complete = False
                else:
                    info.update(window(biases,data.get('variance')))
            except Exception as exc:
                info['window_error'] = str(exc)[:160]
                complete = False
        if complete:
            self.cache[key] = info
        return info

    def can_close(self, group, info):
        """Additional gate. Missing or still cheaper grid entries keep a group open."""
        from .rpe_hchain_determination import FAIL
        from .rpe_minimal_screen import pr_group
        from .rpe_scaled_shots import TERMINAL_MSE_PRUNED
        from .rpe_schedule_search import KAPPA_FAMILY_CLOSED
        l = self.loop
        if group.startswith(('PR_DF/','RTE/')):
            for family in l.adaptive.families:
                if (pr_group(*family[:2]) == group and
                        l.adaptive.family_progress.get(family,('OPEN',))[0] not in KAPPA_FAMILY_CLOSED):
                    return False
        first, other = info['cid'], info['ordinary']['cid']
        for cid in self.groups[group]:
            if cid in l.all_failed or cid in l.excluded or cid in l.adaptive.aliases:
                continue
            row = l.search.allocations.get(cid)
            if not row or row.get('execution_hold') or row.get('technical_recovery_only'):
                return False
            if row['minimum_status']=='NO_GRID_POINT_MEETS_LIMIT':
                continue
            case = l.indexed[cid]
            if row['minimum_status']=='GRID_MINIMUM_CONFIRMED':
                best = l.search.results[case['method'],cid]
                vector = [n for pair in zip(best['N_X'],best['N_Y']) for n in pair]
            else:
                if cid in (first,other):
                    return False
                failed = {tuple(a['vector']) for a in row['allocations']
                          if a['status'] in (FAIL,TERMINAL_MSE_PRUNED) and not a.get('conflicting_results')}
                vector = next((v for v in l.search.price_screen._grid(case['M']) if v not in failed),None)
                if not vector:
                    continue
            if case['method']=='PR_DF':
                costs = l.search.price_screen._prices(case,case)
            else:
                methods = l.state['prices'].get(cid,{}).get('methods',{})
                if not methods:
                    return False
                axes = l.leader_prices.axes(next(iter(methods.values()))['axes'])
                costs = [fraction(a['unit_price_RZ']) if a['kind']=='DIRECT_COMPILED_RZ' else 0 for a in axes]
            lower = sum(n*c for n,c in zip(vector,costs,strict=True))
            isolated = cid in info['isolated'] and row['minimum_status']=='GRID_MINIMUM_CONFIRMED'
            if not clears_both(info,cid,lower,isolated):
                return False
        return True


def clears_both(info,cid,lower,isolated,eta=Fraction(1,20)):
    second = info.get('ordinary',{})
    if not info.get('upper') or not second.get('upper'):
        return False
    return ((cid==info['cid'] or lower*(1+eta)>fraction(info['upper'])) and
            (isolated or cid==second['cid'] or lower*(1+eta)>fraction(second['upper'])))
