"""Deterministic actions for the determination wave, independent of worker dispatch."""
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import tempfile

from .rpe_hchain_determination import digest, PASS, FAIL, wave_price_inputs
from .rpe_hchain_price_wave import shot_weights
from .rpe_price_policy import cost_interval, fraction
from .rpe_phase2_risk import VERSION, intersect


def policy_for(price_policy, options):
    policy = dict(mode='OFF', evaluator=VERSION, frontier=[8192,65536,524288],
                  price_policy=price_policy, stages=['P1','P2','P3','P4'], comparison='METHOD_AND_M',
                  cpu_share='3/10', return_rule='NEIGHBOR_KAPPA_AND_K_MINUS_ONE',confirmation_share='4/5',
                  risk_source='cbc471c913072de45c25a0ed22d51dff8a9b7034')
    if options.keys()-{'mode','frontier','cpu_share','confirmation_share',
                       'minimum_direct_paths','max_direct_paths','require_all_direct_rounds'}:
        raise ValueError('Unknown determination settings')
    policy.update(options)
    if policy['mode'] == 'APPLY':
        policy['evaluator_sha256'] = hashlib.sha256(Path(__file__).with_name('rpe_phase2_risk.py').read_bytes()).hexdigest()
    if 'minimum_direct_paths' in policy:
        if (type(policy['minimum_direct_paths']) is not int or type(policy.get('max_direct_paths')) is not int
                or not 2 <= policy['minimum_direct_paths'] <= policy['max_direct_paths']
                or type(policy.get('require_all_direct_rounds')) is not bool):
            raise ValueError('Invalid direct determination cohort')
    f = policy['frontier']
    if (policy['mode'] not in ('OFF','SHADOW','APPLY') or not f or any(type(n)!=int or n<1 for n in f)
            or sorted(set(f))!=list(f) or not 0<fraction(policy['cpu_share'])<=1 or not 0<fraction(policy['confirmation_share'])<=1):
        raise ValueError('Invalid determination policy')
    return policy


def freeze(directory, policy):
    name = ('PHASE2_POLICY.'+digest(policy)+'.json'
            if policy['mode'] == 'SHADOW' else 'PHASE2_POLICY.json')
    path = Path(directory)/name
    with tempfile.NamedTemporaryFile(mode='w', dir=directory, delete=False) as f:
        json.dump(policy,f,sort_keys=True)
    try:
        try:
            os.link(f.name,path)
        except FileExistsError:
            if json.loads(path.read_bytes())!=policy:
                raise ValueError('Different immutable determination policy')
    finally:
        os.unlink(f.name)
    return digest(policy)


def capacity(total, phase1_ready, policy):
    if type(total) is not int or total < 0:
        raise ValueError('Invalid capacity')
    return int(total*fraction(policy['cpu_share'])) if phase1_ready else total


def allocation_id(row):
    return digest([row['configuration_id'],row['N_X'],row['N_Y']])


def price_action(row, case, current, estimates, *, confirm=False, share=1, eligible_cells=None,
                 direct_policy=None, refine=False):
    """Ratio of round contribution to cost; unbounded widths sort first."""
    by_round = defaultdict(list)
    for key, shots in shot_weights(case,row):
        if shots and (eligible_cells is None or key[0] in eligible_cells):
            by_round[key[0]].append((key,shots))
    direct_policy = direct_policy or {}
    minimum = direct_policy.get('minimum_direct_paths', 0)
    maximum_paths = direct_policy.get('max_direct_paths', 0)
    if confirm:
        totals = {cell:sum(n*fraction(current[key]['hi']) for key,n in hits) for cell,hits in by_round.items()}
        target = fraction(share)*sum(totals.values())
        covered = Fraction()
        major = {}
        for cell in sorted(by_round,key=lambda c:(-totals[c],c)):
            if covered>=target:
                break
            major[cell]=by_round[cell]
            covered+=totals[cell]
        by_round=major
    timed = bool(by_round) and all(estimates.get(c,{}).get('estimated_serial_seconds') is not None for c in by_round)
    candidates = []
    for cell,hits in by_round.items():
        unbounded, width, maximum, stages = False, Fraction(), Fraction(), []
        path_counts = []
        for key,shots in hits:
            rec = current.get(key,{})
            stage = rec.get('stage','P1')
            high = None if stage=='P1' else rec.get('hi')
            if high is None:
                unbounded = True
            else:
                maximum += shots*fraction(high)
                width += shots*(fraction(high)-fraction(rec['lo']))
            # A one-path direct registration needs additional direct samples.
            paths = rec.get('basis', {}).get('paths', 0) if stage=='P4' else 0
            if (stage!='P4' or high is None or paths<minimum
                    or (refine and paths<maximum_paths)):
                stages.append(stage)
                path_counts.append(paths)
        if not stages:
            continue
        if not unbounded and width==0 and not confirm and not minimum:
            continue
        estimate = estimates.get(cell,{})
        seconds = estimate.get('estimated_serial_seconds')
        descriptor = next(c for c in case['rounds'] if c['id']==cell)
        work = fraction(seconds) if seconds is not None else Fraction(descriptor['q']*(descriptor['R_outer'] or 1))
        # Relative estimates must be compared in a common unit.
        relative = fraction(estimate.get('relative_work',descriptor['q']*(descriptor['R_outer'] or 1)))
        if work<=0 or relative<=0:
            raise ValueError('Nonpositive price work estimate')
        next_stage = {'P1':'P2','P2':'P3','P3':'P4','P4':'P4'}[min(stages)]
        if minimum:
            # The approved H2 campaign uses direct evidence while model deltas
            # are unavailable. Path count belongs to the scientific work identity.
            next_stage = 'P4'
        action = dict(kind='PRICE', stage=next_stage, physical_id=cell,
                      estimated_serial_seconds=seconds, relative_work=str(relative),
                      memory_bytes=estimate.get('memory_bytes'))
        if minimum:
            action['paths'] = min(maximum_paths, max(minimum, 2*min(path_counts)))
        expense = work if timed else relative
        rank = (-int(unbounded), 0 if unbounded else -(maximum if confirm else width)/expense,expense,cell)
        candidates.append((rank,action))
    return min(candidates,key=lambda item:item[0])[1] if candidates else None


def decide(group, cases, current, policy, *, results=None, estimates=None, threshold=None, inputs=None):
    """Reconstruct a cohort after arrivals, cancellations or admission of new evidence."""
    results,estimates = results or {},estimates or {}
    minimum = policy.get('minimum_direct_paths', 0)
    intervals, _, decisive = inputs if inputs is not None else wave_price_inputs(current, minimum)
    direct_policy = policy if minimum else None
    decisive_bounds = {}
    rows, alerts, rejected, mse_failed = [],[],[],[]
    for a in group['allocations']:
        cid = a['configuration_id']
        ident = allocation_id(a)
        result = results.get(ident,{})
        lo,hi = cost_interval(shot_weights(cases[cid],a),intervals)
        decisive_bounds[ident] = cost_interval(shot_weights(cases[cid],a),decisive)
        mse = a['mse']
        stages = result.get('mse',[])
        if stages:
            if mse!='INCONCLUSIVE' or threshold is None or not result.get('phase1_bounds'):
                raise ValueError('Refinement requires its original inconclusive bounds')
            if [stage['frontier'] for stage in stages]!=policy['frontier'][:len(stages)]:
                raise ValueError('Unexpected MSE precision sequence')
            bounds = intersect([result['phase1_bounds'],*[(s['MSE_lower'],s['MSE_upper']) for s in stages]])
            mse = PASS if bounds[1]<=fraction(threshold) else FAIL if bounds[0]>fraction(threshold) else mse
        if mse==FAIL or result.get('closure_status')=='FAIL':
            rejected.append(ident)
            if mse==FAIL:
                mse_failed.append(ident)
            continue
        if mse=='INCONCLUSIVE' and len(stages)==len(policy['frontier']):
            alerts.append(dict(kind='INCONCLUSIVE_AT_MAX_PRECISION',allocation=ident))
        closure = {} if result.get('closure_status')=='PASS' else a['closure']
        rows.append(dict(a,id=ident,lower=str(lo),upper=str(hi) if hi is not None else None,
                         mse=mse,closure=closure,level=len(stages)))
    def order(r):
        return fraction(r['lower']),r['configuration_id'],r['N_X'],r['N_Y']
    rows.sort(key=order)
    leader = min((r for r in rows if r['mse']==PASS and not r['closure'] and decisive_bounds[r['id']][1] is not None),
                 key=lambda r:(decisive_bounds[r['id']][1],order(r)),default=None)
    ceiling = decisive_bounds[leader['id']][1] if leader else None
    eliminated = [r['id'] for r in rows if ceiling is not None and decisive_bounds[r['id']][0]>ceiling]
    alive = [r for r in rows if ceiling is None or decisive_bounds[r['id']][0]<=ceiling]
    separated = leader and all(r['id']==leader['id'] or decisive_bounds[r['id']][0]>=ceiling for r in alive)
    chosen = action = None
    state = 'AWAITING_PHASE1' if not group['phase1_complete'] else 'NO_FEASIBLE_CANDIDATE'
    if separated:
        chosen = leader
        action = price_action(leader,cases[leader['configuration_id']], current,estimates,confirm=True,share=1 if policy.get('require_all_direct_rounds') else policy['confirmation_share'],
                              direct_policy=direct_policy)
        if action:
            state='CONFIRM_MINIMUM'
        else:
            state='DETERMINED_MINIMUM' if group['phase1_complete'] else 'AWAITING_PHASE1'
    elif leader is None and (saved := group.get('historical_incumbent')) and any(
            r['id']==allocation_id(saved) and r['upper'] is None for r in alive):
        chosen = next(r for r in alive if r['id']==allocation_id(saved))
        action = price_action(chosen,cases[chosen['configuration_id']],current,estimates,direct_policy=direct_policy)
        state = 'ESTABLISH_INCUMBENT_CEILING'
    elif leader is None and (anchor := group.get('provisional_incumbent')) and any(
            r['id']==allocation_id(anchor) and r['closure'] for r in alive):
        chosen = next(r for r in alive if r['id']==allocation_id(anchor))
        action = dict(kind='STRICT_CLOSURE',rounds=sorted(chosen['closure'],key=int),estimated_serial_seconds=None)
        state = 'VERIFY_INCUMBENT_CLOSURE'
    elif leader is None and minimum and (anchor := group.get('provisional_incumbent')) and any(
            r['id']==allocation_id(anchor) and not r['closure'] for r in alive):
        chosen = next(r for r in alive if r['id']==allocation_id(anchor))
        action = price_action(chosen,cases[chosen['configuration_id']],current,estimates,
                              direct_policy=direct_policy)
        state = 'ESTABLISH_INCUMBENT_CEILING'
    elif alive:
        state='UNDETERMINED'
        ties=[]
        for row in alive:
            if row['mse']=='INCONCLUSIVE':
                if row['level']==len(policy['frontier']):
                    continue
                action=dict(kind='MSE',frontier=policy['frontier'][row['level']],estimated_serial_seconds=None)
            else:
                action=price_action(row,cases[row['configuration_id']],current,estimates,
                                    direct_policy=direct_policy,refine=bool(minimum))
                if not action and row['closure']:
                    action=dict(kind='STRICT_CLOSURE',rounds=sorted(row['closure'],key=int),estimated_serial_seconds=None)
                if not action and row['upper'] is not None:
                    ties.append(row['id'])
            if action:
                chosen=row
                break
        if not action and leader and len(ties)>1:
            state='TIED_WITHIN_PRECISION'
            alerts.append(dict(kind=state,allocations=ties))
    if action:
        if action['kind']=='MSE':
            cells=[min((nx+1)*(ny+1),16384) for nx,ny in zip(chosen['N_X'],chosen['N_Y'],strict=True)]
            action['transition_pair_budget']=cells[0]+action['frontier']*sum(cells[1:])
        elif action['kind']=='STRICT_CLOSURE':
            action['round_count']=len(action['rounds'])
            action['physical_rounds']=[cases[chosen['configuration_id']]['rounds'][int(m)]['id']
                                       for m in action['rounds']]
        action.update(allocation=chosen['id'], configuration_id=chosen['configuration_id'],phase=2,
                      evaluator=policy['evaluator'], N_X=chosen['N_X'],N_Y=chosen['N_Y'])
        # Timing estimates can change without creating a different scientific job.
        identity = {k:v for k,v in action.items() if k not in ('estimated_serial_seconds','relative_work','memory_bytes')}
        action['id']=digest([digest(policy),identity])
    return dict(state=state,phase1_complete=group['phase1_complete'],version=group['version'],
                shortlist=len(group['allocations']),remaining=len(alive),incumbent=leader,
                provisional_incumbent=group.get('provisional_incumbent'),next=action,events=alerts,
                eliminated_by_bound=eliminated+[allocation_id(e) for e in group.get('eliminated_by_bound',())],
                dominated_inconclusive=[allocation_id(e) for e in group.get('dominated_inconclusive',())],failed=rejected,mse_failed=mse_failed)


def boundary_return(row, kappa, family_grid, shot_grid):
    from .rpe_schedule_search import absolute_kappa_steps
    kappas = sorted({fraction(v) for v in family_grid})
    point = fraction(kappa)
    neighbors = []
    if len(kappas)>1 and point in (kappas[0],kappas[-1]):
        neighbors = [str(k) for k,_ in absolute_kappa_steps(point,kappas,set(kappas)) if k not in kappas]
    return dict(kappa=neighbors, k=(row['k']-1 if row['k'] is not None and shot_grid and row['k']==min(shot_grid)
                                and max([*row['N_X'],*row['N_Y']])>1 else None))


def historical_price_actions(prices, groups, current):
    """Conditional price-only projection of the historical 14, with observed time estimates."""
    limits = {p['physical_id']:p for p in prices['price_scope']}
    challengers = set(prices['challengers'])
    cohort = []
    for group in groups.values():
        leader = group.get('provisional_incumbent')
        if not leader:
            continue
        upper = fraction(leader['upper'])
        for row in group['allocations']:
            cid = row['configuration_id']
            if cid not in challengers or row['mse']!=PASS:
                continue
            low = fraction(row['lower'])
            case = prices['physical_cases'][cid]
            for i,pid in enumerate(case['rounds']):
                info = limits.get(pid)
                if not info or cid not in info['affected_candidates']:
                    continue
                x,y = row['N_X'][i],row['N_Y'][i]
                if any(fraction(current.get((pid,axis),{}).get('lo','0')) != 0
                       or current.get((pid,axis),{}).get('hi') is not None for axis in ('X','Y')):
                    raise ValueError('Historical single-round threshold requires zero prior lower bounds')
                if x+y:
                    cohort.append(dict(configuration_id=cid, M=case['M'], physical_id=pid, q=info['q'],
                        R=info['R'], paths=info['paths'], estimated_serial_seconds=info['estimated_serial_seconds'],
                        U_star=str(low), incumbent_upper=str(upper), N_X=x,N_Y=y,
                        p_star_both=str((upper-low)/(x+y)), p_star_X=str((upper-low)/x) if x else None,
                        p_star_Y=str((upper-low)/y) if y else None, strictly_excluded=low>upper))
    indexed = {r['configuration_id']:r for g in groups.values() for r in g['allocations']
               if r['mse']==PASS and r['configuration_id'] in challengers}
    actions = []
    seen = set()
    # Project the path where every measured lower bound remains zero. A positive
    # bound can change the next candidate immediately; the thresholds record when.
    by_m = defaultdict(list)
    for cid,row in indexed.items():
        by_m[prices['physical_cases'][cid]['M']].append(cid)
    while True:
        proposed = []
        for m,cids in by_m.items():
            choices=[]
            for cid in cids:
                row=indexed[cid]
                eligible={v['physical_id'] for v in cohort if v['configuration_id']==cid} - seen
                if not eligible:
                    continue
                physical=prices['physical_cases'][cid]
                case=dict(physical,rounds=[prices['cells'][pid] for pid in physical['rounds']])
                step=price_action(row,case,current,limits,eligible_cells=eligible)
                if step:
                    choices.append((fraction(row['lower']),step['estimated_serial_seconds'],cid,step['physical_id']))
            if choices:
                _,seconds,cid,pid=min(choices)
                proposed.append((seconds,pid,m,cid))
        if not proposed:
            break
        # Among the independently selected horizon actions, dispatch the cheaper
        # physical measurement first. Never compare candidate RZ costs across M.
        _,pid,_,_=min(proposed)
        seen.add(pid)
        entry=limits[pid]
        actions.append(dict(physical_id=pid,q=entry['q'],R=entry['R'],paths=entry['paths'],
                            estimated_serial_seconds=entry['estimated_serial_seconds'],
                            memory_bytes=entry.get('memory_bytes'), resource_sample=entry.get('resource_sample'),
                            selected_by_horizons=sorted(m for _,p,m,_ in proposed if p==pid),
                            stage='P2_GROUP_CALIBRATION_REQUIRED',
                            conditional_thresholds=[v for v in cohort if v['physical_id']==pid]))
    return dict(assumes_incumbent_closure=True, observed_exclusions=len({e['configuration_id'] for e in cohort
        if e['strictly_excluded']}), candidates=len({e['configuration_id'] for e in cohort}),actions=actions)
