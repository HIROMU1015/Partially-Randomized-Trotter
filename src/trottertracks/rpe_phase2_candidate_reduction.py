"""H2 determination-only branch-and-bound using fixed SHADOW evidence.

Point prices and MC estimates affect ordering only. The price comparison
distinguishes a direct-evidence exclusion from a conditional model-bound
exclusion. The decoder MSE is not assumed monotone in sample count.
"""
from collections import defaultdict
from fractions import Fraction

from .rpe_price_policy import fraction

PASS='MODEL_BOUND_MEETS_ADOPTED_THRESHOLD'
FAIL='MODEL_BOUND_EXCEEDS_ADOPTED_THRESHOLD'


def weights(case, row):
    for pid,x,y in zip(case['rounds'],row['N_X'],row['N_Y'],strict=True):
        yield (pid,'X'),x
        yield (pid,'Y'),y


def bounds(row, case, prices, minimum_paths=8):
    direct_lower=model_lower=point=width=Fraction(0)
    direct_upper=Fraction(0)
    missing=[]
    model_cells=defaultdict(Fraction)
    missing_point=[]
    for key,n in weights(case,row):
        if not n:continue
        p=prices.get(key,{})
        stage=p.get('stage')
        direct=stage=='P4' and p.get('basis',{}).get('paths',0)>=minimum_paths and p.get('hi') is not None
        # P2 measured q only and a distinct, accepted model evidence state.
        model=stage=='P2' and p.get('measured_q_admitted') is True and p.get('hi') is not None
        if direct:
            direct_lower+=n*fraction(p['lo'])
            if direct_upper is not None:direct_upper+=n*fraction(p['hi'])
        else:
            direct_upper=None
            missing.append(key[0])
        if direct or model:
            model_lower+=n*fraction(p['lo'])
        if model:
            w=n*(fraction(p['hi'])-fraction(p['lo']))
            width+=w;model_cells[key[0]]+=w
        if p.get('point') is None:
            missing_point.append(key)
        elif point is not None:point+=n*fraction(p['point'])
    if missing_point:point=None
    return dict(direct_lower=direct_lower,direct_upper=direct_upper,model_lower=model_lower,
                point=point,model_width=width,model_cells=dict(model_cells),missing=sorted(set(missing)),
                missing_point=missing_point)


def componentwise_cost_dominates(lower,higher):
    """Cost ordering for two allocations of the SAME physical configuration.

    Does not assert the higher allocation is MSE PASS, or say anything about
    the lower allocation's MSE unless its own PASS evidence already exists.
    """
    if lower['configuration_id']!=higher['configuration_id'] or lower['mse']!=PASS:return False
    a=lower['N_X']+lower['N_Y'];b=higher['N_X']+higher['N_Y']
    return len(a)==len(b) and all(x<=y for x,y in zip(a,b)) and any(x<y for x,y in zip(a,b))


def classify(allocations,cases,prices,closure, *, checked_model_cells=(), ceilings=None):
    """Classify each saved allocation once, using only eligible evidence.

    checked_model_cells are explicitly qualified P4 spot-checks for the
    *same physical cell*. A non-borderline P2 exclusion without such checks
    remains conditional, not a mathematically exact exclusion.
    """
    checked=set(checked_model_cells)
    groups=defaultdict(list);details={}
    for a in allocations:
        c=cases[a['configuration_id']]
        g=c.get("cohort") or f"{c['method']}/{c['M']}"
        cost=bounds(a,c,prices)
        d=dict(a,cost=cost,cohort=g)
        details[a['allocation']]=d;groups[g].append(d)
    incumbents={}
    for g,rows in groups.items():
        confirmed=[a for a in rows if a['mse']==PASS and closure.get(a['configuration_id'])=='PASS'
                   and a['cost']['direct_upper'] is not None]
        if confirmed:
            incumbents[g]=min(confirmed,key=lambda a:(a['cost']['direct_upper'],a['allocation']))
    for g,rows in groups.items():
        leader=incumbents.get(g)
        upper=None if leader is None else leader['cost']['direct_upper']
        if ceilings and g in ceilings:
            upper=ceilings[g]
        passes=defaultdict(list)
        for a in rows:
            if a['mse']==PASS and closure.get(a['configuration_id'])=='PASS':
                passes[a['configuration_id']].append(a)
        for a in rows:
            cost=a['cost'];a['reason']='ACTIVE'
            if a['mse']==FAIL:a['reason']='STRICT_MSE_FAIL'
            elif closure.get(a['configuration_id'])=='FAIL':a['reason']='STRICT_CLOSURE_FAIL'
            elif leader is not None and a['allocation']==leader['allocation']:a['reason']='INCUMBENT'
            elif upper is not None and cost['direct_lower']>upper:a['reason']='PRICE_P4'
            else:
                lower=next((p for p in passes[a['configuration_id']] if componentwise_cost_dominates(p,a)),None)
                if lower:
                    a['reason']='SAME_CONFIGURATION_COST_DOMINANCE'
                    a['dominated_by']=lower['allocation']
                elif upper is not None and cost['model_lower']>upper:
                    gap=cost['model_lower']-upper
                    a['model_gap']=gap
                    if gap<=cost['model_width']:
                        a['reason']='P2_BORDER_HOLD'
                    elif set(cost['model_cells'])<=checked:
                        a['reason']='PRICE_P2_SPOTCHECKED_CONDITIONAL'
                    else:a['reason']='P2_CONDITIONAL_HOLD'
    return dict(details=details,incumbents=incumbents)


def order_key(row):
    rank={'LIKELY_PASS':0,'OVERLAPS':1,'LIKELY_FAIL':2}
    c=row['cost']
    # A missing price is not infinity: preserve the cheaper-possible
    # interval and give unpriced allocations an explicit rank.
    return (rank.get(row.get('rank_class'),0), c['point'] is None,
            c['direct_lower'] if c['point'] is None else c['point'], row['allocation'])


def price_discriminants(classified,cases,prices,*,upper_multiplier=Fraction(1)):
    """Suggest high-impact missing physical cells based on POINT priorities.
    A suggestion is not evidence that a row can be eliminated.
    """
    result=defaultdict(lambda:dict(count=0,affected=[]))
    for a in classified['details'].values():
        if a['reason'] not in ('ACTIVE','P2_CONDITIONAL_HOLD','P2_BORDER_HOLD'):continue
        lead=classified['incumbents'].get(a['cohort'])
        if lead is None:continue
        gap=lead['cost']['direct_upper']-a['cost']['direct_lower']
        if gap<0:continue
        contributions=defaultdict(Fraction)
        for key,n in weights(cases[a['configuration_id']],a):
            p=prices.get(key,{})
            if key[0] in a['cost']['missing'] and p.get('point') is not None:
                contributions[key[0]]+=n*fraction(p['point'])
        for pid,point in contributions.items():
            if point>upper_multiplier*gap:
                row=result[pid];row['count']+=1;row['affected'].append(a['allocation'])
    return dict(result)
