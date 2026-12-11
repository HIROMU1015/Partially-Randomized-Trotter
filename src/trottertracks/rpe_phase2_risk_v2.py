"""Exact V1-equivalent phase-two DP; separate from the deployed V1 entry.

The decoder, windows, priority, transition checks, and rounded mass law are
unchanged. Integer probabilities share the per-round denominator. Optional
checkpoints contain only completed rounds (no partial round is accepted).
"""
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
import math
import time
import numpy as np

from . import rpe_large_shot_bounds as finite
from .rpe_phase2_risk import intersect
from .rpe_price_policy import fraction

VERSION = 'RPE_PHASE2_GUARDED_STATE_V2'


def integer_weights(xs, ys, den):
    """Compute EXACTLY floor(x*y*unit/den), with an interval shortcut.

    For a power-of-two denominator, truncate each numerator at a shared
    shift. The product of the upper endpoints is exclusive. If both
    endpoints round to the same integer there is no need to multiply the
    original large integers. Otherwise use the exact original arithmetic.
    """
    unit = den if den.bit_length() <= 256 else 1 << finite.REFINEMENT_MASS_BITS
    if unit == den:
        return unit, [x*y for x in xs for y in ys]
    if den & (den-1):
        return unit, [(x*y*unit)//den for x in xs for y in ys]
    sx = max(0, max(xs).bit_length()-128)
    sy = max(0, max(ys).bit_length()-128)
    k = den.bit_length()-1-finite.REFINEMENT_MASS_BITS-sx-sy
    if k < 0:
        return unit, [(x*y*unit)//den for x in xs for y in ys]
    # Upper endpoints inclusive only on an untruncated axis.
    ax = [(x >> sx, (x >> sx)+bool(sx and x), x) for x in xs]
    ay = [(y >> sy, (y >> sy)+bool(sy and y), y) for y in ys]
    shift = den.bit_length()-1-finite.REFINEMENT_MASS_BITS
    weights = []
    for a,A,x in ax:
        for b,B,y in ay:
            low = (a*b) >> k
            # Using a non-strict upper endpoint is slightly conservative but
            # also covers exact/zero axes and exact bin-boundary products.
            high = (A*B) >> k
            weights.append(low if low == high else (x*y) >> shift)
    return unit, weights


def _loss_factory(h, target, horizon, total, cap, edge):
    theta = -h*target
    theta_abs = abs(theta)
    slack = total.division_slack(h)
    r = {m: (total.PI_UP*(Fraction(1, 2**m)-Fraction(1, 2**horizon))
             +(horizon-m)*total.TRANSITION_ALLOWANCE)
         for m in range(horizon+1)}

    def bounds(state, m):
        lo, hi = -edge, edge
        upper = cap
        if state is not None:
            s = Fraction(float.fromhex(state))
            radius = r[m]
            if abs(s)+radius < total.PI_LO:
                lo, hi = max(lo, -(s+radius)/h-slack), min(hi, -(s-radius)/h+slack)
            if theta_abs < total.PI_LO:
                distance = total.circular_upper(s,theta)+radius
                if theta_abs+distance < total.PI_LO:
                    upper = min(cap, (distance/h+slack)**2)
        lower = max(Fraction(0), lo-target, target-hi)**2
        return lower, min(upper,max((lo-target)**2,(hi-target)**2))
    return bounds


def _counts_factory(weights):
    # Sum 40-bit limbs with uint64 (at most 16384 cells per round).
    # The extra high limb can contain the bit at 80 for a unit mass.
    if max(weights, default=0).bit_length() <= 81:
        mask = (1<<40)-1
        low = np.array([w&mask for w in weights], dtype=np.uint64)
        high = np.array([w>>40 for w in weights], dtype=np.uint64)
        if len(weights) <= 1<<22:
            def counts(values):
                bits = values.view(np.uint64)
                order = np.argsort(bits, kind='stable')
                ordered = bits[order]
                starts = np.r_[0, np.flatnonzero(ordered[1:]!=ordered[:-1])+1]
                lo = np.add.reduceat(low[order], starts)
                hi = np.add.reduceat(high[order], starts)
                phases = ordered[starts].view(np.float64)
                return ((float(v).hex(), w) for v,a,b in zip(phases,lo,hi)
                        if (w := int(a)+(int(b)<<40)))
            return counts
    def counts(values):
        out = defaultdict(int)
        for v,w in zip(values,weights,strict=True):
            if w: out[float(v).hex()] += w
        return out.items()
    return counts


def compute(job, *, frontier, pairs, previous_bounds=(), threshold, risk=None,
            total=None, round_cells=finite.MAX_ROUND_CELLS, on_round=None, restart=None):
    if risk is None or total is None:
        from . import rpe_deterministic_risk as risk, rpe_total_risk as total
    method, inputs, shots, source, _, h_value, target_value = job
    if not source or method not in ('PR-DF','Full PF','B0I'):
        raise ValueError('Expected a fixed H-chain job')
    rows = [dict(m=r['m'],raw=r['signal']['raw'],N_X=n,N_Y=n)
            for r,n in zip(inputs,shots,strict=True)]
    if (not finite.supports(rows) or any(r['m']!=m for m,r in enumerate(rows))
            or any(type(n) is not int or n<0 for n in (frontier,pairs)) or round_cells<1):
        raise ValueError('Unsupported determination inputs')
    h = Fraction(float(h_value))
    target = total.a.exact_scalar(target_value)
    cap,edge = total.loss_range(h,target_value)
    if cap is None or h<=0:
        raise ValueError('Unsupported energy range')
    M = len(rows)-1
    threshold = fraction(threshold)
    previous_bounds = [(fraction(a),fraction(b)) for a,b in previous_bounds]
    raw_bounds = _loss_factory(h,target,M,total,cap,edge)
    bounds = lru_cache(maxsize=None)(raw_bounds)
    # Each dropped record is (round, state, integer mass, denominator).
    # A pruned child and a subsequently processed parent are disjoint.
    states, den, spent, start, dropped = {None:1},1,0,0,[]
    if restart is not None:
        start,states,den,spent,dropped = restart
        dropped = list(dropped)
    lower = upper = Fraction(0)
    for m,state,mass,d in dropped:
        lo,hi = raw_bounds(state,m)
        w = Fraction(mass,d)
        lower += w*lo
        upper += w*hi

    def drop(m,state,mass,d):
        nonlocal lower,upper
        if not mass: return
        lo,hi = bounds(state,m)
        w = Fraction(mass,d)
        lower += w*lo
        upper += w*hi
        dropped.append((m,state,mass,d))

    for m in range(start,len(rows)):
        row = rows[m]
        if not states: break
        started = time.monotonic()
        old_count,old_spent = len(states),spent
        if pairs==spent:
            for state,weight in states.items(): drop(m-1,state,weight,den)
            states = {}
            break
        phases,zeros,xw,yw,law_den = finite._count_support(row,risk,risk.EXACT_AFFINE,round_cells)
        unit,weights = integer_weights(xw,yw,law_den)
        tail = unit-sum(weights)
        counts = _counts_factory(weights)
        children = defaultdict(int)
        new_den = den*unit
        def priority(state):
            lo,hi = bounds(state,m-1)
            return -states[state]*(hi-lo),state or ''
        for state in sorted(states,key=priority):
            mass = states[state]
            if spent+len(phases)>pairs:
                drop(m-1,state,mass,den)
                continue
            spent += len(phases)
            if state is None:
                values = total.T.initial(phases,zeros)
            else:
                prev = float.fromhex(state)
                values,_ = total.T.step(phases,np.full(len(phases),prev),1<<m,zeros)
                delta = np.abs(values-prev)
                if np.any(np.minimum(delta,2*math.pi-delta)>math.pi/(1<<m)+float(total.TRANSITION_ALLOWANCE)):
                    raise ValueError('Decoder exceeded transition allowance')
            if not np.all(np.isfinite(values)) or np.any(np.abs(values)>math.pi):
                raise ValueError('Decoder exceeded principal range')
            drop(m-1,state,mass*tail,new_den)
            for child,weight in counts(values):
                children[child] += mass*weight
        bounds.cache_clear()
        if m<M and len(children)>frontier:
            def priority_child(state):
                lo,hi = bounds(state,m)
                return -children[state]*(hi-lo),state
            ordered = sorted(children,key=priority_child)
            for state in ordered[frontier:]:
                drop(m,state,children.pop(state),new_den)
        states,den = children,new_den
        # Reuse priority bounds for the next parent sort without retaining
        # every historical state. Checkpoints are outside the pinned decoder.
        if on_round is not None:
            on_round((m+1,states,den,spent,dropped),dict(m=m,parents=old_count,
                     children=len(states),pairs=spent-old_spent,
                     seconds=time.monotonic()-started))
    if Fraction(sum(states.values()),den)+sum((Fraction(w,d) for _,_,w,d in dropped),Fraction())!=1:
        raise ValueError('Decoder state mass was not conserved')
    retained = sum((Fraction(w,den)*(Fraction(-float.fromhex(s)/float(h))-target)**2
                    for s,w in states.items()),Fraction())
    lower += retained
    upper += retained
    proof = [dict(completed=m,state_hex=s,mass=str(Fraction(w,d))) for m,s,w,d in dropped]
    lo,hi = intersect([*previous_bounds,(lower,upper)])
    return dict(version=VERSION,MSE_lower=str(lo),MSE_upper=str(hi),pairs=spent,frontier=frontier,
                status=('MODEL_BOUND_MEETS_ADOPTED_THRESHOLD' if hi<=threshold else
                        'MODEL_BOUND_EXCEEDS_ADOPTED_THRESHOLD' if lo>threshold else 'INCONCLUSIVE'),
                certificate=dict(source=source,horizon=M,h=str(h),target=str(target),
                    retained_loss=str(retained),dropped=proof,raw_bounds=[str(lower),str(upper)]))


RANK_VERSION = 'RPE_PHASE2_RANK_MC_V1'
RANK_SAMPLES = 4096
RANK_SEED = 20261211


def rank_estimate(job, *, allocation, threshold, risk, total):
    """Ranking only: fixed IID sample, approximate two-sided normal 95% CI.

    Not a certified interval; rare losses may be missed. No elimination or
    threshold certificate is produced by this function.
    """
    import hashlib
    seed = int.from_bytes(hashlib.sha256(f'{RANK_VERSION}/{RANK_SEED}/{allocation}'.encode()).digest()[:16],'big')
    rng = np.random.Generator(np.random.PCG64(seed))
    method,rows,shots,source,_,h,target = job
    estimate = None
    for m,(row,n) in enumerate(zip(rows,shots,strict=True)):
        raw = row['signal']['raw']
        counts = [rng.binomial(n,float(risk._axis_probability(raw[k],risk.EXACT_AFFINE)),RANK_SAMPLES)
                  for k in ('real','imag')]
        # Counts converted with the same correctly rounded exact rule.
        xx,yy = [(2*c-n).astype(float)/n for c in counts]
        phase = risk.F._wrap(np.fromiter(map(math.atan2,yy,xx),float,RANK_SAMPLES))
        zero = (xx==0)&(yy==0)
        estimate = (total.T.initial(phase,zero) if m==0 else
                    total.T.step(phase,estimate,1<<m,zero)[0])
    loss = (-estimate/float(h)-float(total.a.exact_scalar(target)))**2
    mean = float(loss.mean())
    se = float(loss.std(ddof=1)/math.sqrt(RANK_SAMPLES))
    lo,hi = max(0.,mean-1.959963984540054*se),mean+1.959963984540054*se
    t = float(threshold)
    return dict(version=RANK_VERSION,n=RANK_SAMPLES,seed=hex(seed),mean=mean,se=se,
                ci95=[lo,hi],rank_class=('LIKELY_PASS' if hi<=t else 'LIKELY_FAIL' if lo>t else 'OVERLAPS'),
                ranking_only=True)
