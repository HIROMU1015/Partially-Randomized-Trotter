"""Versioned determination-only risk evaluator for the pinned binary64 decoder."""
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
import math
import numpy as np

from . import rpe_large_shot_bounds as finite
from .rpe_price_policy import fraction

VERSION = 'RPE_PHASE2_GUARDED_STATE_V1'


def intersect(bounds):
    lo = max(fraction(a) for a,_ in bounds)
    hi = min(fraction(b) for _,b in bounds)
    if not 0 <= lo <= hi:
        raise ValueError('Disagreeing MSE certificates')
    return lo, hi


def loss_bounds(state, completed, horizon, h, target, total, cap, edge):
    lo, hi = -edge, edge
    upper = cap
    if state is not None:
        s = Fraction(float.fromhex(state))
        radius = (total.PI_UP * (Fraction(1, 2**completed)-Fraction(1, 2**horizon))
                  + (horizon-completed)*total.TRANSITION_ALLOWANCE)
        if abs(s)+radius < total.PI_LO:
            slack = total.division_slack(h)
            lo, hi = max(lo, -(s+radius)/h-slack), min(hi, -(s-radius)/h+slack)
        theta = -h*target
        if abs(theta) < total.PI_LO:
            upper, _ = total.energy_loss_cap(total.circular_upper(s,theta)+radius,
                                             h=h, theta=theta, loss_upper=cap)
    lower = max(Fraction(0), lo-target, target-hi)**2
    return lower, min(upper, max((lo-target)**2,(hi-target)**2))


def compute(job, *, frontier, pairs, previous_bounds=(), threshold, risk=None, total=None,
            round_cells=finite.MAX_ROUND_CELLS):
    """Accept the same fixed H-chain job tuple; never call the phase-one Q3 adapter."""
    if risk is None or total is None:
        from . import rpe_deterministic_risk as risk, rpe_total_risk as total
    method, inputs, shots, source, _, h_value, target_value = job
    if not source or method not in ('PR-DF','Full PF','B0I'):
        raise ValueError('Expected a fixed H-chain job')
    rows = [dict(m=r['m'], raw=r['signal']['raw'], N_X=n, N_Y=n) for r,n in zip(inputs,shots,strict=True)]
    if (not finite.supports(rows) or any(r['m'] != m for m,r in enumerate(rows))
            or any(type(n) is not int or n < 0 for n in (frontier,pairs)) or round_cells < 1):
        raise ValueError('Unsupported determination inputs')
    h = Fraction(float(h_value))
    target = total.a.exact_scalar(target_value)
    cap, edge = total.loss_range(h, target_value)
    if cap is None or h <= 0:
        raise ValueError('Unsupported energy range')
    M = len(rows)-1

    @lru_cache(maxsize=None)
    def bounds(state, completed):
        return loss_bounds(state, completed, M, h, target, total, cap, edge)

    dropped = defaultdict(Fraction)
    states = {None:Fraction(1)}
    spent = 0
    for m,row in enumerate(rows):
        if not states:
            break
        if pairs == spent:
            for state, weight in states.items():
                dropped[m-1,state] += weight
            states = {}
            break
        phases, zeros, xw, yw, den = finite._count_support(row, risk, risk.EXACT_AFFINE, round_cells)
        # Rounded-down transition probabilities leave the difference at the parent.
        # Small laws preserve exact masses to permit exact enumeration.
        unit = den if den.bit_length() <= 256 else 1<<finite.REFINEMENT_MASS_BITS
        weights = [(x*y*unit)//den for x in xw for y in yw]
        tail = Fraction(unit-sum(weights), unit)
        children = defaultdict(Fraction)
        def priority(state):
            lo, hi = bounds(state, m-1)
            return -states[state]*(hi-lo), state or ''
        for state in sorted(states, key=priority):
            mass = states[state]
            if spent+len(phases)>pairs:
                dropped[m-1,state] += mass
                continue
            spent += len(phases)
            if state is None:
                values = total.T.initial(phases, zeros)
            else:
                prev = float.fromhex(state)
                values,_ = total.T.step(phases, np.full(len(phases),prev), 1<<m, zeros)
                delta = np.abs(values-prev)
                if np.any(np.minimum(delta, 2*math.pi-delta) > math.pi/(1<<m)+float(total.TRANSITION_ALLOWANCE)):
                    raise ValueError('Decoder exceeded transition allowance')
            if not np.all(np.isfinite(values)) or np.any(np.abs(values)>math.pi):
                raise ValueError('Decoder exceeded principal range')
            if tail:
                dropped[m-1,state] += mass*tail
            counts = defaultdict(int)
            for value, weight in zip(values, weights, strict=True):
                if weight:
                    counts[float(value).hex()] += weight
            for child, weight in counts.items():
                children[child] += mass*Fraction(weight,unit)
        if m<M and len(children)>frontier:
            def child_priority(child):
                lo,hi = bounds(child,m)
                return -children[child]*(hi-lo), child
            ordered = sorted(children, key=child_priority)
            for state in ordered[frontier:]:
                dropped[m,state] += children.pop(state)
        states = children
        bounds.cache_clear()

    if sum(states.values())+sum(dropped.values()) != 1:
        raise ValueError('Decoder state mass was not conserved')
    retained = sum((w*(Fraction(-float.fromhex(s)/float(h))-target)**2 for s,w in states.items()), Fraction())
    lower = upper = retained
    proof = []
    for (m,state),mass in dropped.items():
        lo,hi = bounds(state,m)
        lower += mass*lo
        upper += mass*hi
        proof.append(dict(completed=m, state_hex=state, mass=str(mass)))
    lo, hi = intersect([*previous_bounds,(lower,upper)])
    return dict(version=VERSION, MSE_lower=str(lo), MSE_upper=str(hi), pairs=spent, frontier=frontier,
                status=('MODEL_BOUND_MEETS_ADOPTED_THRESHOLD' if hi<=fraction(threshold) else
                        'MODEL_BOUND_EXCEEDS_ADOPTED_THRESHOLD' if lo>fraction(threshold) else 'INCONCLUSIVE'),
                certificate=dict(source=source, horizon=M, h=str(h), target=str(target),
                    retained_loss=str(retained), dropped=proof, raw_bounds=[str(lower),str(upper)]))
