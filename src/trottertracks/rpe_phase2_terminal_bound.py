"""A terminal-round MSE lower bound for the fixed H-chain total decoder.

For each nonzero terminal count pair, every possible preceding history
selects one of the terminal phase's q wrapped branches. Minimize the
loss over all of them and average over the terminal count law. Omitted
count pairs and zero-count holds contribute zero to the lower bound.
"""
from fractions import Fraction
import math

import numpy as np

from . import rpe_large_shot_bounds as finite
from .rpe_phase2_risk_v2 import integer_weights

VERSION = 'RPE_PHASE2_TERMINAL_BRANCH_LOWER_V1'


def _bracket(target):
    rounded = float(target)
    represented = Fraction(rounded)
    lower = math.nextafter(rounded, -math.inf) if represented > target else rounded
    upper = math.nextafter(rounded, math.inf) if represented < target else rounded
    return lower, upper


def lower_bound(job, *, risk, total, round_cells=finite.MAX_ROUND_CELLS):
    """Return a rational lower bound plus the amount of terminal law used."""
    method, inputs, shots, source, _, h, target_value = job
    depth = len(inputs) - 1
    if (not 0 <= depth <= 12 or method not in ('PR-DF','Full PF','B0I')
            or not source or len(inputs) != len(shots) or inputs[-1]['m'] != depth):
        raise ValueError('Expected a fixed H-chain input through M=12')
    if not math.isfinite(h) or h <= 0 or not math.isfinite(math.pi / h):
        raise ValueError('Expected a positive finite energy scale')

    row = dict(m=depth, raw=inputs[-1]['signal']['raw'], N_X=shots[-1], N_Y=shots[-1])
    if not finite.supports([row]) or not 1 <= round_cells <= finite.MAX_ROUND_CELLS:
        raise ValueError('Unsupported terminal count scope')
    phases, zeros, xw, yw, law_den = finite._count_support(row, risk, risk.EXACT_AFFINE, round_cells)
    unit, weights = integer_weights(xw, yw, law_den)
    target = total.a.exact_scalar(target_value)
    numerator = Fraction(0)
    if depth == 0:
        energy = -total.T.initial(phases, zeros) / float(h)
        for value, weight in zip(energy, weights, strict=True):
            numerator += weight * (Fraction(float(value)) - target)**2
    else:
        q = 1 << depth
        branch = 2.0 * math.pi * np.arange(q, dtype=np.int64)
        target_lo, target_hi = _bracket(target)
        block = max(1, (1 << 18) // q)
        for start in range(0, len(phases), block):
            end = min(start + block, len(phases))
            # Same binary64 branch and energy arithmetic as the fixed decoder.
            wrapped = total.T.F._wrap((phases[start:end, None] + branch) / q)
            energy = -wrapped / float(h)
            below = np.max(np.where(energy <= target_lo, energy, -np.inf), axis=1)
            above = np.min(np.where(energy >= target_hi, energy, np.inf), axis=1)
            for j, (left, right) in enumerate(zip(below, above, strict=True), start):
                if not zeros[j] and weights[j]:
                    distance = min(abs(Fraction(float(v)) - target)
                                   for v in (left, right) if math.isfinite(v))
                    numerator += weights[j] * distance**2
    return dict(version=VERSION, MSE_lower=str(numerator / unit), count_cells=len(phases),
                retained_mass=str(Fraction(sum(weights), unit)), horizon=depth)
