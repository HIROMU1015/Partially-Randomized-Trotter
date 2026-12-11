"""Versioned H-chain price decisions and exact, shared interval arithmetic."""
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from functools import cached_property, lru_cache
import hashlib
import json
import math
from statistics import variance


WELCH90_HOLD = 'INTERVAL_WELCH90_HOLD_V1'


def fraction(value):
    if isinstance(value, dict):
        return Fraction(value['numerator'], value['denominator'])
    if isinstance(value, bool):
        raise ValueError('A Boolean is not a price or a tolerance')
    return Fraction(str(value)) if isinstance(value, float) else Fraction(value)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class PricePolicy:
    tolerance: str = '1/20'
    max_relative_se: str = '1/50'
    decision_form: str = 'POINT'
    interior_R_points: str | tuple = 'MIDPOINT'
    interior_q: tuple = (8, 16, 32)
    distant_q: tuple = (16, 32, 64)
    distant_q_min: int = 16
    R_model: str = 'LINEAR'
    initial_paths: int = 4
    max_paths: int | None = None
    max_refinements: int = 0
    revision_mode: str = 'OFF'
    delta_P2: str | None = None
    delta_P3: str | None = None
    extrapolation_delta_per_doubling: str = '0'
    overrides: dict = field(default_factory=dict)

    def __post_init__(self):
        for key in ('tolerance', 'max_relative_se', 'delta_P2', 'delta_P3', 'extrapolation_delta_per_doubling'):
            value = getattr(self, key)
            if value is not None:
                number = fraction(value)
                if number < 0 or (key == 'tolerance' and number >= 1):
                    raise ValueError(f'Invalid price policy {key}')
                object.__setattr__(self, key, str(number))
        for key in ('interior_q', 'distant_q'):
            values = tuple(getattr(self, key))
            if not values or any(type(q) is not int or q < 1 for q in values) or list(values) != sorted(set(values)):
                raise ValueError(f'Invalid price policy {key}')
            object.__setattr__(self, key, values)
        if self.interior_R_points != 'MIDPOINT':
            points = tuple(self.interior_R_points)
            if not points or any(type(r) is not int or r < 1 for r in points):
                raise ValueError('Expected an interior R grid')
            object.__setattr__(self, 'interior_R_points', tuple(sorted(set(points))))
        for key, minimum in [('initial_paths', 2), ('distant_q_min', 1), ('max_refinements', 0)]:
            number = getattr(self, key)
            if type(number) is not int or number < minimum:
                raise ValueError(f'Invalid price policy {key}')
        if self.max_paths is not None and (type(self.max_paths) is not int or self.max_paths < self.initial_paths):
            raise ValueError('Invalid maximum validation cohort')
        if self.decision_form not in ('POINT','INTERVAL',WELCH90_HOLD) or self.revision_mode not in ('OFF','SHADOW','APPLY'):
            raise ValueError('Invalid price decision form or revision mode')
        if self.decision_form == WELCH90_HOLD and self.revision_mode != 'SHADOW':
            raise ValueError('The measured-domain Welch policy is SHADOW-only')
        if self.R_model not in ('LINEAR','PIECEWISE','PER_R') or self.distant_q[-1] < self.distant_q_min:
            raise ValueError('Invalid R model or distant q cohort')

    @cached_property
    def sha256(self):
        return digest(asdict(self))

    def for_cell(self, cell):
        opts = dict(self.overrides.get(cell['formula'], {}))
        opts.update(self.overrides.get(f"{cell['formula']}:{cell['prefix']}", {}))
        if 'revision_mode' in opts or 'overrides' in opts:
            raise ValueError('Global revision mode cannot vary between groups')
        if not opts:
            return self
        return PricePolicy(**(asdict(self) | opts))

    def relative_width(self, stage, q, validated_q):
        base = {'P2': self.delta_P2, 'P3': self.delta_P3}[stage]
        if base is None:
            return None
        if min(q, validated_q) <= 0:
            raise ValueError('Expected positive q')
        if self.decision_form == WELCH90_HOLD and stage == 'P2' and q > validated_q:
            return None  # V1 admits measured q only; no extrapolated price bound.
        # Count the doublings needed to cover the extrapolation, exactly.
        ratio_ceiling = (q + validated_q - 1) // validated_q
        return fraction(base) + (ratio_ceiling - 1).bit_length() * fraction(self.extrapolation_delta_per_doubling)


def model_interval(point, delta):
    if delta is None:
        return Fraction(0), None
    point, delta = fraction(point), fraction(delta)
    if point <= 0 or delta < 0:
        raise ValueError('Invalid price model')
    return max(Fraction(0), point * (1-delta)), point * (1+delta)


@lru_cache(maxsize=64)
def t_multiplier(n):
    from scipy.stats import t
    # Two-sided 95% interval. Round the numerical quantile upwards before comparison.
    return Fraction(math.ceil(float(t.ppf(.975, n-1)) * 10**10), 10**10)


def upper_sqrt(value):
    scale = 10**12
    square = fraction(value) * scale**2
    root = math.isqrt(square.numerator // square.denominator)
    return Fraction(root + int(root**2 < square), scale)


def direct_interval(samples):
    values = [fraction(v) for v in samples]
    if not values or any(v < 0 for v in values):
        raise ValueError('Expected nonnegative compiled path counts')
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, (Fraction(0), None), None
    margin = t_multiplier(len(values)) * upper_sqrt(variance(values) / len(values))
    return mean, (max(Fraction(0), mean-margin), mean+margin), margin


def cost_interval(allocations, intervals):
    """Sum physical-axis intervals with the same shot weights in both phases."""
    lo, hi = Fraction(0), Fraction(0)
    for key, shots in allocations:
        if type(shots) is not int or shots < 0:
            raise ValueError('Expected a nonnegative integer shot allocation')
        if shots == 0:
            continue
        low, high = intervals.get(key, (0, None))
        low = fraction(low)
        if low < 0 or (high is not None and fraction(high) < low):
            raise ValueError('Invalid price interval')
        lo += shots * low
        hi = None if hi is None or high is None else hi + shots * fraction(high)
    return lo, hi
