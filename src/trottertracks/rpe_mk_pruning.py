"""Exact M/k allocation bounds under the fixed H2 cost and decoder contracts."""

from collections import Counter
from fractions import Fraction
from functools import lru_cache
from math import ceil, lcm

from .rpe_scaled_shots import base_shots, dyadic_count


def minimum_terminal_shots(M, h, epsilon, *, noise_factor=Fraction(1, 2)):
    """Necessary count per axis for the current symmetric X/Y RPE decoder."""
    return ceil(noise_factor / (2 * (Fraction(h) * (1 << M) * Fraction(epsilon)) ** 2))


def terminal_noise_factor(real, imag):
    x, y = Fraction(real), Fraction(imag)
    if abs(x) > 1 or abs(y) > 1:
        raise ValueError('Invalid binary64 raw measurement mean')
    # Use the weaker moment bound even when rounding puts the mean outside
    # the unit disk. Each axis still has a valid binomial mean.
    return min(Fraction(1, 2), 1 - abs(x * y))


def cost_bounded_allocations(M, divisor, prices, incumbent, minimum):
    """Yield distinct feasible-to-screen vectors and the first cost cutoff.

    Terminal counts and costs are nondecreasing in k. The all-ones vector
    represents the infinitely many dyadic exponents below the first change.
    """
    bases = tuple(6 + 2 * (M - m) for m in range(M + 1))
    if len(prices) != 2 * len(bases) or any(price <= 0 for price in prices) or incumbent <= 0:
        raise ValueError('The cost-bounded allocation window requires positive prices and incumbent')
    k = _one_shot_k(bases[0], divisor)
    while dyadic_count(bases[-1], k, divisor) < minimum:
        k += 1
    weights = tuple(x + y for x, y in zip(prices[::2], prices[1::2], strict=True))
    previous = None
    while True:
        shots = _allocation(bases, k, divisor)
        if shots != previous:
            yield k, shots
            if sum(n * p for n, p in zip(shots, weights, strict=True)) >= incumbent:
                return
            previous = shots
        k += 1


@lru_cache(maxsize=4096)
def _allocation(bases, k, divisor):
    return tuple(dyadic_count(base, k, divisor) for base in bases)


@lru_cache(maxsize=128)
def _one_shot_k(largest_base, divisor):
    # At and below this exponent every round has one shot per axis.
    k = 0
    while dyadic_count(largest_base, k, divisor) > 1:
        k -= 1
    return k


def scan(M, h, epsilon, prices, incumbent, grid, prior=(), *, noise_factor=Fraction(1, 2), bases=None,
         include_q3_k=False):
    """Count unique allocations. Extensions cover the entire strict cost window.

    Prices are the X/Y sums in round order. A prior verdict may only be supplied
    for the same configuration, horizon, shot vector and Q3 decision contract.
    """
    if (M < 0 or h <= 0 or epsilon <= 0 or len(prices) != M + 1
            or any(price <= 0 for price in prices) or incumbent <= 0 or not 0 <= noise_factor <= 1):
        raise ValueError('A positive fixed cost objective and RPE contract are required')
    bases = tuple(base_shots(M) if bases is None else bases)
    if len(bases) != M + 1 or any(type(base) is not int or base < 1 for base in bases):
        raise ValueError('One positive integer base shot count is required per round')
    divisor = grid['divisor']
    low, high = grid['min_k'], grid['max_k']
    if divisor < 1 or low > high:
        raise ValueError('Invalid integer shot grid')
    units = lcm(incumbent.denominator, *(price.denominator for price in prices))
    weights = tuple(int(price * units) for price in prices)
    limit = int(incumbent * units)
    minimum = minimum_terminal_shots(M, h, epsilon, noise_factor=noise_factor)
    known = dict(prior)
    if any(vector[-1] < minimum and verdict == 'PASS' for vector, verdict in known.items()):
        raise ValueError('Saved Q3 PASS conflicts with the proposed shot lower bound')

    def cost(vector):
        return sum(n * price for n, price in zip(vector, weights, strict=True))

    def verdict(vector):
        if vector[-1] < minimum:
            return 'mse_pruned'
        if cost(vector) >= limit:
            return 'cost_pruned'
        if vector in known:
            return 'reused_' + known[vector].lower()
        return 'needs_q3'

    def count(vectors):
        return Counter(verdict(vector) for vector in vectors)

    initial = {_allocation(bases, k, divisor) for k in range(low, high + 1)}
    # Representatives outside an initial boundary can coincide with it.
    first_k = _one_shot_k(max(bases), divisor)
    lower = {_allocation(bases, k, divisor) for k in range(first_k, low)} - initial
    upper = set()
    k = high + 1
    while cost(vector := _allocation(bases, k, divisor)) < limit:
        upper.add(vector)
        k += 1
    result = dict(initial=count(initial), lower_extension=count(lower),
                  upper_cost_competitive_extension=count(upper - initial),
                  initial_baseline_new=sum(vector not in known for vector in initial),
                  mse_only_initial_new=sum(vector[-1] >= minimum and vector not in known for vector in initial))
    if include_q3_k:
        representatives = {}
        last_k = None
        for exponent in range(first_k, k):
            vector = _allocation(bases, exponent, divisor)
            if verdict(vector) == 'needs_q3':
                representatives.setdefault(vector, exponent)
                last_k = exponent
        result['q3_k'] = tuple(representatives.values())
        result['q3_last_k'] = last_k
    return result
