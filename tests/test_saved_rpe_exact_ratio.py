"""Exact saved-bound decoding: the dyadic fast path equals Fraction(n, d)."""
import random
import time
from fractions import Fraction

from trottertracks.saved_rpe_cost_catalog import exact_ratio, frac


def _same(left, right):
    return (type(left) is Fraction and left == right
            and (left.numerator, left.denominator) == (right.numerator, right.denominator))


def test_exact_ratio_equals_a_normalized_fraction():
    rng = random.Random(20261209)
    cases = [(0, 1), (0, 8), (5, 1), (-5, 1), (6, 4), (-6, 4), (1, 2), (8, 2), (-8, 2),
             (3 << 40, 1 << 50), (-(3 << 60), 1 << 50), (7, 3), (6, 9), (-10, 15), (12, 1 << 2)]
    for _ in range(300):
        bits = rng.randrange(1, 400)
        numerator = rng.getrandbits(bits) << rng.randrange(0, 80)
        cases.append((numerator if rng.random() < .5 else -numerator, 1 << rng.randrange(0, 300)))
        cases.append((numerator, rng.randrange(1, 10**6)))
    for numerator, denominator in cases:
        assert _same(exact_ratio(numerator, denominator), Fraction(numerator, denominator)), (numerator, denominator)
        value = frac(dict(numerator=str(numerator), denominator=denominator))
        assert _same(value, Fraction(numerator, denominator))


def test_exact_ratio_keeps_fraction_errors():
    for numerator, denominator in ((1, 0), (0, 0)):
        try:
            exact_ratio(numerator, denominator)
        except ZeroDivisionError:
            continue
        raise AssertionError('expected ZeroDivisionError')
    assert _same(exact_ratio(3, -4), Fraction(3, -4))
    assert _same(exact_ratio(-3, -4), Fraction(-3, -4))


def test_a_saved_q3_sized_dyadic_bound_skips_the_gcd():
    rng = random.Random(7)
    numerator = rng.getrandbits(207_000) | 1
    denominator = 1 << 207_000
    began = time.perf_counter()
    value = exact_ratio(numerator << 9, denominator)
    seconds = time.perf_counter() - began
    assert (value.numerator, value.denominator) == (numerator, denominator >> 9)
    assert seconds < 0.05
