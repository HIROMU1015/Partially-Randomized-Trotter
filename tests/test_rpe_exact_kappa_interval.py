"""The accelerated selector is bit-exact with the original denominator order."""
from fractions import Fraction
import math
import random

from trottertracks.rpe_kappa_schedule import simplest_between


def original(a, b, closed_right):
    for q in range(1, 100_001):
        p = math.floor(a*q)+1
        x = Fraction(p, q)
        if x < b or (closed_right and x == b):
            return x
    raise AssertionError('Fixture outside small-denominator reference')


def test_exact_interval_matches_reference_open_closed_signed():
    rng = random.Random(121)
    intervals = [(Fraction(0),Fraction(1,17)),
                 (Fraction(-2),Fraction(-1)),
                 (Fraction(-2,3),Fraction(-1,3)),
                 (Fraction(3),Fraction(31,10))]
    for _ in range(1800):
        a,b=sorted((Fraction(rng.randint(-300,300),rng.randint(1,300)),
                    Fraction(rng.randint(-300,300),rng.randint(1,300))))
        if a<b:intervals.append((a,b))
    for a,b in intervals:
        for closed in (False,True):
            assert simplest_between(a,b,closed)==original(a,b,closed)


def test_extreme_narrow_interval_respects_original_denominator_cap():
    a,b=Fraction(0),Fraction(1,10**7)
    assert simplest_between(a,b)==b
    # Open interval's first fraction would have denominator 10**7+1:
    # the old cap returns the midpoint instead.
    assert simplest_between(a,b,False)==b/2
    a,b=Fraction(45),Fraction(45)+Fraction(1,10000001)
    assert simplest_between(a,b)==b
    assert simplest_between(a,b,False)==(a+b)/2
