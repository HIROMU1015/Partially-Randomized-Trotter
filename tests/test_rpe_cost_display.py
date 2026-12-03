"""Artificial exact-rational display only; no saved-science reanalysis."""
from fractions import Fraction
from trottertracks.saved_rpe_cost_catalog import display


def test_exact_cost_display_rounding_and_large_operands():
    assert display(None)=='—'
    assert display(Fraction(2001,200))=='10.00'
    assert display(Fraction(2003,200))=='10.02'
    assert display(Fraction(-1,1000))=='-0.00'
    assert display(Fraction(1200001,100))=='12,000.01'
    scale=10**200000
    assert display(dict(numerator=2001*scale+1, denominator=200*scale))=='10.01'
    assert display(dict(numerator=2001*scale-1, denominator=200*scale))=='10.00'
