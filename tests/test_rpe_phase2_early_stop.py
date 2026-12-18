"""Synthetic finite laws, including a tail and a truncated frontier."""
from fractions import Fraction as F
from types import SimpleNamespace as NS

import numpy as np
import pytest

from trottertracks import rpe_phase2_early_stop as early, rpe_phase2_risk_v2 as v2


@pytest.fixture
def law(monkeypatch):
    phases = np.array([0., 1.])
    monkeypatch.setattr(v2.finite, '_count_support',
                        lambda *a: (phases, None, [1, 2], [1], 4))
    total = NS(a=NS(exact_scalar=F), loss_range=lambda *a: (100, 10),
               T=NS(initial=lambda a, b: a, step=lambda a, p, *b: (p, None)),
               PI_UP=F(22, 7), PI_LO=F(3), TRANSITION_ALLOWANCE=F(0),
               division_slack=lambda h: F(0), circular_upper=lambda s,t: abs(s-t))
    job = ('Full PF', [dict(m=i, signal=dict(raw={})) for i in range(6)],
           [1]*6, 'synthetic', 1, 1., 0.)
    return job, dict(frontier=1, pairs=1000, risk=NS(EXACT_AFFINE=1), total=total,
                     previous_bounds=[(0, 101)], threshold=F(1,1000))


@pytest.mark.parametrize('frontier', [1, 8192, 65536])
def test_certificate_is_the_budget_exit(law, frontier):
    job, kw = law
    kw.update(frontier=frontier)
    z, info = early.compute(job, **kw)
    assert info['early_stop'] and info['fallback'] is None
    assert z == v2.compute(job, **dict(kw, pairs=z['pairs']))
    assert z['status'] == v2.compute(job, **kw)['status']
    assert 0 <= info['stop_round'] < 5
    assert max(r['completed'] for r in z['certificate']['dropped']) == info['stop_round']


def test_equal_upper_and_strict_lower(law):
    job, kw = law
    kw.update(threshold=100)
    z, info = early.compute(job, **kw)
    assert info['stop_round'] == 0 and F(z['MSE_upper']) == 100
    kw.update(threshold=0)
    z, info = early.compute(job, **kw)
    assert info['stop_round'] > 0 and F(z['MSE_lower']) > 0


def test_inconclusive_or_callback_failure_preserves_full_result(law, monkeypatch):
    job, kw = law
    kw.update(threshold=10)
    z, info = early.compute(job, **kw)
    assert z == v2.compute(job, **kw) and not info['early_stop'] and not info['fallback']
    kw.update(threshold=100)
    def broken(*args):
        raise ArithmeticError()
    monkeypatch.setattr(early, '_sum_bounds', broken)
    z, info = early.compute(job, **kw)
    assert z == v2.compute(job, **kw) and info['fallback']=='ArithmeticError'
