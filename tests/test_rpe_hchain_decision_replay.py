from fractions import Fraction
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from trottertracks import rpe_hchain_decision_replay as replay
from trottertracks import rpe_method_optimizer as opt


def grid(cid, cost):
    accepted = dict(N_X=[2], N_Y=[1], cost=cost, smallest_grid_k=1, status=opt.PASS)
    return dict(configuration_id=cid, M=0, best=accepted, allocations=[accepted],
                minimum_status='PROVISIONAL_GRID_MINIMUM', unresolved_competitors=0)


def test_unknown_unit_price_produces_an_exact_lower_bound():
    r = grid('a', 7)
    revised, (lower, missing), _ = replay.replay_grid(r, [(('leaf', 'X'), None), (('leaf', 'Y'), Fraction(3, 2))])
    assert revised['best'] is None
    assert (lower, missing) == (Fraction(3, 2), {('leaf', 'X')})


def test_cutoff_requires_shot_dominance_and_old_input_must_reproduce_cost():
    r = grid('a', 7)
    prices = [(('a', 'X'), 3), (('a', 'Y'), 1)]
    r['allocations'].append(dict(N_X=[2], N_Y=[2], cost=8, smallest_grid_k=2,
                                 status='COST_PRUNED', reason='OWN_GRID_PASS_DOMINATES_INTEGER_COUNTS'))
    assert replay.replay_grid(r, prices, baseline=True)[2]['OWN_GRID_PASS_DOMINATES_INTEGER_COUNTS'] == 1
    r['allocations'][1]['N_Y'] = [0]
    with pytest.raises(ValueError, match='exclusion'):
        replay.replay_grid(r, prices)
    with pytest.raises(ValueError, match='Old allocation cost'):
        replay.replay_grid(r, prices, baseline=True)


def test_replay_compares_resolved_ranks_and_tied_lower_bound():
    old = dict(order=[dict(configuration_id=cid, M=1, cost=str(i)) for i,cid in enumerate('abc', 1)],
               frontier=[], history=[], intervals={})
    revised = dict(old, order=[dict(configuration_id='c', M=1, cost='1'), dict(configuration_id='a', M=1, cost='2')],
                   intervals={'b':dict(lower='1', upper=None)})
    changes = replay.decision_changes(old, revised, [], {})
    assert changes['possible_challengers'] == {'all':['b'], '1':['b']}
    assert changes['rank_changes'] == {'a':[1,2], 'c':[2,1]}
