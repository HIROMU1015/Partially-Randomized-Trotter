from fractions import Fraction
from types import SimpleNamespace as Obj

from trottertracks.rpe_phase2_head_price import above, ceilings


def test_use_ordinary_upper_and_require_a_current_match():
    leader = dict(upper='100', cid='first', group_close_ready=True, classification='ordinary')
    c = Obj(dirty=set(), active={'g'}, prices=Obj(status={'g':leader}),
            market=Obj(retry=False, upper={'g':(100,True,'first')}))
    assert ceilings(c)=={'g':100}
    leader['classification']='cancellation'
    assert not ceilings(c)
    leader['ordinary']={'upper':'125'}
    assert not ceilings(c)
    c.market.upper['g']=(125,True,'first')
    assert ceilings(c)=={'g':125}
    leader.update(error='unavailable')
    assert not ceilings(c)
    leader.pop('error')
    c.dirty.add('changed')
    assert not ceilings(c)


def test_match_allocation_and_strict_price_only():
    a = dict(job='a',vector=(2,3))
    rows = [(dict(a, job='b'), (0,140,set(),{})), (a,(20,100,{0},{}))]
    assert not above(rows,a,None)
    assert not above(rows,a,100)
    assert not above(rows,a,101)
    assert above(rows,a,Fraction(999,10))
    assert not above(rows,dict(a,vector=(2,4)),90)
