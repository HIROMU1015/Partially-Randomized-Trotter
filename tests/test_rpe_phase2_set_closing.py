from fractions import Fraction
import pytest
from trottertracks.rpe_phase2_set_closing import Window, unresolved_head

PASS = 'MODEL_BOUND_MEETS_ADOPTED_THRESHOLD'


def test_closed_set_keeps_exact_edges_and_original_job():
    a = dict(job='first', M=10)
    w = Window('x','first',100,[(a,(0,80,set(),{}))])
    assert w.add('x',a,80,None,True,False) is None
    assert w.add('y',dict(a,job='tie'),100,110,True,False) is None
    assert w.add('y',dict(a,job='unpriced'),0,None,True,False)=='unpriced'
    assert w.add('z',a,0,None,False,True)=='unpriced'
    assert w.add('z',a,0,None,False,False,True)=='unpriced'
    assert w.report()['unpriced_breakdown']==dict(inconclusive=1,pending=1,passed=1)
    assert w.add('z',a,101,None,False,False) is None
    assert w.add('x',dict(a,job='other'),71,Fraction(80),False,True) is None
    assert [t['job'] for t in w.members]==['first','tie']
    assert len(w.uncertain)==1 and w.low==80 and w.blockers==dict(unpriced=3,below=0,v2=0)


def test_first_v2_inconclusive_blocks_later_grid_work_only():
    a = dict(job='first',smallest_grid_k=0,status='INCONCLUSIVE')
    b = dict(a,job='second',smallest_grid_k=3)
    rows = [(b,None),(a,None)]
    assert not unresolved_head(rows,{'second':'INCONCLUSIVE'},PASS)
    assert unresolved_head(rows,{'first':'INCONCLUSIVE'},PASS)
    assert not unresolved_head([(dict(a,status=PASS),None),(b,None)],{'second':'INCONCLUSIVE'},PASS)
