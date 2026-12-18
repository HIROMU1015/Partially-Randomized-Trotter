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

@pytest.mark.parametrize('lo,hi,finished,reason', [
    (0,None,'pass','unpriced'), (90,None,True,'unpriced'), (10,79,True,'below'), (90,100,False,'v2'),
    (75,80,True,None), (101,None,False,None)])
def test_set_scan_cannot_close_with_one_blocker(lo,hi,finished,reason):
    from types import SimpleNamespace as NS
    from collections import Counter
    from trottertracks.rpe_minimal_h68_closing import H68Closing
    from trottertracks.rpe_minimal_closing import Closing
    g='TRUNCATED_PF/4th'
    a=dict(status=PASS,job='leader',M=1,vector=(1,))
    b=dict(a,status=PASS if finished=='pass' else 'INCONCLUSIVE',job='other',smallest_grid_k=1)
    c=H68Closing.__new__(H68Closing)
    c.l=NS(stage1=True,search=NS(allocations={'b':{'allocations':[b]}}),cases={'a':{},'b':{}},precision=NS(done={'other':'INCONCLUSIVE'} if finished else {}))
    c.groups={g:{'a':[(a,(80,80,set(),{}))],'b':[(b,(lo,lo,set(),{}))]}}
    c.upper_cache={}
    c.upper_terms={'b':[(hi,0)]}
    c.family_open=Counter()
    c.market=NS(widths=NS(rows={}))
    c.targets,c.hold_nodes,c.wanted,c.report,c.passed_prices={},{},{},{},{}
    Closing.scan(c,g,dict(cid='a',key='leader',upper='100',classification='ordinary'))
    r=c.report[g]
    assert r['competitors']==int(bool(reason))
    assert (r['state']=='許容幅の中') == (reason is None)
    if reason:
        assert r['blockers'][reason]==1
    if reason=='unpriced':
        assert r['unpriced_breakdown']['passed' if finished=='pass' else 'inconclusive']==1
        assert len(r['windows']['main']['members'])==1
    assert r['lower']==('10' if reason=='below' else '80')
