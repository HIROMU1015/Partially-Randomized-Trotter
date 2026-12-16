from fractions import Fraction as F
from types import SimpleNamespace as Obj
import json

from trottertracks.rpe_minimal_closing import remaining, thresholds, bounds, priority, PASS, FAIL
from trottertracks.rpe_minimal_memory import CompileMemory
from trottertracks.rpe_minimal_monitor import Monitor


def test_limits_and_order():
    leader=dict(cid='a',upper=105,isolated=['a'],ordinary=dict(cid='b',upper=210))
    assert dict(thresholds(leader,'c',dict(status=PASS),1,2))==dict(main=100,ordinary=200)
    assert dict(thresholds(leader,'a',dict(job=1,status=PASS),1,2))=={}
    assert dict(thresholds(leader,'a',dict(job=3,status='INCONCLUSIVE'),1,2))['ordinary']==200
    assert priority('FULL_PF/2nd')<priority('PR_DF/2nd')<3<priority('TRUNCATED_PF/4th')
    assert priority('PR_DF/4th') is priority('RTE/2nd') is None


def test_componentwise_and_intervals():
    a=dict(vector=[1,4],status=PASS)
    b=dict(vector=[2,3],status='COST_PRUNED')
    row=dict(allocations=[a,b,dict(vector=[2,5],status='COST_PRUNED'),dict(status=FAIL)])
    assert list(remaining('c',row,{}))==[a,b]
    assert bounds({},a,[(2,0,4,False),(0,3,None,False)])==(2,14,{0},{0:2})


def test_band_floor_never_borrows_from_another_shape_or_axis():
    m=CompileMemory([])
    f=('test','2nd',1)
    m.observe(f,7,80)
    assert m.floor(f,4,False,500,1.25)==100
    assert m.floor(f,8,False,500,1.25)==500
    assert m.floor(f,7,True,500,1.25)==500
    assert m.reservation(f,5,500,500,1.25,10000,bands=True)==(100,False)
    assert m.reservation(f,5,500,500,1.25,10000)==(500,False)


def test_request_only_touches_eligible_queue(tmp_path):
    task=dict(key='k',priority=[8],kind='PREPARATION:compile',memory=100)
    l=Obj(planner=Obj(root=tmp_path,exhausted=lambda k:False),answers=Obj(pending={'k':task}))
    monitor=Monitor(Obj(l=l,capacity=200))
    (tmp_path/'ops').mkdir()
    p=tmp_path/'ops/requests.json'
    r=dict(kind='raise',id='r',target=dict(key='k'),reason='test',time=1)
    p.write_text(json.dumps([r]))
    monitor.requests({'n':dict(running=['k'])},dict)
    assert task['priority']==[8] and monitor.handled['r']['state']=='拒否'
    p.write_text(json.dumps([dict(r,id='r2')]))
    monitor.requests({},dict)
    assert task['priority']==[-1] and monitor.handled['r2']['state']=='出した'
