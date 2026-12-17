from fractions import Fraction as F
from types import SimpleNamespace as Obj
import json

from trottertracks.rpe_minimal_closing import remaining, thresholds, bounds, priority, PASS, FAIL
import pytest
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



@pytest.mark.parametrize("molecule",["H6","H8"])
def test_h68_closure_limits_and_verified_layers(molecule):
    from trottertracks.rpe_minimal_pr_width import PRWidths
    from trottertracks.rpe_minimal_planner import contender_fits
    cell = dict(system=molecule,method='PR',formula='2nd',K=2,actual_step=F(1,3),q=64,R_outer=1)
    def validated(value,point):
        delta = PRWidths(molecule).width(dict(value,id='c',prefix=1))
        return point*(1-delta) if delta else 0
    assert validated(cell,100)==(91 if molecule=='H6' else 0)
    assert validated(dict(cell,formula='4th',R_outer=3),100)==(99 if molecule=='H6' else 0)
    for fields in [dict(R_outer=2),dict(formula="4th(m5_best)"),dict(K=1)]:
        assert validated(dict(cell,**fields),100)==0
    t = dict(contender='TRUNCATED_PF/2nd',memory=100)
    assert contender_fits(t,13,340) and not contender_fits(t,14,340)
    assert contender_fits(dict(memory=340),113,340)


def test_request_only_touches_eligible_queue(tmp_path):
    task=dict(key='k',priority=[8],kind='PREPARATION:compile',memory=100,
              request=dict(preparation=dict(stage='compile',outputs=[])))
    p=Obj(root=tmp_path,assigned={},answers=Obj(pending={'k':task},rows={}),run={})
    l=Obj(planner=p,answers=p.answers,stage1=Obj(waiting=set(),status={},consumers={},memory=Obj(cells={})))
    monitor=Monitor(l)
    (tmp_path/'ops').mkdir()
    path=tmp_path/'ops/requests.json'
    r=dict(kind='raise',id='r',target=dict(key='k'),reason='test',time=1)
    path.write_text(json.dumps([r]))
    assert not monitor.promote(monitor.requests(),{'k':task},{'n':dict(running=['k'])},200)
    assert task['priority']==[8]
    path.write_text(json.dumps([dict(r,id='r2')]))
    assert monitor.promote(monitor.requests(),{'k':task},{},200)=={'k'}
    assert task['priority'][0]==-4
    task.update(contender='FULL_PF/2nd',priority=[2**60])
    assert not monitor.promote(monitor.requests(),{'k':task},{},200)


@pytest.mark.parametrize("system",["H6","H8"])
def test_diagnostic_adapter_uses_original_q3(system,monkeypatch,tmp_path):
    from contextlib import nullcontext
    import run_rpe_phase2_resolution as res
    import rpe_hchain_q3 as q3
    from trottertracks import rpe_minimal_precision as p
    plan=dict(binding=dict(system=system),target='target',owner='owner',compiler='compiler')
    case=dict(id='cid',method='TRUNCATED_PF',formula='2nd',rounds=[dict(id='p',system=system)])
    source=dict(source_job='owner',view_commit=q3.RISK_COMMIT,configuration_id='cid')
    req=dict(configuration_id='cid',request_id='job',N_X=[2],N_Y=[1],route=dict(binding=plan['binding']))
    prior=dict(identity='i',request_id='job',MSE_lower='0',MSE_upper='1')
    raw=dict(source,evaluator='RPE_FINITE_SUPPORT_MSE_V1',q3_evaluation_policy='ADAPTIVE_BOUNDED_COUNT_SUPPORT_V2')
    b=p.diagnostic_binding('job',req,case,raw)
    packet=dict(plan=plan,case=case,action=dict(binding=b,id=p.digest(b),diagnostic=True))
    monkeypatch.setattr(p,'original',lambda packet:(req,prior))
    monkeypatch.setattr(q3,'request_inputs',lambda req,expected_compiler:(
        'q3',[dict(candidate=case['rounds'][0])],None,None,'target',source,'i'))
    monkeypatch.setattr(res,'fixed',lambda req:nullcontext())
    monkeypatch.setattr(res,'write',lambda *args:None)
    def measure(job):
        assert job[3]['evaluator']=='RPE_COUNT_DP'
        assert job[4] == (8 if system == 'H6' else 1)
        moments=dict(bias=[0,1],variance=[0,1],mean_energy=[0,1])
        return dict(result=dict(moments=moments),MSE_lower='0',MSE_upper='1')
    monkeypatch.setattr(q3,'compute',measure)
    assert p.execute(packet,tmp_path,tmp_path)['moments']['bias']==[0,1]
    req['N_X']=[1]
    with pytest.raises(ValueError,match='diagnostic inputs'):
        p.execute(packet,tmp_path,tmp_path)
