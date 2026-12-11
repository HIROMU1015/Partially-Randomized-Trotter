from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
from types import SimpleNamespace

import pytest

from trottertracks.rpe_hchain_matched_price import precision_check
from trottertracks.rpe_hchain_price_wave import decide_price_groups
from trottertracks.rpe_price_ledger import PriceLedger, price_record, p4_request, import_p4
from trottertracks.rpe_price_policy import PricePolicy, direct_interval, cost_interval, model_interval


def cell(id='round'):
    return dict(id=id,formula='2nd',prefix=1,K=2,q=4096,actual_step='1/10')


def test_default_precision_and_override():
    p = PricePolicy(overrides={'2nd:1': dict(tolerance='1/10')})
    assert precision_check(F(106),F(0),[100]*4)['grade']=='FAIL'
    assert precision_check(F(106),F(0),[100]*4,p.for_cell(cell()))['grade']=='PASS'
    assert precision_check(F(100),F(0),[80,120],p)['grade']=='HOLD'
    assert p.for_cell(cell()).sha256 != p.sha256
    assert PricePolicy(tolerance=.05).sha256==PricePolicy(tolerance='1/20').sha256
    confidence = PricePolicy(decision_form='INTERVAL')
    assert precision_check(F(100),F(0),[100]*8,confidence)['grade']=='PASS'


def test_unknown_delta_and_far_q():
    assert model_interval(3, PricePolicy().relative_width('P2',4096,4))==(0,None)
    p = PricePolicy(delta_P2='1/20', extrapolation_delta_per_doubling='1/100')
    assert p.relative_width('P2',4096,4)==F(3,20)
    assert p.relative_width('P2',4,4)==F(1,20)
    assert cost_interval([('missing',0),('known',3)],{'known':('1/2','2')})==(F(3,2),6)


def test_p4_cohort_and_restart(tmp_path):
    p=PricePolicy(revision_mode='SHADOW')
    mean,interval,margin=direct_interval([80,120]*4)
    assert interval[0]<mean<interval[1]
    assert direct_interval([80,120]*8)[2]<margin
    assert direct_interval([100])==(100,(0,None),None)
    refs=[dict(path='receipt',sha256='0'*64)]
    rows=[price_record(cell(),axis,'P4',p,refs,samples=[80,120]*4) for axis in 'XY']
    ledger=PriceLedger(tmp_path)
    assert ledger.append(rows)==2
    ledger.close()
    ledger=PriceLedger(tmp_path)
    assert ledger.append(rows)==0 and ledger.current('APPLY')=={}
    assert ledger.current('SHADOW')['round','X']['point']=='100'
    ledger.close()


def test_measurement_handoff_checks_source_and_receipt(tmp_path):
    p=PricePolicy(revision_mode='SHADOW')
    req=p4_request(cell(),[0,1],p,{'plan':'a'*64},{'receipt_test':'b'*64})
    folder=tmp_path/'prices'
    folder.mkdir()
    receipts=[]
    for n in range(2):
        path=folder/f'round-{n}.json'
        path.write_text(json.dumps({'X':100+n,'Y':100+2*n}))
        receipts.append(dict(index=n,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    result=dict(request_id=req['request_id'],fixed_inputs=req['fixed_inputs'],reproducibility=req['reproducibility'],
                location='qg2',receipts=receipts)
    provider=SimpleNamespace(receipt_counts=lambda plan,cell,path,i:json.loads(path.read_bytes()))
    rows=import_p4(req,result,p,provider,{},tmp_path,cell())
    assert rows[0]['point']=='201/2'
    with pytest.raises(ValueError,match='identity'):
        import_p4(req,dict(result, fixed_inputs={}),p,provider,{},tmp_path,cell())
    path.write_text('{}')
    with pytest.raises(ValueError,match='hash'):
        import_p4(req,result,p,provider,{},tmp_path,cell())


def test_group_priority_uses_only_its_horizon():
    cases={cid:dict(method='PR_DF',M=m,rounds=[cell(cid)]) for cid,m in [('a',11),('b',11),('c',12)]}
    rows=[dict(configuration_id=cid,allocations=[dict(status='MODEL_BOUND_MEETS_ADOPTED_THRESHOLD',N_X=[1],N_Y=[1])])
          for cid in cases]
    known={(cid,ax):dict(stage='P4',state='ADMITTED',lo='9',hi='11') for cid in 'a' for ax in 'XY'}
    known['b','X']=known['c','X']=dict(stage='P4',state='ADMITTED',lo='24',hi='25')
    decisions=decide_price_groups(cases,rows,known)
    assert decisions['irrelevant']==['b']
    assert decisions['candidates']==['c']
    assert decisions['ceilings']=={'PR_DF/11':'22'}


def test_refinement_retains_failed_point_only_as_calibration():
    from trottertracks import rpe_hchain_schedule as mapper
    from trottertracks.rpe_hchain_adaptive_price import matched_designs, refined_domains
    c=dict(method='PR',formula='2nd',prefix=1,K=2,actual_step=mapper.enc(F(1,8)),q=8,R_outer=9,
           m=0,T=1.,delta=.125,system='H2')
    c['id']=mapper.physical_id(c)
    policy=PricePolicy(max_refinements=2)
    root,=matched_designs([dict(rounds=[c])],mapper,all_formulas=True,domain_validation=True,policy=policy).values()
    failed=root['domain_checks'][0][0]
    children=refined_domains(root,failed,mapper,policy)
    assert len(children)==2 and children[0]['R_domain'][1]==children[1]['R_domain'][0]==failed['R_outer']
    for child in children:
        assert failed in child['anchors'] and failed not in child['adaptive_holdouts']
    far=root['domain_checks'][-1][0]
    next_fit,=refined_domains(root,far,mapper,policy)
    assert min(c['q'] for c in next_fit['domain_checks'][-1])>far['q']
    assert not refined_domains(next_fit,next_fit['domain_checks'][-1][0],mapper,policy)


def test_append_preserves_history_without_reviving_old_evidence(tmp_path):
    ledger=PriceLedger(tmp_path)
    p=PricePolicy(revision_mode='SHADOW')
    evidence=[dict(path='source',sha256='1'*64)]
    old=price_record(cell(),'X','P1',p,evidence,point=100)
    exact=price_record(cell(),'X','P4',p,evidence,samples=[100]*4)
    ledger.append([old,exact])
    assert ledger.append([old,exact])==0
    assert ledger.current('SHADOW')['round','X']==exact
    assert len(ledger.db.execute('SELECT * FROM revisions').fetchall())==3
    ledger.close()
