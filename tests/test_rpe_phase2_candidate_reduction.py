from fractions import Fraction as F
from trottertracks.rpe_phase2_candidate_reduction import (
    PASS,FAIL,bounds,classify,componentwise_cost_dominates,price_discriminants)

def row(a,c,n,s):
    return dict(allocation=a,configuration_id=c,N_X=[n],N_Y=[n],mse=s)

def price(stage,point,lo,hi,n=8,admitted=False):
    return dict(stage=stage,point=point,lo=lo,hi=hi,basis={'paths':n},measured_q_admitted=admitted)

def test_point_and_unqualified_prices_never_exclude():
    cases={'a':dict(rounds=['x'],method='PR_DF',M=0),'b':dict(rounds=['y'],method='PR_DF',M=0)}
    prices={(x,ax):r for x,r in [('x',price('P4',10,9,11)),('y',price('P1',10000,9999,10001))] for ax in 'XY'}
    a=row('A','a',1,PASS);b=row('B','b',1,'INCONCLUSIVE')
    res=classify([a,b],cases,prices,{'a':'PASS'})
    assert res['incumbents']['PR_DF/0']['allocation']=='A'
    assert res['details']['B']['reason']=='ACTIVE'
    assert bounds(b,cases['b'],prices)['direct_lower']==0
    assert price_discriminants(res,cases,prices)['y']['count']==1

def test_cost_dominance_not_mse_monotonicity():
    cases={'a':dict(rounds=['x'],method='PR_DF',M=0)}
    p={(x,ax):price('P4',10,9,11) for x in ('x',) for ax in 'XY'}
    a=row('A','a',2,PASS);b=row('B','a',3,'INCONCLUSIVE');c=row('C','a',1,'INCONCLUSIVE')
    assert componentwise_cost_dominates(a,b) and not componentwise_cost_dominates(a,c)
    r=classify([a,b,c],cases,p,{'a':'PASS'})
    assert r['details']['B']['reason'] in ('SAME_CONFIGURATION_COST_DOMINANCE','PRICE_P4')
    assert r['details']['C']['reason']=='ACTIVE'

def test_model_exclusion_and_borderline_are_not_direct_proofs():
    cases={'a':dict(rounds=['x'],method='PR_DF',M=0),'b':dict(rounds=['y'],method='PR_DF',M=0)}
    a=row('A','a',1,PASS);b=row('B','b',1,'INCONCLUSIVE')
    p={(x,ax):r for x,r in [('x',price('P4',10,9,11)),('y',price('P2',20,19,21,admitted=True))] for ax in 'XY'}
    r=classify([a,b],cases,p,{'a':'PASS'})
    assert r['details']['B']['reason']=='P2_CONDITIONAL_HOLD'
    r=classify([a,b],cases,p,{'a':'PASS'},checked_model_cells=['y'])
    assert r['details']['B']['reason']=='PRICE_P2_SPOTCHECKED_CONDITIONAL'
    p.update({('y',ax):price('P2',13,12,14,admitted=True) for ax in 'XY'})
    assert classify([a,b],cases,p,{'a':'PASS'})['details']['B']['reason']=='P2_BORDER_HOLD'
