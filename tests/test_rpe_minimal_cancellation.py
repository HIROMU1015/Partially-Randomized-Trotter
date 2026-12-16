from collections import defaultdict
from fractions import Fraction as F
from types import SimpleNamespace as Obj

import pytest

from trottertracks.rpe_minimal_cancellation import (
    LIMIT, PRIORITY, Neighbors, clears_both, coordinate, matches, verdict, window)
from trottertracks.rpe_minimal_leaders import LeaderPrices
from trottertracks.rpe_minimal_screen import WaveScreen
from trottertracks.rpe_phase2_candidate_reduction import PASS, classify


def test_interval_endpoints_crossing_edge_and_window():
    out = (2*LIMIT,3*LIMIT)
    neg = (-3*LIMIT,-2*LIMIT)
    assert verdict([neg,out]) == ('cancellation',True)
    assert verdict([out,out]) == verdict([out]) == ('cancellation',False)
    for interval in (None,(LIMIT,LIMIT),(-LIMIT,-LIMIT),(0,LIMIT*2)):
        assert verdict([interval,out]) == ('pending',False)
        assert verdict([interval,(-LIMIT/2,LIMIT/2)]) == ('ordinary',False)
    assert window([out],(0,0)) == window([neg,neg],(0,0)) == {}
    assert window([neg,out],(0,0)) == pytest.approx(dict(half_width=.4,twice_half_width=.8))


def candidate(cid):
    return dict(method='TRUNCATED_PF',formula='2nd',prefix=5,K=None,kappa=None,
                rounds=[dict(id=cid)],id=cid,width_over_h=1)


def test_neighbor_identity_matches_both_axes_and_all_fixed_coordinates():
    c = candidate('a')
    r = dict(configuration_id='a',kind=c['method'],N_X=[3],N_Y=[3])
    assert matches(r,c,r)
    assert not matches(dict(r,N_Y=[4]),c,r)
    assert not matches(dict(r,N_X=[3.0]),c,r)
    assert not matches(dict(r,configuration_id='b'),c,r)
    assert coordinate(c)==coordinate(dict(c,width_over_h=2))
    for name,value in dict(method='PR_DF',prefix=6,K=2,kappa=12,formula='4th',rounds=[]).items():
        assert coordinate(c)!=coordinate(dict(c,**{name:value}))
    assert [0,-1,100] < list(PRIORITY) < [0,0] < [1] < [2]


def test_pending_stops_second_selection_preserves_rule_leader_and_reprices():
    group = 'TRUNCATED_PF/2nd'
    cases = {k:candidate(k) for k in 'abcd'}
    results = {('TRUNCATED_PF',k):dict(cost=n,N_X=[1],N_Y=[1]) for n,k in enumerate(cases,1)}
    search = Obj(leaders={group:dict(configuration_id='a')},results=results,
                 ranked={group:[(n,0,k) for n,k in enumerate(cases,1)]})
    prices = {k:dict(methods=dict(t=dict(axes=[dict(physical_id=k,axis=a,unit_price_RZ=1,
                  kind='DIRECT_COMPILED_RZ' if k=='a' else 'MODEL') for a in 'XY']))) for k in cases}
    loop = Obj(state=dict(prices=prices,decisions=[]),cases=cases,search=search,paid=set(),
               planner=Obj(issues={},assigned={}),answers=Obj(pending={}),
               samer=Obj(p4_paths={},offer=lambda case,*args,**kw:case['id']))
    direct = LeaderPrices(loop,{})
    direct.closed = dict.fromkeys('acd','WITHIN_STRICT_TOLERANCE')
    labels = dict(a='cancellation',b='ordinary',c='pending',d='ordinary')
    direct.neighbors = Obj(assess=lambda c,w:dict(classification=labels[c['id']]),
                           can_close=lambda g,i:False)
    direct.update()
    assert direct.status[group]['waiting']['cid']=='c'
    assert direct.ceilings[group] is None and not direct.pending
    labels['c']='cancellation'
    direct.update()
    assert direct.status[group]['ordinary']['cid']=='d'
    assert direct.pending=={('d',0):'d'}
    loop.paid.add(('d',0))
    direct.values['d']=dict(X=6,Y=6)
    direct.update()
    assert direct.ceilings[group]==12 and direct.status[group]['upper_ratio']==6
    assert not direct.status[group]['group_close_ready']
    direct.closed['b']='WITHIN_STRICT_TOLERANCE'
    direct.update()
    assert direct.status[group]['ordinary']['cid']=='b'
    direct.values['b']=dict(X=F(1,2),Y=F(1,2))
    direct.update()
    assert direct.ceilings[group]==2
    assert search.leaders[group]['configuration_id']=='a'
    labels['a']='ordinary'
    direct.update()
    assert direct.ceilings=={} and 'ordinary' not in direct.status[group]


def test_two_strict_tests_for_closure():
    info = dict(cid='a',upper='105',ordinary=dict(cid='b',upper='210'))
    assert not clears_both(info,'c',200,False)
    assert not clears_both(info,'c',100,True)
    assert clears_both(info,'c',101,True)
    assert clears_both(info,'c',201,False)
    assert clears_both(info,'a',80,True)
    assert not clears_both(info,'b',100,False)
    assert clears_both(info,'b',101,False)
    assert not clears_both(dict(info,ordinary={}), 'c',10000,False)


@pytest.mark.parametrize('upper,expected',[(None,False),(100,False),(79,True)])
def test_larger_or_missing_u2_protects_both_screening_paths(upper,expected):
    group = 'PR_DF/2nd'
    screen = WaveScreen.__new__(WaveScreen)
    screen.leaders={group:(20,False,'a')}
    screen.dual_prices({group:upper})
    case = dict(method='PR_DF',formula='2nd',prefix=1)
    assert bool(screen.leaders and screen._decision(case,[2],[40])) == expected
    assert screen.original[group]==(20,False,'a')
    cases = {k:dict(method='PR_DF',M=0,rounds=[k],cohort=group)for k in 'ab'}
    prices = {(k,a):dict(stage='P4',point=p,lo=p,hi=p,basis=dict(paths=8))
              for k,p in [('a',10),('b',40)] for a in 'XY'}
    rows = [dict(configuration_id=k,allocation=k,mse=PASS,N_X=[1],N_Y=[1])for k in 'ab']
    out = classify(rows,cases,prices,{'a':'PASS'},ceilings={group:upper})
    assert (out['details']['b']['reason']=='PRICE_P4') == expected


def test_missing_neighbor_does_not_skip_or_reissue_saved_q3():
    a,b = candidate('a'),dict(candidate('b'),width_over_h=2)
    win = dict(evidence='a',N_X=[4],N_Y=[4],M=0,aliases=[dict(kind='GRID',k=2)])
    row = dict(kind=a['method'],configuration_id='a',key='a',N_X=[4],N_Y=[4])
    series = defaultdict(dict)
    loop = Obj(state=dict(cases=[a,b]),answers=Obj(rows={'a':row}),search=Obj(series=series))
    flags = Neighbors(loop)
    calls=[]
    flags.request = lambda c,w:calls.append(c['id']) or dict(request='b')
    assert flags.assess(a,win)['classification']=='pending'
    series[b['method'],'b']['b']=dict(row,configuration_id='b',key='b')
    flags.saved['b']=dict(bias=(2*LIMIT,3*LIMIT))
    result=flags.assess(a,win)
    assert result['classification']=='cancellation' and result['edge']
    assert flags.assess(a,win) is result and calls==['b']


@pytest.mark.parametrize('molecule', ['H6','H8'])
def test_h68_dual_price_uses_stage_one_leader_and_same_shots(molecule):
    from trottertracks.rpe_minimal_h68_closing import Frontier
    from trottertracks.rpe_minimal_screen import comparison_group
    cases={i:candidate(i) for i in 'ab'}
    for c in cases.values():
        c['rounds'][0]['system']=molecule
    g=comparison_group(cases['a'])
    win=dict(cost=100,evidence='job1',N_X=[1],N_Y=[1])
    stage=Obj(spec={'adapter':{}},costs={},deterministic=lambda *args:(210,[]))
    l=Obj(stage1=stage,cases=cases,state=dict(cases=list(cases.values())),search=Obj(results={
        ('TRUNCATED_PF','a'):win, ('TRUNCATED_PF','b'):dict(win,cost=210,evidence='job2')}))
    prices=Frontier(l)
    leaders={g:dict(configuration_id='a',cost='100',upper='100')}
    ranks={g:[(100,1,'a'),(210,1,'b')]}
    for state in ('pending','ordinary'):
        prices.neighbors.assess=lambda c,w:dict(classification='cancellation' if c['id']=='a' else state)
        high={g:(100,False,'a')}
        prices.connect(leaders,ranks,{g:{}},high,{g})
        assert high==({} if state=='pending' else {g:(210,False,'a')})
        assert leaders[g]['upper']=='100' and prices.status[g]['cid']=='a'
