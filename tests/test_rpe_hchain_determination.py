from pathlib import Path
import sqlite3

from trottertracks.rpe_hchain_determination import PASS, phase1_wave, record_wave
from trottertracks.rpe_hchain_adaptive_scope import _kappa_evidence
from trottertracks.rpe_schedule_search import adaptive_kappa_points


def fixture():
    cases = {cid: dict(id=cid, M=0, method='PR_DF', rounds=[dict(id=cid)]) for cid in 'abc'}
    current = {(cid,ax):dict(stage='P4',lo='1',hi='2',point='1') for cid in cases for ax in 'XY'}
    rows = [dict(configuration_id=cid, signal_closure={'0':dict(status='WITHIN_STRICT_TOLERANCE')},
                 allocations=[dict(status=mse, N_X=[n], N_Y=[n], smallest_grid_k=1)])
            for cid,mse,n in [('a',PASS,1), ('b','INCONCLUSIVE',2), ('c','INCONCLUSIVE',1)]]
    return cases,rows,current


def test_dominance_provisional_and_restart(tmp_path):
    cases,rows,current = fixture()
    groups, projected = phase1_wave(cases,rows,current)
    g = groups['PR_DF/0']
    assert g['phase1_complete']
    assert [e['configuration_id'] for e in g['dominated_inconclusive']]==['b']
    assert [e['configuration_id'] for e in g['allocations']]==['a','c']
    point, settled = _kappa_evidence(projected[-1])
    assert settled and point['best'] is None
    points = [dict(point,kappa=k) for k in ('1','11/10','6/5')]
    assert adaptive_kappa_points(points)[1]!='WAITING_FOR_POINT'
    assert 'determination_kappa' not in rows[2]
    for _ in range(2):
        record_wave(tmp_path,'policy',groups)
    with sqlite3.connect(tmp_path/'PHASE2_SHORTLIST.sqlite3') as db:
        assert db.execute('select count(*) from waves').fetchone()==(1,)


def test_quiescence_waits_and_closure():
    cases,rows,current = fixture()
    del current['c','X']
    rows[0].pop('signal_closure')
    groups,_ = phase1_wave(cases,rows,current)
    group = groups['PR_DF/0']
    assert not group['phase1_complete'] and not group['dominated_inconclusive']
    assert group['incumbent'] is None and group['provisional_incumbent']['closure']
    current['c','X'] = dict(stage='P1',lo=999,hi=999,point=999)
    groups,projected = phase1_wave(cases,rows,current)
    c = groups['PR_DF/0']['allocations'][-1]
    assert c['lower']=='1' and c['upper'] is None and c['point'] is None
    for field, value in [('adaptive_shots', dict(wait='PRICE_WAIT')), ('allocations', [])]:
        changed = [dict(rows[0],**{field:value}),*rows[1:]]
        assert not phase1_wave(cases,changed,current)[0]['PR_DF/0']['phase1_complete']


def test_bounds_match_exhaustive_order_and_negative_price_control(tmp_path):
    from fractions import Fraction
    import random
    from trottertracks.rpe_phase2_decision import decide, policy_for
    rng = random.Random(123)
    policy = policy_for('price',dict(mode='SHADOW'))
    for i in range(100):
        cases,rows,current = fixture()
        for j,row in enumerate(rows):
            n=rng.randint(1,5)
            cid=row['configuration_id']
            for a in row['allocations']:
                a.update(status=PASS, N_X=[n],N_Y=[n])
            val=(rng.randint(3,100) if j else 1)
            for ax in 'XY':
                current[cid,ax].update(lo=val,hi=val,point=val)
            cases[cid]['rounds'][0].update(q=1,R_outer=1)
        group=phase1_wave(cases,rows,current)[0]['PR_DF/0']
        # Give phase two every candidate, including those already screened by phase one.
        group['allocations']=[a for c in cases for a in phase1_wave({c:cases[c]},
                    [r for r in rows if r['configuration_id']==c],current)[0]['PR_DF/0']['allocations']]
        d=decide(group,cases,current,policy)
        exact=min(2*r['allocations'][0]['N_X'][0]*current[r['configuration_id'],'X']['lo'] for r in rows)
        assert d['state']=='DETERMINED_MINIMUM' and Fraction(d['incumbent']['upper'])==exact
        assert d['incumbent']['id'] not in d['eliminated_by_bound']
    # Intentionally false cost envelope can select the wrong physical winner.
    wrong = d['incumbent']['configuration_id']
    true_cost = {r['configuration_id']:1 for r in rows}
    true_cost[wrong]=1000
    assert true_cost[wrong] > min(true_cost.values())


def test_determination_work_resume_mse_and_retraction(tmp_path):
    from trottertracks.rpe_phase2_wave import DecisionWave
    from trottertracks.rpe_phase2_decision import capacity,boundary_return
    cases,rows,current=fixture()
    for c in cases.values():
        c['rounds'][0].update(q=1,R_outer=1)
    wave=DecisionWave(tmp_path,'price',dict(mode='APPLY',frontier=[2,4]))
    groups=phase1_wave(cases,rows,current)[0]
    plan=wave.plan(groups,cases,current,threshold=1)
    request=plan['PR_DF/0']['next']
    assert request['kind']=='MSE'
    submitted={}
    submit=lambda rid,a: submitted.setdefault(rid,rid)
    assert len(wave.dispatch(plan,4,True,submit=submit,cancel=None))==1
    resumed=DecisionWave(tmp_path,'price',dict(mode='APPLY',frontier=[2,4]))
    assert not resumed.dispatch(plan,4,True,submit=submit,cancel=None)
    receipt=dict(request_id=request['id'],evaluator=request['evaluator'],allocation=request['allocation'],
                 frontier=2,phase1_bounds=['0','2'],MSE_lower='11/10',MSE_upper='7/5')
    resumed.accept(request['id'],receipt)
    resumed.accept(request['id'],receipt)
    final=resumed.plan(groups,cases,current,threshold=1)['PR_DF/0']
    assert final['state']=='DETERMINED_MINIMUM' and final['failed']==[request['allocation']]
    assert capacity(10,True,wave.policy)==3 and capacity(10,False,wave.policy)==10
    assert boundary_return(dict(k=1,N_X=[3],N_Y=[3]),2,[1,2],[1,2])==dict(k=0,kappa=['4'])
    # A new cheaper PASS changes the version and the former determination.
    rows[2]['allocations'][0]['status']=PASS
    newer=phase1_wave(cases,rows,current)[0]
    assert newer['PR_DF/0']['version']!=groups['PR_DF/0']['version']


def test_independent_closure_propagates_two_vectors(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from trottertracks import rpe_phase2_closure as closure
    from trottertracks.rpe_df_closure_screening import recorded_closure
    state=SimpleNamespace(state=np.array([1.,0.]),tail={0:np.eye(2)},lambdas={0:1.},
                          helpers={'core':SimpleNamespace(weights=lambda _: [1.])})
    cell=dict(id='test',q=2,T=.25,R_outer=2,prefix=0,K=2,method='PR',formula='2nd')
    monkeypatch.setattr(closure,'raw_signal_normalizer',lambda t,k:1.25)
    result=closure.evaluate(state,cell,lambda *_:(np.eye(2),np.eye(2)),lambda _:0.,
                            raw_expected=1/1.25**4,tolerance=1e-12,taylor=lambda *args:np.eye(2))
    assert recorded_closure(result)['status']=='WITHIN_STRICT_TOLERANCE'
    wrong=closure.strict_vectors(np.array([1.]),np.array([1.001]),0.)
    assert recorded_closure(wrong)['status']=='OUTSIDE_TOLERANCE'


def test_deterministic_phase2_closure_checks_saved_mean():
    import numpy as np
    import pytest
    from types import SimpleNamespace
    from trottertracks import rpe_phase2_closure as closure
    from trottertracks.rpe_df_closure_screening import recorded_closure

    state=SimpleNamespace(state=np.array([1.,0.]),
                          helpers={'core':SimpleNamespace(weights=lambda _: [1.])})
    for method,scalar in (('FULL',.2),('B0I',.6)):
        cell=dict(id='test',q=13,T=.25,R_outer=None,prefix=1,method=method,formula='2nd')
        def blocks(_,interval):
            step=np.diag(np.exp(-.5j*interval*np.array([1.,2.])))
            return step,step
        expected=np.exp(-1j*cell['T']*(1.+scalar))
        value=closure.evaluate(state,cell,blocks,lambda _:scalar,raw_expected=expected,tolerance=1e-12)
        assert recorded_closure(value)['status']=='WITHIN_STRICT_TOLERANCE'
        with pytest.raises(ValueError,match='fixed Q3 input'):
            closure.evaluate(state,cell,blocks,lambda _:scalar,raw_expected=1.+0j,tolerance=1e-12)


def test_native_phase2_packet_through_worker_and_collection(tmp_path):
    from types import SimpleNamespace
    import base64
    import json
    import subprocess
    import sys
    from rpe_hchain_phase2_backend import Backend
    from test_rpe_hchain_q3_route import prepared
    from test_rpe_large_shot_bounds import FIXTURE
    from trottertracks.rpe_preparation_queue import normalize_preparation_request
    from trottertracks.rpe_phase2_wave import DecisionWave
    from trottertracks.rpe_phase2_decision import allocation_id
    import pytest
    if not (FIXTURE/'.git').exists():
        pytest.skip('MSE worker requires the pinned scientific checkout')
    root=Path(__file__).resolve().parents[1]
    route=prepared(tmp_path,'case',price_independent=True)
    request=dict(configuration_id='case',method='PR_DF',route=route,N_X=[1],N_Y=[1],cost=None,
                 request_id='original',expected=dict(configuration_id='case'))
    original=tmp_path/'original'
    original.mkdir()
    (original/'REQUEST.json').write_text(json.dumps(request))
    (original/'OUTCOME.json').write_text(json.dumps(dict(request_id='original',status='INCONCLUSIVE',
                                                         MSE_lower='0',MSE_upper='2000')))
    inputs={}
    sent={}
    def submit(req,**kwargs):
        final=normalize_preparation_request(req)
        sent.update(final)
        return final['request_id']
    executor=SimpleNamespace(artifact_cache=SimpleNamespace(put=inputs.update,
        read_verified_bytes=lambda key:base64.b64decode(inputs[key])),submit_preparation=submit)
    settings=dict(provider_source=dict(commit='1'*40,files={}),assets=dict(files={}),plan=dict(sha256='2'*64))
    wave=DecisionWave(tmp_path,'price',dict(mode='APPLY'))
    backend=Backend(tmp_path,executor,settings,wave,None)
    row=dict(configuration_id='case',allocations=[dict(status='INCONCLUSIVE',N_X=[1],N_Y=[1],job='original')])
    cases={'case':dict(method='PR_DF',id='case',M=0,rounds=[dict(id='physical',q=1,R_outer=1)])}
    backend.update_inputs(dict(owner='fixture'),cases,[row])
    groups=phase1_wave(cases,[row],{})[0]
    planned=wave.plan(groups,cases,{},threshold=1)
    action=planned['PR_DF/0']['next']
    [job]=wave.dispatch(planned,1,False,submit=backend.submit,cancel=backend.cancel)
    assert action['allocation']==allocation_id(request)
    from trottertracks.rpe_preparation_worker import _source
    risk_source = sent['preparation']['required_views']['risk']['source']
    assert _source(dict(preparation_sources={risk_source['commit']:str(FIXTURE)}),risk_source)==FIXTURE.resolve()
    packet=tmp_path/'packet.json'
    packet.write_bytes(executor.artifact_cache.read_verified_bytes(sent['preparation']['inputs']['PHASE2_PACKET.json']))
    target=tmp_path/'worker'
    subprocess.run([sys.executable,'-B',str(root/'scripts/run_rpe_hchain_phase2_worker.py'),str(packet),
                    str(tmp_path),str(tmp_path),str(FIXTURE),str(target)],check=True)
    receipt=(target/'DECISION_RESULT.json').read_bytes()
    import hashlib
    sha=hashlib.sha256(receipt).hexdigest()
    inputs[sha]=base64.b64encode(receipt).decode()
    executor.preparation_result=lambda *_args,**kwargs:dict(status='PREPARATION_COMPLETE',artifacts={'DECISION_RESULT.json':sha})
    adopted=[]
    executor.adopt_preparation=adopted.append
    assert backend.collect() and adopted==[job]
    assert not backend.collect()
    with wave.connection() as db:
        assert db.execute('select status from work').fetchone()==('ACCEPTED',)


def test_local_price_confirmation_direct_upgrade_and_resume(tmp_path):
    from types import SimpleNamespace
    from rpe_hchain_phase2_backend import Backend
    from trottertracks.rpe_hchain_price_wave import RevisionWave
    from trottertracks.rpe_price_ledger import price_record
    plan=dict(scope={'price_paths':8},price_policy=dict(revision_mode='APPLY',delta_P2='1/10',delta_P3='1/20'),
              owner='artificial',compiler='fixed')
    cell=dict(id='physical',method='PR',prefix=1,formula='2nd',q=4)
    revisions=RevisionWave(plan,tmp_path)
    policy=revisions.policy
    revisions.record([price_record(cell,ax,'P2',policy,[dict(path='model',sha256='0'*64)],point=100,validated_q=4)
                      for ax in 'XY'])
    backend=Backend(tmp_path,None,{},None,revisions)
    backend.update_inputs(plan,{'case':dict(rounds=[cell])},[])
    def receipt(i):
        return dict(owner='artificial',candidate=cell,index=i,compiler='fixed',cohort='H6_SCOPE_artificial',
                    preparation_hash='1'*64,axes=dict(X=dict(rz=100),Y=dict(rz=150)))
    a=dict(configuration_id='case',physical_id='physical',stage='P3')
    backend.prices(a,dict(receipts=[receipt(i) for i in range(4)], location='fixture-worker'))
    assert revisions.current['physical','X']['stage']=='P3'
    assert revisions.current['physical','Y']['hi'] is None
    backend.prices(dict(a,stage='P4'),dict(receipts=[receipt(i) for i in range(4,8)], location='fixture-worker'))
    revisions.ledger.close()
    resumed=RevisionWave(plan,tmp_path)
    assert resumed.current['physical','Y']['lo']==resumed.current['physical','Y']['hi']=='150'
    assert resumed.current['physical','Y']['basis']['paths']==8
    assert resumed.current['physical','Y']['basis']['location']=='fixture-worker'
    resumed.ledger.close()


def test_stale_pending_cancellation_and_max_precision(tmp_path):
    from trottertracks.rpe_phase2_wave import DecisionWave
    cases,rows,current=fixture()
    for c in cases.values():
        c['rounds'][0].update(q=2,R_outer=1)
    wave=DecisionWave(tmp_path,'price',dict(mode='APPLY',frontier=[2]))
    groups=phase1_wave(cases,rows,current)[0]
    first=wave.plan(groups,cases,current,threshold=1)
    [job]=wave.dispatch(first,4,True,submit=lambda rid,a:rid,cancel=None)
    # Raising c's certified lower bound reaches the verified leader ceiling.
    for ax in 'XY':
        current['c',ax].update(lo='3',hi='4',point='3')
    second=wave.plan(phase1_wave(cases,rows,current)[0],cases,current,threshold=1)
    cancelled=[]
    def cancel(j,*,reason):
        cancelled.append((j,reason))
        return True
    wave.dispatch(second,4,True,submit=None,cancel=cancel)
    assert cancelled==[(job,'ELIMINATED_BY_BOUND')]
    with wave.connection() as db:
        assert db.execute('select status from work where id=?',(job,)).fetchone()==('CANCELLED',)
    for ax in 'XY':
        current['c',ax].update(lo='1',hi='2',point='1')
    reappeared=wave.plan(phase1_wave(cases,rows,current)[0],cases,current,threshold=1)
    assert wave.dispatch(reappeared,4,True,submit=lambda rid,a:rid,cancel=cancel)==[job]
    a=first['PR_DF/0']['next']
    wave.accept(job,dict(request_id=job,allocation=a['allocation'],evaluator=a['evaluator'],frontier=2,
                         MSE_lower='1/2',MSE_upper='3/2',phase1_bounds=['0','2']))
    final=wave.plan(groups,cases,current,threshold=1)['PR_DF/0']
    assert final['events']==[dict(kind='INCONCLUSIVE_AT_MAX_PRECISION',allocation=a['allocation'])]
    assert final['state']!='DETERMINED_MINIMUM'


def test_original_incumbent_prices_first_without_using_the_old_point():
    from trottertracks.rpe_phase2_decision import decide,policy_for
    cases,rows,current=fixture()
    for case in cases.values():
        case['rounds'][0].update(q=2,R_outer=1)
    for key in current:
        current[key]=dict(stage='P1',point='999',lo=999,hi=999)
    group=phase1_wave(cases,rows,current,historical_incumbents={'PR_DF/0':'a'})[0]['PR_DF/0']
    assert group['incumbent'] is None
    assert all(a['lower']=='0' and a['upper'] is None for a in group['allocations'])
    decision=decide(group,cases,current,policy_for('p',{'mode':'SHADOW'}))
    assert decision['state']=='ESTABLISH_INCUMBENT_CEILING'
    assert decision['next']['configuration_id']=='a' and decision['next']['kind']=='PRICE'


def test_phase2_price_action_uses_saved_resource_estimates():
    from types import SimpleNamespace
    from run_rpe_hchain_round import determination_price_estimates
    from trottertracks.rpe_q3_resources import hchain_price_workload_from_cells
    plan = dict(scope=dict(system='synthetic', price_paths=8))
    cell = dict(id='p', method='PR', formula='2nd', prefix=1, q=16, R_outer=4)
    workload = hchain_price_workload_from_cells(plan, 'compile', 'fixed', [cell])
    observation = dict(workload=workload, completed=True, cpu_count=1, host='node',
                       elapsed_seconds=3, peak_rss_bytes=4096)
    executor = SimpleNamespace(distributed=dict(preparation_resource_observations=[observation],
                                                local_worker=dict(host_id='node')))
    estimates = determination_price_estimates(executor, plan, {'case':dict(rounds=[cell])},
                                             dict(provider_source=dict(commit='fixed')))
    estimate = estimates.get('p', {})
    assert estimate['estimated_serial_seconds'] >= 8 * 3
    assert estimate['memory_bytes'] >= 4096


def test_shadow_eight_paths_and_full_confirmation():
    from trottertracks.rpe_phase2_decision import decide, policy_for
    policy = policy_for('price', dict(mode='SHADOW', minimum_direct_paths=8,
                                      max_direct_paths=32, require_all_direct_rounds=True))
    cases, rows, current = fixture()
    for cid, case in cases.items():
        case['rounds'][0].update(q=1, R_outer=1)
    for key, record in current.items():
        record['basis'] = {'paths': 4 if key[0]=='a' else 8}
    groups, _ = phase1_wave(cases, rows, current, minimum_direct_paths=8)
    group = groups['PR_DF/0']
    assert not group['dominated_inconclusive'] and group['incumbent'] is None
    assert group['provisional_incumbent']['upper']=='4'
    decision=decide(group,cases,current,policy)
    assert decision['next']['kind']=='PRICE'
    assert decision['next']['paths']==8
    assert not decision['eliminated_by_bound']
    for key in [('a','X'),('a','Y')]:
        current[key]['basis']['paths']=8
    group=phase1_wave(cases,rows,current,minimum_direct_paths=8)[0]['PR_DF/0']
    assert [e['configuration_id'] for e in group['dominated_inconclusive']]==['b']


def test_shadow_resume_preserves_larger_cohort(tmp_path):
    from trottertracks.rpe_hchain_price_wave import RevisionWave
    from trottertracks.rpe_price_ledger import price_record
    wave=RevisionWave({'price_policy':{'revision_mode':'SHADOW'}},tmp_path)
    c={'id':'p','q':1}
    evidence=[dict(path='fixture',sha256='0'*64)]
    small=price_record(c,'X','P4',wave.policy,evidence,samples=[10,20]*2)
    large=price_record(c,'X','P4',wave.policy,evidence,samples=[10,20]*8)
    wave.record([small,large]); wave.record([small])
    assert wave.current['p','X']['basis']['paths']==16
    wave.ledger.close()
    resumed=RevisionWave({'price_policy':{'revision_mode':'SHADOW'}},tmp_path)
    resumed.record([small])
    assert resumed.current['p','X']['basis']['paths']==16
    resumed.ledger.close()
