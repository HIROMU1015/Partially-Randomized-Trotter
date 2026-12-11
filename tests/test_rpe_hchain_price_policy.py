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


def test_shadow_policy_stream_and_failure_are_optional(tmp_path, monkeypatch):
    from trottertracks.rpe_hchain_price_wave import ShadowGuard
    from trottertracks.rpe_phase2_wave import DecisionWave
    from trottertracks.rpe_phase2_decision import policy_for, freeze

    first = DecisionWave(tmp_path, 'price', dict(mode='SHADOW'))
    assert 'evaluator_sha256' not in first.policy
    # An evaluator file change has no effect on SHADOW policy identity.
    import hashlib
    from unittest.mock import patch
    with patch.object(Path,'read_bytes',side_effect=OSError('unused evaluator')):
        assert policy_for('price',dict(mode='SHADOW')) == first.policy
    second = DecisionWave(tmp_path, 'price', dict(mode='SHADOW', frontier=[2,4]))
    assert first.policy_id != second.policy_id
    assert len(list(tmp_path.glob('PHASE2_POLICY.*.json'))) == 2
    assert len(list(tmp_path.glob('PHASE2_DECISIONS.*.sqlite3'))) == 2
    apply = policy_for('price',dict(mode='APPLY'))
    assert len(apply['evaluator_sha256']) == 64
    freeze(tmp_path,apply)
    with pytest.raises(ValueError,match='immutable determination policy'):
        freeze(tmp_path,dict(apply,evaluator_sha256='0'*64))

    calls = []
    def bad():
        calls.append('shadow')
        raise ValueError('bad receipt')
    guard = ShadowGuard(tmp_path,True)
    assert guard.call('register',bad) is None
    calls.append('phase1')
    assert ShadowGuard(tmp_path,True).call('decide',bad) is None
    assert calls == ['shadow','phase1']
    assert json.loads(guard.path.read_text())['stage']=='register'
    with pytest.raises(ValueError,match='bad receipt'):
        ShadowGuard(tmp_path,False).call('apply',bad)


def test_shadow_direct_evidence_hashes_each_cell_once_and_skips_restart(tmp_path):
    from trottertracks.rpe_hchain_price_wave import RevisionWave
    folder=tmp_path/'prices';folder.mkdir()
    evidence=[]
    for i in range(4):
        p=folder/f'round-{i}.json'
        p.write_text(json.dumps(dict(X=10,Y=20)))
        evidence.append(dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    hashes, counts = [], []
    provider=SimpleNamespace(
        sha=lambda p: hashes.append(p) or hashlib.sha256(p.read_bytes()).hexdigest(),
        receipt_counts=lambda plan,cell,p,i: counts.append(p) or json.loads(p.read_bytes()))
    plan=dict(price_policy=dict(revision_mode='SHADOW'))
    cases=[dict(id='c',method='PR_DF',rounds=[cell()]),dict(id='d',method='FULL_PF',rounds=[cell()])]
    rows={c['id']:dict(price_axes=[dict(axis=ax,m=0,price_evidence=evidence,kind='DIRECT_COMPILED_RZ',
                    unit_price_RZ=10 if ax=='X' else 20) for ax in 'XY']) for c in cases}
    wave=RevisionWave(plan,tmp_path)
    wave.register(provider,plan,cases,rows,all_methods=True)
    assert len(hashes)==len(counts)==4
    wave.ledger.close()
    resumed=RevisionWave(plan,tmp_path)
    resumed.register(provider,plan,cases,rows,all_methods=True)
    assert len(hashes)==len(counts)==4
    assert resumed.current['round','Y']['point']=='20'
    resumed.ledger.close()


def test_shadow_completed_domain_reuses_frozen_hashes(tmp_path):
    from trottertracks.rpe_hchain_matched_price import domain_progress
    policy=PricePolicy(revision_mode='SHADOW')
    anchor=dict(cell(),R_outer=1)
    check=dict(cell('check'),R_outer=2)
    design=dict(anchors=[anchor],campaign_id='fixture',domain_checks=[[check]])
    plan=dict(price_policy=dict(revision_mode='SHADOW'))
    directory=tmp_path/'matched_price_models'/('domain-v2-'+policy.sha256+'-fixture')
    directory.mkdir(parents=True)
    forecast=directory/'forecast.json'; decision=directory/'decision.json'
    models=dict(X={'frozen':True},Y={'frozen':True})
    forecast.write_text(json.dumps(dict(models=models,checks=[dict(cell=check,indices=[0,1])],
                                        policy_sha256=policy.sha256)))
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    decision.write_text(json.dumps(dict(status='VALIDATED',policy_sha256=policy.sha256,
        prediction=str(forecast),prediction_sha256=sha(forecast))))
    provider=SimpleNamespace(path_count=lambda *_:4,sha=sha,read=lambda p:json.loads(p.read_bytes()))
    proof={str(decision):sha(decision)}
    result,work=domain_progress(provider,plan,tmp_path,design,saved_decisions=proof)
    assert not work and result['models']==models
    forecast.write_text('{}')
    with pytest.raises(ValueError,match='Changed frozen price decision'):
        domain_progress(provider,plan,tmp_path,design,saved_decisions=proof)


@pytest.mark.parametrize('fault',['register','prioritize'])
def test_shadow_matched_wave_auxiliary_error_leaves_legacy_route_available(tmp_path,fault):
    from trottertracks.rpe_hchain_price_wave import ShadowGuard
    from run_rpe_hchain_round import matched_price_wave
    def fail(*a,**k):
        raise ValueError('fixture: '+fault)
    revisions=SimpleNamespace(mode='SHADOW',policy=PricePolicy(revision_mode='SHADOW'),
                             register=fail if fault=='register' else lambda *a,**k:None,
                             prioritize=fail)
    args=(SimpleNamespace(_user_stop_requested=lambda:False),dict(cases=[]),dict(cases=[]),
          tmp_path,None,None,{}, {}, {}, {}, set(),set(),{}, {})
    guard=ShadowGuard(tmp_path,True)
    assert guard.call('matched_price_wave',lambda:matched_price_wave(*args,revisions=revisions)) is None
    # The ordinary phase-one matched-price path remains callable; no
    # SHADOW decisions or queues are needed.
    assert matched_price_wave(*args) is False
    assert guard.failure['stage']=='matched_price_wave'
    assert not (tmp_path/'STOP_REQUESTED.json').exists()


def test_versioned_welch90_hold_keeps_legacy_policy():
    from trottertracks.rpe_price_policy import WELCH90_HOLD
    p=PricePolicy(decision_form=WELCH90_HOLD,revision_mode='SHADOW',delta_P2='2/25',
                  extrapolation_delta_per_doubling='1/100')
    old=PricePolicy(decision_form='INTERVAL')
    assert p.relative_width('P2',64,64)==F(2,25)
    assert p.relative_width('P2',65,64) is None
    # Narrow precise interval clearly inside/outside, boundary overlap HOLD.
    samples=[99,100,100,101]
    components=[(F(1,4),8),(F(1,4),8)]
    assert precision_check(F(100),F(1,2),samples,p,calibration_components=components)['grade']=='PASS'
    assert precision_check(F(110),F(1,2),samples,p,calibration_components=components)['grade']=='FAIL'
    assert precision_check(F(105),F(1,2),samples,p,calibration_components=components)['grade']=='HOLD'
    assert precision_check(F(105),F(1,2),samples,old)['grade']=='FAIL'
    assert precision_check(F(100),F(1,2),samples,p)['grade']=='HOLD'
    import pytest
    with pytest.raises(ValueError):
        PricePolicy(decision_form=WELCH90_HOLD,revision_mode='APPLY')
    with pytest.raises(ValueError):
        precision_check(F(100),F(1,2),samples,p,calibration_components=[(F(1,4),8)])
